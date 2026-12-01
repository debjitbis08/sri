"""§2.4.1 Two-Part Epistemic Exploration (`pi_exp = pi_prep o [a_probe]`) & Cold-Start Fallback.

Plans ONLY the preparation prefix `pi_prep` under conservative floor `tau_prep` (explicitly
allowing provisional `(L4)` capacity relaxation `C_r^+ -> C_r^+ + 1`), and appends an exempt
terminal probe `a_probe` governed by a separate probe risk budget `Risk <= B_probe`.
Falls back cleanly to 0-step cold-start exploration when no `pi_prep` meets `tau_prep`.
"""

from __future__ import annotations

from collections import deque
import math
import random
from typing import Any

import numpy as np

from src.general_core.types import ActionCall
from .meta_relations import HyperoctahedralBelief, MetaRelationEngine
from .planner import TrainedOperatorPlanner
from .substrate import OperatorSubstrate, SlotState


class TwoPartEpistemicExplorer:
    """GLIB-style two-part experiment planner + 0-step cold-start view-disagreement fallback."""

    def __init__(
        self,
        substrate: OperatorSubstrate,
        planner: TrainedOperatorPlanner,
        meta: MetaRelationEngine,
        *,
        enable_two_part_prefix: bool = True,
        probe_risk_budget: float = 0.35,
        seed: int = 0,
    ) -> None:
        self.substrate = substrate
        self.planner = planner
        self.meta = meta
        self.enable_two_part_prefix = bool(enable_two_part_prefix)
        self.probe_risk_budget = float(probe_risk_budget)
        self._rng = random.Random(int(seed))

        # Persistent & episodic visit/probe counts (scrambler-invariant via canonical keys!)
        self._ep_action_counts: dict[tuple[int, int], int] = {}  # (canon_act, state_hash) -> count
        self._global_act_counts: dict[int, int] = {}  # canon_act -> count
        # Keyed by (canon_act, target_entity_sig, held_entity_sig_or_None)
        self._probed_entity_cells: dict[tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...] | None], int] = {}
        self._act_neg_reward: dict[int, tuple[float, int]] = {}  # canon_act -> (neg_sum, cnt)
        self._active_experiment: deque[ActionCall] = deque()
        self._ep_color_probed: set[tuple[tuple[int, int], ...]] = set()
        self.stats: dict[str, int] = {
            "two_part_experiments_launched": 0,
            "cold_start_fallbacks": 0,
            "provisional_capacity_challenges": 0,
            "risk_budget_rejections": 0,
        }

    def episode_reset(self) -> None:
        self._ep_action_counts.clear()
        self._active_experiment.clear()
        self._ep_color_probed.clear()

    def record_outcome(
        self,
        prev_slot: SlotState,
        action: ActionCall,
        reward: float,
        *,
        surprise: float,
    ) -> None:
        ca = self.substrate.canon_act(action.act_id)
        self._global_act_counts[ca] = self._global_act_counts.get(ca, 0) + 1
        sh = self._local_state_sig(prev_slot)
        self._ep_action_counts[(ca, sh)] = self._ep_action_counts.get((ca, sh), 0) + 1
        if reward < 0.0:
            ns, nc = self._act_neg_reward.get(ca, (0.0, 0))
            self._act_neg_reward[ca] = (ns + abs(float(reward)), nc + 1)
        if surprise > 0.6:
            # New phenomenon discovered -> clear stale experiment queue to replan!
            self._active_experiment.clear()
        # Track probed episodic token colors (2-arg shift actions)
        if len(action.args) == 2:
            t_ent = action.args[1]
            sig = self._canonical_entity_disc_sig(prev_slot, t_ent)
            if sig:
                self._ep_color_probed.add(sig)

    def _estimated_probe_risk(self, act_id: int) -> float:
        ca = self.substrate.act_to_canon.get(act_id)
        if ca is None:
            return 0.0
        ns, nc = self._act_neg_reward.get(ca, (0.0, 0))
        if nc == 0:
            return 0.0
        return float(ns / max(1, self._global_act_counts.get(ca, nc)))

    def _canonical_entity_disc_sig(self, slot: SlotState, eid: int) -> tuple[tuple[int, int], ...]:
        dd = slot.disc.get(eid, {})
        return tuple(sorted((self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v)) for a, v in dd.items()))

    def _local_state_sig(self, slot: SlotState) -> int:
        if not slot.focal_entities:
            return len(slot.entities)
        f = slot.focal_entities[0]
        parts: list[Any] = [self._canonical_entity_disc_sig(slot, f)]
        if slot.coord_fibers:
            v = slot.z_mean.get(f, {}).get(slot.coord_fibers[0])
            if v is not None:
                parts.append(tuple(int(round(float(x))) for x in v))
        else:
            node = self.planner._focal_graph_node(slot, f)
            parts.append(node)
        held = tuple(sorted(d for s, _r, d in slot.edges if s == f))
        parts.append(held)
        return hash(tuple(parts))

    # -------------------------------------------------------------------------
    # Main Exploration Selector: Two-Part `pi_prep o [a_probe]` + Cold-Start
    # -------------------------------------------------------------------------

    def select_exploration_action(
        self,
        slot: SlotState,
        *,
        remaining_steps: int = 20,
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> ActionCall:
        avail = slot.raw_state.available_actions
        if not avail:
            raise ValueError("No available actions")

        # 0. Untrained random weights ablation: uniform random over legal actions!
        if self.substrate.config.freeze_weights:
            return self._rng.choice(avail)

        # 1. Continue in-flight two-part experiment if still legal
        if self._active_experiment:
            nxt = self._active_experiment.popleft()
            if nxt in avail:
                return nxt
            self._active_experiment.clear()

        # 2. Episodic unprobed token/potion color probe (for continuous shift worlds like Alchemy / Dev-D2b)
        shift_acts = [a for a in avail if len(a.args) == 2]
        if shift_acts:
            unprobed_shifts: list[ActionCall] = []
            for sa in shift_acts:
                sig = self._canonical_entity_disc_sig(slot, sa.args[1])
                if sig and sig not in self._ep_color_probed:
                    unprobed_shifts.append(sa)
            if unprobed_shifts:
                # Pick an unprobed color on an object with lowest current expected reward (minimizing risk!)
                if hyper_belief is not None and hyper_belief.persistent_obs_count >= 2:
                    unprobed_shifts.sort(
                        key=lambda a: hyper_belief.predict_reward(
                            max(slot.z_mean.get(a.args[0], {}).values(), key=len)
                            if slot.z_mean.get(a.args[0], {})
                            else np.zeros(hyper_belief.dim)
                        )[0]
                    )
                return unprobed_shifts[0]

        # 3. Two-Part Epistemic Experiment `pi_exp = pi_prep o [a_probe]` (§2.4.1)
        if self.enable_two_part_prefix and slot.focal_entities and remaining_steps >= 3:
            exp_plan = self._build_two_part_experiment(slot, remaining_steps=remaining_steps)
            if exp_plan:
                self.stats["two_part_experiments_launched"] += 1
                self._active_experiment.extend(exp_plan[1:])
                return exp_plan[0]

        # 4. 0-step Cold-Start Fallback: highest Views3 view-disagreement + novelty within probe risk budget
        self.stats["cold_start_fallbacks"] += 1
        return self._select_cold_start_action(slot)

    def _build_two_part_experiment(
        self,
        slot: SlotState,
        *,
        remaining_steps: int,
    ) -> list[ActionCall] | None:
        """Build `pi_prep o [a_probe]` targeting under-probed rare entity interactions & cut-sets.

        Supports BOTH:
          - 1-stage preparation: navigate to `ent` and execute `probe_act` in current holding state;
          - 2-stage preparation (acquire-tool + carry + probe): if holding wrong item, drop it,
            navigate to portable `tool`, pick it up, carry it to `ent`, and execute `probe_act`!
        """
        focal = slot.focal_entities[0]
        avail = slot.raw_state.available_actions

        # Identify distinct non-background entities (minority prototypes by canonical disc signature)
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            s = self._canonical_entity_disc_sig(slot, e)
            sig_freq[s] = sig_freq.get(s, 0) + 1

        interesting_ents: list[int] = []
        for e in slot.entities:
            if e == focal:
                continue
            s = self._canonical_entity_disc_sig(slot, e)
            if slot.coord_fibers and sig_freq.get(s, 0) > 4:
                continue
            if slot.coord_fibers:
                if slot.pres.get(e, {}).get(slot.coord_fibers[0], 0.0) < 0.5:
                    continue
            else:
                if not any(src == e for src, _r, _d in slot.edges):
                    continue
            interesting_ents.append(e)

        if not interesting_ents:
            return None

        # Current held entities & canonical held signature
        focal_node = self.planner._focal_graph_node(slot, focal)
        held_now = [
            d for s, _r, d in slot.edges
            if s == focal and (
                (slot.coord_fibers and slot.pres.get(d, {}).get(slot.coord_fibers[0], 0.0) < 0.5)
                or (not slot.coord_fibers and d != focal_node)
            )
        ]
        cur_held_ent = held_now[0] if held_now else None
        cur_held_sig = self._canonical_entity_disc_sig(slot, cur_held_ent) if cur_held_ent is not None else None
        cutset_set = set(self.planner.last_cutset_barriers)

        def is_nav_action(act: ActionCall) -> bool:
            modes = self.planner._active_modes_for_action(act.act_id)
            if not modes:
                return False
            # Pure turn actions are always navigation; movement actions are ONLY excluded from
            # probing on an entity if they have already been witnessed moving in all 4 directions
            # OR we are not on an oriented grid with unmapped directions!
            if all(m.effect_kind == "disc_overwrite" and m.target_role == "focal" for m in modes):
                return True
            if all(m.effect_kind == "struct_edge" and not m.pres_del and not m.pres_add and m.del_rels and not act.args for m in modes):
                return True
            if all(m.effect_kind == "translation" and m.target_role == "focal" for m in modes):
                # On an oriented grid with < 4 witnessed move directions, keep `forward` eligible to probe newly opened barriers!
                if slot.coord_fibers and len(modes) < 4:
                    return False
                return True
            return False

        def nav_to(cur_slot: SlotState, ent: int, max_st: int, *, req_facing: bool = True) -> list[ActionCall] | None:
            if cur_slot.coord_fibers:
                ep = cur_slot.z_mean.get(ent, {}).get(cur_slot.coord_fibers[0])
                if ep is None:
                    return None
                p = self.planner.plan_navigation_wavefront(
                    cur_slot,
                    target_coord=tuple(float(x) for x in ep),
                    adjacent_only=True,
                    require_facing=req_facing,
                    max_steps=max_st,
                )
                if p is None and req_facing:
                    p = self.planner.plan_navigation_wavefront(
                        cur_slot,
                        target_coord=tuple(float(x) for x in ep),
                        adjacent_only=True,
                        require_facing=False,
                        max_steps=max_st,
                    )
                return p
            enode = self.planner._focal_graph_node(cur_slot, ent)
            if enode is None:
                return None
            return self.planner.plan_navigation_wavefront(cur_slot, target_node=enode, max_steps=max_st)

        # Helper to simulate a preparation prefix through trained operators
        def sim_prefix(cur_slot: SlotState, acts: list[ActionCall]) -> SlotState | None:
            st = cur_slot
            for a in acts:
                m, _p, _l, d = self.planner._predict_best_mode(st, a, min_p=0.30)
                if m is None:
                    return None
                st = self.planner._simulate_slot_step(st, a, m, d)
            return st

        # --- Stage A: 1-stage reach + probe in current holding state ---
        cand_cells: list[tuple[float, int, ActionCall]] = []
        for ent in interesting_ents:
            esig = self._canonical_entity_disc_sig(slot, ent)
            for act in avail:
                if act.args and act.args[0] != ent:
                    continue
                if self._estimated_probe_risk(act.act_id) > self.probe_risk_budget:
                    self.stats["risk_budget_rejections"] += 1
                    continue
                if is_nav_action(act):
                    continue
                ca = self.substrate.canon_act(act.act_id)
                cell_key = (ca, esig, cur_held_sig)
                p_cnt = self._probed_entity_cells.get(cell_key, 0)
                if p_cnt >= 2:
                    continue
                modes = self.planner._active_modes_for_action(act.act_id)
                # Prefer actions that have NOT been witnessed succeeding yet (rare operators like unlock/toggle/infuse!)
                unseen_bonus = 2.5 if not modes else 0.0
                disagree = 0.5
                if modes:
                    z_u, z_v, z_ctx = self.substrate.encode_action_context(slot, act)
                    disagree = max(
                        self.substrate.predict_mode_applicability(m.slot_id, z_u, z_v, z_ctx)[2]
                        for m in modes
                    )
                # Prioritize matching attributes between held item and target!
                match_bonus = 0.0
                if cur_held_ent is not None:
                    hd = slot.disc.get(cur_held_ent, {})
                    td = slot.disc.get(ent, {})
                    if any(td.get(k) == v for k, v in hd.items() if k in td and v is not None):
                        match_bonus = 1.8
                score = (
                    unseen_bonus
                    + match_bonus
                    + (2.0 if ent in cutset_set else 0.0)
                    + (1.2 if cur_held_sig is not None else 0.4)
                    + 1.5 / math.sqrt(1.0 + p_cnt)
                    + disagree
                )
                cand_cells.append((score, ent, act))

        # Helper: if on an oriented grid and target direction isn't yet mapped, sweep turns with probe_act
        # (stops immediately on first surprise when probe succeeds!)
        def append_probe_with_orient_sweep(probe_act: ActionCall) -> list[ActionCall]:
            if slot.coord_fibers and not probe_act.args:
                turn_act = None
                for a in avail:
                    if not a.args and any(
                        m.effect_kind == "disc_overwrite" and m.target_role == "focal"
                        for m in self.planner._active_modes_for_action(a.act_id)
                    ):
                        turn_act = a
                        break
                if turn_act is not None:
                    return [probe_act, turn_act, probe_act, turn_act, probe_act, turn_act, probe_act]
            return [probe_act]

        cand_cells.sort(key=lambda t: (-t[0], t[1], t[2].act_id))
        for _sc, ent, probe_act in cand_cells[:8]:
            prep = nav_to(slot, ent, min(16, remaining_steps - 1), req_facing=True)
            if prep is None:
                continue
            ca = self.substrate.canon_act(probe_act.act_id)
            esig = self._canonical_entity_disc_sig(slot, ent)
            self._probed_entity_cells[(ca, esig, cur_held_sig)] = self._probed_entity_cells.get((ca, esig, cur_held_sig), 0) + 1
            if cur_held_sig is not None:
                for _r, (_cap, conf) in self.planner.rel_capacities.items():
                    if not conf:
                        self.stats["provisional_capacity_challenges"] += 1
                        break
            return prep + append_probe_with_orient_sweep(probe_act)

        # --- Stage B: 2-stage Acquire-Tool + Carry + Probe (pi_prep = [drop?] o nav(tool) o [pickup] o nav(target)) ---
        # Find known pickup & drop actions
        pickup_acts: list[ActionCall] = []
        drop_acts: list[ActionCall] = []
        for act in avail:
            for m in self.planner._active_modes_for_action(act.act_id):
                if m.effect_kind == "struct_edge":
                    if m.pres_del or (m.add_rels and not m.del_rels and not m.pres_add):
                        pickup_acts.append(act)
                    elif m.pres_add or (m.del_rels and not m.add_rels):
                        drop_acts.append(act)
                    elif m.add_rels and m.del_rels and len(act.args) == 1:
                        if cur_held_ent is not None and act.args[0] == cur_held_ent:
                            drop_acts.append(act)
                        elif act.args[0] in interesting_ents:
                            pickup_acts.append(act)

        if not pickup_acts or remaining_steps < 5:
            return None

        drop_pref: list[ActionCall] = []
        base_slot = slot
        if cur_held_ent is not None and drop_acts:
            d_act = drop_acts[0]
            st_d = sim_prefix(slot, [d_act])
            if st_d is not None:
                drop_pref = [d_act]
                base_slot = st_d

        for tool_ent in interesting_ents[:4]:
            tool_sig = self._canonical_entity_disc_sig(base_slot, tool_ent)
            if tool_sig == cur_held_sig:
                continue
            # Find an unprobed `(probe_act, tgt_ent, tool_sig)` pair!
            for tgt_ent in interesting_ents[:4]:
                if tgt_ent == tool_ent:
                    continue
                tgt_sig = self._canonical_entity_disc_sig(base_slot, tgt_ent)
                for p_act in avail:
                    if p_act.args and p_act.args[0] != tgt_ent:
                        continue
                    if is_nav_action(p_act) or self._estimated_probe_risk(p_act.act_id) > self.probe_risk_budget:
                        continue
                    ca_p = self.substrate.canon_act(p_act.act_id)
                    ck2 = (ca_p, tgt_sig, tool_sig)
                    if self._probed_entity_cells.get(ck2, 0) >= 1:
                        continue
                    # Build pi_prep: [drop?] -> nav(tool) -> pickup(tool) -> nav(tgt)
                    nav_tool = nav_to(base_slot, tool_ent, min(10, remaining_steps // 2), req_facing=True)
                    if nav_tool is None:
                        continue
                    st_tool = sim_prefix(base_slot, nav_tool)
                    if st_tool is None:
                        continue
                    # Pick an applicable pickup action for tool_ent
                    pick_a = None
                    st_hold = None
                    for pa in pickup_acts:
                        if pa.args and pa.args[0] != tool_ent:
                            continue
                        pm, _pp, _pl, pd = self.planner._predict_best_mode(st_tool, pa, min_p=0.35)
                        if pm is not None:
                            cand_h = self.planner._simulate_slot_step(st_tool, pa, pm, pd)
                            if cand_h.edges != st_tool.edges:
                                pick_a = pa
                                st_hold = cand_h
                                break
                    if pick_a is None or st_hold is None:
                        continue
                    rem = remaining_steps - len(drop_pref) - len(nav_tool) - 2
                    if rem < 1:
                        continue
                    nav_tgt = nav_to(st_hold, tgt_ent, rem, req_facing=True)
                    if nav_tgt is None:
                        continue
                    self._probed_entity_cells[ck2] = self._probed_entity_cells.get(ck2, 0) + 1
                    return drop_pref + nav_tool + [pick_a] + nav_tgt + append_probe_with_orient_sweep(p_act)

        return None

    def _select_cold_start_action(self, slot: SlotState) -> ActionCall:
        """0-step fallback: rank immediate legal actions by Views3 view-disagreement + novelty within B_probe."""
        avail = slot.raw_state.available_actions
        sh = self._local_state_sig(slot)
        scored: list[tuple[float, int, ActionCall]] = []
        for idx, act in enumerate(avail):
            risk = self._estimated_probe_risk(act.act_id)
            if risk > self.probe_risk_budget:
                self.stats["risk_budget_rejections"] += 1
                continue
            ca = self.substrate.canon_act(act.act_id)
            local_cnt = self._ep_action_counts.get((ca, sh), 0)
            glob_cnt = self._global_act_counts.get(ca, 0)
            modes = self.planner._active_modes_for_action(act.act_id)
            if not modes:
                # Untried / unknown action gets high epistemic value!
                epist = 1.0
            else:
                z_u, z_v, z_ctx = self.substrate.encode_action_context(slot, act)
                epist = max(
                    (
                        self.substrate.predict_mode_applicability(m.slot_id, z_u, z_v, z_ctx)[2]
                        + max(0.0, self.substrate.predict_mode_applicability(m.slot_id, z_u, z_v, z_ctx)[0]
                              - self.substrate.predict_mode_applicability(m.slot_id, z_u, z_v, z_ctx)[1])
                    )
                    for m in modes
                )
            novelty = 2.0 / math.sqrt(1.0 + local_cnt) + 0.8 / math.sqrt(1.0 + glob_cnt)
            jitter = self._rng.uniform(0.0, 0.05)
            scored.append((novelty + epist + jitter, idx, act))

        if not scored:
            return self._rng.choice(avail)
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored[0][2]
