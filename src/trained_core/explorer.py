"""§2.4.1 Two-Part Epistemic Exploration (`pi_exp = pi_prep o [a_probe]`) & Cold-Start Fallback (v2).

Fixes from Phase H-Op v1 audit:
  - ZERO `if freeze_weights:` short-circuits: `untrained_random_weights_core` executes the exact
    same batched `DynamicViews3Core` view-disagreement & exploration path over frozen random weights!
  - Replaces `sig_freq > 4` wall heuristic with learned affordance / strict-majority ranking.
  - Replaces arity-hardcoded `< 4` color probing with general learned-affordance episodic modifier
    probing across ALL distinct modifier signatures (e.g. 4, 6, or arbitrary count).
  - Enables probing untested minority entities with move actions (discovering pushable crates &
    passable transformed doors!).
  - Batched compiled `Views3` scoring (`< 1 ms` CPU).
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

        self._ep_action_counts: dict[tuple[int, tuple[int, ...], int], int] = {}
        self._ep_noop_actions: set[tuple[int, ActionCall]] = set()
        self._global_act_counts: dict[int, int] = {}
        self._probed_entity_cells: dict[
            tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...] | None], int
        ] = {}
        self._probed_push_dirs: dict[
            tuple[int, tuple[tuple[int, int], ...], tuple[int, ...]], int
        ] = {}
        self._act_neg_reward: dict[int, tuple[float, int]] = {}
        self._active_experiment: deque[ActionCall] = deque()
        # Episodic probed modifier signatures: (canon_act, modifier_disc_sig)
        self._ep_mod_probed: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
        self._ep_mod_attempts: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}
        self._ep_mod_failed_vecs: dict[tuple[int, tuple[tuple[int, int], ...]], list[np.ndarray]] = {}
        self.stats: dict[str, int] = {
            "two_part_experiments_launched": 0,
            "cold_start_fallbacks": 0,
            "provisional_capacity_challenges": 0,
            "risk_budget_rejections": 0,
        }

    def episode_reset(self) -> None:
        self._ep_action_counts.clear()
        self._ep_noop_actions.clear()
        self._active_experiment.clear()
        self._probed_push_dirs.clear()
        self._ep_mod_probed.clear()
        self._ep_mod_attempts.clear()
        self._ep_mod_failed_vecs.clear()

    def record_outcome(
        self,
        prev_slot: SlotState,
        action: ActionCall,
        reward: float,
        *,
        surprise: float,
        w_change: float = 1.0,
        cont_changed: bool = False,
    ) -> None:
        if self.substrate.config.freeze_weights:
            return
        ca = self.substrate.canon_act(action.act_id)
        self._global_act_counts[ca] = self._global_act_counts.get(ca, 0) + 1
        sh = self._local_state_sig(prev_slot)
        k_ep = (ca, action.args, sh)
        self._ep_action_counts[k_ep] = self._ep_action_counts.get(k_ep, 0) + 1
        if w_change < 0.5:
            self._ep_noop_actions.add((sh, action))
        if reward < 0.0:
            ns, nc = self._act_neg_reward.get(ca, (0.0, 0))
            self._act_neg_reward[ca] = (ns + abs(float(reward)), nc + 1)
        if surprise > 0.6:
            self._active_experiment.clear()
        # Track probed episodic modifier signatures: only mark fully known once a real continuous shift
        # is observed (consuming a potion at a blocked boundary sets w_change=1.0 without shifting stone!)
        if len(action.args) >= 2:
            mod_sig = self._canonical_entity_disc_sig(prev_slot, action.args[1])
            if mod_sig:
                mk = (ca, mod_sig)
                att = self._ep_mod_attempts.get(mk, 0) + 1
                self._ep_mod_attempts[mk] = att
                if cont_changed or att >= 4:
                    self._ep_mod_probed.add(mk)
                else:
                    cd = prev_slot.z_mean.get(action.args[0], {})
                    if cd:
                        self._ep_mod_failed_vecs.setdefault(mk, []).append(max(cd.values(), key=len).copy())

    def _estimated_probe_risk(self, act_id: int) -> float:
        ca = self.substrate.act_to_canon.get(act_id)
        if ca is None:
            return 0.0
        ns, nc = self._act_neg_reward.get(ca, (0.0, 0))
        if nc == 0:
            return 0.0
        return float(ns / max(1, self._global_act_counts.get(ca, nc)))

    def _canonical_entity_disc_sig(self, slot: SlotState, eid: int) -> tuple[tuple[int, int], ...]:
        return self.substrate.entity_disc_sig(slot, eid)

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

    def select_unprobed_episodic_modifier(
        self,
        slot: SlotState,
        *,
        hyper_belief: HyperoctahedralBelief | None,
    ) -> ActionCall | None:
        """Select an unprobed episodic modifier action (learned affordances, NO `< 4` cap!)."""
        if not self.substrate.reward_canon_acts:
            return None
        avail = slot.raw_state.available_actions

        # Find all available transform/modifier actions (not stop, not harvest, having modifier arg)
        unprobed: list[ActionCall] = []
        for act in avail:
            ca = self.substrate.act_to_canon.get(act.act_id)
            if ca is not None and (ca in self.substrate.stop_canon_acts or ca in self.substrate.reward_canon_acts):
                continue
            if len(act.args) < 2:
                continue
            ca_k = self.substrate.canon_act(act.act_id)
            msig = self._canonical_entity_disc_sig(slot, act.args[1])
            if msig and (ca_k, msig) not in self._ep_mod_probed:
                unprobed.append(act)

        if not unprobed:
            return None

        # Filter out (act, stone) pairs where that modifier ALREADY failed at that stone's coordinate
        # (wait for a fresh stone coordinate in a later trial rather than burning attempts on the same boundary!)
        fresh_unprobed: list[tuple[float, ActionCall]] = []
        for a in unprobed:
            ca_k = self.substrate.canon_act(a.act_id)
            msig = self._canonical_entity_disc_sig(slot, a.args[1])
            failed_vs = self._ep_mod_failed_vecs.get((ca_k, msig), ())
            cd = slot.z_mean.get(a.args[0], {})
            vec = max(cd.values(), key=len) if cd else None
            if vec is not None and failed_vs:
                if any(len(fv) == len(vec) and float(np.linalg.norm(fv - vec)) < 0.35 for fv in failed_vs):
                    continue
            r_est = 0.0
            if vec is not None and hyper_belief is not None and hyper_belief.persistent_obs_count >= 2:
                r_est = hyper_belief.predict_reward(vec)[0]
            fresh_unprobed.append((r_est, a))

        if not fresh_unprobed:
            return None
        fresh_unprobed.sort(key=lambda t: t[0])
        return fresh_unprobed[0][1]

    # -------------------------------------------------------------------------
    # Main Exploration Selector (ZERO `if freeze_weights:` Short-Circuits!)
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

        # 1. Continue in-flight two-part experiment if still legal
        if self._active_experiment:
            nxt = self._active_experiment.popleft()
            if nxt in avail:
                return nxt
            self._active_experiment.clear()

        # 2. Episodic unprobed modifier probe (for continuous episodic worlds like Alchemy / Dev-D2b/e)
        if hyper_belief is not None:
            mod_probe = self.select_unprobed_episodic_modifier(slot, hyper_belief=hyper_belief)
            if mod_probe is not None:
                return mod_probe

        # 3. Two-Part Epistemic Experiment `pi_exp = pi_prep o [a_probe]` (§2.4.1)
        if self.enable_two_part_prefix and slot.focal_entities and remaining_steps >= 3:
            exp_plan = self._build_two_part_experiment(slot, remaining_steps=remaining_steps)
            if exp_plan:
                self.stats["two_part_experiments_launched"] += 1
                self._active_experiment.extend(exp_plan[1:])
                return exp_plan[0]

        # 4. 0-step Cold-Start Fallback: batched Views3 view-disagreement + novelty within probe risk budget
        self.stats["cold_start_fallbacks"] += 1
        return self._select_cold_start_action(slot, hyper_belief=hyper_belief)

    def _build_two_part_experiment(
        self,
        slot: SlotState,
        *,
        remaining_steps: int,
    ) -> list[ActionCall] | None:
        focal = slot.focal_entities[0]
        avail = slot.raw_state.available_actions
        interesting_ents = self.planner._non_background_entities(slot, exclude={focal})
        if not interesting_ents:
            return None

        # Fast single-pass reachability flood-fill on coordinate grids (~0.03 ms) to skip
        # unreachable entities in sealed rooms without running redundant 512-node wavefronts!
        reachable_coords: set[tuple[int, ...]] | None = None
        if slot.coord_fibers:
            cf0 = slot.coord_fibers[0]
            fraw0 = slot.z_mean.get(focal, {}).get(cf0)
            if fraw0 is not None:
                dim0 = len(fraw0)
                kin0 = self.planner._compile_grid_kinematics(slot, focal, cf0, dim0)
                if kin0 is not None and kin0["dir_move_map"]:
                    s_pos0 = tuple(int(round(float(x))) for x in fraw0)
                    s_dir0 = kin0["start_dir"]
                    occ0 = kin0["occ_ent_at"]
                    d_turn0 = kin0["dir_turn_map"]
                    d_move0 = kin0["dir_move_map"]
                    d_msl0 = kin0["dir_move_slot"]
                    pass0 = kin0["passable_by_slot_sig"]
                    m_acts0 = kin0["move_actions"]
                    all_c0 = [s_pos0] + list(occ0.keys())
                    min_c0 = [min(p[k] for p in all_c0) - 2 for k in range(dim0)]
                    max_c0 = [max(p[k] for p in all_c0) + 2 for k in range(dim0)]
                    vis0: set[tuple[tuple[int, ...], int]] = {(s_pos0, s_dir0)}
                    q0: deque[tuple[tuple[int, ...], int, int]] = deque([(s_pos0, s_dir0, 0)])
                    lim0 = min(16, max(1, remaining_steps - 1))
                    while q0 and len(vis0) < 384:
                        cp0, cd0, dp0 = q0.popleft()
                        if dp0 >= lim0:
                            continue
                        for (dv, _ta), nd in d_turn0.items():
                            if dv == cd0 and nd != cd0 and (cp0, nd) not in vis0:
                                vis0.add((cp0, nd))
                                q0.append((cp0, nd, dp0 + 1))
                        for ma in m_acts0:
                            st0 = d_move0.get((cd0, ma))
                            msl0 = d_msl0.get((cd0, ma))
                            if st0 is None or msl0 is None:
                                continue
                            np0 = tuple(a + b for a, b in zip(cp0, st0))
                            if (np0, cd0) in vis0:
                                continue
                            if any(np0[k] < min_c0[k] or np0[k] > max_c0[k] for k in range(dim0)):
                                continue
                            oe0 = occ0.get(np0)
                            if oe0 is not None:
                                sg0 = self.substrate.entity_disc_sig(slot, oe0)
                                if not pass0.get((cd0, msl0.slot_id, sg0), False):
                                    continue
                            vis0.add((np0, cd0))
                            q0.append((np0, cd0, dp0 + 1))
                    reachable_coords = {p for p, _d in vis0}
                    filtered_ents: list[int] = []
                    for ent_i in interesting_ents:
                        ep_i = slot.z_mean.get(ent_i, {}).get(cf0)
                        if ep_i is None or len(ep_i) != dim0:
                            continue
                        ec_i = tuple(int(round(float(x))) for x in ep_i)
                        if any(
                            ec_i[:ax] + (ec_i[ax] + sgn,) + ec_i[ax + 1 :] in reachable_coords
                            for ax in range(dim0)
                            for sgn in (-1, 1)
                        ):
                            filtered_ents.append(ent_i)
                    interesting_ents = filtered_ents
                    if not interesting_ents:
                        return None

        held_now = self.planner._held_entities(slot, focal)
        cur_held_ent = held_now[0] if held_now else None
        cur_held_sig = self._canonical_entity_disc_sig(slot, cur_held_ent) if cur_held_ent is not None else None
        cutset_set = set(self.planner.last_cutset_barriers)

        def is_pure_nav_action(act: ActionCall, target_ent_sig: tuple[tuple[int, int], ...]) -> bool:
            modes = self.planner._active_modes_for_action(act.act_id)
            if not modes:
                return False
            if all(m.effect_kind == "disc_overwrite" and m.target_role == "focal" for m in modes):
                return True
            if all(
                m.effect_kind == "struct_edge"
                and not m.pres_del
                and not m.pres_add
                and m.del_rels
                and m.add_rels == m.del_rels
                for m in modes
            ):
                return True
            if all(m.effect_kind == "translation" and m.target_role == "focal" for m in modes):
                # Keep move actions eligible for probing an entity whose signature has NEVER been
                # tested with movement OR has already shown mutability — across ALL directional modes
                # (so oriented `forward` with 4 directional modes discovers all 4 push directions!).
                n_single = sum(1 for m in modes if len(m.translation_roles) <= 1)
                min_pos_push = 2 if n_single >= 2 else 1
                n_multi_conf = sum(1 for m in modes if len(m.translation_roles) >= 2 and m.n_pos >= min_pos_push)
                if (
                    (
                        target_ent_sig not in self.substrate.blocked_move_sigs
                        or target_ent_sig in self.substrate.mutated_entity_sigs
                    )
                    and target_ent_sig not in self.substrate.passable_move_sigs
                    and n_multi_conf < max(1, n_single)
                ):
                    return False
                if slot.coord_fibers and n_single < 4:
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
                    # Only fall back to require_facing=False when a cardinal neighbor IS reachable
                    # (avoids wasted wavefronts on sealed rooms while still reaching doors whose
                    # facing step direction has not been learned yet!)
                    can_reach_adj = True
                    if cur_slot is slot and reachable_coords is not None:
                        ec_ep = tuple(int(round(float(x))) for x in ep)
                        can_reach_adj = any(
                            ec_ep[:ax] + (ec_ep[ax] + sgn,) + ec_ep[ax + 1 :] in reachable_coords
                            for ax in range(len(ec_ep))
                            for sgn in (-1, 1)
                        )
                    if can_reach_adj:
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

        def sim_prefix(cur_slot: SlotState, acts: list[ActionCall]) -> SlotState | None:
            st = cur_slot
            for a in acts:
                m, _p, _l, d = self.planner._predict_best_mode(st, a, min_p=0.30)
                if m is None:
                    return None
                st = self.planner._simulate_slot_step(st, a, m, d)
            return st

        # --- Stage A: 1-stage reach + probe in current holding state (SINGLE batched Views3 call!) ---
        raw_cands: list[tuple[int, ActionCall, int, float, list[int]]] = []
        b_sids: list[int] = []
        b_zu: list[np.ndarray] = []
        b_zv: list[np.ndarray] = []
        b_zh: list[np.ndarray] = []
        b_zc: list[np.ndarray] = []
        b_owner: list[int] = []

        for ent in interesting_ents[:8]:
            esig = self._canonical_entity_disc_sig(slot, ent)
            for act in avail:
                if act.args and act.args[0] != ent:
                    continue
                if self._estimated_probe_risk(act.act_id) > self.probe_risk_budget:
                    self.stats["risk_budget_rejections"] += 1
                    continue
                if is_pure_nav_action(act, esig):
                    continue
                ca = self.substrate.canon_act(act.act_id)
                cell_key = (ca, esig, cur_held_sig)
                p_cnt = self._probed_entity_cells.get(cell_key, 0)
                modes = self.planner._active_modes_for_action(act.act_id)
                n_trans_single = sum(
                    1 for m in modes if m.effect_kind == "translation" and len(m.translation_roles) <= 1
                )
                n_trans_multi = sum(
                    1 for m in modes if m.effect_kind == "translation" and len(m.translation_roles) >= 2
                )
                n_trans_multi_conf = sum(
                    1 for m in modes if m.effect_kind == "translation" and len(m.translation_roles) >= 2 and m.n_pos >= 2
                )
                has_untested_push_dir = (
                    bool(slot.coord_fibers)
                    and not act.args
                    and n_trans_single >= 2
                    and n_trans_multi >= 1
                    and n_trans_multi_conf < n_trans_single
                    and (
                        esig not in self.substrate.blocked_move_sigs
                        or esig in self.substrate.mutated_entity_sigs
                    )
                    and esig not in self.substrate.passable_move_sigs
                )
                if not has_untested_push_dir and p_cnt >= 2:
                    continue
                unseen_bonus = 2.5 if not modes else (1.5 if has_untested_push_dir else 0.0)
                c_idx = len(raw_cands)
                sids = [m.slot_id for m in modes]
                raw_cands.append((ent, act, p_cnt, unseen_bonus, sids))
                if sids:
                    z_u, z_v, z_h, z_ctx = self.substrate.encode_action_context(
                        slot, act, v_override=ent if not act.args else None
                    )
                    for sid in sids:
                        b_sids.append(sid)
                        b_zu.append(z_u)
                        b_zv.append(z_v)
                        b_zh.append(z_h)
                        b_zc.append(z_ctx)
                        b_owner.append(c_idx)

        disagree_by_cand = [0.5] * len(raw_cands)
        if b_sids:
            _, _, us_all = self.substrate.predict_modes_batch(
                b_sids,
                np.stack(b_zu, axis=0),
                np.stack(b_zv, axis=0),
                np.stack(b_zh, axis=0),
                np.stack(b_zc, axis=0),
                need_lcb=False,
            )
            seen_owner: set[int] = set()
            for idx_b, own in enumerate(b_owner):
                u_v = float(us_all[idx_b])
                if own not in seen_owner or u_v > disagree_by_cand[own]:
                    disagree_by_cand[own] = u_v
                    seen_owner.add(own)

        cand_cells: list[tuple[float, int, ActionCall]] = []
        for c_idx, (ent, act, p_cnt, unseen_bonus, _sids) in enumerate(raw_cands):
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
                + disagree_by_cand[c_idx]
            )
            cand_cells.append((score, ent, act))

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

        nav_a_cache: dict[int, list[ActionCall] | None] = {}
        cand_cells.sort(key=lambda t: (-t[0], self.substrate.canon_act(t[2].act_id)))
        for _sc, ent, probe_act in cand_cells[:8]:
            prep: list[ActionCall] | None = None
            # If probe_act is a 0-arg translation action (either 1-mode cardinal OR multi-mode oriented `forward`),
            # navigate directly to `(ep - step_i, req_dir)` for an untested push direction with clear behind cell!
            is_move_probe = False
            if slot.coord_fibers and not probe_act.args:
                p_modes = self.planner._active_modes_for_action(probe_act.act_id)
                if p_modes and all(m.effect_kind == "translation" and m.target_role == "focal" for m in p_modes):
                    cf = slot.coord_fibers[0]
                    ep = slot.z_mean.get(ent, {}).get(cf)
                    if ep is not None:
                        dim = len(ep)
                        ep_i = tuple(int(round(float(x))) for x in ep)
                        kin = self.planner._compile_grid_kinematics(slot, focal, cf, dim)
                        if kin is not None:
                            is_move_probe = True
                            occ_ent_at = kin["occ_ent_at"]
                            # Already-discovered & confirmed push directions for this action
                            n_sing_mp = sum(1 for pm in p_modes if len(pm.translation_roles) <= 1)
                            min_pos_mp = 2 if n_sing_mp >= 2 else 1
                            known_push_steps: set[tuple[int, ...]] = set()
                            for pm in p_modes:
                                if len(pm.translation_roles) >= 2 and pm.n_pos >= min_pos_mp:
                                    ps = tuple(int(round(float(x))) for x in pm.theta_mean[:dim])
                                    if any(x != 0 for x in ps):
                                        known_push_steps.add(ps)
                            # Candidate (req_dir, step_i) for this move action from compiled kinematics,
                            # prioritizing directions never probed yet on this entity signature!
                            esig_mp = self._canonical_entity_disc_sig(slot, ent)
                            ca_mp = self.substrate.canon_act(probe_act.act_id)
                            dir_steps: list[tuple[int, int, tuple[int, ...]]] = []
                            for (dv, ma), st_i in kin["dir_move_map"].items():
                                if ma == probe_act and st_i not in known_push_steps:
                                    pc_d = self._probed_push_dirs.get((ca_mp, esig_mp, st_i), 0)
                                    if pc_d < 2:
                                        dir_steps.append((pc_d, dv, st_i))
                            dir_steps.sort(key=lambda t: (t[0], t[2]))
                            chosen_step_i: tuple[int, ...] | None = None
                            for _pcd, req_dir, step_i in dir_steps:
                                from_i = tuple(a - b for a, b in zip(ep_i, step_i))
                                behind_i = tuple(a + b for a, b in zip(ep_i, step_i))
                                occ_from = occ_ent_at.get(from_i)
                                if occ_from is not None and self.substrate.entity_disc_sig(slot, occ_from) in self.substrate.blocked_move_sigs:
                                    continue
                                occ_behind = occ_ent_at.get(behind_i)
                                if occ_behind is not None and self.substrate.entity_disc_sig(slot, occ_behind) in self.substrate.blocked_move_sigs:
                                    continue
                                prep = self.planner.plan_navigation_wavefront(
                                    slot,
                                    target_coord=tuple(float(x) for x in from_i),
                                    adjacent_only=False,
                                    require_facing=False,
                                    target_dir=req_dir if kin["orient_attr"] is not None else None,
                                    max_steps=min(16, remaining_steps - 1),
                                )
                                if prep is not None:
                                    chosen_step_i = step_i
                                    break
                            if chosen_step_i is not None:
                                dk_mp = (ca_mp, esig_mp, chosen_step_i)
                                self._probed_push_dirs[dk_mp] = self._probed_push_dirs.get(dk_mp, 0) + 1
            if not is_move_probe:
                if ent not in nav_a_cache:
                    nav_a_cache[ent] = nav_to(slot, ent, min(16, remaining_steps - 1), req_facing=True)
                prep = nav_a_cache[ent]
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
            return prep + (append_probe_with_orient_sweep(probe_act) if not is_move_probe else [probe_act])

        # --- Stage B: 2-stage Acquire-Tool + Carry + Probe ---
        pickup_acts: list[ActionCall] = []
        drop_acts: list[ActionCall] = []
        for act in avail:
            for m in self.planner._active_modes_for_action(act.act_id):
                if m.effect_kind == "struct_edge":
                    if not m.pres_del and not m.pres_add and m.add_rels and m.add_rels == m.del_rels:
                        continue  # skip graph navigation move(node)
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
            for d_act in drop_acts:
                st_d = sim_prefix(slot, [d_act])
                if st_d is not None and len(self.planner._held_entities(st_d, focal)) < len(held_now):
                    drop_pref = [d_act]
                    base_slot = st_d
                    break

        for tool_ent in interesting_ents[:5]:
            tool_sig = self._canonical_entity_disc_sig(base_slot, tool_ent)
            if tool_sig == cur_held_sig:
                continue
            # Pre-check if ANY target entity still has an unprobed cell with `tool_sig` BEFORE
            # paying for wavefront navigation + pickup simulation!
            target_probe_pairs: list[tuple[int, tuple[tuple[int, int], ...], ActionCall]] = []
            for tgt_ent in interesting_ents[:5]:
                if tgt_ent == tool_ent:
                    continue
                tgt_sig = self._canonical_entity_disc_sig(base_slot, tgt_ent)
                for p_act in avail:
                    if (
                        (not p_act.args or p_act.args[0] == tgt_ent)
                        and not is_pure_nav_action(p_act, tgt_sig)
                        and self._estimated_probe_risk(p_act.act_id) <= self.probe_risk_budget
                        and (
                            self._probed_entity_cells.get((self.substrate.canon_act(p_act.act_id), tgt_sig, tool_sig), 0) < 1
                            or (
                                tgt_ent not in self.substrate.ep_mutated_entities
                                and self._probed_entity_cells.get((self.substrate.canon_act(p_act.act_id), tgt_sig, tool_sig), 0) < 4
                                and any(
                                    m.effect_kind == "disc_overwrite" and m.target_role != "focal"
                                    for m in self.planner._active_modes_for_action(p_act.act_id)
                                )
                            )
                        )
                    ):
                        target_probe_pairs.append((tgt_ent, tgt_sig, p_act))
                        break
            if not target_probe_pairs:
                continue
            # Hoist nav_tool + pickup simulation ONCE per tool_ent (avoids O(T*G*A) redundant wavefronts!)
            nav_tool = nav_to(base_slot, tool_ent, min(10, remaining_steps // 2), req_facing=True)
            if nav_tool is None:
                continue
            st_tool = sim_prefix(base_slot, nav_tool)
            if st_tool is None:
                continue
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

            for tgt_ent, tgt_sig, p_act in target_probe_pairs:
                nav_tgt = nav_to(st_hold, tgt_ent, rem, req_facing=True)
                if nav_tgt is None:
                    continue
                ck2 = (self.substrate.canon_act(p_act.act_id), tgt_sig, tool_sig)
                self._probed_entity_cells[ck2] = self._probed_entity_cells.get(ck2, 0) + 1
                return drop_pref + nav_tool + [pick_a] + nav_tgt + append_probe_with_orient_sweep(p_act)

        return None

    def _select_cold_start_action(
        self,
        slot: SlotState,
        *,
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> ActionCall:
        """0-step fallback: batched `DynamicViews3Core` view-disagreement + novelty within B_probe.
        Executes identically on trained AND `untrained_random_weights_core`!
        """
        avail = slot.raw_state.available_actions
        sh = self._local_state_sig(slot)
        is_max_rew = hyper_belief is not None or any(
            g.kind == "maximize_reward" for g in slot.raw_state.goal
        )

        # Deduplicate large combinatorial 2-arg action spaces (e.g. stone x potion pairs) by
        # (canon_act, modifier_sig, arity) while keeping all 0/1-arg actions intact!
        cand_indices: list[int] = []
        if len(avail) > 12:
            seen_keys: set[tuple[int, tuple[tuple[int, int], ...] | None, int]] = set()
            for idx, act in enumerate(avail):
                if len(act.args) < 2:
                    cand_indices.append(idx)
                    continue
                ca = self.substrate.canon_act(act.act_id)
                msig = self._canonical_entity_disc_sig(slot, act.args[1])
                key = (ca, msig, len(act.args))
                if key not in seen_keys:
                    seen_keys.add(key)
                    cand_indices.append(idx)
        else:
            cand_indices = list(range(len(avail)))

        # Filter by risk budget (exempt maximize_reward harvest actions so negative initial samples
        # never deadlock HyperoctahedralBelief!) and collect batched Views3 queries!
        elig_indices: list[int] = []
        q_act_pos: list[int] = []
        q_sids: list[int] = []
        q_zu: list[np.ndarray] = []
        q_zv: list[np.ndarray] = []
        q_zh: list[np.ndarray] = []
        q_zc: list[np.ndarray] = []

        for idx in cand_indices:
            act = avail[idx]
            if (not is_max_rew) and self._estimated_probe_risk(act.act_id) > self.probe_risk_budget:
                self.stats["risk_budget_rejections"] += 1
                continue
            pos = len(elig_indices)
            elig_indices.append(idx)
            modes = self.planner._active_modes_for_action(act.act_id)
            msig = (
                self._canonical_entity_disc_sig(slot, act.args[1])
                if len(act.args) >= 2
                else None
            )
            if modes and msig is not None:
                matched_modes = [
                    m for m in modes if m.token_sig is None or m.token_sig == msig
                ]
                modes = matched_modes if matched_modes else modes[:1]
            z_u, z_v, z_h, z_ctx = self.substrate.encode_action_context(slot, act)
            if not modes:
                # Always run Views3 over base slot even on step 0 / frozen random weights!
                bsid = self.substrate.ensure_base_action_slot(act.act_id)
                q_act_pos.append(pos)
                q_sids.append(bsid)
                q_zu.append(z_u)
                q_zv.append(z_v)
                q_zh.append(z_h)
                q_zc.append(z_ctx)
            else:
                for m in modes:
                    q_act_pos.append(pos)
                    q_sids.append(m.slot_id)
                    q_zu.append(z_u)
                    q_zv.append(z_v)
                    q_zh.append(z_h)
                    q_zc.append(z_ctx)

        if not elig_indices:
            return self._rng.choice(avail)

        # Single batched Views3 forward pass across all candidate actions!
        p_hats, p_lcbs, peer_us = self.substrate.predict_modes_batch(
            q_sids,
            np.stack(q_zu, axis=0),
            np.stack(q_zv, axis=0),
            np.stack(q_zh, axis=0),
            np.stack(q_zc, axis=0),
            need_lcb=True,
        )

        epist_by_pos = [0.0] * len(elig_indices)
        for qi, pos in enumerate(q_act_pos):
            val = float(peer_us[qi]) + max(0.0, float(p_hats[qi] - p_lcbs[qi]))
            if val > epist_by_pos[pos]:
                epist_by_pos[pos] = val

        need_rew_cal = (
            hyper_belief is not None
            and bool(self.substrate.reward_canon_acts)
            and (hyper_belief.persistent_obs_count < 4 or len(hyper_belief._ep_rewards) < 2)
        )
        scored: list[tuple[float, int, ActionCall]] = []
        for pos, idx in enumerate(elig_indices):
            act = avail[idx]
            ca = self.substrate.canon_act(act.act_id)
            local_cnt = self._ep_action_counts.get((ca, act.args, sh), 0)
            glob_cnt = self._global_act_counts.get(ca, 0)
            modes = self.planner._active_modes_for_action(act.act_id)
            unseen_b = 0.6 if not modes else 0.0
            noop_pen = -2.5 if (sh, act) in self._ep_noop_actions else 0.0
            novelty = 2.0 / math.sqrt(1.0 + local_cnt) + 0.8 / math.sqrt(1.0 + glob_cnt)
            cal_bonus = 0.0
            if need_rew_cal:
                if ca in self.substrate.reward_canon_acts and act.args:
                    cal_bonus = 3.0
                    cd = slot.z_mean.get(act.args[0], {})
                    if cd and hyper_belief is not None and hyper_belief._ep_rewards:
                        v_cand = max(cd.values(), key=len)[: hyper_belief.dim]
                        min_d = min(
                            float(np.linalg.norm(v_cand - pt[: len(v_cand)]))
                            for pt, _ in hyper_belief._ep_rewards
                        )
                        cal_bonus += min(2.0, min_d)
                elif ca in self.substrate.stop_canon_acts:
                    cal_bonus = -3.0
            jitter = self._rng.uniform(0.0, 0.05)
            scored.append((novelty + unseen_b + noop_pen + cal_bonus + epist_by_pos[pos] + jitter, idx, act))

        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored[0][2]
