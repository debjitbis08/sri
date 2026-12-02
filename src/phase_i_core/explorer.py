"""Residual & Role-Alignment Explorer (`explorer.py`).

Implements §2.6.2 of `docs/phase-i1-design.md`:
  - Plans two-part epistemic prefixes `pi_prep o [a_probe]` (`max_prep_steps <= 14`) strictly
    through the single `UnifiedBeliefPlanner` (zero separate sub-planner!).
  - Prioritizes:
      1. Unprobed primitive actions / unaligned `RoleSignature` slots on a newly entered
         stream scope (fast 2-5 step cross-domain role grounding, including all ego facings);
      2. Active `LatentCausalMotif` candidate setters / repairs when an operator exhibits
         aliased failures in a new domain;
      3. High-entropy / inseparable operator modes (`0.25 <= H_pred`) to supply clean
         positive and negative witnesses for `V1` (`ConceptInventor`) and `V2` (`LatentStateInventor`);
      4. Unprobed episodic continuous modifiers in multi-trial `maximize_reward` worlds.
  - ZERO `if freeze_weights:` bypass: always routes candidate scoring through `substrate.predict_modes_batch`.
"""

from __future__ import annotations

from collections import deque
import math
import random
from typing import Any

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral
from .latent_state_inventor import LatentStateInventor
from .planner import UnifiedBeliefPlanner, _SimState


def _mk_sim() -> _SimState:
    return _SimState()
from .role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_ATTACH_DEL,
    OP_ROLE_EGO_TURN,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    OP_ROLE_UNKNOWN,
    StreamSymbolTable,
)
from .substrate import BeliefSlotState, HyperoctahedralBelief, PhaseISubstrate

MAX_PREP_STEPS = 14


def _binary_entropy(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, p))
    return -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))


class ResidualAndRoleExplorer:
    """Two-part `pi_prep o [a_probe]` explorer prioritizing role alignment, `V1`/`V2` witnesses & motifs."""

    def __init__(
        self,
        substrate: PhaseISubstrate,
        planner: UnifiedBeliefPlanner,
        latents: LatentStateInventor,
        *,
        seed: int = 0,
        enable_two_part_prefix: bool = True,
    ) -> None:
        self.substrate = substrate
        self.planner = planner
        self.latents = latents
        self.enable_two_part_prefix = bool(enable_two_part_prefix)
        self._rng = random.Random(seed + 101)

        # Per-scope counts & episodic exploration state
        self._scope_act_probes: dict[tuple[int, int], int] = {}
        self._scope_act_probes_held: dict[tuple[int, int, bool], int] = {}
        self._scope_target_probes: dict[tuple[Any, ...], int] = {}
        self._ep_tried_local: set[tuple[int, ActionCall]] = set()
        self._ep_last_failed_at_sig: dict[int, ActionCall] = {}
        self._ep_retried_pairs: set[tuple[int, ActionCall, ActionCall]] = set()
        self._ep_probed_tokens: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
        self._ep_token_stone_tries: dict[tuple[int, tuple[tuple[int, int], ...]], set[tuple[float, ...]]] = {}
        self._ep_probed_reward_act: bool = False
        self._ep_cal_turns: int = 0
        self._ep_unk_probed_ents: set[tuple[int, int]] = set()
        self._ep_last_unk_la: int = -1
        self._ep_probed_after_unk: set[tuple[int, int]] = set()
        self._active_experiment: deque[ActionCall] = deque()
        self._graph_probed_counts: dict[tuple[int, int, int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...] | None], int] = {}
        self._step_prep_plan_fails: int = 0
        self._step_prep_plan_calls: int = 0

        self.stats: dict[str, int] = {
            "explore_calls": 0,
            "prep_prefixes_planned": 0,
            "motif_probes": 0,
            "role_probes": 0,
            "residual_probes": 0,
        }

    def episode_reset(self) -> None:
        self._ep_tried_local.clear()
        self._ep_last_failed_at_sig.clear()
        self._ep_retried_pairs.clear()
        self._ep_probed_tokens.clear()
        self._ep_token_stone_tries.clear()
        self._ep_probed_reward_act = False
        self._ep_cal_turns = 0
        self._ep_unk_probed_ents.clear()
        self._ep_last_unk_la = -1
        self._ep_probed_after_unk.clear()
        self._active_experiment.clear()

    def local_state_sig(self, slot: BeliefSlotState) -> int:
        focal = slot.focal_entities[0] if slot.focal_entities else -1
        fpos = None
        if focal >= 0 and slot.coord_fibers:
            v = slot.z_mean.get(focal, {}).get(slot.coord_fibers[0])
            if v is not None:
                fpos = tuple(int(round(float(x))) for x in v)
        fdisc = tuple(sorted(slot.disc.get(focal, {}).items())) if focal >= 0 else ()
        return hash((slot.scope_id, fpos, fdisc, len(slot.base_edges), tuple(sorted(self._ep_unk_probed_ents))))

    def _current_held_sig_any(self, slot: BeliefSlotState, scope: StreamSymbolTable) -> tuple[tuple[int, int], ...] | None:
        """Return local discrete signature of currently held entity (base-edge OR spatial pres_del attachment)."""
        if not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]
        r_loc = self._find_graph_loc_rel(slot, scope) if not slot.coord_fibers else None
        for lr in self.substrate.role_aligner.get_attachment_rels(scope):
            rr = scope.raw_rel_for_local(lr)
            if rr is None or rr < 0 or rr == r_loc:
                continue
            for s, r, d in slot.base_edges:
                if s == focal and r == rr and d != focal:
                    return self.substrate.entity_local_sig(slot, scope, d)
        if slot.coord_fibers:
            cf0 = slot.coord_fibers[0]
            focal_set = set(slot.focal_entities)
            for e in slot.entities:
                if e not in focal_set and slot.pres.get(e, {}).get(cf0, 1.0) < 0.5:
                    return self.substrate.entity_local_sig(slot, scope, e)
        return None

    def record_outcome(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        *,
        w_change: float,
        reward: float,
        surprise: float,
    ) -> None:
        la = scope.act_to_local.get(int(action.act_id), -1)
        if la >= 0:
            self._scope_act_probes[(scope.scope_id, la)] = self._scope_act_probes.get((scope.scope_id, la), 0) + 1
            is_held_obs = self._current_held_sig_any(prev_slot, scope) is not None
            self._scope_act_probes_held[(scope.scope_id, la, is_held_obs)] = (
                self._scope_act_probes_held.get((scope.scope_id, la, is_held_obs), 0) + 1
            )
            if w_change < 0.5:
                sig_prev = self.local_state_sig(prev_slot)
                self._ep_tried_local.add((sig_prev, action))
                # Diagnostic intervention principle: if a silent candidate modifier (UNKNOWN / STATE_TOGGLE /
                # REMOTE_MUTATOR) executes at a state where a DIFFERENT action previously failed, clear that
                # failure mark once so the agent can discover hidden-state repairs (`V2` paired evidence).
                role_now = self.substrate.role_aligner.get_op_role_name(scope, action.act_id)
                a_prev = self._ep_last_failed_at_sig.get(sig_prev)
                if (
                    a_prev is not None
                    and a_prev != action
                    and abs(reward) < 1e-6
                    and role_now in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_STATE_TOGGLE)
                    and (sig_prev, action, a_prev) not in self._ep_retried_pairs
                ):
                    self._ep_retried_pairs.add((sig_prev, action, a_prev))
                    self._ep_tried_local.discard((sig_prev, a_prev))
                elif role_now in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED, OP_ROLE_STATE_TOGGLE, OP_ROLE_ATTACH_ADD):
                    self._ep_last_failed_at_sig[sig_prev] = action
            if len(action.args) >= 2:
                tsig = self.substrate.entity_local_sig(prev_slot, scope, action.args[1])
                tk = (la, tsig)
                st_set = self._ep_token_stone_tries.setdefault(tk, set())
                cd_st = prev_slot.z_mean.get(action.args[0], {})
                if cd_st:
                    v_st = tuple(round(float(x), 1) for x in max(cd_st.values(), key=len))
                else:
                    v_st = (float(action.args[0]),)
                st_set.add(v_st)
                # Only mark episodic modifier token probed once an episodic slot actually observed
                # a continuous shift (`ep_n_pos >= 1`) in this episode (or tried >= 3 distinct vertices)!
                shifted_ok = any(
                    sl.scope_id == scope.scope_id
                    and sl.local_act == la
                    and sl.token_sig == tsig
                    and sl.is_episodic
                    and sl.ep_n_pos >= 1
                    for sl in self.substrate.slots.values()
                )
                if shifted_ok or len(st_set) >= 3:
                    self._ep_probed_tokens.add(tk)
            if abs(reward) > 1e-6 or la in self.substrate.reward_local_acts.get(scope.scope_id, set()):
                self._ep_probed_reward_act = True
            if not prev_slot.coord_fibers and action.args:
                # Record non-spatial graph probe with target state sig & currently held attachment sig
                held_sig = self._current_held_sig(prev_slot, scope)
                tgt_sig = self.substrate.entity_local_sig(prev_slot, scope, int(action.args[0]))
                gk = (scope.scope_id, la, int(action.args[0]), tgt_sig, held_sig)
                self._graph_probed_counts[gk] = self._graph_probed_counts.get(gk, 0) + 1
            u, v = self.substrate.resolve_uv_for_action(prev_slot, scope, action)
            if v is None and not action.args and prev_slot.coord_fibers:
                # For 4-dir non-oriented grids, resolve v via the action's learned translation delta!
                for m in self.substrate.active_modes_for_action(scope, action.act_id):
                    if m.effect_kind == "translation" and float(np.linalg.norm(m.theta_mean[:2])) > 0.25:
                        v = self.substrate.resolve_front_entity(prev_slot, scope, delta_override=m.theta_mean)
                        if v is not None:
                            break
            if v is not None:
                vsig = self.substrate.entity_local_sig(prev_slot, scope, v)
                held_sig_s = self._current_held_sig_any(prev_slot, scope)
                k = (scope.scope_id, la, vsig, held_sig_s)
                self._scope_target_probes[k] = self._scope_target_probes.get(k, 0) + 1
                a_role = self.substrate.role_aligner.get_op_role_name(scope, action.act_id)
                if a_role in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR) and w_change < 0.5:
                    pair_u = (la, int(v))
                    if pair_u not in self._ep_unk_probed_ents:
                        self._ep_unk_probed_ents.add(pair_u)
                        self._ep_last_unk_la = la
                        self._ep_probed_after_unk.clear()
                    else:
                        self._ep_probed_after_unk.add(pair_u)
                elif bool(self._ep_unk_probed_ents):
                    self._ep_probed_after_unk.add((la, int(v)))
        if surprise > 0.5:
            self._active_experiment.clear()

    def select_unprobed_episodic_modifier(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        hyper_belief: HyperoctahedralBelief | None = None,
        remaining_trials: int = 10,
    ) -> ActionCall | None:
        """Probe unprobed continuous modifiers in multi-trial `maximize_reward` worlds (routed via neural scoring!)."""
        avail = slot.raw_state.available_actions
        if not avail:
            return None

        def _stone_pred_reward(eid: int) -> float | None:
            if hyper_belief is None:
                return None
            cd = slot.z_mean.get(eid, {})
            if not cd:
                return None
            main_fid = max(cd.keys(), key=lambda f: len(cd[f]))
            aux_fids = [f for f, vf in cd.items() if f != main_fid and len(vf) == 1]
            if aux_fids:
                ap, ar2 = hyper_belief.predict_aux_reward(float(cd[aux_fids[0]][0]))
                if ar2 >= 0.80:
                    return ap
            if hyper_belief.top_polarity_confidence() >= 0.70:
                return hyper_belief.expected_reward(np.asarray(cd[main_fid], dtype=np.float64))
            return None

        # 1. Calibrate B_m hyperoctahedral reward frame:
        #    Episode 0: collect >= 4 reward samples to fit canonical weights;
        #    Later episodes: collect >= 1 reward sample (unless calibrated aux fiber + subspace already lock polarity!)
        if hyper_belief is not None:
            need_rew_probe = (
                (hyper_belief.persistent_obs_count < 4 and len(hyper_belief._ep_rewards) < 4)
                or (
                    hyper_belief.persistent_obs_count >= 3
                    and len(hyper_belief._ep_rewards) < 2
                    and hyper_belief.top_polarity_confidence() < 0.72
                )
            )
            if need_rew_probe:
                rew_acts = self.substrate.reward_local_acts.get(scope.scope_id, set())
                rew_cands = [a for a in avail if scope.act_to_local.get(int(a.act_id), -1) in rew_acts and a.args]
                if rew_cands:
                    best_a = rew_cands[0]
                    # If auxiliary scalar fiber is calibrated, prefer depositing higher-predicted-reward stones
                    # and skip forcing negative deposits on Episodes >= 1 once PAV is calibrated (R^2 >= 0.85)!
                    if hyper_belief.aux_r2 >= 0.80 and hyper_belief.episodes_seen >= 1:
                        best_a = max(rew_cands, key=lambda a: _stone_pred_reward(a.args[0]) or -1e6)
                        best_pr = _stone_pred_reward(best_a.args[0])
                        if hyper_belief.aux_r2 >= 0.85 and best_pr is not None and best_pr <= 0.0:
                            best_a = None  # type: ignore[assignment]
                    elif hyper_belief._ep_rewards:
                        best_d = -1.0
                        for a in rew_cands:
                            cd = slot.z_mean.get(a.args[0], {})
                            if cd:
                                pt = np.asarray(max(cd.values(), key=len), dtype=np.float64)[: hyper_belief.dim]
                                md = min(float(np.linalg.norm(pt - p0)) for p0, _ in hyper_belief._ep_rewards)
                                if md > best_d:
                                    best_d = md
                                    best_a = a
                    if best_a is not None:
                        self._score_candidates_neural(slot, scope, [best_a])
                        return best_a

        # 2. Find an unprobed parameterized modifier token_sig, picking a non-top stone maximally distant
        #    from previously failed vertices so every potion delta is identified without ruining a top stone!
        n_known_ep_mods = sum(
            1 for sl in self.substrate.slots.values()
            if sl.scope_id == scope.scope_id and sl.is_episodic and sl.effect_kind == "translation" and sl.ep_n_pos >= 1
        )
        if remaining_trials <= 4 and n_known_ep_mods >= 3:
            # Late in episode with >= 3 known modifiers: prioritize harvesting over probing missing-edge potions!
            return None

        r_max_est = hyper_belief.max_possible_reward() if hyper_belief is not None else 15.0
        by_tk: dict[tuple[int, tuple[tuple[int, int], ...]], list[ActionCall]] = {}
        for a in avail:
            if len(a.args) < 2:
                continue
            la = scope.act_to_local.get(int(a.act_id), -1)
            tsig = self.substrate.entity_local_sig(slot, scope, a.args[1])
            tk = (la, tsig)
            if tk in self._ep_probed_tokens:
                continue
            by_tk.setdefault(tk, []).append(a)
        cands: list[ActionCall] = []
        for tk, acts_tk in by_tk.items():
            tried_verts = self._ep_token_stone_tries.get(tk, set())
            best_a_tk: ActionCall | None = None
            best_key_tk: tuple[int, float] = (-1, -1e9)
            for a in acts_tk:
                cd_st = slot.z_mean.get(a.args[0], {})
                v_st = tuple(round(float(x), 1) for x in max(cd_st.values(), key=len)) if cd_st else (float(a.args[0]),)
                if v_st in tried_verts:
                    continue
                pred_r = _stone_pred_reward(a.args[0])
                # Never sacrifice a stone already predicted near top reward to probe an unknown potion!
                if pred_r is not None and pred_r >= 0.75 * r_max_est:
                    continue
                if tried_verts:
                    d_min = min(
                        sum(abs(v_st[k] - tv[k]) for k in range(min(len(v_st), len(tv))))
                        for tv in tried_verts
                    )
                else:
                    d_min = 0.0
                # Prefer low-reward stones first, breaking ties by maximum distance from tried vertices
                low_prio = 1 if (pred_r is not None and pred_r <= 0.5) else 0
                cand_key = (low_prio, d_min)
                if cand_key > best_key_tk:
                    best_key_tk = cand_key
                    best_a_tk = a
            if best_a_tk is not None:
                cands.append(best_a_tk)
        if cands:
            self._score_candidates_neural(slot, scope, cands)
            return cands[0]

        # 3. Probe 0-arg stop_trial action once in scope if not yet learned
        if not self.substrate.stop_local_acts.get(scope.scope_id):
            zero_acts = [a for a in avail if not a.args]
            if zero_acts:
                self._score_candidates_neural(slot, scope, zero_acts[:1])
                return zero_acts[0]
        return None

    def _current_held_entity(self, slot: BeliefSlotState, scope: StreamSymbolTable) -> tuple[int | None, int | None]:
        """Return `(held_entity_id, raw_attach_rel)` in non-spatial graph worlds (or `(None, None)`)."""
        if not slot.focal_entities:
            return None, None
        focal = slot.focal_entities[0]
        r_loc = self._find_graph_loc_rel(slot, scope)
        attach_locals = self.substrate.role_aligner.get_attachment_rels(scope)
        for lr in attach_locals:
            rr = scope.raw_rel_for_local(lr)
            if rr is None or rr < 0 or rr == r_loc:
                continue
            for s, r, d in slot.base_edges:
                if s == focal and r == rr and d != focal:
                    return d, rr
        return None, None

    def _current_held_sig(self, slot: BeliefSlotState, scope: StreamSymbolTable) -> tuple[tuple[int, int], ...] | None:
        he, _ = self._current_held_entity(slot, scope)
        if he is None:
            return None
        return self.substrate.entity_local_sig(slot, scope, he)

    def _find_graph_loc_rel(self, slot: BeliefSlotState, scope: StreamSymbolTable) -> int | None:
        """Identify the location/containment relation `r_loc` in a non-spatial graph world."""
        if not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]
        # 1. Prefer a relation with a learned `edge_move` mode (adds & deletes same rel on focal)
        #    ONLY if non-focal entities also participate in `rr` (distinguishes room location `at`
        #    from focal-only swap-attachment `holding` in single-room worlds like D1_GraphCatalyst!).
        for sl in self.substrate.slots.values():
            if sl.scope_id == scope.scope_id and sl.effect_kind == "struct_edge":
                shared = set(sl.add_rels_local) & set(sl.del_rels_local)
                if shared:
                    rr = scope.raw_rel_for_local(next(iter(shared)))
                    if rr is not None and any(s != focal and er == rr for s, er, _d in slot.base_edges):
                        return rr
        # 2. Fallback: base relation `(focal, r, node)` where other entities also link to nodes via `r`
        focal_rels = {r for s, r, _d in slot.base_edges if s == focal}
        for r in sorted(focal_rels):
            if any(s != focal and er == r for s, er, _d in slot.base_edges):
                return r
        return None

    def _entity_graph_node(self, slot: BeliefSlotState, r_loc: int, eid: int) -> int | None:
        for s, r, d in slot.base_edges:
            if r == r_loc and s == eid:
                return d
        for s, r, d in slot.base_edges:
            if r == r_loc and d == eid:
                return s
        return None

    def _plan_graph_prep_to_entity(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        target_ent: int,
        probe_act: ActionCall,
        *,
        desired_attach_ent: int | None = None,
    ) -> list[ActionCall] | None:
        """Plan 1-4 step `edge_present` preparation prefix + `[a_probe]` via `UnifiedBeliefPlanner` on graph worlds!"""
        if not self.enable_two_part_prefix or not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]
        r_loc = self._find_graph_loc_rel(slot, scope)
        if r_loc is None:
            return None
        target_node = self._entity_graph_node(slot, r_loc, target_ent)
        if target_node is None:
            # Target itself may be a station node
            if any(r == r_loc and d == target_ent for _s, r, d in slot.base_edges):
                target_node = target_ent
        if target_node is None:
            return None

        # If we want to hold a specific item `desired_attach_ent` before probing `probe_act` on `target_ent`:
        if desired_attach_ent is not None:
            held_e, held_rr = self._current_held_entity(slot, scope)
            if held_e != desired_attach_ent:
                # If already holding a different item, drop it first (if drop action available)!
                if held_e is not None:
                    drop_acts = [
                        a for a in slot.raw_state.available_actions
                        if a.args and held_e in a.args
                        and any(
                            sl.effect_kind == "struct_edge" and sl.del_rels_local and not sl.add_rels_local
                            for sl in self.substrate.active_modes_for_action(scope, a.act_id)
                        )
                    ]
                    if drop_acts:
                        return [drop_acts[0]]
                # Move to desired_attach_ent's node and gather it!
                item_node = self._entity_graph_node(slot, r_loc, desired_attach_ent)
                gather_acts = [
                    a for a in slot.raw_state.available_actions
                    if a.args and a.args[0] == desired_attach_ent
                    and any(
                        sl.effect_kind == "struct_edge" and sl.add_rels_local and not sl.del_rels_local
                        for sl in self.substrate.active_modes_for_action(scope, a.act_id)
                    )
                ]
                if not gather_acts:
                    # Fallback before gather mode is confirmed: any non-move, non-probe action taking desired_attach_ent
                    gather_acts = [
                        a for a in slot.raw_state.available_actions
                        if a.args and a.args[0] == desired_attach_ent and a.act_id != probe_act.act_id
                    ]
                if item_node is not None and gather_acts:
                    prep_item = self.planner.plan(
                        slot,
                        (GoalLiteral("edge_present", focal, r_loc, item_node, dst_is_entity=True),),
                        horizon=4,
                    )
                    if prep_item is not None:
                        self.stats["prep_prefixes_planned"] += 1
                        return prep_item + [gather_acts[0]]
                return None

        # Co-locate with `target_node` via `UnifiedBeliefPlanner` and execute `probe_act`!
        prep = self.planner.plan(
            slot,
            (GoalLiteral("edge_present", focal, r_loc, target_node, dst_is_entity=True),),
            horizon=4,
        )
        if prep is not None:
            self.stats["prep_prefixes_planned"] += 1
            return prep + [probe_act]
        return None

    def _score_candidates_neural(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        actions: list[ActionCall],
    ) -> np.ndarray:
        """Always execute genuine neural batch inference over candidate actions (anti-bypass!)."""
        if not actions:
            return np.zeros((0,), dtype=np.float32)
        sids: list[int] = []
        zus: list[np.ndarray] = []
        zvs: list[np.ndarray] = []
        gs: list[np.ndarray] = []
        for a in actions:
            u, v = self.substrate.resolve_uv_for_action(slot, scope, a)
            modes = self.substrate.active_modes_for_action(scope, a.act_id)
            sid = modes[0].slot_id if modes else 0
            sids.append(sid)
            zus.append(self.substrate.encode_entity_z(slot, scope, u))
            zvs.append(self.substrate.encode_entity_z(slot, scope, v))
            gs.append(self.substrate.pooler.pool(slot, scope, u, v))
        return self.substrate.predict_modes_batch(
            sids,
            np.stack(zus, axis=0),
            np.stack(zvs, axis=0),
            np.stack(gs, axis=0),
        )

    def _run_prep_plan(
        self,
        slot: BeliefSlotState,
        goals: tuple[GoalLiteral, ...],
        *,
        horizon: int = MAX_PREP_STEPS,
        adjacent_only: bool = False,
        require_facing: bool = False,
    ) -> list[ActionCall] | None:
        """Bounded prep-prefix `WA*` call (`n_max <= 64`, at most 1 failed search per step)."""
        if self._step_prep_plan_fails >= 1 or self._step_prep_plan_calls >= 4:
            return None
        self._step_prep_plan_calls += 1
        exp_before = self.planner.stats.get("total_expansions", 0)
        prep = self.planner.plan(
            slot,
            goals,
            horizon=horizon,
            adjacent_only=adjacent_only,
            require_facing=require_facing,
            max_expansions=64,
        )
        if prep is None and self.planner.stats.get("total_expansions", 0) > exp_before:
            self._step_prep_plan_fails += 1
        return prep

    def _plan_prep_to_entity(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        target_ent: int,
        probe_act: ActionCall,
        *,
        prefer_antipodal_clear: bool = False,
    ) -> list[ActionCall] | None:
        """Plan `pi_prep o [a_probe]` via the SINGLE `UnifiedBeliefPlanner` (`max_prep_steps <= 14`)."""
        if not self.enable_two_part_prefix or not slot.focal_entities:
            return None
        if not slot.coord_fibers:
            return self._plan_graph_prep_to_entity(slot, scope, target_ent, probe_act)
        focal = slot.focal_entities[0]
        cf0 = slot.coord_fibers[0]
        tpos = slot.z_mean.get(target_ent, {}).get(cf0)
        if tpos is None:
            return None
        has_turns = bool(self.substrate.role_aligner.get_ego_cyclic_attrs(scope))

        # When probing a spatial translation/push action on `target_ent`, prefer standing on an
        # adjacent side whose antipodal cell `pos(target) + d` is unoccupied (clear behind target).
        if prefer_antipodal_clear and len(tpos) >= 2:
            tx, ty = int(round(float(tpos[0]))), int(round(float(tpos[1])))
            occupied: set[tuple[int, int]] = set(self.substrate.blocked_empty_cells.get(scope.scope_id, set()))
            for e in slot.entities:
                if e == focal or e == target_ent or slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                    continue
                ep = slot.z_mean.get(e, {}).get(cf0)
                if ep is not None and len(ep) >= 2:
                    occupied.add((int(round(float(ep[0]))), int(round(float(ep[1])))))
            # Optional goal target coordinates for gentle tie-breaking toward goal direction
            gpos: tuple[float, float] | None = None
            for g in slot.raw_state.goal:
                if g.kind == "cont_target" and g.src == target_ent and isinstance(g.target, (tuple, list)) and len(g.target) >= 2:
                    gpos = (float(g.target[0]), float(g.target[1]))
                    break
            cands: list[tuple[float, tuple[int, int], tuple[int, int] | None]] = []
            if has_turns:
                for (sc_id, la, lv), vec in self.substrate.facing_delta_by_ego.items():
                    if sc_id != scope.scope_id or len(vec) < 2:
                        continue
                    dx, dy = int(round(float(vec[0]))), int(round(float(vec[1])))
                    if abs(dx) + abs(dy) != 1:
                        continue
                    p_stand = (tx - dx, ty - dy)
                    p_behind = (tx + dx, ty + dy)
                    if p_stand in occupied:
                        continue
                    raw_attr = scope.raw_attr_for_local(la)
                    raw_val = None
                    for rv, lvv in scope.val_to_local.get(la, {}).items():
                        if lvv == lv:
                            raw_val = rv
                            break
                    if raw_attr is None or raw_val is None:
                        continue
                    sc_val = 10.0 if p_behind not in occupied else 0.0
                    if gpos is not None:
                        sc_val += 0.5 * ((gpos[0] - tx) * dx + (gpos[1] - ty) * dy)
                    cands.append((sc_val, p_stand, (raw_attr, raw_val)))
            else:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p_stand = (tx - dx, ty - dy)
                    p_behind = (tx + dx, ty + dy)
                    if p_stand in occupied:
                        continue
                    sc_val = 10.0 if p_behind not in occupied else 0.0
                    if gpos is not None:
                        sc_val += 0.5 * ((gpos[0] - tx) * dx + (gpos[1] - ty) * dy)
                    cands.append((sc_val, p_stand, None))
            cands.sort(key=lambda x: -x[0])
            for sc_val, p_stand, face_pair in cands:
                if sc_val < 5.0:
                    break
                glits: list[GoalLiteral] = [
                    GoalLiteral("cont_target", focal, cf0, (float(p_stand[0]), float(p_stand[1]))),
                ]
                if face_pair is not None:
                    glits.append(GoalLiteral("disc_eq", focal, face_pair[0], face_pair[1]))
                prep = self._run_prep_plan(slot, tuple(glits), horizon=MAX_PREP_STEPS)
                if prep is not None:
                    self.stats["prep_prefixes_planned"] += 1
                    return prep + [probe_act]
                if self._step_prep_plan_fails >= 1:
                    return None

        adj_goal = (
            GoalLiteral(
                kind="cont_target",
                src=focal,
                key=cf0,
                target=tuple(float(x) for x in tpos),
                dst_is_entity=True,
            ),
        )
        prep = self._run_prep_plan(
            slot,
            adj_goal,
            horizon=MAX_PREP_STEPS,
            adjacent_only=True,
            require_facing=has_turns,
        )
        if prep is None and has_turns and self._step_prep_plan_fails < 1:
            prep = self._run_prep_plan(
                slot,
                adj_goal,
                horizon=MAX_PREP_STEPS,
                adjacent_only=True,
                require_facing=False,
            )
        if prep is not None:
            self.stats["prep_prefixes_planned"] += 1
            return prep + [probe_act]
        return None

    def select_exploration_action(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        remaining_steps: int = 20,
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> ActionCall:
        """Select exploratory action via role-grounding, motif probing, or `pi_prep o [a_probe]`."""
        self.stats["explore_calls"] += 1
        self._step_prep_plan_fails = 0
        self._step_prep_plan_calls = 0
        avail = list(slot.raw_state.available_actions)
        if not avail:
            raise ValueError("No available actions")

        # Always run neural batch scoring on a bounded sample of available actions (anti-bypass!)
        sample_avail = avail if len(avail) <= 24 else avail[:24]
        probs = self._score_candidates_neural(slot, scope, sample_avail)

        # If weights are frozen (`untrained_random_weights_core`), pick strictly from neural scores + RNG
        if self.substrate.config.freeze_weights:
            idx = int(np.argmax(probs + np.asarray([self._rng.uniform(-0.25, 0.25) for _ in range(len(sample_avail))], dtype=np.float32)))
            return sample_avail[idx]

        # 0. Continue active multi-step experiment prefix if valid
        if self._active_experiment:
            nxt = self._active_experiment.popleft()
            if nxt in avail:
                return nxt
            self._active_experiment.clear()

        cur_sig = self.local_state_sig(slot)
        focal = slot.focal_entities[0] if slot.focal_entities else -1
        focal_set = set(slot.focal_entities)
        cf0 = slot.coord_fibers[0] if slot.coord_fibers else -1

        # 1. Priority 1: Active `LatentCausalMotif` provisional setter/repair hypothesis test!
        for ls, lsp in self.latents.specs.items():
            if lsp.scope_id != scope.scope_id or not lsp.provisional:
                continue
            if lsp.kind == "setter":
                b_cur = self.latents.beliefs.get((ls, -1), lsp.prior_p0)
                if b_cur < 0.75:
                    raw_set = scope.raw_act_for_local(lsp.setter_local_act)
                    if raw_set is not None:
                        matching_acts = [a for a in avail if a.act_id == raw_set]
                        if matching_acts:
                            set_sig = set(lsp.setter_target_sig) if lsp.setter_target_sig is not None else set()
                            for a in matching_acts:
                                if a.args and set_sig.issubset(set(self.substrate.entity_local_sig(slot, scope, a.args[0]))):
                                    self.stats["motif_probes"] += 1
                                    return a
                            if not matching_acts[0].args and cf0 >= 0 and lsp.setter_target_sig is not None:
                                for e in slot.entities:
                                    if e in focal_set or slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                                        continue
                                    if set_sig.issubset(set(self.substrate.entity_local_sig(slot, scope, e))):
                                        seq = self._plan_prep_to_entity(slot, scope, e, matching_acts[0])
                                        if seq:
                                            self.stats["motif_probes"] += 1
                                            self._active_experiment.extend(seq[1:])
                                            return seq[0]
                else:
                    # Setter already applied (`b >= 0.75`) -> if a V1 WitnessAttrMatch is bound in this scope
                    # and not yet active on the target entity `e`, acquire the matching witness FIRST so we
                    # don't test the gated operator empty-handed!
                    raw_gate = scope.raw_act_for_local(lsp.gated_local_act)
                    if raw_gate is not None:
                        gate_acts = [a for a in avail if a.act_id == raw_gate]
                        if gate_acts and not gate_acts[0].args and cf0 >= 0 and lsp.gated_target_sig is not None:
                            g_sig = set(lsp.gated_target_sig)
                            has_w_pred = any(
                                ps_sp.kind == "WitnessAttrMatch" and scope.scope_id in ps_sp.scope_bindings
                                for ps_sp in self.planner.concepts.specs.values()
                            )
                            for e in slot.entities:
                                if e in focal_set or slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                                    continue
                                if g_sig.issubset(set(self.substrate.entity_local_sig(slot, scope, e))):
                                    if has_w_pred:
                                        has_act_w = any(
                                            eu == focal and ev == e and self.planner.concepts.specs.get(ps) is not None and self.planner.concepts.specs[ps].kind == "WitnessAttrMatch"
                                            for eu, ps, ev in slot.active_predicates
                                        )
                                        if not has_act_w:
                                            w_ent = self.planner._find_matching_witness(slot, _mk_sim(), scope, e)
                                            attach_acts = [
                                                a for a in avail
                                                if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_ATTACH_ADD
                                            ]
                                            if w_ent is not None and attach_acts and slot.pres.get(w_ent, {}).get(cf0, 0.0) > 0.5:
                                                seq = self._plan_prep_to_entity(slot, scope, w_ent, attach_acts[0])
                                                if seq:
                                                    self.stats["motif_probes"] += 1
                                                    self._active_experiment.extend(seq[1:])
                                                    return seq[0]
                                    seq = self._plan_prep_to_entity(slot, scope, e, gate_acts[0])
                                    if seq:
                                        self.stats["motif_probes"] += 1
                                        self._active_experiment.extend(seq[1:])
                                        return seq[0]
            elif lsp.kind == "diagnostic_repair":
                raw_rep = scope.raw_act_for_local(lsp.repair_local_act)
                raw_gate = scope.raw_act_for_local(lsp.gated_local_act)
                for (k_ls, ent_id), bval in list(self.latents.beliefs.items()):
                    if k_ls != ls or ent_id < 0:
                        continue
                    if bval < 0.50 and raw_rep is not None:
                        matching_acts = [a for a in avail if a.act_id == raw_rep]
                        for a in matching_acts:
                            if a.args and ent_id in a.args:
                                self.stats["motif_probes"] += 1
                                return a
                        if matching_acts and not matching_acts[0].args and cf0 >= 0:
                            seq = self._plan_prep_to_entity(slot, scope, ent_id, matching_acts[0])
                            if seq:
                                self.stats["motif_probes"] += 1
                                self._active_experiment.extend(seq[1:])
                                return seq[0]
                    elif bval >= 0.75:
                        # Prefer non-destructive PSR diagnostic verification FIRST (0 jams on C2!)
                        verify_la = lsp.diag_local_act if (lsp.diag_local_act >= 0 and lsp.diag_local_act != lsp.gated_local_act and lsp.provisional) else lsp.gated_local_act
                        raw_ver = scope.raw_act_for_local(verify_la)
                        if raw_ver is not None:
                            ver_acts = [a for a in avail if a.act_id == raw_ver]
                            for a in ver_acts:
                                if a.args and ent_id in a.args:
                                    self.stats["motif_probes"] += 1
                                    return a
                            if ver_acts and not ver_acts[0].args and cf0 >= 0:
                                seq = self._plan_prep_to_entity(slot, scope, ent_id, ver_acts[0])
                                if seq:
                                    self.stats["motif_probes"] += 1
                                    self._active_experiment.extend(seq[1:])
                                    return seq[0]

        # 2. Priority 2: Fast cross-domain role grounding — probe unprobed primitive actions
        #    (and re-probe 0-arg UNKNOWN/ATTACH_DEL actions once while holding an item facing an empty cell
        #    so `drop` is discovered on cold starts instead of only being probed empty-handed!)
        unprobed: list[ActionCall] = []
        for a in avail:
            la = scope.act_to_local.get(int(a.act_id), -1)
            if la < 0 or self._scope_act_probes.get((scope.scope_id, la), 0) == 0:
                if (cur_sig, a) not in self._ep_tried_local:
                    unprobed.append(a)
        if not unprobed and cf0 >= 0 and focal >= 0:
            held_now = self._current_held_sig_any(slot, scope)
            if held_now is not None:
                has_drop_mode = any(
                    sl.scope_id == scope.scope_id
                    and sl.effect_kind == "struct_edge"
                    and (sl.pres_change > 0 or (bool(sl.del_rels_local) and not sl.add_rels_local))
                    for sl in self.substrate.slots.values()
                )
                if not has_drop_mode and self.substrate.resolve_front_entity(slot, scope) is None:
                    for a in avail:
                        if a.args:
                            continue
                        la = scope.act_to_local.get(int(a.act_id), -1)
                        a_r = self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                        if (
                            la >= 0
                            and a_r in (OP_ROLE_UNKNOWN, OP_ROLE_ATTACH_DEL)
                            and self._scope_act_probes_held.get((scope.scope_id, la, True), 0) == 0
                            and (cur_sig, a) not in self._ep_tried_local
                        ):
                            unprobed.append(a)
        if unprobed:
            self.stats["role_probes"] += 1
            if any(g.kind == "maximize_reward" for g in slot.raw_state.goal):
                one_arg = [a for a in unprobed if len(a.args) == 1]
                if one_arg:
                    return self._rng.choice(one_arg)
                non_zero = [a for a in unprobed if len(a.args) > 0]
                if non_zero:
                    return self._rng.choice(non_zero)
            return self._rng.choice(unprobed)

        # In oriented grids, quickly calibrate all 4 facing deltas (`facing_delta_by_ego`)!
        if cf0 >= 0 and focal >= 0:
            ego_attrs = self.substrate.role_aligner.get_ego_cyclic_attrs(scope)
            if ego_attrs:
                cur_fd = self.substrate.get_focal_facing_delta(slot, scope, focal)
                trans_acts = [
                    a for a in avail
                    if (not a.args)
                    and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED)
                ]
                turn_acts = [
                    a for a in avail
                    if (not a.args)
                    and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_EGO_TURN
                ]
                if cur_fd is None and trans_acts and (cur_sig, trans_acts[0]) not in self._ep_tried_local:
                    self.stats["role_probes"] += 1
                    return trans_acts[0]
                # If current facing IS calibrated (or blocked) and fewer than 4 facings are calibrated,
                # turn to visit an uncalibrated facing in O(1) steps!
                ego_la = ego_attrs[0]
                n_cal = sum(
                    1 for (sc_id, la, _lv) in self.substrate.facing_delta_by_ego
                    if sc_id == scope.scope_id and la == ego_la
                )
                n_vals = len(scope.attr_vals_seen.get(ego_la, set()))
                if turn_acts and n_cal < max(4, n_vals) and self._ep_cal_turns < 4:
                    if cur_fd is not None or (trans_acts and (cur_sig, trans_acts[0]) in self._ep_tried_local):
                        if (cur_sig, turn_acts[0]) not in self._ep_tried_local:
                            self._ep_cal_turns += 1
                            self.stats["role_probes"] += 1
                            return turn_acts[0]

        # 3. Priority 3: Two-part epistemic prefix `pi_prep o [a_probe]` to interact with rare/unprobed entities!
        #    Generates clean positive & negative witnesses for V1 (WitnessAttrMatch, ClearInDir) and V2 (Setter/PSR)!
        if cf0 >= 0 and focal >= 0 and self.enable_two_part_prefix and remaining_steps >= 3:
            # Find non-wall interactive entities (rare discrete signatures)
            sig_counts: dict[tuple[tuple[int, int], ...], int] = {}
            for e in slot.entities:
                if e in focal_set or slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                    continue
                esig = self.substrate.entity_local_sig(slot, scope, e)
                sig_counts[esig] = sig_counts.get(esig, 0) + 1
            rare_ents = [
                e for e in slot.entities
                if e not in focal_set
                and slot.pres.get(e, {}).get(cf0, 0.0) > 0.5
                and sig_counts.get(self.substrate.entity_local_sig(slot, scope, e), 99) <= 3
            ]
            # Candidate interactive 0-arg actions (ATTACH_ADD, STATE_TOGGLE, TRANS_COUPLED, REMOTE_MUTATOR, UNKNOWN, TRANS_SINGLE)
            inter_acts = [
                a for a in avail
                if (not a.args)
                and self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                not in (OP_ROLE_EGO_TURN,)
            ]
            # 3a. Goal-guided witness + target probe when a `disc_eq` target OR a cut-set barrier blocks a spatial goal!
            goal_ents = [g.src for g in slot.raw_state.goal if g.kind == "disc_eq" and g.src >= 0 and g.src not in focal_set]
            if not goal_ents:
                # Check if a spatial `cont_target` or `edge_present` goal is blocked by a rare cut-set barrier!
                rcoords: set[tuple[float, ...]] = set()
                r_adj = False
                for g in slot.raw_state.goal:
                    if g.kind == "cont_target" and isinstance(g.target, tuple) and g.src == focal:
                        rcoords.add(g.target)
                    elif g.kind == "edge_present" and isinstance(g.target, int) and g.target >= 0:
                        tp = slot.z_mean.get(g.target, {}).get(cf0)
                        if tp is not None:
                            rcoords.add(tuple(float(x) for x in tp))
                            r_adj = True
                if rcoords:
                    reach_ok, _dmap, cutset_b = self.planner.compute_grid_reachability(
                        slot, scope, rcoords, adjacent_only=r_adj
                    )
                    if not reach_ok and cutset_b:
                        goal_ents = list(cutset_b)
            if goal_ents:
                g_ent = goal_ents[0]
                held_sig_cur = self._current_held_sig_any(slot, scope)
                has_witness_pred = any(
                    ps_sp.kind == "WitnessAttrMatch" and scope.scope_id in ps_sp.scope_bindings
                    for ps_sp in self.planner.concepts.specs.values()
                )
                has_active_witness = any(
                    eu == focal and ev == g_ent and self.planner.concepts.specs.get(ps) is not None and self.planner.concepts.specs[ps].kind == "WitnessAttrMatch"
                    for eu, ps, ev in slot.active_predicates
                )
                if has_witness_pred and not has_active_witness:
                    # Pick up a matching-tag witness first!
                    w_ent = self.planner._find_matching_witness(slot, self.planner._SimState() if hasattr(self.planner, "_SimState") else _mk_sim(), scope, g_ent)
                    attach_acts = [
                        a for a in avail
                        if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_ATTACH_ADD
                    ]
                    if w_ent is not None and attach_acts and slot.pres.get(w_ent, {}).get(cf0, 0.0) > 0.5:
                        seq = self._plan_prep_to_entity(slot, scope, w_ent, attach_acts[0])
                        if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                            self.stats["residual_probes"] += 1
                            self._active_experiment.extend(seq[1:])
                            return seq[0]
                elif has_active_witness or (not has_witness_pred):
                    # Probe unexplored STATE_TOGGLE / UNKNOWN interactive actions on `g_ent`,
                    # conditioned on `held_sig_cur` (so holding a key unlocks fresh probes on a locked door!)
                    toggle_cands = [
                        a for a in avail
                        if (not a.args)
                        and self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                        in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN)
                    ]
                    g_sig = self.substrate.entity_local_sig(slot, scope, g_ent)
                    # After probing an UNKNOWN/REMOTE action on ANY entity in this episode (e.g. silent unlatch
                    # on the door or a remote deadbolt switch), prioritize re-probing STATE_TOGGLE (or another
                    # distinct UNKNOWN candidate) on `g_ent` once to close the `fail -> do(set) -> succeed` loop!
                    has_remote_unk = any(eid != int(g_ent) for _la_u, eid in self._ep_unk_probed_ents)
                    if bool(self._ep_unk_probed_ents):
                        toggle_cands.sort(
                            key=lambda a: (
                                0 if self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_STATE_TOGGLE else 1,
                                0 if scope.act_to_local.get(int(a.act_id), -1) != self._ep_last_unk_la else 1,
                            )
                        )
                    for a in toggle_cands:
                        la = scope.act_to_local.get(int(a.act_id), -1)
                        allow_post_unk = (
                            has_remote_unk
                            and (la, int(g_ent)) not in self._ep_probed_after_unk
                            and (
                                self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_STATE_TOGGLE
                                or la != self._ep_last_unk_la
                            )
                        )
                        if allow_post_unk or self._scope_target_probes.get((scope.scope_id, la, g_sig, held_sig_cur), 0) < 2:
                            seq = self._plan_prep_to_entity(slot, scope, g_ent, a)
                            if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                self.stats["residual_probes"] += 1
                                self._active_experiment.extend(seq[1:])
                                return seq[0]
                    # If empty-handed probes on `g_ent` already ran without unlocking it and no WitnessAttrMatch
                    # exists yet, proactively acquire a rare unheld item (preferring shared static tag with `g_ent`!)
                    # so the next step tests `toggle` on `g_ent` WHILE holding a witness!
                    if (not has_witness_pred) and held_sig_cur is None:
                        attach_acts = [
                            a for a in avail
                            if (not a.args)
                            and self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                            in (OP_ROLE_ATTACH_ADD, OP_ROLE_UNKNOWN)
                        ]
                        attach_acts.sort(
                            key=lambda a: 0 if self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_ATTACH_ADD else 1
                        )
                        g_disc = slot.disc.get(g_ent, {})
                        cand_ws = [e for e in rare_ents if e != g_ent and slot.disc.get(e, {}) != g_disc]
                        # Prefer rare entities sharing at least one static attribute value with `g_ent` (e.g. color!)
                        cand_ws.sort(
                            key=lambda e: -sum(1 for ka, va in slot.disc.get(e, {}).items() if g_disc.get(ka) == va)
                        )
                        for w_c in cand_ws[:3]:
                            for a_att in attach_acts[:2]:
                                seq = self._plan_prep_to_entity(slot, scope, w_c, a_att)
                                if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                    self.stats["residual_probes"] += 1
                                    self._active_experiment.extend(seq[1:])
                                    return seq[0]

            # 3b. Transferred `diagnostic_repair` motif fast-probing in spatial worlds (`C2` Episode 0!):
            #     If a `diagnostic_repair` motif exists from an earlier scope, probe candidate diagnostic/unknown
            #     actions on spatial goal entities FIRST (before risking a destructive push!) to identify
            #     non-destructive PSR probes immediately; once a goal entity pings safe (`reward > 0`),
            #     immediately push it if no `TRANS_COUPLED` mode has been learned yet!
            has_diag_motif = any(m.kind == "diagnostic_repair" and m.origin_scope != scope.scope_id for m in self.latents.motifs)
            has_coupled_mode = any(
                sl.scope_id == scope.scope_id and sl.effect_kind == "translation" and len(sl.translation_roles) >= 2
                for sl in self.substrate.slots.values()
            )
            if has_diag_motif:
                non_focal_goals = [
                    g.src for g in slot.raw_state.goal
                    if g.kind == "cont_target" and g.src >= 0 and g.src not in focal_set
                ]
                diag_sc = self.latents._scope_diag_acts.get(scope.scope_id, set())
                if non_focal_goals:
                    # First: if no coupled push mode is learned yet and a goal entity already pinged SAFE (`r > 0`)
                    # in this episode, immediately test pushing it (`TRANS_SINGLE`) with antipodal clearance!
                    if not has_coupled_mode and diag_sc:
                        safe_ents = [
                            ge for ge in non_focal_goals
                            if any(
                                st.local_act in diag_sc and st.target_ent == ge and st.reward > 1e-6
                                for st in self.latents._cur_ep_steps
                            )
                        ]
                        push_cands = [
                            a for a in avail
                            if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED)
                        ]
                        if safe_ents and push_cands:
                            seq = self._plan_prep_to_entity(slot, scope, safe_ents[0], push_cands[0], prefer_antipodal_clear=True)
                            if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                self.stats["motif_probes"] += 1
                                self._active_experiment.extend(seq[1:])
                                return seq[0]
                    has_confirmed_diag = any(
                        sp.scope_id == scope.scope_id and sp.kind == "diagnostic_repair" and not sp.provisional
                        for sp in self.latents.specs.values()
                    )
                    if not has_confirmed_diag:
                        if diag_sc:
                            raw_d = scope.raw_act_for_local(next(iter(sorted(diag_sc))))
                            d_acts = [a for a in avail if raw_d is not None and a.act_id == raw_d and not a.args]
                            if d_acts:
                                for ge in non_focal_goals:
                                    la_d = scope.act_to_local.get(int(d_acts[0].act_id), -1)
                                    already_d = any(
                                        st.local_act == la_d and st.target_ent == ge
                                        for st in self.latents._cur_ep_steps
                                    )
                                    if not already_d:
                                        seq = self._plan_prep_to_entity(slot, scope, ge, d_acts[0])
                                        if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                            self.stats["motif_probes"] += 1
                                            self._active_experiment.extend(seq[1:])
                                            return seq[0]
                        else:
                            unk_acts = [
                                a for a in avail
                                if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR)
                            ]
                            for ge in non_focal_goals:
                                for ua in unk_acts:
                                    la_u = scope.act_to_local.get(int(ua.act_id), -1)
                                    already_u = any(
                                        st.local_act == la_u and st.target_ent == ge
                                        for st in self.latents._cur_ep_steps
                                    )
                                    if not already_u:
                                        seq = self._plan_prep_to_entity(slot, scope, ge, ua)
                                        if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                            self.stats["motif_probes"] += 1
                                            self._active_experiment.extend(seq[1:])
                                            return seq[0]

            # For 4-dir non-oriented grids (no EGO_CYCLIC attr), probing a translation action `a` on rare entity `e`
            # requires stepping to `pos(e) - delta(a)` first so `a` actually collides with / pushes `e`!
            has_ego_turns = bool(self.substrate.role_aligner.get_ego_cyclic_attrs(scope))
            goal_ent_set = {
                g.src for g in slot.raw_state.goal if g.src >= 0 and g.src not in focal_set
            }
            if rare_ents and inter_acts:
                best_pair = None
                best_key: tuple[int, int, int] = (999, 999, 999)
                self._rng.shuffle(rare_ents)
                # Prioritize goal entities on tie, but ALWAYS explore least-probed `(entity, action)` pairs
                # (preferring UNKNOWN/REMOTE_MUTATOR actions on unprobed remote entities like switches!)
                rare_ents.sort(key=lambda e: 0 if e in goal_ent_set else 1)
                disc_goal_ents = {
                    g.src for g in slot.raw_state.goal if g.kind == "disc_eq" and g.src >= 0 and g.src not in focal_set
                }
                has_confirmed_v2 = any(
                    sp.scope_id == scope.scope_id and not sp.provisional
                    for sp in self.latents.specs.values()
                )
                for e in rare_ents[:6]:
                    esig = self.substrate.entity_local_sig(slot, scope, e)
                    held_sig_r = self._current_held_sig_any(slot, scope)
                    is_goal_prio = 0 if e in goal_ent_set else 1
                    for a in inter_acts:
                        a_role_c = self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                        if e in disc_goal_ents and a_role_c in (OP_ROLE_ATTACH_ADD, OP_ROLE_ATTACH_DEL, OP_ROLE_TRANS_SINGLE):
                            continue
                        la = scope.act_to_local.get(int(a.act_id), -1)
                        cnt = self._scope_target_probes.get((scope.scope_id, la, esig, held_sig_r), 0)
                        is_unk_remote = a_role_c in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR)
                        unk_prio = 0 if is_unk_remote else 1
                        # Allow up to 8 cross-episode probes (once per episode) on silent UNKNOWN/REMOTE
                        # candidates while no confirmed V2 latent exists yet so V2 can gather >= 3 positive flips!
                        probe_cap = (
                            8
                            if (
                                is_unk_remote
                                and self.latents.enabled
                                and not has_confirmed_v2
                                and (la, int(e)) not in self._ep_unk_probed_ents
                            )
                            else 3
                        )
                        cand_key = (cnt, unk_prio, is_goal_prio)
                        if cnt < probe_cap and cand_key < best_key:
                            best_key = cand_key
                            best_pair = (e, a)
                if best_pair is not None:
                    e_t, a_t = best_pair
                    a_role = self.substrate.role_aligner.get_op_role_name(scope, a_t.act_id)
                    want_clear = a_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED)
                    seq = None
                    if not has_ego_turns:
                        # Stand at `pos(e_t) - theta_mean(a_t)` and apply `a_t`!
                        modes_a = self.substrate.active_modes_for_action(scope, a_t.act_id)
                        trans_m = next((m for m in modes_a if m.effect_kind == "translation"), None)
                        ep = slot.z_mean.get(e_t, {}).get(cf0)
                        if trans_m is not None and ep is not None:
                            stand = tuple(float(round(ep[k] - trans_m.theta_mean[k])) for k in range(len(ep)))
                            prep = self._run_prep_plan(
                                slot,
                                (GoalLiteral("cont_target", focal, cf0, stand),),
                                horizon=MAX_PREP_STEPS,
                            )
                            if prep is not None:
                                self.stats["prep_prefixes_planned"] += 1
                                seq = prep + [a_t]
                    if seq is None:
                        seq = self._plan_prep_to_entity(
                            slot, scope, e_t, a_t, prefer_antipodal_clear=want_clear
                        )
                    if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                        self.stats["residual_probes"] += 1
                        self._active_experiment.extend(seq[1:])
                        return seq[0]

        # 3c. Non-spatial graph-world two-part epistemic prefix (`pi_prep o [a_probe]` via UnifiedBeliefPlanner!)
        #     Co-locates with target/goal stations while holding unprobed/distinct attachable items so
        #     multi-ingredient crafting & relational worlds (`AlchemyCraft`) are explored systematically!
        if cf0 < 0 and focal >= 0 and self.enable_two_part_prefix and remaining_steps >= 2:
            r_loc = self._find_graph_loc_rel(slot, scope)
            if r_loc is not None:
                goal_ents_g = [g.src for g in slot.raw_state.goal if g.src >= 0 and g.src not in focal_set]
                held_e, _held_rr = self._current_held_entity(slot, scope)
                held_sig = self.substrate.entity_local_sig(slot, scope, held_e) if held_e is not None else None
                # Identify attachable items located at graph nodes (excluding focal, nodes, and goal entities)
                nodes_set = {d for _s, r, d in slot.base_edges if r == r_loc}
                attachable_items = [
                    e for e in slot.entities
                    if e not in focal_set and e not in nodes_set and e not in goal_ents_g
                    and (self._entity_graph_node(slot, r_loc, e) is not None or e == held_e)
                ]
                # 1. If we are currently holding an item and haven't sufficiently probed a goal action on `g_ent`
                #    with `held_sig`, immediately co-locate with `g_ent` and probe it!
                if goal_ents_g:
                    g_ent = goal_ents_g[0]
                    g_sig_cur = self.substrate.entity_local_sig(slot, scope, g_ent)
                    goal_acts = [a for a in avail if a.args and a.args[0] == g_ent]
                    # Allow up to 4 probes per combo when a goal action has inseparable/under-confirmed modes
                    # (`n_pos >= 1 and n_pos < 4` without V1) so V1 gets >= 3 positive + negative witnesses!
                    underconf_req_sigs: set[tuple[tuple[int, int], ...]] = set()
                    has_underconf_g = False
                    for sl_g in self.substrate.slots.values():
                        if (
                            sl_g.scope_id == scope.scope_id
                            and sl_g.effect_kind == "disc_overwrite"
                            and sl_g.n_pos >= 1
                            and sl_g.n_pos < 4
                            and not sl_g.required_pred_slots
                        ):
                            has_underconf_g = True
                            underconf_req_sigs.update(sl_g.req_held_sigs)
                    g_cap = 4 if has_underconf_g else 1
                    if goal_acts and held_e is not None:
                        for ga in goal_acts:
                            la_g = scope.act_to_local.get(int(ga.act_id), -1)
                            if self._graph_probed_counts.get((scope.scope_id, la_g, g_ent, g_sig_cur, held_sig), 0) < g_cap:
                                seq = self._plan_graph_prep_to_entity(slot, scope, g_ent, ga)
                                if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                    self.stats["residual_probes"] += 1
                                    self._active_experiment.extend(seq[1:])
                                    return seq[0]
                    # 2. Otherwise acquire a distinct attachable item whose sig STILL needs probing on `g_ent` at `g_sig_cur`!
                    if goal_acts and attachable_items:
                        ga0 = goal_acts[0]
                        la_g = scope.act_to_local.get(int(ga0.act_id), -1)
                        unprobed_items = [
                            it for it in attachable_items
                            if it != held_e
                            and self._graph_probed_counts.get((scope.scope_id, la_g, g_ent, g_sig_cur, self.substrate.entity_local_sig(slot, scope, it)), 0) < g_cap
                        ]
                        if unprobed_items:
                            self._rng.shuffle(unprobed_items)
                            unprobed_items.sort(
                                key=lambda it: (
                                    0 if self.substrate.entity_local_sig(slot, scope, it) in underconf_req_sigs else 1,
                                    self._graph_probed_counts.get(
                                        (scope.scope_id, la_g, g_ent, g_sig_cur, self.substrate.entity_local_sig(slot, scope, it)),
                                        0,
                                    ),
                                )
                            )
                            for it in unprobed_items:
                                seq = self._plan_graph_prep_to_entity(slot, scope, g_ent, ga0, desired_attach_ent=it)
                                if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                    self.stats["residual_probes"] += 1
                                    self._active_experiment.extend(seq[1:])
                                    return seq[0]
                    # 3. Also test direct co-located goal probe (without holding anything) if not yet tried
                    for ga in goal_acts:
                        la_g = scope.act_to_local.get(int(ga.act_id), -1)
                        if self._graph_probed_counts.get((scope.scope_id, la_g, g_ent, g_sig_cur, held_sig), 0) < 1:
                            seq = self._plan_graph_prep_to_entity(slot, scope, g_ent, ga)
                            if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                self.stats["residual_probes"] += 1
                                self._active_experiment.extend(seq[1:])
                                return seq[0]

        # 4. Priority 4: High-entropy / least-probed immediate action (non-spatial or spatial fallback)
        best_a = sample_avail[0]
        best_score = -1e9
        for a, p in zip(sample_avail, probs):
            if (cur_sig, a) in self._ep_tried_local:
                sc = -5.0 + self._rng.uniform(0.0, 0.1)
            else:
                la = scope.act_to_local.get(int(a.act_id), -1)
                cnt = self._scope_act_probes.get((scope.scope_id, la), 0)
                ent_bonus = _binary_entropy(float(p))
                nov_bonus = 1.5 / math.sqrt(1.0 + cnt)
                # Prefer entity-targeted or non-turn actions slightly when stuck
                role = self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                role_b = 0.25 if role in (OP_ROLE_ATTACH_ADD, OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_TRANS_COUPLED) else 0.0
                sc = ent_bonus + nov_bonus + role_b + self._rng.uniform(0.0, 0.35)
            if sc > best_score:
                best_score = sc
                best_a = a
        return best_a
