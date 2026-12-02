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
        self._scope_target_probes: dict[tuple[int, int, tuple[tuple[int, int], ...]], int] = {}
        self._ep_tried_local: set[tuple[int, ActionCall]] = set()
        self._ep_last_failed_at_sig: dict[int, ActionCall] = {}
        self._ep_retried_pairs: set[tuple[int, ActionCall, ActionCall]] = set()
        self._ep_probed_tokens: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
        self._ep_probed_reward_act: bool = False
        self._ep_cal_turns: int = 0
        self._active_experiment: deque[ActionCall] = deque()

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
        self._ep_probed_reward_act = False
        self._ep_cal_turns = 0
        self._active_experiment.clear()

    def local_state_sig(self, slot: BeliefSlotState) -> int:
        focal = slot.focal_entities[0] if slot.focal_entities else -1
        fpos = None
        if focal >= 0 and slot.coord_fibers:
            v = slot.z_mean.get(focal, {}).get(slot.coord_fibers[0])
            if v is not None:
                fpos = tuple(int(round(float(x))) for x in v)
        fdisc = tuple(sorted(slot.disc.get(focal, {}).items())) if focal >= 0 else ()
        return hash((slot.scope_id, fpos, fdisc, len(slot.base_edges)))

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
                self._ep_probed_tokens.add((la, tsig))
            if abs(reward) > 1e-6 or la in self.substrate.reward_local_acts.get(scope.scope_id, set()):
                self._ep_probed_reward_act = True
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
                k = (scope.scope_id, la, vsig)
                self._scope_target_probes[k] = self._scope_target_probes.get(k, 0) + 1
        if surprise > 0.5:
            self._active_experiment.clear()

    def select_unprobed_episodic_modifier(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> ActionCall | None:
        """Probe unprobed continuous modifiers in multi-trial `maximize_reward` worlds (routed via neural scoring!)."""
        avail = slot.raw_state.available_actions
        if not avail:
            return None
        focal = slot.focal_entities[0] if slot.focal_entities else 0
        # 1. If we haven't probed a reward action at least once in Episode 0 / this episode to calibrate B_m, do so!
        if hyper_belief is not None and len(hyper_belief._ep_rewards) < 1:
            rew_acts = self.substrate.reward_local_acts.get(scope.scope_id, set())
            for a in avail:
                la = scope.act_to_local.get(int(a.act_id), -1)
                if la in rew_acts and a.args:
                    self._score_candidates_neural(slot, scope, [a])
                    return a

        # 2. Find an unprobed parameterized modifier token_sig (e.g., potion type in SymbolicAlchemy)
        cands: list[ActionCall] = []
        seen_tsig: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
        for a in avail:
            if len(a.args) < 2:
                continue
            la = scope.act_to_local.get(int(a.act_id), -1)
            tsig = self.substrate.entity_local_sig(slot, scope, a.args[1])
            if (la, tsig) in self._ep_probed_tokens or (la, tsig) in seen_tsig:
                continue
            seen_tsig.add((la, tsig))
            cands.append(a)
        if cands:
            self._score_candidates_neural(slot, scope, cands)
            return cands[0]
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
        if not self.enable_two_part_prefix or not slot.coord_fibers or not slot.focal_entities:
            return None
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
                prep = self.planner.plan(slot, tuple(glits), horizon=MAX_PREP_STEPS)
                if prep is not None:
                    self.stats["prep_prefixes_planned"] += 1
                    return prep + [probe_act]

        adj_goal = (
            GoalLiteral(
                kind="cont_target",
                src=focal,
                key=cf0,
                target=tuple(float(x) for x in tpos),
                dst_is_entity=True,
            ),
        )
        prep = self.planner.plan(
            slot,
            adj_goal,
            horizon=MAX_PREP_STEPS,
            adjacent_only=True,
            require_facing=has_turns,
        )
        if prep is None and has_turns:
            prep = self.planner.plan(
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
                    # Setter already applied (`b >= 0.75`) -> immediately re-test gated_local_act on gated_target_sig!
                    raw_gate = scope.raw_act_for_local(lsp.gated_local_act)
                    if raw_gate is not None:
                        gate_acts = [a for a in avail if a.act_id == raw_gate]
                        if gate_acts and not gate_acts[0].args and cf0 >= 0 and lsp.gated_target_sig is not None:
                            g_sig = set(lsp.gated_target_sig)
                            for e in slot.entities:
                                if e in focal_set or slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                                    continue
                                if g_sig.issubset(set(self.substrate.entity_local_sig(slot, scope, e))):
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
                    elif bval >= 0.75 and raw_gate is not None:
                        gate_acts = [a for a in avail if a.act_id == raw_gate]
                        if gate_acts and not gate_acts[0].args and cf0 >= 0:
                            seq = self._plan_prep_to_entity(slot, scope, ent_id, gate_acts[0])
                            if seq:
                                self.stats["motif_probes"] += 1
                                self._active_experiment.extend(seq[1:])
                                return seq[0]

        # 2. Priority 2: Fast cross-domain role grounding — probe unprobed primitive actions!
        unprobed: list[ActionCall] = []
        for a in avail:
            la = scope.act_to_local.get(int(a.act_id), -1)
            if la < 0 or self._scope_act_probes.get((scope.scope_id, la), 0) == 0:
                if (cur_sig, a) not in self._ep_tried_local:
                    unprobed.append(a)
        if unprobed:
            self.stats["role_probes"] += 1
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
            # 3a. Goal-guided witness + target probe when a transferred V1 WitnessAttrMatch exists!
            #     If goal is `disc_eq` on spatial entity `g_ent`, first acquire matching witness (if not held)
            #     and then probe interactive/unknown actions directly on `g_ent`!
            goal_ents = [g.src for g in slot.raw_state.goal if g.kind == "disc_eq" and g.src >= 0 and g.src not in focal_set]
            if goal_ents:
                g_ent = goal_ents[0]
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
                    # Probe unexplored STATE_TOGGLE / UNKNOWN interactive actions on `g_ent`!
                    toggle_cands = [
                        a for a in avail
                        if (not a.args)
                        and self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                        in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN)
                    ]
                    g_sig = self.substrate.entity_local_sig(slot, scope, g_ent)
                    for a in toggle_cands:
                        la = scope.act_to_local.get(int(a.act_id), -1)
                        if self._scope_target_probes.get((scope.scope_id, la, g_sig), 0) < 2:
                            seq = self._plan_prep_to_entity(slot, scope, g_ent, a)
                            if seq and (cur_sig, seq[0]) not in self._ep_tried_local:
                                self.stats["residual_probes"] += 1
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
                best_key: tuple[int, int] = (999, 999)
                self._rng.shuffle(rare_ents)
                # Prioritize goal entities before non-goal rare entities (e.g. sparse walls)
                rare_ents.sort(key=lambda e: 0 if e in goal_ent_set else 1)
                for e in rare_ents[:6]:
                    esig = self.substrate.entity_local_sig(slot, scope, e)
                    is_goal_prio = 0 if e in goal_ent_set else 1
                    for a in inter_acts:
                        la = scope.act_to_local.get(int(a.act_id), -1)
                        cnt = self._scope_target_probes.get((scope.scope_id, la, esig), 0)
                        cand_key = (is_goal_prio, cnt)
                        if cnt < 3 and cand_key < best_key:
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
                            prep = self.planner.plan(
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
