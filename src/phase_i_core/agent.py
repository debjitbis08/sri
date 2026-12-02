"""Unified Continual `PhaseICoreAgent` (`agent.py`).

Implements §0 & §2 of `docs/phase-i1-design.md`:
  - ONE persistent `PhaseICoreAgent` running sequentially across domains (`D1 -> ... -> D_target`)
    using ONLY `episode_reset()`, `select_action()`, and `observe()` (ZERO `set_domain()` hints!).
  - ZERO hand-engineered `z_ctx[0..47]` features and STRICTLY ONE `UnifiedBeliefPlanner`.
  - Integrates:
      * `StreamScopeDetector` + `BoundedBOCPDTracker` + `RoleAligner` (`role_aligner.py`)
      * Dual-backend `PhaseISubstrate` (`core_backend in {"views3", "simple_mlp"}`, `substrate.py`)
      * Mechanism `V1` `ConceptInventor` (`concept_inventor.py`)
      * Mechanism `V2` `LatentStateInventor` (`latent_state_inventor.py`)
      * Mechanism `V3` `SkillLibrary` (`skill_library.py`)
      * Single `UnifiedBeliefPlanner` (`planner.py`)
      * `ResidualAndRoleExplorer` (`explorer.py`)
      * Scoped `CrossSituationalPromptGrounder` (`grounder.py`)
  - `< 5,242,880 B` uncompressed `PI01` binary checkpoint with exact SHA-256 round-trip,
    and human-readable `dump_invented_vocabulary()` for `V1`, `V2`, and `V3`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import time
from typing import Any, Literal

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral, RelState
from .concept_inventor import ConceptInventor
from .explorer import ResidualAndRoleExplorer
from .grounder import CrossSituationalPromptGrounder, GroundedPromptCandidate
from .latent_state_inventor import LatentStateInventor
from .planner import UnifiedBeliefPlanner
from .skill_library import SkillLibrary
from .substrate import (
    BeliefSlotState,
    HyperoctahedralBelief,
    PERSISTENT_BUDGET_BYTES,
    PhaseISubstrate,
    PhaseISubstrateConfig,
)


@dataclass(frozen=True)
class PhaseICoreConfig:
    """Configuration & §3.1 experimental arm switches for `PhaseICoreAgent`."""

    seed: int = 0
    d: int = 64
    k: int = 4
    h: int = 32
    core_backend: Literal["views3", "simple_mlp"] = "views3"
    # Vocabulary expansion switches (V1 / V2 / V3)
    enable_v1_predicates: bool = True
    enable_v2_latents: bool = True
    enable_v3_skills: bool = True
    # Comparators & ablations (§3.1)
    enable_history_k: bool = False  # True ONLY for `history_k_baseline` (`V2=False`)
    freeze_weights: bool = False    # True ONLY for `untrained_random_weights_core` or `Stage B6` retention
    enable_k2_tube: bool = True
    enable_two_part_prefix: bool = True
    # Consolidation cadence (§4.1)
    consolidate_steps: int = 20
    consolidate_lr: float = 0.018
    consolidate_every_surprises: int = 12
    ewc_lambda: float = 1.5


class PhaseICoreAgent:
    """Single continual zero-`z_ctx` agent with online `V1`/`V2`/`V3` vocabulary expansion."""

    def __init__(self, config: PhaseICoreConfig | None = None) -> None:
        self.config = config or PhaseICoreConfig()
        sub_cfg = PhaseISubstrateConfig(
            d=self.config.d,
            k=self.config.k,
            h=self.config.h,
            seed=self.config.seed,
            core_backend=self.config.core_backend,
            freeze_weights=self.config.freeze_weights,
            enable_history_k=self.config.enable_history_k,
            consolidate_steps=self.config.consolidate_steps,
            consolidate_lr=self.config.consolidate_lr,
            ewc_lambda=self.config.ewc_lambda,
        )
        self.substrate = PhaseISubstrate(sub_cfg)
        self.concepts = ConceptInventor(enabled=self.config.enable_v1_predicates)
        self.latents = LatentStateInventor(enabled=self.config.enable_v2_latents and (not self.config.enable_history_k))
        self.skills = SkillLibrary(enabled=self.config.enable_v3_skills)
        self.planner = UnifiedBeliefPlanner(
            self.substrate,
            self.concepts,
            self.latents,
            self.skills,
            enable_k2_tube=self.config.enable_k2_tube,
        )
        self.explorer = ResidualAndRoleExplorer(
            self.substrate,
            self.planner,
            self.latents,
            seed=self.config.seed,
            enable_two_part_prefix=self.config.enable_two_part_prefix,
        )
        self.grounder = CrossSituationalPromptGrounder(self.substrate)
        self.hyper_beliefs: dict[int, HyperoctahedralBelief] = {}  # scope_id -> HyperoctahedralBelief

        # Ephemeral episode runtime state
        self._cached_plan: deque[ActionCall] = deque()
        self._active_prompt_cand: GroundedPromptCandidate | None = None
        self._surprises_since_consolidate: int = 0
        self._scope_consolidations: dict[int, int] = {}
        self._ep_episodic_updates: int = 0
        self._ep_deltas_for_subspace: list[np.ndarray] = []
        self._ep_noop_tabu: set[tuple[int, ActionCall]] = set()
        self._last_belief_slot: BeliefSlotState | None = None

        self.compute_stats: dict[str, Any] = {
            "inference_time_s": 0.0,
            "online_update_time_s": 0.0,
            "consolidation_time_s": 0.0,
            "vocab_invention_time_s": 0.0,
            "step_latencies_ms": [],
        }

    def set_frozen(self, frozen: bool) -> None:
        """Toggle weight & vocabulary freeze for post-stream `Stage B6` backward retention audit."""
        object.__setattr__(self.config, "freeze_weights", bool(frozen))
        object.__setattr__(self.substrate.config, "freeze_weights", bool(frozen))

    def episode_reset(self) -> None:
        self.substrate.episode_reset()
        self.latents.episode_reset()
        self.skills.episode_reset()
        self.explorer.episode_reset()
        self.grounder.episode_reset()
        for hb in self.hyper_beliefs.values():
            hb.episode_reset()
        self._cached_plan.clear()
        self._active_prompt_cand = None
        self._ep_episodic_updates = 0
        self._ep_deltas_for_subspace.clear()
        self._ep_noop_tabu.clear()
        self.planner._ep_failed_ops.clear()
        self._last_belief_slot = None

    def _ensure_hyper_belief(self, slot: BeliefSlotState) -> HyperoctahedralBelief | None:
        if not any(g.kind == "maximize_reward" for g in slot.raw_state.goal):
            return None
        sid = slot.scope_id
        if sid not in self.hyper_beliefs:
            max_len = 0
            for e in slot.entities:
                for vec in slot.z_mean.get(e, {}).values():
                    max_len = max(max_len, len(vec))
            dim = min(3, max(2, max_len)) if max_len >= 2 else 3
            self.hyper_beliefs[sid] = HyperoctahedralBelief(dim=dim)
        return self.hyper_beliefs[sid]

    def _build_belief_slot(self, state: RelState) -> tuple[BeliefSlotState, Any]:
        scope = self.substrate.scope_detector.detect_scope(state, freeze=self.config.freeze_weights)
        sup_pair = self.substrate.scope_detector.consume_pending_superset_inherit()
        if sup_pair is not None:
            self.substrate._inherit_scope_kinematics(sup_pair[0], sup_pair[1])
        slot = self.substrate.filter.ingest(state, scope_id=scope.scope_id)
        self.substrate.role_aligner.update_from_state(scope, state, freeze=self.config.freeze_weights)

        # Materialize V1 invented predicates & V2 latent beliefs onto BeliefSlotState
        preds = self.concepts.materialize_predicates(slot, scope, self.substrate.role_aligner)
        lats = self.latents.init_episode_beliefs(slot, scope)
        slot.active_predicates = preds
        slot.latent_beliefs = lats
        slot.recent_history = tuple(self.substrate._recent_history) if self.config.enable_history_k else ()
        return slot, scope

    def _resolve_goals(self, slot: BeliefSlotState, scope: Any) -> tuple[tuple[GoalLiteral, ...], bool, bool]:
        if slot.raw_state.goal:
            return slot.raw_state.goal, False, False
        if slot.raw_state.prompt_tokens:
            self.grounder.register_initial_state(slot)
            cands = self.grounder.compile_prompt(slot, scope)
            if cands:
                self._active_prompt_cand = cands[0]
                return cands[0].goal_literals, cands[0].adjacent_only, cands[0].require_facing
        return (), False, False

    def select_action(
        self,
        state: RelState,
        *,
        remaining_steps: int = 20,
        remaining_trials_in_episode: int = 1,
    ) -> ActionCall:
        """Select one legal primitive `ActionCall` (ZERO `if freeze_weights:` bypass!)."""
        t0 = time.perf_counter()
        if not state.available_actions:
            raise ValueError("RelState.available_actions must be non-empty")

        slot, scope = self._build_belief_slot(state)
        self._last_belief_slot = slot

        hb = self._ensure_hyper_belief(slot)
        if hb is not None and not self.config.freeze_weights:
            for e in slot.entities:
                cd = slot.z_mean.get(e, {})
                if cd:
                    main_fid = max(cd.keys(), key=lambda f: len(cd[f]))
                    aux_fids = [f for f, vf in cd.items() if f != main_fid and len(vf) == 1]
                    av = float(cd[aux_fids[0]][0]) if aux_fids else None
                    hb.observe_point(cd[main_fid], aux_val=av)

        goals, adj_only, req_face = self._resolve_goals(slot, scope)

        # If grounded prompt candidate already satisfied without `done=True`, eliminate distractor!
        if (
            self._active_prompt_cand is not None
            and not state.goal
            and goals
            and not self._cached_plan
            and self.planner.goal_satisfied_sim(
                slot,
                self.planner._SimState() if hasattr(self.planner, "_SimState") else _empty_sim(),
                scope,
                goals,
                adjacent_only=adj_only,
                require_facing=req_face,
            )
        ):
            self.grounder.mark_target_failed(
                self._active_prompt_cand.target_entity,
                self._active_prompt_cand.effect_key,
                slot,
                scope,
            )
            self._cached_plan.clear()
            self._active_prompt_cand = None
            goals, adj_only, req_face = self._resolve_goals(slot, scope)

        # 1. Fast O(1) cached plan step if unsurprised
        if self._cached_plan:
            nxt = self._cached_plan.popleft()
            if nxt in state.available_actions:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return nxt
            self._cached_plan.clear()

        # 2. Multi-trial continuous modifier probing (routed through neural inference!)
        if (
            hb is not None
            and remaining_trials_in_episode >= 2
            and not self.config.freeze_weights
            and self.substrate.reward_local_acts.get(scope.scope_id)
        ):
            mod_act = self.explorer.select_unprobed_episodic_modifier(
                slot,
                scope,
                hyper_belief=hb,
                remaining_trials=remaining_trials_in_episode,
            )
            if mod_act is not None:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return mod_act

        # 3. Single `UnifiedBeliefPlanner` (`WA*`, executes identically even when freeze_weights=True!)
        plan: list[ActionCall] | None = None
        if goals:
            plan = self.planner.plan(
                slot,
                goals,
                horizon=remaining_steps,
                adjacent_only=adj_only,
                require_facing=req_face,
                hyper_belief=hb,
                remaining_trials=remaining_trials_in_episode,
            )

        cur_sig = self.explorer.local_state_sig(slot)
        if plan and plan[0] in state.available_actions and (cur_sig, plan[0]) not in self._ep_noop_tabu:
            self._cached_plan.extend(plan[1:])
            act = plan[0]
        else:
            # 4. Residual & Role-Alignment Exploration (routed through neural inference!)
            act = self.explorer.select_exploration_action(
                slot,
                scope,
                remaining_steps=remaining_steps,
                hyper_belief=hb,
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.compute_stats["inference_time_s"] += dt_ms / 1000.0
        self.compute_stats["step_latencies_ms"].append(dt_ms)
        return act

    def observe(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        reward: float = 0.0,
        done: bool = False,
    ) -> bool:
        t0 = time.perf_counter()
        prev_slot = self._last_belief_slot
        if prev_slot is None or prev_slot.raw_state is not prev_state:
            prev_slot, scope = self._build_belief_slot(prev_state)
        else:
            scope = self.substrate.scope_detector.scopes[prev_slot.scope_id]

        signals = self.substrate.observe_transition(
            prev_state,
            action,
            next_state,
            reward=reward,
            done=done,
            prev_slot_override=prev_slot,
        )
        # Re-fetch active scope in case BOCPD triggered a recycled-ID split!
        scope = self.substrate.scope_detector.get_active_scope()
        next_slot = self.substrate.filter._last_slot
        assert next_slot is not None
        next_slot.scope_id = scope.scope_id
        next_slot.active_predicates = self.concepts.materialize_predicates(next_slot, scope, self.substrate.role_aligner)

        if not self.config.freeze_weights:
            # 1. V2 Bayes belief filter + trajectory recording
            new_lats = self.latents.record_step_and_filter(
                prev_slot,
                action,
                next_slot,
                scope,
                self.substrate,
                w_change=signals.w_change,
                reward=reward,
                assigned_mode=signals.assigned_mode,
                disc_changed=bool(signals.observed_delta["disc"]),
            )
            next_slot.latent_beliefs = new_lats

            # 2. Cross-domain `LatentCausalMotif` fast-activation & transferred precondition linking!
            u_obs, v_obs = self.substrate.resolve_uv_for_action(prev_slot, scope, action)
            if signals.w_change > 0.5 and signals.assigned_mode >= 0:
                # If a newly learned mode succeeded while a transferred V1 predicate and/or confirmed V2 latent
                # held on `(u_obs, v_obs)`, immediately link them to the mode!
                sl_m = self.substrate.slots.get(signals.assigned_mode)
                if sl_m is not None and sl_m.effect_kind in ("disc_overwrite", "translation"):
                    if v_obs is not None:
                        for ps, psp in self.concepts.specs.items():
                            if scope.scope_id not in psp.scope_bindings:
                                continue
                            sibling_requires_ps = any(
                                other.scope_id == scope.scope_id
                                and other.local_act == sl_m.local_act
                                and ps in other.required_pred_slots
                                for other in self.substrate.slots.values()
                            )
                            if (psp.origin_scope != scope.scope_id or sibling_requires_ps) and (u_obs, ps, v_obs) in prev_slot.active_predicates:
                                if psp.kind == "WitnessAttrMatch" and sl_m.effect_kind == "disc_overwrite" and sl_m.target_role != "focal":
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                                    # Narrow WitnessAttrMatch binding to exact matching attr(s)!
                                    exact_atls = self.concepts.infer_witness_matching_attr(prev_slot, scope, u_obs, v_obs)
                                    if len(exact_atls) == 1:
                                        b = psp.scope_bindings[scope.scope_id]
                                        al0 = b.get("attach_local", b.get("attach_locals", [-9001])[0])
                                        psp.scope_bindings[scope.scope_id] = {
                                            "kind": "WitnessAttrMatch",
                                            "attach_local": al0,
                                            "attr_local": next(iter(exact_atls)),
                                        }
                                elif psp.kind == "NegatedRoleNeighbor" and sl_m.effect_kind == "translation" and len(sl_m.translation_roles) >= 2:
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                                elif psp.kind == "ComposeRel" and sibling_requires_ps and sl_m.effect_kind == "disc_overwrite" and sl_m.target_role != "focal":
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                    for ls, lsp in self.latents.specs.items():
                        if lsp.scope_id == scope.scope_id and lsp.gated_local_act == sl_m.local_act:
                            # Never link an entity-scoped latent var (e.g., crate magnetism) onto free-space walking!
                            if lsp.entity_scoped and sl_m.effect_kind == "translation" and sl_m.translation_roles == ("focal",):
                                continue
                            if lsp.gated_slot_id >= 0 and lsp.gated_slot_id != sl_m.slot_id:
                                continue
                            if lsp.gated_slot_id < 0:
                                lsp.gated_slot_id = sl_m.slot_id
                            if ls not in sl_m.required_lat_slots:
                                sl_m.required_lat_slots.append(ls)
                            if lsp.provisional:
                                key_e = (v_obs if v_obs is not None else -1) if lsp.entity_scoped else -1
                                if prev_slot.latent_beliefs.get((ls, key_e), 0.0) >= 0.75:
                                    lsp.provisional = False
                                    lsp.log_bf = max(lsp.log_bf, 3.5)

            if signals.w_change < 0.5:
                # 2a. Zero PSR diagnostic probe ping immediately activates `diagnostic_repair` motif (0 jams!)
                motif_spec = self.latents.maybe_activate_motif_on_diag_zero(
                    prev_slot,
                    action,
                    scope,
                    self.substrate,
                    reward=reward,
                    w_change=signals.w_change,
                )
                # 2b. Otherwise check aliased failure activation
                if motif_spec is None:
                    w_attrs = (
                        self.concepts.infer_witness_matching_attr(prev_slot, scope, u_obs, v_obs)
                        if v_obs is not None
                        else set()
                    )
                    motif_spec = self.latents.maybe_activate_motif_on_aliased_failure(
                        prev_slot,
                        action,
                        scope,
                        self.substrate,
                        w_change=signals.w_change,
                        witness_attr_locals=w_attrs,
                    )
                if motif_spec is not None:
                    next_slot.latent_beliefs = dict(self.latents.beliefs)
                    self._cached_plan.clear()

            # 3. Record step for V3 wake-sleep skill extraction (tag actual coupled pushes accurately!)
            la = scope.act_to_local.get(int(action.act_id), -1)
            op_role = self.substrate.role_aligner.get_op_role_name(scope, action.act_id)
            if signals.assigned_mode >= 0:
                sl_a = self.substrate.slots.get(signals.assigned_mode)
                if sl_a is not None and sl_a.effect_kind == "translation" and len(sl_a.translation_roles) >= 2:
                    from .role_aligner import OP_ROLE_TRANS_COUPLED
                    op_role = OP_ROLE_TRANS_COUPLED
            self.skills.record_step(
                prev_slot, action, la, op_role, signals.w_change, next_slot, reward, done
            )

            # 4. Update explorer & HyperoctahedralBelief (if maximize_reward)
            self.explorer.record_outcome(
                prev_slot,
                action,
                scope,
                w_change=signals.w_change,
                reward=reward,
                surprise=signals.s_surprise,
            )

            hb = self._ensure_hyper_belief(prev_slot)
            if hb is not None:
                if la in self.substrate.reward_local_acts.get(scope.scope_id, set()) and action.args and (
                    abs(reward) > 1e-9 or signals.w_change > 0.5 or signals.trial_reset
                ):
                    cd = prev_slot.z_mean.get(action.args[0], {})
                    if cd:
                        main_fid = max(cd.keys(), key=lambda f: len(cd[f]))
                        aux_fids = [f for f, vf in cd.items() if f != main_fid and len(vf) == 1]
                        av = float(cd[aux_fids[0]][0]) if aux_fids else None
                        hb.observe_reward(cd[main_fid], reward, aux_val=av)
                elif signals.observed_delta["cont"] and not signals.trial_reset:
                    self._ep_episodic_updates += 1
                    for _e, _fid, dvec, _maha in signals.observed_delta["cont"]:
                        if len(dvec) >= hb.dim and float(np.linalg.norm(dvec[: hb.dim])) > 0.15:
                            self._ep_deltas_for_subspace.append(dvec[: hb.dim].copy())
                    if self._ep_deltas_for_subspace:
                        hb.fit_orthogonal_subspace(
                            self._ep_deltas_for_subspace,
                            antipodal_pairs=self.substrate.current_antipodal_deltas(),
                        )
                elif len(action.args) >= 2 and not signals.trial_reset and not signals.observed_delta["cont"]:
                    # Record episodic blocked vertex (missing cube edge or boundary face!) so WA* routes around it!
                    cd_st = prev_slot.z_mean.get(action.args[0], {})
                    if cd_st and la >= 0:
                        main_fid = max(cd_st.keys(), key=lambda f: len(cd_st[f]))
                        v_round = tuple(round(float(x), 1) for x in cd_st[main_fid])
                        tsig_m = self.substrate.entity_local_sig(prev_slot, scope, action.args[1])
                        self.substrate._ep_blocked_mod_verts.add((scope.scope_id, la, tsig_m, v_round))

            # 5. Tabu, episode-persistent failed-op guard & replanning triggers
            from .role_aligner import (
                OP_ROLE_EGO_TURN,
                OP_ROLE_REMOTE_MUTATOR,
                OP_ROLE_TRANS_SINGLE,
                OP_ROLE_UNKNOWN,
            )
            lat_changed = next_slot.latent_beliefs != prev_slot.latent_beliefs
            if signals.w_change < 0.5:
                self._ep_noop_tabu.add((self.explorer.local_state_sig(prev_slot), action))
                self._cached_plan.clear()
                if op_role in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR) or lat_changed:
                    # Silent hidden-state probe/unlatch or V2 belief shift invalidates prior failed-op records!
                    self.planner._ep_failed_ops.clear()
                elif (
                    la >= 0
                    and v_obs is not None
                    and op_role not in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE)
                ):
                    v_sig_f = self.substrate.entity_local_sig(prev_slot, scope, v_obs)
                    held_sig_f = self.explorer._current_held_sig_any(prev_slot, scope)
                    co_loc_f = True
                    if not prev_slot.coord_fibers and u_obs >= 0:
                        r_loc_f = self.explorer._find_graph_loc_rel(prev_slot, scope)
                        if r_loc_f is not None:
                            u_n = {d for s, r, d in prev_slot.base_edges if s == u_obs and r == r_loc_f}
                            v_n = {d for s, r, d in prev_slot.base_edges if s == v_obs and r == r_loc_f} | {v_obs}
                            co_loc_f = bool(u_n & v_n)
                    self.planner._ep_failed_ops.add((scope.scope_id, la, v_sig_f, held_sig_f, co_loc_f))
            else:
                self._ep_noop_tabu.clear()
                if lat_changed:
                    self.planner._ep_failed_ops.clear()
                elif signals.assigned_mode >= 0:
                    sl_done = self.substrate.slots.get(signals.assigned_mode)
                    if sl_done is not None and sl_done.effect_kind == "disc_overwrite" and sl_done.target_role != "focal":
                        # A non-focal world entity changed discrete state (e.g. switch flipped) — allow retrying gated ops!
                        self.planner._ep_failed_ops.clear()
            if signals.s_surprise > 0.5 or signals.trial_reset:
                self._cached_plan.clear()
                if signals.s_surprise > 0.5:
                    self._surprises_since_consolidate += 1
            if signals.trial_reset:
                self.explorer._active_experiment.clear()
                self.planner._ep_failed_ops.clear()

            if done:
                self.grounder.observe_terminal(prev_slot, next_slot, scope, reward=reward, done=done)
                self._cached_plan.clear()
        else:
            if done or signals.trial_reset:
                self._cached_plan.clear()

        self.compute_stats["online_update_time_s"] += time.perf_counter() - t0

        # Sleep / Surprise Consolidation (`V1` -> `V2` -> `V3` + Neural Replay)
        should_consolidate = (
            (not self.config.freeze_weights)
            and (
                done
                or self._surprises_since_consolidate >= self.config.consolidate_every_surprises
                or (signals.trial_reset and self._ep_episodic_updates > 0)
            )
            and len(self.substrate.transition_replay) >= 4
        )
        if should_consolidate:
            self._run_sleep_consolidation(scope, solved=bool(done and (reward > 0.0 or next_state.goal_satisfied)))

        return bool(signals.s_surprise > 0.5)

    def _run_sleep_consolidation(self, scope: Any, *, solved: bool) -> None:
        # 1. Vocabulary Expansion Phase (`V1` -> `V2` -> `V3`)
        tv0 = time.perf_counter()
        scope_modes = [
            sl for sl in self.substrate.slots.values()
            if sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.effect_kind != "noop"
        ]
        vocab_changed = False
        for mode in scope_modes:
            # Mechanism V1: composite predicate invention (up to 2 predicates per sleep cycle for conjunctions)
            any_v1 = False
            max_dmdl = 0.0
            cur_bce = 0.0
            for _ in range(2):
                spec_v1, dmdl_i, bce_i = self.concepts.audit_mode(mode, scope, self.substrate)
                max_dmdl = max(max_dmdl, dmdl_i)
                cur_bce = bce_i
                if spec_v1 is not None:
                    any_v1 = True
                    vocab_changed = True
                    # Re-score replay entries for this mode with newly invented predicate!
                    self._refresh_mode_replay(mode, scope)
                else:
                    break
            if (not any_v1) and cur_bce > 0.35 and max_dmdl < 1.0:
                # Mechanism V2: hidden state-variable invention ONLY after V1 fails!
                w_attr_locals = {
                    sp.scope_bindings[scope.scope_id]["attr_local"]
                    for sp in self.concepts.specs.values()
                    if sp.kind == "WitnessAttrMatch"
                    and scope.scope_id in sp.scope_bindings
                    and "attr_local" in sp.scope_bindings[scope.scope_id]
                }
                spec_v2 = self.latents.audit_aliased_mode(
                    mode,
                    scope,
                    self.substrate,
                    v1_max_delta_mdl=max_dmdl,
                    current_bce=cur_bce,
                    witness_attr_locals=w_attr_locals,
                )
                if spec_v2 is not None:
                    vocab_changed = True

        # Mechanism V3: wake-sleep Gate-1 lifted skill compilation (with read-only `_SimState` CF verification!)
        if solved or len(self.skills._cur_trace) >= 3:
            self.skills.consolidate_episode(
                scope, self.substrate, self.concepts, self.latents, solved=solved, planner=self.planner
            )
        self.compute_stats["vocab_invention_time_s"] += time.perf_counter() - tv0

        # 2. Neural Substrate Consolidation (20 AdamW steps; skip redundant zero-surprise drift!)
        sc_cons = self._scope_consolidations.get(scope.scope_id, 0)
        if sc_cons < 2 or self._surprises_since_consolidate > 0 or self._ep_episodic_updates > 0 or vocab_changed:
            tc0 = time.perf_counter()
            self.substrate.consolidate()
            self.compute_stats["consolidation_time_s"] += time.perf_counter() - tc0
            self._scope_consolidations[scope.scope_id] = sc_cons + 1
        self._surprises_since_consolidate = 0
        self._ep_episodic_updates = 0
        if vocab_changed:
            self._cached_plan.clear()

    def _refresh_mode_replay(self, mode: Any, scope: Any) -> None:
        """Update transition_replay feature vectors `g_dyn` for `mode`'s witnesses after `V1` promotion."""
        recent_w = mode.witnesses[-24:]
        if any(w["y"] == 1 for w in recent_w):
            self.substrate._slot_pos_replay.get(mode.slot_id, deque()).clear()
        if any(w["y"] == 0 for w in recent_w):
            self.substrate._slot_neg_replay.get(mode.slot_id, deque()).clear()
        for w in recent_w:
            u = w["u"]
            v = w["v"]
            # Re-evaluate all scope-bound V1 predicates on witness snapshot
            tmp_slot = BeliefSlotState(
                entities=w["entities"],
                focal_entities=w["focal_entities"],
                alive={e: 1.0 for e in w["entities"]},
                pres=w["pres"],
                disc=w["disc"],
                z_mean={},
                z_var={},
                base_edges=w["base_edges"],
                coord_adj_edges=w["coord_adj_edges"],
                coord_fibers=w["coord_fibers"],
                sigma_obs_sq={},
                scope_id=scope.scope_id,
                raw_state=RelState(entities=w["entities"], disc_attrs=w["disc"], cont_attrs={}, edges=w["base_edges"]),
                latent_beliefs=w["latent_beliefs"],
            )
            tmp_slot.active_predicates = self.concepts.materialize_predicates(tmp_slot, scope, self.substrate.role_aligner)
            w["active_predicates"] = tmp_slot.active_predicates
            z_u = self.substrate.encode_entity_z(tmp_slot, scope, u)
            z_v = self.substrate.encode_entity_z(tmp_slot, scope, v)
            g_new = self.substrate.pooler.pool(tmp_slot, scope, u, v)
            self.substrate.record_transition_sample(mode.slot_id, z_u, z_v, g_new, float(w["y"]))

    # -------------------------------------------------------------------------
    # Isolated Episodic Relational API (`CLUTRR`, Stage B1 & B6)
    # -------------------------------------------------------------------------

    def observe_relational_episode(
        self,
        story_edges: list[tuple[int, int, int]],
        query_triples: list[tuple[int, int, int, bool]],
        *,
        online_update: bool = False,
    ) -> None:
        _ = online_update
        self.substrate.observe_episodic_rel_graph(story_edges, query_triples)

    def consolidate_relational_and_discover(self, *, steps: int = 65, lr: float = 0.025) -> dict[str, Any]:
        tc0 = time.perf_counter()
        res = self.substrate.consolidate_relational(steps=steps, lr=lr)
        self.compute_stats["consolidation_time_s"] += time.perf_counter() - tc0
        return res

    def predict_relational_query(
        self,
        story_edges: list[tuple[int, int, int]],
        src_ent: int,
        dst_ent: int,
        candidate_raw_rels: list[int],
    ) -> int:
        t0 = time.perf_counter()
        pred = self.substrate.predict_episodic_rel_query(story_edges, src_ent, dst_ent, candidate_raw_rels)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.compute_stats["inference_time_s"] += dt_ms / 1000.0
        self.compute_stats["step_latencies_ms"].append(dt_ms)
        return pred

    # -------------------------------------------------------------------------
    # `PI01` Persistence (`< 5,242,880 B`), Telemetry & Human-Readable Dump
    # -------------------------------------------------------------------------

    def export_persistent_state(self) -> bytes:
        extra = {
            "agent_config": asdict(self.config),
            "concepts": self.concepts.to_dict(),
            "latents": self.latents.to_dict(),
            "skills": self.skills.to_dict(),
            "grounder": self.grounder.to_dict(),
            "hyper_beliefs": {str(k): v.to_dict() for k, v in sorted(self.hyper_beliefs.items())},
        }
        blob = self.substrate.export_binary(extra_meta=extra)
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"PI01 persistent state {len(blob)} B >= {PERSISTENT_BUDGET_BYTES} B")
        return blob

    def import_persistent_state(self, blob: bytes) -> None:
        extra = self.substrate.import_binary(blob)
        ac = extra.get("agent_config")
        if isinstance(ac, dict):
            for k, v in ac.items():
                if hasattr(self.config, k):
                    object.__setattr__(self.config, k, v)
                if hasattr(self.substrate.config, k):
                    object.__setattr__(self.substrate.config, k, v)
            # Propagate restored config flags to all sub-modules for 100% exact PI01 round-trip!
            self.substrate.pooler.enable_history_k = bool(self.config.enable_history_k)
            self.concepts.enabled = bool(self.config.enable_v1_predicates)
            self.latents.enabled = bool(self.config.enable_v2_latents and (not self.config.enable_history_k))
            self.skills.enabled = bool(self.config.enable_v3_skills)
            self.planner.enable_k2_tube = bool(self.config.enable_k2_tube)
            self.explorer.enable_two_part_prefix = bool(self.config.enable_two_part_prefix)
        self.concepts.load_dict(extra.get("concepts", {}))
        self.latents.load_dict(extra.get("latents", {}))
        self.skills.load_dict(extra.get("skills", {}))
        self.grounder.load_dict(extra.get("grounder", {}))
        self.hyper_beliefs = {
            int(k): HyperoctahedralBelief.from_dict(v)
            for k, v in extra.get("hyper_beliefs", {}).items()
        }
        self.episode_reset()

    def persistent_state_sha256(self) -> str:
        return hashlib.sha256(self.export_persistent_state()).hexdigest()

    def dump_invented_vocabulary(self) -> dict[str, Any]:
        """Human-readable dump of all invented `V1` predicates, `V2` latents/motifs, and `V3` skills."""
        return {
            "scopes_detected": len(self.substrate.scope_detector.scopes),
            "bocpd_splits": int(self.substrate.scope_detector.bocpd_splits),
            "v1_predicates": self.concepts.dump_readable(),
            "v2_latents": self.latents.dump_readable(),
            "v3_skills": self.skills.dump_readable(),
            "clutrr_compose_rules": sum(len(v) for v in self.substrate.oriented_comp_rules.values()),
        }

    def collect_stats(self) -> dict[str, Any]:
        blob = self.export_persistent_state()
        lats = self.compute_stats["step_latencies_ms"]
        p50 = float(np.median(lats)) if lats else 0.0
        p95 = float(np.percentile(lats, 95)) if lats else 0.0
        obs_n = max(1, int(self.substrate.stats["observe_count"]))
        return {
            "core_backend": self.config.core_backend,
            "persistent_bytes": len(blob),
            "persistent_budget_bytes": PERSISTENT_BUDGET_BYTES,
            "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
            "persistent_sha256": hashlib.sha256(blob).hexdigest(),
            "bytes_breakdown": self.substrate.persistent_bytes_breakdown(),
            "basis_delta_norm": self.substrate.basis_delta_norm(),
            "substrate": dict(self.substrate.stats),
            "planner": dict(self.planner.stats),
            "explorer": dict(self.explorer.stats),
            "v1_stats": dict(self.concepts.stats),
            "v2_stats": dict(self.latents.stats),
            "v3_stats": dict(self.skills.stats),
            "vocab_counts": {
                "v1_predicates": len(self.concepts.specs),
                "v2_latent_vars": len(self.latents.specs),
                "v2_motifs": len(self.latents.motifs),
                "v3_skills_admitted": sum(1 for s in self.skills.skills.values() if s.admitted and not s.suspended),
                "v3_skills_total": len(self.skills.skills),
                "scopes": len(self.substrate.scope_detector.scopes),
                "clutrr_comp_rules": sum(len(v) for v in self.substrate.oriented_comp_rules.values()),
            },
            "surprise_rate": float(self.substrate.stats["surprise_count"] / obs_n),
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "compute": {
                "inference_time_s": float(self.compute_stats["inference_time_s"]),
                "online_update_time_s": float(self.compute_stats["online_update_time_s"]),
                "consolidation_time_s": float(self.compute_stats["consolidation_time_s"]),
                "vocab_invention_time_s": float(self.compute_stats["vocab_invention_time_s"]),
            },
        }


def _empty_sim() -> Any:
    from .planner import _SimState
    return _SimState()
