"""Unified Continual `PhaseI2CoreAgent` (`agent.py`).

Implements §0 & §2 of `docs/phase-i2-design.md`:
  - ONE persistent `PhaseI2CoreAgent` running sequentially across domains (`D1 -> ... -> D_target`)
    using ONLY `episode_reset()`, `select_action()`, and `observe()` (ZERO `set_domain()` hints!).
  - ZERO hand-engineered `z_ctx` features, STRICTLY ONE `UnifiedBeliefPlanner` with ZERO
    predefined Python `skill_kind` handlers.
  - Integrates:
      * `StreamScopeDetector` + `BoundedBOCPDTracker` + `RoleAligner` (`role_aligner.py`)
      * Dual-backend `PhaseI2Substrate` (`"views3"` vs. `"simple_mlp"`, `PI02` `< 5 MiB`, `substrate.py`)
      * Contact-gated Local SCM (`ConceptInventor`, Two-Stage `CausalLatentSCM` with block-randomized
        L2 setter confirmation & deterministic initial-state abduction, `scm.py`)
      * Three-State Empirical Selection Diagrams (`TransportEngine`, `transport.py`)
      * `BoundedCausalConstructor` (typed AST / `uint16` bytecode VM + trace pruning + Stitch DAG
        synthesis, `constructor.py`)
      * Single `UnifiedBeliefPlanner` + Universal Cut-Set Dead-End Gate (`planner.py`)
      * Two-Stage L2 `InterventionalExplorer` (`explorer.py`)
      * Scoped `CrossSituationalPromptGrounder` (`grounder.py`)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import math
import time
from typing import Any, Literal

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral, RelState
from .constructor import BoundedCausalConstructor
from .explorer import InterventionalExplorer
from .grounder import CrossSituationalPromptGrounder, GroundedPromptCandidate
from .planner import UnifiedBeliefPlanner, _SimState
from .role_aligner import (
    OP_ROLE_EGO_TURN,
    OP_ROLE_GRAPH_MOVE,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    OP_ROLE_UNKNOWN,
)
from .scm import CausalLatentSCM, ConceptInventor, v2_audit_triggered
from .substrate import (
    BeliefSlotState,
    HyperoctahedralBelief,
    PERSISTENT_BUDGET_BYTES,
    PI02_MAGIC,
    PhaseI2Substrate,
    PhaseI2SubstrateConfig,
)
from .transport import (
    LOCUS_ATTACH_RELEASE,
    LOCUS_OP_SIDE_EFFECT,
    TransportEngine,
)


@dataclass(frozen=True)
class PhaseI2CoreConfig:
    """Configuration & §3.1 orthogonal experimental arm switches for `PhaseI2CoreAgent`."""

    seed: int = 0
    d: int = 64
    k: int = 4
    h: int = 32
    core_backend: Literal["views3", "simple_mlp"] = "views3"
    # Vocabulary & constructor switches
    enable_v1_predicates: bool = True
    enable_v2_latents: bool = True
    enable_constructor: bool = True
    # Orthogonal mechanism isolation switches (§3.1)
    pruning_mode: Literal["rollout_cf", "backward_slice", "none"] = "rollout_cf"
    allow_invoke_module: bool = True
    use_bytecode_vm: bool = True
    fixed_skill_families_mode: bool = False
    use_contact_gating: bool = True
    use_l2_setter_confirm: bool = True
    assume_transport_invariant: bool = False
    # Retained Phase I.1 comparators
    enable_history_k: bool = False
    freeze_weights: bool = False
    enable_k2_tube: bool = True
    enable_two_part_prefix: bool = True
    # Consolidation cadence (§4.1)
    consolidate_steps: int = 20
    consolidate_lr: float = 0.018
    consolidate_every_surprises: int = 12
    ewc_lambda: float = 1.5
    # Episode-boundary sleep: an episode that ends without `done` (timeout) still consolidates its
    # unconsolidated evidence once, so failures explained away online by a `V2` latent flip (which do not
    # count toward `consolidate_every_surprises`) still reach the `V1`/`V2` audits.
    sleep_on_episode_timeout: bool = True


class PhaseI2CoreAgent:
    """Single continual zero-`z_ctx` Causal Compositional Constructor agent (`src/phase_i2_core/`)."""

    def __init__(self, config: PhaseI2CoreConfig | None = None) -> None:
        self.config = config or PhaseI2CoreConfig()
        sub_cfg = PhaseI2SubstrateConfig(
            d=self.config.d,
            k=self.config.k,
            h=self.config.h,
            seed=self.config.seed,
            core_backend=self.config.core_backend,
            freeze_weights=self.config.freeze_weights,
            enable_history_k=self.config.enable_history_k,
            use_contact_gating=self.config.use_contact_gating,
            consolidate_steps=self.config.consolidate_steps,
            consolidate_lr=self.config.consolidate_lr,
            ewc_lambda=self.config.ewc_lambda,
        )
        self.substrate = PhaseI2Substrate(sub_cfg)
        self.transport = TransportEngine(assume_invariant=self.config.assume_transport_invariant)
        self.concepts = ConceptInventor(enabled=self.config.enable_v1_predicates)
        self.latents = CausalLatentSCM(
            enabled=self.config.enable_v2_latents and (not self.config.enable_history_k),
            use_l2_setter_confirm=self.config.use_l2_setter_confirm,
            use_contact_gating=self.config.use_contact_gating,
            agent_seed=self.config.seed,
        )
        self.constructor = BoundedCausalConstructor(
            enabled=self.config.enable_constructor,
            pruning_mode=self.config.pruning_mode,
            allow_invoke_module=self.config.allow_invoke_module,
            use_bytecode_vm=self.config.use_bytecode_vm,
            fixed_skill_families_mode=self.config.fixed_skill_families_mode,
        )
        self.skills = self.constructor  # clean alias for telemetry parity
        self.planner = UnifiedBeliefPlanner(
            self.substrate,
            self.concepts,
            self.latents,
            self.constructor,
            transport=self.transport,
            enable_k2_tube=self.config.enable_k2_tube,
        )
        self.explorer = InterventionalExplorer(
            self.substrate,
            self.planner,
            self.latents,
            transport=self.transport,
            seed=self.config.seed,
            enable_two_part_prefix=self.config.enable_two_part_prefix,
        )
        self.grounder = CrossSituationalPromptGrounder(self.substrate)
        self.hyper_beliefs: dict[int, HyperoctahedralBelief] = {}

        # Ephemeral episode runtime state
        self._cached_plan: deque[ActionCall] = deque()
        self._active_prompt_cand: GroundedPromptCandidate | None = None
        self._surprises_since_consolidate: int = 0
        self._scope_consolidations: dict[int, int] = {}
        self._ep_episodic_updates: int = 0
        self._ep_deltas_for_subspace: list[np.ndarray] = []
        self._ep_noop_tabu: set[tuple[int, ActionCall]] = set()
        self._last_belief_slot: BeliefSlotState | None = None
        self._ep_last_used_prog_ids: list[int] = []
        # Scope id with observations not yet consolidated (cleared by every sleep); `None` when clean
        self._unconsolidated_scope_id: int | None = None

        self.compute_stats: dict[str, Any] = {
            "inference_time_s": 0.0,
            "online_update_time_s": 0.0,
            "consolidation_time_s": 0.0,
            "vocab_invention_time_s": 0.0,
            "step_latencies_ms": [],
        }

    def set_frozen(self, frozen: bool) -> None:
        object.__setattr__(self.config, "freeze_weights", bool(frozen))
        object.__setattr__(self.substrate.config, "freeze_weights", bool(frozen))

    def episode_reset(self) -> None:
        self._sleep_at_episode_boundary()
        self.substrate.episode_reset()
        self.latents.episode_reset()
        self.constructor.episode_reset()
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
        self._ep_last_used_prog_ids.clear()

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

        preds = self.concepts.materialize_predicates(slot, scope, self.substrate.role_aligner)
        lats = self.latents.init_episode_beliefs(slot, scope, transport=self.transport)
        slot.active_predicates = preds
        slot.latent_beliefs = lats
        slot.contact_graph = self.substrate.compute_contact_graph(slot, scope)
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

        # Eliminate satisfied non-terminal grounded prompt distractors
        if (
            self._active_prompt_cand is not None
            and not state.goal
            and goals
            and not self._cached_plan
            and self.planner.goal_satisfied_sim(
                slot,
                _SimState(),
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

        # 0. Active Stage 2b block-randomized setter confirmation trial takes clean precedence until sealed!
        tr = self.latents.active_trial
        if (
            not self.config.freeze_weights
            and tr is not None
            and (not tr.sealed)
            and tr.scope_id == scope.scope_id
        ):
            self._cached_plan.clear()
            self._ep_last_used_prog_ids.clear()
            act = self.explorer.select_exploration_action(
                slot, scope, remaining_steps=remaining_steps, hyper_belief=hb
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.compute_stats["inference_time_s"] += dt_ms / 1000.0
            self.compute_stats["step_latencies_ms"].append(dt_ms)
            return act

        # 1. Fast O(1) cached plan step if unsurprised
        if self._cached_plan:
            nxt = self._cached_plan.popleft()
            if nxt in state.available_actions:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return nxt
            self._cached_plan.clear()
            self._ep_last_used_prog_ids.clear()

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
                self._ep_last_used_prog_ids.clear()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return mod_act

        # 3. Single `UnifiedBeliefPlanner` (`WA*` + generic `BoundedCausalConstructor`, ZERO skill_kind!)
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
            self._ep_last_used_prog_ids = list(self.planner.last_plan_prog_ids)
            act = plan[0]
        else:
            # 4. Two-Stage L2 Interventional Exploration (routed through neural inference!)
            self._ep_last_used_prog_ids.clear()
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
        scope = self.substrate.scope_detector.get_active_scope()
        next_slot = self.substrate.filter._last_slot
        assert next_slot is not None
        next_slot.scope_id = scope.scope_id
        next_slot.active_predicates = self.concepts.materialize_predicates(next_slot, scope, self.substrate.role_aligner)
        next_slot.contact_graph = self.substrate.compute_contact_graph(next_slot, scope)

        if not self.config.freeze_weights:
            w_attr_locals = self.concepts.get_witness_attr_locals(scope.scope_id)

            # 1. V2 Bayes belief filter + Stage 2b randomized trial controller
            u_obs_pre, v_obs_pre = self.substrate.resolve_uv_for_action(prev_slot, scope, action)
            if v_obs_pre is None and prev_slot.coord_fibers and not action.args:
                v_obs_pre = self.substrate.resolve_front_entity(prev_slot, scope)
            v1_ok_pre = True
            if v_obs_pre is not None:
                for ps_c, psp_c in self.concepts.specs.items():
                    if psp_c.kind == "WitnessAttrMatch":
                        if (
                            scope.scope_id not in psp_c.scope_bindings
                            or (u_obs_pre, ps_c, v_obs_pre) not in prev_slot.active_predicates
                        ):
                            v1_ok_pre = False
                            break
                    elif psp_c.kind == "ExistsAttachedWithTag":
                        orig_b = psp_c.scope_bindings.get(psp_c.origin_scope, {})
                        cur_b = psp_c.scope_bindings.get(scope.scope_id, orig_b)
                        if int(cur_b.get("val_local", orig_b.get("val_local", 1))) > 0:
                            if (
                                scope.scope_id not in psp_c.scope_bindings
                                or (u_obs_pre, ps_c, v_obs_pre) not in prev_slot.active_predicates
                            ):
                                v1_ok_pre = False
                                break
            v2_confirmed_before = {ls for ls, sp in self.latents.specs.items() if not sp.provisional}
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
                witness_attr_locals=w_attr_locals,
                transport=self.transport,
                v1_preconds_ok=v1_ok_pre,
            )
            next_slot.latent_beliefs = new_lats
            v2_confirmed_now = {ls for ls, sp in self.latents.specs.items() if not sp.provisional}
            for nls in sorted(v2_confirmed_now - v2_confirmed_before):
                nsp = self.latents.specs.get(nls)
                if nsp is not None and nsp.gated_slot_id in self.substrate.slots:
                    self._refresh_mode_replay(self.substrate.slots[nsp.gated_slot_id], scope, lat_spec=nsp)
                    self.substrate.consolidate()
                    self._cached_plan.clear()

            # 2. Cross-domain precondition linking & 3-state Selection Diagram tracking
            u_obs, v_obs = self.substrate.resolve_uv_for_action(prev_slot, scope, action)
            if v_obs is None and prev_slot.coord_fibers and not action.args:
                v_obs = self.substrate.resolve_front_entity(prev_slot, scope)
            contact_ok = self.substrate.has_contact(prev_slot, scope, u_obs, v_obs, require_facing=(not action.args))

            if signals.w_change > 0.5 and signals.assigned_mode >= 0:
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
                                if psp.kind == "WitnessAttrMatch" and sl_m.effect_kind == "disc_overwrite" and sl_m.target_role not in ("focal", "held"):
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                                    exact_atls = self.concepts.infer_witness_matching_attr(prev_slot, scope, u_obs, v_obs)
                                    if len(exact_atls) == 1:
                                        b = psp.scope_bindings[scope.scope_id]
                                        al0 = b.get("attach_local", b.get("attach_locals", [-9001])[0])
                                        psp.scope_bindings[scope.scope_id] = {
                                            "kind": "WitnessAttrMatch",
                                            "attach_local": al0,
                                            "attr_local": next(iter(exact_atls)),
                                        }
                                elif psp.kind == "ExistsAttachedWithTag" and sl_m.effect_kind == "disc_overwrite" and sl_m.target_role not in ("focal", "held"):
                                    b_t = psp.scope_bindings[scope.scope_id]
                                    if int(b_t.get("val_local", 1)) > 0:
                                        hm_slots = [
                                            sl_h for sl_h in self.substrate.slots.values()
                                            if sl_h.scope_id == scope.scope_id and sl_h.effect_kind == "disc_overwrite" and sl_h.target_role == "held"
                                        ]
                                        if hm_slots:
                                            if ps not in sl_m.required_pred_slots:
                                                sl_m.required_pred_slots.append(ps)
                                            al0_t = b_t.get("attach_local", b_t.get("attach_locals", [-9001])[0])
                                            psp.scope_bindings[scope.scope_id] = {
                                                "kind": "ExistsAttachedWithTag",
                                                "attach_local": al0_t,
                                                "attr_local": hm_slots[0].disc_attr_local,
                                                "val_local": int(b_t.get("val_local", 1)),
                                            }
                                elif psp.kind == "NegatedRoleNeighbor" and sl_m.effect_kind == "translation" and len(sl_m.translation_roles) >= 2:
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                                elif psp.kind == "ComposeRel" and sibling_requires_ps and sl_m.effect_kind == "disc_overwrite" and sl_m.target_role not in ("focal", "held"):
                                    if ps not in sl_m.required_pred_slots:
                                        sl_m.required_pred_slots.append(ps)
                    v_sig_obs = self.substrate.entity_local_sig(prev_slot, scope, v_obs) if v_obs is not None else ()
                    w_atls_now = self.concepts.get_witness_attr_locals(scope.scope_id)
                    v_cls_obs = (
                        self.latents._class_sig(v_sig_obs, scope, self.substrate, w_atls_now)
                        if v_obs is not None
                        else None
                    )
                    # Evict any stale provisional setter motif targeting `v_obs` with a DIFFERENT unknown gated_local_act
                    # (or targeting a DIFFERENT entity class with `sl_m.local_act`), now that we know `sl_m` works on `v_obs`!
                    if sl_m.effect_kind == "disc_overwrite" and sl_m.target_role not in ("focal", "held") and v_obs is not None:
                        drop_ls: list[int] = []
                        for ls_d, lsp_d in self.latents.specs.items():
                            if lsp_d.scope_id != scope.scope_id or lsp_d.kind != "setter" or not lsp_d.provisional:
                                continue
                            g_cls_d = self.latents._class_sig(lsp_d.gated_target_sig, scope, self.substrate, w_atls_now)
                            s_cls_d = self.latents._class_sig(lsp_d.setter_target_sig, scope, self.substrate, w_atls_now)
                            matches_v = g_cls_d is not None and self.latents._sig_matches(g_cls_d, v_cls_obs)
                            matches_setter = s_cls_d is not None and self.latents._sig_matches(s_cls_d, v_cls_obs)
                            if matches_v and lsp_d.gated_local_act != sl_m.local_act:
                                drop_ls.append(ls_d)
                            elif (not matches_v) and lsp_d.gated_local_act == sl_m.local_act and g_cls_d is not None:
                                drop_ls.append(ls_d)
                            elif matches_setter:
                                # A genuine V2 hidden-state setter entity is silent (`w_change < 0.5`); an entity
                                # that visibly toggles (e.g. cursed_resonator setting RUNG=1) is NOT a silent switch!
                                self.latents._tried_motif_setters.setdefault(scope.scope_id, set()).add(
                                    (lsp_d.gated_local_act, lsp_d.setter_local_act, lsp_d.setter_target_sig)
                                )
                                drop_ls.append(ls_d)
                        for ls_d in drop_ls:
                            self.latents.specs.pop(ls_d, None)
                            for sl_cl in self.substrate.slots.values():
                                if ls_d in sl_cl.required_lat_slots:
                                    sl_cl.required_lat_slots.remove(ls_d)
                    for ls, lsp in self.latents.specs.items():
                        if lsp.scope_id == scope.scope_id and lsp.gated_local_act == sl_m.local_act:
                            if lsp.entity_scoped and sl_m.effect_kind == "translation" and sl_m.translation_roles == ("focal",):
                                continue
                            if lsp.gated_target_sig is not None and v_obs is not None:
                                g_cls_p = self.latents._class_sig(lsp.gated_target_sig, scope, self.substrate, w_atls_now)
                                if not self.latents._sig_matches(g_cls_p, v_cls_obs):
                                    continue
                                if g_cls_p is not None and g_cls_p != lsp.gated_target_sig:
                                    lsp.gated_target_sig = g_cls_p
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

                # Track l3_attach_release_mode in Selection Diagram
                if sl_m is not None and sl_m.effect_kind == "struct_edge":
                    has_drop = any(
                        other.scope_id == scope.scope_id and other.effect_kind == "struct_edge"
                        and (other.pres_change > 0 or (bool(other.del_rels_local) and not other.add_rels_local))
                        for other in self.substrate.slots.values()
                    )
                    self.transport.record_locus_observation(
                        "global:attach",
                        LOCUS_ATTACH_RELEASE,
                        scope.scope_id,
                        signature="cap1_drop" if has_drop else "swap",
                    )

            if signals.w_change > 0.5 and self._ep_last_used_prog_ids:
                for pid in self._ep_last_used_prog_ids:
                    psp = self.constructor.programs.get(pid)
                    if psp is not None and psp.admitted and psp.origin_scope != scope.scope_id:
                        self.transport.record_local_rollout_outcome(
                            psp.item_key(), scope.scope_id, agreed=True
                        )

            if signals.w_change < 0.5:
                # Online surprise revocation on Selection Diagrams (`l6_op_side_effect_law`):
                # ONLY attribute surprise to the specific constructor program(s) currently executing!
                if signals.s_surprise > 0.5 and contact_ok and self._ep_last_used_prog_ids:
                    max_q = max(signals.q_assign.values()) if signals.q_assign else 0.0
                    if max_q >= 0.90:
                        nll = -math.log(max(1e-6, 1.0 - max_q))
                        if nll > 2.5:
                            for pid in self._ep_last_used_prog_ids:
                                psp = self.constructor.programs.get(pid)
                                if psp is not None and psp.admitted and psp.origin_scope != scope.scope_id:
                                    self.transport.revoke_on_surprise(
                                        psp.item_key(), LOCUS_OP_SIDE_EFFECT, scope.scope_id, surprise_nll=nll
                                    )
                                    self.transport.record_local_rollout_outcome(
                                        psp.item_key(), scope.scope_id, agreed=False
                                    )

                motif_spec = self.latents.maybe_activate_motif_on_diag_zero(
                    prev_slot,
                    action,
                    scope,
                    self.substrate,
                    reward=reward,
                    w_change=signals.w_change,
                    transport=self.transport,
                )
                if motif_spec is None:
                    w_attrs = (
                        self.concepts.infer_witness_matching_attr(prev_slot, scope, u_obs, v_obs)
                        if v_obs is not None
                        else set()
                    )
                    # Only treat a goal-entity failure as an unexplained V2 latch if all known V1
                    # witness/tag preconditions (including transferred ones awaiting attachment discovery!)
                    # ALREADY hold on `(u_obs, v_obs)`!
                    v1_ok_for_v2 = True
                    if v_obs is not None:
                        for ps_c, psp_c in self.concepts.specs.items():
                            if psp_c.kind == "WitnessAttrMatch":
                                if (
                                    scope.scope_id not in psp_c.scope_bindings
                                    or (u_obs, ps_c, v_obs) not in prev_slot.active_predicates
                                ):
                                    v1_ok_for_v2 = False
                                    break
                            elif psp_c.kind == "ExistsAttachedWithTag":
                                orig_b = psp_c.scope_bindings.get(psp_c.origin_scope, {})
                                cur_b = psp_c.scope_bindings.get(scope.scope_id, orig_b)
                                if int(cur_b.get("val_local", orig_b.get("val_local", 1))) > 0:
                                    if (
                                        scope.scope_id not in psp_c.scope_bindings
                                        or (u_obs, ps_c, v_obs) not in prev_slot.active_predicates
                                    ):
                                        v1_ok_for_v2 = False
                                        break
                    motif_spec = self.latents.maybe_activate_motif_on_aliased_failure(
                        prev_slot,
                        action,
                        scope,
                        self.substrate,
                        w_change=signals.w_change,
                        witness_attr_locals=w_attrs | w_attr_locals,
                        transport=self.transport,
                        v1_preconds_satisfied=v1_ok_for_v2,
                    )
                if motif_spec is not None:
                    next_slot.latent_beliefs = dict(self.latents.beliefs)
                    self._cached_plan.clear()

            # 3. Record step for BoundedCausalConstructor trace pruning & Stitch synthesis
            la = scope.act_to_local.get(int(action.act_id), -1)
            op_role = self.substrate.role_aligner.get_op_role_name(scope, action.act_id)
            if signals.assigned_mode >= 0:
                sl_a = self.substrate.slots.get(signals.assigned_mode)
                if sl_a is not None and sl_a.effect_kind == "translation" and len(sl_a.translation_roles) >= 2:
                    op_role = OP_ROLE_TRANS_COUPLED
            self.constructor.record_step(
                prev_slot,
                action,
                la,
                op_role,
                signals.w_change,
                next_slot,
                reward,
                done,
                observed_delta=signals.observed_delta,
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
                    cd_st = prev_slot.z_mean.get(action.args[0], {})
                    if cd_st and la >= 0:
                        main_fid = max(cd_st.keys(), key=lambda f: len(cd_st[f]))
                        v_round = tuple(round(float(x), 1) for x in cd_st[main_fid])
                        tsig_m = self.substrate.entity_local_sig(prev_slot, scope, action.args[1])
                        self.substrate._ep_blocked_mod_verts.add((scope.scope_id, la, tsig_m, v_round))

            # 5. Tabu, episode-persistent failed-op guard & replanning triggers
            lat_changed = next_slot.latent_beliefs != prev_slot.latent_beliefs
            if signals.w_change < 0.5:
                if not lat_changed:
                    self._ep_noop_tabu.add((self.explorer.local_state_sig(prev_slot), action))
                    self._cached_plan.clear()
                if op_role in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR) or lat_changed:
                    self.planner._ep_failed_ops.clear()
                elif (
                    la >= 0
                    and v_obs is not None
                    and op_role not in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE, OP_ROLE_GRAPH_MOVE)
                    and contact_ok
                ):
                    v_sig_f = self.substrate.entity_local_sig(prev_slot, scope, v_obs)
                    held_sig_f = self.explorer._current_held_sig_any(prev_slot, scope)
                    self.planner._ep_failed_ops.add((scope.scope_id, la, v_sig_f, held_sig_f, True))
            else:
                self._ep_noop_tabu.clear()
                if lat_changed:
                    self.planner._ep_failed_ops.clear()
                elif signals.assigned_mode >= 0:
                    sl_done = self.substrate.slots.get(signals.assigned_mode)
                    if sl_done is not None and sl_done.effect_kind == "disc_overwrite" and sl_done.target_role != "focal":
                        self.planner._ep_failed_ops.clear()
            if (signals.s_surprise > 0.5 and not (lat_changed and signals.w_change < 0.5)) or signals.trial_reset:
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

        should_consolidate = (
            (not self.config.freeze_weights)
            and (
                done
                or self._surprises_since_consolidate >= self.config.consolidate_every_surprises
                or (signals.trial_reset and self._ep_episodic_updates > 0)
            )
            and len(self.substrate.transition_replay) >= 4
        )
        if not self.config.freeze_weights:
            self._unconsolidated_scope_id = int(scope.scope_id)
        if should_consolidate:
            self._run_sleep_consolidation(scope, solved=bool(done and (reward > 0.0 or next_state.goal_satisfied)))

        return bool(signals.s_surprise > 0.5)

    def _sleep_at_episode_boundary(self) -> None:
        sid = self._unconsolidated_scope_id
        self._unconsolidated_scope_id = None
        if (
            sid is None
            or not self.config.sleep_on_episode_timeout
            or self.config.freeze_weights
            or len(self.substrate.transition_replay) < 4
        ):
            return
        scope = self.substrate.scope_detector.scopes.get(sid)
        if scope is None:
            return
        self.compute_stats["episode_boundary_sleeps"] = int(self.compute_stats.get("episode_boundary_sleeps", 0)) + 1
        self._run_sleep_consolidation(scope, solved=False)

    def _run_sleep_consolidation(self, scope: Any, *, solved: bool) -> None:
        self._unconsolidated_scope_id = None
        tv0 = time.perf_counter()
        scope_modes = [
            sl for sl in self.substrate.slots.values()
            if sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.effect_kind != "noop"
        ]
        vocab_changed = False
        for mode in scope_modes:
            any_v1 = False
            max_dmdl = 0.0
            cur_bce = 0.0
            for _ in range(2):
                spec_v1, dmdl_i, bce_i = self.concepts.audit_mode(mode, scope, self.substrate, transport=self.transport)
                max_dmdl = dmdl_i
                cur_bce = bce_i
                if spec_v1 is not None:
                    any_v1 = True
                    vocab_changed = True
                    self._refresh_mode_replay(mode, scope)
                    self.latents.refresh_ep_predicates(scope, self.concepts, self.substrate.role_aligner)
                else:
                    break
            if max_dmdl < 1.0 and v2_audit_triggered(mode.witnesses, cur_bce):
                w_attr_locals = self.concepts.get_witness_attr_locals(scope.scope_id)
                spec_v2 = self.latents.audit_aliased_mode(
                    mode,
                    scope,
                    self.substrate,
                    v1_max_delta_mdl=max_dmdl,
                    current_bce=cur_bce,
                    witness_attr_locals=w_attr_locals,
                    transport=self.transport,
                )
                if spec_v2 is not None:
                    vocab_changed = True
                    self._refresh_mode_replay(mode, scope, lat_spec=spec_v2)

        # Step 2 + Step 3: Trace Pruning + Top-Down Stitch DAG Synthesis & Rollout Validation
        if solved or len(self.constructor._cur_trace) >= 3:
            admitted = self.constructor.consolidate_episode(
                scope,
                self.substrate,
                self.concepts,
                self.latents,
                solved=solved,
                planner=self.planner,
                transport=self.transport,
            )
            if admitted:
                vocab_changed = True

        self.compute_stats["vocab_invention_time_s"] += time.perf_counter() - tv0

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

    def _refresh_mode_replay(self, mode: Any, scope: Any, lat_spec: Any = None) -> None:
        recent_w = mode.witnesses[-24:]
        if any(w["y"] == 1 for w in recent_w):
            self.substrate._slot_pos_replay.get(mode.slot_id, deque()).clear()
        if any(w["y"] == 0 for w in recent_w):
            self.substrate._slot_neg_replay.get(mode.slot_id, deque()).clear()
        req_preds = set(mode.required_pred_slots)
        for w in recent_w:
            u = w["u"]
            v = w["v"]
            lb = dict(w["latent_beliefs"])
            if lat_spec is not None:
                key_e = (v if v is not None else -1) if lat_spec.entity_scoped else -1
                if w["y"] == 1:
                    lb[(lat_spec.lat_slot, key_e)] = 0.98
                else:
                    lb[(lat_spec.lat_slot, key_e)] = 0.02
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
                latent_beliefs=lb,
            )
            tmp_slot.active_predicates = self.concepts.materialize_predicates(tmp_slot, scope, self.substrate.role_aligner)
            w["active_predicates"] = tmp_slot.active_predicates
            # For V2-gated negative witnesses, keep clean V1-satisfied negative examples so Views3 learns crisp V2 gating!
            if lat_spec is not None and w["y"] == 0 and req_preds:
                pair_ps = {ps for pu, ps, pv in tmp_slot.active_predicates if pu == u and (v is None or pv == v)}
                if not req_preds.issubset(pair_ps):
                    continue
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
    # `PI02` Persistence (`< 5,242,880 B`), Telemetry & Human-Readable Dump
    # -------------------------------------------------------------------------

    def export_persistent_state(self) -> bytes:
        extra = {
            "agent_config": asdict(self.config),
            "concepts": self.concepts.to_dict(),
            "latents": self.latents.to_dict(),
            "constructor": self.constructor.to_dict(),
            "transport": self.transport.to_dict(),
            "grounder": self.grounder.to_dict(),
            "hyper_beliefs": {str(k): v.to_dict() for k, v in sorted(self.hyper_beliefs.items())},
        }
        blob = self.substrate.export_binary(extra_meta=extra)
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"PI02 persistent state {len(blob)} B >= {PERSISTENT_BUDGET_BYTES} B")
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
            self.substrate.pooler.enable_history_k = bool(self.config.enable_history_k)
            self.concepts.enabled = bool(self.config.enable_v1_predicates)
            self.latents.enabled = bool(self.config.enable_v2_latents and (not self.config.enable_history_k))
            self.latents.use_l2_setter_confirm = bool(self.config.use_l2_setter_confirm)
            self.latents.use_contact_gating = bool(self.config.use_contact_gating)
            self.constructor.enabled = bool(self.config.enable_constructor)
            self.transport.assume_invariant = bool(self.config.assume_transport_invariant)
            self.planner.enable_k2_tube = bool(self.config.enable_k2_tube)
            self.explorer.enable_two_part_prefix = bool(self.config.enable_two_part_prefix)
        self.concepts.load_dict(extra.get("concepts", {}))
        self.latents.load_dict(extra.get("latents", {}))
        self.constructor.load_dict(extra.get("constructor", {}))
        self.transport.load_dict(extra.get("transport", {}))
        self.grounder.load_dict(extra.get("grounder", {}))
        self.hyper_beliefs = {
            int(k): HyperoctahedralBelief.from_dict(v)
            for k, v in extra.get("hyper_beliefs", {}).items()
        }
        self.episode_reset()

    def persistent_state_sha256(self) -> str:
        return hashlib.sha256(self.export_persistent_state()).hexdigest()

    def dump_invented_vocabulary(self) -> dict[str, Any]:
        return {
            "scopes_detected": len(self.substrate.scope_detector.scopes),
            "bocpd_splits": int(self.substrate.scope_detector.bocpd_splits),
            "v1_predicates": self.concepts.dump_readable(),
            "v2_causal_scm": self.latents.dump_readable(),
            "constructor_library": self.constructor.dump_readable(),
            "selection_diagrams": self.transport.dump_readable(),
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
            "persistent_magic": PI02_MAGIC.decode("ascii"),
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
            "constructor_stats": dict(self.constructor.stats),
            "transport_stats": dict(self.transport.stats),
            "vocab_counts": {
                "v1_predicates": len(self.concepts.specs),
                "v2_latent_vars": len(self.latents.specs),
                "v2_motifs": len(self.latents.motifs),
                "programs_admitted": sum(1 for p in self.constructor.programs.values() if p.admitted and not p.suspended),
                "programs_total": len(self.constructor.programs),
                "hierarchical_dag_admitted": self.constructor.has_hierarchical_dag(),
                "total_library_ast_nodes": self.constructor.total_library_ast_nodes(),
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
                "rollout_prune_time_s": float(self.constructor.stats["rollout_prune_time_s"]),
                "backward_slice_time_s": float(self.constructor.stats["backward_slice_time_s"]),
                "synthesis_time_s": float(self.constructor.stats["synthesis_time_s"]),
                "bytecode_compile_time_s": float(self.constructor.stats["bytecode_compile_time_s"]),
            },
        }
