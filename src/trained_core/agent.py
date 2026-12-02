"""Unified `TrainedOperatorAgent` integrating §2.1–§2.4 with `< 5 MiB` persistent serialization (v2).

Fixes from Phase H-Op v1 audit:
  - ZERO `if freeze_weights:` short-circuits in `select_action` (freezing disables updates only!).
  - ZERO arity hardcoding (`len(args) == 2`, `len(args) == 1`, `< 4` color cap): uses learned
    action affordances (`reward_canon_acts`, `stop_canon_acts`), `rho_inv` antipodal coupling
    in `HyperoctahedralBelief`, and `Views3` state-conditioned transitions.
  - Episodic relational graphs (`CLUTRR`) strictly isolated from persistent `E_table`
    (no cross-story aliasing and no test-time `E_table` leakage).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import time
from typing import Any, Literal

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral, RelState
from .explorer import TwoPartEpistemicExplorer
from .grounder import GroundedPromptCandidate, PreActionPromptGrounder
from .meta_relations import HyperoctahedralBelief, MetaRelationEngine
from .planner import TrainedOperatorPlanner
from .substrate import (
    CTX_DIM,
    PERSISTENT_BUDGET_BYTES,
    PZ_DIM,
    OperatorSubstrate,
    SlotState,
    SubstrateConfig,
)


@dataclass(frozen=True)
class TrainedCoreConfig:
    """Configuration & mandatory §4.2 ablation switches for `TrainedOperatorAgent`."""

    seed: int = 0
    d: int = 64
    k: int = 4
    h: int = 32
    pz: int = PZ_DIM
    ctx_dim: int = CTX_DIM
    core_type: Literal["views3", "simple_mlp"] = "views3"
    # Mandatory §4.2 ablations
    freeze_weights: bool = False  # `untrained_random_weights_core` (disables learning updates ONLY)
    enable_meta_relations: bool = True  # False -> `no_meta_relation_discovery`
    enable_two_part_prefix: bool = True  # False -> `no_epistemic_prefix_1step_only`
    enable_k2_and_reset_envelope: bool = True  # False -> `iid_tube_no_reset_envelope`
    # Training cadence
    consolidate_steps: int = 20
    consolidate_lr: float = 0.018
    consolidate_every_surprises: int = 6


class TrainedOperatorAgent:
    """Unified trained operator-native core (`src/trained_core/`)."""

    def __init__(self, config: TrainedCoreConfig | None = None) -> None:
        self.config = config or TrainedCoreConfig()
        sub_cfg = SubstrateConfig(
            d=self.config.d,
            k=self.config.k,
            h=self.config.h,
            pz=self.config.pz,
            ctx_dim=self.config.ctx_dim,
            seed=self.config.seed,
            core_type=self.config.core_type,
            freeze_weights=self.config.freeze_weights,
            consolidate_steps=self.config.consolidate_steps,
            consolidate_lr=self.config.consolidate_lr,
        )
        self.substrate = OperatorSubstrate(sub_cfg)
        self.meta = MetaRelationEngine(
            enabled=self.config.enable_meta_relations,
            seed=self.config.seed,
        )
        self.planner = TrainedOperatorPlanner(
            self.substrate,
            self.meta,
            enable_k2_and_reset_envelope=self.config.enable_k2_and_reset_envelope,
        )
        self.explorer = TwoPartEpistemicExplorer(
            self.substrate,
            self.planner,
            self.meta,
            enable_two_part_prefix=self.config.enable_two_part_prefix,
            seed=self.config.seed,
        )
        self.grounder = PreActionPromptGrounder(self.substrate)
        self.hyper_belief: HyperoctahedralBelief | None = None

        self._cached_plan: deque[ActionCall] = deque()
        self._active_prompt_cand: GroundedPromptCandidate | None = None
        self._last_mode_id: int = -1
        self._prev_prev_slot: SlotState | None = None
        self._surprises_since_consolidate: int = 0
        self._ep_episodic_updates: int = 0
        self._ep_deltas_for_subspace: list[np.ndarray] = []
        self._ep_noop_tabu: set[tuple[int, ActionCall]] = set()

        self.compute_stats: dict[str, Any] = {
            "inference_time_s": 0.0,
            "online_update_time_s": 0.0,
            "consolidation_time_s": 0.0,
            "meta_discovery_time_s": 0.0,
            "step_latencies_ms": [],
        }

    def episode_reset(self) -> None:
        self.substrate.episode_reset()
        self.explorer.episode_reset()
        self.grounder.episode_reset()
        if self.hyper_belief is not None:
            self.hyper_belief.episode_reset()
        self._cached_plan.clear()
        self._active_prompt_cand = None
        self._last_mode_id = -1
        self._prev_prev_slot = None
        self._ep_episodic_updates = 0
        self._ep_deltas_for_subspace.clear()
        self._ep_noop_tabu.clear()

    def _ensure_hyper_belief(self, slot: SlotState) -> HyperoctahedralBelief | None:
        if not any(g.kind == "maximize_reward" for g in slot.raw_state.goal):
            return None
        if self.hyper_belief is None:
            max_len = 0
            for e in slot.entities:
                cd = slot.z_mean.get(e, {})
                for vec in cd.values():
                    max_len = max(max_len, len(vec))
            dim = min(3, max(2, max_len)) if max_len >= 2 else 3
            self.hyper_belief = HyperoctahedralBelief(dim=dim)
        return self.hyper_belief

    def _resolve_goals(self, slot: SlotState) -> tuple[GoalLiteral, ...]:
        if slot.raw_state.goal:
            return slot.raw_state.goal
        if slot.raw_state.prompt_tokens:
            self.grounder.register_initial_state(slot)
            cands = self.grounder.compile_prompt(slot)
            if cands:
                self._active_prompt_cand = cands[0]
                return cands[0].goal_literals
        return ()

    def select_action(
        self,
        state: RelState,
        *,
        remaining_steps: int = 20,
        remaining_trials_in_episode: int = 1,
    ) -> ActionCall:
        """Select one legal primitive `ActionCall` for `state` (ZERO `if freeze_weights:` bypass!)."""
        t0 = time.perf_counter()
        if not state.available_actions:
            raise ValueError("RelState.available_actions must be non-empty")

        slot = self.substrate.filter.ingest(state)
        hb = self._ensure_hyper_belief(slot)
        if hb is not None and not self.config.freeze_weights:
            for e in slot.entities:
                cd = slot.z_mean.get(e, {})
                if cd:
                    hb.observe_point(max(cd.values(), key=len))

        goals = self._resolve_goals(slot)

        # If a grounded prompt goal is already satisfied without `done=True` (and not mid-plan), eliminate candidate!
        if (
            self._active_prompt_cand is not None
            and not state.goal
            and goals
            and not self._cached_plan
            and self._prompt_candidate_satisfied(slot, self._active_prompt_cand)
        ):
            self.grounder.mark_target_failed(
                self._active_prompt_cand.target_entity,
                self._active_prompt_cand.effect_key,
                slot=slot,
            )
            self._cached_plan.clear()
            self._active_prompt_cand = None
            goals = self._resolve_goals(slot)

        # 1. Fast O(1) cached plan step if unsurprised
        if self._cached_plan:
            nxt = self._cached_plan.popleft()
            if nxt in state.available_actions:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return nxt
            self._cached_plan.clear()

        # 2. For continuous episodic worlds with multiple trials left: probe unprobed modifiers
        #    (strictly gated by learned reward affordances, NO arity hardcoding and NO < 4 cap!)
        if hb is not None and remaining_trials_in_episode >= 2 and self.substrate.reward_canon_acts:
            mod_act = self.explorer.select_unprobed_episodic_modifier(slot, hyper_belief=hb)
            if mod_act is not None:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.compute_stats["inference_time_s"] += dt_ms / 1000.0
                self.compute_stats["step_latencies_ms"].append(dt_ms)
                return mod_act

        # 3. Try trained-operator planner (§2.3) — executes identically even when freeze_weights=True!
        plan: list[ActionCall] | None = None
        if goals:
            if (
                self._active_prompt_cand is not None
                and self._active_prompt_cand.effect_key == "adjacent"
                and goals[0].kind == "cont_target"
                and isinstance(goals[0].target, tuple)
            ):
                has_turns = any(
                    (not a.args)
                    and any(
                        m.effect_kind == "disc_overwrite" and m.target_role == "focal"
                        for m in self.planner._active_modes_for_action(a.act_id)
                    )
                    for a in state.available_actions
                )
                nav = self.planner.plan_navigation_wavefront(
                    slot,
                    target_coord=goals[0].target,
                    adjacent_only=True,
                    require_facing=has_turns,
                    max_steps=remaining_steps,
                )
                if nav is None and has_turns:
                    nav = self.planner.plan_navigation_wavefront(
                        slot,
                        target_coord=goals[0].target,
                        adjacent_only=True,
                        require_facing=False,
                        max_steps=remaining_steps,
                    )
                if nav:
                    plan = nav
            else:
                plan = self.planner.plan(
                    slot,
                    goals,
                    horizon=remaining_steps,
                    hyper_belief=hb,
                    remaining_trials=remaining_trials_in_episode,
                )

        cur_sig = self.explorer._local_state_sig(slot)
        if plan and plan[0] in state.available_actions and (cur_sig, plan[0]) not in self._ep_noop_tabu:
            self._cached_plan.extend(plan[1:])
            act = plan[0]
        else:
            # 4. Two-Part Epistemic Exploration & Batched Views3 Cold-Start Fallback (§2.4.1)
            act = self.explorer.select_exploration_action(
                slot,
                remaining_steps=remaining_steps,
                hyper_belief=hb,
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.compute_stats["inference_time_s"] += dt_ms / 1000.0
        self.compute_stats["step_latencies_ms"].append(dt_ms)
        return act

    def _prompt_candidate_satisfied(self, slot: SlotState, cand: GroundedPromptCandidate) -> bool:
        if cand.effect_key != "adjacent":
            return TrainedOperatorPlanner.goal_satisfied(slot, cand.goal_literals)
        if not slot.focal_entities or not slot.coord_fibers:
            return False
        focal = slot.focal_entities[0]
        cf = slot.coord_fibers[0]
        fp = slot.z_mean.get(focal, {}).get(cf)
        tp = slot.z_mean.get(cand.target_entity, {}).get(cf)
        if fp is None or tp is None:
            return False
        # Strict cardinal adjacency (rejects diagonal distance sqrt(2) ~= 1.414!)
        if abs(float(np.linalg.norm(fp - tp)) - 1.0) > 0.25:
            return False
        # When facing orientation is known, also require facing the target entity!
        fd = self.substrate._infer_focal_facing_delta(slot, focal, cf)
        if fd is not None and len(fd) >= len(fp):
            if float(np.linalg.norm((fp + fd[: len(fp)]) - tp)) > 0.40:
                return False
        return True

    def _current_antipodal_delta_pairs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for k1, k2 in sorted(self.meta.inverse_pairs):
            s1 = self.substrate.slots.get(k1)
            s2 = self.substrate.slots.get(k2)
            if (
                s1 is not None
                and s2 is not None
                and s1.effect_kind == "translation"
                and s2.effect_kind == "translation"
                and (s1.ep_n_pos >= 1 or (not s1.is_episodic and s1.n_pos >= 1))
                and (s2.ep_n_pos >= 1 or (not s2.is_episodic and s2.n_pos >= 1))
            ):
                pairs.append((s1.theta_mean, s2.theta_mean))
        return pairs

    def observe(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        reward: float = 0.0,
        done: bool = False,
    ) -> bool:
        t0 = time.perf_counter()
        prev_slot = (
            self.substrate.filter._last_slot_state
            if self.substrate.filter._last_slot_state is not None
            else self.substrate.filter.ingest(prev_state)
        )
        signals = self.substrate.observe_transition(
            prev_state, action, next_state, reward=reward, done=done
        )
        next_slot = self.substrate.filter._last_slot_state
        assert next_slot is not None

        if not self.config.freeze_weights:
            blocked_rel = None
            if signals.w_change < 0.5:
                for m in self.planner._active_modes_for_action(action.act_id):
                    if m.effect_kind == "struct_edge" and m.add_rels:
                        blocked_rel = m.add_rels[0]
                        break
            self.planner.update_capacity_hypotheses(next_slot, blocked_add_rel=blocked_rel)
            self.explorer.record_outcome(
                prev_slot,
                action,
                reward,
                surprise=signals.s_surprise,
                w_change=signals.w_change,
                cont_changed=bool(signals.observed_delta["cont"]),
            )

            # Update HyperoctahedralBelief using learned reward affordances & rho_inv antipodal pairs!
            hb = self._ensure_hyper_belief(prev_slot)
            if hb is not None:
                ca = self.substrate.act_to_canon.get(action.act_id)
                if ca in self.substrate.reward_canon_acts and action.args and (abs(reward) > 1e-9 or signals.w_change > 0.5 or signals.trial_reset):
                    oid = action.args[0]
                    cd = prev_slot.z_mean.get(oid, {})
                    if cd:
                        hb.observe_reward(max(cd.values(), key=len), reward)
                elif signals.observed_delta["cont"]:
                    self._ep_episodic_updates += 1
                    for _e, _fid, dvec, _maha in signals.observed_delta["cont"]:
                        if len(dvec) >= hb.dim and float(np.linalg.norm(dvec[: hb.dim])) > 0.15:
                            self._ep_deltas_for_subspace.append(dvec[: hb.dim].copy())
                    if self._ep_deltas_for_subspace:
                        # Discover online antipodal rho_inv pairs for rotated-frame coupling!
                        if self.config.enable_meta_relations:
                            tm0 = time.perf_counter()
                            self.meta.discover_all(self.substrate)
                            self.compute_stats["meta_discovery_time_s"] += time.perf_counter() - tm0
                        hb.fit_orthogonal_subspace_from_deltas(
                            self._ep_deltas_for_subspace,
                            antipodal_pairs=self._current_antipodal_delta_pairs() if self.config.enable_meta_relations else None,
                        )

            cur_mode = signals.assigned_mode
            if cur_mode >= 0 and self._last_mode_id >= 0 and self._prev_prev_slot is not None:
                rev = (
                    next_slot.disc == self._prev_prev_slot.disc
                    and next_slot.edges == self._prev_prev_slot.edges
                )
                self.meta.record_action_pair(self._last_mode_id, cur_mode, reversed_state=rev)
            self._prev_prev_slot = prev_slot
            if cur_mode >= 0:
                self._last_mode_id = cur_mode

            if signals.w_change < 0.5:
                self._ep_noop_tabu.add((self.explorer._local_state_sig(prev_slot), action))
            else:
                self._ep_noop_tabu.clear()
            if signals.s_surprise > 0.5 or signals.trial_reset:
                self._cached_plan.clear()
                if signals.s_surprise > 0.5:
                    self._surprises_since_consolidate += 1
            if signals.trial_reset:
                self.explorer._active_experiment.clear()

            if done:
                self.grounder.observe_terminal(prev_slot, next_slot, reward=reward, done=done)
                self._cached_plan.clear()
        else:
            if done or signals.trial_reset:
                self._cached_plan.clear()

        self.compute_stats["online_update_time_s"] += time.perf_counter() - t0

        has_replay_data = len(self.substrate.transition_replay) >= 4 or (
            len(self.substrate.slot_pos_replay) >= 2 and self._ep_episodic_updates > 0
        )
        hb_post = self._ensure_hyper_belief(next_slot)
        finished_ep_probes = (
            hb_post is not None
            and self._ep_episodic_updates >= 2
            and bool(self.substrate.reward_canon_acts)
            and self.explorer.select_unprobed_episodic_modifier(next_slot, hyper_belief=hb_post) is None
        )
        should_consolidate = (
            (not self.config.freeze_weights)
            and (
                (
                    done
                    and (
                        self.substrate.stats["consolidations"] < 2
                        or self._surprises_since_consolidate > 0
                        or self._ep_episodic_updates > 0
                    )
                )
                or self._surprises_since_consolidate >= self.config.consolidate_every_surprises
                or (signals.trial_reset and self._ep_episodic_updates > 0)
                or finished_ep_probes
                or self._ep_episodic_updates >= 5
            )
            and has_replay_data
        )
        if should_consolidate:
            tc0 = time.perf_counter()
            self.substrate.consolidate(
                inverse_pairs=sorted(self.meta.inverse_pairs) if self.config.enable_meta_relations else None,
            )
            self.compute_stats["consolidation_time_s"] += time.perf_counter() - tc0

            tm0 = time.perf_counter()
            self.meta.discover_all(self.substrate)
            self.compute_stats["meta_discovery_time_s"] += time.perf_counter() - tm0
            self._surprises_since_consolidate = 0
            self._ep_episodic_updates = 0

        return bool(signals.s_surprise > 0.5)

    # -------------------------------------------------------------------------
    # Relational Meta-Induction API (CLUTRR / Dev-M2 Isolated Episodic Graphs!)
    # -------------------------------------------------------------------------

    def observe_relational_episode(
        self,
        story_edges: list[tuple[int, int, int]],
        query_triples: list[tuple[int, int, int, bool]],
        *,
        online_update: bool = False,
    ) -> None:
        """Ingest one isolated relational story graph (ZERO cross-story entity collisions!)."""
        _ = online_update
        self.substrate.observe_episodic_rel_graph(story_edges, query_triples)

    def consolidate_relational_and_discover(self, *, steps: int = 55, lr: float = 0.025) -> dict[str, Any]:
        tc0 = time.perf_counter()
        c_stats = self.substrate.consolidate(
            steps=steps,
            lr=lr,
            inverse_pairs=sorted(self.meta.inverse_pairs) if self.config.enable_meta_relations else None,
        )
        self.compute_stats["consolidation_time_s"] += time.perf_counter() - tc0

        tm0 = time.perf_counter()
        disc = self.meta.discover_all(self.substrate)
        self.compute_stats["meta_discovery_time_s"] += time.perf_counter() - tm0
        return {"consolidation": c_stats, "n_meta_discovered": len(disc)}

    def predict_relational_query(
        self,
        story_edges: list[tuple[int, int, int]],
        src_ent: int,
        dst_ent: int,
        candidate_raw_rels: list[int],
    ) -> int:
        """Predict relation between `(src_ent, dst_ent)` on an unseen episode graph.

        Combines `MetaRelationEngine.saturate_episode_slate` (derived from trained `Views3`)
        and pure operator-propagation `score_episodic_query_neural` (ZERO `E_table` leakage!).
        """
        t0 = time.perf_counter()
        e2i, sat_conf = self.meta.saturate_episode_slate(story_edges, self.substrate, max_rounds=10)
        neural_probs = self.substrate.score_episodic_query_neural(
            story_edges, src_ent, dst_ent, candidate_raw_rels
        )

        best_rel = candidate_raw_rels[0]
        best_score = -1e9
        si = e2i.get(int(src_ent))
        di = e2i.get(int(dst_ent))
        for raw_r in candidate_raw_rels:
            cr = self.substrate.rel_to_canon.get(int(raw_r))
            sid = self.substrate.rel_canon_to_slot.get(cr) if cr is not None else None
            sc = float(neural_probs.get(raw_r, 0.5))
            if sid is not None and si is not None and di is not None and sid in sat_conf:
                c_val = float(sat_conf[sid][si, di])
                if c_val > 0.05:
                    sc += 10.0 * c_val
            if sc > best_score:
                best_score = sc
                best_rel = raw_r

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.compute_stats["inference_time_s"] += dt_ms / 1000.0
        self.compute_stats["step_latencies_ms"].append(dt_ms)
        return best_rel

    # -------------------------------------------------------------------------
    # Persistence & `< 5 MiB` Verification (Uncompressed Binary + Exact Round-Trip)
    # -------------------------------------------------------------------------

    def export_persistent_state(self) -> bytes:
        extra = {
            "agent_config": asdict(self.config),
            "meta": self.meta.to_meta_dict(),
            "grounder": self.grounder.to_persistent_dict(),
            "rel_capacities": {str(k): [cap, conf] for k, (cap, conf) in self.planner.rel_capacities.items()},
        }
        if self.hyper_belief is not None:
            extra["hyper_belief"] = {
                "dim": self.hyper_belief.dim,
                "persistent_w": self.hyper_belief.persistent_w.tolist(),
                "persistent_bias": self.hyper_belief.persistent_bias,
                "persistent_bonus": self.hyper_belief.persistent_bonus,
                "persistent_obs_count": self.hyper_belief.persistent_obs_count,
                "episodes_seen": self.hyper_belief.episodes_seen,
            }
        blob = self.substrate.export_binary(extra_meta=extra)
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"Persistent state {len(blob)} B >= 5 MiB budget")
        return blob

    def import_persistent_state(self, blob: bytes) -> None:
        extra = self.substrate.import_binary(blob)
        self.meta.load_meta_dict(extra.get("meta", {}))
        self.grounder.load_persistent_dict(extra.get("grounder", {}))
        self.planner.rel_capacities = {
            int(k): (int(v[0]), bool(v[1])) for k, v in extra.get("rel_capacities", {}).items()
        }
        hb_d = extra.get("hyper_belief")
        if hb_d is not None:
            self.hyper_belief = HyperoctahedralBelief(dim=int(hb_d["dim"]))
            self.hyper_belief.persistent_w = np.asarray(hb_d["persistent_w"], dtype=np.float64)
            self.hyper_belief.persistent_bias = float(hb_d["persistent_bias"])
            self.hyper_belief.persistent_bonus = float(hb_d["persistent_bonus"])
            self.hyper_belief.persistent_obs_count = int(hb_d["persistent_obs_count"])
            self.hyper_belief.episodes_seen = int(hb_d.get("episodes_seen", 0))
        self.explorer.episode_reset()
        self.grounder.episode_reset()
        if self.hyper_belief is not None:
            self.hyper_belief.episode_reset()
        self._cached_plan.clear()
        self._active_prompt_cand = None
        self._last_mode_id = -1
        self._prev_prev_slot = None
        self._ep_episodic_updates = 0
        self._ep_deltas_for_subspace.clear()
        self._ep_noop_tabu.clear()

    def persistent_state_sha256(self) -> str:
        return hashlib.sha256(self.export_persistent_state()).hexdigest()

    def collect_stats(self) -> dict[str, Any]:
        blob = self.export_persistent_state()
        lats = self.compute_stats["step_latencies_ms"]
        p50 = float(np.median(lats)) if lats else 0.0
        p95 = float(np.percentile(lats, 95)) if lats else 0.0
        obs_n = max(1, int(self.substrate.stats["observe_count"]))
        return {
            "persistent_bytes": len(blob),
            "persistent_budget_bytes": PERSISTENT_BUDGET_BYTES,
            "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
            "persistent_sha256": hashlib.sha256(blob).hexdigest(),
            "bytes_breakdown": self.substrate.persistent_bytes_breakdown(),
            "basis_delta_norm": self.substrate.basis_delta_norm(),
            "snap_delta_norm": self.substrate.snap_delta_norm(),
            "substrate": dict(self.substrate.stats),
            "planner": dict(self.planner.stats),
            "explorer": dict(self.explorer.stats),
            "meta_counts": {
                "inverse_pairs": max(len(self.meta.inverse_pairs), self.meta.peak_inverse_pairs),
                "active_inverse_pairs": len(self.meta.inverse_pairs),
                "symmetric_slots": len(self.meta.symmetric_slots),
                "subsumptions": len(self.meta.subsumptions),
                "compositions": sum(len(v) for v in self.meta.compositions.values()) + sum(len(v) for v in self.meta.oriented_compositions.values()),
                "transitive_slots": len(self.meta.transitive_slots),
                "macros": len(self.meta.macros),
            },
            "surprise_rate": float(self.substrate.stats["surprise_count"] / obs_n),
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "compute": {
                "inference_time_s": float(self.compute_stats["inference_time_s"]),
                "online_update_time_s": float(self.compute_stats["online_update_time_s"]),
                "consolidation_time_s": float(self.compute_stats["consolidation_time_s"]),
                "meta_discovery_time_s": float(self.compute_stats["meta_discovery_time_s"]),
            },
        }
