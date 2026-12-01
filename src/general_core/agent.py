"""Unified GeneralCoreAgent integrating Engines 1-4 with < 5 MiB persistent serialization.

Strictly separates:
  - PERSISTENT state (serialized into uncompressed JSON bytes < 5,242,880 B):
    `(PERSISTENT, COMMITTED)` rules, `(PERSISTENT, UNCERTAIN)` version spaces,
    `EpisodicParamSchema` structural schemas, Yoneda profiles, `CrossSituationalGoalGrounder`
    log-odds table, and reward sufficient statistics.
  - EPISODIC working memory (0 disk bytes, explicitly zeroed on `episode_reset()`):
    `(EPISODIC, *)` bindings, SNLP plan cache, wavefront buffers, prompt trial beam,
    and transient counterexample witnesses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

from .grounder import CandidateGoalPlan, CrossSituationalGoalGrounder
from .inducer import OrthogonalRuleAndGoalInducer
from .planner import CausalLinkAndWavefrontPlanner, goals_satisfied
from .prober import VersionSpaceActiveProber
from .types import ActionCall, GoalLiteral, RelState, augment_coord_relations
from .yoneda import YonedaTypeProfiler

PERSISTENT_BUDGET_BYTES = 5_242_880  # 5 MiB strict cap


@dataclass(frozen=True)
class CoreConfig:
    """Configuration for `GeneralCoreAgent`, including mandatory Section 5.2 ablation switches."""

    seed: int = 0
    # Engine 1 knobs
    default_max_vars: int = 6
    default_max_hops: int = 2
    default_max_lits: int = 32
    default_beam_size: int = 16
    n_min_commit: int = 2
    tau_null: float = 0.45
    tau_commit: float = 0.35
    enable_null_recovery: bool = True
    non_lifted_tabular: bool = False
    # Engine 2 knobs
    max_snlp_steps: int = 12
    max_snlp_nodes: int = 384
    m_max_wavefront: int = 1024
    max_bb_evals: int = 64
    position_only_wavefront_no_cegar: bool = False
    ac3_no_snlp_threats: bool = False
    naive_relstate_astar: bool = False
    astar_max_expansions: int = 2000
    # Engine 3 knobs
    prober_mode: str = "ec2"  # "ec2" | "epsilon_greedy" | "fixed_k_explore" | "random"
    epsilon: float = 0.2
    fixed_k: int = 8


class GeneralCoreAgent:
    """One compact frozen core solving unseen domains purely through `RelState`."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        self.config = config or CoreConfig()
        self.yoneda = YonedaTypeProfiler()
        self.inducer = OrthogonalRuleAndGoalInducer(
            self.yoneda,
            default_max_vars=self.config.default_max_vars,
            default_max_hops=self.config.default_max_hops,
            default_max_lits=self.config.default_max_lits,
            default_beam_size=self.config.default_beam_size,
            n_min_commit=self.config.n_min_commit,
            tau_null=self.config.tau_null,
            tau_commit=self.config.tau_commit,
            enable_null_recovery=self.config.enable_null_recovery,
            non_lifted_tabular=self.config.non_lifted_tabular,
        )
        self.grounder = CrossSituationalGoalGrounder()
        self.planner = CausalLinkAndWavefrontPlanner(
            self.inducer,
            self.yoneda,
            max_snlp_steps=self.config.max_snlp_steps,
            max_snlp_nodes=self.config.max_snlp_nodes,
            m_max_wavefront=self.config.m_max_wavefront,
            max_bb_evals=self.config.max_bb_evals,
            position_only_wavefront_no_cegar=self.config.position_only_wavefront_no_cegar,
            ac3_no_snlp_threats=self.config.ac3_no_snlp_threats,
            naive_relstate_astar=self.config.naive_relstate_astar,
            astar_max_expansions=self.config.astar_max_expansions,
        )
        self.prober = VersionSpaceActiveProber(
            self.inducer,
            self.planner,
            mode=self.config.prober_mode,
            epsilon=self.config.epsilon,
            fixed_k=self.config.fixed_k,
            seed=self.config.seed,
        )
        self._active_prompt_candidate: CandidateGoalPlan | None = None

    def episode_reset(self) -> None:
        """Reset ALL EPISODIC working memory cleanly (0 disk bytes)."""
        self.inducer.episode_reset()
        self.grounder.episode_reset()
        self.planner.clear_cache()
        self.prober.episode_reset()
        self._active_prompt_candidate = None

    def _resolve_goals(self, aug_state: RelState) -> tuple[GoalLiteral, ...]:
        if aug_state.goal:
            return aug_state.goal
        if aug_state.prompt_tokens:
            self.grounder.register_initial_state(aug_state)
            candidates = self.grounder.compile_prompt(aug_state.prompt_tokens, aug_state)
            if candidates:
                self._active_prompt_candidate = candidates[0]
                return candidates[0].goal_literals
        return ()

    def select_action(
        self,
        state: RelState,
        *,
        remaining_steps: int = 20,
        remaining_trials_in_episode: int = 1,
    ) -> ActionCall:
        """Select one legal primitive `ActionCall` for `state`."""
        if not state.available_actions:
            raise ValueError("RelState.available_actions must be non-empty")

        aug = augment_coord_relations(state)
        if aug.prompt_tokens and not aug.goal:
            self.grounder.register_initial_state(aug)

        # Fast path for random baseline
        if self.config.prober_mode == "random":
            act = self.prober.select_probe_or_explore(aug)
            assert act is not None
            self.prober.record_action_tried(act.act_id)
            return act

        goals = self._resolve_goals(aug)

        # If a prompt candidate goal was ALREADY satisfied without triggering episode `done=True`,
        # eliminate it from the `(EPISODIC, UNCERTAIN)` goal beam and re-resolve!
        if (
            self._active_prompt_candidate is not None
            and not aug.goal
            and goals
            and goals_satisfied(goals, aug)
        ):
            g0 = goals[0]
            sk = ("edge_present", g0.key) if g0.kind == "edge_present" else ("disc_eq", g0.key, int(g0.target))  # type: ignore[arg-type]
            if self._active_prompt_candidate.target_entity is not None:
                self.grounder.mark_candidate_failed(sk, self._active_prompt_candidate.target_entity)
            self.planner.clear_cache()
            self._active_prompt_candidate = None
            goals = self._resolve_goals(aug)

        # 1. Check O(1) cached plan when no surprise occurred and no episodic uncertainty requires probing
        has_uncertain_ep = bool(self.inducer.uncertain_episodic_bindings())
        if not has_uncertain_ep and self.config.prober_mode == "ec2":
            cached = self.planner.next_cached_action(aug, goals)
            if cached is not None:
                self.prober.record_action_tried(cached.act_id)
                return cached

        # 2. Plan via Engine 2 (`AC-3 + SNLP + CG/CEGAR Wavefront` or `"maximize_reward"` B&B)
        plan: list[ActionCall] | None = None
        if goals:
            plan = self.planner.plan(aug, goals, horizon=remaining_steps)
            if plan and plan[0] in aug.available_actions:
                # Cache remaining steps for O(1) execution if unsurprised
                self.planner._cached_goal_sig = goals
                self.planner._cached_plan.clear()
                self.planner._cached_plan.extend(plan[1:])
            else:
                plan = None

        planned_first = plan[0] if plan else None

        # 3. Consult Engine 3 (`VersionSpaceActiveProber` / ablation prober)
        probe_act = self.prober.select_probe_or_explore(
            aug,
            planned_action=planned_first,
            remaining_steps=remaining_steps,
            remaining_trials_in_episode=remaining_trials_in_episode,
        )
        if probe_act is not None:
            self.planner.clear_cache()
            self.prober.record_action_tried(probe_act.act_id)
            return probe_act

        if planned_first is not None:
            self.prober.record_action_tried(planned_first.act_id)
            return planned_first

        # Fallback: bootstrap exploration
        fallback = self.prober._select_bootstrap_action(aug)
        self.prober.record_action_tried(fallback.act_id)
        return fallback

    def observe(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        reward: float = 0.0,
        done: bool = False,
    ) -> bool:
        """Observe one transition, updating Engines 1, 4, and Prompt Grounder; clear plan cache on surprise."""
        surprise = self.inducer.observe(prev_state, action, next_state, reward=reward, done=done)
        if surprise:
            self.planner.clear_cache()
        if done:
            self.grounder.observe_terminal(prev_state, next_state, reward=reward, done=done)
            self.planner.clear_cache()
        return surprise

    # -----------------------------------------------------------------------
    # Persistence & < 5 MiB Verification (Excludes EPISODIC working memory!)
    # -----------------------------------------------------------------------

    def export_persistent_state(self) -> bytes:
        """Serialize ONLY PERSISTENT state (`COMMITTED` + `UNCERTAIN`) to canonical JSON bytes (< 5 MiB)."""
        payload = {
            "schema_version": "phase_h1a_v1",
            "config": asdict(self.config),
            "yoneda": self.yoneda.to_state_dict(),
            "inducer": self.inducer.to_persistent_dict(),
            "grounder": self.grounder.to_persistent_dict(),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(
                f"Persistent state size {len(blob)} B exceeds strict 5 MiB budget ({PERSISTENT_BUDGET_BYTES} B)"
            )
        return blob

    def import_persistent_state(self, blob: bytes) -> None:
        """Load PERSISTENT state from serialized bytes, leaving EPISODIC working memory empty."""
        payload = json.loads(blob.decode("utf-8"))
        self.yoneda = YonedaTypeProfiler.from_state_dict(payload["yoneda"])
        self.inducer.yoneda = self.yoneda
        self.planner.yoneda = self.yoneda
        self.inducer.load_persistent_dict(payload["inducer"])
        self.grounder.load_persistent_dict(payload["grounder"])
        self.planner.clear_cache()
        self.prober.episode_reset()
        self._active_prompt_candidate = None

    def persistent_state_sha256(self) -> str:
        return hashlib.sha256(self.export_persistent_state()).hexdigest()

    def collect_stats(self) -> dict[str, Any]:
        blob = self.export_persistent_state()
        return {
            "persistent_bytes": len(blob),
            "persistent_budget_bytes": PERSISTENT_BUDGET_BYTES,
            "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
            "persistent_sha256": hashlib.sha256(blob).hexdigest(),
            "inducer": dict(self.inducer.stats),
            "planner": dict(self.planner.stats),
            "prober": dict(self.prober.stats),
        }
