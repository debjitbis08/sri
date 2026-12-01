"""Engine 3: VersionSpaceActiveProber (`EC^2` with Unrealizability Guard).

Implements Section 4.3 of `docs/phase-h-general-core-reset.md`:
  1. Unrealizability Gate First (`w_0` check): never run `EC^2` binary search over
     refuted candidates `h_1..h_M` when `w_0 > tau_null` (Engine 1 Recovery Ladder owns it).
  2. Decision-Relevance Gate (`EC^2`, Golovin & Krause 2011): check whether competing
     hypotheses disagree on optimal action / value; if agreeing mass >= 1 - eps or
     remaining horizon cannot exploit disambiguation, exploit immediately.
  3. Expected Information Gain Minus Risk:
       IG(a | S_t, H) = H(w) - sum_o p_o H(w_{. in B_o} / p_o)
       Score(a) = V_horizon * IG_dec_rel(a) - Risk(S_t, a).
  Also supports matched `epsilon_greedy` and `fixed_k_explore` ablation modes (§5.2).
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from .inducer import (
    EpisodicBindingCell,
    ModeRuleCell,
    OrthogonalRuleAndGoalInducer,
)
from .planner import CausalLinkAndWavefrontPlanner
from .types import (
    ActionCall,
    EpistemicStatus,
    GoalLiteral,
    RelState,
    augment_coord_relations,
)


def _entropy(weights: Sequence[float]) -> float:
    h = 0.0
    for w in weights:
        if w > 1e-12:
            h -= w * math.log(w)
    return h


class VersionSpaceActiveProber:
    """Active hypothesis-splitting prober operating strictly on `UNCERTAIN` cells."""

    def __init__(
        self,
        inducer: OrthogonalRuleAndGoalInducer,
        planner: CausalLinkAndWavefrontPlanner,
        *,
        entropy_eps: float = 0.05,
        decision_eps: float = 0.05,
        min_probe_score: float = 0.05,
        mode: str = "ec2",  # "ec2" | "epsilon_greedy" | "fixed_k_explore" | "random"
        epsilon: float = 0.2,
        fixed_k: int = 8,
        seed: int = 0,
    ) -> None:
        self.inducer = inducer
        self.planner = planner
        self.entropy_eps = entropy_eps
        self.decision_eps = decision_eps
        self.min_probe_score = min_probe_score
        self.mode = mode
        self.epsilon = epsilon
        self.fixed_k = fixed_k
        self._rng = random.Random(int(seed))

        # Track seen action IDs and per-episode probe steps
        self._seen_act_ids: dict[int, int] = {}
        self._episode_steps: int = 0
        self.stats: dict[str, int] = {
            "probes_selected": 0,
            "unrealizability_gates_triggered": 0,
            "decision_relevance_skips": 0,
            "bootstrap_explorations": 0,
        }

    def episode_reset(self) -> None:
        self._episode_steps = 0

    def record_action_tried(self, act_id: int) -> None:
        self._seen_act_ids[act_id] = self._seen_act_ids.get(act_id, 0) + 1
        self._episode_steps += 1

    def select_probe_or_explore(
        self,
        state: RelState,
        *,
        planned_action: ActionCall | None = None,
        remaining_steps: int = 20,
        remaining_trials_in_episode: int = 1,
    ) -> ActionCall | None:
        """Return an informative probe action if warranted, else `None` (defer to planner)."""
        if not state.available_actions:
            return None

        if self.mode == "random":
            return self._rng.choice(state.available_actions)

        if self.mode == "epsilon_greedy":
            if planned_action is None or self._rng.random() < self.epsilon:
                self.stats["probes_selected"] += 1
                return self._rng.choice(state.available_actions)
            return None

        if self.mode == "fixed_k_explore":
            if self._episode_steps < self.fixed_k:
                # Cycle untried or random legal actions for fixed budget K
                untried = [a for a in state.available_actions if self._seen_act_ids.get(a.act_id, 0) == 0]
                self.stats["probes_selected"] += 1
                return untried[0] if untried else self._rng.choice(state.available_actions)
            if planned_action is None:
                return self._rng.choice(state.available_actions)
            return None

        # --- Default Phase H Mode: `EC^2` with Unrealizability Gate ---
        aug = augment_coord_relations(state)
        self.inducer.ensure_episodic_bindings_for_state(aug)

        # 1. Check (EPISODIC, UNCERTAIN) latent-parameter bindings (e.g. unknown potion colors!)
        episodic_probe = self._score_episodic_probes(
            aug,
            remaining_steps=remaining_steps,
            remaining_trials=remaining_trials_in_episode,
        )
        if episodic_probe is not None:
            self.stats["probes_selected"] += 1
            return episodic_probe

        # 2. Check (PERSISTENT, UNCERTAIN) rule beams with Unrealizability Gate first!
        persistent_probe = self._score_persistent_beam_probes(
            aug,
            planned_action=planned_action,
            remaining_steps=remaining_steps,
        )
        if persistent_probe is not None:
            self.stats["probes_selected"] += 1
            return persistent_probe

        # 3. Bootstrap discovery: if planner has NO plan yet, systematically try untried/under-sampled act_ids
        if planned_action is None:
            return self._select_bootstrap_action(aug)

        return None

    def _score_episodic_probes(
        self,
        state: RelState,
        *,
        remaining_steps: int,
        remaining_trials: int,
    ) -> ActionCall | None:
        """Score legal probes over `(EPISODIC, UNCERTAIN)` latent-parameter bindings."""
        if remaining_steps <= 1 and remaining_trials <= 1:
            self.stats["decision_relevance_skips"] += 1
            return None

        uncertain_ebs = self.inducer.uncertain_episodic_bindings()
        if not uncertain_ebs:
            return None

        # Horizon value of learning a parameter binding (scales with remaining trials + available copies)
        horizon_scale = float(max(1, remaining_trials)) * min(4.0, float(remaining_steps) / 3.0)

        best_action: ActionCall | None = None
        best_score = self.min_probe_score

        # Count available copies of each (act_id, param_val) in current state
        val_counts: dict[tuple[int, int], int] = {}
        for act in state.available_actions:
            sch = self.inducer.episodic_schemas.get(act.act_id)
            if sch is None or sch.param_var >= len(act.args):
                continue
            pe = act.args[sch.param_var]
            pval = state.disc_attrs.get(pe, {}).get(sch.param_attr)
            if pval is not None:
                val_counts[(act.act_id, pval)] = val_counts.get((act.act_id, pval), 0) + 1

        # Reward lookup for computing probe risk (don't ruin a high-value stone!)
        active_reward_ids = {
            aid for aid, rm in self.inducer.reward_models.items() if rm.max_abs_reward > 1e-9
        }
        reward_act_by_ent: dict[int, ActionCall] = {
            a.args[0]: a
            for a in state.available_actions
            if a.act_id in active_reward_ids and a.args
        }

        for act in state.available_actions:
            sch = self.inducer.episodic_schemas.get(act.act_id)
            if sch is None or sch.param_var >= len(act.args) or not act.args:
                continue
            pe = act.args[sch.param_var]
            pval = state.disc_attrs.get(pe, {}).get(sch.param_attr)
            if pval is None:
                continue
            eb = self.inducer.episodic_bindings.get((act.act_id, pval))
            if eb is None or eb.status != EpistemicStatus.UNCERTAIN:
                continue

            weights = [eb.candidate_weights.get(i, 0.0) for i in range(len(sch.outcome_domain))]
            h_prior = _entropy(weights)
            if h_prior <= self.entropy_eps:
                continue

            # If only 1 copy remains AND this is the last trial, probing has no future reuse unless it helps this stone
            copies = val_counts.get((act.act_id, pval), 1)
            if remaining_trials <= 1 and copies <= 1 and remaining_steps <= 2:
                continue

            # Partition outcomes by predicted resulting state of target entity (arg 0)
            target_e = act.args[0]
            buckets: dict[tuple[Any, ...], list[float]] = {}
            exp_val_after = 0.0
            cur_val = 0.0
            dep_act = reward_act_by_ent.get(target_e)
            if dep_act is not None:
                cur_val = self.inducer.predict_reward(state, dep_act)

            for oi, w in enumerate(weights):
                if w <= 1e-9:
                    continue
                nxt, _r, _p, _u = self.inducer.predict(
                    state,
                    act,
                    override_episodic_outcome=(act.act_id, pval, oi),
                    refresh_coords=False,
                )
                sig = tuple(
                    sorted(
                        (fk, tuple(round(x, 3) for x in v))
                        for fk, v in nxt.cont_attrs.get(target_e, {}).items()
                    )
                )
                buckets.setdefault(sig, []).append(w)
                if dep_act is not None:
                    exp_val_after += w * self.inducer.predict_reward(nxt, dep_act)

            h_post = 0.0
            for b_weights in buckets.values():
                p_o = sum(b_weights)
                if p_o > 1e-12:
                    h_post += p_o * _entropy([w / p_o for w in b_weights])

            ig = max(0.0, h_prior - h_post)
            # Risk: expected drop in target entity's current positive value
            risk = max(0.0, cur_val - exp_val_after) if cur_val > 0.0 else 0.0
            # Small bonus for probing on low-value / negative-value entities (free upside!)
            upside = max(0.0, exp_val_after - max(0.0, cur_val)) * 0.25
            reuse_mult = 1.0 + 0.35 * min(3, copies - 1)
            score = horizon_scale * reuse_mult * ig + upside - risk

            if score > best_score:
                best_score = score
                best_action = act

        return best_action

    def _score_persistent_beam_probes(
        self,
        state: RelState,
        *,
        planned_action: ActionCall | None,
        remaining_steps: int,
    ) -> ActionCall | None:
        """Score legal probes over `(PERSISTENT, UNCERTAIN)` beams, gated by `w_0 <= tau_null`."""
        if remaining_steps <= 1:
            return None

        best_action: ActionCall | None = None
        best_score = self.min_probe_score

        for cell in self.inducer.uncertain_cells():
            # Unrealizability Gate First (§4.3(1)): NEVER EC^2 probe if w_0 > tau_null!
            if cell.null_weight > self.inducer.tau_null:
                self.stats["unrealizability_gates_triggered"] += 1
                continue
            if len(cell.beam) < 2:
                continue

            # Renormalize w_{1..M}
            raw_ws = [h.weight for h in cell.beam[:8]]
            z = sum(raw_ws)
            if z <= 1e-12:
                continue
            ws = [w / z for w in raw_ws]
            h_prior = _entropy(ws)
            if h_prior <= self.entropy_eps:
                continue

            # Decision-Relevance Gate: if top hypothesis already carries >= 1 - eps mass, skip
            if max(ws) >= 1.0 - self.decision_eps:
                self.stats["decision_relevance_skips"] += 1
                continue

            # Score legal actions matching cell.act_id by IG across beam hypotheses
            for act in state.available_actions:
                if act.act_id != cell.act_id:
                    continue
                b_true: list[float] = []
                b_false: list[float] = []
                for hyp, w in zip(cell.beam[:8], ws):
                    nxt, _r, p_succ, _u = self.inducer.predict(
                        state,
                        act,
                        override_cell_hyp=(cell.act_id, cell.mode_id, hyp),
                        refresh_coords=False,
                    )
                    if p_succ > 0.0 and nxt != state:
                        b_true.append(w)
                    else:
                        b_false.append(w)
                if not b_true or not b_false:
                    continue
                p_t, p_f = sum(b_true), sum(b_false)
                h_post = p_t * _entropy([w / p_t for w in b_true]) + p_f * _entropy([w / p_f for w in b_false])
                ig = max(0.0, h_prior - h_post)
                # Risk from negative empirical reward
                risk = max(0.0, -cell.mean_reward)
                score = float(min(remaining_steps, 8)) * ig - risk
                if score > best_score:
                    best_score = score
                    best_action = act

        return best_action

    def _select_bootstrap_action(self, state: RelState) -> ActionCall:
        """Deterministic, ID-scrambling-invariant bootstrap exploration when no plan exists yet.

        Prefers actions in canonical appearance order of `state.available_actions`:
          1. Never-tried `act_id` first;
          2. In `maximize_reward` tasks, avoid actions predicted to yield strictly negative reward
             whenever non-negative alternatives exist;
          3. Least-tried `act_id` with deterministic pseudo-random tie-break.
        """
        self.stats["bootstrap_explorations"] += 1
        candidates = list(state.available_actions)
        if any(g.kind == "maximize_reward" for g in state.goal):
            active_rew_ids = {
                aid for aid, rm in self.inducer.reward_models.items() if rm.max_abs_reward > 1e-9
            }
            safe = [
                a
                for a in candidates
                if (a.act_id not in active_rew_ids) or (self.inducer.predict_reward(state, a) >= -1e-6)
            ]
            if safe:
                candidates = safe

        counts = [self._seen_act_ids.get(a.act_id, 0) for a in candidates]
        min_cnt = min(counts)
        if min_cnt == 0:
            for a, c in zip(candidates, counts):
                if c == 0:
                    return a
        least_indices = [i for i, c in enumerate(counts) if c <= min_cnt + 2]
        pick_idx = least_indices[self._rng.randrange(len(least_indices))]
        return candidates[pick_idx]
