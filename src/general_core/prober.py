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

        # Track seen action IDs, per-episode probe steps, and episodic (state, act) visit/probe sets
        self._seen_act_ids: dict[int, int] = {}
        self._episode_steps: int = 0
        self._probed_state_actions: set[tuple[Any, int]] = set()
        self._state_action_visits: dict[tuple[Any, int], int] = {}
        self._state_visits: dict[Any, int] = {}
        self.stats: dict[str, int] = {
            "probes_selected": 0,
            "unrealizability_gates_triggered": 0,
            "decision_relevance_skips": 0,
            "bootstrap_explorations": 0,
        }

    def episode_reset(self) -> None:
        self._episode_steps = 0
        self._probed_state_actions.clear()
        self._state_action_visits.clear()
        self._state_visits.clear()

    def _canonical_focal_sig(self, state: RelState) -> Any:
        """ID-scrambling-invariant hashable signature of focal/active entity state.

        Uses `frozenset` equality (never sorting by opaque raw IDs) so visit/probe counts
        produce exact `0.000` delta under `RelStateScrambler` bijections & signed coord permutations.
        """
        from .types import is_derived_rel

        if state.focal_entities:
            fe = state.focal_entities[0]
            f_disc = frozenset(state.disc_attrs.get(fe, {}).items())
            f_cont = frozenset(
                (fk, tuple(round(float(x), 2) for x in v))
                for fk, v in state.cont_attrs.get(fe, {}).items()
            )
            f_edges = frozenset(
                (s, r, d) for s, r, d in state.edges if not is_derived_rel(r) and (s == fe or d == fe)
            )
            return (f_disc, f_cont, f_edges)
        # Non-focal world (e.g. SymbolicAlchemy): summarize entity count & active discrete/cont sets
        return (len(state.entities), len(state.available_actions))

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
        best_idx = -1
        best_score = self.min_probe_score
        st_sig = self._canonical_focal_sig(state)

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
            for a_idx, act in enumerate(state.available_actions):
                if act.act_id != cell.act_id:
                    continue
                # Never repeat an already-probed deterministic (state, action) within the same episode!
                if (st_sig, a_idx) in self._probed_state_actions:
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
                    best_idx = a_idx

        if best_action is not None:
            self._probed_state_actions.add((st_sig, best_idx))
        return best_action

    def _select_bootstrap_action(self, state: RelState) -> ActionCall:
        """Model-guided frontier curiosity (R-MAX) when no plan exists yet.

        Strictly domain-general and ID-scrambling-invariant (uses `frozenset` state sigs
        and canonical `available_actions` tuple indices):
          1. In `maximize_reward` tasks, avoid actions predicted to yield strictly negative reward
             whenever non-negative alternatives exist;
          2. Globally never-tried `act_id` first;
          3. Actions with zero observed positive effects (`act_id not in inducer.cells`) tried
             once per newly visited focal state (discovering rare operators like unlock/toggle/infuse);
          4. Among actions with learned rules, prefer state-changing transitions leading to
             least-visited predicted next states (frontier exploration), skipping known guaranteed
             no-ops (`p_succ == 0.0`) whenever a productive transition exists!
        """
        self.stats["bootstrap_explorations"] += 1
        indexed_cands: list[tuple[int, ActionCall]] = list(enumerate(state.available_actions))
        is_max_rew = any(g.kind == "maximize_reward" for g in state.goal)
        if is_max_rew:
            active_rew_ids = {
                aid for aid, rm in self.inducer.reward_models.items() if rm.max_abs_reward > 1e-9
            }
            safe = [
                (i, a)
                for i, a in indexed_cands
                if (a.act_id not in active_rew_ids) or (self.inducer.predict_reward(state, a) >= -1e-6)
            ]
            if safe:
                indexed_cands = safe

        st_sig = self._canonical_focal_sig(state)
        self._state_visits[st_sig] = self._state_visits.get(st_sig, 0) + 1

        # 1. Globally never-tried act_id first (canonical tuple order)
        for i, a in indexed_cands:
            if self._seen_act_ids.get(a.act_id, 0) == 0:
                self._state_action_visits[(st_sig, i)] = self._state_action_visits.get((st_sig, i), 0) + 1
                return a

        # 2. For focal worlds, try zero-positive-effect actions (unlearned operators like unlock/toggle)
        #    once at each newly reached state before moving on!
        if state.focal_entities and not is_max_rew:
            unlearned_here = [
                (i, a)
                for i, a in indexed_cands
                if a.act_id not in self.inducer.cells and self._state_action_visits.get((st_sig, i), 0) == 0
            ]
            if unlearned_here:
                chosen_idx, chosen_act = unlearned_here[0]
                self._state_action_visits[(st_sig, chosen_idx)] = 1
                return chosen_act

        # 3. Model-guided frontier scoring: prefer transitions into least-visited next states,
        #    deprioritizing known guaranteed no-ops (p_succ == 0.0 on committed act_ids)!
        if state.focal_entities and not is_max_rew and self.inducer.cells:
            scored: list[tuple[tuple[int, int, int, int], int, ActionCall]] = []
            for i, a in indexed_cands:
                sa_v = self._state_action_visits.get((st_sig, i), 0)
                has_committed = any(
                    c.status == EpistemicStatus.COMMITTED
                    for c in self.inducer.cells.get(a.act_id, {}).values()
                )
                nxt, _r, p_succ, untr = self.inducer.predict(state, a, refresh_coords=False)
                if untr:
                    rank = (3, 100, sa_v, 0)
                elif p_succ > 0.0:
                    nxt_sig = self._canonical_focal_sig(nxt)
                    if nxt_sig != st_sig:
                        nxt_v = self._state_visits.get(nxt_sig, 0)
                        rank = (0 if nxt_v == 0 else 1, nxt_v, sa_v, 0)
                    else:
                        rank = (0 if sa_v == 0 else 1, sa_v, sa_v, 1)
                elif not has_committed:
                    rank = (0 if sa_v == 0 else 1, sa_v, sa_v, 1)
                else:
                    rank = (2, 50 + sa_v, sa_v, 2)
                scored.append((rank, i, a))

            best_key = min(s[0] for s in scored)
            ties = [(i, a) for k, i, a in scored if k == best_key]
            chosen_idx, chosen_act = ties[self._rng.randrange(len(ties))]
            self._state_action_visits[(st_sig, chosen_idx)] = self._state_action_visits.get((st_sig, chosen_idx), 0) + 1
            return chosen_act

        # 4. General count-based episodic curiosity fallback (non-focal worlds)
        visits = [self._state_action_visits.get((st_sig, i), 0) for i, _a in indexed_cands]
        min_v = min(visits)
        least = [k for k, v in enumerate(visits) if v == min_v]
        pick = least[self._rng.randrange(len(least))]
        chosen_idx, chosen_act = indexed_cands[pick]
        self._state_action_visits[(st_sig, chosen_idx)] = min_v + 1
        return chosen_act
