"""CrossSituationalGoalGrounder: Delayed-reward prompt_tokens -> compositional GoalLiterals.

Implements Section 4.1.5 of `docs/phase-h-general-core-reset.md`:
  1. Delayed-reward terminal event attribution `E_T` when `r_T > 0 and done == True`:
     - Candidate goal predicates `G(focal, e*)` from `diff(S_{T-1}, S_T)` plus newly
       created 1-hop post-state relations `edge(focal, r, e*)`;
     - Target unary contrast set `U(e*)` weighted inversely by distractor prevalence
       in `S_{T-1}` (mutual exclusivity contrast; Fazly et al. 2010);
     - Anchor relational context `R(e*, e_anc)` from `S_{T-1}` and `S_0` (before pickup
       removes spatial coordinates!).
  2. Typed `PERSISTENT` cross-situational lexicon with smoothed log-odds `L(tok, sigma)`
     for `{GoalPred, UnaryProp, RelMod}`.
  3. Ordered span compilation (`compile_prompt(prompt_tokens, S_0)`) with `RelMod` pivot
     span splitting (`Unary_{<p}(?q0)` + `edge(?q0, rel_r, ?q1)` + `Unary_{>p}(?q1)`).
  4. Cold-start `(EPISODIC, UNCERTAIN)` candidate goal beam for systematic within-episode
     exploration before `L(tok, sigma)` converges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from .types import (
    GoalLiteral,
    RelState,
    augment_coord_relations,
    derived_rel_adj_any,
    is_derived_rel,
)

# Virtual negative relation IDs for half-plane coordinate comparisons (used strictly
# inside spatial relational grounding when two objects are not strictly 1-step adjacent).
HALFPLANE_REL_BASE = -50_000


def halfplane_rel_gt(fiber_slot: int, axis: int) -> int:
    return HALFPLANE_REL_BASE - fiber_slot * 100 - axis * 2


def halfplane_rel_lt(fiber_slot: int, axis: int) -> int:
    return HALFPLANE_REL_BASE - fiber_slot * 100 - axis * 2 - 1


def is_halfplane_rel(rel_id: int) -> bool:
    return rel_id <= HALFPLANE_REL_BASE


def check_relational_modifier(
    state: RelState, e_target: int, rel_id: int, e_anchor: int
) -> bool:
    """Check whether `(e_target, rel_id, e_anchor)` holds in `state` (supporting edges & half-planes)."""
    if not is_halfplane_rel(rel_id):
        return (e_target, rel_id, e_anchor) in state.edges
    # Decode half-plane relation
    offset = HALFPLANE_REL_BASE - rel_id
    fiber_slot = offset // 100
    rem = offset % 100
    axis = rem // 2
    is_lt = (rem % 2) == 1
    if fiber_slot >= len(state.coord_fibers):
        return False
    fk = state.coord_fibers[fiber_slot]
    v_t = state.cont_attrs.get(e_target, {}).get(fk)
    v_a = state.cont_attrs.get(e_anchor, {}).get(fk)
    if v_t is None or v_a is None or axis >= len(v_t) or axis >= len(v_a):
        return False
    return (v_t[axis] < v_a[axis] - 1e-4) if is_lt else (v_t[axis] > v_a[axis] + 1e-4)


def _pair_relations(state: RelState, e_target: int, e_anchor: int) -> list[int]:
    """Return all domain-general relations (graph edges + half-planes) from `e_target` to `e_anchor`."""
    rels: list[int] = [r for s, r, d in state.edges if s == e_target and d == e_anchor]
    for f_slot, fk in enumerate(state.coord_fibers):
        v_t = state.cont_attrs.get(e_target, {}).get(fk)
        v_a = state.cont_attrs.get(e_anchor, {}).get(fk)
        if v_t is None or v_a is None or len(v_t) != len(v_a):
            continue
        for axis in range(len(v_t)):
            if v_t[axis] > v_a[axis] + 1e-4:
                rels.append(halfplane_rel_gt(f_slot, axis))
            elif v_t[axis] < v_a[axis] - 1e-4:
                rels.append(halfplane_rel_lt(f_slot, axis))
    return rels


# Canonical semantic schema key tuples:
#   GoalPred:  ("edge_present", rel_id) | ("disc_eq", attr_id, val)
#   UnaryProp: ("unary", attr_id, val)
#   RelMod:    ("relmod", rel_id)  or ("relmod_ego", rel_id, focal_dir_attr, focal_dir_val)
SchemaKey = tuple[Any, ...]


@dataclass
class CandidateGoalPlan:
    """One concrete or existential candidate goal compiled from `prompt_tokens`."""

    goal_literals: tuple[GoalLiteral, ...]
    target_entity: int | None
    score: float
    confident: bool


class CrossSituationalGoalGrounder:
    """Incremental cross-situational word-to-goal-schema grounder (§4.1.5)."""

    def __init__(
        self,
        *,
        alpha_smooth: float = 0.5,
        min_episodes_confident: int = 2,
        unary_logodds_threshold: float = 0.45,
        goal_logodds_threshold: float = 0.25,
        relmod_logodds_threshold: float = 0.35,
    ) -> None:
        self.alpha_smooth = alpha_smooth
        self.min_episodes_confident = min_episodes_confident
        self.unary_logodds_threshold = unary_logodds_threshold
        self.goal_logodds_threshold = goal_logodds_threshold
        self.relmod_logodds_threshold = relmod_logodds_threshold

        # PERSISTENT cross-situational co-occurrence sufficient statistics
        self.n_positive_episodes: int = 0
        self.tok_count: dict[int, float] = {}
        # Role-separated schema counts & co-occurrences:
        # role in {"GoalPred", "UnaryProp", "RelMod"}
        self.schema_count: dict[str, dict[SchemaKey, float]] = {
            "GoalPred": {},
            "UnaryProp": {},
            "RelMod": {},
        }
        self.cooc: dict[str, dict[tuple[int, SchemaKey], float]] = {
            "GoalPred": {},
            "UnaryProp": {},
            "RelMod": {},
        }

        # EPISODIC working memory (cleared on episode_reset, 0 disk bytes)
        self._ep_initial_state: RelState | None = None
        self._ep_tried_targets: set[tuple[SchemaKey, int]] = set()
        self._ep_cached_beam: list[CandidateGoalPlan] = []
        self._ep_prompt: tuple[int, ...] = ()

    def episode_reset(self) -> None:
        self._ep_initial_state = None
        self._ep_tried_targets.clear()
        self._ep_cached_beam.clear()
        self._ep_prompt = ()

    def register_initial_state(self, state: RelState) -> None:
        if self._ep_initial_state is None:
            self._ep_initial_state = augment_coord_relations(state)
            self._ep_prompt = state.prompt_tokens

    def mark_candidate_failed(self, goal_schema: SchemaKey, target_ent: int) -> None:
        """Eliminate a tested candidate from the `(EPISODIC, UNCERTAIN)` goal beam."""
        self._ep_tried_targets.add((goal_schema, target_ent))

    def log_odds(self, role: str, tok: int, schema: SchemaKey) -> float:
        """Empirical-Bayes smoothed log-odds score L(tok, schema) for `role`.

        Uses marginal schema prevalence `p_s` as smoothing prior so ubiquitous filler tokens
        (`c_t == n`, e.g. articles/stopwords) naturally receive `0.0` log-odds with zero
        hardcoded stopword lists.
        """
        n = max(1.0, float(self.n_positive_episodes))
        c_t = self.tok_count.get(tok, 0.0)
        c_s = self.schema_count[role].get(schema, 0.0)
        c_ts = self.cooc[role].get((tok, schema), 0.0)
        if c_ts <= 0.0:
            return -1.0
        a = self.alpha_smooth
        p_s = (c_s + 0.5 * a) / (n + a)
        p_given_t = (c_ts + a * p_s) / (c_t + a)
        p_given_not_t = (max(0.0, c_s - c_ts) + a * p_s) / (max(0.0, n - c_t) + a)
        conf = min(1.0, c_ts / 2.0)
        return conf * math.log(max(1e-6, p_given_t) / max(1e-6, p_given_not_t))

    def top_schemas_for_token(
        self, role: str, tok: int, *, k: int = 3
    ) -> list[tuple[SchemaKey, float]]:
        scored: list[tuple[SchemaKey, float]] = []
        for (t, sk), cnt in self.cooc[role].items():
            if t != tok or cnt <= 0.0:
                continue
            scored.append((sk, self.log_odds(role, tok, sk)))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def best_schema_for_token(self, role: str, tok: int) -> tuple[SchemaKey | None, float]:
        top = self.top_schemas_for_token(role, tok, k=1)
        return top[0] if top else (None, -1e9)

    # -----------------------------------------------------------------------
    # Terminal Event Attribution E_T (Section 4.1.5(1))
    # -----------------------------------------------------------------------

    def observe_terminal(
        self,
        prev_state: RelState,
        next_state: RelState,
        reward: float,
        done: bool,
    ) -> None:
        """Update typed cross-situational lexicon on terminal positive reward `(r_T > 0, done)`."""
        if not done or reward <= 0.0:
            return
        tokens = prev_state.prompt_tokens or next_state.prompt_tokens or self._ep_prompt
        if not tokens:
            return

        p_aug = augment_coord_relations(prev_state)
        n_aug = augment_coord_relations(next_state)
        s0 = self._ep_initial_state or p_aug
        focal_set = set(p_aug.focal_entities) | set(n_aug.focal_entities)
        focal0 = n_aug.focal_entities[0] if n_aug.focal_entities else (p_aug.focal_entities[0] if p_aug.focal_entities else -1)

        # 1. Extract candidate terminal achievements (goal_pred, target_entity)
        achievements: list[tuple[SchemaKey, int]] = []

        # 1a. Newly added non-derived edges from focal to target (e.g. holds(focal, e*))
        p_base = {e for e in p_aug.edges if not is_derived_rel(e[1])}
        n_base = {e for e in n_aug.edges if not is_derived_rel(e[1])}
        for s, r, d in sorted(n_base - p_base):
            if s in focal_set and d not in focal_set:
                achievements.append((("edge_present", r), d))

        # 1b. Discrete attribute changes on non-focal entities (e.g. door.state := open)
        for eid in n_aug.entities:
            if eid in focal_set:
                continue
            pd = p_aug.disc_attrs.get(eid, {})
            nd = n_aug.disc_attrs.get(eid, {})
            for ak, nv in nd.items():
                if pd.get(ak) != nv:
                    achievements.append((("disc_eq", ak, nv), eid))

        # 1c. Newly created 1-hop spatial adjacency between focal and non-focal entities (e.g. GoTo)
        if not achievements and focal0 >= 0 and n_aug.coord_fibers:
            adj_rel = derived_rel_adj_any(0)
            p_adj = {d for s, r, d in p_aug.edges if s == focal0 and r == adj_rel and d not in focal_set}
            n_adj = {d for s, r, d in n_aug.edges if s == focal0 and r == adj_rel and d not in focal_set}
            # Include newly adjacent entities (and if none newly adjacent, current adjacent entities)
            targets = sorted(n_adj - p_adj) or sorted(n_adj)
            for d in targets:
                achievements.append((("edge_present", adj_rel), d))

        if not achievements:
            return

        # 2. Update token counts
        unique_toks = list(dict.fromkeys(tokens))
        self.n_positive_episodes += 1
        for tok in unique_toks:
            self.tok_count[tok] = self.tok_count.get(tok, 0.0) + 1.0

        # 3. Compute distractor prevalence in S_0 / S_{T-1} for mutual-exclusivity contrast
        ref_state = s0
        attr_val_freq: dict[tuple[int, int], int] = {}
        non_focal_ents = [e for e in ref_state.entities if e not in focal_set]
        for eid in non_focal_ents:
            for ak, av in ref_state.disc_attrs.get(eid, {}).items():
                attr_val_freq[(ak, av)] = attr_val_freq.get((ak, av), 0) + 1

        # Deduplicate candidate goal predicates & distribute credit across ambiguous achievements
        w_ach = 1.0 / len(achievements)
        seen_goal_preds: set[SchemaKey] = set()
        unary_weights: dict[SchemaKey, float] = {}
        relmod_weights: dict[SchemaKey, float] = {}

        for gp_key, target_e in achievements:
            if gp_key not in seen_goal_preds:
                seen_goal_preds.add(gp_key)
                self.schema_count["GoalPred"][gp_key] = self.schema_count["GoalPred"].get(gp_key, 0.0) + 1.0
                for tok in unique_toks:
                    self.cooc["GoalPred"][(tok, gp_key)] = self.cooc["GoalPred"].get((tok, gp_key), 0.0) + 1.0

            # Target unary contrast set U(e*) read from S_{T-1} (or S_0 if removed)
            t_disc = p_aug.disc_attrs.get(target_e) or s0.disc_attrs.get(target_e) or n_aug.disc_attrs.get(target_e, {})
            for ak, av in t_disc.items():
                freq = max(1, attr_val_freq.get((ak, av), 1))
                # Inverse prevalence mutual-exclusivity weight
                inv_prev = min(1.0, 2.0 / float(freq))
                u_key: SchemaKey = ("unary", ak, av)
                unary_weights[u_key] = max(unary_weights.get(u_key, 0.0), w_ach * inv_prev)

            # Check if target's unary properties alone leave >= 2 ambiguous distractors in S_0!
            # Only then extract RelMod relational disambiguators R(e*, e_anc) (§4.1.5(2))!
            same_unary_ents = [
                e
                for e in non_focal_ents
                if s0.disc_attrs.get(e, {}) == s0.disc_attrs.get(target_e, {})
            ]
            if len(same_unary_ents) >= 2:
                # 3a. Anchor objects in S_0 (e.g., "box left of blue key")
                for anc in s0.entities:
                    if anc == target_e:
                        continue
                    rels = _pair_relations(s0, target_e, anc)
                    for r in rels:
                        # Check if `(r, anc)` uniquely disambiguates target_e from distractors
                        if anc in focal_set:
                            # Ego-relative relation in S_0 (possibly conditioned on focal's discrete attrs like dir)
                            f_disc = s0.disc_attrs.get(anc, {})
                            others_with_r = [
                                o for o in same_unary_ents if o != target_e and check_relational_modifier(s0, o, r, anc)
                            ]
                            if not others_with_r:
                                rm_k: SchemaKey = ("relmod_ego", r, -1, -1)
                                relmod_weights[rm_k] = max(relmod_weights.get(rm_k, 0.0), w_ach)
                                for fak, fav in f_disc.items():
                                    rm_k2: SchemaKey = ("relmod_ego", r, fak, fav)
                                    relmod_weights[rm_k2] = max(relmod_weights.get(rm_k2, 0.0), w_ach * 0.9)
                        else:
                            # Object-anchored relation
                            anc_disc = s0.disc_attrs.get(anc, {})
                            others_with_r = [
                                o
                                for o in same_unary_ents
                                if o != target_e
                                and any(
                                    o_anc != o
                                    and s0.disc_attrs.get(o_anc, {}) == anc_disc
                                    and check_relational_modifier(s0, o, r, o_anc)
                                    for o_anc in non_focal_ents
                                )
                            ]
                            if not others_with_r:
                                rm_k3: SchemaKey = ("relmod", r)
                                relmod_weights[rm_k3] = max(relmod_weights.get(rm_k3, 0.0), w_ach)
                                # Anchor's unary properties also appear in the prompt (after the RelMod pivot!)
                                for ak, av in anc_disc.items():
                                    freq = max(1, attr_val_freq.get((ak, av), 1))
                                    inv_prev = min(1.0, 2.0 / float(freq))
                                    u_key2: SchemaKey = ("unary", ak, av)
                                    unary_weights[u_key2] = max(unary_weights.get(u_key2, 0.0), 0.7 * w_ach * inv_prev)

        # Commit weighted UnaryProp and RelMod co-occurrences
        for u_key, w in unary_weights.items():
            self.schema_count["UnaryProp"][u_key] = self.schema_count["UnaryProp"].get(u_key, 0.0) + w
            for tok in unique_toks:
                self.cooc["UnaryProp"][(tok, u_key)] = self.cooc["UnaryProp"].get((tok, u_key), 0.0) + w

        for rm_key, w in relmod_weights.items():
            self.schema_count["RelMod"][rm_key] = self.schema_count["RelMod"].get(rm_key, 0.0) + w
            for tok in unique_toks:
                self.cooc["RelMod"][(tok, rm_key)] = self.cooc["RelMod"].get((tok, rm_key), 0.0) + w

    # -----------------------------------------------------------------------
    # Ordered Span Compilation (Section 4.1.5(3))
    # -----------------------------------------------------------------------

    def compile_prompt(
        self,
        prompt_tokens: Sequence[int],
        state: RelState,
    ) -> list[CandidateGoalPlan]:
        """Compile raw ordered `prompt_tokens` into ranked `CandidateGoalPlan`s on `state`.

        Uses `RelMod` pivot span splitting when a relational modifier token is confident:
          - `UnaryProp` tokens before pivot `p` attach to target `?q0`;
          - `UnaryProp` tokens after pivot `p` attach to anchor `?q1`.
        Falls back to systematic `(EPISODIC, UNCERTAIN)` candidate beam during cold-start.
        """
        aug = augment_coord_relations(state)
        s0 = self._ep_initial_state or aug
        focal_set = set(aug.focal_entities)
        focal0 = aug.focal_entities[0] if aug.focal_entities else -1

        # 1. Decode GoalPred, RelMod pivot, and UnaryProp per token position
        best_gp: SchemaKey | None = None
        best_gp_sc = -1e9
        best_gp_pos = -1

        best_rm: SchemaKey | None = None
        best_rm_sc = -1e9
        best_rm_pos = -1

        unary_at_pos: list[tuple[int, SchemaKey, float]] = []

        for pos, tok in enumerate(prompt_tokens):
            gp_s, gp_sc = self.best_schema_for_token("GoalPred", tok)
            if gp_s is not None and gp_sc > best_gp_sc:
                best_gp_sc = gp_sc
                best_gp = gp_s
                best_gp_pos = pos

            rm_s, rm_sc = self.best_schema_for_token("RelMod", tok)
            if rm_s is not None and rm_sc > best_rm_sc:
                best_rm_sc = rm_sc
                best_rm = rm_s
                best_rm_pos = pos

            u_s, u_sc = self.best_schema_for_token("UnaryProp", tok)
            if u_s is not None and u_sc >= self.unary_logodds_threshold:
                unary_at_pos.append((pos, u_s, u_sc))

        # Filter out tokens whose best role is clearly GoalPred or RelMod rather than UnaryProp
        confident_gp = (
            best_gp is not None
            and self.n_positive_episodes >= self.min_episodes_confident
            and best_gp_sc >= self.goal_logodds_threshold
        )
        confident_rm = (
            best_rm is not None
            and self.n_positive_episodes >= self.min_episodes_confident
            and best_rm_sc >= self.relmod_logodds_threshold
            and best_rm_sc > best_gp_sc - 0.1
        )

        # Split UnaryProp spans around RelMod pivot `p` using 1-to-1 competitive attribute
        # assignment (mutual exclusivity across attributes: Fazly et al. 2010), with
        # head-span positional priority so earlier target modifiers (`?q0`) aren't overwritten
        # by trailing anchor modifiers (`?q1`) before a RelMod pivot token is learned.
        q0_tok_cands: list[tuple[int, list[tuple[int, int, float]]]] = []
        q1_tok_cands: list[tuple[int, list[tuple[int, int, float]]]] = []

        for pos, tok in enumerate(prompt_tokens):
            top_u = self.top_schemas_for_token("UnaryProp", tok, k=4)
            if not top_u:
                continue
            best_u_sc = top_u[0][1]
            if best_u_sc < self.unary_logodds_threshold:
                continue
            if confident_gp and pos == best_gp_pos and best_gp_sc > best_u_sc:
                continue
            if confident_rm and pos == best_rm_pos and best_rm_sc >= best_u_sc:
                continue
            cands = [(int(sk[1]), int(sk[2]), sc) for sk, sc in top_u if sc >= self.unary_logodds_threshold * 0.6]
            if not cands:
                continue
            if confident_rm and pos > best_rm_pos:
                q1_tok_cands.append((pos, cands))
            else:
                q0_tok_cands.append((pos, cands))

        def _assign_distinct_attrs(
            tok_cands: list[tuple[int, list[tuple[int, int, float]]]],
            *,
            prefer_earlier: bool = True,
        ) -> dict[int, tuple[int, float]]:
            # Order tokens by: (a) earlier span position when ambiguous (keeps ?q0 head phrase
            # ahead of trailing ?q1 phrase before RelMod is grounded), and (b) attribute margin.
            def _margin(cs: list[tuple[int, int, float]]) -> float:
                if len(cs) < 2:
                    return cs[0][2] + 2.0
                return cs[0][2] - cs[1][2]

            assigned: dict[int, tuple[int, float]] = {}
            ordered = sorted(
                tok_cands,
                key=lambda pc: (
                    pc[0] if prefer_earlier else 0,
                    -_margin(pc[1]),
                    -pc[1][0][2],
                ),
            )
            for _pos, cs in ordered:
                # Pick highest-margin unassigned attribute for this token
                for ak, av, sc in cs:
                    if ak not in assigned:
                        assigned[ak] = (av, sc)
                        break
            return assigned

        q0_unaries = _assign_distinct_attrs(q0_tok_cands, prefer_earlier=not confident_rm)
        q1_unaries = _assign_distinct_attrs(q1_tok_cands, prefer_earlier=False)

        # Build candidate goal schemas to evaluate (confident first, then known schemas, then default adjacency)
        goal_schemas: list[tuple[SchemaKey, float]] = []
        if confident_gp and best_gp is not None:
            goal_schemas.append((best_gp, best_gp_sc))
        else:
            # Cold-start: try all observed GoalPred schemas ordered by frequency + default spatial adj_any
            for sk, cnt in sorted(self.schema_count["GoalPred"].items(), key=lambda kv: -kv[1]):
                goal_schemas.append((sk, 0.1 * cnt))
            if aug.coord_fibers:
                adj_sk: SchemaKey = ("edge_present", derived_rel_adj_any(0))
                if not any(s == adj_sk for s, _ in goal_schemas):
                    goal_schemas.append((adj_sk, 0.05))

        # Score candidate concrete target entities in current state (using S_0 for static anchors)
        # Filter out entities that share the exact same attribute profile as the overwhelming majority (background/walls)
        # ONLY via low priority — NEVER hardcoding wall IDs!
        non_focal = [e for e in aug.entities if e not in focal_set]
        if not non_focal:
            return []

        attr_profile_counts: dict[tuple[tuple[int, int], ...], int] = {}
        for e in non_focal:
            prof = tuple(sorted(aug.disc_attrs.get(e, {}).items()))
            attr_profile_counts[prof] = attr_profile_counts.get(prof, 0) + 1

        plans: list[CandidateGoalPlan] = []
        for gp_sk, gp_score in goal_schemas[:3]:
            for cand_e in non_focal:
                if (gp_sk, cand_e) in self._ep_tried_targets:
                    continue
                e_disc = aug.disc_attrs.get(cand_e, {})
                score = gp_score
                unary_matches = 0
                unary_misses = 0
                for ak, (av, usc) in q0_unaries.items():
                    if e_disc.get(ak) == av:
                        score += usc
                        unary_matches += 1
                    else:
                        score -= 1.5 * usc
                        unary_misses += 1

                # Evaluate RelMod constraint against anchor `?q1` (or focal ego) in S_0
                rel_matched = True
                if confident_rm and best_rm is not None:
                    if best_rm[0] == "relmod":
                        rel_r = int(best_rm[1])
                        rel_matched = False
                        for anc in s0.entities:
                            if anc == cand_e or anc in focal_set:
                                continue
                            a_disc = s0.disc_attrs.get(anc, {})
                            if all(a_disc.get(ak) == av for ak, (av, _) in q1_unaries.items()):
                                if check_relational_modifier(s0, cand_e, rel_r, anc):
                                    rel_matched = True
                                    score += best_rm_sc
                                    break
                        if not rel_matched:
                            score -= 1.5 * best_rm_sc
                    elif best_rm[0] == "relmod_ego" and focal0 >= 0:
                        rel_r, fak, fav = int(best_rm[1]), int(best_rm[2]), int(best_rm[3])
                        f_ok = (fak < 0) or (s0.disc_attrs.get(focal0, {}).get(fak) == fav)
                        if f_ok and check_relational_modifier(s0, cand_e, rel_r, focal0):
                            score += best_rm_sc
                        else:
                            rel_matched = False
                            score -= 1.5 * best_rm_sc

                # Mild rarity bonus (mutual exclusivity: rarer objects are much more likely goal targets than 30 identical walls)
                prof = tuple(sorted(e_disc.items()))
                rarity = 1.0 / float(attr_profile_counts.get(prof, 1))
                score += 0.35 * rarity

                # Build GoalLiteral tuple for this candidate target
                glits = self._schema_to_goal_literals(gp_sk, focal0, cand_e)
                if not glits:
                    continue
                is_conf = (
                    confident_gp
                    and unary_misses == 0
                    and (not q0_unaries or unary_matches == len(q0_unaries))
                    and rel_matched
                )
                plans.append(
                    CandidateGoalPlan(
                        goal_literals=glits,
                        target_entity=cand_e,
                        score=score,
                        confident=is_conf,
                    )
                )

        plans.sort(key=lambda p: -p.score)
        return plans

    def _schema_to_goal_literals(
        self, gp_sk: SchemaKey, focal_e: int, target_e: int
    ) -> tuple[GoalLiteral, ...]:
        if gp_sk[0] == "edge_present" and focal_e >= 0:
            return (
                GoalLiteral(
                    kind="edge_present",
                    src=focal_e,
                    key=int(gp_sk[1]),
                    target=target_e,
                    dst_is_entity=True,
                ),
            )
        if gp_sk[0] == "disc_eq":
            return (
                GoalLiteral(
                    kind="disc_eq",
                    src=target_e,
                    key=int(gp_sk[1]),
                    target=int(gp_sk[2]),
                    dst_is_entity=False,
                ),
            )
        return ()

    # -----------------------------------------------------------------------
    # Serialization (PERSISTENT lexicon only; excludes EPISODIC trial memory)
    # -----------------------------------------------------------------------

    def to_persistent_dict(self) -> dict[str, Any]:
        return {
            "n_positive_episodes": self.n_positive_episodes,
            "tok_count": [[int(t), round(c, 6)] for t, c in sorted(self.tok_count.items())],
            "schema_count": {
                role: [[list(sk), round(c, 6)] for sk, c in sorted(smap.items())]
                for role, smap in self.schema_count.items()
            },
            "cooc": {
                role: [[int(t), list(sk), round(c, 6)] for (t, sk), c in sorted(cmap.items())]
                for role, cmap in self.cooc.items()
            },
        }

    def load_persistent_dict(self, data: dict[str, Any]) -> None:
        self.episode_reset()
        self.n_positive_episodes = int(data.get("n_positive_episodes", 0))
        self.tok_count = {int(t): float(c) for t, c in data.get("tok_count", [])}
        self.schema_count = {"GoalPred": {}, "UnaryProp": {}, "RelMod": {}}
        self.cooc = {"GoalPred": {}, "UnaryProp": {}, "RelMod": {}}
        for role, items in data.get("schema_count", {}).items():
            for sk_list, c in items:
                sk = tuple(str(sk_list[0]) if i == 0 else int(x) for i, x in enumerate(sk_list))
                self.schema_count[role][sk] = float(c)
        for role, items in data.get("cooc", {}).items():
            for t, sk_list, c in items:
                sk = tuple(str(sk_list[0]) if i == 0 else int(x) for i, x in enumerate(sk_list))
                self.cooc[role][(int(t), sk)] = float(c)
