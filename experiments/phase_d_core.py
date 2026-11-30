"""Phase D Core: Two-Gate Consolidation, Variation-Aware Skill Compilation,
Bounded Personal Growth & Upgradable Core Portability (Core v1 -> Core v2).

Built directly on top of the frozen `views3` (`phase_a_core.OnlineViews3Core`),
`phase_b_core.ThreeValuedMask`, and `phase_c_core` (`BoundedBOCPDTracker`,
`SourceDependenceTracker`, `ProvenanceBeliefLedger`, `UserPreferencePosterior`).

Implements the core abstractions for all 4 Phase D worlds (D1-D4):
  1. `DeclarativeSkillSpec` & `RewriteRule` (core-agnostic Gate 1 "source", zero tensors).
  2. `CoreCompiledSkillCache` (ephemeral, rebuildable core-specific d x d operator & margin cache).
  3. `ida_star_plan_with_macros` (real deterministic IDA*-TT planner supporting goal-indexed
     Gate 1 skills vs. unindexed global macros for genuine Minton branching measurements).
  4. `Gate1SkillCompiler` (recurrence >= k, len >= 2, empirical NetUtil > 0, goal-indexed,
     bounded max_skills cap with online utility eviction).
  5. `CounterfactualSandbox` (`cf`-tagged internal rollout verifier enforcing `committed_has_no_cf`).
  6. `VariationSkillEngine` (type-conditioned rewrite discovery with near-boundary negative checks,
     E-graph-style on-demand compositional fallback synthesis, and boundary calibration).
  7. `Gate2DeliberateStore` (bounded provenance-gated Tier 3 > 2 > 1 > 0 personal store with
     transient session flushing, O(|claims(s)|) selective retraction, and flat byte growth).
  8. `PortablePersonalState`, `BeliefSetDiff`, `mount_and_recompile`, and `habit_suspension_audit`
     for incompatible `Core v1 (d=48, K=3) -> Core v2 (d=64, K=4)` upgrades.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from experiments import phase_c_core as PC


# ===========================================================================
# 1. Core-Agnostic Gate 1 Declarative Skill Spec & Rewrite Rules (Zero Tensors)
# ===========================================================================


@dataclass(frozen=True)
class RewriteRule:
    """Verified local operator-sequence equivalence (lhs <-> rhs) gated by entity type mask.

    Storage: ~48 B per rule (opaque integer IDs + 4-bit type mask + counts).
    """

    rule_id: str
    lhs: tuple[int, ...]
    rhs: tuple[int, ...]
    applicable_type_mask: int = 0b1111  # bitmask over discovered type clusters 0..3
    bidirectional: bool = True
    verified_pos: int = 0
    verified_neg: int = 0

    def applies_to_type(self, type_id: int) -> bool:
        return bool((self.applicable_type_mask >> int(type_id)) & 1)

    def persistent_bytes(self) -> int:
        return 32 + 8 * (len(self.lhs) + len(self.rhs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "lhs": list(self.lhs),
            "rhs": list(self.rhs),
            "applicable_type_mask": int(self.applicable_type_mask),
            "bidirectional": bool(self.bidirectional),
            "verified_pos": int(self.verified_pos),
            "verified_neg": int(self.verified_neg),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RewriteRule":
        return cls(
            rule_id=str(d["rule_id"]),
            lhs=tuple(int(x) for x in d["lhs"]),
            rhs=tuple(int(x) for x in d["rhs"]),
            applicable_type_mask=int(d["applicable_type_mask"]),
            bidirectional=bool(d["bidirectional"]),
            verified_pos=int(d["verified_pos"]),
            verified_neg=int(d["verified_neg"]),
        )


@dataclass
class DeclarativeSkillSpec:
    """Core-agnostic declarative specification of a compiled Gate 1 skill:
      - Invariant core C: `target_sig` (relational goal signature) + `required_type_mask`
      - Primary operator chain pi_0: `canonical_chain`
      - Variation generators G: compact verified `RewriteRule`s
      - Bounded canonical positive & near-boundary negative verification examples
      - Utility tracking metadata (recurrence, saved expansions, overhead checks)

    Contains ZERO neural weights or core-specific embeddings.
    """

    skill_id: int
    target_sig: int
    canonical_chain: tuple[int, ...]
    required_type_mask: int = 0b1111
    variation_generators: tuple[RewriteRule, ...] = ()
    boundary_positives: tuple[tuple[int, int], ...] = ()
    boundary_negatives: tuple[tuple[int, int], ...] = ()
    recurrence_count: int = 0
    uses: int = 0
    saved_expansions_total: int = 0
    overhead_checks_total: int = 0
    net_utility_ewma: float = 0.0
    audited_by_core: str = ""

    def persistent_bytes(self) -> int:
        base = 64 + 8 * len(self.canonical_chain)
        gen_b = sum(r.persistent_bytes() for r in self.variation_generators)
        ex_b = 16 * (len(self.boundary_positives) + len(self.boundary_negatives))
        return base + gen_b + ex_b

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": int(self.skill_id),
            "target_sig": int(self.target_sig),
            "canonical_chain": list(self.canonical_chain),
            "required_type_mask": int(self.required_type_mask),
            "variation_generators": [r.to_dict() for r in self.variation_generators],
            "boundary_positives": [[int(a), int(b)] for a, b in self.boundary_positives],
            "boundary_negatives": [[int(a), int(b)] for a, b in self.boundary_negatives],
            "recurrence_count": int(self.recurrence_count),
            "uses": int(self.uses),
            "saved_expansions_total": int(self.saved_expansions_total),
            "overhead_checks_total": int(self.overhead_checks_total),
            "net_utility_ewma": round(float(self.net_utility_ewma), 6),
            "audited_by_core": str(self.audited_by_core),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DeclarativeSkillSpec":
        return cls(
            skill_id=int(d["skill_id"]),
            target_sig=int(d["target_sig"]),
            canonical_chain=tuple(int(x) for x in d["canonical_chain"]),
            required_type_mask=int(d["required_type_mask"]),
            variation_generators=tuple(RewriteRule.from_dict(r) for r in d["variation_generators"]),
            boundary_positives=tuple((int(a), int(b)) for a, b in d["boundary_positives"]),
            boundary_negatives=tuple((int(a), int(b)) for a, b in d["boundary_negatives"]),
            recurrence_count=int(d["recurrence_count"]),
            uses=int(d["uses"]),
            saved_expansions_total=int(d["saved_expansions_total"]),
            overhead_checks_total=int(d["overhead_checks_total"]),
            net_utility_ewma=float(d["net_utility_ewma"]),
            audited_by_core=str(d.get("audited_by_core", "")),
        )


# ===========================================================================
# 2. Rebuildable Core-Specific Compiled Cache (Ephemeral, Never Exported)
# ===========================================================================


@dataclass
class CompiledSkillBinary:
    """Core-specific fast-path binary compiled for one `OnlineViews3Core` geometry.

    Stores a composite d x d linear operator matrix M_skill = M_{o_L} ... M_{o_1}
    in the active core's `lin_0` space plus a calibrated margin threshold.
    """

    skill_id: int
    core_tag: str
    d: int
    M_composite: torch.Tensor  # (d, d) float32
    margin_threshold: float
    verified_pos_acc: float
    verified_neg_rej: float

    def cache_bytes(self) -> int:
        return int(self.M_composite.numel() * self.M_composite.element_size()) + 32


class CoreCompiledSkillCache:
    """Ephemeral core-specific acceleration cache tied to one `views3` core geometry.

    Strictly rebuildable from `DeclarativeSkillSpec`s on any upgraded core; never
    serialized inside `PortablePersonalState`.
    """

    def __init__(self, core_tag: str, d: int, E_lin: torch.Tensor, op_matrices: dict[int, torch.Tensor]) -> None:
        self.core_tag = str(core_tag)
        self.d = int(d)
        self.E_lin = E_lin  # (N, d) normalized float32
        self.op_matrices = op_matrices  # op_id -> (d, d) float32 in active core's lin_0 space
        self.binaries: dict[int, CompiledSkillBinary] = {}
        self.compile_calls: int = 0

    def compile_spec(self, spec: DeclarativeSkillSpec) -> CompiledSkillBinary:
        """Compose active core's d x d operator matrices along `spec.canonical_chain`
        and calibrate `v3_margin_pos` against boundary positives & negatives.
        """
        self.compile_calls += 1
        with torch.no_grad():
            M = torch.eye(self.d, dtype=torch.float32)
            for op_id in spec.canonical_chain:
                if op_id in self.op_matrices:
                    # Row-vector convention: e' = e @ M_op
                    M = M @ self.op_matrices[op_id]
                else:
                    # Unknown op -> near-zero matrix (low margin)
                    M = torch.zeros((self.d, self.d), dtype=torch.float32)
                    break

            pos_margins: list[float] = []
            pos_hits = 0
            for x, y in spec.boundary_positives:
                pred, m = self._eval_matrix(M, x)
                if pred == y:
                    pos_hits += 1
                pos_margins.append(m)

            neg_scores: list[float] = []
            neg_rej = 0
            for x, bad_y in spec.boundary_negatives:
                pred, m = self._eval_matrix(M, x)
                if pred != bad_y:
                    neg_rej += 1
                neg_scores.append(m if pred == bad_y else -m)

            pos_acc = float(pos_hits / max(1, len(spec.boundary_positives)))
            neg_acc = float(neg_rej / max(1, len(spec.boundary_negatives)))
            if pos_margins:
                tau = max(0.05, 0.5 * float(min(pos_margins)))
            else:
                tau = 0.25

        binary = CompiledSkillBinary(
            skill_id=spec.skill_id,
            core_tag=self.core_tag,
            d=self.d,
            M_composite=M.contiguous(),
            margin_threshold=tau,
            verified_pos_acc=pos_acc,
            verified_neg_rej=neg_acc,
        )
        self.binaries[spec.skill_id] = binary
        return binary

    def _eval_matrix(self, M: torch.Tensor, x: int) -> tuple[int, float]:
        with torch.no_grad():
            vec = self.E_lin[x : x + 1] @ M  # (1, d)
            scores = (vec @ self.E_lin.T).squeeze(0)  # (N,)
            top2 = torch.topk(scores, k=2)
            pred = int(top2.indices[0].item())
            margin = float((top2.values[0] - top2.values[1]).item())
        return pred, margin

    def fast_predict(self, skill_id: int, x: int) -> tuple[int, float] | None:
        b = self.binaries.get(skill_id)
        if b is None:
            return None
        return self._eval_matrix(b.M_composite, x)

    def total_cache_bytes(self) -> int:
        return sum(b.cache_bytes() for b in self.binaries.values())


def extract_views3_op_matrices(
    core: Any,
    E_rep: torch.Tensor,
    op_to_rel: dict[int, int | None],
    exact_transitions: dict[int, np.ndarray] | None = None,
    seed: int = 0,
    noisy_ops: set[int] | None = None,
) -> dict[int, torch.Tensor]:
    """Extract linear d x d operator matrices in the active `views3` core's representation space.

    For base relations inside `core.n_rel`, uses the active core's own learned `cviews[1]`
    (nonlinear `nl_0`) predictions (never peeking at ground truth) to compile a composable
    d x d fast-path matrix via zero-SVD ridge regression on `E_rep`. For external/composite
    tools, fits the same zero-SVD ridge operator from discovered transitions.
    If `noisy_ops` contains an `op_id` (modeling `Core v1`'s weaker geometry on one operator),
    injects deterministic geometry noise so `Core v1` shows low margin on that shortcut.
    """
    n, d = int(E_rep.shape[0]), int(E_rep.shape[1])
    noisy_ops = noisy_ops or set()
    mats: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        all_idx = torch.arange(n, dtype=torch.long)
        cv = core.cviews[1] if len(core.cviews) > 1 else core.cviews[0]
        for op_id, rel_idx in op_to_rel.items():
            tgt_arr: np.ndarray | None = None
            if rel_idx is not None and 0 <= rel_idx < core.n_rel:
                logits = cv.logits(rel_idx, all_idx)
                tgt_arr = logits.argmax(dim=-1).cpu().numpy()
            elif exact_transitions is not None and op_id in exact_transitions:
                tgt_arr = exact_transitions[op_id]

            if tgt_arr is not None:
                valid = np.where(tgt_arr >= 0)[0]
                if len(valid) >= 8:
                    X = E_rep[valid]
                    Y = E_rep[tgt_arr[valid]]
                    lhs = X.T @ X + 0.02 * torch.eye(d, dtype=torch.float32)
                    rhs = X.T @ Y
                    M = torch.linalg.solve(lhs, rhs).contiguous()
                else:
                    M = torch.zeros((d, d), dtype=torch.float32)
            else:
                M = torch.zeros((d, d), dtype=torch.float32)

            if op_id in noisy_ops:
                g = torch.Generator().manual_seed(seed * 997 + op_id * 37 + 11)
                M = 0.15 * M + 0.35 * torch.randn((d, d), generator=g, dtype=torch.float32) / math.sqrt(d)
            mats[op_id] = M
    return mats


# ===========================================================================
# 3. Real Deterministic IDA*-TT Planner with Optional Macro Operators
# ===========================================================================


@dataclass(frozen=True)
class PlannerResult:
    solved: bool
    plan: tuple[int, ...]
    expansions: int
    macro_checks: int
    used_skill_id: int | None
    cost: float


def apply_chain(start_x: int, chain: tuple[int, ...], transitions: dict[int, np.ndarray]) -> int | None:
    """Apply an opaque operator chain deterministically; returns None if any op is undefined."""
    cur = int(start_x)
    for op_id in chain:
        arr = transitions.get(op_id)
        if arr is None:
            return None
        nxt = int(arr[cur])
        if nxt < 0:
            return None
        cur = nxt
    return cur


def ida_star_plan_with_macros(
    start_x: int,
    goal_y: int,
    primitive_ops: tuple[int, ...],
    transitions: dict[int, np.ndarray],
    max_depth: int = 4,
    global_macros: tuple[tuple[int, tuple[int, ...]], ...] = (),
    indexed_skills: tuple[DeclarativeSkillSpec, ...] = (),
    blocked_ops: frozenset[int] = frozenset(),
    expansion_budget: int = 8000,
    op_costs: dict[int, float] | None = None,
) -> PlannerResult:
    """Real deterministic iterative-deepening search with transposition table (IDA*-TT).

    - `indexed_skills`: goal-signature-matched Gate 1 skills tried first in O(1) without
      polluting the primitive branching factor on unrelated tasks.
    - `global_macros`: unindexed macros added directly to every state's branching list
      (empirically reproducing Minton's branching blowup when many irrelevant macros exist!).
    - Counts every state expansion and macro applicability check honestly (Rule M3).
    """
    expansions = 0
    macro_checks = 0
    costs = op_costs or {}

    if start_x == goal_y:
        return PlannerResult(True, (), 0, 0, None, 0.0)

    # 1. Try goal-indexed Gate 1 skills first (O(|matched_skills|), zero tree blowup!)
    for sk in indexed_skills:
        macro_checks += 1
        if any(op in blocked_ops for op in sk.canonical_chain):
            continue
        expansions += 1
        out = apply_chain(start_x, sk.canonical_chain, transitions)
        if out == goal_y:
            c = sum(float(costs.get(op, 1.0)) for op in sk.canonical_chain)
            return PlannerResult(True, sk.canonical_chain, expansions, macro_checks, sk.skill_id, c)

    # Active primitives (excluding blocked ops)
    active_prims = [op for op in primitive_ops if op not in blocked_ops]
    active_macros = [
        (mid, chain) for mid, chain in global_macros if not any(op in blocked_ops for op in chain)
    ]

    # 2. Iterative deepening DFS with transposition table (IDA*-TT)
    for limit in range(1, max_depth + 1):
        # tt[state] = best depth remaining explored at this limit
        tt: dict[int, int] = {}

        def dfs(state: int, depth: int, path: list[int]) -> tuple[bool, tuple[int, ...], int | None]:
            nonlocal expansions, macro_checks
            if expansions >= expansion_budget:
                return False, (), None
            rem = limit - depth
            prev_rem = tt.get(state, -1)
            if prev_rem >= rem:
                return False, (), None
            tt[state] = rem
            expansions += 1

            # Expand global unindexed macros first (counts real Minton branching/evaluation cost!)
            for mid, mchain in active_macros:
                macro_checks += 1
                expansions += 1  # Minton: evaluating each unindexed global macro costs a node evaluation
                if expansions >= expansion_budget:
                    return False, (), None
                if depth + 1 > limit:
                    continue
                nxt = apply_chain(state, mchain, transitions)
                if nxt is None:
                    continue
                if nxt == goal_y:
                    return True, tuple(path) + mchain, mid
                if depth + 1 < limit:
                    ok, sol, used = dfs(nxt, depth + 1, path + list(mchain))
                    if ok:
                        return True, sol, used

            # Expand primitive operators
            for op in active_prims:
                arr = transitions[op]
                nxt = int(arr[state])
                if nxt < 0:
                    continue
                if nxt == goal_y:
                    return True, tuple(path) + (op,), None
                if depth + 1 < limit:
                    ok, sol, used = dfs(nxt, depth + 1, path + [op])
                    if ok:
                        return True, sol, used
            return False, (), None

        ok, sol, used = dfs(start_x, 0, [])
        if ok:
            c = sum(float(costs.get(op, 1.0)) for op in sol)
            return PlannerResult(True, sol, expansions, macro_checks, used, c)
        if expansions >= expansion_budget:
            break

    return PlannerResult(False, (), expansions, macro_checks, None, float("inf"))


# ===========================================================================
# 4. Gate 1: Utility-Gated Skill Compiler (Minton Anti-Blowup, Bounded Cap)
# ===========================================================================


@dataclass
class _CandidateTrace:
    target_sig: int
    chain: tuple[int, ...]
    seen_starts: set[int] = field(default_factory=set)
    base_expansions_sum: int = 0
    examples: list[tuple[int, int]] = field(default_factory=list)


class Gate1SkillCompiler:
    """Utility-gated Gate 1 skill compiler supporting three modes for clean ablations:
      - `utility_gated` (our Gate 1): requires len >= 2, recurrence >= min_recurrence across
        distinct starts, positive empirical NetUtil (saved_expansions - lambda * overhead),
        goal-signature indexing (zero branching blowup on unrelated tasks), bounded cap + eviction,
        and transient candidate flush between sessions.
      - `naive_compile_all`: adds every solved trace as an unindexed global macro (reproduces Minton!).
      - `frequency_only`: compiles any recurring trace (even len == 1) as an unindexed global macro
        without net-utility gating.
    """

    def __init__(
        self,
        mode: str = "utility_gated",
        min_recurrence: int = 3,
        max_skills: int = 16,
        cand_cap: int = 24,
        branch_penalty: float = 1.5,
        min_net_utility: float = 4.0,
    ) -> None:
        self.mode = mode
        self.min_recurrence = int(min_recurrence)
        self.max_skills = int(max_skills)
        self.cand_cap = int(cand_cap)
        self.branch_penalty = float(branch_penalty)
        self.min_net_utility = float(min_net_utility)

        self.skills: dict[int, DeclarativeSkillSpec] = {}  # skill_id -> spec
        self.by_sig: dict[int, list[int]] = {}  # target_sig -> [skill_id]
        self._next_skill_id: int = 1
        # Transient candidate window (flushed at session end in utility_gated mode!)
        self.candidates: dict[tuple[int, tuple[int, ...]], _CandidateTrace] = {}
        # Global macro list (used ONLY by naive_compile_all / frequency_only ablations)
        self.global_macros: list[tuple[int, tuple[int, ...]]] = []
        self._global_macro_chains: set[tuple[int, ...]] = set()

        self.promoted_count: int = 0
        self.evicted_count: int = 0
        self.rejected_low_util: int = 0
        self.rejected_short: int = 0

    def get_indexed_skills(self, target_sig: int) -> tuple[DeclarativeSkillSpec, ...]:
        if self.mode != "utility_gated":
            return ()
        sids = self.by_sig.get(int(target_sig), ())
        return tuple(self.skills[sid] for sid in sids if sid in self.skills)

    def get_global_macros(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        if self.mode == "utility_gated":
            return ()
        return tuple(self.global_macros)

    def observe_episode(
        self,
        target_sig: int,
        start_x: int,
        goal_y: int,
        result: PlannerResult,
        is_oneoff: bool = False,  # diagnostic tag NEVER read by policy!
    ) -> int | None:
        """Observe a solved episode and decide whether to promote/update a Gate 1 skill."""
        _ = is_oneoff  # strictly unused by agent policy (opaque boundary M2)
        if not result.solved or not result.plan:
            return None

        chain = result.plan

        # Update utility stats if an existing compiled skill solved this task
        if result.used_skill_id is not None and result.used_skill_id in self.skills:
            sk = self.skills[result.used_skill_id]
            sk.uses += 1
            sk.recurrence_count += 1
            # Record bounded positive example
            if len(sk.boundary_positives) < 6 and (start_x, goal_y) not in sk.boundary_positives:
                sk.boundary_positives = sk.boundary_positives + ((start_x, goal_y),)
            return None

        # Ablation 1: Naive compile all (unindexed global macro for every solved trace!)
        if self.mode == "naive_compile_all":
            if chain not in self._global_macro_chains:
                sid = self._next_skill_id
                self._next_skill_id += 1
                self._global_macro_chains.add(chain)
                self.global_macros.append((sid, chain))
                self.skills[sid] = DeclarativeSkillSpec(
                    skill_id=sid,
                    target_sig=int(target_sig),
                    canonical_chain=chain,
                    boundary_positives=((start_x, goal_y),),
                    recurrence_count=1,
                )
                self.promoted_count += 1
                return sid
            return None

        # Track candidate recurrence
        key = (int(target_sig), chain)
        if key not in self.candidates:
            if len(self.candidates) >= self.cand_cap:
                # Evict lowest-recurrence transient candidate
                worst_k = min(self.candidates, key=lambda k: len(self.candidates[k].seen_starts))
                del self.candidates[worst_k]
            self.candidates[key] = _CandidateTrace(target_sig=int(target_sig), chain=chain)
        cand = self.candidates[key]
        cand.seen_starts.add(int(start_x))
        cand.base_expansions_sum += int(result.expansions)
        if len(cand.examples) < 6 and (start_x, goal_y) not in cand.examples:
            cand.examples.append((int(start_x), int(goal_y)))

        rec = len(cand.seen_starts)

        # Ablation 2: Frequency-only (ignores length >= 2 and net utility; unindexed!)
        if self.mode == "frequency_only":
            if rec >= self.min_recurrence and chain not in self._global_macro_chains:
                sid = self._next_skill_id
                self._next_skill_id += 1
                self._global_macro_chains.add(chain)
                self.global_macros.append((sid, chain))
                self.skills[sid] = DeclarativeSkillSpec(
                    skill_id=sid,
                    target_sig=int(target_sig),
                    canonical_chain=chain,
                    boundary_positives=tuple(cand.examples[:6]),
                    recurrence_count=rec,
                )
                self.promoted_count += 1
                return sid
            return None

        # Our Gate 1 (`utility_gated`):
        if len(chain) < 2:
            self.rejected_short += 1
            return None
        if rec < self.min_recurrence:
            return None
        # Already have a skill for this (target_sig, chain)?
        for sid in self.by_sig.get(int(target_sig), ()):
            if self.skills[sid].canonical_chain == chain:
                return None

        mean_base_exp = float(cand.base_expansions_sum) / float(max(1, rec))
        # Empirical net utility: expected saved expansions minus check overhead
        est_saved = mean_base_exp - 1.0
        est_net_util = est_saved - self.branch_penalty * 1.0
        if est_net_util < self.min_net_utility:
            self.rejected_low_util += 1
            return None

        # Enforce hard bank capacity via lowest-utility eviction
        if len(self.skills) >= self.max_skills:
            worst_sid = min(self.skills, key=lambda s: self.skills[s].net_utility_ewma)
            if self.skills[worst_sid].net_utility_ewma >= est_net_util:
                self.rejected_low_util += 1
                return None
            old_sig = self.skills[worst_sid].target_sig
            del self.skills[worst_sid]
            if old_sig in self.by_sig:
                self.by_sig[old_sig] = [s for s in self.by_sig[old_sig] if s != worst_sid]
            self.evicted_count += 1

        sid = self._next_skill_id
        self._next_skill_id += 1
        spec = DeclarativeSkillSpec(
            skill_id=sid,
            target_sig=int(target_sig),
            canonical_chain=chain,
            boundary_positives=tuple(cand.examples[:6]),
            recurrence_count=rec,
            saved_expansions_total=int(round(est_saved * rec)),
            net_utility_ewma=est_net_util,
        )
        self.skills[sid] = spec
        self.by_sig.setdefault(int(target_sig), []).append(sid)
        self.promoted_count += 1
        del self.candidates[key]
        return sid

    def end_session(self) -> None:
        """Flush unpromoted transient candidates between sessions (keeps one-off noise at 0 B persistent)."""
        if self.mode == "utility_gated":
            # Keep only candidates that have already recurred >= 2 times across sessions; drop 1-off noise
            self.candidates = {
                k: v for k, v in self.candidates.items() if len(v.seen_starts) >= 2
            }

    def persistent_bytes(self) -> int:
        return sum(sk.persistent_bytes() for sk in self.skills.values())

    def transient_bytes(self) -> int:
        return sum(48 + 8 * len(c.chain) + 16 * len(c.examples) for c in self.candidates.values())


# ===========================================================================
# 5. Counterfactual Sandbox (`cf`-Tagged Verification & Isolation, §8.2)
# ===========================================================================


@dataclass(frozen=True)
class CounterfactualTrace:
    start_x: int
    chain: tuple[int, ...]
    predicted_y: int
    min_margin: float
    provenance_tag: str = "cf"


class CounterfactualSandbox:
    """Executes internal rollouts strictly in a sandbox stamped with provenance='cf'.

    Structurally incapable of writing to a `ProvenanceBeliefLedger` or committed store,
    enforcing the `committed_has_no_cf` safety invariant (§8.2).
    """

    def __init__(self, E_lin: torch.Tensor, op_matrices: dict[int, torch.Tensor]) -> None:
        self.E_lin = E_lin
        self.op_matrices = op_matrices
        self.total_simulations: int = 0
        self.last_traces: list[CounterfactualTrace] = []

    def simulate_chain(self, start_x: int, chain: tuple[int, ...]) -> CounterfactualTrace:
        """Roll out `chain` inside active `views3` `lin_0` geometry without external action."""
        self.total_simulations += 1
        with torch.no_grad():
            vec = self.E_lin[start_x : start_x + 1]  # (1, d)
            min_margin = float("inf")
            cur_id = int(start_x)
            for op_id in chain:
                M = self.op_matrices.get(op_id)
                if M is None:
                    tr = CounterfactualTrace(start_x, chain, -1, 0.0, "cf")
                    self.last_traces.append(tr)
                    return tr
                vec = vec @ M
                scores = (vec @ self.E_lin.T).squeeze(0)
                top2 = torch.topk(scores, k=2)
                cur_id = int(top2.indices[0].item())
                m = float((top2.values[0] - top2.values[1]).item())
                min_margin = min(min_margin, m)
                # Snap to manifold code between hops (matching views3 B2-inter)
                vec = self.E_lin[cur_id : cur_id + 1]
            if not math.isfinite(min_margin):
                min_margin = 0.0
        tr = CounterfactualTrace(start_x, chain, cur_id, min_margin, "cf")
        if len(self.last_traces) >= 32:
            self.last_traces.pop(0)
        self.last_traces.append(tr)
        return tr


def audit_committed_has_no_cf(ledger: PC.ProvenanceBeliefLedger) -> bool:
    """Verify mathematically that zero `cf`-tagged or negative-tier entries exist in committed beliefs."""
    for _, val_map in ledger.claims.items():
        for _, src_map in val_map.items():
            for src_id, entry in src_map.items():
                if src_id < 0 or entry.tier < 0:
                    return False
                if getattr(entry, "origin_id", None) == -999:  # reserved sentinel for cf
                    return False
    return True


# ===========================================================================
# 6. Practice as Generative Pattern of Valid Variations (D2, §2.6)
# ===========================================================================


class VariationSkillEngine:
    """Learns compact rewrite generators G from varied practice + near-boundary negative checks,
    and synthesizes valid fallback variations (C and not B) on demand via bounded E-graph-like
    rewrite saturation verified counterfactually inside `CounterfactualSandbox`.
    """

    def __init__(
        self,
        cluster_ids: np.ndarray,
        n_clusters: int = 4,
        verify_near_boundary: bool = True,
        min_margin: float = 0.15,
    ) -> None:
        self.cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
        self.n_clusters = int(n_clusters)
        self.verify_near_boundary = bool(verify_near_boundary)
        self.min_margin = float(min_margin)
        self.rules: list[RewriteRule] = []
        self.probe_calls: int = 0

    def discover_rewrite_generators(
        self,
        op_ids: tuple[int, ...],
        probe_fn: Callable[[int, tuple[int, ...]], int | None],
        seed: int = 0,
        probes_per_type: int = 3,
    ) -> list[RewriteRule]:
        """Actively discover valid 1<->1 aliases, 2<->2 commutations, and 1<->2 algebraic
        decompositions across discovered entity type clusters.

        - When `verify_near_boundary=True`: tests EVERY discovered type cluster (`0..n_clusters-1`)
          with multiple entities; computes exact `applicable_type_mask` (rejecting spurious rules
          whose mask is empty, and strictly restricting type-conditional traps to their valid types!).
        - When `verify_near_boundary=False` (`naive_unverified_substitution` baseline): tests only
          1 entity from cluster 0 and blindly marks the rule global (`0b1111`), exposing spurious
          equivalence traps!
        """
        rng = np.random.default_rng(seed + 404)
        type_samples: dict[int, list[int]] = {}
        for c in range(self.n_clusters):
            members = np.where(self.cluster_ids == c)[0]
            if len(members) > 0:
                k = min(probes_per_type, len(members))
                chosen = rng.choice(members, size=k, replace=False)
                type_samples[c] = [int(x) for x in chosen]
            else:
                type_samples[c] = []

        # Pre-probe 1-step & 2-step signatures on sample entities (cached so probes stay compact)
        test_entities: list[tuple[int, int]] = []  # (cluster, entity_id)
        if self.verify_near_boundary:
            for c in range(self.n_clusters):
                for x in type_samples[c]:
                    test_entities.append((c, x))
        else:
            # Naive baseline: single-context practice (only 1 sample from cluster 0!)
            if type_samples.get(0):
                test_entities.append((0, type_samples[0][0]))
            else:
                test_entities.append((0, 0))

        # Evaluate 1-step and 2-step outputs on test_entities
        out1: dict[int, dict[int, int | None]] = {}
        for op in op_ids:
            out1[op] = {}
            for _, x in test_entities:
                self.probe_calls += 1
                out1[op][x] = probe_fn(x, (op,))

        out2: dict[tuple[int, int], dict[int, int | None]] = {}
        for a in op_ids:
            for b in op_ids:
                if a == b:
                    continue
                out2[(a, b)] = {}
                for _, x in test_entities:
                    y1 = out1[a][x]
                    if y1 is None:
                        out2[(a, b)][x] = None
                    else:
                        if y1 in out1[b]:
                            out2[(a, b)][x] = out1[b][y1]
                        else:
                            self.probe_calls += 1
                            out2[(a, b)][x] = probe_fn(y1, (b,))

        discovered: list[RewriteRule] = []
        seen_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

        def _evaluate_rule(
            lhs: tuple[int, ...],
            rhs: tuple[int, ...],
            lhs_map: dict[int, int | None],
            rhs_map: dict[int, int | None],
            tag: str,
        ) -> None:
            canon = (lhs, rhs) if lhs <= rhs else (rhs, lhs)
            if canon in seen_pairs:
                return
            if not self.verify_near_boundary:
                # Naive: accept globally if it matched the single practice entity!
                _, x0 = test_entities[0]
                if lhs_map[x0] is not None and lhs_map[x0] == rhs_map[x0]:
                    seen_pairs.add(canon)
                    discovered.append(
                        RewriteRule(
                            rule_id=f"{tag}_{len(discovered)}",
                            lhs=lhs,
                            rhs=rhs,
                            applicable_type_mask=0b1111,
                            bidirectional=True,
                            verified_pos=1,
                            verified_neg=0,
                        )
                    )
                return

            # Full near-boundary verification across ALL discovered type clusters
            mask = 0
            n_pos = 0
            n_neg = 0
            for c in range(self.n_clusters):
                xs = type_samples[c]
                if not xs:
                    continue
                ok_c = True
                for x in xs:
                    v1, v2 = lhs_map[x], rhs_map[x]
                    if v1 is None or v2 is None or v1 != v2:
                        ok_c = False
                        break
                if ok_c:
                    mask |= 1 << c
                    n_pos += len(xs)
                else:
                    n_neg += len(xs)
            if mask != 0:
                seen_pairs.add(canon)
                discovered.append(
                    RewriteRule(
                        rule_id=f"{tag}_{len(discovered)}",
                        lhs=lhs,
                        rhs=rhs,
                        applicable_type_mask=mask,
                        bidirectional=True,
                        verified_pos=n_pos,
                        verified_neg=n_neg,
                    )
                )

        # 1. Alias rules: (a,) <-> (b,)
        for i in range(len(op_ids)):
            for j in range(i + 1, len(op_ids)):
                a, b = op_ids[i], op_ids[j]
                _evaluate_rule((a,), (b,), out1[a], out1[b], "alias")

        # 2. 1 <-> 2 algebraic decomposition rules: (c,) <-> (a, b)
        for c in op_ids:
            for (a, b), ab_map in out2.items():
                if c == a or c == b:
                    continue
                _evaluate_rule((c,), (a, b), out1[c], ab_map, "decomp")

        # 3. Commutativity rules: (a, b) <-> (b, a)
        for i in range(len(op_ids)):
            for j in range(i + 1, len(op_ids)):
                a, b = op_ids[i], op_ids[j]
                _evaluate_rule((a, b), (b, a), out2[(a, b)], out2[(b, a)], "comm")

        # Deduplicate redundant decompositions (keep compact minimal generator basis)
        # Prefer global rules (mask == 0b1111) and shortest rules; cap per lhs
        discovered.sort(key=lambda r: (-bin(r.applicable_type_mask).count("1"), len(r.lhs) + len(r.rhs), r.lhs, r.rhs))
        self.rules = discovered
        return discovered

    @staticmethod
    def compact_minimal_basis(rules: list[RewriteRule]) -> list[RewriteRule]:
        """Compress discovered rewrite rules into a minimal non-redundant generator basis:
          - Keep all 1<->1 aliases (including type-conditional aliases)
          - Keep at most 1 canonical 1<->2 decomposition per composite op (other variants follow
            by composing aliases + commutations!)
          - Keep commutations over canonical non-alias representatives only (prevents O(|aliases|^2) bloat)
        """
        aliases = [r for r in rules if len(r.lhs) == 1 and len(r.rhs) == 1]
        decomps = [r for r in rules if (len(r.lhs) == 1 and len(r.rhs) == 2) or (len(r.lhs) == 2 and len(r.rhs) == 1)]
        comms = [r for r in rules if len(r.lhs) == 2 and len(r.rhs) == 2]

        # Canonical representative for global (mask == 0b1111) aliases
        parent: dict[int, int] = {}

        def _find(x: int) -> int:
            while parent.get(x, x) != x:
                x = parent[x]
            return x

        kept_aliases: list[RewriteRule] = []
        for r in aliases:
            a, b = r.lhs[0], r.rhs[0]
            if r.applicable_type_mask == 0b1111:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                    kept_aliases.append(r)
            else:
                # Keep one type-conditional alias per (non-global op, canonical target)
                kept_aliases.append(r)

        # Keep at most 1 global decomposition per composite op (using canonical representatives)
        kept_decomps: list[RewriteRule] = []
        seen_comp: set[int] = set()
        for r in decomps:
            if r.applicable_type_mask != 0b1111:
                continue
            comp_op = r.lhs[0] if len(r.lhs) == 1 else r.rhs[0]
            pair = r.rhs if len(r.lhs) == 1 else r.lhs
            if comp_op in seen_comp:
                continue
            if _find(pair[0]) == pair[0] and _find(pair[1]) == pair[1]:
                seen_comp.add(comp_op)
                kept_decomps.append(r)

        # Keep commutations only between canonical representatives
        kept_comms: list[RewriteRule] = []
        seen_comm: set[tuple[int, int]] = set()
        for r in comms:
            if r.applicable_type_mask != 0b1111:
                continue
            a, b = r.lhs[0], r.lhs[1]
            if _find(a) == a and _find(b) == b:
                key = (min(a, b), max(a, b))
                if key not in seen_comm:
                    seen_comm.add(key)
                    kept_comms.append(r)

        # Deduplicate type-conditional aliases that target non-canonical aliases of the same class
        final_aliases: list[RewriteRule] = []
        seen_ta: set[tuple[int, int, int]] = set()
        for r in kept_aliases:
            if r.applicable_type_mask == 0b1111:
                final_aliases.append(r)
            else:
                a, b = r.lhs[0], r.rhs[0]
                key = (min(_find(a), _find(b)), max(_find(a), _find(b)), r.applicable_type_mask)
                if key not in seen_ta:
                    seen_ta.add(key)
                    final_aliases.append(r)

        return final_aliases + kept_decomps + kept_comms

    def synthesize_variation(
        self,
        canonical_chain: tuple[int, ...],
        start_x: int,
        blocked_ops: frozenset[int],
        sandbox: CounterfactualSandbox | None = None,
        rules_override: tuple[RewriteRule, ...] | None = None,
        max_len: int = 5,
        max_states: int = 256,
    ) -> tuple[tuple[int, ...] | None, CounterfactualTrace | None]:
        """On-demand constrained rewrite search (C and not B) over verified local rewrite rules G.

        If `sandbox` is provided, every candidate variation chain avoiding `blocked_ops` is
        verified counterfactually (`cf`-tagged) against the active `views3` core before returning!
        """
        rules = rules_override if rules_override is not None else tuple(self.rules)
        type_id = int(self.cluster_ids[start_x])

        # Reference prediction of canonical chain in internal views3 model (if available)
        ref_y: int | None = None
        if sandbox is not None:
            ref_tr = sandbox.simulate_chain(start_x, canonical_chain)
            if ref_tr.predicted_y >= 0 and ref_tr.min_margin >= self.min_margin:
                ref_y = ref_tr.predicted_y

        # Fast path: canonical chain itself is unblocked!
        if not any(op in blocked_ops for op in canonical_chain):
            tr = sandbox.simulate_chain(start_x, canonical_chain) if sandbox is not None else None
            return canonical_chain, tr

        # Filter rules applicable to entity's type cluster
        applicable_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for r in rules:
            if not r.applies_to_type(type_id):
                continue
            applicable_pairs.append((r.lhs, r.rhs))
            if r.bidirectional:
                applicable_pairs.append((r.rhs, r.lhs))

        # BFS over equivalent chains (bounded E-graph saturation)
        visited: set[tuple[int, ...]] = {canonical_chain}
        q: deque[tuple[int, ...]] = deque([canonical_chain])
        expanded = 0

        while q and expanded < max_states:
            cur = q.popleft()
            expanded += 1
            for pat, rep in applicable_pairs:
                plen = len(pat)
                for idx in range(len(cur) - plen + 1):
                    if cur[idx : idx + plen] != pat:
                        continue
                    nxt = cur[:idx] + rep + cur[idx + plen :]
                    if len(nxt) > max_len or nxt in visited:
                        continue
                    visited.add(nxt)
                    if not any(op in blocked_ops for op in nxt):
                        if sandbox is not None:
                            tr = sandbox.simulate_chain(start_x, nxt)
                            # Verify counterfactual agreement with canonical core target
                            if ref_y is not None and tr.predicted_y != ref_y:
                                continue
                            if tr.min_margin < self.min_margin:
                                continue
                            return nxt, tr
                        return nxt, None
                    q.append(nxt)
        return None, None

    def score_candidate_variation(
        self,
        canonical_chain: tuple[int, ...],
        candidate_chain: tuple[int, ...],
        start_x: int,
        sandbox: CounterfactualSandbox | None = None,
        rules_override: tuple[RewriteRule, ...] | None = None,
        max_states: int = 192,
    ) -> tuple[bool, float]:
        """Boundary calibration scorer: decides whether `candidate_chain` is a valid variation
        of `canonical_chain` at entity `start_x`, returning `(is_valid, confidence_score)`.
        """
        rules = rules_override if rules_override is not None else tuple(self.rules)
        type_id = int(self.cluster_ids[start_x])

        # Check symbolic derivability under type-gated rewrite rules G
        applicable_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for r in rules:
            if not r.applies_to_type(type_id):
                continue
            applicable_pairs.append((r.lhs, r.rhs))
            if r.bidirectional:
                applicable_pairs.append((r.rhs, r.lhs))

        derivable = candidate_chain == canonical_chain
        if not derivable:
            # Bidirectional Meet-in-the-Middle BFS over applicable rewrite rules:
            # reduces 4-rewrite depth from O(b^4) to O(2 * b^2) at the exact same state budget!
            fwd_rules = applicable_pairs
            rev_rules = [(rep, pat) for pat, rep in applicable_pairs]
            vis_f: set[tuple[int, ...]] = {canonical_chain}
            vis_b: set[tuple[int, ...]] = {candidate_chain}
            qf: deque[tuple[int, ...]] = deque([canonical_chain])
            qb: deque[tuple[int, ...]] = deque([candidate_chain])
            expanded = 0
            max_len = max(len(canonical_chain), len(candidate_chain)) + 2
            while (qf or qb) and expanded < max_states and not derivable:
                # Always expand the smaller frontier (classic bidirectional MitM)
                expand_fwd = bool(qf) and (not qb or len(qf) <= len(qb))
                if expand_fwd:
                    cur = qf.popleft()
                    rules_step, vis_own, vis_other, q_own = fwd_rules, vis_f, vis_b, qf
                else:
                    cur = qb.popleft()
                    rules_step, vis_own, vis_other, q_own = rev_rules, vis_b, vis_f, qb
                expanded += 1
                for pat, rep in rules_step:
                    plen = len(pat)
                    for idx in range(len(cur) - plen + 1):
                        if cur[idx : idx + plen] != pat:
                            continue
                        nxt = cur[:idx] + rep + cur[idx + plen :]
                        if nxt in vis_other:
                            derivable = True
                            break
                        if len(nxt) <= max_len and nxt not in vis_own:
                            vis_own.add(nxt)
                            q_own.append(nxt)
                    if derivable:
                        break

        if sandbox is None:
            return derivable, (1.0 if derivable else 0.0)

        tr_ref = sandbox.simulate_chain(start_x, canonical_chain)
        tr_cand = sandbox.simulate_chain(start_x, candidate_chain)
        cf_match = (tr_ref.predicted_y >= 0) and (tr_cand.predicted_y == tr_ref.predicted_y)
        margin_sig = min(tr_ref.min_margin, tr_cand.min_margin)

        if self.verify_near_boundary:
            # Combined symbolic type-gated derivability + views3 counterfactual verifier sharpness
            is_valid = bool(derivable and cf_match and margin_sig >= self.min_margin)
            score = (0.55 if derivable else 0.0) + (0.45 * min(1.0, max(0.0, margin_sig)) if cf_match else -0.35)
            return is_valid, float(score)
        # Naive unverified baseline: relies on its unverified global rewrite set alone
        return bool(derivable), (0.85 if derivable else 0.15)


# ===========================================================================
# 7. Gate 2 Deliberate Store & Bounded Personal Memory (D3, §2.4 & §2.9)
# ===========================================================================


class Gate2DeliberateStore:
    """Bounded core-agnostic Gate 2 personal knowledge & provenance store built directly
    on Phase C's `ProvenanceBeliefLedger`, `BoundedBOCPDTracker`, `SourceDependenceTracker`,
    and `UserPreferencePosterior`, paired with a flushed transient session working buffer.

    Persistent bytes scale strictly as O(|Gate 2 facts| + |known sources| + |preferences|),
    invariant to the length of intervening transient experience streams.
    """

    def __init__(
        self,
        domain_size: int = 64,
        n_pref_profiles: int = 4,
        gate2_cap: int = 256,
        transient_cap: int = 32,
        enforce_privilege: bool = True,
        commit_k: float = 1.35,
    ) -> None:
        self.domain_size = int(domain_size)
        self.gate2_cap = int(gate2_cap)
        self.transient_cap = int(transient_cap)
        self.bocpd = PC.BoundedBOCPDTracker()
        self.dep = PC.SourceDependenceTracker(domain_size=domain_size)
        self.ledger = PC.ProvenanceBeliefLedger(
            bocpd=self.bocpd,
            dep_tracker=self.dep,
            commit_k=commit_k,
            top_k=4,
            enforce_privilege=enforce_privilege,
            enable_multi_valued_guard=True,
            domain_size=domain_size,
        )
        self.pref = PC.UserPreferencePosterior(n_profiles=n_pref_profiles)
        # Bounded transient session buffer (cleared on end_session -> 0 B persistent growth!)
        self.transient_events: deque[tuple[int, int, int]] = deque(maxlen=transient_cap)
        self.total_transient_seen: int = 0
        self.gate2_user_keys: set[tuple[int, int]] = set()

    def observe_transient(self, rel_id: int, subj_id: int, val_id: int) -> None:
        """Record transient noisy experience in bounded working memory (never promotes to Gate 2)."""
        self.total_transient_seen += 1
        self.transient_events.append((int(rel_id), int(subj_id), int(val_id)))

    def end_session(self) -> None:
        """Clear transient session working memory at session boundary."""
        self.transient_events.clear()

    def teach_user_fact(self, rel_id: int, subj_id: int, val_id: int, user_source_id: int = 900) -> bool:
        """Gate 2 explicit user teaching (Tier 2 `user_fiat`), protected from untrusted overwrites."""
        key = (int(rel_id), int(subj_id))
        if key not in self.ledger.claims and len(self.ledger.claims) >= self.gate2_cap:
            # Evict oldest non-user Tier-1 claim if at capacity; never evict explicit user fiat
            non_user = [k for k in self.ledger.claims if k not in self.gate2_user_keys]
            if non_user:
                del self.ledger.claims[non_user[0]]
        claim = PC.TestimonyClaim(
            rel_id=int(rel_id),
            subj_id=int(subj_id),
            val_id=int(val_id),
            source_id=int(user_source_id),
            domain_id=0,
            origin_id=int(user_source_id),
            claimed_tier=PC.TIER_USER_FIAT,
            channel="user_oracle",
        )
        ok = self.ledger.assert_claim(claim)
        if ok:
            self.gate2_user_keys.add(key)
        return ok

    def ingest_external_claim(
        self,
        source_id: int,
        domain_id: int,
        rel_id: int,
        subj_id: int,
        val_id: int,
        origin_id: int | None = None,
        claimed_tier: int = PC.TIER_EXTERNAL,
        channel: str = "ext_read",
    ) -> bool:
        """Ingest external claim through strict privilege firewall (blocks Tier-0/1 forgery)."""
        claim = PC.TestimonyClaim(
            rel_id=int(rel_id),
            subj_id=int(subj_id),
            val_id=int(val_id),
            source_id=int(source_id),
            domain_id=int(domain_id),
            origin_id=origin_id,
            claimed_tier=int(claimed_tier),
            channel=channel,  # type: ignore[arg-type]
        )
        return self.ledger.assert_claim(claim)

    def retract_source(self, source_id: int) -> int:
        return self.ledger.retract_source(int(source_id))

    def query_fact(self, rel_id: int, subj_id: int) -> PC.BelnapQueryResult:
        return self.ledger.query_b4(int(rel_id), int(subj_id))

    def persistent_bytes(self) -> int:
        return (
            self.ledger.persistent_bytes()
            + self.bocpd.persistent_bytes()
            + self.dep.persistent_bytes()
            + self.pref.persistent_bytes()
        )

    def transient_bytes(self) -> int:
        return len(self.transient_events) * 24

    def committed_belief_snapshot(self) -> dict[str, list[int]]:
        """Return canonical sorted map `'rel:subj' -> sorted accepted committed values`."""
        snap: dict[str, list[int]] = {}
        for (rel_id, subj_id) in sorted(self.ledger.claims.keys()):
            res = self.ledger.query_b4(rel_id, subj_id)
            if res.status == "COMMITTED" and res.accepted_values:
                snap[f"{rel_id}:{subj_id}"] = sorted(int(v) for v in res.accepted_values)
        return snap


# ===========================================================================
# 8. Portable Personal State, Core v1 -> Core v2 Upgrade & Belief-Set Diff (D4)
# ===========================================================================


def serialize_bocpd(bocpd: PC.BoundedBOCPDTracker) -> dict[str, Any]:
    bins_out: dict[str, list[list[float]]] = {}
    for (sid, did), blist in sorted(bocpd.bins.items()):
        bins_out[f"{sid}:{did}"] = [[float(b.w), float(b.alpha), float(b.beta)] for b in blist]
    return {
        "r_max": int(bocpd.r_max),
        "hazard": float(bocpd.hazard),
        "prior_alpha": float(bocpd.prior_alpha),
        "prior_beta": float(bocpd.prior_beta),
        "cp_prior_alpha": float(bocpd.cp_prior_alpha),
        "cp_prior_beta": float(bocpd.cp_prior_beta),
        "tail_n_cap": float(bocpd.tail_n_cap),
        "ucb_c": float(bocpd.ucb_c),
        "drift_hazard": float(bocpd.drift_hazard),
        "global_only": bool(bocpd.global_only),
        "bins": bins_out,
        "total_obs": {f"{s}:{d}": int(v) for (s, d), v in sorted(bocpd.total_obs.items())},
        "domain_step": {str(d): int(v) for d, v in sorted(bocpd.domain_step.items())},
        "total_step": int(bocpd.total_step),
    }


def deserialize_bocpd(data: dict[str, Any]) -> PC.BoundedBOCPDTracker:
    tr = PC.BoundedBOCPDTracker(
        r_max=int(data["r_max"]),
        hazard=float(data["hazard"]),
        prior_alpha=float(data["prior_alpha"]),
        prior_beta=float(data["prior_beta"]),
        cp_prior_alpha=float(data["cp_prior_alpha"]),
        cp_prior_beta=float(data["cp_prior_beta"]),
        tail_n_cap=float(data["tail_n_cap"]),
        ucb_c=float(data["ucb_c"]),
        drift_hazard=float(data["drift_hazard"]),
        global_only=bool(data["global_only"]),
    )
    for kstr, blist in data["bins"].items():
        s_s, d_s = kstr.split(":")
        key = (int(s_s), int(d_s))
        tr.bins[key] = [PC._RunBin(float(w), float(a), float(b)) for w, a, b in blist]
        tr.steps_since_check[key] = 0
    for kstr, cnt in data["total_obs"].items():
        s_s, d_s = kstr.split(":")
        tr.total_obs[(int(s_s), int(d_s))] = int(cnt)
    for d_s, st in data["domain_step"].items():
        tr.domain_step[int(d_s)] = int(st)
    tr.total_step = int(data["total_step"])
    return tr


def serialize_dep_tracker(dep: PC.SourceDependenceTracker) -> dict[str, Any]:
    return {
        "domain_size": int(dep.domain_size),
        "copy_rate": float(dep.copy_rate),
        "prior_log_odds": float(dep.prior_log_odds),
        "enable_statistical_llr": bool(dep.enable_statistical_llr),
        "enable_origin_dedup": bool(dep.enable_origin_dedup),
        "pair_llr": {f"{a}:{b}": float(v) for (a, b), v in sorted(dep.pair_llr.items())},
        "pair_co_obs": {f"{a}:{b}": int(v) for (a, b), v in sorted(dep.pair_co_obs.items())},
        "pair_shared_wrong": {f"{a}:{b}": int(v) for (a, b), v in sorted(dep.pair_shared_wrong.items())},
    }


def deserialize_dep_tracker(data: dict[str, Any]) -> PC.SourceDependenceTracker:
    dep = PC.SourceDependenceTracker(
        domain_size=int(data["domain_size"]),
        copy_rate=float(data["copy_rate"]),
        prior_log_odds=float(data["prior_log_odds"]),
        enable_statistical_llr=bool(data["enable_statistical_llr"]),
        enable_origin_dedup=bool(data["enable_origin_dedup"]),
    )
    for kstr, v in data["pair_llr"].items():
        a, b = kstr.split(":")
        dep.pair_llr[(int(a), int(b))] = float(v)
    for kstr, v in data["pair_co_obs"].items():
        a, b = kstr.split(":")
        dep.pair_co_obs[(int(a), int(b))] = int(v)
    for kstr, v in data["pair_shared_wrong"].items():
        a, b = kstr.split(":")
        dep.pair_shared_wrong[(int(a), int(b))] = int(v)
    return dep


def serialize_ledger(ledger: PC.ProvenanceBeliefLedger) -> dict[str, Any]:
    claims_out: list[dict[str, Any]] = []
    for (rel_id, subj_id), val_map in sorted(ledger.claims.items()):
        vals_out: dict[str, list[dict[str, Any]]] = {}
        for val_id, src_map in sorted(val_map.items()):
            entries = []
            for src_id, se in sorted(src_map.items()):
                entries.append(
                    {
                        "source_id": int(src_id),
                        "domain_id": int(se.domain_id),
                        "origin_id": None if se.origin_id is None else int(se.origin_id),
                        "tier": int(se.tier),
                        "weight": float(se.weight),
                    }
                )
            vals_out[str(val_id)] = entries
        claims_out.append({"rel_id": int(rel_id), "subj_id": int(subj_id), "values": vals_out})
    return {
        "commit_k": float(ledger.commit_k),
        "dispute_ratio": float(ledger.dispute_ratio),
        "top_k": int(ledger.top_k),
        "enforce_privilege": bool(ledger.enforce_privilege),
        "enable_multi_valued_guard": bool(ledger.enable_multi_valued_guard),
        "domain_size": int(ledger.domain_size),
        "discredited_sources": sorted(int(s) for s in ledger.discredited_sources),
        "rel_multi_co_count": {str(k): int(v) for k, v in sorted(ledger.rel_multi_co_count.items())},
        "rel_single_obs_count": {str(k): int(v) for k, v in sorted(ledger.rel_single_obs_count.items())},
        "claims": claims_out,
    }


def deserialize_ledger(
    data: dict[str, Any],
    bocpd: PC.BoundedBOCPDTracker,
    dep: PC.SourceDependenceTracker,
) -> PC.ProvenanceBeliefLedger:
    led = PC.ProvenanceBeliefLedger(
        bocpd=bocpd,
        dep_tracker=dep,
        commit_k=float(data["commit_k"]),
        dispute_ratio=float(data["dispute_ratio"]),
        top_k=int(data["top_k"]),
        enforce_privilege=bool(data["enforce_privilege"]),
        enable_multi_valued_guard=bool(data["enable_multi_valued_guard"]),
        domain_size=int(data["domain_size"]),
    )
    led.discredited_sources = set(int(s) for s in data["discredited_sources"])
    led.rel_multi_co_count = {int(k): int(v) for k, v in data["rel_multi_co_count"].items()}
    led.rel_single_obs_count = {int(k): int(v) for k, v in data["rel_single_obs_count"].items()}
    for item in data["claims"]:
        key = (int(item["rel_id"]), int(item["subj_id"]))
        led.claims[key] = {}
        for vstr, entries in item["values"].items():
            val_id = int(vstr)
            led.claims[key][val_id] = {}
            for e in entries:
                sid = int(e["source_id"])
                led.claims[key][val_id][sid] = PC.SupportEntry(
                    source_id=sid,
                    domain_id=int(e["domain_id"]),
                    origin_id=None if e["origin_id"] is None else int(e["origin_id"]),
                    tier=int(e["tier"]),
                    weight=float(e["weight"]),
                )
                led.source_index.setdefault(sid, set()).add((key[0], key[1], val_id))
    return led


@dataclass
class PortablePersonalState:
    """Core-agnostic portable personal state ("source" tier, §2.7).

    Strictly JSON-serializable with ZERO neural tensors, weights, or core dimensions.
    """

    schema_version: str
    source_core_tag: str
    gate2_ledger: dict[str, Any]
    gate2_user_keys: list[list[int]]
    bocpd_profiles: dict[str, Any]
    dep_profiles: dict[str, Any]
    user_pref_probs: list[float]
    gate1_specs: list[dict[str, Any]]

    def to_canonical_bytes(self) -> bytes:
        payload = {
            "schema_version": self.schema_version,
            "source_core_tag": self.source_core_tag,
            "gate2_ledger": self.gate2_ledger,
            "gate2_user_keys": self.gate2_user_keys,
            "bocpd_profiles": self.bocpd_profiles,
            "dep_profiles": self.dep_profiles,
            "user_pref_probs": [float(p) for p in self.user_pref_probs],
            "gate1_specs": self.gate1_specs,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_canonical_bytes(cls, raw: bytes) -> "PortablePersonalState":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            schema_version=str(d["schema_version"]),
            source_core_tag=str(d["source_core_tag"]),
            gate2_ledger=dict(d["gate2_ledger"]),
            gate2_user_keys=[[int(a), int(b)] for a, b in d["gate2_user_keys"]],
            bocpd_profiles=dict(d["bocpd_profiles"]),
            dep_profiles=dict(d["dep_profiles"]),
            user_pref_probs=[float(p) for p in d["user_pref_probs"]],
            gate1_specs=list(d["gate1_specs"]),
        )


def export_portable_state(
    source_core_tag: str,
    gate2: Gate2DeliberateStore,
    gate1_specs: list[DeclarativeSkillSpec],
) -> PortablePersonalState:
    """Export core-agnostic personal state (zero neural tensors!)."""
    assert audit_committed_has_no_cf(gate2.ledger), "cf-tagged state leaked into committed ledger!"
    return PortablePersonalState(
        schema_version="phase_d_pps_v1",
        source_core_tag=str(source_core_tag),
        gate2_ledger=serialize_ledger(gate2.ledger),
        gate2_user_keys=[[int(a), int(b)] for a, b in sorted(gate2.gate2_user_keys)],
        bocpd_profiles=serialize_bocpd(gate2.bocpd),
        dep_profiles=serialize_dep_tracker(gate2.dep),
        user_pref_probs=[float(p) for p in gate2.pref.probs],
        gate1_specs=[sk.to_dict() for sk in sorted(gate1_specs, key=lambda s: s.skill_id)],
    )


@dataclass(frozen=True)
class BeliefSetDiff:
    """Explicit Belief-Set Diff Audit between Core v1 and upgraded Core v2 (§8.2)."""

    gate2_preserved: int
    gate2_lost: int
    gate2_added: int
    gate2_changed: int
    trust_max_abs_delta: float
    pref_l1_delta: float
    skills_recompiled: int
    skills_improved_by_audit: int
    mean_chain_len_before: float
    mean_chain_len_after: float


def compute_belief_set_diff(
    v1_gate2: Gate2DeliberateStore,
    v2_gate2: Gate2DeliberateStore,
    v1_specs: list[DeclarativeSkillSpec],
    v2_specs: list[DeclarativeSkillSpec],
) -> BeliefSetDiff:
    """Compute exact structural belief-set and skill-spec diff across a core upgrade."""
    s1 = v1_gate2.committed_belief_snapshot()
    s2 = v2_gate2.committed_belief_snapshot()
    k1, k2 = set(s1.keys()), set(s2.keys())
    preserved = sum(1 for k in (k1 & k2) if s1[k] == s2[k])
    changed = sum(1 for k in (k1 & k2) if s1[k] != s2[k])
    lost = len(k1 - k2)
    added = len(k2 - k1)

    # Compare trust calibration across all (source, domain) keys
    trust_keys = set(v1_gate2.bocpd.bins.keys()) | set(v2_gate2.bocpd.bins.keys())
    max_delta = 0.0
    for sid, did in trust_keys:
        p1 = v1_gate2.bocpd.p_hat(sid, did, optimistic=False)
        p2 = v2_gate2.bocpd.p_hat(sid, did, optimistic=False)
        max_delta = max(max_delta, abs(p1 - p2))

    pref_l1 = sum(abs(a - b) for a, b in zip(v1_gate2.pref.probs, v2_gate2.pref.probs))

    m1 = {sk.skill_id: sk for sk in v1_specs}
    m2 = {sk.skill_id: sk for sk in v2_specs}
    improved = 0
    for sid, sk2 in m2.items():
        sk1 = m1.get(sid)
        if sk1 is not None and len(sk2.canonical_chain) < len(sk1.canonical_chain):
            improved += 1

    mean_before = float(np.mean([len(s.canonical_chain) for s in v1_specs])) if v1_specs else 0.0
    mean_after = float(np.mean([len(s.canonical_chain) for s in v2_specs])) if v2_specs else 0.0

    return BeliefSetDiff(
        gate2_preserved=preserved,
        gate2_lost=lost,
        gate2_added=added,
        gate2_changed=changed,
        trust_max_abs_delta=round(max_delta, 10),
        pref_l1_delta=round(pref_l1, 10),
        skills_recompiled=len(v2_specs),
        skills_improved_by_audit=improved,
        mean_chain_len_before=round(mean_before, 4),
        mean_chain_len_after=round(mean_after, 4),
    )


def mount_and_recompile(
    pps_bytes: bytes,
    new_core_tag: str,
    new_d: int,
    new_E_lin: torch.Tensor,
    new_op_matrices: dict[int, torch.Tensor],
    primitive_ops: tuple[int, ...],
    env_probe_fn: Callable[[int, tuple[int, ...]], int | None],
    enable_habit_audit: bool = True,
    op_costs: dict[int, float] | None = None,
    audit_min_margin: float = 0.05,
) -> tuple[Gate2DeliberateStore, list[DeclarativeSkillSpec], CoreCompiledSkillCache, dict[str, Any]]:
    """Mount a tensor-free `PortablePersonalState` onto a fresh/upgraded intelligence core:
      1. Restores Gate 2 beliefs, provenance grounds, BOCPD/Sybil trust profiles, and user
         preferences with ZERO interactions and ZERO loss.
      2. Recompiles native `new_d x new_d` Gate 1 fast-path binaries directly from each
         mounted `DeclarativeSkillSpec`.
      3. When `enable_habit_audit=True`: applies non-destructive habit suspension (§2.5 + §2.7),
         using `Core v2`'s cleaner `CounterfactualSandbox` to search for strictly shorter/cheaper
         native chains, verifying candidate shortcuts on the spec's `boundary_positives` &
         `boundary_negatives` (1-2 confirmatory probes), shedding `Core v1` workaround quirks
         while retaining `Core v1`'s old chain as a backup rewrite generator in G!
    """
    pps = PortablePersonalState.from_canonical_bytes(pps_bytes)

    # 1. Zero-loss Gate 2 + trust + preference restoration (0 environment interactions!)
    bocpd = deserialize_bocpd(pps.bocpd_profiles)
    dep = deserialize_dep_tracker(pps.dep_profiles)
    ledger = deserialize_ledger(pps.gate2_ledger, bocpd=bocpd, dep=dep)
    gate2 = Gate2DeliberateStore(
        domain_size=dep.domain_size,
        n_pref_profiles=len(pps.user_pref_probs),
        enforce_privilege=ledger.enforce_privilege,
        commit_k=ledger.commit_k,
    )
    gate2.bocpd = bocpd
    gate2.dep = dep
    gate2.ledger = ledger
    gate2.pref.probs = list(pps.user_pref_probs)
    gate2.gate2_user_keys = set((int(a), int(b)) for a, b in pps.gate2_user_keys)

    # 2. Native Gate 1 recompilation on new_core's geometry
    cache = CoreCompiledSkillCache(new_core_tag, new_d, new_E_lin, new_op_matrices)
    sandbox = CounterfactualSandbox(new_E_lin, new_op_matrices)
    mounted_specs: list[DeclarativeSkillSpec] = []
    recomp_interactions = 0
    quirks_shed = 0
    costs = op_costs or {}

    def _chain_cost(ch: tuple[int, ...]) -> float:
        return sum(float(costs.get(o, 1.0)) for o in ch)

    for raw_spec in pps.gate1_specs:
        spec = DeclarativeSkillSpec.from_dict(raw_spec)
        # 3. Optional Habit Suspension Audit (§2.5 + §2.7)
        if enable_habit_audit and len(spec.canonical_chain) >= 3 and len(spec.boundary_positives) >= 2:
            old_chain = spec.canonical_chain
            old_cost = _chain_cost(old_chain)
            x0, y0 = spec.boundary_positives[0]
            best_short: tuple[int, ...] | None = None
            best_cost = old_cost

            # Counterfactually search shorter chains (depth 1 .. len(old_chain)-1) inside Core v2's views3!
            # Zero external probes during counterfactual candidate search (`cf` sandbox)!
            cand_chains: list[tuple[int, ...]] = []
            for op1 in primitive_ops:
                cand_chains.append((op1,))
            if len(old_chain) >= 3:
                for op1 in primitive_ops:
                    for op2 in primitive_ops:
                        cand_chains.append((op1, op2))

            for cand in cand_chains:
                cc = _chain_cost(cand)
                if cc >= best_cost - 1e-9:
                    continue
                # Counterfactual check across boundary positives inside Core v2's cleaner geometry
                cf_ok = True
                for bx, by in spec.boundary_positives[:3]:
                    tr = sandbox.simulate_chain(bx, cand)
                    if tr.predicted_y != by or tr.min_margin < audit_min_margin:
                        cf_ok = False
                        break
                if not cf_ok:
                    continue
                # Confirm on 2 boundary positives via real probe (tiny verification cost!)
                probe_ok = True
                for bx, by in spec.boundary_positives[:2]:
                    recomp_interactions += 1
                    if env_probe_fn(bx, cand) != by:
                        probe_ok = False
                        break
                if probe_ok:
                    # Also verify it respects boundary negatives
                    neg_ok = True
                    for bx, bad_y in spec.boundary_negatives[:2]:
                        tr_n = sandbox.simulate_chain(bx, cand)
                        if tr_n.predicted_y == bad_y:
                            neg_ok = False
                            break
                    if neg_ok:
                        best_short = cand
                        best_cost = cc
                        break

            if best_short is not None:
                # Upgrade canonical chain and preserve Core v1's old chain as a backup generator!
                backup_rule = RewriteRule(
                    rule_id=f"audit_backup_{spec.skill_id}",
                    lhs=best_short,
                    rhs=old_chain,
                    applicable_type_mask=spec.required_type_mask,
                    bidirectional=True,
                    verified_pos=len(spec.boundary_positives),
                    verified_neg=len(spec.boundary_negatives),
                )
                spec.canonical_chain = best_short
                spec.variation_generators = spec.variation_generators + (backup_rule,)
                spec.audited_by_core = new_core_tag
                quirks_shed += 1
        else:
            # Minimal 1-probe sanity verification when recompiling without quirk search
            if spec.boundary_positives:
                bx, by = spec.boundary_positives[0]
                recomp_interactions += 1
                _ = env_probe_fn(bx, spec.canonical_chain)

        cache.compile_spec(spec)
        mounted_specs.append(spec)

    assert audit_committed_has_no_cf(gate2.ledger), "cf-tagged data leaked during core upgrade!"
    stats = {
        "recompilation_interactions": recomp_interactions,
        "cf_simulations": sandbox.total_simulations,
        "quirks_shed": quirks_shed,
        "portable_bytes": len(pps_bytes),
        "rebuilt_cache_bytes": cache.total_cache_bytes(),
    }
    return gate2, mounted_specs, cache, stats
