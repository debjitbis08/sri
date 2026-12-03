"""Contact-Gated Local Structural Causal Models, `V1`/`V2` Discovery & Initial-State Abduction (`scm.py`).

Implements §2.2 of `docs/phase-i2-design.md` (inspired by Pearl 2009; Bareinboim et al. 2022;
Seitzer et al. 2021; Sontakke et al. 2021):
  1. Contact-Conditioned Local SCM `G_c(m)` (`Contact(u, v)` exposure positivity).
  2. `ConceptInventor` (`V1` depth-2 combinator predicates + unified `"attr_local"`/`"attr_locals"`
     + spatial & non-spatial `ExistsAttachedWithTag` + `eval_v1_predicate`).
  3. Two-Stage `CausalLatentSCM` (`V2`):
       - Stage 2a: Observational provisional hypothesis screening across invariant target-class
         strata `c = ClassSig(v)` and held-witness strata `w = HeldSig(u)`.
       - Stage 2b: Seeded block-randomized (`block_size = 2`), delay- and probe-count-matched
         `do(A_set=1)` vs. `do(A_set=0)` confirmation (`<= 1` trial/episode, matched round-trip
         window `Delta t*`, all-outcome stratum overlap `n_treat, n_ctrl >= 3`, exact one-sided
         Beta-Binomial `ln BF_+0 >= 2.50`, `tau_do >= 0.60`, `p_treat >= 0.80`, `p_ctrl <= 0.20`).
       - `DiagnosticTestSplit` (1-step PSR probe + repair flip) & `LatentCausalMotif` transfer
         coordinated with `TransportEngine`.
       - Ablation switch `use_l2_setter_confirm = False` (`no_l2_setter_confirm_ablation`)
         falling back to observational prefix `SetterSplit`.
  4. Deterministic Structural Transition Equations `M_hat = (f_Z, f_S)` & Exact `2^{L_act}`
     Initial-State Posterior Abduction `P_hat(Z_0 = z_0 | tau)` with strict deterministic
     non-episodic abstention gate (exogenous `U = (S_0, Z_0)` vs. endogenous `(S_{1:T}, Z_{1:T})`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
import random
from typing import Any, Literal, Protocol

import numpy as np

from src.general_core.types import (
    ActionCall,
    derived_rel_adj_neg,
    derived_rel_adj_pos,
    derived_rel_same_coord,
    is_derived_rel,
)
from .role_aligner import (
    ATTR_ROLE_MUTABLE_STATE,
    ATTR_ROLE_STATIC_TAG,
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_ATTACH_DEL,
    OP_ROLE_EGO_TURN,
    OP_ROLE_GRAPH_MOVE,
    OP_ROLE_HELD_MUTATOR,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    OP_ROLE_UNKNOWN,
    REL_ROLE_ATTACHMENT_DEG1,
    REL_ROLE_SPATIAL_ADJ,
    RoleAligner,
    StreamSymbolTable,
    VIRTUAL_PRES_ATTACH_REL,
)
from .substrate import (
    BeliefSlotState,
    MAX_LATENT_SLOTS,
    MAX_PRED_SLOTS,
    OperatorSlot,
    PhaseI2Substrate,
)
from .transport import (
    LOCUS_OP_PRECOND_SET,
    LOCUS_OP_SIDE_EFFECT,
    LOCUS_PRIOR_P0,
    LOCUS_SETTER_BINDING,
    LOCUS_WITNESS_CHANNEL,
    TransportEngine,
)

LAMBDA_PRED = 0.5
DELTA_MDL_PROMOTE_NATS = 2.5
V1_FAILED_MAX_MDL_NATS = 1.0
PRECOND_BCE_TRIGGER = 0.35
# V2 discovery also starts when V1 leaves at least this fraction of a mode's outcome entropy unexplained,
# so rare successes among many failures (low absolute BCE) cannot hide a necessary hidden condition.
V2_UNEXPLAINED_ENTROPY_FRAC = 0.5
V2_MIN_NEG_FOR_RELATIVE_TRIGGER = 3
LOG_BF_OBS_THRESHOLD = 3.0
LOG_BF_PLUS0_CONFIRM_THRESH = 2.50
MIN_STRATUM_OVERLAP_TRIALS = 3
CONFIRM_MIN_TAU_DO = 0.60
CONFIRM_MIN_P_TREAT = 0.80
CONFIRM_MAX_P_CTRL = 0.20
MAX_PROVISIONAL_CANDS = 4
MAX_ACTIVE_LATENTS_ABDUCTION = 4
ABDUCTION_EPS_LAP = 0.02


# =============================================================================
# Exact Beta-Binomial Bayes Factors (`two-sided BF_10` & `one-sided BF_+0`)
# =============================================================================


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e30
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


def beta_binomial_log_bf10(k1: int, n1: int, k0: int, n0: int) -> float:
    """Exact two-sided Beta(1,1)-Binomial marginal likelihood ratio ln(P(D|M_split)/P(D|M_pooled))."""
    if n1 <= 0 or n0 <= 0:
        return 0.0
    log_m1 = _log_beta(k1 + 1.0, n1 - k1 + 1.0) + _log_beta(k0 + 1.0, n0 - k0 + 1.0)
    log_m0 = _log_beta(k1 + k0 + 1.0, (n1 + n0) - (k1 + k0) + 1.0)
    return float(log_m1 - log_m0)


def beta_binomial_log_bf_plus0(k1: int, n1: int, k0: int, n0: int) -> float:
    """Exact closed-form one-sided Beta-Binomial Bayes factor `ln BF_+0 = ln(L_+ / L_0)` (§2.2.2.4).

    Tests H_0: p_treat = p_ctrl = p ~ Beta(1, 1) against H_1^+: 0 <= p_ctrl < p_treat <= 1
    with uniform prior density f(p_0, p_1) = 2 * I[0 <= p_0 < p_1 <= 1] on the upper simplex.
    Exact value for `3/3` vs. `0/3`: BF_+0 = 69/4 = 17.25, ln BF_+0 = 2.847812...
    """
    if n1 <= 0 or n0 <= 0:
        return 0.0
    a0 = k0 + 1
    b0 = n0 - k0 + 1
    a1 = k1 + 1
    b1 = n1 - k1 + 1
    m = a0 + b0 - 1  # = n0 + 1

    log_l0 = _log_beta(float(k1 + k0 + 1), float((n1 + n0) - (k1 + k0) + 1))

    # L_+ = 2 * B(a0, b0) * sum_{j=a0}^{m} C(m, j) * B(a1 + j, b1 + m - j)
    log_terms: list[float] = []
    for j in range(a0, m + 1):
        lt = _log_comb(m, j) + _log_beta(float(a1 + j), float(b1 + m - j))
        log_terms.append(lt)
    mx = max(log_terms)
    log_sum = mx + math.log(sum(math.exp(lt - mx) for lt in log_terms))
    log_l_plus = math.log(2.0) + _log_beta(float(a0), float(b0)) + log_sum
    return float(log_l_plus - log_l0)


def _bernoulli_group_nll(labels_by_group: dict[Any, list[int]], *, alpha: float = 0.15) -> float:
    nll = 0.0
    for ys in labels_by_group.values():
        n = len(ys)
        if n == 0:
            continue
        k = sum(ys)
        p = (k + alpha) / (n + 2.0 * alpha)
        p = max(1e-6, min(1.0 - 1e-6, p))
        nll -= k * math.log(p) + (n - k) * math.log(1.0 - p)
    return float(nll)


def v2_audit_triggered(witnesses: list[dict[str, Any]], residual_bce: float) -> bool:
    """Whether a mode's persistent conditional failure warrants V2 latent discovery.

    `residual_bce` is V1's residual per-witness NLL (nats). The absolute threshold alone depends on outcome
    prevalence: with 3 successes among 58 failures even a predictor that explains nothing scores ~0.2 nats.
    The relative test compares the residual with the unconditional outcome entropy of the same witnesses.
    """
    if residual_bce > PRECOND_BCE_TRIGGER:
        return True
    ys = [int(w["y"]) for w in witnesses]
    n_pos = sum(ys)
    n_neg = len(ys) - n_pos
    if n_pos < 2 or n_neg < V2_MIN_NEG_FOR_RELATIVE_TRIGGER:
        return False
    h0 = _bernoulli_group_nll({0: ys}, alpha=0.15) / float(len(ys))
    return h0 > 0.0 and residual_bce >= V2_UNEXPLAINED_ENTROPY_FRAC * h0


# =============================================================================
# Mechanism `V1` — Contact-Gated Composite Relational Predicate Invention
# =============================================================================


@dataclass
class RolePredicateSpec:
    """Role-lifted invented composite predicate persisting across stream scopes."""

    pred_slot: int
    kind: Literal["ComposeRel", "WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag"]
    name: str
    role_args: tuple[str, ...]
    cost_bits: float
    delta_mdl: float
    origin_scope: int
    trigger_op_role: str
    scope_bindings: dict[int, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pred_slot": int(self.pred_slot),
            "kind": self.kind,
            "name": self.name,
            "role_args": list(self.role_args),
            "cost_bits": float(self.cost_bits),
            "delta_mdl": round(float(self.delta_mdl), 4),
            "origin_scope": int(self.origin_scope),
            "trigger_op_role": self.trigger_op_role,
            "scope_bindings": {str(k): v for k, v in self.scope_bindings.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RolePredicateSpec":
        return cls(
            pred_slot=int(d["pred_slot"]),
            kind=d["kind"],
            name=str(d["name"]),
            role_args=tuple(str(x) for x in d["role_args"]),
            cost_bits=float(d["cost_bits"]),
            delta_mdl=float(d["delta_mdl"]),
            origin_scope=int(d["origin_scope"]),
            trigger_op_role=str(d.get("trigger_op_role", "UNKNOWN")),
            scope_bindings={int(k): dict(v) for k, v in d.get("scope_bindings", {}).items()},
        )


class PredicateStateAccessor(Protocol):
    """Read-only state protocol shared by snapshot auditing (`V1`), `_SimState` (`WA*`), and VM."""

    @property
    def entities(self) -> tuple[int, ...]: ...
    @property
    def focal_set(self) -> set[int]: ...
    @property
    def coord_fibers(self) -> tuple[int, ...]: ...
    def is_consumed(self, eid: int) -> bool: ...
    def get_disc(self, eid: int, raw_attr: int) -> int | None: ...
    def get_pres(self, eid: int, cf0: int) -> float: ...
    def has_base_edge(self, s: int, raw_rel: int, d: int) -> bool: ...
    def iter_out_neighbors(self, s: int, raw_rel: int, *, include_coord: bool = False) -> list[int]: ...
    def has_edge_any(self, s: int, raw_rel: int, d: int) -> bool: ...
    def is_aligned_clear_behind(self, u: int, v: int, cf0: int, dir_spec: Any, solid_sig: tuple[int, int] | None) -> bool: ...


class _SnapshotPredicateAccessor:
    """Adapter exposing a recorded witness dict (`snap`) through `PredicateStateAccessor`."""

    __slots__ = ("_snap", "_entities", "_focal_set", "_coord_fibers", "_disc", "_pres", "_base_edges", "_coord_adj")

    def __init__(self, snap: dict[str, Any]) -> None:
        self._snap = snap
        self._entities: tuple[int, ...] = snap["entities"]
        self._focal_set: set[int] = set(snap["focal_entities"])
        self._coord_fibers: tuple[int, ...] = snap["coord_fibers"]
        self._disc: dict[int, dict[int, int]] = snap["disc"]
        self._pres: dict[int, dict[int, float]] = snap["pres"]
        self._base_edges: frozenset[tuple[int, int, int]] = snap["base_edges"]
        self._coord_adj: frozenset[tuple[int, int, int]] = snap["coord_adj_edges"]

    @property
    def entities(self) -> tuple[int, ...]:
        return self._entities

    @property
    def focal_set(self) -> set[int]:
        return self._focal_set

    @property
    def coord_fibers(self) -> tuple[int, ...]:
        return self._coord_fibers

    def is_consumed(self, eid: int) -> bool:
        return False

    def get_disc(self, eid: int, raw_attr: int) -> int | None:
        return self._disc.get(eid, {}).get(raw_attr)

    def get_pres(self, eid: int, cf0: int) -> float:
        return self._pres.get(eid, {}).get(cf0, 0.0)

    def has_base_edge(self, s: int, raw_rel: int, d: int) -> bool:
        return (s, raw_rel, d) in self._base_edges

    def iter_out_neighbors(self, s: int, raw_rel: int, *, include_coord: bool = False) -> list[int]:
        edges = (self._base_edges | self._coord_adj) if include_coord else self._base_edges
        return [d for es, r, d in edges if es == s and r == raw_rel]

    def has_edge_any(self, s: int, raw_rel: int, d: int) -> bool:
        return (s, raw_rel, d) in self._base_edges or (s, raw_rel, d) in self._coord_adj

    def is_aligned_clear_behind(
        self, u: int, v: int, cf0: int, dir_spec: Any, solid_sig: tuple[int, int] | None
    ) -> bool:
        def _is_solid(w: int) -> bool:
            if w == u or w == v or self.get_pres(w, cf0) < 0.5:
                return False
            if solid_sig is None:
                return True
            raw_a, raw_v = solid_sig
            return self.get_disc(w, raw_a) == raw_v

        if dir_spec == "ALIGNED":
            step_rels = []
            for s, r, d in self._coord_adj:
                if s == u and d == v and r != derived_rel_same_coord(0) and is_derived_rel(r):
                    rem = (-10_000 - r) % 100
                    if rem >= 10 and ((rem - 10) % 4) in (0, 1):
                        step_rels.append(r)
            if not step_rels:
                return False
            for r_dir in step_rels:
                if not any(s == v and r == r_dir and _is_solid(w) for s, r, w in self._coord_adj):
                    return True
            return False
        r_dir = int(dir_spec)
        return not any(s == v and r == r_dir and _is_solid(w) for s, r, w in self._coord_adj)


def eval_v1_predicate(
    binding: dict[str, Any],
    acc: PredicateStateAccessor,
    scope: StreamSymbolTable,
    u: int,
    v: int | None,
) -> bool:
    """Single shared typed `V1` predicate AST interpreter (used across SCM, Planner, and Constructor VM)."""
    kind = binding["kind"]
    if kind == "WitnessAttrMatch":
        if v is None:
            return False
        al_list = [binding["attach_local"]] if "attach_local" in binding else list(binding.get("attach_locals", ()))
        atl_list = [binding["attr_local"]] if "attr_local" in binding else list(binding.get("attr_locals", ()))
        focal_set = acc.focal_set
        for atl in atl_list:
            raw_a = scope.raw_attr_for_local(atl)
            if raw_a is None:
                continue
            v_val = acc.get_disc(v, raw_a)
            if v_val is None:
                continue
            for al in al_list:
                if al == VIRTUAL_PRES_ATTACH_REL:
                    if not acc.coord_fibers:
                        continue
                    cf0 = acc.coord_fibers[0]
                    for w in acc.entities:
                        if w == u or w == v or w in focal_set or acc.is_consumed(w):
                            continue
                        if acc.get_pres(w, cf0) < 0.5 and acc.get_disc(w, raw_a) == v_val:
                            return True
                else:
                    raw_r = scope.raw_rel_for_local(al)
                    if raw_r is None:
                        continue
                    for w in acc.iter_out_neighbors(u, raw_r, include_coord=False):
                        if w != u and w != v and acc.get_disc(w, raw_a) == v_val:
                            return True
        return False

    if kind == "NegatedRoleNeighbor":
        if v is None or not acc.coord_fibers:
            return False
        return acc.is_aligned_clear_behind(
            u, v, acc.coord_fibers[0], binding.get("dir_spec", "ALIGNED"), binding.get("solid_sig")
        )

    if kind == "ExistsAttachedWithTag":
        al_list = [binding["attach_local"]] if "attach_local" in binding else list(binding.get("attach_locals", ()))
        atl_list = [binding["attr_local"]] if "attr_local" in binding else list(binding.get("attr_locals", ()))
        target_lv = binding["val_local"]
        focal_set = acc.focal_set
        for atl in atl_list:
            raw_a = scope.raw_attr_for_local(atl)
            if raw_a is None:
                continue
            for al in al_list:
                if al == VIRTUAL_PRES_ATTACH_REL:
                    if not acc.coord_fibers:
                        continue
                    cf0 = acc.coord_fibers[0]
                    for w in acc.entities:
                        if w == u or w == v or w in focal_set or acc.is_consumed(w):
                            continue
                        if acc.get_pres(w, cf0) < 0.5:
                            rv = acc.get_disc(w, raw_a)
                            if rv is not None and scope.val_to_local.get(atl, {}).get(int(rv), -1) == target_lv:
                                return True
                else:
                    raw_r = scope.raw_rel_for_local(al)
                    if raw_r is None:
                        continue
                    for w in acc.iter_out_neighbors(u, raw_r, include_coord=False):
                        if w != u and w != v:
                            rv = acc.get_disc(w, raw_a)
                            if rv is not None and scope.val_to_local.get(atl, {}).get(int(rv), -1) == target_lv:
                                return True
        return False

    if kind == "ComposeRel":
        if v is None or "r1_raw" not in binding or "r2_raw" not in binding:
            return False
        r1 = binding["r1_raw"]
        r2 = binding["r2_raw"]
        t2 = bool(binding.get("transpose_r2", False))
        mids = acc.iter_out_neighbors(u, r1, include_coord=True)
        for w in mids:
            if t2:
                if acc.has_edge_any(v, r2, w):
                    return True
            else:
                if acc.has_edge_any(w, r2, v):
                    return True
        return False

    return False


def _eval_candidate_on_snapshot(
    cand: dict[str, Any],
    snap: dict[str, Any],
    scope: StreamSymbolTable,
    u: int,
    v: int | None,
) -> int:
    return 1 if eval_v1_predicate(cand, _SnapshotPredicateAccessor(snap), scope, u, v) else 0


class ConceptInventor:
    """Mechanism `V1` — Contact-gated MDL composite relational predicate inventor & role binder."""

    def __init__(self, *, enabled: bool = True, max_predicates: int = MAX_PRED_SLOTS) -> None:
        self.enabled = bool(enabled)
        self.max_predicates = int(max_predicates)
        self.specs: dict[int, RolePredicateSpec] = {}
        self.stats: dict[str, int] = {
            "audits": 0,
            "candidates_scored": 0,
            "promoted": 0,
            "zero_shot_bindings": 0,
        }

    def _next_slot(self) -> int:
        for i in range(self.max_predicates):
            if i not in self.specs:
                return i
        return -1

    def get_witness_attr_locals(self, scope_id: int) -> set[int]:
        """Unified helper returning ALL bound `WitnessAttrMatch` local attributes (both singular & plural keys!)."""
        out: set[int] = set()
        for sp in self.specs.values():
            if sp.kind != "WitnessAttrMatch":
                continue
            b = sp.scope_bindings.get(scope_id)
            if not b:
                continue
            if "attr_local" in b:
                out.add(int(b["attr_local"]))
            for atl in b.get("attr_locals", ()):
                out.add(int(atl))
        return out

    def bind_to_scope(
        self,
        scope: StreamSymbolTable,
        role_aligner: RoleAligner,
    ) -> list[int]:
        if not self.enabled or not self.specs:
            return []
        newly_bound: list[int] = []
        attach_rels = role_aligner.get_attachment_rels(scope)
        static_attrs = role_aligner.get_static_tag_attrs(scope)
        ego_attrs = set(role_aligner.get_ego_cyclic_attrs(scope))
        mutable_attrs = [a for a in role_aligner.get_mutable_attrs(scope) if a not in ego_attrs]

        for ps, spec in self.specs.items():
            if scope.scope_id in spec.scope_bindings:
                # Refresh zero-shot plural `attr_locals` bindings as new non-ego mutable attrs are observed
                b_ex = spec.scope_bindings[scope.scope_id]
                if spec.kind == "ExistsAttachedWithTag" and "attr_locals" in b_ex and "attr_local" not in b_ex:
                    if mutable_attrs and list(mutable_attrs) != list(b_ex["attr_locals"]):
                        b_ex["attr_locals"] = list(mutable_attrs)
                continue
            if spec.kind == "WitnessAttrMatch":
                if attach_rels and (static_attrs or mutable_attrs):
                    cand_attrs = static_attrs if static_attrs else mutable_attrs
                    spec.scope_bindings[scope.scope_id] = {
                        "kind": "WitnessAttrMatch",
                        "attach_locals": list(attach_rels),
                        "attr_locals": list(cand_attrs),
                    }
                    newly_bound.append(ps)
                    self.stats["zero_shot_bindings"] += 1
            elif spec.kind == "ExistsAttachedWithTag":
                if attach_rels:
                    orig_b = spec.scope_bindings.get(spec.origin_scope, {})
                    val_lv = int(orig_b.get("val_local", 1))
                    spec.scope_bindings[scope.scope_id] = {
                        "kind": "ExistsAttachedWithTag",
                        "attach_locals": list(attach_rels),
                        "attr_locals": list(mutable_attrs),
                        "val_local": val_lv,
                    }
                    newly_bound.append(ps)
                    self.stats["zero_shot_bindings"] += 1
            elif spec.kind == "NegatedRoleNeighbor":
                if scope.coord_dims:
                    spec.scope_bindings[scope.scope_id] = {
                        "kind": "NegatedRoleNeighbor",
                        "dir_spec": "ALIGNED",
                        "solid_sig": None,
                    }
                    newly_bound.append(ps)
                    self.stats["zero_shot_bindings"] += 1
            elif spec.kind == "ComposeRel":
                if len(spec.role_args) == 2 and all(r == REL_ROLE_SPATIAL_ADJ for r in spec.role_args):
                    if scope.coord_dims:
                        spec.scope_bindings[scope.scope_id] = {
                            "kind": "ComposeRel",
                            "spatial_two_step": True,
                        }
                        newly_bound.append(ps)
                        self.stats["zero_shot_bindings"] += 1
        return newly_bound

    def eval_spec_on_pair(
        self,
        spec: RolePredicateSpec,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
    ) -> bool:
        binding = spec.scope_bindings.get(scope.scope_id)
        if binding is None:
            return False
        snap = {
            "entities": slot_state.entities,
            "focal_entities": slot_state.focal_entities,
            "pres": slot_state.pres,
            "disc": slot_state.disc,
            "base_edges": slot_state.base_edges,
            "coord_adj_edges": slot_state.coord_adj_edges,
            "coord_fibers": slot_state.coord_fibers,
        }
        return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))

    def materialize_predicates(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        role_aligner: RoleAligner,
    ) -> frozenset[tuple[int, int, int]]:
        if not self.enabled or not self.specs:
            return frozenset()
        self.bind_to_scope(scope, role_aligner)
        active: list[tuple[int, int, int]] = []
        focal = slot_state.focal_entities[0] if slot_state.focal_entities else (slot_state.entities[0] if slot_state.entities else -1)
        if focal < 0:
            return frozenset()
        for ps, spec in self.specs.items():
            if scope.scope_id not in spec.scope_bindings:
                continue
            for v in slot_state.entities:
                if v == focal:
                    continue
                if self.eval_spec_on_pair(spec, slot_state, scope, focal, v):
                    active.append((focal, ps, v))
        return frozenset(active)

    def _enumerate_candidates(
        self,
        scope: StreamSymbolTable,
        role_aligner: RoleAligner,
        witnesses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        attach_rels = list(role_aligner.get_attachment_rels(scope))
        if not attach_rels:
            for w in witnesses:
                u = w["u"]
                for s, raw_r, _d in w["base_edges"]:
                    if s == u:
                        lr = scope.rel_to_local.get(raw_r)
                        if lr is not None and lr not in attach_rels:
                            attach_rels.append(lr)
            if scope.uses_pres_attach and VIRTUAL_PRES_ATTACH_REL not in attach_rels:
                attach_rels.append(VIRTUAL_PRES_ATTACH_REL)

        attr_locals = sorted(set(role_aligner.get_static_tag_attrs(scope)) | set(role_aligner.get_mutable_attrs(scope)))
        if not attr_locals:
            attr_locals = sorted(scope.attr_to_local.values())

        # 1. WitnessAttrMatch(r_attach, attr_role)
        for al in attach_rels:
            for atl in attr_locals:
                cands.append(
                    {
                        "kind": "WitnessAttrMatch",
                        "attach_local": al,
                        "attr_local": atl,
                        "cost_bits": 3.5,
                        "role_args": (REL_ROLE_ATTACHMENT_DEG1, ATTR_ROLE_STATIC_TAG),
                        "name": f"WitnessAttrMatch(attach={al},attr={atl})",
                    }
                )

        # 1b. ExistsAttachedWithTag(r_attach, attr, val) — enabled on BOTH non-spatial AND spatial scopes!
        if attach_rels:
            pos_attached_vals: set[tuple[int, int, int]] = set()
            for w in witnesses:
                if w["y"] != 1:
                    continue
                u_w = w["u"]
                v_w = w["v"]
                focal_set_w = set(w["focal_entities"])
                cf0_w = w["coord_fibers"][0] if w["coord_fibers"] else -1
                for al in attach_rels:
                    ws_att: list[int] = []
                    if al == VIRTUAL_PRES_ATTACH_REL and cf0_w >= 0:
                        ws_att = [
                            ew for ew in w["entities"]
                            if ew != u_w and ew != v_w and ew not in focal_set_w
                            and w["pres"].get(ew, {}).get(cf0_w, 1.0) < 0.5
                        ]
                    else:
                        raw_r = scope.raw_rel_for_local(al)
                        if raw_r is not None:
                            ws_att = [
                                d_e for s_e, r_e, d_e in w["base_edges"]
                                if s_e == u_w and r_e == raw_r and d_e != u_w and d_e != v_w
                            ]
                    for d_e in ws_att:
                        for atl in attr_locals:
                            raw_a = scope.raw_attr_for_local(atl)
                            if raw_a is None:
                                continue
                            rv = w["disc"].get(d_e, {}).get(raw_a)
                            if rv is not None:
                                lv = scope.val_to_local.get(atl, {}).get(int(rv), -1)
                                if lv >= 0:
                                    pos_attached_vals.add((al, atl, lv))
            for al, atl, lv in sorted(pos_attached_vals):
                cands.append(
                    {
                        "kind": "ExistsAttachedWithTag",
                        "attach_local": al,
                        "attr_local": atl,
                        "val_local": lv,
                        "cost_bits": 3.8,
                        "role_args": (REL_ROLE_ATTACHMENT_DEG1, ATTR_ROLE_MUTABLE_STATE, f"v={lv}"),
                        "name": f"ExistsAttachedWithTag(attach={al},attr={atl},val={lv})",
                    }
                )

        # 2. NegatedRoleNeighbor(r_dir, solid_type_mask)
        has_coords = bool(scope.coord_dims)
        if has_coords:
            cands.append(
                {
                    "kind": "NegatedRoleNeighbor",
                    "dir_spec": "ALIGNED",
                    "solid_sig": None,
                    "cost_bits": 3.0,
                    "role_args": ("SPATIAL_ADJ_ALIGNED", "ALL_SPATIAL"),
                    "name": "ClearInDir(SPATIAL_ADJ_ALIGNED,ALL_SPATIAL)",
                }
            )
            dim = scope.coord_dims[0] if scope.coord_dims else 2
            for ax in range(dim):
                for r_dir, dtag in ((derived_rel_adj_pos(0, ax), f"+a{ax}"), (derived_rel_adj_neg(0, ax), f"-a{ax}")):
                    cands.append(
                        {
                            "kind": "NegatedRoleNeighbor",
                            "dir_spec": r_dir,
                            "solid_sig": None,
                            "cost_bits": 3.5,
                            "role_args": (REL_ROLE_SPATIAL_ADJ, "ALL_SPATIAL"),
                            "name": f"ClearNeighbor(dir={dtag},ALL_SPATIAL)",
                        }
                    )

        # 3. ComposeRel(r1, r2)
        base_raw_rels = sorted(scope.raw_rel_ids)[:8]
        spatial_rels = []
        if has_coords:
            dim = scope.coord_dims[0]
            for ax in range(dim):
                spatial_rels.extend([derived_rel_adj_pos(0, ax), derived_rel_adj_neg(0, ax)])
        rel_pool = base_raw_rels + spatial_rels[:4]
        for r1 in rel_pool:
            for r2 in rel_pool:
                cands.append(
                    {
                        "kind": "ComposeRel",
                        "r1_raw": r1,
                        "r2_raw": r2,
                        "transpose_r2": False,
                        "cost_bits": 4.0,
                        "role_args": (
                            REL_ROLE_SPATIAL_ADJ if is_derived_rel(r1) else "REL_GRAPH",
                            REL_ROLE_SPATIAL_ADJ if is_derived_rel(r2) else "REL_GRAPH",
                        ),
                        "name": f"ComposeRel({r1},{r2})",
                    }
                )
            if not is_derived_rel(r1):
                cands.append(
                    {
                        "kind": "ComposeRel",
                        "r1_raw": r1,
                        "r2_raw": r1,
                        "transpose_r2": True,
                        "cost_bits": 3.8,
                        "role_args": ("REL_GRAPH", "REL_GRAPH_INV"),
                        "name": f"ComposeRel({r1},{r1}^T)",
                    }
                )
        return cands

    def audit_mode(
        self,
        mode: OperatorSlot,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        transport: TransportEngine | None = None,
    ) -> tuple[RolePredicateSpec | None, float, float]:
        # Free-movement focal locomotion (`translation_roles == ('focal',)`) operates on empty space (`v=None`),
        # so it must NEVER acquire relational `WitnessAttrMatch` / `ExistsAttachedWithTag` / `ComposeRel` gates!
        if mode.effect_kind == "translation" and mode.translation_roles == ("focal",):
            return None, 0.0, 0.0
        witnesses = mode.witnesses
        n_pos = sum(1 for w in witnesses if w["y"] == 1)
        n_neg = sum(1 for w in witnesses if w["y"] == 0)
        high_imbal_sep = (n_pos >= 1 and n_neg >= 6)
        if (n_pos < 2 or n_neg < 2) and not high_imbal_sep:
            return None, 0.0, 0.0

        def _base_key_bits(w: dict[str, Any]) -> list[int]:
            u = w["u"]
            v = w["v"]
            vt = u if v is None else v
            kb: list[int] = [1 if v is not None else 0]
            ap = w["active_predicates"]
            for ps_ex in sorted(mode.required_pred_slots):
                kb.append(1 if ((u, ps_ex, vt) in ap or (u, ps_ex, -1) in ap) else 0)
            lb = w["latent_beliefs"]
            for ls in mode.required_lat_slots:
                val = lb.get((ls, vt), lb.get((ls, -1), 0.5))
                kb.append(1 if val >= 0.65 else 0)
            return kb

        base_groups: dict[tuple[int, ...], list[int]] = {}
        for w in witnesses:
            base_groups.setdefault(tuple(_base_key_bits(w)), []).append(w["y"])

        base_nll = _bernoulli_group_nll(base_groups, alpha=0.15)
        cur_bce = base_nll / float(len(witnesses))
        eff_bce = cur_bce
        for ys in base_groups.values():
            if len(ys) >= 3:
                kp = sum(ys)
                if kp >= 1 and (len(ys) - kp) >= 1:
                    gb = _bernoulli_group_nll({0: ys}, alpha=0.15) / float(len(ys))
                    if gb > eff_bce:
                        eff_bce = gb
        if eff_bce <= PRECOND_BCE_TRIGGER and not (high_imbal_sep and base_nll >= 2.8):
            return None, 0.0, cur_bce
        if not self.enabled:
            return None, 0.0, cur_bce

        self.stats["audits"] += 1
        best_by_kind: dict[str, tuple[float, int | None, dict[str, Any], float, list[int]]] = {}

        self.bind_to_scope(scope, substrate.role_aligner)
        for ps, spec in self.specs.items():
            if scope.scope_id not in spec.scope_bindings or ps in mode.required_pred_slots:
                continue
            if spec.kind in ("WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag") and mode.effect_kind == "struct_edge":
                continue
            aug_groups: dict[tuple[int, ...], list[int]] = {}
            pos_true = 0
            pvals_r: list[int] = []
            b_spec = spec.scope_bindings[scope.scope_id]
            for w in witnesses:
                pval = _eval_candidate_on_snapshot(b_spec, w, scope, w["u"], w["v"])
                pvals_r.append(pval)
                if w["y"] == 1 and pval == 1:
                    pos_true += 1
                key_bits = _base_key_bits(w)
                key_bits.append(pval)
                aug_groups.setdefault(tuple(key_bits), []).append(w["y"])
            if pos_true < max(2, int(0.65 * n_pos)):
                continue
            aug_nll = _bernoulli_group_nll(aug_groups, alpha=0.15)
            dmdl = (base_nll - aug_nll) - LAMBDA_PRED * 1.0
            prev_k = best_by_kind.get(spec.kind)
            if prev_k is None or dmdl > prev_k[0]:
                best_by_kind[spec.kind] = (dmdl, ps, b_spec, 1.0, pvals_r)
            if dmdl >= DELTA_MDL_PROMOTE_NATS:
                if ps not in mode.required_pred_slots:
                    mode.required_pred_slots.append(ps)
                if b_spec["kind"] == "WitnessAttrMatch" and "attach_locals" in b_spec:
                    self._refine_witness_binding(spec, scope, witnesses, base_nll)
                if transport is not None and spec.kind in ("WitnessAttrMatch", "ExistsAttachedWithTag"):
                    transport.record_locus_observation(
                        f"pred:{spec.kind}",
                        LOCUS_WITNESS_CHANNEL,
                        scope.scope_id,
                        signature=f"{spec.kind}:{spec.scope_bindings[scope.scope_id].get('attr_local', 'multi')}",
                        count=n_pos,
                    )
                return spec, dmdl, eff_bce

        if (n_pos < 3 or n_neg < 3) and not (n_pos >= 1 and n_neg >= 6):
            return None, 0.0, eff_bce
        cands = self._enumerate_candidates(scope, substrate.role_aligner, witnesses)
        best_cand: dict[str, Any] | None = None
        best_dmdl = -1e9

        for cand in cands:
            if cand["kind"] in ("WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag") and mode.effect_kind == "struct_edge":
                continue
            self.stats["candidates_scored"] += 1
            aug_groups = {}
            pos_true = 0
            pvals_c: list[int] = []
            for w in witnesses:
                pval = _eval_candidate_on_snapshot(cand, w, scope, w["u"], w["v"])
                pvals_c.append(pval)
                if w["y"] == 1 and pval == 1:
                    pos_true += 1
                key_bits = _base_key_bits(w)
                key_bits.append(pval)
                aug_groups.setdefault(tuple(key_bits), []).append(w["y"])
            min_pos_true = n_pos if n_pos < 3 else max(2, int(0.65 * n_pos))
            if pos_true < min_pos_true:
                continue
            aug_nll = _bernoulli_group_nll(aug_groups, alpha=0.15)
            cbits = float(cand["cost_bits"])
            dmdl = (base_nll - aug_nll) - LAMBDA_PRED * cbits
            prev_k = best_by_kind.get(cand["kind"])
            if prev_k is None or dmdl > prev_k[0]:
                best_by_kind[cand["kind"]] = (dmdl, None, cand, cbits, pvals_c)
            if dmdl > best_dmdl:
                best_dmdl = dmdl
                best_cand = cand

        def _promote_one(ps_reuse: int | None, cand_dict: dict[str, Any], gain: float) -> RolePredicateSpec | None:
            if ps_reuse is not None:
                sp_r = self.specs[ps_reuse]
                if ps_reuse not in mode.required_pred_slots:
                    mode.required_pred_slots.append(ps_reuse)
                b_r = sp_r.scope_bindings.get(scope.scope_id, {})
                if b_r.get("kind") == "WitnessAttrMatch" and "attach_locals" in b_r:
                    self._refine_witness_binding(sp_r, scope, witnesses, base_nll)
                return sp_r
            for ps, existing in self.specs.items():
                if existing.kind == cand_dict["kind"] and existing.role_args == cand_dict["role_args"]:
                    prev_b = existing.scope_bindings.get(scope.scope_id)
                    if prev_b is None or (cand_dict["kind"] == "WitnessAttrMatch" and "attr_local" not in prev_b):
                        existing.scope_bindings[scope.scope_id] = dict(cand_dict)
                    if ps not in mode.required_pred_slots:
                        mode.required_pred_slots.append(ps)
                    return existing
            slot_idx = self._next_slot()
            if slot_idx < 0:
                return None
            op_role = substrate.role_aligner.get_op_role_name(
                scope, scope.raw_act_for_local(mode.local_act) or -1
            )
            sp_new = RolePredicateSpec(
                pred_slot=slot_idx,
                kind=cand_dict["kind"],
                name=cand_dict["name"],
                role_args=tuple(cand_dict["role_args"]),
                cost_bits=float(cand_dict["cost_bits"]),
                delta_mdl=float(gain),
                origin_scope=scope.scope_id,
                trigger_op_role=op_role,
                scope_bindings={scope.scope_id: dict(cand_dict)},
            )
            self.specs[slot_idx] = sp_new
            if slot_idx not in mode.required_pred_slots:
                mode.required_pred_slots.append(slot_idx)
            self.stats["promoted"] += 1
            if transport is not None and sp_new.kind in ("WitnessAttrMatch", "ExistsAttachedWithTag"):
                transport.record_locus_observation(
                    f"pred:{sp_new.kind}",
                    LOCUS_WITNESS_CHANNEL,
                    scope.scope_id,
                    signature=f"{sp_new.kind}:{cand_dict.get('attr_local', 'multi')}",
                    count=n_pos,
                )
            return sp_new

        if best_cand is not None and best_dmdl >= DELTA_MDL_PROMOTE_NATS:
            sp_out = _promote_one(None, best_cand, best_dmdl)
            return sp_out, best_dmdl, eff_bce

        # Exact 2-conjunct MDL check across distinct predicate kinds
        kind_items = list(best_by_kind.values())
        if len(kind_items) >= 2:
            best_pair_dmdl = -1e9
            best_pair: Any = None
            for i in range(len(kind_items)):
                for j in range(i + 1, len(kind_items)):
                    c1 = kind_items[i]
                    c2 = kind_items[j]
                    p_groups: dict[tuple[int, ...], list[int]] = {}
                    for idx_w, w in enumerate(witnesses):
                        kb = _base_key_bits(w)
                        kb.append(c1[4][idx_w])
                        kb.append(c2[4][idx_w])
                        p_groups.setdefault(tuple(kb), []).append(w["y"])
                    p_nll = _bernoulli_group_nll(p_groups, alpha=0.15)
                    p_dmdl = (base_nll - p_nll) - LAMBDA_PRED * (c1[3] + c2[3])
                    if p_dmdl > best_pair_dmdl:
                        best_pair_dmdl = p_dmdl
                        best_pair = (c1, c2)
            if best_pair is not None and best_pair_dmdl >= DELTA_MDL_PROMOTE_NATS:
                sp1 = _promote_one(best_pair[0][1], best_pair[0][2], best_pair_dmdl)
                sp2 = _promote_one(best_pair[1][1], best_pair[1][2], best_pair_dmdl)
                return (sp2 or sp1), best_pair_dmdl, eff_bce

        return None, max(0.0, best_dmdl), eff_bce

    def _refine_witness_binding(
        self,
        spec: RolePredicateSpec,
        scope: StreamSymbolTable,
        witnesses: list[dict[str, Any]],
        base_nll: float,
    ) -> None:
        b_spec = spec.scope_bindings.get(scope.scope_id, {})
        best_pair = None
        best_nll = base_nll
        for al in b_spec.get("attach_locals", ()):
            for atl in b_spec.get("attr_locals", ()):
                cand = {"kind": "WitnessAttrMatch", "attach_local": al, "attr_local": atl}
                grp: dict[int, list[int]] = {}
                for w in witnesses:
                    pv = _eval_candidate_on_snapshot(cand, w, scope, w["u"], w["v"])
                    grp.setdefault(pv, []).append(w["y"])
                nll = _bernoulli_group_nll(grp, alpha=0.15)
                if nll < best_nll:
                    best_nll = nll
                    best_pair = cand
        if best_pair is not None:
            spec.scope_bindings[scope.scope_id] = best_pair

    def infer_witness_matching_attr(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        u: int,
        v: int,
    ) -> set[int]:
        matched: set[int] = set()
        focal_set = set(slot_state.focal_entities)
        cf0 = slot_state.coord_fibers[0] if slot_state.coord_fibers else -1
        for spec in self.specs.values():
            if spec.kind != "WitnessAttrMatch" or scope.scope_id not in spec.scope_bindings:
                continue
            b = spec.scope_bindings[scope.scope_id]
            if "attr_local" in b:
                matched.add(int(b["attr_local"]))
                continue
            al_list = list(b.get("attach_locals", ()))
            atl_list = list(b.get("attr_locals", ()))
            for al in al_list:
                ws: list[int] = []
                if al == VIRTUAL_PRES_ATTACH_REL and cf0 >= 0:
                    ws = [w for w in slot_state.entities if w != u and w != v and w not in focal_set and slot_state.pres.get(w, {}).get(cf0, 1.0) < 0.5]
                else:
                    raw_r = scope.raw_rel_for_local(al)
                    if raw_r is not None:
                        ws = [w for s, r, w in slot_state.base_edges if s == u and r == raw_r]
                for w in ws:
                    for atl in atl_list:
                        raw_a = scope.raw_attr_for_local(atl)
                        if raw_a is None:
                            continue
                        wv = slot_state.disc.get(w, {}).get(raw_a)
                        vv = slot_state.disc.get(v, {}).get(raw_a)
                        if wv is not None and vv is not None and wv == vv:
                            matched.add(int(atl))
        return matched

    def dump_readable(self) -> list[dict[str, Any]]:
        return [
            {
                "pred_slot": sp.pred_slot,
                "name": sp.name,
                "kind": sp.kind,
                "role_args": list(sp.role_args),
                "delta_mdl_nats": round(sp.delta_mdl, 3),
                "origin_scope": sp.origin_scope,
                "bound_scopes": sorted(sp.scope_bindings.keys()),
            }
            for _, sp in sorted(self.specs.items())
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "specs": {str(k): v.to_dict() for k, v in sorted(self.specs.items())},
            "stats": dict(self.stats),
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.enabled = bool(d.get("enabled", self.enabled))
        self.specs = {int(k): RolePredicateSpec.from_dict(v) for k, v in d.get("specs", {}).items()}
        self.stats = {k: int(v) for k, v in d.get("stats", self.stats).items()}


# =============================================================================
# Mechanism `V2` — Two-Stage Controlled L2 Setter Confirmation + PSR + Abduction
# =============================================================================


@dataclass
class LatentVarSpec:
    """Invented hidden binary state variable with explicit structural equation `(T_k, O_k)`."""

    lat_slot: int
    scope_id: int
    kind: Literal["setter", "diagnostic_repair"]
    name: str
    gated_local_act: int
    gated_slot_id: int
    gated_target_sig: tuple[tuple[int, int], ...] | None = None
    entity_scoped: bool = False
    prior_p0: float = 0.0
    setter_local_act: int = -1
    setter_target_sig: tuple[tuple[int, int], ...] | None = None
    is_parity: bool = False
    resetter_local_act: int = -1
    resetter_target_sig: tuple[tuple[int, int], ...] | None = None
    diag_local_act: int = -1
    repair_local_act: int = -1
    obs_lik_given_1: float = 0.95
    obs_lik_given_0: float = 0.05
    log_bf: float = 0.0
    provisional: bool = False
    confirmed_by_l2: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lat_slot": int(self.lat_slot),
            "scope_id": int(self.scope_id),
            "kind": self.kind,
            "name": self.name,
            "gated_local_act": int(self.gated_local_act),
            "gated_slot_id": int(self.gated_slot_id),
            "gated_target_sig": [list(p) for p in self.gated_target_sig] if self.gated_target_sig is not None else None,
            "entity_scoped": bool(self.entity_scoped),
            "prior_p0": round(float(self.prior_p0), 4),
            "setter_local_act": int(self.setter_local_act),
            "setter_target_sig": [list(p) for p in self.setter_target_sig] if self.setter_target_sig is not None else None,
            "is_parity": bool(self.is_parity),
            "resetter_local_act": int(self.resetter_local_act),
            "resetter_target_sig": [list(p) for p in self.resetter_target_sig] if self.resetter_target_sig is not None else None,
            "diag_local_act": int(self.diag_local_act),
            "repair_local_act": int(self.repair_local_act),
            "obs_lik_given_1": round(float(self.obs_lik_given_1), 4),
            "obs_lik_given_0": round(float(self.obs_lik_given_0), 4),
            "log_bf": round(float(self.log_bf), 4),
            "provisional": bool(self.provisional),
            "confirmed_by_l2": bool(self.confirmed_by_l2),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LatentVarSpec":
        gts = d.get("gated_target_sig")
        sts = d.get("setter_target_sig")
        rts = d.get("resetter_target_sig")
        return cls(
            lat_slot=int(d["lat_slot"]),
            scope_id=int(d["scope_id"]),
            kind=d["kind"],
            name=str(d["name"]),
            gated_local_act=int(d["gated_local_act"]),
            gated_slot_id=int(d["gated_slot_id"]),
            gated_target_sig=tuple((int(p[0]), int(p[1])) for p in gts) if gts is not None else None,
            entity_scoped=bool(d.get("entity_scoped", False)),
            prior_p0=float(d.get("prior_p0", 0.0)),
            setter_local_act=int(d.get("setter_local_act", -1)),
            setter_target_sig=tuple((int(p[0]), int(p[1])) for p in sts) if sts is not None else None,
            is_parity=bool(d.get("is_parity", False)),
            resetter_local_act=int(d.get("resetter_local_act", -1)),
            resetter_target_sig=tuple((int(p[0]), int(p[1])) for p in rts) if rts is not None else None,
            diag_local_act=int(d.get("diag_local_act", -1)),
            repair_local_act=int(d.get("repair_local_act", -1)),
            obs_lik_given_1=float(d.get("obs_lik_given_1", 0.95)),
            obs_lik_given_0=float(d.get("obs_lik_given_0", 0.05)),
            log_bf=float(d.get("log_bf", 0.0)),
            provisional=bool(d.get("provisional", False)),
            confirmed_by_l2=bool(d.get("confirmed_by_l2", False)),
        )


@dataclass(frozen=True)
class LatentCausalMotif:
    """Role-lifted hidden-mechanism pattern transferred across domains via Selection Diagrams."""

    kind: Literal["setter", "diagnostic_repair"]
    setter_op_role: str
    setter_target_role: str
    gated_op_role: str
    is_parity_toggle: bool
    prior_p0: float
    origin_scope: int

    def motif_key(self) -> str:
        return f"motif:{self.kind}:{self.origin_scope}:{self.gated_op_role}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "setter_op_role": self.setter_op_role,
            "setter_target_role": self.setter_target_role,
            "gated_op_role": self.gated_op_role,
            "is_parity_toggle": bool(self.is_parity_toggle),
            "prior_p0": round(float(self.prior_p0), 4),
            "origin_scope": int(self.origin_scope),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LatentCausalMotif":
        return cls(
            kind=d["kind"],
            setter_op_role=str(d["setter_op_role"]),
            setter_target_role=str(d["setter_target_role"]),
            gated_op_role=str(d["gated_op_role"]),
            is_parity_toggle=bool(d.get("is_parity_toggle", False)),
            prior_p0=float(d.get("prior_p0", 0.0)),
            origin_scope=int(d.get("origin_scope", 0)),
        )


@dataclass
class ProvisionalSetterCandidate:
    """Stage 2a provisional setter hypothesis awaiting Stage 2b block-randomized L2 confirmation."""

    cand_id: int
    scope_id: int
    gated_local_act: int
    gated_slot_id: int
    gated_cls: tuple[tuple[int, int], ...] | None
    setter_local_act: int
    setter_cls: tuple[tuple[int, int], ...] | None
    is_parity: bool = False
    # Seeded block-randomized schedule state (`block_size = 2`)
    block_idx: int = 0
    pending_block_arms: list[int] = field(default_factory=list)
    # All-outcome stratum counts keyed by `(gated_cls, held_sig)` -> `[k_succ, n_total]`
    treat_outcomes: dict[str, list[int]] = field(default_factory=dict)
    ctrl_outcomes: dict[str, list[int]] = field(default_factory=dict)
    status: Literal["provisional", "confirmed", "rejected"] = "provisional"
    last_log_bf_plus0: float = 0.0
    last_tau_do: float = 0.0

    def draw_next_arm(self, agent_seed: int) -> int:
        """Draw next arm `A_set in {0, 1}` from a seeded permuted-block schedule of size 2."""
        if not self.pending_block_arms:
            h = hashlib.sha256(
                f"{agent_seed}:{self.scope_id}:{self.cand_id}:{self.block_idx}".encode("utf-8")
            ).digest()
            bit = h[0] & 1
            self.pending_block_arms = [0, 1] if bit == 0 else [1, 0]
            self.block_idx += 1
        return int(self.pending_block_arms.pop(0))

    def record_trial_outcome(self, stratum_key: str, arm: int, y_probe2: int) -> None:
        """Record ALL observed outcomes `Y in {0, 1}` for both treatment and control arms."""
        tbl = self.treat_outcomes if arm == 1 else self.ctrl_outcomes
        pair = tbl.setdefault(str(stratum_key), [0, 0])
        pair[0] += 1 if y_probe2 else 0
        pair[1] += 1

    def evaluate_confirmation(self) -> tuple[Literal["provisional", "confirmed", "rejected"], float, float]:
        """Apply §2.2.2.4 exact all-outcome stratum overlap & one-sided Beta-Binomial BF_+0 test."""
        if self.status != "provisional":
            return self.status, self.last_log_bf_plus0, self.last_tau_do

        # Immediate rejection on strong negative signal across any pooled arm counts
        tot_t_k = sum(v[0] for v in self.treat_outcomes.values())
        tot_t_n = sum(v[1] for v in self.treat_outcomes.values())
        tot_c_k = sum(v[0] for v in self.ctrl_outcomes.values())
        tot_c_n = sum(v[1] for v in self.ctrl_outcomes.values())
        if tot_c_n >= 2 and (tot_c_k / float(tot_c_n)) >= 0.50:
            self.status = "rejected"
            return "rejected", 0.0, 0.0
        if tot_t_n >= 2 and (tot_t_k / float(tot_t_n)) <= 0.25:
            self.status = "rejected"
            return "rejected", 0.0, 0.0

        # Identify overlapping strata S_overlap with n_treat >= 3 AND n_ctrl >= 3 (counting ALL outcomes!)
        shared_strata = [
            sk for sk in set(self.treat_outcomes.keys()) & set(self.ctrl_outcomes.keys())
            if self.treat_outcomes[sk][1] >= MIN_STRATUM_OVERLAP_TRIALS
            and self.ctrl_outcomes[sk][1] >= MIN_STRATUM_OVERLAP_TRIALS
        ]
        if not shared_strata:
            return "provisional", 0.0, 0.0

        k1 = sum(self.treat_outcomes[sk][0] for sk in shared_strata)
        n1 = sum(self.treat_outcomes[sk][1] for sk in shared_strata)
        k0 = sum(self.ctrl_outcomes[sk][0] for sk in shared_strata)
        n0 = sum(self.ctrl_outcomes[sk][1] for sk in shared_strata)

        p_treat = k1 / float(max(1, n1))
        p_ctrl = k0 / float(max(1, n0))
        # Overlap-weighted contrast
        w_sum = 0.0
        tau_w = 0.0
        for sk in shared_strata:
            nt = self.treat_outcomes[sk][1]
            nc = self.ctrl_outcomes[sk][1]
            wt = float(min(nt, nc))
            tau_s = (self.treat_outcomes[sk][0] / float(nt)) - (self.ctrl_outcomes[sk][0] / float(nc))
            tau_w += wt * tau_s
            w_sum += wt
        tau_do = tau_w / max(1e-9, w_sum)
        lbf = beta_binomial_log_bf_plus0(k1, n1, k0, n0)
        self.last_log_bf_plus0 = lbf
        self.last_tau_do = tau_do

        if (
            tau_do >= CONFIRM_MIN_TAU_DO
            and p_treat >= CONFIRM_MIN_P_TREAT
            and p_ctrl <= CONFIRM_MAX_P_CTRL
            and lbf >= LOG_BF_PLUS0_CONFIRM_THRESH
        ):
            self.status = "confirmed"
            return "confirmed", lbf, tau_do

        # If enough trials collected without passing, reject
        if n1 >= 4 and n0 >= 4:
            self.status = "rejected"
            return "rejected", lbf, tau_do
        return "provisional", lbf, tau_do


@dataclass
class ActiveSetterTrial:
    """Ephemeral per-episode Stage 2b trial state (`<= 1` trial per episode)."""

    cand_id: int
    scope_id: int
    arm: int  # 0 = matched no-setter control, 1 = isolated setter treatment
    stratum_key: str
    gated_local_act: int
    gated_ent: int | None
    setter_local_act: int
    setter_cls: tuple[tuple[int, int], ...] | None
    delta_t_target: int
    steps_elapsed: int = 0
    setter_executed: bool = False
    contaminated: bool = False
    sealed: bool = False
    outcome: int | None = None


@dataclass
class _EpisodeStepRecord:
    local_act: int
    target_ent: int | None
    target_sig: tuple[tuple[int, int], ...] | None
    held_sig: tuple[tuple[int, int], ...] | None
    contact_ok: bool
    w_change: float
    reward: float
    active_preds_on_pair: frozenset[int]
    disc_changed: bool = False
    u_ent: int = 0
    prev_slot_ref: BeliefSlotState | None = field(default=None, compare=False, repr=False)


class CausalLatentSCM:
    """Mechanism `V2` — Contact-gated Two-Stage Controlled L2 Setter Confirmation, PSR, & Abduction."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        use_l2_setter_confirm: bool = True,
        use_contact_gating: bool = True,
        agent_seed: int = 0,
        max_latent_vars: int = MAX_LATENT_SLOTS,
    ) -> None:
        self.enabled = bool(enabled)
        self.use_l2_setter_confirm = bool(use_l2_setter_confirm)
        self.use_contact_gating = bool(use_contact_gating)
        self.agent_seed = int(agent_seed)
        self.max_latent_vars = int(max_latent_vars)
        self.specs: dict[int, LatentVarSpec] = {}
        self.motifs: list[LatentCausalMotif] = []

        # Ephemeral RAM-only runtime state (0 B on disk!)
        self.beliefs: dict[tuple[int, int], float] = {}
        self._ep_trajectories: dict[int, deque[list[_EpisodeStepRecord]]] = {}
        self._cur_ep_steps: list[_EpisodeStepRecord] = []
        self._cur_ep_scope: int = -1
        self._tried_motif_setters: dict[int, set[tuple[int, int, tuple[tuple[int, int], ...] | None]]] = {}
        # Refuted repair actions per scope, each bound to the raw signature of the entity it failed on.
        # A repair refuted on one entity class (e.g. a wall) must not disqualify it for another (e.g. a crate).
        self._refuted_repairs: dict[int, list[tuple[int, tuple[tuple[int, int], ...] | None]]] = {}
        self._ep_repaired_ents: set[tuple[int, int]] = set()
        self._scope_diag_acts: dict[int, set[int]] = {}

        # Stage 2a/2b provisional candidates & per-episode active trial (RAM-only)
        self.provisional_cands: dict[int, ProvisionalSetterCandidate] = {}
        self._next_cand_id: int = 0
        self.active_trial: ActiveSetterTrial | None = None
        self._ep_trial_used: bool = False

        self.stats: dict[str, int] = {
            "audits": 0,
            "promoted_setter": 0,
            "promoted_diagnostic": 0,
            "motif_activations": 0,
            "provisional_proposed": 0,
            "l2_trials_started": 0,
            "l2_trials_treat": 0,
            "l2_trials_ctrl": 0,
            "l2_trials_confirmed": 0,
            "l2_trials_rejected": 0,
            "abduction_calls": 0,
            "abduction_abstentions": 0,
        }

    def episode_reset(self) -> None:
        if self._cur_ep_steps and self._cur_ep_scope >= 0:
            buf = self._ep_trajectories.setdefault(self._cur_ep_scope, deque(maxlen=32))
            buf.append(list(self._cur_ep_steps))
        self._cur_ep_steps.clear()
        self._cur_ep_scope = -1
        self.beliefs.clear()
        self._ep_repaired_ents.clear()
        self.active_trial = None
        self._ep_trial_used = False

    def _next_slot(self) -> int:
        for i in range(self.max_latent_vars):
            if i not in self.specs:
                return i
        return -1

    def active_specs_for_scope(self, scope_id: int) -> list[LatentVarSpec]:
        return [sp for _, sp in sorted(self.specs.items()) if sp.scope_id == scope_id]

    def get_provisional_cands_for_scope(self, scope_id: int) -> list[ProvisionalSetterCandidate]:
        return [
            c for _, c in sorted(self.provisional_cands.items())
            if c.scope_id == scope_id and c.status == "provisional"
        ]

    @staticmethod
    def _sig_matches(
        pattern: tuple[tuple[int, int], ...] | None,
        actual: tuple[tuple[int, int], ...] | None,
    ) -> bool:
        if pattern is None:
            return True
        if actual is None:
            return False
        if pattern == actual:
            return True
        return set(pattern).issubset(set(actual))

    def _class_sig(
        self,
        sig: tuple[tuple[int, int], ...] | None,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        witness_attr_locals: set[int] | None = None,
    ) -> tuple[tuple[int, int], ...] | None:
        if sig is None:
            return None
        excl = set(substrate.role_aligner.get_mutable_attrs(scope))
        excl.update(witness_attr_locals or ())
        filt = tuple((a, v) for a, v in sig if a not in excl)
        if filt:
            return filt
        # Every non-mutable attribute is claimed by an unrefined (plural) witness binding. Do not fall back to the
        # full signature: it carries witness-matching channels such as colour, so the same object class with a
        # different colour would look like a different target. Keep the universal entity-kind channel(s) instead
        # (attributes observed on >= 90% as many non-focal entities as the most frequent one).
        mut = set(substrate.role_aligner.get_mutable_attrs(scope))
        nf_seen = scope.attr_nonfocal_seen
        cand = [(a, v) for a, v in sig if a not in mut]
        if cand:
            top = max(nf_seen.get(a, 0) for a, _ in cand)
            if top > 0:
                kind = tuple((a, v) for a, v in cand if nf_seen.get(a, 0) >= 0.9 * top)
                if kind:
                    return kind
        return sig

    def _refute_repair(
        self,
        scope_id: int,
        repair_local_act: int,
        target_sig: tuple[tuple[int, int], ...] | None,
    ) -> None:
        lst = self._refuted_repairs.setdefault(scope_id, [])
        key = (int(repair_local_act), target_sig)
        if key not in lst:
            lst.append(key)

    def _refuted_repairs_for(
        self,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        target_sig: tuple[tuple[int, int], ...] | None,
    ) -> set[int]:
        """Repair actions refuted on the same entity class as `target_sig` (class compared under current roles)."""
        out: set[int] = set()
        t_cls = self._class_sig(target_sig, scope, substrate)
        for ra, rsig in self._refuted_repairs.get(scope.scope_id, ()):
            if rsig is None or target_sig is None or self._class_sig(rsig, scope, substrate) == t_cls:
                out.add(ra)
        return out

    def init_episode_beliefs(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        transport: TransportEngine | None = None,
    ) -> dict[tuple[int, int], float]:
        if not self.enabled:
            return {}
        for ls, spec in self.specs.items():
            if spec.scope_id != scope.scope_id:
                continue
            p0 = spec.prior_p0
            if transport is not None and spec.provisional:
                p0 = transport.local_prior_beta_mean(f"lat:{spec.kind}:{spec.lat_slot}", scope.scope_id, default_p0=p0)
            if spec.entity_scoped:
                for e in slot_state.entities:
                    if e in slot_state.focal_entities:
                        continue
                    if (ls, e) not in self.beliefs:
                        self.beliefs[(ls, e)] = float(p0)
            else:
                if (ls, -1) not in self.beliefs:
                    self.beliefs[(ls, -1)] = float(p0)
        return dict(self.beliefs)

    def _current_held_sig(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
    ) -> tuple[tuple[int, int], ...] | None:
        if not slot_state.focal_entities:
            return None
        held = substrate.get_held_entities(slot_state, scope, slot_state.focal_entities[0])
        if not held:
            return None
        he = min(held)
        return substrate.entity_local_sig(slot_state, scope, he)

    def _estimate_roundtrip_window(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        gated_ent: int | None,
        setter_cls: tuple[tuple[int, int], ...] | None,
    ) -> int:
        """Compute matched elapsed-step window `Delta t* = min(16, max(2, 2 * d_nav(v, s) + 1))` (§2.2.2)."""
        if not slot_state.coord_fibers:
            has_cont = bool(substrate.role_aligner.get_containment_rels(scope))
            # Single-room workspace without containment/locomotor actions: d_nav = 0 -> window = 1 step
            return 3 if has_cont else 1
        cf0 = slot_state.coord_fibers[0]
        focal = slot_state.focal_entities[0] if slot_state.focal_entities else -1
        fp = slot_state.z_mean.get(focal, {}).get(cf0) if focal >= 0 else None
        if fp is None:
            return 4
        best_d = 6
        for e in slot_state.entities:
            if e == focal or e == gated_ent:
                continue
            if slot_state.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                continue
            esig = substrate.entity_local_sig(slot_state, scope, e)
            if self._sig_matches(setter_cls, esig):
                ep = slot_state.z_mean.get(e, {}).get(cf0)
                if ep is not None:
                    d = int(round(float(np.sum(np.abs(ep[:2] - fp[:2])))))
                    best_d = min(best_d, max(1, d))
        return int(min(16, max(2, 2 * best_d + 1)))

    def record_step_and_filter(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        next_slot: BeliefSlotState,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        w_change: float,
        reward: float,
        assigned_mode: int,
        disc_changed: bool = False,
        witness_attr_locals: set[int] | None = None,
        transport: TransportEngine | None = None,
        v1_preconds_ok: bool = True,
    ) -> dict[tuple[int, int], float]:
        if not self.enabled:
            return {}

        if self._cur_ep_scope < 0:
            self._cur_ep_scope = scope.scope_id
        la = scope.act_to_local.get(int(action.act_id), -1)
        u, v = substrate.resolve_uv_for_action(prev_slot, scope, action)
        if v is None and prev_slot.coord_fibers and not action.args:
            v = substrate.resolve_front_entity(prev_slot, scope)
        vsig = substrate.entity_local_sig(prev_slot, scope, v) if v is not None else None
        hsig = self._current_held_sig(prev_slot, scope, substrate)
        contact_ok = substrate.has_contact(prev_slot, scope, u, v, require_facing=(not action.args))

        active_p_on_pair = frozenset(
            ps for pu, ps, pv in prev_slot.active_predicates
            if pu == u and (v is None or pv == v)
        )
        self._cur_ep_steps.append(
            _EpisodeStepRecord(
                local_act=la,
                target_ent=v,
                target_sig=vsig,
                held_sig=hsig,
                contact_ok=contact_ok,
                w_change=float(w_change),
                reward=float(reward),
                active_preds_on_pair=active_p_on_pair,
                disc_changed=bool(disc_changed),
                u_ent=int(u),
                prev_slot_ref=prev_slot,
            )
        )

        if (
            la >= 0
            and 0.0 < float(reward) < 0.5
            and w_change < 0.5
            and not any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal)
        ):
            self._scope_diag_acts.setdefault(scope.scope_id, set()).add(la)
            # Upgrade any active diagnostic_repair spec in this scope to use the non-destructive diag_act!
            for _ls_u, sp_u in self.specs.items():
                if sp_u.scope_id == scope.scope_id and sp_u.kind == "diagnostic_repair":
                    if sp_u.diag_local_act == sp_u.gated_local_act and sp_u.repair_local_act != la:
                        sp_u.diag_local_act = la

        # Stage 2b: Update active controlled trial or start one on first baseline failure (k_probe = 1)
        if self.use_l2_setter_confirm:
            self._update_l2_trial(
                prev_slot, action, la, u, v, vsig, hsig, contact_ok,
                w_change, scope, substrate, witness_attr_locals=witness_attr_locals,
                transport=transport,
            )

        # Bayes filter over all active LatentVarSpecs in this scope
        to_remove: list[int] = []
        for ls, spec in list(self.specs.items()):
            if spec.scope_id != scope.scope_id:
                continue
            # If a provisional setter motif was bound to an action later classified as HELD_MUTATOR, ATTACH, or locomotor, drop it cleanly!
            if spec.provisional and spec.kind == "setter":
                bad_roles = (OP_ROLE_HELD_MUTATOR, OP_ROLE_ATTACH_ADD, OP_ROLE_ATTACH_DEL, OP_ROLE_GRAPH_MOVE, OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE)
                drop_m = False
                for chk_la in (spec.setter_local_act, spec.gated_local_act):
                    if chk_la >= 0:
                        raw_chk = scope.raw_act_for_local(chk_la)
                        if raw_chk is not None and substrate.role_aligner.get_op_role_name(scope, raw_chk) in bad_roles:
                            drop_m = True
                            break
                if drop_m:
                    to_remove.append(ls)
                    continue
            if spec.entity_scoped:
                ent_key = v if v is not None else -1
                if ent_key < 0:
                    continue
                b = self.beliefs.get((ls, ent_key), spec.prior_p0)
            else:
                ent_key = -1
                b = self.beliefs.get((ls, -1), spec.prior_p0)

            # Resetter / saboteur update (e.g. irreversible sabotage)
            if (
                spec.resetter_local_act >= 0
                and la == spec.resetter_local_act
                and contact_ok
                and self._sig_matches(spec.resetter_target_sig, vsig)
            ):
                b = 0.02

            # Transition T_k(b, a)
            if spec.kind == "setter":
                if la == spec.setter_local_act and contact_ok and self._sig_matches(spec.setter_target_sig, vsig):
                    b = (1.0 - b) if spec.is_parity else 0.98
                    if spec.provisional:
                        self._tried_motif_setters.setdefault(scope.scope_id, set()).add(
                            (spec.gated_local_act, spec.setter_local_act, spec.setter_target_sig)
                        )
            elif spec.kind == "diagnostic_repair":
                if la == spec.repair_local_act and contact_ok and v is not None:
                    b = 0.98
                    if spec.entity_scoped:
                        self._ep_repaired_ents.add((ls, v))

            # Observation O_k(o | z, a)
            if spec.kind == "diagnostic_repair" and la == spec.diag_local_act and la != spec.gated_local_act and contact_ok:
                obs_pos = (reward > 0.0) or (w_change > 0.5)
                if obs_pos:
                    num = b * spec.obs_lik_given_1
                    den = num + (1.0 - b) * spec.obs_lik_given_0
                    if spec.provisional and spec.entity_scoped and v is not None and (ls, v) in self._ep_repaired_ents:
                        spec.provisional = False
                        spec.log_bf = max(spec.log_bf, 3.5)
                else:
                    # Non-destructive 0-jam refutation: if a candidate repair was just applied to `v` and the
                    # diagnostic ping STILL returns 0.0, refute that repair action immediately!
                    if spec.provisional and spec.entity_scoped and v is not None and (ls, v) in self._ep_repaired_ents:
                        self._refute_repair(scope.scope_id, spec.repair_local_act, vsig)
                        to_remove.append(ls)
                        continue
                    num = b * (1.0 - spec.obs_lik_given_1)
                    den = num + (1.0 - b) * (1.0 - spec.obs_lik_given_0)
                b = num / max(den, 1e-8)
            elif la == spec.gated_local_act and contact_ok:
                g_cls_s = self._class_sig(spec.gated_target_sig, scope, substrate, witness_attr_locals)
                v_cls_s = self._class_sig(vsig, scope, substrate, witness_attr_locals)
                is_same_target = self._sig_matches(g_cls_s, v_cls_s)
                if is_same_target:
                    sl_g = substrate.slots.get(spec.gated_slot_id)
                    v1_ok = bool(v1_preconds_ok)
                    if sl_g is not None and sl_g.required_pred_slots:
                        v1_ok = v1_ok and all(ps in active_p_on_pair for ps in sl_g.required_pred_slots)
                    if w_change > 0.5:
                        num = b * spec.obs_lik_given_1
                        den = num + (1.0 - b) * spec.obs_lik_given_0
                        b = num / max(den, 1e-8)
                        if spec.provisional:
                            spec.provisional = False
                            spec.log_bf = max(spec.log_bf, 3.5)
                            if transport is not None:
                                transport.record_locus_observation(
                                    f"lat:{spec.kind}:{spec.lat_slot}",
                                    LOCUS_SETTER_BINDING,
                                    scope.scope_id,
                                    signature=f"s={spec.setter_local_act}:g={spec.gated_local_act}",
                                    positive=True,
                                )
                    elif v1_ok:
                        if spec.provisional and b >= 0.80:
                            # Do NOT refute a provisional setter motif on `sl_g is None` while holding an unmutated
                            # witness in a world with a known or expected HELD_MUTATOR (e.g. D3 Ep 0 before dipping!).
                            has_unmutated_held = False
                            if spec.kind == "setter" and sl_g is None:
                                held_now_v = substrate.get_held_entities(prev_slot, scope, u)
                                if held_now_v:
                                    any_held_mut_known = any(
                                        sl_h.effect_kind == "disc_overwrite" and sl_h.target_role == "held"
                                        for sl_h in substrate.slots.values()
                                    )
                                    scope_held_muts = [
                                        sl_h for sl_h in substrate.slots.values()
                                        if sl_h.scope_id == scope.scope_id and sl_h.effect_kind == "disc_overwrite" and sl_h.target_role == "held"
                                    ]
                                    if scope_held_muts:
                                        for sl_h in scope_held_muts:
                                            ra_h = scope.raw_attr_for_local(sl_h.disc_attr_local)
                                            if ra_h is not None:
                                                for he in held_now_v:
                                                    rv_h = prev_slot.disc.get(he, {}).get(ra_h)
                                                    if rv_h is not None and scope.val_to_local.get(sl_h.disc_attr_local, {}).get(int(rv_h), -1) == sl_h.disc_prev_val_local:
                                                        has_unmutated_held = True
                                                        break
                                            if has_unmutated_held:
                                                break
                                    elif any_held_mut_known and not prev_slot.coord_fibers:
                                        has_unmutated_held = True
                            if spec.kind == "setter" and (has_unmutated_held or (sl_g is None and not active_p_on_pair)):
                                continue
                            # Do NOT refute a spatial diagnostic_repair if an obstacle/wall blocks `v` from behind!
                            blocked_behind = False
                            if spec.kind == "diagnostic_repair" and prev_slot.coord_fibers and v is not None:
                                cf0_b = prev_slot.coord_fibers[0]
                                up_b = prev_slot.z_mean.get(u, {}).get(cf0_b)
                                vp_b = prev_slot.z_mean.get(v, {}).get(cf0_b)
                                if up_b is not None and vp_b is not None and len(up_b) == len(vp_b):
                                    bp = tuple(int(round(float(vp_b[k] + (vp_b[k] - up_b[k])))) for k in range(len(vp_b)))
                                    if bp in substrate.blocked_empty_cells.get(scope.scope_id, set()):
                                        blocked_behind = True
                                    else:
                                        # Also check if `bp` lies strictly outside the observed entity bounding box (grid edge!)
                                        dim_b = len(bp)
                                        mins_b = [10**9] * dim_b
                                        maxs_b = [-10**9] * dim_b
                                        for e_b in prev_slot.entities:
                                            if prev_slot.pres.get(e_b, {}).get(cf0_b, 0.0) < 0.5:
                                                continue
                                            ep_b = prev_slot.z_mean.get(e_b, {}).get(cf0_b)
                                            if ep_b is not None and len(ep_b) >= dim_b:
                                                ei_b = tuple(int(round(float(ep_b[k]))) for k in range(dim_b))
                                                for k in range(dim_b):
                                                    if ei_b[k] < mins_b[k]:
                                                        mins_b[k] = ei_b[k]
                                                    if ei_b[k] > maxs_b[k]:
                                                        maxs_b[k] = ei_b[k]
                                                if e_b not in (u, v) and ei_b == bp:
                                                    blocked_behind = True
                                        if not blocked_behind and mins_b[0] <= maxs_b[0]:
                                            if any(bp[k] < mins_b[k] or bp[k] > maxs_b[k] for k in range(dim_b)):
                                                blocked_behind = True
                            if not blocked_behind:
                                if spec.kind == "diagnostic_repair":
                                    self._refute_repair(scope.scope_id, spec.repair_local_act, vsig)
                                to_remove.append(ls)
                                continue
                        num = b * (1.0 - spec.obs_lik_given_1)
                        den = num + (1.0 - b) * (1.0 - spec.obs_lik_given_0)
                        b = num / max(den, 1e-8)

            self.beliefs[(ls, ent_key)] = float(max(0.01, min(0.99, b)))

        for ls in to_remove:
            sp_rm = self.specs.pop(ls, None)
            if sp_rm is not None:
                sl_g = substrate.slots.get(sp_rm.gated_slot_id)
                if sl_g is not None and ls in sl_g.required_lat_slots:
                    sl_g.required_lat_slots.remove(ls)
                for k in [bk for bk in self.beliefs if bk[0] == ls]:
                    self.beliefs.pop(k, None)

        return dict(self.beliefs)

    def _update_l2_trial(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        la: int,
        u: int,
        v: int | None,
        vsig: tuple[tuple[int, int], ...] | None,
        hsig: tuple[tuple[int, int], ...] | None,
        contact_ok: bool,
        w_change: float,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        witness_attr_locals: set[int] | None = None,
        transport: TransportEngine | None = None,
    ) -> None:
        """Manage Stage 2b block-randomized delay- & probe-matched confirmation trials (`<= 1`/episode)."""
        v_cls = self._class_sig(vsig, scope, substrate, witness_attr_locals)

        # 1. If an active unsealed trial is running in this episode, update it!
        tr = self.active_trial
        if tr is not None and not tr.sealed and tr.scope_id == scope.scope_id:
            cand = self.provisional_cands.get(tr.cand_id)
            if cand is None or cand.status != "provisional":
                tr.sealed = True
                return

            raw_a = scope.raw_act_for_local(la)
            op_role = substrate.role_aligner.get_op_role_name(scope, raw_a) if raw_a is not None else OP_ROLE_UNKNOWN
            is_locomotor = op_role in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE, OP_ROLE_GRAPH_MOVE)

            # Check if this is the 2nd probe (k_probe = 2) on gated_local_act at Contact=1
            min_elapsed = (1 if tr.arm == 1 else 0) if tr.delta_t_target <= 1 else max(1, tr.delta_t_target - 1)
            is_probe2 = (
                la == tr.gated_local_act
                and contact_ok
                and self._sig_matches(cand.gated_cls, v_cls)
                and (tr.gated_ent is None or v == tr.gated_ent)
                and tr.steps_elapsed >= min_elapsed
            )
            if is_probe2:
                if tr.arm == 1 and not tr.setter_executed:
                    # Treatment arm probed before executing setter -> abort without polluting counts
                    tr.contaminated = True
                    tr.sealed = True
                    return
                if not tr.contaminated and abs(tr.steps_elapsed - tr.delta_t_target) <= 2:
                    y2 = 1 if w_change > 0.5 else 0
                    tr.outcome = y2
                    tr.sealed = True
                    cand.record_trial_outcome(tr.stratum_key, tr.arm, y2)
                    status, lbf, tau_do = cand.evaluate_confirmation()
                    if status == "confirmed":
                        self.stats["l2_trials_confirmed"] += 1
                        # Mark sibling provisional candidates for the same `(scope, gated_local_act)` superseded
                        for other_c in self.provisional_cands.values():
                            if (
                                other_c.cand_id != cand.cand_id
                                and other_c.scope_id == scope.scope_id
                                and other_c.gated_local_act == cand.gated_local_act
                                and other_c.status == "provisional"
                            ):
                                other_c.status = "superseded"
                        mode = substrate.slots.get(cand.gated_slot_id)
                        if mode is not None:
                            self._promote_spec(
                                scope=scope,
                                substrate=substrate,
                                mode=mode,
                                kind="setter",
                                gated_sig=cand.gated_cls,
                                entity_scoped=False,
                                prior_p0=0.0,
                                setter_act=cand.setter_local_act,
                                setter_sig=cand.setter_cls,
                                is_parity=cand.is_parity,
                                diag_act=cand.gated_local_act,
                                repair_act=-1,
                                log_bf=lbf,
                                confirmed_by_l2=True,
                                transport=transport,
                            )
                    elif status == "rejected":
                        self.stats["l2_trials_rejected"] += 1
                else:
                    tr.sealed = True
                return

            # Advance elapsed steps and check setter execution / contamination
            tr.steps_elapsed += 1
            if (
                la == tr.setter_local_act
                and contact_ok
                and self._sig_matches(tr.setter_cls, v_cls)
            ):
                if tr.arm == 1:
                    tr.setter_executed = True
                else:
                    # Control arm accidentally ran setter -> contaminate & seal
                    tr.contaminated = True
                    tr.sealed = True
            elif not is_locomotor:
                tr.contaminated = True
                tr.sealed = True
            elif tr.steps_elapsed > tr.delta_t_target + 3:
                tr.sealed = True
            return

        # 2. Start a new Stage 2b trial on FIRST baseline failure Y^(0) = 0 (k_probe = 1, Contact = 1)
        if self._ep_trial_used or w_change > 0.5 or not contact_ok or la < 0:
            return
        prov_cands = [
            c for c in self.get_provisional_cands_for_scope(scope.scope_id)
            if c.gated_local_act == la and self._sig_matches(c.gated_cls, v_cls)
        ]
        if not prov_cands:
            return

        # Verify V1 preconditions on the gated mode are satisfied before starting trial
        cand = prov_cands[0]
        sl_g = substrate.slots.get(cand.gated_slot_id)
        if sl_g is not None and sl_g.required_pred_slots:
            ap_pair = {ps for pu, ps, pv in prev_slot.active_predicates if pu == u and (v is None or pv == v)}
            if not all(ps in ap_pair for ps in sl_g.required_pred_slots):
                return

        arm = cand.draw_next_arm(self.agent_seed)
        dt_star = self._estimate_roundtrip_window(prev_slot, scope, substrate, v, cand.setter_cls)
        w_cls = self._class_sig(hsig, scope, substrate, witness_attr_locals)
        stratum_key = f"c={cand.gated_cls}|w={w_cls}"
        self.active_trial = ActiveSetterTrial(
            cand_id=cand.cand_id,
            scope_id=scope.scope_id,
            arm=arm,
            stratum_key=stratum_key,
            gated_local_act=la,
            gated_ent=v,
            setter_local_act=cand.setter_local_act,
            setter_cls=cand.setter_cls,
            delta_t_target=dt_star,
        )
        self._ep_trial_used = True
        self.stats["l2_trials_started"] += 1
        if arm == 1:
            self.stats["l2_trials_treat"] += 1
        else:
            self.stats["l2_trials_ctrl"] += 1

    def maybe_activate_motif_on_diag_zero(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        reward: float,
        w_change: float,
        transport: TransportEngine | None = None,
    ) -> LatentVarSpec | None:
        if not self.enabled or not self.motifs or w_change > 0.5 or reward > 0.0:
            return None
        la = scope.act_to_local.get(int(action.act_id), -1)
        if la < 0 or la not in self._scope_diag_acts.get(scope.scope_id, set()):
            return None
        diag_motifs = [m for m in self.motifs if m.kind == "diagnostic_repair" and m.origin_scope != scope.scope_id]
        if not diag_motifs:
            return None
        motif = diag_motifs[-1]
        if transport is not None and transport.is_suspended_in_scope(motif.motif_key(), scope.scope_id):
            return None
        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.kind == "diagnostic_repair":
                return None

        u_e, v_ent = substrate.resolve_uv_for_action(prev_slot, scope, action)
        if v_ent is None and prev_slot.coord_fibers and not action.args:
            v_ent = substrate.resolve_front_entity(prev_slot, scope)
        if v_ent is None:
            return None

        coupled_slots = [
            sl for sl in substrate.slots.values()
            if sl.scope_id == scope.scope_id and sl.effect_kind == "translation" and len(sl.translation_roles) >= 2
        ]
        if coupled_slots:
            gated_local_act = coupled_slots[0].local_act
            gated_slot_id = coupled_slots[0].slot_id
        else:
            trans_acts = substrate.role_aligner.align_role(scope, "op", OP_ROLE_TRANS_SINGLE)
            if not trans_acts:
                return None
            gated_local_act = trans_acts[0]
            gated_slot_id = -1

        refuted = self._refuted_repairs_for(scope, substrate, substrate.entity_local_sig(prev_slot, scope, v_ent))
        raw_known = sorted(scope.act_to_local.keys())
        repair_local_act = -1
        for ra in raw_known:
            la_c = scope.act_to_local[ra]
            if la_c in (la, gated_local_act) or la_c in refuted:
                continue
            r_c = substrate.role_aligner.get_op_role_name(scope, ra)
            if r_c in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_STATE_TOGGLE):
                repair_local_act = la_c
                break
        if repair_local_act < 0:
            return None

        ls = self._next_slot()
        if ls < 0:
            return None
        gated_sig = substrate.entity_local_sig(prev_slot, scope, v_ent)
        spec = LatentVarSpec(
            lat_slot=ls,
            scope_id=scope.scope_id,
            kind="diagnostic_repair",
            name=f"LatentMotif_DiagRepair(diag={la},rep={repair_local_act}->gate={gated_local_act})",
            gated_local_act=gated_local_act,
            gated_slot_id=gated_slot_id,
            gated_target_sig=gated_sig,
            entity_scoped=True,
            prior_p0=motif.prior_p0,
            diag_local_act=la,
            repair_local_act=repair_local_act,
            log_bf=0.0,
            provisional=True,
        )
        self.specs[ls] = spec
        self.beliefs[(ls, v_ent)] = 0.05
        if gated_slot_id in substrate.slots and ls not in substrate.slots[gated_slot_id].required_lat_slots:
            substrate.slots[gated_slot_id].required_lat_slots.append(ls)
        self.stats["motif_activations"] += 1
        return spec

    def maybe_activate_motif_on_aliased_failure(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        w_change: float,
        witness_attr_locals: set[int] | None = None,
        transport: TransportEngine | None = None,
        v1_preconds_satisfied: bool = True,
    ) -> LatentVarSpec | None:
        if not self.enabled or not self.motifs or w_change > 0.5:
            return None
        la = scope.act_to_local.get(int(action.act_id), -1)
        if la < 0:
            return None
        u_e, v_ent = substrate.resolve_uv_for_action(prev_slot, scope, action)
        if v_ent is None and prev_slot.coord_fibers and not action.args:
            v_ent = substrate.resolve_front_entity(prev_slot, scope)
        if v_ent is None:
            return None
        if self.use_contact_gating and not substrate.has_contact(prev_slot, scope, u_e, v_ent, require_facing=(not action.args)):
            return None

        op_role = substrate.role_aligner.get_op_role_name(scope, action.act_id)
        if op_role in (OP_ROLE_EGO_TURN, OP_ROLE_ATTACH_ADD, OP_ROLE_ATTACH_DEL, OP_ROLE_GRAPH_MOVE, OP_ROLE_HELD_MUTATOR):
            return None
        raw_vsig = substrate.entity_local_sig(prev_slot, scope, v_ent)
        is_goal_ent = any(g.src == v_ent for g in prev_slot.raw_state.goal)
        if not is_goal_ent:
            if not any(
                sl.scope_id == scope.scope_id
                and sl.local_act == la
                and sl.effect_kind == "disc_overwrite"
                and sl.target_role not in ("focal", "held")
                and (not sl.pos_target_sigs or raw_vsig in sl.pos_target_sigs)
                for sl in substrate.slots.values()
            ):
                return None

        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == la:
                return None

        v_cls = self._class_sig(raw_vsig, scope, substrate, witness_attr_locals)

        # Match a learned LatentCausalMotif from an earlier scope (respecting Selection Diagram suspension!)
        for motif in reversed(self.motifs):
            if motif.origin_scope == scope.scope_id:
                continue
            if transport is not None and transport.is_suspended_in_scope(motif.motif_key(), scope.scope_id):
                continue
            if motif.kind == "setter":
                # Do not blame an unexplained V2 latch if known bound V1 preconditions aren't even satisfied yet!
                if not v1_preconds_satisfied:
                    continue
                # Walking/turning into an entity is a locomotion collision, never a hidden latch!
                if op_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED):
                    continue
                # If `la` already has a known `disc_overwrite` mode that succeeded on a DIFFERENT entity class
                # (e.g. ACT_CHIME on bell, failing on altar), this is a wrong-action mismatch, NOT a gated altar op!
                la_disc_slots = [
                    sl for sl in substrate.slots.values()
                    if sl.scope_id == scope.scope_id
                    and sl.local_act == la
                    and sl.effect_kind == "disc_overwrite"
                    and sl.target_role not in ("focal", "held")
                    and sl.n_pos >= 1
                    and bool(sl.pos_target_sigs)
                ]
                if la_disc_slots and not any(
                    any(self._sig_matches(self._class_sig(psg, scope, substrate, witness_attr_locals), raw_vsig) for psg in sl.pos_target_sigs)
                    for sl in la_disc_slots
                ):
                    continue
                # At most ONE active provisional setter motif per scope at a time (prevents multi-action hijacking!).
                # However, if `la` is ALREADY a confirmed STATE_TOGGLE (e.g. ACT_INFUSE after first solve!),
                # supersede any stale provisional setter whose `gated_local_act` is still UNKNOWN!
                stale_prov_ls = [
                    ls_p for ls_p, sp_p in self.specs.items()
                    if sp_p.scope_id == scope.scope_id and sp_p.kind == "setter" and sp_p.provisional
                ]
                if stale_prov_ls:
                    if op_role == OP_ROLE_STATE_TOGGLE:
                        evicted_any = False
                        for ls_p in stale_prov_ls:
                            sp_p = self.specs[ls_p]
                            ra_p = scope.raw_act_for_local(sp_p.gated_local_act)
                            rp_name = substrate.role_aligner.get_op_role_name(scope, ra_p) if ra_p is not None else OP_ROLE_UNKNOWN
                            if rp_name == OP_ROLE_UNKNOWN:
                                self.specs.pop(ls_p, None)
                                for sl_cl in substrate.slots.values():
                                    if ls_p in sl_cl.required_lat_slots:
                                        sl_cl.required_lat_slots.remove(ls_p)
                                evicted_any = True
                        if not evicted_any:
                            continue
                    else:
                        continue
                # Pick a candidate rare non-wall entity class distinct from `v_cls`
                sig_counts: dict[tuple[tuple[int, int], ...], int] = {}
                focal_set = set(prev_slot.focal_entities)
                cf0 = prev_slot.coord_fibers[0] if prev_slot.coord_fibers else -1
                for e in prev_slot.entities:
                    if e in focal_set:
                        continue
                    if cf0 >= 0 and prev_slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                        continue
                    ec = self._class_sig(substrate.entity_local_sig(prev_slot, scope, e), scope, substrate, witness_attr_locals)
                    if ec is not None:
                        sig_counts[ec] = sig_counts.get(ec, 0) + 1
                tried = self._tried_motif_setters.get(scope.scope_id, set())
                # Candidate setter actions: prefer distinct UNKNOWN / REMOTE_MUTATOR (`la_c != la`) FIRST,
                # falling back to `la` only when no distinct silent candidate exists (e.g. shared ACT_INTERACT in VaultHeist).
                cand_acts: list[int] = []
                for ra, la_c in sorted(scope.act_to_local.items()):
                    if la_c == la:
                        continue
                    rc = substrate.role_aligner.get_op_role_name(scope, ra)
                    if rc in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR):
                        cand_acts.append(la_c)
                if la not in cand_acts:
                    cand_acts.append(la)
                # Map each parameterized local action to the entity classes it can actually target!
                avail_cls_by_la: dict[int, set[tuple[tuple[int, int], ...]]] = {}
                ent_cls_map: dict[int, tuple[tuple[int, int], ...]] = {}
                for e in prev_slot.entities:
                    if e in focal_set:
                        continue
                    if cf0 >= 0 and prev_slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                        continue
                    ec = self._class_sig(substrate.entity_local_sig(prev_slot, scope, e), scope, substrate, witness_attr_locals)
                    if ec is not None:
                        ent_cls_map[e] = ec
                for a_av in prev_slot.raw_state.available_actions:
                    if a_av.args:
                        la_av = scope.act_to_local.get(int(a_av.act_id), -1)
                        ec_av = ent_cls_map.get(int(a_av.args[0]))
                        if la_av >= 0 and ec_av is not None:
                            avail_cls_by_la.setdefault(la_av, set()).add(ec_av)
                # Exclude carryable (ATTACH_ADD) entity classes AND known HELD_MUTATOR / non-goal toggle entity classes
                # from being mistaken for stationary silent setters! Match BOTH exact class AND universal entity-type
                # static attribute(s) (present on >= 90% of entities) so all color variants of ores/tools are excluded!
                excluded_cls: set[tuple[tuple[int, int], ...]] = set()
                # Identify universal static entity-type attributes (present on >= 90% of non-focal entities)
                non_focal_ents = [e for e in prev_slot.entities if e not in focal_set]
                attr_pres_cnt: dict[int, int] = {}
                for e_nf in non_focal_ents:
                    for raw_a in prev_slot.disc.get(e_nf, {}):
                        la_nf = scope.attr_to_local.get(int(raw_a), -1)
                        if la_nf >= 0:
                            attr_pres_cnt[la_nf] = attr_pres_cnt.get(la_nf, 0) + 1
                static_set_sc = set(substrate.role_aligner.get_static_tag_attrs(scope))
                n_nf = max(1, len(non_focal_ents))
                univ_kind_las = {
                    la_nf for la_nf, c_nf in attr_pres_cnt.items()
                    if c_nf >= int(0.9 * n_nf) and (not static_set_sc or la_nf in static_set_sc)
                }

                def _kind_key(sig_t: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
                    if not univ_kind_las:
                        return ()
                    return tuple((a_k, v_k) for a_k, v_k in sig_t if a_k in univ_kind_las)

                excluded_kinds: set[tuple[tuple[int, int], ...]] = set()
                v_kind = _kind_key(raw_vsig)
                if v_kind:
                    excluded_kinds.add(v_kind)

                for a_av in prev_slot.raw_state.available_actions:
                    if a_av.args and substrate.role_aligner.get_op_role_name(scope, a_av.act_id) in (OP_ROLE_ATTACH_ADD, OP_ROLE_ATTACH_DEL):
                        ec_av = ent_cls_map.get(int(a_av.args[0]))
                        if ec_av is not None:
                            excluded_cls.add(ec_av)
                            kk = _kind_key(ec_av)
                            if kk:
                                excluded_kinds.add(kk)
                for sl_ex in substrate.slots.values():
                    if sl_ex.scope_id != scope.scope_id:
                        continue
                    if sl_ex.effect_kind == "struct_edge" and (sl_ex.pres_change < 0 or sl_ex.add_rels_local):
                        for psg in sl_ex.pos_target_sigs:
                            ec_s = self._class_sig(psg, scope, substrate, witness_attr_locals)
                            if ec_s is not None:
                                excluded_cls.add(ec_s)
                            kk = _kind_key(psg)
                            if kk:
                                excluded_kinds.add(kk)
                    elif sl_ex.effect_kind == "disc_overwrite" and sl_ex.target_role in ("held", "front") and sl_ex.n_pos >= 1:
                        for psg in sl_ex.pos_target_sigs:
                            ec_s = self._class_sig(psg, scope, substrate, witness_attr_locals)
                            if ec_s is not None and ec_s != v_cls:
                                excluded_cls.add(ec_s)
                                kk = _kind_key(psg)
                                if kk:
                                    excluded_kinds.add(kk)

                chosen: tuple[int, tuple[tuple[int, int], ...]] | None = None
                for la_c in cand_acts:
                    allowed_sc = avail_cls_by_la.get(la_c)
                    for sc, cnt in sorted(sig_counts.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0])):
                        if sc == v_cls or cnt > 2 or sc in excluded_cls:
                            continue
                        kk_sc = _kind_key(sc)
                        if kk_sc and kk_sc in excluded_kinds:
                            continue
                        if allowed_sc is not None and sc not in allowed_sc:
                            continue
                        if (la, la_c, sc) in tried:
                            continue
                        chosen = (la_c, sc)
                        break
                    if chosen is not None:
                        break
                if chosen is None:
                    continue
                setter_la, setter_cls = chosen
                gated_slot_id = -1
                for sl in substrate.slots.values():
                    if sl.scope_id == scope.scope_id and sl.local_act == la and sl.effect_kind == "disc_overwrite" and sl.target_role != "focal":
                        gated_slot_id = sl.slot_id
                        break
                ls = self._next_slot()
                if ls < 0:
                    return None
                spec = LatentVarSpec(
                    lat_slot=ls,
                    scope_id=scope.scope_id,
                    kind="setter",
                    name=f"LatentMotif_Setter(act={setter_la}->gate={la})",
                    gated_local_act=la,
                    gated_slot_id=gated_slot_id,
                    gated_target_sig=v_cls,
                    entity_scoped=False,
                    prior_p0=motif.prior_p0,
                    setter_local_act=setter_la,
                    setter_target_sig=setter_cls,
                    is_parity=motif.is_parity_toggle,
                    diag_local_act=la,
                    log_bf=0.0,
                    provisional=True,
                )
                self.specs[ls] = spec
                self.beliefs[(ls, -1)] = 0.05
                if gated_slot_id in substrate.slots and ls not in substrate.slots[gated_slot_id].required_lat_slots:
                    substrate.slots[gated_slot_id].required_lat_slots.append(ls)
                self.stats["motif_activations"] += 1
                return spec

            elif motif.kind == "diagnostic_repair":
                # Only activate diagnostic_repair on an actual effector/locomotor failure (never on silent UNKNOWN/REMOTE actions!)
                if op_role not in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED, OP_ROLE_STATE_TOGGLE):
                    continue
                refuted = self._refuted_repairs_for(scope, substrate, raw_vsig)
                repair_la = -1
                for ra, la_c in sorted(scope.act_to_local.items()):
                    if la_c == la or la_c in refuted:
                        continue
                    rc = substrate.role_aligner.get_op_role_name(scope, ra)
                    if rc in (OP_ROLE_UNKNOWN, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_STATE_TOGGLE):
                        repair_la = la_c
                        break
                if repair_la < 0:
                    continue
                gated_slot_id = -1
                for sl in substrate.slots.values():
                    if sl.scope_id == scope.scope_id and sl.local_act == la:
                        gated_slot_id = sl.slot_id
                        break
                ls = self._next_slot()
                if ls < 0:
                    return None
                diag_sc_m = self._scope_diag_acts.get(scope.scope_id, set())
                use_diag_la = next(iter(sorted(diag_sc_m))) if diag_sc_m else la
                spec = LatentVarSpec(
                    lat_slot=ls,
                    scope_id=scope.scope_id,
                    kind="diagnostic_repair",
                    name=f"LatentMotif_Repair(diag={use_diag_la},rep={repair_la}->gate={la})",
                    gated_local_act=la,
                    gated_slot_id=gated_slot_id,
                    gated_target_sig=v_cls,
                    entity_scoped=True,
                    prior_p0=motif.prior_p0,
                    diag_local_act=use_diag_la,
                    repair_local_act=repair_la,
                    log_bf=0.0,
                    provisional=True,
                )
                self.specs[ls] = spec
                self.beliefs[(ls, v_ent)] = 0.05
                if gated_slot_id in substrate.slots and ls not in substrate.slots[gated_slot_id].required_lat_slots:
                    substrate.slots[gated_slot_id].required_lat_slots.append(ls)
                self.stats["motif_activations"] += 1
                return spec
        return None

    def refresh_ep_predicates(
        self,
        scope: StreamSymbolTable,
        concepts: ConceptInventor,
        role_aligner: RoleAligner,
    ) -> None:
        """Back-fill `active_preds_on_pair` on ephemeral episode histories after a new V1 predicate is promoted."""
        trajs = list(self._ep_trajectories.get(scope.scope_id, ()))
        if self._cur_ep_scope == scope.scope_id and self._cur_ep_steps:
            trajs.append(self._cur_ep_steps)
        for ep in trajs:
            for rec in ep:
                if rec.prev_slot_ref is None:
                    continue
                aps = concepts.materialize_predicates(rec.prev_slot_ref, scope, role_aligner)
                rec.active_preds_on_pair = frozenset(
                    ps for pu, ps, pv in aps
                    if pu == rec.u_ent and (rec.target_ent is None or pv == rec.target_ent)
                )

    def audit_aliased_mode(
        self,
        mode: OperatorSlot,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        v1_max_delta_mdl: float,
        current_bce: float,
        witness_attr_locals: set[int] | None = None,
        transport: TransportEngine | None = None,
    ) -> LatentVarSpec | None:
        """Stage 2a observational screening -> Stage 2b L2 confirmation (or obs fallback) + PSR diagnostic split."""
        if not self.enabled:
            return None
        if not v2_audit_triggered(mode.witnesses, current_bce) or v1_max_delta_mdl >= V1_FAILED_MAX_MDL_NATS:
            return None
        if mode.effect_kind == "translation" and mode.translation_roles == ("focal",):
            return None
        if mode.effect_kind == "disc_overwrite" and mode.target_role in ("focal", "held"):
            return None
        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == mode.local_act and not sp.provisional:
                return None

        self.stats["audits"] += 1
        trajs = list(self._ep_trajectories.get(scope.scope_id, ()))
        if self._cur_ep_scope == scope.scope_id and self._cur_ep_steps:
            trajs.append(list(self._cur_ep_steps))
        if not trajs:
            return None

        la_gated = mode.local_act
        req_preds = set(mode.required_pred_slots)
        attempts: list[tuple[int, int, _EpisodeStepRecord, list[_EpisodeStepRecord]]] = []
        for ep_i, ep in enumerate(trajs):
            for t_i, rec in enumerate(ep):
                if rec.local_act != la_gated:
                    continue
                if self.use_contact_gating and not rec.contact_ok:
                    continue
                if req_preds and not req_preds.issubset(rec.active_preds_on_pair):
                    continue
                attempts.append((ep_i, t_i, rec, ep[:t_i]))

        n_pos = sum(1 for _, _, r, _ in attempts if r.w_change > 0.5)
        n_neg = sum(1 for _, _, r, _ in attempts if r.w_change <= 0.5)
        has_transferred_setter_motif = any(
            m.kind == "setter" and m.origin_scope != scope.scope_id for m in self.motifs
        )
        min_pos_mode = 3 if has_transferred_setter_motif else 2
        min_neg_req = 1 if (self.use_l2_setter_confirm and mode.n_pos >= min_pos_mode) else 2
        if mode.n_pos < min_pos_mode or n_pos < 2 or n_neg < min_neg_req:
            return None

        # Compute invariant target-class signatures (unified witness_attr_locals!)
        excl_cls_attrs: set[int] = set(substrate.role_aligner.get_mutable_attrs(scope))
        excl_cls_attrs.update(witness_attr_locals or ())
        pos_sigs = [r.target_sig for _, _, r, _ in attempts if r.w_change > 0.5 and r.target_sig is not None]
        pos_sigs_all = list(pos_sigs) + list(mode.pos_target_sigs)
        if pos_sigs_all:
            vals_by_attr: dict[int, set[int]] = {}
            for psg in pos_sigs_all:
                for a_k, v_k in psg:
                    if a_k not in excl_cls_attrs:
                        vals_by_attr.setdefault(a_k, set()).add(v_k)
            const_attrs = [a_k for a_k, vs in vals_by_attr.items() if len(vs) == 1]
            if const_attrs:
                for a_k, vs in vals_by_attr.items():
                    if len(vs) >= 2:
                        excl_cls_attrs.add(a_k)

        def _sig_class(sig: tuple[tuple[int, int], ...] | None) -> tuple[tuple[int, int], ...] | None:
            if sig is None:
                return None
            filt = tuple((a, v) for a, v in sig if a not in excl_cls_attrs)
            return filt if filt else sig

        gated_sig = max(set(pos_sigs), key=pos_sigs.count) if pos_sigs else None
        gated_cls = _sig_class(gated_sig)

        cls_counts: dict[tuple[tuple[int, int], ...], int] = {}
        last_slot = substrate.filter._last_slot
        if last_slot is not None and last_slot.scope_id == scope.scope_id:
            focal_set_l = set(last_slot.focal_entities)
            cf0_l = last_slot.coord_fibers[0] if last_slot.coord_fibers else -1
            for e_l in last_slot.entities:
                if e_l in focal_set_l:
                    continue
                if cf0_l >= 0 and last_slot.pres.get(e_l, {}).get(cf0_l, 0.0) < 0.5:
                    continue
                sc_l = _sig_class(substrate.entity_local_sig(last_slot, scope, e_l))
                if sc_l is not None:
                    cls_counts[sc_l] = cls_counts.get(sc_l, 0) + 1

        if gated_cls is not None and mode.target_role != "focal":
            sig_attempts = [a for a in attempts if _sig_class(a[2].target_sig) == gated_cls]
            if sum(1 for _, _, r, _ in sig_attempts if r.w_change > 0.5) >= 2 and sum(1 for _, _, r, _ in sig_attempts if r.w_change <= 0.5) >= min_neg_req:
                attempts = sig_attempts
            else:
                return None

        # -----------------------------------------------------------------
        # Stage 2a: Observational Provisional Setter Screening
        # -----------------------------------------------------------------
        gated_raw = scope.raw_act_for_local(la_gated)
        gated_role = substrate.role_aligner.get_op_role_name(scope, gated_raw) if gated_raw is not None else OP_ROLE_UNKNOWN

        cand_setters: set[tuple[int, tuple[tuple[int, int], ...] | None]] = set()
        for _, _, _rec, prefix in attempts:
            for pr in prefix:
                if pr.local_act >= 0 and (not self.use_contact_gating or pr.contact_ok):
                    cand_setters.add((pr.local_act, _sig_class(pr.target_sig)))

        scored_cands: list[tuple[float, int, tuple[tuple[int, int], ...] | None, bool, float, float]] = []
        for s_act, s_cls in sorted(cand_setters, key=lambda x: (x[0], str(x[1]))):
            if s_act == la_gated:
                if s_cls is None or gated_cls is None or s_cls == gated_cls:
                    continue
                if cls_counts and cls_counts.get(s_cls, 0) > 3:
                    continue
            raw_s = scope.raw_act_for_local(s_act)
            s_role = substrate.role_aligner.get_op_role_name(scope, raw_s) if raw_s is not None else OP_ROLE_UNKNOWN
            if s_role in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE, OP_ROLE_GRAPH_MOVE, OP_ROLE_ATTACH_ADD, OP_ROLE_ATTACH_DEL):
                continue

            # Count within-episode `fail -> s_act(s_cls) -> succeed` transitions
            n_interv_flips = 0
            by_ep: dict[int, list[tuple[int, _EpisodeStepRecord]]] = {}
            for ep_i, t_i, rec, _prefix in attempts:
                by_ep.setdefault(ep_i, []).append((t_i, rec))
            for ep_i, ep_recs in by_ep.items():
                ep_full = trajs[ep_i]
                ep_recs.sort(key=lambda x: x[0])
                found_flip = False
                for idx_a in range(len(ep_recs)):
                    t1, r1 = ep_recs[idx_a]
                    if r1.w_change > 0.5:
                        continue
                    for idx_b in range(idx_a + 1, len(ep_recs)):
                        t2, r2 = ep_recs[idx_b]
                        if r2.w_change <= 0.5:
                            continue
                        if _sig_class(r1.target_sig) != _sig_class(r2.target_sig):
                            continue
                        if any(
                            ep_full[ts].local_act == s_act
                            and _sig_class(ep_full[ts].target_sig) == s_cls
                            and (not self.use_contact_gating or ep_full[ts].contact_ok)
                            for ts in range(t1 + 1, t2)
                        ):
                            found_flip = True
                            break
                    if found_flip:
                        break
                if found_flip:
                    n_interv_flips += 1

            for is_parity in (False, True):
                k1 = n1 = k0 = n0 = 0
                for _, _, rec, prefix in attempts:
                    cnt = sum(
                        1 for pr in prefix
                        if pr.local_act == s_act
                        and _sig_class(pr.target_sig) == s_cls
                        and (not self.use_contact_gating or pr.contact_ok)
                    )
                    cond = (cnt % 2 == 1) if is_parity else (cnt >= 1)
                    succ = 1 if rec.w_change > 0.5 else 0
                    if cond:
                        n1 += 1
                        k1 += succ
                    else:
                        n0 += 1
                        k0 += succ
                if n1 < 2 or n0 < min_neg_req:
                    continue
                p_on = k1 / float(n1)
                p_off = k0 / float(n0)
                if p_on < 0.75 or p_off > 0.25:
                    continue
                lbf = beta_binomial_log_bf10(k1, n1, k0, n0)
                score = lbf + (1.0 if n_interv_flips >= 1 else 0.0)
                scored_cands.append((score, s_act, s_cls, is_parity, p_off, lbf))

        scored_cands.sort(key=lambda t: (-t[0], t[1]))

        if self.use_l2_setter_confirm:
            # Stage 2a: Register up to MAX_PROVISIONAL_CANDS (4) provisional candidates for Stage 2b randomized trials!
            existing_keys = {
                (c.scope_id, c.gated_local_act, c.setter_local_act, c.setter_cls, c.is_parity)
                for c in self.provisional_cands.values()
            }
            active_in_scope = sum(1 for c in self.provisional_cands.values() if c.scope_id == scope.scope_id and c.status == "provisional")
            for _sc, s_act, s_cls, is_parity, _poff, _lbf in scored_cands:
                if active_in_scope >= MAX_PROVISIONAL_CANDS:
                    break
                key = (scope.scope_id, la_gated, s_act, s_cls, is_parity)
                if key in existing_keys:
                    continue
                cid = self._next_cand_id
                self._next_cand_id += 1
                self.provisional_cands[cid] = ProvisionalSetterCandidate(
                    cand_id=cid,
                    scope_id=scope.scope_id,
                    gated_local_act=la_gated,
                    gated_slot_id=mode.slot_id,
                    gated_cls=gated_cls,
                    setter_local_act=s_act,
                    setter_cls=s_cls,
                    is_parity=is_parity,
                )
                existing_keys.add(key)
                active_in_scope += 1
                self.stats["provisional_proposed"] += 1

            # Check if any existing provisional candidate for this mode already reached Stage 2b confirmation
            for c in self.get_provisional_cands_for_scope(scope.scope_id):
                if c.gated_local_act != la_gated:
                    continue
                status, lbf_p0, _tau = c.evaluate_confirmation()
                if status == "confirmed":
                    self.stats["l2_trials_confirmed"] += 1
                    return self._promote_spec(
                        scope=scope,
                        substrate=substrate,
                        mode=mode,
                        kind="setter",
                        gated_sig=c.gated_cls,
                        entity_scoped=False,
                        prior_p0=0.0,
                        setter_act=c.setter_local_act,
                        setter_sig=c.setter_cls,
                        is_parity=c.is_parity,
                        diag_act=la_gated,
                        repair_act=-1,
                        log_bf=lbf_p0,
                        confirmed_by_l2=True,
                        transport=transport,
                    )
        else:
            # Ablation `no_l2_setter_confirm_ablation`: promote directly from observational prefix SetterSplit!
            if scored_cands and scored_cands[0][5] > LOG_BF_OBS_THRESHOLD:
                _sc, s_act, s_cls, is_parity, p_off, lbf = scored_cands[0]
                return self._promote_spec(
                    scope=scope,
                    substrate=substrate,
                    mode=mode,
                    kind="setter",
                    gated_sig=gated_cls,
                    entity_scoped=False,
                    prior_p0=float(p_off),
                    setter_act=int(s_act),
                    setter_sig=s_cls,
                    is_parity=bool(is_parity),
                    diag_act=la_gated,
                    repair_act=-1,
                    log_bf=float(lbf),
                    confirmed_by_l2=False,
                    transport=transport,
                )

        # -----------------------------------------------------------------
        # Hypothesis Class 2: `DiagnosticTestSplit` (1-Step PSR Core Test + Repair)
        # -----------------------------------------------------------------
        if n_pos < 3 or n_neg < 3:
            return None

        def _is_locomotor_act(la_cand: int) -> bool:
            raw_c = scope.raw_act_for_local(la_cand)
            if raw_c is None:
                return False
            r_c = substrate.role_aligner.get_op_role_name(scope, raw_c)
            if r_c in (
                OP_ROLE_EGO_TURN,
                OP_ROLE_TRANS_SINGLE,
                OP_ROLE_TRANS_COUPLED,
                OP_ROLE_GRAPH_MOVE,
                OP_ROLE_ATTACH_ADD,
                OP_ROLE_ATTACH_DEL,
                OP_ROLE_HELD_MUTATOR,
            ):
                return True
            if gated_role == OP_ROLE_ATTACH_ADD and r_c == OP_ROLE_ATTACH_DEL:
                return True
            return False

        cand_repairs: set[int] = set()
        cand_diags: set[int] = {la_gated}
        for ep in trajs:
            for rec in ep:
                if rec.local_act >= 0 and rec.local_act != la_gated and not _is_locomotor_act(rec.local_act):
                    cand_repairs.add(rec.local_act)
                    cand_diags.add(rec.local_act)

        best_diag: dict[str, Any] | None = None
        best_diag_bf = LOG_BF_OBS_THRESHOLD

        for d_act in sorted(cand_diags):
            if d_act == la_gated:
                continue
            k1 = n1 = k0 = n0 = 0
            for _, _, rec, prefix in attempts:
                diag_recs = [
                    pr for pr in prefix
                    if pr.local_act == d_act and (rec.target_ent is None or pr.target_ent == rec.target_ent)
                ]
                if not diag_recs:
                    continue
                last_d = diag_recs[-1]
                has_repair_after = any(
                    pr.local_act != d_act and pr.local_act != la_gated and not _is_locomotor_act(pr.local_act)
                    for pr in prefix[prefix.index(last_d) + 1 :]
                )
                if has_repair_after:
                    continue
                succ = 1 if rec.w_change > 0.5 else 0
                if last_d.reward > 0.0:
                    n1 += 1
                    k1 += succ
                else:
                    n0 += 1
                    k0 += succ
            if n1 < 2 or n0 < 2:
                continue
            lbf = beta_binomial_log_bf10(k1, n1, k0, n0)
            if lbf > best_diag_bf and (k1 / float(n1)) >= 0.80 and (k0 / float(n0)) <= 0.25:
                # Find partner repair action
                rep_best = -1
                rep_best_bf = -1.0
                for r_act in sorted(cand_repairs):
                    if r_act == d_act:
                        continue
                    rk1 = rn1 = rk0 = rn0 = 0
                    for _, _, rec, prefix in attempts:
                        did_r = any(
                            pr.local_act == r_act and (rec.target_ent is None or pr.target_ent == rec.target_ent)
                            for pr in prefix
                        )
                        succ = 1 if rec.w_change > 0.5 else 0
                        if did_r:
                            rn1 += 1
                            rk1 += succ
                        else:
                            rn0 += 1
                            rk0 += succ
                    if rn1 >= 2 and (rk1 / float(rn1)) >= 0.80:
                        rbf = beta_binomial_log_bf10(rk1, rn1, rk0, max(1, rn0)) if rn0 >= 1 else 2.0
                        if rbf > rep_best_bf:
                            rep_best_bf = rbf
                            rep_best = r_act
                if rep_best >= 0:
                    best_diag_bf = lbf
                    best_diag = {
                        "diag_act": d_act,
                        "repair_act": rep_best,
                        "prior_p0": n1 / float(max(1, n1 + n0)),
                        "log_bf": lbf,
                    }

        # 2b. Partner repair operator `r_act(v)` flipping `0 -> 1` (paired within-episode intervention!)
        refuted_reps = self._refuted_repairs_for(scope, substrate, gated_sig)
        best_diag_recency = 1e9
        for r_act in sorted(cand_repairs):
            if r_act in refuted_reps:
                continue
            k_rep = n_rep = k_unrep_fail = n_unrep_fail = 0
            k_before_in_rep_ep = n_before_in_rep_ep = 0
            k_after_in_rep_ep = n_after_in_rep_ep = 0
            k_init = n_init = 0
            recency_gaps: list[int] = []
            for ep_i, _t_i, rec, prefix in attempts:
                ent = rec.target_ent
                ep_full = trajs[ep_i]
                ep_had_rep = any(st.local_act == r_act and (ent is None or st.target_ent == ent) for st in ep_full)
                rep_indices = [idx for idx, pr in enumerate(prefix) if pr.local_act == r_act and (ent is None or pr.target_ent == ent)]
                rep_before = bool(rep_indices)
                fail_before = any(
                    pr.local_act == la_gated and (ent is None or pr.target_ent == ent) and pr.w_change <= 0.5
                    for pr in prefix
                )
                succ = 1 if rec.w_change > 0.5 else 0
                if rep_before:
                    n_rep += 1
                    k_rep += succ
                    if succ == 1:
                        recency_gaps.append(len(prefix) - rep_indices[-1])
                    if ep_had_rep:
                        n_after_in_rep_ep += 1
                        k_after_in_rep_ep += succ
                else:
                    n_init += 1
                    k_init += succ
                    if ep_had_rep:
                        n_before_in_rep_ep += 1
                        k_before_in_rep_ep += succ
                    if fail_before:
                        n_unrep_fail += 1
                        k_unrep_fail += succ

            mean_gap = (sum(recency_gaps) / float(len(recency_gaps))) if recency_gaps else 999.0

            if n_after_in_rep_ep >= 3 and n_before_in_rep_ep >= 3:
                lbf_pair = beta_binomial_log_bf10(k_after_in_rep_ep, n_after_in_rep_ep, k_before_in_rep_ep, n_before_in_rep_ep)
                p_after = k_after_in_rep_ep / float(n_after_in_rep_ep)
                p_before = k_before_in_rep_ep / float(n_before_in_rep_ep)
                if p_after >= 0.85 and p_before <= 0.20 and (
                    lbf_pair > best_diag_bf + 0.05
                    or (abs(lbf_pair - best_diag_bf) <= 0.05 and lbf_pair > LOG_BF_OBS_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf_pair
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, k_init / float(max(1, n_init)))),
                        "log_bf": lbf_pair,
                    }

            if n_rep >= 2 and n_unrep_fail >= 2:
                lbf_r = beta_binomial_log_bf10(k_rep, n_rep, k_unrep_fail, n_unrep_fail)
                p_on = k_rep / float(n_rep)
                p_off = k_unrep_fail / float(n_unrep_fail)
                if p_on >= 0.85 and p_off <= 0.20 and (
                    lbf_r > best_diag_bf + 0.05
                    or (abs(lbf_r - best_diag_bf) <= 0.05 and lbf_r > LOG_BF_OBS_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf_r
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, k_init / float(max(1, n_init)))),
                        "log_bf": lbf_r,
                    }

            if n_rep >= 3 and n_init >= 3:
                lbf_cross = beta_binomial_log_bf10(k_rep, n_rep, k_init, n_init)
                p_on = k_rep / float(n_rep)
                p_off = k_init / float(n_init)
                if p_on >= 0.90 and p_off <= 0.60 and (
                    lbf_cross > best_diag_bf + 0.05
                    or (abs(lbf_cross - best_diag_bf) <= 0.05 and lbf_cross > LOG_BF_OBS_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf_cross
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, k_init / float(max(1, n_init)))),
                        "log_bf": lbf_cross,
                    }

        if best_diag is not None:
            return self._promote_spec(
                scope=scope,
                substrate=substrate,
                mode=mode,
                kind="diagnostic_repair",
                gated_sig=gated_cls,
                entity_scoped=True,
                prior_p0=float(best_diag["prior_p0"]),
                setter_act=-1,
                setter_sig=None,
                is_parity=False,
                diag_act=int(best_diag["diag_act"]),
                repair_act=int(best_diag["repair_act"]),
                log_bf=float(best_diag["log_bf"]),
                confirmed_by_l2=True,
                transport=transport,
            )

        return None

    def _promote_spec(
        self,
        *,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        mode: OperatorSlot,
        kind: Literal["setter", "diagnostic_repair"],
        gated_sig: tuple[tuple[int, int], ...] | None,
        entity_scoped: bool,
        prior_p0: float,
        setter_act: int,
        setter_sig: tuple[tuple[int, int], ...] | None,
        is_parity: bool,
        diag_act: int,
        repair_act: int,
        log_bf: float,
        confirmed_by_l2: bool,
        transport: TransportEngine | None = None,
    ) -> LatentVarSpec | None:
        # Upgrade existing provisional spec if present
        reuse_ls = -1
        for ls_ex, sp_ex in self.specs.items():
            if sp_ex.scope_id == scope.scope_id and sp_ex.gated_local_act == mode.local_act:
                reuse_ls = ls_ex
                break
        ls = reuse_ls if reuse_ls >= 0 else self._next_slot()
        if ls < 0:
            return None
        name = (
            f"LatentSetter(act={setter_act}->gate={mode.local_act})"
            if kind == "setter"
            else f"LatentPSR(diag={diag_act},rep={repair_act}->gate={mode.local_act})"
        )
        spec = LatentVarSpec(
            lat_slot=ls,
            scope_id=scope.scope_id,
            kind=kind,
            name=name,
            gated_local_act=mode.local_act,
            gated_slot_id=mode.slot_id,
            gated_target_sig=gated_sig,
            entity_scoped=entity_scoped,
            prior_p0=prior_p0,
            setter_local_act=setter_act,
            setter_target_sig=setter_sig,
            is_parity=is_parity,
            diag_local_act=diag_act,
            repair_local_act=repair_act,
            log_bf=log_bf,
            provisional=False,
            confirmed_by_l2=confirmed_by_l2,
        )
        self.specs[ls] = spec
        if ls not in mode.required_lat_slots:
            mode.required_lat_slots.append(ls)

        raw_g = scope.raw_act_for_local(mode.local_act)
        g_role = substrate.role_aligner.get_op_role_name(scope, raw_g) if raw_g is not None else OP_ROLE_UNKNOWN
        s_la = setter_act if kind == "setter" else repair_act
        raw_s = scope.raw_act_for_local(s_la) if s_la >= 0 else None
        s_role = substrate.role_aligner.get_op_role_name(scope, raw_s) if raw_s is not None else OP_ROLE_UNKNOWN
        motif = LatentCausalMotif(
            kind=kind,
            setter_op_role=s_role,
            setter_target_role="RARE_ENTITY" if setter_sig is not None else "TARGET_ENTITY",
            gated_op_role=g_role,
            is_parity_toggle=is_parity,
            prior_p0=prior_p0,
            origin_scope=scope.scope_id,
        )
        if not any(m.kind == motif.kind and m.origin_scope == motif.origin_scope and m.gated_op_role == motif.gated_op_role for m in self.motifs):
            self.motifs.append(motif)

        if transport is not None:
            mk = motif.motif_key()
            transport.record_locus_observation(
                mk,
                LOCUS_PRIOR_P0,
                scope.scope_id,
                positive=(prior_p0 >= 0.5),
                count=3,
            )
            transport.record_locus_observation(
                mk,
                LOCUS_SETTER_BINDING,
                scope.scope_id,
                signature=f"{s_role}:{is_parity}",
                count=3,
            )

        if kind == "setter":
            self.stats["promoted_setter"] += 1
        else:
            self.stats["promoted_diagnostic"] += 1
        return spec

    # -------------------------------------------------------------------------
    # Deterministic Structural Equations `M_hat = (f_Z, f_S)` & Exact Abduction (§2.2.4)
    # -------------------------------------------------------------------------

    def is_trajectory_deterministic_abducible(
        self,
        trace_steps: list[Any],
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
    ) -> tuple[bool, list[LatentVarSpec]]:
        """Strict §2.2.4 scope gate: deterministic non-episodic transitions only; abstains otherwise."""
        if not trace_steps:
            self.stats["abduction_abstentions"] += 1
            return False, []
        # Abstain in any episodic scope (e.g. SymbolicAlchemy)
        scope_modes = [
            sl for sl in substrate.slots.values()
            if sl.kind == "operator" and sl.scope_id == scope.scope_id
        ]
        if any(sl.is_episodic for sl in scope_modes):
            self.stats["abduction_abstentions"] += 1
            return False, []

        # Verify every invoked operator mode in trace is calibrated & deterministic (n_pos >= 3, consistency >= 0.90)
        for st in trace_steps:
            la = getattr(st, "local_act", -1)
            if la < 0:
                continue
            modes_la = [sl for sl in scope_modes if sl.local_act == la and sl.effect_kind != "noop"]
            if not modes_la:
                continue
            # Check calibrated mode consistency on positive transitions
            if getattr(st, "w_change", 0.0) > 0.5:
                if not any(m.n_pos >= 3 for m in modes_la):
                    self.stats["abduction_abstentions"] += 1
                    return False, []
                # Check if any mode shows unexplained stochasticity after V1/V2 parents
                for m in modes_la:
                    if m.n_pos >= 3 and m.n_neg >= 3 and not m.required_pred_slots and not m.required_lat_slots:
                        p_succ = m.n_pos / float(m.n_pos + m.n_neg)
                        if p_succ < 0.90:
                            self.stats["abduction_abstentions"] += 1
                            return False, []

        active_lats = [
            sp for sp in self.active_specs_for_scope(scope.scope_id)
            if not sp.provisional
        ][:MAX_ACTIVE_LATENTS_ABDUCTION]
        return True, active_lats

    def f_Z_step(
        self,
        z_vec: tuple[int, ...],
        active_latents: list[LatentVarSpec],
        slot_state: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        *,
        sim_state: Any = None,
        planner: Any = None,
    ) -> tuple[int, ...]:
        """Exact deterministic endogenous latent structural equation `z_{t+1} = f_Z(z_t, s_t, a_t)` (§2.2.4)."""
        if not active_latents:
            return ()
        la = scope.act_to_local.get(int(action.act_id), -1)
        if sim_state is not None and planner is not None:
            u, v, contact_ok, vsig = planner.sim_resolve_contact_and_sig(slot_state, sim_state, scope, action)
        else:
            u, v = substrate.resolve_uv_for_action(slot_state, scope, action)
            if v is None and slot_state.coord_fibers and not action.args:
                v = substrate.resolve_front_entity(slot_state, scope)
            contact_ok = substrate.has_contact(slot_state, scope, u, v, require_facing=(not action.args))
            vsig = substrate.entity_local_sig(slot_state, scope, v) if v is not None else None

        nxt = list(z_vec)
        for k, sp in enumerate(active_latents):
            if not contact_ok:
                continue
            if sp.resetter_local_act >= 0 and la == sp.resetter_local_act and self._sig_matches(sp.resetter_target_sig, vsig):
                nxt[k] = 0
            elif sp.kind == "setter" and la == sp.setter_local_act and self._sig_matches(sp.setter_target_sig, vsig):
                nxt[k] = (1 - nxt[k]) if sp.is_parity else 1
            elif sp.kind == "diagnostic_repair" and la == sp.repair_local_act:
                nxt[k] = 1
        return tuple(nxt)

    def abduce_initial_latents(
        self,
        trace_steps: list[Any],
        active_latents: list[LatentVarSpec],
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        planner: Any,
        *,
        eps_lap: float = ABDUCTION_EPS_LAP,
    ) -> dict[tuple[int, ...], float]:
        """Exact `O(|tau| * L_act * 2^{L_act})` posterior abduction `P_hat(Z_0 = z_0 | tau)` (§2.2.4 Step 1)."""
        self.stats["abduction_calls"] += 1
        l_act = len(active_latents)
        if l_act == 0:
            return {(): 1.0}

        log_posts: dict[tuple[int, ...], float] = {}
        for mask in range(1 << l_act):
            z0 = tuple((mask >> k) & 1 for k in range(l_act))
            # Prior P(Z_0 = z_0)
            lp = 0.0
            for k, sp in enumerate(active_latents):
                p0 = max(0.01, min(0.99, float(sp.prior_p0)))
                lp += math.log(p0 if z0[k] == 1 else (1.0 - p0))

            # Deterministic factual latent path z_{t+1}(z_0) = f_Z(z_t(z_0), s_t, a_t)
            zt = z0
            for st in trace_steps:
                # Evaluate 1-step transition match under (s_t, z_t, a_t)
                matched = planner.sim_one_step_matches(
                    st.slot, st.action, st.next_slot, scope, active_latents, zt
                )
                lp += math.log(1.0 - eps_lap if matched else eps_lap)
                zt = self.f_Z_step(zt, active_latents, st.slot, st.action, scope, substrate)
            log_posts[z0] = lp

        mx = max(log_posts.values())
        unnorm = {z0: math.exp(lp - mx) for z0, lp in log_posts.items()}
        denom = sum(unnorm.values())
        return {z0: val / max(denom, 1e-12) for z0, val in unnorm.items()}

    def dump_readable(self) -> dict[str, Any]:
        return {
            "stats": dict(self.stats),
            "latent_vars": [
                {
                    "lat_slot": sp.lat_slot,
                    "scope_id": sp.scope_id,
                    "kind": sp.kind,
                    "name": sp.name,
                    "prior_p0": round(sp.prior_p0, 3),
                    "log_bf": round(sp.log_bf, 3),
                    "provisional": sp.provisional,
                    "confirmed_by_l2": sp.confirmed_by_l2,
                }
                for _, sp in sorted(self.specs.items())
            ],
            "motifs": [m.to_dict() for m in self.motifs],
            "provisional_candidates": [
                {
                    "cand_id": c.cand_id,
                    "scope_id": c.scope_id,
                    "gated_local_act": c.gated_local_act,
                    "setter_local_act": c.setter_local_act,
                    "status": c.status,
                    "treat_outcomes": dict(c.treat_outcomes),
                    "ctrl_outcomes": dict(c.ctrl_outcomes),
                    "last_log_bf_plus0": round(c.last_log_bf_plus0, 3),
                    "last_tau_do": round(c.last_tau_do, 3),
                }
                for _, c in sorted(self.provisional_cands.items())
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "use_l2_setter_confirm": bool(self.use_l2_setter_confirm),
            "use_contact_gating": bool(self.use_contact_gating),
            "agent_seed": int(self.agent_seed),
            "specs": {str(k): v.to_dict() for k, v in sorted(self.specs.items())},
            "motifs": [m.to_dict() for m in self.motifs],
            "stats": dict(self.stats),
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.enabled = bool(d.get("enabled", self.enabled))
        self.use_l2_setter_confirm = bool(d.get("use_l2_setter_confirm", self.use_l2_setter_confirm))
        self.use_contact_gating = bool(d.get("use_contact_gating", self.use_contact_gating))
        self.agent_seed = int(d.get("agent_seed", self.agent_seed))
        self.specs = {int(k): LatentVarSpec.from_dict(v) for k, v in d.get("specs", {}).items()}
        self.motifs = [LatentCausalMotif.from_dict(m) for m in d.get("motifs", ())]
        self.stats = {k: int(v) for k, v in d.get("stats", self.stats).items()}
        self.beliefs.clear()
        self._ep_trajectories.clear()
        self._cur_ep_steps.clear()
        self.provisional_cands.clear()
        self.active_trial = None
        self._ep_trial_used = False
