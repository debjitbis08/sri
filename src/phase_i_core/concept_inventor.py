"""Mechanism `V1` — Composite Relational Predicate Invention (`concept_inventor.py`).

Implements §2.3 of `docs/phase-i1-design.md` (Konidaris et al. 2018; Silver et al. 2023):
  - Triggers ONLY on operator modes with persistent precondition inseparability
    (`n_pos >= 3`, `n_neg >= 3`, `L_BCE > 0.35`).
  - Typed depth-2 combinator grammar strictly over existing relations/attributes + `V_pred(t)`:
      1. `ComposeRel(r1, r2)`: exists w: r1(u, w) and r2(w, v)
      2. `WitnessAttrMatch(r_attach, attr_role)`: exists w: r_attach(u, w) and disc_c(w) == disc_c(v)
      3. `NegatedRoleNeighbor(r_dir, solid_type_mask)`: not exists w in tau_solid: r_dir(v, w)
         (including rotation-invariant direction-aligned `SPATIAL_ADJ_ALIGNED` = `ClearInDir(u, v)`)
  - Exact empirical MDL gate: `DeltaMDL(P) = (NLL(V) - NLL(V U {P})) - 0.5 * Cost_bits(P) >= 2.5 nats`,
    capped at `max_invented_predicates = 24`.
  - Lifts promoted predicates into persistent `RolePredicateSpec`s indexed by `RoleSignature`s
    for zero-shot cross-domain binding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Protocol

from src.general_core.types import (
    derived_rel_adj_neg,
    derived_rel_adj_pos,
    derived_rel_same_coord,
    is_derived_rel,
)
from .role_aligner import (
    ATTR_ROLE_MUTABLE_STATE,
    ATTR_ROLE_STATIC_TAG,
    REL_ROLE_ATTACHMENT_DEG1,
    REL_ROLE_SPATIAL_ADJ,
    RoleAligner,
    StreamSymbolTable,
    VIRTUAL_PRES_ATTACH_REL,
)
from .substrate import (
    BeliefSlotState,
    MAX_PRED_SLOTS,
    OperatorSlot,
    PhaseISubstrate,
)

LAMBDA_PRED = 0.5
DELTA_MDL_PROMOTE_NATS = 2.5
V1_FAILED_MAX_MDL_NATS = 1.0
PRECOND_BCE_TRIGGER = 0.35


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
    # Concrete bindings per scope_id -> dict with scope-local IDs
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


class PredicateStateAccessor(Protocol):
    """Read-only state protocol shared by snapshot auditing (`V1`) and `_SimState` planning (`WA*`)."""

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
    """Single shared typed `V1` predicate AST interpreter (used by both `ConceptInventor` and `UnifiedBeliefPlanner`)."""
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
        al = binding["attach_local"]
        atl = binding["attr_local"]
        target_lv = binding["val_local"]
        raw_a = scope.raw_attr_for_local(atl)
        raw_r = scope.raw_rel_for_local(al)
        if raw_a is None or raw_r is None or raw_r == VIRTUAL_PRES_ATTACH_REL:
            return False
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
    """Mechanism `V1` — MDL-gated composite relational predicate inventor & role binder."""

    def __init__(self, *, enabled: bool = True, max_predicates: int = MAX_PRED_SLOTS) -> None:
        self.enabled = bool(enabled)
        self.max_predicates = int(max_predicates)
        self.specs: dict[int, RolePredicateSpec] = {}  # pred_slot -> RolePredicateSpec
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

    def bind_to_scope(
        self,
        scope: StreamSymbolTable,
        role_aligner: RoleAligner,
    ) -> list[int]:
        """Bind existing role-lifted `RolePredicateSpec`s zero-shot into `scope`."""
        if not self.enabled or not self.specs:
            return []
        newly_bound: list[int] = []
        attach_rels = role_aligner.get_attachment_rels(scope)
        static_attrs = role_aligner.get_static_tag_attrs(scope)
        mutable_attrs = role_aligner.get_mutable_attrs(scope)

        for ps, spec in self.specs.items():
            if scope.scope_id in spec.scope_bindings:
                continue
            if spec.kind == "WitnessAttrMatch":
                if attach_rels and (static_attrs or mutable_attrs):
                    # Bind against all static tag attrs (checking first matching non-type or all static attrs)
                    cand_attrs = static_attrs if static_attrs else mutable_attrs
                    spec.scope_bindings[scope.scope_id] = {
                        "kind": "WitnessAttrMatch",
                        "attach_locals": list(attach_rels),
                        "attr_locals": list(cand_attrs),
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
                # Bind if matching containment/attachment relations exist in scope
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
        kind = binding["kind"]
        if kind == "WitnessAttrMatch":
            # Support multi-attr binding (when zero-shot bound before exact color-attr disambiguation,
            # require matching on the bound attr_local or any static attr that differs from type-only)
            if "attach_local" in binding and "attr_local" in binding:
                return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))
            for al in binding.get("attach_locals", ()):
                for atl in binding.get("attr_locals", ()):
                    if _eval_candidate_on_snapshot(
                        {"kind": "WitnessAttrMatch", "attach_local": al, "attr_local": atl},
                        snap,
                        scope,
                        u,
                        v,
                    ):
                        return True
            return False
        if kind == "NegatedRoleNeighbor":
            if spec.role_args and spec.role_args[0] == "SPATIAL_ADJ_ALIGNED":
                return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))
            return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))
        if kind == "ExistsAttachedWithTag":
            return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))
        if kind == "ComposeRel":
            if "r1_raw" in binding and "r2_raw" in binding:
                return bool(_eval_candidate_on_snapshot(binding, snap, scope, u, v))
            return False
        return False

    def materialize_predicates(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        role_aligner: RoleAligner,
    ) -> frozenset[tuple[int, int, int]]:
        """Materialize all scope-bound invented predicates `V_pred(t)` onto `slot_state`."""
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
        attach_rels = role_aligner.get_attachment_rels(scope)
        # Also include any base relation that appeared in witnesses with focal as src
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

        # 1b. ExistsAttachedWithTag(r_attach, attr, val): standard ILP existential witness typing
        #     `exists w != v: r_attach(u, w) & disc_c(w) == val` over Attachment_deg1 roles on non-spatial graphs.
        if not scope.coord_dims and attach_rels:
            pos_attached_vals: set[tuple[int, int, int]] = set()
            for w in witnesses:
                if w["y"] != 1:
                    continue
                u_w = w["u"]
                v_w = w["v"]
                for al in attach_rels:
                    raw_r = scope.raw_rel_for_local(al)
                    if raw_r is None or raw_r == VIRTUAL_PRES_ATTACH_REL:
                        continue
                    for s_e, r_e, d_e in w["base_edges"]:
                        if s_e == u_w and r_e == raw_r and d_e != u_w and d_e != v_w:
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
                        "role_args": (REL_ROLE_ATTACHMENT_DEG1, ATTR_ROLE_STATIC_TAG, f"v={lv}"),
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

        # 3. ComposeRel(r1, r2) over active base relations + spatial adjacency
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
        substrate: PhaseISubstrate,
    ) -> tuple[RolePredicateSpec | None, float, float]:
        """Audit an operator mode for precondition inseparability and invent `V1` predicate if needed.

        Returns `(promoted_spec_or_None, max_delta_mdl, current_bce)`.
        """
        witnesses = mode.witnesses
        n_pos = sum(1 for w in witnesses if w["y"] == 1)
        n_neg = sum(1 for w in witnesses if w["y"] == 0)
        if n_pos < 2 or n_neg < 2:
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

        # Compute current precondition BCE using existing active predicates + latent beliefs + consumed operands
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
        if eff_bce <= PRECOND_BCE_TRIGGER:
            return None, 0.0, cur_bce

        if not self.enabled:
            return None, 0.0, cur_bce

        self.stats["audits"] += 1

        # Track best candidate per distinct `kind` (from BOTH reused specs and fresh enumeration)
        # so conjunctive 2-precondition modes (e.g., `ComposeRel` & `ExistsAttachedWithTag`)
        # can be discovered cleanly under exact joint MDL when neither single predicate suffices alone.
        best_by_kind: dict[str, tuple[float, int | None, dict[str, Any], float, list[int]]] = {}

        # First check if an ALREADY-invented RolePredicateSpec (transferred from an earlier scope!)
        # explains this mode without needing a duplicate slot!
        self.bind_to_scope(scope, substrate.role_aligner)
        for ps, spec in self.specs.items():
            if scope.scope_id not in spec.scope_bindings:
                continue
            if ps in mode.required_pred_slots:
                continue
            # Never attach WitnessAttrMatch, ExistsAttachedWithTag, or NegatedRoleNeighbor onto structural edge modes!
            if spec.kind in ("WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag") and mode.effect_kind == "struct_edge":
                continue
            aug_groups: dict[tuple[int, ...], list[int]] = {}
            pos_true = 0
            pvals_r: list[int] = []
            b_spec = spec.scope_bindings[scope.scope_id]
            for w in witnesses:
                u = w["u"]
                v = w["v"]
                # Evaluate directly on snapshot (in case witness was recorded before binding)
                if b_spec["kind"] == "WitnessAttrMatch" and "attach_locals" in b_spec:
                    pval = int(
                        any(
                            _eval_candidate_on_snapshot(
                                {"kind": "WitnessAttrMatch", "attach_local": al, "attr_local": atl},
                                w,
                                scope,
                                u,
                                v,
                            )
                            for al in b_spec["attach_locals"]
                            for atl in b_spec["attr_locals"]
                        )
                    )
                else:
                    pval = _eval_candidate_on_snapshot(b_spec, w, scope, u, v)
                pvals_r.append(pval)
                if w["y"] == 1 and pval == 1:
                    pos_true += 1
                key_bits = _base_key_bits(w)
                key_bits.append(pval)
                aug_groups.setdefault(tuple(key_bits), []).append(w["y"])
            if pos_true < max(2, int(0.65 * n_pos)):
                continue
            aug_nll = _bernoulli_group_nll(aug_groups, alpha=0.15)
            dmdl = (base_nll - aug_nll) - LAMBDA_PRED * 1.0  # Reuse cost is lower!
            prev_k = best_by_kind.get(spec.kind)
            if prev_k is None or dmdl > prev_k[0]:
                best_by_kind[spec.kind] = (dmdl, ps, b_spec, 1.0, pvals_r)
            if dmdl >= DELTA_MDL_PROMOTE_NATS:
                if ps not in mode.required_pred_slots:
                    mode.required_pred_slots.append(ps)
                # Refine WitnessAttrMatch binding to the exact winning attr if multi-attr
                if b_spec["kind"] == "WitnessAttrMatch" and "attach_locals" in b_spec:
                    self._refine_witness_binding(spec, scope, witnesses, base_nll)
                return spec, dmdl, eff_bce

        # Enumerate fresh depth-2 combinator candidates (require >= 3 pos & >= 3 neg for brand-new invention)
        if n_pos < 3 or n_neg < 3:
            return None, 0.0, eff_bce
        cands = self._enumerate_candidates(scope, substrate.role_aligner, witnesses)
        best_cand: dict[str, Any] | None = None
        best_dmdl = -1e9

        for cand in cands:
            # Never promote WitnessAttrMatch, ExistsAttachedWithTag, or NegatedRoleNeighbor onto structural edge modes!
            if cand["kind"] in ("WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag") and mode.effect_kind == "struct_edge":
                continue
            self.stats["candidates_scored"] += 1
            aug_groups = {}
            pos_true = 0
            pvals_c: list[int] = []
            for w in witnesses:
                u = w["u"]
                v = w["v"]
                pval = _eval_candidate_on_snapshot(cand, w, scope, u, v)
                pvals_c.append(pval)
                if w["y"] == 1 and pval == 1:
                    pos_true += 1
                key_bits = _base_key_bits(w)
                key_bits.append(pval)
                aug_groups.setdefault(tuple(key_bits), []).append(w["y"])
            # A genuine positive precondition must hold on most positive witnesses!
            if pos_true < max(2, int(0.65 * n_pos)):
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
            return sp_new

        if best_cand is not None and best_dmdl >= DELTA_MDL_PROMOTE_NATS:
            sp_out = _promote_one(None, best_cand, best_dmdl)
            return sp_out, best_dmdl, eff_bce

        # Exact 2-conjunct MDL check across distinct predicate kinds (at most 4 choose 2 = 6 pairs):
        # catches modes gated by two simultaneous preconditions whose failure modes are mixed in witnesses.
        kind_items = list(best_by_kind.values())
        if len(kind_items) >= 2:
            best_pair_dmdl = -1e9
            best_pair: tuple[tuple[float, int | None, dict[str, Any], float, list[int]], tuple[float, int | None, dict[str, Any], float, list[int]]] | None = None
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
        """Return exact local attribute(s) shared between held witness `w` and target `v` (where other static attrs differ)."""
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
