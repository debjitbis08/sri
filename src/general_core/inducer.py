"""Engine 1: OrthogonalRuleAndGoalInducer.

Implements Section 4.1.1-4.1.4 of `docs/phase-h-general-core-reset.md`:
  - Online outcome clustering (`OR` mode separation) over discrete & continuous deltas;
  - Focused variable lifting (`<= 6` vars, `<= 2` hops default; expandable under Stage R1);
  - 2-literal witness specialization solving FOIL myopia on existential chains;
  - Orthogonal 2x2 `{PERSISTENT, EPISODIC} x {COMMITTED, UNCERTAIN}` knowledge matrix with
    explicit promotion, reopening, and cross-episode latent-parameter scope splitting;
  - Open-world unstructured null hypothesis `h_0` with MDL posterior `w_0` separating
    insufficient evidence from unrealizability and driving the 3-stage recovery ladder:
    R1 (scoped language expansion) -> R2 (Pasula stochastic operator) -> R3 (`UNTRUSTED`).
  - Domain-general reward model induction for `"maximize_reward"` tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Sequence

import numpy as np

from .types import (
    ActionCall,
    EpistemicStatus,
    RelState,
    Scope,
    augment_coord_relations,
    derived_rel_adj_any,
    derived_rel_adj_neg,
    derived_rel_adj_pos,
    derived_rel_same_coord,
    incremental_update_coord_relations,
    is_derived_rel,
    is_ray_rel,
)
from .yoneda import YonedaTypeProfiler


# ---------------------------------------------------------------------------
# Lifted Precondition Literals & Effect Schemas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Literal:
    """Compact lifted precondition literal over lifted variable indices `0..K-1`.

    Supported `kind` values:
      - "disc_eq":           (vi, attr_id, val)
      - "disc_neq":          (vi, attr_id, val)
      - "disc_same":         (vi, vj, attr_id)
      - "edge":              (vi, rel_id, vj)
      - "not_edge":          (vi, rel_id, vj)
      - "not_edge_any_dst":  (vi, rel_id)
      - "not_edge_dst_attr": (vi, rel_id, attr_id, val)
      - "cont_not_at":       (vi, fiber_id, pt_tuple)
      - "neq_var":           (vi, vj)
    """

    kind: str
    args: tuple[Any, ...]

    def referenced_vars(self) -> frozenset[int]:
        if self.kind in ("disc_eq", "disc_neq", "not_edge_any_dst", "not_edge_dst_attr", "cont_not_at"):
            return frozenset((int(self.args[0]),))
        if self.kind in ("disc_same", "neq_var"):
            return frozenset((int(self.args[0]), int(self.args[1])))
        if self.kind in ("edge", "not_edge"):
            return frozenset((int(self.args[0]), int(self.args[2])))
        return frozenset()

    def to_list(self) -> list[Any]:
        out: list[Any] = [self.kind]
        for a in self.args:
            if isinstance(a, tuple):
                out.append(list(a))
            else:
                out.append(a)
        return out

    @classmethod
    def from_list(cls, raw: Sequence[Any]) -> "Literal":
        kind = str(raw[0])
        args: list[Any] = []
        for a in raw[1:]:
            if isinstance(a, list):
                args.append(tuple(float(x) for x in a))
            else:
                args.append(int(a) if isinstance(a, (int, bool)) else a)
        return cls(kind=kind, args=tuple(args))


def eval_literal(lit: Literal, state: RelState, binding: dict[int, int]) -> bool:
    """Evaluate a lifted literal against concrete `state` under `binding: var_idx -> ent_id`."""
    kind = lit.kind
    a = lit.args
    if kind == "disc_eq":
        vi, attr_id, val = a
        ent = binding.get(vi)
        if ent is None:
            return False
        return state.disc_attrs.get(ent, {}).get(attr_id) == val
    if kind == "disc_neq":
        vi, attr_id, val = a
        ent = binding.get(vi)
        if ent is None:
            return False
        ad = state.disc_attrs.get(ent, {})
        return attr_id in ad and ad[attr_id] != val
    if kind == "disc_same":
        vi, vj, attr_id = a
        e1 = binding.get(vi)
        e2 = binding.get(vj)
        if e1 is None or e2 is None:
            return False
        d1 = state.disc_attrs.get(e1, {})
        d2 = state.disc_attrs.get(e2, {})
        return attr_id in d1 and attr_id in d2 and d1[attr_id] == d2[attr_id]
    if kind == "edge":
        vi, rel_id, vj = a
        e1 = binding.get(vi)
        e2 = binding.get(vj)
        if e1 is None or e2 is None:
            return False
        return (e1, rel_id, e2) in state.edges
    if kind == "not_edge":
        vi, rel_id, vj = a
        e1 = binding.get(vi)
        e2 = binding.get(vj)
        if e1 is None or e2 is None:
            return False
        return (e1, rel_id, e2) not in state.edges
    if kind == "not_edge_any_dst":
        vi, rel_id = a
        e1 = binding.get(vi)
        if e1 is None:
            return False
        for s, r, _d in state.edges:
            if s == e1 and r == rel_id:
                return False
        return True
    if kind == "not_edge_dst_attr":
        vi, rel_id, attr_id, val = a
        e1 = binding.get(vi)
        if e1 is None:
            return False
        for s, r, d in state.edges:
            if s == e1 and r == rel_id:
                if state.disc_attrs.get(d, {}).get(attr_id) == val:
                    return False
        return True
    if kind == "cont_not_at":
        vi, fiber_id, pt = a
        e1 = binding.get(vi)
        if e1 is None:
            return False
        vec = state.cont_attrs.get(e1, {}).get(fiber_id)
        if vec is None or len(vec) != len(pt):
            return True
        return any(abs(v - p) > 1e-3 for v, p in zip(vec, pt))
    if kind == "neq_var":
        vi, vj = a
        return binding.get(vi) != binding.get(vj)
    return False


def _match_precond_recursive(
    lits: Sequence[Literal],
    state: RelState,
    binding: dict[int, int],
    unbound_vars: list[int],
    *,
    max_solutions: int = 1,
) -> list[dict[int, int]]:
    """Find valid existential extensions of `binding` satisfying all `lits`."""
    # Check all already-bound literals first (fast prune)
    for lit in lits:
        if all(v in binding for v in lit.referenced_vars()):
            if not eval_literal(lit, state, binding):
                return []

    if not unbound_vars:
        return [dict(binding)]

    # Pick next unbound var that is constrained by an edge from an already-bound var
    chosen_idx = 0
    cand_entities: list[int] | None = None
    for idx, v in enumerate(unbound_vars):
        # Look for edge(bound, r, v) or edge(v, r, bound)
        cands_set: list[int] | None = None
        for lit in lits:
            if lit.kind == "edge":
                sv, r, dv = lit.args
                if dv == v and sv in binding:
                    src_e = binding[sv]
                    hits = [d for s, rr, d in state.edges if s == src_e and rr == r]
                    cands_set = hits if cands_set is None else [x for x in cands_set if x in hits]
                elif sv == v and dv in binding:
                    dst_e = binding[dv]
                    hits = [s for s, rr, d in state.edges if d == dst_e and rr == r]
                    cands_set = hits if cands_set is None else [x for x in cands_set if x in hits]
        if cands_set is not None:
            chosen_idx = idx
            cand_entities = cands_set
            break

    v = unbound_vars[chosen_idx]
    rest = unbound_vars[:chosen_idx] + unbound_vars[chosen_idx + 1 :]
    if cand_entities is None:
        cand_entities = list(state.entities)

    # Deduplicate preserving order (canonical entity order from state.entities)
    ent_order = {e: i for i, e in enumerate(state.entities)}
    unique_cands = sorted(set(cand_entities), key=lambda e: ent_order.get(e, 10**9))

    # Pre-filter by unary disc_eq / disc_neq on v
    unary_lits = [lit for lit in lits if lit.referenced_vars() == frozenset((v,))]

    solutions: list[dict[int, int]] = []
    for e in unique_cands:
        binding[v] = e
        if all(eval_literal(ul, state, binding) for ul in unary_lits):
            sub = _match_precond_recursive(
                lits, state, binding, rest, max_solutions=max_solutions - len(solutions)
            )
            solutions.extend(sub)
            if len(solutions) >= max_solutions:
                break
    binding.pop(v, None)
    return solutions


def match_precond(
    lits: Sequence[Literal],
    state: RelState,
    base_binding: dict[int, int],
    *,
    required_vars: Iterable[int] = (),
    max_solutions: int = 1,
) -> list[dict[int, int]]:
    """Return concrete bindings extending `base_binding` that satisfy all `lits`."""
    all_vars: set[int] = set(required_vars)
    for lit in lits:
        all_vars.update(lit.referenced_vars())
    unbound = sorted(v for v in all_vars if v not in base_binding)
    return _match_precond_recursive(lits, state, dict(base_binding), unbound, max_solutions=max_solutions)


@dataclass(frozen=True)
class EffectSchema:
    """Lifted transition delta signature over core variables `0..n_effect_vars-1`.

    Core variable ordering is canonical:
      0..n_args-1       : `action.args`
      next              : `state.focal_entities` (not already in args)
      next              : other touched entities in canonical delta order
    """

    n_args: int
    n_focal: int
    n_effect_vars: int
    # (vi, attr_id, new_val)
    disc_sets: tuple[tuple[int, int, int], ...] = ()
    # (vi, fiber_id, rounded_delta_vec)
    cont_deltas: tuple[tuple[int, int, tuple[float, ...]], ...] = ()
    # (vi, fiber_id) removed on pickup/consumption
    cont_removes: tuple[tuple[int, int], ...] = ()
    # (vi, fiber_id, ref_vi, offset_vec) added on drop/placement
    cont_adds: tuple[tuple[int, int, int, tuple[float, ...]], ...] = ()
    # (vi, rel_id, vj) non-derived edges added/removed
    edge_adds: tuple[tuple[int, int, int], ...] = ()
    edge_dels: tuple[tuple[int, int, int], ...] = ()
    # vi indices removed from state.entities
    ent_removes: tuple[int, ...] = ()

    def is_empty(self) -> bool:
        return not (
            self.disc_sets
            or self.cont_deltas
            or self.cont_removes
            or self.cont_adds
            or self.edge_adds
            or self.edge_dels
            or self.ent_removes
        )

    def structural_family(self) -> tuple[Any, ...]:
        """Domain-general effect family signature ignoring specific continuous shift magnitudes
        or target discrete values (used to detect episodic latent parameters in Scope Splitting)."""
        return (
            self.n_args,
            self.n_focal,
            self.n_effect_vars,
            tuple((vi, ak) for vi, ak, _ in self.disc_sets),
            tuple((vi, fk, len(dv)) for vi, fk, dv in self.cont_deltas),
            self.cont_removes,
            tuple((vi, fk, rvi) for vi, fk, rvi, _ in self.cont_adds),
            self.edge_adds,
            self.edge_dels,
            self.ent_removes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_args": self.n_args,
            "n_focal": self.n_focal,
            "n_effect_vars": self.n_effect_vars,
            "disc_sets": [list(x) for x in self.disc_sets],
            "cont_deltas": [[vi, fk, list(dv)] for vi, fk, dv in self.cont_deltas],
            "cont_removes": [list(x) for x in self.cont_removes],
            "cont_adds": [[vi, fk, rvi, list(ov)] for vi, fk, rvi, ov in self.cont_adds],
            "edge_adds": [list(x) for x in self.edge_adds],
            "edge_dels": [list(x) for x in self.edge_dels],
            "ent_removes": list(self.ent_removes),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EffectSchema":
        return cls(
            n_args=int(d["n_args"]),
            n_focal=int(d["n_focal"]),
            n_effect_vars=int(d["n_effect_vars"]),
            disc_sets=tuple((int(a), int(b), int(c)) for a, b, c in d["disc_sets"]),
            cont_deltas=tuple((int(vi), int(fk), tuple(float(x) for x in dv)) for vi, fk, dv in d["cont_deltas"]),
            cont_removes=tuple((int(a), int(b)) for a, b in d["cont_removes"]),
            cont_adds=tuple(
                (int(vi), int(fk), int(rvi), tuple(float(x) for x in ov))
                for vi, fk, rvi, ov in d["cont_adds"]
            ),
            edge_adds=tuple((int(a), int(b), int(c)) for a, b, c in d["edge_adds"]),
            edge_dels=tuple((int(a), int(b), int(c)) for a, b, c in d["edge_dels"]),
            ent_removes=tuple(int(x) for x in d["ent_removes"]),
        )


def _motion_aligned_derived_rels(cell: ModeRuleCell, state: RelState) -> set[int]:
    """Return derived unit-step adjacency relation IDs aligned with `cell.effect.cont_deltas`.

    Invariant under signed coordinate axis permutations (Euclidean core-knowledge prior).
    """
    aligned: set[int] = set()
    if not cell.effect.cont_deltas or not state.coord_fibers:
        return aligned
    for _vi, fk, dv in cell.effect.cont_deltas:
        if fk not in state.coord_fibers:
            continue
        f_slot = state.coord_fibers.index(fk)
        nz = [k for k, x in enumerate(dv) if abs(x) > 1e-3]
        if len(nz) == 1:
            k = nz[0]
            if dv[k] > 0:
                aligned.add(derived_rel_adj_pos(f_slot, k))
            else:
                aligned.add(derived_rel_adj_neg(f_slot, k))
    return aligned


def _quantize_delta(vec: tuple[float, ...], step: float = 0.05) -> tuple[float, ...]:
    """Quantize continuous deltas for stable online mode clustering."""
    return tuple(round(round(v / step) * step, 4) for v in vec)


def extract_effect_and_binding(
    prev_state: RelState,
    action: ActionCall,
    next_state: RelState,
) -> tuple[EffectSchema, dict[int, int]]:
    """Extract a canonical lifted `EffectSchema` and its concrete core variable binding."""
    prev_ents = set(prev_state.entities)
    next_ents = set(next_state.entities)

    # Canonical variable assignment: args first, then focal entities not in args
    var_to_ent: dict[int, int] = {}
    ent_to_var: dict[int, int] = {}

    def _intern(eid: int) -> int:
        if eid in ent_to_var:
            return ent_to_var[eid]
        vid = len(var_to_ent)
        var_to_ent[vid] = eid
        ent_to_var[eid] = vid
        return vid

    for a_eid in action.args:
        _intern(a_eid)
    n_args = len(action.args)

    n_focal_added = 0
    for f_eid in prev_state.focal_entities:
        if f_eid not in ent_to_var:
            _intern(f_eid)
            n_focal_added += 1

    # Collect concrete deltas in deterministic order of prev_state.entities
    disc_raw: list[tuple[int, int, int]] = []
    cont_d_raw: list[tuple[int, int, tuple[float, ...]]] = []
    cont_rem_raw: list[tuple[int, int]] = []
    cont_add_raw: list[tuple[int, int, tuple[float, ...]]] = []
    ent_rem_raw: list[int] = []

    for eid in prev_state.entities:
        if eid not in next_ents:
            ent_rem_raw.append(eid)
            continue
        p_disc = prev_state.disc_attrs.get(eid, {})
        n_disc = next_state.disc_attrs.get(eid, {})
        for ak, nv in n_disc.items():
            if p_disc.get(ak) != nv:
                disc_raw.append((eid, ak, nv))
        p_cont = prev_state.cont_attrs.get(eid, {})
        n_cont = next_state.cont_attrs.get(eid, {})
        for fk, pv in p_cont.items():
            if fk not in n_cont:
                cont_rem_raw.append((eid, fk))
            else:
                nv = n_cont[fk]
                if len(pv) == len(nv):
                    dv = tuple(nv[k] - pv[k] for k in range(len(pv)))
                    if max(abs(x) for x in dv) > 1e-4:
                        cont_d_raw.append((eid, fk, _quantize_delta(dv)))
        for fk, nv in n_cont.items():
            if fk not in p_cont:
                cont_add_raw.append((eid, fk, nv))

    prev_base_edges = {e for e in prev_state.edges if not is_derived_rel(e[1])}
    next_base_edges = {e for e in next_state.edges if not is_derived_rel(e[1])}
    ent_order = {e: i for i, e in enumerate(prev_state.entities)}
    edge_adds_raw = sorted(
        next_base_edges - prev_base_edges,
        key=lambda e: (ent_order.get(e[0], 10**9), ent_order.get(e[2], 10**9), e[1]),
    )
    edge_dels_raw = sorted(
        prev_base_edges - next_base_edges,
        key=lambda e: (ent_order.get(e[0], 10**9), ent_order.get(e[2], 10**9), e[1]),
    )

    # Filter out edge deletions that are mere side-effects of entity removal
    rem_set = set(ent_rem_raw)
    edge_dels_raw = [e for e in edge_dels_raw if e[0] not in rem_set and e[2] not in rem_set]

    # Intern all touched entities in canonical order
    disc_sets = tuple((_intern(e), ak, nv) for e, ak, nv in disc_raw)
    cont_deltas = tuple((_intern(e), fk, dv) for e, fk, dv in cont_d_raw)
    cont_removes = tuple((_intern(e), fk) for e, fk in cont_rem_raw)

    cont_adds_list: list[tuple[int, int, int, tuple[float, ...]]] = []
    for e, fk, nv in cont_add_raw:
        vi = _intern(e)
        # Express newly added coord relative to first focal entity possessing this fiber
        ref_vi = -1
        offset = nv
        for f_eid in next_state.focal_entities:
            f_vec = next_state.cont_attrs.get(f_eid, {}).get(fk)
            if f_vec is not None and len(f_vec) == len(nv):
                ref_vi = _intern(f_eid)
                offset = _quantize_delta(tuple(nv[k] - f_vec[k] for k in range(len(nv))))
                break
        cont_adds_list.append((vi, fk, ref_vi, offset))
    cont_adds = tuple(cont_adds_list)

    edge_adds = tuple((_intern(s), r, _intern(d)) for s, r, d in edge_adds_raw if s in prev_ents and d in prev_ents)
    edge_dels = tuple((_intern(s), r, _intern(d)) for s, r, d in edge_dels_raw if s in prev_ents and d in prev_ents)
    ent_removes = tuple(_intern(e) for e in ent_rem_raw)

    schema = EffectSchema(
        n_args=n_args,
        n_focal=n_focal_added,
        n_effect_vars=len(var_to_ent),
        disc_sets=disc_sets,
        cont_deltas=cont_deltas,
        cont_removes=cont_removes,
        cont_adds=cont_adds,
        edge_adds=edge_adds,
        edge_dels=edge_dels,
        ent_removes=ent_removes,
    )
    return schema, var_to_ent


def apply_effect_schema(
    state: RelState,
    effect: EffectSchema,
    binding: dict[int, int],
    *,
    refresh_coords: bool = True,
) -> RelState:
    """Apply a lifted `EffectSchema` to concrete `state` under `binding`, refreshing coord closure."""
    rem_ents = {binding[vi] for vi in effect.ent_removes if vi in binding}
    new_entities = tuple(e for e in state.entities if e not in rem_ents)
    new_focal = tuple(e for e in state.focal_entities if e not in rem_ents)

    new_disc: dict[int, dict[int, int]] = {
        e: dict(state.disc_attrs.get(e, {})) for e in new_entities
    }
    for vi, ak, nv in effect.disc_sets:
        e = binding.get(vi)
        if e is not None and e in new_disc:
            new_disc[e][ak] = nv

    new_cont: dict[int, dict[int, tuple[float, ...]]] = {
        e: dict(state.cont_attrs.get(e, {})) for e in new_entities
    }
    for vi, fk in effect.cont_removes:
        e = binding.get(vi)
        if e is not None and e in new_cont:
            new_cont[e].pop(fk, None)
    for vi, fk, dv in effect.cont_deltas:
        e = binding.get(vi)
        if e is not None and e in new_cont and fk in new_cont[e]:
            pv = new_cont[e][fk]
            if len(pv) == len(dv):
                new_cont[e][fk] = tuple(round(pv[k] + dv[k], 4) for k in range(len(pv)))
    for vi, fk, ref_vi, ov in effect.cont_adds:
        e = binding.get(vi)
        if e is not None and e in new_cont:
            if ref_vi >= 0 and ref_vi in binding:
                ref_e = binding[ref_vi]
                ref_vec = new_cont.get(ref_e, {}).get(fk)
                if ref_vec is not None and len(ref_vec) == len(ov):
                    new_cont[e][fk] = tuple(round(ref_vec[k] + ov[k], 4) for k in range(len(ov)))
                else:
                    new_cont[e][fk] = ov
            else:
                new_cont[e][fk] = ov

    base_edges = {
        (s, r, d)
        for s, r, d in state.edges
        if not is_derived_rel(r) and s not in rem_ents and d not in rem_ents
    }
    for vi, r, vj in effect.edge_dels:
        s, d = binding.get(vi), binding.get(vj)
        if s is not None and d is not None:
            base_edges.discard((s, r, d))
    for vi, r, vj in effect.edge_adds:
        s, d = binding.get(vi), binding.get(vj)
        if s is not None and d is not None and s not in rem_ents and d not in rem_ents:
            base_edges.add((s, r, d))

    out = RelState(
        entities=new_entities,
        disc_attrs=new_disc,
        cont_attrs=new_cont,
        edges=frozenset(base_edges),
        coord_fibers=state.coord_fibers,
        focal_entities=new_focal,
        available_actions=state.available_actions,
        goal=state.goal,
        prompt_tokens=state.prompt_tokens,
        goal_satisfied=None,
    )
    if refresh_coords and out.coord_fibers:
        moved_ents: set[int] = set()
        for vi, _, _ in effect.cont_deltas:
            if vi in binding:
                moved_ents.add(binding[vi])
        for vi, _ in effect.cont_removes:
            if vi in binding:
                moved_ents.add(binding[vi])
        for vi, _, _, _ in effect.cont_adds:
            if vi in binding:
                moved_ents.add(binding[vi])
        moved_ents.update(rem_ents)
        if moved_ents and any(is_derived_rel(r) for _, r, _ in state.edges):
            # Re-attach stationary derived edges then incrementally update moved entities in O(|moved|*N)
            stationary_derived = {
                (s, r, d)
                for s, r, d in state.edges
                if is_derived_rel(r) and s not in moved_ents and d not in moved_ents and s not in rem_ents and d not in rem_ents
            }
            out = RelState(
                entities=out.entities,
                disc_attrs=out.disc_attrs,
                cont_attrs=out.cont_attrs,
                edges=out.edges | frozenset(stationary_derived),
                coord_fibers=out.coord_fibers,
                focal_entities=out.focal_entities,
                available_actions=out.available_actions,
                goal=out.goal,
                prompt_tokens=out.prompt_tokens,
                goal_satisfied=None,
            )
            out = incremental_update_coord_relations(out, moved_ents)
        elif not any(is_derived_rel(r) for _, r, _ in state.edges):
            out = augment_coord_relations(out, include_directional_rays=False)
        else:
            # No coordinates moved — preserve existing derived edges directly (O(1)!)
            stationary_derived = {
                (s, r, d)
                for s, r, d in state.edges
                if is_derived_rel(r) and s not in rem_ents and d not in rem_ents
            }
            out = RelState(
                entities=out.entities,
                disc_attrs=out.disc_attrs,
                cont_attrs=out.cont_attrs,
                edges=out.edges | frozenset(stationary_derived),
                coord_fibers=out.coord_fibers,
                focal_entities=out.focal_entities,
                available_actions=out.available_actions,
                goal=out.goal,
                prompt_tokens=out.prompt_tokens,
                goal_satisfied=None,
            )
    return out


# ---------------------------------------------------------------------------
# Hypotheses, Beams, Witnesses & Knowledge Matrix Cells
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransitionWitness:
    """Compact witness retained in episodic/bounded operator history (capped <= 256)."""

    state: RelState
    action: ActionCall
    base_binding: dict[int, int]  # core vars bound on this transition
    outcome_mode_id: int          # >= 0 for non-empty effect mode, -1 for empty/blocked no-op
    episode_id: int
    reward: float = 0.0


@dataclass
class RuleHypothesis:
    """One candidate lifted rule inside a beam or committed rule store."""

    precond: tuple[Literal, ...]
    n_pos: int = 0
    n_neg: int = 0
    mdl: float = 0.0
    weight: float = 0.0
    p_succ: float = 1.0
    # Optional tabular ground signature used ONLY when `non_lifted_tabular=True` ablation is enabled
    tabular_key: tuple[Any, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "precond": [lit.to_list() for lit in self.precond],
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "mdl": round(self.mdl, 6),
            "weight": round(self.weight, 6),
            "p_succ": round(self.p_succ, 6),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RuleHypothesis":
        return cls(
            precond=tuple(Literal.from_list(x) for x in d["precond"]),
            n_pos=int(d.get("n_pos", 0)),
            n_neg=int(d.get("n_neg", 0)),
            mdl=float(d.get("mdl", 0.0)),
            weight=float(d.get("weight", 0.0)),
            p_succ=float(d.get("p_succ", 1.0)),
        )


@dataclass
class ModeRuleCell:
    """One `(act_id, mode_id)` entry in the orthogonal 2x2 `{PERSISTENT, EPISODIC} x {COMMITTED, UNCERTAIN}` matrix."""

    act_id: int
    mode_id: int
    effect: EffectSchema
    scope: Scope = Scope.PERSISTENT
    status: EpistemicStatus = EpistemicStatus.UNCERTAIN
    # Committed deterministic or stochastic rule when status == COMMITTED
    committed: RuleHypothesis | None = None
    # Active XOR beam {h_1..h_M} (h_0 null weight stored separately in `null_weight`)
    beam: list[RuleHypothesis] = field(default_factory=list)
    null_mdl: float = 0.0
    null_weight: float = 0.5
    # Recovery ladder stage: 0=normal, 1=R1 expanded language, 2=R2 Pasula stochastic, 3=R3 UNTRUSTED
    recovery_stage: int = 0
    untrusted: bool = False
    # Empirical reward statistics when this mode executes
    reward_sum: float = 0.0
    reward_count: int = 0
    # Cross-episode tracking for Scope Splitting
    committed_episode: int = -1
    # Compact witness ring buffer (cleared/bounded; NOT serialized into PERSISTENT disk state)
    witnesses: list[TransitionWitness] = field(default_factory=list)
    # Minimal binding constraints connecting extra effect vars (>= n_args + n_focal) to core vars
    effect_var_links: tuple[Literal, ...] = ()

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.reward_count if self.reward_count > 0 else 0.0

    def to_persistent_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "mode_id": self.mode_id,
            "effect": self.effect.to_dict(),
            "scope": self.scope.value,
            "status": self.status.value,
            "committed": self.committed.to_dict() if self.committed is not None else None,
            "beam": [h.to_dict() for h in self.beam],
            "null_mdl": round(self.null_mdl, 6),
            "null_weight": round(self.null_weight, 6),
            "recovery_stage": self.recovery_stage,
            "untrusted": self.untrusted,
            "reward_sum": round(self.reward_sum, 6),
            "reward_count": self.reward_count,
            "committed_episode": self.committed_episode,
            "effect_var_links": [lit.to_list() for lit in self.effect_var_links],
        }

    @classmethod
    def from_persistent_dict(cls, d: dict[str, Any]) -> "ModeRuleCell":
        return cls(
            act_id=int(d["act_id"]),
            mode_id=int(d["mode_id"]),
            effect=EffectSchema.from_dict(d["effect"]),
            scope=Scope(d["scope"]),
            status=EpistemicStatus(d["status"]),
            committed=RuleHypothesis.from_dict(d["committed"]) if d.get("committed") is not None else None,
            beam=[RuleHypothesis.from_dict(h) for h in d.get("beam", [])],
            null_mdl=float(d.get("null_mdl", 0.0)),
            null_weight=float(d.get("null_weight", 0.5)),
            recovery_stage=int(d.get("recovery_stage", 0)),
            untrusted=bool(d.get("untrusted", False)),
            reward_sum=float(d.get("reward_sum", 0.0)),
            reward_count=int(d.get("reward_count", 0)),
            committed_episode=int(d.get("committed_episode", -1)),
            effect_var_links=tuple(Literal.from_list(x) for x in d.get("effect_var_links", [])),
        )


@dataclass
class EpisodicParamSchema:
    """PERSISTENT structural schema for an episodic latent parameter detected via Scope Splitting.

    Example: `act_id=dip` conditioned on `disc(?v_param, attr_id) == val` produces an
    episode-specific outcome `EffectSchema` chosen from `outcome_domain`.
    """

    act_id: int
    param_var: int
    param_attr: int
    effect_family: tuple[Any, ...]
    outcome_domain: list[EffectSchema] = field(default_factory=list)
    # Persistent observed continuous boundary boxes (e.g. cube vertices / bounds)
    observed_cont_points: dict[int, set[tuple[float, ...]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "param_var": self.param_var,
            "param_attr": self.param_attr,
            "outcome_domain": [e.to_dict() for e in self.outcome_domain],
            "observed_cont_points": {
                str(fk): [list(pt) for pt in sorted(pts)]
                for fk, pts in self.observed_cont_points.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpisodicParamSchema":
        dom = [EffectSchema.from_dict(e) for e in d.get("outcome_domain", [])]
        fam = dom[0].structural_family() if dom else ()
        pts = {
            int(fk): {tuple(float(x) for x in pt) for pt in plist}
            for fk, plist in d.get("observed_cont_points", {}).items()
        }
        return cls(
            act_id=int(d["act_id"]),
            param_var=int(d["param_var"]),
            param_attr=int(d["param_attr"]),
            effect_family=fam,
            outcome_domain=dom,
            observed_cont_points=pts,
        )


@dataclass
class EpisodicBindingCell:
    """EPISODIC working-memory cell for `(act_id, param_var, param_attr, param_val)`.

    Starts `(EPISODIC, UNCERTAIN)` at `episode_reset()`, promotes to `(EPISODIC, COMMITTED)`
    upon first informative probe in the current episode, and is cleared on `episode_reset()`
    (0 disk bytes).
    """

    act_id: int
    param_var: int
    param_attr: int
    param_val: int
    status: EpistemicStatus = EpistemicStatus.UNCERTAIN
    # Index into EpisodicParamSchema.outcome_domain -> posterior weight
    candidate_weights: dict[int, float] = field(default_factory=dict)
    committed_outcome_idx: int | None = None
    # Episode-specific blocked coordinates (e.g. missing bottleneck edge from a specific vertex)
    blocked_points: set[tuple[int, tuple[float, ...]]] = field(default_factory=set)
    # Confirmed usable coordinates where this binding succeeded
    confirmed_points: set[tuple[int, tuple[float, ...]]] = field(default_factory=set)
    n_obs: int = 0


@dataclass
class RewardModel:
    """Domain-general reward predictor for actions producing numeric rewards."""

    act_id: int
    # Exact rounded-coordinate lookup for continuous entity features: (fiber_id, rounded_vec) -> mean reward
    cont_table: dict[tuple[int, tuple[float, ...]], list[float]] = field(default_factory=dict)
    # Ridge regression weights per fiber_id: fiber_id -> [bias, w_0, ..., w_{d-1}]
    ridge_weights: dict[int, list[float]] = field(default_factory=dict)
    # Raw samples kept bounded (<= 128) for refitting ridge on surprise (persistent sufficient stats)
    # Using X^T X and X^T y sufficient statistics instead of raw samples!
    xtx: dict[int, list[list[float]]] = field(default_factory=dict)
    xty: dict[int, list[float]] = field(default_factory=dict)
    n_samples: dict[int, int] = field(default_factory=dict)
    # Discrete fallback: (attr_id, val) -> [sum, count]
    disc_table: dict[tuple[int, int], list[float]] = field(default_factory=dict)
    global_sum: float = 0.0
    global_count: int = 0
    max_abs_reward: float = 0.0

    def observe(self, state: RelState, action: ActionCall, reward: float) -> None:
        self.global_sum += reward
        self.global_count += 1
        if abs(reward) > self.max_abs_reward:
            self.max_abs_reward = abs(reward)
        target_ents = action.args if action.args else state.focal_entities
        if not target_ents:
            return
        eid = target_ents[0]
        cdict = state.cont_attrs.get(eid, {})
        for fk, vec in cdict.items():
            if not vec:
                continue
            rvec = tuple(round(float(x), 3) for x in vec)
            slot = self.cont_table.setdefault((fk, rvec), [0.0, 0.0])
            slot[0] += reward
            slot[1] += 1.0
            # Update X^T X and X^T y sufficient statistics
            feat = [1.0] + [float(x) for x in vec]
            d = len(feat)
            if fk not in self.xtx or len(self.xtx[fk]) != d:
                self.xtx[fk] = [[0.0] * d for _ in range(d)]
                self.xty[fk] = [0.0] * d
                self.n_samples[fk] = 0
            mat = self.xtx[fk]
            rhs = self.xty[fk]
            for i in range(d):
                rhs[i] += feat[i] * reward
                fi = feat[i]
                row = mat[i]
                for j in range(d):
                    row[j] += fi * feat[j]
            self.n_samples[fk] = self.n_samples.get(fk, 0) + 1
            self._refit_ridge(fk)

        ddict = state.disc_attrs.get(eid, {})
        for ak, av in ddict.items():
            dslot = self.disc_table.setdefault((ak, av), [0.0, 0.0])
            dslot[0] += reward
            dslot[1] += 1.0

    def _refit_ridge(self, fk: int, lam: float = 1e-2) -> None:
        mat = np.array(self.xtx[fk], dtype=np.float64)
        rhs = np.array(self.xty[fk], dtype=np.float64)
        d = mat.shape[0]
        reg = mat + lam * np.eye(d, dtype=np.float64)
        reg[0, 0] -= lam * 0.9  # tiny bias regularization
        try:
            w = np.linalg.solve(reg, rhs)
            self.ridge_weights[fk] = [float(x) for x in w]
        except np.linalg.LinAlgError:
            pass

    def predict_for_cont(self, fk: int, vec: tuple[float, ...]) -> tuple[float, bool]:
        """Return `(predicted_reward, is_exact_table_hit)` for a continuous vector."""
        rvec = tuple(round(float(x), 3) for x in vec)
        slot = self.cont_table.get((fk, rvec))
        if slot is not None and slot[1] >= 1.0:
            return slot[0] / slot[1], True
        w = self.ridge_weights.get(fk)
        if w is not None and len(w) == len(vec) + 1 and self.n_samples.get(fk, 0) >= 2:
            pred = w[0] + sum(w[i + 1] * vec[i] for i in range(len(vec)))
            return float(pred), False
        return (self.global_sum / self.global_count if self.global_count > 0 else 0.0), False

    def predict_entity(self, state: RelState, eid: int) -> float:
        cdict = state.cont_attrs.get(eid, {})
        # Prefer exact continuous table hit, else best-sampled ridge fiber
        best_pred: float | None = None
        best_n = -1
        for fk, vec in cdict.items():
            pred, exact = self.predict_for_cont(fk, vec)
            if exact:
                return pred
            n = self.n_samples.get(fk, 0)
            if fk in self.ridge_weights and n > best_n:
                best_n = n
                best_pred = pred
        if best_pred is not None:
            return best_pred
        ddict = state.disc_attrs.get(eid, {})
        vals = [
            self.disc_table[(ak, av)][0] / self.disc_table[(ak, av)][1]
            for ak, av in ddict.items()
            if (ak, av) in self.disc_table and self.disc_table[(ak, av)][1] > 0
        ]
        if vals:
            return sum(vals) / len(vals)
        return self.global_sum / self.global_count if self.global_count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "act_id": self.act_id,
            "cont_table": [
                [fk, list(rvec), round(v[0], 6), v[1]]
                for (fk, rvec), v in sorted(self.cont_table.items())
            ],
            "ridge_weights": {str(fk): [round(x, 6) for x in w] for fk, w in self.ridge_weights.items()},
            "xtx": {str(fk): [[round(x, 6) for x in r] for r in m] for fk, m in self.xtx.items()},
            "xty": {str(fk): [round(x, 6) for x in r] for fk, r in self.xty.items()},
            "n_samples": {str(fk): n for fk, n in self.n_samples.items()},
            "disc_table": [[ak, av, round(v[0], 6), v[1]] for (ak, av), v in sorted(self.disc_table.items())],
            "global_sum": round(self.global_sum, 6),
            "global_count": self.global_count,
            "max_abs_reward": round(self.max_abs_reward, 6),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RewardModel":
        rm = cls(act_id=int(d["act_id"]))
        for fk, rvec, s, c in d.get("cont_table", []):
            rm.cont_table[(int(fk), tuple(float(x) for x in rvec))] = [float(s), float(c)]
        rm.ridge_weights = {int(k): [float(x) for x in v] for k, v in d.get("ridge_weights", {}).items()}
        rm.xtx = {int(k): [[float(x) for x in r] for r in m] for k, m in d.get("xtx", {}).items()}
        rm.xty = {int(k): [float(x) for x in r] for k, r in d.get("xty", {}).items()}
        rm.n_samples = {int(k): int(v) for k, v in d.get("n_samples", {}).items()}
        for ak, av, s, c in d.get("disc_table", []):
            rm.disc_table[(int(ak), int(av))] = [float(s), float(c)]
        rm.global_sum = float(d.get("global_sum", 0.0))
        rm.global_count = int(d.get("global_count", 0))
        rm.max_abs_reward = float(d.get("max_abs_reward", 0.0))
        return rm


# ---------------------------------------------------------------------------
# Engine 1: OrthogonalRuleAndGoalInducer
# ---------------------------------------------------------------------------

class OrthogonalRuleAndGoalInducer:
    """Unified lifted rule, scope-splitting, unrealizability-recovery, and reward inducer."""

    def __init__(
        self,
        yoneda: YonedaTypeProfiler,
        *,
        default_max_vars: int = 6,
        default_max_hops: int = 2,
        default_max_lits: int = 32,
        default_beam_size: int = 16,
        max_witness_history: int = 256,
        n_min_commit: int = 2,
        mdl_lit_penalty: float = 0.55,
        mdl_margin: float = 0.2,
        beta_posterior: float = 1.5,
        tau_null: float = 0.45,
        tau_commit: float = 0.35,
        enable_null_recovery: bool = True,
        non_lifted_tabular: bool = False,
    ) -> None:
        self.yoneda = yoneda
        self.default_max_vars = default_max_vars
        self.default_max_hops = default_max_hops
        self.default_max_lits = default_max_lits
        self.default_beam_size = default_beam_size
        self.max_witness_history = max_witness_history
        self.n_min_commit = n_min_commit
        self.mdl_lit_penalty = mdl_lit_penalty
        self.mdl_margin = mdl_margin
        self.beta_posterior = beta_posterior
        self.tau_null = tau_null
        self.tau_commit = tau_commit
        self.enable_null_recovery = enable_null_recovery
        self.non_lifted_tabular = non_lifted_tabular

        # PERSISTENT rule cells: act_id -> {mode_id -> ModeRuleCell}
        self.cells: dict[int, dict[int, ModeRuleCell]] = {}
        # PERSISTENT episodic parameter schemas (created by Scope Splitting): act_id -> EpisodicParamSchema
        self.episodic_schemas: dict[int, EpisodicParamSchema] = {}
        # EPISODIC working-memory bindings: (act_id, param_val) -> EpisodicBindingCell (cleared on reset!)
        self.episodic_bindings: dict[tuple[int, int], EpisodicBindingCell] = {}
        # PERSISTENT reward models: act_id -> RewardModel
        self.reward_models: dict[int, RewardModel] = {}
        # PERSISTENT observed continuous points per fiber (for general domain bounds)
        self.observed_fiber_points: dict[int, set[tuple[float, ...]]] = {}
        # EPISODIC recent blocked witnesses per act_id (cleared on reset; also attached to cells)
        self._episodic_noops: dict[int, list[TransitionWitness]] = {}
        # Global episode counter
        self.episode_id: int = 0
        # Diagnostic counters (for docs/computation-reporting.md)
        self.stats: dict[str, int] = {
            "observations": 0,
            "surprises": 0,
            "specializations_run": 0,
            "two_lit_specializations": 0,
            "promotions": 0,
            "reopenings": 0,
            "scope_splits": 0,
            "r1_expansions": 0,
            "r2_stochastic_fallbacks": 0,
            "r3_quarantines": 0,
        }

    def episode_reset(self) -> None:
        """Clear EPISODIC working memory (0 disk bytes) and initialize fresh episodic unknowns."""
        self.episode_id += 1
        self.episodic_bindings.clear()
        self._episodic_noops.clear()
        # Drop any EPISODIC-scoped ModeRuleCells (keep both PERSISTENT COMMITTED and PERSISTENT UNCERTAIN)
        for act_id in list(self.cells.keys()):
            for mid in list(self.cells[act_id].keys()):
                if self.cells[act_id][mid].scope == Scope.EPISODIC:
                    del self.cells[act_id][mid]

    def _canonical_base_binding(
        self, state: RelState, action: ActionCall
    ) -> dict[int, int]:
        binding: dict[int, int] = {}
        seen: set[int] = set()
        for a_eid in action.args:
            if a_eid not in seen:
                binding[len(binding)] = a_eid
                seen.add(a_eid)
        for f_eid in state.focal_entities:
            if f_eid not in seen:
                binding[len(binding)] = f_eid
                seen.add(f_eid)
        return binding

    def _tabular_signature(self, state: RelState, action: ActionCall) -> tuple[Any, ...]:
        """Ground non-lifted state+action signature for the `non_lifted_tabular` ablation."""
        ent_sig = tuple(
            (
                e,
                tuple(sorted(state.disc_attrs.get(e, {}).items())),
                tuple(sorted((fk, tuple(round(x, 2) for x in v)) for fk, v in state.cont_attrs.get(e, {}).items())),
            )
            for e in state.entities
        )
        return (action.act_id, action.args, ent_sig)

    def _find_or_create_mode(
        self,
        act_id: int,
        effect: EffectSchema,
        prev_state: RelState,
        full_binding: dict[int, int],
    ) -> ModeRuleCell:
        act_cells = self.cells.setdefault(act_id, {})
        for mid, cell in act_cells.items():
            if cell.effect == effect:
                return cell
        new_mid = len(act_cells)
        # Discover structural links from core vars (args + focal) to any extra effect vars,
        # AND include STRIPS deleted-edge preconditions (an edge deleted by an effect MUST exist in S_t!).
        n_core = effect.n_args + effect.n_focal
        links: list[Literal] = []
        seen_links: set[Literal] = set()
        for vi, r, vj in effect.edge_dels:
            dlit = Literal("edge", (vi, r, vj))
            if dlit not in seen_links:
                seen_links.add(dlit)
                links.append(dlit)
        for extra_v in range(n_core, effect.n_effect_vars):
            extra_e = full_binding.get(extra_v)
            if extra_e is None:
                continue
            # Prefer a 1-hop edge from a core var to extra_v (non-derived or specific directional adj)
            found_link = False
            for core_v in range(n_core):
                core_e = full_binding.get(core_v)
                if core_e is None:
                    continue
                matching_rels = [
                    r
                    for s, r, d in prev_state.edges
                    if s == core_e and d == extra_e and not is_ray_rel(r)
                ]
                if matching_rels:
                    non_der = [r for r in matching_rels if not is_derived_rel(r)]
                    if non_der:
                        cand_l = Literal("edge", (core_v, non_der[0], extra_v))
                    else:
                        best_r = min(matching_rels)
                        cand_l = Literal("edge", (core_v, best_r, extra_v))
                    if cand_l not in seen_links:
                        seen_links.add(cand_l)
                        links.append(cand_l)
                    found_link = True
                    break
            if not found_link:
                for core_v in range(n_core):
                    core_e = full_binding.get(core_v)
                    if core_e is None:
                        continue
                    matching_rels = [
                        r
                        for s, r, d in prev_state.edges
                        if s == extra_e and d == core_e and not is_ray_rel(r)
                    ]
                    if matching_rels:
                        non_der = [r for r in matching_rels if not is_derived_rel(r)]
                        best_r = non_der[0] if non_der else min(matching_rels)
                        cand_l = Literal("edge", (extra_v, best_r, core_v))
                        if cand_l not in seen_links:
                            seen_links.add(cand_l)
                            links.append(cand_l)
                        break

        # Seed initial beam with `base_precond`, plus an `adj_any` variant if `base_precond`
        # picked a specific directional `adj_pos/neg` link (so omni-directional adjacency is
        # immediately testable alongside directional adjacency without biasing either way).
        base_precond = tuple(links)
        init_beam = [RuleHypothesis(precond=base_precond)]
        adj_any_0 = derived_rel_adj_any(0)
        if any(lit.kind == "edge" and is_derived_rel(lit.args[1]) and lit.args[1] < adj_any_0 for lit in base_precond):
            alt_pre = tuple(
                Literal("edge", (lit.args[0], adj_any_0, lit.args[2]))
                if (lit.kind == "edge" and is_derived_rel(lit.args[1]) and lit.args[1] < adj_any_0)
                else lit
                for lit in base_precond
            )
            if alt_pre != base_precond:
                init_beam.append(RuleHypothesis(precond=alt_pre))

        cell = ModeRuleCell(
            act_id=act_id,
            mode_id=new_mid,
            effect=effect,
            scope=Scope.PERSISTENT,
            status=EpistemicStatus.UNCERTAIN,
            beam=init_beam,
            effect_var_links=base_precond,
        )
        act_cells[new_mid] = cell
        return cell

    def _get_or_init_episodic_binding(
        self, schema: EpisodicParamSchema, param_val: int
    ) -> EpisodicBindingCell:
        key = (schema.act_id, param_val)
        if key not in self.episodic_bindings:
            n = len(schema.outcome_domain)
            weights = {i: 1.0 / max(1, n) for i in range(n)}
            self.episodic_bindings[key] = EpisodicBindingCell(
                act_id=schema.act_id,
                param_var=schema.param_var,
                param_attr=schema.param_attr,
                param_val=param_val,
                status=EpistemicStatus.UNCERTAIN,
                candidate_weights=weights,
            )
        return self.episodic_bindings[key]

    def ensure_episodic_bindings_for_state(self, state: RelState) -> None:
        """Populate fresh `(EPISODIC, UNCERTAIN)` cells for any episodic latent parameter values visible in `state`."""
        for act_id, schema in self.episodic_schemas.items():
            for call in state.available_actions:
                if call.act_id != act_id:
                    continue
                if schema.param_var < len(call.args):
                    pe = call.args[schema.param_var]
                    pval = state.disc_attrs.get(pe, {}).get(schema.param_attr)
                    if pval is not None:
                        self._get_or_init_episodic_binding(schema, pval)

    def _detect_cross_episode_param_drift(
        self,
        act_id: int,
        prev_state: RelState,
        action: ActionCall,
        observed_effect: EffectSchema,
    ) -> bool:
        """Detect cross-episode latent-parameter drift across any same-family cells of `act_id` (§4.1.3).

        Triggers Scope Splitting when an entity attribute `(param_var, param_attr) == val`
        produced one `EffectSchema` in an earlier episode (`w.episode_id != self.episode_id`)
        and now produces a DIFFERENT `EffectSchema` of the SAME `structural_family()`.
        """
        if observed_effect.is_empty() or not observed_effect.cont_deltas:
            return False
        fam = observed_effect.structural_family()
        base_b = self._canonical_base_binding(prev_state, action)
        if not base_b:
            return False

        # Check all existing cells of `act_id` in the same structural family with DIFFERENT effect
        candidate_param: tuple[int, int] | None = None
        for other_cell in self.cells.get(act_id, {}).values():
            if other_cell.effect == observed_effect:
                continue
            if other_cell.effect.structural_family() != fam:
                continue
            for w in other_cell.witnesses:
                if w.outcome_mode_id != other_cell.mode_id or w.episode_id == self.episode_id:
                    continue
                # Look for a core var `vi` (prefer arg vars >= 1, e.g. tool/potion, then any var)
                # whose discrete attribute `ak` had the EXACT SAME value `val` in both episodes
                # yet yielded two different effects of the same structural family!
                for vi in sorted(base_b.keys(), reverse=True):
                    e_now = base_b.get(vi)
                    e_old = w.base_binding.get(vi)
                    if e_now is None or e_old is None:
                        continue
                    d_now = prev_state.disc_attrs.get(e_now, {})
                    d_old = w.state.disc_attrs.get(e_old, {})
                    for ak, val in d_now.items():
                        if d_old.get(ak) == val:
                            # Skip constant-kind attrs shared across all entities of this role
                            vals_seen = {
                                ww.state.disc_attrs.get(ww.base_binding.get(vi, -1), {}).get(ak)
                                for oc in self.cells.get(act_id, {}).values()
                                for ww in oc.witnesses
                                if ww.outcome_mode_id == oc.mode_id
                            }
                            vals_seen.discard(None)
                            if len(vals_seen) >= 2:
                                candidate_param = (vi, ak)
                                break
                    if candidate_param is not None:
                        break
                if candidate_param is not None:
                    break
            if candidate_param is not None:
                break

        if candidate_param is None:
            return False

        p_var, p_attr = candidate_param
        domain: list[EffectSchema] = []
        for other_cell in self.cells.get(act_id, {}).values():
            if other_cell.effect.structural_family() == fam and other_cell.effect not in domain:
                domain.append(other_cell.effect)
        if observed_effect not in domain:
            domain.append(observed_effect)

        schema = EpisodicParamSchema(
            act_id=act_id,
            param_var=int(p_var),
            param_attr=int(p_attr),
            effect_family=fam,
            outcome_domain=domain,
            observed_cont_points={fk: set(pts) for fk, pts in self.observed_fiber_points.items()},
        )
        self.episodic_schemas[act_id] = schema

        # Mark old PERSISTENT cells of this family as EPISODIC so they don't compete with the schema
        for mid in list(self.cells.get(act_id, {}).keys()):
            if self.cells[act_id][mid].effect.structural_family() == fam:
                self.cells[act_id][mid].scope = Scope.EPISODIC

        # Commit the current episode's observed binding immediately!
        self._observe_episodic_schema(schema, prev_state, action, observed_effect)
        self.stats["scope_splits"] += 1
        return True

    def _observe_episodic_schema(
        self,
        schema: EpisodicParamSchema,
        prev_state: RelState,
        action: ActionCall,
        effect: EffectSchema,
    ) -> bool:
        """Update EPISODIC binding for an already-split latent-parameter action."""
        base_b = self._canonical_base_binding(prev_state, action)
        p_ent = base_b.get(schema.param_var)
        if p_ent is None:
            return False
        pval = prev_state.disc_attrs.get(p_ent, {}).get(schema.param_attr)
        if pval is None:
            return False

        # Identify primary mutated continuous entity (e.g. stone at arg 0)
        target_ent = action.args[0] if action.args else (prev_state.focal_entities[0] if prev_state.focal_entities else None)
        target_pt: tuple[int, tuple[float, ...]] | None = None
        if target_ent is not None:
            for fk, vec in prev_state.cont_attrs.get(target_ent, {}).items():
                target_pt = (fk, tuple(round(float(x), 3) for x in vec))
                schema.observed_cont_points.setdefault(fk, set()).add(target_pt[1])
                break

        eb = self._get_or_init_episodic_binding(schema, pval)
        eb.n_obs += 1

        if effect.structural_family() == schema.effect_family:
            if effect not in schema.outcome_domain:
                schema.outcome_domain.append(effect)
            idx = schema.outcome_domain.index(effect)
            eb.committed_outcome_idx = idx
            eb.status = EpistemicStatus.COMMITTED
            eb.candidate_weights = {idx: 1.0}
            if target_pt is not None:
                eb.confirmed_points.add(target_pt)
            return True

        # Check if it was a blocked/no-op shift (e.g. potion consumed, stone unchanged -> bottleneck/boundary!)
        if not effect.cont_deltas and not effect.disc_sets and (effect.is_empty() or effect.ent_removes):
            if target_pt is not None:
                eb.blocked_points.add(target_pt)
            # If still uncertain, downweight outcomes whose predicted target would stay inside known space
            # while preserving outcomes that would hit boundary or missing edge
            if eb.status == EpistemicStatus.UNCERTAIN and target_pt is not None:
                fk, pt = target_pt
                known_pts = schema.observed_cont_points.get(fk, set())
                if known_pts:
                    new_w: dict[int, float] = {}
                    for oi, eff in enumerate(schema.outcome_domain):
                        w = eb.candidate_weights.get(oi, 1.0 / max(1, len(schema.outcome_domain)))
                        if eff.cont_deltas:
                            _, _, dv = eff.cont_deltas[0]
                            nxt = tuple(round(pt[k] + dv[k], 3) for k in range(len(pt)))
                            # Moving outside observed bounds naturally explains a no-op; moving to an interior known point is less likely (unless bottleneck)
                            new_w[oi] = w * (1.0 if nxt not in known_pts else 0.35)
                        else:
                            new_w[oi] = w
                    tot = sum(new_w.values())
                    if tot > 0:
                        eb.candidate_weights = {k: v / tot for k, v in new_w.items()}
            return True

        return False

    def observe(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        reward: float = 0.0,
        done: bool = False,
    ) -> bool:
        """Ingest one transition. Returns True if a prediction surprise occurred."""
        self.stats["observations"] += 1
        p_aug = augment_coord_relations(prev_state)
        n_aug = augment_coord_relations(next_state)

        # Record observed continuous points for domain geometry awareness
        for st in (p_aug, n_aug):
            for e in st.entities:
                for fk, vec in st.cont_attrs.get(e, {}).items():
                    pts = self.observed_fiber_points.setdefault(fk, set())
                    if len(pts) < 256:
                        pts.add(tuple(round(float(x), 3) for x in vec))

        # Update reward model when reward is non-zero OR action removes an entity (deposit/consume)
        effect, full_binding = extract_effect_and_binding(p_aug, action, n_aug)
        if abs(reward) > 1e-9 or (effect.ent_removes and not effect.cont_deltas and not effect.disc_sets):
            rm = self.reward_models.setdefault(action.act_id, RewardModel(act_id=action.act_id))
            rm.observe(p_aug, action, reward)

        # Enforce default_max_vars bound against global scene/trial-reset transitions
        # (e.g., an action replacing 15+ entities at once is a global reset, not a local lifted rule).
        if effect.n_effect_vars > self.default_max_vars:
            return False

        # Check if this action is governed by an EpisodicParamSchema (post-Scope-Splitting)
        if action.act_id in self.episodic_schemas:
            schema = self.episodic_schemas[action.act_id]
            handled = self._observe_episodic_schema(schema, p_aug, action, effect)
            if handled:
                return True

        # Check prediction surprise against current COMMITTED rules
        predicted_cells = self.matching_committed_cells(p_aug, action)
        surprise = False

        # Record Yoneda operator-response signatures
        mutated_ents: list[int] = []
        for vi, _, _ in effect.disc_sets:
            if vi in full_binding:
                mutated_ents.append(full_binding[vi])
        for vi, _, _ in effect.cont_deltas:
            if vi in full_binding:
                mutated_ents.append(full_binding[vi])
        for vi in effect.ent_removes:
            if vi in full_binding:
                mutated_ents.append(full_binding[vi])
        witness_ents = [e for e in full_binding.values() if e not in mutated_ents]

        if effect.is_empty():
            # Empty delta -> blocked/no-op counterexample against any matching rule for act_id
            blocked_neighbors: list[int] = list(action.args)
            for fe in p_aug.focal_entities:
                for s, r, d in p_aug.edges:
                    if s == fe:
                        blocked_neighbors.append(d)
            self.yoneda.record_observation(
                disc_attrs=p_aug.disc_attrs,
                act_id=action.act_id,
                mode_id=-1,
                mutated_entities=(),
                witness_entities=(),
                blocked_entities=blocked_neighbors,
            )
            base_b = self._canonical_base_binding(p_aug, action)
            noop_w = TransitionWitness(
                state=p_aug,
                action=action,
                base_binding=base_b,
                outcome_mode_id=-1,
                episode_id=self.episode_id,
                reward=reward,
            )
            self._episodic_noops.setdefault(action.act_id, []).append(noop_w)
            if len(self._episodic_noops[action.act_id]) > self.max_witness_history:
                self._episodic_noops[action.act_id] = self._episodic_noops[action.act_id][-self.max_witness_history :]

            # Feed negative counterexample to every cell of act_id whose active rule/beam matches
            for cell in self.cells.get(action.act_id, {}).values():
                if self._cell_matches_any(cell, p_aug, base_b):
                    surprise = True
                    self._add_witness_and_update(cell, noop_w)
            if surprise:
                self.stats["surprises"] += 1
            return surprise

        # Non-empty effect! Check for cross-episode Scope Splitting before updating persistent cells
        if self._detect_cross_episode_param_drift(action.act_id, p_aug, action, effect):
            self.stats["surprises"] += 1
            return True

        # Find or create the ModeRuleCell for this observed effect
        target_cell = self._find_or_create_mode(action.act_id, effect, p_aug, full_binding)
        self.yoneda.record_observation(
            disc_attrs=p_aug.disc_attrs,
            act_id=action.act_id,
            mode_id=target_cell.mode_id,
            mutated_entities=mutated_ents,
            witness_entities=witness_ents,
            blocked_entities=(),
        )
        target_cell.reward_sum += reward
        target_cell.reward_count += 1

        if not any(pc.mode_id == target_cell.mode_id for pc, _ in predicted_cells):
            surprise = True

        pos_w = TransitionWitness(
            state=p_aug,
            action=action,
            base_binding=full_binding,
            outcome_mode_id=target_cell.mode_id,
            episode_id=self.episode_id,
            reward=reward,
        )
        # Attach any earlier no-ops for this act_id when cell is brand new
        if not target_cell.witnesses and action.act_id in self._episodic_noops:
            for nw in self._episodic_noops[action.act_id][-32:]:
                target_cell.witnesses.append(nw)
        self._add_witness_and_update(target_cell, pos_w)

        # Other modes of the same act_id that wrongly predicted firing get this as a negative witness!
        base_b = self._canonical_base_binding(p_aug, action)
        neg_w_for_others = TransitionWitness(
            state=p_aug,
            action=action,
            base_binding=base_b,
            outcome_mode_id=target_cell.mode_id,
            episode_id=self.episode_id,
            reward=reward,
        )
        for mid, other_cell in self.cells.get(action.act_id, {}).items():
            if mid == target_cell.mode_id:
                continue
            if self._cell_matches_any(other_cell, p_aug, base_b):
                surprise = True
                self._add_witness_and_update(other_cell, neg_w_for_others)

        if surprise:
            self.stats["surprises"] += 1
        return surprise

    def _cell_matches_any(
        self, cell: ModeRuleCell, state: RelState, base_binding: dict[int, int]
    ) -> bool:
        if cell.committed is not None:
            if match_precond(cell.committed.precond, state, base_binding, max_solutions=1):
                return True
        for hyp in cell.beam[:4]:
            if match_precond(hyp.precond, state, base_binding, max_solutions=1):
                return True
        return False

    def _add_witness_and_update(self, cell: ModeRuleCell, witness: TransitionWitness) -> None:
        cell.witnesses.append(witness)
        if len(cell.witnesses) > self.max_witness_history:
            # Keep balanced recent positives and negatives
            pos = [w for w in cell.witnesses if w.outcome_mode_id == cell.mode_id]
            neg = [w for w in cell.witnesses if w.outcome_mode_id != cell.mode_id]
            half = self.max_witness_history // 2
            cell.witnesses = pos[-half:] + neg[-half:]

        if self.non_lifted_tabular:
            self._update_tabular_cell(cell, witness)
            return

        # Reopening check: if COMMITTED deterministic rule is violated by this witness
        if cell.status == EpistemicStatus.COMMITTED and cell.committed is not None and cell.recovery_stage < 2:
            matched = bool(
                match_precond(cell.committed.precond, witness.state, witness.base_binding, max_solutions=1)
            )
            is_pos = witness.outcome_mode_id == cell.mode_id
            if (is_pos and not matched) or (not is_pos and matched):
                # Reopen COMMITTED -> UNCERTAIN preserving scope and positive history!
                cell.status = EpistemicStatus.UNCERTAIN
                if not any(h.precond == cell.committed.precond for h in cell.beam):
                    cell.beam.insert(0, cell.committed)
                cell.committed = None
                self.stats["reopenings"] += 1

        # Score current beam and specialize any hypotheses violated by negatives
        self._rescore_and_specialize(
            cell,
            max_vars=self.default_max_vars if cell.recovery_stage == 0 else 8,
            max_hops=self.default_max_hops if cell.recovery_stage == 0 else 3,
            max_lits=self.default_max_lits if cell.recovery_stage == 0 else 128,
            beam_size=self.default_beam_size if cell.recovery_stage == 0 else 32,
        )

        # Unrealizability check (Section 4.1.4): trigger recovery ladder when w_0 > tau_null
        pos_cnt = sum(1 for w in cell.witnesses if w.outcome_mode_id == cell.mode_id)
        neg_cnt = sum(1 for w in cell.witnesses if w.outcome_mode_id != cell.mode_id)
        if (
            self.enable_null_recovery
            and pos_cnt >= 2
            and neg_cnt >= 2
            and cell.null_weight > self.tau_null
        ):
            self._run_unrealizability_ladder(cell)
            return

        # Promotion check (Section 4.1.3): UNCERTAIN -> COMMITTED preserving Scope
        self._try_promote(cell, pos_cnt, neg_cnt)

    def _update_tabular_cell(self, cell: ModeRuleCell, witness: TransitionWitness) -> None:
        """Non-lifted tabular baseline: memorizes exact concrete ground states (zero generalization)."""
        sig = self._tabular_signature(witness.state, witness.action)
        if witness.outcome_mode_id == cell.mode_id:
            if not any(h.tabular_key == sig for h in cell.beam):
                cell.beam.append(RuleHypothesis(precond=(), n_pos=1, n_neg=0, p_succ=1.0, tabular_key=sig))
            cell.status = EpistemicStatus.COMMITTED
            cell.committed = cell.beam[0]
        else:
            cell.beam = [h for h in cell.beam if h.tabular_key != sig]

    def _score_hypothesis(
        self, precond: tuple[Literal, ...], cell: ModeRuleCell
    ) -> tuple[int, int, int, int, float, float]:
        """Compute (tp, fp, fn, tn, mdl, p_succ) over `cell.witnesses`."""
        tp = fp = fn = tn = 0
        for w in cell.witnesses:
            matched = bool(match_precond(precond, w.state, w.base_binding, max_solutions=1))
            if w.outcome_mode_id == cell.mode_id:
                if matched:
                    tp += 1
                else:
                    fn += 1
            else:
                if matched:
                    fp += 1
                else:
                    tn += 1

        n_tot = tp + fp + fn + tn
        p1 = (tp + 0.5) / (tp + fp + 1.0)
        p0 = (fn + 0.5) / (fn + tn + 1.0)
        nll = 0.0
        if tp:
            nll -= tp * math.log(p1)
        if fp:
            nll -= fp * math.log(1.0 - p1)
        if fn:
            nll -= fn * math.log(p0)
        if tn:
            nll -= tn * math.log(1.0 - p0)
        # Extra complexity per literal beyond structural effect_var_links, plus
        # extra penalty for introducing existential vars beyond core effect vars
        # (preferring direct core-var `disc_eq` over spurious existential derived-edge witnesses)
        extra_lits = max(0, len(precond) - len(cell.effect_var_links))
        ref_vars: set[int] = set()
        derived_exist_pen = 0.0
        coord_mem_pen = 0.0
        bystander_pen = 0.0
        aligned_rels = _motion_aligned_derived_rels(cell, cell.witnesses[0].state) if cell.witnesses else set()
        for lit in precond:
            ref_vars.update(lit.referenced_vars())
            if lit.kind == "edge" and is_derived_rel(lit.args[1]):
                if lit.args[0] >= cell.effect.n_effect_vars or lit.args[2] >= cell.effect.n_effect_vars:
                    derived_exist_pen += 0.6
            elif lit.kind == "cont_not_at":
                coord_mem_pen += 0.65
            elif lit.kind in ("not_edge_dst_attr", "not_edge_any_dst") and is_derived_rel(lit.args[1]):
                if aligned_rels and lit.args[1] not in aligned_rels:
                    # Penalize blaming an unrelated sideways neighbor instead of the motion-aligned cell!
                    bystander_pen += 0.55
                elif not cell.effect.cont_deltas:
                    # For non-motion actions (e.g. toggle/use), penalize negative spatial bystander checks
                    # relative to positive non-derived causal attachments (e.g. `holds`).
                    bystander_pen += 0.55
        extra_vars = sum(1 for v in ref_vars if v >= cell.effect.n_effect_vars)
        comp = (
            self.mdl_lit_penalty * extra_lits
            + 0.15 * extra_vars
            + derived_exist_pen
            + coord_mem_pen
            + bystander_pen
            + 0.5 * math.log(n_tot + 1.0)
        )
        mdl = nll + comp
        p_succ = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        return tp, fp, fn, tn, mdl, p_succ

    def _compute_null_mdl(self, cell: ModeRuleCell) -> float:
        n_pos = sum(1 for w in cell.witnesses if w.outcome_mode_id == cell.mode_id)
        n_neg = len(cell.witnesses) - n_pos
        n_tot = n_pos + n_neg
        if n_tot == 0:
            return 0.0
        p0 = (n_pos + 0.5) / (n_tot + 1.0)
        nll = 0.0
        if n_pos:
            nll -= n_pos * math.log(p0)
        if n_neg:
            nll -= n_neg * math.log(1.0 - p0)
        return nll + 0.5 * math.log(n_tot + 1.0)

    def _compute_beam_posteriors(self, cell: ModeRuleCell) -> None:
        cell.null_mdl = self._compute_null_mdl(cell)
        if not cell.beam:
            cell.null_weight = 1.0
            return
        mdls = [cell.null_mdl] + [h.mdl for h in cell.beam]
        m_min = min(mdls)
        exps = [math.exp(-self.beta_posterior * (m - m_min)) for m in mdls]
        z = sum(exps)
        cell.null_weight = exps[0] / z
        for idx, h in enumerate(cell.beam):
            h.weight = exps[idx + 1] / z

    def _generate_candidate_specializations(
        self,
        base_precond: tuple[Literal, ...],
        cell: ModeRuleCell,
        neg_witness: TransitionWitness,
        *,
        max_vars: int,
        max_hops: int,
        max_lits: int,
    ) -> list[tuple[Literal, ...]]:
        """Generate 1-literal AND 2-literal (witness-intro + prop) specializations (§4.1.2).

        Evaluated strictly against positive witnesses (must hold on >= 1 positive, ideally all)
        and must reject `neg_witness`.
        """
        pos_witnesses = [w for w in cell.witnesses if w.outcome_mode_id == cell.mode_id]
        if not pos_witnesses:
            return []

        # Collect existing variable indices in base_precond + core vars
        existing_vars: set[int] = set(range(cell.effect.n_effect_vars))
        for lit in base_precond:
            existing_vars.update(lit.referenced_vars())
        next_var = (max(existing_vars) + 1) if existing_vars else 0

        # Resolve bindings on the first positive witness and on the negative witness
        pos0 = pos_witnesses[-1]
        pos_sols = match_precond(base_precond, pos0.state, pos0.base_binding, max_solutions=1)
        if not pos_sols:
            return []
        pb0 = pos_sols[0]

        neg_sols = match_precond(base_precond, neg_witness.state, neg_witness.base_binding, max_solutions=1)
        if not neg_sols:
            return []
        nb = neg_sols[0]

        base_set = set(base_precond)
        one_lit_cands: list[tuple[float, Literal]] = []
        two_lit_cands: list[tuple[float, tuple[Literal, ...]]] = []

        # --- 1. Single-literal candidates on already-bound variables ---
        for vi in sorted(pb0.keys()):
            pe = pb0[vi]
            ne = nb.get(vi)
            p_disc = pos0.state.disc_attrs.get(pe, {})
            n_disc = neg_witness.state.disc_attrs.get(ne, {}) if ne is not None else {}

            # 1a. disc_eq(vi, ak, pv) that holds on pos0 and fails on neg_witness
            for ak, pv in p_disc.items():
                if n_disc.get(ak) != pv:
                    lit = Literal("disc_eq", (vi, ak, pv))
                    if lit not in base_set:
                        score = 3.2 + self.yoneda.relevance_for_action(ak, pv, cell.act_id) + self.yoneda.attr_discriminative_score(ak)
                        one_lit_cands.append((score, lit))

            # 1b. disc_neq(vi, ak, nv) when pos varies over values != nv
            for ak, nv in n_disc.items():
                if ak in p_disc and p_disc[ak] != nv:
                    lit = Literal("disc_neq", (vi, ak, nv))
                    if lit not in base_set:
                        score = 1.6 + self.yoneda.relevance_for_action(ak, nv, cell.act_id)
                        one_lit_cands.append((score, lit))

            # 1c. not_edge_dst_attr(vi, r, ak, nv) for blocking neighbors present on neg_witness!
            if ne is not None:
                adj_any_0 = derived_rel_adj_any(0)
                same_c_0 = derived_rel_same_coord(0)
                aligned_rels = _motion_aligned_derived_rels(cell, neg_witness.state)
                for s, r, d in neg_witness.state.edges:
                    if s != ne or is_ray_rel(r):
                        continue
                    d_disc = neg_witness.state.disc_attrs.get(d, {})
                    is_generic_derived = r in (adj_any_0, same_c_0)
                    dir_bonus = 2.0 if r in aligned_rels else (0.0 if is_generic_derived else 0.7)
                    has_r_on_pos = any(ps == pe and pr == r for ps, pr, _pd in pos0.state.edges)
                    if not has_r_on_pos:
                        lit = Literal("not_edge_any_dst", (vi, r))
                        if lit not in base_set:
                            one_lit_cands.append((1.8 + dir_bonus, lit))
                    for ak, dv in d_disc.items():
                        lit = Literal("not_edge_dst_attr", (vi, r, ak, dv))
                        if lit not in base_set and eval_literal(lit, pos0.state, pb0):
                            score = 2.4 + dir_bonus + self.yoneda.relevance_for_action(ak, dv, cell.act_id)
                            one_lit_cands.append((score, lit))

            # 1d. cont_not_at(vi, fk, n_vec) for continuous boundary / bottleneck blocks (only non-spatial fibers or fallback)
            if ne is not None:
                coord_set = set(neg_witness.state.coord_fibers)
                for fk, nvec in neg_witness.state.cont_attrs.get(ne, {}).items():
                    pvec = pos0.state.cont_attrs.get(pe, {}).get(fk)
                    if pvec is not None and any(abs(a - b) > 1e-3 for a, b in zip(pvec, nvec)):
                        lit = Literal("cont_not_at", (vi, fk, tuple(round(float(x), 3) for x in nvec)))
                        if lit not in base_set:
                            one_lit_cands.append((0.3 if fk in coord_set else 0.9, lit))

        # 1e. Cross-variable disc_same and direct edge literals between already-bound vars
        bound_list = sorted(pb0.keys())
        for i_idx, vi in enumerate(bound_list):
            for vj in bound_list[i_idx + 1 :]:
                pe1, pe2 = pb0[vi], pb0[vj]
                ne1, ne2 = nb.get(vi), nb.get(vj)
                d1 = pos0.state.disc_attrs.get(pe1, {})
                d2 = pos0.state.disc_attrs.get(pe2, {})
                for ak, v1 in d1.items():
                    if d2.get(ak) == v1:
                        lit = Literal("disc_same", (vi, vj, ak))
                        if lit not in base_set and not eval_literal(lit, neg_witness.state, nb):
                            one_lit_cands.append((2.4 + self.yoneda.attr_discriminative_score(ak), lit))
                for s, r, d in pos0.state.edges:
                    if s == pe1 and d == pe2:
                        lit = Literal("edge", (vi, r, vj))
                        if lit not in base_set and not eval_literal(lit, neg_witness.state, nb):
                            one_lit_cands.append((2.2, lit))
                    elif s == pe2 and d == pe1:
                        lit = Literal("edge", (vj, r, vi))
                        if lit not in base_set and not eval_literal(lit, neg_witness.state, nb):
                            one_lit_cands.append((2.2, lit))

        # --- 2. Existential witness-introduction (1-lit, 2-lit, and up to `max_hops`-chain) ---
        if next_var < max_vars:
            # BFS up to `max_hops` from bound vars on pos0 to collect witness chains
            # Queue items: (ent_id, var_id, hop_depth, intro_lits_tuple)
            # We only expand along sparse/non-derived edges first, then derived adj edges
            visited_chain_ents = set(pb0.values())
            frontier: list[tuple[int, int, int, tuple[Literal, ...]]] = [
                (pb0[vi], vi, 0, ()) for vi in bound_list
            ]
            # Limit branching per node for CPU speed
            while frontier:
                cur_e, cur_v, depth, chain_lits = frontier.pop(0)
                if depth >= max_hops:
                    continue
                new_v = next_var + depth
                if new_v >= max_vars:
                    continue
                # Find outgoing edges from cur_e in pos0 (skip long-range rays!)
                out_edges = [
                    (r, d)
                    for s, r, d in pos0.state.edges
                    if s == cur_e and d not in visited_chain_ents and not is_ray_rel(r)
                ]
                # Order non-derived edges first, cap at 12 neighbors per step
                out_edges.sort(key=lambda rd: (1 if is_derived_rel(rd[0]) else 0, rd[0]))
                seen_rel_dst: set[tuple[int, int]] = set()
                for r, d in out_edges[:12]:
                    if (r, d) in seen_rel_dst:
                        continue
                    seen_rel_dst.add((r, d))
                    intro_lit = Literal("edge", (cur_v, r, new_v))
                    new_chain = chain_lits + (intro_lit,)

                    # (a) Pure existential edge chain (e.g. `holds(?focal, ?v2)` when neg holds nothing)
                    if not match_precond(base_precond + new_chain, neg_witness.state, neg_witness.base_binding, max_solutions=1):
                        two_lit_cands.append((2.6 - 0.2 * depth, new_chain))

                    # (b) Connected 2-literal pair: chain + disc_eq(new_v, ak, val)
                    d_disc = pos0.state.disc_attrs.get(d, {})
                    for ak, dv in d_disc.items():
                        prop_lit = Literal("disc_eq", (new_v, ak, dv))
                        pair = new_chain + (prop_lit,)
                        if not match_precond(base_precond + pair, neg_witness.state, neg_witness.base_binding, max_solutions=1):
                            sc = 2.8 - 0.2 * depth + self.yoneda.relevance_for_action(ak, dv, cell.act_id)
                            two_lit_cands.append((sc, pair))

                    # (c) Connected 2-literal pair: chain + cross-entity disc_same(new_v, vj, ak)
                    #     (Solves FOIL myopia: `holds(?focal, ?tool) ∧ eq_col(?tool, ?door)`!)
                    for vj in bound_list:
                        vj_disc = pos0.state.disc_attrs.get(pb0[vj], {})
                        for ak, dv in d_disc.items():
                            if vj_disc.get(ak) == dv:
                                eq_lit = Literal("disc_same", (new_v, vj, ak))
                                pair = new_chain + (eq_lit,)
                                if not match_precond(base_precond + pair, neg_witness.state, neg_witness.base_binding, max_solutions=1):
                                    sc = 3.2 - 0.2 * depth + self.yoneda.attr_discriminative_score(ak)
                                    two_lit_cands.append((sc, pair))

                    # (d) Shared-neighbor 2-literal join: `edge(cur_v, r1, new_v) ∧ edge(vj, r2, new_v)`
                    #     (e.g. `at(?focal, ?node) ∧ at(?door, ?node)` on relational graphs!)
                    if not is_derived_rel(r):
                        for vj in bound_list:
                            if vj == cur_v:
                                continue
                            vj_e = pb0[vj]
                            for s2, r2, d2 in pos0.state.edges:
                                if s2 == vj_e and d2 == d and not is_derived_rel(r2):
                                    join_lit = Literal("edge", (vj, r2, new_v))
                                    pair = new_chain + (join_lit,)
                                    if not match_precond(base_precond + pair, neg_witness.state, neg_witness.base_binding, max_solutions=1):
                                        two_lit_cands.append((3.4 - 0.2 * depth, pair))

                    # Continue BFS to next hop (only along non-derived edges for 2-3 hop chains to avoid grid explosion)
                    if depth + 1 < max_hops and not is_derived_rel(r):
                        visited_chain_ents.add(d)
                        frontier.append((d, new_v, depth + 1, new_chain))

        # Rank & cap candidate specializations (preserving canonical stability without raw-ID bias)
        one_lit_cands.sort(key=lambda x: -x[0])
        two_lit_cands.sort(key=lambda x: -x[0])

        selected: list[tuple[Literal, ...]] = []
        seen_preconds: set[frozenset[Literal]] = set()

        for _, lit in one_lit_cands[:max_lits]:
            cand = base_precond + (lit,)
            fset = frozenset(cand)
            if fset not in seen_preconds:
                seen_preconds.add(fset)
                selected.append(cand)

        for _, pair in two_lit_cands[:max_lits]:
            cand = base_precond + pair
            fset = frozenset(cand)
            if fset not in seen_preconds:
                seen_preconds.add(fset)
                selected.append(cand)
                self.stats["two_lit_specializations"] += 1

        return selected

    def _rescore_and_specialize(
        self,
        cell: ModeRuleCell,
        *,
        max_vars: int,
        max_hops: int,
        max_lits: int,
        beam_size: int,
    ) -> None:
        if not cell.beam:
            cell.beam = [RuleHypothesis(precond=cell.effect_var_links)]

        # Evaluate existing beam
        scored: dict[frozenset[Literal], RuleHypothesis] = {}
        needs_spec: list[tuple[RuleHypothesis, TransitionWitness]] = []

        neg_witnesses = [w for w in cell.witnesses if w.outcome_mode_id != cell.mode_id]

        for hyp in cell.beam:
            tp, fp, fn, tn, mdl, p_succ = self._score_hypothesis(hyp.precond, cell)
            hyp.n_pos = tp
            hyp.n_neg = fp
            hyp.mdl = mdl
            hyp.p_succ = p_succ
            scored[frozenset(hyp.precond)] = hyp
            # If this hypothesis has false positives, find a recent violated negative witness
            if fp > 0 and len(hyp.precond) < len(cell.effect_var_links) + 6:
                for nw in reversed(neg_witnesses):
                    if match_precond(hyp.precond, nw.state, nw.base_binding, max_solutions=1):
                        needs_spec.append((hyp, nw))
                        break

        # Specialize top violated hypotheses
        needs_spec.sort(key=lambda pair: pair[0].mdl)
        for hyp, nw in needs_spec[:4]:
            self.stats["specializations_run"] += 1
            cands = self._generate_candidate_specializations(
                hyp.precond,
                cell,
                nw,
                max_vars=max_vars,
                max_hops=max_hops,
                max_lits=max_lits,
            )
            for cand_pre in cands:
                fkey = frozenset(cand_pre)
                if fkey in scored:
                    continue
                tp, fp, fn, tn, mdl, p_succ = self._score_hypothesis(cand_pre, cell)
                # Keep only specializations that preserve positive coverage
                if tp > 0:
                    scored[fkey] = RuleHypothesis(
                        precond=cand_pre,
                        n_pos=tp,
                        n_neg=fp,
                        mdl=mdl,
                        p_succ=p_succ,
                    )

        # Iterative refinement pass: if best candidate still has fp > 0, allow one extra specialization hop
        ranked = sorted(scored.values(), key=lambda h: (h.mdl, len(h.precond)))
        if ranked and ranked[0].n_neg > 0 and neg_witnesses:
            best = ranked[0]
            for nw in reversed(neg_witnesses):
                if match_precond(best.precond, nw.state, nw.base_binding, max_solutions=1):
                    cands = self._generate_candidate_specializations(
                        best.precond,
                        cell,
                        nw,
                        max_vars=max_vars,
                        max_hops=max_hops,
                        max_lits=max_lits,
                    )
                    for cand_pre in cands:
                        fkey = frozenset(cand_pre)
                        if fkey in scored:
                            continue
                        tp, fp, fn, tn, mdl, p_succ = self._score_hypothesis(cand_pre, cell)
                        if tp > 0:
                            scored[fkey] = RuleHypothesis(
                                precond=cand_pre,
                                n_pos=tp,
                                n_neg=fp,
                                mdl=mdl,
                                p_succ=p_succ,
                            )
                    break

        final_ranked = sorted(scored.values(), key=lambda h: (h.mdl, len(h.precond)))
        cell.beam = final_ranked[:beam_size]
        self._compute_beam_posteriors(cell)

    def _run_unrealizability_ladder(self, cell: ModeRuleCell) -> None:
        """Execute Stage R1 -> R2 -> R3 recovery ladder (§4.1.4) scoped solely to `cell`."""
        # Stage R1: Scoped language expansion (hops 2->3, vars 6->8, lits 32->all, beam 16->32)
        if cell.recovery_stage < 1:
            cell.recovery_stage = 1
            self.stats["r1_expansions"] += 1
            # Re-seed from effect_var_links so 3-hop chains can be found cleanly
            if not any(h.precond == cell.effect_var_links for h in cell.beam):
                cell.beam.append(RuleHypothesis(precond=cell.effect_var_links))
            self._rescore_and_specialize(
                cell,
                max_vars=8,
                max_hops=3,
                max_lits=128,
                beam_size=32,
            )
            if cell.null_weight <= self.tau_null:
                pos_cnt = sum(1 for w in cell.witnesses if w.outcome_mode_id == cell.mode_id)
                neg_cnt = len(cell.witnesses) - pos_cnt
                self._try_promote(cell, pos_cnt, neg_cnt)
                return

        # Stage R2: Empirical stochastic Pasula fallback operator (only after enough mixed evidence!)
        if cell.null_weight > self.tau_null and len(cell.witnesses) >= 8:
            cell.recovery_stage = max(cell.recovery_stage, 2)
            self.stats["r2_stochastic_fallbacks"] += 1
            best = cell.beam[0] if cell.beam else RuleHypothesis(precond=cell.effect_var_links)
            pos_cnt = sum(1 for w in cell.witnesses if w.outcome_mode_id == cell.mode_id)
            tot_cnt = max(1, len(cell.witnesses))
            emp_p = best.p_succ if (best.n_pos + best.n_neg) > 0 else (pos_cnt / tot_cnt)
            stoch = RuleHypothesis(
                precond=best.precond if best.mdl <= cell.null_mdl else cell.effect_var_links,
                n_pos=best.n_pos,
                n_neg=best.n_neg,
                mdl=min(best.mdl, cell.null_mdl),
                weight=1.0 - cell.null_weight,
                p_succ=emp_p,
            )
            cell.committed = stoch
            cell.status = EpistemicStatus.COMMITTED

            # Stage R3: Epistemic Quarantine (`UNTRUSTED / U`) if low success or net negative reward
            if emp_p < 0.35 or cell.mean_reward < -1e-6:
                cell.recovery_stage = 3
                cell.untrusted = True
                self.stats["r3_quarantines"] += 1

    def _try_promote(self, cell: ModeRuleCell, pos_cnt: int, neg_cnt: int) -> None:
        if cell.status == EpistemicStatus.COMMITTED or not cell.beam:
            return
        best = cell.beam[0]
        if best.n_pos < self.n_min_commit:
            return
        # Case 1: Purely consistent deterministic observations (0 negatives so far)
        if neg_cnt == 0 and best.n_neg == 0:
            cell.committed = best
            cell.status = EpistemicStatus.COMMITTED
            cell.committed_episode = self.episode_id
            self.stats["promotions"] += 1
            return
        # Case 2: Mixed observations — require beating h_0 AND zero false positives
        if best.n_neg > 0:
            return
        rival_mdl = cell.beam[1].mdl if len(cell.beam) > 1 else float("inf")
        beats_null = cell.null_weight < self.tau_commit or (best.mdl + 0.1 < cell.null_mdl and best.n_pos == pos_cnt)
        if not beats_null:
            return
        if best.mdl + self.mdl_margin < rival_mdl or (best.n_pos >= self.n_min_commit and best.n_pos == pos_cnt and best.mdl <= rival_mdl):
            cell.committed = best
            cell.status = EpistemicStatus.COMMITTED
            cell.committed_episode = self.episode_id
            self.stats["promotions"] += 1

    # -----------------------------------------------------------------------
    # Prediction & Query API (used by Engine 2 Planner & Engine 3 Prober)
    # -----------------------------------------------------------------------

    def matching_committed_cells(
        self, state: RelState, action: ActionCall
    ) -> list[tuple[ModeRuleCell, dict[int, int]]]:
        """Return all `(COMMITTED ModeRuleCell, binding)` matching `(state, action)`."""
        base_b = self._canonical_base_binding(state, action)
        matches: list[tuple[ModeRuleCell, dict[int, int]]] = []
        for cell in self.cells.get(action.act_id, {}).values():
            if cell.status != EpistemicStatus.COMMITTED or cell.committed is None:
                continue
            if self.non_lifted_tabular:
                sig = self._tabular_signature(state, action)
                if any(h.tabular_key == sig for h in cell.beam):
                    matches.append((cell, base_b))
                continue
            sols = match_precond(
                cell.committed.precond,
                state,
                base_b,
                required_vars=range(cell.effect.n_effect_vars),
                max_solutions=1,
            )
            if sols:
                matches.append((cell, sols[0]))
        return matches

    def predict(
        self,
        state: RelState,
        action: ActionCall,
        *,
        override_cell_hyp: tuple[int, int, RuleHypothesis] | None = None,
        override_episodic_outcome: tuple[int, int, int] | None = None,
        refresh_coords: bool = True,
    ) -> tuple[RelState, float, float, bool]:
        """Mental transition prediction returning `(next_state, expected_reward, p_succ, is_untrusted)`.

        Supports hypothetical evaluation under a candidate beam hypothesis (`override_cell_hyp`)
        or episodic outcome index (`override_episodic_outcome`) for Engine 3 `EC²` probing!
        """
        aug = augment_coord_relations(state) if (state.coord_fibers and not any(is_derived_rel(r) for _, r, _ in state.edges)) else state

        # 1. Check EpisodicParamSchema (Scope-Split episodic bindings)
        if action.act_id in self.episodic_schemas:
            schema = self.episodic_schemas[action.act_id]
            base_b = self._canonical_base_binding(aug, action)
            p_ent = base_b.get(schema.param_var)
            if p_ent is not None:
                pval = aug.disc_attrs.get(p_ent, {}).get(schema.param_attr)
                if pval is not None:
                    eb = self._get_or_init_episodic_binding(schema, pval)
                    outcome_idx: int | None = None
                    if (
                        override_episodic_outcome is not None
                        and override_episodic_outcome[0] == action.act_id
                        and override_episodic_outcome[1] == pval
                    ):
                        outcome_idx = override_episodic_outcome[2]
                    elif eb.status == EpistemicStatus.COMMITTED:
                        outcome_idx = eb.committed_outcome_idx
                    elif eb.candidate_weights:
                        outcome_idx = max(eb.candidate_weights.items(), key=lambda kv: kv[1])[0]

                    if outcome_idx is not None and 0 <= outcome_idx < len(schema.outcome_domain):
                        eff = schema.outcome_domain[outcome_idx]
                        # Check if blocked at this coordinate in this episode
                        target_ent = action.args[0] if action.args else None
                        if target_ent is not None:
                            for fk, vec in aug.cont_attrs.get(target_ent, {}).items():
                                pt = (fk, tuple(round(float(x), 3) for x in vec))
                                if pt in eb.blocked_points:
                                    # Blocked shift still removes consumed arg (e.g. potion)
                                    noop_eff = EffectSchema(
                                        n_args=eff.n_args,
                                        n_focal=eff.n_focal,
                                        n_effect_vars=eff.n_effect_vars,
                                        ent_removes=eff.ent_removes,
                                    )
                                    nxt = apply_effect_schema(aug, noop_eff, base_b, refresh_coords=refresh_coords)
                                    return nxt, 0.0, 1.0, False
                                # Check continuous domain bounds (if observed_cont_points known)
                                known = schema.observed_cont_points.get(fk, set())
                                if known and eff.cont_deltas:
                                    _, _, dv = eff.cont_deltas[0]
                                    nxt_pt = tuple(round(pt[1][k] + dv[k], 3) for k in range(len(pt[1])))
                                    if nxt_pt not in known:
                                        noop_eff = EffectSchema(
                                            n_args=eff.n_args,
                                            n_focal=eff.n_focal,
                                            n_effect_vars=eff.n_effect_vars,
                                            ent_removes=eff.ent_removes,
                                        )
                                        nxt = apply_effect_schema(aug, noop_eff, base_b, refresh_coords=refresh_coords)
                                        return nxt, 0.0, 1.0, False
                        nxt = apply_effect_schema(aug, eff, base_b, refresh_coords=refresh_coords)
                        rew = self.predict_reward(aug, action)
                        return nxt, rew, 1.0, False

        # 2. Check override hypothesis from an UNCERTAIN beam
        base_b = self._canonical_base_binding(aug, action)
        if override_cell_hyp is not None and override_cell_hyp[0] == action.act_id:
            _, mid, hyp = override_cell_hyp
            cell = self.cells.get(action.act_id, {}).get(mid)
            if cell is not None:
                sols = match_precond(
                    hyp.precond,
                    aug,
                    base_b,
                    required_vars=range(cell.effect.n_effect_vars),
                    max_solutions=1,
                )
                if sols:
                    nxt = apply_effect_schema(aug, cell.effect, sols[0], refresh_coords=refresh_coords)
                    rew = self.predict_reward(aug, action) if action.act_id in self.reward_models else cell.mean_reward
                    return nxt, rew, max(0.05, hyp.p_succ), cell.untrusted

        # 3. Check COMMITTED cells (prefer most specific / highest p_succ, non-untrusted)
        matches = self.matching_committed_cells(aug, action)
        if matches:
            matches.sort(
                key=lambda cb: (
                    1 if cb[0].untrusted else 0,
                    -cb[0].committed.p_succ if cb[0].committed else 0.0,
                    -len(cb[0].committed.precond) if cb[0].committed else 0,
                )
            )
            cell, binding = matches[0]
            nxt = apply_effect_schema(aug, cell.effect, binding, refresh_coords=refresh_coords)
            rew = self.predict_reward(aug, action) if action.act_id in self.reward_models else cell.mean_reward
            p_succ = cell.committed.p_succ if cell.committed is not None else 1.0
            return nxt, rew, p_succ, cell.untrusted

        # 4. Fallback: top UNCERTAIN beam hypothesis if any matches (optimistic planning under uncertainty)
        for cell in self.cells.get(action.act_id, {}).values():
            if cell.status == EpistemicStatus.UNCERTAIN and cell.beam and cell.null_weight <= self.tau_null:
                top_h = cell.beam[0]
                sols = match_precond(
                    top_h.precond,
                    aug,
                    base_b,
                    required_vars=range(cell.effect.n_effect_vars),
                    max_solutions=1,
                )
                if sols:
                    nxt = apply_effect_schema(aug, cell.effect, sols[0], refresh_coords=refresh_coords)
                    rew = self.predict_reward(aug, action) if action.act_id in self.reward_models else cell.mean_reward
                    return nxt, rew, max(0.25, top_h.p_succ), cell.untrusted

        return aug, 0.0, 0.0, False

    def predict_reward(self, state: RelState, action: ActionCall) -> float:
        rm = self.reward_models.get(action.act_id)
        if rm is None:
            return 0.0
        target_ents = action.args if action.args else state.focal_entities
        if not target_ents:
            return rm.global_sum / rm.global_count if rm.global_count > 0 else 0.0
        return rm.predict_entity(state, target_ents[0])

    def all_active_rules(self) -> list[tuple[ModeRuleCell, RuleHypothesis]]:
        """Return `(cell, active_hyp)` for every usable rule (COMMITTED + high-confidence UNCERTAIN)."""
        out: list[tuple[ModeRuleCell, RuleHypothesis]] = []
        for act_cells in self.cells.values():
            for cell in act_cells.values():
                if cell.status == EpistemicStatus.COMMITTED and cell.committed is not None:
                    out.append((cell, cell.committed))
                elif cell.status == EpistemicStatus.UNCERTAIN and cell.beam and cell.null_weight <= self.tau_null:
                    out.append((cell, cell.beam[0]))
        return out

    def uncertain_cells(self) -> list[ModeRuleCell]:
        out: list[ModeRuleCell] = []
        for act_cells in self.cells.values():
            for cell in act_cells.values():
                if cell.status == EpistemicStatus.UNCERTAIN and len(cell.beam) >= 1:
                    out.append(cell)
        return out

    def uncertain_episodic_bindings(self) -> list[EpisodicBindingCell]:
        return [eb for eb in self.episodic_bindings.values() if eb.status == EpistemicStatus.UNCERTAIN]

    # -----------------------------------------------------------------------
    # Serialization (PERSISTENT only — excludes EPISODIC working memory & raw witnesses!)
    # -----------------------------------------------------------------------

    def to_persistent_dict(self) -> dict[str, Any]:
        pers_cells: list[dict[str, Any]] = []
        for act_id in sorted(self.cells.keys()):
            for mid in sorted(self.cells[act_id].keys()):
                cell = self.cells[act_id][mid]
                if cell.scope == Scope.PERSISTENT:
                    pers_cells.append(cell.to_persistent_dict())
        return {
            "cells": pers_cells,
            "episodic_schemas": [
                self.episodic_schemas[aid].to_dict() for aid in sorted(self.episodic_schemas.keys())
            ],
            "reward_models": [
                self.reward_models[aid].to_dict() for aid in sorted(self.reward_models.keys())
            ],
            "observed_fiber_points": {
                str(fk): [list(pt) for pt in sorted(pts)]
                for fk, pts in sorted(self.observed_fiber_points.items())
            },
            "episode_id": self.episode_id,
        }

    def load_persistent_dict(self, data: dict[str, Any]) -> None:
        self.cells.clear()
        self.episodic_schemas.clear()
        self.episodic_bindings.clear()
        self._episodic_noops.clear()
        self.reward_models.clear()
        self.observed_fiber_points.clear()

        for cd in data.get("cells", []):
            cell = ModeRuleCell.from_persistent_dict(cd)
            if cell.scope == Scope.PERSISTENT:
                self.cells.setdefault(cell.act_id, {})[cell.mode_id] = cell
        for sd in data.get("episodic_schemas", []):
            sch = EpisodicParamSchema.from_dict(sd)
            self.episodic_schemas[sch.act_id] = sch
        for rd in data.get("reward_models", []):
            rm = RewardModel.from_dict(rd)
            self.reward_models[rm.act_id] = rm
        for fk_s, plist in data.get("observed_fiber_points", {}).items():
            self.observed_fiber_points[int(fk_s)] = {tuple(float(x) for x in pt) for pt in plist}
        self.episode_id = int(data.get("episode_id", 0))
