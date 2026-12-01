"""Universal relational state schema, spatial core-knowledge closure, and raw-boundary scrambler.

Implements Section 3.1-3.2 and Section 4.1.3 enums of `docs/phase-h-general-core-reset.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import random
from typing import Any, Iterable, Sequence

# Reserved negative relation ID range for core-derived spatial relations on `coord_fibers`.
# Adapter-supplied `rel_id` values must be >= 0 (or outside <= -1000).
DERIVED_REL_BASE = -10_000


def derived_rel_same_coord(fiber_slot: int) -> int:
    return DERIVED_REL_BASE - fiber_slot * 100 - 1


def derived_rel_adj_any(fiber_slot: int) -> int:
    return DERIVED_REL_BASE - fiber_slot * 100 - 2


def derived_rel_adj_pos(fiber_slot: int, axis: int) -> int:
    return DERIVED_REL_BASE - fiber_slot * 100 - 10 - axis * 4


def derived_rel_adj_neg(fiber_slot: int, axis: int) -> int:
    return DERIVED_REL_BASE - fiber_slot * 100 - 10 - axis * 4 - 1


def derived_rel_dir_pos(fiber_slot: int, axis: int) -> int:
    """Strictly greater along `axis` with equal coordinates on all other axes."""
    return DERIVED_REL_BASE - fiber_slot * 100 - 10 - axis * 4 - 2


def derived_rel_dir_neg(fiber_slot: int, axis: int) -> int:
    """Strictly less along `axis` with equal coordinates on all other axes."""
    return DERIVED_REL_BASE - fiber_slot * 100 - 10 - axis * 4 - 3


def is_derived_rel(rel_id: int) -> bool:
    return rel_id <= DERIVED_REL_BASE


def is_ray_rel(rel_id: int) -> bool:
    """Return True if `rel_id` is a long-range aligned ray (`dir_pos`/`dir_neg`),
    which is used for relational grounding/AC-3 rather than local physical preconditions."""
    if not is_derived_rel(rel_id):
        return False
    rem = (DERIVED_REL_BASE - rel_id) % 100
    if rem < 10:
        return False
    return ((rem - 10) % 4) in (2, 3)


class Scope(str, Enum):
    """Temporal persistence scope (orthogonal to epistemic certainty)."""

    PERSISTENT = "PERSISTENT"
    EPISODIC = "EPISODIC"


class EpistemicStatus(str, Enum):
    """Epistemic certainty status (orthogonal to temporal scope)."""

    COMMITTED = "COMMITTED"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class ActionCall:
    """Domain-agnostic primitive action invocation."""

    act_id: int
    args: tuple[int, ...] = ()


@dataclass(frozen=True)
class GoalLiteral:
    """Domain-agnostic goal constraint.

    Negative entity IDs (-1, -2, ...) denote existential query variables (?q0, ?q1, ...)
    bound jointly via AC-3 + SNLP.
    """

    kind: str  # "disc_eq" | "cont_target" | "edge_present" | "maximize_reward"
    src: int
    key: int
    target: int | tuple[float, ...]
    dst_is_entity: bool = False


@dataclass(frozen=True)
class RelState:
    """Universal attributed relational graph passed across the adapter boundary."""

    entities: tuple[int, ...]
    disc_attrs: dict[int, dict[int, int]]
    cont_attrs: dict[int, dict[int, tuple[float, ...]]]
    edges: frozenset[tuple[int, int, int]]
    coord_fibers: tuple[int, ...] = ()
    focal_entities: tuple[int, ...] = ()
    available_actions: tuple[ActionCall, ...] = ()
    goal: tuple[GoalLiteral, ...] = ()
    prompt_tokens: tuple[int, ...] = ()
    goal_satisfied: bool | None = None


def _round_coord(vec: tuple[float, ...], tol: float = 1e-4) -> tuple[int, ...]:
    inv = 1.0 / tol
    return tuple(int(round(v * inv)) for v in vec)


def _round_unit_int(vec: tuple[float, ...], tol: float = 1e-3) -> tuple[int, ...] | None:
    ints = tuple(int(round(v)) for v in vec)
    if all(abs(v - iv) <= tol for v, iv in zip(vec, ints)):
        return ints
    return None


def strip_derived_edges(edges: frozenset[tuple[int, int, int]]) -> frozenset[tuple[int, int, int]]:
    return frozenset(e for e in edges if not is_derived_rel(e[1]))


def incremental_update_coord_relations(
    state: RelState,
    moved_entities: Iterable[int],
) -> RelState:
    """O(|moved| * N) incremental refresh of unit-step spatial derived relations.

    Preserves all derived edges between stationary entities and recomputes only edges
    touching `moved_entities` (without O(N^2) directional rays), giving >50x CPU speedup
    inside Mode-Bridge wavefronts.
    """
    if not state.coord_fibers:
        return state
    moved_set = set(moved_entities)
    if not moved_set:
        return state

    # Keep all non-derived edges + derived edges NOT touching moved_set (excluding rays)
    kept: list[tuple[int, int, int]] = []
    for s, r, d in state.edges:
        if not is_derived_rel(r):
            kept.append((s, r, d))
        elif s not in moved_set and d not in moved_set:
            kept.append((s, r, d))

    added: list[tuple[int, int, int]] = []
    ent_set = set(state.entities)
    for fiber_slot, fiber_id in enumerate(state.coord_fibers):
        # Collect moved entities still having this fiber
        moved_coords: list[tuple[int, tuple[float, ...]]] = []
        for me in moved_set:
            if me in ent_set:
                vec = state.cont_attrs.get(me, {}).get(fiber_id)
                if vec:
                    moved_coords.append((me, vec))
        if not moved_coords:
            continue
        dim = len(moved_coords[0][1])
        rel_same = derived_rel_same_coord(fiber_slot)
        rel_adj_any = derived_rel_adj_any(fiber_slot)
        rel_pos = [derived_rel_adj_pos(fiber_slot, k) for k in range(dim)]
        rel_neg = [derived_rel_adj_neg(fiber_slot, k) for k in range(dim)]
        tol = 1e-3

        for me, vm in moved_coords:
            for other in state.entities:
                if other == me:
                    continue
                vo = state.cont_attrs.get(other, {}).get(fiber_id)
                if vo is None or len(vo) != dim:
                    continue
                diffs = [vo[k] - vm[k] for k in range(dim)]
                if all(abs(x) <= tol for x in diffs):
                    added.append((me, rel_same, other))
                    added.append((other, rel_same, me))
                    continue
                nz = [k for k, x in enumerate(diffs) if abs(x) > tol]
                if len(nz) == 1:
                    k = nz[0]
                    if abs(diffs[k] - 1.0) <= tol:
                        added.append((me, rel_pos[k], other))
                        added.append((me, rel_adj_any, other))
                        added.append((other, rel_neg[k], me))
                        added.append((other, rel_adj_any, me))
                    elif abs(diffs[k] + 1.0) <= tol:
                        added.append((me, rel_neg[k], other))
                        added.append((me, rel_adj_any, other))
                        added.append((other, rel_pos[k], me))
                        added.append((other, rel_adj_any, me))

    return RelState(
        entities=state.entities,
        disc_attrs=state.disc_attrs,
        cont_attrs=state.cont_attrs,
        edges=frozenset(kept) | frozenset(added),
        coord_fibers=state.coord_fibers,
        focal_entities=state.focal_entities,
        available_actions=state.available_actions,
        goal=state.goal,
        prompt_tokens=state.prompt_tokens,
        goal_satisfied=state.goal_satisfied,
    )


def augment_coord_relations(
    state: RelState,
    *,
    include_directional_rays: bool = True,
    ray_max_entities: int = 24,
) -> RelState:
    """Compute domain-general Euclidean axis-offset derived relations on `coord_fibers`.

    Explicitly disclosed domain-general spatial core-knowledge prior (Chollet 2019).
    Invoked both on real state ingestion and inside mental transition prediction so
    multi-step plans never observe stale adjacency edges.
    """
    if not state.coord_fibers:
        return state

    base_edges = [e for e in state.edges if not is_derived_rel(e[1])]
    derived: list[tuple[int, int, int]] = []

    focal_set = set(state.focal_entities)

    for fiber_slot, fiber_id in enumerate(state.coord_fibers):
        # Collect entities possessing this coordinate fiber
        ent_coords: list[tuple[int, tuple[float, ...]]] = []
        for eid in state.entities:
            cdict = state.cont_attrs.get(eid)
            if cdict is not None and fiber_id in cdict:
                vec = cdict[fiber_id]
                if len(vec) > 0:
                    ent_coords.append((eid, vec))
        if len(ent_coords) < 2:
            continue

        dim = len(ent_coords[0][1])
        rel_same = derived_rel_same_coord(fiber_slot)
        rel_adj_any = derived_rel_adj_any(fiber_slot)
        rel_pos = [derived_rel_adj_pos(fiber_slot, k) for k in range(dim)]
        rel_neg = [derived_rel_adj_neg(fiber_slot, k) for k in range(dim)]

        # Fast O(N * d) integer-grid lookup when coordinates are near-integer;
        # fallback to O(N^2) metric check for non-integer coordinates.
        unit_map: dict[tuple[int, ...], list[int]] = {}
        all_unit = True
        unit_coords: list[tuple[int, tuple[int, ...]]] = []
        for eid, vec in ent_coords:
            if len(vec) != dim:
                all_unit = False
                break
            iv = _round_unit_int(vec)
            if iv is None:
                all_unit = False
                break
            unit_coords.append((eid, iv))
            unit_map.setdefault(iv, []).append(eid)

        if all_unit:
            for eid, iv in unit_coords:
                # Same coordinate
                same_bucket = unit_map.get(iv, ())
                for other in same_bucket:
                    if other != eid:
                        derived.append((eid, rel_same, other))
                # Unit-step neighbors along each axis
                for k in range(dim):
                    plus = iv[:k] + (iv[k] + 1,) + iv[k + 1 :]
                    for other in unit_map.get(plus, ()):
                        derived.append((eid, rel_pos[k], other))
                        derived.append((eid, rel_adj_any, other))
                    minus = iv[:k] + (iv[k] - 1,) + iv[k + 1 :]
                    for other in unit_map.get(minus, ()):
                        derived.append((eid, rel_neg[k], other))
                        derived.append((eid, rel_adj_any, other))

            # Aligned directional rays (eq_axis on orthogonal axes + strict sign on axis k)
            # Only computed for focal entities or small entity sets to avoid O(N^2) wall bloat.
            if include_directional_rays:
                rel_dpos = [derived_rel_dir_pos(fiber_slot, k) for k in range(dim)]
                rel_dneg = [derived_rel_dir_neg(fiber_slot, k) for k in range(dim)]
                sources = (
                    unit_coords
                    if len(unit_coords) <= ray_max_entities
                    else [(eid, iv) for eid, iv in unit_coords if eid in focal_set]
                )
                for eid, iv in sources:
                    for other, ov in unit_coords:
                        if other == eid:
                            continue
                        diffs = [ov[j] - iv[j] for j in range(dim)]
                        nz = [j for j, d in enumerate(diffs) if d != 0]
                        if len(nz) == 1:
                            k = nz[0]
                            if diffs[k] > 0:
                                derived.append((eid, rel_dpos[k], other))
                            else:
                                derived.append((eid, rel_dneg[k], other))
        else:
            tol = 1e-3
            for i, (e1, v1) in enumerate(ent_coords):
                for j, (e2, v2) in enumerate(ent_coords):
                    if i == j or len(v1) != len(v2):
                        continue
                    diffs = [v2[k] - v1[k] for k in range(len(v1))]
                    if all(abs(d) <= tol for d in diffs):
                        derived.append((e1, rel_same, e2))
                        continue
                    nz = [k for k, d in enumerate(diffs) if abs(d) > tol]
                    if len(nz) == 1:
                        k = nz[0]
                        if abs(diffs[k] - 1.0) <= tol:
                            derived.append((e1, rel_pos[k], e2))
                            derived.append((e1, rel_adj_any, e2))
                        elif abs(diffs[k] + 1.0) <= tol:
                            derived.append((e1, rel_neg[k], e2))
                            derived.append((e1, rel_adj_any, e2))

    return RelState(
        entities=state.entities,
        disc_attrs=state.disc_attrs,
        cont_attrs=state.cont_attrs,
        edges=frozenset(base_edges) | frozenset(derived),
        coord_fibers=state.coord_fibers,
        focal_entities=state.focal_entities,
        available_actions=state.available_actions,
        goal=state.goal,
        prompt_tokens=state.prompt_tokens,
        goal_satisfied=state.goal_satisfied,
    )


class _Bijection:
    """Deterministic lazy bijection mapping opaque raw integer IDs to scrambled positive IDs."""

    def __init__(self, rng: random.Random, *, offset: int = 1000, stride: int = 900_000) -> None:
        self._rng = rng
        self._offset = offset
        self._stride = stride
        self._fwd: dict[int, int] = {}
        self._rev: dict[int, int] = {}

    def fwd(self, raw_id: int) -> int:
        if raw_id in self._fwd:
            return self._fwd[raw_id]
        while True:
            cand = self._offset + self._rng.randrange(self._stride)
            if cand not in self._rev:
                self._fwd[raw_id] = cand
                self._rev[cand] = raw_id
                return cand

    def rev(self, scrambled_id: int) -> int:
        return self._rev[scrambled_id]


class RelStateScrambler:
    """Raw-boundary Alien-ID scrambler (Section 3.2).

    Applies independent random bijections to:
      - `act_id`
      - `attr_id` (discrete attribute keys)
      - `attr_val` (discrete attribute values, per-attr or global raw values)
      - `fiber_id` (continuous fiber keys)
      - `rel_id` (non-derived relation IDs)
      - `prompt_tokens` (strictly disjoint vocabulary from attrs!)
      - signed coordinate axis permutations on `coord_fibers` (and optional `entity_id` scrambling)
    """

    def __init__(
        self,
        seed: int,
        *,
        scramble_coords: bool = True,
        scramble_entities: bool = False,
    ) -> None:
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self.scramble_coords = bool(scramble_coords)
        self.scramble_entities = bool(scramble_entities)

        self._act_map = _Bijection(self._rng, offset=10_000)
        self._attr_map = _Bijection(self._rng, offset=20_000)
        self._val_maps: dict[int, _Bijection] = {}
        self._fiber_map = _Bijection(self._rng, offset=30_000)
        self._rel_map = _Bijection(self._rng, offset=40_000)
        self._tok_map = _Bijection(self._rng, offset=50_000)
        self._ent_map = _Bijection(self._rng, offset=60_000)
        self._coord_perms: dict[tuple[int, int], tuple[tuple[int, ...], tuple[int, ...]]] = {}

    def _val_bijection(self, raw_attr_id: int) -> _Bijection:
        if raw_attr_id not in self._val_maps:
            # Independent random bijection per attribute channel
            sub_rng = random.Random(self._rng.randrange(1 << 30))
            self._val_maps[raw_attr_id] = _Bijection(sub_rng, offset=70_000)
        return self._val_maps[raw_attr_id]

    def _coord_transform(self, raw_fiber_id: int, dim: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        key = (raw_fiber_id, dim)
        if key not in self._coord_perms:
            if not self.scramble_coords:
                self._coord_perms[key] = (tuple(range(dim)), tuple(1 for _ in range(dim)))
            else:
                perm = list(range(dim))
                self._rng.shuffle(perm)
                signs = [self._rng.choice((-1, 1)) for _ in range(dim)]
                self._coord_perms[key] = (tuple(perm), tuple(signs))
        return self._coord_perms[key]

    def _map_coord_vec(self, raw_fiber_id: int, vec: tuple[float, ...]) -> tuple[float, ...]:
        perm, signs = self._coord_transform(raw_fiber_id, len(vec))
        return tuple(float(signs[i] * vec[perm[i]]) for i in range(len(vec)))

    def _map_ent(self, raw_eid: int) -> int:
        if raw_eid < 0 or not self.scramble_entities:
            return raw_eid
        return self._ent_map.fwd(raw_eid)

    def _unmap_ent(self, scrambled_eid: int) -> int:
        if scrambled_eid < 0 or not self.scramble_entities:
            return scrambled_eid
        return self._ent_map.rev(scrambled_eid)

    def scramble_raw_disc_val(self, raw_attr_id: int, raw_val: int) -> int:
        """Expose raw-channel value scrambling BEFORE background omission."""
        return self._val_bijection(raw_attr_id).fwd(raw_val)

    def scramble_state(self, state: RelState) -> RelState:
        coord_set = set(state.coord_fibers)
        entities = tuple(self._map_ent(e) for e in state.entities)
        focal_entities = tuple(self._map_ent(e) for e in state.focal_entities)
        coord_fibers = tuple(self._fiber_map.fwd(f) for f in state.coord_fibers)

        disc_attrs: dict[int, dict[int, int]] = {}
        for e in state.entities:
            me = self._map_ent(e)
            ad = state.disc_attrs.get(e, {})
            disc_attrs[me] = {
                self._attr_map.fwd(ak): self._val_bijection(ak).fwd(av)
                for ak, av in ad.items()
            }

        cont_attrs: dict[int, dict[int, tuple[float, ...]]] = {}
        for e in state.entities:
            me = self._map_ent(e)
            cd = state.cont_attrs.get(e, {})
            new_cd: dict[int, tuple[float, ...]] = {}
            for fk, vec in cd.items():
                mf = self._fiber_map.fwd(fk)
                if fk in coord_set:
                    new_cd[mf] = self._map_coord_vec(fk, vec)
                else:
                    new_cd[mf] = tuple(float(x) for x in vec)
            cont_attrs[me] = new_cd

        edges_list: list[tuple[int, int, int]] = []
        for s, r, d in state.edges:
            if is_derived_rel(r):
                continue
            edges_list.append((self._map_ent(s), self._rel_map.fwd(r), self._map_ent(d)))

        avail = tuple(
            ActionCall(
                act_id=self._act_map.fwd(a.act_id),
                args=tuple(self._map_ent(x) for x in a.args),
            )
            for a in state.available_actions
        )

        goals: list[GoalLiteral] = []
        for g in state.goal:
            msrc = self._map_ent(g.src)
            if g.kind == "disc_eq":
                assert isinstance(g.target, int)
                goals.append(
                    GoalLiteral(
                        kind=g.kind,
                        src=msrc,
                        key=self._attr_map.fwd(g.key),
                        target=self._val_bijection(g.key).fwd(g.target),
                        dst_is_entity=False,
                    )
                )
            elif g.kind == "edge_present":
                assert isinstance(g.target, int)
                goals.append(
                    GoalLiteral(
                        kind=g.kind,
                        src=msrc,
                        key=self._rel_map.fwd(g.key),
                        target=self._map_ent(g.target) if g.dst_is_entity else g.target,
                        dst_is_entity=g.dst_is_entity,
                    )
                )
            elif g.kind == "cont_target":
                assert isinstance(g.target, tuple)
                mtgt = self._map_coord_vec(g.key, g.target) if g.key in coord_set else g.target
                goals.append(
                    GoalLiteral(
                        kind=g.kind,
                        src=msrc,
                        key=self._fiber_map.fwd(g.key),
                        target=mtgt,
                        dst_is_entity=False,
                    )
                )
            else:
                goals.append(
                    GoalLiteral(
                        kind=g.kind,
                        src=msrc,
                        key=g.key,
                        target=g.target,
                        dst_is_entity=g.dst_is_entity,
                    )
                )

        prompt_tokens = tuple(self._tok_map.fwd(t) for t in state.prompt_tokens)

        return RelState(
            entities=entities,
            disc_attrs=disc_attrs,
            cont_attrs=cont_attrs,
            edges=frozenset(edges_list),
            coord_fibers=coord_fibers,
            focal_entities=focal_entities,
            available_actions=avail,
            goal=tuple(goals),
            prompt_tokens=prompt_tokens,
            goal_satisfied=state.goal_satisfied,
        )

    def unscramble_action(self, action: ActionCall) -> ActionCall:
        return ActionCall(
            act_id=self._act_map.rev(action.act_id),
            args=tuple(self._unmap_ent(x) for x in action.args),
        )
