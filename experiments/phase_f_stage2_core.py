"""Phase F Stage 2 Closure Core (`F8a` Replay-Free No-Image Core Upgrade, `F8b` Coupled 64 B
`KBranchShape` -> Deterministic 2D Sequential-Impulse Rotational Rigid-Body Virtual Tools,
and `F8c` Zero-LLM Deletable One-Way Lexical Skin on Real CHILDES Eng-UK Dialogues).

Designed to sit cleanly alongside frozen Stage-1 `experiments/phase_f_core.py` without altering
any Stage-1 contract hashes, keeping 100% deterministic CPU execution (`bit_exact = True`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable, Literal

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF


# =============================================================================
# 1. F8a: Truly Replay-Free & No-Image Core v1 -> Core v2 Portable State
# =============================================================================


@dataclass
class ReplayFreePortableBundle:
    """Tensor-free, raw-image-free, replay-free upgrade bundle (`<= 16,384 B` canonical JSON).

    Strictly contains ZERO neural weights, ZERO raw images, ZERO `cslb_z` sensory vectors,
    and ZERO raw episodic training lists (`s1_tr`/`s2_tr`):
      - `pps_dict`: Phase D `PortablePersonalState` (Gate 2 ledger + BOCPD/Sybil trust +
        user prefs + NON-EMPTY Gate 1 `DeclarativeSkillSpec`s with rewrite generators &
        boundary examples).
      - `entity_tags`: ordered canonical entity tags (`prop:*` and Stage 1-2 concept names).
      - `relation_names`: ordered relation names.
      - `entity_type_clusters`: emergent operator-response type cluster ID per entity.
      - `distilled_pos_anchors`: compact `[subj_id, rel_id, obj_id]` teacher-distilled
        high-margin positive anchors queried strictly from consolidated `Core v1` AFTER
        all raw Stage 1-2 stores & sensory vectors are deleted.
      - `distilled_type_neg_rules`: compact `[type_cluster, rel_id, obj_id]` high-confidence
        type-level negative anchors distilled from `Core v1`.
    """

    schema_version: str
    source_core_tag: str
    pps_dict: dict[str, Any]
    entity_tags: list[str]
    relation_names: list[str]
    entity_type_clusters: list[int]
    distilled_pos_anchors: list[list[int]]
    distilled_type_neg_rules: list[list[int]]

    def to_canonical_bytes(self) -> bytes:
        payload = {
            "schema_version": self.schema_version,
            "source_core_tag": self.source_core_tag,
            "pps_dict": self.pps_dict,
            "entity_tags": self.entity_tags,
            "relation_names": self.relation_names,
            "entity_type_clusters": self.entity_type_clusters,
            "distilled_pos_anchors": self.distilled_pos_anchors,
            "distilled_type_neg_rules": self.distilled_type_neg_rules,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_canonical_bytes(cls, raw: bytes) -> "ReplayFreePortableBundle":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            schema_version=str(d["schema_version"]),
            source_core_tag=str(d["source_core_tag"]),
            pps_dict=dict(d["pps_dict"]),
            entity_tags=[str(x) for x in d["entity_tags"]],
            relation_names=[str(x) for x in d["relation_names"]],
            entity_type_clusters=[int(x) for x in d["entity_type_clusters"]],
            distilled_pos_anchors=[[int(a), int(b), int(c)] for a, b, c in d["distilled_pos_anchors"]],
            distilled_type_neg_rules=[[int(a), int(b), int(c)] for a, b, c in d["distilled_type_neg_rules"]],
        )


def purge_raw_buffers_and_senses(agent: PF.UnifiedCoreV0) -> None:
    """Enforce the no-raw-image / no-episodic-replay rule (`docs/sense-integration-plan.md:98-103`)
    on `agent` BEFORE portable export: wipes raw transition pairs and raw sensory vectors so
    distillation can read ONLY the consolidated neural weights & emergent types!
    """
    agent.store.pos_pairs.clear()
    agent.store.explicit_neg_pairs.clear()
    agent.store._raw_src_vals.clear()
    agent._sensory_registry.clear()
    for handle in agent.entities.values():
        handle.sensory_z = None


def export_replay_free_bundle(
    source_core_tag: str,
    core_v1: PF.UnifiedCoreV0,
    gate2_v1: PD.Gate2DeliberateStore,
    gate1_specs: list[PD.DeclarativeSkillSpec],
    *,
    entity_tags: list[str],
    relation_names: list[str],
    prop_ids: list[int],
    concept_ids: list[int],
    max_pos_per_concept: int = 5,
    pos_margin_tau: float = 0.35,
    neg_margin_tau: float = -0.55,
    max_bytes: int = 16384,
) -> tuple[ReplayFreePortableBundle, bytes]:
    """Export a strictly replay-free, tensor-free `<= 16 KB` `ReplayFreePortableBundle`.

    Asserts BEFORE reading `core_v1` that raw episodic stores and sensory vectors have already
    been purged (`retained_bytes() == 0`, zero `sensory_z`), then distills compact symbolic
    positive anchors & type-level negative summaries strictly from `core_v1.core.score_pair`!
    """
    assert core_v1.store.retained_bytes() == 0, "Raw episodic store was not purged before replay-free export!"
    assert len(core_v1._sensory_registry) == 0, "Raw sensory registry was not purged before replay-free export!"
    assert all(h.sensory_z is None for h in core_v1.entities.values()), "Raw sensory_z retained before export!"
    assert len(gate1_specs) >= 1, "Gate 1 skill specs must be non-empty for replay-free upgrade!"

    pps = PD.export_portable_state(source_core_tag, gate2_v1, gate1_specs)
    pps_dict = json.loads(pps.to_canonical_bytes().decode("utf-8"))

    n_ent = core_v1.core.n_ent
    n_rel = core_v1.core.n_rel
    clusters = [int(core_v1.types.entity_type_bucket(i)) for i in range(n_ent)]

    # Distill top high-margin positive (concept, rel, prop) predictions strictly from consolidated Core v1
    pos_anchors: list[list[int]] = []
    # Also compute per-type-cluster mean negative logits for compact type-level negative distillation
    type_neg_accum: dict[tuple[int, int, int], list[float]] = {}

    for cid in concept_ids:
        tc = clusters[cid]
        scored_pos: list[tuple[float, int, int]] = []
        for r in range(n_rel):
            for pid in prop_ids:
                sc = float(core_v1.core.score_pair(r, cid, pid))
                if sc >= pos_margin_tau:
                    scored_pos.append((sc, r, pid))
                type_neg_accum.setdefault((tc, r, pid), []).append(sc)
        scored_pos.sort(key=lambda t: (-round(t[0], 5), t[1], t[2]))
        for _, r, pid in scored_pos[:max_pos_per_concept]:
            pos_anchors.append([int(cid), int(r), int(pid)])

    type_neg_rules: list[list[int]] = []
    for (tc, r, pid), scs in sorted(type_neg_accum.items()):
        if len(scs) >= 2 and float(np.mean(scs)) <= neg_margin_tau and float(np.max(scs)) <= 0.0:
            type_neg_rules.append([int(tc), int(r), int(pid)])

    # Compactly trim type_neg_rules or pos_anchors if ever needed to stay strictly <= max_bytes
    bundle = ReplayFreePortableBundle(
        schema_version="phase_f_stage2_replay_free_bundle_v1",
        source_core_tag=str(source_core_tag),
        pps_dict=pps_dict,
        entity_tags=list(entity_tags),
        relation_names=list(relation_names),
        entity_type_clusters=clusters,
        distilled_pos_anchors=pos_anchors,
        distilled_type_neg_rules=type_neg_rules,
    )
    raw = bundle.to_canonical_bytes()
    while len(raw) > max_bytes and len(bundle.distilled_type_neg_rules) > 12:
        bundle.distilled_type_neg_rules = bundle.distilled_type_neg_rules[: max(12, int(0.8 * len(bundle.distilled_type_neg_rules)))]
        raw = bundle.to_canonical_bytes()
    while len(raw) > max_bytes and len(bundle.distilled_pos_anchors) > 50:
        bundle.distilled_pos_anchors = bundle.distilled_pos_anchors[: max(50, int(0.85 * len(bundle.distilled_pos_anchors)))]
        raw = bundle.to_canonical_bytes()
    return bundle, raw


def mount_replay_free_core_v2(
    raw_bundle: bytes,
    *,
    new_core_tag: str,
    new_d: int,
    new_k: int,
    new_h: int,
    pz: int,
    n_types: int,
    seed: int,
    consolidate_steps: int = 55,
    consolidate_lr: float = 0.025,
) -> tuple[PF.UnifiedCoreV0, dict[str, int], dict[str, int], ReplayFreePortableBundle]:
    """Mount a strictly replay-free `ReplayFreePortableBundle` onto a brand-new incompatible
    `Core v2 (d=64, K=4, H=32)` with ZERO raw Stage 1-2 sensory vectors (`z = None`) and ZERO
    raw episodic replay buffers!
    """
    bundle = ReplayFreePortableBundle.from_canonical_bytes(raw_bundle)
    core_v2 = PF.UnifiedCoreV0(d=new_d, k=new_k, h=new_h, pz=pz, n_types=n_types, seed=seed)
    rel_map = {rn: core_v2.add_relation() for rn in bundle.relation_names}

    # Spawn ALL Stage 1-2 concepts & properties purely as verbal/anchor entities (z = None!)
    id_map: dict[str, int] = {}
    for idx, tag in enumerate(bundle.entity_tags):
        eid = core_v2.add_verbal_entity([], tag=tag, dock_steps=0)
        assert eid == idx
        id_map[tag] = eid

    # Populate Core v2's open-world store strictly from distilled symbolic anchors inside the <16 KB bundle
    for s_id, r_id, o_id in bundle.distilled_pos_anchors:
        core_v2.store.record_positive(s_id, r_id, o_id, source_id=1)

    # Expand compact type-cluster negative rules to entities belonging to that cluster
    by_cluster: dict[int, list[int]] = {}
    for eid, tc in enumerate(bundle.entity_type_clusters):
        by_cluster.setdefault(tc, []).append(eid)
    for tc, r_id, o_id in bundle.distilled_type_neg_rules:
        for s_id in by_cluster.get(tc, ()):
            if o_id not in core_v2.store.pos_pairs.get((r_id, s_id), ()):
                core_v2.store.record_refutation(s_id, r_id, o_id)

    core_v2.consolidate_and_refresh_types(steps=consolidate_steps, lr=consolidate_lr, use_type_negatives=False)
    return core_v2, id_map, rel_map, bundle


# =============================================================================
# 2. F8b: Deterministic 2D Sequential-Impulse Rotational Rigid-Body Engine
#         Supporting Exact Multi-Polygon Worlds AND 64 B `KBranchShape` Tools
# =============================================================================


def _poly_mass_props(verts: np.ndarray, density: float) -> tuple[float, np.ndarray, float]:
    """Compute exact 2D polygon area-mass, centroid, and moment of inertia about centroid."""
    v = np.asarray(verts, dtype=np.float64)
    n = len(v)
    if n < 3 or density <= 0.0:
        return 0.0, v.mean(axis=0) if n > 0 else np.zeros(2), 0.0
    x, y = v[:, 0], v[:, 1]
    x_n, y_n = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_n - x_n * y
    signed_area = 0.5 * float(np.sum(cross))
    area = abs(signed_area)
    if area < 1e-8:
        return 0.0, v.mean(axis=0), 0.0
    cx = float(np.sum((x + x_n) * cross)) / (6.0 * signed_area)
    cy = float(np.sum((y + y_n) * cross)) / (6.0 * signed_area)
    # Shift vertices to centroid to compute exact polygon moment of inertia I_c
    rx = x - cx
    ry = y - cy
    rx_n = np.roll(rx, -1)
    ry_n = np.roll(ry, -1)
    c_rel = rx * ry_n - rx_n * ry
    i_sum = float(np.sum(np.abs(c_rel) * (rx * rx + rx * rx_n + rx_n * rx_n + ry * ry + ry * ry_n + ry_n * ry_n)))
    inertia = (density / 12.0) * i_sum
    mass = density * area
    return float(mass), np.array([cx, cy], dtype=np.float64), max(float(inertia), mass * 4.0)


def _compound_mass_props(
    polys: list[np.ndarray],
    density: float,
    *,
    dedup_overlap: bool = False,
) -> tuple[float, np.ndarray, float, list[np.ndarray]]:
    """Compute compound multi-polygon mass, CoM, parallel-axis inertia, and CoM-local polygons.

    When `dedup_overlap=True` (needed for `KBranchShape` unions whose `K` boxes overlap!),
    evaluates exact union area / CoM / inertia over a deterministic 21x21 grid so overlapping
    box branches NEVER double-count mass or rotational inertia!
    """
    if dedup_overlap and len(polys) >= 2 and density > 0.0:
        all_v = np.concatenate(polys, axis=0)
        mn = all_v.min(axis=0)
        mx = all_v.max(axis=0)
        n_g = 24
        dx = max(float(mx[0] - mn[0]), 1e-6) / float(n_g)
        dy = max(float(mx[1] - mn[1]), 1e-6) / float(n_g)
        xs = float(mn[0]) + (np.arange(n_g, dtype=np.float64) + 0.5) * dx
        ys = float(mn[1]) + (np.arange(n_g, dtype=np.float64) + 0.5) * dy
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        inside = np.zeros(len(pts), dtype=bool)
        for p in polys:
            px_min, py_min = float(p[:, 0].min()), float(p[:, 1].min())
            px_max, py_max = float(p[:, 0].max()), float(p[:, 1].max())
            inside |= (
                (pts[:, 0] >= px_min) & (pts[:, 0] <= px_max)
                & (pts[:, 1] >= py_min) & (pts[:, 1] <= py_max)
            )
        if np.any(inside):
            cell_area = dx * dy
            in_pts = pts[inside]
            tot_m = float(len(in_pts)) * cell_area * density
            com = in_pts.mean(axis=0)
            rel = in_pts - com
            tot_i = float(np.sum(rel[:, 0] ** 2 + rel[:, 1] ** 2)) * cell_area * density
            local_polys = [np.asarray(p, dtype=np.float64) - com for p in polys]
            return tot_m, com, max(tot_i, tot_m * 4.0), local_polys

    masses, coms, inertias = [], [], []
    for p in polys:
        m, c, ii = _poly_mass_props(p, density)
        if m > 1e-8:
            masses.append(m)
            coms.append(c)
            inertias.append(ii)
    if not masses:
        arr = np.concatenate(polys, axis=0)
        ctr = arr.mean(axis=0)
        return 0.0, ctr, 0.0, [p - ctr for p in polys]
    tot_m = float(sum(masses))
    com = sum(m * c for m, c in zip(masses, coms)) / tot_m
    tot_i = sum(ii + m * float(np.dot(c - com, c - com)) for m, c, ii in zip(masses, coms, inertias))
    local_polys = [np.asarray(p, dtype=np.float64) - com for p in polys]
    return tot_m, com, max(tot_i, tot_m * 4.0), local_polys


def _ensure_ccw(verts: np.ndarray) -> np.ndarray:
    x, y = verts[:, 0], verts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return verts if area2 >= 0.0 else verts[::-1].copy()


def polish_kbranch_shape(
    shape: PE.KBranchShape,
    probes_q: list[np.ndarray] | np.ndarray,
    probes_y: list[float] | np.ndarray,
) -> PE.KBranchShape:
    """Deterministic coordinate-descent SDF polish of a `64 B` `KBranchShape` over ONLY
    its already-observed active SDF probes (`0` extra environment queries!). Eliminates
    particle-filter discretization noise on oblique/compound tool geometries.
    """
    q = np.asarray(probes_q, dtype=np.float64)
    y = np.asarray(probes_y, dtype=np.float64)
    if len(q) == 0:
        return shape
    params = [[float(p.cx), float(p.cy), float(p.hx), float(p.hy)] for p in shape.parts]

    def _loss(p_list: list[list[float]]) -> float:
        cand = PE.KBranchShape(tuple(PE.BoxPart(*pr) for pr in p_list))
        err = cand.sdf(q) - y
        return float(np.mean(err * err))

    best_l = _loss(params)
    for step in (0.06, 0.03, 0.015, 0.007):
        for bi in range(len(params)):
            for ci in range(4):
                lo, hi = (0.02, 0.42) if ci >= 2 else (-0.36, 0.36)
                orig = params[bi][ci]
                best_val = orig
                for delta in (-step, step):
                    cand_v = max(lo, min(hi, orig + delta))
                    params[bi][ci] = cand_v
                    lv = _loss(params)
                    if lv + 1e-10 < best_l:
                        best_l = lv
                        best_val = cand_v
                params[bi][ci] = best_val
    return PE.KBranchShape(tuple(PE.BoxPart(*pr) for pr in params))


def kbranch_to_world_polys(
    shape: PE.KBranchShape,
    raw_span: float,
    raw_center: np.ndarray,
) -> list[np.ndarray]:
    """Convert a normalized `64 B` `KBranchShape` (living in `[-0.34, 0.34]^2`) back into
    tool-coordinate oriented rectangles (2 convex boxes) using ONLY the bounding scale/offset
    observed during active shape probing — ZERO access to ground-truth JSON tool vertices!
    """
    inv_scale = max(float(raw_span), 1e-6) / 0.68
    polys: list[np.ndarray] = []
    for part in shape.parts:
        cx = part.cx * inv_scale + float(raw_center[0])
        cy = part.cy * inv_scale + float(raw_center[1])
        hx = max(3.5, part.hx * inv_scale)
        hy = max(3.5, part.hy * inv_scale)
        verts = np.array([
            [cx - hx, cy - hy],
            [cx + hx, cy - hy],
            [cx + hx, cy + hy],
            [cx - hx, cy + hy],
        ], dtype=np.float64)
        polys.append(verts)
    return polys


@dataclass
class RigidBody2D:
    """2D rigid body with full SE(2) state `(x, y, theta, vx, vy, omega)`, mass, and inertia."""

    name: str
    kind: Literal["circle", "compound"]
    pos: np.ndarray
    theta: float = 0.0
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    omega: float = 0.0
    inv_mass: float = 0.0
    inv_inertia: float = 0.0
    radius: float = 0.0
    local_polys: list[np.ndarray] = field(default_factory=list)
    restitution: float = 0.5
    friction: float = 0.5
    is_static: bool = False

    def world_polys(self) -> list[np.ndarray]:
        if not self.local_polys:
            return []
        c, s = math.cos(self.theta), math.sin(self.theta)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        px, py = float(self.pos[0]), float(self.pos[1])
        return [(lp @ R.T) + np.array([px, py], dtype=np.float64) for lp in self.local_polys]

    def aabb(self, wpolys: list[np.ndarray] | None = None) -> tuple[float, float, float, float]:
        if self.kind == "circle":
            x, y, r = float(self.pos[0]), float(self.pos[1]), self.radius
            return (x - r, y - r, x + r, y + r)
        ps = self.world_polys() if wpolys is None else wpolys
        if not ps:
            x, y = float(self.pos[0]), float(self.pos[1])
            return (x, y, x, y)
        mn_x = min(float(p[:, 0].min()) for p in ps)
        mn_y = min(float(p[:, 1].min()) for p in ps)
        mx_x = max(float(p[:, 0].max()) for p in ps)
        mx_y = max(float(p[:, 1].max()) for p in ps)
        return (mn_x, mn_y, mx_x, mx_y)


@dataclass
class _Contact2D:
    idx_a: int
    idx_b: int
    point: np.ndarray
    normal: np.ndarray  # points from A -> B
    penetration: float


def _point_in_convex_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Check if 2D point lies inside CCW convex polygon."""
    n = len(poly)
    px, py = float(pt[0]), float(pt[1])
    for i in range(n):
        j = (i + 1) % n
        ex = float(poly[j, 0] - poly[i, 0])
        ey = float(poly[j, 1] - poly[i, 1])
        if ex * (py - float(poly[i, 1])) - ey * (px - float(poly[i, 0])) < -1e-7:
            return False
    return True


def _circle_vs_poly_contact(
    idx_c: int,
    c_pos: np.ndarray,
    radius: float,
    idx_p: int,
    poly: np.ndarray,
) -> _Contact2D | None:
    """Exact circle vs. CCW convex polygon contact (normal points circle -> poly)."""
    n = len(poly)
    best_d2 = float("inf")
    best_cp = poly[0]
    best_out_n = np.array([0.0, 1.0], dtype=np.float64)
    cx, cy = float(c_pos[0]), float(c_pos[1])

    inside = True
    min_edge_sep = -float("inf")
    best_in_n = np.array([0.0, 1.0], dtype=np.float64)

    for i in range(n):
        j = (i + 1) % n
        ax, ay = float(poly[i, 0]), float(poly[i, 1])
        bx, by = float(poly[j, 0]), float(poly[j, 1])
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen < 1e-8:
            continue
        # Outward unit normal of CCW edge
        nx, ny = ey / elen, -ex / elen
        sep = (cx - ax) * nx + (cy - ay) * ny
        if sep > 0.0:
            inside = False
        if sep > min_edge_sep:
            min_edge_sep = sep
            best_in_n = np.array([nx, ny], dtype=np.float64)

        t = max(0.0, min(1.0, ((cx - ax) * ex + (cy - ay) * ey) / (elen * elen)))
        px, py = ax + t * ex, ay + t * ey
        dx, dy = cx - px, cy - py
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_cp = np.array([px, py], dtype=np.float64)
            best_out_n = np.array([nx, ny], dtype=np.float64)

    if inside:
        # Circle center inside polygon: push circle out along best_in_n -> normal A(circle)->B(poly) = -best_in_n
        pen = radius - min_edge_sep
        return _Contact2D(idx_c, idx_p, c_pos.copy(), -best_in_n, float(pen))

    if best_d2 >= radius * radius:
        return None
    d = math.sqrt(max(best_d2, 1e-12))
    # Vector from poly closest point to circle center
    if d > 1e-6:
        n_p2c = (c_pos - best_cp) / d
    else:
        n_p2c = best_out_n
    # Normal must point A(circle) -> B(poly) = -n_p2c
    return _Contact2D(idx_c, idx_p, best_cp, -n_p2c, float(radius - d))


def _sat_poly_vs_poly_contacts(
    idx_a: int,
    poly_a: np.ndarray,
    idx_b: int,
    poly_b: np.ndarray,
) -> list[_Contact2D]:
    """Separating Axis Theorem (SAT) convex polygon vs. polygon contact manifold (up to 2 points).

    Normal points from A -> B.
    """
    best_pen = float("inf")
    best_axis: np.ndarray | None = None
    ref_is_a = True

    def _test_axes(p1: np.ndarray, p2: np.ndarray, is_a: bool) -> bool:
        nonlocal best_pen, best_axis, ref_is_a
        n = len(p1)
        for i in range(n):
            j = (i + 1) % n
            ex = float(p1[j, 0] - p1[i, 0])
            ey = float(p1[j, 1] - p1[i, 1])
            elen = math.hypot(ex, ey)
            if elen < 1e-8:
                continue
            ax, ay = ey / elen, -ex / elen
            proj1 = p1[:, 0] * ax + p1[:, 1] * ay
            proj2 = p2[:, 0] * ax + p2[:, 1] * ay
            max1, min1 = float(proj1.max()), float(proj1.min())
            max2, min2 = float(proj2.max()), float(proj2.min())
            if max1 < min2 or max2 < min1:
                return False
            pen = min(max1 - min2, max2 - min1)
            if pen < best_pen:
                best_pen = pen
                best_axis = np.array([ax, ay], dtype=np.float64)
                ref_is_a = is_a
        return True

    if not _test_axes(poly_a, poly_b, True):
        return []
    if not _test_axes(poly_b, poly_a, False):
        return []
    if best_axis is None or best_pen <= 1e-7:
        return []

    # Ensure normal points from A's centroid toward B's centroid
    ca = poly_a.mean(axis=0)
    cb = poly_b.mean(axis=0)
    normal = best_axis.copy()
    if float(np.dot(cb - ca, normal)) < 0.0:
        normal = -normal

    # Collect deepest incident vertices (up to 2 contact points for stable flat-edge resting & torque!)
    contacts: list[_Contact2D] = []
    if ref_is_a:
        # B's vertices penetrating A (minimum projection along normal)
        projs = poly_b @ normal
        mn = float(projs.min())
        for vi in range(len(poly_b)):
            if float(projs[vi]) <= mn + 2.5:
                contacts.append(_Contact2D(idx_a, idx_b, poly_b[vi].copy(), normal, float(best_pen)))
    else:
        # A's vertices penetrating B (maximum projection along normal)
        projs = poly_a @ normal
        mx = float(projs.max())
        for vi in range(len(poly_a)):
            if float(projs[vi]) >= mx - 2.5:
                contacts.append(_Contact2D(idx_a, idx_b, poly_a[vi].copy(), normal, float(best_pen)))

    if not contacts:
        contacts.append(_Contact2D(idx_a, idx_b, 0.5 * (ca + cb), normal, float(best_pen)))
    return contacts[:2]


def _container_wall_polys(points: list[list[float]], width: float) -> list[np.ndarray]:
    """Convert Virtual Tools `Container` polyline (`points`, `width`) into solid rectangular walls."""
    pts = np.asarray(points, dtype=np.float64)
    hw = max(2.5, 0.5 * float(width))
    walls: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            continue
        t = d / ln
        n = np.array([-t[1], t[0]], dtype=np.float64) * hw
        poly = _ensure_ccw(np.stack([a - n, b - n, b + n, a + n], axis=0))
        walls.append(poly)
    return walls


class RigidBody2DSim:
    """Deterministic 2D Sequential-Impulse Rotational Rigid-Body Simulator (Catto 2006/2014)
    directly over real Allen et al. (2020) Virtual Tools JSON worlds.

    Supports:
      - Full SE(2) linear + angular dynamics `(x, y, theta, vx, vy, omega)` & torque `r x j`,
      - Dynamic balls, dynamic polygons & dynamic compound levers (`Catapult`, `SeeSaw`, `Table`,
        `Unbox` Lid, `Bridge`, `Balance`),
      - Static walls, slopes, blockers, and physical goal container rim segments,
      - Dropping EITHER exact JSON multi-polygon tools (`override_tool_polys=None`) OR
        agent-learned **`64 B` `KBranchShape`** box-union tools (`override_tool_polys={tname: polys}`)!
    """

    def __init__(
        self,
        level: dict[str, Any],
        *,
        restitution: float = 0.55,
        friction: float = 0.45,
        override_tool_polys: dict[str, list[np.ndarray]] | None = None,
    ) -> None:
        self.level = level
        self.dims = [float(level["dims"][0]), float(level["dims"][1])]
        self.gravity = -abs(float(level.get("gravity", 200.0)))
        self.restitution = float(restitution)
        self.friction = float(friction)
        self.override_tool_polys = override_tool_polys

        objs = level["objects"]
        goal_obj = objs["Goal"]
        gpts = np.asarray(goal_obj.get("points", goal_obj.get("vertices", [[330, 5], [375, 100]])), dtype=np.float64)
        self.goal_min = gpts.min(axis=0)
        self.goal_max = gpts.max(axis=0)
        self.goal_center = 0.5 * (self.goal_min + self.goal_max)
        self.ball_init = np.array(objs["Ball"]["position"], dtype=np.float64)

        # Pre-parse base world bodies once for fast cloning per rollout
        self._template_bodies: list[RigidBody2D] = []
        self._ball_idx: int = -1
        for name in sorted(objs.keys()):
            spec = objs[name]
            otype = spec.get("type", "Poly")
            dens = float(spec.get("density", 1.0)) if str(spec.get("density", 1.0)) not in ("0", "0.0") else 0.0
            is_static = dens <= 0.0 or name.startswith("_") or name == "Goal"
            if otype == "Ball":
                r = float(spec.get("radius", 15.0))
                pos = np.array(spec["position"], dtype=np.float64)
                m = max(1.0, dens * math.pi * r * r)
                inertia = 0.5 * m * r * r
                self._ball_idx = len(self._template_bodies)
                self._template_bodies.append(
                    RigidBody2D(
                        name=name,
                        kind="circle",
                        pos=pos,
                        inv_mass=0.0 if is_static else (1.0 / m),
                        inv_inertia=0.0 if is_static else (1.0 / inertia),
                        radius=r,
                        restitution=self.restitution,
                        friction=self.friction,
                        is_static=is_static,
                    )
                )
            elif otype == "Container":
                walls = _container_wall_polys(spec["points"], float(spec.get("width", 10.0)))
                if not walls:
                    continue
                if is_static:
                    all_v = np.concatenate(walls, axis=0)
                    ctr = all_v.mean(axis=0)
                    self._template_bodies.append(
                        RigidBody2D(
                            name=name,
                            kind="compound",
                            pos=ctr,
                            local_polys=[w - ctr for w in walls],
                            restitution=self.restitution * 0.7,
                            friction=self.friction,
                            is_static=True,
                        )
                    )
                else:
                    m, com, ii, lps = _compound_mass_props(walls, dens)
                    self._template_bodies.append(
                        RigidBody2D(
                            name=name,
                            kind="compound",
                            pos=com,
                            inv_mass=1.0 / max(m, 1.0),
                            inv_inertia=1.0 / max(ii, 10.0),
                            local_polys=lps,
                            restitution=self.restitution,
                            friction=self.friction,
                            is_static=False,
                        )
                    )
            elif otype == "Compound":
                polys = [_ensure_ccw(np.asarray(p, dtype=np.float64)) for p in spec["polys"]]
                m, com, ii, lps = _compound_mass_props(polys, max(dens, 1.0))
                self._template_bodies.append(
                    RigidBody2D(
                        name=name,
                        kind="compound",
                        pos=com,
                        inv_mass=0.0 if is_static else (1.0 / max(m, 1.0)),
                        inv_inertia=0.0 if is_static else (1.0 / max(ii, 10.0)),
                        local_polys=lps,
                        restitution=self.restitution,
                        friction=self.friction,
                        is_static=is_static,
                    )
                )
            elif otype == "Poly" and "vertices" in spec:
                poly = _ensure_ccw(np.asarray(spec["vertices"], dtype=np.float64))
                if is_static:
                    ctr = poly.mean(axis=0)
                    self._template_bodies.append(
                        RigidBody2D(
                            name=name,
                            kind="compound",
                            pos=ctr,
                            local_polys=[poly - ctr],
                            restitution=self.restitution,
                            friction=self.friction,
                            is_static=True,
                        )
                    )
                else:
                    m, com, ii, lps = _compound_mass_props([poly], max(dens, 1.0))
                    self._template_bodies.append(
                        RigidBody2D(
                            name=name,
                            kind="compound",
                            pos=com,
                            inv_mass=1.0 / max(m, 1.0),
                            inv_inertia=1.0 / max(ii, 10.0),
                            local_polys=lps,
                            restitution=self.restitution,
                            friction=self.friction,
                            is_static=False,
                        )
                    )
        # Pre-cache static world polygons & AABBs once (never moves across steps or rollouts!)
        self._static_wpolys: list[list[np.ndarray]] = [
            b.world_polys() if (b.is_static and b.kind == "compound") else []
            for b in self._template_bodies
        ]
        self._static_aabbs: list[tuple[float, float, float, float]] = [
            b.aabb(self._static_wpolys[i]) if b.is_static else (0.0, 0.0, 0.0, 0.0)
            for i, b in enumerate(self._template_bodies)
        ]

    def _make_tool_body(self, tool_name: str, drop_x: float, drop_y: float) -> RigidBody2D:
        use_dedup = self.override_tool_polys is not None and tool_name in self.override_tool_polys
        if use_dedup:
            raw_polys = [_ensure_ccw(np.asarray(p, dtype=np.float64)) for p in self.override_tool_polys[tool_name]]  # type: ignore[index]
        else:
            raw_polys = [_ensure_ccw(np.asarray(p, dtype=np.float64)) for p in self.level["tools"][tool_name]]
        m, com, ii, lps = _compound_mass_props(raw_polys, density=1.2, dedup_overlap=use_dedup)
        tx = float(np.clip(drop_x, 25.0, self.dims[0] - 25.0))
        ty = float(np.clip(drop_y, 25.0, self.dims[1] - 25.0))
        return RigidBody2D(
            name=f"Tool:{tool_name}",
            kind="compound",
            pos=np.array([tx, ty], dtype=np.float64) + com,
            inv_mass=1.0 / max(m, 1.0),
            inv_inertia=1.0 / max(ii, 10.0),
            local_polys=lps,
            restitution=self.restitution,
            friction=self.friction,
            is_static=False,
        )

    def rollout(
        self,
        tool_name: str | None,
        drop_x: float,
        drop_y: float,
        *,
        n_steps: int = 160,
        dt: float = 0.03,
        solver_iters: int = 6,
    ) -> tuple[bool, float, np.ndarray, float]:
        """Run deterministic 2D sequential-impulse rotational rigid-body rollout.

        Returns `(in_goal, min_dist_to_goal, final_ball_pos, max_abs_omega_rad_s)`.
        """
        bodies = [
            RigidBody2D(
                name=b.name,
                kind=b.kind,
                pos=b.pos.copy(),
                theta=b.theta,
                vel=b.vel.copy(),
                omega=b.omega,
                inv_mass=b.inv_mass,
                inv_inertia=b.inv_inertia,
                radius=b.radius,
                local_polys=b.local_polys,
                restitution=b.restitution,
                friction=b.friction,
                is_static=b.is_static,
            )
            for b in self._template_bodies
        ]

        # Reject invalid overlapping initial tool placement (exact Virtual Tools rule!)
        if tool_name is not None:
            tool = self._make_tool_body(tool_name, drop_x, drop_y)
            t_polys = tool.world_polys()
            t_bb = tool.aabb(t_polys)
            for b in bodies:
                if b.name.startswith("_"):
                    continue
                b_polys = b.world_polys() if b.kind == "compound" else []
                b_bb = b.aabb(b_polys)
                if t_bb[2] < b_bb[0] or b_bb[2] < t_bb[0] or t_bb[3] < b_bb[1] or b_bb[3] < t_bb[1]:
                    continue
                if b.kind == "circle":
                    if any(_circle_vs_poly_contact(0, b.pos, b.radius, 1, tp) is not None for tp in t_polys):
                        ball0 = bodies[self._ball_idx].pos
                        return False, float(np.linalg.norm(ball0 - self.goal_center)), ball0.copy(), 0.0
                else:
                    if any(_sat_poly_vs_poly_contacts(0, tp, 1, bp) for tp in t_polys for bp in b_polys):
                        ball0 = bodies[self._ball_idx].pos
                        return False, float(np.linalg.norm(ball0 - self.goal_center)), ball0.copy(), 0.0
            bodies.append(tool)

        n_b = len(bodies)
        dyn_indices = [i for i, b in enumerate(bodies) if not b.is_static]
        ball = bodies[self._ball_idx]
        min_dist = float(np.linalg.norm(ball.pos - self.goal_center))
        in_goal_steps = 0
        max_abs_omega = 0.0
        g_dt = self.gravity * dt
        gmin_x, gmin_y = float(self.goal_min[0]), float(self.goal_min[1])
        gmax_x, gmax_y = float(self.goal_max[0]), float(self.goal_max[1])
        gc_x, gc_y = float(self.goal_center[0]), float(self.goal_center[1])

        wpolys_all: list[list[np.ndarray]] = list(self._static_wpolys)
        aabbs: list[tuple[float, float, float, float]] = list(self._static_aabbs)
        if tool_name is not None:
            wpolys_all.append([])
            aabbs.append((0.0, 0.0, 0.0, 0.0))

        for _ in range(n_steps):
            # 1. Integrate gravity & mild air/angular damping + refresh ONLY dynamic body polys/AABBs
            for i in dyn_indices:
                b = bodies[i]
                b.vel[1] += g_dt
                b.vel[0] *= 0.998
                b.vel[1] *= 0.998
                b.omega *= 0.995
                if b.kind == "compound":
                    wp = b.world_polys()
                    wpolys_all[i] = wp
                    aabbs[i] = b.aabb(wp)
                else:
                    aabbs[i] = b.aabb()

            # 2. Broad-phase AABB + narrow-phase exact circle/polygon SAT contact generation (dyn vs all!)
            contacts: list[_Contact2D] = []
            for di_pos, i in enumerate(dyn_indices):
                bi = bodies[i]
                ai = aabbs[i]
                for j in range(n_b):
                    if j == i:
                        continue
                    bj = bodies[j]
                    if (not bj.is_static) and j < i:
                        continue
                    aj = aabbs[j]
                    if ai[2] < aj[0] or aj[2] < ai[0] or ai[3] < aj[1] or aj[3] < ai[1]:
                        continue
                    if bi.kind == "circle" and bj.kind == "compound":
                        for pj in wpolys_all[j]:
                            c = _circle_vs_poly_contact(i, bi.pos, bi.radius, j, pj)
                            if c is not None:
                                contacts.append(c)
                    elif bj.kind == "circle" and bi.kind == "compound":
                        for pi in wpolys_all[i]:
                            c = _circle_vs_poly_contact(j, bj.pos, bj.radius, i, pi)
                            if c is not None:
                                contacts.append(c)
                    elif bi.kind == "compound" and bj.kind == "compound":
                        for pi in wpolys_all[i]:
                            for pj in wpolys_all[j]:
                                contacts.extend(_sat_poly_vs_poly_contacts(i, pi, j, pj))

            # 3. Erin Catto Sequential Impulse (Projected Gauss-Seidel) scalar velocity solver with torque!
            if contacts:
                n_c = len(contacts)
                acc_jn = [0.0] * n_c
                acc_jt = [0.0] * n_c
                # Precompute per-contact scalars once outside solver iterations
                c_data = []
                for c in contacts:
                    ba, bb = bodies[c.idx_a], bodies[c.idx_b]
                    cpx, cpy = float(c.point[0]), float(c.point[1])
                    ra_x, ra_y = cpx - float(ba.pos[0]), cpy - float(ba.pos[1])
                    rb_x, rb_y = cpx - float(bb.pos[0]), cpy - float(bb.pos[1])
                    nx, ny = float(c.normal[0]), float(c.normal[1])
                    tx, ty = -ny, nx
                    va_x = float(ba.vel[0]) - ba.omega * ra_y
                    va_y = float(ba.vel[1]) + ba.omega * ra_x
                    vb_x = float(bb.vel[0]) - bb.omega * rb_y
                    vb_y = float(bb.vel[1]) + bb.omega * rb_x
                    vn0 = (vb_x - va_x) * nx + (vb_y - va_y) * ny
                    e = ba.restitution if ba.restitution < bb.restitution else bb.restitution
                    rbias = -e * vn0 if vn0 < -18.0 else 0.0
                    rn_a = ra_x * ny - ra_y * nx
                    rn_b = rb_x * ny - rb_y * nx
                    rt_a = ra_x * ty - ra_y * tx
                    rt_b = rb_x * ty - rb_y * tx
                    k_n = ba.inv_mass + bb.inv_mass + rn_a * rn_a * ba.inv_inertia + rn_b * rn_b * bb.inv_inertia
                    k_t = ba.inv_mass + bb.inv_mass + rt_a * rt_a * ba.inv_inertia + rt_b * rt_b * bb.inv_inertia
                    baum = 0.20 * max(0.0, c.penetration - 0.35) / dt
                    mu = math.sqrt(max(0.0, ba.friction * bb.friction))
                    c_data.append((ba, bb, ra_x, ra_y, rb_x, rb_y, nx, ny, tx, ty, rn_a, rn_b, rt_a, rt_b, k_n, k_t, rbias, baum, mu, c.penetration))

                for _it in range(solver_iters):
                    for ci, (ba, bb, ra_x, ra_y, rb_x, rb_y, nx, ny, tx, ty, rn_a, rn_b, rt_a, rt_b, k_n, k_t, rbias, baum, mu, _) in enumerate(c_data):
                        if k_n < 1e-12:
                            continue
                        rvx = (float(bb.vel[0]) - bb.omega * rb_y) - (float(ba.vel[0]) - ba.omega * ra_y)
                        rvy = (float(bb.vel[1]) + bb.omega * rb_x) - (float(ba.vel[1]) + ba.omega * ra_x)
                        vn = rvx * nx + rvy * ny
                        d_jn = -(vn - rbias - baum) / k_n
                        old_jn = acc_jn[ci]
                        new_jn = old_jn + d_jn
                        if new_jn < 0.0:
                            new_jn = 0.0
                        d_jn = new_jn - old_jn
                        acc_jn[ci] = new_jn

                        jx, jy = d_jn * nx, d_jn * ny
                        if not ba.is_static:
                            ba.vel[0] -= jx * ba.inv_mass
                            ba.vel[1] -= jy * ba.inv_mass
                            ba.omega -= rn_a * d_jn * ba.inv_inertia
                        if not bb.is_static:
                            bb.vel[0] += jx * bb.inv_mass
                            bb.vel[1] += jy * bb.inv_mass
                            bb.omega += rn_b * d_jn * bb.inv_inertia

                        if k_t < 1e-12:
                            continue
                        rvx2 = (float(bb.vel[0]) - bb.omega * rb_y) - (float(ba.vel[0]) - ba.omega * ra_y)
                        rvy2 = (float(bb.vel[1]) + bb.omega * rb_x) - (float(ba.vel[1]) + ba.omega * ra_x)
                        vt = rvx2 * tx + rvy2 * ty
                        d_jt = -vt / k_t
                        max_jt = mu * acc_jn[ci]
                        old_jt = acc_jt[ci]
                        new_jt = old_jt + d_jt
                        if new_jt > max_jt:
                            new_jt = max_jt
                        elif new_jt < -max_jt:
                            new_jt = -max_jt
                        d_jt = new_jt - old_jt
                        acc_jt[ci] = new_jt

                        fx, fy = d_jt * tx, d_jt * ty
                        if not ba.is_static:
                            ba.vel[0] -= fx * ba.inv_mass
                            ba.vel[1] -= fy * ba.inv_mass
                            ba.omega -= rt_a * d_jt * ba.inv_inertia
                        if not bb.is_static:
                            bb.vel[0] += fx * bb.inv_mass
                            bb.vel[1] += fy * bb.inv_mass
                            bb.omega += rt_b * d_jt * bb.inv_inertia

                # 4. Gentle positional projection to prevent fulcrum sinking
                for ba, bb, _, _, _, _, nx, ny, _, _, _, _, _, _, _, _, _, _, _, pen in c_data:
                    inv_sum = ba.inv_mass + bb.inv_mass
                    if inv_sum <= 1e-12:
                        continue
                    corr = max(0.0, pen - 0.35) * 0.45 / inv_sum
                    if corr > 0.0:
                        if not ba.is_static:
                            ba.pos[0] -= nx * (corr * ba.inv_mass)
                            ba.pos[1] -= ny * (corr * ba.inv_mass)
                        if not bb.is_static:
                            bb.pos[0] += nx * (corr * bb.inv_mass)
                            bb.pos[1] += ny * (corr * bb.inv_mass)

            # 5. Symplectic Euler position & angle integration
            for i in dyn_indices:
                b = bodies[i]
                b.pos[0] += b.vel[0] * dt
                b.pos[1] += b.vel[1] * dt
                b.theta += b.omega * dt
                ao = abs(b.omega)
                if ao > max_abs_omega:
                    max_abs_omega = ao

            # 6. Check goal containment
            bx, by = float(ball.pos[0]), float(ball.pos[1])
            dist = math.hypot(bx - gc_x, by - gc_y)
            if dist < min_dist:
                min_dist = dist
            if (gmin_x <= bx <= gmax_x) and (gmin_y <= by <= gmax_y):
                in_goal_steps += 1
                if in_goal_steps >= 5:
                    return True, 0.0, ball.pos.copy(), float(max_abs_omega)
            else:
                in_goal_steps = 0

        return False, float(min_dist), ball.pos.copy(), float(max_abs_omega)


# =============================================================================
# 3. F8c: Zero-LLM Deletable One-Way Lexical Skin (`read(write(f)) == f`)
#         Over Real CHILDES Eng-UK Caregiver-Child Utterances
# =============================================================================


@dataclass(frozen=True)
class SpeechActFrame:
    """Core-agnostic relational speech-act frame crossing the deletable lexical skin boundary.

    Contains strictly opaque integer entity/relation IDs, modality, polarity, and privilege tier —
    zero English strings or embeddings inside the core!
    """

    kind: Literal["NAMING", "GENERIC", "RECAST", "QUESTION", "ANSWER"]
    subj_id: int
    rel_id: int
    obj_id: int
    polarity: int = 1  # +1 supported / -1 negated
    modality: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"] = "USUALLY"
    wrong_obj_id: int | None = None  # populated on contrastive caregiver RECAST ("not X, it's Y")
    speaker_tier: int = PC.TIER_USER_FIAT


class OneWayLexicalSkin:
    """Deletable zero-LLM bidirectional lexical skin (`docs/personal-small-intelligence-direction.md §8.2`).

    Zero pretrained weights, zero word embeddings, zero encyclopedic world knowledge!
    Maps between surface English strings (or bijectively randomized nonce symbols for the
    skin-deletion invariance test!) and opaque integer `(entity_id, rel_id)` `SpeechActFrame`s.

    Guarantees:
      1. Exact round-trip identity: `read(write(f)) == f` for 100% of canonical frames across
         `NAMING`, `GENERIC`, `RECAST`, `QUESTION`, and `ANSWER`.
      2. Naturalistic parsing of real CHILDES Eng-UK caregiver-child naming, generic, recast,
         and Q&A utterances into the exact same `SpeechActFrame` schema.
      3. Deletability / symbol-randomization invariance: replacing surface strings with random
         nonce symbols leaves all internal core beliefs & EVOI choices bit-for-bit unchanged.
    """

    def __init__(self, *, nonce_mode: bool = False, seed: int = 0) -> None:
        self.nonce_mode = bool(nonce_mode)
        self._rng = np.random.default_rng(seed + 777)
        self.word_to_ent: dict[str, int] = {}
        self.ent_to_word: dict[int, str] = {}
        self.rel_name_to_id: dict[str, int] = {}
        self.rel_id_to_name: dict[int, str] = {}
        self._alias_map: dict[str, str] = {
            "doggie": "dog", "doggy": "dog", "puppy": "dog", "dogs": "dog",
            "kitty": "cat", "pussy": "cat", "cats": "cat",
            "birds": "bird", "birdie": "bird", "robins": "robin",
            "penguins": "penguin", "whales": "whale", "fishes": "fish",
            "mammals": "mammal", "elephants": "elephant", "horses": "horse",
            "pigs": "pig", "chickens": "chicken", "trains": "train",
            "boats": "boat", "windows": "window", "tigers": "tiger",
            "oranges": "orange", "apples": "apple", "plums": "plum",
            "lemons": "lemon", "cars": "car", "cows": "cow", "bears": "bear",
            "lions": "lion", "frogs": "frog", "monkeys": "monkey", "ducks": "duck",
            "snakes": "snake", "hyenas": "hyena", "hedgehogs": "hedgehog",
            "donkeys": "donkey", "pears": "pear", "baskets": "basket", "desks": "desk",
        }
        self._next_nonce: int = 1

    def register_entity(self, word: str, ent_id: int) -> str:
        w = word.strip().lower()
        if self.nonce_mode:
            if ent_id not in self.ent_to_word:
                tok = f"ent{self._next_nonce:03d}"
                self._next_nonce += 1
                self.ent_to_word[ent_id] = tok
                self.word_to_ent[tok] = ent_id
            return self.ent_to_word[ent_id]
        self.word_to_ent[w] = int(ent_id)
        self.ent_to_word[int(ent_id)] = w
        return w

    def register_relation(self, rel_name: str, rel_id: int) -> str:
        rn = rel_name.strip().lower()
        if self.nonce_mode:
            if rel_id not in self.rel_id_to_name:
                tok = f"rel{int(rel_id):02d}"
                self.rel_id_to_name[int(rel_id)] = tok
                self.rel_name_to_id[tok] = int(rel_id)
            return self.rel_id_to_name[int(rel_id)]
        self.rel_name_to_id[rn] = int(rel_id)
        self.rel_id_to_name[int(rel_id)] = rn
        return rn

    def _norm_tok(self, tok: str) -> str:
        t = tok.strip().lower()
        if self.nonce_mode:
            return t
        return self._alias_map.get(t, t)

    def write(self, frame: SpeechActFrame) -> str:
        """Linearize a structured `SpeechActFrame` to a canonical surface utterance."""
        s = self.ent_to_word[frame.subj_id]
        r = self.rel_id_to_name[frame.rel_id]
        o = self.ent_to_word[frame.obj_id]
        if frame.kind == "NAMING":
            return f"that is a {o} for {s} via {r}." if frame.polarity > 0 else f"that is not a {o} for {s} via {r}."
        if frame.kind == "GENERIC":
            mod = frame.modality.lower()
            if frame.polarity > 0:
                return f"{mod} {s} {r} {o}."
            return f"{mod} {s} not {r} {o}."
        if frame.kind == "RECAST":
            if frame.wrong_obj_id is not None:
                wo = self.ent_to_word[frame.wrong_obj_id]
                return f"no, {s} not {r} {wo}, {s} {r} {o}."
            if frame.polarity > 0:
                return f"no, actually {s} {r} {o}."
            return f"no, {s} not {r} {o}."
        if frame.kind == "QUESTION":
            return f"does {s} {r} {o}?"
        if frame.kind == "ANSWER":
            return f"yes, {s} {r} {o}." if frame.polarity > 0 else f"no, {s} does not {r} {o}."
        raise ValueError(f"Unknown frame kind: {frame.kind}")

    def read(self, text: str, *, speaker_tier: int = PC.TIER_USER_FIAT) -> SpeechActFrame | None:
        """Deterministically parse a canonical surface string back into a `SpeechActFrame`.

        Guaranteed exact inverse of `write`: `read(write(f), speaker_tier=f.speaker_tier) == f`.
        """
        t = text.strip().lower()

        # 1. Canonical NAMING
        m = re.fullmatch(r"that is (not )?a ([a-z0-9_]+) for ([a-z0-9_]+) via ([a-z0-9_]+)\.", t)
        if m:
            pol = -1 if m.group(1) else 1
            o_id = self.word_to_ent.get(self._norm_tok(m.group(2)))
            s_id = self.word_to_ent.get(self._norm_tok(m.group(3)))
            r_id = self.rel_name_to_id.get(m.group(4))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame("NAMING", int(s_id), int(r_id), int(o_id), polarity=pol, speaker_tier=speaker_tier)

        # 2. Canonical GENERIC
        m = re.fullmatch(r"(always|usually|sometimes|never) ([a-z0-9_]+) (not )?([a-z0-9_]+) ([a-z0-9_]+)\.", t)
        if m:
            mod = m.group(1).upper()
            pol = -1 if m.group(3) else 1
            s_id = self.word_to_ent.get(self._norm_tok(m.group(2)))
            r_id = self.rel_name_to_id.get(m.group(4))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(5)))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame(
                    "GENERIC", int(s_id), int(r_id), int(o_id),
                    polarity=pol, modality=mod, speaker_tier=speaker_tier,  # type: ignore[arg-type]
                )

        # 3. Canonical contrastive RECAST ("no, X not R W, X R Y.") or pure negative RECAST ("no, X not R Y.")
        m = re.fullmatch(r"no, ([a-z0-9_]+) not ([a-z0-9_]+) ([a-z0-9_]+), ([a-z0-9_]+) ([a-z0-9_]+) ([a-z0-9_]+)\.", t)
        if m:
            s_id = self.word_to_ent.get(self._norm_tok(m.group(1)))
            r_id = self.rel_name_to_id.get(m.group(2))
            wo_id = self.word_to_ent.get(self._norm_tok(m.group(3)))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(6)))
            if None not in (s_id, r_id, wo_id, o_id):
                return SpeechActFrame(
                    "RECAST", int(s_id), int(r_id), int(o_id),
                    polarity=1, modality="ALWAYS", wrong_obj_id=int(wo_id), speaker_tier=speaker_tier,
                )
        m = re.fullmatch(r"no, actually ([a-z0-9_]+) ([a-z0-9_]+) ([a-z0-9_]+)\.", t)
        if m:
            s_id = self.word_to_ent.get(self._norm_tok(m.group(1)))
            r_id = self.rel_name_to_id.get(m.group(2))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(3)))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame(
                    "RECAST", int(s_id), int(r_id), int(o_id),
                    polarity=1, modality="ALWAYS", wrong_obj_id=None, speaker_tier=speaker_tier,
                )
        m = re.fullmatch(r"no, ([a-z0-9_]+) not ([a-z0-9_]+) ([a-z0-9_]+)\.", t)
        if m:
            s_id = self.word_to_ent.get(self._norm_tok(m.group(1)))
            r_id = self.rel_name_to_id.get(m.group(2))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(3)))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame(
                    "RECAST", int(s_id), int(r_id), int(o_id),
                    polarity=-1, modality="NEVER", wrong_obj_id=None, speaker_tier=speaker_tier,
                )

        # 4. Canonical QUESTION
        m = re.fullmatch(r"does ([a-z0-9_]+) ([a-z0-9_]+) ([a-z0-9_]+)\?", t)
        if m:
            s_id = self.word_to_ent.get(self._norm_tok(m.group(1)))
            r_id = self.rel_name_to_id.get(m.group(2))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(3)))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame("QUESTION", int(s_id), int(r_id), int(o_id), speaker_tier=speaker_tier)

        # 5. Canonical ANSWER
        m = re.fullmatch(r"(yes|no), ([a-z0-9_]+) (does not )?([a-z0-9_]+) ([a-z0-9_]+)\.", t)
        if m:
            pol = 1 if (m.group(1) == "yes" and not m.group(3)) else -1
            s_id = self.word_to_ent.get(self._norm_tok(m.group(2)))
            r_id = self.rel_name_to_id.get(m.group(4))
            o_id = self.word_to_ent.get(self._norm_tok(m.group(5)))
            if None not in (s_id, r_id, o_id):
                return SpeechActFrame("ANSWER", int(s_id), int(r_id), int(o_id), polarity=pol, speaker_tier=speaker_tier)

        return None

    def parse_natural_childes_turn(
        self,
        child_utt: str,
        adult_utt: str,
        *,
        coattended_subj_id: int,
        rel_is_a: int,
        rel_has_part: int,
        rel_made_of: int,
        rel_can: int,
        rel_likes: int,
        rel_lives_in: int,
        speaker_tier: int = PC.TIER_USER_FIAT,
    ) -> list[SpeechActFrame]:
        """Deterministically parse a REAL naturalistic CHILDES Eng-UK parent-child utterance pair
        (zero pretrained weights!) into structured `SpeechActFrame`s.
        """
        ua = child_utt.strip().lower()
        ub = adult_utt.strip().lower()
        frames: list[SpeechActFrame] = []

        # 1. Contrastive Caregiver RECAST: child names X, adult says "no that's a/an Y" or "no it's not a X"
        if re.search(r"\b(?:no|not|isn't)\b", ub):
            # Look for explicit adult replacement label: "no that's a(n) Y"
            m_rep = re.search(r"\b(?:that's|that is|it's|it is|this is)\s+(?:a|an)\s+([a-z]+)\b", ub)
            m_neg = re.search(r"\b(?:not|isn't)\s+(?:a|an)?\s*([a-z]+)\b", ub)
            child_nouns = [self._norm_tok(w) for w in re.findall(r"[a-z]+", ua) if self._norm_tok(w) in self.word_to_ent]
            if m_rep:
                right_w = self._norm_tok(m_rep.group(1))
                if right_w in self.word_to_ent:
                    wrong_w = next((cw for cw in child_nouns if cw != right_w), None)
                    frames.append(
                        SpeechActFrame(
                            kind="RECAST",
                            subj_id=coattended_subj_id,
                            rel_id=rel_is_a,
                            obj_id=self.word_to_ent[right_w],
                            polarity=1,
                            modality="ALWAYS",
                            wrong_obj_id=self.word_to_ent[wrong_w] if wrong_w is not None else None,
                            speaker_tier=speaker_tier,
                        )
                    )
                    return frames
            if m_neg:
                neg_w = self._norm_tok(m_neg.group(1))
                if neg_w in self.word_to_ent:
                    frames.append(
                        SpeechActFrame(
                            kind="RECAST",
                            subj_id=coattended_subj_id,
                            rel_id=rel_is_a,
                            obj_id=self.word_to_ent[neg_w],
                            polarity=-1,
                            modality="NEVER",
                            wrong_obj_id=None,
                            speaker_tier=speaker_tier,
                        )
                    )
                    return frames

        # 2. Naturalistic Caregiver GENERIC statements (plural/kind subject + predicate)
        if "?" not in ub:
            # e.g. "windows are made out_of glass ."
            m_mat = re.search(r"\b([a-z]+)\s+are\s+made\s+(?:out_of|of)\s+([a-z]+)\b", ub)
            if m_mat:
                s_w, o_w = self._norm_tok(m_mat.group(1)), self._norm_tok(m_mat.group(2))
                if s_w in self.word_to_ent and o_w in self.word_to_ent:
                    frames.append(SpeechActFrame("GENERIC", self.word_to_ent[s_w], rel_made_of, self.word_to_ent[o_w], polarity=1, modality="USUALLY", speaker_tier=speaker_tier))
            # e.g. "pigs don't swim .", "trains don't fly .", "oranges don't jump ."
            m_neg_can = re.search(r"\b([a-z]+)\s+(?:don't|do not|can't|cannot)\s+([a-z]+)\b", ub)
            if m_neg_can:
                s_w, act_w = self._norm_tok(m_neg_can.group(1)), self._norm_tok(m_neg_can.group(2))
                if s_w in self.word_to_ent and act_w in self.word_to_ent:
                    frames.append(SpeechActFrame("GENERIC", self.word_to_ent[s_w], rel_can, self.word_to_ent[act_w], polarity=-1, modality="NEVER", speaker_tier=speaker_tier))
            # e.g. "boats go in the water ."
            m_loc = re.search(r"\b([a-z]+)\s+(?:go|live)\s+in\s+(?:the\s+)?([a-z]+)\b", ub)
            if m_loc:
                s_w, loc_w = self._norm_tok(m_loc.group(1)), self._norm_tok(m_loc.group(2))
                if s_w in self.word_to_ent and loc_w in self.word_to_ent:
                    frames.append(SpeechActFrame("GENERIC", self.word_to_ent[s_w], rel_lives_in, self.word_to_ent[loc_w], polarity=1, modality="USUALLY", speaker_tier=speaker_tier))
            # e.g. "well pussy cats like fish .", "i think cats like chicken ."
            m_like = re.search(r"\b([a-z]+)\s+like\s+([a-z]+)\b", ub)
            if m_like:
                s_w, o_w = self._norm_tok(m_like.group(1)), self._norm_tok(m_like.group(2))
                if s_w in self.word_to_ent and o_w in self.word_to_ent:
                    frames.append(SpeechActFrame("GENERIC", self.word_to_ent[s_w], rel_likes, self.word_to_ent[o_w], polarity=1, modality="USUALLY", speaker_tier=speaker_tier))
            # e.g. "elephants have big flappy ears and thick legs and a long trunk ."
            m_have = re.search(r"\b([a-z]+)\s+have\s+(.+)", ub)
            if m_have:
                s_w = self._norm_tok(m_have.group(1))
                if s_w in self.word_to_ent:
                    for tok in re.findall(r"[a-z]+", m_have.group(2)):
                        ow = self._norm_tok(tok)
                        if ow in self.word_to_ent and ow != s_w:
                            frames.append(SpeechActFrame("GENERIC", self.word_to_ent[s_w], rel_has_part, self.word_to_ent[ow], polarity=1, modality="USUALLY", speaker_tier=speaker_tier))
            if frames:
                return frames

        # 3. Naturalistic Co-Attended NAMING: "that's a cat .", "it's a donkey ."
        m_nam = re.search(r"\b(?:that's|that is|this is|it's|it is)\s+(?:a|an)\s+([a-z]+)\b", ub)
        if m_nam and "?" not in ub:
            o_w = self._norm_tok(m_nam.group(1))
            if o_w in self.word_to_ent:
                frames.append(
                    SpeechActFrame("NAMING", coattended_subj_id, rel_is_a, self.word_to_ent[o_w], polarity=1, speaker_tier=speaker_tier)
                )
        return frames

    def persistent_bytes(self) -> int:
        # Pure lexicon table: ~24 B per word-ID entry, zero neural parameters!
        return 24 * (len(self.word_to_ent) + len(self.rel_name_to_id))
