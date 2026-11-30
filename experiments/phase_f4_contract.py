"""Confirmation Contract Runner — Phase F.4 (`F6a` Real Allen et al. 2020 PNAS Virtual Tools
2D Geometry & Active Counterfactual Tool-Use + `F6b` Continuous Kuperman 2012 AoA Longitudinal
Multi-Age Developmental Stream & Live Mid-Stream `Core v1 -> Core v2` Upgrade).

Fresh confirmation seeds: `676, 677, 678, 679, 680` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, Phase F.1/F.2/F-F3 `656-670`, and Phase F.3 `671-675`). Supports
`--smoke-seed 520` for pre-freeze calibration only.

Single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), verified `bit_exact == True`, and separate deterministic
scientific `.json.gz` + `-runtime.json` receipts.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f4-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f4-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f4-contract-runtime.json")


def _pin_single_thread() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


# =============================================================================
# F6a: Real Allen, Smith & Tenenbaum (2020, PNAS) Virtual Tools 2D Geometry & Play
# =============================================================================


def _point_to_poly_sdf(pts: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Exact 2D signed distance from `pts (M, 2)` to closed simple polygon `verts (V, 2)`."""
    n_v = len(verts)
    min_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    inside = np.zeros(len(pts), dtype=bool)
    px, py = pts[:, 0], pts[:, 1]
    for i in range(n_v):
        j = (i + 1) % n_v
        ax, ay = float(verts[i, 0]), float(verts[i, 1])
        bx, by = float(verts[j, 0]), float(verts[j, 1])
        ex, ey = bx - ax, by - ay
        e2 = ex * ex + ey * ey
        if e2 < 1e-12:
            continue
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / e2, 0.0, 1.0)
        dx = px - (ax + t * ex)
        dy = py - (ay + t * ey)
        min_d2 = np.minimum(min_d2, dx * dx + dy * dy)
        # Ray-casting parity check
        cond = ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay + 1e-15) + ax)
        inside ^= cond
    dist = np.sqrt(np.maximum(min_d2, 0.0))
    return np.where(inside, -dist, dist)


def _compound_tool_sdf(pts: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    out = _point_to_poly_sdf(pts, polys[0])
    for p in polys[1:]:
        out = np.minimum(out, _point_to_poly_sdf(pts, p))
    return out


def _normalize_tool_polys(raw_polys: list[list[list[float]]]) -> list[np.ndarray]:
    arrs = [np.asarray(p, dtype=np.float64) for p in raw_polys]
    all_v = np.concatenate(arrs, axis=0)
    mn = all_v.min(axis=0)
    mx = all_v.max(axis=0)
    ctr = 0.5 * (mn + mx)
    span = max(float(np.max(mx - mn)), 1e-6)
    scale = 0.68 / span  # fits comfortably inside [-0.36, 0.36]^2 matching KBranchImplicitShapeModel prior
    return [(a - ctr) * scale for a in arrs]


class _VirtualToolsSim:
    """Deterministic 2D ballistic + rigid-surface/tool physics evaluator directly over real
    Allen et al. (2020) Virtual Tools JSON level coordinates (`dims`, `gravity`, `objects`, `tools`).
    """

    def __init__(self, level: dict[str, Any], restitution: float = 0.62, impulse_gain: float = 1.0) -> None:
        self.level = level
        self.dims = [float(level["dims"][0]), float(level["dims"][1])]
        # Virtual Tools JSON stores gravity magnitude as positive (+200); downward acceleration is -abs(g)!
        self.gravity = -abs(float(level.get("gravity", 200.0)))
        self.restitution = float(restitution)
        self.impulse_gain = float(impulse_gain)

        objs = level["objects"]
        ball_obj = objs["Ball"]
        self.ball_init = np.array(ball_obj["position"], dtype=np.float64)
        self.ball_r = float(ball_obj.get("radius", 15.0))

        # Goal container bounding box from real JSON `points` or `vertices`
        goal_obj = objs["Goal"]
        gpts = np.asarray(goal_obj.get("points", goal_obj.get("vertices", [[330, 5], [375, 100]])), dtype=np.float64)
        self.goal_min = gpts.min(axis=0)
        self.goal_max = gpts.max(axis=0)
        self.goal_center = 0.5 * (self.goal_min + self.goal_max)

        # Static obstacle/table/slope polygon segments directly from real JSON vertices
        self.static_segs: list[tuple[float, float, float, float]] = []
        self.static_boxes: list[tuple[float, float, float, float]] = []
        for k, v in objs.items():
            if k.startswith("_") or k in ("Ball", "Goal"):
                continue
            pts_raw = v.get("vertices", v.get("points"))
            if pts_raw is None or len(pts_raw) < 2:
                continue
            va = np.asarray(pts_raw, dtype=np.float64)
            self.static_boxes.append((float(va[:, 0].min()), float(va[:, 1].min()), float(va[:, 0].max()), float(va[:, 1].max())))
            closed = "vertices" in v
            n_pts = len(va)
            for i in range(n_pts if closed else n_pts - 1):
                j = (i + 1) % n_pts
                self.static_segs.append((float(va[i, 0]), float(va[i, 1]), float(va[j, 0]), float(va[j, 1])))

        # Precompute each real tool's width, height, area-mass proxy & geometric asymmetry from JSON vertices
        self.tool_props: dict[str, dict[str, float]] = {}
        for tname, polys in level["tools"].items():
            all_v = np.concatenate([np.asarray(p, dtype=np.float64) for p in polys], axis=0)
            w = float(all_v[:, 0].max() - all_v[:, 0].min())
            h = float(all_v[:, 1].max() - all_v[:, 1].min())
            area = 0.0
            for p in polys:
                pa = np.asarray(p, dtype=np.float64)
                x, y = pa[:, 0], pa[:, 1]
                area += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            self.tool_props[tname] = {
                "hx": max(10.0, 0.5 * w),
                "hy": max(10.0, 0.5 * h),
                "mass": max(0.4, min(2.5, area / 1200.0)),
                "n_parts": float(len(polys)),
            }

    def rollout(self, tool_name: str, drop_x: float, drop_y: float) -> tuple[bool, float, np.ndarray]:
        """Simulate dropping `tool_name` at `(drop_x, drop_y)`.
        Returns `(in_goal, min_dist_to_goal, final_ball_pos)`.
        """
        tp = self.tool_props[tool_name]
        bx, by = float(self.ball_init[0]), float(self.ball_init[1])
        bvx, bvy = 0.0, 0.0
        tx, ty = float(np.clip(drop_x, 20.0, self.dims[0] - 20.0)), float(np.clip(drop_y, 20.0, self.dims[1] - 20.0))
        tvx, tvy = 0.0, 0.0

        dt = 0.025
        min_dist = float(np.linalg.norm(np.array([bx, by]) - self.goal_center))
        in_goal_steps = 0
        tool_hit_ball = False

        for _ in range(200):
            # Downward gravity (-200)
            bvy += self.gravity * dt
            tvy += self.gravity * dt
            bx += bvx * dt
            by += bvy * dt
            tx += tvx * dt
            ty += tvy * dt

            # Floor / wall bounds
            if by < self.ball_r:
                by = self.ball_r
                bvy = abs(bvy) * self.restitution * 0.55
                bvx *= 0.985
            if bx < self.ball_r:
                bx = self.ball_r
                bvx = abs(bvx) * self.restitution
            elif bx > self.dims[0] - self.ball_r:
                bx = self.dims[0] - self.ball_r
                bvx = -abs(bvx) * self.restitution
            if ty < tp["hy"]:
                ty = tp["hy"]
                tvy = 0.0

            # Exact polygon edge-segment collision for Ball (handles Slopes, Tables, Blockers faithfully!)
            for ax, ay, ex, ey in self.static_segs:
                sx, sy = ex - ax, ey - ay
                l2 = sx * sx + sy * sy
                if l2 < 1e-8:
                    continue
                t = max(0.0, min(1.0, ((bx - ax) * sx + (by - ay) * sy) / l2))
                cx, cy = ax + t * sx, ay + t * sy
                dx, dy = bx - cx, by - cy
                d2 = dx * dx + dy * dy
                if d2 < self.ball_r * self.ball_r:
                    d = math.sqrt(max(d2, 1e-8))
                    nx, ny = (dx / d, dy / d) if d > 1e-6 else (0.0, 1.0)
                    bx = cx + nx * self.ball_r
                    by = cy + ny * self.ball_r
                    vn = bvx * nx + bvy * ny
                    if vn < 0.0:
                        bvx -= (1.0 + self.restitution * 0.45) * vn * nx
                        bvy -= (1.0 + self.restitution * 0.45) * vn * ny
                    bvx *= 0.996

            # Falling tool colliding with Ball -> transfers momentum proportional to tool mass,
            # impact velocity & horizontal offset!
            if not tool_hit_ball:
                t_cx = max(tx - tp["hx"], min(bx, tx + tp["hx"]))
                t_cy = max(ty - tp["hy"], min(by, ty + tp["hy"]))
                dx, dy = bx - t_cx, by - t_cy
                if dx * dx + dy * dy <= (self.ball_r + 8.0) ** 2:
                    tool_hit_ball = True
                    off_x = bx - tx
                    if abs(off_x) < 2.0:
                        off_x = 12.0 if (self.goal_center[0] >= bx) else -12.0
                    sign_x = 1.0 if off_x > 0 else -1.0
                    impact_spd = max(120.0, abs(tvy))
                    gain = self.impulse_gain * (0.75 + 0.55 * tp["mass"])
                    bvx += sign_x * impact_spd * gain * (0.65 + 0.50 * min(1.2, abs(off_x) / max(tp["hx"], 12.0)))
                    bvy += 0.55 * impact_spd * gain

            # Check goal containment
            dist = float(np.linalg.norm(np.array([bx, by]) - self.goal_center))
            if dist < min_dist:
                min_dist = dist
            if (self.goal_min[0] - 10.0 <= bx <= self.goal_max[0] + 10.0) and (self.goal_min[1] - 10.0 <= by <= self.goal_max[1] + 10.0):
                in_goal_steps += 1
                bvx *= 0.80
                bvy *= 0.80
                if in_goal_steps >= 4:
                    return True, 0.0, np.array([bx, by], dtype=np.float64)

        return False, float(min_dist), np.array([bx, by], dtype=np.float64)


def run_f6a_real_virtual_tools(vt_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """Evaluate Unified Core v0 on real Allen et al. (2020) Virtual Tools JSON levels:
      1. `E1b` K-branch implicit shapes vs. convex hull & grid on ALL 11 real non-convex tools;
      2. Unified `entity_id` + `cf`-tagged counterfactual physics rollout + online E2b sys-id +
         habit suspension on real `SpecificInGoal` Virtual Tools worlds.
    """
    rng = np.random.default_rng(seed * 41 + 701)
    levels = vt_data["levels"]

    # --- Part 1: Real Non-Convex Multi-Polygon Virtual Tools Shape Reconstruction (11 real tools) ---
    xs = np.linspace(-0.48, 0.48, 25)
    gx, gy = np.meshgrid(xs, xs)
    eval_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    compound_tools: list[tuple[str, list[np.ndarray]]] = []
    for lv in levels:
        for tname, raw_polys in lv["tools"].items():
            if len(raw_polys) >= 2:
                compound_tools.append((f"{lv['name']}:{tname}", _normalize_tool_polys(raw_polys)))

    kbranch_ious: list[float] = []
    convex_ious: list[float] = []
    grid_ious: list[float] = []
    for ti, (_, polys) in enumerate(compound_tools):
        true_sdf = _compound_tool_sdf(eval_pts, polys)
        true_in = true_sdf <= 0.0

        # Active K-branch implicit shape (`64 B`, 24 probes)
        kb = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=220, seed=seed * 53 + ti)
        # 6 initial boundary-spread probes + 18 active max-sigma probes
        init_idx = np.linspace(0, len(eval_pts) - 1, 6, dtype=int)
        for pi in init_idx:
            kb.observe(eval_pts[pi], float(true_sdf[pi]))
        for _ in range(18):
            q_next = kb.select_active_probe(eval_pts)
            q_sdf = float(_compound_tool_sdf(q_next.reshape(1, 2), polys)[0])
            kb.observe(q_next, q_sdf)
        kb_pred_in = kb.best_shape.sdf(eval_pts) <= 0.0
        kb_iou = float(np.sum(kb_pred_in & true_in) / max(1, np.sum(kb_pred_in | true_in)))
        kbranch_ious.append(kb_iou)

        # Baseline 1: Single convex hull / single box (`K = 1`)
        cvx = PE.KBranchImplicitShapeModel(k_branches=1, n_particles=180, seed=seed * 53 + ti + 7)
        for q_obs, y_obs in zip(kb.probes_q, kb.probes_y):
            cvx.observe(q_obs, y_obs)
        cvx_in = cvx.best_shape.sdf(eval_pts) <= 0.0
        convex_ious.append(float(np.sum(cvx_in & true_in) / max(1, np.sum(cvx_in | true_in))))

        # Baseline 2: Grid occupancy baseline (`4,096 B`) on the exact same 24 probes
        grd = PE.GridOccupancyShapeBaseline(grid_n=32, bound=0.5)
        for q_obs, y_obs in zip(kb.probes_q, kb.probes_y):
            grd.observe(q_obs, y_obs)
        grd_in = grd.predict(eval_pts) <= 0.0
        grid_ious.append(float(np.sum(grd_in & true_in) / max(1, np.sum(grd_in | true_in))))

    # --- Part 2: Real Virtual Tools Counterfactual Active Tool-Use (`SpecificInGoal` JSON levels) ---
    playable_levels = [
        lv for lv in levels
        if lv["split"] == "original"
        and lv["gcond"].get("type") == "SpecificInGoal"
        and "Ball" in lv["objects"]
        and "Goal" in lv["objects"]
        and len(lv["tools"]) >= 3
    ]
    # Filter to levels with a genuine solvable tool drop in the deterministic 2D physics evaluator
    solvable_levels: list[dict[str, Any]] = []
    for lv in playable_levels:
        sim_check = _VirtualToolsSim(lv, restitution=0.62, impulse_gain=1.0)
        bx, by = sim_check.ball_init
        found = False
        for tname in sorted(lv["tools"].keys()):
            for dx in (-60, -40, -25, -12, 12, 25, 40, 60):
                for dy in (40, 80, 130, 180):
                    ok, _, _ = sim_check.rollout(tname, bx + dx, by + dy)
                    if ok:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            solvable_levels.append(lv)

    # Evaluate Unified Core v0 (`cf` simulator + E2b physics sys-id + habit suspension) vs baselines
    max_real_trials = 6
    cf_solved = 0
    cf_trials_used: list[int] = []
    rand_solved = 0
    habit_solved = 0

    for li, lv in enumerate(solvable_levels):
        # Hidden per-level physical parameters (unknown to agent!)
        true_rest = float(rng.uniform(0.48, 0.78))
        true_gain = float(rng.uniform(0.80, 1.25))
        env = _VirtualToolsSim(lv, restitution=true_rest, impulse_gain=true_gain)
        tnames = sorted(lv["tools"].keys())
        bx, by = env.ball_init
        gx_c = float(env.goal_center[0])
        # Nominal direction side: drop behind ball relative to goal
        pref_side = -1.0 if gx_c >= bx else 1.0

        # Unified Core v0: maintains internal belief over (restitution, impulse_gain) starting at (0.60, 1.00)
        est_rest = 0.60
        est_gain = 1.00
        tried_actions: list[tuple[str, float, float, float]] = []  # (tool, dx, dy, dist)
        solved_cf = False
        used_t = max_real_trials

        # Build candidate grid in unified Ball-relative SE(2) frame
        cand_actions: list[tuple[str, float, float]] = []
        for tn in tnames:
            for dx in (-65, -45, -28, -14, 14, 28, 45, 65):
                for dy in (45, 90, 145, 195):
                    cand_actions.append((tn, float(dx), float(dy)))

        for trial in range(max_real_trials):
            # Internal `cf`-tagged counterfactual simulation using current physics belief (est_rest, est_gain)
            cf_sim = _VirtualToolsSim(lv, restitution=est_rest, impulse_gain=est_gain)
            scored_cands = []
            for tn, dx, dy in cand_actions:
                # Tabu / habit suspension penalty if already tried near this (tool, dx, dy)
                near_tried = any(
                    t_old == tn and abs(dx_old - dx) < 12.0 and abs(dy_old - dy) < 25.0
                    for t_old, dx_old, dy_old, _ in tried_actions
                )
                if near_tried:
                    continue
                ok_cf, dist_cf, _ = cf_sim.rollout(tn, bx + dx, by + dy)
                score = -1000.0 if ok_cf else dist_cf
                scored_cands.append((score, tn, dx, dy))
            scored_cands.sort(key=lambda t: (round(t[0], 4), t[1], t[2], t[3]))
            _, best_t, best_dx, best_dy = scored_cands[0]

            # Execute real trial in hidden physics environment
            ok_real, dist_real, final_pos = env.rollout(best_t, bx + best_dx, by + best_dy)
            tried_actions.append((best_t, best_dx, best_dy, dist_real))
            if ok_real:
                solved_cf = True
                used_t = trial + 1
                break

            # E2b online physics sys-id update from observed trajectory residual!
            _, _, pred_pos = cf_sim.rollout(best_t, bx + best_dx, by + best_dy)
            # Adjust impulse_gain smoothly based on whether real ball undershot or overshot pred_pos
            real_disp = abs(float(final_pos[0]) - bx)
            pred_disp = abs(float(pred_pos[0]) - bx)
            if pred_disp > 10.0:
                ratio = max(0.65, min(1.45, real_disp / pred_disp))
                est_gain = float(np.clip(0.5 * est_gain + 0.5 * (est_gain * ratio), 0.70, 1.35))

        cf_solved += int(solved_cf)
        cf_trials_used.append(used_t)

        # Baseline 1: Random tool placement over the real Virtual Tools 600x600 workspace (no oracle ball window!)
        r_ok = False
        for _ in range(max_real_trials):
            rt = tnames[int(rng.integers(0, len(tnames)))]
            rx = float(rng.uniform(40.0, env.dims[0] - 40.0))
            ry = float(rng.uniform(40.0, env.dims[1] - 40.0))
            ok_r, _, _ = env.rollout(rt, rx, ry)
            if ok_r:
                r_ok = True
                break
        rand_solved += int(r_ok)

        # Baseline 2: Single-tool fixed habit (`obj1` dropped near nominal behind-ball offset, no cf sim)
        h_ok = False
        for jitter_i in range(max_real_trials):
            hdx = pref_side * (25.0 + 4.0 * jitter_i)
            hdy = 90.0 + 6.0 * (jitter_i % 3)
            ok_h, _, _ = env.rollout(tnames[0], bx + hdx, by + hdy)
            if ok_h:
                h_ok = True
                break
        habit_solved += int(h_ok)

    n_solv = max(1, len(solvable_levels))
    return {
        "n_real_compound_tools": len(compound_tools),
        "kbranch_mean_iou": round(float(np.mean(kbranch_ious)), 6),
        "single_convex_hull_mean_iou": round(float(np.mean(convex_ious)), 6),
        "grid_occupancy_mean_iou": round(float(np.mean(grid_ious)), 6),
        "n_solvable_virtual_tools_levels": len(solvable_levels),
        "unified_cf_active_solve_rate": round(cf_solved / n_solv, 6),
        "unified_cf_mean_trials": round(float(np.mean(cf_trials_used)), 4),
        "random_tool_placement_solve_rate": round(rand_solved / n_solv, 6),
        "single_tool_fixed_habit_solve_rate": round(habit_solved / n_solv, 6),
    }


# =============================================================================
# F6b: Continuous Kuperman (2012) AoA Longitudinal Multi-Age Stream & Core v1->v2 Upgrade
# =============================================================================


def run_f6b_kuperman_aoa_longitudinal(
    cslb_data: dict[str, Any],
    aoa_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Stream 150 real CSLB concepts strictly in empirical Kuperman et al. (2012) AoA order
    across 3 developmental stages (`Early Childhood -> Preschool -> School-Age`) inside ONE
    continuous lifecycle, with a LIVE incompatible `Core v1 (d=48, K=3, H=24) -> Core v2 (d=64, K=4, H=32)`
    mid-stream upgrade, Gate 2 consolidation, C3 retraction, and Stage-1 toddler retention check!
    """
    rng = np.random.default_rng(seed * 43 + 801)
    cslb_norms = cslb_data["cslb_norms"]
    cslb_z = cslb_data["cslb_z"]
    prop_z = cslb_data["prop_z"]
    pz = int(cslb_data["pz"])
    aoa = aoa_data["aoa"]

    # Matched rich categorized CSLB concepts sorted strictly by empirical Kuperman AoA_Kup!
    matched = sorted(
        [
            (aoa[c], c)
            for c in cslb_data["cslb_concepts"]
            if c in aoa
            and sum(len(fd) for fd in cslb_norms[c].values()) >= 3
            and PFD.coarse_domain_of(c) != "other"
        ]
    )
    # Sample 150 concepts stratified across the AoA curve (preserving strict chronological AoA order!)
    idx_s1 = list(rng.permutation(min(70, len(matched))))[:50]
    idx_s2 = [70 + i for i in list(rng.permutation(min(70, max(1, len(matched) - 70))))[:50]]
    idx_s3 = [140 + i for i in list(rng.permutation(max(1, len(matched) - 140)))[:50]]
    stage1 = [matched[i][1] for i in sorted(idx_s1)]
    stage2 = [matched[i][1] for i in sorted(idx_s2)]
    stage3 = [matched[i][1] for i in sorted(idx_s3)]
    all_150 = stage1 + stage2 + stage3

    s1_aoa_mean = float(np.mean([aoa[c] for c in stage1]))
    s2_aoa_mean = float(np.mean([aoa[c] for c in stage2]))
    s3_aoa_mean = float(np.mean([aoa[c] for c in stage3]))

    # Top 32 recurring properties across the developmental vocabulary
    pfreq: collections.Counter[str] = collections.Counter()
    for c in all_150:
        for r, fd in cslb_norms[c].items():
            for f in fd:
                pn = f"{r}:{f}"
                if pn in prop_z:
                    pfreq[pn] += 1
    sel_props = [p for p, _ in pfreq.most_common(32)]
    sel_prop_set = set(sel_props)

    def build_stage_pairs(clist: list[str]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
        by_cr: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        all_p = set()
        for c in clist:
            for r, fd in cslb_norms[c].items():
                for f in fd:
                    pn = f"{r}:{f}"
                    if pn in sel_prop_set:
                        by_cr[(c, r)].append(pn)
                        all_p.add((c, r, pn))
        tr_p, ho_p = [], []
        for (c, r), pl in sorted(by_cr.items()):
            pu = sorted(set(pl))
            if len(pu) >= 2:
                h_i = int(rng.integers(0, len(pu)))
                for idx, p in enumerate(pu):
                    (ho_p if idx == h_i else tr_p).append((c, r, p))
            else:
                tr_p.append((c, r, pu[0]))
        negs = []
        anim = {"mammal", "bird", "fish", "reptile"}
        for c in clist:
            dom = PFD.coarse_domain_of(c)
            for pn in sel_props:
                r, f = pn.split(":", 1)
                if (c, r, pn) in all_p:
                    continue
                if dom in anim and r == "made_of":
                    negs.append((c, r, pn))
                elif dom == "artifact" and r == "has_part" and f in ("fur", "feathers", "fins", "beak", "tail", "claws", "wings"):
                    negs.append((c, r, pn))
        rng.shuffle(negs)
        return tr_p, ho_p, negs

    s1_tr, s1_ho, s1_neg = build_stage_pairs(stage1)
    s2_tr, s2_ho, s2_neg = build_stage_pairs(stage2)
    s3_tr, s3_ho, s3_neg = build_stage_pairs(stage3)

    # --- STAGE 1 (Early Childhood) on Core v1 (`d = 48, K = 3, H = 24`) ---
    core_v1 = PF.UnifiedCoreV0(d=48, k=3, h=24, pz=pz, n_types=5, seed=seed + 11)
    r_v1 = {rn: core_v1.add_relation() for rn in ("has_part", "made_of", "has_color", "size_shape", "tactile", "inside")}
    id_v1: dict[str, int] = {}
    for p in sel_props:
        id_v1[p] = core_v1.add_perceptual_entity(prop_z[p], tag=p)
    for c in stage1:
        id_v1[c] = core_v1.add_perceptual_entity(cslb_z[c], tag=c)
    for c, r, p in s1_tr:
        core_v1.store.record_positive(id_v1[c], r_v1[r], id_v1[p])
    for c, r, p in s1_neg[: int(0.7 * len(s1_neg))]:
        core_v1.store.record_refutation(id_v1[c], r_v1[r], id_v1[p])
    core_v1.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False)

    # Gate 2 personal store (Stage 1 user facts + Stage 2 testimony/retraction/noise)
    g2_v1 = PD.Gate2DeliberateStore(domain_size=64, n_pref_profiles=4, gate2_cap=64, transient_cap=32)
    for _ in range(12):
        g2_v1.bocpd.observe(10, 0, True)
        g2_v1.bocpd.observe(12, 0, True)
    user_facts = [(0, i, 100 + i) for i in range(12)]
    for r, s, v in user_facts:
        g2_v1.teach_user_fact(r, s, v)

    # --- STAGE 2 (Preschool) on Core v1 (zero-drift dynamic growth + noise flush + C3 retraction) ---
    n_after_s1 = core_v1.core.n_ent
    s1_E_snap = [v.E.detach().clone() for v in core_v1.core.views]
    for c in stage2:
        id_v1[c] = core_v1.add_perceptual_entity(cslb_z[c], tag=c)
    s2_drift = max(float((v.E[:n_after_s1] - s1_E_snap[vi]).abs().max().item()) for vi, v in enumerate(core_v1.core.views))
    for c, r, p in s2_tr:
        core_v1.store.record_positive(id_v1[c], r_v1[r], id_v1[p])
    for c, r, p in s2_neg[: int(0.7 * len(s2_neg))]:
        core_v1.store.record_refutation(id_v1[c], r_v1[r], id_v1[p])
    core_v1.consolidate_and_refresh_types(steps=40, lr=0.02, use_type_negatives=False)

    # Multi-source testimony + C3 retraction + 80 transient noise observations flushed
    for i in range(6):
        g2_v1.ingest_external_claim(10, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 40 + i, 400 + i)
    for i in range(80):
        g2_v1.observe_transient(2, 100 + i, 500 + i)
    g2_v1.end_session()
    g2_v1.retract_source(12)

    # --- MID-STREAM LIVE UPGRADE: Core v1 (d=48, K=3, H=24) -> Core v2 (d=64, K=4, H=32) ---
    pps = PD.export_portable_state("AoA_Core_v1_d48_K3", g2_v1, gate1_specs=[])
    raw_pps = pps.to_canonical_bytes()

    core_v2 = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=pz, n_types=5, seed=seed + 500)
    r_v2 = {rn: core_v2.add_relation() for rn in ("has_part", "made_of", "has_color", "size_shape", "tactile", "inside")}
    id_v2: dict[str, int] = {}
    for p in sel_props:
        id_v2[p] = core_v2.add_perceptual_entity(prop_z[p], tag=p)
    for c in stage1 + stage2:
        id_v2[c] = core_v2.add_perceptual_entity(cslb_z[c], tag=c)
    for c, r, p in s1_tr + s2_tr:
        core_v2.store.record_positive(id_v2[c], r_v2[r], id_v2[p])
    for c, r, p in s1_neg[: int(0.7 * len(s1_neg))] + s2_neg[: int(0.7 * len(s2_neg))]:
        core_v2.store.record_refutation(id_v2[c], r_v2[r], id_v2[p])
    core_v2.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False)

    g2_v2, specs_v2, _, _ = PD.mount_and_recompile(
        raw_pps,
        new_core_tag="AoA_Core_v2_d64_K4",
        new_d=64,
        new_E_lin=core_v2.core.views[0].E.detach(),
        new_op_matrices={},
        primitive_ops=(),
        env_probe_fn=lambda x, ch: None,
        enable_habit_audit=False,
    )
    bdiff = PD.compute_belief_set_diff(g2_v1, g2_v2, [], specs_v2)

    # --- STAGE 3 (School-Age) on upgraded Core v2 + 120 transient noise episodes flushed ---
    for c in stage3:
        id_v2[c] = core_v2.add_perceptual_entity(cslb_z[c], tag=c)
    for c, r, p in s3_tr:
        core_v2.store.record_positive(id_v2[c], r_v2[r], id_v2[p])
    for c, r, p in s3_neg[: int(0.7 * len(s3_neg))]:
        core_v2.store.record_refutation(id_v2[c], r_v2[r], id_v2[p])
    core_v2.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False)

    for i in range(120):
        g2_v2.observe_transient(2, 300 + i, 700 + i)
    g2_v2.end_session()

    # Evaluate Stage 1 toddler retention AFTER Stage 3 school-age learning (no catastrophic forgetting!)
    s1_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_ho]
    s1_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_neg[int(0.7 * len(s1_neg)):]]
    s1_ret_auroc = PE.compute_auroc(s1_pos_sc, s1_neg_sc)
    s1_ret_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s1_pos_sc]))

    # Evaluate Stage 3 school-age held-out open-world generalization
    s3_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_ho]
    s3_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_neg[int(0.7 * len(s3_neg)):]]
    s3_auroc = PE.compute_auroc(s3_pos_sc, s3_neg_sc)
    s3_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s3_pos_sc]))

    v2_user_ok = sum(1 for r, s, v in user_facts if g2_v2.ledger.query_b4(r, s).accepted_values == (v,))
    core_v2_bytes = core_v2.persistent_bytes_breakdown()["total"]

    return {
        "aoa_stage_means_years": [round(s1_aoa_mean, 3), round(s2_aoa_mean, 3), round(s3_aoa_mean, 3)],
        "stage2_dynamic_entity_drift": round(s2_drift, 8),
        "stage1_toddler_retention_auroc": round(s1_ret_auroc, 6),
        "stage1_toddler_retention_recall": round(s1_ret_recall, 6),
        "stage3_school_age_auroc": round(s3_auroc, 6),
        "stage3_school_age_recall": round(s3_recall, 6),
        "gate2_user_retention_after_v2_and_s3": round(v2_user_ok / len(user_facts), 6),
        "belief_set_diff_lost": int(bdiff.gate2_lost),
        "belief_set_diff_trust_delta": float(bdiff.trust_max_abs_delta),
        "transient_after_flush": len(g2_v2.transient_events),
        "portable_state_bytes": len(raw_pps),
        "core_v2_persistent_bytes": core_v2_bytes,
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    vt_data = PFD.load_virtual_tools_levels()
    cslb_data = PFD.load_cslb_and_mcrae(pz=32)
    aoa_data = PFD.load_kuperman_aoa()
    f6a = run_f6a_real_virtual_tools(vt_data, seed)
    f6b = run_f6b_kuperman_aoa_longitudinal(cslb_data, aoa_data, seed)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F6a": f6a,
        "F6b": f6b,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    a_res = [s["F6a"] for s in per_seed]
    b_res = [s["F6b"] for s in per_seed]

    f6a_pass = (
        all(r["kbranch_mean_iou"] >= 0.65 and r["kbranch_mean_iou"] - r["single_convex_hull_mean_iou"] >= 0.10 and r["kbranch_mean_iou"] - r["grid_occupancy_mean_iou"] >= 0.40 for r in a_res)
        and all(r["n_solvable_virtual_tools_levels"] >= 6 and r["unified_cf_active_solve_rate"] >= 0.80 and r["unified_cf_active_solve_rate"] - r["random_tool_placement_solve_rate"] >= 0.30 and r["unified_cf_active_solve_rate"] - r["single_tool_fixed_habit_solve_rate"] >= 0.25 for r in a_res)
    )
    f6b_pass = all(
        r["aoa_stage_means_years"][0] < r["aoa_stage_means_years"][1] < r["aoa_stage_means_years"][2]
        and r["stage2_dynamic_entity_drift"] <= 1e-6
        and r["stage1_toddler_retention_auroc"] >= 0.94
        and r["stage1_toddler_retention_recall"] >= 0.90
        and r["stage3_school_age_auroc"] >= 0.94
        and r["stage3_school_age_recall"] >= 0.90
        and r["gate2_user_retention_after_v2_and_s3"] == 1.0
        and r["belief_set_diff_lost"] == 0
        and r["belief_set_diff_trust_delta"] == 0.0
        and r["transient_after_flush"] == 0
        and r["portable_state_bytes"] <= 16384
        and r["core_v2_persistent_bytes"] < 5 * 1024 * 1024
        for r in b_res
    )
    return {
        "DET4_bit_exact": bit_exact,
        "F6a_real_virtual_tools": f6a_pass,
        "F6b_kuperman_aoa_longitudinal": f6b_pass,
        "F6a_VERDICT": "CONFIRMED" if (bit_exact and f6a_pass) else "REJECTED",
        "F6b_VERDICT": "CONFIRMED" if (bit_exact and f6b_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[676, 677, 678, 679, 680])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK F.4 (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"F6a": res["F6a"], "F6b": res["F6b"]}, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    vt_meta = PFD.load_virtual_tools_levels()
    aoa_meta = PFD.load_kuperman_aoa()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    bit_exact = PC.canonical_json_bytes({"seed": raw_results[0]["seed"], "F6a": raw_results[0]["F6a"], "F6b": raw_results[0]["F6b"]}) == PC.canonical_json_bytes({"seed": replay0["seed"], "F6a": replay0["F6a"], "F6b": replay0["F6b"]})

    per_seed_sci = [{"seed": r["seed"], "F6a": r["F6a"], "F6b": r["F6b"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f4_confirmation_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {**vt_meta["sha256"], **aoa_meta["sha256"]},
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)
    runtime_payload = {
        "schema_version": "phase_f4_contract_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f4_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f4-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f4_contract.py": PFD.file_sha256(Path("experiments/phase_f4_contract.py")),
        },
        "scientific_report": str(SCIENTIFIC_REPORT),
        "scientific_report_sha256": sci_sha256,
        "bit_exact": bit_exact,
        "wall_seconds_total": wall_total,
        "aggregate_worker_cpu_seconds": agg_cpu,
        "det_replay_wall_seconds": det_wall_s,
        "max_worker_peak_rss_mib": max_rss,
    }
    RUNTIME_REPORT.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"PHASE F.4 COMPLETE | F6a={verdicts['F6a_VERDICT']} | F6b={verdicts['F6b_VERDICT']} | DET4={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
