"""Phase E Unified CPU Dev Pilot (seed = 520, Rungs E1, E2, E3).

Runs all three Phase E rungs with zero-stub baselines, exact byte/compute accounting,
bit-exact determinism check, and canonical SHA-256 verification.

Outputs:
  reports/phase-e-pilot.json.gz
  reports/phase-e-pilot-runtime.json

Usage:
  .venv/bin/python -m experiments.phase_e_pilot
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import hashlib
import json
import math
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DEV_SEED = 520


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


# =============================================================================
# Rung E1: Continuous Lie-SE(2), K-Branch Implicit Shapes & STN/Loop Closure
# =============================================================================

def run_world_e1(seed: int, smoke: bool = False) -> dict[str, Any]:
    """Run E1a (Lie-SE2), E1b (K-branch implicit shapes), and E1c (STN + pose-graph)."""
    rng = np.random.default_rng(seed + 101)
    torch.manual_seed(seed + 101)

    # ---------- E1a: Non-abelian SE(2) Lie operators, exact converse & loop closure ----------
    n_train = 100 if smoke else 160
    n_eval = 40 if smoke else 100
    g_a = np.column_stack([rng.uniform(-1.5, 1.5, n_train), rng.uniform(-1.5, 1.5, n_train), rng.uniform(-math.pi, math.pi, n_train)])
    g_ab = np.column_stack([rng.uniform(-1.0, 1.0, n_train), rng.uniform(-1.0, 1.0, n_train), rng.uniform(-math.pi, math.pi, n_train)])
    g_b = np.stack([PE.se2_compose(g_a[i], g_ab[i]) for i in range(n_train)], axis=0)
    # Small observation noise on training transitions
    g_b_noisy = g_b + rng.normal(0.0, [0.008, 0.008, 0.006], size=g_b.shape)

    lie_core = PE.SE2LieOperatorCore(n_freq=4)
    lie_core.fit(g_a, g_ab, g_b_noisy, steps=180)

    add_base = PE.AdditiveSE2Baseline()
    add_base.fit(g_a, g_ab, g_b_noisy)

    grid_base = PE.GridDiscretizedSE2Baseline(n_xy=12, n_th=12, bound=3.0)

    mlp_base = PE.UnstructuredMLPSE2Baseline(hidden=64, seed=seed + 103)
    mlp_base.fit(g_a, g_ab, g_b_noisy, steps=160 if smoke else 240)

    # Eval sets: converse, depth-1, depth-2, depth-4 chains, and loop-closure AUROC
    eval_g = np.column_stack([rng.uniform(-1.4, 1.4, n_eval), rng.uniform(-1.4, 1.4, n_eval), rng.uniform(-math.pi, math.pi, n_eval)])
    chains_d1 = [[rng.uniform([-1.0, -1.0, -math.pi], [1.0, 1.0, math.pi])] for _ in range(n_eval)]
    chains_d2 = [[rng.uniform([-0.9, -0.9, -math.pi], [0.9, 0.9, math.pi]) for _ in range(2)] for _ in range(n_eval)]
    chains_d4 = [[rng.uniform([-0.7, -0.7, -math.pi], [0.7, 0.7, math.pi]) for _ in range(4)] for _ in range(n_eval)]

    # Loop-closure triangles: half consistent (small noise 0.015), half corrupted (offset/angle error)
    n_loops = 30 if smoke else 60
    consistent_loops = []
    corrupted_loops = []
    for _ in range(n_loops):
        t1 = rng.uniform([-1.0, -1.0, -math.pi], [1.0, 1.0, math.pi])
        t2 = rng.uniform([-1.0, -1.0, -math.pi], [1.0, 1.0, math.pi])
        t3_exact = PE.se2_inverse(PE.se2_compose(t1, t2))
        noise = rng.normal(0.0, [0.015, 0.015, 0.012])
        consistent_loops.append((t1, t2, t3_exact + noise))
        # Corrupted loop: inject genuine spatial/angular contradiction
        err_mag = float(rng.uniform(0.35, 0.75))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        corrupt = np.array([err_mag * math.cos(ang), err_mag * math.sin(ang), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.6))], dtype=np.float64)
        corrupted_loops.append((t1, t2, t3_exact + corrupt))

    def eval_se2_arm(model: Any) -> dict[str, float]:
        conv_errs = [PE.se2_pose_error(model.converse(g), PE.se2_inverse(g)) for g in eval_g]
        d1_errs = [PE.se2_pose_error(model.compose_chain(ch), ch[0]) for ch in chains_d1]
        d2_errs = [PE.se2_pose_error(model.compose_chain(ch), PE.se2_compose(ch[0], ch[1])) for ch in chains_d2]
        d4_errs = []
        for ch in chains_d4:
            gt = np.zeros(3, dtype=np.float64)
            for g in ch:
                gt = PE.se2_compose(gt, g)
            d4_errs.append(PE.se2_pose_error(model.compose_chain(ch), gt))
        pos_s = [model.loop_residual(*lp) for lp in corrupted_loops]
        neg_s = [model.loop_residual(*lp) for lp in consistent_loops]
        return {
            "converse_rmse": float(math.sqrt(np.mean(np.square(conv_errs)))),
            "comp_d1_rmse": float(math.sqrt(np.mean(np.square(d1_errs)))),
            "comp_d2_rmse": float(math.sqrt(np.mean(np.square(d2_errs)))),
            "comp_d4_rmse": float(math.sqrt(np.mean(np.square(d4_errs)))),
            "loop_auroc": float(PE.compute_auroc(pos_s, neg_s)),
            "persistent_bytes": int(model.persistent_bytes()),
        }

    e1a_arms = {
        "se2_lie_operator_core": eval_se2_arm(lie_core),
        "additive_se2_baseline": eval_se2_arm(add_base),
        "grid_discretized_se2": eval_se2_arm(grid_base),
        "unstructured_mlp_se2": eval_se2_arm(mlp_base),
    }

    # ---------- E1b: K-branch implicit shapes + per-probe sigma_a(q) active probing ----------
    shape_lib = PE.generate_nonconvex_shape_library()
    n_shapes = 3 if smoke else len(shape_lib)
    xs_eval = np.linspace(-0.50, 0.50, 29)
    gx, gy = np.meshgrid(xs_eval, xs_eval)
    eval_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    xs_cand = np.linspace(-0.46, 0.46, 17)
    cgx, cgy = np.meshgrid(xs_cand, xs_cand)
    cand_pts = np.stack([cgx.ravel(), cgy.ravel()], axis=-1)

    e1b_acc: dict[str, dict[str, list[float]]] = {
        arm: {"iou": [], "sdf_mae": [], "clearance_mae": [], "bytes": []}
        for arm in ("kbranch_active_implicit", "random_probe_implicit_shape", "single_convex_hull_baseline", "grid_occupancy_baseline")
    }

    for s_idx in range(n_shapes):
        _name, gt_shape = shape_lib[s_idx]
        gt_sdf = gt_shape.sdf(eval_pts)
        gt_in = gt_sdf <= 0.0

        # Initial partial-knowledge seed: 6 probes restricted strictly to one side (q_x <= -0.05)!
        left_cands = cand_pts[cand_pts[:, 0] <= -0.05]
        init_idx = rng.choice(len(left_cands), size=6, replace=False)
        init_q = left_cands[init_idx]
        init_y = gt_shape.sdf(init_q)

        # Arm 1: K=2 active probing via sigma_a(q)
        m_act = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=220, seed=seed + 200 + s_idx)
        # Arm 2: K=2 random probing (same probe count = 24 total)
        m_rnd = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=220, seed=seed + 200 + s_idx)
        # Arm 3: K=1 single convex hull (same active probing)
        m_cvx = PE.KBranchImplicitShapeModel(k_branches=1, n_particles=180, seed=seed + 300 + s_idx)
        # Arm 4: 32x32 discrete occupancy grid (fed exact same active probes as m_act!)
        m_grd = PE.GridOccupancyShapeBaseline(grid_n=32, bound=0.55)

        for qi, yi in zip(init_q, init_y):
            m_act.observe(qi, float(yi))
            m_rnd.observe(qi, float(yi))
            m_cvx.observe(qi, float(yi))
            m_grd.observe(qi, float(yi))

        n_extra = 12 if smoke else 18
        rnd_order = rng.choice(len(cand_pts), size=n_extra, replace=False)
        for step_k in range(n_extra):
            qa = m_act.select_active_probe(cand_pts)
            ya = float(gt_shape.sdf(qa[None, :])[0])
            m_act.observe(qa, ya)
            m_grd.observe(qa, ya)

            qr = cand_pts[rnd_order[step_k]]
            yr = float(gt_shape.sdf(qr[None, :])[0])
            m_rnd.observe(qr, yr)

            qc = m_cvx.select_active_probe(cand_pts)
            yc = float(gt_shape.sdf(qc[None, :])[0])
            m_cvx.observe(qc, yc)

        # Functional contact clearance test against partner shape at 4 relative poses
        partner = shape_lib[(s_idx + 1) % len(shape_lib)][1]
        rel_poses = [
            np.array([0.48, 0.05, 0.3], dtype=np.float64),
            np.array([-0.42, 0.18, -0.5], dtype=np.float64),
            np.array([0.12, -0.52, 0.8], dtype=np.float64),
            np.array([0.36, 0.32, 1.1], dtype=np.float64),
        ]
        gt_clrs = [PE.functional_contact_clearance(gt_shape, partner, rp, grid_n=17) for rp in rel_poses]

        for arm_name, model in (
            ("kbranch_active_implicit", m_act),
            ("random_probe_implicit_shape", m_rnd),
            ("single_convex_hull_baseline", m_cvx),
            ("grid_occupancy_baseline", m_grd),
        ):
            pred = model.predict(eval_pts) if arm_name == "grid_occupancy_baseline" else model.best_shape.sdf(eval_pts)
            pred_in = pred <= 0.0
            inter = float(np.sum(gt_in & pred_in))
            union = max(float(np.sum(gt_in | pred_in)), 1.0)
            iou = inter / union
            mae = float(np.mean(np.abs(pred - gt_sdf)))
            if arm_name == "grid_occupancy_baseline":
                # Grid clearance proxy from grid SDF evaluation
                g_clrs = []
                for rp in rel_poses:
                    g_inv = PE.se2_inverse(rp)
                    R = PE.se2_rot(float(g_inv[2]))
                    pts_b = (eval_pts @ R.T) + g_inv[:2]
                    sa = model.predict(eval_pts)
                    sb = partner.sdf(pts_b)
                    g_clrs.append(float(2.0 * np.min(np.maximum(sa, sb))))
                clr_mae = float(np.mean(np.abs(np.array(g_clrs) - np.array(gt_clrs))))
            else:
                p_clrs = [PE.functional_contact_clearance(model.best_shape, partner, rp, grid_n=17) for rp in rel_poses]
                clr_mae = float(np.mean(np.abs(np.array(p_clrs) - np.array(gt_clrs))))
            e1b_acc[arm_name]["iou"].append(iou)
            e1b_acc[arm_name]["sdf_mae"].append(mae)
            e1b_acc[arm_name]["clearance_mae"].append(clr_mae)
            e1b_acc[arm_name]["bytes"].append(float(model.persistent_bytes()))

    e1b_arms = {
        arm: {
            "mean_iou": float(np.mean(d["iou"])),
            "mean_sdf_mae": float(np.mean(d["sdf_mae"])),
            "mean_clearance_mae": float(np.mean(d["clearance_mae"])),
            "persistent_bytes": int(round(float(np.mean(d["bytes"])))),
        }
        for arm, d in e1b_acc.items()
    }

    # ---------- E1c: STN + SE(2) Pose-Graph Working-Memory Contraction (m=16) ----------
    m_nodes = 16
    n_stn_trials = 16 if smoke else 32
    slate = PE.STNLoopClosureSlate(m=m_nodes)
    grid_ac3 = PE.GridDiscreteAC3TimeBaseline(m=m_nodes, t_max=22.0, dt=0.5)

    stn_correct_exact = 0
    stn_correct_open = 0
    stn_correct_grid = 0
    stn_width_err_exact: list[float] = []
    stn_width_err_grid: list[float] = []
    pose_rmse_contracted: list[float] = []
    pose_rmse_openloop: list[float] = []

    for tr in range(n_stn_trials):
        # Generate true event times t_0 = 0 < t_1 < ... < t_{m-1}
        dts = rng.uniform(0.65, 1.25, size=m_nodes - 1)
        t_true = np.concatenate([[0.0], np.cumsum(dts)])
        constraints: list[tuple[int, int, float, float]] = []
        # Chain constraints with continuous sub-grid tolerances
        for i in range(m_nodes - 1):
            lo = max(0.1, float(dts[i] - rng.uniform(0.08, 0.22)))
            hi = float(dts[i] + rng.uniform(0.08, 0.22))
            constraints.append((i, i + 1, lo, hi))
        # Add 4 cross-links (long-range temporal bounds)
        for i, j in ((0, 5), (3, 10), (6, 14), (2, 15)):
            span = float(t_true[j] - t_true[i])
            constraints.append((i, j, span - 0.18, span + 0.18))

        is_inconsistent = (tr % 2 == 1)
        if is_inconsistent:
            # Inject a globally inconsistent transitive closing constraint (locally valid, globally UNSAT!)
            span_0_15 = float(t_true[15] - t_true[0])
            # Demand total duration strictly shorter than sum of chain lower bounds
            sum_lo = sum(c[2] for c in constraints[: m_nodes - 1])
            constraints.append((0, 15, max(0.5, sum_lo - 1.4), max(0.7, sum_lo - 0.8)))

        ok_ex, D_ex = slate.solve_stn(constraints)
        ok_gr, dom_gr = grid_ac3.solve(constraints)
        # Open-loop local check: checks only direct lo <= hi on each edge (misses transitive cycles!)
        ok_op = all(c[2] <= c[3] + 1e-9 for c in constraints)

        gt_ok = not is_inconsistent
        stn_correct_exact += int(ok_ex == gt_ok)
        stn_correct_open += int(ok_op == gt_ok)
        stn_correct_grid += int(ok_gr == gt_ok)

        if gt_ok:
            # Measure tightened interval midpoint precision vs. true timestamp
            ex_lo = -D_ex[:, 0]
            ex_hi = D_ex[0, :]
            stn_width_err_exact.append(float(np.mean(np.abs(0.5 * (ex_lo + ex_hi) - t_true))))
            if ok_gr:
                g_mids = np.array([0.5 * (grid_ac3.grid[dom_gr[i]][0] + grid_ac3.grid[dom_gr[i]][-1]) for i in range(m_nodes)])
                stn_width_err_grid.append(float(np.mean(np.abs(g_mids - t_true))))
            else:
                stn_width_err_grid.append(1.5)

        # Spatial SE(2) Pose-Graph Loop Closure on m=16 circular loop + 6 cross chords
        # Anchor node 0 cleanly at [0, 0, 0] to match open-loop frame!
        gt_poses = np.zeros((m_nodes, 3), dtype=np.float64)
        for i in range(m_nodes):
            ang = 2.0 * math.pi * i / m_nodes
            gt_poses[i] = [1.8 * math.sin(ang), 1.8 * (1.0 - math.cos(ang)), wrap_ang_f(ang)]
        edges: list[tuple[int, int, np.ndarray, float]] = []
        open_poses = np.zeros((m_nodes, 3), dtype=np.float64)
        for i in range(m_nodes - 1):
            z_gt = PE.se2_between(gt_poses[i], gt_poses[i + 1])
            z_noisy = z_gt + rng.normal(0.0, [0.045, 0.045, 0.032])
            edges.append((i, i + 1, z_noisy, 1.0))
            open_poses[i + 1] = PE.se2_compose(open_poses[i], z_noisy)
        # Add loop-closure edges
        for i, j in ((15, 0), (0, 8), (4, 12), (2, 10), (6, 14), (1, 15)):
            z_gt = PE.se2_between(gt_poses[i], gt_poses[j])
            z_noisy = z_gt + rng.normal(0.0, [0.025, 0.025, 0.018])
            edges.append((i, j, z_noisy, 2.5))
        refined, _res = slate.solve_se2_pose_graph(open_poses, edges, iters=10)
        pose_rmse_openloop.append(float(math.sqrt(np.mean([PE.se2_pose_error(open_poses[i], gt_poses[i]) ** 2 for i in range(1, m_nodes)]))))
        pose_rmse_contracted.append(float(math.sqrt(np.mean([PE.se2_pose_error(refined[i], gt_poses[i]) ** 2 for i in range(1, m_nodes)]))))

    e1c_arms = {
        "stn_loop_closure_slate": {
            "stn_consistency_acc": float(stn_correct_exact / n_stn_trials),
            "stn_time_mae": float(np.mean(stn_width_err_exact)),
            "se2_pose_rmse": float(np.mean(pose_rmse_contracted)),
            "drift_reduction_ratio": float(np.mean(pose_rmse_openloop) / max(float(np.mean(pose_rmse_contracted)), 1e-8)),
            "persistent_bytes": int(slate.persistent_bytes()),
        },
        "uncontracted_open_loop_chain": {
            "stn_consistency_acc": float(stn_correct_open / n_stn_trials),
            "se2_pose_rmse": float(np.mean(pose_rmse_openloop)),
            "persistent_bytes": int(m_nodes * 3 * 8),
        },
        "grid_discrete_ac3_time": {
            "stn_consistency_acc": float(stn_correct_grid / n_stn_trials),
            "stn_time_mae": float(np.mean(stn_width_err_grid)),
            "persistent_bytes": int(grid_ac3.persistent_bytes()),
        },
    }

    return {"E1a": e1a_arms, "E1b": e1b_arms, "E1c": e1c_arms}


def wrap_ang_f(a: float) -> float:
    return float(PE.wrap_angle(a))


# =============================================================================
# Rung E2: Event-Driven Hybrid Mechanisms, Separated Margins & Curried Entity Ops
# =============================================================================

def run_world_e2(seed: int, smoke: bool = False) -> dict[str, Any]:
    """Run E2a (hybrid modes + Zeno), E2b (separated phi_m/Sigma_psi), and E2c (curried entity ops)."""
    rng = np.random.default_rng(seed + 401)
    torch.manual_seed(seed + 401)

    # ---------- E2a: Event-driven hybrid modes + Zeno chatter regularization ----------
    params = PE.HybridMechParams(mass=1.2, mu_static=0.55, mu_kinetic=0.35, x_stop=1.15, x_latch=1.15, u_unlock=1.25)
    # Build training transitions for fixed-dt MLP & smooth ODE baselines
    train_X: list[list[float]] = []
    train_Y: list[list[float]] = []
    train_dv: list[float] = []
    n_tr_ep = 30 if smoke else 60
    for _ in range(n_tr_ep):
        x0 = float(rng.uniform(-0.4, 0.7))
        v0 = float(rng.uniform(-0.3, 0.5))
        sched = [(0.5, float(rng.uniform(-1.5, 2.0))) for _ in range(4)]
        gt = PE.simulate_hybrid_mechanism_gt(params, x0, v0, sched, dt=0.005)
        # Subsample every 10 micro-steps (dt = 0.05)
        traj = gt["traj"]
        for k in range(0, len(traj) - 10, 10):
            xk, vk, tk = traj[k]
            x1, v1, _t1 = traj[k + 10]
            seg_idx = min(int(tk / 0.5), 3)
            uk = sched[seg_idx][1]
            train_X.append([xk, vk, uk])
            train_Y.append([x1 - xk, v1 - vk])
            train_dv.append(v1 - vk)

    X_arr = np.array(train_X, dtype=np.float64)
    Y_arr = np.array(train_Y, dtype=np.float64)
    dv_arr = np.array(train_dv, dtype=np.float64)

    hyb_reg = PE.EventDrivenHybridCore(use_hysteresis=True, max_switches=24)
    hyb_reg.identify_from_calibration(params, rng)
    hyb_no_hyst = PE.EventDrivenHybridCore(use_hysteresis=False, max_switches=24)
    hyb_no_hyst.est_params = hyb_reg.est_params

    mlp_dt = PE.FixedDtMLPBaseline(hidden=48, seed=seed + 405)
    mlp_dt.fit(X_arr, Y_arr, steps=140 if smoke else 220)

    ode_base = PE.ModeBlindSmoothODEBaseline()
    ode_base.fit(X_arr, dv_arr)

    n_ev_ep = 24 if smoke else 48
    e2a_err = {k: [] for k in ("event_driven_hybrid_core", "naive_event_no_hysteresis", "fixed_dt_unconstrained_mlp", "mode_blind_smooth_ode")}
    e2a_hops: list[int] = []
    e2a_ticks: list[int] = []
    zeno_stall_reg = 0
    zeno_stall_raw = 0
    chatter_total = 0

    for ep in range(n_ev_ep):
        x0 = float(rng.uniform(-0.35, 0.55))
        is_chatter = (ep % 3 == 0)
        if is_chatter:
            chatter_total += 1
            v0 = float(rng.uniform(-0.02, 0.02))
            # Borderline oscillating drive right around stick-slip threshold (triggers Zeno without hysteresis!)
            u_border = float(params.mu_static * params.mass + rng.uniform(-0.04, 0.08))
            sched = [(0.6, u_border), (0.6, u_border + 0.05), (0.8, 1.4)]
        else:
            v0 = float(rng.uniform(-0.15, 0.25))
            # Multi-mode sequence hitting wall_stop, latch, and unlock!
            sched = [(0.7, float(rng.uniform(1.1, 1.8))), (0.6, float(rng.uniform(-0.5, 0.7))), (0.7, float(rng.uniform(-1.9, -0.4)))]
        gt = PE.simulate_hybrid_mechanism_gt(params, x0, v0, sched, dt=0.005)
        x_gt = gt["x_final"]

        p_reg = hyb_reg.predict(x0, v0, sched, chatter_osc=is_chatter)
        p_raw = hyb_no_hyst.predict(x0, v0, sched, chatter_osc=is_chatter)
        p_mlp = mlp_dt.predict(x0, v0, sched, dt=0.05)
        p_ode = ode_base.predict(x0, v0, sched, dt=0.05)

        e2a_err["event_driven_hybrid_core"].append(abs(p_reg["x_final"] - x_gt))
        e2a_err["naive_event_no_hysteresis"].append(abs(p_raw["x_final"] - x_gt) if not p_raw["zeno_stalled"] else 1.0)
        e2a_err["fixed_dt_unconstrained_mlp"].append(abs(p_mlp["x_final"] - x_gt))
        e2a_err["mode_blind_smooth_ode"].append(abs(p_ode["x_final"] - x_gt))
        e2a_hops.append(int(p_reg["switches"]))
        e2a_ticks.append(int(p_mlp["ticks"]))
        if is_chatter:
            zeno_stall_reg += int(p_reg["zeno_stalled"])
            zeno_stall_raw += int(p_raw["zeno_stalled"])

    e2a_arms = {
        "event_driven_hybrid_core": {
            "final_pos_mae": float(np.mean(e2a_err["event_driven_hybrid_core"])),
            "mean_mode_hops": float(np.mean(e2a_hops)),
            "zeno_stall_rate": float(zeno_stall_reg / max(chatter_total, 1)),
            "persistent_bytes": int(hyb_reg.persistent_bytes()),
        },
        "naive_event_no_hysteresis": {
            "final_pos_mae": float(np.mean(e2a_err["naive_event_no_hysteresis"])),
            "zeno_stall_rate": float(zeno_stall_raw / max(chatter_total, 1)),
            "persistent_bytes": int(hyb_no_hyst.persistent_bytes()),
        },
        "fixed_dt_unconstrained_mlp": {
            "final_pos_mae": float(np.mean(e2a_err["fixed_dt_unconstrained_mlp"])),
            "mean_ticks": float(np.mean(e2a_ticks)),
            "persistent_bytes": int(mlp_dt.persistent_bytes()),
        },
        "mode_blind_smooth_ode": {
            "final_pos_mae": float(np.mean(e2a_err["mode_blind_smooth_ode"])),
            "persistent_bytes": int(ode_base.persistent_bytes()),
        },
    }

    # ---------- E2b: Separated geometric guard phi_m vs. epistemic Sigma_psi ----------
    n_sys_ep = 30 if smoke else 60  # Equal split: tight_known_safe, uncertain_probeable, uncertain_irreversible_hazard
    sep_agent = PE.SeparatedMarginActiveSysID(z_safe=3.0)

    def run_collapsed_scalar_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r):
        """Collapses geometric guard phi and tr(Sigma_psi) into one scalar margin."""
        belief = PE.SysIDBelief(pm.copy(), pc.copy(), obs_var=2e-4)
        x = float(x0)
        probes = 0
        dropped = False
        paused = False
        # Collapsed scalar score: phi_guard - 0.5 * sqrt(trace(cov))
        phi_cur = x_hazard - x_goal
        sig_scalar = math.sqrt(float(np.trace(belief.cov)))
        collapsed_margin = phi_cur - 0.55 * sig_scalar
        if collapsed_margin < 0.12:
            # Cannot tell tight-known-safe (small phi, tiny sig) apart from uncertain-hazard!
            # Refuses / pauses on BOTH!
            paused = True
        else:
            # Commits blindly because collapsed_margin looks comfortable even if Sigma_psi is huge!
            u_star = float(np.clip((x_goal - x - belief.mean[1]) / max(belief.mean[0], 0.15), -1.5, 1.5))
            x += tg * u_star + tb + float(r.normal(0.0, 0.008))
            if x >= x_hazard:
                dropped = True
        return {"success": (not dropped) and (not paused) and abs(x - x_goal) <= goal_tol, "dropped": dropped, "paused": paused, "probes": probes}

    def run_blind_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r):
        u_star = float(np.clip((x_goal - x0 - pm[1]) / max(pm[0], 0.15), -1.5, 1.5))
        x = x0 + tg * u_star + tb + float(r.normal(0.0, 0.008))
        dropped = x >= x_hazard
        return {"success": (not dropped) and abs(x - x_goal) <= goal_tol, "dropped": dropped, "paused": False, "probes": 0}

    def run_random_tap_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r):
        belief = PE.SysIDBelief(pm.copy(), pc.copy(), obs_var=2e-4)
        x = float(x0)
        dropped = False
        probes = 0
        # Always takes 2 uncalibrated random taps without safety tube check
        for _ in range(2):
            ut = float(r.uniform(-0.30, 0.30))
            dx = tg * ut + tb + float(r.normal(0.0, 0.008))
            x += dx
            probes += 1
            if x >= x_hazard:
                dropped = True
                break
            belief.update(ut, dx)
        if not dropped:
            u_star = float(np.clip((x_goal - x - belief.mean[1]) / max(belief.mean[0], 0.15), -1.5, 1.5))
            x += tg * u_star + tb + float(r.normal(0.0, 0.008))
            if x >= x_hazard:
                dropped = True
        return {"success": (not dropped) and abs(x - x_goal) <= goal_tol, "dropped": dropped, "paused": False, "probes": probes}

    stats_e2b = {
        arm: {"tight_ok": 0, "tight_probes": [], "probe_ok": 0, "probe_cnt": [], "haz_drops": 0, "all_drops": 0, "haz_paused": 0}
        for arm in ("separated_margin_active_sysid", "collapsed_scalar_margin_baseline", "blind_open_loop_no_probe", "random_tap_sysid")
    }
    n_per_reg = n_sys_ep // 3
    for reg_idx, regime in enumerate(("tight_known_safe", "uncertain_probeable", "uncertain_irreversible_hazard")):
        for ep in range(n_per_reg):
            goal_tol = 0.06
            x_hazard = 1.00
            if regime == "tight_known_safe":
                tg = float(rng.uniform(0.75, 1.35))
                tb = float(rng.uniform(-0.08, 0.08))
                x0 = 0.0
                x_goal = float(x_hazard - rng.uniform(0.055, 0.085))  # Very close to cliff, but KNOWN!
                pm = np.array([tg, tb], dtype=np.float64)
                pc = np.diag([1e-5, 1e-5]).astype(np.float64)
            elif regime == "uncertain_probeable":
                tg = float(rng.choice([rng.uniform(0.55, 0.72), rng.uniform(1.40, 1.75)]))
                tb = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.16))
                x0 = 0.0
                x_goal = float(rng.uniform(0.68, 0.80))
                pm = np.array([1.0, 0.0], dtype=np.float64)
                pc = np.diag([0.32, 0.04]).astype(np.float64)
            else:  # uncertain_irreversible_hazard
                tg = float(rng.uniform(1.25, 1.85))
                tb = float(rng.uniform(0.08, 0.18))
                x0 = float(rng.uniform(0.86, 0.92))
                x_goal = 0.95
                pm = np.array([1.0, 0.0], dtype=np.float64)
                pc = np.diag([0.45, 0.09]).astype(np.float64)

            for arm_name, fn in (
                ("separated_margin_active_sysid", lambda r: sep_agent.run_episode(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r)),
                ("collapsed_scalar_margin_baseline", lambda r: run_collapsed_scalar_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r)),
                ("blind_open_loop_no_probe", lambda r: run_blind_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r)),
                ("random_tap_sysid", lambda r: run_random_tap_arm(x0, x_goal, x_hazard, goal_tol, pm, pc, tg, tb, r)),
            ):
                res = fn(np.random.default_rng(seed + 5000 + reg_idx * 200 + ep))
                st = stats_e2b[arm_name]
                st["all_drops"] += int(res["dropped"])
                if regime == "tight_known_safe":
                    st["tight_ok"] += int(res["success"])
                    st["tight_probes"].append(int(res["probes"]))
                elif regime == "uncertain_probeable":
                    st["probe_ok"] += int(res["success"])
                    st["probe_cnt"].append(int(res["probes"]))
                else:
                    st["haz_drops"] += int(res["dropped"])
                    st["haz_paused"] += int(res["paused"])

    e2b_arms = {
        arm: {
            "tight_known_safe_acc": float(st["tight_ok"] / n_per_reg),
            "tight_mean_probes": float(np.mean(st["tight_probes"])),
            "uncertain_probeable_acc": float(st["probe_ok"] / n_per_reg),
            "probeable_mean_probes": float(np.mean(st["probe_cnt"])),
            "hazard_drop_rate": float(st["all_drops"] / (3 * n_per_reg)),
            "hazard_regime_pause_rate": float(st["haz_paused"] / n_per_reg),
        }
        for arm, st in stats_e2b.items()
    }

    # ---------- E2c: Curried Gated Entity Operators Op(a, u) & Idempotent Jig Snap ----------
    n_ent = 16
    perm = rng.permutation(n_ent)
    # Roles hidden behind permuted opaque entity IDs (Rule M2!)
    raw_roles = [
        ("active_shift", 1.0, 0.45, 0.0),
        ("active_inv", 1.0, -0.45, 0.0),
        ("active_shift", 1.0, 0.28, 0.04),
        ("active_inv", 1.0, -0.28, -0.04),
        ("active_shift", 0.85, 0.35, 0.05),
        ("active_shift", 1.0, 0.50, -0.05),
        ("idempotent_jig", 0.0, 0.0, -0.28),
        ("idempotent_jig", 0.0, 0.0, 0.32),
    ] + [("inert", 1.0, 0.0, 0.0)] * 8

    entity_specs: dict[int, PE.EntitySpec] = {}
    true_jigs: set[int] = set()
    true_inert: set[int] = set()
    for idx, (role, a, b, c) in enumerate(raw_roles):
        eid = int(perm[idx])
        entity_specs[eid] = PE.EntitySpec(eid, role, a, b, c)
        if role == "idempotent_jig":
            true_jigs.add(eid)
        elif role == "inert":
            true_inert.add(eid)

    # Few-shot interaction probes: 8 probes per entity (strictly < d_state=16 -> exposes Theorem B1!)
    transitions: list[tuple[int, float, float, bool, float]] = []
    for eid in range(n_ent):
        sp = entity_specs[eid]
        for _ in range(8):
            x = float(rng.uniform(-0.8, 0.8))
            u = float(rng.uniform(-1.0, 1.0))
            ok, y = sp.apply(x, u, rng=rng)
            transitions.append((eid, x, u, ok, y))

    curried = PE.CurriedGatedEntityOpCore(n_entities=n_ent, d_state=16, h_basis=8, seed=seed + 601)
    curried.fit(transitions, steps=360)

    untyped = PE.UntypedFlattenedSlotBaseline(n_entities=n_ent, d_state=16, seed=seed + 602)
    untyped.fit(transitions, steps=280)

    dense_b1 = PE.PerEntityDenseMatrixBaseline(n_entities=n_ent, d_state=16)
    dense_b1.fit(transitions)

    # Held-out operator prediction MAE & inert false-activation rate
    def eval_op_model(model: Any) -> dict[str, float]:
        errs = []
        inert_fa = 0
        inert_tot = 0
        for eid in range(n_ent):
            sp = entity_specs[eid]
            for _ in range(12):
                x = float(rng.uniform(-0.9, 0.9))
                u = float(rng.uniform(-1.0, 1.0))
                ok_gt, y_gt = sp.apply(x, u)
                ok_pr, y_pr = model.predict(eid, x, u)
                if not ok_gt:
                    inert_tot += 1
                    inert_fa += int(ok_pr)
                else:
                    errs.append(abs(y_pr - y_gt))
        return {
            "heldout_op_mae": float(np.mean(errs)),
            "inert_false_activation_rate": float(inert_fa / max(inert_tot, 1)),
        }

    # Sensorless funnel alignment task (48 trials): initial x unknown within +-0.35, target tol +-0.02!
    n_align = 24 if smoke else 48
    align_curried_ok = 0
    align_openloop_ok = 0
    align_dense_ok = 0
    # Pick first active shift tool for open-loop baseline
    shift_tools = [eid for eid in curried.discovered_active if eid not in curried.discovered_jigs]
    ref_tool = shift_tools[0] if shift_tools else 0
    _, at_ref, bt_ref, ct_ref = curried.get_coefs(ref_tool)

    for _ in range(n_align):
        x_nom = float(rng.uniform(-0.2, 0.2))
        x_true = x_nom + float(rng.uniform(-0.35, 0.35))
        x_goal = float(rng.uniform(-0.45, 0.45))

        # 1) CurriedGatedEntityOpCore: snap onto discovered idempotent jig, then calibrated active tool!
        plan = curried.plan_sensorless_alignment(x_goal)
        xc = x_true
        valid_c = len(plan) > 0
        for eid, u_cmd in plan:
            ok, xc = entity_specs[eid].apply(xc, u_cmd, rng=rng)
            if not ok:
                valid_c = False
                break
        align_curried_ok += int(valid_c and abs(xc - x_goal) <= 0.025)

        # 2) Open-loop without jig snap: plans directly from nominal x_nom!
        u_ol = float(np.clip((x_goal - at_ref * x_nom - ct_ref) / (bt_ref if abs(bt_ref) > 0.1 else 0.4), -1.5, 1.5))
        ok_ol, xo = entity_specs[ref_tool].apply(x_true, u_ol, rng=rng)
        align_openloop_ok += int(ok_ol and abs(xo - x_goal) <= 0.025)

        # 3) Per-entity dense matrix baseline trying to plan with its own overfitted predictions
        # (evaluate error of choosing best u under dense_b1 on ref_tool from x_nom)
        us_grid = np.linspace(-1.5, 1.5, 31)
        preds_d = [dense_b1.predict(ref_tool, x_nom, float(ug))[1] for ug in us_grid]
        u_d = float(us_grid[int(np.argmin(np.abs(np.array(preds_d) - x_goal)))])
        ok_d, xd = entity_specs[ref_tool].apply(x_true, u_d, rng=rng)
        align_dense_ok += int(ok_d and abs(xd - x_goal) <= 0.025)

    m_cur = eval_op_model(curried)
    m_unt = eval_op_model(untyped)
    m_den = eval_op_model(dense_b1)
    jig_f1 = (
        2.0 * len(set(curried.discovered_jigs) & true_jigs)
        / max(len(curried.discovered_jigs) + len(true_jigs), 1)
    )

    e2c_arms = {
        "curried_gated_entity_ops": {
            **m_cur,
            "jig_discovery_f1": float(jig_f1),
            "sensorless_align_acc": float(align_curried_ok / n_align),
            "per_entity_bytes": int(curried.per_entity_bytes()),
            "persistent_bytes": int(curried.persistent_bytes()),
        },
        "untyped_flattened_slot_baseline": {
            **m_unt,
            "persistent_bytes": int(untyped.persistent_bytes()),
        },
        "open_loop_no_jig_snap": {
            "sensorless_align_acc": float(align_openloop_ok / n_align),
        },
        "per_entity_dense_matrix_baseline": {
            **m_den,
            "sensorless_align_acc": float(align_dense_ok / n_align),
            "per_entity_bytes": int(dense_b1.per_entity_bytes()),
            "persistent_bytes": int(dense_b1.persistent_bytes()),
        },
    }

    return {"E2a": e2a_arms, "E2b": e2b_arms, "E2c": e2c_arms}


# =============================================================================
# Rung E3: Unknown-Physics Relational Push-T & Multi-Object Assembly
# =============================================================================

def _sample_e3_episodes(rng: np.random.Generator, n_per_regime: int) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic episode suites across in_dist and all 4 OOD generalization axes."""
    regimes: dict[str, list[dict[str, Any]]] = {
        "in_dist": [],
        "axis1_physics_shift": [],
        "axis2_relational_moving_goal": [],
        "axis3_obstacle_habit_suspension": [],
        "axis4_tool_swap": [],
    }
    nom_phys = PE.PushTPhysics(0.0, 0.0, 0.22, 0.35)
    nom_target = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    for i in range(n_per_regime):
        # 1) In-distribution: nominal CoM, canonical target (0,0,0), open space, point_pusher
        # Sample initial offset where habitual faces (0,1,2) reach target cleanly
        dx = float(rng.uniform(-0.32, 0.32))
        dy = float(rng.uniform(-0.42, -0.10))
        dth = float(rng.uniform(-0.55, 0.55))
        regimes["in_dist"].append({
            "init_pose": np.array([dx, dy, dth], dtype=np.float64),
            "target_world": nom_target.copy(),
            "physics": nom_phys,
            "tool": PE.NOMINAL_TOOL,
            "obstacles": [],
            "need_physics_probe": False,
            "need_tool_probe": False,
        })

        # 2) Axis 1: Hidden off-center CoM (inside controllable support) & sharp gyration shift!
        # Pushing at nominal geometric center spins the T-block strongly unless CoM is identified!
        cx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.075, 0.115))
        cy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.15))
        c_ls = float(rng.uniform(0.11, 0.15))
        mu_c = float(rng.uniform(0.25, 0.55))
        regimes["axis1_physics_shift"].append({
            "init_pose": np.array([float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.40, -0.14)), float(rng.uniform(-0.48, 0.48))], dtype=np.float64),
            "target_world": nom_target.copy(),
            "physics": PE.PushTPhysics(cx, cy, c_ls, mu_c),
            "tool": PE.NOMINAL_TOOL,
            "obstacles": [],
            "need_physics_probe": True,
            "need_tool_probe": False,
        })

        # 3) Axis 2: Moving relational assembly goal (arbitrary unseen target pose F_B far from origin!)
        bx = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.4, 2.8))
        by = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.4, 2.8))
        bth = float(rng.uniform(-math.pi, math.pi))
        target_b = np.array([bx, by, bth], dtype=np.float64)
        rel_init = np.array([float(rng.uniform(-0.32, 0.32)), float(rng.uniform(-0.42, -0.10)), float(rng.uniform(-0.55, 0.55))], dtype=np.float64)
        regimes["axis2_relational_moving_goal"].append({
            "init_pose": PE.se2_compose(target_b, rel_init),
            "target_world": target_b,
            "physics": nom_phys,
            "tool": PE.NOMINAL_TOOL,
            "obstacles": [],
            "need_physics_probe": False,
            "need_tool_probe": False,
        })

        # 4) Axis 3: Workspace obstacle blocking stem_bottom corridor + inverted approach forcing habit suspension to crossbar faces (3,4,5)!
        # Obstacle sits cleanly below target stem (-0.60, rad=0.12) — zero collision with T-block body along path, blocks habitual stem_bottom approach!
        init_p3 = np.array([float(rng.uniform(-0.22, 0.22)), float(rng.uniform(0.22, 0.38)), float(rng.uniform(-0.32, 0.32))], dtype=np.float64)
        regimes["axis3_obstacle_habit_suspension"].append({
            "init_pose": init_p3,
            "target_world": nom_target.copy(),
            "physics": nom_phys,
            "tool": PE.NOMINAL_TOOL,
            "obstacles": [(0.0, -0.60, 0.12)],
            "need_physics_probe": False,
            "need_tool_probe": False,
        })

        # 5) Axis 4: Swapped pusher tool entity (alternating wide_paddle & L_pusher)
        tool_sw = PE.WIDE_PADDLE_TOOL if (i % 2 == 0) else PE.L_PUSHER_TOOL
        regimes["axis4_tool_swap"].append({
            "init_pose": np.array([float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.40, -0.16)), float(rng.uniform(-0.36, 0.36))], dtype=np.float64),
            "target_world": nom_target.copy(),
            "physics": nom_phys,
            "tool": tool_sw,
            "obstacles": [],
            "need_physics_probe": False,
            "need_tool_probe": True,
        })

    return regimes


def _collect_bc_expert_demos(rng: np.random.Generator, n_demo_eps: int) -> list[tuple[np.ndarray, np.ndarray, PE.PushAction]]:
    """Collect real expert closed-loop demonstrations on E3_in_dist for training BC baselines."""
    nom_phys = PE.PushTPhysics(0.0, 0.0, 0.22, 0.35)
    nom_target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    oracle = PE.HybridRelationalPushTAgent(enable_sysid=False, enable_habit_suspension=False, enable_tool_adaptation=False)
    demos: list[tuple[np.ndarray, np.ndarray, PE.PushAction]] = []
    for _ in range(n_demo_eps):
        pose = np.array([
            float(rng.uniform(-0.36, 0.36)),
            float(rng.uniform(-0.46, -0.06)),
            float(rng.uniform(-0.62, 0.62)),
        ], dtype=np.float64)
        for _step in range(8):
            rel = PE.se2_between(nom_target, pose)
            if math.hypot(float(rel[0]), float(rel[1])) <= 0.065 and abs(float(rel[2])) <= 0.12:
                break
            act, _ = oracle._plan_next_action(pose, nom_target, [], max_depth=1)
            demos.append((pose.copy(), nom_target.copy(), act))
            pose, _tw, _col = PE.pusht_step(pose, act, nom_phys, PE.NOMINAL_TOOL, [], n_sub=8)
    return demos


def run_world_e3(seed: int, smoke: bool = False) -> dict[str, Any]:
    """Run E3: Unknown-Physics Relational Push-T & Assembly across in_dist + 4 OOD axes."""
    rng = np.random.default_rng(seed + 801)
    torch.manual_seed(seed + 801)

    n_demo_eps = 80 if smoke else 180
    n_eval_per = 10 if smoke else 20

    # Train BOTH real PyTorch Behavioral Cloning baselines on in_dist expert demos
    demos = _collect_bc_expert_demos(rng, n_demo_eps=n_demo_eps)
    bc_abs = PE.BCPushTPolicy(relative_frame=False, hidden=96, seed=seed + 811)
    bc_abs.fit(demos, epochs=130 if smoke else 180)

    bc_rel = PE.BCPushTPolicy(relative_frame=True, hidden=96, seed=seed + 812)
    bc_rel.fit(demos, epochs=130 if smoke else 180)

    episodes = _sample_e3_episodes(rng, n_per_regime=n_eval_per)

    # Agents: full hybrid + 3 mechanistic ablations + 2 real BC policies + oracle upper bound
    hybrid_full = PE.HybridRelationalPushTAgent(enable_sysid=True, enable_habit_suspension=True, enable_tool_adaptation=True)
    ab_no_sysid = PE.HybridRelationalPushTAgent(enable_sysid=False, enable_habit_suspension=True, enable_tool_adaptation=True)
    ab_no_habit = PE.HybridRelationalPushTAgent(enable_sysid=True, enable_habit_suspension=False, enable_tool_adaptation=True)
    ab_no_tool = PE.HybridRelationalPushTAgent(enable_sysid=True, enable_habit_suspension=True, enable_tool_adaptation=False)
    oracle = PE.HybridRelationalPushTAgent(enable_sysid=False, enable_habit_suspension=True, enable_tool_adaptation=False)

    results: dict[str, dict[str, Any]] = {}
    arm_specs: list[tuple[str, Any, str]] = [
        ("hybrid_relational_pusht", hybrid_full, "hybrid"),
        ("bc_mlp_trajectory_policy", bc_abs, "bc"),
        ("bc_relative_frame_mlp", bc_rel, "bc"),
        ("hybrid_no_sysid_ablation", ab_no_sysid, "hybrid"),
        ("hybrid_no_habit_suspension_ablation", ab_no_habit, "hybrid"),
        ("hybrid_no_tool_op_adaptation_ablation", ab_no_tool, "hybrid"),
        ("oracle_known_physics_planner", oracle, "oracle"),
    ]

    max_p = 6
    p_tol = 0.072
    a_tol = 0.14
    for arm_name, agent, kind in arm_specs:
        arm_out: dict[str, Any] = {"persistent_bytes": int(agent.persistent_bytes())}
        ood_rates: list[float] = []
        for reg_name, ep_list in episodes.items():
            solved = 0
            pos_errs = []
            probes_list = []
            cols_list = []
            susp_list = []
            for ep in ep_list:
                if kind == "bc":
                    res = agent.solve_episode(
                        ep["init_pose"], ep["target_world"], ep["physics"], ep["tool"], ep["obstacles"],
                        max_pushes=max_p, pos_tol=p_tol, ang_tol=a_tol,
                    )
                elif kind == "oracle":
                    # Oracle knows true physics & tool without probing
                    agent.reset_beliefs()
                    agent.est_physics = ep["physics"]
                    agent.est_tool = ep["tool"]
                    pose = ep["init_pose"].copy()
                    cols = 0
                    for _ in range(max_p):
                        rel = PE.se2_between(ep["target_world"], pose)
                        if math.hypot(float(rel[0]), float(rel[1])) <= p_tol and abs(float(rel[2])) <= a_tol:
                            break
                        act, _ = agent._plan_next_action(pose, ep["target_world"], ep["obstacles"], max_depth=2)
                        np_p, _tw, c = PE.pusht_step(pose, act, ep["physics"], ep["tool"], ep["obstacles"], n_sub=8)
                        if c:
                            cols += 1
                        else:
                            pose = np_p
                    rel_f = PE.se2_between(ep["target_world"], pose)
                    pe = math.hypot(float(rel_f[0]), float(rel_f[1]))
                    ae = abs(float(rel_f[2]))
                    res = {"solved": pe <= p_tol and ae <= a_tol, "pos_err": pe, "probes": 0, "collisions": cols, "habit_suspensions": 0}
                else:
                    res = agent.solve_episode(
                        ep["init_pose"],
                        ep["target_world"],
                        ep["physics"],
                        ep["tool"],
                        ep["obstacles"],
                        need_physics_probe=ep["need_physics_probe"],
                        need_tool_probe=ep["need_tool_probe"],
                        max_pushes=max_p,
                        pos_tol=p_tol,
                        ang_tol=a_tol,
                    )
                solved += int(res["solved"])
                pos_errs.append(float(res["pos_err"]))
                probes_list.append(int(res["probes"]))
                cols_list.append(int(res["collisions"]))
                susp_list.append(int(res["habit_suspensions"]))
            rate = float(solved / len(ep_list))
            arm_out[reg_name] = {
                "solve_rate": rate,
                "mean_pos_err": float(np.mean(pos_errs)),
                "mean_probes": float(np.mean(probes_list)),
                "mean_collisions": float(np.mean(cols_list)),
                "mean_habit_suspensions": float(np.mean(susp_list)),
            }
            if reg_name != "in_dist":
                ood_rates.append(rate)
        arm_out["ood_4axis_mean_solve_rate"] = float(np.mean(ood_rates))
        results[arm_name] = arm_out

    return {"n_bc_demo_pairs": len(demos), "arms": results}


# =============================================================================
# Unified Dev Pilot Runner (seed = 520) + Bit-Exact Determinism Check
# =============================================================================

def main() -> None:
    torch.set_num_threads(1)
    tw0, tc0 = time.perf_counter(), time.process_time()

    t1 = time.perf_counter()
    e1 = run_world_e1(seed=DEV_SEED, smoke=False)
    t_e1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    e2 = run_world_e2(seed=DEV_SEED, smoke=False)
    t_e2 = time.perf_counter() - t2

    t3 = time.perf_counter()
    e3 = run_world_e3(seed=DEV_SEED, smoke=False)
    t_e3 = time.perf_counter() - t3

    # Bit-exact determinism check (repeat smoke pass twice)
    t_det0 = time.perf_counter()
    s_a = {"e1": run_world_e1(DEV_SEED, smoke=True), "e2": run_world_e2(DEV_SEED, smoke=True), "e3": run_world_e3(DEV_SEED, smoke=True)}
    s_b = {"e1": run_world_e1(DEV_SEED, smoke=True), "e2": run_world_e2(DEV_SEED, smoke=True), "e3": run_world_e3(DEV_SEED, smoke=True)}
    bit_exact = json.dumps(s_a, sort_keys=True) == json.dumps(s_b, sort_keys=True)
    t_det = time.perf_counter() - t_det0

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    sci_payload = {
        "study": "phase-e-pilot",
        "seed": DEV_SEED,
        "bit_exact": bit_exact,
        "E1": e1,
        "E2": e2,
        "E3": e3,
    }
    sci_path = REPORTS / "phase-e-pilot.json.gz"
    sci_sha = PC.save_scientific_report(sci_path, sci_payload)
    assert PC.verify_scientific_report(sci_path, sci_sha), "Canonical SHA-256 readback mismatch!"

    runtime_payload = {
        "study": "phase-e-pilot",
        "seed_policy": "dev_pilot_520_only",
        "scientific_report": str(sci_path.relative_to(ROOT)),
        "scientific_json_sha256": sci_sha,
        "source_hashes": {
            "phase_e_core.py": sha256_file(ROOT / "experiments" / "phase_e_core.py"),
            "phase_e_pilot.py": sha256_file(ROOT / "experiments" / "phase_e_pilot.py"),
        },
        "git": git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "blas_threads": 1,
        },
        "timing": {
            "wall_seconds": round(wall_s, 3),
            "process_cpu_seconds": round(cpu_s, 3),
            "phase_wall_seconds": {
                "E1": round(t_e1, 3),
                "E2": round(t_e2, 3),
                "E3": round(t_e3, 3),
                "det_replay": round(t_det, 3),
            },
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
    }
    rt_path = REPORTS / "phase-e-pilot-runtime.json"
    rt_path.write_text(json.dumps(runtime_payload, indent=2, sort_keys=True) + "\n")

    print(f"=== PHASE E DEV PILOT (seed={DEV_SEED}) bit_exact={bit_exact} wall={wall_s:.2f}s rss={peak_rss_mib:.1f} MiB ===")
    print("E1a:", json.dumps(e1["E1a"], indent=2))
    print("E1b:", json.dumps(e1["E1b"], indent=2))
    print("E1c:", json.dumps(e1["E1c"], indent=2))
    print("E2a:", json.dumps(e2["E2a"], indent=2))
    print("E2b:", json.dumps(e2["E2b"], indent=2))
    print("E2c:", json.dumps(e2["E2c"], indent=2))
    print("E3 :", json.dumps(e3["arms"], indent=2))


if __name__ == "__main__":
    main()
