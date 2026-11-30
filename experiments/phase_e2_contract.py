"""Confirmation Contract Phase E.2 runner: E3 UnknownPhysicsRelationalPushT
(fresh seeds 646-650).

Contract: docs/phase-e2-contract.md (frozen before running).
Outputs:
  reports/phase-e2-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-e2-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_e2_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_e2_contract --workers 5   # fresh seeds 646-650
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import platform
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_pilot as EP

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-e2-contract.md"
FRESH_SEEDS = (646, 647, 648, 649, 650)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    e3 = EP.run_world_e3(seed=seed, smoke=smoke)
    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return seed, {"E3": e3}, {
        "seed": seed,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "peak_rss_mib": round(rss_mib, 2),
    }


def _evaluate_bars(per_seed: dict[int, dict[str, Any]], det_ok: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys())

    def arm(s: int, name: str) -> dict[str, Any]:
        return per_seed[s]["E3"]["arms"][name]

    # E3.1: Non-strawman BC calibration & compact hybrid footprint
    bc_abs_id = [arm(s, "bc_mlp_trajectory_policy")["in_dist"]["solve_rate"] for s in seeds]
    bc_rel_id = [arm(s, "bc_relative_frame_mlp")["in_dist"]["solve_rate"] for s in seeds]
    bc_rel_a2 = [arm(s, "bc_relative_frame_mlp")["axis2_relational_moving_goal"]["solve_rate"] for s in seeds]
    e3_1_ok = (
        float(np.mean(bc_abs_id)) >= 0.80
        and all(v >= 0.70 for v in bc_abs_id)
        and float(np.mean(bc_rel_id)) >= 0.88
        and all(v >= 0.80 for v in bc_rel_id)
        and float(np.mean(bc_rel_a2)) >= 0.75
        and all(v >= 0.65 for v in bc_rel_a2)
        and all(
            arm(s, "hybrid_relational_pusht")["in_dist"]["solve_rate"] >= 0.95
            and arm(s, "hybrid_relational_pusht")["persistent_bytes"] <= 2048
            and arm(s, "hybrid_relational_pusht")["persistent_bytes"]
            <= 0.05 * arm(s, "bc_relative_frame_mlp")["persistent_bytes"]
            for s in seeds
        )
    )

    # E3.2: Full 4-axis OOD generalization vs. absolute & equivariant BC
    hyb_ood = [arm(s, "hybrid_relational_pusht")["ood_4axis_mean_solve_rate"] for s in seeds]
    bc_abs_ood = [arm(s, "bc_mlp_trajectory_policy")["ood_4axis_mean_solve_rate"] for s in seeds]
    bc_rel_ood = [arm(s, "bc_relative_frame_mlp")["ood_4axis_mean_solve_rate"] for s in seeds]
    a1_m = float(np.mean([arm(s, "hybrid_relational_pusht")["axis1_physics_shift"]["solve_rate"] for s in seeds]))
    a2_m = float(np.mean([arm(s, "hybrid_relational_pusht")["axis2_relational_moving_goal"]["solve_rate"] for s in seeds]))
    a3_m = float(np.mean([arm(s, "hybrid_relational_pusht")["axis3_obstacle_habit_suspension"]["solve_rate"] for s in seeds]))
    a4_m = float(np.mean([arm(s, "hybrid_relational_pusht")["axis4_tool_swap"]["solve_rate"] for s in seeds]))

    e3_2_ok = (
        all(v >= 0.90 for v in hyb_ood)
        and float(np.mean(hyb_ood)) >= 0.92
        and a1_m >= 0.85
        and a2_m >= 0.95
        and a3_m >= 0.95
        and a4_m >= 0.90
        and float(np.mean(hyb_ood) - np.mean(bc_abs_ood)) >= 0.70
        and all(arm(s, "hybrid_relational_pusht")["ood_4axis_mean_solve_rate"] > arm(s, "bc_mlp_trajectory_policy")["ood_4axis_mean_solve_rate"] for s in seeds)
        and float(np.mean(hyb_ood) - np.mean(bc_rel_ood)) >= 0.55
        and all(arm(s, "hybrid_relational_pusht")["ood_4axis_mean_solve_rate"] > arm(s, "bc_relative_frame_mlp")["ood_4axis_mean_solve_rate"] for s in seeds)
    )

    # E3.3: Exact mechanistic ablation isolation across Axes 1, 3, and 4
    hyb_a1 = [arm(s, "hybrid_relational_pusht")["axis1_physics_shift"]["solve_rate"] for s in seeds]
    ab1_a1 = [arm(s, "hybrid_no_sysid_ablation")["axis1_physics_shift"]["solve_rate"] for s in seeds]
    hyb_a3 = [arm(s, "hybrid_relational_pusht")["axis3_obstacle_habit_suspension"]["solve_rate"] for s in seeds]
    ab3_a3 = [arm(s, "hybrid_no_habit_suspension_ablation")["axis3_obstacle_habit_suspension"]["solve_rate"] for s in seeds]
    hyb_a4 = [arm(s, "hybrid_relational_pusht")["axis4_tool_swap"]["solve_rate"] for s in seeds]
    ab4_a4 = [arm(s, "hybrid_no_tool_op_adaptation_ablation")["axis4_tool_swap"]["solve_rate"] for s in seeds]

    e3_3_ok = (
        float(np.mean(hyb_a1) - np.mean(ab1_a1)) >= 0.60
        and all(hyb_a1[i] > ab1_a1[i] for i in range(len(seeds)))
        and float(np.mean(hyb_a3) - np.mean(ab3_a3)) >= 0.85
        and all(hyb_a3[i] > ab3_a3[i] for i in range(len(seeds)))
        and float(np.mean(hyb_a4) - np.mean(ab4_a4)) >= 0.40
        and all(hyb_a4[i] > ab4_a4[i] for i in range(len(seeds)))
        and all(
            arm(s, "hybrid_relational_pusht")["axis1_physics_shift"]["mean_probes"] <= 3.0
            and arm(s, "hybrid_relational_pusht")["axis4_tool_swap"]["mean_probes"] <= 3.0
            and all(
                arm(s, "hybrid_relational_pusht")[reg]["mean_collisions"] <= 0.15
                for reg in (
                    "in_dist",
                    "axis1_physics_shift",
                    "axis2_relational_moving_goal",
                    "axis3_obstacle_habit_suspension",
                    "axis4_tool_swap",
                )
            )
            for s in seeds
        )
    )

    bars = {"DET2": det_ok, "E3.1": e3_1_ok, "E3.2": e3_2_ok, "E3.3": e3_3_ok}
    e3_verdict = "CONFIRMED" if (det_ok and e3_1_ok and e3_2_ok and e3_3_ok) else "REJECTED"
    return {"bars": bars, "E3_VERDICT": e3_verdict}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Dev seed 520 smoke test only")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    seeds = (EP.DEV_SEED,) if args.smoke else FRESH_SEEDS
    contract_sha = EP.sha256_file(CONTRACT_DOC)

    tw0 = time.perf_counter()
    per_seed: dict[int, dict[str, Any]] = {}
    worker_timings: list[dict[str, Any]] = []

    if args.workers <= 1 or len(seeds) == 1:
        for s in seeds:
            sd, res, tm = _run_seed_worker((s, args.smoke))
            per_seed[sd] = res
            worker_timings.append(tm)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds)), mp_context=ctx) as ex:
            for sd, res, tm in ex.map(_run_seed_worker, [(s, args.smoke) for s in seeds]):
                per_seed[sd] = res
                worker_timings.append(tm)

    # DET2: bit-exact smoke replay on first seed
    det_seed = seeds[0]
    t_det0 = time.perf_counter()
    _, d_a, tm_da = _run_seed_worker((det_seed, True))
    _, d_b, tm_db = _run_seed_worker((det_seed, True))
    det_ok = json.dumps(d_a, sort_keys=True) == json.dumps(d_b, sort_keys=True)
    det_wall_s = time.perf_counter() - t_det0

    verdict_block = _evaluate_bars(per_seed, det_ok=det_ok)
    wall_s = time.perf_counter() - tw0
    agg_worker_cpu_s = sum(t["cpu_seconds"] for t in worker_timings) + tm_da["cpu_seconds"] + tm_db["cpu_seconds"]
    max_worker_rss = max([t["peak_rss_mib"] for t in worker_timings] + [tm_da["peak_rss_mib"], tm_db["peak_rss_mib"]])

    suffix = "-smoke" if args.smoke else ""
    sci_path = REPORTS / f"phase-e2-contract{suffix}.json.gz"
    rt_path = REPORTS / f"phase-e2-contract{suffix}-runtime.json"

    sci_payload = {
        "study": f"phase-e2-contract{suffix}",
        "contract_doc": str(CONTRACT_DOC.relative_to(ROOT)),
        "contract_sha256": contract_sha,
        "seeds": list(seeds),
        "det_seed": det_seed,
        "bit_exact": det_ok,
        "verdicts": verdict_block,
        "per_seed": {str(k): per_seed[k] for k in sorted(per_seed.keys())},
    }
    sci_sha = PC.save_scientific_report(sci_path, sci_payload)
    assert PC.verify_scientific_report(sci_path, sci_sha), "Canonical SHA-256 readback mismatch!"

    runtime_payload = {
        "study": f"phase-e2-contract{suffix}",
        "seed_policy": "dev_smoke_520" if args.smoke else "fresh_confirmation_646_650",
        "contract_sha256": contract_sha,
        "scientific_report": str(sci_path.relative_to(ROOT)),
        "scientific_json_sha256": sci_sha,
        "source_hashes": {
            "phase_e_core.py": EP.sha256_file(ROOT / "experiments" / "phase_e_core.py"),
            "phase_e_pilot.py": EP.sha256_file(ROOT / "experiments" / "phase_e_pilot.py"),
            "phase_e2_contract.py": EP.sha256_file(ROOT / "experiments" / "phase_e2_contract.py"),
        },
        "git": EP.git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "workers": min(args.workers, len(seeds)),
            "torch_num_threads_per_worker": 1,
            "blas_threads_per_worker": 1,
        },
        "timing": {
            "wall_seconds": round(wall_s, 3),
            "aggregate_worker_cpu_seconds": round(agg_worker_cpu_s, 3),
            "det_replay_wall_seconds": round(det_wall_s, 3),
            "max_worker_peak_rss_mib": round(max_worker_rss, 2),
            "per_seed_timings": sorted(worker_timings, key=lambda x: x["seed"]),
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
    }
    rt_path.write_text(json.dumps(runtime_payload, indent=2, sort_keys=True) + "\n")

    print(
        f"=== PHASE E.2 CONTRACT{suffix.upper()} === E3={verdict_block['E3_VERDICT']} | "
        f"DET2={det_ok} | wall={wall_s:.2f}s | worker_cpu={agg_worker_cpu_s:.2f}s | "
        f"max_rss={max_worker_rss:.1f} MiB"
    )
    print("Bars:", json.dumps(verdict_block["bars"], indent=2))
    print("Contract SHA-256:", contract_sha)
    print("Scientific SHA-256:", sci_sha)


if __name__ == "__main__":
    main()
