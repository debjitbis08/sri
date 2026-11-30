"""Confirmation Contract Phase E.1 runner: E1 ContinuousLieShapeSTN + E2 HybridMechanismOperators
(fresh seeds 641-645).

Contract: docs/phase-e1-contract.md (frozen before running).
Outputs:
  reports/phase-e1-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-e1-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_e1_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_e1_contract --workers 5   # fresh seeds 641-645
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
CONTRACT_DOC = ROOT / "docs" / "phase-e1-contract.md"
FRESH_SEEDS = (641, 642, 643, 644, 645)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    t1 = time.perf_counter()
    e1 = EP.run_world_e1(seed=seed, smoke=smoke)
    t_e1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    e2 = EP.run_world_e2(seed=seed, smoke=smoke)
    t_e2 = time.perf_counter() - t2

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return seed, {"E1": e1, "E2": e2}, {
        "seed": seed,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "e1_seconds": round(t_e1, 3),
        "e2_seconds": round(t_e2, 3),
        "peak_rss_mib": round(rss_mib, 2),
    }


def _evaluate_bars(per_seed: dict[int, dict[str, Any]], det_ok: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys())

    # E1.1: Lie-SE(2) converse, depth-4, loop AUROC & bytes
    e1_1_ok = True
    for s in seeds:
        a = per_seed[s]["E1"]["E1a"]
        lie = a["se2_lie_operator_core"]
        cond = (
            lie["converse_rmse"] <= 0.015
            and lie["comp_d4_rmse"] <= 0.025
            and lie["loop_auroc"] >= 0.99
            and lie["persistent_bytes"] <= 256
            and all(
                lie["converse_rmse"] * 10.0 <= a[b]["converse_rmse"]
                and lie["comp_d4_rmse"] * 10.0 <= a[b]["comp_d4_rmse"]
                for b in ("additive_se2_baseline", "grid_discretized_se2", "unstructured_mlp_se2")
            )
        )
        e1_1_ok = e1_1_ok and cond

    # E1.2: K-branch implicit shapes + active probing + contact clearance + bytes
    act_ious = [per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_iou"] for s in seeds]
    rnd_ious = [per_seed[s]["E1"]["E1b"]["random_probe_implicit_shape"]["mean_iou"] for s in seeds]
    cvx_ious = [per_seed[s]["E1"]["E1b"]["single_convex_hull_baseline"]["mean_iou"] for s in seeds]
    grd_ious = [per_seed[s]["E1"]["E1b"]["grid_occupancy_baseline"]["mean_iou"] for s in seeds]
    e1_2_ok = (
        all(
            per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_iou"] >= 0.72
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_clearance_mae"] <= 0.030
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["persistent_bytes"] <= 128
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["persistent_bytes"]
            <= 0.05 * per_seed[s]["E1"]["E1b"]["grid_occupancy_baseline"]["persistent_bytes"]
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_iou"]
            > per_seed[s]["E1"]["E1b"]["single_convex_hull_baseline"]["mean_iou"]
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_iou"]
            > per_seed[s]["E1"]["E1b"]["grid_occupancy_baseline"]["mean_iou"]
            and per_seed[s]["E1"]["E1b"]["kbranch_active_implicit"]["mean_iou"]
            > per_seed[s]["E1"]["E1b"]["random_probe_implicit_shape"]["mean_iou"]
            for s in seeds
        )
        and float(np.mean(act_ious)) >= 0.76
        and float(np.mean(act_ious) - np.mean(cvx_ious)) >= 0.18
        and float(np.mean(act_ious) - np.mean(grd_ious)) >= 0.50
        and float(np.mean(act_ious) - np.mean(rnd_ious)) >= 0.05
    )

    # E1.3: STN contraction & SE(2) pose-graph loop closure
    e1_3_ok = all(
        per_seed[s]["E1"]["E1c"]["stn_loop_closure_slate"]["stn_consistency_acc"] == 1.0
        and per_seed[s]["E1"]["E1c"]["uncontracted_open_loop_chain"]["stn_consistency_acc"] <= 0.60
        and per_seed[s]["E1"]["E1c"]["grid_discrete_ac3_time"]["stn_consistency_acc"] <= 0.75
        and per_seed[s]["E1"]["E1c"]["stn_loop_closure_slate"]["stn_time_mae"] <= 0.05
        and per_seed[s]["E1"]["E1c"]["stn_loop_closure_slate"]["drift_reduction_ratio"] >= 3.0
        for s in seeds
    )

    # E2.1: Event-driven hybrid modes + Zeno hysteresis
    e2_1_ok = all(
        per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["final_pos_mae"] <= 0.05
        and per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["mean_mode_hops"] <= 4.0
        and per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["zeno_stall_rate"] == 0.0
        and per_seed[s]["E2"]["E2a"]["naive_event_no_hysteresis"]["zeno_stall_rate"] >= 0.80
        and per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["final_pos_mae"] * 3.0
        <= per_seed[s]["E2"]["E2a"]["fixed_dt_unconstrained_mlp"]["final_pos_mae"]
        and per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["persistent_bytes"]
        <= 0.02 * per_seed[s]["E2"]["E2a"]["fixed_dt_unconstrained_mlp"]["persistent_bytes"]
        and per_seed[s]["E2"]["E2a"]["event_driven_hybrid_core"]["final_pos_mae"] * 4.0
        <= per_seed[s]["E2"]["E2a"]["mode_blind_smooth_ode"]["final_pos_mae"]
        for s in seeds
    )

    # E2.2: Separated phi_m vs. Sigma_psi active sys-id & safety gate
    sep_pr = [per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["uncertain_probeable_acc"] for s in seeds]
    rnd_pr = [per_seed[s]["E2"]["E2b"]["random_tap_sysid"]["uncertain_probeable_acc"] for s in seeds]
    e2_2_ok = (
        all(
            per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["tight_known_safe_acc"] >= 0.95
            and per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["tight_mean_probes"] == 0.0
            and per_seed[s]["E2"]["E2b"]["collapsed_scalar_margin_baseline"]["tight_known_safe_acc"] <= 0.10
            and per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["uncertain_probeable_acc"] >= 0.90
            and per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["probeable_mean_probes"] <= 2.0
            and per_seed[s]["E2"]["E2b"]["blind_open_loop_no_probe"]["uncertain_probeable_acc"] <= 0.15
            and per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["uncertain_probeable_acc"]
            > per_seed[s]["E2"]["E2b"]["random_tap_sysid"]["uncertain_probeable_acc"]
            and per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["hazard_drop_rate"] == 0.0
            and per_seed[s]["E2"]["E2b"]["blind_open_loop_no_probe"]["hazard_drop_rate"] >= 0.25
            and per_seed[s]["E2"]["E2b"]["random_tap_sysid"]["hazard_drop_rate"] >= 0.10
            for s in seeds
        )
        and float(np.mean(sep_pr)) >= 0.94
        and float(np.mean(sep_pr) - np.mean(rnd_pr)) >= 0.25
    )

    # E2.3: Curried gated entity ops + inert mask + O(d) bytes + idempotent jig snap
    e2_3_ok = all(
        per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["heldout_op_mae"] <= 0.015
        and per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["inert_false_activation_rate"] == 0.0
        and per_seed[s]["E2"]["E2c"]["untyped_flattened_slot_baseline"]["inert_false_activation_rate"] == 1.0
        and per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["jig_discovery_f1"] == 1.0
        and per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["sensorless_align_acc"] >= 0.95
        and per_seed[s]["E2"]["E2c"]["open_loop_no_jig_snap"]["sensorless_align_acc"] <= 0.20
        and per_seed[s]["E2"]["E2c"]["per_entity_dense_matrix_baseline"]["sensorless_align_acc"] <= 0.25
        and per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["per_entity_bytes"] <= 128
        and per_seed[s]["E2"]["E2c"]["curried_gated_entity_ops"]["per_entity_bytes"]
        <= 0.125 * per_seed[s]["E2"]["E2c"]["per_entity_dense_matrix_baseline"]["per_entity_bytes"]
        for s in seeds
    )

    bars = {
        "DET1": det_ok,
        "E1.1": e1_1_ok,
        "E1.2": e1_2_ok,
        "E1.3": e1_3_ok,
        "E2.1": e2_1_ok,
        "E2.2": e2_2_ok,
        "E2.3": e2_3_ok,
    }
    e1_verdict = "CONFIRMED" if (det_ok and e1_1_ok and e1_2_ok and e1_3_ok) else "REJECTED"
    e2_verdict = "CONFIRMED" if (det_ok and e2_1_ok and e2_2_ok and e2_3_ok) else "REJECTED"
    return {"bars": bars, "E1_VERDICT": e1_verdict, "E2_VERDICT": e2_verdict}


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

    # DET1: bit-exact smoke replay on first seed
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
    sci_path = REPORTS / f"phase-e1-contract{suffix}.json.gz"
    rt_path = REPORTS / f"phase-e1-contract{suffix}-runtime.json"

    sci_payload = {
        "study": f"phase-e1-contract{suffix}",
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
        "study": f"phase-e1-contract{suffix}",
        "seed_policy": "dev_smoke_520" if args.smoke else "fresh_confirmation_641_645",
        "contract_sha256": contract_sha,
        "scientific_report": str(sci_path.relative_to(ROOT)),
        "scientific_json_sha256": sci_sha,
        "source_hashes": {
            "phase_e_core.py": EP.sha256_file(ROOT / "experiments" / "phase_e_core.py"),
            "phase_e_pilot.py": EP.sha256_file(ROOT / "experiments" / "phase_e_pilot.py"),
            "phase_e1_contract.py": EP.sha256_file(ROOT / "experiments" / "phase_e1_contract.py"),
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
        f"=== PHASE E.1 CONTRACT{suffix.upper()} === E1={verdict_block['E1_VERDICT']} | "
        f"E2={verdict_block['E2_VERDICT']} | DET1={det_ok} | wall={wall_s:.2f}s | "
        f"worker_cpu={agg_worker_cpu_s:.2f}s | max_rss={max_worker_rss:.1f} MiB"
    )
    print("Bars:", json.dumps(verdict_block["bars"], indent=2))
    print("Contract SHA-256:", contract_sha)
    print("Scientific SHA-256:", sci_sha)


if __name__ == "__main__":
    main()
