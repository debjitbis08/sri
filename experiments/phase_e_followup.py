"""Phase E Targeted Follow-Up runner (`F-E2`, fresh seeds 651-655).

Contract: docs/phase-e-followup-contract.md (frozen before running).
Outputs:
  reports/phase-e-followup.json.gz
  reports/phase-e-followup-runtime.json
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
CONTRACT_DOC = ROOT / "docs" / "phase-e-followup-contract.md"
FRESH_SEEDS = (651, 652, 653, 654, 655)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    e2 = EP.run_world_e2(seed=seed, smoke=smoke)
    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return seed, {"E2": e2}, {
        "seed": seed,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "peak_rss_mib": round(rss_mib, 2),
    }


def _evaluate_bars(per_seed: dict[int, dict[str, Any]], det_ok: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys())

    f_e2_1 = all(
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

    sep_pr = [per_seed[s]["E2"]["E2b"]["separated_margin_active_sysid"]["uncertain_probeable_acc"] for s in seeds]
    rnd_pr = [per_seed[s]["E2"]["E2b"]["random_tap_sysid"]["uncertain_probeable_acc"] for s in seeds]
    f_e2_2 = (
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

    f_e2_3 = all(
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

    bars = {"DET_F": det_ok, "F-E2.1": f_e2_1, "F-E2.2": f_e2_2, "F-E2.3": f_e2_3}
    verdict = "CONFIRMED" if (det_ok and f_e2_1 and f_e2_2 and f_e2_3) else "REJECTED"
    return {"bars": bars, "E2_FOLLOWUP_VERDICT": verdict}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    contract_sha = EP.sha256_file(CONTRACT_DOC)
    tw0 = time.perf_counter()
    per_seed: dict[int, dict[str, Any]] = {}
    worker_timings: list[dict[str, Any]] = []

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(FRESH_SEEDS)), mp_context=ctx) as ex:
        for sd, res, tm in ex.map(_run_seed_worker, [(s, False) for s in FRESH_SEEDS]):
            per_seed[sd] = res
            worker_timings.append(tm)

    det_seed = FRESH_SEEDS[0]
    t_det0 = time.perf_counter()
    _, d_a, tm_da = _run_seed_worker((det_seed, True))
    _, d_b, tm_db = _run_seed_worker((det_seed, True))
    det_ok = json.dumps(d_a, sort_keys=True) == json.dumps(d_b, sort_keys=True)
    det_wall_s = time.perf_counter() - t_det0

    verdict_block = _evaluate_bars(per_seed, det_ok=det_ok)
    wall_s = time.perf_counter() - tw0
    agg_worker_cpu_s = sum(t["cpu_seconds"] for t in worker_timings) + tm_da["cpu_seconds"] + tm_db["cpu_seconds"]
    max_worker_rss = max([t["peak_rss_mib"] for t in worker_timings] + [tm_da["peak_rss_mib"], tm_db["peak_rss_mib"]])

    sci_path = REPORTS / "phase-e-followup.json.gz"
    rt_path = REPORTS / "phase-e-followup-runtime.json"
    sci_payload = {
        "study": "phase-e-followup",
        "contract_doc": str(CONTRACT_DOC.relative_to(ROOT)),
        "contract_sha256": contract_sha,
        "seeds": list(FRESH_SEEDS),
        "det_seed": det_seed,
        "bit_exact": det_ok,
        "verdicts": verdict_block,
        "per_seed": {str(k): per_seed[k] for k in sorted(per_seed.keys())},
    }
    sci_sha = PC.save_scientific_report(sci_path, sci_payload)
    assert PC.verify_scientific_report(sci_path, sci_sha), "Canonical SHA-256 readback mismatch!"

    runtime_payload = {
        "study": "phase-e-followup",
        "seed_policy": "fresh_followup_651_655",
        "contract_sha256": contract_sha,
        "scientific_report": str(sci_path.relative_to(ROOT)),
        "scientific_json_sha256": sci_sha,
        "source_hashes": {
            "phase_e_core.py": EP.sha256_file(ROOT / "experiments" / "phase_e_core.py"),
            "phase_e_pilot.py": EP.sha256_file(ROOT / "experiments" / "phase_e_pilot.py"),
            "phase_e_followup.py": EP.sha256_file(ROOT / "experiments" / "phase_e_followup.py"),
        },
        "git": EP.git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "workers": min(args.workers, len(FRESH_SEEDS)),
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
        f"=== PHASE E FOLLOW-UP (651-655) === E2={verdict_block['E2_FOLLOWUP_VERDICT']} | "
        f"DET_F={det_ok} | wall={wall_s:.2f}s | worker_cpu={agg_worker_cpu_s:.2f}s | "
        f"max_rss={max_worker_rss:.1f} MiB"
    )
    print("Bars:", json.dumps(verdict_block["bars"], indent=2))
    print("Contract SHA-256:", contract_sha)
    print("Scientific SHA-256:", sci_sha)
    for s in sorted(per_seed.keys()):
        e2a = per_seed[s]["E2"]["E2a"]
        e2b = per_seed[s]["E2"]["E2b"]
        e2c = per_seed[s]["E2"]["E2c"]
        print(
            f"s{s} E2a mae={e2a['event_driven_hybrid_core']['final_pos_mae']:.4f} zeno={e2a['event_driven_hybrid_core']['zeno_stall_rate']:.2f}/{e2a['naive_event_no_hysteresis']['zeno_stall_rate']:.2f} | "
            f"E2b tight={e2b['separated_margin_active_sysid']['tight_known_safe_acc']:.2f} probe={e2b['separated_margin_active_sysid']['uncertain_probeable_acc']:.2f}(rnd={e2b['random_tap_sysid']['uncertain_probeable_acc']:.2f}) drop={e2b['separated_margin_active_sysid']['hazard_drop_rate']:.2f} | "
            f"E2c mae={e2c['curried_gated_entity_ops']['heldout_op_mae']:.5f} jig={e2c['curried_gated_entity_ops']['jig_discovery_f1']:.2f} align={e2c['curried_gated_entity_ops']['sensorless_align_acc']:.3f}"
        )


if __name__ == "__main__":
    main()
