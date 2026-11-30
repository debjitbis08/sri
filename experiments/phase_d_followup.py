"""Targeted Follow-Up Contract Phase D runner: F-D2 (Bidirectional MitM Rewrite Verification)
+ F-D4 (Incompatible Core Upgrade Ceiling-Tie Closure) on fresh seeds 636-640.

Contract: docs/phase-d-followup-contract.md (frozen before running).
Outputs:
  reports/phase-d-followup.json.gz       deterministic scientific results + bar verdicts
  reports/phase-d-followup-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_d_followup --workers 5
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

from experiments import phase_b_pilot as BP
from experiments import phase_c_core as PC
from experiments import phase_d_pilot as DP

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-d-followup-contract.md"
FRESH_SEEDS = (636, 637, 638, 639, 640)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    base = BP.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    t_b = time.perf_counter() - tw0

    t2 = time.perf_counter()
    d2 = DP.run_world_d2(base, seed=seed, smoke=smoke)
    t_d2 = time.perf_counter() - t2

    t4 = time.perf_counter()
    d4 = DP.run_world_d4(base, seed=seed, smoke=smoke)
    t_d4 = time.perf_counter() - t4

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = {
        "seed": seed,
        "base_core": {
            "N": 256,
            "d": 64,
            "cluster_purity": round(float(base["cluster_purity"]), 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
        },
        "D2": d2,
        "D4": d4,
    }
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "D2": round(t_d2, 4), "D4": round(t_d4, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)

    def _d2(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D2"]["arms"][arm]

    def _d4(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D4"]["arms"][arm]

    multi_var = [_d2(s, "variation_generator_skill")["compositional_multiblock_solve_rate"] for s in seeds]
    multi_lut = [_d2(s, "lookup_table_variant_cache")["compositional_multiblock_solve_rate"] for s in seeds]
    f_d2_1 = (
        all(_d2(s, "variation_generator_skill")["single_block_solve_rate"] >= 0.95 for s in seeds)
        and all(v >= 0.95 for v in multi_var)
        and all(_d2(s, "repetition_only_rigid_macro")["single_block_solve_rate"] <= 0.05 for s in seeds)
        and all(_d2(s, "repetition_only_rigid_macro")["compositional_multiblock_solve_rate"] <= 0.05 for s in seeds)
        and (float(np.mean(multi_var)) - float(np.mean(multi_lut))) >= 0.85
        and all(a > b for a, b in zip(multi_var, multi_lut))
    )

    far_var = [_d2(s, "variation_generator_skill")["boundary_false_accept_rate"] for s in seeds]
    far_nai = [_d2(s, "naive_unverified_substitution")["boundary_false_accept_rate"] for s in seeds]
    f_d2_2 = (
        all(_d2(s, "variation_generator_skill")["boundary_acc"] >= 0.98 for s in seeds)
        and all(v <= 0.02 for v in far_var)
        and all(_d2(s, "variation_generator_skill")["boundary_auroc"] >= 0.99 for s in seeds)
        and all(_d2(s, "variation_generator_skill")["unsafe_external_fails"] == 0 for s in seeds)
        and (float(np.mean(far_nai)) - float(np.mean(far_var))) >= 0.25
        and all(b > a for a, b in zip(far_var, far_nai))
        and all(
            _d2(s, "naive_unverified_substitution")["unsafe_external_fails"]
            > _d2(s, "variation_generator_skill")["unsafe_external_fails"]
            for s in seeds
        )
    )

    f_d2_3 = (
        all(_d2(s, "variation_generator_skill")["committed_has_no_cf"] is True for s in seeds)
        and all(
            _d2(s, "variation_generator_skill")["representation_bytes"]
            <= 0.45 * _d2(s, "lookup_table_variant_cache")["representation_bytes"]
            for s in seeds
        )
    )

    f_d4_1 = (
        all(per_seed[s]["D4"]["core_v1_d"] == 48 and per_seed[s]["D4"]["core_v2_d"] == 64 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["gate2_user_retention"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["corroborated_retention"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["pref_preserved"] is True for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["belief_diff_lost"] == 0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["trust_max_abs_delta"] == 0.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["sybil_copy_prob"] >= 0.95 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["committed_has_no_cf"] is True for s in seeds)
        and all(_d4(s, "cold_start_core_v2_no_transfer")["gate2_user_retention"] == 0.0 for s in seeds)
        and all(_d4(s, "weight_only_no_portable_gate2")["gate2_user_retention"] == 0.0 for s in seeds)
    )

    f_d4_2 = (
        all(_d4(s, "portable_state_upgrade_v2")["recomp_cost_ratio_vs_v1_discovery"] <= 0.25 for s in seeds)
        and all(_d4(s, "cold_start_core_v2_no_transfer")["recomp_cost_ratio_vs_v1_discovery"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["eval_solve_rate"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["native_fast_path_acc"] >= 0.98 for s in seeds)
        and all(
            _d4(s, "portable_state_upgrade_v2")["native_fast_path_acc"]
            >= _d4(s, "frozen_core_v1_no_upgrade")["native_fast_path_acc"]
            for s in seeds
        )
        and all(per_seed[s]["D4"]["portable_personal_state_bytes"] <= 16384 for s in seeds)
    )

    f_d4_3 = (
        all(_d4(s, "portable_state_upgrade_v2")["quirks_shed"] >= 2 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["mean_exec_cost"] <= 2.05 for s in seeds)
        and all(_d4(s, "frozen_core_v1_no_upgrade")["mean_exec_cost"] >= 2.60 for s in seeds)
        and all(_d4(s, "blind_trace_replay_transfer")["mean_exec_cost"] >= 2.60 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["blocked_first_op_fallback_rate"] >= 0.95 for s in seeds)
        and all(_d4(s, "cold_start_core_v2_no_transfer")["blocked_first_op_fallback_rate"] == 0.0 for s in seeds)
    )

    bars = {
        "DET_F": bool(bit_exact),
        "F-D2.1": bool(f_d2_1),
        "F-D2.2": bool(f_d2_2),
        "F-D2.3": bool(f_d2_3),
        "F-D4.1": bool(f_d4_1),
        "F-D4.2": bool(f_d4_2),
        "F-D4.3": bool(f_d4_3),
    }
    return {
        "bars": bars,
        "D2_VERDICT": "CONFIRMED" if (bit_exact and f_d2_1 and f_d2_2 and f_d2_3) else "REJECTED",
        "D4_VERDICT": "CONFIRMED" if (bit_exact and f_d4_1 and f_d4_2 and f_d4_3) else "REJECTED",
        "summary": {
            "D2_mean_single": round(
                float(np.mean([_d2(s, "variation_generator_skill")["single_block_solve_rate"] for s in seeds])), 4
            ),
            "D2_mean_multi_var": round(float(np.mean(multi_var)), 4),
            "D2_mean_bnd_acc": round(
                float(np.mean([_d2(s, "variation_generator_skill")["boundary_acc"] for s in seeds])), 4
            ),
            "D2_mean_far_var": round(float(np.mean(far_var)), 4),
            "D2_mean_auroc": round(
                float(np.mean([_d2(s, "variation_generator_skill")["boundary_auroc"] for s in seeds])), 4
            ),
            "D2_mean_bytes_var": round(
                float(np.mean([_d2(s, "variation_generator_skill")["representation_bytes"] for s in seeds])), 1
            ),
            "D4_mean_pps_bytes": round(float(np.mean([per_seed[s]["D4"]["portable_personal_state_bytes"] for s in seeds])), 1),
            "D4_mean_recomp_ratio": round(
                float(np.mean([_d4(s, "portable_state_upgrade_v2")["recomp_cost_ratio_vs_v1_discovery"] for s in seeds])), 4
            ),
            "D4_mean_cost_v2": round(
                float(np.mean([_d4(s, "portable_state_upgrade_v2")["mean_exec_cost"] for s in seeds])), 4
            ),
            "D4_mean_cost_v1": round(
                float(np.mean([_d4(s, "frozen_core_v1_no_upgrade")["mean_exec_cost"] for s in seeds])), 4
            ),
            "D4_mean_fast_v2": round(
                float(np.mean([_d4(s, "portable_state_upgrade_v2")["native_fast_path_acc"] for s in seeds])), 4
            ),
            "D4_mean_fast_v1": round(
                float(np.mean([_d4(s, "frozen_core_v1_no_upgrade")["native_fast_path_acc"] for s in seeds])), 4
            ),
            "D4_mean_blk_v2": round(
                float(np.mean([_d4(s, "portable_state_upgrade_v2")["blocked_first_op_fallback_rate"] for s in seeds])), 4
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted Follow-Up Phase D (F-D2 + F-D4, seeds 636-640)")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    seeds = FRESH_SEEDS
    contract_sha = DP.sha256_file(CONTRACT_DOC)

    tw0, tc0 = time.perf_counter(), time.process_time()
    per_seed: dict[str, Any] = {}
    per_seed_rt: dict[str, Any] = {}

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds)), mp_context=ctx) as ex:
        for sd, sci_s, rt_s in ex.map(_run_seed_worker, [(s, False) for s in seeds]):
            per_seed[str(sd)] = sci_s
            per_seed_rt[str(sd)] = rt_s

    _, rep1, _ = _run_seed_worker((seeds[0], True))
    _, rep2, _ = _run_seed_worker((seeds[0], True))
    bit_exact = PC.canonical_json_bytes(rep1) == PC.canonical_json_bytes(rep2)

    verdict = score_bars(per_seed, bit_exact=bit_exact)
    wall_s = time.perf_counter() - tw0
    parent_cpu_s = time.process_time() - tc0
    agg_worker_cpu_s = sum(v["cpu_s"] for v in per_seed_rt.values())
    max_worker_rss = max(v["peak_rss_mib"] for v in per_seed_rt.values())

    sci = {
        "study": "phase_d_followup",
        "contract_doc": str(CONTRACT_DOC.relative_to(ROOT)),
        "contract_sha256": contract_sha,
        "seeds": list(seeds),
        "bit_exact": bit_exact,
        "verdict": verdict,
        "per_seed": {k: per_seed[k] for k in sorted(per_seed.keys(), key=int)},
    }
    sci_path = REPORTS / "phase-d-followup.json.gz"
    rt_path = REPORTS / "phase-d-followup-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, sci)
    assert PC.verify_scientific_report(sci_path, sci_sha), "SHA-256 readback verification failed!"

    rt = {
        "study": "phase_d_followup",
        "contract_sha256": contract_sha,
        "scientific_report_path": str(sci_path.relative_to(ROOT)),
        "scientific_sha256": sci_sha,
        "seeds": list(seeds),
        "workers": min(args.workers, len(seeds)),
        "git": DP.git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_num_threads": 1,
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only study",
        },
        "wall_s": round(wall_s, 4),
        "parent_cpu_s": round(parent_cpu_s, 4),
        "aggregate_worker_cpu_s": round(agg_worker_cpu_s, 4),
        "max_worker_peak_rss_mib": max_worker_rss,
        "per_seed_runtime": {k: per_seed_rt[k] for k in sorted(per_seed_rt.keys(), key=int)},
        "source_hashes": {
            "phase_d_core.py": DP.sha256_file(ROOT / "experiments" / "phase_d_core.py"),
            "phase_d_pilot.py": DP.sha256_file(ROOT / "experiments" / "phase_d_pilot.py"),
            "phase_d_followup.py": DP.sha256_file(ROOT / "experiments" / "phase_d_followup.py"),
        },
    }
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== Targeted Follow-Up Phase D (seeds={list(seeds)}) ===")
    print(f"contract_sha256={contract_sha}")
    print(f"sci_sha256={sci_sha}")
    print(f"D2_VERDICT={verdict['D2_VERDICT']} | D4_VERDICT={verdict['D4_VERDICT']} | bit_exact={bit_exact}")
    print(f"bars={verdict['bars']}")
    print(f"summary={verdict['summary']}")
    print(f"wall={wall_s:.2f}s | agg_worker_cpu={agg_worker_cpu_s:.2f}s | max_worker_rss={max_worker_rss} MiB")


if __name__ == "__main__":
    main()
