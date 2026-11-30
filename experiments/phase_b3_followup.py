"""Targeted Phase B.2 follow-up runner: B3 CUSUM-UCB fix (cusum_h=2.3, ucb_c=0.03) on fresh seeds 606-610.

Contract: docs/phase-b3-followup.md (frozen before running).
Outputs:
  reports/phase-b3-followup.json.gz
  reports/phase-b3-followup-runtime.json
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments import phase_b_pilot as P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-b3-followup.md"
FRESH_SEEDS = (606, 607, 608, 609, 610)
CUSUM_H = 2.3
UCB_C = 0.03


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    base = P.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    b3 = P.run_world_b3(base, seed=seed, smoke=smoke, cusum_h=CUSUM_H, ucb_c=UCB_C)
    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = P.strip_timings({"seed": seed, "B3": b3})
    rt = {"seed": seed, "wall_s": round(wall_s, 3), "cpu_s": round(cpu_s, 3), "peak_rss_mib": rss_mib}
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    n_s = len(seeds)

    spec_c = [per_seed[s]["B3"]["specialist_domain_routing"]["contextual_beta_cusum"]["mean_cost"] for s in seeds]
    spec_g = [per_seed[s]["B3"]["specialist_domain_routing"]["global_trust_only"]["mean_cost"] for s in seeds]
    spec_s = [per_seed[s]["B3"]["specialist_domain_routing"]["always_slow_safe"]["mean_cost"] for s in seeds]
    fb3_1 = (
        all(per_seed[s]["B3"]["mitmoe_composite_discovered"] for s in seeds)
        and all(v <= 1.60 for v in spec_c)
        and all(a < b for a, b in zip(spec_c, spec_g))
        and (float(np.mean(spec_g)) - float(np.mean(spec_c))) >= 0.30
        and all((s_v - c_v) >= 2.00 for c_v, s_v in zip(spec_c, spec_s))
    )

    n80_c_cost = [per_seed[s]["B3"]["stationary_noisy80_retention"]["contextual_beta_cusum"]["mean_cost"] for s in seeds]
    n80_c_use = [per_seed[s]["B3"]["stationary_noisy80_retention"]["contextual_beta_cusum"]["noisy80_usage_frac"] for s in seeds]
    n80_cl_cost = [per_seed[s]["B3"]["stationary_noisy80_retention"]["asymmetric_cliff_trust"]["mean_cost"] for s in seeds]
    n80_safe = [per_seed[s]["B3"]["stationary_noisy80_retention"]["always_slow_safe"]["mean_cost"] for s in seeds]
    fb3_2 = (
        float(np.mean(n80_c_use)) >= 0.80
        and float(np.mean(n80_c_cost)) <= 2.35
        and (float(np.mean(n80_cl_cost)) - float(np.mean(n80_c_cost))) >= 0.25
        and sum(a < b for a, b in zip(n80_c_cost, n80_cl_cost)) >= max(1, n_s - 1)
        and all(a < b for a, b in zip(n80_c_cost, n80_safe))
    )

    sr_c_cost = [per_seed[s]["B3"]["abrupt_staleness_reversible"]["contextual_beta_cusum"]["mean_cost"] for s in seeds]
    sr_c_st = [per_seed[s]["B3"]["abrupt_staleness_reversible"]["contextual_beta_cusum"]["post_shift_stale_frac"] for s in seeds]
    sr_stat_cost = [per_seed[s]["B3"]["abrupt_staleness_reversible"]["stationary_beta_ucb"]["mean_cost"] for s in seeds]
    sr_sw_st = [per_seed[s]["B3"]["abrupt_staleness_reversible"]["sliding_window_ucb"]["post_shift_stale_frac"] for s in seeds]
    sr_safe = [per_seed[s]["B3"]["abrupt_staleness_reversible"]["always_slow_safe"]["mean_cost"] for s in seeds]
    fb3_3 = (
        float(np.mean(sr_c_st)) <= 0.20
        and float(np.mean(sr_c_cost)) <= 2.75
        and all(a < b for a, b in zip(sr_c_cost, sr_stat_cost))
        and (float(np.mean(sr_stat_cost)) - float(np.mean(sr_c_cost))) >= 0.40
        and all(a < b for a, b in zip(sr_c_cost, sr_safe))
        and float(np.mean(sr_c_st)) < float(np.mean(sr_sw_st))
        and sum(a <= b for a, b in zip(sr_c_st, sr_sw_st)) >= max(1, n_s - 1)
    )

    hs_c_cost = [per_seed[s]["B3"]["abrupt_staleness_high_stakes"]["contextual_beta_cusum"]["mean_cost"] for s in seeds]
    hs_c_fail = [per_seed[s]["B3"]["abrupt_staleness_high_stakes"]["contextual_beta_cusum"]["high_stakes_failures"] for s in seeds]
    hs_stat_cost = [per_seed[s]["B3"]["abrupt_staleness_high_stakes"]["stationary_beta_ucb"]["mean_cost"] for s in seeds]
    hs_stat_fail = [per_seed[s]["B3"]["abrupt_staleness_high_stakes"]["stationary_beta_ucb"]["high_stakes_failures"] for s in seeds]
    fb3_4 = (
        all(per_seed[s]["B3"]["clean_stationary_negative_control"]["cusum_reversible"]["spot_check_frac"] == 0.0 for s in seeds)
        and all(per_seed[s]["B3"]["clean_stationary_negative_control"]["blind_periodic_reversible"]["spot_check_frac"] >= 0.05 for s in seeds)
        and all(per_seed[s]["B3"]["clean_stationary_negative_control"]["cusum_high_stakes"]["spot_check_frac"] <= 0.10 for s in seeds)
        and all(per_seed[s]["B3"]["clean_stationary_negative_control"]["cusum_high_stakes"]["cusum_resets"] == 0 for s in seeds)
        and all(per_seed[s]["B3"]["abrupt_staleness_high_stakes"]["contextual_beta_cusum"]["disputed_resolved"] >= 1 for s in seeds)
        and float(np.mean(hs_c_cost)) < float(np.mean(hs_stat_cost))
        and float(np.mean(hs_c_fail)) < float(np.mean(hs_stat_fail))
        and sum(a < b for a, b in zip(hs_c_cost, hs_stat_cost)) >= max(1, n_s - 1)
        and sum(a < b for a, b in zip(hs_c_fail, hs_stat_fail)) >= max(1, n_s - 1)
    )

    bars = {"F-B3.1": fb3_1, "F-B3.2": fb3_2, "F-B3.3": fb3_3, "F-B3.4": fb3_4}
    return {
        "D1_bit_exact": bit_exact,
        "B3_bars": bars,
        "B3_VERDICT": "CONFIRMED" if (bit_exact and all(bars.values())) else "REJECTED",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    contract_sha = P.sha256_file(CONTRACT_DOC)
    t0, c0 = time.perf_counter(), time.process_time()
    ctx = multiprocessing.get_context("spawn")
    per_seed: dict[str, Any] = {}
    worker_rt: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(FRESH_SEEDS)), mp_context=ctx) as ex:
        for seed, sci, rt in ex.map(_run_seed_worker, [(s, False) for s in FRESH_SEEDS]):
            per_seed[str(seed)] = sci
            worker_rt[str(seed)] = rt

    _, c1, rt_c1 = _run_seed_worker((FRESH_SEEDS[0], True))
    _, c2, rt_c2 = _run_seed_worker((FRESH_SEEDS[0], True))
    h1 = hashlib.sha256(json.dumps(c1, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    h2 = hashlib.sha256(json.dumps(c2, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    bit_exact = (h1 == h2)
    assert bit_exact, "D1 Determinism failure on Phase B.3 follow-up!"

    wall_s = time.perf_counter() - t0
    agg_worker_cpu_s = sum(v["cpu_s"] for v in worker_rt.values()) + rt_c1["cpu_s"] + rt_c2["cpu_s"]
    max_worker_rss_mib = max([v["peak_rss_mib"] for v in worker_rt.values()] + [rt_c1["peak_rss_mib"], rt_c2["peak_rss_mib"]])

    verdicts = score_bars(per_seed, bit_exact)
    sci_out = {
        "contract": "Phase B.2 Follow-Up (B3 CUSUM-UCB)",
        "seeds": list(FRESH_SEEDS),
        "params": {"cusum_h": CUSUM_H, "ucb_c": UCB_C},
        "verdicts": verdicts,
        "per_seed": per_seed,
    }
    sci_bytes = (json.dumps(sci_out, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "phase-b3-followup.json.gz").write_bytes(gzip.compress(sci_bytes, mtime=0))
    runtime = {
        "script": "experiments/phase_b3_followup.py",
        "command": " ".join(sys.argv),
        "git": P.git_info(),
        "hashes": {
            "frozen_contract_sha256": contract_sha,
            "phase_b_core_sha256": P.sha256_file(ROOT / "experiments" / "phase_b_core.py"),
            "phase_b3_followup_py_sha256": P.sha256_file(ROOT / "experiments" / "phase_b3_followup.py"),
            "scientific_json_sha256": sci_sha,
        },
        "seeds": list(FRESH_SEEDS),
        "bit_exact": bit_exact,
        "workers": min(args.workers, len(FRESH_SEEDS)),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu_threads_per_worker": 1,
            "blas_threads": {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "timing_s": {
            "wall_s": round(wall_s, 3),
            "parent_cpu_s": round(time.process_time() - c0, 3),
            "aggregate_worker_cpu_s": round(agg_worker_cpu_s, 3),
            "per_seed": worker_rt,
        },
        "max_worker_peak_rss_mib": max_worker_rss_mib,
        "peak_rss_unit": "MiB (Linux ru_maxrss / 1024)",
    }
    (REPORTS / "phase-b3-followup-runtime.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[phase_b3_followup] done | bit_exact={bit_exact} | wall={wall_s:.2f}s | worker_cpu={agg_worker_cpu_s:.2f}s | max_rss={max_worker_rss_mib} MiB")
    print(f"  verdicts: {verdicts}")


if __name__ == "__main__":
    main()
