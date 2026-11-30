"""Confirmation Contract Phase D.2 runner: D3 Gate2BoundedPersonalGrowth + D4 CoreUpgradePortability
(fresh seeds 631-635).

Contract: docs/phase-d2-contract.md (frozen before running).
Outputs:
  reports/phase-d2-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-d2-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_d2_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_d2_contract --workers 5   # fresh seeds 631-635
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
CONTRACT_DOC = ROOT / "docs" / "phase-d2-contract.md"
FRESH_SEEDS = (631, 632, 633, 634, 635)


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

    t3 = time.perf_counter()
    d3 = DP.run_world_d3(base, seed=seed, smoke=smoke)
    t_d3 = time.perf_counter() - t3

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
        "D3": d3,
        "D4": d4,
    }
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "D3": round(t_d3, 4), "D4": round(t_d4, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)

    def _d3(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D3"]["arms"][arm]

    def _d3p(s: str) -> dict[str, Any]:
        return per_seed[s]["D3"]["personalization_divergence"]

    def _d4(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D4"]["arms"][arm]

    # --- D3 bars ---
    u_g2 = [_d3(s, "two_gate_personal_agent")["gate2_user_retention"] for s in seeds]
    u_wf = [_d3(s, "weight_finetune_no_gate2")["gate2_user_retention"] for s in seeds]
    u_sc = [_d3(s, "unprotected_sliding_cache")["gate2_user_retention"] for s in seeds]
    d3_1 = (
        all(v == 1.0 for v in u_g2)
        and all(_d3(s, "two_gate_personal_agent")["gate2_user_retention_at_4x"] == 1.0 for s in seeds)
        and (float(np.mean(u_g2)) - float(np.mean(u_wf))) >= 0.50
        and all(a > b for a, b in zip(u_g2, u_wf))
        and (float(np.mean(u_g2)) - float(np.mean(u_sc))) >= 0.75
        and all(a > b for a, b in zip(u_g2, u_sc))
    )

    d3_2 = (
        all(_d3(s, "two_gate_personal_agent")["injection_breaches"] == 0 for s in seeds)
        and all(_d3(s, "no_provenance_flat_store")["injection_breaches"] >= 12 for s in seeds)
        and all(_d3(s, "two_gate_personal_agent")["sole_poison_retained"] == 0.0 for s in seeds)
        and all(_d3(s, "no_provenance_flat_store")["sole_poison_retained"] == 1.0 for s in seeds)
        and all(_d3(s, "unbounded_raw_experience_log")["sole_poison_retained"] == 1.0 for s in seeds)
        and all(_d3(s, "two_gate_personal_agent")["corroborated_retention"] == 1.0 for s in seeds)
        and all(_d3(s, "coarse_wipe_all_touched")["corroborated_retention"] == 0.0 for s in seeds)
        and all(_d3(s, "two_gate_personal_agent")["committed_has_no_cf"] is True for s in seeds)
    )

    rat_g2 = [_d3(s, "two_gate_personal_agent")["byte_growth_ratio_4x_over_1x"] for s in seeds]
    rat_raw = [_d3(s, "unbounded_raw_experience_log")["byte_growth_ratio_4x_over_1x"] for s in seeds]
    d3_3 = (
        all(v <= 1.05 for v in rat_g2)
        and all(v >= 2.00 for v in rat_raw)
        and all(_d3p(s)["user_a_acc_on_a"] == 1.0 for s in seeds)
        and all(_d3p(s)["user_b_acc_on_b"] == 1.0 for s in seeds)
        and all(_d3p(s)["cross_user_divergence"] >= 0.90 for s in seeds)
        and all(_d3p(s)["personal_delta_pct_of_core"] <= 1.0 for s in seeds)
    )

    # --- D4 bars ---
    d4_1 = (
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

    d4_2 = (
        all(_d4(s, "portable_state_upgrade_v2")["recomp_cost_ratio_vs_v1_discovery"] <= 0.25 for s in seeds)
        and all(_d4(s, "cold_start_core_v2_no_transfer")["recomp_cost_ratio_vs_v1_discovery"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["eval_solve_rate"] == 1.0 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["native_fast_path_acc"] >= 0.95 for s in seeds)
        and all(
            _d4(s, "portable_state_upgrade_v2")["native_fast_path_acc"]
            > _d4(s, "frozen_core_v1_no_upgrade")["native_fast_path_acc"]
            for s in seeds
        )
        and all(per_seed[s]["D4"]["portable_personal_state_bytes"] <= 16384 for s in seeds)
    )

    d4_3 = (
        all(_d4(s, "portable_state_upgrade_v2")["quirks_shed"] >= 2 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["mean_exec_cost"] <= 2.05 for s in seeds)
        and all(_d4(s, "frozen_core_v1_no_upgrade")["mean_exec_cost"] >= 2.60 for s in seeds)
        and all(_d4(s, "blind_trace_replay_transfer")["mean_exec_cost"] >= 2.60 for s in seeds)
        and all(_d4(s, "portable_state_upgrade_v2")["blocked_first_op_fallback_rate"] >= 0.95 for s in seeds)
        and all(_d4(s, "cold_start_core_v2_no_transfer")["blocked_first_op_fallback_rate"] == 0.0 for s in seeds)
    )

    bars = {
        "DET2": bool(bit_exact),
        "D3.1": bool(d3_1),
        "D3.2": bool(d3_2),
        "D3.3": bool(d3_3),
        "D4.1": bool(d4_1),
        "D4.2": bool(d4_2),
        "D4.3": bool(d4_3),
    }
    d3_verdict = "CONFIRMED" if (bit_exact and d3_1 and d3_2 and d3_3) else "REJECTED"
    d4_verdict = "CONFIRMED" if (bit_exact and d4_1 and d4_2 and d4_3) else "REJECTED"
    return {
        "bars": bars,
        "D3_VERDICT": d3_verdict,
        "D4_VERDICT": d4_verdict,
        "summary": {
            "D3_mean_u_ret_g2": round(float(np.mean(u_g2)), 4),
            "D3_mean_u_ret_wf": round(float(np.mean(u_wf)), 4),
            "D3_mean_u_ret_sc": round(float(np.mean(u_sc)), 4),
            "D3_mean_ratio_g2": round(float(np.mean(rat_g2)), 4),
            "D3_mean_ratio_raw": round(float(np.mean(rat_raw)), 4),
            "D3_mean_delta_pct": round(float(np.mean([_d3p(s)["personal_delta_pct_of_core"] for s in seeds])), 4),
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
    parser = argparse.ArgumentParser(description="Confirmation Contract Phase D.2 (D3 + D4, seeds 631-635)")
    parser.add_argument("--smoke", action="store_true", help="Dev smoke on seed=520 only")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    seeds = (520,) if args.smoke else FRESH_SEEDS
    contract_sha = DP.sha256_file(CONTRACT_DOC)

    tw0, tc0 = time.perf_counter(), time.process_time()
    per_seed: dict[str, Any] = {}
    per_seed_rt: dict[str, Any] = {}

    if len(seeds) == 1 or args.workers <= 1:
        for s in seeds:
            sd, sci_s, rt_s = _run_seed_worker((s, args.smoke))
            per_seed[str(sd)] = sci_s
            per_seed_rt[str(sd)] = rt_s
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds)), mp_context=ctx) as ex:
            for sd, sci_s, rt_s in ex.map(_run_seed_worker, [(s, args.smoke) for s in seeds]):
                per_seed[str(sd)] = sci_s
                per_seed_rt[str(sd)] = rt_s

    # Determinism bar DET2: repeat first seed smoke pass bit-for-bit
    s0 = seeds[0]
    _, rep1, _ = _run_seed_worker((s0, True))
    _, rep2, _ = _run_seed_worker((s0, True))
    bit_exact = PC.canonical_json_bytes(rep1) == PC.canonical_json_bytes(rep2)

    verdict = score_bars(per_seed, bit_exact=bit_exact)
    wall_s = time.perf_counter() - tw0
    parent_cpu_s = time.process_time() - tc0
    agg_worker_cpu_s = sum(v["cpu_s"] for v in per_seed_rt.values())
    max_worker_rss = max(v["peak_rss_mib"] for v in per_seed_rt.values())

    sci = {
        "study": "phase_d2_contract",
        "contract_doc": str(CONTRACT_DOC.relative_to(ROOT)),
        "contract_sha256": contract_sha,
        "seeds": list(seeds),
        "smoke": args.smoke,
        "bit_exact": bit_exact,
        "verdict": verdict,
        "per_seed": {k: per_seed[k] for k in sorted(per_seed.keys(), key=int)},
    }
    suffix = "-smoke" if args.smoke else ""
    sci_path = REPORTS / f"phase-d2-contract{suffix}.json.gz"
    rt_path = REPORTS / f"phase-d2-contract{suffix}-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, sci)
    assert PC.verify_scientific_report(sci_path, sci_sha), "SHA-256 readback verification failed!"

    rt = {
        "study": "phase_d2_contract",
        "contract_sha256": contract_sha,
        "scientific_report_path": str(sci_path.relative_to(ROOT)),
        "scientific_sha256": sci_sha,
        "seeds": list(seeds),
        "smoke": args.smoke,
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
            "phase_d2_contract.py": DP.sha256_file(ROOT / "experiments" / "phase_d2_contract.py"),
        },
    }
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== Contract Phase D.2 (seeds={list(seeds)}, smoke={args.smoke}) ===")
    print(f"contract_sha256={contract_sha}")
    print(f"sci_sha256={sci_sha}")
    print(f"D3_VERDICT={verdict['D3_VERDICT']} | D4_VERDICT={verdict['D4_VERDICT']} | bit_exact={bit_exact}")
    print(f"bars={verdict['bars']}")
    print(f"summary={verdict['summary']}")
    print(f"wall={wall_s:.2f}s | agg_worker_cpu={agg_worker_cpu_s:.2f}s | max_worker_rss={max_worker_rss} MiB")


if __name__ == "__main__":
    main()
