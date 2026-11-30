"""Confirmation Contract Phase D.1 runner: D1 Gate1SkillCompilation + D2 VariationSkillSynthesis
(fresh seeds 626-630).

Contract: docs/phase-d1-contract.md (frozen before running).
Outputs:
  reports/phase-d1-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-d1-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_d1_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_d1_contract --workers 5   # fresh seeds 626-630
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
CONTRACT_DOC = ROOT / "docs" / "phase-d1-contract.md"
FRESH_SEEDS = (626, 627, 628, 629, 630)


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

    t1 = time.perf_counter()
    d1 = DP.run_world_d1(base, seed=seed, smoke=smoke)
    t_d1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    d2 = DP.run_world_d2(base, seed=seed, smoke=smoke)
    t_d2 = time.perf_counter() - t2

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
        "D1": d1,
        "D2": d2,
    }
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "D1": round(t_d1, 4), "D2": round(t_d2, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)

    def _d1(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D1"]["arms"][arm]

    def _d2(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["D2"]["arms"][arm]

    # --- D1 bars ---
    spd_g1 = [_d1(s, "two_gate_utility_compiled")["recurring_speedup_vs_base"] for s in seeds]
    d1_1 = (
        all(_d1(s, "two_gate_utility_compiled")["recurring_eval_solve_rate"] == 1.0 for s in seeds)
        and float(np.mean(spd_g1)) >= 10.0
        and all(v >= 6.0 for v in spd_g1)
        and all((_d1(s, "two_gate_utility_compiled")["native_fast_path_acc"] or 0.0) >= 0.95 for s in seeds)
        and all(
            _d1(s, "two_gate_utility_compiled")["recurring_eval_mean_expansions"]
            < _d1(s, "no_compilation_base_planner")["recurring_eval_mean_expansions"]
            for s in seeds
        )
        and all(
            _d1(s, "two_gate_utility_compiled")["recurring_eval_mean_expansions"]
            < _d1(s, "unbounded_episodic_cache")["recurring_eval_mean_expansions"]
            for s in seeds
        )
    )

    naive_blow = [_d1(s, "naive_compile_all_macros")["unrelated_blowup_ratio_vs_base"] for s in seeds]
    freq_blow = [_d1(s, "frequency_only_no_utility_gate")["unrelated_blowup_ratio_vs_base"] for s in seeds]
    d1_2 = (
        all(_d1(s, "two_gate_utility_compiled")["unrelated_eval_solve_rate"] == 1.0 for s in seeds)
        and all(_d1(s, "two_gate_utility_compiled")["unrelated_blowup_ratio_vs_base"] <= 1.02 for s in seeds)
        and float(np.mean(naive_blow)) >= 2.50
        and all(v >= 2.00 for v in naive_blow)
        and float(np.mean(freq_blow)) >= 1.50
        and all(v > 1.15 for v in freq_blow)
    )

    d1_3 = (
        all(_d1(s, "two_gate_utility_compiled")["oneoff_promotions"] == 0 for s in seeds)
        and all(_d1(s, "naive_compile_all_macros")["oneoff_promotions"] >= 5 for s in seeds)
        and all(_d1(s, "two_gate_utility_compiled")["compiled_skill_count"] == 3 for s in seeds)
        and all(_d1(s, "two_gate_utility_compiled")["persistent_skill_bytes"] <= 1024 for s in seeds)
        and all(
            _d1(s, "two_gate_utility_compiled")["persistent_skill_bytes"]
            < 0.25 * _d1(s, "unbounded_episodic_cache")["persistent_skill_bytes"]
            for s in seeds
        )
    )

    # --- D2 bars ---
    multi_var = [_d2(s, "variation_generator_skill")["compositional_multiblock_solve_rate"] for s in seeds]
    multi_lut = [_d2(s, "lookup_table_variant_cache")["compositional_multiblock_solve_rate"] for s in seeds]
    d2_1 = (
        all(_d2(s, "variation_generator_skill")["single_block_solve_rate"] >= 0.95 for s in seeds)
        and all(v >= 0.95 for v in multi_var)
        and all(_d2(s, "repetition_only_rigid_macro")["single_block_solve_rate"] <= 0.05 for s in seeds)
        and all(_d2(s, "repetition_only_rigid_macro")["compositional_multiblock_solve_rate"] <= 0.05 for s in seeds)
        and (float(np.mean(multi_var)) - float(np.mean(multi_lut))) >= 0.85
        and all(a > b for a, b in zip(multi_var, multi_lut))
    )

    far_var = [_d2(s, "variation_generator_skill")["boundary_false_accept_rate"] for s in seeds]
    far_nai = [_d2(s, "naive_unverified_substitution")["boundary_false_accept_rate"] for s in seeds]
    d2_2 = (
        all(_d2(s, "variation_generator_skill")["boundary_acc"] >= 0.95 for s in seeds)
        and all(v <= 0.02 for v in far_var)
        and all(_d2(s, "variation_generator_skill")["boundary_auroc"] >= 0.98 for s in seeds)
        and all(_d2(s, "variation_generator_skill")["unsafe_external_fails"] == 0 for s in seeds)
        and (float(np.mean(far_nai)) - float(np.mean(far_var))) >= 0.25
        and all(b > a for a, b in zip(far_var, far_nai))
        and all(
            _d2(s, "naive_unverified_substitution")["unsafe_external_fails"]
            > _d2(s, "variation_generator_skill")["unsafe_external_fails"]
            for s in seeds
        )
    )

    d2_3 = (
        all(_d2(s, "variation_generator_skill")["committed_has_no_cf"] is True for s in seeds)
        and all(
            _d2(s, "variation_generator_skill")["representation_bytes"]
            <= 0.45 * _d2(s, "lookup_table_variant_cache")["representation_bytes"]
            for s in seeds
        )
    )

    bars = {
        "DET1": bool(bit_exact),
        "D1.1": bool(d1_1),
        "D1.2": bool(d1_2),
        "D1.3": bool(d1_3),
        "D2.1": bool(d2_1),
        "D2.2": bool(d2_2),
        "D2.3": bool(d2_3),
    }
    d1_verdict = "CONFIRMED" if (bit_exact and d1_1 and d1_2 and d1_3) else "REJECTED"
    d2_verdict = "CONFIRMED" if (bit_exact and d2_1 and d2_2 and d2_3) else "REJECTED"
    return {
        "bars": bars,
        "D1_VERDICT": d1_verdict,
        "D2_VERDICT": d2_verdict,
        "summary": {
            "D1_mean_recurring_speedup": round(float(np.mean(spd_g1)), 3),
            "D1_mean_unrelated_blowup_g1": round(
                float(np.mean([_d1(s, "two_gate_utility_compiled")["unrelated_blowup_ratio_vs_base"] for s in seeds])), 4
            ),
            "D1_mean_unrelated_blowup_naive": round(float(np.mean(naive_blow)), 3),
            "D1_mean_unrelated_blowup_freq": round(float(np.mean(freq_blow)), 3),
            "D1_mean_fast_acc": round(
                float(np.mean([_d1(s, "two_gate_utility_compiled")["native_fast_path_acc"] for s in seeds])), 4
            ),
            "D2_mean_single": round(
                float(np.mean([_d2(s, "variation_generator_skill")["single_block_solve_rate"] for s in seeds])), 4
            ),
            "D2_mean_multi_var": round(float(np.mean(multi_var)), 4),
            "D2_mean_multi_lut": round(float(np.mean(multi_lut)), 4),
            "D2_mean_bnd_acc": round(
                float(np.mean([_d2(s, "variation_generator_skill")["boundary_acc"] for s in seeds])), 4
            ),
            "D2_mean_far_var": round(float(np.mean(far_var)), 4),
            "D2_mean_far_naive": round(float(np.mean(far_nai)), 4),
            "D2_mean_bytes_var": round(
                float(np.mean([_d2(s, "variation_generator_skill")["representation_bytes"] for s in seeds])), 1
            ),
            "D2_mean_bytes_lut": round(
                float(np.mean([_d2(s, "lookup_table_variant_cache")["representation_bytes"] for s in seeds])), 1
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Confirmation Contract Phase D.1 (D1 + D2, seeds 626-630)")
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

    # Determinism bar DET1: repeat first seed smoke pass bit-for-bit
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
        "study": "phase_d1_contract",
        "contract_doc": str(CONTRACT_DOC.relative_to(ROOT)),
        "contract_sha256": contract_sha,
        "seeds": list(seeds),
        "smoke": args.smoke,
        "bit_exact": bit_exact,
        "verdict": verdict,
        "per_seed": {k: per_seed[k] for k in sorted(per_seed.keys(), key=int)},
    }
    suffix = "-smoke" if args.smoke else ""
    sci_path = REPORTS / f"phase-d1-contract{suffix}.json.gz"
    rt_path = REPORTS / f"phase-d1-contract{suffix}-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, sci)
    assert PC.verify_scientific_report(sci_path, sci_sha), "SHA-256 readback verification failed!"

    rt = {
        "study": "phase_d1_contract",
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
            "phase_d1_contract.py": DP.sha256_file(ROOT / "experiments" / "phase_d1_contract.py"),
        },
    }
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== Contract Phase D.1 (seeds={list(seeds)}, smoke={args.smoke}) ===")
    print(f"contract_sha256={contract_sha}")
    print(f"sci_sha256={sci_sha}")
    print(f"D1_VERDICT={verdict['D1_VERDICT']} | D2_VERDICT={verdict['D2_VERDICT']} | bit_exact={bit_exact}")
    print(f"bars={verdict['bars']}")
    print(f"summary={verdict['summary']}")
    print(f"wall={wall_s:.2f}s | agg_worker_cpu={agg_worker_cpu_s:.2f}s | max_worker_rss={max_worker_rss} MiB")


if __name__ == "__main__":
    main()
