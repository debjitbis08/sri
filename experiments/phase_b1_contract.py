"""Confirmation Contract Phase B.1 runner: B1 UndocToolBank + B2 VolatileOffload (fresh seeds 596-600).

Contract: docs/phase-b1-contract.md (frozen before running).
Outputs:
  reports/phase-b1-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-b1-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_b1_contract --smoke
  .venv/bin/python -m experiments.phase_b1_contract --workers 5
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
CONTRACT_DOC = ROOT / "docs" / "phase-b1-contract.md"
FRESH_SEEDS = (596, 597, 598, 599, 600)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    base = P.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    b1 = P.run_world_b1(base, seed=seed, smoke=smoke)
    b2 = P.run_world_b2(base, seed=seed, smoke=smoke)
    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = P.strip_timings({
        "seed": seed,
        "base_world": {
            "n_ent": base["n"],
            "n_clusters": base["n_clusters"],
            "cluster_purity": round(base["cluster_purity"], 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
        },
        "B1": b1,
        "B2": b2,
    })
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 3),
        "cpu_s": round(cpu_s, 3),
        "peak_rss_mib": rss_mib,
        "B1_timing_s": b1["timing_s"],
        "B2_timing_s": b2["timing_s"],
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    n_s = len(seeds)

    # --- B1 bars ---
    b1_1_ok = (
        all(per_seed[s]["B1"]["discovery"]["arity_acc"] == 1.0 for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["broken_detected"] for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["broken_false_stateful"] == 0 for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["post_park_broken_calls"] == 0 for s in seeds)
        and float(np.mean([per_seed[s]["B1"]["discovery"]["broken_probe_frac"] for s in seeds])) <= 0.08
        and all(per_seed[s]["B1"]["discovery"]["stateful_pair_detected"] for s in seeds)
        and all(not per_seed[s]["B1"]["discovery"]["stateless_ablation_found_stateful"] for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["idemp_detected"] for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["inverse_pair_detected"] for s in seeds)
    )

    c3_vals = [per_seed[s]["B1"]["discovery"]["cold_start_3val_valid_allow"] for s in seeds]
    ch_vals = [per_seed[s]["B1"]["discovery"]["cold_start_hard_valid_allow"] for s in seeds]
    b1_2_ok = (
        all(per_seed[s]["base_world"]["cluster_purity"] >= 0.95 for s in seeds)
        and all(per_seed[s]["B1"]["discovery"]["t3_mask_acc"] >= 0.95 for s in seeds)
        and all(v == 1.0 for v in c3_vals)
        and all(a >= b for a, b in zip(c3_vals, ch_vals))
        and (float(np.mean(c3_vals)) - float(np.mean(ch_vals))) >= 0.25
    )

    alg_unary = ("T0_idemp_clamp", "T1_enc", "T2_dec", "T3_typed_op")
    b1_3_ok = (
        all(
            per_seed[s]["B1"]["unary_shadow_compilation"][t]["promoted_compiled"]
            and per_seed[s]["B1"]["unary_shadow_compilation"][t]["heldout_acc"] >= 0.95
            for s in seeds for t in alg_unary
        )
        and all(
            (not per_seed[s]["B1"]["unary_shadow_compilation"]["T9_random_lookup"]["promoted_compiled"])
            and per_seed[s]["B1"]["unary_shadow_compilation"]["T9_random_lookup"]["final_kind"] == "external_query_op"
            and per_seed[s]["B1"]["unary_shadow_compilation"]["T9_random_lookup"]["heldout_acc"] <= 0.05
            for s in seeds
        )
    )

    t4_64_c = [per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"]["64"]["basis_curried_acc"] for s in seeds]
    t4_64_p = [per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"]["64"]["bilinear_pair_acc"] for s in seeds]
    t4_max_k = max(per_seed[seeds[0]]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"].keys(), key=int)
    t4_sym = [per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"][t4_max_k]["sym_sum_acc"] for s in seeds]
    t4_c_bytes = [per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"]["64"]["basis_curried_bytes"] for s in seeds]
    t4_p_bytes = [per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["sweep"]["64"]["bilinear_pair_bytes"] for s in seeds]

    t5_max_k = max(per_seed[seeds[0]]["B1"]["binary_shadow_compilation"]["T5_bin_dihedral"]["sweep"].keys(), key=int)
    t5_p = [per_seed[s]["B1"]["binary_shadow_compilation"]["T5_bin_dihedral"]["sweep"][t5_max_k]["bilinear_pair_acc"] for s in seeds]
    t5_c = [per_seed[s]["B1"]["binary_shadow_compilation"]["T5_bin_dihedral"]["sweep"][t5_max_k]["basis_curried_acc"] for s in seeds]
    t5_sym = [per_seed[s]["B1"]["binary_shadow_compilation"]["T5_bin_dihedral"]["sweep"][t5_max_k]["sym_sum_acc"] for s in seeds]
    t5_tab = [per_seed[s]["B1"]["binary_shadow_compilation"]["T5_bin_dihedral"]["sweep"][t5_max_k]["tabular_unseen_acc"] for s in seeds]

    b1_4_ok = (
        all(v >= 0.95 for v in t4_64_c)
        and all(cb <= 32768 and (pb / cb) >= 15.0 for cb, pb in zip(t4_c_bytes, t4_p_bytes))
        and all(a > b for a, b in zip(t4_64_c, t4_64_p))
        and (float(np.mean(t4_64_c)) - float(np.mean(t4_64_p))) >= 0.50
        and (float(np.mean(t4_64_c)) - float(np.mean(t4_sym))) >= 0.70
        and all(per_seed[s]["B1"]["binary_shadow_compilation"]["T4_bin_aligned"]["compiled_model_type"] == "basis_curried" for s in seeds)
        and float(np.mean(t5_p)) >= 0.90
        and sum(v >= 0.90 for v in t5_p) >= max(1, n_s - 1)
        and all(c <= 0.10 and sy <= 0.40 and tb == 0.0 and (p - max(c, sy, tb)) >= 0.50 for p, c, sy, tb in zip(t5_p, t5_c, t5_sym, t5_tab))
    )

    fa = [per_seed[s]["B1"]["composition_arms"]["full_agent"]["solve_rate"] for s in seeds]
    b1_5_ok = (
        float(np.mean(fa)) >= 0.95
        and all(v >= 0.90 for v in fa)
        and all(per_seed[s]["B1"]["composition_arms"]["full_agent"]["ill_typed_children_generated"] == 0 for s in seeds)
        and all(per_seed[s]["B1"]["composition_arms"]["untyped_tool_planner"]["ill_typed_children_generated"] >= 20 for s in seeds)
        and all(per_seed[s]["B1"]["composition_arms"]["stateless_tool_model"]["solve_rate"] <= 0.70 for s in seeds)
        and all(per_seed[s]["B1"]["composition_arms"]["hard_mask_cold_start"]["solve_rate"] <= 0.15 for s in seeds)
        and all(per_seed[s]["B1"]["composition_arms"]["tabular_memorize_tool"]["solve_rate"] <= 0.10 for s in seeds)
        and all(per_seed[s]["B1"]["composition_arms"]["random_tool_probe"]["solve_rate"] <= 0.20 for s in seeds)
    )

    # --- B2 bars ---
    b2_1_ok = (
        all(per_seed[s]["B2"]["flat_growth_delta_bytes"] == 0 for s in seeds)
        and all(
            (per_seed[s]["B2"]["scaling_64x"]["16384"]["memorize_persist_bytes"]
             - per_seed[s]["B2"]["scaling_64x"]["256"]["memorize_persist_bytes"]) >= 250000
            for s in seeds
        )
    )

    scales = ("256", "1024", "4096", "16384")
    b2_2_ok = (
        all(
            per_seed[s]["B2"]["scaling_64x"][m]["pks_agent_solve"] >= 0.98
            and per_seed[s]["B2"]["scaling_64x"][m]["pks_agent_post_mut"] >= 0.98
            for s in seeds for m in scales
        )
        and all(per_seed[s]["B2"]["arms_at_m4096"]["internal_memory_only"]["solve_overall"] <= 0.05 for s in seeds)
        and all(per_seed[s]["B2"]["arms_at_m4096"]["memorize_into_store"]["solve_post_mut"] <= 0.05 for s in seeds)
    )

    b2_3_ok = (
        all(per_seed[s]["B2"]["arms_at_m4096"]["pks_offload_agent"]["solve_overall"] >= 0.98 for s in seeds)
        and all(per_seed[s]["B2"]["arms_at_m4096"]["blind_planner_no_know_goal"]["solve_overall"] == 0.0 for s in seeds)
        and all(
            per_seed[s]["B2"]["arms_at_m4096"]["env_only_tt_key"]["solve_overall"] == 0.0
            and per_seed[s]["B2"]["arms_at_m4096"]["env_only_tt_key"]["tt_pruned_self_loops"] > 0
            for s in seeds
        )
    )

    b2_4_ok = (
        all(
            per_seed[s]["B2"]["arms_at_m4096"]["pks_offload_agent"]["missing_unsat_clean"] == 1.0
            and per_seed[s]["B2"]["arms_at_m4096"]["pks_offload_agent"]["unseen_nearest_snaps"] == 0
            and per_seed[s]["B2"]["arms_at_m4096"]["pks_offload_agent"]["unseen_abstain_clean"] > 0
            for s in seeds
        )
        and all(
            per_seed[s]["B2"]["arms_at_m4096"]["closed_set_nearest_snap"]["solve_overall"] <= 0.10
            and per_seed[s]["B2"]["arms_at_m4096"]["closed_set_nearest_snap"]["missing_unsat_clean"] <= 0.10
            and per_seed[s]["B2"]["arms_at_m4096"]["closed_set_nearest_snap"]["unseen_nearest_snaps"] > 0
            for s in seeds
        )
        and all(
            per_seed[s]["B2"]["frozen_docking_check"]["acc"] >= 0.95
            and per_seed[s]["B2"]["frozen_docking_check"]["core_drift"] == 0.0
            for s in seeds
        )
    )

    b1_bars = {"B1.1": b1_1_ok, "B1.2": b1_2_ok, "B1.3": b1_3_ok, "B1.4": b1_4_ok, "B1.5": b1_5_ok}
    b2_bars = {"B2.1": b2_1_ok, "B2.2": b2_2_ok, "B2.3": b2_3_ok, "B2.4": b2_4_ok}
    return {
        "D1_bit_exact": bit_exact,
        "B1_bars": b1_bars,
        "B2_bars": b2_bars,
        "B1_VERDICT": "CONFIRMED" if (bit_exact and all(b1_bars.values())) else "REJECTED",
        "B2_VERDICT": "CONFIRMED" if (bit_exact and all(b2_bars.values())) else "REJECTED",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    contract_sha = P.sha256_file(CONTRACT_DOC)
    seeds = (FRESH_SEEDS[0],) if args.smoke else FRESH_SEEDS
    n_workers = min(args.workers, len(seeds))

    t0, c0 = time.perf_counter(), time.process_time()
    ctx = multiprocessing.get_context("spawn")
    per_seed: dict[str, Any] = {}
    worker_rt: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for seed, sci, rt in ex.map(_run_seed_worker, [(s, args.smoke) for s in seeds]):
            per_seed[str(seed)] = sci
            worker_rt[str(seed)] = rt

    # D1 bit-exact determinism check on seed 596 smoke replay
    _, c1, rt_c1 = _run_seed_worker((FRESH_SEEDS[0], True))
    _, c2, rt_c2 = _run_seed_worker((FRESH_SEEDS[0], True))
    h1 = hashlib.sha256(json.dumps(c1, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    h2 = hashlib.sha256(json.dumps(c2, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    bit_exact = (h1 == h2)
    assert bit_exact, "D1 Determinism failure on Phase B.1!"

    wall_s = time.perf_counter() - t0
    parent_cpu_s = time.process_time() - c0
    agg_worker_cpu_s = sum(v["cpu_s"] for v in worker_rt.values()) + rt_c1["cpu_s"] + rt_c2["cpu_s"]
    max_worker_rss_mib = max([v["peak_rss_mib"] for v in worker_rt.values()] + [rt_c1["peak_rss_mib"], rt_c2["peak_rss_mib"]])

    verdicts = score_bars(per_seed, bit_exact)
    sci_out = {
        "contract": "Phase B.1",
        "seeds": list(seeds),
        "smoke": args.smoke,
        "verdicts": verdicts,
        "per_seed": per_seed,
    }
    sci_bytes = (json.dumps(sci_out, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    REPORTS.mkdir(parents=True, exist_ok=True)
    stem = "phase-b1-contract-smoke" if args.smoke else "phase-b1-contract"
    (REPORTS / f"{stem}.json.gz").write_bytes(gzip.compress(sci_bytes, mtime=0))

    runtime = {
        "script": "experiments/phase_b1_contract.py",
        "command": " ".join(sys.argv),
        "git": P.git_info(),
        "hashes": {
            "frozen_contract_sha256": contract_sha,
            "phase_b_core_sha256": P.sha256_file(ROOT / "experiments" / "phase_b_core.py"),
            "phase_b_pilot_sha256": P.sha256_file(ROOT / "experiments" / "phase_b_pilot.py"),
            "phase_b1_contract_py_sha256": P.sha256_file(ROOT / "experiments" / "phase_b1_contract.py"),
            "scientific_json_sha256": sci_sha,
        },
        "seeds": list(seeds),
        "smoke": args.smoke,
        "bit_exact": bit_exact,
        "workers": n_workers,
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
            "parent_cpu_s": round(parent_cpu_s, 3),
            "aggregate_worker_cpu_s": round(agg_worker_cpu_s, 3),
            "per_seed": worker_rt,
        },
        "max_worker_peak_rss_mib": max_worker_rss_mib,
        "parent_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "peak_rss_unit": "MiB (Linux ru_maxrss / 1024)",
    }
    (REPORTS / f"{stem}-runtime.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[phase_b1_contract] done | smoke={args.smoke} | bit_exact={bit_exact} | wall={wall_s:.2f}s | worker_cpu={agg_worker_cpu_s:.2f}s | max_rss={max_worker_rss_mib} MiB")
    print(f"  verdicts: {verdicts}")


if __name__ == "__main__":
    main()
