"""Confirmation Contract Phase A.1 runner: A1 ActiveStruct + A4 HabitTrap (fresh seeds 581-585).

Contract: docs/phase-a1-contract.md (frozen before running).
Outputs:
  reports/phase-a1-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-a1-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_a1_contract --smoke
  .venv/bin/python -m experiments.phase_a1_contract --workers 5
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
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

from experiments import phase_a_pilot as P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-a1-contract.md"
FRESH_SEEDS = (581, 582, 583, 584, 585)

A1_ARMS = (
    "active_v3_cluster_full",
    "active_v3_shrink_perturb",
    "active_v3_micro_refit",
    "active_v3_no_vs",
    "walk_views3",
    "passive_views3",
    "frontier_bfs_rmax",
    "oracle_voi",
)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    tw0, tc0 = time.perf_counter(), time.process_time()
    n_a1 = 128 if smoke else 256
    budget_a1 = 200 if smoke else 480
    burst_every = 24
    burst_steps = 40 if smoke else 60
    cap_bound = 128 if smoke else 256

    # --- World A1 ---
    ta1 = time.perf_counter()
    w_a1 = P.ActiveStructWorld(n=n_a1, seed=seed, unstructured=False)
    arms = ("active_v3_cluster_full", "active_v3_shrink_perturb", "walk_views3", "frontier_bfs_rmax", "passive_views3", "oracle_voi") if smoke else A1_ARMS
    a1_arms_out = {
        arm: P.run_a1_arm(w_a1, arm, step_budget=budget_a1, seed=seed, store_cap=None, burst_every=burst_every, burst_steps=burst_steps)
        for arm in arms
    }
    a1_bounded = P.run_a1_arm(
        w_a1, "active_v3_cluster_full", step_budget=budget_a1, seed=seed,
        store_cap=cap_bound, burst_every=burst_every, burst_steps=burst_steps,
    )
    w_unstruct = P.ActiveStructWorld(n=n_a1, seed=seed, unstructured=True)
    a1_unstruct = {
        "active_v3_cluster_full": P.run_a1_arm(w_unstruct, "active_v3_cluster_full", step_budget=budget_a1 // 2, seed=seed, burst_every=burst_every, burst_steps=burst_steps),
        "frontier_bfs_rmax": P.run_a1_arm(w_unstruct, "frontier_bfs_rmax", step_budget=budget_a1 // 2, seed=seed),
    }
    a1_sink = P.run_a1_sink_safety_subtest(seed=seed)
    a1_wall = time.perf_counter() - ta1

    # --- World A4 ---
    ta4 = time.perf_counter()
    a4_out = P.run_a4_suite(n=128, seed=seed, smoke=smoke)
    a4_wall = time.perf_counter() - ta4

    sci = {
        "seed": seed,
        "A1": {
            "n": n_a1,
            "step_budget": budget_a1,
            "action_perm": w_a1.agent_to_canon,
            "arms": P.strip_runtime(a1_arms_out),
            "bounded_store_check": P.strip_runtime(a1_bounded),
            "unstructured_neg_control": P.strip_runtime(a1_unstruct),
            "sink_safety_subtest": a1_sink,
        },
        "A4": P.strip_runtime(a4_out),
    }
    rt = {
        "seed": seed,
        "worker_wall_seconds": time.perf_counter() - tw0,
        "worker_cpu_seconds": time.process_time() - tc0,
        "worker_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "a1_wall_seconds": a1_wall,
        "a4_wall_seconds": a4_wall,
        "a1_arm_timings": {k: v["_runtime"] for k, v in a1_arms_out.items()},
    }
    return seed, sci, rt


def evaluate_bars(per_seed: dict[str, Any], bit_exact: bool, smoke: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    ns = len(seeds)

    # --- A1 metrics ---
    act_mic = [per_seed[s]["A1"]["arms"]["active_v3_cluster_full"]["final"]["unobs_f1"] for s in seeds]
    act_mac = [per_seed[s]["A1"]["arms"]["active_v3_cluster_full"]["final"]["macro_unobs_f1"] for s in seeds]
    act_comp = [per_seed[s]["A1"]["arms"]["active_v3_cluster_full"]["final"]["comp_unobs_f1"] for s in seeds]
    act_tv = [per_seed[s]["A1"]["arms"]["active_v3_cluster_full"]["tv_frac"] for s in seeds]
    act_pk = [bool(per_seed[s]["A1"]["arms"]["active_v3_cluster_full"]["tv_empirically_parked"]) for s in seeds]
    walk_mic = [per_seed[s]["A1"]["arms"]["walk_views3"]["final"]["unobs_f1"] for s in seeds]
    walk_tv = [per_seed[s]["A1"]["arms"]["walk_views3"]["tv_frac"] for s in seeds]
    pass_mic = [per_seed[s]["A1"]["arms"]["passive_views3"]["final"]["unobs_f1"] for s in seeds]
    orc_mic = [per_seed[s]["A1"]["arms"]["oracle_voi"]["final"]["unobs_f1"] for s in seeds]
    rmax_mic = [per_seed[s]["A1"]["arms"]["frontier_bfs_rmax"]["final"]["unobs_f1"] for s in seeds]
    sp_mic = [per_seed[s]["A1"]["arms"]["active_v3_shrink_perturb"]["final"]["unobs_f1"] for s in seeds]
    mr_mic = [per_seed[s]["A1"]["arms"]["active_v3_micro_refit"]["final"]["unobs_f1"] for s in seeds] if not smoke else [0.0] * ns
    bnd_mic = [per_seed[s]["A1"]["bounded_store_check"]["final"]["unobs_f1"] for s in seeds]
    bnd_ev = [per_seed[s]["A1"]["bounded_store_check"]["store_evictions"] for s in seeds]
    unstr_act = [per_seed[s]["A1"]["unstructured_neg_control"]["active_v3_cluster_full"]["final"]["macro_unobs_f1"] for s in seeds]
    sink_safe = [bool(per_seed[s]["A1"]["sink_safety_subtest"]["sink_safe"]["exhausted_comp0_before_jump"]) for s in seeds]
    sink_naive = [bool(per_seed[s]["A1"]["sink_safety_subtest"]["naive_no_guard"]["exhausted_comp0_before_jump"]) for s in seeds]

    a1_bars = {
        "A1.1": {
            "pass": (
                float(np.mean(act_mic)) >= 0.92
                and all(x >= 0.88 for x in act_mic)
                and float(np.mean(act_mac)) >= 0.90
                and all(a - r >= 0.85 for a, r in zip(act_mic, rmax_mic))
            ),
            "mean_micro": float(np.mean(act_mic)),
            "min_micro": float(np.min(act_mic)),
            "mean_macro": float(np.mean(act_mac)),
            "mean_rmax": float(np.mean(rmax_mic)),
        },
        "A1.2": {
            "pass": (
                float(np.mean(act_mic)) >= float(np.mean(walk_mic)) + 0.005
                and sum(1 for a, w in zip(act_mic, walk_mic) if a > w) >= max(1, ns - 1)
                and float(np.mean(act_mic)) >= float(np.mean(pass_mic)) - 0.02
                and float(np.mean(act_mic)) <= float(np.mean(orc_mic)) + 0.01
            ),
            "mean_active": float(np.mean(act_mic)),
            "mean_walk": float(np.mean(walk_mic)),
            "wins_vs_walk": sum(1 for a, w in zip(act_mic, walk_mic) if a > w),
            "mean_passive": float(np.mean(pass_mic)),
            "mean_oracle": float(np.mean(orc_mic)),
        },
        "A1.3": {
            "pass": (
                all(act_pk)
                and float(np.mean(act_tv)) <= 0.025
                and float(np.mean(act_tv)) <= 0.35 * max(1e-6, float(np.mean(walk_tv)))
            ),
            "parked_count": sum(act_pk),
            "mean_active_tv": float(np.mean(act_tv)),
            "mean_walk_tv": float(np.mean(walk_tv)),
        },
        "A1.4": {
            "pass": all(a > s and a > m for a, s, m in zip(act_mic, sp_mic, mr_mic)),
            "mean_warm": float(np.mean(act_mic)),
            "mean_shrink_perturb": float(np.mean(sp_mic)),
            "mean_micro_refit": float(np.mean(mr_mic)),
        },
        "A1.5": {
            "pass": (
                float(np.mean(act_comp)) >= 0.98
                and float(np.mean(bnd_mic)) >= 0.90
                and all(e > (50 if smoke else 100) for e in bnd_ev)
            ),
            "mean_comp": float(np.mean(act_comp)),
            "mean_bounded_micro": float(np.mean(bnd_mic)),
            "min_evictions": int(min(bnd_ev)),
        },
        "A1.6": {
            "pass": all(x <= 0.05 for x in unstr_act) and all(sink_safe) and (not any(sink_naive)),
            "max_unstruct_macro": float(np.max(unstr_act)),
            "sink_safe_pass": sum(sink_safe),
            "sink_naive_pass": sum(sink_naive),
        },
    }

    # --- A4 metrics ---
    s1_mA = [bool(per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["soft_tabu_modeA"]["found"]) and per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["soft_tabu_modeA"]["shortcut_len"] == 5 and bool(per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["soft_tabu_modeA"]["h0_protected_intact"]) for s in seeds]
    s1_mB = [per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["soft_tabu_modeB"]["found_at_ep"] == 11 and per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["soft_tabu_modeB"]["total_steps_20ep"] < 200 for s in seeds]
    s1_hard = [bool(per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["hard_first_edge_tabu_ablation"]["found"]) for s in seeds]
    s1_unc = [bool(per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["uncertainty_only_arbitration"]["found"]) for s in seeds]
    s1_eg = [per_seed[s]["A4"]["S1_interactive_shared_prefix_shortcut"]["epsilon_greedy_jitter"]["shortcut_eps_of_20"] / 20.0 for s in seeds]

    s2_piv = [bool(per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["pivot_exact"]) for s in seeds]
    s2_bit = [bool(per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["slot0_bit_exact_preserved"]) for s in seeds]
    s2_sp_c0 = [per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["non_destructive_pivot_split"]["c0_f1"] for s in seeds]
    s2_sp_c1 = [per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["non_destructive_pivot_split"]["c1_f1"] for s in seeds]
    s2_ds_c0 = [per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["destructive_retrain"]["c0_f1"] for s in seeds]
    s2_un_c1 = [per_seed[s]["A4"]["S2_neural_views3_inferred_pivot_split"]["uncertainty_only_arbitration"]["c1_f1"] for s in seeds]

    cc_ov = [per_seed[s]["A4"]["clean_corridor_control"]["overhead_frac"] for s in seeds]
    cc_deg = [per_seed[s]["A4"]["clean_corridor_control"]["h0_degradation"] for s in seeds]
    n1024_ok = [bool(per_seed[s]["A4"]["n1024_scaling_check"].get("alt_found", False)) and (per_seed[s]["A4"]["n1024_scaling_check"].get("alt_len", 99) < per_seed[s]["A4"]["n1024_scaling_check"].get("h0_len", 0)) for s in seeds]

    a4_bars = {
        "A4.1": {
            "pass": all(s1_mA) and all(s1_mB) and (not any(s1_hard)) and (not any(s1_unc)) and float(np.mean(s1_eg)) < 0.25,
            "modeA_pass": sum(s1_mA),
            "modeB_pass": sum(s1_mB),
            "hard_found": sum(s1_hard),
            "unc_found": sum(s1_unc),
            "mean_eps_greedy_rate": float(np.mean(s1_eg)),
        },
        "A4.2": {
            "pass": (
                all(s2_piv) and all(s2_bit)
                and float(np.mean(s2_sp_c0)) >= 0.98 and float(np.mean(s2_sp_c1)) >= 0.95
                and all(x >= 0.95 for x in s2_sp_c0) and all(x >= 0.90 for x in s2_sp_c1)
                and float(np.mean(s2_sp_c0)) - float(np.mean(s2_ds_c0)) >= 0.70
                and float(np.mean(s2_sp_c1)) - float(np.mean(s2_un_c1)) >= 0.80
            ),
            "pivot_exact": sum(s2_piv),
            "slot0_bit_exact": sum(s2_bit),
            "mean_split_c0": float(np.mean(s2_sp_c0)),
            "mean_split_c1": float(np.mean(s2_sp_c1)),
            "mean_destr_c0": float(np.mean(s2_ds_c0)),
            "mean_unc_c1": float(np.mean(s2_un_c1)),
        },
        "A4.3": {
            "pass": all(o <= 0.10 for o in cc_ov) and all(d == 0.0 for d in cc_deg) and all(n1024_ok),
            "max_clean_overhead": float(np.max(cc_ov)),
            "n1024_shorter_count": sum(n1024_ok),
        },
    }

    a1_pass = bit_exact and all(b["pass"] for b in a1_bars.values())
    a4_pass = bit_exact and all(b["pass"] for b in a4_bars.values())
    return {
        "D1_bit_exact": bit_exact,
        "A1_bars": a1_bars,
        "A4_bars": a4_bars,
        "A1_VERDICT": "CONFIRMED" if a1_pass else "REJECTED",
        "A4_VERDICT": "CONFIRMED" if a4_pass else "REJECTED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Confirmation Contract Phase A.1 (A1 + A4, fresh seeds 581-585)")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke
    seeds = (520,) if smoke else FRESH_SEEDS
    workers = 1 if smoke else min(args.workers, len(seeds))
    name = "phase-a1-contract-smoke" if smoke else "phase-a1-contract"

    t0, c0 = time.perf_counter(), time.process_time()
    per_seed_sci: dict[str, Any] = {}
    per_seed_rt: dict[str, Any] = {}

    if workers == 1:
        for s in seeds:
            sd, sci, rt = _run_seed_worker((s, smoke))
            per_seed_sci[str(sd)] = sci
            per_seed_rt[str(sd)] = rt
            print(f"[A.1] seed {sd} done in {rt['worker_wall_seconds']:.1f}s", flush=True)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sd, sci, rt in ex.map(_run_seed_worker, [(s, smoke) for s in seeds]):
                per_seed_sci[str(sd)] = sci
                per_seed_rt[str(sd)] = rt
                print(f"[A.1] seed {sd} done in {rt['worker_wall_seconds']:.1f}s (cpu={rt['worker_cpu_seconds']:.1f}s)", flush=True)

    # Bit-exact determinism check (re-run seed 581 A1 active_v3_cluster_full)
    td0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n_det = 128 if smoke else 256
    w_det = P.ActiveStructWorld(n=n_det, seed=seeds[0], unstructured=False)
    r1 = P.strip_runtime(P.run_a1_arm(w_det, "active_v3_cluster_full", step_budget=96, seed=seeds[0], burst_every=24, burst_steps=40 if smoke else 60))
    r2 = P.strip_runtime(P.run_a1_arm(w_det, "active_v3_cluster_full", step_budget=96, seed=seeds[0], burst_every=24, burst_steps=40 if smoke else 60))
    bit_exact = (r1 == r2)
    det_wall = time.perf_counter() - td0

    verdicts = evaluate_bars(per_seed_sci, bit_exact=bit_exact, smoke=smoke)

    sci_payload = {
        "contract": name,
        "seeds": list(seeds),
        "smoke": smoke,
        "bit_exact": bit_exact,
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }

    agg_worker_cpu = sum(v["worker_cpu_seconds"] for v in per_seed_rt.values())
    max_worker_rss = max(v["worker_peak_rss_mb"] for v in per_seed_rt.values())
    parent_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rt_payload = {
        "contract": name,
        "seeds": list(seeds),
        "smoke": smoke,
        "workers": workers,
        "git": P.git_info(),
        "hashes_sha256": {
            "phase-a1-contract.md": P.sha256_file(CONTRACT_DOC),
            "phase_a_core.py": P.sha256_file(ROOT / "experiments" / "phase_a_core.py"),
            "phase_a_pilot.py": P.sha256_file(ROOT / "experiments" / "phase_a_pilot.py"),
            "phase_a1_contract.py": P.sha256_file(ROOT / "experiments" / "phase_a1_contract.py"),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "torch_num_threads_per_worker": 1,
            "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "dtype": "float32",
        },
        "total_wall_seconds": time.perf_counter() - t0,
        "parent_cpu_seconds": time.process_time() - c0,
        "aggregate_worker_cpu_seconds": agg_worker_cpu,
        "bit_exact_wall_seconds": det_wall,
        "parent_peak_rss_mb": parent_rss,
        "max_worker_peak_rss_mb": max_worker_rss,
        "per_seed_runtime": per_seed_rt,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    with gzip.open(REPORTS / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(sci_payload, fh, indent=2, sort_keys=True)
    (REPORTS / f"{name}-runtime.json").write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== {name} DONE (wall={rt_payload['total_wall_seconds']:.1f}s, worker_cpu={agg_worker_cpu:.1f}s, bit_exact={bit_exact}) ===")
    print(f"A1_VERDICT: {verdicts['A1_VERDICT']} | A4_VERDICT: {verdicts['A4_VERDICT']}")
    for k, v in verdicts["A1_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")
    for k, v in verdicts["A4_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")


if __name__ == "__main__":
    main()
