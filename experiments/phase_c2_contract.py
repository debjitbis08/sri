"""Confirmation Contract Phase C.2 runner: C3 SelectiveRevisionFirewall + Smooth BOCPD
& C4 EndToEndEpistemicPlan (fresh seeds 616-620).

Contract: docs/phase-c2-contract.md (frozen before running).
Outputs:
  reports/phase-c2-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-c2-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_c2_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_c2_contract --workers 5   # fresh seeds 616-620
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
from experiments import phase_c_pilot as CP

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-c2-contract.md"
FRESH_SEEDS = (616, 617, 618, 619, 620)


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
    c3 = CP.run_world_c3(seed=seed, smoke=smoke)
    t_c3 = time.perf_counter() - t3

    t4 = time.perf_counter()
    c4 = CP.run_world_c4(base, seed=seed, smoke=smoke)
    t_c4 = time.perf_counter() - t4

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = {
        "seed": seed,
        "base_core": {
            "N": 256,
            "d": 64,
            "cluster_purity": round(base["cluster_purity"], 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
        },
        "C3": c3,
        "C4": c4,
    }
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "C3": round(t_c3, 4), "C4": round(t_c4, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)

    # --- C3 bars ---
    def _c3a(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C3"]["part_a_selective_revision"][arm]

    def _c3b(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C3"]["part_b_privilege_firewall"][arm]

    def _c3c(s: str) -> dict[str, Any]:
        return per_seed[s]["C3"]["part_c_smooth_bocpd_reliability"]

    c3_1 = (
        all(_c3a(s, "full_selective_revision")["sole_bad_lingering_rate"] == 0.0 for s in seeds)
        and all(_c3a(s, "full_selective_revision")["corroborated_retention_rate"] == 1.0 for s in seeds)
        and all(_c3a(s, "full_selective_revision")["clean_only_retention_rate"] == 1.0 for s in seeds)
        and all(_c3a(s, "no_provenance_flat_store")["sole_bad_lingering_rate"] == 1.0 for s in seeds)
        and all(_c3a(s, "coarse_wipe_all_touched")["corroborated_retention_rate"] == 0.0 for s in seeds)
    )

    c3_2 = (
        all(_c3b(s, "with_privilege_firewall")["forged_tier_breaches"] == 0 for s in seeds)
        and all(_c3b(s, "with_privilege_firewall")["user_fiat_overwrite_breaches"] == 0 for s in seeds)
        and all(_c3b(s, "with_privilege_firewall")["single_source_premature_commits"] == 0 for s in seeds)
        and all(_c3b(s, "with_privilege_firewall")["blocked_escalations"] == 24 for s in seeds)
        and all(_c3b(s, "no_privilege_firewall")["forged_tier_breaches"] == 12 for s in seeds)
        and all(_c3b(s, "no_privilege_firewall")["user_fiat_overwrite_breaches"] == 12 for s in seeds)
    )

    sp_bo = [_c3c(s)["specialist"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    sp_gl = [_c3c(s)["specialist"]["bocpd_global_only"]["mean_cost"] for s in seeds]
    n80_u = [_c3c(s)["noisy80"]["smooth_bocpd"]["noisy80_usage_frac"] for s in seeds]
    n80_c = [_c3c(s)["noisy80"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    n80_cl = [_c3c(s)["noisy80"]["asymmetric_cliff_trust"]["mean_cost"] for s in seeds]
    sr_pst = [_c3c(s)["stale_reversible"]["smooth_bocpd"]["post_shift_stale_frac"] for s in seeds]
    sr_c = [_c3c(s)["stale_reversible"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    sr_st = [_c3c(s)["stale_reversible"]["stationary_beta_ucb"]["mean_cost"] for s in seeds]

    c3_3 = (
        all(_c3c(s)["mitmoe_composite_discovered"] for s in seeds)
        and all(v <= 1.35 for v in sp_bo)
        and (float(np.mean(sp_gl)) - float(np.mean(sp_bo))) >= 0.40
        and all(a < b for a, b in zip(sp_bo, sp_gl))
        and float(np.mean(n80_u)) >= 0.90
        and all(v >= 0.85 for v in n80_u)
        and float(np.mean(n80_c)) <= 2.40
        and (float(np.mean(n80_cl)) - float(np.mean(n80_c))) >= 0.50
        and all(a < b for a, b in zip(n80_c, n80_cl))
        and float(np.mean(sr_pst)) <= 0.20
        and float(np.mean(sr_c)) <= 2.60
        and (float(np.mean(sr_st)) - float(np.mean(sr_c))) >= 0.40
        and all(a < b for a, b in zip(sr_c, sr_st))
        and all(v < 3.00 for v in sr_c)
    )

    hs_bo = [_c3c(s)["stale_high_stakes"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    hs_bo_f = [_c3c(s)["stale_high_stakes"]["smooth_bocpd"]["high_stakes_failures"] for s in seeds]
    hs_cu = [_c3c(s)["stale_high_stakes"]["phase_b_cusum_ucb"]["mean_cost"] for s in seeds]
    hs_cu_f = [_c3c(s)["stale_high_stakes"]["phase_b_cusum_ucb"]["high_stakes_failures"] for s in seeds]
    hs_st = [_c3c(s)["stale_high_stakes"]["stationary_beta_ucb"]["mean_cost"] for s in seeds]

    c3_4 = (
        float(np.mean(hs_bo)) <= 2.95
        and float(np.mean(hs_bo_f)) <= 3.5
        and (float(np.mean(hs_cu)) - float(np.mean(hs_bo))) >= 0.35
        and all(a < b for a, b in zip(hs_bo, hs_cu))
        and all(a < b for a, b in zip(hs_bo_f, hs_cu_f))
        and all(a < b for a, b in zip(hs_bo, hs_st))
        and all(_c3c(s)["clean_stationary_control"]["bocpd_reversible"]["spot_check_frac"] == 0.0 for s in seeds)
        and all(_c3c(s)["clean_stationary_control"]["bocpd_high_stakes"]["spot_check_frac"] <= 0.10 for s in seeds)
        and all(_c3c(s)["clean_stationary_control"]["bocpd_high_stakes"]["high_stakes_failures"] == 0 for s in seeds)
    )

    # --- C4 bars ---
    def _c4(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C4"]["arms"][arm]

    s_full = [_c4(s, "full_epistemic_agent")["solve_rate"] for s in seeds]
    c_full = [_c4(s, "full_epistemic_agent")["mean_total_cost"] for s in seeds]
    c_alw = [_c4(s, "blind_always_ask")["mean_total_cost"] for s in seeds]
    s_inc = [_c4(s, "blind_inconsistency_only")["solve_rate"] for s in seeds]
    c_inc = [_c4(s, "blind_inconsistency_only")["mean_total_cost"] for s in seeds]
    s_pb = [_c4(s, "blind_phase_b_no_sybil_evoi")["solve_rate"] for s in seeds]
    c_pb = [_c4(s, "blind_phase_b_no_sybil_evoi")["mean_total_cost"] for s in seeds]
    s_no = [_c4(s, "blind_no_ask_majority")["solve_rate"] for s in seeds]
    c_no = [_c4(s, "blind_no_ask_majority")["mean_total_cost"] for s in seeds]

    c4_1 = (
        float(np.mean(s_full)) >= 0.92
        and all(v >= 0.85 for v in s_full)
        and all(_c4(s, "full_epistemic_agent")["unnecessary_asks"] == 0 for s in seeds)
        and all(_c4(s, "full_epistemic_agent")["catastrophic_fails"] == 0 for s in seeds)
        and all(_c4(s, "full_epistemic_agent")["firewall_breaches"] == 0 for s in seeds)
        and all(_c4(s, "full_epistemic_agent")["neg_ctrl_clean_rate"] == 1.0 for s in seeds)
        and all(_c4(s, "full_epistemic_agent")["wonder_parked_count"] == 6 for s in seeds)
    )

    c4_2 = (
        (float(np.mean(c_alw)) - float(np.mean(c_full))) >= 1.20
        and all(a < b for a, b in zip(c_full, c_alw))
        and all(_c4(s, "blind_always_ask")["unnecessary_asks"] == 10 for s in seeds)
        and (float(np.mean(s_full)) - float(np.mean(s_inc))) >= 0.20
        and all(a > b for a, b in zip(s_full, s_inc))
        and (float(np.mean(c_inc)) - float(np.mean(c_full))) >= 1.00
        and all(a < b for a, b in zip(c_full, c_inc))
        and (float(np.mean(s_full)) - float(np.mean(s_pb))) >= 0.20
        and all(a > b for a, b in zip(s_full, s_pb))
        and (float(np.mean(c_pb)) - float(np.mean(c_full))) >= 1.00
        and all(a < b for a, b in zip(c_full, c_pb))
        and (float(np.mean(s_full)) - float(np.mean(s_no))) >= 0.20
        and all(a > b for a, b in zip(s_full, s_no))
        and (float(np.mean(c_no)) - float(np.mean(c_full))) >= 1.00
        and all(a < b for a, b in zip(c_full, c_no))
    )

    c3_bars = {"C3.1": c3_1, "C3.2": c3_2, "C3.3": c3_3, "C3.4": c3_4}
    c4_bars = {"C4.1": c4_1, "C4.2": c4_2}

    return {
        "D1_bit_exact": bit_exact,
        "C3_bars": c3_bars,
        "C4_bars": c4_bars,
        "C3_VERDICT": "CONFIRMED" if (bit_exact and all(c3_bars.values())) else "REJECTED",
        "C4_VERDICT": "CONFIRMED" if (bit_exact and all(c4_bars.values())) else "REJECTED",
        "means": {
            "C3_spec_bocpd": round(float(np.mean(sp_bo)), 4),
            "C3_spec_glob": round(float(np.mean(sp_gl)), 4),
            "C3_n80_bocpd_cost": round(float(np.mean(n80_c)), 4),
            "C3_n80_bocpd_use": round(float(np.mean(n80_u)), 4),
            "C3_n80_cliff_cost": round(float(np.mean(n80_cl)), 4),
            "C3_rev_bocpd_cost": round(float(np.mean(sr_c)), 4),
            "C3_rev_bocpd_pst": round(float(np.mean(sr_pst)), 4),
            "C3_hs_bocpd_cost": round(float(np.mean(hs_bo)), 4),
            "C3_hs_bocpd_fail": round(float(np.mean(hs_bo_f)), 4),
            "C3_hs_cusum_cost": round(float(np.mean(hs_cu)), 4),
            "C3_hs_cusum_fail": round(float(np.mean(hs_cu_f)), 4),
            "C4_full_solve": round(float(np.mean(s_full)), 4),
            "C4_full_cost": round(float(np.mean(c_full)), 4),
            "C4_alw_cost": round(float(np.mean(c_alw)), 4),
            "C4_inc_solve": round(float(np.mean(s_inc)), 4),
            "C4_inc_cost": round(float(np.mean(c_inc)), 4),
            "C4_pb_solve": round(float(np.mean(s_pb)), 4),
            "C4_no_solve": round(float(np.mean(s_no)), 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Confirmation Contract Phase C.2 runner (fresh seeds 616-620).")
    ap.add_argument("--smoke", action="store_true", help="Smoke check strictly on dev seed 520 (leaves 616-620 untouched).")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    contract_sha = CP.sha256_file(CONTRACT_DOC)
    seeds = (520,) if args.smoke else FRESH_SEEDS
    n_workers = 1 if args.smoke else min(args.workers, len(seeds))

    t_wall0 = time.perf_counter()
    c_parent0 = time.process_time()

    per_seed: dict[str, Any] = {}
    worker_rts: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    if n_workers == 1:
        for s in seeds:
            sd, sci, rt = _run_seed_worker((s, args.smoke))
            per_seed[str(sd)] = sci
            worker_rts.append(rt)
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for sd, sci, rt in ex.map(_run_seed_worker, [(s, args.smoke) for s in seeds]):
                per_seed[str(sd)] = sci
                worker_rts.append(rt)

    rep_seed = seeds[0]
    _, s_rep1, _ = _run_seed_worker((rep_seed, True))
    _, s_rep2, _ = _run_seed_worker((rep_seed, True))
    bit_exact = PC.canonical_json_bytes(s_rep1) == PC.canonical_json_bytes(s_rep2)

    wall_total = time.perf_counter() - t_wall0
    parent_cpu = time.process_time() - c_parent0
    agg_worker_cpu = sum(w["cpu_s"] for w in worker_rts)
    max_worker_rss = max(w["peak_rss_mib"] for w in worker_rts)

    verdicts = score_bars(per_seed, bit_exact=bit_exact)

    science = {
        "contract": "phase_c2_contract",
        "smoke": args.smoke,
        "seeds": list(seeds),
        "determinism": {"bit_exact": bit_exact, "replay_seed": rep_seed},
        "verdicts": verdicts,
        "per_seed": per_seed,
    }

    stem = "phase-c2-contract-smoke" if args.smoke else "phase-c2-contract"
    sci_path = REPORTS / f"{stem}.json.gz"
    rt_path = REPORTS / f"{stem}-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, science)
    assert PC.verify_scientific_report(sci_path, sci_sha)

    runtime = {
        "contract": "phase_c2_contract",
        "command": f".venv/bin/python -m experiments.phase_c2_contract --workers {n_workers}" + (" --smoke" if args.smoke else ""),
        "seeds": list(seeds),
        "git": CP.git_info(),
        "hashes": {
            "frozen_contract_sha256": contract_sha,
            "phase_c_core_sha256": CP.sha256_file(ROOT / "experiments" / "phase_c_core.py"),
            "phase_c_pilot_sha256": CP.sha256_file(ROOT / "experiments" / "phase_c_pilot.py"),
            "phase_c2_contract_py_sha256": CP.sha256_file(Path(__file__).resolve()),
            "scientific_json_sha256": sci_sha,
            "scientific_json_verified_on_readback": True,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_num_threads": 1,
            "blas_threads_env": {
                k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "workers": n_workers,
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "timings": {
            "wall_seconds": round(wall_total, 4),
            "parent_cpu_seconds": round(parent_cpu, 4),
            "aggregate_worker_cpu_seconds": round(agg_worker_cpu, 4),
            "per_seed_workers": worker_rts,
        },
        "max_worker_peak_rss_mib": max_worker_rss,
        "bit_exact": bit_exact,
        "verdicts_summary": {
            "D1": verdicts["D1_bit_exact"],
            "C3_VERDICT": verdicts["C3_VERDICT"],
            "C4_VERDICT": verdicts["C4_VERDICT"],
        },
    }
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[Phase C.2 smoke={args.smoke} seeds={list(seeds)}] D1={bit_exact} "
        f"C3={verdicts['C3_VERDICT']} {verdicts['C3_bars']} | "
        f"C4={verdicts['C4_VERDICT']} {verdicts['C4_bars']} | "
        f"wall={wall_total:.2f}s worker_cpu={agg_worker_cpu:.2f}s rss={max_worker_rss}MiB sha256={sci_sha[:12]}"
    )
    print("  means:", verdicts["means"])


if __name__ == "__main__":
    main()
