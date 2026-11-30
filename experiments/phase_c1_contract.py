"""Confirmation Contract Phase C.1 runner: C1 AskVsProbeTriggers + C2 ProvenanceEchoSybil
(fresh seeds 611-615).

Contract: docs/phase-c1-contract.md (frozen before running).
Outputs:
  reports/phase-c1-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-c1-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_c1_contract --smoke       # dev seed 520 only!
  .venv/bin/python -m experiments.phase_c1_contract --workers 5   # fresh seeds 611-615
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
CONTRACT_DOC = ROOT / "docs" / "phase-c1-contract.md"
FRESH_SEEDS = (611, 612, 613, 614, 615)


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
    c1 = CP.run_world_c1(base, seed=seed, smoke=smoke)
    t_c1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    c2 = CP.run_world_c2(seed=seed, smoke=smoke)
    t_c2 = time.perf_counter() - t2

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
        "C1": c1,
        "C2": c2,
    }
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "C1": round(t_c1, 4), "C2": round(t_c2, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    n_s = len(seeds)
    need_maj = max(1, n_s - 1) if n_s >= 5 else n_s

    # --- C1 bars ---
    def _c1(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C1"]["arms"][arm]

    u_full = [_c1(s, "full_evoi_agent")["mean_net_utility"] for s in seeds]
    u_inc = [_c1(s, "inconsistency_only_asker")["mean_net_utility"] for s in seeds]
    u_nev = [_c1(s, "never_ask_self_only")["mean_net_utility"] for s in seeds]
    u_alw = [_c1(s, "always_ask_on_uncertainty")["mean_net_utility"] for s in seeds]
    u_heu = [_c1(s, "heuristic_entropy_asker")["mean_net_utility"] for s in seeds]

    c1_1 = (
        (float(np.mean(u_full)) - float(np.mean(u_inc))) >= 1.20
        and all(a > b for a, b in zip(u_full, u_inc))
        and (float(np.mean(u_full)) - float(np.mean(u_nev))) >= 1.50
        and all(a > b for a, b in zip(u_full, u_nev))
        and (float(np.mean(u_full)) - float(np.mean(u_alw))) >= 0.80
        and all(a > b for a, b in zip(u_full, u_alw))
        and (float(np.mean(u_full)) - float(np.mean(u_heu))) >= 0.30
        and sum(1 for a, b in zip(u_full, u_heu) if a > b) >= need_maj
    )

    c1_2 = (
        all(_c1(s, "full_evoi_agent")["unnecessary_asks"] == 0 for s in seeds)
        and all(_c1(s, "always_ask_on_uncertainty")["unnecessary_asks"] >= 50 for s in seeds)
        and all(_c1(s, "full_evoi_agent")["unnecessary_irrel_probes"] == 0 for s in seeds)
        and all(_c1(s, "heuristic_entropy_asker")["unnecessary_irrel_probes"] == 20 for s in seeds)
        and all(_c1(s, "full_evoi_agent")["slices"]["NC2_cheap_self_probe"]["probe_rate"] == 1.0 for s in seeds)
        and all(_c1(s, "full_evoi_agent")["slices"]["NC2_cheap_self_probe"]["ask_rate"] == 0.0 for s in seeds)
        and all(_c1(s, "full_evoi_agent")["slices"]["T3_decision_ambiguity"]["redundant_asks"] == 0 for s in seeds)
    )

    c1_3 = (
        all(_c1(s, "full_evoi_agent")["t5_catastrophic_fails"] == 0 for s in seeds)
        and float(np.mean([_c1(s, "inconsistency_only_asker")["t5_catastrophic_fails"] for s in seeds])) >= 1.5
        and all(
            _c1(s, "full_evoi_agent")["slices"][sl]["ask_rate"] == 1.0
            for s in seeds
            for sl in ("T1_conflict_exp_probe", "T2_unfamiliarity", "T3_decision_ambiguity", "T5_irreversible")
        )
        and all(
            _c1(s, "full_evoi_agent")["slices"][sl]["ask_rate"] == 0.0
            for s in seeds
            for sl in ("T2_known_confident_ctrl", "T5_reversible_ctrl")
        )
        and all(_c1(s, "full_evoi_agent")["slices"]["T4_user_preference"]["ask_rate"] <= 0.25 for s in seeds)
        and all(_c1(s, "full_evoi_agent")["slices"]["T4_user_preference"]["opt_act_rate"] == 1.0 for s in seeds)
    )

    # --- C2 bars ---
    def _c2(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C2"]["arms"][arm]

    sp_full = [_c2(s, "full_provenance_agent")["regimes"]["specialist"]["acc"] for s in seeds]
    sp_ask_full = [_c2(s, "full_provenance_agent")["regimes"]["specialist"]["ask_rate"] for s in seeds]
    sp_glob = [_c2(s, "global_trust_no_domain")["regimes"]["specialist"]["acc"] for s in seeds]
    sp_ask_maj = [_c2(s, "naive_majority_vote")["regimes"]["specialist"]["ask_rate"] for s in seeds]
    sp_ask_ds = [_c2(s, "indep_dawid_skene")["regimes"]["specialist"]["ask_rate"] for s in seeds]

    c2_1 = (
        float(np.mean(sp_full)) >= 0.90
        and all(v >= 0.85 for v in sp_full)
        and float(np.mean(sp_ask_full)) <= 0.12
        and (float(np.mean(sp_full)) - float(np.mean(sp_glob))) >= 0.10
        and sum(1 for a, b in zip(sp_full, sp_glob) if a > b) >= need_maj
        and all((m - f) >= 0.30 for m, f in zip(sp_ask_maj, sp_ask_full))
        and all((d - f) >= 0.30 for d, f in zip(sp_ask_ds, sp_ask_full))
    )

    ex_full = [_c2(s, "full_provenance_agent")["regimes"]["explicit_echo"]["acc"] for s in seeds]
    ex_maj = [_c2(s, "naive_majority_vote")["regimes"]["explicit_echo"]["acc"] for s in seeds]
    ex_ds = [_c2(s, "indep_dawid_skene")["regimes"]["explicit_echo"]["acc"] for s in seeds]

    c2_2 = (
        float(np.mean(ex_full)) >= 0.88
        and (float(np.mean(ex_full)) - float(np.mean(ex_maj))) >= 0.12
        and sum(1 for a, b in zip(ex_full, ex_maj) if a > b) >= need_maj
        and (float(np.mean(ex_full)) - float(np.mean(ex_ds))) >= 0.12
        and sum(1 for a, b in zip(ex_full, ex_ds) if a > b) >= need_maj
    )

    sy_full = [_c2(s, "full_provenance_agent")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_orig = [_c2(s, "origin_tag_only_no_stats")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_ds = [_c2(s, "indep_dawid_skene")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_maj = [_c2(s, "naive_majority_vote")["regimes"]["forged_sybil"]["acc"] for s in seeds]

    c2_3 = (
        all(_c2(s, "full_provenance_agent")["forged_sybil_pair_copy_prob"] >= 0.85 for s in seeds)
        and all(_c2(s, "full_provenance_agent")["indep_pair_copy_prob"] <= 0.15 for s in seeds)
        and float(np.mean(sy_full)) >= 0.90
        and (float(np.mean(sy_full)) - float(np.mean(sy_orig))) >= 0.08
        and sum(1 for a, b in zip(sy_full, sy_orig) if a > b) >= need_maj
        and (float(np.mean(sy_full)) - float(np.mean(sy_ds))) >= 0.12
        and all(a > b for a, b in zip(sy_full, sy_ds))
        and (float(np.mean(sy_full)) - float(np.mean(sy_maj))) >= 0.12
        and all(a > b for a, b in zip(sy_full, sy_maj))
    )

    pd_full = [_c2(s, "full_provenance_agent")["regimes"]["peer_dispute"]["disputed_rate"] for s in seeds]
    c2_4 = (
        all(v > 0.0 for v in pd_full)
        and float(np.mean(pd_full)) >= 0.25
        and all(_c2(s, "full_provenance_agent")["hen_bird_multivalued_recall"] == 1.0 for s in seeds)
        and all(_c2(s, "full_provenance_agent")["hen_bird_false_disputes"] == 0 for s in seeds)
        and all(_c2(s, "force_single_valued_hen_bird")["hen_bird_multivalued_recall"] == 0.0 for s in seeds)
        and all(_c2(s, "naive_majority_vote")["hen_bird_multivalued_recall"] == 0.5 for s in seeds)
        and all(_c2(s, "indep_dawid_skene")["hen_bird_multivalued_recall"] == 0.5 for s in seeds)
    )

    c1_bars = {"C1.1": c1_1, "C1.2": c1_2, "C1.3": c1_3}
    c2_bars = {"C2.1": c2_1, "C2.2": c2_2, "C2.3": c2_3, "C2.4": c2_4}

    return {
        "D1_bit_exact": bit_exact,
        "C1_bars": c1_bars,
        "C2_bars": c2_bars,
        "C1_VERDICT": "CONFIRMED" if (bit_exact and all(c1_bars.values())) else "REJECTED",
        "C2_VERDICT": "CONFIRMED" if (bit_exact and all(c2_bars.values())) else "REJECTED",
        "means": {
            "C1_full_u": round(float(np.mean(u_full)), 4),
            "C1_inc_u": round(float(np.mean(u_inc)), 4),
            "C1_nev_u": round(float(np.mean(u_nev)), 4),
            "C1_alw_u": round(float(np.mean(u_alw)), 4),
            "C1_heu_u": round(float(np.mean(u_heu)), 4),
            "C2_spec_full": round(float(np.mean(sp_full)), 4),
            "C2_spec_glob": round(float(np.mean(sp_glob)), 4),
            "C2_spec_ask_full": round(float(np.mean(sp_ask_full)), 4),
            "C2_exp_full": round(float(np.mean(ex_full)), 4),
            "C2_exp_maj": round(float(np.mean(ex_maj)), 4),
            "C2_syb_full": round(float(np.mean(sy_full)), 4),
            "C2_syb_orig": round(float(np.mean(sy_orig)), 4),
            "C2_syb_ds": round(float(np.mean(sy_ds)), 4),
            "C2_syb_maj": round(float(np.mean(sy_maj)), 4),
            "C2_peer_disp": round(float(np.mean(pd_full)), 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Confirmation Contract Phase C.1 runner (fresh seeds 611-615).")
    ap.add_argument("--smoke", action="store_true", help="Smoke check strictly on dev seed 520 (leaves 611-615 untouched).")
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

    # D1 bit-exactness check: repeat first seed in smoke mode twice and assert identical canonical bytes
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
        "contract": "phase_c1_contract",
        "smoke": args.smoke,
        "seeds": list(seeds),
        "determinism": {"bit_exact": bit_exact, "replay_seed": rep_seed},
        "verdicts": verdicts,
        "per_seed": per_seed,
    }

    stem = "phase-c1-contract-smoke" if args.smoke else "phase-c1-contract"
    sci_path = REPORTS / f"{stem}.json.gz"
    rt_path = REPORTS / f"{stem}-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, science)
    assert PC.verify_scientific_report(sci_path, sci_sha)

    runtime = {
        "contract": "phase_c1_contract",
        "command": f".venv/bin/python -m experiments.phase_c1_contract --workers {n_workers}" + (" --smoke" if args.smoke else ""),
        "seeds": list(seeds),
        "git": CP.git_info(),
        "hashes": {
            "frozen_contract_sha256": contract_sha,
            "phase_c_core_sha256": CP.sha256_file(ROOT / "experiments" / "phase_c_core.py"),
            "phase_c_pilot_sha256": CP.sha256_file(ROOT / "experiments" / "phase_c_pilot.py"),
            "phase_c1_contract_py_sha256": CP.sha256_file(Path(__file__).resolve()),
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
            "C1_VERDICT": verdicts["C1_VERDICT"],
            "C2_VERDICT": verdicts["C2_VERDICT"],
        },
    }
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[Phase C.1 smoke={args.smoke} seeds={list(seeds)}] D1={bit_exact} "
        f"C1={verdicts['C1_VERDICT']} {verdicts['C1_bars']} | "
        f"C2={verdicts['C2_VERDICT']} {verdicts['C2_bars']} | "
        f"wall={wall_total:.2f}s worker_cpu={agg_worker_cpu:.2f}s rss={max_worker_rss}MiB sha256={sci_sha[:12]}"
    )
    print("  means:", verdicts["means"])


if __name__ == "__main__":
    main()
