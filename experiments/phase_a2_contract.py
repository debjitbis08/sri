"""Confirmation Contract Phase A.2 runner: A2 OnlineAnalogy + A3 OnlineDock (fresh seeds 586-590).

Contract: docs/phase-a2-contract.md (frozen before running).
Outputs:
  reports/phase-a2-contract[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-a2-contract[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_a2_contract --smoke
  .venv/bin/python -m experiments.phase_a2_contract --workers 5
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
CONTRACT_DOC = ROOT / "docs" / "phase-a2-contract.md"
FRESH_SEEDS = (586, 587, 588, 589, 590)


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    tw0, tc0 = time.perf_counter(), time.process_time()

    # --- World A2 ---
    ta2 = time.perf_counter()
    n_a2 = 64 if smoke else 128
    budget_a2 = 240 if smoke else 420
    fam = P.build_a2_world_family(n=n_a2, seed=seed)
    a2_out = {
        "iso_norm": P.run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed),
        "iso_skewed_norm": P.run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, skewed_sampling=True, step_budget=budget_a2, seed=seed),
        "iso_skewed_unnorm": P.run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=False, skewed_sampling=True, step_budget=budget_a2, seed=seed),
        "iso90_perturbed": P.run_a2_episode(fam["A_A"], fam["A_B90"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed),
        "noniso_W_C_control": P.run_a2_episode(fam["A_A"], fam["A_C"], None, None, use_support_norm=True, step_budget=budget_a2, seed=seed),
        "n1024_scaling_check": {"skipped": True} if smoke else P.run_a2_scaling_n1024(seed=seed),
    }
    a2_wall = time.perf_counter() - ta2

    # --- World A3 ---
    ta3 = time.perf_counter()
    a3_out: dict[str, Any] = {
        "W2_F2_ord_ord": P.run_a3_world("W2_F2_ord_ord", seed=seed, smoke=smoke, lam_reg=0.002),
    }
    if not smoke:
        a3_out["W4_F3_mixed"] = P.run_a3_world("W4_F3_mixed", seed=seed, smoke=False, lam_reg=0.002)
        a3_out["W2_lam0_nullspace_ctrl"] = P.run_a3_world("W2_F2_ord_ord", seed=seed, smoke=False, lam_reg=0.0)
    a3_wall = time.perf_counter() - ta3

    sci = {
        "seed": seed,
        "A2": P.strip_runtime(a2_out),
        "A3": P.strip_runtime(a3_out),
    }
    rt = {
        "seed": seed,
        "worker_wall_seconds": time.perf_counter() - tw0,
        "worker_cpu_seconds": time.process_time() - tc0,
        "worker_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "a2_wall_seconds": a2_wall,
        "a3_wall_seconds": a3_wall,
        "a3_timings": {wn: {"p1_wall_s": d["p1_wall_s"], "arms": {ak: av["wall_s"] for ak, av in d["arms"].items()}} for wn, d in a3_out.items()},
    }
    return seed, sci, rt


def evaluate_bars(per_seed: dict[str, Any], bit_exact: bool, smoke: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    ns = len(seeds)

    # --- A2 metrics ---
    iso = [per_seed[s]["A2"]["iso_norm"] for s in seeds]
    iso_cert_ok = [bool(x["certified"]) and (x["certified_at_step"] or 9999) <= 312 for x in iso]
    iso_rel = [x["rel_acc"] for x in iso]
    iso_ent = [x["ent_acc"] for x in iso]
    iso_unv = [x["cert_snapshot"]["unvisited_f1_at_cert"] if x["cert_snapshot"] else 0.0 for x in iso]
    iso_solve = [x["cert_snapshot"]["goals"]["analogy_solve"] if x["cert_snapshot"] else 0.0 for x in iso]
    iso_beats_dyna = []
    for x in iso:
        if not x["cert_snapshot"]:
            iso_beats_dyna.append(False)
            continue
        g = x["cert_snapshot"]["goals"]
        better_solve = g["analogy_solve"] >= g["dyna_no_analogy_solve"] + 0.10
        better_len = g["mean_dyna_len"] is not None and g["mean_analogy_len"] <= 0.75 * g["mean_dyna_len"]
        iso_beats_dyna.append(better_solve or better_len)

    p90 = [per_seed[s]["A2"]["iso90_perturbed"] for s in seeds]
    p90_cert = [x for x in p90 if x["certified"] and x["s_match"] >= 0.85 and x["cert_snapshot"]]
    p90_solve = [x["cert_snapshot"]["goals"]["analogy_solve"] for x in p90_cert]
    p90_edges = [x["cert_snapshot"]["goals"]["analogy_edges_used"] for x in p90_cert]
    p90_len_rat = [
        x["cert_snapshot"]["goals"]["mean_analogy_len"] / max(1e-6, x["cert_snapshot"]["goals"]["mean_dyna_len"])
        for x in p90_cert if x["cert_snapshot"]["goals"]["mean_dyna_len"] is not None
    ]

    sk_n = [per_seed[s]["A2"]["iso_skewed_norm"] for s in seeds]
    sk_u = [per_seed[s]["A2"]["iso_skewed_unnorm"] for s in seeds]
    sk_n_sm = [x["s_match"] for x in sk_n]
    sk_u_sm = [x["s_match"] for x in sk_u]
    sk_bump_wins = sum(
        1 for n_, u_ in zip(sk_n, sk_u)
        if n_["cert_snapshot"] and u_["cert_snapshot"]
        and n_["cert_snapshot"]["goals"]["mean_bumps"] < u_["cert_snapshot"]["goals"]["mean_bumps"]
    )

    wc = [per_seed[s]["A2"]["noniso_W_C_control"] for s in seeds]
    wc_ok = [(not bool(x["certified"])) and x["false_commits"] == 0 and x["s_match"] < 0.40 for x in wc]

    n1024 = [per_seed[s]["A2"]["n1024_scaling_check"] for s in seeds]
    if smoke:
        n1024_pass = True
        n1024_info: dict[str, Any] = {"skipped_smoke": True}
    else:
        z_ok = [x["zero_anchor"]["rel_acc"] == 1.0 and (not x["zero_anchor"]["certified"]) for x in n1024]
        o_ok = [x["one_anchor"]["certified"] and x["one_anchor"]["s_match"] >= 0.95 and x["one_anchor"]["ent_acc"] >= 0.70 for x in n1024]
        n1024_pass = all(z_ok) and all(o_ok)
        n1024_info = {
            "zero_anchor_ok": sum(z_ok),
            "one_anchor_ok": sum(o_ok),
            "mean_one_anchor_ent": float(np.mean([x["one_anchor"]["ent_acc"] for x in n1024])),
        }

    a2_bars = {
        "A2.1": {
            "pass": (
                all(iso_cert_ok)
                and float(np.mean(iso_rel)) >= 0.98
                and float(np.mean(iso_ent)) >= 0.95
                and float(np.mean(iso_unv)) >= 0.88
                and float(np.mean(iso_solve)) >= 0.95
                and all(iso_beats_dyna)
            ),
            "cert_count": sum(iso_cert_ok),
            "mean_rel": float(np.mean(iso_rel)),
            "mean_ent": float(np.mean(iso_ent)),
            "mean_unvis_f1": float(np.mean(iso_unv)),
            "mean_solve": float(np.mean(iso_solve)),
            "beats_dyna_count": sum(iso_beats_dyna),
        },
        "A2.2": {
            "pass": (
                len(p90_cert) >= max(1, ns - 1)
                and (len(p90_solve) > 0 and float(np.mean(p90_solve)) >= 0.95)
                and (len(p90_edges) > 0 and float(np.mean(p90_edges)) >= 20.0)
                and (len(p90_len_rat) > 0 and float(np.mean(p90_len_rat)) <= 0.80)
            ),
            "cert_count": len(p90_cert),
            "mean_solve": float(np.mean(p90_solve)) if p90_solve else 0.0,
            "mean_analogy_edges": float(np.mean(p90_edges)) if p90_edges else 0.0,
            "mean_len_ratio": float(np.mean(p90_len_rat)) if p90_len_rat else 1.0,
        },
        "A2.3": {
            "pass": (float(np.mean(sk_n_sm)) >= float(np.mean(sk_u_sm)) + 0.02) or (sk_bump_wins >= max(1, ns - 1)),
            "mean_norm_smatch": float(np.mean(sk_n_sm)),
            "mean_unnorm_smatch": float(np.mean(sk_u_sm)),
            "bump_wins": sk_bump_wins,
        },
        "A2.4": {
            "pass": all(wc_ok),
            "false_commits_total": sum(x["false_commits"] for x in wc),
            "max_smatch": float(np.max([x["s_match"] for x in wc])),
        },
        "A2.5": {"pass": n1024_pass, **n1024_info},
    }

    # --- A3 metrics ---
    all_drifts = [
        av["drift"]
        for s in seeds
        for wd in per_seed[s]["A3"].values()
        for av in wd["arms"].values()
    ]
    all_idaw = [
        av["idAw"]
        for s in seeds
        for wn, wd in per_seed[s]["A3"].items()
        if wn != "W2_lam0_nullspace_ctrl"
        for av in wd["arms"].values()
    ]
    w2_ao = [per_seed[s]["A3"]["W2_F2_ord_ord"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
    w2_all = [per_seed[s]["A3"]["W2_F2_ord_ord"]["arms"]["all_at_once_frozen_dock"]["exW"] for s in seeds]

    if smoke:
        a3_bars = {
            "A3.1": {"pass": max(all_drifts) == 0.0 and min(all_idaw) >= 0.99, "max_drift": max(all_drifts), "min_idAw": min(all_idaw)},
            "A3.2": {"pass": True, "smoke_w2_ao": w2_ao, "smoke_w2_all": w2_all},
            "A3.3": {"pass": True, "skipped_smoke": True},
            "A3.4": {"pass": True, "skipped_smoke": True},
            "A3.5": {"pass": True, "skipped_smoke": True},
        }
    else:
        w4_ao = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
        w4_all = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["all_at_once_frozen_dock"]["exW"] for s in seeds]
        w4_loc = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_local_only"]["exW"] for s in seeds]
        w4_pdis = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["all_at_once_proto_distill"]["exW"] for s in seeds]
        w4_avg = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_avg_init"]["exW"] for s in seeds]
        w4_nneg = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_no_neg"]["exW"] for s in seeds]
        lam0_exw = [per_seed[s]["A3"]["W2_lam0_nullspace_ctrl"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
        lam0_rc = [per_seed[s]["A3"]["W2_lam0_nullspace_ctrl"]["arms"]["anchor_outward_kbranch_neg"]["rC"] for s in seeds]

        a3_bars = {
            "A3.1": {
                "pass": max(all_drifts) == 0.0 and min(all_idaw) >= 0.99,
                "max_drift": float(max(all_drifts)),
                "min_idAw": float(min(all_idaw)),
            },
            "A3.2": {
                "pass": (
                    float(np.mean(w2_ao)) >= 0.95
                    and float(np.mean(w4_ao)) >= 0.95
                    and float(np.mean(w2_ao)) - float(np.mean(w2_all)) >= 0.15
                    and float(np.mean(w4_ao)) - float(np.mean(w4_all)) >= 0.15
                    and all(a > b for a, b in zip(w2_ao, w2_all))
                    and all(a > b for a, b in zip(w4_ao, w4_all))
                ),
                "w2_ao_mean": float(np.mean(w2_ao)),
                "w2_all_mean": float(np.mean(w2_all)),
                "w4_ao_mean": float(np.mean(w4_ao)),
                "w4_all_mean": float(np.mean(w4_all)),
            },
            "A3.3": {
                "pass": (
                    float(np.mean(w4_loc)) >= 0.90
                    and float(np.mean(w4_loc)) - float(np.mean(w4_pdis)) >= 0.20
                    and all(a > b for a, b in zip(w4_loc, w4_pdis))
                ),
                "w4_local_only_mean": float(np.mean(w4_loc)),
                "w4_proto_distill_mean": float(np.mean(w4_pdis)),
            },
            "A3.4": {
                "pass": (
                    float(np.mean(w4_ao)) - float(np.mean(w4_nneg)) >= 0.15
                    and all(a > b for a, b in zip(w4_ao, w4_nneg))
                    and float(np.mean(w4_ao)) >= float(np.mean(w4_avg))
                ),
                "w4_ao_mean": float(np.mean(w4_ao)),
                "w4_no_neg_mean": float(np.mean(w4_nneg)),
                "w4_avg_init_mean": float(np.mean(w4_avg)),
            },
            "A3.5": {
                "pass": float(np.mean(lam0_exw)) <= 0.60 and float(np.mean(lam0_rc)) >= 18.0,
                "lam0_exW_mean": float(np.mean(lam0_exw)),
                "lam0_rC_mean": float(np.mean(lam0_rc)),
            },
        }

    a2_pass = bit_exact and all(b["pass"] for b in a2_bars.values())
    a3_pass = bit_exact and all(b["pass"] for b in a3_bars.values())
    return {
        "D1_bit_exact": bit_exact,
        "A2_bars": a2_bars,
        "A3_bars": a3_bars,
        "A2_VERDICT": "CONFIRMED" if a2_pass else "REJECTED",
        "A3_VERDICT": "CONFIRMED" if a3_pass else "REJECTED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Confirmation Contract Phase A.2 (A2 + A3, fresh seeds 586-590)")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke
    seeds = (520,) if smoke else FRESH_SEEDS
    workers = 1 if smoke else min(args.workers, len(seeds))
    name = "phase-a2-contract-smoke" if smoke else "phase-a2-contract"

    t0, c0 = time.perf_counter(), time.process_time()
    per_seed_sci: dict[str, Any] = {}
    per_seed_rt: dict[str, Any] = {}

    if workers == 1:
        for s in seeds:
            sd, sci, rt = _run_seed_worker((s, smoke))
            per_seed_sci[str(sd)] = sci
            per_seed_rt[str(sd)] = rt
            print(f"[A.2] seed {sd} done in {rt['worker_wall_seconds']:.1f}s", flush=True)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sd, sci, rt in ex.map(_run_seed_worker, [(s, smoke) for s in seeds]):
                per_seed_sci[str(sd)] = sci
                per_seed_rt[str(sd)] = rt
                print(f"[A.2] seed {sd} done in {rt['worker_wall_seconds']:.1f}s (cpu={rt['worker_cpu_seconds']:.1f}s)", flush=True)

    # Bit-exact determinism check (re-run seed 586 A2 iso_norm + A3 W2)
    td0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fam_det = P.build_a2_world_family(n=64 if smoke else 128, seed=seeds[0])
    a2_r1 = P.strip_runtime(P.run_a2_episode(fam_det["A_A"], fam_det["A_B"], fam_det["rel_perm_B_to_A"], fam_det["inv_ent_B_to_A"], use_support_norm=True, step_budget=240 if smoke else 420, seed=seeds[0]))
    a2_r2 = P.strip_runtime(P.run_a2_episode(fam_det["A_A"], fam_det["A_B"], fam_det["rel_perm_B_to_A"], fam_det["inv_ent_B_to_A"], use_support_norm=True, step_budget=240 if smoke else 420, seed=seeds[0]))
    a3_r1 = P.strip_runtime(P.run_a3_world("W2_F2_ord_ord", seed=seeds[0], smoke=True, lam_reg=0.002))
    a3_r2 = P.strip_runtime(P.run_a3_world("W2_F2_ord_ord", seed=seeds[0], smoke=True, lam_reg=0.002))
    bit_exact = (a2_r1 == a2_r2) and (a3_r1 == a3_r2)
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
            "phase-a2-contract.md": P.sha256_file(CONTRACT_DOC),
            "phase_a_core.py": P.sha256_file(ROOT / "experiments" / "phase_a_core.py"),
            "phase_a_pilot.py": P.sha256_file(ROOT / "experiments" / "phase_a_pilot.py"),
            "phase_a2_contract.py": P.sha256_file(ROOT / "experiments" / "phase_a2_contract.py"),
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
    print(f"A2_VERDICT: {verdicts['A2_VERDICT']} | A3_VERDICT: {verdicts['A3_VERDICT']}")
    for k, v in verdicts["A2_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")
    for k, v in verdicts["A3_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")


if __name__ == "__main__":
    main()
