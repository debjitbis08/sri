"""Targeted Follow-Up Contract Runner — Phase F (`F-F3`, Fresh Seeds `666–670`).

Re-tests `F3` (`F3.1–F3.3`) identically on 5 fresh unused seeds (`666–670`) after the
2-line parsimony-retention fix in `OperatorResponseTypeClusterer.fit_from_core`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_f2_contract as PF2
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f-followup-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-followup-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-followup-contract-runtime.json")


def _run_f3_worker(seed: int) -> dict[str, Any]:
    PF2._pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    data = PFD.load_cslb_and_mcrae(pz=32)
    f3 = PF2.run_f3_seed(data, seed)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F3": f3,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[666, 667, 668, 669, 670])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    PF2._pin_single_thread()
    wall_start = time.perf_counter()
    seeds = list(args.seeds)

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_f3_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_f3_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    bit_exact = PC.canonical_json_bytes({"seed": raw_results[0]["seed"], "F3": raw_results[0]["F3"]}) == PC.canonical_json_bytes({"seed": replay0["seed"], "F3": replay0["F3"]})

    per_seed = [{"seed": r["seed"], "F3": r["F3"]} for r in raw_results]
    f3_et = [s["F3"]["emergent_typing"] for s in per_seed]
    f3_bo = [s["F3"]["unlabeled_bocpd"] for s in per_seed]
    f3_sy = [s["F3"]["lure_aware_sybil_defense"] for s in per_seed]
    f3_eq = [s["F3"]["reversible_eq_quotients"] for s in per_seed]
    f3_ev = [s["F3"]["self_built_evoi"] for s in per_seed]

    b1 = all(
        et["category_mistake_recall"] >= 0.90
        and et["valid_query_accept_rate"] >= 0.90
        and bo["emergent_domain_bocpd_route_acc"] >= 0.90
        and bo["emergent_domain_bocpd_route_acc"] - bo["global_trust_no_type_buckets_route_acc"] >= 0.30
        and bo["post_drift_switch_acc"] >= 0.90
        for et, bo in zip(f3_et, f3_bo)
    )
    b2 = all(
        sy["lure_aware_indep_misconception_copy_prob"] <= 0.40
        and sy["lure_aware_rare_sybil_copy_prob"] >= 0.95
        and sy["uniform_dong_indep_misconception_copy_prob"] >= 0.90
        for sy in f3_sy
    )
    b3 = all(
        eq["synonyms_preserved_rate"] == 1.0
        and eq["reversible_homonym_clean_split_rate"] == 1.0
        and eq["irreversible_homonym_clean_rate"] == 0.0
        and eq["reversible_c3_retract_split_rate"] == 1.0
        and eq["irreversible_c3_retract_rate"] == 0.0
        and ev["decision_accuracy"] >= 0.95
        for eq, ev in zip(f3_eq, f3_ev)
    )
    verdict = "CONFIRMED" if (bit_exact and b1 and b2 and b3) else "REJECTED"
    verdicts = {
        "DET_F_bit_exact": bit_exact,
        "F_F3_bars": {"F-F3.1": b1, "F-F3.2": b2, "F-F3.3": b3},
        "F_F3_VERDICT": verdict,
    }

    sci_payload = {
        "schema_version": "phase_f_followup_contract_v1",
        "seeds": seeds,
        "verdicts": verdicts,
        "per_seed": per_seed,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)
    runtime_payload = {
        "schema_version": "phase_f_followup_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_followup_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": PF2._git_info(),
        "source_hashes": {
            "phase-f-followup-contract.md": PFD.file_sha256(CONTRACT_DOC),
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_followup_contract.py": PFD.file_sha256(Path("experiments/phase_f_followup_contract.py")),
        },
        "scientific_report": str(SCIENTIFIC_REPORT),
        "scientific_report_sha256": sci_sha256,
        "bit_exact": bit_exact,
        "wall_seconds_total": wall_total,
        "aggregate_worker_cpu_seconds": agg_cpu,
        "det_replay_wall_seconds": det_wall_s,
        "max_worker_peak_rss_mib": max_rss,
    }
    RUNTIME_REPORT.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"PHASE F FOLLOW-UP COMPLETE | F-F3={verdict} | DET_F={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    for s in per_seed:
        et = s["F3"]["emergent_typing"]
        bo = s["F3"]["unlabeled_bocpd"]
        sy = s["F3"]["lure_aware_sybil_defense"]
        eq = s["F3"]["reversible_eq_quotients"]
        ev = s["F3"]["self_built_evoi"]
        print(f"s{s['seed']}: cat={et['category_mistake_recall']:.3f} val={et['valid_query_accept_rate']:.3f} bocpd={bo['emergent_domain_bocpd_route_acc']:.3f}/{bo['global_trust_no_type_buckets_route_acc']:.3f} drift={bo['post_drift_switch_acc']:.3f} lure={sy['lure_aware_indep_misconception_copy_prob']:.3f}/{sy['lure_aware_rare_sybil_copy_prob']:.4f} eq={eq['reversible_homonym_clean_split_rate']:.2f} evoi={ev['decision_accuracy']:.2f}")


if __name__ == "__main__":
    main()
