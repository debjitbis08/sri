"""Targeted Follow-Up Confirmation Contract 3 — Phase F (`F-F5a-MC` Modality-Partitioned
CSLB Vision -> Tactile/Material Transfer with 20-Shuffle Monte Carlo Within-Property Null Control).

Fresh confirmation seeds: `686, 687, 688, 689, 690` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, and Phase F `656-685`).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import resource
import subprocess
import time
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f-followup3-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-followup3-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-followup3-contract-runtime.json")


def _pin_single_thread() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def run_ff5a_mc(mp_data: dict[str, Any], seed: int, n_null_shuffles: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 31 + 501)
    cslb_norms = mp_data["cslb_norms"]
    z_vis = mp_data["z_vis"]
    pz_vis = int(mp_data["pz_vis"])
    vis_rels = ("has_color", "size_shape", "has_part")
    tgt_rels = ("made_of", "tactile")

    tfreq: collections.Counter[str] = collections.Counter()
    for c in mp_data["concepts"]:
        for r in tgt_rels:
            for feat in cslb_norms[c].get(r, {}):
                tfreq[f"{r}:{feat}"] += 1
    tgt_props = [p for p, _ in tfreq.most_common(16)]
    tgt_set = set(tgt_props)

    eligible = sorted([
        c for c in mp_data["concepts"]
        if any(len(cslb_norms[c].get(r, {})) > 0 for r in vis_rels)
        and any(f"{r}:{f}" in tgt_set for r in tgt_rels for f in cslb_norms[c].get(r, {}))
    ])
    animals_no_mat = sorted([
        c for c in mp_data["concepts"]
        if PFD.coarse_domain_of(c) in ("mammal", "bird", "fish", "reptile")
        and c not in set(eligible)
        and any(len(cslb_norms[c].get(r, {})) > 0 for r in vis_rels)
    ])
    perm_e = list(rng.permutation(len(eligible)))
    perm_a = list(rng.permutation(len(animals_no_mat)))
    pool = sorted([eligible[i] for i in perm_e[:120]] + [animals_no_mat[i] for i in perm_a[:40]])

    perm_p = list(rng.permutation(len(pool)))
    n_unseen = int(round(0.25 * len(pool)))
    unseen = sorted([pool[i] for i in perm_p[:n_unseen]])
    unseen_set = set(unseen)
    seen = sorted([c for c in pool if c not in unseen_set])

    def pairs_for(clist: list[str]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
        pos_l: list[tuple[str, str, str]] = []
        neg_l: list[tuple[str, str, str]] = []
        for c in clist:
            c_pos = set()
            for r in tgt_rels:
                for f in cslb_norms[c].get(r, {}):
                    pn = f"{r}:{f}"
                    if pn in tgt_set:
                        pos_l.append((c, r, pn))
                        c_pos.add((r, pn))
            dom = PFD.coarse_domain_of(c)
            for pn in tgt_props:
                r, f = pn.split(":", 1)
                if (r, pn) in c_pos:
                    continue
                if dom in ("mammal", "bird", "fish", "reptile") and r == "made_of":
                    neg_l.append((c, r, pn))
                elif dom == "fruit_veg" and r == "made_of" and f in ("made_of_metal", "made_of_wood", "made_of_plastic", "made_of_glass", "made_of_leather", "made_of_ceramic_china_clay_porcelain"):
                    neg_l.append((c, r, pn))
                elif dom == "artifact" and r == "tactile" and f in ("is_juicy", "is_slimy", "is_wet"):
                    neg_l.append((c, r, pn))
                elif dom == "artifact" and r == "made_of" and f in ("made_of_cotton", "made_of_fabric_cloth_material", "made_of_leather") and any(
                    ("made_of", f"made_of:{m}") in c_pos for m in ("made_of_metal", "made_of_glass", "made_of_ceramic_china_clay_porcelain")
                ):
                    neg_l.append((c, r, pn))
                elif dom == "artifact" and r == "made_of" and f in ("made_of_metal", "made_of_glass", "made_of_wood") and any(
                    ("made_of", f"made_of:{m}") in c_pos for m in ("made_of_cotton", "made_of_fabric_cloth_material")
                ):
                    neg_l.append((c, r, pn))
        return pos_l, neg_l

    seen_pos, seen_neg = pairs_for(seen)
    unseen_pos, unseen_neg = pairs_for(unseen)

    def eval_unseen(agent: PF.UnifiedCoreV0, r_map: dict[str, int], id_of: dict[str, int], mapping: dict[str, int]) -> tuple[float, float, float, float]:
        pos_sc = [agent.core.score_pair(r_map[r], mapping[c], id_of[pn]) for c, r, pn in unseen_pos]
        neg_sc = [agent.core.score_pair(r_map[r], mapping[c], id_of[pn]) for c, r, pn in unseen_neg]
        pooled = PE.compute_auroc(pos_sc, neg_sc)
        pos_by_p: dict[str, list[float]] = collections.defaultdict(list)
        neg_by_p: dict[str, list[float]] = collections.defaultdict(list)
        for (c, r, pn), sc in zip(unseen_pos, pos_sc):
            pos_by_p[pn].append(sc)
        for (c, r, pn), sc in zip(unseen_neg, neg_sc):
            neg_by_p[pn].append(sc)
        per_p = [
            PE.compute_auroc(pos_by_p[pn], neg_by_p[pn])
            for pn in sorted(tgt_props)
            if len(pos_by_p[pn]) >= 1 and len(neg_by_p[pn]) >= 1
        ]
        wprop = float(np.mean(per_p)) if per_p else 0.5
        rec = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_sc])) if pos_sc else 0.0
        rej = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in neg_sc])) if neg_sc else 0.0
        return pooled, wprop, rec, rej

    def fit_and_eval(closed_world: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=pz_vis, n_types=5, seed=seed + 11, closed_world_row_ablation=closed_world
        )
        r_map = {"made_of": agent.add_relation(), "tactile": agent.add_relation()}
        id_of: dict[str, int] = {}
        for c in seen:
            id_of[c] = agent.add_perceptual_entity(z_vis[c], tag=c)
        for pn in tgt_props:
            id_of[pn] = agent.add_verbal_entity([], tag=pn, dock_steps=0)
        for c, r, pn in seen_pos:
            agent.store.record_positive(id_of[c], r_map[r], id_of[pn], source_id=1)
        for c, r, pn in seen_neg:
            agent.store.record_refutation(id_of[c], r_map[r], id_of[pn])
        agent.consolidate_and_refresh_types(steps=60, lr=0.02, use_type_negatives=False)

        unseen_ids = {c: agent.add_perceptual_entity(z_vis[c], tag=f"unseen:{c}") for c in unseen}
        pooled, wprop, rec, rej = eval_unseen(agent, r_map, id_of, unseen_ids)
        arm = {
            "unseen_cross_modality_auroc": round(pooled, 6),
            "unseen_within_prop_auroc": round(wprop, 6),
            "unseen_pos_recall": round(rec, 6),
            "unseen_neg_rej": round(rej, 6),
        }
        if closed_world:
            return arm, None

        # 20-permutation Monte Carlo visual null control (permutes unseen z_vis slots!)
        sh_rng = np.random.default_rng(seed * 97 + 13)
        null_pooled_list = []
        null_wprop_list = []
        for _ in range(n_null_shuffles):
            perm_u = list(unseen)
            sh_rng.shuffle(perm_u)
            sh_map = {c: unseen_ids[c_src] for c, c_src in zip(unseen, perm_u)}
            np_a, nw_a, _, _ = eval_unseen(agent, r_map, id_of, sh_map)
            null_pooled_list.append(np_a)
            null_wprop_list.append(nw_a)
        null_arm = {
            "n_null_shuffles": n_null_shuffles,
            "mc_null_pooled_auroc": round(float(np.mean(null_pooled_list)), 6),
            "mc_null_within_prop_auroc": round(float(np.mean(null_wprop_list)), 6),
            "mc_null_within_prop_std": round(float(np.std(null_wprop_list)), 6),
        }
        return arm, null_arm

    ow_arm, null_arm = fit_and_eval(closed_world=False)
    cw_arm, _ = fit_and_eval(closed_world=True)
    return {
        "unified_core_v0_cross_modal": ow_arm,
        "closed_world_row_bce_core": cw_arm,
        "shuffled_visual_mc_null_control": null_arm,
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    mp_data = PFD.load_modality_partitioned_cslb(pz_vis=24)
    res = run_ff5a_mc(mp_data, seed, n_null_shuffles=20)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "FF5a_MC": res,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    a_core = [s["FF5a_MC"]["unified_core_v0_cross_modal"] for s in per_seed]
    a_cw = [s["FF5a_MC"]["closed_world_row_bce_core"] for s in per_seed]
    a_null = [s["FF5a_MC"]["shuffled_visual_mc_null_control"] for s in per_seed]

    ff5a_pass = (
        all(c["unseen_cross_modality_auroc"] >= 0.84 and c["unseen_within_prop_auroc"] >= 0.82 for c in a_core)
        and float(np.mean([c["unseen_cross_modality_auroc"] for c in a_core])) >= 0.87
        and all(c["unseen_pos_recall"] - cw["unseen_pos_recall"] >= 0.10 for c, cw in zip(a_core, a_cw))
        and all(abs(nl["mc_null_within_prop_auroc"] - 0.50) <= 0.08 and (c["unseen_within_prop_auroc"] - nl["mc_null_within_prop_auroc"] >= 0.30) for c, nl in zip(a_core, a_null))
    )
    return {
        "DET_F3_bit_exact": bit_exact,
        "FF5a_MC_modality_partitioned_cslb": ff5a_pass,
        "FF5a_MC_VERDICT": "CONFIRMED" if (bit_exact and ff5a_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[686, 687, 688, 689, 690])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK F-FOLLOWUP3 (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps(res["FF5a_MC"], indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    mp_meta = PFD.load_modality_partitioned_cslb(pz_vis=24)

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    bit_exact = PC.canonical_json_bytes({"seed": raw_results[0]["seed"], "FF5a_MC": raw_results[0]["FF5a_MC"]}) == PC.canonical_json_bytes({"seed": replay0["seed"], "FF5a_MC": replay0["FF5a_MC"]})

    per_seed_sci = [{"seed": r["seed"], "FF5a_MC": r["FF5a_MC"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f_followup3_confirmation_contract_v1",
        "seeds": seeds,
        "dataset_hashes": mp_meta["csv_hashes"],
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)
    runtime_payload = {
        "schema_version": "phase_f_followup3_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_followup3_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f-followup3-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f_followup3_contract.py": PFD.file_sha256(Path("experiments/phase_f_followup3_contract.py")),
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

    print(f"PHASE F FOLLOW-UP 3 COMPLETE | FF5a_MC={verdicts['FF5a_MC_VERDICT']} | DET_F3={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
