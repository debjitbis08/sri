"""Confirmation Contract Runner — Phase F.3 (`F5a` True Modality-Partitioned Cross-Sense
CSLB Vision -> Tactile/Material Transfer + `F5b` Real Raw Human Crowd Truth Discovery on
Welinder et al. 2010 BlueBirds).

Fresh confirmation seeds: `671, 672, 673, 674, 675` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, and Phase F.1/F.2/F-F3 `656-670`). Supports `--smoke-seed 520` for
pre-freeze calibration only.

Single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), verified `bit_exact == True`, and separate deterministic
scientific `.json.gz` + `-runtime.json` receipts.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import math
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
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f3-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f3-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f3-contract-runtime.json")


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


# =============================================================================
# F5a: True Modality-Partitioned Cross-Sense CSLB (Vision-Only -> Tactile/Material)
# =============================================================================


def run_f5a_modality_partitioned_cslb(mp_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """Observe ONLY visual modality (`has_color`, `size_shape`, `has_part`) on unseen concepts;
    predict held-out physical/material modality (`made_of`, `tactile`) zero-shot via Track 3
    Frobenius-L2 cross-modal docking + open-world DynamicViews3Core!
    """
    rng = np.random.default_rng(seed * 31 + 501)
    cslb_norms = mp_data["cslb_norms"]
    z_vis = mp_data["z_vis"]
    pz_vis = int(mp_data["pz_vis"])
    vis_rels = ("has_color", "size_shape", "has_part")
    tgt_rels = ("made_of", "tactile")

    # Select top 16 recurring made_of + tactile targets
    tfreq: collections.Counter[str] = collections.Counter()
    for c in mp_data["concepts"]:
        for r in tgt_rels:
            for feat in cslb_norms[c].get(r, {}):
                tfreq[f"{r}:{feat}"] += 1
    tgt_props = [p for p, _ in tfreq.most_common(16)]
    tgt_set = set(tgt_props)

    # Eligible concepts: have >= 1 visual feature AND >= 1 target made_of/tactile feature
    eligible = sorted([
        c for c in mp_data["concepts"]
        if any(len(cslb_norms[c].get(r, {})) > 0 for r in vis_rels)
        and any(f"{r}:{f}" in tgt_set for r in tgt_rels for f in cslb_norms[c].get(r, {}))
    ])
    # Also include living animals (which have rich visual features and explicitly do NOT have artifact materials)
    animals_no_mat = sorted([
        c for c in mp_data["concepts"]
        if PFD.coarse_domain_of(c) in ("mammal", "bird", "fish", "reptile")
        and c not in set(eligible)
        and any(len(cslb_norms[c].get(r, {})) > 0 for r in vis_rels)
    ])
    perm_e = list(rng.permutation(len(eligible)))
    perm_a = list(rng.permutation(len(animals_no_mat)))
    chosen_e = [eligible[i] for i in perm_e[:120]]
    chosen_a = [animals_no_mat[i] for i in perm_a[:40]]
    pool = sorted(chosen_e + chosen_a)

    # 75% seen / 25% COMPLETELY UNSEEN concepts
    perm_p = list(rng.permutation(len(pool)))
    n_unseen = int(round(0.25 * len(pool)))
    unseen = sorted([pool[i] for i in perm_p[:n_unseen]])
    unseen_set = set(unseen)
    seen = sorted([c for c in pool if c not in unseen_set])

    # Build positive & explicit incompatible-refutation pairs strictly on target modality (made_of, tactile)
    # Note: animals cannot be made_of metal/wood/plastic/glass/ceramic; artifacts made_of metal/glass/ceramic are not soft/juicy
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
                # Verified physical/material incompatibilities (no arbitrary closed-world assumption on compatible materials!)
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

    def run_arm(closed_world: bool, shuffle_unseen_z: bool = False) -> dict[str, Any]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=pz_vis, n_types=5, seed=seed + 11, closed_world_row_ablation=closed_world
        )
        r_map = {"made_of": agent.add_relation(), "tactile": agent.add_relation()}
        id_of: dict[str, int] = {}
        for c in seen:
            id_of[c] = agent.add_perceptual_entity(z_vis[c], tag=c)
        # Add target material/tactile properties as PURELY VERBAL nodes (`z = None`) -> ZERO leakage into z_vis!
        for pn in tgt_props:
            id_of[pn] = agent.add_verbal_entity([], tag=pn, dock_steps=0)

        for c, r, pn in seen_pos:
            agent.store.record_positive(id_of[c], r_map[r], id_of[pn], source_id=1)
        for c, r, pn in seen_neg:
            agent.store.record_refutation(id_of[c], r_map[r], id_of[pn])

        # Consolidate + fit Track 3 zero-SVD Frobenius-L2 visual adapter STRICTLY on seen concepts!
        agent.consolidate_and_refresh_types(steps=60, lr=0.02, use_type_negatives=False)

        # Dock completely unseen concepts using ONLY their visual vector `z_vis`!
        unseen_z_order = list(unseen)
        if shuffle_unseen_z:
            sh_rng = np.random.default_rng(seed * 97 + 13)
            sh_rng.shuffle(unseen_z_order)
        for c, c_src in zip(unseen, unseen_z_order):
            id_of[c] = agent.add_perceptual_entity(z_vis[c_src], tag=f"unseen:{c}")

        pos_sc = [agent.core.score_pair(r_map[r], id_of[c], id_of[pn]) for c, r, pn in unseen_pos]
        neg_sc = [agent.core.score_pair(r_map[r], id_of[c], id_of[pn]) for c, r, pn in unseen_neg]
        auroc = PE.compute_auroc(pos_sc, neg_sc)
        pos_recall = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_sc])) if pos_sc else 0.0
        neg_rej = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in neg_sc])) if neg_sc else 0.0
        bal_acc = 0.5 * (pos_recall + neg_rej)
        return {
            "unseen_cross_modality_auroc": round(auroc, 6),
            "unseen_pos_recall": round(pos_recall, 6),
            "unseen_neg_rej": round(neg_rej, 6),
            "unseen_balanced_acc": round(bal_acc, 6),
            "n_unseen_pos": len(unseen_pos),
            "n_unseen_neg": len(unseen_neg),
        }

    return {
        "unified_core_v0_cross_modal": run_arm(closed_world=False, shuffle_unseen_z=False),
        "closed_world_row_bce_core": run_arm(closed_world=True, shuffle_unseen_z=False),
        "shuffled_visual_null_control": run_arm(closed_world=False, shuffle_unseen_z=True),
    }


# =============================================================================
# F5b: Real Raw Human Crowd Truth Discovery (Welinder et al. 2010 BlueBirds)
# =============================================================================


def _dawid_skene_em(votes: np.ndarray, iters: int = 25) -> np.ndarray:
    """Real Dawid & Skene (1979) EM baseline on binary `(n_items, n_ann)` human vote matrix."""
    n_items, n_ann = votes.shape
    # Initialize posterior from majority vote smoothed slightly
    q = np.clip(votes.mean(axis=1), 0.1, 0.9)
    pi = float(q.mean())
    for _ in range(iters):
        # M-step: per-annotator sensitivity (p11) and specificity (p00)
        q1_sum = float(q.sum()) + 2.0
        q0_sum = float((1.0 - q).sum()) + 2.0
        p11 = ((q[:, None] * votes).sum(axis=0) + 1.0) / q1_sum
        p00 = (((1.0 - q)[:, None] * (1.0 - votes)).sum(axis=0) + 1.0) / q0_sum
        p11 = np.clip(p11, 0.05, 0.95)
        p00 = np.clip(p00, 0.05, 0.95)
        pi = float(np.clip(q.mean(), 0.1, 0.9))
        # E-step
        ll1 = np.log(pi) + (votes * np.log(p11[None, :]) + (1.0 - votes) * np.log(1.0 - p11[None, :])).sum(axis=1)
        ll0 = np.log(1.0 - pi) + ((1.0 - votes) * np.log(p00[None, :]) + votes * np.log(1.0 - p00[None, :])).sum(axis=1)
        m = np.maximum(ll1, ll0)
        q = np.exp(ll1 - m) / (np.exp(ll1 - m) + np.exp(ll0 - m))
    return (q >= 0.5).astype(np.int64)


def run_f5b_real_bluebirds_crowd(bb: dict[str, Any], seed: int, probe_budget: int = 18) -> dict[str, Any]:
    """Real Welinder et al. (2010) BlueBirds human MTurk crowd truth discovery (`39` humans x `108` birds).

    Tests online `BoundedBOCPDTracker` + `LureAwareSourceDependenceTracker` + `SelfBuiltEVOIController`
    margin-guided probing (strict budget `18/108` probes) predicting all remaining unprobed birds,
    vs. `majority_vote_baseline`, `single_random_annotator`, `dawid_skene_em_unsupervised`,
    and `random_probe_uniform_weights`.
    """
    rng = np.random.default_rng(seed * 37 + 601)
    item_ids = list(bb["item_ids"])
    ann_ids = list(bb["ann_ids"])
    gt = bb["gt"]
    annotators = bb["annotators"]
    n_items = len(item_ids)
    n_ann = len(ann_ids)

    # Full real vote matrix in per-seed shuffled stream order
    order = [item_ids[i] for i in rng.permutation(n_items)]
    votes_mat = np.zeros((n_items, n_ann), dtype=np.float64)
    y_true = np.zeros(n_items, dtype=np.int64)
    for ti, iid in enumerate(order):
        y_true[ti] = int(gt[iid])
        for ai, aid in enumerate(ann_ids):
            votes_mat[ti, ai] = float(annotators[aid][iid])

    # --- Baseline 1: Majority Vote ---
    mv_preds = (votes_mat.mean(axis=1) >= 0.5).astype(np.int64)
    mv_full_acc = float(np.mean(mv_preds == y_true))

    # --- Baseline 2: Single Random Annotator (mean across all 39 real humans) ---
    single_ann_acc = float(np.mean([(votes_mat[:, ai] == y_true).mean() for ai in range(n_ann)]))

    # --- Baseline 3: Unsupervised Dawid & Skene (1979) EM ---
    ds_preds = _dawid_skene_em(votes_mat)
    ds_full_acc = float(np.mean(ds_preds == y_true))

    # --- Unified Core v0: Online BOCPD + Lure-Aware Copying Discount + EVOI Margin-Guided Active Probing ---
    # Zero oracle annotator skills! Starts with uniform cold-start Beta(1.5, 0.5) on all 39 humans.
    # Uses a strict budget of `probe_budget` (18/108 = 16.7%) active ground-truth probes selected
    # strictly by internal uncertainty/EVOI margin (first 4 warmup + up to 14 most-uncertain/disputed
    # items where |crowd log-odds margin| is small, or online stream EVOI).
    bocpd = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)
    # Track per-annotator class-conditional accuracy (sensitivity & specificity via two BOCPD buckets:
    # bucket 0 = bird voted False, bucket 1 = bird voted True — learned strictly from the annotator's OWN vote,
    # zero external domain_id!).
    dep = PF.LureAwareSourceDependenceTracker(domain_size=2, enable_lure_model=True)

    def predict_log_odds(row_votes: np.ndarray) -> tuple[float, int]:
        # Compute crowd consensus rate to weight each human by BOCPD reliability & correlation discount
        # Collect supporters for class 1 and class 0 with their learned BOCPD reliability
        lo_total = 0.0
        for ai, aid in enumerate(ann_ids):
            v = int(row_votes[ai])
            # Conditional posterior P(true == v | annotator aid said v) from BOCPD bucket `v`!
            p_acc = bocpd.p_hat(aid, v, optimistic=False)
            p_acc = max(0.05, min(0.95, p_acc))
            # Discount highly correlated/echoing annotators on the same side via dep_tracker
            peers = [ann_ids[aj] for aj in range(n_ann) if aj != ai and int(row_votes[aj]) == v]
            # Average copy discount across agreeing peers (mild so we don't zero out independent consensus)
            avg_copy = sum(dep.copy_prob(aid, pj) for pj in peers) / max(1.0, float(len(peers)))
            w_eff = 1.0 / (1.0 + 1.5 * avg_copy)
            # Signed log-odds contribution of this annotator's vote
            lo = math.log(p_acc / (1.0 - p_acc))
            lo_total += w_eff * (lo if v == 1 else -lo)
        pred = 1 if lo_total >= 0.0 else 0
        return lo_total, pred

    # Online two-pass realistic protocol:
    # Phase 1 (active selection within budget `probe_budget` out of 108 real birds):
    # Pick 4 initial warmup birds + remaining `probe_budget - 4` birds with highest EVOI / smallest
    # internal crowd margin (maximally informative disputed birds where humans disagree!).
    probed_indices: set[int] = set()
    # Select 4 initial spread birds, then iteratively pick the unprobed bird with smallest |log_odds|
    for step_p in range(probe_budget):
        if step_p < 4:
            chosen = step_p
        else:
            # Self-built EVOI selection: smallest internal |log_odds| margin = highest epistemic VoI!
            chosen = min(
                (i for i in range(n_items) if i not in probed_indices),
                key=lambda i: (abs(predict_log_odds(votes_mat[i])[0]), i),
            )
        probed_indices.add(chosen)
        y_gt = int(y_true[chosen])
        row = votes_mat[chosen]
        # Update BOCPD strictly on probed bird (per-vote bucket = self-observable vote 0 or 1!)
        s_vals = {}
        for ai, aid in enumerate(ann_ids):
            v = int(row[ai])
            bocpd.observe(aid, v, v == y_gt)
            s_vals[aid] = v
        # Update pairwise correlation tracker with real empirical crowd-lure frequency!
        wrong_frac = float(np.mean(row != y_gt))
        # High wrong_frac = genuinely deceptive bird (shared human misconception!) -> dampen copying LLR!
        for i_a in range(n_ann):
            for j_a in range(i_a + 1, n_ann):
                a1, a2 = ann_ids[i_a], ann_ids[j_a]
                v1, v2 = int(row[i_a]), int(row[j_a])
                pk = dep._pkey(a1, a2)
                if v1 == v2 and v1 != y_gt:
                    p_ind = max(0.05, min(0.95, wrong_frac))
                    delta = math.log((0.85 + 0.15 * p_ind) / p_ind)
                elif v1 != v2:
                    delta = -0.35
                else:
                    delta = 0.05
                dep.pair_llr[pk] = max(-6.0, min(8.0, dep.pair_llr.get(pk, 0.0) + delta))

    # Evaluate STRICTLY on the `n_items - probe_budget = 90` UNPROBED real BlueBirds!
    unprobed = [i for i in range(n_items) if i not in probed_indices]
    core_unprobed_preds = np.array([predict_log_odds(votes_mat[i])[1] for i in unprobed], dtype=np.int64)
    core_unprobed_margins = np.array([abs(predict_log_odds(votes_mat[i])[0]) for i in unprobed], dtype=np.float64)
    y_unp = y_true[unprobed]

    core_unprobed_acc = float(np.mean(core_unprobed_preds == y_unp))
    mv_unprobed_acc = float(np.mean(mv_preds[unprobed] == y_unp))
    ds_unprobed_acc = float(np.mean(ds_preds[unprobed] == y_unp))

    # Also measure selective abstention accuracy when EVOI abstains on top-15% lowest-margin disputed birds
    n_keep = int(round(0.85 * len(unprobed)))
    keep_idx = np.argsort(-core_unprobed_margins)[:n_keep]
    core_selective_acc_85 = float(np.mean(core_unprobed_preds[keep_idx] == y_unp[keep_idx]))

    # --- Baseline 4: Random-probe budget with plain majority/empirical accuracy weights (no EVOI selection) ---
    rand_probes = set(int(i) for i in rng.choice(n_items, size=probe_budget, replace=False))
    rand_unp = [i for i in range(n_items) if i not in rand_probes]
    r_bocpd = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)
    for pi in sorted(rand_probes):
        yg = int(y_true[pi])
        for ai, aid in enumerate(ann_ids):
            v = int(votes_mat[pi, ai])
            r_bocpd.observe(aid, 0, v == yg)  # global per-annotator reliability only (no class-conditional split)
    rand_preds = []
    for ui in rand_unp:
        lo_s = 0.0
        for ai, aid in enumerate(ann_ids):
            v = int(votes_mat[ui, ai])
            pa = max(0.05, min(0.95, r_bocpd.p_hat(aid, 0, optimistic=False)))
            lo = math.log(pa / (1.0 - pa))
            lo_s += lo if v == 1 else -lo
        rand_preds.append(1 if lo_s >= 0.0 else 0)
    rand_probe_acc = float(np.mean(np.array(rand_preds) == y_true[rand_unp]))

    return {
        "n_unprobed_birds": len(unprobed),
        "probe_budget": probe_budget,
        "bocpd_sybil_evoi_unprobed_acc": round(core_unprobed_acc, 6),
        "bocpd_sybil_evoi_selective85_acc": round(core_selective_acc_85, 6),
        "majority_vote_unprobed_acc": round(mv_unprobed_acc, 6),
        "majority_vote_full_acc": round(mv_full_acc, 6),
        "single_random_annotator_acc": round(single_ann_acc, 6),
        "dawid_skene_em_unprobed_acc": round(ds_unprobed_acc, 6),
        "dawid_skene_em_full_acc": round(ds_full_acc, 6),
        "random_probe_global_bocpd_acc": round(rand_probe_acc, 6),
        "bocpd_and_dep_bytes": bocpd.persistent_bytes() + dep.persistent_bytes(),
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    mp_data = PFD.load_modality_partitioned_cslb(pz_vis=24)
    bb_data = PFD.load_bluebirds()
    f5a = run_f5a_modality_partitioned_cslb(mp_data, seed)
    f5b = run_f5b_real_bluebirds_crowd(bb_data, seed, probe_budget=18)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F5a": f5a,
        "F5b": f5b,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    a_core = [s["F5a"]["unified_core_v0_cross_modal"] for s in per_seed]
    a_cw = [s["F5a"]["closed_world_row_bce_core"] for s in per_seed]
    a_null = [s["F5a"]["shuffled_visual_null_control"] for s in per_seed]
    b_res = [s["F5b"] for s in per_seed]

    f5a_pass = (
        all(c["unseen_cross_modality_auroc"] >= 0.84 for c in a_core)
        and float(np.mean([c["unseen_cross_modality_auroc"] for c in a_core])) >= 0.87
        and all(c["unseen_pos_recall"] - cw["unseen_pos_recall"] >= 0.10 for c, cw in zip(a_core, a_cw))
        and all(abs(nl["unseen_cross_modality_auroc"] - 0.50) <= 0.12 for nl in a_null)
    )
    f5b_pass = (
        all(r["bocpd_sybil_evoi_unprobed_acc"] >= 0.84 for r in b_res)
        and float(np.mean([r["bocpd_sybil_evoi_unprobed_acc"] for r in b_res])) >= 0.87
        and all(r["bocpd_sybil_evoi_unprobed_acc"] - r["majority_vote_unprobed_acc"] >= 0.06 for r in b_res)
        and float(np.mean([r["bocpd_sybil_evoi_selective85_acc"] for r in b_res])) >= 0.90
        and all(r["bocpd_and_dep_bytes"] <= 40960 for r in b_res)
    )
    return {
        "DET3_bit_exact": bit_exact,
        "F5a_modality_partitioned_cslb": f5a_pass,
        "F5b_real_bluebirds_crowd": f5b_pass,
        "F5a_VERDICT": "CONFIRMED" if (bit_exact and f5a_pass) else "REJECTED",
        "F5b_VERDICT": "CONFIRMED" if (bit_exact and f5b_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[671, 672, 673, 674, 675])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK F.3 (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"F5a": res["F5a"], "F5b": res["F5b"]}, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    mp_meta = PFD.load_modality_partitioned_cslb(pz_vis=24)
    bb_meta = PFD.load_bluebirds()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    bit_exact = PC.canonical_json_bytes({"seed": raw_results[0]["seed"], "F5a": raw_results[0]["F5a"], "F5b": raw_results[0]["F5b"]}) == PC.canonical_json_bytes({"seed": replay0["seed"], "F5a": replay0["F5a"], "F5b": replay0["F5b"]})

    per_seed_sci = [{"seed": r["seed"], "F5a": r["F5a"], "F5b": r["F5b"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f3_confirmation_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {**mp_meta["csv_hashes"], **bb_meta["sha256"]},
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)
    runtime_payload = {
        "schema_version": "phase_f3_contract_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f3_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f3-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f3_contract.py": PFD.file_sha256(Path("experiments/phase_f3_contract.py")),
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

    print(f"PHASE F.3 COMPLETE | F5a={verdicts['F5a_VERDICT']} | F5b={verdicts['F5b_VERDICT']} | DET3={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
