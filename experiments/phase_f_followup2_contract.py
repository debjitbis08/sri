"""Targeted Follow-Up Confirmation Contract 2 — Phase F (`F-F5a` Within-Property Centered
Modality-Partitioned CSLB + `F-F5b` Real BlueBirds Crowd via Genuine `observe_round_with_lure` +
`F-F6a` Real Virtual Tools Strictly Tool-Dependent Levels).

Fresh confirmation seeds: `681, 682, 683, 684, 685` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, Phase F.1/F.2/F-F3 `656-670`, Phase F.3 `671-675`, and Phase F.4 `676-680`).
Supports `--smoke-seed 520` for pre-freeze calibration only.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import math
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
from experiments import phase_f3_contract as PF3
from experiments import phase_f4_contract as PF4


CONTRACT_DOC = Path("docs/phase-f-followup2-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-followup2-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-followup2-contract-runtime.json")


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
# F-F5a: Modality-Partitioned CSLB with Within-Property Centered Null Control
# =============================================================================


def run_ff5a_modality_partitioned_cslb(mp_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """Identical vision-only -> material/tactile CSLB protocol as `F5a`, adding within-property
    AUROC (stripping out target-property marginal base-rate prevalence so the shuffled-visual
    null control isolates pure concept-level visual leakage).
    """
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

    def run_arm(closed_world: bool, shuffle_unseen_z: bool = False) -> dict[str, Any]:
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

        unseen_z_order = list(unseen)
        if shuffle_unseen_z:
            sh_rng = np.random.default_rng(seed * 97 + 13)
            sh_rng.shuffle(unseen_z_order)
        for c, c_src in zip(unseen, unseen_z_order):
            id_of[c] = agent.add_perceptual_entity(z_vis[c_src], tag=f"unseen:{c}")

        pos_sc = [agent.core.score_pair(r_map[r], id_of[c], id_of[pn]) for c, r, pn in unseen_pos]
        neg_sc = [agent.core.score_pair(r_map[r], id_of[c], id_of[pn]) for c, r, pn in unseen_neg]
        pooled_auroc = PE.compute_auroc(pos_sc, neg_sc)

        # Within-property AUROC (eliminates target-property base-rate prevalence!)
        pos_by_p: dict[str, list[float]] = collections.defaultdict(list)
        neg_by_p: dict[str, list[float]] = collections.defaultdict(list)
        for (c, r, pn), sc in zip(unseen_pos, pos_sc):
            pos_by_p[pn].append(sc)
        for (c, r, pn), sc in zip(unseen_neg, neg_sc):
            neg_by_p[pn].append(sc)
        per_p_aurocs = [
            PE.compute_auroc(pos_by_p[pn], neg_by_p[pn])
            for pn in sorted(tgt_props)
            if len(pos_by_p[pn]) >= 1 and len(neg_by_p[pn]) >= 1
        ]
        within_prop_auroc = float(np.mean(per_p_aurocs)) if per_p_aurocs else 0.5

        pos_recall = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_sc])) if pos_sc else 0.0
        neg_rej = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in neg_sc])) if neg_sc else 0.0
        return {
            "unseen_cross_modality_auroc": round(pooled_auroc, 6),
            "unseen_within_prop_auroc": round(within_prop_auroc, 6),
            "n_within_prop_eval": len(per_p_aurocs),
            "unseen_pos_recall": round(pos_recall, 6),
            "unseen_neg_rej": round(neg_rej, 6),
        }

    return {
        "unified_core_v0_cross_modal": run_arm(closed_world=False, shuffle_unseen_z=False),
        "closed_world_row_bce_core": run_arm(closed_world=True, shuffle_unseen_z=False),
        "shuffled_visual_null_control": run_arm(closed_world=False, shuffle_unseen_z=True),
    }


# =============================================================================
# F-F5b: Real BlueBirds Crowd Truth Discovery via Genuine `observe_round_with_lure`
# =============================================================================


def run_ff5b_real_bluebirds_crowd(bb: dict[str, Any], seed: int, probe_budget: int = 18) -> dict[str, Any]:
    """Fixes the ad-hoc `dep.pair_llr` bug from F.3 by calling `LureAwareSourceDependenceTracker.observe_round_with_lure`
    with exact `log(1 - c)` disagreement penalty and GLAD empirical wrong-fraction baseline.
    """
    rng = np.random.default_rng(seed * 37 + 601)
    item_ids = list(bb["item_ids"])
    ann_ids = list(bb["ann_ids"])
    gt = bb["gt"]
    annotators = bb["annotators"]
    n_items = len(item_ids)
    n_ann = len(ann_ids)

    order = [item_ids[i] for i in rng.permutation(n_items)]
    votes_mat = np.zeros((n_items, n_ann), dtype=np.float64)
    y_true = np.zeros(n_items, dtype=np.int64)
    for ti, iid in enumerate(order):
        y_true[ti] = int(gt[iid])
        for ai, aid in enumerate(ann_ids):
            votes_mat[ti, ai] = float(annotators[aid][iid])

    mv_preds = (votes_mat.mean(axis=1) >= 0.5).astype(np.int64)
    mv_full_acc = float(np.mean(mv_preds == y_true))
    single_ann_acc = float(np.mean([(votes_mat[:, ai] == y_true).mean() for ai in range(n_ann)]))
    ds_preds = PF3._dawid_skene_em(votes_mat)
    ds_full_acc = float(np.mean(ds_preds == y_true))

    bocpd = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)
    dep = PF.LureAwareSourceDependenceTracker(domain_size=2, copy_rate=0.85, prior_log_odds=-2.8, enable_lure_model=True)

    def predict_log_odds(row_votes: np.ndarray) -> tuple[float, int]:
        lo_total = 0.0
        for ai, aid in enumerate(ann_ids):
            v = int(row_votes[ai])
            # Exact Bayes log-likelihood ratio using BOCPD sensitivity s1=P(v=1|y=1) & specificity s0=P(v=0|y=0),
            # avoiding 39x double-counting of the sample class prior!
            s1 = max(0.05, min(0.95, bocpd.p_hat(aid, 1, optimistic=False)))
            s0 = max(0.05, min(0.95, bocpd.p_hat(aid, 0, optimistic=False)))
            lo = math.log(s1 / (1.0 - s0)) if v == 1 else math.log((1.0 - s1) / s0)
            peers = [ann_ids[aj] for aj in range(n_ann) if aj != ai and int(row_votes[aj]) == v]
            avg_copy = sum(dep.copy_prob(aid, pj) for pj in peers) / max(1.0, float(len(peers)))
            w_eff = 1.0 / (1.0 + 1.5 * avg_copy)
            lo_total += w_eff * lo
        return lo_total, (1 if lo_total >= 0.0 else 0)

    probed_indices: set[int] = set()
    for step_p in range(probe_budget):
        if step_p < 4:
            chosen = step_p
        else:
            chosen = min(
                (i for i in range(n_items) if i not in probed_indices),
                key=lambda i: (abs(predict_log_odds(votes_mat[i])[0]), i),
            )
        probed_indices.add(chosen)
        y_gt = int(y_true[chosen])
        row = votes_mat[chosen]
        s_vals: dict[int, int] = {}
        s_phat: dict[int, float] = {}
        for ai, aid in enumerate(ann_ids):
            v = int(row[ai])
            s_phat[aid] = bocpd.p_hat(aid, y_gt, optimistic=False)
            # Update class-conditional sensitivity (y_gt=1) or specificity (y_gt=0) strictly from probed ground truth
            bocpd.observe(aid, y_gt, v == y_gt)
            s_vals[aid] = v
        wrong_frac = float(np.mean(row != y_gt))
        # Proper Dong (2009) + GLAD lure-aware dependence update from `phase_f_core.py`!
        dep.observe_round_with_lure(
            s_vals,
            y_gt,
            [0, 1],
            source_p_hat=s_phat,
            empirical_wrong_frac=wrong_frac,
        )

    unprobed = [i for i in range(n_items) if i not in probed_indices]
    core_unprobed_preds = np.array([predict_log_odds(votes_mat[i])[1] for i in unprobed], dtype=np.int64)
    core_unprobed_margins = np.array([abs(predict_log_odds(votes_mat[i])[0]) for i in unprobed], dtype=np.float64)
    y_unp = y_true[unprobed]

    core_unprobed_acc = float(np.mean(core_unprobed_preds == y_unp))
    mv_unprobed_acc = float(np.mean(mv_preds[unprobed] == y_unp))
    ds_unprobed_acc = float(np.mean(ds_preds[unprobed] == y_unp))

    n_keep = int(round(0.85 * len(unprobed)))
    keep_idx = np.argsort(-core_unprobed_margins)[:n_keep]
    core_selective_acc_85 = float(np.mean(core_unprobed_preds[keep_idx] == y_unp[keep_idx]))

    rand_probes = set(int(i) for i in rng.choice(n_items, size=probe_budget, replace=False))
    rand_unp = [i for i in range(n_items) if i not in rand_probes]
    r_bocpd = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)
    for pi in sorted(rand_probes):
        yg = int(y_true[pi])
        for ai, aid in enumerate(ann_ids):
            v = int(votes_mat[pi, ai])
            r_bocpd.observe(aid, 0, v == yg)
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


# =============================================================================
# F-F6a: Real Virtual Tools Strictly Tool-Dependent Levels (`noop_solves == False`)
# =============================================================================


def run_ff6a_real_virtual_tools_tool_dependent(vt_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """Same `E1b` real non-convex tool geometry + `SpecificInGoal` counterfactual tool-use as `F6a`,
    filtering strictly to genuinely tool-dependent real Virtual Tools levels (Original + Validation)
    where dropping a tool in an empty corner (`noop`) NEVER solves the puzzle!
    """
    rng = np.random.default_rng(seed * 41 + 701)
    levels = vt_data["levels"]

    # Part 1: identical 11 real non-convex multi-polygon Virtual Tools shapes
    xs = np.linspace(-0.48, 0.48, 25)
    gx, gy = np.meshgrid(xs, xs)
    eval_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    compound_tools: list[tuple[str, list[np.ndarray]]] = []
    for lv in levels:
        for tname, raw_polys in lv["tools"].items():
            if len(raw_polys) >= 2:
                compound_tools.append((f"{lv['name']}:{tname}", PF4._normalize_tool_polys(raw_polys)))

    kbranch_ious: list[float] = []
    convex_ious: list[float] = []
    grid_ious: list[float] = []
    for ti, (_, polys) in enumerate(compound_tools):
        true_sdf = PF4._compound_tool_sdf(eval_pts, polys)
        true_in = true_sdf <= 0.0

        kb = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=220, seed=seed * 53 + ti)
        for pi in np.linspace(0, len(eval_pts) - 1, 6, dtype=int):
            kb.observe(eval_pts[pi], float(true_sdf[pi]))
        for _ in range(18):
            q_next = kb.select_active_probe(eval_pts)
            q_sdf = float(PF4._compound_tool_sdf(q_next.reshape(1, 2), polys)[0])
            kb.observe(q_next, q_sdf)
        kb_in = kb.best_shape.sdf(eval_pts) <= 0.0
        kbranch_ious.append(float(np.sum(kb_in & true_in) / max(1, np.sum(kb_in | true_in))))

        cvx = PE.KBranchImplicitShapeModel(k_branches=1, n_particles=180, seed=seed * 53 + ti + 7)
        for q_obs, y_obs in zip(kb.probes_q, kb.probes_y):
            cvx.observe(q_obs, y_obs)
        cvx_in = cvx.best_shape.sdf(eval_pts) <= 0.0
        convex_ious.append(float(np.sum(cvx_in & true_in) / max(1, np.sum(cvx_in | true_in))))

        grd = PE.GridOccupancyShapeBaseline(grid_n=32, bound=0.5)
        for q_obs, y_obs in zip(kb.probes_q, kb.probes_y):
            grd.observe(q_obs, y_obs)
        grd_in = grd.predict(eval_pts) <= 0.0
        grid_ious.append(float(np.sum(grd_in & true_in) / max(1, np.sum(grd_in | true_in))))

    # Part 2: strictly tool-dependent real `SpecificInGoal` JSON levels (Original + Validation)
    playable_levels = [
        lv for lv in levels
        if lv["gcond"].get("type") == "SpecificInGoal"
        and "Ball" in lv["objects"]
        and "Goal" in lv["objects"]
        and len(lv["tools"]) >= 3
    ]
    tool_dep_levels: list[dict[str, Any]] = []
    for lv in playable_levels:
        sim_check = PF4._VirtualToolsSim(lv, restitution=0.62, impulse_gain=1.0)
        # Reject passively self-solving levels (where no-op corner drop solves under gravity!)
        noop_ok, _, _ = sim_check.rollout(sorted(lv["tools"].keys())[0], 580.0, 580.0)
        if noop_ok:
            continue
        bx, by = sim_check.ball_init
        found = any(
            sim_check.rollout(tn, bx + dx, by + dy)[0]
            for tn in sorted(lv["tools"].keys())
            for dx in (-60, -40, -25, -12, 12, 25, 40, 60)
            for dy in (40, 80, 130, 180)
        )
        if found:
            tool_dep_levels.append(lv)

    max_real_trials = 6
    cf_solved = 0
    cf_trials_used: list[int] = []
    rand_solved = 0
    habit_solved = 0
    noop_solved = 0

    for lv in tool_dep_levels:
        true_rest = float(rng.uniform(0.48, 0.78))
        true_gain = float(rng.uniform(0.80, 1.25))
        env = PF4._VirtualToolsSim(lv, restitution=true_rest, impulse_gain=true_gain)
        tnames = sorted(lv["tools"].keys())
        bx, by = env.ball_init
        gx_c = float(env.goal_center[0])
        pref_side = -1.0 if gx_c >= bx else 1.0

        # Verify no-op under actual hidden physics parameters
        n_ok, _, _ = env.rollout(tnames[0], 580.0, 580.0)
        noop_solved += int(n_ok)

        est_rest = 0.60
        est_gain = 1.00
        tried_actions: list[tuple[str, float, float, float]] = []
        solved_cf = False
        used_t = max_real_trials

        cand_actions: list[tuple[str, float, float]] = [
            (tn, float(dx), float(dy))
            for tn in tnames
            for dx in (-65, -45, -28, -14, 14, 28, 45, 65)
            for dy in (45, 90, 145, 195)
        ]

        for trial in range(max_real_trials):
            cf_sim = PF4._VirtualToolsSim(lv, restitution=est_rest, impulse_gain=est_gain)
            scored_cands = []
            for tn, dx, dy in cand_actions:
                near_tried = any(
                    t_old == tn and abs(dx_old - dx) < 12.0 and abs(dy_old - dy) < 25.0
                    for t_old, dx_old, dy_old, _ in tried_actions
                )
                if near_tried:
                    continue
                ok_cf, dist_cf, _ = cf_sim.rollout(tn, bx + dx, by + dy)
                scored_cands.append((-1000.0 if ok_cf else dist_cf, tn, dx, dy))
            scored_cands.sort(key=lambda t: (round(t[0], 4), t[1], t[2], t[3]))
            _, best_t, best_dx, best_dy = scored_cands[0]

            ok_real, dist_real, final_pos = env.rollout(best_t, bx + best_dx, by + best_dy)
            tried_actions.append((best_t, best_dx, best_dy, dist_real))
            if ok_real:
                solved_cf = True
                used_t = trial + 1
                break

            _, _, pred_pos = cf_sim.rollout(best_t, bx + best_dx, by + best_dy)
            real_disp = abs(float(final_pos[0]) - bx)
            pred_disp = abs(float(pred_pos[0]) - bx)
            if pred_disp > 10.0:
                ratio = max(0.65, min(1.45, real_disp / pred_disp))
                est_gain = float(np.clip(0.5 * est_gain + 0.5 * (est_gain * ratio), 0.70, 1.35))

        cf_solved += int(solved_cf)
        cf_trials_used.append(used_t)

        r_ok = False
        for _ in range(max_real_trials):
            rt = tnames[int(rng.integers(0, len(tnames)))]
            rx = float(rng.uniform(40.0, env.dims[0] - 40.0))
            ry = float(rng.uniform(40.0, env.dims[1] - 40.0))
            if env.rollout(rt, rx, ry)[0]:
                r_ok = True
                break
        rand_solved += int(r_ok)

        h_ok = False
        for jitter_i in range(max_real_trials):
            hdx = pref_side * (25.0 + 4.0 * jitter_i)
            hdy = 90.0 + 6.0 * (jitter_i % 3)
            if env.rollout(tnames[0], bx + hdx, by + hdy)[0]:
                h_ok = True
                break
        habit_solved += int(h_ok)

    n_td = max(1, len(tool_dep_levels))
    return {
        "n_real_compound_tools": len(compound_tools),
        "kbranch_mean_iou": round(float(np.mean(kbranch_ious)), 6),
        "single_convex_hull_mean_iou": round(float(np.mean(convex_ious)), 6),
        "grid_occupancy_mean_iou": round(float(np.mean(grid_ious)), 6),
        "n_tool_dependent_levels": len(tool_dep_levels),
        "noop_solve_rate": round(noop_solved / n_td, 6),
        "unified_cf_active_solve_rate": round(cf_solved / n_td, 6),
        "unified_cf_mean_trials": round(float(np.mean(cf_trials_used)), 4),
        "random_tool_placement_solve_rate": round(rand_solved / n_td, 6),
        "single_tool_fixed_habit_solve_rate": round(habit_solved / n_td, 6),
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    mp_data = PFD.load_modality_partitioned_cslb(pz_vis=24)
    bb_data = PFD.load_bluebirds()
    vt_data = PFD.load_virtual_tools_levels()
    ff5a = run_ff5a_modality_partitioned_cslb(mp_data, seed)
    ff5b = run_ff5b_real_bluebirds_crowd(bb_data, seed, probe_budget=18)
    ff6a = run_ff6a_real_virtual_tools_tool_dependent(vt_data, seed)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "FF5a": ff5a,
        "FF5b": ff5b,
        "FF6a": ff6a,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    a_core = [s["FF5a"]["unified_core_v0_cross_modal"] for s in per_seed]
    a_cw = [s["FF5a"]["closed_world_row_bce_core"] for s in per_seed]
    a_null = [s["FF5a"]["shuffled_visual_null_control"] for s in per_seed]
    b_res = [s["FF5b"] for s in per_seed]
    c_res = [s["FF6a"] for s in per_seed]

    ff5a_pass = (
        all(c["unseen_cross_modality_auroc"] >= 0.84 and c["unseen_within_prop_auroc"] >= 0.82 for c in a_core)
        and float(np.mean([c["unseen_cross_modality_auroc"] for c in a_core])) >= 0.87
        and all(c["unseen_pos_recall"] - cw["unseen_pos_recall"] >= 0.10 for c, cw in zip(a_core, a_cw))
        and all(abs(nl["unseen_within_prop_auroc"] - 0.50) <= 0.12 and (c["unseen_cross_modality_auroc"] - nl["unseen_cross_modality_auroc"] >= 0.30) for c, nl in zip(a_core, a_null))
    )
    ff5b_pass = (
        all(r["bocpd_sybil_evoi_unprobed_acc"] >= 0.84 for r in b_res)
        and float(np.mean([r["bocpd_sybil_evoi_unprobed_acc"] for r in b_res])) >= 0.87
        and all(r["bocpd_sybil_evoi_unprobed_acc"] - r["majority_vote_unprobed_acc"] >= 0.06 for r in b_res)
        and float(np.mean([r["bocpd_sybil_evoi_selective85_acc"] for r in b_res])) >= 0.90
        and all(r["bocpd_and_dep_bytes"] <= 40960 for r in b_res)
    )
    ff6a_pass = (
        all(r["kbranch_mean_iou"] >= 0.65 and r["kbranch_mean_iou"] - r["single_convex_hull_mean_iou"] >= 0.10 and r["kbranch_mean_iou"] - r["grid_occupancy_mean_iou"] >= 0.40 for r in c_res)
        and all(r["n_tool_dependent_levels"] >= 8 and r["noop_solve_rate"] == 0.0 and r["unified_cf_active_solve_rate"] >= 0.80 and r["unified_cf_active_solve_rate"] - r["random_tool_placement_solve_rate"] >= 0.30 and r["unified_cf_active_solve_rate"] - r["single_tool_fixed_habit_solve_rate"] >= 0.25 for r in c_res)
    )
    return {
        "DET_F2_bit_exact": bit_exact,
        "FF5a_modality_partitioned_cslb": ff5a_pass,
        "FF5b_real_bluebirds_crowd": ff5b_pass,
        "FF6a_real_virtual_tools": ff6a_pass,
        "FF5a_VERDICT": "CONFIRMED" if (bit_exact and ff5a_pass) else "REJECTED",
        "FF5b_VERDICT": "CONFIRMED" if (bit_exact and ff5b_pass) else "REJECTED",
        "FF6a_VERDICT": "CONFIRMED" if (bit_exact and ff6a_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[681, 682, 683, 684, 685])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK F-FOLLOWUP2 (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"FF5a": res["FF5a"], "FF5b": res["FF5b"], "FF6a": res["FF6a"]}, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    mp_meta = PFD.load_modality_partitioned_cslb(pz_vis=24)
    bb_meta = PFD.load_bluebirds()
    vt_meta = PFD.load_virtual_tools_levels()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    bit_exact = PC.canonical_json_bytes({"seed": raw_results[0]["seed"], "FF5a": raw_results[0]["FF5a"], "FF5b": raw_results[0]["FF5b"], "FF6a": raw_results[0]["FF6a"]}) == PC.canonical_json_bytes({"seed": replay0["seed"], "FF5a": replay0["FF5a"], "FF5b": replay0["FF5b"], "FF6a": replay0["FF6a"]})

    per_seed_sci = [{"seed": r["seed"], "FF5a": r["FF5a"], "FF5b": r["FF5b"], "FF6a": r["FF6a"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f_followup2_confirmation_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {**mp_meta["csv_hashes"], **bb_meta["sha256"], **vt_meta["sha256"]},
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)
    runtime_payload = {
        "schema_version": "phase_f_followup2_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_followup2_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f-followup2-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f_followup2_contract.py": PFD.file_sha256(Path("experiments/phase_f_followup2_contract.py")),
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

    print(f"PHASE F FOLLOW-UP 2 COMPLETE | FF5a={verdicts['FF5a_VERDICT']} | FF5b={verdicts['FF5b_VERDICT']} | FF6a={verdicts['FF6a_VERDICT']} | DET_F2={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
