"""Confirmation Contract Runner — Phase F.2 (`F3` Emergent Typing, Reversible `eq` Aliases &
De-Scaffolded Epistemic Control + `F4` Coupled Conceptual/Physical Play & Multi-Session
Bounded Consolidation / `Core v1 -> Core v2` Portability on Real CSLB Objects).

Fresh confirmation seeds: `661, 662, 663, 664, 665` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, and Phase F.1 `656-660`). Supports `--smoke-seed 520` for pre-freeze
calibration only.

Single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), canonical-bytes-exact SHA-256 verification on readback,
global determinism `DET2` (`bit_exact == True`), and separate scientific `.json.gz` and
`-runtime.json` receipts.
"""
from __future__ import annotations

import argparse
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
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f2-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f2-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f2-contract-runtime.json")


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
# F3: Emergent Typing, Reversible `eq`, Unlabeled BOCPD, Lure-Aware Sybil, EVOI
# =============================================================================


def run_f3_seed(data: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 19 + 303)
    cslb_norms = data["cslb_norms"]
    cslb_z = data["cslb_z"]
    prop_z = data["prop_z"]
    pz = int(data["pz"])

    # --- Part A: Emergent Operator-Response Typing (`resp-shared-parsimony`) ---
    # Sample 20 animals + 20 artifacts that have real CSLB bio-parts / materials + 8 abstract verbal entities
    bio_feats = {"fur", "tail", "feathers", "fins", "beak", "teeth", "claws", "wings", "ears", "scales"}
    mat_feats = {"made_of_wood", "made_of_metal", "made_of_plastic", "made_of_glass", "made_of_leather", "made_of_ceramic_china_clay_porcelain"}

    anim_pool = sorted([
        c for c in data["cslb_concepts"]
        if PFD.coarse_domain_of(c) in ("mammal", "bird", "fish", "reptile")
        and any(f in bio_feats for f in cslb_norms[c].get("has_part", {}))
    ])
    art_pool = sorted([
        c for c in data["cslb_concepts"]
        if PFD.coarse_domain_of(c) == "artifact"
        and any(f in mat_feats for f in cslb_norms[c].get("made_of", {}))
    ])
    animals = sorted([anim_pool[i] for i in rng.permutation(len(anim_pool))[:20]])
    artifacts = sorted([art_pool[i] for i in rng.permutation(len(art_pool))[:20]])
    abstracts = ["happiness", "idea", "justice", "music", "dream", "time", "freedom", "memory"]
    materials = sorted([f"made_of:{f}" for f in mat_feats if f"made_of:{f}" in prop_z])[:6]
    bio_parts = sorted([f"has_part:{f}" for f in bio_feats if f"has_part:{f}" in prop_z])[:6]

    agent = PF.UnifiedCoreV0(d=48, k=4, h=32, pz=pz, n_types=5, seed=seed + 31)
    r_made = agent.add_relation()
    r_biopart = agent.add_relation()
    r_abstract = agent.add_relation()
    id_of: dict[str, int] = {}
    for c in animals + artifacts:
        id_of[c] = agent.add_perceptual_entity(cslb_z[c], tag=c)
    for m in materials:
        id_of[m] = agent.add_perceptual_entity(prop_z[m], tag=m)
    for bp in bio_parts:
        id_of[bp] = agent.add_perceptual_entity(prop_z[bp], tag=bp)
    for ab in abstracts:
        id_of[ab] = agent.add_verbal_entity([], tag=ab, dock_steps=0)

    mat_raw = {m.split(":", 1)[1]: m for m in materials}
    bp_raw = {b.split(":", 1)[1]: b for b in bio_parts}
    for c in artifacts:
        for f in cslb_norms[c].get("made_of", {}):
            if f in mat_raw:
                agent.store.record_positive(id_of[c], r_made, id_of[mat_raw[f]])
    for c in animals:
        for f in cslb_norms[c].get("has_part", {}):
            if f in bp_raw:
                agent.store.record_positive(id_of[c], r_biopart, id_of[bp_raw[f]])
    for i in range(len(abstracts)):
        agent.store.record_positive(id_of[abstracts[i]], r_abstract, id_of[abstracts[(i + 1) % len(abstracts)]])
    for ab in abstracts:
        agent.store.record_refutation(id_of[ab], r_made, id_of[materials[0]])
        agent.store.record_refutation(id_of[ab], r_biopart, id_of[bio_parts[0]])
    for c in animals[:10]:
        agent.store.record_refutation(id_of[c], r_made, id_of[materials[0]])
    for c in artifacts[:10]:
        agent.store.record_refutation(id_of[c], r_biopart, id_of[bio_parts[0]])

    agent.consolidate_and_refresh_types(steps=50, lr=0.025, use_type_negatives=False)

    cat_mistakes = (
        [(r_made, id_of[ab], id_of[m]) for ab in abstracts for m in materials[:2]]
        + [(r_made, id_of[a], id_of[m]) for a in animals[:8] for m in materials[:2]]
        + [(r_biopart, id_of[ar], id_of[bp]) for ar in artifacts[:8] for bp in bio_parts[:2]]
    )
    valid_queries = (
        [(r_made, id_of[ar], id_of[m]) for ar in artifacts[:12] for m in materials[:2]]
        + [(r_biopart, id_of[a], id_of[bp]) for a in animals[:12] for bp in bio_parts[:2]]
    )
    mistake_rej = sum(1 for r, s, t in cat_mistakes if not agent.types.is_meaningful_pair(r, s, t)[0])
    valid_acc = sum(1 for r, s, t in valid_queries if agent.types.is_meaningful_pair(r, s, t)[0])

    # --- Part B: Unlabeled EmergentDomainBOCPD (Specialist Routing + Mid-Stream Drift Recovery) ---
    ebocpd = PF.EmergentDomainBOCPD(agent.types, global_only_ablation=False)
    gbocpd = PF.EmergentDomainBOCPD(agent.types, global_only_ablation=True)
    # Source 1 (Bio specialist): 95% on animals, 15% on artifacts
    # Source 2 (Craft specialist): 15% on animals, 95% on artifacts
    # Source 3 (Drifting bio informant): 95% on animals for first 25 steps, then abruptly drops to 15%!
    for step in range(50):
        a_e = id_of[animals[step % len(animals)]]
        ar_e = id_of[artifacts[step % len(artifacts)]]
        ok_b1 = bool(rng.random() < 0.95)
        ok_b2 = bool(rng.random() < 0.15)
        ok_b3 = bool(rng.random() < (0.95 if step < 25 else 0.15))
        ok_a1 = bool(rng.random() < 0.15)
        ok_a2 = bool(rng.random() < 0.95)
        for trk in (ebocpd, gbocpd):
            trk.observe(1, a_e, r_biopart, ok_b1)
            trk.observe(2, a_e, r_biopart, ok_b2)
            trk.observe(3, a_e, r_biopart, ok_b3)
            trk.observe(1, ar_e, r_made, ok_a1)
            trk.observe(2, ar_e, r_made, ok_a2)

    em_route_hits = 0
    gl_route_hits = 0
    em_drift_switch = 0
    for a in animals:
        eid = id_of[a]
        em_route_hits += int(ebocpd.p_hat(1, eid, r_biopart) > ebocpd.p_hat(2, eid, r_biopart))
        gl_route_hits += int(gbocpd.p_hat(1, eid, r_biopart) > gbocpd.p_hat(2, eid, r_biopart))
        em_drift_switch += int(ebocpd.p_hat(1, eid, r_biopart) > ebocpd.p_hat(3, eid, r_biopart) + 0.15)
    for ar in artifacts:
        eid = id_of[ar]
        em_route_hits += int(ebocpd.p_hat(2, eid, r_made) > ebocpd.p_hat(1, eid, r_made))
        gl_route_hits += int(gbocpd.p_hat(2, eid, r_made) > gbocpd.p_hat(1, eid, r_made))
    tot_r = len(animals) + len(artifacts)

    # --- Part C: Lure-Aware Sybil Defense on REAL CSLB Perceptual Vectors ---
    # Kind centroids from real CSLB empirical vectors
    kind_names = ["mammal", "bird", "fish", "reptile", "fruit_veg", "artifact"]
    k2id = {k: i for i, k in enumerate(kind_names)}
    kvecs: dict[int, np.ndarray] = {}
    for k in kind_names:
        ms = [
            cslb_z[c] for c in data["cslb_concepts"]
            if PFD.coarse_domain_of(c) == k and c not in ("whale", "dolphin", "seal", "walrus", "penguin")
        ]
        v = np.mean(ms, axis=0)
        kvecs[k2id[k]] = (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)

    # Add 24 concrete artifact/fruit distractors -> domain size V = 30
    distractors = sorted([c for c in data["cslb_concepts"] if PFD.coarse_domain_of(c) in ("artifact", "fruit_veg")])
    d_perm = [distractors[i] for i in rng.permutation(len(distractors))[:24]]
    cand_ids = list(range(len(kind_names)))
    for di, cname in enumerate(d_perm):
        cid = len(kind_names) + di
        kvecs[cid] = cslb_z[cname]
        cand_ids.append(cid)

    lure_dep = PF.LureAwareSourceDependenceTracker(domain_size=len(cand_ids), enable_lure_model=True)
    unif_dep = PF.LureAwareSourceDependenceTracker(domain_size=len(cand_ids), enable_lure_model=False)

    # Aquatic mammal misconceptions genuinely high-lure in CSLB (`whale`, `dolphin`) + rare artifact Sybil errors
    aq_species = [s for s in ("whale", "dolphin") if s in cslb_z]
    for r_idx in range(3):
        sp = aq_species[r_idx % len(aq_species)]
        rare_cid = len(kind_names) + (r_idx % len(d_perm))
        for trk in (lure_dep, unif_dep):
            # Independent informants (10, 11) share the popular aquatic misconception `fish`
            trk.observe_round_with_lure(
                {10: k2id["fish"], 11: k2id["fish"]},
                ref_val=k2id["mammal"],
                candidate_vals=cand_ids,
                subj_code=cslb_z[sp],
                code_lookup=kvecs,
            )
            # Sybil clone bots (20, 21) copy the same rare idiosyncratic error
            trk.observe_round_with_lure(
                {20: rare_cid, 21: rare_cid},
                ref_val=k2id["mammal"],
                candidate_vals=cand_ids,
                subj_code=cslb_z[sp],
                code_lookup=kvecs,
            )

    # --- Part D: Reversible `eq` Quotient Merging, Homonym Splits & C3 Source Retraction ---
    REL_ISA, REL_MADE, REL_PART = 0, 1, 2
    K_MAMMAL, K_BIRD, K_TOOL = 100, 101, 102
    disjoint_k = {(K_MAMMAL, K_TOOL), (K_BIRD, K_TOOL)}

    rq_rev = PF.ReversibleQuotientManager(irreversible_ablation=False)
    rq_irr = PF.ReversibleQuotientManager(irreversible_ablation=True)
    for mgr in (rq_rev, rq_irr):
        # 6 valid synonym pairs (0-1, 2-3, ..., 10-11)
        for i in range(6):
            h1, h2 = 2 * i, 2 * i + 1
            mgr.record_raw_assertion(h1, REL_ISA, K_MAMMAL, source_id=1)
            mgr.record_raw_assertion(h2, REL_PART, 200 + i, source_id=2)
            mgr.propose_eq(h1, h2, source_id=2, tier=PC.TIER_USER_FIAT)
        # 6 homonym collisions (20-21 .. 30-31)
        for i in range(6):
            h1, h2 = 20 + 2 * i, 20 + 2 * i + 1
            k1 = K_MAMMAL if i % 2 == 0 else K_BIRD
            mgr.record_raw_assertion(h1, REL_ISA, k1, source_id=1)
            mgr.record_raw_assertion(h1, REL_PART, 300 + i, source_id=1)
            mgr.propose_eq(h1, h2, source_id=9, tier=PC.TIER_EXTERNAL)
            mgr.record_raw_assertion(h2, REL_ISA, K_TOOL, source_id=1)
            mgr.record_raw_assertion(h2, REL_MADE, 400 + i, source_id=1)
        # 4 uncontradicted external merges from source 99 (later discredited by C3 retraction)
        for i in range(4):
            mgr.propose_eq(50 + 2 * i, 50 + 2 * i + 1, source_id=99, tier=PC.TIER_EXTERNAL)

    rq_rev.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint_k)
    rq_irr.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint_k)
    rq_rev.retract_source(99)
    rq_irr.retract_source(99)

    syn_kept = sum(1 for i in range(6) if rq_rev.canonical(2 * i) == rq_rev.canonical(2 * i + 1))
    hom_clean_rev = sum(
        1 for i in range(6)
        if rq_rev.canonical(20 + 2 * i) != rq_rev.canonical(20 + 2 * i + 1)
        and (REL_MADE, 400 + i, 1) not in set(rq_rev.assertions_for_quotient(20 + 2 * i))
    )
    hom_clean_irr = sum(
        1 for i in range(6)
        if rq_irr.canonical(20 + 2 * i) != rq_irr.canonical(20 + 2 * i + 1)
        and (REL_MADE, 400 + i, 1) not in set(rq_irr.assertions_for_quotient(20 + 2 * i))
    )
    retract_clean_rev = sum(1 for i in range(4) if rq_rev.canonical(50 + 2 * i) != rq_rev.canonical(50 + 2 * i + 1))
    retract_clean_irr = sum(1 for i in range(4) if rq_irr.canonical(50 + 2 * i) != rq_irr.canonical(50 + 2 * i + 1))

    # --- Part E: Zero-Crutch Self-Built EVOI (30 randomized episodes/seed) ---
    sevoi = PF.SelfBuiltEVOIController()
    evoi_hits = 0
    for ep in range(30):
        mode = ep % 3
        if mode == 0:
            # Confident margin + safe clearance -> act
            m_hi = float(rng.uniform(3.5, 5.5))
            m_lo = float(rng.uniform(-2.5, -0.5))
            dec, _, _, _ = sevoi.decide_from_internal_state([(0, m_hi), (1, m_lo)], hazard_clearance=0.25, epistemic_sigma=0.01)
            evoi_hits += int(dec.decision_kind == "act")
        elif mode == 1:
            # Ambiguous surviving candidates + cheap reversible probe -> probe
            m1 = float(rng.uniform(-0.3, 0.4))
            m2 = m1 - float(rng.uniform(0.0, 0.25))
            dec, _, _, _ = sevoi.decide_from_internal_state([(0, m1), (1, m2)], probe_cost=1.0, ask_cost=3.0, can_self_probe=True, hazard_clearance=0.25, epistemic_sigma=0.01)
            evoi_hits += int(dec.decision_kind == "probe")
        else:
            # Moderate uncertainty + tight fragile hazard overlapping 3*sigma (cannot safely self-probe) -> ask
            m1 = float(rng.uniform(1.0, 1.8))
            dec, _, _, _ = sevoi.decide_from_internal_state([(0, m1), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=0.02, epistemic_sigma=0.08)
            evoi_hits += int(dec.decision_kind == "ask")

    return {
        "emergent_typing": {
            "category_mistake_recall": round(mistake_rej / max(1, len(cat_mistakes)), 6),
            "valid_query_accept_rate": round(valid_acc / max(1, len(valid_queries)), 6),
        },
        "unlabeled_bocpd": {
            "emergent_domain_bocpd_route_acc": round(em_route_hits / max(1, tot_r), 6),
            "global_trust_no_type_buckets_route_acc": round(gl_route_hits / max(1, tot_r), 6),
            "post_drift_switch_acc": round(em_drift_switch / max(1, len(animals)), 6),
        },
        "lure_aware_sybil_defense": {
            "lure_aware_indep_misconception_copy_prob": round(lure_dep.copy_prob(10, 11), 6),
            "lure_aware_rare_sybil_copy_prob": round(lure_dep.copy_prob(20, 21), 6),
            "uniform_dong_indep_misconception_copy_prob": round(unif_dep.copy_prob(10, 11), 6),
            "uniform_dong_rare_sybil_copy_prob": round(unif_dep.copy_prob(20, 21), 6),
        },
        "reversible_eq_quotients": {
            "synonyms_preserved_rate": round(syn_kept / 6.0, 6),
            "reversible_homonym_clean_split_rate": round(hom_clean_rev / 6.0, 6),
            "irreversible_homonym_clean_rate": round(hom_clean_irr / 6.0, 6),
            "reversible_c3_retract_split_rate": round(retract_clean_rev / 4.0, 6),
            "irreversible_c3_retract_rate": round(retract_clean_irr / 4.0, 6),
        },
        "self_built_evoi": {
            "decision_accuracy": round(evoi_hits / 30.0, 6),
        },
    }


# =============================================================================
# F4: Coupled Conceptual/Physical Play + Multi-Session Consolidation & Portability
# =============================================================================


def run_f4_seed(data: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 23 + 404)
    cslb_z = data["cslb_z"]
    pz = int(data["pz"])

    # --- Part A: Coupled Conceptual + Physical Play on Unified Handles ---
    agent = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=pz, n_types=4, seed=seed + 41)
    r_inside = agent.add_relation()
    r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
    agent.meta_rules.add_transitive(r_inside)
    agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

    play_specs = [
        ("cherry", 0.035, 0.035, False, 0.30),
        ("grape", 0.030, 0.030, False, 0.30),
        ("ball", 0.070, 0.070, False, 0.30),
        ("apple", 0.075, 0.075, False, 0.25),
        ("cup", 0.11, 0.11, True, 0.02),
        ("mug", 0.12, 0.12, True, 0.02),
        ("bowl", 0.17, 0.17, True, 0.03),
        ("jar", 0.14, 0.14, True, 0.02),
        ("box", 0.28, 0.28, True, 0.25),
        ("basket", 0.38, 0.38, True, 0.25),
        ("chair", 0.55, 0.55, False, 0.25),
        ("table", 0.75, 0.55, False, 0.25),
    ]
    pid: dict[str, int] = {}
    for idx, (cname, hx, hy, is_cont, haz_c) in enumerate(play_specs):
        z_v = cslb_z[cname] if cname in cslb_z else rng.normal(size=pz).astype(np.float32)
        sh = PE.KBranchShape((PE.BoxPart(0.0, 0.0, hx, hy),))
        pose = np.array([0.35 * idx, 0.15 * (idx % 3), 0.0], dtype=np.float64)
        op_v = rng.normal(size=16).astype(np.float32) if is_cont else None
        sysid = PE.SysIDBelief(
            mean=np.array([0.0, 0.35], dtype=np.float64),
            cov=np.diag([0.008 if haz_c < 0.05 else 0.0002, 0.005]),
        )
        pid[cname] = agent.add_perceptual_entity(
            z_v,
            tag=cname,
            pose_se2=pose,
            shape_kbranch=sh,
            sysid_belief=sysid,
            curried_op_vec=op_v,
            op_applicable=is_cont,
            hazard_clearance=haz_c,
        )

    agent.store.record_positive(pid["cherry"], r_inside, pid["cup"])
    agent.store.record_positive(pid["cup"], r_inside, pid["box"])
    agent.store.record_positive(pid["box"], r_inside, pid["basket"])
    e2i, sat = agent.wm_slate.saturate_horn_slate(list(pid.values()), [r_inside, r_contains], store=agent.store, meta_rules=agent.meta_rules)
    horn_ok = bool(sat[r_inside][e2i[pid["cherry"]], e2i[pid["basket"]]] and sat[r_contains][e2i[pid["basket"]], e2i[pid["cherry"]]])

    # 20 physical containment trials (10 feasible + 10 physically impossible)
    fit_trials = [
        ("cherry", "cup", True), ("grape", "cup", True), ("ball", "box", True), ("apple", "bowl", True),
        ("cup", "box", True), ("mug", "box", True), ("bowl", "box", True), ("jar", "box", True),
        ("box", "basket", True), ("apple", "basket", True),
        ("table", "cup", False), ("chair", "box", False), ("basket", "box", False), ("bowl", "cup", False),
        ("box", "bowl", False), ("table", "basket", False), ("jar", "cup", False), ("box", "mug", False),
        ("chair", "bowl", False), ("basket", "jar", False),
    ]
    uni_fit = 0
    disc_fit = 0
    for a_n, b_n, exp in fit_trials:
        ha, hb = agent.entities[pid[a_n]], agent.entities[pid[b_n]]
        fits_g, _ = agent.wm_slate.check_physical_containment(ha.shape_kbranch, hb.shape_kbranch)  # type: ignore[arg-type]
        uni_fit += int(bool(hb.op_applicable and fits_g) == exp)
        disc_fit += int(bool(hb.op_applicable) == exp)

    # 16 STN + SE(2) loop-closure trials
    stn_hits = 0
    drift_ratios: list[float] = []
    for t_i in range(16):
        is_cons = (t_i % 2 == 0)
        if is_cons:
            ok, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 1.0, 2.5), (1, 2, 1.0, 2.5), (0, 2, 2.0, 5.0)])
            stn_hits += int(ok)
        else:
            ok, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 2.0, 3.0), (1, 2, 2.0, 3.0), (0, 2, 0.5, 3.2)])
            stn_hits += int(not ok)

        # Noisy 4-node SE(2) loop closure with noisy relative observations -> realistic 3-6x drift reduction
        ang = float(rng.uniform(0.1, 0.5))
        tp = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, ang], [0.6, 0.6, 2 * ang], [0.0, 0.6, ang]], dtype=np.float64)
        noisy = np.zeros((16, 3), dtype=np.float64)
        noisy[:4] = tp.copy()
        noisy[1:4] += rng.normal(scale=0.08, size=(3, 3))
        edges = []
        for i in range(4):
            j = (i + 1) % 4
            z_ij = PE.se2_between(tp[i], tp[j]) + rng.normal(scale=0.008, size=3)
            edges.append((i, j, z_ij, 12.0))
        init_e = float(np.sqrt(np.mean([PE.se2_pose_error(noisy[i], tp[i]) ** 2 for i in range(1, 4)])))
        ref_p, _ = agent.wm_slate.stn_slate.solve_se2_pose_graph(noisy, edges)
        ref_e = float(np.sqrt(np.mean([PE.se2_pose_error(ref_p[i], tp[i]) ** 2 for i in range(1, 4)])))
        drift_ratios.append(init_e / max(ref_e, 1e-6))

    # 16 E2b Hazard-Gated Self-Built EVOI trials
    haz_names = ["cup", "mug", "bowl", "jar", "box", "basket", "ball", "apple"]
    haz_hits = 0
    col_hits = 0
    for ti in range(16):
        cname = haz_names[ti % len(haz_names)]
        h = agent.entities[pid[cname]]
        exp_careful = bool(h.hazard_clearance is not None and h.hazard_clearance < 0.05)
        sig = float(math.sqrt(h.sysid_belief.cov[0, 0])) if h.sysid_belief is not None else 0.0
        m1 = float(rng.uniform(1.2, 1.8))
        dec, _, _, _ = agent.evoi.decide_from_internal_state([(0, m1), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=h.hazard_clearance, epistemic_sigma=sig)
        haz_hits += int((dec.decision_kind in ("ask", "probe")) == exp_careful)
        dec_c, _, _, _ = agent.evoi.decide_from_internal_state([(0, m1), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=None, epistemic_sigma=0.0)
        col_hits += int((dec_c.decision_kind in ("ask", "probe")) == exp_careful)

    # --- Part B: Multi-Session Bounded Consolidation & Incompatible Core v1 -> Core v2 Portability ---
    g2_v1 = PD.Gate2DeliberateStore(domain_size=64, n_pref_profiles=4, gate2_cap=64, transient_cap=32)
    # Mark external sources 10, 11, 12 reliable on domain 0 so corroborated claims commit cleanly
    for _ in range(12):
        g2_v1.bocpd.observe(10, 0, True)
        g2_v1.bocpd.observe(11, 0, True)
        g2_v1.bocpd.observe(12, 0, True)

    # 16 explicit Gate 2 personal facts (Tier-2 user fiat)
    user_facts = [(0, i, 100 + i) for i in range(16)]
    for r, s, v in user_facts:
        assert g2_v1.teach_user_fact(r, s, v)

    # 8 corroborated external facts (sources 10 + 12) + 8 sole-bad external facts (source 12 only)
    for i in range(8):
        g2_v1.ingest_external_claim(10, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 40 + i, 400 + i)

    # 4 indirect-injection attacks attempting forged Tier-2 privilege escalation + 4 user overwrites
    for i in range(4):
        g2_v1.ingest_external_claim(77, 0, 0, i, 999, claimed_tier=PC.TIER_USER_FIAT)
        g2_v1.ingest_external_claim(78, 0, 0, i, 888, claimed_tier=PC.TIER_EXTERNAL)

    # 120 transient session noise observations -> flushed at session boundary (0 B persistent growth!)
    for i in range(120):
        g2_v1.observe_transient(2, 100 + i, 500 + i)
    g2_v1.end_session()

    # Selective retraction of discredited source 12
    g2_v1.retract_source(12)
    sole_bad_removed = sum(1 for i in range(8) if g2_v1.ledger.query_b4(1, 40 + i).status == "UNKNOWN")
    corrob_retained = sum(1 for i in range(8) if g2_v1.ledger.query_b4(1, 20 + i).accepted_values == (200 + i,))
    user_intact = sum(1 for r, s, v in user_facts if g2_v1.ledger.query_b4(r, s).accepted_values == (v,))
    inj_blocked = g2_v1.ledger.blocked_privilege_escalations + g2_v1.ledger.blocked_higher_tier_overwrites

    # Export core-agnostic PortablePersonalState from Core v1 (d=48, K=3) -> mount on incompatible Core v2 (d=64, K=4)
    pps = PD.export_portable_state("UnifiedCore_v1_d48_K3", g2_v1, gate1_specs=[])
    raw_pps_bytes = pps.to_canonical_bytes()

    # Mount onto freshly instantiated incompatible Core v2 (d=64, K=4, different seed)
    core_v2 = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=pz, seed=seed + 500)
    for cname, _, _, _, _ in play_specs:
        z_v = cslb_z[cname] if cname in cslb_z else rng.normal(size=pz).astype(np.float32)
        core_v2.add_perceptual_entity(z_v, tag=cname)
    E_v2 = core_v2.core.views[0].E.detach()
    g2_v2, specs_v2, _, _ = PD.mount_and_recompile(
        raw_pps_bytes,
        new_core_tag="UnifiedCore_v2_d64_K4",
        new_d=64,
        new_E_lin=E_v2,
        new_op_matrices={},
        primitive_ops=(),
        env_probe_fn=lambda x, ch: None,
        enable_habit_audit=False,
    )
    bdiff = PD.compute_belief_set_diff(g2_v1, g2_v2, [], specs_v2)

    v2_user_retained = sum(1 for r, s, v in user_facts if g2_v2.ledger.query_b4(r, s).accepted_values == (v,))
    core_v2_bytes = core_v2.persistent_bytes_breakdown()["total"]

    return {
        "coupled_physical_play": {
            "horn_inside_and_contains_ok": horn_ok,
            "unified_physical_fit_acc": round(uni_fit / len(fit_trials), 6),
            "discrete_only_no_physical_fiber_acc": round(disc_fit / len(fit_trials), 6),
            "stn_consistency_acc": round(stn_hits / 16.0, 6),
            "se2_mean_drift_reduction_x": round(float(np.mean(drift_ratios)), 4),
            "hazard_gated_evoi_acc": round(haz_hits / 16.0, 6),
            "collapsed_hazard_no_evoi_acc": round(col_hits / 16.0, 6),
        },
        "multi_session_consolidation_and_upgrade": {
            "user_fact_retention_v1": round(user_intact / 16.0, 6),
            "user_fact_retention_after_v2_upgrade": round(v2_user_retained / 16.0, 6),
            "belief_set_diff_lost": int(bdiff.gate2_lost),
            "belief_set_diff_trust_delta": float(bdiff.trust_max_abs_delta),
            "selective_retract_sole_bad_removed": round(sole_bad_removed / 8.0, 6),
            "selective_retract_corroborated_retained": round(corrob_retained / 8.0, 6),
            "indirect_injections_blocked": int(inj_blocked),
            "transient_bytes_after_flush": int(len(g2_v1.transient_events)),
            "portable_state_bytes": len(raw_pps_bytes),
            "core_v2_persistent_bytes": core_v2_bytes,
        },
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    data = PFD.load_cslb_and_mcrae(pz=32)
    f3 = run_f3_seed(data, seed)
    f4 = run_f4_seed(data, seed)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F3": f3,
        "F4": f4,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    f3_et = [s["F3"]["emergent_typing"] for s in per_seed]
    f3_bo = [s["F3"]["unlabeled_bocpd"] for s in per_seed]
    f3_sy = [s["F3"]["lure_aware_sybil_defense"] for s in per_seed]
    f3_eq = [s["F3"]["reversible_eq_quotients"] for s in per_seed]
    f3_ev = [s["F3"]["self_built_evoi"] for s in per_seed]
    f4_pl = [s["F4"]["coupled_physical_play"] for s in per_seed]
    f4_up = [s["F4"]["multi_session_consolidation_and_upgrade"] for s in per_seed]

    f3_1_pass = all(
        et["category_mistake_recall"] >= 0.90
        and et["valid_query_accept_rate"] >= 0.90
        and bo["emergent_domain_bocpd_route_acc"] >= 0.90
        and bo["emergent_domain_bocpd_route_acc"] - bo["global_trust_no_type_buckets_route_acc"] >= 0.30
        and bo["post_drift_switch_acc"] >= 0.90
        for et, bo in zip(f3_et, f3_bo)
    )
    f3_2_pass = all(
        sy["lure_aware_indep_misconception_copy_prob"] <= 0.40
        and sy["lure_aware_rare_sybil_copy_prob"] >= 0.95
        and sy["uniform_dong_indep_misconception_copy_prob"] >= 0.90
        for sy in f3_sy
    )
    f3_3_pass = all(
        eq["synonyms_preserved_rate"] == 1.0
        and eq["reversible_homonym_clean_split_rate"] == 1.0
        and eq["irreversible_homonym_clean_rate"] == 0.0
        and eq["reversible_c3_retract_split_rate"] == 1.0
        and eq["irreversible_c3_retract_rate"] == 0.0
        and ev["decision_accuracy"] >= 0.95
        for eq, ev in zip(f3_eq, f3_ev)
    )

    f4_1_pass = all(
        pl["horn_inside_and_contains_ok"] is True
        and pl["unified_physical_fit_acc"] == 1.0
        and pl["discrete_only_no_physical_fiber_acc"] <= 0.60
        and pl["stn_consistency_acc"] == 1.0
        and pl["se2_mean_drift_reduction_x"] >= 3.0
        and pl["hazard_gated_evoi_acc"] == 1.0
        and pl["collapsed_hazard_no_evoi_acc"] <= 0.60
        for pl in f4_pl
    )
    f4_2_pass = all(
        up["user_fact_retention_v1"] == 1.0
        and up["user_fact_retention_after_v2_upgrade"] == 1.0
        and up["selective_retract_sole_bad_removed"] == 1.0
        and up["selective_retract_corroborated_retained"] == 1.0
        and up["indirect_injections_blocked"] == 8
        and up["transient_bytes_after_flush"] == 0
        and up["portable_state_bytes"] <= 16384
        and up["core_v2_persistent_bytes"] < 5 * 1024 * 1024
        for up in f4_up
    )

    f3_verdict = "CONFIRMED" if (bit_exact and f3_1_pass and f3_2_pass and f3_3_pass) else "REJECTED"
    f4_verdict = "CONFIRMED" if (bit_exact and f4_1_pass and f4_2_pass) else "REJECTED"
    return {
        "DET2_bit_exact": bit_exact,
        "F3_bars": {"F3.1_emergent_types_and_unlabeled_bocpd": f3_1_pass, "F3.2_lure_aware_sybil": f3_2_pass, "F3.3_reversible_eq_and_self_evoi": f3_3_pass},
        "F4_bars": {"F4.1_coupled_physical_play": f4_1_pass, "F4.2_consolidation_and_v2_upgrade": f4_2_pass},
        "F3_VERDICT": f3_verdict,
        "F4_VERDICT": f4_verdict,
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[661, 662, 663, 664, 665])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"F3": res["F3"], "F4": res["F4"]}, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    data_meta = PFD.load_cslb_and_mcrae(pz=32)

    if args.workers > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            raw_results = list(ex.map(_run_worker, seeds))
    else:
        raw_results = [_run_worker(s) for s in seeds]
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    sci0_a = {"seed": raw_results[0]["seed"], "F3": raw_results[0]["F3"], "F4": raw_results[0]["F4"]}
    sci0_b = {"seed": replay0["seed"], "F3": replay0["F3"], "F4": replay0["F4"]}
    bit_exact = PC.canonical_json_bytes(sci0_a) == PC.canonical_json_bytes(sci0_b)

    per_seed_sci = [{"seed": r["seed"], "F3": r["F3"], "F4": r["F4"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f2_confirmation_contract_v1",
        "seeds": seeds,
        "dataset": {
            "cslb_concepts_total": len(data_meta["cslb_concepts"]),
            "mcrae_concepts_total": len(data_meta["mcrae_concepts"]),
            "pz": data_meta["pz"],
            "csv_sha256": data_meta["csv_hashes"],
        },
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    max_rss = round(max([r["worker_peak_rss_mib"] for r in raw_results] + [replay0["worker_peak_rss_mib"]]), 2)

    runtime_payload = {
        "schema_version": "phase_f2_contract_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f2_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f2-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f2_contract.py": PFD.file_sha256(Path("experiments/phase_f2_contract.py")),
        },
        "scientific_report": str(SCIENTIFIC_REPORT),
        "scientific_report_sha256": sci_sha256,
        "bit_exact": bit_exact,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "torch_num_threads": 1,
            "workers": args.workers,
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "wall_seconds_total": wall_total,
        "aggregate_worker_cpu_seconds": agg_cpu,
        "det_replay_wall_seconds": det_wall_s,
        "max_worker_peak_rss_mib": max_rss,
        "per_worker_timing": [
            {"seed": r["seed"], "wall_s": r["worker_wall_s"], "cpu_s": r["worker_cpu_s"], "peak_rss_mib": r["worker_peak_rss_mib"]}
            for r in raw_results
        ],
    }
    RUNTIME_REPORT.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"PHASE F.2 COMPLETE | F3={verdicts['F3_VERDICT']} | F4={verdicts['F4_VERDICT']} | DET2={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
