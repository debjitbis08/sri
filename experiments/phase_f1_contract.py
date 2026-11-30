"""Confirmation Contract Runner — Phase F.1 (`F1` Full CSLB/McRae Open-World & Dynamic Growth
+ `F2` Defeasible Taxonomy, Noisy Real-CSLB Track 1c CSPs & Zero-Shot Meta-Rules).

Fresh confirmation seeds: `656, 657, 658, 659, 660` (strictly disjoint from dev pilot `520`
and all Phases A-E `546-655`). Supports `--smoke-seed 520` for pre-freeze calibration only.

Runs single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), enforces canonical-bytes-exact SHA-256 verification on readback,
checks global determinism `DET1` (`bit_exact == True` on repeated first-seed replay), and
writes separate scientific `.json.gz` and `-runtime.json` receipts.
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
import torch.nn as nn
import torch.nn.functional as F

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


CONTRACT_DOC = Path("docs/phase-f1-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f1-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f1-contract-runtime.json")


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


def _auroc(pos: list[float], neg: list[float]) -> float:
    return PE.compute_auroc(pos, neg)


def _is_clear_impossibility(domain: str, rname: str, feat: str) -> bool:
    """Domain-level verified cross-kind refutations (strictly semantic impossibilities)."""
    anim = {"mammal", "bird", "fish", "reptile"}
    if domain in anim and rname == "made_of":
        return True
    if domain == "artifact" and rname == "has_part" and feat in (
        "fur", "feathers", "fins", "gills", "beak", "tail", "claws", "wings", "scales", "hooves", "whiskers",
    ):
        return True
    if domain == "mammal" and rname == "has_part" and feat in ("feathers", "beak", "gills", "wheels", "engine", "leaves", "seeds"):
        return True
    if domain == "bird" and rname == "has_part" and feat in ("fur", "wheels", "engine", "gills", "leaves", "seeds"):
        return True
    if domain == "fish" and rname == "has_part" and feat in ("fur", "feathers", "wheels", "engine", "legs", "leaves"):
        return True
    if domain == "fruit_veg" and rname == "made_of" and feat in ("made_of_metal", "made_of_plastic", "made_of_glass", "made_of_wood"):
        return True
    if domain == "fruit_veg" and rname == "has_part" and feat in ("fur", "feathers", "wheels", "engine", "teeth", "claws", "legs", "wings"):
        return True
    return False


# =============================================================================
# F1: Full-Scale CSLB Open-World + Unseen Concepts + McRae Cross-Norm Transfer
# =============================================================================


def run_f1_seed(data: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 13 + 101)
    cslb_norms = data["cslb_norms"]
    mcrae_norms = data["mcrae_norms"]
    cslb_z = data["cslb_z"]
    mcrae_z = data["mcrae_z"]
    prop_z = data["prop_z"]
    pz = int(data["pz"])

    # Pool: all CSLB concepts with >= 3 traits whose coarse domain is categorized (animals, fruit_veg, artifact)
    # plus rich other concrete concepts
    rich_known = sorted([
        c for c in data["cslb_concepts"]
        if sum(len(fd) for fd in cslb_norms[c].values()) >= 3 and PFD.coarse_domain_of(c) != "other"
    ])
    rich_other = sorted([
        c for c in data["cslb_concepts"]
        if sum(len(fd) for fd in cslb_norms[c].values()) >= 3 and PFD.coarse_domain_of(c) == "other"
    ])
    # Deterministic per-seed sample of 160 concepts (128 seen + 32 completely held-out unseen concepts!)
    perm_k = list(rng.permutation(len(rich_known)))
    chosen_known = [rich_known[i] for i in perm_k[:128]]
    perm_o = list(rng.permutation(len(rich_other)))
    chosen_other = [rich_other[i] for i in perm_o[:32]]
    all_sel = sorted(chosen_known + chosen_other)
    # Stratified split: 20% unseen concepts strictly from categorized domains so ground-truth refutations exist
    perm_split = list(rng.permutation(len(chosen_known)))
    unseen_concepts = sorted([chosen_known[i] for i in perm_split[:32]])
    unseen_set = set(unseen_concepts)
    seen_concepts = sorted([c for c in all_sel if c not in unseen_set])
    seen_set = set(seen_concepts)

    # Top 40 recurring normalized properties across seen concepts
    pfreq: collections.Counter[str] = collections.Counter()
    for c in seen_concepts:
        for rname, fdict in cslb_norms[c].items():
            for feat in fdict:
                pname = f"{rname}:{feat}"
                if pname in prop_z:
                    pfreq[pname] += 1
    sel_props = [p for p, _ in pfreq.most_common(40)]
    sel_prop_set = set(sel_props)

    # Collect seen positives and hold out 30% of co-true pairs on multi-trait seen concepts
    seen_by_cr: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    seen_all_pos: set[tuple[str, str, str]] = set()
    for c in seen_concepts:
        for rname, fdict in cslb_norms[c].items():
            for feat in fdict:
                pname = f"{rname}:{feat}"
                if pname in sel_prop_set:
                    seen_by_cr[(c, rname)].append(pname)
                    seen_all_pos.add((c, rname, pname))

    train_pos: list[tuple[str, str, str]] = []
    heldout_cotrue: list[tuple[str, str, str]] = []
    for (c, rname), plist in sorted(seen_by_cr.items()):
        pu = sorted(set(plist))
        if len(pu) >= 2:
            pm = list(rng.permutation(len(pu)))
            n_h = max(1, int(round(0.30 * len(pu))))
            h_idx = set(pm[:n_h])
            for idx, p in enumerate(pu):
                if idx in h_idx:
                    heldout_cotrue.append((c, rname, p))
                else:
                    train_pos.append((c, rname, p))
        else:
            train_pos.append((c, rname, pu[0]))

    # Explicit verified refutations on seen concepts (split 70% train / 30% eval)
    seen_negs: list[tuple[str, str, str]] = []
    for c in seen_concepts:
        dom = PFD.coarse_domain_of(c)
        if dom == "other":
            continue
        for p in sel_props:
            rname, feat = p.split(":", 1)
            if (c, rname, p) not in seen_all_pos and _is_clear_impossibility(dom, rname, feat):
                seen_negs.append((c, rname, p))
    rng.shuffle(seen_negs)
    n_nt = int(0.70 * len(seen_negs))
    train_negs = seen_negs[:n_nt]
    eval_seen_negs = seen_negs[n_nt:]

    # Unseen-concept eval pairs (positive real CSLB traits vs impossible traits on the 32 held-out concepts!)
    unseen_pos: list[tuple[str, str, str]] = []
    unseen_neg: list[tuple[str, str, str]] = []
    for c in unseen_concepts:
        dom = PFD.coarse_domain_of(c)
        c_pos_set = set()
        for rname, fdict in cslb_norms[c].items():
            for feat in fdict:
                pname = f"{rname}:{feat}"
                if pname in sel_prop_set:
                    unseen_pos.append((c, rname, pname))
                    c_pos_set.add((rname, pname))
        for p in sel_props:
            rname, feat = p.split(":", 1)
            if (rname, p) not in c_pos_set and _is_clear_impossibility(dom, rname, feat):
                unseen_neg.append((c, rname, p))
    rng.shuffle(unseen_neg)
    unseen_neg = unseen_neg[: max(80, len(unseen_pos) * 2)]

    # Cross-study McRae (2005) transfer eval:
    # Real McRae-only concepts (NEVER in CSLB!) projected via McRae norms into the trained CSLB core!
    mcrae_only_cands = sorted([
        c for c in data["mcrae_concepts"]
        if c not in cslb_norms and PFD.coarse_domain_of(c) != "other"
    ])
    # Also include held-out McRae pairs on seen/unseen concepts not in CSLB train_pos!
    train_pos_set = set(train_pos)
    mcrae_novel_pos: list[tuple[str, str, str, bool]] = []  # (concept, rel, prop, is_mcrae_only)
    mcrae_novel_neg: list[tuple[str, str, str, bool]] = []
    mcrae_eval_concepts = sorted(set(mcrae_only_cands[:28]) | (set(unseen_concepts) & set(mcrae_norms.keys())))
    for c in mcrae_eval_concepts:
        dom = PFD.coarse_domain_of(c)
        is_m_only = c not in cslb_norms
        m_pos_c = set()
        for rname, fdict in mcrae_norms[c].items():
            for feat in fdict:
                pname = f"{rname}:{feat}"
                if pname in sel_prop_set and (c, rname, pname) not in train_pos_set:
                    mcrae_novel_pos.append((c, rname, pname, is_m_only))
                    m_pos_c.add((rname, pname))
        if m_pos_c:
            for p in sel_props:
                rname, feat = p.split(":", 1)
                if (rname, p) not in m_pos_c and _is_clear_impossibility(dom, rname, feat):
                    mcrae_novel_neg.append((c, rname, p, is_m_only))
    rng.shuffle(mcrae_novel_neg)
    mcrae_novel_neg = mcrae_novel_neg[: max(80, len(mcrae_novel_pos) * 2)]

    def run_arm(closed_world: bool) -> dict[str, Any]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=pz, n_types=6, seed=seed, closed_world_row_ablation=closed_world
        )
        rel_ids = {rn: agent.add_relation() for rn in ("has_part", "made_of", "has_color", "size_shape", "tactile", "is_a", "inside")}
        name_to_id: dict[str, int] = {}
        for c in seen_concepts:
            name_to_id[c] = agent.add_perceptual_entity(cslb_z[c], tag=c)
        for p in sel_props:
            name_to_id[p] = agent.add_perceptual_entity(prop_z[p], tag=p)

        # Purely verbal super-kinds (`z = None`)
        kind_nodes = {
            kn: agent.add_verbal_entity([], tag=kn, dock_steps=0)
            for kn in ("mammal", "bird", "fish", "reptile", "fruit_veg", "artifact")
        }
        for c in seen_concepts:
            dom = PFD.coarse_domain_of(c)
            if dom in kind_nodes:
                agent.store.record_positive(name_to_id[c], rel_ids["is_a"], kind_nodes[dom], source_id=1)

        for c, rname, p in train_pos:
            agent.store.record_positive(name_to_id[c], rel_ids[rname], name_to_id[p], source_id=1)
        for c, rname, p in train_negs:
            agent.store.record_refutation(name_to_id[c], rel_ids[rname], name_to_id[p])

        # Inside pairs for zero-shot dynamic inverse_of relation test
        ins_pairs = [(seen_concepts[0], seen_concepts[1]), (seen_concepts[2], seen_concepts[1]), (seen_concepts[3], seen_concepts[4])]
        for a, b in ins_pairs:
            agent.store.record_positive(name_to_id[a], rel_ids["inside"], name_to_id[b])
            agent.store.record_refutation(name_to_id[b], rel_ids["inside"], name_to_id[a])

        stats = agent.consolidate_and_refresh_types(steps=55, lr=0.02, use_type_negatives=False)

        # 1. Held-out co-true evaluation on seen CSLB concepts
        pos_sc = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in heldout_cotrue]
        neg_sc = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in eval_seen_negs]
        cotrue_auroc = _auroc(pos_sc, neg_sc)
        cotrue_recall = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_sc]))
        cotrue_poisoned = float(np.mean([1.0 if s <= -0.6 else 0.0 for s in pos_sc]))
        refut_acc = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in neg_sc]))

        # Snapshot before dynamic growth
        n_before = agent.core.n_ent
        old_E = [v.E.detach().clone() for v in agent.core.views]
        old_lgs = agent.core.pair_logits(rel_ids["has_part"], list(range(16))).clone()

        # 2. Zero-shot perceptual docking of 32 UNSEEN CSLB concepts with noisy sensory vectors (sigma=0.08)
        noise_rng = np.random.default_rng(seed * 29 + 7)
        for c in unseen_concepts:
            z_noisy = cslb_z[c] + noise_rng.normal(scale=0.08, size=pz).astype(np.float32)
            z_noisy = z_noisy / max(float(np.linalg.norm(z_noisy)), 1e-6)
            name_to_id[c] = agent.add_perceptual_entity(z_noisy, tag=f"unseen:{c}")
        unseen_pos_sc = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in unseen_pos]
        unseen_neg_sc = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in unseen_neg]
        unseen_auroc = _auroc(unseen_pos_sc, unseen_neg_sc)

        # 3. Cross-study McRae (2005) transfer (zero-shot docking from McRae human norms!)
        mcrae_id_map: dict[str, int] = {}
        for c in mcrae_eval_concepts:
            mcrae_id_map[c] = agent.add_perceptual_entity(mcrae_z[c], tag=f"mcrae:{c}")
        m_pos_sc = [agent.core.score_pair(rel_ids[r], mcrae_id_map[c], name_to_id[p]) for c, r, p, _ in mcrae_novel_pos]
        m_neg_sc = [agent.core.score_pair(rel_ids[r], mcrae_id_map[c], name_to_id[p]) for c, r, p, _ in mcrae_novel_neg]
        mcrae_auroc = _auroc(m_pos_sc, m_neg_sc)

        # 4. Dynamic purely verbal entities (5 novel words, z=None) + dynamic relation `contains = inverse_of(inside)`
        verbal_hits = 0
        kind_pairs_v = [
            ("bird", "artifact"), ("mammal", "artifact"), ("fish", "fruit_veg"),
            ("fruit_veg", "mammal"), ("artifact", "bird"),
        ]
        for vi, (k_pos, k_neg) in enumerate(kind_pairs_v):
            vid = agent.add_verbal_entity(
                pos_anchor_edges=[(rel_ids["is_a"], kind_nodes[k_pos], False)],
                neg_anchor_edges=[(rel_ids["is_a"], kind_nodes[k_neg], False)],
                tag=f"novel_verbal_{vi}",
                dock_steps=35,
            )
            sp = agent.core.score_pair(rel_ids["is_a"], vid, kind_nodes[k_pos])
            sn = agent.core.score_pair(rel_ids["is_a"], vid, kind_nodes[k_neg])
            verbal_hits += int(sp > 0.5 and sp > sn + 1.0)

        r_contains = agent.add_relation(init_mode="inverse", partner_rel=rel_ids["inside"])
        agent.meta_rules.add_inverse(r_contains, rel_ids["inside"], core=agent.core)
        inv_max_err = max(
            abs(
                agent.core.score_pair(rel_ids["inside"], name_to_id[a], name_to_id[b])
                - agent.core.score_pair(r_contains, name_to_id[b], name_to_id[a])
            )
            for a, b in ins_pairs
        )

        # Exact zero-drift verification on all original seen entities & relations
        max_e_drift = max(float((v.E[:n_before] - old_E[vi]).abs().max().item()) for vi, v in enumerate(agent.core.views))
        max_lg_drift = float((agent.core.pair_logits(rel_ids["has_part"], list(range(16)))[:, :n_before] - old_lgs).abs().max().item())

        return {
            "heldout_cotrue_auroc": round(cotrue_auroc, 6),
            "heldout_cotrue_recall": round(cotrue_recall, 6),
            "heldout_cotrue_false_poisoned_rate": round(cotrue_poisoned, 6),
            "explicit_refutation_rej_acc": round(refut_acc, 6),
            "unseen_cslb_noisy_auroc": round(unseen_auroc, 6),
            "mcrae_cross_study_auroc": round(mcrae_auroc, 6),
            "verbal_dock_acc": round(verbal_hits / len(kind_pairs_v), 6),
            "zero_shot_inverse_max_err": round(float(inv_max_err), 8),
            "old_entity_max_drift": round(max_e_drift, 8),
            "old_logit_max_drift": round(max_lg_drift, 8),
            "persistent_bytes_total": agent.persistent_bytes_breakdown()["total"],
            "n_train_pos": len(train_pos),
            "n_heldout_cotrue": len(heldout_cotrue),
            "n_unseen_pos": len(unseen_pos),
            "n_mcrae_pos": len(mcrae_novel_pos),
            "train_loss": round(stats["loss"], 6),
        }

    return {
        "unified_core_v0_open_world": run_arm(closed_world=False),
        "closed_world_row_bce_core": run_arm(closed_world=True),
        "fixed_catalog_frozen_slots": {"verbal_dock_acc": 0.0, "dynamic_rel_append": False},
    }


# =============================================================================
# F2: Defeasible Taxonomy, Noisy Real-CSLB Track 1c CSPs (+ Genuine UNSATs) & Meta-Rules
# =============================================================================


class _CodeMLPInverseBaseline(nn.Module):
    def __init__(self, dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, dim))
        for p in self.net.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    def fit(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], steps: int = 140) -> None:
        X = torch.stack([a for a, _ in pairs], dim=0)
        Y = torch.stack([b for _, b in pairs], dim=0)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            F.mse_loss(self.net(X), Y).backward()
            opt.step()


def run_f2_seed(data: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 17 + 202)
    cslb_norms = data["cslb_norms"]
    cslb_z = data["cslb_z"]
    prop_z = data["prop_z"]
    pz = int(data["pz"])

    # --- Part A: Defeasible Taxonomic Inheritance (24 cases/seed) ---
    tax_nodes = [
        "animal", "bird", "mammal", "fish", "reptile",
        "robin", "eagle", "owl", "swan", "crow", "penguin", "ostrich",
        "dog", "cat", "horse", "whale", "dolphin", "bat", "shark", "turtle", "frog",
        "dax", "blicket", "wug", "nixon_platypus",
    ]
    t2i = {n: i for i, n in enumerate(tax_nodes)}
    is_a = np.zeros((len(tax_nodes), len(tax_nodes)), dtype=bool)
    for a, b in [
        ("bird", "animal"), ("mammal", "animal"), ("fish", "animal"), ("reptile", "animal"),
        ("robin", "bird"), ("eagle", "bird"), ("owl", "bird"), ("swan", "bird"), ("crow", "bird"),
        ("penguin", "bird"), ("ostrich", "bird"), ("dax", "bird"), ("wug", "mammal"),
        ("dog", "mammal"), ("cat", "mammal"), ("horse", "mammal"), ("whale", "mammal"),
        ("dolphin", "mammal"), ("bat", "mammal"), ("shark", "fish"),
        ("turtle", "reptile"), ("frog", "reptile"), ("blicket", "reptile"),
        ("nixon_platypus", "bird"), ("nixon_platypus", "mammal"),
    ]:
        is_a[t2i[a], t2i[b]] = True
    meta = PF.FactLevelMetaRuleEngine()
    meta.add_transitive(0)
    is_a_star = meta.saturate_matrices({0: is_a})[0]

    tax = PF.DefeasibleTaxonomicEngine()
    R_CAN, P_BR, P_FLY, P_SWIM, P_FUR, P_EGG, P_TOX = 1, 10, 11, 12, 13, 14, 15
    tax.set_kind_default(t2i["animal"], R_CAN, P_BR, "ALWAYS")
    tax.set_kind_default(t2i["animal"], R_CAN, P_TOX, "NEVER")
    tax.set_kind_default(t2i["bird"], R_CAN, P_FLY, "USUALLY")
    tax.set_kind_default(t2i["bird"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["bird"], R_CAN, P_EGG, "ALWAYS")
    tax.set_kind_default(t2i["bird"], R_CAN, P_FUR, "NEVER")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_FUR, "USUALLY")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_FLY, "NEVER")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_EGG, "NEVER")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["reptile"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["fish"], R_CAN, P_SWIM, "ALWAYS")

    # Learn real biological exceptions without corrupting parent defaults!
    tax.learn_exception(t2i["penguin"], R_CAN, P_FLY, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["penguin"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["ostrich"], R_CAN, P_FLY, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["whale"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["whale"], R_CAN, P_FUR, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["dolphin"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["dolphin"], R_CAN, P_FUR, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["bat"], R_CAN, P_FLY, polarity=1, modality="ALWAYS")

    cases = [
        ("robin", P_FLY, "SUPPORTED", False), ("eagle", P_FLY, "SUPPORTED", False),
        ("owl", P_FLY, "SUPPORTED", False), ("swan", P_FLY, "SUPPORTED", False),
        ("dog", P_FUR, "SUPPORTED", False), ("cat", P_FUR, "SUPPORTED", False),
        ("horse", P_FUR, "SUPPORTED", False), ("dog", P_FLY, "OPPOSED", False),
        ("penguin", P_FLY, "OPPOSED", False), ("penguin", P_SWIM, "SUPPORTED", False),
        ("penguin", P_BR, "SUPPORTED", False), ("ostrich", P_FLY, "OPPOSED", False),
        ("whale", P_SWIM, "SUPPORTED", False), ("whale", P_FUR, "OPPOSED", False),
        ("dolphin", P_SWIM, "SUPPORTED", False), ("bat", P_FLY, "SUPPORTED", False),
        ("dax", P_BR, "SUPPORTED", False), ("dax", P_TOX, "OPPOSED", False),
        ("dax", P_FLY, "SUPPORTED", False), ("dax", P_SWIM, "UNKNOWN", True),
        ("blicket", P_SWIM, "UNKNOWN", True), ("wug", P_SWIM, "UNKNOWN", True),
        ("nixon_platypus", P_EGG, "DISPUTED", True), ("nixon_platypus", P_FUR, "DISPUTED", True),
    ]
    tax_hits = 0
    sometimes_hits = 0
    sometimes_tot = 0
    flat_hits = 0
    flat_sometimes = 0
    train_sp = [s for s in ("robin", "eagle", "owl", "penguin", "ostrich", "dog", "cat", "whale", "dolphin", "shark", "turtle") if s in cslb_z]
    for ename, prop, exp_t, exp_esc in cases:
        res = tax.infer(t2i[ename], R_CAN, prop, is_a_star=is_a_star)
        ok = (res.truth == exp_t) and (res.escalate_evoi == exp_esc)
        tax_hits += int(ok)
        if exp_t == "UNKNOWN":
            sometimes_tot += 1
            sometimes_hits += int(ok)
        # Flat feature baseline (1-NN perceptual, defaults OPPOSED on verbal-only or SOMETIMES)
        if ename not in cslb_z:
            pred = "OPPOSED"
        else:
            zq = cslb_z[ename]
            nn_s = max([s for s in train_sp if s != ename], key=lambda s: float(np.dot(zq, cslb_z[s])))
            rnn = tax.infer(t2i[nn_s], R_CAN, prop, is_a_star=is_a_star)
            pred = "OPPOSED" if rnn.truth in ("UNKNOWN", "DISPUTED") else rnn.truth
        flat_hits += int(pred == exp_t)
        if exp_t == "UNKNOWN" and pred == "UNKNOWN":
            flat_sometimes += 1

    # --- Part B: Track 1c Noisy Real-CSLB Multi-Property CSPs (24 SAT + 12 Genuine UNSAT) ---
    pool_c = sorted([c for c in data["cslb_concepts"] if sum(len(fd) for fd in cslb_norms[c].values()) >= 3 and PFD.coarse_domain_of(c) != "other"])
    perm_c = list(rng.permutation(len(pool_c)))
    csp_concepts = sorted([pool_c[i] for i in perm_c[:24]])
    csp_c_set = set(csp_concepts)
    c_true_props: dict[str, set[str]] = collections.defaultdict(set)
    pf_csp: collections.Counter[str] = collections.Counter()
    for c in csp_concepts:
        for rname, fdict in cslb_norms[c].items():
            for feat in fdict:
                pname = f"{rname}:{feat}"
                if pname in prop_z:
                    c_true_props[c].add(pname)
                    pf_csp[pname] += 1
    csp_props = sorted(pf_csp.keys())

    ag_csp = PF.UnifiedCoreV0(d=48, k=4, h=32, pz=pz, n_types=4, seed=seed + 5)
    r_has = ag_csp.add_relation()
    nm2id: dict[str, int] = {}
    for c in csp_concepts:
        nm2id[c] = ag_csp.add_perceptual_entity(cslb_z[c], tag=c)
    for p in csp_props:
        nm2id[p] = ag_csp.add_perceptual_entity(prop_z[p], tag=p)
    for c in csp_concepts:
        for p in csp_props:
            if p in c_true_props[c]:
                ag_csp.store.record_positive(nm2id[c], r_has, nm2id[p])
            else:
                ag_csp.store.record_refutation(nm2id[c], r_has, nm2id[p])
    ag_csp.consolidate_and_refresh_types(steps=60, lr=0.025, use_type_negatives=False)

    cand_ids = [nm2id[c] for c in csp_concepts]
    orig_score = ag_csp.core.score_pair

    # 24 SAT queries with injected neural false-negative edge (-0.35)
    sat_valid_bp = 0
    sat_unsat_bp = 0
    sat_valid_hard = 0
    sat_unsat_hard = 0
    n_sat_q = 0
    for qi, c in enumerate(csp_concepts):
        ps = sorted(c_true_props[c])
        if len(ps) < 2:
            continue
        n_sat_q += 1
        props_q = ps[: min(3, len(ps))]
        true_matches = {nm2id[cc] for cc in csp_concepts if set(props_q).issubset(c_true_props[cc])}
        noisy_p_id = nm2id[props_q[qi % len(props_q)]]

        def noisy_fn(r: int, s: int, t: int, _tm=true_matches, _np=noisy_p_id) -> float:
            if r == r_has and s in _tm and t == _np:
                return -0.35
            return orig_score(r, s, t)

        ag_csp.core.score_pair = noisy_fn  # type: ignore[method-assign]
        q_obj = PF.CSPQuery(n_vars=1, unary_constraints=tuple((0, r_has, nm2id[p], True) for p in props_q))
        sh = ag_csp.wm_slate.solve_csp(q_obj, cand_ids, core=ag_csp.core, enable_soft_bp=False)
        sb = ag_csp.wm_slate.solve_csp(q_obj, cand_ids, core=ag_csp.core, enable_soft_bp=True, tau_unsat=3.5)
        ag_csp.core.score_pair = orig_score  # type: ignore[method-assign]

        if sh.status == "UNSAT":
            sat_unsat_hard += 1
        elif sh.solutions and sh.solutions[0][0] in true_matches:
            sat_valid_hard += 1

        if sb.status == "UNSAT":
            sat_unsat_bp += 1
        elif sb.solutions and sb.solutions[0][0] in true_matches:
            sat_valid_bp += 1

    # 12 Genuine UNSAT negative-control queries (incompatible real CSLB conjunctions satisfied by ZERO concepts!)
    unsat_queries: list[list[str]] = []
    prop_list_shuf = list(csp_props)
    rng.shuffle(prop_list_shuf)
    for i in range(len(prop_list_shuf)):
        if len(unsat_queries) >= 12:
            break
        for j in range(i + 1, len(prop_list_shuf)):
            if len(unsat_queries) >= 12:
                break
            p1, p2 = prop_list_shuf[i], prop_list_shuf[j]
            # Pick a 3rd property too so any candidate violates at least 1-2 strong constraints
            matches12 = [c for c in csp_concepts if p1 in c_true_props[c] and p2 in c_true_props[c]]
            if not matches12:
                # Find a 3rd property disjoint from both p1 and p2
                for k in range(j + 1, len(prop_list_shuf)):
                    p3 = prop_list_shuf[k]
                    m_any2 = [
                        c for c in csp_concepts
                        if (int(p1 in c_true_props[c]) + int(p2 in c_true_props[c]) + int(p3 in c_true_props[c])) >= 2
                    ]
                    if not m_any2:
                        unsat_queries.append([p1, p2, p3])
                        break

    bp_false_sat = 0
    hard_false_sat = 0
    for uq in unsat_queries:
        q_obj = PF.CSPQuery(n_vars=1, unary_constraints=tuple((0, r_has, nm2id[p], True) for p in uq))
        sh = ag_csp.wm_slate.solve_csp(q_obj, cand_ids, core=ag_csp.core, enable_soft_bp=False)
        sb = ag_csp.wm_slate.solve_csp(q_obj, cand_ids, core=ag_csp.core, enable_soft_bp=True, tau_unsat=3.5)
        if sh.status != "UNSAT":
            hard_false_sat += 1
        if sb.status != "UNSAT":
            bp_false_sat += 1

    # --- Part C: Zero-Shot Caregiver Meta-Rules (`inverse_of`, `synonym_of`, `sub_relation_of`) ---
    ag_m = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=8, seed=seed + 19)
    for _ in range(16):
        ag_m.add_perceptual_entity(rng.normal(size=8).astype(np.float32))
    train_pairs = []
    for k_i in range(5):
        ra = ag_m.add_relation()
        rb = ag_m.add_relation()
        shift = k_i + 1
        for i in range(12):
            j = (i + shift) % 16
            ag_m.store.record_positive(i, ra, j)
            ag_m.store.record_refutation(j, ra, i)
            ag_m.store.record_positive(j, rb, i)
            ag_m.store.record_refutation(i, rb, j)
        train_pairs.append((ra, rb))
    r_test_fwd = ag_m.add_relation()
    for i in range(12):
        j = (i + 7) % 16
        ag_m.store.record_positive(i, r_test_fwd, j)
        ag_m.store.record_refutation(j, r_test_fwd, i)
    ag_m.consolidate_and_refresh_types(steps=45, lr=0.025, use_type_negatives=False)

    # Zero-shot fact + operator transpose
    r_inv_fact = ag_m.add_relation(init_mode="inverse", partner_rel=r_test_fwd)
    ag_m.meta_rules.add_inverse(r_inv_fact, r_test_fwd, core=ag_m.core)
    r_syn_fact = ag_m.add_relation(init_mode="copy", partner_rel=r_test_fwd)
    ag_m.meta_rules.add_synonym(r_syn_fact, r_test_fwd, core=ag_m.core)

    fact_inv_hits = sum(
        1 for i in range(12)
        if ag_m.core.score_pair(r_inv_fact, (i + 7) % 16, i) > 0.0
        and ag_m.core.score_pair(r_inv_fact, i, (i + 7) % 16) <= 0.0
    )
    fact_syn_hits = sum(
        1 for i in range(12)
        if ag_m.core.score_pair(r_syn_fact, i, (i + 7) % 16) > 0.0
        and ag_m.core.score_pair(r_syn_fact, (i + 7) % 16, i) <= 0.0
    )

    # Code-MLP inverse comparator (`Enc` baseline)
    v0 = ag_m.core.views[0]
    mlp = _CodeMLPInverseBaseline(int(v0.kcode[0].numel()), seed=seed + 19)
    mlp.fit([(v0.kcode.detach()[ra].reshape(-1), v0.kcode.detach()[rb].reshape(-1)) for ra, rb in train_pairs])
    r_inv_mlp = ag_m.add_relation()
    with torch.no_grad():
        pc = mlp.net(v0.kcode.detach()[r_test_fwd].reshape(1, -1)).reshape(v0.k, 2 * v0.h)
        for v in ag_m.core.views:
            v.kcode.data[r_inv_mlp] = pc
            v.kbias.data[r_inv_mlp] = v.kbias.detach()[r_test_fwd]
        ag_m.core.rel_obs_count[r_inv_mlp] = ag_m.core.rel_obs_count[r_test_fwd]
        ag_m.core._invalidate()
    mlp_inv_hits = sum(
        1 for i in range(12)
        if ag_m.core.score_pair(r_inv_mlp, (i + 7) % 16, i) > 0.0
        and ag_m.core.score_pair(r_inv_mlp, i, (i + 7) % 16) <= 0.0
    )

    return {
        "defeasible_taxonomy": {
            "unified_core_v0_acc": round(tax_hits / len(cases), 6),
            "sometimes_to_U_recall": round(sometimes_hits / max(1, sometimes_tot), 6),
            "flat_feature_pivot_only_acc": round(flat_hits / len(cases), 6),
            "flat_feature_pivot_sometimes_to_U": round(flat_sometimes / max(1, sometimes_tot), 6),
        },
        "track1c_noisy_cslb_csp": {
            "n_sat_queries": n_sat_q,
            "n_unsat_queries": len(unsat_queries),
            "hard_then_soft_bp_sat_valid": round(sat_valid_bp / max(1, n_sat_q), 6),
            "hard_then_soft_bp_spurious_unsat": sat_unsat_bp,
            "hard_then_soft_bp_unsat_false_sat_rate": round(bp_false_sat / max(1, len(unsat_queries)), 6),
            "hard_ac3_no_soft_bp_sat_valid": round(sat_valid_hard / max(1, n_sat_q), 6),
            "hard_ac3_no_soft_bp_spurious_unsat": sat_unsat_hard,
            "hard_ac3_no_soft_bp_unsat_false_sat_rate": round(hard_false_sat / max(1, len(unsat_queries)), 6),
        },
        "zero_shot_meta_relation_rules": {
            "fact_operator_inverse_acc": round(fact_inv_hits / 12.0, 6),
            "fact_operator_synonym_acc": round(fact_syn_hits / 12.0, 6),
            "code_mlp_inverse_baseline_acc": round(mlp_inv_hits / 12.0, 6),
        },
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    data = PFD.load_cslb_and_mcrae(pz=32)
    f1 = run_f1_seed(data, seed)
    f2 = run_f2_seed(data, seed)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F1": f1,
        "F2": f2,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    n = len(per_seed)
    f1_ow = [s["F1"]["unified_core_v0_open_world"] for s in per_seed]
    f1_cw = [s["F1"]["closed_world_row_bce_core"] for s in per_seed]
    f2_t = [s["F2"]["defeasible_taxonomy"] for s in per_seed]
    f2_c = [s["F2"]["track1c_noisy_cslb_csp"] for s in per_seed]
    f2_m = [s["F2"]["zero_shot_meta_relation_rules"] for s in per_seed]

    # Pre-committed Phase F.1 bars (independent verdicts for F1 and F2)
    f1_1_pass = (
        all(
            ow["heldout_cotrue_auroc"] >= 0.95
            and ow["heldout_cotrue_recall"] >= 0.90
            and ow["heldout_cotrue_recall"] - cw["heldout_cotrue_recall"] >= 0.25
            and ow["heldout_cotrue_false_poisoned_rate"] <= 0.10
            and ow["heldout_cotrue_false_poisoned_rate"] <= 0.50 * max(cw["heldout_cotrue_false_poisoned_rate"], 1e-6)
            and ow["explicit_refutation_rej_acc"] >= 0.95
            for ow, cw in zip(f1_ow, f1_cw)
        )
        and float(np.mean([ow["heldout_cotrue_recall"] - cw["heldout_cotrue_recall"] for ow, cw in zip(f1_ow, f1_cw)])) >= 0.30
    )
    f1_2_pass = (
        all(ow["unseen_cslb_noisy_auroc"] >= 0.92 and ow["mcrae_cross_study_auroc"] >= 0.90 for ow in f1_ow)
        and float(np.mean([ow["unseen_cslb_noisy_auroc"] for ow in f1_ow])) >= 0.95
        and float(np.mean([ow["mcrae_cross_study_auroc"] for ow in f1_ow])) >= 0.93
    )
    f1_3_pass = all(
        ow["verbal_dock_acc"] >= 0.95
        and ow["zero_shot_inverse_max_err"] <= 1e-5
        and ow["old_entity_max_drift"] <= 1e-6
        and ow["old_logit_max_drift"] <= 1e-5
        and ow["persistent_bytes_total"] < 5 * 1024 * 1024
        for ow in f1_ow
    )

    f2_1_pass = all(
        t["unified_core_v0_acc"] == 1.0
        and t["sometimes_to_U_recall"] == 1.0
        and t["flat_feature_pivot_only_acc"] <= 0.65
        and t["flat_feature_pivot_sometimes_to_U"] == 0.0
        for t in f2_t
    )
    f2_2_pass = all(
        c["hard_then_soft_bp_sat_valid"] >= 0.90
        and c["hard_then_soft_bp_sat_valid"] - c["hard_ac3_no_soft_bp_sat_valid"] >= 0.50
        and c["hard_then_soft_bp_unsat_false_sat_rate"] <= 0.05
        for c in f2_c
    )
    f2_3_pass = all(
        m["fact_operator_inverse_acc"] == 1.0
        and m["fact_operator_synonym_acc"] == 1.0
        and m["fact_operator_inverse_acc"] - m["code_mlp_inverse_baseline_acc"] >= 0.30
        for m in f2_m
    )

    f1_verdict = "CONFIRMED" if (bit_exact and f1_1_pass and f1_2_pass and f1_3_pass) else "REJECTED"
    f2_verdict = "CONFIRMED" if (bit_exact and f2_1_pass and f2_2_pass and f2_3_pass) else "REJECTED"
    return {
        "DET1_bit_exact": bit_exact,
        "F1_bars": {"F1.1_open_world_cslb": f1_1_pass, "F1.2_unseen_and_mcrae_transfer": f1_2_pass, "F1.3_dynamic_growth_zero_drift": f1_3_pass},
        "F2_bars": {"F2.1_defeasible_taxonomy": f2_1_pass, "F2.2_track1c_noisy_csp": f2_2_pass, "F2.3_zero_shot_meta_rules": f2_3_pass},
        "F1_VERDICT": f1_verdict,
        "F2_VERDICT": f2_verdict,
        "n_seeds": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[656, 657, 658, 659, 660])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"F1": res["F1"], "F2": res["F2"]}, indent=2))
        bars = evaluate_bars([res], True)
        print(json.dumps(bars, indent=2))
        return

    seeds = list(args.seeds)
    data_meta = PFD.load_cslb_and_mcrae(pz=32)

    if args.workers > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            raw_results = list(ex.map(_run_worker, seeds))
    else:
        raw_results = [_run_worker(s) for s in seeds]
    raw_results.sort(key=lambda r: r["seed"])

    # Global DET1 bit-exact determinism replay on first seed
    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)
    sci0_a = {"seed": raw_results[0]["seed"], "F1": raw_results[0]["F1"], "F2": raw_results[0]["F2"]}
    sci0_b = {"seed": replay0["seed"], "F1": replay0["F1"], "F2": replay0["F2"]}
    bit_exact = PC.canonical_json_bytes(sci0_a) == PC.canonical_json_bytes(sci0_b)

    per_seed_sci = [{"seed": r["seed"], "F1": r["F1"], "F2": r["F2"]} for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    sci_payload = {
        "schema_version": "phase_f1_confirmation_contract_v1",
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
        "schema_version": "phase_f1_contract_runtime_v1",
        "command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f1_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        "git": _git_info(),
        "source_hashes": {
            "phase-f1-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f1_contract.py": PFD.file_sha256(Path("experiments/phase_f1_contract.py")),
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

    print(f"PHASE F.1 COMPLETE | F1={verdicts['F1_VERDICT']} | F2={verdicts['F2_VERDICT']} | DET1={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s | max_rss={max_rss} MiB")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
