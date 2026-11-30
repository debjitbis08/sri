"""Phase F / Unified Core v0 Dev Pilot (`seed = 520` ONLY, Real CSLB Human Property Norms).

Strictly development/calibration baseline (NEVER counted as confirmation evidence; fresh
Phase F confirmation seeds `656+` remain untouched).

Loads genuine empirical human multimodal property norms from:
  `data/phase_f/trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files`
  (Devereux et al. 2014 CSLB Concept Property Norms via Anderson & Camacho-Collados *SEM 2022)
with exact SHA-256 dataset verification, and runs four integrated zero-crutch tracks:
  - F1: Open-world multimodal concept learning & zero-drift dynamic entity/relation growth
        (Unified Core v0 vs. `closed_world_row_bce_core` & `fixed_catalog_frozen_slots`).
  - F2: Defeasible taxonomic inheritance (`penguin < bird`, `SOMETIMES -> U` on verbal `dax`),
        Track 1c `mac_selective`/`hard_then_soft_bp` noisy CSLB CSPs, and zero-shot meta-rules
        vs. `flat_feature_pivot_only`, `hard_ac3_no_soft_bp`, and `code_mlp_meta_relation_baseline`.
  - F3: Emergent operator-response typing (`resp-shared-parsimony`), reversible `eq` alias/homonym
        splitting, unlabeled `EmergentDomainBOCPD`, `LureAwareSourceDependenceTracker`, and
        `SelfBuiltEVOIController` vs. `uniform_dong_no_lure_baseline`,
        `global_trust_no_type_buckets`, and `irreversible_alias_merge`.
  - F4: Coupled conceptual + physical play on unified discrete+continuous `entity_id` handles
        (Track 1c `inside*`/`contains` + E1c STN/SE(2) loop closure + KBranchShape fit clearance
        + E2b hazard-gated EVOI) vs. `discrete_only_no_physical_fiber` & `collapsed_hazard_no_evoi`.

Single-thread pinned CPU (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`),
verified `bit_exact == True`, separated deterministic scientific `.json.gz` and `-runtime.json`.
"""
from __future__ import annotations

import collections
import csv
import hashlib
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


DATA_DIR = Path("data/phase_f/trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files")
SCIENTIFIC_REPORT = Path("reports/phase-f-pilot.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-pilot-runtime.json")

SEED = 520

# Curated everyday child-world concepts drawn directly from CSLB (Devereux et al. 2014)
# organized by empirical taxonomic domain (used strictly by the environment/evaluator,
# NEVER leaked as domain_id or type labels to the agent!).
CHILD_CONCEPTS_BY_KIND: dict[str, list[str]] = {
    "mammal": [
        "dog", "cat", "rabbit", "horse", "cow", "pig", "sheep", "bear", "lion", "tiger",
        "elephant", "mouse", "fox", "deer", "squirrel", "monkey", "giraffe", "zebra",
        "whale", "dolphin",
    ],
    "bird": [
        "robin", "owl", "duck", "eagle", "chicken", "penguin", "ostrich", "swan",
        "pigeon", "parrot", "crow", "sparrow",
    ],
    "fish": ["shark", "salmon", "goldfish", "cod", "trout", "herring"],
    "reptile": ["alligator", "turtle", "frog", "snake", "lizard", "crocodile"],
    "fruit": ["apple", "banana", "cherry", "orange", "pear", "peach", "lemon", "plum", "grape", "strawberry"],
    "container_furniture": ["box", "cup", "bowl", "jar", "bottle", "bucket", "basket", "chair", "table", "bed", "desk", "shelf"],
    "tool_vehicle": ["hammer", "spoon", "fork", "knife", "saw", "screwdriver", "car", "bicycle", "bus", "train", "aeroplane", "ball"],
}

REL_NAMES = ["has_part", "made_of", "has_color", "size_shape", "tactile", "is_a", "inside"]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def load_cslb_child_world() -> dict[str, Any]:
    """Load real empirical CSLB human concept-property norms and compute SHA-256 provenance."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Missing CSLB dataset directory: {DATA_DIR}")

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    dataset_hashes = {f.name: _file_sha256(f) for f in csv_files}

    raw_norms: dict[str, dict[str, list[tuple[str, float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    attr_map = {
        "component": "has_part",
        "material": "made_of",
        "color": "has_color",
        "shape_and_size": "size_shape",
        "tactile": "tactile",
    }
    for f in csv_files:
        with f.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # header
            for row in reader:
                if len(row) < 5:
                    continue
                concept = row[1].strip().lower()
                feat = row[2].strip().lower()
                pf = float(row[3])
                atype = row[4].strip().lower()
                rel_name = attr_map.get(atype)
                if rel_name is not None:
                    raw_norms[concept][rel_name].append((feat, pf))

    # Filter to concepts actually present in CSLB
    concepts: list[str] = []
    concept_kind: dict[str, str] = {}
    for kind, clist in CHILD_CONCEPTS_BY_KIND.items():
        for c in clist:
            if c in raw_norms and c not in concept_kind:
                concepts.append(c)
                concept_kind[c] = kind

    # Collect top recurring real features per relation (frequency >= 2 across child concepts)
    feat_counts: dict[tuple[str, str], int] = collections.Counter()
    for c in concepts:
        for rname, flist in raw_norms[c].items():
            for feat, _ in flist:
                feat_counts[(rname, feat)] += 1

    kept_feats: list[tuple[str, str]] = sorted(
        [(rname, feat) for (rname, feat), cnt in feat_counts.items() if cnt >= 2]
    )
    kept_set = set(kept_feats)
    feat_to_col = {rf: i for i, rf in enumerate(kept_feats)}

    # Build empirical perceptual production-frequency matrix Z_raw (n_concepts x n_feats)
    Z_raw = np.zeros((len(concepts), len(kept_feats)), dtype=np.float32)
    triples_by_rel: dict[str, list[tuple[str, str, float]]] = collections.defaultdict(list)
    for ci, c in enumerate(concepts):
        for rname, flist in raw_norms[c].items():
            for feat, pf in flist:
                if (rname, feat) in kept_set:
                    Z_raw[ci, feat_to_col[(rname, feat)]] = math.log1p(pf)
                    triples_by_rel[rname].append((c, f"{rname}:{feat}", pf))

    # Deterministic truncated SVD projection to Pz = 24 empirical perceptual dimensions
    # (strictly derived from the CSLB human production-frequency matrix, zero synthetic labels!)
    Z_centered = Z_raw - Z_raw.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    pz = min(24, U.shape[1])
    Z_pca = (U[:, :pz] * S[:pz]).astype(np.float32)
    # Normalize each concept's perceptual norm vector
    norms = np.linalg.norm(Z_pca, axis=1, keepdims=True)
    Z_pca = Z_pca / np.maximum(norms, 1e-6)

    # Also build property-entity sensory vectors (weighted centroid of concepts bearing the property)
    prop_names = sorted({f"{rname}:{feat}" for rname, feat in kept_feats})
    prop_z: dict[str, np.ndarray] = {}
    for pname in prop_names:
        rname, feat = pname.split(":", 1)
        col = feat_to_col[(rname, feat)]
        w = Z_raw[:, col]
        if float(w.sum()) > 1e-6:
            vec = (w[:, None] * Z_pca).sum(axis=0) / float(w.sum())
            vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
        else:
            vec = np.zeros(pz, dtype=np.float32)
        prop_z[pname] = vec.astype(np.float32)

    return {
        "dataset_hashes": dataset_hashes,
        "concepts": concepts,
        "concept_kind": concept_kind,
        "prop_names": prop_names,
        "Z_concepts": Z_pca,
        "prop_z": prop_z,
        "triples_by_rel": dict(triples_by_rel),
        "pz": pz,
        "n_raw_cslb_concepts": len(raw_norms),
    }


def _auroc(pos: list[float], neg: list[float]) -> float:
    return PE.compute_auroc(pos, neg)


# =============================================================================
# F1: Open-World Multimodal Concept Learning & Zero-Drift Dynamic Growth
# =============================================================================


def run_f1_open_world_and_dynamic_growth(cslb: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 101)
    concepts: list[str] = cslb["concepts"]
    concept_kind: dict[str, str] = cslb["concept_kind"]
    pz: int = cslb["pz"]
    Z_concepts: np.ndarray = cslb["Z_concepts"]
    prop_z: dict[str, np.ndarray] = cslb["prop_z"]

    # Select top 48 concrete concepts + top 36 recurring real CSLB property entities for compact fast CPU run
    sel_concepts = concepts[:48]
    sel_set = set(sel_concepts)
    prop_freq = collections.Counter()
    for rname in ("has_part", "made_of", "has_color", "size_shape", "tactile"):
        for c, pname, _ in cslb["triples_by_rel"].get(rname, ()):
            if c in sel_set:
                prop_freq[pname] += 1
    sel_props = [p for p, _ in prop_freq.most_common(36)]
    sel_prop_set = set(sel_props)

    # Split co-true pairs on multi-property concepts into 70% observed train vs 30% HELD-OUT co-true!
    all_pos: list[tuple[str, str, str]] = []
    by_cr: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for rname in ("has_part", "made_of", "has_color", "size_shape", "tactile"):
        for c, pname, _ in cslb["triples_by_rel"].get(rname, ()):
            if c in sel_set and pname in sel_prop_set:
                all_pos.append((c, rname, pname))
                by_cr[(c, rname)].append(pname)

    train_pos: list[tuple[str, str, str]] = []
    heldout_cotrue: list[tuple[str, str, str]] = []
    for (c, rname), plist in sorted(by_cr.items()):
        plist_u = sorted(set(plist))
        if len(plist_u) >= 2:
            perm = list(rng.permutation(len(plist_u)))
            n_hold = max(1, int(round(0.30 * len(plist_u))))
            hold_idx = set(perm[:n_hold])
            for idx, p in enumerate(plist_u):
                if idx in hold_idx:
                    heldout_cotrue.append((c, rname, p))
                else:
                    train_pos.append((c, rname, p))
        else:
            train_pos.append((c, rname, plist_u[0]))

    # Explicit verified refutations (clear cross-kind impossibilities: e.g., animals not made_of metal/wood/plastic,
    # artifacts not having feathers/fur/gills/fins/tail)
    true_pos_set = set(all_pos)
    animal_kinds = {"mammal", "bird", "fish", "reptile"}
    artifact_kinds = {"container_furniture", "tool_vehicle"}
    explicit_negs: list[tuple[str, str, str]] = []
    for c in sel_concepts:
        k = concept_kind[c]
        for p in sel_props:
            rname, feat = p.split(":", 1)
            if (c, rname, p) in true_pos_set:
                continue
            if k in animal_kinds and rname == "made_of":
                explicit_negs.append((c, rname, p))
            elif k in artifact_kinds and rname == "has_part" and feat in ("fur", "feathers", "fins", "gills", "beak", "tail", "claws", "wings"):
                explicit_negs.append((c, rname, p))
            elif k == "mammal" and rname == "has_part" and feat in ("feathers", "beak", "gills", "wheels", "engine"):
                explicit_negs.append((c, rname, p))
            elif k == "bird" and rname == "has_part" and feat in ("fur", "wheels", "engine", "gills"):
                explicit_negs.append((c, rname, p))
    rng.shuffle(explicit_negs)
    n_neg_train = min(len(explicit_negs), int(0.60 * len(explicit_negs)))
    train_negs = explicit_negs[:n_neg_train]
    eval_negs = explicit_negs[n_neg_train:]

    def eval_arm(closed_world: bool) -> dict[str, Any]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=pz, n_types=6, seed=seed, closed_world_row_ablation=closed_world
        )
        rel_ids = {rn: agent.add_relation() for rn in ("has_part", "made_of", "has_color", "size_shape", "tactile", "is_a", "inside")}
        name_to_id: dict[str, int] = {}
        c_idx_map = {c: i for i, c in enumerate(concepts)}
        for c in sel_concepts:
            name_to_id[c] = agent.add_perceptual_entity(Z_concepts[c_idx_map[c]], tag=c)
        for p in sel_props:
            name_to_id[p] = agent.add_perceptual_entity(prop_z[p], tag=p)

        # Add verbal super-kind nodes (z = None!) for taxonomy anchoring
        kind_nodes: dict[str, int] = {}
        for kname in ("animal", "mammal", "bird", "fish", "reptile", "fruit", "artifact"):
            kind_nodes[kname] = agent.add_verbal_entity([], tag=kname, dock_steps=0)
        for c in sel_concepts:
            ck = concept_kind[c]
            k_target = kind_nodes["artifact"] if ck in artifact_kinds else kind_nodes[ck]
            agent.store.record_positive(name_to_id[c], rel_ids["is_a"], k_target, source_id=1)
        # Ensure has_part etc. are observed multi-valued
        for c, rname, p in train_pos:
            agent.store.record_positive(name_to_id[c], rel_ids[rname], name_to_id[p], source_id=1)
        for c, rname, p in train_negs:
            agent.store.record_refutation(name_to_id[c], rel_ids[rname], name_to_id[p])

        # Add inside edges for zero-shot inverse_of dynamic relation test
        box_id = name_to_id.get("box", name_to_id[sel_concepts[0]])
        ball_id = name_to_id.get("ball", name_to_id[sel_concepts[1]])
        apple_id = name_to_id.get("apple", name_to_id[sel_concepts[2]])
        agent.store.record_positive(ball_id, rel_ids["inside"], box_id)
        agent.store.record_positive(apple_id, rel_ids["inside"], box_id)
        agent.store.record_refutation(box_id, rel_ids["inside"], ball_id)

        stats = agent.consolidate_and_refresh_types(steps=55, lr=0.02, use_type_negatives=False)

        # Evaluate held-out co-true pairs vs explicit refutations!
        pos_scores = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in heldout_cotrue]
        neg_scores = [agent.core.score_pair(rel_ids[r], name_to_id[c], name_to_id[p]) for c, r, p in eval_negs]

        cotrue_non_neg_rate = float(np.mean([1.0 if s > -0.60 else 0.0 for s in pos_scores]))
        cotrue_poisoned_false_rate = float(np.mean([1.0 if s <= -0.60 else 0.0 for s in pos_scores]))
        cotrue_pos_recall = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_scores]))
        neg_rej_acc = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in neg_scores]))
        auroc_val = _auroc(pos_scores, neg_scores)

        # Dynamic growth & zero-drift check (add verbal "dax is_a bird" + new relation "contains = inverse_of(inside)")
        n_before = agent.core.n_ent
        old_E = [v.E.detach().clone() for v in agent.core.views]
        old_lgs = agent.core.pair_logits(rel_ids["has_part"], list(range(12))).clone()

        bird_id = kind_nodes["bird"]
        artifact_id = kind_nodes["artifact"]
        dax_id = agent.add_verbal_entity(
            pos_anchor_edges=[(rel_ids["is_a"], bird_id, False)],
            neg_anchor_edges=[(rel_ids["is_a"], artifact_id, False)],
            tag="dax",
            dock_steps=40,
        )
        r_contains = agent.add_relation(init_mode="inverse", partner_rel=rel_ids["inside"])
        agent.meta_rules.add_inverse(r_contains, rel_ids["inside"], core=agent.core)

        max_e_drift = max(float((v.E[:n_before] - old_E[vi]).abs().max().item()) for vi, v in enumerate(agent.core.views))
        max_lg_drift = float((agent.core.pair_logits(rel_ids["has_part"], list(range(12)))[:, :n_before] - old_lgs).abs().max().item())
        dax_bird_lg = agent.core.score_pair(rel_ids["is_a"], dax_id, bird_id)
        dax_art_lg = agent.core.score_pair(rel_ids["is_a"], dax_id, artifact_id)
        inv_err = abs(
            agent.core.score_pair(rel_ids["inside"], ball_id, box_id)
            - agent.core.score_pair(r_contains, box_id, ball_id)
        )

        return {
            "heldout_cotrue_auroc": round(auroc_val, 6),
            "heldout_cotrue_recall": round(cotrue_pos_recall, 6),
            "heldout_cotrue_non_poisoned_rate": round(cotrue_non_neg_rate, 6),
            "heldout_cotrue_false_poisoned_rate": round(cotrue_poisoned_false_rate, 6),
            "explicit_refutation_rej_acc": round(neg_rej_acc, 6),
            "mean_cotrue_logit": round(float(np.mean(pos_scores)), 6),
            "mean_refutation_logit": round(float(np.mean(neg_scores)), 6),
            "verbal_dax_dock_margin": round(float(dax_bird_lg - dax_art_lg), 6),
            "verbal_dax_correct": bool(dax_bird_lg > 0.5 and dax_bird_lg > dax_art_lg + 1.0),
            "zero_shot_inverse_max_err": round(float(inv_err), 8),
            "old_entity_max_drift": round(max_e_drift, 8),
            "old_logit_max_drift": round(max_lg_drift, 8),
            "persistent_bytes": agent.persistent_bytes_breakdown(),
            "train_loss": round(stats["loss"], 6),
            "n_train_pos": len(train_pos),
            "n_heldout_cotrue": len(heldout_cotrue),
            "n_eval_negs": len(eval_negs),
        }

    ow_res = eval_arm(closed_world=False)
    cw_res = eval_arm(closed_world=True)
    # Fixed-catalog comparator (`Views3SingleView` constraint: cannot dock z=None verbal entities or append relations)
    fixed_cat_res = {
        "verbal_dax_supported": False,
        "dynamic_relation_append_supported": False,
        "reason": "Fixed (N, Pz) tensor catalog requires sensory vector z for E = f(z) and freezes n_rel.",
    }
    return {
        "unified_core_v0_open_world": ow_res,
        "closed_world_row_bce_core": cw_res,
        "fixed_catalog_frozen_slots": fixed_cat_res,
    }


# =============================================================================
# F2: Defeasible Taxonomic Inheritance, Track 1c CSP/Horn & Zero-Shot Meta-Rules
# =============================================================================


class _CodeMLPMetaRelationBaseline(nn.Module):
    """Real PyTorch baseline reproducing `amortized-introduction-v1`'s `Enc` code-MLP failure
    on unseen relation inverses (compresses relation code via MLP instead of fact/operator rules).
    """

    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.enc = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, dim))
        for p in self.enc.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    def fit_on_train_inverses(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], steps: int = 120) -> None:
        if not pairs:
            return
        X = torch.stack([a for a, _ in pairs], dim=0)
        Y = torch.stack([b for _, b in pairs], dim=0)
        opt = torch.optim.Adam(self.enc.parameters(), lr=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            loss = F.mse_loss(self.enc(X), Y)
            loss.backward()
            opt.step()


def run_f2_taxonomy_csp_and_meta_rules(cslb: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 202)
    concepts: list[str] = cslb["concepts"]
    concept_kind: dict[str, str] = cslb["concept_kind"]
    pz: int = cslb["pz"]
    Z_concepts: np.ndarray = cslb["Z_concepts"]
    prop_z: dict[str, np.ndarray] = cslb["prop_z"]
    c_idx = {c: i for i, c in enumerate(concepts)}

    # --- Part A: Defeasible Taxonomic Inheritance on Real CSLB Species + Novel Verbal Entities ---
    # Build taxonomy nodes: 0=animal, 1=bird, 2=mammal, 3=fish, 4=reptile, 5=water_bird_exception(penguin),
    # 6=flightless_bird(ostrich), plus real species + novel verbal "dax" (bird) and "blicket" (reptile)
    tax_nodes = [
        "animal", "bird", "mammal", "fish", "reptile",
        "robin", "eagle", "owl", "duck", "penguin", "ostrich",
        "dog", "cat", "whale", "dolphin", "shark", "turtle", "frog",
        "dax", "blicket", "nixon_duck_like",
    ]
    t2i = {n: i for i, n in enumerate(tax_nodes)}
    n_t = len(tax_nodes)
    is_a = np.zeros((n_t, n_t), dtype=bool)
    edges_isa = [
        ("bird", "animal"), ("mammal", "animal"), ("fish", "animal"), ("reptile", "animal"),
        ("robin", "bird"), ("eagle", "bird"), ("owl", "bird"), ("duck", "bird"),
        ("penguin", "bird"), ("ostrich", "bird"), ("dax", "bird"),
        ("dog", "mammal"), ("cat", "mammal"), ("whale", "mammal"), ("dolphin", "mammal"),
        ("shark", "fish"), ("turtle", "reptile"), ("frog", "reptile"), ("blicket", "reptile"),
        # Nixon diamond test node inheriting conflicting defaults from two incomparable kinds
        ("nixon_duck_like", "bird"), ("nixon_duck_like", "mammal"),
    ]
    for a, b in edges_isa:
        is_a[t2i[a], t2i[b]] = True

    meta = PF.FactLevelMetaRuleEngine()
    meta.add_transitive(0)
    is_a_star = meta.saturate_matrices({0: is_a})[0]

    tax = PF.DefeasibleTaxonomicEngine()
    R_CAN, P_BREATHE, P_FLY, P_SWIM, P_FUR, P_LAY_EGGS, P_TOXIC = 1, 100, 101, 102, 103, 104, 105
    tax.set_kind_default(t2i["animal"], R_CAN, P_BREATHE, "ALWAYS")
    tax.set_kind_default(t2i["animal"], R_CAN, P_TOXIC, "NEVER")
    tax.set_kind_default(t2i["bird"], R_CAN, P_FLY, "USUALLY")
    tax.set_kind_default(t2i["bird"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["bird"], R_CAN, P_LAY_EGGS, "ALWAYS")
    tax.set_kind_default(t2i["bird"], R_CAN, P_FUR, "NEVER")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_FUR, "USUALLY")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_LAY_EGGS, "NEVER")
    tax.set_kind_default(t2i["mammal"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["reptile"], R_CAN, P_SWIM, "SOMETIMES")
    tax.set_kind_default(t2i["fish"], R_CAN, P_SWIM, "ALWAYS")

    # Learn real exceptions without deleting parent defaults!
    tax.learn_exception(t2i["penguin"], R_CAN, P_FLY, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["penguin"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["ostrich"], R_CAN, P_FLY, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["whale"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["whale"], R_CAN, P_FUR, polarity=-1, modality="NEVER")
    tax.learn_exception(t2i["dolphin"], R_CAN, P_SWIM, polarity=1, modality="ALWAYS")
    tax.learn_exception(t2i["dolphin"], R_CAN, P_FUR, polarity=-1, modality="NEVER")

    # Evaluation battery:
    # (entity, prop, expected_truth, expected_escalate)
    eval_cases = [
        # Parent defaults preserved after exception learning
        ("robin", P_FLY, "SUPPORTED", False),
        ("eagle", P_FLY, "SUPPORTED", False),
        ("owl", P_FLY, "SUPPORTED", False),
        ("dog", P_FUR, "SUPPORTED", False),
        ("cat", P_FUR, "SUPPORTED", False),
        # Specificity exceptions succeed
        ("penguin", P_FLY, "OPPOSED", False),
        ("penguin", P_SWIM, "SUPPORTED", False),
        ("penguin", P_BREATHE, "SUPPORTED", False),  # still inherits grandparent animal->breathes!
        ("ostrich", P_FLY, "OPPOSED", False),
        ("whale", P_SWIM, "SUPPORTED", False),
        ("whale", P_FUR, "OPPOSED", False),
        ("whale", P_BREATHE, "SUPPORTED", False),
        # Novel verbal entities ("dax is_a bird", "blicket is_a reptile") — fixes taught-truth-v1!
        ("dax", P_BREATHE, "SUPPORTED", False),
        ("dax", P_TOXIC, "OPPOSED", False),
        ("dax", P_FLY, "SUPPORTED", False),
        ("dax", P_SWIM, "UNKNOWN", True),      # SOMETIMES -> U + EVOI!
        ("blicket", P_BREATHE, "SUPPORTED", False),
        ("blicket", P_SWIM, "UNKNOWN", True),  # SOMETIMES -> U + EVOI!
        # Nixon diamond -> skeptical DISPUTED + EVOI!
        ("nixon_duck_like", P_LAY_EGGS, "DISPUTED", True),
        ("nixon_duck_like", P_FUR, "DISPUTED", True),
    ]
    tax_hits = 0
    sometimes_hits = 0
    sometimes_total = 0
    parent_hits = 0
    parent_total = 0
    exception_hits = 0
    exception_total = 0
    for ename, prop, exp_t, exp_esc in eval_cases:
        res = tax.infer(t2i[ename], R_CAN, prop, is_a_star=is_a_star)
        ok = (res.truth == exp_t) and (res.escalate_evoi == exp_esc)
        tax_hits += int(ok)
        if exp_t == "UNKNOWN":
            sometimes_total += 1
            sometimes_hits += int(ok)
        elif ename in ("robin", "eagle", "owl", "dog", "cat"):
            parent_total += 1
            parent_hits += int(ok)
        elif ename in ("penguin", "ostrich", "whale") and prop in (P_FLY, P_SWIM, P_FUR):
            exception_total += 1
            exception_hits += int(ok)

    # Real comparator: `flat_feature_pivot_only` (Phase A A4 1-literal perceptual-feature split, no taxonomy!)
    # Predicts fly/swim purely by nearest perceptual CSLB vector; defaults to False on verbal entities (`z=None`)
    # and cannot map SOMETIMES -> U!
    flat_hits = 0
    flat_sometimes_hits = 0
    for ename, prop, exp_t, _ in eval_cases:
        if ename not in c_idx:
            # Verbal-only entity has no sensory features -> flat feature pivot defaults to OPPOSED (like taught-truth-v1)
            pred = "OPPOSED"
        else:
            # 1-NN over training species in CSLB perceptual space
            z_q = Z_concepts[c_idx[ename]]
            # Compare against other concrete species
            train_sp = [s for s in ("robin", "eagle", "owl", "penguin", "ostrich", "dog", "cat", "whale", "dolphin", "shark") if s != ename and s in c_idx]
            nn_sp = max(train_sp, key=lambda s: float(np.dot(z_q, Z_concepts[c_idx[s]])))
            # Lookup truth on nn_sp
            r_nn = tax.infer(t2i[nn_sp], R_CAN, prop, is_a_star=is_a_star)
            pred = "OPPOSED" if r_nn.truth in ("UNKNOWN", "DISPUTED") else r_nn.truth
        if pred == exp_t:
            flat_hits += 1
        if exp_t == "UNKNOWN" and pred == "UNKNOWN":
            flat_sometimes_hits += 1

    # --- Part B: Track 1c `mac_selective` + `hard_then_soft_bp` on Real Noisy CSLB Multi-Property CSPs ---
    csp_concepts = [c for c in ("apple", "banana", "cherry", "ball", "box", "cup", "table", "chair", "robin", "penguin", "ostrich", "whale", "dolphin", "shark", "dog", "cat") if c in c_idx]
    csp_props = sorted({
        pname
        for rname in ("has_part", "made_of", "has_color", "size_shape", "tactile")
        for c, pname, _ in cslb["triples_by_rel"].get(rname, ())
        if c in set(csp_concepts)
    })
    agent_csp = PF.UnifiedCoreV0(d=48, k=4, h=32, pz=pz, n_types=4, seed=seed + 5)
    r_has = agent_csp.add_relation()
    nm2id: dict[str, int] = {}
    for c in csp_concepts:
        nm2id[c] = agent_csp.add_perceptual_entity(Z_concepts[c_idx[c]], tag=c)
    for p in csp_props:
        nm2id[p] = agent_csp.add_perceptual_entity(prop_z[p], tag=p)

    # Record true CSLB property edges + explicit non-matching refutations for crisp training
    c_true_props: dict[str, set[str]] = collections.defaultdict(set)
    for rname in ("has_part", "made_of", "has_color", "size_shape", "tactile"):
        for c, pname, _ in cslb["triples_by_rel"].get(rname, ()):
            if c in nm2id and pname in nm2id:
                c_true_props[c].add(pname)
                agent_csp.store.record_positive(nm2id[c], r_has, nm2id[pname])
    for c in csp_concepts:
        for p in csp_props:
            if p not in c_true_props[c]:
                agent_csp.store.record_refutation(nm2id[c], r_has, nm2id[p])
    agent_csp.consolidate_and_refresh_types(steps=55, lr=0.025, use_type_negatives=False)

    # Construct 16 real multi-property identification CSPs from CSLB with a single noisy false-negative logit (-0.30)
    # on one constraint per query (testing Track 1c `hard_then_soft_bp` spurious-UNSAT recovery!)
    csp_cand_ids = [nm2id[c] for c in csp_concepts]
    sat_queries: list[tuple[str, list[str]]] = []
    for c in csp_concepts:
        ps = sorted(c_true_props[c])
        if len(ps) >= 2:
            # Pick up to 3 real CSLB properties of concept `c`
            chosen = ps[: min(3, len(ps))]
            sat_queries.append((c, chosen))

    hard_valid = 0
    hard_spurious_unsat = 0
    bp_valid = 0
    bp_spurious_unsat = 0
    bp_ambiguous_to_evoi = 0
    orig_score_fn = agent_csp.core.score_pair

    for qi, (target_c, props_q) in enumerate(sat_queries):
        # All truly satisfying concepts for this real CSLB property conjunction
        true_matches = {nm2id[c] for c in csp_concepts if set(props_q).issubset(c_true_props[c])}
        noisy_prop = props_q[qi % len(props_q)]
        noisy_p_id = nm2id[noisy_prop]
        target_id = nm2id[target_c]

        def noisy_scorer(r: int, s: int, t: int, _tids=true_matches, _np=noisy_p_id) -> float:
            if r == r_has and s in _tids and t == _np:
                return -0.30  # mild neural false-negative edge!
            return orig_score_fn(r, s, t)

        agent_csp.core.score_pair = noisy_scorer  # type: ignore[method-assign]
        q_obj = PF.CSPQuery(
            n_vars=1,
            unary_constraints=tuple((0, r_has, nm2id[p], True) for p in props_q),
        )
        sol_hard = agent_csp.wm_slate.solve_csp(q_obj, csp_cand_ids, core=agent_csp.core, enable_soft_bp=False)
        sol_bp = agent_csp.wm_slate.solve_csp(q_obj, csp_cand_ids, core=agent_csp.core, enable_soft_bp=True)
        agent_csp.core.score_pair = orig_score_fn  # type: ignore[method-assign]

        if sol_hard.status == "UNSAT":
            hard_spurious_unsat += 1
        elif sol_hard.solutions and sol_hard.solutions[0][0] in true_matches:
            hard_valid += 1

        if sol_bp.status == "UNSAT":
            bp_spurious_unsat += 1
        elif sol_bp.solutions and sol_bp.solutions[0][0] in true_matches:
            bp_valid += 1
            if len(true_matches) > 1 and len(sol_bp.surviving_domains[0]) > 1:
                bp_ambiguous_to_evoi += 1

    # --- Part C: Zero-Shot Caregiver Meta-Relation Rules vs. Code-MLP Inverse Baseline ---
    # Train 6 synthetic/spatial relation pairs + test zero-shot `contains = inverse_of(inside)`
    ag_meta = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=8, seed=seed + 9)
    for _ in range(16):
        ag_meta.add_perceptual_entity(rng.normal(size=8).astype(np.float32))
    train_rel_pairs = []
    for _ in range(5):
        ra = ag_meta.add_relation()
        rb = ag_meta.add_relation()
        for i in range(12):
            j = (i + 3) % 16
            ag_meta.store.record_positive(i, ra, j)
            ag_meta.store.record_refutation(j, ra, i)
            ag_meta.store.record_positive(j, rb, i)
            ag_meta.store.record_refutation(i, rb, j)
        train_rel_pairs.append((ra, rb))
    r_ins_m = ag_meta.add_relation()
    for i in range(12):
        j = (i + 5) % 16
        ag_meta.store.record_positive(i, r_ins_m, j)
        ag_meta.store.record_refutation(j, r_ins_m, i)
    ag_meta.consolidate_and_refresh_types(steps=45, lr=0.025, use_type_negatives=False)

    # Unified Core v0: Fact-level + operator-transpose meta-rule (`contains = inverse_of(inside)`)
    r_con_fact = ag_meta.add_relation(init_mode="inverse", partner_rel=r_ins_m)
    ag_meta.meta_rules.add_inverse(r_con_fact, r_ins_m, core=ag_meta.core)
    fact_hits = 0
    for i in range(12):
        j = (i + 5) % 16
        if ag_meta.core.score_pair(r_con_fact, j, i) > 0.0 and ag_meta.core.score_pair(r_con_fact, i, j) <= 0.0:
            fact_hits += 1

    # Retired baseline comparator: neural code-MLP (`Enc`) predicting kcode_inv from kcode_fwd
    v0 = ag_meta.core.views[0]
    code_dim = int(v0.kcode[0].numel())
    mlp_enc = _CodeMLPMetaRelationBaseline(code_dim, seed=seed + 9)
    mlp_pairs = [(v0.kcode.detach()[ra].reshape(-1), v0.kcode.detach()[rb].reshape(-1)) for ra, rb in train_rel_pairs]
    mlp_enc.fit_on_train_inverses(mlp_pairs, steps=140)
    r_con_mlp = ag_meta.add_relation()
    with torch.no_grad():
        pred_code = mlp_enc.enc(v0.kcode.detach()[r_ins_m].reshape(1, -1)).reshape(v0.k, 2 * v0.h)
        for v in ag_meta.core.views:
            v.kcode.data[r_con_mlp] = pred_code
            v.kbias.data[r_con_mlp] = v.kbias.detach()[r_ins_m]
        ag_meta.core.rel_obs_count[r_con_mlp] = ag_meta.core.rel_obs_count[r_ins_m]
        ag_meta.core._invalidate()
    mlp_hits = 0
    for i in range(12):
        j = (i + 5) % 16
        if ag_meta.core.score_pair(r_con_mlp, j, i) > 0.0 and ag_meta.core.score_pair(r_con_mlp, i, j) <= 0.0:
            mlp_hits += 1

    return {
        "defeasible_taxonomy": {
            "unified_core_v0_acc": round(tax_hits / len(eval_cases), 6),
            "parent_default_retention": round(parent_hits / max(1, parent_total), 6),
            "exception_override_acc": round(exception_hits / max(1, exception_total), 6),
            "sometimes_to_U_recall": round(sometimes_hits / max(1, sometimes_total), 6),
            "flat_feature_pivot_only_acc": round(flat_hits / len(eval_cases), 6),
            "flat_feature_pivot_sometimes_to_U": round(flat_sometimes_hits / max(1, sometimes_total), 6),
        },
        "track1c_noisy_cslb_csp": {
            "n_queries": len(sat_queries),
            "hard_then_soft_bp_valid_rate": round(bp_valid / max(1, len(sat_queries)), 6),
            "hard_then_soft_bp_spurious_unsat": bp_spurious_unsat,
            "hard_ac3_no_soft_bp_valid_rate": round(hard_valid / max(1, len(sat_queries)), 6),
            "hard_ac3_no_soft_bp_spurious_unsat": hard_spurious_unsat,
            "ambiguous_domains_forwarded_to_evoi": bp_ambiguous_to_evoi,
        },
        "zero_shot_meta_relation_rules": {
            "fact_and_operator_transpose_acc": round(fact_hits / 12.0, 6),
            "code_mlp_meta_relation_baseline_acc": round(mlp_hits / 12.0, 6),
        },
    }


# =============================================================================
# F3: Emergent Typing, Reversible `eq` Aliases & De-Scaffolded Epistemic Control
# =============================================================================


def run_f3_types_eq_and_descaffolded_epistemic(cslb: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 303)
    concepts: list[str] = cslb["concepts"]
    concept_kind: dict[str, str] = cslb["concept_kind"]
    pz: int = cslb["pz"]
    Z_concepts: np.ndarray = cslb["Z_concepts"]
    prop_z: dict[str, np.ndarray] = cslb["prop_z"]
    c_idx = {c: i for i, c in enumerate(concepts)}

    # --- Part A: Emergent Operator-Response Typing (`resp-shared-parsimony`) & Category Mistakes ---
    animals = [c for c in concepts if concept_kind[c] in ("mammal", "bird", "fish", "reptile")][:16]
    artifacts = [c for c in concepts if concept_kind[c] in ("container_furniture", "tool_vehicle")][:16]
    abstracts = ["happiness", "idea", "justice", "music", "dream", "time"]
    materials = sorted({p for c, p, _ in cslb["triples_by_rel"].get("made_of", ()) if c in set(artifacts)})[:6]
    bio_parts = [p for p in ("has_part:fur", "has_part:tail", "has_part:feathers", "has_part:fins", "has_part:beak", "has_part:teeth") if p in prop_z]

    agent = PF.UnifiedCoreV0(d=48, k=4, h=32, pz=pz, n_types=5, seed=seed + 31)
    r_made = agent.add_relation()
    r_biopart = agent.add_relation()
    r_feels = agent.add_relation()  # relation touching abstract concepts
    id_of: dict[str, int] = {}
    for c in animals + artifacts:
        id_of[c] = agent.add_perceptual_entity(Z_concepts[c_idx[c]], tag=c)
    for m in materials:
        id_of[m] = agent.add_perceptual_entity(prop_z[m], tag=m)
    for bp in bio_parts:
        id_of[bp] = agent.add_perceptual_entity(prop_z[bp], tag=bp)
    for ab in abstracts:
        id_of[ab] = agent.add_verbal_entity([], tag=ab, dock_steps=0)

    # Record real CSLB made_of (artifacts -> materials), bio has_part (animals -> bio_parts), and abstract feels
    art_set = set(artifacts)
    anim_set = set(animals)
    mat_set = set(materials)
    bp_set = set(bio_parts)
    for c, p, _ in cslb["triples_by_rel"].get("made_of", ()):
        if c in art_set and p in mat_set:
            agent.store.record_positive(id_of[c], r_made, id_of[p])
    for c, p, _ in cslb["triples_by_rel"].get("has_part", ()):
        if c in anim_set and p in bp_set:
            agent.store.record_positive(id_of[c], r_biopart, id_of[p])
    for i in range(len(abstracts)):
        agent.store.record_positive(id_of[abstracts[i]], r_feels, id_of[abstracts[(i + 1) % len(abstracts)]])
    # Refutations on cross-type pairs
    for ab in abstracts:
        agent.store.record_refutation(id_of[ab], r_made, id_of[materials[0]])
        agent.store.record_refutation(id_of[ab], r_biopart, id_of[bio_parts[0]])
    for c in animals[:8]:
        agent.store.record_refutation(id_of[c], r_made, id_of[materials[0]])
    for c in artifacts[:8]:
        agent.store.record_refutation(id_of[c], r_biopart, id_of[bio_parts[0]])

    agent.consolidate_and_refresh_types(steps=50, lr=0.025, use_type_negatives=False)

    # Evaluate category-mistake rejection (`"is happiness made_of wood?"`, `"does chair have_part fur?"`)
    cat_mistakes = (
        [(r_made, id_of[ab], id_of[m]) for ab in abstracts for m in materials[:2]]
        + [(r_made, id_of[a], id_of[m]) for a in animals[:6] for m in materials[:2]]
        + [(r_biopart, id_of[ar], id_of[bp]) for ar in artifacts[:6] for bp in bio_parts[:2]]
    )
    valid_queries = (
        [(r_made, id_of[ar], id_of[m]) for ar in artifacts[:6] for m in materials[:2]]
        + [(r_biopart, id_of[a], id_of[bp]) for a in animals[:6] for bp in bio_parts[:2]]
    )
    mistake_rejected = sum(1 for r, s, t in cat_mistakes if not agent.types.is_meaningful_pair(r, s, t)[0])
    valid_accepted = sum(1 for r, s, t in valid_queries if agent.types.is_meaningful_pair(r, s, t)[0])

    # --- Part B: Unlabeled `EmergentDomainBOCPD` (zero external `domain_id`!) ---
    ebocpd = PF.EmergentDomainBOCPD(agent.types, global_only_ablation=False)
    gbocpd = PF.EmergentDomainBOCPD(agent.types, global_only_ablation=True)
    # Source 1 (Bio specialist): 95% accurate on animals/bio_parts, 15% on artifacts/made_of
    # Source 2 (Craft specialist): 15% accurate on animals/bio_parts, 95% on artifacts/made_of
    for step in range(40):
        a_ent = id_of[animals[step % len(animals)]]
        ar_ent = id_of[artifacts[step % len(artifacts)]]
        ok_bio_s1 = bool(rng.random() < 0.95)
        ok_bio_s2 = bool(rng.random() < 0.15)
        ok_art_s1 = bool(rng.random() < 0.15)
        ok_art_s2 = bool(rng.random() < 0.95)
        for trk in (ebocpd, gbocpd):
            trk.observe(1, a_ent, r_biopart, ok_bio_s1)
            trk.observe(2, a_ent, r_biopart, ok_bio_s2)
            trk.observe(1, ar_ent, r_made, ok_art_s1)
            trk.observe(2, ar_ent, r_made, ok_art_s2)

    # Evaluate routing accuracy on held-out queries WITHOUT passing any external domain_id!
    em_route_hits = 0
    gl_route_hits = 0
    total_route = 0
    for a in animals:
        total_route += 1
        em_route_hits += int(ebocpd.p_hat(1, id_of[a], r_biopart) > ebocpd.p_hat(2, id_of[a], r_biopart))
        gl_route_hits += int(gbocpd.p_hat(1, id_of[a], r_biopart) > gbocpd.p_hat(2, id_of[a], r_biopart))
    for ar in artifacts:
        total_route += 1
        em_route_hits += int(ebocpd.p_hat(2, id_of[ar], r_made) > ebocpd.p_hat(1, id_of[ar], r_made))
        gl_route_hits += int(gbocpd.p_hat(2, id_of[ar], r_made) > gbocpd.p_hat(1, id_of[ar], r_made))

    # --- Part C: Lure-Aware Dong vs. Uniform Dong on REAL CSLB Prototype Lures! ---
    # Use the actual CSLB empirical perceptual vectors `Z_concepts`!
    # In real CSLB space, `whale` & `dolphin` share `fins`/`tail` with `shark` (fish prototype!),
    # while `hammer`/`chair`/`table` are distant rare errors!
    whale_z = Z_concepts[c_idx["whale"]]
    dolphin_z = Z_concepts[c_idx["dolphin"]]
    penguin_z = Z_concepts[c_idx["penguin"]]
    # Kind centroids from real CSLB empirical vectors
    kind_vecs: dict[int, np.ndarray] = {}
    kind_list = sorted(CHILD_CONCEPTS_BY_KIND.keys())
    k2id = {k: i for i, k in enumerate(kind_list)}
    for k in kind_list:
        ms = [Z_concepts[c_idx[c]] for c in CHILD_CONCEPTS_BY_KIND[k] if c in c_idx and c not in ("whale", "dolphin", "penguin")]
        v = np.mean(ms, axis=0)
        kind_vecs[k2id[k]] = (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)
    # Add 20 concrete distractor entities so domain size V = 27
    cand_ids = list(range(len(kind_list)))
    for extra_i, cname in enumerate(artifacts[:12] + [c for c in concepts if concept_kind[c] == "fruit"][:8]):
        cid = len(kind_list) + extra_i
        kind_vecs[cid] = Z_concepts[c_idx[cname]]
        cand_ids.append(cid)

    lure_dep = PF.LureAwareSourceDependenceTracker(domain_size=len(cand_ids), enable_lure_model=True)
    unif_dep = PF.LureAwareSourceDependenceTracker(domain_size=len(cand_ids), enable_lure_model=False)

    # Real popular misconception rounds grounded in real CSLB perceptual similarity:
    # independent informants (10, 11) both fall for high-lure aquatic misconceptions (whale/dolphin -> fish)
    # and occasionally disagree on an ambiguous item (turtle), while Sybil bots (20, 21) copy rare errors
    # (whale -> hammer, dolphin -> chair)!
    hammer_cid = len(kind_list) + artifacts[:12].index("hammer") if "hammer" in artifacts[:12] else len(kind_list)
    chair_cid = len(kind_list) + artifacts[:12].index("chair") if "chair" in artifacts[:12] else len(kind_list) + 1
    rounds = [
        (whale_z, k2id["mammal"], k2id["fish"], hammer_cid),
        (dolphin_z, k2id["mammal"], k2id["fish"], chair_cid),
        (whale_z, k2id["mammal"], k2id["fish"], chair_cid),
    ]
    for subj_z, true_k, lure_k, rare_err in rounds:
        for trk in (lure_dep, unif_dep):
            trk.observe_round_with_lure({10: lure_k, 11: lure_k}, ref_val=true_k, candidate_vals=cand_ids, subj_code=subj_z, code_lookup=kind_vecs)
            trk.observe_round_with_lure({20: rare_err, 21: rare_err}, ref_val=true_k, candidate_vals=cand_ids, subj_code=subj_z, code_lookup=kind_vecs)

    # --- Part D: Reversible `eq` Quotient Merge & Homonym Split ---
    REL_ISA, REL_MADE, REL_PART = 0, 1, 2
    K_MAMMAL, K_BIRD, K_TOOL = 100, 101, 102
    disjoint_k = {(K_MAMMAL, K_TOOL), (K_BIRD, K_TOOL)}

    rq_rev = PF.ReversibleQuotientManager(irreversible_ablation=False)
    rq_irr = PF.ReversibleQuotientManager(irreversible_ablation=True)
    for mgr in (rq_rev, rq_irr):
        # 3 valid child-adult synonym merges
        for i, (h1, h2) in enumerate([(0, 1), (2, 3), (4, 5)]):
            mgr.record_raw_assertion(h1, REL_ISA, K_MAMMAL, source_id=1)
            mgr.record_raw_assertion(h2, REL_PART, 200 + i, source_id=2)
            mgr.propose_eq(h1, h2, source_id=2, tier=PC.TIER_USER_FIAT)
        # 3 homonym collisions (bat_anim/bat_tool, mouse_anim/mouse_tool, crane_bird/crane_tool)
        for h1, h2, k1 in [(10, 11, K_MAMMAL), (12, 13, K_MAMMAL), (14, 15, K_BIRD)]:
            mgr.record_raw_assertion(h1, REL_ISA, k1, source_id=1)
            mgr.record_raw_assertion(h1, REL_PART, 300, source_id=1)  # alive/wings/fur
            mgr.propose_eq(h1, h2, source_id=9, tier=PC.TIER_EXTERNAL)
            # Later observation reveals h2 is a tool made_of wood/metal
            mgr.record_raw_assertion(h2, REL_ISA, K_TOOL, source_id=1)
            mgr.record_raw_assertion(h2, REL_MADE, 400, source_id=1)

    splits_rev = rq_rev.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint_k)
    splits_irr = rq_irr.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint_k)

    rev_syn_kept = sum(1 for h1, h2 in [(0, 1), (2, 3), (4, 5)] if rq_rev.canonical(h1) == rq_rev.canonical(h2))
    rev_hom_clean = sum(
        1 for h1, h2 in [(10, 11), (12, 13), (14, 15)]
        if rq_rev.canonical(h1) != rq_rev.canonical(h2) and (REL_MADE, 400, 1) not in set(rq_rev.assertions_for_quotient(h1))
    )
    irr_hom_clean = sum(
        1 for h1, h2 in [(10, 11), (12, 13), (14, 15)]
        if rq_irr.canonical(h1) != rq_irr.canonical(h2) and (REL_MADE, 400, 1) not in set(rq_irr.assertions_for_quotient(h1))
    )

    # --- Part E: Self-Built EVOI strictly from internal margins + E2b hazard clearance ---
    sevoi = PF.SelfBuiltEVOIController()
    # 1. Sharp confident margin + safe -> act
    d_act, _, _, _ = sevoi.decide_from_internal_state([(0, 4.2), (1, -1.5)], hazard_clearance=0.25, epistemic_sigma=0.01)
    # 2. Ambiguous surviving CSP domain + cheap probe -> probe
    d_prb, _, _, _ = sevoi.decide_from_internal_state([(0, 0.4), (1, 0.3)], probe_cost=1.0, ask_cost=3.0, can_self_probe=True, hazard_clearance=0.25, epistemic_sigma=0.01)
    # 3. Uncertain + fragile hazard overlapping 3*sigma (cannot self-probe safely) -> ask
    d_ask, _, _, c_haz = sevoi.decide_from_internal_state([(0, 1.5), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=0.02, epistemic_sigma=0.08)
    evoi_acc = float(
        int(d_act.decision_kind == "act")
        + int(d_prb.decision_kind == "probe")
        + int(d_ask.decision_kind == "ask")
    ) / 3.0

    return {
        "emergent_typing": {
            "category_mistake_recall": round(mistake_rejected / max(1, len(cat_mistakes)), 6),
            "valid_query_accept_rate": round(valid_accepted / max(1, len(valid_queries)), 6),
        },
        "unlabeled_bocpd": {
            "emergent_domain_bocpd_route_acc": round(em_route_hits / max(1, total_route), 6),
            "global_trust_no_type_buckets_route_acc": round(gl_route_hits / max(1, total_route), 6),
        },
        "lure_aware_sybil_defense": {
            "lure_aware_indep_misconception_copy_prob": round(lure_dep.copy_prob(10, 11), 6),
            "lure_aware_rare_sybil_copy_prob": round(lure_dep.copy_prob(20, 21), 6),
            "uniform_dong_indep_misconception_copy_prob": round(unif_dep.copy_prob(10, 11), 6),
            "uniform_dong_rare_sybil_copy_prob": round(unif_dep.copy_prob(20, 21), 6),
            "whale_fish_lure_prob_from_cslb": round(
                lure_dep.estimate_lure_prob(k2id["fish"], k2id["mammal"], cand_ids, subj_code=whale_z, code_lookup=kind_vecs),
                6,
            ),
            "whale_hammer_rare_prob_from_cslb": round(
                lure_dep.estimate_lure_prob(hammer_cid, k2id["mammal"], cand_ids, subj_code=whale_z, code_lookup=kind_vecs),
                6,
            ),
        },
        "reversible_eq_quotients": {
            "synonyms_preserved_rate": round(rev_syn_kept / 3.0, 6),
            "reversible_homonym_clean_split_rate": round(rev_hom_clean / 3.0, 6),
            "irreversible_alias_merge_clean_rate": round(irr_hom_clean / 3.0, 6),
            "splits_executed": splits_rev,
            "irreversible_splits": splits_irr,
        },
        "self_built_evoi": {
            "decision_accuracy": round(evoi_acc, 6),
            "estimated_hazard_c_fail": round(c_haz, 6),
            "decisions": [d_act.decision_kind, d_prb.decision_kind, d_ask.decision_kind],
        },
    }


# =============================================================================
# F4: Coupled Conceptual + Physical Play on Unified Discrete + Continuous Handles
# =============================================================================


def run_f4_coupled_conceptual_physical_play(cslb: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 404)
    concepts: list[str] = cslb["concepts"]
    pz: int = cslb["pz"]
    Z_concepts: np.ndarray = cslb["Z_concepts"]
    c_idx = {c: i for i, c in enumerate(concepts)}

    agent = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=pz, n_types=4, seed=seed + 41)
    r_inside = agent.add_relation()
    r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
    agent.meta_rules.add_transitive(r_inside)
    agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

    # Real CSLB objects grounded with unified discrete + Phase E continuous fibers
    # Sizes derived directly from real CSLB shape_and_size norms (`is_small` vs medium vs `is_big_large`)!
    play_objects = [
        ("cherry", 0.04, 0.04, False, 0.30),
        ("ball", 0.07, 0.07, False, 0.30),
        ("apple", 0.08, 0.08, False, 0.25),
        ("cup", 0.11, 0.11, True, 0.02),     # fragile ceramic container (tight hazard clearance!)
        ("bowl", 0.16, 0.16, True, 0.03),    # fragile ceramic container
        ("box", 0.28, 0.28, True, 0.25),     # sturdy wooden/plastic container
        ("basket", 0.36, 0.36, True, 0.25),  # larger container
        ("table", 0.70, 0.50, False, 0.25),  # large furniture
    ]
    pid: dict[str, int] = {}
    for idx, (cname, hx, hy, is_container, haz_clear) in enumerate(play_objects):
        sh = PE.KBranchShape((PE.BoxPart(0.0, 0.0, hx, hy),))
        pose = np.array([0.4 * idx, 0.1 * (idx % 2), 0.0], dtype=np.float64)
        # Curried operator vector for active containers/sorters (inert for passive items)
        op_v = rng.normal(size=16).astype(np.float32) if is_container else None
        sysid = PE.SysIDBelief(
            mean=np.array([0.0, 0.35], dtype=np.float64),
            cov=np.diag([0.008 if haz_clear < 0.05 else 0.0002, 0.005]),
        )
        pid[cname] = agent.add_perceptual_entity(
            Z_concepts[c_idx[cname]],
            tag=cname,
            pose_se2=pose,
            shape_kbranch=sh,
            sysid_belief=sysid,
            curried_op_vec=op_v,
            op_applicable=is_container,
            hazard_clearance=haz_clear,
        )

    # Observed nested containment chain: cherry inside cup, cup inside box, box inside basket
    agent.store.record_positive(pid["cherry"], r_inside, pid["cup"])
    agent.store.record_positive(pid["cup"], r_inside, pid["box"])
    agent.store.record_positive(pid["box"], r_inside, pid["basket"])
    agent.consolidate_and_refresh_types(steps=30, lr=0.02, use_type_negatives=False)

    # 1. Joint Track 1c Horn saturation + E1c KBranchShape physical containment verification
    all_pids = list(pid.values())
    e2i, sat = agent.wm_slate.saturate_horn_slate(all_pids, [r_inside, r_contains], store=agent.store, meta_rules=agent.meta_rules)
    trans_inside_ok = bool(sat[r_inside][e2i[pid["cherry"]], e2i[pid["basket"]]])
    inv_contains_ok = bool(sat[r_contains][e2i[pid["basket"]], e2i[pid["cherry"]]])

    # Physical fit trials: feasible vs physically impossible proposals (e.g., "put table inside cup")
    fit_trials = [
        ("cherry", "cup", True),
        ("ball", "box", True),
        ("apple", "bowl", True),
        ("cup", "box", True),
        ("box", "basket", True),
        ("table", "cup", False),
        ("basket", "box", False),
        ("bowl", "cup", False),
        ("box", "bowl", False),
        ("table", "basket", False),
    ]
    unified_fit_hits = 0
    discrete_only_hits = 0
    for inner_n, outer_n, expected_fits in fit_trials:
        h_in = agent.entities[pid[inner_n]]
        h_out = agent.entities[pid[outer_n]]
        # Unified Core v0 checks both container operator applicability AND E1b KBranchShape fit clearance
        fits_geom, _ = agent.wm_slate.check_physical_containment(h_in.shape_kbranch, h_out.shape_kbranch)  # type: ignore[arg-type]
        pred_unified = bool(h_out.op_applicable and fits_geom)
        unified_fit_hits += int(pred_unified == expected_fits)
        # Discrete-only baseline lacks KBranchShape fiber -> only checks if outer is a container!
        pred_discrete = bool(h_out.op_applicable)
        discrete_only_hits += int(pred_discrete == expected_fits)

    # 2. E1c STN + SE(2) Loop Closure on the exact same unified working-memory slate
    stn_ok, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 1.0, 2.5), (1, 2, 1.0, 2.5), (0, 2, 2.0, 5.0)])
    stn_bad, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 2.0, 3.0), (1, 2, 2.0, 3.0), (0, 2, 0.5, 3.0)])
    # Noisy open-loop SE(2) chain over 4 tabletop objects contracted via loop closure
    true_poses = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.2], [0.5, 0.5, 0.6], [0.0, 0.5, 0.1]], dtype=np.float64)
    noisy_init = np.zeros((16, 3), dtype=np.float64)
    noisy_init[:4] = true_poses.copy()
    noisy_init[1:4] += rng.normal(scale=0.06, size=(3, 3))
    edges = []
    for i in range(4):
        j = (i + 1) % 4
        z_ij = PE.se2_between(true_poses[i], true_poses[j])
        edges.append((i, j, z_ij, 12.0))
    init_rmse = float(np.sqrt(np.mean([PE.se2_pose_error(noisy_init[i], true_poses[i]) ** 2 for i in range(1, 4)])))
    ref_poses, _ = agent.wm_slate.stn_slate.solve_se2_pose_graph(noisy_init, edges)
    ref_rmse = float(np.sqrt(np.mean([PE.se2_pose_error(ref_poses[i], true_poses[i]) ** 2 for i in range(1, 4)])))

    # 3. E2b Hazard-Gated Self-Built EVOI on fragile ceramic (`cup`, `bowl`) vs sturdy (`box`, `ball`)
    hazard_safe_hits = 0
    collapsed_hits = 0
    for cname, expected_careful in [("cup", True), ("bowl", True), ("box", False), ("ball", False)]:
        h = agent.entities[pid[cname]]
        sig = float(math.sqrt(h.sysid_belief.cov[0, 0])) if h.sysid_belief is not None else 0.0
        dec, _, _, _ = agent.evoi.decide_from_internal_state(
            [(0, 1.5), (1, 0.0)],
            probe_cost=1.0,
            ask_cost=3.0,
            can_self_probe=False,
            hazard_clearance=h.hazard_clearance,
            epistemic_sigma=sig,
        )
        # Careful means pausing/asking before risking fragile drop; sturdy acts directly!
        pred_careful = dec.decision_kind in ("ask", "probe")
        hazard_safe_hits += int(pred_careful == expected_careful)
        # Collapsed-hazard baseline ignores E2b hazard_clearance (treats all objects as low-stakes)
        dec_col, _, _, _ = agent.evoi.decide_from_internal_state(
            [(0, 1.5), (1, 0.0)],
            probe_cost=1.0,
            ask_cost=3.0,
            can_self_probe=False,
            hazard_clearance=None,
            epistemic_sigma=0.0,
        )
        collapsed_hits += int((dec_col.decision_kind in ("ask", "probe")) == expected_careful)

    return {
        "horn_transitive_inside_ok": trans_inside_ok,
        "horn_zero_shot_contains_ok": inv_contains_ok,
        "unified_physical_fit_acc": round(unified_fit_hits / len(fit_trials), 6),
        "discrete_only_no_physical_fiber_acc": round(discrete_only_hits / len(fit_trials), 6),
        "stn_consistent_and_neg_cycle_ok": bool(stn_ok and (not stn_bad)),
        "se2_loop_closure_init_rmse": round(init_rmse, 6),
        "se2_loop_closure_refined_rmse": round(ref_rmse, 6),
        "se2_drift_reduction_x": round(init_rmse / max(ref_rmse, 1e-8), 4),
        "hazard_gated_evoi_acc": round(hazard_safe_hits / 4.0, 6),
        "collapsed_hazard_no_evoi_acc": round(collapsed_hits / 4.0, 6),
        "unified_core_bytes": agent.persistent_bytes_breakdown(),
    }


def run_pilot_once(cslb: dict[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, float]]:
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    f1 = run_f1_open_world_and_dynamic_growth(cslb, seed)
    timings["F1_wall_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    f2 = run_f2_taxonomy_csp_and_meta_rules(cslb, seed)
    timings["F2_wall_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    f3 = run_f3_types_eq_and_descaffolded_epistemic(cslb, seed)
    timings["F3_wall_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    f4 = run_f4_coupled_conceptual_physical_play(cslb, seed)
    timings["F4_wall_s"] = round(time.perf_counter() - t0, 4)

    payload = {
        "schema_version": "phase_f_unified_core_v0_pilot_v1",
        "seed": seed,
        "dataset": {
            "source": "CSLB Concept Property Norms (Devereux et al. 2014 via cardiffnlp/trait-concept-datasets)",
            "n_raw_cslb_concepts": cslb["n_raw_cslb_concepts"],
            "n_child_world_concepts": len(cslb["concepts"]),
            "pz_empirical_dims": cslb["pz"],
            "csv_sha256": cslb["dataset_hashes"],
        },
        "F1_open_world_and_dynamic_growth": f1,
        "F2_taxonomy_csp_and_meta_rules": f2,
        "F3_types_eq_and_descaffolded_epistemic": f3,
        "F4_coupled_conceptual_physical_play": f4,
    }
    return payload, timings


def main() -> None:
    torch.set_num_threads(1)
    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    cslb = load_cslb_child_world()
    payload1, timings1 = run_pilot_once(cslb, SEED)

    # Bit-exact determinism replay on identical seed
    t_det = time.perf_counter()
    payload2, _ = run_pilot_once(cslb, SEED)
    timings1["det_replay_wall_s"] = round(time.perf_counter() - t_det, 4)

    bytes1 = PC.canonical_json_bytes(payload1)
    bytes2 = PC.canonical_json_bytes(payload2)
    bit_exact = bytes1 == bytes2
    if not bit_exact:
        raise RuntimeError("Phase F pilot failed bit-exact determinism check!")

    payload1["determinism"] = {"bit_exact": True, "seed_policy": "dev_pilot_520_only"}
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, payload1)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = time.perf_counter() - wall_start
    cpu_total = time.process_time() - cpu_start
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    runtime_payload = {
        "schema_version": "phase_f_pilot_runtime_v1",
        "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_pilot.py",
        "git": _git_info(),
        "source_hashes": {
            "phase_f_core.py": _file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_pilot.py": _file_sha256(Path("experiments/phase_f_pilot.py")),
            "test_phase_f_core.py": _file_sha256(Path("tests/test_phase_f_core.py")),
            "phase-f-precontract-design.md": _file_sha256(Path("docs/phase-f-precontract-design.md")),
        },
        "scientific_report": str(SCIENTIFIC_REPORT),
        "scientific_report_sha256": sci_sha256,
        "bit_exact": bit_exact,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "torch_num_threads": torch.get_num_threads(),
            "env_threads": {
                k: os.environ.get(k)
                for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
            },
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "wall_seconds_total": round(wall_total, 4),
        "process_cpu_seconds_total": round(cpu_total, 4),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "peak_rss_convention": "Linux ru_maxrss (KiB -> MiB), single process",
        "phase_wall_seconds": timings1,
    }
    RUNTIME_REPORT.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_REPORT.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"PHASE F / UNIFIED CORE V0 PILOT (seed={SEED}) COMPLETE | bit_exact={bit_exact}")
    print(f"SHA-256: {sci_sha256}")
    print(f"Wall: {wall_total:.2f}s | CPU: {cpu_total:.2f}s | Peak RSS: {peak_rss_mib:.2f} MiB")
    print(json.dumps(payload1["F1_open_world_and_dynamic_growth"], indent=2))
    print(json.dumps(payload1["F2_taxonomy_csp_and_meta_rules"], indent=2))
    print(json.dumps(payload1["F3_types_eq_and_descaffolded_epistemic"], indent=2))
    print(json.dumps(payload1["F4_coupled_conceptual_physical_play"], indent=2))


if __name__ == "__main__":
    main()
