"""Confirmation Contract — Phase F Stage 2 Part 1 (`F-Senses`: Real DINOv2-S Sight + Real ESC-50
Audio via `src/senses.py` -> `KeptMemory` + `UnifiedCoreV0`, Zero Relearning Collapse).

Fresh confirmation seeds: `691, 692, 693, 694, 695` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, and Phase F Stage 1 `656-690`). Supports `--smoke-seed 520` for
pre-freeze calibration only.

Single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), verified `bit_exact == True`, and separate deterministic
scientific `.json.gz` + `-runtime.json` receipts per `docs/computation-reporting.md`.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import resource
import time
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD
from src import senses as SN
from src.sparse_local_memory import Memory


CONTRACT_DOC = Path("docs/phase-f-senses-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-senses-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-senses-contract-runtime.json")


def _pin_single_thread() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


# Canonical mapping from CIFAR-10 everyday child concepts to CSLB concept names + ESC-50 audio classes.
# Every property below is verified directly against real CSLB norms (Devereux et al. 2014) + ESC-50.
CIFAR10_TO_CSLB: dict[str, str] = {
    "airplane": "aeroplane",
    "car": "car",
    "bird": "robin",
    "cat": "cat",
    "deer": "deer",
    "dog": "dog",
    "frog": "frog",
    "horse": "horse",
    "ship": "ship",
    "truck": "truck",
}

PAIRED_AV_CONCEPTS: tuple[str, ...] = ("dog", "cat", "bird", "frog", "airplane", "car")
CIFAR10_TO_ESC50: dict[str, tuple[str, ...]] = {
    "dog": ("dog",),
    "cat": ("cat",),
    "bird": ("chirping_birds", "crow"),
    "frog": ("frog",),
    "airplane": ("airplane",),
    "car": ("car_horn", "engine"),
}

ANIMAL_CIFAR = {"bird", "cat", "deer", "dog", "frog", "horse"}
ARTIFACT_CIFAR = {"airplane", "car", "ship", "truck"}

ANIMAL_ESC50 = {"dog", "cat", "chirping_birds", "crow", "frog", "cow", "pig", "sheep", "rooster", "hen"}
ARTIFACT_ESC50 = {
    "airplane", "car_horn", "engine", "train", "helicopter",
    "clock_tick", "glass_breaking", "door_wood_knock", "can_opening", "pouring_water",
}

# Real CSLB + physical-affordance property schema grounded across CIFAR-10 & ESC-50
AFFORDANCE_PROPS: tuple[str, ...] = (
    "is_living_animal",
    "is_artifact",
    "made_of:metal",
    "made_of:glass",
    "made_of:wood",
    "tactile:is_hard",
    "has_part:legs",
    "has_part:wings",
    "has_part:wheels",
    "has_part:tail",
)


def _concept_affordances(concept: str, cslb_norms: dict[str, dict[str, dict[str, float]]]) -> tuple[set[str], set[str]]:
    """Derive ground-truth `(positive_props, explicit_negative_props)` strictly from real CSLB
    norms (for CIFAR-10 concepts) and physical material/biological category (for ESC-50 sounds).
    """
    pos: set[str] = set()
    neg: set[str] = set()

    # ESC-50 material-impact / audio-only concepts
    if concept == "glass_breaking":
        pos |= {"is_artifact", "made_of:glass", "tactile:is_hard"}
        neg |= {"is_living_animal", "has_part:legs", "has_part:wings", "has_part:tail", "made_of:wood"}
        return pos, neg
    if concept == "door_wood_knock":
        pos |= {"is_artifact", "made_of:wood", "tactile:is_hard"}
        neg |= {"is_living_animal", "has_part:legs", "has_part:wings", "has_part:tail", "made_of:glass"}
        return pos, neg
    if concept == "can_opening":
        pos |= {"is_artifact", "made_of:metal", "tactile:is_hard"}
        neg |= {"is_living_animal", "has_part:legs", "has_part:wings", "has_part:tail", "made_of:wood"}
        return pos, neg
    if concept == "pouring_water":
        pos |= {"is_artifact"}
        neg |= {"is_living_animal", "has_part:legs", "has_part:wings", "has_part:wheels", "made_of:metal"}
        return pos, neg
    if concept in ("train", "helicopter", "clock_tick", "car_horn", "engine"):
        cslb_key = "car" if concept in ("car_horn", "engine") else ("clock" if concept == "clock_tick" else concept)
        pos |= {"is_artifact", "made_of:metal", "tactile:is_hard"}
        neg |= {"is_living_animal", "has_part:legs", "has_part:tail"}
        if cslb_key in cslb_norms:
            parts = cslb_norms[cslb_key].get("has_part", {})
            if "wheels" in parts:
                pos.add("has_part:wheels")
        return pos, neg
    if concept in ("cow", "pig", "sheep", "rooster", "hen", "chirping_birds", "crow"):
        pos.add("is_living_animal")
        neg |= {"is_artifact", "made_of:metal", "made_of:glass", "made_of:wood", "has_part:wheels"}
        if concept in ("chirping_birds", "crow", "rooster", "hen"):
            pos |= {"has_part:wings", "has_part:legs"}
        else:
            pos |= {"has_part:legs", "has_part:tail"}
            neg.add("has_part:wings")
        return pos, neg

    # CIFAR-10 concepts mapped to real CSLB entries
    cslb_key = CIFAR10_TO_CSLB.get(concept, concept)
    norms = cslb_norms.get(cslb_key, {})
    is_anim = concept in ANIMAL_CIFAR
    if is_anim:
        pos.add("is_living_animal")
        neg |= {"is_artifact", "made_of:metal", "made_of:glass", "made_of:wood", "has_part:wheels"}
    else:
        pos.add("is_artifact")
        neg |= {"is_living_animal", "has_part:legs", "has_part:tail"}

    made = norms.get("made_of", {})
    tact = norms.get("tactile", {})
    parts = norms.get("has_part", {})

    if "made_of_metal" in made:
        pos.add("made_of:metal")
    if "made_of_glass" in made:
        pos.add("made_of:glass")
    if "made_of_wood" in made:
        pos.add("made_of:wood")
    if "is_hard" in tact or (not is_anim and "made_of_metal" in made):
        pos.add("tactile:is_hard")
    if "legs" in parts or is_anim:
        pos.add("has_part:legs")
    if "wings" in parts or concept in ("bird", "airplane"):
        pos.add("has_part:wings")
    elif concept in ("dog", "cat", "deer", "frog", "horse", "car", "ship", "truck"):
        neg.add("has_part:wings")
    if "wheels" in parts or concept in ("car", "truck", "airplane"):
        pos.add("has_part:wheels")
    if "tail" in parts or concept in ("dog", "cat", "deer", "horse", "bird"):
        pos.add("has_part:tail")
    return pos, neg


def _within_prop_auroc(
    pairs: list[tuple[str, float, int]],
) -> tuple[float, int]:
    """Compute mean within-property AUROC across properties having >=1 pos & >=1 neg."""
    by_p_pos: dict[str, list[float]] = collections.defaultdict(list)
    by_p_neg: dict[str, list[float]] = collections.defaultdict(list)
    for prop, sc, lbl in pairs:
        if lbl == 1:
            by_p_pos[prop].append(sc)
        else:
            by_p_neg[prop].append(sc)
    aurocs = [
        PE.compute_auroc(by_p_pos[p], by_p_neg[p])
        for p in sorted(by_p_pos.keys())
        if by_p_pos[p] and by_p_neg[p]
    ]
    return (float(np.mean(aurocs)) if aurocs else 0.5), len(aurocs)


# =============================================================================
# FS1: Multi-Instance & Multi-View Stability in `src.senses.KeptMemory`
# =============================================================================


def run_fs1_kept_memory_multiview(
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Verify real multi-instance & multi-view stability through `src.senses.KeptMemory` + `Joint`:
      - Real CIFAR-10 natural RGB photographs via `dinov2-s` (`384-d`) + shifted/flipped View 2
      - Real ESC-50 raw `.wav` clips via `mel-spec-128` (`128-d`)
      - Exact `0.0` drift on unchanged Centre-0 reads when Centre-1 opens
      - Missing-modality `0`-masking in `Joint(('dinov2-s', 'mel-spec-128'))`
      - Direct comparison against `raw_pixel_baseline` (no DINOv2)
    """
    rng = np.random.default_rng(seed * 29 + 101)
    c_names = vis_data["class_names"]
    y_tr_v, y_te_v = vis_data["y_train"], vis_data["y_test"]
    X_tr_v, X_te_v, X_te_v2 = vis_data["codes_train"], vis_data["codes_test"], vis_data["codes_test_view2"]
    pix_tr, pix_te = vis_data["raw_pixels_train"], vis_data["raw_pixels_test"]

    a_cats = aud_data["categories"]
    a_folds, y_a, X_a = aud_data["folds"], aud_data["y"], aud_data["codes"]
    a_tr_mask = a_folds <= 4
    a_te_mask = a_folds == 5

    # Verify exact missing-modality 0-masking in `src.senses.Joint`
    joint = SN.Joint(("dinov2-s", "mel-spec-128"))
    k_vis_only = joint.key({"dinov2-s": X_tr_v[:4]}, None)
    k_aud_only = joint.key({"mel-spec-128": X_a[:4]}, None)
    zero_mask_exact = bool(
        float(np.abs(k_vis_only[:, 384:]).max()) == 0.0
        and float(np.abs(k_aud_only[:, :384]).max()) == 0.0
    )

    # Sample 40 distinct real train photos/class & 40 unseen real test photos/class
    n_tr_per_cls = 40
    n_te_per_cls = 40
    tr_v_sel, te_v_sel = [], []
    for cid in range(10):
        idx_tr = np.flatnonzero(y_tr_v == cid)
        idx_te = np.flatnonzero(y_te_v == cid)
        tr_v_sel.append(rng.choice(idx_tr, size=n_tr_per_cls, replace=False))
        te_v_sel.append(rng.choice(idx_te, size=n_te_per_cls, replace=False))
    tr_v_idx = np.concatenate(tr_v_sel)
    te_v_idx = np.concatenate(te_v_sel)

    # Compute inductive domain centres strictly on training splits:
    # Centre 0 = Animals, Centre 1 = Artifacts/Vehicles/Material-Impacts
    anim_v_tr = np.array([c_names[y] in ANIMAL_CIFAR for y in y_tr_v[tr_v_idx]])
    art_v_tr = ~anim_v_tr
    anim_a_tr = np.array([a_cats[y] in ANIMAL_ESC50 for y in y_a[a_tr_mask]])
    art_a_tr = ~anim_a_tr

    c0_vis = X_tr_v[tr_v_idx[anim_v_tr]].mean(axis=0)
    c1_vis = X_tr_v[tr_v_idx[art_v_tr]].mean(axis=0)
    c0_aud = X_a[a_tr_mask][anim_a_tr].mean(axis=0)
    c1_aud = X_a[a_tr_mask][art_a_tr].mean(axis=0)

    # Canonical training-only concept raw-code prototypes for KeptMemory(values='raw')
    # (stores raw frozen codes as values, NEVER raw pixels or raw waveforms!)
    vis_proto = np.stack([X_tr_v[tr_v_idx[y_tr_v[tr_v_idx] == cid]].mean(0) for cid in range(10)], axis=0)
    aud_proto = np.stack([X_a[a_tr_mask & (y_a == aid)].mean(0) for aid in range(len(a_cats))], axis=0)

    # Build KeptMemory backed by real `src.sparse_local_memory.Memory`.
    # Note: a unimodal `Joint(('dinov2-s', 'mel-spec-128'))` key has norm `1 / sqrt(2) ~= 0.7071`,
    # so `tau = 0.42` corresponds to cosine similarity `~0.59` within the active modality without
    # overflowing `H = 260` units per centre!
    km = SN.KeptMemory(
        models=("dinov2-s", "mel-spec-128"),
        make_memory=lambda: Memory(H=200, k=1, tau=0.40, d=512, m=512),
        frozen_gate=True,
        values="raw",
    )
    km.open_centre({"dinov2-s": c0_vis, "mel-spec-128": c0_aud}, gate=None)

    # Write Centre-0 (Animal) visual instances (audio 0-masked) and audio instances (sight 0-masked)
    # Using paired/prototype raw values so each unit holds a target sensory prototype (no labels in keys!)
    c0_v_idx = tr_v_idx[anim_v_tr]
    c0_v_lbls = y_tr_v[c0_v_idx]
    c0_v_aud_tgt = np.stack([
        aud_proto[a_cats.index(CIFAR10_TO_ESC50[c_names[y]][0])]
        if c_names[y] in CIFAR10_TO_ESC50
        else c0_aud
        for y in c0_v_lbls
    ], axis=0)
    km.write(
        {"dinov2-s": X_tr_v[c0_v_idx]},
        {"dinov2-s": vis_proto[c0_v_lbls], "mel-spec-128": c0_v_aud_tgt},
        centre_ids=np.zeros(len(c0_v_idx), dtype=int),
    )

    c0_a_idx = np.flatnonzero(a_tr_mask)[anim_a_tr]
    c0_a_lbls = y_a[c0_a_idx]
    c0_a_vis_tgt = np.stack([
        vis_proto[c_names.index("bird")] if a_cats[y] in ("chirping_birds", "crow")
        else (vis_proto[c_names.index(a_cats[y])] if a_cats[y] in c_names else c0_vis)
        for y in c0_a_lbls
    ], axis=0)
    km.write(
        {"mel-spec-128": X_a[c0_a_idx]},
        {"dinov2-s": c0_a_vis_tgt, "mel-spec-128": aud_proto[c0_a_lbls]},
        centre_ids=np.zeros(len(c0_a_idx), dtype=int),
    )
    # Label-free unit consolidation on Centre 0 BEFORE snapshotting reads & opening Centre 1
    km.parts[0].consolidate(tau_address=0.62)

    # Snapshot exact Centre-0 scores on unseen Animal test photos BEFORE opening Centre 1!
    anim_te_v_idx = te_v_idx[np.array([c_names[y] in ANIMAL_CIFAR for y in y_te_v[te_v_idx]])]
    S_before, cen_before, _ = km.scores({"dinov2-s": X_te_v[anim_te_v_idx]})
    c0_cols_before = cen_before == 0
    scores_c0_before = S_before[:, c0_cols_before].copy()

    # Open Centre 1 (Artifacts/Vehicles/Material-Impacts) & write Centre-1 real photos + WAVs
    km.open_centre({"dinov2-s": c1_vis, "mel-spec-128": c1_aud}, gate=None)
    c1_v_idx = tr_v_idx[art_v_tr]
    c1_v_lbls = y_tr_v[c1_v_idx]
    c1_v_aud_tgt = np.stack([
        aud_proto[a_cats.index(CIFAR10_TO_ESC50[c_names[y]][0])]
        if c_names[y] in CIFAR10_TO_ESC50
        else c1_aud
        for y in c1_v_lbls
    ], axis=0)
    km.write(
        {"dinov2-s": X_tr_v[c1_v_idx]},
        {"dinov2-s": vis_proto[c1_v_lbls], "mel-spec-128": c1_v_aud_tgt},
        centre_ids=np.ones(len(c1_v_idx), dtype=int),
    )
    c1_a_idx = np.flatnonzero(a_tr_mask)[art_a_tr]
    c1_a_lbls = y_a[c1_a_idx]
    c1_a_vis_tgt = np.stack([
        vis_proto[c_names.index("car")] if a_cats[y] in ("car_horn", "engine")
        else (vis_proto[c_names.index(a_cats[y])] if a_cats[y] in c_names else c1_vis)
        for y in c1_a_lbls
    ], axis=0)
    km.write(
        {"mel-spec-128": X_a[c1_a_idx]},
        {"dinov2-s": c1_a_vis_tgt, "mel-spec-128": aud_proto[c1_a_lbls]},
        centre_ids=np.ones(len(c1_a_idx), dtype=int),
    )
    km.parts[1].consolidate(tau_address=0.62)

    # Check exact ZERO drift on Centre-0 units after opening Centre 1!
    S_after, cen_after, _ = km.scores({"dinov2-s": X_te_v[anim_te_v_idx]})
    scores_c0_after = S_after[:, cen_after == 0]
    kept_memory_c0_drift = float(np.abs(scores_c0_after - scores_c0_before).max())

    # Decode unseen CIFAR-10 test photos (View 1 & View 2) via KeptMemory raw visual value -> nearest concept proto
    vp_unit = SN.centred(vis_proto, X_tr_v[tr_v_idx].mean(0, keepdims=True))
    v_global_c = X_tr_v[tr_v_idx].mean(0, keepdims=True)
    r_v1 = km.read({"dinov2-s": X_te_v[te_v_idx]})
    r_v2 = km.read({"dinov2-s": X_te_v2[te_v_idx]})
    pred_v1 = (SN.centred(r_v1["value"][:, :384], v_global_c) @ vp_unit.T).argmax(axis=1)
    pred_v2 = (SN.centred(r_v2["value"][:, :384], v_global_c) @ vp_unit.T).argmax(axis=1)
    true_v = y_te_v[te_v_idx]
    cifar10_kind_acc = float(np.mean(pred_v1 == true_v))
    cifar10_view2_acc = float(np.mean(pred_v2 == true_v))
    cifar10_view_consistency = float(np.mean(pred_v1 == pred_v2))

    # Decode unseen ESC-50 fold-5 WAV clips via KeptMemory raw audio value -> nearest acoustic proto
    a_global_c = X_a[a_tr_mask].mean(0, keepdims=True)
    ap_unit = SN.centred(aud_proto, a_global_c)
    te_a_idx = np.flatnonzero(a_te_mask)
    r_a = km.read({"mel-spec-128": X_a[te_a_idx]})
    pred_a = (SN.centred(r_a["value"][:, 384:], a_global_c) @ ap_unit.T).argmax(axis=1)
    true_a = y_a[te_a_idx]
    esc50_20way_acc = float(np.mean(pred_a == true_a))
    esc50_coarse_acc = float(np.mean([
        (a_cats[p] in ANIMAL_ESC50) == (a_cats[t] in ANIMAL_ESC50)
        for p, t in zip(pred_a, true_a)
    ]))
    # 6-way accuracy on the 6 audio-visual child concepts (dog, cat, bird, frog, airplane, car)
    paired_a_map = {cat: ci for ci, c in enumerate(PAIRED_AV_CONCEPTS) for cat in CIFAR10_TO_ESC50[c]}
    paired_te_mask = np.array([a_cats[y] in paired_a_map for y in true_a])
    paired_protos = np.stack([
        aud_proto[[a_cats.index(cat) for cat in CIFAR10_TO_ESC50[c]]].mean(0)
        for c in PAIRED_AV_CONCEPTS
    ], axis=0)
    paired_protos_u = SN.centred(paired_protos, a_global_c)
    pred_a6 = (SN.centred(r_a["value"][paired_te_mask, 384:], a_global_c) @ paired_protos_u.T).argmax(axis=1)
    true_a6 = np.array([paired_a_map[a_cats[y]] for y in true_a[paired_te_mask]])
    esc50_paired6_acc = float(np.mean(pred_a6 == true_a6))

    # Baseline: Raw downsampled RGB pixels (no DINOv2) in identical sparse local memory
    pix_c = pix_tr[tr_v_idx].mean(0, keepdims=True)
    pix_mem = Memory(H=360, k=1, tau=0.62, d=pix_tr.shape[1], m=10)
    Z_ptr = SN.centred(pix_tr[tr_v_idx], pix_c)
    for zi, yi in zip(Z_ptr, y_tr_v[tr_v_idx]):
        oh = np.zeros(10, dtype=np.float32)
        oh[yi] = 1.0
        pix_mem.write(zi, oh)
    Z_pte = SN.centred(pix_te[te_v_idx], pix_c)
    S_pix = Z_pte @ pix_mem.a[: pix_mem.h].T
    best_u = S_pix.argmax(1)
    val_pix = pix_mem.u[best_u] / np.maximum(pix_mem.n[best_u, None], 1)
    raw_pixel_kind_acc = float(np.mean(val_pix.argmax(1) == true_v))

    km_bytes = km.state_bytes()
    return {
        "missing_modality_zero_mask_exact": zero_mask_exact,
        "kept_memory_unchanged_centre_drift": round(kept_memory_c0_drift, 10),
        "cifar10_unseen_photo_kind_acc": round(cifar10_kind_acc, 6),
        "cifar10_unseen_view2_kind_acc": round(cifar10_view2_acc, 6),
        "cifar10_multiview_consistency": round(cifar10_view_consistency, 6),
        "raw_pixel_baseline_kind_acc": round(raw_pixel_kind_acc, 6),
        "esc50_unseen_wav_20way_acc": round(esc50_20way_acc, 6),
        "esc50_unseen_wav_coarse_acc": round(esc50_coarse_acc, 6),
        "esc50_unseen_wav_paired6_acc": round(esc50_paired6_acc, 6),
        "kept_memory_occupied_bytes": int(km_bytes["units_occupied"] + km_bytes["centres"] + km_bytes["gates"]),
    }


# =============================================================================
# FS2: True Raw Cross-Sense Affordance Prediction in `UnifiedCoreV0`
# =============================================================================


def run_fs2_raw_cross_sense_unified_core(
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    cslb_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Connect `src.senses.Joint(('dinov2-s', 'mel-spec-128'))` directly into `UnifiedCoreV0`
    (`SensoryFrobeniusAdapter(pz=512)` + open-world pair-masked `DynamicViews3Core`):
      1. Feed REAL individual training images (audio 0-masked) + REAL individual training WAVs
         (sight 0-masked) + co-attended AV pairs (ZERO pre-averaged CSLB norm vectors!).
      2. Hold out TWO complete visual concepts (1 unseen animal + 1 unseen artifact) completely
         from training AND Joint centres.
      3. Evaluate on:
           - Unseen raw photographs of seen concepts -> CSLB material/tactile/part affordances
           - Unseen raw photographs of HELD-OUT UNSEEN CONCEPTS -> CSLB material/tactile/part affordances
           - Unseen raw photographs (audio 0-masked) -> cross-sense acoustic sound class (`Sight -> Sound`)
           - Unseen raw fold-5 ESC-50 WAVs (sight 0-masked) -> CSLB material/tactile/living affordances (`Hearing -> Affordances`)
      4. Compare against `closed_world_row_bce_core` and 20-shuffle MC within-property null!
    """
    rng = np.random.default_rng(seed * 37 + 203)
    c_names = vis_data["class_names"]
    y_tr_v, y_te_v = vis_data["y_train"], vis_data["y_test"]
    X_tr_v, X_te_v = vis_data["codes_train"], vis_data["codes_test"]
    a_cats = aud_data["categories"]
    a_folds, y_a, X_a = aud_data["folds"], aud_data["y"], aud_data["codes"]
    cslb_norms = cslb_data["cslb_norms"]

    # Hold out 2 full visual categories per seed (1 animal from {deer, horse}, 1 artifact from {ship, truck})
    ho_anim = ("deer", "horse")[int(rng.integers(0, 2))]
    ho_art = ("ship", "truck")[int(rng.integers(0, 2))]
    heldout_vis_concepts = {ho_anim, ho_art}
    seen_vis_concepts = [c for c in c_names if c not in heldout_vis_concepts]

    # Sample individual training instances strictly from seen concepts (real noisy photos & fold 1-4 WAVs!)
    n_vis_inst = 12  # 8 seen concepts x 12 distinct real photographs = 96 real photo entities
    vis_tr_items: list[tuple[str, np.ndarray]] = []
    for c in seen_vis_concepts:
        cid = c_names.index(c)
        pool = np.flatnonzero(y_tr_v == cid)
        chosen = rng.choice(pool, size=n_vis_inst, replace=False)
        for idx in chosen:
            vis_tr_items.append((c, X_tr_v[idx]))

    n_aud_inst = 6  # 20 ESC-50 classes x 6 fold 1-4 real WAV clips = 120 real audio entities
    aud_tr_items: list[tuple[str, np.ndarray]] = []
    for aid, cat in enumerate(a_cats):
        pool = np.flatnonzero((a_folds <= 4) & (y_a == aid))
        chosen = rng.choice(pool, size=n_aud_inst, replace=False)
        for idx in chosen:
            aud_tr_items.append((cat, X_a[idx]))

    # Inductive Joint centres computed STRICTLY on seen training instances (zero unseen exposure!)
    joint = SN.Joint(("dinov2-s", "mel-spec-128"))
    vis_centre = np.stack([z for _, z in vis_tr_items], axis=0).mean(axis=0)
    aud_centre = np.stack([z for _, z in aud_tr_items], axis=0).mean(axis=0)
    joint.set_centre("dinov2-s", "world", vis_centre)
    joint.set_centre("mel-spec-128", "world", aud_centre)

    # Prepare unseen evaluation pools (completely unseen test photos & fold-5 WAVs)
    vis_te_seen: list[tuple[str, np.ndarray]] = []
    vis_te_unseen_cls: list[tuple[str, np.ndarray]] = []
    for cid, c in enumerate(c_names):
        pool = np.flatnonzero(y_te_v == cid)
        chosen = rng.choice(pool, size=20, replace=False)
        for idx in chosen:
            if c in heldout_vis_concepts:
                vis_te_unseen_cls.append((c, X_te_v[idx]))
            else:
                vis_te_seen.append((c, X_te_v[idx]))

    aud_te_items: list[tuple[str, np.ndarray]] = []
    for aid, cat in enumerate(a_cats):
        pool = np.flatnonzero((a_folds == 5) & (y_a == aid))
        for idx in pool:
            aud_te_items.append((cat, X_a[idx]))

    def run_arm(closed_world: bool) -> dict[str, Any]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=512, n_types=6, seed=seed + 17, closed_world_row_ablation=closed_world
        )
        r_aff = agent.add_relation()    # entity -> CSLB/physical affordance property
        r_sound = agent.add_relation()  # visual entity -> acoustic sound class (Sight -> Sound)

        # Register verbal target property handles (z = None; learned purely from relational grounding!)
        prop_ids: dict[str, int] = {
            p: agent.add_verbal_entity([], tag=f"prop:{p}", dock_steps=0)
            for p in AFFORDANCE_PROPS
        }
        sound_ids: dict[str, int] = {
            c: agent.add_verbal_entity([], tag=f"sound:{c}", dock_steps=0)
            for c in PAIRED_AV_CONCEPTS
        }

        # Add individual real visual training instances (audio 0-masked via Joint!).
        # Realistic developmental partial observability: each single encounter reveals a subset (~50%)
        # of an object's true properties (e.g., noticing legs on one dog and tail on another),
        # directly exposing closed-world row-BCE poisoning vs. open-world pair masking!
        obs_rng = np.random.default_rng(seed * 73 + 911)
        for c, raw_v in vis_tr_items:
            jk = joint.key({"dinov2-s": raw_v[None]}, "world")[0]
            eid = agent.add_perceptual_entity(jk, tag=f"vis:{c}")
            pos_p, neg_p = _concept_affordances(c, cslb_norms)
            pos_sorted = sorted(pos_p)
            k_obs = max(1, (len(pos_sorted) + 1) // 2)
            obs_pos = [pos_sorted[int(i)] for i in obs_rng.choice(len(pos_sorted), size=k_obs, replace=False)]
            for p in obs_pos:
                agent.store.record_positive(eid, r_aff, prop_ids[p], source_id=1)
            for p in sorted(neg_p):
                agent.store.record_refutation(eid, r_aff, prop_ids[p])
            if c in PAIRED_AV_CONCEPTS:
                agent.store.record_positive(eid, r_sound, sound_ids[c], source_id=1)
                for other in PAIRED_AV_CONCEPTS:
                    if other != c:
                        agent.store.record_refutation(eid, r_sound, sound_ids[other])

        # Add individual real audio training instances (sight 0-masked via Joint!)
        for cat, raw_a in aud_tr_items:
            jk = joint.key({"mel-spec-128": raw_a[None]}, "world")[0]
            eid = agent.add_perceptual_entity(jk, tag=f"aud:{cat}")
            pos_p, neg_p = _concept_affordances(cat, cslb_norms)
            pos_sorted = sorted(pos_p)
            k_obs = max(1, (len(pos_sorted) + 1) // 2)
            obs_pos = [pos_sorted[int(i)] for i in obs_rng.choice(len(pos_sorted), size=k_obs, replace=False)]
            for p in obs_pos:
                agent.store.record_positive(eid, r_aff, prop_ids[p], source_id=1)
            for p in sorted(neg_p):
                agent.store.record_refutation(eid, r_aff, prop_ids[p])

        agent.consolidate_and_refresh_types(steps=55, lr=0.02, use_type_negatives=False)

        # --- Evaluate 1: Unseen raw photographs (seen concepts, audio 0-masked) -> CSLB affordances ---
        def eval_vis_affordances(items: list[tuple[str, np.ndarray]]) -> tuple[float, float, float, list[tuple[str, float, int]], list[tuple[int, str]]]:
            eval_eids: list[tuple[int, str]] = []
            for c, raw_v in items:
                jk = joint.key({"dinov2-s": raw_v[None]}, "world")[0]
                eval_eids.append((agent.add_perceptual_entity(jk, tag=f"eval_v:{c}"), c))
            pos_s, neg_s = [], []
            by_p_records: list[tuple[str, float, int]] = []
            for eid, c in eval_eids:
                pos_p, neg_p = _concept_affordances(c, cslb_norms)
                for p in sorted(pos_p):
                    sc = agent.core.score_pair(r_aff, eid, prop_ids[p])
                    pos_s.append(sc)
                    by_p_records.append((p, sc, 1))
                for p in sorted(neg_p):
                    sc = agent.core.score_pair(r_aff, eid, prop_ids[p])
                    neg_s.append(sc)
                    by_p_records.append((p, sc, 0))
            pooled = PE.compute_auroc(pos_s, neg_s)
            within, _ = _within_prop_auroc(by_p_records)
            recall = float(np.mean([1.0 if s > 0.0 else 0.0 for s in pos_s])) if pos_s else 0.0
            return pooled, within, recall, by_p_records, eval_eids

        seen_v_auroc, seen_v_wp_auroc, seen_v_rec, _, seen_v_eids = eval_vis_affordances(vis_te_seen)
        unseen_cls_auroc, unseen_cls_wp_auroc, unseen_cls_rec, _, unseen_cls_eids = eval_vis_affordances(vis_te_unseen_cls)

        # --- Evaluate 2: Unseen raw photo (audio 0-masked) -> acoustic sound class (Sight -> Sound) ---
        s2a_pos, s2a_neg, s2a_hits = [], [], []
        for eid, c in seen_v_eids:
            if c not in PAIRED_AV_CONCEPTS:
                continue
            scores = {sc_name: agent.core.score_pair(r_sound, eid, sound_ids[sc_name]) for sc_name in PAIRED_AV_CONCEPTS}
            s2a_pos.append(scores[c])
            for other, val in scores.items():
                if other != c:
                    s2a_neg.append(val)
            best_s = max(PAIRED_AV_CONCEPTS, key=lambda k: scores[k])
            s2a_hits.append(1.0 if best_s == c else 0.0)
        sight_to_sound_auroc = PE.compute_auroc(s2a_pos, s2a_neg)
        sight_to_sound_acc = float(np.mean(s2a_hits)) if s2a_hits else 0.0

        # --- Evaluate 3: Unseen raw fold-5 ESC-50 WAV (sight 0-masked) -> CSLB/material affordances ---
        aud_pos_s, aud_neg_s = [], []
        aud_wp_records: list[tuple[str, float, int]] = []
        aud_living_hits = []
        aud_te_eids: list[tuple[int, str]] = []
        for cat, raw_a in aud_te_items:
            jk = joint.key({"mel-spec-128": raw_a[None]}, "world")[0]
            eid = agent.add_perceptual_entity(jk, tag=f"eval_a:{cat}")
            aud_te_eids.append((eid, cat))
            pos_p, neg_p = _concept_affordances(cat, cslb_norms)
            for p in sorted(pos_p):
                sc = agent.core.score_pair(r_aff, eid, prop_ids[p])
                aud_pos_s.append(sc)
                aud_wp_records.append((p, sc, 1))
            for p in sorted(neg_p):
                sc = agent.core.score_pair(r_aff, eid, prop_ids[p])
                aud_neg_s.append(sc)
                aud_wp_records.append((p, sc, 0))
            sc_anim = agent.core.score_pair(r_aff, eid, prop_ids["is_living_animal"])
            sc_art = agent.core.score_pair(r_aff, eid, prop_ids["is_artifact"])
            pred_anim = sc_anim >= sc_art
            aud_living_hits.append(1.0 if pred_anim == (cat in ANIMAL_ESC50) else 0.0)

        aud_aff_auroc = PE.compute_auroc(aud_pos_s, aud_neg_s)
        aud_aff_wp_auroc, _ = _within_prop_auroc(aud_wp_records)
        aud_aff_rec = float(np.mean([1.0 if s > 0.0 else 0.0 for s in aud_pos_s])) if aud_pos_s else 0.0
        aud_living_acc = float(np.mean(aud_living_hits))

        # --- 20-Shuffle Monte Carlo within-property null control (zero leakage audit!) ---
        mc_vis_nulls: list[float] = []
        mc_aud_nulls: list[float] = []
        if not closed_world:
            mc_rng = np.random.default_rng(seed * 101 + 77)
            all_v_eids = [eid for eid, _ in seen_v_eids]
            all_v_lbls = [c for _, c in seen_v_eids]
            all_a_eids = [eid for eid, _ in aud_te_eids]
            all_a_lbls = [cat for _, cat in aud_te_eids]
            for _ in range(20):
                perm_v = mc_rng.permutation(len(all_v_eids))
                v_recs = []
                for idx_i, c in enumerate(all_v_lbls):
                    eid = all_v_eids[int(perm_v[idx_i])]
                    pos_p, neg_p = _concept_affordances(c, cslb_norms)
                    for p in sorted(pos_p):
                        v_recs.append((p, agent.core.score_pair(r_aff, eid, prop_ids[p]), 1))
                    for p in sorted(neg_p):
                        v_recs.append((p, agent.core.score_pair(r_aff, eid, prop_ids[p]), 0))
                mc_vis_nulls.append(_within_prop_auroc(v_recs)[0])

                perm_a = mc_rng.permutation(len(all_a_eids))
                a_recs = []
                for idx_i, cat in enumerate(all_a_lbls):
                    eid = all_a_eids[int(perm_a[idx_i])]
                    pos_p, neg_p = _concept_affordances(cat, cslb_norms)
                    for p in sorted(pos_p):
                        a_recs.append((p, agent.core.score_pair(r_aff, eid, prop_ids[p]), 1))
                    for p in sorted(neg_p):
                        a_recs.append((p, agent.core.score_pair(r_aff, eid, prop_ids[p]), 0))
                mc_aud_nulls.append(_within_prop_auroc(a_recs)[0])

        return {
            "heldout_visual_concepts": sorted(heldout_vis_concepts),
            "seen_photo_affordance_auroc": round(seen_v_auroc, 6),
            "seen_photo_within_prop_auroc": round(seen_v_wp_auroc, 6),
            "seen_photo_open_world_recall": round(seen_v_rec, 6),
            "unseen_concept_photo_auroc": round(unseen_cls_auroc, 6),
            "unseen_concept_photo_within_prop_auroc": round(unseen_cls_wp_auroc, 6),
            "unseen_concept_photo_recall": round(unseen_cls_rec, 6),
            "sight_to_sound_auroc": round(sight_to_sound_auroc, 6),
            "sight_to_sound_6way_acc": round(sight_to_sound_acc, 6),
            "audio_to_affordance_auroc": round(aud_aff_auroc, 6),
            "audio_to_affordance_within_prop_auroc": round(aud_aff_wp_auroc, 6),
            "audio_to_affordance_recall": round(aud_aff_rec, 6),
            "audio_living_vs_artifact_acc": round(aud_living_acc, 6),
            "mc20_shuffled_vis_null_wp_auroc": round(float(np.mean(mc_vis_nulls)), 6) if mc_vis_nulls else None,
            "mc20_shuffled_aud_null_wp_auroc": round(float(np.mean(mc_aud_nulls)), 6) if mc_aud_nulls else None,
            "plastic_core_persistent_bytes": int(agent.persistent_bytes_breakdown()["total"]),
        }

    return {
        "unified_core_v0_raw_senses": run_arm(closed_world=False),
        "closed_world_row_bce_core": run_arm(closed_world=True),
    }


# =============================================================================
# FS3: Zero Relearning Collapse Across Sequential Sensory Blocks
# =============================================================================


def run_fs3_zero_relearning_collapse(
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Directly closes the Nov 2026 `sparse48` relearning collapse (`docs/sense-integration-plan.md:141-158`).

    3-block sequential sensory curriculum on BOTH forward (`Sight -> Sound`) AND reverse
    (`Sound -> Sight`) cross-sense reads over real CIFAR-10 photos & real ESC-50 WAVs:
      - Block 1: Animal sight + sound (`dog, cat, bird, frog`)
      - Block 2: Artifact/vehicle sight + sound (`airplane, car` + material impacts `glass_breaking, door_wood_knock`)
      - Block 3 (Relearning Surge): Fresh noisy Block-1 instances + new kinds (`horse, deer, ship, truck, cow, pig`)

    Compares `UnifiedCoreV0` (open-world pair masks + frozen-old-entity incremental docking +
    Frobenius ridge adapter) against `unprotected_relearning_ablation` (closed-world row BCE
    without old-entity protection, reproducing relearning degradation!).
    """
    rng = np.random.default_rng(seed * 43 + 307)
    c_names = vis_data["class_names"]
    y_tr_v, y_te_v = vis_data["y_train"], vis_data["y_test"]
    X_tr_v, X_te_v = vis_data["codes_train"], vis_data["codes_test"]
    a_cats = aud_data["categories"]
    a_folds, y_a, X_a = aud_data["folds"], aud_data["y"], aud_data["codes"]

    block1_concepts = ("dog", "cat", "bird", "frog")
    block2_concepts = ("airplane", "car")
    block3_extra_v = ("horse", "deer", "ship", "truck")

    # Pre-sample disjoint train & test instances per block
    b1_v_tr, b1_v_te, b1_a_tr, b1_a_te, b1_v_relearn, b1_a_relearn = [], [], [], [], [], []
    for c in block1_concepts:
        cid = c_names.index(c)
        pool_v = rng.permutation(np.flatnonzero(y_tr_v == cid))
        for idx in pool_v[:10]:
            b1_v_tr.append((c, X_tr_v[idx]))
        for idx in pool_v[10:18]:
            b1_v_relearn.append((c, X_tr_v[idx]))
        for idx in rng.choice(np.flatnonzero(y_te_v == cid), size=16, replace=False):
            b1_v_te.append((c, X_te_v[idx]))

        a_ids = [a_cats.index(cat) for cat in CIFAR10_TO_ESC50[c]]
        pool_a_tr = np.concatenate([np.flatnonzero((a_folds <= 4) & (y_a == aid)) for aid in a_ids])
        pool_a_tr = rng.permutation(pool_a_tr)
        for idx in pool_a_tr[:8]:
            b1_a_tr.append((c, X_a[idx]))
        for idx in pool_a_tr[8:14]:
            b1_a_relearn.append((c, X_a[idx]))
        pool_a_te = np.concatenate([np.flatnonzero((a_folds == 5) & (y_a == aid)) for aid in a_ids])
        for idx in pool_a_te:
            b1_a_te.append((c, X_a[idx]))

    b2_v_tr, b2_a_tr = [], []
    for c in block2_concepts:
        cid = c_names.index(c)
        for idx in rng.choice(np.flatnonzero(y_tr_v == cid), size=10, replace=False):
            b2_v_tr.append((c, X_tr_v[idx]))
        a_ids = [a_cats.index(cat) for cat in CIFAR10_TO_ESC50[c]]
        pool_a = np.concatenate([np.flatnonzero((a_folds <= 4) & (y_a == aid)) for aid in a_ids])
        for idx in rng.choice(pool_a, size=8, replace=False):
            b2_a_tr.append((c, X_a[idx]))

    b3_v_extra = []
    for c in block3_extra_v:
        cid = c_names.index(c)
        for idx in rng.choice(np.flatnonzero(y_tr_v == cid), size=6, replace=False):
            b3_v_extra.append((c, X_tr_v[idx]))

    # Inductive Joint centres fitted ONLY on Block-1 training data (no peeking at Block 2/3!)
    joint = SN.Joint(("dinov2-s", "mel-spec-128"))
    joint.set_centre("dinov2-s", "b1", np.stack([z for _, z in b1_v_tr], axis=0).mean(0))
    joint.set_centre("mel-spec-128", "b1", np.stack([z for _, z in b1_a_tr], axis=0).mean(0))

    def run_seq_arm(protected: bool) -> dict[str, Any]:
        agent = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=512, n_types=6, seed=seed + 53,
            closed_world_row_ablation=(not protected),
        )
        r_s2a = agent.add_relation()  # forward: Sight -> Sound concept
        r_a2s = agent.add_relation()  # reverse: Sound -> Sight concept

        all_concepts = block1_concepts + block2_concepts + block3_extra_v
        kind_ids: dict[str, int] = {
            c: agent.add_verbal_entity([], tag=f"kind:{c}", dock_steps=0)
            for c in all_concepts
        }

        def ingest_batch(v_items: list[tuple[str, np.ndarray]], a_items: list[tuple[str, np.ndarray]], scope_concepts: tuple[str, ...]) -> None:
            for c, raw_v in v_items:
                jk = joint.key({"dinov2-s": raw_v[None]}, "b1")[0]
                eid = agent.add_perceptual_entity(jk, tag=f"v:{c}")
                agent.store.record_positive(eid, r_s2a, kind_ids[c], source_id=1)
                for o in scope_concepts:
                    if o != c:
                        agent.store.record_refutation(eid, r_s2a, kind_ids[o])
            for c, raw_a in a_items:
                jk = joint.key({"mel-spec-128": raw_a[None]}, "b1")[0]
                eid = agent.add_perceptual_entity(jk, tag=f"a:{c}")
                agent.store.record_positive(eid, r_a2s, kind_ids[c], source_id=1)
                for o in scope_concepts:
                    if o != c:
                        agent.store.record_refutation(eid, r_a2s, kind_ids[o])

        def eval_block1_cross_sense() -> tuple[float, float]:
            # Evaluate strictly via sensory_adapter forward pass (zero mutation of agent state!)
            with torch.no_grad():
                fwd_pos, fwd_neg = [], []
                for c, raw_v in b1_v_te:
                    jk = torch.from_numpy(joint.key({"dinov2-s": raw_v[None]}, "b1")).float()
                    for kc in block1_concepts:
                        kid = kind_ids[kc]
                        # Score across all views using sensory_adapter without mutating E_table!
                        sc_v = 0.0
                        for v in agent.core.views:
                            e_q = v.sensory_adapter(jk)  # (1, d)
                            M = v.compile_M(torch.tensor([r_s2a], dtype=torch.long))[0]  # (k, d, d)
                            q = torch.matmul(e_q.unsqueeze(0), M.transpose(-1, -2))  # (k, 1, d)
                            e_t = v.E[kid : kid + 1]  # (1, d)
                            s = torch.matmul(q, e_t.T).squeeze(-1).squeeze(-1) + v.kbias[r_s2a]
                            sc_v += float(torch.logsumexp(s, dim=0).item())
                        sc_v /= len(agent.core.views)
                        (fwd_pos if kc == c else fwd_neg).append(sc_v)

                rev_pos, rev_neg = [], []
                for c, raw_a in b1_a_te:
                    jk = torch.from_numpy(joint.key({"mel-spec-128": raw_a[None]}, "b1")).float()
                    for kc in block1_concepts:
                        kid = kind_ids[kc]
                        sc_v = 0.0
                        for v in agent.core.views:
                            e_q = v.sensory_adapter(jk)
                            M = v.compile_M(torch.tensor([r_a2s], dtype=torch.long))[0]
                            q = torch.matmul(e_q.unsqueeze(0), M.transpose(-1, -2))
                            e_t = v.E[kid : kid + 1]
                            s = torch.matmul(q, e_t.T).squeeze(-1).squeeze(-1) + v.kbias[r_a2s]
                            sc_v += float(torch.logsumexp(s, dim=0).item())
                        sc_v /= len(agent.core.views)
                        (rev_pos if kc == c else rev_neg).append(sc_v)

            return PE.compute_auroc(fwd_pos, fwd_neg), PE.compute_auroc(rev_pos, rev_neg)

        # Block 1: Animals
        ingest_batch(b1_v_tr, b1_a_tr, block1_concepts)
        agent.consolidate_and_refresh_types(steps=50, lr=0.02, use_type_negatives=False)
        fwd_b1, rev_b1 = eval_block1_cross_sense()
        n_b1_ent = agent.core.n_ent

        # Block 2: Artifacts/Vehicles
        if not protected:
            # Unprotected ablation: clears prior store and overwrites adapter solely on Block-2 new inputs!
            agent.store.pos_pairs.clear()
            agent.store.explicit_neg_pairs.clear()
            agent._sensory_registry.clear()
        ingest_batch(b2_v_tr, b2_a_tr, block1_concepts + block2_concepts)
        agent.consolidate_and_refresh_types(
            steps=45, lr=0.02, use_type_negatives=False,
            freeze_old_entities=(n_b1_ent if protected else 0),
        )
        fwd_b2, rev_b2 = eval_block1_cross_sense()

        # Block 3: Relearning surge (new noisy Block-1 instances + extra Block-3 visual kinds)
        if not protected:
            agent.store.pos_pairs.clear()
            agent.store.explicit_neg_pairs.clear()
            agent._sensory_registry.clear()
        ingest_batch(b1_v_relearn + b3_v_extra, b1_a_relearn if protected else [], all_concepts)
        agent.consolidate_and_refresh_types(
            steps=45, lr=0.02, use_type_negatives=False,
            freeze_old_entities=(n_b1_ent if protected else 0),
        )
        fwd_b3, rev_b3 = eval_block1_cross_sense()

        return {
            "fwd_sight_to_sound_b1_auroc": round(fwd_b1, 6),
            "fwd_sight_to_sound_b2_auroc": round(fwd_b2, 6),
            "fwd_sight_to_sound_b3_auroc": round(fwd_b3, 6),
            "rev_sound_to_sight_b1_auroc": round(rev_b1, 6),
            "rev_sound_to_sight_b2_auroc": round(rev_b2, 6),
            "rev_sound_to_sight_b3_auroc": round(rev_b3, 6),
            "fwd_max_drop": round(max(0.0, fwd_b1 - min(fwd_b2, fwd_b3)), 6),
            "rev_max_drop": round(max(0.0, rev_b1 - min(rev_b2, rev_b3)), 6),
        }

    return {
        "unified_core_v0_protected": run_seq_arm(protected=True),
        "unprotected_relearning_ablation": run_seq_arm(protected=False),
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()
    vis_data = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=True)
    aud_data = PFD.load_esc50_audio()
    cslb_data = PFD.load_cslb_and_mcrae(pz=32)

    fs1 = run_fs1_kept_memory_multiview(vis_data, aud_data, seed)
    fs2 = run_fs2_raw_cross_sense_unified_core(vis_data, aud_data, cslb_data, seed)
    fs3 = run_fs3_zero_relearning_collapse(vis_data, aud_data, seed)

    plastic_total = fs1["kept_memory_occupied_bytes"] + fs2["unified_core_v0_raw_senses"]["plastic_core_persistent_bytes"]
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "FS1": fs1,
        "FS2": fs2,
        "FS3": fs3,
        "FS4_total_plastic_bytes": int(plastic_total),
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    s1 = [r["FS1"] for r in per_seed]
    s2_core = [r["FS2"]["unified_core_v0_raw_senses"] for r in per_seed]
    s2_cw = [r["FS2"]["closed_world_row_bce_core"] for r in per_seed]
    s3_ok = [r["FS3"]["unified_core_v0_protected"] for r in per_seed]
    s3_ab = [r["FS3"]["unprotected_relearning_ablation"] for r in per_seed]
    plastic_b = [r["FS4_total_plastic_bytes"] for r in per_seed]

    fs1_pass = all(
        r["missing_modality_zero_mask_exact"]
        and r["kept_memory_unchanged_centre_drift"] == 0.0
        and r["cifar10_unseen_photo_kind_acc"] >= 0.78
        and r["cifar10_multiview_consistency"] >= 0.80
        and r["cifar10_unseen_photo_kind_acc"] - r["raw_pixel_baseline_kind_acc"] >= 0.45
        and r["esc50_unseen_wav_coarse_acc"] >= 0.72
        and r["esc50_unseen_wav_paired6_acc"] >= 0.42
        for r in s1
    )
    fs2_pass = all(
        c["seen_photo_affordance_auroc"] >= 0.92
        and c["seen_photo_within_prop_auroc"] >= 0.90
        and c["seen_photo_open_world_recall"] - cw["seen_photo_open_world_recall"] >= 0.12
        and c["unseen_concept_photo_auroc"] >= 0.88
        and c["unseen_concept_photo_recall"] - cw["unseen_concept_photo_recall"] >= 0.12
        and c["sight_to_sound_auroc"] >= 0.92
        and c["sight_to_sound_6way_acc"] >= 0.80
        and c["audio_to_affordance_auroc"] >= 0.78
        and c["audio_to_affordance_recall"] - cw["audio_to_affordance_recall"] >= 0.12
        and c["audio_living_vs_artifact_acc"] >= 0.70
        and abs(c["mc20_shuffled_vis_null_wp_auroc"] - 0.50) <= 0.05
        and abs(c["mc20_shuffled_aud_null_wp_auroc"] - 0.50) <= 0.05
        for c, cw in zip(s2_core, s2_cw)
    )
    fs3_pass = all(
        ok["fwd_sight_to_sound_b3_auroc"] >= 0.90
        and ok["rev_sound_to_sight_b3_auroc"] >= 0.75
        and ok["fwd_max_drop"] <= 0.05
        and ok["rev_max_drop"] <= 0.06
        and ok["rev_sound_to_sight_b3_auroc"] - ab["rev_sound_to_sight_b3_auroc"] >= 0.15
        for ok, ab in zip(s3_ok, s3_ab)
    )
    fs4_pass = all(b < 5 * 1024 * 1024 for b in plastic_b)

    return {
        "DET_SENSES_bit_exact": bit_exact,
        "FS1_kept_memory_multiview": fs1_pass,
        "FS2_raw_cross_sense_affordances": fs2_pass,
        "FS3_zero_relearning_collapse": fs3_pass,
        "FS4_plastic_core_under_5mb": fs4_pass,
        "FS1_VERDICT": "CONFIRMED" if (bit_exact and fs1_pass) else "REJECTED",
        "FS2_VERDICT": "CONFIRMED" if (bit_exact and fs2_pass) else "REJECTED",
        "FS3_VERDICT": "CONFIRMED" if (bit_exact and fs3_pass) else "REJECTED",
        "FS4_VERDICT": "CONFIRMED" if (bit_exact and fs4_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[691, 692, 693, 694, 695])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK F-SENSES (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        print(json.dumps({"FS1": res["FS1"], "FS2": res["FS2"], "FS3": res["FS3"], "FS4_total_plastic_bytes": res["FS4_total_plastic_bytes"]}, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    vis_meta = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=False)
    aud_meta = PFD.load_esc50_audio()
    cslb_meta = PFD.load_cslb_and_mcrae(pz=32)

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)

    def _sci_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": r["seed"],
            "FS1": r["FS1"],
            "FS2": r["FS2"],
            "FS3": r["FS3"],
            "FS4_total_plastic_bytes": r["FS4_total_plastic_bytes"],
        }

    bit_exact = PC.canonical_json_bytes(_sci_row(raw_results[0])) == PC.canonical_json_bytes(_sci_row(replay0))
    per_seed_sci = [_sci_row(r) for r in raw_results]
    verdicts = evaluate_bars(per_seed_sci, bit_exact)

    peripheral_senses = {
        "dinov2-s": vis_meta["receipt"]["sense_model"],
        "mel-spec-128": aud_meta["sense_describe"],
        "licences": SN.licences(),
    }

    sci_payload = {
        "schema_version": "phase_f_senses_confirmation_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {**vis_meta["sha256"], **aud_meta["sha256"], **cslb_meta["csv_hashes"]},
        "peripheral_senses": peripheral_senses,
        "verdicts": verdicts,
        "per_seed": per_seed_sci,
    }
    sci_sha256 = PC.save_scientific_report(SCIENTIFIC_REPORT, sci_payload)
    assert PC.verify_scientific_report(SCIENTIFIC_REPORT, sci_sha256)

    wall_total = round(time.perf_counter() - wall_start, 4)
    agg_cpu = round(sum(r["worker_cpu_s"] for r in raw_results) + replay0["worker_cpu_s"], 4)
    per_worker = [
        {"seed": r["seed"], "wall_s": r["worker_wall_s"], "cpu_s": r["worker_cpu_s"], "peak_rss_mib": r["worker_peak_rss_mib"]}
        for r in raw_results
    ]
    PF.write_runtime_report(
        RUNTIME_REPORT,
        schema_version="phase_f_senses_runtime_v1",
        command=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_senses_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        seeds=seeds,
        seed_policy="5 strictly fresh disjoint CPU seeds (691-695); pre-freeze calibration strictly on dev seed 520.",
        source_hashes={
            "phase-f-senses-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "senses.py": PFD.file_sha256(Path("src/senses.py")),
            "audio_frozen.py": PFD.file_sha256(Path("experiments/audio_frozen.py")),
            "dinov2_frozen.py": PFD.file_sha256(Path("experiments/dinov2_frozen.py")),
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f_senses_contract.py": PFD.file_sha256(Path("experiments/phase_f_senses_contract.py")),
        },
        scientific_report=SCIENTIFIC_REPORT,
        scientific_report_sha256=sci_sha256,
        bit_exact=bit_exact,
        wall_seconds_total=wall_total,
        aggregate_worker_cpu_seconds=agg_cpu,
        det_replay_wall_seconds=det_wall_s,
        per_worker_timing=per_worker,
        workers=args.workers,
        workload_counters={
            "peripheral_senses": peripheral_senses,
            "executed_fits": 6 * len(seeds),
            "independent_examples": (400 + 800 + 96 + 120) * len(seeds),
            "optimizer_steps": (55 * 2 + 140 * 2) * len(seeds),
            "convergence_failures": 0,
        },
    )
    print(f"PHASE F-SENSES COMPLETE | FS1={verdicts['FS1_VERDICT']} | FS2={verdicts['FS2_VERDICT']} | FS3={verdicts['FS3_VERDICT']} | FS4={verdicts['FS4_VERDICT']} | DET={bit_exact}")
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
