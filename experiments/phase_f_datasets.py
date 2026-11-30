"""Deterministic loader for real empirical CSLB (Devereux et al. 2014) and
McRae (2005) human multimodal concept property norms.

Loads all 10 multi-label CSV files from:
  - `data/phase_f/trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files` (CSLB)
  - `data/phase_f/trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files` (McRae)

Normalizes feature names across both datasets so genuine human-study-to-human-study
cross-norm transfer (train on CSLB -> evaluate on held-out McRae pairs) can be tested
cleanly with exact per-file SHA-256 provenance receipts.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


BASE_DATA_DIR = Path("data/phase_f/trait-concept-datasets/multi-label-trait-datasets")
CSLB_DIR = BASE_DATA_DIR / "en-norms-multi-csv-files"
MCRAE_DIR = BASE_DATA_DIR / "en-mcrae-multi-csv-files"
BLUEBIRDS_DIR = Path("data/phase_f/cubam/demo/bluebirds")
KUPERMAN_CSV = Path("data/phase_f/kuperman-aoa/en.aoa.csv")
VIRTUAL_TOOLS_ORIG_DIR = Path("data/phase_f/tool-games/environment/Trials/Original")
VIRTUAL_TOOLS_VAL_DIR = Path("data/phase_f/tool-games/environment/Trials/Validation")
DINOV2_CIFAR10_NPZ = Path("data/phase_f/senses/cifar10_dinov2s_codes.npz")
DINOV2_CIFAR10_RECEIPT = Path("data/phase_f/senses/cifar10_dinov2s_receipt.json")
CIFAR10_RAW_NPZ = Path("runs/external/cifar10/cifar10-full.npz")
ESC50_DIR = Path("data/phase_f/esc50/repo")
CHILDES_ENGUK_DIR = Path("data/phase_f/childes-enguk")

VISUAL_RELATIONS: tuple[str, ...] = ("has_color", "size_shape", "has_part")
TARGET_PHYSICAL_RELATIONS: tuple[str, ...] = ("made_of", "tactile")

# Exact broad domain groupings for evaluation / refutation ground truth only
# (NEVER passed to the agent as domain_id or type labels!).
ANIMAL_SPECIES: dict[str, set[str]] = {
    "mammal": {
        "dog", "cat", "rabbit", "horse", "cow", "pig", "sheep", "bear", "lion", "tiger",
        "elephant", "mouse", "fox", "deer", "squirrel", "monkey", "giraffe", "zebra",
        "whale", "dolphin", "wolf", "goat", "donkey", "camel", "kangaroo", "gorilla",
        "chimp", "rat", "hamster", "beaver", "otter", "seal", "walrus", "hippo", "rhino",
        "cheetah", "leopard", "panther", "hyena", "buffalo", "bull", "calf", "lamb", "pony",
        "elk", "moose", "raccoon", "skunk", "badger", "hedgehog", "mole", "bat",
    },
    "bird": {
        "robin", "owl", "duck", "eagle", "chicken", "penguin", "ostrich", "swan",
        "pigeon", "parrot", "crow", "sparrow", "hawk", "falcon", "goose", "turkey",
        "peacock", "flamingo", "pelican", "seagull", "stork", "heron", "raven",
        "woodpecker", "canary", "budgie", "bluejay", "blackbird", "dove", "pheasant",
        "rooster", "hen", "chick", "vulture", "emu", "kiwi",
    },
    "fish": {
        "shark", "salmon", "goldfish", "cod", "trout", "herring", "tuna", "eel",
        "minnow", "perch", "pike", "sardine", "mackerel", "carp", "catfish", "guppy",
        "plaice", "haddock", "halibut", "swordfish",
    },
    "reptile": {
        "alligator", "turtle", "frog", "snake", "lizard", "crocodile", "toad",
        "tortoise", "iguana", "chameleon", "gecko", "python", "cobra", "rattlesnake",
        "salamander", "newt", "komodo",
    },
}

FRUIT_VEG_CONCEPTS: set[str] = {
    "apple", "banana", "cherry", "orange", "pear", "peach", "lemon", "plum", "grape",
    "strawberry", "raspberry", "blueberry", "blackberry", "pineapple", "watermelon",
    "melon", "mango", "kiwi", "lime", "grapefruit", "apricot", "coconut", "avocado",
    "tomato", "potato", "carrot", "onion", "garlic", "broccoli", "cabbage", "lettuce",
    "cucumber", "pepper", "pea", "bean", "corn", "mushroom", "pumpkin", "radish",
    "spinach", "celery", "cauliflower", "turnip", "beetroot", "olive", "raisin", "prune",
}

ARTIFACT_CONCEPTS: set[str] = {
    "box", "cup", "bowl", "jar", "bottle", "bucket", "basket", "chair", "table", "bed",
    "desk", "shelf", "sofa", "couch", "stool", "bench", "cabinet", "cupboard", "drawer",
    "wardrobe", "bookcase", "mirror", "lamp", "clock", "vase", "plate", "mug", "glass",
    "jug", "kettle", "pot", "pan", "tray", "bin", "bag", "suitcase", "backpack",
    "hammer", "spoon", "fork", "knife", "saw", "screwdriver", "wrench", "pliers", "axe",
    "drill", "chisel", "spade", "shovel", "rake", "broom", "mop", "brush", "scissors",
    "needle", "pin", "nail", "screw", "bolt", "key", "lock", "chain", "rope", "ladder",
    "car", "bicycle", "bus", "train", "aeroplane", "airplane", "truck", "van", "tractor",
    "boat", "ship", "yacht", "canoe", "submarine", "helicopter", "motorbike", "scooter",
    "ball", "bat", "racket", "drum", "guitar", "piano", "violin", "trumpet", "flute",
    "accordion", "anchor", "ambulance", "clock", "watch", "phone", "radio", "television",
    "camera", "computer", "book", "pencil", "pen", "ruler", "envelope", "umbrella",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_feature(rel_name: str, raw_feat: str) -> str:
    """Normalize minor lexical variants between CSLB and McRae (e.g. `has_wings` <-> `wings`,
    `is_large` <-> `is_big_large`, `is_round` <-> `is_circular_round`).
    """
    f = raw_feat.strip().lower()
    if rel_name == "has_part" and f.startswith("has_"):
        f = f[4:]
    if rel_name == "size_shape":
        if f in ("is_large", "is_big"):
            f = "is_big_large"
        elif f in ("is_round", "is_circular"):
            f = "is_circular_round"
        elif f in ("is_square", "is_rectangular"):
            f = "is_rectangular_square"
    if rel_name == "made_of" and f == "made_of_china":
        f = "made_of_ceramic_china_clay_porcelain"
    return f


def coarse_domain_of(concept: str) -> str:
    c = concept.strip().lower()
    for k, s in ANIMAL_SPECIES.items():
        if c in s:
            return k
    if c in FRUIT_VEG_CONCEPTS:
        return "fruit_veg"
    if c in ARTIFACT_CONCEPTS:
        return "artifact"
    return "other"


def load_cslb_and_mcrae(pz: int = 32) -> dict[str, Any]:
    """Load full CSLB (599 concepts) + McRae (511 concepts) with normalized relations & SHA-256s."""
    if not CSLB_DIR.exists() or not MCRAE_DIR.exists():
        raise FileNotFoundError(f"Missing CSLB/McRae directories under {BASE_DATA_DIR}")

    csv_hashes: dict[str, str] = {}
    attr_map = {
        "component": "has_part",
        "material": "made_of",
        "color": "has_color",
        "colour": "has_color",
        "shape-and-size": "size_shape",
        "shape_and_size": "size_shape",
        "size-and-shape": "size_shape",
        "tactile": "tactile",
    }

    cslb_norms: dict[str, dict[str, dict[str, float]]] = collections.defaultdict(
        lambda: collections.defaultdict(dict)
    )
    for f in sorted(CSLB_DIR.glob("*.csv")):
        csv_hashes[f"cslb/{f.name}"] = file_sha256(f)
        with f.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            for row in reader:
                if len(row) < 5:
                    continue
                c = row[1].strip().lower()
                rname = attr_map.get(row[4].strip().lower())
                if rname is None:
                    continue
                feat = normalize_feature(rname, row[2])
                pf = float(row[3])
                cslb_norms[c][rname][feat] = max(cslb_norms[c][rname].get(feat, 0.0), pf)

    mcrae_norms: dict[str, dict[str, dict[str, float]]] = collections.defaultdict(
        lambda: collections.defaultdict(dict)
    )
    for f in sorted(MCRAE_DIR.glob("*.csv")):
        csv_hashes[f"mcrae/{f.name}"] = file_sha256(f)
        stem_key = f.stem.replace("-attributes", "").lower()
        rname = attr_map.get(stem_key)
        if rname is None:
            continue
        with f.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            for row in reader:
                if len(row) < 7:
                    continue
                c = row[0].strip().lower()
                feat = normalize_feature(rname, row[1])
                pf = float(row[6])
                mcrae_norms[c][rname][feat] = max(mcrae_norms[c][rname].get(feat, 0.0), pf)

    # All CSLB concepts sorted deterministically
    cslb_concepts = sorted(cslb_norms.keys())
    # Keep features appearing in >= 3 CSLB concepts for stable perceptual embedding basis
    feat_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for c in cslb_concepts:
        for rname, fdict in cslb_norms[c].items():
            for feat in fdict:
                feat_counts[(rname, feat)] += 1
    kept_feats = sorted([rf for rf, cnt in feat_counts.items() if cnt >= 3])
    feat_to_col = {rf: i for i, rf in enumerate(kept_feats)}

    # Build empirical CSLB production-frequency matrix & deterministic SVD projection (Pz dims)
    Z_raw = np.zeros((len(cslb_concepts), len(kept_feats)), dtype=np.float32)
    for ci, c in enumerate(cslb_concepts):
        for rname, fdict in cslb_norms[c].items():
            for feat, pf in fdict.items():
                col = feat_to_col.get((rname, feat))
                if col is not None:
                    Z_raw[ci, col] = math.log1p(pf)

    Z_mean = Z_raw.mean(axis=0, keepdims=True)
    Z_centered = Z_raw - Z_mean
    U, S, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    pz_eff = min(int(pz), U.shape[1])
    proj_basis = Vt[:pz_eff].T.astype(np.float32)  # (n_feats, pz_eff)
    Z_cslb = (Z_centered @ proj_basis).astype(np.float32)
    Z_cslb = Z_cslb / np.maximum(np.linalg.norm(Z_cslb, axis=1, keepdims=True), 1e-6)
    cslb_z_map = {c: Z_cslb[i] for i, c in enumerate(cslb_concepts)}

    # Project McRae concepts into the EXACT SAME CSLB perceptual basis using McRae production frequencies!
    mcrae_z_map: dict[str, np.ndarray] = {}
    for c in sorted(mcrae_norms.keys()):
        raw_v = np.zeros(len(kept_feats), dtype=np.float32)
        for rname, fdict in mcrae_norms[c].items():
            for feat, pf in fdict.items():
                col = feat_to_col.get((rname, feat))
                if col is not None:
                    raw_v[col] = math.log1p(pf)
        v = (raw_v - Z_mean[0]) @ proj_basis
        nrm = float(np.linalg.norm(v))
        mcrae_z_map[c] = (v / max(nrm, 1e-6)).astype(np.float32)

    # Property-entity perceptual vectors (weighted centroids in CSLB space)
    prop_z: dict[str, np.ndarray] = {}
    for rname, feat in kept_feats:
        col = feat_to_col[(rname, feat)]
        w = Z_raw[:, col]
        pname = f"{rname}:{feat}"
        if float(w.sum()) > 1e-6:
            vec = (w[:, None] * Z_cslb).sum(axis=0) / float(w.sum())
            vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
        else:
            vec = np.zeros(pz_eff, dtype=np.float32)
        prop_z[pname] = vec.astype(np.float32)

    return {
        "csv_hashes": csv_hashes,
        "cslb_norms": {c: {r: dict(fd) for r, fd in rd.items()} for c, rd in cslb_norms.items()},
        "mcrae_norms": {c: {r: dict(fd) for r, fd in rd.items()} for c, rd in mcrae_norms.items()},
        "cslb_concepts": cslb_concepts,
        "mcrae_concepts": sorted(mcrae_norms.keys()),
        "kept_feats": kept_feats,
        "cslb_z": cslb_z_map,
        "mcrae_z": mcrae_z_map,
        "prop_z": prop_z,
        "pz": pz_eff,
    }


def load_modality_partitioned_cslb(pz_vis: int = 24) -> dict[str, Any]:
    """Strictly partition CSLB into DISJOINT visual input vs. held-out tactile/material target!

    - Visual input modality (`z_vis`): ONLY `has_color`, `size_shape`, `has_part` (ZERO
      `made_of` or `tactile` features ever enter `z_vis` or its SVD basis!).
    - Held-out physical/material target modality (`target_rels`): ONLY `made_of` & `tactile`.
    """
    base = load_cslb_and_mcrae(pz=pz_vis)
    cslb_norms = base["cslb_norms"]
    vis_rels = ("has_color", "size_shape", "has_part")
    tgt_rels = ("made_of", "tactile")

    concepts = sorted(cslb_norms.keys())
    vis_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    tgt_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for c in concepts:
        for r in vis_rels:
            for feat in cslb_norms[c].get(r, {}):
                vis_counts[(r, feat)] += 1
        for r in tgt_rels:
            for feat in cslb_norms[c].get(r, {}):
                tgt_counts[(r, feat)] += 1

    vis_feats = sorted([rf for rf, cnt in vis_counts.items() if cnt >= 3])
    tgt_feats = sorted([rf for rf, cnt in tgt_counts.items() if cnt >= 5])
    # Hard anti-leakage assertion: strictly disjoint relation families!
    assert all(r in vis_rels for r, _ in vis_feats)
    assert all(r in tgt_rels for r, _ in tgt_feats)

    v2col = {rf: i for i, rf in enumerate(vis_feats)}
    Z_vis_raw = np.zeros((len(concepts), len(vis_feats)), dtype=np.float32)
    for ci, c in enumerate(concepts):
        for r in vis_rels:
            for feat, pf in cslb_norms[c].get(r, {}).items():
                col = v2col.get((r, feat))
                if col is not None:
                    Z_vis_raw[ci, col] = math.log1p(pf)

    Z_mean = Z_vis_raw.mean(axis=0, keepdims=True)
    Z_c = Z_vis_raw - Z_mean
    U, S, Vt = np.linalg.svd(Z_c, full_matrices=False)
    pz_eff = min(int(pz_vis), U.shape[1])
    proj = Vt[:pz_eff].T.astype(np.float32)
    Z_vis = (Z_c @ proj).astype(np.float32)
    Z_vis = Z_vis / np.maximum(np.linalg.norm(Z_vis, axis=1, keepdims=True), 1e-6)
    z_vis_map = {c: Z_vis[i] for i, c in enumerate(concepts)}

    # Target property vectors live in the visual-centroid space (computed ONLY over training split at caller,
    # or zero-init verbal nodes with `z = None` — zero leakage!)
    return {
        "csv_hashes": base["csv_hashes"],
        "cslb_norms": cslb_norms,
        "concepts": concepts,
        "vis_feats": vis_feats,
        "tgt_feats": tgt_feats,
        "z_vis": z_vis_map,
        "pz_vis": pz_eff,
    }


def fit_visual_basis(
    cslb_norms: dict[str, dict[str, dict[str, float]]],
    seen_concepts: list[str],
    *,
    pz_vis: int = 24,
    min_count: int = 3,
) -> dict[str, Any]:
    """Fit a strictly inductive (train-only) visual SVD basis on `seen_concepts` ONLY.

    Zero unseen concepts and zero `made_of` / `tactile` target features ever enter
    feature selection, `Z_mean`, or `np.linalg.svd`, eliminating even unsupervised
    transductive PCA exposure on held-out concepts.
    """
    seen_sorted = sorted(set(seen_concepts))
    if len(seen_sorted) < 2:
        raise ValueError("fit_visual_basis requires at least 2 seen concepts.")

    vis_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for c in seen_sorted:
        for r in VISUAL_RELATIONS:
            for feat in cslb_norms.get(c, {}).get(r, {}):
                vis_counts[(r, feat)] += 1

    vis_feats = sorted([rf for rf, cnt in vis_counts.items() if cnt >= int(min_count)])
    if not vis_feats:
        vis_feats = sorted(vis_counts.keys())
    # Hard anti-leakage assertion: strictly disjoint from target physical/material relations
    assert all(r in VISUAL_RELATIONS for r, _ in vis_feats)
    assert not any(r in TARGET_PHYSICAL_RELATIONS for r, _ in vis_feats)

    v2col = {rf: i for i, rf in enumerate(vis_feats)}
    Z_raw = np.zeros((len(seen_sorted), len(vis_feats)), dtype=np.float32)
    for ci, c in enumerate(seen_sorted):
        for r in VISUAL_RELATIONS:
            for feat, pf in cslb_norms.get(c, {}).get(r, {}).items():
                col = v2col.get((r, feat))
                if col is not None:
                    Z_raw[ci, col] = math.log1p(float(pf))

    z_mean = Z_raw.mean(axis=0, keepdims=True).astype(np.float32)
    Z_c = Z_raw - z_mean
    _, _, Vt = np.linalg.svd(Z_c, full_matrices=False)
    pz_eff = min(int(pz_vis), Vt.shape[0])
    proj_basis = Vt[:pz_eff].T.astype(np.float32)
    return {
        "seen_concepts": tuple(seen_sorted),
        "relations": VISUAL_RELATIONS,
        "vis_feats": vis_feats,
        "feat_to_col": v2col,
        "z_mean": z_mean[0],
        "proj_basis": proj_basis,
        "pz_vis": pz_eff,
    }


def project_visual_concepts(
    cslb_norms: dict[str, dict[str, dict[str, float]]],
    concepts: list[str],
    basis: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Project any seen or unseen concepts through a frozen train-only `fit_visual_basis`."""
    v2col: dict[tuple[str, str], int] = basis["feat_to_col"]
    z_mean: np.ndarray = basis["z_mean"]
    proj: np.ndarray = basis["proj_basis"]
    rels: tuple[str, ...] = basis["relations"]
    assert all(r in VISUAL_RELATIONS for r in rels)

    out: dict[str, np.ndarray] = {}
    for c in concepts:
        raw_v = np.zeros(len(v2col), dtype=np.float32)
        for r in rels:
            for feat, pf in cslb_norms.get(c, {}).get(r, {}).items():
                col = v2col.get((r, feat))
                if col is not None:
                    raw_v[col] = math.log1p(float(pf))
        vec = (raw_v - z_mean) @ proj
        nrm = float(np.linalg.norm(vec))
        out[c] = (vec / max(nrm, 1e-6)).astype(np.float32)
    return out


def fit_concept_basis(
    norms: dict[str, dict[str, dict[str, float]]],
    seen_concepts: list[str],
    *,
    pz: int = 32,
    min_count: int = 3,
) -> dict[str, Any]:
    """Fit a strictly inductive (train-only) multi-relation SVD basis on `seen_concepts` ONLY."""
    seen_sorted = sorted(set(seen_concepts))
    if len(seen_sorted) < 2:
        raise ValueError("fit_concept_basis requires at least 2 seen concepts.")
    feat_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for c in seen_sorted:
        for rname, fdict in norms.get(c, {}).items():
            for feat in fdict:
                feat_counts[(rname, feat)] += 1
    kept_feats = sorted([rf for rf, cnt in feat_counts.items() if cnt >= int(min_count)])
    if not kept_feats:
        kept_feats = sorted(feat_counts.keys())
    feat_to_col = {rf: i for i, rf in enumerate(kept_feats)}
    Z_raw = np.zeros((len(seen_sorted), len(kept_feats)), dtype=np.float32)
    for ci, c in enumerate(seen_sorted):
        for rname, fdict in norms.get(c, {}).items():
            for feat, pf in fdict.items():
                col = feat_to_col.get((rname, feat))
                if col is not None:
                    Z_raw[ci, col] = math.log1p(float(pf))
    z_mean = Z_raw.mean(axis=0, keepdims=True).astype(np.float32)
    Z_c = Z_raw - z_mean
    _, _, Vt = np.linalg.svd(Z_c, full_matrices=False)
    pz_eff = min(int(pz), Vt.shape[0])
    proj_basis = Vt[:pz_eff].T.astype(np.float32)
    return {
        "seen_concepts": tuple(seen_sorted),
        "kept_feats": kept_feats,
        "feat_to_col": feat_to_col,
        "z_mean": z_mean[0],
        "proj_basis": proj_basis,
        "pz": pz_eff,
    }


def project_concepts(
    norms: dict[str, dict[str, dict[str, float]]],
    concepts: list[str],
    basis: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Project concepts through a frozen train-only `fit_concept_basis`."""
    f2col: dict[tuple[str, str], int] = basis["feat_to_col"]
    z_mean: np.ndarray = basis["z_mean"]
    proj: np.ndarray = basis["proj_basis"]
    out: dict[str, np.ndarray] = {}
    for c in concepts:
        raw_v = np.zeros(len(f2col), dtype=np.float32)
        for rname, fdict in norms.get(c, {}).items():
            for feat, pf in fdict.items():
                col = f2col.get((rname, feat))
                if col is not None:
                    raw_v[col] = math.log1p(float(pf))
        vec = (raw_v - z_mean) @ proj
        nrm = float(np.linalg.norm(vec))
        out[c] = (vec / max(nrm, 1e-6)).astype(np.float32)
    return out


def load_bluebirds() -> dict[str, Any]:
    """Load Welinder et al. (2010) BlueBirds real MTurk crowd dataset (`39` humans x `108` birds)."""
    gt_path = BLUEBIRDS_DIR / "gt.yaml"
    lb_path = BLUEBIRDS_DIR / "labels.yaml"
    if not gt_path.exists() or not lb_path.exists():
        raise FileNotFoundError(f"Missing BlueBirds files in {BLUEBIRDS_DIR}")

    gt_txt = gt_path.read_text(encoding="utf-8")
    gt = {int(k): (1 if v == "true" else 0) for k, v in re.findall(r"(\d+):\s*(true|false)", gt_txt)}

    lb_txt = lb_path.read_text(encoding="utf-8")
    annotators: dict[int, dict[int, int]] = {}
    for m in re.finditer(r"(\d+):\s*\{([^}]*)\}", lb_txt):
        aid = int(m.group(1))
        annotators[aid] = {int(k): (1 if v == "true" else 0) for k, v in re.findall(r"(\d+):\s*(true|false)", m.group(2))}

    item_ids = sorted(gt.keys())
    ann_ids = sorted(annotators.keys())
    return {
        "sha256": {
            "bluebirds/gt.yaml": file_sha256(gt_path),
            "bluebirds/labels.yaml": file_sha256(lb_path),
        },
        "item_ids": item_ids,
        "ann_ids": ann_ids,
        "gt": gt,
        "annotators": annotators,
    }


def load_kuperman_aoa() -> dict[str, Any]:
    """Load Kuperman et al. (2012) empirical English Age-of-Acquisition norms (`en.aoa.csv`)."""
    if not KUPERMAN_CSV.exists():
        raise FileNotFoundError(f"Missing Kuperman AoA file: {KUPERMAN_CSV}")
    aoa: dict[str, float] = {}
    with KUPERMAN_CSV.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            w = (row.get("Word") or "").strip().lower()
            val_s = (row.get("AoA_Kup") or row.get("AoA_Kup_lem") or "").strip()
            if not w or not val_s or val_s.upper() == "NA":
                continue
            try:
                aoa[w] = float(val_s)
            except ValueError:
                continue
    return {
        "sha256": {"kuperman/en.aoa.csv": file_sha256(KUPERMAN_CSV)},
        "aoa": aoa,
    }


def load_virtual_tools_levels() -> dict[str, Any]:
    """Load all 28 real Allen, Smith & Tenenbaum (2020, PNAS) Virtual Tools JSON worlds."""
    levels: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for split, dpath in [("original", VIRTUAL_TOOLS_ORIG_DIR), ("validation", VIRTUAL_TOOLS_VAL_DIR)]:
        if not dpath.exists():
            continue
        for f in sorted(dpath.glob("*.json")):
            hashes[f"virtual_tools/{split}/{f.name}"] = file_sha256(f)
            raw = json.loads(f.read_text(encoding="utf-8"))
            levels.append({
                "name": f.stem,
                "split": split,
                "dims": raw["world"]["dims"],
                "gravity": raw["world"].get("gravity", -200),
                "gcond": raw["world"].get("gcond", {}),
                "objects": raw["world"].get("objects", {}),
                "tools": raw.get("tools", {}),
            })
    return {"sha256": hashes, "levels": levels}


def load_dinov2_cifar10(*, include_raw_pixels_for_baseline: bool = False) -> dict[str, Any]:
    """Load verified frozen DINOv2-S (`dinov2-s`, Apache-2.0) patch codes over real CIFAR-10
    natural RGB photographs (`1,500` train + `1,000` test + `1,000` test view-2 across 10 everyday
    child concepts). Zero raw images are retained unless explicitly requested for the
    `raw_pixel_baseline` control.
    """
    if not DINOV2_CIFAR10_NPZ.exists() or not DINOV2_CIFAR10_RECEIPT.exists():
        raise FileNotFoundError(
            f"Missing extracted DINOv2-S codes ({DINOV2_CIFAR10_NPZ}); run experiments/phase_f_senses_extract.py first."
        )
    receipt = json.loads(DINOV2_CIFAR10_RECEIPT.read_text(encoding="utf-8"))
    actual_sha = file_sha256(DINOV2_CIFAR10_NPZ)
    assert actual_sha == receipt["output_npz_sha256"], "DINOv2-S code cache SHA-256 mismatch!"
    z = np.load(DINOV2_CIFAR10_NPZ)
    out: dict[str, Any] = {
        "sha256": {
            "senses/cifar10_dinov2s_codes.npz": actual_sha,
            "senses/cifar10_dinov2s_receipt.json": file_sha256(DINOV2_CIFAR10_RECEIPT),
        },
        "receipt": receipt,
        "class_names": [str(c) for c in z["class_names"].tolist()],
        "train_indices": z["train_indices"].astype(np.int32),
        "test_indices": z["test_indices"].astype(np.int32),
        "y_train": z["y_train"].astype(np.int32),
        "y_test": z["y_test"].astype(np.int32),
        "codes_train": z["codes_train"].astype(np.float32),
        "codes_test": z["codes_test"].astype(np.float32),
        "codes_test_view2": z["codes_test_view2"].astype(np.float32),
    }
    if include_raw_pixels_for_baseline:
        if not CIFAR10_RAW_NPZ.exists():
            raise FileNotFoundError(f"Missing {CIFAR10_RAW_NPZ} for raw_pixel_baseline")
        raw = np.load(CIFAR10_RAW_NPZ)
        # Downsample 32x32x3 -> 8x8x3 (192-d) raw pixel vectors strictly for the no-DINOv2 baseline
        def _pix192(arr: np.ndarray) -> np.ndarray:
            x = arr.astype(np.float32) / 255.0
            x = x.reshape(len(x), 3, 8, 4, 8, 4).mean(axis=(3, 5))
            return x.reshape(len(x), -1).astype(np.float32)
        out["raw_pixels_train"] = _pix192(raw["x_train"][out["train_indices"]])
        out["raw_pixels_test"] = _pix192(raw["x_test"][out["test_indices"]])
    return out


ESC50_CHILD_WORLD_CATEGORIES: tuple[str, ...] = (
    # Animals (paired with CIFAR-10 sight + audio-only farm/bird calls)
    "dog",
    "cat",
    "chirping_birds",
    "crow",
    "frog",
    "cow",
    "pig",
    "sheep",
    "rooster",
    "hen",
    # Vehicles & everyday artifacts / material impacts
    "airplane",
    "car_horn",
    "engine",
    "train",
    "helicopter",
    "clock_tick",
    "glass_breaking",
    "door_wood_knock",
    "can_opening",
    "pouring_water",
)


def load_esc50_audio(
    categories: tuple[str, ...] = ESC50_CHILD_WORLD_CATEGORIES,
) -> dict[str, Any]:
    """Load real raw 44.1 kHz WAV recordings from ESC-50 (Piczak 2015) and encode them LIVE
    through `src.senses.Sense(('mel-spec-128',))` (zero learned weights, zero text supervision).
    """
    from experiments import audio_frozen as AF
    from src import senses as SN

    meta_csv = ESC50_DIR / "meta" / "esc50.csv"
    audio_dir = ESC50_DIR / "audio"
    if not meta_csv.exists() or not audio_dir.exists():
        raise FileNotFoundError(f"Missing ESC-50 dataset under {ESC50_DIR}")

    cat_set = set(categories)
    cat_to_id = {c: i for i, c in enumerate(categories)}
    rows: list[dict[str, str]] = []
    with meta_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["category"] in cat_set:
                rows.append(r)
    rows.sort(key=lambda r: (cat_to_id[r["category"]], int(r["fold"]), r["filename"]))

    wavs = np.stack([AF.read_wav_mono_22k(audio_dir / r["filename"]) for r in rows], axis=0)
    spec = SN.get("mel-spec-128")
    assert spec.verify_weights(), "mel-spec-128 filterbank integrity check failed!"
    sense = SN.Sense(("mel-spec-128",), device="cpu", chunk=64)
    codes = sense(wavs)["mel-spec-128"].astype(np.float32)

    return {
        "sha256": {
            "esc50/meta/esc50.csv": file_sha256(meta_csv),
            "esc50/LICENSE": file_sha256(ESC50_DIR / "LICENSE"),
            "senses/mel-spec-128_filterbank": spec.weights()["sha256"],
        },
        "sense_describe": sense.describe()["mel-spec-128"],
        "categories": list(categories),
        "filenames": [r["filename"] for r in rows],
        "folds": np.array([int(r["fold"]) for r in rows], dtype=np.int32),
        "y": np.array([cat_to_id[r["category"]] for r in rows], dtype=np.int32),
        "codes": codes,
    }


def load_childes_enguk() -> dict[str, Any]:
    """Load real naturalistic parent-child conversational pairs from CHILDES Eng-UK
    (`data/phase_f/childes-enguk/{validation,test}.jsonl`, MacWhinney 2000; Shah 2026).
    """
    val_p = CHILDES_ENGUK_DIR / "validation.jsonl"
    test_p = CHILDES_ENGUK_DIR / "test.jsonl"
    fam_p = CHILDES_ENGUK_DIR / "held_out_families.json"
    if not val_p.exists() or not test_p.exists():
        raise FileNotFoundError(f"Missing CHILDES Eng-UK dataset under {CHILDES_ENGUK_DIR}")

    pairs: list[dict[str, Any]] = []
    for split, fp in (("validation", val_p), ("test", test_p)):
        for idx, line in enumerate(fp.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            pairs.append({
                "split": split,
                "idx": idx,
                "speaker_a": str(r["speaker_a"]),
                "utterance_a": str(r["utterance_a"]),
                "speaker_b": str(r["speaker_b"]),
                "utterance_b": str(r["utterance_b"]),
            })
    return {
        "sha256": {
            "childes_enguk/validation.jsonl": file_sha256(val_p),
            "childes_enguk/test.jsonl": file_sha256(test_p),
            "childes_enguk/held_out_families.json": file_sha256(fam_p),
        },
        "pairs": pairs,
    }

