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

