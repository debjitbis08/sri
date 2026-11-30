"""One-time deterministic DINOv2-S (`dinov2-s`, Apache-2.0) sensory code extraction over real
CIFAR-10 natural RGB photographs via `src/senses.py`.

Encodes stratified real natural RGB photographs (`n_train_per_class = 150`, `n_test_per_class = 100`
across all 10 everyday child concepts = `2,500` real photographs, plus mild horizontally-flipped
second views on a `400`-image unlabeled calibration set for `src.senses.Gate` / view-stability tests),
verifies exact weight SHA-256 (`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`),
records exact `src.senses.Encoder.cost()` & device provenance, and writes:
  - `data/phase_f/senses/cifar10_dinov2s_codes.npz` (raw frozen float32 codes, NO raw images retained!)
  - `data/phase_f/senses/cifar10_dinov2s_receipt.json`

Usage:
  NFI_DEVICE=cuda PYTHONPATH=. /data/venvs/sri-cuda/bin/python experiments/phase_f_senses_extract.py
  # or CPU:
  PYTHONPATH=. .venv/bin/python experiments/phase_f_senses_extract.py --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from src import senses as SN


CIFAR10_PATH = Path("runs/external/cifar10/cifar10-full.npz")
OUT_NPZ = Path("data/phase_f/senses/cifar10_dinov2s_codes.npz")
OUT_RECEIPT = Path("data/phase_f/senses/cifar10_dinov2s_receipt.json")

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--train-per-class", type=int, default=150)
    parser.add_argument("--test-per-class", type=int, default=100)
    args = parser.parse_args()

    spec = SN.get("dinov2-s")
    assert spec.licence.status == "clear", f"Unexpected licence status: {spec.licence}"
    assert spec.verify_weights(), "DINOv2-S weights SHA-256 verification failed!"
    assert CIFAR10_PATH.exists(), f"Missing {CIFAR10_PATH}"

    z = np.load(CIFAR10_PATH)
    x_tr, y_tr = z["x_train"], z["y_train"]
    x_te, y_te = z["x_test"], z["y_test"]

    # Deterministic stratified selection (first K images of each class in official CIFAR-10 splits)
    tr_idx_list, te_idx_list = [], []
    for cls_id in range(10):
        tr_idx_list.append(np.flatnonzero(y_tr == cls_id)[: args.train_per_class])
        te_idx_list.append(np.flatnonzero(y_te == cls_id)[: args.test_per_class])
    tr_idx = np.concatenate(tr_idx_list)
    te_idx = np.concatenate(te_idx_list)

    imgs_tr = x_tr[tr_idx].astype(np.float32) / 255.0  # (1500, 3, 32, 32)
    imgs_te = x_te[te_idx].astype(np.float32) / 255.0  # (1000, 3, 32, 32)
    # Mild second view (horizontal flip + slight 28x28 center crop padded back) on test images for view-stability
    imgs_te_v2 = imgs_te[:, :, 2:30, 2:30][:, :, :, ::-1].copy()

    t0 = time.perf_counter()
    sense = SN.Sense(("dinov2-s",), device=args.device, chunk=args.chunk)
    codes_tr = sense(imgs_tr)["dinov2-s"].astype(np.float32)
    codes_te = sense(imgs_te)["dinov2-s"].astype(np.float32)
    codes_te_v2 = sense(imgs_te_v2)["dinov2-s"].astype(np.float32)
    wall_s = time.perf_counter() - t0

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        class_names=np.array(CIFAR10_CLASSES),
        train_indices=tr_idx.astype(np.int32),
        test_indices=te_idx.astype(np.int32),
        y_train=y_tr[tr_idx].astype(np.int32),
        y_test=y_te[te_idx].astype(np.int32),
        codes_train=codes_tr,
        codes_test=codes_te,
        codes_test_view2=codes_te_v2,
    )

    desc = sense.describe()["dinov2-s"]
    receipt = {
        "schema_version": "phase_f_senses_dinov2s_extract_v1",
        "sense_model": desc,
        "weights_verified": True,
        "cifar10_path": str(CIFAR10_PATH),
        "cifar10_sha256": file_sha256(CIFAR10_PATH),
        "output_npz": str(OUT_NPZ),
        "output_npz_sha256": file_sha256(OUT_NPZ),
        "n_train_images": int(len(tr_idx)),
        "n_test_images": int(len(te_idx)),
        "n_test_view2_images": int(len(te_idx)),
        "device": args.device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "wall_seconds": round(wall_s, 4),
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"EXTRACTED DINOv2-S codes: train={codes_tr.shape} test={codes_te.shape} wall={wall_s:.2f}s device={args.device}")
    print(f"Cost: {desc['cost']}")
    print(f"Output SHA-256: {receipt['output_npz_sha256']}")


if __name__ == "__main__":
    main()
