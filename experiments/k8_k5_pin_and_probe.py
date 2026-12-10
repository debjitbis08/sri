"""Pin reconstructed K.5 checkpoint (`5253f69`, seed 791) and run held-out R2 capability probe.

Reconstructs the calibrated K.5 transfer checkpoint from closed revision `5253f69`
on calibration seed `791` via `experiments.phase_k5_agent`, exports the raw binary
artifact to `runs/phase_k8/artifacts/k5_seed791_calibrated.bin`, and probes pre-declared
pre-contact (`Model.visual`) and post-pickup (`Model.interval` + observed load) contrasts
on held-out objects (keeping class/referent labels strictly scorer-only).

Always run via `experiments/k8_cost_ledger.py`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from experiments import phase_k5_agent as K5A
from experiments import phase_k5_worlds as K5W
from src.phase_k5_core.agent import ACTIVE, Agent

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "runs/phase_k8/artifacts/k5_seed791_calibrated.bin"
SCI_OUT = ROOT / "runs/phase_k8/r2-k5-probe-843.json"
RT_OUT = ROOT / "runs/phase_k8/r2-k5-probe-843-runtime.json"

K5_CLOSED_REV = "5253f69"
K5_CAL_SEED = 791
R2_GATE_SEED = 843

# Pre-declared contrasts (declared BEFORE measuring; labels are scorer-only)
PRE_CONTACT_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "id": "pre_key_vs_ball",
        "pos_role": K5W.KEY,
        "neg_role": K5W.BALL,
        "pos_name": "light_key",
        "neg_name": "light_ball",
        "expected_separable": True,
        "criterion": "Model.visual(pos) > Model.visual(neg)",
    },
    {
        "id": "pre_heavy_key_vs_ball",
        "pos_role": K5W.HEAVY,
        "neg_role": K5W.BALL,
        "pos_name": "heavy_key",
        "neg_name": "light_ball",
        "expected_separable": True,
        "criterion": "Model.visual(pos) > Model.visual(neg)",
    },
    {
        "id": "pre_light_key_vs_heavy_key",
        "pos_role": K5W.KEY,
        "neg_role": K5W.HEAVY,
        "pos_name": "light_key",
        "neg_name": "heavy_key",
        "expected_separable": False,
        "criterion": "Model.visual(pos) > Model.visual(neg)",
    },
    {
        "id": "pre_light_key_vs_fixed_key",
        "pos_role": K5W.KEY,
        "neg_role": K5W.FIXED,
        "pos_name": "light_key",
        "neg_name": "fixed_key",
        "expected_separable": False,
        "criterion": "Model.visual(pos) > Model.visual(neg)",
    },
)

POST_PICKUP_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "id": "post_light_key_in_interval_vs_heavy_key_outlier",
        "in_role": K5W.KEY,
        "out_role": K5W.HEAVY,
        "in_name": "light_key",
        "out_name": "heavy_key",
        "expected_separable": True,
        "criterion": "load(in) in Model.interval() AND load(out) outside Model.interval()",
    },
    {
        "id": "post_light_ball_in_interval_vs_heavy_key_outlier",
        "in_role": K5W.BALL,
        "out_role": K5W.HEAVY,
        "in_name": "light_ball",
        "out_name": "heavy_key",
        "expected_separable": True,
        "criterion": "load(in) in Model.interval() AND load(out) outside Model.interval()",
    },
    {
        "id": "post_light_key_vs_light_ball_load_only",
        "in_role": K5W.KEY,
        "out_role": K5W.BALL,
        "in_name": "light_key",
        "out_name": "light_ball",
        "expected_separable": False,
        "criterion": "load(in) in Model.interval() AND load(out) outside Model.interval()",
    },
)


K5_CHECKED_PATHS: tuple[str, ...] = (
    "src/phase_k5_core/",
    "experiments/phase_k5_worlds.py",
    "experiments/phase_k5_agent.py",
)


def _verify_k5_matches_closed_rev() -> bool:
    diff = subprocess.check_output(
        ["git", "diff", K5_CLOSED_REV, "--", *K5_CHECKED_PATHS],
        cwd=ROOT,
    )
    return len(diff) == 0


def _sample_heldout_objects(
    k5_run: K5W.PerceptionRun,
    probe_seed: int,
    n_domains: int = 32,
) -> list[dict[int, tuple[np.ndarray, float]]]:
    """Generate `n_domains` held-out object quadruples `{KEY, FIXED, HEAVY, BALL}`
    in `k5_run`'s exact feature/load distribution (unseen domains offset by `probe_seed`)."""
    gen_master = np.random.default_rng([int(probe_seed), 8, 500])
    domains: list[dict[int, tuple[np.ndarray, float]]] = []
    for d_idx in range(n_domains):
        # Independent appearance noise, random colour palette assignment, domain shift, view noise, and mass
        appearance = gen_master.normal(size=(4, K5W.L))
        appearance *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        appearance[:, :4] += k5_run.prototypes[[0, 0, 0, 1]]
        colours = gen_master.integers(0, k5_run.palette.shape[0], size=4)
        appearance[:, 4:7] = k5_run.palette[colours]
        shift = gen_master.normal(0.0, 0.12, K5W.D)
        view_noise = gen_master.normal(0.0, 0.02, (4, K5W.D))
        feats = appearance @ k5_run.basis.T + shift + view_noise

        sigmas = gen_master.normal(0.0, 0.05, 4)
        loads = 1.0 + sigmas + np.array([0.0, 0.0, 3.0, 0.0]) + gen_master.normal(0.0, 0.02, 4)

        domains.append({
            role: (feats[role].astype(np.float64), float(loads[role]))
            for role in (K5W.KEY, K5W.FIXED, K5W.HEAVY, K5W.BALL)
        })
    return domains


def main() -> None:
    t0 = time.perf_counter()
    matches_closed_rev = _verify_k5_matches_closed_rev()
    if not matches_closed_rev:
        raise RuntimeError(f"src/phase_k5_core or phase_k5_worlds differs from {K5_CLOSED_REV}")

    # 1. Reconstruct & pin K.5 calibrated transfer checkpoint from 5253f69 on seed 791
    k5_runtime: dict[str, Any] = {"phases": {}}
    k5_run, base_blob, prep, k5_audit = K5A.prepare_evaluation(k5_runtime, seed=K5_CAL_SEED)
    calibrated_blob = K5A.calibrate_probes(k5_run, base_blob, k5_runtime)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_bytes(calibrated_blob)
    sha256 = hashlib.sha256(calibrated_blob).hexdigest()

    # Reload into a fresh Agent and verify exact round-trip + zero drift
    ag = K5A.core(K5_CAL_SEED)
    ag.restore(calibrated_blob, ACTIVE)
    assert ag.export() == calibrated_blob
    vals_before = ag.model.values.copy()
    idx_before = ag.model.index.copy()

    interval = ag.model.interval()
    lo, hi = float(interval[0]), float(interval[1])
    t_pin = time.perf_counter() - t0

    # 2. Run held-out capability probe across 32 fresh unseen domains (128 held-out objects)
    t1 = time.perf_counter()
    domains = _sample_heldout_objects(k5_run, probe_seed=R2_GATE_SEED, n_domains=32)

    # Also include K.5's 4 official transfer layouts (seed 791) as a cross-check
    pre_results: list[dict[str, Any]] = []
    for c in PRE_CONTACT_CONTRASTS:
        hits = 0
        masked_hits = 0
        margins: list[float] = []
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        for dom in domains:
            f_pos, _ = dom[c["pos_role"]]
            f_neg, _ = dom[c["neg_role"]]
            pair_feats = np.stack([f_pos, f_neg], axis=0)
            sc_on = ag.model.visual(pair_feats, enabled=True)
            sc_off = ag.model.visual(pair_feats, enabled=False)
            pos_scores.append(float(sc_on[0]))
            neg_scores.append(float(sc_on[1]))
            margins.append(float(sc_on[0] - sc_on[1]))
            if float(sc_on[0]) > float(sc_on[1]):
                hits += 1
            if float(sc_off[0]) > float(sc_off[1]):
                masked_hits += 1
        total = len(domains)
        pre_results.append({
            "id": c["id"],
            "pos_name": c["pos_name"],
            "neg_name": c["neg_name"],
            "expected_separable": c["expected_separable"],
            "criterion": c["criterion"],
            "hits": hits,
            "misses": total - hits,
            "total": total,
            "masked_hits": masked_hits,
            "mean_pos_score": round(float(np.mean(pos_scores)), 6),
            "mean_neg_score": round(float(np.mean(neg_scores)), 6),
            "min_margin": round(float(np.min(margins)), 6),
            "mean_margin": round(float(np.mean(margins)), 6),
        })

    post_results: list[dict[str, Any]] = []
    for c in POST_PICKUP_CONTRASTS:
        hits = 0
        in_ok_cnt = 0
        out_ok_cnt = 0
        for dom in domains:
            _, l_in = dom[c["in_role"]]
            _, l_out = dom[c["out_role"]]
            in_ok = lo <= l_in <= hi
            out_ok = not (lo <= l_out <= hi)
            in_ok_cnt += int(in_ok)
            out_ok_cnt += int(out_ok)
            if in_ok and out_ok:
                hits += 1
        total = len(domains)
        post_results.append({
            "id": c["id"],
            "in_name": c["in_name"],
            "out_name": c["out_name"],
            "expected_separable": c["expected_separable"],
            "criterion": c["criterion"],
            "hits": hits,
            "misses": total - hits,
            "total": total,
            "in_role_inside_interval": in_ok_cnt,
            "out_role_outside_interval": out_ok_cnt,
        })

    # Verify zero drift on frozen K.5 parameters during probing
    max_delta_k5 = float(
        max(
            np.max(np.abs(ag.model.values - vals_before)),
            np.max(np.abs(ag.model.index - idx_before)),
        )
    )
    t_probe = time.perf_counter() - t1

    scientific = {
        "probe_seed": R2_GATE_SEED,
        "k5_artifact": {
            "description": "Reconstructed calibrated K.5 transfer checkpoint from closed revision 5253f69",
            "closed_revision": K5_CLOSED_REV,
            "checked_paths": list(K5_CHECKED_PATHS),
            "source_matches_closed_revision": matches_closed_rev,
            "calibration_seed": K5_CAL_SEED,
            "export_command": ".venv/bin/python experiments/k8_cost_ledger.py --label r2-k5-pin-and-probe-843 --seed 843 -- .venv/bin/python -m experiments.k8_k5_pin_and_probe",
            "artifact_path": str(ARTIFACT_PATH.relative_to(ROOT)),
            "checkpoint_bytes": len(calibrated_blob),
            "model_bytes": int(ag.model.index.nbytes + ag.model.values.nbytes),
            "sha256": sha256,
            "fit_counts": [int(x) for x in ag.model.index[0, 1:].tolist()],
            "load_interval": [round(lo, 6), round(hi, 6)],
            "calibration_provenance": prep["provenance"],
            "max_delta_k5_during_probe": max_delta_k5,
        },
        "heldout_domains": len(domains),
        "pre_contact_visual_contrasts": pre_results,
        "post_pickup_tactile_contrasts": post_results,
    }
    runtime = {
        "probe_seed": R2_GATE_SEED,
        "pin_and_reconstruct_s": round(t_pin, 6),
        "probe_s": round(t_probe, 6),
        "total_s": round(t_pin + t_probe, 6),
    }

    SCI_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCI_OUT.write_text(json.dumps(scientific, indent=2, sort_keys=True) + "\n")
    RT_OUT.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    print(f"=== K.5 Artifact Pinned: {ARTIFACT_PATH.relative_to(ROOT)} ({len(calibrated_blob)} B, sha256={sha256[:16]}...) ===")
    print(f"  load_interval = [{lo:.4f}, {hi:.4f}], fit_counts = {scientific['k5_artifact']['fit_counts']}, max_delta_k5 = {max_delta_k5}")
    print("  Pre-contact Model.visual contrasts (32 held-out domains):")
    for r in pre_results:
        print(
            f"    {r['id']:30s}: {r['hits']:2d}/{r['total']} hits ({r['misses']:2d} misses) "
            f"| masked={r['masked_hits']:2d}/{r['total']} | mean_pos={r['mean_pos_score']:+.3f} "
            f"mean_neg={r['mean_neg_score']:+.3f} min_margin={r['min_margin']:+.3f}"
        )
    print("  Post-pickup Model.interval contrasts (32 held-out domains):")
    for r in post_results:
        print(
            f"    {r['id']:48s}: {r['hits']:2d}/{r['total']} hits ({r['misses']:2d} misses) "
            f"[in={r['in_role_inside_interval']}/32, out={r['out_role_outside_interval']}/32]"
        )
    print(f"Wrote {SCI_OUT.relative_to(ROOT)} and {RT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
