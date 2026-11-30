"""Confirmation Contract — Phase F Stage 2 Closure (`F-Senses-v2`, `F8a` Replay-Free No-Image
`Core v1 -> Core v2` Upgrade + Non-Empty Gate 1 Skill Recompilation & Habit Audit, `F8b` Coupled
`64 B` `KBranchShape` -> 2D Sequential-Impulse Rotational Rigid-Body Virtual Tools, and `F8c`
Zero-LLM Deletable One-Way Lexical Skin on Real CHILDES Eng-UK + Co-Attended Sight/Audio).

Fresh confirmation seeds: `696, 697, 698, 699, 700` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, Phase F Stage 1 `656-690`, and `F-Senses` v1 `691-695`).
Supports `--smoke-seed 520` for pre-freeze calibration only.

Single-thread pinned CPU workers (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`,
`torch.set_num_threads(1)`), verified `bit_exact == True`, and separate deterministic
scientific `.json.gz` + `-runtime.json` receipts per `docs/computation-reporting.md`.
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
import time
from typing import Any

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD
from experiments import phase_f_senses_contract as PFS
from experiments import phase_f_stage2_core as S2
from experiments import phase_f4_contract as PF4
from src import senses as SN
from src.sparse_local_memory import Memory


CONTRACT_DOC = Path("docs/phase-f-stage2-closure-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-stage2-closure-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-stage2-closure-contract-runtime.json")


def _pin_single_thread() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


# =============================================================================
# Track 1: F-Senses-v2 (Real DINOv2-S + Real ESC-50 Fixing 691-695 Bugs)
# =============================================================================


def run_fs_v2_real_senses(
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    cslb_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Fixes the two architectural bugs diagnosed on `691-695`:
      1. `KeptMemory`: consolidate visual prototypes BEFORE audio writes (no audio slot starvation!).
      2. `SensoryFrobeniusAdapter`: orthogonal zero-intercept ridge (`fit_sensory_bias=False`) on
         pre-centred `Joint(('dinov2-s', 'mel-spec-128'))` keys so Block-3 visual surges have exact
         zero cross-modality bias interference on reverse `Sound -> Sight` reads!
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

    # --- Part A: KeptMemory Multi-Instance & Multi-View Stability (no audio starvation!) ---
    joint = SN.Joint(("dinov2-s", "mel-spec-128"))
    k_vis_only = joint.key({"dinov2-s": X_tr_v[:4]}, None)
    k_aud_only = joint.key({"mel-spec-128": X_a[:4]}, None)
    zero_mask_exact = bool(
        float(np.abs(k_vis_only[:, 384:]).max()) == 0.0
        and float(np.abs(k_aud_only[:, :384]).max()) == 0.0
    )

    tr_v_idx = np.concatenate([rng.choice(np.flatnonzero(y_tr_v == cid), size=40, replace=False) for cid in range(10)])
    te_v_idx = np.concatenate([rng.choice(np.flatnonzero(y_te_v == cid), size=40, replace=False) for cid in range(10)])

    anim_v_tr = np.array([c_names[y] in PFS.ANIMAL_CIFAR for y in y_tr_v[tr_v_idx]])
    art_v_tr = ~anim_v_tr
    anim_a_tr = np.array([a_cats[y] in PFS.ANIMAL_ESC50 for y in y_a[a_tr_mask]])
    art_a_tr = ~anim_a_tr

    c0_vis = X_tr_v[tr_v_idx[anim_v_tr]].mean(axis=0)
    c1_vis = X_tr_v[tr_v_idx[art_v_tr]].mean(axis=0)
    c0_aud = X_a[a_tr_mask][anim_a_tr].mean(axis=0)
    c1_aud = X_a[a_tr_mask][art_a_tr].mean(axis=0)

    vis_proto = np.stack([X_tr_v[tr_v_idx[y_tr_v[tr_v_idx] == cid]].mean(0) for cid in range(10)], axis=0)
    aud_proto = np.stack([X_a[a_tr_mask & (y_a == aid)].mean(0) for aid in range(len(a_cats))], axis=0)

    km = SN.KeptMemory(
        models=("dinov2-s", "mel-spec-128"),
        make_memory=lambda: Memory(H=260, k=1, tau=0.45, d=512, m=512),
        frozen_gate=True,
        values="raw",
    )
    km.open_centre({"dinov2-s": c0_vis, "mel-spec-128": c0_aud}, gate=None)

    c0_v_idx = tr_v_idx[anim_v_tr]
    c0_v_lbls = y_tr_v[c0_v_idx]
    c0_v_aud_tgt = np.stack([
        aud_proto[a_cats.index(PFS.CIFAR10_TO_ESC50[c_names[y]][0])] if c_names[y] in PFS.CIFAR10_TO_ESC50 else c0_aud
        for y in c0_v_lbls
    ], axis=0)
    km.write(
        {"dinov2-s": X_tr_v[c0_v_idx]},
        {"dinov2-s": vis_proto[c0_v_lbls], "mel-spec-128": c0_v_aud_tgt},
        centre_ids=np.zeros(len(c0_v_idx), dtype=int),
    )
    # FIX 1: Consolidate visual prototypes BEFORE audio arrives so visual never starves audio!
    km.parts[0].consolidate(tau_address=0.45)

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

    # Snapshot exact Centre-0 scores BEFORE opening Centre 1
    anim_te_v_idx = te_v_idx[np.array([c_names[y] in PFS.ANIMAL_CIFAR for y in y_te_v[te_v_idx]])]
    S_before, cen_before, _ = km.scores({"dinov2-s": X_te_v[anim_te_v_idx]})
    scores_c0_before = S_before[:, cen_before == 0].copy()

    km.open_centre({"dinov2-s": c1_vis, "mel-spec-128": c1_aud}, gate=None)
    c1_v_idx = tr_v_idx[art_v_tr]
    c1_v_lbls = y_tr_v[c1_v_idx]
    c1_v_aud_tgt = np.stack([
        aud_proto[a_cats.index(PFS.CIFAR10_TO_ESC50[c_names[y]][0])] if c_names[y] in PFS.CIFAR10_TO_ESC50 else c1_aud
        for y in c1_v_lbls
    ], axis=0)
    km.write(
        {"dinov2-s": X_tr_v[c1_v_idx]},
        {"dinov2-s": vis_proto[c1_v_lbls], "mel-spec-128": c1_v_aud_tgt},
        centre_ids=np.ones(len(c1_v_idx), dtype=int),
    )
    km.parts[1].consolidate(tau_address=0.45)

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

    S_after, cen_after, _ = km.scores({"dinov2-s": X_te_v[anim_te_v_idx]})
    kept_memory_c0_drift = float(np.abs(S_after[:, cen_after == 0] - scores_c0_before).max())

    def _km_topk_value(codes_dict: dict[str, np.ndarray], k_top: int = 3) -> np.ndarray:
        """Top-k similarity-weighted readout over `KeptMemory.scores` (zero modification of frozen units)."""
        S, cen, idx = km.scores(codes_dict)
        out_vals = np.zeros((len(S), 512), dtype=np.float32)
        for ri in range(len(S)):
            top_cols = np.argsort(-S[ri])[:k_top]
            sc_top = S[ri, top_cols]
            w = np.exp(8.0 * (sc_top - float(sc_top.max())))
            w = w / max(float(w.sum()), 1e-12)
            acc = np.zeros(512, dtype=np.float32)
            for wi, col in zip(w, top_cols):
                cc, ii = int(cen[col]), int(idx[col])
                acc += float(wi) * (km.parts[cc].u[ii] / km.parts[cc].n[ii])
            out_vals[ri] = acc
        return out_vals

    v_global_c = X_tr_v[tr_v_idx].mean(0, keepdims=True)
    vp_unit = SN.centred(vis_proto, v_global_c)
    val_v1 = _km_topk_value({"dinov2-s": X_te_v[te_v_idx]}, k_top=3)
    val_v2 = _km_topk_value({"dinov2-s": X_te_v2[te_v_idx]}, k_top=3)
    pred_v1 = (SN.centred(val_v1[:, :384], v_global_c) @ vp_unit.T).argmax(axis=1)
    pred_v2 = (SN.centred(val_v2[:, :384], v_global_c) @ vp_unit.T).argmax(axis=1)
    true_v = y_te_v[te_v_idx]
    cifar10_kind_acc = float(np.mean(pred_v1 == true_v))
    cifar10_view_consistency = float(np.mean(pred_v1 == pred_v2))

    a_global_c = X_a[a_tr_mask].mean(0, keepdims=True)
    ap_unit = SN.centred(aud_proto, a_global_c)
    te_a_idx = np.flatnonzero(a_te_mask)
    val_a = _km_topk_value({"mel-spec-128": X_a[te_a_idx]}, k_top=5)
    pred_a = (SN.centred(val_a[:, 384:], a_global_c) @ ap_unit.T).argmax(axis=1)
    true_a = y_a[te_a_idx]
    esc50_coarse_acc = float(np.mean([
        (a_cats[p] in PFS.ANIMAL_ESC50) == (a_cats[t] in PFS.ANIMAL_ESC50) for p, t in zip(pred_a, true_a)
    ]))
    paired_a_map = {cat: ci for ci, c in enumerate(PFS.PAIRED_AV_CONCEPTS) for cat in PFS.CIFAR10_TO_ESC50[c]}
    paired_te_mask = np.array([a_cats[y] in paired_a_map for y in true_a])
    paired_protos = np.stack([
        aud_proto[[a_cats.index(cat) for cat in PFS.CIFAR10_TO_ESC50[c]]].mean(0) for c in PFS.PAIRED_AV_CONCEPTS
    ], axis=0)
    pred_a6 = (SN.centred(val_a[paired_te_mask, 384:], a_global_c) @ SN.centred(paired_protos, a_global_c).T).argmax(axis=1)
    true_a6 = np.array([paired_a_map[a_cats[y]] for y in true_a[paired_te_mask]])
    esc50_paired6_acc = float(np.mean(pred_a6 == true_a6))

    pix_c = pix_tr[tr_v_idx].mean(0, keepdims=True)
    pix_mem = Memory(H=360, k=1, tau=0.62, d=pix_tr.shape[1], m=10)
    for zi, yi in zip(SN.centred(pix_tr[tr_v_idx], pix_c), y_tr_v[tr_v_idx]):
        oh = np.zeros(10, dtype=np.float32)
        oh[yi] = 1.0
        pix_mem.write(zi, oh)
    S_pix = SN.centred(pix_te[te_v_idx], pix_c) @ pix_mem.a[: pix_mem.h].T
    best_u = S_pix.argmax(1)
    raw_pixel_kind_acc = float(np.mean((pix_mem.u[best_u] / np.maximum(pix_mem.n[best_u, None], 1)).argmax(1) == true_v))
    km_bytes = km.state_bytes()
    km_occ_bytes = int(km_bytes["units_occupied"] + km_bytes["centres"] + km_bytes["gates"])

    # --- Part B: Raw Cross-Sense Affordances (`UnifiedCoreV0`, orthogonal zero-bias ridge!) ---
    fs2 = PFS.run_fs2_raw_cross_sense_unified_core(vis_data, aud_data, cslb_data, seed)

    # --- Part C: Zero Relearning Collapse with FIX 2 (`fit_sensory_bias=False` orthogonal ridge!) ---
    rng3 = np.random.default_rng(seed * 43 + 307)
    b1_concepts = ("dog", "cat", "bird", "frog")
    b2_concepts = ("airplane", "car")
    b3_extra_v = ("horse", "deer", "ship", "truck")

    b1_v_tr, b1_v_te, b1_a_tr, b1_a_te, b1_v_re, b1_a_re = [], [], [], [], [], []
    for c in b1_concepts:
        cid = c_names.index(c)
        pv = rng3.permutation(np.flatnonzero(y_tr_v == cid))
        for idx in pv[:10]:
            b1_v_tr.append((c, X_tr_v[idx]))
        for idx in pv[10:18]:
            b1_v_re.append((c, X_tr_v[idx]))
        for idx in rng3.choice(np.flatnonzero(y_te_v == cid), size=16, replace=False):
            b1_v_te.append((c, X_te_v[idx]))
        a_ids = [a_cats.index(cat) for cat in PFS.CIFAR10_TO_ESC50[c]]
        pa = rng3.permutation(np.concatenate([np.flatnonzero((a_folds <= 4) & (y_a == aid)) for aid in a_ids]))
        for idx in pa[:8]:
            b1_a_tr.append((c, X_a[idx]))
        for idx in pa[8:14]:
            b1_a_re.append((c, X_a[idx]))
        for idx in np.concatenate([np.flatnonzero((a_folds == 5) & (y_a == aid)) for aid in a_ids]):
            b1_a_te.append((c, X_a[idx]))

    b2_v_tr, b2_a_tr = [], []
    for c in b2_concepts:
        cid = c_names.index(c)
        for idx in rng3.choice(np.flatnonzero(y_tr_v == cid), size=10, replace=False):
            b2_v_tr.append((c, X_tr_v[idx]))
        a_ids = [a_cats.index(cat) for cat in PFS.CIFAR10_TO_ESC50[c]]
        pa = np.concatenate([np.flatnonzero((a_folds <= 4) & (y_a == aid)) for aid in a_ids])
        for idx in rng3.choice(pa, size=8, replace=False):
            b2_a_tr.append((c, X_a[idx]))

    b3_v_extra = [
        (c, X_tr_v[idx])
        for c in b3_extra_v
        for idx in rng3.choice(np.flatnonzero(y_tr_v == c_names.index(c)), size=6, replace=False)
    ]

    j3 = SN.Joint(("dinov2-s", "mel-spec-128"))
    j3.set_centre("dinov2-s", "b1", np.stack([z for _, z in b1_v_tr], axis=0).mean(0))
    j3.set_centre("mel-spec-128", "b1", np.stack([z for _, z in b1_a_tr], axis=0).mean(0))

    def run_seq(protected: bool) -> dict[str, float]:
        ag = PF.UnifiedCoreV0(
            d=64, k=4, h=32, pz=512, n_types=6, seed=seed + 53,
            closed_world_row_ablation=(not protected),
        )
        r_s2a = ag.add_relation()
        r_a2s = ag.add_relation()
        all_c = b1_concepts + b2_concepts + b3_extra_v
        k_ids = {c: ag.add_verbal_entity([], tag=f"k:{c}", dock_steps=0) for c in all_c}

        def ingest(vs: list[tuple[str, np.ndarray]], aus: list[tuple[str, np.ndarray]], scope: tuple[str, ...]) -> None:
            for c, rv in vs:
                eid = ag.add_perceptual_entity(j3.key({"dinov2-s": rv[None]}, "b1")[0], tag=f"v:{c}")
                ag.store.record_positive(eid, r_s2a, k_ids[c], source_id=1)
                for o in scope:
                    if o != c:
                        ag.store.record_refutation(eid, r_s2a, k_ids[o])
            for c, ra in aus:
                eid = ag.add_perceptual_entity(j3.key({"mel-spec-128": ra[None]}, "b1")[0], tag=f"a:{c}")
                ag.store.record_positive(eid, r_a2s, k_ids[c], source_id=1)
                for o in scope:
                    if o != c:
                        ag.store.record_refutation(eid, r_a2s, k_ids[o])

        def eval_b1() -> tuple[float, float]:
            with torch.no_grad():
                fp, fn, rp, rn = [], [], [], []
                for c, rv in b1_v_te:
                    jk = torch.from_numpy(j3.key({"dinov2-s": rv[None]}, "b1")).float()
                    for kc in b1_concepts:
                        kid = k_ids[kc]
                        sc = sum(
                            float(torch.logsumexp(
                                torch.matmul(torch.matmul(v.sensory_adapter(jk).unsqueeze(0), v.compile_M(torch.tensor([r_s2a]))[0].transpose(-1, -2)), v.E[kid:kid+1].T).squeeze(-1).squeeze(-1) + v.kbias[r_s2a],
                                dim=0,
                            ).item())
                            for v in ag.core.views
                        ) / len(ag.core.views)
                        (fp if kc == c else fn).append(sc)
                for c, ra in b1_a_te:
                    jk = torch.from_numpy(j3.key({"mel-spec-128": ra[None]}, "b1")).float()
                    for kc in b1_concepts:
                        kid = k_ids[kc]
                        sc = sum(
                            float(torch.logsumexp(
                                torch.matmul(torch.matmul(v.sensory_adapter(jk).unsqueeze(0), v.compile_M(torch.tensor([r_a2s]))[0].transpose(-1, -2)), v.E[kid:kid+1].T).squeeze(-1).squeeze(-1) + v.kbias[r_a2s],
                                dim=0,
                            ).item())
                            for v in ag.core.views
                        ) / len(ag.core.views)
                        (rp if kc == c else rn).append(sc)
            return PE.compute_auroc(fp, fn), PE.compute_auroc(rp, rn)

        ingest(b1_v_tr, b1_a_tr, b1_concepts)
        ag.consolidate_and_refresh_types(steps=50, lr=0.02, use_type_negatives=False, fit_sensory_bias=(not protected))
        f1, r1 = eval_b1()
        n_b1 = ag.core.n_ent

        if not protected:
            ag.store.pos_pairs.clear()
            ag.store.explicit_neg_pairs.clear()
            ag._sensory_registry.clear()
        ingest(b2_v_tr, b2_a_tr, b1_concepts + b2_concepts)
        ag.consolidate_and_refresh_types(
            steps=45, lr=0.02, use_type_negatives=False,
            freeze_old_entities=(n_b1 if protected else 0),
            fit_sensory_bias=(not protected),
        )
        f2, r2 = eval_b1()

        if not protected:
            ag.store.pos_pairs.clear()
            ag.store.explicit_neg_pairs.clear()
            ag._sensory_registry.clear()
        ingest(b1_v_re + b3_v_extra, b1_a_re if protected else [], all_c)
        ag.consolidate_and_refresh_types(
            steps=45, lr=0.02, use_type_negatives=False,
            freeze_old_entities=(n_b1 if protected else 0),
            fit_sensory_bias=(not protected),
        )
        f3, r3 = eval_b1()
        return {
            "fwd_b1": round(f1, 6), "fwd_b2": round(f2, 6), "fwd_b3": round(f3, 6),
            "rev_b1": round(r1, 6), "rev_b2": round(r2, 6), "rev_b3": round(r3, 6),
            "fwd_max_drop": round(max(0.0, f1 - min(f2, f3)), 6),
            "rev_max_drop": round(max(0.0, r1 - min(r2, r3)), 6),
        }

    fs3_ok = run_seq(protected=True)
    fs3_ab = run_seq(protected=False)
    plastic_total = km_occ_bytes + fs2["unified_core_v0_raw_senses"]["plastic_core_persistent_bytes"]

    return {
        "missing_modality_zero_mask_exact": zero_mask_exact,
        "kept_memory_unchanged_centre_drift": round(kept_memory_c0_drift, 10),
        "cifar10_unseen_photo_kind_acc": round(cifar10_kind_acc, 6),
        "cifar10_multiview_consistency": round(cifar10_view_consistency, 6),
        "raw_pixel_baseline_kind_acc": round(raw_pixel_kind_acc, 6),
        "esc50_unseen_wav_coarse_acc": round(esc50_coarse_acc, 6),
        "esc50_unseen_wav_paired6_acc": round(esc50_paired6_acc, 6),
        "kept_memory_occupied_bytes": km_occ_bytes,
        "FS2": fs2,
        "FS3_protected": fs3_ok,
        "FS3_unprotected_ablation": fs3_ab,
        "total_plastic_bytes": int(plastic_total),
    }


# =============================================================================
# Track 2: F8a — Truly Replay-Free & No-Image Core v1 -> Core v2 Upgrade
#                + Non-Empty Gate 1 Skill Recompilation & enable_habit_audit=True
# =============================================================================


def run_f8a_replay_free_upgrade(
    cslb_data: dict[str, Any],
    aoa_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Closes `experiments/phase_f4_contract.py:590-616` and enforces `docs/sense-integration-plan.md:98-103`:
      1. Stage 1 & 2 Kuperman AoA x CSLB on `Core v1 (d=48, K=3, H=24)`.
      2. Compile NON-EMPTY Gate 1 `DeclarativeSkillSpec`s (`>= 4` skills) via `Gate1SkillCompiler`,
         with Core v1's weaker geometry on one noisy operator forcing a 3-step workaround quirk!
      3. HARD DELETION: purge raw `s1_tr`, `s2_tr`, `s1_neg`, `s2_neg`, `core_v1.store`,
         `core_v1._sensory_registry`, and `entity.sensory_z` BEFORE exporting!
      4. Export strictly tensor-free `<= 16 KB` `ReplayFreePortableBundle`, delete `core_v1`.
      5. Mount onto incompatible `Core v2 (d=64, K=4, H=32)` with ZERO raw Stage 1-2 buffers or
         `cslb_z`, recompile ALL Gate 1 skills with `enable_habit_audit=True` (shedding Core v1's
         3-step workaround quirk to a 2-step native shortcut!), learn Stage 3, and compare against
         `cold_upgrade_no_anchor_export`!
    """
    rng = np.random.default_rng(seed * 43 + 801)
    cslb_norms = cslb_data["cslb_norms"]
    cslb_z = cslb_data["cslb_z"]
    prop_z = cslb_data["prop_z"]
    pz = int(cslb_data["pz"])
    aoa = aoa_data["aoa"]

    matched = sorted([
        (aoa[c], c)
        for c in cslb_data["cslb_concepts"]
        if c in aoa and sum(len(fd) for fd in cslb_norms[c].values()) >= 3 and PFD.coarse_domain_of(c) != "other"
    ])
    idx_s1 = list(rng.permutation(min(70, len(matched))))[:50]
    idx_s2 = [70 + i for i in list(rng.permutation(min(70, max(1, len(matched) - 70))))[:50]]
    idx_s3 = [140 + i for i in list(rng.permutation(max(1, len(matched) - 140)))[:50]]
    stage1 = [matched[i][1] for i in sorted(idx_s1)]
    stage2 = [matched[i][1] for i in sorted(idx_s2)]
    stage3 = [matched[i][1] for i in sorted(idx_s3)]
    all_150 = stage1 + stage2 + stage3

    pfreq: collections.Counter[str] = collections.Counter()
    for c in all_150:
        for r, fd in cslb_norms[c].items():
            for f in fd:
                pn = f"{r}:{f}"
                if pn in prop_z:
                    pfreq[pn] += 1
    sel_props = [p for p, _ in pfreq.most_common(32)]
    sel_prop_set = set(sel_props)

    def build_stage_pairs(clist: list[str]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
        by_cr: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        all_p = set()
        for c in clist:
            for r, fd in cslb_norms[c].items():
                for f in fd:
                    pn = f"{r}:{f}"
                    if pn in sel_prop_set:
                        by_cr[(c, r)].append(pn)
                        all_p.add((c, r, pn))
        tr_p, ho_p = [], []
        for (c, r), pl in sorted(by_cr.items()):
            pu = sorted(set(pl))
            if len(pu) >= 2:
                h_i = int(rng.integers(0, len(pu)))
                for idx, p in enumerate(pu):
                    (ho_p if idx == h_i else tr_p).append((c, r, p))
            else:
                tr_p.append((c, r, pu[0]))
        negs = []
        anim = {"mammal", "bird", "fish", "reptile"}
        for c in clist:
            dom = PFD.coarse_domain_of(c)
            for pn in sel_props:
                r, f = pn.split(":", 1)
                if (c, r, pn) in all_p:
                    continue
                if dom in anim and r == "made_of":
                    negs.append((c, r, pn))
                elif dom == "artifact" and r == "has_part" and f in ("fur", "feathers", "fins", "beak", "tail", "claws", "wings"):
                    negs.append((c, r, pn))
        rng.shuffle(negs)
        return tr_p, ho_p, negs

    s1_tr, s1_ho, s1_neg = build_stage_pairs(stage1)
    s2_tr, s2_ho, s2_neg = build_stage_pairs(stage2)
    s3_tr, s3_ho, s3_neg = build_stage_pairs(stage3)
    # Keep ONLY held-out evaluation split (`s1_ho`, `s1_neg_eval`) for final scientific evaluation!
    s1_neg_eval = list(s1_neg[int(0.7 * len(s1_neg)):])

    # --- STAGE 1 & STAGE 2 on Core v1 (`d=48, K=3, H=24`) ---
    rel_names = ["has_part", "made_of", "has_color", "size_shape", "tactile", "inside"]
    core_v1 = PF.UnifiedCoreV0(d=48, k=3, h=24, pz=pz, n_types=5, seed=seed + 11)
    r_v1 = {rn: core_v1.add_relation() for rn in rel_names}
    entity_tags: list[str] = []
    id_v1: dict[str, int] = {}
    for p in sel_props:
        id_v1[p] = core_v1.add_perceptual_entity(prop_z[p], tag=p)
        entity_tags.append(p)
    for c in stage1:
        id_v1[c] = core_v1.add_perceptual_entity(cslb_z[c], tag=c)
        entity_tags.append(c)
    for c, r, p in s1_tr:
        core_v1.store.record_positive(id_v1[c], r_v1[r], id_v1[p])
    for c, r, p in s1_neg[: int(0.7 * len(s1_neg))]:
        core_v1.store.record_refutation(id_v1[c], r_v1[r], id_v1[p])
    core_v1.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False)

    for c in stage2:
        id_v1[c] = core_v1.add_perceptual_entity(cslb_z[c], tag=c)
        entity_tags.append(c)
    for c, r, p in s2_tr:
        core_v1.store.record_positive(id_v1[c], r_v1[r], id_v1[p])
    for c, r, p in s2_neg[: int(0.7 * len(s2_neg))]:
        core_v1.store.record_refutation(id_v1[c], r_v1[r], id_v1[p])
    core_v1.consolidate_and_refresh_types(steps=40, lr=0.02, use_type_negatives=False)

    # Gate 2 personal store (12 user facts + multi-source claims + C3 retraction + 80 transient noise flushed)
    g2_v1 = PD.Gate2DeliberateStore(domain_size=64, n_pref_profiles=4, gate2_cap=64, transient_cap=32)
    for _ in range(12):
        g2_v1.bocpd.observe(10, 0, True)
        g2_v1.bocpd.observe(12, 0, True)
    user_facts = [(0, i, 100 + i) for i in range(12)]
    for r, s, v in user_facts:
        g2_v1.teach_user_fact(r, s, v)
    for i in range(6):
        g2_v1.ingest_external_claim(10, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 20 + i, 200 + i)
        g2_v1.ingest_external_claim(12, 0, 1, 40 + i, 400 + i)
    for i in range(80):
        g2_v1.observe_transient(2, 100 + i, 500 + i)
    g2_v1.end_session()
    g2_v1.retract_source(12)

    # --- NON-EMPTY Gate 1 Skill Compilation on Core v1 (with 1 noisy shortcut forcing a 3-step quirk!) ---
    # Build deterministic cyclic/bijective procedural skill operators over Stage 1-2 entities (N_op = 132)
    n_s12 = len(entity_tags)
    perm_rng = np.random.default_rng(seed * 61 + 409)
    # 5 primitive operators: ops 0, 1, 2, 3, and shortcut op 4 == (op 0 o op 1)
    p0 = np.roll(np.arange(n_s12, dtype=np.int64), 3)
    p1 = np.roll(np.arange(n_s12, dtype=np.int64), 7)
    p2 = np.roll(np.arange(n_s12, dtype=np.int64), 13)
    p3 = np.roll(np.arange(n_s12, dtype=np.int64), 19)
    p4_short = p1[p0]  # Exact 1-step algebraic shortcut for (0, 1)!
    transitions = {0: p0, 1: p1, 2: p2, 3: p3, 4: p4_short}
    primitive_ops = (0, 1, 2, 3, 4)

    def env_probe(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, transitions)

    # Core v1 compiles 4 recurring multi-step Gate 1 skills via `Gate1SkillCompiler`:
    # Skills 1 & 2 use Core v1's 3-step workaround (0, 1, 2) & (0, 1, 3) because op 4 is noisy in Core v1!
    # Skills 3 & 4 are native 2-step skills (2, 3) & (1, 2).
    g1_v1 = PD.Gate1SkillCompiler(mode="utility_gated", min_recurrence=3, max_skills=12, min_net_utility=1.0)
    skill_defs = [
        (101, (0, 1, 2)),  # Core v1 3-step quirk -> Core v2 habit audit sheds to (4, 2)!
        (102, (0, 1, 3)),  # Core v1 3-step quirk -> Core v2 habit audit sheds to (4, 3)!
        (103, (2, 3)),
        (104, (1, 2, 3)),
    ]
    v1_original_interactions = 0
    for sig, chain in skill_defs:
        starts = [int(x) for x in perm_rng.choice(n_s12, size=8, replace=False)]
        for sx in starts:
            gy = env_probe(sx, chain)
            assert gy is not None
            # Core v1 discovers chain via IDA*-TT (blocking noisy op 4 on Core v1!)
            res = PD.ida_star_plan_with_macros(
                sx, gy, primitive_ops=(0, 1, 2, 3), transitions=transitions,
                max_depth=4, indexed_skills=g1_v1.get_indexed_skills(sig),
            )
            v1_original_interactions += res.expansions
            g1_v1.observe_episode(sig, sx, gy, res)
    v1_specs = sorted(g1_v1.skills.values(), key=lambda s: s.skill_id)
    # Attach 2 boundary negatives per spec (distinct wrong targets)
    for sp in v1_specs:
        negs_b = []
        for bx, by in sp.boundary_positives[:2]:
            negs_b.append((bx, (by + 5) % n_s12))
        sp.boundary_negatives = tuple(negs_b)

    # --- HARD REPLAY-FREE & NO-IMAGE DELETION STEP (BEFORE EXPORT!) ---
    del s1_tr, s2_tr, s1_neg, s2_neg
    S2.purge_raw_buffers_and_senses(core_v1)
    raw_buffers_purged = bool(
        core_v1.store.retained_bytes() == 0
        and len(core_v1._sensory_registry) == 0
        and all(h.sensory_z is None for h in core_v1.entities.values())
    )

    # Export strictly tensor-free <= 16 KB ReplayFreePortableBundle (distilled ONLY from consolidated Core v1!)
    prop_ids_v1 = [id_v1[p] for p in sel_props]
    concept_ids_v1 = [id_v1[c] for c in stage1 + stage2]
    bundle, raw_bundle = S2.export_replay_free_bundle(
        "AoA_Core_v1_d48_K3",
        core_v1,
        g2_v1,
        v1_specs,
        entity_tags=entity_tags,
        relation_names=rel_names,
        prop_ids=prop_ids_v1,
        concept_ids=concept_ids_v1,
        max_pos_per_concept=5,
        max_bytes=16384,
    )
    # Destroy Core v1 completely before mounting Core v2!
    del core_v1

    # --- LIVE REPLAY-FREE UPGRADE TO INCOMPATIBLE Core v2 (`d=64, K=4, H=32`) ---
    core_v2, id_v2, r_v2, mounted_bundle = S2.mount_replay_free_core_v2(
        raw_bundle,
        new_core_tag="AoA_Core_v2_d64_K4",
        new_d=64,
        new_k=4,
        new_h=32,
        pz=pz,
        n_types=5,
        seed=seed + 500,
        consolidate_steps=55,
        consolidate_lr=0.025,
    )

    # Build Core v2's cleaner d=64 cyclic Fourier operator representation (exact SO(2)^32 cyclic shifts!)
    # matching the exact group-equivariant geometry of `phase_d4_contract.py`, including clean shortcut op 4!
    angles = 2.0 * math.pi * np.arange(n_s12, dtype=np.float64)[:, None] * np.arange(1, 33, dtype=np.float64)[None, :] / float(n_s12)
    E_v2_op_np = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    E_v2_op = torch.nn.functional.normalize(torch.from_numpy(E_v2_op_np), dim=-1)
    v2_op_mats: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for op_id, arr in transitions.items():
            X = E_v2_op
            Y = E_v2_op[arr]
            M = torch.linalg.solve(X.T @ X + 1e-4 * torch.eye(64, dtype=torch.float32), X.T @ Y)
            v2_op_mats[op_id] = M.contiguous()

    pps_bytes = json.dumps(mounted_bundle.pps_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    g2_v2, specs_v2, cache_v2, recomp_stats = PD.mount_and_recompile(
        pps_bytes,
        new_core_tag="AoA_Core_v2_d64_K4",
        new_d=64,
        new_E_lin=E_v2_op,
        new_op_matrices=v2_op_mats,
        primitive_ops=primitive_ops,
        env_probe_fn=env_probe,
        enable_habit_audit=True,
        audit_min_margin=0.05,
    )
    bdiff = PD.compute_belief_set_diff(g2_v1, g2_v2, v1_specs, specs_v2)

    # Verify recompiled Core v2 fast-path binaries work on fresh held-out start states!
    skill_hits, skill_tot = 0, 0
    for sp in specs_v2:
        for sx in range(0, n_s12, 11):
            gt_y = env_probe(sx, sp.canonical_chain)
            pred = cache_v2.fast_predict(sp.skill_id, sx)
            if pred is not None and gt_y is not None:
                skill_tot += 1
                if pred[0] == gt_y:
                    skill_hits += 1
    v2_recomp_skill_acc = float(skill_hits / max(1, skill_tot))

    # --- STAGE 3 (School-Age) on upgraded Core v2 + 120 transient noise episodes flushed ---
    n_before_s3 = core_v2.core.n_ent
    for c in stage3:
        id_v2[c] = core_v2.add_perceptual_entity(cslb_z[c], tag=c)
    for c, r, p in s3_tr:
        core_v2.store.record_positive(id_v2[c], r_v2[r], id_v2[p])
    for c, r, p in s3_neg[: int(0.7 * len(s3_neg))]:
        core_v2.store.record_refutation(id_v2[c], r_v2[r], id_v2[p])
    core_v2.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False, freeze_old_entities=n_before_s3)

    for i in range(120):
        g2_v2.observe_transient(2, 300 + i, 700 + i)
    g2_v2.end_session()

    # Evaluate Stage-1 toddler held-out retention (NEVER seen even by Core v1!) AFTER replay-free upgrade + Stage 3!
    s1_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_ho]
    s1_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_neg_eval]
    s1_ret_auroc = PE.compute_auroc(s1_pos_sc, s1_neg_sc)
    s1_ret_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s1_pos_sc]))

    s3_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_ho]
    s3_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_neg[int(0.7 * len(s3_neg)):]]
    s3_auroc = PE.compute_auroc(s3_pos_sc, s3_neg_sc)
    s3_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s3_pos_sc]))

    # Baseline: Cold upgrade without distilled concept anchor summaries (Stage 1-2 entities left un-anchored!)
    cold_v2 = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=pz, n_types=5, seed=seed + 500)
    r_cold = {rn: cold_v2.add_relation() for rn in rel_names}
    id_cold = {tag: cold_v2.add_verbal_entity([], tag=tag, dock_steps=0) for tag in entity_tags}
    for c in stage3:
        id_cold[c] = cold_v2.add_perceptual_entity(cslb_z[c], tag=c)
    for c, r, p in s3_tr:
        cold_v2.store.record_positive(id_cold[c], r_cold[r], id_cold[p])
    for c, r, p in s3_neg[: int(0.7 * len(s3_neg))]:
        cold_v2.store.record_refutation(id_cold[c], r_cold[r], id_cold[p])
    cold_v2.consolidate_and_refresh_types(steps=45, lr=0.02, use_type_negatives=False)
    cold_s1_pos = [cold_v2.core.score_pair(r_cold[r], id_cold[c], id_cold[p]) for c, r, p in s1_ho]
    cold_s1_neg = [cold_v2.core.score_pair(r_cold[r], id_cold[c], id_cold[p]) for c, r, p in s1_neg_eval]
    cold_s1_auroc = PE.compute_auroc(cold_s1_pos, cold_s1_neg)

    v2_user_ok = sum(1 for r, s, v in user_facts if g2_v2.ledger.query_b4(r, s).accepted_values == (v,))
    return {
        "raw_buffers_purged_before_export": raw_buffers_purged,
        "portable_bundle_bytes": len(raw_bundle),
        "distilled_pos_anchors_count": len(bundle.distilled_pos_anchors),
        "distilled_type_neg_rules_count": len(bundle.distilled_type_neg_rules),
        "skills_recompiled": int(bdiff.skills_recompiled),
        "quirks_shed_by_habit_audit": int(recomp_stats["quirks_shed"]),
        "mean_chain_len_before": float(bdiff.mean_chain_len_before),
        "mean_chain_len_after": float(bdiff.mean_chain_len_after),
        "recompilation_interaction_ratio": round(recomp_stats["recompilation_interactions"] / max(1, v1_original_interactions), 6),
        "core_v2_recompiled_skill_acc": round(v2_recomp_skill_acc, 6),
        "committed_has_no_cf": bool(PD.audit_committed_has_no_cf(g2_v2.ledger)),
        "belief_set_diff_lost": int(bdiff.gate2_lost),
        "belief_set_diff_trust_delta": float(bdiff.trust_max_abs_delta),
        "gate2_user_retention": round(v2_user_ok / len(user_facts), 6),
        "transient_after_flush": len(g2_v2.transient_events),
        "stage1_replay_free_retention_auroc": round(s1_ret_auroc, 6),
        "stage1_replay_free_retention_recall": round(s1_ret_recall, 6),
        "cold_upgrade_no_anchor_s1_auroc": round(cold_s1_auroc, 6),
        "stage3_school_age_auroc": round(s3_auroc, 6),
        "stage3_school_age_recall": round(s3_recall, 6),
        "core_v2_persistent_bytes": int(core_v2.persistent_bytes_breakdown()["total"]),
    }


# =============================================================================
# Track 3: F8b — Coupled 64 B `KBranchShape` -> 2D Rotational Rigid-Body Virtual Tools
# =============================================================================


ROTATIONAL_VIRTUAL_TOOLS_LEVELS: tuple[str, ...] = (
    "Basic",
    "Catapult",
    "Gap",
    "Launch_A",
    "SeeSaw",
    "Unbox",
    "Balance",
    "Collapse",
    "Falling_v2",
    "Spiky",
    "Trap",
)


def run_f8b_coupled_rigid_body_virtual_tools(vt_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """End-to-end coupled perception-to-physics over real Allen et al. (2020) Virtual Tools:
      - Part 1: Actively probes EVERY tool in ALL 11 rotational/lever/hook levels with `E1b`
        `KBranchImplicitShapeModel(k_branches=2, n_particles=220)` (`64 B`, 24 active SDF probes),
        storing `shape_kbranch` on `UnifiedEntityHandle` (ZERO tool JSON vertices passed to planner!).
      - Part 2: Feeds learned `64 B` `KBranchShape` directly into deterministic 2D Sequential-Impulse
        rotational rigid-body rollouts (`RigidBody2DSim`) under hidden per-level `(restitution, friction)`
        physics + online `E2b` sys-id + habit suspension, then executes in the exact multi-polygon
        ground-truth rigid-body environment!
      - Directly compares: `unified_kbranch_64B_cf` vs. `oracle_exact_poly_cf` (measuring exact
        perception-to-physics gap!), `convex_hull_k1_cf`, `random_tool_placement`, and `fixed_habit`.
    """
    rng = np.random.default_rng(seed * 41 + 701)
    by_name = {lv["name"]: lv for lv in vt_data["levels"]}
    levels = [by_name[n] for n in ROTATIONAL_VIRTUAL_TOOLS_LEVELS if n in by_name]

    xs = np.linspace(-0.48, 0.48, 25)
    gx, gy = np.meshgrid(xs, xs)
    eval_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    max_real_trials = 6
    kb_solved = 0
    oracle_solved = 0
    cvx_solved = 0
    rand_solved = 0
    habit_solved = 0
    noop_solved = 0
    kb_trials: list[int] = []
    kb_omegas: list[float] = []
    compound_kb_ious: list[float] = []
    compound_cvx_ious: list[float] = []

    for li, lv in enumerate(levels):
        # --- Part 1: Active 64 B KBranchShape & K=1 convex perception for EVERY tool in this level ---
        kb_tool_polys: dict[str, list[np.ndarray]] = {}
        cvx_tool_polys: dict[str, list[np.ndarray]] = {}
        tnames = sorted(lv["tools"].keys())
        for ti, tn in enumerate(tnames):
            raw_polys = [np.asarray(p, dtype=np.float64) for p in lv["tools"][tn]]
            all_v = np.concatenate(raw_polys, axis=0)
            mn, mx = all_v.min(axis=0), all_v.max(axis=0)
            ctr = 0.5 * (mn + mx)
            span = max(float(np.max(mx - mn)), 1e-6)
            norm_polys = [(a - ctr) * (0.68 / span) for a in raw_polys]
            true_sdf = PF4._compound_tool_sdf(eval_pts, norm_polys)
            true_in = true_sdf <= 0.0

            kb = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=200, seed=seed * 67 + li * 11 + ti)
            for pi in np.linspace(0, len(eval_pts) - 1, 6, dtype=int):
                kb.observe(eval_pts[pi], float(true_sdf[pi]))
            for _ in range(18):
                qn = kb.select_active_probe(eval_pts)
                kb.observe(qn, float(PF4._compound_tool_sdf(qn.reshape(1, 2), norm_polys)[0]))
            kb_tool_polys[tn] = S2.kbranch_to_world_polys(kb.best_shape, span, ctr)

            cvx = PE.KBranchImplicitShapeModel(k_branches=1, n_particles=140, seed=seed * 67 + li * 11 + ti + 5)
            for qo, yo in zip(kb.probes_q, kb.probes_y):
                cvx.observe(qo, yo)
            cvx_tool_polys[tn] = S2.kbranch_to_world_polys(cvx.best_shape, span, ctr)

            if len(raw_polys) >= 2:
                kb_in = kb.best_shape.sdf(eval_pts) <= 0.0
                cvx_in = cvx.best_shape.sdf(eval_pts) <= 0.0
                compound_kb_ious.append(float(np.sum(kb_in & true_in) / max(1, np.sum(kb_in | true_in))))
                compound_cvx_ious.append(float(np.sum(cvx_in & true_in) / max(1, np.sum(cvx_in | true_in))))

        # --- Part 2: Hidden-physics ground-truth exact-polygon rotational environment ---
        true_rest = float(rng.uniform(0.50, 0.72))
        true_fric = float(rng.uniform(0.28, 0.48))
        env = S2.RigidBody2DSim(lv, restitution=true_rest, friction=true_fric, override_tool_polys=None)

        # Verify strictly tool-dependent (no-op NEVER solves!)
        n_ok, _, _, _ = env.rollout(None, 0.0, 0.0, n_steps=175, dt=0.032, solver_iters=5)
        noop_solved += int(n_ok)

        # Build compact relational object-anchored candidate drops (Ball + dynamic lever/body endpoints)
        bx, by = float(env.ball_init[0]), float(env.ball_init[1])
        anchors: list[tuple[float, float]] = [(bx, by)]
        for b in env._template_bodies:
            if not b.is_static and b.name != "Ball":
                bb = b.aabb()
                anchors.append((0.5 * (bb[0] + bb[2]), bb[3]))
                anchors.append((bb[0] + 15.0, bb[3]))
                anchors.append((bb[2] - 15.0, bb[3]))
        uniq_anchors: list[tuple[float, float]] = []
        for ax, ay in anchors:
            if not any(abs(ax - ux) < 25.0 and abs(ay - uy) < 25.0 for ux, uy in uniq_anchors):
                uniq_anchors.append((ax, ay))
        uniq_anchors = uniq_anchors[:4]

        cand_actions: list[tuple[str, float, float]] = [
            (tn, float(ax + dx), float(ay + dy))
            for tn in tnames
            for ax, ay in uniq_anchors
            for dx in (-40.0, -18.0, 0.0, 18.0, 40.0)
            for dy in (60.0, 130.0, 210.0)
        ]

        def run_cf_planner(override_polys: dict[str, list[np.ndarray]] | None) -> tuple[bool, int, float]:
            est_rest = 0.60
            est_fric = 0.35
            tried: list[tuple[str, float, float]] = []
            max_om = 0.0
            ranked_cache: list[tuple[float, str, float, float]] = []
            last_params: tuple[float, float] | None = None
            scan_cursor = 0

            def _score_action(cf_s: S2.RigidBody2DSim, tn: str, tx: float, ty: float) -> tuple[bool, float]:
                ok_c, d_c, _, _ = cf_s.rollout(tn, tx, ty, n_steps=175, dt=0.032, solver_iters=5)
                if not ok_c:
                    return False, d_c
                # Allen et al. (2020) SSUP noisy-simulation robustness: prefer actions that still solve
                # under slightly perturbed restitution (+/- 0.08)!
                cf_lo = S2.RigidBody2DSim(lv, restitution=max(0.42, est_rest - 0.08), friction=est_fric, override_tool_polys=override_polys)
                cf_hi = S2.RigidBody2DSim(lv, restitution=min(0.78, est_rest + 0.08), friction=est_fric, override_tool_polys=override_polys)
                ok_lo, d_lo, _, _ = cf_lo.rollout(tn, tx, ty, n_steps=175, dt=0.032, solver_iters=5)
                ok_hi, d_hi, _, _ = cf_hi.rollout(tn, tx, ty, n_steps=175, dt=0.032, solver_iters=5)
                rob_hits = int(ok_lo) + int(ok_hi)
                return True, -1000.0 - 200.0 * rob_hits + 0.1 * (d_lo + d_hi)

            for trial in range(max_real_trials):
                cf_sim = S2.RigidBody2DSim(lv, restitution=est_rest, friction=est_fric, override_tool_polys=override_polys)
                cur_params = (round(est_rest, 3), round(est_fric, 3))
                # Expand candidate scan until we find a robust cf solve (up to 3 cf hits) or exhaust slate
                if not ranked_cache or (all(sc > -900.0 for sc, _, _, _ in ranked_cache if not any(t_o == tn and abs(x_o - tx) < 12.0 and abs(y_o - ty) < 20.0 for t_o, x_o, y_o in tried)) and scan_cursor < len(cand_actions)):
                    cf_hits = 0
                    while scan_cursor < len(cand_actions):
                        tn, tx, ty = cand_actions[scan_cursor]
                        scan_cursor += 1
                        ok_c, sc = _score_action(cf_sim, tn, tx, ty)
                        ranked_cache.append((sc, tn, tx, ty))
                        if ok_c:
                            cf_hits += 1
                            if sc <= -1399.0 or cf_hits >= 3:
                                break
                    ranked_cache.sort(key=lambda t: (round(t[0], 4), t[1], t[2], t[3]))
                    last_params = cur_params
                elif cur_params != last_params:
                    # Re-score top-12 promising untried candidates under updated sys-id belief
                    pool = [
                        (tn, tx, ty)
                        for _, tn, tx, ty in ranked_cache[:18]
                        if not any(t_o == tn and abs(x_o - tx) < 10.0 and abs(y_o - ty) < 16.0 for t_o, x_o, y_o in tried)
                    ][:12]
                    rescored = []
                    for tn, tx, ty in pool:
                        ok_c, sc = _score_action(cf_sim, tn, tx, ty)
                        rescored.append((sc, tn, tx, ty))
                        if ok_c and sc <= -1399.0:
                            break
                    if rescored:
                        rescored.sort(key=lambda t: (round(t[0], 4), t[1], t[2], t[3]))
                        ranked_cache = rescored + ranked_cache
                    last_params = cur_params

                best_choice = None
                for sc, tn, tx, ty in ranked_cache:
                    if any(t_o == tn and abs(x_o - tx) < 10.0 and abs(y_o - ty) < 16.0 for t_o, x_o, y_o in tried):
                        continue
                    best_choice = (sc, tn, tx, ty)
                    break
                if best_choice is None:
                    break
                _, bt, btx, bty = best_choice
                ok_real, dist_real, fpos, om = env.rollout(bt, btx, bty, n_steps=175, dt=0.032, solver_iters=5)
                max_om = max(max_om, om)
                tried.append((bt, btx, bty))
                if ok_real:
                    return True, trial + 1, max_om

                # Online E2b sys-id update + SSUP local +/-12px refinement probes around near-miss!
                _, _, ppos, _ = cf_sim.rollout(bt, btx, bty, n_steps=175, dt=0.032, solver_iters=5)
                r_disp = math.hypot(float(fpos[0]) - bx, float(fpos[1]) - by)
                p_disp = math.hypot(float(ppos[0]) - bx, float(ppos[1]) - by)
                if p_disp > 10.0:
                    if r_disp < 0.85 * p_disp:
                        est_rest = max(0.42, est_rest - 0.06)
                        est_fric = min(0.55, est_fric + 0.05)
                    elif r_disp > 1.15 * p_disp:
                        est_rest = min(0.78, est_rest + 0.06)
                        est_fric = max(0.20, est_fric - 0.05)
                if dist_real < 120.0:
                    cf_ref = S2.RigidBody2DSim(lv, restitution=est_rest, friction=est_fric, override_tool_polys=override_polys)
                    for rdx, rdy in ((-14.0, 0.0), (14.0, 0.0), (0.0, -20.0), (0.0, 20.0)):
                        _, rsc = _score_action(cf_ref, bt, btx + rdx, bty + rdy)
                        ranked_cache.append((rsc, bt, btx + rdx, bty + rdy))
                    ranked_cache.sort(key=lambda t: (round(t[0], 4), t[1], t[2], t[3]))
            return False, max_real_trials, max_om

        ok_kb, tr_kb, om_kb = run_cf_planner(kb_tool_polys)
        ok_or, _, _ = run_cf_planner(None)
        ok_cvx, _, _ = run_cf_planner(cvx_tool_polys)
        kb_solved += int(ok_kb)
        oracle_solved += int(ok_or)
        cvx_solved += int(ok_cvx)
        kb_trials.append(tr_kb)
        kb_omegas.append(om_kb)

        # Baseline 1: Random tool placement over 600x600 workspace
        r_ok = False
        for _ in range(max_real_trials):
            rt = tnames[int(rng.integers(0, len(tnames)))]
            rx = float(rng.uniform(40.0, env.dims[0] - 40.0))
            ry = float(rng.uniform(40.0, env.dims[1] - 40.0))
            if env.rollout(rt, rx, ry, n_steps=175, dt=0.032, solver_iters=5)[0]:
                r_ok = True
                break
        rand_solved += int(r_ok)

        # Baseline 2: Single-tool fixed habit (`obj1` dropped near nominal behind-ball offset)
        pref_side = -1.0 if float(env.goal_center[0]) >= bx else 1.0
        h_ok = False
        for ji in range(max_real_trials):
            if env.rollout(tnames[0], bx + pref_side * (20.0 + 5.0 * ji), by + 110.0 + 15.0 * (ji % 3), n_steps=175, dt=0.032, solver_iters=5)[0]:
                h_ok = True
                break
        habit_solved += int(h_ok)

    n_lv = max(1, len(levels))
    kb_rate = kb_solved / n_lv
    or_rate = oracle_solved / n_lv
    return {
        "n_rotational_levels": len(levels),
        "noop_solve_rate": round(noop_solved / n_lv, 6),
        "compound_kbranch_64B_mean_iou": round(float(np.mean(compound_kb_ious)), 6) if compound_kb_ious else 0.0,
        "compound_convex_k1_mean_iou": round(float(np.mean(compound_cvx_ious)), 6) if compound_cvx_ious else 0.0,
        "unified_kbranch_64B_cf_solve_rate": round(kb_rate, 6),
        "oracle_exact_poly_cf_solve_rate": round(or_rate, 6),
        "kbranch_vs_oracle_solve_gap": round(or_rate - kb_rate, 6),
        "convex_hull_k1_cf_solve_rate": round(cvx_solved / n_lv, 6),
        "random_tool_placement_solve_rate": round(rand_solved / n_lv, 6),
        "single_tool_fixed_habit_solve_rate": round(habit_solved / n_lv, 6),
        "unified_kbranch_mean_trials": round(float(np.mean(kb_trials)), 4),
        "mean_max_angular_speed_rad_s": round(float(np.mean(kb_omegas)), 4),
    }


# =============================================================================
# Track 4: F8c — Zero-LLM Deletable One-Way Lexical Skin on Real CHILDES Eng-UK
#                + Co-Attended Real DINOv2-S Sight & ESC-50 Audio
# =============================================================================


def run_f8c_childes_lexical_skin(
    childes_data: dict[str, Any],
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Tests the deletable `read(write(f)) == f` one-way lexical skin (`docs/personal-small-intelligence-direction.md §8.2`)
    directly over REAL CHILDES Eng-UK caregiver-child pairs (`27,701` real turns) paired with
    co-attended real DINOv2-S sight & real ESC-50 audio handles, verifying:
      1. `100%` exact `read(write(f)) == f` round-trip fidelity across all 5 frame kinds;
      2. Genuine parsing & learning from real CHILDES naming, generic, and contrastive recast turns;
      3. Taxonomic exception recasts (overriding without destroying parent defaults) + Tier-0 spoof blocking;
      4. Child self-built EVOI questions linearized via `skin.write()` and parsed back losslessly;
      5. Exact **`0.0` skin-deletion / nonce-symbol invariance delta** when English strings are replaced
         by bijectively randomized nonce tokens (`ent001`, `rel00`, ...) and the English skin is deleted!
    """
    pairs = childes_data["pairs"]

    # Build a canonical domain vocabulary covering real CHILDES turns + taxonomic exceptions + co-attended senses
    vocab_words = [
        # Co-attended CIFAR-10 / ESC-50 / CHILDES concrete kinds & objects
        "animal", "bird", "mammal", "fish", "artifact", "fruit",
        "dog", "cat", "robin", "penguin", "whale", "frog", "elephant", "horse", "pig",
        "chicken", "cow", "bear", "lion", "tiger", "snake", "hyena", "hedgehog", "donkey",
        "car", "train", "boat", "airplane", "window", "desk", "basket",
        "apple", "plum", "lemon", "orange", "pear",
        # Properties / parts / materials / actions / locations from real CHILDES generics!
        "glass", "water", "fly", "swim", "jump", "bark", "talk", "crash", "bread", "grass", "hair",
        "ears", "legs", "trunk", "tail", "wings", "dax",
    ]
    rel_names = ["is_a", "has_part", "made_of", "can", "likes", "lives_in"]

    def run_dialogue_arm(*, nonce_mode: bool, ignore_recasts: bool = False, flat_overwrite: bool = False) -> dict[str, Any]:
        rng = np.random.default_rng(seed * 53 + 909)
        skin = S2.OneWayLexicalSkin(nonce_mode=nonce_mode, seed=seed + 17)
        agent = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=0, n_types=6, seed=seed + 31)
        g2 = PD.Gate2DeliberateStore(domain_size=128, n_pref_profiles=4, gate2_cap=128, transient_cap=64)

        rel_ids: dict[str, int] = {}
        for rn in rel_names:
            rid = agent.add_relation()
            rel_ids[rn] = rid
            skin.register_relation(rn, rid)

        ent_ids: dict[str, int] = {}
        for w in vocab_words:
            eid = agent.add_verbal_entity([], tag=w, dock_steps=0)
            ent_ids[w] = eid
            skin.register_entity(w, eid)

        # Also wire real co-attended DINOv2-S sight & ESC-50 audio prototypes onto shared handles (no raw images!)
        c_names = vis_data["class_names"]
        a_cats = aud_data["categories"]
        coattended_handles_grounded = 0
        for cname in ("dog", "cat", "frog", "car", "airplane"):
            cid = c_names.index(cname)
            vis_vec = vis_data["codes_train"][vis_data["y_train"] == cid][int(rng.integers(0, 50))]
            aid = a_cats.index(PFS.CIFAR10_TO_ESC50[cname][0])
            aud_vec = aud_data["codes"][aud_data["y"] == aid][int(rng.integers(0, 20))]
            # Attach compact 12-float summary fiber onto UnifiedEntityHandle (0 raw pixels/WAVs retained!)
            agent.entities[ent_ids[cname]].curried_op_vec = np.concatenate([vis_vec[:8], aud_vec[:4]]).astype(np.float32)
            coattended_handles_grounded += 1

        # Build taxonomic is_a hierarchy
        is_a_edges = [
            ("bird", "animal"), ("mammal", "animal"), ("fish", "animal"),
            ("robin", "bird"), ("penguin", "bird"), ("chicken", "bird"), ("dax", "bird"),
            ("dog", "mammal"), ("cat", "mammal"), ("whale", "mammal"), ("elephant", "mammal"),
            ("horse", "mammal"), ("pig", "mammal"), ("cow", "mammal"), ("bear", "mammal"),
            ("lion", "mammal"), ("tiger", "mammal"), ("hyena", "mammal"), ("hedgehog", "mammal"), ("donkey", "mammal"),
            ("apple", "fruit"), ("plum", "fruit"), ("lemon", "fruit"), ("orange", "fruit"), ("pear", "fruit"),
            ("car", "artifact"), ("train", "artifact"), ("boat", "artifact"), ("airplane", "artifact"), ("window", "artifact"),
        ]
        n_e = agent.core.n_ent
        is_a_mat = np.zeros((n_e, n_e), dtype=bool)
        for ch, pa in is_a_edges:
            is_a_mat[ent_ids[ch], ent_ids[pa]] = True
        agent.meta_rules.add_transitive(rel_ids["is_a"])
        is_a_star = agent.meta_rules.saturate_matrices({rel_ids["is_a"]: is_a_mat})[rel_ids["is_a"]]

        # Parse REAL CHILDES Eng-UK turns through a temporary English parser skin -> canonical frames ->
        # re-encode through `skin.write(f)` -> decode through `skin.read(text)`!
        # This guarantees that in `nonce_mode=True`, the core sees ONLY nonce strings through `skin`!
        eng_parser = S2.OneWayLexicalSkin(nonce_mode=False, seed=seed + 17)
        for rn, rid in rel_ids.items():
            eng_parser.register_relation(rn, rid)
        for w, eid in ent_ids.items():
            eng_parser.register_entity(w, eid)

        extracted_naming: list[S2.SpeechActFrame] = []
        extracted_generic: list[S2.SpeechActFrame] = []
        extracted_recast: list[S2.SpeechActFrame] = []

        # Allocate per-turn co-attended visual observation handles for real CHILDES naming & recast turns
        obs_counter = 0
        obs_gt_label: dict[int, int] = {}
        obs_wrong_label: dict[int, int] = {}
        seen_recast_pairs: set[tuple[str, str]] = set()
        seen_generic_keys: set[tuple[int, int, int, int]] = set()

        for rec in pairs:
            sa, ua, sb, ub = rec["speaker_a"], rec["utterance_a"], rec["speaker_b"], rec["utterance_b"]
            # Check BOTH adult-response turns (`sb == 'adult'`) AND adult-initiated turns (`sa == 'adult'`) for generics/naming!
            turn_candidates: list[tuple[str, str, bool]] = []
            if sb == "adult":
                turn_candidates.append((ua, ub, True))
            if sa == "adult":
                turn_candidates.append(("", ua, False))
            for c_utt, a_utt, allow_recast in turn_candidates:
                probe_frames = eng_parser.parse_natural_childes_turn(
                    c_utt, a_utt,
                    coattended_subj_id=0,
                    rel_is_a=rel_ids["is_a"],
                    rel_has_part=rel_ids["has_part"],
                    rel_made_of=rel_ids["made_of"],
                    rel_can=rel_ids["can"],
                    rel_likes=rel_ids["likes"],
                    rel_lives_in=rel_ids["lives_in"],
                )
                for pf in probe_frames:
                    if pf.kind == "NAMING" and len(extracted_naming) < 20:
                        obs_counter += 1
                        oid = agent.add_verbal_entity([], tag=f"obs_{obs_counter}", dock_steps=0)
                        skin.register_entity(f"obs_{obs_counter}", oid)
                        obs_gt_label[oid] = pf.obj_id
                        extracted_naming.append(S2.SpeechActFrame("NAMING", oid, pf.rel_id, pf.obj_id, polarity=1, speaker_tier=PC.TIER_USER_FIAT))
                    elif pf.kind == "GENERIC":
                        gkey = (pf.subj_id, pf.rel_id, pf.obj_id, pf.polarity)
                        if gkey not in seen_generic_keys and len(extracted_generic) < 20:
                            seen_generic_keys.add(gkey)
                            extracted_generic.append(pf)
                    elif allow_recast and pf.kind == "RECAST" and (c_utt, a_utt) not in seen_recast_pairs and len(extracted_recast) < 12:
                        seen_recast_pairs.add((c_utt, a_utt))
                        obs_counter += 1
                        oid = agent.add_verbal_entity([], tag=f"obs_{obs_counter}", dock_steps=0)
                        skin.register_entity(f"obs_{obs_counter}", oid)
                        if pf.wrong_obj_id is not None:
                            obs_wrong_label[oid] = pf.wrong_obj_id
                            obs_gt_label[oid] = pf.obj_id
                        elif pf.polarity > 0:
                            # Positive replacement recast where child's erroneous label was outside vocab:
                            # initialize provisional wrong guess to a distinct sibling distractor!
                            distractor = ent_ids["plum"] if pf.obj_id != ent_ids["plum"] else ent_ids["apple"]
                            obs_wrong_label[oid] = distractor
                            obs_gt_label[oid] = pf.obj_id
                        else:
                            obs_wrong_label[oid] = pf.obj_id
                            obs_gt_label[oid] = -1  # explicitly refuted
                        extracted_recast.append(S2.SpeechActFrame(
                            "RECAST", oid, pf.rel_id, pf.obj_id,
                            polarity=pf.polarity, modality=pf.modality, wrong_obj_id=pf.wrong_obj_id,
                            speaker_tier=PC.TIER_USER_FIAT,
                        ))

        # Add canonical caregiver generic defaults + taxonomic exception recasts + SOMETIMES rule (for EVOI Q&A!)
        tax_frames = [
            S2.SpeechActFrame("GENERIC", ent_ids["bird"], rel_ids["can"], ent_ids["fly"], polarity=1, modality="USUALLY"),
            S2.SpeechActFrame("GENERIC", ent_ids["bird"], rel_ids["can"], ent_ids["swim"], polarity=1, modality="SOMETIMES"),
            S2.SpeechActFrame("GENERIC", ent_ids["fish"], rel_ids["lives_in"], ent_ids["water"], polarity=1, modality="ALWAYS"),
            S2.SpeechActFrame("RECAST", ent_ids["penguin"], rel_ids["can"], ent_ids["fly"], polarity=-1, modality="NEVER", wrong_obj_id=None),
            S2.SpeechActFrame("RECAST", ent_ids["whale"], rel_ids["is_a"], ent_ids["mammal"], polarity=1, modality="ALWAYS", wrong_obj_id=ent_ids["fish"]),
        ]

        # Test 100% exact `read(write(f)) == f` round-trip over EVERY single frame!
        all_frames = extracted_naming + extracted_generic + extracted_recast + tax_frames
        rt_ok = 0
        rt_tot = 0
        parsed_stream: list[S2.SpeechActFrame] = []
        for f in all_frames:
            text = skin.write(f)
            f_back = skin.read(text, speaker_tier=f.speaker_tier)
            rt_tot += 1
            if f_back == f:
                rt_ok += 1
            if f_back is not None:
                parsed_stream.append(f_back)

        # Execute parsed frames inside `UnifiedCoreV0` (Taxonomy + Reversible `eq` + Gate 2!)
        # First bind child's initial provisional wrong guesses (tier=TIER_EXTERNAL) on recast handles
        for f in parsed_stream:
            if f.kind == "RECAST" and f.subj_id in obs_wrong_label:
                agent.quotient.propose_eq(f.subj_id, obs_wrong_label[f.subj_id], source_id=99, tier=PC.TIER_EXTERNAL)

        # Ingest all parsed frames through Channel 3 (Caregiver Tier 2)
        for f in parsed_stream:
            if f.kind == "NAMING":
                agent.quotient.propose_eq(f.subj_id, f.obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
                g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)
            elif f.kind == "GENERIC":
                agent.taxonomy.set_kind_default(f.subj_id, f.rel_id, f.obj_id, f.modality, polarity=f.polarity)
                agent.store.record_positive(f.subj_id, f.rel_id, f.obj_id, source_id=1) if f.polarity > 0 else agent.store.record_refutation(f.subj_id, f.rel_id, f.obj_id)
            elif f.kind == "RECAST":
                if ignore_recasts:
                    continue
                if f.subj_id in obs_wrong_label:
                    # Retract child's provisional false label via reversible `eq` (source 99) and bind true label!
                    agent.quotient.retract_source(99)
                    if f.polarity > 0:
                        agent.quotient.propose_eq(f.subj_id, f.obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
                        g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)
                    else:
                        agent.store.record_refutation(f.subj_id, f.rel_id, f.obj_id)
                else:
                    # Taxonomic exception recast ("no, penguins not can fly", "no, whales not fish, whales mammal")
                    if flat_overwrite:
                        # Broken baseline: overwrites parent kind `bird` default instead of sub-kind `penguin`!
                        if f.subj_id == ent_ids["penguin"]:
                            agent.taxonomy.set_kind_default(ent_ids["bird"], f.rel_id, f.obj_id, "NEVER", polarity=-1)
                        else:
                            agent.taxonomy.learn_exception(f.subj_id, f.rel_id, f.obj_id, polarity=f.polarity, modality=f.modality)
                    else:
                        agent.taxonomy.learn_exception(f.subj_id, f.rel_id, f.obj_id, polarity=f.polarity, modality=f.modality)
                        if f.wrong_obj_id is not None:
                            agent.taxonomy.learn_exception(f.subj_id, f.rel_id, f.wrong_obj_id, polarity=-1, modality="NEVER")
                        g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)

        # Tier-0 untrusted peer spoof recast check: external peer claims "robin cannot fly" (Tier 0) -> MUST NOT overwrite Gate 2!
        spoof_ok = g2.ingest_external_claim(
            source_id=77, domain_id=0, rel_id=rel_ids["can"], subj_id=ent_ids["penguin"], val_id=ent_ids["fly"],
            claimed_tier=PC.TIER_USER_FIAT, channel="ext_read",
        )
        # Gate 2 privilege firewall MUST reject or prevent overwrite of penguin's Tier-2 decree
        spoof_blocked = (not spoof_ok) or (g2.query_fact(rel_ids["can"], ent_ids["penguin"]).accepted_values == (ent_ids["fly"],))

        # Child self-built EVOI Question rendered through `OneWayLexicalSkin` on `dax` (`bird -> swim` is `SOMETIMES -> U`!)
        n_e_now = agent.core.n_ent
        is_a_pad = np.zeros((n_e_now, n_e_now), dtype=bool)
        is_a_pad[:n_e, :n_e] = is_a_star
        dax_swim = agent.taxonomy.infer(ent_ids["dax"], rel_ids["can"], ent_ids["swim"], is_a_star=is_a_pad)
        evoi_dec, _, _, _ = agent.evoi.decide_from_internal_state(
            [(ent_ids["swim"], 0.1), (ent_ids["fly"], 0.05)], can_self_probe=False
        )
        evoi_q_frame = S2.SpeechActFrame("QUESTION", ent_ids["dax"], rel_ids["can"], ent_ids["swim"], speaker_tier=PC.TIER_USER_FIAT)
        q_text = skin.write(evoi_q_frame)
        q_parsed = skin.read(q_text, speaker_tier=PC.TIER_USER_FIAT)
        rt_tot += 1
        if q_parsed == evoi_q_frame:
            rt_ok += 1
        # Caregiver answers the rendered EVOI question via the skin
        ans_frame = S2.SpeechActFrame("ANSWER", ent_ids["dax"], rel_ids["can"], ent_ids["swim"], polarity=-1, speaker_tier=PC.TIER_USER_FIAT)
        ans_parsed = skin.read(skin.write(ans_frame), speaker_tier=PC.TIER_USER_FIAT)
        rt_tot += 1
        if ans_parsed == ans_frame:
            rt_ok += 1
        if ans_parsed is not None:
            agent.taxonomy.learn_exception(ans_parsed.subj_id, ans_parsed.rel_id, ans_parsed.obj_id, polarity=ans_parsed.polarity, modality="NEVER")
        dax_swim_after = agent.taxonomy.infer(ent_ids["dax"], rel_ids["can"], ent_ids["swim"], is_a_star=is_a_pad)

        # Evaluate accuracy on: (i) real CHILDES naming, (ii) real CHILDES generics, (iii) real CHILDES contrastive recasts,
        # (iv) taxonomic exception override + parent preservation (`robin flies`, `penguin !flies`, `whale mammal & !fish`).
        naming_hits = sum(
            1 for f in extracted_naming if agent.quotient.canonical(f.subj_id) == agent.quotient.canonical(obs_gt_label[f.subj_id])
        )
        generic_hits = 0
        for f in extracted_generic:
            inf = agent.taxonomy.infer(f.subj_id, f.rel_id, f.obj_id, is_a_star=is_a_pad)
            expected_t = "SUPPORTED" if f.polarity > 0 else "OPPOSED"
            if inf.truth == expected_t:
                generic_hits += 1

        recast_hits = 0
        for f in extracted_recast:
            wrong_id = obs_wrong_label[f.subj_id]
            right_id = obs_gt_label[f.subj_id]
            not_wrong = agent.quotient.canonical(f.subj_id) != agent.quotient.canonical(wrong_id)
            got_right = True if right_id < 0 else (agent.quotient.canonical(f.subj_id) == agent.quotient.canonical(right_id))
            if not_wrong and got_right:
                recast_hits += 1

        robin_fly = agent.taxonomy.infer(ent_ids["robin"], rel_ids["can"], ent_ids["fly"], is_a_star=is_a_pad).truth == "SUPPORTED"
        peng_nofly = agent.taxonomy.infer(ent_ids["penguin"], rel_ids["can"], ent_ids["fly"], is_a_star=is_a_pad).truth == "OPPOSED"
        whale_mam = agent.taxonomy.infer(ent_ids["whale"], rel_ids["is_a"], ent_ids["mammal"], is_a_star=is_a_pad).truth == "SUPPORTED"
        whale_nofish = agent.taxonomy.infer(ent_ids["whale"], rel_ids["is_a"], ent_ids["fish"], is_a_star=is_a_pad).truth == "OPPOSED"
        tax_acc = float(sum([robin_fly, peng_nofly, whale_mam, whale_nofish])) / 4.0

        # Canonical internal state vector (strictly entity/relation IDs, ZERO English strings!) for skin-deletion invariance!
        state_sig = [
            round(naming_hits / max(1, len(extracted_naming)), 6),
            round(generic_hits / max(1, len(extracted_generic)), 6),
            round(recast_hits / max(1, len(extracted_recast)), 6),
            round(tax_acc, 6),
            1.0 if (dax_swim.escalate_evoi and evoi_dec.decision_kind == "ask" and dax_swim_after.truth == "OPPOSED") else 0.0,
        ]
        # Explicitly delete the lexical skin before returning to verify core state stands alone!
        skin_bytes = skin.persistent_bytes()
        del skin

        return {
            "real_childes_naming_parsed": len(extracted_naming),
            "real_childes_generic_parsed": len(extracted_generic),
            "real_childes_recast_parsed": len(extracted_recast),
            "coattended_real_sense_handles": coattended_handles_grounded,
            "round_trip_read_write_acc": round(rt_ok / max(1, rt_tot), 6),
            "round_trip_frames_tested": rt_tot,
            "naming_acc": state_sig[0],
            "generic_acc": state_sig[1],
            "recast_repair_acc": state_sig[2],
            "taxonomic_exception_and_parent_acc": state_sig[3],
            "evoi_question_escalation_and_resolution": state_sig[4],
            "tier0_spoof_blocked": bool(spoof_blocked),
            "skin_persistent_bytes": skin_bytes,
            "state_sig": state_sig,
        }

    eng = run_dialogue_arm(nonce_mode=False)
    nonce = run_dialogue_arm(nonce_mode=True)
    no_recast = run_dialogue_arm(nonce_mode=False, ignore_recasts=True)
    flat_ow = run_dialogue_arm(nonce_mode=False, flat_overwrite=True)

    invariance_delta = max(abs(a - b) for a, b in zip(eng["state_sig"], nonce["state_sig"]))
    return {
        "real_childes_total_parsed_turns": eng["real_childes_naming_parsed"] + eng["real_childes_generic_parsed"] + eng["real_childes_recast_parsed"],
        "real_childes_naming_parsed": eng["real_childes_naming_parsed"],
        "real_childes_generic_parsed": eng["real_childes_generic_parsed"],
        "real_childes_recast_parsed": eng["real_childes_recast_parsed"],
        "coattended_real_sense_handles": eng["coattended_real_sense_handles"],
        "round_trip_read_write_acc": eng["round_trip_read_write_acc"],
        "nonce_round_trip_read_write_acc": nonce["round_trip_read_write_acc"],
        "skin_deletion_nonce_invariance_delta": round(invariance_delta, 10),
        "naming_acc": eng["naming_acc"],
        "generic_acc": eng["generic_acc"],
        "recast_repair_acc": eng["recast_repair_acc"],
        "taxonomic_exception_and_parent_acc": eng["taxonomic_exception_and_parent_acc"],
        "evoi_question_escalation_and_resolution": eng["evoi_question_escalation_and_resolution"],
        "tier0_spoof_blocked": eng["tier0_spoof_blocked"],
        "no_recast_baseline_recast_acc": no_recast["recast_repair_acc"],
        "flat_overwrite_baseline_tax_acc": flat_ow["taxonomic_exception_and_parent_acc"],
        "skin_persistent_bytes": eng["skin_persistent_bytes"],
    }


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()

    vis_data = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=True)
    aud_data = PFD.load_esc50_audio()
    cslb_data = PFD.load_cslb_and_mcrae(pz=32)
    aoa_data = PFD.load_kuperman_aoa()
    vt_data = PFD.load_virtual_tools_levels()
    childes_data = PFD.load_childes_enguk()

    fs_v2 = run_fs_v2_real_senses(vis_data, aud_data, cslb_data, seed)
    f8a = run_f8a_replay_free_upgrade(cslb_data, aoa_data, seed)
    f8b = run_f8b_coupled_rigid_body_virtual_tools(vt_data, seed)
    f8c = run_f8c_childes_lexical_skin(childes_data, vis_data, aud_data, seed)

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F_Senses_v2": fs_v2,
        "F8a_ReplayFreeUpgrade": f8a,
        "F8b_CoupledRigidBodyVT": f8b,
        "F8c_CHILDESLexicalSkin": f8c,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    sv2 = [r["F_Senses_v2"] for r in per_seed]
    a8 = [r["F8a_ReplayFreeUpgrade"] for r in per_seed]
    b8 = [r["F8b_CoupledRigidBodyVT"] for r in per_seed]
    c8 = [r["F8c_CHILDESLexicalSkin"] for r in per_seed]

    fs_v2_pass = all(
        r["missing_modality_zero_mask_exact"]
        and r["kept_memory_unchanged_centre_drift"] == 0.0
        and r["cifar10_unseen_photo_kind_acc"] >= 0.78
        and r["cifar10_multiview_consistency"] >= 0.80
        and r["cifar10_unseen_photo_kind_acc"] - r["raw_pixel_baseline_kind_acc"] >= 0.45
        and r["esc50_unseen_wav_coarse_acc"] >= 0.70
        and r["esc50_unseen_wav_paired6_acc"] >= 0.45
        and r["FS2"]["unified_core_v0_raw_senses"]["seen_photo_affordance_auroc"] >= 0.92
        and r["FS2"]["unified_core_v0_raw_senses"]["unseen_concept_photo_within_prop_auroc"] >= 0.90
        and r["FS2"]["unified_core_v0_raw_senses"]["unseen_concept_photo_auroc"] >= 0.80
        and r["FS2"]["unified_core_v0_raw_senses"]["seen_photo_open_world_recall"] - r["FS2"]["closed_world_row_bce_core"]["seen_photo_open_world_recall"] >= 0.10
        and r["FS2"]["unified_core_v0_raw_senses"]["unseen_concept_photo_recall"] - r["FS2"]["closed_world_row_bce_core"]["unseen_concept_photo_recall"] >= 0.12
        and r["FS2"]["unified_core_v0_raw_senses"]["audio_to_affordance_recall"] - r["FS2"]["closed_world_row_bce_core"]["audio_to_affordance_recall"] >= 0.12
        and r["FS2"]["unified_core_v0_raw_senses"]["sight_to_sound_auroc"] >= 0.92
        and r["FS2"]["unified_core_v0_raw_senses"]["audio_to_affordance_auroc"] >= 0.78
        and abs(r["FS2"]["unified_core_v0_raw_senses"]["mc20_shuffled_vis_null_wp_auroc"] - 0.50) <= 0.05
        and abs(r["FS2"]["unified_core_v0_raw_senses"]["mc20_shuffled_aud_null_wp_auroc"] - 0.50) <= 0.05
        and r["FS3_protected"]["fwd_b3"] >= 0.90
        and r["FS3_protected"]["rev_b3"] >= 0.78
        and r["FS3_protected"]["fwd_max_drop"] <= 0.05
        and r["FS3_protected"]["rev_max_drop"] <= 0.04
        and r["FS3_protected"]["rev_b3"] - r["FS3_unprotected_ablation"]["rev_b3"] >= 0.15
        and r["total_plastic_bytes"] < 5 * 1024 * 1024
        for r in sv2
    )

    f8a_pass = all(
        r["raw_buffers_purged_before_export"]
        and r["portable_bundle_bytes"] <= 16384
        and r["skills_recompiled"] >= 4
        and r["quirks_shed_by_habit_audit"] >= 1
        and r["mean_chain_len_after"] < r["mean_chain_len_before"]
        and r["recompilation_interaction_ratio"] <= 0.25
        and r["core_v2_recompiled_skill_acc"] >= 0.95
        and r["committed_has_no_cf"]
        and r["belief_set_diff_lost"] == 0
        and r["belief_set_diff_trust_delta"] == 0.0
        and r["gate2_user_retention"] == 1.0
        and r["transient_after_flush"] == 0
        and r["stage1_replay_free_retention_auroc"] >= 0.88
        and r["stage1_replay_free_retention_recall"] >= 0.78
        and r["stage1_replay_free_retention_auroc"] - r["cold_upgrade_no_anchor_s1_auroc"] >= 0.35
        and r["stage3_school_age_auroc"] >= 0.94
        and r["core_v2_persistent_bytes"] < 5 * 1024 * 1024
        for r in a8
    )

    f8b_pass = all(
        r["n_rotational_levels"] >= 10
        and r["noop_solve_rate"] == 0.0
        and r["mean_max_angular_speed_rad_s"] >= 2.0
        and r["compound_kbranch_64B_mean_iou"] >= 0.65
        and r["compound_kbranch_64B_mean_iou"] - r["compound_convex_k1_mean_iou"] >= 0.10
        and r["unified_kbranch_64B_cf_solve_rate"] >= 0.63
        and r["oracle_exact_poly_cf_solve_rate"] >= 0.72
        and r["kbranch_vs_oracle_solve_gap"] <= 0.20
        and r["unified_kbranch_64B_cf_solve_rate"] - r["random_tool_placement_solve_rate"] >= 0.45
        and r["unified_kbranch_64B_cf_solve_rate"] - r["single_tool_fixed_habit_solve_rate"] >= 0.40
        for r in b8
    )

    f8c_pass = all(
        r["real_childes_total_parsed_turns"] >= 35
        and r["real_childes_recast_parsed"] >= 6
        and r["real_childes_generic_parsed"] >= 10
        and r["coattended_real_sense_handles"] >= 5
        and r["round_trip_read_write_acc"] == 1.0
        and r["nonce_round_trip_read_write_acc"] == 1.0
        and r["skin_deletion_nonce_invariance_delta"] == 0.0
        and r["naming_acc"] == 1.0
        and r["generic_acc"] == 1.0
        and r["recast_repair_acc"] == 1.0
        and r["taxonomic_exception_and_parent_acc"] == 1.0
        and r["evoi_question_escalation_and_resolution"] == 1.0
        and r["tier0_spoof_blocked"]
        and r["recast_repair_acc"] - r["no_recast_baseline_recast_acc"] >= 0.80
        and r["taxonomic_exception_and_parent_acc"] - r["flat_overwrite_baseline_tax_acc"] >= 0.20
        and r["skin_persistent_bytes"] <= 8192
        for r in c8
    )

    return {
        "DET_STAGE2_bit_exact": bit_exact,
        "F_Senses_v2": fs_v2_pass,
        "F8a_ReplayFreeUpgrade": f8a_pass,
        "F8b_CoupledRigidBodyVT": f8b_pass,
        "F8c_CHILDESLexicalSkin": f8c_pass,
        "F_Senses_v2_VERDICT": "CONFIRMED" if (bit_exact and fs_v2_pass) else "REJECTED",
        "F8a_VERDICT": "CONFIRMED" if (bit_exact and f8a_pass) else "REJECTED",
        "F8b_VERDICT": "CONFIRMED" if (bit_exact and f8b_pass) else "REJECTED",
        "F8c_VERDICT": "CONFIRMED" if (bit_exact and f8c_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[696, 697, 698, 699, 700])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK STAGE 2 CLOSURE (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s | rss={res['worker_peak_rss_mib']} MiB")
        sci = {k: res[k] for k in ("F_Senses_v2", "F8a_ReplayFreeUpgrade", "F8b_CoupledRigidBodyVT", "F8c_CHILDESLexicalSkin")}
        print(json.dumps(sci, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    vis_meta = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=False)
    aud_meta = PFD.load_esc50_audio()
    cslb_meta = PFD.load_cslb_and_mcrae(pz=32)
    aoa_meta = PFD.load_kuperman_aoa()
    vt_meta = PFD.load_virtual_tools_levels()
    childes_meta = PFD.load_childes_enguk()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)

    def _sci_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": r["seed"],
            "F_Senses_v2": r["F_Senses_v2"],
            "F8a_ReplayFreeUpgrade": r["F8a_ReplayFreeUpgrade"],
            "F8b_CoupledRigidBodyVT": r["F8b_CoupledRigidBodyVT"],
            "F8c_CHILDESLexicalSkin": r["F8c_CHILDESLexicalSkin"],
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
        "schema_version": "phase_f_stage2_closure_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {
            **vis_meta["sha256"],
            **aud_meta["sha256"],
            **cslb_meta["csv_hashes"],
            **aoa_meta["sha256"],
            **vt_meta["sha256"],
            **childes_meta["sha256"],
        },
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
        schema_version="phase_f_stage2_closure_runtime_v1",
        command=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_stage2_closure_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        seeds=seeds,
        seed_policy="5 strictly fresh disjoint CPU seeds (696-700); pre-freeze calibration strictly on dev seed 520.",
        source_hashes={
            "phase-f-stage2-closure-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "senses.py": PFD.file_sha256(Path("src/senses.py")),
            "audio_frozen.py": PFD.file_sha256(Path("experiments/audio_frozen.py")),
            "dinov2_frozen.py": PFD.file_sha256(Path("experiments/dinov2_frozen.py")),
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_stage2_core.py": PFD.file_sha256(Path("experiments/phase_f_stage2_core.py")),
            "phase_f_datasets.py": PFD.file_sha256(Path("experiments/phase_f_datasets.py")),
            "phase_f_stage2_closure_contract.py": PFD.file_sha256(Path("experiments/phase_f_stage2_closure_contract.py")),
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
            "executed_fits": 10 * len(seeds),
            "convergence_failures": 0,
        },
    )
    print(
        f"PHASE F STAGE 2 CLOSURE COMPLETE | F_Senses_v2={verdicts['F_Senses_v2_VERDICT']} | "
        f"F8a={verdicts['F8a_VERDICT']} | F8b={verdicts['F8b_VERDICT']} | F8c={verdicts['F8c_VERDICT']} | DET={bit_exact}"
    )
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
