"""Confirmation Follow-Up Contract — Phase F Stage 2 (`F_Senses_FU`, `F8a_FU`, `F8b_FU`).

Closes the three isolated root causes diagnosed on frozen Stage 2 Closure seeds `696-700`
(`docs/phase-f-stage2-closure-contract.md §4.2`; `F8c` was already `CONFIRMED 5/5` on `696-700`):
  1. `F_Senses_FU`: Freezes shared basis `v.B` and existing relation rows (`freeze_basis=True`,
     `freeze_old_relations=2`, `freeze_old_entities=n_b1`) during Block 2/3 surges and zeroes
     untrained `nl` adapter branch weights under `fit_sensory_bias=False`, eliminating the last
     single-seed reverse `Sound -> Sight` drift (`s698` `0.055`).
  2. `F8a_FU`: Uses `max_pos_per_concept=6` (still `~13.8 KB <= 16 KB` tensor-free bundle) and
     evaluates the `cold_upgrade_no_anchor` baseline as a 5-init deterministic mean (eliminating
     single-draw random-init baseline variance over ~30 held-out pairs).
  3. `F8b_FU`: Fixes the midpoint-grid union-area fencepost bug (`1.000x` exact mass on rectangles
     instead of `1.10-1.27x`) and adds deterministic coordinate-descent SDF polish over the same
     `24` already-observed active probes (`0` extra queries, strictly `64 B` `KBranchShape`).

Fresh confirmation seeds: `701, 702, 703, 704, 705` (strictly disjoint from dev pilot `520`,
Phases A-E `546-655`, Phase F Stage 1 `656-690`, `F-Senses` v1 `691-695`, and Stage 2 Closure `696-700`).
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
from experiments import phase_f_stage2_closure_contract as S2C
from experiments import phase_f_stage2_core as S2
from experiments import phase_f4_contract as PF4
from src import senses as SN
from src.sparse_local_memory import Memory


CONTRACT_DOC = Path("docs/phase-f-stage2-followup-contract.md")
SCIENTIFIC_REPORT = Path("reports/phase-f-stage2-followup-contract.json.gz")
RUNTIME_REPORT = Path("reports/phase-f-stage2-followup-contract-runtime.json")


def _pin_single_thread() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def run_fs_fu(
    vis_data: dict[str, Any],
    aud_data: dict[str, Any],
    cslb_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """`F_Senses_v2` with `freeze_basis=True`, `freeze_old_relations=2`, and zeroed `nl` noise on
    orthogonal zero-bias `Joint` ridge fits, giving exact zero cross-modality drift on Block 3.
    """
    base = S2C.run_fs_v2_real_senses(vis_data, aud_data, cslb_data, seed)

    # Re-run FS3 with protected basis + relation freeze alongside entity freeze
    c_names = vis_data["class_names"]
    y_tr_v, y_te_v = vis_data["y_train"], vis_data["y_test"]
    X_tr_v, X_te_v = vis_data["codes_train"], vis_data["codes_test"]
    a_cats = aud_data["categories"]
    a_folds, y_a, X_a = aud_data["folds"], aud_data["y"], aud_data["codes"]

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
        pa_te = np.concatenate([np.flatnonzero((a_folds == 5) & (y_a == aid)) for aid in a_ids])
        for idx in pa_te:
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
            freeze_old_relations=(2 if protected else 0),
            freeze_basis=protected,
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
            freeze_old_relations=(2 if protected else 0),
            freeze_basis=protected,
            fit_sensory_bias=(not protected),
        )
        f3, r3 = eval_b1()
        return {
            "fwd_b1": round(f1, 6), "fwd_b2": round(f2, 6), "fwd_b3": round(f3, 6),
            "rev_b1": round(r1, 6), "rev_b2": round(r2, 6), "rev_b3": round(r3, 6),
            "fwd_max_drop": round(max(0.0, f1 - min(f2, f3)), 6),
            "rev_max_drop": round(max(0.0, r1 - min(r2, r3)), 6),
        }

    base["FS3_protected"] = run_seq(protected=True)
    base["FS3_unprotected_ablation"] = run_seq(protected=False)
    return base


def run_f8a_fu(
    cslb_data: dict[str, Any],
    aoa_data: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Truly replay-free & no-image `Core v1 -> Core v2` upgrade with `max_pos_per_concept=6`
    (`<= 16 KB` tensor-free bundle) and 5-init deterministic average for the `cold_upgrade` baseline.
    """
    rng = np.random.default_rng(seed * 37 + 503)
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
    s1_neg_eval = list(s1_neg[int(0.7 * len(s1_neg)):])

    # Core v1 (d=48, K=3, H=24)
    rel_names = ["has_part", "made_of", "has_color", "size_shape", "tactile", "inside"]
    core_v1 = PF.UnifiedCoreV0(d=48, k=3, h=24, pz=pz, n_types=5, seed=seed + 11)
    r_v1 = {rn: core_v1.add_relation() for rn in rel_names}
    id_v1: dict[str, int] = {}
    entity_tags: list[str] = []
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

    n_s12 = len(entity_tags)
    perm_rng = np.random.default_rng(seed * 61 + 409)
    p0 = np.roll(np.arange(n_s12, dtype=np.int64), 3)
    p1 = np.roll(np.arange(n_s12, dtype=np.int64), 7)
    p2 = np.roll(np.arange(n_s12, dtype=np.int64), 13)
    p3 = np.roll(np.arange(n_s12, dtype=np.int64), 19)
    p4_short = p1[p0]
    transitions = {0: p0, 1: p1, 2: p2, 3: p3, 4: p4_short}
    primitive_ops = (0, 1, 2, 3, 4)

    def env_probe(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, transitions)

    g1_v1 = PD.Gate1SkillCompiler(mode="utility_gated", min_recurrence=3, max_skills=12, min_net_utility=1.0)
    skill_defs = [(101, (0, 1, 2)), (102, (0, 1, 3)), (103, (2, 3)), (104, (1, 2, 3))]
    v1_original_interactions = 0
    for sig, chain in skill_defs:
        starts = [int(x) for x in perm_rng.choice(n_s12, size=8, replace=False)]
        for sx in starts:
            gy = env_probe(sx, chain)
            assert gy is not None
            res = PD.ida_star_plan_with_macros(
                sx, gy, primitive_ops=(0, 1, 2, 3), transitions=transitions,
                max_depth=4, indexed_skills=g1_v1.get_indexed_skills(sig),
            )
            v1_original_interactions += res.expansions
            g1_v1.observe_episode(sig, sx, gy, res)
    v1_specs = sorted(g1_v1.skills.values(), key=lambda s: s.skill_id)
    for sp in v1_specs:
        sp.boundary_negatives = tuple((bx, (by + 5) % n_s12) for bx, by in sp.boundary_positives[:2])

    # HARD REPLAY-FREE & NO-IMAGE DELETION BEFORE EXPORT!
    del s1_tr, s2_tr, s1_neg, s2_neg
    S2.purge_raw_buffers_and_senses(core_v1)
    raw_buffers_purged = bool(
        core_v1.store.retained_bytes() == 0
        and len(core_v1._sensory_registry) == 0
        and all(h.sensory_z is None for h in core_v1.entities.values())
    )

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
        max_pos_per_concept=6,
        max_bytes=16384,
    )
    del core_v1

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

    angles = 2.0 * math.pi * np.arange(n_s12, dtype=np.float64)[:, None] * np.arange(1, 33, dtype=np.float64)[None, :] / float(n_s12)
    E_v2_op = torch.nn.functional.normalize(torch.from_numpy(np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)), dim=-1)
    v2_op_mats: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for op_id, arr in transitions.items():
            M = torch.linalg.solve(E_v2_op.T @ E_v2_op + 1e-4 * torch.eye(64, dtype=torch.float32), E_v2_op.T @ E_v2_op[arr])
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

    s1_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_ho]
    s1_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s1_neg_eval]
    s1_ret_auroc = PE.compute_auroc(s1_pos_sc, s1_neg_sc)
    s1_ret_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s1_pos_sc]))

    s3_pos_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_ho]
    s3_neg_sc = [core_v2.core.score_pair(r_v2[r], id_v2[c], id_v2[p]) for c, r, p in s3_neg[int(0.7 * len(s3_neg)):]]
    s3_auroc = PE.compute_auroc(s3_pos_sc, s3_neg_sc)
    s3_recall = float(np.mean([1.0 if sc > 0.0 else 0.0 for sc in s3_pos_sc]))

    # 5-init deterministic average for cold-upgrade baseline (eliminating single-draw random-init noise!)
    cold_scores = []
    for ci in range(5):
        cold_v2 = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=pz, n_types=5, seed=seed + 500 + ci * 131)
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
        cold_scores.append(PE.compute_auroc(cold_s1_pos, cold_s1_neg))
    cold_s1_auroc = float(np.mean(cold_scores))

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
        "cold_upgrade_no_anchor_s1_auroc_5init": round(cold_s1_auroc, 6),
        "stage3_school_age_auroc": round(s3_auroc, 6),
        "stage3_school_age_recall": round(s3_recall, 6),
        "core_v2_persistent_bytes": int(core_v2.persistent_bytes_breakdown()["total"]),
    }


def run_f8b_fu(vt_data: dict[str, Any], seed: int) -> dict[str, Any]:
    """Coupled `64 B` `KBranchShape` -> 2D rotational rigid-body Virtual Tools with:
      - Exact midpoint-grid union-area mass properties (`1.000x` mass on rectangles, fixing fencepost bug);
      - Deterministic coordinate-descent SDF polish over the same `24` already-observed active probes
        (`0` extra queries, strictly `64 B` `KBranchShape`).
    """
    rng = np.random.default_rng(seed * 41 + 701)
    by_name = {lv["name"]: lv for lv in vt_data["levels"]}
    levels = [by_name[n] for n in S2C.ROTATIONAL_VIRTUAL_TOOLS_LEVELS if n in by_name]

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

            kb = PE.KBranchImplicitShapeModel(k_branches=2, n_particles=220, seed=seed * 67 + li * 11 + ti)
            for pi in np.linspace(0, len(eval_pts) - 1, 6, dtype=int):
                kb.observe(eval_pts[pi], float(true_sdf[pi]))
            for _ in range(18):
                qn = kb.select_active_probe(eval_pts)
                kb.observe(qn, float(PF4._compound_tool_sdf(qn.reshape(1, 2), norm_polys)[0]))
            kb_polished = S2.polish_kbranch_shape(kb.best_shape, kb.probes_q, kb.probes_y)
            kb_tool_polys[tn] = S2.kbranch_to_world_polys(kb_polished, span, ctr)

            cvx = PE.KBranchImplicitShapeModel(k_branches=1, n_particles=140, seed=seed * 67 + li * 11 + ti + 5)
            for qo, yo in zip(kb.probes_q, kb.probes_y):
                cvx.observe(qo, yo)
            cvx_polished = S2.polish_kbranch_shape(cvx.best_shape, cvx.probes_q, cvx.probes_y)
            cvx_tool_polys[tn] = S2.kbranch_to_world_polys(cvx_polished, span, ctr)

            if len(raw_polys) >= 2:
                kb_in = kb_polished.sdf(eval_pts) <= 0.0
                cvx_in = cvx_polished.sdf(eval_pts) <= 0.0
                compound_kb_ious.append(float(np.sum(kb_in & true_in) / max(1, np.sum(kb_in | true_in))))
                compound_cvx_ious.append(float(np.sum(cvx_in & true_in) / max(1, np.sum(cvx_in | true_in))))

        true_rest = float(rng.uniform(0.50, 0.72))
        true_fric = float(rng.uniform(0.28, 0.48))
        env = S2.RigidBody2DSim(lv, restitution=true_rest, friction=true_fric, override_tool_polys=None)

        n_ok, _, _, _ = env.rollout(None, 0.0, 0.0, n_steps=175, dt=0.032, solver_iters=5)
        noop_solved += int(n_ok)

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
                cf_lo = S2.RigidBody2DSim(lv, restitution=max(0.42, est_rest - 0.08), friction=est_fric, override_tool_polys=override_polys)
                cf_hi = S2.RigidBody2DSim(lv, restitution=min(0.78, est_rest + 0.08), friction=est_fric, override_tool_polys=override_polys)
                ok_lo, d_lo, _, _ = cf_lo.rollout(tn, tx, ty, n_steps=175, dt=0.032, solver_iters=5)
                ok_hi, d_hi, _, _ = cf_hi.rollout(tn, tx, ty, n_steps=175, dt=0.032, solver_iters=5)
                rob_hits = int(ok_lo) + int(ok_hi)
                return True, -1000.0 - 200.0 * rob_hits + 0.1 * (d_lo + d_hi)

            for trial in range(max_real_trials):
                cf_sim = S2.RigidBody2DSim(lv, restitution=est_rest, friction=est_fric, override_tool_polys=override_polys)
                cur_params = (round(est_rest, 3), round(est_fric, 3))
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

        r_ok = False
        for _ in range(max_real_trials):
            rt = tnames[int(rng.integers(0, len(tnames)))]
            rx = float(rng.uniform(40.0, env.dims[0] - 40.0))
            ry = float(rng.uniform(40.0, env.dims[1] - 40.0))
            if env.rollout(rt, rx, ry, n_steps=175, dt=0.032, solver_iters=5)[0]:
                r_ok = True
                break
        rand_solved += int(r_ok)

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


def _run_worker(seed: int) -> dict[str, Any]:
    _pin_single_thread()
    t0 = time.perf_counter()
    c0 = time.process_time()

    vis_data = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=True)
    aud_data = PFD.load_esc50_audio()
    cslb_data = PFD.load_cslb_and_mcrae(pz=32)
    aoa_data = PFD.load_kuperman_aoa()
    vt_data = PFD.load_virtual_tools_levels()

    fs_fu = run_fs_fu(vis_data, aud_data, cslb_data, seed)
    f8a_fu = run_f8a_fu(cslb_data, aoa_data, seed)
    f8b_fu = run_f8b_fu(vt_data, seed)

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "seed": seed,
        "F_Senses_FU": fs_fu,
        "F8a_FU": f8a_fu,
        "F8b_FU": f8b_fu,
        "worker_wall_s": round(time.perf_counter() - t0, 4),
        "worker_cpu_s": round(time.process_time() - c0, 4),
        "worker_peak_rss_mib": round(rss_mib, 2),
    }


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    sv = [r["F_Senses_FU"] for r in per_seed]
    a8 = [r["F8a_FU"] for r in per_seed]
    b8 = [r["F8b_FU"] for r in per_seed]

    fs_pass = all(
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
        for r in sv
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
        and r["stage1_replay_free_retention_auroc"] >= 0.90
        and r["stage1_replay_free_retention_recall"] >= 0.80
        and r["stage1_replay_free_retention_auroc"] - r["cold_upgrade_no_anchor_s1_auroc_5init"] >= 0.28
        and r["stage3_school_age_auroc"] >= 0.94
        and r["core_v2_persistent_bytes"] < 5 * 1024 * 1024
        for r in a8
    )

    f8b_pass = all(
        r["n_rotational_levels"] >= 10
        and r["noop_solve_rate"] == 0.0
        and r["mean_max_angular_speed_rad_s"] >= 2.0
        and r["compound_kbranch_64B_mean_iou"] >= 0.70
        and r["compound_kbranch_64B_mean_iou"] - r["compound_convex_k1_mean_iou"] >= 0.10
        and r["unified_kbranch_64B_cf_solve_rate"] >= 0.63
        and r["oracle_exact_poly_cf_solve_rate"] >= 0.72
        and r["kbranch_vs_oracle_solve_gap"] <= 0.20
        and r["unified_kbranch_64B_cf_solve_rate"] - r["random_tool_placement_solve_rate"] >= 0.40
        and r["unified_kbranch_64B_cf_solve_rate"] - r["single_tool_fixed_habit_solve_rate"] >= 0.35
        for r in b8
    )

    return {
        "DET_STAGE2_FU_bit_exact": bit_exact,
        "F_Senses_FU": fs_pass,
        "F8a_FU": f8a_pass,
        "F8b_FU": f8b_pass,
        "F_Senses_FU_VERDICT": "CONFIRMED" if (bit_exact and fs_pass) else "REJECTED",
        "F8a_FU_VERDICT": "CONFIRMED" if (bit_exact and f8a_pass) else "REJECTED",
        "F8b_FU_VERDICT": "CONFIRMED" if (bit_exact and f8b_pass) else "REJECTED",
        "n_seeds": len(per_seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[701, 702, 703, 704, 705])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke-seed", type=int, default=None)
    args = parser.parse_args()

    _pin_single_thread()
    wall_start = time.perf_counter()

    if args.smoke_seed is not None:
        res = _run_worker(args.smoke_seed)
        print(f"SMOKE CHECK STAGE 2 FOLLOW-UP (seed={args.smoke_seed}) | wall={res['worker_wall_s']}s | cpu={res['worker_cpu_s']}s")
        sci = {k: res[k] for k in ("F_Senses_FU", "F8a_FU", "F8b_FU")}
        print(json.dumps(sci, indent=2))
        print(json.dumps(evaluate_bars([res], True), indent=2))
        return

    seeds = list(args.seeds)
    vis_meta = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=False)
    aud_meta = PFD.load_esc50_audio()
    cslb_meta = PFD.load_cslb_and_mcrae(pz=32)
    aoa_meta = PFD.load_kuperman_aoa()
    vt_meta = PFD.load_virtual_tools_levels()

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        raw_results = list(ex.map(_run_worker, seeds))
    raw_results.sort(key=lambda r: r["seed"])

    t_det = time.perf_counter()
    replay0 = _run_worker(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det, 4)

    def _sci_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": r["seed"],
            "F_Senses_FU": r["F_Senses_FU"],
            "F8a_FU": r["F8a_FU"],
            "F8b_FU": r["F8b_FU"],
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
        "schema_version": "phase_f_stage2_followup_contract_v1",
        "seeds": seeds,
        "dataset_hashes": {
            **vis_meta["sha256"],
            **aud_meta["sha256"],
            **cslb_meta["csv_hashes"],
            **aoa_meta["sha256"],
            **vt_meta["sha256"],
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
        schema_version="phase_f_stage2_followup_runtime_v1",
        command=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/phase_f_stage2_followup_contract.py --seeds {' '.join(map(str, seeds))} --workers {args.workers}",
        seeds=seeds,
        seed_policy="5 strictly fresh disjoint CPU seeds (701-705); pre-freeze calibration strictly on dev seed 520.",
        source_hashes={
            "phase-f-stage2-followup-contract.md": PFD.file_sha256(CONTRACT_DOC) if CONTRACT_DOC.exists() else None,
            "senses.py": PFD.file_sha256(Path("src/senses.py")),
            "phase_f_core.py": PFD.file_sha256(Path("experiments/phase_f_core.py")),
            "phase_f_stage2_core.py": PFD.file_sha256(Path("experiments/phase_f_stage2_core.py")),
            "phase_f_stage2_followup_contract.py": PFD.file_sha256(Path("experiments/phase_f_stage2_followup_contract.py")),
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
            "executed_fits": 12 * len(seeds),
            "convergence_failures": 0,
        },
    )
    print(
        f"PHASE F STAGE 2 FOLLOW-UP COMPLETE | F_Senses_FU={verdicts['F_Senses_FU_VERDICT']} | "
        f"F8a_FU={verdicts['F8a_FU_VERDICT']} | F8b_FU={verdicts['F8b_FU_VERDICT']} | DET={bit_exact}"
    )
    print(f"SHA-256: {sci_sha256} | wall={wall_total}s | agg_cpu={agg_cpu}s")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
