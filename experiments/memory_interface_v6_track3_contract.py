"""Step 3 / Track 3 fresh-seed confirmation runner (seeds 566-570).

Executes the frozen Track 3 confirmation contract (docs/memory-interface-v6-track3-contract.md):
  15 frozen arms x 4 worlds (W1_F1_count, W2_F2_ord_ord, W3_F2_ord_cat, W4_F3_mixed) x 5 fresh seeds
  (566-570) = 300 fits, plus a 1-fit bit-for-bit determinism check, evaluated strictly against the
  pre-committed bars R1.1-R3.3.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track3_contract [--workers 10] [--smoke]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_track3_pilot as P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "memory-interface-v6-track3-contract.md"

FRESH_SEEDS = (566, 567, 568, 569, 570)
WORLD_NAMES = ("W1_F1_count", "W2_F2_ord_ord", "W3_F2_ord_cat", "W4_F3_mixed")
CONTRACT_ARMS = (
    "dense",
    "dense_frob_lam0.005",
    "random_sparse_k1",
    "fixed_topo_oracle",
    "shared_rigl_k1",
    "shared_rigl_k2",
    "rigl_k1",
    "rewire_k1",
    "shared_lowrank_2F",
    "group_lasso_lam0.015",
    "nuclear_norm_lam0.015",
    "bilinear_ops",
    "bilinear_ops_gl_lam0.005",
    "bilinear_ops_frob_lam0.005",
    "bilinear_ops_nuc_lam0.005",
)


def _base_arm_and_reg(arm: str) -> tuple[str, str | None, float]:
    """Map confirmation arm name to (pilot_model_arm, reg_kind, lam)."""
    if arm.startswith("dense_frob_lam"):
        return "dense", "frob", float(arm.split("_lam")[-1])
    if arm.startswith("bilinear_ops_gl_lam"):
        return "bilinear_ops", "gl", float(arm.split("_lam")[-1])
    if arm.startswith("bilinear_ops_frob_lam"):
        return "bilinear_ops", "frob", float(arm.split("_lam")[-1])
    if arm.startswith("bilinear_ops_nuc_lam"):
        return "bilinear_ops", "nuc", float(arm.split("_lam")[-1])
    if arm.startswith("group_lasso_lam"):
        return arm, "gl", float(arm.split("_lam")[-1])
    if arm.startswith("nuclear_norm_lam"):
        return arm, "nuc", float(arm.split("_lam")[-1])
    return arm, None, 0.0


def run_single_fit(
    world_name: str,
    arm: str,
    seed: int,
    steps1: int = 600,
    steps2: int = 900,
    batch_per_rel: int = 96,
    dt: int = 40,
    lr: float = 3e-3,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    device = torch.device("cpu")
    spec = P.WORLDS[world_name]
    world = P.MultiFactorWorld(spec, seed=seed, device=device)

    seed_tag = seed * 101 + sum(ord(c) for c in arm) + sum(ord(c) for c in world_name)
    torch.manual_seed(seed_tag)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_tag + 17)
    disrupt_rng = np.random.default_rng(seed_tag + 31)

    base_arm, reg_kind, lam = _base_arm_and_reg(arm)
    model = P.Track3Model(spec, base_arm, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    disrupt_mode, disrupt_rate = P.parse_disrupt_mode(base_arm)
    total_steps = steps1 + steps2
    end_disrupt = int(0.80 * total_steps)
    half_b = batch_per_rel // 2
    n_params = sum(p.numel() for p in model.parameters())

    model.train()
    for step in range(1, total_steps + 1):
        do_rigl = (disrupt_mode == "rigl") and (step % dt == 0) and (step <= end_disrupt)
        if do_rigl:
            for lin in model.sparse_layers:
                lin.collect = True
                lin.probe = torch.zeros_like(lin.weight, requires_grad=True)

        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        n_terms = 0

        for ri, rname in enumerate(world.rels):
            pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
            for sense in ("A", "B"):
                ia, ib, y = P.sample_pairs(pos, neg, half_b, gen)
                ca = model.encode(sense, world.sample_obs(sense, ia, gen, True))
                cb = model.encode(sense, world.sample_obs(sense, ib, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
                n_terms += 1

        for fi in range(world.F):
            rname = f"same_{fi}"
            ri = world.rels.index(rname)
            ia, ib, y = P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
            ca = model.encode("A", world.sample_obs("A", ia, gen, True))
            cb = model.encode("B", world.sample_obs("B", ib, gen, True))
            total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
            n_terms += 1

            if step > steps1:
                ic, ia2, yc = P.sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, gen)
                cc = model.encode("C", world.sample_obs("C", ic, gen, True))
                ca2 = model.encode("A", world.sample_obs("A", ia2, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(cc, ca2, ri), yc)
                n_terms += 1

        if step > steps1:
            for ri, rname in enumerate(world.rels):
                if world.rel_type[rname] != "anchor":
                    continue
                ia, ib, y = P.sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, gen)
                ca = model.encode("C", world.sample_obs("C", ia, gen, True))
                cb = model.encode("C", world.sample_obs("C", ib, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
                n_terms += 1

        reg = torch.zeros((), device=device)
        if reg_kind is not None and lam > 0:
            W = model.stacked_first_layer_code_weights()
            assert W is not None
            if reg_kind == "frob":
                reg = lam * (W * W).sum()
            elif reg_kind == "gl":
                reg = lam * torch.sqrt((W * W).sum(dim=0) + 1e-12).sum()
            elif reg_kind == "nuc":
                reg = lam * torch.linalg.svdvals(W).sum()

        loss = total_loss / n_terms + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        if do_rigl:
            alpha = disrupt_rate * 0.5 * (1.0 + math.cos(math.pi * step / end_disrupt))
            for lin in model.sparse_layers:
                lin.collect = False
                P.rigl_step(lin, P.CODE_DIM, opt, alpha)
                lin.probe = None
        elif disrupt_mode == "rewire" and (step % dt == 0) and (step <= end_disrupt):
            for lin in model.sparse_layers:
                P.rewire_step(lin, P.CODE_DIM, opt, disrupt_rng, disrupt_rate)

    wall = time.perf_counter() - t0
    m = P.evaluate_model(world, model)
    m["train_wall_s"] = round(wall, 3)
    m["n_params"] = n_params
    m["total_swaps"] = int(sum(int(lin.swaps.item()) for lin in model.sparse_layers))
    return m


def _run_job(job: tuple[str, str, int, int, int, int]) -> tuple[str, str, int, dict[str, Any]]:
    wname, arm, seed, s1, s2, b = job
    return wname, arm, seed, run_single_fit(wname, arm, seed, steps1=s1, steps2=s2, batch_per_rel=b)


def aggregate_means(per_seed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Aggregate 5-seed means & stds for every (world, arm)."""
    agg: dict[str, dict[str, Any]] = {}
    scalar_keys = (
        "id_A_mean", "id_A_worst", "id_B_worst", "C_anchor_mean", "C_anchor_worst",
        "cb_withheld_mean", "cb_withheld_worst", "c_untaught_w_mean", "c_untaught_w_worst",
        "exact_cb_paired", "exact_cb_any_w", "exact_cb_single_w", "exact_cb_multi_w",
        "cross_factor_inv_w", "probe_full_AtoCw_mean", "probe_full_AtoCw_worst",
    )
    geom_keys = ("A_eff_rank", "C_eff_rank", "A_top1_pc", "C_top1_pc", "A_topTopo_pc", "C_topTopo_pc")
    for wname, adict in per_seed.items():
        agg[wname] = {}
        for arm, sdict in adict.items():
            rows = list(sdict.values())
            out: dict[str, Any] = {}
            for k in scalar_keys:
                vals = [r[k] for r in rows if r.get(k) is not None]
                if vals:
                    out[k] = round(float(np.mean(vals)), 4)
                    out[f"{k}_std"] = round(float(np.std(vals)), 4)
                else:
                    out[k] = None
            for gk in geom_keys:
                vals = [r["geom"][gk] for r in rows]
                out[gk] = round(float(np.mean(vals)), 3)
            actc = [r["spec"]["active_coords_eff"] for r in rows if "active_coords_eff" in r["spec"]]
            fcos = [r["spec"]["factor_reader_coord_cos"] for r in rows if "factor_reader_coord_cos" in r["spec"]]
            out["active_coords_eff"] = round(float(np.mean(actc)), 2) if actc else None
            out["factor_reader_coord_cos"] = round(float(np.mean(fcos)), 4) if fcos else None
            out["n_params"] = rows[0]["n_params"]
            agg[wname][arm] = out
    return agg


def evaluate_contract_bars(agg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate every pre-committed bar R1.1-R3.3 verbatim from the frozen contract."""
    W1, W2, W3, W4 = agg["W1_F1_count"], agg["W2_F2_ord_ord"], agg["W3_F2_ord_cat"], agg["W4_F3_mixed"]
    sparse_arms = ("shared_rigl_k1", "shared_rigl_k2", "rigl_k1", "rewire_k1")

    bars: dict[str, dict[str, Any]] = {}

    # Reading 1
    r1_1 = (
        W1["shared_rigl_k1"]["cb_withheld_mean"] >= 0.75
        and W1["shared_rigl_k1"]["c_untaught_w_mean"] >= 0.90
        and (W1["shared_rigl_k1"]["cb_withheld_mean"] - W1["random_sparse_k1"]["cb_withheld_mean"]) >= 0.40
    )
    bars["R1.1_F1_sparse48_baseline"] = {
        "pass": bool(r1_1),
        "shared_rigl_k1_cbw": W1["shared_rigl_k1"]["cb_withheld_mean"],
        "shared_rigl_k1_cuntw": W1["shared_rigl_k1"]["c_untaught_w_mean"],
        "random_sparse_k1_cbw": W1["random_sparse_k1"]["cb_withheld_mean"],
    }

    r1_2 = all(
        W[a]["exact_cb_any_w"] <= 0.40 and W[a]["cb_withheld_worst"] <= 0.45
        for W in (W3, W4)
        for a in ("shared_rigl_k1", "rigl_k1", "rewire_k1")
    )
    bars["R1.2_k1_multifactor_collapse"] = {
        "pass": bool(r1_2),
        "W3_exW": {a: W3[a]["exact_cb_any_w"] for a in ("shared_rigl_k1", "rigl_k1", "rewire_k1")},
        "W3_cbw_w": {a: W3[a]["cb_withheld_worst"] for a in ("shared_rigl_k1", "rigl_k1", "rewire_k1")},
        "W4_exW": {a: W4[a]["exact_cb_any_w"] for a in ("shared_rigl_k1", "rigl_k1", "rewire_k1")},
        "W4_cbw_w": {a: W4[a]["cb_withheld_worst"] for a in ("shared_rigl_k1", "rigl_k1", "rewire_k1")},
    }

    r1_3 = (
        W3["shared_rigl_k2"]["id_A_worst"] >= 0.95
        and W4["shared_rigl_k2"]["id_A_worst"] >= 0.95
        and W2["shared_rigl_k2"]["exact_cb_any_w"] <= 0.30
        and W3["shared_rigl_k2"]["exact_cb_any_w"] <= 0.30
        and W4["shared_rigl_k2"]["exact_cb_any_w"] <= 0.30
    )
    bars["R1.3_k2_catch22"] = {
        "pass": bool(r1_3),
        "idAw_W3_W4": [W3["shared_rigl_k2"]["id_A_worst"], W4["shared_rigl_k2"]["id_A_worst"]],
        "exW_W2_W3_W4": [W2["shared_rigl_k2"]["exact_cb_any_w"], W3["shared_rigl_k2"]["exact_cb_any_w"], W4["shared_rigl_k2"]["exact_cb_any_w"]],
    }
    reading1_pass = r1_1 and r1_2 and r1_3

    # Reading 2
    max_sp_w2 = max(W2[a]["exact_cb_any_w"] for a in sparse_arms)
    max_sp_w3 = max(W3[a]["exact_cb_any_w"] for a in sparse_arms)
    r2_1 = (
        W2["nuclear_norm_lam0.015"]["cb_withheld_mean"] >= 0.85
        and W3["nuclear_norm_lam0.015"]["cb_withheld_mean"] >= 0.85
        and (W2["nuclear_norm_lam0.015"]["exact_cb_any_w"] - max_sp_w2) >= 0.15
        and (W3["nuclear_norm_lam0.015"]["exact_cb_any_w"] - max_sp_w3) >= 0.35
    )
    bars["R2.1_dense_subspace_beats_sparse_F2"] = {
        "pass": bool(r2_1),
        "nuc_W2_cbw_exW": [W2["nuclear_norm_lam0.015"]["cb_withheld_mean"], W2["nuclear_norm_lam0.015"]["exact_cb_any_w"]],
        "max_sparse_W2_exW": max_sp_w2,
        "nuc_W3_cbw_exW": [W3["nuclear_norm_lam0.015"]["cb_withheld_mean"], W3["nuclear_norm_lam0.015"]["exact_cb_any_w"]],
        "max_sparse_W3_exW": max_sp_w3,
    }

    r2_2 = (
        W3["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] > W3["bilinear_ops_gl_lam0.005"]["exact_cb_any_w"]
        and W3["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] > W3["group_lasso_lam0.015"]["exact_cb_any_w"]
        and W4["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] > W4["bilinear_ops_gl_lam0.005"]["exact_cb_any_w"]
        and W4["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] > W4["group_lasso_lam0.015"]["exact_cb_any_w"]
    )
    bars["R2.2_subspace_beats_axis_alignment"] = {
        "pass": bool(r2_2),
        "W3_nuc_vs_bgl_vs_mgl": [W3["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"], W3["bilinear_ops_gl_lam0.005"]["exact_cb_any_w"], W3["group_lasso_lam0.015"]["exact_cb_any_w"]],
        "W4_nuc_vs_bgl_vs_mgl": [W4["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"], W4["bilinear_ops_gl_lam0.005"]["exact_cb_any_w"], W4["group_lasso_lam0.015"]["exact_cb_any_w"]],
    }
    reading2_pass = r2_1 and r2_2

    # Reading 3
    r3_1 = all(
        W["bilinear_ops"]["id_A_worst"] >= 0.99
        and W["bilinear_ops"]["exact_cb_any_w"] <= 0.20
        and W["bilinear_ops"]["C_eff_rank"] >= 20.0
        for W in (W2, W3, W4)
    )
    bars["R3.1_raw_bilinear_nullspace_fail"] = {
        "pass": bool(r3_1),
        "idAw_W2_W3_W4": [W["bilinear_ops"]["id_A_worst"] for W in (W2, W3, W4)],
        "exW_W2_W3_W4": [W["bilinear_ops"]["exact_cb_any_w"] for W in (W2, W3, W4)],
        "rC_W2_W3_W4": [W["bilinear_ops"]["C_eff_rank"] for W in (W2, W3, W4)],
    }

    bnuc_all4 = all(
        W["bilinear_ops_nuc_lam0.005"]["id_A_worst"] >= 0.98
        and W["bilinear_ops_nuc_lam0.005"]["cb_withheld_mean"] >= 0.90
        and W["bilinear_ops_nuc_lam0.005"]["cb_withheld_worst"] >= 0.85
        and W["bilinear_ops_nuc_lam0.005"]["c_untaught_w_worst"] >= 0.88
        and W["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] >= 0.85
        for W in (W1, W2, W3, W4)
    )
    beats_all_w3_w4 = all(
        W["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] > W[other]["exact_cb_any_w"]
        for W in (W3, W4)
        for other in ("dense", "dense_frob_lam0.005", "bilinear_ops", "fixed_topo_oracle", *sparse_arms)
    )
    r3_2 = bnuc_all4 and beats_all_w3_w4
    bars["R3.2_bilinear_nuc_clears_all4"] = {
        "pass": bool(r3_2),
        "bnuc_all4_thresholds": bool(bnuc_all4),
        "beats_all_W3_W4": bool(beats_all_w3_w4),
        "exW_W1_W2_W3_W4": [W["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] for W in (W1, W2, W3, W4)],
        "cbw_w_W1_W2_W3_W4": [W["bilinear_ops_nuc_lam0.005"]["cb_withheld_worst"] for W in (W1, W2, W3, W4)],
        "cuntww_W1_W2_W3_W4": [W["bilinear_ops_nuc_lam0.005"]["c_untaught_w_worst"] for W in (W1, W2, W3, W4)],
    }

    r3_3 = (
        all(W["bilinear_ops_frob_lam0.005"]["exact_cb_any_w"] >= 0.80 for W in (W2, W3, W4))
        and (W1["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] - W1["bilinear_ops_frob_lam0.005"]["exact_cb_any_w"]) >= 0.25
    )
    bars["R3.3_frob_B1_vs_nuc"] = {
        "pass": bool(r3_3),
        "frob_exW_W1_W2_W3_W4": [W["bilinear_ops_frob_lam0.005"]["exact_cb_any_w"] for W in (W1, W2, W3, W4)],
        "nuc_minus_frob_W1": round(W1["bilinear_ops_nuc_lam0.005"]["exact_cb_any_w"] - W1["bilinear_ops_frob_lam0.005"]["exact_cb_any_w"], 4),
    }
    reading3_pass = r3_1 and r3_2 and r3_3

    n_readings = int(reading1_pass) + int(reading2_pass) + int(reading3_pass)
    verdict = "CONFIRMED" if n_readings == 3 else ("PARTIAL" if n_readings >= 1 else "REJECTED")
    return {
        "verdict": verdict,
        "readings": {"R1": bool(reading1_pass), "R2": bool(reading2_pass), "R3": bool(reading3_pass)},
        "n_subbars_pass": sum(int(b["pass"]) for b in bars.values()),
        "n_subbars_total": len(bars),
        "bars": bars,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    contract_sha = P.sha256_file(CONTRACT_DOC) if CONTRACT_DOC.exists() else None
    seeds = (566,) if args.smoke else FRESH_SEEDS
    steps1 = 80 if args.smoke else 600
    steps2 = 120 if args.smoke else 900
    batch = 48 if args.smoke else 96

    jobs = [(w, a, s, steps1, steps2, batch) for w in WORLD_NAMES for a in CONTRACT_ARMS for s in seeds]
    print(
        f"Track 3 confirmation contract (sha256={str(contract_sha)[:12]}...): "
        f"{len(jobs)} fits ({len(WORLD_NAMES)} worlds x {len(CONTRACT_ARMS)} arms x {len(seeds)} seeds), workers={args.workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    per_seed: dict[str, dict[str, dict[str, Any]]] = {w: {a: {} for a in CONTRACT_ARMS} for w in WORLD_NAMES}
    fit_times: dict[str, dict[str, dict[str, float]]] = {w: {a: {} for a in CONTRACT_ARMS} for w in WORLD_NAMES}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        done = 0
        for w, a, s, m in ex.map(_run_job, jobs):
            fit_times[w][a][str(s)] = m["train_wall_s"]
            per_seed[w][a][str(s)] = {k: v for k, v in m.items() if k != "train_wall_s"}
            done += 1
            if done % 30 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} fits ({time.perf_counter() - t0:.1f}s wall)", flush=True)

    # Bit-for-bit determinism check on 1 representative fit (W2_F2_ord_ord, bilinear_ops_nuc_lam0.005, seed 566)
    t_rep = time.perf_counter()
    rep = run_single_fit("W2_F2_ord_ord", "bilinear_ops_nuc_lam0.005", seeds[0], steps1=steps1, steps2=steps2, batch_per_rel=batch)
    rep_clean = {k: v for k, v in rep.items() if k != "train_wall_s"}
    bit_exact = (rep_clean == per_seed["W2_F2_ord_ord"]["bilinear_ops_nuc_lam0.005"][str(seeds[0])])
    rep_wall = time.perf_counter() - t_rep

    total_wall = time.perf_counter() - t0
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    agg = aggregate_means(per_seed)
    eval_bars = evaluate_contract_bars(agg)

    for wname in WORLD_NAMES:
        spec = P.WORLDS[wname]
        print(f"\n=== {wname} (F={spec.n_factors}, d_topo={spec.topo_dim}, N={spec.n_entities}, {len(seeds)}-seed mean) ===")
        print(f"{'arm':26s} | {'idAw':5s} {'Canc':5s} | {'CBw_m':5s} {'CBw_w':5s} | {'CuntWw':6s} | {'exW':5s} {'exMW':5s} | {'rA':4s} {'rC':4s} | {'actC':4s} {'fCos':5s}")
        for arm in CONTRACT_ARMS:
            m = agg[wname][arm]
            exmw = f"{m['exact_cb_multi_w']:5.3f}" if m["exact_cb_multi_w"] is not None else "  -  "
            actc = f"{m['active_coords_eff']:4.1f}" if m["active_coords_eff"] is not None else "  - "
            fcos = f"{m['factor_reader_coord_cos']:5.3f}" if m["factor_reader_coord_cos"] is not None else "  -  "
            print(
                f"{arm:26s} | {m['id_A_worst']:5.3f} {m['C_anchor_worst']:5.3f} | "
                f"{m['cb_withheld_mean']:5.3f} {m['cb_withheld_worst']:5.3f} | "
                f"{m['c_untaught_w_worst']:6.3f} | "
                f"{m['exact_cb_any_w']:5.3f} {exmw:5s} | "
                f"{m['A_eff_rank']:4.1f} {m['C_eff_rank']:4.1f} | "
                f"{actc:4s} {fcos:5s}"
            )

    print(f"\n=== VERDICT: {eval_bars['verdict']} ({eval_bars['n_subbars_pass']}/{eval_bars['n_subbars_total']} sub-bars, readings={eval_bars['readings']}, bit_exact={bit_exact}) ===")
    for bk, bv in eval_bars["bars"].items():
        print(f"  {bk:38s}: {'PASS' if bv['pass'] else 'FAIL'}  {bv}")

    sci_payload = {
        "experiment": "memory-interface-v6-track3-contract",
        "smoke": args.smoke,
        "contract_sha256": contract_sha,
        "seeds": list(seeds),
        "steps1": steps1,
        "steps2": steps2,
        "batch_per_rel": batch,
        "code_dim": P.CODE_DIM,
        "in_dim": P.IN_DIM,
        "noise_std": P.NOISE_STD,
        "bit_exact_repro": bit_exact,
        "evaluation": eval_bars,
        "means": agg,
        "per_seed": per_seed,
    }
    sci_bytes = json.dumps(sci_payload, indent=2, sort_keys=True).encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    suffix = "-smoke" if args.smoke else ""
    out_sci = REPORTS / f"memory-interface-v6-track3-contract{suffix}.json.gz"
    out_rt = REPORTS / f"memory-interface-v6-track3-contract{suffix}-runtime.json"
    REPORTS.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_sci, "wb") as f:
        f.write(sci_bytes)

    rt_payload = {
        "experiment": "memory-interface-v6-track3-contract",
        "smoke": args.smoke,
        "command": " ".join(sys.argv),
        "runner_sha256": P.sha256_file(Path(__file__)),
        "pilot_module_sha256": P.sha256_file(Path(P.__file__)),
        "contract_sha256": contract_sha,
        "sci_uncompressed_sha256": sci_sha,
        "git": P.git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "workers": args.workers,
        "torch_num_threads_per_worker": 1,
        "n_fits": len(jobs) + 1,
        "bit_exact_repro": bit_exact,
        "repro_check_wall_s": round(rep_wall, 3),
        "total_wall_s": round(total_wall, 3),
        "sum_fit_wall_s": round(sum(t for wd in fit_times.values() for ad in wd.values() for t in ad.values()), 3),
        "parent_peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
        "peak_cuda_bytes": None,
        "fit_wall_s": fit_times,
    }
    out_rt.write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {out_sci.name} (sha256={sci_sha[:12]}...) and {out_rt.name}")
    print(f"Total wall={total_wall:.1f}s ({total_wall/60:.2f} min), sum_fit_wall={rt_payload['sum_fit_wall_s']:.1f}s, parent_peak_rss={peak_rss_kb/1024:.1f} MiB")


if __name__ == "__main__":
    main()
