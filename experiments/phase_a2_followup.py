"""Phase A.2 Targeted Follow-Up runner: Tighter A2 Gate + Gentle Keep-Best A3 Docking (fresh seeds 591-595).

Spec: docs/phase-a2-followup.md (frozen before running).
Outputs:
  reports/phase-a2-followup[-smoke].json.gz       deterministic scientific results + bar verdicts
  reports/phase-a2-followup[-smoke]-runtime.json  hashes, env/BLAS, wall/worker CPU seconds, peak RSS

Usage:
  .venv/bin/python -m experiments.phase_a2_followup --smoke
  .venv/bin/python -m experiments.phase_a2_followup --workers 5
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import phase_a_core as C
from experiments import phase_a_pilot as P
from experiments import memory_interface_v6_track3_pilot as T3P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SPEC_DOC = ROOT / "docs" / "phase-a2-followup.md"
FRESH_SEEDS = (591, 592, 593, 594, 595)


# ---------------------------------------------------------------------------
# A2 with tightened certification gate + 6:1 skewed ablation + structured N=1024
# ---------------------------------------------------------------------------

def run_a2_followup_episode(
    A_prior: np.ndarray,
    A_target: np.ndarray,
    true_rel_B_to_A: np.ndarray | None,
    true_ent_B_to_A: np.ndarray | None,
    *,
    use_support_norm: bool = True,
    skew_ratio: float = 1.0,
    step_budget: int = 420,
    seed: int = 591,
    tau_align: float = 0.90,
    min_obs_edges: int = 140,
    max_qap_obj: float = 0.30,
) -> dict[str, Any]:
    R, N, _ = A_target.shape
    rng = np.random.default_rng(seed * 419 + (7 if use_support_norm else 13) + int(100 * skew_ratio))
    aligner = C.OnlineAnalogyAligner(
        A_prior, tau_align=tau_align, min_obs_edges=min_obs_edges, max_qap_obj=max_qap_obj
    )

    A_obs = np.zeros_like(A_target, dtype=bool)
    avail = np.zeros((R, N), dtype=bool)
    s_curr = 0
    adj_move: dict[int, list[tuple[int, int]]] = {}
    certified_at_step = None
    cert_snapshot: dict[str, Any] | None = None
    last_res: dict[str, Any] = {"certified": False, "s_match": 0.0}
    false_commits = 0

    for step in range(1, step_budget + 1):
        unprobed_here = [r for r in range(R) if not avail[r, s_curr]]
        if unprobed_here:
            if skew_ratio > 1.0:
                weights = np.array([skew_ratio if r < 3 else 1.0 for r in unprobed_here], dtype=np.float64)
                weights /= weights.sum()
                a = int(rng.choice(unprobed_here, p=weights))
            else:
                a = min(unprobed_here, key=lambda r: (int(avail[r].sum()), float(rng.random())))
        else:
            dist, parent = C.shortest_paths_from(N, adj_move, s_curr)
            cands = [u for u in dist if any(not avail[r, u] for r in range(R))]
            if not cands:
                break
            if aligner.S_align is not None and not aligner.certified:
                best_u = max(cands, key=lambda u: (aligner.orbit_entropy(u) + 0.2) / (1.0 + dist[u]))
            else:
                best_u = min(cands, key=lambda u: dist[u])
            path = C.reconstruct_action_path(parent, s_curr, best_u)
            if path:
                _, a = path[0]
            else:
                unp = [r for r in range(R) if not avail[r, s_curr]]
                a = min(unp, key=lambda r: (int(avail[r].sum()), float(rng.random())))

        targets = np.flatnonzero(A_target[a, s_curr]).tolist()
        avail[a, s_curr] = True
        for t in targets:
            A_obs[a, s_curr, t] = True
        if len(targets) == 1:
            nxt = targets[0]
            lst = adj_move.setdefault(s_curr, [])
            if (a, nxt) not in lst:
                lst.append((a, nxt))
            s_curr = nxt

        if step % 24 == 0 or step == step_budget:
            res = aligner.update(A_obs, avail, use_support_norm=use_support_norm, seed=seed + step)
            last_res = res
            if res["certified"] and certified_at_step is None:
                certified_at_step = step
                if true_rel_B_to_A is None:
                    false_commits += 1
                else:
                    cert_snapshot = {
                        "step": step,
                        "obs_edge_frac": float(avail.mean()),
                        "goals": P._eval_a2_sparse_goals(A_target, A_obs, avail, aligner, res["pred_A"], rng),
                    }
                    pred_A = res["pred_A"]
                    inv_A_to_B = {ua: ub for ub, ua in pred_A.items()}
                    pred_unobs = np.zeros_like(A_target, dtype=bool)
                    unobs_mask = np.zeros((R, N), dtype=bool)
                    for ub in pred_A:
                        for rb in range(R):
                            if not avail[rb, ub]:
                                unobs_mask[rb, ub] = True
                                vb_list, _ = aligner.analogy_edge_prior(ub, rb, pred_A, inv_A_to_B)
                                for vb in vb_list:
                                    pred_unobs[rb, ub, vb] = True
                    cert_snapshot["unvisited_f1_at_cert"] = (
                        P.f1_bool(pred_unobs[unobs_mask], A_target[unobs_mask])["f1"] if unobs_mask.any() else 1.0
                    )
                    break

    rel_acc = 0.0
    ent_acc = 0.0
    if "rel_map" in last_res and true_rel_B_to_A is not None:
        rmap = last_res["rel_map"]
        rel_acc = float(np.mean([rmap[r] == int(true_rel_B_to_A[r]) for r in range(R)]))
    if last_res.get("certified") and true_ent_B_to_A is not None:
        pred_A = last_res["pred_A"]
        ent_acc = float(np.mean([pred_A[u] == int(true_ent_B_to_A[u]) for u in pred_A]))

    return {
        "certified": bool(last_res.get("certified", False)),
        "certified_at_step": certified_at_step,
        "s_match": float(last_res.get("s_match", 0.0)),
        "rel_acc": rel_acc,
        "ent_acc": ent_acc,
        "false_commits": false_commits,
        "cert_snapshot": cert_snapshot,
    }


def run_a2_structured_n1024(seed: int) -> dict[str, Any]:
    """Structured N=1,024 scaling check (128 / 1,024 = 12.5% explored) with non-trivial C_rst algebra."""
    t0 = time.perf_counter()
    fam = P.build_a2_world_family(n=1024, seed=seed)
    A_A, A_B = fam["A_A"], fam["A_B"]
    rel_perm = fam["rel_perm_B_to_A"]
    inv_ent = fam["inv_ent_B_to_A"]
    R, N, _ = A_B.shape

    A_obs = np.zeros_like(A_B, dtype=bool)
    avail = np.zeros((R, N), dtype=bool)
    visited = [0]
    seen = {0}
    q = deque([0])
    while q and len(visited) < 128:
        u = q.popleft()
        for r in range(R):
            avail[r, u] = True
            for t in np.flatnonzero(A_B[r, u]).tolist():
                A_obs[r, u, t] = True
                if t not in seen and len(visited) < 128:
                    seen.add(t)
                    visited.append(t)
                    q.append(t)

    aligner = C.OnlineAnalogyAligner(A_A, tau_align=0.90, min_obs_edges=140, max_qap_obj=0.30)
    res0 = aligner.update(A_obs, avail, use_support_norm=True, anchors_B_to_A=None, seed=seed)
    rel0 = float(np.mean([res0["rel_map"][r] == int(rel_perm[r]) for r in range(R)]))
    ent0 = float(np.mean([res0["pred_A"][u] == int(inv_ent[u]) for u in res0["pred_A"]]))
    res1 = aligner.update(A_obs, avail, use_support_norm=True, anchors_B_to_A={0: int(inv_ent[0])}, seed=seed)
    rel1 = float(np.mean([res1["rel_map"][r] == int(rel_perm[r]) for r in range(R)]))
    ent1 = float(np.mean([res1["pred_A"][u] == int(inv_ent[u]) for u in res1["pred_A"]]))
    return {
        "n_world": 1024,
        "n_explored_nodes": len(visited),
        "zero_anchor": {"certified": bool(res0["certified"]), "s_match": float(res0["s_match"]), "rel_acc": rel0, "ent_acc": ent0},
        "one_anchor": {"certified": bool(res1["certified"]), "s_match": float(res1["s_match"]), "rel_acc": rel1, "ent_acc": ent1},
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# A3 with gentle keep-best refinement + stronger local_only (25 slate steps)
# ---------------------------------------------------------------------------

def run_a3_followup_world(world_name: str, seed: int, smoke: bool = False, lam_reg: float = 0.002) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    spec = T3P.WORLDS[world_name]
    world = T3P.MultiFactorWorld(spec, seed=seed, device=device)
    steps1 = 200 if smoke else 600
    steps2_all = 300 if smoke else 1200
    distill_steps = 200 if smoke else 600
    half_b = 48

    torch.manual_seed(seed * 101 + sum(ord(ch) for ch in world_name))
    gen = torch.Generator(device=device).manual_seed(seed * 101 + 17)

    enc_A = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    enc_B = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    reader = T3P.BilinearRelReader(T3P.CODE_DIM, len(world.rels), n_branches=4, n_basis=16)

    def score_rel(ca: torch.Tensor, cb: torch.Tensor, ri: int, branch_noise: float = 0.0) -> torch.Tensor:
        Mf = torch.einsum("kh,hij->kij", reader.cf[ri], reader.B)
        Mb = torch.einsum("kh,hji->kij", reader.cb[ri], reader.B)
        M = Mf + Mb
        qa = torch.einsum("bd,kdc->bkc", ca, M)
        lk = (qa * cb.unsqueeze(1)).sum(dim=-1) + reader.bias[ri].unsqueeze(0)
        if branch_noise > 0.0:
            lk = lk + torch.randn(lk.shape, generator=gen, device=lk.device, dtype=lk.dtype) * branch_noise
        return torch.logsumexp(lk, dim=-1)

    p1_params = list(enc_A.parameters()) + list(enc_B.parameters()) + list(reader.parameters())
    opt1 = torch.optim.Adam(p1_params, lr=3e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps1, eta_min=1.5e-4)
    for step in range(1, steps1 + 1):
        opt1.zero_grad(set_to_none=True)
        b_noise = 1.0 * max(0.0, 1.0 - step / (0.5 * steps1))
        tl = torch.zeros(())
        nt = 0
        for ri, rname in enumerate(world.rels):
            pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
            for enc, sense in ((enc_A, "A"), (enc_B, "B")):
                ia, ib, y = T3P.sample_pairs(pos, neg, half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(enc(world.sample_obs(sense, ia, gen)), enc(world.sample_obs(sense, ib, gen)), ri, b_noise), y
                )
                nt += 1
        for fi in range(world.F):
            rname = f"same_{fi}"
            ri = world.rels.index(rname)
            ia, ib, y = T3P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
            ca = enc_A(world.sample_obs("A", ia, gen))
            cb = enc_B(world.sample_obs("B", ib, gen))
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca, cb, ri, b_noise), y)
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cb, ca, ri, b_noise), y)
            nt += 1
        reg = lam_reg * (reader.B.pow(2).sum() + reader.cf.pow(2).sum() + reader.cb.pow(2).sum()) if lam_reg > 0 else 0.0
        (tl / nt + reg).backward()
        torch.nn.utils.clip_grad_norm_(p1_params, 5.0)
        opt1.step()
        sched1.step()

    for p in p1_params:
        p.requires_grad_(False)
    with torch.no_grad():
        ea_proto = enc_A(world.proto_t["A"]).clone()
        eb_proto = enc_B(world.proto_t["B"]).clone()
        ab_snap_p1 = torch.cat([ea_proto, eb_proto], dim=0)

    def eval_encoder_c(enc_c: nn.Module) -> dict[str, Any]:
        class Wrap(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoders = nn.ModuleDict({"A": enc_A, "B": enc_B, "C": enc_c})
                self.per_rel_readers = None
                self.shared_proj = None
                self.per_rel_proj = None
                self.shared_reader = None
            def encode(self, s: str, x: torch.Tensor) -> torch.Tensor:
                return self.encoders[s](x)
            def score_rel(self, ca: torch.Tensor, cb: torch.Tensor, ri: int) -> torch.Tensor:
                return score_rel(ca, cb, ri, 0.0)
        res = T3P.evaluate_model(world, Wrap())
        with torch.no_grad():
            ab_after = torch.cat([enc_A(world.proto_t["A"]), enc_B(world.proto_t["B"])], dim=0)
            drift = float((ab_after - ab_snap_p1).norm(dim=-1).mean())
        return {
            "idAw": res["id_A_worst"],
            "exW": res["exact_cb_any_w"],
            "Canc": res["C_anchor_mean"],
            "CuntWw": res["c_untaught_w_worst"],
            "rA": res["geom"]["A_eff_rank"],
            "rC": res["geom"]["C_eff_rank"],
            "drift": drift,
        }

    def distill_and_eval(docked_codes: torch.Tensor, arm_name: str, t_start: float) -> dict[str, Any]:
        torch.manual_seed(seed * 701 + sum(ord(ch) for ch in arm_name))
        enc_c = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
        opt_c = torch.optim.Adam(enc_c.parameters(), lr=3e-3)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=distill_steps, eta_min=1.5e-4)
        gc = torch.Generator(device=device).manual_seed(seed * 701 + 33)
        idx_all = torch.arange(world.N, dtype=torch.long)
        for _ in range(distill_steps):
            opt_c.zero_grad(set_to_none=True)
            loss_c = (enc_c(world.sample_obs("C", idx_all, gc)) - docked_codes).pow(2).mean()
            loss_c.backward()
            opt_c.step()
            sched_c.step()
        m_arm = eval_encoder_c(enc_c)
        m_arm["wall_s"] = time.perf_counter() - t_start
        return m_arm

    p1_wall = time.perf_counter() - t0
    arms_out: dict[str, Any] = {}
    docker = C.AnchorOutwardDocker(reader, ea_proto, code_dim=T3P.CODE_DIM)

    # Arm 1: all_at_once_frozen_dock (Track 3 MLP baseline)
    ta = time.perf_counter()
    torch.manual_seed(seed * 701 + 1)
    enc_c_all = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    opt_all = torch.optim.Adam(enc_c_all.parameters(), lr=3e-3)
    sched_all = torch.optim.lr_scheduler.CosineAnnealingLR(opt_all, T_max=steps2_all, eta_min=1.5e-4)
    g2 = torch.Generator(device=device).manual_seed(seed * 701 + 99)
    for step in range(1, steps2_all + 1):
        opt_all.zero_grad(set_to_none=True)
        tau = 3.0 - 2.0 * min(1.0, step / (0.6 * steps2_all))
        tl = torch.zeros(())
        nt = 0
        for fi in range(world.F):
            ri = world.rels.index(f"same_{fi}")
            ic, ia2, yc = T3P.sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, g2)
            with torch.no_grad():
                ca2 = enc_A(world.sample_obs("A", ia2, g2))
            cc = enc_c_all(world.sample_obs("C", ic, g2))
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cc, ca2, ri) / tau, yc)
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca2, cc, ri) / tau, yc)
            nt += 1
        for ri, rname in enumerate(world.rels):
            if world.rel_type[rname] != "anchor":
                continue
            ia, ib, y = T3P.sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, g2)
            tl = tl + F.binary_cross_entropy_with_logits(
                score_rel(enc_c_all(world.sample_obs("C", ia, g2)), enc_c_all(world.sample_obs("C", ib, g2)), ri) / tau, y
            )
            nt += 1
        (tl / nt).backward()
        torch.nn.utils.clip_grad_norm_(enc_c_all.parameters(), 5.0)
        opt_all.step()
        sched_all.step()
    m_all = eval_encoder_c(enc_c_all)
    m_all["wall_s"] = time.perf_counter() - ta
    arms_out["all_at_once_frozen_dock"] = m_all

    # Arm 2: all_at_once_proto_distill (random ec_table + global pass, NO outward wave)
    tp = time.perf_counter()
    ec_rand = docker.dock_all_at_once_proto(world, n_ref_steps=250 if smoke else 500, seed=seed)
    arms_out["all_at_once_proto_distill"] = distill_and_eval(ec_rand, "all_at_once_proto_distill", tp)

    # Arm 3: anchor_outward_local_only (m <= 16 local slate, 25 steps, NO global pass)
    tl_t = time.perf_counter()
    ec_loc = docker.dock_world_anchor_outward(
        world, init_mode="k_branch_multistart", use_neg_contrast=True,
        steps_per_entity=25 if smoke else 45, refine_mode="local_slate", local_slate_steps=25, seed=seed,
    )
    arms_out["anchor_outward_local_only"] = distill_and_eval(ec_loc, "anchor_outward_local_only", tl_t)

    # Arms 4-6: gentle keep-best local_then_gentle_global + avg_init + no_neg ablations
    for arm_name, init_mode, use_neg in (
        ("anchor_outward_kbranch_neg", "k_branch_multistart", True),
        ("anchor_outward_avg_init", "avg_branch_init", True),
        ("anchor_outward_no_neg", "k_branch_multistart", False),
    ):
        tb = time.perf_counter()
        ec_d = docker.dock_world_anchor_outward(
            world, init_mode=init_mode, use_neg_contrast=use_neg,
            steps_per_entity=25 if smoke else 45,
            refine_mode="local_then_gentle_global",
            refine_rounds=1 if smoke else 2,
            local_slate_steps=25,
            seed=seed,
        )
        arms_out[arm_name] = distill_and_eval(ec_d, arm_name, tb)

    return {"world": world_name, "N": world.N, "lam_reg": lam_reg, "p1_wall_s": p1_wall, "arms": arms_out}


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    tw0, tc0 = time.perf_counter(), time.process_time()

    # --- A2 Follow-up ---
    ta2 = time.perf_counter()
    n_a2 = 64 if smoke else 128
    budget_a2 = 240 if smoke else 420
    min_edges = 70 if smoke else 140
    fam = P.build_a2_world_family(n=n_a2, seed=seed)
    a2_out = {
        "iso_norm": run_a2_followup_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed, min_obs_edges=min_edges),
        "iso90_perturbed": run_a2_followup_episode(fam["A_A"], fam["A_B90"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed, min_obs_edges=min_edges),
        "iso_skewed6_norm": run_a2_followup_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, skew_ratio=6.0, step_budget=budget_a2, seed=seed, min_obs_edges=min_edges),
        "iso_skewed6_unnorm": run_a2_followup_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=False, skew_ratio=6.0, step_budget=budget_a2, seed=seed, min_obs_edges=min_edges),
        "noniso_W_C_control": run_a2_followup_episode(fam["A_A"], fam["A_C"], None, None, use_support_norm=True, step_budget=budget_a2, seed=seed, min_obs_edges=min_edges),
        "structured_n1024": {"skipped": True} if smoke else run_a2_structured_n1024(seed=seed),
    }
    a2_wall = time.perf_counter() - ta2

    # --- A3 Follow-up ---
    ta3 = time.perf_counter()
    a3_out: dict[str, Any] = {"W2_F2_ord_ord": run_a3_followup_world("W2_F2_ord_ord", seed=seed, smoke=smoke, lam_reg=0.002)}
    if not smoke:
        a3_out["W4_F3_mixed"] = run_a3_followup_world("W4_F3_mixed", seed=seed, smoke=False, lam_reg=0.002)
        a3_out["W2_lam0_nullspace_ctrl"] = run_a3_followup_world("W2_F2_ord_ord", seed=seed, smoke=False, lam_reg=0.0)
    a3_wall = time.perf_counter() - ta3

    sci = {"seed": seed, "A2": P.strip_runtime(a2_out), "A3": P.strip_runtime(a3_out)}
    rt = {
        "seed": seed,
        "worker_wall_seconds": time.perf_counter() - tw0,
        "worker_cpu_seconds": time.process_time() - tc0,
        "worker_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "a2_wall_seconds": a2_wall,
        "a3_wall_seconds": a3_wall,
    }
    return seed, sci, rt


def evaluate_bars(per_seed: dict[str, Any], bit_exact: bool, smoke: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    ns = len(seeds)

    iso = [per_seed[s]["A2"]["iso_norm"] for s in seeds]
    iso_cert_ok = [bool(x["certified"]) and (x["certified_at_step"] or 9999) <= 360 for x in iso]
    iso_rel = [x["rel_acc"] for x in iso]
    iso_ent = [x["ent_acc"] for x in iso]
    iso_unv = [x["cert_snapshot"]["unvisited_f1_at_cert"] if x["cert_snapshot"] else 0.0 for x in iso]
    iso_solve = [x["cert_snapshot"]["goals"]["analogy_solve"] if x["cert_snapshot"] else 0.0 for x in iso]
    iso_beats_dyna = []
    for x in iso:
        if not x["cert_snapshot"]:
            iso_beats_dyna.append(False)
            continue
        g = x["cert_snapshot"]["goals"]
        iso_beats_dyna.append(
            (g["analogy_solve"] >= g["dyna_no_analogy_solve"] + 0.10)
            or (g["mean_dyna_len"] is not None and g["mean_analogy_len"] <= 0.75 * g["mean_dyna_len"])
        )

    p90 = [per_seed[s]["A2"]["iso90_perturbed"] for s in seeds]
    p90_cert = [x for x in p90 if x["certified"] and x["cert_snapshot"]]
    p90_solve = [x["cert_snapshot"]["goals"]["analogy_solve"] for x in p90_cert]
    p90_edges = [x["cert_snapshot"]["goals"]["analogy_edges_used"] for x in p90_cert]
    p90_len_rat = [
        x["cert_snapshot"]["goals"]["mean_analogy_len"] / max(1e-6, x["cert_snapshot"]["goals"]["mean_dyna_len"])
        for x in p90_cert if x["cert_snapshot"]["goals"]["mean_dyna_len"] is not None
    ]

    sk_n = [per_seed[s]["A2"]["iso_skewed6_norm"] for s in seeds]
    sk_u = [per_seed[s]["A2"]["iso_skewed6_unnorm"] for s in seeds]
    sk_n_sm = [x["s_match"] for x in sk_n]
    sk_u_sm = [x["s_match"] for x in sk_u]
    sk_n_rel = [x["rel_acc"] for x in sk_n]
    sk_u_rel = [x["rel_acc"] for x in sk_u]
    sk_bump_wins = sum(
        1 for n_, u_ in zip(sk_n, sk_u)
        if n_["cert_snapshot"] and u_["cert_snapshot"]
        and n_["cert_snapshot"]["goals"]["mean_bumps"] < u_["cert_snapshot"]["goals"]["mean_bumps"]
    )

    wc = [per_seed[s]["A2"]["noniso_W_C_control"] for s in seeds]
    wc_ok = [(not bool(x["certified"])) and x["false_commits"] == 0 and x["s_match"] < 0.40 for x in wc]

    n1k = [per_seed[s]["A2"]["structured_n1024"] for s in seeds]
    if smoke:
        n1k_pass = True
        n1k_info: dict[str, Any] = {"skipped_smoke": True}
    else:
        r_ok = [x["one_anchor"]["rel_acc"] == 1.0 for x in n1k]
        o_ok = [x["one_anchor"]["certified"] and x["one_anchor"]["s_match"] >= 0.90 and x["one_anchor"]["ent_acc"] >= 0.80 for x in n1k]
        n1k_pass = all(r_ok) and all(o_ok)
        n1k_info = {
            "rel_exact": sum(r_ok),
            "one_anchor_ok": sum(o_ok),
            "mean_zero_anchor_ent": float(np.mean([x["zero_anchor"]["ent_acc"] for x in n1k])),
            "mean_one_anchor_ent": float(np.mean([x["one_anchor"]["ent_acc"] for x in n1k])),
        }

    a2_bars = {
        "F-A2.1": {
            "pass": (
                all(iso_cert_ok)
                and float(np.mean(iso_rel)) >= 0.98
                and float(np.mean(iso_ent)) >= 0.95
                and float(np.mean(iso_unv)) >= 0.88
                and float(np.mean(iso_solve)) >= 0.95
                and all(iso_beats_dyna)
            ),
            "cert_count": sum(iso_cert_ok),
            "mean_rel": float(np.mean(iso_rel)),
            "mean_ent": float(np.mean(iso_ent)),
            "mean_unvis_f1": float(np.mean(iso_unv)),
            "mean_solve": float(np.mean(iso_solve)),
            "beats_dyna_count": sum(iso_beats_dyna),
        },
        "F-A2.2": {
            "pass": (
                len(p90_cert) >= max(1, ns - 1)
                and (len(p90_solve) > 0 and float(np.mean(p90_solve)) >= 0.95)
                and (len(p90_edges) > 0 and float(np.mean(p90_edges)) >= 20.0)
                and (len(p90_len_rat) > 0 and float(np.mean(p90_len_rat)) <= 0.80)
            ),
            "cert_count": len(p90_cert),
            "mean_solve": float(np.mean(p90_solve)) if p90_solve else 0.0,
            "mean_analogy_edges": float(np.mean(p90_edges)) if p90_edges else 0.0,
            "mean_len_ratio": float(np.mean(p90_len_rat)) if p90_len_rat else 1.0,
        },
        "F-A2.3": {
            "pass": (
                float(np.mean(sk_n_sm)) >= float(np.mean(sk_u_sm)) + 0.02
                or float(np.mean(sk_n_rel)) >= float(np.mean(sk_u_rel)) + 0.10
                or sk_bump_wins >= max(1, ns - 1)
            ),
            "mean_norm_smatch": float(np.mean(sk_n_sm)),
            "mean_unnorm_smatch": float(np.mean(sk_u_sm)),
            "mean_norm_rel": float(np.mean(sk_n_rel)),
            "mean_unnorm_rel": float(np.mean(sk_u_rel)),
            "bump_wins": sk_bump_wins,
        },
        "F-A2.4": {"pass": all(wc_ok), "false_commits_total": sum(x["false_commits"] for x in wc), "max_smatch": float(np.max([x["s_match"] for x in wc]))},
        "F-A2.5": {"pass": n1k_pass, **n1k_info},
    }

    all_drifts = [av["drift"] for s in seeds for wd in per_seed[s]["A3"].values() for av in wd["arms"].values()]
    all_idaw = [av["idAw"] for s in seeds for wn, wd in per_seed[s]["A3"].items() if wn != "W2_lam0_nullspace_ctrl" for av in wd["arms"].values()]
    w2_ao = [per_seed[s]["A3"]["W2_F2_ord_ord"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
    w2_all = [per_seed[s]["A3"]["W2_F2_ord_ord"]["arms"]["all_at_once_frozen_dock"]["exW"] for s in seeds]

    if smoke:
        a3_bars = {
            "F-A3.1": {"pass": max(all_drifts) == 0.0 and min(all_idaw) >= 0.99, "max_drift": max(all_drifts), "min_idAw": min(all_idaw)},
            "F-A3.2": {"pass": True, "smoke_w2_ao": w2_ao, "smoke_w2_all": w2_all},
            "F-A3.3": {"pass": True, "skipped_smoke": True},
            "F-A3.4": {"pass": True, "skipped_smoke": True},
            "F-A3.5": {"pass": True, "skipped_smoke": True},
        }
    else:
        w4_ao = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
        w4_all = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["all_at_once_frozen_dock"]["exW"] for s in seeds]
        w4_loc = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_local_only"]["exW"] for s in seeds]
        w4_pdis = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["all_at_once_proto_distill"]["exW"] for s in seeds]
        w4_avg = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_avg_init"]["exW"] for s in seeds]
        w4_nneg = [per_seed[s]["A3"]["W4_F3_mixed"]["arms"]["anchor_outward_no_neg"]["exW"] for s in seeds]
        lam0_exw = [per_seed[s]["A3"]["W2_lam0_nullspace_ctrl"]["arms"]["anchor_outward_kbranch_neg"]["exW"] for s in seeds]
        lam0_rc = [per_seed[s]["A3"]["W2_lam0_nullspace_ctrl"]["arms"]["anchor_outward_kbranch_neg"]["rC"] for s in seeds]

        a3_bars = {
            "F-A3.1": {"pass": max(all_drifts) == 0.0 and min(all_idaw) >= 0.99, "max_drift": float(max(all_drifts)), "min_idAw": float(min(all_idaw))},
            "F-A3.2": {
                "pass": (
                    float(np.mean(w2_ao)) >= 0.95
                    and float(np.mean(w4_ao)) >= 0.95
                    and float(np.mean(w2_ao)) - float(np.mean(w2_all)) >= 0.15
                    and float(np.mean(w4_ao)) - float(np.mean(w4_all)) >= 0.15
                    and all(a > b for a, b in zip(w2_ao, w2_all))
                    and all(a > b for a, b in zip(w4_ao, w4_all))
                ),
                "w2_ao_mean": float(np.mean(w2_ao)),
                "w2_all_mean": float(np.mean(w2_all)),
                "w4_ao_mean": float(np.mean(w4_ao)),
                "w4_all_mean": float(np.mean(w4_all)),
            },
            "F-A3.3": {
                "pass": (
                    float(np.mean(w4_loc)) >= 0.90
                    and float(np.mean(w4_loc)) - float(np.mean(w4_pdis)) >= 0.15
                    and all(a > b for a, b in zip(w4_loc, w4_pdis))
                ),
                "w4_local_only_mean": float(np.mean(w4_loc)),
                "w4_proto_distill_mean": float(np.mean(w4_pdis)),
            },
            "F-A3.4": {
                "pass": (
                    float(np.mean(w4_ao)) - float(np.mean(w4_nneg)) >= 0.15
                    and all(a > b for a, b in zip(w4_ao, w4_nneg))
                    and float(np.mean(w4_ao)) >= float(np.mean(w4_avg))
                ),
                "w4_ao_mean": float(np.mean(w4_ao)),
                "w4_no_neg_mean": float(np.mean(w4_nneg)),
                "w4_avg_init_mean": float(np.mean(w4_avg)),
            },
            "F-A3.5": {
                "pass": float(np.mean(lam0_exw)) <= 0.60 and float(np.mean(lam0_rc)) >= 18.0,
                "lam0_exW_mean": float(np.mean(lam0_exw)),
                "lam0_rC_mean": float(np.mean(lam0_rc)),
            },
        }

    return {
        "D1_bit_exact": bit_exact,
        "A2_bars": a2_bars,
        "A3_bars": a3_bars,
        "A2_VERDICT": "CONFIRMED" if (bit_exact and all(b["pass"] for b in a2_bars.values())) else "REJECTED",
        "A3_VERDICT": "CONFIRMED" if (bit_exact and all(b["pass"] for b in a3_bars.values())) else "REJECTED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A.2 Follow-Up (fresh seeds 591-595)")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke
    seeds = (520,) if smoke else FRESH_SEEDS
    workers = 1 if smoke else min(args.workers, len(seeds))
    name = "phase-a2-followup-smoke" if smoke else "phase-a2-followup"

    t0, c0 = time.perf_counter(), time.process_time()
    per_seed_sci: dict[str, Any] = {}
    per_seed_rt: dict[str, Any] = {}

    if workers == 1:
        for s in seeds:
            sd, sci, rt = _run_seed_worker((s, smoke))
            per_seed_sci[str(sd)] = sci
            per_seed_rt[str(sd)] = rt
            print(f"[A.2-FU] seed {sd} done in {rt['worker_wall_seconds']:.1f}s", flush=True)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sd, sci, rt in ex.map(_run_seed_worker, [(s, smoke) for s in seeds]):
                per_seed_sci[str(sd)] = sci
                per_seed_rt[str(sd)] = rt
                print(f"[A.2-FU] seed {sd} done in {rt['worker_wall_seconds']:.1f}s (cpu={rt['worker_cpu_seconds']:.1f}s)", flush=True)

    # Bit-exact check
    td0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fam_det = P.build_a2_world_family(n=64 if smoke else 128, seed=seeds[0])
    a2_r1 = P.strip_runtime(run_a2_followup_episode(fam_det["A_A"], fam_det["A_B"], fam_det["rel_perm_B_to_A"], fam_det["inv_ent_B_to_A"], use_support_norm=True, step_budget=240 if smoke else 420, seed=seeds[0], min_obs_edges=70 if smoke else 140))
    a2_r2 = P.strip_runtime(run_a2_followup_episode(fam_det["A_A"], fam_det["A_B"], fam_det["rel_perm_B_to_A"], fam_det["inv_ent_B_to_A"], use_support_norm=True, step_budget=240 if smoke else 420, seed=seeds[0], min_obs_edges=70 if smoke else 140))
    a3_r1 = P.strip_runtime(run_a3_followup_world("W2_F2_ord_ord", seed=seeds[0], smoke=True, lam_reg=0.002))
    a3_r2 = P.strip_runtime(run_a3_followup_world("W2_F2_ord_ord", seed=seeds[0], smoke=True, lam_reg=0.002))
    bit_exact = (a2_r1 == a2_r2) and (a3_r1 == a3_r2)
    det_wall = time.perf_counter() - td0

    verdicts = evaluate_bars(per_seed_sci, bit_exact=bit_exact, smoke=smoke)
    sci_payload = {"followup": name, "seeds": list(seeds), "smoke": smoke, "bit_exact": bit_exact, "verdicts": verdicts, "per_seed": per_seed_sci}

    agg_worker_cpu = sum(v["worker_cpu_seconds"] for v in per_seed_rt.values())
    max_worker_rss = max(v["worker_peak_rss_mb"] for v in per_seed_rt.values())
    rt_payload = {
        "followup": name,
        "seeds": list(seeds),
        "smoke": smoke,
        "workers": workers,
        "git": P.git_info(),
        "hashes_sha256": {
            "phase-a2-followup.md": P.sha256_file(SPEC_DOC),
            "phase_a_core.py": P.sha256_file(ROOT / "experiments" / "phase_a_core.py"),
            "phase_a2_followup.py": P.sha256_file(ROOT / "experiments" / "phase_a2_followup.py"),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "torch_num_threads_per_worker": 1,
            "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "dtype": "float32",
        },
        "total_wall_seconds": time.perf_counter() - t0,
        "parent_cpu_seconds": time.process_time() - c0,
        "aggregate_worker_cpu_seconds": agg_worker_cpu,
        "bit_exact_wall_seconds": det_wall,
        "max_worker_peak_rss_mb": max_worker_rss,
        "per_seed_runtime": per_seed_rt,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    with gzip.open(REPORTS / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(sci_payload, fh, indent=2, sort_keys=True)
    (REPORTS / f"{name}-runtime.json").write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== {name} DONE (wall={rt_payload['total_wall_seconds']:.1f}s, worker_cpu={agg_worker_cpu:.1f}s, bit_exact={bit_exact}) ===")
    print(f"A2_VERDICT: {verdicts['A2_VERDICT']} | A3_VERDICT: {verdicts['A3_VERDICT']}")
    for k, v in verdicts["A2_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")
    for k, v in verdicts["A3_bars"].items():
        print(f"  {k}: PASS={v['pass']} {v}")


if __name__ == "__main__":
    main()
