"""Step 3 / Track 3 targeted follow-up: replay-free frozen-core sensory docking & factorized L2 (fresh seeds 571-575).

Directly tests the two causal mechanisms surfaced by the post-Track-3 review of commit bcc0de9:
  1. Replay-free frozen-core Phase-2 docking: freezing (E_A, E_B, bilinear_reader) after Phase 1 and
     training ONLY E_C on symmetric same_f(C, A) + same_f(A, C) + single-factor step anchors (zero A/B
     replay, exact zero drift on A & B), with vs. without Phase-2 logit temperature annealing (tau: 3 -> 1)
     to prevent vanishing BCE gradients on frozen high-margin logits.
  2. Factorized (B, cf, cb) explicit L2 decay (v6-faithful variational nuclear norm, Rennie & Srebro 2005
     / architecture-and-next-directions §4.1 B4) vs. expanded-M Frobenius L2 (Theorem B1) vs. unregularized
     lam = 0 negative control, plus v6-style annealed branch-score noise (sigma: 1.0 -> 0).

Evaluated across all 4 worlds (W1_F1_count, W2_F2_ord_ord, W3_F2_ord_cat, W4_F3_mixed) on 5 fresh,
previously unused seeds (571-575): 6 arms x 4 worlds x 5 seeds = 120 fits + 1 bit-exact repeat.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track3_docking_followup [--workers 10] [--smoke]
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import memory_interface_v6_track3_pilot as P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

FRESH_SEEDS = (571, 572, 573, 574, 575)
WORLD_NAMES = ("W1_F1_count", "W2_F2_ord_ord", "W3_F2_ord_cat", "W4_F3_mixed")
ARMS = (
    "orig_frob_replay",
    "dock_raw_lam0",
    "dock_frob_tau1",
    "dock_frob_tau3",
    "dock_fac_tau3",
    "dock_fac_tau3_noise",
)


def _arm_cfg(arm: str) -> dict[str, Any]:
    if arm == "orig_frob_replay":
        return {"frozen_p2": False, "reg": "frob", "lam": 0.005, "tau0": 1.0, "noise0": 0.0}
    if arm == "dock_raw_lam0":
        return {"frozen_p2": True, "reg": "none", "lam": 0.0, "tau0": 3.0, "noise0": 0.0}
    if arm == "dock_frob_tau1":
        return {"frozen_p2": True, "reg": "frob", "lam": 0.005, "tau0": 1.0, "noise0": 0.0}
    if arm == "dock_frob_tau3":
        return {"frozen_p2": True, "reg": "frob", "lam": 0.005, "tau0": 3.0, "noise0": 0.0}
    if arm == "dock_fac_tau3":
        return {"frozen_p2": True, "reg": "fac", "lam": 0.002, "tau0": 3.0, "noise0": 0.0}
    if arm == "dock_fac_tau3_noise":
        return {"frozen_p2": True, "reg": "fac", "lam": 0.002, "tau0": 3.0, "noise0": 1.0}
    raise ValueError(arm)


def run_fit(
    world_name: str,
    arm: str,
    seed: int,
    steps1: int = 600,
    steps2_replay: int = 900,
    steps2_dock: int = 1500,
    batch_per_rel: int = 96,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    device = torch.device("cpu")
    spec = P.WORLDS[world_name]
    world = P.MultiFactorWorld(spec, seed=seed, device=device)
    cfg = _arm_cfg(arm)

    seed_tag = seed * 101 + sum(ord(c) for c in arm) + sum(ord(c) for c in world_name)
    torch.manual_seed(seed_tag)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_tag + 17)

    encoders = nn.ModuleDict({m: P.ResidualSenseEncoder(P.IN_DIM, P.ENC_HID, P.CODE_DIM) for m in ("A", "B", "C")})
    reader = P.BilinearRelReader(P.CODE_DIM, len(world.rels), n_branches=4, n_basis=16)
    half_b = batch_per_rel // 2

    def score_rel(ca: torch.Tensor, cb: torch.Tensor, ri: int, branch_noise: float = 0.0) -> torch.Tensor:
        Mf = torch.einsum("kh,hij->kij", reader.cf[ri], reader.B)
        Mb = torch.einsum("kh,hji->kij", reader.cb[ri], reader.B)
        M = Mf + Mb
        qa = torch.einsum("bd,kdc->bkc", ca, M)
        lk = (qa * cb.unsqueeze(1)).sum(dim=-1) + reader.bias[ri].unsqueeze(0)
        if branch_noise > 0.0:
            lk = lk + torch.randn(lk.shape, generator=gen, device=lk.device, dtype=lk.dtype) * branch_noise
        return torch.logsumexp(lk, dim=-1)

    def reg_term() -> torch.Tensor:
        if cfg["reg"] == "frob":
            M = reader.all_operator_matrices()
            return cfg["lam"] * 2.0 * (M * M).sum()
        if cfg["reg"] == "fac":
            return cfg["lam"] * (reader.B.pow(2).sum() + reader.cf.pow(2).sum() + reader.cb.pow(2).sum())
        return torch.zeros((), device=device)

    class EvalWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoders = encoders
            self.per_rel_readers = None
            self.shared_proj = None
            self.per_rel_proj = None
            self.shared_reader = None

        def encode(self, s: str, x: torch.Tensor) -> torch.Tensor:
            return self.encoders[s](x)

        def score_rel(self, ca: torch.Tensor, cb: torch.Tensor, ri: int) -> torch.Tensor:
            return score_rel(ca, cb, ri, 0.0)

    def eval_ab_snapshot() -> tuple[torch.Tensor, float]:
        """Return concatenated (A, B) prototype codes + mean (A, B) in-distribution balanced acc."""
        with torch.no_grad():
            ca_p = encoders["A"](world.proto_t["A"]).clone()
            cb_p = encoders["B"](world.proto_t["B"]).clone()
            accs = []
            N = world.N
            for ri, rname in enumerate(world.rels):
                adj = world.rel_adj[rname]
                for c_s in (ca_p, cb_p):
                    out = np.empty((N, N), dtype=np.float32)
                    for i0 in range(0, N, 32):
                        i1 = min(N, i0 + 32)
                        m = i1 - i0
                        s = score_rel(
                            c_s[i0:i1].unsqueeze(1).expand(m, N, P.CODE_DIM).reshape(m * N, P.CODE_DIM),
                            c_s.unsqueeze(0).expand(m, N, P.CODE_DIM).reshape(m * N, P.CODE_DIM),
                            ri,
                        ).reshape(m, N).numpy()
                        out[i0:i1] = s
                    tpr = float((out[adj] > 0).mean())
                    tnr = float((out[~adj] <= 0).mean())
                    accs.append(0.5 * (tpr + tnr))
            return torch.cat([ca_p, cb_p], dim=0), float(np.mean(accs))

    # ---------------- Phase 1 ----------------
    t_p1 = time.perf_counter()
    if not cfg["frozen_p2"]:
        # Original Track 3 contract arm: joint optimizer across all params, constant lr=3e-3
        all_params = list(encoders.parameters()) + list(reader.parameters())
        opt = torch.optim.Adam(all_params, lr=3e-3)
        for step in range(1, steps1 + 1):
            opt.zero_grad(set_to_none=True)
            tl = torch.zeros((), device=device)
            nt = 0
            for ri, rname in enumerate(world.rels):
                pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
                for sense in ("A", "B"):
                    ia, ib, y = P.sample_pairs(pos, neg, half_b, gen)
                    tl = tl + F.binary_cross_entropy_with_logits(
                        score_rel(encoders[sense](world.sample_obs(sense, ia, gen)), encoders[sense](world.sample_obs(sense, ib, gen)), ri), y
                    )
                    nt += 1
            for fi in range(world.F):
                rname = f"same_{fi}"
                ri = world.rels.index(rname)
                ia, ib, y = P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(encoders["A"](world.sample_obs("A", ia, gen)), encoders["B"](world.sample_obs("B", ib, gen)), ri), y
                )
                nt += 1
            (tl / nt + reg_term()).backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            opt.step()
        p1_wall = time.perf_counter() - t_p1
        ab_codes_p1, ab_acc_p1 = eval_ab_snapshot()

        # Phase 2 with A, B replay (exact Track 3 contract)
        t_p2 = time.perf_counter()
        for step in range(1, steps2_replay + 1):
            opt.zero_grad(set_to_none=True)
            tl = torch.zeros((), device=device)
            nt = 0
            for ri, rname in enumerate(world.rels):
                pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
                for sense in ("A", "B"):
                    ia, ib, y = P.sample_pairs(pos, neg, half_b, gen)
                    tl = tl + F.binary_cross_entropy_with_logits(
                        score_rel(encoders[sense](world.sample_obs(sense, ia, gen)), encoders[sense](world.sample_obs(sense, ib, gen)), ri), y
                    )
                    nt += 1
            for fi in range(world.F):
                rname = f"same_{fi}"
                ri = world.rels.index(rname)
                ia, ib, y = P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(encoders["A"](world.sample_obs("A", ia, gen)), encoders["B"](world.sample_obs("B", ib, gen)), ri), y
                )
                nt += 1
                ic, ia2, yc = P.sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(encoders["C"](world.sample_obs("C", ic, gen)), encoders["A"](world.sample_obs("A", ia2, gen)), ri), yc
                )
                nt += 1
            for ri, rname in enumerate(world.rels):
                if world.rel_type[rname] != "anchor":
                    continue
                ia, ib, y = P.sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(encoders["C"](world.sample_obs("C", ia, gen)), encoders["C"](world.sample_obs("C", ib, gen)), ri), y
                )
                nt += 1
            (tl / nt + reg_term()).backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            opt.step()
        p2_wall = time.perf_counter() - t_p2
    else:
        # Phase 1: train (E_A, E_B, reader) with cosine LR and symmetric A<->B matching
        p1_params = list(encoders["A"].parameters()) + list(encoders["B"].parameters()) + list(reader.parameters())
        opt1 = torch.optim.Adam(p1_params, lr=3e-3)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps1, eta_min=1.5e-4)
        noise0 = cfg["noise0"]
        for step in range(1, steps1 + 1):
            opt1.zero_grad(set_to_none=True)
            b_noise = noise0 * max(0.0, 1.0 - step / (0.5 * steps1)) if noise0 > 0 else 0.0
            tl = torch.zeros((), device=device)
            nt = 0
            for ri, rname in enumerate(world.rels):
                pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
                for sense in ("A", "B"):
                    ia, ib, y = P.sample_pairs(pos, neg, half_b, gen)
                    tl = tl + F.binary_cross_entropy_with_logits(
                        score_rel(encoders[sense](world.sample_obs(sense, ia, gen)), encoders[sense](world.sample_obs(sense, ib, gen)), ri, b_noise), y
                    )
                    nt += 1
            for fi in range(world.F):
                rname = f"same_{fi}"
                ri = world.rels.index(rname)
                ia, ib, y = P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
                ca = encoders["A"](world.sample_obs("A", ia, gen))
                cb = encoders["B"](world.sample_obs("B", ib, gen))
                tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca, cb, ri, b_noise), y)
                tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cb, ca, ri, b_noise), y)
                nt += 1
            (tl / nt + reg_term()).backward()
            torch.nn.utils.clip_grad_norm_(p1_params, 5.0)
            opt1.step()
            sched1.step()
        p1_wall = time.perf_counter() - t_p1
        ab_codes_p1, ab_acc_p1 = eval_ab_snapshot()

        # Phase 2: FREEZE (E_A, E_B, reader); train ONLY E_C (zero A/B replay, zero drift!)
        t_p2 = time.perf_counter()
        for p in p1_params:
            p.requires_grad_(False)
        opt2 = torch.optim.Adam(encoders["C"].parameters(), lr=5e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps2_dock, eta_min=1e-4)
        tau0 = cfg["tau0"]
        for step in range(1, steps2_dock + 1):
            opt2.zero_grad(set_to_none=True)
            frac = min(1.0, step / (0.5 * steps2_dock))
            tau = tau0 + (1.0 - tau0) * frac if tau0 > 1.0 else 1.0
            tl = torch.zeros((), device=device)
            nt = 0
            for fi in range(world.F):
                rname = f"same_{fi}"
                ri = world.rels.index(rname)
                ic, ia2, yc = P.sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, gen)
                cc = encoders["C"](world.sample_obs("C", ic, gen))
                with torch.no_grad():
                    ca2 = encoders["A"](world.sample_obs("A", ia2, gen))
                tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cc, ca2, ri) / tau, yc)
                tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca2, cc, ri) / tau, yc)
                nt += 1
            for ri, rname in enumerate(world.rels):
                if world.rel_type[rname] != "anchor":
                    continue
                ia, ib, y = P.sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, gen)
                ca = encoders["C"](world.sample_obs("C", ia, gen))
                cb = encoders["C"](world.sample_obs("C", ib, gen))
                tl = tl + F.binary_cross_entropy_with_logits(score_rel(ca, cb, ri) / tau, y)
                nt += 1
            (tl / nt).backward()
            torch.nn.utils.clip_grad_norm_(encoders["C"].parameters(), 5.0)
            opt2.step()
            sched2.step()
        p2_wall = time.perf_counter() - t_p2

    ab_codes_p2, ab_acc_p2 = eval_ab_snapshot()
    ab_code_drift = float((ab_codes_p2 - ab_codes_p1).norm(dim=-1).mean().item())
    ab_acc_drift = float(ab_acc_p2 - ab_acc_p1)

    m = P.evaluate_model(world, EvalWrap())
    m["ab_code_drift"] = round(ab_code_drift, 6)
    m["ab_acc_p1"] = round(ab_acc_p1, 4)
    m["ab_acc_p2"] = round(ab_acc_p2, 4)
    m["ab_acc_drift"] = round(ab_acc_drift, 6)
    m["p1_wall_s"] = round(p1_wall, 3)
    m["p2_wall_s"] = round(p2_wall, 3)
    m["total_wall_s"] = round(time.perf_counter() - t_all, 3)
    return m


def _run_job(job: tuple[str, str, int, int, int, int, int]) -> tuple[str, str, int, dict[str, Any]]:
    w, a, s, s1, s2r, s2d, b = job
    return w, a, s, run_fit(w, a, s, steps1=s1, steps2_replay=s2r, steps2_dock=s2d, batch_per_rel=b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds = (571,) if args.smoke else FRESH_SEEDS
    s1 = 80 if args.smoke else 600
    s2r = 100 if args.smoke else 900
    s2d = 120 if args.smoke else 1500
    batch = 48 if args.smoke else 96

    jobs = [(w, a, s, s1, s2r, s2d, batch) for w in WORLD_NAMES for a in ARMS for s in seeds]
    print(f"Track 3 docking follow-up: {len(jobs)} fits ({len(WORLD_NAMES)} worlds x {len(ARMS)} arms x {len(seeds)} seeds), workers={args.workers}", flush=True)

    t0 = time.perf_counter()
    per_seed: dict[str, dict[str, dict[str, Any]]] = {w: {a: {} for a in ARMS} for w in WORLD_NAMES}
    timings: dict[str, dict[str, dict[str, Any]]] = {w: {a: {} for a in ARMS} for w in WORLD_NAMES}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        done = 0
        for w, a, s, m in ex.map(_run_job, jobs):
            timings[w][a][str(s)] = {
                "p1_wall_s": m.pop("p1_wall_s"),
                "p2_wall_s": m.pop("p2_wall_s"),
                "total_wall_s": m.pop("total_wall_s"),
            }
            per_seed[w][a][str(s)] = m
            done += 1
            if done % 24 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} fits ({time.perf_counter() - t0:.1f}s wall)", flush=True)

    # Bit-exact determinism check on 1 fit
    t_rep = time.perf_counter()
    rep = run_fit("W4_F3_mixed", "dock_fac_tau3", seeds[0], steps1=s1, steps2_replay=s2r, steps2_dock=s2d, batch_per_rel=batch)
    for k in ("p1_wall_s", "p2_wall_s", "total_wall_s"):
        rep.pop(k)
    bit_exact = (rep == per_seed["W4_F3_mixed"]["dock_fac_tau3"][str(seeds[0])])
    rep_wall = time.perf_counter() - t_rep
    total_wall = time.perf_counter() - t0
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Aggregate 5-seed means
    means: dict[str, dict[str, Any]] = {}
    for w in WORLD_NAMES:
        means[w] = {}
        print(f"\n=== {w} ({len(seeds)}-seed mean; fresh seeds {list(seeds)}) ===")
        print(f"{'arm':22s} | {'idAw':5s} {'Canc':5s} | {'CBw_m':5s} {'CBw_w':5s} | {'CuntWw':6s} | {'exW':5s} {'exMW':5s} | {'rA':4s} {'rC':4s} | {'drift':6s} | {'p2s':5s}")
        for a in ARMS:
            rows = list(per_seed[w][a].values())
            trows = list(timings[w][a].values())
            agg = {}
            for k in ("id_A_worst", "C_anchor_worst", "cb_withheld_mean", "cb_withheld_worst", "c_untaught_w_mean", "c_untaught_w_worst", "exact_cb_any_w", "exact_cb_multi_w", "ab_code_drift", "ab_acc_drift"):
                vals = [r[k] for r in rows if r.get(k) is not None]
                agg[k] = round(float(np.mean(vals)), 4) if vals else None
                agg[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else None
            agg["A_eff_rank"] = round(float(np.mean([r["geom"]["A_eff_rank"] for r in rows])), 2)
            agg["C_eff_rank"] = round(float(np.mean([r["geom"]["C_eff_rank"] for r in rows])), 2)
            agg["n_perfect_exW"] = int(sum(1 for r in rows if r["exact_cb_any_w"] >= 0.9999))
            p2_mean = float(np.mean([t["p2_wall_s"] for t in trows]))
            means[w][a] = agg
            exmw = f"{agg['exact_cb_multi_w']:5.3f}" if agg["exact_cb_multi_w"] is not None else "  -  "
            print(
                f"{a:22s} | {agg['id_A_worst']:5.3f} {agg['C_anchor_worst']:5.3f} | "
                f"{agg['cb_withheld_mean']:5.3f} {agg['cb_withheld_worst']:5.3f} | "
                f"{agg['c_untaught_w_worst']:6.3f} | {agg['exact_cb_any_w']:5.3f} {exmw:5s} | "
                f"{agg['A_eff_rank']:4.1f} {agg['C_eff_rank']:4.1f} | "
                f"{agg['ab_code_drift']:6.3f} | {p2_mean:5.1f}"
            )

    print(f"\nBit-exact determinism check: {bit_exact}")

    sci_payload = {
        "experiment": "memory-interface-v6-track3-docking-followup",
        "smoke": args.smoke,
        "seeds": list(seeds),
        "steps1": s1,
        "steps2_replay": s2r,
        "steps2_dock": s2d,
        "batch_per_rel": batch,
        "bit_exact_repro": bit_exact,
        "means": means,
        "per_seed": per_seed,
    }
    sci_bytes = json.dumps(sci_payload, indent=2, sort_keys=True).encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    suffix = "-smoke" if args.smoke else ""
    out_sci = REPORTS / f"memory-interface-v6-track3-docking-followup{suffix}.json.gz"
    out_rt = REPORTS / f"memory-interface-v6-track3-docking-followup{suffix}-runtime.json"
    with gzip.open(out_sci, "wb") as f:
        f.write(sci_bytes)

    rt_payload = {
        "experiment": "memory-interface-v6-track3-docking-followup",
        "smoke": args.smoke,
        "command": " ".join(sys.argv),
        "runner_sha256": P.sha256_file(Path(__file__)),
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
        "sum_fit_wall_s": round(sum(t["total_wall_s"] for wd in timings.values() for ad in wd.values() for t in ad.values()), 3),
        "parent_peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
        "peak_cuda_bytes": None,
        "timings": timings,
    }
    out_rt.write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n")
    print(f"Saved {out_sci.name} (sha256={sci_sha[:12]}...) and {out_rt.name}")
    print(f"Total wall={total_wall:.1f}s ({total_wall/60:.2f} min), parent_peak_rss={peak_rss_kb/1024:.1f} MiB")


if __name__ == "__main__":
    main()
