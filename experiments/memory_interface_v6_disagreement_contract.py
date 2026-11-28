"""Built-in peer disagreement confirmation contract: docs/memory-interface-v6-disagreement-contract.md.

3-arm fresh-seed confirmation (base, views3 under exact-B2-inter linPoE-mix, peer-ind under exact-B2-inter peer-PoE)
on fresh seeds 556-560 at f = 0.05 (51 told rows) and f = 0.8 (819 told rows). Retires co-trained Snap and evaluates:
  Reading 1  819-row non-regression, B2-inter 100% recall (0 misses), 819-row chains, and <= 2% false abstention;
  Reading 2  51-row perm gain >= +0.03 over base (and >= 4/5 seeds);
  Reading 3  51-row epistemic abstention via runtime candidate-IoU gate (tau_IoU = 0.35): >= 70% FP entity reduction
             on mixed 51-row chains while retaining >= 85% of ungated pure-perm 51-row chain accuracy.

Each (seed, frac) job trains all 3 arms in one coupled bit-for-bit equivalent pass (10 GPU jobs covering 30 arm-fits):
  - views0 = (lin_0, nl_0) with w_base   == standalone base
  - (lin_0, nl_0, lin_1) with w_v3       == standalone views3
  - views1 = (lin_p1, nl_p1) with w_p1   == Peer 1 of standalone peer-ind (combined with views0 == standalone peer-ind)

Usage:
  NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_disagreement_contract
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_disagreement_contract
"""
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_checkpoint_diagnostics as CD
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP

SW, P5, P2, MI, TF, DUR, V4, NS = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.DUR, SP.V4, SP.NS
N, K, H, D, VIEWS = SP.N, SP.K, SP.H, SP.D, SP.VIEWS
SMOKE = MI.SMOKE
NAME = 'memory-interface-v6-disagreement-contract' + ('-smoke' if SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = (556,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
FRACS = ('0.05', '0.8')
JOBS = [(f, s) for s in SEEDS for f in FRACS]
TAU_IOU = 0.35
MIN_SEEDS = 4


def sync():
    if MI.DEV.type == 'cuda':
        torch.cuda.synchronize()


# ---------------------------------------------------------------- coupled bit-for-bit training

def train_coupled(R, told, seed_s):
    """Trains base (lin_0, nl_0), views3's lin_1 (sharing events0 for leak-free 3-way w_v3), and peer-ind's Peer 1
    (lin_p1, nl_p1, own loop with independent batch & reveal stream). Bit-for-bit identical to standalone pilot arms."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed_s, False).z.to(MI.DEV)
    T = MI.updates(MI.T_HEADS, N)

    # Stage 1: base (lin_0, nl_0) + views3's lin_1 (same exact ops/seeds as DP.train_views3 + w_base)
    sync(); t_v3_0, c_v3_0 = time.perf_counter(), time.process_time()
    views0 = DP.make_view_pair(z, nr, seed_s, seed_s + 4000, scale=None)  # [lin_0, nl_0]
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed_s + 5000).to(MI.DEV)
    lin1.gen = torch.Generator(device=MI.DEV).manual_seed(seed_s + 9000)
    lin1.eval()
    all_v3 = [views0[0], views0[1], lin1]
    opt0, sched0 = DP.make_opt(views0, T)
    opt_l1, sched_l1 = DP.make_opt([lin1], T)
    events0 = P5.reveal_schedule(told, seed_s, T)
    avail0 = torch.zeros_like(told)
    w_base = torch.full((nr, 2), 0.5, device=MI.DEV)
    L_base = torch.zeros(nr, 2, device=MI.DEV)
    w_v3 = torch.full((nr, 3), 1.0 / 3.0, device=MI.DEV)
    L_v3 = torch.zeros(nr, 3, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen0 = torch.Generator().manual_seed(seed_s + 7)
    gen_l1 = torch.Generator().manual_seed(seed_s + 5007)
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events0) and events0[ev_i][0] == t:
            new.append(events0[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs = [m.logits(allr, st) for m in all_v3]
                DP.prequential_step(w_base, L_base, lgs[:2], new, R, col)
                DP.prequential_step(w_v3, L_v3, lgs, new, R, col)
                for r, i in new:
                    avail0[r, i] = True
        src0 = torch.randperm(N, generator=gen0)[:MI.BATCH].to(MI.DEV)
        src1 = torch.randperm(N, generator=gen_l1)[:MI.BATCH].to(MI.DEV)
        sig = SW.sigma_at(t, T)
        opt0.zero_grad()
        if bool(avail0[:, src0].any()):
            for m in views0:
                m.sigma = sig; m.train()
            loss0 = sum(MI.balanced(m.logits(allr, src0), R[:, src0], avail0[:, src0]).mean() for m in views0)
            for m in views0:
                m.eval()
            loss0.backward()
            opt0.step()
        sched0.step()
        opt_l1.zero_grad()
        if bool(avail0[:, src1].any()):
            lin1.sigma = sig; lin1.train()
            loss1 = MI.balanced(lin1.logits(allr, src1), R[:, src1], avail0[:, src1]).mean()
            lin1.eval()
            loss1.backward()
            opt_l1.step()
        sched_l1.step()
    sync(); t_v3_1, c_v3_1 = time.perf_counter(), time.process_time()

    # Stage 2: peer-ind Peer 1 (lin_p1, nl_p1) in its own independent loop (exact 1-peer timing = base equivalent)
    views1, w_p1, L_p1, _ = DP.train_single_peer(
        R, told, seed_s, seed_s + 5007, seed_s + 5000, seed_s + 5000, seed_s + 9000, scale=None)
    sync(); t_p1_1, c_p1_1 = time.perf_counter(), time.process_time()

    timings = {
        'views3_stage_wall_seconds': t_v3_1 - t_v3_0,
        'views3_stage_cpu_seconds': c_v3_1 - c_v3_0,
        'peer1_stage_wall_seconds': t_p1_1 - t_v3_1,
        'peer1_stage_cpu_seconds': c_p1_1 - c_v3_1,
    }
    return views0, w_base, lin1, w_v3, views1, w_p1, T, timings


# ---------------------------------------------------------------- exact B2-inter & linPoE-mix matrices

def views3_matrices(cv_v3, w_v3, chunk=256):
    """Exact matrices for views3 = [lin_0, nl_0, lin_1]:
      - linPoE-mix (primary): bounded 2-way LogMixture of l_lin = (w0*l0 + w2*l2)/(w0+w2) and l_nl with (w0+w2, w1)
        plus its exact-by-theorem B2-inter candidate mask;
      - poe3 (secondary): sum_v w_v l_v, plus its exact-by-theorem B2-union mask;
      - mix3 (secondary): 3-way LogMixture;
      - b2_lin0, b2_lin1: individual linear-view B2-inter masks for per-hop candidate IoU."""
    nr = w_v3.shape[0]
    logK = math.log(K)
    l_lpm = torch.empty((nr, N, N), dtype=torch.float64)
    l_poe3 = torch.empty((nr, N, N), dtype=torch.float64)
    l_mix3 = torch.empty((nr, N, N), dtype=torch.float64)
    b2_lpm = torch.empty((nr, N, N), dtype=torch.bool)
    b2_u3 = torch.empty((nr, N, N), dtype=torch.bool)
    b2_l0 = torch.empty((nr, N, N), dtype=torch.bool)
    b2_l1 = torch.empty((nr, N, N), dtype=torch.bool)
    p_l0 = torch.empty((nr, N, N), dtype=torch.float64)
    p_l1 = torch.empty((nr, N, N), dtype=torch.float64)
    all_src = torch.arange(N, device=MI.DEV)
    with torch.no_grad():
        for r in range(nr):
            wr = w_v3[r].double()
            w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
            w_lin = w0 + w2
            lw3 = torch.log(wr)[:, None, None]
            lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64, device=MI.DEV))[:, None, None]
            for lo in range(0, N, chunk):
                hi = min(N, lo + chunk)
                src = all_src[lo:hi]
                bs = [cv.branch_scores(r, src) for cv in cv_v3]
                vm = [b.max(0).values.double() for b in bs]
                vl = [torch.logsumexp(b, 0).double() for b in bs]
                # 3-way mix & poe3
                s3 = torch.stack(vl, 0)
                l_mix3[r, lo:hi] = (torch.logsumexp(lw3 - F.softplus(-s3), 0) -
                                    torch.logsumexp(lw3 - F.softplus(s3), 0)).cpu()
                l_poe3[r, lo:hi] = (wr[:, None, None] * s3).sum(0).cpu()
                # linPoE-mix
                l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
                s2 = torch.stack([l_lin, vl[1]], 0)
                l_lpm[r, lo:hi] = (torch.logsumexp(lw2 - F.softplus(-s2), 0) -
                                   torch.logsumexp(lw2 - F.softplus(s2), 0)).cpu()
                # Exact B2 masks
                c0 = vm[0] > -logK - 1e-4
                c_nl = vm[1] > -logK - 1e-4
                c2 = vm[2] > -logK - 1e-4
                cu = c0 | c_nl | c2
                if w_nl > 0.5:
                    cm = vm[1] > math.log(2.0 * w_nl - 1.0) - logK - 1e-4
                elif w_lin > 0.5:
                    tau = math.log(2.0 * w_lin - 1.0) - logK - 1e-4
                    cm = (vm[0] > tau) | (vm[2] > tau)
                else:
                    cm = cu
                b2_lpm[r, lo:hi] = (cu & cm).cpu()
                b2_u3[r, lo:hi] = cu.cpu()
                b2_l0[r, lo:hi] = c0.cpu()
                b2_l1[r, lo:hi] = c2.cpu()
                p_l0[r, lo:hi] = torch.sigmoid(vl[0]).cpu()
                p_l1[r, lo:hi] = torch.sigmoid(vl[2]).cpu()
    return {'l_lpm': l_lpm, 'l_poe3': l_poe3, 'l_mix3': l_mix3,
            'b2_lpm': b2_lpm, 'b2_u3': b2_u3, 'b2_l0': b2_l0, 'b2_l1': b2_l1, 'p_l0': p_l0, 'p_l1': p_l1}


def row_iou_3d(c0_3d, c1_3d):
    """Per-(relation, source) IoU of two bool candidate tensors (R, N, N) -> (R, N) float64."""
    inter = (c0_3d & c1_3d).sum(2).double()
    uni = (c0_3d | c1_3d).sum(2).double()
    return torch.where(uni > 0, inter / uni.clamp(min=1.0), torch.ones_like(uni))


# ---------------------------------------------------------------- exact per-node chain evaluation (ungated & IoU-gated)

def perm51_chains(seed, told_cpu):
    """Deterministic 51-row pure-perm chains: 12 map chains (rels 0..3, depth 4) and 12 set chains (rels 12,17, depth 2),
    128 untold starts per chain."""
    g = np.random.default_rng(seed * 10 + N + 71)
    map_seqs = [[int(x) for x in g.integers(0, 4, 4)] for _ in range(12)]
    set_rels = np.array([12, 17])
    set_seqs = [[int(set_rels[x]) for x in g.integers(0, 2, 2)] for _ in range(12)]
    # Untold starts for first hop of each chain
    map_starts = []
    for seq in map_seqs:
        u = np.flatnonzero(~told_cpu[seq[0]].numpy())
        map_starts.append(np.sort(g.choice(u, min(128, len(u)), replace=False)))
    set_starts = []
    for seq in set_seqs:
        u = np.flatnonzero(~told_cpu[seq[0]].numpy())
        set_starts.append(np.sort(g.choice(u, min(128, len(u)), replace=False)))
    return {'map': map_seqs, 'set': set_seqs}, {'map': map_starts, 'set': set_starts}


def run_chain_exact(pred_bool, checks_2d, Rn, seq, starts, iou_2d=None, gate_rel_mask=None, tau_iou=TAU_IOU):
    """Exact execution of MI.run_chain semantics using precomputed per-node verified answers pred_bool (R, N, N)
    and per-node candidate check counts checks_2d (R, N). Optional runtime IoU abstention gate: when gate_rel_mask[r]
    is True and iou_2d[r, u] < tau_iou, hop (r, u) abstains (returns empty set)."""
    adj = pred_bool.numpy()
    chks = checks_2d.numpy()
    iou_np = iou_2d.numpy() if iou_2d is not None else None
    gmask = gate_rel_mask.numpy() if gate_rel_mask is not None else None
    cap = MI.STATE_CAP

    states = [{int(s0)} for s0 in starts]
    truths = [{int(s0)} for s0 in starts]
    d1_checks = None
    abstain_learned = [0, 0]    # [abstained, total] for perm rels
    abstain_unlearned = [0, 0]  # [abstained, total] for parity/cond rels
    abstain_all = [0, 0]

    for t, r in enumerate(seq):
        fam = SW.V6.FAMILY[r]
        total_evals = 0
        new_states = [set() for _ in states]
        for si, stt in enumerate(states):
            for u in sorted(stt):
                total_evals += int(chks[r, u])
                abstained = False
                if iou_np is not None and (gmask is None or bool(gmask[r])):
                    abstained = bool(iou_np[r, u] < tau_iou)
                abstain_all[1] += 1; abstain_all[0] += int(abstained)
                if fam == 'perm':
                    abstain_learned[1] += 1; abstain_learned[0] += int(abstained)
                elif fam in ('parity', 'cond'):
                    abstain_unlearned[1] += 1; abstain_unlearned[0] += int(abstained)
                if not abstained:
                    new_states[si].update(np.flatnonzero(adj[r, u]).tolist())
        if t == 0:
            d1_checks = total_evals / max(len(states), 1)
        new_truths = []
        for si, tru in enumerate(truths):
            nt = set(np.flatnonzero(Rn[r, sorted(tru)].any(0)).tolist()) if tru else set()
            new_truths.append(nt)
            if len(new_states[si]) > cap:
                new_states[si] = set(sorted(new_states[si])[:cap])
        states, truths = new_states, new_truths

    # Final-depth metrics
    n_rows = max(len(states), 1)
    ex = tp = fp = fn = 0
    for ans, nt in zip(states, truths):
        ex += int(ans == nt)
        tp += len(ans & nt)
        fp += len(ans - nt)
        fn += len(nt - ans)
    f1 = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return {
        'exact': ex / n_rows, 'f1': float(f1), 'fp_per_row': fp / n_rows, 'fn_per_row': fn / n_rows,
        'd1_checks': float(d1_checks),
        'abstain_all_rate': abstain_all[0] / max(abstain_all[1], 1),
        'abstain_learned_rate': abstain_learned[0] / abstain_learned[1] if abstain_learned[1] else None,
        'abstain_unlearned_rate': abstain_unlearned[0] / abstain_unlearned[1] if abstain_unlearned[1] else None,
    }


def eval_chain_suite(pred_bool, checks_2d, Rn, chains, starts, depth_map, depth_set,
                     iou_2d=None, gate_rel_mask=None):
    out = {}
    for kind, dep in (('map', depth_map), ('set', depth_set)):
        recs = [run_chain_exact(pred_bool, checks_2d, Rn, seq[:dep], s0[:128], iou_2d=iou_2d,
                                gate_rel_mask=gate_rel_mask)
                for seq, s0 in zip(chains[kind], starts[kind])]
        al = [r['abstain_learned_rate'] for r in recs if r['abstain_learned_rate'] is not None]
        au = [r['abstain_unlearned_rate'] for r in recs if r['abstain_unlearned_rate'] is not None]
        out[kind] = {
            'exact': float(np.mean([r['exact'] for r in recs])),
            'f1': float(np.mean([r['f1'] for r in recs])),
            'fp_per_row': float(np.mean([r['fp_per_row'] for r in recs])),
            'd1_checks': float(np.mean([r['d1_checks'] for r in recs])),
            'abstain_all_rate': float(np.mean([r['abstain_all_rate'] for r in recs])),
            'abstain_learned_rate': float(np.mean(al)) if al else None,
            'abstain_unlearned_rate': float(np.mean(au)) if au else None,
        }
    return out


# ---------------------------------------------------------------- per-job execution

def run(job):
    tag, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, chains_v3, starts_v3, told_world = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'told mask mismatch'
    R_dev, told_dev = R.to(MI.DEV), told.to(MI.DEV)
    R_cpu, told_cpu, ev_cpu = R.cpu().bool(), told.cpu().bool(), ev.cpu().bool()
    Rn = R_cpu.numpy()
    s_prime = seed + 1000

    views0, w_base, lin1, w_v3, views1, w_p1, T, train_rt = train_coupled(R_dev, told_dev, s_prime)
    t_eval0, c_eval0 = time.perf_counter(), time.process_time()

    # Compiled views for all 3 arms
    cv0 = DP.compile_peer_views(views0)
    cv1 = DP.compile_peer_views(views1)
    cv_v3 = [cv0[0], cv0[1], DP.compile_peer_views([lin1])[0]]

    # Exact matrices
    l0, poe0, b2_0 = DP.peer_full_matrices(cv0, w_base)
    l1, _, b2_1 = DP.peer_full_matrices(cv1, w_p1)
    v3m = views3_matrices(cv_v3, w_v3)

    # Assemble per-arm predictions & B2 exactness assertions
    p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
    poe_pi = 0.5 * (l0 + l1)
    veto_pi = (l0 > 0) & (l1 > 0)
    fb_pi = DP.fallback_3d(veto_pi, poe_pi)

    b2_base = DP.b2_stats(b2_0, l0 > 0, ~ev_cpu)
    b2_v3_lpm = DP.b2_stats(v3m['b2_lpm'], v3m['l_lpm'] > 0, ~ev_cpu)
    b2_v3_poe3 = DP.b2_stats(v3m['b2_u3'], v3m['l_poe3'] > 0, ~ev_cpu)
    b2_pi_poe = DP.b2_stats(b2_0 | b2_1, poe_pi > 0, ~ev_cpu)
    b2_pi_veto = DP.b2_stats(b2_0 & b2_1, veto_pi, ~ev_cpu)
    assert b2_base['total_missed'] == 0, f'base B2 miss: {b2_base["total_missed"]}'
    assert b2_v3_lpm['total_missed'] == 0, f'views3 linPoE-mix B2 miss: {b2_v3_lpm["total_missed"]}'
    assert b2_v3_poe3['total_missed'] == 0, f'views3 poe3 B2-union miss: {b2_v3_poe3["total_missed"]}'
    assert b2_pi_poe['total_missed'] == 0, f'peer-ind peer-PoE B2 miss: {b2_pi_poe["total_missed"]}'
    assert b2_pi_veto['total_missed'] == 0, f'peer-ind peer-veto B2 miss: {b2_pi_veto["total_missed"]}'

    # Per-hop IoU tensors (R, N)
    iou_v3 = row_iou_3d(v3m['b2_l0'], v3m['b2_l1'])
    gate_v3 = (w_v3[:, 1].cpu() < 0.5)  # apply lin_0/lin_1 gate only where nl is not dominant
    iou_pi = row_iou_3d(b2_0, b2_1)
    gate_pi = torch.ones(R.shape[0], dtype=torch.bool)

    arm_specs = {
        'base': {
            'primary': ('mix', l0 > 0, b2_0.sum(2), None, None),
            'readouts': {'mix': l0 > 0, 'poe_views': poe0 > 0},
            'b2_inter': {'mix': b2_base},
            'weights_end': {'base': w_base.cpu().tolist()},
            'uncertainty': DP.uncertainty_diagnostics(p0, None, l0, l0 > 0, R_cpu, ~ev_cpu),
        },
        'views3': {
            'primary': ('linPoE-mix', v3m['l_lpm'] > 0, v3m['b2_lpm'].sum(2), iou_v3, gate_v3),
            'readouts': {'linPoE-mix': v3m['l_lpm'] > 0, 'poe3': v3m['l_poe3'] > 0, 'mix3': v3m['l_mix3'] > 0},
            'b2_inter': {'linPoE-mix': b2_v3_lpm, 'poe3_b2_union': b2_v3_poe3},
            'weights_end': {'views3_lin0_nl_lin1': w_v3.cpu().tolist()},
            'candidate_iou_lin': DP.iou_by_family(v3m['b2_l0'], v3m['b2_l1'], ~ev_cpu),
            'uncertainty': DP.uncertainty_diagnostics(v3m['p_l0'], v3m['p_l1'], v3m['l_lpm'],
                                                      v3m['l_lpm'] > 0, R_cpu, ~ev_cpu),
        },
        'peer-ind': {
            'primary': ('peer-PoE', poe_pi > 0, (b2_0 | b2_1).sum(2), iou_pi, gate_pi),
            'readouts': {'peer-PoE': poe_pi > 0, 'peer-veto': veto_pi, 'peer-fallback': fb_pi,
                         'peer0': l0 > 0, 'peer1': l1 > 0},
            'b2_inter': {'peer-PoE': b2_pi_poe, 'peer-veto': b2_pi_veto},
            'weights_end': {'peer0': w_base.cpu().tolist(), 'peer1': w_p1.cpu().tolist()},
            'candidate_iou_b2': DP.iou_by_family(b2_0, b2_1, ~ev_cpu),
            'uncertainty': DP.uncertainty_diagnostics(p0, p1, l0, poe_pi > 0, R_cpu, ~ev_cpu),
        },
    }

    arms_out = {}
    p51_ch, p51_st = perm51_chains(seed, told_cpu) if tag == '0.05' else (None, None)
    for aname, sp in arm_specs.items():
        a_res = {'weights_end': sp['weights_end'], 'b2_inter': sp['b2_inter'],
                 'uncertainty': sp['uncertainty'],
                 'readouts_untold': {}, 'readouts_told': {}, 'rel_untold': {}}
        for k in ('candidate_iou_lin', 'candidate_iou_b2'):
            if k in sp:
                a_res[k] = sp[k]
        for rname, pr in sp['readouts'].items():
            a_res['readouts_untold'][rname], a_res['rel_untold'][rname] = DP.eval_pred_by_family(pr, R_cpu, ~ev_cpu)
            a_res['readouts_told'][rname], _ = DP.eval_pred_by_family(pr, R_cpu, told_cpu)
        # Chains
        pname, ppred, pchks, piou, pgate = sp['primary']
        if tag == '0.8':
            a_res['chains_819_ungated'] = eval_chain_suite(ppred, pchks, Rn, chains_v3, starts_v3, 8, 3)
            if piou is not None:
                a_res['chains_819_iou_gated'] = eval_chain_suite(ppred, pchks, Rn, chains_v3, starts_v3, 8, 3,
                                                                 iou_2d=piou, gate_rel_mask=pgate)
        else:
            a_res['chains_51_perm_ungated'] = eval_chain_suite(ppred, pchks, Rn, p51_ch, p51_st, 4, 2)
            a_res['chains_51_mixed_ungated'] = eval_chain_suite(ppred, pchks, Rn, chains_v3, starts_v3, 4, 2)
            if piou is not None:
                a_res['chains_51_perm_iou_gated'] = eval_chain_suite(ppred, pchks, Rn, p51_ch, p51_st, 4, 2,
                                                                     iou_2d=piou, gate_rel_mask=pgate)
                a_res['chains_51_mixed_iou_gated'] = eval_chain_suite(ppred, pchks, Rn, chains_v3, starts_v3, 4, 2,
                                                                      iou_2d=piou, gate_rel_mask=pgate)
        arms_out[aname] = a_res

    t_eval1, c_eval1 = time.perf_counter(), time.process_time()
    # Save single coupled checkpoint containing all 3 arms cleanly
    ck = RUNS / 'states' / f'f{tag}-s{seed}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'views0': [{k: v.cpu() for k, v in m.state_dict().items()} for m in views0], 'w_base': w_base.cpu(),
        'lin1': {k: v.cpu() for k, v in lin1.state_dict().items()}, 'w_v3': w_v3.cpu(),
        'views1': [{k: v.cpu() for k, v in m.state_dict().items()} for m in views1], 'w_p1': w_p1.cpu(),
    }, ck)
    res = {'seed': seed, 'tag': tag, 'arms': arms_out,
           'checkpoint': {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck), 'bytes': ck.stat().st_size}}
    rt = {**train_rt, 'eval_wall_seconds': t_eval1 - t_eval0, 'eval_cpu_seconds': c_eval1 - c_eval0,
          'total_wall_seconds': time.perf_counter() - t0, 'process_cpu_seconds': time.process_time() - c0,
          'updates': T, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    b_u = arms_out['base']['readouts_untold']['mix']
    v_u = arms_out['views3']['readouts_untold']['linPoE-mix']
    p_u = arms_out['peer-ind']['readouts_untold']['peer-PoE']
    print(f'f={tag} s={seed} | base=({b_u["perm/map"]["exact"]:.3f}/{b_u["perm/set"]["exact"]:.3f}) '
          f'views3=({v_u["perm/map"]["exact"]:.3f}/{v_u["perm/set"]["exact"]:.3f}) '
          f'peer-ind=({p_u["perm/map"]["exact"]:.3f}/{p_u["perm/set"]["exact"]:.3f}) '
          f'in {rt["total_wall_seconds"]:.1f}s', flush=True)
    return f'f{tag}-s{seed}', res, rt


# ---------------------------------------------------------------- frozen readings & decision rule

PRIMARY_READOUT = {'base': 'mix', 'views3': 'linPoE-mix', 'peer-ind': 'peer-PoE'}


def readings(results):
    if not all(f'f{f}-s{s}' in results for f in FRACS for s in SEEDS):
        return {}
    arms_rd = {}
    for arm in ('base', 'views3', 'peer-ind'):
        rname = PRIMARY_READOUT[arm]
        gen_seeds = 0
        ch819_pass_seeds = 0
        b2_misses_tot = 0
        false_abstain_819 = []
        diffs_819 = {}
        perm51_vals, perm51_gains, perm51_wins = [], [], 0
        unlearn_fp_vals, unlearn_fp_ratios = [], []
        mixed_fp_red_map, mixed_fp_red_set = [], []
        perm_ch_ret_map, perm_ch_ret_set = [], []

        for s in SEEDS:
            d5 = results[f'f0.05-s{s}']['arms'][arm]
            d8 = results[f'f0.8-s{s}']['arms'][arm]
            b5 = results[f'f0.05-s{s}']['arms']['base']['readouts_untold']['mix']
            b8 = results[f'f0.8-s{s}']['arms']['base']['readouts_untold']['mix']
            u5, u8, t8, rel8 = d5['readouts_untold'][rname], d8['readouts_untold'][rname], d8['readouts_told'][rname], d8['rel_untold'][rname]
            gen = DP.check_general(u8, t8, rel8, u5)
            gen_seeds += int(gen['general'])
            b2_misses_tot += d5['b2_inter'][rname]['total_missed'] + d8['b2_inter'][rname]['total_missed']
            c8 = d8['chains_819_ungated']
            ch819_pass_seeds += int(c8['map']['exact'] >= 0.95 and c8['set']['f1'] >= 0.95)
            if 'chains_819_iou_gated' in d8:
                cg8 = d8['chains_819_iou_gated']
                false_abstain_819.append(0.5 * (cg8['map']['abstain_all_rate'] + cg8['set']['abstain_all_rate']))
            for k in b8:
                diffs_819.setdefault(k, []).append(DP.cell_val(u8, k) - DP.cell_val(b8, k))
            pm5 = 0.5 * (u5['perm/map']['exact'] + u5['perm/set']['exact'])
            bm5 = 0.5 * (b5['perm/map']['exact'] + b5['perm/set']['exact'])
            perm51_vals.append(pm5)
            perm51_gains.append(pm5 - bm5)
            perm51_wins += int(pm5 > bm5)
            ufp = DP.unlearned_fp_mean(u5)
            bfp = DP.unlearned_fp_mean(b5)
            unlearn_fp_vals.append(ufp)
            unlearn_fp_ratios.append(ufp / max(bfp, 1e-9))

            if 'chains_51_mixed_iou_gated' in d5:
                bmix = results[f'f0.05-s{s}']['arms']['base']['chains_51_mixed_ungated']
                gmix = d5['chains_51_mixed_iou_gated']
                mixed_fp_red_map.append(1.0 - gmix['map']['fp_per_row'] / max(bmix['map']['fp_per_row'], 1e-9))
                mixed_fp_red_set.append(1.0 - gmix['set']['fp_per_row'] / max(bmix['set']['fp_per_row'], 1e-9))
                upch = d5['chains_51_perm_ungated']
                gpch = d5['chains_51_perm_iou_gated']
                perm_ch_ret_map.append(gpch['map']['exact'] / max(upch['map']['exact'], 1e-9))
                perm_ch_ret_set.append(gpch['set']['f1'] / max(upch['set']['f1'], 1e-9))

        min_mean_819_diff = min(float(np.mean(v)) for v in diffs_819.values())
        fa8_mean = float(np.mean(false_abstain_819)) if false_abstain_819 else 0.0
        r1_pass = bool(gen_seeds >= MIN_SEEDS and min_mean_819_diff >= -0.01 and
                       ch819_pass_seeds >= MIN_SEEDS and b2_misses_tot == 0 and fa8_mean <= 0.02)
        r2_pass = bool(float(np.mean(perm51_gains)) >= 0.03 and perm51_wins >= MIN_SEEDS)
        if mixed_fp_red_map:
            fp_red = 0.5 * (float(np.mean(mixed_fp_red_map)) + float(np.mean(mixed_fp_red_set)))
            perm_ret = 0.5 * (float(np.mean(perm_ch_ret_map)) + float(np.mean(perm_ch_ret_set)))
            r3_pass = bool(fp_red >= 0.70 and perm_ret >= 0.85)
        else:
            fp_red = perm_ret = None
            r3_pass = False
        arms_rd[arm] = {
            'primary_readout': rname,
            'r1_general_seeds': gen_seeds, 'r1_chains_819_pass_seeds': ch819_pass_seeds,
            'r1_min_819_mean_diff_vs_base': min_mean_819_diff, 'r1_b2_misses_total': b2_misses_tot,
            'r1_false_abstain_819_mean': fa8_mean, 'r1_pass': r1_pass,
            'r2_perm51_mean': float(np.mean(perm51_vals)), 'r2_perm51_per_seed': perm51_vals,
            'r2_perm51_gain_mean': float(np.mean(perm51_gains)), 'r2_perm51_gain_per_seed': perm51_gains,
            'r2_perm51_wins_vs_base': perm51_wins, 'r2_pass': r2_pass,
            'r3_ungated_unlearned51_fp_mean': float(np.mean(unlearn_fp_vals)),
            'r3_mixed_chain_fp_reduction_mean': fp_red, 'r3_perm_chain_retention_mean': perm_ret,
            'r3_pass': r3_pass,
            'confirmed': bool(arm != 'base' and r1_pass and r2_pass),
        }

    # Frozen decision rule
    v_ok, p_ok = arms_rd['views3']['confirmed'], arms_rd['peer-ind']['confirmed']
    if v_ok and p_ok:
        vr, pr = arms_rd['views3'], arms_rd['peer-ind']
        perm_gap = pr['r2_perm51_mean'] - vr['r2_perm51_mean']
        fp_ratio = vr['r3_ungated_unlearned51_fp_mean'] / max(pr['r3_ungated_unlearned51_fp_mean'], 1e-9)
        if pr['r3_pass'] and (perm_gap > 0.02 or (fp_ratio > 2.0 and perm_gap >= -0.01)):
            dec = 'peer-ind (both confirmed; peer-ind passes R3 and meets margin/abstention criterion)'
        else:
            dec = 'views3 (both confirmed; cheaper arm chosen)'
    elif v_ok or p_ok:
        dec = f'{"views3" if v_ok else "peer-ind"} (only arm confirmed)'
    else:
        dec = 'base (neither arm confirmed)'
    return {'arms': arms_rd, 'decision': dec}


# ---------------------------------------------------------------- smoke bit-for-bit verification

def verify_smoke_equivalence():
    """Verify coupled job produces bit-for-bit identical parameters to standalone DP.train_single_peer & DP.train_views3."""
    seed = SEEDS[0]
    s_prime = seed + 1000
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, _ = TF.masks(seed, N, 0.05, R.shape[0])
    R_dev, told_dev = R.to(MI.DEV), told.to(MI.DEV)
    ck = torch.load(RUNS / 'states' / f'f0.05-s{seed}.pt', map_location='cpu', weights_only=True)
    # Standalone base
    vb, wb, _, _ = DP.train_single_peer(R_dev, told_dev, s_prime, s_prime + 7, s_prime, s_prime, s_prime + 4000)
    assert all(torch.equal(ck['views0'][j][k], vb[j].state_dict()[k].cpu())
               for j in range(2) for k in ck['views0'][j]), 'coupled views0 != standalone base'
    assert torch.equal(ck['w_base'], wb.cpu()), 'coupled w_base != standalone base'
    # Standalone views3
    vv3, wv3, _, _ = DP.train_views3(R_dev, told_dev, s_prime)
    assert all(torch.equal(ck['lin1'][k], vv3[2].state_dict()[k].cpu()) for k in ck['lin1']), 'coupled lin1 != views3'
    assert torch.equal(ck['w_v3'], wv3.cpu()), 'coupled w_v3 != standalone views3'
    # Standalone peer-ind Peer 1
    vp1, wp1, _, _ = DP.train_single_peer(R_dev, told_dev, s_prime, s_prime + 5007, s_prime + 5000,
                                          s_prime + 5000, s_prime + 9000)
    assert all(torch.equal(ck['views1'][j][k], vp1[j].state_dict()[k].cpu())
               for j in range(2) for k in ck['views1'][j]), 'coupled views1 != standalone peer1'
    assert torch.equal(ck['w_p1'], wp1.cpu()), 'coupled w_p1 != standalone peer1'
    print('SMOKE BIT-FOR-BIT EQUIVALENCE TO STANDALONE base, views3, peer-ind: PASSED!', flush=True)


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    task = DUR.durable(run, RUNS / 'done', 'f{0}-s{1}')
    if workers <= 1:
        out = sorted([task(j) for j in JOBS])
    else:
        with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
            out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    if SMOKE:
        verify_smoke_equivalence()
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results) if not SMOKE else {'smoke': True}
    payload = json.dumps({'status': NAME, 'seeds': list(SEEDS), 'results': results, 'readings': rd},
                         sort_keys=True).encode()
    if SMOKE:
        DUR.atomic_write(f'{REPORT}.json', payload)
    else:
        DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(payload, compresslevel=9, mtime=0))
    rt = {
        'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv),
        'revision': MI.X.git('rev-parse', 'HEAD'),
        'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'contract_sha256': hashlib.sha256((MI.ROOT / 'docs' / 'memory-interface-v6-disagreement-contract.md').read_bytes()).hexdigest(),
        'scientific_uncompressed_sha256': hashlib.sha256(payload).hexdigest(),
        'device': str(MI.DEV),
        'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
        'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
        'dtype': 'float32 params; float64 LogMixture/PoE', 'workers': workers,
        'wall_seconds': time.perf_counter() - t0,
        'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
        'seed_policy': 'seeds 556-560; world seed*10+n; s=seed+1000: base/peer0 init s+100j noise s+4000+100j '
                       'batch s+7 stream s; views3 lin1 init s+5000 noise s+9000 batch s+5007 stream s; '
                       'peer1 init s+5000+100j noise s+9000+100j batch s+5007 stream s+5000',
        'tasks': {k: r for k, _, r in out},
    }
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(rd), indent=1))


if __name__ == '__main__':
    main()
