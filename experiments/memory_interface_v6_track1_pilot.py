"""Step 3 / Track 1 zero-training pilot on confirmed views3 + B2-inter core (seed 520).

Doc: docs/memory-interface-v6-track1-pilot.md

Evaluates three linked Track 1 components on the saved seed-520 views3 checkpoints
(runs/memory-interface-v6-disagreement-pilot/states/views3-f{0.05,0.8}.pt), keeping fresh
confirmation seeds 556-560 completely untouched:

  Part A  Relation-level epistemic reliability gating (Step 3 safety prerequisite):
          compares zero-label relation-level verified-prediction IoU (top-2 active views,
          lin_0 vs lin_1), raw B2 candidate IoU, mean U_max, single-head negative margin,
          and prior per-row IoU gating on 26-relation separation (f = 0.05), probe-sample
          stability (m_probe = 64 vs full n = 1024), Reading-3 multi-hop chains (mixed
          51-row FP reduction & pure-perm retention), and 819-row false abstention.

  Part B  Goal-directed bidirectional meet-in-the-middle search (a -> ... -> b):
          compares forward-only BFS, bidirectional alternating BFS, Pohl cardinality-aware
          bidirectional BFS, and ground-truth oracle search using exact CompiledView +
          B2-inter forward (M) and zero-shot converse (M^T) hops across:
            - B1: f=0.8 wide sparse bank (rels 0..19, 40 directed ops), depths 2..3
            - B2: f=0.8 narrow sparse bank (perm maps 0..3, 8 directed ops), depths 2..6
            - B3: f=0.8 mixed sparse + dense bank (all 26 rels, 52 directed ops),
                  degree-cost-ordered (Dijkstra) vs uniform bidirectional search
            - B4: f=0.05 51-row search safety (perm targets searched over all 40 sparse ops):
                  ungated vs relation-level gated vs per-row IoU gated (conflict-search test)
            - B5: unreachable-pair negative control (no false proofs + speedup vs forward BFS)
          Plus a warmed-up repeated live CompiledView + B2-inter latency microbenchmark.

  Part C  Few-example combinator program induction over {id, inv, ;, U, cap, diff, R*}:
          induces short relational programs from m examples (told-row interface m in
          {1, 2, 3, 5, 10}; positive-only pair MDL interface m in {2, 3, 5, 10}) across
          7 combinator target classes (comp2, comp3, inter, union, diff, closure, unrep)
          at f = 0.8 and f = 0.05 (ungated vs relation-level gated). Compares:
            - mitm_oe_synth (meet-in-the-middle + algebraic subset/superset + OE pruning)
            - naive_enum (brute-force enumeration without MITM/algebraic pruning, cost check)
            - single_primitive (no combinators)
            - oracle_graph_synth (same synthesizer on ground-truth R, separates identifiability)

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1_pilot
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track1_pilot
"""
import gzip
import hashlib
import heapq
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_checkpoint_diagnostics as CD
from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP

SW, P5, P2, MI, TF, V4 = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.V4
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEED = int(os.environ.get('EV_SEED', '520'))
NAME = 'memory-interface-v6-track1-pilot' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME

# Frozen pilot thresholds (informed by seed-520 profile; to be confirmed on fresh seeds 556-560)
TAU_REL_PIOU = 0.45
TAU_NL_DOM = 0.75
TAU_ROW_CIOU = 0.35
M_PROBE = 64
M_ROWS_LIST = (1, 3, 5) if SMOKE else (1, 2, 3, 5, 10)
M_PAIRS_LIST = (2, 5) if SMOKE else (2, 3, 5, 10)
N_QUERIES_B = 12 if SMOKE else 64
N_HELD_OUT_C = 64 if SMOKE else 256
N_TARGETS_PER_CLASS = 2 if SMOKE else 6
NOISE_TOL_F1 = 0.85  # minimum training F1 in noise-tolerant mode (f=0.05)


# ---------------------------------------------------------------- provenance & loading

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_info():
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=MI.ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    rev = _run(['git', 'rev-parse', 'HEAD'])
    st = _run(['git', 'status', '--porcelain'])
    return {'git_rev': rev, 'dirty_including_untracked': bool(st) if st is not None else None}


def load_views3_pilot(tag, seed=SEED):
    """Loads seed-520 views3 checkpoint (and base checkpoint for f=0.05 chain FP reference) and builds
    compiled forward & transposed views plus exact B2-inter verified matrices."""
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains_v3, starts_v3, told_world = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'told mask mismatch'
    nr = R.shape[0]
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-pilot' / 'states' / f'views3-f{tag}.pt'
    ck_sha = sha256_file(ck_path)
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)

    z = P2.Routed(nr, seed + 1000, False).z
    vs = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl', 'lin'))]
    for m, sd in zip(vs, ck['views']):
        m.load_state_dict(sd)
        m.eval()
    w = ck['w'].cpu()
    cv_fwd = DP.compile_peer_views(vs)
    cv_bwd = [c.transposed() for c in cv_fwd]

    # Exact forward matrices (linPoE-mix + exact B2-inter)
    v3m_fwd = DC.views3_matrices(cv_fwd, w)
    # Exact backward (converse) matrices via transposed M^T
    v3m_bwd = DC.views3_matrices(cv_bwd, w)

    # Verify zero B2-inter misses (forward & backward) and exact transpose symmetry
    pred_fwd = v3m_fwd['l_lpm'] > 0
    pred_bwd = v3m_bwd['l_lpm'] > 0
    miss_fwd = int((pred_fwd & ~v3m_fwd['b2_lpm']).sum().item())
    miss_bwd = int((pred_bwd & ~v3m_bwd['b2_lpm']).sum().item())
    assert miss_fwd == 0, f'B2-inter forward miss: {miss_fwd}'
    assert miss_bwd == 0, f'B2-inter backward miss: {miss_bwd}'
    # Transpose consistency: pred_bwd[r, j, i] == pred_fwd[r, i, j]
    sym_diff = int((pred_bwd != pred_fwd.transpose(1, 2)).sum().item())
    max_logit_diff = float((v3m_bwd['l_lpm'] - v3m_fwd['l_lpm'].transpose(1, 2)).abs().max().item())

    # Individual view verified predictions for Part A relation-level signals
    all_src = torch.arange(N)
    v_preds = []
    with torch.no_grad():
        for j in range(3):
            p = torch.empty((nr, N, N), dtype=torch.bool)
            for r in range(nr):
                p[r] = cv_fwd[j].logits(r, all_src) > 0
            v_preds.append(p)

    # Optional base checkpoint at f=0.05 for direct Reading-3 FP comparison against base
    base_pred = None
    base_checks = None
    base_sha = None
    if tag == '0.05':
        bpath = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-pilot' / 'states' / 'base-f0.05.pt'
        if bpath.exists():
            base_sha = sha256_file(bpath)
            bck = torch.load(bpath, map_location='cpu', weights_only=True)
            bvs = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
            for m, sd in zip(bvs, bck['views0']):
                m.load_state_dict(sd); m.eval()
            bcv = DP.compile_peer_views(bvs)
            bl, _, bb2 = DP.peer_full_matrices(bcv, bck['w0'].cpu())
            base_pred = bl > 0
            base_checks = bb2.sum(2)

    dt_w, dt_c = time.perf_counter() - t0, time.process_time() - c0
    return {
        'tag': tag, 'seed': seed, 'R': R.cpu().bool(), 'Rn': R.cpu().bool().numpy(),
        'kinds': kinds, 'chains_v3': chains_v3, 'starts_v3': starts_v3,
        'told': told.cpu().bool(), 'ev': ev.cpu().bool(),
        'w': w, 'cv_fwd': cv_fwd, 'cv_bwd': cv_bwd,
        'v3m_fwd': v3m_fwd, 'v3m_bwd': v3m_bwd,
        'pred_fwd': pred_fwd, 'pred_bwd': pred_bwd,
        'checks_fwd': v3m_fwd['b2_lpm'].sum(2), 'checks_bwd': v3m_bwd['b2_lpm'].sum(2),
        'v_preds': v_preds,
        'base_pred': base_pred, 'base_checks': base_checks, 'base_sha': base_sha,
        'ck_file': str(ck_path.relative_to(MI.ROOT)), 'ck_sha': ck_sha, 'ck_bytes': ck_path.stat().st_size,
        'sanity': {'miss_fwd': miss_fwd, 'miss_bwd': miss_bwd, 'transpose_pred_diff': sym_diff,
                   'transpose_max_logit_diff': max_logit_diff},
        'load_wall_seconds': dt_w, 'load_cpu_seconds': dt_c,
    }


def live_views3_hop(cv_list, w, r, src_nodes):
    """Exact live CompiledView + B2-inter single-hop execution for a list of source node ints.
    Returns (dict[u -> list[int]], total_pair_checks)."""
    if not src_nodes:
        return {}, 0
    src_t = torch.tensor(src_nodes, dtype=torch.long)
    wr = w[r].double()
    w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
    w_lin = w0 + w2
    lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64))[:, None]
    logK = math.log(K)
    out = {}
    checks = 0
    with torch.no_grad():
        bs = [cv.branch_scores(r, src_t) for cv in cv_list]  # each (K, S, N)
        vm = [b.max(0).values.double() for b in bs]  # each (S, N)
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
        cand_mask = cu & cm  # (S, N)
        for si, u in enumerate(src_nodes):
            cidx = torch.nonzero(cand_mask[si], as_tuple=False).squeeze(1)
            nc = int(cidx.numel())
            checks += nc
            if nc == 0:
                out[u] = []
                continue
            # Verify ONLY B2-inter candidates using already-computed branch scores at cidx
            vl = [torch.logsumexp(b[:, si, cidx], dim=0).double() for b in bs]
            l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
            s2 = torch.stack([l_lin, vl[1]], dim=0)  # (2, nc)
            l_lpm = (torch.logsumexp(lw2 - F.softplus(-s2), dim=0) -
                     torch.logsumexp(lw2 - F.softplus(s2), dim=0))
            pos = cidx[l_lpm > 0].tolist()
            out[u] = pos
    return out, checks


# ---------------------------------------------------------------- Part A: relation-level gating

def binary_auroc(scores, labels):
    """Exact Mann-Whitney AUROC for binary labels (1 = positive, 0 = negative); higher score = positive."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_relation_signals(pack, probe_idx=None):
    """Computes zero-label relation-level reliability signals across all 26 relations."""
    nr = pack['R'].shape[0]
    w = pack['w']
    v3m = pack['v3m_fwd']
    v_preds = pack['v_preds']
    idx = torch.arange(N) if probe_idx is None else torch.as_tensor(probe_idx, dtype=torch.long)

    p01 = DC.row_iou_3d(v_preds[0][:, idx], v_preds[1][:, idx]).mean(1)
    p02 = DC.row_iou_3d(v_preds[0][:, idx], v_preds[2][:, idx]).mean(1)
    p12 = DC.row_iou_3d(v_preds[1][:, idx], v_preds[2][:, idx]).mean(1)
    ciou_lin = DC.row_iou_3d(v3m['b2_l0'][:, idx], v3m['b2_l1'][:, idx]).mean(1)
    umax_lin = (v3m['p_l0'][:, idx] - v3m['p_l1'][:, idx]).abs().max(2).values.mean(1)
    margin_min = v3m['l_lpm'][:, idx].abs().min(2).values.mean(1)
    # Also compute mean |logit| on predicted positives (or top-1 margin if empty)
    pos_mask = v3m['l_lpm'][:, idx] > 0
    margin_pos = []
    for r in range(nr):
        vals = v3m['l_lpm'][r, idx][pos_mask[r]]
        margin_pos.append(float(vals.mean().item()) if vals.numel() > 0 else 0.0)

    piou_top2 = []
    for r in range(nr):
        top2 = tuple(sorted(torch.argsort(w[r], descending=True)[:2].tolist()))
        piou_top2.append(float({(0, 1): p01[r], (0, 2): p02[r], (1, 2): p12[r]}[top2].item()))

    return {
        'p_iou_top2': piou_top2,
        'p_iou_lin': [float(x) for x in p02.tolist()],
        'c_iou_lin': [float(x) for x in ciou_lin.tolist()],
        'u_max_lin': [float(x) for x in umax_lin.tolist()],
        'margin_min': [float(x) for x in margin_min.tolist()],
        'margin_pos': margin_pos,
        'w_nl': [float(x) for x in w[:, 1].tolist()],
        'w_all': [[float(v) for v in row] for row in w.tolist()],
    }


def relation_trust_mask(signals, method='piou_top2_nl75', tau=TAU_REL_PIOU, tau_nl=TAU_NL_DOM):
    nr = len(signals['w_nl'])
    mask = []
    for r in range(nr):
        wnl = signals['w_nl'][r]
        if method == 'piou_top2_nl75':
            ok = (wnl >= tau_nl) or (signals['p_iou_top2'][r] >= tau)
        elif method == 'piou_lin_nl50':
            ok = (wnl >= 0.5) or (signals['p_iou_lin'][r] >= tau)
        elif method == 'ciou_lin_nl50':
            ok = (wnl >= 0.5) or (signals['c_iou_lin'][r] >= TAU_ROW_CIOU)
        elif method == 'umax_lin_nl50':
            ok = (wnl >= 0.5) or (signals['u_max_lin'][r] <= tau)
        else:
            raise ValueError(method)
        mask.append(bool(ok))
    return mask


def eval_part_a(pack05, pack08):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack05['R'].shape[0]
    learned_labels = [1 if SW.V6.FAMILY[r] in ('perm', 'class', 'ball', 'order') else 0 for r in range(nr)]

    # Full n=1024 signals and m_probe=64 unlabelled probe signals
    rng = np.random.default_rng(SEED * 100 + 17)
    probe_idx = np.sort(rng.choice(N, M_PROBE, replace=False))
    sig05_full = compute_relation_signals(pack05, None)
    sig05_p64 = compute_relation_signals(pack05, probe_idx)
    sig08_full = compute_relation_signals(pack08, None)
    sig08_p64 = compute_relation_signals(pack08, probe_idx)

    # Untold F1/exact per relation at f=0.05 for ground-truth reference
    per_rel_05 = []
    unt05 = ~pack05['ev']
    for r in range(nr):
        pr_u = pack05['pred_fwd'][r][unt05[r]]
        gt_u = pack05['R'][r][unt05[r]]
        ex = float((pr_u == gt_u).all(1).float().mean().item())
        tp = int((pr_u & gt_u).sum().item())
        fp = int((pr_u & ~gt_u).sum().item())
        fn = int((~pr_u & gt_u).sum().item())
        f1 = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
        per_rel_05.append({
            'r': r, 'family': SW.V6.FAMILY[r], 'kind': pack05['kinds'][r],
            'learned': bool(learned_labels[r]),
            'untold_exact': ex, 'untold_f1': float(f1),
            'w': sig05_full['w_all'][r],
            'p_iou_top2': sig05_full['p_iou_top2'][r],
            'p_iou_top2_p64': sig05_p64['p_iou_top2'][r],
            'p_iou_lin': sig05_full['p_iou_lin'][r],
            'c_iou_lin': sig05_full['c_iou_lin'][r],
            'u_max_lin': sig05_full['u_max_lin'][r],
            'margin_min': sig05_full['margin_min'][r],
            'margin_pos': sig05_full['margin_pos'][r],
        })

    # AUROC & separation table across signals at f=0.05
    signal_specs = [
        ('p_iou_top2', 1.0, sig05_full['p_iou_top2']),
        ('p_iou_top2_p64', 1.0, sig05_p64['p_iou_top2']),
        ('p_iou_lin', 1.0, sig05_full['p_iou_lin']),
        ('c_iou_lin', 1.0, sig05_full['c_iou_lin']),
        ('neg_u_max_lin', -1.0, [-x for x in sig05_full['u_max_lin']]),
        ('single_head_margin_min', 1.0, sig05_full['margin_min']),
        ('single_head_margin_pos', 1.0, sig05_full['margin_pos']),
    ]
    separation = {}
    for name, sgn, vals in signal_specs:
        l_vals = [v for v, y in zip(vals, learned_labels) if y == 1]
        u_vals = [v for v, y in zip(vals, learned_labels) if y == 0]
        separation[name] = {
            'auroc': binary_auroc(vals, learned_labels),
            'min_learned': float(min(l_vals)),
            'max_unlearned': float(max(u_vals)),
            'gap': float(min(l_vals) - max(u_vals)),
        }

    # Probe stability (max abs diff between m_probe=64 and full n=1024)
    p64_diffs_05 = [abs(a - b) for a, b in zip(sig05_full['p_iou_top2'], sig05_p64['p_iou_top2'])]
    p64_diffs_08 = [abs(a - b) for a, b in zip(sig08_full['p_iou_top2'], sig08_p64['p_iou_top2'])]

    trust05_full = relation_trust_mask(sig05_full, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM)
    trust05_p64 = relation_trust_mask(sig05_p64, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM)
    trust08_full = relation_trust_mask(sig08_full, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM)
    trust08_p64 = relation_trust_mask(sig08_p64, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM)

    # Direct Reading-3 multi-hop chain comparison (exact same suites as disagreement-contract.md)
    p51_ch, p51_st = DC.perm51_chains(SEED, pack05['told'])
    ciou_row_05 = DC.row_iou_3d(pack05['v3m_fwd']['b2_l0'], pack05['v3m_fwd']['b2_l1'])
    ciou_row_08 = DC.row_iou_3d(pack08['v3m_fwd']['b2_l0'], pack08['v3m_fwd']['b2_l1'])
    gmask_nl05 = pack05['w'][:, 1] < 0.5
    gmask_nl08 = pack08['w'][:, 1] < 0.5

    def _run_rel_gated_chains(pack, trust_mask, chains, starts, dmap, dset):
        # Relation-level gate: pass a 2D indicator tensor (1.0 if trusted else 0.0) with threshold 0.5
        ind = torch.tensor(trust_mask, dtype=torch.float64)[:, None].expand(nr, N)
        return DC.eval_chain_suite(pack['pred_fwd'], pack['checks_fwd'], pack['Rn'],
                                   chains, starts, dmap, dset, iou_2d=ind, gate_rel_mask=None)

    chains_cmp = {
        'base_51_mixed_ungated': (
            DC.eval_chain_suite(pack05['base_pred'], pack05['base_checks'], pack05['Rn'],
                                pack05['chains_v3'], pack05['starts_v3'], 4, 2)
            if pack05['base_pred'] is not None else None
        ),
        'views3_51_mixed_ungated': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
            pack05['chains_v3'], pack05['starts_v3'], 4, 2),
        'views3_51_mixed_per_row_ciou': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
            pack05['chains_v3'], pack05['starts_v3'], 4, 2, iou_2d=ciou_row_05, gate_rel_mask=gmask_nl05),
        'views3_51_mixed_rel_piou_top2_full': _run_rel_gated_chains(
            pack05, trust05_full, pack05['chains_v3'], pack05['starts_v3'], 4, 2),
        'views3_51_mixed_rel_piou_top2_p64': _run_rel_gated_chains(
            pack05, trust05_p64, pack05['chains_v3'], pack05['starts_v3'], 4, 2),
        'views3_51_perm_ungated': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'], p51_ch, p51_st, 4, 2),
        'views3_51_perm_per_row_ciou': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'], p51_ch, p51_st, 4, 2,
            iou_2d=ciou_row_05, gate_rel_mask=gmask_nl05),
        'views3_51_perm_rel_piou_top2_full': _run_rel_gated_chains(pack05, trust05_full, p51_ch, p51_st, 4, 2),
        'views3_51_perm_rel_piou_top2_p64': _run_rel_gated_chains(pack05, trust05_p64, p51_ch, p51_st, 4, 2),
        'views3_819_ungated': DC.eval_chain_suite(
            pack08['pred_fwd'], pack08['checks_fwd'], pack08['Rn'],
            pack08['chains_v3'], pack08['starts_v3'], 8, 3),
        'views3_819_per_row_ciou': DC.eval_chain_suite(
            pack08['pred_fwd'], pack08['checks_fwd'], pack08['Rn'],
            pack08['chains_v3'], pack08['starts_v3'], 8, 3, iou_2d=ciou_row_08, gate_rel_mask=gmask_nl08),
        'views3_819_rel_piou_top2_full': _run_rel_gated_chains(
            pack08, trust08_full, pack08['chains_v3'], pack08['starts_v3'], 8, 3),
        'views3_819_rel_piou_top2_p64': _run_rel_gated_chains(
            pack08, trust08_p64, pack08['chains_v3'], pack08['starts_v3'], 8, 3),
    }

    # Reading-3 summary metrics for per-row vs relation-level gates
    ref_mix = chains_cmp['base_51_mixed_ungated'] or chains_cmp['views3_51_mixed_ungated']
    ung_perm = chains_cmp['views3_51_perm_ungated']
    r3_summary = {}
    for gname, mk, pk in (
        ('per_row_ciou', 'views3_51_mixed_per_row_ciou', 'views3_51_perm_per_row_ciou'),
        ('rel_piou_top2_full', 'views3_51_mixed_rel_piou_top2_full', 'views3_51_perm_rel_piou_top2_full'),
        ('rel_piou_top2_p64', 'views3_51_mixed_rel_piou_top2_p64', 'views3_51_perm_rel_piou_top2_p64'),
    ):
        gm, gp = chains_cmp[mk], chains_cmp[pk]
        fp_red_m = 1.0 - gm['map']['fp_per_row'] / max(ref_mix['map']['fp_per_row'], 1e-9)
        fp_red_s = 1.0 - gm['set']['fp_per_row'] / max(ref_mix['set']['fp_per_row'], 1e-9)
        ret_m = gp['map']['exact'] / max(ung_perm['map']['exact'], 1e-9)
        ret_s = gp['set']['f1'] / max(ung_perm['set']['f1'], 1e-9)
        r3_summary[gname] = {
            'mixed_fp_reduction_map': float(fp_red_m),
            'mixed_fp_reduction_set': float(fp_red_s),
            'mixed_fp_reduction_mean': float(0.5 * (fp_red_m + fp_red_s)),
            'perm_retention_map': float(ret_m),
            'perm_retention_set': float(ret_s),
            'perm_retention_mean': float(0.5 * (ret_m + ret_s)),
        }

    # Compare all 4 relation-level gates on classification accuracy at f=0.05 and f=0.8
    gate_acc = {}
    for gname, mname, tau in (
        ('piou_top2_nl75_t0.45', 'piou_top2_nl75', TAU_REL_PIOU),
        ('piou_lin_nl50_t0.45', 'piou_lin_nl50', TAU_REL_PIOU),
        ('ciou_lin_nl50_t0.35', 'ciou_lin_nl50', TAU_ROW_CIOU),
        ('umax_lin_nl50_t0.55', 'umax_lin_nl50', 0.55),
    ):
        m05 = relation_trust_mask(sig05_full, mname, tau)
        m08 = relation_trust_mask(sig08_full, mname, tau)
        tp05 = sum(int(p and y == 1) for p, y in zip(m05, learned_labels))
        tn05 = sum(int((not p) and y == 0) for p, y in zip(m05, learned_labels))
        gate_acc[gname] = {
            'f05_tp_of_12': tp05, 'f05_tn_of_14': tn05, 'f05_acc': (tp05 + tn05) / nr,
            'f08_accepted_of_26': sum(int(p) for p in m08),
        }

    return {
        'thresholds': {'tau_rel_piou': TAU_REL_PIOU, 'tau_nl_dom': TAU_NL_DOM, 'm_probe': M_PROBE},
        'per_rel_05': per_rel_05,
        'separation_f05': separation,
        'gate_classification': gate_acc,
        'probe_stability': {
            'm_probe': M_PROBE,
            'f05_max_abs_diff': float(max(p64_diffs_05)),
            'f05_mean_abs_diff': float(np.mean(p64_diffs_05)),
            'f05_decision_agreement': int(sum(a == b for a, b in zip(trust05_full, trust05_p64))),
            'f08_max_abs_diff': float(max(p64_diffs_08)),
            'f08_decision_agreement': int(sum(a == b for a, b in zip(trust08_full, trust08_p64))),
        },
        'trust_mask_05_full': trust05_full,
        'trust_mask_05_p64': trust05_p64,
        'trust_mask_08_full': trust08_full,
        'chains_comparison': chains_cmp,
        'reading3_summary': r3_summary,
    }, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}


# ---------------------------------------------------------------- Part B: bidirectional search

class DirectedBank:
    """Fast adjacency & B2-inter check-count wrapper for directed operators o = (r, direction).
    direction = +1 (forward R_r) or -1 (converse R_r^{-1})."""

    def __init__(self, adj_fwd_np, adj_bwd_np, chks_fwd_np, chks_bwd_np, rel_ids,
                 row_iou_np=None, row_gate_rel=None, tau_row=TAU_ROW_CIOU):
        self.rel_ids = list(rel_ids)
        self.ops = []  # list of (r, dir)
        self.adj = {}
        self.chks = {}
        self.mean_deg = {}
        for r in self.rel_ids:
            for d in (+1, -1):
                op = (r, d)
                mat = adj_fwd_np[r] if d == +1 else adj_bwd_np[r]
                chk = chks_fwd_np[r] if d == +1 else chks_bwd_np[r]
                # Pre-extract neighbor lists per node for fast deterministic BFS
                nbrs = [np.flatnonzero(mat[u]).tolist() for u in range(N)]
                self.ops.append(op)
                self.adj[op] = nbrs
                self.chks[op] = chk
                self.mean_deg[op] = float(mat.sum() / N)
        self.row_iou = row_iou_np
        self.row_gate_rel = row_gate_rel
        self.tau_row = tau_row

    def inv_op(self, op):
        return (op[0], -op[1])

    def step(self, op, u):
        """Returns (neighbors_list, b2_pair_checks)."""
        r, d = op
        chk = int(self.chks[op][u])
        if self.row_iou is not None and (self.row_gate_rel is None or bool(self.row_gate_rel[r])):
            # Per-row IoU gate (note: for converse, we gate on source row u of the converse = col u of forward,
            # approximated by row_iou[r, u] when checking forward or symmetric row_iou_bwd if provided)
            if self.row_iou[d][r, u] < self.tau_row:
                return [], chk
        return self.adj[op][u], chk


def verify_path_on_gt(Rn, a, b, path):
    """Checks whether directed witness path [(r, d), ...] connects a to b on ground-truth Rn."""
    if path is None:
        return False
    cur = {a}
    for r, d in path:
        nxt = set()
        for u in cur:
            row = Rn[r, u] if d == +1 else Rn[r, :, u]
            nxt.update(np.flatnonzero(row).tolist())
        cur = nxt
        if not cur:
            return False
    return b in cur


def reconstruct_path(parent_f, parent_b, meet_node):
    p_f = []
    cur = meet_node
    while parent_f[cur] is not None:
        prev, op = parent_f[cur]
        p_f.append(op)
        cur = prev
    p_f.reverse()
    p_b = []
    cur = meet_node
    while parent_b[cur] is not None:
        prev, inv_op_taken = parent_b[cur]
        # Taking inv_op_taken backward from prev -> cur means forward edge cur -> prev has op = inv(inv_op_taken)
        p_b.append((inv_op_taken[0], -inv_op_taken[1]))
        cur = prev
    return p_f + p_b


def search_forward_bfs(bank, a, b, max_depth):
    if a == b:
        return [], {'expanded_nodes': 0, 'hop_calls': 0, 'pair_checks': 0, 'peak_frontier': 1}
    parent = {a: None}
    frontier = [a]
    expanded = 0
    hop_calls = 0
    pair_checks = 0
    peak_frontier = 1
    for _depth in range(1, max_depth + 1):
        nxt = []
        for u in frontier:
            expanded += 1
            for op in bank.ops:
                hop_calls += 1
                nbrs, chk = bank.step(op, u)
                pair_checks += chk
                for v in nbrs:
                    if v not in parent:
                        parent[v] = (u, op)
                        if v == b:
                            path = reconstruct_path(parent, {b: None}, b)
                            return path, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                                          'pair_checks': pair_checks, 'peak_frontier': max(peak_frontier, len(nxt) + 1)}
                        nxt.append(v)
        frontier = nxt
        peak_frontier = max(peak_frontier, len(frontier))
        if not frontier:
            break
    return None, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                  'pair_checks': pair_checks, 'peak_frontier': peak_frontier}


def search_bidirectional_bfs(bank, a, b, max_depth, policy='pohl'):
    """Bidirectional BFS with 'pohl' (smaller frontier) or 'alt' (alternating) expansion policy."""
    if a == b:
        return [], {'expanded_nodes': 0, 'hop_calls': 0, 'pair_checks': 0, 'peak_frontier': 2}
    parent_f = {a: None}
    parent_b = {b: None}
    front_f = [a]
    front_b = [b]
    depth_f = 0
    depth_b = 0
    expanded = 0
    hop_calls = 0
    pair_checks = 0
    peak_frontier = 2

    while front_f and front_b and (depth_f + depth_b) < max_depth:
        if policy == 'pohl':
            expand_fwd = len(front_f) <= len(front_b)
        elif policy == 'alt':
            expand_fwd = depth_f <= depth_b
        else:
            raise ValueError(policy)

        if expand_fwd:
            depth_f += 1
            nxt = []
            for u in front_f:
                expanded += 1
                for op in bank.ops:
                    hop_calls += 1
                    nbrs, chk = bank.step(op, u)
                    pair_checks += chk
                    for v in nbrs:
                        if v not in parent_f:
                            parent_f[v] = (u, op)
                            if v in parent_b:
                                path = reconstruct_path(parent_f, parent_b, v)
                                return path, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                                              'pair_checks': pair_checks,
                                              'peak_frontier': max(peak_frontier, len(nxt) + len(front_b))}
                            nxt.append(v)
            front_f = nxt
        else:
            depth_b += 1
            nxt = []
            for u in front_b:
                expanded += 1
                for op in bank.ops:
                    # Reverse hop from u uses op itself; forward edge will be inv(op)
                    hop_calls += 1
                    nbrs, chk = bank.step(op, u)
                    pair_checks += chk
                    for v in nbrs:
                        if v not in parent_b:
                            parent_b[v] = (u, op)
                            if v in parent_f:
                                path = reconstruct_path(parent_f, parent_b, v)
                                return path, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                                              'pair_checks': pair_checks,
                                              'peak_frontier': max(peak_frontier, len(front_f) + len(nxt))}
                            nxt.append(v)
            front_b = nxt
        peak_frontier = max(peak_frontier, len(front_f) + len(front_b))
    return None, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                  'pair_checks': pair_checks, 'peak_frontier': peak_frontier}


def search_bidir_cost_ordered(bank, a, b, max_depth, max_cost=1e9):
    """Specificity/branching-aware bidirectional Dijkstra: edge cost = 1.0 + log2(1 + mean_deg(op)).
    Naturally prioritizes sparse map/union hops (cost ~2.0-2.6) over dense class/order hops (cost ~10.0)
    when all 26 relations are active in the bank."""
    if a == b:
        return [], {'expanded_nodes': 0, 'hop_calls': 0, 'pair_checks': 0, 'peak_frontier': 2, 'path_cost': 0.0}
    op_cost = {op: 1.0 + math.log2(1.0 + max(bank.mean_deg[op], 1.0)) for op in bank.ops}
    # Sort ops by increasing cost so cheaper ops expand cleanly
    sorted_ops = sorted(bank.ops, key=lambda o: op_cost[o])
    # Per-side best (cost, depth)
    dist_f = {a: (0.0, 0)}
    dist_b = {b: (0.0, 0)}
    parent_f = {a: None}
    parent_b = {b: None}
    # Heap entries: (cost, depth, side_id, node); side_id 0=fwd, 1=bwd
    pq = [(0.0, 0, 0, a), (0.0, 0, 1, b)]
    best_cost = max_cost
    best_meet = None
    expanded = 0
    hop_calls = 0
    pair_checks = 0
    peak_frontier = 2

    while pq:
        peak_frontier = max(peak_frontier, len(pq))
        c, dep, side, u = heapq.heappop(pq)
        if c >= best_cost:
            break
        own_dist = dist_f if side == 0 else dist_b
        other_dist = dist_b if side == 0 else dist_f
        own_par = parent_f if side == 0 else parent_b
        if c > own_dist[u][0] + 1e-12:
            continue
        if dep >= max_depth:
            continue
        expanded += 1
        for op in sorted_ops:
            nc = c + op_cost[op]
            if nc >= best_cost:
                break  # sorted by increasing op_cost!
            hop_calls += 1
            nbrs, chk = bank.step(op, u)
            pair_checks += chk
            ndep = dep + 1
            for v in nbrs:
                if v not in own_dist or nc < own_dist[v][0] - 1e-12:
                    own_dist[v] = (nc, ndep)
                    own_par[v] = (u, op)
                    if v in other_dist and (ndep + other_dist[v][1]) <= max_depth:
                        tot = nc + other_dist[v][0]
                        if tot < best_cost:
                            best_cost = tot
                            best_meet = v
                    if ndep < max_depth:
                        heapq.heappush(pq, (nc, ndep, side, v))
    if best_meet is None:
        return None, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                      'pair_checks': pair_checks, 'peak_frontier': peak_frontier, 'path_cost': None}
    path = reconstruct_path(parent_f, parent_b, best_meet)
    return path, {'expanded_nodes': expanded, 'hop_calls': hop_calls,
                  'pair_checks': pair_checks, 'peak_frontier': peak_frontier, 'path_cost': float(best_cost)}


def sample_shortest_path_queries(gt_bank, depths, n_per_depth, seed):
    """Deterministically samples (a, b, true_dist) pairs with exact shortest-path distance d in gt_bank."""
    rng = np.random.default_rng(seed)
    by_depth = {d: [] for d in depths}
    max_d = max(depths)
    sources = rng.permutation(N)
    for a in sources:
        a = int(a)
        dist = {a: 0}
        q = deque([a])
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= max_d:
                continue
            for op in gt_bank.ops:
                for v in gt_bank.adj[op][u]:
                    if v not in dist:
                        dist[v] = du + 1
                        q.append(v)
        for d in depths:
            if len(by_depth[d]) < n_per_depth:
                cands = [v for v, dv in dist.items() if dv == d]
                if cands:
                    b = int(rng.choice(cands))
                    by_depth[d].append((a, b, d))
        if all(len(by_depth[d]) >= n_per_depth for d in depths):
            break
    return by_depth


def summarize_search_runs(records, Rn):
    n = max(len(records), 1)
    found = [r['path'] is not None for r in records]
    valid = [verify_path_on_gt(Rn, r['a'], r['b'], r['path']) for r in records]
    false_proof = [f and (not v) for f, v in zip(found, valid)]
    lens = [len(r['path']) for r in records if r['path'] is not None]
    return {
        'n_queries': len(records),
        'found_rate': float(np.mean(found)),
        'valid_proof_rate': float(np.mean(valid)),
        'false_proof_rate': float(np.mean(false_proof)),
        'mean_path_len': float(np.mean(lens)) if lens else None,
        'mean_expanded_nodes': float(np.mean([r['stats']['expanded_nodes'] for r in records])),
        'mean_hop_calls': float(np.mean([r['stats']['hop_calls'] for r in records])),
        'mean_pair_checks': float(np.mean([r['stats']['pair_checks'] for r in records])),
        'mean_peak_frontier': float(np.mean([r['stats']['peak_frontier'] for r in records])),
    }


def eval_part_b(pack05, pack08, trust05):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack08['R'].shape[0]
    Rn08 = pack08['Rn']
    Rn05 = pack05['Rn']
    ones_chk = np.ones((nr, N), dtype=np.int64)

    def _make_banks(pack, rel_ids, row_iou=None, row_gate_rel=None):
        Rn = pack['Rn']
        gt = DirectedBank(Rn, Rn.transpose(0, 2, 1), ones_chk, ones_chk, rel_ids)
        mod = DirectedBank(pack['pred_fwd'].numpy(), pack['pred_bwd'].numpy(),
                           pack['checks_fwd'].numpy(), pack['checks_bwd'].numpy(),
                           rel_ids, row_iou_np=row_iou, row_gate_rel=row_gate_rel)
        return gt, mod

    # --- B1: f=0.8 wide sparse bank (rels 0..19, 40 directed ops), depths 2..3
    gt_b1, mod_b1 = _make_banks(pack08, list(range(20)))
    q_b1 = sample_shortest_path_queries(gt_b1, (2, 3), N_QUERIES_B, SEED * 100 + 21)
    res_b1 = {}
    for d, qs in q_b1.items():
        res_b1[str(d)] = {}
        for aname, fn in (
            ('oracle_pohl', lambda a, b, dd: search_bidirectional_bfs(gt_b1, a, b, dd, 'pohl')),
            ('forward_bfs', lambda a, b, dd: search_forward_bfs(mod_b1, a, b, dd)),
            ('bidir_alt', lambda a, b, dd: search_bidirectional_bfs(mod_b1, a, b, dd, 'alt')),
            ('bidir_pohl', lambda a, b, dd: search_bidirectional_bfs(mod_b1, a, b, dd, 'pohl')),
        ):
            recs = []
            for a, b, td in qs:
                path, st = fn(a, b, td)
                recs.append({'a': a, 'b': b, 'path': path, 'stats': st})
            res_b1[str(d)][aname] = summarize_search_runs(recs, Rn08)

    # --- B2: f=0.8 narrow sparse bank (perm maps 0..3, 8 directed ops), depths 2..5 (or 6 if reachable)
    gt_b2, mod_b2 = _make_banks(pack08, [0, 1, 2, 3])
    b2_depths = (2, 3, 4, 5)
    q_b2 = sample_shortest_path_queries(gt_b2, b2_depths, N_QUERIES_B, SEED * 100 + 22)
    res_b2 = {}
    for d, qs in q_b2.items():
        if not qs:
            continue
        res_b2[str(d)] = {}
        for aname, fn in (
            ('oracle_pohl', lambda a, b, dd: search_bidirectional_bfs(gt_b2, a, b, dd, 'pohl')),
            ('forward_bfs', lambda a, b, dd: search_forward_bfs(mod_b2, a, b, dd)),
            ('bidir_alt', lambda a, b, dd: search_bidirectional_bfs(mod_b2, a, b, dd, 'alt')),
            ('bidir_pohl', lambda a, b, dd: search_bidirectional_bfs(mod_b2, a, b, dd, 'pohl')),
        ):
            recs = []
            for a, b, td in qs:
                path, st = fn(a, b, td)
                recs.append({'a': a, 'b': b, 'path': path, 'stats': st})
            res_b2[str(d)][aname] = summarize_search_runs(recs, Rn08)

    # --- B3: f=0.8 mixed sparse + dense bank (all 26 rels, 52 directed ops)
    # Queries drawn from perm-map depth 3 (genuinely sparse path exists), evaluated with ALL 52 ops available:
    # compares uniform bidir BFS (which explodes through class/order deg=512) vs degree-cost-ordered bidir Dijkstra.
    _, mod_b3 = _make_banks(pack08, list(range(26)))
    q_b3 = q_b2.get(3, [])[:min(32, len(q_b2.get(3, [])))]
    res_b3 = {}
    for aname, fn in (
        ('uniform_bidir_pohl_all26', lambda a, b: search_bidirectional_bfs(mod_b3, a, b, 3, 'pohl')),
        ('cost_ordered_bidir_all26', lambda a, b: search_bidir_cost_ordered(mod_b3, a, b, 3)),
    ):
        recs = []
        dense_used = 0
        for a, b, _ in q_b3:
            path, st = fn(a, b)
            if path and any(r >= 20 for r, _ in path):
                dense_used += 1
            recs.append({'a': a, 'b': b, 'path': path, 'stats': st})
        s = summarize_search_runs(recs, Rn08)
        s['uses_dense_rel_rate'] = dense_used / max(len(recs), 1)
        res_b3[aname] = s

    # --- B4: f=0.05 51-row search safety (conflict-search regression test!)
    # Queries: genuine perm-reachable pairs (from rels 0,1,2,3,12,17) at depths 2, 3, 4;
    # Search space: ALL 20 sparse relations (rels 0..19, 40 directed ops) at f=0.05!
    perm_sparse_rels = [0, 1, 2, 3, 12, 17]
    gt_b4_perm, _ = _make_banks(pack05, perm_sparse_rels)
    q_b4 = sample_shortest_path_queries(gt_b4_perm, (2, 3, 4), N_QUERIES_B, SEED * 100 + 24)
    _, mod_b4_ungated = _make_banks(pack05, list(range(20)))
    trusted_sparse = [r for r in range(20) if trust05[r]]
    _, mod_b4_rel_gated = _make_banks(pack05, trusted_sparse)
    # Per-row IoU gated bank (fwd & bwd candidate IoU)
    ciou_f = DC.row_iou_3d(pack05['v3m_fwd']['b2_l0'], pack05['v3m_fwd']['b2_l1']).numpy()
    ciou_b = DC.row_iou_3d(pack05['v3m_bwd']['b2_l0'], pack05['v3m_bwd']['b2_l1']).numpy()
    gmask_05 = (pack05['w'][:, 1] < 0.5).numpy()
    _, mod_b4_row_gated = _make_banks(pack05, list(range(20)),
                                      row_iou={+1: ciou_f, -1: ciou_b}, row_gate_rel=gmask_05)
    res_b4 = {'trusted_sparse_rels': trusted_sparse, 'by_depth': {}}
    for d, qs in q_b4.items():
        if not qs:
            continue
        res_b4['by_depth'][str(d)] = {}
        for aname, fn in (
            ('oracle_perm_pohl', lambda a, b, dd: search_bidirectional_bfs(gt_b4_perm, a, b, dd, 'pohl')),
            ('ungated_forward_bfs', lambda a, b, dd: search_forward_bfs(mod_b4_ungated, a, b, dd)),
            ('ungated_bidir_pohl', lambda a, b, dd: search_bidirectional_bfs(mod_b4_ungated, a, b, dd, 'pohl')),
            ('per_row_iou_bidir_pohl', lambda a, b, dd: search_bidirectional_bfs(mod_b4_row_gated, a, b, dd, 'pohl')),
            ('rel_gated_forward_bfs', lambda a, b, dd: search_forward_bfs(mod_b4_rel_gated, a, b, dd)),
            ('rel_gated_bidir_pohl', lambda a, b, dd: search_bidirectional_bfs(mod_b4_rel_gated, a, b, dd, 'pohl')),
        ):
            recs = []
            for a, b, td in qs:
                path, st = fn(a, b, td)
                recs.append({'a': a, 'b': b, 'path': path, 'stats': st})
            res_b4['by_depth'][str(d)][aname] = summarize_search_runs(recs, Rn05)

    # --- B5: Unreachable-pair negative control (pairs at true distance >= 5 in perm-maps bank searched with budget 3)
    rng_u = np.random.default_rng(SEED * 100 + 25)
    unreach_qs = []
    # Use distance 5 pairs from q_b2 (guaranteed unreachable within budget 3) + different-component pairs on rel 0
    for a, b, _ in q_b2.get(5, [])[:min(32, len(q_b2.get(5, [])))]:
        unreach_qs.append((a, b))
    res_b5 = {}
    for aname, fn in (
        ('forward_bfs_d3', lambda a, b: search_forward_bfs(mod_b2, a, b, 3)),
        ('bidir_pohl_d3', lambda a, b: search_bidirectional_bfs(mod_b2, a, b, 3, 'pohl')),
    ):
        recs = []
        for a, b in unreach_qs:
            path, st = fn(a, b)
            recs.append({'a': a, 'b': b, 'path': path, 'stats': st})
        res_b5[aname] = summarize_search_runs(recs, Rn08)

    # --- Live CompiledView + B2-inter bidirectional search timing microbenchmark (zero precomputed adjacency!)
    live_qs = q_b2.get(4, q_b2.get(3, []))[:8]
    live_ops = [(r, d) for r in (0, 1, 2, 3) for d in (+1, -1)]

    def _live_bidir_query(a, b, max_d):
        pf = {a: None}; pb = {b: None}; ff = [a]; fb = [b]; df = 0; db = 0; chks = 0
        while ff and fb and (df + db) < max_d:
            if len(ff) <= len(fb):
                df += 1; nxt = []
                for r, d in live_ops:
                    cv = pack08['cv_fwd'] if d == +1 else pack08['cv_bwd']
                    res, c = live_views3_hop(cv, pack08['w'], r, ff)
                    chks += c
                    for u, nbrs in res.items():
                        for v in nbrs:
                            if v not in pf:
                                pf[v] = (u, (r, d))
                                if v in pb:
                                    return reconstruct_path(pf, pb, v), chks
                                nxt.append(v)
                ff = nxt
            else:
                db += 1; nxt = []
                for r, d in live_ops:
                    cv = pack08['cv_fwd'] if d == +1 else pack08['cv_bwd']
                    res, c = live_views3_hop(cv, pack08['w'], r, fb)
                    chks += c
                    for u, nbrs in res.items():
                        for v in nbrs:
                            if v not in pb:
                                pb[v] = (u, (r, d))
                                if v in pf:
                                    return reconstruct_path(pf, pb, v), chks
                                nxt.append(v)
                fb = nxt
        return None, chks

    # Sanity check: live execution matches precomputed validity on all live_qs
    live_valid = 0
    live_chks = []
    for a, b, td in live_qs:
        p_live, c_live = _live_bidir_query(a, b, td)
        assert verify_path_on_gt(Rn08, a, b, p_live), f'Live bidir failed on ({a},{b},d={td})'
        live_valid += 1
        live_chks.append(c_live)

    # Warmed-up repeated live timing (1 warmup + 3 repeats)
    repeats = 2 if SMOKE else 5
    rep_ms = []
    for rep in range(repeats + 1):
        ts = time.perf_counter()
        for a, b, td in live_qs:
            _live_bidir_query(a, b, td)
        el = (time.perf_counter() - ts) * 1000.0 / max(len(live_qs), 1)
        if rep > 0:
            rep_ms.append(el)

    live_bench_sci = {
        'n_queries': len(live_qs),
        'depth': live_qs[0][2] if live_qs else None,
        'valid_count': live_valid,
        'mean_pair_checks': float(np.mean(live_chks)) if live_chks else None,
    }
    live_bench_rt = {
        **live_bench_sci,
        'repeats': repeats,
        'median_ms_per_query': float(np.median(rep_ms)) if rep_ms else None,
        'min_ms_per_query': float(min(rep_ms)) if rep_ms else None,
        'max_ms_per_query': float(max(rep_ms)) if rep_ms else None,
    }

    return {
        'B1_f08_wide_sparse': res_b1,
        'B2_f08_narrow_perm_scaling': res_b2,
        'B3_f08_mixed_sparse_dense': res_b3,
        'B4_f05_search_safety': res_b4,
        'B5_f08_unreachable_control': res_b5,
        'live_b2_inter_sanity': live_bench_sci,
    }, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
        'live_b2_inter_benchmark': live_bench_rt}


# ---------------------------------------------------------------- Part C: combinator program induction

def compute_closure_matrix(adj_2d):
    """Exact monotone fixed-point closure R* (S_{t+1} = S_t U Hop_r(S_t)) for a single relation (N, N) bool."""
    nbrs = [np.flatnonzero(adj_2d[u]).tolist() for u in range(N)]
    out = np.zeros((N, N), dtype=bool)
    for s in range(N):
        vis = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        out[s, list(vis)] = True
    return out


class CombinatorEnv:
    """Evaluates Tarski Relation Algebra combinator expressions on a primitive matrix bank (R, N, N) bool."""

    def __init__(self, adj_fwd_np, adj_bwd_np, active_rels):
        self.adj_fwd = adj_fwd_np
        self.adj_bwd = adj_bwd_np
        self.active_rels = list(active_rels)
        # Build atomic operator table: id, (r, +1), (r, -1), and non-trivial closures ('star', r)
        self.atoms = []  # list of (expr_tuple, size, adj_2d, mean_deg)
        eye = np.eye(N, dtype=bool)
        self.atoms.append((('id',), 1, eye, 1.0))
        self.atom_map = {('id',): eye}
        self.sparse_dir_atoms = []  # directed atoms with mean_deg <= 4.0 (for fast 2/3-hop composition)
        self.all_dir_atoms = []
        for r in self.active_rels:
            mf = adj_fwd_np[r]
            mb = adj_bwd_np[r]
            df = float(mf.sum() / N)
            db = float(mb.sum() / N)
            ef = ('rel', r, +1)
            eb = ('rel', r, -1)
            self.atoms.append((ef, 1, mf, df))
            self.atom_map[ef] = mf
            self.all_dir_atoms.append((ef, mf, df))
            if df <= 4.0:
                self.sparse_dir_atoms.append((ef, mf, df))
            # Include converse as size-2 expression (or size-1 primitive; keep size=1 for symmetry with forward)
            if not np.array_equal(mb, mf):
                self.atoms.append((eb, 1, mb, db))
                self.atom_map[eb] = mb
                self.all_dir_atoms.append((eb, mb, db))
                if db <= 4.0:
                    self.sparse_dir_atoms.append((eb, mb, db))
            # Non-trivial monotone closure R_r* (only for sparse relations with mean_deg <= 2.5 to avoid full-graph)
            if df <= 2.5 and df > 0.0:
                cl = compute_closure_matrix(mf)
                dcl = float(cl.sum() / N)
                if dcl < 0.95 * N and not np.array_equal(cl, mf) and not np.array_equal(cl, eye):
                    ec = ('star', r)
                    self.atoms.append((ec, 2, cl, dcl))
                    self.atom_map[ec] = cl

    def eval_rows(self, expr, src_idx):
        """Evaluates a combinator expression AST on source rows src_idx -> (len(src_idx), N) bool."""
        kind = expr[0]
        if kind in ('id', 'rel', 'star'):
            return self.atom_map[expr][src_idx]
        if kind == 'inter':
            return self.eval_rows(expr[1], src_idx) & self.eval_rows(expr[2], src_idx)
        if kind == 'union':
            return self.eval_rows(expr[1], src_idx) | self.eval_rows(expr[2], src_idx)
        if kind == 'diff':
            return self.eval_rows(expr[1], src_idx) & (~self.eval_rows(expr[2], src_idx))
        if kind == 'comp':
            # expr = ('comp', e1, e2, ...)
            cur = self.eval_rows(expr[1], src_idx)  # (S, N)
            for nxt_e in expr[2:]:
                M = self.atom_map[nxt_e]  # (N, N)
                # Boolean matrix product cur @ M
                nxt = np.zeros_like(cur)
                for si in range(len(src_idx)):
                    cols = np.flatnonzero(cur[si])
                    if len(cols):
                        nxt[si] = M[cols].any(axis=0)
                cur = nxt
            return cur
        raise ValueError(f'Unknown expr kind: {kind}')

    def expr_size(self, expr):
        kind = expr[0]
        if kind in ('id', 'rel'):
            return 1
        if kind == 'star':
            return 2
        if kind in ('inter', 'union', 'diff'):
            return 1 + self.expr_size(expr[1]) + self.expr_size(expr[2])
        if kind == 'comp':
            return len(expr) - 1 + (len(expr) - 2)  # atoms + composition ops
        return 10


def rows_f1_exact(pred_rows, target_rows):
    tp = int((pred_rows & target_rows).sum())
    fp = int((pred_rows & ~target_rows).sum())
    fn = int((~pred_rows & target_rows).sum())
    f1 = 1.0 if (2 * tp + fp + fn) == 0 else 2.0 * tp / (2 * tp + fp + fn)
    ex = float((pred_rows == target_rows).all(axis=1).mean())
    return float(f1), ex


def synthesize_from_told_rows(env, src_idx, target_rows, method='mitm_oe', noise_tol=False):
    """Induces a combinator expression from m told rows (src_idx, target_rows: (m, N) bool).
    Returns (best_expr_or_None, stats_dict)."""
    m = len(src_idx)
    cands_scored = 0

    # Pre-evaluate all atoms on src_idx and deduplicate by observational equivalence (OE)
    oe_atoms = []  # (expr, size, rows_mN, mean_deg)
    seen_sigs = set()
    for expr, sz, mat, deg in env.atoms:
        rows = mat[src_idx]
        cands_scored += 1
        sig = rows.tobytes()
        if method == 'mitm_oe':
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
        oe_atoms.append((expr, sz, rows, deg))

    # Helper to score candidate rows against target_rows
    best = None  # tuple (key, expr) where smaller key is better

    def _consider(expr, rows):
        nonlocal best
        f1, ex = rows_f1_exact(rows, target_rows)
        sz = env.expr_size(expr)
        ok = (ex == 1.0) if not noise_tol else (f1 >= NOISE_TOL_F1)
        if not ok:
            return
        # Prefer exact match, then higher F1, then smaller AST size, then canonical string
        key = (0 if ex == 1.0 else 1, -round(f1, 6), sz, str(expr))
        if best is None or key < best[0]:
            best = (key, expr)

    # 1. Single atoms (id, R, R^-1, R*)
    for expr, sz, rows, _ in oe_atoms:
        _consider(expr, rows)
    if method == 'single_primitive':
        # Single-primitive baseline: ONLY allow raw ('rel', r, +1/-1) without combinators or closures
        best_sp = None
        for expr, sz, rows, _ in oe_atoms:
            if expr[0] != 'rel':
                continue
            f1, ex = rows_f1_exact(rows, target_rows)
            ok = (ex == 1.0) if not noise_tol else (f1 >= NOISE_TOL_F1)
            if ok:
                key = (0 if ex == 1.0 else 1, -round(f1, 6), str(expr))
                if best_sp is None or key < best_sp[0]:
                    best_sp = (key, expr)
        return (best_sp[1] if best_sp else None), {'candidates_scored': cands_scored}

    # Short-circuit if exact size-1/2 atom already matches
    if best is not None and best[0][0] == 0:
        return best[1], {'candidates_scored': cands_scored}

    # Row-level algebraic compatibility filters (exact or noise-tolerant)
    min_match_rows = m if not noise_tol else max(1, math.ceil(0.8 * m))
    nonempty_rows = target_rows.any(axis=1)
    # Build superset, subset, disjoint lists over OE atoms
    supersets = []
    subsets = []
    disjoints = []
    for item in oe_atoms:
        expr, sz, rows, deg = item
        if expr[0] == 'id':
            continue
        if method == 'naive_enum':
            supersets.append(item); subsets.append(item); disjoints.append(item)
        else:
            # Superset: target_rows[i] <= rows[i] on >= min_match_rows
            sup_ok = int((~(target_rows & ~rows).any(axis=1)).sum()) >= min_match_rows
            sub_ok = int((~(rows & ~target_rows).any(axis=1)).sum()) >= min_match_rows
            disj_ok = int((~(rows & target_rows).any(axis=1)).sum()) >= min_match_rows
            if sup_ok:
                supersets.append(item)
            if sub_ok:
                subsets.append(item)
            if disj_ok:
                disjoints.append(item)

    # 2. Binary Boolean combinators: inter, union, diff
    # Intersection: A cap B (both supersets)
    for i in range(len(supersets)):
        e1, _, r1, _ = supersets[i]
        for j in range(i + 1, len(supersets)):
            e2, _, r2, _ = supersets[j]
            cands_scored += 1
            _consider(('inter', e1, e2), r1 & r2)

    # Union: A cup B (both subsets)
    for i in range(len(subsets)):
        e1, _, r1, _ = subsets[i]
        for j in range(i + 1, len(subsets)):
            e2, _, r2, _ = subsets[j]
            cands_scored += 1
            _consider(('union', e1, e2), r1 | r2)

    # Relative complement / difference: A \ B (A superset, B disjoint)
    for e1, _, r1, _ in supersets:
        for e2, _, r2, _ in disjoints:
            if e1 == e2:
                continue
            cands_scored += 1
            _consider(('diff', e1, e2), r1 & (~r2))

    if best is not None and best[0][0] == 0 and best[0][2] <= 3:
        return best[1], {'candidates_scored': cands_scored}

    # 3. 2-hop compositions: A ; B over sparse directed primitives
    # Use meet-in-the-middle pruning on anchor example(s) for mitm_oe
    dir_atoms = env.sparse_dir_atoms
    # Anchor example: pick first source row with non-empty target
    anchors = []
    for i in range(m):
        ts = np.flatnonzero(target_rows[i])
        if len(ts) > 0:
            anchors.append((i, int(src_idx[i]), int(ts[0])))
    if anchors and dir_atoms:
        # Precompute 1-step forward on all src_idx for every sparse dir atom
        fwd1 = {e: mat[src_idx] for e, mat, _ in dir_atoms}
        if method == 'naive_enum':
            for e1, m1, _ in dir_atoms:
                r1 = fwd1[e1]
                for e2, m2, _ in dir_atoms:
                    cands_scored += 1
                    comp = np.zeros_like(target_rows)
                    for si in range(m):
                        cols = np.flatnonzero(r1[si])
                        if len(cols):
                            comp[si] = m2[cols].any(axis=0)
                    _consider(('comp', e1, e2), comp)
        else:
            # MITM 2-hop: index backward images B_1(e2) from anchor target b_k
            # For noise_tol, require MITM hit on at least 1 of first 2 anchors
            use_anchors = anchors[:2] if noise_tol else anchors[:1]
            cand_pairs = set()
            for ai, a0, b0 in use_anchors:
                # Backward image of b0 under e2 = ('rel', r, d): nodes u s.t. b0 in e2(u) <=> u in inv(e2)(b0)
                node_to_e2 = {}
                for e2, m2, _ in dir_atoms:
                    r2, d2 = e2[1], e2[2]
                    inv_row = env.adj_bwd[r2][b0] if d2 == +1 else env.adj_fwd[r2][b0]
                    for u in np.flatnonzero(inv_row):
                        node_to_e2.setdefault(int(u), []).append(e2)
                for e1, _, _ in dir_atoms:
                    for u in np.flatnonzero(fwd1[e1][ai]):
                        for e2 in node_to_e2.get(int(u), ()):
                            cand_pairs.add((e1, e2))
            for e1, e2 in sorted(cand_pairs):
                cands_scored += 1
                r1 = fwd1[e1]
                m2 = env.atom_map[e2]
                comp = np.zeros_like(target_rows)
                for si in range(m):
                    cols = np.flatnonzero(r1[si])
                    if len(cols):
                        comp[si] = m2[cols].any(axis=0)
                _consider(('comp', e1, e2), comp)

        if best is not None and best[0][0] == 0:
            return best[1], {'candidates_scored': cands_scored}

        # 4. 3-hop compositions: A ; B ; C via MITM (2-step forward from a0 intersected with 1-step backward from b0)
        # Skip naive 3-hop brute force (40^3 = 64,000 full row-set evaluations) and only run MITM for 3-hop
        if method == 'mitm_oe':
            # Restrict 3-hop to map-like sparse atoms (mean_deg <= 1.5 at f=0.8 or <= 2.5 at f=0.05) to keep fast
            map_atoms = [(e, mat, deg) for e, mat, deg in dir_atoms if deg <= 2.5]
            use_anchors = anchors[:2] if noise_tol else anchors[:1]
            cand_triples = set()
            for ai, a0, b0 in use_anchors:
                node_to_e3 = {}
                for e3, _, _ in map_atoms:
                    r3, d3 = e3[1], e3[2]
                    inv_row = env.adj_bwd[r3][b0] if d3 == +1 else env.adj_fwd[r3][b0]
                    for u in np.flatnonzero(inv_row):
                        node_to_e3.setdefault(int(u), []).append(e3)
                # 1-step then 2-step forward from a0 ONLY (single source node!)
                for e1, m1, _ in map_atoms:
                    s1 = np.flatnonzero(m1[a0])
                    if len(s1) == 0:
                        continue
                    for e2, m2, _ in map_atoms:
                        s2 = np.flatnonzero(m2[s1].any(axis=0))
                        for u in s2:
                            for e3 in node_to_e3.get(int(u), ()):
                                cand_triples.add((e1, e2, e3))
            # Filter candidate triples on second anchor (if available) before full m-row evaluation
            if len(anchors) >= 2 and not noise_tol:
                _, a1, b1 = anchors[1]
                filtered = []
                for e1, e2, e3 in sorted(cand_triples):
                    m1, m2, m3 = env.atom_map[e1], env.atom_map[e2], env.atom_map[e3]
                    s1 = np.flatnonzero(m1[a1])
                    if len(s1) == 0:
                        continue
                    s2 = np.flatnonzero(m2[s1].any(axis=0))
                    if len(s2) == 0:
                        continue
                    if m3[s2, b1].any():
                        filtered.append((e1, e2, e3))
                cand_triples = filtered
            else:
                cand_triples = sorted(cand_triples)
            for e1, e2, e3 in cand_triples:
                cands_scored += 1
                comp = env.eval_rows(('comp', e1, e2, e3), src_idx)
                _consider(('comp', e1, e2, e3), comp)

    return (best[1] if best else None), {'candidates_scored': cands_scored}


def synthesize_from_pos_pairs(env, pairs, max_mean_deg=64.0):
    """Positive-only open-world pair synthesizer using AMIE/MDL size-principle scoring:
       cost(P; pairs) = sum_i log2(|P(a_i)|) + 0.5 * size(P),
    subject to b_i in P(a_i) for all (a_i, b_i) and mean predicted image size <= max_mean_deg."""
    m = len(pairs)
    a_arr = np.array([a for a, _ in pairs], dtype=np.int64)
    b_arr = np.array([b for _, b in pairs], dtype=np.int64)
    cands_scored = 0
    best = None  # (cost, expr)

    def _consider_pairs(expr, rows_mN):
        nonlocal best
        # Must cover all m positive pairs
        if not all(bool(rows_mN[i, b_arr[i]]) for i in range(m)):
            return
        degs = rows_mN.sum(axis=1)
        if float(degs.mean()) > max_mean_deg:
            return
        # Exact MDL log-likelihood of drawing b_i uniformly from P(a_i) + program length penalty
        nll = float(np.sum(np.log2(np.maximum(degs, 1))))
        sz = env.expr_size(expr)
        cost = nll + 0.5 * sz
        key = (round(cost, 6), sz, str(expr))
        if best is None or key < best[0]:
            best = (key, expr)

    # 1. Single atoms covering all pairs
    covering_atoms = []
    seen = set()
    for expr, sz, mat, deg in env.atoms:
        rows = mat[a_arr]
        cands_scored += 1
        sig = rows.tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        if all(bool(rows[i, b_arr[i]]) for i in range(m)):
            covering_atoms.append((expr, sz, rows, deg))
            _consider_pairs(expr, rows)

    # 2. Intersections of covering atoms (tightens image size!)
    for i in range(len(covering_atoms)):
        e1, _, r1, _ = covering_atoms[i]
        for j in range(i + 1, len(covering_atoms)):
            e2, _, r2, _ = covering_atoms[j]
            cands_scored += 1
            _consider_pairs(('inter', e1, e2), r1 & r2)

    # 3. 2-hop MITM compositions covering all pairs
    dir_atoms = env.sparse_dir_atoms
    if dir_atoms:
        a0, b0 = int(a_arr[0]), int(b_arr[0])
        node_to_e2 = {}
        for e2, _, _ in dir_atoms:
            r2, d2 = e2[1], e2[2]
            inv_row = env.adj_bwd[r2][b0] if d2 == +1 else env.adj_fwd[r2][b0]
            for u in np.flatnonzero(inv_row):
                node_to_e2.setdefault(int(u), []).append(e2)
        cand2 = set()
        for e1, m1, _ in dir_atoms:
            for u in np.flatnonzero(m1[a0]):
                for e2 in node_to_e2.get(int(u), ()):
                    cand2.add((e1, e2))
        for e1, e2 in sorted(cand2):
            cands_scored += 1
            comp = env.eval_rows(('comp', e1, e2), a_arr)
            _consider_pairs(('comp', e1, e2), comp)

        # 4. 3-hop MITM compositions (map-like sparse atoms)
        map_atoms = [(e, mat, deg) for e, mat, deg in dir_atoms if deg <= 2.5]
        node_to_e3 = {}
        for e3, _, _ in map_atoms:
            r3, d3 = e3[1], e3[2]
            inv_row = env.adj_bwd[r3][b0] if d3 == +1 else env.adj_fwd[r3][b0]
            for u in np.flatnonzero(inv_row):
                node_to_e3.setdefault(int(u), []).append(e3)
        cand3 = set()
        for e1, m1, _ in map_atoms:
            s1 = np.flatnonzero(m1[a0])
            if len(s1) == 0:
                continue
            for e2, m2, _ in map_atoms:
                s2 = np.flatnonzero(m2[s1].any(axis=0))
                for u in s2:
                    for e3 in node_to_e3.get(int(u), ()):
                        cand3.add((e1, e2, e3))
        # Filter on pair 1 before full evaluation
        if m >= 2:
            a1, b1 = int(a_arr[1]), int(b_arr[1])
            cand3 = [t for t in sorted(cand3)
                     if len(s1 := np.flatnonzero(env.atom_map[t[0]][a1])) > 0
                     and len(s2 := np.flatnonzero(env.atom_map[t[1]][s1].any(axis=0))) > 0
                     and bool(env.atom_map[t[2]][s2, b1].any())]
        for e1, e2, e3 in cand3:
            cands_scored += 1
            comp = env.eval_rows(('comp', e1, e2, e3), a_arr)
            _consider_pairs(('comp', e1, e2, e3), comp)

    return (best[1] if best else None), {'candidates_scored': cands_scored}


def build_target_suite(Rn, gt_env, regime='f08', seed=SEED):
    """Constructs unseen composite target relations across 7 combinator classes, verified strictly distinct
    from every single base primitive R_r and R_r^-1."""
    rng = np.random.default_rng(seed * 100 + (31 if regime == 'f08' else 32))
    base_mats = [Rn[r] for r in range(Rn.shape[0])] + [Rn[r].T for r in range(Rn.shape[0])]

    def _is_novel(mat):
        if mat.sum() == 0 or mat.sum() >= 0.98 * N * N:
            return False
        return not any(np.array_equal(mat, bm) for bm in base_mats)

    all_idx = np.arange(N)
    targets = []  # list of dict(cls, name, gt_expr_str, mat)

    def _add(cls, name, expr):
        mat = gt_env.eval_rows(expr, all_idx)
        if _is_novel(mat):
            targets.append({'cls': cls, 'name': name, 'gt_expr': str(expr), 'mat': mat})

    if regime == 'f08':
        comp2_specs = [
            ('p0_p1', ('comp', ('rel', 0, +1), ('rel', 1, +1))),
            ('p2_par4inv', ('comp', ('rel', 2, +1), ('rel', 4, -1))),
            ('par5_c8', ('comp', ('rel', 5, +1), ('rel', 8, +1))),
            ('c9inv_p3', ('comp', ('rel', 9, -1), ('rel', 3, +1))),
            ('p0_u12', ('comp', ('rel', 0, +1), ('rel', 12, +1))),
            ('par6_c10inv', ('comp', ('rel', 6, +1), ('rel', 10, -1))),
        ]
        comp3_specs = [
            ('p0_p1_p2', ('comp', ('rel', 0, +1), ('rel', 1, +1), ('rel', 2, +1))),
            ('p1_par4_c8', ('comp', ('rel', 1, +1), ('rel', 4, +1), ('rel', 8, +1))),
            ('c9_p2inv_par5', ('comp', ('rel', 9, +1), ('rel', 2, -1), ('rel', 5, +1))),
            ('par6_c10_p3', ('comp', ('rel', 6, +1), ('rel', 10, +1), ('rel', 3, +1))),
            ('p3inv_p0_c11', ('comp', ('rel', 3, -1), ('rel', 0, +1), ('rel', 11, +1))),
            ('c8inv_par7_p1', ('comp', ('rel', 8, -1), ('rel', 7, +1), ('rel', 1, +1))),
        ]
        inter_specs = [
            ('ball1_cap_class0', ('inter', ('rel', 22, +1), ('rel', 20, +1))),
            ('ball2_cap_class1', ('inter', ('rel', 23, +1), ('rel', 21, +1))),
            ('ball2_cap_ord0', ('inter', ('rel', 23, +1), ('rel', 24, +1))),
            ('class0_cap_class1', ('inter', ('rel', 20, +1), ('rel', 21, +1))),
            ('ord0_cap_ord1', ('inter', ('rel', 24, +1), ('rel', 25, +1))),
            ('ball1_cap_ord1', ('inter', ('rel', 22, +1), ('rel', 25, +1))),
        ]
        union_specs = [
            ('p0_cup_par4', ('union', ('rel', 0, +1), ('rel', 4, +1))),
            ('p1_cup_c8', ('union', ('rel', 1, +1), ('rel', 8, +1))),
            ('par5_cup_c9', ('union', ('rel', 5, +1), ('rel', 9, +1))),
            ('ball1_cup_p2', ('union', ('rel', 22, +1), ('rel', 2, +1))),
            ('class0_cup_class1', ('union', ('rel', 20, +1), ('rel', 21, +1))),
            ('p3_cup_p0inv', ('union', ('rel', 3, +1), ('rel', 0, -1))),
        ]
        diff_specs = [
            ('ball2_diff_ball1', ('diff', ('rel', 23, +1), ('rel', 22, +1))),
            ('ball2_diff_class0', ('diff', ('rel', 23, +1), ('rel', 20, +1))),
            ('ord0_diff_ord1', ('diff', ('rel', 24, +1), ('rel', 25, +1))),
            ('class0_diff_class1', ('diff', ('rel', 20, +1), ('rel', 21, +1))),
            ('ball2_diff_ord0', ('diff', ('rel', 23, +1), ('rel', 24, +1))),
            ('ball1_diff_class1', ('diff', ('rel', 22, +1), ('rel', 21, +1))),
        ]
        closure_specs = [
            ('star_p0', ('star', 0)), ('star_p1', ('star', 1)), ('star_p2', ('star', 2)),
            ('star_p3', ('star', 3)), ('star_c8', ('star', 8)), ('star_c9', ('star', 9)),
        ]
    else:  # f05: targets built from the 12 learned relations (perm 0..3,12,17; class 20..21; ball 22..23; order 24..25)
        comp2_specs = [
            ('p0_p1', ('comp', ('rel', 0, +1), ('rel', 1, +1))),
            ('p2_p3inv', ('comp', ('rel', 2, +1), ('rel', 3, -1))),
            ('p1inv_p0', ('comp', ('rel', 1, -1), ('rel', 0, +1))),
            ('p3_p2', ('comp', ('rel', 3, +1), ('rel', 2, +1))),
            ('p0_u12', ('comp', ('rel', 0, +1), ('rel', 12, +1))),
            ('p1_u17', ('comp', ('rel', 1, +1), ('rel', 17, +1))),
        ]
        comp3_specs = [
            ('p0_p1_p2', ('comp', ('rel', 0, +1), ('rel', 1, +1), ('rel', 2, +1))),
            ('p1_p2_p3', ('comp', ('rel', 1, +1), ('rel', 2, +1), ('rel', 3, +1))),
            ('p3inv_p0_p1', ('comp', ('rel', 3, -1), ('rel', 0, +1), ('rel', 1, +1))),
            ('p2_p0inv_p3', ('comp', ('rel', 2, +1), ('rel', 0, -1), ('rel', 3, +1))),
            ('p0_p3_p1inv', ('comp', ('rel', 0, +1), ('rel', 3, +1), ('rel', 1, -1))),
            ('p1inv_p3_p2', ('comp', ('rel', 1, -1), ('rel', 3, +1), ('rel', 2, +1))),
        ]
        inter_specs = [
            ('ball1_cap_class0', ('inter', ('rel', 22, +1), ('rel', 20, +1))),
            ('ball2_cap_class1', ('inter', ('rel', 23, +1), ('rel', 21, +1))),
            ('ball2_cap_ord0', ('inter', ('rel', 23, +1), ('rel', 24, +1))),
            ('class0_cap_class1', ('inter', ('rel', 20, +1), ('rel', 21, +1))),
            ('ord0_cap_ord1', ('inter', ('rel', 24, +1), ('rel', 25, +1))),
            ('ball1_cap_ord1', ('inter', ('rel', 22, +1), ('rel', 25, +1))),
        ]
        union_specs = [
            ('p0_cup_p1', ('union', ('rel', 0, +1), ('rel', 1, +1))),
            ('p2_cup_p3', ('union', ('rel', 2, +1), ('rel', 3, +1))),
            ('p0_cup_p2inv', ('union', ('rel', 0, +1), ('rel', 2, -1))),
            ('ball1_cup_p2', ('union', ('rel', 22, +1), ('rel', 2, +1))),
            ('class0_cup_class1', ('union', ('rel', 20, +1), ('rel', 21, +1))),
            ('p3_cup_p1inv', ('union', ('rel', 3, +1), ('rel', 1, -1))),
        ]
        diff_specs = [
            ('ball2_diff_ball1', ('diff', ('rel', 23, +1), ('rel', 22, +1))),
            ('ball2_diff_class0', ('diff', ('rel', 23, +1), ('rel', 20, +1))),
            ('ord0_diff_ord1', ('diff', ('rel', 24, +1), ('rel', 25, +1))),
            ('class0_diff_class1', ('diff', ('rel', 20, +1), ('rel', 21, +1))),
            ('ball2_diff_ord0', ('diff', ('rel', 23, +1), ('rel', 24, +1))),
            ('ball1_diff_class1', ('diff', ('rel', 22, +1), ('rel', 21, +1))),
        ]
        closure_specs = [('star_p0', ('star', 0)), ('star_p1', ('star', 1)),
                         ('star_p2', ('star', 2)), ('star_p3', ('star', 3))]

    for cls, specs in (
        ('comp2', comp2_specs), ('comp3', comp3_specs), ('inter', inter_specs),
        ('union', union_specs), ('diff', diff_specs), ('closure', closure_specs),
    ):
        for name, expr in specs[:N_TARGETS_PER_CLASS]:
            _add(cls, name, expr)

    # Unrepresentable negative controls: random unseen bijective permutations + random sparse 4-regular graphs
    for k in range(N_TARGETS_PER_CLASS):
        mat = np.zeros((N, N), dtype=bool)
        if k % 2 == 0:
            perm = rng.permutation(N)
            mat[np.arange(N), perm] = True
            nm = f'rand_perm_{k}'
        else:
            for u in range(N):
                mat[u, rng.choice(N, 4, replace=False)] = True
            nm = f'rand_4reg_{k}'
        targets.append({'cls': 'unrep', 'name': nm, 'gt_expr': 'UNREPRESENTABLE', 'mat': mat})
    return targets


def eval_part_c_regime(pack, active_rels, regime, noise_tol, seed_offset, run_naive=False, run_pairs=True):
    Rn = pack['Rn']
    nr = Rn.shape[0]
    gt_env = CombinatorEnv(Rn, Rn.transpose(0, 2, 1), list(range(nr)) if regime == 'f08' else active_rels)
    mod_env = CombinatorEnv(pack['pred_fwd'].numpy(), pack['pred_bwd'].numpy(), active_rels)
    targets = build_target_suite(Rn, gt_env, regime=regime, seed=SEED)

    rng = np.random.default_rng(SEED * 100 + seed_offset)
    # Fixed held-out test sources and training source pools per target
    target_splits = []
    for t in targets:
        perm = rng.permutation(N)
        train_pool = perm[:max(M_ROWS_LIST) + 20]
        test_idx = np.sort(perm[max(M_ROWS_LIST) + 20:max(M_ROWS_LIST) + 20 + N_HELD_OUT_C])
        target_splits.append((train_pool, test_idx))

    # 1. Told-row interface across m in M_ROWS_LIST
    methods = ['mitm_oe', 'single_primitive', 'oracle_mitm_oe']
    if run_naive:
        methods.append('naive_enum')
    told_results = {meth: {} for meth in methods}
    told_timings = {meth: {} for meth in methods}

    for meth in methods:
        env = gt_env if meth == 'oracle_mitm_oe' else mod_env
        synth_meth = 'mitm_oe' if meth == 'oracle_mitm_oe' else meth
        use_ntol = False if meth == 'oracle_mitm_oe' else noise_tol
        for m in M_ROWS_LIST:
            by_cls = {}
            for t, (train_pool, test_idx) in zip(targets, target_splits):
                # Pick m sources with non-empty ground-truth rows where possible
                nonempty = [int(u) for u in train_pool if t['mat'][u].any()]
                src = np.array(nonempty[:m] if len(nonempty) >= m else train_pool[:m], dtype=np.int64)
                t0 = time.perf_counter()
                expr, st = synthesize_from_told_rows(env, src, t['mat'][src], method=synth_meth, noise_tol=use_ntol)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if expr is None:
                    abstained = True
                    ho_f1 = 0.0
                    ho_ex = 0.0
                else:
                    abstained = False
                    pred_ho = env.eval_rows(expr, test_idx)
                    ho_f1, ho_ex = rows_f1_exact(pred_ho, t['mat'][test_idx])
                by_cls.setdefault(t['cls'], []).append({
                    'abstained': abstained, 'ho_f1': ho_f1, 'ho_exact': ho_ex,
                    'cands': st['candidates_scored'], 'ms': dt_ms,
                })
            # Aggregate per class and macro (over representable classes); keep timing separate
            cls_agg = {}
            cls_ms = {}
            rep_f1, rep_ex, rep_abs, rep_cands, rep_ms = [], [], [], [], []
            for cls, recs in by_cls.items():
                agg = {
                    'n': len(recs),
                    'abstain_rate': float(np.mean([r['abstained'] for r in recs])),
                    'held_out_f1': float(np.mean([r['ho_f1'] for r in recs])),
                    'held_out_exact': float(np.mean([r['ho_exact'] for r in recs])),
                    'mean_candidates_scored': float(np.mean([r['cands'] for r in recs])),
                }
                cls_agg[cls] = agg
                cls_ms[cls] = float(np.mean([r['ms'] for r in recs]))
                if cls != 'unrep':
                    rep_f1.append(agg['held_out_f1'])
                    rep_ex.append(agg['held_out_exact'])
                    rep_abs.append(agg['abstain_rate'])
                    rep_cands.append(agg['mean_candidates_scored'])
                    rep_ms.append(cls_ms[cls])
            told_results[meth][str(m)] = {
                'by_class': cls_agg,
                'macro_representable': {
                    'held_out_f1': float(np.mean(rep_f1)),
                    'held_out_exact': float(np.mean(rep_ex)),
                    'abstain_rate': float(np.mean(rep_abs)),
                    'mean_candidates_scored': float(np.mean(rep_cands)),
                },
                'unrep_false_accept_rate': 1.0 - cls_agg['unrep']['abstain_rate'],
            }
            told_timings[meth][str(m)] = {'by_class_mean_ms': cls_ms, 'macro_mean_ms': float(np.mean(rep_ms))}

    # 2. Positive-only pair interface (MDL size-principle) for sparse/specific targets (comp2, comp3, inter, unrep)
    pair_results = None
    pair_timings = None
    if run_pairs:
        pair_classes = {'comp2', 'comp3', 'inter', 'unrep'}
        pair_results = {}
        pair_timings = {}
        for meth, env in (('mitm_mdl', mod_env), ('oracle_mdl', gt_env)):
            pair_results[meth] = {}
            pair_timings[meth] = {}
            for m in M_PAIRS_LIST:
                by_cls = {}
                for t, (train_pool, test_idx) in zip(targets, target_splits):
                    if t['cls'] not in pair_classes:
                        continue
                    # Only include inter targets with mean_deg <= 64 for the sparse positive-only MDL regime
                    if t['cls'] == 'inter' and float(t['mat'].sum() / N) > 64.0:
                        continue
                    pairs = []
                    for u in train_pool:
                        ys = np.flatnonzero(t['mat'][u])
                        if len(ys) > 0:
                            pairs.append((int(u), int(rng.choice(ys))))
                        if len(pairs) >= m:
                            break
                    t0 = time.perf_counter()
                    expr, st = synthesize_from_pos_pairs(env, pairs, max_mean_deg=64.0)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if expr is None:
                        abstained, ho_f1, ho_ex = True, 0.0, 0.0
                    else:
                        abstained = False
                        pred_ho = env.eval_rows(expr, test_idx)
                        ho_f1, ho_ex = rows_f1_exact(pred_ho, t['mat'][test_idx])
                    by_cls.setdefault(t['cls'], []).append({
                        'abstained': abstained, 'ho_f1': ho_f1, 'ho_exact': ho_ex,
                        'cands': st['candidates_scored'], 'ms': dt_ms,
                    })
                cls_agg = {}
                cls_ms = {}
                rep_f1, rep_ex = [], []
                for cls, recs in by_cls.items():
                    agg = {
                        'n': len(recs),
                        'abstain_rate': float(np.mean([r['abstained'] for r in recs])),
                        'held_out_f1': float(np.mean([r['ho_f1'] for r in recs])),
                        'held_out_exact': float(np.mean([r['ho_exact'] for r in recs])),
                        'mean_candidates_scored': float(np.mean([r['cands'] for r in recs])),
                    }
                    cls_agg[cls] = agg
                    cls_ms[cls] = float(np.mean([r['ms'] for r in recs]))
                    if cls != 'unrep':
                        rep_f1.append(agg['held_out_f1']); rep_ex.append(agg['held_out_exact'])
                pair_results[meth][str(m)] = {
                    'by_class': cls_agg,
                    'macro_representable': {
                        'held_out_f1': float(np.mean(rep_f1)) if rep_f1 else None,
                        'held_out_exact': float(np.mean(rep_ex)) if rep_ex else None,
                    },
                    'unrep_false_accept_rate': 1.0 - cls_agg['unrep']['abstain_rate'],
                }
                pair_timings[meth][str(m)] = {'by_class_mean_ms': cls_ms}

    return ({'n_targets': len(targets), 'active_rels': active_rels,
             'told_row_interface': told_results, 'pos_pair_mdl_interface': pair_results},
            {'told_row_timings_ms': told_timings, 'pos_pair_timings_ms': pair_timings})


def eval_part_c(pack05, pack08, trust05):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack08['R'].shape[0]
    trusted_05 = [r for r in range(nr) if trust05[r]]
    r8, t8 = eval_part_c_regime(
        pack08, list(range(nr)), regime='f08', noise_tol=False, seed_offset=31, run_naive=True, run_pairs=True)
    r5u, t5u = eval_part_c_regime(
        pack05, list(range(nr)), regime='f05', noise_tol=True, seed_offset=32, run_naive=False, run_pairs=False)
    r5g, t5g = eval_part_c_regime(
        pack05, trusted_05, regime='f05', noise_tol=True, seed_offset=32, run_naive=False, run_pairs=True)
    res = {'f08_all26_exact': r8, 'f05_ungated_all26_ntol': r5u, 'f05_rel_gated_ntol': r5g}
    rt = {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
          'regimes': {'f08_all26_exact': t8, 'f05_ungated_all26_ntol': t5u, 'f05_rel_gated_ntol': t5g}}
    return res, rt


# ---------------------------------------------------------------- main

def main():
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    git_meta = git_info()
    print(f'[{NAME}] seed={SEED} smoke={SMOKE} torch={torch.__version__} threads={torch.get_num_threads()}', flush=True)

    pack05 = load_views3_pilot('0.05', SEED)
    pack08 = load_views3_pilot('0.8', SEED)
    print(f'Loaded views3 checkpoints in {pack05["load_wall_seconds"] + pack08["load_wall_seconds"]:.2f}s '
          f'(B2 misses: f05={pack05["sanity"]["miss_fwd"]}/{pack05["sanity"]["miss_bwd"]}, '
          f'f08={pack08["sanity"]["miss_fwd"]}/{pack08["sanity"]["miss_bwd"]})', flush=True)

    part_a, rt_a = eval_part_a(pack05, pack08)
    print(f'Part A done in {rt_a["wall_seconds"]:.2f}s | '
          f'p_iou_top2 AUROC={part_a["separation_f05"]["p_iou_top2"]["auroc"]:.3f} '
          f'gap={part_a["separation_f05"]["p_iou_top2"]["gap"]:+.3f} | '
          f'R3 rel-gated FP red={part_a["reading3_summary"]["rel_piou_top2_full"]["mixed_fp_reduction_mean"]*100:.1f}% '
          f'perm ret={part_a["reading3_summary"]["rel_piou_top2_full"]["perm_retention_mean"]*100:.1f}%', flush=True)

    part_b, rt_b = eval_part_b(pack05, pack08, part_a['trust_mask_05_full'])
    b2_4 = part_b['B2_f08_narrow_perm_scaling'].get('4', {})
    b4_3 = part_b['B4_f05_search_safety']['by_depth'].get('3', {})
    print(f'Part B done in {rt_b["wall_seconds"]:.2f}s | '
          f'B2 d4 checks fwd={b2_4.get("forward_bfs", {}).get("mean_pair_checks", 0):.1f} '
          f'pohl={b2_4.get("bidir_pohl", {}).get("mean_pair_checks", 0):.1f} | '
          f'B4 d3 false-proof ungated={b4_3.get("ungated_bidir_pohl", {}).get("false_proof_rate", 0):.3f} '
          f'rel-gated={b4_3.get("rel_gated_bidir_pohl", {}).get("false_proof_rate", 0):.3f}', flush=True)

    part_c, rt_c = eval_part_c(pack05, pack08, part_a['trust_mask_05_full'])
    c8_5 = part_c['f08_all26_exact']['told_row_interface']['mitm_oe'].get('5', {})
    c5g_5 = part_c['f05_rel_gated_ntol']['told_row_interface']['mitm_oe'].get('5', {})
    print(f'Part C done in {rt_c["wall_seconds"]:.2f}s | '
          f'f08 m=5 macro F1={c8_5.get("macro_representable", {}).get("held_out_f1", 0):.3f} '
          f'unrep FA={c8_5.get("unrep_false_accept_rate", 0):.3f} | '
          f'f05 gated m=5 macro F1={c5g_5.get("macro_representable", {}).get("held_out_f1", 0):.3f} '
          f'unrep FA={c5g_5.get("unrep_false_accept_rate", 0):.3f}', flush=True)

    sci = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE,
        'dimensions': {'N': N, 'R': int(pack08['R'].shape[0]), 'K': K, 'H': H, 'D': D, 'V': 3},
        'checkpoints': {
            'f0.05': {'file': pack05['ck_file'], 'sha256': pack05['ck_sha'], 'bytes': pack05['ck_bytes'],
                      'sanity': pack05['sanity'], 'base_sha256': pack05['base_sha']},
            'f0.8': {'file': pack08['ck_file'], 'sha256': pack08['ck_sha'], 'bytes': pack08['ck_bytes'],
                     'sanity': pack08['sanity']},
        },
        'part_a_relation_gating': part_a,
        'part_b_bidirectional_search': part_b,
        'part_c_combinator_induction': part_c,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    sci_path = Path(f'{REPORT}.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    rt = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'runner_file': 'experiments/memory_interface_v6_track1_pilot.py',
        'runner_sha256': sha256_file(__file__),
        'scientific_json_gz': str(sci_path.relative_to(MI.ROOT)),
        'scientific_json_uncompressed_sha256': sci_sha,
        **git_meta,
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_count': os.cpu_count(),
            'torch_num_threads': torch.get_num_threads(), 'device': 'cpu',
            'dtype_params': 'float32', 'dtype_mixture': 'float64',
        },
        'phases': {
            'load_f0.05': {'wall_seconds': pack05['load_wall_seconds'], 'cpu_seconds': pack05['load_cpu_seconds']},
            'load_f0.8': {'wall_seconds': pack08['load_wall_seconds'], 'cpu_seconds': pack08['load_cpu_seconds']},
            'part_a_relation_gating': rt_a,
            'part_b_bidirectional_search': rt_b,
            'part_c_combinator_induction': rt_c,
        },
        'total_wall_seconds': time.perf_counter() - t_all0,
        'total_process_cpu_seconds': time.process_time() - c_all0,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_cuda_bytes': None,
    }
    rt_path = Path(f'{REPORT}-runtime.json')
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.name} (sha256={sci_sha[:12]}) and {rt_path.name} in {rt["total_wall_seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()
