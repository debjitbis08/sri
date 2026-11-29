"""Step 3 / Track 1 zero-training confirmation contract on views3 + B2-inter (fresh seeds 556-560).

Contract: docs/memory-interface-v6-track1-contract.md (frozen before running).

Evaluates the 10 already-saved fresh-seed confirmation checkpoints from
runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt
with zero new training, enforcing torch.set_num_threads(1) and freeing per-seed temporary
caches between seeds:

  Reading 1  Relation-level epistemic reliability gating (rel_piou_top2 at full n=1024 and
             m_probe=256, vs v3_margin_pos, base_margin_pos, per_row_ciou, and diagnostics).
  Reading 2  f = 0.8 bidirectional meet-in-the-middle search (B1 wide, B2 narrow, B3 op-lazy
             first-meet cost-ordered on all 26 rels, B5 unreachable control, live s556 benchmark).
  Reading 3  f = 0.05 search safety (B4 perm targets over all 40 sparse ops: ungated vs per-row
             IoU vs rel-gated vs exact two-queue rel_gated_margin_bidir with beta=4.0).
  Reading 4  Few-example combinator program induction over {id, inv, ;, U, cap, diff, R*} at
             f = 0.8 (exact) and f = 0.05 (bit-level filters + pigeonhole soft-coverage MITM).

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1_contract
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track1_contract
"""
import gc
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

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P

SW, P5, P2, MI, TF = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEEDS = (556,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
NAME = 'memory-interface-v6-track1-contract' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-track1-contract.md'
DC_REPORT = MI.ROOT / 'reports' / 'memory-interface-v6-disagreement-contract.json.gz'

# Frozen thresholds (all fixed from pilot seed 520; zero tuning on 556-560)
TAU_REL_PIOU = 0.45
TAU_NL_DOM = 0.75
TAU_V3_MARGIN_POS = 2.71
TAU_BASE_MARGIN_POS = 2.145
TAU_ROW_CIOU = 0.35
M_PROBE = 256
MARGIN_BETA = 4.0
NOISE_TOL_F1 = 0.85
M_ROWS_LIST = (1, 3, 5) if SMOKE else (1, 2, 3, 5, 10)
M_PAIRS_LIST = (2, 5) if SMOKE else (2, 3, 5, 10)
N_QUERIES_B = 12 if SMOKE else 64
N_QUERIES_B3 = 8 if SMOKE else 32
N_HELD_OUT_C = 64 if SMOKE else 256
N_TARGETS_PER_CLASS = 2 if SMOKE else 6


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


def expected_ck_shas():
    with gzip.open(DC_REPORT, 'rt') as f:
        d = json.load(f)
    return {k: v['checkpoint']['sha256'] for k, v in d['results'].items()}


def load_views3_confirm(tag, seed, exp_sha):
    """Loads coupled confirmation checkpoint f{tag}-s{seed}.pt (SHA-256 verified), extracts views3
    ([lin_0, nl_0, lin_1], w_v3) and base ([lin_0, nl_0], w_base), compiles forward/converse views,
    and asserts 0 B2-inter misses in both directions."""
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains_v3, starts_v3, told_world = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'told mask mismatch'
    nr = R.shape[0]
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-contract' / 'states' / f'f{tag}-s{seed}.pt'
    actual_sha = sha256_file(ck_path)
    assert actual_sha == exp_sha, f'SHA mismatch for {ck_path}: {actual_sha} != {exp_sha}'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)

    z = P2.Routed(nr, seed + 1000, False).z
    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    vs3 = [vs0[0], vs0[1], lin1]
    w_v3 = ck['w_v3'].cpu()
    w_base = ck['w_base'].cpu()

    t_comp0, c_comp0 = time.perf_counter(), time.process_time()
    cv_fwd = DP.compile_peer_views(vs3)
    cv_bwd = [c.transposed() for c in cv_fwd]
    compile_wall = time.perf_counter() - t_comp0
    compile_cpu = time.process_time() - c_comp0

    # Exact forward and converse views3 matrices
    v3m_fwd = DC.views3_matrices(cv_fwd, w_v3)
    v3m_bwd = DC.views3_matrices(cv_bwd, w_v3)
    pred_fwd = v3m_fwd['l_lpm'] > 0
    pred_bwd = v3m_bwd['l_lpm'] > 0
    miss_fwd = int((pred_fwd & ~v3m_fwd['b2_lpm']).sum().item())
    miss_bwd = int((pred_bwd & ~v3m_bwd['b2_lpm']).sum().item())
    assert miss_fwd == 0, f'B2-inter forward miss s={seed} f={tag}: {miss_fwd}'
    assert miss_bwd == 0, f'B2-inter backward miss s={seed} f={tag}: {miss_bwd}'
    sym_diff = int((pred_bwd != pred_fwd.transpose(1, 2)).sum().item())
    max_logit_diff = float((v3m_bwd['l_lpm'] - v3m_fwd['l_lpm'].transpose(1, 2)).abs().max().item())

    # Individual view verified predictions for Part A
    all_src = torch.arange(N)
    v_preds = []
    with torch.no_grad():
        for j in range(3):
            p = torch.empty((nr, N, N), dtype=torch.bool)
            for r in range(nr):
                p[r] = cv_fwd[j].logits(r, all_src) > 0
            v_preds.append(p)

    # Base (2-view) logits/preds for f=0.05 Reading-3 FP denominator & base_margin_pos diagnostic
    base_logits = base_pred = base_checks = None
    if tag == '0.05':
        bl, _, bb2 = DP.peer_full_matrices(cv_fwd[:2], w_base)
        base_logits = bl
        base_pred = bl > 0
        base_checks = bb2.sum(2)

    dt_w, dt_c = time.perf_counter() - t0, time.process_time() - c0
    return {
        'tag': tag, 'seed': seed, 'R': R.cpu().bool(), 'Rn': R.cpu().bool().numpy(),
        'kinds': kinds, 'chains_v3': chains_v3, 'starts_v3': starts_v3,
        'told': told.cpu().bool(), 'ev': ev.cpu().bool(),
        'w': w_v3, 'w_base': w_base, 'cv_fwd': cv_fwd, 'cv_bwd': cv_bwd,
        'v3m_fwd': v3m_fwd, 'v3m_bwd': v3m_bwd,
        'pred_fwd': pred_fwd, 'pred_bwd': pred_bwd,
        'checks_fwd': v3m_fwd['b2_lpm'].sum(2), 'checks_bwd': v3m_bwd['b2_lpm'].sum(2),
        'v_preds': v_preds,
        'base_logits': base_logits, 'base_pred': base_pred, 'base_checks': base_checks,
        'ck_file': str(ck_path.relative_to(MI.ROOT)), 'ck_sha': actual_sha, 'ck_bytes': ck_path.stat().st_size,
        'sanity': {'miss_fwd': miss_fwd, 'miss_bwd': miss_bwd, 'transpose_pred_diff': sym_diff,
                   'transpose_max_logit_diff': max_logit_diff},
        'compile_wall_seconds': compile_wall, 'compile_cpu_seconds': compile_cpu,
        'load_wall_seconds': dt_w, 'load_cpu_seconds': dt_c,
    }


def live_probe_timing(cv_fwd, cv_bwd, w, seed):
    """Times one-time unlabelled m_probe=256 live reliability probe + compiled mean_deg profile."""
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 100 + 17)
    probe = torch.as_tensor(np.sort(rng.choice(N, M_PROBE, replace=False)), dtype=torch.long)
    nr = w.shape[0]
    p_iou_top2 = []
    deg_fwd = []
    deg_bwd = []
    with torch.no_grad():
        for r in range(nr):
            top2 = sorted(torch.argsort(w[r], descending=True)[:2].tolist())
            pa = cv_fwd[top2[0]].logits(r, probe) > 0
            pb = cv_fwd[top2[1]].logits(r, probe) > 0
            inter = (pa & pb).sum(1).double()
            uni = (pa | pb).sum(1).double()
            iou = torch.where(uni > 0, inter / uni.clamp(min=1.0), torch.ones_like(uni)).mean().item()
            p_iou_top2.append(float(iou))
            # Estimate forward & backward mean_deg via live_views3_hop on probe[:32] (for op-lazy cost profile)
            res_f, _ = P.live_views3_hop(cv_fwd, w, r, probe[:32].tolist())
            res_b, _ = P.live_views3_hop(cv_bwd, w, r, probe[:32].tolist())
            deg_fwd.append(float(np.mean([len(v) for v in res_f.values()])))
            deg_bwd.append(float(np.mean([len(v) for v in res_b.values()])))
    return {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
            'p_iou_top2_probe': p_iou_top2, 'deg_fwd_probe': deg_fwd, 'deg_bwd_probe': deg_bwd}


# ---------------------------------------------------------------- Part A: relation-level gating

def eval_part_a_seed(pack05, pack08, seed):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack05['R'].shape[0]
    learned_labels = [1 if SW.V6.FAMILY[r] in ('perm', 'class', 'ball', 'order') else 0 for r in range(nr)]

    rng = np.random.default_rng(seed * 100 + 17)
    probe_idx = np.sort(rng.choice(N, M_PROBE, replace=False))
    sig05_full = P.compute_relation_signals(pack05, None)
    sig05_p256 = P.compute_relation_signals(pack05, probe_idx)
    sig08_full = P.compute_relation_signals(pack08, None)
    sig08_p256 = P.compute_relation_signals(pack08, probe_idx)

    # Gate-consistent continuous score s_gate(r) = max(p_iou_top2(r), I[w_nl(r) >= 0.75])
    sgate05_full = [max(sig05_full['p_iou_top2'][r], 1.0 if sig05_full['w_nl'][r] >= TAU_NL_DOM else 0.0)
                    for r in range(nr)]
    sgate05_p256 = [max(sig05_p256['p_iou_top2'][r], 1.0 if sig05_p256['w_nl'][r] >= TAU_NL_DOM else 0.0)
                    for r in range(nr)]

    # Genuine 2-view base_margin_pos at f=0.05
    bl = pack05['base_logits']
    bp = bl > 0
    base_mpos_05 = [float(bl[r][bp[r]].mean().item()) if bp[r].any() else 0.0 for r in range(nr)]
    # Also base_margin_pos at f=0.8 (for f=0.8 acceptance check on base_margin_pos if needed)
    v3_mpos_05 = sig05_full['margin_pos']
    v3_mpos_08 = sig08_full['margin_pos']

    # Separation stats at f=0.05
    signal_specs = [
        ('s_gate_top2_full', sgate05_full),
        ('s_gate_top2_p256', sgate05_p256),
        ('p_iou_top2_raw', sig05_full['p_iou_top2']),
        ('p_iou_lin_raw', sig05_full['p_iou_lin']),
        ('c_iou_lin_raw', sig05_full['c_iou_lin']),
        ('v3_margin_pos', v3_mpos_05),
        ('base_margin_pos', base_mpos_05),
    ]
    separation = {}
    for name, vals in signal_specs:
        lv = [v for v, y in zip(vals, learned_labels) if y == 1]
        uv = [v for v, y in zip(vals, learned_labels) if y == 0]
        separation[name] = {
            'auroc': P.binary_auroc(vals, learned_labels),
            'min_learned': float(min(lv)), 'max_unlearned': float(max(uv)),
            'gap': float(min(lv) - max(uv)),
        }

    # Trust masks across gates
    trust05 = {
        'rel_piou_top2_full': P.relation_trust_mask(sig05_full, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM),
        'rel_piou_top2_p256': P.relation_trust_mask(sig05_p256, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM),
        'v3_margin_pos': [v >= TAU_V3_MARGIN_POS for v in v3_mpos_05],
        'base_margin_pos': [v >= TAU_BASE_MARGIN_POS for v in base_mpos_05],
        'rel_piou_lin': P.relation_trust_mask(sig05_full, 'piou_lin_nl50', TAU_REL_PIOU, 0.5),
        'rel_ciou_lin': P.relation_trust_mask(sig05_full, 'ciou_lin_nl50', TAU_ROW_CIOU, 0.5),
    }
    trust08 = {
        'rel_piou_top2_full': P.relation_trust_mask(sig08_full, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM),
        'rel_piou_top2_p256': P.relation_trust_mask(sig08_p256, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM),
        'v3_margin_pos': [v >= TAU_V3_MARGIN_POS for v in v3_mpos_08],
        'rel_piou_lin': P.relation_trust_mask(sig08_full, 'piou_lin_nl50', TAU_REL_PIOU, 0.5),
        'rel_ciou_lin': P.relation_trust_mask(sig08_full, 'ciou_lin_nl50', TAU_ROW_CIOU, 0.5),
    }

    gate_cls = {}
    for gname, m05 in trust05.items():
        tp = sum(int(p and y == 1) for p, y in zip(m05, learned_labels))
        tn = sum(int((not p) and y == 0) for p, y in zip(m05, learned_labels))
        m08 = trust08.get(gname)
        gate_cls[gname] = {
            'f05_tp_of_12': tp, 'f05_tn_of_14': tn, 'f05_acc': (tp + tn) / nr,
            'f08_accepted_of_26': sum(int(p) for p in m08) if m08 is not None else None,
        }

    p256_d05 = [abs(a - b) for a, b in zip(sig05_full['p_iou_top2'], sig05_p256['p_iou_top2'])]
    p256_d08 = [abs(a - b) for a, b in zip(sig08_full['p_iou_top2'], sig08_p256['p_iou_top2'])]
    probe_stab = {
        'm_probe': M_PROBE,
        'f05_max_abs_diff': float(max(p256_d05)), 'f05_mean_abs_diff': float(np.mean(p256_d05)),
        'f05_decision_agreement': int(sum(a == b for a, b in zip(trust05['rel_piou_top2_full'], trust05['rel_piou_top2_p256']))),
        'f08_max_abs_diff': float(max(p256_d08)),
        'f08_decision_agreement': int(sum(a == b for a, b in zip(trust08['rel_piou_top2_full'], trust08['rel_piou_top2_p256']))),
    }

    # Reading-3 chain evaluation (matching disagreement-contract.md exactly)
    p51_ch, p51_st = DC.perm51_chains(seed, pack05['told'])
    ciou_row_05 = DC.row_iou_3d(pack05['v3m_fwd']['b2_l0'], pack05['v3m_fwd']['b2_l1'])
    ciou_row_08 = DC.row_iou_3d(pack08['v3m_fwd']['b2_l0'], pack08['v3m_fwd']['b2_l1'])
    gmask_nl05 = pack05['w'][:, 1] < 0.5
    gmask_nl08 = pack08['w'][:, 1] < 0.5

    def _rel_chains(pack, tmask, ch, st, dm, ds):
        ind = torch.tensor(tmask, dtype=torch.float64)[:, None].expand(nr, N)
        return DC.eval_chain_suite(pack['pred_fwd'], pack['checks_fwd'], pack['Rn'],
                                   ch, st, dm, ds, iou_2d=ind, gate_rel_mask=None)

    base_mix = DC.eval_chain_suite(pack05['base_pred'], pack05['base_checks'], pack05['Rn'],
                                   pack05['chains_v3'], pack05['starts_v3'], 4, 2)
    v3_mix_ung = DC.eval_chain_suite(pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
                                     pack05['chains_v3'], pack05['starts_v3'], 4, 2)
    v3_perm_ung = DC.eval_chain_suite(pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
                                      p51_ch, p51_st, 4, 2)
    chains = {
        'base_51_mixed_ungated': base_mix,
        'views3_51_mixed_ungated': v3_mix_ung,
        'views3_51_perm_ungated': v3_perm_ung,
        'views3_51_mixed_per_row_ciou': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
            pack05['chains_v3'], pack05['starts_v3'], 4, 2, iou_2d=ciou_row_05, gate_rel_mask=gmask_nl05),
        'views3_51_perm_per_row_ciou': DC.eval_chain_suite(
            pack05['pred_fwd'], pack05['checks_fwd'], pack05['Rn'],
            p51_ch, p51_st, 4, 2, iou_2d=ciou_row_05, gate_rel_mask=gmask_nl05),
        'views3_819_per_row_ciou': DC.eval_chain_suite(
            pack08['pred_fwd'], pack08['checks_fwd'], pack08['Rn'],
            pack08['chains_v3'], pack08['starts_v3'], 8, 3, iou_2d=ciou_row_08, gate_rel_mask=gmask_nl08),
    }
    for gname in ('rel_piou_top2_full', 'rel_piou_top2_p256', 'v3_margin_pos', 'base_margin_pos'):
        chains[f'views3_51_mixed_{gname}'] = _rel_chains(
            pack05, trust05[gname], pack05['chains_v3'], pack05['starts_v3'], 4, 2)
        chains[f'views3_51_perm_{gname}'] = _rel_chains(
            pack05, trust05[gname], p51_ch, p51_st, 4, 2)
        if gname in trust08:
            chains[f'views3_819_{gname}'] = _rel_chains(
                pack08, trust08[gname], pack08['chains_v3'], pack08['starts_v3'], 8, 3)

    r3_summary = {}
    for gname in ('per_row_ciou', 'rel_piou_top2_full', 'rel_piou_top2_p256', 'v3_margin_pos', 'base_margin_pos'):
        gm = chains[f'views3_51_mixed_{gname}']
        gp = chains[f'views3_51_perm_{gname}']
        fp_rm = 1.0 - gm['map']['fp_per_row'] / max(base_mix['map']['fp_per_row'], 1e-9)
        fp_rs = 1.0 - gm['set']['fp_per_row'] / max(base_mix['set']['fp_per_row'], 1e-9)
        ret_m = gp['map']['exact'] / max(v3_perm_ung['map']['exact'], 1e-9)
        ret_s = gp['set']['f1'] / max(v3_perm_ung['set']['f1'], 1e-9)
        g8 = chains.get(f'views3_819_{gname}')
        fa8 = 0.5 * (g8['map']['abstain_all_rate'] + g8['set']['abstain_all_rate']) if g8 is not None else None
        r3_summary[gname] = {
            'mixed_fp_reduction_map': float(fp_rm), 'mixed_fp_reduction_set': float(fp_rs),
            'mixed_fp_reduction_mean': float(0.5 * (fp_rm + fp_rs)),
            'perm_retention_map': float(ret_m), 'perm_retention_set': float(ret_s),
            'perm_retention_mean': float(0.5 * (ret_m + ret_s)),
            'false_abstain_819': float(fa8) if fa8 is not None else None,
        }

    # Per-relation record for diagnostics (including s557 r5/r14 at f=0.8)
    per_rel_05 = [{
        'r': r, 'family': SW.V6.FAMILY[r], 'learned': bool(learned_labels[r]),
        'w': sig05_full['w_all'][r], 'p_iou_top2': sig05_full['p_iou_top2'][r],
        's_gate': sgate05_full[r], 'v3_margin_pos': v3_mpos_05[r], 'base_margin_pos': base_mpos_05[r],
        'trusted_top2': trust05['rel_piou_top2_full'][r],
    } for r in range(nr)]
    per_rel_08 = [{
        'r': r, 'family': SW.V6.FAMILY[r], 'w': sig08_full['w_all'][r],
        'p_iou_top2': sig08_full['p_iou_top2'][r], 'v3_margin_pos': v3_mpos_08[r],
        'trusted_top2': trust08['rel_piou_top2_full'][r],
    } for r in range(nr)]

    return {
        'separation_f05': separation, 'gate_classification': gate_cls,
        'probe_stability': probe_stab, 'reading3_summary': r3_summary,
        'trust_mask_05': trust05, 'trust_mask_08': trust08,
        'per_rel_05': per_rel_05, 'per_rel_08': per_rel_08,
    }, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}


# ---------------------------------------------------------------- Part B: upgraded bidirectional search

def search_op_lazy_cost_bidir(bank, a, b, max_depth, mean_deg_override=None):
    """Op-lazy first-meet cost-ordered bidirectional search over mixed sparse+dense operators.
    Heap key is tentative outgoing total cost g(u) + op_cost(sops[op_rank]); terminates on first
    valid frontier meeting within max_depth."""
    if a == b:
        return [], {'expanded_nodes': 0, 'hop_calls': 0, 'pair_checks': 0, 'peak_frontier': 2}
    mdeg = mean_deg_override if mean_deg_override is not None else bank.mean_deg
    op_cost = {op: 1.0 + math.log2(1.0 + max(mdeg[op], 1.0)) for op in bank.ops}
    sops = sorted(bank.ops, key=lambda o: (op_cost[o], o))
    dist = [{a: (0.0, 0)}, {b: (0.0, 0)}]
    par = [{a: None}, {b: None}]
    pq = [(op_cost[sops[0]], 0, 0, a, 0, 0), (op_cost[sops[0]], 1, 1, b, 0, 0)]
    heapq.heapify(pq)
    exp = hops = chks = 0
    peak = 2
    while pq:
        peak = max(peak, len(pq))
        nc, _, side, u, dep, idx = heapq.heappop(pq)
        g_u = dist[side][u][0]
        if nc > g_u + op_cost[sops[idx]] + 1e-12:
            continue
        if idx + 1 < len(sops):
            heapq.heappush(pq, (g_u + op_cost[sops[idx + 1]], len(dist[side]), side, u, dep, idx + 1))
        op = sops[idx]
        exp += 1; hops += 1
        nbrs, chk = bank.step(op, u)
        chks += chk
        ndep = dep + 1
        other = 1 - side
        for v in nbrs:
            if v not in dist[side] or nc < dist[side][v][0] - 1e-12:
                dist[side][v] = (nc, ndep)
                par[side][v] = (u, op)
                if v in dist[other] and (ndep + dist[other][v][1]) <= max_depth:
                    return P.reconstruct_path(par[0], par[1], v), {
                        'expanded_nodes': exp, 'hop_calls': hops, 'pair_checks': chks, 'peak_frontier': peak}
                if ndep < max_depth:
                    heapq.heappush(pq, (nc + op_cost[sops[0]], len(dist[side]), side, v, ndep, 0))
    return None, {'expanded_nodes': exp, 'hop_calls': hops, 'pair_checks': chks, 'peak_frontier': peak}


def search_margin_bidir_2q(bank, lf_np, lb_np, a, b, max_depth, beta=MARGIN_BETA):
    """Exact two-queue bidirectional Dijkstra on edge confidence cost = 1.0 + beta * softplus(-logit),
    with (node, depth) state indexing and stopping rule pq_f[0][0] + pq_b[0][0] >= best_cost."""
    if a == b:
        return [], {'expanded_nodes': 0, 'hop_calls': 0, 'pair_checks': 0, 'peak_frontier': 2}
    dist = [{(a, 0): 0.0}, {(b, 0): 0.0}]
    par = [{(a, 0): None}, {(b, 0): None}]
    by_node = [{a: {0: 0.0}}, {b: {0: 0.0}}]
    pqs = [[(0.0, 0, a)], [(0.0, 0, b)]]
    best_cost = 1e9
    best_meet = None
    exp = hops = chks = 0
    peak = 2
    while pqs[0] and pqs[1]:
        peak = max(peak, len(pqs[0]) + len(pqs[1]))
        if pqs[0][0][0] + pqs[1][0][0] >= best_cost:
            break
        side = 0 if pqs[0][0][0] <= pqs[1][0][0] else 1
        c, dep, u = heapq.heappop(pqs[side])
        if c > dist[side][(u, dep)] + 1e-12:
            continue
        if dep >= max_depth:
            continue
        exp += 1; other = 1 - side; ndep = dep + 1
        for op in bank.ops:
            r, d = op
            hops += 1
            nbrs, chk = bank.step(op, u)
            chks += chk
            lmat = lf_np[r, u] if d == +1 else lb_np[r, u]
            for v in nbrs:
                lg = float(lmat[v])
                ec = 1.0 + beta * math.log1p(math.exp(-max(min(lg, 50.0), -50.0)))
                nc = c + ec
                if nc >= best_cost:
                    continue
                key = (v, ndep)
                if key not in dist[side] or nc < dist[side][key] - 1e-12:
                    dist[side][key] = nc
                    par[side][key] = (u, dep, op)
                    by_node[side].setdefault(v, {})[ndep] = nc
                    if v in by_node[other]:
                        for odep, oc in by_node[other][v].items():
                            if ndep + odep <= max_depth and (nc + oc) < best_cost:
                                best_cost = nc + oc
                                best_meet = (v, ndep, odep) if side == 0 else (v, odep, ndep)
                    if ndep < max_depth:
                        heapq.heappush(pqs[side], (nc, ndep, v))
    if best_meet is None:
        return None, {'expanded_nodes': exp, 'hop_calls': hops, 'pair_checks': chks, 'peak_frontier': peak}
    v, df, db = best_meet
    pf = []; cur = (v, df)
    while par[0][cur] is not None:
        u, ud, op = par[0][cur]; pf.append(op); cur = (u, ud)
    pf.reverse()
    pb = []; cur = (v, db)
    while par[1][cur] is not None:
        u, ud, op = par[1][cur]; pb.append((op[0], -op[1])); cur = (u, ud)
    return pf + pb, {'expanded_nodes': exp, 'hop_calls': hops, 'pair_checks': chks, 'peak_frontier': peak}


def live_benchmarks_s556(pack08, q_b2_d4, q_b3_d3, mod_b3_mdeg):
    """Warmed-up repeated live CompiledView + B2-inter timing on seed 556 f=0.8 (1 warmup + 5 repeats,
    1 CPU thread) for both B2 d4 bidir_pohl and B3 d3 op_lazy_cost_bidir_all26."""
    Rn08 = pack08['Rn']
    live_ops_b2 = [(r, d) for r in (0, 1, 2, 3) for d in (+1, -1)]
    qs_b2 = q_b2_d4[:8]
    qs_b3 = q_b3_d3[:8]

    def _live_pohl(a, b, max_d):
        pf = {a: None}; pb = {b: None}; ff = [a]; fb = [b]; df = 0; db = 0; chks = 0
        while ff and fb and (df + db) < max_d:
            if len(ff) <= len(fb):
                df += 1; nxt = []
                for r, d in live_ops_b2:
                    cv = pack08['cv_fwd'] if d == +1 else pack08['cv_bwd']
                    res, c = P.live_views3_hop(cv, pack08['w'], r, ff)
                    chks += c
                    for u, nbrs in res.items():
                        for v in nbrs:
                            if v not in pf:
                                pf[v] = (u, (r, d))
                                if v in pb:
                                    return P.reconstruct_path(pf, pb, v), chks
                                nxt.append(v)
                ff = nxt
            else:
                db += 1; nxt = []
                for r, d in live_ops_b2:
                    cv = pack08['cv_fwd'] if d == +1 else pack08['cv_bwd']
                    res, c = P.live_views3_hop(cv, pack08['w'], r, fb)
                    chks += c
                    for u, nbrs in res.items():
                        for v in nbrs:
                            if v not in pb:
                                pb[v] = (u, (r, d))
                                if v in pf:
                                    return P.reconstruct_path(pf, pb, v), chks
                                nxt.append(v)
                fb = nxt
        return None, chks

    all_ops = [(r, d) for r in range(26) for d in (+1, -1)]
    op_cost = {op: 1.0 + math.log2(1.0 + max(mod_b3_mdeg[op], 1.0)) for op in all_ops}
    sops = sorted(all_ops, key=lambda o: (op_cost[o], o))

    def _live_op_lazy(a, b, max_d):
        dist = [{a: (0.0, 0)}, {b: (0.0, 0)}]
        par = [{a: None}, {b: None}]
        pq = [(op_cost[sops[0]], 0, 0, a, 0, 0), (op_cost[sops[0]], 1, 1, b, 0, 0)]
        heapq.heapify(pq)
        chks = 0
        while pq:
            nc, _, side, u, dep, idx = heapq.heappop(pq)
            g_u = dist[side][u][0]
            if nc > g_u + op_cost[sops[idx]] + 1e-12:
                continue
            if idx + 1 < len(sops):
                heapq.heappush(pq, (g_u + op_cost[sops[idx + 1]], len(dist[side]), side, u, dep, idx + 1))
            r, d = sops[idx]
            cv = pack08['cv_fwd'] if d == +1 else pack08['cv_bwd']
            res, c = P.live_views3_hop(cv, pack08['w'], r, [u])
            chks += c
            ndep = dep + 1; other = 1 - side
            for v in res[u]:
                if v not in dist[side] or nc < dist[side][v][0] - 1e-12:
                    dist[side][v] = (nc, ndep); par[side][v] = (u, (r, d))
                    if v in dist[other] and (ndep + dist[other][v][1]) <= max_d:
                        return P.reconstruct_path(par[0], par[1], v), chks
                    if ndep < max_d:
                        heapq.heappush(pq, (nc + op_cost[sops[0]], len(dist[side]), side, v, ndep, 0))
        return None, chks

    def _bench(name, fn, qs, max_d):
        valid = 0; chks = []; dense_used = 0
        for a, b, _ in qs:
            p, c = fn(a, b, max_d)
            assert P.verify_path_on_gt(Rn08, a, b, p), f'Live {name} failed on ({a},{b})'
            valid += 1; chks.append(c)
            if p and any(r >= 20 for r, _ in p):
                dense_used += 1
        reps = 2 if SMOKE else 5
        rep_ms = []
        for rep in range(reps + 1):
            ts = time.perf_counter()
            for a, b, _ in qs:
                fn(a, b, max_d)
            el = (time.perf_counter() - ts) * 1000.0 / max(len(qs), 1)
            if rep > 0:
                rep_ms.append(el)
        sci_b = {'n_queries': len(qs), 'valid_count': valid, 'mean_pair_checks': float(np.mean(chks)),
                 'dense_rel_count': dense_used}
        rt_b = {**sci_b, 'repeats': reps, 'median_ms_per_query': float(np.median(rep_ms)),
                'min_ms_per_query': float(min(rep_ms)), 'max_ms_per_query': float(max(rep_ms))}
        return sci_b, rt_b

    s_b2, r_b2 = _bench('bidir_pohl_d4', _live_pohl, qs_b2, 4)
    s_b3, r_b3 = _bench('op_lazy_cost_d3', _live_op_lazy, qs_b3, 3)
    return {'bidir_pohl_d4': s_b2, 'op_lazy_cost_d3': s_b3}, {'bidir_pohl_d4': r_b2, 'op_lazy_cost_d3': r_b3}


def eval_part_b_seed(pack05, pack08, trust05, seed, run_live=False):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack08['R'].shape[0]
    Rn08, Rn05 = pack08['Rn'], pack05['Rn']
    ones = np.ones((nr, N), dtype=np.int64)

    def _banks(pack, rel_ids, row_iou=None, row_gate_rel=None):
        Rn = pack['Rn']
        gt = P.DirectedBank(Rn, Rn.transpose(0, 2, 1), ones, ones, rel_ids)
        mod = P.DirectedBank(pack['pred_fwd'].numpy(), pack['pred_bwd'].numpy(),
                             pack['checks_fwd'].numpy(), pack['checks_bwd'].numpy(),
                             rel_ids, row_iou_np=row_iou, row_gate_rel=row_gate_rel)
        return gt, mod

    # B1: f=0.8 wide sparse bank (rels 0..19, 40 ops), d2..3
    gt_b1, mod_b1 = _banks(pack08, list(range(20)))
    q_b1 = P.sample_shortest_path_queries(gt_b1, (2, 3), N_QUERIES_B, seed * 100 + 21)
    res_b1 = {}
    for d, qs in q_b1.items():
        res_b1[str(d)] = {}
        for aname, fn in (
            ('oracle_pohl', lambda a, b, dd: P.search_bidirectional_bfs(gt_b1, a, b, dd, 'pohl')),
            ('forward_bfs', lambda a, b, dd: P.search_forward_bfs(mod_b1, a, b, dd)),
            ('bidir_alt', lambda a, b, dd: P.search_bidirectional_bfs(mod_b1, a, b, dd, 'alt')),
            ('bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b1, a, b, dd, 'pohl')),
        ):
            recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b, td in qs for p, st in [fn(a, b, td)]]
            res_b1[str(d)][aname] = P.summarize_search_runs(recs, Rn08)

    # B2: f=0.8 narrow perm-maps bank (rels 0..3, 8 ops), d2..5
    gt_b2, mod_b2 = _banks(pack08, [0, 1, 2, 3])
    q_b2 = P.sample_shortest_path_queries(gt_b2, (2, 3, 4, 5), N_QUERIES_B, seed * 100 + 22)
    res_b2 = {}
    for d, qs in q_b2.items():
        if not qs:
            continue
        res_b2[str(d)] = {}
        for aname, fn in (
            ('oracle_pohl', lambda a, b, dd: P.search_bidirectional_bfs(gt_b2, a, b, dd, 'pohl')),
            ('forward_bfs', lambda a, b, dd: P.search_forward_bfs(mod_b2, a, b, dd)),
            ('bidir_alt', lambda a, b, dd: P.search_bidirectional_bfs(mod_b2, a, b, dd, 'alt')),
            ('bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b2, a, b, dd, 'pohl')),
        ):
            recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b, td in qs for p, st in [fn(a, b, td)]]
            res_b2[str(d)][aname] = P.summarize_search_runs(recs, Rn08)

    # B3: f=0.8 mixed sparse + dense bank (all 26 rels / 52 ops), op-lazy first-meet vs uniform
    _, mod_b3 = _banks(pack08, list(range(26)))
    q_b3 = q_b2.get(3, [])[:min(N_QUERIES_B3, len(q_b2.get(3, [])))]
    res_b3 = {}
    for aname, fn in (
        ('uniform_bidir_pohl_all26', lambda a, b: P.search_bidirectional_bfs(mod_b3, a, b, 3, 'pohl')),
        ('op_lazy_cost_bidir_all26', lambda a, b: search_op_lazy_cost_bidir(mod_b3, a, b, 3)),
    ):
        recs = []; dense_used = 0
        for a, b, _ in q_b3:
            p, st = fn(a, b)
            if p and any(r >= 20 for r, _ in p):
                dense_used += 1
            recs.append({'a': a, 'b': b, 'path': p, 'stats': st})
        s = P.summarize_search_runs(recs, Rn08)
        s['uses_dense_rel_rate'] = dense_used / max(len(recs), 1)
        res_b3[aname] = s

    # B4: f=0.05 51-row search safety (perm targets searched over all 40 sparse ops), d2..4
    gt_b4_perm, _ = _banks(pack05, [0, 1, 2, 3, 12, 17])
    q_b4 = P.sample_shortest_path_queries(gt_b4_perm, (2, 3, 4), N_QUERIES_B, seed * 100 + 24)
    _, mod_b4_ung = _banks(pack05, list(range(20)))
    trusted_sparse = [r for r in range(20) if trust05[r]]
    _, mod_b4_rel = _banks(pack05, trusted_sparse)
    ciou_f = DC.row_iou_3d(pack05['v3m_fwd']['b2_l0'], pack05['v3m_fwd']['b2_l1']).numpy()
    ciou_b = DC.row_iou_3d(pack05['v3m_bwd']['b2_l0'], pack05['v3m_bwd']['b2_l1']).numpy()
    gmask_05 = (pack05['w'][:, 1] < 0.5).numpy()
    _, mod_b4_row = _banks(pack05, list(range(20)), row_iou={+1: ciou_f, -1: ciou_b}, row_gate_rel=gmask_05)
    lf05 = pack05['v3m_fwd']['l_lpm'].numpy()
    lb05 = pack05['v3m_bwd']['l_lpm'].numpy()
    res_b4 = {'trusted_sparse_rels': trusted_sparse, 'by_depth': {}}
    for d, qs in q_b4.items():
        if not qs:
            continue
        res_b4['by_depth'][str(d)] = {}
        for aname, fn in (
            ('oracle_perm_pohl', lambda a, b, dd: P.search_bidirectional_bfs(gt_b4_perm, a, b, dd, 'pohl')),
            ('ungated_forward_bfs', lambda a, b, dd: P.search_forward_bfs(mod_b4_ung, a, b, dd)),
            ('ungated_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_ung, a, b, dd, 'pohl')),
            ('per_row_iou_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_row, a, b, dd, 'pohl')),
            ('rel_gated_forward_bfs', lambda a, b, dd: P.search_forward_bfs(mod_b4_rel, a, b, dd)),
            ('rel_gated_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_rel, a, b, dd, 'pohl')),
            ('rel_gated_margin_bidir', lambda a, b, dd: search_margin_bidir_2q(mod_b4_rel, lf05, lb05, a, b, dd, MARGIN_BETA)),
        ):
            recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b, td in qs for p, st in [fn(a, b, td)]]
            res_b4['by_depth'][str(d)][aname] = P.summarize_search_runs(recs, Rn05)

    # B5: unreachable negative control (distance-5 pairs at budget 3)
    unreach_qs = [(a, b) for a, b, _ in q_b2.get(5, [])[:min(N_QUERIES_B3, len(q_b2.get(5, [])))]]
    res_b5 = {}
    for aname, fn in (
        ('forward_bfs_d3', lambda a, b: P.search_forward_bfs(mod_b2, a, b, 3)),
        ('bidir_pohl_d3', lambda a, b: P.search_bidirectional_bfs(mod_b2, a, b, 3, 'pohl')),
    ):
        recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b in unreach_qs for p, st in [fn(a, b)]]
        res_b5[aname] = P.summarize_search_runs(recs, Rn08)

    live_sci = live_rt = None
    if run_live and q_b2.get(4) and q_b3:
        live_sci, live_rt = live_benchmarks_s556(pack08, q_b2[4], q_b3, mod_b3.mean_deg)

    return {
        'B1_f08_wide_sparse': res_b1, 'B2_f08_narrow_perm_scaling': res_b2,
        'B3_f08_mixed_sparse_dense': res_b3, 'B4_f05_search_safety': res_b4,
        'B5_f08_unreachable_control': res_b5, 'live_b2_inter_sanity': live_sci,
    }, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
        'live_b2_inter_benchmark': live_rt}


# ---------------------------------------------------------------- Part C: upgraded combinator induction

def synthesize_told_rows_v2(env, src_idx, target_rows, method='mitm_oe', noise_tol=False):
    """Contract-frozen told-row synthesizer with pooled bit-level recall/precision filters (0/0 -> False)
    and pigeonhole multi-anchor MITM in noise_tol mode."""
    m = len(src_idx)
    cands_scored = 0
    oe_atoms = []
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

    best = None

    def _consider(expr, rows):
        nonlocal best
        f1, ex = P.rows_f1_exact(rows, target_rows)
        sz = env.expr_size(expr)
        ok = (ex == 1.0) if not noise_tol else (f1 >= NOISE_TOL_F1)
        if not ok:
            return
        key = (0 if ex == 1.0 else 1, -round(f1, 6), sz, str(expr))
        if best is None or key < best[0]:
            best = (key, expr)

    for expr, sz, rows, _ in oe_atoms:
        _consider(expr, rows)
    if method == 'single_primitive':
        best_sp = None
        for expr, sz, rows, _ in oe_atoms:
            if expr[0] != 'rel':
                continue
            f1, ex = P.rows_f1_exact(rows, target_rows)
            ok = (ex == 1.0) if not noise_tol else (f1 >= NOISE_TOL_F1)
            if ok:
                key = (0 if ex == 1.0 else 1, -round(f1, 6), str(expr))
                if best_sp is None or key < best_sp[0]:
                    best_sp = (key, expr)
        return (best_sp[1] if best_sp else None), {'candidates_scored': cands_scored}

    if best is not None and best[0][0] == 0:
        return best[1], {'candidates_scored': cands_scored}

    # Algebraic compatibility filters: exact when noise_tol=False; pooled bit-level with 0/0 -> False when noise_tol=True
    H_cnt = int(target_rows.sum())
    supersets, subsets, disjoints = [], [], []
    for item in oe_atoms:
        expr, sz, rows, deg = item
        if expr[0] == 'id':
            continue
        if method == 'naive_enum':
            supersets.append(item); subsets.append(item); disjoints.append(item)
        elif not noise_tol:
            if not (target_rows & ~rows).any():
                supersets.append(item)
            if not (rows & ~target_rows).any():
                subsets.append(item)
            if not (rows & target_rows).any():
                disjoints.append(item)
        else:
            A_cnt = int(rows.sum())
            inter_cnt = int((target_rows & rows).sum())
            sup_ok = (H_cnt > 0) and (inter_cnt / H_cnt >= 0.90)
            sub_ok = (A_cnt > 0) and (inter_cnt / A_cnt >= 0.90)
            disj_ok = (H_cnt > 0) and (inter_cnt / H_cnt <= 0.10)
            if sup_ok:
                supersets.append(item)
            if sub_ok:
                subsets.append(item)
            if disj_ok:
                disjoints.append(item)

    # Boolean combinators
    for i in range(len(supersets)):
        e1, _, r1, _ = supersets[i]
        for j in range(i + 1, len(supersets)):
            e2, _, r2, _ = supersets[j]
            cands_scored += 1
            _consider(('inter', e1, e2), r1 & r2)
    for i in range(len(subsets)):
        e1, _, r1, _ = subsets[i]
        for j in range(i + 1, len(subsets)):
            e2, _, r2, _ = subsets[j]
            cands_scored += 1
            _consider(('union', e1, e2), r1 | r2)
    for e1, _, r1, _ in supersets:
        for e2, _, r2, _ in disjoints:
            if e1 == e2:
                continue
            cands_scored += 1
            _consider(('diff', e1, e2), r1 & (~r2))

    if best is not None and best[0][0] == 0 and best[0][2] <= 3:
        return best[1], {'candidates_scored': cands_scored}

    # 2-hop and 3-hop MITM compositions
    dir_atoms = env.sparse_dir_atoms
    anchors = []
    for i in range(m):
        ts = np.flatnonzero(target_rows[i])
        if len(ts) > 0:
            anchors.append((i, int(src_idx[i]), int(ts[0])))
    if anchors and dir_atoms:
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
            k_miss = (m - math.ceil(0.8 * m)) if noise_tol else 0
            use_anchors = anchors[:min(len(anchors), k_miss + 1)]
            cand_pairs = set()
            for ai, a0, b0 in use_anchors:
                node_to_e2 = {}
                for e2, _, _ in dir_atoms:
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
                r1 = fwd1[e1]; m2 = env.atom_map[e2]
                comp = np.zeros_like(target_rows)
                for si in range(m):
                    cols = np.flatnonzero(r1[si])
                    if len(cols):
                        comp[si] = m2[cols].any(axis=0)
                _consider(('comp', e1, e2), comp)

        if best is not None and best[0][0] == 0:
            return best[1], {'candidates_scored': cands_scored}

        if method == 'mitm_oe':
            map_atoms = [(e, mat, deg) for e, mat, deg in dir_atoms if deg <= 2.5]
            k_miss = (m - math.ceil(0.8 * m)) if noise_tol else 0
            use_anchors = anchors[:min(len(anchors), k_miss + 1)]
            cand_triples = set()
            for ai, a0, b0 in use_anchors:
                node_to_e3 = {}
                for e3, _, _ in map_atoms:
                    r3, d3 = e3[1], e3[2]
                    inv_row = env.adj_bwd[r3][b0] if d3 == +1 else env.adj_fwd[r3][b0]
                    for u in np.flatnonzero(inv_row):
                        node_to_e3.setdefault(int(u), []).append(e3)
                for e1, m1, _ in map_atoms:
                    s1 = np.flatnonzero(m1[a0])
                    if len(s1) == 0:
                        continue
                    for e2, m2, _ in map_atoms:
                        s2 = np.flatnonzero(m2[s1].any(axis=0))
                        for u in s2:
                            for e3 in node_to_e3.get(int(u), ()):
                                cand_triples.add((e1, e2, e3))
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


def synthesize_pos_pairs_v2(env, pairs, max_mean_deg=64.0, noise_tol=False):
    """Contract-frozen positive-only pair MDL synthesizer with exact pigeonhole soft-coverage MITM
    (k_req = ceil(0.8 * m), k_miss = m - k_req, anchors pairs[:k_miss + 1]) when noise_tol=True."""
    m = len(pairs)
    k_req = math.ceil(0.8 * m) if noise_tol else m
    k_miss = m - k_req
    a_arr = np.array([a for a, _ in pairs], dtype=np.int64)
    b_arr = np.array([b for _, b in pairs], dtype=np.int64)
    cands_scored = 0
    best = None

    def _consider_pairs(expr, rows_mN):
        nonlocal best
        hits = [bool(rows_mN[i, b_arr[i]]) for i in range(m)]
        n_hit = sum(hits)
        if n_hit < k_req:
            return
        degs = rows_mN.sum(axis=1)
        if float(degs.mean()) > max_mean_deg:
            return
        nll = sum(math.log2(max(int(degs[i]), 1)) if hits[i] else 10.0 for i in range(m))
        sz = env.expr_size(expr)
        cost = nll + 0.5 * sz
        key = (round(cost, 6), sz, str(expr))
        if best is None or key < best[0]:
            best = (key, expr)

    # 1. Single atoms covering >= k_req pairs
    covering_atoms = []
    seen = set()
    for expr, sz, mat, deg in env.atoms:
        rows = mat[a_arr]
        cands_scored += 1
        sig = rows.tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        if sum(bool(rows[i, b_arr[i]]) for i in range(m)) >= k_req:
            covering_atoms.append((expr, sz, rows, deg))
            _consider_pairs(expr, rows)

    # 2. Intersections of covering atoms
    for i in range(len(covering_atoms)):
        e1, _, r1, _ = covering_atoms[i]
        for j in range(i + 1, len(covering_atoms)):
            e2, _, r2, _ = covering_atoms[j]
            cands_scored += 1
            _consider_pairs(('inter', e1, e2), r1 & r2)

    # 3 & 4. 2-hop & 3-hop MITM compositions unioned over pigeonhole anchors pairs[:k_miss + 1]
    dir_atoms = env.sparse_dir_atoms
    if dir_atoms:
        anchor_pairs = pairs[:min(m, k_miss + 1)]
        cand2 = set()
        for a0, b0 in anchor_pairs:
            node_to_e2 = {}
            for e2, _, _ in dir_atoms:
                r2, d2 = e2[1], e2[2]
                inv_row = env.adj_bwd[r2][b0] if d2 == +1 else env.adj_fwd[r2][b0]
                for u in np.flatnonzero(inv_row):
                    node_to_e2.setdefault(int(u), []).append(e2)
            for e1, m1, _ in dir_atoms:
                for u in np.flatnonzero(m1[a0]):
                    for e2 in node_to_e2.get(int(u), ()):
                        cand2.add((e1, e2))
        for e1, e2 in sorted(cand2):
            cands_scored += 1
            comp = env.eval_rows(('comp', e1, e2), a_arr)
            _consider_pairs(('comp', e1, e2), comp)

        map_atoms = [(e, mat, deg) for e, mat, deg in dir_atoms if deg <= 2.5]
        cand3 = set()
        for a0, b0 in anchor_pairs:
            node_to_e3 = {}
            for e3, _, _ in map_atoms:
                r3, d3 = e3[1], e3[2]
                inv_row = env.adj_bwd[r3][b0] if d3 == +1 else env.adj_fwd[r3][b0]
                for u in np.flatnonzero(inv_row):
                    node_to_e3.setdefault(int(u), []).append(e3)
            for e1, m1, _ in map_atoms:
                s1 = np.flatnonzero(m1[a0])
                if len(s1) == 0:
                    continue
                for e2, m2, _ in map_atoms:
                    s2 = np.flatnonzero(m2[s1].any(axis=0))
                    for u in s2:
                        for e3 in node_to_e3.get(int(u), ()):
                            cand3.add((e1, e2, e3))
        if m >= 2 and not noise_tol:
            a1, b1 = int(a_arr[1]), int(b_arr[1])
            cand3 = [t for t in sorted(cand3)
                     if len(s1 := np.flatnonzero(env.atom_map[t[0]][a1])) > 0
                     and len(s2 := np.flatnonzero(env.atom_map[t[1]][s1].any(axis=0))) > 0
                     and bool(env.atom_map[t[2]][s2, b1].any())]
        else:
            cand3 = sorted(cand3)
        for e1, e2, e3 in cand3:
            cands_scored += 1
            comp = env.eval_rows(('comp', e1, e2, e3), a_arr)
            _consider_pairs(('comp', e1, e2, e3), comp)

    return (best[1] if best else None), {'candidates_scored': cands_scored}


def eval_part_c_regime_v2(pack, active_rels, regime, noise_tol, seed, seed_offset, run_naive=False, run_pairs=True):
    Rn = pack['Rn']
    nr = Rn.shape[0]
    gt_rels = list(range(nr)) if regime == 'f08' else [0, 1, 2, 3, 12, 17, 20, 21, 22, 23, 24, 25]
    gt_env = P.CombinatorEnv(Rn, Rn.transpose(0, 2, 1), gt_rels)
    mod_env = P.CombinatorEnv(pack['pred_fwd'].numpy(), pack['pred_bwd'].numpy(), active_rels)
    # Use contract target counts
    old_nt = P.N_TARGETS_PER_CLASS
    P.N_TARGETS_PER_CLASS = N_TARGETS_PER_CLASS
    targets = P.build_target_suite(Rn, gt_env, regime=regime, seed=seed)
    P.N_TARGETS_PER_CLASS = old_nt

    rng = np.random.default_rng(seed * 100 + seed_offset)
    target_splits = []
    for t in targets:
        perm = rng.permutation(N)
        train_pool = perm[:max(M_ROWS_LIST) + 20]
        test_idx = np.sort(perm[max(M_ROWS_LIST) + 20:max(M_ROWS_LIST) + 20 + N_HELD_OUT_C])
        target_splits.append((train_pool, test_idx))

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
                nonempty = [int(u) for u in train_pool if t['mat'][u].any()]
                src = np.array(nonempty[:m] if len(nonempty) >= m else train_pool[:m], dtype=np.int64)
                t0 = time.perf_counter()
                expr, st = synthesize_told_rows_v2(env, src, t['mat'][src], method=synth_meth, noise_tol=use_ntol)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if expr is None:
                    abstained, ho_f1, ho_ex = True, 0.0, 0.0
                else:
                    abstained = False
                    pred_ho = env.eval_rows(expr, test_idx)
                    ho_f1, ho_ex = P.rows_f1_exact(pred_ho, t['mat'][test_idx])
                by_cls.setdefault(t['cls'], []).append({
                    'abstained': abstained, 'ho_f1': ho_f1, 'ho_exact': ho_ex,
                    'cands': st['candidates_scored'], 'ms': dt_ms,
                })
            cls_agg = {}; cls_ms = {}
            rep_f1, rep_ex, rep_abs, rep_cands, rep_ms = [], [], [], [], []
            nc_f1, nc_ex = [], []  # non-closure 5 classes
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
                    rep_abs.append(agg['abstain_rate']); rep_cands.append(agg['mean_candidates_scored'])
                    rep_ms.append(cls_ms[cls])
                    if cls != 'closure':
                        nc_f1.append(agg['held_out_f1']); nc_ex.append(agg['held_out_exact'])
            told_results[meth][str(m)] = {
                'by_class': cls_agg,
                'macro_representable': {
                    'held_out_f1': float(np.mean(rep_f1)), 'held_out_exact': float(np.mean(rep_ex)),
                    'abstain_rate': float(np.mean(rep_abs)), 'mean_candidates_scored': float(np.mean(rep_cands)),
                },
                'macro_non_closure': {
                    'held_out_f1': float(np.mean(nc_f1)), 'held_out_exact': float(np.mean(nc_ex)),
                },
                'unrep_false_accept_rate': 1.0 - cls_agg['unrep']['abstain_rate'],
            }
            told_timings[meth][str(m)] = {'by_class_mean_ms': cls_ms, 'macro_mean_ms': float(np.mean(rep_ms))}

    pair_results = pair_timings = None
    if run_pairs:
        pair_classes = {'comp2', 'comp3', 'inter', 'unrep'}
        pair_results, pair_timings = {}, {}
        for meth, env, use_ntol in (('mitm_mdl', mod_env, noise_tol), ('oracle_mdl', gt_env, False)):
            pair_results[meth], pair_timings[meth] = {}, {}
            for m in M_PAIRS_LIST:
                by_cls = {}
                for t, (train_pool, test_idx) in zip(targets, target_splits):
                    if t['cls'] not in pair_classes:
                        continue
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
                    expr, st = synthesize_pos_pairs_v2(env, pairs, max_mean_deg=64.0, noise_tol=use_ntol)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if expr is None:
                        abstained, ho_f1, ho_ex = True, 0.0, 0.0
                    else:
                        abstained = False
                        pred_ho = env.eval_rows(expr, test_idx)
                        ho_f1, ho_ex = P.rows_f1_exact(pred_ho, t['mat'][test_idx])
                    by_cls.setdefault(t['cls'], []).append({
                        'abstained': abstained, 'ho_f1': ho_f1, 'ho_exact': ho_ex,
                        'cands': st['candidates_scored'], 'ms': dt_ms,
                    })
                cls_agg = {}; cls_ms = {}; rep_f1, rep_ex = [], []
                for cls, recs in by_cls.items():
                    agg = {
                        'n': len(recs),
                        'abstain_rate': float(np.mean([r['abstained'] for r in recs])),
                        'held_out_f1': float(np.mean([r['ho_f1'] for r in recs])),
                        'held_out_exact': float(np.mean([r['ho_exact'] for r in recs])),
                        'mean_candidates_scored': float(np.mean([r['cands'] for r in recs])),
                    }
                    cls_agg[cls] = agg; cls_ms[cls] = float(np.mean([r['ms'] for r in recs]))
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


def eval_part_c_seed(pack05, pack08, trust05, seed):
    t0, c0 = time.perf_counter(), time.process_time()
    nr = pack08['R'].shape[0]
    trusted_05 = [r for r in range(nr) if trust05[r]]
    r8, t8 = eval_part_c_regime_v2(pack08, list(range(nr)), 'f08', False, seed, 31, run_naive=True, run_pairs=True)
    r5u, t5u = eval_part_c_regime_v2(pack05, list(range(nr)), 'f05', True, seed, 32, run_naive=False, run_pairs=False)
    r5g, t5g = eval_part_c_regime_v2(pack05, trusted_05, 'f05', True, seed, 32, run_naive=False, run_pairs=True)
    return {'f08_all26_exact': r8, 'f05_ungated_all26_ntol': r5u, 'f05_rel_gated_ntol': r5g}, {
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
        'regimes': {'f08_all26_exact': t8, 'f05_ungated_all26_ntol': t5u, 'f05_rel_gated_ntol': t5g}}


# ---------------------------------------------------------------- frozen readings & decision rules

def evaluate_readings(per_seed):
    seeds = sorted(per_seed.keys())
    ns = len(seeds)
    min_seeds_4 = 1 if ns == 1 else 4

    # --- R1: Relation-level gating ---
    r1_acc = [per_seed[s]['part_a']['gate_classification']['rel_piou_top2_full']['f05_acc'] for s in seeds]
    r1_auroc_sg = [per_seed[s]['part_a']['separation_f05']['s_gate_top2_full']['auroc'] for s in seeds]
    r1_auroc_raw = [per_seed[s]['part_a']['separation_f05']['p_iou_top2_raw']['auroc'] for s in seeds]
    r1_fp_red = [per_seed[s]['part_a']['reading3_summary']['rel_piou_top2_full']['mixed_fp_reduction_mean'] for s in seeds]
    r1_ret = [per_seed[s]['part_a']['reading3_summary']['rel_piou_top2_full']['perm_retention_mean'] for s in seeds]
    r1_joint = sum(int(f >= 0.85 and r >= 0.95) for f, r in zip(r1_fp_red, r1_ret))
    r1_fa8 = [per_seed[s]['part_a']['reading3_summary']['rel_piou_top2_full']['false_abstain_819'] for s in seeds]
    r1_p256_agree = [per_seed[s]['part_a']['probe_stability']['f05_decision_agreement'] for s in seeds]
    r1_pass = (float(np.mean(r1_acc)) >= 0.92 and float(np.mean(r1_auroc_sg)) >= 0.98
               and float(np.mean(r1_fp_red)) >= 0.85 and float(np.mean(r1_ret)) >= 0.95
               and r1_joint >= min_seeds_4 and float(np.mean(r1_fa8)) <= 0.01)

    # Comparators for R1 (v3_margin_pos, base_margin_pos)
    r1_comps = {}
    for gname, s_key in (('v3_margin_pos', 'v3_margin_pos'), ('base_margin_pos', 'base_margin_pos')):
        c_acc = [per_seed[s]['part_a']['gate_classification'][gname]['f05_acc'] for s in seeds]
        c_au = [per_seed[s]['part_a']['separation_f05'][s_key]['auroc'] for s in seeds]
        c_fp = [per_seed[s]['part_a']['reading3_summary'][gname]['mixed_fp_reduction_mean'] for s in seeds]
        c_rt = [per_seed[s]['part_a']['reading3_summary'][gname]['perm_retention_mean'] for s in seeds]
        c_jt = sum(int(f >= 0.85 and r >= 0.95) for f, r in zip(c_fp, c_rt))
        c_fa8_vals = [per_seed[s]['part_a']['reading3_summary'][gname]['false_abstain_819'] for s in seeds]
        c_fa8 = float(np.mean(c_fa8_vals)) if all(v is not None for v in c_fa8_vals) else None
        r1_comps[gname] = {
            'f05_acc_mean': float(np.mean(c_acc)), 'auroc_mean': float(np.mean(c_au)),
            'mixed_fp_red_mean': float(np.mean(c_fp)), 'perm_ret_mean': float(np.mean(c_rt)),
            'joint_chain_pass_seeds': c_jt, 'false_abstain_819_mean': c_fa8,
            'passes_all_r1_bars': (float(np.mean(c_acc)) >= 0.92 and float(np.mean(c_au)) >= 0.98
                                   and float(np.mean(c_fp)) >= 0.85 and float(np.mean(c_rt)) >= 0.95
                                   and c_jt >= min_seeds_4 and (c_fa8 is None or c_fa8 <= 0.01)),
        }

    r1 = {
        'f05_acc_mean': float(np.mean(r1_acc)), 's_gate_auroc_mean': float(np.mean(r1_auroc_sg)),
        'raw_piou_auroc_mean': float(np.mean(r1_auroc_raw)),
        'mixed_fp_red_mean': float(np.mean(r1_fp_red)), 'perm_ret_mean': float(np.mean(r1_ret)),
        'joint_chain_pass_seeds': r1_joint, 'false_abstain_819_mean': float(np.mean(r1_fa8)),
        'p256_agreement_mean': float(np.mean(r1_p256_agree)),
        'comparators': r1_comps, 'pass': bool(r1_pass),
    }

    # --- R2: f=0.8 bidirectional search ---
    b2_misses = sum(per_seed[s]['checkpoints'][f]['sanity']['miss_fwd'] + per_seed[s]['checkpoints'][f]['sanity']['miss_bwd']
                    for s in seeds for f in ('f0.05', 'f0.8'))
    b12_ok = True
    b12_summary = {}
    for bk, depths in (('B1_f08_wide_sparse', ('2', '3')), ('B2_f08_narrow_perm_scaling', ('2', '3', '4', '5'))):
        b12_summary[bk] = {}
        for d in depths:
            vals = [per_seed[s]['part_b'][bk][d]['bidir_pohl']['valid_proof_rate'] for s in seeds]
            fps = [per_seed[s]['part_b'][bk][d]['bidir_pohl']['false_proof_rate'] for s in seeds]
            cp = [per_seed[s]['part_b'][bk][d]['bidir_pohl']['mean_pair_checks'] for s in seeds]
            cf = [per_seed[s]['part_b'][bk][d]['forward_bfs']['mean_pair_checks'] for s in seeds]
            sp_ratio = float(np.mean(cf) / max(np.mean(cp), 1e-9))
            b12_summary[bk][d] = {
                'valid_mean': float(np.mean(vals)), 'valid_min_seed': float(min(vals)),
                'fp_mean': float(np.mean(fps)), 'pohl_checks_mean': float(np.mean(cp)),
                'fwd_checks_mean': float(np.mean(cf)), 'check_speedup': sp_ratio,
            }
            if float(np.mean(vals)) < 0.99 or float(np.mean(fps)) > 0.01 or min(vals) < 0.96:
                b12_ok = False
    b1_d3_sp = b12_summary['B1_f08_wide_sparse']['3']['check_speedup']
    b2_d4_sp = b12_summary['B2_f08_narrow_perm_scaling']['4']['check_speedup']
    b2_d5_sp = b12_summary['B2_f08_narrow_perm_scaling']['5']['check_speedup']
    b5_fp = float(np.mean([per_seed[s]['part_b']['B5_f08_unreachable_control']['bidir_pohl_d3']['false_proof_rate'] for s in seeds]))
    b3_val = [per_seed[s]['part_b']['B3_f08_mixed_sparse_dense']['op_lazy_cost_bidir_all26']['valid_proof_rate'] for s in seeds]
    b3_den = [per_seed[s]['part_b']['B3_f08_mixed_sparse_dense']['op_lazy_cost_bidir_all26']['uses_dense_rel_rate'] for s in seeds]
    b3_chk = [per_seed[s]['part_b']['B3_f08_mixed_sparse_dense']['op_lazy_cost_bidir_all26']['mean_pair_checks'] for s in seeds]
    b3_ok = (float(np.mean(b3_val)) >= 0.99 and min(b3_val) >= 0.96 and float(np.mean(b3_den)) <= 0.05 and float(np.mean(b3_chk)) <= 150.0)
    r2_pass = (b2_misses == 0 and b12_ok and b1_d3_sp >= 10.0 and b2_d4_sp >= 8.0 and b2_d5_sp >= 8.0 and b5_fp == 0.0 and b3_ok)
    r2 = {
        'b2_inter_total_misses': b2_misses, 'b1_b2_summary': b12_summary,
        'b3_op_lazy': {'valid_mean': float(np.mean(b3_val)), 'valid_min_seed': float(min(b3_val)),
                       'dense_rate_mean': float(np.mean(b3_den)), 'checks_mean': float(np.mean(b3_chk))},
        'b5_false_proof_mean': b5_fp, 'pass': bool(r2_pass),
    }

    # --- R3: f=0.05 search safety (d2 and d3 individually + d4 margin diagnostic) ---
    r3_by_d = {}
    r3_ok = True
    for d in ('2', '3'):
        u_fp = [per_seed[s]['part_b']['B4_f05_search_safety']['by_depth'][d]['ungated_bidir_pohl']['false_proof_rate'] for s in seeds]
        g_fp = [per_seed[s]['part_b']['B4_f05_search_safety']['by_depth'][d]['rel_gated_bidir_pohl']['false_proof_rate'] for s in seeds]
        g_val = [per_seed[s]['part_b']['B4_f05_search_safety']['by_depth'][d]['rel_gated_bidir_pohl']['valid_proof_rate'] for s in seeds]
        pr_val = [per_seed[s]['part_b']['B4_f05_search_safety']['by_depth'][d]['per_row_iou_bidir_pohl']['valid_proof_rate'] for s in seeds]
        fp_red = 1.0 - float(np.mean(g_fp)) / max(float(np.mean(u_fp)), 1e-9)
        val_seeds = sum(int(v >= 0.75) for v in g_val)
        r3_by_d[d] = {
            'ungated_fp_mean': float(np.mean(u_fp)), 'rel_gated_fp_mean': float(np.mean(g_fp)),
            'fp_reduction': float(fp_red), 'rel_gated_valid_mean': float(np.mean(g_val)),
            'rel_gated_valid_ge_075_seeds': val_seeds, 'per_row_valid_mean': float(np.mean(pr_val)),
            'valid_gain_vs_per_row': float(np.mean(g_val) - np.mean(pr_val)),
        }
        if fp_red < 0.70 or val_seeds < min_seeds_4:
            r3_ok = False
    if r3_by_d['3']['valid_gain_vs_per_row'] < 0.30:
        r3_ok = False
    # d4 diagnostic: rel_gated_margin_bidir vs rel_gated_bidir_pohl
    d4_g_fp = float(np.mean([per_seed[s]['part_b']['B4_f05_search_safety']['by_depth']['4']['rel_gated_bidir_pohl']['false_proof_rate'] for s in seeds]))
    d4_m_fp = float(np.mean([per_seed[s]['part_b']['B4_f05_search_safety']['by_depth']['4']['rel_gated_margin_bidir']['false_proof_rate'] for s in seeds]))
    d4_g_v = float(np.mean([per_seed[s]['part_b']['B4_f05_search_safety']['by_depth']['4']['rel_gated_bidir_pohl']['valid_proof_rate'] for s in seeds]))
    d4_m_v = float(np.mean([per_seed[s]['part_b']['B4_f05_search_safety']['by_depth']['4']['rel_gated_margin_bidir']['valid_proof_rate'] for s in seeds]))
    r3 = {
        'by_depth': r3_by_d,
        'd4_margin_diagnostic': {
            'rel_gated_fp_mean': d4_g_fp, 'margin_bidir_fp_mean': d4_m_fp, 'fp_drop': float(d4_g_fp - d4_m_fp),
            'rel_gated_valid_mean': d4_g_v, 'margin_bidir_valid_mean': d4_m_v,
            'meets_diag_bar': bool((d4_g_fp - d4_m_fp) >= 0.15 and d4_m_v >= d4_g_v),
        },
        'pass': bool(r3_ok),
    }

    # --- R4: Combinator induction ---
    def _c8(meth, m, key):
        return float(np.mean([per_seed[s]['part_c']['f08_all26_exact']['told_row_interface'][meth][m][key]
                              if key == 'unrep_false_accept_rate'
                              else per_seed[s]['part_c']['f08_all26_exact']['told_row_interface'][meth][m]['macro_representable'][key]
                              for s in seeds]))

    c8_f1_3 = _c8('mitm_oe', '3', 'held_out_f1')
    c8_fa_3 = _c8('mitm_oe', '3', 'unrep_false_accept_rate')
    c8_cands_3 = _c8('mitm_oe', '3', 'mean_candidates_scored')
    c8_naive_cands_3 = _c8('naive_enum', '3', 'mean_candidates_scored')
    c8_sp_f1_3 = _c8('single_primitive', '3', 'held_out_f1')
    c8_pair_f1_5 = float(np.mean([per_seed[s]['part_c']['f08_all26_exact']['pos_pair_mdl_interface']['mitm_mdl']['5']['macro_representable']['held_out_f1'] for s in seeds]))
    c8_pair_fa_5 = float(np.mean([per_seed[s]['part_c']['f08_all26_exact']['pos_pair_mdl_interface']['mitm_mdl']['5']['unrep_false_accept_rate'] for s in seeds]))
    r4_f08_pass = (c8_f1_3 >= 0.98 and c8_fa_3 <= 0.02 and (c8_naive_cands_3 / max(c8_cands_3, 1e-9)) >= 20.0
                   and c8_sp_f1_3 <= 0.05 and c8_pair_f1_5 >= 0.95 and c8_pair_fa_5 <= 0.02)

    m10_key = '5' if SMOKE else '10'
    c5_nc_3 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['told_row_interface']['mitm_oe']['3']['macro_non_closure']['held_out_f1'] for s in seeds]))
    c5_nc_5 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['told_row_interface']['mitm_oe']['5']['macro_non_closure']['held_out_f1'] for s in seeds]))
    c5_nc_10 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['told_row_interface']['mitm_oe'][m10_key]['macro_non_closure']['held_out_f1'] for s in seeds]))
    c5_fa_5 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['told_row_interface']['mitm_oe']['5']['unrep_false_accept_rate'] for s in seeds]))
    c5_cl_5 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['told_row_interface']['mitm_oe']['5']['by_class']['closure']['held_out_f1'] for s in seeds]))
    c5_pair_f1_5 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['pos_pair_mdl_interface']['mitm_mdl']['5']['macro_representable']['held_out_f1'] for s in seeds]))
    c5_pair_fa_5 = float(np.mean([per_seed[s]['part_c']['f05_rel_gated_ntol']['pos_pair_mdl_interface']['mitm_mdl']['5']['unrep_false_accept_rate'] for s in seeds]))
    r4_f05_pass = (c5_nc_5 >= 0.85 and c5_fa_5 <= 0.05 and (c5_nc_10 - c5_nc_3) >= -0.03
                   and c5_pair_f1_5 >= 0.85 and c5_pair_fa_5 <= 0.05)

    r4 = {
        'f08': {
            'told_m3_f1': c8_f1_3, 'told_m3_unrep_fa': c8_fa_3,
            'cand_speedup_vs_naive': float(c8_naive_cands_3 / max(c8_cands_3, 1e-9)),
            'single_prim_m3_f1': c8_sp_f1_3, 'pair_m5_f1': c8_pair_f1_5, 'pair_m5_unrep_fa': c8_pair_fa_5,
            'pass': bool(r4_f08_pass),
        },
        'f05_rel_gated': {
            'told_m3_non_closure_f1': c5_nc_3, 'told_m5_non_closure_f1': c5_nc_5,
            f'told_m{m10_key}_non_closure_f1': c5_nc_10, 'monotonic_diff_3_to_10': float(c5_nc_10 - c5_nc_3),
            'told_m5_unrep_fa': c5_fa_5, 'told_m5_closure_f1_diag': c5_cl_5,
            'pair_m5_f1': c5_pair_f1_5, 'pair_m5_unrep_fa': c5_pair_fa_5,
            'pass': bool(r4_f05_pass),
        },
        'pass': bool(r4_f08_pass and r4_f05_pass),
    }

    all_pass = r1['pass'] and r2['pass'] and r3['pass'] and r4['pass']
    f08_pass = r2['pass'] and r4['f08']['pass']
    decision = 'TRACK1_CONFIRMED' if all_pass else ('PARTIAL_F08_CONFIRMED' if f08_pass else 'NOT_CONFIRMED')
    return {'R1_relation_gating': r1, 'R2_f08_search': r2, 'R3_f05_search_safety': r3,
            'R4_combinator_induction': r4, 'decision': decision}


# ---------------------------------------------------------------- main

def main():
    torch.set_num_threads(1)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    git_meta = git_info()
    contract_sha = sha256_file(CONTRACT_DOC)
    runner_sha = sha256_file(__file__)
    exp_shas = expected_ck_shas()

    print(f'[{NAME}] seeds={SEEDS} smoke={SMOKE} torch={torch.__version__} threads={torch.get_num_threads()}', flush=True)
    per_seed_sci = {}
    per_seed_rt = {}

    for seed in SEEDS:
        ts0, cs0 = time.perf_counter(), time.process_time()
        pack05 = load_views3_confirm('0.05', seed, exp_shas[f'f0.05-s{seed}'])
        pack08 = load_views3_confirm('0.8', seed, exp_shas[f'f0.8-s{seed}'])
        probe_rt = live_probe_timing(pack05['cv_fwd'], pack05['cv_bwd'], pack05['w'], seed) if seed == SEEDS[0] else None

        part_a, rt_a = eval_part_a_seed(pack05, pack08, seed)
        part_b, rt_b = eval_part_b_seed(pack05, pack08, part_a['trust_mask_05']['rel_piou_top2_full'],
                                        seed, run_live=(seed == SEEDS[0]))
        part_c, rt_c = eval_part_c_seed(pack05, pack08, part_a['trust_mask_05']['rel_piou_top2_full'], seed)

        per_seed_sci[str(seed)] = {
            'seed': seed,
            'checkpoints': {
                'f0.05': {'file': pack05['ck_file'], 'sha256': pack05['ck_sha'], 'bytes': pack05['ck_bytes'],
                          'sanity': pack05['sanity']},
                'f0.8': {'file': pack08['ck_file'], 'sha256': pack08['ck_sha'], 'bytes': pack08['ck_bytes'],
                         'sanity': pack08['sanity']},
            },
            'part_a': part_a, 'part_b': part_b, 'part_c': part_c,
        }
        per_seed_rt[str(seed)] = {
            'compile_f0.05': {'wall_seconds': pack05['compile_wall_seconds'], 'cpu_seconds': pack05['compile_cpu_seconds']},
            'compile_f0.8': {'wall_seconds': pack08['compile_wall_seconds'], 'cpu_seconds': pack08['compile_cpu_seconds']},
            'load_f0.05': {'wall_seconds': pack05['load_wall_seconds'], 'cpu_seconds': pack05['load_cpu_seconds']},
            'load_f0.8': {'wall_seconds': pack08['load_wall_seconds'], 'cpu_seconds': pack08['load_cpu_seconds']},
            'live_probe_m256': {'wall_seconds': probe_rt['wall_seconds'], 'cpu_seconds': probe_rt['cpu_seconds']} if probe_rt else None,
            'part_a': rt_a, 'part_b': rt_b, 'part_c': rt_c,
            'seed_wall_seconds': time.perf_counter() - ts0, 'seed_cpu_seconds': time.process_time() - cs0,
        }

        r1a = part_a['gate_classification']['rel_piou_top2_full']['f05_acc']
        r1r = part_a['reading3_summary']['rel_piou_top2_full']
        b3c = part_b['B3_f08_mixed_sparse_dense']['op_lazy_cost_bidir_all26']['mean_pair_checks']
        b4_3 = part_b['B4_f05_search_safety']['by_depth']['3']['rel_gated_bidir_pohl']
        b4_4m = part_b['B4_f05_search_safety']['by_depth']['4']['rel_gated_margin_bidir']
        c8_3 = part_c['f08_all26_exact']['told_row_interface']['mitm_oe']['3']['macro_representable']['held_out_f1']
        c5_5 = part_c['f05_rel_gated_ntol']['told_row_interface']['mitm_oe']['5']['macro_non_closure']['held_out_f1']
        print(f'seed={seed} ({per_seed_rt[str(seed)]["seed_wall_seconds"]:.1f}s) | '
              f'R1 acc={r1a:.3f} fpR={r1r["mixed_fp_reduction_mean"]*100:.1f}% ret={r1r["perm_retention_mean"]*100:.1f}% fa8={r1r["false_abstain_819"]:.4f} | '
              f'B3 chk={b3c:.1f} B4d3 v/fp={b4_3["valid_proof_rate"]:.3f}/{b4_3["false_proof_rate"]:.3f} '
              f'B4d4m={b4_4m["valid_proof_rate"]:.3f}/{b4_4m["false_proof_rate"]:.3f} | '
              f'C8m3={c8_3:.3f} C5m5nc={c5_5:.3f}', flush=True)

        # Free per-seed temporary float64 matrices cleanly
        del pack05, pack08
        gc.collect()

    readings = evaluate_readings(per_seed_sci)
    print(f'DECISION: {readings["decision"]} | R1={readings["R1_relation_gating"]["pass"]} '
          f'R2={readings["R2_f08_search"]["pass"]} R3={readings["R3_f05_search_safety"]["pass"]} '
          f'R4={readings["R4_combinator_induction"]["pass"]}', flush=True)

    sci = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'dimensions': {'N': N, 'R': 26, 'K': K, 'H': H, 'D': D, 'V': 3},
        'thresholds': {
            'tau_rel_piou': TAU_REL_PIOU, 'tau_nl_dom': TAU_NL_DOM,
            'tau_v3_margin_pos': TAU_V3_MARGIN_POS, 'tau_base_margin_pos': TAU_BASE_MARGIN_POS,
            'tau_row_ciou': TAU_ROW_CIOU, 'm_probe': M_PROBE, 'margin_beta': MARGIN_BETA,
            'noise_tol_f1': NOISE_TOL_F1,
        },
        'per_seed': per_seed_sci,
        'readings': readings,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    sci_path = Path(f'{REPORT}.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    rt = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'contract_file': str(CONTRACT_DOC.relative_to(MI.ROOT)),
        'contract_sha256': contract_sha,
        'runner_file': 'experiments/memory_interface_v6_track1_contract.py',
        'runner_sha256': runner_sha,
        'scientific_json_gz': str(sci_path.relative_to(MI.ROOT)),
        'scientific_json_uncompressed_sha256': sci_sha,
        **git_meta,
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_count': os.cpu_count(),
            'torch_num_threads': torch.get_num_threads(), 'device': 'cpu',
            'dtype_params': 'float32', 'dtype_mixture': 'float64',
        },
        'persistent_deployment_bytes': {
            'views3_params_float32': 3_565_158,  # exact ~3.40 MiB
            'w_v3_float64': 26 * 3 * 8,
            'trust_mask_bytes': 4,
            'op_mean_deg_float32': 52 * 4,
            'macro_ast_bytes_estimate_per_macro': 128,
            'optimizer_or_replay_bytes': 0,
        },
        'per_seed': per_seed_rt,
        'total_wall_seconds': time.perf_counter() - t_all0,
        'total_process_cpu_seconds': time.process_time() - c_all0,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_cuda_bytes': None,
    }
    rt_path = Path(f'{REPORT}-runtime.json')
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.name} (sha256={sci_sha[:12]}) and {rt_path.name} in {rt["total_wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
