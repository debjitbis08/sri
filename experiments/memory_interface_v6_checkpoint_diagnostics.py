"""Zero-training checkpoint diagnostics (Step 2): docs/memory-interface-v6-checkpoint-diagnostics.md.

Evaluates the 10 frozen checkpoints saved by memory-interface-v6-interface-contract (seeds 551-555, f = 0.05 and 0.8)
with zero new training:
  Block A  Head-query threshold proposers (B2-union, B2-major, B2-inter) vs. Snap (plain-co, noisy-co):
           candidate counts |C(i)|, float32 rounding check (eps = 0 and 1e-4), chain pair checks, latency timing.
  Block B  Code ranks, told-source/target nullspaces, dual-sided unreachable-direction energy, code-restricted
           (U^T A U) and raw (64x64) operator spectra, stacked-operator spectra, and basis alignment vs. chance.
  Block C  Column reads of the forward relation (M^T / Q^T): transpose sanity check, backward proposer counts (b_-)
           and recall, reversed map/set chains (explicit composed-converse ground truth), and combinator proposer cost.
  Block D  Monotone fixed-point closure (R*) via semi-naive frontier BFS: ground-truth triviality screen first, then
           exact untold-start audit across all 26 relations + live-execution timing check.
  Block E  Direct check of the noisy-co 51-row branch-spreading hypothesis on untold perm/map veto misses.

Usage:
  NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_checkpoint_diagnostics
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_checkpoint_diagnostics
"""
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_interface_contract as IC
from experiments import memory_interface_v6_snap_pilot as SP

SW, P5, P2, MI, TF, DUR = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.DUR
N, K, H, D, VIEWS = SP.N, SP.K, SP.H, SP.D, SP.VIEWS
SMOKE = MI.SMOKE
NAME = 'memory-interface-v6-checkpoint-diagnostics' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME
IC_REPORT = MI.ROOT / 'reports' / 'memory-interface-v6-interface-contract.json.gz'
SEEDS = (551,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '551,552,553,554,555').split(','))
FRACS = ('0.05', '0.8')
ARMS = ('plain-co', 'noisy-co')
EPSILONS = (0.0, 1e-4)
LIVE_SHARE = SP.LIVE_SHARE

# Fixed Block C2 combinator suite (relation indices in v6's 26-relation world)
C2_INTERSECTIONS = [
    ('class_lin_cap_par', 20, 21), ('order_bin_cap_gauss', 24, 25),
    ('ball1_cap_class_lin', 22, 20), ('ball2_cap_order_bin', 23, 24),
    ('perm_map_cap_ball2', 0, 23), ('parity_map_cap_order_bin', 4, 24),
    ('perm_u1_cap_u2', 12, 17), ('parity_u1_cap_u2', 13, 15), ('cond_u1_cap_u2', 14, 16),
]
C2_UNIONS = [
    ('perm_cup_parity_map', 0, 4), ('perm_cup_cond_map', 0, 8), ('parity_cup_cond_map', 4, 8),
    ('ball1_cup_perm_map', 22, 0), ('class_lin_cup_par', 20, 21),
]
C2_DIFFS = [
    ('order_bin_diff_gauss', 24, 25), ('class_lin_diff_par', 20, 21),
    ('ball2_diff_ball1', 23, 22), ('ball2_diff_perm_map', 23, 0),
]
D_LIVE_RELS = (0, 4, 8, 12, 24, 25)


def sync():
    if MI.DEV.type == 'cuda':
        torch.cuda.synchronize()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- compiled views & helpers

def compile_M(view):
    """Exact contraction M_{r,k} = sum_h (c_f B_h + c_b B_h^T) of shape (R, K, D, D) in float32."""
    c = view.kcode
    return (torch.einsum('rkh,hde->rkde', c[..., :H], view.B) +
            torch.einsum('rkh,hed->rkde', c[..., H:], view.B)).contiguous()


class CompiledView:
    """Drop-in eval-mode replacement for SP.View using pre-materialised M (R, K, D, D) and cached E (N, D)."""

    def __init__(self, E, M, b):
        self.E, self.M, self.b = E, M, b

    def branch_scores(self, rel, src):
        """Returns (K, S, N) float32 branch scores for one int rel and src indices."""
        q = torch.einsum('kde,se->ksd', self.M[rel], self.E[src])
        return torch.einsum('ksd,cd->ksc', q, self.E) + self.b[rel][:, None, None]

    def logits(self, rel, src, cand=None):
        if cand is None:
            if isinstance(rel, int):
                return torch.logsumexp(self.branch_scores(rel, src), dim=0)
            r = torch.as_tensor(rel, device=self.E.device)
            q = torch.einsum('rkde,se->rksd', self.M[r], self.E[src])
            s = torch.einsum('rksd,cd->rksc', q, self.E) + self.b[r][:, :, None, None]
            return torch.logsumexp(s, dim=1)
        q = torch.einsum('kde,se->ksd', self.M[rel], self.E[src])
        s = torch.einsum('ksd,scd->ksc', q, self.E[cand])
        return torch.logsumexp(s + self.b[rel][:, None, None], dim=0)

    def transposed(self):
        return CompiledView(self.E, self.M.transpose(-1, -2).contiguous(), self.b)


def load_checkpoint(tag, seed, expected_sha):
    R, P2.KINDS, chains, starts, told_world = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'chain told rows differ from world told mask'
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-interface-contract' / 'states' / f'f{tag}-s{seed}.pt'
    actual_sha = sha256_file(ck_path)
    assert actual_sha == expected_sha, f'SHA mismatch for {ck_path}: {actual_sha} != {expected_sha}'
    ck = torch.load(ck_path, map_location=MI.DEV, weights_only=True)
    nr = R.shape[0]
    z = P2.Routed(nr, seed + 1000, False).z.to(MI.DEV)
    views = []
    for j, v in enumerate(VIEWS):
        m = SP.View(v, z, nr, seed + 1000 + 100 * j).to(MI.DEV)
        m.load_state_dict(ck['views'][j])
        m.eval()
        views.append(m)
    w = ck['w'].to(MI.DEV)
    snaps = {}
    for arm in ARMS:
        ms = SP.make_snaps(nr, seed + 1000, arm == 'noisy-co')
        for j, s in enumerate(ms):
            s.load_state_dict(ck['snaps'][arm]['snaps'][j])
            s.eval()
        snaps[arm] = (ms, ck['snaps'][arm]['w'].to(MI.DEV))
    t0 = time.perf_counter()
    sync()
    Es = [m.E.detach() for m in views]
    Ms = [compile_M(m).detach() for m in views]
    sync()
    compile_s = time.perf_counter() - t0
    cviews = [CompiledView(E, M, m.kbias.detach()) for E, M, m in zip(Es, Ms, views)]
    # Sanity check CompiledView matches SP.View
    src_chk = torch.arange(16, device=MI.DEV)
    with torch.no_grad():
        max_cv_diff = max(float((cviews[j].logits(0, src_chk) - views[j].logits(0, src_chk)).abs().max())
                          for j in range(len(views)))
    assert max_cv_diff < 1e-3, f'CompiledView mismatch: {max_cv_diff}'
    return {'R': R.to(MI.DEV), 'told': told.to(MI.DEV), 'ev': ev.to(MI.DEV), 'chains': chains, 'starts': starts,
            'views': views, 'cviews': cviews, 'Es': Es, 'Ms': Ms, 'w': w, 'snaps': snaps,
            'compile_wall_seconds': compile_s, 'compiled_max_diff': max_cv_diff, 'sha256': actual_sha}


def fam_rels():
    return SP.fam_rels()


def size_stats(arr):
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return {'mean': None, 'median': None, 'p95': None, 'max': None}
    return {'mean': float(a.mean()), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def metric_row(pred, truth):
    """Exact and F1 for bool tensors (S, N)."""
    ex = float(pred.eq(truth).all(1).float().mean())
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    f1 = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return {'exact': ex, 'f1': float(f1), 'tp': tp, 'fp': fp, 'fn': fn}


def top_retry_mask(score_2d, retry=MI.RETRY):
    """Exact per-row mask for snap-critic: (score > 0) union top-`retry` non-positive entries."""
    pos = score_2d > 0
    neg_sc = score_2d.masked_fill(pos, -float('inf'))
    k = min(retry, score_2d.shape[1])
    top_neg = neg_sc.topk(k, dim=1).indices
    out = pos.clone()
    out.scatter_(1, top_neg, True)
    # Only keep top_neg where row actually had non-positives (all-pos rows stay all-pos)
    return out


# ---------------------------------------------------------------- Block A & precomputed full graphs

def compute_all_rel_matrices(st, chunk=256):
    """For all R=26 relations and all N=1024 sources, compute exact heads-all masks, B2 candidate masks
    (at eps=0 and eps=1e-4), and Snap candidate masks/logits. Returns lightweight per-relation tensors on CPU
    for exact reuse across Blocks A, C, D."""
    R, w, cviews, Es, snaps = st['R'], st['w'], st['cviews'], st['Es'], st['snaps']
    nr = R.shape[0]
    hmix = SP.LogMixture(cviews, w)
    smixes = {arm: SP.LogMixture([SP.SnapRead(s, E) for s, E in zip(ms, Es)], sw)
              for arm, (ms, sw) in snaps.items()}
    logK = math.log(K)
    out = {'heads_pos': [], 'b2_union': {e: [] for e in EPSILONS}, 'b2_major': {e: [] for e in EPSILONS},
           'b2_inter': {e: [] for e in EPSILONS}, 'heads_ties_zero': 0,
           'snap_pos': {a: [] for a in ARMS}, 'snap_crit': {a: [] for a in ARMS},
           'snap_top8': {a: [] for a in ARMS}, 'snap_logits': {a: [] for a in ARMS},
           'heads_logits': []}
    all_src = torch.arange(N, device=MI.DEV)
    with torch.no_grad():
        for r in range(nr):
            wr = w[r].double()
            v_maj = int(wr.argmax())
            w_maj = float(wr[v_maj])
            use_maj = w_maj > 0.5
            tau_maj = math.log(2.0 * w_maj - 1.0) - logK if use_maj else None

            h_lg = torch.empty((N, N), dtype=torch.float64)
            u_m = {e: torch.empty((N, N), dtype=torch.bool) for e in EPSILONS}
            m_m = {e: torch.empty((N, N), dtype=torch.bool) for e in EPSILONS}
            s_lg = {a: torch.empty((N, N), dtype=torch.float64) for a in ARMS}
            s_cr = {a: torch.empty((N, N), dtype=torch.bool) for a in ARMS}
            s_t8 = {a: torch.empty((N, N), dtype=torch.bool) for a in ARMS}

            for lo in range(0, N, chunk):
                hi = min(N, lo + chunk)
                src = all_src[lo:hi]
                # Branch scores per view: (K, S, N) float32 -> max over K: (S, N) float64
                vmax = []
                vlgs = []
                for cv in cviews:
                    bs = cv.branch_scores(r, src)
                    vmax.append(bs.max(dim=0).values.double())
                    vlgs.append(torch.logsumexp(bs, dim=0).double())
                s_stack = torch.stack(vlgs, dim=0)  # (V, S, N)
                lw = torch.log(wr)[:, None, None]
                lg = torch.logsumexp(lw - F.softplus(-s_stack), 0) - torch.logsumexp(lw - F.softplus(s_stack), 0)
                h_lg[lo:hi] = lg.cpu()
                for e in EPSILONS:
                    cu = (vmax[0] > -logK - e) | (vmax[1] > -logK - e)
                    cm = (vmax[v_maj] > tau_maj - e) if use_maj else cu
                    u_m[e][lo:hi] = cu.cpu()
                    m_m[e][lo:hi] = cm.cpu()
                for a in ARMS:
                    sl = smixes[a].logits(r, src)
                    s_lg[a][lo:hi] = sl.cpu()
                    s_cr[a][lo:hi] = top_retry_mask(sl, MI.RETRY).cpu()
                    t8 = torch.zeros_like(sl, dtype=torch.bool)
                    t8.scatter_(1, sl.topk(min(8, N), dim=1).indices, True)
                    s_t8[a][lo:hi] = t8.cpu()

            out['heads_ties_zero'] += int((h_lg == 0).sum())
            out['heads_logits'].append(h_lg)
            out['heads_pos'].append(h_lg > 0)
            for e in EPSILONS:
                out['b2_union'][e].append(u_m[e])
                out['b2_major'][e].append(m_m[e])
                out['b2_inter'][e].append(u_m[e] & m_m[e])
            for a in ARMS:
                out['snap_logits'][a].append(s_lg[a])
                out['snap_pos'][a].append(s_lg[a] > 0)
                out['snap_crit'][a].append(s_cr[a])
                out['snap_top8'][a].append(s_t8[a])
    return out


def block_a_single_hop(st, mats):
    """Block A single-hop candidate counts, recall vs heads-all, float32 margin check, and sanity checks."""
    R_cpu, ev_cpu = st['R'].cpu().bool(), st['ev'].cpu().bool()
    frels = fam_rels()
    proposers = {}
    for e in EPSILONS:
        tag = f'eps{e:g}'
        proposers[f'b2-union/{tag}'] = mats['b2_union'][e]
        proposers[f'b2-major/{tag}'] = mats['b2_major'][e]
        proposers[f'b2-inter/{tag}'] = mats['b2_inter'][e]
    for a in ARMS:
        proposers[f'{a}/pos'] = mats['snap_pos'][a]
        proposers[f'{a}/crit'] = mats['snap_crit'][a]
        proposers[f'{a}/shortlist-top8'] = mats['snap_top8'][a]

    out = {'per_proposer': {}, 'sanity_b2_equals_heads_max_acc_diff': {}}
    for pname, pmats in proposers.items():
        fam_out = {}
        all_sizes = []
        tot_hp, tot_miss = 0, 0
        max_acc_diff = 0.0
        for fam, rels in frels.items():
            sizes = []
            f_hp, f_miss = 0, 0
            # also check verified accuracy vs heads-all for sanity
            h_ex_num, v_ex_num, n_rows = 0, 0, 0
            h_tp = h_fp = h_fn = v_tp = v_fp = v_fn = 0
            for r in rels:
                rows = ~ev_cpu[r]
                hp = mats['heads_pos'][r][rows]
                cp = pmats[r][rows]
                y = R_cpu[r][rows]
                sizes.extend(cp.sum(1).tolist())
                f_hp += int(hp.sum())
                f_miss += int((hp & ~cp).sum())
                vp = cp & hp
                h_ex_num += int(hp.eq(y).all(1).sum())
                v_ex_num += int(vp.eq(y).all(1).sum())
                n_rows += int(rows.sum())
                h_tp += int((hp & y).sum()); h_fp += int((hp & ~y).sum()); h_fn += int((~hp & y).sum())
                v_tp += int((vp & y).sum()); v_fp += int((vp & ~y).sum()); v_fn += int((~vp & y).sum())
            all_sizes.extend(sizes)
            tot_hp += f_hp; tot_miss += f_miss
            h_f1 = 1.0 if 2 * h_tp + h_fp + h_fn == 0 else 2 * h_tp / (2 * h_tp + h_fp + h_fn)
            v_f1 = 1.0 if 2 * v_tp + v_fp + v_fn == 0 else 2 * v_tp / (2 * v_tp + v_fp + v_fn)
            h_ex, v_ex = h_ex_num / max(n_rows, 1), v_ex_num / max(n_rows, 1)
            max_acc_diff = max(max_acc_diff, abs(h_ex - v_ex), abs(h_f1 - v_f1))
            fam_out[fam] = {
                'cand_size': size_stats(sizes),
                'heads_pos_total': f_hp,
                'missed_heads_pos': f_miss,
                'recall_vs_heads': 1.0 if f_hp == 0 else (f_hp - f_miss) / f_hp,
                'verified_exact': v_ex, 'verified_f1': v_f1,
                'heads_exact': h_ex, 'heads_f1': h_f1,
            }
        out['per_proposer'][pname] = {
            'by_family': fam_out,
            'overall_cand_size': size_stats(all_sizes),
            'overall_heads_pos': tot_hp,
            'overall_missed_heads_pos': tot_miss,
            'overall_recall_vs_heads': 1.0 if tot_hp == 0 else (tot_hp - tot_miss) / tot_hp,
        }
        if pname.startswith('b2-'):
            out['sanity_b2_equals_heads_max_acc_diff'][pname] = max_acc_diff
    return out


# ---------------------------------------------------------------- Chain runner (Block A & Block C1)

class DiagChainHeads:
    """Compiled two-view heads bundle for MI.run_chain supporting heads-all, snap-critic, b2-union, b2-major."""

    def __init__(self, cviews, w, eps=1e-4):
        self.cviews, self.w, self.eps = cviews, w, eps
        self.mix = SP.LogMixture(cviews, w)
        self.Es = [cv.E for cv in cviews]
        self.E = None


def hop_chunk_diag(arm, heads, pred, r, members):
    st = {'head_evals': 0, 'cand': [], 'snap': [], 'query': None}
    m = torch.tensor(members, device=MI.DEV)
    if arm == 'heads-all':
        lg = heads.mix.logits(r, m)
        st['head_evals'] = len(m) * N
        return [set(torch.nonzero(row > 0)[:, 0].tolist()) for row in lg], st
    if arm in ('b2-union', 'b2-major'):
        logK = math.log(K)
        wr = heads.w[r].double()
        v_maj = int(wr.argmax())
        w_maj = float(wr[v_maj])
        if arm == 'b2-major' and w_maj > 0.5:
            tau = math.log(2.0 * w_maj - 1.0) - logK - heads.eps
            bs = heads.cviews[v_maj].branch_scores(r, m)
            cmask = bs.max(dim=0).values.double() > tau
        else:
            cmask = torch.zeros((len(m), N), dtype=torch.bool, device=MI.DEV)
            for cv in heads.cviews:
                bs = cv.branch_scores(r, m)
                cmask |= (bs.max(dim=0).values.double() > -logK - heads.eps)
        keep = [torch.nonzero(row)[:, 0] for row in cmask]
        if all(len(x) == 0 for x in keep):
            st['cand'] = [set() for _ in keep]
            return [set() for _ in keep], st
        cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
    else:
        score = pred.logits(r, m)
        st['query'] = torch.cat([score, score.new_zeros(len(m), 1)], 1)
        pos = score > 0
        snap = [torch.nonzero(row)[:, 0] for row in pos]
        st['snap'] = [set(x.tolist()) for x in snap]
        width = min(N, int(pos.sum(1).max()) + MI.RETRY)
        top = score.topk(width).indices
        keep = [torch.cat([x, c[~torch.isin(c, x)]])[:len(x) + MI.RETRY] for x, c in zip(snap, top)]
        cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
    valid = cand >= 0
    cc = cand.clamp(min=0)
    lg = heads.mix.logits(r, m, cc)
    st['head_evals'] = int(valid.sum())
    ccl, vl, al = cc.tolist(), valid.tolist(), ((lg > 0) & valid).tolist()
    st['cand'] = [{c for c, v in zip(cr, vr) if v} for cr, vr in zip(ccl, vl)]
    return [{c for c, a in zip(cr, ar) if a} for cr, ar in zip(ccl, al)], st


def run_chains_bundle(dheads, smix, Rn, toldn, chains, starts, arms_spec, max_chains=None):
    old_hc, old_rm = MI.hop_chunk, MI.read_memory
    MI.hop_chunk = hop_chunk_diag
    MI.read_memory = SP.read_scores
    try:
        out = {}
        with torch.no_grad():
            for label, arm, pred in arms_spec:
                res_k = {}
                for kind in ('map', 'set'):
                    seqs = chains[kind][:max_chains] if max_chains else chains[kind]
                    sts = starts[kind][:max_chains] if max_chains else starts[kind]
                    res_k[kind] = [MI.run_chain(arm, dheads, pred, Rn, toldn, seq, s0) for seq, s0 in zip(seqs, sts)]
                out[label] = res_k
        return out
    finally:
        MI.hop_chunk, MI.read_memory = old_hc, old_rm


def summarize_chains(c):
    out = {}
    last = lambda arm, kind, f: float(np.mean([ch[-1][f] for ch in c[arm][kind] if ch[-1][f] is not None] or [np.nan]))
    allh = lambda arm, kind, f: [x[f] for ch in c[arm][kind] for x in ch if x[f] is not None]
    for arm in c:
        out[arm] = {
            'map_exact_d8': last(arm, 'map', 'exact'),
            'set_f1_d3': last(arm, 'set', 'f1'),
            'map_d1_checks': float(np.mean([ch[0]['head_evals_per_row'] for ch in c[arm]['map']])),
            'set_d1_checks': float(np.mean([ch[0]['head_evals_per_row'] for ch in c[arm]['set']])),
            'map_all_hops_checks': float(np.mean(allh(arm, 'map', 'head_evals_per_row'))),
            'set_all_hops_checks': float(np.mean(allh(arm, 'set', 'head_evals_per_row'))),
        }
        if arm.startswith('snap-critic'):
            fa_m, fr_m = allh(arm, 'map', 'critic_false_accept'), allh(arm, 'map', 'critic_false_reject')
            fa_s, fr_s = allh(arm, 'set', 'critic_false_accept'), allh(arm, 'set', 'critic_false_reject')
            out[arm]['map_critic_fa'] = float(np.mean(fa_m)) if fa_m else None
            out[arm]['map_critic_fr'] = float(np.mean(fr_m)) if fr_m else None
            out[arm]['set_critic_fa'] = float(np.mean(fa_s)) if fa_s else None
            out[arm]['set_critic_fr'] = float(np.mean(fr_s)) if fr_s else None
    return out


def block_a_chains(st):
    Rn, toldn = st['R'].cpu().numpy(), st['told'].cpu().numpy()
    dheads = DiagChainHeads(st['cviews'], st['w'], eps=1e-4)
    smix = {a: SP.LogMixture([SP.SnapRead(s, E) for s, E in zip(ms, st['Es'])], sw)
            for a, (ms, sw) in st['snaps'].items()}
    spec = [('heads-all', 'heads-all', None),
            ('b2-union', 'b2-union', None),
            ('b2-major', 'b2-major', None),
            ('snap-critic/plain-co', 'snap-critic', smix['plain-co']),
            ('snap-critic/noisy-co', 'snap-critic', smix['noisy-co'])]
    raw = run_chains_bundle(dheads, smix, Rn, toldn, st['chains'], st['starts'], spec,
                            max_chains=2 if SMOKE else None)
    summ = summarize_chains(raw)
    # Sanity check: B2 chains equal heads-all
    sanity = {k: {'map_diff': abs(summ[k]['map_exact_d8'] - summ['heads-all']['map_exact_d8']),
                  'set_diff': abs(summ[k]['set_f1_d3'] - summ['heads-all']['set_f1_d3'])}
              for k in ('b2-union', 'b2-major')}
    return {'summary': summ, 'sanity_b2_equals_heads': sanity}


def block_a_latency(st, n_src=128, reps=None):
    """Warmed-up single-hop latency microbenchmark on n_src untold sources across all 26 relations."""
    reps = 2 if SMOKE else (reps or 5)
    cviews, w, Es, snaps, ev = st['cviews'], st['w'], st['Es'], st['snaps'], st['ev']
    nr = w.shape[0]
    hmix = SP.LogMixture(cviews, w)
    smix_p = SP.LogMixture([SP.SnapRead(s, E) for s, E in zip(snaps['plain-co'][0], Es)], snaps['plain-co'][1])
    srcs = [torch.nonzero(~ev[r]).flatten()[:n_src] for r in range(nr)]
    logK = math.log(K)

    def run_heads_all():
        for r in range(nr):
            _ = hmix.logits(r, srcs[r]) > 0

    def run_b2_major():
        for r in range(nr):
            src = srcs[r]
            wr = w[r].double()
            v_maj = int(wr.argmax())
            w_maj = float(wr[v_maj])
            if w_maj > 0.5:
                tau = math.log(2.0 * w_maj - 1.0) - logK - 1e-4
                cm = cviews[v_maj].branch_scores(r, src).max(dim=0).values.double() > tau
            else:
                cm = (cviews[0].branch_scores(r, src).max(dim=0).values.double() > -logK - 1e-4) | \
                     (cviews[1].branch_scores(r, src).max(dim=0).values.double() > -logK - 1e-4)
            keep = [torch.nonzero(row)[:, 0] for row in cm]
            if any(len(x) > 0 for x in keep):
                cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
                _ = hmix.logits(r, src, cand.clamp(min=0)) > 0

    def run_b2_union():
        for r in range(nr):
            src = srcs[r]
            cm = (cviews[0].branch_scores(r, src).max(dim=0).values.double() > -logK - 1e-4) | \
                 (cviews[1].branch_scores(r, src).max(dim=0).values.double() > -logK - 1e-4)
            keep = [torch.nonzero(row)[:, 0] for row in cm]
            if any(len(x) > 0 for x in keep):
                cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
                _ = hmix.logits(r, src, cand.clamp(min=0)) > 0

    def run_snap_plain():
        for r in range(nr):
            src = srcs[r]
            sc = smix_p.logits(r, src)
            cm = top_retry_mask(sc, MI.RETRY)
            keep = [torch.nonzero(row)[:, 0] for row in cm]
            cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
            _ = hmix.logits(r, src, cand.clamp(min=0)) > 0

    timings = {}
    with torch.no_grad():
        for label, fn in [('heads-all_compiled', run_heads_all),
                          ('b2-union_scan_and_verify', run_b2_union),
                          ('b2-major_scan_and_verify', run_b2_major),
                          ('snap-critic_plain-co_scan_and_verify', run_snap_plain)]:
            fn(); sync()  # 1 warmup
            vals = []
            for _ in range(reps):
                sync()
                t0 = time.perf_counter()
                fn()
                sync()
                vals.append(time.perf_counter() - t0)
            timings[label] = {'reps': reps, 'n_src_per_rel': n_src, 'n_rels': nr,
                              'median_s': float(np.median(vals)), 'min_s': float(min(vals)),
                              'max_s': float(max(vals)), 'samples_s': vals}
    timings['compile_M_one_time_s'] = st['compile_wall_seconds']
    timings['disclosure'] = 'Includes dense scan, candidate gathering, padding, and compiled-head verification; excludes one-time compile_M reported separately.'
    return timings


# ---------------------------------------------------------------- Block B: Ranks, nullspaces & spectra

def svd_metrics(sv):
    s = np.asarray(sv, dtype=np.float64)
    smax = float(s[0]) if len(s) and s[0] > 0 else 0.0
    if smax == 0.0:
        return {'rank_1e5': 0, 'rank_1e3': 0, 'erank': 0.0, 'stable_rank': 0.0, 'fro': 0.0, 'nuc': 0.0, 's_max': 0.0}
    nuc = float(s.sum())
    fro2 = float((s ** 2).sum())
    p = s[s > 0] / nuc
    erank = float(math.exp(-float((p * np.log(p)).sum())))
    return {
        'rank_1e5': int((s > 1e-5 * smax).sum()),
        'rank_1e3': int((s > 1e-3 * smax).sum()),
        'erank': erank,
        'stable_rank': float(fro2 / (smax ** 2)),
        'fro': float(math.sqrt(fro2)),
        'nuc': nuc,
        's_max': smax,
    }


def ortho_basis(mat_2d, tol=1e-5):
    """Orthonormal basis for rowspan of mat_2d (M, D) in float64; returns U (D, r)."""
    if mat_2d.shape[0] == 0:
        return torch.zeros((mat_2d.shape[1], 0), dtype=torch.float64)
    _, s, vh = torch.linalg.svd(mat_2d.double(), full_matrices=False)
    r = int((s > tol * s[0]).sum()) if (len(s) > 0 and s[0] > 0) else 0
    return vh[:r].T.contiguous()


def block_b_spectra(st):
    R_cpu, told_cpu = st['R'].cpu().bool(), st['told'].cpu().bool()
    nr = R_cpu.shape[0]
    frels = fam_rels()
    rel_to_fam = {r: fam for fam, rels in frels.items() for r in rels}
    out = {'views': {}}

    with torch.no_grad():
        for j, vname in enumerate(VIEWS):
            E = st['Es'][j].cpu().double()  # (N, D)
            sv_E = torch.linalg.svdvals(E).numpy()
            E_stats = svd_metrics(sv_E)
            U = ortho_basis(E, tol=1e-5)  # (D, r_v)
            r_v = int(U.shape[1])
            P_perp_E = torch.eye(D, dtype=torch.float64) - U @ U.T

            # Per-relation told source & target span analysis (B1)
            src_gaps_1e5, src_gaps_1e3, tgt_gaps_1e5 = [], [], []
            untold_orth_fracs = []
            P_perp_Sr_res = []  # (r_v, r_v) projector inside U-space onto told-source complement
            P_perp_Tr_res = []
            for r in range(nr):
                s_idx = torch.nonzero(told_cpu[r]).flatten()
                u_idx = torch.nonzero(~told_cpu[r]).flatten()
                Es_r = E[s_idx]
                Eu_r = E[u_idx]
                sv_s = torch.linalg.svdvals(Es_r).numpy()
                st_s = svd_metrics(sv_s)
                src_gaps_1e5.append(E_stats['rank_1e5'] - st_s['rank_1e5'])
                src_gaps_1e3.append(E_stats['rank_1e3'] - st_s['rank_1e3'])
                Us = ortho_basis(Es_r, tol=1e-5)
                Ps = torch.eye(D, dtype=torch.float64) - Us @ Us.T
                denom = float((Eu_r ** 2).sum())
                untold_orth_fracs.append(float(((Eu_r @ Ps) ** 2).sum()) / denom if denom > 0 else 0.0)
                # inside U-space:
                Us_res = ortho_basis(Es_r @ U, tol=1e-5)
                P_perp_Sr_res.append(torch.eye(r_v, dtype=torch.float64) - Us_res @ Us_res.T)
                # told targets: distinct columns with any True in R[r, told[r]]
                t_mask = R_cpu[r, s_idx].any(0)
                t_idx = torch.nonzero(t_mask).flatten()
                Et_r = E[t_idx]
                st_t = svd_metrics(torch.linalg.svdvals(Et_r).numpy()) if len(t_idx) > 0 else {'rank_1e5': 0}
                tgt_gaps_1e5.append(E_stats['rank_1e5'] - st_t['rank_1e5'])
                Ut_res = ortho_basis(Et_r @ U, tol=1e-5)
                P_perp_Tr_res.append(torch.eye(r_v, dtype=torch.float64) - Ut_res @ Ut_res.T)

            # Live branch masks (from told answers) for heads, plain-co, noisy-co
            M_head = st['Ms'][j].cpu().double()  # (R, K, D, D)
            op_sets = {
                'heads': (M_head, st['views'][j].kbias.cpu().double()),
                'plain-co': (st['snaps']['plain-co'][0][j].Q.cpu().double(), st['snaps']['plain-co'][0][j].b.cpu().double()),
                'noisy-co': (st['snaps']['noisy-co'][0][j].Q.cpu().double(), st['snaps']['noisy-co'][0][j].b.cpu().double()),
            }

            # Heads' basis span B_v (raw: 4096 x 128; restricted: r_v^2 x 128)
            B_raw = st['views'][j].B.cpu().double()  # (H, D, D)
            B_both = torch.cat([B_raw, B_raw.transpose(-1, -2)], dim=0)  # (2H, D, D)
            B_raw_mat = B_both.reshape(2 * H, D * D)  # (128, 4096)
            Q_B_raw = ortho_basis(B_raw_mat, tol=1e-5)  # (4096, d_B)
            d_B_raw = int(Q_B_raw.shape[1])

            B_res = torch.einsum('da,hde,eb->hab', U, B_both, U).reshape(2 * H, r_v * r_v)
            Q_B_res = ortho_basis(B_res, tol=1e-5)  # (r_v^2, d_B_res)
            d_B_res = int(Q_B_res.shape[1])

            models_out = {}
            for mname, (ops, bias) in op_sets.items():
                # Live branches per (r, k)
                live_mask = np.zeros((nr, K), dtype=bool)
                for r in range(nr):
                    s_idx = torch.nonzero(told_cpu[r]).flatten()
                    # branch scores (K, S, N)
                    q = torch.einsum('kde,se->ksd', ops[r], E[s_idx])
                    sc = torch.einsum('ksd,cd->ksc', q, E) + bias[r][:, None, None]
                    win = sc.argmax(0)[R_cpu[r, s_idx]]
                    if len(win) > 0:
                        share = torch.bincount(win, minlength=K).double() / len(win)
                        live_mask[r] = (share >= LIVE_SHARE).numpy()

                raw_list, res_list = [], []
                fam_res = {fam: [] for fam in frels}
                live_res, dead_res = [], []
                unreach_src, unreach_tgt = [], []
                told_null_src, told_null_tgt = [], []
                align_raw, align_res = [], []

                # Stacked matrices
                X_raw = ops.reshape(nr * K, D * D).T  # (4096, 104)
                ops_res = torch.einsum('da,rkde,eb->rkab', U, ops, U)  # (R, K, r_v, r_v)
                X_res = ops_res.reshape(nr * K, r_v * r_v).T  # (r_v^2, 104)

                for r in range(nr):
                    fam = rel_to_fam[r]
                    for k in range(K):
                        A = ops[r, k]
                        Ar = ops_res[r, k]
                        f2 = float((A ** 2).sum())
                        fr2 = float((Ar ** 2).sum())
                        if f2 > 0:
                            unreach_src.append(float(((A @ P_perp_E) ** 2).sum()) / f2)
                            unreach_tgt.append(float(((P_perp_E @ A) ** 2).sum()) / f2)
                            v_a = A.reshape(-1)
                            align_raw.append(float(((Q_B_raw.T @ v_a) ** 2).sum()) / f2)
                        if fr2 > 0:
                            told_null_src.append(float(((Ar @ P_perp_Sr_res[r]) ** 2).sum()) / fr2)
                            told_null_tgt.append(float(((P_perp_Tr_res[r] @ Ar) ** 2).sum()) / fr2)
                            v_ar = Ar.reshape(-1)
                            align_res.append(float(((Q_B_res.T @ v_ar) ** 2).sum()) / fr2)

                        sm_raw = svd_metrics(torch.linalg.svdvals(A).numpy())
                        sm_res = svd_metrics(torch.linalg.svdvals(Ar).numpy())
                        raw_list.append(sm_raw)
                        res_list.append(sm_res)
                        fam_res[fam].append(sm_res)
                        (live_res if live_mask[r, k] else dead_res).append(sm_res)

                agg = lambda lst: {k_: float(np.mean([x[k_] for x in lst])) for k_ in ('erank', 'stable_rank', 'fro', 'nuc', 'rank_1e5', 'rank_1e3')} if lst else None
                models_out[mname] = {
                    'n_live_branches': int(live_mask.sum()),
                    'per_op_raw_mean': agg(raw_list),
                    'per_op_restricted_mean': agg(res_list),
                    'per_op_restricted_live_mean': agg(live_res),
                    'per_op_restricted_dead_mean': agg(dead_res),
                    'per_op_restricted_by_family': {fam: agg(lst) for fam, lst in fam_res.items()},
                    'stacked_raw': svd_metrics(torch.linalg.svdvals(X_raw).numpy()),
                    'stacked_restricted': svd_metrics(torch.linalg.svdvals(X_res).numpy()),
                    'unreachable_entity_energy': {'source_mean': float(np.mean(unreach_src)),
                                                  'target_mean': float(np.mean(unreach_tgt))},
                    'inside_span_outside_told_energy': {'source_mean': float(np.mean(told_null_src)),
                                                        'target_mean': float(np.mean(told_null_tgt))},
                    'basis_alignment_explained': {
                        'raw_mean': float(np.mean(align_raw)), 'raw_min': float(np.min(align_raw)),
                        'restricted_mean': float(np.mean(align_res)), 'restricted_min': float(np.min(align_res)),
                    },
                }

            out['views'][vname] = {
                'E_svd': E_stats,
                'r_v_1e5': r_v,
                'sanity_lin_rank_le_11': bool(E_stats['rank_1e5'] <= 11) if vname == 'lin' else None,
                'told_source_nullspace_gap_1e5': size_stats(src_gaps_1e5),
                'told_source_nullspace_gap_1e3': size_stats(src_gaps_1e3),
                'told_target_nullspace_gap_1e5': size_stats(tgt_gaps_1e5),
                'untold_code_orth_energy_frac': size_stats(untold_orth_fracs),
                'basis_chance_baselines': {
                    'raw_dim_B': d_B_raw, 'raw_ambient': D * D, 'raw_chance': d_B_raw / (D * D),
                    'restricted_dim_B': d_B_res, 'restricted_ambient': r_v * r_v,
                    'restricted_chance': d_B_res / max(r_v * r_v, 1),
                },
                'models': models_out,
            }
    return out


# ---------------------------------------------------------------- Block C: Column reads & combinator cost

def block_c1_column_reads(st, mats):
    """Column reads of forward relation (M^T / Q^T): algebraic sanity check + backward proposer counts & recall + reversed chains."""
    R_cpu, told_cpu = st['R'].cpu().bool(), st['told'].cpu().bool()
    nr = R_cpu.shape[0]
    frels = fam_rels()

    # 1. Explicit swapped-kcode sanity check: swap cf <-> cb in View.kcode and verify M_swap == M^T and L_swap == L^T
    t_cviews = []
    max_kcode_M_diff = 0.0
    with torch.no_grad():
        for j, m in enumerate(st['views']):
            c_sw = torch.cat([m.kcode[..., H:], m.kcode[..., :H]], dim=-1)
            M_sw = (torch.einsum('rkh,hde->rkde', c_sw[..., :H], m.B) +
                    torch.einsum('rkh,hed->rkde', c_sw[..., H:], m.B)).contiguous()
            max_kcode_M_diff = max(max_kcode_M_diff, float((M_sw - st['Ms'][j].transpose(-1, -2)).abs().max()))
            t_cviews.append(CompiledView(st['Es'][j], M_sw, m.kbias.detach()))
    hmix_T = SP.LogMixture(t_cviews, st['w'])
    src_chk = torch.arange(32, device=MI.DEV)
    max_head_swap_diff = 0.0
    max_snap_swap_diff = 0.0
    with torch.no_grad():
        for r in range(nr):
            lg_sw = hmix_T.logits(r, src_chk).cpu()
            lg_tr = mats['heads_logits'][r][:, :32].T
            max_head_swap_diff = max(max_head_swap_diff, float((lg_sw - lg_tr).abs().max()))
        for a in ARMS:
            ms_T = []
            for s, E in zip(st['snaps'][a][0], st['Es']):
                sT = SP.Snap(nr, 0).to(MI.DEV)
                sT.Q.data.copy_(s.Q.data.transpose(-1, -2))
                sT.b.data.copy_(s.b.data)
                sT.eval()
                ms_T.append(SP.SnapRead(sT, E))
            sm_T = SP.LogMixture(ms_T, st['snaps'][a][1])
            for r in range(nr):
                sl_sw = sm_T.logits(r, src_chk).cpu()
                sl_tr = mats['snap_logits'][a][r][:, :32].T
                max_snap_swap_diff = max(max_snap_swap_diff, float((sl_sw - sl_tr).abs().max()))
    assert max_kcode_M_diff < 1e-4, f'kcode swap M^T mismatch: {max_kcode_M_diff}'
    assert max_head_swap_diff < 1e-3, f'Head swap transpose mismatch: {max_head_swap_diff}'
    assert max_snap_swap_diff < 1e-3, f'Snap transpose mismatch: {max_snap_swap_diff}'

    # 2. Backward single-hop proposer counts (b_-), recall vs backward heads-all, and column-read accuracy
    # Full graph (all N columns as queries) AND strictly untold forward entries (candidate col i where ~told[r, i])
    by_prop = {}
    for prop in ('heads-all', 'b2-union', 'b2-major', 'plain-co/crit', 'plain-co/veto', 'plain-co/fallback',
                 'noisy-co/crit', 'noisy-co/veto', 'noisy-co/fallback'):
        fam_res = {}
        asym_res = {}
        all_sizes = []
        tot_hp = tot_miss = 0
        for fam, rels in frels.items():
            sizes = []
            f_hp = f_miss = 0
            full_ex = full_tp = full_fp = full_fn = 0
            unt_ex = unt_tp = unt_fp = unt_fn = 0
            n_q = 0
            for r in rels:
                Rt = R_cpu[r].T  # (N, N) ground-truth converse: row j = incoming sources i
                H_T = mats['heads_pos'][r].T
                unt_col = ~told_cpu[r]  # (N,) bool mask over forward sources i
                if prop == 'heads-all':
                    C_T, V_T = H_T, H_T
                elif prop == 'b2-union':
                    C_T = mats['b2_union'][1e-4][r].T
                    V_T = C_T & H_T
                elif prop == 'b2-major':
                    C_T = mats['b2_major'][1e-4][r].T
                    V_T = C_T & H_T
                else:
                    arm, mode = prop.split('/')
                    S_T = mats['snap_logits'][arm][r].T  # (N, N) float64
                    sp_T = S_T > 0
                    if mode == 'crit':
                        C_T = top_retry_mask(S_T, MI.RETRY)
                        V_T = C_T & H_T
                    elif mode == 'veto':
                        C_T = sp_T
                        V_T = sp_T & H_T
                    else:  # fallback
                        t8 = torch.zeros_like(sp_T)
                        t8.scatter_(1, S_T.topk(min(8, N), dim=1).indices, True)
                        veto = sp_T & H_T
                        C_T = torch.where(veto.any(1, keepdim=True), sp_T, t8)
                        V_T = torch.where(veto.any(1, keepdim=True), veto, t8 & H_T)

                sizes.extend(C_T.sum(1).tolist())
                f_hp += int(H_T.sum())
                f_miss += int((H_T & ~C_T).sum())

                # Full-graph column-read metrics
                m_full = metric_row(V_T, Rt)
                full_ex += int(V_T.eq(Rt).all(1).sum()); n_q += N
                full_tp += m_full['tp']; full_fp += m_full['fp']; full_fn += m_full['fn']
                # Strictly untold forward entries (columns i where ~told[r, i])
                V_u, Rt_u = V_T[:, unt_col], Rt[:, unt_col]
                m_unt = metric_row(V_u, Rt_u)
                unt_ex += int(V_u.eq(Rt_u).all(1).sum())
                unt_tp += m_unt['tp']; unt_fp += m_unt['fp']; unt_fn += m_unt['fn']

                if r in (21, 24, 25):
                    rname = {21: 'class/par', 24: 'order/bin', 25: 'order/gauss'}[r]
                    asym_res[rname] = {
                        'b_minus': size_stats(C_T.sum(1).tolist()),
                        'recall_vs_heads': 1.0 if int(H_T.sum()) == 0 else float(int((H_T & C_T).sum()) / int(H_T.sum())),
                        'full_f1': m_full['f1'], 'untold_entry_f1': m_unt['f1'],
                    }
            all_sizes.extend(sizes)
            tot_hp += f_hp; tot_miss += f_miss
            ff1 = 1.0 if 2 * full_tp + full_fp + full_fn == 0 else 2 * full_tp / (2 * full_tp + full_fp + full_fn)
            uf1 = 1.0 if 2 * unt_tp + unt_fp + unt_fn == 0 else 2 * unt_tp / (2 * unt_tp + unt_fp + unt_fn)
            fam_res[fam] = {
                'b_minus': size_stats(sizes),
                'recall_vs_heads': 1.0 if f_hp == 0 else (f_hp - f_miss) / f_hp,
                'full_exact': full_ex / max(n_q, 1), 'full_f1': float(ff1),
                'untold_entry_exact': unt_ex / max(n_q, 1), 'untold_entry_f1': float(uf1),
            }
        by_prop[prop] = {'by_family': fam_res, 'asymmetric_rels': asym_res,
                         'overall_b_minus': size_stats(all_sizes),
                         'overall_recall_vs_heads': 1.0 if tot_hp == 0 else (tot_hp - tot_miss) / tot_hp}

    out = {'sanity_max_kcode_M_diff': max_kcode_M_diff,
           'sanity_max_head_swap_diff': max_head_swap_diff,
           'sanity_max_snap_swap_diff': max_snap_swap_diff,
           'column_reads': by_prop}
    return out


def block_c1_reversed_chains(st):
    """Reversed multi-hop chains at f=0.8 with explicit composed-converse ground truth."""
    Rn = st['R'].cpu().numpy()
    Rn_rev = Rn.transpose(0, 2, 1)
    # For reversed chains, told mask on source j of R^T is ill-defined as a single row mask; pass all-False so
    # MI.run_chain records member_exact_untold uniformly (note: true chain metrics are exact/f1/critic/checks).
    told_rev = np.zeros_like(st['told'].cpu().numpy(), dtype=bool)
    chains_rev = {'map': [list(reversed(seq)) for seq in st['chains']['map']],
                  'set': [list(reversed(seq)) for seq in st['chains']['set']]}
    # Map reversed starts: exact forward endpoints (bijections -> reversed image equals original starts['map'])
    map_starts_rev = []
    for seq, s0 in zip(st['chains']['map'], st['starts']['map']):
        cur = np.asarray(s0, dtype=int)
        for r in seq:
            cur = np.argmax(Rn[r, cur], axis=1)
        # Sanity check: reversing recovers s0 exactly
        back = cur.copy()
        for r in reversed(seq):
            back = np.argmax(Rn_rev[r, back], axis=1)
        assert np.array_equal(back, np.asarray(s0, dtype=int)), 'Map chain reversal sanity failed'
        map_starts_rev.append(cur)
    starts_rev = {'map': map_starts_rev, 'set': st['starts']['set']}

    t_cviews = [cv.transposed() for cv in st['cviews']]
    dheads_T = DiagChainHeads(t_cviews, st['w'], eps=1e-4)
    smix_T = {}
    nr = Rn.shape[0]
    for a in ARMS:
        ms_T = []
        for s, E in zip(st['snaps'][a][0], st['Es']):
            sT = SP.Snap(nr, 0).to(MI.DEV)
            sT.Q.data.copy_(s.Q.data.transpose(-1, -2))
            sT.b.data.copy_(s.b.data)
            sT.eval()
            ms_T.append(SP.SnapRead(sT, E))
        smix_T[a] = SP.LogMixture(ms_T, st['snaps'][a][1])
    spec = [('heads-all', 'heads-all', None),
            ('b2-union', 'b2-union', None),
            ('b2-major', 'b2-major', None),
            ('snap-critic/plain-co', 'snap-critic', smix_T['plain-co']),
            ('snap-critic/noisy-co', 'snap-critic', smix_T['noisy-co'])]
    raw = run_chains_bundle(dheads_T, smix_T, Rn_rev, told_rev, chains_rev, starts_rev, spec,
                            max_chains=2 if SMOKE else None)
    summ = summarize_chains(raw)
    return {'summary': summ,
            'sanity_b2_equals_heads': {k: {'map_diff': abs(summ[k]['map_exact_d8'] - summ['heads-all']['map_exact_d8']),
                                           'set_diff': abs(summ[k]['set_f1_d3'] - summ['heads-all']['set_f1_d3'])}
                                       for k in ('b2-union', 'b2-major')}}


def block_c2_combinator_cost(st, mats):
    """Propose-then-verify combinator cost and recall gap vs. heads-all on fixed relation pairs."""
    R_cpu, ev_cpu = st['R'].cpu().bool(), st['ev'].cpu().bool()
    props = {
        'b2-union': mats['b2_union'][1e-4],
        'b2-major': mats['b2_major'][1e-4],
        'plain-co/crit': mats['snap_crit']['plain-co'],
        'noisy-co/crit': mats['snap_crit']['noisy-co'],
    }

    def eval_pair(kind, r1, r2):
        rows = (~ev_cpu[r1]) & (~ev_cpu[r2])
        y1, y2 = R_cpu[r1][rows], R_cpu[r2][rows]
        h1, h2 = mats['heads_pos'][r1][rows], mats['heads_pos'][r2][rows]
        if kind == 'inter':
            yt, ht = y1 & y2, h1 & h2
        elif kind == 'union':
            yt, ht = y1 | y2, h1 | h2
        else:
            yt, ht = y1 & (~y2), h1 & (~h2)
        non_empty = yt.any(1)
        res = {
            'n_rows': int(rows.sum()),
            'non_empty_frac': float(non_empty.float().mean()),
            'truth_size_mean': float(yt.sum(1).float().mean()),
            'heads_all': {
                'exact': metric_row(ht, yt)['exact'],
                'non_empty_f1': metric_row(ht[non_empty], yt[non_empty])['f1'] if non_empty.any() else None,
                'pair_checks_per_row': float(2 * N),
            },
            'proposers': {},
        }
        for pname, pm in props.items():
            c1, c2 = pm[r1][rows], pm[r2][rows]
            strategies = [('min_card', None), ('first_op', c1)] if kind == 'inter' else \
                         [('union_cand', c1 | c2)] if kind == 'union' else [('sort_T', c1)]
            p_out = {}
            for sname, cm in strategies:
                if cm is None:
                    pick1 = (c1.sum(1) <= c2.sum(1))[:, None]
                    cm = torch.where(pick1, c1, c2)
                vp = cm & ht
                hp_tot = int(ht.sum())
                missed = int((ht & ~cm).sum())
                m_all = metric_row(vp, yt)
                ne_f1 = metric_row(vp[non_empty], yt[non_empty])['f1'] if non_empty.any() else None
                cands = cm.sum(1).tolist()
                p_out[sname] = {
                    'cand_size': size_stats(cands),
                    'pair_checks_per_row_mean': float(2.0 * np.mean(cands)),
                    'recall_vs_heads': 1.0 if hp_tot == 0 else (hp_tot - missed) / hp_tot,
                    'exact': m_all['exact'],
                    'exact_gap_vs_heads': m_all['exact'] - res['heads_all']['exact'],
                    'non_empty_f1': ne_f1,
                }
            res['proposers'][pname] = p_out
        return res

    return {
        'sanity_heads_exact_zero_ties': mats['heads_ties_zero'],
        'intersections': {name: eval_pair('inter', r1, r2) for name, r1, r2 in C2_INTERSECTIONS},
        'unions': {name: eval_pair('union', r1, r2) for name, r1, r2 in C2_UNIONS},
        'relative_diffs': {name: eval_pair('diff', r1, r2) for name, r1, r2 in C2_DIFFS},
    }


# ---------------------------------------------------------------- Block D: Monotone closure (R*)

def frontier_bfs_bool(adj_bool, start):
    """Exact semi-naive frontier BFS using boolean adjacency matrix (N, N) -> (vis_bool, depth, expansions, converged)."""
    n_nodes = adj_bool.shape[0]
    vis = np.zeros(n_nodes, dtype=bool)
    vis[start] = True
    front = np.array([start], dtype=np.int64)
    depth = 0
    expansions = 0
    while len(front) > 0:
        expansions += int(len(front))
        reached = adj_bool[front].any(axis=0)
        nxt = np.flatnonzero(reached & ~vis)
        if len(nxt) == 0:
            return vis, depth, expansions, True
        vis[nxt] = True
        depth += 1
        front = nxt
        if depth > n_nodes:
            return vis, depth, expansions, False
    return vis, depth, expansions, True


def block_d_closure(st, mats):
    """Ground-truth triviality screen + exact untold-start closure audit across all 26 relations."""
    R_cpu, ev_cpu = st['R'].cpu().bool(), st['ev'].cpu().bool()
    nr = R_cpu.shape[0]
    frels = fam_rels()

    # 1. Ground-truth closure triviality screen (all N starts)
    gt_adjs = [R_cpu[r].numpy() for r in range(nr)]
    gt_closures = []
    screen = {}
    for r in range(nr):
        sizes, depths = [], []
        cl_r = []
        for i in range(N):
            vis, dep, _, conv = frontier_bfs_bool(gt_adjs[r], i)
            assert conv
            cl_r.append(vis)
            sizes.append(int(vis.sum()))
            depths.append(dep)
        gt_closures.append(cl_r)
        mean_sz = float(np.mean(sizes))
        screen[str(r)] = {
            'family': f'{SW.V6.FAMILY[r]}/{P2.KINDS[r]}',
            'size': size_stats(sizes), 'depth': size_stats(depths),
            'near_full_graph': bool(mean_sz >= 0.95 * N),
        }

    # 2. Implemented operators on untold starts
    ops = {
        'heads-all': (mats['heads_pos'], [np.full(N, N, dtype=np.int64) for _ in range(nr)]),
        'b2-union': ([mats['b2_union'][1e-4][r] & mats['heads_pos'][r] for r in range(nr)],
                     [mats['b2_union'][1e-4][r].sum(1).numpy() for r in range(nr)]),
        'b2-major': ([mats['b2_major'][1e-4][r] & mats['heads_pos'][r] for r in range(nr)],
                     [mats['b2_major'][1e-4][r].sum(1).numpy() for r in range(nr)]),
        'snap-critic/plain-co': ([mats['snap_crit']['plain-co'][r] & mats['heads_pos'][r] for r in range(nr)],
                                 [mats['snap_crit']['plain-co'][r].sum(1).numpy() for r in range(nr)]),
        'snap-critic/noisy-co': ([mats['snap_crit']['noisy-co'][r] & mats['heads_pos'][r] for r in range(nr)],
                                 [mats['snap_crit']['noisy-co'][r].sum(1).numpy() for r in range(nr)]),
    }
    # Precompute heads-all closures on untold starts as reference
    ha_adjs = [ops['heads-all'][0][r].numpy() for r in range(nr)]
    ha_untold = {}
    for r in range(nr):
        u_starts = torch.nonzero(~ev_cpu[r]).flatten().tolist()
        ha_untold[r] = {i: frontier_bfs_bool(ha_adjs[r], i)[0] for i in u_starts}

    per_op = {}
    for oname, (amats, evals_arr) in ops.items():
        adjs = [amats[r].numpy() for r in range(nr)]
        fam_out = {}
        for fam, rels in frels.items():
            conv_ok = exact_gt = exact_ha = broken_cyc = merge_cyc = ord_gt1 = n_st = 0
            f1_gt_list, f1_ha_list, depths, sizes, exps, checks = [], [], [], [], [], []
            for r in rels:
                u_starts = torch.nonzero(~ev_cpu[r]).flatten().tolist()
                ev_r = evals_arr[r]
                for i in u_starts:
                    vis, dep, exp_, conv = frontier_bfs_bool(adjs[r], i)
                    gt = gt_closures[r][i]
                    ha = ha_untold[r][i]
                    n_st += 1
                    conv_ok += int(conv)
                    v_sz, g_sz, h_sz = int(vis.sum()), int(gt.sum()), int(ha.sum())
                    inter_gt = int((vis & gt).sum())
                    inter_ha = int((vis & ha).sum())
                    exact_gt += int(inter_gt == v_sz == g_sz)
                    exact_ha += int(inter_ha == v_sz == h_sz)
                    f1_gt_list.append(2 * inter_gt / (v_sz + g_sz))
                    f1_ha_list.append(2 * inter_ha / (v_sz + h_sz))
                    if r < 12:
                        broken_cyc += int(inter_gt == v_sz and v_sz < g_sz)
                        merge_cyc += int(inter_gt < v_sz)
                    if r in (24, 25):
                        ord_gt1 += int(dep > 1)
                    depths.append(dep); sizes.append(v_sz); exps.append(exp_)
                    checks.append(int(ev_r[vis].sum()))
            fam_out[fam] = {
                'n_starts': n_st,
                'termination_rate': conv_ok / max(n_st, 1),
                'exact_vs_gt': exact_gt / max(n_st, 1),
                'f1_vs_gt': float(np.mean(f1_gt_list)),
                'exact_vs_heads_all': exact_ha / max(n_st, 1),
                'f1_vs_heads_all': float(np.mean(f1_ha_list)),
                'depth': size_stats(depths), 'size': size_stats(sizes),
                'expansions_mean': float(np.mean(exps)),
                'verifier_checks_per_closure': size_stats(checks),
            }
            if fam.endswith('/map'):
                fam_out[fam]['broken_cycle_rate'] = broken_cyc / max(n_st, 1)
                fam_out[fam]['cycle_merge_rate'] = merge_cyc / max(n_st, 1)
            if fam == 'order/set':
                fam_out[fam]['depth_gt1_rate'] = ord_gt1 / max(n_st, 1)
        per_op[oname] = fam_out

    return {'gt_triviality_screen': screen, 'by_operator': per_op}


def block_d_live_timing(st, n_starts=16, reps=None):
    """Live frontier BFS timing calling the hop operator on Delta_t directly (no precomputed adjacency)."""
    reps = 1 if SMOKE else (reps or 3)
    n_starts = 4 if SMOKE else n_starts
    dheads = DiagChainHeads(st['cviews'], st['w'], eps=1e-4)
    smix_p = SP.LogMixture([SP.SnapRead(s, E) for s, E in zip(st['snaps']['plain-co'][0], st['Es'])],
                           st['snaps']['plain-co'][1])
    ev_cpu = st['ev'].cpu().bool()
    starts_by_rel = {r: torch.nonzero(~ev_cpu[r]).flatten()[:n_starts].tolist() for r in D_LIVE_RELS}

    def run_live(arm, pred):
        for r in D_LIVE_RELS:
            for s0 in starts_by_rel[r]:
                vis = {s0}
                front = [s0]
                while front:
                    ans, _ = hop_chunk_diag(arm, dheads, pred, r, front)
                    nxt = []
                    for a in ans:
                        for v in a:
                            if v not in vis:
                                vis.add(v); nxt.append(v)
                    front = nxt

    out = {'rels': list(D_LIVE_RELS), 'n_starts_per_rel': n_starts, 'reps': reps, 'arms': {}}
    with torch.no_grad():
        for label, arm, pred in [('heads-all', 'heads-all', None),
                                 ('b2-union', 'b2-union', None),
                                 ('b2-major', 'b2-major', None),
                                 ('snap-critic/plain-co', 'snap-critic', smix_p)]:
            run_live(arm, pred); sync()  # warmup
            vals = []
            for _ in range(reps):
                sync(); t0 = time.perf_counter()
                run_live(arm, pred)
                sync(); vals.append(time.perf_counter() - t0)
            n_cl = len(D_LIVE_RELS) * n_starts
            out['arms'][label] = {'total_median_s': float(np.median(vals)),
                                  'per_closure_median_ms': 1000.0 * float(np.median(vals)) / n_cl,
                                  'min_s': float(min(vals)), 'max_s': float(max(vals)), 'samples_s': vals}
    return out


# ---------------------------------------------------------------- Block E: noisy-co 51-row branch-spreading check

def block_e_noisy_branch_spread(st, mats):
    """At f=0.05 on untold perm/map rows (rels 0-3), inspect branch ownership, win shares, live count, and ranks
    for ground-truth answers accepted by heads but missed by noisy-co veto, compared with plain-co."""
    R_cpu, told_cpu, ev_cpu = st['R'].cpu().bool(), st['told'].cpu().bool(), st['ev'].cpu().bool()
    E_lin = st['Es'][0].cpu().double()  # linear view dominates perm/map at 51 rows
    perm_maps = [0, 1, 2, 3]

    # Per-arm told-row branch win shares & branch scores on lin view
    arm_info = {}
    for a in ARMS:
        Q = st['snaps'][a][0][0].Q.detach().cpu().double()  # lin view (R, K, D, D)
        b = st['snaps'][a][0][0].b.detach().cpu().double()  # (R, K)
        shares, lives, entropies, bscores = {}, {}, {}, {}
        for r in perm_maps:
            s_idx = torch.nonzero(told_cpu[r]).flatten()
            q_all = torch.einsum('kde,se->ksd', Q[r], E_lin)
            sc_all = torch.einsum('ksd,cd->ksc', q_all, E_lin) + b[r][:, None, None]  # (K, N, N)
            bscores[r] = sc_all
            win = sc_all[:, s_idx, :].argmax(0)[R_cpu[r, s_idx]]
            sh = (torch.bincount(win, minlength=K).double() / max(len(win), 1)).numpy()
            shares[r] = sh
            lives[r] = int((sh >= LIVE_SHARE).sum())
            p = sh[sh > 0]
            entropies[r] = float(-(p * np.log(p)).sum())
        arm_info[a] = {'shares': shares, 'lives': lives, 'entropies': entropies, 'bscores': bscores}

    def collect(arm, filter_fn):
        recs = []
        info = arm_info[arm]
        for r in perm_maps:
            u_rows = torch.nonzero(~ev_cpu[r]).flatten().tolist()
            h_pos = mats['heads_pos'][r]
            n_pos = mats['snap_pos']['noisy-co'][r]
            p_pos = mats['snap_pos']['plain-co'][r]
            s_lg = mats['snap_logits'][arm][r]
            bs = info['bscores'][r]
            for i in u_rows:
                j_star = int(torch.nonzero(R_cpu[r, i]).flatten()[0])
                if not bool(h_pos[i, j_star]):
                    continue
                if not filter_fn(bool(n_pos[i, j_star]), bool(p_pos[i, j_star])):
                    continue
                row_lg = s_lg[i]
                val = float(row_lg[j_star])
                rank = int((row_lg > val).sum()) + 1
                k_win = int(bs[:, i, j_star].argmax())
                recs.append({
                    'rel': r, 'win_branch_share': float(info['shares'][r][k_win]),
                    'rel_live_branches': info['lives'][r], 'rel_branch_entropy': info['entropies'][r],
                    'snap_logit': val, 'lin_win_branch_score': float(bs[k_win, i, j_star]),
                    'rank': rank, 'is_top1': int(rank == 1), 'is_top8': int(rank <= 8),
                })
        if not recs:
            return {'count': 0}
        return {
            'count': len(recs),
            'win_branch_share': size_stats([x['win_branch_share'] for x in recs]),
            'rel_live_branches_mean': float(np.mean([x['rel_live_branches'] for x in recs])),
            'rel_branch_entropy_mean': float(np.mean([x['rel_branch_entropy'] for x in recs])),
            'snap_logit': size_stats([x['snap_logit'] for x in recs]),
            'lin_win_branch_score': size_stats([x['lin_win_branch_score'] for x in recs]),
            'top1_frac': float(np.mean([x['is_top1'] for x in recs])),
            'top8_frac': float(np.mean([x['is_top8'] for x in recs])),
            'by_rel_counts': {str(r): sum(1 for x in recs if x['rel'] == r) for r in perm_maps},
        }

    return {
        'per_rel_lin_branches': {
            a: {str(r): {'shares': [round(float(x), 4) for x in arm_info[a]['shares'][r]],
                         'live': arm_info[a]['lives'][r], 'entropy': round(arm_info[a]['entropies'][r], 4)}
                for r in perm_maps}
            for a in ARMS
        },
        'groups': {
            'noisy_on_noisy_veto_miss': collect('noisy-co', lambda np_, pp_: not np_),
            'noisy_on_noisy_veto_hit': collect('noisy-co', lambda np_, pp_: np_),
            'plain_on_noisy_veto_miss': collect('plain-co', lambda np_, pp_: not np_),
            'plain_on_plain_veto_miss': collect('plain-co', lambda np_, pp_: not pp_),
            'plain_on_plain_veto_hit': collect('plain-co', lambda np_, pp_: pp_),
        },
    }


# ---------------------------------------------------------------- main

def run_checkpoint(tag, seed, expected_sha):
    t0, c0 = time.perf_counter(), time.process_time()
    st = load_checkpoint(tag, seed, expected_sha)
    t_load = time.perf_counter()
    mats = compute_all_rel_matrices(st)
    t_mats = time.perf_counter()
    res = {'sha256': st['sha256'], 'compiled_max_diff': st['compiled_max_diff']}
    rt = {'compile_M_wall_seconds': st['compile_wall_seconds'],
          'load_wall_seconds': t_load - t0, 'full_matrices_wall_seconds': t_mats - t_load}

    # Block A
    res['block_a_single_hop'] = block_a_single_hop(st, mats)
    t_a1 = time.perf_counter()
    rt['block_a_single_hop_wall_seconds'] = t_a1 - t_mats
    if tag == '0.8':
        res['block_a_chains'] = block_a_chains(st)
        t_a2 = time.perf_counter()
        rt['block_a_chains_wall_seconds'] = t_a2 - t_a1
        if seed == SEEDS[0]:
            rt['block_a_latency'] = block_a_latency(st)
    else:
        t_a2 = t_a1

    # Block B
    t_b0 = time.perf_counter()
    res['block_b_spectra'] = block_b_spectra(st)
    t_b1 = time.perf_counter()
    rt['block_b_spectra_wall_seconds'] = t_b1 - t_b0

    # Block C
    res['block_c1_column_reads'] = block_c1_column_reads(st, mats)
    t_c1 = time.perf_counter()
    rt['block_c1_column_reads_wall_seconds'] = t_c1 - t_b1
    if tag == '0.8':
        res['block_c1_reversed_chains'] = block_c1_reversed_chains(st)
        t_c1r = time.perf_counter()
        rt['block_c1_reversed_chains_wall_seconds'] = t_c1r - t_c1
        res['block_c2_combinator_cost'] = block_c2_combinator_cost(st, mats)
        t_c2 = time.perf_counter()
        rt['block_c2_combinator_cost_wall_seconds'] = t_c2 - t_c1r
    else:
        t_c2 = t_c1

    # Block D (f=0.8 only)
    if tag == '0.8':
        res['block_d_closure'] = block_d_closure(st, mats)
        t_d1 = time.perf_counter()
        rt['block_d_closure_wall_seconds'] = t_d1 - t_c2
        if seed == SEEDS[0]:
            rt['block_d_live_timing'] = block_d_live_timing(st)

    # Block E (f=0.05 only)
    if tag == '0.05':
        t_e0 = time.perf_counter()
        res['block_e_noisy_branch_spread'] = block_e_noisy_branch_spread(st, mats)
        rt['block_e_wall_seconds'] = time.perf_counter() - t_e0

    rt['total_wall_seconds'] = time.perf_counter() - t0
    rt['total_cpu_seconds'] = time.process_time() - c0
    print(f'done f{tag}-s{seed} in {rt["total_wall_seconds"]:.1f}s (compile_diff={st["compiled_max_diff"]:.1e})', flush=True)
    return res, rt


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ic_data = json.loads(gzip.open(IC_REPORT, 'rb').read())['results']
    results, tasks_rt = {}, {}
    for seed in SEEDS:
        for tag in FRACS:
            key = f'f{tag}-s{seed}'
            exp_sha = ic_data[key]['checkpoint']['sha256']
            results[key], tasks_rt[key] = run_checkpoint(tag, seed, exp_sha)

    payload = json.dumps({'status': NAME, 'seeds': list(SEEDS), 'fracs': list(FRACS),
                          'results': DUR.roundtrip(results)}, sort_keys=True).encode()
    if SMOKE:
        DUR.atomic_write(f'{REPORT}.json', payload)
    else:
        gz = gzip.compress(payload, compresslevel=9, mtime=0)
        DUR.atomic_write(f'{REPORT}.json.gz', gz)
    rt = {
        'scope': 'nondeterministic timing',
        'command': ' '.join(sys.argv),
        'revision': MI.X.git('rev-parse', 'HEAD'),
        'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
        'runner_sha256': sha256_file(__file__),
        'contract_sha256': sha256_file(MI.ROOT / 'docs' / 'memory-interface-v6-checkpoint-diagnostics.md'),
        'scientific_uncompressed_sha256': hashlib.sha256(payload).hexdigest(),
        'device': str(MI.DEV),
        'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
        'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
        'torch_num_threads': torch.get_num_threads(),
        'dtype': 'float32 params; float64 LogMixture and SVD',
        'wall_seconds': time.perf_counter() - t0,
        'process_cpu_seconds': time.process_time() - c0,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
        'inherited_training_cost': 'memory-interface-v6-interface-contract: 26570 s wall, 51262 worker CPU s on GTX 1650',
        'tasks': tasks_rt,
    }
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(f'ALL DONE in {rt["wall_seconds"]:.1f}s wall, {rt["process_cpu_seconds"]:.1f}s cpu', flush=True)


if __name__ == '__main__':
    main()
