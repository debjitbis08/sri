"""Built-in peer disagreement pilot (Option A): docs/memory-interface-v6-disagreement-pilot.md.

Cost-ordered ladder of 5 leak-free arms on probe seed 520 at f = 0.05 (51 told rows) and f = 0.8 (819 told rows):
  base         1 (lin, nl) view pair, exact v6 seeded noise heads (sigma_0 = 2.0, NOISE_END = 0.5)
  base-dnoise  base with data-scaled branch noise sigma(t, r) = sigma_cos(t) * sqrt(min(1, m_r / 819))
               (f = 0.05 only; at f = 0.8 m_r = 819 so identical to base)
  dual-kcode   shared (E_v, B_v) + second (kcode_1, kbias_1) trained on (E_v.detach(), B_v.detach()) with independent
               init, branch-noise, optimizer, batch order, and own Fixed Share w^(1) (shared reveal stream so w^(1)
               is strictly out-of-sample before E_v/B_v train on arriving rows)
  views3       asymmetric V = 3 views (lin_0, nl, lin_1) with independent encoder/basis/init/noise/batch order for
               lin_1, routed by 3-way Fixed Share w (shared reveal stream for leak-free 3-way prequential scoring)
  peer-ind     two full independent (lin, nl) peers (independent encoders, bases, kcode/kbias, noise, batch order,
               reveal-stream order, and own Fixed Share w^(p))

9 fits total. Every arm preserves exact B2-inter 100% recall relative to its verified readout.

Usage:
  NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_disagreement_pilot
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_disagreement_pilot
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
from experiments import memory_interface_v6_snap_pilot as SP

SW, P5, P2, MI, TF, DUR, V4, NS = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.DUR, SP.V4, SP.NS
N, K, H, D, VIEWS = SP.N, SP.K, SP.H, SP.D, SP.VIEWS
SMOKE = MI.SMOKE
NAME = 'memory-interface-v6-disagreement-pilot' + ('-smoke' if SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = int(os.environ.get('EV_SEED', '520'))
# 9 jobs: base-dnoise at f=0.8 is mathematically identical to base at f=0.8
JOBS = [
    ('base', '0.05'), ('base', '0.8'),
    ('base-dnoise', '0.05'),
    ('dual-kcode', '0.05'), ('dual-kcode', '0.8'),
    ('views3', '0.05'), ('views3', '0.8'),
    ('peer-ind', '0.05'), ('peer-ind', '0.8'),
]
HISTORICAL_S520 = {
    'base_perm_mean': (0.9049 + 0.4902) / 2,
    'plain_co_fallback_perm_mean': (0.9329 + 0.6146) / 2,
    'plain_co_sum_perm_mean': (0.9317 + 0.7732) / 2,
}


# ---------------------------------------------------------------- modules & helpers

class ScaledNoiseView(SP.View):
    """SP.View with optional per-relation noise scale (R,) so sigma_r = sigma * scale[r]."""
    noise_scale = None

    def logits(self, rel, src, cand=None):
        if cand is None and self.noise_scale is not None and self.training and self.sigma > 0:
            one = isinstance(rel, int)
            r = torch.as_tensor([rel] if one else rel, device=self.z.device)
            E, c = self.E, self.kcode[r]
            M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
            s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E) + \
                self.kbias[r][:, :, None, None]
            eps = torch.randn(s.shape[:3] + (1,), device=s.device, generator=self.gen)
            s = s + (self.sigma * self.noise_scale[r][:, None, None, None]) * eps
            out = torch.logsumexp(s, dim=1)
            return out[0] if one else out
        return super().logits(rel, src, cand)


class KCodeHead(torch.nn.Module):
    """Lightweight second bilinear readout (kcode, kbias only; ~0.054 MB/view) reading detached (E, B)."""

    def __init__(self, n_rel, seed, gen=None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.kcode = torch.nn.Parameter(torch.randn(n_rel, K, 2 * H, generator=g) / (2 * H) ** 0.5)
        self.kbias = torch.nn.Parameter(torch.zeros(n_rel, K))
        self.sigma, self.gen = 0.0, gen

    def compile_M(self, B):
        c = self.kcode
        return (torch.einsum('rkh,hde->rkde', c[..., :H], B) +
                torch.einsum('rkh,hed->rkde', c[..., H:], B)).contiguous()

    def logits(self, rel, src, E, B):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=E.device)
        c = self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], B) + torch.einsum('rkh,hed->rkde', c[..., H:], B))
        s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E) + \
            self.kbias[r][:, :, None, None]
        if self.training and self.sigma > 0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), device=s.device, generator=self.gen)
        out = torch.logsumexp(s, dim=1)
        return out[0] if one else out


def make_opt(modules, T):
    named = [(k, p) for m in modules for k, p in m.named_parameters()]
    opt = torch.optim.AdamW([
        {'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
        {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.0},
    ], lr=V4.LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: NS.lr_cos(t, T))
    return opt, sched


def make_view_pair(z, nr, seed_base, noise_base, scale=None):
    views = []
    for j, v in enumerate(VIEWS):
        m = ScaledNoiseView(v, z, nr, seed_base + 100 * j).to(MI.DEV)
        m.gen = torch.Generator(device=MI.DEV).manual_seed(noise_base + 100 * j)
        m.noise_scale = scale
        m.eval()
        views.append(m)
    return views


def prequential_step(w, L, lgs, new, R, col):
    V = w.shape[1]
    for r, i in new:
        nll = torch.stack([P5.ROW_NLL(lg[r, col[i]], R[r, i]) for lg in lgs])
        L[r] += nll
        wr = w[r] * torch.exp(-P5.ETA * (nll - nll.min()))
        wr = wr / wr.sum()
        w[r] = (1 - P5.ALPHA) * wr + P5.ALPHA / V


# ---------------------------------------------------------------- training per arm

def train_single_peer(R, told, seed_s, batch_seed, stream_seed, init_base, noise_base, scale=None):
    """Trains one complete 2-view peer (exact match to SP.train_all when using standard seeds & scale=None)."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed_s, False).z.to(MI.DEV)
    views = make_view_pair(z, nr, init_base, noise_base, scale=scale)
    T = MI.updates(MI.T_HEADS, N)
    opt, sched = make_opt(views, T)
    events = P5.reveal_schedule(told, stream_seed, T)
    avail = torch.zeros_like(told)
    V = len(views)
    w = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L = torch.zeros(nr, V, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(batch_seed)
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs = [m.logits(allr, st) for m in views]
                prequential_step(w, L, lgs, new, R, col)
                for r, i in new:
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        if bool(avail[:, src].any()):
            sig = SW.sigma_at(t, T)
            for m in views:
                m.sigma = sig
                m.train()
            loss = sum(MI.balanced(m.logits(allr, src), R[:, src], avail[:, src]).mean() for m in views)
            for m in views:
                m.eval()
            loss.backward()
            opt.step()
        sched.step()
    return views, w, L, T


def train_dual_kcode(R, told, seed_s):
    """Peer 0 trains identically to base; Peer 1 trains (kcode, kbias) only on (E_v.detach(), B_v.detach()) with
    independent init, noise, optimizer, and batch order, sharing reveal schedule so w^(1) is strictly out-of-sample."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed_s, False).z.to(MI.DEV)
    views0 = make_view_pair(z, nr, seed_s, seed_s + 4000, scale=None)
    T = MI.updates(MI.T_HEADS, N)
    opt0, sched0 = make_opt(views0, T)
    heads1 = []
    for j in range(len(VIEWS)):
        g_noise = torch.Generator(device=MI.DEV).manual_seed(seed_s + 9000 + 100 * j)
        h = KCodeHead(nr, seed_s + 5000 + 100 * j, g_noise).to(MI.DEV)
        h.eval()
        heads1.append(h)
    opt1, sched1 = make_opt(heads1, T)
    events = P5.reveal_schedule(told, seed_s, T)
    avail = torch.zeros_like(told)
    V = len(VIEWS)
    w0 = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L0 = torch.zeros(nr, V, device=MI.DEV)
    w1 = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L1 = torch.zeros(nr, V, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen0 = torch.Generator().manual_seed(seed_s + 7)
    gen1 = torch.Generator().manual_seed(seed_s + 5007)
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs0 = [m.logits(allr, st) for m in views0]
                prequential_step(w0, L0, lgs0, new, R, col)
                Es = [m.E for m in views0]
                Bs = [m.B for m in views0]
                lgs1 = [h.logits(allr, st, E, B) for h, E, B in zip(heads1, Es, Bs)]
                prequential_step(w1, L1, lgs1, new, R, col)
                for r, i in new:
                    avail[r, i] = True
        src0 = torch.randperm(N, generator=gen0)[:MI.BATCH].to(MI.DEV)
        src1 = torch.randperm(N, generator=gen1)[:MI.BATCH].to(MI.DEV)
        with torch.no_grad():
            Es_det = [m.E.detach() for m in views0]
            Bs_det = [m.B.detach() for m in views0]
        # Peer 0 update (bit-for-bit identical to base)
        opt0.zero_grad()
        sig = SW.sigma_at(t, T)
        if bool(avail[:, src0].any()):
            for m in views0:
                m.sigma = sig; m.train()
            loss0 = sum(MI.balanced(m.logits(allr, src0), R[:, src0], avail[:, src0]).mean() for m in views0)
            for m in views0:
                m.eval()
            loss0.backward()
            opt0.step()
        sched0.step()
        # Peer 1 update on detached (E_v, B_v), independent batch order
        opt1.zero_grad()
        if bool(avail[:, src1].any()):
            for h in heads1:
                h.sigma = sig; h.train()
            loss1 = sum(MI.balanced(h.logits(allr, src1, E, B), R[:, src1], avail[:, src1]).mean()
                        for h, E, B in zip(heads1, Es_det, Bs_det))
            for h in heads1:
                h.eval()
            loss1.backward()
            opt1.step()
        sched1.step()
    return views0, w0, L0, heads1, w1, L1, T


def train_views3(R, told, seed_s):
    """Asymmetric V=3 views: (lin_0, nl, lin_1). lin_0 and nl train identically to base (own opt0, batch seed s+7);
    lin_1 has independent encoder/basis/init/noise/opt1/batch order (s+5007). All 3 share reveal stream s so 3-way
    Fixed Share w is strictly out-of-sample for all three views."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed_s, False).z.to(MI.DEV)
    views0 = make_view_pair(z, nr, seed_s, seed_s + 4000, scale=None)  # [lin_0, nl]
    lin1 = ScaledNoiseView('lin', z, nr, seed_s + 5000).to(MI.DEV)
    lin1.gen = torch.Generator(device=MI.DEV).manual_seed(seed_s + 9000)
    lin1.eval()
    all_views = [views0[0], views0[1], lin1]  # order: (lin_0, nl, lin_1)
    T = MI.updates(MI.T_HEADS, N)
    opt0, sched0 = make_opt(views0, T)
    opt1, sched1 = make_opt([lin1], T)
    events = P5.reveal_schedule(told, seed_s, T)
    avail = torch.zeros_like(told)
    V = 3
    w = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L = torch.zeros(nr, V, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen0 = torch.Generator().manual_seed(seed_s + 7)
    gen1 = torch.Generator().manual_seed(seed_s + 5007)
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs = [m.logits(allr, st) for m in all_views]
                prequential_step(w, L, lgs, new, R, col)
                for r, i in new:
                    avail[r, i] = True
        src0 = torch.randperm(N, generator=gen0)[:MI.BATCH].to(MI.DEV)
        src1 = torch.randperm(N, generator=gen1)[:MI.BATCH].to(MI.DEV)
        sig = SW.sigma_at(t, T)
        opt0.zero_grad()
        if bool(avail[:, src0].any()):
            for m in views0:
                m.sigma = sig; m.train()
            loss0 = sum(MI.balanced(m.logits(allr, src0), R[:, src0], avail[:, src0]).mean() for m in views0)
            for m in views0:
                m.eval()
            loss0.backward()
            opt0.step()
        sched0.step()
        opt1.zero_grad()
        if bool(avail[:, src1].any()):
            lin1.sigma = sig; lin1.train()
            loss1 = MI.balanced(lin1.logits(allr, src1), R[:, src1], avail[:, src1]).mean()
            lin1.eval()
            loss1.backward()
            opt1.step()
        sched1.step()
    return all_views, w, L, T


# ---------------------------------------------------------------- evaluation

def compile_peer_views(views):
    with torch.no_grad():
        return [CD.CompiledView(m.E.detach(), CD.compile_M(m).detach(), m.kbias.detach()) for m in views]


def compile_kcode_peer(views0, heads1):
    with torch.no_grad():
        return [CD.CompiledView(m.E.detach(), h.compile_M(m.B.detach()).detach(), h.kbias.detach())
                for m, h in zip(views0, heads1)]


def peer_full_matrices(cviews, w, chunk=256):
    """Compute exact (R, N, N) float64 LogMixture logits, view-PoE logits, and B2-inter candidate masks."""
    nr = w.shape[0]
    V = len(cviews)
    logK = math.log(K)
    mix_lg = torch.empty((nr, N, N), dtype=torch.float64)
    poe_lg = torch.empty((nr, N, N), dtype=torch.float64)
    b2_inter = torch.empty((nr, N, N), dtype=torch.bool)
    all_src = torch.arange(N, device=MI.DEV)
    with torch.no_grad():
        for r in range(nr):
            wr = w[r].double()
            v_maj = int(wr.argmax())
            w_maj = float(wr[v_maj])
            use_maj = w_maj > 0.5
            tau_maj = math.log(2.0 * w_maj - 1.0) - logK - 1e-4 if use_maj else None
            lw = torch.log(wr)[:, None, None]
            for lo in range(0, N, chunk):
                hi = min(N, lo + chunk)
                src = all_src[lo:hi]
                vmax, vlgs = [], []
                for cv in cviews:
                    bs = cv.branch_scores(r, src)
                    vmax.append(bs.max(dim=0).values.double())
                    vlgs.append(torch.logsumexp(bs, dim=0).double())
                s_st = torch.stack(vlgs, dim=0)  # (V, S, N)
                lg = torch.logsumexp(lw - F.softplus(-s_st), 0) - torch.logsumexp(lw - F.softplus(s_st), 0)
                poe = (wr[:, None, None] * s_st).sum(0)
                mix_lg[r, lo:hi] = lg.cpu()
                poe_lg[r, lo:hi] = poe.cpu()
                cu = torch.zeros((hi - lo, N), dtype=torch.bool, device=MI.DEV)
                for vm in vmax:
                    cu |= (vm > -logK - 1e-4)
                cm = (vmax[v_maj] > tau_maj) if use_maj else cu
                b2_inter[r, lo:hi] = (cu & cm).cpu()
    return mix_lg, poe_lg, b2_inter


def auroc_binary(scores, labels):
    """Exact rank-based AUROC (Mann-Whitney U) for binary labels (1=positive/error, 0=negative/correct)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Average ranks for ties
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    u = float(ranks[y].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def eval_pred_by_family(pred_3d, R_cpu, mask_2d):
    """Per-family exact, f1, fp_per_row, fn_per_row and per-relation exact on mask_2d (R, N)."""
    frels = SP.fam_rels()
    fam_out = {}
    for fam, rels in frels.items():
        n_rows = ex = tp = fp = fn = 0
        for r in rels:
            m = mask_2d[r]
            p, y = pred_3d[r][m], R_cpu[r][m]
            n_rows += int(m.sum())
            ex += int(p.eq(y).all(1).sum())
            tp += int((p & y).sum())
            fp += int((p & ~y).sum())
            fn += int((~p & y).sum())
        f1 = 1.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
        fam_out[fam] = {'exact': ex / max(n_rows, 1), 'f1': float(f1),
                        'fp_per_row': fp / max(n_rows, 1), 'fn_per_row': fn / max(n_rows, 1)}
    rel_ex = []
    for r in range(R_cpu.shape[0]):
        m = mask_2d[r]
        p, y = pred_3d[r][m], R_cpu[r][m]
        rel_ex.append(float(p.eq(y).all(1).float().mean()))
    return fam_out, rel_ex


def b2_stats(cand_3d, pred_3d, mask_2d):
    """Verify 100% B2 recall vs pred_3d and report mean candidate count per family."""
    frels = SP.fam_rels()
    tot_pos = tot_miss = 0
    by_fam = {}
    for fam, rels in frels.items():
        sz = []
        f_pos = f_miss = 0
        for r in rels:
            m = mask_2d[r]
            c, p = cand_3d[r][m], pred_3d[r][m]
            sz.extend(c.sum(1).tolist())
            f_pos += int(p.sum())
            f_miss += int((p & ~c).sum())
        tot_pos += f_pos; tot_miss += f_miss
        by_fam[fam] = {'cand_mean': float(np.mean(sz)), 'missed': f_miss,
                       'recall': 1.0 if f_pos == 0 else (f_pos - f_miss) / f_pos}
    return {'by_family': by_fam, 'total_pos': tot_pos, 'total_missed': tot_miss,
            'overall_recall': 1.0 if tot_pos == 0 else (tot_pos - tot_miss) / tot_pos}


def iou_by_family(c0_3d, c1_3d, mask_2d):
    frels = SP.fam_rels()
    out = {}
    for fam, rels in frels.items():
        vals = []
        for r in rels:
            m = mask_2d[r]
            a, b = c0_3d[r][m], c1_3d[r][m]
            inter = (a & b).sum(1).double()
            uni = (a | b).sum(1).double()
            iou = torch.where(uni > 0, inter / uni.clamp(min=1.0), torch.ones_like(uni))
            vals.extend(iou.tolist())
        out[fam] = float(np.mean(vals))
    return out


def uncertainty_diagnostics(p0_3d, p1_3d, l0_3d, pred_eval_3d, R_cpu, mask_2d):
    """Row-level AUROC of peer disagreement U_max vs single-head confidence baselines (min margin & max entropy)."""
    frels = SP.fam_rels()
    out = {'within_family_error_auroc': {}, 'family_u_max_mean': {}}
    u_all_learned, u_all_unlearned = [], []
    m_all_learned, m_all_unlearned = [], []
    e_all_learned, e_all_unlearned = [], []
    for fam, rels in frels.items():
        u_vals, neg_margin_vals, ent_vals, is_err = [], [], [], []
        for r in rels:
            m = mask_2d[r]
            p0, l0, pred, y = p0_3d[r][m], l0_3d[r][m], pred_eval_3d[r][m], R_cpu[r][m]
            err = (~pred.eq(y).all(1)).numpy()
            # single-head uncertainty baselines: -min_j |l0|, max_j H_b(p0)
            neg_mar = (-l0.abs().min(1).values).numpy()
            pc = p0.clamp(1e-7, 1.0 - 1e-7)
            ent = (-(pc * pc.log() + (1.0 - pc) * (1.0 - pc).log())).max(1).values.numpy()
            neg_margin_vals.extend(neg_mar.tolist())
            ent_vals.extend(ent.tolist())
            is_err.extend(err.tolist())
            if p1_3d is not None:
                p1 = p1_3d[r][m]
                u = (p0 - p1).abs().max(1).values.numpy()
                u_vals.extend(u.tolist())
        if u_vals:
            out['family_u_max_mean'][fam] = float(np.mean(u_vals))
        if fam in ('perm/map', 'perm/set'):
            out['within_family_error_auroc'][fam] = {
                'n_err': int(sum(is_err)), 'n_rows': len(is_err),
                'peer_u_max': auroc_binary(u_vals, is_err) if u_vals else None,
                'single_neg_margin': auroc_binary(neg_margin_vals, is_err),
                'single_max_entropy': auroc_binary(ent_vals, is_err),
            }
        fam_root = fam.split('/')[0]
        if fam_root in ('perm', 'class', 'ball'):
            u_all_learned.extend(u_vals); m_all_learned.extend(neg_margin_vals); e_all_learned.extend(ent_vals)
        elif fam_root in ('parity', 'cond'):
            u_all_unlearned.extend(u_vals); m_all_unlearned.extend(neg_margin_vals); e_all_unlearned.extend(ent_vals)
    # Family-level separation diagnostic (unlearned=1 vs learned=0)
    lbl = [0] * len(m_all_learned) + [1] * len(m_all_unlearned)
    out['unlearned_vs_learned_auroc_diagnostic'] = {
        'peer_u_max': auroc_binary(u_all_learned + u_all_unlearned, lbl) if u_all_learned else None,
        'single_neg_margin': auroc_binary(m_all_learned + m_all_unlearned, lbl),
        'single_max_entropy': auroc_binary(e_all_learned + e_all_unlearned, lbl),
    }
    return out


def fallback_3d(veto_3d, poe_3d):
    out = torch.empty_like(veto_3d)
    poe_pos = poe_3d > 0
    for r in range(veto_3d.shape[0]):
        t8 = torch.zeros_like(veto_3d[r])
        t8.scatter_(1, poe_3d[r].topk(8, dim=1).indices, True)
        v = veto_3d[r]
        out[r] = torch.where(v.any(1, keepdim=True), v, t8 & poe_pos[r])
    return out


def unlearned_fp_mean(fam_dict):
    keys = ('parity/map', 'parity/set', 'cond/map', 'cond/set')
    return float(np.mean([fam_dict[k]['fp_per_row'] for k in keys]))


# ---------------------------------------------------------------- per-job runner

def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, told_world = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'told mask mismatch'
    R_dev, told_dev = R.to(MI.DEV), told.to(MI.DEV)
    R_cpu, told_cpu, ev_cpu = R.cpu().bool(), told.cpu().bool(), ev.cpu().bool()
    s_prime = SEED + 1000
    ck_state = {'arm': arm, 'tag': tag, 'seed': SEED}

    if arm in ('base', 'base-dnoise'):
        scale = None
        if arm == 'base-dnoise':
            m_r = told_dev.sum(1).float()
            scale = torch.sqrt(torch.clamp(m_r / 819.0, max=1.0))
        views0, w0, L0, T = train_single_peer(R_dev, told_dev, s_prime, s_prime + 7, s_prime, s_prime, s_prime + 4000, scale=scale)
        t1, c1 = time.perf_counter(), time.process_time()
        cv0 = compile_peer_views(views0)
        l0, poe0, b2_0 = peer_full_matrices(cv0, w0)
        p0 = torch.sigmoid(l0)
        readouts = {'mix': l0 > 0, 'poe_views': poe0 > 0}
        res = {'weights_end': {'peer0': w0.cpu().tolist()}, 'readouts_untold': {}, 'readouts_told': {},
               'rel_untold': {}, 'b2_inter': {'mix': b2_stats(b2_0, l0 > 0, ~ev_cpu)}}
        for rname, pr in readouts.items():
            res['readouts_untold'][rname], res['rel_untold'][rname] = eval_pred_by_family(pr, R_cpu, ~ev_cpu)
            res['readouts_told'][rname], _ = eval_pred_by_family(pr, R_cpu, told_cpu)
        res['uncertainty'] = uncertainty_diagnostics(p0, None, l0, l0 > 0, R_cpu, ~ev_cpu)
        ck_state['views0'] = [{k: v.cpu() for k, v in m.state_dict().items()} for m in views0]
        ck_state['w0'] = w0.cpu()

    elif arm in ('dual-kcode', 'peer-ind'):
        if arm == 'dual-kcode':
            views0, w0, L0, heads1, w1, L1, T = train_dual_kcode(R_dev, told_dev, s_prime)
            t1, c1 = time.perf_counter(), time.process_time()
            cv0 = compile_peer_views(views0)
            cv1 = compile_kcode_peer(views0, heads1)
            ck_state['views0'] = [{k: v.cpu() for k, v in m.state_dict().items()} for m in views0]
            ck_state['heads1'] = [{k: v.cpu() for k, v in h.state_dict().items()} for h in heads1]
        else:
            views0, w0, L0, T = train_single_peer(R_dev, told_dev, s_prime, s_prime + 7, s_prime, s_prime, s_prime + 4000)
            views1, w1, L1, _ = train_single_peer(R_dev, told_dev, s_prime, s_prime + 5007, s_prime + 5000,
                                                  s_prime + 5000, s_prime + 9000)
            t1, c1 = time.perf_counter(), time.process_time()
            cv0 = compile_peer_views(views0)
            cv1 = compile_peer_views(views1)
            ck_state['views0'] = [{k: v.cpu() for k, v in m.state_dict().items()} for m in views0]
            ck_state['views1'] = [{k: v.cpu() for k, v in m.state_dict().items()} for m in views1]
        ck_state['w0'], ck_state['w1'] = w0.cpu(), w1.cpu()
        l0, _, b2_0 = peer_full_matrices(cv0, w0)
        l1, _, b2_1 = peer_full_matrices(cv1, w1)
        p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
        poe = 0.5 * (l0 + l1)
        veto = (l0 > 0) & (l1 > 0)
        fb = fallback_3d(veto, poe)
        readouts = {'peer0': l0 > 0, 'peer1': l1 > 0, 'peer-mean': 0.5 * (p0 + p1) > 0.5,
                    'peer-PoE': poe > 0, 'peer-veto': veto, 'peer-fallback': fb}
        res = {'weights_end': {'peer0': w0.cpu().tolist(), 'peer1': w1.cpu().tolist()},
               'readouts_untold': {}, 'readouts_told': {}, 'rel_untold': {},
               'b2_inter': {
                   'peer-veto': b2_stats(b2_0 & b2_1, veto, ~ev_cpu),
                   'peer-PoE': b2_stats(b2_0 | b2_1, poe > 0, ~ev_cpu),
               },
               'candidate_iou_b2': iou_by_family(b2_0, b2_1, ~ev_cpu),
               'pred_iou': iou_by_family(l0 > 0, l1 > 0, ~ev_cpu)}
        assert res['b2_inter']['peer-veto']['total_missed'] == 0, 'B2 peer-veto recall < 1!'
        assert res['b2_inter']['peer-PoE']['total_missed'] == 0, 'B2 peer-PoE recall < 1!'
        for rname, pr in readouts.items():
            res['readouts_untold'][rname], res['rel_untold'][rname] = eval_pred_by_family(pr, R_cpu, ~ev_cpu)
            res['readouts_told'][rname], _ = eval_pred_by_family(pr, R_cpu, told_cpu)
        res['uncertainty'] = uncertainty_diagnostics(p0, p1, l0, poe > 0, R_cpu, ~ev_cpu)

    else:  # views3: (lin_0, nl, lin_1)
        all_views, w, L, T = train_views3(R_dev, told_dev, s_prime)
        t1, c1 = time.perf_counter(), time.process_time()
        cv_all = compile_peer_views(all_views)
        l_mix3, l_poe3, b2_3 = peer_full_matrices(cv_all, w)
        # Also evaluate lin_0 and lin_1 individually for lin-veto-gated & IoU
        one_w = torch.ones((R.shape[0], 1), device=MI.DEV)
        l_lin0, _, b2_lin0 = peer_full_matrices([cv_all[0]], one_w)
        l_lin1, _, b2_lin1 = peer_full_matrices([cv_all[2]], one_w)
        p_lin0, p_lin1 = torch.sigmoid(l_lin0), torch.sigmoid(l_lin1)
        w_nl = w[:, 1].cpu()  # (R,)
        mix3_pos = l_mix3 > 0
        lin_veto_gated = torch.where((w_nl < 0.5)[:, None, None], (l_lin0 > 0) & (l_lin1 > 0), mix3_pos)
        readouts = {'mix3': mix3_pos, 'poe3': l_poe3 > 0, 'lin-veto-gated': lin_veto_gated,
                    'lin0': l_lin0 > 0, 'lin1': l_lin1 > 0}
        res = {'weights_end': {'views3_lin0_nl_lin1': w.cpu().tolist()},
               'readouts_untold': {}, 'readouts_told': {}, 'rel_untold': {},
               'b2_inter': {'mix3': b2_stats(b2_3, mix3_pos, ~ev_cpu)},
               'candidate_iou_lin': iou_by_family(b2_lin0, b2_lin1, ~ev_cpu),
               'pred_iou_lin': iou_by_family(l_lin0 > 0, l_lin1 > 0, ~ev_cpu)}
        assert res['b2_inter']['mix3']['total_missed'] == 0, 'B2 views3 recall < 1!'
        for rname, pr in readouts.items():
            res['readouts_untold'][rname], res['rel_untold'][rname] = eval_pred_by_family(pr, R_cpu, ~ev_cpu)
            res['readouts_told'][rname], _ = eval_pred_by_family(pr, R_cpu, told_cpu)
        res['uncertainty'] = uncertainty_diagnostics(p_lin0, p_lin1, l_mix3, l_poe3 > 0, R_cpu, ~ev_cpu)
        ck_state['views'] = [{k: v.cpu() for k, v in m.state_dict().items()} for m in all_views]
        ck_state['w'] = w.cpu()

    t2, c2 = time.perf_counter(), time.process_time()
    ck = RUNS / 'states' / f'{arm}-f{tag}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck_state, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck), 'bytes': ck.stat().st_size}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'eval_wall_seconds': t2 - t1, 'eval_cpu_seconds': c2 - c1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': T,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    prim = 'mix' if arm in ('base', 'base-dnoise') else ('poe3' if arm == 'views3' else 'peer-PoE')
    u = res['readouts_untold'][prim]
    print(f'{arm:11s} f={tag} [{prim:8s}] perm=({u["perm/map"]["exact"]:.3f}/{u["perm/set"]["exact"]:.3f}) '
          f'unlearn_fp={unlearned_fp_mean(u):.2f} in {rt["train_wall_seconds"]:.1f}s', flush=True)
    return f'{arm}-f{tag}', res, rt


# ---------------------------------------------------------------- readings & promotion rule

def check_general(d8_untold, d8_told, d8_rel, d5_untold):
    old_maps = all(d8_told[f'{f}/map']['exact'] >= 0.99 and d8_untold[f'{f}/map']['exact'] >= 0.90
                   for f in SW.OLD_FAMILIES)
    new_fams = all(d8_untold[f'{f}/set']['f1'] >= 0.90 for f in ('class', 'ball', 'order'))
    perm51 = d5_untold['perm/map']['exact'] >= 0.50 and d5_untold['perm/set']['f1'] >= 0.50
    unions = sum(d8_rel[r] >= 0.95 for r in SW.UNIONS)
    return {'general': bool(old_maps and new_fams and perm51), 'unions_ge_095': int(unions),
            'old_maps': old_maps, 'new_fams': new_fams, 'perm51': perm51}


def cell_val(d, k):
    return d[k]['f1'] if k.split('/')[0] in ('class', 'ball', 'order') else d[k]['exact']


def summarize_readings(results):
    base5 = results['base-f0.05']['readouts_untold']['mix']
    base8 = results['base-f0.8']['readouts_untold']['mix']
    base_perm51 = 0.5 * (base5['perm/map']['exact'] + base5['perm/set']['exact'])
    base_unlearn_fp = unlearned_fp_mean(base5)

    # Bit-for-bit equality sanity check (Peer 0 of dual-kcode & peer-ind matches base)
    sanity = {}
    for a in ('dual-kcode', 'peer-ind'):
        for f in ('0.05', '0.8'):
            b_u = results[f'base-f{f}']['readouts_untold']['mix']
            p0_u = results[f'{a}-f{f}']['readouts_untold']['peer0']
            sanity[f'{a}-f{f}_peer0_matches_base_max_diff'] = max(
                abs(b_u[k]['exact'] - p0_u[k]['exact']) for k in b_u)

    arms_summary = {}
    passing = []
    cost_order = ['base-dnoise', 'dual-kcode', 'views3', 'peer-ind']
    for arm in ['base'] + cost_order:
        k5 = f'{arm}-f0.05'
        k8 = 'base-f0.8' if arm == 'base-dnoise' else f'{arm}-f0.8'
        d5, d8 = results[k5], results[k8]
        # Select readout per frozen rule
        if arm in ('base', 'base-dnoise'):
            rname = 'mix'
        elif arm == 'views3':
            u_poe = d5['readouts_untold']['poe3']
            u_lv = d5['readouts_untold']['lin-veto-gated']
            p_poe = 0.5 * (u_poe['perm/map']['exact'] + u_poe['perm/set']['exact'])
            p_lv = 0.5 * (u_lv['perm/map']['exact'] + u_lv['perm/set']['exact'])
            rname = 'lin-veto-gated' if (p_lv - p_poe > 0.01) else 'poe3'
        else:
            u_poe = d5['readouts_untold']['peer-PoE']
            u_veto = d5['readouts_untold']['peer-veto']
            p_poe = 0.5 * (u_poe['perm/map']['exact'] + u_poe['perm/set']['exact'])
            p_veto = 0.5 * (u_veto['perm/map']['exact'] + u_veto['perm/set']['exact'])
            fp_poe, fp_veto = unlearned_fp_mean(u_poe), unlearned_fp_mean(u_veto)
            rname = 'peer-veto' if (p_veto - p_poe > 0.01 or (fp_veto > 0 and fp_poe / fp_veto > 2.0 and p_poe - p_veto <= 0.01)) else 'peer-PoE'

        u5 = d5['readouts_untold'][rname]
        u8 = d8['readouts_untold']['mix' if arm == 'base-dnoise' else rname]
        t8 = d8['readouts_told']['mix' if arm == 'base-dnoise' else rname]
        rel8 = d8['rel_untold']['mix' if arm == 'base-dnoise' else rname]
        perm51 = 0.5 * (u5['perm/map']['exact'] + u5['perm/set']['exact'])
        unlearn_fp = unlearned_fp_mean(u5)
        gen = check_general(u8, t8, rel8, u5)
        max_drop8 = max(cell_val(base8, k) - cell_val(u8, k) for k in base8)
        cond1 = bool(gen['general'] and gen['unions_ge_095'] == 8 and max_drop8 <= 0.01)
        cond2_perm = bool(perm51 >= base_perm51 + 0.03)
        cond2_extra = True if arm == 'base-dnoise' else bool(
            unlearn_fp <= 0.5 * base_unlearn_fp or perm51 >= HISTORICAL_S520['plain_co_fallback_perm_mean'] - 0.01)
        passed = bool(arm != 'base' and cond1 and cond2_perm and cond2_extra)
        arms_summary[arm] = {
            'chosen_readout': rname,
            'perm51_mean': perm51, 'perm51_map': u5['perm/map']['exact'], 'perm51_set': u5['perm/set']['exact'],
            'perm51_gain_vs_base': perm51 - base_perm51,
            'unlearned51_fp_mean': unlearn_fp,
            'unlearned51_fp_ratio_vs_base': unlearn_fp / max(base_unlearn_fp, 1e-9),
            'general_819': gen, 'max_drop_819_vs_base': max_drop8,
            'passes_screening': passed,
        }
        if passed:
            passing.append(arm)

    # Cheapest-first winner selection
    winner = None
    for a in passing:
        if winner is None:
            winner = a
        else:
            wa, wb = arms_summary[winner], arms_summary[a]
            if (wb['perm51_mean'] - wa['perm51_mean'] > 0.02 or
                    (wb['unlearned51_fp_mean'] > 0 and wa['unlearned51_fp_mean'] / wb['unlearned51_fp_mean'] > 2.0
                     and wb['perm51_mean'] >= wa['perm51_mean'])):
                winner = a

    return {'base_perm51_mean': base_perm51, 'base_unlearned51_fp_mean': base_unlearn_fp,
            'historical_s520': HISTORICAL_S520, 'sanity': sanity,
            'arms': arms_summary, 'passing_arms': passing, 'recommended_winner': winner}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    if workers <= 1:
        task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
        out = sorted([task(j) for j in JOBS])
    else:
        task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
        with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
            out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = summarize_readings(results)
    payload = json.dumps({'status': NAME, 'seed': SEED, 'results': results, 'readings': rd}, sort_keys=True).encode()
    if SMOKE:
        DUR.atomic_write(f'{REPORT}.json', payload)
    else:
        DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(payload, compresslevel=9, mtime=0))
    rt = {
        'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv),
        'revision': MI.X.git('rev-parse', 'HEAD'),
        'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'contract_sha256': hashlib.sha256((MI.ROOT / 'docs' / 'memory-interface-v6-disagreement-pilot.md').read_bytes()).hexdigest(),
        'scientific_uncompressed_sha256': hashlib.sha256(payload).hexdigest(),
        'device': str(MI.DEV),
        'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
        'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
        'dtype': 'float32 params; float64 LogMixture/PoE', 'workers': workers,
        'wall_seconds': time.perf_counter() - t0,
        'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
        'tasks': {k: r for k, _, r in out},
    }
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(rd), indent=1))


if __name__ == '__main__':
    main()
