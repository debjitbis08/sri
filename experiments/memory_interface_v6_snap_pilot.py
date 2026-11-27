"""Snap and chains pilot: docs/memory-interface-v6-snap-pilot.md. The heads contract's `noise` heads (mix2-cos, kb4,
annealed branch-score noise) on the expanded set world, with a K-query snap per view, probe seed 520, f = 0.05 and 0.8.

Heads: trained as SW.train_mix(arm='noise'), except that the branch-score noise comes from seeded per-view generators
(SW.Noisy uses the unseeded global CUDA generator, so its fits do not repeat). Snaps read detached codes and draw from
their own generators, so the heads are bit-for-bit those of a heads-only run (checked by check_heads_unchanged).

Snaps (one per view, the general probe's KPred: K = 4 bilinear queries Q_rk E_i read against the view's keys, combined
by logsumexp), in four variants that share their initial values:
  plain-co     trained alongside the heads on E_v.detach(), same batches, own AdamW and cosine schedule
  noisy-co     as plain-co, plus sigma(t) eps on each branch score in training forwards (the heads' schedule; one draw per
               relation, branch and source row, from the snap's own CUDA generator)
  plain-after  trained after the heads on the final frozen codes: same batches, same stream, same schedule
  noisy-after  as plain-after with the noise
Each variant keeps its own prequential Fixed Share weights over views (pilot 6's answer likelihood, eta 0.1, alpha 0.01),
scored when a told row arrives and before any part of the learner trains on it (for -co variants; -after variants
score rows the frozen codes were already trained on: that is the leakage check).

Mixture logits are computed in log space, l = logsumexp_v(log w_v - softplus(-s_v)) - logsumexp_v(log w_v - softplus(s_v)),
so rankings are exact (P5.Mixture clamps p to [1e-7, 1 - 1e-7] and ties candidates beyond about +-16). Threshold reads
of the heads use P5.Mixture, as every earlier v6 study did.

Chains at f = 0.8 only, over v5's 20 relations (v3's draws), with MI.run_chain and v1's five arms; MI.hop_chunk is
replaced by a two-view hop (see hop_chunk_mix).

Usage: NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_snap_pilot
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import math
import multiprocessing
import os
import platform
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_sets_world as SW

P5, P2, MI, TF, DUR, V4, NS = SW.P5, SW.P2, SW.MI, SW.TF, SW.DUR, SW.V4, SW.NS
N, K, H, D, VIEWS = SW.N, SW.K, SW.H, SW.D, SW.VIEWS
NAME = 'memory-interface-v6-snap-pilot' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
FRACS = ('0.05', '0.8')
JOBS = [('noise', f) for f in FRACS]
NOISES = ('plain', 'noisy')
TIMINGS = ('co', 'after')
VARIANTS = [f'{a}-{b}' for b in TIMINGS for a in NOISES]
LIVE_SHARE = 0.05                                                # a branch is live if it wins >= 5% of told answers
N_OLD = SW.N_OLD
TOL = 0.02


# ---------------------------------------------------------------- learners

class View(SW.Noisy):
    """SW.Noisy (no new parameters, same construction) with two changes: the branch-score noise is drawn from the view's
    own seeded CUDA generator (SW.Noisy draws from the unseeded global one, so its fits do not repeat), and candidate
    scoring for the chains."""
    gen = None

    def logits(self, rel, src, cand=None):
        if cand is None:
            one = isinstance(rel, int)
            r = torch.as_tensor([rel] if one else rel, device=self.z.device)
            E, c = self.E, self.kcode[r]
            M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
            s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E) + \
                self.kbias[r][:, :, None, None]
            if self.training and self.sigma > 0:
                s = s + self.sigma * torch.randn(s.shape[:3] + (1,), device=s.device, generator=self.gen)
            out = torch.logsumexp(s, dim=1)
            return out[0] if one else out
        E, c = self.E, self.kcode[rel]
        M = (torch.einsum('kh,hde->kde', c[:, :H], self.B) + torch.einsum('kh,hed->kde', c[:, H:], self.B))
        s = torch.einsum('ksd,scd->ksc', torch.einsum('kde,se->ksd', M, E[src]), E[cand])
        return torch.logsumexp(s + self.kbias[rel][:, None, None], dim=0)


class Snap(torch.nn.Module):
    """The general probe's KPred, with optional annealed branch-score noise drawn from its own generator."""

    def __init__(self, n_rel, seed, gen=None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.Q = torch.nn.Parameter(torch.randn(n_rel, K, D, D, generator=g) / D)
        self.b = torch.nn.Parameter(torch.zeros(n_rel, K))
        self.sigma, self.gen = 0.0, gen

    def branch_scores(self, rels, Es, E):
        q = torch.einsum('rkde,se->rksd', self.Q[rels], Es)
        return torch.einsum('rksd,cd->rksc', q, E) + self.b[rels][:, :, None, None]

    def scores(self, rels, Es, E):
        s = self.branch_scores(rels, Es, E)
        if self.training and self.sigma > 0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), device=s.device, generator=self.gen)
        return torch.logsumexp(s, dim=1)


class SnapRead:
    """A snap read against one view's keys, with the heads' interface: logits(rel, src[, cand])."""

    def __init__(self, snap, E):
        self.snap, self.E = snap, E

    def logits(self, rel, src, cand=None):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.E.device)
        if cand is None:
            out = self.snap.scores(r, self.E[src], self.E)
            return out[0] if one else out
        q = torch.einsum('kde,se->ksd', self.snap.Q[rel], self.E[src])
        s = torch.einsum('ksd,scd->ksc', q, self.E[cand]) + self.snap.b[rel][:, None, None]
        return torch.logsumexp(s, dim=0)


class LogMixture:
    """logit of sum_v w_rv sigmoid(s_v), computed in log space and float64. With one view active the mixture's p
    saturates below max_v w_rv, so float32 ties every candidate above about s = 19; float64 keeps unit steps ordered
    to about s = 40. The returned logits stay float64."""

    def __init__(self, members, w):
        self.members, self.lw = members, torch.log(w.double())

    def logits(self, rel, src, cand=None):
        s = torch.stack([m.logits(rel, src, cand) if cand is not None else m.logits(rel, src)
                         for m in self.members]).double()
        lw = self.lw[rel]                                                          # (V,) or (R, V)
        lw = lw.reshape(lw.shape + (1,) * (s.dim() - lw.dim())) if lw.dim() == 1 else \
            lw.T.reshape((lw.shape[1], lw.shape[0]) + (1,) * (s.dim() - 2))
        return torch.logsumexp(lw - F.softplus(-s), 0) - torch.logsumexp(lw - F.softplus(s), 0)


def prequential_update(w, L, lgs, new, R, col):
    V = w.shape[1]
    for r, i in new:
        nll = torch.stack([P5.ROW_NLL(lg[r, col[i]], R[r, i]) for lg in lgs])
        L[r] += nll
        wr = w[r] * torch.exp(-P5.ETA * (nll - nll.min()))
        wr = wr / wr.sum()
        w[r] = (1 - P5.ALPHA) * wr + P5.ALPHA / V


def snap_opt(snaps, T):
    opt = torch.optim.AdamW([{'params': [s.Q for s in snaps], 'weight_decay': V4.WD},
                             {'params': [s.b for s in snaps], 'weight_decay': 0.}], lr=V4.LR)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda t: NS.lr_cos(t, T))


def make_snaps(nr, seed, noisy):
    out = []
    for j in range(len(VIEWS)):
        gen = torch.Generator(device=MI.DEV).manual_seed(seed + 3000 + 100 * j) if noisy else None
        out.append(Snap(nr, seed + 2000 + 100 * j, gen).to(MI.DEV))
    for s in out:
        s.eval()
    return out


class SnapSet:
    """One snap variant: a snap per view, its optimizer, prequential weights and log."""

    def __init__(self, nr, seed, noisy, T):
        self.noisy = noisy
        self.snaps = make_snaps(nr, seed, noisy)
        self.opt, self.sched = snap_opt(self.snaps, T)
        V = len(VIEWS)
        self.w = torch.full((nr, V), 1.0 / V, device=MI.DEV)
        self.L = torch.zeros(nr, V, device=MI.DEV)
        self.log = []

    def score(self, Es, allr, st, new, R, col):
        with torch.no_grad():
            lgs = [s.scores(allr, E[st], E) for s, E in zip(self.snaps, Es)]
        prequential_update(self.w, self.L, lgs, new, R, col)

    def step(self, Es, allr, src, R, avail, sigma):
        self.opt.zero_grad()
        if bool(avail[:, src].any()):
            for s in self.snaps:
                s.sigma = sigma if self.noisy else 0.0
                s.train()
            loss = sum(MI.balanced(s.scores(allr, E[src], E), R[:, src], avail[:, src]).mean()
                       for s, E in zip(self.snaps, Es))
            for s in self.snaps:
                s.eval()
            loss.backward()
            self.opt.step()
        self.sched.step()

    def reads(self, Es):
        return [SnapRead(s, E) for s, E in zip(self.snaps, Es)]


def train_all(R, told, ev, seed, snaps=True):
    """SW.train_mix(arm='noise') with two snap variants trained alongside (on E_v.detach()). The heads' code path and
    parameter order are SW.train_mix's; the heads' noise comes from seeded per-view generators. snaps=False trains the
    heads alone (the smoke check that the snaps leave the heads bit-for-bit unchanged)."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed, False).z.to(MI.DEV)
    views = [View(v, z, nr, seed + 100 * j).to(MI.DEV) for j, v in enumerate(VIEWS)]
    for j, m in enumerate(views):
        m.gen = torch.Generator(device=MI.DEV).manual_seed(seed + 4000 + 100 * j)
        m.eval()
    named = [(k, p) for m in views for k, p in m.named_parameters()]
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: NS.lr_cos(t, T))
    events = P5.reveal_schedule(told, seed, T)
    avail = torch.zeros_like(told)
    V = len(views)
    w = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L = torch.zeros(nr, V, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    sets = {f'{a}-co': SnapSet(nr, seed, a == 'noisy', T) for a in NOISES} if snaps else {}
    ev_i, log = 0, []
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
                for r, i in new:
                    nll = torch.stack([P5.ROW_NLL(lg[r, col[i]], R[r, i]) for lg in lgs])
                    L[r] += nll
                    wr = w[r] * torch.exp(-P5.ETA * (nll - nll.min()))
                    wr = wr / wr.sum()
                    w[r] = (1 - P5.ALPHA) * wr + P5.ALPHA / V
                Es = [m.E for m in views]
                for ss in sets.values():
                    ss.score(Es, allr, st, new, R, col)
                for r, i in new:
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        with torch.no_grad():
            Es = [m.E for m in views]                                              # E_v.detach() at this update
        opt.zero_grad()
        if bool(avail[:, src].any()):
            for m in views:
                m.sigma = SW.sigma_at(t, T)
                m.train()
            loss = sum(MI.balanced(m.logits(allr, src), R[:, src], avail[:, src]).mean() for m in views)
            for m in views:
                m.eval()
            loss.backward()
            opt.step()
        sched.step()
        for ss in sets.values():
            ss.step(Es, allr, src, R, avail, SW.sigma_at(t, T))
        if (t + 1) % NS.EVERY == 0:
            log.append({'update': t + 1, 'sigma': SW.sigma_at(t, T), 'weights': w.tolist(),
                        'views': {v: {'told': P2.family_reads(m, R, told), 'untold': P2.family_reads(m, R, ~ev)}
                                  for v, m in zip(VIEWS, views)}})
            for ss in sets.values():
                ss.log.append(snap_log(t, ss, [m.E for m in views], R, ev))
    for m in views:
        for p in m.parameters():
            p.requires_grad_(False)
    return views, w, L, log, sets, T


def snap_log(t, ss, Es, R, ev):
    with torch.no_grad():
        return {'update': t + 1, 'weights': ss.w.tolist(),
                'views': {v: {'untold': P2.family_reads(m, R, ~ev)} for v, m in zip(VIEWS, ss.reads(Es))}}


def train_after(views, R, told, ev, seed, T):
    """The -after variants: the same stream, batches and schedule as train_all, on the final frozen codes."""
    nr = R.shape[0]
    with torch.no_grad():
        Es = [m.E for m in views]
    events = P5.reveal_schedule(told, seed, T)
    avail = torch.zeros_like(told)
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    sets = {f'{a}-after': SnapSet(nr, seed, a == 'noisy', T) for a in NOISES}
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            srcs = sorted({i for _, i in new})
            col = {i: k for k, i in enumerate(srcs)}
            st = torch.tensor(srcs, device=MI.DEV)
            for ss in sets.values():
                ss.score(Es, allr, st, new, R, col)
            for r, i in new:
                avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        for ss in sets.values():
            ss.step(Es, allr, src, R, avail, SW.sigma_at(t, T))
        if (t + 1) % NS.EVERY == 0:
            for ss in sets.values():
                ss.log.append(snap_log(t, ss, Es, R, ev))
    return sets


# ---------------------------------------------------------------- reads

def fam_rels():
    out = {}
    for r, (fam, kind) in enumerate(zip(SW.V6.FAMILY, P2.KINDS)):
        out.setdefault(f'{fam}/{kind}', []).append(r)
    return out


def snap_extras(mix, R, rows):
    """Per family on the given rows: false positives per row; for maps, top-1 = answer and the share of rows whose
    top two logits tie exactly (ranking lost to saturation)."""
    out = {}
    with torch.no_grad():
        for key, rels in fam_rels().items():
            fp, nrow, top, tie = 0., 0., 0., 0.
            for r in rels:
                src = torch.nonzero(rows[r]).flatten()
                lg = mix.logits(r, src)
                y = R[r, src].bool()
                fp += float(((lg > 0) & ~y).sum()); nrow += len(src)
                if key.endswith('/map'):
                    top += float(y.gather(1, lg.argmax(1, keepdim=True)).sum())
                    t2 = lg.topk(2, dim=1).values
                    tie += float((t2[:, 0] == t2[:, 1]).sum())
            out[key] = {'fp_per_row': fp / max(nrow, 1)}
            if key.endswith('/map'):
                out[key]['top1'] = top / max(nrow, 1)
                out[key]['top1_tied'] = tie / max(nrow, 1)
    return out


def snap_live(snap, E, R, told):
    """Per relation: share of told answers won by each branch, and the number of branches with share >= 5%."""
    out = []
    with torch.no_grad():
        for r in range(R.shape[0]):
            src = torch.nonzero(told[r]).flatten()
            s = snap.branch_scores(torch.tensor([r], device=MI.DEV), E[src], E)[0]        # (K, S, n)
            win = s.argmax(0)[R[r, src].bool()]
            share = torch.bincount(win, minlength=K).float() / max(len(win), 1)
            out.append({'share': share.tolist(), 'live': int((share >= LIVE_SHARE).sum())})
    return out


def fusion_mix(heads, snap, R, rows):
    """v4's fusion rules per family, with log-space mixtures (exact top-8 ranking)."""
    out = {}
    with torch.no_grad():
        for key, rels in fam_rels().items():
            acc = {a: [0, 0, 0, 0, 0] for a in V4.FUSE}
            for r in rels:
                src = torch.nonzero(rows[r])[:, 0]
                if len(src) == 0:
                    continue
                y = R[r, src].bool()
                sc = torch.cat([snap.logits(r, src[lo:lo + 128]) for lo in range(0, len(src), 128)])
                lg = torch.cat([heads.logits(r, src[lo:lo + 128]) for lo in range(0, len(src), 128)])
                sn, hd = sc > 0, lg > 0
                top = torch.zeros_like(sn)
                top.scatter_(1, sc.topk(min(V4.TOP, N), 1).indices, True)
                veto = sn & hd
                m = {'snap': sn, 'heads': hd, 'veto': veto,
                     'fallback': torch.where(veto.any(1, keepdim=True), veto, top & hd), 'sum': top & (sc + lg > 0)}
                ex = {a: v.eq(y).all(1) for a, v in m.items()}
                ex['either'] = ex['snap'] | ex['heads']
                m['either'] = torch.where(ex['snap'][:, None], sn, hd)
                for a in V4.FUSE:
                    d = acc[a]
                    d[0] += len(src); d[1] += int(ex[a].sum()); d[2] += int((m[a] & y).sum())
                    d[3] += int((m[a] & ~y).sum()); d[4] += int((~m[a] & y).sum())
            out[key] = {a: {'exact': e / max(n_, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1)}
                        for a, (n_, e, tp, fp, fn) in acc.items()}
    return out


# ---------------------------------------------------------------- chains

class ChainHeads:
    """What MI.run_chain needs from `heads` (an `E`, unused by read_scores), plus the log-space heads mixture, the
    views' codes and the heads' weights for the two-view hop."""

    def __init__(self, mix, Es, w):
        self.mix, self.Es, self.w = mix, Es, w
        self.E = None


def hop_chunk_mix(arm, heads, pred, r, members):
    """MI.hop_chunk for two views. heads-all: the heads mixture on all n. shortlist-source: the K_SHORT keys with the
    highest heads-weighted cosine sum_v w_rv cos(E_v[i], E_v[j]). shortlist-query, snap, snap-critic: as MI, with the
    snap mixture's logits as the read score. head_evals counts (source, candidate) pair checks through the mixture
    (each costs one evaluation per view)."""
    st = {'head_evals': 0, 'cand': [], 'snap': [], 'query': None}
    m = torch.tensor(members, device=MI.DEV)
    if arm == 'heads-all':
        lg = heads.mix.logits(r, m)
        st['head_evals'] = len(m) * N
        return [set(torch.nonzero(row > 0)[:, 0].tolist()) for row in lg], st
    if arm == 'shortlist-source':
        sim = sum(heads.w[r, v] * (E[m] @ E.T) for v, E in enumerate(heads.Es))
        cand = sim.topk(MI.K_SHORT).indices
    else:
        score = pred.logits(r, m)
        st['query'] = torch.cat([score, score.new_zeros(len(m), 1)], 1)
        if arm == 'shortlist-query':
            cand = score.topk(MI.K_SHORT).indices
        else:
            pos = score > 0
            snap = [torch.nonzero(row)[:, 0] for row in pos]
            st['snap'] = [set(x.tolist()) for x in snap]
            if arm == 'snap':
                return st['snap'], st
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


def read_scores(q, E):
    """run_chain's margin read: the two-view hop keeps the snap mixture's scores in st['query'] (plus a zero column)."""
    return q[:, :-1]


MI.hop_chunk = hop_chunk_mix                                    # MI.hop and MI.run_chain call these by module name;
MI.read_memory = read_scores                                    # v6 had set read_memory to its K-query read (read_k)


def chains_all(heads, snaps, R, told, chains, starts):
    Rn, toldn = R.cpu().numpy(), told.cpu().numpy()
    run = lambda arm, pred: {kind: [MI.run_chain(arm, heads, pred, Rn, toldn, seq, s0)
                                    for seq, s0 in zip(chains[kind], starts[kind])] for kind in ('map', 'set')}
    out = {'heads-all': run('heads-all', None), 'shortlist-source': run('shortlist-source', None)}
    for v, mix in snaps.items():
        for arm in ('shortlist-query', 'snap', 'snap-critic'):
            out[f'{arm}/{v}'] = run(arm, mix)
    return out


# ---------------------------------------------------------------- run

def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, chains, starts, told_world = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:N_OLD], told_world[:N_OLD]), 'chain told rows differ from the world told mask'
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log, sets, T = train_all(R, told, ev, SEED + 1000)
    t1, c1 = time.perf_counter(), time.process_time()
    sets.update(train_after(views, R, told, ev, SEED + 1000, T))
    t2, c2 = time.perf_counter(), time.process_time()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'rel_untold': SW.rel_reads(mix, R, ~ev), 'rel_told': SW.rel_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'branches': {v: SW.branches(m, told) for v, m in zip(VIEWS, views)},
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'family': SW.V6.FAMILY, 'kinds': P2.KINDS, 'snaps': {}}
    with torch.no_grad():
        Es = [m.E for m in views]
        hmix = LogMixture(views, w)
        res['heads_logmix_untold'] = P2.family_reads(hmix, R, ~ev)                # equals 'untold' up to ties at 0
        smix = {}
        for v, ss in sets.items():
            reads = ss.reads(Es)
            sm = LogMixture(reads, ss.w)
            smix[v] = sm
            res['snaps'][v] = {
                'untold': P2.family_reads(sm, R, ~ev), 'told': P2.family_reads(sm, R, told),
                'rel_untold': SW.rel_reads(sm, R, ~ev), 'rel_told': SW.rel_reads(sm, R, told),
                'untold_heads_w': P2.family_reads(LogMixture(reads, w), R, ~ev),
                'views_untold': {x: P2.family_reads(m, R, ~ev) for x, m in zip(VIEWS, reads)},
                'views_told': {x: P2.family_reads(m, R, told) for x, m in zip(VIEWS, reads)},
                'extras_untold': snap_extras(sm, R, ~ev),
                'live': {x: snap_live(s, E, R, told) for x, s, E in zip(VIEWS, ss.snaps, Es)},
                'weights_end': ss.w.tolist(), 'prequential_nll': ss.L.tolist(), 'log': ss.log,
                'fusion_untold': fusion_mix(hmix, sm, R, ~ev), 'fusion_told': fusion_mix(hmix, sm, R, told)}
        t3, c3 = time.perf_counter(), time.process_time()
        if tag == '0.8':
            res['chains'] = chains_all(ChainHeads(hmix, Es, w), smix, R, told, chains, starts)
    t4, c4 = time.perf_counter(), time.process_time()
    ck = RUNS / 'states' / f'{arm}-f{tag}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'views': [{k: v.cpu() for k, v in m.state_dict().items()} for m in views], 'w': w.cpu(),
                'snaps': {v: {'snaps': [{k: x.cpu() for k, x in s.state_dict().items()} for s in ss.snaps],
                              'w': ss.w.cpu()} for v, ss in sets.items()}}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck), 'bytes': ck.stat().st_size}
    rt = {'heads_and_co_snaps_wall_seconds': t1 - t0, 'heads_and_co_snaps_cpu_seconds': c1 - c0,
          'after_snaps_wall_seconds': t2 - t1, 'after_snaps_cpu_seconds': c2 - c1,
          'single_hop_reads_wall_seconds': t3 - t2, 'single_hop_reads_cpu_seconds': c3 - c2,
          'chains_wall_seconds': t4 - t3, 'chains_cpu_seconds': c4 - c3,
          'process_cpu_seconds': time.process_time() - c0, 'updates': T,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, tag, 'heads', {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    for v in sets:
        print(' ', v, {k: round(x['exact'], 3) for k, x in res['snaps'][v]['untold'].items()}, flush=True)
    return f'{arm}-f{tag}', res, rt


# ---------------------------------------------------------------- readings

PERM_RELS = [r for r in range(N_OLD) if SW.V5.FAMILY[r] == 'perm']


def snap_per_variant(res, v):
    a, b = res['noise-f0.8']['snaps'][v], res['noise-f0.05']['snaps'][v]
    out = {'unions >= 0.95 at 819 (of 8)': sum(a['rel_untold'][r]['exact'] >= 0.95 for r in SW.UNIONS),
           'old maps at 819 (told >= 0.99, untold >= 0.90)': all(
               a['told'][f'{f}/map']['exact'] >= 0.99 and a['untold'][f'{f}/map']['exact'] >= 0.90
               for f in SW.OLD_FAMILIES),
           'new families learned at 819 (F1 >= 0.90)': {f: a['untold'][f'{f}/set']['f1'] >= 0.90
                                                        for f in ('class', 'ball', 'order')},
           'perm learns at 51 (maps >= 0.50, set F1 >= 0.50)':
               b['untold']['perm/map']['exact'] >= 0.50 and b['untold']['perm/set']['f1'] >= 0.50}
    out['general'] = out['old maps at 819 (told >= 0.99, untold >= 0.90)'] and \
        all(out['new families learned at 819 (F1 >= 0.90)'].values()) and out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)']
    for tag, d in (('819', a), ('51', b)):
        out[f'nl weight on perm relations at {tag} (mean)'] = float(np.mean([d['weights_end'][r][1] for r in PERM_RELS]))
        out[f'extra answers per untold row at {tag}'] = {k: round(x['fp_per_row'], 3)
                                                        for k, x in d['extras_untold'].items()}
    return out


def chain_readings(c):
    out = {}
    last = lambda arm, kind, f: float(np.mean([ch[-1][f] for ch in c[arm][kind] if ch[-1][f] is not None] or [np.nan]))
    allh = lambda arm, kind, f: [x[f] for ch in c[arm][kind] for x in ch if x[f] is not None]
    for arm in c:
        e8, s3 = last(arm, 'map', 'exact'), last(arm, 'set', 'f1')
        out[arm] = {'map exact d8': e8, 'set F1 d3': s3, 'holds (both >= 0.80)': bool(e8 >= .80 and s3 >= .80),
                    'head evals per row d1 (pair checks)': float(np.mean([ch[0]['head_evals_per_row']
                                                                         for ch in c[arm]['map']]))}
        if arm.startswith('snap-critic'):
            fa, fr = allh(arm, 'map', 'critic_false_accept'), allh(arm, 'map', 'critic_false_reject')
            out[arm]['critic false accept (map)'] = float(np.mean(fa)) if fa else None
            out[arm]['critic false reject (map)'] = float(np.mean(fr)) if fr else None
            out[arm]['critic separates (both <= 0.05)'] = bool(fa and fr and np.mean(fa) <= .05 and np.mean(fr) <= .05)
            v = arm.split('/')[1]
            out[arm]['critic adds (snap-critic - snap, map d8 >= 0.05)'] = bool(e8 - last(f'snap/{v}', 'map', 'exact') >= .05)
    return out


def readings(res):
    out = {}
    if not all(f'noise-f{f}' in res for f in FRACS):
        return out
    out['snaps'] = {v: snap_per_variant(res, v) for v in VARIANTS}
    diff = {}
    for x in NOISES:
        for f in FRACS:
            ca, cb = SW.cells(res[f'noise-f{f}']['snaps'][f'{x}-co']), SW.cells(res[f'noise-f{f}']['snaps'][f'{x}-after'])
            diff[f'{x} @ {f}'] = {k: round(cb[k] - ca[k], 3) for k in ca}
    out['after - co per cell'] = diff
    out['moving-target penalty (some cell after - co > 0.02)'] = {k: any(v > TOL for v in d.values())
                                                                   for k, d in diff.items()}
    hw = float(np.mean([res['noise-f0.05']['weights_end'][r][1] for r in PERM_RELS]))
    out['heads nl weight on perm relations at 51 (mean)'] = hw
    key = 'nl weight on perm relations at 51 (mean)'
    out['leak at 51 (after - co nl weight on perm >= 0.10)'] = {
        x: bool(out['snaps'][f'{x}-after'][key] - out['snaps'][f'{x}-co'][key] >= 0.10) for x in NOISES}
    if 'chains' in res['noise-f0.8']:
        out['chains'] = chain_readings(res['noise-f0.8']['chains'])
    return out


def check_heads_unchanged(tag='0.05'):
    """Heads trained with and without the -co snaps, and twice without: end weights and every view parameter must be
    identical. Run in smoke mode (EV_CHECK=1) before the launch."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    fits = [train_all(R, told, ev, SEED + 1000, snaps=x) for x in (True, False, False)]
    same = lambda a, b: torch.equal(a[1], b[1]) and all(torch.equal(p, q) for m, k in zip(a[0], b[0])
                                                        for p, q in zip(m.parameters(), k.parameters()))
    out = {'with snaps == heads alone': same(fits[0], fits[1]), 'heads alone repeats': same(fits[1], fits[2])}
    print(json.dumps(out))
    return out


def main():
    if os.environ.get('EV_CHECK'):
        check_heads_unchanged()
        return
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'runner_sha256': MI.nc.sha256(__file__), 'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
          'seed_policy': f'seed {SEED}; world seed*10+n; s = seed+1000: views s(+100j), batches s+7, snap init s+2000(+100j), '
                         f'snap noise generator s+3000(+100j), heads noise generator s+4000(+100j)', 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(rd), indent=1))


if __name__ == '__main__':
    main()
