"""Expanded set world probe: docs/memory-interface-v6-sets-world.md. v5's world (12 maps, 8 two-map unions) plus six
set relations of other kinds, appended so every earlier relation, told mask and seed is unchanged:

  class/lin    j such that z_j[c] = s z_i[c']                          (512 answers; linear equivalence class)
  class/par    j such that z_j[a] z_j[b] = s z_i[c']                   (512 answers; parity class)
  ball/r1      j within Hamming distance 1 of T(z_i), T a signed perm  (11 answers)
  ball/r2      j within Hamming distance 2 of T(z_i)                   (56 answers)
  order/bin    j such that f(z_j) > f(z_i), f = binary value of the bits in a seeded order (0..1023 answers)
  order/gauss  j such that w.z_j > w.z_i, w Gaussian                    (0..1023 answers)

The model is stage B's mix2-cos (views lin and nl, prequential mixture, cosine from update 0) with three readouts,
the same in both views:

  base   kb4 as is
  noise  kb4 with Gaussian noise sigma(t) eps_rks added to each branch score before the logsumexp, during training
         only; one draw per relation, branch and source row (shared over candidates); sigma(t) = SIG0 times a cosine
         from 1 to 0 over the first half of training, then 0
  caps   gated unit-norm branch queries: s_rk = gamma_rk sigmoid(u_rk . E_i + c_rk) normalize(M_rk E_i) . E_j + b_rk
         (comparison foil: constant-radius caps)

Probe seed 520, f = 0.05 and 0.8, heads only. Seeds 546-547 are not used.

Usage: NFI_DEVICE=cuda EV_WORKERS=6 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_sets_world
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

from experiments import memory_interface_v6_mix_cos as MC
from experiments import memory_interface_v5 as V5
from experiments import memory_interface_v2 as V2

NS, P5, P6 = MC.NS, MC.P5, MC.P6
P2, V6, MI, TF, DUR, V4, N, K, H, D = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR, P5.V4, P5.N, P5.K, P5.H, P5.D
NAME = 'memory-interface-v6-sets-world' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
ARMS = ('base', 'noise', 'caps')
FRACS = ('0.05', '0.8')
JOBS = [(a, f) for a in ARMS for f in FRACS]
VIEWS = MC.VIEWS
SIG0 = 2.0                                                       # initial branch-score noise, fixed before the run
NOISE_END = 0.5                                                  # noise reaches 0 at this fraction of training
LIVE = 5.0
NEW = (('class', 'lin'), ('class', 'par'), ('ball', 'r1'), ('ball', 'r2'), ('order', 'bin'), ('order', 'gauss'))
OLD_FAMILIES = V5.FAMILIES
V6.FAMILIES = OLD_FAMILIES + ('class', 'ball', 'order')
V6.FAMILY = V5.FAMILY + [f for f, _ in NEW]
N_OLD = len(V5.FAMILY)


def new_relations(seed, n):
    P = int(round(np.log2(n)))
    g = np.random.default_rng(seed * 10 + n)
    bits = ((np.arange(n)[:, None] >> np.arange(P)) & 1).astype(float)
    z = (2 * bits - 1)[g.permutation(n)]                         # v5's entity features, same draw
    gn = np.random.default_rng(seed * 10 + n + 31)
    out = []
    for fam, var in NEW:
        if fam == 'class':
            c2, s = int(gn.integers(P)), float(gn.choice([-1., 1.]))
            if var == 'lin':
                lhs = z[:, int(gn.integers(P))]
            else:
                a, b = gn.choice(P, 2, replace=False)
                lhs = z[:, a] * z[:, b]
            m = lhs[None, :] == s * z[:, c2][:, None]
        elif fam == 'ball':
            t = V5.rule(gn, P, 'perm')(z)
            ham = (P - t @ z.T) / 2
            m = ham <= (1 if var == 'r1' else 2)
        else:
            if var == 'bin':
                f = ((z[:, gn.permutation(P)] + 1) / 2) @ (2. ** np.arange(P))
            else:
                f = z @ gn.standard_normal(P)
            m = f[None, :] > f[:, None]
        out.append(m)
    return np.stack(out)


_v5_world = V5.world


def world(seed, n):
    R, kinds, chains, starts, told = _v5_world(seed, n)
    new = torch.tensor(new_relations(seed, n))
    gt = np.random.default_rng(seed * 10 + n + 37)
    t2 = np.ones((len(NEW), n), bool)
    for r in range(len(NEW)):
        t2[r, gt.permutation(n)[:int(round(MI.UNTOLD * n))]] = False
    return torch.cat([R, new]), kinds + ['set'] * len(NEW), chains, starts, torch.cat([told, torch.tensor(t2)])


V2._world = world


class Noisy(P5.View):
    sigma = 0.0

    def logits(self, rel, src):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.z.device)
        E, c = self.E, self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
        s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E) + self.kbias[r][:, :, None, None]
        if self.training and self.sigma > 0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), device=s.device)
        out = torch.logsumexp(s, dim=1)
        return out[0] if one else out


class Caps(P5.View):
    def __init__(self, kind, z, n_rel, seed):
        super().__init__(kind, z, n_rel, seed)
        self.u = torch.nn.Parameter(torch.zeros(n_rel, K, D))
        self.c = torch.nn.Parameter(torch.full((n_rel, K), 2.0))
        self.lgamma = torch.nn.Parameter(torch.full((n_rel, K), math.log(10.)))

    def logits(self, rel, src):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.z.device)
        E, c = self.E, self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
        q = F.normalize(torch.einsum('rkde,se->rksd', M, E[src]), dim=-1)
        gate = torch.sigmoid(torch.einsum('rkd,sd->rks', self.u[r], E[src]) + self.c[r][:, :, None])
        q = q * (self.lgamma[r].exp()[:, :, None] * gate)[..., None]
        out = torch.logsumexp(torch.einsum('rksd,cd->rksc', q, E) + self.kbias[r][:, :, None, None], dim=1)
        return out[0] if one else out


CLS = {'base': P5.View, 'noise': Noisy, 'caps': Caps}


def sigma_at(t, T):
    t1 = NOISE_END * T
    return SIG0 * 0.5 * (1 + math.cos(math.pi * t / t1)) if t < t1 else 0.0


def train_mix(R, told, ev, seed, arm):
    """MC.train_mix with the arm's readout class and the noise schedule; views stay in eval mode except for the
    training forward, so scoring and reads are noise-free."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed, False).z.to(MI.DEV)
    views = [CLS[arm](v, z, nr, seed + 100 * j).to(MI.DEV) for j, v in enumerate(VIEWS)]
    for m in views:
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
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        if bool(avail[:, src].any()):
            for m in views:
                m.sigma = sigma_at(t, T)
                m.train()
            loss = sum(MI.balanced(m.logits(allr, src), R[:, src], avail[:, src]).mean() for m in views)
            for m in views:
                m.eval()
            loss.backward()
            opt.step()
        sched.step()
        if (t + 1) % NS.EVERY == 0:
            log.append({'update': t + 1, 'sigma': sigma_at(t, T), 'weights': w.tolist(),
                        'views': {v: {'told': P2.family_reads(m, R, told), 'untold': P2.family_reads(m, R, ~ev)}
                                  for v, m in zip(VIEWS, views)}})
    for m in views:
        for p in m.parameters():
            p.requires_grad_(False)
    return views, w, L, log


def branches(m, told):
    out = []
    with torch.no_grad():
        for r in range(m.kcode.shape[0]):
            d = {'kcode_norm': m.kcode[r].norm(dim=-1).tolist(), 'live': int((m.kcode[r].norm(dim=-1) > LIVE).sum())}
            if isinstance(m, Caps):
                src = torch.nonzero(told[r]).flatten()
                gate = torch.sigmoid(m.u[r] @ m.E[src].T + m.c[r][:, None]).mean(1)
                d['gate_mean'], d['gamma'] = gate.tolist(), m.lgamma[r].exp().tolist()
                d['live'] = int((gate * m.lgamma[r].exp() > 1.0).sum())
            out.append(d)
    return out


def rel_reads(m, R, rows):
    """Per relation: exact and F1 on the given rows."""
    out = []
    with torch.no_grad():
        for r in range(R.shape[0]):
            src = torch.nonzero(rows[r]).flatten()
            pr, y = m.logits(r, src) > 0, R[r, src].bool()
            tp, fp, fn = float((pr & y).sum()), float((pr & ~y).sum()), float((~pr & y).sum())
            out.append({'exact': float(pr.eq(y).all(-1).float().mean()), 'f1': 2 * tp / max(2 * tp + fp + fn, 1)})
    return out


def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log = train_mix(R, told, ev, SEED + 1000, arm)
    t1 = time.perf_counter()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'rel_untold': rel_reads(mix, R, ~ev), 'rel_told': rel_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'views_rel_untold': {v: rel_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'branches': {v: branches(m, told) for v, m in zip(VIEWS, views)},
           'answer_sizes': R.sum(-1).float().mean(-1).tolist(),
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'argmax_view': [VIEWS[int(x)] for x in w.argmax(1)], 'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': MI.updates(MI.T_HEADS, N),
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, tag, {k: (round(v['exact'], 3), round(v['f1'], 3)) for k, v in res['untold'].items()}, flush=True)
    return f'{arm}-f{tag}', res, rt


UNIONS = list(range(12, N_OLD))                                  # v5's eight two-map unions


def per_arm(res, arm):
    a, b = res.get(f'{arm}-f0.8'), res.get(f'{arm}-f0.05')
    out = {}
    if a:
        out['unions >= 0.95 at 819 (of 8)'] = sum(a['rel_untold'][r]['exact'] >= 0.95 for r in UNIONS)
        out['old maps at 819 (told >= 0.99, untold >= 0.90)'] = all(
            a['told'][f'{fam}/map']['exact'] >= 0.99 and a['untold'][f'{fam}/map']['exact'] >= 0.90
            for fam in OLD_FAMILIES)
        out['new families at 819 (untold exact, F1)'] = {fam: [round(a['untold'][f'{fam}/set']['exact'], 3),
                                                              round(a['untold'][f'{fam}/set']['f1'], 3)]
                                                        for fam in ('class', 'ball', 'order')}
        out['new families learned at 819 (F1 >= 0.90)'] = {fam: a['untold'][f'{fam}/set']['f1'] >= 0.90
                                                            for fam in ('class', 'ball', 'order')}
    if b:
        pm, ps = b['untold']['perm/map']['exact'], b['untold']['perm/set']['f1']
        out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)'] = pm >= 0.50 and ps >= 0.50
        out['perm map at 51'] = round(pm, 3)
    if a and b:
        out['old general'] = out['old maps at 819 (told >= 0.99, untold >= 0.90)'] and \
            out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)']
    return out


def cells(d):
    """Comparison cells: exact for maps and v5's sets, F1 for the new set families."""
    return {k: (v['f1'] if k.split('/')[0] in ('class', 'ball', 'order') else v['exact']) for k, v in d['untold'].items()}


def readings(res):
    out = {a: per_arm(res, a) for a in ARMS}
    g = lambda a, f: res.get(f'{a}-f{f}')
    if all(g(a, f) for a in ARMS for f in FRACS):
        nb, nn = out['base']['unions >= 0.95 at 819 (of 8)'], out['noise']['unions >= 0.95 at 819 (of 8)']
        out['noise repairs unions (more >= 0.95 than base, or all 8 in both)'] = nn > nb or nn == nb == 8
        out['noise costs nothing (every cell, both fractions, >= base - 0.02)'] = all(
            cells(g('noise', f))[k] >= cells(g('base', f))[k] - 0.02 for f in FRACS for k in cells(g('base', f)))
        ob, oc = g('base', '0.8')['untold']['order/set']['f1'], g('caps', '0.8')['untold']['order/set']['f1']
        out['caps fail on orderings (F1 < base - 0.10 at 819)'] = oc < ob - 0.10
        out['caps hold constant-size sets (class and ball F1 >= base - 0.02 at 819)'] = all(
            g('caps', '0.8')['untold'][f'{fam}/set']['f1'] >= g('base', '0.8')['untold'][f'{fam}/set']['f1'] - 0.02
            for fam in ('class', 'ball'))
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
          'sig0': SIG0, 'noise_end': NOISE_END, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
