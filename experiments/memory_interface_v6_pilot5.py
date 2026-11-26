"""Pilot 5: docs/memory-interface-v6-pilot5.md. Parallel views weighted by prequential log-loss with Fixed Share, told
rows streamed; probe seed 520, heads only, v5's world.

Views, each with its own sense and its own K = 4 soft-OR bilinear heads (own bases B), all trained all the time:
  lin   E = normalize(z W + w0)
  nl    E = normalize(normalize(z W' + w0') + normalize(v4 two-layer encoder(z)))   (pilot 2's open code)
  quad  E = normalize(phi(z) Q + q0), phi = [z, z_a z_b for a < b]                  (pairwise products, 55 at P = 10)

Told rows are revealed as a stream over the first half of training (each relation's rows in a seeded order, evenly
spaced). When a row is revealed, every view first predicts it (per-row NLL: independent Bernoulli over all n
candidates); then it joins the training rows. Each relation keeps Fixed Share weights over views (Herbster and Warmuth
1998): w <- w * exp(-nll_v), normalised, then w <- (1 - ALPHA) w + ALPHA / V. The read is the mixture of the views'
probabilities with the relation's weights at the end of the stream.

  mix         the above
  closed-rep  pilot 3's closed-all (all told rows, no stream) with other init and batch seeds: noise repeats

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot5
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import itertools
import json
import multiprocessing
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_pilot3 as P3

P2, V6, MI, TF, DUR, V4, N, K = P3.P2, P3.V6, P3.MI, P3.TF, P3.DUR, P3.V4, P3.N, P3.K
NAME = 'memory-interface-v6-pilot5' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
JOBS = [('mix', '0.05'), ('mix', '0.8'), ('closed-rep1', '0.05'), ('closed-rep2', '0.05')]
VIEWS = ('lin', 'nl', 'quad')
ALPHA = 0.01                                                     # Fixed Share mixing rate, fixed before the run
ETA = 1.0                                                        # weight learning rate (pilot 6 tempers it)
STREAM = 0.5                                                     # told rows arrive over this fraction of training
H, D = 64, MI.D


class View(torch.nn.Module):
    def __init__(self, kind, z, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.kind = kind
        P = z.shape[1]
        if kind == 'quad':
            pairs = list(itertools.combinations(range(P), 2))
            z = torch.cat([z, torch.stack([z[:, a] * z[:, b] for a, b in pairs], 1)], 1)
        self.register_buffer('z', z)
        Pz = z.shape[1]
        self.l1, self.lb = torch.nn.Parameter(rn(Pz, D) / Pz ** .5), torch.nn.Parameter(torch.zeros(D))
        if kind == 'nl':
            self.e1, self.eb1 = torch.nn.Parameter(rn(P, 128) / P ** .5), torch.nn.Parameter(torch.zeros(128))
            self.e2, self.eb2 = torch.nn.Parameter(rn(128, D) / 128 ** .5), torch.nn.Parameter(torch.zeros(D))
        self.B = torch.nn.Parameter(rn(H, D, D) / D ** .5)
        self.kcode = torch.nn.Parameter(rn(n_rel, K, 2 * H) / (2 * H) ** .5)
        self.kbias = torch.nn.Parameter(torch.zeros(n_rel, K))

    @property
    def E(self):
        lin = F.normalize(self.z @ self.l1 + self.lb, dim=1)
        if self.kind != 'nl':
            return lin
        nl = F.normalize(torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2, dim=1)
        return F.normalize(lin + nl, dim=1)

    def logits(self, rel, src):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.z.device)
        E, c = self.E, self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
        s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E)
        out = torch.logsumexp(s + self.kbias[r][:, :, None, None], dim=1)
        return out[0] if one else out


class Mixture:
    """Reads as one learner: logit of sum_v w_rv sigmoid(logit_v)."""

    def __init__(self, views, w):
        self.views, self.w = views, w

    def logits(self, rel, src):
        p = sum(self.w[rel, v] * torch.sigmoid(m.logits(rel, src)) for v, m in enumerate(self.views))
        p = p.clamp(1e-7, 1 - 1e-7)
        return torch.log(p) - torch.log1p(-p)


def row_nll(lg, y):
    return F.binary_cross_entropy_with_logits(lg, y.float(), reduction='none').sum(-1)


ROW_NLL = row_nll                                                # pilot 6 swaps the scoring likelihood


def reveal_schedule(told, seed, T):
    """(update, relation, source) for every told row, evenly spaced over the stream, in a seeded order."""
    g = np.random.default_rng(seed * 10 + N + 13)
    out = []
    for r in range(told.shape[0]):
        rows = g.permutation(torch.nonzero(told[r]).flatten().cpu().numpy())
        out += [(int(k * STREAM * T / len(rows)), r, int(i)) for k, i in enumerate(rows)]
    return sorted(out)


def train_mix(R, told, seed):
    nr = R.shape[0]
    z = P2.Routed(nr, seed, False).z.to(MI.DEV)
    views = [View(v, z, nr, seed + 100 * j).to(MI.DEV) for j, v in enumerate(VIEWS)]
    named = [(k, p) for m in views for k, p in m.named_parameters()]
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: P2.lr_at(t, T))
    events = reveal_schedule(told, seed, T)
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
                lgs = [m.logits(allr, st) for m in views]                       # (nr, S, n) per view
                for r, i in new:
                    nll = torch.stack([ROW_NLL(lg[r, col[i]], R[r, i]) for lg in lgs])
                    L[r] += nll
                    wr = w[r] * torch.exp(-ETA * (nll - nll.min()))
                    wr = wr / wr.sum()
                    w[r] = (1 - ALPHA) * wr + ALPHA / V
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        if bool(avail[:, src].any()):
            loss = sum(MI.balanced(m.logits(allr, src), R[:, src], avail[:, src]).mean() for m in views)
            loss.backward()
            opt.step()
        sched.step()
        if (t + 1) % V6.W == 0:
            log.append({'update': t + 1, 'weights': w.tolist(), 'prequential_nll': L.tolist(),
                        'rows_revealed': int(avail.sum())})
    for m in views:
        for p in m.parameters():
            p.requires_grad_(False)
    return views, w, L, log


def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    if arm == 'mix':
        views, w, L, log = train_mix(R, told, SEED + 1000)
        res = {'untold': P2.family_reads(Mixture(views, w), R, ~ev), 'told': P2.family_reads(Mixture(views, w), R, told),
               'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
               'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
               'argmax_view': [VIEWS[int(x)] for x in w.argmax(1)]}
    else:
        rep = int(arm[-1])
        model, _, _ = P3.train(R, told, SEED + 1000 + 100 * rep, False)
        res = {'untold': P2.family_reads(model, R, ~ev), 'told': P2.family_reads(model, R, told), 'init_seed_offset': 100 * rep}
    t1 = time.perf_counter()
    rt = {'train_wall_seconds': t1 - t0, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(arm, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()},
          res.get('argmax_view', ''), flush=True)
    return f'{arm}-f{tag}', res, rt


def readings(res):
    p3 = json.load(open(MI.ROOT / 'reports/memory-interface-v6-pilot3.json'))['results']
    gx = lambda d, k, f: d.get(k, {}).get('untold', {}).get(f, {}).get('exact')
    out = {}
    if 'mix-f0.05' in res:
        out['mix matches closed-all at 51 (perm maps)'] = gx(res, 'mix-f0.05', 'perm/map') >= gx(p3, 'closed-all-f0.05', 'perm/map') - 0.02
        out['no nl weight on perm at 51'] = all(res['mix-f0.05']['argmax_view'][r] != 'nl'
                                               for r, f in enumerate(V6.FAMILY) if f == 'perm')
        out['quad predicts parity from 51'] = res['mix-f0.05']['views_untold']['quad']['parity/map']['exact'] >= 0.5
    if 'mix-f0.8' in res:
        out['mix handles parity at 819'] = gx(res, 'mix-f0.8', 'parity/map') >= 0.90
    if 'mix matches closed-all at 51 (perm maps)' in out and 'mix handles parity at 819' in out:
        out['mix general'] = out['mix matches closed-all at 51 (perm maps)'] and out['mix handles parity at 819']
    reps = [gx(res, k, 'perm/map') for k in ('closed-rep1-f0.05', 'closed-rep2-f0.05')] + [gx(p3, 'closed-all-f0.05', 'perm/map')]
    if None not in reps:
        out['closed-all perm map at 51 across 3 inits (spread)'] = [min(reps), max(reps)]
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results) if not MI.SMOKE else {}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
