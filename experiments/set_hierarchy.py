"""Frozen contract: docs/set-hierarchy-v1.md. Does a coarse level, with its own latent space and trained only on the
fine level's own two-hop rollouts, keep long chains (depth 4-8) right where the fine level's latent rollout drifts?

Level 1 is set-space JEPA v1's `struct` space with a linear-bank (`lin`) or MLP (`mlp`) predictor, trained by
masked-object prediction in latent space (VICReg terms). The world adds 12 `map` relations: feature-structured
permutations (each source has exactly one answer), so chains of any depth stay single answers and never saturate.
Level 2 (`macro-own`): an encoder Phi from level-1 embeddings to its own space and a macro predictor Q([rho_a; rho_b],
s) for two steps at once, trained on targets made by level 1's own cleaned two-hop rollouts over 108 of the 144
ordered map pairs (no told chains). Reference `macro-shared`: the same macro predictor in level 1's space (Phi =
identity). Reads at depth 2, 4, 6, 8: `flat` latent rollout, `flat-cleanup` (decode and re-embed between hops),
`macro-shared`, `macro-own`; chains built from seen pairs and from the 36 held-out pairs.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.set_hierarchy   (EV_SMOKE=1 smoke; EV_PROBE=1 level-1 fit only)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import multiprocessing
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_jepa as J

nc, ROOT = X.nc, X.ROOT
SMOKE = bool(os.environ.get('EV_SMOKE'))
PROBE = bool(os.environ.get('EV_PROBE'))
NAME = 'set-hierarchy-v1' + ('-smoke' if SMOKE else '') + ('-probe' if PROBE else '')
CONTRACT = ROOT / 'docs/set-hierarchy-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (512,) if (SMOKE or PROBE) else (512, 513, 514, 515)
ARMS = ('struct-lin', 'struct-mlp')
N, D, HID = J.N, J.D, J.HID
N_BASE, N_MAPS, P = 16, 12, J.P
K = N_BASE + N_MAPS                     # one code coordinate per training relation, as chosen in set-jepa v1
J.K = K                                 # set_jepa's Net reads its module-level K
N_HELD_PAIRS = 36
DEPTHS = (2, 4, 6, 8)
N_CHAINS = 16
T1 = 300 if SMOKE else 4000
T2 = 300 if SMOKE else 4000
LR1, LR2 = 3e-3, 3e-3
torch.set_num_threads(1)


# ---------------------------------------------------------------- world

def world(seed):
    g = np.random.default_rng(seed)
    z = g.choice([-1., 1.], size=(N, P))
    def fam(density):
        s = z @ g.standard_normal((P, P)) @ z.T
        return s > np.quantile(s, 1 - density)
    def perm():
        s = z @ g.standard_normal((P, P)) @ z.T + 1e-6 * g.standard_normal((N, N))
        _, cols = linear_sum_assignment(-s)
        m = np.zeros((N, N), bool); m[np.arange(N), cols] = True
        return m
    base = [fam(0.2) for _ in range(N_BASE)]
    maps = [perm() for _ in range(N_MAPS)]
    names = [f'B{i}' for i in range(N_BASE)] + [f'M{i}' for i in range(N_MAPS)]
    R = torch.tensor(np.stack(base + maps))
    pairs = [(N_BASE + a, N_BASE + b) for a in range(N_MAPS) for b in range(N_MAPS)]
    gp = np.random.default_rng(seed + 80000)
    o = gp.permutation(len(pairs))
    held = [pairs[i] for i in o[:N_HELD_PAIRS]]
    train_pairs = [pairs[i] for i in o[N_HELD_PAIRS:]]
    chains = {}
    for pool, src in (('seen', train_pairs), ('unseen', held)):
        for L in DEPTHS:
            chains[f'{pool}-d{L}'] = [[src[int(gp.integers(len(src)))] for _ in range(L // 2)]
                                      for _ in range(N_CHAINS)]
    return names, R, train_pairs, held, chains


def compose(R, seq):
    Y = torch.eye(N, dtype=torch.bool)
    for r in seq:
        Y = (Y.float() @ R[r].float()) > 0
    return Y


# ---------------------------------------------------------------- level 2

class Macro(torch.nn.Module):
    def __init__(self, own, seed):
        super().__init__()
        self.own = own
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        if own:
            self.f1, self.f2 = torch.nn.Parameter(rn(D, HID) / D ** .5), torch.nn.Parameter(rn(HID, D) / HID ** .5)
            self.fb1, self.fb2 = torch.nn.Parameter(torch.zeros(HID)), torch.nn.Parameter(torch.zeros(D))
        self.q1 = torch.nn.Parameter(rn(2 * K + D, HID) / (2 * K + D) ** .5)
        self.q2 = torch.nn.Parameter(rn(HID, HID) / HID ** .5)
        self.q3 = torch.nn.Parameter(rn(HID, D) / HID ** .5)
        self.qb1, self.qb2, self.qb3 = (torch.nn.Parameter(torch.zeros(k)) for k in (HID, HID, D))

    def phi(self, h):
        return F.relu(h @ self.f1 + self.fb1) @ self.f2 + self.fb2 if self.own else h

    def step(self, ca, cb, s):
        """ca, cb (M, K) codes; s (M, D)."""
        a = F.relu(torch.cat([ca, cb, s], -1) @ self.q1 + self.qb1)
        a = F.relu(a @ self.q2 + self.qb2)
        return a @ self.q3 + self.qb3


def self_targets(model, probe, pairs):
    """Level 1's own cleaned two-hop answers for every source under each pair: (len(pairs), N, N) bool."""
    out = []
    with torch.no_grad():
        ctx = model.embed(J.eye())
        for a, b in pairs:
            x1 = probe(model.predict(model.code[a][None], ctx[None])[0]) > 0
            x2 = probe(model.predict(model.code[b][None], model.embed(x1)[None])[0]) > 0
            out.append(x2)
    return torch.stack(out)


def train_macro(model, own, pairs, T, seed):
    macro = Macro(own, seed)
    pa = torch.tensor([a for a, _ in pairs]).repeat_interleave(N)
    pb = torch.tensor([b for _, b in pairs]).repeat_interleave(N)
    src = torch.arange(N).repeat(len(pairs))
    with torch.no_grad():
        ctx = model.embed(J.eye())
        ca, cb = model.code[pa], model.code[pb]
        tgt1 = model.embed(T.reshape(-1, N))
    opt = torch.optim.Adam(macro.parameters(), lr=LR2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T2)
    curve = []
    for t in range(T2):
        opt.zero_grad()
        sctx = macro.phi(ctx)
        tgt = macro.phi(tgt1)
        pred = macro.step(ca, cb, sctx[src])
        inv = (pred - tgt).pow(2).mean()
        var, cov = J.vicreg_terms(torch.cat([tgt, sctx]))
        loss = J.W_INV * inv + (J.W_VAR * var + J.W_COV * cov if own else 0.)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T2 // 8) == 0:
            curve.append([t + 1, float(loss), float(inv)])
    for p in macro.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pred = macro.step(ca, cb, macro.phi(ctx)[src]).reshape(len(pairs), N, D)
        emb = lambda x: macro.phi(model.embed(x))
        fit = float(np.mean([retrieval(emb, pred[p], T[p], np.arange(N)) for p in range(len(pairs))]))
    return macro, fit, curve


def retrieval(embed, pred, cands, rows):
    with torch.no_grad():
        nn_ = torch.cdist(pred, embed(cands)).argmin(1)
    return float(np.mean([bool((cands[int(j)] == cands[int(r)]).all()) for j, r in zip(nn_, rows)]))


def fit_probe2(model, macro, R, T, seed):
    with torch.no_grad():
        X_ = torch.cat([R.reshape(-1, N), T.reshape(-1, N), J.eye()])
        Z = macro.phi(model.embed(X_))
    probe = J.Probe(seed)
    opt = torch.optim.Adam(probe.parameters(), lr=J.LR_PROBE)
    for _ in range(J.PROBE_STEPS):
        opt.zero_grad()
        J.balanced_bce(probe(Z), X_).backward()
        opt.step()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe


# ---------------------------------------------------------------- reads

def read_chain(model, probe1, macros, probe2, R, chain):
    seq = [r for pr in chain for r in pr]
    Y = compose(R, seq)
    rows = np.arange(N)
    out = {}
    with torch.no_grad():
        ctx = model.embed(J.eye())
        h = ctx
        for r in seq:
            h = model.predict(model.code[r][None], h[None])[0]
        out['flat'] = (h, probe1, model.embed)
        h = ctx
        for t, r in enumerate(seq):
            h = model.predict(model.code[r][None], h[None])[0]
            if t < len(seq) - 1:
                h = model.embed(probe1(h) > 0)
        out['flat-cleanup'] = (h, probe1, model.embed)
        for nm, mc, pr in (('macro-shared', macros['shared'], probe1), ('macro-own', macros['own'], probe2)):
            s = mc.phi(ctx)
            for a, b in chain:
                s = mc.step(model.code[a].expand(N, K), model.code[b].expand(N, K), s)
            out[nm] = (s, pr, (lambda x, mc=mc: mc.phi(model.embed(x))))
        return {nm: {'retrieval': retrieval(emb, p, Y, rows), 'f1': J.f1(pr(p) > 0, Y),
                     'exact': float((pr(p) > 0).eq(Y).all(1).float().mean())}
                for nm, (p, pr, emb) in out.items()}


MODES = ('flat', 'flat-cleanup', 'macro-shared', 'macro-own')


def run(job):
    arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, train_pairs, held, chains = world(seed)
    model = J.Net(arm, len(names), seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=LR1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T1)
    curve = []
    for t in range(T1):
        opt.zero_grad()
        loss, parts = J.jepa_loss(model, model.code, R)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T1 // 8) == 0:
            curve.append([t + 1, float(loss), *parts])
    for p in model.parameters():
        p.requires_grad_(False)
    probe1, probe_fit = J.fit_probe(model, R, seed + 2000)
    t1, c1 = time.perf_counter(), time.process_time()
    with torch.no_grad():
        P_ = model.predict(model.code, model.embed(J.eye()).expand(len(names), N, D))
        train = {nm: J.read(model, probe1, P_[r], R[r], np.arange(N)) for r, nm in enumerate(names)}
    res = {'train': train, 'train_retrieval_mean': float(np.mean([v['retrieval'] for v in train.values()])),
           'train_f1_mean': float(np.mean([v['f1'] for v in train.values()])),
           'maps_train_f1_mean': float(np.mean([train[f'M{i}']['f1'] for i in range(N_MAPS)])),
           'probe_fit_f1': probe_fit, 'loss_curve_level1': curve}
    t2 = c2 = None
    if not PROBE:
        T = self_targets(model, probe1, train_pairs)
        truth = torch.stack([compose(R, pr) for pr in train_pairs])
        res['self_target_exact'] = float(T.eq(truth).all(-1).float().mean())
        macros, fits, curves = {}, {}, {}
        for nm, own in (('shared', False), ('own', True)):
            macros[nm], fits[nm], curves[nm] = train_macro(model, own, train_pairs, T, seed + 3000)
        probe2 = fit_probe2(model, macros['own'], R, T, seed + 4000)
        t2, c2 = time.perf_counter(), time.process_time()
        res.update({'macro_fit_retrieval': fits, 'loss_curve_level2': curves,
                    'chains': {k: [read_chain(model, probe1, macros, probe2, R, ch) for ch in v]
                               for k, v in chains.items()}})
    key = f'{arm}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'probe1': probe1.state_dict(),
                **({} if PROBE else {'macro_' + k: m.state_dict() for k, m in macros.items()}
                   | {'probe2': probe2.state_dict()})}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
    now, cnow = time.perf_counter(), time.process_time()
    rt = {'level1_wall_seconds': t1 - t0, 'level1_cpu_seconds': c1 - c0,
          'level2_wall_seconds': None if PROBE else t2 - t1, 'level2_cpu_seconds': None if PROBE else c2 - c1,
          'read_wall_seconds': now - (t1 if PROBE else t2), 'read_cpu_seconds': cnow - (c1 if PROBE else c2),
          'cpu_seconds': cnow - c0, 'level1_updates': T1, 'level2_updates': 0 if PROBE else 2 * T2,
          'probe_updates': J.PROBE_STEPS * (1 if PROBE else 2),
          'predictor_calls_per_chain_of_depth_L': {'flat': 'L', 'flat-cleanup': 'L (+ L-1 probe calls and embeds)',
                                                   'macro-shared': 'L/2', 'macro-own': 'L/2 (+1 encoder call)'},
          'resumed': False, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


# ---------------------------------------------------------------- summary

def summarize(results):
    fm = lambda v: float(np.mean(v))
    nseed = min(3, len(SEEDS))
    out, readings = {}, {}
    for arm in ARMS:
        rs = [results[f'{arm}-seed{s}'] for s in SEEDS]
        c = {'train_retrieval': [r['train_retrieval_mean'] for r in rs], 'train_f1': [r['train_f1_mean'] for r in rs],
             'maps_train_f1': [r['maps_train_f1_mean'] for r in rs]}
        c['fits'] = bool(sum(a >= .95 and b >= .90 for a, b in zip(c['train_retrieval'], c['train_f1'])) >= nseed)
        if PROBE:
            out[arm] = c; readings[arm] = {'fits': c['fits']}
            continue
        c['self_target_exact'] = [r['self_target_exact'] for r in rs]
        c['macro_fit'] = {k: [r['macro_fit_retrieval'][k] for r in rs] for k in ('shared', 'own')}
        c['macro_fits'] = bool(sum(x >= .95 for x in c['macro_fit']['own']) >= nseed)
        for pool in ('seen', 'unseen'):
            for L in DEPTHS:
                k = f'{pool}-d{L}'
                c[k] = {m: {q: [fm([ch[m][q] for ch in r['chains'][k]]) for r in rs]
                            for q in ('retrieval', 'f1', 'exact')} for m in MODES}
        d8, u8, d4 = c['seen-d8'], c['unseen-d8'], c['seen-d4']
        g_flat = [a - b for a, b in zip(d8['macro-own']['f1'], d8['flat']['f1'])]
        g_own = [a - b for a, b in zip(d8['macro-own']['f1'], d8['macro-shared']['f1'])]
        ok = c['fits'] and c['macro_fits']
        readings[arm] = {
            'fits': c['fits'], 'macro_fits': c['macro_fits'],
            'flat_holds': bool(c['fits'] and fm(d8['flat']['f1']) >= .80),
            'hierarchy_helps': bool(ok and fm(g_flat) >= .10 and sum(x > .05 for x in g_flat) >= nseed
                                    and fm(d4['macro-own']['f1']) >= fm(d4['flat']['f1'])),
            'own_space_matters': bool(ok and fm(g_own) >= .10 and sum(x > .05 for x in g_own) >= nseed),
            'reaches_cleanup': bool(ok and fm(d8['macro-own']['f1']) >= fm(d8['flat-cleanup']['f1']) - .05),
            'macro_generalizes': bool(ok and fm(u8['macro-own']['f1']) >= .80
                                      and fm(u8['macro-own']['f1']) >= fm(d8['macro-own']['f1']) - .10),
            'gain_over_flat_d8': g_flat, 'gain_own_over_shared_d8': g_own}
        out[arm] = c
    return {'cells': out, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    agg = lambda f: float(sum(r[f] for r in tasks.values() if r[f] is not None))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'set_jepa_sha256': nc.sha256(J.__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'cpu': 'see /proc/cpuinfo; AMD Ryzen 5 3600 expected', 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0, 'aggregate_worker_cpu_seconds': agg('cpu_seconds'),
          'aggregate_level1_cpu_seconds': agg('level1_cpu_seconds'),
          'aggregate_level2_cpu_seconds': agg('level2_cpu_seconds'), 'aggregate_read_cpu_seconds': agg('read_cpu_seconds'),
          'fits': len(tasks), 'level1_updates': int(agg('level1_updates')), 'level2_updates': int(agg('level2_updates')),
          'probe_updates': int(agg('probe_updates')),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world seed, level 1 seed + 1000, probe seed + 2000, macro seed + 3000, '
                         'probe2 seed + 4000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
