"""Frozen contract: docs/set-stability-v1.md. Latent stability before another level: does short rollout training or a
latent cleanup map trained on actual prediction errors keep long latent chains right?

World and level 1 as set hierarchy v1 (feature-structured permutation `map` relations plus base family relations;
`struct` space; `lin` or `mlp` predictor; masked-object JSON-style latent objective with VICReg terms).
Predictors: `base` (one-step objective, as before) and `rollout` (one-step objective plus the two-step latent rollout
loss on the 108 training map pairs, gradients through the first prediction). Stabilizers applied after every hop:
`none`, `cleanup` (residual MLP map trained, with the predictor frozen, from that predictor's one-step predictions
and the true embeddings to the true embeddings), `nearest` (nearest-singleton projection; diagnostic, permutation
fixture only), `decode` (membership probe, threshold, re-embed; the reference repair).
Reads along 16 seen-pair and 16 held-out-pair chains of depth 8, at every hop: relative distance to the correct
embedding, nearest-entity margin, downstream error amplification, retrieval, probe F1, exact rows.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.set_stability   (EV_SMOKE=1 for the smoke run)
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

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_hierarchy as H          # sets set_jepa's K to 28 (one code per training relation)
from experiments import set_jepa as J

nc, ROOT = X.nc, X.ROOT
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-stability-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-stability-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (516,) if SMOKE else (516, 517, 518, 519)
ARMS = ('struct-mlp', 'struct-lin')
PREDICTORS = ('base', 'rollout')
STABS = ('none', 'cleanup', 'nearest', 'decode')
N, D, HID, K = J.N, J.D, J.HID, H.K
T1 = 300 if SMOKE else 4000
T_CLEAN = 300 if SMOKE else 2000
LR1, LR_CLEAN = 3e-3, 3e-3
W_ROLL = 1.0
L_MAX = 8
torch.set_num_threads(1)


# ---------------------------------------------------------------- training

def rollout_loss(model, R, pairs):
    """Two-step latent rollout on the training map pairs, gradients through the first prediction; rows weighted as
    the one-step invariance (all targets here are singletons, so the weights are equal)."""
    ctx = model.embed(J.eye())
    a = torch.tensor([p[0] for p in pairs]); b = torch.tensor([p[1] for p in pairs])
    h1 = model.predict(model.code[a], ctx.expand(len(pairs), N, D))
    h2 = model.predict(model.code[b], h1)
    Y = torch.stack([H.compose(R, p) for p in pairs])
    return (h2 - model.embed(Y)).pow(2).mean()


def train_level1(arm, R, pairs, seed, rollout):
    model = J.Net(arm, R.shape[0], seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T1)
    curve = []
    for t in range(T1):
        opt.zero_grad()
        loss, parts = J.jepa_loss(model, model.code, R)
        r = rollout_loss(model, R, pairs) if rollout else torch.zeros(())
        (loss + J.W_INV * W_ROLL * r).backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T1 // 8) == 0:
            curve.append([t + 1, float(loss), *parts, float(r)])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, curve


class Cleanup(torch.nn.Module):
    """Residual map C(h) = h + MLP(h)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.w1, self.w2 = torch.nn.Parameter(rn(D, HID) / D ** .5), torch.nn.Parameter(rn(HID, HID) / HID ** .5)
        self.w3 = torch.nn.Parameter(torch.zeros(HID, D))
        self.b1, self.b2, self.b3 = (torch.nn.Parameter(torch.zeros(k)) for k in (HID, HID, D))

    def forward(self, h):
        a = F.relu(h @ self.w1 + self.b1)
        return h + F.relu(a @ self.w2 + self.b2) @ self.w3 + self.b3


def train_cleanup(model, R, seed):
    """Inputs: the frozen predictor's one-step predictions for every training row, the true answer embeddings and the
    singletons; target: the true embedding. Level 1 is frozen, so the targets are fixed."""
    with torch.no_grad():
        ctx = model.embed(J.eye())
        pred = model.predict(model.code, ctx.expand(R.shape[0], N, D)).reshape(-1, D)
        tgt = model.embed(R).reshape(-1, D)
        Xin = torch.cat([pred, tgt, ctx]); Yt = torch.cat([tgt, tgt, ctx])
        err0 = float((pred - tgt).norm(dim=1).mean())
    C = Cleanup(seed)
    opt = torch.optim.Adam(C.parameters(), lr=LR_CLEAN)
    for _ in range(T_CLEAN):
        opt.zero_grad()
        (C(Xin) - Yt).pow(2).mean().backward()
        opt.step()
    for p in C.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        err1 = float((C(pred) - tgt).norm(dim=1).mean())
    return C, {'train_error_before': err0, 'train_error_after': err1}


# ---------------------------------------------------------------- reads

def stabilize(kind, model, probe, C, h):
    if kind == 'none':
        return h
    if kind == 'cleanup':
        return C(h)
    if kind == 'nearest':
        E = model.embed(J.eye())
        return E[torch.cdist(h, E).argmin(1)]
    return model.embed(probe(h) > 0)


def read_chain(model, probe, C, R, chain, kind):
    """Per hop t = 1..L: metrics of the raw prediction h_t (before stabilizing it) against the true answer."""
    seq = [r for pr in chain for r in pr]
    E = model.embed(J.eye())
    rows = np.arange(N)
    out = []
    with torch.no_grad():
        s, Y = E, torch.eye(N, dtype=torch.bool)
        for t, r in enumerate(seq):
            Yn = (Y.float() @ R[r].float()) > 0
            target_in, target = model.embed(Y), model.embed(Yn)
            h = model.predict(model.code[r][None], s[None])[0]
            clean = model.predict(model.code[r][None], target_in[None])[0]
            e_in = (s - target_in).norm(dim=1)
            e_out_from_input = (h - clean).norm(dim=1)
            amp = (e_out_from_input / e_in.clamp(min=1e-6))[e_in > 1e-4]
            dist = (h - target).norm(dim=1) / target.norm(dim=1).clamp(min=1e-6)
            y = Yn.float().argmax(1)                                # permutation chains: one answer per row
            dE = torch.cdist(h, E)
            d_true = dE[rows, y]
            dE[rows, y] = float('inf')
            margin = (dE.min(1).values - d_true) / E[y].norm(dim=1)
            dec = probe(h) > 0
            out.append({'dist_rel': float(dist.mean()), 'margin': float(margin.mean()),
                        'margin_positive': float((margin > 0).float().mean()),
                        'amplification_median': float(amp.median()) if len(amp) else None,
                        'input_error_rel': float((e_in / target_in.norm(dim=1)).mean()),
                        'retrieval': H.retrieval(model.embed, h, Yn, rows), 'f1': J.f1(dec, Yn),
                        'exact': float(dec.eq(Yn).all(1).float().mean())})
            s, Y = stabilize(kind, model, probe, C, h), Yn
    return out


def run(job):
    arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, train_pairs, held, _ = H.world(seed)
    g = np.random.default_rng(seed + 90000)
    chains = {pool: [[src[int(g.integers(len(src)))] for _ in range(L_MAX // 2)] for _ in range(H.N_CHAINS)]
              for pool, src in (('seen', train_pairs), ('unseen', held))}
    res, rt = {}, {'phases': {}}
    for pk in PREDICTORS:
        tp, cp = time.perf_counter(), time.process_time()
        model, curve = train_level1(arm, R, train_pairs, seed + 1000, pk == 'rollout')
        probe, probe_fit = J.fit_probe(model, R, seed + 2000)
        tc, cc = time.perf_counter(), time.process_time()
        C, cfit = train_cleanup(model, R, seed + 3000)
        tr, cr = time.perf_counter(), time.process_time()
        with torch.no_grad():
            P_ = model.predict(model.code, model.embed(J.eye()).expand(len(names), N, D))
            train = {nm: J.read(model, probe, P_[r], R[r], np.arange(N)) for r, nm in enumerate(names)}
        r = {'train_retrieval_mean': float(np.mean([v['retrieval'] for v in train.values()])),
             'train_f1_mean': float(np.mean([v['f1'] for v in train.values()])),
             'maps_train_f1_mean': float(np.mean([train[f'M{i}']['f1'] for i in range(H.N_MAPS)])),
             'probe_fit_f1': probe_fit, 'cleanup_fit': cfit, 'loss_curve': curve,
             'chains': {f'{pool}-{kind}': [read_chain(model, probe, C, R, ch, kind) for ch in chs]
                        for pool, chs in chains.items() for kind in STABS}}
        ck = RUNS / 'states' / f'{arm}-{pk}-seed{seed}.pt'
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict(), 'probe': probe.state_dict(), 'cleanup': C.state_dict()}, ck)
        r['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
        res[pk] = r
        rt['phases'][pk] = {'level1_and_probe_cpu_seconds': cc - cp, 'cleanup_cpu_seconds': cr - cc,
                            'read_cpu_seconds': time.process_time() - cr,
                            'level1_and_probe_wall_seconds': tc - tp, 'cleanup_wall_seconds': tr - tc,
                            'read_wall_seconds': time.perf_counter() - tr}
    res['checkpoint'] = res['rollout']['checkpoint']
    rt.update({'cpu_seconds': time.process_time() - c0, 'wall_seconds': time.perf_counter() - t0,
               'level1_updates': 2 * T1, 'rollout_terms_per_update': len(train_pairs) * N,
               'cleanup_updates': 2 * T_CLEAN, 'probe_updates': 2 * J.PROBE_STEPS, 'resumed': False,
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return f'{arm}-seed{seed}', res, rt


# ---------------------------------------------------------------- summary

def summarize(results):
    fm = lambda v: float(np.mean(v))
    fmn = lambda v: float(np.mean(v)) if len(v) else None
    nseed = min(3, len(SEEDS))
    cells, readings = {}, {}
    for arm in ARMS:
        rs = [results[f'{arm}-seed{s}'] for s in SEEDS]
        cell = {}
        for pk in PREDICTORS:
            c = {'train_retrieval': [r[pk]['train_retrieval_mean'] for r in rs],
                 'train_f1': [r[pk]['train_f1_mean'] for r in rs],
                 'maps_train_f1': [r[pk]['maps_train_f1_mean'] for r in rs]}
            c['fits'] = bool(sum(a >= .95 and b >= .90 for a, b in zip(c['train_retrieval'], c['train_f1'])) >= nseed)
            for key in rs[0][pk]['chains']:
                c[key] = {m: [[fmn([ch[t][m] for ch in r[pk]['chains'][key] if ch[t][m] is not None])
                               for t in range(L_MAX)] for r in rs]
                          for m in ('dist_rel', 'margin', 'margin_positive', 'amplification_median',
                                    'input_error_rel', 'retrieval', 'f1', 'exact')}
            cell[pk] = c
        f1_8 = lambda pk, key: [x[L_MAX - 1] for x in cell[pk][key]['f1']]
        rd = {'fits_base': cell['base']['fits'], 'fits_rollout': cell['rollout']['fits']}
        base_none = f1_8('base', 'seen-none')
        for name, pk, kind in (('rollout', 'rollout', 'none'), ('cleanup', 'base', 'cleanup'),
                               ('rollout_cleanup', 'rollout', 'cleanup')):
            v = f1_8(pk, f'seen-{kind}')
            gain = [a - b for a, b in zip(v, base_none)]
            ok = cell[pk]['fits'] and cell['base']['fits']
            rd[f'{name}_stabilizes'] = bool(ok and fm(v) >= .80 and fm(gain) >= .20
                                            and sum(x > .10 for x in gain) >= nseed)
            rd[f'{name}_matches_decode'] = bool(ok and fm(v) >= fm(f1_8(pk, 'seen-decode')) - .05)
            rd[f'{name}_generalizes'] = bool(ok and fm(f1_8(pk, f'unseen-{kind}')) >= .80)
            amp = [x for seedvals in cell[pk][f'seen-{kind}']['amplification_median'] for x in seedvals[1:]]
            rd[f'{name}_contracting'] = bool(fm(amp) < 1)
            rd[f'{name}_f1_d8'] = v
        rd['base_f1_d8'] = base_none
        rd['rollout_costs_single_hops'] = bool(fm(cell['base']['maps_train_f1']) - fm(cell['rollout']['maps_train_f1'])
                                               > .02)
        cells[arm], readings[arm] = cell, rd
    return {'cells': cells, 'readings': readings}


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
    ph = lambda pk, f: float(sum(r['phases'][pk][f] for r in tasks.values()))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'set_jepa_sha256': nc.sha256(J.__file__), 'set_hierarchy_sha256': nc.sha256(H.__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'cpu': 'see /proc/cpuinfo; AMD Ryzen 5 3600 expected', 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          **{f'aggregate_{pk}_{f}': ph(pk, f) for pk in PREDICTORS
             for f in ('level1_and_probe_cpu_seconds', 'cleanup_cpu_seconds', 'read_cpu_seconds')},
          'fits': len(tasks), 'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world seed (set hierarchy v1 world), chains seed + 90000, level 1 seed + 1000 '
                         '(same init for base and rollout), probe seed + 2000, cleanup seed + 3000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
