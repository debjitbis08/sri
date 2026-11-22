"""Frozen contract: docs/relation-compose-v1.md. Composition (a then b) as an overlap between relations.

Relation overlap v1's family world with sparser base relations (density 0.05, about 2.4 answers per row), so that a
composition (i, k) in a o b iff some j has (i, j) in a and (j, k) in b has density about 0.11. `meta` trains the 16
base relations, the converses of 8 and the compositions of 16 ordered pairs; `plain` replaces each derived relation
with a new family relation at its density. Targets: compositions of 4 new ordered pairs and converses of 4 base
relations whose converse is not trained, each with a matched control. Arms `twoway`, `heads`, `linear`; code fit as v1.

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.relation_compose   (EV_SMOKE=1 for the smoke run)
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

from experiments import durable as DUR
from experiments import relation_overlap as RO
from experiments import relation_twoway as TW

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-compose-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-compose-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (496,) if SMOKE else (496, 497, 498, 499)
ARMS = ('twoway', 'heads', 'linear')
WORLDS = ('meta', 'plain')
TYPES = ('compose', 'converse')
N, P, P_SPARSE, N_BASE = RO.N, RO.P, 0.05, 16
T_TRAIN = 300 if SMOKE else 4000
torch.set_num_threads(1)


def world(seed, kind):
    g = np.random.default_rng(seed)
    z = g.choice([-1., 1.], size=(N, P))
    def fam(gen, density):
        sc = z @ gen.standard_normal((P, P)) @ z.T
        return sc > np.quantile(sc, 1 - density)
    base = np.stack([fam(g, P_SPARSE) for _ in range(N_BASE)])
    comp = lambda a, b: (base[a].astype(np.int64) @ base[b].astype(np.int64)) > 0
    pairs = [(a, b) for a in range(N_BASE) for b in range(N_BASE) if a != b]
    order = g.permutation(len(pairs))
    p_tr = [pairs[i] for i in order[:16]]
    p_te = [pairs[i] for i in order[16:20]]
    names, rels = [f'B{i}' for i in range(N_BASE)], list(base)
    derived = [(f'conv(B{i})', base[i].T) for i in range(8)] + [(f'B{a}>B{b}', comp(a, b)) for a, b in p_tr]
    if kind == 'meta':
        for nm, r in derived:
            names.append(nm); rels.append(r)
    else:
        gp = np.random.default_rng(seed + 50000)
        for i, (nm, r) in enumerate(derived):
            names.append(f'family{i}'); rels.append(fam(gp, r.mean()))
    targets = [(f'B{a}>B{b}', 'compose', comp(a, b)) for a, b in p_te]
    targets += [(f'conv(B{i})', 'converse', base[i].T) for i in range(8, 12)]
    gc = np.random.default_rng(seed + 60000)
    targets += [(f'control-{nm}', 'control-' + ty, fam(gc, r.mean())) for nm, ty, r in list(targets)]
    support = {nm: np.sort(gc.permutation(N)[:max(RO.KS)]) for nm, _, _ in targets}
    return names, torch.tensor(np.stack(rels)), targets, support


def run(job):
    arm, wk, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, targets, support = world(seed, wk)
    model = TW.make(arm, len(names), seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=RO.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss = RO.balanced_loss(model.score(model.code), R).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 6) == 0:
            curve.append([t + 1, float(loss)])
    with torch.no_grad():
        S = model.score(model.code)
        train_f1 = {nm: RO.f1(S[r] > 0, R[r]) for r, nm in enumerate(names)}
    t1, c1 = time.perf_counter(), time.process_time()
    for p in model.shared_params():
        p.requires_grad_(False)
    init_codes = torch.cat([model.code.detach(), torch.zeros(1, model.code_dim())])
    reads = {nm: {'type': ty, 'density': float(rel.mean()), **RO.read_target(model, init_codes, rel, support[nm])}
             for nm, ty, rel in targets}
    key = f'{arm}-{wk}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'names': names}, ck)
    res = {'train_f1': train_f1, 'train_f1_mean': float(np.mean(list(train_f1.values()))), 'loss_curve': curve,
           'targets': reads, 'n_params_shared': int(sum(p.numel() for p in model.shared_params())),
           'code_dim': model.code_dim(), 'n_relations': len(names),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'read_wall_seconds': time.perf_counter() - t1, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN,
          'code_fit_steps': len(targets) * (1 + len(RO.KS)) * RO.FIT_STEPS * RO.RESTARTS, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def summarize(results):
    fm = lambda v: float(np.mean(v))
    def tm(r, ty, k, field='f1'):
        v = [t[k][field] for t in r['targets'].values() if t['type'] == ty and t[k][field] is not None]
        return float(np.mean(v))
    cells, readings = {}, {}
    for arm in ARMS:
        for wk in WORLDS:
            rs = [results[f'{arm}-{wk}-seed{s}'] for s in SEEDS]
            c = {'train_f1': [r['train_f1_mean'] for r in rs]}
            c['fits'] = bool(sum(x >= .98 for x in c['train_f1']) >= min(3, len(SEEDS)))
            for ty in TYPES:
                d = {}
                for k in ('full',) + tuple(f'k{k}' for k in RO.KS):
                    d[k] = {'f1': [tm(r, ty, k) for r in rs], 'control_f1': [tm(r, 'control-' + ty, k) for r in rs],
                            'ap': [tm(r, ty, k, 'ap') for r in rs], 'control_ap': [tm(r, 'control-' + ty, k, 'ap') for r in rs]}
                    d[k]['gain'] = [a - b for a, b in zip(d[k]['f1'], d[k]['control_f1'])]
                e = d[f'k{max(RO.KS)}']
                d['representable'] = bool(fm(d['full']['f1']) >= .95)
                d['discovered'] = bool(c['fits'] and fm(e['f1']) >= .80 and fm(e['gain']) >= .20
                                       and sum(x > .10 for x in e['gain']) >= min(3, len(SEEDS)))
                d['partial'] = bool(c['fits'] and fm(e['gain']) >= .10 and not d['discovered'])
                c[ty] = d
            cells[f'{arm}-{wk}'] = c
        me, pl = cells[f'{arm}-meta'], cells[f'{arm}-plain']
        readings[arm] = {'fits_meta': me['fits'], 'fits_plain': pl['fits'],
                         **{f'{ty}_{w}': ('discovered' if c[ty]['discovered'] else 'partial' if c[ty]['partial'] else 'no')
                            for w, c in (('meta', me), ('plain', pl)) for ty in TYPES},
                         **{f'{ty}_representable_meta': me[ty]['representable'] for ty in TYPES},
                         **{f'{ty}_learned_from_overlap': bool(me[ty]['discovered'] and not pl[ty]['discovered'])
                            for ty in TYPES}}
    return {'cells': cells, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    jobs = [(a, w, s) for a in ARMS for w in WORLDS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-{1}-seed{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_overlap.py', 'experiments/relation_twoway.py')},
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'aggregate_train_cpu_seconds': float(sum(r['train_cpu_seconds'] for r in tasks.values())),
          'aggregate_read_cpu_seconds': float(sum(r['read_cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'code_fit_updates': int(sum(r['code_fit_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world from seed, model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
