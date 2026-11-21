"""Frozen contract: docs/relation-breadth-v1.md. Does training on more relations make a frozen relation code space
general (new relations reachable by a code alone), and does overlap with trained relations then help when the support
is too small to pin a relation down?

Extends relation overlap v1 (same family world, scorers, code fit). The training world is scaled by s: 16 s base
relations, converses of 8 s of them, intersections and unions of 8 s pairs each (`meta`), or the same number of new
family relations at matched densities (`plain`). Arms `linear` and `heads` at code size m = 24 and 72 (the family has
65 degrees of freedom). Support k = 1, 2, 4, 12 rows.

Usage: EV_WORKERS=8 .venv/bin/python -m experiments.relation_breadth   (EV_SMOKE=1 for the smoke run)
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

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-breadth-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-breadth-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (476,) if SMOKE else (476, 477, 478, 479)
ARMS = ('linear', 'heads')
MS = (24, 72)
SCALES = (1, 4) if SMOKE else (1, 4, 16)
WORLDS = ('meta', 'plain')
KS = (1, 2, 4, 12)
TYPES = RO.TYPES
N, P, P_BASE = RO.N, RO.P, RO.P_BASE
T_TRAIN = 300 if SMOKE else 4000
torch.set_num_threads(1)


def world(seed, kind, s):
    g = np.random.default_rng(seed)
    z = g.choice([-1., 1.], size=(N, P))
    def fam(gen, density):
        sc = z @ gen.standard_normal((P, P)) @ z.T
        return sc > np.quantile(sc, 1 - density)
    nb = 16 * s
    base = np.stack([fam(g, P_BASE) for _ in range(nb)])
    pairs = [(a, b) for a in range(nb) for b in range(a + 1, nb)]
    order = g.permutation(len(pairs))
    p_and = [pairs[i] for i in order[:8 * s]]
    p_or = [pairs[i] for i in order[8 * s:16 * s]]
    t_and = [pairs[i] for i in order[16 * s:16 * s + 4]]
    t_or = [pairs[i] for i in order[16 * s + 4:16 * s + 8]]
    names = [f'B{i}' for i in range(nb)]
    rels = list(base)
    derived = [(f'conv(B{i})', base[i].T) for i in range(8 * s)]
    derived += [(f'B{a}&B{b}', base[a] & base[b]) for a, b in p_and]
    derived += [(f'B{a}|B{b}', base[a] | base[b]) for a, b in p_or]
    if kind == 'meta':
        for nm, r in derived:
            names.append(nm); rels.append(r)
    else:
        gp = np.random.default_rng(seed + 50000)
        for i, (nm, r) in enumerate(derived):
            names.append(f'family{i}'); rels.append(fam(gp, r.mean()))
    targets = [(f'conv(B{i})', 'converse', base[i].T) for i in range(8 * s, 8 * s + 4)]
    targets += [(f'B{a}&B{b}', 'and', base[a] & base[b]) for a, b in t_and]
    targets += [(f'B{a}|B{b}', 'or', base[a] | base[b]) for a, b in t_or]
    gc = np.random.default_rng(seed + 60000)
    targets += [(f'control-{nm}', 'control-' + ty, fam(gc, r.mean())) for nm, ty, r in list(targets)]
    support = {nm: np.sort(gc.permutation(N)[:max(KS)]) for nm, _, _ in targets}
    return names, torch.tensor(np.stack(rels)), targets, support


def read_target(model, init_codes, rel, sup):
    y = torch.tensor(rel)
    code, _ = RO.fit_code(model, init_codes, y, np.arange(N))
    with torch.no_grad():
        s = model.score(code[None])[0]
    out = {'full': {'f1': RO.f1(s > 0, y), 'ap': RO.avg_precision(s, y)}}
    for k in KS:
        rows = sup[:k]
        held = np.setdiff1d(np.arange(N), rows)
        code, init = RO.fit_code(model, init_codes, y, rows)
        with torch.no_grad():
            s, s0 = model.score(code[None])[0][held], model.score(init[None])[0][held]
        out[f'k{k}'] = {'f1': RO.f1(s > 0, y[held]), 'ap': RO.avg_precision(s, y[held]), 'copy_f1': RO.f1(s0 > 0, y[held])}
    return out


def run(job):
    arm, m, s, wk, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, targets, support = world(seed, wk, s)
    model = RO.Net(arm, m, len(names), seed + 1000)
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
        train_f1 = [RO.f1(S[r] > 0, R[r]) for r in range(len(names))]
    t1, c1 = time.perf_counter(), time.process_time()
    for p in model.shared_params():
        p.requires_grad_(False)
    init_codes = torch.cat([model.code.detach(), torch.zeros(1, model.code_dim())])
    reads = {nm: {'type': ty, **read_target(model, init_codes, rel, support[nm])} for nm, ty, rel in targets}
    key = f'{arm}-m{m}-s{s}-{wk}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'names': names}, ck)
    res = {'train_f1_mean': float(np.mean(train_f1)), 'train_f1_min': float(np.min(train_f1)), 'loss_curve': curve,
           'targets': reads, 'n_params_shared': int(sum(p.numel() for p in model.shared_params())),
           'code_dim': model.code_dim(), 'n_relations': len(names),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'read_wall_seconds': time.perf_counter() - t1, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN,
          'code_fit_steps': len(targets) * (1 + len(KS)) * RO.FIT_STEPS * RO.RESTARTS, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def cell_run(arm, m, s):
    """Amendment of 2026-11-22 (cost): the largest scale is run for `heads` at m = 72 only."""
    return s < max(SCALES) or SMOKE or (arm, m) == ('heads', 72)


def summarize(results):
    def tm(r, ty, k, field='f1'):
        v = [t[k][field] for t in r['targets'].values() if t['type'] == ty and t[k][field] is not None]
        return float(np.mean(v))
    fm = lambda v: float(np.mean(v))
    cells, readings = {}, {}
    for arm in ARMS:
        for m in MS:
            for s in SCALES:
                if not cell_run(arm, m, s):
                    continue
                for wk in WORLDS:
                    rs = [results[f'{arm}-m{m}-s{s}-{wk}-seed{sd}'] for sd in SEEDS]
                    c = {'train_f1': [r['train_f1_mean'] for r in rs]}
                    c['fits'] = bool(sum(x >= .98 for x in c['train_f1']) >= min(3, len(SEEDS)))
                    for ty in TYPES:
                        d = {}
                        for k in ('full',) + tuple(f'k{k}' for k in KS):
                            d[k] = {'f1': [tm(r, ty, k) for r in rs], 'control_f1': [tm(r, 'control-' + ty, k) for r in rs],
                                    'ap': [tm(r, ty, k, 'ap') for r in rs],
                                    'control_ap': [tm(r, 'control-' + ty, k, 'ap') for r in rs]}
                            d[k]['gain'] = [a - b for a, b in zip(d[k]['f1'], d[k]['control_f1'])]
                        d['representable'] = bool(fm(d['full']['f1']) >= .95)
                        for k in KS:
                            e = d[f'k{k}']
                            e['discovered'] = bool(c['fits'] and fm(e['f1']) >= .80 and fm(e['gain']) >= .20
                                                   and sum(g > .10 for g in e['gain']) >= min(3, len(SEEDS)))
                        c[ty] = d
                    c['general'] = bool(fm([fm(c[ty]['full']['control_f1']) for ty in TYPES]) >= .95)
                    cells[f'{arm}-m{m}-s{s}-{wk}'] = c
            for wk in WORLDS:
                run_s = [s for s in SCALES if cell_run(arm, m, s)]
                ctl = [fm([fm(cells[f'{arm}-m{m}-s{s}-{wk}'][ty]['k12']['control_f1']) for ty in TYPES]) for s in run_s]
                readings[f'{arm}-m{m}-{wk}-breadth_helps'] = bool(ctl[-1] - ctl[0] >= .10)
                readings[f'{arm}-m{m}-{wk}-breadth_scales'] = run_s
                readings[f'{arm}-m{m}-{wk}-general_at'] = [s for s in run_s if cells[f'{arm}-m{m}-s{s}-{wk}']['general']]
            for s in [s for s in SCALES if cell_run(arm, m, s)]:
                me, pl = cells[f'{arm}-m{m}-s{s}-meta'], cells[f'{arm}-m{m}-s{s}-plain']
                for ty in TYPES:
                    for k in KS:
                        a, b = me[ty][f'k{k}'], pl[ty][f'k{k}']
                        readings[f'{arm}-m{m}-s{s}-{ty}-k{k}'] = {
                            'meta': 'discovered' if a['discovered'] else 'no', 'plain': 'discovered' if b['discovered'] else 'no',
                            'overlap_used': bool(fm(a['gain']) - fm(b['gain']) >= .10
                                                 and sum(x - y > 0 for x, y in zip(a['gain'], b['gain'])) >= min(3, len(SEEDS)))}
    return {'cells': cells, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 8))
    jobs = [(a, m, s, w, sd) for s in sorted(SCALES, reverse=True) for a in ARMS for m in MS for w in WORLDS for sd in SEEDS
            if cell_run(a, m, s)]
    task = DUR.durable(run, RUNS / 'done', '{0}-m{1}-s{2}-{3}-seed{4}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {'experiments/relation_overlap.py': nc.sha256(ROOT / 'experiments/relation_overlap.py')},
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
