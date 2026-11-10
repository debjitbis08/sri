"""Fold-in with an undetached mapping target (docs/set-new-entities-undetached.md).

v1's fold-in (experiments/set_new_entities.py, frozen) with one change: the mapping target code(Y) is not detached.
Reads: v1's evaluate (P1, P2, T, C', R, J) and the mapping post hoc's margins and loss value.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_new_entities_undetached          (rerun to resume)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import json
import multiprocessing
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP

ROOT, nc = NE.ROOT, NE.nc
NAME = 'set-new-entities-undetached'
DOC = ROOT / 'docs' / f'{NAME}.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450, 451, 452, 453)
D, LOSS = 384, 'std'
ARM_INDEX = 4                                       # new init/query stream (v1 used 0-3)
TASKS = ('detached', 'attached', 'refit-copy7', 'warm-from-bce')


def loss_full(p, E, rs, Ss):
    """NE.loss_fn (std, mapping) with the target code(Y) not detached."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    St = torch.as_tensor(Ss, dtype=torch.float32)
    v0 = St @ E
    parts, tg = [], []
    for r in np.unique(rs):
        m = torch.as_tensor(rs == r)
        parts.append(v0[m] @ p.b.M[r].T)
        tg.append(St[m] @ p.Af[r])
    v, Yc = torch.cat(parts), torch.cat(tg)
    y = (Yc > 0).float()
    bce = F.binary_cross_entropy_with_logits(v @ E.T + p.b.beta, y, reduction='none').sum() / (len(rs) * p.w.n)
    mp = ((v - y @ E) ** 2).sum(1) / p.b.d
    return bce + mp.mean()


def fold_in_full(p, stream, snaps, X0=None):
    X = nn.Parameter(NE.init_codes(p, [NE.INIT_STREAM] + stream) if X0 is None else X0.clone())
    opt = torch.optim.Adam([X], lr=NE.LR)
    rng = np.random.default_rng([NE.QUERY_STREAM] + stream)
    out, log, t0 = {}, [], time.perf_counter()
    for step in range(1, max(snaps) + 1):
        rs, Ss = NE.batch(p, rng)
        loss = loss_full(p, p.E0.index_put((p.fitted,), X), rs, Ss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % 100 == 0 or step in snaps:
            log.append([step, float(loss)])
        if step in snaps:
            out[step] = X.detach().clone()
    return out, log, time.perf_counter() - t0


def key_of(task, seed):
    return f'd{D}-{LOSS}-{task}-fold-in-full-seed{seed}'


def save_codes(key, step, X):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(X, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def job(arg):
    task, seed = arg
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task, seed)
    b, gates, cks = NE.setup(D, LOSS, seed)
    X0, start = None, None
    if task == 'refit-copy7':
        w = NE.World()
        E0 = b.E.clone()
        fitted = np.flatnonzero(w.copy == 7)
        E0[torch.as_tensor(fitted)] = 0.
        prob = NE.Problem(b, w, E0, fitted, 7, range(7), 'all')
        pre_sys = NE.Sys(b, b.E, np.ones(w.n, bool))
        spec = {'new': [7], 'cold': list(range(7))}
        world = 'detached'
    else:
        world = 'attached' if task == 'attached' else 'detached'
        w = NE.World((0,), attached=(world == 'attached'))
        prob = NE.new_world_problem(b, w, 8, 'all')
        present = np.zeros(w.n, bool)
        present[w.old_idx] = True
        pre_sys = NE.Sys(b, prob.E0, present)
        spec = {'new': [8], 'cold': list(range(8))} | ({'c0': [0]} if world == 'attached' else {})
        if task == 'warm-from-bce':
            X0, start = MP.v1_codes('fold-in-bce', seed, 2250)
    ph = {}
    t0 = time.perf_counter()
    groups = NE.make_groups(w, spec)
    old_items, old_pre, old_tru, old_base = NE.old_reference(b, w, pre_sys, gates)
    ph['suites_and_pre_introduction'] = time.perf_counter() - t0
    snaps = (NE.T1,) if task == 'warm-from-bce' else (NE.T1, NE.T2)
    stream = [seed, NE.WORLDS.index(world), 0, ARM_INDEX] + ([1] if task == 'warm-from-bce' else [])
    codes, log, tfit = fold_in_full(prob, stream, snaps, X0)
    ph['fitting'] = tfit
    smp = MP.fixed_sample(prob, seed, 1 if task == 'refit-copy7' else 0)
    res = {'task': task, 'seed': seed, 'world': world, 'n_world': w.n, 'n_fitted': int(len(prob.fitted_np)),
           'base_checkpoint': b.ck, 'gate_checkpoints': cks, 'warm_start_from': start, 'log': log,
           'snapshots': {}, 'posthoc_reads': {}, 'codes': {}}
    t0 = time.perf_counter()
    for step, X in sorted(codes.items()):
        res['snapshots'][str(step)] = NE.evaluate(b, w, gates, X, prob, groups, old_items, old_pre, old_tru, old_base)
        f = MP.field(prob, X, smp)
        res['posthoc_reads'][str(step)] = {'margins': MP.margins(prob, X),
                                           'loss_value': {k: f[k] for k in ('new', 'replay', 'weighted_total')}}
        res['codes'][str(step)] = save_codes(key, step, X)
    ph['evaluation'] = time.perf_counter() - t0
    upd = max(snaps)
    rt = {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd,
          'trainable_parameters': int(len(prob.fitted_np) * b.d), 'wall_seconds': time.perf_counter() - w_,
          'cpu_seconds': time.process_time() - c_, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


def wrapped(arg):
    path = RUNS / 'done' / f'{key_of(*arg)}.json.gz'
    if path.exists():
        try:
            k, res, rt = DUR.load(path)
            for ck in res['codes'].values():
                if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                    raise ValueError('codes changed')
            return k, res, rt
        except (OSError, ValueError, json.JSONDecodeError, EOFError):
            pass
    o = DUR.roundtrip(job(arg))
    DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
    return o


def summarize(results):
    out = {}
    for task in TASKS:
        rs = [results[key_of(task, s)] for s in SEEDS]
        e = {}
        for step in rs[0]['snapshots']:
            sn = [r['snapshots'][step] for r in rs]
            pr = [r['posthoc_reads'][step] for r in rs]
            e[step] = {'outcome': NE.outcome([x['criteria'] for x in sn]),
                       'criteria_per_seed': [x['criteria'] for x in sn],
                       'P1': [x['groups']['new']['placement']['P1'] for x in sn],
                       'P2': [x['groups']['new']['placement']['P2'] for x in sn],
                       'T': [x['groups']['new']['typing']['resp']['T'] for x in sn],
                       'R_oracle': [{k: x['retention']['oracle'][k] for k in ('changed_fraction', 'delta', 'pass')}
                                    for x in sn],
                       'J': [x['joining'] for x in sn],
                       'aliasing': [x['aliasing'] for x in sn],
                       'margins': [p['margins'] for p in pr], 'loss_value': [p['loss_value'] for p in pr]}
        out[task] = e
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    (RUNS / 'done').mkdir(parents=True, exist_ok=True)
    args = [(t, s) for t in TASKS for s in SEEDS]
    args.sort(key=lambda a: a[0] == 'warm-from-bce')                   # long fits first
    workers = int(os.environ.get('EV_WORKERS', '5'))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=4) as pool:
        out = pool.map(wrapped, args, chunksize=1)
    results = {k: r for k, r, _ in out}
    summary = summarize(results)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results, 'summary': summary}, f, sort_keys=True, default=float)
    runtime = {
        'command': '.venv/bin/python -m experiments.set_new_entities_undetached',
        'doc_sha256_at_run': nc.sha256(DOC), 'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_new_entities.py',
                                                           'experiments/set_new_entities_mapping_posthoc.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt['cpu_seconds'] for _, _, rt in out), 'workers': workers,
        'torch_threads': 1, 'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'tasks': {k: rt for k, _, rt in out},
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    for task, e in summary.items():
        print(task, {s: v['outcome'] for s, v in e.items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
