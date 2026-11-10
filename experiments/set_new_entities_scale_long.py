"""full-normfix to 20,000 updates (docs/set-new-entities-scale-long.md).

Reruns the three full-normfix arms of experiments/set_new_entities_scale.py on their own streams, snapshotting further;
the 2,250 / 9,000 snapshots are checked bit-identical to the saved codes.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_new_entities_scale_long          (rerun to resume)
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

from experiments import durable as DUR
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP
from experiments import set_new_entities_scale as S

ROOT, nc = NE.ROOT, NE.nc
NAME = 'set-new-entities-scale-long'
DOC = ROOT / 'docs' / f'{NAME}.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = S.SEEDS
ARMS = ('full-normfix', 'full-normfix-attached', 'full-normfix-warm')
EXTRA = (12000, 16000, 20000)


def job(arg):
    arm, seed = arg
    d, loss, world, form, lam, normfix, start, old_snaps, sidx = S.ARMS[arm]
    snaps = tuple(sorted(set(old_snaps) | set(EXTRA)))
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = S.key_of(arm, seed)
    b, gates, cks = NE.setup(d, loss, seed)
    w = NE.World((0,), attached=(world == 'attached'))
    prob = NE.new_world_problem(b, w, 8, 'all')
    present = np.zeros(w.n, bool)
    present[w.old_idx] = True
    pre_sys = NE.Sys(b, prob.E0, present)
    spec = {'new': [8], 'cold': list(range(8))} | ({'c0': [0]} if world == 'attached' else {})
    X0, start_ck = (MP.v1_codes('fold-in-bce', seed, NE.T1) if start == 'bce' else (None, None))
    ph = {}
    t0 = time.perf_counter()
    groups = NE.make_groups(w, spec)
    old_items, old_pre, old_tru, old_base = NE.old_reference(b, w, pre_sys, gates)
    ph['suites_and_pre_introduction'] = time.perf_counter() - t0
    codes, log, tfit = S.fit(prob, [seed, NE.WORLDS.index(world), 0, sidx], snaps, loss, form, lam, normfix, X0)
    ph['fitting'] = tfit
    _, prev, _ = DUR.load(S.RUNS / 'done' / f'{key}.json.gz')
    identical = {}
    for st, ck in prev['codes'].items():
        assert nc.sha256(ROOT / ck['file']) == ck['sha256']
        identical[st] = bool(torch.equal(torch.load(ROOT / ck['file'], weights_only=True), codes[int(st)]))
    smp = MP.fixed_sample(prob, seed, 0)
    res = {'arm': arm, 'seed': seed, 'd': d, 'loss': loss, 'world': world, 'warm_start_from': start_ck,
           'reproduces_saved_snapshots': identical, 'base_checkpoint': b.ck, 'gate_checkpoints': cks, 'log': log,
           'snapshots': {}, 'posthoc_reads': {}, 'codes': {}}
    t0 = time.perf_counter()
    for step, X in sorted(codes.items()):
        res['snapshots'][str(step)] = NE.evaluate(b, w, gates, X, prob, groups, old_items, old_pre, old_tru, old_base)
        res['posthoc_reads'][str(step)] = {'margins': MP.margins(prob, X), 'loss_value': S.loss_value(prob, X, smp, loss)}
        RUNS.mkdir(parents=True, exist_ok=True)
        f = RUNS / f'{key}-T{step}.pt'
        torch.save(X, f)
        DUR.fsync_path(f)
        res['codes'][str(step)] = {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}
    ph['evaluation'] = time.perf_counter() - t0
    rt = {'phases_wall_seconds': ph, 'updates': max(snaps), 'ms_per_update': 1000 * tfit / max(snaps),
          'wall_seconds': time.perf_counter() - w_, 'cpu_seconds': time.process_time() - c_,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s) identical={identical}', flush=True)
    return key, res, rt


def wrapped(arg):
    path = RUNS / 'done' / f'{S.key_of(*arg)}.json.gz'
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


def main():
    w, c = time.perf_counter(), time.process_time()
    (RUNS / 'done').mkdir(parents=True, exist_ok=True)
    args = [(a, s) for a in ARMS for s in SEEDS]
    workers = int(os.environ.get('EV_WORKERS', '5'))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=4) as pool:
        out = pool.map(wrapped, args, chunksize=1)
    results = {k: r for k, r, _ in out}
    S_ARMS = S.ARMS
    summary = {}
    for arm in ARMS:
        S.ARMS = {arm: S_ARMS[arm]}
        summary.update(S.summarize(results))
    S.ARMS = S_ARMS
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results, 'summary': summary}, f, sort_keys=True, default=float)
    runtime = {
        'command': '.venv/bin/python -m experiments.set_new_entities_scale_long',
        'doc_sha256_at_run': nc.sha256(DOC), 'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_new_entities.py',
                                                           'experiments/set_new_entities_mapping_posthoc.py',
                                                           'experiments/set_new_entities_scale.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt['cpu_seconds'] for _, _, rt in out), 'workers': workers,
        'torch_threads': 1, 'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'tasks': {k: rt for k, _, rt in out},
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    for arm, e in summary.items():
        print(arm, {s: v['outcome'] for s, v in e.items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
