"""Frozen contract: docs/relation-twoway-family-confirm-v1.md. Confirmation on fresh seeds of the threshold-0 read of
two-way heads on the withheld-child fixture v1: the `twoway` arm unchanged, read at threshold 0 fixed beforehand.

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.relation_twoway_family_confirm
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
from experiments import relation_twoway_family as TF

nc, ROOT, X = TF.nc, TF.ROOT, TF.X
NAME = 'relation-twoway-family-confirm-v1'
CONTRACT = ROOT / 'docs/relation-twoway-family-confirm-v1.md'
TF.RUNS = ROOT / 'runs' / NAME
REPORT = ROOT / 'reports' / NAME
SEEDS = (500, 501, 502, 503)


def summarize(results):
    rs = [results[f'twoway-seed{s}']['reads'] for s in SEEDS]
    col = lambda f: [f(r) for r in rs]
    c = {'taught_f1_threshold_0': col(lambda r: float(np.mean([r['threshold_0'][nm]['contexts_0_3']['f1'] for nm in TF.RF.NAMES]))),
         'told_on_4_7_f1_threshold_0': col(lambda r: float(np.mean([r['threshold_0'][nm]['contexts_4_7']['f1'] for nm in TF.RF.NAMES
                                                                    if nm not in TF.RF.WITHHELD]))),
         'converse_agreement_4_7': col(lambda r: r['converse_agreement_4_7']),
         'child_code_distance_to_exchanged_parent': col(lambda r: r['child_code_distance_to_exchanged_parent'])}
    for w in TF.RF.WITHHELD:
        for key in ('threshold_0', 'rule'):
            for f in ('f1', 'ranked_first', 'empty_rejection'):
                c[f'{w}_withheld_{f}_{key}'] = col(lambda r: r[key][w]['contexts_4_7'][f])
    readings = {'fits': bool(sum(x >= .98 for x in c['taught_f1_threshold_0']) >= 3),
                'answered': bool(sum(x >= .90 for x in c['child_withheld_f1_threshold_0']) >= 3),
                'near_answered': bool(sum(x >= .90 for x in c['near_withheld_f1_threshold_0']) >= 3),
                'no_cost_on_told': bool(np.mean(c['told_on_4_7_f1_threshold_0']) >= .98),
                'child_rejection': bool(np.mean([x for x in c['child_withheld_empty_rejection_threshold_0']]) >= .95)}
    return {'cells': c, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(TF.run, TF.RUNS / 'done', '{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, [('twoway', s) for s in SEEDS], chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_twoway_family.py',
                                                             'experiments/relation_roleheads_family.py')},
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary), indent=1))


if __name__ == '__main__':
    main()
