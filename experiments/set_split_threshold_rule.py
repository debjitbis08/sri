"""Frozen contract: docs/set-split-threshold-rule-v1.md. The lowest taught-exact threshold, on fresh seeds.

Trains split code pressure v1's `dense` arm (no pressure) on seeds 468-471 and reads the withheld `child` and `near`
with the threshold rule fixed in the contract: per relation, the lowest threshold on the grid at which the taught
contexts' mean singleton F1 equals its maximum. Decoders: the trained score (primary) and cosine (secondary).

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.set_split_threshold_rule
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
from experiments import set_split_code as SC
from experiments import set_split_pressure as R
from experiments import set_split_pressure_decoder_posthoc as DP

NAME = 'set-split-threshold-rule-v1'
CONTRACT = R.ROOT / 'docs/set-split-threshold-rule-v1.md'
REPORT = R.ROOT / 'reports' / NAME
SEEDS = (468, 469, 470, 471)
R.RUNS = R.ROOT / 'runs' / NAME
KINDS = ('bias', 'cosine')
RELS, A1, MEM = SC.RELS, SC.A1, SC.MEM


def low_tau(model, M, E, r, kind):
    y = A1[r][MEM[r]] > 0
    f = [float(np.mean([DP.metrics(DP.scores(model, M, E[c], r, kind), y, t)[0] for c in R.CTX_A])) for t in DP.GRIDS[kind]]
    return float(DP.GRIDS[kind][int(np.flatnonzero(np.array(f) >= max(f) - 1e-9)[0])]), max(f)


def group(model, M, E, r, kind, tau, ctxs):
    y = A1[r][MEM[r]] > 0
    ms = [DP.metrics(DP.scores(model, M, E[c], r, kind), y, tau) for c in ctxs]
    return {'f1': float(np.mean([m[0] for m in ms])),
            'empty_rejection': None if ms[0][1] is None else float(np.mean([m[1] for m in ms]))}


def read(model):
    M, E = model.ops(), model.E.detach()
    out = {}
    for kind in KINDS:
        o = {'tau': {}, 'taught': {}, 'told_on_withheld_contexts': {}, 'withheld': {}}
        for r in SC.STRUCT_IDX:
            tau, best = low_tau(model, M, E, r, kind)
            o['tau'][RELS[r]] = tau
            o['taught'][RELS[r]] = group(model, M, E, r, kind, tau, R.CTX_A)
            key = 'told_on_withheld_contexts' if r in R.REL_B else 'withheld'
            o[key][RELS[r]] = group(model, M, E, r, kind, tau, R.CTX_B)
        out[kind] = o
    return out


def task(job):
    key, res, rt = R.task(job)
    model = R.Net(R.D, job[1], None)
    model.load_state_dict(torch.load(R.ROOT / res['checkpoint']['file'], weights_only=True)['model'])
    with torch.no_grad():
        res['rule'] = read(model)
    return key, res, rt


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, [('dense', s) for s in SEEDS], chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    rs = [results[f'dense-seed{s}'] for s in SEEDS]
    col = lambda f: {'by_seed': [f(r) for r in rs], 'mean': float(np.mean([f(r) for r in rs]))}
    mean = lambda d, k: float(np.mean([v[k] for v in d.values() if v[k] is not None]))
    summary = {'seeds': list(SEEDS),
               'taught_single_hop_f1_trained_threshold': col(lambda r: r['taught']['single_hop_f1_taught_contexts']),
               'child_withheld_ranked_first': col(lambda r: r['transfer']['child']['withheld']['answers_ranked_first']),
               'child_withheld_f1_pressure_v1_tie_rule': col(lambda r: r['transfer']['child']['withheld']['f1_calibrated'])}
    for kind in KINDS:
        summary[kind] = {
            'child_withheld_f1': col(lambda r: r['rule'][kind]['withheld']['child']['f1']),
            'child_withheld_empty_rejection': col(lambda r: r['rule'][kind]['withheld']['child']['empty_rejection']),
            'near_withheld_f1': col(lambda r: r['rule'][kind]['withheld']['near']['f1']),
            'told_on_withheld_contexts_f1': col(lambda r: mean(r['rule'][kind]['told_on_withheld_contexts'], 'f1')),
            'told_on_withheld_contexts_empty_rejection': col(lambda r: mean(r['rule'][kind]['told_on_withheld_contexts'], 'empty_rejection')),
            'taught_f1': col(lambda r: mean(r['rule'][kind]['taught'], 'f1')),
            'taught_empty_rejection': col(lambda r: mean(r['rule'][kind]['taught'], 'empty_rejection')),
            'tau_child': col(lambda r: r['rule'][kind]['tau']['child'])}
    b = summary['bias']
    summary['readings'] = {
        'fits': bool(sum(x >= .95 for x in summary['taught_single_hop_f1_trained_threshold']['by_seed']) >= 3),
        'answered': bool(sum(x >= .90 for x in b['child_withheld_f1']['by_seed']) >= 3),
        'replicates': bool(b['child_withheld_f1']['mean'] >= .70 and sum(x >= .60 for x in b['child_withheld_f1']['by_seed']) >= 3),
        'no_cost_on_told': bool(b['told_on_withheld_contexts_f1']['mean'] >= .98 and b['told_on_withheld_contexts_empty_rejection']['mean'] >= .95),
        'cosine_answered': bool(sum(x >= .90 for x in summary['cosine']['child_withheld_f1']['by_seed']) >= 3)}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': SC.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(SC.X.git('status', '--porcelain')),
          'contract_sha256': R.nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': R.nc.sha256(__file__),
          'source_hashes': {p: R.nc.sha256(R.ROOT / p) for p in ('experiments/set_split_pressure.py',
                                                                 'experiments/set_split_pressure_decoder_posthoc.py')},
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())), 'fits': len(tasks),
          'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())), 'resumed_tasks': 0,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}, otherwise as split code pressure v1', 'tuning_cost': 'none run'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary), indent=1))


if __name__ == '__main__':
    main()
