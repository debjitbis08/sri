"""Post hoc to split code pressure v1 (docs/set-split-pressure-v1-results.md): `dense` and `table-reset` to 24,000 updates.

Not part of the frozen contract; no reading fixed beforehand. In the main run `table-reset` ranked the withheld `child`
first in every seed and failed `fits`, because the taught contexts were the last to be reset. Here the same two arms
train for 24,000 updates on the main run's initialisation and query stream, with the same resets (2,000 to 12,000), so
every table has at least 12,000 updates after its last reset. The curve at 16,000 must equal the main run's last point.

Usage: EV_WORKERS=8 .venv/bin/python -m experiments.set_split_pressure_settle
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import gzip
import json
import multiprocessing
import resource
import sys
import time

from experiments import durable as DUR
from experiments import set_split_pressure as R

NAME = 'set-split-pressure-settle-posthoc'
MAIN = R.ROOT / 'reports/set-split-pressure-v1.json.gz'
ARMS = ('dense', 'table-reset')
R.STEPS, R.CURVE_POINTS = 24000, 12
R.RUNS = R.ROOT / 'runs' / NAME
REPORT = R.ROOT / 'reports' / NAME


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 8))
    js = [(arm, seed) for seed in R.SEEDS for arm in ARMS]
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(R.task, js, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in sorted(out)})
    tasks = {k: r for k, _, r in sorted(out)}
    main_run = json.loads(gzip.decompress(MAIN.read_bytes()))['results']
    same = {k: [c for c in r['curve'] if c[0] == 16000][0] == main_run[k]['curve'][-1] for k, r in results.items()}
    assert all(same.values()), same
    summary = R.summarize({**{k: r for k, r in main_run.items() if r['arm'] not in ARMS}, **results})
    summary = {'arms': {a: summary['arms'][a] for a in ARMS}, 'readings': {a: summary['readings'][a] for a in ARMS},
               'curve_at_16000_equals_main_run': same}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': R.SC.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(R.SC.X.git('status', '--porcelain')), 'script_sha256': R.nc.sha256(__file__),
          'runner_sha256': R.nc.sha256(R.__file__), 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'resumed_tasks': 0, 'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'tasks': tasks, 'tuning_cost': 'none run'}
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode(), mtime=0))
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    for arm in ARMS:
        print(arm, {m: (round(v['mean'], 3), [round(x, 2) for x in v['by_seed']]) for m, v in summary['arms'][arm].items()
                    if m in ('taught_single_hop_f1', 'child_withheld_ranked_first', 'child_withheld_f1_calibrated',
                             'near_withheld_ranked_first', 'refit_one_context_reads_another', 'converse_agreement_withheld')},
              summary['readings'][arm])


if __name__ == '__main__':
    main()
