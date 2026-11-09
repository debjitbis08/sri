"""Set operator coverage check at grown8 v1 (contract: docs/set-operators-coverage-grown8-v1.md).

grown8, d = 256, 16,000 updates, standard loss, seeds 450-453: singleton coverage sampling (`cover`, from
experiments/set_coverage.py) against the reused scaling v1 fits. Reads, replay and counting are set_coverage's,
with this module's fixture, d, losses, floor and cap set on that module before any work.

  EV_WORKERS=4 .venv/bin/python -m experiments.set_coverage_grown8
  EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_coverage_grown8
"""
import contextlib
import gzip
import io
import json
import multiprocessing
import os
import platform
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_coverage as SC

ROOT, nc = X.ROOT, X.nc
SMOKE = SC.SMOKE
NAME = 'set-operators-coverage-grown8-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-coverage-grown8-v1.md'
REPORT = ROOT / 'reports' / NAME

# configure set_coverage (its functions read these module globals at call time; workers are forked after this)
SC.FIX, SC.D, SC.LOSSES = 'grown8', 256, ('std',)
SC.FLOOR, SC.CAP_SECONDS = 25, 30 * 60
SC.NAME, SC.RUNS, SC.REPORT, SC.CONTRACT = NAME, ROOT / 'runs' / NAME, REPORT, CONTRACT
COV = {'empty_max': .05, 'f1_gap_max': .05, 'seeds': 3}


def summarize(cover, reads, orig_recs, orig_rt):
    s = {'validity': {}, 'cells': {}}
    s['validity']['orig_checkpoints_sha_ok'] = all(r['sha256_ok'] for r in reads if r['kind'] == 'orig')
    s['validity']['orig_replay'] = {
        f"{r['loss']}/{r['seed']}": {'replayed': r['replayed_positive_targets'],
                                     'recorded': orig_rt[(r['loss'], r['seed'])]['generated_positive_targets'],
                                     'match': r['replayed_positive_targets'] ==
                                     orig_rt[(r['loss'], r['seed'])]['generated_positive_targets']}
        for r in reads if r['kind'] == 'orig'}
    floor = {f'{l}/{sd}': min(min(res['appearances']['per_relation'][r]['uncovered_singleton']) for r in SC.PEOPLE_RELS)
             for (l, sd), (res, _) in cover.items()}
    s['validity']['cover_uncovered_singleton_min'] = floor
    s['validity']['cover_floor_met'] = bool(floor) and all(v >= SC.FLOOR for v in floor.values())
    s['validity']['cover_target_count_match'] = {f'{l}/{sd}': rt['counted_positive_targets_match']
                                                 for (l, sd), (_, rt) in cover.items()}
    for kind in ('orig', 'cover'):
        rd = [r for r in reads if r['kind'] == kind and r.get('coverage')]
        recs = [orig_recs[('std', sd)] for sd in SC.SEEDS] if kind == 'orig' else \
               [cover[('std', sd)][0] for sd in SC.SEEDS if ('std', sd) in cover]
        cell = {'seeds_complete': len(recs), 'complete': len(recs) == len(SC.SEEDS) and len(rd) == len(SC.SEEDS)}
        if recs:
            cell['gate'] = SC.gate_summary(recs)
        if rd:
            cell['coverage'] = SC.pooled(rd)
        s['cells'][f'{kind}/std'] = cell
    c = s['cells']['cover/std']
    if not c['complete']:
        s['outcome'] = 'incomplete'
    elif not s['validity']['cover_floor_met']:
        s['outcome'] = 'not read (validity)'
    else:
        cv = c['coverage']
        rep = {g: cv[g]['empty_fail_rate'] <= COV['empty_max'] and
               cv[g]['nonempty_f1_mean'] >= cv['other']['nonempty_f1_mean'] - COV['f1_gap_max']
               for g in ('uncovered', 'window_root')}
        s['coverage_repaired_by_group'] = rep
        s['coverage_repaired'] = all(rep.values())
        g = c['gate']
        s['outcome'] = ('pass' if g['mean_pass'] and g['seed_passes'] >= COV['seeds'] else
                        'coverage repaired, gate fails' if s['coverage_repaired'] else 'coverage errors persist')
    return s


def main():
    t0 = time.perf_counter()
    deadline = time.time() + SC.CAP_SECONDS
    workers = int(os.environ.get('EV_WORKERS', 4))
    orig_recs, orig_rt = SC.load_orig()
    jobs = [('std', sd, deadline) for sd in SC.SEEDS]
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(SC.Wrap(), jobs, chunksize=1))
    cover, skipped = {}, []
    for k, res, rt in out:
        if res is None:
            skipped.append(k)
        else:
            cover[(res['loss'], res['seed'])] = (res, rt)
    rjobs = [('orig', 'std', sd, orig_recs[('std', sd)]['checkpoint']['file'], orig_recs[('std', sd)]['checkpoint']['sha256'])
             for sd in SC.SEEDS]
    rjobs += [('cover', l, sd, res['checkpoint']['file'], res['checkpoint']['sha256']) for (l, sd), (res, _) in cover.items()]
    t_reads = time.perf_counter()
    if time.time() > deadline:
        reads, skipped = [], skipped + ['reads: cap reached']
    else:
        with ctx.Pool(workers, maxtasksperchild=1) as pool:
            reads = list(pool.imap_unordered(SC.read_job, rjobs, chunksize=1))
    reads.sort(key=lambda r: (r['kind'], r['loss'], r['seed']))
    reads_wall = time.perf_counter() - t_reads
    summary = DUR.roundtrip(summarize(cover, reads, orig_recs, orig_rt))
    summary['skipped_by_cap'] = skipped
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_coverage.py', 'experiments/set_scaling.py',
                                                              'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'blas_configuration': blas, 'cap_seconds': SC.CAP_SECONDS,
          'wall_seconds': time.perf_counter() - t0, 'reads_and_replay_wall_seconds': reads_wall,
          'tasks': {SC.key(res['loss'], res['seed']): rt for (_, _), (res, rt) in cover.items()},
          'reads': [{k: r[k] for k in ('kind', 'loss', 'seed', 'wall_seconds')} for r in reads],
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(DUR.roundtrip(
        {'status': NAME, 'cover': {SC.key(l, sd): res for (l, sd), (res, _) in cover.items()}, 'reads': reads}),
        sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('validity', json.dumps(summary['validity']))
    for c, x in summary['cells'].items():
        g = x.get('gate', {})
        print(c, 'complete', x['complete'], 'gate', g.get('mean_pass'), g.get('seed_passes'), g.get('failing_checks'),
              {k: (None if v['empty_fail_rate'] is None else round(v['empty_fail_rate'], 3),
                   None if v['nonempty_f1_mean'] is None else round(v['nonempty_f1_mean'], 3))
               for k, v in x.get('coverage', {}).items()})
    print('outcome', summary['outcome'], summary.get('coverage_repaired_by_group'), 'skipped', skipped,
          'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
