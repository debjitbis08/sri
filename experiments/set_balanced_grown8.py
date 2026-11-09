"""Set operator balanced exposure at grown8 v1 (contract: docs/set-operators-balanced-grown8-v1.md).

grown8, d = 256, 16,000 updates, standard loss, seeds 450-453. `balanced`: singleton coverage sampling, except that
a size-1 people set is drawn from the 14 uncovered people with probability 0.18 (else from all people). The
original (scaling v1) and singleton-coverage (grown8 coverage check) fits are reused.

  EV_WORKERS=4 .venv/bin/python -m experiments.set_balanced_grown8
  EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_balanced_grown8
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
from experiments import set_coverage_grown8 as G8          # configures SC for grown8, d = 256, std
from experiments import set_scaling as SS

ROOT, nc = X.ROOT, X.nc
SMOKE = SC.SMOKE
NAME = 'set-operators-balanced-grown8-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-balanced-grown8-v1.md'
REPORT = ROOT / 'reports' / NAME
COVER_DONE = ROOT / 'runs' / 'set-operators-coverage-grown8-v1' / 'done'
Q = 0.18
FLOOR = 150
PEOPLE_DOMAIN = [r for r in SS.RELS if SS.DOM[r] == 'people']          # includes likes
RULE = {'close_f1': .05, 'close_empty': .05, 'cost': .02}

SC.NAME, SC.RUNS, SC.REPORT, SC.CONTRACT, SC.FLOOR = NAME, ROOT / 'runs' / NAME, REPORT, CONTRACT, FLOOR
GROUPS = ('uncovered', 'window_root', 'other')


def uncovered(fx):
    return np.array([p for p in fx.members('people') if SC.group(fx, p) == 'uncovered'])


def balanced_batch(fx, rng, _unc={}):
    """cover_batch, with a size-1 people set drawn from the uncovered people with probability Q."""
    if fx.name not in _unc:
        _unc[fx.name] = uncovered(fx)
    rs, Ss = [], []
    for _ in range(SS.BATCH):
        r = int(rng.integers(len(SS.RELS)))
        size = int(rng.integers(0, SS.MAXTRAIN + 1))
        c = SS.DOM[SS.RELS[r]]
        mem = fx.window(c, rng)
        if size == 1:
            mem = fx.members(c)
            if c == 'people' and rng.random() < Q:
                mem = _unc[fx.name]
        Ss.append(SS.sample_set(rng, mem, size, fx.n))
        rs.append(r)
    rs, Ss = np.array(rs), np.stack(Ss)
    SC.count(fx, rs, Ss)
    return rs, Ss


def key(loss, seed):
    return f'{SC.FIX}-balanced-{loss}-d{SC.D}-T{SC.T}-seed{seed}'


def run_balanced(job):
    loss, seed, deadline = job
    if time.time() > deadline:
        return key(loss, seed), None, {'skipped': 'cap reached before start'}
    torch.set_num_threads(1)
    fx = SS.get_fixture(SC.FIX)
    SC.COUNTS, SC.TARGETS = np.zeros((len(SS.RELS), fx.n, 2), np.int64), 0
    SS.RUNS = SC.RUNS
    SS.batch = balanced_batch
    k, res, rt = SS.task((SC.FIX, 'bank', loss, SC.D, SC.T, seed))
    res['appearances'] = SC.appearance_summary(fx, SC.COUNTS)
    res['counted_positive_targets'] = SC.TARGETS
    rt['counted_positive_targets_match'] = SC.TARGETS == rt['generated_positive_targets']
    return key(loss, seed), res, rt


SC.run_cover, SC.key = run_balanced, key           # SC.Wrap looks both up at call time


# ---------------------------------------------------------------- reads

def read(job):
    """Coverage read in set_coverage's format, plus non-empty F1 by group and chain length, and by relation at length 1."""
    torch.set_num_threads(1)
    kind, seed, ckpt, want = job
    w = time.perf_counter()
    out = {'kind': kind, 'loss': 'std', 'seed': seed, 'checkpoint': str(ckpt), 'sha256_ok': nc.sha256(ROOT / ckpt) == want}
    if not out['sha256_ok']:
        return out
    fx = SS.get_fixture(SC.FIX)
    m = SS.Model('bank', SC.D, seed, fx)
    m.load_state_dict(torch.load(ROOT / ckpt))
    m.eval()
    agg = {g: {'empty_n': 0, 'empty_fail': 0, 'f1': []} for g in GROUPS}
    by_len = {g: {k: [] for k in (1, 2, 3, 4)} for g in GROUPS}
    by_rel = {g: {} for g in GROUPS}
    with torch.no_grad():
        M = m.ops()
        for k in (1, 2, 3, 4):
            for t in fx.types[k]:
                if 'likes' in t or SS.DOM[t[0]] != 'people':
                    continue
                st, y = fx.oracle[t]
                sc, _, _ = SS.run_chain(m, M, fx, t, fx.onehot(st))
                pred = sc > 0
                for i in range(len(st)):
                    g = SC.group(fx, st[i])
                    a = agg[g]
                    if not y[i].any():
                        a['empty_n'] += 1
                        a['empty_fail'] += bool(pred[i].any())
                    else:
                        f = float(2 * (pred[i] & y[i]).sum() / (pred[i].sum() + y[i].sum()))
                        a['f1'].append(f)
                        by_len[g][k].append(f)
                        if k == 1:
                            by_rel[g].setdefault(t[0], []).append(f)
    out['coverage'] = {g: {'empty_n': a['empty_n'], 'empty_fail': a['empty_fail'],
                           'empty_fail_rate': a['empty_fail'] / a['empty_n'] if a['empty_n'] else None,
                           'nonempty_n': len(a['f1']), 'nonempty_f1': float(np.mean(a['f1'])) if a['f1'] else None}
                       for g, a in agg.items()}
    out['f1_by_length'] = {g: {k: (float(np.mean(v)) if v else None, len(v)) for k, v in d.items()} for g, d in by_len.items()}
    out['f1_length1_by_relation'] = {g: {r: (float(np.mean(v)), len(v)) for r, v in d.items()} for g, d in by_rel.items()}
    out['wall_seconds'] = time.perf_counter() - w
    return out


# ---------------------------------------------------------------- summary

def summarize(bal, reads, recs):
    s = {'validity': {}, 'cells': {}}
    s['validity']['reused_checkpoints_sha_ok'] = all(r['sha256_ok'] for r in reads if r['kind'] != 'balanced')
    floor = {str(sd): min(min(res['appearances']['per_relation'][r]['uncovered_singleton']) for r in PEOPLE_DOMAIN)
             for (_, sd), (res, _) in bal.items()}
    s['validity']['balanced_uncovered_singleton_min'] = floor
    s['validity']['balanced_floor_met'] = bool(floor) and all(v >= FLOOR for v in floor.values())
    s['validity']['balanced_target_count_match'] = {str(sd): rt['counted_positive_targets_match'] for (_, sd), (_, rt) in bal.items()}
    s['validity']['other_singleton_median'] = {str(sd): {r: res['appearances']['per_relation'][r]['other_singleton_median']
                                                         for r in PEOPLE_DOMAIN} for (_, sd), (res, _) in bal.items()}
    for kind in ('orig', 'cover', 'balanced'):
        rd = [r for r in reads if r['kind'] == kind and r.get('coverage')]
        rc = recs[kind]
        cell = {'seeds_complete': len(rc), 'complete': len(rc) == len(SC.SEEDS) and len(rd) == len(SC.SEEDS)}
        if rc:
            cell['gate'] = SC.gate_summary(rc)
        if rd:
            cell['coverage'] = SC.pooled(rd)
            cell['gap'] = cell['coverage']['other']['nonempty_f1_mean'] - cell['coverage']['uncovered']['nonempty_f1_mean']
            cell['per_seed_gap'] = [r['coverage']['other']['nonempty_f1'] - r['coverage']['uncovered']['nonempty_f1'] for r in rd]
            cell['f1_by_length'] = {g: {k: float(np.mean([r['f1_by_length'][g][str(k)][0] for r in rd
                                                           if r['f1_by_length'][g][str(k)][0] is not None] or [np.nan]))
                                        for k in (1, 2, 3, 4)} for g in GROUPS}
            rels = sorted({rl for r in rd for rl in r['f1_length1_by_relation']['other']})
            cell['f1_length1_by_relation'] = {g: {rl: float(np.mean([r['f1_length1_by_relation'][g][rl][0] for r in rd
                                                                      if rl in r['f1_length1_by_relation'][g]] or [np.nan]))
                                                  for rl in rels} for g in GROUPS}
        s['cells'][kind] = cell
    b, c = s['cells']['balanced'], s['cells']['cover']
    if not (b['complete'] and c['complete']):
        s['outcome'] = 'incomplete'
    elif not s['validity']['balanced_floor_met']:
        s['outcome'] = 'not read (validity)'
    else:
        u, o = b['coverage']['uncovered'], b['coverage']['other']
        if u['nonempty_f1_mean'] >= o['nonempty_f1_mean'] - RULE['close_f1'] and u['empty_fail_rate'] <= RULE['close_empty']:
            s['outcome'] = 'gap closed'
        elif b['gap'] <= c['gap'] / 2:
            s['outcome'] = 'gap narrowed'
        else:
            s['outcome'] = 'gap persists'
        drop_other = c['coverage']['other']['nonempty_f1_mean'] - o['nonempty_f1_mean']
        drops = {k: c['gate']['mean_values'][k] - v for k, v in b['gate']['mean_values'].items()
                 if c['gate']['mean_values'][k] - v > RULE['cost']}
        s['cost'] = {'other_f1_drop': drop_other, 'gate_checks_dropping_over_0.02': drops,
                     'flagged': drop_other > RULE['cost'] or bool(drops)}
    return s


def reused():
    orig_recs, _ = SC.load_orig()
    recs = {'orig': [orig_recs[('std', sd)] for sd in SC.SEEDS], 'cover': []}
    jobs = [('orig', sd, r['checkpoint']['file'], r['checkpoint']['sha256']) for sd, r in zip(SC.SEEDS, recs['orig'])]
    for sd in SC.SEEDS:
        _, res, _ = DUR.load(COVER_DONE / f'{SC.FIX}-cover-std-d{SC.D}-T{SC.T}-seed{sd}.json.gz')
        recs['cover'].append(res)
        jobs.append(('cover', sd, res['checkpoint']['file'], res['checkpoint']['sha256']))
    return recs, jobs


def main():
    t0 = time.perf_counter()
    deadline = time.time() + SC.CAP_SECONDS
    workers = int(os.environ.get('EV_WORKERS', 4))
    recs, rjobs = reused()
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(SC.Wrap(), [('std', sd, deadline) for sd in SC.SEEDS], chunksize=1))
    bal, skipped = {}, []
    for k, res, rt in out:
        if res is None:
            skipped.append(k)
        else:
            bal[(res['loss'], res['seed'])] = (res, rt)
    recs['balanced'] = [bal[('std', sd)][0] for sd in SC.SEEDS if ('std', sd) in bal]
    rjobs += [('balanced', sd, res['checkpoint']['file'], res['checkpoint']['sha256']) for (_, sd), (res, _) in bal.items()]
    t_reads = time.perf_counter()
    if time.time() > deadline:
        reads, skipped = [], skipped + ['reads: cap reached']
    else:
        with ctx.Pool(workers, maxtasksperchild=1) as pool:
            reads = list(pool.imap_unordered(read, rjobs, chunksize=1))
    reads = DUR.roundtrip(sorted(reads, key=lambda r: (r['kind'], r['seed'])))
    reads_wall = time.perf_counter() - t_reads
    summary = DUR.roundtrip(summarize(bal, reads, recs))
    summary['skipped_by_cap'] = skipped
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_coverage.py', 'experiments/set_coverage_grown8.py',
                                                              'experiments/set_scaling.py', 'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'blas_configuration': blas, 'cap_seconds': SC.CAP_SECONDS, 'load_average_at_end': os.getloadavg(),
          'wall_seconds': time.perf_counter() - t0, 'reads_wall_seconds': reads_wall,
          'tasks': {key('std', sd): rt for (_, sd), (_, rt) in bal.items()},
          'reads': [{k: r.get(k) for k in ('kind', 'seed', 'wall_seconds')} for r in reads],
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(DUR.roundtrip(
        {'status': NAME, 'balanced': {key('std', sd): res for (_, sd), (res, _) in bal.items()}, 'reads': reads}),
        sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('validity', json.dumps(summary['validity']))
    for c, x in summary['cells'].items():
        g = x.get('gate', {})
        print(c, 'complete', x['complete'], 'gate', g.get('mean_pass'), g.get('seed_passes'), g.get('failing_checks'),
              'gap', None if 'gap' not in x else round(x['gap'], 3),
              {k: (None if v['empty_fail_rate'] is None else round(v['empty_fail_rate'], 3),
                   None if v['nonempty_f1_mean'] is None else round(v['nonempty_f1_mean'], 3))
               for k, v in x.get('coverage', {}).items()})
    print('outcome', summary['outcome'], 'cost', summary.get('cost'), 'skipped', skipped, 'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
