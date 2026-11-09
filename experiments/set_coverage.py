"""Set operator coverage repair v1 (contract: docs/set-operators-coverage-v1.md).

grown2, d = 128, 16,000 updates, seeds 450-453. Singleton coverage sampling (`cover`: size-1 training sets drawn
from the whole domain class, everything else as scaling v1) under the standard and fixed-share losses; the
original-sampling cells are reused from scaling v1. Reads: the original gate, coverage reads by start group,
training appearances per entity and relation (replayed for the reused fits).

  EV_WORKERS=4 .venv/bin/python -m experiments.set_coverage
  EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_coverage
"""
import os
import contextlib
import gzip
import io
import json
import multiprocessing
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_operators as SO
from experiments import set_scaling as SS

ROOT, nc = X.ROOT, X.nc
SMOKE = SS.SMOKE                                   # EV_SMOKE, shared with set_scaling (200 updates there too)
NAME = 'set-operators-coverage-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-coverage-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SCALING = 'set-operators-scaling-v1'
FIX, D, T = 'grown2', 128, 16000
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
LOSSES = ('std', 'share')
CAP_SECONDS = 45 * 60
FLOOR = 100
PEOPLE_RELS = [r for r in SS.RELS if SS.DOM[r] == 'people' and r != 'likes']   # structured, people domain
REPAIR = {'empty_max': .05, 'other_empty_slack': .01, 'other_f1_slack': .02, 'seeds': 3}


# ---------------------------------------------------------------- sampling and appearance counts

COUNTS = None          # (relations, n, 2): input appearances, [singleton, size >= 2]
TARGETS = 0            # generated positive targets, for the replay check


def count(fx, rs, Ss):
    global TARGETS
    for r, S in zip(rs, Ss):
        idx = np.flatnonzero(S)
        if len(idx):
            COUNTS[r, idx, 0 if len(idx) == 1 else 1] += 1
            TARGETS += int(fx.A[SS.RELS[r]][idx].any(0).sum())


def cover_batch(fx, rng):
    """As set_scaling.batch, but a size-1 set is drawn from the whole domain class. The window is still drawn,
    so the draws before the member choice match; the member choice itself uses a different pool."""
    rs, Ss = [], []
    for _ in range(SS.BATCH):
        r = int(rng.integers(len(SS.RELS)))
        size = int(rng.integers(0, SS.MAXTRAIN + 1))
        mem = fx.window(SS.DOM[SS.RELS[r]], rng)
        if size == 1:
            mem = fx.members(SS.DOM[SS.RELS[r]])
        Ss.append(SS.sample_set(rng, mem, size, fx.n))
        rs.append(r)
    rs, Ss = np.array(rs), np.stack(Ss)
    count(fx, rs, Ss)
    return rs, Ss


def replay_orig(seed, steps):
    """Replays scaling v1's dedicated batch stream (no model) and counts appearances and positive targets."""
    global COUNTS, TARGETS
    fx = SS.get_fixture(FIX)
    COUNTS, TARGETS = np.zeros((len(SS.RELS), fx.n, 2), np.int64), 0
    rng = np.random.default_rng([seed, SO.FORMATS.index('set-map')])
    for _ in range(steps):
        rs, Ss = SS.batch(fx, rng)
        count(fx, rs, Ss)
    return COUNTS.copy(), TARGETS


# ---------------------------------------------------------------- fits

def key(loss, seed):
    return f'{FIX}-cover-{loss}-d{D}-T{T}-seed{seed}'


def run_cover(job):
    global COUNTS, TARGETS
    loss, seed, deadline = job
    if time.time() > deadline:
        return key(loss, seed), None, {'skipped': 'cap reached before start'}
    torch.set_num_threads(1)
    fx = SS.get_fixture(FIX)
    COUNTS, TARGETS = np.zeros((len(SS.RELS), fx.n, 2), np.int64), 0
    SS.RUNS = RUNS                       # checkpoints go to this experiment's run directory
    SS.batch = cover_batch               # set_scaling.fit looks batch up at call time
    k, res, rt = SS.task((FIX, 'bank', loss, D, T, seed))
    res['appearances'] = appearance_summary(fx, COUNTS)
    res['counted_positive_targets'] = TARGETS
    rt['counted_positive_targets_match'] = TARGETS == rt['generated_positive_targets']
    return key(loss, seed), res, rt


class Wrap:
    def __call__(self, job):
        loss, seed, _ = job
        path = RUNS / 'done' / f'{key(loss, seed)}.json.gz'
        if path.exists():
            try:
                return DUR.load(path)
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        k, res, rt = run_cover(job)
        if res is None:
            return k, res, rt
        DUR.fsync_path(ROOT / res['checkpoint']['file'])
        o = DUR.roundtrip((k, res, rt))
        path.parent.mkdir(parents=True, exist_ok=True)
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


# ---------------------------------------------------------------- reads

def level(fx, p):
    return int(np.floor(np.log2((p - fx.start['people']) % fx.tree_n + 1)))


def group(fx, p):
    lv = level(fx, p)
    return 'uncovered' if lv < fx.L - 3 else 'window_root' if lv == fx.L - 3 else 'other'


def appearance_summary(fx, C):
    pe = fx.members('people')
    unc = [p for p in pe if group(fx, p) == 'uncovered']
    out = {'per_relation': {}, 'uncovered_people': [int(p) for p in unc]}
    for i, r in enumerate(SS.RELS):
        dom = fx.members(SS.DOM[r])
        c1, c2 = C[i, dom, 0], C[i, dom, 1]
        e = {'singleton_min': int(c1.min()), 'singleton_median': float(np.median(c1)), 'larger_min': int(c2.min()),
             'never_input': int(((c1 + c2) == 0).sum())}
        if SS.DOM[r] == 'people':
            e['uncovered_singleton'] = [int(C[i, p, 0]) for p in unc]
            e['uncovered_larger'] = [int(C[i, p, 1]) for p in unc]
            for g in ('window_root', 'other'):
                m = [p for p in pe if group(fx, p) == g]
                e[f'{g}_singleton_median'] = float(np.median(C[i, m, 0]))
        out['per_relation'][r] = e
    return out


def coverage_read(ckpt, loss, seed):
    fx = SS.get_fixture(FIX)
    m = SS.Model('bank', D, seed, fx)
    m.load_state_dict(torch.load(ckpt))
    m.eval()
    agg = {g: {'empty_n': 0, 'empty_fail': 0, 'f1': []} for g in ('uncovered', 'window_root', 'other')}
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
                    a = agg[group(fx, st[i])]
                    if not y[i].any():
                        a['empty_n'] += 1
                        a['empty_fail'] += bool(pred[i].any())
                    else:
                        tp = (pred[i] & y[i]).sum()
                        a['f1'].append(2 * tp / (pred[i].sum() + y[i].sum()))
    return {g: {'empty_n': a['empty_n'], 'empty_fail': a['empty_fail'],
                'empty_fail_rate': a['empty_fail'] / a['empty_n'] if a['empty_n'] else None,
                'nonempty_n': len(a['f1']), 'nonempty_f1': float(np.mean(a['f1'])) if a['f1'] else None}
            for g, a in agg.items()}


def read_job(job):
    torch.set_num_threads(1)
    kind, loss, seed, ckpt, want_sha = job
    w = time.perf_counter()
    out = {'kind': kind, 'loss': loss, 'seed': seed, 'checkpoint': str(ckpt), 'sha256_ok': None}
    sha = nc.sha256(ROOT / ckpt)
    out['sha256_ok'] = sha == want_sha
    if out['sha256_ok']:
        out['coverage'] = coverage_read(ROOT / ckpt, loss, seed)
    if kind == 'orig':
        C, tg = replay_orig(seed, T)              # full length: checked against the recorded targets
        out['appearances'] = appearance_summary(SS.get_fixture(FIX), C)
        out['replayed_positive_targets'] = tg
    out['wall_seconds'] = time.perf_counter() - w
    return out


# ---------------------------------------------------------------- summary

def pooled(reads):
    out = {}
    for g in ('uncovered', 'window_root', 'other'):
        n = sum(r['coverage'][g]['empty_n'] for r in reads)
        f = sum(r['coverage'][g]['empty_fail'] for r in reads)
        f1 = [r['coverage'][g]['nonempty_f1'] for r in reads if r['coverage'][g]['nonempty_f1'] is not None]
        out[g] = {'empty_fail_rate': f / n if n else None, 'empty_fail': f, 'empty_n': n,
                  'nonempty_f1_mean': float(np.mean(f1)) if f1 else None,
                  'per_seed_empty_fail_rate': [r['coverage'][g]['empty_fail_rate'] for r in reads]}
    return out


def gate_summary(recs):
    vals = [r['gate']['values'] for r in recs]
    mean = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    p = SS.passes(mean)
    return {'mean_values': mean, 'mean_pass': all(p.values()), 'failing_checks': sorted(k for k, ok in p.items() if not ok),
            'seed_passes': sum(r['gate']['all_pass'] for r in recs),
            'per_seed_failing': [sorted(k for k, ok in r['gate']['passed'].items() if not ok) for r in recs],
            'still_improving_seeds': sum(bool(r['still_improving']) for r in recs)}


def classify(cov, orig, gate):
    u, w, o = cov['uncovered'], cov['window_root'], cov['other']
    ou, oo = orig['uncovered'], orig['other']
    repaired = (gate['mean_pass'] and gate['seed_passes'] >= REPAIR['seeds']
                and u['empty_fail_rate'] <= REPAIR['empty_max'] and w['empty_fail_rate'] <= REPAIR['empty_max']
                and o['empty_fail_rate'] <= oo['empty_fail_rate'] + REPAIR['other_empty_slack']
                and o['nonempty_f1_mean'] >= oo['nonempty_f1_mean'] - REPAIR['other_f1_slack'])
    if repaired:
        return 'repaired'
    return 'partial' if u['empty_fail_rate'] <= ou['empty_fail_rate'] / 2 else 'not repaired'


def summarize(cover, reads, orig_recs, orig_rt):
    s = {'validity': {}, 'cells': {}, 'verdicts': {}}
    fx = SS.get_fixture(FIX)
    s['validity']['orig_checkpoints_sha_ok'] = all(r['sha256_ok'] for r in reads if r['kind'] == 'orig')
    rep = {}
    for r in reads:
        if r['kind'] == 'orig':
            rec = orig_rt[(r['loss'], r['seed'])]['generated_positive_targets']
            rep[f"{r['loss']}/{r['seed']}"] = {'replayed': r['replayed_positive_targets'], 'recorded': rec,
                                               'match': r['replayed_positive_targets'] == rec}
    s['validity']['orig_replay'] = rep
    floor = {}
    for (loss, seed), (res, rt) in cover.items():
        ap = res['appearances']['per_relation']
        floor[f'{loss}/{seed}'] = min(min(ap[r]['uncovered_singleton']) for r in PEOPLE_RELS)
    s['validity']['cover_uncovered_singleton_min'] = floor
    s['validity']['cover_floor_met'] = bool(floor) and all(v >= FLOOR for v in floor.values())
    s['validity']['cover_target_count_match'] = {f'{l}/{sd}': rt['counted_positive_targets_match']
                                                 for (l, sd), (_, rt) in cover.items()}
    for loss in LOSSES:
        for kind in ('orig', 'cover'):
            rd = [r for r in reads if r['kind'] == kind and r['loss'] == loss and r.get('coverage')]
            recs = [orig_recs[(loss, sd)] for sd in SEEDS] if kind == 'orig' else \
                   [cover[(loss, sd)][0] for sd in SEEDS if (loss, sd) in cover]
            cell = {'seeds_complete': len(recs), 'complete': len(recs) == len(SEEDS) and len(rd) == len(SEEDS)}
            if recs:
                cell['gate'] = gate_summary(recs)
            if rd:
                cell['coverage'] = pooled(rd)
            s['cells'][f'{kind}/{loss}'] = cell
        c, o = s['cells'][f'cover/{loss}'], s['cells'][f'orig/{loss}']
        if c['complete'] and o['complete'] and s['validity']['cover_floor_met']:
            s['verdicts'][loss] = classify(c['coverage'], o['coverage'], c['gate'])
        else:
            s['verdicts'][loss] = 'incomplete' if not c['complete'] else 'not read (validity)'
    v = s['verdicts']
    s['reading'] = ('coverage alone suffices' if v.get('std') == 'repaired' else
                    'repair needs the loss correction' if v.get('share') == 'repaired' else
                    'coverage mattered but not the whole problem' if 'partial' in v.values() else
                    'diagnosis reconsidered' if set(v.values()) == {'not repaired'} else 'not decided')
    return s


# ---------------------------------------------------------------- main

def load_orig():
    recs, rts = {}, {}
    rt_all = json.load(open(ROOT / f'reports/{SCALING}-runtime.json'))['tasks']
    for loss in LOSSES:
        for sd in SEEDS:
            k = f'{FIX}-bank-{loss}-d{D}-T{T}-seed{sd}'
            _, res, _ = DUR.load(ROOT / 'runs' / SCALING / 'done' / f'{k}.json.gz')
            recs[(loss, sd)], rts[(loss, sd)] = res, rt_all[k]
    return recs, rts


def main():
    t0 = time.perf_counter()
    deadline = time.time() + CAP_SECONDS
    workers = int(os.environ.get('EV_WORKERS', 4))
    orig_recs, orig_rt = load_orig()
    jobs = [(loss, sd, deadline) for loss in LOSSES for sd in SEEDS]
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(Wrap(), jobs, chunksize=1))
    cover = {}
    skipped = []
    for k, res, rt in out:
        if res is None:
            skipped.append(k)
        else:
            cover[(res['loss'], res['seed'])] = (res, rt)
    rjobs = [('orig', l, sd, orig_recs[(l, sd)]['checkpoint']['file'], orig_recs[(l, sd)]['checkpoint']['sha256'])
             for l in LOSSES for sd in SEEDS]
    rjobs += [('cover', l, sd, res['checkpoint']['file'], res['checkpoint']['sha256']) for (l, sd), (res, _) in cover.items()]
    t_reads = time.perf_counter()
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        reads = list(pool.imap_unordered(read_job, rjobs, chunksize=1))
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
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'blas_configuration': blas, 'cap_seconds': CAP_SECONDS,
          'wall_seconds': time.perf_counter() - t0, 'reads_and_replay_wall_seconds': reads_wall,
          'tasks': {k: rt for (_, _), (res, rt) in cover.items() for k in [key(res['loss'], res['seed'])]},
          'reads': [{k: r[k] for k in ('kind', 'loss', 'seed', 'wall_seconds')} for r in reads],
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(DUR.roundtrip(
        {'status': NAME, 'cover': {key(l, sd): res for (l, sd), (res, _) in cover.items()}, 'reads': reads}),
        sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('validity', json.dumps(summary['validity']))
    for c, x in summary['cells'].items():
        g = x.get('gate', {})
        print(c, 'complete', x['complete'], 'gate', g.get('mean_pass'), g.get('seed_passes'), g.get('failing_checks'),
              {k: (round(v['empty_fail_rate'], 3) if v['empty_fail_rate'] is not None else None,
                   round(v['nonempty_f1_mean'], 3) if v['nonempty_f1_mean'] is not None else None)
               for k, v in x.get('coverage', {}).items()})
    print('verdicts', summary['verdicts'], summary['reading'], 'skipped', skipped)


if __name__ == '__main__':
    main()
