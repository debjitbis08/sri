"""Set operator threshold calibration v1 (contract: docs/set-operators-threshold-calibration-v1.md).

Existing scaling v1 checkpoints (copies8, d = 256 main and d = 384 control, seeds 450-453); no training. Decoders:
original (tau = 0), one global tau, per-relation tau_r, all chosen on a fixed grid from newly sampled single-step
training-distribution queries. Chains use the final relation's tau; intermediate vectors are never thresholded.

  .venv/bin/python -m experiments.set_threshold_calibration
  EV_SMOKE=1 .venv/bin/python -m experiments.set_threshold_calibration
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # before numpy: one math-library thread per worker
import gzip
import json
import multiprocessing
import platform
import resource
import sys
import time
import warnings

import numpy as np
import torch

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_scaling as SS

warnings.filterwarnings('ignore')
ROOT, nc = X.ROOT, X.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-operators-threshold-calibration-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-threshold-calibration-v1.md'
REPORT = ROOT / 'reports' / NAME
REC = 'runs/set-operators-scaling-v1/done/{}-bank-std-d{}-T16000-seed{}.json.gz'
CASES = (('copies8', 256, 'main'), ('copies8', 384, 'control'))
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
NBATCH = 10 if SMOKE else 100
CAL_STREAM = 2036
GRID = (1.0, .5, 0., -.5, -1., -1.5, -2., -2.5, -3., -3.5, -4.)
DECODERS = ('original', 'global', 'per-relation')
CAP_SECONDS = 20 * 60
ACQ = ('single_hop_set_f1', 'single_hop_empty_rejection', 'edge_f1', 'edge_empty_rejection')

TAU = np.zeros(len(SS.RELS))           # thresholds in force for the current evaluation (per worker process)
_run_chain = SS.run_chain


def run_chain_tau(model, M, fx, seq, S, forced=False):
    sc, states, inter = _run_chain(model, M, fx, seq, S, forced)
    return sc - TAU[SS.RELS.index(seq[-1])], states, inter


def acquisition_tau(model, M, fx, evs, strata=tuple(SS.STRATA)):
    acq = {}
    for r in SS.RELS:
        for st in strata:
            Ss = evs[(r,)][st]
            dec = model.score(model.code(Ss)).numpy()                       # canonical decoding: no relation, tau = 0
            hop = model.score(model.code(Ss) @ M[SS.RELS.index(r)].T).numpy() - TAU[SS.RELS.index(r)]
            acq[f'{r}/{st}'] = {'decode': SS.summ(dec, Ss), 'hop': SS.summ(hop, SS.image(fx.A[r], Ss)), 'n_sets': len(Ss)}
    return acq


SS.run_chain, SS.acquisition = run_chain_tau, acquisition_tau        # SS.evaluate looks both up at call time


def query_f1(pred, y):
    """Per-query F1; an empty truth scores 1 only for an empty prediction."""
    tp = (pred & y).sum(1)
    den = pred.sum(1) + y.sum(1)
    return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1))


def load(fix, d, seed):
    _, res, _ = DUR.load(ROOT / REC.format(fix, d, seed))
    ck = res['checkpoint']
    ok = nc.sha256(ROOT / ck['file']) == ck['sha256']
    fx = SS.get_fixture(fix)
    m = SS.Model('bank', d, seed, fx)
    m.load_state_dict(torch.load(ROOT / ck['file']))
    m.eval()
    return fx, m, ok


def calibrate(fx, m, seed, eval_keys):
    rng = np.random.default_rng([CAL_STREAM, seed])
    rs, Ss = [], []
    for _ in range(NBATCH):
        r, S = SS.batch(fx, rng)
        rs.append(r)
        Ss.append(S)
    rs, Ss = np.concatenate(rs), np.concatenate(Ss)
    keep = np.array([(SS.RELS[r], S.tobytes()) not in eval_keys for r, S in zip(rs, Ss)])
    dropped = int((~keep).sum())
    rs, Ss = rs[keep], Ss[keep]
    curves = {r: {} for r in SS.RELS}
    allq = {t: [] for t in GRID}
    with torch.no_grad():
        M = m.ops()
        for i, r in enumerate(SS.RELS):
            sel = rs == i
            if not sel.any():
                continue
            S = Ss[sel]
            Y = np.stack([fx.A[r][np.flatnonzero(s)].any(0) if s.any() else np.zeros(fx.n, bool) for s in S])
            sc = m.score(m.code(S) @ M[i].T).numpy()
            for t in GRID:
                f = query_f1(sc > t, Y)
                curves[r][t] = float(f.mean())
                allq[t].append(f)
    best = lambda c: max(c, key=lambda t: (round(c[t], 12), -abs(t)))   # ties go to the value closest to 0
    per = {r: best(c) for r, c in curves.items() if c}
    glob_curve = {t: float(np.concatenate(v).mean()) for t, v in allq.items()}
    return {'queries': int(len(rs)), 'dropped_eval_duplicates': dropped, 'dropped_fraction': dropped / (dropped + len(rs)),
            'queries_per_relation': {r: int((rs == i).sum()) for i, r in enumerate(SS.RELS)},
            'curves': {r: {str(t): v for t, v in c.items()} for r, c in curves.items()},
            'global_curve': {str(t): v for t, v in glob_curve.items()},
            'tau_per_relation': per, 'tau_global': best(glob_curve)}


def upward_f1(fx, m):
    with torch.no_grad():
        M = m.ops()
        st, y = fx.oracle[('child',)]
        ne = np.flatnonzero(y.any(1))
        sc, _, _ = SS.run_chain(m, M, fx, ('child',), fx.onehot(st[ne]))
    return float(query_f1(sc > 0, y[ne]).mean())


def job(args):
    torch.set_num_threads(1)
    fix, d, role, seed, deadline = args
    global TAU
    t0 = time.perf_counter()
    fx, m, ok = load(fix, d, seed)
    out = {'fixture': fix, 'd': d, 'role': role, 'seed': seed, 'sha256_ok': ok, 'decoders': {}, 'skipped': []}
    if not ok:
        return out, {}
    evw = SS.eval_sets(fx, 'windowed')
    eval_keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
    tc = time.perf_counter()
    cal = calibrate(fx, m, seed, eval_keys)
    rt = {'calibration_seconds': time.perf_counter() - tc, 'load_seconds': tc - t0, 'evaluation_seconds': {}}
    out['calibration'] = cal
    taus = {'original': np.zeros(len(SS.RELS)), 'global': np.full(len(SS.RELS), cal['tau_global']),
            'per-relation': np.array([cal['tau_per_relation'].get(r, 0.) for r in SS.RELS])}
    for dec in DECODERS:
        if time.time() > deadline:
            out['skipped'].append(dec)
            continue
        te = time.perf_counter()
        TAU = taus[dec]
        ev = SS.evaluate(m, fx, evw, None)
        acq = ev['acquisition']['windowed']
        out['decoders'][dec] = {
            'tau': dict(zip(SS.RELS, map(float, TAU))),
            'gate_values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
            'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
            'upward_f1': upward_f1(fx, m),
            'by_relation_size': {k: {'f1': v['hop']['f1'], 'empty_rejection': v['hop']['empty_rejection']} for k, v in acq.items()}}
        rt['evaluation_seconds'][dec] = time.perf_counter() - te
    TAU = np.zeros(len(SS.RELS))
    rt['wall_seconds'] = time.perf_counter() - t0
    rt['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out, rt


def summarize(rows):
    s = {'validity': {'checkpoints_sha_ok': all(r['sha256_ok'] for r in rows),
                      'max_dropped_fraction': max(r['calibration']['dropped_fraction'] for r in rows if 'calibration' in r)},
         'cells': {}}
    s['validity']['dropped_over_10pct'] = s['validity']['max_dropped_fraction'] > .10
    for fix, d, role in CASES:
        rr = [r for r in rows if r['fixture'] == fix and r['d'] == d]
        for dec in DECODERS:
            have = [r for r in rr if dec in r['decoders']]
            cell = {'seeds': len(have), 'complete': len(have) == len(SEEDS)}
            if have:
                vals = [r['decoders'][dec]['gate_values'] for r in have]
                mean = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
                p = SS.passes(mean)
                cell.update(mean_values=mean, mean_pass=all(p.values()), failing=sorted(k for k, ok in p.items() if not ok),
                            seed_passes=sum(r['decoders'][dec]['all_pass'] for r in have),
                            per_seed_failing=[r['decoders'][dec]['failing'] for r in have],
                            acquisition_precondition=all(mean[k] >= .95 for k in ACQ),
                            upward_f1=float(np.mean([r['decoders'][dec]['upward_f1'] for r in have])),
                            tau_per_seed=[r['decoders'][dec]['tau'] for r in have])
                keys = have[0]['decoders'][dec]['by_relation_size']
                cell['by_relation_size'] = {k: {f: (float(np.nanmean([np.nan if r['decoders'][dec]['by_relation_size'][k][f] is None
                                                                       else r['decoders'][dec]['by_relation_size'][k][f] for r in have]))
                                                    if any(r['decoders'][dec]['by_relation_size'][k][f] is not None for r in have) else None)
                                                for f in ('f1', 'empty_rejection')} for k in keys}
            s['cells'][f'{fix}/d{d}/{dec}'] = cell
    s['outcomes'] = {}
    for dec in ('global', 'per-relation'):
        mc, cc = s['cells'][f'copies8/d256/{dec}'], s['cells'][f'copies8/d384/{dec}']
        if not mc['complete']:
            o = 'incomplete'
        elif mc['mean_pass'] and mc['seed_passes'] >= 3:
            o = 'repaired'
        elif mc['acquisition_precondition']:
            o = 'single steps only'
        else:
            o = 'not repaired'
        s['outcomes'][dec] = {'main': o, 'control_harmed': bool(cc.get('complete') and cc['seed_passes'] < 3),
                              'control_seed_passes': cc.get('seed_passes')}
    return s


def main():
    t0 = time.perf_counter()
    deadline = time.time() + CAP_SECONDS
    jobs = [(fix, d, role, sd, deadline) for fix, d, role in CASES for sd in SEEDS]
    workers = int(os.environ.get('EV_WORKERS', min(8, len(jobs))))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = pool.map(job, jobs, chunksize=1)
    rows = DUR.roundtrip([o for o, _ in out])
    summary = DUR.roundtrip(summarize(rows))
    rts = {f"{o['fixture']}-d{o['d']}-seed{o['seed']}": r for o, r in out}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cap_seconds': CAP_SECONDS, 'wall_seconds': time.perf_counter() - t0,
          'calibration_seconds_total': sum(r.get('calibration_seconds', 0) for r in rts.values()),
          'evaluation_seconds_total': sum(sum(r.get('evaluation_seconds', {}).values()) for r in rts.values()),
          'tasks': rts, 'load_average_at_end': os.getloadavg(),
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'tuning_cost': 'the contracted calibration only'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps({'status': NAME, 'rows': rows}, sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('validity', summary['validity'])
    for r in rows:
        if 'calibration' in r:
            c = r['calibration']
            print(r['fixture'], r['d'], r['seed'], 'queries', c['queries'], 'dropped', c['dropped_eval_duplicates'],
                  'tau_global', c['tau_global'], 'tau_r', c['tau_per_relation'])
    for k, c in summary['cells'].items():
        if c.get('mean_values'):
            print(k, 'pass', c['mean_pass'], c['seed_passes'], 'acq', c['acquisition_precondition'], 'upward', round(c['upward_f1'], 3),
                  c['failing'], {a: round(c['mean_values'][a], 3) for a in ACQ + ('held2_f1', 'L4_trained-adj_f1', 'set_chain_f1')})
    print('outcomes', summary['outcomes'], 'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
