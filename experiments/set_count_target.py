"""Set operator count-preserving mapping target v1 (contract: docs/set-operators-count-target-v1.md).

copies8, d = 256, 16,000 updates, seeds 450-453: the mapping target becomes the count code sum_b m_b x_b (m_b = number
of members of S reaching b) while the membership target stays boolean. The original (deduplicated-target) fits are
reused from scaling v1. Primary decoder: score > 0; secondary: threshold calibration v1's per-relation procedure.

  .venv/bin/python -m experiments.set_count_target
  EV_SMOKE=1 .venv/bin/python -m experiments.set_count_target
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
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_scaling as SS
from experiments import set_threshold_calibration as C      # patches SS.run_chain / SS.acquisition with C.TAU (0 by default)

warnings.filterwarnings('ignore')
ROOT, nc = X.ROOT, X.nc
SMOKE = SS.SMOKE
NAME = 'set-operators-count-target-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-count-target-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
FIX, D, T = 'copies8', 256, 16000
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
REC = 'runs/set-operators-scaling-v1/done/{}-bank-std-d{}-T16000-seed{}.json.gz'
CAL_REPORT = ROOT / 'reports/set-operators-threshold-calibration-v1.json.gz'
CAP_SECONDS = 30 * 60
CHAINS = (('child',), ('child', 'child'), ('parent',), ('parent', 'parent'))
RULE = {'scale1': .95, 'scale2': .90, 'cc_f1': .80}
COST = {'empty_floor': .95, 'empty_drop': .02, 'sibling_floor': .95, 'large_drop': .05, 'fanout_drop': .02}


@lru_cache(maxsize=None)
def float_adj(fix):
    fx = SS.get_fixture(fix)
    return {r: fx.A[r].astype(np.float32) for r in SS.RELS}


def counts(fx, r, S):
    return S.astype(np.float32) @ float_adj(fx.name)[r]


def loss_on_count(model, fx, rs, Ss, loss_kind):
    """set_scaling.loss_on with the mapping target replaced by the count code; membership target stays boolean."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    Y = np.zeros_like(Ss)
    Yc = np.zeros(Ss.shape, np.float32)
    for r in np.unique(rs):
        m = rs == r
        Yc[m] = counts(fx, SS.RELS[r], Ss[m])
    Y[:] = Yc > 0
    Ms = model.ops().unbind(0)
    v0 = model.code(Ss)
    parts = []
    for r in np.unique(rs):
        m = rs == r
        parts.append(v0[torch.as_tensor(m)] @ Ms[r].T)
    v = torch.cat(parts)
    y = torch.as_tensor(Y, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(model.score(v), y, reduction='none')
    tot = bce.sum() / (len(rs) * fx.n)
    mp = ((v - model.code(Yc).detach()) ** 2).sum(1) / model.d
    return tot + mp.mean(), Y


def key(seed):
    return f'{FIX}-bank-count-d{D}-T{T}-seed{seed}'


def fit_job(args):
    seed, deadline = args
    path = RUNS / 'done' / f'{key(seed)}.json.gz'
    if path.exists():
        try:
            return DUR.load(path)
        except (OSError, ValueError, json.JSONDecodeError, EOFError):
            pass
    if time.time() > deadline:
        return key(seed), None, {'skipped': 'cap reached before start'}
    torch.set_num_threads(1)
    SS.RUNS = RUNS
    SS.loss_on = loss_on_count               # set_scaling.fit looks loss_on up at call time
    k, res, rt = SS.task((FIX, 'bank', 'count', D, T, seed))
    DUR.fsync_path(ROOT / res['checkpoint']['file'])
    o = DUR.roundtrip((k, res, rt))
    path.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
    return o


# ---------------------------------------------------------------- reads

def strength(fx, m, M):
    E = m.E.detach()
    nrm = (E * E).sum(1).numpy()
    out = {}
    for seq in CHAINS:
        st, y = fx.oracle[seq]
        ne = np.flatnonzero(y.any(1))
        S = fx.onehot(st[ne])
        _, states, _ = SS.run_chain(m, M, fx, seq, S)
        v = states[-1]
        c = S.astype(np.float32)
        for r in seq:
            c = c @ float_adj(fx.name)[r]
        proj = (v @ E.T).numpy()
        scale = np.concatenate([proj[i][y[ne][i]] / nrm[y[ne][i]] for i in range(len(ne))])
        tgt = torch.as_tensor(c) @ E
        cos = F.cosine_similarity(v, tgt, dim=1).numpy()
        q = lambda a: [float(np.quantile(a, .25)), float(np.median(a)), float(np.quantile(a, .75))]
        out['/'.join(seq)] = {'scale_q25_med_q75': q(scale), 'direction_cos_q25_med_q75': q(cos), 'starts': int(len(ne))}
    return out


def sibling_exact(fx, m, M):
    A = fx.A['child']
    tgt = np.flatnonzero(A.any(0))
    P = np.zeros((len(tgt), fx.n), bool)
    for i, t in enumerate(tgt):
        P[i, np.flatnonzero(A[:, t])] = True
    sc = m.score(m.code(P) @ M[SS.RELS.index('child')].T).numpy()
    Y = np.zeros_like(P)
    Y[np.arange(len(tgt)), tgt] = True
    return float(((sc > 0) == Y).all(1).mean())


def count_residuals(fx, m, M):
    out = {1: [], 2: []}
    for t in fx.types[2]:
        if 'likes' in t:
            continue
        st, _ = fx.oracle[t]
        S = fx.onehot(st)
        _, states, _ = SS.run_chain(m, M, fx, t, S)
        c = S.astype(np.float32)
        for h, r in enumerate(t):
            c = c @ float_adj(fx.name)[r]
            tg = torch.as_tensor(c) @ m.E.detach()
            nt = tg.norm(dim=1)
            ok = nt > 0
            out[h + 1] += ((states[h][ok] - tg[ok]).norm(dim=1) / nt[ok]).tolist()
    return {h: float(np.median(v)) for h, v in out.items()}


def summarize_eval(ev):
    acq = ev['acquisition']['windowed']
    sc = ev['set_chains']['windowed']
    return {'gate_values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
            'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
            'per_type_latent_f1': ev['per_type_latent_f1'],
            'by_relation_size': {k: {'f1': v['hop']['f1'], 'empty_rejection': v['hop']['empty_rejection']} for k, v in acq.items()},
            'set_chains_9_16': {k: v.get('latent', {}).get('f1') for k, v in sc.items() if k.endswith('/9-16')},
            'residual_boolean': ev['residual']}


def read_job(args):
    torch.set_num_threads(1)
    kind, seed, ckpt, want, deadline = args
    out = {'kind': kind, 'seed': seed, 'sha256_ok': nc.sha256(ROOT / ckpt) == want}
    if not out['sha256_ok'] or time.time() > deadline:
        out['skipped'] = not out['sha256_ok'] and 'hash mismatch' or 'cap'
        return out
    t0 = time.perf_counter()
    fx = SS.get_fixture(FIX)
    m = SS.Model('bank', D, seed, fx)
    m.load_state_dict(torch.load(ROOT / ckpt))
    m.eval()
    evw = SS.eval_sets(fx, 'windowed')
    with torch.no_grad():
        M = m.ops()
        C.TAU = np.zeros(len(SS.RELS))
        out['strength'] = strength(fx, m, M)
        out['sibling_pair_exact'] = sibling_exact(fx, m, M)
        out['count_residual_median'] = count_residuals(fx, m, M)
    out['original'] = summarize_eval(SS.evaluate(m, fx, evw, None))
    t1 = time.perf_counter()
    if kind == 'count':
        keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
        cal = C.calibrate(fx, m, seed, keys)
        C.TAU = np.array([cal['tau_per_relation'].get(r, 0.) for r in SS.RELS])
        ev = SS.evaluate(m, fx, evw, None)
        C.TAU = np.zeros(len(SS.RELS))
        out['calibrated'] = {'tau': cal['tau_per_relation'], 'dropped_fraction': cal['dropped_fraction'],
                             'gate_values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
                             'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
                             'child_child_f1': ev['per_type_latent_f1'].get('child/child')}
    out['seconds'] = {'original_reads': t1 - t0, 'calibrated': time.perf_counter() - t1}
    return out


# ---------------------------------------------------------------- summary

def cell(reads, recs):
    s = {'seeds': len(reads)}
    vals = [r['original']['gate_values'] for r in reads]
    mean = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    p = SS.passes(mean)
    s['gate'] = {'mean_values': mean, 'mean_pass': all(p.values()), 'failing': sorted(k for k, ok in p.items() if not ok),
                 'seed_passes': sum(r['original']['all_pass'] for r in reads),
                 'per_seed_failing': [r['original']['failing'] for r in reads],
                 'still_improving_seeds': sum(bool(x['still_improving']) for x in recs)}
    s['strength'] = {}
    for c in reads[0]['strength']:
        s['strength'][c] = {f: [float(np.mean([r['strength'][c][f][i] for r in reads])) for i in range(3)]
                            for f in ('scale_q25_med_q75', 'direction_cos_q25_med_q75')}
    pt = lambda t: [r['original']['per_type_latent_f1'].get(t) for r in reads]
    held = [t for t in reads[0]['original']['per_type_latent_f1'] if t.count('/') == 1]
    s['per_type_2hop_f1'] = {t: float(np.mean([x for x in pt(t) if x is not None])) for t in held if any(x is not None for x in pt(t))}
    s['child_child_f1'] = s['per_type_2hop_f1'].get('child/child')
    s['sibling_pair_exact'] = float(np.mean([r['sibling_pair_exact'] for r in reads]))
    s['count_residual_median'] = {h: float(np.mean([r['count_residual_median'][h] for r in reads])) for h in ('1', '2')}
    keys = reads[0]['original']['by_relation_size']

    def mean_or_none(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None
    s['by_relation_size'] = {k: {f: mean_or_none([r['original']['by_relation_size'][k][f] for r in reads]) for f in ('f1', 'empty_rejection')}
                             for k in keys}
    s['set_chains_9_16'] = {k: mean_or_none([r['original']['set_chains_9_16'].get(k) for r in reads]) for k in reads[0]['original']['set_chains_9_16']}
    return s


def summarize(reads, orig_recs, count_recs, cal_orig):
    s = {'validity': {'orig_sha_ok': all(r['sha256_ok'] for r in reads if r['kind'] == 'orig')}}
    o = [r for r in reads if r['kind'] == 'orig' and 'original' in r]
    c = [r for r in reads if r['kind'] == 'count' and 'original' in r]
    s['complete'] = len(o) == len(SEEDS) and len(c) == len(SEEDS)
    s['orig'] = cell(o, orig_recs) if o else None
    s['count'] = cell(c, count_recs) if c else None
    if c:
        cv = [r['calibrated'] for r in c]
        mean = {k: float(np.mean([v['gate_values'][k] for v in cv])) for k in cv[0]['gate_values']}
        p = SS.passes(mean)
        s['count_calibrated'] = {'mean_values': mean, 'mean_pass': all(p.values()), 'failing': sorted(k for k, ok in p.items() if not ok),
                                 'seed_passes': sum(v['all_pass'] for v in cv), 'tau_per_seed': [v['tau'] for v in cv],
                                 'child_child_f1': float(np.mean([v['child_child_f1'] for v in cv]))}
    s['orig_calibrated_from_report'] = cal_orig
    if not s['complete']:
        s['outcome'] = 'incomplete'
        return s
    cs, os_ = s['count'], s['orig']
    sc1 = cs['strength']['child']['scale_q25_med_q75'][1]
    sc2 = cs['strength']['child/child']['scale_q25_med_q75'][1]
    if sc1 >= RULE['scale1'] and sc2 >= RULE['scale2']:
        s['outcome'] = ('supports the mapping-conflict explanation' if (cs['child_child_f1'] or 0) >= RULE['cc_f1']
                        else 'another limitation')
    else:
        s['outcome'] = 'shrinkage not removed'
    flags = []
    for k in ('single_hop_empty_rejection', 'edge_empty_rejection', 'held2_empty_rejection') + tuple(
            k for k in cs['gate']['mean_values'] if k.endswith('empty_rejection') and k.startswith('L')):
        a, b = os_['gate']['mean_values'].get(k), cs['gate']['mean_values'].get(k)
        if b is not None and (b < COST['empty_floor'] or (a is not None and a - b > COST['empty_drop'])):
            flags.append(f'{k}: {a} -> {b}')
    if cs['sibling_pair_exact'] < COST['sibling_floor']:
        flags.append(f"sibling_pair_exact {cs['sibling_pair_exact']}")
    for r in SS.RELS:
        a, b = os_['by_relation_size'][f'{r}/9-16']['f1'], cs['by_relation_size'][f'{r}/9-16']['f1']
        if a is not None and b is not None and a - b > COST['large_drop']:
            flags.append(f'{r}/9-16 f1 {a:.3f} -> {b:.3f}')
    for r in ('parent', 'owns', 'made-in'):
        a, b = os_['by_relation_size'][f'{r}/1']['f1'], cs['by_relation_size'][f'{r}/1']['f1']
        if a - b > COST['fanout_drop']:
            flags.append(f'{r}/1 f1 {a:.3f} -> {b:.3f}')
    s['cost_flags'] = sorted(set(flags))
    s['cost_flagged'] = bool(flags)
    s['gate_pass'] = cs['gate']['mean_pass'] and cs['gate']['seed_passes'] >= 3
    return s


def main():
    t0 = time.perf_counter()
    deadline = time.time() + CAP_SECONDS
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(len(SEEDS), maxtasksperchild=1) as pool:
        fits = pool.map(fit_job, [(sd, deadline) for sd in SEEDS], chunksize=1)
    fit_wall = time.perf_counter() - t0
    count_recs = {res['seed']: res for _, res, _ in fits if res is not None}
    skipped = [k for k, res, _ in fits if res is None]
    orig_recs = {}
    for sd in SEEDS:
        _, res, _ = DUR.load(ROOT / REC.format(FIX, D, sd))
        orig_recs[sd] = res
    jobs = [('orig', sd, r['checkpoint']['file'], r['checkpoint']['sha256'], deadline) for sd, r in orig_recs.items()]
    jobs += [('count', sd, r['checkpoint']['file'], r['checkpoint']['sha256'], deadline) for sd, r in count_recs.items()]
    t1 = time.perf_counter()
    with ctx.Pool(min(8, len(jobs)), maxtasksperchild=1) as pool:
        reads = pool.map(read_job, jobs, chunksize=1)
    reads = DUR.roundtrip(sorted(reads, key=lambda r: (r['kind'], r['seed'])))
    reads_wall = time.perf_counter() - t1
    cal_rows = json.load(gzip.open(CAL_REPORT))['rows']
    cal_orig = {str(r['seed']): {'gate_values': r['decoders']['per-relation']['gate_values'], 'all_pass': r['decoders']['per-relation']['all_pass'],
                                 'tau': r['decoders']['per-relation']['tau']}
                for r in cal_rows if r['d'] == D and r['seed'] in SEEDS}
    summary = DUR.roundtrip(summarize(reads, [orig_recs[s] for s in SEEDS],
                                      [count_recs[s] for s in SEEDS if s in count_recs], cal_orig))
    summary['skipped_by_cap'] = skipped + [f"read {r['kind']} {r['seed']}" for r in reads if r.get('skipped')]
    fit_rts = {k: rt for k, res, rt in fits if res is not None}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/set_threshold_calibration.py',
                                                              'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1,
          'cap_seconds': CAP_SECONDS, 'wall_seconds': time.perf_counter() - t0, 'fit_wall_seconds': fit_wall,
          'reads_wall_seconds': reads_wall, 'tasks': fit_rts,
          'reads': [{'kind': r['kind'], 'seed': r['seed'], 'seconds': r.get('seconds')} for r in reads],
          'load_average_at_end': os.getloadavg(),
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'tuning_cost': 'the contracted calibration only'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(DUR.roundtrip(
        {'status': NAME, 'count_fits': {key(s): r for s, r in count_recs.items()}, 'reads': reads}), sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    for kind in ('orig', 'count'):
        x = summary.get(kind)
        if x:
            g = x['gate']
            print(kind, 'gate', g['mean_pass'], g['seed_passes'], g['failing'], 'improving', g['still_improving_seeds'])
            print('   strength', {c: (v['scale_q25_med_q75'][1], v['direction_cos_q25_med_q75'][1]) for c, v in x['strength'].items()})
            print('   child/child', x['child_child_f1'], 'sibling', x['sibling_pair_exact'], 'count residual', x['count_residual_median'])
            print('   held2', {t: round(v, 3) for t, v in x['per_type_2hop_f1'].items() if t in ('child/child', 'near/near', 'child/likes', 'child/parent')})
            print('   values', {k: round(v, 3) for k, v in g['mean_values'].items()})
    print('count calibrated', {k: v for k, v in (summary.get('count_calibrated') or {}).items() if k in ('mean_pass', 'seed_passes', 'failing', 'child_child_f1')})
    print('outcome', summary.get('outcome'), 'cost', summary.get('cost_flags'), 'gate_pass', summary.get('gate_pass'),
          'skipped', summary['skipped_by_cap'], 'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
