"""Set operator norm-relative decoder v1 (contract: docs/set-operators-norm-decoder-v1.md).

Decoder only, on existing checkpoints. Gated reads (single-hop acquisition, final chain outputs) are decided by
score > tau of the final relation, with score either the learned v.x_b + beta (`bias`) or v.x_b / |x_b|^2 (`norm`).
Thresholds are calibrated per checkpoint on new single-step training-distribution queries (threshold calibration
v1's procedure). Intermediate vectors, canonical decoding and the entity-set readout are unchanged.

  .venv/bin/python -m experiments.set_norm_decoder
  EV_SMOKE=1 .venv/bin/python -m experiments.set_norm_decoder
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
from experiments import set_threshold_calibration as C

warnings.filterwarnings('ignore')
ROOT, nc = X.ROOT, X.nc
SMOKE = C.SMOKE
NAME = 'set-operators-norm-decoder-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-norm-decoder-v1.md'
REPORT = ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
REC = {'count': 'runs/set-operators-count-target-v1/done/copies8-bank-count-d{d}-T16000-seed{s}.json.gz',
       'orig': 'runs/set-operators-scaling-v1/done/copies8-bank-std-d{d}-T16000-seed{s}.json.gz'}
CONDITIONS = (('count', 256, 'main', ('bias-cal', 'norm-cal', 'norm-global')),
              ('orig', 256, 'secondary', ('bias-cal', 'norm-cal')),
              ('orig', 384, 'control', ('norm-cal',)))
GRID = {'bias': C.GRID, 'norm': tuple(round(.30 + .05 * i, 2) for i in range(11))}
TIE = {'bias': 0.0, 'norm': 0.5}
CAP_SECONDS = 20 * 60
LARGE_SETS = ('L2/held2/structured/9-16', 'L3/novel-adj/structured/9-16', 'L3/trained-adj/structured/9-16')
COST = {'empty_floor': .95, 'empty_drop': .02, 'large_drop': .05, 'set_large_drop': .03, 'sibling_floor': .95}

MODE = 'bias'                    # scoring rule in force for gated reads (per worker process)
TAU = np.zeros(len(SS.RELS))
NRM = None                       # |x_b|^2 of the current model


def gscore(model, v):
    if MODE == 'bias':
        return model.score(v).numpy()
    return ((v @ model.E.detach().T) / NRM).numpy()


def run_chain_dec(model, M, fx, seq, S, forced=False):
    _, states, inter = C._run_chain(model, M, fx, seq, S, forced)     # the unpatched set_scaling.run_chain
    return gscore(model, states[-1]) - TAU[SS.RELS.index(seq[-1])], states, inter


def acquisition_dec(model, M, fx, evs, strata=tuple(SS.STRATA)):
    acq = {}
    for r in SS.RELS:
        for st in strata:
            Ss = evs[(r,)][st]
            dec = model.score(model.code(Ss)).numpy()                         # canonical decoding: not gated, learned score
            hop = gscore(model, model.code(Ss) @ M[SS.RELS.index(r)].T) - TAU[SS.RELS.index(r)]
            acq[f'{r}/{st}'] = {'decode': SS.summ(dec, Ss), 'hop': SS.summ(hop, SS.image(fx.A[r], Ss)), 'n_sets': len(Ss)}
    return acq


SS.run_chain, SS.acquisition = run_chain_dec, acquisition_dec            # SS.evaluate looks both up at call time


def calibrate(fx, m, seed, eval_keys, mode):
    """Threshold calibration v1's procedure with the scoring rule `mode`; ties go to TIE[mode]."""
    rng = np.random.default_rng([C.CAL_STREAM, seed])
    rs, Ss = [], []
    for _ in range(C.NBATCH):
        r, S = SS.batch(fx, rng)
        rs.append(r)
        Ss.append(S)
    rs, Ss = np.concatenate(rs), np.concatenate(Ss)
    keep = np.array([(SS.RELS[r], S.tobytes()) not in eval_keys for r, S in zip(rs, Ss)])
    dropped = int((~keep).sum())
    rs, Ss = rs[keep], Ss[keep]
    global MODE
    MODE = mode
    curves, allq = {}, {t: [] for t in GRID[mode]}
    with torch.no_grad():
        M = m.ops()
        for i, r in enumerate(SS.RELS):
            sel = rs == i
            if not sel.any():
                continue
            S = Ss[sel]
            Y = np.stack([fx.A[r][np.flatnonzero(s)].any(0) if s.any() else np.zeros(fx.n, bool) for s in S])
            sc = gscore(m, m.code(S) @ M[i].T)
            curves[r] = {}
            for t in GRID[mode]:
                f = C.query_f1(sc > t, Y)
                curves[r][t] = float(f.mean())
                allq[t].append(f)
    best = lambda c: max(c, key=lambda t: (round(c[t], 12), -abs(t - TIE[mode])))
    glob = {t: float(np.concatenate(v).mean()) for t, v in allq.items()}
    return {'queries': int(len(rs)), 'dropped_fraction': dropped / (dropped + len(rs)),
            'tau_per_relation': {r: best(c) for r, c in curves.items()}, 'tau_global': best(glob),
            'curves': {r: {str(t): v for t, v in c.items()} for r, c in curves.items()},
            'global_curve': {str(t): v for t, v in glob.items()}}


def sibling_exact(fx, m, M):
    A = fx.A['child']
    tgt = np.flatnonzero(A.any(0))
    P = np.zeros((len(tgt), fx.n), bool)
    for i, t in enumerate(tgt):
        P[i, np.flatnonzero(A[:, t])] = True
    sc = gscore(m, m.code(P) @ M[SS.RELS.index('child')].T) - TAU[SS.RELS.index('child')]
    Y = np.zeros_like(P)
    Y[np.arange(len(tgt)), tgt] = True
    return float(((sc > 0) == Y).all(1).mean())


def job(args):
    torch.set_num_threads(1)
    global MODE, TAU, NRM
    kind, d, role, decs, seed, deadline = args
    t0 = time.perf_counter()
    _, res, _ = DUR.load(ROOT / REC[kind].format(d=d, s=seed))
    ck = res['checkpoint']
    out = {'kind': kind, 'd': d, 'role': role, 'seed': seed, 'sha256_ok': nc.sha256(ROOT / ck['file']) == ck['sha256'],
           'decoders': {}, 'skipped': []}
    if not out['sha256_ok']:
        return out, {}
    fx = SS.get_fixture('copies8')
    m = SS.Model('bank', d, seed, fx)
    m.load_state_dict(torch.load(ROOT / ck['file']))
    m.eval()
    NRM = (m.E.detach() ** 2).sum(1)
    evw = SS.eval_sets(fx, 'windowed')
    keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
    tc = time.perf_counter()
    cal = {mode: calibrate(fx, m, seed, keys, mode) for mode in {dd.split('-')[0] for dd in decs}}
    rt = {'calibration_seconds': time.perf_counter() - tc, 'evaluation_seconds': {}}
    out['calibration'] = cal
    for dec in decs:
        if time.time() > deadline:
            out['skipped'].append(dec)
            continue
        te = time.perf_counter()
        mode, which = dec.split('-')
        c = cal[mode]
        MODE = mode
        TAU = (np.array([c['tau_per_relation'].get(r, TIE[mode]) for r in SS.RELS]) if which == 'cal'
               else np.full(len(SS.RELS), c['tau_global']))
        ev = SS.evaluate(m, fx, evw, None)
        with torch.no_grad():
            sib = sibling_exact(fx, m, m.ops())
        acq = ev['acquisition']['windowed']
        sc = ev['set_chains']['windowed']
        out['decoders'][dec] = {
            'tau': dict(zip(SS.RELS, map(float, TAU))), 'gate_values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
            'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
            'per_type_latent_f1': ev['per_type_latent_f1'], 'sibling_pair_exact': sib,
            'by_relation_size': {k: {'f1': v['hop']['f1'], 'empty_rejection': v['hop']['empty_rejection']} for k, v in acq.items()},
            'set_chains_9_16': {k: sc[k].get('latent', {}).get('f1') for k in LARGE_SETS if k in sc}}
        rt['evaluation_seconds'][dec] = time.perf_counter() - te
    MODE, TAU = 'bias', np.zeros(len(SS.RELS))
    rt['wall_seconds'] = time.perf_counter() - t0
    rt['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out, rt


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def cell(have, dec):
    ds = [r['decoders'][dec] for r in have]
    mean = {k: float(np.mean([x['gate_values'][k] for x in ds])) for k in ds[0]['gate_values']}
    p = SS.passes(mean)
    held = [t for t in ds[0]['per_type_latent_f1'] if t.count('/') == 1]
    return {'seeds': len(ds), 'mean_values': mean, 'mean_pass': all(p.values()), 'failing': sorted(k for k, ok in p.items() if not ok),
            'seed_passes': sum(x['all_pass'] for x in ds), 'per_seed_failing': [x['failing'] for x in ds],
            'tau_per_seed': [x['tau'] for x in ds],
            'child_child_f1': mean_or_none([x['per_type_latent_f1'].get('child/child') for x in ds]),
            'per_type_2hop_f1': {t: mean_or_none([x['per_type_latent_f1'].get(t) for x in ds]) for t in held},
            'sibling_pair_exact': float(np.mean([x['sibling_pair_exact'] for x in ds])),
            'by_relation_size': {k: {f: mean_or_none([x['by_relation_size'][k][f] for x in ds]) for f in ('f1', 'empty_rejection')}
                                 for k in ds[0]['by_relation_size']},
            'set_chains_9_16': {k: mean_or_none([x['set_chains_9_16'].get(k) for x in ds]) for k in LARGE_SETS}}


def summarize(rows):
    s = {'validity': {'sha_ok': all(r['sha256_ok'] for r in rows),
                      'max_dropped_fraction': max(c['dropped_fraction'] for r in rows for c in r.get('calibration', {}).values())},
         'cells': {}}
    s['validity']['dropped_over_10pct'] = s['validity']['max_dropped_fraction'] > .10
    for kind, d, role, decs in CONDITIONS:
        for dec in decs:
            have = [r for r in rows if r['kind'] == kind and r['d'] == d and dec in r['decoders']]
            name = f'{kind}/d{d}/{dec}'
            s['cells'][name] = cell(have, dec) if have else {'seeds': 0}
            s['cells'][name]['complete'] = len(have) == len(SEEDS)
    b, n = s['cells']['count/d256/bias-cal'], s['cells']['count/d256/norm-cal']
    if not (b['complete'] and n['complete']):
        s['outcome'] = 'incomplete'
        return s
    if n['mean_pass'] and n['seed_passes'] >= 3:
        s['outcome'] = 'repaired'
    elif (n['child_child_f1'] or 0) >= .80 and n['seed_passes'] >= b['seed_passes']:
        s['outcome'] = 'better, not reliable'
    else:
        s['outcome'] = 'not better'
    flags = []
    for k, a in b['mean_values'].items():
        if k.endswith('empty_rejection'):
            v = n['mean_values'][k]
            if v < COST['empty_floor'] or a - v > COST['empty_drop']:
                flags.append(f'{k} {a:.3f} -> {v:.3f}')
    for r in SS.RELS:
        a, v = b['by_relation_size'][f'{r}/9-16']['f1'], n['by_relation_size'][f'{r}/9-16']['f1']
        if a is not None and v is not None and a - v > COST['large_drop']:
            flags.append(f'{r}/9-16 single-hop f1 {a:.3f} -> {v:.3f}')
    for k in LARGE_SETS:
        a, v = b['set_chains_9_16'][k], n['set_chains_9_16'][k]
        if a is not None and v is not None and a - v > COST['set_large_drop']:
            flags.append(f'{k} set-chain f1 {a:.3f} -> {v:.3f}')
    if n['sibling_pair_exact'] < COST['sibling_floor']:
        flags.append(f"sibling_pair_exact {n['sibling_pair_exact']:.3f}")
    s['interference_flags'] = flags
    s['interference_flagged'] = bool(flags)
    ctl = s['cells']['orig/d384/norm-cal']
    s['control_harmed'] = bool(ctl.get('complete') and ctl['seed_passes'] < 3)
    return s


def main():
    t0 = time.perf_counter()
    deadline = time.time() + CAP_SECONDS
    jobs = [(kind, d, role, decs, sd, deadline) for kind, d, role, decs in CONDITIONS for sd in SEEDS]
    workers = int(os.environ.get('EV_WORKERS', min(8, len(jobs))))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = pool.map(job, jobs, chunksize=1)
    rows = DUR.roundtrip([o for o, _ in out])
    summary = DUR.roundtrip(summarize(rows))
    summary['skipped_by_cap'] = [f"{r['kind']} d{r['d']} {r['seed']} {d}" for r in rows for d in r['skipped']]
    rts = {f"{o['kind']}-d{o['d']}-seed{o['seed']}": r for o, r in out}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/set_threshold_calibration.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cap_seconds': CAP_SECONDS, 'wall_seconds': time.perf_counter() - t0,
          'calibration_seconds_total': sum(r.get('calibration_seconds', 0) for r in rts.values()),
          'evaluation_seconds_total': sum(sum(r.get('evaluation_seconds', {}).values()) for r in rts.values()),
          'tasks': rts, 'load_average_at_end': os.getloadavg(),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'tuning_cost': 'the contracted calibration only'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps({'status': NAME, 'rows': rows}, sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('validity', summary['validity'])
    for r in rows:
        for mode, c in r.get('calibration', {}).items():
            print(r['kind'], r['d'], r['seed'], mode, 'tau_r', c['tau_per_relation'], 'global', c['tau_global'])
    keys = ('single_hop_set_f1', 'edge_f1', 'held2_f1', 'L4_trained-adj_f1', 'set_chain_f1', 'single_hop_empty_rejection', 'held2_empty_rejection')
    for k, c in summary['cells'].items():
        if c.get('seeds'):
            print(k, 'pass', c['mean_pass'], c['seed_passes'], 'cc', round(c['child_child_f1'] or 0, 3), 'sib', round(c['sibling_pair_exact'], 3),
                  c['failing'], {a: round(c['mean_values'][a], 3) for a in keys},
                  {a.split('/')[0] + a.split('/')[1]: (None if v is None else round(v, 3)) for a, v in c['set_chains_9_16'].items()})
    print('outcome', summary.get('outcome'), 'flags', summary.get('interference_flags'), 'control_harmed', summary.get('control_harmed'),
          'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
