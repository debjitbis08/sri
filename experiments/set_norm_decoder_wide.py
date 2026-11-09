"""Set operator norm-relative decoder, wider grid v1 (contract: docs/set-operators-norm-decoder-wide-v1.md).

Same checkpoints, calibration stream and selection rule as norm-relative decoder v1; the norm-relative threshold
grid is extended to 0.30-1.50. Control (copies8 d = 384) compared with its original decoder read by read.

  .venv/bin/python -m experiments.set_norm_decoder_wide
  EV_SMOKE=1 .venv/bin/python -m experiments.set_norm_decoder_wide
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

import numpy as np
import torch

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import set_scaling as SS
from experiments import set_norm_decoder as ND

ROOT, nc = X.ROOT, X.nc
SMOKE = ND.SMOKE
NAME = 'set-operators-norm-decoder-wide-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-norm-decoder-wide-v1.md'
REPORT = ROOT / 'reports' / NAME
V1_REPORT = ROOT / ('reports/set-operators-norm-decoder-v1' + ('-smoke' if SMOKE else '') + '.json.gz')
SEEDS = ND.SEEDS
ND.GRID['normwide'] = tuple(round(.30 + .05 * i, 2) for i in range(25))      # 0.30 ... 1.50
ND.TIE['normwide'] = .5
BOUNDS = {'normwide': (0.30, 1.50), 'norm': (0.30, 0.80)}
CONDITIONS = (('count', 256, 'main', ('bias-cal', 'norm-cal', 'normwide-cal', 'normwide-global')),
              ('orig', 384, 'control', ('original', 'norm-cal', 'normwide-cal')))
CAP_SECONDS = 20 * 60


def job(args):
    torch.set_num_threads(1)
    kind, d, role, decs, seed, deadline = args
    t0 = time.perf_counter()
    _, res, _ = DUR.load(ROOT / ND.REC[kind].format(d=d, s=seed))
    ck = res['checkpoint']
    out = {'kind': kind, 'd': d, 'role': role, 'seed': seed, 'sha256_ok': nc.sha256(ROOT / ck['file']) == ck['sha256'],
           'decoders': {}, 'skipped': []}
    if not out['sha256_ok']:
        return out, {}
    fx = SS.get_fixture('copies8')
    m = SS.Model('bank', d, seed, fx)
    m.load_state_dict(torch.load(ROOT / ck['file']))
    m.eval()
    ND.NRM = (m.E.detach() ** 2).sum(1)
    evw = SS.eval_sets(fx, 'windowed')
    keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
    tc = time.perf_counter()
    cal = {mode: ND.calibrate(fx, m, seed, keys, mode) for mode in {dd.split('-')[0] for dd in decs if dd != 'original'}}
    rt = {'calibration_seconds': time.perf_counter() - tc, 'evaluation_seconds': {}}
    out['calibration'] = cal
    for dec in decs:
        if time.time() > deadline:
            out['skipped'].append(dec)
            continue
        te = time.perf_counter()
        if dec == 'original':
            ND.MODE, ND.TAU = 'bias', np.zeros(len(SS.RELS))
        else:
            mode, which = dec.split('-')
            c = cal[mode]
            ND.MODE = mode
            ND.TAU = (np.array([c['tau_per_relation'].get(r, ND.TIE[mode]) for r in SS.RELS]) if which == 'cal'
                      else np.full(len(SS.RELS), c['tau_global']))
        ev = SS.evaluate(m, fx, evw, None)
        with torch.no_grad():
            sib = ND.sibling_exact(fx, m, m.ops())
        acq = ev['acquisition']['windowed']
        sc = ev['set_chains']['windowed']
        out['decoders'][dec] = {
            'tau': dict(zip(SS.RELS, map(float, ND.TAU))), 'gate_values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
            'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
            'per_type_latent_f1': ev['per_type_latent_f1'], 'sibling_pair_exact': sib,
            'by_relation_size': {k: {'f1': v['hop']['f1'], 'empty_rejection': v['hop']['empty_rejection']} for k, v in acq.items()},
            'set_chains_9_16': {k: sc[k].get('latent', {}).get('f1') for k in ND.LARGE_SETS if k in sc}}
        rt['evaluation_seconds'][dec] = time.perf_counter() - te
    ND.MODE, ND.TAU = 'bias', np.zeros(len(SS.RELS))
    rt['wall_seconds'] = time.perf_counter() - t0
    rt['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out, rt


def flags(ref, new):
    f = []
    for k, a in ref['mean_values'].items():
        if k.endswith('empty_rejection'):
            v = new['mean_values'][k]
            if v < ND.COST['empty_floor'] or a - v > ND.COST['empty_drop']:
                f.append(f'{k} {a:.3f} -> {v:.3f}')
    for r in SS.RELS:
        a, v = ref['by_relation_size'][f'{r}/9-16']['f1'], new['by_relation_size'][f'{r}/9-16']['f1']
        if a is not None and v is not None and a - v > ND.COST['large_drop']:
            f.append(f'{r}/9-16 single-hop f1 {a:.3f} -> {v:.3f}')
    for k in ND.LARGE_SETS:
        a, v = ref['set_chains_9_16'][k], new['set_chains_9_16'][k]
        if a is not None and v is not None and a - v > ND.COST['set_large_drop']:
            f.append(f'{k} set-chain f1 {a:.3f} -> {v:.3f}')
    if new['sibling_pair_exact'] < ND.COST['sibling_floor']:
        f.append(f"sibling_pair_exact {new['sibling_pair_exact']:.3f}")
    return f


def boundary_hits(rows, kind, d, dec):
    mode, which = dec.split('-')
    lo, hi = BOUNDS[mode]
    hits = {'top': 0, 'bottom': 0, 'total': 0}
    for r in rows:
        if r['kind'] == kind and r['d'] == d and dec in r['decoders']:
            for t in r['decoders'][dec]['tau'].values() if which == 'cal' else [next(iter(r['decoders'][dec]['tau'].values()))]:
                hits['total'] += 1
                hits['top'] += abs(t - hi) < 1e-9
                hits['bottom'] += abs(t - lo) < 1e-9
    return hits


def summarize(rows):
    s = {'validity': {'sha_ok': all(r['sha256_ok'] for r in rows),
                      'max_dropped_fraction': max(c['dropped_fraction'] for r in rows for c in r.get('calibration', {}).values())},
         'cells': {}}
    v1 = json.load(gzip.open(V1_REPORT))['rows']
    rep = []
    for r in rows:
        if r['kind'] == 'count' and 'norm-cal' in r['decoders']:
            o = next(x for x in v1 if x['kind'] == 'count' and x['seed'] == r['seed'])['decoders']['norm-cal']
            rep.append(o['tau'] == r['decoders']['norm-cal']['tau'] and o['all_pass'] == r['decoders']['norm-cal']['all_pass']
                       and o['gate_values'] == r['decoders']['norm-cal']['gate_values'])
    s['validity']['norm_cal_reproduces_v1'] = bool(rep) and all(rep)
    for kind, d, role, decs in CONDITIONS:
        for dec in decs:
            have = [r for r in rows if r['kind'] == kind and r['d'] == d and dec in r['decoders']]
            name = f'{kind}/d{d}/{dec}'
            s['cells'][name] = ND.cell(have, dec) if have else {'seeds': 0}
            s['cells'][name]['complete'] = len(have) == len(SEEDS)
            if dec != 'original' and dec != 'bias-cal':
                s['cells'][name]['boundary_hits'] = boundary_hits(rows, kind, d, dec)
    if not s['validity']['norm_cal_reproduces_v1']:
        s['outcome'] = 'not read (mechanics: norm-cal does not reproduce v1)'
        return s
    b, w = s['cells']['count/d256/bias-cal'], s['cells']['count/d256/normwide-cal']
    if not (b['complete'] and w['complete']):
        s['outcome'] = 'incomplete'
        return s
    s['interference_flags'] = flags(b, w)
    rep_ok = w['mean_pass'] and w['seed_passes'] >= 3
    s['outcome'] = ('repair without precision cost' if rep_ok and not s['interference_flags'] else
                    'repair with cost' if rep_ok else 'repair lost')
    s['control'] = {}
    o = s['cells']['orig/d384/original']
    for dec in ('norm-cal', 'normwide-cal'):
        c = s['cells'][f'orig/d384/{dec}']
        f = flags(o, c)
        cc = (o['child_child_f1'] or 0) - (c['child_child_f1'] or 0)
        s['control'][dec] = {'seed_passes': c['seed_passes'], 'child_child_drop': cc, 'interference_flags': f,
                             'harmed': c['seed_passes'] < 3 or cc > .05 or bool(f)}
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
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_norm_decoder.py', 'experiments/set_scaling.py',
                                                              'experiments/set_threshold_calibration.py')},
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
        for dec in ('normwide-cal', 'normwide-global'):
            if dec in r['decoders']:
                print(r['kind'], r['d'], r['seed'], dec, {k: v for k, v in r['decoders'][dec]['tau'].items()} if dec.endswith('cal')
                      else next(iter(r['decoders'][dec]['tau'].values())))
    keys = ('single_hop_set_f1', 'edge_f1', 'held2_f1', 'L4_trained-adj_f1', 'set_chain_f1')
    for k, c in summary['cells'].items():
        if c.get('seeds'):
            br = c['by_relation_size']
            print(k, 'pass', c['mean_pass'], c['seed_passes'], 'cc', round(c['child_child_f1'] or 0, 3), 'sib', round(c['sibling_pair_exact'], 3),
                  c['failing'], {a: round(c['mean_values'][a], 3) for a in keys},
                  'sets9-16', [None if v is None else round(v, 3) for v in c['set_chains_9_16'].values()],
                  '9-16 made-in/likes', round(br['made-in/9-16']['f1'], 3), round(br['likes/9-16']['f1'], 3),
                  'boundary', c.get('boundary_hits'))
    print('outcome', summary.get('outcome'), 'flags', summary.get('interference_flags'))
    print('control', summary.get('control'), 'wall', round(rt['wall_seconds']))


if __name__ == '__main__':
    main()
