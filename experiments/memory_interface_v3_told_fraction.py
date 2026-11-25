"""Frozen contract: docs/memory-interface-v3-told-fraction.md. v3 at n = 1,024 with only a fraction f of each
relation's rows told. The untold evaluation rows are v3's (the first 205 of v3's per-relation permutation); the next
round(f n) rows are told; the rest are neither trained nor scored. Fits only (single-hop reads), no chains. The
f = 0.8 cell is v3 itself and is read from reports/memory-interface-v3.json.

Usage: NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v3_told_fraction
"""
import json
import multiprocessing
import os
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface_v3 as V3

MI = V3.MI
NAME = 'memory-interface-v3-told-fraction'
CONTRACT = MI.ROOT / 'docs/memory-interface-v3-told-fraction.md'
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
N = 1024
SEEDS = (533, 534, 535, 536)
FRACS = ('0.05', '0.2', '0.4')
V3_MATCH = {'0.05': 'n64', '0.2': 'n256', '0.8': 'n1024'}


def masks(seed, n, f, n_rel):
    """(train, evaluate) masks, (n_rel, n) bool: train = told rows; evaluate is False exactly on v3's untold rows."""
    gt = np.random.default_rng(seed * 10 + n + 9)
    n_un, n_told = int(round(MI.UNTOLD * n)), int(round(f * n))
    train, ev = np.zeros((n_rel, n), bool), np.ones((n_rel, n), bool)
    for r in range(n_rel):
        perm = gt.permutation(n)
        ev[r, perm[:n_un]] = False
        train[r, perm[n_un:n_un + n_told]] = True
    return torch.tensor(train), torch.tensor(ev)


def run(job):
    tag, seed = job
    f = float(tag)
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, told_v3 = MI.world(seed, N)
    train, ev = masks(seed, N, f, R.shape[0])
    assert torch.equal(ev, told_v3), 'evaluation rows differ from v3'
    assert torch.equal(masks(seed, N, 0.8, R.shape[0])[0], told_v3), 'f = 0.8 mask differs from v3'
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    heads, hcurve = MI.train_heads(R, train, N, seed + 1000)
    t1, c1 = time.perf_counter(), time.process_time()
    pred, pcurve = MI.train_predictor(heads.E.detach(), R, train, N, seed + 2000)
    t2, c2 = time.perf_counter(), time.process_time()
    on_told = MI.single_hop_fit(heads, pred, R, train, kinds, N)       # 'told' = trained rows
    on_untold = MI.single_hop_fit(heads, pred, R, ev, kinds, N)        # 'untold' = v3's untold rows
    fit = {**{k: v for k, v in on_told.items() if k.endswith('_told')},
           **{k: v for k, v in on_untold.items() if k.endswith('_untold')}}
    key = f'f{tag}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'heads': {k: v.cpu() for k, v in heads.state_dict().items()},
                'pred': {k: v.cpu() for k, v in pred.state_dict().items()}}, ck)
    res = {'fit': fit, 'heads_curve': hcurve, 'pred_curve': pcurve, 'told_rows_per_relation': int(round(f * N)),
           'checkpoint': {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck)}}
    rt = {'heads_cpu_seconds': c1 - c0, 'pred_cpu_seconds': c2 - c1, 'read_cpu_seconds': time.process_time() - c2,
          'heads_wall_seconds': t1 - t0, 'pred_wall_seconds': t2 - t1, 'read_wall_seconds': time.perf_counter() - t2,
          'cpu_seconds': time.process_time() - c0, 'heads_updates': MI.updates(MI.T_HEADS, N),
          'pred_updates': MI.updates(MI.T_PRED, N), 'device': str(MI.DEV),
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    return key, res, rt


def summarize(results):
    v3 = json.load(open(MI.ROOT / 'reports/memory-interface-v3.json'))['results']
    cells = {}
    for tag in FRACS + ('0.8',):
        fits = ([v3[f'n1024-seed{s}']['fit'] for s in SEEDS] if tag == '0.8'
                else [results[f'f{tag}-seed{s}']['fit'] for s in SEEDS])
        fitted = [x for x in fits if x['heads_map_exact_told'] >= 0.99]
        cells[tag] = {
            'source': 'v3 n1024 fits' if tag == '0.8' else NAME,
            'per_seed': {str(s): {k: x[k] for k in ('heads_map_exact_told', 'heads_map_exact_untold',
                                                    'snap_map_exact_told', 'snap_map_exact_untold')}
                         for s, x in zip(SEEDS, fits)},
            'mean': {k: float(np.mean([x[k] for x in fits])) for k in fits[0]},
            'heads_fitted_seeds': len(fitted),
            'heads_map_exact_untold_fitted': float(np.mean([x['heads_map_exact_untold'] for x in fitted])) if fitted else None}
    ref = {m: {k: float(np.mean([v3[f'{m}-seed{s}']['fit'][k] for s in SEEDS]))
               for k in ('heads_map_exact_untold', 'snap_map_exact_untold')} for m in ('n64', 'n256', 'n1024')}
    ref_fitted = float(np.mean([v3[f'n1024-seed{s}']['fit']['heads_map_exact_untold'] for s in (535, 536)]))
    readings = {}
    for who, size_ref in (('snap', ref['n1024']['snap_map_exact_untold']), ('heads', ref_fitted)):
        k = f'{who}_map_exact_untold'
        val = lambda t: (cells[t]['heads_map_exact_untold_fitted'] if who == 'heads' else cells[t]['mean'][k])
        ok = lambda t: val(t) is not None
        ex = all(ok(t) and abs(val(t) - ref[V3_MATCH[t]][k]) <= 0.05 for t in ('0.05', '0.2'))
        sz = all(ok(t) and abs(val(t) - size_ref) <= 0.05 for t in ('0.05', '0.2'))
        readings[f'{"predictor" if who == "snap" else "heads"} follows'] = (
            'examples' if ex and not sz else 'size' if sz and not ex else 'both within 0.05' if ex else 'mixed')
    readings['heads fit'] = {t: sum(x['heads_map_exact_told'] >= 0.99 for x in
                                    ([v3[f'n1024-seed{s}']['fit'] for s in SEEDS] if t == '0.8'
                                     else [results[f'f{t}-seed{s}']['fit'] for s in SEEDS])) >= 3
                             for t in FRACS + ('0.8',)}
    return {'cells': cells, 'v3_reference': ref, 'v3_n1024_heads_fitted_seeds_untold': ref_fitted, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    jobs = [(t, s) for t in FRACS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', 'f{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    agg = lambda f: float(sum(r[f] for r in tasks.values()))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'contract_sha256': MI.nc.sha256(CONTRACT), 'runner_sha256': MI.nc.sha256(__file__),
          'v3_runner_sha256': MI.nc.sha256(V3.__file__), 'python': sys.version, 'torch': torch.__version__,
          'device': str(MI.DEV), 'dtype': 'float32',
          'gpu': torch.cuda.get_device_name(0) if MI.DEV.type == 'cuda' else None, 'workers': workers,
          'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': agg('cpu_seconds'), 'aggregate_heads_cpu_seconds': agg('heads_cpu_seconds'),
          'aggregate_pred_cpu_seconds': agg('pred_cpu_seconds'), 'aggregate_read_cpu_seconds': agg('read_cpu_seconds'),
          'fits': len(tasks), 'tasks': tasks,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'selection': 'none; f = 0.8 reuses v3 fits (cost in reports/memory-interface-v3-runtime.json)',
          'seed_policy': f'seeds {SEEDS}; world seed*10+n, heads seed+1000, predictor seed+2000 (as v3)'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
