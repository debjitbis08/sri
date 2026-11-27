"""Parity-set diagnostic: docs/memory-interface-v6-parity-sets.md. Stage A's nl view at 819 told rows with cosine from
update 0, trained on all relations (nl-cos, a rerun with diagnostics) or on the parity relations only (nl-cos-par,
reference only: a rule-set restriction). Per parity-set relation it splits the read's misses into threshold misses
(answers ranked above every non-answer, but the fixed threshold at 0 cuts wrongly) and ranking misses.

Seeds 520 and 544, as stage A. The trained state is saved under runs/ for post hoc reads.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_parity_sets
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import multiprocessing
import os
import platform
import resource
import sys
import time

import torch

from experiments import memory_interface_v6_nl_stability as NS

P5 = NS.P5
P2, V6, MI, TF, DUR, N = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR, P5.N
NAME = 'memory-interface-v6-parity-sets' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = (520, 544)
ARMS = ('nl-cos', 'nl-cos-par')
JOBS = [(a, s) for s in SEEDS for a in ARMS]
GRID = torch.arange(-10, 10.001, 0.05)                           # thresholds for the oracle (diagnostic only)


def set_diag(m, R, rows, r):
    """Misses on relation r's rows split by cause; oracle = best single threshold for r chosen on these same rows."""
    with torch.no_grad():
        src = torch.nonzero(rows[r]).flatten()
        lg, y = m.logits(r, src), R[r, src].bool()
        pr = lg > 0
        exact = pr.eq(y).all(-1)
        has = y.any(-1)
        lo = torch.where(y, lg, torch.full_like(lg, float('inf'))).min(-1).values
        hi = torch.where(~y, lg, torch.full_like(lg, -float('inf'))).max(-1).values
        sep = (lo > hi) | ~has
        g = GRID.to(lg.device)
        ex_t = torch.stack([(lg > t).eq(y).all(-1).float().mean() for t in g])
        k = int(ex_t.argmax())
        fp, fn = (pr & ~y).any(-1), (~pr & y).any(-1)
        size = y.sum(-1).float()
        return {'rows': int(src.numel()), 'exact': float(exact.float().mean()), 'separable': float(sep.float().mean()),
                'threshold_misses': float((sep & ~exact).float().mean()),
                'ranking_misses': float((~sep).float().mean()),
                'oracle_threshold': float(g[k]), 'oracle_exact': float(ex_t[k]),
                'rows_with_false_pos': float(fp.float().mean()), 'rows_with_false_neg': float(fn.float().mean()),
                'answer_size_mean': float(size.mean()), 'answer_size_mean_on_misses': float(size[~exact].mean())
                if bool((~exact).any()) else None,
                'margin_median': float((lo - hi)[has].median()) if bool(has.any()) else None}


def run(job):
    arm, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(NS.FRAC), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    m, L, log = NS.train(arm, R, told, ev, seed + 1000)
    t1 = time.perf_counter()
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = RUNS / f'{arm}-s{seed}.pt.tmp'
    torch.save(m.state_dict(), tmp); DUR.fsync_path(tmp); os.replace(tmp, RUNS / f'{arm}-s{seed}.pt')
    sets = [r for r, (f, k) in enumerate(zip(V6.FAMILY, P2.KINDS)) if f == 'parity' and k == 'set']
    res = {'untold': P2.family_reads(m, R, ~ev), 'told': P2.family_reads(m, R, told), 'log': log,
           'parity_sets': {str(r): {'untold': set_diag(m, R, ~ev, r), 'told': set_diag(m, R, told, r)} for r in sets},
           'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': MI.updates(MI.T_HEADS, N),
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, seed, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    return f'{arm}-s{seed}', res, rt


def readings(res):
    out = {}
    mean = lambda d, split, key: sum(v[split][key] for v in d['parity_sets'].values()) / len(d['parity_sets'])
    for k, d in sorted(res.items()):
        out[k] = {'parity set exact (untold)': round(d['untold']['parity/set']['exact'], 3),
                  'parity set exact (told)': round(d['told']['parity/set']['exact'], 3),
                  'separable (untold, mean over relations)': round(mean(d, 'untold', 'separable'), 3),
                  'oracle exact (untold, mean)': round(mean(d, 'untold', 'oracle_exact'), 3)}
    g = lambda a, s: out.get(f'{a}-s{s}')
    if all(g(a, s) for a in ARMS for s in SEEDS):
        out['specialisation helps sets (par >= cos + 0.05 on both seeds)'] = all(
            g('nl-cos-par', s)['parity set exact (untold)'] >= g('nl-cos', s)['parity set exact (untold)'] + 0.05
            for s in SEEDS)
        out['nl-cos misses mostly threshold (separable >= exact + 0.10 on both seeds)'] = all(
            g('nl-cos', s)['separable (untold, mean over relations)'] >= g('nl-cos', s)['parity set exact (untold)'] + 0.10
            for s in SEEDS)
        out['nl-cos fits told sets (>= 0.99 on both seeds)'] = all(
            g('nl-cos', s)['parity set exact (told)'] >= 0.99 for s in SEEDS)
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-s{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
          'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
