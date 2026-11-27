"""Heads-design contract on fresh seeds: docs/memory-interface-v6-heads-contract.md. The expanded set world of the
sets-world probe (v5's 20 relations plus class, ball and order sets; 26 in all) on seeds 546-550, fractions 0.05 and
0.8. Arms, frozen from the probe (experiments/memory_interface_v6_sets_world.py, seed 520):

  base   mix2-cos (views lin and nl, prequential Fixed Share mixture, cosine from update 0) with kb4 heads
  noise  the same with annealed Gaussian branch-score noise (SIG0 = 2.0, cosine to 0 at half of training)

20 fits, heads only. Nothing in the training or the world is changed from the probe; only the seed varies.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_heads_contract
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

from experiments import memory_interface_v6_sets_world as SW

P5, P2, MI, TF, DUR, N, VIEWS = SW.P5, SW.P2, SW.MI, SW.TF, SW.DUR, SW.N, SW.VIEWS
NAME = 'memory-interface-v6-heads-contract' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = (546, 547, 548, 549, 550)
ARMS = ('base', 'noise')
FRACS = ('0.05', '0.8')
JOBS = [(a, f, s) for s in SEEDS for f in FRACS for a in ARMS]
NEW_FAMS = ('class', 'ball', 'order')
MIN_SEEDS = 4                                                    # general on at least 4 of 5 seeds
TOL = 0.02


def run(job):
    arm, tag, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log = SW.train_mix(R, told, ev, seed + 1000, arm)
    t1 = time.perf_counter()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'rel_untold': SW.rel_reads(mix, R, ~ev), 'rel_told': SW.rel_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'views_rel_untold': {v: SW.rel_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'branches': {v: SW.branches(m, told) for v, m in zip(VIEWS, views)},
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'argmax_view': [VIEWS[int(x)] for x in w.argmax(1)], 'family': SW.V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': MI.updates(MI.T_HEADS, N),
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, tag, seed, {k: (round(v['exact'], 3), round(v['f1'], 3)) for k, v in res['untold'].items()},
          flush=True)
    return f'{arm}-f{tag}-s{seed}', res, rt


def per_seed(res, arm, seed):
    """The probe's per-arm readings on one seed, plus `general` = old general and new families learned."""
    sub = {f'{arm}-f{f}': res[f'{arm}-f{f}-s{seed}'] for f in FRACS if f'{arm}-f{f}-s{seed}' in res}
    out = SW.per_arm(sub, arm)
    if len(sub) == 2:
        out['general'] = out['old general'] and all(out['new families learned at 819 (F1 >= 0.90)'].values())
        out['perm set exact at 51'] = round(sub[f'{arm}-f0.05']['untold']['perm/set']['exact'], 3)
    return out


def readings(res):
    out = {a: {str(s): per_seed(res, a, s) for s in SEEDS} for a in ARMS}
    if not all(f'{a}-f{f}-s{s}' in res for a in ARMS for f in FRACS for s in SEEDS):
        return out
    for a in ARMS:
        out[a]['general seeds (of 5)'] = sum(out[a][str(s)]['general'] for s in SEEDS)
        out[a][f'general on >= {MIN_SEEDS} of 5'] = out[a]['general seeds (of 5)'] >= MIN_SEEDS
        out[a]['unions >= 0.95 at 819, total (of 40)'] = sum(out[a][str(s)]['unions >= 0.95 at 819 (of 8)']
                                                             for s in SEEDS)
    ub = [out['base'][str(s)]['unions >= 0.95 at 819 (of 8)'] for s in SEEDS]
    un = [out['noise'][str(s)]['unions >= 0.95 at 819 (of 8)'] for s in SEEDS]
    c = {'base capture occurs (some seed < 8 unions)': min(ub) < 8,
         'noise repairs unions systematically (total > base, and >= base on every seed)':
             sum(un) > sum(ub) and all(n >= b for n, b in zip(un, ub))}
    d51 = [res[f'noise-f0.05-s{s}']['untold']['perm/set']['exact'] - res[f'base-f0.05-s{s}']['untold']['perm/set']['exact']
           for s in SEEDS]
    c['perm set exact at 51, noise - base, per seed'] = [round(x, 3) for x in d51]
    c['noise costs perm sets at 51 systematically (mean < -0.02 and < -0.02 on >= 3 seeds)'] = \
        sum(d51) / len(d51) < -TOL and sum(x < -TOL for x in d51) >= 3
    diffs = {}
    for f in FRACS:
        for k in SW.cells(res[f'base-f{f}-s{SEEDS[0]}']):
            dd = [SW.cells(res[f'noise-f{f}-s{s}'])[k] - SW.cells(res[f'base-f{f}-s{s}'])[k] for s in SEEDS]
            diffs[f'{k} @ {f}'] = round(sum(dd) / len(dd), 3)
    c['mean paired difference per cell, noise - base'] = diffs
    c['noise costs nothing on average (every cell mean difference >= -0.02)'] = all(v >= -TOL for v in diffs.values())
    gb, gn = out['base'][f'general on >= {MIN_SEEDS} of 5'], out['noise'][f'general on >= {MIN_SEEDS} of 5']
    if gn and c['noise repairs unions systematically (total > base, and >= base on every seed)'] and \
            c['noise costs nothing on average (every cell mean difference >= -0.02)']:
        dec = 'noise'
    elif gn and c['noise repairs unions systematically (total > base, and >= base on every seed)']:
        dec = 'trade-off: noise repairs unions at a cost; no automatic choice'
    elif gb:
        dec = 'base'
    elif gn:
        dec = 'noise (base fails general)'
    else:
        dec = 'none confirmed'
    c['heads design carried forward'] = dec
    out['comparisons'] = c
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}-s{2}')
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
          'sig0': SW.SIG0, 'noise_end': SW.NOISE_END, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps({k: v for k, v in rd.items() if k == 'comparisons'}, indent=1))


if __name__ == '__main__':
    main()
