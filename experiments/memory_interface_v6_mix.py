"""Memory interface v6, amended 2026-11-27: docs/memory-interface-v6.md (Amendment). Pilot 6's prequential view mixture,
frozen, on fresh seeds; heads only, v5's world.

  mix3  views lin, nl, quad (pilot 6 exactly)
  mix2  views lin, nl (no designed pairwise-product view)

Each view has its own sense and K = 4 soft-OR bilinear heads, trained all the time on the told rows revealed so far.
Told rows are streamed over the first half of training; each arriving row is first scored by every view with the
answer likelihood of pilot 6, then joins training. Per relation, Fixed Share weights (eta 0.1, alpha 0.01) mix the
views' probabilities in the read.

Seeds 543-545 (fresh); 546-547 are held back for the follow-up the readings name. EV_SEEDS overrides (e.g. 546,547).

Usage: NFI_DEVICE=cuda EV_WORKERS=3 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_mix
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import multiprocessing
import os
import resource
import sys
import time

import torch

from experiments import memory_interface_v6_pilot6 as P6

P5 = P6.P5
P2, V6, MI, TF, DUR = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR
NAME = 'memory-interface-v6-mix' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = [int(s) for s in os.environ.get('EV_SEEDS', '543,544,545').split(',')]
ARMS = {'mix3': ('lin', 'nl', 'quad'), 'mix2': ('lin', 'nl')}
FRACS = ('0.05', '0.8')
JOBS = [(a, s, f) for s in SEEDS for a in ARMS for f in FRACS]
assert P5.ETA == 0.1 and P5.ROW_NLL is P6.answer_nll and P5.ALPHA == 0.01 and P5.STREAM == 0.5


def run(job):
    arm, seed, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    P5.VIEWS = ARMS[arm]
    R, P2.KINDS, _, _, _ = MI.world(seed, P5.N)
    told, ev = TF.masks(seed, P5.N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log = P5.train_mix(R, told, seed + 1000)
    t1 = time.perf_counter()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(ARMS[arm], views)},
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'argmax_view': [ARMS[arm][int(x)] for x in w.argmax(1)], 'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, seed, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    return f'{arm}-s{seed}-f{tag}', res, rt


def per_seed(res, arm, seed):
    a, b = res.get(f'{arm}-s{seed}-f0.8'), res.get(f'{arm}-s{seed}-f0.05')
    out = {}
    if a:
        out['handles every family at 819'] = all(
            a['told'][f'{fam}/map']['exact'] >= 0.99 and a['untold'][f'{fam}/map']['exact'] >= 0.90
            for fam in V6.FAMILIES)
        out['parity off lin at 819'] = all(a['argmax_view'][r] != 'lin'
                                           for r, f in enumerate(V6.FAMILY) if f == 'parity')
    if b:
        pm, ps = b['untold']['perm/map']['exact'], b['untold']['perm/set']['f1']
        out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)'] = pm >= 0.50 and ps >= 0.50
        out['matches lin view at 51 (perm maps)'] = pm >= b['views_untold']['lin']['perm/map']['exact'] - 0.02
        out['no nl weight on perm at 51'] = all(b['argmax_view'][r] != 'nl'
                                               for r, f in enumerate(V6.FAMILY) if f == 'perm')
    if a and b:
        out['general'] = out['handles every family at 819'] and out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)']
    return out


def readings(res):
    seeds = sorted({int(k.split('-s')[1].split('-')[0]) for k in res})
    out = {}
    for arm in ARMS:
        ps = {s: per_seed(res, arm, s) for s in seeds}
        g = [ps[s].get('general') for s in seeds]
        n = sum(bool(x) for x in g)
        verdict = None
        if len(seeds) == 3 and None not in g:
            verdict = 'pass' if n == 3 else 'fail' if n == 0 else 'mixed: run seeds 546-547'
        elif len(seeds) == 5 and None not in g:
            verdict = 'pass' if n >= 4 else 'fail'
        mean = lambda k, f, m: sum(res[f'{arm}-s{s}-f{k}']['untold'][f][m] for s in seeds) / len(seeds)
        out[arm] = {'per_seed': ps, 'general seeds': n, 'verdict': verdict}
        if None not in g:
            out[arm]['seed means'] = {f'f{k}': {f: [round(mean(k, f, 'exact'), 3), round(mean(k, f, 'f1'), 3)]
                                                for f in res[f'{arm}-s{seeds[0]}-f{k}']['untold']} for k in FRACS}
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    task = DUR.durable(run, RUNS / 'done', '{0}-s{1}-f{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out},
          'seeds': SEEDS}
    tag = '' if SEEDS == [543, 544, 545] else '-s' + '-'.join(map(str, SEEDS))
    DUR.atomic_write(f'{REPORT}{tag}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                       sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}{tag}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
