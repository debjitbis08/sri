"""Pilot 4: docs/memory-interface-v6-pilot4.md. Pilot 3's learned priced gates with a closed-biased start, and a
forced-gate control at 51 rows; probe seed 520, heads only, v5's world.

  learned-c  pilot 3 `learned` with gate logits initialised so P(gate > 0) = P0 = 0.1 (pilot 3: 0.5)
  force13    gates fixed: relation 13 (the parity set pilot 3 opened at 51 rows) open, all others closed; all told rows

Usage: NFI_DEVICE=cuda EV_WORKERS=3 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot4
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import math
import multiprocessing
import os
import resource
import sys
import time

import torch

from experiments import memory_interface_v6_pilot3 as P3

P2, V6, MI, TF, DUR, N = P3.P2, P3.V6, P3.MI, P3.TF, P3.DUR, P3.N
NAME = 'memory-interface-v6-pilot4' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
JOBS = [('learned-c', '0.05'), ('learned-c', '0.8'), ('force13', '0.05')]
P0 = 0.1
A_C = math.log(P0 / (1 - P0)) + P3.BETA * math.log(-P3.GAMMA / P3.ZETA)      # P(gate > 0) = P0 at init
FORCED = 13


def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    if arm == 'learned-c':
        P3.A0 = A_C
        model, log, price = P3.train(R, told, SEED + 1000, True)
    else:
        forced = torch.zeros(R.shape[0], device=MI.DEV)
        forced[FORCED] = 1.
        model, log, price = P3.train(R, told, SEED + 1000, False, forced)
    t1 = time.perf_counter()
    g = model.gv.tolist()
    res = {'untold': P2.family_reads(model, R, ~ev), 'told': P2.family_reads(model, R, told),
           'gate_eval': g, 'open_at_end': [r for r, x in enumerate(g) if x > 0.5],
           'open_families': sorted({V6.FAMILY[r] for r, x in enumerate(g) if x > 0.5}),
           'price_nats': price, 'log': log, 'init_p_open': P0 if arm == 'learned-c' else None}
    rt = {'train_wall_seconds': t1 - t0, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(arm, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, 'open', res['open_at_end'], flush=True)
    return f'{arm}-f{tag}', res, rt


def readings(res):
    ref = lambda name: json.load(open(MI.ROOT / f'reports/memory-interface-v6-{name}.json'))['results']
    p2, p3 = ref('pilot2'), ref('pilot3')
    gx = lambda d, k, f: d.get(k, {}).get('untold', {}).get(f, {}).get('exact')
    parity = [r for r, f in enumerate(V6.FAMILY) if f == 'parity']
    out = {}
    if 'learned-c-f0.05' in res:
        out['closed on perm at 51'] = not any(V6.FAMILY[r] == 'perm' for r in res['learned-c-f0.05']['open_at_end'])
        out['learned-c matches closed-all at 51 (perm maps)'] = (
            gx(res, 'learned-c-f0.05', 'perm/map') >= gx(p3, 'closed-all-f0.05', 'perm/map') - 0.02)
    if 'learned-c-f0.8' in res:
        out['opens parity at 819'] = sum(r in res['learned-c-f0.8']['open_at_end'] for r in parity) >= 4
        out['learned-c approaches routed at 819 (parity maps)'] = (
            gx(res, 'learned-c-f0.8', 'parity/map') >= gx(p2, 'routed-f0.8', 'parity/map') - 0.10
            and gx(res, 'learned-c-f0.8', 'parity/map') >= gx(p3, 'closed-all-f0.8', 'parity/map') + 0.10)
    if 'force13-f0.05' in res:
        out['one open relation harms 51-row perm (shared bases)'] = (
            gx(res, 'force13-f0.05', 'perm/map') <= gx(p3, 'closed-all-f0.05', 'perm/map') - 0.05)
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results) if not MI.SMOKE else {}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
