"""Pilot 6: docs/memory-interface-v6-pilot6.md. Pilot 5's parallel views and streamed rows with two changes fixed
before the run: (1) each arriving row is scored by an answer likelihood aligned with the read: for each answer j,
-log [exp(l_j) / (exp(l_j) + sum over non-answers exp(l_c))], averaged over the row's answers (for a map, the
softmax probability of its one answer); (2) tempered weights, w <- w * exp(-ETA * nll) with ETA = 0.1 (pilot 5: 1).
Probe seed 520, heads only, v5's world.

Usage: NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot6
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import multiprocessing
import os
import sys
import time

import torch

from experiments import memory_interface_v6_pilot5 as P5

MI, DUR, V6 = P5.MI, P5.DUR, P5.V6
NAME = 'memory-interface-v6-pilot6' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
JOBS = [('mix', '0.05'), ('mix', '0.8')]
ETA = 0.1


def answer_nll(lg, y):
    y = y.bool()
    if not bool(y.any()):
        return lg.new_zeros(())
    neg = torch.logsumexp(lg[~y], 0)
    a = lg[y]
    return -(a - torch.logaddexp(a, neg)).mean()


P5.ETA, P5.ROW_NLL = ETA, answer_nll


def readings(res):
    p3 = json.load(open(MI.ROOT / 'reports/memory-interface-v6-pilot3.json'))['results']
    p5 = json.load(open(MI.ROOT / 'reports/memory-interface-v6-pilot5.json'))['results']
    gx = lambda d, k, f: d.get(k, {}).get('untold', {}).get(f, {}).get('exact')
    out = {}
    if 'mix-f0.05' in res:
        out['mix matches closed-all at 51 (perm maps)'] = gx(res, 'mix-f0.05', 'perm/map') >= gx(p3, 'closed-all-f0.05', 'perm/map') - 0.02
        out['mix within noise of closed-all at 51 (perm maps >= 0.922)'] = gx(res, 'mix-f0.05', 'perm/map') >= min(
            gx(p5, 'closed-rep1-f0.05', 'perm/map'), gx(p5, 'closed-rep2-f0.05', 'perm/map'), gx(p3, 'closed-all-f0.05', 'perm/map'))
        out['no nl weight on perm at 51'] = all(res['mix-f0.05']['argmax_view'][r] != 'nl'
                                               for r, f in enumerate(V6.FAMILY) if f == 'perm')
    if 'mix-f0.8' in res:
        out['mix handles parity at 819'] = gx(res, 'mix-f0.8', 'parity/map') >= 0.90
    if 'mix matches closed-all at 51 (perm maps)' in out and 'mix handles parity at 819' in out:
        out['mix general'] = out['mix matches closed-all at 51 (perm maps)'] and out['mix handles parity at 819']
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    task = DUR.durable(P5.run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results) if not MI.SMOKE else {}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out},
          'eta': ETA, 'alpha': P5.ALPHA}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
