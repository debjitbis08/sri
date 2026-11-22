"""Frozen contract: docs/relation-twoway-breadth-v1.md. Two-way heads under breadth: relation breadth v1's worlds
(s = 1, 4) with the `twoway` arm at 36 heads (code 73, about breadth's m = 72), support k = 1, 2, 4, 12.

Usage: EV_WORKERS=8 .venv/bin/python -m experiments.relation_twoway_breadth
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import multiprocessing
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import relation_breadth as RB
from experiments import relation_overlap as RO
from experiments import relation_twoway as TW

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
NAME = 'relation-twoway-breadth-v1'
CONTRACT = ROOT / 'docs/relation-twoway-breadth-v1.md'
RB.RUNS = ROOT / 'runs' / NAME
REPORT = ROOT / 'reports' / NAME
SEEDS = (504, 505, 506, 507)
SCALES = (1, 4)
H36 = 36


class TwoWay36(TW.TwoWay):
    def __init__(self, n_rel, seed):
        torch.nn.Module.__init__(self)
        self.arm = 'twoway'
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(RO.N, RO.D) / RO.D ** .5)
        self.code = torch.nn.Parameter(rn(n_rel, self.code_dim()) / self.code_dim() ** .5)
        self.B = torch.nn.Parameter(rn(H36, RO.D, RO.D) / RO.D ** .5)
        self.hb = torch.nn.Parameter(torch.zeros(H36))

    def code_dim(self):
        return 2 * H36 + 1

    def score(self, codes):
        G = torch.sigmoid(torch.einsum('je,hde,id->hij', self.E, self.B, self.E) + self.hb[:, None, None])
        return (torch.einsum('ch,hij->cij', codes[:, :H36], G) + torch.einsum('ch,hji->cij', codes[:, H36:2 * H36], G)
                + codes[:, -1, None, None])


_Net = RO.Net


def net(arm, m, n_rel, seed):
    return TwoWay36(n_rel, seed) if arm == 'twoway' else _Net(arm, m, n_rel, seed)


def run(job):
    RB.RO.Net = net          # breadth's run builds the model through RO.Net
    try:
        return RB.run(job)
    finally:
        RB.RO.Net = _Net


def summarize(results):
    sv = RB.ARMS, RB.MS, RB.SCALES, RB.SEEDS
    RB.ARMS, RB.MS, RB.SCALES, RB.SEEDS = ('twoway',), (72,), SCALES, SEEDS
    cr = RB.cell_run
    RB.cell_run = lambda a, m, s: True
    try:
        return RB.summarize(results)
    finally:
        RB.ARMS, RB.MS, RB.SCALES, RB.SEEDS = sv
        RB.cell_run = cr


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 8))
    jobs = [('twoway', 72, s, w, sd) for s in sorted(SCALES, reverse=True) for w in RB.WORLDS for sd in SEEDS]
    task = DUR.durable(run, RB.RUNS / 'done', '{0}-m{1}-s{2}-{3}-seed{4}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_breadth.py', 'experiments/relation_overlap.py',
                                                             'experiments/relation_twoway.py')},
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'aggregate_train_cpu_seconds': float(sum(r['train_cpu_seconds'] for r in tasks.values())),
          'aggregate_read_cpu_seconds': float(sum(r['read_cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world from seed, model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
