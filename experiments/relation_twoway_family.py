"""Frozen contract: docs/relation-twoway-family-v1.md. Two-way heads on the split code line's withheld-child fixture.

Same fixture, training and reads as experiments/relation_roleheads_family.py (child and near never taught on contexts
4-7); arms `twoway` (16 shared bilinear heads read by each relation in both argument orders) and `linear` (the line's
bank, reference), on fresh seeds.

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.relation_twoway_family   (EV_SMOKE=1 for the smoke run)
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
from experiments import relation_roleheads_family as RF

nc, ROOT, X = RF.nc, RF.ROOT, RF.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-twoway-family-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-twoway-family-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (492,) if SMOKE else (492, 493, 494, 495)
ARMS = ('twoway', 'linear')
H = RF.H
T_TRAIN = 300 if SMOKE else RF.T_TRAIN
torch.set_num_threads(1)


class TwoWay(RF.Model):
    def __init__(self, seed):
        torch.nn.Module.__init__(self)
        self.arm = 'twoway'
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(RF.S_CTX, RF.N1, RF.D) / RF.D ** .5)
        self.B = torch.nn.Parameter(rn(H, RF.D, RF.D) / RF.D ** .5)
        self.hb = torch.nn.Parameter(torch.zeros(H))
        self.code = torch.nn.Parameter(rn(len(RF.REL), 2 * H + 1) / (2 * H + 1) ** .5)

    def score(self, codes, E):
        G = torch.sigmoid(torch.einsum('cje,hde,cid->chij', E, self.B, E) + self.hb[None, :, None, None])
        return (torch.einsum('rh,chij->crij', codes[:, :H], G) + torch.einsum('rh,chji->crij', codes[:, H:2 * H], G)
                + codes[None, :, -1, None, None])


def exchange(c):
    return torch.cat([c[H:2 * H], c[:H], c[-1:]])


def run(job):
    arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    model = TwoWay(seed + 1000) if arm == 'twoway' else RF.Model(arm, seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=RF.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss = RF.loss_fn(model.score(model.code, model.E))
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 8) == 0:
            curve.append([t + 1, float(loss)])
    t1, c1 = time.perf_counter(), time.process_time()
    reads = RF.read(model)
    if arm == 'twoway':
        C = model.code.detach()
        kp, kc = RF.NAMES.index('parent'), RF.NAMES.index('child')
        with torch.no_grad():
            Sw = model.score(exchange(C[kp])[None], model.E).numpy()[:, 0]
        reads['exchanged_parent_as_child'] = {'contexts_0_3': RF.rel_reads(Sw[:RF.GROUP_A], kc, 0.),
                                              'contexts_4_7': RF.rel_reads(Sw[RF.GROUP_A:], kc, 0.)}
        reads['child_code_distance_to_exchanged_parent'] = float((C[kc] - exchange(C[kp])).norm() / C[kc].norm())
    key = f'{arm}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, ck)
    res = {'reads': reads, 'loss_curve': curve,
           'n_params_shared': int(sum(p.numel() for n, p in model.named_parameters() if n not in ('code', 'E'))),
           'n_params_tables': int(model.E.numel()), 'code_dim': int(model.code.shape[1]),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def summarize(results):
    RA, RS = RF.ARMS, RF.SEEDS
    RF.ARMS, RF.SEEDS = ARMS, SEEDS
    try:
        renamed = {k.replace('twoway', 'roleheads'): v for k, v in results.items()}
        for k, v in renamed.items():
            if k.startswith('roleheads'):
                v = dict(v); v['reads'] = dict(v['reads'])
                v['reads']['swapped_parent_as_child'] = v['reads']['exchanged_parent_as_child']
                v['reads']['child_code_distance_to_swapped_parent'] = v['reads']['child_code_distance_to_exchanged_parent']
                renamed[k] = v
        RF.ARMS = ('roleheads', 'linear')
        out = RF.summarize(renamed)
    finally:
        RF.ARMS, RF.SEEDS = RA, RS
    js = json.dumps(out).replace('roleheads', 'twoway').replace('swapped_parent', 'exchanged_parent')
    return json.loads(js)


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {'experiments/relation_roleheads_family.py': nc.sha256(ROOT / 'experiments/relation_roleheads_family.py')},
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
