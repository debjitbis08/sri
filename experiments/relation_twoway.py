"""Frozen contract: docs/relation-twoway-v1.md. Shared heads read in both argument orders.

Relation overlap v1: shared bilinear heads (`heads`) reach intersections and unions but not converses. Role-heads v1:
putting role-dependent argument maps before the heads reaches converses but makes each relation's features its own,
and intersection and union are lost. `twoway` keeps one set of shared features and lets each relation read them in
both argument orders: score(i, j) = sum_h w_h G_h(i, j) + v_h G_h(j, i) + bias, G_h(i, j) = sigmoid(E_j' B_h E_i + b_h).
Exchanging w and v transposes the relation; no relation is told to be another's converse.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.relation_twoway   (EV_SMOKE=1 for the smoke run)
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
from experiments import relation_overlap as RO

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-twoway-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-twoway-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (488,) if SMOKE else (488, 489, 490, 491)
ARMS = ('twoway', 'heads')
WORLDS = RO.WORLDS
N, D, H = RO.N, RO.D, 24
T_TRAIN = 300 if SMOKE else 4000
torch.set_num_threads(1)


class TwoWay(torch.nn.Module):
    def __init__(self, n_rel, seed):
        super().__init__()
        self.arm = 'twoway'
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(N, D) / D ** .5)
        self.code = torch.nn.Parameter(rn(n_rel, self.code_dim()) / self.code_dim() ** .5)
        self.B = torch.nn.Parameter(rn(H, D, D) / D ** .5)
        self.hb = torch.nn.Parameter(torch.zeros(H))

    def code_dim(self):
        return 2 * H + 1

    def score(self, codes):
        G = torch.sigmoid(torch.einsum('je,hde,id->hij', self.E, self.B, self.E) + self.hb[:, None, None])
        return (torch.einsum('ch,hij->cij', codes[:, :H], G) + torch.einsum('ch,hji->cij', codes[:, H:2 * H], G)
                + codes[:, -1, None, None])

    def shared_params(self):
        return [p for n, p in self.named_parameters() if n != 'code']


def make(arm, n_rel, seed):
    return TwoWay(n_rel, seed) if arm == 'twoway' else RO.Net(arm, 24, n_rel, seed)


def run(job):
    arm, wk, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, targets, support = RO.world(seed, wk)
    model = make(arm, len(names), seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=RO.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss = RO.balanced_loss(model.score(model.code), R).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 6) == 0:
            curve.append([t + 1, float(loss)])
    with torch.no_grad():
        S = model.score(model.code)
        train_f1 = {nm: RO.f1(S[r] > 0, R[r]) for r, nm in enumerate(names)}
    t1, c1 = time.perf_counter(), time.process_time()
    for p in model.shared_params():
        p.requires_grad_(False)
    init_codes = torch.cat([model.code.detach(), torch.zeros(1, model.code_dim())])
    reads = {nm: {'type': ty, **RO.read_target(model, init_codes, rel, support[nm])} for nm, ty, rel in targets}
    extra = {}
    if arm == 'twoway':
        idx = {nm: i for i, nm in enumerate(names)}
        C = model.code.detach()
        sw = lambda c: torch.cat([c[H:2 * H], c[:H], c[-1:]])
        with torch.no_grad():
            # construction check: exchanged code of each base relation read on its transpose
            extra['swap_check_f1'] = {f'B{i}': RO.f1(model.score(sw(C[idx[f'B{i}']])[None])[0] > 0, R[idx[f'B{i}']].T)
                                      for i in range(16)}
            # how close the trained converse codes are to the exchanged base codes (meta only)
            if wk == 'meta':
                extra['trained_converse_distance_to_exchange'] = {
                    f'B{i}': float((C[idx[f'conv(B{i})']] - sw(C[idx[f'B{i}']])).norm() / C[idx[f'conv(B{i})']].norm())
                    for i in range(8)}
    key = f'{arm}-{wk}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'names': names}, ck)
    res = {'train_f1': train_f1, 'train_f1_mean': float(np.mean(list(train_f1.values()))), 'loss_curve': curve,
           'targets': reads, **extra, 'n_params_shared': int(sum(p.numel() for p in model.shared_params())),
           'code_dim': model.code_dim(), 'n_relations': len(names),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'read_wall_seconds': time.perf_counter() - t1, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN,
          'code_fit_steps': len(targets) * (1 + len(RO.KS)) * RO.FIT_STEPS * RO.RESTARTS, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def summarize(results):
    RO_ARMS, RO_MS, RO_SEEDS = RO.ARMS, RO.MS, RO.SEEDS
    RO.ARMS, RO.MS, RO.SEEDS = ARMS, (24,), SEEDS
    try:
        out = RO.summarize({f"{k.split('-', 1)[0]}-m24-{k.split('-', 1)[1]}": v for k, v in results.items()})
    finally:
        RO.ARMS, RO.MS, RO.SEEDS = RO_ARMS, RO_MS, RO_SEEDS
    for arm in ARMS:
        r = out['readings'][f'{arm}-m24']
        for wk in WORLDS:
            r[f'all_three_{wk}'] = bool(r[f'converse_{wk}'] == 'discovered'
                                        and all(r[f'{ty}_{wk}'] in ('discovered', 'partial') for ty in ('and', 'or')))
    out['twoway_swap_check_f1_meta'] = [float(np.mean(list(results[f'twoway-meta-seed{s}']['swap_check_f1'].values())))
                                        for s in SEEDS]
    out['twoway_trained_converse_distance_to_exchange'] = [
        float(np.mean(list(results[f'twoway-meta-seed{s}']['trained_converse_distance_to_exchange'].values()))) for s in SEEDS]
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    jobs = [(a, w, s) for a in ARMS for w in WORLDS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-{1}-seed{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {'experiments/relation_overlap.py': nc.sha256(ROOT / 'experiments/relation_overlap.py')},
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'aggregate_train_cpu_seconds': float(sum(r['train_cpu_seconds'] for r in tasks.values())),
          'aggregate_read_cpu_seconds': float(sum(r['read_cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'code_fit_updates': int(sum(r['code_fit_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world from seed, model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
