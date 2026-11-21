"""Frozen contract: docs/relation-roleheads-v1.md. One relation structure for converse, intersection and union:
role-dependent linear argument tokens read by shared heads that are symmetric in their two slots.

Relation overlap v1 found that shared bilinear heads (`heads`) represent and discover intersection and union but not
converse, and that role-tagged arguments pooled by sum (`roles`) represent and discover converse but not intersection.
`roleheads` combines the two. A relation's code is (w, a, b, bias): each argument passes through a shared linear token
map set by its role vector (a for the first argument, b for the second); H shared heads score the pair of
tokens with a symmetric bilinear form; the relation combines the squashed heads with weights w. Swapping a and b gives
the transposed scores exactly, and no operation called converse exists. References: `heads` and `linear` rerun on the
new seeds; `roles` and `mlp` are cited from v1 (cost).

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.relation_roleheads   (EV_SMOKE=1 for the smoke run)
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
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import relation_overlap as RO

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-roleheads-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-roleheads-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (480,) if SMOKE else (480, 481, 482, 483)
ARMS = ('roleheads', 'heads', 'linear')
WORLDS = RO.WORLDS
N, D = RO.N, RO.D
H, Q, HT = 24, 8, 48
T_TRAIN = 300 if SMOKE else 4000
TYPES, KS = RO.TYPES, RO.KS
torch.set_num_threads(1)


class RoleHeads(torch.nn.Module):
    """Code = (w in R^H, a in R^Q, b in R^Q, bias). score[c, i, j] = sum_h w_h sigmoid(t(E_i, a)' S_h t(E_j, b) + c_h)
    + bias with the role-dependent linear token t(e, u) = (A_0 + sum_l u_l A_l) e and S_h = B_h + B_h' (symmetric in
    the two slots)."""

    def __init__(self, n_rel, seed):
        super().__init__()
        self.arm = 'roleheads'
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(N, D) / D ** .5)
        self.code = torch.nn.Parameter(rn(n_rel, self.code_dim()) / self.code_dim() ** .5)
        self.A0 = torch.nn.Parameter(torch.eye(D, HT) + rn(D, HT) / D)
        self.A = torch.nn.Parameter(rn(Q, D, HT) / D)
        self.B = torch.nn.Parameter(rn(H, HT, HT) / HT)
        self.hb = torch.nn.Parameter(torch.zeros(H))

    def code_dim(self):
        return H + 2 * Q + 1

    def score(self, codes):
        w, a, b, bias = codes[:, :H], codes[:, H:H + Q], codes[:, H + Q:H + 2 * Q], codes[:, -1]
        Aa = self.A0 + torch.einsum('cq,qdx->cdx', a, self.A)
        Ab = self.A0 + torch.einsum('cq,qdx->cdx', b, self.A)
        ti, tj = torch.einsum('id,cdx->cix', self.E, Aa), torch.einsum('id,cdx->cix', self.E, Ab)
        S = self.B + self.B.transpose(1, 2)
        G = torch.sigmoid(torch.einsum('cix,hxy,cjy->chij', ti, S, tj) + self.hb[None, :, None, None])
        return torch.einsum('ch,chij->cij', w, G) + bias[:, None, None]

    def shared_params(self):
        return [p for n, p in self.named_parameters() if n != 'code']


def make(arm, n_rel, seed):
    return RoleHeads(n_rel, seed) if arm == 'roleheads' else RO.Net(arm, 24, n_rel, seed)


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
    swap = {}
    if arm == 'roleheads':
        # exact check of the construction: the trained code of B_i with a and b swapped, read on conv(B_i)
        idx = {nm: i for i, nm in enumerate(names)}
        for i in range(16):
            c = model.code.detach()[idx[f'B{i}']].clone()
            c[H:H + Q], c[H + Q:H + 2 * Q] = c[H + Q:H + 2 * Q].clone(), c[H:H + Q].clone()
            with torch.no_grad():
                swap[f'B{i}'] = RO.f1(model.score(c[None])[0] > 0, R[idx[f'B{i}']].T)
    key = f'{arm}-{wk}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'names': names}, ck)
    res = {'train_f1': train_f1, 'train_f1_mean': float(np.mean(list(train_f1.values()))), 'loss_curve': curve,
           'targets': reads, 'swap_check_f1': swap,
           'n_params_shared': int(sum(p.numel() for p in model.shared_params())),
           'code_dim': model.code_dim(), 'n_relations': len(names),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'read_wall_seconds': time.perf_counter() - t1, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN,
          'code_fit_steps': len(targets) * (1 + len(KS)) * RO.FIT_STEPS * RO.RESTARTS, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def summarize(results):
    out = {}
    RO_ARMS, RO_MS = RO.ARMS, RO.MS
    RO.ARMS, RO.MS = ARMS, (24,)
    try:
        renamed = {}
        for k, v in results.items():
            arm, rest = k.split('-', 1)
            renamed[f'{arm}-m24-{rest}'] = v
        RO_SEEDS = RO.SEEDS
        RO.SEEDS = SEEDS
        try:
            out = RO.summarize(renamed)
        finally:
            RO.SEEDS = RO_SEEDS
    finally:
        RO.ARMS, RO.MS = RO_ARMS, RO_MS
    sw = [float(np.mean(list(results[f'roleheads-meta-seed{s}']['swap_check_f1'].values()))) for s in SEEDS]
    out['swap_check_f1_meta'] = sw
    for arm in ARMS:
        r = out['readings'][f'{arm}-m24']
        for wk in WORLDS:
            r[f'all_three_{wk}'] = bool(r[f'converse_{wk}'] == 'discovered'
                                        and all(r[f'{ty}_{wk}'] in ('discovered', 'partial') for ty in ('and', 'or')))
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
