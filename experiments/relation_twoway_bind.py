"""Frozen contract: docs/relation-twoway-bind-v1.md. Binding a new context to saved two-way and bank states.

For each saved state of two-way heads family v1 (`twoway`, `linear`, seeds 492-495) and of its confirmation
(`twoway`, seeds 500-503): a new table of 86 codes, initialised at random, is fitted alone on the new context's
singleton rows of the five relations other than `child` and `near` (every shared parameter, every relation code and
every other table frozen). `child` and `near` are then read on the new table at threshold 0.

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.relation_twoway_bind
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
from experiments import relation_twoway_family as TF

nc, ROOT, X = RF.nc, RF.ROOT, RF.X
NAME = 'relation-twoway-bind-v1'
CONTRACT = ROOT / 'docs/relation-twoway-bind-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
STATES = ([('relation-twoway-family-v1', a, s) for a in ('twoway', 'linear') for s in (492, 493, 494, 495)]
          + [('relation-twoway-family-confirm-v1', 'twoway', s) for s in (500, 501, 502, 503)])
T_BIND, LR_BIND, BIND_SEED = 3000, 1e-2, 9000
TOLD = torch.tensor([nm not in RF.WITHHELD for nm in RF.NAMES])
torch.set_num_threads(1)


def bind_loss(s):
    y = RF.A.float()
    row = (TOLD[:, None] & RF.DOMAIN).float()[..., None]
    pos, neg = y * row, (1 - y) * row
    lp = (torch.nn.functional.softplus(-s) * pos).sum((1, 2)) / pos.sum((1, 2)).clamp(min=1)
    ln = (torch.nn.functional.softplus(s) * neg).sum((1, 2)) / neg.sum((1, 2)).clamp(min=1)
    return ((lp + ln) / 2)[TOLD].mean()


def run(job):
    study, arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    model = TF.TwoWay(seed + 1000) if arm == 'twoway' else RF.Model(arm, seed + 1000)
    path = ROOT / 'runs' / study / 'states' / f'{arm}-seed{seed}.pt'
    model.load_state_dict(torch.load(path, weights_only=True)['model'])
    for p in model.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(BIND_SEED + seed)
    En = torch.nn.Parameter(torch.randn(1, RF.N1, RF.D, generator=g) / RF.D ** .5 * float(model.E.norm(dim=-1).mean()))
    opt = torch.optim.Adam([En], lr=LR_BIND)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_BIND)
    curve = []
    for t in range(T_BIND):
        opt.zero_grad()
        loss = bind_loss(model.score(model.code, En)[0])
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % (T_BIND // 6) == 0:
            curve.append([t + 1, float(loss)])
    with torch.no_grad():
        S = model.score(model.code, En).numpy()
    reads = {nm: RF.rel_reads(S[:, k], k, 0.) for k, nm in enumerate(RF.NAMES)}
    kp, kc = RF.NAMES.index('parent'), RF.NAMES.index('child')
    dom = RF.DOMAIN[kc].numpy()
    agr = float(np.corrcoef(S[0, kc][np.ix_(dom, dom)].ravel(), S[0, kp].T[np.ix_(dom, dom)].ravel())[0, 1])
    res = {'reads': reads, 'converse_agreement_new': agr, 'loss_curve': curve, 'state': str(path.relative_to(ROOT)),
           'state_sha256': nc.sha256(path)}
    rt = {'cpu_seconds': time.process_time() - c0, 'wall_seconds': time.perf_counter() - t0, 'optimizer_steps': T_BIND,
          'resumed': False, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return f'{study}/{arm}-seed{seed}', res, rt


def summarize(results):
    out = {}
    for arm, studies in (('twoway', ('relation-twoway-family-v1', 'relation-twoway-family-confirm-v1')),
                         ('linear', ('relation-twoway-family-v1',))):
        rs = [r for k, r in sorted(results.items()) if k.split('/')[0] in studies and k.split('/')[1].startswith(arm + '-')]
        col = lambda f: [f(r) for r in rs]
        c = {'told_f1': col(lambda r: float(np.mean([r['reads'][nm]['f1'] for nm in RF.NAMES if nm not in RF.WITHHELD]))),
             'child_f1': col(lambda r: r['reads']['child']['f1']),
             'child_empty_rejection': col(lambda r: r['reads']['child']['empty_rejection']),
             'child_ranked_first': col(lambda r: r['reads']['child']['ranked_first']),
             'near_f1': col(lambda r: r['reads']['near']['f1']),
             'converse_agreement_new': col(lambda r: r['converse_agreement_new'])}
        n = len(rs)
        c['readings'] = {'placed': bool(sum(x >= .98 for x in c['told_f1']) >= .75 * n),
                         'child_answered': bool(sum(x >= .90 for x in c['child_f1']) >= .75 * n),
                         'near_answered': bool(sum(x >= .90 for x in c['near_f1']) >= .75 * n)}
        out[arm] = c
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}--{1}-seed{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, STATES, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'binds': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary), indent=1))


if __name__ == '__main__':
    main()
