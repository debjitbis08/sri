"""Stage A of the nl stability probe: docs/memory-interface-v6-nl-stability.md. The mix run's `nl` view trained alone
at 819 told rows (f = 0.8), with told and untold reads every 2,000 updates, to locate its late collapse and separate
the learning-rate schedule from the sense's form. Heads only, v5's world.

Arms (one view each; streamed told rows exactly as in the mix run, same init and batch seeds as the mix `nl` view):
  nl-const      as in the mix run: compound code normalize(normalize(lin) + normalize(enc)), lr constant to 90%
  nl-cos        compound code, cosine decay from update 0 (v4 / v5 / general probe schedule)
  v4-const      plain v4 sense normalize(enc), lr constant to 90%
  v4-cos        plain v4 sense, cosine from update 0
  nl-const-par  reference only (a rule-set restriction): as nl-const, loss only on the parity relations

Seeds 520 (probe) and 544 (read in the mix run; its nl collapsed). Seeds 546-547 are not used.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_nl_stability
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import math
import multiprocessing
import os
import platform
import resource
import sys
import time

import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_pilot6 as P6

P5 = P6.P5
P2, V6, MI, TF, DUR, V4, N = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR, P5.V4, P5.N
NAME = 'memory-interface-v6-nl-stability' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = [int(s) for s in os.environ.get('EV_SEEDS', '520,544').split(',')]
ARMS = ('nl-const', 'nl-cos', 'v4-const', 'v4-cos', 'nl-const-par')
FRAC = '0.8'
JOBS = [(a, s) for s in SEEDS for a in ARMS]
EVERY = 20 if MI.SMOKE else 2000                                 # checkpoint read interval (updates)
NL_INDEX = 1                                                     # nl is view 1 in the mix run (init seed + 100)
assert P5.STREAM == 0.5 and P5.ROW_NLL is P6.answer_nll


class Plain(P5.View):
    """The `nl` view with v4's plain sense: normalize(relu(z e1 + eb1) e2 + eb2); l1, lb are unused."""

    @property
    def E(self):
        return F.normalize(torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2, dim=1)


def lr_cos(t, T):
    return 0.5 * (1 + math.cos(math.pi * t / T))


def norms(m):
    with torch.no_grad():
        E = m.E
        return {'B': float(m.B.norm()), 'kcode': float(m.kcode.norm()), 'kbias_max': float(m.kbias.abs().max()),
                'enc': float(m.e1.norm() * m.e2.norm()), 'E_nearest_cos_median':
                    float((E @ E.T - 2 * torch.eye(E.shape[0], device=E.device)).max(1).values.median())}


def train(arm, R, told, ev, seed):
    nr = R.shape[0]
    z = P2.Routed(nr, seed, False).z.to(MI.DEV)
    cls = Plain if arm.startswith('v4') else P5.View
    m = cls('nl', z, nr, seed + 100 * NL_INDEX).to(MI.DEV)
    named = list(m.named_parameters())
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    f = lr_cos if '-cos' in arm else P2.lr_at
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: f(t, T))
    rel_ok = torch.tensor([fam == 'parity' for fam in V6.FAMILY], device=MI.DEV) if arm.endswith('-par') \
        else torch.ones(nr, dtype=torch.bool, device=MI.DEV)
    events = P5.reveal_schedule(told, seed, T)
    avail = torch.zeros_like(told)
    L = torch.zeros(nr, device=MI.DEV)
    win = torch.zeros(nr, device=MI.DEV)                         # prequential nll in the current window
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    ev_i, log, losses = 0, [], []
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                lg = m.logits(allr, torch.tensor(srcs, device=MI.DEV))
                for r, i in new:
                    nll = P5.ROW_NLL(lg[r, col[i]], R[r, i])
                    L[r] += nll; win[r] += nll
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        a = avail[:, src] & rel_ok[:, None]
        if bool(a.any()):
            per = MI.balanced(m.logits(allr, src), R[:, src], a)
            loss = per[rel_ok].mean()
            loss.backward()
            gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None)))
            opt.step()
            losses.append((float(loss), gn))
        sched.step()
        if (t + 1) % EVERY == 0:
            m.eval()
            entry = {'update': t + 1, 'lr': V4.LR * f(t + 1, T), 'rows_revealed': int(avail.sum()),
                     'told': P2.family_reads(m, R, told), 'untold': P2.family_reads(m, R, ~ev),
                     'prequential_window': win.tolist(), 'norms': norms(m)}
            if losses:
                ls = torch.tensor(losses)
                entry['loss_mean'], entry['loss_max'] = float(ls[:, 0].mean()), float(ls[:, 0].max())
                entry['gradnorm_mean'], entry['gradnorm_max'] = float(ls[:, 1].mean()), float(ls[:, 1].max())
            log.append(entry)
            win.zero_(); losses = []
            m.train()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, L, log


def run(job):
    arm, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(FRAC), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    m, L, log = train(arm, R, told, ev, seed + 1000)
    t1 = time.perf_counter()
    res = {'untold': P2.family_reads(m, R, ~ev), 'told': P2.family_reads(m, R, told), 'prequential_nll': L.tolist(),
           'log': log, 'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': MI.updates(MI.T_HEADS, N),
          'checkpoint_reads': len(log), 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, seed, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    return f'{arm}-s{seed}', res, rt


def collapse(log, split='told', key='parity/map', hi=0.95, lo=0.5):
    """First checkpoint update at which `key` falls below lo after having reached hi; None if it never does."""
    peak = None
    for e in log:
        x = e[split][key]['exact']
        if x >= hi and peak is None:
            peak = e['update']
        if peak is not None and x < lo:
            return {'peak_update': peak, 'collapse_update': e['update']}
    return None


def readings(res):
    seeds = sorted({int(k.split('-s')[1]) for k in res})
    g = lambda a, s: res.get(f'{a}-s{s}')
    out = {'per_fit': {}}
    for k, r in sorted(res.items()):
        out['per_fit'][k] = {'collapse (told parity maps)': collapse(r['log']),
                             'end untold parity map': round(r['untold']['parity/map']['exact'], 3),
                             'end told parity map': round(r['told']['parity/map']['exact'], 3),
                             'end untold parity set': round(r['untold']['parity/set']['exact'], 3),
                             'best checkpoint untold parity map': round(max(e['untold']['parity/map']['exact']
                                                                            for e in r['log']), 3)}
    stable = lambda a, s: g(a, s) is not None and collapse(g(a, s)['log']) is None and \
        g(a, s)['untold']['parity/map']['exact'] >= 0.95 and g(a, s)['told']['parity/map']['exact'] >= 0.99
    if all(g(a, s) for a in ARMS for s in seeds):
        out['nl-const reproduces a collapse'] = any(collapse(g('nl-const', s)['log']) for s in seeds)
        for a in ARMS[1:]:
            out[f'{a} stable on every seed'] = all(stable(a, s) for s in seeds)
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
          'tasks': {k: r for k, _, r in out}, 'seeds': SEEDS}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps({k: v for k, v in rd.items()}, indent=1))


if __name__ == '__main__':
    main()
