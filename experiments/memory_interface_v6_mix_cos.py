"""Stage B of the nl stability probe: docs/memory-interface-v6-mix-cos.md. Pilot 6's prequential view mixture with
views lin and nl (mix2), trained with cosine decay from update 0 (stage A's fix), with and without responsibility-
weighted view losses. Probe seed 520, heads only, v5's world, 51 and 819 told rows.

  mix2-cos       mix2 exactly as in the amended v6 run, except the lr schedule: cosine from update 0
  mix2-cos-resp  as mix2-cos; view v's loss on relation r is scaled by c_rv = max(w_rv, PHI) / max_v' max(w_rv', PHI)
                 using the current Fixed Share weights (no gradient through c), so the leading view trains at full
                 weight and a losing view at no less than PHI of it; uniform weights give c = 1 (no change)

Same init, stream and batch seeds as the mix run's mix2 (train seed 520 + 1000). Per-view told and untold reads
every 2,000 updates.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_mix_cos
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

from experiments import memory_interface_v6_nl_stability as NS

P5, P6 = NS.P5, NS.P6
P2, V6, MI, TF, DUR, V4, N = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR, P5.V4, P5.N
NAME = 'memory-interface-v6-mix-cos' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
VIEWS = ('lin', 'nl')
ARMS = ('mix2-cos', 'mix2-cos-resp')
FRACS = ('0.05', '0.8')
JOBS = [(a, f) for a in ARMS for f in FRACS]
PHI = 0.1                                                        # responsibility floor, fixed before the run
EVERY = NS.EVERY
assert P5.ETA == 0.1 and P5.ALPHA == 0.01 and P5.STREAM == 0.5 and P5.ROW_NLL is P6.answer_nll


def responsibility(w):
    c = w.clamp(min=PHI)
    return c / c.max(1, keepdim=True).values


def train_mix(R, told, ev, seed, resp):
    """P5.train_mix with cosine from update 0, optional responsibility weighting and per-view checkpoint reads."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed, False).z.to(MI.DEV)
    views = [P5.View(v, z, nr, seed + 100 * j).to(MI.DEV) for j, v in enumerate(VIEWS)]
    named = [(k, p) for m in views for k, p in m.named_parameters()]
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: NS.lr_cos(t, T))
    events = P5.reveal_schedule(told, seed, T)
    avail = torch.zeros_like(told)
    V = len(views)
    w = torch.full((nr, V), 1.0 / V, device=MI.DEV)
    L = torch.zeros(nr, V, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    ev_i, log, gns = 0, [], []
    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs = [m.logits(allr, st) for m in views]
                for r, i in new:
                    nll = torch.stack([P5.ROW_NLL(lg[r, col[i]], R[r, i]) for lg in lgs])
                    L[r] += nll
                    wr = w[r] * torch.exp(-P5.ETA * (nll - nll.min()))
                    wr = wr / wr.sum()
                    w[r] = (1 - P5.ALPHA) * wr + P5.ALPHA / V
                    avail[r, i] = True
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        if bool(avail[:, src].any()):
            c = responsibility(w) if resp else torch.ones_like(w)
            loss = sum((c[:, v] * MI.balanced(m.logits(allr, src), R[:, src], avail[:, src])).mean()
                       for v, m in enumerate(views))
            loss.backward()
            opt.step()
            gns.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in opt.param_groups[0]['params']
                                            + opt.param_groups[1]['params'] if p.grad is not None)).detach()))
        sched.step()
        if (t + 1) % EVERY == 0:
            entry = {'update': t + 1, 'weights': w.tolist(), 'prequential_nll': L.tolist(),
                     'rows_revealed': int(avail.sum()), 'gradnorm_max': max(gns) if gns else 0.,
                     'views': {v: {'told': P2.family_reads(m, R, told), 'untold': P2.family_reads(m, R, ~ev)}
                               for v, m in zip(VIEWS, views)}}
            log.append(entry); gns = []
    for m in views:
        for p in m.parameters():
            p.requires_grad_(False)
    return views, w, L, log


def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log = train_mix(R, told, ev, SEED + 1000, arm.endswith('-resp'))
    t1 = time.perf_counter()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'views_told': {v: P2.family_reads(m, R, told) for v, m in zip(VIEWS, views)},
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'argmax_view': [VIEWS[int(x)] for x in w.argmax(1)], 'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': MI.updates(MI.T_HEADS, N),
          'checkpoint_reads': len(log), 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(arm, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    return f'{arm}-f{tag}', res, rt


def per_arm(res, arm):
    a, b = res.get(f'{arm}-f0.8'), res.get(f'{arm}-f0.05')
    out = {}
    if a:
        out['handles every family at 819'] = all(
            a['told'][f'{fam}/map']['exact'] >= 0.99 and a['untold'][f'{fam}/map']['exact'] >= 0.90
            for fam in V6.FAMILIES)
        out['nl view collapses (told parity maps)'] = NS.collapse(
            [{'update': e['update'], 'told': e['views']['nl']['told']} for e in a['log']])
        out['parity set at 819'] = round(a['untold']['parity/set']['exact'], 3)
    if b:
        pm, ps = b['untold']['perm/map']['exact'], b['untold']['perm/set']['f1']
        out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)'] = pm >= 0.50 and ps >= 0.50
        out['matches lin view at 51 (perm maps)'] = pm >= b['views_untold']['lin']['perm/map']['exact'] - 0.02
        out['no nl weight on perm at 51'] = all(b['argmax_view'][r] != 'nl'
                                               for r, f in enumerate(V6.FAMILY) if f == 'perm')
        out['perm map at 51'] = round(pm, 3)
    if a and b:
        out['general'] = out['handles every family at 819'] and out['perm learns at 51 (maps >= 0.50, set F1 >= 0.50)']
    return out


def readings(res):
    out = {a: per_arm(res, a) for a in ARMS}
    p, q = out['mix2-cos'], out['mix2-cos-resp']
    if 'parity set at 819' in p and 'parity set at 819' in q:
        out['resp improves parity sets at 819 (>= +0.05)'] = q['parity set at 819'] >= p['parity set at 819'] + 0.05
    if 'perm map at 51' in p and 'perm map at 51' in q:
        out['resp costs perm maps at 51 (> 0.02)'] = q['perm map at 51'] < p['perm map at 51'] - 0.02
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out), 'phi': PHI,
          'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))


if __name__ == '__main__':
    main()
