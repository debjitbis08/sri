"""Frozen contract: docs/memory-interface-v4.md. v3 at n = 1,024 with the stabilisation probe's selected settings
(heads: AdamW lr 3e-3, weight decay 0.1 on B and relation codes, gain fixed at 1; predictor: AdamW lr 3e-3, weight
decay 0.1 on weight matrices and codes), told-fraction masks f = 0.8 / 0.05 / 0.2, fresh seeds 537-539. Fusion rules
on every fit; v3 chains and summary readings at f = 0.8.

Usage: NFI_DEVICE=cuda EV_WORKERS=3 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v4
       (EV_SMOKE=1: seed 520, 200 updates, reports with -smoke)
"""
import json
import multiprocessing
import os
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface_v3_told_fraction as TF

MI = TF.MI
NAME = 'memory-interface-v4' + ('-smoke' if MI.SMOKE else '')
CONTRACT = MI.ROOT / 'docs/memory-interface-v4.md'
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
N = 1024
SEEDS = (520,) if MI.SMOKE else (537, 538, 539)
FRACS = ('0.8', '0.05', '0.2')                                    # job order: last wave can be cancelled
REF = {'0.05': {'snap': 0.005, 'heads': 0.014}, '0.2': {'snap': 0.14, 'heads': 0.12}}   # told-fraction, v3 settings
LR, WD, TOP = 3e-3, 0.1, 8
FUSE = ('snap', 'heads', 'veto', 'fallback', 'sum', 'either')


def fit(model, decay, rest, T, step_loss, seed):
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD}, {'params': rest, 'weight_decay': 0.0}], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    curve = []
    for t in range(T):
        src = torch.randperm(N, generator=g)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss = step_loss(src)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T // 6) == 0:
            curve.append([t + 1, float(loss.detach())])
    for p in model.parameters():
        p.requires_grad_(False)
    return curve


def train_heads(R, train, seed):
    model = MI.Heads(N, R.shape[0], seed).to(MI.DEV)
    model.gain.requires_grad_(False)                              # gain fixed at 1
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    decay = [p for k, p in named if k in ('B', 'code')]
    rest = [p for k, p in named if k not in ('B', 'code')]
    allr = torch.arange(R.shape[0], device=MI.DEV)
    loss = lambda src: MI.balanced(model.logits(allr, src), R[:, src], train[:, src]).mean()
    return model, fit(model, decay, rest, MI.updates(MI.T_HEADS, N), loss, seed)


def train_predictor(E, R, train, seed):
    pred = MI.Predictor(R.shape[0], seed).to(MI.DEV)
    nr = R.shape[0]

    def loss(src):
        rel = torch.arange(nr, device=MI.DEV).repeat_interleave(len(src))
        s = src.repeat(nr)
        sc = MI.read_memory(pred(rel, E[s]), E).reshape(nr, len(src), N)
        return MI.balanced(sc, R[rel, s].reshape(nr, len(src), N), train[rel, s].reshape(nr, len(src))).mean()
    return pred, fit(pred, [pred.code, pred.w1, pred.w2, pred.w3], [pred.b1, pred.b2, pred.b3],
                     MI.updates(MI.T_PRED, N), loss, seed)


def fusion(heads, pred, R, rows, kinds):
    """v3 post hoc fusion rules (memory_interface_arbiter_posthoc) on the rows selected by `rows` (n_rel, n)."""
    E = heads.E
    out = {}
    with torch.no_grad():
        for kind in ('map', 'set'):
            acc = {a: [0, 0, 0, 0, 0] for a in FUSE}                     # rows, exact, tp, fp, fn
            for r in [i for i, k in enumerate(kinds) if k == kind]:
                src = torch.nonzero(rows[r])[:, 0]
                if len(src) == 0:
                    continue
                y = R[r, src]
                sc = MI.read_memory(pred(torch.full((len(src),), r, device=MI.DEV), E[src]), E)
                lg = torch.cat([heads.logits(r, src[lo:lo + 128]) for lo in range(0, len(src), 128)])
                snap, hd = sc > 0, lg > 0
                top = torch.zeros_like(snap)
                top.scatter_(1, sc.topk(min(TOP, N), 1).indices, True)
                veto = snap & hd
                m = {'snap': snap, 'heads': hd, 'veto': veto,
                     'fallback': torch.where(veto.any(1, keepdim=True), veto, top & hd), 'sum': top & (sc + lg > 0)}
                ex = {a: v.eq(y).all(1) for a, v in m.items()}
                ex['either'] = ex['snap'] | ex['heads']
                m['either'] = torch.where(ex['snap'][:, None], snap, hd)
                for a in FUSE:
                    d = acc[a]
                    d[0] += len(src); d[1] += int(ex[a].sum()); d[2] += int((m[a] & y).sum())
                    d[3] += int((m[a] & ~y).sum()); d[4] += int((~m[a] & y).sum())
            for a, (n_, e, tp, fp, fn) in acc.items():
                out[f'{a}_{kind}_exact'] = e / max(n_, 1)
                out[f'{a}_{kind}_f1'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return out


def run(job):
    tag, seed = job
    f = float(tag)
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains, starts, told_world = MI.world(seed, N)
    train, ev = TF.masks(seed, N, f, R.shape[0])
    assert torch.equal(ev, told_world), 'evaluation rows differ from the world told mask'
    if tag == '0.8':
        assert torch.equal(train, told_world)
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    heads, hcurve = train_heads(R, train, seed + 1000)
    t1, c1 = time.perf_counter(), time.process_time()
    pred, pcurve = train_predictor(heads.E.detach(), R, train, seed + 2000)
    t2, c2 = time.perf_counter(), time.process_time()
    a = MI.single_hop_fit(heads, pred, R, train, kinds, N)
    b = MI.single_hop_fit(heads, pred, R, ev, kinds, N)
    res = {'fit': {**{k: v for k, v in a.items() if k.endswith('_told')},
                   **{k: v for k, v in b.items() if k.endswith('_untold')}},
           'fusion_untold': fusion(heads, pred, R, ~ev, kinds), 'fusion_told': fusion(heads, pred, R, train, kinds),
           'heads_curve': hcurve, 'pred_curve': pcurve, 'told_rows_per_relation': int(round(f * N)),
           'gain': float(heads.gain)}
    with torch.no_grad():
        C = torch.nn.functional.normalize(heads.E, dim=1)
        res['E_nearest_cos_median'] = float((C @ C.T - 2 * torch.eye(N, device=MI.DEV)).max(1).values.median())
    if tag == '0.8':
        with torch.no_grad():
            Rn, toldn = R.cpu().numpy(), told_world.numpy()
            res['chains'] = {arm: {kind: [MI.run_chain(arm, heads, pred, Rn, toldn, seq, st)
                                          for seq, st in zip(chains[kind], starts[kind])]
                                   for kind in ('map', 'set')} for arm in MI.ARMS}
    key = f'f{tag}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'heads': {k: v.cpu() for k, v in heads.state_dict().items()},
                'pred': {k: v.cpu() for k, v in pred.state_dict().items()}}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck)}
    rt = {'heads_cpu_seconds': c1 - c0, 'pred_cpu_seconds': c2 - c1, 'read_cpu_seconds': time.process_time() - c2,
          'heads_wall_seconds': t1 - t0, 'pred_wall_seconds': t2 - t1, 'read_wall_seconds': time.perf_counter() - t2,
          'cpu_seconds': time.process_time() - c0, 'heads_updates': MI.updates(MI.T_HEADS, N),
          'pred_updates': MI.updates(MI.T_PRED, N), 'device': str(MI.DEV),
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(key, {k: round(v, 3) for k, v in res['fit'].items() if 'map_exact' in k}, flush=True)
    return key, res, rt


def summarize(results):
    fm = lambda v: float(np.mean(v))
    two = lambda xs: sum(bool(x) for x in xs) >= min(2, len(xs))
    cells, rd = {}, {}
    for tag in FRACS:
        keys = [f'f{tag}-seed{s}' for s in SEEDS if f'f{tag}-seed{s}' in results]
        if not keys:
            continue
        fits = [results[k]['fit'] for k in keys]
        fu = [results[k]['fusion_untold'] for k in keys]
        cells[tag] = {'seeds': keys, 'fit': {k: [x[k] for x in fits] for k in fits[0]},
                      'fusion_untold': {k: [x[k] for x in fu] for k in fu[0]},
                      'fusion_told': {k: [results[q]['fusion_told'][k] for q in keys] for k in fu[0]}}
        if tag == '0.8':
            for who, name in (('heads', 'heads confirm'), ('snap', 'predictor confirm')):
                rd[name] = two([x[f'{who}_map_exact_told'] >= 0.99 and x[f'{who}_map_exact_untold'] >= 0.90
                                for x in fits])
            rd['sum beats both'] = two([x['sum_map_exact'] >= max(x['snap_map_exact'], x['heads_map_exact']) + 0.02
                                        for x in fu])
            rd['veto costs'] = two([x['veto_map_exact'] < x['snap_map_exact'] - 0.02 for x in fu])
            old_ns, old_seeds = MI.NS, MI.SEEDS
            MI.NS, MI.SEEDS = (N,), tuple(int(k.split('seed')[1]) for k in keys)
            v3 = MI.summarize({f'n{N}-seed{k.split("seed")[1]}': results[k] for k in keys})
            MI.NS, MI.SEEDS = old_ns, old_seeds
            cells[tag]['v3_summary_cells'] = v3['cells'][f'n{N}']
            rd['v3 readings at f = 0.8'] = v3['readings'][f'n{N}']
        else:
            for who in ('snap', 'heads'):
                told, un = fm([x[f'{who}_map_exact_told'] for x in fits]), fm([x[f'{who}_map_exact_untold'] for x in fits])
                label = ('learns' if un >= 0.5 else 'memorises' if told >= 0.99 and un <= 0.10 else 'partial')
                rd[f'{"predictor" if who == "snap" else "heads"} f = {tag}'] = {
                    'reading': label, 'told': told, 'untold': un, 'v3_settings_untold': REF[tag][who],
                    'tuning helps': bool(un >= REF[tag][who] + 0.10)}
        rd[f'untold map exact means f = {tag}'] = {k: fm(v) for k, v in cells[tag]['fusion_untold'].items()
                                                   if k.endswith('map_exact')}
    return {'cells': cells, 'readings': rd}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    jobs = [(t, s) for t in FRACS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', 'f{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    agg = lambda f: float(sum(r[f] for r in tasks.values()))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'contract_sha256': MI.nc.sha256(CONTRACT), 'runner_sha256': MI.nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': str(MI.DEV), 'dtype': 'float32',
          'gpu': torch.cuda.get_device_name(0) if MI.DEV.type == 'cuda' else None, 'workers': workers,
          'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': agg('cpu_seconds'), 'aggregate_heads_cpu_seconds': agg('heads_cpu_seconds'),
          'aggregate_pred_cpu_seconds': agg('pred_cpu_seconds'), 'aggregate_read_cpu_seconds': agg('read_cpu_seconds'),
          'fits': len(tasks), 'tasks': tasks,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'selection': 'none here; settings from the stabilisation probe (cost in its reports)',
          'seed_policy': f'seeds {SEEDS}; world seed*10+n, heads seed+1000, predictor seed+2000 (as v3)'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
