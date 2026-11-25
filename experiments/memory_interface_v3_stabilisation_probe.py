"""Probe, not a frozen contract: plan in docs/memory-interface-v3-stabilisation-probe.md. Training settings for the v3
heads and predictor at n = 1,024 on probe seed 520, chosen on told rows held out from training (validation), with
v3's untold rows read only for reporting.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v3_stabilisation_probe <variant>
       ... summary            (after all variants)
Heads variants write runs/memory-interface-v3-stabilisation-probe/E-<variant>.pt; predictor variants read
E-h-base.pt (v3 heads settings), so run every h-* variant before any p-* variant.
Writes reports/memory-interface-v3-stabilisation-probe-<variant>.json and ...-summary.json
"""
import json
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface_v3 as V3

MI = V3.MI
SEED, N = 520, 1024
NAME = 'memory-interface-v3-stabilisation-probe'
RUNS = MI.ROOT / 'runs' / NAME
VAL_FRAC, N_EVAL = 0.1, 12
HEADS = {  # lr, weight decay, decay target ('BC' = bilinear forms B and relation codes; 'all'), update multiple, gain
    'h-base':          dict(lr=1e-2, wd=0.0, on='BC', mult=1, gain='learned'),
    'h-lr3e-3':        dict(lr=3e-3, wd=0.0, on='BC', mult=1, gain='learned'),
    'h-wdBC':          dict(lr=1e-2, wd=0.1, on='BC', mult=1, gain='learned'),
    'h-wdBC-lr3e-3':   dict(lr=3e-3, wd=0.1, on='BC', mult=1, gain='learned'),
    'h-wdBC-lr3e-3-g1': dict(lr=3e-3, wd=0.1, on='BC', mult=1, gain='fixed'),
    'h-wdall-lr3e-3':  dict(lr=3e-3, wd=0.1, on='all', mult=1, gain='learned'),
    'h-wdBC-x4':       dict(lr=1e-2, wd=0.1, on='BC', mult=4, gain='learned'),
    'h-wdBC-lr3e-3-x4': dict(lr=3e-3, wd=0.1, on='BC', mult=4, gain='learned'),
}
PRED = {  # lr, weight decay on weight matrices and relation codes (not biases), update multiple
    'p-base':   dict(lr=3e-3, wd=0.0, mult=1),
    'p-wd0.1':  dict(lr=3e-3, wd=0.1, mult=1),
    'p-wd1':    dict(lr=3e-3, wd=1.0, mult=1),
    'p-wd0.1-x4': dict(lr=3e-3, wd=0.1, mult=4),
}


def masks(R_shape, told):
    """train, val, untold masks (n_rel, n). val: 10% of each relation's told rows, drawn with its own generator."""
    g = np.random.default_rng(SEED * 10 + N + 77)
    tl = told.cpu().numpy()
    val = np.zeros_like(tl)
    for r in range(R_shape[0]):
        idx = np.flatnonzero(tl[r])
        val[r, g.choice(idx, int(round(VAL_FRAC * len(idx))), replace=False)] = True
    return torch.tensor(tl & ~val), torch.tensor(val), torch.tensor(~tl)


def evaluate(score_fn, R, kinds, sets):
    """Exact rows (map) and F1 (map, set) per named row set, prediction = score > 0."""
    out = {}
    with torch.no_grad():
        for kind in ('map', 'set'):
            for name in sets:
                out[f'{kind}_exact_{name}'], out[f'{kind}_f1_{name}'] = 0., 0.
            acc = {name: [0., 0., 0., 0., 0.] for name in sets}
            for r in [i for i, k in enumerate(kinds) if k == kind]:
                for lo in range(0, N, 256):
                    src = torch.arange(lo, min(N, lo + 256), device=MI.DEV)
                    pr, y = score_fn(r, src) > 0, R[r, src]
                    ex = pr.eq(y).all(-1)
                    for name, m in sets.items():
                        sel, a = m[r, src], acc[name]
                        a[0] += float(sel.sum()); a[1] += float(ex[sel].sum())
                        a[2] += float((pr & y)[sel].sum()); a[3] += float((pr & ~y)[sel].sum())
                        a[4] += float((~pr & y)[sel].sum())
            for name, (rows, ex, tp, fp, fn) in acc.items():
                out[f'{kind}_exact_{name}'] = ex / max(rows, 1)
                out[f'{kind}_f1_{name}'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return out


def fit_loop(model, groups, lr, T, step_loss, score_fn, R, kinds, sets, seed):
    opt = torch.optim.AdamW(groups, lr=lr)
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
        if (t + 1) % (T // N_EVAL) == 0:
            pnorm = float(sum(p.detach().pow(2).sum() for p in model.parameters()) ** .5)
            curve.append({'update': t + 1, 'loss': float(loss), 'param_norm': pnorm,
                          **evaluate(score_fn, R, kinds, sets)})
            print(t + 1, {k: round(v, 4) for k, v in curve[-1].items()
                          if k in ('loss', 'map_exact_train', 'map_exact_val', 'map_exact_untold')}, flush=True)
    return curve


def run_heads(cfg, R, kinds, sets, train):
    model = MI.Heads(N, R.shape[0], SEED + 1000).to(MI.DEV)
    if cfg['gain'] == 'fixed':
        model.gain.requires_grad_(False)
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    decay = [p for k, p in named if (k in ('B', 'code') if cfg['on'] == 'BC' else True)]
    rest = [p for k, p in named if not any(p is q for q in decay)]
    groups = [{'params': decay, 'weight_decay': cfg['wd']}, {'params': rest, 'weight_decay': 0.0}]
    allr = torch.arange(R.shape[0], device=MI.DEV)
    step_loss = lambda src: MI.balanced(model.logits(allr, src), R[:, src], train[:, src]).mean()
    T = MI.updates(MI.T_HEADS, N) * cfg['mult']
    curve = fit_loop(model, groups, cfg['lr'], T, step_loss, lambda r, src: model.logits(r, src), R, kinds, sets,
                     SEED + 1000)
    return model, curve, T


def run_pred(cfg, E, R, kinds, sets, train):
    pred = MI.Predictor(R.shape[0], SEED + 2000).to(MI.DEV)
    decay = [pred.code, pred.w1, pred.w2, pred.w3]
    rest = [pred.b1, pred.b2, pred.b3]
    groups = [{'params': decay, 'weight_decay': cfg['wd']}, {'params': rest, 'weight_decay': 0.0}]
    nr = R.shape[0]

    def step_loss(src):
        rel = torch.arange(nr, device=MI.DEV).repeat_interleave(len(src))
        s = src.repeat(nr)
        sc = MI.read_memory(pred(rel, E[s]), E).reshape(nr, len(src), N)
        return MI.balanced(sc, R[rel, s].reshape(nr, len(src), N), train[rel, s].reshape(nr, len(src))).mean()

    score = lambda r, src: MI.read_memory(pred(torch.full((len(src),), r, device=MI.DEV), E[src]), E)
    T = MI.updates(MI.T_PRED, N) * cfg['mult']
    curve = fit_loop(pred, groups, cfg['lr'], T, step_loss, score, R, kinds, sets, SEED + 2000)
    return pred, curve, T


def main(variant):
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, told = MI.world(SEED, N)
    train, val, untold = masks(R.shape, told)
    R, train = R.to(MI.DEV), train.to(MI.DEV)
    sets = {'train': train, 'val': val.to(MI.DEV), 'untold': untold.to(MI.DEV)}
    RUNS.mkdir(parents=True, exist_ok=True)
    if variant in HEADS:
        cfg = HEADS[variant]
        model, curve, T = run_heads(cfg, R, kinds, sets, train)
        torch.save(model.E.detach().cpu(), RUNS / f'E-{variant}.pt')
    else:
        cfg = PRED[variant]
        E = torch.load(RUNS / 'E-h-base.pt').to(MI.DEV)
        model, curve, T = run_pred(cfg, E, R, kinds, sets, train)
    best = max(curve, key=lambda x: (x['map_exact_val'], x['set_f1_val'], -x['update']))
    out = {'variant': variant, 'config': cfg, 'updates': T, 'n': N, 'seed': SEED, 'end': curve[-1],
           'best_val_point': best, 'curve': curve,
           'rows_per_relation': {k: int(v[0].sum()) for k, v in sets.items()},
           'runtime': {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
                       'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV),
                       'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
                       'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__)}}
    path = MI.ROOT / 'reports' / f'{NAME}-{variant}.json'
    DUR.atomic_write(str(path), json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())


def summary():
    """Selection rule fixed before the run: per learner, the variant whose end state has the highest validation map
    exact (ties: validation set F1, then fewer updates). Untold rows are reported, never used to choose."""
    rows = {}
    for v in list(HEADS) + list(PRED):
        d = json.load(open(MI.ROOT / 'reports' / f'{NAME}-{v}.json'))
        keys = ('map_exact_train', 'map_exact_val', 'set_f1_val', 'map_exact_untold', 'set_f1_untold')
        rows[v] = {'end': {k: d['end'][k] for k in keys}, 'best_val_point': {k: d['best_val_point'][k] for k in keys},
                   'best_val_update': d['best_val_point']['update'], 'updates': d['updates'],
                   'wall_seconds': d['runtime']['wall_seconds'],
                   'collapses': sum(1 for a, b in zip(d['curve'], d['curve'][1:])
                                    if b['map_exact_train'] < a['map_exact_train'] - 0.2)}
    pick = lambda names: max(names, key=lambda v: (rows[v]['end']['map_exact_val'], rows[v]['end']['set_f1_val'],
                                                   -rows[v]['updates']))
    out = {'rows': rows, 'selected': {'heads': pick(list(HEADS)), 'predictor': pick(list(PRED))},
           'rule': summary.__doc__}
    DUR.atomic_write(str(MI.ROOT / 'reports' / f'{NAME}-summary.json'),
                     json.dumps(out, sort_keys=True, indent=1).encode())
    print(json.dumps(out['selected']), flush=True)


if __name__ == '__main__':
    summary() if sys.argv[1] == 'summary' else main(sys.argv[1])
