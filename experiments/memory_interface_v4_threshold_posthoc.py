"""Post hoc on v4's saved fits (docs/memory-interface-small-told-diagnostic.md, review of 2026-11-26): ranking versus
threshold on untold map rows. Per learner: top-1 (argmax is the answer), exact at logit > 0, mean predicted set size,
false positives and false negatives per row, and exact at a single global threshold tau chosen on told map rows
(the tau maximising told exact over a grid), read on untold rows. No training.

Usage: NFI_DEVICE=cpu python -m experiments.memory_interface_v4_threshold_posthoc
"""
import json
import time

import torch

from experiments import durable as DUR
from experiments import memory_interface_v4 as V4

MI, TF, N = V4.MI, V4.TF, V4.N
REPORT = MI.ROOT / 'reports/memory-interface-v4-threshold-posthoc.json'
GRID = torch.linspace(-10, 20, 121)


def scores(tag, seed):
    R, kinds, _, _, _ = MI.world(seed, N)
    train, ev = TF.masks(seed, N, float(tag), R.shape[0])
    st = torch.load(V4.RUNS / 'states' / f'f{tag}-seed{seed}.pt', map_location='cpu')
    heads = MI.Heads(N, R.shape[0], seed + 1000); heads.load_state_dict(st['heads'])
    pred = MI.Predictor(R.shape[0], seed + 2000); pred.load_state_dict(st['pred'])
    maps = [i for i, k in enumerate(kinds) if k == 'map']
    out = {w: {'told': [], 'untold': []} for w in ('heads', 'snap')}
    with torch.no_grad():
        E = heads.E
        for r in maps:
            for name, sel in (('told', train[r]), ('untold', ~ev[r])):
                src = torch.nonzero(sel)[:, 0]
                y = R[r, src]
                out['heads'][name].append((heads.logits(r, src), y))
                out['snap'][name].append((MI.read_memory(pred(torch.full((len(src),), r), E[src]), E), y))
    return {w: {k: (torch.cat([a for a, _ in v]), torch.cat([b for _, b in v])) for k, v in d.items()}
            for w, d in out.items()}


def read(s, y, tau=0.):
    p = s > tau
    return {'exact': float(p.eq(y).all(1).float().mean()), 'top1': float(y.gather(1, s.argmax(1, keepdim=True)).float().mean()),
            'set_size': float(p.sum(1).float().mean()), 'fp_per_row': float((p & ~y).sum(1).float().mean()),
            'fn_per_row': float((~p & y).sum(1).float().mean())}


def main():
    t0 = time.perf_counter()
    res = {}
    for tag in ('0.05', '0.2', '0.8'):
        for seed in V4.SEEDS:
            sc = scores(tag, seed)
            row = {}
            for w, d in sc.items():
                st, yt = d['told']
                tau = float(GRID[torch.stack([(st > t).eq(yt).all(1).float().mean() for t in GRID]).argmax()])
                su, yu = d['untold']
                row[w] = {'at_0': read(su, yu), 'tau_told': tau, 'at_tau': read(su, yu, tau),
                          'oracle_tau_exact': max(float((su > t).eq(yu).all(1).float().mean()) for t in GRID)}
            res[f'f{tag}-seed{seed}'] = row
            print(tag, seed, {w: (round(v['at_0']['top1'], 3), round(v['at_0']['exact'], 3), round(v['at_0']['set_size'], 2),
                                  round(v['at_0']['fn_per_row'], 2), v['tau_told'], round(v['at_tau']['exact'], 3),
                                  round(v['oracle_tau_exact'], 3)) for w, v in row.items()}, flush=True)
    DUR.atomic_write(str(REPORT), json.dumps(DUR.roundtrip({'results': res, 'runtime': {
        'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0, 'device': 'cpu',
        'revision': MI.X.git('rev-parse', 'HEAD')}}), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
