"""Post hoc read of saved memory interface states (no training): single hops on untold and told rows with the heads as
critic over the snap plus r further keys by read score, r in RETRIES. Reports, per r: exact, abstention (empty
answer), precision of non-empty answers, wrong accepted, and head evaluations per member. Not part of a frozen contract.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_budget_posthoc [v1|v2|v3]
"""
import json
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR

VERSION = sys.argv[1] if len(sys.argv) > 1 else 'v1'
if VERSION != 'v1':
    import importlib
    importlib.import_module(f'experiments.memory_interface_{VERSION}')  # installs that version's world and heads
from experiments import memory_interface as MI
from experiments.memory_interface_walk_posthoc import load as _load

RETRIES = (0, 1, 2, 4, 8, 32, 'all')
OUT = MI.ROOT / 'reports' / f'memory-interface-{VERSION}-budget-posthoc'


def main():
    t0 = time.perf_counter()
    import experiments.memory_interface_walk_posthoc as W
    W.VERSION = VERSION
    out = {}
    for n in MI.NS:
        for seed in MI.SEEDS:
            R, kinds, _, _, told = MI.world(seed, n)
            R, told = R.to(MI.DEV), told.to(MI.DEV)
            heads, pred = _load(n, seed)
            E = heads.E
            rec = {}
            with torch.no_grad():
                for kind in ('map', 'set'):
                    idx = [i for i, k in enumerate(kinds) if k == kind]
                    for tl in (True, False):
                        acc = {str(r): dict(rows=0, exact=0, abstain=0, nonempty=0, nonempty_right=0, wrong_acc=0,
                                            evals=0) for r in RETRIES}
                        for r_ in idx:
                            src = torch.nonzero(told[r_] == tl)[:, 0]
                            if len(src) == 0:
                                continue
                            sc = MI.read_memory(pred(torch.full((len(src),), r_, device=MI.DEV), E[src]), E)
                            lg = heads.logits(r_, src) > 0                       # heads over all keys
                            order = sc.argsort(1, descending=True)
                            npos = (sc > 0).sum(1)
                            y = R[r_, src]
                            for rt in RETRIES:
                                if rt == 'all':
                                    cand = torch.ones_like(y)
                                else:
                                    width = (npos + rt).clamp(max=n)
                                    rank = torch.empty_like(order)
                                    rank.scatter_(1, order, torch.arange(n, device=MI.DEV).expand(len(src), n))
                                    cand = rank < width[:, None]
                                ans = cand & lg
                                a = acc[str(rt)]
                                a['rows'] += len(src)
                                a['exact'] += int(ans.eq(y).all(1).sum())
                                empty = ~ans.any(1)
                                a['abstain'] += int(empty.sum())
                                a['nonempty'] += int((~empty).sum())
                                a['nonempty_right'] += int((ans.eq(y).all(1) & ~empty).sum())
                                a['wrong_acc'] += int((ans & ~y).sum())
                                a['evals'] += int(cand.sum())
                        rec[f'{kind}-{"told" if tl else "untold"}'] = {
                            k: {'exact': v['exact'] / max(v['rows'], 1), 'abstain': v['abstain'] / max(v['rows'], 1),
                                'precision_nonempty': v['nonempty_right'] / v['nonempty'] if v['nonempty'] else None,
                                'wrong_accepted_per_row': v['wrong_acc'] / max(v['rows'], 1),
                                'head_evals_per_row': v['evals'] / max(v['rows'], 1)} for k, v in acc.items()}
            out[f'n{n}-seed{seed}'] = rec
            u = rec['map-untold']
            print(n, seed, {k: (round(v['exact'], 3), round(v['abstain'], 3)) for k, v in u.items()}, flush=True)
    rt = {'scope': 'post hoc read, no training', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'script_sha256': MI.nc.sha256(__file__), 'device': str(MI.DEV), 'wall_seconds': time.perf_counter() - t0}
    DUR.atomic_write(f'{OUT}.json', json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{OUT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
