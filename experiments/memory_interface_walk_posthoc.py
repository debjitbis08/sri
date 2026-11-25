"""Post hoc read of saved memory interface states (no training): told-row walks to depth 64. At every step each start
entity's next relation is drawn at random among the map relations whose row is told for its true current entity, so
every hop is a told fact. Isolates hop mechanics at depth from generalization. Not part of a frozen contract.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_walk_posthoc [v1|v2|v3]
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

DEPTH = 64
ARMS = ('heads-all', 'snap', 'snap-critic')
OUT = MI.ROOT / 'reports' / f'memory-interface-{VERSION}-walk-posthoc'


def load(n, seed):
    ck = torch.load(MI.ROOT / 'runs' / f'memory-interface-{VERSION}' / 'states' / f'n{n}-seed{seed}.pt')
    heads = MI.Heads(n, MI.N_MAPS + MI.N_SETS, 0)
    heads.load_state_dict(ck['heads'])
    pred = MI.Predictor(MI.N_MAPS + MI.N_SETS, 0)
    pred.load_state_dict(ck['pred'])
    heads, pred = heads.to(MI.DEV), pred.to(MI.DEV)
    for p in list(heads.parameters()) + list(pred.parameters()):
        p.requires_grad_(False)
    return heads, pred


def main():
    t0 = time.perf_counter()
    out = {}
    for n in MI.NS:
        for seed in MI.SEEDS:
            R, _, _, _, told = MI.world(seed, n)
            Rn, toldn = R.numpy(), told.numpy()
            heads, pred = load(n, seed)
            g = np.random.default_rng(seed * 10 + n + 99)
            starts = np.arange(n) if n <= 512 else np.sort(g.choice(n, 512, replace=False))
            rels = [[] for _ in starts]
            pos = starts.copy()
            for t in range(DEPTH):
                for k, p in enumerate(pos):
                    ok = np.flatnonzero(toldn[:MI.N_MAPS, p])
                    r = int(g.choice(ok))
                    rels[k].append(r)
                    pos[k] = Rn[r, p].argmax()
            rec = {}
            with torch.no_grad():
                for arm in ARMS:
                    states = [{int(s)} for s in starts]
                    truth = starts.copy()
                    exact = []
                    for t in range(DEPTH):
                        new = [set() for _ in states]
                        for r in range(MI.N_MAPS):
                            members = [(si, m) for si, s in enumerate(states) if rels[si][t] == r for m in sorted(s)]
                            if not members:
                                continue
                            ans, _ = MI.hop(arm, heads, pred, r, [m for _, m in members])
                            for k, (si, _) in enumerate(members):
                                new[si] |= ans[k]
                        truth = np.array([Rn[rels[k][t], truth[k]].argmax() for k in range(len(starts))])
                        exact.append(float(np.mean([s == {int(y)} for s, y in zip(new, truth)])))
                        states = [set(sorted(s)[:MI.STATE_CAP]) for s in new]
                    rec[arm] = exact
            out[f'n{n}-seed{seed}'] = rec
            print(n, seed, {a: [round(v[i], 3) for i in (7, 31, 63)] for a, v in rec.items()}, flush=True)
    rt = {'scope': 'post hoc read, no training', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'script_sha256': MI.nc.sha256(__file__), 'device': str(MI.DEV), 'wall_seconds': time.perf_counter() - t0}
    DUR.atomic_write(f'{OUT}.json', json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{OUT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
