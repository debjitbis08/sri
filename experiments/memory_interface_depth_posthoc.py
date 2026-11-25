"""Post hoc read of the memory interface v1 saved states (no training): map chains to depth 32, with exactness reported
separately for start entities whose true path uses only told rows and for those whose path touches an untold row.
Separates hop mechanics (told paths) from generalization (untold hops). Not part of the frozen contract.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_depth_posthoc
"""
import json
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface as MI

DEPTH = 32
N_CH = 12
ARMS = ('heads-all', 'shortlist-query', 'snap', 'snap-critic')
OUT = MI.ROOT / 'reports' / 'memory-interface-v1-depth-posthoc'


def load(n, seed):
    ck = torch.load(MI.ROOT / 'runs' / 'memory-interface-v1' / 'states' / f'n{n}-seed{seed}.pt')
    heads = MI.Heads(n, MI.N_MAPS + MI.N_SETS, 0)
    heads.load_state_dict(ck['heads'])
    pred = MI.Predictor(MI.N_MAPS + MI.N_SETS, 0)
    pred.load_state_dict(ck['pred'])
    heads, pred = heads.to(MI.DEV), pred.to(MI.DEV)
    for p in list(heads.parameters()) + list(pred.parameters()):
        p.requires_grad_(False)
    return heads, pred


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    out = {}
    for n in MI.NS:
        for seed in MI.SEEDS:
            R, kinds, _, _, told = MI.world(seed, n)
            Rn, toldn = R.numpy(), told.numpy()
            heads, pred = load(n, seed)
            g = np.random.default_rng(seed * 10 + n + 77)
            seqs = [[int(x) for x in g.integers(0, MI.N_MAPS, DEPTH)] for _ in range(N_CH)]
            starts = np.arange(n) if n <= 256 else np.sort(g.choice(n, 256, replace=False))
            rec = {}
            for arm in ARMS:
                by = {'told_path': np.zeros(DEPTH), 'told_n': np.zeros(DEPTH), 'untold_path': np.zeros(DEPTH),
                      'untold_n': np.zeros(DEPTH)}
                with torch.no_grad():
                    for seq in seqs:
                        states = [{int(s)} for s in starts]
                        pos = starts.copy()                      # true entity (maps: one answer)
                        clean = np.ones(len(starts), bool)       # true path used only told rows so far
                        for t, r in enumerate(seq):
                            clean &= toldn[r, pos]
                            pos = Rn[r, pos].argmax(1)
                            members = [(si, m) for si, s in enumerate(states) for m in sorted(s)]
                            ans, _ = MI.hop(arm, heads, pred, r, [m for _, m in members]) if members else ([], None)
                            new = [set() for _ in states]
                            for k, (si, _) in enumerate(members):
                                new[si] |= ans[k]
                            ex = np.array([s == {int(p)} for s, p in zip(new, pos)])
                            by['told_path'][t] += ex[clean].sum(); by['told_n'][t] += clean.sum()
                            by['untold_path'][t] += ex[~clean].sum(); by['untold_n'][t] += (~clean).sum()
                            states = [set(sorted(s)[:MI.STATE_CAP]) for s in new]
                rec[arm] = {'exact_told_path': (by['told_path'] / np.maximum(by['told_n'], 1)).tolist(),
                            'told_path_fraction': (by['told_n'] / (by['told_n'] + by['untold_n'])).tolist(),
                            'exact_untold_path': (by['untold_path'] / np.maximum(by['untold_n'], 1)).tolist()}
            out[f'n{n}-seed{seed}'] = rec
            print(n, seed, {a: round(v['exact_told_path'][-1], 3) for a, v in rec.items()}, flush=True)
    rt = {'scope': 'nondeterministic timing; post hoc read, no training', 'command': ' '.join(sys.argv),
          'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__),
          'device': str(MI.DEV), 'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}
    DUR.atomic_write(f'{OUT}.json', json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{OUT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
