"""Post hoc read of saved memory interface states (no training): how the proposer (predictor query snapped by memory)
and the critic (two-way heads) complement each other on single hops, and fixed arbitration rules that use both.
Not part of a frozen contract; added after v3's main run showed the critic helping at n = 64 and hurting at n >= 256.

Per relation kind and told/untold rows:
  snap       memory keys with read score > 0 (no head evaluations)
  heads      heads over every key, logit > 0 (n evaluations)
  veto       snap members the heads accept (v1's snap-critic without retries)
  fallback   veto; if it leaves nothing, the heads' accepted keys among the read's top 8
  sum        among the read's top 8, keys whose read score + head logit > 0 (no tuned weight)
  either     oracle: row exact if snap or heads is exact (upper bound for any arbiter of the two)
plus, on map rows, the joint table of snap-right / heads-right.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_arbiter_posthoc v3
"""
import importlib
import json
import sys
import time

import torch

from experiments import durable as DUR

VERSION = sys.argv[1] if len(sys.argv) > 1 else 'v3'
if VERSION != 'v1':
    importlib.import_module(f'experiments.memory_interface_{VERSION}')
from experiments import memory_interface as MI
import experiments.memory_interface_walk_posthoc as W

W.VERSION = VERSION
TOP = 8
ARMS = ('snap', 'heads', 'veto', 'fallback', 'sum', 'either')
OUT = MI.ROOT / 'reports' / f'memory-interface-{VERSION}-arbiter-posthoc'


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    out = {}
    for n in MI.NS:
        for seed in MI.SEEDS:
            R, kinds, _, _, told = MI.world(seed, n)
            R, told = R.to(MI.DEV), told.to(MI.DEV)
            heads, pred = W.load(n, seed)
            E = heads.E
            rec = {}
            with torch.no_grad():
                for kind in ('map', 'set'):
                    idx = [i for i, k in enumerate(kinds) if k == kind]
                    for tl in (True, False):
                        acc = {a: dict(rows=0, exact=0, tp=0, fp=0, fn=0, evals=0) for a in ARMS}
                        joint = dict(both=0, snap_only=0, heads_only=0, neither=0)
                        for r in idx:
                            src = torch.nonzero(told[r] == tl)[:, 0]
                            if len(src) == 0:
                                continue
                            y = R[r, src]
                            sc = MI.read_memory(pred(torch.full((len(src),), r, device=MI.DEV), E[src]), E)
                            lg = heads.logits(r, src)
                            snap, hd = sc > 0, lg > 0
                            top = torch.zeros_like(snap)
                            top.scatter_(1, sc.topk(min(TOP, n), 1).indices, True)
                            veto = snap & hd
                            fb = torch.where(veto.any(1, keepdim=True), veto, top & hd)
                            sm = top & (sc + lg > 0)
                            ex = {a: m.eq(y).all(1) for a, m in
                                  (('snap', snap), ('heads', hd), ('veto', veto), ('fallback', fb), ('sum', sm))}
                            ex['either'] = ex['snap'] | ex['heads']
                            masks = {'snap': snap, 'heads': hd, 'veto': veto, 'fallback': fb, 'sum': sm,
                                     'either': torch.where(ex['snap'][:, None], snap, hd)}
                            evals = {'snap': 0, 'heads': n * len(src), 'veto': int(snap.sum()),
                                     'fallback': int(snap.sum()) + int((~veto.any(1)).sum()) * min(TOP, n),
                                     'sum': min(TOP, n) * len(src), 'either': n * len(src)}
                            for a in ARMS:
                                m = masks[a]
                                d = acc[a]
                                d['rows'] += len(src); d['exact'] += int(ex[a].sum())
                                d['tp'] += int((m & y).sum()); d['fp'] += int((m & ~y).sum())
                                d['fn'] += int((~m & y).sum()); d['evals'] += evals[a]
                            s_, h_ = ex['snap'], ex['heads']
                            joint['both'] += int((s_ & h_).sum()); joint['snap_only'] += int((s_ & ~h_).sum())
                            joint['heads_only'] += int((~s_ & h_).sum()); joint['neither'] += int((~s_ & ~h_).sum())
                        key = f'{kind}-{"told" if tl else "untold"}'
                        rows = max(acc['snap']['rows'], 1)
                        rec[key] = {a: {'exact': d['exact'] / rows,
                                        'f1': 2 * d['tp'] / max(2 * d['tp'] + d['fp'] + d['fn'], 1),
                                        'head_evals_per_row': d['evals'] / rows} for a, d in acc.items()}
                        rec[key]['joint'] = {k: v / rows for k, v in joint.items()}
            out[f'n{n}-seed{seed}'] = rec
            u = rec['map-untold']
            print(n, seed, {a: round(u[a]['exact'], 3) for a in ARMS}, {k: round(v, 3) for k, v in u['joint'].items()},
                  flush=True)
    rt = {'scope': 'nondeterministic timing; post hoc read, no training', 'command': ' '.join(sys.argv),
          'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__),
          'device': str(MI.DEV), 'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}
    DUR.atomic_write(f'{OUT}.json', json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{OUT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
