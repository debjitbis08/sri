"""Diagnostic, not part of a frozen contract: why the memory interface v2 heads (sense encoder codes) fail to fit at
n >= 256. In the main run code norms grew to ~400-1,600 and codes became nearly collinear (median nearest cosine
0.93-0.99), against ~16 and 0.71 at n = 64. Heads only (no predictor, no chains), full v2 update counts, one probe
seed (520, used only for probes). Variants:
  frozen   v2 exactly (Adam lr 1e-2 on encoder and heads)
  lr3e-3   lower learning rate for everything
  unit     codes L2-normalized, times one learned gain (init 1); lr 1e-2

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v2_fit_diagnostic <variant> <n>
Writes reports/memory-interface-v2-fit-diagnostic-<variant>-n<n>.json
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import memory_interface_v2 as V2

MI = V2.MI
SEED = 520


class UnitSenseHeads(V2.SenseHeads):
    def __init__(self, n, n_rel, seed):
        super().__init__(n, n_rel, seed)
        self.gain = torch.nn.Parameter(torch.ones(()))

    @property
    def E(self):
        return self.gain * F.normalize(super().E, dim=1)


def heads_fit(heads, R, told, kinds, n):
    out = {}
    with torch.no_grad():
        for kind in ('map', 'set'):
            st = {True: [0., 0., 0., 0., 0.], False: [0., 0., 0., 0., 0.]}
            for r in [i for i, k in enumerate(kinds) if k == kind]:
                for lo in range(0, n, 256):
                    src = torch.arange(lo, min(n, lo + 256), device=MI.DEV)
                    pr, y = heads.logits(r, src) > 0, R[r, src]
                    ex = pr.eq(y).all(-1)
                    for tl in (True, False):
                        sel = told[r, src] == tl
                        a = st[tl]
                        a[0] += float(sel.sum()); a[1] += float(ex[sel].sum())
                        a[2] += float((pr & y)[sel].sum()); a[3] += float((pr & ~y)[sel].sum())
                        a[4] += float((~pr & y)[sel].sum())
            for tl, name in ((True, 'told'), (False, 'untold')):
                rows, ex, tp, fp, fn = st[tl]
                out[f'{kind}_exact_{name}'] = ex / max(rows, 1)
                out[f'{kind}_f1_{name}'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return out


def main():
    variant, n = sys.argv[1], int(sys.argv[2])
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    if variant == 'lr3e-3':
        MI.LR_HEADS = 3e-3
    elif variant == 'unit':
        MI.Heads = UnitSenseHeads
    else:
        assert variant == 'frozen'
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, told = MI.world(SEED, n)
    R, told = R.to(MI.DEV), told.to(MI.DEV)
    heads, curve = MI.train_heads(R, told, n, SEED + 1000)
    E = heads.E
    C = F.normalize(E, dim=1) @ F.normalize(E, dim=1).T - 2 * torch.eye(n, device=MI.DEV)
    out = {'variant': variant, 'n': n, 'seed': SEED, 'fit': heads_fit(heads, R, told, kinds, n), 'curve': curve,
           'E_norm_median': float(E.norm(dim=1).median()), 'E_nearest_cos_median': float(C.max(1).values.median()),
           'runtime': {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
                       'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV),
                       'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__)}}
    path = MI.ROOT / 'reports' / f'memory-interface-v2-fit-diagnostic-{variant}-n{n}.json'
    DUR.atomic_write(str(path), json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    print(variant, n, {k: round(v, 3) for k, v in out['fit'].items()}, round(out['E_norm_median'], 1),
          round(out['E_nearest_cos_median'], 3), flush=True)


if __name__ == '__main__':
    main()
