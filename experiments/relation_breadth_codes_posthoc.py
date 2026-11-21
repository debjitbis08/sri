"""Post hoc read of the saved relation breadth v1 states (no training): with more trained converse, intersection and
union pairs, is there a consistent map in code space for each, including converse?

For each `meta` state: converse by the mean offset and by an affine least-squares map code(B) -> code(conv(B)) fitted
on the 8 s trained pairs; intersection and union by s * (code(a) + code(b)) + d fitted on the 8 s trained pairs, and
by an affine least-squares map [code(a), code(b)] -> code(a op b), symmetrised over the order of the parts. Each
predicted code is read on its held-out target (all rows, threshold 0), with no fitting.

Usage: .venv/bin/python -m experiments.relation_breadth_codes_posthoc
"""
import json
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import relation_breadth as RB
from experiments import relation_overlap as RO

REPORT = RO.ROOT / 'reports' / 'relation-breadth-v1-codes-posthoc'


def affine(X, Y):
    Xa = np.hstack([X, np.ones((len(X), 1))])
    return lambda x: np.append(x, 1) @ (np.linalg.pinv(Xa) @ Y)


def read_state(arm, m, s, seed):
    names, R, targets, _ = RB.world(seed, 'meta', s)
    model = RO.Net(arm, m, len(names), seed + 1000)
    st = torch.load(RB.RUNS / 'states' / f'{arm}-m{m}-s{s}-meta-seed{seed}.pt', weights_only=False)
    model.load_state_dict(st['model'])
    C = model.code.detach().numpy().astype(np.float64)
    idx = {nm: i for i, nm in enumerate(names)}
    f1 = lambda c, rel: RO.f1(model.score(torch.tensor(c, dtype=torch.float32)[None])[0] > 0, torch.tensor(rel))
    out = {}
    with torch.no_grad():
        tr = [(idx[f'B{i}'], idx[f'conv(B{i})']) for i in range(8 * s)]
        X, Y = C[[a for a, _ in tr]], C[[b for _, b in tr]]
        d, lin = (Y - X).mean(0), affine(X, Y)
        held = [(idx[f'B{int(nm[6:-1])}'], rel) for nm, ty, rel in targets if ty == 'converse']
        out['converse'] = {'offset': float(np.mean([f1(C[b] + d, rel) for b, rel in held])),
                           'affine': float(np.mean([f1(lin(C[b]), rel) for b, rel in held])),
                           'n_pairs': len(tr)}
        for ty, sym in (('and', '&'), ('or', '|')):
            trn = [nm for nm in names if sym in nm]
            parts = [[idx[p] for p in nm.split(sym)] for nm in trn]
            Sm = np.stack([C[a] + C[b] for a, b in parts])
            Yt = C[[idx[nm] for nm in trn]]
            Sc, Yc = Sm - Sm.mean(0), Yt - Yt.mean(0)
            sc = float((Sc * Yc).sum() / max((Sc * Sc).sum(), 1e-12)); dd = Yt.mean(0) - sc * Sm.mean(0)
            P = np.vstack([np.hstack([C[a], C[b]]) for a, b in parts] + [np.hstack([C[b], C[a]]) for a, b in parts])
            lin2 = affine(P, np.vstack([Yt, Yt]))
            hs, ha = [], []
            for nm, tty, rel in targets:
                if tty != ty:
                    continue
                a, b = (idx[p] for p in nm.split(sym))
                hs.append(f1(sc * (C[a] + C[b]) + dd, rel))
                ha.append(f1(lin2(np.hstack([C[a], C[b]])), rel))
            out[ty] = {'scaled_sum_offset': float(np.mean(hs)), 'affine': float(np.mean(ha)), 'n_pairs': len(trn)}
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    res = {}
    for arm in RB.ARMS:
        for m in RB.MS:
            for s in RB.SCALES:
                if not RB.cell_run(arm, m, s):
                    continue
                for sd in RB.SEEDS:
                    res[f'{arm}-m{m}-s{s}-seed{sd}'] = read_state(arm, m, s, sd)
    summ = {}
    for k in sorted({k.rsplit('-seed', 1)[0] for k in res}):
        rs = [res[f'{k}-seed{sd}'] for sd in RB.SEEDS]
        summ[k] = {ty: {f: [r[ty][f] for r in rs] for f in rs[0][ty] if f != 'n_pairs'} for ty in RO.TYPES}
    rt = {'scope': 'whole-run timing', 'command': ' '.join(sys.argv), 'wall_seconds': time.perf_counter() - t0,
          'cpu_seconds': time.process_time() - c0, 'revision': RO.X.git('rev-parse', 'HEAD'),
          'runner_sha256': RO.nc.sha256(__file__), 'threads': 1}
    DUR.atomic_write(f'{REPORT}.json', json.dumps(DUR.roundtrip({'by_state': res, 'summary': summ}), sort_keys=True,
                                                  indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    for k, v in summ.items():
        print(k, {ty: {f: round(float(np.mean(x)), 3) for f, x in d.items()} for ty, d in v.items()})


if __name__ == '__main__':
    main()
