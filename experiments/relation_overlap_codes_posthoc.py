"""Post hoc read of the saved relation overlap v1 states (no training of shared parameters): is the overlap between
relations visible as a consistent map in code space?

For each `meta` state, from the trained codes only:
- converse: the mean offset d = mean_i (code(conv(B_i)) - code(B_i)) over the 8 trained pairs; predicted code for a
  held-out converse = code(B_j) + d. Also the minimum-norm linear map fitted on the 8 pairs.
- intersection and union: code(a op b) ~ s (code(a) + code(b)) + d, with s and d fitted on the 8 trained pairs.
Each predicted code is scored on its target relation (all rows, threshold 0) with no fitting. Leave-one-out on the
trained pairs is read beside the held-out targets. Reference: the code fitted on all rows (v1's `full`).

Usage: .venv/bin/python -m experiments.relation_overlap_codes_posthoc
"""
import json
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import relation_overlap as RO

REPORT = RO.ROOT / 'reports' / 'relation-overlap-v1-codes-posthoc'


def score_f1(model, code, rel):
    with torch.no_grad():
        return RO.f1(model.score(code[None])[0] > 0, torch.tensor(rel))


def lstsq_map(X, Y):
    """Minimum-norm affine map Y ~ [X, 1] W."""
    Xa = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.pinv(Xa) @ Y


def read_state(arm, seed):
    names, R, targets, _ = RO.world(seed, 'meta')
    model = RO.Net(arm, 24, len(names), seed + 1000)
    st = torch.load(RO.RUNS / 'states' / f'{arm}-m24-meta-seed{seed}.pt', weights_only=False)
    model.load_state_dict(st['model'])
    C = model.code.detach().numpy().astype(np.float64)
    idx = {nm: i for i, nm in enumerate(names)}
    T = lambda x: torch.tensor(x, dtype=torch.float32)
    out = {}
    # converse
    tr = [(idx[f'B{i}'], idx[f'conv(B{i})']) for i in range(8)]
    X, Y = C[[a for a, _ in tr]], C[[b for _, b in tr]]
    held = [(f'B{int(nm[6:-1])}', nm, rel) for nm, ty, rel in targets if ty == 'converse']
    def conv_preds(Xf, Yf, xb):
        d = (Yf - Xf).mean(0)
        W = lstsq_map(Xf, Yf)
        return {'offset': xb + d, 'linear': np.append(xb, 1) @ W, 'identity': xb}
    o = {k: [] for k in ('offset', 'linear', 'identity')}
    for b, nm, rel in held:
        for k, v in conv_preds(X, Y, C[idx[b]]).items():
            o[k].append(score_f1(model, T(v), rel))
    loo = {k: [] for k in ('offset', 'linear', 'identity')}
    for i in range(8):
        keep = [j for j in range(8) if j != i]
        for k, v in conv_preds(X[keep], Y[keep], X[i]).items():
            loo[k].append(score_f1(model, T(v), R[tr[i][1]].numpy()))
    out['converse'] = {'held_out': {k: float(np.mean(v)) for k, v in o.items()},
                       'leave_one_out': {k: float(np.mean(v)) for k, v in loo.items()}}
    # intersection and union
    for ty, sym in (('and', '&'), ('or', '|')):
        tr = [nm for nm in names if sym in nm]
        parts = [nm.split(sym) for nm in tr]
        S = np.stack([C[idx[a]] + C[idx[b]] for a, b in parts])
        Y = C[[idx[nm] for nm in tr]]
        def fit(Sf, Yf):
            # Y ~ s * S + d, least squares over the scalar s and vector d
            Sc, Yc = Sf - Sf.mean(0), Yf - Yf.mean(0)
            s = float((Sc * Yc).sum() / max((Sc * Sc).sum(), 1e-12))
            return s, Yf.mean(0) - s * Sf.mean(0)
        s, d = fit(S, Y)
        ho, ho_sum = [], []
        for nm, tty, rel in targets:
            if tty != ty:
                continue
            a, b = nm.split(sym)
            sab = C[idx[a]] + C[idx[b]]
            ho.append(score_f1(model, T(s * sab + d), rel))
            ho_sum.append(score_f1(model, T(sab), rel))
        lo = []
        for i in range(len(tr)):
            keep = [j for j in range(len(tr)) if j != i]
            si, di = fit(S[keep], Y[keep])
            lo.append(score_f1(model, T(si * S[i] + di), R[idx[tr[i]]].numpy()))
        out[ty] = {'held_out': {'scaled_sum_offset': float(np.mean(ho)), 'plain_sum': float(np.mean(ho_sum))},
                   'leave_one_out': {'scaled_sum_offset': float(np.mean(lo))}, 'scale': s}
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    res = {f'{a}-seed{s}': read_state(a, s) for a in RO.ARMS for s in RO.SEEDS}
    summ = {}
    for a in RO.ARMS:
        rs = [res[f'{a}-seed{s}'] for s in RO.SEEDS]
        summ[a] = {ty: {part: {k: [r[ty][part][k] for r in rs] for k in rs[0][ty][part]}
                        for part in ('held_out', 'leave_one_out')} for ty in ('converse', 'and', 'or')}
    rt = {'scope': 'whole-run timing', 'command': ' '.join(sys.argv), 'wall_seconds': time.perf_counter() - t0,
          'cpu_seconds': time.process_time() - c0, 'revision': RO.X.git('rev-parse', 'HEAD'),
          'runner_sha256': RO.nc.sha256(__file__), 'threads': 1}
    DUR.atomic_write(f'{REPORT}.json', json.dumps(DUR.roundtrip({'by_state': res, 'summary': summ}), sort_keys=True,
                                                  indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    for a in RO.ARMS:
        print(a, json.dumps({ty: {p: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for p, d in x.items()}
                             for ty, x in summ[a].items()}))


if __name__ == '__main__':
    main()
