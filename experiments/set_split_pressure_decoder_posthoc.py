"""Post hoc decoder read of the saved split code pressure states (docs/set-split-pressure-v1-results.md). No training.

Not part of the frozen contract; no reading fixed beforehand. Every transfer read failed at the threshold and not at
the ranking. Here the withheld `child` and `near` are read under three decoders, each with one threshold per relation
taken from the taught contexts 0-3 only (best mean singleton F1 on a grid, ties to the middle of the grid):
  bias    v.x + beta, the trained decoder
  norm    v.x / |x|^2, the norm-relative decoder of docs/set-operators-norm-decoder-v1.md
  cosine  v.x / (|v| |x|)
with v = M_r x_source and x the candidate's code. Also read: the told relations on the withheld contexts under each
decoder (does it cost anything), and the size of v and x on taught and withheld tables.

Usage: .venv/bin/python -m experiments.set_split_pressure_decoder_posthoc
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_split_code as SC
from experiments import set_split_pressure as R

NAME = 'set-split-pressure-decoder-posthoc'
REPORT = R.ROOT / 'reports' / NAME
STATES = [('main', 'set-split-pressure-v1', arm) for arm in ('dense', 'dense-reset', 'table-reset')] + \
         [('settle', 'set-split-pressure-settle-posthoc', arm) for arm in ('dense', 'table-reset')]
GRIDS = {'bias': np.arange(-8., 8.01, .25), 'norm': np.arange(.05, 1.501, .05), 'cosine': np.arange(.05, .951, .05)}
RELS, A1, MEM = SC.RELS, SC.A1, SC.MEM


def scores(model, M, E, r, kind):
    mem = MEM[r]
    v = E[mem] @ M[r].T
    raw = v @ E.T
    if kind == 'bias':
        return (raw + model.beta).numpy()
    if kind == 'norm':
        return (raw / E.square().sum(1)[None, :]).numpy()
    return (raw / (v.norm(dim=1, keepdim=True) * E.norm(dim=1)[None, :])).numpy()


def metrics(sc, y, tau):
    pred = sc > tau
    ne = y.any(1)
    tp = (pred & y).sum(1)
    f1 = (2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1))[ne]
    return float(f1.mean()), (float((pred[~ne].sum(1) == 0).mean()) if (~ne).any() else None)


def calibrate(model, M, E, r, kind, ctxs):
    y = A1[r][MEM[r]] > 0
    scs = [scores(model, M, E[c], r, kind) for c in ctxs]
    grid = GRIDS[kind]
    mid = grid[len(grid) // 2]
    f = {float(t): float(np.mean([metrics(sc, y, t)[0] for sc in scs])) for t in grid}
    return max(f, key=lambda t: (round(f[t], 12), -abs(t - mid)))


def read(model):
    M, E = model.ops(), model.E.detach()
    out = {}
    for kind in GRIDS:
        o = {'tau': {}}
        for rel in R.WITHHELD:
            r = RELS.index(rel)
            y = A1[r][MEM[r]] > 0
            tau = calibrate(model, M, E, r, kind, R.CTX_A)
            o['tau'][rel] = tau
            ta = [scores(model, M, E[c], r, kind) for c in R.CTX_A]
            wi = [scores(model, M, E[c], r, kind) for c in R.CTX_B]
            best = max(float(np.mean([metrics(sc, y, t)[0] for sc in ta])) for t in GRIDS[kind])
            ok = [float(t) for t in GRIDS[kind] if float(np.mean([metrics(sc, y, t)[0] for sc in ta])) >= best - 1e-9]
            o[f'{rel}/thresholds_equally_good_on_taught'] = {
                'low': ok[0], 'high': ok[-1], 'taught_f1': best,
                'withheld_f1_at_low': float(np.mean([metrics(sc, y, ok[0])[0] for sc in wi])),
                'withheld_f1_at_high': float(np.mean([metrics(sc, y, ok[-1])[0] for sc in wi])),
                'withheld_rejection_at_low': (float(np.mean([metrics(sc, y, ok[0])[1] for sc in wi]))
                                              if metrics(wi[0], y, ok[0])[1] is not None else None)}
            for name, ctxs in (('taught', R.CTX_A), ('withheld', R.CTX_B)):
                ms = [metrics(scores(model, M, E[c], r, kind), y, tau) for c in ctxs]
                o[f'{rel}/{name}'] = {'f1': float(np.mean([m[0] for m in ms])),
                                      'empty_rejection': None if ms[0][1] is None else float(np.mean([m[1] for m in ms]))}
        told = []
        for r in R.REL_B:
            y = A1[r][MEM[r]] > 0
            tau = calibrate(model, M, E, r, kind, R.CTX_A)
            told += [metrics(scores(model, M, E[c], r, kind), y, tau)[0] for c in R.CTX_B]
        o['told_relations_on_withheld_contexts_f1'] = float(np.mean(told))
        out[kind] = o
    r = RELS.index('child')
    mem = MEM[r]
    y = torch.as_tensor(A1[r][mem] > 0)
    size = {}
    for name, ctxs in (('taught', R.CTX_A), ('withheld', R.CTX_B)):
        acc = {'code_norm_people': [], 'output_norm': [], 'gain_on_true_parent': [], 'cosine_to_true_parent': [], 'true_raw_score': []}
        for c in ctxs:
            v = E[c][mem] @ M[r].T
            ne = y.any(1)
            x = E[c][y[ne].float().argmax(1)]
            vn = v[ne]
            acc['code_norm_people'].append(float(E[c][mem].norm(dim=1).mean()))
            acc['output_norm'].append(float(vn.norm(dim=1).mean()))
            acc['gain_on_true_parent'].append(float(((vn * x).sum(1) / x.square().sum(1)).mean()))
            acc['cosine_to_true_parent'].append(float(torch.nn.functional.cosine_similarity(vn, x, dim=1).mean()))
            acc['true_raw_score'].append(float((vn * x).sum(1).mean()))
        size[name] = {k: float(np.mean(v)) for k, v in acc.items()}
    out['child_sizes'] = size
    out['beta'] = float(model.beta)
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    results = {}
    with torch.no_grad():
        for stage, run, arm in STATES:
            for seed in R.SEEDS:
                path = R.ROOT / 'runs' / run / f'{arm}-seed{seed}.pt'
                model = R.Net(R.D, seed, R.ARMS[arm])
                model.load_state_dict(torch.load(path, weights_only=True)['model'])
                results[f'{stage}/{arm}/seed{seed}'] = {'checkpoint_sha256': R.nc.sha256(path), **read(model)}
    rt = {'scope': 'whole post hoc read; no training', 'command': ' '.join(sys.argv), 'script_sha256': R.nc.sha256(__file__),
          'revision': SC.X.git('rev-parse', 'HEAD'), 'states_read': len(results), 'new_fits': 0, 'optimizer_steps': 0,
          'wall_seconds': time.perf_counter() - w, 'process_cpu_seconds': time.process_time() - c, 'workers': 1,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'tuning_cost': 'none run'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps(DUR.roundtrip({'status': NAME, 'results': results}), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    rg = lambda v: f'{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})'
    for stage, _, arm in STATES:
        rs = [results[f'{stage}/{arm}/seed{s}'] for s in R.SEEDS]
        print(f'== {stage}/{arm}')
        for kind in GRIDS:
            print(' ', kind, '| child withheld', rg([r[kind]['child/withheld']['f1'] for r in rs]), 'rej', rg([r[kind]['child/withheld']['empty_rejection'] for r in rs]),
                  '| child taught', rg([r[kind]['child/taught']['f1'] for r in rs]), '| near withheld', rg([r[kind]['near/withheld']['f1'] for r in rs]),
                  '| near taught', rg([r[kind]['near/taught']['f1'] for r in rs]), '| told', rg([r[kind]['told_relations_on_withheld_contexts_f1'] for r in rs]),
                  '| tau child', [round(r[kind]['tau']['child'], 2) for r in rs])
        for kind in GRIDS:
            q = [r[kind]['child/thresholds_equally_good_on_taught'] for r in rs]
            print('  ', kind, 'child: taught-equal thresholds low', [round(x['low'], 2) for x in q], 'high', [round(x['high'], 2) for x in q],
                  'withheld F1 at low', rg([x['withheld_f1_at_low'] for x in q]), 'at high', rg([x['withheld_f1_at_high'] for x in q]),
                  'rejection at low', rg([x['withheld_rejection_at_low'] for x in q]))
        for g in ('taught', 'withheld'):
            print('  sizes', g, {k: round(float(np.mean([r['child_sizes'][g][k] for r in rs])), 2) for k in rs[0]['child_sizes'][g]})
    print('wall', round(rt['wall_seconds'], 1))


if __name__ == '__main__':
    main()
