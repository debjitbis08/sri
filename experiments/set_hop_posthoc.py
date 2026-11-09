"""Post hoc (descriptive), after balanced exposure at grown8 v1: one-step F1 per people-domain structured relation
over all people starts with a non-empty answer, for existing checkpoints at several fixtures and d.
Run: .venv/bin/python -m experiments.set_hop_posthoc"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # before numpy: one math-library thread per worker
import json, gzip, multiprocessing
import numpy as np, torch
from experiments import set_scaling as SS
from experiments import durable as DUR
from experiments import number_systems as X

ROOT, nc = X.ROOT, X.nc
CASES = [('grown2', 128, 'runs/set-operators-coverage-v1/done/grown2-cover-std-d128-T16000-seed{}.json.gz', 'cover'),
         ('grown2', 128, 'runs/set-operators-scaling-v1/done/grown2-bank-std-d128-T16000-seed{}.json.gz', 'orig'),
         ('grown4', 256, 'runs/set-operators-scaling-v1/done/grown4-bank-std-d256-T16000-seed{}.json.gz', 'orig'),
         ('grown8', 384, 'runs/set-operators-scaling-v1/done/grown8-bank-std-d384-T16000-seed{}.json.gz', 'orig'),
         ('copies8', 256, 'runs/set-operators-scaling-v1/done/copies8-bank-std-d256-T16000-seed{}.json.gz', 'orig'),
         ('copies8', 384, 'runs/set-operators-scaling-v1/done/copies8-bank-std-d384-T16000-seed{}.json.gz', 'orig'),
         ('base', 64, 'runs/set-operators-scaling-v1/done/base-bank-std-d64-T16000-seed{}.json.gz', 'orig')]


def one(job):
    torch.set_num_threads(1)
    fix, d, rec, kind, seed = job
    _, res, _ = DUR.load(ROOT / rec.format(seed))
    ck = res['checkpoint']
    assert nc.sha256(ROOT / ck['file']) == ck['sha256'], 'checkpoint hash mismatch'
    fx = SS.get_fixture(fix)
    m = SS.Model('bank', d, seed, fx); m.load_state_dict(torch.load(ROOT / ck['file'])); m.eval()
    out = {}
    with torch.no_grad():
        M = m.ops()
        for r in ('parent', 'child', 'owns'):
            st, y = fx.oracle[(r,)]
            sc, _, _ = SS.run_chain(m, M, fx, (r,), fx.onehot(st))
            p = sc > 0
            ne = np.flatnonzero(y.any(1))
            f = [2 * (p[i] & y[i]).sum() / (p[i].sum() + y[i].sum()) for i in ne]
            out[r] = float(np.mean(f))
    return f'{fix} d{d} {kind}', seed, res['gate']['all_pass'], out


if __name__ == '__main__':
    jobs = [(f, d, rec, k, s) for f, d, rec, k in CASES for s in (450, 451, 452, 453)]
    with multiprocessing.get_context('fork').Pool(4) as pool:
        rows = pool.map(one, jobs)
    agg = {}
    for name, seed, ok, out in rows:
        a = agg.setdefault(name, {'gate_passes': 0, 'f1': {r: [] for r in out}})
        a['gate_passes'] += ok
        for r, v in out.items():
            a['f1'][r].append(v)
    summ = {n: {'gate_passes': a['gate_passes'], **{r: float(np.mean(v)) for r, v in a['f1'].items()},
                'per_seed': a['f1']} for n, a in agg.items()}
    json.dump(summ, open(ROOT / 'reports/set-operators-hop-posthoc.json', 'w'), indent=1, sort_keys=True)
    for n, v in summ.items():
        print(n, 'gate passes', v['gate_passes'], {r: round(v[r], 3) for r in ('parent', 'child', 'owns')})
