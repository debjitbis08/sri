"""Post hoc oracle diagnostic: rerun the original evaluation (scaling v1 gate, windowed sets) with the decision
threshold shifted from 0 to tau (score > tau, i.e. beta -> beta - tau). Read-only on existing checkpoints; tau is
chosen by looking at evaluation data, so any pass is an upper bound, not a result.
Run: .venv/bin/python -m experiments.set_threshold_posthoc
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # before numpy: one math-library thread per worker
import json, multiprocessing, warnings
import numpy as np, torch
from experiments import set_scaling as SS
from experiments import set_margin_posthoc as P
from experiments import number_systems as X

warnings.filterwarnings('ignore')
ROOT = X.ROOT
CASES = [('copies8', 256), ('grown8', 256), ('copies8', 384), ('copies4', 256), ('base', 64)]
TAUS = (0.0, -1.0, -2.0, -3.0, -4.0)


def one(job):
    torch.set_num_threads(1)
    fix, d, seed = job
    fx, m, _ = P.load(fix, d, seed)
    evw = SS.eval_sets(fx, 'windowed')
    b0 = float(m.beta.detach())
    out = {}
    for tau in TAUS:
        with torch.no_grad():
            m.beta.fill_(b0 - tau)
        ev = SS.evaluate(m, fx, evw, None)
        out[str(tau)] = {'values': ev['gate']['values'], 'all_pass': ev['gate']['all_pass'],
                         'failing': sorted(k for k, ok in ev['gate']['passed'].items() if not ok),
                         'child_f1': ev['per_type_latent_f1'].get('child')}
    return fix, d, seed, out


if __name__ == '__main__':
    jobs = [(f, d, s) for f, d in CASES for s in (450, 451, 452, 453)]
    with multiprocessing.get_context('fork').Pool(6) as pool:
        rows = pool.map(one, jobs)
    res = {}
    for fix, d, seed, out in rows:
        res.setdefault(f'{fix} d{d}', {})[str(seed)] = out
    summ = {}
    for name, seeds in res.items():
        summ[name] = {}
        for tau in map(str, TAUS):
            vals = [s[tau]['values'] for s in seeds.values()]
            mean = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            p = SS.passes(mean)
            summ[name][tau] = {'mean_pass': all(p.values()), 'seed_passes': sum(s[tau]['all_pass'] for s in seeds.values()),
                               'failing': sorted(k for k, ok in p.items() if not ok), 'mean_values': mean,
                               'child_f1': float(np.mean([s[tau]['child_f1'] for s in seeds.values()]))}
    json.dump({'taus': TAUS, 'per_seed': res, 'mean': summ}, open(ROOT / 'reports/set-operators-threshold-posthoc.json', 'w'), indent=1, sort_keys=True)
    keys = ('single_hop_set_f1', 'single_hop_empty_rejection', 'edge_f1', 'edge_empty_rejection', 'held2_f1', 'held2_empty_rejection',
            'L4_trained-adj_f1', 'L4_novel-adj_empty_rejection', 'set_chain_f1')
    for name, t in summ.items():
        for tau, x in t.items():
            print(name, 'tau', tau, 'pass', x['mean_pass'], x['seed_passes'], 'child', round(x['child_f1'], 3), x['failing'],
                  {k: round(x['mean_values'][k], 3) for k in keys})
