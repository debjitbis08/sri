"""Post hoc (descriptive), after balanced exposure at grown8 v1 and an external checkpoint inspection: does the
upward hop keep the right parent but output it too weakly? Read-only on existing checkpoints.

Per checkpoint, for people-domain structured relations (parent, child, owns) and made-in:
- singletons: rank of the weakest true member, fraction returning nothing, exact-set rate at threshold 0;
- output scale per true member, x_m^T v / x_m^T x_m, for singleton and full-preimage inputs (siblings for child);
- sibling pairs (child): exact-set rate; exact parent code x_p decoded at threshold 0;
- score margins: weakest true-member score and strongest non-member score per start.
Run: .venv/bin/python -m experiments.set_margin_posthoc
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # before numpy: one math-library thread per worker
import json, multiprocessing
import numpy as np, torch
from experiments import set_scaling as SS
from experiments import durable as DUR
from experiments import number_systems as X

ROOT, nc = X.ROOT, X.nc
SC = 'runs/set-operators-scaling-v1/done/{}-bank-std-d{}-T16000-seed{}.json.gz'
CASES = [('copies8', 256), ('copies8', 384), ('grown8', 256), ('grown8', 384), ('base', 64), ('copies4', 192), ('copies4', 256)]
RELS = ('child', 'parent', 'owns', 'made-in')


def load(fix, d, seed):
    _, res, _ = DUR.load(ROOT / SC.format(fix, d, seed))
    ck = res['checkpoint']
    assert nc.sha256(ROOT / ck['file']) == ck['sha256'], 'checkpoint hash mismatch'
    fx = SS.get_fixture(fix)
    m = SS.Model('bank', d, seed, fx); m.load_state_dict(torch.load(ROOT / ck['file'])); m.eval()
    return fx, m, res['gate']['all_pass']


def one(job):
    torch.set_num_threads(1)
    fix, d, seed = job
    fx, m, gate = load(fix, d, seed)
    E = m.E.detach()
    out = {'gate_pass': gate, 'beta': float(m.beta)}
    with torch.no_grad():
        M = m.ops()
        for r in RELS:
            A = fx.A[r]
            st, y = fx.oracle[(r,)]
            ne = np.flatnonzero(y.any(1))
            S = fx.onehot(st[ne])
            v = m.code(S) @ M[SS.RELS.index(r)].T
            sc = m.score(v).numpy()
            Y = y[ne]
            nrm = (E * E).sum(1).numpy()
            proj = (v @ E.T).numpy()
            true_min = np.array([sc[i][Y[i]].min() for i in range(len(ne))])
            false_max = np.array([sc[i][~Y[i]].max() for i in range(len(ne))])
            pred = sc > 0
            ratio = np.concatenate([proj[i][Y[i]] / nrm[Y[i]] for i in range(len(ne))])
            e = {'starts': int(len(ne)),
                 'true_ranked_above_all_false': float((true_min > false_max).mean()),
                 'returns_nothing': float((~pred.any(1)).mean()),
                 'exact': float((pred == Y).all(1).mean()),
                 'true_member_scores_below_0': float((true_min <= 0).mean()),
                 'true_min_score_median': float(np.median(true_min)), 'false_max_score_median': float(np.median(false_max)),
                 'output_scale_median': float(np.median(ratio)), 'output_scale_q10_q90': [float(np.quantile(ratio, .1)), float(np.quantile(ratio, .9))],
                 'separable_fraction': float((true_min > false_max).mean())}
            # full preimage of each target (e.g. both siblings for child): the input the set target is trained on
            if r in ('child', 'made-in'):
                tgt = np.flatnonzero(A.any(0))
                pre = [np.flatnonzero(A[:, t]) for t in tgt]
                P = np.zeros((len(tgt), fx.n), bool)
                for i, ps in enumerate(pre):
                    P[i, ps] = True
                vp = m.code(P) @ M[SS.RELS.index(r)].T
                scp = m.score(vp).numpy()
                Yp = np.zeros_like(P); Yp[np.arange(len(tgt)), tgt] = True
                e['preimage_size_median'] = float(np.median([len(p) for p in pre]))
                e['preimage_exact'] = float(((scp > 0) == Yp).all(1).mean())
                e['preimage_output_scale_median'] = float(np.median((vp @ E.T).numpy()[np.arange(len(tgt)), tgt] / nrm[tgt]))
                # exact target code decoded at threshold 0
                vt = E[tgt]
                sct = m.score(vt).numpy()
                e['exact_target_code_decodes'] = float(((sct > 0) == Yp).all(1).mean())
                e['exact_target_code_self_below_0'] = float((sct[np.arange(len(tgt)), tgt] <= 0).mean())
            out[r] = e
    return fix, d, seed, out


if __name__ == '__main__':
    jobs = [(f, d, s) for f, d in CASES for s in (450, 451, 452, 453)]
    with multiprocessing.get_context('fork').Pool(4) as pool:
        rows = pool.map(one, jobs)
    res = {}
    for fix, d, seed, out in rows:
        res.setdefault(f'{fix} d{d}', {})[str(seed)] = out
    summ = {}
    for name, seeds in res.items():
        s = {'gate_passes': sum(v['gate_pass'] for v in seeds.values()), 'beta_mean': float(np.mean([v['beta'] for v in seeds.values()]))}
        for r in RELS:
            keys = [k for k, v in next(iter(seeds.values()))[r].items() if isinstance(v, float)]
            s[r] = {k: float(np.mean([v[r][k] for v in seeds.values()])) for k in keys}
        summ[name] = s
    json.dump({'per_seed': res, 'mean': summ}, open(ROOT / 'reports/set-operators-margin-posthoc.json', 'w'), indent=1, sort_keys=True)
    for name, s in summ.items():
        print(name, 'gate', s['gate_passes'], 'beta', round(s['beta_mean'], 3))
        for r in RELS:
            print('   ', r, {k: round(v, 3) for k, v in s[r].items() if k in ('true_ranked_above_all_false', 'returns_nothing', 'exact',
                  'output_scale_median', 'preimage_exact', 'preimage_output_scale_median', 'exact_target_code_decodes', 'true_min_score_median', 'false_max_score_median')})
