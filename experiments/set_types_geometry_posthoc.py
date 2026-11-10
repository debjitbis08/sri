"""Post hoc read (docs/set-types-geometry-posthoc.md): does the frozen code geometry carry applicability types?

Read-only on the copies8 checkpoints of the types studies (d384 std, d256 count; seeds 450-453). True class labels
are used only to score held-out predictions.

Entity geometry (predict an entity's class in copies 4-7 from copies 0-3):
  knn-code      k-nearest neighbours by cosine of entity codes (k = 1, 5)
  centroid      nearest class centroid of copies 0-3 codes (cosine)
  knn-response  k-NN on the operator-response profile [ ||M_r x_e|| / ||x_e|| ]_r (8 numbers per entity)
  same-role     cosine to the same-role entity of another copy vs to other entities of the same class
Relation geometry (leave one relation out; predict its source and target class from the nearest other relation):
  alpha         cosine of relation codes alpha_r (K = 4)
  input-space   cosine of input Grams M_r^T M_r (source side)
  output-space  cosine of output Grams M_r M_r^T (target side)
Operator response as applicability: AUC of ||M_r x_e|| for source-class vs other entities, per relation.
Linear probes (true labels, diagnostic): class from copies 0-3 to 4-7, on codes and on response profiles; and copy-group
separability within each class (copies 0-3 vs 4-7; even-index members train, odd-index test).

  PYTHONPATH=. .venv/bin/python experiments/set_types_geometry_posthoc.py
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import resource
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_scaling as SS
from experiments import set_types as ST

ROOT = SS.ROOT
REC = {(384, 'std'): 'runs/set-operators-scaling-v1/done/copies8-bank-std-d384-T16000-seed{s}.json.gz',
       (256, 'count'): 'runs/set-operators-count-target-v1/done/copies8-bank-count-d256-T16000-seed{s}.json.gz'}
SEEDS = (450, 451, 452, 453)
RELS, DOM, RNG_, CLASSES = SS.RELS, SS.DOM, SS.RNG_, SS.CLASSES


def load(d, loss, seed):
    _, res, _ = DUR.load(ROOT / REC[(d, loss)].format(s=seed))
    fx = SS.get_fixture('copies8')
    m = SS.Model('bank', d, seed, fx)
    m.load_state_dict(torch.load(ROOT / res['checkpoint']['file'], weights_only=True))
    return fx, m.E.detach().numpy().astype(np.float64), m.ops().detach().numpy().astype(np.float64), \
        m.alpha.detach().numpy().astype(np.float64)


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def knn_acc(Xtr, ytr, Xte, yte, k):
    S = unit(Xte) @ unit(Xtr).T
    idx = np.argsort(-S, 1)[:, :k]
    pred = [max(set(ytr[i]), key=list(ytr[i]).count) for i in idx]
    return float(np.mean(np.array(pred) == yte))


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _logreg(X, y01, steps=1500):
    X = torch.as_tensor((X - X.mean(0)) / (X.std(0) + 1e-9), dtype=torch.float32)
    t = torch.as_tensor(y01, dtype=torch.float32)
    torch.manual_seed(0)
    w, b = torch.zeros(X.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


def linear_probe(F, y, tr, te):
    """One-vs-rest linear probes trained on copies 0-3, accuracy on copies 4-7 (features standardized on all)."""
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
    acc = {}
    for c in CLASSES:
        w, b = _logreg(Z[tr], (y[tr] == c).astype(float))
        pred = (torch.as_tensor(Z[te], dtype=torch.float32) @ w + b).numpy() > 0
        acc[c] = float(np.mean(pred == (y[te] == c)))
    return acc


def copy_separability(F, L, y):
    """Within each class: can a linear probe tell copies 0-3 from 4-7? Train on even-index members, test on odd."""
    out = {}
    for c in CLASSES:
        m = np.flatnonzero(y == c)
        lab = np.isin(L.copy[m], (0, 1, 2, 3)).astype(float)
        Z = F[m]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        tr_, te_ = np.arange(len(m)) % 2 == 0, np.arange(len(m)) % 2 == 1
        w, b = _logreg(Z[tr_], lab[tr_])
        pred = (torch.as_tensor(Z[te_], dtype=torch.float32) @ w + b).numpy() > 0
        out[c] = float(np.mean(pred == lab[te_].astype(bool)))
    return out


def loo_relation(F, labels):
    """Leave-one-relation-out 1-NN by cosine on features F (R, f): fraction of relations whose class is predicted."""
    U = unit(F)
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    return float(np.mean([labels[nn[i]] == labels[i] for i in range(len(labels))])), \
        {RELS[i]: RELS[int(nn[i])] for i in range(len(labels))}


def read(d, loss, seed):
    fx, E, M, alpha = load(d, loss, seed)
    L = ST.Layout(fx)
    y = np.array([str(c) for c in L.cls])
    tr, te = np.isin(L.copy, (0, 1, 2, 3)), ~np.isin(L.copy, (0, 1, 2, 3))
    out = {'entity': {}, 'relation': {}, 'operator_response_auc': {}}
    e = out['entity']
    majority = max(np.mean(y[te] == c) for c in CLASSES)
    e['chance_majority'] = float(majority)
    for k in (1, 5):
        e[f'knn_code_k{k}'] = knn_acc(E[tr], y[tr], E[te], y[te], k)
    cents = np.stack([E[tr & (y == c)].mean(0) for c in CLASSES])
    e['centroid'] = float(np.mean(np.array(CLASSES)[(unit(E[te]) @ unit(cents).T).argmax(1)] == y[te]))
    resp = np.stack([np.linalg.norm(E @ M[r].T, axis=1) / np.linalg.norm(E, axis=1) for r in range(len(RELS))], 1)
    for k in (1, 5):
        e[f'knn_response_k{k}'] = knn_acc(resp[tr], y[tr], resp[te], y[te], k)
    e['linear_probe_response'] = linear_probe(resp, y, tr, te)
    e['linear_probe_code'] = linear_probe(E, y, tr, te)
    e['copy_group_separability_response'] = copy_separability(resp, L, y)
    e['copy_group_separability_code'] = copy_separability(E, L, y)
    # same-role counterpart across copies vs other same-class entities
    U = unit(E)
    same, other = [], []
    for c in CLASSES:
        m = fx.members(c)
        k_ = SS.SIZES1[CLASSES.index(c)]
        blocks = m.reshape(fx.s, k_)
        G = U[m] @ U[m].T
        pos = {int(v): i for i, v in enumerate(m)}
        for a in range(fx.s):
            for b in range(a + 1, fx.s):
                for i in range(k_):
                    same.append(G[pos[int(blocks[a, i])], pos[int(blocks[b, i])]])
        iu = np.triu_indices(len(m), 1)
        other.append(G[iu])
    e['cosine_same_role_across_copies_mean'] = float(np.mean(same))
    e['cosine_same_class_any_mean'] = float(np.mean(np.concatenate(other)))
    allc = U @ U.T
    e['cosine_any_pair_mean'] = float(allc[np.triu_indices(len(U), 1)].mean())
    src = [DOM[r] for r in RELS]
    tgt = [RNG_[r] for r in RELS]
    rr = out['relation']
    feats = {'alpha': alpha,
             'input-space': np.stack([(M[r].T @ M[r]).ravel() for r in range(len(RELS))]),
             'output-space': np.stack([(M[r] @ M[r].T).ravel() for r in range(len(RELS))])}
    for name, F in feats.items():
        for side, lab in (('source', src), ('target', tgt)):
            acc, nn = loo_relation(F, lab)
            rr[f'{name}/{side}'] = {'loo_1nn_accuracy': acc, 'nearest': nn}
    # chance for 1-NN LOO by label frequencies (each relation's label shared by others)
    for side, lab in (('source', src), ('target', tgt)):
        rr[f'chance/{side}'] = float(np.mean([(sum(l == lab[i] for l in lab) - 1) / (len(lab) - 1) for i in range(len(lab))]))
    for side, lab in (('source', src), ('target', tgt)):
        U2 = unit(alpha)
        S2 = U2 @ U2.T
        same_t = [S2[i, j] for i in range(8) for j in range(i + 1, 8) if lab[i] == lab[j]]
        diff_t = [S2[i, j] for i in range(8) for j in range(i + 1, 8) if lab[i] != lab[j]]
        rr[f'alpha_cosine_{side}_same_vs_diff'] = [float(np.mean(same_t)), float(np.mean(diff_t))]
    for r_i, r in enumerate(RELS):
        x = resp[:, r_i]
        intype = L.mask[DOM[r]]
        out['operator_response_auc'][r] = auc(x[intype], x[~intype])
    out['alpha'] = alpha.round(4).tolist()
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    res = {}
    for (d, loss) in REC:
        res[f'd{d}-{loss}'] = {str(s): read(d, loss, s) for s in SEEDS}
    rt = {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'threads': 1}
    (ROOT / 'reports/set-types-geometry-posthoc.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    (ROOT / 'reports/set-types-geometry-posthoc-runtime.json').write_text(json.dumps(rt, indent=2) + '\n')
    for cond, by in res.items():
        print('==', cond)
        for s, o in by.items():
            e = o['entity']
            print(' seed', s, 'entity', {k: round(v, 3) for k, v in e.items()})
            print('   relation', {k: (round(v['loo_1nn_accuracy'], 2) if isinstance(v, dict) else
                                     ([round(x, 3) for x in v] if isinstance(v, list) else round(v, 2)))
                                  for k, v in o['relation'].items()})
            print('   response AUC', {k: round(v, 3) for k, v in o['operator_response_auc'].items()})
    print('wall', round(rt['wall_seconds'], 1))


if __name__ == '__main__':
    main()
