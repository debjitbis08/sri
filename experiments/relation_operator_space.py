"""Frozen contract: docs/relation-operator-space-v1.md. Shared operator bank, edge versus path training.

Usage: EV_WORKERS=3 .venv/bin/python -m experiments.relation_operator_space      (rerun to resume)
       EV_SMOKE=1 ... for the mechanics check (seed 450, all arms, 200 updates, lr 3e-3, no selection)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import contextlib
import io
import itertools
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import stats as sps

from experiments import durable as DUR
from experiments import number_systems as X

ROOT, nc = X.ROOT, X.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-operator-space-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-operator-space-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
STEPS = 200 if SMOKE else 4000
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
SELECTION_SEED, LRS, SMOKE_LR = 449, (1e-3, 3e-3, 1e-2), 3e-3
SPLIT_SEED, BATCH, EPS, LIKES_P = 2031, 64, 1e-4, 0.1

# ---------------------------------------------------------------- fixture

CLASSES = ('people', 'objects', 'places', 'positions')
SIZES = (30, 32, 8, 16)
START = dict(zip(CLASSES, np.cumsum((0,) + SIZES[:-1]).tolist()))
N = sum(SIZES)
CLS = np.repeat(np.arange(4), SIZES)
RELS = ('parent', 'child', 'owns', 'made-in', 'step', 'flip', 'near', 'likes')
DOM = {'parent': 'people', 'child': 'people', 'owns': 'people', 'made-in': 'objects', 'step': 'positions',
       'flip': 'positions', 'near': 'positions', 'likes': 'people'}
RNG_ = {'parent': 'people', 'child': 'people', 'owns': 'objects', 'made-in': 'places', 'step': 'positions',
        'flip': 'positions', 'near': 'positions', 'likes': 'objects'}
TRAIN2 = (('parent', 'parent'), ('parent', 'owns'), ('owns', 'made-in'), ('parent', 'child'), ('step', 'step'),
          ('step', 'flip'), ('near', 'step'))


def members(c):
    return np.arange(START[c], START[c] + SIZES[CLASSES.index(c)])


def build_graph():
    A = {r: np.zeros((N, N), bool) for r in RELS}
    person = lambda t, l, i: START['people'] + 15 * t + (2 ** l - 1) + i
    leaves = []
    for t in range(2):
        for l in range(3):
            for i in range(2 ** l):
                for j in (2 * i, 2 * i + 1):
                    A['parent'][person(t, l, i), person(t, l + 1, j)] = True
        leaves += [person(t, 3, i) for i in range(8)]
    A['child'] = A['parent'].T.copy()
    for k, p in enumerate(leaves):
        for j in (2 * k, 2 * k + 1):
            A['owns'][p, START['objects'] + j] = True
    for j in range(32):
        A['made-in'][START['objects'] + j, START['places'] + j // 4] = True
    P = START['positions']
    for i in range(16):
        A['step'][P + i, P + (i + 1) % 16] = True
        A['flip'][P + i, P + (-i) % 16] = True
        A['near'][P + i, P + (i + 1) % 16] = A['near'][P + i, P + (i - 1) % 16] = True
    rng = np.random.default_rng(SPLIT_SEED)
    pe, ob = members('people'), members('objects')
    A['likes'][np.ix_(pe, ob)] = rng.random((len(pe), len(ob))) < LIKES_P
    level = np.full(N, -1)
    for t in range(2):
        for l in range(4):
            for i in range(2 ** l):
                level[person(t, l, i)] = l
    return A, level


def composable(seq):
    return all(RNG_[a] == DOM[b] for a, b in zip(seq, seq[1:]))


def all_types(k):
    return [s for s in itertools.product(RELS, repeat=k) if composable(s)]


def answers(A, seq, starts):
    v = np.zeros((len(starts), N), bool)
    v[np.arange(len(starts)), starts] = True
    for r in seq:
        v = (v.astype(np.int64) @ A[r].astype(np.int64)) > 0
    return v


class Fixture:
    def __init__(self):
        self.A, self.level = build_graph()
        self.types = {1: [(r,) for r in RELS], 2: all_types(2), 3: all_types(3), 4: all_types(4)}
        self.held2 = [t for t in self.types[2] if t not in TRAIN2]
        self.oracle = {}
        for k in (1, 2, 3, 4):
            for t in self.types[k]:
                st = members(DOM[t[0]])
                self.oracle[t] = (st, answers(self.A, t, st))

    def stratum(self, t):
        if len(t) == 1:
            return 'edge'
        if len(t) == 2:
            return 'train2' if t in TRAIN2 else 'held2'
        return 'trained-adj' if all(p in TRAIN2 for p in zip(t, t[1:])) else 'novel-adj'


# ---------------------------------------------------------------- models

class Model(nn.Module):
    def __init__(self, kind, K, d, seed):
        super().__init__()
        self.kind, self.K, self.d = kind, K, d
        g_ent = torch.Generator().manual_seed(seed)           # same entity stream for every arm in a seed
        g = torch.Generator().manual_seed(seed + 100000)
        self.E = nn.Parameter(torch.randn(N, d, generator=g_ent) / d ** .5)
        R = len(RELS)
        if kind == 'rescal':
            self.M = nn.Parameter(torch.randn(R, d, d, generator=g) / d ** .5)
        elif kind == 'mlp':
            self.Rc = nn.Parameter(torch.randn(R, 16, generator=g) / 4.)
            torch.manual_seed(seed + 200000)
            self.G = nn.Sequential(nn.Linear(2 * d + 16, 64), nn.ReLU(), nn.Linear(64, d))
            self.S = nn.Sequential(nn.Linear(d + 16, 64), nn.ReLU(), nn.Linear(64, 1))
        else:
            self.B = nn.Parameter(torch.randn(K, d, d, generator=g) / d ** .5)
            self.alpha = nn.Parameter(torch.randn(R, K, generator=g) / K ** .5)
            if kind == 'bank-block':
                self.register_buffer('mask', torch.block_diag(*[torch.ones(4, 4)] * (d // 4)))
            if kind == 'bank-unit':
                self.t = nn.Parameter(torch.tensor(float(np.log(10.))))

    def ops(self):
        if self.kind == 'rescal':
            return self.M
        B = self.B * self.mask if self.kind == 'bank-block' else self.B
        return torch.einsum('rk,kij->rij', self.alpha, B)

    def codes(self):
        if self.kind == 'bank-whiten':
            C = self.E.T @ self.E / N + EPS * torch.eye(self.d)
            lam, V = torch.linalg.eigh(C)
            return self.E @ (V * lam.rsqrt()) @ V.T / N ** .5
        if self.kind == 'bank-unit':
            return F.normalize(self.E, dim=1, eps=1e-8)
        return self.E

    def latent(self, seq_idx, starts, X=None, M=None):
        """seq_idx: (k,) relation indices, or (B, k) per query; starts: (B,). Returns (B, N) scores."""
        X = self.codes() if X is None else X
        M = self.ops() if M is None else M
        v = X[starts]
        seq_idx = torch.as_tensor(seq_idx)
        if seq_idx.dim() == 1:
            seq_idx = seq_idx.expand(len(starts), -1)
        for h in range(seq_idx.shape[1]):
            v = torch.einsum('bij,bj->bi', M[seq_idx[:, h]], v)
        if self.kind == 'bank-unit':
            return self.t.exp() * F.normalize(v, dim=1, eps=1e-8) @ X.T
        return v @ X.T

    def mlp_edge(self, r, starts):
        """(B,) relations and starts -> (B, N) scores over all candidates."""
        Bn = len(starts)
        a = self.E[starts][:, None].expand(Bn, N, self.d)
        b = self.E[None].expand(Bn, N, self.d)
        rc = self.Rc[r][:, None].expand(Bn, N, 16)
        return self.S(torch.cat([self.G(torch.cat([a, b, rc], 2)), rc], 2))[..., 0]

    def edge_table(self):
        """(R, N, N) scores s(a, r, b) for all a, b."""
        if self.kind == 'mlp':
            return torch.stack([self.mlp_edge(torch.full((N,), r), torch.arange(N)) for r in range(len(RELS))])
        X = self.codes()
        M = self.ops()
        return torch.stack([self.latent([r], torch.arange(N), X, M) for r in range(len(RELS))])


# ---------------------------------------------------------------- training

def batch(fx, regime, rng, seen):
    qs = []
    n_edge = BATCH if regime == 'edge' else BATCH // 2
    for _ in range(n_edge):
        t = (RELS[rng.integers(len(RELS))],)
        qs.append((t, int(rng.integers(len(fx.oracle[t][0])))))
    for _ in range(BATCH - n_edge):
        t = TRAIN2[rng.integers(len(TRAIN2))]
        qs.append((t, int(rng.integers(len(fx.oracle[t][0])))))
    for q in qs:
        seen.add(q)
    return qs


def loss_on(model, fx, qs):
    tot, X, M = 0., None, None
    if model.kind != 'mlp':
        X, M = model.codes(), model.ops()
    groups = {}
    for t, i in qs:
        groups.setdefault(len(t), []).append((t, i))
    for k, g in groups.items():
        starts = torch.tensor([int(fx.oracle[t][0][i]) for t, i in g])
        y = torch.tensor(np.stack([fx.oracle[t][1][i] for t, i in g]), dtype=torch.float32)
        seq = torch.tensor([[RELS.index(r) for r in t] for t, _ in g])
        if model.kind == 'mlp':
            assert k == 1
            s = model.mlp_edge(seq[:, 0], starts)
        else:
            s = model.latent(seq, starts, X, M)
        tot = tot + F.binary_cross_entropy_with_logits(s, y, reduction='sum')
    return tot / (len(qs) * N)


def train(model, fx, regime, lr, seed):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed + (0 if regime == 'edge' else 7))
    seen, log, exposures = set(), [], 0
    for step in range(1, STEPS + 1):
        qs = batch(fx, regime, rng, seen)
        exposures += len(qs)
        loss = loss_on(model, fx, qs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, STEPS // 20) == 0 or step == STEPS:
            log.append([step, loss.item()])
    return log, len(seen), exposures


# ---------------------------------------------------------------- evaluation

def query_metrics(s, y):
    """s: (q, N) scores, y: (q, N) bool. Returns per-query dict lists for nonempty and empty queries."""
    pred = s > 0
    ne = y.any(1)
    out = {}
    tp = (pred & y).sum(1)
    npred, ny = pred.sum(1), y.sum(1)
    prec = np.where(npred > 0, tp / np.maximum(npred, 1), 0.)         # nothing predicted: precision 0
    rec = tp / np.maximum(ny, 1)
    f1 = np.where(tp > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.)
    exact = (pred == y).all(1)
    ap = np.full(len(s), np.nan)
    for q in np.flatnonzero(ne):
        order = np.argsort(-s[q], kind='stable')
        hits = y[q][order]
        ap[q] = float((np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)).mean())
    out['nonempty'] = {'precision': prec[ne], 'recall': rec[ne], 'f1': f1[ne], 'exact': exact[ne],
                       'ap': ap[ne], 'pred_size': npred[ne], 'oracle_size': ny[ne]}
    out['empty'] = {'rejected': (npred == 0)[~ne], 'false_candidates': npred[~ne]}
    return out


def entity_set_scores(T, seq, starts):
    """Diagnostic readout from the (R, N, N) edge table T (numpy)."""
    cur = np.zeros((len(starts), N), bool)
    cur[np.arange(len(starts)), starts] = True
    for h, r in enumerate(seq):
        S = T[RELS.index(r)]
        sc = np.where(cur[:, :, None], S[None], -np.inf).max(1)
        if h == len(seq) - 1:
            return sc
        cur = sc > 0
    raise AssertionError


def mean_or_none(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else None


def type_summary(m):
    ne, em = m['nonempty'], m['empty']
    d = {'n_nonempty': int(len(ne['f1'])), 'n_empty': int(len(em['rejected']))}
    for k in ('precision', 'recall', 'f1', 'exact', 'ap', 'pred_size', 'oracle_size'):
        d[k] = mean_or_none(ne[k]) if len(ne[k]) else None
    d['empty_rejection'] = mean_or_none(em['rejected']) if len(em['rejected']) else None
    d['empty_false_candidates'] = mean_or_none(em['false_candidates']) if len(em['rejected']) else None
    return d


def evaluate(model, fx):
    calls = {'latent_queries': 0, 'entity_set_queries': 0, 'candidates_scored': 0}
    with torch.no_grad():
        T = model.edge_table().numpy()
        X = None if model.kind == 'mlp' else model.codes()
        M = None if model.kind == 'mlp' else model.ops()
        per_type = {'latent': {}, 'entity_set': {}}
        raw = {}
        for k in (1, 2, 3, 4):
            for t in fx.types[k]:
                st, y = fx.oracle[t]
                es = T[RELS.index(t[0])][st] if k == 1 else entity_set_scores(T, t, st)
                calls['entity_set_queries'] += len(st)
                per_type['entity_set'][t] = type_summary(query_metrics(es, y))
                if model.kind != 'mlp':
                    s = model.latent([RELS.index(r) for r in t], torch.as_tensor(st), X, M).numpy()
                    calls['latent_queries'] += len(st)
                    calls['candidates_scored'] += len(st) * N
                    per_type['latent'][t] = type_summary(query_metrics(s, y))
                    raw[t] = s
                else:
                    raw[t] = es
                if k == 1 and model.kind == 'mlp':
                    per_type['latent'][t] = None
    special = {}
    for readout in ('latent', 'entity_set'):
        if readout == 'latent' and model.kind == 'mlp':
            special[readout] = None
            continue
        get = (lambda t: raw[t]) if readout == 'latent' else \
            (lambda t: entity_set_scores(T, t, fx.oracle[t][0]))
        sf, fs = get(('step', 'flip')), get(('flip', 'step'))
        st, ysf = fx.oracle[('step', 'flip')]
        _, yfs = fx.oracle[('flip', 'step')]
        elig = [i for i in range(len(st)) if ysf[i].any() and yfs[i].any() and ysf[i].sum() == 1 and yfs[i].sum() == 1
                and (ysf[i] != yfs[i]).any()]
        o = []
        for i in elig:
            e1, e2 = int(np.flatnonzero(ysf[i])[0]), int(np.flatnonzero(yfs[i])[0])
            o += [sf[i, e1] > sf[i, e2], fs[i, e2] > fs[i, e1]]
        ff = get(('flip', 'flip'))
        _, yff = fx.oracle[('flip', 'flip')]
        idel = [i for i in range(len(st)) if yff[i].sum() == 1 and yff[i, st[i]]]
        special[readout] = {
            'order_eligible': len(elig), 'order_starts': len(st), 'order_rate': mean_or_none(o),
            'order_exact_step_flip': mean_or_none([((sf[i] > 0) == ysf[i]).all() for i in elig]),
            'order_exact_flip_step': mean_or_none([((fs[i] > 0) == yfs[i]).all() for i in elig]),
            'identity_eligible': len(idel), 'identity_exact': mean_or_none([((ff[i] > 0) == yff[i]).all() for i in idel])}
    sim = similarity(model, fx, T)
    return per_type, special, sim, calls


def strata(fx, per_type):
    """Macro over types within (length, stratum, structured/likes)."""
    out = {}
    for t, m in per_type.items():
        if m is None:
            continue
        key = f'L{len(t)}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}'
        out.setdefault(key, []).append(m)
    res = {}
    for key, ms in out.items():
        res[key] = {'types': len(ms)}
        for k in ms[0]:
            if k.startswith('n_'):
                res[key][k] = int(sum(m[k] for m in ms))
            else:
                res[key][k] = mean_or_none([np.nan if m[k] is None else m[k] for m in ms])
    return res


def pearson(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(sps.spearmanr(x, y)[0])


def similarity(model, fx, T):
    P = 1 / (1 + np.exp(-T))                               # sigmoid probabilities
    A = np.stack([fx.A[r] for r in RELS])
    sub = {}
    excluded = {'empty_jaccard': 0, 'constant_profile': 0}
    for ri, r in enumerate(RELS):
        for direction in ('out', 'in'):
            c = DOM[r] if direction == 'out' else RNG_[r]
            other = members(RNG_[r] if direction == 'out' else DOM[r])
            ents = members(c)
            beh, orc = [], []
            for a, b in itertools.combinations(ents, 2):
                pa = P[ri, a, other] if direction == 'out' else P[ri, other, a]
                pb = P[ri, b, other] if direction == 'out' else P[ri, other, b]
                oa = A[ri, a, other] if direction == 'out' else A[ri, other, a]
                ob = A[ri, b, other] if direction == 'out' else A[ri, other, b]
                if not (oa | ob).any():
                    excluded['empty_jaccard'] += 1
                    continue
                p = pearson(pa, pb)
                if p is None:
                    excluded['constant_profile'] += 1
                    continue
                beh.append(p)
                orc.append((oa & ob).sum() / (oa | ob).sum())
            sub[f'{r}/{direction}'] = {'pairs': len(beh), 'spearman_vs_oracle_jaccard': spearman(beh, orc)}

    def profiles(Q):
        return np.concatenate([Q.transpose(1, 0, 2).reshape(N, -1), Q.transpose(2, 0, 1).reshape(N, -1)], 1)

    def nn_class(F_, metric):
        if metric == 'euclid':
            D = ((F_[:, None] - F_[None]) ** 2).sum(-1)
        else:
            Fn = F_ / np.maximum(np.linalg.norm(F_, axis=1, keepdims=True), 1e-12)
            D = -(Fn @ Fn.T)
        np.fill_diagonal(D, np.inf)
        return float((CLS[D.argmin(1)] == CLS).mean())

    typ = np.zeros_like(P)
    for ri, r in enumerate(RELS):
        typ[ri][np.ix_(members(DOM[r]), members(RNG_[r]))] = 1.
    beh_prof = profiles(P)
    rel_corr = [[pearson(P[i].ravel(), P[j].ravel()) for j in range(len(RELS))] for i in range(len(RELS))]
    out = {'substitutability': sub, 'excluded_pairs': excluded,
           'class_recovery_behaviour': nn_class(beh_prof, 'euclid'),
           'class_recovery_type_only': nn_class(profiles(typ), 'euclid'),
           'relation_score_correlation': rel_corr,
           'converse_behaviour': pearson(P[RELS.index('child')].ravel(), P[RELS.index('parent')].T.ravel()),
           'symmetry_behaviour': {r: pearson(P[RELS.index(r)].ravel(), P[RELS.index(r)].T.ravel())
                                  for r in ('flip', 'near')}}
    if model.kind != 'mlp':
        with torch.no_grad():
            M = model.ops().numpy()
            Xc = model.codes().numpy()
        nrm = lambda m: float(np.linalg.norm(m))
        ip, ic = RELS.index('parent'), RELS.index('child')
        out['converse_operator_error'] = nrm(M[ic] - M[ip].T) / nrm(M[ip])
        out['symmetry_operator_error'] = {r: nrm(M[RELS.index(r)] - M[RELS.index(r)].T) / nrm(M[RELS.index(r)])
                                          for r in ('flip', 'near')}
        if model.kind == 'bank-unit':
            Mf = M.reshape(len(RELS), -1)
            Mf = Mf / np.linalg.norm(Mf, axis=1, keepdims=True)
            agree = {}
            Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
            for ci, c in enumerate(CLASSES):
                ents = members(c)
                cos, bs = [], []
                for a, b in itertools.combinations(ents, 2):
                    p = pearson(beh_prof[a], beh_prof[b])
                    if p is None:
                        continue
                    cos.append(float(Xn[a] @ Xn[b]))
                    bs.append(p)
                agree[c] = spearman(cos, bs)
            out['geometry'] = {'class_recovery_code_cosine': nn_class(Xc, 'cosine'),
                               'code_cosine_vs_behaviour_spearman': agree,
                               'relation_operator_cosine': (Mf @ Mf.T).tolist()}
    return out


# ---------------------------------------------------------------- gate

def gate(st, sp):
    g = lambda k, f: (st.get(k) or {}).get(f)
    s = lambda k: g(k, 'f1')
    edge_f1, edge_rej = s('L1/edge/structured'), g('L1/edge/structured', 'empty_rejection')
    pre = edge_f1 is not None and edge_f1 >= .95 and edge_rej is not None and edge_rej >= .95
    checks = {'held2_f1': (s('L2/held2/structured'), .90)}
    for L in (3, 4):
        for strat in ('trained-adj', 'novel-adj'):
            checks[f'L{L}_{strat}_f1'] = (s(f'L{L}/{strat}/structured'), .80)
            checks[f'L{L}_{strat}_empty_rejection'] = (g(f'L{L}/{strat}/structured', 'empty_rejection'), .95)
    checks['held2_empty_rejection'] = (g('L2/held2/structured', 'empty_rejection'), .95)
    checks['order'] = (sp and sp['order_rate'], .95)
    checks['identity'] = (sp and sp['identity_exact'], .90)
    passed = {k: (v is not None and v >= th) for k, (v, th) in checks.items()}
    return {'precondition': pre, 'edge_f1': edge_f1, 'edge_empty_rejection': edge_rej,
            'checks': {k: v for k, (v, _) in checks.items()}, 'passed': passed,
            'composition_works': bool(pre and all(passed.values()))}


# ---------------------------------------------------------------- tasks

ARMS = ([(k, r, 4, 32) for k in ('bank-plain', 'bank-unit', 'bank-whiten', 'bank-block') for r in ('edge', 'path')] +
        [('bank-plain', r, K, d) for K, d in ((8, 32), (4, 16), (8, 16)) for r in ('edge', 'path')] +
        [('rescal', r, None, 32) for r in ('edge', 'path')] + [('mlp', 'edge', None, 32)])


def arm_name(kind, regime, K, d):
    return f'{kind}-K{K}-d{d}-{regime}' if K else f'{kind}-d{d}-{regime}'


def run(kind, regime, K, d, seed, lr, tag):
    torch.set_num_threads(1)
    ph = {}

    @contextlib.contextmanager
    def phase(name):
        w, c = time.perf_counter(), time.process_time()
        yield
        ph[name] = {'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c}
    with phase('generation'):
        fx = Fixture()
        model = Model(kind, K, d, seed)
    with phase('training'):
        log, distinct, exposures = train(model, fx, regime, lr, seed)
    with phase('evaluation'):
        per_type, special, sim, calls = evaluate(model, fx)
    with phase('save'):
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{tag}.pt'
        torch.save(model.state_dict(), ck)
    st = {'latent': strata(fx, per_type['latent']) if kind != 'mlp' else None,
          'entity_set': strata(fx, per_type['entity_set'])}
    res = {'arm': arm_name(kind, regime, K, d), 'kind': kind, 'regime': regime, 'K': K, 'd': d, 'seed': seed,
           'lr': lr, 'log': log, 'strata': st, 'special': special, 'similarity': sim,
           'per_type': {ro: {'/'.join(t): m for t, m in v.items()} for ro, v in per_type.items()},
           'gate': {ro: (gate(st[ro], special[ro]) if st[ro] else None) for ro in st},
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    params = sum(p.numel() for p in model.parameters())
    rt = {'phases': ph, 'optimizer_steps': STEPS, 'batch': BATCH, 'distinct_supervised_queries': distinct,
          'query_exposures': exposures, 'candidates_scored_training': exposures * N, 'evaluation_calls': calls,
          'parameters': params, 'parameter_bytes': params * 4, 'gradient_bytes': params * 4,
          'adam_moment_bytes': params * 8, 'checkpoint_bytes': ck.stat().st_size,
          'oracle_bytes_dense_bool': int(sum(y.nbytes for _, y in fx.oracle.values()) +
                                         sum(a.nbytes for a in fx.A.values())),
          'raw_training_examples_retained_on_disk': False}
    return res, rt


def task(t):
    w, c = time.perf_counter(), time.process_time()
    res, rt = run(*t)
    rt.update(wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {t[-1]}', flush=True)
    return t[-1], res, rt


def summarize(results):
    out = {}
    for arm in dict.fromkeys(r['arm'] for r in results.values()):
        rs = [r for r in results.values() if r['arm'] == arm]
        item = {}
        for ro in ('latent', 'entity_set'):
            if rs[0]['strata'][ro] is None:
                item[ro] = None
                continue
            keys = sorted(set().union(*[r['strata'][ro] for r in rs]))
            agg = {}
            for k in keys:
                agg[k] = {}
                for f in ('f1', 'exact', 'ap', 'empty_rejection'):
                    xs = [r['strata'][ro].get(k, {}).get(f) for r in rs]
                    xs = [x for x in xs if x is not None]
                    agg[k][f] = {'mean': float(np.mean(xs)), 'min': min(xs), 'max': max(xs)} if xs else None
            sp = {f: [r['special'][ro][f] for r in rs] for f in ('order_rate', 'identity_exact')}
            gs = [r['gate'][ro] for r in rs]
            mean_checks = {c: float(np.mean([g['checks'][c] if g['checks'][c] is not None else np.nan for g in gs]))
                           for c in gs[0]['checks']}
            item[ro] = {'strata': agg, 'special_seeds': sp,
                        'seed_verdicts': [g['composition_works'] for g in gs],
                        'precondition_seeds': [g['precondition'] for g in gs], 'mean_checks': mean_checks}
        out[arm] = item
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    ctx = __import__('multiprocessing').get_context('fork')
    selection = None
    sel_out = []
    if SMOKE:
        lr = SMOKE_LR
    else:
        stasks = [('rescal', 'edge', None, 32, SELECTION_SEED, x, f'select-lr{x:g}') for x in LRS]
        with ctx.Pool(workers, maxtasksperchild=1) as pool:
            sel_out = pool.map(DUR.durable(task, RUNS / 'done', '{6}'), stasks, chunksize=1)
        fits = {r['lr']: r['strata']['latent']['L1/edge/structured']['f1'] for _, r, _ in sel_out}
        best = max(fits.values())
        lr = min(x for x, f in fits.items() if f >= best - .005)
        selection = {'criterion': 'mean structured training-edge F1, rescal edge, seed 449; ties within 0.005 -> smaller',
                     'fits': {str(k): v for k, v in fits.items()}, 'chosen_lr': lr}
    tasks = [(k, r, K, d, s, lr, f'{arm_name(k, r, K, d)}-seed{s}') for k, r, K, d in ARMS for s in SEEDS]
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        out = pool.map(DUR.durable(task, RUNS / 'done', '{6}'), tasks, chunksize=1)
    results = DUR.roundtrip({k: r for k, r, _ in out})
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/durable.py', 'experiments/number_systems.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'scipy': sps.__name__ and __import__('scipy').__version__, 'os': platform.platform(),
          'cpu_model': next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                             if s.startswith('model name')), None),
          'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'blas_configuration': blas, 'torch_configuration': torch.__config__.show(),
          'seed_policy': f'seeds {SEEDS}; selection seed {SELECTION_SEED}; split seed {SPLIT_SEED}',
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for _, _, r in out + sel_out)),
          'selection': {k: r for k, _, r in sel_out}, 'tasks': {k: r for k, _, r in out},
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'whole_job_peak_memory_bytes': None, 'whole_job_peak_memory_reason': 'Only per-process ru_maxrss measured',
          'rss_convention': 'ru_maxrss in KiB per process'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'steps': STEPS, 'lr': lr, 'selection': selection,
                                                     'results': results}, sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    summary = summarize(results)
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    for arm, x in summary.items():
        lat = x['latent']
        print(arm, 'latent' if lat else 'entity-set',
              json.dumps({k: (None if v != v else round(v, 3)) for k, v in (lat or x['entity_set'])['mean_checks'].items()}),
              'pre', (lat or x['entity_set'])['precondition_seeds'], flush=True)


if __name__ == '__main__':
    main()
