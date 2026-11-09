"""Frozen contract: docs/set-operators-scaling-v1.md. How the dimension of a learned linear set code grows with n.

Usage: EV_WORKERS=5 .venv/bin/python -m experiments.set_scaling      (rerun to resume; stage 2 follows stage 1)
       EV_SMOKE=1 ... mechanics check and timing (seed 450, 200 updates, s in {1, 8}, forced stage-2 points)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import contextlib
import gzip
import io
import json
import math
import multiprocessing
import platform
import resource
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import relation_operator_space as V1
from experiments import set_operators as SO

ROOT, nc = X.ROOT, X.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-operators-scaling-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-scaling-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
SMOKE_STEPS = 200
LR, BATCH, K, MAXTRAIN = 1e-3, 64, 4, 8
EVAL_SEED, PROBE_SEED, STATS_SEED, SPLIT_SEED = 2032, 2033, 2034, 2031
PER_STRATUM, PROBE_STARTS, PROBE_SETS, CURVE_POINTS = 30, 24, 10, 8
RELS, DOM, RNG_, TRAIN2 = V1.RELS, V1.DOM, V1.RNG_, V1.TRAIN2
CLASSES, SIZES1 = V1.CLASSES, V1.SIZES
STRUCT = [r for r in RELS if r != 'likes']
STRATA = SO.STRATA
GRID = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
SCALES, FAMILIES = (1, 2, 4, 8), ('copies', 'grown')
T_MAIN, T_B = 16000, (4000, 64000)
N_REF = 86


def fixtures():
    return ['base'] + [f'{f}{s}' for f in FAMILIES for s in SCALES if s > 1]


def parse_fix(name):
    return ('copies', 1) if name == 'base' else (name.rstrip('0123456789'), int(name[len(name.rstrip('0123456789')):]))


# ---------------------------------------------------------------- fixture

class SFixture:
    def __init__(self, name):
        self.name = name
        self.family, self.s = parse_fix(name)
        s = self.s
        if self.family == 'copies':
            self.L, sizes = 3, (30 * s, 32 * s, 8 * s, 16 * s)
        else:
            self.L = 3 + int(round(math.log2(s)))
            self.tree_n = 2 ** (self.L + 1) - 1
            sizes = (2 * self.tree_n, 4 * 2 ** self.L, 2 ** self.L, 16 * s)
        self.sizes = dict(zip(CLASSES, sizes))
        self.start = dict(zip(CLASSES, np.cumsum((0,) + sizes[:-1]).tolist()))
        self.n = sum(sizes)
        self.A = self.build()
        if s == 1:
            A1, _ = V1.build_graph()
            assert all((A1[r] == self.A[r]).all() for r in RELS), 'fixture at s=1 differs from v1'
        self.types = {1: [(r,) for r in RELS], 2: V1.all_types(2), 3: V1.all_types(3), 4: V1.all_types(4)}
        self.held2 = [t for t in self.types[2] if t not in TRAIN2]
        self.oracle = {}
        cache = {}
        for k in (1, 2, 3, 4):
            for t in self.types[k]:
                st = self.members(DOM[t[0]])
                prev = cache[t[:-1]] if k > 1 else self.onehot(st)
                cur = image(self.A[t[-1]], prev)
                cache[t] = cur
                self.oracle[t] = (st, cur)

    def members(self, c):
        return np.arange(self.start[c], self.start[c] + self.sizes[c])

    def onehot(self, idx):
        S = np.zeros((len(idx), self.n), bool)
        S[np.arange(len(idx)), idx] = True
        return S

    def person(self, c, t, l, i):
        if self.family == 'copies':
            return self.start['people'] + 30 * c + 15 * t + (2 ** l - 1) + i
        return self.start['people'] + t * self.tree_n + (2 ** l - 1) + i

    def build(self):
        n, s = self.n, self.s
        A = {r: np.zeros((n, n), bool) for r in RELS}
        copies = range(s) if self.family == 'copies' else range(1)
        L = self.L
        leaves = []
        for c in copies:
            for t in range(2):
                for l in range(L):
                    for i in range(2 ** l):
                        for j in (2 * i, 2 * i + 1):
                            A['parent'][self.person(c, t, l, i), self.person(c, t, l + 1, j)] = True
                leaves += [self.person(c, t, L, i) for i in range(2 ** L)]
        A['child'] = A['parent'].T.copy()
        O, Pl, P = self.start['objects'], self.start['places'], self.start['positions']
        for k, p in enumerate(leaves):
            for j in (2 * k, 2 * k + 1):
                A['owns'][p, O + j] = True
        for j in range(self.sizes['objects']):
            A['made-in'][O + j, Pl + j // 4] = True
        cyc = [(P + 16 * c, 16) for c in range(s)] if self.family == 'copies' else [(P, 16 * s)]
        for base, m in cyc:
            for i in range(m):
                A['step'][base + i, base + (i + 1) % m] = True
                A['flip'][base + i, base + (-i) % m] = True
                A['near'][base + i, base + (i + 1) % m] = A['near'][base + i, base + (i - 1) % m] = True
        rng = np.random.default_rng(SPLIT_SEED)
        pe, ob = self.members('people'), self.members('objects')
        A['likes'][np.ix_(pe, ob)] = rng.random((len(pe), len(ob))) < 0.1 / s
        return A

    def window(self, c, rng):
        """Members of a window of class c matched to the s = 1 class; no random draw at s = 1."""
        m = self.members(c)
        if self.s == 1:
            return m
        k = SIZES1[CLASSES.index(c)]
        if self.family == 'copies':
            j = int(rng.integers(self.s))
            return m[k * j:k * (j + 1)]
        if c == 'people':
            per = 2 ** (self.L - 3)
            roots = np.sort(rng.choice(2 * per, 2, replace=False))
            out = []
            for r in roots:
                t, i = divmod(int(r), per)
                for q in range(4):
                    for idx in range(i * 2 ** q, (i + 1) * 2 ** q):
                        out.append(self.person(0, t, self.L - 3 + q, idx))
            return np.array(sorted(out))
        if c == 'objects':
            off = 4 * int(rng.integers(0, (len(m) - 32) // 4 + 1))
            return m[off:off + 32]
        if c == 'places':
            off = int(rng.integers(0, len(m) - 8 + 1))
            return m[off:off + 8]
        off = int(rng.integers(len(m)))
        return m[(off + np.arange(16)) % len(m)]

    def stratum(self, t):
        return V1.Fixture.stratum(self, t)


@lru_cache(maxsize=None)
def get_fixture(name):
    return SFixture(name)


def image(A, S):
    return (S.astype(np.float32) @ A.astype(np.float32)) > 0


def counts(A, S):
    return S.astype(np.float32) @ A.astype(np.float32)


def sample_set(rng, mem, size, n):
    size = min(size, len(mem))
    S = np.zeros(n, bool)
    if size:
        S[rng.choice(mem, size, replace=False)] = True
    return S


def eval_sets(fx, kind):
    """Fixed evaluation sets per relation (acquisition) and per chain type (set chains), by size stratum."""
    rng = np.random.default_rng(EVAL_SEED if kind == 'windowed' else [EVAL_SEED, 1])
    out = {}
    for t in [(r,) for r in RELS] + fx.held2 + fx.types[3]:
        out[t] = {}
        for st, (lo, hi) in STRATA.items():
            seen, sets = set(), []
            for _ in range(PER_STRATUM * 20):
                if len(sets) >= PER_STRATUM:
                    break
                size = int(rng.integers(lo, hi + 1))
                mem = fx.window(DOM[t[0]], rng) if kind == 'windowed' else fx.members(DOM[t[0]])
                S = sample_set(rng, mem, size, fx.n)
                if S.tobytes() not in seen:
                    seen.add(S.tobytes())
                    sets.append(S)
            out[t][st] = np.stack(sets)
    return out


# ---------------------------------------------------------------- model

class Model(nn.Module):
    def __init__(self, ops, d, seed, fx):
        super().__init__()
        self.ops_kind, self.d, self.n = ops, d, fx.n
        R, n = len(RELS), fx.n
        if ops == 'exact':
            q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
            Xc = q[:n].float()
            self.E = nn.Parameter(Xc, requires_grad=False)
            A = torch.tensor(np.stack([fx.A[r] for r in RELS]), dtype=torch.float32)
            self.M = nn.Parameter(torch.einsum('ni,rmn,mj->rij', Xc, A, Xc), requires_grad=False)
            self.beta = nn.Parameter(torch.tensor(-.5), requires_grad=False)
            return
        g_ent = torch.Generator().manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 100000)
        self.E = nn.Parameter(torch.randn(n, d, generator=g_ent) / d ** .5)
        self.beta = nn.Parameter(torch.tensor(0.))
        if ops == 'free':
            self.M = nn.Parameter(torch.randn(R, d, d, generator=gen) / d ** .5)
        else:
            self.B = nn.Parameter(torch.randn(K, d, d, generator=gen) / d ** .5)
            self.alpha = nn.Parameter(torch.randn(R, K, generator=gen) / K ** .5)

    def ops(self):
        if self.ops_kind in ('free', 'exact'):
            return self.M
        return torch.einsum('rk,kij->rij', self.alpha, self.B)

    def code(self, S):
        return torch.as_tensor(S, dtype=torch.float32) @ self.E

    def score(self, v):
        return v @ self.E.T + self.beta


# ---------------------------------------------------------------- training

def batch(fx, rng):
    """Windowed training batch; at s = 1 the random stream equals set operators v1's set-map batch."""
    rs, Ss = [], []
    for _ in range(BATCH):
        r = int(rng.integers(len(RELS)))
        size = int(rng.integers(0, MAXTRAIN + 1))
        mem = fx.window(DOM[RELS[r]], rng)
        Ss.append(sample_set(rng, mem, size, fx.n))
        rs.append(r)
    return np.array(rs), np.stack(Ss)


def loss_on(model, fx, rs, Ss, loss_kind):
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    Y = np.zeros_like(Ss)
    for i, (r, S) in enumerate(zip(rs, Ss)):
        idx = np.flatnonzero(S)
        if len(idx):
            Y[i] = fx.A[RELS[r]][idx].any(0)
    Ms = model.ops().unbind(0)          # one gradient write for all relations (indexing M[r] per group filled R full copies)
    v0 = model.code(Ss)
    parts = []
    for r in np.unique(rs):
        m = rs == r
        parts.append(v0[torch.as_tensor(m)] @ Ms[r].T)
    v = torch.cat(parts)
    y = torch.as_tensor(Y, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(model.score(v), y, reduction='none')
    n = fx.n
    if loss_kind == 'share':
        w = torch.where(y > 0, torch.tensor(1. / N_REF), torch.tensor((N_REF - 1) / (n - 1) / N_REF))
        tot = (w * bce).sum() / len(rs)
    else:
        tot = bce.sum() / (len(rs) * n)
    mp = ((v - model.code(Y).detach()) ** 2).sum(1) / model.d
    return tot + mp.mean(), Y


def fit(model, fx, loss_kind, steps, seed, probe):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng([seed, SO.FORMATS.index('set-map')])
    log, curve = [], []
    hashes = np.empty(steps * BATCH, np.int64)
    eval_keys, eval_hit = probe['eval_keys'], set()
    labels = targets = 0
    for step in range(1, steps + 1):
        rs, Ss = batch(fx, rng)
        for q, (r, S) in enumerate(zip(rs, Ss)):
            key = (RELS[r], S.tobytes())
            hashes[(step - 1) * BATCH + q] = hash(key)
            if key in eval_keys:
                eval_hit.add(key)
        loss, Y = loss_on(model, fx, rs, Ss, loss_kind)
        labels += BATCH * fx.n
        targets += int(Y.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, steps // 20) == 0 or step == steps:
            log.append([step, loss.item()])
        if step % max(1, steps // CURVE_POINTS) == 0 and len(curve) < CURVE_POINTS:
            curve.append({'step': step, **gate_probe(model, fx, probe)})
    return {'log': log, 'curve': curve, 'distinct_queries': int(len(np.unique(hashes))),
            'eval_overlap': len(eval_hit), 'labels': labels, 'positive_targets': targets,
            'exposures': steps * BATCH}


# ---------------------------------------------------------------- reads

def run_chain(model, M, fx, seq, S, forced=False):
    v = model.code(S)
    cur = S
    states, inter = [], []
    for h, r in enumerate(seq):
        inp = model.code(cur) if (forced and h > 0) else v
        v = inp @ M[RELS.index(r)].T
        cur = image(fx.A[r], cur)
        states.append(v)
        inter.append(cur)
    return model.score(v).numpy(), states, inter


def es_scores(T, fx, seq, starts):
    cur = fx.onehot(starts)
    for h, r in enumerate(seq):
        S = T[RELS.index(r)]
        sc = np.full((len(starts), fx.n), -np.inf, np.float32)
        for i in range(len(starts)):
            m = cur[i]
            if m.any():
                sc[i] = S[m].max(0)
        if h == len(seq) - 1:
            return sc
        cur = sc > 0


def summ(s, y):
    return V1.type_summary(V1.query_metrics(s, y))


def order_identity(raw, oracle_rows):
    sf, fs, ff = raw[('step', 'flip')], raw[('flip', 'step')], raw[('flip', 'flip')]
    st, ysf = oracle_rows[('step', 'flip')]
    _, yfs = oracle_rows[('flip', 'step')]
    _, yff = oracle_rows[('flip', 'flip')]
    elig = [i for i in range(len(st)) if ysf[i].sum() == 1 and yfs[i].sum() == 1 and (ysf[i] != yfs[i]).any()]
    o = []
    for i in elig:
        e1, e2 = int(np.flatnonzero(ysf[i])[0]), int(np.flatnonzero(yfs[i])[0])
        o += [sf[i, e1] > sf[i, e2], fs[i, e2] > fs[i, e1]]
    idel = [i for i in range(len(st)) if yff[i].sum() == 1 and yff[i, st[i]]]
    return {'order_eligible': len(elig), 'order_starts': len(st), 'order_rate': V1.mean_or_none(o),
            'identity_eligible': len(idel), 'identity_exact': V1.mean_or_none([((ff[i] > 0) == yff[i]).all() for i in idel])}


def strata_scalar(fx, d):
    acc = {}
    for t, v in d.items():
        if v is not None:
            acc.setdefault(f'L{len(t)}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}', []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def set_chain_strata(fx, sc):
    acc = {}
    for (t, st), m in sc.items():
        key = f'L{len(t)}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}/{st}'
        acc.setdefault(key, []).append(m)
    out = {}
    for key, ms in acc.items():
        out[key] = {ro: {f: V1.mean_or_none([np.nan if m[ro][f] is None else m[ro][f] for m in ms])
                         for f in ('f1', 'exact', 'ap', 'empty_rejection')} for ro in ms[0]}
        out[key]['types'] = len(ms)
    return out


def acquisition(model, M, fx, evs, strata=tuple(STRATA)):
    acq = {}
    for r in RELS:
        for st in strata:
            Ss = evs[(r,)][st]
            dec = model.score(model.code(Ss)).numpy()
            hop = model.score(model.code(Ss) @ M[RELS.index(r)].T).numpy()
            acq[f'{r}/{st}'] = {'decode': summ(dec, Ss), 'hop': summ(hop, image(fx.A[r], Ss)), 'n_sets': len(Ss)}
    return acq


def acquisition_gate(acq, singleton_strata):
    f1 = [acq[f'{r}/{st}']['hop']['f1'] for r in STRUCT for st in ('1', '2-8') if acq[f'{r}/{st}']['hop']['f1'] is not None]
    rej = [acq[f'{r}/{st}']['hop']['empty_rejection'] for r in STRUCT for st in ('0', '1', '2-8')
           if acq[f'{r}/{st}']['hop']['empty_rejection'] is not None]
    e = singleton_strata.get('L1/edge/structured', {})
    return {'edge_f1': e.get('f1'), 'edge_empty_rejection': e.get('empty_rejection'),
            'single_hop_set_f1': V1.mean_or_none(f1), 'single_hop_empty_rejection': V1.mean_or_none(rej)}


def chains(model, M, fx, rows, readouts):
    """Singleton chains for every type, restricted to oracle rows rows[cls] of each domain class."""
    per = {ro: {} for ro in readouts}
    raw, orc, bt, mg = {}, {}, {}, {}
    T = None
    if 'entity_set' in readouts:
        T = torch.stack([model.score(model.E @ M[r].T) for r in range(len(RELS))]).numpy()
    for k in (1, 2, 3, 4):
        for t in fx.types[k]:
            st, y = fx.oracle[t]
            idx = rows[DOM[t[0]]]
            st, y = st[idx], y[idx]
            S = fx.onehot(st)
            s, _, _ = run_chain(model, M, fx, t, S)
            per['latent'][t] = summ(s, y)
            raw[t], orc[t] = s, (st, y)
            if 'forced' in readouts:
                per['forced'][t] = summ(run_chain(model, M, fx, t, S, forced=True)[0], y)
            if 'entity_set' in readouts:
                per['entity_set'][t] = summ(T[RELS.index(t[0])][st] if k == 1 else es_scores(T, fx, t, st), y)
                ne = np.flatnonzero(y.any(1))
                bt[t] = V1.mean_or_none([SO.best_threshold_f1(s[i], y[i]) for i in ne]) if len(ne) else None
                mg[t] = V1.mean_or_none([float(s[i][y[i]].min() - s[i][~y[i]].max()) for i in ne]) if len(ne) else None
    out = {'strata': {ro: V1.strata(fx, v) for ro, v in per.items()}, 'special': order_identity(raw, orc)}
    if bt:
        out['best_threshold'] = strata_scalar(fx, bt)
        out['margin'] = strata_scalar(fx, mg)
        out['per_type_latent_f1'] = {'/'.join(t): m['f1'] for t, m in per['latent'].items()}
    return out


def set_chains(model, M, fx, evs, sizes, readouts, limit=None):
    sc = {}
    for t in fx.held2 + ([] if limit else fx.types[3]):
        for st in sizes:
            Ss = evs[t][st][:limit] if limit else evs[t][st]
            y = Ss
            for r in t:
                y = image(fx.A[r], y)
            m = {'latent': summ(run_chain(model, M, fx, t, Ss)[0], y)}
            if 'forced' in readouts:
                m['forced'] = summ(run_chain(model, M, fx, t, Ss, forced=True)[0], y)
            sc[(t, st)] = m
    return set_chain_strata(fx, sc)


def gate_values(acq_g, st, sp, set_f1):
    g = V1.gate(st, sp)
    vals = {'edge_f1': (acq_g['edge_f1'], .95), 'edge_empty_rejection': (acq_g['edge_empty_rejection'], .95),
            'single_hop_set_f1': (acq_g['single_hop_set_f1'], .95),
            'single_hop_empty_rejection': (acq_g['single_hop_empty_rejection'], .95)}
    th = {'held2_f1': .90, 'order': .95, 'identity': .90}
    for k, v in g['checks'].items():
        vals[k] = (v, th.get(k, .80 if k.endswith('_f1') else .95))
    vals['set_chain_f1'] = (set_f1, .90)
    return {k: v for k, (v, _) in vals.items()}, {k: t for k, (_, t) in vals.items()}


THRESH = None


def passes(vals):
    return {k: (v is not None and not (isinstance(v, float) and math.isnan(v)) and v >= THRESH[k]) for k, v in vals.items()}


def gate_probe(model, fx, probe):
    with torch.no_grad():
        M = model.ops()
        acq = acquisition(model, M, fx, probe['evs'], ('0', '1', '2-8'))
        ch = chains(model, M, fx, probe['rows'], ('latent',))
        sc = set_chains(model, M, fx, probe['evs'], ('2-8',), ('latent',), limit=PROBE_SETS)
    set_f1 = (sc.get('L2/held2/structured/2-8') or {}).get('latent', {}).get('f1')
    vals, _ = gate_values(acquisition_gate(acq, ch['strata']['latent']), ch['strata']['latent'], ch['special'], set_f1)
    margin = min((v - THRESH[k]) if v is not None and not math.isnan(v) else -1. for k, v in vals.items())
    return {'values': vals, 'limiting_margin': margin}


def still_improving(curve):
    if len(curve) < CURVE_POINTS:
        return None
    q = curve[-3:]                       # checkpoints at 6/8, 7/8, 8/8 of training
    rose = curve[-1]['limiting_margin'] - curve[-3]['limiting_margin'] > .01
    flips = any(len({passes(c['values'])[k] for c in q}) > 1 for k in q[0]['values'])
    return bool(rose or flips)


def geometry(Xc, fx):
    n, d = Xc.shape
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    G = Xn @ Xn.T
    off = ~np.eye(n, dtype=bool)
    sig = np.concatenate([np.concatenate([fx.A[r], fx.A[r].T], 1) for r in STRUCT], 1)
    _, inv = np.unique(np.packbits(sig, axis=1), axis=0, return_inverse=True)
    twin = (inv[:, None] == inv[None]) & off
    R = np.random.default_rng(0).standard_normal((n, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    GR = R @ R.T
    C = np.cov(Xc.T)
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    return {'rms_cosine': float(np.sqrt((G[off] ** 2).mean())), 'max_abs_cosine': float(np.abs(G[off]).max()),
            'mean_abs_cosine': float(np.abs(G[off]).mean()),
            'frame_bound': float(np.sqrt(max(n - d, 0) / (d * (n - 1)))),
            'random_rms_cosine': float(np.sqrt((GR[off] ** 2).mean())), 'random_max_abs_cosine': float(np.abs(GR[off]).max()),
            'fraction_pairs_above_0.3': float((np.abs(G[off]) > .3).mean()),
            'twin_pairs': int(twin.sum() // 2),
            'twin_mean_cosine': float(G[twin].mean()) if twin.any() else None,
            'nontwin_mean_cosine': float(G[off & ~twin].mean()),
            'participation_ratio': float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-30)),
            'code_norm_mean': float(np.linalg.norm(Xc, axis=1).mean())}


def residuals(model, M, fx):
    res = {'free': {1: [], 2: [], 3: []}, 'forced': {1: [], 2: [], 3: []}}
    zero = 0
    for t in fx.types[3]:
        if 'likes' in t:
            continue
        st, _ = fx.oracle[t]
        S = fx.onehot(st)
        for mode in ('free', 'forced'):
            _, states, inter = run_chain(model, M, fx, t, S, forced=(mode == 'forced'))
            for h in range(3):
                tgt = model.code(inter[h])
                nt = tgt.norm(dim=1)
                ok = nt > 0
                zero += int((~ok).sum())
                res[mode][h + 1] += ((states[h][ok] - tgt[ok]).norm(dim=1) / nt[ok]).tolist()
    return {m: {h: V1.mean_or_none(v) for h, v in d.items()} for m, d in res.items()}, zero


def evaluate(model, fx, evw, evm):
    out = {}
    with torch.no_grad():
        M = model.ops()
        full = {c: np.arange(fx.sizes[c]) for c in CLASSES}
        ch = chains(model, M, fx, full, ('latent', 'forced', 'entity_set'))
        out.update(ch)
        out['acquisition'] = {'windowed': acquisition(model, M, fx, evw)}
        out['set_chains'] = {'windowed': set_chains(model, M, fx, evw, ('2-8', '9-16'), ('latent', 'forced'))}
        if evm is not None:
            out['acquisition']['mixed'] = acquisition(model, M, fx, evm)
            out['set_chains']['mixed'] = set_chains(model, M, fx, evm, ('2-8', '9-16'), ('latent', 'forced'))
        out['residual'], out['residual_zero_targets_excluded'] = residuals(model, M, fx)
        out['geometry'] = geometry(model.E.detach().numpy().astype(np.float64), fx)
        out['beta'] = float(model.beta)
    acq_g = acquisition_gate(out['acquisition']['windowed'], ch['strata']['latent'])
    set_f1 = (out['set_chains']['windowed'].get('L2/held2/structured/2-8') or {}).get('latent', {}).get('f1')
    vals, _ = gate_values(acq_g, ch['strata']['latent'], ch['special'], set_f1)
    p = passes(vals)
    out['gate'] = {'values': vals, 'passed': p, 'all_pass': all(p.values())}
    return out


# ---------------------------------------------------------------- fixture-level reads (main process)

def set_statistics(fx, sets_by_rel):
    out = {}
    for r, Ss in sets_by_rel.items():
        ne = Ss.any(1)
        if not ne.any():
            continue
        C = counts(fx.A[r], Ss[ne])
        sizes = Ss[ne].sum(1)
        out[r] = {'merge_fraction': float((C >= 2).any(1).mean()), 'mean_image_over_input': float(((C > 0).sum(1) / sizes).mean()),
                  'max_multiplicity': int(C.max()), 'sets': int(ne.sum())}
    return out


def fixture_reads(fx):
    rng = np.random.default_rng([STATS_SEED, fx.s, FAMILIES.index(fx.family)])
    train = {}
    for r in RELS:
        Ss = []
        for _ in range(10000):
            size = int(rng.integers(0, MAXTRAIN + 1))
            Ss.append(sample_set(rng, fx.window(DOM[r], rng), size, fx.n))
        train[r] = np.stack(Ss)
    reads = {'n': fx.n, 'sizes': fx.sizes, 'training_sets': set_statistics(fx, train)}
    for kind in ('windowed', 'mixed'):
        ev = eval_sets(fx, kind)
        reads[f'eval_{kind}'] = set_statistics(fx, {r: np.concatenate([ev[(r,)][st] for st in STRATA]) for r in RELS})
        e = np.concatenate([ev[(r,)]['2-8'] for r in RELS])
        deg = sum(fx.A[r].sum(1) for r in RELS) / len(RELS)
        reads[f'cost_inputs_{kind}'] = {'mean_set_size_2_8': float(e.sum(1).mean()),
                                         'mean_sum_degree_2_8': float(np.mean([deg[S].sum() for S in e]))}
    chain = {}
    for k in (2, 3, 4):
        for t in fx.types[k]:
            st, _ = fx.oracle[t]
            cnt = fx.onehot(st).astype(np.float32)
            sizes, mult = [], 0
            for h, r in enumerate(t):
                cnt = cnt @ fx.A[r].astype(np.float32)
                if h < len(t) - 1:
                    sizes += (cnt > 0).sum(1).tolist()
                mult = max(mult, int(cnt.max()))
            key = f'L{k}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}'
            o = chain.setdefault(key, {'max_intermediate_size': 0, 'over_8': [], 'max_path_multiplicity': 0})
            o['max_intermediate_size'] = max(o['max_intermediate_size'], max(sizes))
            o['over_8'] += [x > MAXTRAIN for x in sizes]
            o['max_path_multiplicity'] = max(o['max_path_multiplicity'], mult)
    for o in chain.values():
        o['over_8_fraction'] = float(np.mean(o.pop('over_8')))
    reads['chains'] = chain
    return reads


# ---------------------------------------------------------------- tasks

def job_key(fix, ops, loss, d, T, seed):
    return f'{fix}-{ops}-{loss}-d{d}-T{T}-seed{seed}'


def run(job):
    torch.set_num_threads(1)
    fix, ops, loss_kind, d, T, seed = job
    ph = {}

    @contextlib.contextmanager
    def phase(name):
        w, c = time.perf_counter(), time.process_time()
        yield
        ph[name] = {'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c}
    with phase('generation'):
        fx = get_fixture(fix)
        evw = eval_sets(fx, 'windowed')
        evm = eval_sets(fx, 'mixed') if fx.s > 1 else None
        model = Model(ops, d, seed if ops != 'exact' else 0, fx)
        prng = np.random.default_rng(PROBE_SEED)
        rows = {c: np.sort(prng.choice(fx.sizes[c], min(PROBE_STARTS, fx.sizes[c]), replace=False)) for c in CLASSES}
        keys = {(r, S.tobytes()) for r in RELS for st in STRATA for S in evw[(r,)][st]}
        probe = {'evs': evw, 'rows': rows, 'eval_keys': keys}
    steps = 0 if ops == 'exact' else (SMOKE_STEPS if SMOKE else T)
    tr = {}
    if steps:
        with phase('training'):
            tr = fit(model, fx, loss_kind, steps, seed, probe)
    with phase('evaluation'):
        ev = evaluate(model, fx, evw, evm)
    with phase('save'):
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{job_key(*job)}.pt'
        torch.save(model.state_dict(), ck)
    res = {'fixture': fix, 'n': fx.n, 'ops': ops, 'loss': loss_kind, 'd': d, 'T_nominal': T, 'steps': steps,
           'seed': seed, 'd_at_least_n': d >= fx.n, **ev,
           'log': tr.get('log'), 'curve': tr.get('curve'),
           'still_improving': still_improving(tr['curve']) if tr else None,
           'eval_set_overlap_with_training': {'overlap': tr.get('eval_overlap'), 'total': len(probe['eval_keys'])},
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rt = {'phases': ph, 'optimizer_steps': steps, 'batch': BATCH, 'distinct_supervised_queries': tr.get('distinct_queries'),
          'distinct_queries_note': 'python hash of (relation, set bytes); nondeterministic across processes, collisions negligible',
          'query_exposures': tr.get('exposures'), 'candidate_labels': tr.get('labels'),
          'generated_positive_targets': tr.get('positive_targets'),
          'trainable_parameters': params, 'parameter_bytes': params * 4, 'gradient_bytes': params * 4,
          'adam_moment_bytes': params * 8, 'checkpoint_bytes': ck.stat().st_size,
          'gate_probe_points': len(tr.get('curve') or []), 'raw_training_examples_retained_on_disk': False}
    return res, rt


def task(job):
    w, c = time.perf_counter(), time.process_time()
    res, rt = run(job)
    rt.update(wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if rt['optimizer_steps']:
        rt['ms_per_update_including_probes'] = 1000 * rt['phases']['training']['cpu_seconds'] / rt['optimizer_steps']
    key = job_key(*job)
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


class Wrap:
    def __init__(self, done):
        self.done = done

    def __call__(self, job):
        path = Path(self.done) / f'{job_key(*job)}.json.gz'
        if path.exists():
            try:
                return DUR.load(path)
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        k, res, rt = task(job)
        DUR.fsync_path(ROOT / res['checkpoint']['file'])
        o = DUR.roundtrip((k, res, rt))
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


def grid(fix):
    n = get_fixture(fix).n if fix != 'base' else 86
    return [d for d in GRID if d <= 1.5 * n]


def stage1_jobs():
    jobs = []
    if SMOKE:
        for fix in ('base', 'copies8', 'grown8'):
            for d in (32, 512):
                if d in grid(fix):
                    jobs.append((fix, 'bank', 'std', d, T_MAIN, 450))
        jobs += [('base', 'bank', 'std', 32, T, 450) for T in T_B]
    else:
        jobs += [(fix, 'bank', 'std', d, T_MAIN, s) for fix in fixtures() for d in grid(fix) for s in SEEDS]
        jobs += [('base', 'bank', 'std', d, T, s) for d in (24, 32, 48, 64) for T in T_B for s in SEEDS]
    jobs += [(fix, 'exact', 'none', get_fixture(fix).n, 0, 0) for fix in fixtures()]
    return jobs


def t_ext(fix):
    return max(64000, 16000 * parse_fix(fix)[1])


def stage2_jobs(brackets):
    if SMOKE:
        return [('copies8', 'bank', 'std', 32, t_ext('copies8'), 450), ('grown8', 'free', 'std', 32, T_MAIN, 450),
                ('copies8', 'bank', 'share', 32, T_MAIN, 450)]
    jobs = []
    for fix, br in brackets.items():
        for d in br['points']:
            for s in SEEDS:
                jobs.append((fix, 'bank', 'std', d, t_ext(fix), s))
                jobs.append((fix, 'free', 'std', d, T_MAIN, s))
                if fix != 'base':
                    jobs.append((fix, 'bank', 'share', d, T_MAIN, s))
    return jobs


def cost(job):
    fix, ops, _, d, T, _ = job
    n = get_fixture(fix).n
    return (T or 1) * (d * d + n * d) + n * n * 50


def run_pool(jobs, workers):
    jobs = sorted(dict.fromkeys(jobs), key=cost, reverse=True)
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(Wrap(RUNS / 'done'), jobs, chunksize=1))


# ---------------------------------------------------------------- summary

def condition_table(results, fix, ops, loss, T):
    rows = {}
    for r in results.values():
        if (r['fixture'], r['ops'], r['loss'], r['T_nominal']) == (fix, ops, loss, T):
            rows.setdefault(r['d'], []).append(r)
    out = {}
    for d, rs in sorted(rows.items()):
        keys = rs[0]['gate']['values'].keys()
        mean = {k: V1.mean_or_none([np.nan if r['gate']['values'][k] is None else r['gate']['values'][k] for r in rs])
                for k in keys}
        p = passes(mean)
        out[d] = {'seeds': sorted(r['seed'] for r in rs), 'mean_values': mean, 'mean_pass': all(p.values()),
                  'failing_checks': [k for k, v in p.items() if not v],
                  'seed_passes': sum(r['gate']['all_pass'] for r in rs),
                  'still_improving_seeds': sum(bool(r['still_improving']) for r in rs),
                  'd_at_least_n': rs[0]['d_at_least_n']}
    return out


def d_star(table, need_seeds=None):
    ds = sorted(table)
    ok = [table[d]['mean_pass'] if need_seeds is None else table[d]['seed_passes'] >= need_seeds for d in ds]
    first = next((d for d, o in zip(ds, ok) if o), None)
    mono = None
    for i in range(len(ds) - 1, -1, -1):
        if ok[i]:
            mono = ds[i]
        else:
            break
    return {'monotone': mono, 'first': first, 'grid': ds, 'censored_above': mono is None,
            'all_pass': all(ok) if ok else False}


def bracket(fix, table):
    ds = d_star(table)
    g = ds['grid']
    if ds['monotone'] is None:
        n = get_fixture(fix).n
        below = [d for d in g if d < n]
        return {'points': below[-2:], 'd_lo': None, 'd_hi': None, 'censored': 'above', 'd_star': ds}
    i = g.index(ds['monotone'])
    lo = g[i - 1] if i > 0 else None
    return {'points': ([lo] if lo else []) + [ds['monotone']], 'd_lo': lo, 'd_hi': ds['monotone'],
            'censored': 'below' if lo is None else None, 'd_star': ds}


def growth(brackets, fam):
    f1, f8 = 'base', f'{fam}8'
    n1, n8 = get_fixture(f1).n, get_fixture(f8).n
    b1, b8 = brackets[f1], brackets[f8]
    L = math.log(n8 / n1)
    lo8 = b8['d_lo'] if b8['censored'] != 'above' else max(b8['points'])
    hi8 = b8['d_hi']
    lo1, hi1 = b1['d_lo'], b1['d_hi']
    b_lo = math.log(lo8 / hi1) / L if (lo8 and hi1) else None
    b_hi = math.log(hi8 / lo1) / L if (hi8 and lo1) else None          # None = unbounded above
    pts = []
    for s in SCALES:
        f = 'base' if s == 1 else f'{fam}{s}'
        b = brackets[f]
        if b['d_lo'] and b['d_hi']:
            pts.append((math.log(get_fixture(f).n), math.log(math.sqrt(b['d_lo'] * b['d_hi']))))
    slope = float(np.polyfit(*zip(*pts), 1)[0]) if len(pts) >= 2 else None
    ratio = (hi8 / n8) if hi8 else None
    if b_hi is not None and b_hi < .75:
        verdict = 'slower than n, ends at or below n/4' if (ratio is not None and ratio <= .25) else 'slower than n, not far below it'
    elif b_lo is not None and b_lo >= .75:
        verdict = 'close to proportional or faster'
    else:
        verdict = 'undetermined'
    return {'b_lo': b_lo, 'b_hi': b_hi, 'ls_slope_midpoints': slope, 'ls_points': len(pts),
            'd_star_s8_over_n': ratio, 'verdict': verdict}


def summarize(results, brackets):
    out = {'conditions': {}, 'brackets': brackets}
    conds = sorted({(r['fixture'], r['ops'], r['loss'], r['T_nominal']) for r in results.values() if r['ops'] != 'exact'})
    for c in conds:
        tab = condition_table(results, *c)
        out['conditions']['/'.join(map(str, c))] = {'table': tab, 'd_star': d_star(tab), 'd_star_3of4': d_star(tab, 3)}
    out['exact'] = {r['fixture']: {'all_pass': r['gate']['all_pass'], 'values': r['gate']['values']}
                    for r in results.values() if r['ops'] == 'exact'}
    if not SMOKE:
        out['growth'] = {fam: growth(brackets, fam) for fam in FAMILIES}
        rob = {}
        for fix, br in brackets.items():
            a = condition_table(results, fix, 'bank', 'std', T_MAIN)
            imp = [a[d]['still_improving_seeds'] for d in br['points'] if d in a]
            e = {}
            for name, c in (('C_extension', ('bank', 'std', t_ext(fix))), ('D_free', ('free', 'std', T_MAIN)),
                            ('E_share', ('bank', 'share', T_MAIN))):
                t = condition_table(results, fix, *c)
                e[name] = {d: {'A_pass': a[d]['mean_pass'] if d in a else None, 'pass': t[d]['mean_pass'],
                               'failing_checks': t[d]['failing_checks']} for d in br['points'] if d in t}
            lo = br['d_lo']
            rob[fix] = {**e, 'still_improving_at_bracket': imp,
                        'budget_limited': bool(any(x >= 2 for x in imp) or
                                               (lo is not None and e['C_extension'].get(lo, {}).get('pass')))}
        out['robustness'] = rob
        for name in ('D_free', 'E_share'):
            for fam in FAMILIES:
                hits = 0
                for fix in ['base'] + [f'{fam}{s}' for s in SCALES if s > 1]:
                    lo = brackets[fix]['d_lo']
                    e = rob[fix][name].get(lo) if lo else None
                    hits += bool(e and e['pass'] and e['A_pass'] is False)
                out.setdefault('robustness_rule', {})[f'{name}/{fam}'] = {'scales_passing_d_lo_where_A_fails': hits,
                                                                          'binds': hits >= 2}
        b = {T: condition_table(results, 'base', 'bank', 'std', T) for T in (4000, T_MAIN, 64000)}
        out['group_B'] = {str(T): {d: {k: tab[d][k] for k in ('mean_pass', 'failing_checks', 'seed_passes', 'still_improving_seeds')}
                              | {'single_hop_set_f1': tab[d]['mean_values']['single_hop_set_f1'],
                                 'held2_f1': tab[d]['mean_values']['held2_f1']}
                              for d in (24, 32, 48, 64) if d in tab} for T, tab in b.items()}
        ge = lambda v: v is not None and not math.isnan(v) and v >= .95
        mv = lambda T: b[T][32]['mean_values'] if 32 in b[T] else {}
        acq32 = [ge(mv(T).get('single_hop_set_f1')) and ge(mv(T).get('single_hop_empty_rejection'))
                 and ge(mv(T).get('edge_f1')) and ge(mv(T).get('edge_empty_rejection')) for T in (T_MAIN, 64000)]
        out['group_B']['d32_acquisition_pass_16k_64k'] = acq32
        out['group_B']['d32_training_length_verdict'] = (
            'training length' if any(acq32) else
            'not decided (still improving at 64k)' if b[64000].get(32, {}).get('still_improving_seeds') else
            'limit holds under this recipe at lr 1e-3')
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 5))
    out1 = run_pool(stage1_jobs(), workers)
    results = {k: r for k, r, _ in out1}
    brackets = {fix: bracket(fix, condition_table(results, fix, 'bank', 'std', T_MAIN)) for fix in fixtures()
                if condition_table(results, fix, 'bank', 'std', T_MAIN)}
    out2 = run_pool(stage2_jobs(brackets), workers)
    out = out1 + out2
    results = DUR.roundtrip({k: r for k, r, _ in out})
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    t_reads = time.perf_counter()
    reads = {fix: fixture_reads(get_fixture(fix)) for fix in fixtures()}
    reads_wall = time.perf_counter() - t_reads
    tasks = {k: r for k, _, r in out}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_operator_space.py', 'experiments/set_operators.py',
                                                              'experiments/durable.py', 'experiments/number_systems.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cpu_model': next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                             if s.startswith('model name')), None),
          'blas_configuration': blas, 'torch_configuration': torch.__config__.show(),
          'seed_policy': f'seeds {SEEDS}; split {SPLIT_SEED}; evaluation sets {EVAL_SEED} (mixed [{EVAL_SEED}, 1]); probe {PROBE_SEED}; '
                         f'set statistics {STATS_SEED}; exact construction seed 0',
          'wall_seconds': time.perf_counter() - t0, 'fixture_reads_wall_seconds': reads_wall,
          'stage_jobs': {'stage1': len(out1), 'stage2': len(out2)},
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values() if not r.get('resumed'))),
          'resumed_tasks': sum(bool(r.get('resumed')) for r in tasks.values()),
          'tasks': tasks,
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'whole_job_peak_memory_bytes': None, 'whole_job_peak_memory_reason': 'Only per-process ru_maxrss measured',
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    summary = DUR.roundtrip(summarize(results, brackets))
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(
        {'status': NAME, 'lr': LR, 'fixture_reads': reads, 'results': results}, sort_keys=True).encode()))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    for c, x in summary['conditions'].items():
        print(c, 'd*', x['d_star']['monotone'], {d: (v['mean_pass'], v['failing_checks'][:3]) for d, v in x['table'].items()}, flush=True)
    print('exact', {f: v['all_pass'] for f, v in summary['exact'].items()})
    print('brackets', {f: b['points'] for f, b in brackets.items()})
    for k in ('growth', 'group_B', 'robustness_rule'):
        if k in summary:
            print(k, json.dumps(summary[k])[:2000])


_, THRESH = gate_values({'edge_f1': 0, 'edge_empty_rejection': 0, 'single_hop_set_f1': 0, 'single_hop_empty_rejection': 0},
                        {}, {'order_rate': 0, 'identity_exact': 0}, 0)

if __name__ == '__main__':
    main()
