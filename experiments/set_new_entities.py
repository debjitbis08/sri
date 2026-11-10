"""New entities in a frozen set-operator space v1 (contract: docs/set-new-entities-v1.md).

A ninth copy of the copies8 world is folded into the frozen system: only the new entities' codes are trained, by the
base training loss on queries from the new copy plus 1/9 replay of old queries. Operators, decoder, thresholds, old
codes and the geometry-v1 type gates stay frozen. Reads separate placement (oracle types), type transfer (learned
gates) and correctness in the expanded world (retention of unaffected old queries; joining of changed ones).
Worlds:   detached (86 new entities) | attached (78; new objects made-in copy 0's places)
Told:     all | partial (child and near withheld)
Arms:     fold-in (main) | fold-in-bce | refit-copy7 (detached; rebuilding reference) | random-code (floor)
Phase 2:  sequential introduction of two new copies, both orders (main condition, detached, told all)

  EV_WORKERS=5 .venv/bin/python -m experiments.set_new_entities          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, main condition, 200 updates)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import json
import multiprocessing
import platform
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import set_scaling as SS
from experiments import set_converse as SC
from experiments import set_types as ST
from experiments import set_types_geometry as GEO

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-new-entities-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-new-entities-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
CONDS = ((384, 'std', 'main'),) if SMOKE else ((384, 'std', 'main'), (256, 'count', 'secondary'))
RELS, DOM, RNG_, CLASSES = SS.RELS, SS.DOM, SS.RNG_, SS.CLASSES
SIZE1 = dict(zip(CLASSES, SS.SIZES1))
STRUCT = tuple(r for r in RELS if r != 'likes')
WITHHELD = ('child', 'near')
T1 = 100 if SMOKE else 2250                 # verdict snapshot
T2 = 200 if SMOKE else 9000                 # extended read (fold-in only)
BATCH, LR, MAXSET, REPLAY, P_LIKES = SS.BATCH, SS.LR, SS.MAXTRAIN, 1 / 9, 0.1
INIT_STREAM, QUERY_STREAM, LIKES_STREAM, EVAL_STREAM = 2090, 2091, 2092, 2093
SETS = ST.SETS
WORLDS = ('detached', 'attached')
TOLD = ('all', 'partial')
ARMS = ('fold-in', 'fold-in-bce', 'refit-copy7', 'random-code')
GATE_RUNS = ROOT / 'runs' / 'set-types-geometry-v1'           # the frozen gates (never the smoke run's)
GATE_KINDS = {'resp': 'resp-shared-parsimony', 'code': 'code-shared-parsimony'}
IN = ('single', '2-8', '9-16')
OFF = ('off-single', 'off-sets')
CAP_SECONDS = 2 * 3600


# ---------------------------------------------------------------- expanded world

def add_copy(A, ent, c, place_copy, likes_sid):
    """Facts of copy c by the base generator's rules (experiments/set_scaling.py, SFixture.build); likes within copy."""
    P = lambda t, l, i: ent('people', c, 15 * t + (2 ** l - 1) + i)
    for t in range(2):
        for l in range(3):
            for i in range(2 ** l):
                for j in (2 * i, 2 * i + 1):
                    A['parent'][P(t, l, i), P(t, l + 1, j)] = True
    leaves = [P(t, 3, i) for t in range(2) for i in range(8)]
    for k, p in enumerate(leaves):
        for j in (2 * k, 2 * k + 1):
            A['owns'][p, ent('objects', c, j)] = True
    for j in range(32):
        A['made-in'][ent('objects', c, j), ent('places', place_copy, j // 4)] = True
    for i in range(16):
        A['step'][ent('positions', c, i), ent('positions', c, (i + 1) % 16)] = True
        A['flip'][ent('positions', c, i), ent('positions', c, (-i) % 16)] = True
        A['near'][ent('positions', c, i), ent('positions', c, (i + 1) % 16)] = True
        A['near'][ent('positions', c, i), ent('positions', c, (i - 1) % 16)] = True
    if likes_sid is not None:
        rng = np.random.default_rng([LIKES_STREAM, likes_sid])
        pe = [ent('people', c, i) for i in range(30)]
        ob = [ent('objects', c, j) for j in range(32)]
        A['likes'][np.ix_(pe, ob)] = rng.random((30, 32)) < P_LIKES


class World:
    """Base copies 0-7 followed by new copies (likes stream ids `new`, in index order). Class blocks are contiguous and
    copies are in order within a block, as in the base fixture. `attached`: new copies have no places; their objects are
    made-in copy 0's places."""

    def __init__(self, new=(), attached=False):
        self.base = b = SS.get_fixture('copies8')
        self.new, self.attached = tuple(new), attached
        self.ncopies = 8 + len(self.new)
        self.csize = {c: [SIZE1[c]] * 8 + [0 if (attached and c == 'places') else SIZE1[c]] * len(self.new)
                      for c in CLASSES}
        sizes = [sum(self.csize[c]) for c in CLASSES]
        self.start = dict(zip(CLASSES, np.cumsum((0,) + tuple(sizes[:-1])).tolist()))
        self.n = n = sum(sizes)
        self.cls = np.empty(n, dtype=object)
        self.copy = np.zeros(n, int)
        self.local = np.zeros(n, int)
        for c in CLASSES:
            off = self.start[c]
            for k, s in enumerate(self.csize[c]):
                self.cls[off:off + s], self.copy[off:off + s], self.local[off:off + s] = c, k, np.arange(s)
                off += s
        self.mask = {c: self.cls == c for c in CLASSES}
        self.old_idx = np.concatenate([self.start[c] + np.arange(8 * SIZE1[c]) for c in CLASSES])   # base index -> here
        A = {r: np.zeros((n, n), bool) for r in RELS}
        for r in RELS:
            A[r][np.ix_(self.old_idx, self.old_idx)] = b.A[r]
        self.A_base = {r: A[r].copy() for r in RELS}
        for j, sid in enumerate(self.new):
            add_copy(A, self.ent, 8 + j, 0 if attached else 8 + j, sid)
        A['child'] = A['parent'].T.copy()
        self.A = A
        self.fx = self                                                    # ST.true_run reads L.fx.A and L.mask

    def ent(self, c, copy, i):
        return self.start[c] + sum(self.csize[c][:copy]) + i

    def members(self, c, copies):
        return np.flatnonzero(self.mask[c] & np.isin(self.copy, copies))

    def onehot(self, idx):
        S = np.zeros((len(idx), self.n), bool)
        S[np.arange(len(idx)), idx] = True
        return S

    def base_view(self):
        return SimpleNamespace(fx=SimpleNamespace(A=self.A_base, n=self.n), mask=self.mask)


def check_generator():
    """add_copy reproduces every non-likes fact of base copy 7 (index pattern check)."""
    w = World()
    A = {r: np.zeros((w.n, w.n), bool) for r in RELS}
    add_copy(A, w.ent, 7, 7, None)
    A['child'] = A['parent'].T.copy()
    m = np.isin(w.copy, [7])
    for r in STRUCT:
        assert (A[r] == (w.A[r] & m[:, None] & m[None, :])).all(), r
    return True


# ---------------------------------------------------------------- frozen system over a world

class Sys:
    """The frozen base's executor interface (set_converse.Base) over world codes E; absent entities are never read."""

    def __init__(self, b, E, present):
        self.b, self.E, self.present = b, E, present
        self.M, self.tau, self.beta, self.decoder, self.d = b.M, b.tau, b.beta, b.decoder, b.d
        nrm = (E ** 2).sum(1)
        self.nrm = torch.where(torch.as_tensor(present), nrm, torch.ones_like(nrm))
        self.absent = torch.as_tensor(~present)

    def score(self, v):
        s = v @ self.E.T + self.beta if self.decoder == 'bias' else (v @ self.E.T) / self.nrm
        return s.masked_fill(self.absent, float('-inf'))

    def code(self, S):
        return torch.as_tensor(np.asarray(S), dtype=torch.float32) @ self.E

    def read(self, v, tau):
        return (self.score(v) > tau).numpy()

    def fwd(self, S, r):
        i = RELS.index(r)
        return self.read(self.code(S) @ self.M[i].T, self.tau[i])

    def tr_v(self, S, r):
        return self.code(S) @ self.M[RELS.index(r)]


def phi(b, X):
    return torch.stack([(X @ b.M[r].T).norm(dim=1) / X.norm(dim=1).clamp_min(1e-12) for r in range(len(RELS))], 1)


def response_z(b, E):
    """z with the base's all-entity statistics (as geometry v1's response_features); new entities do not change them."""
    p0 = phi(b, b.E)
    return (phi(b, E) - p0.mean(0)) / (p0.std(0) + 1e-9)


def load_gates(b, kind, d, loss, seed):
    key = f'copies8-d{d}-{loss}-{GATE_KINDS[kind]}-J8-seed{seed}'
    _, res, _ = DUR.load(GATE_RUNS / 'done' / f'{key}.json.gz')            # verifies the checkpoint hash
    ck = res['checkpoint']
    g = GEO.GeoGates(b, 'shared', 8, seed) if kind == 'resp' else ST.Gates(b, 'shared', 8, seed)
    g.load_state_dict(torch.load(ROOT / ck['file'], weights_only=True))
    g.eval()
    return g, ck


def executors(b, w, sysm, gates):
    """Oracle-type and learned-gate executors over the world's present entities."""
    pr = sysm.present
    out = {'oracle': ST.Typed(sysm, np.stack([w.mask[DOM[r]] & pr for r in RELS]),
                              np.stack([w.mask[RNG_[r]] & pr for r in RELS]))}
    with torch.no_grad():
        for kind, g in gates.items():
            if kind == 'resp':
                g.z = response_z(b, sysm.E)
                Gs, Gt = g()
            else:
                Gs, Gt = g(sysm.E)
            out[kind] = ST.Typed(sysm, (Gs >= .5).numpy() & pr, (Gt >= .5).numpy() & pr)
    return out


# ---------------------------------------------------------------- suites and evaluation

def draw(w, rng, c, lo, hi, count, copies):
    """Deduplicated sets of sizes lo..hi from one copy of class c (random among `copies`); the whole group if a copy's
    class is smaller than lo (as set_types.draw)."""
    have = [k for k in copies if w.csize[c][k] > 0]
    seen, sets = set(), []
    for _ in range(count * 100):
        if len(sets) >= count:
            break
        mem = w.members(c, have) if SIZE1[c] < lo else w.members(c, [int(rng.choice(have))])
        S = SS.sample_set(rng, mem, int(rng.integers(lo, hi + 1)), w.n)
        if S.tobytes() not in seen:
            seen.add(S.tobytes())
            sets.append(S)
    return np.stack(sets)


def tstr(ts):
    return '.'.join(r + ('~' if inv else '') for r, inv in ts)


def tparse(s):
    return [(x.rstrip('~'), x.endswith('~')) for x in s.split('.')]


CHAIN_TYPES = SC.chain_types(np.random.default_rng([EVAL_STREAM, 0]))


def group_suite(w, copies, stream):
    """Per-group suite: v1's strata restricted to `copies`; singles are all members of the group."""
    rng = np.random.default_rng(stream)
    items = []
    has = lambda c: len(w.members(c, copies)) > 0
    for r in RELS:
        for inv in (False, True):
            sc = ST.src_class(r, inv)
            if not has(sc):
                continue
            others = [c for c in CLASSES if c != sc and has(c)]
            tok = ((r, inv),)
            lab = lambda s: f'hop/{r}/{"conv" if inv else "fwd"}/{s}'
            items.append((tok, lab('single'), w.onehot(w.members(sc, copies))))
            for st, (lo, hi) in (('2-8', (2, 8)), ('9-16', (9, 16))):
                items.append((tok, lab(st), draw(w, rng, sc, lo, hi, SETS, copies)))
            items.append((tok, lab('off-single'), w.onehot(np.concatenate([w.members(c, copies) for c in others]))))
            items.append((tok, lab('off-sets'), np.concatenate([draw(w, rng, c, 2, 8, SETS, copies) for c in others])))
            mixed = []
            for _ in range(SETS):
                S = draw(w, rng, sc, 2, 7, 1, copies)[0].copy()
                o = others[int(rng.integers(len(others)))]
                S[rng.choice(w.members(o, copies), int(rng.integers(1, 3)), replace=False)] = True
                mixed.append(S)
            items.append((tok, lab('mixed'), np.stack(mixed)))
    l2, l3 = CHAIN_TYPES
    for ts in l2 + l3:
        dc = SC.tok_dom(ts[0])
        if not has(dc):
            continue
        items.append((ts, f'chain/{tstr(ts)}/single', w.onehot(w.members(dc, copies))))
        items.append((ts, f'chain/{tstr(ts)}/2-8', draw(w, rng, dc, 2, 8, SETS, copies)))
    return items


_OLD = {}


def old_suite(w):
    """v1's full suite (set_types.eval_suite on the base layout, same stream), mapped into the world's indexing."""
    if 'base' not in _OLD:
        _OLD['base'] = ST.eval_suite(ST.Layout(SS.get_fixture('copies8')))
    out = []
    for ts, start, S in _OLD['base']:
        X = np.zeros((len(S), w.n), bool)
        X[:, w.old_idx] = S
        out.append((ts, ST.label(ts, start), X))
    return out


def predict(ex, items):
    return [ST.run(ex, ts, S) for ts, _, S in items]


def truths(L, items):
    return [ST.true_run(L, ts, S) for ts, _, S in items]


def stats(items, preds, tru, sel=None):
    """set_types.evaluate's counters per label, from given predictions and truths, optionally on selected queries."""
    acc = {}
    for i, ((ts, lab, S), (ml, pred), (tml, y)) in enumerate(zip(items, preds, tru)):
        q = np.ones(len(S), bool) if sel is None else sel[i]
        if not q.any():
            continue
        ml, pred, tml, y = ml[q], pred[q], tml[q], y[q]
        a = acc.setdefault(lab, {k: 0 for k in ('queries', 'n_meaningless_truth', 'meaningless_hits', 'n_meaningful',
                                                'false_meaningless', 'n_meaningful_empty', 'meaningful_empty_correct',
                                                'n_nonempty')} | {'f1_sum': 0.})
        ne = ~tml & y.any(1)
        f1 = np.where(ml, 0., 2 * (pred & y).sum(1) / np.maximum(pred.sum(1) + y.sum(1), 1))
        em = ~tml & ~y.any(1)
        a['queries'] += int(len(tml))
        a['n_meaningless_truth'] += int(tml.sum())
        a['meaningless_hits'] += int((ml & tml).sum())
        a['n_meaningful'] += int((~tml).sum())
        a['false_meaningless'] += int((ml & ~tml).sum())
        a['n_meaningful_empty'] += int(em.sum())
        a['meaningful_empty_correct'] += int((~ml & ~pred.any(1))[em].sum())
        a['n_nonempty'] += int(ne.sum())
        a['f1_sum'] += float(f1[ne].sum())
    return acc


def hk(rels, starts, dirs=('fwd', 'conv')):
    return [f'hop/{r}/{d}/{s}' for r in rels for d in dirs for s in starts]


def chain_f1(st, keep):
    types = sorted({k.split('/')[1] for k in st if k.startswith('chain/')})
    v = [ST.pool(st, [f'chain/{t}/single', f'chain/{t}/2-8'])['nonempty_f1'] for t in types if keep(tparse(t))]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


no_likes = lambda ts: all(r != 'likes' for r, _ in ts)
cset = lambda ts: [r for r, inv in ts if inv][0] in ST.C_SET


def ok(v, lo=None, hi=None):
    return v is None or ((lo is None or v >= lo) and (hi is None or v <= hi))


def placement(st_new, st_cold):
    pn, pc = ST.pool(st_new, hk(STRUCT, IN)), ST.pool(st_cold, hk(STRUCT, IN))
    cn, cc = chain_f1(st_new, no_likes), chain_f1(st_cold, no_likes)
    near = lambda a, b_: a is None or b_ is None or a >= b_ - .03
    P1 = {'nonempty_f1': pn['nonempty_f1'], 'meaningful_empty': pn['meaningful_empty_correctness'],
          'cold_nonempty_f1': pc['nonempty_f1'], 'cold_meaningful_empty': pc['meaningful_empty_correctness']}
    P1['pass'] = bool(ok(P1['nonempty_f1'], .95) and ok(P1['meaningful_empty'], .95)
                      and near(P1['nonempty_f1'], P1['cold_nonempty_f1'])
                      and near(P1['meaningful_empty'], P1['cold_meaningful_empty']))
    P2 = {'chain_f1': cn, 'cold_chain_f1': cc}
    P2['pass'] = bool(ok(cn, .90) and near(cn, cc))
    likes = {g: ST.pool(s, hk(('likes',), IN)) for g, s in (('new', st_new), ('cold', st_cold))}
    implied = {r: ST.pool(st_new, hk((r,), IN))['nonempty_f1'] for r in WITHHELD}
    return {'P1': P1, 'P2': P2, 'likes': likes, 'implied': implied,
            'per_relation': {f'{r}/{d}': ST.pool(st_new, hk((r,), IN, (d,))) for r in RELS for d in ('fwd', 'conv')},
            'made-in_chains': chain_f1(st_new, lambda ts: any(r == 'made-in' for r, _ in ts))}


def typing(st):
    allr = [r for r in RELS if r != 'made-in']

    def vals(rels):
        i = ST.pool(st, hk(rels, IN))
        return {'meaningless_recall': ST.pool(st, hk(rels, OFF))['meaningless_recall'],
                'false_meaningless': i['false_meaningless'], 'meaningful_empty': i['meaningful_empty_correctness']}

    passes = lambda v: bool(ok(v['meaningless_recall'], .95) and ok(v['false_meaningless'], 0, .05)
                            and ok(v['meaningful_empty'], .95))
    T = {'all': vals(allr), 'likes': vals(['likes']), 'step': vals(['step'])}
    T['pass'] = all(passes(T[k]) for k in ('all', 'likes', 'step'))
    f1s = [ST.pool(st, hk(ST.C_SET, [s], ('conv',)))['nonempty_f1'] for s in IN]
    f1s = [x for x in f1s if x is not None]
    Cp = {'nonempty_f1': float(np.mean(f1s)) if f1s else None, 'chain_f1': chain_f1(st, cset),
          'meaningless_recall': ST.pool(st, hk(ST.C_SET, OFF, ('conv',)))['meaningless_recall'],
          'meaningful_empty': ST.pool(st, hk(ST.C_SET, IN, ('conv',)))['meaningful_empty_correctness']}
    Cp['pass'] = bool(ok(Cp['nonempty_f1'], .95) and ok(Cp['chain_f1'], .90) and ok(Cp['meaningless_recall'], .95)
                      and ok(Cp['meaningful_empty'], .95))
    md = {'source_off': ST.pool(st, hk(('made-in',), OFF, ('fwd',))), 'in_type': ST.pool(st, hk(('made-in',), IN))}
    return {'T': T, 'Cp': Cp, 'made-in': md, 'mixed': ST.pool(st, hk(RELS, ('mixed',)))}


def comps(c):
    return {'A_mr': c['A']['meaningless_recall'], 'A_fm': c['A']['false_meaningless'],
            'A_me': c['A']['meaningful_empty_correctness'],
            'B_mr': c['B']['meaningless_recall'], 'B_fm': c['B']['false_meaningless'],
            'B_me': c['B']['meaningful_empty_correctness'],
            'B47_fm': c['B_copies47']['false_meaningless'], 'B47_me': c['B_copies47']['meaningful_empty_correctness'],
            'C_f1': c['C']['nonempty_f1'], 'C_chain': c['C']['chain_f1'], 'C_mr': c['C']['meaningless_recall'],
            'C_me': c['C']['meaningful_empty_correctness']}


def retention(items, pre, post, tru_exp, tru_base, newmask):
    """Unaffected old queries (same truth in base and expanded graphs): prediction changes and A-C value changes."""
    unaff = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(tru_exp, tru_base)]
    ch, tot = 0, 0
    for u, (m0, p0), (m1, p1) in zip(unaff, pre, post):
        diff = (m0 != m1) | (p0 != p1).any(1)
        ch += int((diff & u).sum())
        tot += int(u.sum())
    c0 = comps(ST.criteria(stats(items, pre, tru_exp, unaff)))
    c1 = comps(ST.criteria(stats(items, post, tru_exp, unaff)))
    delta = {k: (None if c0[k] is None or c1[k] is None else c1[k] - c0[k]) for k in c0}
    frac = ch / tot if tot else None
    passes = ok(frac, 0, .01) and all(v is None or abs(v) <= .01 for v in delta.values())
    # new entities wrongly in old answers, against expanded truth
    fp = {}
    for (ts, lab, S), (m1, p1), (tml, y) in zip(items, post, tru_exp):
        key = lab.split('/')[1] if lab.startswith('hop/') else 'chain'
        wrong = (p1 & ~y)[:, newmask]
        f = fp.setdefault(key, [0, 0, 0])
        f[0] += len(S)
        f[1] += int(wrong.any(1).sum())
        f[2] += int(wrong.sum())
    fpr = {k: {'queries': v[0], 'queries_with_new_false_positive': v[1], 'new_false_positives': v[2]}
           for k, v in fp.items()}
    return {'unaffected_queries': tot, 'changed_fraction': frac, 'pre': c0, 'post': c1, 'delta': delta,
            'pass': bool(passes), 'false_positives': fpr}, unaff


def joining(items, post, tru_exp, unaff):
    """Changed old queries (truth gains new entities): F1 against expanded truth, hops and chains apart."""
    ch = [~u for u in unaff]
    st = stats(items, post, tru_exp, ch)
    hops = ST.pool(st, [k for k in st if k.startswith('hop/')])
    chains = ST.pool(st, [k for k in st if k.startswith('chain/')])
    n_h = sum(st[k]['n_nonempty'] for k in st if k.startswith('hop/'))
    n_c = sum(st[k]['n_nonempty'] for k in st if k.startswith('chain/'))
    J = {'hop_f1': hops['nonempty_f1'], 'chain_f1': chains['nonempty_f1'], 'hop_queries': n_h, 'chain_queries': n_c}
    J['pass'] = bool(ok(J['hop_f1'], .95) and ok(J['chain_f1'], .90))
    return J


def ranking(sysm, w, copies):
    """Calibration-free: single starts whose true answers all outscore every false present candidate."""
    out = {}
    with torch.no_grad():
        for r in STRUCT + ('likes',):
            for inv in (False, True):
                sc = ST.src_class(r, inv)
                mem = w.members(sc, copies)
                if not len(mem):
                    continue
                S = w.onehot(mem)
                v = sysm.tr_v(S, r) if inv else sysm.code(S) @ sysm.M[RELS.index(r)].T
                s = sysm.score(v).numpy()
                y = ST.truth_hop(w, r, inv, S)
                ne = y.any(1)
                if not ne.any():
                    continue
                lo = np.where(y, s, np.inf).min(1)
                hi = np.where(~y & sysm.present[None, :], s, -np.inf).max(1)
                out[f'{r}/{"conv" if inv else "fwd"}'] = float((lo > hi)[ne].mean())
    return out


def aliasing(b, w, E, fitted, frozen):
    X, O = E[fitted], E[frozen]
    cos = (X / X.norm(dim=1, keepdim=True)) @ (O / O.norm(dim=1, keepdim=True)).T
    best, j = cos.max(1)
    nn_ = frozen[j.numpy()]
    same_cls = w.cls[nn_] == w.cls[fitted]
    analog = same_cls & (w.local[nn_] == w.local[fitted])
    med = float(O.norm(dim=1).median())
    return {'median_norm_ratio': float(X.norm(dim=1).median()) / med,
            'norm_ratio_quantiles': np.quantile(X.norm(dim=1).numpy() / med, [0, .1, .5, .9, 1]).round(4).tolist(),
            'nearest_cos_quantiles': np.quantile(best.numpy(), [0, .1, .5, .9, 1]).round(4).tolist(),
            'nearest_same_class': float(same_cls.mean()), 'nearest_is_analog': float(analog.mean())}


def z_read(b, w, E, fitted):
    z = response_z(b, E)
    out = {}
    for c in CLASSES:
        f = fitted[w.cls[fitted] == c]
        if not len(f):
            continue
        old = w.old_idx[np.isin(w.old_idx, np.flatnonzero(w.mask[c]))]
        dlt = (z[f].mean(0) - z[old].mean(0)).numpy()
        out[c] = {'mean_difference': dlt.round(4).tolist(), 'max_abs_difference': float(np.abs(dlt).max()),
                  'old_within_class_sd': z[old].std(0).numpy().round(4).tolist()}
    return out


# ---------------------------------------------------------------- fold-in

class Problem:
    """What a fit needs: world, frozen world codes E0, fitted indices, the new copy, replay copies, told relations."""

    def __init__(self, b, w, E0, fitted, new_copy, old_copies, told):
        self.b, self.w, self.E0, self.fitted = b, w, E0, torch.as_tensor(fitted)
        self.fitted_np = fitted
        self.new_copy, self.old_copies = new_copy, list(old_copies)
        self.rels = [RELS.index(r) for r in RELS if told == 'all' or r not in WITHHELD]
        self.Af = torch.as_tensor(np.stack([w.A[r] for r in RELS]), dtype=torch.float32)


def batch(p, rng):
    rs, Ss = [], []
    for _ in range(BATCH):
        old = rng.random() < REPLAY
        c = p.old_copies[int(rng.integers(len(p.old_copies)))] if old else p.new_copy
        r = p.rels[int(rng.integers(len(p.rels)))]
        size = int(rng.integers(0, MAXSET + 1))
        Ss.append(SS.sample_set(rng, p.w.members(DOM[RELS[r]], [c]), size, p.w.n))
        rs.append(r)
    return np.array(rs), np.stack(Ss)


def loss_fn(p, E, rs, Ss, loss_kind, mapping):
    """The base training loss (set_scaling.loss_on, or set_count_target.loss_on_count) over the world's codes E."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    St = torch.as_tensor(Ss, dtype=torch.float32)
    v0 = St @ E
    parts, tg = [], []
    for r in np.unique(rs):
        m = torch.as_tensor(rs == r)
        parts.append(v0[m] @ p.b.M[r].T)
        tg.append(St[m] @ p.Af[r])
    v, Yc = torch.cat(parts), torch.cat(tg)
    y = (Yc > 0).float()
    bce = F.binary_cross_entropy_with_logits(v @ E.T + p.b.beta, y, reduction='none').sum() / (len(rs) * p.w.n)
    if not mapping:
        return bce
    tgt = Yc if loss_kind == 'count' else y
    mp = ((v - (tgt @ E).detach()) ** 2).sum(1) / p.b.d
    return bce + mp.mean()


def init_codes(p, stream):
    rng = np.random.default_rng(stream)
    return torch.tensor(rng.standard_normal((len(p.fitted_np), p.b.d)) / p.b.d ** .5, dtype=torch.float32)


def fold_in(p, stream, snaps, loss_kind, mapping):
    """Adam on the new codes only; returns {snapshot step: codes}, the loss log and timing."""
    X = nn.Parameter(init_codes(p, [INIT_STREAM] + stream))
    out = {0: X.detach().clone()} if 0 in snaps else {}
    if max(snaps) == 0:
        return out, [], 0.
    opt = torch.optim.Adam([X], lr=LR)
    rng = np.random.default_rng([QUERY_STREAM] + stream)
    log, t0 = [], time.perf_counter()
    for step in range(1, max(snaps) + 1):
        rs, Ss = batch(p, rng)
        E = p.E0.index_put((p.fitted,), X)
        loss = loss_fn(p, E, rs, Ss, loss_kind, mapping)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, T1 // 20) == 0 or step in snaps:
            log.append([step, float(loss)])
        if step in snaps:
            out[step] = X.detach().clone()
    return out, log, time.perf_counter() - t0


# ---------------------------------------------------------------- evaluation of one fitted system

def evaluate(b, w, gates, X, prob, groups, old_items, old_pre, old_tru, old_base):
    """All reads for fitted codes X. groups: {name: (items, truths, copies)}; 'new' and 'cold' always present.
    After a fit every entity of the world has a code."""
    E = prob.E0.index_put((prob.fitted,), X).detach()
    present = np.ones(w.n, bool)
    sysm = Sys(b, E, present)
    exs = executors(b, w, sysm, gates)
    out = {'groups': {}, 'retention': {}}
    gst = {}
    gpred = {}
    for g, (items, tru, _, _) in groups.items():
        gpred[g] = {k: predict(ex, items) for k, ex in exs.items()}
        gst[g] = {k: stats(items, gpred[g][k], tru) for k in exs}
    for g in groups:
        if g in ('cold', 'c0'):
            continue
        o = {'placement': placement(gst[g]['oracle'], gst['cold']['oracle']),
             'typing': {k: typing(gst[g][k]) for k in exs if k != 'oracle'},
             'typing_oracle': typing(gst[g]['oracle'])}
        out['groups'][g] = o
    out['groups']['cold'] = {'typing': {k: typing(gst['cold'][k]) for k in exs if k != 'oracle'}}
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    unaff_o = None
    for k in ('oracle', 'resp') + (('code',) if 'code' in exs else ()):
        post = predict(exs[k], old_items)
        r, unaff = retention(old_items, old_pre[k], post, old_tru, old_base, newmask)
        out['retention'][k] = r
        if k == 'oracle':
            unaff_o, post_o = unaff, post
    R_pass = out['retention']['oracle']['pass'] and out['retention']['resp']['pass']
    J = None
    if w.attached:                      # changed old queries: v1's suite plus the copy-0 group suite
        it0, tr0, _, tb0 = groups['c0']
        u0 = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(tr0, tb0)]
        J = joining(old_items + it0, post_o + gpred['c0']['oracle'], old_tru + tr0, unaff_o + u0)
    g0 = out['groups']['new']
    pl, ty = g0['placement'], g0['typing']['resp']
    out['criteria'] = {'P1': pl['P1']['pass'], 'P2': pl['P2']['pass'], 'T': ty['T']['pass'], 'Cp': ty['Cp']['pass'],
                       'R': bool(R_pass)} | ({'J': J['pass']} if J else {})
    out['joining'] = J
    out['ranking'] = {g: ranking(sysm, w, groups[g][2]) for g in ('new', 'cold')}
    frozen = np.setdiff1d(np.flatnonzero(present), prob.fitted_np)
    out['aliasing'] = aliasing(b, w, E, prob.fitted_np, frozen)
    out['z'] = z_read(b, w, E, prob.fitted_np)
    return out


def make_groups(w, spec):
    """spec: {name: copies}; suites on separate streams; truths in the expanded and the base graph."""
    groups = {}
    for i, (g, cp) in enumerate(spec.items()):
        items = group_suite(w, cp, [EVAL_STREAM, 1, i, *cp])
        groups[g] = (items, truths(w, items), cp, truths(w.base_view(), items))
    return groups


def old_reference(b, w, pre_sys, gates):
    items = old_suite(w)
    exs = executors(b, w, pre_sys, gates)
    pre = {k: predict(ex, items) for k, ex in exs.items()}
    return items, pre, truths(w, items), truths(w.base_view(), items)


# ---------------------------------------------------------------- tasks

def stream_of(world, told, arm):
    return [WORLDS.index(world) if world in WORLDS else 2, TOLD.index(told), ARMS.index(arm)]


def key_of(task):
    if task[0] == 'seq':
        _, d, loss, order, seed = task
        return f'd{d}-{loss}-seq-{order}-seed{seed}'
    if task[0] == 'fixed':
        _, d, loss, seed = task
        return f'd{d}-{loss}-fixed-seed{seed}'
    d, loss, world, told, arm, seed = task
    return f'd{d}-{loss}-{world}-{told}-{arm}-seed{seed}'


def setup(d, loss, seed):
    b = ST.base(loss, d, seed)
    gates, cks = {}, {}
    for kind in ('resp', 'code'):
        if kind == 'code' and d != 384:
            continue
        gates[kind], cks[kind] = load_gates(b, kind, d, loss, seed)
    return b, gates, cks


def new_world_problem(b, w, copy, told, prior=None):
    """Fit copy `copy` of world w; old entities (and earlier new copies, from `prior` codes) frozen."""
    E0 = torch.zeros(w.n, b.d)
    E0[torch.as_tensor(w.old_idx)] = b.E
    if prior is not None:
        for c, X in prior.items():
            E0[torch.as_tensor(np.flatnonzero(w.copy == c))] = X
    fitted = np.flatnonzero(w.copy == copy)
    old = [c for c in range(w.ncopies) if c != copy]
    return Problem(b, w, E0, fitted, copy, old, told)


def save_codes(key, step, X):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(X, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def fixed_job(d, loss, seed):
    """Base-world sanity (old suite under oracle and learned gates; compare with geometry v1) and the incoming
    margin read."""
    b, gates, cks = setup(d, loss, seed)
    w = World()
    sysm = Sys(b, b.E, np.ones(w.n, bool))
    items, pre, tru, _ = old_reference(b, w, sysm, gates)
    sanity = {k: comps(ST.criteria(stats(items, pre[k], tru))) for k in pre}
    margin = {}
    med = float(b.E.norm(dim=1).median())
    with torch.no_grad():
        for r in STRUCT + ('likes',):
            i = RELS.index(r)
            src = w.members(DOM[r], range(8))
            v = (b.E[src] @ b.M[i].T).norm(dim=1).numpy()
            nonempty = w.A[r][src].any(1)
            tau = float(b.tau[i])
            if b.decoder == 'bias':
                need = (tau - float(b.beta)) / np.maximum(v, 1e-12) / med         # minimum norm ratio needed
                kind = 'min_norm_ratio_needed'
            else:
                need = v / tau / med                                              # maximum norm ratio allowed
                kind = 'max_norm_ratio_allowed'
            margin[r] = {kind: {grp: (np.quantile(need[m], [0, .1, .5, .9, 1]).round(4).tolist() if m.any() else None)
                                for grp, m in (('empty_sources', ~nonempty), ('nonempty_sources', nonempty))}}
    return {'sanity': sanity, 'incoming_margin': margin, 'gate_checkpoints': cks, 'decoder': b.decoder,
            'tau': b.tau.tolist(), 'beta': float(b.beta), 'generator_check': check_generator()}, {}


def fit_job(d, loss, world, told, arm, seed, key):
    b, gates, cks = setup(d, loss, seed)
    if arm == 'refit-copy7':
        w = World()
        E0 = b.E.clone()
        fitted = np.flatnonzero(w.copy == 7)
        E0[torch.as_tensor(fitted)] = 0.
        prob = Problem(b, w, E0, fitted, 7, range(7), told)
        pre_sys = Sys(b, b.E, np.ones(w.n, bool))
        spec = {'new': [7], 'cold': list(range(7))}
    else:
        w = World((0,), attached=(world == 'attached'))
        prob = new_world_problem(b, w, 8, told)
        present = np.zeros(w.n, bool)
        present[w.old_idx] = True
        pre_sys = Sys(b, prob.E0, present)
        spec = {'new': [8], 'cold': list(range(8))} | ({'c0': [0]} if world == 'attached' else {})
    ph = {}
    t0 = time.perf_counter()
    groups = make_groups(w, spec)
    old_items, old_pre, old_tru, old_base = old_reference(b, w, pre_sys, gates)
    ph['suites_and_pre_introduction'] = time.perf_counter() - t0
    snaps = {'random-code': (0,), 'fold-in': (T1, T2)}.get(arm, (T1,))
    codes, log, tfit = fold_in(prob, [seed] + stream_of(world, told, arm), snaps, loss, arm != 'fold-in-bce')
    ph['fitting'] = tfit
    res = {'d': d, 'loss': loss, 'world': world, 'told': told, 'arm': arm, 'seed': seed, 'n_world': w.n,
           'n_fitted': int(len(prob.fitted_np)), 'base_checkpoint': b.ck, 'gate_checkpoints': cks,
           'log': log, 'snapshots': {}, 'codes': {}}
    t0 = time.perf_counter()
    for step, X in sorted(codes.items()):
        res['snapshots'][str(step)] = evaluate(b, w, gates, X, prob, groups, old_items, old_pre, old_tru, old_base)
        res['codes'][str(step)] = save_codes(key, step, X)
    ph['evaluation'] = time.perf_counter() - t0
    upd = max(snaps)
    rt = {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd if upd else None,
          'trainable_parameters': int(len(prob.fitted_np) * b.d), 'batch': BATCH,
          'old_suite_queries': int(sum(len(S) for _, _, S in old_items)),
          'group_suite_queries': {g: int(sum(len(S) for _, _, S in it)) for g, (it, _, _, _) in groups.items()}}
    return res, rt


def seq_job(d, loss, order, seed, key):
    """Two new copies with likes streams A = 0, B = 1. 'AB': A is the main fold-in fit (loaded), then B.
    'BA': B first, then A. Each step reads every new copy present."""
    b, gates, cks = setup(d, loss, seed)
    first, second = (0, 1) if order == 'AB' else (1, 0)
    ph, res = {}, {'d': d, 'loss': loss, 'order': order, 'seed': seed, 'steps': {}, 'codes': {}}
    t0 = time.perf_counter()
    w1 = World((first,))
    p1 = new_world_problem(b, w1, 8, 'all')
    if order == 'AB':
        main_key = key_of((d, loss, 'detached', 'all', 'fold-in', seed))
        _, mres, _ = DUR.load(RUNS / 'done' / f'{main_key}.json.gz')
        ck = mres['codes'][str(T1)]
        assert nc.sha256(ROOT / ck['file']) == ck['sha256']
        X1 = torch.load(ROOT / ck['file'], weights_only=True)
        res['first_from'] = ck
    else:
        c1, _, _ = fold_in(p1, [seed, 3, 1, 0], (T1,), loss, True)
        X1 = c1[T1]
        res['codes']['step1'] = save_codes(key + '-step1', T1, X1)
    ph['step1'] = time.perf_counter() - t0
    w2 = World((first, second))
    p2 = new_world_problem(b, w2, 9, 'all', prior={8: X1})
    t0 = time.perf_counter()
    c2, log, tfit = fold_in(p2, [seed, 3, 0 if order == 'AB' else 1, 1], (T1,), loss, True)
    X2 = c2[T1]
    ph['step2_fit'] = tfit
    res['codes']['step2'] = save_codes(key + '-step2', T1, X2)
    t0 = time.perf_counter()
    for step, (w, p, X, spec) in (('step1', (w1, p1, X1, {'new': [8], 'cold': list(range(8))})),
                                  ('step2', (w2, p2, X2, {'new': [9], 'first': [8], 'cold': list(range(8))}))):
        present = np.zeros(w.n, bool)
        present[np.flatnonzero(p.E0.abs().sum(1) > 0)] = True
        pre_sys = Sys(b, p.E0, present)
        groups = make_groups(w, spec)
        oi, op, ot, ob = old_reference(b, w, pre_sys, gates)
        res['steps'][step] = evaluate(b, w, gates, X, p, groups, oi, op, ot, ob)
    ph['evaluation'] = time.perf_counter() - t0
    res['log'] = log
    return res, {'phases_wall_seconds': ph, 'ms_per_update': 1000 * tfit / T1}


def job(task):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task)
    if task[0] == 'fixed':
        res, rt = fixed_job(*task[1:])
    elif task[0] == 'seq':
        res, rt = seq_job(*task[1:], key)
    else:
        res, rt = fit_job(*task, key)
    rt.update(wall_seconds=time.perf_counter() - w_, cpu_seconds=time.process_time() - c_,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


class Wrap:
    def __call__(self, task):
        path = RUNS / 'done' / f'{key_of(task)}.json.gz'
        if path.exists():
            try:
                k, res, rt = DUR.load(path)
                for ck in res.get('codes', {}).values():
                    if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                        raise ValueError('codes changed')
                return k, res, rt
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        if time.time() > DEADLINE:
            return key_of(task), None, {'skipped': 'cap'}
        k, res, rt = job(task)
        o = DUR.roundtrip((k, res, rt))
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


DEADLINE = time.time() + CAP_SECONDS


# ---------------------------------------------------------------- summary

def convergence(log, upto):
    """Relative loss change over the last 20% of training up to `upto`, from the logged points nearest 0.8 upto."""
    by = {st: l for st, l in log if st <= upto}
    if upto not in by:
        return None
    a = min(by, key=lambda st: abs(st - .8 * upto))
    ch = (by[upto] - by[a]) / by[a]
    return {'relative_change_last_20pct': ch, 'converged': bool(abs(ch) < .05)}


def outcome(per_seed):
    """per_seed: criteria dicts. Joint verdict over the same seeds, in order of precedence."""
    n = lambda keys: sum(all(c[k] for k in keys if k in c) for c in per_seed)
    if n(['P1']) < 3:
        return 'not placed'
    if n(['P1', 'R']) < 3:
        return 'placed, with interference'
    if n(['P1', 'R', 'P2', 'J']) < 3:
        return 'placed singly'
    if n(['P1', 'R', 'P2', 'J', 'T', 'Cp']) < 3:
        return 'placed, not typed'
    return 'new entities join'


def summarize(results):
    out = {'conditions': {}}
    for d, loss, role in CONDS:
        c = {'role': role, 'fixed': {s: results.get(key_of(('fixed', d, loss, s))) for s in SEEDS}, 'fits': {}}
        for world in WORLDS:
            for told in TOLD:
                for arm in ARMS:
                    if (arm == 'refit-copy7' and world != 'detached') or (arm == 'random-code' and told != 'all'):
                        continue
                    rs = [results.get(key_of((d, loss, world, told, arm, s))) for s in SEEDS]
                    if not all(rs):
                        continue
                    e = {}
                    for step in rs[0]['snapshots']:
                        per = [r['snapshots'][step]['criteria'] for r in rs]
                        e[step] = {'outcome': outcome(per), 'criteria_per_seed': per,
                                   'P1': [r['snapshots'][step]['groups']['new']['placement']['P1'] for r in rs],
                                   'P2': [r['snapshots'][step]['groups']['new']['placement']['P2'] for r in rs],
                                   'T': [r['snapshots'][step]['groups']['new']['typing']['resp']['T'] for r in rs],
                                   'Cp': [r['snapshots'][step]['groups']['new']['typing']['resp']['Cp'] for r in rs],
                                   'R_oracle': [{k: r['snapshots'][step]['retention']['oracle'][k]
                                                 for k in ('changed_fraction', 'delta', 'pass')} for r in rs],
                                   'R_resp': [{k: r['snapshots'][step]['retention']['resp'][k]
                                               for k in ('changed_fraction', 'delta', 'pass')} for r in rs],
                                   'J': [r['snapshots'][step]['joining'] for r in rs],
                                   'implied': [r['snapshots'][step]['groups']['new']['placement']['implied'] for r in rs],
                                   'likes': [r['snapshots'][step]['groups']['new']['placement']['likes'] for r in rs],
                                   'ranking_new': [r['snapshots'][step]['ranking']['new'] for r in rs],
                                   'aliasing': [r['snapshots'][step]['aliasing'] for r in rs]}
                        if 'code' in rs[0]['snapshots'][step]['groups']['new']['typing']:
                            e[step]['T_code'] = [r['snapshots'][step]['groups']['new']['typing']['code']['T'] for r in rs]
                    e['convergence'] = {step: [convergence(r['log'], int(step)) for r in rs]
                                        for step in rs[0]['snapshots'] if int(step) > 0}
                    c['fits'][f'{world}/{told}/{arm}'] = e
        out['conditions'][f'd{d}-{loss}'] = c
    seq = {o: [results.get(key_of(('seq', 384, 'std', o, s))) for s in SEEDS] for o in ('AB', 'BA')}
    out['sequential'] = {o: [None if r is None else {
        'step1_new': r['steps']['step1']['criteria'], 'step2_new': r['steps']['step2']['criteria'],
        'step2_first_placement': r['steps']['step2']['groups']['first']['placement']['P1'],
        'step1_placement': r['steps']['step1']['groups']['new']['placement']['P1'],
        'step2_new_placement': r['steps']['step2']['groups']['new']['placement']['P1'],
        'step2_first_typing': r['steps']['step2']['groups']['first']['typing']['resp']['T'],
        'step1_typing': r['steps']['step1']['groups']['new']['typing']['resp']['T']} for r in v] for o, v in seq.items()}
    return out


def run_pool(tasks, workers):
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=4) as pool_:
        return pool_.map(Wrap(), tasks, chunksize=1)


def main():
    w, c = time.perf_counter(), time.process_time()
    t1 = []
    for d, loss, role in CONDS:
        for s in SEEDS:
            t1.append(('fixed', d, loss, s))
            for world in WORLDS:
                for told in TOLD:
                    for arm in ARMS:
                        if (arm == 'refit-copy7' and world != 'detached') or (arm == 'random-code' and told != 'all'):
                            continue
                        t1.append((d, loss, world, told, arm, s))
    t1.sort(key=lambda t: 0 if t[0] == 'fixed' else -1 if t[4] == 'fold-in' else 1)   # long fits first
    workers = int(os.environ.get('EV_WORKERS', '5'))
    out = run_pool(t1, workers)
    t2 = [('seq', 384, 'std', o, s) for o in ('AB', 'BA') for s in SEEDS]
    out += run_pool(t2, workers)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True, default=float)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True, default=float) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_new_entities',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_types.py', 'experiments/set_converse.py',
                                                           'experiments/set_scaling.py',
                                                           'experiments/set_types_geometry.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt.get('cpu_seconds', 0) for rt in runtimes.values()),
        'workers': workers, 'torch_threads': 1, 'blas_threads': 1, 'dtype': 'float32',
        'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
        'cpu_count': os.cpu_count(), 'tasks': runtimes,
        'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'children_peak_rss_kib_max': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    for cond, cc in summary['conditions'].items():
        for k, e in cc['fits'].items():
            print(cond, k, {s: v['outcome'] for s, v in e.items() if s != 'convergence'},
                  [c_ for c_ in e[str(T1) if str(T1) in e else '0']['criteria_per_seed']])
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
