"""Learned relation types v1 (contract: docs/set-types-v1.md).

Source and target types are learned as gates read from frozen copies8 entity codes, with no type labels; applicability
is taught by example on five relations. Forward hops use the trained operators, converse hops the transpose; every hop
is decoded and re-encoded. Strict semantics: a hop on a nonempty set is meaningless if any member fails the source
gate; a meaningless hop makes the chain meaningless (built-in propagation); an empty input is applicable and empty.
Arms:
  untyped            no gates (the converse study's transpose)                               baseline
  shared-parsimony   shared pool of J unlabeled gates, soft selection per relation, gate mass  main (J = 8; 4, 16 check)
  shared             the same without gate mass
  private-parsimony  one source and one target gate per relation, gate mass
  private            the same without gate mass
  oracle-type        true class masks                                                         reference
Diagnostic (true labels, apart from the arms): linear class probes on the frozen codes.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_types          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, main condition, 200 updates)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import itertools
import json
import multiprocessing
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import set_scaling as SS
from experiments import set_converse as SC

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-types-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-types-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
CONDS = ((384, 'std', 'main'),) if SMOKE else ((384, 'std', 'main'), (256, 'count', 'secondary'))
RELS, DOM, RNG_, CLASSES = SS.RELS, SS.DOM, SS.RNG_, SS.CLASSES
TAUGHT = ('parent', 'child', 'owns', 'flip', 'near')
HELD_COVERED = ('likes', 'step')
HELD = HELD_COVERED + ('made-in',)
C_SET = ('step', 'owns', 'likes')
TRAIN_COPIES_HELD = (0, 1, 2, 3)
T = 200 if SMOKE else 2000
BATCH, LR, MAXSET, LAM, J_MAIN = 128, 1e-3, 8, 0.1, 8
K_SOFT = {'bias': 4.0, 'normwide': 40.0}
TRAINED = ('shared-parsimony', 'shared', 'private-parsimony', 'private')
J_CHECK = (4, 16)
TRAIN_STREAM, EVAL_STREAM = 2080, 2081
SETS, ILL_TYPES = 10, 30
CAP_SECONDS = 3600
# supervised query kinds: (relation, is_converse, gets_answer_facts, gets_applicability_negatives)
KINDS = ([(r, False, True, True) for r in TAUGHT] + [(r, True, False, True) for r in TAUGHT]
         + [(r, False, True, False) for r in HELD])


def src_class(r, inv):
    return RNG_[r] if inv else DOM[r]


def tgt_class(r, inv):
    return DOM[r] if inv else RNG_[r]


# ---------------------------------------------------------------- fixture helpers

class Layout:
    def __init__(self, fx):
        self.fx, self.n = fx, fx.n
        self.cls = np.empty(fx.n, dtype=object)
        self.copy = np.zeros(fx.n, int)
        for c in CLASSES:
            m = fx.members(c)
            self.cls[m] = c
            self.copy[m] = (m - fx.start[c]) // SS.SIZES1[CLASSES.index(c)]
        self.mask = {c: self.cls == c for c in CLASSES}

    def members(self, c, copies=None):
        m = self.fx.members(c)
        return m if copies is None else m[np.isin(self.copy[m], copies)]

    def window(self, c, rng, copies=None):
        k = SS.SIZES1[CLASSES.index(c)]
        j = int(rng.choice(copies if copies is not None else np.arange(self.fx.s)))
        m = self.fx.members(c)
        return m[k * j:k * (j + 1)]


def draw(L, rng, c, lo, hi, count, copies=None):
    """Deduplicated sets of sizes lo..hi from a window of c (restricted to copies); the whole copy group if too small."""
    seen, sets = set(), []
    k = SS.SIZES1[CLASSES.index(c)]
    for _ in range(count * 100):
        if len(sets) >= count:
            break
        mem = L.members(c, copies) if k < lo else L.window(c, rng, copies)
        S = SS.sample_set(rng, mem, int(rng.integers(lo, hi + 1)), L.n)
        if S.tobytes() not in seen:
            seen.add(S.tobytes())
            sets.append(S)
    return np.stack(sets)


def truth_hop(fx, r, inv, S):
    return SS.image(fx.A[r].T if inv else fx.A[r], S)


# ---------------------------------------------------------------- gates

class Gates(nn.Module):
    def __init__(self, b, kind, J, seed):
        super().__init__()
        torch.manual_seed(seed + 17)
        self.kind, self.J = kind, J
        d, R = b.d, len(RELS)
        if kind == 'shared':
            self.W = nn.Parameter(torch.randn(J, d) / d ** .5)
            self.bw = nn.Parameter(torch.zeros(J))
            self.sel_src = nn.Parameter(torch.zeros(R, J) + .01 * torch.randn(R, J))
            self.sel_tgt = nn.Parameter(torch.zeros(R, J) + .01 * torch.randn(R, J))
        else:
            self.Ws = nn.Parameter(torch.randn(R, d) / d ** .5)
            self.bs = nn.Parameter(torch.zeros(R))
            self.Wt = nn.Parameter(torch.randn(R, d) / d ** .5)
            self.bt = nn.Parameter(torch.zeros(R))

    def forward(self, E):
        """-> (source gates, target gates), each (R, n), for the forward direction of every relation."""
        if self.kind == 'shared':
            g = torch.sigmoid(E @ self.W.T + self.bw)                         # (n, J), recomputed every call
            return torch.softmax(self.sel_src, 1) @ g.T, torch.softmax(self.sel_tgt, 1) @ g.T
        return torch.sigmoid(self.Ws @ E.T + self.bs[:, None]), torch.sigmoid(self.Wt @ E.T + self.bt[:, None])


def directed(Gs, Gt, ri, inv):
    """Gates for the hop (r, inv): the converse swaps source and target by construction."""
    return (Gt[ri], Gs[ri]) if inv else (Gs[ri], Gt[ri])


def fit(b, L, gates, parsimony, seed):
    opt = torch.optim.Adam(gates.parameters(), lr=LR)
    rng = np.random.default_rng([TRAIN_STREAM, seed])
    k = K_SOFT[b.decoder]
    log = []
    for step in range(1, T + 1):
        Gs, Gt = gates(b.E)
        app_loss, ans_loss, n_app, n_ans = 0., 0., 0, 0
        kinds = [KINDS[int(i)] for i in rng.integers(len(KINDS), size=BATCH)]
        for (r, inv, facts, negatives) in [k_ for k_ in KINDS if k_ in kinds]:     # fixed order: reproducible
            cnt = sum(1 for x in kinds if x == (r, inv, facts, negatives))
            ri = RELS.index(r)
            sc = src_class(r, inv)
            copies = None if negatives else TRAIN_COPIES_HELD
            starts, labels = [], []
            for _ in range(cnt):
                c = CLASSES[int(rng.integers(len(CLASSES)))] if negatives else sc
                S = SS.sample_set(rng, L.window(c, rng, copies), int(rng.integers(1, MAXSET + 1)), L.n)
                starts.append(S)
                labels.append(c == sc)
            S, lab = np.stack(starts), np.array(labels)
            gs, gt = directed(Gs, Gt, ri, inv)
            St = torch.as_tensor(S, dtype=torch.float32)
            p_app = (St @ gs) / St.sum(1)
            app_loss = app_loss + F.binary_cross_entropy(p_app.clamp(1e-6, 1 - 1e-6),
                                                         torch.as_tensor(lab, dtype=torch.float32), reduction='sum')
            n_app += len(S)
            if facts and lab.any():
                Sa = S[lab]
                Y = torch.as_tensor(truth_hop(b.fx, r, inv, Sa), dtype=torch.float32)
                with torch.no_grad():
                    s = b.score(b.code(Sa) @ b.M[ri].T)
                p = torch.sigmoid(k * (s - b.tau[ri])) * gt
                ans_loss = ans_loss + F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), Y, reduction='none').mean(1).sum()
                n_ans += len(Sa)
        loss = app_loss / n_app + (ans_loss / n_ans if n_ans else 0.)
        mass = (Gs.mean() + Gt.mean()) / 2
        if parsimony:
            loss = loss + LAM * mass
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, T // 20) == 0:
            log.append([step, float(loss), float(mass)])
    return log


# ---------------------------------------------------------------- execution (hard)

class Typed:
    """Hard gates (R, n) bool for source and target, forward direction; None = untyped (always applicable)."""

    def __init__(self, b, src=None, tgt=None):
        self.b, self.src, self.tgt = b, src, tgt

    def hop(self, r, inv, S):
        """-> (meaningless (Q,) bool, answer (Q, n) bool)."""
        b, ri = self.b, RELS.index(r)
        ans = b.read(b.tr_v(S, r), b.tau[ri]) if inv else b.fwd(S, r)
        if self.src is None:
            return np.zeros(len(S), bool), ans
        gs, gt = (self.tgt[ri], self.src[ri]) if inv else (self.src[ri], self.tgt[ri])
        nonempty = S.any(1)
        meaningless = nonempty & (S & ~gs).any(1)
        ans = ans & gt & ~meaningless[:, None]
        return meaningless, ans


def run(ex, toks, S):
    ml = np.zeros(len(S), bool)
    cur = S
    for r, inv in toks:
        m, cur = ex.hop(r, inv, cur)
        ml |= m                                                               # built-in propagation
        cur = cur & ~ml[:, None]
    return ml, cur


def true_run(L, toks, S):
    ml = np.zeros(len(S), bool)
    cur = S
    for r, inv in toks:
        sc = src_class(r, inv)
        ml |= cur.any(1) & (cur & ~L.mask[sc]).any(1)
        cur = truth_hop(L.fx, r, inv, cur) & ~ml[:, None]
    return ml, cur


# ---------------------------------------------------------------- suite and evaluation

def eval_suite(L):
    rng = np.random.default_rng(EVAL_STREAM)
    fx, suite = L.fx, []
    groups = {'c03': (0, 1, 2, 3), 'c47': (4, 5, 6, 7)}
    for r in RELS:
        for inv in (False, True):
            sc = src_class(r, inv)
            others = [c for c in CLASSES if c != sc]
            tok = ((r, inv),)
            for g, cp in groups.items():
                suite.append((tok, f'single-{g}', fx.onehot(L.members(sc, cp))))
                for st, (lo, hi) in (('2-8', (2, 8)), ('9-16', (9, 16))):
                    suite.append((tok, f'{st}-{g}', draw(L, rng, sc, lo, hi, SETS, cp)))
            suite.append((tok, 'off-single', fx.onehot(np.concatenate([fx.members(c) for c in others]))))
            suite.append((tok, 'off-sets', np.concatenate([draw(L, rng, c, 2, 8, SETS) for c in others])))
            mixed = []
            for _ in range(SETS):
                S = draw(L, rng, sc, 2, 7, 1)[0].copy()
                o = others[int(rng.integers(len(others)))]
                S[rng.choice(fx.members(o), int(rng.integers(1, 3)), replace=False)] = True
                mixed.append(S)
            suite.append((tok, 'mixed', np.stack(mixed)))
    l2, l3 = SC.chain_types(rng)
    for ts in l2 + l3:
        suite.append((ts, 'chain-single', fx.onehot(fx.members(SC.tok_dom(ts[0])))))
        suite.append((ts, 'chain-2-8', draw(L, rng, SC.tok_dom(ts[0]), 2, 8, SETS)))
    toks = [(r, False) for r in RELS] + [(r, True) for r in RELS]
    ill = [ts for ts in itertools.product(toks, repeat=2) if SC.tok_rng(ts[0]) != SC.tok_dom(ts[1])]
    pick = sorted(rng.choice(len(ill), min(ILL_TYPES, len(ill)), replace=False))
    for j in pick:
        ts = ill[j]
        S = fx.onehot(fx.members(SC.tok_dom(ts[0])))
        mid = truth_hop(fx, ts[0][0], ts[0][1], S).any(1)
        if mid.any():
            suite.append((ts, 'ill-nonempty-mid', S[mid]))
        if (~mid).any():
            suite.append((ts, 'ill-empty-mid', S[~mid]))
    return suite


def label(ts, start):
    if len(ts) == 1:
        r, inv = ts[0]
        return f'hop/{r}/{"conv" if inv else "fwd"}/{start}'
    if start.startswith('ill'):
        return f'chain/{start}'
    conv = [r for r, inv in ts if inv][0]
    grp = 'cset' if conv in C_SET else 'made-in' if conv == 'made-in' else 'taught'
    return f'chain/{grp}/L{len(ts)}/{start[6:]}'


def evaluate(L, ex, suite):
    acc = {}
    for ts, start, S in suite:
        ml, pred = run(ex, ts, S)
        tml, y = true_run(L, ts, S)
        k = label(ts, start)
        a = acc.setdefault(k, {'tml': [], 'ml': [], 'f1': [], 'empty_ok': [], 'outcome': [], 'unique': set()})
        meaningful = ~tml
        a['tml'].append(tml)
        a['ml'].append(ml)
        ne = meaningful & y.any(1)
        f1 = np.where(ml, 0., 2 * (pred & y).sum(1) / np.maximum(pred.sum(1) + y.sum(1), 1))
        a['f1'].append(f1[ne])
        em = meaningful & ~y.any(1)
        a['empty_ok'].append((~ml & ~pred.any(1))[em])
        cat = lambda m_, p_: np.where(m_, 0, np.where(p_.any(1), 2, 1))
        a['outcome'].append(np.where(cat(tml, y) == 2, (cat(ml, pred) == 2) & (pred == y).all(1), cat(ml, pred) == cat(tml, y)))
        a['unique'].update(s.tobytes() for s in S)
    out = {}
    cc = lambda x: np.concatenate(x) if x else np.zeros(0)
    for k, a in sorted(acc.items()):
        tml, ml = cc(a['tml']), cc(a['ml'])
        f1, eo = cc(a['f1']), cc(a['empty_ok'])
        out[k] = {'queries': int(len(tml)), 'unique_starts': len(a['unique']),
                  'n_meaningless_truth': int(tml.sum()), 'meaningless_hits': int((ml & tml).sum()),
                  'n_meaningful': int((~tml).sum()), 'false_meaningless': int((ml & ~tml).sum()),
                  'n_meaningful_empty': int(len(eo)), 'meaningful_empty_correct': int(eo.sum()),
                  'n_nonempty': int(len(f1)), 'f1_sum': float(f1.sum()),
                  'outcome_accuracy': float(cc(a['outcome']).mean())}
    return out


def timing(L, ex, reps=30, batch=256):
    """Typed converse hop on a batch of 256 sets (gates prebuilt), median and quartiles in ms."""
    rng = np.random.default_rng(0)
    S = np.stack([SS.sample_set(rng, L.window('objects', rng), 4, L.n) for _ in range(batch)])
    ts = []
    for i in range(reps + 5):
        t0 = time.perf_counter()
        ex.hop('owns', True, S)
        if i >= 5:
            ts.append(1000 * (time.perf_counter() - t0))
    return {'batch': batch, 'repeats': reps, 'warmup': 5,
            'hop_and_read_ms_q25_q50_q75': [float(np.percentile(ts, q)) for q in (25, 50, 75)],
            'includes': 'converse hop, read and gating with cached gate masks; CPU float32, one thread'}


def hard_gates(gates, b):
    with torch.no_grad():
        Gs, Gt = gates(b.E)
    return (Gs >= .5).numpy(), (Gt >= .5).numpy()


def oracle_gates(L):
    src = np.stack([L.mask[DOM[r]] for r in RELS])
    tgt = np.stack([L.mask[RNG_[r]] for r in RELS])
    return src, tgt


def gate_reads(gates, src, tgt):
    """Agreement over all entities between every pair of directed gates, and slot use (shared pools)."""
    names, G = [], []
    for i, r in enumerate(RELS):
        names += [f'{r}/source', f'{r}/target']
        G += [src[i], tgt[i]]
    G = np.stack(G)
    agree = (G[:, None, :] == G[None, :, :]).mean(2)
    out = {'names': names, 'agreement': np.round(agree, 4).tolist(), 'gate_sizes': G.sum(1).tolist()}
    if gates is not None and gates.kind == 'shared':
        out['selection_source'] = torch.softmax(gates.sel_src, 1).detach().numpy().round(4).tolist()
        out['selection_target'] = torch.softmax(gates.sel_tgt, 1).detach().numpy().round(4).tolist()
    return out


def probe(b, L, seed):
    """Diagnostic with true class labels: one-vs-rest logistic probes on the frozen codes."""
    out = {}
    E = b.E
    for split in ('all', 'c03->c47'):
        tr = np.ones(L.n, bool) if split == 'all' else np.isin(L.copy, TRAIN_COPIES_HELD)
        te = tr if split == 'all' else ~tr
        res = {}
        for c in CLASSES:
            torch.manual_seed(seed)
            w, bb = torch.zeros(b.d, requires_grad=True), torch.zeros(1, requires_grad=True)
            y = torch.as_tensor(L.mask[c], dtype=torch.float32)
            opt = torch.optim.Adam([w, bb], lr=1e-2)
            idx = torch.as_tensor(np.flatnonzero(tr))
            for _ in range(1500):
                lo = E[idx] @ w + bb
                loss = F.binary_cross_entropy_with_logits(lo, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                pr = ((E @ w + bb) > 0).numpy()
            res[c] = {'train_accuracy': float((pr[tr] == L.mask[c][tr]).mean()),
                      'test_accuracy': float((pr[te] == L.mask[c][te]).mean())}
        out[split] = res
    return out


# ---------------------------------------------------------------- tasks

_BASES = {}


def base(loss, d, seed):
    k = (loss, d, seed)
    if k not in _BASES:
        _BASES.clear()
        _BASES[k] = SC.Base(loss, d, seed)
    return _BASES[k]


def job(task):
    torch.set_num_threads(1)
    d, loss, arm, J, seed = task
    w, c = time.perf_counter(), time.process_time()
    ph = {}
    t0 = time.perf_counter()
    b = base(loss, d, seed)
    L = Layout(b.fx)
    suite = eval_suite(L)
    ph['load_calibrate_suite'] = time.perf_counter() - t0
    res = {'d': d, 'loss': loss, 'arm': arm, 'J': J, 'seed': seed, 'base_checkpoint': b.ck, 'calibration': b.cal,
           'decoder': b.decoder}
    rt = {}
    if arm == 'fixed':
        res['arms'] = {}
        for a, ex in (('untyped', Typed(b)), ('oracle-type', Typed(b, *oracle_gates(L)))):
            t1 = time.perf_counter()
            res['arms'][a] = evaluate(L, ex, suite)
            ph[f'evaluation_{a}'] = time.perf_counter() - t1
            rt[f'timing_{a}'] = timing(L, ex)
        t1 = time.perf_counter()
        res['probe'] = probe(b, L, seed)
        ph['probe'] = time.perf_counter() - t1
    else:
        gates = Gates(b, 'shared' if arm.startswith('shared') else 'private', J, seed)
        params = sum(p.numel() for p in gates.parameters())
        t1 = time.perf_counter()
        log = fit(b, L, gates, arm.endswith('parsimony'), seed)
        ph['training'] = time.perf_counter() - t1
        src, tgt = hard_gates(gates, b)
        t1 = time.perf_counter()
        res['strata'] = evaluate(L, Typed(b, src, tgt), suite)
        ph['evaluation'] = time.perf_counter() - t1
        res['gates'] = gate_reads(gates, src, tgt)
        res['log'] = log
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{key_of(task)}.pt'
        torch.save(gates.state_dict(), ck)
        res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
        rt['timing'] = timing(L, Typed(b, src, tgt))
        rt.update(trainable_parameters=params, parameter_bytes=4 * params, adam_moment_bytes=8 * params,
                  optimizer_steps=T, batch=BATCH, ms_per_update=1000 * ph['training'] / T)
    rt.update(phases_wall_seconds=ph, wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {key_of(task)} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key_of(task), res, rt


def key_of(task):
    d, loss, arm, J, seed = task
    return f'copies8-d{d}-{loss}-{arm}' + (f'-J{J}' if arm.startswith('shared') else '') + f'-seed{seed}'


class Wrap:
    def __call__(self, task):
        path = RUNS / 'done' / f'{key_of(task)}.json.gz'
        if path.exists():
            try:
                return DUR.load(path)
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        if time.time() > DEADLINE:
            return key_of(task), None, {'skipped': 'cap'}
        k, res, rt = job(task)
        if res.get('checkpoint'):
            DUR.fsync_path(ROOT / res['checkpoint']['file'])
        o = DUR.roundtrip((k, res, rt))
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


DEADLINE = time.time() + CAP_SECONDS


# ---------------------------------------------------------------- summary

def pool(st, keys):
    tot = {}
    for k in keys:
        if k in st:
            for f, v in st[k].items():
                if f not in ('outcome_accuracy', 'unique_starts'):
                    tot[f] = tot.get(f, 0) + v
    g = lambda a, b_: tot.get(a, 0) / tot[b_] if tot.get(b_) else None
    return {'meaningless_recall': g('meaningless_hits', 'n_meaningless_truth'),
            'false_meaningless': g('false_meaningless', 'n_meaningful'),
            'meaningful_empty_correctness': g('meaningful_empty_correct', 'n_meaningful_empty'),
            'nonempty_f1': g('f1_sum', 'n_nonempty')}


IN_TYPE = [f'{s}-{g}' for s in ('single', '2-8', '9-16') for g in ('c03', 'c47')]
OFF = ('off-single', 'off-sets')


def hop_keys(rels, starts, dirs=('fwd', 'conv')):
    return [f'hop/{r}/{dr}/{s}' for r in rels for dr in dirs for s in starts]


def criteria(st):
    A = {**pool(st, hop_keys(TAUGHT, OFF)), **{k: v for k, v in pool(st, hop_keys(TAUGHT, IN_TYPE)).items()
                                               if k != 'meaningless_recall'}}
    B = {**pool(st, hop_keys(HELD_COVERED, OFF)), **{k: v for k, v in pool(st, hop_keys(HELD_COVERED, IN_TYPE)).items()
                                                     if k != 'meaningless_recall'}}
    B_c47 = {k: v for k, v in pool(st, hop_keys(HELD_COVERED, [f'{s}-c47' for s in ('single', '2-8', '9-16')])).items()
             if k != 'meaningless_recall'}
    f1s = [pool(st, hop_keys(C_SET, [f'{s}-{g}' for g in ('c03', 'c47')], ('conv',)))['nonempty_f1']
           for s in ('single', '2-8', '9-16')]
    chain_keys = [k for k in st if k.startswith('chain/cset/')]
    Cv = {'nonempty_f1': float(np.mean(f1s)),
          'chain_f1': float(np.mean([pool(st, [k])['nonempty_f1'] for k in chain_keys if pool(st, [k])['nonempty_f1'] is not None])),
          'meaningless_recall': pool(st, hop_keys(C_SET, OFF, ('conv',)))['meaningless_recall'],
          'meaningful_empty_correctness': pool(st, hop_keys(C_SET, IN_TYPE, ('conv',)))['meaningful_empty_correctness']}
    ok = lambda v, lo, hi=None: v is None or (v >= lo if hi is None else v <= hi)
    passA = ok(A['meaningless_recall'], .95) and ok(A['false_meaningless'], 0, .05) and ok(A['meaningful_empty_correctness'], .95)
    passB = (ok(B['meaningless_recall'], .95) and ok(B['false_meaningless'], 0, .05)
             and ok(B['meaningful_empty_correctness'], .95) and ok(B_c47['false_meaningless'], 0, .05)
             and ok(B_c47['meaningful_empty_correctness'], .95))
    passC = (Cv['nonempty_f1'] >= .95 and Cv['chain_f1'] >= .90 and ok(Cv['meaningless_recall'], .95)
             and ok(Cv['meaningful_empty_correctness'], .95))
    return {'A': A, 'B': B, 'B_copies47': B_c47, 'C': Cv, 'pass': {'A': passA, 'B': passB, 'C': passC},
            'made-in': {**pool(st, hop_keys(('made-in',), OFF)),
                        'in_type': pool(st, hop_keys(('made-in',), IN_TYPE))},
            'ill_typed_nonempty_mid': pool(st, ['chain/ill-nonempty-mid']),
            'ill_typed_empty_mid': pool(st, ['chain/ill-empty-mid']),
            'mixed': pool(st, hop_keys(RELS, ('mixed',)))}


def outcome(per_seed):
    h = {c: sum(p['pass'][c] for p in per_seed) >= 3 for c in 'ABC'}
    if not h['A']:
        return 'fails', h
    return {(True, True): 'typed algebra works', (True, False): 'types transfer, converse fails',
            (False, True): 'taught only, converse works', (False, False): 'taught only'}[(h['B'], h['C'])], h


def strata_of(results, d, loss, arm, J, seed):
    if arm in ('untyped', 'oracle-type'):
        r = results.get(key_of((d, loss, 'fixed', None, seed)))
        return r and r['arms'][arm]
    r = results.get(key_of((d, loss, arm, J, seed)))
    return r and r['strata']


def summarize(results):
    out = {'conditions': {}}
    for d, loss, role in CONDS:
        c = {'role': role, 'arms': {}}
        variants = [(a, None) for a in ('untyped', 'oracle-type')] + [(a, J_MAIN) for a in TRAINED]
        if role == 'main':
            variants += [('shared-parsimony', J) for J in J_CHECK]
        for arm, J in variants:
            sts = [strata_of(results, d, loss, arm, J, s) for s in SEEDS]
            if not all(sts):
                continue
            per = [criteria(s) for s in sts]
            v, h = outcome(per)
            name = arm + (f'-J{J}' if arm.startswith('shared') else '')
            c['arms'][name] = {'outcome': v, 'criteria_held': h, 'per_seed': per}
        sp = c['arms'].get(f'shared-parsimony-J{J_MAIN}')
        pp = c['arms'].get('private-parsimony')
        if sp and pp:
            sB = sp['criteria_held']['B']
            pB = pp['criteria_held']['B']
            c['sharing_vs_shrinkage'] = ('sharing' if sB and not pB else 'shrinkage' if sB and pB
                                         else 'neither transfers' if not sB and not pB else 'private only')
        fx = [results.get(key_of((d, loss, 'fixed', None, s))) for s in SEEDS]
        if all(fx):
            c['probe'] = [x['probe'] for x in fx]
        c['gates'] = {k: v['gates'] for k, v in results.items() if k.startswith(f'copies8-d{d}-{loss}-') and 'gates' in v}
        out['conditions'][f'd{d}-{loss}'] = c
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    tasks = []
    for d, loss, role in CONDS:
        for s in SEEDS:
            tasks.append((d, loss, 'fixed', None, s))
            tasks += [(d, loss, a, J_MAIN if a.startswith('shared') else None, s) for a in TRAINED]
            if role == 'main':
                tasks += [(d, loss, 'shared-parsimony', J, s) for J in J_CHECK]
    workers = int(os.environ.get('EV_WORKERS', '5'))
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=4) as pool_:
        out = pool_.map(Wrap(), tasks, chunksize=1)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_types',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_converse.py', 'experiments/set_scaling.py',
                                                           'experiments/set_norm_decoder.py')},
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
        print(cond, 'sharing vs shrinkage:', cc.get('sharing_vs_shrinkage'))
        for arm, a in cc['arms'].items():
            p = a['per_seed']
            fmt = lambda x: None if x is None else round(x, 3)
            print('  %-22s %-30s' % (arm, a['outcome']), a['criteria_held'],
                  'A', [(fmt(q['A']['meaningless_recall']), fmt(q['A']['false_meaningless']), fmt(q['A']['meaningful_empty_correctness'])) for q in p],
                  'B47', [(fmt(q['B_copies47']['false_meaningless']), fmt(q['B_copies47']['meaningful_empty_correctness'])) for q in p],
                  'C', [(fmt(q['C']['nonempty_f1']), fmt(q['C']['chain_f1']), fmt(q['C']['meaningless_recall'])) for q in p])
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
