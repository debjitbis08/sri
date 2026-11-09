"""Shared between-hop processor v1 (contract: docs/set-processor-v1.md).

Entity codes, relation operators and decoder bias are frozen from existing checkpoints. A processor P_r is applied
after every hop except the last; the final hop is always read by the same calibrated decoder. Arms:
  latent      no processor (published chain)
  hard        calibrated hard re-encoding: E^T 1[s(v) > tau_r]                       (baseline, no training)
  soft-init   E^T sigmoid(k (s(v) - tau_r)) at its initial k and tau                   (no training)
  soft-step   soft cleanup, k and tau_r trained on single steps only
  soft-roll   soft cleanup, trained on single steps plus rollouts of trained-adjacency chains of length 2-3
  mlp1-step   v + W2 relu(W1 v + b_r), one hidden layer of width n, single steps only
  mlp1-roll   the same, single steps plus rollouts
  mlp2-roll   v + W3 relu(W2 relu(W1 v + b_r)), two hidden layers, width chosen to match mlp1's multiply-adds
  forced      true-intermediate reference: the last hop starts from the code of the true intermediate set
Relation identity: every processor receives the relation of the hop it follows (tau_r, or a hidden bias b_r).

  EV_WORKERS=5 .venv/bin/python -m experiments.set_processor          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, count-target only, 200 updates)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import itertools
import json
import math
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
from experiments import set_norm_decoder as ND
from experiments import set_norm_decoder_wide as NDW          # registers the 0.30-1.50 'normwide' grid

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-processor-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-processor-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
REC = {'count': 'runs/set-operators-count-target-v1/done/copies8-bank-count-d{d}-T16000-seed{s}.json.gz',
       'std': 'runs/set-operators-scaling-v1/done/copies8-bank-std-d{d}-T16000-seed{s}.json.gz'}
CONDS = ((256, 'count', 'main'),) if SMOKE else ((256, 'count', 'main'), (256, 'std', 'secondary'), (384, 'std', 'control'))
# Baseline decoder per condition, fixed in the contract from docs/set-operators-reencode-norm-posthoc.md:
# the decoder with the higher mean re-encoded F1 over the seven chain families.
DECODER = {(256, 'count'): 'normwide', (256, 'std'): 'normwide', (384, 'std'): 'bias'}
K0 = {'bias': 4.0, 'normwide': 40.0}
T = 200 if SMOKE else 4000
BATCH, LR, MAXSET = 64, 1e-3, 8
TRAINED = ('soft-step', 'soft-roll', 'mlp1-step', 'mlp1-roll', 'mlp2-roll')
FIXED = ('latent', 'hard', 'soft-init', 'forced')
TRAIN_STREAM, EVAL_STREAM = 2050, 2051
LONG_TYPES = 20                       # sampled types per adjacency class at lengths 5 and 6
SETS_PER_TYPE = 10
CAP_SECONDS = 4 * 3600
TRAIN2 = SS.TRAIN2
RELS, DOM, RNG_ = SS.RELS, SS.DOM, SS.RNG_


def composable(t):
    return all(RNG_[a] == DOM[b] for a, b in zip(t, t[1:]))


def adjacency(t):
    return 'trained' if all(p in TRAIN2 for p in zip(t, t[1:])) else 'novel'


TRAIN_SEQS = [t for k in (2, 3) for t in itertools.product(RELS, repeat=k)
              if composable(t) and adjacency(t) == 'trained']


# ---------------------------------------------------------------- frozen base

class Base:
    """Frozen entity codes, operators, decoder and calibrated thresholds of one checkpoint."""

    def __init__(self, loss, d, seed):
        _, res, _ = DUR.load(ROOT / REC[loss].format(d=d, s=seed))          # verifies the checkpoint hash
        self.ck = res['checkpoint']
        self.fx = fx = SS.get_fixture('copies8')
        m = SS.Model('bank', d, seed, fx)
        m.load_state_dict(torch.load(ROOT / self.ck['file'], weights_only=True))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m, self.d, self.n = m, d, fx.n
        self.decoder = DECODER[(d, loss)]
        self.E, self.beta = m.E.detach(), m.beta.detach()
        self.M = m.ops().detach()
        self.nrm = (self.E ** 2).sum(1)
        self.evw = SS.eval_sets(fx, 'windowed')
        keys = {(r, S.tobytes()) for r in RELS for st in SS.STRATA for S in self.evw[(r,)][st]}
        ND.NRM = self.nrm
        cal = ND.calibrate(fx, m, seed, keys, self.decoder)
        self.cal = {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries'],
                    'dropped_fraction': cal['dropped_fraction']}
        self.tau = torch.tensor([cal['tau_per_relation'].get(r, ND.TIE[self.decoder]) for r in RELS], dtype=torch.float32)

    def score(self, v):
        if self.decoder == 'bias':
            return v @ self.E.T + self.beta
        return (v @ self.E.T) / self.nrm

    def code(self, S):
        return torch.as_tensor(np.asarray(S), dtype=torch.float32) @ self.E

    def hop(self, v, r):
        return v @ self.M[r].T


# ---------------------------------------------------------------- processors

class Hard(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, v, r):
        return (self.b.score(v) > self.b.tau[r][:, None]).float() @ self.b.E

    def gate(self, v, r):
        return self.b.score(v) > self.b.tau[r][:, None]


class Soft(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b
        self.logk = nn.Parameter(torch.tensor(math.log(K0[b.decoder])))
        self.tau = nn.Parameter(b.tau.clone())

    def g(self, v, r):
        return torch.sigmoid(self.logk.exp() * (self.b.score(v) - self.tau[r][:, None]))

    def forward(self, v, r):
        return self.g(v, r) @ self.b.E

    def gate(self, v, r):
        return self.g(v, r) > .5


class MLP(nn.Module):
    def __init__(self, b, depth, seed):
        super().__init__()
        self.b, self.depth = b, depth
        d, n = b.d, b.n
        h = n if depth == 1 else mlp2_width(d, n)
        g = torch.Generator().manual_seed(seed + 7)
        self.W1 = nn.Parameter(torch.randn(h, d, generator=g) / d ** .5)
        self.br = nn.Parameter(torch.zeros(len(RELS), h))
        if depth == 2:
            self.W2 = nn.Parameter(torch.randn(h, h, generator=g) / h ** .5)
            self.b2 = nn.Parameter(torch.zeros(h))
        self.Wo = nn.Parameter(torch.zeros(d, h))                       # starts as the identity map
        self.h = h

    def forward(self, v, r):
        z = F.relu(v @ self.W1.T + self.br[r])
        if self.depth == 2:
            z = F.relu(z @ self.W2.T + self.b2)
        return v + z @ self.Wo.T

    def gate(self, v, r):
        return self.b.score(self.forward(v, r)) > self.b.tau[r][:, None]


class Identity(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, v, r):
        return v

    def gate(self, v, r):
        return self.b.score(v) > self.b.tau[r][:, None]


def mlp2_width(d, n):
    """h with 2 d h + h^2 = 2 d n: the multiply-adds of one hidden layer of width n."""
    return int(round((-2 * d + math.sqrt(4 * d * d + 8 * d * n)) / 2))


def make(arm, b, seed):
    if arm in ('latent', 'forced'):
        return Identity(b)
    if arm == 'hard':
        return Hard(b)
    if arm.startswith('soft'):
        return Soft(b)
    return MLP(b, 1 if arm.startswith('mlp1') else 2, seed)


def macs(arm, b):
    d, n = b.d, b.n
    if arm in ('latent', 'forced'):
        return 0
    if arm in ('hard', 'soft-init') or arm.startswith('soft'):
        return 2 * n * d
    h = n if arm.startswith('mlp1') else mlp2_width(d, n)
    return 2 * d * h + (h * h if arm.startswith('mlp2') else 0)


# ---------------------------------------------------------------- training

def window_set(fx, rng, cls):
    size = int(rng.integers(0, MAXSET + 1))
    return SS.sample_set(rng, fx.window(cls, rng), size, fx.n)


def step_loss(b, P, rng, count):
    rs = rng.integers(len(RELS), size=count)
    S = np.stack([window_set(b.fx, rng, DOM[RELS[r]]) for r in rs])
    Y = np.stack([SS.image(b.fx.A[RELS[r]], S[i:i + 1])[0] for i, r in enumerate(rs)])
    r_t = torch.as_tensor(rs)
    v = torch.einsum('bd,bed->be', b.code(S), b.M[r_t])
    out = P(v, r_t)
    return ((out - b.code(Y)) ** 2).sum(1).mean() / b.d


def roll_loss(b, P, rng, groups=4):
    per = BATCH // groups
    mp, bce = 0., 0.
    for _ in range(groups):
        t = TRAIN_SEQS[int(rng.integers(len(TRAIN_SEQS)))]
        S = np.stack([window_set(b.fx, rng, DOM[t[0]]) for _ in range(per)])
        v, cur = b.code(S), S
        for h, r in enumerate(t):
            ri = RELS.index(r)
            v = b.hop(v, ri)
            cur = SS.image(b.fx.A[r], cur)
            if h < len(t) - 1:
                v = P(v, torch.full((per,), ri))
                mp = mp + ((v - b.code(cur)) ** 2).sum(1).mean() / b.d
        logits = b.score(v) - b.tau[RELS.index(t[-1])]
        bce = bce + F.binary_cross_entropy_with_logits(logits, torch.as_tensor(cur, dtype=torch.float32))
    return (mp + bce) / groups


def fit(b, P, arm, seed):
    opt = torch.optim.Adam(P.parameters(), lr=LR)
    rng = np.random.default_rng([TRAIN_STREAM, seed])
    roll = arm.endswith('roll')
    log = []
    for step in range(1, T + 1):
        loss = step_loss(b, P, rng, BATCH if roll else 2 * BATCH)
        if roll:
            loss = loss + roll_loss(b, P, rng)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, T // 20) == 0:
            log.append([step, float(loss)])
    exposures = {'single_step_queries': T * (BATCH if roll else 2 * BATCH), 'rollout_queries': T * BATCH if roll else 0}
    return log, exposures


# ---------------------------------------------------------------- evaluation

def long_types(rng, k):
    """All trained-adjacency types of length k (up to LONG_TYPES) and LONG_TYPES sampled novel ones, likes excluded."""
    rels = [r for r in RELS if r != 'likes']
    trained, novel = set(), set()
    for _ in range(20000):
        t = [rels[int(rng.integers(len(rels)))]]
        while len(t) < k:
            nxt = [r for r in rels if RNG_[t[-1]] == DOM[r]]
            if not nxt:
                break
            t.append(nxt[int(rng.integers(len(nxt)))])
        if len(t) < k:
            continue
        t = tuple(t)
        (trained if adjacency(t) == 'trained' else novel).add(t)
    pick = lambda s: [s[i] for i in sorted(rng.choice(len(s), min(LONG_TYPES, len(s)), replace=False))]
    return pick(sorted(trained)) + pick(sorted(novel))


def eval_suite(fx):
    """Fixed evaluation queries: (type, start label, start sets)."""
    rng = np.random.default_rng(EVAL_STREAM)
    types = {k: [t for t in fx.types[k]] for k in (2, 3, 4)}
    for k in (5, 6):
        types[k] = long_types(rng, k)
    evw = SS.eval_sets(fx, 'windowed')
    suite = []
    for k, ts in types.items():
        for t in ts:
            suite.append((t, 'single', fx.onehot(fx.members(DOM[t[0]]))))
            for st, (lo, hi) in (('2-8', (2, 8)), ('9-16', (9, 16))):
                if k == 2 and t in evw:
                    suite.append((t, st, evw[t][st]))
                elif k == 3:
                    suite.append((t, st, evw[t][st]))
                elif k >= 4 and 'likes' not in t:
                    sets = [SS.sample_set(rng, fx.window(DOM[t[0]], rng), int(rng.integers(lo, hi + 1)), fx.n)
                            for _ in range(SETS_PER_TYPE)]
                    suite.append((t, st, np.stack(sets)))
    return suite


def run_chain(b, P, arm, t, S):
    ri = [RELS.index(r) for r in t]
    truth = [S]
    for r in t:
        truth.append(SS.image(b.fx.A[r], truth[-1]))
    v = b.code(S)
    inter = []
    q = len(S)
    for h, i in enumerate(ri):
        if arm == 'forced' and h == len(ri) - 1:
            v = b.code(truth[h])
        v = b.hop(v, i)
        if h < len(ri) - 1:
            r_t = torch.full((q,), i)
            inter.append((P.gate(v, r_t).numpy() == truth[h + 1]).all(1))
            v = P(v, r_t)
    pred = (b.score(v) - b.tau[ri[-1]]).numpy() > 0
    return pred, truth[-1], inter


def stratum(t, start):
    if 'likes' in t:
        return f'likes/{start}'
    k = len(t)
    band = 'L2-3' if k <= 3 else 'L4-6'
    return f'{start}/L{k}/{adjacency(t)}', f'{start}/{band}/{adjacency(t)}'


def evaluate(b, P, arm, suite):
    acc = {}
    per_query = {}

    def add(key, pred, y, inter):
        a = acc.setdefault(key, {'f1': [], 'rej': [], 'exact': [], 'inter': []})
        ne = y.any(1)
        tp = (pred & y).sum(1)
        a['f1'].append((2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1))[ne])
        a['rej'].append((pred.sum(1) == 0)[~ne])
        a['exact'].append((pred == y).all(1))
        if inter:
            a['inter'].append(np.stack(inter, 1).all(1))

    with torch.no_grad():
        for t, start, S in suite:
            pred, y, inter = run_chain(b, P, arm, t, S)
            keys = stratum(t, start)
            for key in ([keys] if isinstance(keys, str) else keys):
                add(key, pred, y, inter)
            if t in (('child', 'child'), ('child', 'child', 'child'), ('child', 'child', 'child', 'child')):
                add('type/' + '/'.join(t) + '/' + start, pred, y, inter)
            if 'likes' not in t and len(t) >= 4:
                per_query.setdefault(start, []).append((pred == y).all(1))
    out = {}
    for key, a in sorted(acc.items()):
        cat = lambda x: np.concatenate(x) if x else np.zeros(0)
        f1, rej, ex, it = cat(a['f1']), cat(a['rej']), cat(a['exact']), cat(a['inter'])
        out[key] = {'nonempty_f1': float(f1.mean()) if len(f1) else None, 'n_nonempty': int(len(f1)),
                    'empty_rejection': float(rej.mean()) if len(rej) else None, 'n_empty': int(len(rej)),
                    'exact': float(ex.mean()), 'intermediate_all_exact': float(it.mean()) if len(it) else None}
    exact_long = {k: np.concatenate(v) for k, v in per_query.items()}
    return out, exact_long


def timing(b, P, arm, reps=30, batch=256):
    """Median and quartiles of one processor application on a batch of hop outputs (ms); excludes the hop."""
    rng = np.random.default_rng(0)
    S = np.stack([window_set(b.fx, rng, 'people') for _ in range(batch)])
    v = b.hop(b.code(S), RELS.index('parent'))
    r = torch.full((batch,), RELS.index('parent'))
    ts = []
    with torch.no_grad():
        for i in range(reps + 5):
            t0 = time.perf_counter()
            P(v, r)
            if i >= 5:
                ts.append(1000 * (time.perf_counter() - t0))
        hop = []
        for i in range(reps + 5):
            t0 = time.perf_counter()
            b.hop(v, RELS.index('parent'))
            if i >= 5:
                hop.append(1000 * (time.perf_counter() - t0))
    q = lambda x: [float(np.percentile(x, p)) for p in (25, 50, 75)]
    return {'batch': batch, 'repeats': reps, 'warmup': 5, 'processor_ms_q25_q50_q75': q(ts), 'hop_ms_q25_q50_q75': q(hop),
            'includes': 'forward only, CPU float32, one thread, no allocation reuse'}


# ---------------------------------------------------------------- tasks

_BASES = {}


def base(loss, d, seed):
    k = (loss, d, seed)
    if k not in _BASES:
        _BASES.clear()
        _BASES[k] = Base(loss, d, seed)
    return _BASES[k]


def job(task):
    torch.set_num_threads(1)
    d, loss, arm, seed = task
    w, c = time.perf_counter(), time.process_time()
    ph = {}
    t0 = time.perf_counter()
    b = base(loss, d, seed)
    suite = eval_suite(b.fx)
    ph['load_calibrate_suite'] = time.perf_counter() - t0
    res = {'d': d, 'loss': loss, 'arm': arm, 'seed': seed, 'base_checkpoint': b.ck, 'calibration': b.cal,
           'decoder': b.decoder, 'macs_per_processor_call': macs(arm, b)}
    rt = {}
    if arm == 'fixed':
        res['arms'] = {}
        for a in FIXED:
            P = make(a, b, seed)
            t1 = time.perf_counter()
            ev, ex = evaluate(b, P, a, suite)
            ph[f'evaluation_{a}'] = time.perf_counter() - t1
            res['arms'][a] = {'strata': ev, 'macs_per_processor_call': macs(a, b),
                              'exact_long': {k: v.tolist() for k, v in ex.items()}}
            if a in ('hard', 'soft-init'):
                rt[f'timing_{a}'] = timing(b, P, a)
        res['soft_init'] = {'k': K0[b.decoder], 'tau': b.tau.tolist()}
    else:
        P = make(arm, b, seed)
        params = sum(p.numel() for p in P.parameters() if p.requires_grad)
        t1 = time.perf_counter()
        log, exposures = fit(b, P, arm, seed)
        ph['training'] = time.perf_counter() - t1
        P.eval()
        t1 = time.perf_counter()
        ev, ex = evaluate(b, P, arm, suite)
        ph['evaluation'] = time.perf_counter() - t1
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{key_of(task)}.pt'
        torch.save({k: v for k, v in P.state_dict().items()}, ck)
        res.update(strata=ev, exact_long={k: v.tolist() for k, v in ex.items()}, log=log,
                   checkpoint={'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)})
        if isinstance(P, Soft):
            res['learned'] = {'k': float(P.logk.exp()), 'tau': P.tau.detach().tolist()}
        rt.update(exposures, trainable_parameters=params, parameter_bytes=4 * params, adam_moment_bytes=8 * params,
                  optimizer_steps=T, batch=BATCH, timing=timing(b, P, arm),
                  ms_per_update=1000 * ph['training'] / T)
    rt.update(phases_wall_seconds=ph, wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {key_of(task)} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key_of(task), res, rt


def key_of(task):
    d, loss, arm, seed = task
    return f'copies8-d{d}-{loss}-{arm}-seed{seed}'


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

PRIMARY = ('single/L4-6/novel', '2-8/L4-6/novel', '9-16/L4-6/novel')
GUARD = ('single/L2-3/trained', 'single/L2-3/novel', 'single/L4-6/trained', '2-8/L2-3/trained', '2-8/L2-3/novel',
         '2-8/L4-6/trained', '9-16/L2-3/trained', '9-16/L2-3/novel', '9-16/L4-6/trained')


def arm_strata(results, d, loss, arm, seed):
    if arm in FIXED:
        r = results.get(key_of((d, loss, 'fixed', seed)))
        return r and r['arms'][arm]['strata'], r and r['arms'][arm]['exact_long']
    r = results.get(key_of((d, loss, arm, seed)))
    return r and r['strata'], r and r['exact_long']


def primary_value(st):
    return float(np.mean([st[k]['nonempty_f1'] for k in PRIMARY]))


def verdict(results, d, loss, arm):
    """Contract decision rule, arm against hard."""
    gains, guard_fail, rej_fail = [], [], []
    for s in SEEDS:
        a, _ = arm_strata(results, d, loss, arm, s)
        h, _ = arm_strata(results, d, loss, 'hard', s)
        if a is None or h is None:
            return {'verdict': 'incomplete'}
        gains.append(primary_value(a) - primary_value(h))
        for k in GUARD:
            if h[k]['nonempty_f1'] - a[k]['nonempty_f1'] > .02:
                guard_fail.append(f'seed{s} {k} f1 {h[k]["nonempty_f1"]:.3f} -> {a[k]["nonempty_f1"]:.3f}')
        for k in PRIMARY + GUARD:
            if h[k]['empty_rejection'] is not None and h[k]['empty_rejection'] - a[k]['empty_rejection'] > .02:
                rej_fail.append(f'seed{s} {k} rejection {h[k]["empty_rejection"]:.3f} -> {a[k]["empty_rejection"]:.3f}')
    g = float(np.mean(gains))
    pos = sum(x > 0 for x in gains)
    if g >= .02 and pos >= 3 and not guard_fail and not rej_fail:
        v = 'outperforms'
    elif g >= .02 and pos >= 3:
        v = 'outperforms with cost'
    elif abs(g) < .02:
        v = 'matches'
    else:
        v = 'worse' if g <= -.02 else 'mixed'
    return {'verdict': v, 'mean_gain': g, 'per_seed_gain': gains, 'seeds_positive': pos,
            'guard_failures': guard_fail, 'rejection_failures': rej_fail}


def recovery(results, d, loss, arm):
    """On structured length 4-6 chains: queries hard gets wrong that the arm gets exactly right, and the reverse."""
    out = {}
    for start in ('single', '2-8', '9-16'):
        fixed, broke, total = 0, 0, 0
        for s in SEEDS:
            _, ea = arm_strata(results, d, loss, arm, s)
            _, eh = arm_strata(results, d, loss, 'hard', s)
            a, h = np.array(ea[start]), np.array(eh[start])
            fixed += int((~h & a).sum())
            broke += int((h & ~a).sum())
            total += len(h)
        out[start] = {'hard_wrong_arm_right': fixed, 'hard_right_arm_wrong': broke, 'queries': total}
    return out


def summarize(results):
    out = {'conditions': {}}
    arms = FIXED + TRAINED
    for d, loss, role in CONDS:
        c = {'role': role, 'arms': {}}
        for arm in arms:
            vals = [arm_strata(results, d, loss, arm, s)[0] for s in SEEDS]
            if any(v is None for v in vals):
                continue
            keys = sorted(vals[0])
            c['arms'][arm] = {k: {m: (float(np.mean([v[k][m] for v in vals])) if vals[0][k][m] is not None else None)
                                  for m in ('nonempty_f1', 'empty_rejection', 'exact', 'intermediate_all_exact')}
                              for k in keys}
            c['arms'][arm]['primary'] = float(np.mean([primary_value(v) for v in vals]))
        c['verdicts'] = {arm: verdict(results, d, loss, arm) for arm in arms if arm not in ('hard', 'forced')}
        c['recovery'] = {arm: recovery(results, d, loss, arm) for arm in arms if arm not in ('hard',)
                         and all(arm_strata(results, d, loss, arm, s)[0] for s in SEEDS)}
        c['roll_vs_step'] = {}
        for blk in ('soft', 'mlp1'):
            a = [arm_strata(results, d, loss, f'{blk}-roll', s)[0] for s in SEEDS]
            b_ = [arm_strata(results, d, loss, f'{blk}-step', s)[0] for s in SEEDS]
            if all(a) and all(b_):
                c['roll_vs_step'][blk] = [primary_value(x) - primary_value(y) for x, y in zip(a, b_)]
        a = [arm_strata(results, d, loss, 'mlp2-roll', s)[0] for s in SEEDS]
        b_ = [arm_strata(results, d, loss, 'mlp1-roll', s)[0] for s in SEEDS]
        if all(a) and all(b_):
            c['depth_mlp2_minus_mlp1'] = [primary_value(x) - primary_value(y) for x, y in zip(a, b_)]
        learned = {}
        for arm in ('soft-step', 'soft-roll'):
            learned[arm] = [results[key_of((d, loss, arm, s))].get('learned') for s in SEEDS
                            if key_of((d, loss, arm, s)) in results]
        c['soft_learned'] = learned
        out['conditions'][f'd{d}-{loss}'] = c
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    tasks = [(d, loss, arm, s) for d, loss, _ in CONDS for s in SEEDS for arm in ('fixed',) + TRAINED]
    workers = int(os.environ.get('EV_WORKERS', '5'))
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=4) as pool:
        out = pool.map(Wrap(), tasks, chunksize=1)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    worker_cpu = sum(rt.get('cpu_seconds', 0) for rt in runtimes.values())
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_processor',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/set_norm_decoder.py',
                                                           'experiments/set_threshold_calibration.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum_this_invocation_or_resumed_records': worker_cpu,
        'workers': workers, 'torch_threads': 1, 'blas_threads': 1, 'dtype': 'float32',
        'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
        'cpu_count': os.cpu_count(), 'tasks': runtimes,
        'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'children_peak_rss_kib_max': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    for cond, cc in summary['conditions'].items():
        print(cond, {a: round(v['primary'], 3) for a, v in cc['arms'].items()})
        print('  verdicts', {a: (v['verdict'], round(v.get('mean_gain', float('nan')), 3)) for a, v in cc['verdicts'].items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
