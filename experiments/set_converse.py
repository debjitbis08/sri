"""Relation converse v1 (contract: docs/set-converse-v1.md).

Converse queries r^-1(T) = {a : exists b in T, r(a, b)} answered from relation r alone, on frozen copies8 checkpoints.
Every hop is read by the calibrated decoder and re-encoded as a boolean set (the processor study's `hard` arm).
Arms for the converse hop:
  learned          the trained operator of the fixture converse (training pairs only; reference)
  transpose        M_r^T = sum_k alpha_rk B_k^T, read with tau_r                     (candidate core operation)
  transpose-union  transpose each start member separately, read with tau_r, union     (aggregation reference)
  transpose-type   transpose, candidates limited to r's source type                  (oracle diagnostic)
  transpose-odom   transpose, candidates limited to r's actual domain                (oracle diagnostic)
  transpose-pdom   transpose, candidates limited to the predicted domain              (diagnostic; sets only)
  transpose-cal    transpose, tau calibrated on the converse's own stream             (uses converse facts)
  sandwich         P M_r^T Q, P = Q = I at start, trained on the four training pairs
  net-1            MLP g([c(T); alpha_r]) -> answer code, one hidden layer of width n, trained on the pairs

  EV_WORKERS=5 .venv/bin/python -m experiments.set_converse          (rerun to resume)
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
from experiments import set_norm_decoder as ND
from experiments import set_norm_decoder_wide as NDW          # registers the 0.30-1.50 'normwide' grid
from experiments import set_threshold_calibration as C

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-converse-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-converse-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
REC = {'count': 'runs/set-operators-count-target-v1/done/copies8-bank-count-d{d}-T16000-seed{s}.json.gz',
       'std': 'runs/set-operators-scaling-v1/done/copies8-bank-std-d{d}-T16000-seed{s}.json.gz'}
CONDS = ((384, 'std', 'main'),) if SMOKE else ((384, 'std', 'main'), (256, 'count', 'secondary'))
DECODER = {(384, 'std'): 'bias', (256, 'count'): 'normwide'}
RELS, DOM, RNG_ = SS.RELS, SS.DOM, SS.RNG_
CLASSES = SS.CLASSES
TRAIN_PAIRS = {'parent': 'child', 'child': 'parent', 'flip': 'flip', 'near': 'near'}
HELD = ('step', 'owns', 'made-in')
T = 200 if SMOKE else 4000
BATCH, LR, MAXSET = 128, 1e-3, 8
FIXED = ('learned', 'transpose', 'transpose-union', 'transpose-type', 'transpose-odom', 'transpose-pdom',
         'transpose-cal')
TRAINED = ('sandwich', 'net-1')
TRAIN_STREAM, EVAL_STREAM, CONV_CAL_STREAM = 2070, 2071, 2072
SETS_PER_BAND, L3_TYPES, CHAIN_SETS = 10, 20, 10
CONV_CAL_PER_REL = 700
CAP_SECONDS = 3600


def conv_dom(r):
    return RNG_[r]


def conv_rng(r):
    return DOM[r]


# ---------------------------------------------------------------- frozen base

class Base:
    def __init__(self, loss, d, seed):
        _, res, _ = DUR.load(ROOT / REC[loss].format(d=d, s=seed))          # verifies the checkpoint hash
        self.ck = res['checkpoint']
        self.fx = fx = SS.get_fixture('copies8')
        m = SS.Model('bank', d, seed, fx)
        m.load_state_dict(torch.load(ROOT / self.ck['file'], weights_only=True))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m, self.d, self.n, self.seed = m, d, fx.n, seed
        self.decoder = DECODER[(d, loss)]
        self.E, self.beta = m.E.detach(), m.beta.detach()
        self.M = m.ops().detach()
        self.alpha = m.alpha.detach()
        self.nrm = (self.E ** 2).sum(1)
        evw = SS.eval_sets(fx, 'windowed')
        keys = {(r, S.tobytes()) for r in RELS for st in SS.STRATA for S in evw[(r,)][st]}
        ND.NRM = self.nrm
        t0 = time.perf_counter()
        cal = ND.calibrate(fx, m, seed, keys, self.decoder)
        self.cal_seconds = time.perf_counter() - t0
        self.cal = {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries']}
        self.tau = torch.tensor([cal['tau_per_relation'].get(r, ND.TIE[self.decoder]) for r in RELS], dtype=torch.float32)
        self.type_mask = {r: self.mask(fx.members(DOM[r])) for r in RELS}
        self.odom_mask = {r: fx.A[r].any(1) for r in RELS}
        self._union, self._pdom, self.tau_conv = {}, {}, None

    def mask(self, idx):
        m = np.zeros(self.n, bool)
        m[idx] = True
        return m

    def score(self, v):
        if self.decoder == 'bias':
            return v @ self.E.T + self.beta
        return (v @ self.E.T) / self.nrm

    def code(self, S):
        return torch.as_tensor(np.asarray(S), dtype=torch.float32) @ self.E

    def read(self, v, tau):
        return (self.score(v) > tau).numpy()

    def fwd(self, S, r):
        i = RELS.index(r)
        return self.read(self.code(S) @ self.M[i].T, self.tau[i])

    def tr_v(self, S, r):
        return self.code(S) @ self.M[RELS.index(r)]                      # v M = (M^T v^T)^T: the transposed hop

    def union_table(self, r):
        """D[b, a]: transpose decision for the singleton start b (n x n bool), built once per relation."""
        if r not in self._union:
            i = RELS.index(r)
            with torch.no_grad():
                self._union[r] = self.read(self.E @ self.M[i], self.tau[i])
        return self._union[r]

    def pdom(self, r):
        """Predicted domain: entities whose forward hop of r is nonempty."""
        if r not in self._pdom:
            i = RELS.index(r)
            with torch.no_grad():
                self._pdom[r] = self.read(self.E @ self.M[i].T, self.tau[i]).any(1)
        return self._pdom[r]

    def calibrate_converse(self):
        """transpose-cal only: per-relation tau on single-step converse queries (uses converse facts)."""
        rng = np.random.default_rng([CONV_CAL_STREAM, self.seed])
        grid = ND.GRID[self.decoder]
        best = lambda c: max(c, key=lambda t: (round(c[t], 12), -abs(t - ND.TIE[self.decoder])))
        out, q = {}, 0
        with torch.no_grad():
            for r in RELS:
                S = np.stack([SS.sample_set(rng, self.fx.window(conv_dom(r), rng), int(rng.integers(0, MAXSET + 1)),
                                            self.n) for _ in range(CONV_CAL_PER_REL)])
                Y = SS.image(self.fx.A[r].T, S)
                sc = self.score(self.tr_v(S, r)).numpy()
                out[r] = best({t: float(C.query_f1(sc > t, Y).mean()) for t in grid})
                q += len(S)
        self.tau_conv = out
        return {'tau_per_relation': out, 'queries': q}


# ---------------------------------------------------------------- learned converse maps

class Sandwich(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b
        self.P = nn.Parameter(torch.eye(b.d))
        self.Q = nn.Parameter(torch.eye(b.d))

    def forward(self, c, ri):
        """c: (B, d) codes, ri: (B,) relation indices -> P M^T Q c, applied in sequence (3 d^2 per query)."""
        x = c @ self.Q.T
        x = torch.einsum('bd,bde->be', x, self.b.M[ri])                  # x M_r = M_r^T x
        return x @ self.P.T


class Net1(nn.Module):
    def __init__(self, b, seed):
        super().__init__()
        self.b = b
        torch.manual_seed(seed + 13)
        self.l1 = nn.Linear(b.d + self.b.alpha.shape[1], b.n)
        self.l2 = nn.Linear(b.n, b.d)

    def forward(self, c, ri):
        return self.l2(F.relu(self.l1(torch.cat([c, self.b.alpha[ri]], 1))))


def make(arm, b, seed):
    return Sandwich(b) if arm == 'sandwich' else Net1(b, seed)


def fit(b, net, seed):
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng([TRAIN_STREAM, seed])
    pairs = list(TRAIN_PAIRS)
    log = []
    for step in range(1, T + 1):
        rs = [pairs[int(rng.integers(len(pairs)))] for _ in range(BATCH)]
        S = np.stack([SS.sample_set(rng, b.fx.window(conv_dom(r), rng), int(rng.integers(0, MAXSET + 1)), b.n)
                      for r in rs])
        Y = np.stack([SS.image(b.fx.A[r].T, S[i:i + 1])[0] for i, r in enumerate(rs)])
        ri = torch.tensor([RELS.index(r) for r in rs])
        out = net(b.code(S), ri)
        mp = ((out - b.code(Y)) ** 2).sum(1).mean() / b.d
        bce = F.binary_cross_entropy_with_logits(b.score(out) - b.tau[ri][:, None], torch.as_tensor(Y, dtype=torch.float32))
        loss = mp + bce
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, T // 20) == 0:
            log.append([step, float(mp), float(bce)])
    return log


# ---------------------------------------------------------------- converse hop per arm

def conv_hop(b, arm, net, S, r):
    """Boolean start sets S (Q, n) -> predicted r^-1(S) under the arm; None where the arm does not apply."""
    i = RELS.index(r)
    with torch.no_grad():
        if arm == 'learned':
            return b.fwd(S, TRAIN_PAIRS[r]) if r in TRAIN_PAIRS else None
        if arm == 'transpose-union':
            return (S.astype(np.float32) @ b.union_table(r).astype(np.float32)) > 0
        if arm in ('sandwich', 'net-1'):
            return b.read(net(b.code(S), torch.full((len(S),), i)), b.tau[i])
        tau = b.tau_conv[r] if arm == 'transpose-cal' else b.tau[i]
        pred = b.read(b.tr_v(S, r), tau)
        if arm == 'transpose-type':
            pred &= b.type_mask[r]
        elif arm == 'transpose-odom':
            pred &= b.odom_mask[r]
        elif arm == 'transpose-pdom':
            pred &= b.pdom(r)
        return pred


def run(b, arm, net, toks, S):
    """toks: sequence of (relation, is_converse). Every hop is read and re-encoded as a boolean set."""
    cur = S
    for r, inv in toks:
        cur = conv_hop(b, arm, net, cur, r) if inv else b.fwd(cur, r)
        if cur is None:
            return None
    return cur


def truth(fx, toks, S):
    cur = S
    for r, inv in toks:
        cur = SS.image(fx.A[r].T if inv else fx.A[r], cur)
    return cur


# ---------------------------------------------------------------- evaluation suite

def tok_dom(t):
    r, inv = t
    return conv_dom(r) if inv else DOM[r]


def tok_rng(t):
    r, inv = t
    return conv_rng(r) if inv else RNG_[r]


def chain_types(rng):
    toks = [(r, False) for r in RELS] + [(r, True) for r in RELS]
    ok = lambda ts: all(tok_rng(a) == tok_dom(c) for a, c in zip(ts, ts[1:])) and sum(inv for _, inv in ts) == 1
    l2 = [ts for ts in itertools.product(toks, repeat=2) if ok(ts)]
    l3 = [ts for ts in itertools.product(toks, repeat=3) if ok(ts)]
    pick = sorted(rng.choice(len(l3), min(L3_TYPES, len(l3)), replace=False))
    return l2, [l3[j] for j in pick]


def draw_sets(fx, rng, cls, lo, hi, count, n):
    """Deduplicated sets of sizes lo..hi from a window of cls; from the whole class where the window is too small."""
    seen, sets = set(), []
    whole = len(fx.window(cls, np.random.default_rng(0))) < lo
    for _ in range(count * 100):
        if len(sets) >= count:
            break
        mem = fx.members(cls) if whole else fx.window(cls, rng)
        S = SS.sample_set(rng, mem, int(rng.integers(lo, hi + 1)), n)
        if S.tobytes() not in seen:
            seen.add(S.tobytes())
            sets.append(S)
    return np.stack(sets), whole


def eval_suite(fx):
    rng = np.random.default_rng(EVAL_STREAM)
    suite, notes = [], {'whole_class_bands': []}
    for r in RELS:
        tgt = conv_dom(r)
        suite.append((((r, True),), 'single', fx.onehot(fx.members(tgt))))
        others = [c for c in CLASSES if c != tgt]
        suite.append((((r, True),), 'out-single', fx.onehot(np.concatenate([fx.members(c) for c in others]))))
        for st, (lo, hi) in (('2-8', (2, 8)), ('9-16', (9, 16))):
            S, whole = draw_sets(fx, rng, tgt, lo, hi, SETS_PER_BAND, fx.n)
            if whole:
                notes['whole_class_bands'].append(f'{r}^-1 {st} from all {tgt}')
            suite.append((((r, True),), st, S))
        out = [draw_sets(fx, rng, c, 2, 8, SETS_PER_BAND, fx.n)[0] for c in others]
        suite.append((((r, True),), 'out-sets', np.concatenate(out)))
    l2, l3 = chain_types(rng)
    for ts in l2 + l3:
        suite.append((ts, 'single', fx.onehot(fx.members(tok_dom(ts[0])))))
        suite.append((ts, '2-8', draw_sets(fx, rng, tok_dom(ts[0]), 2, 8, CHAIN_SETS, fx.n)[0]))
    notes['chain_types'] = {'L2': len(l2), 'L3_sampled': len(l3)}
    return suite, notes


def chain_class(ts):
    rels = [r for r, _ in ts]
    conv = [r for r, inv in ts if inv][0]
    if 'likes' in rels:
        return 'likes'
    return 'heldout' if conv in HELD else 'training'


def keys_for(ts, start):
    if len(ts) == 1:
        return [f'hop/{ts[0][0]}/{start}']
    return [f'chain/{chain_class(ts)}/L{len(ts)}/{start}']


def evaluate(b, arm, net, suite):
    acc = {}
    fx = b.fx
    for ts, start, S in suite:
        pred = run(b, arm, net, ts, S)
        if pred is None:
            continue
        y = truth(fx, ts, S)
        ne = y.any(1)
        tp = (pred & y).sum(1)
        f1 = 2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1)
        for k in keys_for(ts, start):
            a = acc.setdefault(k, {'f1': [], 'rej': [], 'exact': [], 'fp': [], 'unique': set()})
            a['f1'].append(f1[ne])
            a['rej'].append((pred.sum(1) == 0)[~ne])
            a['exact'].append((pred == y).all(1))
            a['unique'].update(s.tobytes() for s in S)
            if len(ts) == 1:
                r = ts[0][0]
                fp = pred & ~y
                a['fp'].append(np.stack([(fp & b.odom_mask[r]).sum(1),
                                         (fp & b.type_mask[r] & ~b.odom_mask[r]).sum(1),
                                         (fp & ~b.type_mask[r]).sum(1)], 1))
    out = {}
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    for k, a in sorted(acc.items()):
        f1, rej, ex = cat(a['f1']), cat(a['rej']), cat(a['exact'])
        o = {'nonempty_f1': float(f1.mean()) if len(f1) else None, 'n_nonempty': int(len(f1)),
             'empty_rejection': float(rej.mean()) if len(rej) else None, 'n_empty': int(len(rej)),
             'exact': float(ex.mean()), 'queries': int(len(ex)), 'unique_starts': len(a['unique'])}
        if a['fp']:
            fp = np.concatenate(a['fp'])
            o['fp_per_query'] = {'in_actual_domain': float(fp[:, 0].mean()), 'in_type_outside_domain': float(fp[:, 1].mean()),
                                 'outside_type': float(fp[:, 2].mean())}
        out[k] = o
    return out


def forward_reference(b):
    """The forward relation's macro F1 over its source-type singletons (same pairs as the converse's)."""
    out = {}
    for r in RELS:
        S = b.fx.onehot(b.fx.members(DOM[r]))
        pred, y = b.fwd(S, r), SS.image(b.fx.A[r], S)
        ne = y.any(1)
        f1 = 2 * (pred & y).sum(1) / np.maximum(pred.sum(1) + y.sum(1), 1)
        out[r] = {'nonempty_f1': float(f1[ne].mean()), 'empty_rejection': float((pred.sum(1) == 0)[~ne].mean())
                  if (~ne).any() else None, 'pair_accuracy': float((pred == y).mean())}
    return out


def pdom_reads(b):
    out = {}
    for r in RELS:
        p, dom, typ = b.pdom(r), b.odom_mask[r], b.type_mask[r]
        S = b.fx.onehot(b.fx.members(conv_dom(r)))
        same = (conv_hop(b, 'transpose', None, S, r) == conv_hop(b, 'transpose-pdom', None, S, r)).all(1).mean()
        out[r] = {'predicted_size': int(p.sum()), 'actual_domain_size': int(dom.sum()), 'type_size': int(typ.sum()),
                  'precision_vs_domain': float((p & dom).sum() / max(p.sum(), 1)),
                  'recall_vs_domain': float((p & dom).sum() / max(dom.sum(), 1)),
                  'precision_vs_type': float((p & typ).sum() / max(p.sum(), 1)),
                  'singleton_identity_with_transpose': float(same)}
    return out


def code_conditioning(b):
    tr = [RELS.index(r) for r in TRAIN_PAIRS]
    sv = np.linalg.svd(b.alpha[tr].numpy(), compute_uv=False)
    return {'training_code_singular_values': sv.tolist(), 'condition_number': float(sv[0] / sv[-1]),
            'all_code_singular_values': np.linalg.svd(b.alpha.numpy(), compute_uv=False).tolist()}


def timing(b, arm, net, reps=30, batch=256):
    rng = np.random.default_rng(0)
    S = np.stack([SS.sample_set(rng, b.fx.window('objects', rng), 4, b.n) for _ in range(batch)])
    ts = []
    for i in range(reps + 5):
        t0 = time.perf_counter()
        conv_hop(b, arm, net, S, 'owns')
        if i >= 5:
            ts.append(1000 * (time.perf_counter() - t0))
    return {'batch': batch, 'repeats': reps, 'warmup': 5,
            'converse_hop_and_read_ms_q25_q50_q75': [float(np.percentile(ts, p)) for p in (25, 50, 75)],
            'includes': 'converse hop plus read, CPU float32, one thread; union table and masks prebuilt'}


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
    suite, notes = eval_suite(b.fx)
    ph['load_calibrate_suite'] = time.perf_counter() - t0
    ph['calibration'] = b.cal_seconds
    res = {'d': d, 'loss': loss, 'arm': arm, 'seed': seed, 'base_checkpoint': b.ck, 'calibration': b.cal,
           'decoder': b.decoder, 'suite_notes': notes}
    rt = {}
    if arm == 'fixed':
        t1 = time.perf_counter()
        res['converse_calibration'] = b.calibrate_converse()
        ph['converse_calibration'] = time.perf_counter() - t1
        t1 = time.perf_counter()
        for r in RELS:
            b.union_table(r)
            b.pdom(r)
        ph['union_tables_and_predicted_domains'] = time.perf_counter() - t1
        res['arms'] = {}
        for a in FIXED:
            t1 = time.perf_counter()
            res['arms'][a] = evaluate(b, a, None, suite)
            ph[f'evaluation_{a}'] = time.perf_counter() - t1
            if a in ('transpose', 'transpose-union'):
                rt[f'timing_{a}'] = timing(b, a, None)
        res['forward_reference'] = forward_reference(b)
        res['predicted_domain'] = pdom_reads(b)
        res['code_conditioning'] = code_conditioning(b)
    else:
        net = make(arm, b, seed)
        params = sum(p.numel() for p in net.parameters())
        t1 = time.perf_counter()
        log = fit(b, net, seed)
        ph['training'] = time.perf_counter() - t1
        net.eval()
        t1 = time.perf_counter()
        res['strata'] = evaluate(b, arm, net, suite)
        ph['evaluation'] = time.perf_counter() - t1
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{key_of(task)}.pt'
        torch.save({k: v for k, v in net.state_dict().items() if not k.startswith('b.')}, ck)
        res.update(log=log, checkpoint={'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)})
        if arm == 'sandwich':
            I = torch.eye(d)
            res['sandwich_distance_from_identity'] = {'P': float((net.P - I).norm() / I.norm()),
                                                      'Q': float((net.Q - I).norm() / I.norm())}
        rt.update(trainable_parameters=params, parameter_bytes=4 * params, adam_moment_bytes=8 * params,
                  optimizer_steps=T, batch=BATCH, training_queries=T * BATCH, timing=timing(b, arm, net),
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

def strata(results, d, loss, arm, seed):
    if arm in FIXED:
        r = results.get(key_of((d, loss, 'fixed', seed)))
        return r and r['arms'][arm]
    r = results.get(key_of((d, loss, arm, seed)))
    return r and r['strata']


def m(st, k, what='nonempty_f1'):
    return st[k][what] if k in st and st[k][what] is not None else None


def values(st):
    prim = [m(st, f'hop/{r}/{s}') for r in HELD for s in ('single', '2-8', '9-16')]
    sets = [m(st, f'hop/{r}/{s}') for r in HELD for s in ('2-8', '9-16')]
    chain = [m(st, f'chain/heldout/L{k}/{s}') for k in (2, 3) for s in ('single', '2-8')]
    rej = [m(st, f'hop/{r}/{s}', 'empty_rejection') for r in HELD for s in ('out-single', 'out-sets')]
    mean = lambda x: float(np.mean(x)) if x and all(v is not None for v in x) else None
    return {'primary': mean(prim), 'sets_primary': mean(sets), 'chain': mean([v for v in chain if v is not None]),
            'rejection': mean(rej)}


def verdict(per_seed):
    ans = sum(v['primary'] >= .95 and v['chain'] >= .90 and v['rejection'] >= .95 for v in per_seed)
    part = sum(v['primary'] >= .80 for v in per_seed)
    return 'answers converse queries' if ans >= 3 else 'partial' if part >= 3 else 'fails'


def summarize(results):
    out = {'conditions': {}}
    for d, loss, role in CONDS:
        c = {'role': role, 'arms': {}, 'verdicts': {}, 'values': {}}
        for arm in FIXED + TRAINED:
            sts = [strata(results, d, loss, arm, s) for s in SEEDS]
            if not all(sts):
                continue
            keys = sorted(set().union(*[set(s) for s in sts]))
            c['arms'][arm] = {}
            for k in keys:
                row = {}
                for what in ('nonempty_f1', 'empty_rejection', 'exact'):
                    v = [s[k][what] for s in sts if k in s and s[k][what] is not None]
                    row[what] = float(np.mean(v)) if v else None
                fps = [s[k]['fp_per_query'] for s in sts if k in s and 'fp_per_query' in s[k]]
                if fps:
                    row['fp_per_query'] = {f: float(np.mean([x[f] for x in fps])) for f in fps[0]}
                row['queries'], row['unique_starts'] = sts[0][k]['queries'], sts[0][k]['unique_starts']
                c['arms'][arm][k] = row
            if arm != 'learned':
                vals = [values(s) for s in sts]
                c['values'][arm] = vals
                c['verdicts'][arm] = verdict(vals)
        v = c['values']
        if 'transpose' in v:
            ok3 = lambda arm, key: sum(x[key] >= .95 for x in v[arm]) >= 3
            c['flags'] = {
                'aggregation_limited': ok3('transpose-union', 'sets_primary') and not ok3('transpose', 'sets_primary'),
                'domain_limited': c['verdicts'].get('transpose-odom') == 'answers converse queries'
                and c['verdicts']['transpose'] != 'answers converse queries',
                'type_leakage': c['verdicts'].get('transpose-type') == 'answers converse queries'
                and c['verdicts']['transpose'] != 'answers converse queries'}
            c['learned_vs_transpose'] = {}
            for arm in TRAINED:
                if arm in v:
                    g = [a['primary'] - t['primary'] for a, t in zip(v[arm], v['transpose'])]
                    mg, pos = float(np.mean(g)), sum(x > 0 for x in g)
                    o = ('outperforms' if mg >= .02 and pos >= 3 else 'matches' if abs(mg) < .02
                         else 'worse' if mg <= -.02 else 'mixed')
                    c['learned_vs_transpose'][arm] = {'gain_per_seed': g, 'mean_gain': mg, 'outcome': o}
        fr = [results.get(key_of((d, loss, 'fixed', s))) for s in SEEDS]
        if all(fr):
            c['forward_reference'] = {r: float(np.mean([x['forward_reference'][r]['nonempty_f1'] for x in fr])) for r in RELS}
            c['predicted_domain'] = [x['predicted_domain'] for x in fr]
            c['code_conditioning'] = [x['code_conditioning'] for x in fr]
            c['converse_tau'] = [x['converse_calibration']['tau_per_relation'] for x in fr]
            c['forward_tau'] = [x['calibration']['tau_per_relation'] for x in fr]
        out['conditions'][f'd{d}-{loss}'] = c
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    tasks = [(d, loss, arm, s) for d, loss, _ in CONDS for s in SEEDS for arm in ('fixed',) + TRAINED]
    workers = int(os.environ.get('EV_WORKERS', '5'))
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=3) as pool:
        out = pool.map(Wrap(), tasks, chunksize=1)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_converse',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_scaling.py', 'experiments/set_norm_decoder.py',
                                                           'experiments/set_threshold_calibration.py')},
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
        print(cond, 'verdicts', cc['verdicts'])
        print('  flags', cc.get('flags'), 'learned vs transpose', {a: (x['outcome'], round(x['mean_gain'], 3))
                                                                     for a, x in cc.get('learned_vs_transpose', {}).items()})
        for arm, vals in cc['values'].items():
            print('  %-16s' % arm, [{k: (round(x, 3) if x is not None else None) for k, x in v.items()} for v in vals])
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
