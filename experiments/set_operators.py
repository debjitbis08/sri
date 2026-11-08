"""Frozen contract: docs/set-operators-v1.md. Operators trained on sets of entities from single facts.

Usage: EV_WORKERS=3 .venv/bin/python -m experiments.set_operators      (rerun to resume)
       EV_SMOKE=1 ... mechanics check (seed 450, all arms, 200 updates, exact construction, Stage 0 on one checkpoint)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import contextlib
import io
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

from experiments import durable as DUR
from experiments import number_systems as X
from experiments import relation_operator_space as V1

ROOT, nc = X.ROOT, X.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-operators-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-operators-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
V1_RUNS = ROOT / 'runs/relation-operator-space-v1'
STEPS = 200 if SMOKE else 4000
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
LR, BATCH, K, EVAL_SEED, PER_STRATUM, MAXTRAIN = 1e-3, 64, 4, 2032, 30, 8
RELS, N, DOM, RNG_, TRAIN2 = V1.RELS, V1.N, V1.DOM, V1.RNG_, V1.TRAIN2
STRATA = {'0': (0, 0), '1': (1, 1), '2-8': (2, 8), '9-16': (9, 16)}
FORMATS = ('edge', 'set-score', 'set-map', 'set-self')
ARMS = ([('bank', f, g, d) for f in FORMATS for g in ('linear', 'mlp') for d in (16, 32, 64, 128)] +
        [('free', f, 'mlp', d) for f in ('set-score', 'set-map') for d in (32, 128)])


def arm_name(ops, fmt, g, d):
    return f'{ops}-{fmt}-{g}-d{d}'


def image(A, S):
    """S: (q, N) bool -> (q, N) bool image under adjacency A."""
    return (S.astype(np.int64) @ A.astype(np.int64)) > 0


def counts(A, S):
    return S.astype(np.int64) @ A.astype(np.int64)


# ---------------------------------------------------------------- model

class SetModel(nn.Module):
    def __init__(self, ops, g, d, seed, fx=None):
        super().__init__()
        self.ops_kind, self.g_kind, self.d = ops, g, d
        R = len(RELS)
        if ops == 'exact':
            q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
            Xc = q[:N].float()                                  # orthonormal rows
            self.E = nn.Parameter(Xc, requires_grad=False)
            A = torch.tensor(np.stack([fx.A[r] for r in RELS]), dtype=torch.float32)
            self.M = nn.Parameter(torch.einsum('ni,rmn,mj->rij', Xc, A, Xc), requires_grad=False)  # sum_(a,b) x_b x_a^T
            self.beta = nn.Parameter(torch.tensor(-.5), requires_grad=False)
            return
        g_ent = torch.Generator().manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 100000)
        self.E = nn.Parameter(torch.randn(N, d, generator=g_ent) / d ** .5)
        self.beta = nn.Parameter(torch.tensor(0.))
        if ops == 'free':
            self.M = nn.Parameter(torch.randn(R, d, d, generator=gen) / d ** .5)
        else:
            self.B = nn.Parameter(torch.randn(K, d, d, generator=gen) / d ** .5)
            self.alpha = nn.Parameter(torch.randn(R, K, generator=gen) / K ** .5)
        if g == 'mlp':
            self.W1 = nn.Parameter(torch.randn(2 * d, d, generator=gen) / d ** .5)
            self.W2 = nn.Parameter(torch.zeros(d, 2 * d))

    def ops(self):
        if self.ops_kind in ('free', 'exact'):
            return self.M
        return torch.einsum('rk,kij->rij', self.alpha, self.B)

    def g(self, u):
        if self.g_kind == 'mlp':
            return u + F.relu(u @ self.W1.T) @ self.W2.T
        return u

    def hop(self, v, r, M):
        """v (B, d), r (B,) relation indices."""
        return self.g(torch.einsum('bij,bj->bi', M[r], v))

    def code(self, S):
        return torch.as_tensor(S, dtype=torch.float32) @ self.E

    def score(self, v):
        return v @ self.E.T + self.beta


# ---------------------------------------------------------------- sampling

def sample_set(rng, cls_members, size):
    size = min(size, len(cls_members))
    S = np.zeros(N, bool)
    if size:
        S[rng.choice(cls_members, size, replace=False)] = True
    return S


def eval_sets(fx):
    """Fixed evaluation sets: per relation (acquisition) and per chain type (set chains), by size stratum."""
    rng = np.random.default_rng(EVAL_SEED)
    out = {}
    keys = [(r,) for r in RELS] + fx.held2 + fx.types[3]
    for t in keys:
        mem = V1.members(DOM[t[0]])
        out[t] = {}
        for st, (lo, hi) in STRATA.items():
            seen, sets = set(), []
            for _ in range(PER_STRATUM * 20):
                if len(sets) >= PER_STRATUM:
                    break
                S = sample_set(rng, mem, int(rng.integers(lo, hi + 1)))
                key = S.tobytes()
                if key not in seen:
                    seen.add(key)
                    sets.append(S)
            out[t][st] = np.stack(sets)
    return out


def batch(fx, fmt, rng, seen):
    """Returns list of (seq, S) with seq a tuple of 1 or 2 relations."""
    qs = []
    n_pair = BATCH // 2 if fmt == 'set-self' else 0
    for _ in range(BATCH - n_pair):
        r = RELS[rng.integers(len(RELS))]
        size = 1 if fmt == 'edge' else int(rng.integers(0, MAXTRAIN + 1))
        S = sample_set(rng, V1.members(DOM[r]), size)
        qs.append(((r,), S))
        seen.add((r, S.tobytes()))
    for _ in range(n_pair):
        t = TRAIN2[rng.integers(len(TRAIN2))]
        S = sample_set(rng, V1.members(DOM[t[0]]), int(rng.integers(0, MAXTRAIN + 1)))
        qs.append((t, S))
        seen.add((t, S.tobytes()))
    return qs


def loss_on(model, fx, fmt, qs):
    M = model.ops()
    tot = 0.
    groups = {}
    for t, S in qs:
        groups.setdefault(len(t), []).append((t, S))
    mp = []
    for k, g in groups.items():
        S = np.stack([s for _, s in g])
        v = model.code(S)
        y = S
        for h in range(k):
            r = torch.tensor([RELS.index(t[h]) for t, _ in g])
            v = model.hop(v, r, M)
            y = np.stack([image(fx.A[t[h]], y[i:i + 1])[0] for i, (t, _) in enumerate(g)])
        tot = tot + F.binary_cross_entropy_with_logits(model.score(v), torch.tensor(y, dtype=torch.float32),
                                                       reduction='sum')
        if fmt == 'set-map' and k == 1:
            target = model.code(y).detach()
            mp.append(((v - target) ** 2).sum(1) / model.d)
    loss = tot / (len(qs) * N)
    if mp:
        loss = loss + torch.cat(mp).mean()
    return loss


def fit(model, fx, fmt, seed):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    rng = np.random.default_rng([seed, FORMATS.index(fmt)])
    seen, log, exposures, labels = set(), [], 0, 0
    for step in range(1, STEPS + 1):
        qs = batch(fx, fmt, rng, seen)
        exposures += len(qs)
        labels += len(qs) * N
        loss = loss_on(model, fx, fmt, qs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, STEPS // 20) == 0 or step == STEPS:
            log.append([step, loss.item()])
    return log, seen, exposures, labels


# ---------------------------------------------------------------- reads

def best_threshold_f1(s, y):
    """Oracle-assisted: best F1 over all distinct thresholds (ties accepted together), incl. predict-none."""
    order = np.argsort(-s, kind='stable')
    ss, hh = s[order], y[order]
    tp = np.cumsum(hh)
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])          # last index of each tie block
    j = ends + 1
    f1 = 2 * tp[ends] / (j + y.sum())
    return float(max(0., f1.max()))


def topk_f1(s, y):
    k = int(y.sum())
    pred = np.zeros_like(y)
    pred[np.argsort(-s, kind='stable')[:k]] = True
    tp = (pred & y).sum()
    return float(2 * tp / (2 * k)) if k else None


def separable(s, y):
    return bool(s[y].min() > s[~y].max()) if y.any() and (~y).any() else None


def summarize_sets(s, y):
    return V1.type_summary(V1.query_metrics(s, y))


def run_chain(model, M, seq, S, forced=False):
    """Free-running or teacher-forced latent scores for input sets S (q, N) along seq; also states per hop."""
    v = model.code(S)
    cur = S
    states, inter = [], []
    for h, r in enumerate(seq):
        inp = model.code(cur) if (forced and h > 0) else v
        v = model.hop(inp, torch.full((len(S),), RELS.index(r)), M)
        cur = image(model._A[r], cur)
        states.append(v)
        inter.append(cur)
    return model.score(v).numpy(), states, inter


def edge_table(model, M):
    return torch.stack([model.score(model.hop(model.E, torch.full((N,), r), M)) for r in range(len(RELS))]).numpy()


def evaluate(model, fx, evsets):
    model._A = fx.A
    out = {}
    with torch.no_grad():
        M = model.ops()
        Xc = model.E.detach().numpy()
        # acquisition: canonical decoding and single hops on fresh sets
        acq = {}
        for r in RELS:
            for st, Ss in evsets[(r,)].items():
                dec = model.score(model.code(Ss)).numpy()
                hop = model.score(model.hop(model.code(Ss), torch.full((len(Ss),), RELS.index(r)), M)).numpy()
                acq[f'{r}/{st}'] = {'decode': summarize_sets(dec, Ss), 'hop': summarize_sets(hop, image(fx.A[r], Ss)),
                                    'n_sets': len(Ss)}
        out['acquisition'] = acq
        # singleton chains (v1 test), three readouts
        T = edge_table(model, M)
        per = {'latent': {}, 'forced': {}, 'entity_set': {}}
        raw, bt, margins = {}, {}, {}
        for k in (1, 2, 3, 4):
            for t in fx.types[k]:
                st, y = fx.oracle[t]
                S = np.zeros((len(st), N), bool)
                S[np.arange(len(st)), st] = True
                s, _, _ = run_chain(model, M, t, S)
                sf, _, _ = run_chain(model, M, t, S, forced=True)
                es = T[RELS.index(t[0])][st] if k == 1 else V1.entity_set_scores(T, t, st)
                per['latent'][t] = summarize_sets(s, y)
                per['forced'][t] = summarize_sets(sf, y)
                per['entity_set'][t] = summarize_sets(es, y)
                raw[t] = s
                ne = y.any(1)
                bt[t] = V1.mean_or_none([best_threshold_f1(s[i], y[i]) for i in np.flatnonzero(ne)]) if ne.any() else None
                mg = [float(s[i][y[i]].min() - s[i][~y[i]].max()) for i in np.flatnonzero(ne)]
                margins[t] = V1.mean_or_none(mg) if mg else None
        out['strata'] = {ro: V1.strata(fx, v) for ro, v in per.items()}
        out['special'] = order_identity(fx, raw)
        out['best_threshold'] = strata_scalar(fx, bt)
        out['margin'] = strata_scalar(fx, margins)
        out['per_type'] = {ro: {'/'.join(t): m for t, m in v.items()} for ro, v in per.items()}
        # set chains
        sc = {}
        for t in fx.held2 + fx.types[3]:
            for st in ('2-8', '9-16'):
                Ss = evsets[t][st]
                y = Ss
                for r in t:
                    y = image(fx.A[r], y)
                s, _, _ = run_chain(model, M, t, Ss)
                sf, _, _ = run_chain(model, M, t, Ss, forced=True)
                sc[('/'.join(t), st)] = {'latent': summarize_sets(s, y), 'forced': summarize_sets(sf, y)}
        out['set_chains'] = set_chain_strata(fx, sc)
        # state reads: residuals on singleton chains of length 3
        res = {'free': {1: [], 2: [], 3: []}, 'forced': {1: [], 2: [], 3: []}}
        zero = 0
        for t in fx.types[3]:
            if 'likes' in t:
                continue
            st, _ = fx.oracle[t]
            S = np.zeros((len(st), N), bool)
            S[np.arange(len(st)), st] = True
            for mode in ('free', 'forced'):
                _, states, inter = run_chain(model, M, t, S, forced=(mode == 'forced'))
                for h in range(3):
                    tgt = model.code(inter[h])
                    nt = tgt.norm(dim=1)
                    ok = nt > 0
                    zero += int((~ok).sum())
                    res[mode][h + 1] += ((states[h][ok] - tgt[ok]).norm(dim=1) / nt[ok]).tolist()
        out['residual'] = {m: {h: V1.mean_or_none(v) for h, v in d.items()} for m, d in res.items()}
        out['residual_zero_targets_excluded'] = zero
        Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        G = np.abs(Xn @ Xn.T)
        out['gram'] = {'mean_abs_offdiag_cosine': float((G.sum() - np.trace(G)) / (N * (N - 1))),
                       'code_norm_mean': float(np.linalg.norm(Xc, axis=1).mean()),
                       'code_norm_min': float(np.linalg.norm(Xc, axis=1).min())}
        out['beta'] = float(model.beta)
    return out


def strata_scalar(fx, d):
    acc = {}
    for t, v in d.items():
        if v is None:
            continue
        acc.setdefault(f'L{len(t)}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}', []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def set_chain_strata(fx, sc):
    acc = {}
    for (t, st), m in sc.items():
        tt = tuple(t.split('/'))
        key = f'L{len(tt)}/{fx.stratum(tt)}/{"likes" if "likes" in tt else "structured"}/{st}'
        acc.setdefault(key, []).append(m)
    out = {}
    for key, ms in acc.items():
        out[key] = {ro: {f: V1.mean_or_none([np.nan if m[ro][f] is None else m[ro][f] for m in ms])
                         for f in ('f1', 'exact', 'ap', 'empty_rejection')} for ro in ('latent', 'forced')}
        out[key]['types'] = len(ms)
    return out


def order_identity(fx, raw):
    sf, fs, ff = raw[('step', 'flip')], raw[('flip', 'step')], raw[('flip', 'flip')]
    st, ysf = fx.oracle[('step', 'flip')]
    _, yfs = fx.oracle[('flip', 'step')]
    _, yff = fx.oracle[('flip', 'flip')]
    elig = [i for i in range(len(st)) if ysf[i].sum() == 1 and yfs[i].sum() == 1 and (ysf[i] != yfs[i]).any()]
    o = []
    for i in elig:
        e1, e2 = int(np.flatnonzero(ysf[i])[0]), int(np.flatnonzero(yfs[i])[0])
        o += [sf[i, e1] > sf[i, e2], fs[i, e2] > fs[i, e1]]
    idel = [i for i in range(len(st)) if yff[i].sum() == 1 and yff[i, st[i]]]
    return {'order_eligible': len(elig), 'order_starts': len(st), 'order_rate': V1.mean_or_none(o),
            'identity_eligible': len(idel), 'identity_exact': V1.mean_or_none([((ff[i] > 0) == yff[i]).all() for i in idel])}


def fixture_reads(fx):
    """Oracle intermediate set sizes and maximum path multiplicity per stratum (singleton chains)."""
    out = {}
    for k in (2, 3, 4):
        for t in fx.types[k]:
            st, _ = fx.oracle[t]
            S = np.zeros((len(st), N), bool)
            S[np.arange(len(st)), st] = True
            cnt = S.astype(np.int64)
            sizes, mult = [], 0
            for h, r in enumerate(t):
                cnt = cnt @ fx.A[r].astype(np.int64)
                if h < len(t) - 1:
                    sizes += (cnt > 0).sum(1).tolist()
                mult = max(mult, int(cnt.max()))
            key = f'L{k}/{fx.stratum(t)}/{"likes" if "likes" in t else "structured"}'
            o = out.setdefault(key, {'max_intermediate_size': 0, 'over_8_fraction': [], 'max_path_multiplicity': 0})
            o['max_intermediate_size'] = max(o['max_intermediate_size'], max(sizes))
            o['over_8_fraction'] += [s > MAXTRAIN for s in sizes]
            o['max_path_multiplicity'] = max(o['max_path_multiplicity'], mult)
    for o in out.values():
        o['over_8_fraction'] = float(np.mean(o['over_8_fraction']))
    return out


def acquisition_gate(r, singleton_strata):
    a = r['acquisition']
    f1 = [a[f'{rel}/{st}']['hop']['f1'] for rel in RELS if rel != 'likes' for st in ('1', '2-8')
          if a[f'{rel}/{st}']['hop']['f1'] is not None]
    rej = [a[f'{rel}/{st}']['hop']['empty_rejection'] for rel in RELS if rel != 'likes' for st in ('0', '1', '2-8')
           if a[f'{rel}/{st}']['hop']['empty_rejection'] is not None]
    e = singleton_strata.get('L1/edge/structured', {})
    edge_ok = (e.get('f1') or 0) >= .95 and (e.get('empty_rejection') or 0) >= .95
    hop_f1, hop_rej = V1.mean_or_none(f1), V1.mean_or_none(rej)
    return {'edge_precondition': edge_ok, 'single_hop_set_f1': hop_f1, 'single_hop_empty_rejection': hop_rej,
            'passes': bool(edge_ok and hop_f1 is not None and hop_f1 >= .95 and hop_rej is not None and hop_rej >= .95)}


# ---------------------------------------------------------------- stage 0

def stage0(tag):
    torch.set_num_threads(1)
    fx = V1.Fixture()
    kind, regime, Kk, d, seed = parse_v1(tag)
    ck = V1_RUNS / f'{tag}.pt'
    model = V1.Model(kind, Kk, d, seed)
    model.load_state_dict(torch.load(ck))
    res = {'tag': tag, 'checkpoint_sha256': nc.sha256(ck)}
    with torch.no_grad():
        Xc, M = model.codes(), model.ops()
        bt, tk, sep, z = {}, {}, {}, {}
        for k in (2, 3, 4):
            for t in fx.types[k]:
                st, y = fx.oracle[t]
                s = model.latent([RELS.index(r) for r in t], torch.as_tensor(st), Xc, M).numpy()
                ne = np.flatnonzero(y.any(1))
                if not len(ne):
                    continue
                bt[t] = float(np.mean([best_threshold_f1(s[i], y[i]) for i in ne]))
                tk[t] = float(np.mean([topk_f1(s[i], y[i]) for i in ne]))
                sp = [separable(s[i], y[i]) for i in ne]
                sep[t] = V1.mean_or_none([x for x in sp if x is not None])
                z[t] = V1.type_summary(V1.query_metrics(s, y))['f1']
        dist = {1: [], 2: []}
        excluded = 0
        for k in (1, 2):
            for t in fx.types[k]:
                if 'likes' in t:
                    continue
                st, y = fx.oracle[t]
                v = Xc[torch.as_tensor(st)]
                for r in t:
                    v = torch.einsum('ij,bj->bi', M[RELS.index(r)], v)
                tgt = torch.as_tensor(y, dtype=torch.float32) @ Xc
                for i in range(len(st)):
                    if tgt[i].norm() == 0 or v[i].norm() == 0:
                        excluded += 1
                        continue
                    dist[k].append((float(F.cosine_similarity(v[i], tgt[i], dim=0)), float(v[i].norm() / tgt[i].norm())))
    res['best_threshold_f1'] = strata_scalar(fx, bt)
    res['oracle_size_topk_f1'] = strata_scalar(fx, tk)
    res['separability'] = strata_scalar(fx, sep)
    res['zero_cutoff_f1'] = strata_scalar(fx, z)
    res['distance'] = {h: {'cosine': V1.mean_or_none([c for c, _ in v]), 'norm_ratio_median': float(np.median([n for _, n in v]))
                           if v else None, 'n': len(v)} for h, v in dist.items()}
    res['distance_excluded_zero_norm'] = excluded
    return res


def parse_v1(tag):
    for kind, regime, Kk, d in V1.ARMS:
        for s in (450, 451, 452, 453):
            if f'{V1.arm_name(kind, regime, Kk, d)}-seed{s}' == tag:
                return kind, regime, Kk, d, s
    raise KeyError(tag)


def v1_tags():
    tags = [f'{V1.arm_name(k, r, Kk, d)}-seed{s}' for k, r, Kk, d in V1.ARMS if k != 'mlp' for s in (450, 451, 452, 453)]
    return ['bank-unit-K4-d32-path-seed450'] if SMOKE else tags


# ---------------------------------------------------------------- tasks

def run(job):
    torch.set_num_threads(1)
    ph = {}

    @contextlib.contextmanager
    def phase(name):
        w, c = time.perf_counter(), time.process_time()
        yield
        ph[name] = {'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c}
    if job[0] == 'stage0':
        with phase('stage0'):
            res = stage0(job[1])
        return res, {'phases': ph}
    ops, fmt, g, d, seed, tag = job
    with phase('generation'):
        fx = V1.Fixture()
        evs = eval_sets(fx)
        model = SetModel(ops, g, d, seed, fx)
    log, seen, exposures, labels = [], set(), 0, 0
    if ops != 'exact':
        with phase('training'):
            log, seen, exposures, labels = fit(model, fx, fmt, seed)
    with phase('evaluation'):
        ev = evaluate(model, fx, evs)
    overlap, total = 0, 0
    for t in [(r,) for r in RELS]:
        for st, Ss in evs[t].items():
            for S in Ss:
                total += 1
                overlap += (t[0], S.tobytes()) in seen
    with phase('save'):
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{tag}.pt'
        torch.save(model.state_dict(), ck)
    res = {'arm': tag.rsplit('-seed', 1)[0], 'ops': ops, 'format': fmt, 'cleanup': g, 'd': d, 'seed': seed,
           'log': log, **ev, 'eval_set_overlap_with_training': {'overlap': overlap, 'total': total},
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    res['gates'] = {'acquisition': acquisition_gate(res, ev['strata']['latent']),
                    'composition': V1.gate(ev['strata']['latent'], ev['special'])}
    sc = ev['set_chains'].get('L2/held2/structured/2-8', {}).get('latent', {}).get('f1')
    res['gates']['set_chain'] = {'f1': sc, 'passes': sc is not None and sc >= .90}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rt = {'phases': ph, 'optimizer_steps': STEPS if ops != 'exact' else 0, 'batch': BATCH,
          'distinct_supervised_queries': len(seen), 'query_exposures': exposures, 'candidate_labels': labels,
          'trainable_parameters': params, 'parameter_bytes': params * 4, 'gradient_bytes': params * 4,
          'adam_moment_bytes': params * 8, 'checkpoint_bytes': ck.stat().st_size,
          'raw_training_examples_retained_on_disk': False}
    return res, rt


def task(job):
    w, c = time.perf_counter(), time.process_time()
    res, rt = run(job)
    rt.update(wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    key = job[1] if job[0] == 'stage0' else job[-1]
    print(f'Finished {key}', flush=True)
    return key, res, rt


def summarize(results):
    out = {}
    arms = dict.fromkeys(r['arm'] for r in results.values() if 'arm' in r)
    for arm in arms:
        rs = [r for r in results.values() if r.get('arm') == arm]
        def st(f):
            xs = [f(r) for r in rs]
            xs = [x for x in xs if x is not None]
            return {'mean': float(np.mean(xs)), 'min': min(xs), 'max': max(xs)} if xs else None
        g = lambda ro, key, f='f1': st(lambda r: (r['strata'][ro].get(key) or {}).get(f))
        out[arm] = {
            'acquisition': {'passes_seeds': [r['gates']['acquisition']['passes'] for r in rs],
                            'single_hop_f1': st(lambda r: r['gates']['acquisition']['single_hop_set_f1']),
                            'single_hop_empty_rejection': st(lambda r: r['gates']['acquisition']['single_hop_empty_rejection']),
                            'decode_2_8': st(lambda r: V1.mean_or_none([r['acquisition'][f'{x}/2-8']['decode']['f1'] for x in RELS if x != 'likes'])),
                            'decode_9_16': st(lambda r: V1.mean_or_none([r['acquisition'][f'{x}/9-16']['decode']['f1'] for x in RELS if x != 'likes'])),
                            'hop_9_16': st(lambda r: V1.mean_or_none([r['acquisition'][f'{x}/9-16']['hop']['f1'] for x in RELS if x != 'likes'
                                                                      if r['acquisition'][f'{x}/9-16']['hop']['f1'] is not None]))},
            'composition_seeds': [r['gates']['composition']['composition_works'] for r in rs],
            'set_chain_seeds': [r['gates']['set_chain']['passes'] for r in rs],
            'checks_mean': {c: st(lambda r, c=c: r['gates']['composition']['checks'][c]) for c in rs[0]['gates']['composition']['checks']},
            'singleton': {ro: {k: g(ro, k) for k in ('L1/edge/structured', 'L2/train2/structured', 'L2/held2/structured',
                                                     'L3/trained-adj/structured', 'L3/novel-adj/structured',
                                                     'L4/trained-adj/structured', 'L4/novel-adj/structured')}
                          for ro in ('latent', 'forced', 'entity_set')},
            'set_chains': {k: {ro: st(lambda r, k=k, ro=ro: (r['set_chains'].get(k) or {}).get(ro, {}).get('f1'))
                               for ro in ('latent', 'forced')}
                           for k in ('L2/held2/structured/2-8', 'L2/held2/structured/9-16',
                                     'L3/novel-adj/structured/2-8', 'L3/novel-adj/structured/9-16')},
            'best_threshold': {k: st(lambda r, k=k: r['best_threshold'].get(k)) for k in ('L2/held2/structured', 'L3/novel-adj/structured')},
            'residual': {m: {h: st(lambda r, m=m, h=h: r['residual'][m][h]) for h in ('1', '2', '3')} for m in ('free', 'forced')},
            'gram_offdiag': st(lambda r: r['gram']['mean_abs_offdiag_cosine']),
            'code_norm': st(lambda r: r['gram']['code_norm_mean']), 'beta': st(lambda r: r['beta'])}
    s0 = [r for r in results.values() if 'tag' in r]
    if s0:
        groups = {}
        for r in s0:
            groups.setdefault(r['tag'].rsplit('-seed', 1)[0], []).append(r)
        out['stage0'] = {a: {f: {k: float(np.mean([x[f].get(k) for x in rs if x[f].get(k) is not None]))
                                 for k in ('L2/held2/structured', 'L3/novel-adj/structured', 'L4/novel-adj/structured')}
                             for f in ('zero_cutoff_f1', 'best_threshold_f1', 'oracle_size_topk_f1', 'separability')}
                         | {'distance': {h: float(np.mean([x['distance'][h]['cosine'] for x in rs if x['distance'][h]['cosine'] is not None]))
                                         for h in ('1', '2')}}
                         for a, rs in groups.items()}
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    jobs = [('stage0', t) for t in v1_tags()]
    jobs += [('exact', 'none', 'linear', 128, 0, 'exact-d128')]
    jobs += [(o, f, g, d, s, f'{arm_name(o, f, g, d)}-seed{s}') for o, f, g, d in ARMS for s in SEEDS]
    with __import__('multiprocessing').get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = pool.map(Wrap(RUNS / 'done'), jobs, chunksize=1)
    results = DUR.roundtrip({k: r for k, r, _ in out})
    fx = V1.Fixture()
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT), 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_operator_space.py',
                                                              'experiments/durable.py', 'experiments/number_systems.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cpu_model': next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                             if s.startswith('model name')), None),
          'blas_configuration': blas, 'torch_configuration': torch.__config__.show(),
          'seed_policy': f'seeds {SEEDS}; split 2031; evaluation sets {EVAL_SEED}; exact construction seed 0',
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for _, _, r in out)),
          'tasks': {k: r for k, _, r in out},
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'whole_job_peak_memory_bytes': None, 'whole_job_peak_memory_reason': 'Only per-process ru_maxrss measured',
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'steps': STEPS, 'lr': LR,
                                                     'fixture_reads': fixture_reads(fx), 'results': results},
                                                    sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    summary = DUR.roundtrip(summarize(results))
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    for arm, x in summary.items():
        if arm == 'stage0':
            continue
        sl = x['singleton']['latent']
        f = lambda v: None if v is None else round(v['mean'], 2)
        print(f"{arm:28s} acq {x['acquisition']['passes_seeds']} hop {f(x['acquisition']['single_hop_f1'])} "
              f"held2 {f(sl['L2/held2/structured'])} L3n {f(sl['L3/novel-adj/structured'])} "
              f"L4n {f(sl['L4/novel-adj/structured'])} set2-8 {f(x['set_chains']['L2/held2/structured/2-8']['latent'])} "
              f"comp {x['composition_seeds']}", flush=True)


class Wrap:
    """Durable wrapper keyed by job name (same record format and checks as experiments/durable.py)."""
    def __init__(self, done):
        self.done = done

    def __call__(self, job):
        key = job[1] if job[0] == 'stage0' else job[-1]
        return _durable(job, key, self.done)


def _durable(job, key, done):
    import gzip
    path = Path(done) / f'{key}.json.gz'
    if path.exists():
        try:
            return DUR.load(path)
        except (OSError, ValueError, json.JSONDecodeError, EOFError):
            pass
    k, res, rt = task(job)
    ck = res.get('checkpoint')
    if ck is not None:
        DUR.fsync_path(ROOT / ck['file'])
    o = DUR.roundtrip((k, res, rt))
    DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
    return o[0], o[1], o[2]


if __name__ == '__main__':
    main()
