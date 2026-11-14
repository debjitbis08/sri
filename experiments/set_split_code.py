"""Frozen contract: docs/set-split-code-v1.md. Position codes per context, shared operators, context-local decoding.

Usage: EV_WORKERS=4 .venv/bin/python -m experiments.set_split_code      (rerun to resume)
       EV_SMOKE=1 ... mechanics check and timing (seed 460, 200 updates, s in {1, 8, 64}, short binds)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import contextlib
import gzip
import io
import json
import multiprocessing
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
from experiments import set_scaling as S

ROOT, nc = X.ROOT, X.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-split-code-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-split-code-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (460,) if SMOKE else (460, 461, 462, 463)
LR, BATCH, K, MAXTRAIN = S.LR, S.BATCH, S.K, S.MAXTRAIN
RELS, DOM, STRUCT = S.RELS, S.DOM, S.STRUCT
N1 = V1.N
SCALES = (1, 8, 64) if SMOKE else (1, 2, 4, 8, 16, 64)
D_GRID = (32, 96) if SMOKE else (24, 32, 48, 64, 96)
BIND_D = (96,) if SMOKE else (64, 96)
FLAT = ((8, 64),) if SMOKE else ((2, 64), (4, 64), (8, 64), (8, 256), (8, 384))
T_MAIN, SMOKE_STEPS = 16000, 200
SNAPS = (100, 200) if SMOKE else (250, 500, 1000, 2250, 4500, 9000)
FULL_SNAPS = (200,) if SMOKE else (2250, 9000)
BINDS = (('bce', 'all'), ('bce', 'converse'), ('bce', 'half'), ('base', 'all'))
WITHHELD = ('child', 'near')
HALF_SEED, TRAIN_STREAM, BIND_STREAM = 2041, 11, 12
EVAL_CTX, SNAP_PAIRS, CURVE_POINTS = 8, 4, 8

STRUCT_IDX = [RELS.index(r) for r in STRUCT]
MEM = {r: V1.members(DOM[RELS[r]]) for r in range(len(RELS))}
FX1 = S.get_fixture('base')
A1 = np.stack([FX1.A[r] for r in RELS]).astype(np.float32)
ROWS = [(r, int(a)) for r in STRUCT_IDX for a in MEM[r]]


def t_fit(s):
    return SMOKE_STEPS if SMOKE else max(T_MAIN, 2000 * s)


# ---------------------------------------------------------------- data

def batch(rng, s, rel_idx, src):
    """One query per row: a relation, a context and a set of sources inside that context (local indices)."""
    rs, cs = np.empty(BATCH, np.int64), np.empty(BATCH, np.int64)
    Sl = np.zeros((BATCH, N1), bool)
    for q in range(BATCH):
        r = rel_idx[int(rng.integers(len(rel_idx)))]
        size = int(rng.integers(0, MAXTRAIN + 1))
        cs[q] = int(rng.integers(s))
        mem = src[r]
        size = min(size, len(mem))
        if size:
            Sl[q, rng.choice(mem, size, replace=False)] = True
        rs[q] = r
    return rs, cs, Sl


def global_index(fx):
    """G[c, local] = index in the copies fixture of context c's entity; checked against the base structure."""
    G = np.empty((fx.s, N1), np.int64)
    for k, cl in enumerate(V1.CLASSES):
        loc = V1.members(cl)
        for c in range(fx.s):
            G[c, loc] = fx.start[cl] + V1.SIZES[k] * c + (loc - V1.START[cl])
    for r in STRUCT:
        for c in range(fx.s):
            assert (fx.A[r][np.ix_(G[c], G[c])] == FX1.A[r]).all(), 'context is not the base structure'
    return G


def told_spec(told):
    """Relations sampled, sources per relation, and the untold rows (relation, source)."""
    if told == 'all':
        return STRUCT_IDX, MEM, []
    if told == 'converse':
        rel = [r for r in STRUCT_IDX if RELS[r] not in WITHHELD]
        return rel, MEM, [(r, a) for r, a in ROWS if RELS[r] in WITHHELD]
    rng = np.random.default_rng(HALF_SEED)
    keep = {r: rng.random(len(MEM[r])) < .5 for r in STRUCT_IDX}
    src = {r: MEM[r][keep[r]] for r in STRUCT_IDX}
    return STRUCT_IDX, src, [(r, int(a)) for r in STRUCT_IDX for a in MEM[r][~keep[r]]]


# ---------------------------------------------------------------- model

class Split(nn.Module):
    """One table of position codes per context; one operator bank and one bias for all contexts."""

    def __init__(self, s, d, seed):
        super().__init__()
        self.s, self.d = s, d
        g_ent = torch.Generator().manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 100000)
        self.E = nn.Parameter(torch.randn(s, N1, d, generator=g_ent) / d ** .5)
        self.beta = nn.Parameter(torch.tensor(0.))
        self.B = nn.Parameter(torch.randn(K, d, d, generator=gen) / d ** .5)
        self.alpha = nn.Parameter(torch.randn(len(RELS), K, generator=gen) / K ** .5)

    def ops(self):
        return torch.einsum('rk,kij->rij', self.alpha, self.B)


def hop_loss(E, M, beta, rs, cs, Sl, kind, d):
    """Membership loss over the context's own entities, plus the detached mapping loss when kind is 'base'."""
    order = np.argsort(rs, kind='stable')
    rs, cs, Sl = rs[order], cs[order], Sl[order]
    Sf = Sl.astype(np.float32)
    y = torch.as_tensor(np.einsum('bn,bnm->bm', Sf, A1[rs]) > 0, dtype=torch.float32)
    Ec = E[torch.as_tensor(cs)]
    v0 = torch.bmm(torch.as_tensor(Sf).unsqueeze(1), Ec).squeeze(1)
    Ms = M.unbind(0)
    v = torch.cat([v0[torch.as_tensor(rs == r)] @ Ms[r].T for r in np.unique(rs)])
    sc = torch.bmm(Ec, v.unsqueeze(2)).squeeze(2) + beta
    loss = F.binary_cross_entropy_with_logits(sc, y, reduction='sum') / (len(rs) * N1)
    if kind == 'base':
        tgt = torch.bmm(y.unsqueeze(1), Ec).squeeze(1).detach()
        loss = loss + (((v - tgt) ** 2).sum(1) / d).mean()
    return loss


def view(model, E):
    """A one-context model in set_scaling's form, so that its reads and gates apply unchanged."""
    m = S.Model('bank', model.d, 0, FX1)
    with torch.no_grad():
        m.E.copy_(E)
        m.B.copy_(model.B)
        m.alpha.copy_(model.alpha)
        m.beta.copy_(model.beta)
    return m


# ---------------------------------------------------------------- reads

def rows_read(v, M, rows):
    """Singleton single-hop queries for the given (relation, source) rows, scored over the context."""
    by = {}
    for r, a in rows:
        by.setdefault(r, []).append(a)
    out, sc_all, y_all = {}, [], []
    with torch.no_grad():
        for r, idx in by.items():
            Sm = FX1.onehot(np.array(idx))
            sc = v.score(v.code(Sm) @ M[r].T).numpy()
            y = S.image(FX1.A[RELS[r]], Sm)
            out[RELS[r]] = S.summ(sc, y)
            sc_all.append(sc)
            y_all.append(y)
    if sc_all:
        out['all'] = S.summ(np.concatenate(sc_all), np.concatenate(y_all))
    return {k: {f: m[f] for f in ('f1', 'exact', 'empty_rejection', 'n_nonempty', 'n_empty')} for k, m in out.items()}


def full_read(v):
    ev = S.evaluate(v, FX1, EVW1, None)
    acq = ev['acquisition']['windowed']
    return {'gate': ev['gate'], 'code_norm_mean': ev['geometry']['code_norm_mean'],
            'hop_f1_singleton': {r: acq[f'{r}/1']['hop']['f1'] for r in STRUCT}}


def match(Ea, Eb):
    """Each row of Ea goes to its nearest row of Eb by cosine. Is that map a symmetry of the structure?"""
    a, b = F.normalize(Ea, dim=1), F.normalize(Eb, dim=1)
    cos = a @ b.T
    nn_ = cos.argmax(1).numpy()
    edges = kept = 0
    for r in STRUCT:
        i, j = np.nonzero(FX1.A[r])
        edges += len(i)
        kept += int(FX1.A[r][nn_[i], nn_[j]].sum())
    rel = (Ea - Eb[nn_]).norm(dim=1) / Eb[nn_].norm(dim=1)
    return nn_, {'distinct_images': len(set(nn_.tolist())) / N1, 'class_preserved': float((V1.CLS[nn_] == V1.CLS).mean()),
                 'edges_preserved': kept / edges, 'identity_map': float((nn_ == np.arange(N1)).mean()),
                 'median_relative_distance': float(rel.median()), 'mean_cosine': float(cos.max(1).values.mean())}


def gate_mean(reads):
    keys = reads[0]['gate']['values'].keys()
    vals = {k: V1.mean_or_none([np.nan if r['gate']['values'][k] is None else r['gate']['values'][k] for r in reads])
            for k in keys}
    p = S.passes(vals)
    return {'values': vals, 'passed': p, 'all_pass': all(p.values()),
            'contexts': len(reads), 'contexts_passing': sum(r['gate']['all_pass'] for r in reads)}


ACQ = ('edge_f1', 'edge_empty_rejection', 'single_hop_set_f1', 'single_hop_empty_rejection')


# ---------------------------------------------------------------- fits

def fit_split(model, s, steps, seed):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng([seed, TRAIN_STREAM])
    log, curve = [], []
    for step in range(1, steps + 1):
        rs, cs, Sl = batch(rng, s, STRUCT_IDX, MEM)
        loss = hop_loss(model.E, model.ops(), model.beta, rs, cs, Sl, 'base', model.d)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, steps // 20) == 0 or step == steps:
            log.append([step, loss.item()])
        if step % max(1, steps // CURVE_POINTS) == 0 and len(curve) < CURVE_POINTS:
            with torch.no_grad():
                curve.append([step, rows_read(view(model, model.E[0]), model.ops(), ROWS)['all']['f1']])
    return log, curve


def fit_flat(model, fx, steps, seed):
    G = global_index(fx)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng([seed, TRAIN_STREAM])
    log = []
    for step in range(1, steps + 1):
        rs, cs, Sl = batch(rng, fx.s, STRUCT_IDX, MEM)
        Ss = np.zeros((BATCH, fx.n), bool)
        for q in range(BATCH):
            Ss[q, G[cs[q]][Sl[q]]] = True
        loss, _ = S.loss_on(model, fx, rs, Ss, 'std')
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, steps // 20) == 0 or step == steps:
            log.append([step, loss.item()])
    return log


def bind(model, seed, kind, told, ref):
    """A new context: only its table is trained. Operators, bias and every other table stay as they are."""
    rel_idx, src, untold = told_spec(told)
    told_rows = [(r, int(a)) for r in rel_idx for a in src[r]]
    g = torch.Generator().manual_seed(seed + 200000)
    E = nn.Parameter(torch.randn(1, N1, model.d, generator=g) / model.d ** .5)
    M, beta = model.ops().detach(), model.beta.detach()
    opt = torch.optim.Adam([E], lr=LR)
    rng = np.random.default_rng([seed, BIND_STREAM, BINDS.index((kind, told))])
    snaps, log = {}, []
    for step in range(1, max(SNAPS) + 1):
        rs, cs, Sl = batch(rng, 1, rel_idx, src)
        loss = hop_loss(E, M, beta, rs, cs, Sl, kind, model.d)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, max(SNAPS) // 20) == 0:
            log.append([step, loss.item()])
        if step in SNAPS:
            with torch.no_grad():
                En = E[0].detach().clone()
                v = view(model, En)
                nn_, mt = match(En, ref)
                vs = view(model, ref[nn_])
                o = {'rows_all': rows_read(v, M, ROWS)['all'], 'rows_told': rows_read(v, M, told_rows),
                     'match_to_context0': mt, 'snapped_rows_all': rows_read(vs, M, ROWS)['all'],
                     'code_norm_over_context0': float(En.norm(dim=1).mean() / ref.norm(dim=1).mean())}
                if untold:
                    o['rows_untold'] = rows_read(v, M, untold)
                    o['snapped_rows_untold'] = rows_read(vs, M, untold)
                if step in FULL_SNAPS:
                    o['full'] = full_read(v)
                    o['snapped_full'] = full_read(vs)
                snaps[step] = o
    return {'snapshots': snaps, 'log': log, 'told_rows': len(told_rows), 'untold_rows': len(untold)}, E[0].detach().clone()


# ---------------------------------------------------------------- tasks

def job_key(arm, s, d, seed):
    return f'{arm}-s{s}-d{d}-seed{seed}'


def run(job):
    torch.set_num_threads(1)
    arm, s, d, seed = job
    ph = {}

    @contextlib.contextmanager
    def phase(name):
        w, c = time.perf_counter(), time.process_time()
        yield
        ph[name] = {'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c}
    steps = t_fit(s)
    res = {'arm': arm, 's': s, 'd': d, 'seed': seed, 'n': s * N1, 'steps': steps}
    save = {}
    counts = {'full_reads': 0, 'bind_updates': 0}
    if arm == 'flat':
        fx = S.get_fixture(f'copies{s}')
        model = S.Model('bank', d, seed, fx)
        with phase('training'):
            res['log'] = fit_flat(model, fx, steps, seed)
        with phase('evaluation'):
            ev = S.evaluate(model, fx, S.eval_sets(fx, 'windowed'), None)
            counts['full_reads'] += 1
        res['gate'] = ev['gate']
        res['hop_f1_singleton'] = {r: ev['acquisition']['windowed'][f'{r}/1']['hop']['f1'] for r in STRUCT}
    else:
        model = Split(s, d, seed)
        with phase('training'):
            res['log'], res['curve'] = fit_split(model, s, steps, seed)
        res['still_improving'] = bool(len(res['curve']) >= 3 and res['curve'][-1][1] - res['curve'][-3][1] > .01)
        E = model.E.detach()
        ctx = sorted({int(round(x)) for x in np.linspace(0, s - 1, min(s, EVAL_CTX))})
        with phase('evaluation'):
            reads = {c: full_read(view(model, E[c])) for c in ctx}
            counts['full_reads'] += len(ctx)
            res['contexts'] = reads
            res['gate'] = gate_mean(list(reads.values()))
        with phase('shared_positions'):
            pairs = []
            if s > 1:
                for i, c in enumerate(ctx):
                    c2 = ctx[(i + 1) % len(ctx)]
                    nn_, mt = match(E[c], E[c2])
                    p = {'from': c, 'to': c2, **mt}
                    if i < SNAP_PAIRS:
                        p['snapped'] = full_read(view(model, E[c2][nn_]))
                        counts['full_reads'] += 1
                    pairs.append(p)
                g = torch.Generator().manual_seed(seed + 300000)
                _, res['random_table_match'] = match(torch.randn(N1, d, generator=g), E[0])
            res['pairs'] = pairs
        if d in BIND_D:
            before = {k: v.clone() for k, v in model.state_dict().items()}
            with phase('binding'):
                res['binds'] = {}
                for kind, told in BINDS:
                    res['binds'][f'{kind}/{told}'], save[f'bind/{kind}/{told}'] = bind(model, seed, kind, told, E[0])
                    counts['bind_updates'] += max(SNAPS)
                    counts['full_reads'] += 2 * len(FULL_SNAPS)
            res['trained_state_unchanged_by_binding'] = all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
            assert res['trained_state_unchanged_by_binding']
    with phase('save'):
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{job_key(*job)}.pt'
        torch.save({'model': model.state_dict(), **save}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rt = {'phases': ph, 'optimizer_steps': steps, 'batch': BATCH, 'query_exposures': steps * BATCH,
          'candidate_labels': steps * BATCH * (N1 if arm == 'split' else s * N1), **counts,
          'trainable_parameters': params, 'parameter_bytes': params * 4, 'adam_moment_bytes': params * 8,
          'bind_trainable_parameters': N1 * d if arm == 'split' and d in BIND_D else None,
          'checkpoint_bytes': ck.stat().st_size, 'raw_training_examples_retained_on_disk': False}
    return res, rt


def task(job):
    w, c = time.perf_counter(), time.process_time()
    res, rt = run(job)
    rt.update(wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rt['ms_per_update'] = 1000 * rt['phases']['training']['cpu_seconds'] / rt['optimizer_steps']
    if 'binding' in rt['phases']:
        rt['ms_per_bind_update_including_reads'] = 1000 * rt['phases']['binding']['cpu_seconds'] / rt['bind_updates']
    key = job_key(*job)
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


def jobs():
    out = [('split', s, d, seed) for s in SCALES for d in D_GRID for seed in SEEDS]
    out += [('flat', s, d, seed) for s, d in FLAT for seed in SEEDS]
    return out


def cost(job):
    arm, s, d, _ = job
    return t_fit(s) * (d * d + (N1 if arm == 'split' else s * N1) * d) * (1 if arm == 'split' else 3)


# ---------------------------------------------------------------- summary

def frac(xs):
    return f'{sum(bool(x) for x in xs)}/{len(xs)}'


def cell(rs):
    keys = rs[0]['gate']['values'].keys()
    mean = {k: V1.mean_or_none([np.nan if r['gate']['values'][k] is None else r['gate']['values'][k] for r in rs]) for k in keys}
    p = S.passes(mean)
    return {'seeds': sorted(r['seed'] for r in rs), 'mean_values': mean, 'mean_pass': all(p.values()),
            'failing_checks': [k for k, v in p.items() if not v], 'seed_passes': sum(r['gate']['all_pass'] for r in rs),
            'still_improving_seeds': sum(bool(r.get('still_improving')) for r in rs)}


def level(full):
    g = full['gate']
    return 'placed' if g['all_pass'] else 'single hops' if all(g['passed'][k] for k in ACQ) else 'not placed'


def summarize(results):
    rs = list(results.values())
    out = {'tables': {}, 'd_star': {}, 'flat': {}, 'shared_positions': {}, 'binding': {}}
    for s in SCALES:
        tab = {d: cell([r for r in rs if (r['arm'], r['s'], r['d']) == ('split', s, d)]) for d in D_GRID}
        out['tables'][s] = tab
        out['d_star'][s] = S.d_star(tab)['monotone']
    for s, d in FLAT:
        out['flat'][f's{s}/d{d}'] = cell([r for r in rs if (r['arm'], r['s'], r['d']) == ('flat', s, d)])
    ds = [out['d_star'][s] for s in SCALES]
    if ds[0] is None or any(x is None for x in ds):
        a = 'undefined'
    elif all(x == ds[0] for x in ds):
        a = 'constant'
    elif all(abs(D_GRID.index(x) - D_GRID.index(ds[0])) <= 1 for x in ds):
        a = 'within one grid step'
    else:
        a = 'grows' if D_GRID.index(ds[-1]) > D_GRID.index(ds[0]) else 'varies'
    out['reading_A_dimension'] = a
    for d in D_GRID:
        for s in SCALES[1:]:
            per = []
            for r in rs:
                if (r['arm'], r['s'], r['d']) != ('split', s, d):
                    continue
                sn = [p['snapped']['gate'] for p in r['pairs'] if 'snapped' in p]
                m = {k: float(np.mean([g['values'][k] for g in sn])) for k in ACQ}
                per.append({'seed': r['seed'], 'edges_preserved': float(np.mean([p['edges_preserved'] for p in r['pairs']])),
                            'distinct_images': float(np.mean([p['distinct_images'] for p in r['pairs']])),
                            'median_relative_distance': float(np.mean([p['median_relative_distance'] for p in r['pairs']])),
                            'snapped_acquisition': m, 'snapped_full_gate_pairs': frac([g['all_pass'] for g in sn]),
                            'random_edges_preserved': r['random_table_match']['edges_preserved'],
                            'shared': bool(m['edge_f1'] >= .95 and m['single_hop_set_f1'] >= .95)})
            out['shared_positions'][f's{s}/d{d}'] = {'seeds': per, 'shared_seeds': sum(p['shared'] for p in per)}
    need = 1 if SMOKE else 3
    if 64 in D_GRID or SMOKE:
        dB = 64 if 64 in D_GRID else D_GRID[-1]
        ok = [out['shared_positions'][f's{s}/d{dB}']['shared_seeds'] >= need for s in SCALES[1:]]
        out['reading_B_shared_positions'] = 'shared' if all(ok) else 'shared at some scales' if any(ok) else 'not shared'
    for d in BIND_D:
        for s in SCALES:
            sel = sorted([r for r in rs if (r['arm'], r['s'], r['d']) == ('split', s, d)], key=lambda r: r['seed'])
            o = {}
            for name in [f'{k}/{t}' for k, t in BINDS]:
                b = {}
                for step in SNAPS:
                    sn = [r['binds'][name]['snapshots'][str(step)] for r in sel]
                    e = {'rows_all_f1': [x['rows_all']['f1'] for x in sn],
                         'snapped_rows_all_f1': [x['snapped_rows_all']['f1'] for x in sn],
                         'edges_preserved': [x['match_to_context0']['edges_preserved'] for x in sn],
                         'norm_ratio': [x['code_norm_over_context0'] for x in sn]}
                    if 'rows_untold' in sn[0]:
                        for tag in ('rows_untold', 'snapped_rows_untold'):
                            for rel in sn[0][tag]:
                                e[f'{tag}/{rel}/f1'] = [x[tag][rel]['f1'] for x in sn]
                                e[f'{tag}/{rel}/empty_rejection'] = [x[tag][rel]['empty_rejection'] for x in sn]
                    if 'full' in sn[0]:
                        e['level'] = [level(x['full']) for x in sn]
                        e['snapped_level'] = [level(x['snapped_full']) for x in sn]
                        e['failing_checks'] = [[k for k, v in x['full']['gate']['passed'].items() if not v] for x in sn]
                    b[step] = e
                o[name] = b
            out['binding'][f's{s}/d{d}'] = o

    def c_level(e):
        n = len(e['level'])
        k = need if n >= need else n
        return ('placed' if sum(x == 'placed' for x in e['level']) >= k else
                'single hops' if sum(x in ('placed', 'single hops') for x in e['level']) >= k else 'not placed')

    def d_level(e):
        def ok(tag):
            f = e[f'{tag}/all/f1']
            rj = e[f'{tag}/all/empty_rejection']
            good = [x is not None and x >= .9 and (y is None or y >= .9) for x, y in zip(f, rj)]
            return sum(good) >= min(need, len(good))
        return 'supplied' if ok('rows_untold') else 'supplied after snapping' if ok('snapped_rows_untold') else 'not supplied'
    dC = 64 if 64 in BIND_D else BIND_D[-1]
    out['reading_C_new_context'] = {f's{s}': {str(st): c_level(out['binding'][f's{s}/d{dC}']['bce/all'][st]) for st in FULL_SNAPS}
                                    for s in SCALES}
    out['reading_D_untold_facts'] = {f's{s}': {t: d_level(out['binding'][f's{s}/d{dC}'][f'bce/{t}'][max(SNAPS)])
                                               for t in ('converse', 'half')} for s in SCALES}
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    js = sorted(jobs(), key=cost, reverse=True)
    wrap = DUR.durable(task, RUNS / 'done', '{0}-s{1}-d{2}-seed{3}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(wrap, js, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/relation_operator_space.py', 'experiments/set_operators.py',
                                                              'experiments/set_scaling.py', 'experiments/durable.py',
                                                              'experiments/number_systems.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cpu_model': next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                             if x.startswith('model name')), None),
          'blas_configuration': blas, 'torch_configuration': torch.__config__.show(),
          'seed_policy': f'seeds {SEEDS}; training stream [seed, {TRAIN_STREAM}]; binding stream [seed, {BIND_STREAM}, bind index]; '
                         f'new-context table seed + 200000; half-rows mask {HALF_SEED}; evaluation sets {S.EVAL_SEED}',
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values() if not r.get('resumed'))),
          'resumed_tasks': sum(bool(r.get('resumed')) for r in tasks.values()),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'bind_fits': int(sum(r['bind_updates'] for r in tasks.values()) // max(SNAPS)),
          'bind_updates': int(sum(r['bind_updates'] for r in tasks.values())),
          'full_reads': int(sum(r['full_reads'] for r in tasks.values())),
          'tasks': tasks,
          'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'whole_job_peak_memory_bytes': None, 'whole_job_peak_memory_reason': 'Only per-process ru_maxrss measured',
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    summary = DUR.roundtrip(summarize(results))
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(
        {'status': NAME, 'lr': LR, 'results': results}, sort_keys=True).encode(), mtime=0))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    print('d*', summary['d_star'], '| A:', summary['reading_A_dimension'])
    for s, tab in summary['tables'].items():
        print(f's={s}', {d: (v['mean_pass'], v['seed_passes'], round(v['mean_values']['single_hop_set_f1'], 3),
                             round(v['mean_values']['held2_f1'], 3)) for d, v in tab.items()})
    print('flat', {k: (v['mean_pass'], round(v['mean_values']['single_hop_set_f1'], 3)) for k, v in summary['flat'].items()})
    print('B:', summary.get('reading_B_shared_positions'),
          {k: (v['shared_seeds'], [round(p['edges_preserved'], 3) for p in v['seeds']]) for k, v in summary['shared_positions'].items()})
    print('C:', summary['reading_C_new_context'])
    print('D:', summary['reading_D_untold_facts'])


S.THRESH = S.THRESH or S.gate_values({'edge_f1': 0, 'edge_empty_rejection': 0, 'single_hop_set_f1': 0,
                                      'single_hop_empty_rejection': 0}, {}, {'order_rate': 0, 'identity_exact': 0}, 0)[1]
EVW1 = S.eval_sets(FX1, 'windowed')

if __name__ == '__main__':
    main()
