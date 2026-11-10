"""Multi-step fold-in v1 (contract: docs/set-multistep-fold-in-v1.md).

New entities v1's main condition (plain copies8 d = 384 std base, detached ninth copy, told all, frozen gates), with
the new codes trained on latent chains of 1-3 forward hops (the base loss at the chain's end) instead of single hops.
Chain types are kept per seed only where the base's trained copies compose them latently (F1 >= 0.95). Arms:
multistep (old replay single hops), multistep-oldchains (old replay chains too), refit-copy7-multistep. v1's
fold-in, fold-in-bce, random-code and refit-copy7 records are reused (hash-checked). Evaluation is v1's, with the
hard re-encoding executor, plus projection-gain, chain-interference, latent and gradient-cosine reads.

  EV_WORKERS=4 .venv/bin/python -m experiments.set_multistep_fold_in          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, 100 and 200 updates)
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
from experiments import set_types as ST
from experiments import set_threshold_calibration as CAL
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP
from experiments import set_extensible_base as XB

CAL.NBATCH = 100                 # calibration is part of the base recipe: never the smoke run's 10 batches
ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-multistep-fold-in-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-multistep-fold-in-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
V1 = ROOT / 'runs' / 'set-new-entities-v1'
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
D, LOSS = 384, 'std'
RELS, DOM, RNG_, CLASSES = NE.RELS, NE.DOM, NE.RNG_, NE.CLASSES
T1, T2 = NE.T1, NE.T2
ARMS = ('multistep', 'multistep-oldchains', 'refit-copy7-multistep')
V1_ARMS = ('fold-in', 'fold-in-bce', 'random-code', 'refit-copy7')
FILTER_STREAM, QUERY_STREAM, LATENT_STREAM = 2096, 2097, 2098
FILTER_MIN = .95
FILTER_SETS = 10
CAP_SECONDS = 2 * 3600


# ---------------------------------------------------------------- chain types and the filter

def candidate_types():
    out = {2: [], 3: []}
    for k in (2, 3):
        for seq in itertools.product(RELS, repeat=k):
            if all(RNG_[a] == DOM[b] for a, b in zip(seq, seq[1:])):
                out[k].append(seq)
    return out


def image_chain(Af, S, seq):
    cur = torch.as_tensor(np.asarray(S), dtype=torch.float32)
    for r in seq:
        cur = ((cur @ Af[RELS.index(r)]) > 0).float()
    return cur


def latent_pred(sysm, w, S, seq):
    with torch.no_grad():
        v = sysm.code(S)
        for r in seq:
            v = v @ sysm.M[RELS.index(r)].T
        s = sysm.score(v)
        return ((s > sysm.tau[RELS.index(seq[-1])]).numpy() & w.mask[RNG_[seq[-1]]][None, :])


def chain_f1(pred, y):
    ne = y.any(1)
    if not ne.any():
        return None, 0
    f1 = 2 * (pred & y).sum(1) / np.maximum(pred.sum(1) + y.sum(1), 1)
    return float(f1[ne].mean()), int(ne.sum())


def latent_read(sysm, w, Af, types, copies, stream):
    """Pooled nonempty F1 per chain type: single starts and FILTER_SETS sets of 2-8 from each copy, latent execution."""
    rng = np.random.default_rng(stream)
    out = {}
    for seq in types:
        dc = DOM[seq[0]]
        Ss = []
        for c in copies:
            mem = w.members(dc, [c])
            Ss.append(w.onehot(mem))
            Ss.append(np.stack([SS.sample_set(rng, mem, int(rng.integers(2, 9)), w.n) for _ in range(FILTER_SETS)]))
        S = np.concatenate(Ss)
        y = image_chain(Af, S, seq).numpy() > 0
        f, nq = chain_f1(latent_pred(sysm, w, S, seq), y)
        out['.'.join(seq)] = {'f1': f, 'nonempty_queries': nq}
    return out


def kept_types(b):
    """Per-seed filter on the base world (trained copies 0-7), computed before any fitting."""
    w = NE.World()
    sysm = NE.Sys(b, b.E, np.ones(w.n, bool))
    Af = torch.as_tensor(np.stack([w.A[r] for r in RELS]), dtype=torch.float32)
    cand = candidate_types()
    reads = {k: latent_read(sysm, w, Af, cand[k], range(8), [FILTER_STREAM, b.seed, k]) for k in cand}
    kept = {k: [tuple(t.split('.')) for t, v in reads[k].items() if v['f1'] is not None and v['f1'] >= FILTER_MIN]
            for k in cand}
    return kept, reads


# ---------------------------------------------------------------- fitting

def batch(p, rng, kept, chains_new, chains_old):
    """v1's batch with a chain length per query: k uniform in {1,2,3} where chains apply, else 1."""
    seqs, Ss = [], []
    for _ in range(NE.BATCH):
        old = rng.random() < NE.REPLAY
        c = p.old_copies[int(rng.integers(len(p.old_copies)))] if old else p.new_copy
        k = int(rng.integers(1, 4)) if (chains_old if old else chains_new) else 1
        if k == 1:
            seq = (RELS[p.rels[int(rng.integers(len(p.rels)))]],)
        else:
            seq = kept[k][int(rng.integers(len(kept[k])))]
        size = int(rng.integers(0, NE.MAXSET + 1))
        Ss.append(SS.sample_set(rng, p.w.members(DOM[seq[0]], [c]), size, p.w.n))
        seqs.append(seq)
    return seqs, np.stack(Ss)


def loss_fn(p, E, seqs, Ss):
    """The base loss at the end of each latent chain (BCE over all n' plus the detached mapping term)."""
    St = torch.as_tensor(Ss, dtype=torch.float32)
    groups = {}
    for i, s in enumerate(seqs):
        groups.setdefault(s, []).append(i)
    vs, ys = [], []
    for seq, idx in groups.items():
        ix = torch.as_tensor(idx)
        v = St[ix] @ E
        y = St[ix]
        for r in seq:
            ri = RELS.index(r)
            v = v @ p.b.M[ri].T
            y = ((y @ p.Af[ri]) > 0).float()
        vs.append(v)
        ys.append(y)
    v, y = torch.cat(vs), torch.cat(ys)
    bce = F.binary_cross_entropy_with_logits(v @ E.T + p.b.beta, y, reduction='none').sum() / (len(seqs) * p.w.n)
    mp = ((v - (y @ E).detach()) ** 2).sum(1) / p.b.d
    return bce + mp.mean()


def fit(p, init_stream, query_stream, snaps, kept, chains_new, chains_old):
    X = nn.Parameter(NE.init_codes(p, init_stream))
    opt = torch.optim.Adam([X], lr=NE.LR)
    rng = np.random.default_rng(query_stream)
    out, log, t0 = {}, [], time.perf_counter()
    hops = 0
    for step in range(1, max(snaps) + 1):
        seqs, Ss = batch(p, rng, kept, chains_new, chains_old)
        hops += sum(len(s) for s in seqs)
        E = p.E0.index_put((p.fitted,), X)
        loss = loss_fn(p, E, seqs, Ss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, T1 // 20) == 0 or step in snaps:
            log.append([step, float(loss)])
        if step in snaps:
            out[step] = X.detach().clone()
    return out, log, time.perf_counter() - t0, hops


# ---------------------------------------------------------------- one system

def setup_problem(b, refit):
    """v1's fit_job setup (detached new copy, or copy 7 erased)."""
    if refit:
        w = NE.World()
        E0 = b.E.clone()
        fitted = np.flatnonzero(w.copy == 7)
        E0[torch.as_tensor(fitted)] = 0.
        prob = NE.Problem(b, w, E0, fitted, 7, range(7), 'all')
        pre_sys = NE.Sys(b, b.E, np.ones(w.n, bool))
        spec = {'new': [7], 'cold': list(range(7))}
        case = 1
    else:
        w = NE.World((0,))
        prob = NE.new_world_problem(b, w, 8, 'all')
        present = np.zeros(w.n, bool)
        present[w.old_idx] = True
        pre_sys = NE.Sys(b, prob.E0, present)
        spec = {'new': [8], 'cold': list(range(8))}
        case = 0
    return w, prob, pre_sys, spec, case


def extra_reads(b, w, prob, pre_sys, X, old, kept, seed, case):
    old_items, old_pre, old_tru, old_base = old
    E = prob.E0.index_put((prob.fitted,), X).detach()
    sysm = NE.Sys(b, E, np.ones(w.n, bool))
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    unaff = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(old_tru, old_base)]
    Af = prob.Af
    lat = latent_read(sysm, w, Af, kept[2] + kept[3], [prob.new_copy], [LATENT_STREAM, seed, case])
    vals = [v['f1'] for v in lat.values() if v['f1'] is not None]
    gain = MP.margins(prob, X)
    return {'gain': gain,
            'interference': XB.interference(w, pre_sys, sysm, old_items, unaff, newmask),
            'latent_new': {'per_type': lat, 'mean_f1': float(np.mean(vals)) if vals else None},
            'grad': XB.grad_cos(prob, X, seed, case)}


def fit_job(arm, seed, key):
    ph = {}
    t0 = time.perf_counter()
    b, gates, cks = NE.setup(D, LOSS, seed)
    kept, filt = kept_types(b)
    ph['setup_and_filter'] = time.perf_counter() - t0
    refit = arm == 'refit-copy7-multistep'
    w, prob, pre_sys, spec, case = setup_problem(b, refit)
    t0 = time.perf_counter()
    groups = NE.make_groups(w, spec)
    old = NE.old_reference(b, w, pre_sys, gates)
    ph['suites_and_pre_introduction'] = time.perf_counter() - t0
    snaps = (T1,) if refit else (T1, T2)
    init = [NE.INIT_STREAM, seed] + NE.stream_of('detached', 'all', 'refit-copy7' if refit else 'fold-in')
    chains_old = arm != 'multistep'
    codes, log, tfit, hops = fit(prob, init, [QUERY_STREAM, seed, ARMS.index(arm)], snaps, kept, True, chains_old)
    ph['fitting'] = tfit
    res = {'arm': arm, 'seed': seed, 'base_checkpoint': b.ck, 'gate_checkpoints': cks, 'log': log,
           'kept_types': {k: ['.'.join(t) for t in v] for k, v in kept.items()}, 'filter_reads': filt,
           'snapshots': {}, 'codes': {}}
    t0 = time.perf_counter()
    oi, op, ot, ob = old
    for step, X in sorted(codes.items()):
        ev = NE.evaluate(b, w, gates, X, prob, groups, oi, op, ot, ob)
        ev['extra'] = extra_reads(b, w, prob, pre_sys, X, (oi, op['oracle'], ot, ob), kept, seed, case)
        res['snapshots'][str(step)] = ev
        res['codes'][str(step)] = save_codes(key, step, X)
    ph['evaluation'] = time.perf_counter() - t0
    upd = max(snaps)
    return res, {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd,
                 'hops_trained': hops, 'queries_trained': upd * NE.BATCH, 'calibration_seconds': b.cal_seconds}


def save_codes(key, step, X):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(X, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def v1_job(arm, seed):
    """v1's record (hash-checked) plus the added reads on its codes."""
    t0 = time.perf_counter()
    b, gates, cks = NE.setup(D, LOSS, seed)
    kept, _ = kept_types(b)
    refit = arm == 'refit-copy7'
    w, prob, pre_sys, spec, case = setup_problem(b, refit)
    old = NE.old_reference(b, w, pre_sys, gates)
    _, v1, _ = DUR.load(V1 / 'done' / f'{NE.key_of((D, LOSS, "detached", "all", arm, seed))}.json.gz')
    res = {'arm': arm, 'seed': seed, 'v1_codes': v1['codes'], 'snapshots': {}}
    oi, op, ot, ob = old
    for step, ck in v1['codes'].items():
        assert nc.sha256(ROOT / ck['file']) == ck['sha256'], ck
        X = torch.load(ROOT / ck['file'], weights_only=True)
        sn = dict(v1['snapshots'][step])
        sn['extra'] = extra_reads(b, w, prob, pre_sys, X, (oi, op['oracle'], ot, ob), kept, seed, case)
        res['snapshots'][step] = sn
    return res, {'phases_wall_seconds': {'all': time.perf_counter() - t0}}


# ---------------------------------------------------------------- tasks

def key_of(task):
    return f'{task[0]}-{task[1]}-seed{task[2]}'


def job(task):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task)
    res, rt = (v1_job(task[1], task[2]) if task[0] == 'v1' else fit_job(task[1], task[2], key))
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
                for ck in list(res.get('codes', {}).values()) + list(res.get('v1_codes', {}).values()):
                    if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                        raise ValueError('codes changed')
                return k, res, rt
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        if time.time() > DEADLINE:
            return key_of(task), None, {'skipped': 'cap'}
        k, res, rt = job(task)
        o = DUR.roundtrip((k, res, rt))
        path.parent.mkdir(parents=True, exist_ok=True)
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


DEADLINE = time.time() + CAP_SECONDS


# ---------------------------------------------------------------- summary

def gain_of(sn, rel):
    g = sn['extra']['gain']['rel'].get(rel)
    return None if g is None else {k: g[k] for k in ('projection_gain_median', 'true_above_tau', 'single_f1')}


def hop_rates(sn):
    m = sn['extra']['interference']['new_margin']
    return {h: (v or {}).get('above_tau') for h, v in m.items()}


def summarize(results):
    out = {'fits': {}}
    rows = [('fit', a) for a in ARMS] + [('v1', a) for a in V1_ARMS]
    for kind, arm in rows:
        rs = [results.get(key_of((kind, arm, s))) for s in SEEDS]
        if not all(rs):
            continue
        e = {}
        for step in rs[0]['snapshots']:
            sns = [r['snapshots'][step] for r in rs]
            per = [sn['criteria'] for sn in sns]
            e[step] = {'outcome': NE.outcome(per) if len(SEEDS) >= 3 else None, 'criteria_per_seed': per,
                       'P1': [sn['groups']['new']['placement']['P1']['nonempty_f1'] for sn in sns],
                       'P2': [sn['groups']['new']['placement']['P2']['chain_f1'] for sn in sns],
                       'T_false_meaningless': [sn['groups']['new']['typing']['resp']['T']['all']['false_meaningless']
                                               for sn in sns],
                       'R_oracle_changed': [sn['retention']['oracle']['changed_fraction'] for sn in sns],
                       'R_resp_changed': [sn['retention']['resp']['changed_fraction'] for sn in sns],
                       'gain_parent_fwd': [gain_of(sn, 'parent/fwd') for sn in sns],
                       'gain_child_fwd': [gain_of(sn, 'child/fwd') for sn in sns],
                       'intrusion_by_hop': [hop_rates(sn) for sn in sns],
                       'chains_changed': [sn['extra']['interference']['changed']['chain'] for sn in sns],
                       'latent_new_mean_f1': [sn['extra']['latent_new']['mean_f1'] for sn in sns],
                       'grad_cos': [sn['extra']['grad']['cos_bce_map'] for sn in sns]}
        out['fits'][f'{kind}/{arm}'] = e
    out['kept_types'] = {s: (results.get(key_of(('fit', 'multistep', s))) or {}).get('kept_types') for s in SEEDS}
    return out


def run_pool(tasks, workers):
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=2) as pool_:
        return pool_.map(Wrap(), tasks, chunksize=1)


def main():
    w, c = time.perf_counter(), time.process_time()
    workers = int(os.environ.get('EV_WORKERS', '4'))
    tasks = [('fit', a, s) for a in ARMS for s in SEEDS] + [('v1', a, s) for a in V1_ARMS for s in SEEDS]
    out = run_pool(tasks, workers)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True, default=float)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_multistep_fold_in',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in (
            'experiments/set_new_entities.py', 'experiments/set_new_entities_mapping_posthoc.py',
            'experiments/set_extensible_base.py', 'experiments/set_types.py', 'experiments/set_converse.py',
            'experiments/set_scaling.py')},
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
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    print('kept types:', {s: {k: len(v) for k, v in (kt or {}).items()} for s, kt in summary['kept_types'].items()})
    for k, e in summary['fits'].items():
        print(k, {s: v['outcome'] for s, v in e.items()},
              {s: [round(x, 3) for x in v['P1']] for s, v in e.items()},
              {s: [round(x, 4) for x in v['R_oracle_changed']] for s, v in e.items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
