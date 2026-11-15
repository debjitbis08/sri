"""Frozen contract: docs/set-split-pressure-v1.md. Pressure on the shared operators or on the tables, split code.

Eight contexts at d = 96. Contexts 0-3 are taught all seven relations; contexts 4-7 are never taught `child` or `near`.
Arms differ in one element: the operator bank's fan-in (dense, fixed sparse, sparse with moved connections), erasure
without a fan-in limit, or tables re-initialised in turn. The transfer read is taken on contexts 4-7.

Usage: EV_WORKERS=8 .venv/bin/python -m experiments.set_split_pressure      (rerun to resume)
       EV_SMOKE=1 ... mechanics check and timing (seed 464, 400 updates)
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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiments import durable as DUR
from experiments import set_split_code as SC
from experiments import set_split_code_states_posthoc as P

ROOT, nc = SC.ROOT, SC.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-split-pressure-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-split-pressure-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (464,) if SMOKE else (464, 465, 466, 467)
S_CTX, GROUP_A, D = 8, 4, 96
STEPS = 400 if SMOKE else 16000
ARMS = {'dense': None, 'fixed4': 4, 'fixed16': 16, 'moved4': 4, 'moved16': 16, 'dense-reset': None, 'table-reset': None}
MOVED, ERASED = ('moved4', 'moved16'), ('moved4', 'moved16', 'dense-reset')
DT, ALPHA, END_FRACTION = (20 if SMOKE else 100), .3, .75          # as in experiments/fan_in_pilot.py
RESET_STEPS = tuple(range(100, 301, 50)) if SMOKE else tuple(range(2000, 12001, 500))
TRAIN_STREAM, CURVE_POINTS = 21, 8
LR, K, N1, RELS, STRUCT = SC.LR, SC.K, SC.N1, SC.RELS, SC.STRUCT
WITHHELD = SC.WITHHELD
REL_A = SC.STRUCT_IDX
REL_B = [r for r in SC.STRUCT_IDX if RELS[r] not in WITHHELD]
CTX_A, CTX_B = list(range(GROUP_A)), list(range(GROUP_A, S_CTX))
REFIT_TEST = [2, 3]


def batch(rng):
    """One query per row: a context, a relation taught in that context, and a set of sources (local indices)."""
    rs, cs = np.empty(SC.BATCH, np.int64), np.empty(SC.BATCH, np.int64)
    Sl = np.zeros((SC.BATCH, N1), bool)
    for q in range(SC.BATCH):
        c = int(rng.integers(S_CTX))
        rel = REL_A if c < GROUP_A else REL_B
        r = rel[int(rng.integers(len(rel)))]
        mem = SC.MEM[r]
        size = min(int(rng.integers(0, SC.MAXTRAIN + 1)), len(mem))
        if size:
            Sl[q, rng.choice(mem, size, replace=False)] = True
        rs[q], cs[q] = r, c
    return rs, cs, Sl


class Net(nn.Module):
    """Split code v1's model with a mask on the bank. With no fan-in limit it equals SC.Split at the same seed."""

    def __init__(self, d, seed, fan_in):
        super().__init__()
        self.s, self.d = S_CTX, d
        g_ent = torch.Generator().manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 100000)
        self.E = nn.Parameter(torch.randn(S_CTX, N1, d, generator=g_ent) / d ** .5)
        self.beta = nn.Parameter(torch.tensor(0.))
        B = torch.randn(K, d, d, generator=gen) / d ** .5
        self.alpha = nn.Parameter(torch.randn(len(RELS), K, generator=gen) / K ** .5)
        mask = torch.ones(K, d, d)
        if fan_in:
            gm = torch.Generator().manual_seed(seed + 400000)
            idx = torch.rand(K, d, d, generator=gm).argsort(dim=2)[:, :, :fan_in]
            mask = torch.zeros(K, d, d).scatter_(2, idx, 1.)
            B = B * mask * (d / fan_in) ** .5
        self.B = nn.Parameter(B)
        self.register_buffer('mask', mask)

    def bank(self):
        return self.B * self.mask

    def ops(self):
        return torch.einsum('rk,kij->rij', self.alpha, self.bank())


def erase(model, opt, grad, frac, grow):
    """Per bank row: zero the smallest-magnitude share of live connections; with `grow`, open as many closed ones
    where the dense gradient is largest (RigL). Changed entries restart at zero with their Adam moments cleared."""
    with torch.no_grad():
        active = model.mask.bool()
        n = int(round(frac * int(active[0, 0].sum())))
        if n == 0:
            return 0
        mag = torch.where(active, model.B.abs(), torch.full_like(model.B, float('inf')))
        drop = mag.topk(n, dim=2, largest=False).indices
        changed = torch.zeros_like(active).scatter_(2, drop, True)
        if grow:
            g = torch.where(active, torch.full_like(grad, -1.), grad.abs())
            new = g.topk(n, dim=2).indices
            model.mask.scatter_(2, drop, 0.)
            model.mask.scatter_(2, new, 1.)
            changed.scatter_(2, new, True)
        model.B[changed] = 0.
        st = opt.state[model.B]
        st['exp_avg'][changed] = 0.
        st['exp_avg_sq'][changed] = 0.
        return n * model.B.shape[0] * model.B.shape[1]


def rel_read(model, M, E, rel, tau):
    """Singleton queries of one relation on one table: ranking, and F1 at the trained and at a given threshold."""
    r = RELS.index(rel)
    mem = SC.MEM[r]
    sc = (E[mem] @ M[r].T @ E.T + model.beta).numpy()
    y = SC.A1[r][mem] > 0
    ne = np.flatnonzero(y.any(1))
    lo = np.array([sc[i][y[i]].min() for i in ne])
    hi = np.array([sc[i][~y[i]].max() for i in ne])
    return {'f1': P.f1_rows(sc > 0, y), 'f1_calibrated': P.f1_rows(sc > tau, y),
            'answers_ranked_first': float((lo > hi).mean()), 'mean_lowest_true_score': float(lo.mean()),
            'mean_highest_false_score': float(hi.mean()),
            'best_single_threshold_f1': max(P.f1_rows(sc > t, y) for t in P.TAU_GRID)}


def cal_tau(model, M, E, ctxs, rel):
    """The threshold with the best mean singleton F1 on the given contexts (ties to the value closest to 0)."""
    r = RELS.index(rel)
    mem = SC.MEM[r]
    y = SC.A1[r][mem] > 0
    scs = [(E[c][mem] @ M[r].T @ E[c].T + model.beta).numpy() for c in ctxs]
    f = {float(t): float(np.mean([P.f1_rows(sc > t, y) for sc in scs])) for t in P.TAU_GRID}
    return max(f, key=lambda t: (round(f[t], 12), -abs(t)))


def mean_dicts(ds):
    return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}


def transfer_read(model, M, E):
    out = {'tau_from_taught_contexts': {}}
    for rel in WITHHELD:
        tau = cal_tau(model, M, E, CTX_A, rel)
        out['tau_from_taught_contexts'][rel] = tau
        out[rel] = {'withheld': mean_dicts([rel_read(model, M, E[c], rel, tau) for c in CTX_B]),
                    'taught': mean_dicts([rel_read(model, M, E[c], rel, tau) for c in CTX_A]),
                    'withheld_by_context': [rel_read(model, M, E[c], rel, tau)['answers_ranked_first'] for c in CTX_B]}
    out['near_kinds_withheld'] = mean_dicts([P.withheld_near(model, M, E[c]) for c in CTX_B])
    out['converse'] = {'taught': mean_dicts([P.converse_ops(M, E[c]) for c in CTX_A]),
                       'withheld': mean_dicts([P.converse_ops(M, E[c]) for c in CTX_B])}
    return out


def taught_read(model, M, E):
    told_b = [(r, a) for r, a in SC.ROWS if r in REL_B]
    eff = SimpleNamespace(d=model.d, B=model.bank(), alpha=model.alpha, beta=model.beta)
    a = [SC.rows_read(SC.view(eff, E[c]), M, SC.ROWS)['all']['f1'] for c in CTX_A]
    b = [SC.rows_read(SC.view(eff, E[c]), M, told_b)['all']['f1'] for c in CTX_B]
    return {'single_hop_f1_taught_contexts': float(np.mean(a)), 'single_hop_f1_withheld_contexts_told_rows': float(np.mean(b))}, eff


def tables_read(model, M, E, seed):
    rng = np.random.default_rng([P.SHUFFLE_SEED, seed])
    pairs = [P.pair_read(E[a], E[b], M, P.class_shuffle(rng)) for a in CTX_A for b in CTX_A if a < b]
    x2 = E.reshape(-1, model.d).double() ** 2
    trained = {r: M[r].T for r in SC.STRUCT_IDX}
    out = {'pairs_taught': mean_dicts(pairs),
           'single_table': mean_dicts([P.participation(E[c]) for c in range(S_CTX)]),
           'stacked': P.participation(E.reshape(S_CTX * N1, -1)),
           'coordinates_per_code': float((x2.sum(1) ** 2 / (x2 ** 2).sum(1)).mean()),
           'code_norm_mean': float(E.norm(dim=2).mean()),
           'refit': {'trained_operators_on_test': P.ops_f1(E, model.beta, trained, REFIT_TEST),
                     'refit_on_test_itself': P.ops_f1(E, model.beta, P.refit_ops(E, REFIT_TEST), REFIT_TEST)}}
    for k in (1, 2):
        ops = P.refit_ops(E, list(range(k)))
        out['refit'][f'k{k}'] = {'fit_contexts': P.ops_f1(E, model.beta, ops, list(range(k))),
                                 'test_contexts': P.ops_f1(E, model.beta, ops, REFIT_TEST)}
    return out


def executor_read(eff, E, seed):
    ex = P.executor(eff, [E[c] for c in CTX_A], seed)
    f = lambda arm, fam, ro, m='nonempty_f1': ex['arms'][arm]['families'][fam][ro][m]
    chains = lambda arm, ro: float(np.mean([f(arm, f'singleton/L{k}', ro) for k in (2, 3, 4)]))
    return {'tau_per_relation': ex['tau_per_relation'],
            'single_hop': {'trained_threshold': f('zero', 'singleton/L1', 'latent'), 'calibrated': f('cal', 'singleton/L1', 'latent')},
            'chains_2_to_4': {'latent': chains('zero', 'latent'), 'reencoded': chains('zero', 'reencode'),
                              'reencoded_calibrated': chains('cal', 'reencode')},
            'held2_sets_reencoded_calibrated': f('cal', 'sets2-8/held2', 'reencode'),
            'sets_9_16_3hop_reencoded_calibrated': {'f1': f('cal', 'sets9-16/L3', 'reencode'),
                                                    'empty_rejection': f('cal', 'sets9-16/L3', 'reencode', 'empty_rejection')}}


def fit(model, arm, seed, steps):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng([seed, TRAIN_STREAM])
    g_reset = torch.Generator().manual_seed(seed + 500000)
    end = int(END_FRACTION * steps)
    log, curve, switched, resets = [], [], 0, 0
    for step in range(1, steps + 1):
        rs, cs, Sl = batch(rng)
        move = arm in ERASED and step % DT == 0 and step <= end
        Beff = model.bank()
        if move:
            Beff.retain_grad()
        M = torch.einsum('rk,kij->rij', model.alpha, Beff)
        loss = SC.hop_loss(model.E, M, model.beta, rs, cs, Sl, 'base', model.d)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if move:
            switched += erase(model, opt, Beff.grad, ALPHA / 2 * (1 + math.cos(math.pi * step / end)), arm in MOVED)
        if arm == 'table-reset' and step in RESET_STEPS:
            with torch.no_grad():
                c = resets % S_CTX
                model.E[c] = torch.randn(N1, model.d, generator=g_reset) / model.d ** .5
                st = opt.state[model.E]
                st['exp_avg'][c] = 0.
                st['exp_avg_sq'][c] = 0.
                resets += 1
        if step % max(1, steps // 20) == 0 or step == steps:
            log.append([step, loss.item()])
        if step % max(1, steps // CURVE_POINTS) == 0 and len(curve) < CURVE_POINTS:
            with torch.no_grad():
                Mn, E = model.ops(), model.E.detach()
                curve.append([step, rel_read(model, Mn, E[0], 'child', 0.)['f1'],
                              float(np.mean([rel_read(model, Mn, E[c], 'child', 0.)['answers_ranked_first'] for c in CTX_B]))])
    return log, curve, switched, resets


def job_key(arm, seed):
    return f'{arm}-seed{seed}'


def run(job):
    torch.set_num_threads(1)
    arm, seed = job
    ph = {}

    @contextlib.contextmanager
    def phase(name):
        w, c = time.perf_counter(), time.process_time()
        yield
        ph[name] = {'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c}
    model = Net(D, seed, ARMS[arm])
    res = {'arm': arm, 'seed': seed, 'd': D, 'steps': STEPS, 'fan_in': ARMS[arm]}
    with phase('training'):
        res['log'], res['curve'], res['connections_changed'], res['table_resets'] = fit(model, arm, seed, STEPS)
    with torch.no_grad():
        M, E = model.ops(), model.E.detach()
        with phase('reads'):
            res['taught'], eff = taught_read(model, M, E)
            res['transfer'] = transfer_read(model, M, E)
            res['tables'] = tables_read(model, M, E, seed)
            res['bank'] = {'live_fraction': float(model.mask.mean()),
                           'nonzero_fraction': float((model.bank() != 0).float().mean()),
                           'operator_live_fraction': float((M[SC.STRUCT_IDX] != 0).float().mean())}
        with phase('executor'):
            res['executor'] = executor_read(eff, E, seed)
    with phase('save'):
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{job_key(*job)}.pt'
        torch.save({'model': model.state_dict()}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    live = int(model.mask.sum()) + model.alpha.numel() + model.E.numel() + 1
    rt = {'phases': ph, 'optimizer_steps': STEPS, 'batch': SC.BATCH, 'query_exposures': STEPS * SC.BATCH,
          'trainable_parameters': params, 'live_parameters': live, 'parameter_bytes': params * 4,
          'adam_moment_bytes': params * 8, 'mask_bytes': model.mask.numel() * 4, 'checkpoint_bytes': ck.stat().st_size,
          'calibration_queries_per_table': P.C.NBATCH * SC.BATCH, 'executor_tables': len(CTX_A),
          'raw_training_examples_retained_on_disk': False}
    return res, rt


def task(job):
    w, c = time.perf_counter(), time.process_time()
    res, rt = run(job)
    rt.update(wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rt['ms_per_update'] = 1000 * rt['phases']['training']['cpu_seconds'] / rt['optimizer_steps']
    key = job_key(*job)
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


# ---------------------------------------------------------------- summary

METRICS = {
    'taught_single_hop_f1': lambda r: r['taught']['single_hop_f1_taught_contexts'],
    'withheld_contexts_told_rows_f1': lambda r: r['taught']['single_hop_f1_withheld_contexts_told_rows'],
    'child_withheld_ranked_first': lambda r: r['transfer']['child']['withheld']['answers_ranked_first'],
    'child_withheld_f1': lambda r: r['transfer']['child']['withheld']['f1'],
    'child_withheld_f1_calibrated': lambda r: r['transfer']['child']['withheld']['f1_calibrated'],
    'child_taught_f1_calibrated': lambda r: r['transfer']['child']['taught']['f1_calibrated'],
    'near_withheld_ranked_first': lambda r: r['transfer']['near']['withheld']['answers_ranked_first'],
    'near_withheld_f1_calibrated': lambda r: r['transfer']['near']['withheld']['f1_calibrated'],
    'near_withheld_step_neighbour_only': lambda r: r['transfer']['near_kinds_withheld']['step_neighbour_only'],
    'converse_agreement_withheld': lambda r: r['transfer']['converse']['withheld']['behaviour_correlation'],
    'converse_operator_error': lambda r: r['transfer']['converse']['taught']['operator_error'],
    'refit_one_context_reads_another': lambda r: r['tables']['refit']['k1']['test_contexts'],
    'refit_two_contexts_read_another': lambda r: r['tables']['refit']['k2']['test_contexts'],
    'gram_agreement': lambda r: r['tables']['pairs_taught']['gram_correlation'],
    'gram_agreement_control': lambda r: r['tables']['pairs_taught']['gram_correlation_shuffled'],
    'participation_one_table': lambda r: r['tables']['single_table']['participation_ratio'],
    'participation_stacked': lambda r: r['tables']['stacked']['participation_ratio'],
    'coordinates_per_code': lambda r: r['tables']['coordinates_per_code'],
    'executor_single_hop_calibrated': lambda r: r['executor']['single_hop']['calibrated'],
    'executor_chains_reencoded_calibrated': lambda r: r['executor']['chains_2_to_4']['reencoded_calibrated'],
    'operator_live_fraction': lambda r: r['bank']['operator_live_fraction'],
}


def summarize(results):
    out = {'arms': {}, 'readings': {}}
    by = {arm: sorted([r for r in results.values() if r['arm'] == arm], key=lambda r: r['seed']) for arm in ARMS}
    for arm, rs in by.items():
        out['arms'][arm] = {'seeds': [r['seed'] for r in rs],
                            **{m: {'by_seed': [f(r) for r in rs], 'mean': float(np.mean([f(r) for r in rs]))}
                               for m, f in METRICS.items()}}
    need = 1 if SMOKE else 3
    dense = out['arms']['dense']
    for arm, a in out['arms'].items():
        def better(m, margin=.10):
            diff = [x - y for x, y in zip(a[m]['by_seed'], dense[m]['by_seed'])]
            return bool(a[m]['mean'] - dense[m]['mean'] >= margin and sum(d > 0 for d in diff) >= need)
        fits = sum(x >= .95 for x in a['taught_single_hop_f1']['by_seed']) >= need
        out['readings'][arm] = {
            'fits': bool(fits),
            'transfer_ranked': bool(sum(x >= .95 for x in a['child_withheld_ranked_first']['by_seed']) >= need),
            'transfer_answered': bool(sum(x >= .90 for x in a['child_withheld_f1_calibrated']['by_seed']) >= need),
            'near_ranked': bool(sum(x >= .95 for x in a['near_withheld_ranked_first']['by_seed']) >= need),
            'one_arrangement': bool(sum(x >= .90 for x in a['refit_one_context_reads_another']['by_seed']) >= need),
            'ranking_above_dense': None if arm == 'dense' else better('child_withheld_ranked_first'),
            'answer_above_dense': None if arm == 'dense' else better('child_withheld_f1_calibrated'),
            'tables_closer_than_dense': None if arm == 'dense' else better('refit_one_context_reads_another')}
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    js = [(arm, seed) for seed in SEEDS for arm in ARMS]
    wrap = DUR.durable(task, RUNS / 'done', '{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(wrap, js, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        np.show_config()
        blas = buf.getvalue()
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'smoke': SMOKE,
          'revision': SC.X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(SC.X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'source_hashes': {p: nc.sha256(ROOT / p) for p in ('experiments/set_split_code.py', 'experiments/set_scaling.py',
                                                              'experiments/set_split_code_states_posthoc.py',
                                                              'experiments/set_reencode_posthoc.py', 'experiments/durable.py')},
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32', 'threads_per_worker': 1, 'workers': workers,
          'cpu_model': next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                             if x.startswith('model name')), None),
          'blas_configuration': blas, 'torch_configuration': torch.__config__.show(),
          'seed_policy': f'seeds {SEEDS}; tables seed, bank seed + 100000 (as split code v1); masks seed + 400000; table '
                         f'resets seed + 500000; training stream [seed, {TRAIN_STREAM}], shared by all arms of a seed',
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values() if not r.get('resumed'))),
          'resumed_tasks': sum(bool(r.get('resumed')) for r in tasks.values()),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'tasks': tasks, 'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'whole_job_peak_memory_bytes': None, 'whole_job_peak_memory_reason': 'Only per-process ru_maxrss measured',
          'rss_convention': 'ru_maxrss in KiB per process', 'tuning_cost': 'none run'}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    summary = DUR.roundtrip(summarize(results))
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps(
        {'status': NAME, 'lr': LR, 'results': results}, sort_keys=True).encode(), mtime=0))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(summary, sort_keys=True, indent=1).encode())
    for arm, a in summary['arms'].items():
        print(arm, {m: round(a[m]['mean'], 3) for m in ('taught_single_hop_f1', 'child_withheld_ranked_first',
                                                         'child_withheld_f1_calibrated', 'near_withheld_ranked_first',
                                                         'refit_one_context_reads_another', 'gram_agreement')},
              summary['readings'][arm])


if __name__ == '__main__':
    main()
