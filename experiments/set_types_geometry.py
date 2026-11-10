"""Types from operator geometry v1 (contract: docs/set-types-geometry-v1.md).

As learned relation types v1 at 20,000 updates (experiments/set_types.py, reused unchanged for training, execution,
suite and criteria), except the gates' input and selectors. Gates read the operator-response profile
z(e) = standardize([ ||M_r x_e|| / ||x_e|| ]_r) over all 8 relations: a fixed quadratic readout of the frozen learned
operators, standardized with all-entity statistics (no labels). Arms:
  resp-shared-parsimony        shared pool on z, per-relation selectors, gate mass, J = 8        main
  resp-shared                  the same without gate mass
  resp-shared-parsimony-J16    J = 16                                                            (main condition)
  resp-private-parsimony       one gate per relation and side on z, gate mass
  resp-alpha-parsimony         shared pool on z, selectors read linearly from the relation code alpha_r, gate mass
  code-shared-parsimony        v1's gates on raw codes, J = 8, gate mass (control, rerun)       (main condition)
  oracle-type, untyped         references

  EV_WORKERS=5 .venv/bin/python -m experiments.set_types_geometry          (rerun to resume)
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

import numpy as np
import torch
from torch import nn

from experiments import durable as DUR
from experiments import set_types as ST

ROOT, nc = ST.ROOT, ST.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-types-geometry-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-types-geometry-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
CONDS = ((384, 'std', 'main'),) if SMOKE else ((384, 'std', 'main'), (256, 'count', 'secondary'))
ST.T = 200 if SMOKE else 20000
RELS = ST.RELS
ARMS_MAIN = (('resp-shared-parsimony', 8), ('resp-shared', 8), ('resp-shared-parsimony', 16),
             ('resp-private-parsimony', None), ('resp-alpha-parsimony', 8), ('code-shared-parsimony', 8))
ARMS_SECONDARY = (('resp-shared-parsimony', 8), ('resp-shared', 8), ('resp-private-parsimony', None),
                  ('resp-alpha-parsimony', 8))
CAP_SECONDS = 3 * 3600


def response_features(b):
    """z (n, R): standardized operator-response norms ||M_r x_e|| / ||x_e||, all relations, no labels."""
    with torch.no_grad():
        E = b.E
        phi = torch.stack([(E @ b.M[r].T).norm(dim=1) / E.norm(dim=1) for r in range(len(RELS))], 1)
        return (phi - phi.mean(0)) / (phi.std(0) + 1e-9)


class GeoGates(nn.Module):
    """Gates on the response profile. forward(E) ignores E and reads the fixed z, so set_types.fit works unchanged."""

    def __init__(self, b, kind, J, seed):
        super().__init__()
        torch.manual_seed(seed + 17)
        self.kind, self.J = kind, J
        self.register_buffer('z', response_features(b))
        R, F_ = len(RELS), self.z.shape[1]
        if kind in ('shared', 'alpha'):
            self.W = nn.Parameter(torch.randn(J, F_) / F_ ** .5)
            self.bw = nn.Parameter(torch.zeros(J))
        if kind == 'shared':
            self.sel_src_p = nn.Parameter(.01 * torch.randn(R, J))
            self.sel_tgt_p = nn.Parameter(.01 * torch.randn(R, J))
        elif kind == 'alpha':
            self.register_buffer('alpha', b.alpha.clone())
            K = self.alpha.shape[1]
            self.As = nn.Parameter(.01 * torch.randn(J, K))
            self.cs = nn.Parameter(torch.zeros(J))
            self.At = nn.Parameter(.01 * torch.randn(J, K))
            self.ct = nn.Parameter(torch.zeros(J))
        elif kind == 'private':
            self.Ws = nn.Parameter(torch.randn(R, F_) / F_ ** .5)
            self.bs = nn.Parameter(torch.zeros(R))
            self.Wt = nn.Parameter(torch.randn(R, F_) / F_ ** .5)
            self.bt = nn.Parameter(torch.zeros(R))

    def selectors(self):
        if self.kind == 'shared':
            return self.sel_src_p, self.sel_tgt_p
        return self.alpha @ self.As.T + self.cs, self.alpha @ self.At.T + self.ct

    def forward(self, E=None):
        if self.kind == 'private':
            return torch.sigmoid(self.Ws @ self.z.T + self.bs[:, None]), torch.sigmoid(self.Wt @ self.z.T + self.bt[:, None])
        g = torch.sigmoid(self.z @ self.W.T + self.bw)
        ss, st = self.selectors()
        return torch.softmax(ss, 1) @ g.T, torch.softmax(st, 1) @ g.T


def make(arm, b, J, seed):
    if arm.startswith('code-'):
        return ST.Gates(b, 'shared', J, seed)
    kind = 'private' if 'private' in arm else 'alpha' if 'alpha' in arm else 'shared'
    return GeoGates(b, kind, J, seed)


def gate_reads(gates, src, tgt):
    out = ST.gate_reads(None, src, tgt)
    if isinstance(gates, GeoGates) and gates.kind in ('shared', 'alpha'):
        ss, st = gates.selectors()
        out['selection_source'] = torch.softmax(ss, 1).detach().numpy().round(4).tolist()
        out['selection_target'] = torch.softmax(st, 1).detach().numpy().round(4).tolist()
    elif isinstance(gates, ST.Gates):
        out['selection_source'] = torch.softmax(gates.sel_src, 1).detach().numpy().round(4).tolist()
        out['selection_target'] = torch.softmax(gates.sel_tgt, 1).detach().numpy().round(4).tolist()
    return out


def job(task):
    torch.set_num_threads(1)
    d, loss, arm, J, seed = task
    w, c = time.perf_counter(), time.process_time()
    ph = {}
    t0 = time.perf_counter()
    b = ST.base(loss, d, seed)
    L = ST.Layout(b.fx)
    suite = ST.eval_suite(L)
    ph['load_calibrate_suite'] = time.perf_counter() - t0
    res = {'d': d, 'loss': loss, 'arm': arm, 'J': J, 'seed': seed, 'base_checkpoint': b.ck, 'calibration': b.cal,
           'decoder': b.decoder}
    rt = {}
    if arm == 'fixed':
        res['arms'] = {}
        for a, ex in (('untyped', ST.Typed(b)), ('oracle-type', ST.Typed(b, *ST.oracle_gates(L)))):
            t1 = time.perf_counter()
            res['arms'][a] = ST.evaluate(L, ex, suite)
            ph[f'evaluation_{a}'] = time.perf_counter() - t1
        t1 = time.perf_counter()
        response_features(b)
        ph['response_features'] = time.perf_counter() - t1
    else:
        gates = make(arm, b, J, seed)
        params = sum(p.numel() for p in gates.parameters())
        t1 = time.perf_counter()
        log = ST.fit(b, L, gates, arm.endswith('parsimony'), seed)
        ph['training'] = time.perf_counter() - t1
        src, tgt = ST.hard_gates(gates, b)
        t1 = time.perf_counter()
        res['strata'] = ST.evaluate(L, ST.Typed(b, src, tgt), suite)
        ph['evaluation'] = time.perf_counter() - t1
        res['gates'] = gate_reads(gates, src, tgt)
        res['log'] = log
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{key_of(task)}.pt'
        torch.save(gates.state_dict(), ck)
        res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
        rt['timing'] = ST.timing(L, ST.Typed(b, src, tgt))
        rt.update(trainable_parameters=params, parameter_bytes=4 * params, adam_moment_bytes=8 * params,
                  optimizer_steps=ST.T, batch=ST.BATCH, ms_per_update=1000 * ph['training'] / ST.T)
    rt.update(phases_wall_seconds=ph, wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {key_of(task)} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key_of(task), res, rt


def key_of(task):
    d, loss, arm, J, seed = task
    return f'copies8-d{d}-{loss}-{arm}' + (f'-J{J}' if J and arm != 'fixed' else '') + f'-seed{seed}'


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


def strata(results, d, loss, arm, J, seed):
    if arm in ('untyped', 'oracle-type'):
        r = results.get(key_of((d, loss, 'fixed', None, seed)))
        return r and r['arms'][arm]
    r = results.get(key_of((d, loss, arm, J, seed)))
    return r and r['strata']


def components(p):
    return {'A_meaningless_recall': p['A']['meaningless_recall'], 'A_false_meaningless': p['A']['false_meaningless'],
            'B_meaningless_recall': p['B']['meaningless_recall'], 'B_false_meaningless': p['B']['false_meaningless'],
            'B47_false_meaningless': p['B_copies47']['false_meaningless'],
            'B47_meaningful_empty': p['B_copies47']['meaningful_empty_correctness'],
            'C_nonempty_f1': p['C']['nonempty_f1'], 'C_chain_f1': p['C']['chain_f1'],
            'C_meaningless_recall': p['C']['meaningless_recall']}


def summarize(results):
    out = {'conditions': {}}
    for d, loss, role in CONDS:
        arms = ARMS_MAIN if role == 'main' else ARMS_SECONDARY
        c = {'role': role, 'arms': {}}
        for arm, J in (('untyped', None), ('oracle-type', None)) + arms:
            sts = [strata(results, d, loss, arm, J, s) for s in SEEDS]
            if not all(sts):
                continue
            per = [ST.criteria(s) for s in sts]
            v, h = ST.outcome(per)
            c['arms'][arm + (f'-J{J}' if J else '')] = {'outcome': v, 'criteria_held': h, 'per_seed': per,
                                                         'components': [components(p) for p in per]}
        A = c['arms']
        held = lambda name: name in A and A[name]['criteria_held']['B']
        c['reads'] = {
            'geometry_gives_reuse': held('resp-shared-parsimony-J8') and not held('code-shared-parsimony-J8'),
            'geometry_alone': held('resp-shared-parsimony-J8') and held('resp-private-parsimony')}
        if 'resp-alpha-parsimony-J8' in A and 'resp-shared-parsimony-J8' in A:
            c['reads']['alpha_minus_shared_per_seed'] = [
                {k: (x[k] - y[k]) if x[k] is not None and y[k] is not None else None for k in x}
                for x, y in zip(A['resp-alpha-parsimony-J8']['components'], A['resp-shared-parsimony-J8']['components'])]
        c['gates'] = {k: v['gates'] for k, v in results.items() if k.startswith(f'copies8-d{d}-{loss}-') and 'gates' in v}
        out['conditions'][f'd{d}-{loss}'] = c
    conv = {}
    for k, r in results.items():
        log = r.get('log')
        if log:
            by = {s: l for s, l, _ in log}
            a_, b_ = by.get(int(ST.T * .8)), by.get(ST.T)
            conv[k] = {'relative_change_last_20pct': (b_ - a_) / a_ if a_ else None,
                       'converged': bool(a_ and abs(b_ - a_) / a_ < .05)}
    out['convergence'] = conv
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    tasks = []
    for d, loss, role in CONDS:
        for s in SEEDS:
            tasks.append((d, loss, 'fixed', None, s))
            tasks += [(d, loss, arm, J, s) for arm, J in (ARMS_MAIN if role == 'main' else ARMS_SECONDARY)]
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
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_types_geometry',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_types.py', 'experiments/set_converse.py',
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
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    f = lambda x: None if x is None else round(x, 3)
    for cond, cc in summary['conditions'].items():
        print(cond, 'reads', {k: v for k, v in cc['reads'].items() if not k.startswith('alpha')})
        for arm, a in cc['arms'].items():
            print('  %-28s %-30s' % (arm, a['outcome']), a['criteria_held'],
                  [{k: f(v) for k, v in comp.items() if k.startswith(('B', 'C'))} for comp in a['components']][:4])
    print('converged', sum(v['converged'] for v in summary['convergence'].values()), 'of', len(summary['convergence']))
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
