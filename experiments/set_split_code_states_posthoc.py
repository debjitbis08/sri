"""Post hoc reads of the saved split code v1 states (docs/set-split-code-v1-results.md). No gradient training.

Not part of the frozen contract; no reading was fixed beforehand. Three reads, named before the run:

  1. converse   Why a withheld `child` is exact in some seeds and absent in others. Per state at d in {64, 96}: how far
                the `child` operator is from the transpose of `parent` (whole space, and on the span of a table's people
                codes), and on the table bound with `child` and `near` withheld: rank and score of the true parent, the
                transpose read, and which answers a withheld `near` gives.
  2. tables     Whether the contexts' tables are one arrangement. Per state at every d and s >= 2: participation ratio
                of the stacked tables against one table; Gram-matrix agreement between contexts under the known row
                correspondence; the residual of one linear map carrying a table and its operator images onto another
                context's; and operators refitted in closed form (least squares on the mapping targets) from k contexts
                and read on other contexts. Controls shuffle the second table's rows within each class.
  3. executor   The deployed executor (decode, threshold per relation, re-encode between hops) on the trained contexts
                and on the bound table, at d in {64, 96}. Thresholds from held-apart training-distribution queries.

Check before any read: every checkpoint's sha256 equals the main report's, and stored numbers are recomputed (context
0's singleton hop F1 per relation; the bound table's withheld-row F1).

Usage: EV_WORKERS=5 .venv/bin/python -m experiments.set_split_code_states_posthoc
Time per state: read 1 O(d^3 + n1 d^2); read 2 O(s n1 d^2 + pairs R n1 d^2); read 3 O(contexts chains n1 (n1 d + d^2)).
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import gzip
import json
import multiprocessing
import platform
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_reencode_posthoc as RP
from experiments import set_scaling as S
from experiments import set_split_code as SC
from experiments import set_threshold_calibration as C

ROOT, nc = SC.ROOT, SC.nc
NAME = 'set-split-code-states-posthoc'
REPORT = ROOT / 'reports' / NAME
MAIN = ROOT / 'reports/set-split-code-v1.json.gz'
RELS, STRUCT, N1, FX1 = SC.RELS, SC.STRUCT, SC.N1, SC.FX1
IP, IC = RELS.index('parent'), RELS.index('child')
PEOPLE, POSITIONS = S.V1.members('people'), S.V1.members('positions')
CLS = S.V1.CLS
EXEC_D = SC.BIND_D
SHUFFLE_SEED, TEST_CTX, K_FIT = 2042, 4, (1, 2, 4, 8, 16, 32)
TAU_GRID = np.arange(-8., 8.01, .25)
FAMS = ('singleton/L1', 'singleton/L2', 'singleton/L3', 'singleton/L4', 'sets2-8/L1', 'sets9-16/L1',
        'sets2-8/held2', 'sets9-16/held2', 'sets2-8/L3', 'sets9-16/L3')


def pearson(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def f1_rows(pred, y):
    ne = y.any(1)
    tp = (pred & y).sum(1)
    return float((2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1))[ne].mean())


def eval_ctx(s):
    return sorted({int(round(x)) for x in np.linspace(0, s - 1, min(s, SC.EVAL_CTX))})


# ---------------------------------------------------------------- read 1: converse

def converse_ops(M, E):
    """Distance of M_child from M_parent^T, in the whole space and on the span of a table's people codes."""
    Mc, Mp = M[IC].double(), M[IP].double()
    P = E[PEOPLE].double()
    U = torch.linalg.svd(P, full_matrices=False).Vh.T
    r = lambda X: U.T @ X @ U
    Sc, Sp = P @ Mc.T @ P.T, P @ Mp.T @ P.T
    return {'operator_error': float((Mc - Mp.T).norm() / Mp.norm()),
            'operator_error_on_people_span': float(r(Mc - Mp.T).norm() / r(Mp.T).norm()),
            'behaviour_correlation': pearson(Sc.numpy(), Sp.T.numpy())}


def withheld_child(model, M, E):
    """Singleton `child` queries on a table: is the true parent ranked first, and is it above the threshold?"""
    sc = (E[PEOPLE] @ M[IC].T @ E.T + model.beta).numpy()
    y = FX1.A['child'][PEOPLE]
    ne = np.flatnonzero(y.any(1))
    true = sc[ne][y[ne]]
    false = np.where(y[ne], -np.inf, sc[ne]).max(1)
    full = (E @ M[IP].T @ E.T + model.beta).numpy()          # full[j, i]: score of i as an answer to parent(j)
    tr = full.T[PEOPLE]
    typed = np.where(CLS[None, :] == 0, tr, -np.inf)
    return {'f1': f1_rows(sc > 0, y), 'top1_correct': float((sc[ne].argmax(1) == y[ne].argmax(1)).mean()),
            'true_above_threshold': float((true > 0).mean()), 'mean_true_score': float(true.mean()),
            'mean_highest_false_score': float(false.mean()), 'true_ranked_first': float((true > false).mean()),
            'empty_prediction_fraction': float(((sc[ne] > 0).sum(1) == 0).mean()),
            'mean_false_positives': float(((sc[ne] > 0) & ~y[ne]).sum(1).mean()),
            'best_single_threshold_f1': max(f1_rows(sc > t, y) for t in TAU_GRID),
            'transpose_read_f1': f1_rows(tr > 0, y), 'typed_transpose_read_f1': f1_rows(typed > 0, y)}


def withheld_near(model, M, E):
    """Which answers a `near` query gives: both neighbours, the `step` neighbour only, the other one only, or else."""
    sc = (E[POSITIONS] @ M[RELS.index('near')].T @ E.T + model.beta).numpy()
    y, fwd = FX1.A['near'][POSITIONS], FX1.A['step'][POSITIONS]
    back = y & ~fwd
    pred = sc > 0
    eq = lambda t: (pred == t).all(1)
    kinds = {'both_neighbours': eq(y), 'step_neighbour_only': eq(fwd), 'backward_neighbour_only': eq(back)}
    out = {k: float(v.mean()) for k, v in kinds.items()}
    out['other'] = float(1 - sum(out.values()))
    out['f1'] = f1_rows(pred, y)
    return out


def read_converse(model, res, binds):
    M, E = model.ops(), model.E.detach()
    ctx = eval_ctx(model.s)
    tr = [converse_ops(M, E[c]) for c in ctx]
    out = {'trained_tables': {k: float(np.mean([t[k] for t in tr])) for k in tr[0]},
           'trained_child': {k: float(np.mean([withheld_child(model, M, E[c])[k] for c in ctx]))
                             for k in ('f1', 'top1_correct', 'true_above_threshold', 'mean_true_score')}}
    for name in ('bce/converse', 'bce/all'):
        En = binds[f'bind/{name}']
        out[name] = {'converse': converse_ops(M, En), 'child': withheld_child(model, M, En),
                     'near': withheld_near(model, M, En)}
    stored = res['binds']['bce/converse']['snapshots'][str(max(SC.SNAPS))]['rows_untold']
    _, _, untold = SC.told_spec('converse')
    again = SC.rows_read(SC.view(model, binds['bind/bce/converse']), M, untold)
    for r in SC.WITHHELD:
        assert again[r]['f1'] == stored[r]['f1'], 'stored withheld-row F1 not reproduced'
    out['stored_withheld_f1'] = {r: stored[r]['f1'] for r in SC.WITHHELD}
    return out


# ---------------------------------------------------------------- read 2: tables

def participation(X):
    sv = torch.linalg.svdvals(X.double()).numpy() ** 2
    cum = np.cumsum(sv) / sv.sum()
    return {'participation_ratio': float(sv.sum() ** 2 / (sv ** 2).sum()), 'rank_99': int(np.searchsorted(cum, .99) + 1)}


def class_shuffle(rng):
    perm = np.arange(N1)
    for k in range(4):
        idx = np.flatnonzero(CLS == k)
        perm[idx] = rng.permutation(idx)
    return perm


def images(E, M):
    return torch.cat([E] + [E @ M[RELS.index(r)].T for r in STRUCT]).double()


def pair_read(Ea, Eb, M, perm):
    """Gram agreement, and the residual of one linear map W with [Ea; Ea M_r^T] W = [Eb; Eb M_r^T]."""
    off = ~np.eye(N1, dtype=bool)
    Ga = (Ea @ Ea.T).numpy()
    X = images(Ea, M)
    out = {}
    for tag, Ebp in (('', Eb), ('_shuffled', Eb[perm])):
        Gb = (Ebp @ Ebp.T).numpy()
        Y = images(Ebp, M)
        W = torch.linalg.lstsq(X, Y).solution
        R = X @ W - Y
        out['gram_correlation' + tag] = pearson(Ga[off], Gb[off])
        out['map_residual' + tag] = float(R.square().sum() / Y.square().sum())
        out['map_residual_table_block' + tag] = float(R[:N1].square().sum() / Y[:N1].square().sum())
    return out


def refit_ops(E, ctxs):
    """Closed form: for each relation, the least-squares operator sending its domain's codes to the answer-set codes."""
    out = {}
    for r in SC.STRUCT_IDX:
        mem = SC.MEM[r]
        X = torch.cat([E[c][mem] for c in ctxs]).double()
        Y = torch.cat([torch.as_tensor(SC.A1[r][mem]).double() @ E[c].double() for c in ctxs])
        out[r] = torch.linalg.lstsq(X, Y).solution.float()       # v = e @ out[r]
    return out


def ops_f1(E, beta, ops, ctxs):
    f = []
    for c in ctxs:
        for r in SC.STRUCT_IDX:
            mem = SC.MEM[r]
            sc = ((E[c][mem] @ ops[r]) @ E[c].T + beta).numpy()
            f.append(f1_rows(sc > 0, SC.A1[r][mem] > 0))
    return float(np.mean(f))


def read_tables(model, seed):
    M, E, s = model.ops(), model.E.detach(), model.s
    ctx = eval_ctx(s)
    rng = np.random.default_rng([SHUFFLE_SEED, seed])
    single = [participation(E[c]) for c in ctx]
    out = {'stacked': participation(E.reshape(s * N1, -1)),
           'single_table': {k: float(np.mean([x[k] for x in single])) for k in single[0]},
           'stacked_people': participation(E[:, PEOPLE].reshape(s * len(PEOPLE), -1)),
           'single_table_people': {k: float(np.mean([participation(E[c][PEOPLE])[k] for c in ctx])) for k in single[0]}}
    pairs = [pair_read(E[c], E[ctx[(i + 1) % len(ctx)]], M, class_shuffle(rng)) for i, c in enumerate(ctx)]
    out['pairs'] = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}
    test = list(range(s - min(TEST_CTX, s // 2), s))
    trained = {r: M[r].T for r in SC.STRUCT_IDX}
    tf = {'test_contexts': len(test), 'trained_operators_on_test': ops_f1(E, model.beta, trained, test),
          'refit_on_test_itself': ops_f1(E, model.beta, refit_ops(E, test), test), 'by_k': {}}
    for k in K_FIT:
        if k > s - len(test):
            break
        fit = list(range(k))
        ops = refit_ops(E, fit)
        tf['by_k'][k] = {'fit_contexts': ops_f1(E, model.beta, ops, fit), 'test_contexts': ops_f1(E, model.beta, ops, test)}
    out['operator_transfer'] = tf
    return out


# ---------------------------------------------------------------- read 3: executor

def executor(model, tables, seed):
    """Per-relation thresholds from calibration queries pooled over the tables, then the re-encoding reads."""
    views = [SC.view(model, E) for E in tables]
    keys = {(r, Sx.tobytes()) for r in RELS for st in S.STRATA for Sx in SC.EVW1[(r,)][st]}
    cals = [C.calibrate(FX1, v, seed, keys) for v in views]
    tau = {}
    for r in RELS:
        curve = {t: float(np.mean([c['curves'][r][str(t)] for c in cals])) for t in C.GRID}
        tau[r] = max(curve, key=lambda t: (round(curve[t], 12), -abs(t)))
    arms = {'zero': np.zeros(len(RELS)), 'cal': np.array([tau[r] for r in RELS])}
    out = {'tau_per_relation': {r: tau[r] for r in STRUCT}, 'arms': {}}
    for arm, tv in arms.items():
        evs = [RP.evaluate(v, FX1, SC.EVW1, tv) for v in views]
        fam = {f: {ro: {m: float(np.mean([e['families'][f][ro][m] for e in evs])) for m in ('nonempty_f1', 'empty_rejection')
                        if evs[0]['families'][f][ro][m] is not None} for ro in RP.READOUTS} for f in FAMS}
        typ = {t: {ro: float(np.mean([e['types'][t][ro]['nonempty_f1'] for e in evs])) for ro in RP.READOUTS}
               for t in evs[0]['types']}
        out['arms'][arm] = {'families': fam, 'types': typ}
    return out


# ---------------------------------------------------------------- tasks

def task(job):
    key, res = job
    torch.set_num_threads(1)
    w, c = time.perf_counter(), time.process_time()
    ph = {}
    s, d, seed = res['s'], res['d'], res['seed']
    t = time.perf_counter()
    path = ROOT / res['checkpoint']['file']
    assert nc.sha256(path) == res['checkpoint']['sha256'], f'{key}: checkpoint changed'
    ck = torch.load(path, weights_only=True)
    model = SC.Split(s, d, seed)
    model.load_state_dict(ck['model'])
    model.eval()
    ph['load_and_hash'] = time.perf_counter() - t
    out = {'s': s, 'd': d, 'seed': seed}
    with torch.no_grad():
        t = time.perf_counter()
        acq = S.acquisition(SC.view(model, model.E[0]), model.ops(), FX1, SC.EVW1, strata=('1',))
        stored = res['contexts']['0']['hop_f1_singleton']
        assert all(acq[f'{r}/1']['hop']['f1'] == stored[r] for r in STRUCT), f'{key}: stored hop F1 not reproduced'
        ph['reproduction'] = time.perf_counter() - t
        if s > 1:
            t = time.perf_counter()
            out['tables'] = read_tables(model, seed)
            ph['tables'] = time.perf_counter() - t
        if d in EXEC_D:
            t = time.perf_counter()
            out['converse'] = read_converse(model, res, ck)
            ph['converse'] = time.perf_counter() - t
            t = time.perf_counter()
            E = model.E.detach()
            out['executor'] = {'trained': executor(model, [E[c] for c in eval_ctx(s)], seed),
                               'bound_all': executor(model, [ck['bind/bce/all']], seed)}
            ph['executor'] = time.perf_counter() - t
    rt = {'phase_wall_seconds': ph, 'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, out, rt


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    main_report = json.loads(gzip.decompress(MAIN.read_bytes()))['results']
    only = os.environ.get('EV_ONLY')
    js = [(k, r) for k, r in sorted(main_report.items()) if r['arm'] == 'split' and (not only or k in only.split(','))]
    js.sort(key=lambda j: j[1]['s'] * j[1]['d'] ** 2 * (20 if j[1]['d'] in EXEC_D else 1), reverse=True)
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(task, js, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in sorted(out)})
    tasks = {k: r for k, _, r in sorted(out)}
    rt = {'scope': 'nondeterministic timing; no gradient training, no optimizer updates',
          'command': ' '.join(sys.argv), 'revision': SC.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(SC.X.git('status', '--porcelain')),
          'script_sha256': nc.sha256(__file__), 'main_report_sha256': nc.sha256(MAIN),
          'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_split_code.py', 'experiments/set_scaling.py',
                                                             'experiments/set_reencode_posthoc.py',
                                                             'experiments/set_threshold_calibration.py')},
          'states_read': len(tasks), 'checkpoint_hashes_verified': len(tasks), 'stored_numbers_reproduced': True,
          'new_fits': 0, 'optimizer_steps': 0, 'closed_form_least_squares': 'read 2 only (maps between tables, refitted operators)',
          'calibration_queries_per_table': C.NBATCH * S.BATCH, 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'phase_wall_seconds': {p: float(sum(r['phase_wall_seconds'].get(p, 0) for r in tasks.values()))
                                 for p in ('load_and_hash', 'reproduction', 'tables', 'converse', 'executor')},
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
          'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32 states, float64 least squares',
          'cpu_model': next((x.split(':', 1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')), None),
          'tasks': tasks, 'tuning_cost': 'none run'}
    DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(json.dumps({'status': NAME, 'results': results},
                                                                    sort_keys=True).encode(), mtime=0))
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print('wall seconds', round(rt['wall_seconds']), 'states', len(tasks))


if __name__ == '__main__':
    main()
