"""Score distributions on existing scaling checkpoints and oracle single-threshold reads; no fitting or tuning.

Follow-up named in docs/set-operators-upward-posthoc.md ("Next diagnostic"). Every threshold chosen here is
oracle-assisted: it is picked on the evaluated answers themselves and is not a deployable calibration.

Run: .venv/bin/python -m experiments.set_score_posthoc
Time per checkpoint: O(Q n d + Q n G) for Q evaluated queries, n entities, G grid thresholds;
workspace O(q n + q G) per query batch of size q.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_scaling as SS

GRID = np.round(np.arange(-40, 60.0001, 0.02), 2)
ZERO = int(np.flatnonzero(GRID == 0)[0])
G1 = len(GRID) + 1
POS_Q, NEG_Q, EMPTY_Q = (0, 1, 5, 50), (50, 99, 99.9, 100), (50, 99, 100)
MULT = {'1': (1, 1), '2': (2, 2), '3-4': (3, 4), '5-8': (5, 8), '9+': (9, np.inf)}


class Family:
    def __init__(self):
        self.pos_hist = np.zeros(G1, np.int64)
        self.neg_hist = np.zeros(G1, np.int64)
        self.empty_max_hist = np.zeros(G1, np.int64)
        self.pos_min, self.neg_max = np.inf, -np.inf
        self.score_sum = np.zeros(len(GRID))      # per threshold: sum of query scores (F1, or rejection if empty)
        self.f1_sum = np.zeros(len(GRID))
        self.rej_sum = np.zeros(len(GRID))
        self.nonempty = self.empty = self.separable = 0
        self.mult_hist = {k: np.zeros(G1, np.int64) for k in MULT}

    def add(self, s, y, cnt):
        q, n = s.shape
        bins = np.searchsorted(GRID, s, side='left')            # number of grid points strictly below each score
        flat = (np.arange(q)[:, None] * G1 + bins).ravel()
        all_c = np.bincount(flat, minlength=q * G1).reshape(q, G1)
        pos_c = np.bincount(flat[y.ravel()], minlength=q * G1).reshape(q, G1)
        npred = all_c.sum(1, keepdims=True) - np.cumsum(all_c, 1)[:, :-1]    # scores > GRID[j]
        tp = pos_c.sum(1, keepdims=True) - np.cumsum(pos_c, 1)[:, :-1]
        ny = y.sum(1)
        ne = ny > 0
        f1 = 2 * tp[ne] / (npred[ne] + ny[ne, None])
        rej = (npred[~ne] == 0)
        self.f1_sum += f1.sum(0)
        self.rej_sum += rej.sum(0)
        self.score_sum += f1.sum(0) + rej.sum(0)
        self.nonempty += int(ne.sum())
        self.empty += int((~ne).sum())
        self.pos_hist += pos_c.sum(0)
        self.neg_hist += all_c.sum(0) - pos_c.sum(0)
        for k, (lo, hi) in MULT.items():
            sel = y & (cnt >= lo) & (cnt <= hi)
            self.mult_hist[k] += np.bincount(bins[sel], minlength=G1)
        if y.any():
            self.pos_min = min(self.pos_min, float(s[y].min()))
        if (~y).any():
            self.neg_max = max(self.neg_max, float(s[~y].max()))
        if ne.any():
            sp = s[ne]
            yp = y[ne]
            lo = np.where(yp, sp, np.inf).min(1)
            hi = np.where(~yp, sp, -np.inf).max(1)
            self.separable += int((lo > hi).sum())
        if (~ne).any():
            self.empty_max_hist += np.bincount(np.searchsorted(GRID, s[~ne].max(1)), minlength=G1)

    def queries(self):
        return self.nonempty + self.empty

    def mean_score(self):
        return self.score_sum / self.queries()

    def summary(self):
        ms = self.mean_score()
        j = int(np.argmax(ms))
        out = {
            'queries_nonempty': self.nonempty, 'queries_empty': self.empty,
            'positives': int(self.pos_hist.sum()), 'negatives': int(self.neg_hist.sum()),
            'positive_min': self.pos_min if np.isfinite(self.pos_min) else None,
            'negative_max': self.neg_max if np.isfinite(self.neg_max) else None,
            'positive_quantiles_grid': quantiles(self.pos_hist, POS_Q),
            'negative_quantiles_grid': quantiles(self.neg_hist, NEG_Q),
            'empty_query_max_quantiles_grid': quantiles(self.empty_max_hist, EMPTY_Q),
            'within_query_separable': self.separable / self.nonempty if self.nonempty else None,
            'entry_separable_by_scalar': (bool(self.pos_min > self.neg_max)
                                          if np.isfinite(self.pos_min) and np.isfinite(self.neg_max) else None),
            'at_zero': self.at(ZERO),
            'positives_by_path_multiplicity': {k: {'count': int(h.sum()), 'quantiles_grid': quantiles(h, (5, 50))}
                                               for k, h in self.mult_hist.items()},
            'oracle_family_threshold': float(GRID[j]), 'at_oracle_family_threshold': self.at(j),
        }
        return out

    def at(self, j):
        return {'query_score': float(self.mean_score()[j]),
                'nonempty_f1': float(self.f1_sum[j] / self.nonempty) if self.nonempty else None,
                'empty_rejection': float(self.rej_sum[j] / self.empty) if self.empty else None}


def quantiles(hist, qs):
    """Upper grid edge of the bin holding each quantile (bin 0: below the grid; last bin: above it)."""
    total = hist.sum()
    if not total:
        return None
    c = np.cumsum(hist)
    out = {}
    for q in qs:
        b = int(np.searchsorted(c, q / 100 * total, side='left'))
        out[str(q)] = float(GRID[b]) if b < len(GRID) else float('inf')
    return out


def family_name(kind, t):
    return kind + ('/likes' if 'likes' in t else '')


def collect(model, fx, evs):
    fams = {}

    def add(name, s, y, cnt):
        fams.setdefault(name, Family()).add(s, y, cnt)

    def chain(t, S):
        cnt = S.astype(np.float32)
        for r in t:
            cnt = SS.counts(fx.A[r], cnt)
        s, _, _ = SS.run_chain(model, M, fx, t, S)
        return s, cnt > 0, cnt

    M = model.ops()
    for k in (1, 2, 3, 4):
        for t in fx.types[k]:
            st, y = fx.oracle[t]
            s, yc, cnt = chain(t, fx.onehot(st))
            assert (yc == y).all()
            add(family_name(f'singleton/L{k}', t), s, y, cnt)
            if t == ('child',):
                add('singleton/L1/child', s, y, cnt)
    zero = model.score(torch.zeros(1, model.d)).numpy()
    add('empty_input', zero, np.zeros_like(zero, bool), np.zeros_like(zero))
    for r in SS.RELS:
        for st in ('2-8', '9-16'):
            add(family_name(f'sets{st}/L1', (r,)), *chain((r,), evs[(r,)][st]))
    for t in fx.held2 + fx.types[3]:
        kind = 'held2' if len(t) == 2 else 'L3'
        for st in ('2-8', '9-16'):
            add(family_name(f'sets{st}/{kind}', t), *chain(t, evs[t][st]))
    return fams


def pooled(fams):
    """Oracle single scalar threshold over all structured families, families weighted equally.
    Reads at that threshold are reported for every family, including likes and the child subset."""
    names = [k for k in fams if not k.endswith('/likes') and k != 'singleton/L1/child']
    mean = np.mean([fams[k].mean_score() for k in names], 0)
    j = int(np.argmax(mean))
    pmin = min(fams[k].pos_min for k in names)
    nmax = max(fams[k].neg_max for k in names)
    return {'families': names, 'oracle_threshold': float(GRID[j]), 'mean_query_score_at_oracle': float(mean[j]),
            'mean_query_score_at_zero': float(mean[ZERO]),
            'per_family_at_oracle': {k: f.at(j) for k, f in sorted(fams.items())},
            'positive_min': pmin, 'negative_max': nmax, 'entry_separable_by_scalar': bool(pmin > nmax)}


def main():
    wall, cpu = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    phases = {'fixtures': 0., 'load_and_hash': 0., 'reads': 0.}
    output = []
    for fixture in ('copies8', 'grown8'):
        t = time.perf_counter()
        fx = SS.get_fixture(fixture)
        evs = SS.eval_sets(fx, 'windowed')
        phases['fixtures'] += time.perf_counter() - t
        for d in (256, 384):
            for seed in (450, 451, 452, 453):
                t = time.perf_counter()
                key = f'{fixture}-bank-std-d{d}-T16000-seed{seed}'
                _, result, _ = DUR.load(SS.RUNS / 'done' / f'{key}.json.gz')
                ck = result['checkpoint']
                model = SS.Model('bank', d, seed, fx)
                model.load_state_dict(torch.load(SS.ROOT / ck['file'], weights_only=True))
                model.eval()
                phases['load_and_hash'] += time.perf_counter() - t
                t = time.perf_counter()
                with torch.no_grad():
                    fams = collect(model, fx, evs)
                row = {'fixture': fixture, 'd': d, 'seed': seed, 'checkpoint': ck, 'beta': float(model.beta.detach()),
                       'families': {k: f.summary() for k, f in sorted(fams.items())},
                       'pooled_structured': pooled(fams)}
                phases['reads'] += time.perf_counter() - t
                output.append(row)
                p = row['pooled_structured']
                print(key, 'tau*', p['oracle_threshold'], 'score@0', round(p['mean_query_score_at_zero'], 3),
                      'score@tau*', round(p['mean_query_score_at_oracle'], 3), 'separable', p['entry_separable_by_scalar'],
                      flush=True)
    path = SS.ROOT / 'reports/set-operators-score-posthoc.json'
    path.write_text(json.dumps({'grid': {'start': float(GRID[0]), 'stop': float(GRID[-1]), 'step': 0.02},
                                'rows': output}, indent=2, sort_keys=True) + '\n')
    runtime = {
        'scope': 'Whole post hoc read, including imports excluded from timers; no training; '
                 'thresholds are oracle reads on evaluated answers.',
        'command': '.venv/bin/python -m experiments.set_score_posthoc',
        'script_sha256': SS.nc.sha256(__file__),
        'scaling_source_sha256': SS.nc.sha256(SS.__file__),
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SS.ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=SS.ROOT, text=True),
        'wall_seconds': time.perf_counter() - wall,
        'process_cpu_seconds': time.process_time() - cpu,
        'phase_wall_seconds': phases, 'checkpoints': len(output), 'grid_thresholds': len(GRID),
        'new_fits': 0, 'optimizer_steps': 0, 'workers': 1, 'torch_threads': 1,
        'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(),
        'torch_build_config': torch.__config__.show(),
        'peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    path.with_name('set-operators-score-posthoc-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
