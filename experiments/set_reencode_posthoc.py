"""Decode, threshold and re-encode between hops on existing set-operator checkpoints; no fitting.

Follow-up to docs/set-operators-score-posthoc.md. Readouts per chain, each under two threshold arms:
  latent    the trained chain: code -> M_r1 -> ... -> M_rk -> decoder (the published read)
  reencode  after every hop decode to a boolean set (score > tau_r), re-encode it as c(S) = S E, continue
  forced    oracle: each hop starts from c(true intermediate set); upper bound for reencode
Threshold arms: 'zero' (trained decoder, tau = 0) and 'cal' (per-relation tau from threshold calibration v1's
procedure on held-apart training-distribution queries; never on evaluated answers). In latent and forced the final
hop's tau is used, as in calibration v1. Every training input was a canonical code c(S) of a boolean set, so
reencode keeps each hop's input in the training format.

Comparisons named before the run: reencode vs latent on singleton L3-L4 and on 9-16 set chains (does a bounded
state repair chains?), reencode vs forced (cost of decoding errors), and propagation (how often an intermediate
decoded set is exact).

Run: .venv/bin/python -m experiments.set_reencode_posthoc
Time per hop and query: latent O(d^2) + final O(n d); reencode O(n d) decode + O(n d) re-encode + O(d^2).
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
from experiments import set_threshold_calibration as C      # imported for calibrate(); its tau patch stays at zero

ROOT = SS.ROOT
CKPTS = ([(f, d, 'std', s, f'runs/set-operators-scaling-v1/done/{f}-bank-std-d{d}-T16000-seed{s}.json.gz')
          for f in ('copies8', 'grown8') for d in (256, 384) for s in (450, 451, 452, 453)] +
         [('copies8', 256, 'count', s, f'runs/set-operators-count-target-v1/done/copies8-bank-count-d256-T16000-seed{s}.json.gz')
          for s in (450, 451, 452, 453)])
READOUTS = ('latent', 'reencode', 'forced')


class Acc:
    def __init__(self):
        self.f1, self.rej, self.exact = [], [], []

    def add(self, pred, y):
        ne = y.any(1)
        tp = (pred & y).sum(1)
        f1 = 2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1)
        self.f1.append(f1[ne])
        self.rej.append((pred.sum(1) == 0)[~ne])
        self.exact.append((pred == y).all(1))

    def out(self):
        cat = lambda x: np.concatenate(x) if x else np.zeros(0)
        f1, rej, ex = cat(self.f1), cat(self.rej), cat(self.exact)
        return {'nonempty_f1': float(f1.mean()) if len(f1) else None, 'n_nonempty': int(len(f1)),
                'empty_rejection': float(rej.mean()) if len(rej) else None, 'n_empty': int(len(rej)),
                'exact': float(ex.mean()) if len(ex) else None}


def chain_reads(m, M, fx, seq, S, tau):
    """Final boolean predictions per readout and, for reencode, exactness of each decoded intermediate set."""
    ri = [SS.RELS.index(r) for r in seq]
    truth = [S]
    for r in seq:
        truth.append(SS.image(fx.A[r], truth[-1]))
    out = {}
    v = m.code(S)
    for i in ri:
        v = v @ M[i].T
    out['latent'] = m.score(v).numpy() > tau[ri[-1]]
    cur, inter_exact = S, []
    for h, i in enumerate(ri):
        cur = m.score(m.code(cur) @ M[i].T).numpy() > tau[i]
        if h < len(ri) - 1:
            inter_exact.append(float((cur == truth[h + 1]).all(1).mean()))
    out['reencode'] = cur
    out['forced'] = m.score(m.code(truth[-2]) @ M[ri[-1]].T).numpy() > tau[ri[-1]]
    return out, truth[-1], inter_exact


def family(kind, t):
    return kind + ('/likes' if 'likes' in t else '')


def evaluate(m, fx, evw, tau):
    accs, inter, per_type = {}, {}, {}
    M = m.ops()

    def add(name, t, preds, y, ie):
        for ro in READOUTS:
            accs.setdefault(name, {r: Acc() for r in READOUTS})[ro].add(preds[ro], y)
        if ie:
            inter.setdefault(name, []).append(ie)

    for k in (1, 2, 3, 4):
        for t in fx.types[k]:
            st, y_or = fx.oracle[t]
            preds, y, ie = chain_reads(m, M, fx, t, fx.onehot(st), tau)
            assert (y == y_or).all()
            add(family(f'singleton/L{k}', t), t, preds, y, ie)
            if t in (('child',), ('child', 'child'), ('parent', 'parent'), ('child', 'child', 'child')):
                a = {ro: Acc() for ro in READOUTS}
                for ro in READOUTS:
                    a[ro].add(preds[ro], y)
                per_type['/'.join(t)] = {ro: a[ro].out() for ro in READOUTS}
    for r in SS.RELS:
        for st in ('2-8', '9-16'):
            preds, y, ie = chain_reads(m, M, fx, (r,), evw[(r,)][st], tau)
            add(family(f'sets{st}/L1', (r,)), (r,), preds, y, ie)
    for t in fx.held2 + fx.types[3]:
        kind = 'held2' if len(t) == 2 else 'L3'
        for st in ('2-8', '9-16'):
            preds, y, ie = chain_reads(m, M, fx, t, evw[t][st], tau)
            add(family(f'sets{st}/{kind}', t), t, preds, y, ie)
    fams = {name: {ro: a.out() for ro, a in d.items()} for name, d in sorted(accs.items())}
    for name, lists in inter.items():
        depth = max(len(x) for x in lists)
        fams[name]['reencode_intermediate_exact_by_hop'] = [
            float(np.mean([x[h] for x in lists if len(x) > h])) for h in range(depth)]
    return {'families': fams, 'types': per_type}


def main():
    wall, cpu = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    phases = {'fixtures': 0., 'load_and_hash': 0., 'calibration': 0., 'reads': 0.}
    rows = []
    evs = {}
    for fix, d, loss, seed, rec in CKPTS:
        t = time.perf_counter()
        fx = SS.get_fixture(fix)
        if fix not in evs:
            evs[fix] = SS.eval_sets(fx, 'windowed')
        evw = evs[fix]
        phases['fixtures'] += time.perf_counter() - t
        t = time.perf_counter()
        _, res, _ = DUR.load(ROOT / rec)                     # verifies the checkpoint hash
        ck = res['checkpoint']
        m = SS.Model('bank', d, seed, fx)
        m.load_state_dict(torch.load(ROOT / ck['file'], weights_only=True))
        m.eval()
        phases['load_and_hash'] += time.perf_counter() - t
        t = time.perf_counter()
        keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
        cal = C.calibrate(fx, m, seed, keys)
        phases['calibration'] += time.perf_counter() - t
        taus = {'zero': np.zeros(len(SS.RELS)),
                'cal': np.array([cal['tau_per_relation'].get(r, 0.) for r in SS.RELS])}
        t = time.perf_counter()
        row = {'fixture': fix, 'd': d, 'loss': loss, 'seed': seed, 'checkpoint': ck,
               'calibration': {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries'],
                               'dropped_fraction': cal['dropped_fraction']},
               'arms': {}}
        with torch.no_grad():
            for arm, tau in taus.items():
                row['arms'][arm] = evaluate(m, fx, evw, tau)
        phases['reads'] += time.perf_counter() - t
        rows.append(row)
        f = row['arms']['zero']['families']
        print(fix, d, loss, seed, 'L4 latent/reencode/forced',
              [round(f['singleton/L4'][ro]['nonempty_f1'], 3) for ro in READOUTS],
              '9-16 L3', [round(f['sets9-16/L3'][ro]['nonempty_f1'], 3) for ro in READOUTS], flush=True)
    path = ROOT / 'reports/set-operators-reencode-posthoc.json'
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + '\n')
    runtime = {
        'scope': 'Whole post hoc read including calibration; no training. Thresholds from calibration queries only.',
        'command': '.venv/bin/python -m experiments.set_reencode_posthoc',
        'script_sha256': SS.nc.sha256(__file__),
        'source_sha256': {p: SS.nc.sha256(ROOT / p) for p in
                          ('experiments/set_scaling.py', 'experiments/set_threshold_calibration.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - wall,
        'process_cpu_seconds': time.process_time() - cpu,
        'phase_wall_seconds': phases, 'checkpoints': len(rows),
        'calibration_queries_per_checkpoint': [r['calibration']['queries'] for r in rows],
        'new_fits': 0, 'optimizer_steps': 0, 'workers': 1, 'torch_threads': 1, 'blas_threads': 1,
        'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(),
        'torch_build_config': torch.__config__.show(),
        'peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    path.with_name('set-operators-reencode-posthoc-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
