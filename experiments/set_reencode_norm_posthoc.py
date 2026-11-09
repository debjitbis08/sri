"""Re-encoding between hops under the bias and the norm-relative decoders; no fitting.

Follow-up to docs/set-operators-reencode-posthoc.md, asked for by its external review: which calibrated
canonicalization is the baseline a learned processor must beat? Decoders, both calibrated per relation with
the norm-relative decoder's procedure (calibration v1 stream, single steps only, never evaluated answers):
  bias        score = v.x_b + beta > tau_r          (grid -4..1, ties toward 0)
  normwide    score = v.x_b / |x_b|^2 > tau_r       (grid 0.30..1.50, ties toward 0.5)
Readouts as in the re-encoding note: latent, reencode (decode with the same decoder after every hop, re-encode
c(S) = S E), forced (true-intermediate reference). Checkpoints: the 20 of the re-encoding note.

Run: .venv/bin/python -m experiments.set_reencode_norm_posthoc
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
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
from experiments import set_norm_decoder as ND
from experiments import set_norm_decoder_wide as NDW          # registers the 0.30-1.50 'normwide' grid
from experiments import set_reencode_posthoc as RE

ROOT = SS.ROOT
DECODERS = ('bias', 'normwide')
READOUTS = RE.READOUTS


def scorer(m, mode):
    nrm = (m.E.detach() ** 2).sum(1)
    if mode == 'bias':
        return lambda v: m.score(v).numpy()
    return lambda v: ((v @ m.E.detach().T) / nrm).numpy()


def chain_reads(m, M, fx, seq, S, tau, sc):
    ri = [SS.RELS.index(r) for r in seq]
    truth = [S]
    for r in seq:
        truth.append(SS.image(fx.A[r], truth[-1]))
    out = {}
    v = m.code(S)
    for i in ri:
        v = v @ M[i].T
    out['latent'] = sc(v) > tau[ri[-1]]
    cur, inter_exact = S, []
    for h, i in enumerate(ri):
        cur = sc(m.code(cur) @ M[i].T) > tau[i]
        if h < len(ri) - 1:
            inter_exact.append(float((cur == truth[h + 1]).all(1).mean()))
    out['reencode'] = cur
    out['forced'] = sc(m.code(truth[-2]) @ M[ri[-1]].T) > tau[ri[-1]]
    return out, truth[-1], inter_exact


def evaluate(m, fx, evw, tau, sc):
    RE.chain_reads = lambda m_, M_, fx_, seq, S, tau_: chain_reads(m_, M_, fx_, seq, S, tau_, sc)
    return RE.evaluate(m, fx, evw, tau)


def main():
    wall, cpu = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    phases = {'fixtures': 0., 'load_and_hash': 0., 'calibration': 0., 'reads': 0.}
    rows, evs = [], {}
    for fix, d, loss, seed, rec in RE.CKPTS:
        t = time.perf_counter()
        fx = SS.get_fixture(fix)
        if fix not in evs:
            evs[fix] = SS.eval_sets(fx, 'windowed')
        evw = evs[fix]
        phases['fixtures'] += time.perf_counter() - t
        t = time.perf_counter()
        _, res, _ = DUR.load(ROOT / rec)
        ck = res['checkpoint']
        m = SS.Model('bank', d, seed, fx)
        m.load_state_dict(torch.load(ROOT / ck['file'], weights_only=True))
        m.eval()
        phases['load_and_hash'] += time.perf_counter() - t
        keys = {(r, S.tobytes()) for r in SS.RELS for st in SS.STRATA for S in evw[(r,)][st]}
        row = {'fixture': fix, 'd': d, 'loss': loss, 'seed': seed, 'checkpoint': ck, 'calibration': {}, 'decoders': {}}
        for mode in DECODERS:
            t = time.perf_counter()
            ND.NRM = (m.E.detach() ** 2).sum(1)
            cal = ND.calibrate(fx, m, seed, keys, mode)
            phases['calibration'] += time.perf_counter() - t
            tau = np.array([cal['tau_per_relation'].get(r, ND.TIE[mode]) for r in SS.RELS])
            row['calibration'][mode] = {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries'],
                                        'dropped_fraction': cal['dropped_fraction'],
                                        'grid_edges_hit': sorted(r for r, x in cal['tau_per_relation'].items()
                                                                 if x in (ND.GRID[mode][0], ND.GRID[mode][-1]))}
            t = time.perf_counter()
            with torch.no_grad():
                row['decoders'][mode] = evaluate(m, fx, evw, tau, scorer(m, mode))
            phases['reads'] += time.perf_counter() - t
        rows.append(row)
        f = {k: row['decoders'][k]['families'] for k in DECODERS}
        print(fix, d, loss, seed, {k: [round(f[k]['singleton/L4'][ro]['nonempty_f1'], 3) for ro in READOUTS] +
                                   [round(f[k]['sets9-16/L3'][ro]['nonempty_f1'], 3) for ro in READOUTS] for k in DECODERS},
              flush=True)
    path = ROOT / 'reports/set-operators-reencode-norm-posthoc.json'
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + '\n')
    runtime = {
        'scope': 'Whole post hoc read including calibration; no training. Thresholds from calibration queries only.',
        'command': '.venv/bin/python -m experiments.set_reencode_norm_posthoc',
        'script_sha256': SS.nc.sha256(__file__),
        'source_sha256': {p: SS.nc.sha256(ROOT / p) for p in
                          ('experiments/set_scaling.py', 'experiments/set_threshold_calibration.py',
                           'experiments/set_norm_decoder.py', 'experiments/set_norm_decoder_wide.py',
                           'experiments/set_reencode_posthoc.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - wall, 'process_cpu_seconds': time.process_time() - cpu,
        'phase_wall_seconds': phases, 'checkpoints': len(rows),
        'new_fits': 0, 'optimizer_steps': 0, 'workers': 1, 'torch_threads': 1, 'blas_threads': 1,
        'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    path.with_name('set-operators-reencode-norm-posthoc-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
