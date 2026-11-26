"""Pilot: docs/memory-interface-v6-pilot.md. The frozen v6 `escalate` heads (experiments/memory_interface_v6.py,
unchanged) on probe seed 520, heads only (no predictor, no chains), at 51 and 819 told rows, with a `fixed` control:
the same sense, split and store, lam held at LAM0 (no trials).

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot
"""
import json
import multiprocessing
import os
import resource
import sys
import time

import torch

from experiments import memory_interface_v6 as V6

MI, TF, DUR, N = V6.MI, V6.TF, V6.DUR, V6.N
NAME = 'memory-interface-v6-pilot' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
JOBS = [('escalate', '0.05'), ('escalate', '0.8'), ('fixed', '0.05'), ('fixed', '0.8')]


class Fixed(V6.Escalator):
    """Logs and store as escalate; lam never changes."""

    def check(self, rd, t):
        super().check(rd, t)
        self.lam, self.trial = V6.LAM0, None
        self.log[-1]['lam'] = V6.LAM0
        for k in ('trial_started', 'trial_judged', 'kept'):
            self.log[-1].pop(k, None)


def family_reads(heads, R, rows):
    out = {}
    with torch.no_grad():
        for fam in V6.FAMILIES:
            for kind in ('map', 'set'):
                st = [0., 0., 0., 0., 0.]
                for r in [i for i, k in enumerate(KINDS) if k == kind and V6.FAMILY[i] == fam]:
                    for lo in range(0, N, 256):
                        src = torch.arange(lo, min(N, lo + 256), device=MI.DEV)
                        sel = rows[r, src]
                        pr, y = heads.logits(r, src) > 0, R[r, src].bool()
                        ex = pr.eq(y).all(-1)
                        st[0] += float(sel.sum()); st[1] += float(ex[sel].sum())
                        st[2] += float((pr & y)[sel].sum()); st[3] += float((pr & ~y)[sel].sum())
                        st[4] += float((~pr & y)[sel].sum())
                if st[0]:
                    out[f'{fam}/{kind}'] = {'exact': st[1] / st[0], 'f1': 2 * st[2] / max(2 * st[2] + st[3] + st[4], 1)}
    return out


KINDS = None


def run(job):
    global KINDS
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    R, KINDS, _, _, told_world = MI.world(SEED, N)
    train, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    if arm == 'fixed':
        V6.Escalator = Fixed
    heads, curve, esc = V6.train_kheads(R, train, SEED + 1000, True)
    t1 = time.perf_counter()
    chk = esc['check_mask']
    with torch.no_grad():
        u, lin = heads.u(), heads.linear()
        ratio = float((u.norm(dim=1) / lin.norm(dim=1)).mean())
    log = esc['log']
    fam_of = lambda rs: sorted({V6.FAMILY[r] for r in rs})
    res = {'untold': family_reads(heads, R, ~ev), 'fit_rows': family_reads(heads, R, train & ~chk),
           'check_rows': family_reads(heads, R, chk),
           'combined_told': V6.memory_reads(heads, R, train, esc['store'], KINDS),
           'combined_untold': V6.memory_reads(heads, R, ~ev, esc['store'], KINDS),
           'lambda_final': log[-1]['lam'], 'u_to_linear_norm_ratio_mean': ratio,
           'trials': [{'update': e['update'], 'lam': e['lam'],
                       **{k: (e[k], fam_of(e[k])) for k in ('trial_started', 'trial_judged', 'kept') if k in e}}
                      for e in log if any(k in e for k in ('trial_started', 'trial_judged'))],
           'lambda_trace': [[e['update'], e['lam']] for e in log], 'log': log, 'heads_curve': curve}
    rt = {'heads_wall_seconds': t1 - t0, 'check_wall_seconds': esc['check_wall_seconds'],
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(arm, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, 'lam', res['lambda_final'], flush=True)
    return f'{arm}-f{tag}', res, rt


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    for k, r in results.items():
        print(k, 'lam', r['lambda_final'], 'trials', [(t['update'], t.get('trial_started', t.get('kept'))) for t in r['trials']])


if __name__ == '__main__':
    main()
