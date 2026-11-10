"""Fold-in: holding scale, norm decoder, weak mapping (docs/set-new-entities-scale.md).

Variants of new entities v1's fold-in (experiments/set_new_entities.py, frozen): undetached mapping with new-code
norms held at their class's trained median (and a detached control), the d256 count base (norm decoder) with an
undetached count mapping, and BCE-placed codes continued with a weak detached mapping.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_new_entities_scale          (rerun to resume)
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
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP

ROOT, nc = NE.ROOT, NE.nc
NAME = 'set-new-entities-scale'
DOC = ROOT / 'docs' / f'{NAME}.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450, 451, 452, 453)
# arm: (d, loss, world, mapping form, weight, normfix, start, snapshots, stream index)
ARMS = {
    'full-normfix': (384, 'std', 'detached', 'full', 1., True, None, (NE.T1, NE.T2), 5),
    'full-normfix-attached': (384, 'std', 'attached', 'full', 1., True, None, (NE.T1, NE.T2), 6),
    'full-normfix-warm': (384, 'std', 'detached', 'full', 1., True, 'bce', (NE.T1,), 7),
    'detached-normfix': (384, 'std', 'detached', 'detached', 1., True, None, (NE.T1, NE.T2), 8),
    'count-full': (256, 'count', 'detached', 'full', 1., False, None, (NE.T1, NE.T2), 9),
    'bce-then-map-0.1': (384, 'std', 'detached', 'detached', .1, False, 'bce', (NE.T1,), 10),
    'bce-then-map-0.01': (384, 'std', 'detached', 'detached', .01, False, 'bce', (NE.T1,), 11),
}


def loss_parts(p, E, rs, Ss, loss_kind, form):
    """v1's loss_fn split into (bce, mapping); form 'detached' (as v1) or 'full' (target differentiated)."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    St = torch.as_tensor(Ss, dtype=torch.float32)
    v0 = St @ E
    parts, tg = [], []
    for r in np.unique(rs):
        m = torch.as_tensor(rs == r)
        parts.append(v0[m] @ p.b.M[r].T)
        tg.append(St[m] @ p.Af[r])
    v, Yc = torch.cat(parts), torch.cat(tg)
    y = (Yc > 0).float()
    bce = F.binary_cross_entropy_with_logits(v @ E.T + p.b.beta, y, reduction='none').sum() / (len(rs) * p.w.n)
    t = (Yc if loss_kind == 'count' else y) @ E
    mp = ((v - (t.detach() if form == 'detached' else t)) ** 2).sum(1).mean() / p.b.d
    return bce, mp


def class_norms(p):
    """Median trained norm of each fitted entity's class (base codes only)."""
    b, w = p.b, p.w
    old_cls = w.cls[w.old_idx]
    med = {c: float(b.E[torch.as_tensor(np.flatnonzero(old_cls == c))].norm(dim=1).median()) for c in NE.CLASSES}
    return torch.tensor([med[c] for c in w.cls[p.fitted_np]], dtype=torch.float32)


def fit(p, stream, snaps, loss_kind, form, lam, normfix, X0):
    X = nn.Parameter(NE.init_codes(p, [NE.INIT_STREAM] + stream) if X0 is None else X0.clone())
    target = class_norms(p)
    fix = lambda: X.data.mul_((target / X.data.norm(dim=1).clamp_min(1e-12))[:, None])
    if normfix:
        fix()
    opt = torch.optim.Adam([X], lr=NE.LR)
    rng = np.random.default_rng([NE.QUERY_STREAM] + stream)
    out, log, t0 = {}, [], time.perf_counter()
    for step in range(1, max(snaps) + 1):
        rs, Ss = NE.batch(p, rng)
        bce, mp = loss_parts(p, p.E0.index_put((p.fitted,), X), rs, Ss, loss_kind, form)
        loss = bce + lam * mp
        opt.zero_grad()
        loss.backward()
        opt.step()
        if normfix:
            with torch.no_grad():
                fix()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % 100 == 0 or step in snaps:
            log.append([step, float(bce), float(mp)])
        if step in snaps:
            out[step] = X.detach().clone()
    return out, log, time.perf_counter() - t0


def loss_value(p, X, smp, loss_kind):
    E = p.E0.index_put((p.fitted,), X).detach()
    out = {}
    with torch.no_grad():
        for part, batches in smp.items():
            v = [loss_parts(p, E, rs, Ss, loss_kind, 'detached') for rs, Ss in batches]
            out[part] = {'bce': float(np.mean([float(a) for a, _ in v])), 'map': float(np.mean([float(m) for _, m in v]))}
    out['weighted_total'] = sum(w * (out[k]['bce'] + out[k]['map']) for k, w in (('new', 1 - NE.REPLAY),
                                                                               ('replay', NE.REPLAY)))
    return out


def key_of(arm, seed):
    return f'{arm}-seed{seed}'


def save_codes(key, step, X):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(X, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def job(arg):
    arm, seed = arg
    d, loss, world, form, lam, normfix, start, snaps, sidx = ARMS[arm]
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(arm, seed)
    b, gates, cks = NE.setup(d, loss, seed)
    w = NE.World((0,), attached=(world == 'attached'))
    prob = NE.new_world_problem(b, w, 8, 'all')
    present = np.zeros(w.n, bool)
    present[w.old_idx] = True
    pre_sys = NE.Sys(b, prob.E0, present)
    spec = {'new': [8], 'cold': list(range(8))} | ({'c0': [0]} if world == 'attached' else {})
    X0, start_ck = (MP.v1_codes('fold-in-bce', seed, NE.T1) if start == 'bce' else (None, None))
    ph = {}
    t0 = time.perf_counter()
    groups = NE.make_groups(w, spec)
    old_items, old_pre, old_tru, old_base = NE.old_reference(b, w, pre_sys, gates)
    ph['suites_and_pre_introduction'] = time.perf_counter() - t0
    codes, log, tfit = fit(prob, [seed, NE.WORLDS.index(world), 0, sidx], snaps, loss, form, lam, normfix, X0)
    ph['fitting'] = tfit
    smp = MP.fixed_sample(prob, seed, 0)
    res = {'arm': arm, 'seed': seed, 'd': d, 'loss': loss, 'world': world, 'mapping_form': form, 'mapping_weight': lam,
           'normfix': normfix, 'warm_start_from': start_ck, 'n_world': w.n, 'base_checkpoint': b.ck,
           'gate_checkpoints': cks, 'log': log, 'snapshots': {}, 'posthoc_reads': {}, 'codes': {}}
    t0 = time.perf_counter()
    for step, X in sorted(codes.items()):
        res['snapshots'][str(step)] = NE.evaluate(b, w, gates, X, prob, groups, old_items, old_pre, old_tru, old_base)
        res['posthoc_reads'][str(step)] = {'margins': MP.margins(prob, X), 'loss_value': loss_value(prob, X, smp, loss)}
        res['codes'][str(step)] = save_codes(key, step, X)
    ph['evaluation'] = time.perf_counter() - t0
    upd = max(snaps)
    rt = {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd,
          'trainable_parameters': int(len(prob.fitted_np) * b.d), 'wall_seconds': time.perf_counter() - w_,
          'cpu_seconds': time.process_time() - c_, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


def wrapped(arg):
    path = RUNS / 'done' / f'{key_of(*arg)}.json.gz'
    if path.exists():
        try:
            k, res, rt = DUR.load(path)
            for ck in res['codes'].values():
                if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                    raise ValueError('codes changed')
            return k, res, rt
        except (OSError, ValueError, json.JSONDecodeError, EOFError):
            pass
    o = DUR.roundtrip(job(arg))
    DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
    return o


def summarize(results):
    out = {}
    for arm in ARMS:
        rs = [results[key_of(arm, s)] for s in SEEDS]
        e = {}
        for step in rs[0]['snapshots']:
            sn = [r['snapshots'][step] for r in rs]
            e[step] = {'outcome': NE.outcome([x['criteria'] for x in sn]),
                       'criteria_per_seed': [x['criteria'] for x in sn],
                       'P1': [x['groups']['new']['placement']['P1'] for x in sn],
                       'P2': [x['groups']['new']['placement']['P2'] for x in sn],
                       'T': [x['groups']['new']['typing']['resp']['T'] for x in sn],
                       'Cp': [x['groups']['new']['typing']['resp']['Cp'] for x in sn],
                       'R_oracle': [{k: x['retention']['oracle'][k] for k in ('changed_fraction', 'delta', 'pass')}
                                    for x in sn],
                       'R_resp': [{k: x['retention']['resp'][k] for k in ('changed_fraction', 'delta', 'pass')}
                                  for x in sn],
                       'J': [x['joining'] for x in sn], 'z': [x['z'] for x in sn],
                       'margins': [r['posthoc_reads'][step]['margins'] for r in rs],
                       'loss_value': [r['posthoc_reads'][step]['loss_value'] for r in rs]}
        out[arm] = e
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    (RUNS / 'done').mkdir(parents=True, exist_ok=True)
    args = [(a, s) for a in ARMS for s in SEEDS]
    args.sort(key=lambda a: len(ARMS[a[0]][7]) == 1)                      # long fits first
    workers = int(os.environ.get('EV_WORKERS', '5'))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=4) as pool:
        out = pool.map(wrapped, args, chunksize=1)
    results = {k: r for k, r, _ in out}
    summary = summarize(results)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results, 'summary': summary}, f, sort_keys=True, default=float)
    runtime = {
        'command': '.venv/bin/python -m experiments.set_new_entities_scale',
        'doc_sha256_at_run': nc.sha256(DOC), 'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_new_entities.py',
                                                           'experiments/set_new_entities_mapping_posthoc.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt['cpu_seconds'] for _, _, rt in out), 'workers': workers,
        'torch_threads': 1, 'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'tasks': {k: rt for k, _, rt in out},
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    for arm, e in summary.items():
        print(arm, {s: v['outcome'] for s, v in e.items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
