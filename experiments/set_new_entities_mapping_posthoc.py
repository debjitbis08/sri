"""Why the mapping loss blocks fold-in placement: post hoc reads (docs/set-new-entities-mapping-posthoc.md).

Main condition of new entities v1 (d384 std, detached, told all). Saved codes are hash-checked. Reads: score margins,
base-loss value, semi-gradient update field, linear paths between sub-threshold and placed codes, and warm-start fits
of the base loss from placed codes (the only training).

  .venv/bin/python -m experiments.set_new_entities_mapping_posthoc          (rerun to resume)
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
from experiments import set_new_entities as NE
from experiments import set_types as ST

ROOT, nc = NE.ROOT, NE.nc
NAME = 'set-new-entities-mapping-posthoc'
DOC = ROOT / 'docs' / f'{NAME}.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
V1 = ROOT / 'runs' / 'set-new-entities-v1'
SEEDS = (450, 451, 452, 453)
D, LOSS = 384, 'std'
SAMPLE_STREAM, WARM_STREAM = 2094, 2095
NB = 32                                   # batches of 64 per part (new copy, replay)
ALPHAS = (0., .25, .5, .75, 1.)
RELS, DOM, RNG_, STRUCT, CLASSES = NE.RELS, NE.DOM, NE.RNG_, NE.STRUCT, NE.CLASSES


def v1_codes(arm, seed, step):
    key = NE.key_of((D, LOSS, 'detached', 'all', arm, seed))
    _, res, _ = DUR.load(V1 / 'done' / f'{key}.json.gz')
    ck = res['codes'][str(step)]
    assert nc.sha256(ROOT / ck['file']) == ck['sha256'], ck
    return torch.load(ROOT / ck['file'], weights_only=True), ck


# ---------------------------------------------------------------- reads

def margins(p, X):
    """Single starts from the fitted copy; every structural relation (and likes, apart), both directions."""
    b, w = p.b, p.w
    E = p.E0.index_put((p.fitted,), X).detach()
    sysm = NE.Sys(b, E, np.ones(w.n, bool))
    med = float(b.E.norm(dim=1).median())
    out = {'rel': {}}
    tp_all = np.zeros(2)
    f1s = []
    with torch.no_grad():
        for r in STRUCT + ('likes',):
            i = RELS.index(r)
            tau = float(b.tau[i])
            for inv in (False, True):
                src = w.members(ST.src_class(r, inv), [p.new_copy])
                S = w.onehot(src)
                y = ST.truth_hop(w, r, inv, S)
                ne = y.any(1)
                if not ne.any():
                    continue
                v = sysm.tr_v(S, r) if inv else sysm.code(S) @ b.M[i].T
                s = sysm.score(v).numpy()
                rng_mask = w.mask[ST.tgt_class(r, inv)]
                t = torch.as_tensor(y, dtype=torch.float32) @ E
                vn, tn = v[ne], t[ne]
                gain = ((vn * tn).sum(1) / (tn * tn).sum(1)).numpy()
                cos = ((vn * tn).sum(1) / (vn.norm(dim=1) * tn.norm(dim=1))).numpy()
                ratio = (vn.norm(dim=1) / tn.norm(dim=1)).numpy()
                pos = s[y]
                fal = np.where(~y & rng_mask[None, :], s, -np.inf).max(1)
                pred = (s > tau) & rng_mask[None, :]
                tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                k = f'{r}/{"conv" if inv else "fwd"}'
                out['rel'][k] = {'true_above_tau': float((pos > tau).mean()),
                                 'median_true_minus_tau': float(np.median(pos) - tau),
                                 'max_false_minus_tau': float(np.max(fal[ne]) - tau),
                                 'projection_gain_median': float(np.median(gain)),
                                 'cosine_median': float(np.median(cos)),
                                 'output_to_target_norm_median': float(np.median(ratio)),
                                 'single_f1': float(f1)}
                if r != 'likes':
                    tp_all += [(pos > tau).sum(), pos.size]
                    f1s.append(f1)
    out['true_above_tau_struct'] = float(tp_all[0] / tp_all[1])
    out['single_f1_struct_mean'] = float(np.mean(f1s))
    nr = (X.norm(dim=1) / med).numpy()
    cls = w.cls[p.fitted_np]
    out['norm_ratio_by_class'] = {c: float(np.median(nr[cls == c])) for c in CLASSES if (cls == c).any()}
    loc = w.local[p.fitted_np]
    lev = np.floor(np.log2(loc % 15 + 1)).astype(int)
    out['norm_ratio_people_by_level'] = {int(l): float(np.median(nr[(cls == 'people') & (lev == l)]))
                                         for l in range(4)}
    return out


def sample(p, rng, old):
    rs, Ss = [], []
    for _ in range(NE.BATCH):
        c = p.old_copies[int(rng.integers(len(p.old_copies)))] if old else p.new_copy
        r = p.rels[int(rng.integers(len(p.rels)))]
        Ss.append(NE.SS.sample_set(rng, p.w.members(DOM[RELS[r]], [c]), int(rng.integers(0, NE.MAXSET + 1)), p.w.n))
        rs.append(r)
    return np.array(rs), np.stack(Ss)


def fixed_sample(p, seed, case):
    rng = np.random.default_rng([SAMPLE_STREAM, seed, case])
    return {'new': [sample(p, rng, False) for _ in range(NB)], 'replay': [sample(p, rng, True) for _ in range(NB)]}


def field(p, X, smp):
    """Loss value and semi-gradient (detached mapping target, as fitted) per part; BCE and mapping apart."""
    out = {}
    wts = {'new': 1 - NE.REPLAY, 'replay': NE.REPLAY}
    G = {k: torch.zeros_like(X) for k in ('bce', 'map')}
    for part, batches in smp.items():
        vals = {'bce': 0., 'map': 0.}
        gp = {k: torch.zeros_like(X) for k in ('bce', 'map')}
        for rs, Ss in batches:
            Xp = nn.Parameter(X.clone())
            E = p.E0.index_put((p.fitted,), Xp)
            lb = NE.loss_fn(p, E, rs, Ss, LOSS, False)
            gb, = torch.autograd.grad(lb, Xp, retain_graph=False)
            Xp2 = nn.Parameter(X.clone())
            E2 = p.E0.index_put((p.fitted,), Xp2)
            lt = NE.loss_fn(p, E2, rs, Ss, LOSS, True)
            gt, = torch.autograd.grad(lt, Xp2)
            vals['bce'] += float(lb) / len(batches)
            vals['map'] += float(lt - lb) / len(batches)
            gp['bce'] += gb / len(batches)
            gp['map'] += (gt - gb) / len(batches)
        out[part] = vals
        for k in G:
            G[k] += wts[part] * gp[k]
    out['weighted_total'] = sum(wts[pt] * (out[pt]['bce'] + out[pt]['map']) for pt in wts)
    rms = lambda g: float(g.pow(2).sum(1).mean().sqrt())
    sc = lambda g: float((g * X).sum())               # d/ds of the field's loss at s = 1 for X -> sX (descent: -)
    out['semi_gradient'] = {'rms_per_entity': {k: rms(g) for k, g in G.items()} | {'total': rms(G['bce'] + G['map'])},
                            'rescaling_component': {k: sc(g) for k, g in G.items()}
                                                   | {'total': sc(G['bce'] + G['map'])},
                            'cos_bce_map': float((G['bce'] * G['map']).sum() / (G['bce'].norm() * G['map'].norm()))}
    return out


def read_all(p, X, smp):
    return {'margins': margins(p, X), 'field': field(p, X, smp)}


def warm(p, X0, stream):
    """v1's fold_in, but from X0 (base loss with mapping term)."""
    X = nn.Parameter(X0.clone())
    opt = torch.optim.Adam([X], lr=NE.LR)
    rng = np.random.default_rng(stream)
    t0 = time.perf_counter()
    for _ in range(NE.T1):
        rs, Ss = NE.batch(p, rng)
        loss = NE.loss_fn(p, p.E0.index_put((p.fitted,), X), rs, Ss, LOSS, True)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return X.detach().clone(), time.perf_counter() - t0


# ---------------------------------------------------------------- one seed

def seed_job(seed):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    b = ST.base(LOSS, D, seed)
    ph, res = {}, {'seed': seed, 'base_checkpoint': b.ck, 'codes_in': {}, 'cases': {}}
    # new copy (copy 8 of the detached world)
    wn = NE.World((0,))
    pn = NE.new_world_problem(b, wn, 8, 'all')
    # refit-copy7 (copy 7 of the base world)
    wr = NE.World()
    E0 = b.E.clone()
    fr = np.flatnonzero(wr.copy == 7)
    E0[torch.as_tensor(fr)] = 0.
    pr = NE.Problem(b, wr, E0, fr, 7, range(7), 'all')
    sets = {}
    for name, arm, step in (('fold-in-T2250', 'fold-in', 2250), ('fold-in-T9000', 'fold-in', 9000),
                            ('bce', 'fold-in-bce', 2250), ('refit-T2250', 'refit-copy7', 2250)):
        sets[name], res['codes_in'][name] = v1_codes(arm, seed, step)
    sets['trained-copy7'] = b.E[torch.as_tensor(fr)].clone()
    t0 = time.perf_counter()
    for case, p, names, path in (('new', pn, ('fold-in-T2250', 'fold-in-T9000', 'bce'), ('fold-in-T2250', 'bce')),
                                 ('copy7', pr, ('refit-T2250', 'trained-copy7'), ('refit-T2250', 'trained-copy7'))):
        smp = fixed_sample(p, seed, 0 if case == 'new' else 1)
        cr = {'points': {n: read_all(p, sets[n], smp) for n in names}, 'path': {}}
        Xa, Xb = sets[path[0]], sets[path[1]]
        for a in ALPHAS:
            Xm = (1 - a) * Xa + a * Xb
            m, f = margins(p, Xm), field(p, Xm, smp)
            cr['path'][str(a)] = {'true_above_tau_struct': m['true_above_tau_struct'],
                                  'single_f1_struct_mean': m['single_f1_struct_mean'],
                                  'new': f['new'], 'replay': f['replay'], 'weighted_total': f['weighted_total']}
        cr['path_ends'] = list(path)
        ph[f'reads_{case}'] = time.perf_counter() - t0
        start = 'bce' if case == 'new' else 'trained-copy7'
        Xw, tw = warm(p, sets[start], [WARM_STREAM, seed, 0 if case == 'new' else 1])
        ph[f'warm_{case}_fit'] = tw
        f = RUNS / f'd{D}-{LOSS}-{case}-warm-from-{start}-seed{seed}-T{NE.T1}.pt'
        RUNS.mkdir(parents=True, exist_ok=True)
        torch.save(Xw, f)
        DUR.fsync_path(f)
        cr['warm'] = {'from': start, 'updates': NE.T1, 'read': read_all(p, Xw, smp),
                      'codes': {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)},
                      'shift_rms_relative': float((Xw - sets[start]).norm() / sets[start].norm())}
        res['cases'][case] = cr
        t0 = time.perf_counter()
    rt = {'phases_wall_seconds': ph, 'wall_seconds': time.perf_counter() - w_, 'cpu_seconds': time.process_time() - c_,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'warm_updates_per_case': NE.T1,
          'sample_queries_per_part': NB * NE.BATCH}
    print(f'Finished seed {seed} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return res, rt


def wrapped(seed):
    path = RUNS / 'done' / f'seed{seed}.json.gz'
    if path.exists():
        try:
            return DUR.load(path)
        except (OSError, ValueError, json.JSONDecodeError, EOFError):
            pass
    res, rt = seed_job(seed)
    o = DUR.roundtrip((seed, res, rt))
    DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
    return o


def main():
    w, c = time.perf_counter(), time.process_time()
    (RUNS / 'done').mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context('fork').Pool(len(SEEDS)) as pool:
        out = pool.map(wrapped, SEEDS, chunksize=1)
    results = {str(s): r for s, r, _ in out}
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True, default=float)
    runtime = {
        'command': '.venv/bin/python -m experiments.set_new_entities_mapping_posthoc',
        'doc_sha256_at_run': nc.sha256(DOC), 'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in ('experiments/set_new_entities.py',)},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt.get('cpu_seconds', 0) for _, _, rt in out),
        'workers': len(SEEDS), 'torch_threads': 1, 'dtype': 'float32', 'python': sys.version,
        'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
        'cpu_count': os.cpu_count(), 'tasks': {str(s): rt for s, _, rt in out},
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
