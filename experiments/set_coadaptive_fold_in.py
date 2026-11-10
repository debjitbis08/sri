"""Co-adaptive fold-in v1 (contract: docs/set-coadaptive-fold-in-v1.md).

New entities v1's main condition (plain copies8 d = 384 std base, detached ninth copy, told all, frozen gates), with
the operator bank (B, alpha) and beta trained together with the new codes. Arms: ops-interleaved (queries uniform over
all 9 copies, 18,000 updates; main), ops-v1replay (v1's 1/9 replay, 2,250 / 9,000), all-interleaved (old codes train
too; reference). Evaluation is v1's on the moved system, plus change split, chain interference, gain and parameter
movement reads. v1's fold-in record is reused.

  EV_WORKERS=4 .venv/bin/python -m experiments.set_coadaptive_fold_in          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, short budgets)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import copy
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
from experiments import set_scaling as SS
from experiments import set_threshold_calibration as CAL
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP
from experiments import set_extensible_base as XB

CAL.NBATCH = 100                 # calibration is part of the base recipe: never the smoke run's 10 batches
ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-coadaptive-fold-in-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-coadaptive-fold-in-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
V1 = ROOT / 'runs' / 'set-new-entities-v1'
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
D, LOSS = 384, 'std'
RELS = NE.RELS
ARMS = ('ops-interleaved', 'ops-v1replay', 'all-interleaved')
SNAPS = {'ops-interleaved': (100, 400) if SMOKE else (2250, 18000),
         'ops-v1replay': (100, 200) if SMOKE else (2250, 9000),
         'all-interleaved': (100, 400) if SMOKE else (2250, 18000)}
VERDICT = {'ops-interleaved': SNAPS['ops-interleaved'][1], 'ops-v1replay': SNAPS['ops-v1replay'][0],
           'all-interleaved': SNAPS['all-interleaved'][1]}
QUERY_STREAM = 2099
CAP_SECONDS = 3 * 3600


# ---------------------------------------------------------------- fitting

def batch_interleaved(p, rng, copies):
    """Base training's distribution over the expanded world: copy uniform, relation uniform, set size 0-8."""
    rs, Ss = [], []
    for _ in range(NE.BATCH):
        c = copies[int(rng.integers(len(copies)))]
        r = p.rels[int(rng.integers(len(p.rels)))]
        size = int(rng.integers(0, NE.MAXSET + 1))
        Ss.append(SS.sample_set(rng, p.w.members(NE.DOM[RELS[r]], [c]), size, p.w.n))
        rs.append(r)
    return np.array(rs), np.stack(Ss)


def loss_fn(p, E, M, beta, rs, Ss):
    """set_scaling.loss_on (std) over the world's codes E with operators M and bias beta."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    St = torch.as_tensor(Ss, dtype=torch.float32)
    v0 = St @ E
    parts, tg = [], []
    for r in np.unique(rs):
        m = torch.as_tensor(rs == r)
        parts.append(v0[m] @ M[r].T)
        tg.append(St[m] @ p.Af[r])
    v, y = torch.cat(parts), (torch.cat(tg) > 0).float()
    bce = F.binary_cross_entropy_with_logits(v @ E.T + beta, y, reduction='none').sum() / (len(rs) * p.w.n)
    mp = ((v - (y @ E).detach()) ** 2).sum(1) / p.b.d
    return bce + mp.mean()


class State(nn.Module):
    def __init__(self, b, prob, X0, all_codes):
        super().__init__()
        self.X = nn.Parameter(X0.clone())
        self.B = nn.Parameter(b.m.B.detach().clone())
        self.alpha = nn.Parameter(b.m.alpha.detach().clone())
        self.beta = nn.Parameter(b.beta.detach().clone())
        self.old = torch.as_tensor(np.setdiff1d(np.arange(prob.w.n), prob.fitted_np))
        self.Eold = nn.Parameter(prob.E0[self.old].clone()) if all_codes else None
        self.prob = prob

    def M(self):
        return torch.einsum('rk,kij->rij', self.alpha, self.B)

    def E(self):
        E = self.prob.E0.index_put((self.prob.fitted,), self.X)
        if self.Eold is not None:
            E = E.index_put((self.old,), self.Eold)
        return E


def fit(st, arm, stream, snaps):
    p = st.prob
    opt = torch.optim.Adam(st.parameters(), lr=NE.LR)
    rng = np.random.default_rng(stream)
    copies = list(p.old_copies) + [p.new_copy]
    out, log, t0 = {}, [], time.perf_counter()
    for step in range(1, max(snaps) + 1):
        rs, Ss = NE.batch(p, rng) if arm == 'ops-v1replay' else batch_interleaved(p, rng, copies)
        loss = loss_fn(p, st.E(), st.M(), st.beta, rs, Ss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % max(1, max(snaps) // 50) == 0 or step in snaps:
            log.append([step, float(loss)])
        if step in snaps:
            out[step] = {k: v.detach().clone() for k, v in st.state_dict().items()}
    return out, log, time.perf_counter() - t0


# ---------------------------------------------------------------- the moved system

def moved(b, prob, sd):
    """A base object and problem carrying the fitted operators, beta and (old) codes."""
    b2 = copy.copy(b)
    b2.M = torch.einsum('rk,kij->rij', sd['alpha'], sd['B'])
    b2.alpha = sd['alpha']
    b2.beta = sd['beta']
    E0 = prob.E0.clone()
    if 'Eold' in sd:
        old = torch.as_tensor(np.setdiff1d(np.arange(prob.w.n), prob.fitted_np))
        E0[old] = sd['Eold']
    b2.E = E0[torch.as_tensor(prob.w.old_idx)]
    b2.nrm = (b2.E ** 2).sum(1)
    p2 = copy.copy(prob)
    p2.b, p2.E0 = b2, E0
    return b2, p2


def change_split(w, old_items, old_pre, post, unaff, newmask):
    out = {}
    for (ts, lab, S), (m0, p0), (m1, p1), u in zip(old_items, old_pre, post, unaff):
        kind = 'chain' if lab.startswith('chain/') else 'hop'
        diff = ((m0 != m1) | (p0 != p1).any(1)) & u
        o = out.setdefault(kind, {'unaffected': 0, 'changed': 0, 'changed_with_new': 0, 'changed_drift_only': 0})
        o['unaffected'] += int(u.sum())
        o['changed'] += int(diff.sum())
        has_new = (p1 & newmask[None, :]).any(1)
        o['changed_with_new'] += int((diff & has_new).sum())
        o['changed_drift_only'] += int((diff & ~has_new).sum())
    return out


def movement(b, sd):
    M0, M1 = b.M, torch.einsum('rk,kij->rij', sd['alpha'], sd['B'])
    out = {'M_relative_change': {r: float((M1[i] - M0[i]).norm() / M0[i].norm()) for i, r in enumerate(RELS)},
           'beta_change': float(sd['beta'] - b.beta)}
    return out


def evaluate(b, w, gates, prob, sd, groups, old, pre_sys, seed):
    oi, op, ot, ob = old
    b2, p2 = moved(b, prob, sd)
    X = sd['X']
    ev = NE.evaluate(b2, w, gates, X, p2, groups, oi, op, ot, ob)
    E = p2.E0.index_put((p2.fitted,), X).detach()
    sysm = NE.Sys(b2, E, np.ones(w.n, bool))
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    unaff = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(ot, ob)]
    post = NE.predict(XB.oracle_ex(b2, w, sysm), oi)
    mv = movement(b, sd)
    if 'Eold' in sd:
        old_ix = torch.as_tensor(np.setdiff1d(np.arange(w.n), prob.fitted_np))
        d0 = prob.E0[old_ix]
        mv['old_code_relative_change_median'] = float(((sd['Eold'] - d0).norm(dim=1) / d0.norm(dim=1)).median())
    ev['extra'] = {'change_split': change_split(w, oi, op['oracle'], post, unaff, newmask),
                   'interference': XB.interference(w, pre_sys, sysm, oi, unaff, newmask),
                   'gain': MP.margins(p2, X), 'movement': mv}
    return ev


# ---------------------------------------------------------------- jobs

def problem(b):
    w = NE.World((0,))
    prob = NE.new_world_problem(b, w, 8, 'all')
    present = np.zeros(w.n, bool)
    present[w.old_idx] = True
    pre_sys = NE.Sys(b, prob.E0, present)
    return w, prob, pre_sys, {'new': [8], 'cold': list(range(8))}


def save_state(key, step, sd):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(sd, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def fit_job(arm, seed, key):
    ph = {}
    t0 = time.perf_counter()
    b, gates, cks = NE.setup(D, LOSS, seed)
    w, prob, pre_sys, spec = problem(b)
    groups = NE.make_groups(w, spec)
    oi, op, ot, ob = NE.old_reference(b, w, pre_sys, gates)
    ph['setup'] = time.perf_counter() - t0
    X0 = NE.init_codes(prob, [NE.INIT_STREAM, seed] + NE.stream_of('detached', 'all', 'fold-in'))
    st = State(b, prob, X0, arm == 'all-interleaved')
    snaps = SNAPS[arm]
    states, log, tfit = fit(st, arm, [QUERY_STREAM, seed, ARMS.index(arm)], snaps)
    ph['fitting'] = tfit
    res = {'arm': arm, 'seed': seed, 'base_checkpoint': b.ck, 'gate_checkpoints': cks, 'log': log,
           'snapshots': {}, 'states': {}}
    t0 = time.perf_counter()
    for step, sd in sorted(states.items()):
        res['snapshots'][str(step)] = evaluate(b, w, gates, prob, sd, groups, (oi, op, ot, ob), pre_sys, seed)
        res['states'][str(step)] = save_state(key, step, sd)
    ph['evaluation'] = time.perf_counter() - t0
    if SMOKE:                                   # unmoved system on v1's initial codes reproduces v1's random-code read
        _, v1, _ = DUR.load(V1 / 'done' / f'{NE.key_of((D, LOSS, "detached", "all", "random-code", seed))}.json.gz')
        ck = v1['codes']['0']
        assert nc.sha256(ROOT / ck['file']) == ck['sha256']
        sd0 = {'X': torch.load(ROOT / ck['file'], weights_only=True), 'B': b.m.B.detach(),
               'alpha': b.m.alpha.detach(), 'beta': b.beta.detach()}
        e0 = evaluate(b, w, gates, prob, sd0, groups, (oi, op, ot, ob), pre_sys, seed)
        s1 = v1['snapshots']['0']
        keys = (('groups', 'new', 'placement', 'P1'), ('retention', 'oracle', 'changed_fraction'),
                ('retention', 'resp', 'changed_fraction'), ('groups', 'new', 'typing', 'resp', 'T'))
        get = lambda d, ks: d if not ks else get(d[ks[0]], ks[1:])
        res['smoke_reproduction'] = {'/'.join(k): json.dumps(DUR.roundtrip(get(e0, k)), sort_keys=True, default=float)
                                     == json.dumps(get(s1, k), sort_keys=True, default=float) for k in keys}
    upd = max(snaps)
    return res, {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd,
                 'trainable_parameters': int(sum(p.numel() for p in st.parameters())),
                 'calibration_seconds': b.cal_seconds}


def key_of(task):
    return f'{task[0]}-seed{task[1]}'


def job(task):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task)
    res, rt = fit_job(task[0], task[1], key)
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
                for ck in res.get('states', {}).values():
                    if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                        raise ValueError('state changed')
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

def summarize(results):
    out = {'fits': {}}
    for arm in ARMS:
        rs = [results.get(key_of((arm, s))) for s in SEEDS]
        if not all(rs):
            continue
        e = {}
        for step in rs[0]['snapshots']:
            sns = [r['snapshots'][step] for r in rs]
            per = [sn['criteria'] for sn in sns]
            g = lambda sn, rel: {k: sn['extra']['gain']['rel'][rel][k]
                                 for k in ('projection_gain_median', 'true_above_tau', 'single_f1')}
            e[step] = {'verdict_snapshot': int(step) == VERDICT[arm],
                       'outcome': NE.outcome(per) if len(SEEDS) >= 3 else None, 'criteria_per_seed': per,
                       'P1': [sn['groups']['new']['placement']['P1']['nonempty_f1'] for sn in sns],
                       'P2': [sn['groups']['new']['placement']['P2']['chain_f1'] for sn in sns],
                       'cold_P1': [sn['groups']['new']['placement']['P1']['cold_nonempty_f1'] for sn in sns],
                       'T': [sn['groups']['new']['typing']['resp']['T'] for sn in sns],
                       'R_oracle': [{k: sn['retention']['oracle'][k] for k in ('changed_fraction', 'delta')}
                                    for sn in sns],
                       'R_resp_changed': [sn['retention']['resp']['changed_fraction'] for sn in sns],
                       'change_split': [sn['extra']['change_split'] for sn in sns],
                       'gain_parent': [g(sn, 'parent/fwd') for sn in sns],
                       'gain_child': [g(sn, 'child/fwd') for sn in sns],
                       'movement': [sn['extra']['movement'] for sn in sns]}
        out['fits'][arm] = e
    out['smoke_reproduction'] = {s: (results.get(key_of((ARMS[0], s))) or {}).get('smoke_reproduction')
                                 for s in SEEDS}
    return out


def run_pool(tasks, workers):
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=2) as pool_:
        return pool_.map(Wrap(), tasks, chunksize=1)


def main():
    w, c = time.perf_counter(), time.process_time()
    workers = int(os.environ.get('EV_WORKERS', '4'))
    tasks = [(a, s) for a in ARMS for s in SEEDS]
    tasks.sort(key=lambda t: 0 if t[0] != 'ops-v1replay' else 1)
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
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_coadaptive_fold_in',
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
    print('smoke reproduction:', summary['smoke_reproduction'])
    for arm, e in summary['fits'].items():
        for st, v in e.items():
            print(arm, st, v['outcome'], 'P1', [round(x, 3) for x in v['P1']],
                  'R', [round(x['changed_fraction'], 4) for x in v['R_oracle']],
                  'coldP1', [round(x, 3) for x in v['cold_P1']])
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
