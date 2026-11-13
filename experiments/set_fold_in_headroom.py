"""Fold-in headroom and continuation control v1 (contract: docs/set-fold-in-headroom-v1.md).

Co-adaptive fold-in v1's interleaved arms, repeated (a) without the ninth copy (continuation: the same optimizer
restart on the 8 trained copies only) and (b) from two other copies8 bases: d = 512 at 16,000 updates (more dimensions)
and d = 384 at 128,000 updates (same dimensions, longer base training). A frozen-operator BCE fold-in at d = 512 is
added. Saved d = 384 states of co-adaptive v1 and new entities v1 are re-read with this study's evaluator.
Evaluation uses oracle types only (no gates exist for the new bases).

Bases:  d384 | d512 | d384-long
Arms:   ops-interleaved | all-interleaved | continue-ops | continue-all | bce-frozen | reread-*

  EV_WORKERS=4 .venv/bin/python -m experiments.set_fold_in_headroom          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, short budgets, reproduction and resume checks)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import io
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
from experiments import set_converse as SC
from experiments import set_types as ST
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP
from experiments import set_extensible_base as XB
from experiments import set_coadaptive_fold_in as CO          # sets the calibration batches to the base recipe's 100

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-fold-in-headroom-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-fold-in-headroom-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
CO_RUNS, V1_RUNS = ROOT / 'runs' / 'set-coadaptive-fold-in-v1', ROOT / 'runs' / 'set-new-entities-v1'
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
LOSS = 'std'
RELS = NE.RELS
BASES = {'d384': (384, 16000), 'd512': (512, 16000), 'd384-long': (384, 128000)}
INTRO, CONT = ('ops-interleaved', 'all-interleaved'), ('continue-ops', 'continue-all')
PAIR = {'ops-interleaved': 'continue-ops', 'all-interleaved': 'continue-all'}
REREAD = ('reread-ops-interleaved', 'reread-all-interleaved', 'reread-bce-frozen')
PLAN = {'d384': CONT + REREAD,
        'd512': INTRO + CONT + ('bce-frozen',),
        'd384-long': ('ops-interleaved', 'continue-ops')}
T_INTRO = (100, 360) if SMOKE else (2250, 18000)            # co-adaptive v1's snapshots
T_CONT = (100, 320, 360) if SMOKE else (2000, 2250, 16000, 18000)   # 8/9 of T_INTRO matches old-query exposure
T_BCE = (100, 200) if SMOKE else (2250, 9000)               # v1's verdict snapshot and an extended read
SNAPS = {'ops-interleaved': T_INTRO, 'all-interleaved': T_INTRO, 'continue-ops': T_CONT, 'continue-all': T_CONT,
         'bce-frozen': T_BCE}
V_INTRO, V_CONT, V_BCE = T_INTRO[1], T_CONT[-2], T_BCE[0]   # verdict snapshots
INTRO_STREAM = CO.QUERY_STREAM                              # 2099: introduction arms see co-adaptive v1's queries
CONT_STREAM = 2100
SAVE_EVERY = 50 if SMOKE else 2000                          # partial checkpoint interval (updates)
R_BAR = .01
CAP_SECONDS = 6 * 3600


# ---------------------------------------------------------------- bases

def load_base(tag, seed):
    """The copies8 shared-bank std base named by `tag`, calibrated by the base recipe (bias decoder)."""
    d, T = BASES[tag]
    SC.REC['std'] = f'runs/set-operators-scaling-v1/done/copies8-bank-std-d{{d}}-T{T}-seed{{s}}.json.gz'
    SC.DECODER[(d, 'std')] = 'bias'
    b = SC.Base(LOSS, d, seed)
    assert f'-d{d}-T{T}-seed{seed}' in b.ck['file'], b.ck
    return b


# ---------------------------------------------------------------- fitting

def loss_fn(p, E, M, beta, rs, Ss):
    """set_scaling.loss_on (std) over world codes E. As co-adaptive v1's loss_fn, with the operators unbound once so
    the gradient is written once (same values; checked against v1's stored loss log in the smoke run)."""
    order = np.argsort(rs, kind='stable')
    rs, Ss = rs[order], Ss[order]
    St = torch.as_tensor(Ss, dtype=torch.float32)
    v0 = St @ E
    Ms = M.unbind(0)
    parts, tg = [], []
    for r in np.unique(rs):
        m = torch.as_tensor(rs == r)
        parts.append(v0[m] @ Ms[r].T)
        tg.append(St[m] @ p.Af[r])
    v, y = torch.cat(parts), (torch.cat(tg) > 0).float()
    bce = F.binary_cross_entropy_with_logits(v @ E.T + beta, y, reduction='none').sum() / (len(rs) * p.w.n)
    mp = ((v - (y @ E).detach()) ** 2).sum(1) / p.b.d
    return bce + mp.mean()


class State(nn.Module):
    """Trainable parts of a fit: new codes X (introduction arms), the bank (B, alpha), beta, and old codes (all-*)."""

    def __init__(self, b, prob, X0, all_codes):
        super().__init__()
        self.X = nn.Parameter(X0.clone()) if X0 is not None else None
        self.B = nn.Parameter(b.m.B.detach().clone())
        self.alpha = nn.Parameter(b.m.alpha.detach().clone())
        self.beta = nn.Parameter(b.beta.detach().clone())
        self.old = torch.as_tensor(np.setdiff1d(np.arange(prob.w.n), prob.fitted_np))
        self.Eold = nn.Parameter(prob.E0[self.old].clone()) if all_codes else None
        self.prob = prob

    def M(self):
        return torch.einsum('rk,kij->rij', self.alpha, self.B)

    def E(self):
        E = self.prob.E0
        if self.X is not None:
            E = E.index_put((self.prob.fitted,), self.X)
        if self.Eold is not None:
            E = E.index_put((self.old,), self.Eold)
        return E


def save_partial(path, obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    DUR.atomic_write(path, buf.getvalue())


def fit(st, copies, stream, snaps, partial=None, stop_at=None):
    """Adam (lr 1e-3, fresh moments) on base training's query distribution over `copies`. Resumes from `partial`
    (model, optimizer moments, query stream state, snapshots) when it exists; the resumed fit is the same fit."""
    p = st.prob
    opt = torch.optim.Adam(st.parameters(), lr=NE.LR)
    rng = np.random.default_rng(stream)
    out, log, step0, spent = {}, [], 0, 0.
    if partial is not None and partial.exists():
        try:
            ck = torch.load(partial, weights_only=False)
            st.load_state_dict(ck['model'])
            opt.load_state_dict(ck['opt'])
            rng.bit_generator.state = ck['rng']
            out, log, step0, spent = ck['out'], ck['log'], ck['step'], ck['seconds']
        except (OSError, EOFError, RuntimeError, KeyError):
            pass
    t0 = time.perf_counter()
    last = max(snaps) if stop_at is None else stop_at
    for step in range(step0 + 1, last + 1):
        rs, Ss = CO.batch_interleaved(p, rng, copies)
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
        if partial is not None and step % SAVE_EVERY == 0 and step < max(snaps):
            save_partial(partial, {'model': st.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state,
                                   'out': out, 'log': log, 'step': step,
                                   'seconds': spent + time.perf_counter() - t0})
    return out, log, spent + time.perf_counter() - t0


def full_state(b, sd):
    """A saved state with every key co-adaptive v1's `moved` reads (frozen parts from the base)."""
    out = {'B': b.m.B.detach(), 'alpha': b.m.alpha.detach(), 'beta': b.beta.detach(),
           'X': torch.zeros(0, b.d)}
    out.update(sd)
    return out


# ---------------------------------------------------------------- evaluation (oracle types)

def cold_read(st):
    pc = ST.pool(st, NE.hk(NE.STRUCT, NE.IN))
    return {'nonempty_f1': pc['nonempty_f1'], 'meaningful_empty': pc['meaningful_empty_correctness'],
            'chain_f1': NE.chain_f1(st, NE.no_likes)}


def evaluate(b, w, prob, sd, groups, old, pre_sys, has_new):
    """Reads on the system after a fit, in the 9-copy world. Without a new copy its entities stay absent, so the old
    suite, the unaffected-query mask and the trained-copy suite are the same objects in every arm."""
    oi, op, ot, ob = old
    sd = full_state(b, sd)
    b2, p2 = CO.moved(b, prob, sd)
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    if has_new:
        E, present = p2.E0.index_put((p2.fitted,), sd['X']).detach(), np.ones(w.n, bool)
    else:
        E, present = p2.E0, ~newmask
    sysm = NE.Sys(b2, E, present)
    ex = XB.oracle_ex(b2, w, sysm)
    st = {g: NE.stats(groups[g][0], NE.predict(ex, groups[g][0]), groups[g][1])
          for g in (('new', 'cold') if has_new else ('cold',))}
    out = {'cold': cold_read(st['cold'])}
    post = NE.predict(ex, oi)
    out['retention'], unaff = NE.retention(oi, op, post, ot, ob, newmask)
    out['change_split'] = CO.change_split(w, oi, op, post, unaff, newmask)
    out['interference'] = XB.interference(w, pre_sys, sysm, oi, unaff, newmask)
    out['scores'] = XB.score_dists(w, sysm, list(range(8)), newmask)
    mv = CO.movement(b, sd)
    if 'Eold' in sd:
        d0 = prob.E0[torch.as_tensor(w.old_idx)]
        mv['old_code_relative_change_median'] = float(((sd['Eold'] - d0).norm(dim=1) / d0.norm(dim=1)).median())
    out['movement'] = mv
    crit = {'R': bool(out['retention']['pass'])}
    if has_new:
        pl = NE.placement(st['new'], st['cold'])
        out['placement'] = {k: pl[k] for k in ('P1', 'P2', 'per_relation')}
        out['gain'] = MP.margins(p2, sd['X'])
        crit.update(P1=pl['P1']['pass'], P2=pl['P2']['pass'])
    out['criteria'] = crit
    return out


def context(b):
    """The 9-copy world, the introduction problem, the pre-introduction system and suites (as co-adaptive v1)."""
    w, prob, pre_sys, spec = CO.problem(b)
    groups = NE.make_groups(w, spec)
    oi, op, ot, ob = NE.old_reference(b, w, pre_sys, {})
    return w, prob, pre_sys, groups, (oi, op['oracle'], ot, ob)


def base_read(b, w, pre_sys, old):
    oi, op, ot, _ = old
    c = NE.comps(ST.criteria(NE.stats(oi, op, ot)))
    return {'old_suite': c, 'scores': XB.score_dists(w, pre_sys, list(range(8)), np.zeros(w.n, bool)),
            'tau': b.tau.tolist(), 'beta': float(b.beta),
            'code_norm_median': float(b.E.norm(dim=1).median())}


# ---------------------------------------------------------------- jobs

def save_state(key, step, sd):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(sd, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def continuation_problem(b):
    """Base training's own world (8 copies, n = 688): nothing fitted, so the loss is the base loss."""
    w8 = NE.World()
    assert (w8.old_idx == np.arange(w8.n)).all()
    return NE.Problem(b, w8, b.E.clone(), np.zeros(0, int), None, range(8), 'all')


def stored(arm, seed):
    """Saved d384 states and stored reads of the earlier studies, by snapshot."""
    if arm == 'reread-bce-frozen':
        _, res, _ = DUR.load(V1_RUNS / 'done' / f'{NE.key_of((384, LOSS, "detached", "all", "fold-in-bce", seed))}.json.gz')
        files = res['codes']
        ref = {s: {'changed_fraction': sn['retention']['oracle']['changed_fraction'],
                   'P1': sn['groups']['new']['placement']['P1']['nonempty_f1'],
                   'P2': sn['groups']['new']['placement']['P2']['chain_f1']} for s, sn in res['snapshots'].items()}
    else:
        _, res, _ = DUR.load(CO_RUNS / 'done' / f'{arm[len("reread-"):]}-seed{seed}.json.gz')
        files = res['states']
        ref = {s: {'changed_fraction': sn['retention']['oracle']['changed_fraction'],
                   'P1': sn['groups']['new']['placement']['P1']['nonempty_f1'],
                   'P2': sn['groups']['new']['placement']['P2']['chain_f1'],
                   'hop_changed': sn['extra']['change_split']['hop']['changed']} for s, sn in res['snapshots'].items()}
    sds = {}
    for s, ck in files.items():
        assert nc.sha256(ROOT / ck['file']) == ck['sha256'], ck
        x = torch.load(ROOT / ck['file'], weights_only=True)
        sds[s] = x if isinstance(x, dict) else {'X': x}
    return sds, ref, files, res.get('log')


def fit_job(base, arm, seed, key):
    ph = {}
    t0 = time.perf_counter()
    b = load_base(base, seed)
    w, prob, pre_sys, groups, old = context(b)
    ph['setup'] = time.perf_counter() - t0
    res = {'base': base, 'arm': arm, 'seed': seed, 'd': b.d, 'base_checkpoint': b.ck, 'snapshots': {}, 'states': {},
           'base_read': base_read(b, w, pre_sys, old)}
    has_new = arm not in CONT
    upd, params, tfit = 0, 0, 0.
    if arm in REREAD:
        states, ref, files, log = stored(arm, seed)
        res['source_states'] = files
    elif arm == 'bce-frozen':
        states, log, tfit = NE.fold_in(prob, [seed] + NE.stream_of('detached', 'all', 'fold-in-bce'), SNAPS[arm],
                                       LOSS, False)
        states = {s: {'X': X} for s, X in states.items()}
        upd, params = max(SNAPS[arm]), int(len(prob.fitted_np) * b.d)
    else:
        if arm in INTRO:
            X0 = NE.init_codes(prob, [NE.INIT_STREAM, seed] + NE.stream_of('detached', 'all', 'fold-in'))
            st = State(b, prob, X0, arm == 'all-interleaved')
            copies, stream = list(range(9)), [INTRO_STREAM, seed, CO.ARMS.index(arm)]
        else:
            st = State(b, continuation_problem(b), None, arm == 'continue-all')
            copies, stream = list(range(8)), [CONT_STREAM, seed, CONT.index(arm)]
        partial = RUNS / 'partial' / f'{key}.pt'
        states, log, tfit = fit(st, copies, stream, SNAPS[arm], partial)
        upd, params = max(SNAPS[arm]), int(sum(p.numel() for p in st.parameters()))
    ph['fitting'] = tfit
    res['log'] = log
    t0 = time.perf_counter()
    for step, sd in sorted(states.items(), key=lambda kv: int(kv[0])):
        res['snapshots'][str(step)] = evaluate(b, w, prob, sd, groups, old, pre_sys, has_new)
        if arm not in REREAD:
            res['states'][str(step)] = save_state(key, step, sd)
    ph['evaluation'] = time.perf_counter() - t0
    if arm in REREAD:                       # this evaluator on the saved states reproduces the stored oracle reads
        rep = {}
        for s, r in ref.items():
            sn = res['snapshots'][s]
            got = {'changed_fraction': sn['retention']['changed_fraction'],
                   'P1': sn['placement']['P1']['nonempty_f1'], 'P2': sn['placement']['P2']['chain_f1'],
                   'hop_changed': sn['change_split']['hop']['changed']}
            rep[s] = {k: bool(DUR.roundtrip(got[k]) == v) for k, v in r.items()}
        res['reproduction'] = rep
    if SMOKE and arm == 'continue-ops':     # the unmoved base changes no answer
        e0 = evaluate(b, w, prob, {}, groups, old, pre_sys, False)
        res['smoke_unmoved_changed'] = e0['retention']['changed_fraction']
    if SMOKE and base == 'd384' and arm == 'continue-ops':
        res['smoke_checks'] = smoke_checks(b, prob, seed)
    rt = {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd if upd else None,
          'trainable_parameters': params, 'calibration_seconds': b.cal_seconds, 'batch': NE.BATCH,
          'snapshots_evaluated': len(states),
          'old_suite_queries': int(sum(len(S) for _, _, S in old[0]))}
    return res, rt


def smoke_checks(b, prob, seed):
    """(1) This runner's introduction fit reproduces co-adaptive v1's stored loss at its first logged step (360).
    (2) A fit cut at a partial checkpoint and resumed equals the uncut fit."""
    out = {}
    _, v1, _ = DUR.load(CO_RUNS / 'done' / f'ops-interleaved-seed{seed}.json.gz')
    X0 = NE.init_codes(prob, [NE.INIT_STREAM, seed] + NE.stream_of('detached', 'all', 'fold-in'))
    stream = [INTRO_STREAM, seed, 0]
    _, log, _ = fit(State(b, prob, X0, False), list(range(9)), stream, (360,))
    mine, ref = dict(map(tuple, log))[360], dict(map(tuple, v1['log']))[360]
    out['loss_at_360'] = {'this_runner': mine, 'coadaptive_v1': ref, 'equal': bool(mine == ref)}
    a, _, _ = fit(State(b, prob, X0, True), list(range(9)), stream, (120,))
    part = RUNS / 'partial' / f'resume-check-seed{seed}.pt'
    part.unlink(missing_ok=True)
    fit(State(b, prob, X0, True), list(range(9)), stream, (120,), part, stop_at=70)
    c, _, _ = fit(State(b, prob, X0, True), list(range(9)), stream, (120,), part)
    out['resume_equal'] = bool(all(torch.equal(a[120][k], c[120][k]) for k in a[120]))
    part.unlink(missing_ok=True)
    return out


def key_of(task):
    return f'{task[0]}-{task[1]}-seed{task[2]}'


def job(task):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task)
    res, rt = fit_job(*task, key)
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
        (RUNS / 'partial' / f'{k}.pt').unlink(missing_ok=True)
        return o[0], o[1], o[2]


DEADLINE = time.time() + CAP_SECONDS


# ---------------------------------------------------------------- summary

def source(base, arm):
    """Where an arm's reads come from: d384 introduction arms are the re-read saved states."""
    if base == 'd384' and (arm in INTRO or arm == 'bce-frozen'):
        return f'reread-{arm}'
    return arm


def level(per):
    """Joint over the same seeds (>= 3 of 4), oracle types: P1, then P1 and R."""
    n = lambda keys: sum(all(c[k] for k in keys) for c in per)
    need = 3 if len(per) >= 4 else len(per)
    if n(['P1']) < need:
        return 'not placed'
    if n(['P1', 'R']) < need:
        return 'placed, with interference'
    return 'placed and held'


def summarize(results):
    out = {'fits': {}, 'base_read': {}, 'reproduction': {}}
    get = lambda base, arm, s: results.get(key_of((base, source(base, arm), s)))
    arms_of = {b_: tuple(dict.fromkeys(a[len('reread-'):] if a.startswith('reread-') else a for a in PLAN[b_]))
               for b_ in BASES}
    for base in BASES:
        e = {}
        for arm in arms_of[base]:
            rs = [get(base, arm, s) for s in SEEDS]
            if not all(rs):
                continue
            a = {}
            for step in rs[0]['snapshots']:
                sns = [r['snapshots'][step] for r in rs]
                v = {'R_changed': [sn['retention']['changed_fraction'] for sn in sns],
                     'R_pass': [sn['retention']['pass'] for sn in sns],
                     'R_delta_max_abs': [max(abs(x) for x in sn['retention']['delta'].values() if x is not None)
                                         for sn in sns],
                     'change_split': [sn['change_split'] for sn in sns],
                     'cold_P1': [sn['cold']['nonempty_f1'] for sn in sns],
                     'cold_chain': [sn['cold']['chain_f1'] for sn in sns],
                     'M_change_max': [max(sn['movement']['M_relative_change'].values()) for sn in sns],
                     'beta_change': [sn['movement']['beta_change'] for sn in sns],
                     'old_code_change': [sn['movement'].get('old_code_relative_change_median') for sn in sns],
                     'scores_true_above_tau': [sn['scores']['true']['above_tau'] for sn in sns],
                     'criteria_per_seed': [sn['criteria'] for sn in sns]}
                if 'placement' in sns[0]:
                    v.update(P1=[sn['placement']['P1']['nonempty_f1'] for sn in sns],
                             P2=[sn['placement']['P2']['chain_f1'] for sn in sns],
                             gain_parent=[sn['gain']['rel']['parent/fwd']['projection_gain_median'] for sn in sns],
                             gain_child=[sn['gain']['rel']['child/fwd']['projection_gain_median'] for sn in sns],
                             level=level([sn['criteria'] for sn in sns]))
                a[step] = v
            e[arm] = a
            if rs[0].get('reproduction') is not None:
                out['reproduction'][f'{base}/{arm}'] = {s: r['reproduction'] for s, r in zip(SEEDS, rs)}
        out['fits'][base] = e
        br = [next((results[k]['base_read'] for k in results if k.startswith(f'{base}-') and k.endswith(f'seed{s}')),
                   None) for s in SEEDS]
        out['base_read'][base] = br
    out['readings'] = readings(out['fits'])
    out['smoke'] = {k: {x: r[x] for x in ('smoke_checks', 'smoke_unmoved_changed') if x in r}
                    for k, r in results.items() if 'smoke_checks' in r or 'smoke_unmoved_changed' in r}
    return out


def readings(fits):
    """The contract's readings, from verdict snapshots. Missing arms give None."""
    R = lambda base, arm, step: (fits.get(base, {}).get(arm, {}).get(str(step)) or {}).get('R_changed')
    need = 3 if len(SEEDS) >= 4 else len(SEEDS)
    out = {'pairs': {}}
    for base in BASES:
        for intro, cont in PAIR.items():
            I, C = R(base, intro, V_INTRO), R(base, cont, V_CONT)
            if I is None or C is None:
                continue
            out['pairs'][f'{base}/{intro}'] = {
                'introduction': I, 'continuation': C, 'cost': [i - c for i, c in zip(I, C)],
                'continuation_share': [c / i if i > 0 else None for i, c in zip(I, C)],
                'continuation_over_bar_seeds': int(sum(c > R_BAR for c in C))}
    p = out['pairs'].get('d384/ops-interleaved')
    if p:
        sh = [x for x in p['continuation_share'] if x is not None]
        out['A_source_at_d384'] = ('restart' if sum(x >= .5 for x in sh) >= need else
                                   'introduction' if sum(x <= .25 for x in sh) >= need else 'mixed')
    lv = {b_: (fits.get(b_, {}).get('ops-interleaved', {}).get(str(V_INTRO)) or {}).get('level') for b_ in BASES}
    out['B_level'] = lv
    if lv['d512'] and lv['d384-long']:
        h5, hl = lv['d512'] == 'placed and held', lv['d384-long'] == 'placed and held'
        out['B_headroom'] = ('dimension' if h5 and not hl else 'convergence suffices' if h5 and hl else
                             'convergence, not dimension' if hl else 'neither')
    out['frozen_level'] = {b_: (fits.get(b_, {}).get('bce-frozen', {}).get(str(V_BCE)) or {}).get('level')
                           for b_ in ('d384', 'd512')}
    return out


def run_pool(tasks, workers):
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=1) as pool_:
        return pool_.map(Wrap(), tasks, chunksize=1)


def cost_of(task):
    base, arm, _ = task
    if arm in REREAD or arm == 'bce-frozen':
        return 0
    return BASES[base][0] ** 2 * max(SNAPS[arm])


def main():
    w, c = time.perf_counter(), time.process_time()
    workers = int(os.environ.get('EV_WORKERS', '4'))
    tasks = [(b_, a, s) for b_ in BASES for a in PLAN[b_] for s in SEEDS]
    tasks.sort(key=cost_of, reverse=True)                      # long fits first
    out = run_pool(tasks, workers)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True, default=float)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + '\n')
    cpu_model = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None)
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + f'EV_WORKERS={workers} .venv/bin/python -m '
                                                      'experiments.set_fold_in_headroom',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in (
            'experiments/set_coadaptive_fold_in.py', 'experiments/set_new_entities.py',
            'experiments/set_new_entities_mapping_posthoc.py', 'experiments/set_extensible_base.py',
            'experiments/set_types.py', 'experiments/set_converse.py', 'experiments/set_scaling.py')},
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'seed_policy': 'base seeds 450-453; streams [2099, seed, arm] (introduction, as co-adaptive v1), '
                       '[2100, seed, arm] (continuation), v1 streams for bce-frozen',
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt.get('cpu_seconds', 0) for rt in runtimes.values()),
        'worker_cpu_note': 'sums the tasks run in this invocation and the recorded times of resumed tasks; a fit '
                           'resumed from a partial checkpoint counts only its last segment in cpu_seconds '
                           '(phases_wall_seconds.fitting covers the whole fit)',
        'workers': workers, 'torch_threads': 1, 'blas_threads': 1, 'dtype': 'float32', 'device': 'cpu',
        'cpu_model': cpu_model, 'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'fits': int(sum(1 for t in tasks if cost_of(t) > 0 or t[1] == 'bce-frozen')),
        'optimizer_updates': int(sum(rt.get('updates', 0) for rt in runtimes.values())),
        'selection': 'none', 'tasks': runtimes,
        'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'children_peak_rss_kib_max': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        'rss_convention': 'ru_maxrss, KiB on Linux; per process, not whole-job',
    }
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    print('reproduction:', json.dumps(summary['reproduction'], sort_keys=True))
    print('smoke:', json.dumps(summary['smoke'], sort_keys=True))
    for base, e in summary['fits'].items():
        for arm, a in e.items():
            for st, v in a.items():
                print(base, arm, st, v.get('level', ''), 'R', [round(x, 4) for x in v['R_changed']],
                      'P1', [round(x, 3) for x in v.get('P1', [])], 'coldP1', [round(x, 3) for x in v['cold_P1']])
    print('readings:', json.dumps(summary['readings'], sort_keys=True, default=float))
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
