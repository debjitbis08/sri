"""Training the core for extension: partial code resets v1 (contract: docs/set-extensible-base-v1.md).

copies8 bases (bank, d = 384, std loss, window sampling, 16,000 updates) trained with periodic re-initialization of
part of the entity code table (operators and beta keep training; last reset after update 8,000), then new entities
v1's detached fold-in unchanged, read with an oracle-only evaluator (P1, P2, R_oracle) plus base-cost, score,
type-profile, distinctness, old-chain interference and gradient-cosine reads. `plain` is the existing checkpoints;
its v1 fold-in codes are re-read, not refitted.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_extensible_base          (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450; forget-copy-1000 at 1,000 updates, resets every 200 up to 600)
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
from experiments import set_scaling as SS
from experiments import set_converse as SC
from experiments import set_norm_decoder as ND
from experiments import set_threshold_calibration as CAL
from experiments import set_types as ST
from experiments import set_new_entities as NE
from experiments import set_new_entities_mapping_posthoc as MP

ROOT, nc = SS.ROOT, SS.nc
CAL.NBATCH = 100                 # calibration is part of the base recipe: never the smoke run's 10 batches
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-extensible-base-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-extensible-base-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
V1 = ROOT / 'runs' / 'set-new-entities-v1'
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
D, LOSS = 384, 'std'
RELS, DOM, RNG_, CLASSES, STRUCT = NE.RELS, NE.DOM, NE.RNG_, NE.CLASSES, NE.STRUCT
T_BASE = 1000 if SMOKE else 16000
LAST_RESET = 600 if SMOKE else 8000
BASES = ('plain', 'forget-copy-1000', 'forget-copy-500', 'forget-random-1000')
FORGET = ('forget-copy-1000',) if SMOKE else BASES[1:]
K = {'forget-copy-1000': 1000, 'forget-copy-500': 500, 'forget-random-1000': 1000}
if SMOKE:
    K = {k: 200 for k in K}
ARMS = NE.ARMS                                            # fold-in, fold-in-bce, refit-copy7, random-code
RESET_STREAM, SUBSET_STREAM = 2100, 2101
LOG_EVERY = 50
QS = [0, .01, .1, .5, .9, .99, 1]
CAP_SECONDS = 3 * 3600


# ---------------------------------------------------------------- base training with resets

def reset_rows(kind, seed, i, fx):
    if kind.startswith('forget-copy'):
        c = i % 8
        return np.concatenate([fx.members(cl)[SS.SIZES1[k] * c:SS.SIZES1[k] * (c + 1)]
                               for k, cl in enumerate(CLASSES)])
    rng = np.random.default_rng([SUBSET_STREAM, seed, i])
    return np.concatenate([np.sort(rng.choice(fx.members(cl), len(fx.members(cl)) // 8, replace=False))
                           for cl in CLASSES])


def train_base(kind, seed, steps):
    """set_scaling.fit's loop (same model, batch stream, loss, optimizer) with the reset schedule of `kind`."""
    fx = SS.get_fixture('copies8')
    model = SS.Model('bank', D, seed, fx)
    opt = torch.optim.Adam(model.parameters(), lr=SS.LR)
    rng = np.random.default_rng([seed, SS.SO.FORMATS.index('set-map')])
    n = fx.n
    inp, tgt = np.zeros(n, np.int64), np.zeros(n, np.int64)           # participation since the entity's last reset
    last = np.zeros(n, np.int64)
    log, resets = [], []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        rs, Ss = SS.batch(fx, rng)
        loss, Y = SS.loss_on(model, fx, rs, Ss, LOSS)
        inp += Ss.sum(0)
        tgt += Y.sum(0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % LOG_EVERY == 0 or step == steps:
            log.append([step, float(loss)])
        if kind != 'plain' and step % K[kind] == 0 and step <= LAST_RESET:
            i = step // K[kind] - 1
            rows = reset_rows(kind, seed, i, fx)
            g = np.random.default_rng([RESET_STREAM, seed, BASES.index(kind), i])
            new = torch.tensor(g.standard_normal((len(rows), D)) / D ** .5, dtype=torch.float32)
            ri = torch.as_tensor(rows)
            with torch.no_grad():
                model.E[ri] = new
                st = opt.state[model.E]
                st['exp_avg'][ri] = 0.
                st['exp_avg_sq'][ri] = 0.
            inp[rows], tgt[rows], last[rows] = 0, 0, step
            resets.append({'i': i, 'after_step': step, 'rows': int(len(rows)),
                           'copy': i % 8 if kind.startswith('forget-copy') else None})
    tfit = time.perf_counter() - t0
    return model, {'log': log, 'resets': resets, 'input_since_reset': inp, 'target_since_reset': tgt,
                   'last_reset_step': last}, tfit


def exposure_summary(fx, tr):
    """Median participation since last reset per copy and class (entities of copy c of class cl)."""
    out = {}
    for k, cl in enumerate(CLASSES):
        mem = fx.members(cl)
        for c in range(8):
            e = mem[SS.SIZES1[k] * c:SS.SIZES1[k] * (c + 1)]
            out[f'{cl}/copy{c}'] = {'input_median': float(np.median(tr['input_since_reset'][e])),
                                    'target_median': float(np.median(tr['target_since_reset'][e])),
                                    'last_reset_step_max': int(tr['last_reset_step'][e].max()),
                                    'last_reset_step_min': int(tr['last_reset_step'][e].min())}
    return out


def base_file(kind, seed):
    return RUNS / 'bases' / f'{kind}-seed{seed}.pt'


def base_job(kind, seed):
    steps = 16000 if kind == 'plain' else T_BASE            # the reproduction check always runs the full recipe
    model, tr, tfit = train_base(kind, seed, steps)
    f = base_file(kind, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f)
    DUR.fsync_path(f)
    fx = SS.get_fixture('copies8')
    res = {'kind': kind, 'seed': seed, 'log': tr['log'], 'resets': tr['resets'],
           'exposure_since_reset': exposure_summary(fx, tr),
           'checkpoint': {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}}
    if kind == 'plain':                                     # reproduction check against the saved checkpoint
        _, rec, _ = DUR.load(ROOT / SC.REC['std'].format(d=D, s=seed))
        assert nc.sha256(ROOT / rec['checkpoint']['file']) == rec['checkpoint']['sha256']
        ref = torch.load(ROOT / rec['checkpoint']['file'], weights_only=True)
        res['reference_checkpoint'] = rec['checkpoint']
        sd = model.state_dict()
        res['reproduction'] = {k: bool(torch.equal(sd[k], ref[k])) for k in ref}
        res['reproduction_pass'] = all(res['reproduction'].values()) and set(sd) == set(ref)
    return res, {'phases_wall_seconds': {'training': tfit}, 'updates': steps,
                 'ms_per_update': 1000 * tfit / steps, 'resets': len(tr['resets'])}


# ---------------------------------------------------------------- frozen base objects

class FBase(SC.Base):
    """set_converse.Base over a given trained model (the same fields and calibration)."""

    def __init__(self, m, seed, ck):
        self.ck = ck
        self.fx = fx = SS.get_fixture('copies8')
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m, self.d, self.n, self.seed = m, D, fx.n, seed
        self.decoder = SC.DECODER[(D, LOSS)]
        self.E, self.beta = m.E.detach(), m.beta.detach()
        self.M = m.ops().detach()
        self.alpha = m.alpha.detach()
        self.nrm = (self.E ** 2).sum(1)
        evw = SS.eval_sets(fx, 'windowed')
        keys = {(r, S.tobytes()) for r in RELS for st in SS.STRATA for S in evw[(r,)][st]}
        ND.NRM = self.nrm
        t0 = time.perf_counter()
        cal = ND.calibrate(fx, m, seed, keys, self.decoder)
        self.cal_seconds = time.perf_counter() - t0
        self.cal = {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries']}
        self.tau = torch.tensor([cal['tau_per_relation'].get(r, ND.TIE[self.decoder]) for r in RELS],
                                dtype=torch.float32)
        self.type_mask = {r: self.mask(fx.members(DOM[r])) for r in RELS}
        self.odom_mask = {r: fx.A[r].any(1) for r in RELS}
        self._union, self._pdom, self.tau_conv = {}, {}, None


def get_base(kind, seed):
    if kind == 'plain':
        return SC.Base(LOSS, D, seed)
    _, res, _ = DUR.load(RUNS / 'done' / f'{key_of(("base", kind, seed))}.json.gz')
    ck = res['checkpoint']
    assert nc.sha256(ROOT / ck['file']) == ck['sha256'], ck
    fx = SS.get_fixture('copies8')
    m = SS.Model('bank', D, seed, fx)
    m.load_state_dict(torch.load(ROOT / ck['file'], weights_only=True))
    return FBase(m, seed, ck)


# ---------------------------------------------------------------- reads

def oracle_ex(b, w, sysm):
    return NE.executors(b, w, sysm, {})['oracle']


def trace(ex, toks, S):
    """set_types.run with every hop's input and output set kept."""
    ml = np.zeros(len(S), bool)
    cur, ins, outs = S, [], []
    for r, inv in toks:
        ins.append(cur)
        m, cur = ex.hop(r, inv, cur)
        ml |= m
        cur = cur & ~ml[:, None]
        outs.append(cur)
    return ml, ins, outs


def hop_scores(sysm, r, inv, S):
    with torch.no_grad():
        v = sysm.tr_v(S, r) if inv else sysm.code(S) @ sysm.M[RELS.index(r)].T
        return (sysm.score(v) - sysm.tau[RELS.index(r)]).numpy()


def quant(x):
    x = np.asarray(x, float)
    return None if not len(x) else {'q': np.quantile(x, QS).round(4).tolist(), 'n': int(len(x)),
                                    'above_tau': float((x > 0).mean())}


def interference(w, sysm_pre, sysm_post, old_items, unaff, newmask):
    """Unaffected old queries: first divergent hop and new entities in it (changed chains); along every unaffected
    old query, the highest in-type new-entity score minus tau at each hop of the post-introduction run."""
    ex0, ex1 = oracle_ex(sysm_pre.b, w, sysm_pre), oracle_ex(sysm_post.b, w, sysm_post)
    margins = {}
    changed = {'hop': {'queries': 0, 'changed': 0}, 'chain': {'queries': 0, 'changed': 0, 'first_divergent_hop': {},
                                                             'divergent_set_has_new': 0}}
    for (ts, lab, S), u in zip(old_items, unaff):
        if not u.any():
            continue
        S = S[u]
        kind = 'chain' if lab.startswith('chain/') else 'hop'
        m0, _, o0 = trace(ex0, ts, S)
        m1, i1, o1 = trace(ex1, ts, S)
        diff = (m0 != m1) | (o0[-1] != o1[-1]).any(1)
        changed[kind]['queries'] += int(len(S))
        changed[kind]['changed'] += int(diff.sum())
        if kind == 'chain' and diff.any():
            for q in np.flatnonzero(diff):
                h = next((j for j in range(len(ts)) if (o0[j][q] != o1[j][q]).any()), None)
                key = 'meaningless_only' if h is None else str(h)
                fd = changed['chain']['first_divergent_hop']
                fd[key] = fd.get(key, 0) + 1
                if h is not None and (o1[h][q] & newmask).any():
                    changed['chain']['divergent_set_has_new'] += 1
        for j, (r, inv) in enumerate(ts):
            live = i1[j].any(1)
            if not live.any():
                continue
            tmask = w.mask[ST.tgt_class(r, inv)] & newmask
            if not tmask.any():
                continue
            s = hop_scores(sysm_post, r, inv, i1[j][live])[:, tmask].max(1)
            margins.setdefault(f'{kind}/hop{j}', []).append(s)
    return {'changed': changed, 'new_margin': {k: quant(np.concatenate(v)) for k, v in margins.items()}}


def score_dists(w, sysm, copies, newmask):
    """Single starts, structural relations, both directions: score minus tau for true pairs and for false in-type
    candidates, old and new apart."""
    acc = {'true': [], 'false_old': [], 'false_new': []}
    for r in STRUCT:
        for inv in (False, True):
            mem = w.members(ST.src_class(r, inv), copies)
            if not len(mem):
                continue
            S = w.onehot(mem)
            s = hop_scores(sysm, r, inv, S)
            y = ST.truth_hop(w, r, inv, S)
            t = w.mask[ST.tgt_class(r, inv)][None, :] & sysm.present[None, :]
            acc['true'].append(s[y])
            acc['false_old'].append(s[~y & t & ~newmask[None, :]])
            acc['false_new'].append(s[~y & t & newmask[None, :]])
    return {k: quant(np.concatenate(v)) for k, v in acc.items()}


def z_read(b, w, E, fitted, ref):
    """Response profile standardized with this base's statistics over `ref` (trained codes, fitted excluded);
    deviation of fitted codes from their class in within-class SD; nearest-class-centroid accuracy."""
    ph = NE.phi(b, E)
    mu, sd = ph[ref].mean(0), ph[ref].std(0) + 1e-9
    z = (ph - mu) / sd
    cent = {c: z[ref[w.cls[ref] == c]].mean(0) for c in CLASSES}
    names = list(cent)
    C = torch.stack([cent[c] for c in names])
    pred = np.array(names)[torch.cdist(z[fitted], C).argmin(1).numpy()]
    true = w.cls[fitted]
    out = {'centroid_accuracy': float((pred == true).mean()), 'per_class': {}}
    for c in CLASSES:
        f = fitted[true == c]
        if not len(f):
            continue
        o = ref[w.cls[ref] == c]
        wsd = z[o].std(0) + 1e-9
        dlt = ((z[f].mean(0) - z[o].mean(0)) / wsd).numpy()
        out['per_class'][c] = {'centroid_accuracy': float((pred[true == c] == c).mean()),
                               'mean_difference_within_sd': dlt.round(4).tolist(),
                               'max_abs_difference_within_sd': float(np.abs(dlt).max())}
    return out


def distinct(w, E, fitted):
    """Norm against the class median of the other codes; cosine to the nearest other code, new or old."""
    En = E / E.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos = En[fitted] @ En.T
    cos[torch.arange(len(fitted)), torch.as_tensor(fitted)] = -2.
    nrm = E.norm(dim=1)
    others = np.setdiff1d(np.arange(w.n), fitted)
    ratio = np.array([float(nrm[e]) / float(nrm[others[w.cls[others] == w.cls[e]]].median()) for e in fitted])
    return {'norm_ratio_to_class_median': quant(ratio), 'nearest_other_cos': quant(cos.max(1).values.numpy())}


def grad_cos(p, X, seed, case):
    f = MP.field(p, X, MP.fixed_sample(p, seed, case))
    return {'cos_bce_map': f['semi_gradient']['cos_bce_map'], 'rms_per_entity': f['semi_gradient']['rms_per_entity'],
            'weighted_total': f['weighted_total']}


def evaluate(b, w, X, prob, groups, old, ref, seed, case):
    old_items, old_pre, old_tru, old_base, pre_sys = old
    E = prob.E0.index_put((prob.fitted,), X).detach()
    sysm = NE.Sys(b, E, np.ones(w.n, bool))
    ex = oracle_ex(b, w, sysm)
    gst = {g: NE.stats(it, NE.predict(ex, it), tru) for g, (it, tru, _, _) in groups.items()}
    pl = NE.placement(gst['new'], gst['cold'])
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    post = NE.predict(ex, old_items)
    R, unaff = NE.retention(old_items, old_pre, post, old_tru, old_base, newmask)
    frozen = np.setdiff1d(np.arange(w.n), prob.fitted_np)
    return {'placement': pl, 'retention_oracle': R,
            'criteria': {'P1': pl['P1']['pass'], 'P2': pl['P2']['pass'], 'R_oracle': R['pass']},
            'ranking': {g: NE.ranking(sysm, w, groups[g][2]) for g in ('new', 'cold')},
            'aliasing': NE.aliasing(b, w, E, prob.fitted_np, frozen),
            'distinct': distinct(w, E, prob.fitted_np),
            'z': z_read(b, w, E, prob.fitted_np, ref),
            'scores': {g: score_dists(w, sysm, groups[g][2], newmask) for g in ('new', 'cold')},
            'interference': interference(w, pre_sys, sysm, old_items, unaff, newmask),
            'grad': grad_cos(prob, X, seed, case)}


def problem(b, arm):
    """v1's fit_job setup without gates: world, problem, pre-introduction system, group spec, reference entities."""
    if arm == 'refit-copy7':
        w = NE.World()
        E0 = b.E.clone()
        fitted = np.flatnonzero(w.copy == 7)
        E0[torch.as_tensor(fitted)] = 0.
        prob = NE.Problem(b, w, E0, fitted, 7, range(7), 'all')
        pre_sys = NE.Sys(b, b.E, np.ones(w.n, bool))
        spec = {'new': [7], 'cold': list(range(7))}
        ref = np.flatnonzero(w.copy != 7)
        case = 1
    else:
        w = NE.World((0,))
        prob = NE.new_world_problem(b, w, 8, 'all')
        present = np.zeros(w.n, bool)
        present[w.old_idx] = True
        pre_sys = NE.Sys(b, prob.E0, present)
        spec = {'new': [8], 'cold': list(range(8))}
        ref = w.old_idx
        case = 0
    groups = NE.make_groups(w, spec)
    items, pre, tru, base_tru = NE.old_reference(b, w, pre_sys, {})
    return w, prob, groups, (items, pre['oracle'], tru, base_tru, pre_sys), ref, case


def save_codes(key, step, X):
    RUNS.mkdir(parents=True, exist_ok=True)
    f = RUNS / f'{key}-T{step}.pt'
    torch.save(X, f)
    DUR.fsync_path(f)
    return {'file': str(f.relative_to(ROOT)), 'sha256': nc.sha256(f)}


def fit_job(kind, arm, seed, key):
    ph = {}
    t0 = time.perf_counter()
    b = get_base(kind, seed)
    w, prob, groups, old, ref, case = problem(b, arm)
    ph['setup'] = time.perf_counter() - t0
    res = {'base': kind, 'arm': arm, 'seed': seed, 'base_checkpoint': b.ck, 'snapshots': {}, 'codes': {}}
    if kind == 'plain':                                     # v1's saved codes, hash-checked; v1's stored values kept
        _, v1, _ = DUR.load(V1 / 'done' / f'{NE.key_of((D, LOSS, "detached", "all", arm, seed))}.json.gz')
        codes = {}
        for step, ck in v1['codes'].items():
            assert nc.sha256(ROOT / ck['file']) == ck['sha256'], ck
            codes[int(step)] = torch.load(ROOT / ck['file'], weights_only=True)
            res['codes'][step] = ck
        res['v1_stored'] = {step: {'P1': s['groups']['new']['placement']['P1'],
                                   'P2': s['groups']['new']['placement']['P2'],
                                   'R_oracle': s['retention']['oracle']} for step, s in v1['snapshots'].items()}
        res['log'], tfit, upd = v1['log'], 0., 0
    else:
        snaps = {'random-code': (0,), 'fold-in': (NE.T1, NE.T2)}.get(arm, (NE.T1,))
        codes, log, tfit = NE.fold_in(prob, [seed] + NE.stream_of('detached', 'all', arm), snaps, LOSS,
                                      arm != 'fold-in-bce')
        res['log'], upd = log, max(snaps)
        for step, X in codes.items():
            res['codes'][str(step)] = save_codes(key, step, X)
    ph['fitting'] = tfit
    t0 = time.perf_counter()
    for step, X in sorted(codes.items()):
        res['snapshots'][str(step)] = evaluate(b, w, X, prob, groups, old, ref, seed, case)
    ph['evaluation'] = time.perf_counter() - t0
    if kind == 'plain':
        res['verification'] = verify(res)
    return res, {'phases_wall_seconds': ph, 'updates': upd, 'ms_per_update': 1000 * tfit / upd if upd else None,
                 'calibration_seconds': b.cal_seconds}


def verify(res):
    """Oracle-only values against v1's stored oracle values (exact equality of the stored fields)."""
    out = {}
    for step, s in res['v1_stored'].items():
        mine = res['snapshots'][step]
        a = {'P1': mine['placement']['P1'], 'P2': mine['placement']['P2'], 'R_oracle': mine['retention_oracle']}
        out[step] = all(json.dumps(DUR.roundtrip(a[k]), sort_keys=True, default=float)
                        == json.dumps(DUR.roundtrip(s[k]), sort_keys=True, default=float) for k in a)
    return out


def fixed_job(kind, seed):
    """Base cost (pooled and per copy, oracle type, base world), beta and tau, scores on trained copies, and the
    gradient cosine at trained copy-7 codes."""
    t0 = time.perf_counter()
    b = get_base(kind, seed)
    w = NE.World()
    sysm = NE.Sys(b, b.E, np.ones(w.n, bool))
    ex = oracle_ex(b, w, sysm)
    spec = {'all': list(range(8))} | {f'copy{c}': [c] for c in range(8)}
    groups = NE.make_groups(w, spec)
    B = {}
    for g, (it, tru, _, _) in groups.items():
        st = NE.stats(it, NE.predict(ex, it), tru)
        B[g] = {'single_f1': ST.pool(st, NE.hk(STRUCT, NE.IN))['nonempty_f1'],
                'meaningful_empty': ST.pool(st, NE.hk(STRUCT, NE.IN))['meaningful_empty_correctness'],
                'chain_f1': NE.chain_f1(st, NE.no_likes)}
    _, prob, _, _, _, _ = problem(b, 'refit-copy7')
    X7 = b.E[torch.as_tensor(prob.fitted_np)].clone()
    out = {'base': kind, 'seed': seed, 'base_checkpoint': b.ck, 'B': B, 'beta': float(b.beta),
           'tau': dict(zip(RELS, b.tau.tolist())), 'scores_trained': score_dists(w, sysm, list(range(8)),
                                                                                 np.zeros(w.n, bool)),
           'grad_trained_copy7': grad_cos(prob, X7, seed, 1),
           'code_norm_median_by_class': {c: float(b.E[torch.as_tensor(np.flatnonzero(w.mask[c]))].norm(dim=1).median())
                                         for c in CLASSES}}
    return out, {'phases_wall_seconds': {'all': time.perf_counter() - t0}, 'calibration_seconds': b.cal_seconds}


# ---------------------------------------------------------------- tasks

def key_of(task):
    if task[0] == 'base':
        return f'base-{task[1]}-seed{task[2]}'
    if task[0] == 'fixed':
        return f'fixed-{task[1]}-seed{task[2]}'
    return f'fit-{task[1]}-{task[2]}-seed{task[3]}'


def job(task):
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    key = key_of(task)
    if task[0] == 'base':
        res, rt = base_job(*task[1:])
    elif task[0] == 'fixed':
        res, rt = fixed_job(*task[1:])
    else:
        res, rt = fit_job(*task[1:], key)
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
                cks = list(res.get('codes', {}).values()) + ([res['checkpoint']] if task[0] == 'base' else [])
                for ck in cks:
                    if nc.sha256(ROOT / ck['file']) != ck['sha256']:
                        raise ValueError('file changed')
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


def run_pool(tasks, workers):
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=4) as pool_:
        return pool_.map(Wrap(), tasks, chunksize=1)


# ---------------------------------------------------------------- summary

def b_pass(fx_k, fx_p):
    a, p = fx_k['B']['all'], fx_p['B']['all']
    return bool(a['single_f1'] >= .95 and a['chain_f1'] >= .90
                and a['single_f1'] >= p['single_f1'] - .02 and a['chain_f1'] >= p['chain_f1'] - .02)


def outcome(per, need):
    n = lambda ks: sum(all(p[k] for k in ks) for p in per)
    if n(['B']) < need:
        return 'base degraded'
    if n(['B', 'P1', 'P2', 'R_oracle']) >= need:
        return 'consolidation under this procedure'
    if n(['B', 'P1', 'P2']) >= need:
        return 'placed and composing, with interference'
    if n(['B', 'P1']) >= need:
        return 'placed singly'
    dl = float(np.mean([p['delta'] for p in per if p['delta'] is not None]))
    return 'easier, not placed' if dl >= .05 else 'harder' if dl <= -.05 else 'no gain'


def summarize(results):
    need = min(3, len(SEEDS))
    T1 = str(NE.T1)
    out = {'bases': {}, 'fits': {}, 'verification': {}, 'reproduction': None}
    for kind in ('plain',) + FORGET:
        out['bases'][kind] = {s: {k: v for k, v in (results.get(key_of(('fixed', kind, s))) or {}).items()
                                  if k in ('B', 'beta', 'tau', 'grad_trained_copy7', 'code_norm_median_by_class')}
                              for s in SEEDS}
        if kind != 'plain':
            for s in SEEDS:
                br = results.get(key_of(('base', kind, s)))
                if br:
                    out['bases'][kind][s]['exposure_since_reset'] = br['exposure_since_reset']
    rp = results.get(key_of(('base', 'plain', 450)))
    out['reproduction'] = None if rp is None else rp.get('reproduction_pass')
    for arm in ARMS:
        plain = {s: results.get(key_of(('fit', 'plain', arm, s))) for s in SEEDS}
        out['verification'][arm] = {s: (r or {}).get('verification') for s, r in plain.items()}
        for kind in ('plain',) + FORGET:
            rs = {s: results.get(key_of(('fit', kind, arm, s))) for s in SEEDS}
            if not all(rs.values()):
                continue
            e = {}
            for step in rs[SEEDS[0]]['snapshots']:
                per = []
                for s in SEEDS:
                    sn = rs[s]['snapshots'][step]
                    pk = (plain[s]['snapshots'].get('2250' if step == T1 else step) if plain[s] else None)
                    fk, fp = results.get(key_of(('fixed', kind, s))), results.get(key_of(('fixed', 'plain', s)))
                    c = dict(sn['criteria'])
                    c['B'] = b_pass(fk, fp) if fk and fp else False
                    c['delta'] = (sn['placement']['P1']['nonempty_f1'] - pk['placement']['P1']['nonempty_f1']
                                  if pk and kind != 'plain' else None)
                    per.append(c)
                e[step] = {'criteria_per_seed': per,
                           'outcome': outcome(per, need) if kind != 'plain' and arm != 'random-code' else None,
                           'P1': [rs[s]['snapshots'][step]['placement']['P1'] for s in SEEDS],
                           'P2': [rs[s]['snapshots'][step]['placement']['P2'] for s in SEEDS],
                           'R_oracle': [{k: rs[s]['snapshots'][step]['retention_oracle'][k]
                                         for k in ('changed_fraction', 'delta', 'pass', 'false_positives')}
                                        for s in SEEDS],
                           'ranking_new': [rs[s]['snapshots'][step]['ranking']['new'] for s in SEEDS],
                           'grad_cos': [rs[s]['snapshots'][step]['grad']['cos_bce_map'] for s in SEEDS],
                           'z_centroid_accuracy': [rs[s]['snapshots'][step]['z']['centroid_accuracy'] for s in SEEDS],
                           'interference_changed': [rs[s]['snapshots'][step]['interference']['changed']
                                                    for s in SEEDS],
                           'distinct': [rs[s]['snapshots'][step]['distinct'] for s in SEEDS]}
            out['fits'][f'{kind}/{arm}'] = e
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    workers = int(os.environ.get('EV_WORKERS', '5'))
    t1 = [('base', 'plain', 450)] + [('base', k, s) for k in FORGET for s in SEEDS]
    out = run_pool(t1, workers)
    rp = [r for k, r, _ in out if k == key_of(('base', 'plain', 450))][0]
    if not rp or not rp['reproduction_pass']:
        raise SystemExit(f'plain reproduction failed: {rp and rp["reproduction"]}')
    t2 = [('fit', k, a, s) for k in FORGET for a in ARMS for s in SEEDS]
    t2.sort(key=lambda t: 0 if t[2] == 'fold-in' else 1)
    t2 += [('fit', 'plain', a, s) for a in ARMS for s in SEEDS]
    t2 += [('fixed', k, s) for k in ('plain',) + FORGET for s in SEEDS]
    out += run_pool(t2, workers)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True, default=float)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_extensible_base',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'source_sha256': {p: nc.sha256(ROOT / p) for p in (
            'experiments/set_new_entities.py', 'experiments/set_new_entities_mapping_posthoc.py',
            'experiments/set_types.py', 'experiments/set_converse.py', 'experiments/set_scaling.py',
            'experiments/set_norm_decoder.py')},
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
    print('reproduction:', summary['reproduction'])
    print('verification:', summary['verification'])
    for k, e in summary['fits'].items():
        print(k, {s: v['outcome'] for s, v in e.items()},
              {s: [round(p['nonempty_f1'], 3) for p in v['P1']] for s, v in e.items()})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
