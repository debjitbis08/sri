"""Pilot 2: docs/memory-interface-v6-pilot2.md. Per-relation routes on v5's world, probe seed 520, heads only.

Two senses: E_lin = normalize(z W + w0) (linear) and E_nl = v4's two-layer encoder (nonlinear). Relation r reads
E_r = normalize(E_lin + g_r E_nl) with a hard gate g_r in {0, 1}; K = 4 branch soft-OR bilinear heads as v6's kb4.

  routed  gates start closed; a relation whose fit rows fail and whose fit error fell by less than 10% over P checks,
          and whose check rows fail, opens its gate for a trial of TRIAL checks; kept if its check miss (1 - F1) fell
          to at most GUARD of its start value, else rolled back (its gate closed, its head weights and their Adam
          state restored; E_nl and its Adam state restored too if no gate is left open). A kept gate stays open.
  closed  gates never open (linear sense only)
  open    gates open from the start
  closed-permonly  closed, trained on the perm relations only (separates shared capacity from row count at 51)

All arms use the same 80/20 fit/check split of told rows. Learning rate constant 3e-3 for 90% of training, then
cosine to 0; no trial starts or is judged in the decay phase. Otherwise v6's kb4 settings.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot2
       (EV_SMOKE=1: 200 updates, checks every 20; mechanics only)
"""
import copy
import json
import math
import multiprocessing
import os
import resource
import sys
import time

import torch
import torch.nn.functional as F

from experiments import memory_interface_v6 as V6

MI, TF, DUR, SD, V4, N, K = V6.MI, V6.TF, V6.DUR, V6.SD, V6.V4, V6.N, V6.K
NAME = 'memory-interface-v6-pilot2' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
JOBS = [(a, f) for f in ('0.05', '0.8') for a in ('routed', 'closed', 'open')] + [('closed-permonly', '0.05')]
EPS, W, P, TRIAL, STALL, GUARD = V6.EPS, V6.W, 4, 2, 0.9, 0.9
DECAY = 0.9                                                      # constant lr until this fraction, then cosine
NL = ('e1', 'eb1', 'e2', 'eb2')                                  # the nonlinear sense's parameters
HEAD = ('kcode', 'kbias')                                        # per-relation head parameters (index r)


class Routed(SD.Arm):
    def __init__(self, n_rel, seed, gates):
        super().__init__('base', n_rel, seed, K=K)
        g = torch.Generator().manual_seed(seed + 53)
        Pz = self.z.shape[1]
        self.l1 = torch.nn.Parameter(torch.randn(Pz, MI.D, generator=g) / Pz ** .5)
        self.lb = torch.nn.Parameter(torch.zeros(MI.D))
        self.register_buffer('g', torch.full((n_rel,), float(gates)))

    def codes(self, rel):
        lin = F.normalize(self.z @ self.l1 + self.lb, dim=1)
        nl = SD.Arm.E.fget(self)                                     # v4's nonlinear sense (unit norm)
        return F.normalize(lin[None] + self.g[rel][:, None, None] * nl[None], dim=-1)

    def logits(self, rel, src, cand=None):
        assert cand is None
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.z.device)
        E, H = self.codes(r), self.B.shape[0]
        c = self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
        s = torch.einsum('rksd,rcd->rksc', torch.einsum('rkde,rse->rksd', M, E[:, src]), E)
        out = self.tau * torch.logsumexp((s + self.kbias[r][:, :, None, None]) / self.tau, dim=1)
        return out[0] if one else out


def lr_at(t, T):
    t0 = DECAY * T
    return 1.0 if t < t0 else 0.5 * (1 + math.cos(math.pi * (t - t0) / (T - t0)))


def train(R, train_mask, seed, arm, rel_ok):
    nr = R.shape[0]
    model = Routed(nr, seed, arm == 'open').to(MI.DEV)
    named = dict(model.named_parameters())
    for k in ('code', 'hb', 'gain'):
        named.pop(k, None)
    named = {k: p for k, p in named.items() if p.requires_grad}
    decay = [p for k, p in named.items() if k in ('B', 'kcode')]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': V4.WD},
                             {'params': [p for k, p in named.items() if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: lr_at(t, T))
    chk = V6.check_mask(seed, train_mask)
    fitm = train_mask & ~chk & rel_ok[:, None]
    chk = chk & rel_ok[:, None]
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    st = {'c': 0, 'since': [0] * nr, 'hist': [], 'trial': None, 'log': [], 'check_wall': 0.0}
    last_ok = int(DECAY * T)

    def snap(rels):
        heads = {k: named[k].detach()[rels].clone() for k in HEAD}
        hst = {k: {q: v[rels].clone() for q, v in opt.state[named[k]].items() if q != 'step'} for k in HEAD
               if named[k] in opt.state}
        nl = {k: named[k].detach().clone() for k in NL}
        nst = {k: copy.deepcopy(opt.state.get(named[k], {})) for k in NL}
        return {'heads': heads, 'hst': hst, 'nl': nl, 'nst': nst, 'rels': rels}

    def rollback(sn, rels):
        idx = [sn['rels'].index(r) for r in rels]
        with torch.no_grad():
            for k in HEAD:
                named[k][rels] = sn['heads'][k][idx]
                for q, v in sn['hst'].get(k, {}).items():
                    opt.state[named[k]][q][rels] = v[idx]
            model.g[rels] = 0.
            if not bool(model.g.any()):
                for k in NL:
                    named[k].copy_(sn['nl'][k])
                    if sn['nst'][k]:
                        opt.state[named[k]] = copy.deepcopy(sn['nst'][k])

    def check(t):
        w0 = time.perf_counter()
        st['c'] += 1
        c = st['c']
        rd = V6.full_read(model, R, fitm, chk)
        fe, ce, cm = rd['fit_err'].tolist(), rd['chk_err'].tolist(), rd['chk_miss'].tolist()
        st['hist'].append(fe)
        ev = {}
        tr = st['trial']
        if tr and c - tr['start'] >= TRIAL:
            kept = [r for r in tr['rels'] if cm[r] <= GUARD * tr['base'][r]]
            rej = [r for r in tr['rels'] if r not in kept]
            if rej:
                rollback(tr['snap'], rej)
            for r in tr['rels']:
                st['since'][r] = c
            ev = {'trial_judged': tr['rels'], 'kept': kept}
            st['trial'] = None
        if arm == 'routed' and st['trial'] is None and t + 1 + TRIAL * W <= last_ok:
            cand = []
            for r in range(nr):
                if not bool(rel_ok[r]) or model.g[r] > 0:
                    continue
                if fe[r] <= EPS:
                    st['since'][r] = c
                    continue
                if (c > P and c - st['since'][r] >= P and fe[r] > STALL * st['hist'][c - 1 - P][r]
                        and ce[r] > EPS):
                    cand.append(r)
            if cand:
                st['trial'] = {'start': c, 'rels': cand, 'base': {r: cm[r] for r in cand}, 'snap': snap(cand)}
                with torch.no_grad():
                    model.g[cand] = 1.
                ev['trial_started'] = cand
        st['log'].append({'update': t + 1, 'open': [int(r) for r in torch.nonzero(model.g).flatten()],
                          'fit_err': fe, 'check_err': ce, 'check_miss': cm, **ev})
        st['check_wall'] += time.perf_counter() - w0

    for t in range(T):
        if (t + 1) % W == 0:
            check(t)
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss = MI.balanced(model.logits(allr, src), R[:, src], fitm[:, src]).mean()
        loss.backward()
        opt.step()
        sched.step()
    if st['trial']:                                                  # cannot happen (no trial near the decay)
        st['log'].append({'unjudged_trial': st['trial']['rels']})
    for p in model.parameters():
        p.requires_grad_(False)
    return model, st, fitm, chk


KINDS = None


def family_reads(heads, R, rows):
    out = {}
    with torch.no_grad():
        for fam in V6.FAMILIES:
            for kind in ('map', 'set'):
                st = [0.] * 5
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


def run(job):
    global KINDS
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    R, KINDS, _, _, _ = MI.world(SEED, N)
    train_mask, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, train_mask, ev = R.to(MI.DEV), train_mask.to(MI.DEV), ev.to(MI.DEV)
    perm_only = arm == 'closed-permonly'
    rel_ok = torch.tensor([(f == 'perm') if perm_only else True for f in V6.FAMILY], device=MI.DEV)
    model, st, fitm, chk = train(R, train_mask, SEED + 1000, 'closed' if perm_only else arm, rel_ok)
    t1 = time.perf_counter()
    fam = lambda rs: sorted({V6.FAMILY[r] for r in rs})
    opened = [int(r) for r in torch.nonzero(model.g).flatten()]
    res = {'untold': family_reads(model, R, ~ev & rel_ok[:, None]), 'fit_rows': family_reads(model, R, fitm),
           'check_rows': family_reads(model, R, chk), 'open_at_end': opened, 'open_families': fam(opened),
           'trials': [{'update': e['update'], **{k: (e[k], fam(e[k])) for k in ('trial_started', 'trial_judged', 'kept')
                                                  if k in e}} for e in st['log']
                      if any(k in e for k in ('trial_started', 'trial_judged'))],
           'log': st['log']}
    rt = {'train_wall_seconds': t1 - t0, 'check_wall_seconds': st['check_wall'],
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(arm, tag, {k: round(v['exact'], 3) for k, v in res['untold'].items()}, 'open', fam(opened), flush=True)
    return f'{arm}-f{tag}', res, rt


def readings(res):
    g = lambda k, f: res.get(k, {}).get('untold', {}).get(f, {}).get('exact')
    parity = [r for r, f in enumerate(V6.FAMILY) if f == 'parity']
    out = {}
    if 'routed-f0.05' in res:
        out['holds at 51'] = not any(V6.FAMILY[r] == 'perm' for r in res['routed-f0.05']['open_at_end'])
    if 'routed-f0.8' in res:
        out['opens parity at 819'] = sum(r in res['routed-f0.8']['open_at_end'] for r in parity) >= 4
    if g('routed-f0.05', 'perm/map') is not None and g('closed-f0.05', 'perm/map') is not None:
        out['routed matches closed at 51 (perm maps)'] = g('routed-f0.05', 'perm/map') >= g('closed-f0.05', 'perm/map') - 0.02
    if all(g(k, 'parity/map') is not None for k in ('routed-f0.8', 'open-f0.8', 'closed-f0.8')):
        out['routed approaches open at 819 (parity maps)'] = (
            g('routed-f0.8', 'parity/map') >= g('open-f0.8', 'parity/map') - 0.10
            and g('routed-f0.8', 'parity/map') >= g('closed-f0.8', 'parity/map') + 0.10)
    if g('closed-permonly-f0.05', 'perm/map') is not None and g('closed-f0.05', 'perm/map') is not None:
        out['perm-only lifts 51-row perm maps (shared capacity)'] = (
            g('closed-permonly-f0.05', 'perm/map') >= g('closed-f0.05', 'perm/map') + 0.10)
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'workers': workers, 'wall_seconds': time.perf_counter() - t0, 'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(rd, indent=1))
    for k, r in results.items():
        print(k, 'open', r['open_families'], 'trials', [(t['update'], t.get('trial_started'), t.get('kept')) for t in r['trials']])


if __name__ == '__main__':
    main()
