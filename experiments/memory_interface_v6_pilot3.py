"""Pilot 3: docs/memory-interface-v6-pilot3.md. Learned per-relation routes with a description-length price, probe
seed 520, heads only, v5's world.

Senses and heads as pilot 2 (E_r = normalize(E_lin + s_r E_nl), K = 4 soft-OR bilinear heads). The gate s_r is a
hard-concrete gate (Louizos, Welling and Kingma 2018) with a learned logit a_r. Weights train on the balanced BCE of
all told rows (no check rows) with sampled gates. The gate logits train on a two-part code length:

    sum_r [ m_r * nll_r  +  PRICE_r * P(s_r > 0) ]  /  sum_r m_r

nll_r is the batch estimate of relation r's mean per-row negative log-likelihood of its told rows (independent
Bernoulli over all n candidates, unbalanced); m_r its told rows; PRICE_r = (k / 2) log m_r (BIC-style), k = the
relation's own head parameters (2 K H + K). Fixed before the run, not tuned.

  learned     gates learned as above
  closed-all  gates fixed at 0, trained on all told rows (the reference for `learned`, which also uses all rows)

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_pilot3
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import math
import multiprocessing
import os
import resource
import sys
import time

import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_pilot2 as P2

V6, MI, TF, DUR, V4, N, K = P2.V6, P2.MI, P2.TF, P2.DUR, P2.V4, P2.N, P2.K
NAME = 'memory-interface-v6-pilot3' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEED = 520
JOBS = [(a, f) for f in ('0.05', '0.8') for a in ('learned', 'closed-all')]
BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1                              # hard-concrete constants (Louizos et al. 2018)
A0 = BETA * math.log(-GAMMA / ZETA)                              # initial logit: P(gate > 0) = 0.5
W = V6.W


def p_open(a):
    return torch.sigmoid(a - BETA * math.log(-GAMMA / ZETA))


def sample(a, g):
    u = torch.rand(a.shape, generator=g).to(a.device).clamp(1e-6, 1 - 1e-6)
    s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + a) / BETA)
    return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


def gate_eval(a):
    return (torch.sigmoid(a) * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


class Learned(P2.Routed):
    """pilot 2's senses and heads with a continuous gate value self.gv (n_rel,) that may carry gradient."""

    def __init__(self, n_rel, seed):
        super().__init__(n_rel, seed, False)
        self.a = torch.nn.Parameter(torch.full((n_rel,), A0))
        self.gv = None

    def codes(self, rel):
        lin = F.normalize(self.z @ self.l1 + self.lb, dim=1)
        nl = P2.SD.Arm.E.fget(self)
        return F.normalize(lin[None] + self.gv[rel][:, None, None] * nl[None], dim=-1)


def train(R, told, seed, learn, fixed_gates=None):
    nr = R.shape[0]
    model = Learned(nr, seed).to(MI.DEV)
    named = {k: p for k, p in model.named_parameters() if p.requires_grad and k not in ('code', 'hb', 'gain')}
    if not learn:
        named.pop('a')
        model.a.requires_grad_(False)
    wts = [p for k, p in named.items() if k != 'a']
    decay = [p for k, p in named.items() if k in ('B', 'kcode')]
    rest = [p for k, p in named.items() if k not in ('B', 'kcode')]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': V4.WD}, {'params': rest, 'weight_decay': 0.}], lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: P2.lr_at(t, T))
    m_r = told.sum(1).float()
    k = 2 * K * model.B.shape[0] + K
    price = (k / 2) * torch.log(m_r.clamp(min=2))
    allr = torch.arange(nr, device=MI.DEV)
    gen, ggen = torch.Generator().manual_seed(seed + 7), torch.Generator().manual_seed(seed + 71)
    log, nll_ema = [], torch.zeros(nr, device=MI.DEV)
    for t in range(T):
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        model.gv = sample(model.a, ggen) if learn else (fixed_gates if fixed_gates is not None else torch.zeros(nr, device=MI.DEV))
        lg = model.logits(allr, src)
        lw = MI.balanced(lg, R[:, src], told[:, src]).mean()
        opt.zero_grad()
        gw = torch.autograd.grad(lw, wts, retain_graph=learn, allow_unused=True)
        for p, g_ in zip(wts, gw):
            p.grad = g_
        if learn:
            m = told[:, src].float()
            bce = F.binary_cross_entropy_with_logits(lg, R[:, src].float(), reduction='none').sum(-1)
            nll = (bce * m).sum(1) / m.sum(1).clamp(min=1)
            seen = m.sum(1) > 0
            obj = ((m_r * nll * seen).sum() + (price * p_open(model.a)).sum()) / m_r.sum()
            model.a.grad, = torch.autograd.grad(obj, [model.a])
            with torch.no_grad():
                nll_ema = torch.where(seen, 0.99 * nll_ema + 0.01 * nll.detach(), nll_ema)
        opt.step()
        sched.step()
        if learn and (t + 1) % W == 0:
            log.append({'update': t + 1, 'a': model.a.tolist(), 'p_open': p_open(model.a).tolist(),
                        'gate_eval': gate_eval(model.a).tolist(), 'row_nll_ema': nll_ema.tolist()})
    model.gv = gate_eval(model.a).detach() if learn else (fixed_gates if fixed_gates is not None else torch.zeros(nr, device=MI.DEV))
    for p in model.parameters():
        p.requires_grad_(False)
    return model, log, price.tolist()


def run(job):
    arm, tag = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    R, P2.KINDS, _, _, _ = MI.world(SEED, N)
    told, ev = TF.masks(SEED, N, float(tag), R.shape[0])
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    model, log, price = train(R, told, SEED + 1000, arm == 'learned')
    t1 = time.perf_counter()
    g = model.gv.tolist()
    res = {'untold': P2.family_reads(model, R, ~ev), 'told': P2.family_reads(model, R, told),
           'gate_eval': g, 'open_at_end': [r for r, x in enumerate(g) if x > 0.5],
           'open_families': sorted({V6.FAMILY[r] for r, x in enumerate(g) if x > 0.5}),
           'price_nats': price, 'log': log}
    rt = {'train_wall_seconds': t1 - t0, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(arm, tag, {k_: round(v['exact'], 3) for k_, v in res['untold'].items()}, 'open', res['open_families'],
          [round(x, 2) for x in g], flush=True)
    return f'{arm}-f{tag}', res, rt


def readings(res):
    p2 = json.load(open(MI.ROOT / 'reports/memory-interface-v6-pilot2.json'))['results']
    gx = lambda d, k, f: d.get(k, {}).get('untold', {}).get(f, {}).get('exact')
    parity = [r for r, f in enumerate(V6.FAMILY) if f == 'parity']
    out = {}
    if 'learned-f0.05' in res:
        out['closed on perm at 51'] = not any(V6.FAMILY[r] == 'perm' for r in res['learned-f0.05']['open_at_end'])
    if 'learned-f0.8' in res:
        out['opens parity at 819'] = sum(r in res['learned-f0.8']['open_at_end'] for r in parity) >= 4
    a, c = gx(res, 'learned-f0.05', 'perm/map'), gx(res, 'closed-all-f0.05', 'perm/map')
    if a is not None and c is not None:
        out['learned matches closed at 51 (perm maps)'] = a >= c - 0.02
    a, c, r_ = gx(res, 'learned-f0.8', 'parity/map'), gx(res, 'closed-all-f0.8', 'parity/map'), gx(p2, 'routed-f0.8', 'parity/map')
    if None not in (a, c, r_):
        out['learned approaches routed at 819 (parity maps)'] = a >= r_ - 0.10 and a >= c + 0.10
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


if __name__ == '__main__':
    main()
