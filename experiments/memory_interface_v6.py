"""Frozen contract: docs/memory-interface-v6.md. Three interfaces on v5's rule world (perm, parity, cond; maps and sets)
at 819, 205 and 51 told rows per relation, five fresh seeds:

  control   v5 exactly: v4's sense (v3 sense encoder, unit-norm codes), gated heads H = 64, MLP predictor (snap)
  kb4       v4's sense; K = 4 branch soft-OR bilinear heads; K = 4 bilinear-query predictor read against memory
  escalate  kb4 on a residual sense E = normalize(lin / rms(lin) + u(z)), lin = z W + w0 (rms over all entities),
            u = v4's two-layer ReLU encoder with its last layer zero at init, penalty lam * mean_i |u(z_i)|^2, lam
            starting at LAM0. Difficulty escalates in three levels, checked every W updates on full reads of the told
            rows: (1) normal; (2) difficult: a relation's fit rows are not exact (error above EPS), so its failing told
            rows go to a limited episodic store (STORE rows, first in first out) that answers them in the combined
            read, and the representation is unchanged; (3) persistent: a relation difficult for P checks whose fit
            loss fell less than 10% over them and whose check rows (CHECK of its told rows, never trained on by the
            readout) also fail starts a trial: lam halves; after TRIAL checks the trial is kept only for relations
            whose check-row miss (1 - F1) fell by at least 10%, else lam is restored. Kept relations may escalate
            again after TRIAL checks. lam rises x1.25 (capped at LAM0) when every relation's fit rows are exact.
Settings otherwise v4's (AdamW lr 3e-3, decay 0.1 on B and relation / branch codes and the predictor's matrices;
48,000 updates per learner; batch 64; cosine). Reads: single-hop fits, v4's fusion rules, per family; v3 chains and
summary readings (snap-critic) at 819 told rows.

Usage: NFI_DEVICE=cuda EV_WORKERS=3 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6
       (EV_SMOKE=1: seed 520, 200 updates, reports with -smoke; mechanics only)
"""
import json
import multiprocessing
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v5 as V5                          # patches the world (v5 rule families)
from experiments import durable as DUR                                     # noqa: E402
from experiments import memory_interface_small_told_diagnostic as SD       # noqa: E402

V4, MI, TF = V5.V4, V5.MI, V5.V4.TF
NAME = 'memory-interface-v6' + ('-smoke' if MI.SMOKE else '')
CONTRACT = MI.ROOT / 'docs/memory-interface-v6.md'
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
N, K = 1024, 4
SEEDS = (520,) if MI.SMOKE else (543, 544, 545, 546, 547)
FRACS = ('0.8', '0.05', '0.2')                                    # job order: the last wave can be cancelled
ARMS = ('control', 'kb4', 'escalate')
FAMILIES, FAMILY = V5.FAMILIES, V5.FAMILY
LAM0, LAM_MIN, EPS = 0.64, 1e-4, 0.01                              # escalate arm, fixed before the run
W = 20 if MI.SMOKE else 2000                                       # check interval (smoke: exercise the rule)
P, TRIAL, STALL, GUARD = 4, 2, 0.9, 0.9          # persistence checks, trial checks, loss and check-miss ratios
CHECK, STORE, KEY_COS = 0.2, 1024, 0.95          # check-row fraction, episodic store rows, store key match
_read_plain = MI.read_memory


# ---------------------------------------------------------------- heads

class KHeads(SD.Arm):
    """K = 4 branch soft-OR bilinear heads (diagnostic wave 5 `kb4`) on v4's sense or the escalate arm's residual sense;
    supports candidate lists for the chain arms."""

    def __init__(self, n_rel, seed, residual):
        super().__init__('base', n_rel, seed, K=K)
        self.residual = residual
        if residual:
            g = torch.Generator().manual_seed(seed + 53)
            P = self.z.shape[1]
            self.l1 = torch.nn.Parameter(torch.randn(P, MI.D, generator=g) / P ** .5)
            self.lb = torch.nn.Parameter(torch.zeros(MI.D))
            with torch.no_grad():
                self.e2.zero_(); self.eb2.zero_()                   # u = 0 at init: the sense starts linear

    def u(self):
        return torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2

    def linear(self):
        lin = self.z @ self.l1 + self.lb
        return lin / lin.pow(2).sum(1).mean().sqrt()                # one population scale: affine in z

    @property
    def E(self):
        if self.residual:
            return F.normalize(self.linear() + self.u(), dim=1)
        return super().E

    def logits(self, rel, src, cand=None):
        if cand is None:
            return super().logits(rel, src)
        assert isinstance(rel, int)
        E, H = self.E, self.B.shape[0]
        c = self.kcode[rel]                                                        # (K, 2H)
        M = (torch.einsum('kh,hde->kde', c[:, :H], self.B) + torch.einsum('kh,hed->kde', c[:, H:], self.B))
        s = torch.einsum('ksd,scd->ksc', torch.einsum('kde,se->ksd', M, E[src]), E[cand])
        return self.tau * torch.logsumexp((s + self.kbias[rel][:, None, None]) / self.tau, dim=0)


# ---------------------------------------------------------------- predictor

class KPred(torch.nn.Module):
    """K bilinear queries per relation, q_rk = Q_rk E_i with bias b_rk, read against the memory keys and combined by
    logsumexp over k. forward returns the K queries flattened, so v3's hop code can carry them; read_k scores them."""

    def __init__(self, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.Q = torch.nn.Parameter(torch.randn(n_rel, K, MI.D, MI.D, generator=g) / MI.D)
        self.b = torch.nn.Parameter(torch.zeros(n_rel, K))

    def forward(self, rel, h):
        q = torch.einsum('mkde,me->mkd', self.Q[rel], h)
        return torch.cat([q, self.b[rel][..., None]], -1).reshape(len(rel), -1)


def read_k(q, E):
    if q.shape[1] == MI.D + 1:
        return _read_plain(q, E)
    q = q.reshape(q.shape[0], K, MI.D + 1)
    return torch.logsumexp(torch.einsum('mkd,cd->mkc', q[..., :-1], E) + q[..., -1:], dim=1)


MI.read_memory = read_k                       # every reader (fusion, fits, hops, chains) dispatches on query width


# ---------------------------------------------------------------- training

def fit(model, decay, rest, step_loss, seed, every=None):
    T = MI.updates(MI.T_HEADS, N)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': V4.WD}, {'params': rest, 'weight_decay': 0.0}],
                            lr=V4.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    curve = []
    for t in range(T):
        src = torch.randperm(N, generator=g)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss = step_loss(src, t)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T // 12) == 0:
            curve.append({'update': t + 1, 'loss': float(loss.detach()), **(every() if every else {})})
    for p in model.parameters():
        p.requires_grad_(False)
    return curve


def check_mask(seed, train):
    """The escalate arm's check rows: round(CHECK x told rows) of each relation's told rows, never trained on by the
    readout; the rest are its fit rows."""
    g = np.random.default_rng(seed * 10 + N + 11)
    chk = torch.zeros_like(train)
    for r in range(train.shape[0]):
        told = torch.nonzero(train[r]).flatten().cpu().numpy()
        chk[r, torch.as_tensor(g.permutation(told)[:int(round(CHECK * len(told)))])] = True
    return chk


def full_read(model, R, fit, chk):
    """Readout alone at threshold 0 on every fit and check row: per relation fit error (not exact), fit loss
    (balanced BCE), check error and check miss (1 - F1); and which told rows fail."""
    nr, n = R.shape[:2]
    z = lambda: torch.zeros(nr, device=MI.DEV)
    a = {k: z() for k in ('fr', 'fe', 'lp', 'np', 'ln', 'nn', 'cr', 'ce', 'tp', 'fp', 'fn')}
    fail = torch.zeros(nr, n, dtype=torch.bool, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    with torch.no_grad():
        for lo in range(0, n, 256):
            src = torch.arange(lo, min(n, lo + 256), device=MI.DEV)
            lg, y = model.logits(allr, src), R[:, src].bool()
            pr = lg > 0
            ex = pr.eq(y).all(-1)
            mf, mc = fit[:, src], chk[:, src]
            fail[:, src] = ~ex & (mf | mc)
            a['fr'] += mf.sum(1); a['fe'] += (ex & mf).sum(1)
            pos, neg = (y & mf[..., None]).float(), (~y & mf[..., None]).float()
            a['lp'] += (F.softplus(-lg) * pos).sum((1, 2)); a['np'] += pos.sum((1, 2))
            a['ln'] += (F.softplus(lg) * neg).sum((1, 2)); a['nn'] += neg.sum((1, 2))
            a['cr'] += mc.sum(1); a['ce'] += (ex & mc).sum(1)
            m3 = mc[..., None]
            a['tp'] += (pr & y & m3).sum((1, 2)); a['fp'] += (pr & ~y & m3).sum((1, 2))
            a['fn'] += (~pr & y & m3).sum((1, 2))
    c = lambda x: x.clamp(min=1)
    return {'fit_err': 1 - a['fe'] / c(a['fr']), 'fit_loss': (a['lp'] / c(a['np']) + a['ln'] / c(a['nn'])) / 2,
            'chk_err': 1 - a['ce'] / c(a['cr']), 'chk_miss': 1 - 2 * a['tp'] / c(2 * a['tp'] + a['fp'] + a['fn']),
            'fail': fail}


class Escalator:
    """The escalate arm's rule (docs/memory-interface-v6.md), applied every W updates."""

    def __init__(self, nr, T):
        self.lam, self.T, self.c = LAM0, T, 0
        self.state, self.since, self.cont = [0] * nr, [0] * nr, [False] * nr
        self.hist, self.trial, self.store, self.log = [], None, [], []

    def check_store_only(self, fail):
        """Failing told rows enter the store, round robin over relations; fixed rows leave; first in, first out."""
        self.store = [x for x in self.store if x in fail]
        new, cnt, rank = sorted(fail - set(self.store)), {}, {}
        for x in new:
            rank[x] = cnt.get(x[0], 0); cnt[x[0]] = rank[x] + 1
        self.store = (self.store + sorted(new, key=lambda x: (rank[x], x[0])))[-STORE:]

    def check(self, rd, t):
        self.c += 1
        c, fe, fl, ce, cm = (self.c, rd['fit_err'].tolist(), rd['fit_loss'].tolist(), rd['chk_err'].tolist(),
                             rd['chk_miss'].tolist())
        self.hist.append(fl)
        fail = set(map(tuple, torch.nonzero(rd['fail']).tolist()))           # (relation, source) told rows failing
        self.check_store_only(fail)
        ev = {}
        if self.trial and c - self.trial['start'] >= TRIAL:
            kept = [r for r in self.trial['rels'] if cm[r] <= GUARD * self.trial['base'][r]]
            if not kept:
                self.lam = min(LAM0, 2 * self.lam)
            for r in self.trial['rels']:
                self.since[r], self.cont[r] = c, r in kept
            ev = {'trial_judged': self.trial['rels'], 'kept': kept}
            self.trial = None
        if self.trial is None:
            if all(x <= EPS for x in fe):
                self.lam = min(LAM0, 1.25 * self.lam)
            cand = []
            for r in range(len(fe)):
                if fe[r] <= EPS:
                    self.state[r] = 0
                    continue
                if self.state[r] == 0:
                    self.state[r], self.since[r], self.cont[r] = 1, c, False
                need = TRIAL if self.cont[r] else P
                if (c - self.since[r] >= need and fl[r] > STALL * self.hist[c - 1 - need][r] and ce[r] > EPS
                        and t + 1 + TRIAL * W <= self.T):
                    cand.append(r)
            if cand:
                self.trial = {'start': c, 'rels': cand, 'base': {r: cm[r] for r in cand}}
                self.lam = max(LAM_MIN, self.lam / 2)
                ev['trial_started'] = cand
        self.log.append({'update': t + 1, 'lam': self.lam, 'difficult': sum(self.state),
                         'fit_err': fe, 'fit_loss': fl, 'check_err': ce, 'check_miss': cm,
                         'store_rows': len(self.store), 'told_rows_failing': len(fail), **ev})


def train_kheads(R, train, seed, escalate):
    model = KHeads(R.shape[0], seed, escalate).to(MI.DEV)
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    allr = torch.arange(R.shape[0], device=MI.DEV)
    T = MI.updates(MI.T_HEADS, N)
    chk = check_mask(seed, train) if escalate else torch.zeros_like(train)
    fitm = train & ~chk
    esc = Escalator(R.shape[0], T) if escalate else None
    st = {'pen': 0.0}

    def loss(src, t):
        out = MI.balanced(model.logits(allr, src), R[:, src], fitm[:, src]).mean()
        if not escalate:
            return out
        if (t + 1) % W == 0:
            w0 = time.perf_counter()
            esc.check(full_read(model, R, fitm, chk), t)
            esc.wall_total = getattr(esc, 'wall_total', 0.0) + time.perf_counter() - w0
        pen = model.u().pow(2).sum(1).mean()
        st['pen'] = float(pen.detach())
        return out + esc.lam * pen

    extra = (lambda: {'lam': esc.lam, 'u_sq_mean': st['pen']}) if escalate else None
    curve = fit(model, [p for k, p in named if k in ('B', 'kcode')], [p for k, p in named if k not in ('B', 'kcode')],
                loss, seed, extra)
    if not escalate:
        return model, curve, None
    rd = full_read(model, R, fitm, chk)                                      # final store, written with final codes
    fail = set(map(tuple, torch.nonzero(rd['fail']).tolist()))
    esc.check_store_only(fail)
    store = esc.store
    return model, curve, {'log': esc.log, 'store': store, 'check_mask': chk,
                          'check_wall_seconds': getattr(esc, 'wall_total', 0.0),
                          'final': {k: v.tolist() for k, v in rd.items() if k != 'fail'}}


def memory_reads(heads, R, rows, store, kinds):
    """Combined read: an episodic store of (relation, source code) keys with answer-code values, written with the
    final codes. A query (r, E_i) takes the stored row of relation r whose key has the highest cosine; at or above
    KEY_COS it answers with the stored values decoded to their nearest entities, otherwise the readout answers."""
    E = F.normalize(heads.E, dim=1)
    nr, n = R.shape[:2]
    out, false_hits = {}, 0
    by_r = {}
    for r, i in store:
        by_r.setdefault(r, []).append(i)
    with torch.no_grad():
        for kind in ('map', 'set'):
            st = [0., 0., 0., 0., 0.]
            for r in [j for j, k in enumerate(kinds) if k == kind]:
                for lo in range(0, n, 256):
                    src = torch.arange(lo, min(n, lo + 256), device=MI.DEV)
                    sel = rows[r, src]
                    if not sel.any():
                        continue
                    pr = heads.logits(r, src) > 0
                    if r in by_r:
                        keys = torch.as_tensor(by_r[r], device=MI.DEV)
                        cs = E[src] @ E[keys].T
                        best, at = cs.max(1)
                        hit = best >= KEY_COS
                        for b in torch.nonzero(hit).flatten().tolist():
                            vals = E[R[r, keys[at[b]]].bool()]                # stored value codes
                            ans = torch.zeros(n, dtype=torch.bool, device=MI.DEV)
                            if len(vals):
                                ans[(vals @ E.T).argmax(1)] = True
                            false_hits += int(keys[at[b]] != src[b] and bool(sel[b]))
                            pr[b] = ans
                    y = R[r, src].bool()
                    ex = pr.eq(y).all(-1)
                    st[0] += float(sel.sum()); st[1] += float(ex[sel].sum())
                    st[2] += float((pr & y)[sel].sum()); st[3] += float((pr & ~y)[sel].sum())
                    st[4] += float((~pr & y)[sel].sum())
            out[f'combined_{kind}_exact'] = st[1] / max(st[0], 1)
            out[f'combined_{kind}_f1'] = 2 * st[2] / max(2 * st[2] + st[3] + st[4], 1)
    out['store_matches_to_other_sources'] = false_hits
    return out


def train_kpred(E, R, train, seed):
    pred = KPred(R.shape[0], seed).to(MI.DEV)
    allr = torch.arange(R.shape[0], device=MI.DEV)

    def loss(src, t):
        q = torch.einsum('rkde,se->rksd', pred.Q, E[src])
        s = torch.logsumexp(torch.einsum('rksd,cd->rksc', q, E) + pred.b[:, :, None, None], dim=1)
        return MI.balanced(s, R[:, src], train[:, src]).mean()
    return pred, fit(pred, [pred.Q], [pred.b], loss, seed)


# ---------------------------------------------------------------- one fit

def run(job):
    arm, tag, seed = job
    f = float(tag)
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains, starts, told_world = MI.world(seed, N)
    train, ev = TF.masks(seed, N, f, R.shape[0])
    assert torch.equal(ev, told_world), 'evaluation rows differ from the world told mask'
    if tag == '0.8':
        assert torch.equal(train, told_world)
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    esc = None
    if arm == 'control':
        heads, hcurve = V4.train_heads(R, train, seed + 1000)
    else:
        heads, hcurve, esc = train_kheads(R, train, seed + 1000, arm == 'escalate')
    t1, c1 = time.perf_counter(), time.process_time()
    E = heads.E.detach()
    if arm == 'control':
        pred, pcurve = V4.train_predictor(E, R, train, seed + 2000)
    else:
        pred, pcurve = train_kpred(E, R, train, seed + 2000)
    t2, c2 = time.perf_counter(), time.process_time()
    a = MI.single_hop_fit(heads, pred, R, train, kinds, N)
    b = MI.single_hop_fit(heads, pred, R, ev, kinds, N)
    res = {'fit': {**{k: v for k, v in a.items() if k.endswith('_told')},
                   **{k: v for k, v in b.items() if k.endswith('_untold')}},
           'fusion_untold': V4.fusion(heads, pred, R, ~ev, kinds), 'fusion_told': V4.fusion(heads, pred, R, train, kinds),
           'heads_curve': hcurve, 'pred_curve': pcurve, 'told_rows_per_relation': int(round(f * N)),
           'escalation_log': esc['log'] if esc else None, 'by_family': {}}
    for fam in FAMILIES:
        sel = torch.tensor([x == fam for x in FAMILY], device=MI.DEV)[:, None]
        res['by_family'][fam] = {'untold': V4.fusion(heads, pred, R, ~ev & sel, kinds),
                                 'told': V4.fusion(heads, pred, R, train & sel, kinds)}
    with torch.no_grad():
        C = F.normalize(heads.E, dim=1)
        res['E_nearest_cos_median'] = float((C @ C.T - 2 * torch.eye(N, device=MI.DEV)).max(1).values.median())
        if arm == 'escalate':
            u, lin = heads.u(), heads.linear()
            res['u_to_linear_norm_ratio_mean'] = float((u.norm(dim=1) / lin.norm(dim=1)).mean())
            chk = esc['check_mask']
            res['escalation_final'] = esc['final']
            res['store'] = {'rows': len(esc['store']), 'capacity': STORE}
            res['readout_fit_rows'] = V4.fusion(heads, pred, R, train & ~chk, kinds)
            res['readout_check_rows'] = V4.fusion(heads, pred, R, chk, kinds)
            res['combined_told'] = memory_reads(heads, R, train, esc['store'], kinds)
            res['combined_untold'] = memory_reads(heads, R, ~ev, esc['store'], kinds)
        maps = [i for i, k in enumerate(kinds) if k == 'map' and FAMILY[i] == 'perm']
        from experiments import memory_interface_v4_small_told_posthoc as PH
        res['ridge_map_on_codes_perm_untold'] = PH.linear_reader(heads.E, R, train, ev, maps, SD.LAM)
    t3 = time.perf_counter()
    if tag == '0.8':
        with torch.no_grad():
            Rn, toldn = R.cpu().numpy(), told_world.numpy()
            res['chains'] = {a_: {kind: [MI.run_chain(a_, heads, pred, Rn, toldn, seq, st)
                                         for seq, st in zip(chains[kind], starts[kind])]
                                  for kind in ('map', 'set')} for a_ in MI.ARMS}
    key = f'{arm}-f{tag}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'heads': {k: v.cpu() for k, v in heads.state_dict().items()},
                'pred': {k: v.cpu() for k, v in pred.state_dict().items()}}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck)}
    rt = {'heads_cpu_seconds': c1 - c0, 'pred_cpu_seconds': c2 - c1, 'read_cpu_seconds': time.process_time() - c2,
          'heads_wall_seconds': t1 - t0, 'pred_wall_seconds': t2 - t1, 'single_hop_read_wall_seconds': t3 - t2,
          'chain_wall_seconds': time.perf_counter() - t3, 'cpu_seconds': time.process_time() - c0,
          'escalation_check_wall_seconds': esc['check_wall_seconds'] if esc else None,
          'device': str(MI.DEV), 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
          'parameters': {'heads': sum(p.numel() for p in heads.parameters()),
                         'pred': sum(p.numel() for p in pred.parameters())}}
    print(key, {fam: round(v['untold']['heads_map_exact'], 3) for fam, v in res['by_family'].items()},
          {fam: round(v['untold']['snap_map_exact'], 3) for fam, v in res['by_family'].items()}, flush=True)
    return key, res, rt


# ---------------------------------------------------------------- readings

def summarize(results):
    fm = lambda v: float(np.mean(v))
    need = min(3, len(SEEDS))
    cells, rd = {}, {}
    for arm in ARMS:
        for tag in FRACS:
            keys = [f'{arm}-f{tag}-seed{s}' for s in SEEDS if f'{arm}-f{tag}-seed{s}' in results]
            if not keys:
                continue
            rs = [results[k] for k in keys]
            cell = {'seeds': keys, 'by_family': {}}
            r_ = {}
            for fam in FAMILIES:
                c = {f'{w}_{q}_{part}': [x['by_family'][fam][part][f'{w}_{q}'] for x in rs]
                     for w in V4.FUSE for q in ('map_exact', 'map_f1', 'set_exact', 'set_f1') for part in ('told', 'untold')}
                cell['by_family'][fam] = c
                for who, name in (('heads', 'heads'), ('snap', 'snap')):
                    told, un = c[f'{who}_map_exact_told'], c[f'{who}_map_exact_untold']
                    m = fm(un)
                    r_[f'{fam}/{name}'] = {
                        'handles': sum(a >= 0.99 and b >= 0.90 for a, b in zip(told, un)) >= need,
                        'reading': ('learns' if m >= 0.5 else 'memorises' if fm(told) >= 0.99 and m <= 0.10
                                    else 'partial'),
                        'untold map exact': m, 'told map exact': fm(told),
                        'untold set f1': fm(c[f'{who}_set_f1_untold']),
                        'sets learn': fm(c[f'{who}_set_f1_untold']) >= 0.5}
            if arm == 'escalate':
                logs = [x['escalation_log'] or [] for x in rs]
                cell['lambda_final'] = [lg[-1]['lam'] if lg else LAM0 for lg in logs]
                cell['trials_started'] = [sum('trial_started' in e for e in lg) for lg in logs]
                cell['trials_kept'] = [sum(bool(e.get('kept')) for e in lg) for lg in logs]
                cell['u_to_linear_norm_ratio_mean'] = [x['u_to_linear_norm_ratio_mean'] for x in rs]
                cell['store_rows'] = [x['store']['rows'] for x in rs]
                for part in ('combined_told', 'combined_untold'):
                    cell[part] = {k: [x[part][k] for x in rs] for k in rs[0][part]}
                for part in ('readout_fit_rows', 'readout_check_rows'):
                    cell[part] = {k: [x[part][k] for x in rs] for k in ('heads_map_exact', 'heads_set_f1')}
                r_['combined told map exact'] = fm(cell['combined_told']['combined_map_exact'])
                r_['combined told set f1'] = fm(cell['combined_told']['combined_set_f1'])
            cell['ridge_map_on_codes_perm_untold'] = [x['ridge_map_on_codes_perm_untold'] for x in rs]
            if tag == '0.8' and all('chains' in x for x in rs):
                old_ns, old_seeds = MI.NS, MI.SEEDS
                MI.NS, MI.SEEDS = (N,), tuple(int(k.split('seed')[1]) for k in keys)
                v3 = MI.summarize({f'n{N}-seed{k.split("seed")[1]}': results[k] for k in keys})
                MI.NS, MI.SEEDS = old_ns, old_seeds
                cell['v3_summary_cells'] = v3['cells'][f'n{N}']
                r_['v3 readings'] = v3['readings'][f'n{N}']
            cells[f'{arm}/f{tag}'], rd[f'{arm}/f{tag}'] = cell, r_
    # comparisons fixed in the contract
    cmp = {}
    get = lambda arm, tag, fam, who: rd.get(f'{arm}/f{tag}', {}).get(f'{fam}/{who}')
    for who in ('heads', 'snap'):
        for fam in FAMILIES:
            c8, k8 = get('control', '0.8', fam, who), get('kb4', '0.8', fam, who)
            if c8 and k8:
                cmp[f'kb4 matches control at 819 / {fam} / {who}'] = bool(
                    k8['untold map exact'] >= c8['untold map exact'] - 0.02)
            for arm in ('kb4', 'escalate'):
                for tag in ('0.05', '0.2'):
                    a, c = get(arm, tag, fam, who), get('control', tag, fam, who)
                    if a and c:
                        cmp[f'{arm} lifts f{tag} / {fam} / {who}'] = bool(
                            a['untold map exact'] >= c['untold map exact'] + 0.10)
        a8 = [get('escalate', '0.8', fam, who) for fam in FAMILIES]
        a05 = get('escalate', '0.05', 'perm', who)
        if all(a8) and a05:
            cmp[f'escalate general / {who}'] = bool(all(x['handles'] for x in a8) and a05['reading'] == 'learns'
                                                    and a05['sets learn'])
        k8 = [get('kb4', '0.8', fam, who) for fam in FAMILIES]
        k05 = get('kb4', '0.05', 'perm', who)
        if all(k8) and k05:
            cmp[f'kb4 general / {who}'] = bool(all(x['handles'] for x in k8) and k05['reading'] == 'learns'
                                               and k05['sets learn'])
    kept_fam = lambda x, fam: any(FAMILY[r] == fam for e in (x['escalation_log'] or []) for r in e.get('kept', []))
    e05 = [results[k] for k in cells.get('escalate/f0.05', {}).get('seeds', [])]
    e8 = [results[k] for k in cells.get('escalate/f0.8', {}).get('seeds', [])]
    if e05 and e8:
        cmp['escalate changes only where it helps'] = bool(
            sum(not kept_fam(x, 'perm') for x in e05) >= need and sum(kept_fam(x, 'parity') for x in e8) >= need)
    rd['comparisons'] = cmp
    return {'cells': cells, 'readings': rd}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 3))
    jobs = [(a, t, s) for t in FRACS for a in ARMS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-f{1}-seed{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    agg = lambda f: float(sum(r[f] for r in tasks.values()))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'contract_sha256': MI.nc.sha256(CONTRACT), 'runner_sha256': MI.nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': str(MI.DEV), 'dtype': 'float32',
          'gpu': torch.cuda.get_device_name(0) if MI.DEV.type == 'cuda' else None, 'workers': workers,
          'wall_seconds': time.perf_counter() - t0, 'aggregate_worker_cpu_seconds': agg('cpu_seconds'),
          'fits': len(tasks), 'tasks': tasks,
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'selection': ('arms and settings from the general probe and diagnostic on seed 520 (costs there); the replaced '
                        'adaptive rule was run twice on seed 520 (runs/memory-interface-v6-lambda-check, about 1,690 s '
                        'wall each); the escalate rule was not run on any seed before freezing'),
          'seed_policy': f'seeds {SEEDS}; world seed*10+n, heads seed+1000, predictor seed+2000 (as v3)'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']['comparisons']), indent=1))


if __name__ == '__main__':
    main()
