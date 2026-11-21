"""Frozen contract: docs/relation-overlap-v1.md. Can a shared relation code space represent, and discover from a few
examples, relations that overlap other relations (converse, intersection, union)?

A world of n = 48 entities and random base relations. Training relations: 16 base relations, plus either relations
derived from them (`meta`: converses, intersections, unions) or random relations of the same densities (`plain`).
Four relation representations, each with one code per relation and parameters shared by all relations:
`linear` (TuckER-style bank, the current line's operator), `heads` (shared bilinear heads, relation = learned
combination of squashed heads), `mlp` (scorer on the concatenation of code and both arguments), `roles` (both
arguments pass through one shared token network tagged by role vectors in the relation code, pooled by sum).
After training, a held-out relation gets a new code fitted with every shared parameter frozen, from a few complete rows
(discovery) or from all rows (representability).

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.relation_overlap   (EV_SMOKE=1 for the smoke run)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import multiprocessing
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import number_systems as X

nc, ROOT = X.nc, X.ROOT
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-overlap-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-overlap-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (472,) if SMOKE else (472, 473, 474, 475)
ARMS = ('linear', 'heads', 'mlp', 'roles')
WORLDS = ('meta', 'plain')
MS = (24,)
N, D, HID, Q = 48, 48, 64, 8
N_BASE, P_BASE, P = 16, 0.2, 8
T_TRAIN = 300 if SMOKE else 4000
LR, LR_CODE = 1e-2, 5e-2
FIT_STEPS, RESTARTS = (60 if SMOKE else 200), 4
KS = (4, 12)
TYPES = ('converse', 'and', 'or')
torch.set_num_threads(1)


# ---------------------------------------------------------------- world

def world(seed, kind):
    """Training relations (names, boolean tensor R x N x N), held-out targets (name, type, relation) and support rows.

    Entities carry P hidden +-1 features z; a family relation is {(i, j): z_i' W z_j > t} with W standard normal and
    t the quantile giving the wanted density. Base relations have density P_BASE."""
    g = np.random.default_rng(seed)
    z = g.choice([-1., 1.], size=(N, P))
    def fam(gen, density):
        s = z @ gen.standard_normal((P, P)) @ z.T
        return s > np.quantile(s, 1 - density)
    base = np.stack([fam(g, P_BASE) for _ in range(N_BASE)])
    pairs = [(a, b) for a in range(N_BASE) for b in range(a + 1, N_BASE)]
    order = g.permutation(len(pairs))
    p_and = [pairs[i] for i in order[:8]]
    p_or = [pairs[i] for i in order[8:16]]
    t_and = [pairs[i] for i in order[16:20]]
    t_or = [pairs[i] for i in order[20:24]]
    names = [f'B{i}' for i in range(N_BASE)]
    rels = list(base)
    derived = [(f'conv(B{i})', base[i].T) for i in range(8)]
    derived += [(f'B{a}&B{b}', base[a] & base[b]) for a, b in p_and]
    derived += [(f'B{a}|B{b}', base[a] | base[b]) for a, b in p_or]
    if kind == 'meta':
        for nm, r in derived:
            names.append(nm); rels.append(r)
    else:
        gp = np.random.default_rng(seed + 50000)
        for i, (nm, r) in enumerate(derived):
            names.append(f'family{i}'); rels.append(fam(gp, r.mean()))
    targets = [(f'conv(B{i})', 'converse', base[i].T) for i in range(8, 12)]
    targets += [(f'B{a}&B{b}', 'and', base[a] & base[b]) for a, b in t_and]
    targets += [(f'B{a}|B{b}', 'or', base[a] | base[b]) for a, b in t_or]
    gc = np.random.default_rng(seed + 60000)
    targets += [(f'control-{nm}', 'control-' + ty, fam(gc, r.mean())) for nm, ty, r in list(targets)]
    support = {nm: np.sort(gc.permutation(N)[:max(KS)]) for nm, _, _ in targets}
    return names, torch.tensor(np.stack(rels)), targets, support


# ---------------------------------------------------------------- representations

class Net(torch.nn.Module):
    """Shared parameters plus one code per relation; score(codes) -> (C, N, N) logits, [c, i, j] for 'j answers i'."""

    def __init__(self, arm, m, n_rel, seed):
        super().__init__()
        self.arm, self.m = arm, m
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(N, D) / D ** .5)
        self.code = torch.nn.Parameter(rn(n_rel, self.code_dim()) / self.code_dim() ** .5)
        if arm in ('linear', 'heads'):
            self.B = torch.nn.Parameter(rn(m, D, D) / D ** .5)
        if arm == 'heads':
            self.hb = torch.nn.Parameter(torch.zeros(m))
        if arm == 'mlp':
            self.Wc, self.Wi, self.Wj = (torch.nn.Parameter(rn(k, HID) / k ** .5) for k in (m, D, D))
            self.b1 = torch.nn.Parameter(torch.zeros(HID))
        if arm == 'roles':
            self.We, self.Wr = torch.nn.Parameter(rn(D, HID) / D ** .5), torch.nn.Parameter(rn(Q, HID) / Q ** .5)
            self.Wc = torch.nn.Parameter(rn(m - 2 * Q, HID) / (m - 2 * Q) ** .5)
            self.b1 = torch.nn.Parameter(torch.zeros(HID))
            self.Wp = torch.nn.Parameter(rn(HID, HID) / HID ** .5)
        if arm in ('mlp', 'roles'):
            self.W2 = torch.nn.Parameter(rn(HID, HID) / HID ** .5) if arm == 'mlp' else None
            self.b2 = torch.nn.Parameter(torch.zeros(HID))
            self.w3 = torch.nn.Parameter(rn(HID) / HID ** .5)

    def code_dim(self):
        return self.m + 1 if self.arm in ('linear', 'heads') else self.m

    def score(self, codes):
        E = self.E
        if self.arm == 'linear':
            M = torch.einsum('ck,kde->cde', codes[:, :-1], self.B)
            return torch.einsum('je,cde,id->cij', E, M, E) + codes[:, -1, None, None]
        if self.arm == 'heads':
            G = torch.sigmoid(torch.einsum('je,hde,id->hij', E, self.B, E) + self.hb[:, None, None])
            return torch.einsum('ch,hij->cij', codes[:, :-1], G) + codes[:, -1, None, None]
        if self.arm == 'mlp':
            h = F.relu((codes @ self.Wc)[:, None, None] + (E @ self.Wi)[None, :, None] + (E @ self.Wj)[None, None]
                       + self.b1)
            h = F.relu(h @ self.W2 + self.b2)
            return h @ self.w3
        c, a, b = codes[:, :-2 * Q], codes[:, -2 * Q:-Q], codes[:, -Q:]
        eW = E @ self.We
        ti = F.relu(eW[None] + (a @ self.Wr)[:, None] + self.b1)          # first argument, role a
        tj = F.relu(eW[None] + (b @ self.Wr)[:, None] + self.b1)          # second argument, role b
        h = F.relu((ti[:, :, None] + tj[:, None]) @ self.Wp + (c @ self.Wc)[:, None, None] + self.b2)
        return h @ self.w3

    def shared_params(self):
        return [p for n, p in self.named_parameters() if n != 'code']


def balanced_loss(s, y, mask=None):
    """Mean over relations of (mean positive loss + mean negative loss) / 2; mask selects the pairs that count."""
    if mask is None:
        mask = torch.ones_like(y)
    yf = y.float() * mask
    nf = (1 - y.float()) * mask
    lp = (F.softplus(-s) * yf).flatten(1).sum(1) / yf.flatten(1).sum(1).clamp(min=1)
    ln = (F.softplus(s) * nf).flatten(1).sum(1) / nf.flatten(1).sum(1).clamp(min=1)
    return (lp + ln) / 2


def f1(pred, y):
    tp = float((pred & y).sum()); fp = float((pred & ~y).sum()); fn = float((~pred & y).sum())
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def avg_precision(s, y):
    s, y = s.flatten().numpy(), y.flatten().numpy()
    if y.sum() == 0:
        return None
    o = np.argsort(-s, kind='stable'); y = y[o]
    hits = np.cumsum(y)
    return float(np.sum(hits[y] / (np.flatnonzero(y) + 1)) / y.sum())


def fit_code(model, init_codes, y, rows):
    """Fit one new code to the given complete rows, every shared parameter frozen. The RESTARTS initial codes (from
    the trained relations' codes and zero) with the lowest support loss are each fitted; the lowest final support loss
    is kept. Returns (code, best initial code)."""
    mask = torch.zeros(N, N); mask[rows] = 1
    with torch.no_grad():
        l0 = balanced_loss(model.score(init_codes), y.expand(len(init_codes), N, N), mask.expand(len(init_codes), N, N))
    keep = torch.argsort(l0, stable=True)[:RESTARTS]
    codes = torch.nn.Parameter(init_codes[keep].clone())
    opt = torch.optim.Adam([codes], lr=LR_CODE)
    Y, Mk = y.expand(len(keep), N, N), mask.expand(len(keep), N, N)
    for _ in range(FIT_STEPS):
        opt.zero_grad()
        balanced_loss(model.score(codes), Y, Mk).sum().backward()
        opt.step()
    with torch.no_grad():
        lf = balanced_loss(model.score(codes), Y, Mk)
    return codes.detach()[int(torch.argmin(lf))], init_codes[keep[0]]


def read_target(model, init_codes, rel, sup):
    y = torch.tensor(rel)
    out = {}
    code, _ = fit_code(model, init_codes, y, np.arange(N))
    with torch.no_grad():
        s = model.score(code[None])[0]
    out['full'] = {'f1': f1(s > 0, y), 'ap': avg_precision(s, y)}
    for k in KS:
        rows = sup[:k]
        held = np.setdiff1d(np.arange(N), rows)
        code, init = fit_code(model, init_codes, y, rows)
        with torch.no_grad():
            s, s0 = model.score(code[None])[0][held], model.score(init[None])[0][held]
        out[f'k{k}'] = {'f1': f1(s > 0, y[held]), 'ap': avg_precision(s, y[held]),
                        'copy_f1': f1(s0 > 0, y[held])}
    return out


def run(job):
    arm, m, wk, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, targets, support = world(seed, wk)
    model = Net(arm, m, len(names), seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss = balanced_loss(model.score(model.code), R).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 6) == 0:
            curve.append([t + 1, float(loss)])
    with torch.no_grad():
        S = model.score(model.code)
        train_f1 = {nm: f1(S[r] > 0, R[r]) for r, nm in enumerate(names)}
    t1, c1 = time.perf_counter(), time.process_time()
    for p in model.shared_params():
        p.requires_grad_(False)
    init_codes = torch.cat([model.code.detach(), torch.zeros(1, model.code_dim())])
    reads = {nm: {'type': ty, **read_target(model, init_codes, rel, support[nm])} for nm, ty, rel in targets}
    key = f'{arm}-m{m}-{wk}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'names': names}, ck)
    res = {'train_f1': train_f1, 'train_f1_mean': float(np.mean(list(train_f1.values()))), 'loss_curve': curve,
           'targets': reads, 'n_params_shared': int(sum(p.numel() for p in model.shared_params())),
           'code_dim': model.code_dim(), 'n_relations': len(names),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'read_wall_seconds': time.perf_counter() - t1, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN,
          'code_fit_steps': len(targets) * (1 + len(KS)) * FIT_STEPS * RESTARTS, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


# ---------------------------------------------------------------- summary

def summarize(results):
    def tmean(r, ty, field, k):
        v = [t[k][field] for t in r['targets'].values() if t['type'] == ty and t[k][field] is not None]
        return float(np.mean(v))
    out = {}
    for arm in ARMS:
        for m in MS:
            for wk in WORLDS:
                rs = [results[f'{arm}-m{m}-{wk}-seed{s}'] for s in SEEDS]
                cell = {'train_f1': [r['train_f1_mean'] for r in rs]}
                cell['fits'] = bool(sum(x >= .98 for x in cell['train_f1']) >= min(3, len(SEEDS)))
                for ty in TYPES:
                    c = {}
                    for k in ('full',) + tuple(f'k{k}' for k in KS):
                        c[k] = {'f1': [tmean(r, ty, 'f1', k) for r in rs],
                                'control_f1': [tmean(r, 'control-' + ty, 'f1', k) for r in rs],
                                'ap': [tmean(r, ty, 'ap', k) for r in rs],
                                'control_ap': [tmean(r, 'control-' + ty, 'ap', k) for r in rs]}
                        if k != 'full':
                            c[k]['copy_f1'] = [tmean(r, ty, 'copy_f1', k) for r in rs]
                    fm = lambda v: float(np.mean(v))
                    c['representable'] = bool(fm(c['full']['f1']) >= .95)
                    k = f'k{max(KS)}'
                    gains = [a - b for a, b in zip(c[k]['f1'], c[k]['control_f1'])]
                    c['gain'] = gains
                    c['discovered'] = bool(cell['fits'] and fm(c[k]['f1']) >= .80 and fm(gains) >= .20
                                           and sum(g > .10 for g in gains) >= min(3, len(SEEDS)))
                    c['partial'] = bool(cell['fits'] and fm(gains) >= .10 and not c['discovered'])
                    cell[ty] = c
                out[f'{arm}-m{m}-{wk}'] = cell
    readings = {}
    for arm in ARMS:
        for m in MS:
            me, pl = out[f'{arm}-m{m}-meta'], out[f'{arm}-m{m}-plain']
            readings[f'{arm}-m{m}'] = {
                'fits_meta': me['fits'], 'fits_plain': pl['fits'],
                **{f'{ty}_{w}': ('discovered' if c[ty]['discovered'] else 'partial' if c[ty]['partial'] else 'no')
                   for w, c in (('meta', me), ('plain', pl)) for ty in TYPES},
                **{f'{ty}_representable_meta': me[ty]['representable'] for ty in TYPES},
                **{f'{ty}_learned_from_overlap': bool(me[ty]['discovered'] and not pl[ty]['discovered'])
                   for ty in TYPES}}
    return {'cells': out, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    jobs = [(a, m, w, s) for a in ('mlp', 'roles', 'heads', 'linear') for m in MS for w in WORLDS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-m{1}-{2}-seed{3}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'cpu': 'see /proc/cpuinfo; AMD Ryzen 5 3600 expected', 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'aggregate_train_cpu_seconds': float(sum(r['train_cpu_seconds'] for r in tasks.values())),
          'aggregate_read_cpu_seconds': float(sum(r['read_cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'code_fit_updates': int(sum(r['code_fit_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world from seed, model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
