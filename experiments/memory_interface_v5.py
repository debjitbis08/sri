"""Frozen contract: docs/memory-interface-v5.md. Memory interface v4's settings and reads on a world with three
families of map rules over the entity features, two of them nonlinear in the +/-1 features:

  perm    z'_k = s_k z_{pi(k)}                                   (v3's signed permutation; control)
  parity  z'_k = s_k z_{pi(k)} [z_{a(pi(k))}]                    (output feature = product of one or two inputs;
                                                                   an invertible map over GF(2))
  cond    z'_c = z_c; other outputs from signed permutation A if z_c = +1, from B if z_c = -1
                                                                  (a feature-conditioned rule)

Every map is a bijection of the cube. Four maps per family; eight set relations, each the union of two maps of one
family (families perm, parity, cond, parity, cond, perm, parity, cond). n = 1,024, f = 0.8, seeds 540-542.

Usage: NFI_DEVICE=cuda EV_WORKERS=3 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v5
       (EV_SMOKE=1: seed 520, 200 updates, reports with -smoke)
"""
import json

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface_v4 as V4
from experiments import memory_interface_v2 as V2

MI = V4.MI
FAMILIES = ('perm', 'parity', 'cond')
MAP_FAM = ['perm'] * 4 + ['parity'] * 4 + ['cond'] * 4
SET_FAM = ['perm', 'parity', 'cond', 'parity', 'cond', 'perm', 'parity', 'cond']
FAMILY = MAP_FAM + SET_FAM
assert len(MAP_FAM) == MI.N_MAPS and len(SET_FAM) == MI.N_SETS

V4.NAME = 'memory-interface-v5' + ('-smoke' if MI.SMOKE else '')
V4.CONTRACT = MI.ROOT / 'docs/memory-interface-v5.md'
V4.RUNS, V4.REPORT = MI.ROOT / 'runs' / V4.NAME, MI.ROOT / 'reports' / V4.NAME
V4.SEEDS = (520,) if MI.SMOKE else (540, 541, 542)
V4.FRACS = ('0.8',)


def rule(g, P, fam):
    """A map of the cube's +/-1 feature rows: returns f(z) for z (m, P)."""
    perm, sign = g.permutation(P), g.choice([-1., 1.], size=P)
    if fam == 'perm':
        return lambda z: z[:, perm] * sign
    if fam == 'parity':
        # (I + U) with U strictly upper triangular: row k multiplies in feature a(k) > k with probability 1/2;
        # invertible over GF(2). Then outputs are permuted and signed.
        extra = [int(g.integers(k + 1, P)) if k < P - 1 and g.random() < 0.5 else -1 for k in range(P)]
        def f(z):
            w = np.stack([z[:, k] * (z[:, extra[k]] if extra[k] >= 0 else 1.) for k in range(P)], 1)
            return w[:, perm] * sign
        return f
    c = int(g.integers(P))
    rest = np.array([k for k in range(P) if k != c])
    pa, sa = rest[g.permutation(P - 1)], g.choice([-1., 1.], size=P - 1)
    pb, sb = rest[g.permutation(P - 1)], g.choice([-1., 1.], size=P - 1)
    def f(z):
        out = np.empty_like(z)
        out[:, c] = z[:, c]
        out[:, rest] = np.where(z[:, c:c + 1] > 0, z[:, pa] * sa, z[:, pb] * sb)
        return out
    return f


def world(seed, n):
    """v2's world construction (same entity order, chains, starts and told rows) with family rules."""
    P = int(round(np.log2(n)))
    assert 2 ** P == n
    g = np.random.default_rng(seed * 10 + n)
    bits = ((np.arange(n)[:, None] >> np.arange(P)) & 1).astype(float)
    z = (2 * bits - 1)[g.permutation(n)]                         # same first draw as V2._features
    index = {tuple(row): i for i, row in enumerate(z.astype(int))}

    def as_rel(images):
        m = np.zeros((n, n), bool)
        for img in images:
            cols = np.array([index[tuple(row)] for row in img.astype(int)])
            assert len(set(cols.tolist())) == n, 'map is not a bijection'
            m[np.arange(n), cols] = True
        return m
    rels, kinds = [], []
    for fam in MAP_FAM:
        rels.append(as_rel([rule(g, P, fam)(z)])); kinds.append('map')
    for fam in SET_FAM:
        rels.append(as_rel([rule(g, P, fam)(z), rule(g, P, fam)(z)])); kinds.append('set')
    gc = np.random.default_rng(seed * 10 + n + 5)
    chains = {'map': [[int(x) for x in gc.integers(0, MI.N_MAPS, MI.MAP_DEPTH)] for _ in range(MI.N_CHAINS)],
              'set': [[int(x) for x in MI.N_MAPS + gc.integers(0, MI.N_SETS, MI.SET_DEPTH)]
                      for _ in range(MI.N_CHAINS)]}
    starts = {k: [np.sort(gc.choice(n, min(n, MI.N_READ), replace=False)) for _ in range(MI.N_CHAINS)] for k in chains}
    gt = np.random.default_rng(seed * 10 + n + 9)
    told = np.ones((len(rels), n), bool)
    for r in range(len(rels)):
        told[r, gt.permutation(n)[:int(round(MI.UNTOLD * n))]] = False
    return torch.tensor(np.stack(rels)), kinds, chains, starts, torch.tensor(told)


V2._world = world                                                 # MI.world (V2.world) wraps this and sets features
_run, _summarize = V4.run, V4.summarize


def run(job):
    key, res, rt = _run(job)
    R, kinds, _, _, told = MI.world(job[1], V4.N)
    R, told = R.to(MI.DEV), told.to(MI.DEV)
    ck = torch.load(MI.ROOT / res['checkpoint']['file'])
    heads = MI.Heads(V4.N, R.shape[0], 0)
    heads.load_state_dict(ck['heads'])
    pred = MI.Predictor(R.shape[0], 0)
    pred.load_state_dict(ck['pred'])
    heads, pred = heads.to(MI.DEV), pred.to(MI.DEV)
    res['by_family'] = {}
    for fam in FAMILIES:
        sel = torch.tensor([x == fam for x in FAMILY], device=MI.DEV)[:, None]
        res['by_family'][fam] = {'untold': V4.fusion(heads, pred, R, ~told & sel, kinds),
                                 'told': V4.fusion(heads, pred, R, told & sel, kinds)}
    print(key, {f: {w: round(v['untold'][f'{w}_map_exact'], 3) for w in ('heads', 'snap', 'sum')}
                for f, v in res['by_family'].items()}, flush=True)
    return key, res, rt


def summarize(results):
    out = _summarize(results)
    fm = lambda v: float(np.mean(v))
    keys = sorted(results)
    fam = {}
    for f in FAMILIES:
        c = {}
        for part in ('untold', 'told'):
            for k in results[keys[0]]['by_family'][f][part]:
                c[f'{k}_{part}'] = [results[q]['by_family'][f][part][k] for q in keys]
        rd = {}
        for who, name in (('heads', 'heads'), ('snap', 'predictor')):
            told_ok = [x >= 0.99 for x in c[f'{who}_map_exact_told']]
            un = c[f'{who}_map_exact_untold']
            rd[f'{name} handles'] = sum(a and b >= 0.90 for a, b in zip(told_ok, un)) >= min(2, len(keys))
            m = fm(un)
            rd[f'{name} reading'] = ('learns' if m >= 0.5 else
                                     'memorises' if fm(c[f'{who}_map_exact_told']) >= 0.99 and m <= 0.10 else 'partial')
            rd[f'{name} untold map exact'] = m
            rd[f'{name} untold set f1'] = fm(c[f'{who}_set_f1_untold'])
        rd['sum untold map exact'] = fm(c['sum_map_exact_untold'])
        rd['either untold map exact'] = fm(c['either_map_exact_untold'])
        rd['sum beats both'] = sum(s >= max(a, b) + 0.02 for s, a, b in zip(
            c['sum_map_exact_untold'], c['snap_map_exact_untold'], c['heads_map_exact_untold'])) >= min(2, len(keys))
        fam[f] = {'cells': c, 'readings': rd}
    out['by_family'] = fam
    out['readings']['by family'] = {f: v['readings'] for f, v in fam.items()}
    return out


V4.run, V4.summarize = run, summarize

if __name__ == '__main__':
    V4.main()
    p = f'{V4.REPORT}-runtime.json'
    rt = json.load(open(p))
    rt['v5_runner_sha256'] = MI.nc.sha256(__file__)
    rt['note'] = 'runner_sha256 is the v4 runner this wrapper patches; v5_runner_sha256 is this file'
    DUR.atomic_write(p, json.dumps(rt, sort_keys=True, indent=1).encode())
