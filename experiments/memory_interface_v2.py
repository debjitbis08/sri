"""Frozen contract: docs/memory-interface-v2.md. Memory interface v1's interfaces and reads on a world where every
relation is an exact rule over observed entity features, with entity codes computed from those features.

Entities are all 2^P sign vectors (P = 6, 8, 10 for n = 64, 256, 1024). A `map` relation is a signed permutation of
the features: j = T(i) with z_j = S Pi z_i (a bijection of the cube). A `set` relation is the union of two maps
(two answers per source). Entity codes are E = enc(z), a 2-layer ReLU encoder (P -> 128 -> d) trained with the heads
(a sense), instead of v1's free per-entity codes. Memory keys are the trained encoder's codes, frozen. Everything else
(predictor, untold rows, chains, arms, readings) is v1's runner.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v2
       (EV_SMOKE=1 for the smoke run)
"""
import os

import numpy as np
import torch

from experiments import memory_interface as MI

MI.NAME = 'memory-interface-v2' + ('-smoke' if MI.SMOKE else '')
MI.CONTRACT = MI.ROOT / 'docs/memory-interface-v2.md'
MI.RUNS, MI.REPORT = MI.ROOT / 'runs' / MI.NAME, MI.ROOT / 'reports' / MI.NAME
MI.SEEDS = (528,) if MI.SMOKE else (529, 530, 531, 532)


def signed_perm(g, P):
    return g.permutation(P), g.choice([-1., 1.], size=P)


def apply(z, sp):
    perm, sign = sp
    return z[:, perm] * sign


def world(seed, n):
    P = int(round(np.log2(n)))
    assert 2 ** P == n
    g = np.random.default_rng(seed * 10 + n)
    bits = ((np.arange(n)[:, None] >> np.arange(P)) & 1).astype(float)
    z = 2 * bits - 1
    z = z[g.permutation(n)]                                     # entity order unrelated to features
    index = {tuple(row): i for i, row in enumerate(z.astype(int))}
    def as_rel(images):
        m = np.zeros((n, n), bool)
        for img in images:
            cols = np.array([index[tuple(row)] for row in img.astype(int)])
            m[np.arange(n), cols] = True
        return m
    rels, kinds = [], []
    for _ in range(MI.N_MAPS):
        rels.append(as_rel([apply(z, signed_perm(g, P))])); kinds.append('map')
    for _ in range(MI.N_SETS):
        rels.append(as_rel([apply(z, signed_perm(g, P)), apply(z, signed_perm(g, P))])); kinds.append('set')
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


class SenseHeads(MI.Heads):
    """Two-way heads whose entity codes come from the observed features through a learned encoder."""

    def __init__(self, n, n_rel, seed):
        super().__init__(n, n_rel, seed)
        del self._parameters['E']
        g = torch.Generator().manual_seed(seed + 31)
        rn = lambda *s_: torch.randn(*s_, generator=g)
        P = Z_CURRENT.shape[1]
        self.register_buffer('z', Z_CURRENT.clone())
        self.e1, self.e2 = torch.nn.Parameter(rn(P, 128) / P ** .5), torch.nn.Parameter(rn(128, MI.D) / 128 ** .5)
        self.eb1, self.eb2 = torch.nn.Parameter(torch.zeros(128)), torch.nn.Parameter(torch.zeros(MI.D))

    @property
    def E(self):
        return torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2


Z_CURRENT = None
_world = world


def world(seed, n):
    """As above, and records the entity features for the encoder (one task per worker process)."""
    global Z_CURRENT
    out = _world(seed, n)
    Z_CURRENT = _features(seed, n)
    return out


def _features(seed, n):
    P = int(round(np.log2(n)))
    g = np.random.default_rng(seed * 10 + n)
    bits = ((np.arange(n)[:, None] >> np.arange(P)) & 1).astype(float)
    return torch.tensor((2 * bits - 1)[g.permutation(n)], dtype=torch.float32)


MI.world = world
MI.Heads = SenseHeads

if __name__ == '__main__':
    MI.main()
