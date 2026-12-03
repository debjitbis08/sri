"""Pillar 3: base prior + scoped residual override (flat open-addressed numeric table).

Two locus levels share one table layout:
  level 1 (exact):  key (scope, layout hash, planner state, action) -> realized (next cell, next slot)
  level 2 (class):  key (scope, prototype, motion kind) -> realized effect expressed in the frame of the
                    predicted motion: translate (along, lateral, ego kept), rotate (relative turn factor).
Prior weight   w_prior = exp(-alpha * S) * tau0 / (tau0 + n)   (alpha = 2, tau0 = 1);
the realized effect takes control where w_prior < 0.5. One deterministic contradiction (S = n = 1) gives
w_prior = 0.5 e^-2 ~ 0.068. A level-2 class whose realizations disagree, or move more than one cell
(slides, teleports), is *unreliable*: its edges keep the prior prediction but carry the uncertainty cost.
The canonical bank and the weights are never touched by overrides.
"""

from __future__ import annotations

import math

import numpy as np

from .state import mix64

OVR_CAP = 1024
ALPHA = 2.0
TAU0 = 1.0
MK_TRANSLATE = 0
MK_ROTATE = 1
F_LEVEL, F_SCOPE, F_CTX, F_STATE, F_ACT = range(5)


class OverrideTable:
    def __init__(self) -> None:
        self.key = np.zeros(OVR_CAP, dtype=np.int64)
        self.meta = np.zeros((OVR_CAP, 5), dtype=np.int64)
        self.out = np.zeros((OVR_CAP, 3), dtype=np.int64)
        self.n = np.zeros(OVR_CAP, dtype=np.float64)
        self.S = np.zeros(OVR_CAP, dtype=np.float64)
        self.flags = np.zeros((OVR_CAP, 2), dtype=np.int64)  # consistent, nonlocal
        self.count = np.zeros(1, dtype=np.int64)
        self.dropped = np.zeros(1, dtype=np.int64)
        self.version = 0

    def clear(self) -> None:
        for a in (self.key, self.meta, self.out, self.n, self.S, self.flags, self.count):
            a[...] = 0
        self.version += 1

    @staticmethod
    def k1(scope: int, layout: int, state: int, act: int) -> int:
        return mix64(mix64(mix64(mix64(1 * 7919 + scope) ^ layout) ^ state) ^ (act + 17))

    @staticmethod
    def k2(scope: int, proto: int, mk: int) -> int:
        return mix64(mix64(mix64(2 * 7919 + scope) ^ (proto + 101)) ^ (mk + 3))

    def find(self, key: int) -> int:
        i = int(np.uint64(key & ((1 << 64) - 1)) % np.uint64(OVR_CAP))
        for _ in range(OVR_CAP):
            k = int(self.key[i])
            if k == key:
                return i
            if k == 0:
                return -1
            i = (i + 1) % OVR_CAP
        return -1

    def _slot(self, key: int) -> int:
        i = int(np.uint64(key & ((1 << 64) - 1)) % np.uint64(OVR_CAP))
        for _ in range(OVR_CAP):
            k = int(self.key[i])
            if k == key or k == 0:
                return i
            i = (i + 1) % OVR_CAP
        return -1

    def w_prior(self, i: int) -> float:
        return math.exp(-ALPHA * float(self.S[i])) * TAU0 / (TAU0 + float(self.n[i]))

    def record_exact(self, scope: int, layout: int, state: int, act: int, nxt_cell: int, nxt_slot: int,
                     surprise: bool, nonlocal_: bool) -> bool:
        """Level 1: created on surprise, updated whenever it exists. Returns True if the table changed."""
        key = self.k1(scope, layout, state, act)
        i = self.find(key)
        if i < 0 and not surprise:
            return False
        if i < 0:
            i = self._slot(key)
            if i < 0 or int(self.count[0]) >= OVR_CAP - 1:
                self.dropped[0] += 1
                return False
            self.key[i] = key
            self.meta[i] = (1, scope, layout, state, act)
            self.flags[i] = (1, int(nonlocal_))
            self.count[0] += 1
        before = (float(self.w_prior(i)) < 0.5, int(self.out[i, 0]), int(self.out[i, 1]))
        if self.n[i] > 0 and (int(self.out[i, 0]) != nxt_cell or int(self.out[i, 1]) != nxt_slot):
            self.flags[i, 0] = 0
        self.out[i] = (nxt_cell, nxt_slot, 0)
        self.flags[i, 1] = int(nonlocal_)
        self.n[i] += 1.0
        if surprise:
            self.S[i] += 1.0
        after = (float(self.w_prior(i)) < 0.5, nxt_cell, nxt_slot)
        changed = before != after
        if changed:
            self.version += 1
        return changed

    def record_class(self, scope: int, proto: int, mk: int, rel: tuple, surprise: bool, nonlocal_: bool) -> bool:
        key = self.k2(scope, proto, mk)
        i = self.find(key)
        if i < 0:
            i = self._slot(key)
            if i < 0 or int(self.count[0]) >= OVR_CAP - 1:
                self.dropped[0] += 1
                return False
            self.key[i] = key
            self.meta[i] = (2, scope, proto, mk, -1)
            self.out[i] = rel
            self.flags[i] = (1, int(nonlocal_))
            self.count[0] += 1
        before = (float(self.w_prior(i)) < 0.5, int(self.flags[i, 0]), int(self.flags[i, 1]))
        if self.n[i] > 0 and tuple(int(v) for v in self.out[i]) != tuple(int(v) for v in rel):
            self.flags[i, 0] = 0
        if nonlocal_:
            self.flags[i, 1] = 1
        self.n[i] += 1.0
        if surprise:
            self.S[i] += 1.0
        after = (float(self.w_prior(i)) < 0.5, int(self.flags[i, 0]), int(self.flags[i, 1]))
        changed = before != after
        if changed:
            self.version += 1
        return changed

    def active_exact(self, scope: int, layout: int) -> np.ndarray:
        m = (self.key != 0) & (self.meta[:, F_LEVEL] == 1) & (self.meta[:, F_SCOPE] == scope) & (self.meta[:, F_CTX] == layout)
        idx = np.flatnonzero(m)
        w = np.exp(-ALPHA * self.S[idx]) * TAU0 / (TAU0 + self.n[idx])
        return idx[w < 0.5]

    def active_class(self, scope: int) -> np.ndarray:
        m = (self.key != 0) & (self.meta[:, F_LEVEL] == 2) & (self.meta[:, F_SCOPE] == scope)
        idx = np.flatnonzero(m)
        w = np.exp(-ALPHA * self.S[idx]) * TAU0 / (TAU0 + self.n[idx])
        return idx[w < 0.5]

    def arrays(self) -> list[np.ndarray]:
        return [self.key, self.meta, self.out, self.n, self.S, self.flags, self.count, self.dropped]

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
        self.version += 1
