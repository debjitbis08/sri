"""Pillar 3: base prior + layout-invariant scoped residual overrides (flat open-addressed numeric table).

Keys never contain coordinates or map hashes: key = mix64(scope, role, prototype attribute hash, op), where
  role SURFACE = prototype of the entity the focal moves onto, role LOCUS = prototype of the entity the focal
  stands on, role PORTAL / HAZARD = prototype of a pad / of a terminal cell; op = canonical operator column
  (ANY_OP = any translation; DISC_MAP rows add the canonical state to the op field).
Modes learned from a single contradiction (S >= 1 => w_prior = exp(-2 S) / (1 + n) <= 0.068 < 0.5):
  BLOCK        predicted passable translation yielded delta = 0
  SLIDE        moving onto prototype pi along d continues collinearly while on pi and the next cell is free
  LINEAR_FRAME realized unit displacement = alpha * d (stored in the predicted-motion frame, alpha = val[0])
  OP_SUB       the realized effect equals canonical operator c' (val[0]) from the same state
               (covers turn-direction and polarity inversions for every state at once)
  DISC_MAP     discrete action at the locus maps canonical state w to val[0] (no operator reproduces it)
  PORTAL       stepping onto a pad with hash h_pad lands on the entity with hash h_exit (val[0])
  HAZARD       entering the prototype ended the episode in failure
K.2 roles for coordinate-free scopes (keys use the focal *state* hash, never a position or a map):
  STATE        role R_STATE, mode DISC_MAP: canonical operator op from the state with hash h leads to the state with
               hash val[0] (modular wraps, barriers: transition exceptions no alignment row explains)
  VALUE        role R_VALUE, mode VALUE: the payout of canonical action op at the state with hash h; vf holds the
               running mean of the real payouts, and the planner uses
               r_eff = w_prior r_canon + (1 - w_prior) vf,  w_prior = exp(-2 S) / (1 + n)
               (canonical reward weights are never touched by these rows)
K.3 role for multi-entity side effects:
  COUPLED      role R_COUPLED, mode COUPLED: key (scope, hash(partner prototype pi_1, carried prototype pi_c), op);
               applying op to pi_1 while carrying pi_c also moves a distinct entity of prototype hash pi_2 (val[0]) to
               the state with prototype hash val[1]; vf = 1 marks a hazard (the new state ends progress, e.g. SEALED).
               The planner applies these rows directly to ent_st; the canonical effect model is never modified.
Only the episode table may hold coordinate-keyed rows (EXACT: packed position in -> position out), the
fallback for a non-local jump that lands on bare floor; it is cleared at every episode reset.
"""

from __future__ import annotations

import math

import numpy as np

from .state import mix64

OVR_CAP = 1024
ALPHA = 2.0
TAU0 = 1.0
ANY_OP = -1
R_SURFACE, R_LOCUS, R_PORTAL, R_HAZARD, R_EXACT, R_STATE, R_VALUE, R_COUPLED = range(8)
M_NONE, M_BLOCK, M_SLIDE, M_LINEAR, M_OPSUB, M_DISC, M_PORTAL, M_HAZARD, M_EXACT, M_VALUE, M_COUPLED = range(11)
F_MODE, F_SCOPE, F_ROLE, F_OP, F_CONS = range(5)


class OverrideTable:
    def __init__(self) -> None:
        self.key = np.zeros(OVR_CAP, dtype=np.int64)
        self.meta = np.zeros((OVR_CAP, 5), dtype=np.int64)  # mode, scope, role, op, consistent
        self.proto = np.zeros(OVR_CAP, dtype=np.int64)  # prototype attribute hash (or packed position for EXACT)
        self.val = np.zeros((OVR_CAP, 2), dtype=np.int64)
        self.n = np.zeros(OVR_CAP, dtype=np.float64)
        self.S = np.zeros(OVR_CAP, dtype=np.float64)
        self.vf = np.zeros(OVR_CAP, dtype=np.float64)  # running mean payout (VALUE rows)
        self.count = np.zeros(1, dtype=np.int64)
        self.dropped = np.zeros(1, dtype=np.int64)
        self.version = np.zeros(1, dtype=np.int64)

    def clear(self) -> None:
        for a in (self.key, self.meta, self.proto, self.val, self.n, self.S, self.vf, self.count):
            a[...] = 0
        self.version[0] += 1

    @staticmethod
    def kfor(scope: int, role: int, proto: int, op: int) -> int:
        return mix64(mix64(mix64(int(scope) * 7919 + int(role) + 1) ^ int(proto)) ^ (int(op) + 1_000_003))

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

    def active(self, i: int) -> bool:
        return i >= 0 and self.w_prior(i) < 0.5

    def lookup(self, scope: int, role: int, proto: int, op: int) -> int:
        i = self.find(self.kfor(scope, role, proto, op))
        return i if self.active(i) else -1

    def record(self, scope: int, role: int, proto: int, op: int, mode: int, v0: int, v1: int, surprise: bool) -> bool:
        """Create on surprise, update when present. Returns True if the active prediction changed."""
        key = self.kfor(scope, role, proto, op)
        i = self.find(key)
        if i < 0 and not surprise:
            return False
        if i < 0:
            i = self._slot(key)
            if i < 0 or int(self.count[0]) >= OVR_CAP - 1:
                self.dropped[0] += 1
                return False
            self.key[i] = key
            self.meta[i] = (mode, scope, role, op, 1)
            self.proto[i] = proto
            self.val[i] = (v0, v1)
            self.count[0] += 1
        before = (self.active(i), int(self.meta[i, F_MODE]), int(self.val[i, 0]), int(self.meta[i, F_CONS]))
        if self.n[i] > 0 and (int(self.meta[i, F_MODE]) != mode or int(self.val[i, 0]) != v0 or int(self.val[i, 1]) != v1):
            self.meta[i, F_CONS] = 0
            self.meta[i, F_MODE] = mode
            self.val[i] = (v0, v1)
        self.n[i] += 1.0
        if surprise:
            self.S[i] += 1.0
        after = (self.active(i), int(self.meta[i, F_MODE]), int(self.val[i, 0]), int(self.meta[i, F_CONS]))
        if before != after:
            self.version[0] += 1
            return True
        return False

    def record_value(self, scope: int, proto: int, op: int, r: float, surprise: bool) -> bool:
        """VALUE row: created on a contradiction, updated (running mean of real payouts) while present."""
        key = self.kfor(scope, R_VALUE, proto, op)
        i = self.find(key)
        if i < 0 and not surprise:
            return False
        if i < 0:
            i = self._slot(key)
            if i < 0 or int(self.count[0]) >= OVR_CAP - 1:
                self.dropped[0] += 1
                return False
            self.key[i] = key
            self.meta[i] = (M_VALUE, scope, R_VALUE, op, 1)
            self.proto[i] = proto
            self.count[0] += 1
        self.vf[i] = (self.vf[i] * self.n[i] + float(r)) / (self.n[i] + 1.0)
        self.n[i] += 1.0
        if surprise:
            self.S[i] += 1.0
        self.version[0] += 1
        return True

    @staticmethod
    def pair_hash(h_partner: int, h_carry: int) -> int:
        k = mix64(mix64(int(h_partner) + 17) ^ (int(h_carry) * 3 + 1))
        return k if k != 0 else 1

    def record_coupled(self, scope: int, h_partner: int, h_carry: int, op: int, h_target: int, h_new: int,
                       hazard: bool, surprise: bool) -> bool:
        """COUPLED row: created on a side-effect surprise, updated while present (a different side effect on the
        same key marks the row inconsistent and keeps the latest one)."""
        ph = self.pair_hash(h_partner, h_carry)
        changed = self.record(scope, R_COUPLED, ph, op, M_COUPLED, int(h_target), int(h_new), surprise)
        i = self.find(self.kfor(scope, R_COUPLED, ph, op))
        if i >= 0:
            hz = 1.0 if hazard else 0.0
            if float(self.vf[i]) != hz:
                self.vf[i] = hz
                self.version[0] += 1
                changed = True
        return changed

    def coupled_rows(self, scope: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(pair hash, op, target prototype hash, new prototype hash, hazard) of every active COUPLED row."""
        idx = np.asarray([i for i in self.scope_rows(scope).tolist() if int(self.meta[i, F_ROLE]) == R_COUPLED],
                         dtype=np.int64)
        return self.proto[idx], self.meta[idx, F_OP], self.val[idx, 0], self.val[idx, 1], self.vf[idx] > 0.5

    def value_rows(self, scope: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(state hash, op, mean payout, w_prior) of every VALUE row of the scope."""
        m = (self.key != 0) & (self.meta[:, F_SCOPE] == scope) & (self.meta[:, F_ROLE] == R_VALUE)
        idx = np.flatnonzero(m)
        w = np.exp(-ALPHA * self.S[idx]) * TAU0 / (TAU0 + self.n[idx])
        return self.proto[idx], self.meta[idx, F_OP], self.vf[idx], w

    def state_rows(self, scope: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(state hash, op, next state hash) of every active STATE row of the scope."""
        idx = np.asarray([i for i in self.scope_rows(scope).tolist() if int(self.meta[i, F_ROLE]) == R_STATE], dtype=np.int64)
        return self.proto[idx], self.meta[idx, F_OP], self.val[idx, 0]

    def scope_rows(self, scope: int) -> np.ndarray:
        m = (self.key != 0) & (self.meta[:, F_SCOPE] == scope)
        idx = np.flatnonzero(m)
        w = np.exp(-ALPHA * self.S[idx]) * TAU0 / (TAU0 + self.n[idx])
        return idx[w < 0.5]

    def arrays(self) -> list[np.ndarray]:
        return [self.key, self.meta, self.proto, self.val, self.n, self.S, self.vf, self.count, self.dropped]

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
        self.version[0] += 1


def dense_tables(tabs: list, scope: int, p_key: np.ndarray, n_protos: int, ncols: int, nst: int) -> tuple[np.ndarray, ...]:
    """Per-prototype override arrays for the planner (later tables take precedence over earlier ones).

    Returns surf_mode[P, NC + 1] (last column = ANY_OP), loc_mode[P, NC], loc_val[P, NC],
    disc_map[P, NC, M] (-1 = none), portal_exit[P] (exit hash, 0 = none), hazard[P], consistent[P].
    """
    P = p_key.shape[0]
    surf = np.zeros((P, ncols + 1), dtype=np.int64)
    loc = np.zeros((P, ncols), dtype=np.int64)
    locv = np.zeros((P, ncols), dtype=np.int64)
    disc = np.full((P, ncols, max(nst, 1)), -1, dtype=np.int64)
    portal = np.zeros(P, dtype=np.int64)
    hazard = np.zeros(P, dtype=bool)
    cons = np.ones(P, dtype=bool)
    for tab in tabs:
        for i in tab.scope_rows(scope).tolist():
            role = int(tab.meta[i, F_ROLE])
            if role == R_EXACT or role == R_STATE or role == R_VALUE or role == R_COUPLED:
                continue
            hit = np.flatnonzero(p_key[1:n_protos] == int(tab.proto[i]))
            if hit.size == 0:
                continue
            k = int(hit[0]) + 1
            mode, op = int(tab.meta[i, F_MODE]), int(tab.meta[i, F_OP])
            if int(tab.meta[i, F_CONS]) == 0:
                cons[k] = False
            if role == R_SURFACE:
                col = ncols if op == ANY_OP else op
                if 0 <= col <= ncols:
                    surf[k, col] = mode
            elif role == R_LOCUS:
                if mode == M_DISC:
                    c, w = op % 64, op // 64 - 1
                    if 0 <= c < ncols and 0 <= w < disc.shape[2]:
                        disc[k, c, w] = int(tab.val[i, 0])
                elif 0 <= op < ncols:
                    loc[k, op] = mode
                    locv[k, op] = int(tab.val[i, 0])
            elif role == R_PORTAL:
                portal[k] = int(tab.val[i, 0])
            elif role == R_HAZARD:
                hazard[k] = True
    return surf, loc, locv, disc, portal, hazard, cons


def exact_rows(tab: OverrideTable, scope: int) -> np.ndarray:
    """Episode-local coordinate rows: int64[m, 2] (packed position in, packed position out)."""
    idx = [i for i in tab.scope_rows(scope).tolist() if int(tab.meta[i, F_ROLE]) == R_EXACT]
    if not idx:
        return np.zeros((0, 2), dtype=np.int64)
    ii = np.asarray(idx, dtype=np.int64)
    return np.stack([tab.proto[ii], tab.val[ii, 0]], axis=1)
