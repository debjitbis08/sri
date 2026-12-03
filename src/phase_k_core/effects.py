"""Kinematic knowledge: protected canonical bank, per-scope empirical tables and alignments.

A *scope* is identified by the numeric hash of its sorted raw action ids. Inside a scope:
  * ego slots index the focal's discrete-attribute hashes in order of appearance;
  * prototypes index cell-entity attribute hashes (with their attribute-pair codes for features);
  * `emp_*` is the empirical table (a, e) -> (next slot, displacement) built from clean observations;
  * an aligned scope holds a version space against one canonical bank entry (align.py).
The canonical bank stores complete tables (next[c, eps], disp[c, eps]) in their own canonical frame plus
operator signatures; it is written once per new schema (S1 completion) and is read-only otherwise, except
under the `destructive` control, which overwrites it from surprises.
"""

from __future__ import annotations

import numpy as np

from . import align as AL
from .state import A_MAX, E_MAX, EPH, PAIR_CAP, PROTO_CAP, SCOPE_CAP, hash_seq

CANON_CAP = 4


class Kinematics:
    def __init__(self) -> None:
        # canonical bank
        self.c_n = np.zeros(1, dtype=np.int64)
        self.c_nact = np.zeros(CANON_CAP, dtype=np.int64)
        self.c_next = np.full((CANON_CAP, A_MAX, E_MAX), -1, dtype=np.int64)
        self.c_disp = np.zeros((CANON_CAP, A_MAX, E_MAX, 2), dtype=np.int64)
        self.c_sig = np.zeros((CANON_CAP, A_MAX, AL.SIG_DIM), dtype=np.float64)
        self.c_J = np.zeros((CANON_CAP, A_MAX, A_MAX, AL.J_DIM), dtype=np.float64)
        self.c_version = np.zeros(1, dtype=np.int64)  # bumped on every bank write or overwrite
        self.s_tried = np.full(SCOPE_CAP, -1, dtype=np.int64)  # bank version of the scope's last alignment attempt
        # scopes
        self.s_n = np.zeros(1, dtype=np.int64)
        self.s_key = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.s_nact = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.s_raw = np.zeros((SCOPE_CAP, A_MAX), dtype=np.int64)
        self.s_ego = np.zeros((SCOPE_CAP, E_MAX), dtype=np.int64)
        self.s_nego = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.emp_next = np.full((SCOPE_CAP, A_MAX, E_MAX), -1, dtype=np.int64)
        self.emp_disp = np.zeros((SCOPE_CAP, A_MAX, E_MAX, 2), dtype=np.int64)
        self.emp_n = np.zeros((SCOPE_CAP, A_MAX, E_MAX), dtype=np.int64)
        self.emp_bad = np.zeros((SCOPE_CAP, A_MAX, E_MAX), dtype=np.int64)
        self.s_canon = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self.vs_alive = np.zeros((SCOPE_CAP, AL.NF), dtype=np.uint8)
        self.vs_cand = np.zeros((SCOPE_CAP, AL.NF, A_MAX, A_MAX), dtype=np.uint8)
        self.vs_seen = np.zeros((SCOPE_CAP, A_MAX), dtype=np.uint8)
        self.vs_steps = np.zeros(SCOPE_CAP, dtype=np.int64)  # clean observations consumed until complete
        self.vs_done = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.p_key = np.zeros((SCOPE_CAP, PROTO_CAP), dtype=np.int64)
        self.p_pairs = np.zeros((SCOPE_CAP, PROTO_CAP, PAIR_CAP), dtype=np.int64)
        self.p_n = np.ones(SCOPE_CAP, dtype=np.int64)  # prototype 0 = empty cell
        self._tables: list = [None] * CANON_CAP  # derived frame tables (recomputed, never persisted)

    # ------------------------------------------------------------------ scope / slot / prototype indexing
    def find_scope(self, raw: np.ndarray) -> int:
        key = hash_seq(raw)
        hit = np.flatnonzero(self.s_key[: int(self.s_n[0])] == key)
        return int(hit[0]) if hit.size else -1

    def add_scope(self, raw: np.ndarray, ephemeral: bool) -> int:
        if ephemeral or int(self.s_n[0]) >= EPH:
            s = EPH
        else:
            s = int(self.s_n[0])
            self.s_n[0] += 1
        self.reset_scope(s)
        self.s_key[s] = hash_seq(raw)
        self.s_nact[s] = min(A_MAX, raw.size)
        self.s_raw[s, : self.s_nact[s]] = raw[:A_MAX]
        return s

    def reset_scope(self, s: int) -> None:
        self.s_key[s] = 0
        self.s_nact[s] = 0
        self.s_raw[s] = 0
        self.s_ego[s] = 0
        self.s_nego[s] = 0
        self.emp_next[s] = -1
        self.emp_disp[s] = 0
        self.emp_n[s] = 0
        self.emp_bad[s] = 0
        self.s_canon[s] = -1
        self.s_tried[s] = -1
        self.vs_alive[s] = 0
        self.vs_cand[s] = 0
        self.vs_seen[s] = 0
        self.vs_steps[s] = 0
        self.vs_done[s] = 0
        self.p_key[s] = 0
        self.p_pairs[s] = 0
        self.p_n[s] = 1

    def ego_slot(self, s: int, h: int) -> int:
        n = int(self.s_nego[s])
        hit = np.flatnonzero(self.s_ego[s, :n] == h)
        if hit.size:
            return int(hit[0])
        if n >= E_MAX:
            return -1
        self.s_ego[s, n] = h
        self.s_nego[s] = n + 1
        return n

    def proto(self, s: int, h: int, pairs: np.ndarray) -> int:
        if h == 0:
            return 0
        n = int(self.p_n[s])
        hit = np.flatnonzero(self.p_key[s, 1:n] == h)
        if hit.size:
            return int(hit[0]) + 1
        if n >= PROTO_CAP:
            return PROTO_CAP - 1
        self.p_key[s, n] = h
        self.p_pairs[s, n] = pairs
        self.p_n[s] = n + 1
        return n

    # ------------------------------------------------------------------ canonical bank
    def tables(self, c: int) -> tuple[np.ndarray, np.ndarray]:
        t = self._tables[c]
        if t is None:
            t = AL.frame_tables(self.c_next[c], self.c_disp[c], int(self.c_nact[c]))
            self._tables[c] = t
        return t

    def invalidate_tables(self) -> None:
        self._tables = [None] * CANON_CAP

    def emp_complete(self, s: int) -> bool:
        na = int(self.s_nact[s])
        return bool(int(self.s_nego[s]) == E_MAX and np.all(self.emp_n[s, :na] > 0) and np.all(self.emp_bad[s, :na] == 0))

    def write_canon(self, s: int) -> int:
        if int(self.c_n[0]) >= CANON_CAP:
            return -1
        c = int(self.c_n[0])
        na = int(self.s_nact[s])
        self.c_nact[c] = na
        self.c_next[c] = self.emp_next[s]
        self.c_disp[c] = self.emp_disp[s]
        known = np.zeros((A_MAX, E_MAX), dtype=bool)
        known[:na] = True
        self.c_sig[c], self.c_J[c] = AL.signatures(self.c_next[c], self.c_disp[c], known, na)
        self.c_n[0] = c + 1
        self.c_version[0] += 1
        self._tables[c] = None
        return c

    # ------------------------------------------------------------------ version space
    def start_alignment(self, s: int, c: int) -> None:
        self.s_canon[s] = c
        self.vs_alive[s] = 1
        self.vs_cand[s] = 0
        self.vs_cand[s, :, :, : int(self.c_nact[c])] = 1
        self.vs_seen[s] = 0
        self.vs_steps[s] = 0
        self.vs_done[s] = 0
        na = int(self.s_nact[s])
        for a in range(na):
            for e in range(E_MAX):
                if self.emp_n[s, a, e] > 0 and self.emp_bad[s, a, e] == 0:
                    self.vs_update(s, a, e, int(self.emp_next[s, a, e]), self.emp_disp[s, a, e])

    def vs_update(self, s: int, a: int, e: int, e2: int, d: np.ndarray) -> None:
        c = int(self.s_canon[s])
        P_next, P_disp = self.tables(c)
        AL.vs_observe(self.vs_alive[s], self.vs_cand[s], self.vs_seen[s], P_next, P_disp, a, e, e2, d, int(self.c_nact[c]))
        if self.vs_done[s] == 0:
            self.vs_steps[s] += 1

    def aligned(self, s: int) -> bool:
        return bool(self.s_canon[s] >= 0 and self.vs_alive[s].any())

    # ------------------------------------------------------------------ kinematic model for the planner
    def model(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(next[A,E], disp[A,E,2], known[A,E], n_distinct[A,E]) for scope s."""
        na = int(self.s_nact[s])
        if self.aligned(s):
            c = int(self.s_canon[s])
            P_next, P_disp = self.tables(c)
            nxt, disp, known, nd = AL.vs_predict(self.vs_alive[s], self.vs_cand[s], P_next, P_disp, na,
                                                 int(self.c_nact[c]), int(self.s_nego[s]))
            if self.vs_done[s] == 0 and known[:na].all():
                self.vs_done[s] = 1
            return nxt, disp, known, nd
        known = (self.emp_n[s] > 0) & (self.emp_bad[s] == 0)
        known[na:] = False
        nd = np.where(known, 1, 2).astype(np.int64)
        return self.emp_next[s].copy(), self.emp_disp[s].copy(), known, nd

    def observe(self, s: int, a: int, e: int, e2: int, d: np.ndarray, use_align: bool) -> None:
        """Record one clean observation (empirical table always; version space if aligned)."""
        if self.emp_n[s, a, e] > 0 and (int(self.emp_next[s, a, e]) != e2 or not np.array_equal(self.emp_disp[s, a, e], d)):
            self.emp_bad[s, a, e] += 1
        if self.emp_n[s, a, e] == 0:
            self.emp_next[s, a, e] = e2
            self.emp_disp[s, a, e] = d
        self.emp_n[s, a, e] += 1
        if use_align and self.s_canon[s] >= 0:
            self.vs_update(s, a, e, e2, d)

    def canonical_maps(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Representative (action map, slot -> canonical ego, D4 matrix) of an aligned scope."""
        c = int(self.s_canon[s])
        f, amap = AL.representative(self.vs_alive[s], self.vs_cand[s], int(self.s_nact[s]), int(self.c_nact[c]))
        perm, g = AL.frame_parts(max(f, 0))
        return amap, perm, g

    def overwrite_canon(self, s: int, a: int, e: int, e2: int, d: np.ndarray) -> bool:
        """Destructive control only: write a surprising transition into the shared canonical entry."""
        if not self.aligned(s):
            return False
        c = int(self.s_canon[s])
        amap, perm, g = self.canonical_maps(s)
        if amap[a] < 0 or e2 < 0 or e2 >= int(self.s_nego[s]):
            return False
        dc = np.rint(np.linalg.inv(g.astype(np.float64)) @ d.astype(np.float64)).astype(np.int64)
        self.c_next[c, amap[a], perm[e]] = perm[e2]
        self.c_disp[c, amap[a], perm[e]] = dc
        self.c_version[0] += 1
        self._tables[c] = None
        return True

    def arrays(self) -> list[np.ndarray]:
        return [self.c_n, self.c_nact, self.c_next, self.c_disp, self.c_sig, self.c_J, self.c_version, self.s_tried, self.s_n, self.s_key, self.s_nact,
                self.s_raw, self.s_ego, self.s_nego, self.emp_next, self.emp_disp, self.emp_n, self.emp_bad, self.s_canon,
                self.vs_alive, self.vs_cand, self.vs_seen, self.vs_steps, self.vs_done, self.p_key, self.p_pairs, self.p_n]

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
        self.invalidate_tables()
