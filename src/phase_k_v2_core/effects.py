"""Kinematic and effect knowledge: canonical bank, per-scope empirical tables, alignment hypotheses, effect slots.

A *scope* is identified by the numeric hash of its sorted raw action ids. Inside a scope:
  * discrete focal states index the focal's attribute hashes in order of appearance (no fixed count);
  * prototypes index entity attribute hashes (with their attribute-pair codes for features);
  * `emp_*` is the empirical table (a, u) -> (next state, displacement in R^d) from clean observations;
  * `obs_*` logs the clean observations consumed by the alignment filter, in order;
  * an aligned scope holds hypothesis rows (pi_A, pi_V) + Procrustes frames against one bank entry.
The canonical bank stores closed tables (T[c, u], Delta[c, u]) in their own frame, a null (identity)
column at index A_MAX, action classes and operator signatures. It is written when a scope's table is
closed (every observed state has every action observed and all successors are observed states) and is
read-only otherwise, except under the `destructive` control.
Effect slots are the contact patterns (focal moves k_f delta, partner moves k_p delta) discovered online.
"""

from __future__ import annotations

import numpy as np

from . import align as AL
from .state import A_MAX, D_MAX, EPH, M_MAX, PAIR_CAP, PROTO_CAP, SCOPE_CAP, hash_seq

CANON_CAP = 4
NC = A_MAX + 1
NULL = A_MAX
OBS_CAP = A_MAX * M_MAX
HC = 128  # hypothesis rows kept per scope
SLOT_CAP = 64


class Kinematics:
    def __init__(self) -> None:
        # canonical bank
        self.c_n = np.zeros(1, dtype=np.int64)
        self.c_meta = np.zeros((CANON_CAP, 4), dtype=np.int64)  # (n_actions, n_states, d, source scope)
        self.c_T = np.full((CANON_CAP, NC, M_MAX), -1, dtype=np.int64)
        self.c_D = np.zeros((CANON_CAP, NC, M_MAX, D_MAX))
        self.c_cls = np.zeros((CANON_CAP, A_MAX), dtype=np.int64)
        self.c_sig = np.zeros((CANON_CAP, A_MAX, AL.SIG_DIM))
        self.c_J = np.zeros((CANON_CAP, A_MAX, A_MAX, AL.J_DIM))
        self.c_version = np.zeros(1, dtype=np.int64)
        # scopes
        self.s_n = np.zeros(1, dtype=np.int64)
        self.s_key = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.s_meta = np.zeros((SCOPE_CAP, 3), dtype=np.int64)  # (n_actions, d, n_states)
        self.s_raw = np.zeros((SCOPE_CAP, A_MAX), dtype=np.int64)
        self.s_st = np.zeros((SCOPE_CAP, M_MAX), dtype=np.int64)
        self.emp_next = np.full((SCOPE_CAP, A_MAX, M_MAX), -1, dtype=np.int64)
        self.emp_disp = np.zeros((SCOPE_CAP, A_MAX, M_MAX, D_MAX), dtype=np.int64)
        self.emp_n = np.zeros((SCOPE_CAP, A_MAX, M_MAX), dtype=np.int64)
        self.emp_bad = np.zeros((SCOPE_CAP, A_MAX, M_MAX), dtype=np.int64)
        self.obs = np.zeros((SCOPE_CAP, OBS_CAP, 3), dtype=np.int64)  # (a, u, v)
        self.obs_d = np.zeros((SCOPE_CAP, OBS_CAP, D_MAX))
        self.obs_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        # alignment
        self.s_canon = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self.s_tried = np.full(SCOPE_CAP, -1, dtype=np.int64)  # bank version of the last alignment attempt
        self.s_aligned_at = np.full(SCOPE_CAP, -1, dtype=np.int64)  # obs count when predictions became complete
        self.hyp_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.hA = np.full((SCOPE_CAP, HC, A_MAX), -1, dtype=np.int16)
        self.hV = np.full((SCOPE_CAP, HC, M_MAX), -1, dtype=np.int16)
        self.hVi = np.full((SCOPE_CAP, HC, M_MAX), -1, dtype=np.int16)
        self.hQ = np.zeros((SCOPE_CAP, HC, D_MAX, D_MAX))
        self.hP = np.zeros((SCOPE_CAP, HC, D_MAX, D_MAX))
        self.s_PA = np.zeros((SCOPE_CAP, A_MAX, A_MAX + 1))
        self.s_trunc = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.cand_ok = np.ones((SCOPE_CAP, A_MAX, NC), dtype=np.uint8)  # canonical candidates still possible per raw action
        self.f_inv = np.zeros((SCOPE_CAP, PAIR_CAP), dtype=np.int64)  # focal attribute codes shared by every observed state
        self.f_inv_set = np.zeros(SCOPE_CAP, dtype=np.int64)
        # prototypes
        self.p_key = np.zeros((SCOPE_CAP, PROTO_CAP), dtype=np.int64)
        self.p_pairs = np.zeros((SCOPE_CAP, PROTO_CAP, PAIR_CAP), dtype=np.int64)
        self.p_n = np.ones(SCOPE_CAP, dtype=np.int64)  # prototype 0 = nothing
        self.p_seen = np.zeros((SCOPE_CAP, PROTO_CAP), dtype=np.uint8)  # the focal has tried to enter it
        # contact effect slots (global)
        self.sl = np.zeros((SLOT_CAP, 2), dtype=np.int64)  # (k_f, k_p)
        self.sl_n = np.zeros(1, dtype=np.int64)
        self.version = np.zeros(SCOPE_CAP, dtype=np.int64)  # model version per scope (cache key)
        self._model_key = None  # derived cache, never persisted
        self._model_val = None

    # ------------------------------------------------------------------ scope / state / prototype indexing
    def find_scope(self, raw: np.ndarray) -> int:
        key = hash_seq(raw)
        hit = np.flatnonzero(self.s_key[: int(self.s_n[0])] == key)
        if hit.size:
            return int(hit[0])
        return EPH if int(self.s_key[EPH]) == key else -1

    def add_scope(self, raw: np.ndarray, d: int, ephemeral: bool) -> int:
        if ephemeral or int(self.s_n[0]) >= EPH:
            s = EPH
        else:
            s = int(self.s_n[0])
            self.s_n[0] += 1
        self.reset_scope(s)
        self.s_key[s] = hash_seq(raw)
        na = min(A_MAX, raw.size)
        self.s_meta[s] = (na, int(d), 0)
        self.s_raw[s, :na] = raw[:A_MAX]
        return s

    def reset_scope(self, s: int) -> None:
        for arr, val in ((self.s_key, 0), (self.s_meta, 0), (self.s_raw, 0), (self.s_st, 0), (self.emp_next, -1),
                         (self.emp_disp, 0), (self.emp_n, 0), (self.emp_bad, 0), (self.obs, 0), (self.obs_d, 0),
                         (self.obs_n, 0), (self.s_canon, -1), (self.s_tried, -1), (self.s_aligned_at, -1),
                         (self.hyp_n, 0), (self.hA, -1), (self.hV, -1), (self.hVi, -1), (self.hQ, 0), (self.hP, 0),
                         (self.s_PA, 0), (self.s_trunc, 0), (self.cand_ok, 1), (self.f_inv, 0), (self.f_inv_set, 0), (self.p_key, 0), (self.p_pairs, 0), (self.p_seen, 0)):
            arr[s] = val
        self.p_n[s] = 1
        self.version[s] += 1

    def state_slot(self, s: int, h: int, create: bool) -> int:
        n = int(self.s_meta[s, 2])
        hit = np.flatnonzero(self.s_st[s, :n] == h)
        if hit.size:
            return int(hit[0])
        if not create or n >= M_MAX:
            return -1
        self.s_st[s, n] = h
        self.s_meta[s, 2] = n + 1
        self.version[s] += 1
        return n

    def proto(self, s: int, h: int, pairs: np.ndarray) -> int:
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

    def focal_invariant(self, s: int, pairs: np.ndarray, update: bool) -> np.ndarray:
        """Focal attribute codes present in every observed focal state of the scope (the focal's identity)."""
        if update:
            if int(self.f_inv_set[s]) == 0:
                self.f_inv[s] = pairs
                self.f_inv_set[s] = 1
            else:
                keep = np.isin(self.f_inv[s], pairs[pairs != 0]) & (self.f_inv[s] != 0)
                if not np.array_equal(keep, self.f_inv[s] != 0):
                    self.f_inv[s] = np.where(keep, self.f_inv[s], 0)
                    self.version[s] += 1
        return self.f_inv[s].copy() if int(self.f_inv_set[s]) else pairs.copy()

    def slot_of(self, kf: int, kp: int, create: bool) -> int:
        n = int(self.sl_n[0])
        hit = np.flatnonzero((self.sl[:n, 0] == kf) & (self.sl[:n, 1] == kp))
        if hit.size:
            return int(hit[0])
        if not create or n >= SLOT_CAP:
            return -1
        self.sl[n] = (kf, kp)
        self.sl_n[0] = n + 1
        return n

    # ------------------------------------------------------------------ empirical table
    def observe(self, s: int, a: int, u: int, v: int, dl: np.ndarray, use_align: bool) -> bool:
        """Record one clean observation. Returns True if the model changed."""
        if self.emp_n[s, a, u] > 0:
            same = int(self.emp_next[s, a, u]) == v and np.array_equal(self.emp_disp[s, a, u], dl)
            self.emp_n[s, a, u] += 1
            if not same:
                self.emp_bad[s, a, u] += 1
                self.version[s] += 1
            return not same
        self.emp_next[s, a, u] = v
        self.emp_disp[s, a, u] = dl
        self.emp_n[s, a, u] = 1
        k = int(self.obs_n[s])
        changed = True
        if k < OBS_CAP:
            self.obs[s, k] = (a, u, v)
            self.obs_d[s, k] = dl
            self.obs_n[s] = k + 1
            if use_align and self.s_canon[s] >= 0:
                before = self._vs_snapshot(s)
                self._vs_add(s, k)
                after = self._vs_snapshot(s)
                changed = not all(np.array_equal(x, y) for x, y in zip(before, after))
        if changed or not self.aligned(s):
            self.version[s] += 1
        return changed

    def _vs_snapshot(self, s: int) -> tuple:
        n = int(self.hyp_n[s])
        return (np.array([n]), self.hA[s, :n].copy(), self.hV[s, :n].copy(), self.hVi[s, :n].copy(),
                np.rint(self.hQ[s, :n] * 1e6), np.rint(self.hP[s, :n] * 1e6))

    def emp_closed(self, s: int) -> bool:
        na, _, ns = (int(x) for x in self.s_meta[s])
        if ns == 0:
            return False
        kn = (self.emp_n[s, :na, :ns] > 0) & (self.emp_bad[s, :na, :ns] == 0)
        return bool(kn.all() and np.all(self.emp_next[s, :na, :ns] < ns))

    # ------------------------------------------------------------------ canonical bank
    def write_canon(self, s: int) -> int:
        if int(self.c_n[0]) >= CANON_CAP:
            return -1
        c = int(self.c_n[0])
        na, d, ns = (int(x) for x in self.s_meta[s])
        T = np.full((NC, M_MAX), -1, dtype=np.int64)
        T[:na, :ns] = self.emp_next[s, :na, :ns]
        T[NULL, :ns] = np.arange(ns)
        Dd = np.zeros((NC, M_MAX, D_MAX))
        Dd[:na, :ns] = self.emp_disp[s, :na, :ns]
        self.c_T[c] = T
        self.c_D[c] = Dd
        self.c_meta[c] = (na, ns, d, s)
        self.c_cls[c] = AL.action_classes(T, Dd, na, ns)
        known = np.zeros((A_MAX, M_MAX), dtype=bool)
        known[:na, :ns] = True
        self.c_sig[c], _, self.c_J[c] = AL.signatures(T, Dd, known, na, ns)
        self.c_n[0] = c + 1
        self.c_version[0] += 1
        return c

    def cands_for(self, s: int, a: int) -> np.ndarray:
        cand = self.candidates(int(self.s_canon[s]))
        return cand[self.cand_ok[s, a, cand] > 0]

    def eliminate(self, s: int, a: int, cols: np.ndarray) -> bool:
        """Rule out canonical candidates for raw action a; assign a in every row once one candidate is left."""
        if cols.size == 0:
            return False
        self.cand_ok[s, a, cols] = 0
        left = self.cands_for(s, a)
        n = int(self.hyp_n[s])
        if left.size == 1 and n > 0:
            un = self.hA[s, :n, a] < 0
            if un.any():
                self.hA[s, :n, a] = np.where(un, int(left[0]), self.hA[s, :n, a])
                self.version[s] += 1
                return True
        return False

    def candidates(self, c: int) -> np.ndarray:
        """Canonical columns a raw action may take: one per action class, plus null if no class is identity."""
        na, ns = int(self.c_meta[c, 0]), int(self.c_meta[c, 1])
        reps = np.flatnonzero(self.c_cls[c, :na] == np.arange(na))
        ident = [r for r in reps.tolist() if np.array_equal(self.c_T[c, r, :ns], np.arange(ns))
                 and not self.c_D[c, r, :ns].any()]
        if ident:
            return reps.astype(np.int64)
        return np.concatenate([reps, [NULL]]).astype(np.int64)

    def capacity(self, c: int) -> np.ndarray:
        """How many raw actions each canonical column may absorb in one hypothesis row: the size of its action
        class in the canonical entry; unlimited for the identity class and the null column (distractors)."""
        na, ns = int(self.c_meta[c, 0]), int(self.c_meta[c, 1])
        cap = np.bincount(self.c_cls[c, :na], minlength=NC).astype(np.int64)
        big = A_MAX + 1
        cap[NULL] = big
        for r in np.flatnonzero(cap[:na] > 0).tolist():
            if np.array_equal(self.c_T[c, r, :ns], np.arange(ns)) and not self.c_D[c, r, :ns].any():
                cap[r] = big
        return cap

    # ------------------------------------------------------------------ alignment
    def eligible(self, s: int, c: int) -> bool:
        return bool(int(self.c_meta[c, 2]) == int(self.s_meta[s, 1]) and int(self.s_meta[s, 2]) <= int(self.c_meta[c, 1]))

    def soft_prior(self, s: int, c: int) -> float:
        na_s, d, ns_s = (int(x) for x in self.s_meta[s])
        known = (self.emp_n[s] > 0) & (self.emp_bad[s] == 0)
        sig, msk, J = AL.signatures(self.emp_next[s], self.emp_disp[s].astype(np.float64), known, na_s, ns_s)
        k = int(self.obs_n[s])
        PA, _, _, cost = AL.soft_align(sig, msk, J, na_s, self.c_sig[c], self.c_J[c], int(self.c_meta[c, 0]),
                                       self.c_T[c], self.c_D[c], int(self.c_meta[c, 1]), self.obs[s, :k],
                                       self.obs_d[s, :k], d, ns_s)
        self.s_PA[s] = PA
        return cost

    def start_alignment(self, s: int, c: int, identity: bool) -> bool:
        self.s_canon[s] = c
        self.s_aligned_at[s] = -1
        self.s_trunc[s] = 0
        self.hA[s] = -1
        self.hV[s] = -1
        self.hVi[s] = -1
        self.hyp_n[s] = 1
        if identity:
            na, ns = int(self.c_meta[c, 0]), int(self.c_meta[c, 1])
            self.hA[s, 0, :na] = self.c_cls[c, :na]
            self.hV[s, 0, :ns] = np.arange(ns)
            self.hVi[s, 0, :ns] = np.arange(ns)
            self._frames(s)
            self.version[s] += 1
            return True
        self.soft_prior(s, c)
        for k in range(int(self.obs_n[s])):
            self._vs_add(s, k)
            if self.hyp_n[s] == 0:
                break
        self.version[s] += 1
        return bool(self.hyp_n[s] > 0)

    def _vs_add(self, s: int, k: int) -> None:
        c = int(self.s_canon[s])
        n = int(self.hyp_n[s])
        if n == 0:
            return
        a, u, v = (int(x) for x in self.obs[s, k])
        d = int(self.s_meta[s, 1])
        if int(self.hA[s, 0, a]) < 0 and np.all(self.hA[s, :n, a] < 0):
            self.soft_prior(s, c)  # a newly observed action: refresh the soft assignment used for ranking
        hA, hV, hVi = (x[s, :n].astype(np.int64) for x in (self.hA, self.hV, self.hVi))
        nA, nV, nVi = AL.vs_extend(hA, hV, hVi, self.obs[s, :k, 0], self.obs[s, :k, 1], self.obs_d[s, :k], a, u, v,
                                   self.obs_d[s, k], self.c_T[c], self.c_D[c], self.cands_for(s, a),
                                   int(self.c_meta[c, 1]), d, self.capacity(c))
        m = nA.shape[0]
        if m == 0:
            self.hyp_n[s] = 0
            self.s_canon[s] = -1
            self.version[s] += 1
            return
        nac = int(self.c_meta[c, 0])
        lp = np.zeros((A_MAX, NC))
        lp[:, :nac] = np.log(self.s_PA[s, :, :nac] + 1e-9)
        lp[:, NULL] = np.log(self.s_PA[s, :, nac] + 1e-9)
        cols = np.clip(nA, 0, NULL)
        sc = np.where(nA >= 0, lp[np.arange(A_MAX)[None, :], cols], 0.0).sum(axis=1)
        order = np.argsort(-sc, kind="stable")
        if m > HC:
            self.s_trunc[s] = 1
        order = order[:HC]
        m = order.size
        self.hA[s] = -1
        self.hV[s] = -1
        self.hVi[s] = -1
        self.hA[s, :m] = nA[order]
        self.hV[s, :m] = nV[order]
        self.hVi[s, :m] = nVi[order]
        self.hyp_n[s] = m
        self._frames(s)

    def _frames(self, s: int) -> None:
        c = int(self.s_canon[s])
        n = int(self.hyp_n[s])
        k = int(self.obs_n[s])
        d = int(self.s_meta[s, 1])
        Q, P, _ = AL.vs_frames(self.hA[s, :n].astype(np.int64), self.hV[s, :n].astype(np.int64), self.obs[s, :k, 0],
                               self.obs[s, :k, 1], self.obs_d[s, :k], self.c_D[c], d)
        if k == 0 or d == 0:
            Q = np.broadcast_to(np.eye(D_MAX), (n, D_MAX, D_MAX)).copy()
        self.hQ[s, :n] = Q
        self.hP[s, :n] = P

    def aligned(self, s: int) -> bool:
        return bool(self.s_canon[s] >= 0 and self.hyp_n[s] > 0)

    # ------------------------------------------------------------------ model for the planner
    def model(self, s: int) -> tuple[np.ndarray, ...]:
        """(act_c[A_MAX], T[NC, M], Dw[NC, M, D_MAX], known[A_MAX, M], ndist[A_MAX, M], n_states, aligned)."""
        key = (s, int(self.version[s]), int(self.c_version[0]))
        if self._model_key == key:
            return self._model_val
        self._model_val = self._model(s)
        self._model_key = key
        return self._model_val

    def _model(self, s: int) -> tuple[np.ndarray, ...]:
        na, d, ns = (int(x) for x in self.s_meta[s])
        if self.aligned(s):
            c = int(self.s_canon[s])
            n = int(self.hyp_n[s])
            nst = int(self.c_meta[c, 1])
            act_c, T, Dw, known, nd = AL.vs_model(self.hA[s, :n].astype(np.int64), self.hV[s, :n].astype(np.int64),
                                                   self.hVi[s, :n].astype(np.int64), self.hQ[s, :n], self.hP[s, :n],
                                                   self.c_T[c], self.c_D[c], na, nst, d)
            if self.s_aligned_at[s] < 0 and self.complete(known, act_c, na, nst):
                self.s_aligned_at[s] = int(self.obs_n[s])
            return act_c, T, Dw, known, nd, nst, 1
        T = np.full((NC, M_MAX), -1, dtype=np.int64)
        T[:A_MAX] = self.emp_next[s]
        Dw = np.zeros((NC, M_MAX, D_MAX), dtype=np.int64)
        Dw[:A_MAX] = self.emp_disp[s]
        known = (self.emp_n[s] > 0) & (self.emp_bad[s] == 0)
        known[na:] = False
        act_c = np.where(np.arange(A_MAX) < na, np.arange(A_MAX), -1)
        nd = np.where(known, 1, 2).astype(np.int64)
        return act_c, T, Dw, known, nd, max(ns, 1), 0

    @staticmethod
    def complete(known: np.ndarray, act_c: np.ndarray, na: int, nst: int) -> bool:
        """Every raw action assigned and every prediction from every canonical state agreed."""
        return bool(np.all(act_c[:na] >= 0) and known[:na, :nst].all())

    def hyp_disp(self, s: int, a: int, rs: int) -> tuple[bool, np.ndarray, np.ndarray]:
        """World displacements of raw action a from raw state rs over every surviving hypothesis row and, where
        a is unassigned, every canonical candidate: (defined, disp[k, D], resolved[k])."""
        n = int(self.hyp_n[s])
        if not self.aligned(s) or rs < 0 or n == 0:
            return False, np.zeros((0, D_MAX)), np.zeros(0, dtype=bool)
        c = int(self.s_canon[s])
        va = self.hV[s, :n, rs].astype(np.int64)
        if np.any(va < 0):
            return False, np.zeros((0, D_MAX)), np.zeros(0, dtype=bool)
        ca = self.hA[s, :n, a].astype(np.int64)
        cand = self.cands_for(s, a)
        rows = np.concatenate([np.flatnonzero(ca >= 0), np.repeat(np.flatnonzero(ca < 0), cand.size)])
        cols = np.concatenate([ca[ca >= 0], np.tile(cand, int((ca < 0).sum()))])
        # an unassigned action cannot take a column whose class is already full in that row
        used = AL.column_counts(self.hA[s, :n].astype(np.int64))[rows, np.clip(cols, 0, NC - 1)]
        assigned = np.arange(rows.size) < int((ca >= 0).sum())
        keep = assigned | (used < self.capacity(c)[np.clip(cols, 0, NC - 1)])
        rows, cols = rows[keep], cols[keep]
        Dl = self.c_D[c, cols, va[rows]]
        dw = np.einsum("nij,nj->ni", self.hQ[s, rows], Dl)
        res = np.sqrt(((dw - np.einsum("nij,nj->ni", self.hP[s, rows], dw)) ** 2).sum(axis=1)) < 1e-3
        self._last_cols = cols
        self._last_turn = self.c_T[c, cols, va[rows]] != va[rows]
        return True, dw, res | (np.abs(dw).sum(axis=1) < 1e-9)

    def canon_state(self, s: int, raw_slot: int) -> int:
        """Planner-coordinate state of a raw state slot (row 0 for aligned scopes)."""
        if raw_slot < 0:
            return -1
        if self.aligned(s):
            return int(self.hV[s, 0, raw_slot])
        return raw_slot

    def raw_of(self, s: int, v: int) -> int:
        if v < 0:
            return -1
        if self.aligned(s):
            return int(self.hVi[s, 0, v])
        return v if v < int(self.s_meta[s, 2]) else -1

    def overwrite_canon(self, s: int, a: int, v: int, v2: int, dl: np.ndarray) -> int:
        """Destructive control only: write a surprising transition into the shared canonical entry.
        Returns the overwritten canonical column (-1 when nothing was written)."""
        if not self.aligned(s) or v < 0 or v2 < 0:
            return -1
        c = int(self.s_canon[s])
        ca = int(self.hA[s, 0, a])
        if ca < 0 or ca == NULL:
            return -1
        Q = self.hQ[s, 0]
        self.c_T[c, ca, v] = v2
        self.c_D[c, ca, v] = Q.T @ dl.astype(np.float64)
        self.c_version[0] += 1
        for t in range(SCOPE_CAP):
            if int(self.s_canon[t]) == c:
                self.version[t] += 1
        return ca

    def arrays(self) -> list[np.ndarray]:
        return [self.c_n, self.c_meta, self.c_T, self.c_D, self.c_cls, self.c_sig, self.c_J, self.c_version, self.s_n,
                self.s_key, self.s_meta, self.s_raw, self.s_st, self.emp_next, self.emp_disp, self.emp_n, self.emp_bad,
                self.obs, self.obs_d, self.obs_n, self.s_canon, self.s_tried, self.s_aligned_at, self.hyp_n, self.hA,
                self.hV, self.hVi, self.hQ, self.hP, self.s_PA, self.s_trunc, self.cand_ok, self.f_inv, self.f_inv_set, self.p_key, self.p_pairs, self.p_n, self.p_seen, self.sl,
                self.sl_n, self.version]

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
        self._model_key = None
