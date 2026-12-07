"""Kinematic, order and value knowledge: canonical bank, per-scope empirical tables, alignment, effect slots, rewards.

A *scope* is identified by the numeric hash of its sorted raw action ids. Inside a scope:
  * discrete focal states index the focal's state hashes in order of appearance (no fixed count); the cv of each
    state is kept (`s_cv`) so cube scopes have numeric state coordinates;
  * prototypes index entity attribute hashes (with their attribute-pair codes for features);
  * `emp_*` is the empirical table (a, u) -> (next state, displacement in R^d) from clean unary observations;
  * `obs_*` logs the clean observations consumed by the alignment filters, in order;
  * an aligned scope holds either hypothesis rows (pi_A, pi_V) + Procrustes frames against one bank entry
    (K.1-v2 filter, `s_mode = 0`), or rank rows (operator assignment, relative ranks, feasibility over the anchor's
    absolute rank and the ladder length) against a total-order entry (`s_mode = 1`, any unknown length M_s);
  * reward observations of commit actions (`rw_*`), the running unary step reward and, for the LSTD baseline,
    the transition sequence (`tr_*`).
The canonical bank stores closed tables (T[c, u], Delta[c, u]) in their own frame with a null (identity) column at
index A_MAX, action classes, operator signatures, commit columns (arity 2), the closed-table order invariants
(total order + ranks + rank steps, or the poset reachability DAG), the cv of every canonical state, and the reward
snapshot (ridge weights per action class, per-state mean payouts, LSTD weights). It is written when a scope's
unary table is closed; its reward snapshot is completed once the source scope's reward design is identifiable and
is read-only afterwards (contradictions go to the override table), except under the `destructive` control.
Effect slots are the contact patterns (focal moves k_f delta, partner moves k_p delta) discovered online.
"""

from __future__ import annotations

import numpy as np

from . import align as AL
from . import chem as CH
from . import value as VL
from .state import A_MAX, C_MAX, D_MAX, EPH, M_MAX, PAIR_CAP, PROTO_CAP, SCOPE_CAP, hash_seq

CANON_CAP = 8
MUT_CAP = 4  # mutable attribute keys per scope (entity state keys learned from observed changes)
NC = A_MAX + 1
NULL = A_MAX
OBS_CAP = A_MAX * M_MAX
HC = 128  # hypothesis rows kept per scope (K.1-v2 filter)
RK_CAP = 64  # rank rows kept per scope
SLOT_CAP = 64
RW_CAP = 64  # commit reward observations kept per scope
CX_CAP = 64  # destructive-control rows appended to a canonical reward fit
MP = 3 * M_MAX  # planner states of a rank scope: feasible relative positions + unranked visited states
K_GEN, K_LIN, K_CV = 0, 1, 2  # canonical entry kinds
DEV_TOL = 1.0  # |r - r_canon| above this is a contradiction (override), never a regression row


class Kinematics:
    def __init__(self, tr_cap: int = 1) -> None:
        # canonical bank
        self.c_n = np.zeros(1, dtype=np.int64)
        self.c_meta = np.zeros((CANON_CAP, 6), dtype=np.int64)  # (n_actions, n_states, d, source scope, kind, d_v)
        self.c_T = np.full((CANON_CAP, NC, M_MAX), -1, dtype=np.int64)
        self.c_D = np.zeros((CANON_CAP, NC, M_MAX, D_MAX))
        self.c_cls = np.zeros((CANON_CAP, A_MAX), dtype=np.int64)
        self.c_sig = np.zeros((CANON_CAP, A_MAX, AL.SIG_DIM))
        self.c_J = np.zeros((CANON_CAP, A_MAX, A_MAX, AL.J_DIM))
        self.c_commit = np.zeros((CANON_CAP, A_MAX), dtype=np.uint8)
        self.c_lin = np.zeros(CANON_CAP, dtype=np.int64)  # c_is_linear_order
        self.c_rank = np.full((CANON_CAP, M_MAX), -1, dtype=np.int64)
        self.c_plt = np.zeros((CANON_CAP, M_MAX, M_MAX), dtype=np.uint8)  # c_poset_lt
        self.c_shift = np.zeros((CANON_CAP, A_MAX), dtype=np.uint8)  # c_is_rank_shift
        self.c_step = np.zeros((CANON_CAP, A_MAX), dtype=np.int64)  # c_rank_step
        self.c_nfix = np.zeros((CANON_CAP, A_MAX), dtype=np.int64)
        self.c_nim = np.zeros((CANON_CAP, A_MAX), dtype=np.int64)
        self.c_cv = np.zeros((CANON_CAP, M_MAX, C_MAX))
        self.c_axis = np.full((CANON_CAP, A_MAX, 2), -2, dtype=np.int64)
        self.c_w = np.zeros((CANON_CAP, NC, VL.NF))  # ridge reward weights per column (unary columns share one fit)
        self.c_wset = np.zeros(CANON_CAP, dtype=np.int64)  # 0 none, 1 provisional (source scope live), 2 read-only
        self.c_tab = np.zeros((CANON_CAP, NC, M_MAX))  # per canonical state mean payout (tabular control)
        self.c_tabn = np.zeros((CANON_CAP, NC, M_MAX))
        self.c_lw = np.zeros((CANON_CAP, VL.NF))  # LSTD continuation weights (baseline)
        self.cx_phi = np.zeros((CANON_CAP, CX_CAP, VL.NF))
        self.cx_r = np.zeros((CANON_CAP, CX_CAP))
        self.cx_col = np.zeros((CANON_CAP, CX_CAP), dtype=np.int64)
        self.cx_n = np.zeros(CANON_CAP, dtype=np.int64)
        self.c_version = np.zeros(1, dtype=np.int64)
        # scopes
        self.s_n = np.zeros(1, dtype=np.int64)
        self.s_key = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.s_meta = np.zeros((SCOPE_CAP, 3), dtype=np.int64)  # (n_actions, d, n_states)
        self.s_dv = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.s_raw = np.zeros((SCOPE_CAP, A_MAX), dtype=np.int64)
        self.s_ar = np.ones((SCOPE_CAP, A_MAX), dtype=np.int64)  # 2 = terminal commit, 1 otherwise
        self.s_par = np.zeros((SCOPE_CAP, A_MAX), dtype=np.int64)  # 1 = the action names a partner entity
        self.s_mut = np.zeros((SCOPE_CAP, MUT_CAP), dtype=np.int64)  # mutable attribute keys
        self.s_st = np.zeros((SCOPE_CAP, M_MAX), dtype=np.int64)
        self.s_cv = np.zeros((SCOPE_CAP, M_MAX, C_MAX))
        self.s_trial = np.zeros(SCOPE_CAP, dtype=np.int64)  # trial-reset structure seen
        self.emp_next = np.full((SCOPE_CAP, A_MAX, M_MAX), -1, dtype=np.int64)
        self.emp_disp = np.zeros((SCOPE_CAP, A_MAX, M_MAX, D_MAX), dtype=np.int64)
        self.emp_n = np.zeros((SCOPE_CAP, A_MAX, M_MAX), dtype=np.int64)
        self.emp_bad = np.zeros((SCOPE_CAP, A_MAX, M_MAX), dtype=np.int64)
        self.obs = np.zeros((SCOPE_CAP, OBS_CAP, 3), dtype=np.int64)  # (a, u, v)
        self.obs_d = np.zeros((SCOPE_CAP, OBS_CAP, D_MAX))
        self.obs_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        # alignment (K.1-v2 filter)
        self.s_canon = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self.s_mode = np.zeros(SCOPE_CAP, dtype=np.int64)  # 0 hypothesis filter, 1 rank alignment
        self.s_ident = np.zeros(SCOPE_CAP, dtype=np.int64)  # scope is the source of its canonical entry
        self.s_tried = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self.s_aligned_at = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self._frozen = False
        self.hyp_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.hA = np.full((SCOPE_CAP, HC, A_MAX), -1, dtype=np.int16)
        self.hV = np.full((SCOPE_CAP, HC, M_MAX), -1, dtype=np.int16)
        self.hVi = np.full((SCOPE_CAP, HC, M_MAX), -1, dtype=np.int16)
        self.hQ = np.zeros((SCOPE_CAP, HC, D_MAX, D_MAX))
        self.hP = np.zeros((SCOPE_CAP, HC, D_MAX, D_MAX))
        self.s_PA = np.zeros((SCOPE_CAP, A_MAX, A_MAX + 1))
        self.s_trunc = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.cand_ok = np.ones((SCOPE_CAP, A_MAX, NC), dtype=np.uint8)
        self.cmt_ok = np.ones((SCOPE_CAP, A_MAX, NC), dtype=np.uint8)  # commit columns still possible per raw commit
        self.f_inv = np.zeros((SCOPE_CAP, PAIR_CAP), dtype=np.int64)
        self.f_inv_set = np.zeros(SCOPE_CAP, dtype=np.int64)
        # rank alignment
        self.rk_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.rk_A = np.full((SCOPE_CAP, RK_CAP, A_MAX), -1, dtype=np.int16)
        self.rk_R = np.full((SCOPE_CAP, RK_CAP, M_MAX), AL.RK_UN, dtype=np.int16)
        self.rk_F = np.zeros((SCOPE_CAP, RK_CAP, M_MAX, M_MAX + 1), dtype=np.uint8)
        # prototypes and contexts
        self.p_key = np.zeros((SCOPE_CAP, PROTO_CAP), dtype=np.int64)
        self.p_pairs = np.zeros((SCOPE_CAP, PROTO_CAP, PAIR_CAP), dtype=np.int64)
        self.p_n = np.ones(SCOPE_CAP, dtype=np.int64)  # prototype 0 = nothing
        self.p_seen = np.zeros((SCOPE_CAP, PROTO_CAP, 2), dtype=np.uint8)  # focal tried to enter it, per beyond_empty
        # contact effect slots (global)
        self.sl = np.zeros((SLOT_CAP, 2), dtype=np.int64)  # (k_f, k_p)
        self.sl_n = np.zeros(1, dtype=np.int64)
        # rewards
        self.rw_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.rw_slot = np.zeros((SCOPE_CAP, RW_CAP), dtype=np.int64)
        self.rw_a = np.zeros((SCOPE_CAP, RW_CAP), dtype=np.int64)
        self.rw_r = np.zeros((SCOPE_CAP, RW_CAP))
        self.rs_sum = np.zeros(SCOPE_CAP)  # unary step rewards (sum, count)
        self.rs_n = np.zeros(SCOPE_CAP)
        self.tr_cap = int(tr_cap)
        self.tr_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.tr = np.zeros((SCOPE_CAP, self.tr_cap, 4))  # (slot, reward, next slot or -1, start flag)
        self.version = np.zeros(SCOPE_CAP, dtype=np.int64)  # model version per scope (cache key)
        self._model_key = None  # derived caches, never persisted
        self._model_val = None
        self._rk_key = None
        self._rk_val = None
        self.opt = False  # rank scopes: plan with the optimistic representative model (value goals)
        self.pend: list[tuple[int, int, int, int]] = []  # deferred rank observations (episode-local)
        self.last_contra = False
        self.rep_pref = 0

    # ------------------------------------------------------------------ scope / state / prototype indexing
    def find_scope(self, raw: np.ndarray) -> int:
        key = hash_seq(raw)
        hit = np.flatnonzero(self.s_key[: int(self.s_n[0])] == key)
        if hit.size:
            return int(hit[0])
        return EPH if int(self.s_key[EPH]) == key else -1

    def add_scope(self, raw: np.ndarray, arity: np.ndarray, d: int, dv: int, ephemeral: bool,
                  partner: np.ndarray | None = None) -> int:
        if ephemeral or int(self.s_n[0]) >= EPH:
            s = EPH
        else:
            s = int(self.s_n[0])
            self.s_n[0] += 1
        self.reset_scope(s)
        self.s_key[s] = hash_seq(raw)
        na = min(A_MAX, raw.size)
        self.s_meta[s] = (na, int(d), 0)
        self.s_dv[s] = int(dv)
        self.s_raw[s, :na] = raw[:A_MAX]
        self.s_ar[s, :na] = arity[:A_MAX]
        if partner is not None:
            self.s_par[s, :na] = partner[:A_MAX]
        return s

    def reset_scope(self, s: int) -> None:
        for arr, val in ((self.s_key, 0), (self.s_meta, 0), (self.s_dv, 0), (self.s_raw, 0), (self.s_ar, 1),
                         (self.s_par, 0), (self.s_mut, 0),
                         (self.s_st, 0), (self.s_cv, 0), (self.s_trial, 0), (self.emp_next, -1), (self.emp_disp, 0),
                         (self.emp_n, 0), (self.emp_bad, 0), (self.obs, 0), (self.obs_d, 0), (self.obs_n, 0),
                         (self.s_canon, -1), (self.s_mode, 0), (self.s_ident, 0), (self.s_tried, -1),
                         (self.s_aligned_at, -1), (self.hyp_n, 0), (self.hA, -1), (self.hV, -1), (self.hVi, -1),
                         (self.hQ, 0), (self.hP, 0), (self.s_PA, 0), (self.s_trunc, 0), (self.cand_ok, 1),
                         (self.cmt_ok, 1), (self.f_inv, 0), (self.f_inv_set, 0), (self.rk_n, 0), (self.rk_A, -1),
                         (self.rk_R, AL.RK_UN), (self.rk_F, 0), (self.p_key, 0), (self.p_pairs, 0), (self.p_seen, 0),
                         (self.rw_n, 0), (self.rw_slot, 0), (self.rw_a, 0), (self.rw_r, 0), (self.rs_sum, 0),
                         (self.rs_n, 0), (self.tr_n, 0), (self.tr, 0)):
            arr[s] = val
        self.p_n[s] = 1
        self.version[s] += 1

    def state_slot(self, s: int, h: int, create: bool, cv: np.ndarray | None = None) -> int:
        n = int(self.s_meta[s, 2])
        hit = np.flatnonzero(self.s_st[s, :n] == h)
        if hit.size:
            return int(hit[0])
        if not create or n >= M_MAX:
            return -1
        self.s_st[s, n] = h
        if cv is not None:
            self.s_cv[s, n] = cv[:C_MAX]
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

    def learn_mutable(self, s: int, keys: np.ndarray) -> bool:
        """Attribute keys whose value changed for the same entity become state keys of the scope."""
        changed = False
        for k in np.asarray(keys, dtype=np.int64).tolist():
            if k == 0 or np.any(self.s_mut[s] == k):
                continue
            free = np.flatnonzero(self.s_mut[s] == 0)
            if free.size:
                self.s_mut[s, int(free[0])] = k
                changed = True
        if changed:
            self.version[s] += 1
        return changed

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

    def unary(self, s: int) -> np.ndarray:
        na = int(self.s_meta[s, 0])
        return np.flatnonzero(self.s_ar[s, :na] == 1)

    def commits(self, s: int) -> np.ndarray:
        na = int(self.s_meta[s, 0])
        return np.flatnonzero(self.s_ar[s, :na] == 2)

    # ------------------------------------------------------------------ empirical table
    def observe(self, s: int, a: int, u: int, v: int, dl: np.ndarray, use_align: bool) -> bool:
        """Record one clean unary observation. Returns True if the model changed; sets `last_contra` when a rank
        alignment has no row consistent with it (the observation is then an exception for the override table)."""
        self.last_contra = False
        if self.emp_n[s, a, u] > 0:
            same = int(self.emp_next[s, a, u]) == v and np.array_equal(self.emp_disp[s, a, u], dl)
            self.emp_n[s, a, u] += 1
            if not same:
                self.emp_bad[s, a, u] += 1
                self.version[s] += 1
                if use_align and int(self.s_mode[s]) == 1 and self.aligned(s):
                    self.last_contra = self._rk_consume(s, a, u, v, log=False) < 0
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
            if use_align and self.s_canon[s] >= 0 and int(self.s_mode[s]) == 1:
                r = self._rk_consume(s, a, u, v, log=True)
                self.last_contra = r < 0
                changed = r != 0
            elif use_align and self.s_canon[s] >= 0:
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
        un = self.unary(s)
        kn = (self.emp_n[s, un, :ns] > 0) & (self.emp_bad[s, un, :ns] == 0)
        return bool(un.size and kn.all() and np.all(self.emp_next[s, un, :ns] < ns))

    def inplace_closable(self, s: int) -> bool:
        """Every unary action is either fully observed over the visited states, or observed in place (same state, no
        displacement) wherever it was tried; at least one action is fully observed."""
        na, _, ns = (int(x) for x in self.s_meta[s])
        if ns == 0:
            return False
        full_any = False
        for a in self.unary(s).tolist():
            obs = (self.emp_n[s, a, :ns] > 0) & (self.emp_bad[s, a, :ns] == 0)
            if obs.all():
                if np.any(self.emp_next[s, a, :ns] >= ns):
                    return False
                full_any = True
                continue
            u = np.flatnonzero(obs)
            if u.size == 0 or np.any(self.emp_next[s, a, u] != u) or np.any(self.emp_disp[s, a, u] != 0):
                return False
        return full_any

    # ------------------------------------------------------------------ canonical bank
    def write_canon(self, s: int) -> int:
        if int(self.c_n[0]) >= CANON_CAP:
            return -1
        c = int(self.c_n[0])
        na, d, ns = (int(x) for x in self.s_meta[s])
        dv = int(self.s_dv[s])
        cm = (self.s_ar[s, :A_MAX] == 2).astype(np.uint8)
        cm[na:] = 0
        T = np.full((NC, M_MAX), -1, dtype=np.int64)
        T[:na, :ns] = self.emp_next[s, :na, :ns]
        for a in self.unary(s).tolist():  # in-place actions not tried at some states are written in place there
            un = np.flatnonzero(self.emp_n[s, a, :ns] == 0)
            T[a, un] = un
        T[np.flatnonzero(cm[:na]), :ns] = np.arange(ns)[None, :]  # commit columns do not move the focal state
        T[NULL, :ns] = np.arange(ns)
        Dd = np.zeros((NC, M_MAX, D_MAX))
        Dd[:na, :ns] = self.emp_disp[s, :na, :ns]
        self.c_T[c] = T
        self.c_D[c] = Dd
        self.c_commit[c] = cm
        kind = K_GEN
        self.c_lin[c] = 0
        self.c_rank[c] = -1
        self.c_plt[c] = 0
        self.c_shift[c] = 0
        self.c_step[c] = 0
        if d == 0 and dv == 0:
            nobs = int(min(self.rw_n[s], RW_CAP))
            com = self.s_ar[s, self.rw_a[s, :nobs]] == 2
            lin, rank, plt, sh, st, nfix, nim = AL.order_invariants(T, na, ns, cm, self.rw_slot[s, :nobs][com],
                                                                    self.rw_r[s, :nobs][com])
            self.c_lin[c], self.c_rank[c], self.c_plt[c], self.c_shift[c], self.c_step[c] = int(lin[0]), rank, plt, sh, st
            self.c_nfix[c], self.c_nim[c] = nfix, nim
            kind = K_LIN if int(lin[0]) else K_GEN
        if dv > 0:
            kind = K_CV
            self.c_cv[c] = self.s_cv[s]
            self.c_axis[c] = CH.axis_classes(T, self.s_cv[s], na, ns, dv, cm)
        self.c_meta[c] = (na, ns, d, s, kind, dv)
        cls = AL.action_classes(T, Dd, na, ns)
        for a in np.flatnonzero(cm[:na]).tolist():
            cls[a] = a  # commit columns are their own classes
        self.c_cls[c] = cls
        known = np.zeros((A_MAX, M_MAX), dtype=bool)
        known[:na, :ns] = cm[:na, None] == 0
        self.c_sig[c], _, self.c_J[c] = AL.signatures(T, Dd, known, na, ns)
        self.c_wset[c] = 0
        self.c_n[0] = c + 1
        self.c_version[0] += 1
        return c

    def write_canon_from_model(self, s: int) -> int:
        """K.3: an aligned scope that learned new interaction knowledge gets its own entry, built from its complete
        aligned model in its own raw-action columns and raw-state slots (world frame of the scope). Returns the entry
        (-1 if the model is incomplete or some canonical state has no raw slot)."""
        if int(self.c_n[0]) >= CANON_CAP or not self.aligned(s) or int(self.s_mode[s]) != 0:
            return -1
        na, d, ns = (int(x) for x in self.s_meta[s])
        act_c, T, Dw, known, _, nst, _ = self.model(s)
        if not self.complete(known, act_c, na, nst) or ns < nst:
            return -1
        raw = np.array([self.raw_of(s, v) for v in range(nst)], dtype=np.int64)
        if np.any(raw < 0):
            return -1
        c = int(self.c_n[0])
        cm = (self.s_ar[s, :A_MAX] == 2).astype(np.uint8)
        cm[na:] = 0
        Tn = np.full((NC, M_MAX), -1, dtype=np.int64)
        Dn = np.zeros((NC, M_MAX, D_MAX))
        for a in range(na):
            col = int(act_c[a])
            for v in range(nst):
                u = int(raw[v])
                Tn[a, u] = int(raw[int(T[col, v])]) if cm[a] == 0 else u
                Dn[a, u] = Dw[col, v] if cm[a] == 0 else 0.0
        Tn[NULL, :nst] = np.arange(nst)
        self.c_T[c] = Tn
        self.c_D[c] = Dn
        self.c_commit[c] = cm
        self.c_lin[c] = 0
        self.c_rank[c] = -1
        self.c_plt[c] = 0
        self.c_shift[c] = 0
        self.c_step[c] = 0
        self.c_meta[c] = (na, nst, d, s, K_GEN, int(self.s_dv[s]))
        cls = AL.action_classes(Tn, Dn, na, nst)
        for a in np.flatnonzero(cm[:na]).tolist():
            cls[a] = a
        self.c_cls[c] = cls
        kn = np.zeros((A_MAX, M_MAX), dtype=bool)
        kn[:na, :nst] = cm[:na, None] == 0
        self.c_sig[c], _, self.c_J[c] = AL.signatures(Tn, Dn, kn, na, nst)
        self.c_wset[c] = 0
        self.c_n[0] = c + 1
        self.c_version[0] += 1
        return c

    def kind(self, c: int) -> int:
        return int(self.c_meta[c, 4])

    def cands_for(self, s: int, a: int) -> np.ndarray:
        cand = self.candidates(int(self.s_canon[s]), int(self.s_ar[s, a]))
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

    def candidates(self, c: int, arity: int = 1) -> np.ndarray:
        """Canonical columns a raw action may take: commit columns for a commit (arity 2) action; otherwise one per
        unary action class, plus null if no class is identity."""
        na, ns = int(self.c_meta[c, 0]), int(self.c_meta[c, 1])
        cm = self.c_commit[c, :na] > 0
        if arity == 2:
            return np.flatnonzero(cm).astype(np.int64)
        reps = np.flatnonzero((self.c_cls[c, :na] == np.arange(na)) & ~cm)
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
            if self.c_commit[c, r] == 0 and np.array_equal(self.c_T[c, r, :ns], np.arange(ns)) and not self.c_D[c, r, :ns].any():
                cap[r] = big
        return cap

    def steps_of(self, c: int) -> np.ndarray:
        """Rank step per canonical column (identity and null: 0)."""
        st = np.zeros(NC, dtype=np.int64)
        st[:A_MAX] = self.c_step[c]
        return st

    # ------------------------------------------------------------------ alignment
    def eligible(self, s: int, c: int) -> bool:
        k = self.kind(c)
        if int(self.s_dv[s]) > 0 or k == K_CV:
            return False  # cube scopes use the episodic chemistry belief, never persistent alignment
        if int(self.c_meta[c, 2]) != int(self.s_meta[s, 1]):
            return False
        if self.commits(s).size != int(self.c_commit[c].sum()):
            return False
        if k == K_LIN:
            return True
        return bool(int(self.s_meta[s, 2]) <= int(self.c_meta[c, 1]))

    def soft_prior(self, s: int, c: int) -> float:
        if self.kind(c) == K_LIN:
            return 0.0
        k = int(self.obs_n[s])
        if k == 0:
            nac = int(self.c_meta[c, 0])
            self.s_PA[s] = 0.0
            self.s_PA[s, :, : nac + 1] = 1.0 / float(max(nac + 1, 1))
            return 0.0
        na_s, d, ns_s = (int(x) for x in self.s_meta[s])
        known = (self.emp_n[s] > 0) & (self.emp_bad[s] == 0)
        sig, msk, J = AL.signatures(self.emp_next[s], self.emp_disp[s].astype(np.float64), known, na_s, ns_s)
        PA, _, _, cost = AL.soft_align(sig, msk, J, na_s, self.c_sig[c], self.c_J[c], int(self.c_meta[c, 0]),
                                       self.c_T[c], self.c_D[c], int(self.c_meta[c, 1]), self.obs[s, :k],
                                       self.obs_d[s, :k], d, ns_s)
        self.s_PA[s] = PA
        return cost

    def start_alignment(self, s: int, c: int, identity: bool) -> bool:
        self.s_canon[s] = c
        self.s_aligned_at[s] = -1
        self.s_trunc[s] = 0
        self.s_ident[s] = int(identity)
        self.hA[s] = -1
        self.hV[s] = -1
        self.hVi[s] = -1
        self.hyp_n[s] = 1
        self.s_mode[s] = 0
        self.rk_n[s] = 0
        if identity:
            na, ns = int(self.c_meta[c, 0]), int(self.c_meta[c, 1])
            self.hA[s, 0, :na] = self.c_cls[c, :na]
            self.hV[s, 0, :ns] = np.arange(ns)
            self.hVi[s, 0, :ns] = np.arange(ns)
            self._frames(s)
            self.version[s] += 1
            return True
        self._assign_commits(s, c)
        if self.kind(c) == K_LIN:
            self.s_mode[s] = 1
            self.hyp_n[s] = 0
            self.pend = [x for x in self.pend if x[0] != s]
            for k in range(int(self.obs_n[s])):
                a, u, v = (int(x) for x in self.obs[s, k])
                self._rk_consume(s, a, u, v, log=False)
            self.version[s] += 1
            return True
        self.soft_prior(s, c)
        for k in range(int(self.obs_n[s])):
            self._vs_add(s, k)
            if self.hyp_n[s] == 0:
                break
        self.version[s] += 1
        return bool(self.hyp_n[s] > 0)

    def _assign_commits(self, s: int, c: int) -> None:
        """Commit actions only take commit columns; a lone commit is assigned at once."""
        self.cmt_ok[s] = 0
        cc = self.candidates(c, 2)
        for a in self.commits(s).tolist():
            self.cmt_ok[s, a, cc] = 1
            self.cand_ok[s, a] = 0
            self.cand_ok[s, a, cc] = 1

    def commit_cols(self, s: int, a: int) -> np.ndarray:
        c = int(self.s_canon[s])
        if c < 0:
            return np.zeros(0, dtype=np.int64)
        if int(self.s_ident[s]):
            return np.array([a], dtype=np.int64)
        return np.flatnonzero(self.cmt_ok[s, a, :A_MAX] > 0).astype(np.int64)

    def commit_feedback(self, s: int, a: int, cols: np.ndarray, pred: np.ndarray, r: float) -> None:
        """Rule out commit columns whose canonical payout prediction is contradicted; propagate capacity 1."""
        bad = cols[np.abs(pred - r) > DEV_TOL]
        if bad.size == 0 or bad.size == cols.size:
            return
        self.cmt_ok[s, a, bad] = 0
        left = np.flatnonzero(self.cmt_ok[s, a, :A_MAX] > 0)
        if left.size == 1:
            for b in self.commits(s).tolist():
                if b != a and self.cmt_ok[s, b, int(left[0])] and np.flatnonzero(self.cmt_ok[s, b, :A_MAX]).size > 1:
                    self.cmt_ok[s, b, int(left[0])] = 0
        self.version[s] += 1

    def _fill_inf_col(self, s: int, nA: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
        """Once all finite-capacity unary columns are full in a hypothesis row, remaining unary actions take the
        single unlimited-capacity identity/null column."""
        ucols = self.candidates(c, 1)
        cap = self.capacity(c)
        fin = ucols[cap[ucols] <= A_MAX]
        inf_c = ucols[cap[ucols] > A_MAX]
        keep = np.ones(nA.shape[0], dtype=bool)
        if fin.size == 0 or inf_c.size != 1:
            return nA, keep
        c_inf = int(inf_c[0])
        un_acts = self.unary(s)
        cnt = AL.column_counts(nA)
        full_r = np.flatnonzero(np.all(cnt[:, fin] >= cap[fin][None, :], axis=1))
        for r in full_r.tolist():
            rem = un_acts[nA[r, un_acts] < 0]
            if rem.size == 0:
                continue
            if np.any(self.cand_ok[s, rem, c_inf] == 0):
                keep[r] = False
            else:
                nA[r, rem] = c_inf
        return nA, keep

    def _vs_add(self, s: int, k: int) -> None:
        c = int(self.s_canon[s])
        n = int(self.hyp_n[s])
        if n == 0:
            return
        a, u, v = (int(x) for x in self.obs[s, k])
        d = int(self.s_meta[s, 1])
        if (k == 0 or n > 32) and int(self.hA[s, 0, a]) < 0 and np.all(self.hA[s, :n, a] < 0):
            self.soft_prior(s, c)
        hA, hV, hVi = (x[s, :n].astype(np.int64) for x in (self.hA, self.hV, self.hVi))
        nA, nV, nVi = AL.vs_extend(hA, hV, hVi, self.obs[s, :k, 0], self.obs[s, :k, 1], self.obs_d[s, :k], a, u, v,
                                   self.obs_d[s, k], self.c_T[c], self.c_D[c], self.cands_for(s, a),
                                   int(self.c_meta[c, 1]), d, self.capacity(c))
        if nA.shape[0] > 0:
            nA, keep_r = self._fill_inf_col(s, nA, c)
            nA, nV, nVi = nA[keep_r], nV[keep_r], nVi[keep_r]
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

    # ------------------------------------------------------------------ rank alignment (total-order entries)
    def _rk_rows(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = int(self.rk_n[s])
        return (self.rk_A[s, :n].astype(np.int64), self.rk_R[s, :n].astype(np.int64), self.rk_F[s, :n] > 0)

    def _rk_store(self, s: int, A: np.ndarray, R: np.ndarray, F: np.ndarray) -> None:
        m = min(A.shape[0], RK_CAP)
        if A.shape[0] > RK_CAP:
            self.s_trunc[s] = 1
        self.rk_A[s] = -1
        self.rk_R[s] = AL.RK_UN
        self.rk_F[s] = 0
        self.rk_A[s, :m] = A[:m]
        self.rk_R[s, :m] = R[:m]
        self.rk_F[s, :m] = F[:m]
        self.rk_n[s] = m

    def _rk_consume(self, s: int, a: int, u: int, v: int, log: bool) -> int:
        """Feed one observation to the rank rows. Returns 1 changed, 0 unchanged / deferred, -1 contradiction."""
        c = int(self.s_canon[s])
        if int(self.rk_n[s]) == 0:
            A0 = np.full(A_MAX, -1, dtype=np.int64)
            for b in self.commits(s).tolist():
                cc = np.flatnonzero(self.cmt_ok[s, b, :A_MAX] > 0)
                if cc.size == 1:
                    A0[b] = int(cc[0])
            R0, F0 = AL.rk_init(u)
            self._rk_store(s, A0[None], R0[None], F0[None])
        A, R, F = self._rk_rows(s)
        out = AL.rk_extend(A, R, F, a, u, v, self.cands_for(s, a), self.steps_of(c), self.capacity(c))
        if out is None:
            self.pend.append((s, a, u, v))
            return 0
        if out[0].shape[0] == 0:
            return -1
        same = (out[0].shape == A.shape and np.array_equal(out[0], A) and np.array_equal(out[1], R)
                and np.array_equal(out[2], F))
        self._rk_store(s, *out)
        if not same:
            self._rk_retry(s)
        return 0 if same else 1

    def _rk_retry(self, s: int) -> None:
        """Deferred observations whose states have become ranked are consumed (repeat until no progress)."""
        c = int(self.s_canon[s])
        progress = True
        while progress:
            progress = False
            keep = []
            for (t, a, u, v) in self.pend:
                if t != s:
                    keep.append((t, a, u, v))
                    continue
                A, R, F = self._rk_rows(s)
                out = AL.rk_extend(A, R, F, a, u, v, self.cands_for(s, a), self.steps_of(c), self.capacity(c))
                if out is None:
                    keep.append((t, a, u, v))
                elif out[0].shape[0] > 0:
                    self._rk_store(s, *out)
                    progress = True
            self.pend = keep

    def end_episode(self) -> None:
        self.pend = []

    def rank_model(self, s: int) -> tuple:
        """Rank scope planner model (align.rk_model), cached per scope version."""
        key = (s, int(self.version[s]), int(self.c_version[0]), len(self.pend))
        if self._rk_key == key:
            return self._rk_val
        c = int(self.s_canon[s])
        A, R, F = self._rk_rows(s)
        self._rk_val = AL.rk_model(A, R, F, self.steps_of(c), int(self.s_meta[s, 0]))
        self._rk_key = key
        return self._rk_val

    def aligned(self, s: int) -> bool:
        if int(self.s_mode[s]) == 1:
            return bool(self.s_canon[s] >= 0 and self.rk_n[s] > 0)
        return bool(self.s_canon[s] >= 0 and self.hyp_n[s] > 0)

    def identified(self, s: int) -> bool:
        """Every raw action has one canonical column in every surviving row."""
        na = int(self.s_meta[s, 0])
        if int(self.s_mode[s]) == 1:
            n = int(self.rk_n[s])
            A = self.rk_A[s, :n, :na]
            return bool(n > 0 and np.all(A >= 0) and np.all(A == A[0][None, :]))
        n = int(self.hyp_n[s])
        return bool(self.aligned(s) and np.all(self.hA[s, :n, :na] >= 0))

    # ------------------------------------------------------------------ model for the planner
    def model(self, s: int) -> tuple[np.ndarray, ...]:
        """(act_c[A_MAX], T[NC, W], Dw[NC, W, D_MAX], known[A_MAX, W], ndist[A_MAX, W], n_states, aligned)."""
        key = (s, int(self.version[s]), int(self.c_version[0]), len(self.pend), bool(self.opt))
        if self._model_key == key:
            return self._model_val
        self._model_val = self._model(s)
        self._model_key = key
        return self._model_val

    def _model(self, s: int) -> tuple[np.ndarray, ...]:
        na, d, ns = (int(x) for x in self.s_meta[s])
        if self.aligned(s) and int(self.s_mode[s]) == 1:
            return self._rank_planner_model(s)
        if self.aligned(s):
            c = int(self.s_canon[s])
            n = int(self.hyp_n[s])
            nst = int(self.c_meta[c, 1])
            act_c, T, Dw, known, nd = AL.vs_model(self.hA[s, :n].astype(np.int64), self.hV[s, :n].astype(np.int64),
                                                   self.hVi[s, :n].astype(np.int64), self.hQ[s, :n], self.hP[s, :n],
                                                   self.c_T[c], self.c_D[c], na, nst, d)
            if not self._frozen and self.s_aligned_at[s] < 0 and self.complete(known, act_c, na, nst):
                self.s_aligned_at[s] = int(self.obs_n[s])
            return act_c, T, Dw, known, nd, nst, 1
        T = np.full((NC, M_MAX), -1, dtype=np.int64)
        T[:A_MAX] = self.emp_next[s]
        Dw = np.zeros((NC, M_MAX, D_MAX), dtype=np.int64)
        Dw[:A_MAX] = self.emp_disp[s]
        known = (self.emp_n[s] > 0) & (self.emp_bad[s] == 0)
        known[na:] = False
        known[self.commits(s)] = True  # a commit's outcome (terminal) is known; its payout is the reward model's
        T[self.commits(s), :] = np.arange(M_MAX)[None, :]
        act_c = np.where(np.arange(A_MAX) < na, np.arange(A_MAX), -1)
        nd = np.where(known, 1, 2).astype(np.int64)
        return act_c, T, Dw, known, nd, max(ns, 1), 0

    def _rank_planner_model(self, s: int) -> tuple[np.ndarray, ...]:
        na, _, ns = (int(x) for x in self.s_meta[s])
        lo, S, off0, ms0, _, act_c, known_s, kopt, Tr = self.rank_model(s)
        T = np.tile(np.arange(MP), (NC, 1))
        known = np.zeros((A_MAX, MP), dtype=bool)
        idx = self.rank_index(s)
        nst = S + int((idx[:ns] >= S).sum())
        kk = kopt | known_s if self.opt else known_s
        for a in range(na):
            c = int(act_c[a])
            if c < 0:
                continue
            if self.s_ar[s, a] == 2:
                known[a, :nst] = True
                continue
            T[c, :S] = Tr[a, :S]
            known[a, :S] = kk[a, :S]
        # unranked visited states: their empirical transitions
        for u in np.flatnonzero(idx[:ns] >= S).tolist():
            pu = int(idx[u])
            for a in self.unary(s).tolist():
                c = int(act_c[a])
                if c < 0 or self.emp_n[s, a, u] == 0 or self.emp_bad[s, a, u] > 0:
                    continue
                w = int(self.emp_next[s, a, u])
                T[c, pu] = int(idx[w]) if w >= 0 else pu
                known[a, pu] = True
        Dw = np.zeros((NC, MP, D_MAX), dtype=np.int64)
        nd = np.where(known, 1, 2).astype(np.int64)
        return act_c, T, Dw, known, nd, max(nst, 1), 1

    def rank_index(self, s: int) -> np.ndarray:
        """Planner index of every raw state slot of a rank scope: relative rank - lo, else S + k (unranked)."""
        lo, S, _, _, ridx, _, _, _, _ = self.rank_model(s)
        ns = int(self.s_meta[s, 2])
        idx = np.full(M_MAX, -1, dtype=np.int64)
        idx[:ns] = ridx[:ns]
        extra = np.flatnonzero(idx[:ns] < 0)
        idx[extra] = S + np.arange(extra.size)
        return idx

    @staticmethod
    def complete(known: np.ndarray, act_c: np.ndarray, na: int, nst: int) -> bool:
        """Every raw action assigned and every prediction from every canonical state agreed."""
        return bool(np.all(act_c[:na] >= 0) and known[:na, :nst].all())

    def hyp_disp(self, s: int, a: int, rs: int) -> tuple[bool, np.ndarray, np.ndarray]:
        """World displacements of raw action a from raw state rs over every surviving hypothesis row and, where
        a is unassigned, every canonical candidate: (defined, disp[k, D], resolved[k])."""
        n = int(self.hyp_n[s])
        if not self.aligned(s) or int(self.s_mode[s]) == 1 or rs < 0 or n == 0:
            return False, np.zeros((0, D_MAX)), np.zeros(0, dtype=bool)
        c = int(self.s_canon[s])
        va = self.hV[s, :n, rs].astype(np.int64)
        if np.any(va < 0):
            return False, np.zeros((0, D_MAX)), np.zeros(0, dtype=bool)
        ca = self.hA[s, :n, a].astype(np.int64)
        cand = self.cands_for(s, a)
        rows = np.concatenate([np.flatnonzero(ca >= 0), np.repeat(np.flatnonzero(ca < 0), cand.size)])
        cols = np.concatenate([ca[ca >= 0], np.tile(cand, int((ca < 0).sum()))])
        used = AL.column_counts(self.hA[s, :n].astype(np.int64))[rows, np.clip(cols, 0, NC - 1)]
        assigned = np.arange(rows.size) < int((ca >= 0).sum())
        keep = assigned | (used < self.capacity(c)[np.clip(cols, 0, NC - 1)])
        rows, cols = rows[keep], cols[keep]
        Dl = self.c_D[c, cols, va[rows]]
        dw = np.einsum("nij,nj->ni", self.hQ[s, rows], Dl)
        pw = np.einsum("nij,nj->ni", self.hP[s, rows], dw)
        res = np.sqrt(((dw - pw) ** 2).sum(axis=1)) < 1e-3
        turn = self.c_T[c, cols, va[rows]] != va[rows]
        d = int(self.s_meta[s, 1])
        tr_p = np.trace(self.hP[s, rows], axis1=1, axis2=2)
        cod1 = (~res) & (np.abs(dw).sum(axis=1) >= 1e-9) & (tr_p >= float(d - 1) - 1e-3)
        if cod1.any():
            dw2 = pw[cod1] + pw[cod1] - dw[cod1]
            res[cod1] = True
            dw = np.concatenate([dw, dw2], axis=0)
            res = np.concatenate([res, np.ones(int(cod1.sum()), dtype=bool)], axis=0)
            cols = np.concatenate([cols, cols[cod1]], axis=0)
            turn = np.concatenate([turn, turn[cod1]], axis=0)
        self._last_cols = cols
        self._last_turn = turn
        return True, dw, res | (np.abs(dw).sum(axis=1) < 1e-9)

    def canon_state(self, s: int, raw_slot: int) -> int:
        """Planner-coordinate state of a raw state slot."""
        if raw_slot < 0:
            return -1
        if self.aligned(s) and int(self.s_mode[s]) == 1:
            return int(self.rank_index(s)[raw_slot])
        if self.aligned(s):
            return int(self.hV[s, 0, raw_slot])
        return raw_slot

    def raw_of(self, s: int, v: int) -> int:
        if v < 0:
            return -1
        if self.aligned(s) and int(self.s_mode[s]) == 1:
            hit = np.flatnonzero(self.rank_index(s) == v)
            return int(hit[0]) if hit.size else -1
        if self.aligned(s):
            return int(self.hVi[s, 0, v])
        return v if v < int(self.s_meta[s, 2]) else -1

    def state_rank(self, s: int) -> tuple[np.ndarray, int]:
        """(rank of every planner state or -1, ladder length) for reward features; (-1s, 0) without an order."""
        out = np.full(MP, -1, dtype=np.int64)
        if not self.aligned(s):
            return out, 0
        c = int(self.s_canon[s])
        if int(self.s_mode[s]) == 1:
            lo, S, off0, ms0, _, _, _, _, _ = self.rank_model(s)
            r = off0 + lo + np.arange(S)
            out[:S] = np.where((r >= 0) & (r <= ms0 - 1), r, -1)
            return out, ms0
        if int(self.c_lin[c]):
            ns = int(self.c_meta[c, 1])
            out[:ns] = self.c_rank[c, :ns]
            return out, ns
        return out, 0

    def overwrite_canon(self, s: int, a: int, v: int, v2: int, dl: np.ndarray) -> int:
        """Destructive control only: write a surprising transition into the shared canonical entry.
        Returns the overwritten canonical column (-1 when nothing was written)."""
        if not self.aligned(s) or v < 0 or v2 < 0:
            return -1
        c = int(self.s_canon[s])
        if int(self.s_mode[s]) == 1:
            ca = int(self.rk_A[s, 0, a])
            ns = int(self.c_meta[c, 1])
            if ca < 0 or ca == NULL or v >= ns or v2 >= ns:
                return -1
            inv = np.full(M_MAX, -1, dtype=np.int64)
            inv[self.c_rank[c, :ns]] = np.arange(ns)
            self.c_T[c, ca, inv[v]] = inv[v2]
            self.c_shift[c, ca] = 0
        else:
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

    # ------------------------------------------------------------------ rewards
    def record_reward(self, s: int, slot: int, a: int, r: float) -> None:
        if self.s_ar[s, a] == 2:
            n = int(self.rw_n[s])
            i = n if n < RW_CAP else n % RW_CAP
            self.rw_slot[s, i] = slot
            self.rw_a[s, i] = a
            self.rw_r[s, i] = r
            self.rw_n[s] = n + 1
        else:
            self.rs_sum[s] += r
            self.rs_n[s] += 1.0

    def record_step(self, s: int, slot: int, r: float, nxt: int, start: int) -> None:
        if self.tr_cap <= 1:
            return
        n = int(self.tr_n[s])
        i = n if n < self.tr_cap else n % self.tr_cap
        self.tr[s, i] = (slot, r, nxt, start)
        self.tr_n[s] = n + 1

    def slot_feats(self, s: int, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Features of raw state slots (and whether they are available: rank known or cv scope)."""
        slots = np.asarray(slots, dtype=np.int64)
        dv = int(self.s_dv[s])
        rn = np.zeros(slots.size)
        ok = np.zeros(slots.size, dtype=bool)
        if dv > 0:
            ok[:] = True
        else:
            rk, ms = self.state_rank(s)
            if ms > 0:
                pv = np.array([self.canon_state(s, int(u)) for u in slots.tolist()], dtype=np.int64)
                r = np.where(pv >= 0, rk[np.clip(pv, 0, MP - 1)], -1)
                ok = r >= 0
                rn = np.where(ok, r / max(ms - 1, 1), 0.0)
        cv = self.s_cv[s, np.clip(slots, 0, M_MAX - 1)]
        return VL.feats(rn, cv), ok

    def fit_scope(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Live ridge fit of the scope's own reward observations: (W[NC, NF], fitted[NC], design rows per column)."""
        n = int(min(self.rw_n[s], RW_CAP))
        W = np.zeros((NC, VL.NF))
        fit = np.zeros(NC, dtype=bool)
        Phi, ok = self.slot_feats(s, self.rw_slot[s, :n])
        for a in self.commits(s).tolist():
            m = (self.rw_a[s, :n] == a) & ok
            if m.any():
                W[a] = VL.ridge(Phi[m], self.rw_r[s, :n][m])
                fit[a] = True
        return W, fit, Phi

    def snapshot_rewards(self, s: int, final: bool, refresh: bool = False) -> bool:
        """Canonical reward snapshot from the source scope (ridge per column, per-state means, LSTD weights)."""
        c = int(self.s_canon[s])
        if c < 0 or not int(self.s_ident[s]) or (int(self.c_wset[c]) == 2 and not refresh) or self.commits(s).size == 0:
            return False
        W, fit, _ = self.fit_scope(s)
        if self.rs_n[s] > 0:
            W[:A_MAX][self.s_ar[s] == 1] = 0.0
            for a in self.unary(s).tolist():
                W[a, 0] = self.rs_sum[s] / self.rs_n[s]
        self.c_w[c] = W
        n = int(min(self.rw_n[s], RW_CAP))
        self.c_tab[c] = 0.0
        self.c_tabn[c] = 0.0
        np.add.at(self.c_tab[c], (self.rw_a[s, :n], self.rw_slot[s, :n]), self.rw_r[s, :n])
        np.add.at(self.c_tabn[c], (self.rw_a[s, :n], self.rw_slot[s, :n]), 1.0)
        self.c_tab[c] = np.where(self.c_tabn[c] > 0, self.c_tab[c] / np.maximum(self.c_tabn[c], 1.0), 0.0)
        if self.tr_cap > 1:
            self.c_lw[c] = self.fit_lstd(s)
        self.c_wset[c] = 2 if final else 1
        self.c_version[0] += 1
        return True

    def design_identifiable(self, s: int) -> bool:
        """Every state's features are determined by the observed commit design of every commit column."""
        n = int(min(self.rw_n[s], RW_CAP))
        Phi, ok = self.slot_feats(s, self.rw_slot[s, :n])
        ns = int(self.s_meta[s, 2])
        Pq, okq = self.slot_feats(s, np.arange(ns))
        if not okq.all():
            return False
        for a in self.commits(s).tolist():
            m = (self.rw_a[s, :n] == a) & ok
            if not VL.identifiable(Phi[m], Pq).all():
                return False
        return True

    def fit_lstd(self, s: int, gamma: float = 0.98, lam: float = 0.5) -> np.ndarray:
        n = int(min(self.tr_n[s], self.tr_cap))
        if n == 0:
            return np.zeros(VL.NF)
        tr = self.tr[s, :n]
        slots = tr[:, 0].astype(np.int64)
        nxt = tr[:, 2].astype(np.int64)
        phi, ok = self.slot_feats(s, slots)
        phn, okn = self.slot_feats(s, np.maximum(nxt, 0))
        phn = np.where(((nxt >= 0) & okn)[:, None], phn, 0.0)
        m = ok
        A, b = VL.lstd_stats(phi[m], tr[m, 1], phn[m], tr[m, 3] > 0, gamma, lam)
        return VL.lstd_solve(A, b)

    def destructive_refit(self, c: int, col: int, phi: np.ndarray, r: float) -> None:
        """Destructive control: a contradicting payout joins the canonical regression of its column and the
        shared weights are refit (no protection of the other states)."""
        s = int(self.c_meta[c, 3])
        n = int(self.cx_n[c])
        if n < CX_CAP:
            self.cx_phi[c, n] = phi
            self.cx_r[c, n] = r
            self.cx_col[c, n] = col
            self.cx_n[c] = n + 1
        k = int(min(self.rw_n[s], RW_CAP))
        P0, ok = self.slot_feats(s, self.rw_slot[s, :k])
        m = (self.rw_a[s, :k] == col) & ok
        mx = self.cx_col[c, : int(self.cx_n[c])] == col
        Phi = np.concatenate([P0[m], self.cx_phi[c, : int(self.cx_n[c])][mx]])
        y = np.concatenate([self.rw_r[s, :k][m], self.cx_r[c, : int(self.cx_n[c])][mx]])
        if Phi.shape[0]:
            self.c_w[c, col] = VL.ridge(Phi, y)
            self.c_version[0] += 1

    def arrays(self) -> list[np.ndarray]:
        return [self.c_n, self.c_meta, self.c_T, self.c_D, self.c_cls, self.c_sig, self.c_J, self.c_commit, self.c_lin,
                self.c_rank, self.c_plt, self.c_shift, self.c_step, self.c_nfix, self.c_nim, self.c_cv, self.c_axis,
                self.c_w, self.c_wset, self.c_tab, self.c_tabn, self.c_lw, self.cx_phi, self.cx_r, self.cx_col,
                self.cx_n, self.c_version, self.s_n, self.s_key, self.s_meta, self.s_dv, self.s_raw, self.s_ar, self.s_par, self.s_mut,
                self.s_st, self.s_cv, self.s_trial, self.emp_next, self.emp_disp, self.emp_n, self.emp_bad, self.obs,
                self.obs_d, self.obs_n, self.s_canon, self.s_mode, self.s_ident, self.s_tried, self.s_aligned_at,
                self.hyp_n, self.hA, self.hV, self.hVi, self.hQ, self.hP, self.s_PA, self.s_trunc, self.cand_ok,
                self.cmt_ok, self.f_inv, self.f_inv_set, self.rk_n, self.rk_A, self.rk_R, self.rk_F, self.p_key,
                self.p_pairs, self.p_n, self.p_seen, self.sl, self.sl_n, self.rw_n, self.rw_slot, self.rw_a, self.rw_r,
                self.rs_sum, self.rs_n, self.tr_n, self.tr, self.version]

    def byte_groups(self) -> tuple[int, int, int]:
        """(reward regression / snapshot bytes, LSTD trajectory bytes, everything else) for cost reporting."""
        rew = sum(int(x.nbytes) for x in (self.c_w, self.c_wset, self.c_tab, self.c_tabn, self.c_lw, self.cx_phi,
                                          self.cx_r, self.cx_col, self.cx_n, self.rw_n, self.rw_slot, self.rw_a,
                                          self.rw_r, self.rs_sum, self.rs_n))
        trj = int(self.tr.nbytes + self.tr_n.nbytes)
        return rew, trj, sum(int(x.nbytes) for x in self.arrays()) - rew - trj

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
        self._model_key = None
