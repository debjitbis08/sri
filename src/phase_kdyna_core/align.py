"""Dimension-general, label-free operator alignment (Pillar 2).

A kinematic table maps (action a, discrete focal state v) -> (next state, displacement in R^d), for any
d in [0, D_MAX] and any numbers of actions and states. Alignment of a new scope against a canonical bank
entry has three parts, none of which enumerates a symmetry group:

1. Operator signatures and interactions (from partial tables): sigma_a in R^10 (arity, focal mutation rate,
   partner mutation rate, mean |delta|, var |delta|, self-inverse rate, idempotence rate, inverse-in-set,
   1/cycle length, discrete-change rate) and the 6-channel operator-incidence tensor J_ab (K.3, ULTRA-style):
   channels 0-2 from the kinematic table (commutation, inverse pairing, conjugation) and channels 3-5 from
   interaction statistics (`interaction_channels`): 3 ht causal enabling (rate at which a's post-condition flips
   b's guard from 0 to 1), 4 hh slot exclusivity (a's partner-slot effect is undone by b, e.g. acquire vs drop),
   5 tt shared partner-prototype support.
2. Rectangular soft assignment (`soft_align`): canonical operators are padded to A~ = max(A_new, A_c) with
   null (identity) operators; K_ALT alternations of Sinkhorn over actions (unary signature distance +
   FAQ quadratic gradient on J + transition mismatch), Sinkhorn over states (transition agreement), and
   weighted orthogonal Procrustes for the frame Q (Schonemann 1966). Its output ranks bank entries and
   orders / ranks the exact hypotheses below.
3. Exact consistency filter (`vs_extend`): hypotheses h = (pi_A, pi_V) are partial injective assignments
   stored as fixed-width integer rows. Every clean observation (a, u -> v, delta) keeps only rows with
   T[pi_A a, pi_V u] = pi_V v and a displacement Gram matrix equal to the observed one (equal Gram
   matrices <=> an orthogonal Q exists). Q per row is the Procrustes solution Q = U V^T of
   C = sum_j delta_j Delta_j^T, with resolved projector Pi_res = sum_{sigma_j > 1e-3} u_j u_j^T.
   A prediction is *known* only if every surviving row predicts the same observable outcome and the
   predicted displacement lies in every row's resolved subspace.

K.2 additions for d_c = 0 scopes (K.3: gauge-invariant orientation, two-sided ranges):
4. Closed-table order invariants (`order_invariants`, computed only on an empirically closed scope when the canonical
   entry is written): n_fix(a), n_im(a) and the Hamiltonian chain criterion (an operator acyclic off its fixed points
   with n_fix = 1 and n_im = M - 1 defines a total order); otherwise only the reachability DAG of the acyclic
   operators is recorded (a partial order). On a total order, every operator with r(T_a v) = clip(r(v) + delta_a, 0,
   M - 1) for one integer delta_a is a length-parametric rank shift. On a reversible ladder both the increment and
   the decrement are Hamiltonian generators; the +1 direction is never chosen by raw action order: (rule 1) toward
   the multi-preimage sink of an acyclic operator b with 1 < M - n_im(b) < M - 1 (so its step is positive), else
   (rule 2) along a non-negative covariance of rank with observed commit payouts.
5. Online rank alignment (`rk_extend`, `rk_model`) of a d_c = 0 scope of unknown length M_s to a total-order entry:
   rows hold a partial operator assignment, relative integer ranks of visited raw states (anchor = 0, RK_UN = unseen)
   and a feasibility bitmap F[off, M_s] over the anchor's absolute rank and the ladder length. Clamped self-loops pin
   endpoints; partial clamped moves of |delta| >= 2 are explicit branches; injectivity forbids two visited states on
   one rank. Unvisited raw states stay unranked until a transition links them to a ranked state.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .state import A_MAX, D_MAX, M_MAX

SIG_DIM = 10
J_DIM = 6
K_ALT = 8
SK_ITERS = 12
H_CAP = 256
TOL = 1e-6
RES_TOL = 1e-3


# ---------------------------------------------------------------------- signatures from (partial) tables
def compose(T: np.ndarray, D: np.ndarray, a: int, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply action a to states v (vector): (next states, displacements)."""
    nv = T[a, v]
    return nv, D[a, v]


def _rms_step_scale(D_arr: np.ndarray) -> float:
    """Empirical RMS non-zero displacement length sigma_hat_D (1.0 on integer grids or when no motion observed)."""
    if D_arr.size == 0:
        return 1.0
    d64 = D_arr.astype(np.float64)
    if not bool(np.any(np.abs(d64 - np.rint(d64)) > 1e-4)):
        return 1.0
    sq = (d64 ** 2).sum(axis=-1)
    nz = sq[sq > 1e-12]
    return float(np.sqrt(nz.mean())) if nz.size > 0 else 1.0


def signatures(T: np.ndarray, D: np.ndarray, known: np.ndarray, nact: int, nst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sigma[A_MAX, SIG_DIM], sig_mask[A_MAX, SIG_DIM] (computable dims), J[A_MAX, A_MAX, J_DIM]."""
    sig = np.zeros((A_MAX, SIG_DIM))
    msk = np.zeros((A_MAX, SIG_DIM))
    J = np.zeros((A_MAX, A_MAX, J_DIM))
    if nact > 0 and nst > 0:
        d_sc = _rms_step_scale(D[:nact, :nst])
        if abs(d_sc - 1.0) > 1e-6:
            D = D / d_sc
    states = np.arange(nst)
    full = np.zeros(A_MAX, dtype=bool)
    for a in range(nact):
        ks = np.flatnonzero(known[a, :nst])
        if ks.size == 0:
            continue
        nrm = np.sqrt((D[a, ks] ** 2).sum(axis=1))
        chg = T[a, ks] != ks
        sig[a, 0] = 1.0
        sig[a, 1] = float(((nrm > TOL) | chg).mean())
        sig[a, 2] = 0.0
        sig[a, 3] = float(nrm.mean())
        sig[a, 4] = float(nrm.var())
        sig[a, 9] = float(chg.mean())
        msk[a, [0, 1, 2, 3, 4, 9]] = 1.0
        full[a] = ks.size == nst and nst > 0
    for a in range(nact):
        if not full[a]:
            continue
        v1, d1 = compose(T, D, a, states)
        v2, d2 = compose(T, D, a, v1)
        sig[a, 5] = float(((v2 == states) & (np.abs(d1 + d2).sum(axis=1) < TOL)).mean())
        sig[a, 6] = float(((v2 == v1) & (np.abs(d2).sum(axis=1) < TOL)).mean())
        cyc = np.zeros(nst)
        cur = states.copy()
        done = np.zeros(nst, dtype=bool)
        for m in range(1, nst + 1):
            cur = T[a, cur]
            hit = (cur == states) & ~done
            cyc[hit] = m
            done |= hit
        cyc[~done] = nst + 1
        sig[a, 8] = float((1.0 / cyc).mean())
        msk[a, 5:9] = 1.0
    for a in range(nact):
        if not full[a]:
            continue
        va, da = compose(T, D, a, states)
        for b in range(nact):
            if not full[b]:
                continue
            vb, db = compose(T, D, b, states)
            vab, dab = compose(T, D, b, va)
            vba, dba = compose(T, D, a, vb)
            J[a, b, 0] = float(((vab == vba) & (np.abs(da + dab - db - dba).sum(axis=1) < TOL)).mean())
            J[a, b, 1] = float(((vab == states) & (np.abs(da + dab).sum(axis=1) < TOL)).mean())
        sig[a, 7] = float((J[a, :nact, 1] > 1 - TOL).any())
    for a in range(nact):
        if not full[a]:
            continue
        inv = np.flatnonzero(J[:nact, a, 1] > 1 - TOL)
        if inv.size == 0:
            continue
        ai = int(inv[0])
        va, da = compose(T, D, a, states)
        for b in range(nact):
            if not full[b]:
                continue
            vb, db = compose(T, D, b, va)
            vi, di = compose(T, D, ai, vb)
            best = 0.0
            for c in range(nact):
                if not full[c]:
                    continue
                vc, dc = compose(T, D, c, states)
                best = max(best, float(((vi == vc) & (np.abs(da + db + di - dc).sum(axis=1) < TOL)).mean()))
            J[a, b, 2] = best
    return sig, msk, J


def interaction_channels(J: np.ndarray, enable: np.ndarray, excl: np.ndarray, share: np.ndarray, nact: int) -> np.ndarray:
    """Channels 3-5 of J from interaction statistics over raw (or canonical) actions:
    enable[a, b] = rate at which a's post-condition satisfied a requirement of b's success (ht),
    excl[a, b] = rate at which b undid a's partner-slot effect (hh), share[a, b] = shared partner-prototype support (tt)."""
    out = J.copy()
    n = int(nact)
    out[:n, :n, 3] = enable[:n, :n]
    out[:n, :n, 4] = excl[:n, :n]
    out[:n, :n, 5] = share[:n, :n]
    return out


def action_classes(T: np.ndarray, D: np.ndarray, nact: int, nst: int) -> np.ndarray:
    """Class representative per canonical action: actions with identical full tables share a class."""
    cls = np.arange(A_MAX, dtype=np.int64)
    for a in range(nact):
        for b in range(a):
            if cls[b] == b and np.array_equal(T[a, :nst], T[b, :nst]) and np.allclose(D[a, :nst], D[b, :nst]):
                cls[a] = b
                break
    return cls


# ---------------------------------------------------------------------- rectangular soft assignment
def sinkhorn(K: np.ndarray, iters: int) -> np.ndarray:
    P = K + 1e-12
    for _ in range(int(iters)):
        P = P / P.sum(axis=1, keepdims=True)
        P = P / np.maximum(P.sum(axis=0, keepdims=True), 1.0)
    return P


def lap(cost: np.ndarray) -> np.ndarray:
    """Rectangular linear assignment (rows -> columns, rows <= columns)."""
    r, c = linear_sum_assignment(cost)
    out = np.full(cost.shape[0], -1, dtype=np.int64)
    out[r] = c
    return out


def procrustes(C: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched orthogonal Procrustes on C[..., d, d] = sum delta Delta^T: (Q, Pi_res, rank)."""
    shp = C.shape[:-2]
    Q = np.zeros(shp + (D_MAX, D_MAX))
    P = np.zeros(shp + (D_MAX, D_MAX))
    rk = np.zeros(shp, dtype=np.int64)
    if d == 0:
        return Q, P, rk
    U, S, Vt = np.linalg.svd(C[..., :d, :d])
    Q[..., :d, :d] = U @ Vt
    res = S > RES_TOL
    Ur = U * res[..., None, :]
    P[..., :d, :d] = Ur @ np.swapaxes(Ur, -1, -2)
    rk[...] = res.sum(axis=-1)
    return Q, P, rk


def soft_align(sig_n: np.ndarray, msk_n: np.ndarray, J_n: np.ndarray, n_new: int, sig_c: np.ndarray,
               J_c: np.ndarray, nact_c: int, T_c: np.ndarray, D_c: np.ndarray, nst_c: int, obs: np.ndarray,
               obs_d: np.ndarray, d: int, m_new: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """K_ALT alternations of rectangular Sinkhorn/FAQ (actions, states) and Procrustes (frame).

    obs: int64[n, 3] rows (raw action, raw state, raw next state); obs_d: float[n, D_MAX] displacements.
    Returns (P_A[A_MAX, A_MAX + 1] incl. null column at index nact_c, P_V[M_MAX, M_MAX], Q, cost).
    """
    na = max(n_new, 1)
    nt = max(n_new, nact_c + 1)  # padded canonical operator count (null operators share column nact_c)
    sc = np.zeros((nt, SIG_DIM))
    sc[:nact_c] = sig_c[:nact_c]
    sc[nact_c:, 0] = 1.0  # null operators: arity 1, no mutation, zero displacement
    sc[nact_c:, 5] = 1.0
    sc[nact_c:, 6] = 1.0
    sc[nact_c:, 8] = 1.0
    Jp = np.zeros((nt, nt, J_DIM))
    Jp[:nact_c, :nact_c] = J_c[:nact_c, :nact_c]
    Tp = np.zeros((nt, M_MAX), dtype=np.int64)
    Tp[:nact_c] = T_c[:nact_c]
    Tp[nact_c:] = np.arange(M_MAX)[None, :]
    Dp = np.zeros((nt, M_MAX, D_MAX))
    Dp[:nact_c] = D_c[:nact_c]
    Dp_s = Dp
    obs_ds = obs_d
    if d > 0:
        sc_c_d = _rms_step_scale(Dp[:nact_c, :nst_c, :d]) if (nact_c > 0 and nst_c > 0) else 1.0
        sc_o_d = _rms_step_scale(obs_d[:, :d]) if obs_d.shape[0] > 0 else sc_c_d
        if abs(sc_c_d - 1.0) > 1e-6:
            Dp_s = Dp / sc_c_d
        if abs(sc_o_d - 1.0) > 1e-6:
            obs_ds = obs_d / sc_o_d
    mu = msk_n[:na]
    C_sig = (((sig_n[:na, None, :] - sc[None, :, :]) ** 2) * mu[:, None, :]).sum(axis=2)
    PA = sinkhorn(np.exp(-C_sig / 0.25), SK_ITERS)
    ms = max(m_new, 1)
    PV = np.full((ms, nst_c), 1.0 / max(nst_c, 1))
    Q = np.eye(D_MAX)
    cost = float((PA * C_sig).sum())
    oa, ou, ov = obs[:, 0], obs[:, 1], obs[:, 2]
    for _ in range(K_ALT):
        # frame: weighted Procrustes over observed displacements
        if d > 0 and obs.shape[0]:
            W = PA[oa][:, :, None] * PV[ou][:, None, :nst_c]  # [n, nt, M]
            pred = np.einsum("ncm,cmk->nk", W, Dp[:, :nst_c, :])
            Cm = np.einsum("ni,nj->ij", obs_d[:, :d], pred[:, :d])
            Q = procrustes(Cm[None], d)[0][0]
        # states: transition agreement
        if obs.shape[0]:
            agree = np.zeros((ms, nst_c))
            wa_all = PA[oa, :nt]  # [n, nt]
            nxt_all = Tp[:nt, :nst_c]  # [nt, M]
            score_all = PV[ov][:, nxt_all] * wa_all[:, :, None]  # [n, nt, M]
            if d > 0:
                disp_all = np.einsum("cmk,lk->cml", Dp_s[:nt, :nst_c, :d], Q[:d, :d])
                err_all = ((obs_ds[:, None, None, :d] - disp_all[None]) ** 2).sum(axis=3)
                contrib = (score_all - 0.5 * wa_all[:, :, None] * err_all).sum(axis=1)
            else:
                contrib = score_all.sum(axis=1)
            np.add.at(agree, ou, contrib)
            PV = sinkhorn(np.exp(agree - agree.max(axis=1, keepdims=True)), SK_ITERS)
        # actions: unary distance + FAQ quadratic gradient + transition mismatch
        grad = -np.einsum("aik,ab,bjk->ij", J_n[:na, :na], PA, Jp)
        mis = np.zeros((na, nt))
        if obs.shape[0]:
            pvn_all = PV[:, Tp[:nt, :nst_c]]  # [ms, nt, M]
            ok_all = (PV[ou][:, None, :] * pvn_all[ov]).sum(axis=2)  # [n, nt]
            if d > 0:
                disp_all2 = np.einsum("cmk,lk->cml", Dp_s[:nt, :nst_c, :d], Q[:d, :d])
                pred_d = np.einsum("nm,cml->ncl", PV[ou], disp_all2)
                err_a = ((obs_ds[:, None, :d] - pred_d) ** 2).sum(axis=2)
                np.add.at(mis, oa, (1.0 - ok_all) + err_a)
            else:
                np.add.at(mis, oa, 1.0 - ok_all)
        tot = C_sig + 0.1 * grad + mis
        PA = sinkhorn(np.exp(-(tot - tot.min(axis=1, keepdims=True)) / 0.25), SK_ITERS)
        cost = float((PA * tot).sum())
    out_A = np.zeros((A_MAX, A_MAX + 1))
    out_A[:na, :nact_c] = PA[:, :nact_c]
    out_A[:na, nact_c] = PA[:, nact_c:].sum(axis=1)
    out_V = np.zeros((M_MAX, M_MAX))
    out_V[:ms, :nst_c] = PV
    return out_A, out_V, Q, cost


# ---------------------------------------------------------------------- exact consistency filter
def column_counts(hA: np.ndarray) -> np.ndarray:
    """Raw actions assigned to each canonical column, per hypothesis row: [n, A_MAX + 1]."""
    n = hA.shape[0]
    out = np.zeros((n, A_MAX + 1), dtype=np.int64)
    r, a = np.nonzero(hA >= 0)
    np.add.at(out, (r, hA[r, a]), 1)
    return out


def vs_extend(hA: np.ndarray, hV: np.ndarray, hVi: np.ndarray, oa: np.ndarray, ow: np.ndarray, od: np.ndarray,
              a: int, w: int, w2: int, dl: np.ndarray, Tc: np.ndarray, Dc: np.ndarray, cand: np.ndarray,
              nst: int, d: int, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend every hypothesis row with one clean observation; return the consistent rows.

    oa/ow/od: previously consumed observations (raw action, raw state, displacement), assigned in every row.
    Tc[A_MAX + 1, M_MAX] / Dc[A_MAX + 1, M_MAX, D_MAX] include the null column; cap[A_MAX + 1] is the number of
    raw actions each column may absorb in one row (action-class size; unlimited for identity and null).
    """
    n = hA.shape[0]
    ca = hA[:, a]
    un = ca < 0
    h1 = np.concatenate([np.flatnonzero(~un), np.repeat(np.flatnonzero(un), cand.size)])
    c1 = np.concatenate([ca[~un], np.tile(cand, int(un.sum()))])
    vw = hV[h1, w]
    un2 = vw < 0
    free = hVi[h1[un2], :nst] < 0  # [k, nst]
    rr, uu = np.nonzero(free)
    idx_un2 = np.flatnonzero(un2)
    h2 = np.concatenate([h1[~un2], h1[idx_un2[rr]]])
    c2 = np.concatenate([c1[~un2], c1[idx_un2[rr]]])
    v2 = np.concatenate([vw[~un2], uu.astype(np.int64)])
    neww = np.concatenate([np.zeros(int((~un2).sum()), dtype=bool), np.ones(rr.size, dtype=bool)])
    nxt = Tc[c2, v2]
    if w2 == w:
        ok = nxt == v2
    else:
        vw2 = hV[h2, w2]
        ok = np.where(vw2 >= 0, nxt == vw2, (hVi[h2, np.clip(nxt, 0, M_MAX - 1)] < 0) & (nxt != v2) & (nxt >= 0))
    Dn = Dc[c2, v2, :d]
    tol_sq = TOL
    if d > 0:
        sc_c = _rms_step_scale(Dc[:, :nst, :d]) if nst > 0 else 1.0
        dl_f = dl[:d].astype(np.float64)
        dl_cont = bool(np.any(np.abs(dl_f - np.rint(dl_f)) > 1e-4))
        d_sc = max(sc_c, float(np.sqrt((dl_f ** 2).sum()))) if (abs(sc_c - 1.0) > 1e-6 or dl_cont) else 1.0
        if abs(d_sc - 1.0) > 1e-6 and d_sc > 1e-6:
            tol_sq = TOL * (d_sc * d_sc)
    ok &= np.abs((Dn * Dn).sum(axis=1) - float((dl[:d] * dl[:d]).sum())) < tol_sq
    if oa.size and d > 0:
        Dj = Dc[hA[h2][:, oa], hV[h2][:, ow], :d]  # [k, J, d]
        g_h = np.einsum("kjd,kd->kj", Dj, Dn)
        g_o = od[:, :d] @ dl[:d]
        ok &= np.all(np.abs(g_h - g_o[None, :]) < tol_sq, axis=1)
    # class capacity: a newly assigned column must still have room in its row (injective on active operators)
    newa = ca[h2] < 0
    ok &= ~newa | (column_counts(hA)[h2, c2] < cap[c2])
    h2, c2, v2, nxt, neww = h2[ok], c2[ok], v2[ok], nxt[ok], neww[ok]
    nA = hA[h2].copy()
    nV = hV[h2].copy()
    nVi = hVi[h2].copy()
    r = np.arange(h2.size)
    nA[:, a] = c2
    nV[:, w] = v2
    nVi[r, v2] = w
    nV[:, w2] = nxt
    nVi[r, nxt] = w2
    del n, neww
    return nA, nV, nVi


def vs_frames(hA: np.ndarray, hV: np.ndarray, oa: np.ndarray, ow: np.ndarray, od: np.ndarray, Dc: np.ndarray,
              d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Procrustes frame per hypothesis row from all consumed observations."""
    n = hA.shape[0]
    C = np.zeros((n, D_MAX, D_MAX))
    if oa.size and d > 0:
        Dj = Dc[hA[:, oa], hV[:, ow], :]  # [n, J, D_MAX]
        C = np.einsum("ji,nja->nia", od, Dj)
    return procrustes(C, d)


def vs_model(hA: np.ndarray, hV: np.ndarray, hVi: np.ndarray, Q: np.ndarray, P: np.ndarray, Tc: np.ndarray,
             Dc: np.ndarray, nact: int, nst: int, d: int) -> tuple[np.ndarray, ...]:
    """Planner model in the coordinates of row 0 (the representative hypothesis).

    Returns act_c[A_MAX], T[A_MAX + 1, M_MAX] (canonical, unchanged), Dw[A_MAX + 1, M_MAX, D_MAX] (world
    frame displacements of row 0), known[A_MAX, M_MAX] (raw action x row-0 canonical state), ndist[A_MAX, M_MAX].
    """
    n = hA.shape[0]
    act_c = hA[0].copy()
    Dw = np.rint(np.einsum("ij,cmj->cmi", Q[0], Dc)).astype(np.int64)
    known = np.zeros((A_MAX, M_MAX), dtype=bool)
    ndist = np.zeros((A_MAX, M_MAX), dtype=np.int64)
    # sig[h, v]: row-h label of the state that row 0 calls v (observed states, then propagated)
    sig = np.full((n, M_MAX), -1, dtype=np.int64)
    obs_c = np.flatnonzero(hVi[0, :nst] >= 0)
    sig[:, obs_c] = hV[:, hVi[0, obs_c]]
    bad = np.zeros(n, dtype=bool)
    acts = [a for a in range(nact) if act_c[a] >= 0 and np.all(hA[:, a] >= 0)]
    rows = np.arange(n)
    for _ in range(nst):
        changed = False
        for a in acts:
            c0 = int(act_c[a])
            ch = hA[:, a]
            for v in range(nst):
                sv = sig[:, v]
                live = sv >= 0
                if not live.any():
                    continue
                t0 = int(Tc[c0, v])
                th = Tc[ch, np.clip(sv, 0, M_MAX - 1)]
                cur = sig[:, t0]
                setm = live & (cur < 0)
                if setm.any():
                    sig[rows[setm], t0] = th[setm]
                    changed = True
                bad |= live & (cur >= 0) & (cur != th)
        if not changed:
            break
    for a in range(nact):
        c0 = int(act_c[a])
        if c0 < 0:
            continue
        ch = hA[:, a]
        all_as = bool(np.all(ch >= 0))
        sv = sig[:, :nst]  # [n, M]
        svc = np.clip(sv, 0, M_MAX - 1)
        chc = np.clip(ch, 0, None)
        th = Tc[chc[:, None], svc]  # [n, M]
        t0 = Tc[c0, :nst]  # [M]
        tgt = sig[:, np.clip(t0, 0, M_MAX - 1)]
        Dh = np.einsum("nij,nmj->nmi", Q, Dc[chc[:, None], svc])  # [n, M, D_MAX]
        D0 = Dh[0]
        d_sc_m = _rms_step_scale(Dc[:, :nst, :d]) if (d > 0 and nst > 0) else 1.0
        res_tol_m = RES_TOL * d_sc_m if abs(d_sc_m - 1.0) > 1e-6 else RES_TOL
        d_tol_m = 1e-6 * d_sc_m if abs(d_sc_m - 1.0) > 1e-6 else 1e-6
        resid = Dh - np.einsum("nij,nmj->nmi", P, Dh)
        res_ok = np.sqrt((resid ** 2).sum(axis=2)) < res_tol_m
        if d == 0:
            res_ok[:] = True
        rn = np.where(th >= 0, hVi[rows[:, None], np.clip(th, 0, M_MAX - 1)], -1)
        agree = (sv >= 0) & (th == tgt) & (rn == rn[0:1]) & (np.abs(Dh - D0[None]).sum(axis=2) < d_tol_m) & res_ok & ~bad[:, None]
        known[a, :nst] = all_as & np.all(agree, axis=0)
        # distinct observable predictions (raw next state or unseen, rounded displacement, resolution flag)
        code = (rn + 2) * 7919 + np.where(res_ok, 0, 1 + rows[:, None]) * 104729
        dd = np.rint(Dh * 1000).astype(np.int64)
        for k in range(D_MAX):
            code = code * 1_000_003 + dd[:, :, k]
        code = np.where(ch[:, None] >= 0, code, -1 - rows[:, None])
        srt = np.sort(code, axis=0)
        ndist[a, :nst] = 1 + (np.diff(srt, axis=0) != 0).sum(axis=0)
    return act_c, Tc.copy(), Dw, known, ndist


# ---------------------------------------------------------------------- K.2: closed-table order invariants
def order_invariants(T: np.ndarray, nact: int, nst: int, commit: np.ndarray, obs_state: np.ndarray | None = None,
                     obs_pay: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """(is_linear[1], rank[M_MAX], poset_lt[M_MAX, M_MAX], is_shift[A_MAX], step[A_MAX], n_fix[A_MAX], n_im[A_MAX]).

    Uses the closed table only (every state x every unary action observed). Gauge (K.3): among the Hamiltonian
    generators the +1 direction is fixed by rule 1 (the multi-preimage sink of an acyclic non-generator operator with
    1 < M - n_im < M - 1 gets the top rank) else rule 2 (cov(rank, commit payout) >= 0 over the observed commits
    obs_state / obs_pay), never by raw action order."""
    rank = np.full(M_MAX, -1, dtype=np.int64)
    plt = np.zeros((M_MAX, M_MAX), dtype=np.uint8)
    is_shift = np.zeros(A_MAX, dtype=np.uint8)
    step = np.zeros(A_MAX, dtype=np.int64)
    n_fix = np.zeros(A_MAX, dtype=np.int64)
    n_im = np.zeros(A_MAX, dtype=np.int64)
    states = np.arange(nst)
    acyc = np.zeros(A_MAX, dtype=bool)
    for a in range(nact):
        if commit[a]:
            continue
        t = T[a, :nst]
        n_fix[a] = int((t == states).sum())
        n_im[a] = int(np.unique(t).size)
        cur = states.copy()
        for _ in range(nst):
            cur = T[a, cur]
        acyc[a] = bool(np.all(T[a, cur] == cur))  # every orbit ends in a fixed point: no cycle off the fixed points
    chains = []
    for a in range(nact):
        if commit[a] or not acyc[a] or n_fix[a] != 1 or n_im[a] != nst - 1:
            continue
        src = np.setdiff1d(states, T[a, :nst])
        cur = int(src[0])
        rk = np.full(M_MAX, -1, dtype=np.int64)
        for k in range(nst):
            rk[cur] = k
            cur = int(T[a, cur])
        if np.all(rk[:nst] >= 0):
            chains.append(rk)
    lin = 0
    if chains:
        rank = orient_chain(chains, T, nact, nst, commit, acyc, n_im, obs_state, obs_pay)
        lin = 1
    if lin:
        plt[:nst, :nst] = (rank[:nst, None] < rank[None, :nst]).astype(np.uint8)
        for a in range(nact):
            if commit[a]:
                continue
            got = rank[T[a, :nst]]
            for k in sorted(range(-nst + 1, nst), key=abs):
                if np.array_equal(got, np.clip(rank[:nst] + k, 0, nst - 1)):
                    is_shift[a] = 1
                    step[a] = k
                    break
    else:
        R = np.zeros((nst, nst), dtype=bool)
        for a in range(nact):
            if commit[a] or not acyc[a]:
                continue
            mv = T[a, :nst] != states
            R[states[mv], T[a, :nst][mv]] = True
        C = R.copy()
        for _ in range(nst):
            C = C | ((C.astype(np.int64) @ R.astype(np.int64)) > 0)
        if not np.any(np.diag(C)):
            plt[:nst, :nst] = C.astype(np.uint8)
    return np.array([lin], dtype=np.int64), rank, plt, is_shift, step, n_fix, n_im


def orient_chain(chains: list, T: np.ndarray, nact: int, nst: int, commit: np.ndarray, acyc: np.ndarray,
                 n_im: np.ndarray, obs_state: np.ndarray | None, obs_pay: np.ndarray | None) -> np.ndarray:
    """Canonical +1 direction of a total order (identical under every raw action permutation).

    Every Hamiltonian chain of one order is the same rank vector or its reversal. Rule 1: an acyclic operator b with
    1 < M - n_im(b) < M - 1 has a fixed point with several pre-images (its sink); that sink gets rank M - 1. Rule 2:
    otherwise rank increases along non-negative covariance with observed commit payouts. Remaining ties (no such
    operator and no payout signal) take the chain whose top state was observed first (state slot order)."""
    base = chains[0]
    rev = np.full(M_MAX, -1, dtype=np.int64)
    rev[:nst] = nst - 1 - base[:nst]
    states = np.arange(nst)
    for b in range(nact):
        if commit[b] or not acyc[b]:
            continue
        gap = nst - int(n_im[b])
        if not 1 < gap < nst - 1:
            continue
        t = T[b, :nst]
        fix = states[t == states]
        cnt = np.bincount(t, minlength=nst)
        sinks = fix[cnt[fix] >= 2]
        if sinks.size == 1:
            return base if int(base[int(sinks[0])]) == nst - 1 else rev
    if obs_state is not None and obs_pay is not None and obs_state.size >= 2:
        r = base[np.clip(obs_state, 0, M_MAX - 1)].astype(np.float64)
        y = np.asarray(obs_pay, dtype=np.float64)
        cov = float(((r - r.mean()) * (y - y.mean())).mean())
        if cov > TOL:
            return base
        if cov < -TOL:
            return rev
    top_b = int(np.flatnonzero(base[:nst] == nst - 1)[0])
    top_r = int(np.flatnonzero(rev[:nst] == nst - 1)[0])
    return base if top_b <= top_r else rev


# ---------------------------------------------------------------------- K.2: online rank alignment
RK_UN = 1 << 14  # relative rank of an unseen (unranked) raw state
OFF_G = np.arange(M_MAX)[:, None]  # absolute rank of the anchor state
MS_G = np.arange(M_MAX + 1)[None, :]  # ladder length


def rk_range(r: int) -> np.ndarray:
    """F-mask: a state with relative rank r exists on the ladder (0 <= off + r <= M_s - 1)."""
    return (OFF_G + r >= 0) & (OFF_G + r <= MS_G - 1)


def rk_init(u: int) -> tuple[np.ndarray, np.ndarray]:
    """Anchor row: raw state u has relative rank 0; F = every (off, M_s) with M_s >= 1 that contains it."""
    R = np.full(M_MAX, RK_UN, dtype=np.int64)
    R[u] = 0
    return R, rk_range(0)


def _rk_branches(Rh: np.ndarray, Fh: np.ndarray, u: int, v: int, dl: int) -> list:
    Ru, Rv = int(Rh[u]), int(Rh[v])
    out = []
    if u == v:
        if dl == 0:
            out.append((Rh, Fh))
        elif Ru < RK_UN:
            # a self-loop under a non-zero step pins the endpoint exactly: clip(r + dl, 0, M - 1) = r
            m = (OFF_G + Ru == MS_G - 1) if dl > 0 else (OFF_G + Ru == 0)
            out.append((Rh, Fh & m))
        return out
    if dl == 0:
        return out
    sg = 1 if dl > 0 else -1
    ranked = Rh[Rh < RK_UN]
    for k in [abs(dl)] + list(range(1, abs(dl))):
        clamped = k < abs(dl)
        R2 = Rh
        if Ru < RK_UN and Rv < RK_UN:
            if Rv - Ru != sg * k:
                continue
        elif Ru < RK_UN:
            nv = Ru + sg * k
            if np.any(ranked == nv):
                continue
            R2 = Rh.copy()
            R2[v] = nv
        elif Rv < RK_UN:
            nu = Rv - sg * k
            if np.any(ranked == nu):
                continue
            R2 = Rh.copy()
            R2[u] = nu
        else:
            continue
        F2 = Fh & rk_range(int(R2[u])) & rk_range(int(R2[v]))
        if clamped:
            F2 = F2 & ((OFF_G + int(R2[v]) == MS_G - 1) if sg > 0 else (OFF_G + int(R2[v]) == 0))
        out.append((R2, F2))
    return out


def rk_extend(A: np.ndarray, R: np.ndarray, F: np.ndarray, a: int, u: int, v: int, cand: np.ndarray,
              step: np.ndarray, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extend every rank-hypothesis row with one observation (a, u -> v). None = deferred (u and v unranked).

    A[n, A_MAX] canonical columns (-1 unassigned), R[n, M_MAX] relative ranks, F[n, M_MAX, M_MAX + 1] feasibility;
    cand: candidate columns for a; step[col]: rank step (0 for identity / null); cap[col]: class capacity."""
    n = A.shape[0]
    if n == 0 or (int(R[0, u]) >= RK_UN and int(R[0, v]) >= RK_UN):
        return None
    oA, oR, oF = [], [], []
    for h in range(n):
        ca = int(A[h, a])
        if ca >= 0:
            cols = [ca]
        else:
            cnt = np.bincount(A[h][A[h] >= 0], minlength=cap.size)
            cols = [int(c) for c in cand.tolist() if cnt[int(c)] < cap[int(c)]]
        for c in cols:
            for R2, F2 in _rk_branches(R[h], F[h], u, v, int(step[c])):
                if not F2.any():
                    continue
                A2 = A[h].copy()
                A2[a] = c
                oA.append(A2)
                oR.append(R2)
                oF.append(F2)
    if not oA:
        return np.zeros((0, A.shape[1]), dtype=np.int64), np.zeros((0, M_MAX), dtype=np.int64), np.zeros((0,) + F.shape[1:], dtype=bool)
    return rk_dedup(np.stack(oA), np.stack(oR), np.stack(oF))


def rk_dedup(A: np.ndarray, R: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows with the same assignment and ranks are one row whose feasible set is the union."""
    key = np.concatenate([A, R], axis=1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(first, kind="stable")
    Fo = np.zeros((first.size,) + F.shape[1:], dtype=bool)
    np.logical_or.at(Fo, inv, F)
    return A[first[order]], R[first[order]], Fo[order]


def rk_rep(F0: np.ndarray) -> tuple[int, int]:
    """Representative (off, M_s) of a feasible set: the most room above the anchor, then the lowest anchor."""
    off, ms = np.nonzero(F0)
    if off.size == 0:
        return 0, 1
    i = int(np.lexsort((off, -(ms - off)))[0])
    return int(off[i]), int(ms[i])


def rk_model(A: np.ndarray, R: np.ndarray, F: np.ndarray, step: np.ndarray, nact: int) -> tuple:
    """Planner model of a rank scope over every relative position that exists in some feasible cell.

    Planner index i <-> relative rank lo + i (anchor = relative 0). A transition (a, i) is *strictly known* when every
    feasible cell of every row (rows share the anchor; all rows agree on a's column) in which position i exists gives the
    same next position; the *optimistic* model (K.3, two-sided) treats the whole union [lo, hi] as the ladder, so
    unvisited positions below and above the visited range stay reachable until an endpoint is clamped empirically.
    Returns (lo, S, off*, M*, index_of_raw[M_MAX], act_c, known[A_MAX, S], known_opt[A_MAX, S], T[A_MAX, S]) with T the
    strict outcome where strictly known, else the union-clamped optimistic outcome; (off*, M*) is a representative
    cell kept for diagnostics only."""
    off0, ms0 = rk_rep(F[0])
    Fu = F.any(axis=0)  # rows share the anchor: position dynamics are comparable across rows
    off, ms = np.nonzero(Fu)
    if off.size == 0:
        off, ms = np.array([off0]), np.array([ms0])
    lo = int((-off).min())
    hi = int((ms - 1 - off).max())
    S = hi - lo + 1
    rel = np.arange(lo, hi + 1)
    idx = np.where(R[0] < RK_UN, R[0] - lo, -1)
    act_c = A[0].copy()
    known = np.zeros((A_MAX, S), dtype=bool)
    kopt = np.zeros((A_MAX, S), dtype=bool)
    T = np.tile(np.arange(S), (A_MAX, 1))
    ab = off[None, :] + rel[:, None]  # [S, cells]
    ex = (ab >= 0) & (ab <= ms[None, :] - 1)
    # positions occupied (in any row) by a raw state whose rank differs across rows: transitions from or into them
    # are not strictly known (the planner places raw states by row 0)
    amb = np.zeros(S, dtype=bool)
    dis = np.any(R != R[0][None, :], axis=0) & np.all(R < RK_UN, axis=0)
    for u in np.flatnonzero(dis).tolist():
        q = R[:, u] - lo
        amb[q[(q >= 0) & (q < S)]] = True
    for a in range(nact):
        c = int(A[0, a])
        if c < 0 or np.any(A[:, a] != c):
            continue
        dl = int(step[c])
        kopt[a] = True
        T[a] = np.clip(np.arange(S) + dl, 0, S - 1)
        out = np.clip(ab + dl, 0, ms[None, :] - 1) - off[None, :] - lo
        big = np.where(ex, out, 1 << 20).min(axis=1)
        small = np.where(ex, out, -(1 << 20)).max(axis=1)
        k = ex.any(axis=1) & (big == small) & ~amb
        k &= ~amb[np.clip(big, 0, S - 1)] | (big < 0) | (big >= S)
        known[a] = k
        T[a] = np.where(k, big, T[a])
    return lo, S, off0, ms0, idx, act_c, known, kopt, T


def rk_cells(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every feasible (anchor absolute rank, ladder length) cell of the union feasibility mask."""
    off, ms = np.nonzero(F.any(axis=0) if F.ndim == 3 else F)
    return off.astype(np.int64), ms.astype(np.int64)


def rk_norm_cells(F: np.ndarray, lo: int, S: int) -> tuple[np.ndarray, np.ndarray]:
    """r_norm[S, cells] of every planner position in every feasible cell (NaN where the position does not exist),
    and the existence mask [S, cells] (two-sided: unvisited positions below and above the visited range exist
    wherever some feasible cell contains them)."""
    off, ms = rk_cells(F)
    rel = np.arange(lo, lo + S)
    ab = off[None, :] + rel[:, None]
    ex = (ab >= 0) & (ab <= ms[None, :] - 1)
    rn = np.where(ex, ab / np.maximum(ms[None, :] - 1, 1), np.nan)
    return rn, ex


def rk_grounded(F: np.ndarray, rel_rank: int, tol: float = 1e-6) -> bool:
    """Is a relative rank's normalized absolute rank the same in every feasible cell (both endpoints clamped, or the
    state itself clamped at 0 or at M_s - 1)?"""
    off, ms = rk_cells(F)
    ab = off + int(rel_rank)
    ok = (ab >= 0) & (ab <= ms - 1)
    if not ok.any():
        return False
    rn = ab[ok] / np.maximum(ms[ok] - 1, 1)
    return bool(float(rn.max() - rn.min()) < tol)


def rk_clamped(F: np.ndarray, lo_vis: int, hi_vis: int) -> tuple[bool, bool]:
    """(clamped_lo, clamped_hi): the lowest / highest visited relative rank is the ladder end in every feasible cell."""
    off, ms = rk_cells(F)
    if off.size == 0:
        return False, False
    lo_ab = off + int(lo_vis)
    hi_gap = ms - 1 - off - int(hi_vis)
    return bool(lo_ab.min() == 0 and lo_ab.max() == 0), bool(hi_gap.max() == 0)
