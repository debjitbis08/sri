"""Dimension-general, label-free operator alignment (Pillar 2).

A kinematic table maps (action a, discrete focal state v) -> (next state, displacement in R^d), for any
d in [0, D_MAX] and any numbers of actions and states. Alignment of a new scope against a canonical bank
entry has three parts, none of which enumerates a symmetry group:

1. Operator signatures and interactions (from partial tables): sigma_a in R^10 (arity, focal mutation rate,
   partner mutation rate, mean |delta|, var |delta|, self-inverse rate, idempotence rate, inverse-in-set,
   1/cycle length, discrete-change rate) and J_ab in R^6 (commutation, inverse pairing, conjugation,
   composition closure, square incidence, identical action).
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


def signatures(T: np.ndarray, D: np.ndarray, known: np.ndarray, nact: int, nst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sigma[A_MAX, SIG_DIM], sig_mask[A_MAX, SIG_DIM] (computable dims), J[A_MAX, A_MAX, J_DIM]."""
    sig = np.zeros((A_MAX, SIG_DIM))
    msk = np.zeros((A_MAX, SIG_DIM))
    J = np.zeros((A_MAX, A_MAX, J_DIM))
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
            J[a, b, 5] = float(((va == vb) & (np.abs(da - db).sum(axis=1) < TOL)).mean())
            best = 0.0
            sq = 0.0
            for c in range(nact):
                if not full[c]:
                    continue
                vc, dc = compose(T, D, c, states)
                best = max(best, float(((vab == vc) & (np.abs(da + dab - dc).sum(axis=1) < TOL)).mean()))
            vaa, daa = compose(T, D, a, va)
            sq = float(((vaa == vb) & (np.abs(da + daa - db).sum(axis=1) < TOL)).mean())
            J[a, b, 3] = best
            J[a, b, 4] = sq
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
            for c in range(nt):
                wa = PA[oa, c]  # [n]
                nxt = Tp[c, :nst_c]  # canonical successor of each canonical state
                score = PV[ov][:, nxt] * wa[:, None]  # [n, M] support for u -> canonical m
                disp = Dp[c, :nst_c, :d] @ Q[:d, :d].T  # [M, d]
                err = ((obs_d[:, None, :d] - disp[None]) ** 2).sum(axis=2)
                np.add.at(agree, ou, score - 0.5 * wa[:, None] * err)
            PV = sinkhorn(np.exp(agree - agree.max(axis=1, keepdims=True)), SK_ITERS)
        # actions: unary distance + FAQ quadratic gradient + transition mismatch
        grad = np.zeros((na, nt))
        for k in range(J_DIM):
            grad -= J_n[:na, :na, k] @ PA @ Jp[:, :, k].T
        mis = np.zeros((na, nt))
        if obs.shape[0]:
            for c in range(nt):
                pv_next = PV[:, Tp[c, :nst_c]]  # [ms, M]: P(raw state -> canonical successor)
                ok = (PV[ou] * pv_next[ov]).sum(axis=1)  # [n]
                disp = PV[ou] @ (Dp[c, :nst_c, :d] @ Q[:d, :d].T)
                err = ((obs_d[:, :d] - disp) ** 2).sum(axis=1)
                np.add.at(mis[:, c], oa, (1.0 - ok) + err)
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
    ok &= np.abs((Dn * Dn).sum(axis=1) - float((dl[:d] * dl[:d]).sum())) < TOL
    if oa.size and d > 0:
        Dj = Dc[hA[h2][:, oa], hV[h2][:, ow], :d]  # [k, J, d]
        g_h = np.einsum("kjd,kd->kj", Dj, Dn)
        g_o = od[:, :d] @ dl[:d]
        ok &= np.all(np.abs(g_h - g_o[None, :]) < TOL, axis=1)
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
        resid = Dh - np.einsum("nij,nmj->nmi", P, Dh)
        res_ok = np.sqrt((resid ** 2).sum(axis=2)) < RES_TOL
        if d == 0:
            res_ok[:] = True
        agree = (sv >= 0) & (th == tgt) & (np.abs(Dh - D0[None]).sum(axis=2) < 1e-6) & res_ok & ~bad[:, None]
        known[a, :nst] = all_as & np.all(agree, axis=0)
        # distinct observable predictions (raw next state or unseen, rounded displacement, resolution flag)
        rn = np.where(th >= 0, hVi[rows[:, None], np.clip(th, 0, M_MAX - 1)], -1)
        code = (rn + 2) * 7919 + np.where(res_ok, 0, 1 + rows[:, None]) * 104729
        dd = np.rint(Dh * 1000).astype(np.int64)
        for k in range(D_MAX):
            code = code * 1_000_003 + dd[:, :, k]
        code = np.where(ch[:, None] >= 0, code, -1 - rows[:, None])
        srt = np.sort(code, axis=0)
        ndist[a, :nst] = 1 + (np.diff(srt, axis=0) != 0).sum(axis=0)
    return act_c, Tc.copy(), Dw, known, ndist
