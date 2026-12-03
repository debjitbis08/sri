"""Label-free operator alignment (Pillar 2).

A kinematic table for a scope maps (action a, ego slot e) -> (next ego slot, planar displacement).
Treating each action as an affine map on (position, ego) gives:

  * unary operator signatures sigma_a (8 numbers: rotation/translation fractions, displacement norm,
    cycle order, involution, idempotence, inverse-in-set, coverage) and a pairwise interaction tensor
    J_ab (channel 0 commutation, 1 inverse pairing, 2 conjugation coupling; channels 3-5, the ULTRA
    head/tail incidences, are reserved for K.3 and stay zero);
  * a Sinkhorn soft assignment between a partly observed action set and a canonical bank entry (used to
    rank bank entries and reported as a diagnostic);
  * an exact version space over the 192 frames f = (ego bijection p in S_4, planar gauge g in D_4).
    Under frame f the canonical entry predicts, for each raw slot e and canonical action c,
      next slot  p^-1[next_c[c, p[e]]],   displacement  g . disp_c[c, p[e]].
    Each clean observation (a, e) -> (e', d) removes every (frame, canonical action) pair that disagrees.
    Gauge-equivalent survivors predict identically, so probes are only spent on actions whose
    prediction still differs across survivors.
"""

from __future__ import annotations

import numpy as np

from .state import A_MAX, E_MAX

D4 = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
               [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]]], dtype=np.int64)
PERMS = np.array([[a, b, c, d] for a in range(4) for b in range(4) for c in range(4) for d in range(4)
                  if len({a, b, c, d}) == 4], dtype=np.int64)
NF = PERMS.shape[0] * D4.shape[0]  # 192
SIG_DIM = 8
J_DIM = 6
UNSEEN = 99


def frame_tables(cnext: np.ndarray, cdisp: np.ndarray, nact: int) -> tuple[np.ndarray, np.ndarray]:
    """P_next[NF, A_MAX, E_MAX] (slot index), P_disp[NF, A_MAX, E_MAX, 2] for one canonical entry."""
    fp = np.repeat(np.arange(PERMS.shape[0]), D4.shape[0])
    fg = np.tile(np.arange(D4.shape[0]), PERMS.shape[0])
    p = PERMS[fp]  # [NF, 4] slot -> canonical ego
    pinv = np.argsort(p, axis=1)  # canonical ego -> slot
    ce = p[:, None, :]  # [NF, 1, 4]
    cn = cnext[None, :nact, :][np.zeros(NF, dtype=np.int64)]  # [NF, nact, 4]
    nxt_canon = np.take_along_axis(cn, np.broadcast_to(ce, (NF, nact, 4)), axis=2)
    P_next = np.full((NF, A_MAX, E_MAX), -1, dtype=np.int64)
    P_next[:, :nact, :] = np.take_along_axis(pinv[:, None, :].repeat(nact, axis=1), nxt_canon, axis=2)
    cd = cdisp[None, :nact][np.zeros(NF, dtype=np.int64)]  # [NF, nact, 4, 2]
    idx = np.broadcast_to(ce[:, :, :, None], (NF, nact, 4, 2))
    d_c = np.take_along_axis(cd, idx, axis=2)
    P_disp = np.zeros((NF, A_MAX, E_MAX, 2), dtype=np.int64)
    P_disp[:, :nact] = np.einsum("fij,faej->faei", D4[fg], d_c)
    return P_next, P_disp


def vs_observe(alive: np.ndarray, cand: np.ndarray, seen: np.ndarray, P_next: np.ndarray, P_disp: np.ndarray,
               a: int, e: int, e2: int, d: np.ndarray, nact_c: int) -> None:
    ok = (P_next[:, :nact_c, e] == int(e2)) & (P_disp[:, :nact_c, e, 0] == int(d[0])) & (P_disp[:, :nact_c, e, 1] == int(d[1]))
    cand[:, a, :nact_c] &= ok.astype(np.uint8)
    seen[a] = 1
    obs = np.flatnonzero(seen)
    alive[:] = (alive > 0) & np.all(cand[:, obs, :nact_c].max(axis=2) > 0, axis=1)


def vs_predict(alive: np.ndarray, cand: np.ndarray, P_next: np.ndarray, P_disp: np.ndarray, nact: int,
               nact_c: int, n_seen_slots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Agreed predictions. Returns (next[A_MAX,E_MAX], disp[A_MAX,E_MAX,2], known[A_MAX,E_MAX], n_distinct)."""
    nxt = np.full((A_MAX, E_MAX), -1, dtype=np.int64)
    disp = np.zeros((A_MAX, E_MAX, 2), dtype=np.int64)
    known = np.zeros((A_MAX, E_MAX), dtype=bool)
    ndist = np.zeros((A_MAX, E_MAX), dtype=np.int64)
    fa = np.flatnonzero(alive)
    if fa.size == 0:
        return nxt, disp, known, ndist
    f0 = int(fa[0])
    BIG = np.iinfo(np.int64).max
    m = cand[fa, :nact, :nact_c] > 0  # [nf, A, nc]
    pn = P_next[fa, :nact_c, :]  # [nf, nc, E]
    pn_s = np.where(pn >= n_seen_slots, UNSEEN, pn)
    code = pn_s * 1_000_000 + (P_disp[fa, :nact_c, :, 0] + 500) * 1000 + (P_disp[fa, :nact_c, :, 1] + 500)
    full = np.where(m[:, :, :, None], code[:, None, :, :], BIG)  # [nf, A, nc, E]
    srt = np.sort(full.transpose(1, 0, 2, 3).reshape(nact, -1, E_MAX), axis=1)  # [A, nf*nc, E]
    valid = srt < BIG
    lo = srt[:, 0, :]
    hi = np.where(valid, srt, np.iinfo(np.int64).min).max(axis=1)
    has = valid[:, 0, :]
    ndist[:nact] = np.where(has, 1 + ((np.diff(srt, axis=1) != 0) & valid[:, 1:, :]).sum(axis=1), 0)
    known[:nact] = has & (lo == hi)
    c0 = np.argmax(m[0], axis=1)  # first candidate of the representative frame per action
    ok = m[0].any(axis=1)
    acts = np.flatnonzero(ok)
    nxt[acts] = P_next[f0, c0[acts], :]
    disp[acts] = P_disp[f0, c0[acts], :, :]
    known[:nact] &= ok[:, None]
    return nxt, disp, known, ndist


def representative(alive: np.ndarray, cand: np.ndarray, nact: int, nact_c: int) -> tuple[int, np.ndarray]:
    """First surviving frame and, per raw action, its first consistent canonical action (-1 if none)."""
    fa = np.flatnonzero(alive)
    amap = np.full(A_MAX, -1, dtype=np.int64)
    if fa.size == 0:
        return -1, amap
    f0 = int(fa[0])
    for a in range(nact):
        nz = np.flatnonzero(cand[f0, a, :nact_c])
        if nz.size:
            amap[a] = int(nz[0])
    return f0, amap


def frame_parts(f: int) -> tuple[np.ndarray, np.ndarray]:
    """(slot -> canonical ego permutation, D4 matrix) of frame f."""
    return PERMS[f // D4.shape[0]].copy(), D4[f % D4.shape[0]].copy()


# ---------------------------------------------------------------------- operator signatures
def _apply(nxt: np.ndarray, disp: np.ndarray, a: int, e: int) -> tuple[int, int, int]:
    return int(nxt[a, e]), int(disp[a, e, 0]), int(disp[a, e, 1])


def signatures(nxt: np.ndarray, disp: np.ndarray, known: np.ndarray, nact: int) -> tuple[np.ndarray, np.ndarray]:
    """sigma[A_MAX, SIG_DIM], J[A_MAX, A_MAX, J_DIM] from a (possibly partial) kinematic table."""
    sig = np.zeros((A_MAX, SIG_DIM), dtype=np.float64)
    J = np.zeros((A_MAX, A_MAX, J_DIM), dtype=np.float64)
    full = known[:nact].all(axis=1)
    for a in range(nact):
        ks = np.flatnonzero(known[a])
        if ks.size == 0:
            continue
        rot = np.array([nxt[a, e] != e for e in ks], dtype=np.float64)
        tr = np.array([(disp[a, e] != 0).any() for e in ks], dtype=np.float64)
        sig[a, 0] = rot.mean()
        sig[a, 1] = tr.mean()
        sig[a, 2] = float(np.abs(disp[a, ks]).sum(axis=1).mean())
        sig[a, 7] = ks.size / E_MAX
        if full[a] and np.unique(nxt[a]).size == E_MAX:
            e, m = 0, 0
            for m in range(1, E_MAX + 1):
                e = int(nxt[a, e])
                if e == 0:
                    break
            sig[a, 3] = m / E_MAX
            sig[a, 4] = float(all(int(nxt[a, int(nxt[a, s])]) == s for s in range(E_MAX)))
            sig[a, 5] = float(all(int(nxt[a, int(nxt[a, s])]) == int(nxt[a, s]) for s in range(E_MAX)))
    for a in range(nact):
        for b in range(nact):
            if not (full[a] and full[b]):
                continue
            com = inv = 0.0
            for e in range(E_MAX):
                e1, x1, y1 = _apply(nxt, disp, a, e)
                e2, x2, y2 = _apply(nxt, disp, b, e1)
                f1, u1, v1 = _apply(nxt, disp, b, e)
                f2, u2, v2 = _apply(nxt, disp, a, f1)
                com += float(e2 == f2 and x1 + x2 == u1 + u2 and y1 + y2 == v1 + v2)
                inv += float(e2 == e and x1 + x2 == 0 and y1 + y2 == 0)
            J[a, b, 0] = com / E_MAX
            J[a, b, 1] = inv / E_MAX
    for a in range(nact):
        if not full[a]:
            continue
        sig[a, 6] = float((J[a, :nact, 1] > 0.999).any())
        ainv = np.flatnonzero(J[a, :nact, 1] > 0.999)
        if ainv.size == 0:
            continue
        ai = int(ainv[0])
        for b in range(nact):
            if not full[b]:
                continue
            best = 0.0
            for c in range(nact):
                if not full[c]:
                    continue
                hit = 0.0
                for e in range(E_MAX):
                    e1, x1, y1 = _apply(nxt, disp, ai, e)
                    e2, x2, y2 = _apply(nxt, disp, b, e1)
                    e3, x3, y3 = _apply(nxt, disp, a, e2)
                    f1, u1, v1 = _apply(nxt, disp, c, e)
                    hit += float(e3 == f1 and x1 + x2 + x3 == u1 and y1 + y2 + y3 == v1)
                best = max(best, hit / E_MAX)
            J[a, b, 2] = best
    return sig, J


def sinkhorn_match(sig_new: np.ndarray, sig_c: np.ndarray, n_new: int, n_c: int, tau: float = 0.25,
                   iters: int = 15) -> tuple[np.ndarray, float]:
    """Soft doubly-stochastic assignment on the coverage-weighted unary signature distance."""
    if n_new == 0 or n_c == 0:
        return np.zeros((A_MAX, A_MAX)), 0.0
    w = sig_new[:n_new, 7:8]  # coverage of each observed action
    dims = slice(0, 3)
    C = ((sig_new[:n_new, None, dims] - sig_c[None, :n_c, dims]) ** 2).sum(axis=2) * w
    K = np.exp(-C / tau) + 1e-12
    for _ in range(int(iters)):
        K = K / K.sum(axis=1, keepdims=True)
        K = K / K.sum(axis=0, keepdims=True)
    P = np.zeros((A_MAX, A_MAX))
    P[:n_new, :n_c] = K
    return P, float((K * C).sum())
