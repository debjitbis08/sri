"""Episodic bounded-cube chemistry belief (N3c): which signed axis each raw unary action sets.

A canonical cv entry (closed table over the corners of [-1, 1]^{d_v}) gives every unary column c an effect class
(`axis_classes`): set-axis (j, s) when T_c(z) = z with z_j := s at every corner, identity (-1), or other (-2).
The belief over raw actions is a candidate mask ok[A_MAX, C_MAX, 2] (sign index 0 = -1, 1 = +1) plus a null flag
(identity / no effect, allowed when the entry has no identity class). Updates from one observation z -> z':
  z' != z   the single changed coordinate pins (j, s) at every corner; null is ruled out;
  z' == z   rules out every (j, s) with z_j = -s (it would have moved); (j, z_j) and null stay uncertain.
Class capacity (how many raw actions one (j, s) may take, from the canonical entry) propagates pins to the other
actions. The mask lives in episode state only: `fresh` builds it, nothing here is persistent.
"""

from __future__ import annotations

import numpy as np

from .state import A_MAX, C_MAX

TOL = 1e-6


def axis_classes(T: np.ndarray, cv: np.ndarray, nact: int, nst: int, dv: int, commit: np.ndarray) -> np.ndarray:
    """cls[A_MAX, 2] = (axis j, sign index) for set-axis columns, (-1, 0) identity, (-2, 0) other / commit."""
    out = np.full((A_MAX, 2), -2, dtype=np.int64)
    out[:, 1] = 0
    for c in range(nact):
        if commit[c]:
            continue
        z = cv[:nst, :dv]
        z2 = cv[T[c, :nst], :dv]
        if np.all(np.abs(z2 - z) < TOL):
            out[c] = (-1, 0)
            continue
        for j in range(dv):
            for si in range(2):
                s = 2.0 * si - 1.0
                want = z.copy()
                want[:, j] = s
                if np.all(np.abs(z2 - want) < TOL):
                    out[c] = (j, si)
    return out


def capacity(cls: np.ndarray, nact: int) -> tuple[np.ndarray, int]:
    """(cap[C_MAX, 2] raw actions each signed axis may take, null_allowed)."""
    cap = np.zeros((C_MAX, 2), dtype=np.int64)
    ident = 0
    for c in range(nact):
        if cls[c, 0] >= 0:
            cap[cls[c, 0], cls[c, 1]] += 1
        elif cls[c, 0] == -1:
            ident = 1
    return cap, int(ident == 0)


def fresh(cls: np.ndarray, nact_c: int, arity: np.ndarray, na: int) -> tuple[np.ndarray, np.ndarray]:
    """Uninformed belief: every signed axis of the entry (and null where allowed) for every raw unary action."""
    cap, null_ok = capacity(cls, nact_c)
    ok = np.zeros((A_MAX, C_MAX, 2), dtype=np.uint8)
    nul = np.zeros(A_MAX, dtype=np.uint8)
    un = np.flatnonzero(arity[:na] == 1)
    ok[un] = (cap > 0).astype(np.uint8)[None]
    nul[un] = null_ok
    return ok, nul


def update(ok: np.ndarray, nul: np.ndarray, a: int, z: np.ndarray, z2: np.ndarray, dv: int) -> bool:
    """Apply one observation; returns True if the belief changed. A contradiction resets action a."""
    before = (ok[a].copy(), int(nul[a]))
    d = np.abs(z2[:dv] - z[:dv]) > TOL
    if d.any():
        if int(d.sum()) == 1:
            j = int(np.flatnonzero(d)[0])
            si = int(z2[j] > 0)
            keep = int(ok[a, j, si])
            ok[a] = 0
            ok[a, j, si] = keep
        else:
            ok[a] = 0
        nul[a] = 0
    else:
        for j in range(dv):
            ok[a, j, int(z[j] < 0)] = 0  # (j, s) with z_j = -s would have moved the value
    if not ok[a].any() and not nul[a]:
        ok[a], nul[a] = before  # inconsistent with the entry's operator classes: keep the previous belief
    return not (np.array_equal(before[0], ok[a]) and before[1] == int(nul[a]))


def propagate(ok: np.ndarray, nul: np.ndarray, cap: np.ndarray, na: int) -> None:
    """Class capacity: a signed axis pinned by as many actions as it can take is removed from every other action."""
    for _ in range(na + 1):
        pinned = (ok[:na].reshape(na, -1).sum(axis=1) == 1) & (nul[:na] == 0)
        cnt = np.zeros((C_MAX, 2), dtype=np.int64)
        for a in np.flatnonzero(pinned).tolist():
            j, si = np.argwhere(ok[a] > 0)[0]
            cnt[j, si] += 1
        full = (cnt >= cap) & (cap > 0)
        changed = False
        for a in range(na):
            if pinned[a]:
                continue
            drop = full & (ok[a] > 0)
            if drop.any() and (ok[a].sum() - drop.sum() > 0 or nul[a]):
                ok[a][drop] = 0
                changed = True
        if not changed:
            return


def known_effect(ok: np.ndarray, nul: np.ndarray, a: int) -> tuple[int, int, int]:
    """(known, axis, sign index): known = 1 for a pinned set-axis, 2 for a certain null, 0 otherwise."""
    n = int(ok[a].sum())
    if n == 1 and not nul[a]:
        j, si = np.argwhere(ok[a] > 0)[0]
        return 1, int(j), int(si)
    if n == 0 and nul[a]:
        return 2, -1, 0
    return 0, -1, 0


def apply(z: np.ndarray, j: int, si: int) -> np.ndarray:
    out = z.copy()
    if j >= 0:
        out[j] = 2.0 * si - 1.0
    return out


def expected_elimination(ok: np.ndarray, nul: np.ndarray, a: int, z: np.ndarray, dv: int) -> float:
    """Expected number of candidates (signed axes + null) removed by trying action a at value z (uniform prior)."""
    cand = [(int(j), int(si)) for j, si in np.argwhere(ok[a] > 0)]
    n = len(cand) + int(nul[a])
    if n <= 1:
        return 0.0
    mv = [c for c in cand if (z[c[0]] > 0) != bool(c[1])]
    stay = n - len(mv)
    # a move pins one candidate (removes n - 1); a no-op keeps `stay` candidates (removes len(mv))
    return (len(mv) * (n - 1) + stay * len(mv)) / float(n)


def corners(dv: int) -> np.ndarray:
    """All 2^dv corners of the cube (rows), dv <= C_MAX."""
    k = 1 << dv
    out = np.zeros((k, C_MAX))
    for i in range(k):
        for j in range(dv):
            out[i, j] = 1.0 if (i >> j) & 1 else -1.0
    return out


def corner_index(cv_states: np.ndarray, nst: int, z: np.ndarray, dv: int) -> int:
    """Index of the canonical state whose cv equals z (-1 if none)."""
    d = np.abs(cv_states[:nst, :dv] - z[None, :dv]).sum(axis=1)
    i = int(np.argmin(d)) if nst else -1
    return i if nst and d[i] < 1e-6 else -1

