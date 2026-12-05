"""Policy-independent reward regression, LSTD(lambda) baseline and undiscounted finite-horizon planning.

Features of a state (NF = 6): phi = [1, r_norm, r_norm^2, cv_0, cv_1, cv_2], r_norm = r / max(M - 1, 1) on a total
order (zero otherwise), cv on cube scopes (zero otherwise). A scope's reward model has one regression per action
class: one for every unary action (step reward) and one per commit column, so a scope with one commit column has
m = 12 regression weights. Ridge: w = (Phi^T Phi + eps I)^{-1} Phi^T r, eps = 1e-2.
A state's prediction is *identifiable* when its feature row lies in the row space of the observed design (the
regression determines it); unidentifiable commit payouts are planned with the optimistic value
U = max(observed payouts) + 1 (1 when nothing is observed).

The planner objective is the exact undiscounted predicted return within the remaining budget B (gamma = 1):
  V_0(s) = 0,  V_h(s) = max( max_k R(s, k),  max_a [ r(s, a) + V_{h-1}(T(s, a)) ] )
over commit columns k (terminal) and known unary transitions a.

LSTD(lambda) (Boyan 2002; Bradtke & Barto 1996) for the continuation-value baseline:
  z_t = gamma lambda z_{t-1} + phi_t,  A = sum_t z_t (phi_t - gamma phi_{t+1})^T,  b = sum_t z_t r_t,  w = A^+ b
with phi_{T} = 0 at a terminal step and z reset at every episode / trial start.
"""

from __future__ import annotations

import numpy as np

NF = 6
EPS_RIDGE = 1e-2
RES_TOL = 1e-6
NEG = -1e9


def feats(rn: np.ndarray, cv: np.ndarray) -> np.ndarray:
    rn = np.asarray(rn, dtype=np.float64).reshape(-1)
    cv = np.atleast_2d(np.asarray(cv, dtype=np.float64))
    cv = cv.reshape(rn.size, cv.shape[-1]) if rn.size else np.zeros((0, NF - 3))
    out = np.zeros((rn.size, NF))
    out[:, 0] = 1.0
    out[:, 1] = rn
    out[:, 2] = rn * rn
    k = min(cv.shape[1], NF - 3)
    out[:, 3:3 + k] = cv[:, :k]
    return out


def ridge(Phi: np.ndarray, y: np.ndarray, eps: float = EPS_RIDGE) -> np.ndarray:
    m = Phi.shape[1]
    return np.linalg.solve(Phi.T @ Phi + eps * np.eye(m), Phi.T @ y)


def identifiable(Phi_obs: np.ndarray, Phi_q: np.ndarray) -> np.ndarray:
    """Is each query feature row in the row space of the observed design?"""
    if Phi_obs.shape[0] == 0:
        return np.zeros(Phi_q.shape[0], dtype=bool)
    _, S, Vt = np.linalg.svd(Phi_obs, full_matrices=False)
    V = Vt[S > 1e-8 * max(1.0, float(S.max()))]
    proj = (Phi_q @ V.T) @ V
    return np.abs(Phi_q - proj).sum(axis=1) < RES_TOL * max(1.0, float(np.abs(Phi_q).max()))


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss if ss > 0 else float("nan")


def lstd_stats(phi: np.ndarray, r: np.ndarray, phi_next: np.ndarray, start: np.ndarray, gamma: float, lam: float,
               weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) of LSTD(lambda) over a transition sequence; `start` marks the first step of each episode / trial.
    `weight` (optional, one per transition) scales each step's contribution (exact expectations over trajectories)."""
    m = phi.shape[1]
    A = np.zeros((m, m))
    b = np.zeros(m)
    z = np.zeros(m)
    for t in range(phi.shape[0]):
        if start[t]:
            z = np.zeros(m)
        z = gamma * lam * z + phi[t]
        w = 1.0 if weight is None else float(weight[t])
        A += w * np.outer(z, phi[t] - gamma * phi_next[t])
        b += w * z * r[t]
    return A, b


def lstd_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, b, rcond=None)[0]


def dp_plan(nxt: np.ndarray, valid: np.ndarray, r_step: np.ndarray, commit: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Finite-horizon undiscounted DP. nxt/valid/r_step [na, S] (unary), commit [na, S] (terminal payout, NEG where
    the action is not a commit). Returns (V[H + 1, S], Q[na, S] at horizon H)."""
    na, S = nxt.shape
    V = np.zeros((max(H, 0) + 1, S))
    Q = np.full((na, S), NEG)
    for h in range(1, H + 1):
        cont = np.where(valid, r_step + V[h - 1][np.clip(nxt, 0, S - 1)], NEG)
        Q = np.maximum(cont, commit)
        V[h] = np.maximum(Q.max(axis=0), NEG)
    return V, Q
