"""Pillar 4: transition graph over (cell, ego slot) states + value solve + exploration + LRTA* fallback.

Graph build (vectorized, O(N A)): predicted transitions from the scope kinematics and prototype contact
classes (PASS / PUSH / BLOCK; novel prototypes follow the free-space assumption), then level-2 class
overrides (blocked / reversed turns / unreliable -> uncertainty cost P_unc = W*H) and level-1 exact
overrides (realized next state, possibly non-local: slides and teleports).

Value solve: synchronous Bellman min-iteration V(s) = min_a [c(s,a) + V(T(s,a))] from the goal states,
O(N A) per sweep and at most N sweeps (in practice the graph diameter). The full arm re-solves whenever
the model changes, so non-local override edges (shortcuts) enter V immediately; the no-backward-sweep
ablation solves once per episode with non-local edges removed and afterwards only applies the LRTA*
backup at the current state. When the goal is unreachable in the model, an exploration value with zero
cost at novel transitions (untried kinematics, never-entered prototypes) is solved; failing that, LRTA*
(Korf 1990) on a Manhattan-initialized table with RNG tie-breaks.
"""

from __future__ import annotations

import numpy as np

from .state import E_MAX, Rng

CL_PASS, CL_PUSH, CL_BLOCK = 0, 1, 2
INF = 1e18


class Graph:
    def __init__(self) -> None:
        self.W = 1
        self.H = 1
        self.N = E_MAX
        self.A = 0
        self.T = np.zeros((E_MAX, 0), dtype=np.int64)
        self.cost = np.zeros((E_MAX, 0))
        self.novel = np.zeros((E_MAX, 0), dtype=bool)
        self.nonlocal_ = np.zeros((E_MAX, 0), dtype=bool)
        self.goal = np.zeros(E_MAX, dtype=bool)


def build_graph(W: int, H: int, A: int, cell_proto: np.ndarray, goal_cell: int, kin_next: np.ndarray,
                kin_disp: np.ndarray, kin_known: np.ndarray, p_class: np.ndarray, p_novel: np.ndarray,
                p_unrel_tr: np.ndarray, p_rot_rel: np.ndarray, p_unrel_rot: np.ndarray, ego_canon: np.ndarray,
                exact: np.ndarray, ep_T: np.ndarray) -> Graph:
    """exact: int64[m, 5] rows (state, action, next_cell, next_slot, nonlocal); ep_T[N, A]: live episode pose
    graph (observed next state or -1), used where the kinematics are still unknown."""
    g = Graph()
    nc = W * H
    N = nc * E_MAX
    g.W, g.H, g.N, g.A = W, H, N, A
    cells = np.arange(nc, dtype=np.int64)
    cx, cy = cells % W, cells // W
    T = np.empty((N, A), dtype=np.int64)
    cost = np.ones((N, A))
    novel = np.zeros((N, A), dtype=bool)
    nonloc = np.zeros((N, A), dtype=bool)
    p_unc = float(nc)
    is_goal = np.zeros(nc, dtype=bool)
    if 0 <= goal_cell < nc:
        is_goal[goal_cell] = True
    cls_cell = p_class[cell_proto]
    cls_cell = np.where(is_goal, CL_PASS, cls_cell)
    canon_inv = np.full(E_MAX, -1, dtype=np.int64)
    if (ego_canon >= 0).all():
        canon_inv[ego_canon] = np.arange(E_MAX)
    # vectorized over (ego e, action a, cell): arrays shaped [E, A, nc]
    ee = np.arange(E_MAX)[:, None, None]
    rows = cells[None, None, :] * E_MAX + ee  # [E, 1, nc]
    kn = kin_known[:A].T[:, :, None]  # [E, A, 1]
    e2 = kin_next[:A].T[:, :, None]
    valid = kn & (e2 >= 0) & (e2 < E_MAX)
    e2c = np.clip(e2, 0, E_MAX - 1)
    dx = kin_disp[:A, :, 0].T[:, :, None]
    dy = kin_disp[:A, :, 1].T[:, :, None]
    still = (dx == 0) & (dy == 0)
    seen = ep_T[(cells[None, :] * E_MAX + np.arange(E_MAX)[:, None]).reshape(-1)].reshape(E_MAX, nc, A).transpose(0, 2, 1)
    # in-place moves (rotations / no-ops)
    t_still = cells[None, None, :] * E_MAX + e2c
    if canon_inv[0] >= 0:
        ec = ego_canon[np.arange(E_MAX)][:, None, None]
        ec2 = ego_canon[e2c]
        d_pred = (ec2 - ec) % 4
        rev = canon_inv[(ec - d_pred) % 4]
        rel = p_rot_rel[cell_proto][None, None, :]
        turning = still & (e2c != ee)
        t_still = np.where(turning & (rel == 3), cells[None, None, :] * E_MAX + rev, t_still)
        c_rot = np.where(turning & p_unrel_rot[cell_proto][None, None, :], p_unc, 0.0)
    else:
        c_rot = np.zeros((1, 1, nc))
    # translations
    nx, ny = cx[None, None, :] + dx, cy[None, None, :] + dy
    inb = (nx >= 0) & (ny >= 0) & (nx < W) & (ny < H)
    dc = np.where(inb, ny * W + nx, 0)
    cls = np.where(inb, cls_cell[dc], CL_BLOCK)
    bx, by = nx + dx, ny + dy
    binb = (bx >= 0) & (by >= 0) & (bx < W) & (by < H)
    bc = np.where(binb, by * W + bx, 0)
    bfree = binb & (cls_cell[bc] == CL_PASS) & (cell_proto[bc] == 0)
    move = (cls == CL_PASS) | ((cls == CL_PUSH) & bfree)
    t_move = np.where(move, dc * E_MAX + e2c, rows)
    pd = np.where(inb, cell_proto[dc], 0)
    c_move = np.where(move & (cls == CL_PUSH), 1.0, 0.0) + np.where(inb & p_unrel_tr[pd] & ~is_goal[dc], p_unc, 0.0)
    nov_move = inb & (pd > 0) & p_novel[pd] & ~is_goal[dc]
    Tt = np.where(valid, np.where(still, t_still, t_move), np.where(seen >= 0, seen, rows))
    Ct = 1.0 + np.where(valid, np.where(still, c_rot, c_move), 0.0)
    Nt = np.where(valid, ~still & nov_move, seen < 0)
    Lt = valid & ~still & ((np.abs(dx) + np.abs(dy)) > 1)
    # [E, A, nc] -> [nc * E, A] with state = cell * E + e
    T[:] = Tt.transpose(2, 0, 1).reshape(N, A)
    cost[:] = Ct.transpose(2, 0, 1).reshape(N, A)
    novel[:] = Nt.transpose(2, 0, 1).reshape(N, A)
    nonloc[:] = np.broadcast_to(Lt, (E_MAX, A, nc)).transpose(2, 0, 1).reshape(N, A)
    for r in exact.tolist():
        s0, a, ncl, nsl, nl = (int(v) for v in r)
        if 0 <= s0 < N and 0 <= a < A and 0 <= ncl < nc and 0 <= nsl < E_MAX:
            T[s0, a] = ncl * E_MAX + nsl
            cost[s0, a] = 1.0
            novel[s0, a] = False
            nonloc[s0, a] = bool(nl)
    g.T, g.cost, g.novel, g.nonlocal_ = T, cost, novel, nonloc
    g.goal = np.repeat(is_goal, E_MAX)
    return g


def solve(g: Graph, drop_nonlocal: bool) -> tuple[np.ndarray, int]:
    V = np.full(g.N, INF)
    V[g.goal] = 0.0
    cost = np.where(g.nonlocal_, INF, g.cost) if drop_nonlocal else g.cost
    it = 0
    for it in range(1, g.N + 1):
        Vn = np.minimum(V, (cost + V[g.T]).min(axis=1))
        Vn[g.goal] = 0.0
        if np.array_equal(Vn, V):
            break
        V = Vn
    return V, it


def solve_explore(g: Graph, drop_nonlocal: bool) -> tuple[np.ndarray, int]:
    cost = np.where(g.nonlocal_, INF, g.cost) if drop_nonlocal else g.cost
    has = g.novel.any(axis=1)
    V = np.where(has, 0.0, INF)
    it = 0
    for it in range(1, g.N + 1):
        Q = np.where(g.novel, 0.0, cost + V[g.T])
        Vn = np.minimum(V, Q.min(axis=1))
        if np.array_equal(Vn, V):
            break
        V = Vn
    return V, it


def manhattan(g: Graph, goal_cell: int) -> np.ndarray:
    cells = np.arange(g.W * g.H, dtype=np.int64)
    gx, gy = goal_cell % g.W, goal_cell // g.W
    h = (np.abs(cells % g.W - gx) + np.abs(cells // g.W - gy)).astype(np.float64)
    return np.repeat(h, E_MAX)


def greedy(Q: np.ndarray) -> int:
    return int(np.argmin(Q))


def lrta_step(g: Graph, h: np.ndarray, s: int, rng: Rng) -> int:
    Q = g.cost[s] + h[g.T[s]]
    m = float(Q.min())
    if m > h[s]:
        h[s] = m
    ties = np.flatnonzero(Q <= m + 1e-9)
    return int(ties[rng.integers(ties.size)])
