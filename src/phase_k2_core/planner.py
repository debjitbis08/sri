"""Pillar 4: general-PState weighted A* + bounded backward sweep + LRTA* baseline.

Search state (one row per node): focal position pos[D_MAX] (first d columns), focal discrete state v (planner
coordinates of the scope model), positions of every movable entity mov[NM, D_MAX]. Keys are 64-bit and updated
incrementally: key = kf(pos, v) XOR (XOR_j km(j, mov_j)); a step XORs out the old and in the new parts.

Successors (vectorized over nodes x raw actions) come only from learned knowledge:
  kinematics   (T, Dw, known) of the scope model (aligned canonical prior or empirical table);
  locus overrides at the focal's cell (operator substitution, linear frame, discrete maps);
  contact      entity at the target: movable entities follow their learned effect slots (k_f, k_p) for the
               context g = (1, beyond_empty); static entities follow surface overrides (block / slide / portal /
               hazard), else their effect class for the same context b = beyond_empty (learned in the episode,
               Role A, or the free-space assumption for a never-seen (prototype, b) pair, at an extra cost P_NOVEL);
  state rows   for d = 0 scopes, transition exceptions keyed by focal state (`disc[0, c, v]`).
No push rule, grid shape, orientation count or symmetry group is written here.

Weighted A* (w = 1.25, budget 96 expansions, expanded in best-first batches of 24): f = g + w h_eff with
  h_eff(s) = settled backward-sweep distance of the focal position (when settled), else
             max(h_base(s), r) with r the sweep frontier radius and
  h_base(s) = min(|x - g|_1, min_j |x - u_j|_1 + 1 + |v_j - g|_1) / v_max  (portal landmarks u_j -> v_j),
  plus 1 if an attribute goal is unmet (d = 0 rank scopes: min_g |r - r_g| / max |delta| over goal ranks). The sweep
  is a bounded backward Dijkstra over focal positions (predecessors p = q - delta for every learned translation
  delta, plus non-local slide/portal edges) or, for d = 0 scopes with a state goal, over planner states
  (predecessors from every known transition incl. state exceptions), popping at most B_SWEEP = 16 per step.
"""

from __future__ import annotations

import numpy as np

from .override import M_BLOCK, M_LINEAR, M_OPSUB, M_SLIDE
from .state import D_MAX, mix64_i, pack_pos

W_ASTAR = 1.25
BUDGET = 96
BATCH = 24
NODE_CAP = 1024
B_SWEEP = 16
SW_CAP = 4096
P_NOVEL = 0.0
INF = 1e9
SLIDE_MAX = 32
MEMO_CAP = 4096  # expanded nodes memoized per planner context
NM_MAX = 8
CL_PASS, CL_BLOCK = 0, 1
EX_NONE, EX_GOAL, EX_EXPLORE = 0, 1, 2
XT_GOAL, XT_FREE, XT_ANY, XT_NOVEL = 0, 1, 2, 3  # search target: goal / free pose with untried unknown actions /
# any pose with untried unknown actions / entering a never-seen prototype


class Ctx:
    """Everything the successor function needs, as arrays (rebuilt when the model or the map changes)."""

    def __init__(self) -> None:
        self.d = 0
        self.na = 0
        self.nst = 1
        self.ncols = 1
        self.act_c = np.zeros(0, dtype=np.int64)
        self.T = np.zeros((1, 1), dtype=np.int64)
        self.Dw = np.zeros((1, 1, D_MAX), dtype=np.int64)
        self.known = np.zeros((0, 1), dtype=bool)
        self.known_col = np.zeros((1, 1), dtype=bool)
        self.s_keys = np.zeros(0, dtype=np.int64)  # static entities (sorted packed positions)
        self.s_proto = np.zeros(0, dtype=np.int64)
        self.cls = np.zeros((1, 2), dtype=np.int64)  # per (prototype, beyond_empty): CL_PASS / CL_BLOCK
        self.novel = np.zeros((1, 2), dtype=bool)
        self.pass_any = np.zeros(1, dtype=bool)  # passable in some context (position-level sweep, optimistic)
        self.surf = np.zeros((1, 2), dtype=np.int64)
        self.loc = np.zeros((1, 1), dtype=np.int64)
        self.locv = np.zeros((1, 1), dtype=np.int64)
        self.disc = np.full((1, 1, 1), -1, dtype=np.int64)
        self.exit_pos = np.zeros((1, D_MAX), dtype=np.int64)
        self.has_exit = np.zeros(1, dtype=bool)
        self.hazard = np.zeros(1, dtype=bool)
        self.ex_in = np.zeros(0, dtype=np.int64)  # episode exact rows (packed in, out position)
        self.ex_out = np.zeros((0, D_MAX), dtype=np.int64)
        self.nm = 0
        self.mov_eff = np.zeros((0, 2, 2), dtype=np.int64)  # per movable: [beyond_empty] -> (k_f, k_p)
        self.goal_kind = -1
        self.goal_pos = np.zeros(D_MAX, dtype=np.int64)
        self.goal_states = np.zeros(1, dtype=bool)
        self.commit = np.zeros(0, dtype=bool)  # commit (arity 2) raw actions: terminal, never a planner move
        self.rank_h = False  # d = 0 rank scope: planner states are ranks
        self.goal_ranks = np.zeros(0, dtype=np.int64)
        self.vmax = 1.0
        self.portal_u = np.zeros((0, D_MAX), dtype=np.int64)
        self.portal_v = np.zeros((0, D_MAX), dtype=np.int64)
        self.disp_set = np.zeros((0, D_MAX), dtype=np.int64)
        self.disp_rank = 0
        self.raw_state = np.zeros(1, dtype=np.int64)  # raw state slot of each planner state (-1 = unseen)
        self.att = np.zeros(0, dtype=np.int64)  # sorted keys of (pose, raw state, action) tried this episode
        self.use_override = True
        self.use_ovr_sweep = True
        # memo of expanded nodes for this context: node key -> successor rows (filled lazily by `expand`)
        self.mc_key = np.zeros(0, dtype=np.int64)
        self.mc_idx = np.zeros(0, dtype=np.int64)
        self.mc_n = 0
        self.mc_pos = np.zeros((0, 0, D_MAX), dtype=np.int64)
        self.mc_v = np.zeros((0, 0), dtype=np.int64)
        self.mc_mov = np.zeros((0, 0, 1, D_MAX), dtype=np.int64)
        self.mc_cost = np.zeros((0, 0))
        self.mc_valid = np.zeros((0, 0), dtype=bool)
        self.mc_nov = np.zeros((0, 0), dtype=bool)


def focal_key(pos: np.ndarray, v: np.ndarray, d: int) -> np.ndarray:
    return mix64_i(pack_pos(pos, d) * 64 + v + 1)


def mov_key(j: np.ndarray, mpos: np.ndarray, d: int) -> np.ndarray:
    return mix64_i(pack_pos(mpos, d) * 64 + j + 977)


def node_key(pos: np.ndarray, v: np.ndarray, mov: np.ndarray, d: int) -> np.ndarray:
    k = focal_key(pos, v, d)
    for j in range(mov.shape[1] if mov.ndim == 3 else 0):
        k = k ^ mov_key(np.full(pos.shape[0], j), mov[:, j], d)
    return k


def proto_at(ctx: Ctx, keys: np.ndarray) -> np.ndarray:
    if ctx.s_keys.size == 0:
        return np.zeros(keys.shape, dtype=np.int64)
    i = np.minimum(np.searchsorted(ctx.s_keys, keys), ctx.s_keys.size - 1)
    return np.where(ctx.s_keys[i] == keys, ctx.s_proto[i], 0)


def mov_at(mov: np.ndarray, p: np.ndarray, nm: int) -> tuple[np.ndarray, np.ndarray]:
    """Index of the movable at position p for each row (and whether there is one)."""
    if nm == 0:
        z = np.zeros(p.shape[0], dtype=np.int64)
        return z, z.astype(bool)
    hit = np.all(mov[:, :nm] == p[:, None, :], axis=2)
    return np.argmax(hit, axis=1), hit.any(axis=1)


def successors(ctx: Ctx, pos: np.ndarray, v: np.ndarray, mov: np.ndarray, use_override: bool) -> tuple[np.ndarray, ...]:
    """Expand B nodes by every raw action -> arrays over N = B * na rows (row = node * na + action).

    Returns (npos, nv, nmov, cost, valid, novel_entered, moved_j) where valid = known and non-terminal.
    """
    B, na, d, nm = pos.shape[0], ctx.na, ctx.d, ctx.nm
    a = np.tile(np.arange(na), B)
    src = np.repeat(np.arange(B), na)
    p0 = pos[src]
    v0 = v[src]
    m0 = mov[src].copy()
    c = ctx.act_c[a]
    vv = np.clip(v0, 0, ctx.nst - 1)
    valid = (c >= 0) & (v0 >= 0) & ctx.known[a, vv]
    term = ctx.commit[a] if ctx.commit.size else np.zeros(src.size, dtype=bool)
    cc = np.clip(c, 0, ctx.ncols - 1)
    lk = pack_pos(p0, d)
    lp = proto_at(ctx, lk) if d > 0 else np.zeros(src.size, dtype=np.int64)
    alpha = np.ones(src.size, dtype=np.int64)
    dm = np.full(src.size, -1, dtype=np.int64)
    if use_override:
        mode = ctx.loc[lp, cc]
        lv = ctx.locv[lp, cc]
        dm = ctx.disc[lp, cc, np.clip(vv, 0, ctx.disc.shape[2] - 1)]
        valid |= (c >= 0) & (v0 >= 0) & (dm >= 0)
        sub = mode == M_OPSUB
        cs = np.clip(np.where(sub, lv, cc), 0, ctx.ncols - 1)
        valid &= ~sub | ctx.known_col[cs, vv]
        cc = cs
        alpha = np.where(mode == M_LINEAR, lv, 1)
    valid &= ~term
    nv = np.where(dm >= 0, dm, ctx.T[cc, vv])
    dl = ctx.Dw[cc, vv] * alpha[:, None]
    moving = np.any(dl != 0, axis=1)
    np_ = p0.copy()
    cost = np.ones(src.size)
    nov = np.zeros(src.size, dtype=bool)
    moved_j = np.full(src.size, -1, dtype=np.int64)
    if d > 0 and moving.any():
        t = p0 + dl
        tk = pack_pos(t, d)
        sp = proto_at(ctx, tk)
        j, hm = mov_at(m0, t, nm)
        b = t + dl
        bk = pack_pos(b, d)
        _, hmb = mov_at(m0, b, nm)
        bempty = (proto_at(ctx, bk) == 0) & ~hmb
        # movable partner
        if nm:
            eff = ctx.mov_eff[j, bempty.astype(np.int64)]  # [N, 2]
            push = moving & hm & (eff[:, 0] == 1) & (eff[:, 1] == 1)
            passm = moving & hm & (eff[:, 0] == 1) & (eff[:, 1] == 0)
            r = np.flatnonzero(push)
            m0[r, j[r]] = b[r]
            moved_j[r] = j[r]
            np_ = np.where((push | passm)[:, None], t, np_)
        # static partner
        st = moving & ~hm & (sp > 0)
        free = moving & ~hm & (sp == 0)
        smode = np.zeros(src.size, dtype=np.int64)
        if use_override:
            smode = ctx.surf[sp, np.clip(c, 0, ctx.ncols - 1)]
            smode = np.where(smode == 0, ctx.surf[sp, ctx.ncols], smode)
        bi = bempty.astype(np.int64)
        enter = (st & (smode != M_BLOCK) & ((ctx.cls[sp, bi] == CL_PASS) | (smode == M_SLIDE))) | free
        nov = st & enter & ctx.novel[sp, bi]
        np_ = np.where(enter[:, None], t, np_)
        slide = enter & (smode == M_SLIDE)
        if slide.any():
            r = np.flatnonzero(slide)
            cur = t[r].copy()
            dd = dl[r]
            pi = sp[r]
            mm = m0[r]
            for _ in range(SLIDE_MAX):
                nxt = cur + dd
                nk = pack_pos(nxt, d)
                pn = proto_at(ctx, nk)
                _, hmn = mov_at(mm, nxt, nm)
                blocked = hmn | ((pn > 0) & ~ctx.pass_any[pn] & ~ctx.hazard[pn])
                on = (proto_at(ctx, pack_pos(cur, d)) == pi) & ~blocked
                if not on.any():
                    break
                cur = np.where(on[:, None], nxt, cur)
            np_[r] = cur
        land = pack_pos(np_, d)
        if use_override:
            lpp = proto_at(ctx, land)
            port = moving & ctx.has_exit[lpp]
            np_ = np.where(port[:, None], ctx.exit_pos[lpp], np_)
            if ctx.ex_in.size:
                ei = np.minimum(np.searchsorted(ctx.ex_in, land), ctx.ex_in.size - 1)
                exh = moving & (ctx.ex_in[ei] == land)
                np_ = np.where(exh[:, None], ctx.ex_out[ei], np_)
            haz = ctx.hazard[proto_at(ctx, pack_pos(np_, d))] | ctx.hazard[lpp]
            valid &= ~(moving & haz)
    cost = cost + P_NOVEL * nov
    return np_, nv, m0, cost, valid, nov, moved_j


def _grow(a: np.ndarray, cap: int, n: int) -> np.ndarray:
    out = np.zeros((cap,) + a.shape[1:], dtype=a.dtype)
    out[:n] = a[:n]
    return out


def expand(ctx: Ctx, keys: np.ndarray, pos: np.ndarray, v: np.ndarray, mov: np.ndarray, use_override: bool) -> tuple:
    """`successors` with a per-context memo keyed by node key (rows ordered node-major, action-minor).

    Rows live in append-only buffers (grown by doubling); only the sorted key index is rebuilt per insert."""
    na = ctx.na
    nmw = mov.shape[1]
    if (use_override != ctx.use_override or ctx.mc_n > MEMO_CAP or ctx.mc_pos.shape[1:] != (na, D_MAX)
            or ctx.mc_mov.shape[2] != nmw):
        ctx.mc_key = np.zeros(0, dtype=np.int64)
        ctx.mc_idx = np.zeros(0, dtype=np.int64)
        ctx.mc_n = 0
        ctx.use_override = use_override
        cap = 64
        ctx.mc_pos = np.zeros((cap, na, D_MAX), dtype=np.int64)
        ctx.mc_v = np.zeros((cap, na), dtype=np.int64)
        ctx.mc_mov = np.zeros((cap, na, nmw, D_MAX), dtype=np.int64)
        ctx.mc_cost = np.zeros((cap, na))
        ctx.mc_valid = np.zeros((cap, na), dtype=bool)
        ctx.mc_nov = np.zeros((cap, na), dtype=bool)
    hit_i = np.full(keys.size, -1, dtype=np.int64)
    if ctx.mc_key.size:
        j = np.minimum(np.searchsorted(ctx.mc_key, keys), ctx.mc_key.size - 1)
        hit_i = np.where(ctx.mc_key[j] == keys, ctx.mc_idx[j], -1)
    miss = np.flatnonzero(hit_i < 0)
    if miss.size:
        uk, ui = np.unique(keys[miss], return_index=True)
        um = miss[ui]
        npos, nv, nmov, cost, valid, nov, _ = successors(ctx, pos[um], v[um], mov[um], use_override)
        m = um.size
        n0 = ctx.mc_n
        if n0 + m > ctx.mc_pos.shape[0]:
            cap = max(2 * ctx.mc_pos.shape[0], n0 + m)
            ctx.mc_pos, ctx.mc_v, ctx.mc_mov = _grow(ctx.mc_pos, cap, n0), _grow(ctx.mc_v, cap, n0), _grow(ctx.mc_mov, cap, n0)
            ctx.mc_cost, ctx.mc_valid, ctx.mc_nov = _grow(ctx.mc_cost, cap, n0), _grow(ctx.mc_valid, cap, n0), _grow(ctx.mc_nov, cap, n0)
        r = slice(n0, n0 + m)
        ctx.mc_pos[r] = npos.reshape(m, na, D_MAX)
        ctx.mc_v[r] = nv.reshape(m, na)
        ctx.mc_mov[r] = nmov.reshape(m, na, nmw, D_MAX)
        ctx.mc_cost[r] = cost.reshape(m, na)
        ctx.mc_valid[r] = valid.reshape(m, na)
        ctx.mc_nov[r] = nov.reshape(m, na)
        ctx.mc_n = n0 + m
        allk = np.concatenate([ctx.mc_key, uk])
        alli = np.concatenate([ctx.mc_idx, np.arange(n0, n0 + m, dtype=np.int64)])
        o = np.argsort(allk, kind="stable")
        ctx.mc_key, ctx.mc_idx = allk[o], alli[o]
        j = np.minimum(np.searchsorted(ctx.mc_key, keys), ctx.mc_key.size - 1)
        hit_i = ctx.mc_idx[j]
    return (ctx.mc_pos[hit_i].reshape(-1, D_MAX), ctx.mc_v[hit_i].reshape(-1), ctx.mc_mov[hit_i].reshape(-1, nmw, D_MAX),
            ctx.mc_cost[hit_i].reshape(-1), ctx.mc_valid[hit_i].reshape(-1), ctx.mc_nov[hit_i].reshape(-1))


def is_goal(ctx: Ctx, pos: np.ndarray, v: np.ndarray) -> np.ndarray:
    if ctx.goal_kind == 0:
        return np.all(pos[:, : ctx.d] == ctx.goal_pos[None, : ctx.d], axis=1)
    if ctx.goal_kind == 1:
        return ctx.goal_states[np.clip(v, 0, ctx.goal_states.size - 1)] & (v >= 0)
    return np.zeros(pos.shape[0], dtype=bool)


def h_base(ctx: Ctx, pos: np.ndarray, use_portal: bool, v: np.ndarray | None = None) -> np.ndarray:
    if ctx.d == 0 and ctx.rank_h and v is not None and ctx.goal_ranks.size:
        r = np.asarray(v, dtype=np.int64)
        h = np.abs(r[:, None] - ctx.goal_ranks[None, :]).min(axis=1).astype(np.float64) / ctx.vmax
        return np.where(r >= 0, h, 0.0)
    if ctx.goal_kind != 0 or ctx.d == 0:
        return np.zeros(pos.shape[0])
    d = ctx.d
    h = np.abs(pos[:, :d] - ctx.goal_pos[None, :d]).sum(axis=1).astype(np.float64)
    if use_portal and ctx.portal_u.shape[0]:
        du = np.abs(pos[:, None, :d] - ctx.portal_u[None, :, :d]).sum(axis=2)
        dv = np.abs(ctx.portal_v[:, :d] - ctx.goal_pos[None, :d]).sum(axis=1)
        h = np.minimum(h, (du + 1 + dv[None, :]).min(axis=1))
    return h / ctx.vmax


# ---------------------------------------------------------------------- bounded backward sweep
class Sweep:
    """Backward Dijkstra over focal positions with at most B_SWEEP pops per environment step."""

    def __init__(self) -> None:
        self.key = np.zeros(SW_CAP, dtype=np.int64)
        self.pos = np.zeros((SW_CAP, D_MAX), dtype=np.int64)
        self.dist = np.full(SW_CAP, INF)
        self.state = np.zeros(SW_CAP, dtype=np.int64)  # 0 empty, 1 open, 2 settled
        self.n = 0
        self.radius = 0.0
        self.active = False
        self.done = False
        self.nl_src = np.zeros((0, D_MAX), dtype=np.int64)
        self.nl_dst = np.zeros(0, dtype=np.int64)
        self.lb_key = np.zeros(0, dtype=np.int64)  # sorted keys / distances of a previous sweep kept as lower bounds
        self.lb_dist = np.zeros(0)
        self.discrete = False
        self.pred_src = np.zeros(0, dtype=np.int64)
        self.pred_dst = np.zeros(0, dtype=np.int64)
        self._sorted_n = -1
        self._order = np.zeros(0, dtype=np.int64)
        self._sk = np.zeros(0, dtype=np.int64)

    def keep_lower_bounds(self) -> None:
        """Before a restart caused by a cost-increasing change: settled distances stay admissible lower bounds."""
        st = np.flatnonzero(self.state[: self.n] == 2)
        if st.size == 0:
            return
        k = np.concatenate([self.lb_key, self.key[st]])
        dd = np.concatenate([self.lb_dist, self.dist[st]])
        o = np.lexsort((-dd, k))
        k, dd = k[o], dd[o]
        first = np.concatenate([[True], k[1:] != k[:-1]])
        self.lb_key, self.lb_dist = k[first], dd[first]

    def drop_lower_bounds(self) -> None:
        self.lb_key = np.zeros(0, dtype=np.int64)
        self.lb_dist = np.zeros(0)

    def reset(self) -> None:
        self.key[: self.n] = 0
        self.state[: self.n] = 0
        self.dist[: self.n] = INF
        self.n = 0
        self.radius = 0.0
        self.active = False
        self.done = False
        self._sorted_n = -1

    def find(self, keys: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return np.full(keys.shape, -1, dtype=np.int64)
        if self._sorted_n != self.n:
            self._order = np.argsort(self.key[: self.n], kind="stable")
            self._sk = self.key[: self.n][self._order]
            self._sorted_n = self.n
        i = np.minimum(np.searchsorted(self._sk, keys), self.n - 1)
        return np.where(self._sk[i] == keys, self._order[i], -1)

    def _relax(self, p: np.ndarray, dist: np.ndarray, d: int) -> None:
        if p.shape[0] == 0:
            return
        k = pack_pos(p, d)
        u, first = np.unique(k, return_index=True)
        best = np.full(u.size, INF)
        np.minimum.at(best, np.searchsorted(u, k), dist)
        idx = self.find(u)
        for i in range(u.size):
            j = int(idx[i])
            if j < 0:
                if self.n >= SW_CAP:
                    continue
                j = self.n
                self.n += 1
                self.key[j] = int(u[i])
                self.pos[j] = p[first[i]]
                self.dist[j] = best[i]
                self.state[j] = 1
            elif self.state[j] == 1 and best[i] < self.dist[j]:
                self.dist[j] = best[i]

    def start(self, ctx: Ctx) -> None:
        """Seed from the goal and precompute non-local edges (slides, portals) of the current model."""
        self.reset()
        self.discrete = False
        if ctx.d == 0 and ctx.goal_kind == 1 and ctx.goal_states.any():
            self._start_discrete(ctx)
            return
        if ctx.goal_kind != 0 or ctx.d == 0 or ctx.disp_set.shape[0] == 0:
            return
        self.active = True
        self._relax(ctx.goal_pos[None, :].copy(), np.zeros(1), ctx.d)
        # non-local edges: entering a slide or portal cell from each neighbour
        srcs, dsts = [], []
        special = np.flatnonzero((ctx.surf[:, ctx.ncols] == M_SLIDE) | ctx.has_exit)
        if special.size and ctx.s_keys.size:
            cells = np.flatnonzero(np.isin(ctx.s_proto, special))
            for ci in cells.tolist():
                cpos = unpack(ctx.s_keys[ci], ctx.d)
                for dl in ctx.disp_set:
                    p = cpos - dl
                    pos = p[None, :].copy()
                    npos = self.simulate(ctx, pos, dl)
                    if npos is not None:
                        srcs.append(p)
                        dsts.append(int(pack_pos(npos[None, :], ctx.d)[0]))
        self.nl_src = np.asarray(srcs, dtype=np.int64).reshape(-1, D_MAX)
        self.nl_dst = np.asarray(dsts, dtype=np.int64)

    def _start_discrete(self, ctx: Ctx) -> None:
        """d = 0: backward Dijkstra over planner states; predecessors from every known transition of the model."""
        nst = ctx.nst
        v = np.arange(nst)
        z = np.zeros((nst, D_MAX), dtype=np.int64)
        npos, nv, _, _, valid, _, _ = successors(ctx, z, v, np.zeros((nst, 1, D_MAX), dtype=np.int64), ctx.use_ovr_sweep)
        src = np.repeat(v, ctx.na)
        m = valid & (nv != src) & (nv >= 0)
        self.pred_dst = nv[m]
        self.pred_src = src[m]
        self.discrete = True
        self.active = True
        g = np.flatnonzero(ctx.goal_states[:nst])
        self.key[: g.size] = g
        self.dist[: g.size] = 0.0
        self.state[: g.size] = 1
        self.n = int(g.size)
        self._sorted_n = -1

    def _pop_discrete(self, budget: int) -> int:
        op = np.flatnonzero(self.state[: self.n] == 1)
        if op.size == 0:
            self.done = True
            self.radius = INF
            return 0
        op = op[self.dist[op] <= float(self.dist[op].min()) + 1e-9]
        k = min(int(budget), op.size)
        sel = op[:k]
        self.state[sel] = 2
        for i in sel.tolist():
            q = int(self.key[i])
            for p in np.unique(self.pred_src[self.pred_dst == q]).tolist():
                j = int(self.find(np.array([p], dtype=np.int64))[0])
                nd = float(self.dist[i]) + 1.0
                if j < 0 and self.n < SW_CAP:
                    j = self.n
                    self.n += 1
                    self.key[j] = p
                    self.dist[j] = nd
                    self.state[j] = 1
                    self._sorted_n = -1
                elif j >= 0 and self.state[j] == 1 and nd < self.dist[j]:
                    self.dist[j] = nd
        rest = np.flatnonzero(self.state[: self.n] == 1)
        self.radius = float(self.dist[rest].min()) if rest.size else INF
        if rest.size == 0:
            self.done = True
        return k

    @staticmethod
    def simulate(ctx: Ctx, pos: np.ndarray, dl: np.ndarray):
        """Where a translation dl from pos lands under the model (None if blocked or hazardous)."""
        p0 = pos[0]
        if not standable(ctx, p0[None, :])[0]:
            return None
        t = p0 + dl
        sp = int(proto_at(ctx, pack_pos(t[None, :], ctx.d))[0])
        if sp > 0 and not ctx.pass_any[sp] and ctx.surf[sp, ctx.ncols] != M_SLIDE:
            return None
        cur = t.copy()
        if sp > 0 and ctx.surf[sp, ctx.ncols] == M_SLIDE:
            for _ in range(SLIDE_MAX):
                nxt = cur + dl
                pn = int(proto_at(ctx, pack_pos(nxt[None, :], ctx.d))[0])
                if pn > 0 and not ctx.pass_any[pn] and not ctx.hazard[pn]:
                    break
                if int(proto_at(ctx, pack_pos(cur[None, :], ctx.d))[0]) != sp:
                    break
                cur = nxt
        lp = int(proto_at(ctx, pack_pos(cur[None, :], ctx.d))[0])
        if ctx.has_exit[lp]:
            cur = ctx.exit_pos[lp].copy()
        if ctx.hazard[int(proto_at(ctx, pack_pos(cur[None, :], ctx.d))[0])] or ctx.hazard[lp]:
            return None
        return cur

    def step(self, ctx: Ctx, budget: int) -> int:
        """Pop up to `budget` open positions in distance order, relaxing predecessors after each batch, so a
        small frontier near the goal does not cap the step at one distance layer. Returns pops."""
        pops = 0
        while pops < budget:
            k = self._pop_batch(ctx, int(budget) - pops)
            if k == 0:
                break
            pops += k
        return pops

    def _pop_batch(self, ctx: Ctx, budget: int) -> int:
        """Pop the lowest-distance open positions (at most `budget`, all at the minimum distance layer first)."""
        if not self.active or self.done or budget <= 0:
            return 0
        if self.discrete:
            return self._pop_discrete(budget)
        op = np.flatnonzero(self.state[: self.n] == 1)
        if op.size == 0:
            self.done = True
            self.radius = INF
            return 0
        op = op[self.dist[op] <= float(self.dist[op].min()) + 1e-9]  # one distance layer: exact for any costs
        k = min(int(budget), op.size)
        sel = op[np.argsort(self.dist[op], kind="stable")[:k]]
        self.state[sel] = 2
        d = ctx.d
        q = self.pos[sel]
        qd = self.dist[sel]
        # local predecessors: q must be a plain landing cell
        qp = proto_at(ctx, self.key[sel])
        plain = ~ctx.hazard[qp] & ~ctx.has_exit[qp] & (ctx.surf[qp, ctx.ncols] != M_SLIDE) & ~((qp > 0) & ~ctx.pass_any[qp])
        cost_in = 1.0 + P_NOVEL * ((qp > 0) & ctx.novel[qp].any(axis=1))
        ps, ds = [], []
        for dl in ctx.disp_set:
            p = q - dl[None, :]
            ok = plain & standable(ctx, p)
            ps.append(p[ok])
            ds.append((qd + cost_in)[ok])
        if self.nl_dst.size:
            for i in range(sel.size):
                hit = np.flatnonzero(self.nl_dst == self.key[sel[i]])
                if hit.size:
                    ps.append(self.nl_src[hit])
                    ds.append(np.full(hit.size, qd[i] + 1.0))
        self._relax(np.concatenate(ps), np.concatenate(ds), d)
        rest = np.flatnonzero(self.state[: self.n] == 1)
        self.radius = float(self.dist[rest].min()) if rest.size else INF
        if rest.size == 0:
            self.done = True  # every position never settled is unreachable under the model: h = INF
        return k

    def value(self, ctx: Ctx, pos: np.ndarray, use_portal: bool, v: np.ndarray | None = None) -> np.ndarray:
        hb = h_base(ctx, pos, use_portal, v)
        if not self.active:
            return hb
        if self.discrete:
            idx = self.find(np.asarray(v, dtype=np.int64))
            settled = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
            bound = np.where(self.done, INF, np.maximum(hb, self.radius))
            return np.where(settled, self.dist[np.maximum(idx, 0)], bound)
        idx = self.find(pack_pos(pos, ctx.d))
        settled = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
        bound = np.maximum(hb, self.radius / ctx.vmax)
        if self.lb_key.size:
            pk = pack_pos(pos, ctx.d)
            j = np.minimum(np.searchsorted(self.lb_key, pk), self.lb_key.size - 1)
            bound = np.where(self.lb_key[j] == pk, np.maximum(bound, self.lb_dist[j] / ctx.vmax), bound)
        return np.where(settled, self.dist[np.maximum(idx, 0)] / ctx.vmax, bound)


def free_pose(ctx: Ctx, p: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """No entity on the position or on any unit neighbour (where probes give clean observations)."""
    d = ctx.d
    if d == 0:
        return np.ones(p.shape[0], dtype=bool)
    ok = proto_at(ctx, pack_pos(p, d)) == 0
    ok &= ~mov_at(mov, p, ctx.nm)[1]
    for i in range(d):
        for sgn in (1, -1):
            q = p.copy()
            q[:, i] += sgn
            ok &= (proto_at(ctx, pack_pos(q, d)) == 0) & ~mov_at(mov, q, ctx.nm)[1]
    return ok


def attempt_key(pose_key: np.ndarray, raw_state: np.ndarray, a: np.ndarray) -> np.ndarray:
    return mix64_i((np.asarray(pose_key) + 1) * 1031 + (np.asarray(raw_state) + 2) * 17 + np.asarray(a))


def unattempted(ctx: Ctx, p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Does state v at position p still have an unknown action not tried there in this episode?"""
    vv = np.clip(v, 0, ctx.nst - 1)
    unk = ~ctx.known[:, vv].T  # [N, na]
    pk = pack_pos(p, ctx.d)
    rs = ctx.raw_state[vv]
    keys = attempt_key(pk[:, None], rs[:, None], np.arange(ctx.na)[None, :])
    tried = np.isin(keys, ctx.att) if ctx.att.size else np.zeros(keys.shape, dtype=bool)
    return np.any(unk & ~tried, axis=1)


def standable(ctx: Ctx, p: np.ndarray) -> np.ndarray:
    sp = proto_at(ctx, pack_pos(p, ctx.d))
    return ~ctx.hazard[sp] & ~((sp > 0) & ~ctx.pass_any[sp])


def unpack(key: int, d: int) -> np.ndarray:
    out = np.zeros(D_MAX, dtype=np.int64)
    for i in range(d):
        out[i] = ((int(key) >> (21 * i)) & ((1 << 21) - 1)) - (1 << 20)
    return out


# ---------------------------------------------------------------------- weighted A*
class Search:
    """Node table for one weighted A* call (fixed-capacity arrays)."""

    def __init__(self, nm: int) -> None:
        self.key = np.zeros(NODE_CAP, dtype=np.int64)
        self.g = np.zeros(NODE_CAP)
        self.f = np.zeros(NODE_CAP)
        self.h = np.zeros(NODE_CAP)
        self.par = np.full(NODE_CAP, -1, dtype=np.int64)
        self.act = np.full(NODE_CAP, -1, dtype=np.int64)
        self.pos = np.zeros((NODE_CAP, D_MAX), dtype=np.int64)
        self.v = np.zeros(NODE_CAP, dtype=np.int64)
        self.mov = np.zeros((NODE_CAP, max(nm, 1), D_MAX), dtype=np.int64)
        self.open = np.zeros(NODE_CAP, dtype=bool)
        self.nov = np.zeros(NODE_CAP, dtype=bool)
        self.n = 0


def astar(ctx: Ctx, sw: Sweep, pos0: np.ndarray, v0: int, mov0: np.ndarray, use_override: bool, use_portal: bool,
          explore: int, budget: int) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Weighted A* from the current node. Returns (actions, expected node keys, outcome, expansions, progress).

    outcome EX_GOAL: path reaches the goal; EX_EXPLORE: path reaches an exploration target (explore mode: a free
    pose whose state still has unknown actions while the kinematic model is incomplete, else entering a
    never-seen prototype); EX_NONE: partial path to the
    generated node with the lowest heuristic (empty if nothing was generated); progress = h(root) - h(end).
    """
    nm = ctx.nm
    S = Search(nm)
    S.pos[0] = pos0
    S.v[0] = v0
    S.mov[0, :nm] = mov0[:nm]
    S.key[0] = node_key(S.pos[:1], S.v[:1], S.mov[:1, :nm], ctx.d)[0]
    h0 = 0.0 if explore else float(sw.value(ctx, S.pos[:1], use_portal, S.v[:1])[0]) + float(ctx.goal_kind == 1 and not is_goal(ctx, S.pos[:1], S.v[:1])[0])
    S.h[0] = h0
    S.f[0] = W_ASTAR * h0
    S.open[0] = True
    S.n = 1
    if not explore and is_goal(ctx, S.pos[:1], S.v[:1])[0]:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_GOAL, 0, 0.0
    found = -1
    outcome = EX_NONE
    exp = 0
    while exp < budget and found < 0:
        op = np.flatnonzero(S.open[: S.n])
        if op.size == 0:
            break
        k = min(BATCH, budget - exp, op.size)
        sel = op[np.argsort(S.f[op], kind="stable")[:k]]
        S.open[sel] = False
        exp += k
        npos, nv, nmov, cost, valid, nov = expand(ctx, S.key[sel], S.pos[sel], S.v[sel], S.mov[sel, :max(nm, 1)], use_override)
        par = np.repeat(sel, ctx.na)
        act = np.tile(np.arange(ctx.na), sel.size)
        r = np.flatnonzero(valid)
        if r.size == 0:
            continue
        keys = node_key(npos[r], nv[r], nmov[r, :nm], ctx.d) if nm else focal_key(npos[r], nv[r], ctx.d)
        g = S.g[par[r]] + cost[r]
        _, first = np.unique(keys, return_index=True)
        r, keys, g = r[first], keys[first], g[first]
        exist = np.isin(keys, S.key[: S.n])
        r, keys, g = r[~exist], keys[~exist], g[~exist]
        room = NODE_CAP - S.n
        r, keys, g = r[:room], keys[:room], g[:room]
        m = r.size
        if m == 0:
            continue
        ii = np.arange(S.n, S.n + m)
        S.key[ii] = keys
        S.g[ii] = g
        S.pos[ii] = npos[r]
        S.v[ii] = nv[r]
        S.mov[ii, :nm] = nmov[r, :nm]
        S.par[ii] = par[r]
        S.act[ii] = act[r]
        S.nov[ii] = nov[r]
        if explore:
            hv = np.zeros(m)
        else:
            hv = sw.value(ctx, npos[r], use_portal, nv[r]) + ((ctx.goal_kind == 1) & ~is_goal(ctx, npos[r], nv[r]))
        S.h[ii] = hv
        S.f[ii] = g + W_ASTAR * hv
        S.open[ii] = hv < INF / 2
        S.n += m
        if explore == XT_FREE:
            tgt = unattempted(ctx, npos[r], nv[r]) & free_pose(ctx, npos[r], nmov[r, :nm])
        elif explore == XT_ANY:
            tgt = unattempted(ctx, npos[r], nv[r])
        elif explore == XT_NOVEL:
            tgt = nov[r]
        else:
            tgt = is_goal(ctx, npos[r], nv[r])
        if tgt.any():
            cand = ii[tgt]
            found = int(cand[np.argmin(S.g[cand])])
            outcome = EX_EXPLORE if explore else EX_GOAL
    if found < 0:
        if S.n <= 1 or explore:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_NONE, exp, 0.0
        cand = np.arange(1, S.n)
        found = int(cand[np.lexsort((S.g[cand], S.h[cand]))[0]])
        op = np.flatnonzero(S.open[1: S.n] & (S.h[1: S.n] < INF / 2)) + 1
        if S.h[found] >= S.h[0] - 1e-9 and op.size:
            # no node lowers h: head for the open frontier node with the lowest g + h (RTAA*-style)
            found = int(op[np.lexsort((S.h[op], S.g[op] + S.h[op]))[0]])
        if S.h[found] >= INF / 2:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_NONE, exp, 0.0
    acts, keys = [], []
    i = found
    while i > 0:
        acts.append(int(S.act[i]))
        keys.append(int(S.key[i]))
        i = int(S.par[i])
    return np.asarray(acts[::-1], dtype=np.int64), np.asarray(keys[::-1], dtype=np.int64), outcome, exp, float(S.h[0] - S.h[found])
