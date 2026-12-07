"""Pillar 4: factored relational weighted A* + bounded backward sweep + LRTA* baseline (K.3, forked for K-Dyna).

K-Dyna fork: `CALLS` counts A* calls, sweep steps, sweep starts and search-workspace allocations; with `TRAP[0] = 1`
any of them raises (the replacement arms run with the trap armed). Behaviour is otherwise unchanged from K.3.

Search node (one row per node): focal position pos[D_MAX] (first d columns), focal discrete state v (planner
coordinates of the scope model), the carried active entity car (-1 none), and for every active non-focal entity j
(<= NE_ACT: movables, acquirables, stateful entities, named partners) its prototype es[j] (state) and position
ep[j] (POS_NONE while carried), plus v2 bits (IDENTIFIED latent preconditions set in this episode, uint8). Keys
are 64-bit: kf(pos, v) XOR mix(car) XOR (XOR_j ke(j, ep_j, es_j)) XOR mix(v2); node tables are open-addressed
(power-of-2 HT_CAP, vectorized linear probing) -- no sorting allocations per batch.

Successors (vectorized over nodes x raw actions) come only from learned knowledge:
  kinematics   (T, Dw, known) of the scope model (aligned canonical prior or empirical table);
  locus overrides at the focal's cell (operator substitution, linear frame, discrete maps);
  contact      entity at the target: active entities follow the effect slots (k_f, k_p) of their current prototype
               for the context b = beyond_empty; static entities follow surface overrides (block / slide / portal /
               hazard), else their effect class (learned in the episode, Role A, or the free-space assumption for a
               never-seen (prototype, b) pair);
  interaction  a non-moving action applied to a partner (the active entity at the action's locus pos + Dw[locc[a], v]
               in coordinate scopes, the named partner for arity-2 actions): learned primary effect (acquire, drop,
               set state), V1 carry guard, required V2 bits, setter bits it sets, and COUPLED side effects;
  state rows   for d = 0 scopes, transition exceptions keyed by focal state (`disc[0, c, v]`).
No push rule, grid shape, orientation count or symmetry group is written here.

Weighted A* (w = 1.25, budget 96 expansions, expanded in best-first batches of 24), f = g + w h with the
bypass-admissible relational heuristic (spec §3.1):
  d_bypass(x) = settled backward-sweep distance / v_max with closed openable barriers impassable (INF when the sweep is
                done and x unsettled; max(|x - g|_1, r_sweep) / v_max while the sweep runs), and for every closed
                barrier b with carry guard prototype p_k (keys K(p_k) at x_k):
  h_b(s) = (max(|x - x_b| - 1, 0) + 1 + |x_b - g|) / v_max + 1                                   (carrying p_k)
         = min_k [1(carry >= 0) + (max(|x - x_k| - 1, 0) + max(|x_k - x_b| - 2, 0) + 1 + |x_b - g|) / v_max + 2]
  (an open barrier contributes |x - x_b| + |x_b - g| over v_max), h_rel = min(d_bypass, min_b h_b).
The sweep is a bounded backward Dijkstra over focal positions, or, for d = 0 scopes with a state goal, over planner
states with CSR predecessor arrays, popping at most B_SWEEP = 16 per step.
"""

from __future__ import annotations

import numpy as np

from .override import M_BLOCK, M_LINEAR, M_OPSUB, M_SLIDE
from .state import D_MAX, NE_ACT, mix64_i, pack_pos

W_ASTAR = 1.25
BUDGET = 96
BATCH = 24
NODE_CAP = 1024
HT_CAP = 2048
B_SWEEP = 16
SW_CAP = 4096
P_NOVEL = 0.0
INF = 1e9
SLIDE_MAX = 32
MEMO_CAP = 1024  # expanded nodes memoized per planner context
MEMO_HT = 2048
CL_PASS, CL_BLOCK = 0, 1
EX_NONE, EX_GOAL, EX_EXPLORE = 0, 1, 2
CALLS = np.zeros(5, dtype=np.int64)  # A* calls, sweep steps, sweep starts, search workspaces allocated, h_rel calls
TRAP = np.zeros(1, dtype=np.int64)  # 1: any counted call raises (replacement-arm call trap)
XT_GOAL, XT_FREE, XT_ANY, XT_NOVEL, XT_IX = 0, 1, 2, 3, 4  # search target: goal / free pose with untried unknown
# actions / any pose with untried unknown actions / entering a never-seen prototype / an untried interaction context
GK_FOCAL_POS, GK_FOCAL_ATTR, GK_ENT, GK_EVENT = 0, 1, 4, 5
POS_NONE = 1 << 19  # coordinate of a carried entity (never collides)
EF_NONE, EF_ACQUIRE, EF_DROP, EF_SET = range(4)
PC = 64  # prototype index space of the planner (= state.PROTO_CAP)
VIRT_PASS = PC - 2  # an unseen state predicted passable (transferred set-state effect)
VIRT_GOAL = PC - 3  # an unseen state predicted to be the goal state (transferred set-state effect on the goal entity)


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
        self.known_obs = np.zeros((0, 1), dtype=bool)
        self.known_col = np.zeros((1, 1), dtype=bool)
        self.s_keys = np.zeros(0, dtype=np.int64)  # static entities (sorted packed positions)
        self.s_proto = np.zeros(0, dtype=np.int64)
        self.cls = np.zeros((PC, 2), dtype=np.int64)  # per (prototype, beyond_empty): CL_PASS / CL_BLOCK
        self.kfp = np.zeros((PC, 2, 2), dtype=np.int64)  # per (prototype, beyond_empty): (k_f, k_p)
        self.novel = np.zeros((PC, 2), dtype=bool)
        self.pass_any = np.zeros(PC, dtype=bool)  # passable in some context (position-level sweep, optimistic)
        self.surf = np.zeros((PC, 2), dtype=np.int64)
        self.loc = np.zeros((PC, 1), dtype=np.int64)
        self.locv = np.zeros((PC, 1), dtype=np.int64)
        self.disc = np.full((PC, 1, 1), -1, dtype=np.int64)
        self.exit_pos = np.zeros((PC, D_MAX), dtype=np.int64)
        self.has_exit = np.zeros(PC, dtype=bool)
        self.hazard = np.zeros(PC, dtype=bool)
        self.ex_in = np.zeros(0, dtype=np.int64)  # episode exact rows (packed in, out position)
        self.ex_out = np.zeros((0, D_MAX), dtype=np.int64)
        self.ne = 0  # active entities
        self.avoid = np.zeros(PC, dtype=bool)  # prototypes the focal must not enter (prompt distractors)
        self.avoid_j = np.zeros(NE_ACT, dtype=bool)  # active entities the focal must not enter
        # interactions per (raw action, partner prototype)
        self.ix_type = np.zeros((1, PC), dtype=np.int64)
        self.ix_new = np.zeros((1, PC), dtype=np.int64)
        self.ix_ok = np.ones((1, PC, PC + 1), dtype=bool)  # [a, partner proto, carried proto + 1 (0 = none)]
        self.ix_need = np.zeros((1, PC), dtype=np.int64)
        self.ix_set = np.zeros((1, PC), dtype=np.int64)
        self.locc = np.full(1, -1, dtype=np.int64)  # locus translation column of arity-1 interactions
        self.part = np.full(1, -1, dtype=np.int64)  # active index of the named partner of arity-2 actions
        self.forbid = np.zeros(1, dtype=bool)  # actions the trial controller forbids
        self.cp_a = np.zeros(0, dtype=np.int64)  # COUPLED rows: (action, partner proto, carried proto + 1, target, new)
        self.cp_k = np.zeros(0, dtype=np.int64)
        self.cp_kc = np.zeros(0, dtype=np.int64)
        self.cp_tgt = np.zeros(0, dtype=np.int64)
        self.cp_new = np.zeros(0, dtype=np.int64)
        self.goal_kind = -1
        self.goal_pos = np.zeros(D_MAX, dtype=np.int64)
        self.goal_states = np.zeros(1, dtype=bool)
        self.goal_j = -1  # entity goal: active index and goal prototypes
        self.goal_protos = np.zeros(PC, dtype=bool)
        self.ev_a = -1  # event goal: apply raw action ev_a to a partner of prototype ev_k (guard satisfied)
        self.ev_k = -1
        self.commit = np.zeros(0, dtype=bool)  # terminal raw actions: never a planner move
        self.rank_h = False  # d = 0 rank scope: planner states are ranks
        self.goal_ranks = np.zeros(0, dtype=np.int64)
        self.vmax = 1.0
        self.portal_u = np.zeros((0, D_MAX), dtype=np.int64)
        self.portal_v = np.zeros((0, D_MAX), dtype=np.int64)
        self.disp_set = np.zeros((0, D_MAX), dtype=np.int64)
        self.disp_rank = 0
        self.raw_state = np.zeros(1, dtype=np.int64)  # raw state slot of each planner state (-1 = unseen)
        self.att = np.zeros(0, dtype=np.int64)  # sorted keys of (pose, raw state, action) tried this episode
        self.ix_tried = np.zeros(0, dtype=np.int64)  # sorted keys of (raw action, partner proto, carried proto) tried
        self.ix_ok_base = np.ones((1, PC, PC + 1), dtype=bool)  # guards before this episode's vetoes
        self.ix_haz_keys = np.zeros(0, dtype=np.int64)
        self.ix_floor = False  # second exploration pass: releases onto empty floor (drop discovery)  # (action, partner, carried) keys of hazardous coupled effects
        self.ix_pref_k = -1
        self.ix_unmapped = np.zeros(0, dtype=bool)
        self.ix_sig = None
        self.ctx_id = 0
        self.ix_cand = np.zeros(1, dtype=bool)  # raw actions that may be interactions (identity kinematics)
        self.use_override = True
        self.use_ovr_sweep = True
        self.has_loc_ovr = False
        self.has_surf_ovr = False
        self.has_slide = False
        self.has_portal = False
        self.has_hazard = False
        # bypass-admissible heuristic: barriers (active index, guard carry prototypes), keys per barrier
        self.bar_j = np.zeros(0, dtype=np.int64)
        self.bar_closed = np.zeros(0, dtype=np.int64)  # prototype of the barrier's closed (blocking) state
        self.bar_key = np.zeros((0, PC + 1), dtype=bool)  # carried prototypes (+1) that satisfy the barrier's guard
        self.bar_free = np.zeros(0, dtype=bool)  # the opening needs no carried entity
        self.bar_front = np.zeros(0, dtype=bool)  # closed barriers bordering the focal's current barrier-free component
        self.acq_ok = np.zeros(PC, dtype=bool)
        self.h_bar = True
        # memo of expanded nodes for this context (open-addressed by node key)
        self.mc_ht = np.zeros(MEMO_HT, dtype=np.int64)
        self.mc_hi = np.full(MEMO_HT, -1, dtype=np.int64)
        self.mc_n = 0
        self.mc_rows: tuple = ()
        self.mc_uo = True
        self._prep: tuple = ()
        self._sgrid: tuple = ()
        self._hk_ek = np.zeros(16, dtype=np.uint64)
        self._hk_rows: list = [None] * 16
        self._hk_n = 0
        self.q_gen_key = 0  # K-Dyna: scope generation key of this context (topology, action binding, overrides)
        self.q_gen_ok = False


# ---------------------------------------------------------------------- open-addressed hashing
def ht_find_insert(tk: np.ndarray, ti: np.ndarray, keys: np.ndarray, new_idx: np.ndarray, insert: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized linear probing in a power-of-2 table (key 0 = empty).

    Returns (index stored for each key or -1, is_new[k] = this row inserted the key, slot of each key or -1). With
    insert, absent keys are inserted with new_idx (within-batch duplicates: exactly one row is new)."""
    n = keys.size
    out = np.full(n, -1, dtype=np.int64)
    is_new = np.zeros(n, dtype=bool)
    slots = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return out, is_new, slots
    mask = tk.size - 1
    slot = keys & mask
    cur = tk[slot]
    hit = cur == keys
    if not insert:
        if (hit | (cur == 0)).all():
            return np.where(hit, ti[slot], -1), is_new, np.where(hit, slot, -1)
    else:
        if hit.any():
            out[hit] = ti[slot[hit]]
            slots[hit] = slot[hit]
        if hit.all():
            return out, is_new, slots
        ie = (cur == 0).nonzero()[0]
        if ie.size:
            se = slot[ie]
            tk[se] = keys[ie]
            ti[se] = new_idx[ie]
            won = tk[se] == keys[ie]
            first = won & (ti[se] == new_idx[ie])
            is_new[ie[first]] = True
            out[ie[won]] = ti[se[won]]
            slots[ie[won]] = se[won]
            done0 = hit.copy()
            done0[ie[won]] = True
            if done0.all():
                return out, is_new, slots
            pending = ~done0
            slot[pending] = (slot[pending] + 1) & mask
        else:
            pending = ~hit
            slot[pending] = (slot[pending] + 1) & mask
    if not insert:
        pending = np.ones(n, dtype=bool)
    for _ in range(tk.size):
        idx = pending.nonzero()[0]
        if idx.size == 0:
            break
        sl = slot[idx]
        cur = tk[sl]
        hit = cur == keys[idx]
        out[idx[hit]] = ti[sl[hit]]
        slots[idx[hit]] = sl[hit]
        pending[idx[hit]] = False
        emp = cur == 0
        ie = idx[emp]
        if insert and ie.size:
            se = sl[emp]
            tk[se] = keys[ie]
            ti[se] = new_idx[ie]
            won = tk[se] == keys[ie]
            first = won & (ti[se] == new_idx[ie])
            is_new[ie[first]] = True
            out[ie[won]] = ti[se[won]]
            slots[ie[won]] = se[won]
            pending[ie[won]] = False
            lost = ie[~won]
            slot[lost] = (slot[lost] + 1) & mask
        elif ie.size:
            pending[ie] = False
        rest = idx[~hit & ~emp]
        slot[rest] = (slot[rest] + 1) & mask
    return out, is_new, slots


def ht_claim(tk: np.ndarray, ti: np.ndarray, keys: np.ndarray, base: int, cap: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Insert absent keys and give the newly inserted ones consecutive indices base, base + 1, ... (at most cap of
    them; the rest are removed again). Returns (index of every key or -1, is_new, number inserted)."""
    idx, is_new, sl = ht_find_insert(tk, ti, keys, -2 - np.arange(keys.size, dtype=np.int64), insert=True)
    nw = is_new.nonzero()[0]
    keep = nw[:max(int(cap), 0)]
    drop = nw[max(int(cap), 0):]
    ti[sl[keep]] = base + np.arange(keep.size, dtype=np.int64)
    if drop.size:
        tk[sl[drop]] = 0  # never leaves a hole on a probe chain: dropped keys were inserted last in their chains
        ti[sl[drop]] = -1
        is_new[drop] = False
    out = np.where(sl >= 0, ti[np.maximum(sl, 0)], -1)
    out = np.where(out <= -2, -1, out)
    return out, is_new, keep.size


def ht_lookup(tk: np.ndarray, ti: np.ndarray, keys: np.ndarray) -> np.ndarray:
    if keys.size == 0:
        return np.empty(0, dtype=np.int64)
    slot = keys & (tk.size - 1)
    cur = tk[slot]
    hit = cur == keys
    if (hit | (cur == 0)).all():
        return np.where(hit, ti[slot], -1)
    return ht_find_insert(tk, ti, keys, np.zeros(keys.size, dtype=np.int64), insert=False)[0]


# ---------------------------------------------------------------------- node keys
_NE_MUL = (mix64_i((np.arange(NE_ACT, dtype=np.int64) + 7) * 0x517CC1B727220A95) | 1).view(np.uint64)


def focal_key(pos: np.ndarray, v: np.ndarray, d: int) -> np.ndarray:
    return mix64_i(pack_pos(pos, d) * 64 + v + 1)


def ent_key(car: np.ndarray, es: np.ndarray, ep: np.ndarray, v2: np.ndarray, d: int, ne: int) -> np.ndarray:
    if d <= 2:
        ek = ((((car + 2) & 63) << 48) | ((v2 & 511) << 54)).view(np.uint64)
    else:
        ek = (mix64_i(car * 131 + 977) ^ mix64_i(v2 * 7919 + 31)).view(np.uint64)
    if ne:
        pk = pack_pos(ep[:, :ne], d).view(np.uint64)
        eh = (pk * np.uint64(64) + es[:, :ne].view(np.uint64) + np.uint64(1)) * _NE_MUL[:ne]
        ek = ek + eh.sum(axis=1)
    return ek


def fast_node_key(pos: np.ndarray, v: np.ndarray, ek: np.ndarray, d: int) -> np.ndarray:
    if d <= 2:
        acc = ((pack_pos(pos, d) | ((v & 63) << 42)) + 1).view(np.uint64) + ek
    else:
        acc = focal_key(pos, v, d).view(np.uint64) ^ ek
    k = mix64_i(acc.view(np.int64))
    return np.where(k == 0, 1, k)


def node_key(pos: np.ndarray, v: np.ndarray, car: np.ndarray, es: np.ndarray, ep: np.ndarray, v2: np.ndarray,
             d: int, ne: int) -> np.ndarray:
    return fast_node_key(pos, v, ent_key(np.asarray(car, dtype=np.int64), es, ep, np.asarray(v2, dtype=np.int64), d, ne), d)


def proto_at(ctx: Ctx, keys: np.ndarray) -> np.ndarray:
    if ctx.s_keys.size == 0:
        return np.zeros(keys.shape, dtype=np.int64)
    if ctx.d == 2:
        sg = ctx._sgrid
        if not sg:
            sx = (ctx.s_keys & 0x1FFFFF) - 0x100000
            sy = ((ctx.s_keys >> 21) & 0x1FFFFF) - 0x100000
            x0, y0 = int(sx.min()), int(sy.min())
            dx_s, dy_s = int(sx.max()) - x0 + 1, int(sy.max()) - y0 + 1
            if dx_s <= 128 and dy_s <= 128:
                grid = np.zeros((dx_s, dy_s), dtype=np.int64)
                grid[sx - x0, sy - y0] = ctx.s_proto
                sg = (x0, y0, dx_s, dy_s, grid)
            else:
                sg = (-1, 0, 0, 0, None)
            ctx._sgrid = sg
        if sg[4] is not None:
            kx = (keys & 0x1FFFFF) - (0x100000 + sg[0])
            ky = ((keys >> 21) & 0x1FFFFF) - (0x100000 + sg[1])
            ok = (kx >= 0) & (kx < sg[2]) & (ky >= 0) & (ky < sg[3])
            if ok.all():
                return sg[4][kx, ky]
            return np.where(ok, sg[4][np.clip(kx, 0, sg[2] - 1), np.clip(ky, 0, sg[3] - 1)], 0)
    i = np.minimum(np.searchsorted(ctx.s_keys, keys), ctx.s_keys.size - 1)
    return np.where(ctx.s_keys[i] == keys, ctx.s_proto[i], 0)


def l1(a: np.ndarray, b: np.ndarray, d: int) -> np.ndarray:
    if d == 2:
        return np.abs(a[..., 0] - b[..., 0]) + np.abs(a[..., 1] - b[..., 1])
    if d == 1:
        return np.abs(a[..., 0] - b[..., 0])
    return np.abs(a[..., :d] - b[..., :d]).sum(axis=-1)


def act_at(ep: np.ndarray, p: np.ndarray, ne: int, d: int = D_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Index of the active entity at position p for each row (and whether there is one)."""
    if ne == 0:
        z = np.zeros(p.shape[0], dtype=np.int64)
        return z, z.astype(bool)
    if d == 2:
        hit = (ep[:, :ne, 0] == p[:, None, 0]) & (ep[:, :ne, 1] == p[:, None, 1])
    elif d == 1:
        hit = ep[:, :ne, 0] == p[:, None, 0]
    else:
        hit = np.all(ep[:, :ne, :d] == p[:, None, :d], axis=2)
    any_h = hit.any(axis=1)
    if not any_h.any():
        return np.zeros(p.shape[0], dtype=np.int64), any_h
    return np.argmax(hit, axis=1), any_h


def _ctx_prep(ctx: Ctx) -> tuple:
    na = ctx.na
    if ctx._prep and int(ctx._prep[0]) == na and int(ctx._prep[1]) == ctx.ev_a:
        return ctx._prep
    cap_b = max(BATCH, ctx.nst, 1)
    a_full = np.tile(np.arange(na, dtype=np.int64), cap_b)
    src_full = np.repeat(np.arange(cap_b, dtype=np.int64), na)
    ix_mask = np.any(ctx.ix_type[:na] > 0, axis=1) | np.any(ctx.ix_set[:na] > 0, axis=1)
    if 0 <= ctx.ev_a < na:
        ix_mask[ctx.ev_a] = True
    if ctx.ix_cand.size == na:
        ix_mask &= ctx.ix_cand
    shaz = ctx.s_proto.size > 0 and bool(np.any(ctx.hazard[ctx.s_proto]))
    bar_all_free = bool(ctx.bar_free.all()) if ctx.bar_j.size else True
    js = np.arange(ctx.ne, dtype=np.int64)[None, :]
    nst = ctx.nst
    act_ok = ctx.act_c[:na] >= 0
    if ctx.commit.size:
        act_ok = act_ok & ~ctx.commit[:na]
    if ctx.forbid.size:
        act_ok = act_ok & ~ctx.forbid[:na]
    known_ok = ctx.known[:na, :nst] & act_ok[:, None]
    cc_a = np.minimum(np.maximum(ctx.act_c[:na], 0), ctx.ncols - 1)
    T_av = ctx.T[cc_a, :nst]
    Dw_av = ctx.Dw[cc_a, :nst]
    d = ctx.d
    mv_raw = (Dw_av[:, :, 0] != 0) | (Dw_av[:, :, 1] != 0) if d == 2 else (Dw_av[:, :, 0] != 0 if d == 1 else np.any(Dw_av[:, :, :d] != 0, axis=2))
    mv_av = known_ok & mv_raw
    ix_av = known_ok & ~mv_raw & ix_mask[:, None]
    loc_ok_a = ctx.locc[:na] >= 0 if ctx.locc.size >= na else np.zeros(na, dtype=bool)
    lc_a = np.minimum(np.maximum(ctx.locc[:na], 0), ctx.Dw.shape[0] - 1) if ctx.locc.size >= na else np.zeros(na, dtype=np.int64)
    Dw_loc = ctx.Dw[lc_a, :nst]
    has_drop = bool(np.any(ctx.ix_type[:na] == EF_DROP))
    ctx._prep = (na, ctx.ev_a, a_full, src_full, ix_mask, shaz, bar_all_free, 1.0 / ctx.vmax, js,
                 known_ok, T_av, Dw_av, mv_av, ix_av, loc_ok_a, Dw_loc, has_drop)
    return ctx._prep


# ---------------------------------------------------------------------- successors
def successors(ctx: Ctx, nd: tuple, use_override: bool, fast_astar: int = 0) -> tuple:
    """Expand B nodes by every raw action -> arrays over N = B * na rows (row = node * na + action).

    nd = (pos[B, D], v[B], car[B], es[B, NE], ep[B, NE, D], v2[B]). Returns
    (nd2, cost[N], valid[N], novel_entered[N], applied_partner_proto[N] (-1 none), applied_ok[N]); valid = known,
    non-terminal and not forbidden."""
    pos, v, car, es, ep, v2 = nd
    B, na, d, ne = pos.shape[0], ctx.na, ctx.d, ctx.ne
    n_tot = B * na
    (_, _, a_full, src_full, ix_mask, shaz, _, _, _,
     known_ok, T_av, Dw_av, mv_av, ix_av, loc_ok_a, Dw_loc, has_drop) = _ctx_prep(ctx)
    if n_tot <= a_full.size:
        a = a_full[:n_tot]
        src = src_full[:n_tot]
    else:
        a = np.tile(np.arange(na, dtype=np.int64), B)
        src = np.repeat(np.arange(B, dtype=np.int64), na)
    np_ = pos[src]
    v0 = v[src]
    c0 = car[src]
    s0 = None
    e0 = None
    w0 = v2[src]
    ent_chg = np.zeros(n_tot, dtype=bool)
    need_aux = fast_astar != 2
    if not (use_override and ctx.has_loc_ovr) and fast_astar:
        valid = known_ok[a, v0].copy() if (use_override and ctx.has_hazard) else known_ok[a, v0]
        nv = T_av[a, v0]
        dl = Dw_av[a, v0]
        moving = mv_av[a, v0]
        c = ctx.act_c[a] if (use_override and ctx.has_surf_ovr) else None
    else:
        c = ctx.act_c[a]
        vv = np.minimum(np.maximum(v0, 0), ctx.nst - 1)
        valid = (c >= 0) & (v0 >= 0) & ctx.known[a, vv]
        cc = np.minimum(np.maximum(c, 0), ctx.ncols - 1)
        if use_override and ctx.has_loc_ovr:
            lp = proto_at(ctx, pack_pos(np_, d)) if d > 0 else np.zeros(n_tot, dtype=np.int64)
            mode = ctx.loc[lp, cc]
            lv = ctx.locv[lp, cc]
            dm = ctx.disc[lp, cc, np.minimum(vv, ctx.disc.shape[2] - 1)]
            valid |= (c >= 0) & (v0 >= 0) & (dm >= 0)
            sub = mode == M_OPSUB
            cs = np.minimum(np.maximum(np.where(sub, lv, cc), 0), ctx.ncols - 1)
            valid &= ~sub | ctx.known_col[cs, vv]
            cc = cs
            alpha = np.where(mode == M_LINEAR, lv, 1)
            nv = np.where(dm >= 0, dm, ctx.T[cc, vv])
            dl = ctx.Dw[cc, vv] * alpha[:, None]
        else:
            nv = ctx.T[cc, vv]
            dl = ctx.Dw[cc, vv]
        if ctx.commit.size:
            valid &= ~ctx.commit[a]
        if ctx.forbid.size:
            valid &= ~ctx.forbid[a]
        moving = valid & ((dl[:, 0] != 0) | (dl[:, 1] != 0) if d == 2 else (dl[:, 0] != 0 if d == 1 else np.any(dl[:, :d] != 0, axis=1)))
    nov = np.zeros(n_tot, dtype=bool) if need_aux else None
    mr = moving.nonzero()[0] if d > 0 else np.empty(0, dtype=np.int64)
    if mr.size:
        sm = src[mr]
        p0m = pos[sm]
        dlm = dl[mr]
        tm = p0m + dlm
        tk = pack_pos(tm, d)
        sp = proto_at(ctx, tk)
        ep_m = ep[sm] if ne else ep[:0]
        jm, hm = act_at(ep_m, tm, ne, d)
        bi = np.ones(mr.size, dtype=np.int64)
        oc = (hm | (sp > 0)).nonzero()[0]
        bm = None
        any_hm = ne > 0 and hm.nonzero()[0].size > 0
        if oc.size:
            bm_oc = tm[oc] + dlm[oc]
            bk_oc = pack_pos(bm_oc, d)
            _, hmb = act_at(ep_m[oc] if ne else ep_m, bm_oc, ne, d)
            bi[oc] = ((proto_at(ctx, bk_oc) == 0) & ~hmb).astype(np.int64)
            if any_hm:
                bm = tm + dlm
        npm = p0m
        novm = np.zeros(mr.size, dtype=bool) if need_aux else None
        if any_hm:
            kj = es[sm, jm]
            kf = ctx.kfp[kj, bi, 0]
            kp = ctx.kfp[kj, bi, 1]
            avoid = ctx.avoid[kj] | ctx.avoid_j[jm]
            push = hm & (kf == 1) & (kp == 1) & ~avoid
            passm = hm & (kf == 1) & (kp == 0) & ~avoid
            rp_i = push.nonzero()[0]
            if rp_i.size:
                e0 = ep[src]
                rp = mr[rp_i]
                e0[rp, jm[rp_i]] = bm[rp_i]
                ent_chg[rp] = True
            npm = np.where((push | passm)[:, None], tm, npm)
            if need_aux:
                novm |= hm & (kf == 1) & ctx.novel[kj, bi]
        st = ~hm & (sp > 0)
        free = ~hm & (sp == 0)
        any_st = oc.size > 0 and st.nonzero()[0].size > 0
        if use_override and ctx.has_surf_ovr and any_st:
            smode = ctx.surf[sp, np.minimum(np.maximum(c[mr], 0), ctx.ncols - 1)]
            smode = np.where(smode == 0, ctx.surf[sp, ctx.ncols], smode)
            enter = (st & (smode != M_BLOCK) & ((ctx.cls[sp, bi] == CL_PASS) | (smode == M_SLIDE)) & ~ctx.avoid[sp]) | free
        else:
            smode = None
            enter = (st & (ctx.cls[sp, bi] == CL_PASS) & ~ctx.avoid[sp]) | free
        if need_aux and any_st:
            novm |= st & enter & ctx.novel[sp, bi]
        npm = np.where(enter[:, None], tm, npm)
        if use_override and ctx.has_slide and smode is not None:
            r = (enter & (smode == M_SLIDE)).nonzero()[0]
            if r.size:
                cur = tm[r].copy()
                dd = dlm[r]
                pi = sp[r]
                mm = e0[mr[r]] if e0 is not None else ep_m[r]
                for _ in range(SLIDE_MAX):
                    nxt = cur + dd
                    nk = pack_pos(nxt, d)
                    pn = proto_at(ctx, nk)
                    _, hmn = act_at(mm, nxt, ne, d)
                    blocked = hmn | ((pn > 0) & ~ctx.pass_any[pn] & ~ctx.hazard[pn])
                    on = (proto_at(ctx, pack_pos(cur, d)) == pi) & ~blocked
                    if not on.any():
                        break
                    cur = np.where(on[:, None], nxt, cur)
                npm[r] = cur
        if use_override and (ctx.has_portal or ctx.ex_in.size or ctx.has_hazard):
            jumped = False
            if ctx.has_portal or ctx.ex_in.size:
                land = pack_pos(npm, d)
                lpp = proto_at(ctx, land)
                if ctx.has_portal:
                    port = ctx.has_exit[lpp]
                    if port.any():
                        npm = np.where(port[:, None], ctx.exit_pos[lpp], npm)
                        jumped = True
                if ctx.ex_in.size:
                    ei = np.minimum(np.searchsorted(ctx.ex_in, land), ctx.ex_in.size - 1)
                    exh = ctx.ex_in[ei] == land
                    if exh.any():
                        npm = np.where(exh[:, None], ctx.ex_out[ei], npm)
                        jumped = True
            else:
                lpp = None
            if ctx.has_hazard:
                ehaz = ne > 0 and ctx.hazard[es[:, :ne]].nonzero()[0].size > 0
                if shaz or ehaz:
                    if lpp is None:
                        lpp = proto_at(ctx, pack_pos(npm, d)) if shaz else 0
                    haz = (ctx.hazard[proto_at(ctx, pack_pos(npm, d))] | ctx.hazard[lpp]) if (shaz and jumped) else (ctx.hazard[lpp] if shaz else np.zeros(mr.size, dtype=bool))
                    if ehaz:
                        jj, hh = act_at(e0[mr] if e0 is not None else ep_m, npm, ne, d)
                        haz |= hh & ctx.hazard[es[sm, jj]]
                    valid[mr] &= ~haz
        np_[mr] = npm
        if need_aux:
            nov[mr] = novm
    # interactions (non-moving actions applied to a partner)
    app_k = np.full(n_tot, -1, dtype=np.int64) if need_aux else None
    app_ok = np.zeros(n_tot, dtype=bool) if need_aux else None
    r = (ix_av[a, v0] if (fast_astar and not (use_override and ctx.has_loc_ovr)) else (~moving & valid & ix_mask[a])).nonzero()[0] if ne else np.empty(0, dtype=np.int64)
    if r.size:
        sr = src[r]
        ar = a[r]
        jp = ctx.part[ar].copy()
        has_p = jp >= 0
        if d > 0:
            loc_ok = loc_ok_a[ar]
            vr = v0[r] if fast_astar else np.minimum(np.maximum(v0[r], 0), ctx.nst - 1)
            lpos = pos[sr] + Dw_loc[ar, vr]
            jl, hl = act_at(e0[r] if e0 is not None else ep[sr], lpos, ne, d)
            use_l = ~has_p & loc_ok & hl
            jp = np.where(use_l, jl, jp)
            has_p = has_p | use_l
        else:
            lpos = pos[sr]
            loc_ok = np.zeros(r.size, dtype=bool)
            hl = np.zeros(r.size, dtype=bool)
        es_r = es[sr]
        ri = np.arange(r.size, dtype=np.int64)
        cr = c0[r]
        any_car = (cr >= 0).nonzero()[0].size > 0
        kcar = np.where(cr >= 0, es_r[ri, np.minimum(np.maximum(cr, 0), NE_ACT - 1)], -1) if any_car else np.full(r.size, -1, dtype=np.int64)
        # drop: the partner is the carried entity, the locus must be free
        if any_car and has_drop:
            drop_k = np.minimum(np.maximum(np.where(cr >= 0, kcar, 0), 0), PC - 1)
            is_drop = (cr >= 0) & (ctx.ix_type[ar, drop_k] == EF_DROP)
            if d > 0 and is_drop.nonzero()[0].size:
                free_loc = loc_ok & ~hl & (proto_at(ctx, pack_pos(lpos, d)) == 0)
                is_drop &= free_loc
            elif d > 0:
                is_drop[:] = False
            jp = np.where(is_drop & ~has_p, np.minimum(np.maximum(cr, 0), NE_ACT - 1), jp)
            has_p = has_p | is_drop
        jpc = np.minimum(np.maximum(jp, 0), NE_ACT - 1)
        kpart = np.where(has_p, es_r[ri, jpc], -1)
        kpc = np.minimum(np.maximum(kpart, 0), PC - 1)
        typ = np.where(has_p, ctx.ix_type[ar, kpc], EF_NONE)
        need = ctx.ix_need[ar, kpc]
        ok = has_p & ctx.ix_ok[ar, kpc, kcar + 1] & ((w0[r] & need) == need)
        if need_aux:
            app_k[r] = kpart
            app_ok[r] = ok
        # acquire
        acq_i = (ok & (typ == EF_ACQUIRE) & (c0[r] < 0) & (jp != c0[r])).nonzero()[0]
        if acq_i.size:
            if e0 is None:
                e0 = ep[src]
            rr = r[acq_i]
            e0[rr, jpc[acq_i]] = POS_NONE
            c0[rr] = jpc[acq_i]
            ent_chg[rr] = True
        # drop
        drp_i = (ok & (typ == EF_DROP) & (c0[r] >= 0) & (jp == c0[r])).nonzero()[0]
        if drp_i.size:
            rd = r[drp_i]
            if d > 0:
                if e0 is None:
                    e0 = ep[src]
                e0[rd, jpc[drp_i]] = lpos[drp_i]
            c0[rd] = -1
            ent_chg[rd] = True
        # set state
        sset_i = (ok & (typ == EF_SET)).nonzero()[0]
        if sset_i.size:
            s0 = es[src]
            rs = r[sset_i]
            s0[rs, jpc[sset_i]] = ctx.ix_new[ar[sset_i], kpc[sset_i]]
            ent_chg[rs] = True
        # v2 bits set by executing a setter context (whatever its observable effect)
        wn = np.where(has_p, w0[r] | ctx.ix_set[ar, kpc], w0[r])
        wc_i = (wn != w0[r]).nonzero()[0]
        if wc_i.size:
            w0[r] = wn
            ent_chg[r[wc_i]] = True
        # coupled side effects
        if use_override and ctx.cp_a.size:
            for q in range(ctx.cp_a.size):
                mi = (ok & (ar == ctx.cp_a[q]) & (kpart == ctx.cp_k[q]) & (kcar + 1 == ctx.cp_kc[q])).nonzero()[0]
                if mi.size == 0:
                    continue
                if s0 is None:
                    s0 = es[src]
                rm = r[mi]
                hit = s0[rm, :ne] == ctx.cp_tgt[q]
                s0[rm, :ne] = np.where(hit, ctx.cp_new[q], s0[rm, :ne])
                ent_chg[rm] = True
    if fast_astar == 2:
        return (np_, nv, c0, s0, e0, w0), None, valid, None, None, None, ent_chg
    cost = np.ones(n_tot) if P_NOVEL == 0.0 else (1.0 + P_NOVEL * nov)
    if fast_astar:
        return (np_, nv, c0, s0, e0, w0), cost, valid, nov, app_k, app_ok, ent_chg
    if s0 is None:
        s0 = es[src]
    if e0 is None:
        e0 = ep[src]
    return (np_, nv, c0, s0, e0, w0), cost, valid, nov, app_k, app_ok


def _grow(a: np.ndarray, cap: int, n: int) -> np.ndarray:
    out = np.zeros((cap,) + a.shape[1:], dtype=a.dtype)
    out[:n] = a[:n]
    return out


def expand(ctx: Ctx, keys: np.ndarray, nd: tuple, use_override: bool) -> tuple:
    """`successors` with a per-context memo keyed by node key (open-addressed; rows node-major, action-minor)."""
    na = ctx.na
    if use_override != ctx.mc_uo or ctx.mc_n > MEMO_CAP or not ctx.mc_rows:
        ctx.mc_ht[:] = 0
        ctx.mc_hi[:] = -1
        ctx.mc_n = 0
        ctx.mc_uo = use_override
        cap = 128
        ctx.mc_rows = (np.empty((cap, na, D_MAX), dtype=np.int64), np.empty((cap, na), dtype=np.int64),
                       np.empty((cap, na), dtype=np.int64), np.empty((cap, na, NE_ACT), dtype=np.int64),
                       np.empty((cap, na, NE_ACT, D_MAX), dtype=np.int64), np.empty((cap, na), dtype=np.int64),
                       np.empty((cap, na)), np.empty((cap, na), dtype=bool), np.empty((cap, na), dtype=bool),
                       np.empty((cap, na), dtype=np.int64), np.empty((cap, na), dtype=bool),
                       np.empty((cap, na), dtype=bool))
    hit_i = ht_find_insert(ctx.mc_ht, ctx.mc_hi, keys, np.zeros(keys.size, dtype=np.int64), insert=False)[0]
    miss = np.flatnonzero(hit_i < 0)
    if miss.size:
        n0 = ctx.mc_n
        idx, is_new, m = ht_claim(ctx.mc_ht, ctx.mc_hi, keys[miss], n0, MEMO_HT)
        um = miss[is_new]
        sub = nd if (miss.size == keys.size and m == keys.size) else tuple(x[um] for x in nd)
        nd2, cost, valid, nov, ak, aok = successors(ctx, sub, use_override)
        d, ne = ctx.d, ctx.ne
        chg = ((nd2[1].reshape(m, na) != sub[1][:, None])
               | np.any(nd2[0].reshape(m, na, D_MAX)[:, :, :d] != sub[0][:, None, :d], axis=2)
               | (nd2[2].reshape(m, na) != sub[2][:, None])
               | (nd2[5].reshape(m, na) != sub[5][:, None]))
        if ne:
            chg |= (np.any(nd2[3].reshape(m, na, NE_ACT)[:, :, :ne] != sub[3][:, None, :ne], axis=2)
                    | np.any(nd2[4].reshape(m, na, NE_ACT, D_MAX)[:, :, :ne, :d] != sub[4][:, None, :ne, :d], axis=(2, 3)))
        rows = ctx.mc_rows
        if n0 + m > rows[0].shape[0]:
            cap = max(2 * rows[0].shape[0], n0 + m)
            rows = tuple(_grow(x, cap, n0) for x in rows)
        vals = (nd2[0].reshape(m, na, D_MAX), nd2[1].reshape(m, na), nd2[2].reshape(m, na),
                nd2[3].reshape(m, na, NE_ACT), nd2[4].reshape(m, na, NE_ACT, D_MAX), nd2[5].reshape(m, na),
                cost.reshape(m, na), valid.reshape(m, na), nov.reshape(m, na), ak.reshape(m, na), aok.reshape(m, na),
                chg)
        tgt = idx[is_new]
        for x, y in zip(rows, vals):
            x[tgt] = y
        ctx.mc_rows = rows
        ctx.mc_n = n0 + m
        if miss.size == keys.size and m == keys.size:
            return nd2, cost, valid, nov, ak, aok, chg.reshape(-1)
        hit_i = ht_find_insert(ctx.mc_ht, ctx.mc_hi, keys, np.zeros(keys.size, dtype=np.int64), insert=False)[0]
    R = ctx.mc_rows
    out = tuple(x[hit_i] for x in R)
    nd2 = (out[0].reshape(-1, D_MAX), out[1].reshape(-1), out[2].reshape(-1), out[3].reshape(-1, NE_ACT),
           out[4].reshape(-1, NE_ACT, D_MAX), out[5].reshape(-1))
    return nd2, out[6].reshape(-1), out[7].reshape(-1), out[8].reshape(-1), out[9].reshape(-1), out[10].reshape(-1), out[11].reshape(-1)


def is_goal(ctx: Ctx, nd: tuple) -> np.ndarray:
    pos, v, car, es = nd[0], nd[1], nd[2], nd[3]
    if ctx.goal_kind == GK_FOCAL_POS:
        if ctx.d == 2:
            return (pos[:, 0] == ctx.goal_pos[0]) & (pos[:, 1] == ctx.goal_pos[1])
        return np.all(pos[:, : ctx.d] == ctx.goal_pos[None, : ctx.d], axis=1)
    if ctx.goal_kind == GK_FOCAL_ATTR:
        return ctx.goal_states[np.minimum(np.maximum(v, 0), ctx.goal_states.size - 1)] & (v >= 0)
    if ctx.goal_kind == GK_ENT and 0 <= ctx.goal_j < NE_ACT:
        return ctx.goal_protos[np.minimum(np.maximum(es[:, ctx.goal_j], 0), PC - 1)]
    return np.zeros(pos.shape[0], dtype=bool)


def h_base(ctx: Ctx, pos: np.ndarray, use_portal: bool, v: np.ndarray | None = None) -> np.ndarray:
    if ctx.d == 0 and ctx.rank_h and v is not None and ctx.goal_ranks.size:
        r = np.asarray(v, dtype=np.int64)
        h = np.abs(r[:, None] - ctx.goal_ranks[None, :]).min(axis=1).astype(np.float64) / ctx.vmax
        return np.where(r >= 0, h, 0.0)
    if ctx.goal_kind != GK_FOCAL_POS or ctx.d == 0:
        return np.zeros(pos.shape[0])
    d = ctx.d
    h = l1(pos, ctx.goal_pos[None, :], d).astype(np.float64)
    if use_portal and ctx.portal_u.shape[0]:
        du = l1(pos[:, None, :], ctx.portal_u[None, :, :], d)
        dv = l1(ctx.portal_v, ctx.goal_pos[None, :], d)
        h = np.minimum(h, (du + 1 + dv[None, :]).min(axis=1))
    return h / ctx.vmax


def _prep_hroot(ctx: Ctx, ek0: np.uint64, car0: int, es0: np.ndarray, ep0: np.ndarray) -> tuple:
    n_hk = ctx._hk_n
    if n_hk:
        hit = (ctx._hk_ek[:n_hk] == ek0).nonzero()[0]
        if hit.size:
            return ctx._hk_rows[int(hit[0])]
    bj = ctx.bar_j
    d, ne = ctx.d, ctx.ne
    inv_vmax = 1.0 / ctx.vmax
    xb0 = ep0[bj]
    dbg0 = l1(xb0, ctx.goal_pos[None, :], d)
    esb0 = es0[bj]
    closed0 = esb0 == ctx.bar_closed
    q_act = (ctx.bar_front if (ctx.bar_front.size == bj.size and not ctx.bar_front.all() and bool(np.all(closed0[ctx.bar_front])))
             else np.ones(bj.size, dtype=bool))
    pass0 = ctx.pass_any[np.minimum(np.maximum(esb0, 0), PC - 1)]
    kc0 = (int(es0[car0]) if car0 >= 0 else -1) + 1
    have0 = ctx.bar_key[:, kc0]
    open_q = (q_act & ~closed0 & pass0).nonzero()[0]
    dir_q = (q_act & closed0 & (ctx.bar_free | have0)).nonzero()[0]
    fet_q = (q_act & closed0 & ~ctx.bar_free & ~have0).nonzero()[0]
    xb_open = xb0[open_q]
    dbg_open = dbg0[open_q] * inv_vmax
    xb_dir = xb0[dir_q]
    dbg_dir = (1.0 + dbg0[dir_q]) * inv_vmax + 1.0
    ep_km = np.empty((0, D_MAX), dtype=np.int64)
    tail_km = np.empty(0)
    if ne > 0 and fet_q.size > 0:
        kps0 = np.minimum(np.maximum(es0[:ne], 0), PC - 1)
        not_car0 = (np.arange(ne) != car0) & (ep0[:ne, 0] != POS_NONE)
        usable0 = ctx.bar_key[fet_q][:, kps0 + 1] & (ctx.acq_ok[kps0] & not_car0)[None, :]
        dkb0 = np.maximum(l1(ep0[:ne][None, :, :], xb0[fet_q][:, None, :], d) - 2, 0)
        car_c0 = float(car0 >= 0) + 2.0
        tail_qm = np.where(usable0, car_c0 + (dkb0 + 1 + dbg0[fet_q, None]) * inv_vmax, INF)
        tail_m = tail_qm.min(axis=0)
        km = (tail_m < INF / 2).nonzero()[0]
        ep_km = ep0[km]
        tail_km = tail_m[km]
    hr = (ek0, inv_vmax, ep_km, tail_km, xb_dir, dbg_dir, xb_open, dbg_open)
    if n_hk < ctx._hk_ek.size:
        ctx._hk_ek[n_hk] = ek0
        ctx._hk_rows[n_hk] = hr
        ctx._hk_n = n_hk + 1
    return hr


def _eval_hroot(hr: tuple, x: np.ndarray, hb: np.ndarray, d: int) -> np.ndarray:
    _, inv_vmax, ep_km, tail_km, xb_dir, dbg_dir, xb_open, dbg_open = hr
    out = hb
    if tail_km.size == 1:
        out = np.minimum(out, np.maximum(l1(x, ep_km, d) - 1, 0) * inv_vmax + tail_km[0])
    elif tail_km.size > 1:
        out = np.minimum(out, (np.maximum(l1(x[:, None, :], ep_km[None, :, :], d) - 1, 0) * inv_vmax + tail_km[None, :]).min(axis=1))
    if dbg_dir.size == 1:
        out = np.minimum(out, np.maximum(l1(x, xb_dir, d) - 1, 0) * inv_vmax + dbg_dir[0])
    elif dbg_dir.size > 1:
        out = np.minimum(out, (np.maximum(l1(x[:, None, :], xb_dir[None, :, :], d) - 1, 0) * inv_vmax + dbg_dir[None, :]).min(axis=1))
    if dbg_open.size == 1:
        out = np.minimum(out, l1(x, xb_open, d) * inv_vmax + dbg_open[0])
    elif dbg_open.size > 1:
        out = np.minimum(out, (l1(x[:, None, :], xb_open[None, :, :], d) * inv_vmax + dbg_open[None, :]).min(axis=1))
    return out


def h_rel(ctx: Ctx, sw: "Sweep", nd: tuple, use_portal: bool, ek: np.ndarray | None = None) -> np.ndarray:
    """Bypass-admissible relational heuristic of every node (spec §3.1)."""
    CALLS[4] += 1
    if int(TRAP[0]):
        raise RuntimeError("h_rel called while call trap is armed")
    pos, v, car, es, ep = nd[0], nd[1], nd[2], nd[3], nd[4]
    if ctx.goal_kind == GK_ENT:
        return (~is_goal(ctx, nd)).astype(np.float64)
    hb = sw.value(ctx, pos, use_portal, v)
    if ctx.goal_kind != GK_FOCAL_POS or ctx.d == 0 or not ctx.h_bar or ctx.bar_j.size == 0:
        return hb
    if ek is not None and ek.size > 0:
        ek0 = ek[0]
        if (ek == ek0).all():
            hr = _prep_hroot(ctx, ek0, int(car[0]), es[0], ep[0])
            return _eval_hroot(hr, pos, hb, ctx.d)
        out = np.empty(pos.shape[0])
        done_m = np.zeros(pos.shape[0], dtype=bool)
        for idx0 in range(pos.shape[0]):
            if done_m[idx0]:
                continue
            eku = ek[idx0]
            grp = (ek == eku).nonzero()[0]
            done_m[grp] = True
            hr = _prep_hroot(ctx, eku, int(car[idx0]), es[idx0], ep[idx0])
            out[grp] = _eval_hroot(hr, pos[grp], hb[grp], ctx.d)
        return out
    _, _, _, _, _, _, bar_all_free, inv_vmax, js, _, _, _, _, _, _, _, _ = _ctx_prep(ctx)
    d, ne = ctx.d, ctx.ne
    g = ctx.goal_pos
    x = pos
    best = hb
    n = pos.shape[0]
    rows = np.arange(n)
    kc = np.where(car >= 0, es[rows, np.minimum(np.maximum(car, 0), NE_ACT - 1)], -1) + 1
    car_cost = (car >= 0).astype(np.float64) + 2.0
    bj = ctx.bar_j
    xb = ep[:, bj]
    dxb = l1(x[:, None, :], xb, d)
    dbg = l1(xb, g[None, None, :], d)
    esb = es[:, bj]
    closed = esb == ctx.bar_closed[None, :]
    open_h = (dxb + dbg) * inv_vmax
    after_h = np.where(ctx.pass_any[np.minimum(np.maximum(esb, 0), PC - 1)], open_h, INF)
    through = (np.maximum(dxb - 1, 0) + 1 + dbg) * inv_vmax + 1.0
    have = ctx.bar_key[:, kc].T
    hk = np.full((n, bj.size), INF)
    if ne and not bar_all_free:
        kps = np.minimum(np.maximum(es[:, :ne], 0), PC - 1)
        ep_act = ep[:, :ne]
        not_car = (car[:, None] != js) & (ep[:, :ne, 0] != POS_NONE)
        usable = ctx.bar_key[:, kps + 1].transpose(1, 0, 2) & (ctx.acq_ok[kps] & not_car)[:, None, :]
        if usable.any():
            dxk = np.maximum(l1(x[:, None, :], ep_act, d) - 1, 0)
            dkb = np.maximum(l1(ep_act[:, None, :, :], xb[:, :, None, :], d) - 2, 0)
            costs = car_cost[:, None, None] + (dxk[:, None, :] + dkb + 1 + dbg[:, :, None]) * inv_vmax
            hk = np.where(usable, costs, INF).min(axis=2)
    hq = np.where(ctx.bar_free[None, :], np.where(closed, through, after_h),
                  np.where(closed, np.where(have, through, hk), after_h))
    if ctx.bar_front.size == bj.size and not ctx.bar_front.all():
        f_closed = np.all(closed[:, ctx.bar_front], axis=1)
        return np.minimum(best, np.where(f_closed, hq[:, ctx.bar_front].min(axis=1), hq.min(axis=1)))
    return np.minimum(best, hq.min(axis=1))


# ---------------------------------------------------------------------- bounded backward sweep
class Sweep:
    """Backward Dijkstra over focal positions (or planner states, CSR) with at most B_SWEEP pops per step."""

    def __init__(self) -> None:
        self.key = np.zeros(SW_CAP, dtype=np.int64)
        self.pos = np.zeros((SW_CAP, D_MAX), dtype=np.int64)
        self.dist = np.full(SW_CAP, INF)
        self.state = np.zeros(SW_CAP, dtype=np.int64)  # 0 empty, 1 open, 2 settled
        self.ht = np.zeros(2 * SW_CAP, dtype=np.int64)
        self.hi = np.full(2 * SW_CAP, -1, dtype=np.int64)
        self.n = 0
        self.radius = 0.0
        self.active = False
        self.done = False
        self.nl_src = np.zeros((0, D_MAX), dtype=np.int64)
        self.nl_dst = np.zeros(0, dtype=np.int64)
        self.lb_key = np.zeros(0, dtype=np.int64)  # sorted keys / distances of a previous sweep kept as lower bounds
        self.lb_dist = np.zeros(0)
        self.discrete = False
        self.pred_indptr = np.zeros(1, dtype=np.int64)
        self.pred_indices = np.zeros(0, dtype=np.int64)
        self.block_keys = np.zeros(0, dtype=np.int64)  # sorted packed positions treated as walls (closed barriers)
        self._op = np.zeros(0, dtype=np.int64)
        self.has_set = False
        self.min_p = np.zeros(D_MAX, dtype=np.int64)
        self.max_p = np.zeros(D_MAX, dtype=np.int64)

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
        self.ht[:] = 0
        self.hi[:] = -1
        self.n = 0
        self.radius = 0.0
        self.active = False
        self.done = False
        self._op = np.zeros(0, dtype=np.int64)
        self.has_set = False
        self.min_p = np.zeros(D_MAX, dtype=np.int64)
        self.max_p = np.zeros(D_MAX, dtype=np.int64)

    @staticmethod
    def _hk(k: np.ndarray) -> np.ndarray:
        h = mix64_i(np.asarray(k, dtype=np.int64) + 3)
        return np.where(h == 0, 1, h)

    def find(self, keys: np.ndarray) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.int64)
        if self.n == 0:
            return np.full(keys.shape, -1, dtype=np.int64)
        return ht_lookup(self.ht, self.hi, self._hk(keys.reshape(-1))).reshape(keys.shape)

    def _add(self, keys: np.ndarray, pos: np.ndarray, dist: np.ndarray) -> None:
        """Relax a batch: unseen keys become open nodes, open nodes keep the smaller distance."""
        if keys.size == 0:
            return
        o = np.lexsort((dist, keys))
        keys, pos, dist = keys[o], pos[o], dist[o]
        first = np.concatenate([[True], keys[1:] != keys[:-1]])
        keys, pos, dist = keys[first], pos[first], dist[first]
        idx, is_new, m = ht_claim(self.ht, self.hi, self._hk(keys), self.n, SW_CAP - self.n)
        nw = np.flatnonzero(is_new)
        if m:
            ii = idx[nw]
            self.key[ii] = keys[nw]
            self.pos[ii] = pos[nw]
            self.dist[ii] = dist[nw]
            self.state[ii] = 1
            self.n += m
        old = np.flatnonzero(~is_new & (idx >= 0))
        if old.size:
            j = idx[old]
            upd = (self.state[j] == 1) & (dist[old] < self.dist[j])
            self.dist[j[upd]] = dist[old][upd]

    def start(self, ctx: Ctx, block_keys: np.ndarray | None = None) -> None:
        """Seed from the goal and precompute non-local edges (slides, portals) of the current model."""
        CALLS[2] += 1
        if TRAP[0]:
            raise RuntimeError("sweep start called in a replacement arm")
        self.reset()
        self.discrete = False
        self.block_keys = np.sort(block_keys) if block_keys is not None else np.zeros(0, dtype=np.int64)
        if ctx.d == 0 and ctx.goal_kind == GK_FOCAL_ATTR and ctx.goal_states.any():
            self._start_discrete(ctx)
            return
        if ctx.goal_kind != GK_FOCAL_POS or ctx.d == 0 or ctx.disp_set.shape[0] == 0:
            return
        self.active = True
        self._add(pack_pos(ctx.goal_pos[None, :], ctx.d), ctx.goal_pos[None, :].copy(), np.zeros(1))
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
        """d = 0: backward Dijkstra over planner states; CSR predecessor arrays from every known transition."""
        nst = ctx.nst
        vs = np.arange(nst)
        z = np.zeros((nst, D_MAX), dtype=np.int64)
        nd = (z, vs, np.full(nst, -1, dtype=np.int64), np.zeros((nst, NE_ACT), dtype=np.int64),
              np.full((nst, NE_ACT, D_MAX), POS_NONE, dtype=np.int64), np.zeros(nst, dtype=np.int64))
        nd2, _, valid, _, _, _ = successors(ctx, nd, ctx.use_ovr_sweep)
        nv = nd2[1]
        src = np.repeat(vs, ctx.na)
        m = valid & (nv != src) & (nv >= 0) & (nv < nst)
        dst, sr = nv[m], src[m]
        o = np.lexsort((sr, dst))
        dst, sr = dst[o], sr[o]
        keep = np.concatenate([[True], (dst[1:] != dst[:-1]) | (sr[1:] != sr[:-1])]) if dst.size else np.zeros(0, dtype=bool)
        dst, sr = dst[keep], sr[keep]
        self.pred_indptr = np.zeros(nst + 1, dtype=np.int64)
        np.add.at(self.pred_indptr, dst + 1, 1)
        self.pred_indptr = np.cumsum(self.pred_indptr)
        self.pred_indices = sr
        self.discrete = True
        self.active = True
        g = np.flatnonzero(ctx.goal_states[:nst])
        self._add(g.astype(np.int64), np.zeros((g.size, D_MAX), dtype=np.int64), np.zeros(g.size))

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
        q = self.key[sel]
        starts, ends = self.pred_indptr[q], self.pred_indptr[q + 1]
        cnt = ends - starts
        if cnt.sum():
            rep = np.repeat(np.arange(sel.size), cnt)
            off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            preds = self.pred_indices[np.repeat(starts, cnt) + off]
            nd = self.dist[sel][rep] + 1.0
            self._add(preds.astype(np.int64), np.zeros((preds.size, D_MAX), dtype=np.int64), nd)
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
        """Pop up to `budget` open positions in distance order, relaxing predecessors after each batch. Returns pops."""
        CALLS[1] += 1
        if TRAP[0]:
            raise RuntimeError("sweep step called in a replacement arm")
        pops = 0
        while pops < budget:
            k = self._pop_batch(ctx, int(budget) - pops)
            if k == 0:
                break
            pops += k
        return pops

    def _blocked(self, keys: np.ndarray) -> np.ndarray:
        if self.block_keys.size == 0:
            return np.zeros(keys.shape, dtype=bool)
        i = np.minimum(np.searchsorted(self.block_keys, keys), self.block_keys.size - 1)
        return self.block_keys[i] == keys

    def _pop_batch(self, ctx: Ctx, budget: int) -> int:
        if not self.active or self.done or budget <= 0:
            return 0
        if self.discrete:
            return self._pop_discrete(budget)
        op = np.flatnonzero(self.state[: self.n] == 1)
        if op.size == 0:
            self.done = True
            self.radius = INF
            return 0
        op = op[self.dist[op] <= float(self.dist[op].min()) + 1e-9]
        k = min(int(budget), op.size)
        sel = op[np.argsort(self.dist[op], kind="stable")[:k]]
        self.state[sel] = 2
        d = ctx.d
        q = self.pos[sel]
        smin = q.min(axis=0)
        smax = q.max(axis=0)
        if not self.has_set:
            self.min_p = smin.copy()
            self.max_p = smax.copy()
            self.has_set = True
        else:
            self.min_p = np.minimum(self.min_p, smin)
            self.max_p = np.maximum(self.max_p, smax)
        qd = self.dist[sel]
        qp = proto_at(ctx, self.key[sel])
        plain = (~ctx.hazard[qp] & ~ctx.has_exit[qp] & (ctx.surf[qp, ctx.ncols] != M_SLIDE)
                 & ~((qp > 0) & ~ctx.pass_any[qp]) & ~self._blocked(self.key[sel]))
        cost_in = 1.0 + P_NOVEL * ((qp > 0) & ctx.novel[qp].any(axis=1))
        ps, ds = [], []
        for dl in ctx.disp_set:
            p = q - dl[None, :]
            ok = plain & standable(ctx, p) & ~self._blocked(pack_pos(p, d))
            ps.append(p[ok])
            ds.append((qd + cost_in)[ok])
        if self.nl_dst.size:
            for i in range(sel.size):
                hit = np.flatnonzero(self.nl_dst == self.key[sel[i]])
                if hit.size:
                    ps.append(self.nl_src[hit])
                    ds.append(np.full(hit.size, qd[i] + 1.0))
        P = np.concatenate(ps)
        self._add(pack_pos(P, d), P, np.concatenate(ds))
        rest = (self.state[: self.n] == 1).nonzero()[0]
        self._op = rest
        self.radius = float(self.dist[rest].min()) if rest.size else INF
        if rest.size == 0:
            self.done = True
        return k

    def value(self, ctx: Ctx, pos: np.ndarray, use_portal: bool, v: np.ndarray | None = None) -> np.ndarray:
        if not self.active:
            return h_base(ctx, pos, use_portal, v)
        if self.discrete:
            hb = h_base(ctx, pos, use_portal, v)
            idx = self.find(np.asarray(v, dtype=np.int64))
            settled = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
            bound = np.where(self.done, INF, np.maximum(hb, self.radius))
            return np.where(settled, self.dist[np.maximum(idx, 0)], bound)
        d = ctx.d
        if self.done and not self.lb_key.size:
            if not self.has_set:
                return np.full(pos.shape[0], INF)
            if d == 2:
                ib = ((pos[:, 0] >= self.min_p[0]) & (pos[:, 0] <= self.max_p[0])
                      & (pos[:, 1] >= self.min_p[1]) & (pos[:, 1] <= self.max_p[1])).nonzero()[0]
                if ib.size == 0:
                    return np.full(pos.shape[0], INF)
                if ib.size < pos.shape[0]:
                    out = np.full(pos.shape[0], INF)
                    idx = self.find(pack_pos(pos[ib], d))
                    st = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
                    out[ib[st]] = self.dist[idx[st]] / ctx.vmax
                    return out
            idx = self.find(pack_pos(pos, d))
            settled = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
            return np.where(settled, self.dist[np.maximum(idx, 0)] / ctx.vmax, INF)
        hb = h_base(ctx, pos, use_portal, v)
        pk = pack_pos(pos, d)
        idx = self.find(pk)
        settled = (idx >= 0) & (self.state[np.maximum(idx, 0)] == 2)
        bound = np.where(self.done, INF, np.maximum(hb, self.radius / ctx.vmax))
        if not self.done and not self.nl_dst.size and not ctx.has_slide and not ctx.has_portal and not ctx.ex_in.size:
            op = self._op if self._op.size else (self.state[: self.n] == 1).nonzero()[0]
            if op.size:
                fb = (l1(pos[:, None, :], self.pos[op][None, :, :], d) + self.dist[op][None, :]).min(axis=1) / ctx.vmax
                bound = np.maximum(bound, fb)
        if self.lb_key.size:
            j = np.minimum(np.searchsorted(self.lb_key, pk), self.lb_key.size - 1)
            bound = np.where(self.lb_key[j] == pk, np.maximum(bound, self.lb_dist[j] / ctx.vmax), bound)
        return np.where(settled, self.dist[np.maximum(idx, 0)] / ctx.vmax, bound)


def free_pose(ctx: Ctx, p: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """No entity on the position or on any unit neighbour (where probes give clean observations)."""
    d = ctx.d
    if d == 0:
        return np.ones(p.shape[0], dtype=bool)
    ok = proto_at(ctx, pack_pos(p, d)) == 0
    ok &= ~act_at(ep, p, ctx.ne)[1]
    step = 1
    if ctx.Dw.size:
        md = float(np.abs(ctx.Dw[:, :, :d]).max())
        if md > 1.5:
            step = int(round(md))
    for i in range(d):
        for sgn in (1, -1):
            q = p.copy()
            q[:, i] += sgn * step
            ok &= (proto_at(ctx, pack_pos(q, d)) == 0) & ~act_at(ep, q, ctx.ne)[1]
    return ok


def attempt_key(pose_key: np.ndarray, raw_state: np.ndarray, a: np.ndarray) -> np.ndarray:
    return mix64_i((np.asarray(pose_key) + 1) * 1031 + (np.asarray(raw_state) + 2) * 17 + np.asarray(a))


def ix_key(a: np.ndarray, k: np.ndarray, kc: np.ndarray, c: np.ndarray | int = -1) -> np.ndarray:
    """Key of an interaction attempt (raw action, partner prototype, carried prototype + 1); while an arity-1 action's
    locus is unknown the candidate locus column c is part of the key (a failure with the partner behind the focal
    does not mark the facing attempt as tried)."""
    return mix64_i(((np.asarray(a) + 3) * 8191 + (np.asarray(k) + 2) * 127 + np.asarray(kc) + 1) * 67 + np.asarray(c) + 1)


def _in_sorted(keys: np.ndarray, sorted_arr: np.ndarray) -> np.ndarray:
    if sorted_arr.size == 0 or keys.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    idx = np.minimum(np.searchsorted(sorted_arr, keys), sorted_arr.size - 1)
    return sorted_arr[idx] == keys


def unattempted(ctx: Ctx, p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Does state v at position p still have an unknown action not tried there in this episode?"""
    vv = np.clip(v, 0, ctx.nst - 1)
    unk = ~ctx.known_obs[:, vv].T  # [N, na] (observed knowledge, not the in-place planning hypothesis)
    pk = pack_pos(p, ctx.d)
    rs = ctx.raw_state[vv]
    keys = attempt_key(pk[:, None], rs[:, None], np.arange(ctx.na)[None, :])
    tried = _in_sorted(keys, ctx.att)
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
    """Node table for one weighted A* call (fixed-capacity arrays + open-addressed key table)."""

    def __init__(self) -> None:
        CALLS[3] += 1
        if TRAP[0]:
            raise RuntimeError("search workspace called in a replacement arm")
        self.key = np.zeros(NODE_CAP, dtype=np.int64)
        self.g = np.zeros(NODE_CAP)
        self.f = np.zeros(NODE_CAP)
        self.h = np.zeros(NODE_CAP)
        self.par = np.full(NODE_CAP, -1, dtype=np.int64)
        self.act = np.full(NODE_CAP, -1, dtype=np.int64)
        self.pos = np.zeros((NODE_CAP, D_MAX), dtype=np.int64)
        self.v = np.zeros(NODE_CAP, dtype=np.int64)
        self.car = np.full(NODE_CAP, -1, dtype=np.int64)
        self.es = np.zeros((NODE_CAP, NE_ACT), dtype=np.int64)
        self.ep = np.zeros((NODE_CAP, NE_ACT, D_MAX), dtype=np.int64)
        self.v2 = np.zeros(NODE_CAP, dtype=np.int64)
        self.open = np.zeros(NODE_CAP, dtype=bool)
        self.nov = np.zeros(NODE_CAP, dtype=bool)
        self.ev = np.zeros(NODE_CAP, dtype=bool)
        self.ht_key = np.zeros(HT_CAP, dtype=np.int64)
        self.ht_idx = np.full(HT_CAP, -1, dtype=np.int64)
        self.ekey = np.zeros(NODE_CAP, dtype=np.uint64)
        self.n = 0

    def reset(self) -> None:
        """Reuse the preallocated workspace: only the slots used by the previous call are cleared."""
        n = self.n
        self.open[:n] = False
        self.nov[:n] = False
        self.ev[:n] = False
        self.par[:n] = -1
        self.act[:n] = -1
        self.ht_key[:] = 0
        self.ht_idx[:] = -1
        self.n = 0

    def nd(self, idx) -> tuple:
        return (self.pos[idx], self.v[idx], self.car[idx], self.es[idx], self.ep[idx], self.v2[idx])


def astar(ctx: Ctx, sw: Sweep, nd0: tuple, use_override: bool, use_portal: bool, explore: int,
          budget: int, ws: Search | None = None) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Weighted A* from the current node. Returns (actions, expected node keys, outcome, expansions, progress).

    outcome EX_GOAL: path reaches the goal (or applies the event-goal context); EX_EXPLORE: path reaches an exploration
    target; EX_NONE: partial path to the generated node with the lowest heuristic (empty if nothing was generated);
    progress = h(root) - h(end)."""
    CALLS[0] += 1
    if TRAP[0]:
        raise RuntimeError("weighted A* called in a replacement arm")
    ne = ctx.ne
    if ws is None:
        S = Search()
    else:
        S = ws
        S.reset()
    pos0, v0, car0, es0, ep0, w0 = nd0
    S.pos[0], S.v[0], S.car[0], S.es[0], S.ep[0], S.v2[0] = pos0[0], v0[0], car0[0], es0[0], ep0[0], w0[0]
    nd_root = S.nd(slice(0, 1))
    S.ekey[0] = ent_key(S.car[:1], S.es[:1], S.ep[:1], S.v2[:1], ctx.d, ne)[0]
    S.key[0] = fast_node_key(S.pos[:1], S.v[:1], S.ekey[:1], ctx.d)[0]
    ht_claim(S.ht_key, S.ht_idx, S.key[:1], 0, 1)
    event = ctx.goal_kind == GK_EVENT
    if not explore and not event and ctx.goal_kind == GK_FOCAL_POS and ctx.d > 0 and ctx.h_bar and ctx.bar_j.size:
        _prep_hroot(ctx, S.ekey[0], int(S.car[0]), S.es[0], S.ep[0])
    goal_unmet = 1.0 if (ctx.goal_kind == GK_FOCAL_ATTR and not is_goal(ctx, nd_root)[0]) else 0.0
    if explore == XT_IX:
        h0 = float(h_ix(ctx, nd_root)[0])
    elif explore or event:
        h0 = 0.0
    else:
        h0 = float(h_rel(ctx, sw, nd_root, use_portal, S.ekey[:1])[0]) + goal_unmet
    S.h[0] = h0
    S.f[0] = W_ASTAR * h0
    S.open[0] = True
    S.n = 1
    if not explore and not event and is_goal(ctx, nd_root)[0]:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_GOAL, 0, 0.0
    if not explore and not event and h0 >= INF / 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_NONE, 0, 0.0
    if not explore and not event and ctx.goal_kind == GK_ENT and 0 <= ctx.goal_j < NE_ACT:
        set_m = (ctx.ix_type[: ctx.na] == EF_SET) & ctx.ix_ok[: ctx.na].any(axis=2)
        kg0 = int(np.clip(es0[0, ctx.goal_j], 0, PC - 1))
        can_reach = np.any(ctx.goal_protos[np.clip(ctx.ix_new[set_m], 0, PC - 1)]) or np.any(ctx.goal_protos[np.clip(ctx.cp_new, 0, PC - 1)])
        can_leave = bool(np.any(set_m[:, kg0]) or np.any(ctx.cp_tgt == kg0))
        if not (can_reach and can_leave):
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_NONE, 0, 0.0
    found = -1
    outcome = EX_NONE
    exp = 0
    fast_mode = 2 if (not event and explore != XT_NOVEL and P_NOVEL == 0.0) else 1
    _, _, a_full, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _ctx_prep(ctx)
    while exp < budget and found < 0:
        op = S.open[: S.n].nonzero()[0]
        if op.size == 0:
            break
        k = min(BATCH, budget - exp, op.size)
        sel = op[np.argsort(S.f[op], kind="stable")[:k]] if op.size > k else op
        S.open[sel] = False
        exp += k
        nd2, cost, valid, nov, ak, aok, ent_chg = successors(ctx, S.nd(sel), use_override, fast_mode)
        par = np.repeat(sel, ctx.na)
        act = a_full[: sel.size * ctx.na]
        if event:
            evr_i = (valid & aok & (act == ctx.ev_a) & (ak == ctx.ev_k)).nonzero()[0]
            if evr_i.size:
                i = int(evr_i[0])
                acts = [int(act[i])]
                keys = [0]
                q = int(par[i])
                while q > 0:
                    acts.append(int(S.act[q]))
                    keys.append(int(S.key[q]))
                    q = int(S.par[q])
                return np.asarray(acts[::-1], dtype=np.int64), np.asarray(keys[::-1], dtype=np.int64), EX_GOAL, exp, 0.0
        chg = (nd2[1] != S.v[par]) | ent_chg
        if ctx.d == 2:
            chg |= (nd2[0][:, 0] != S.pos[par, 0]) | (nd2[0][:, 1] != S.pos[par, 1])
        elif ctx.d > 0:
            chg |= np.any(nd2[0][:, :ctx.d] != S.pos[par, :ctx.d], axis=1)
        room = NODE_CAP - S.n
        r = (valid & chg).nonzero()[0][:max(room, 0)]
        if r.size == 0:
            continue
        pr = par[r]
        ek = S.ekey[pr]
        ec = ent_chg[r].nonzero()[0]
        if ec.size:
            rc = r[ec]
            esc = nd2[3][rc] if nd2[3] is not None else S.es[par[rc]]
            epc = nd2[4][rc] if nd2[4] is not None else S.ep[par[rc]]
            ek[ec] = ent_key(nd2[2][rc], esc, epc, nd2[5][rc], ctx.d, ne)
        keys = fast_node_key(nd2[0][r], nd2[1][r], ek, ctx.d)
        g = (S.g[pr] + 1.0) if fast_mode == 2 else (S.g[pr] + cost[r])
        idx, is_new, m = ht_claim(S.ht_key, S.ht_idx, keys, S.n, room)
        if m == 0:
            continue
        nw = is_new.nonzero()[0]
        ii = idx[nw]
        rr = r[nw]
        prr = pr[nw]
        S.key[ii] = keys[nw]
        S.ekey[ii] = ek[nw]
        S.g[ii] = g[nw]
        S.pos[ii] = nd2[0][rr]
        S.v[ii] = nd2[1][rr]
        S.car[ii] = nd2[2][rr]
        S.es[ii] = nd2[3][rr] if nd2[3] is not None else S.es[prr]
        S.ep[ii] = nd2[4][rr] if nd2[4] is not None else S.ep[prr]
        S.v2[ii] = nd2[5][rr]
        S.par[ii] = prr
        S.act[ii] = act[rr]
        if fast_mode != 2:
            S.nov[ii] = nov[rr]
        ndn = S.nd(ii)
        if explore == XT_IX:
            hv = h_ix(ctx, ndn)
        elif explore or event:
            hv = np.zeros(m)
        else:
            hv = h_rel(ctx, sw, ndn, use_portal, S.ekey[ii])
            if ctx.goal_kind == GK_FOCAL_ATTR:
                hv = hv + (~is_goal(ctx, ndn))
        S.h[ii] = hv
        S.f[ii] = S.g[ii] + W_ASTAR * hv
        S.open[ii] = hv < INF / 2
        S.n += m
        if explore == XT_FREE:
            tgt = unattempted(ctx, ndn[0], ndn[1]) & free_pose(ctx, ndn[0], ndn[4])
        elif explore == XT_ANY:
            tgt = unattempted(ctx, ndn[0], ndn[1])
        elif explore == XT_NOVEL:
            tgt = nov[rr]
        elif explore == XT_IX:
            tgt = ix_untried(ctx, ndn)
        elif event:
            tgt = np.zeros(m, dtype=bool)
        else:
            tgt = is_goal(ctx, ndn)
        ti_g = tgt.nonzero()[0]
        if ti_g.size:
            cand = ii[ti_g]
            found = int(cand[np.argmin(S.g[cand])])
            outcome = EX_EXPLORE if explore else EX_GOAL
    if found < 0:
        if S.n <= 1 or explore or event:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), EX_NONE, exp, 0.0
        cand = np.arange(1, S.n)
        found = int(cand[np.lexsort((S.g[cand], S.h[cand]))[0]])
        op = np.flatnonzero(S.open[1: S.n] & (S.h[1: S.n] < INF / 2)) + 1
        if S.h[found] >= S.h[0] - 1e-9 and op.size:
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


def h_ix(ctx: Ctx, nd: tuple) -> np.ndarray:
    """Admissible L1 distance lower bound to an active entity for XT_IX when not exploring empty-floor drops."""
    pos, car, es, ep = nd[0], nd[2], nd[3], nd[4]
    n = pos.shape[0]
    if ctx.d == 0 or ctx.ne == 0 or bool(ctx.ix_floor):
        return np.zeros(n)
    pref_k = int(ctx.ix_pref_k)
    ep_k = ep[:, : ctx.ne]
    es_k = es[:, : ctx.ne]
    valid = ep_k[:, :, 0] != POS_NONE
    if pref_k > 0:
        valid = valid & (es_k == pref_k)
    elif np.any(car >= 0):
        return np.zeros(n)
    if not valid.any():
        return np.zeros(n)
    d1 = np.maximum(l1(pos[:, None, :], ep_k, ctx.d) - 1.0, 0.0) / max(ctx.vmax, 1.0)
    d1 = np.where(valid, d1, INF)
    out = d1.min(axis=1)
    return np.where(out < INF / 2, out, 0.0)


def ix_untried(ctx: Ctx, nd: tuple, only: int = -1) -> np.ndarray:
    """Nodes from which some candidate interaction action (or only action `only`) reaches a partner with an untried
    (action, partner prototype, carried prototype) combination."""
    pos, v, car, es, ep = nd[0], nd[1], nd[2], nd[3], nd[4]
    n = pos.shape[0]
    out = np.zeros(n, dtype=bool)
    if ctx.ne == 0:
        return out
    rows = np.arange(n)
    kc = np.where(car >= 0, es[rows, np.clip(car, 0, NE_ACT - 1)], -1) + 1
    # release onto empty floor is explored only while no drop effect is known for the carried prototype
    drop_known = np.any(ctx.ix_type[: ctx.na] == EF_DROP, axis=0) if ctx.ix_type.shape[0] >= ctx.na else np.zeros(PC, dtype=bool)
    pref_k = int(ctx.ix_pref_k)
    no_drop = (car >= 0) & ~drop_known[np.clip(kc - 1, 0, PC - 1)] & bool(ctx.ix_floor) & (pref_k < 0)
    for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist():
        if (ctx.forbid.size and ctx.forbid[a]) or (only >= 0 and a != only):
            continue
        if pref_k > 0 and ctx.ix_unmapped.size > a and not ctx.ix_unmapped[a]:
            continue
        jp = np.full(n, int(ctx.part[a]))
        if jp[0] >= 0 or ctx.d == 0 or ctx.locc[a] >= 0:
            if jp[0] < 0 and ctx.d > 0 and ctx.locc[a] >= 0:
                lpos = pos + ctx.Dw[int(ctx.locc[a]), np.clip(v, 0, ctx.nst - 1)]
                jl, hl = act_at(ep, lpos, ctx.ne)
                jp = np.where(hl, jl, -1)
            has = jp >= 0
            kp = np.where(has, es[rows, np.clip(jp, 0, NE_ACT - 1)], -1)
            keys = ix_key(np.full(n, a), kp, kc)
            tried = _in_sorted(keys, ctx.ix_tried)
            out |= (has & (kp == pref_k if pref_k > 0 else True)) & ~tried
            if pref_k < 0 and ctx.d > 0 and ctx.locc[a] >= 0:
                # carrying, facing empty floor: a release (drop) attempt has partner prototype 0
                lpos = pos + ctx.Dw[int(ctx.locc[a]), np.clip(v, 0, ctx.nst - 1)]
                floor = ~has & (proto_at(ctx, pack_pos(lpos, ctx.d)) == 0) & no_drop
                fk = ix_key(np.full(n, a), np.zeros(n, dtype=np.int64), kc)
                out |= floor & ~_in_sorted(fk, ctx.ix_tried)
            elif pref_k < 0 and ctx.d == 0 and jp[0] < 0:
                fk = ix_key(np.full(n, a), np.zeros(n, dtype=np.int64), kc)
                out |= no_drop & ~_in_sorted(fk, ctx.ix_tried)
            continue
        cols = np.flatnonzero(np.any(ctx.Dw[: ctx.ncols].reshape(ctx.ncols, -1) != 0, axis=1)).tolist()
        for c in cols:
            lpos = pos + ctx.Dw[c, np.clip(v, 0, ctx.nst - 1)]
            if not np.any(lpos != pos):
                continue
            jl, hl = act_at(ep, lpos, ctx.ne)
            floor = ~hl & (proto_at(ctx, pack_pos(lpos, ctx.d)) == 0) & no_drop
            kp = np.where(hl, es[rows, np.clip(jl, 0, NE_ACT - 1)], 0)
            keys = ix_key(np.full(n, a), kp, kc, c)
            tried = _in_sorted(keys, ctx.ix_tried)
            hit_k = (hl & (kp == pref_k)) if pref_k > 0 else (hl | floor)
            out |= hit_k & ~tried
    return out
