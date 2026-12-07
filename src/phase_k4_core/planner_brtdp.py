"""Two-level bounded belief-DAG option search (docs/phase-k4-design.md §2): Level 0 `KinWave` + Level 1 `Option-BRTDP`.

Level 0 (`kinwave`): breadth-first reachability over the learned primitive successor model (`planner.successors`)
restricted to pure self-motion rows (no entity, carry or V2 change). Every reached pose at depth tau is checked for
direct goal arrival (OPT_GOAL, tau <= h), and every non-motion row from a pose at depth tau <= h - 1 is turned into an
option ending in that row: OPT_PUSH (a contact moved an entity), OPT_DROP (the carried entity was released), OPT_IX
(an interaction applied to a partner). Options are deduplicated by (kind, raw action, changed entity, partner
prototype), keeping the shallowest. The wave is complete iff its queue empties within KW_CAP poses and at most
K_OPT_MAX options were emitted; otherwise `u_trunc` keeps truncated nodes open (§2.2.2).

Level 1 (`OptionBRTDP`): nodes b = (s_phys, conf_mask, ref_mask, h) with h the remaining primitive budget. Every
option outcome has tau >= 1, so h strictly decreases along every edge and the value graph is a finite DAG. Each node
keeps paired bounds L_h(b) <= V*_h(b) <= U_h(b) (§2.3.1 leaf bounds, finite failure value -(h + b_ep), b_ep = max(episode budget, h_0)), backed up
with the interval Bellman equations of §2.3.2. Trials follow argmax_o Q^U and the gap-weighted outcome; search stops
when the root option o* = argmax_o Q^L satisfies Q^L(o*) >= U_chal(o*) - EPS (B* separation, §2.3.3) or after
N_BRTDP trials, in which case the lexicographic argmax (Q^L, Q^U) is executed uncertified.

Uncertain interaction hypotheses q = (a, k_partner, k_carry + 1, v2_bits, m) (§2.1.1) are indexed per replan in a
Q_CAP-row table; a node's conf_mask / ref_mask bits record which hypotheses the branch confirmed / refuted. Outcome
probabilities follow the convex mixture of §2.4.2 under the branch-conditioned factored concept posterior.

Everything here is numeric arrays: no strings, no host-language object graphs, no distance formula over keys,
barriers or grid shapes. GK_MAX_VAL value tasks are bounded by `value_leaf_bounds` / `plan_value` (§2.2.3).
"""

from __future__ import annotations

import numpy as np

from . import planner as PL
from .state import D_MAX, NE_ACT, mix64

# Level 0
KW_CAP = 512
HT_KW = 1024
K_OPT_MAX = 24
DROP_LOC_CAP = 3
# Level 1
BG_CAP = 256
HT_BG = 512
MA_CAP = 64  # must-ancestor node indices per belief node
EDG_CAP = 1536
OPT_CAP = EDG_CAP // 2
Q_CAP = 32
N_BRTDP = 64
EPS = 1e-5
H_DEFAULT = 64
KW_MEMO = 64  # KinWave results memoized per planner context (keyed by s_phys)
EXPLORE_CAP = 512  # pose cap of the exploration breadth-first query
# option kinds and terminal outcome kinds
OPT_GOAL, OPT_NAV_COMMIT, OPT_WAIT, OPT_PUSH, OPT_DROP, OPT_IX = range(6)
TERM_NONE, TERM_DONE, TERM_FAIL, TERM_CYCLE = 0, 1, 2, 3  # TERM_CYCLE: pruned dominated cycle (reopenable)
# hypothesis mechanisms m
M_ACQ, M_DROP, M_SET_PASS, M_SET_GOAL, M_SET_V2 = range(5)
N_MECH = 5
# outcome probability constants (§2.4.2)
EPS_NOV_COLD = 0.50
EPS_NOV = 0.15
ALPHA_CONTRA = 6.0
BETA_CONTRA = 0.70
P_CLIP = 1e-4
# feature columns of analogy.F_BETA used per mechanism (B_ACQ = 2, B_DROP = 3, B_MUT = 4, B_V1 = 5, B_V2 = 6)
MECH_FEAT = np.array([2, 3, 4, 4, 6], dtype=np.int64)
F_V1 = 5
P_NULL_MECH = 0.05


# ---------------------------------------------------------------------- small numeric helpers
def _nd_rows(nd: tuple, idx: np.ndarray) -> tuple:
    return tuple(x[idx] for x in nd)


def _nd_one(nd: tuple, i: int) -> tuple:
    return tuple(x[i : i + 1].copy() for x in nd)


def _changed(nd0: tuple, nd1: tuple, d: int, ne: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: (focal pose changed, entity/carry/V2 changed, index of the first changed entity or -1)."""
    pos0, v0, c0, s0, e0, w0 = nd0
    pos1, v1, c1, s1, e1, w1 = nd1
    pose = (v1 != v0)
    if d > 0:
        pose = pose | np.any(pos1[:, :d] != pos0[:, :d], axis=1)
    ent = (c1 != c0) | (w1 != w0)
    jch = np.full(pos0.shape[0], -1, dtype=np.int64)
    if ne:
        ech = (s1[:, :ne] != s0[:, :ne])
        if d > 0:
            ech = ech | np.any(e1[:, :ne, :d] != e0[:, :ne, :d], axis=2)
        else:
            ech = ech | np.any(e1[:, :ne] != e0[:, :ne], axis=2)
        anye = ech.any(axis=1)
        ent = ent | anye
        jch = np.where(anye, np.argmax(ech, axis=1), -1)
        # an acquired entity changes car without (always) an entity-state change: attribute it
        acq = (c1 != c0) & (c1 >= 0) & ~anye
        jch = np.where(acq, c1, jch)
        rel = (c1 != c0) & (c0 >= 0) & (jch < 0)
        jch = np.where(rel, c0, jch)
    return pose, ent, jch


def hyp_key(a: np.ndarray, kp: np.ndarray, kc1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """64-bit key of an exact tested context (raw action, partner prototype, carried prototype + 1, V2 bits)."""
    x = ((np.asarray(a, dtype=np.int64) + 5) * 1_000_003 + (np.asarray(kp, dtype=np.int64) + 3) * 8_191
         + (np.asarray(kc1, dtype=np.int64) + 1) * 131 + (np.asarray(v2, dtype=np.int64) & 0xFF) + 7)
    k = PL.mix64_i(x)
    return np.where(k == 0, 1, k)


def _in_sorted(keys: np.ndarray, arr: np.ndarray) -> np.ndarray:
    if arr.size == 0 or keys.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    i = np.minimum(np.searchsorted(arr, keys), arr.size - 1)
    return arr[i] == keys


# ---------------------------------------------------------------------- outcome probability model (§2.4)
class HypModel:
    """Numeric inputs of the outcome-probability mixture, rebuilt by the agent per planner context.

    pos_keys / neg_keys: sorted `hyp_key`s of exact contexts that succeeded / failed empirically in this scope.
    phi[PC, R]: factored prototype-concept posterior (temporary posterior or confirmed one-hot; row sum = bank mass).
    beta[R, F]: concept behavioral probabilities; chat[R, R]: C_CARRY_UNLOCK Beta-Binomial means.
    p_act[A, N_MECH]: polymorphism-safe action-mechanism weights; eps_nov: novelty success probability.
    needs_unlock[R]: target-concept carry requirement (max_r1 C_k[r1, r, C_CARRY_UNLOCK] + 0.05) / (max + 1)."""

    def __init__(self, na: int = 1, r: int = 0, f: int = 8) -> None:
        self.pos_keys = np.zeros(0, dtype=np.int64)
        self.neg_keys = np.zeros(0, dtype=np.int64)
        self.v2_pos_keys = np.zeros(0, dtype=np.int64)
        self.v2_neg_keys = np.zeros(0, dtype=np.int64)
        self.phi = np.zeros((PL.PC, max(r, 0)), dtype=np.float64)
        self.beta = np.zeros((max(r, 0), f), dtype=np.float64)
        self.chat = np.zeros((max(r, 0), max(r, 0)), dtype=np.float64)
        self.needs_unlock = np.zeros(max(r, 0), dtype=np.float64)
        self.p_act = np.ones((max(na, 1), N_MECH), dtype=np.float64)
        self.act_bound = np.zeros((max(na, 1), N_MECH), dtype=bool)
        self.eps_nov = EPS_NOV_COLD if r == 0 else EPS_NOV
        self.use_belief = 1  # 0: physical-only ablation (conf/ref masks never set; hypotheses use priors)
        self.use_entity = 1  # 0: no-entity-analogy ablation (phi = 0: novelty probability only)

    def nr(self) -> int:
        return int(self.beta.shape[0])


def _branch_phi(hm: HypModel, k: int, qt: "HypTable", conf: int, ref: int) -> np.ndarray:
    """Branch-conditioned concept posterior of prototype k: prior phi[k] (with its null mass) times the Bernoulli
    likelihood of every hypothesis on k confirmed or refuted along the branch (contradiction penalty ALPHA_CONTRA)."""
    R = hm.nr()
    if R == 0 or not hm.use_entity:
        return np.zeros(R, dtype=np.float64)
    base = hm.phi[k, :R]
    mass = float(base.sum())
    if mass <= 0.0:
        return np.zeros(R, dtype=np.float64)
    if (conf | ref) == 0:
        return base.copy()
    ll = np.log(np.maximum(base, 1e-12))
    ll_null = float(np.log(max(1.0 - mass, 1e-12)))
    hit = False
    for q in range(qt.n):
        bit = 1 << q
        if not ((conf | ref) & bit) or int(qt.kp[q]) != k:
            continue
        if (ref & bit) and not bool(qt.act_bound[q]):
            continue
        f = int(MECH_FEAT[int(qt.m[q])])
        b = np.clip(hm.beta[:, f], P_CLIP, 1.0 - P_CLIP)
        hit = True
        if conf & bit:
            ll = ll + np.log(b)
            ll_null += float(np.log(P_NULL_MECH))
        else:
            ll = ll + np.log(1.0 - b) - ALPHA_CONTRA * (b >= BETA_CONTRA)
            ll_null += float(np.log(1.0 - P_NULL_MECH))
    if not hit:
        return base.copy()
    mx = max(float(ll.max()), ll_null)
    ex = np.exp(ll - mx)
    den = float(ex.sum()) + float(np.exp(ll_null - mx))
    return ex / max(den, 1e-300)


def p_success(hm: HypModel, qt: "HypTable", a: int, kj: int, kc: int, m: int, conf: int, ref: int) -> float:
    """p(succ | b, o) of an untested OPT_IX / OPT_DROP context (§2.4.2), strictly inside (0, 1)."""
    pa = float(hm.p_act[a, m]) if 0 <= a < hm.p_act.shape[0] else 1.0
    if pa <= 0.0:
        return 0.0
    R = hm.nr()
    phj = _branch_phi(hm, kj, qt, conf, ref) if (R and 0 <= kj < PL.PC) else np.zeros(0)
    gam = float(phj.sum()) if phj.size else 0.0
    eps = hm.eps_nov
    if gam <= 0.0:
        return float(np.clip(pa * eps, 0.0, 1.0 - P_CLIP))
    if m in (M_SET_PASS, M_SET_GOAL):
        mut = np.clip(hm.beta[:, 4], P_CLIP, 1.0 - P_CLIP)
        g = np.clip(hm.needs_unlock[:R], P_CLIP, 1.0 - P_CLIP)  # the TARGET concept's carry requirement
        cbar = np.zeros(R, dtype=np.float64)
        if kc > 0 and kc != kj:
            phc = _branch_phi(hm, kc, qt, conf, ref)
            cbar = np.clip(phc @ hm.chat, 0.0, 1.0 - P_CLIP)
        bank = float(phj @ (mut * ((1.0 - g) + g * cbar))) / gam
    else:
        f = int(MECH_FEAT[m])
        bank = float(phj @ np.clip(hm.beta[:, f], P_CLIP, 1.0 - P_CLIP)) / gam
    p = pa * ((1.0 - gam) * eps + gam * bank)
    return float(np.clip(p, P_CLIP, 1.0 - P_CLIP))


class HypTable:
    """Per-replan table of uncertain hypotheses q (fixed Q_CAP rows) and their bit positions."""

    def __init__(self) -> None:
        self.key = np.zeros(Q_CAP, dtype=np.int64)
        self.kp = np.zeros(Q_CAP, dtype=np.int64)
        self.m = np.zeros(Q_CAP, dtype=np.int64)
        self.act_bound = np.ones(Q_CAP, dtype=bool)
        self.n = 0
        self.dropped = 0

    def reset(self) -> None:
        self.n = 0
        self.dropped = 0

    def index(self, key: int, kp: int, m: int, act_bound: bool = True) -> int:
        hit = np.flatnonzero(self.key[: self.n] == key)
        if hit.size:
            return int(hit[0])
        if self.n >= Q_CAP:
            self.dropped += 1
            return -1
        q = self.n
        self.key[q], self.kp[q], self.m[q] = key, kp, m
        self.act_bound[q] = act_bound
        self.n += 1
        return q


# ---------------------------------------------------------------------- Level 0: KinWave
class Wave:
    """KinWave result for one physical state (arrays; options carry raw outcomes before belief conditioning)."""

    def __init__(self) -> None:
        self.n_pose = 0
        self.complete = 1
        self.tau_unsettled = -1  # depth of the shallowest unexpanded pose when truncated (-1: none)
        self.n_opt = 0
        self.kind = np.zeros(0, dtype=np.int64)
        self.first = np.zeros(0, dtype=np.int64)
        self.tau = np.zeros(0, dtype=np.int64)
        self.a = np.zeros(0, dtype=np.int64)
        self.kp = np.zeros(0, dtype=np.int64)
        self.kc1 = np.zeros(0, dtype=np.int64)
        self.v2 = np.zeros(0, dtype=np.int64)
        self.mech = np.zeros(0, dtype=np.int64)
        self.real_ok = np.zeros(0, dtype=bool)  # the current model predicts success (else optimistic-only)
        self.goal_succ = np.zeros(0, dtype=bool)
        self.succ: tuple = ()  # success-outcome physical states [n_opt]
        self.fail: tuple = ()  # failure-outcome physical states (pose at the locus, entities unchanged)
        self.dropped_tau = np.zeros(0, dtype=np.int64)  # taus of options discarded by K_OPT_MAX
        self.poses = 0
        self.ht_k = np.zeros(0, dtype=np.int64)
        self.ht_i = np.zeros(0, dtype=np.int64)
        self.P_dep = np.zeros(0, dtype=np.int64)
        self.trunc_first = -1  # truncated metric GK_FOCAL_POS wave: first action toward the most promising pose


def _mech_of(kind: int, nd0: tuple, nd1: tuple, i0: int, i1: int, goal_succ: bool) -> int:
    if int(nd1[2][i1]) >= 0 and int(nd0[2][i0]) < 0:
        return M_ACQ
    if int(nd1[2][i1]) < 0 and int(nd0[2][i0]) >= 0:
        return M_DROP
    if goal_succ:
        return M_SET_GOAL
    if np.any(nd1[3][i1] != nd0[3][i0]):
        return M_SET_PASS
    return M_SET_V2


def _row_goal(ctx: PL.Ctx, nd1: tuple, a: np.ndarray, app_k: np.ndarray, app_ok: np.ndarray) -> np.ndarray:
    g = PL.is_goal(ctx, nd1)
    if ctx.goal_kind == PL.GK_EVENT and ctx.ev_a >= 0:
        g = g | ((a == ctx.ev_a) & (app_k == ctx.ev_k) & app_ok)
    return g


def _opt_key(kind: int, a: int, j: int, kp: int, ndx: tuple, r: int, d: int) -> int:
    """Dedup key of an option-ending row: (kind, action, changed entity, partner prototype) plus the post-option
    configuration that distinguishes outcomes: the pushed entity's new position (OPT_PUSH) or the focal pose (pos, v)
    after the option (OPT_IX). Every OPT_DROP is an empty-floor release (the successor model's partner of a drop is
    the carried entity itself, so kp is the carried prototype, and the locus must be free): it is keyed by
    (OPT_DROP, a) only, with KinWave adding the release cell for spatial drops. The first (shallowest) row per key is kept."""
    if kind == OPT_DROP:
        return int(PL.mix64_i(np.asarray([(OPT_DROP * 64 + a) * 1_000_003 + 29], dtype=np.int64))[0])
    base = ((kind * 64 + a) * 64 + (j + 1)) * 128 + (kp + 1)
    if kind == OPT_PUSH and 0 <= j < ndx[4].shape[1]:
        extra = int(PL.pack_pos(ndx[4][r, j][None, :], d)[0])
    else:
        extra = int(PL.focal_key(ndx[0][r:r + 1], ndx[1][r:r + 1], d)[0])
    return int(PL.mix64_i(np.asarray([base * 1_000_003 + 17], dtype=np.int64) ^ np.asarray([extra], dtype=np.int64))[0])


def _claim_wave_option(keys: set[int | tuple[int, int]], drop_count: np.ndarray, kind: int, a: int,
                       j: int, kp: int, ndx: tuple, row: int, d: int) -> bool:
    base_key = _opt_key(kind, a, j, kp, ndx, row, d)
    if kind == OPT_DROP and d > 0 and 0 <= j < ndx[4].shape[1]:
        cell = int(PL.pack_pos(ndx[4][row, j][None, :], d)[0])
        key = (base_key, cell)
        if key in keys or drop_count[a] >= DROP_LOC_CAP:
            return False
        drop_count[a] += 1
    else:
        key = base_key
        if key in keys:
            return False
    keys.add(key)
    return True


def kinwave(ctx: PL.Ctx, ctx_opt: PL.Ctx, nd0: tuple, h: int, use_override: bool, cap: int = KW_CAP,
            kopt: int = K_OPT_MAX) -> Wave:
    """Level-0 wave from the single physical state nd0 (rows of length 1) with remaining budget h."""
    d, ne, na = int(ctx.d), int(ctx.ne), int(ctx.na)
    w = Wave()
    if na == 0 or h <= 0:
        return w
    # pose table (open-addressed, exact (pos, v) keys; entities/carry/V2 are constant inside a wave)
    ht_k = np.zeros(HT_KW if cap <= HT_KW // 2 else int(2 ** np.ceil(np.log2(2 * cap))), dtype=np.int64)
    ht_i = np.full(ht_k.size, -1, dtype=np.int64)
    P_pos = np.zeros((cap + 1, D_MAX), dtype=np.int64)
    P_v = np.zeros(cap + 1, dtype=np.int64)
    P_dep = np.zeros(cap + 1, dtype=np.int64)
    P_first = np.full(cap + 1, -1, dtype=np.int64)
    car0, es0, ep0, v20 = nd0[2][0], nd0[3][0], nd0[4][0], nd0[5][0]
    k0 = PL.focal_key(nd0[0], nd0[1], d)
    k0 = np.where(k0 == 0, 1, k0)
    PL.ht_find_insert(ht_k, ht_i, k0, np.zeros(1, dtype=np.int64), insert=True)
    P_pos[0], P_v[0], P_dep[0] = nd0[0][0], nd0[1][0], 0
    n = 1
    head = 0
    # option collection (dedup by (kind, a, changed entity, partner prototype, post-option configuration))
    o_key: set[int | tuple[int, int]] = set()
    drop_count = np.zeros(na, dtype=np.int64)
    o_rows: list[tuple] = []
    best_tau: list[int] = []
    goal_tau = -1
    goal_first = -1
    truncated = False
    while head < n:
        lo, hi = head, n
        dep = int(P_dep[lo])
        if dep >= h:
            break
        B = hi - lo
        nb = (P_pos[lo:hi].copy(), P_v[lo:hi].copy(), np.full(B, car0, dtype=np.int64),
              np.repeat(es0[None, :], B, axis=0), np.repeat(ep0[None, :, :], B, axis=0), np.full(B, v20, dtype=np.int64))
        nd1, _, valid, _, app_k, app_ok = PL.successors(ctx, nb, use_override)
        src = np.repeat(np.arange(B, dtype=np.int64), na)
        a_r = np.tile(np.arange(na, dtype=np.int64), B)
        ndr = _nd_rows(nb, src)
        pose_c, ent_c, jch = _changed(ndr, nd1, d, ne)
        first_r = np.where(P_first[lo + src] >= 0, P_first[lo + src], a_r)
        # goal arrival by pure motion
        gm = valid & pose_c & ~ent_c
        if gm.any() and goal_tau < 0:
            gi = np.flatnonzero(gm & _row_goal(ctx, nd1, a_r, app_k, app_ok))
            if gi.size:
                goal_tau = dep + 1
                goal_first = int(first_r[gi[0]])
        # interactions / pushes / drops (option-ending rows) from the real model
        if dep + 1 <= h:
            orow = np.flatnonzero(valid & ent_c)
            gx = _row_goal(ctx, nd1, a_r, app_k, app_ok)
            ev = np.flatnonzero(valid & ~ent_c & ~pose_c & gx) if ctx.goal_kind == PL.GK_EVENT else np.zeros(0, dtype=np.int64)
            for r in np.concatenate([orow, ev]).tolist():
                kind = OPT_PUSH if (int(app_k[r]) < 0 and pose_c[r]) else OPT_IX
                j = int(jch[r])
                kp = int(app_k[r]) if int(app_k[r]) >= 0 else -1
                if kind == OPT_IX and int(nd1[2][r]) < 0 and int(ndr[2][r]) >= 0:
                    kind = OPT_DROP
                if not _claim_wave_option(o_key, drop_count, kind, int(a_r[r]), j, kp, nd1, r, d):
                    continue
                best_tau.append(dep + 1)
                o_rows.append((kind, int(first_r[r]), dep + 1, int(a_r[r]), kp, r, True, bool(gx[r]),
                               nd1, ndr))
            # optimistic model: untested guard contexts whose predicted effect the real guard rejects
            if ctx_opt is not None:
                cand = np.flatnonzero(valid & ~ent_c & ~pose_c & (app_k >= 0))
                if cand.size:
                    sub = _nd_rows(ndr, cand)
                    nd2, _, val2, _, ak2, ok2 = PL.successors(ctx_opt, sub, use_override)
                    rr = np.arange(cand.size, dtype=np.int64) * na + a_r[cand]
                    nd2r = _nd_rows(nd2, rr)
                    pc2, ec2, j2 = _changed(sub, nd2r, d, ne)
                    hit2 = np.flatnonzero(val2[rr] & ec2)
                    gx2 = PL.is_goal(ctx_opt, nd2r)
                    for t in hit2.tolist():
                        r = int(cand[t])
                        kind = OPT_IX
                        if int(nd2r[2][t]) < 0 and int(sub[2][t]) >= 0:
                            kind = OPT_DROP
                        j = int(j2[t])
                        kp = int(app_k[r])
                        if not _claim_wave_option(o_key, drop_count, kind, int(a_r[r]), j, kp, nd2r, t, d):
                            continue
                        best_tau.append(dep + 1)
                        o_rows.append((kind, int(first_r[r]), dep + 1, int(a_r[r]), kp, t, False, bool(gx2[t]),
                                       nd2r, sub))
        # enqueue new poses (pure motion)
        mv = np.flatnonzero(valid & pose_c & ~ent_c)
        if mv.size:
            keys = PL.focal_key(nd1[0][mv], nd1[1][mv], d)
            keys = np.where(keys == 0, 1, keys)
            idx, is_new, m = PL.ht_claim(ht_k, ht_i, keys, n, cap + 1 - n)
            nw = np.flatnonzero(is_new)
            if nw.size:
                rows = mv[nw]
                ti = idx[nw]
                P_pos[ti] = nd1[0][rows]
                P_v[ti] = nd1[1][rows]
                P_dep[ti] = dep + 1
                P_first[ti] = first_r[rows]
                n = max(n, int(ti.max()) + 1)
            miss = np.flatnonzero(idx < 0)
            if miss.size:
                truncated = True
        head = hi
        if n >= cap + 1:
            truncated = True
    w.poses = n
    w.ht_k, w.ht_i, w.P_dep = ht_k, ht_i, P_dep[:n]
    # unexpanded frontier
    if head < n:
        w.tau_unsettled = int(P_dep[head:n].min())
        if int(P_dep[head]) < h:
            truncated = True
    if truncated and w.tau_unsettled < 0:
        w.tau_unsettled = int(P_dep[n - 1]) + 1
    if truncated and n > 1 and ctx.goal_kind == PL.GK_FOCAL_POS and metric_valid(ctx):
        # progress through a truncated wave: the reached pose minimising depth + admissible distance (deeper first)
        sub = (P_pos[1:n],) + tuple(np.zeros(n - 1, dtype=np.int64) for _ in range(5))
        score = P_dep[1:n].astype(np.float64) + dist_lb(ctx, sub)
        best = int(np.lexsort((-P_dep[1:n], score))[0]) + 1
        w.trunc_first = int(P_first[best])
    # assemble options: goal first, then the rest by tau
    order = np.argsort(np.asarray(best_tau, dtype=np.int64), kind="stable") if best_tau else np.zeros(0, dtype=np.int64)
    n_goal = 1 if (goal_tau > 0 and goal_tau <= h) else 0
    tot = n_goal + order.size
    keep = min(tot, kopt)
    w.complete = int(not truncated and tot <= kopt)
    room = max(keep - n_goal, 0)
    if order.size > room:
        # Over the cap: keep group diversity. Rank each option within its (kind, a, kp) group by tau, keep the
        # lowest ranks first (shallowest of every group, then the second of every group, ...), then restore tau
        # order. Distinct post-option configurations of one group cannot crowd out every other group.
        g = np.asarray([(o_rows[int(i)][0] * 64 + o_rows[int(i)][3] + 1) * 256 + o_rows[int(i)][4] + 1
                        for i in order.tolist()], dtype=np.int64)
        og = np.argsort(g, kind="stable")
        gs = g[og]
        start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
        cnt = np.diff(np.r_[start, gs.size])
        rank = np.empty(g.size, dtype=np.int64)
        rank[og] = np.arange(g.size) - np.repeat(start, cnt)
        pick = np.sort(np.argsort(rank, kind="stable")[:room])
        rest = np.setdiff1d(np.arange(order.size), pick)
        rows_sel = [o_rows[int(order[i])] for i in pick.tolist()]
        dropped = [o_rows[int(order[i])] for i in rest.tolist()]
    else:
        rows_sel = [o_rows[int(i)] for i in order.tolist()]
        dropped = []
    w.dropped_tau = np.asarray([int(x[2]) for x in dropped], dtype=np.int64)
    k = n_goal + len(rows_sel)
    w.n_opt = k
    w.kind = np.zeros(k, dtype=np.int64)
    w.first = np.zeros(k, dtype=np.int64)
    w.tau = np.zeros(k, dtype=np.int64)
    w.a = np.full(k, -1, dtype=np.int64)
    w.kp = np.full(k, -1, dtype=np.int64)
    w.kc1 = np.zeros(k, dtype=np.int64)
    w.v2 = np.zeros(k, dtype=np.int64)
    w.mech = np.zeros(k, dtype=np.int64)
    w.real_ok = np.ones(k, dtype=bool)
    w.goal_succ = np.zeros(k, dtype=bool)
    sp = np.repeat(nd0[0], k, axis=0)
    sv = np.repeat(nd0[1], k, axis=0)
    sc = np.repeat(nd0[2], k, axis=0)
    ss = np.repeat(nd0[3], k, axis=0)
    se = np.repeat(nd0[4], k, axis=0)
    sw = np.repeat(nd0[5], k, axis=0)
    fp = sp.copy()
    fv = sv.copy()
    i = 0
    if n_goal:
        w.kind[0] = OPT_GOAL
        w.first[0] = goal_first
        w.tau[0] = goal_tau
        w.goal_succ[0] = True
        i = 1
    for (kind, first, tau, a, kp, r, real, gsucc, ndx, ndp) in rows_sel:
        w.kind[i], w.first[i], w.tau[i], w.a[i], w.kp[i] = kind, first, tau, a, kp
        w.real_ok[i] = real
        w.goal_succ[i] = gsucc
        c0 = int(ndp[2][r])
        w.kc1[i] = (int(ndp[3][r][c0]) if c0 >= 0 else -1) + 1
        w.v2[i] = int(ndp[5][r])
        w.mech[i] = _mech_of(kind, ndp, ndx, r, r, gsucc)
        sp[i], sv[i], sc[i], ss[i], se[i], sw[i] = ndx[0][r], ndx[1][r], ndx[2][r], ndx[3][r], ndx[4][r], ndx[5][r]
        fp[i], fv[i] = ndp[0][r], ndp[1][r]
        i += 1
    w.succ = (sp, sv, sc, ss, se, sw)
    w.fail = (fp, fv, np.repeat(nd0[2], k, axis=0), np.repeat(nd0[3], k, axis=0), np.repeat(nd0[4], k, axis=0),
              np.repeat(nd0[5], k, axis=0))
    return w


# ---------------------------------------------------------------------- leaf bounds (§2.3.1)
def v_fail(h: int, b_ep: float) -> float:
    """Failure / timeout value with h steps left: the remaining steps plus the episode-budget penalty b_ep."""
    return -(float(h) + float(b_ep))


def metric_valid(ctx: PL.Ctx) -> bool:
    return bool(ctx.d > 0 and ctx.disp_set.shape[0] > 0 and not ctx.has_portal and not ctx.has_slide
                and not ctx.has_loc_ovr and ctx.ex_in.size == 0)


def dist_lb(ctx: PL.Ctx, nd: tuple) -> np.ndarray:
    """Admissible primitive-step lower bound to the goal per row (1 unless a verified metric bound applies)."""
    n = nd[0].shape[0]
    out = np.ones(n, dtype=np.float64)
    if ctx.goal_kind == PL.GK_FOCAL_POS and metric_valid(ctx):
        d = int(ctx.d)
        # L1 bound: one step moves the focal pose by at most max_disp_l1 in L1 norm
        vmax = float(np.abs(ctx.disp_set[:, :d].astype(np.float64)).sum(axis=1).max())
        if vmax > 0:
            dist = np.abs((nd[0][:, :d] - ctx.goal_pos[None, :d]).astype(np.float64)).sum(axis=1)
            out = np.maximum(1.0, np.ceil(dist / vmax - 1e-9))
    elif ctx.goal_kind == PL.GK_FOCAL_ATTR and ctx.d == 0 and ctx.rank_h and ctx.goal_ranks.size and not ctx.has_loc_ovr:
        smax = max(float(ctx.vmax), 1.0)
        r = nd[1].astype(np.float64)
        dr = np.abs(r[:, None] - ctx.goal_ranks[None, :].astype(np.float64)).min(axis=1)
        out = np.where(nd[1] >= 0, np.maximum(1.0, np.ceil(dr / smax - 1e-9)), 1.0)
    return out


def goal_leaf_bounds(ctx: PL.Ctx, nd: tuple, h: np.ndarray, b_ep: float) -> tuple[np.ndarray, np.ndarray]:
    hf = h.astype(np.float64)
    L = -(hf + b_ep)
    dl = dist_lb(ctx, nd)
    U = np.where(dl <= hf, -dl, -(hf + b_ep))
    zero = h <= 0
    L = np.where(zero, -b_ep, L)
    U = np.where(zero, -b_ep, U)
    return L, U


def value_leaf_bounds(h: int, r_step: float, r_min: np.ndarray, r_max: np.ndarray, r_ceil: float,
                      safe_move: bool) -> tuple[float, float]:
    """GK_MAX_VAL leaf bounds with the no-commit (OPT_WAIT) return included in both (§2.3.1; r_step <= 0)."""
    if h <= 0:
        return 0.0, 0.0
    r_wait = h * r_step if safe_move else -np.inf
    lo = max(r_wait, float(np.max(r_min)) if r_min.size else -np.inf)
    taus = np.arange(h, dtype=np.float64)
    hi = max(r_wait, float(np.max(taus * r_step + r_ceil)))
    if not np.isfinite(lo):
        lo = hi if np.isfinite(hi) else 0.0
    return float(lo), float(max(hi, lo))


def plan_value(h: int, r_step: float, tau_commit: np.ndarray, r_commit_min: np.ndarray, r_commit_max: np.ndarray,
               safe_move: bool) -> tuple[int, float, float, np.ndarray, np.ndarray]:
    """One-level GK_MAX_VAL option choice: OPT_NAV_COMMIT(v', a_c) rows (tau, R_min, R_max) and OPT_WAIT.

    Returns (chosen option index (-1 = OPT_WAIT), root L, root U, Q^L[o], Q^U[o]) with the wait option last."""
    tl = np.asarray(tau_commit, dtype=np.int64)
    ok = (tl >= 1) & (tl <= h)
    qL = np.where(ok, (tl - 1) * r_step + np.asarray(r_commit_min, dtype=np.float64), -np.inf)
    qU = np.where(ok, (tl - 1) * r_step + np.asarray(r_commit_max, dtype=np.float64), -np.inf)
    if safe_move:
        qL = np.concatenate([qL, [h * r_step]])
        qU = np.concatenate([qU, [h * r_step]])
    else:
        qL = np.concatenate([qL, [-np.inf]])
        qU = np.concatenate([qU, [-np.inf]])
    best = int(np.lexsort((-qU, -qL))[0]) if qL.size else -1
    L = float(np.max(qL)) if qL.size else 0.0
    U = float(np.max(qU)) if qU.size else 0.0
    if not np.isfinite(L):
        L = U = 0.0
    choice = -1 if best == qL.size - 1 else best
    return choice, L, U, qL, qU


# ---------------------------------------------------------------------- Level 1: Option-BRTDP
class OptionBRTDP:
    """Belief-DAG interval search (fixed-capacity arrays reused across replans)."""

    def __init__(self) -> None:
        self.ht_k = np.zeros(HT_BG, dtype=np.int64)
        self.ht_i = np.full(HT_BG, -1, dtype=np.int64)
        self.pos = np.zeros((BG_CAP, D_MAX), dtype=np.int64)
        self.v = np.zeros(BG_CAP, dtype=np.int64)
        self.car = np.zeros(BG_CAP, dtype=np.int64)
        self.es = np.zeros((BG_CAP, NE_ACT), dtype=np.int64)
        self.ep = np.zeros((BG_CAP, NE_ACT, D_MAX), dtype=np.int64)
        self.v2 = np.zeros(BG_CAP, dtype=np.int64)
        self.conf = np.zeros(BG_CAP, dtype=np.int64)
        self.ref = np.zeros(BG_CAP, dtype=np.int64)
        self.h = np.zeros(BG_CAP, dtype=np.int64)
        self.L = np.zeros(BG_CAP, dtype=np.float64)
        self.U = np.zeros(BG_CAP, dtype=np.float64)
        self.expd = np.zeros(BG_CAP, dtype=bool)
        self.goal = np.zeros(BG_CAP, dtype=bool)
        self.complete = np.ones(BG_CAP, dtype=np.int64)
        self.u_trunc = np.full(BG_CAP, -np.inf, dtype=np.float64)
        self.o_base = np.zeros(BG_CAP, dtype=np.int64)
        self.o_n = np.zeros(BG_CAP, dtype=np.int64)
        self.hf = np.zeros(BG_CAP, dtype=np.int64)  # horizon-free key (s_phys, conf, ref)
        self.ma_id = np.zeros((BG_CAP, MA_CAP), dtype=np.int64)
        self.ma_n = np.zeros(BG_CAP, dtype=np.int64)
        self.wb = np.zeros(BG_CAP, dtype=np.int64)
        self.node_wv: list = [None] * BG_CAP
        # options (each with <= 2 outcomes)
        self.o_kind = np.zeros(OPT_CAP, dtype=np.int64)
        self.o_first = np.zeros(OPT_CAP, dtype=np.int64)
        self.o_nout = np.zeros(OPT_CAP, dtype=np.int64)
        self.o_p = np.zeros((OPT_CAP, 2), dtype=np.float64)
        self.o_vis = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.o_tau = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.o_r = np.zeros((OPT_CAP, 2), dtype=np.float64)
        self.o_term = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.o_child = np.full((OPT_CAP, 2), -1, dtype=np.int64)
        self.o_lL = np.zeros((OPT_CAP, 2), dtype=np.float64)
        self.o_lU = np.zeros((OPT_CAP, 2), dtype=np.float64)
        self.o_q = np.full(OPT_CAP, -1, dtype=np.int64)
        # lazily allocated outcome states (a child node is allocated only when a trial traverses (o, z))
        self.c_pos = np.zeros((OPT_CAP, 2, D_MAX), dtype=np.int64)
        self.c_v = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_car = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_es = np.zeros((OPT_CAP, 2, NE_ACT), dtype=np.int64)
        self.c_ep = np.zeros((OPT_CAP, 2, NE_ACT, D_MAX), dtype=np.int64)
        self.c_v2 = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_conf = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_ref = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_h = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_pk = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_hf = np.zeros((OPT_CAP, 2), dtype=np.int64)  # horizon-free key of the outcome (cycle test)
        self.c_wb = np.zeros((OPT_CAP, 2), dtype=np.int64)
        self.c_lL = np.zeros((OPT_CAP, 2), dtype=np.float64)  # leaf bounds saved under a TERM_CYCLE prune
        self.c_lU = np.zeros((OPT_CAP, 2), dtype=np.float64)
        self._reopened = False
        self.n_node = 0
        self.n_opt = 0
        self.qt = HypTable()
        # KinWave memo (per planner context)
        self.memo_key = np.zeros(KW_MEMO, dtype=np.int64)
        self.memo_h = np.zeros(KW_MEMO, dtype=np.int64)
        self.memo_w: list = [None] * KW_MEMO
        self.memo_n = 0
        self.memo_ver = -1
        # readings of the last search
        self.trials = 0
        self.expansions = 0
        self.waves = 0
        self.wave_hits = 0
        self.certified = False
        self.root_qL = np.zeros(0)
        self.root_qU = np.zeros(0)
        self.best = -1
        self.kw_cap = KW_CAP
        self.n_brtdp = N_BRTDP
        self.primitive = 0  # 1: primitive_brtdp_no_options_ablation (every option is one primitive step)
        self.b_ep = float(H_DEFAULT)  # failure penalty of the current search (set by search)
        self.root_trunc_first = -1  # trunc_first of the root wave of the last search
        self.cycle_prunes = 0

    def scratch_bytes(self) -> int:
        tot = 0
        for x in (self.ht_k, self.ht_i, self.pos, self.v, self.car, self.es, self.ep, self.v2, self.conf, self.ref,
                  self.h, self.L, self.U, self.expd, self.goal, self.complete, self.u_trunc, self.o_base, self.o_n,
                  self.o_kind, self.o_first, self.o_nout, self.o_p, self.o_vis, self.o_tau, self.o_r, self.o_term, self.o_child,
                  self.o_lL, self.o_lU, self.o_q, self.qt.key, self.qt.kp, self.qt.m, self.qt.act_bound, self.memo_key, self.memo_h,
                  self.hf, self.ma_id, self.ma_n, self.wb, self.c_pos, self.c_v, self.c_car, self.c_es, self.c_ep, self.c_v2,
                  self.c_conf, self.c_ref, self.c_h, self.c_pk, self.c_hf, self.c_wb, self.c_lL, self.c_lU):
            tot += int(x.nbytes)
        return tot

    # ---------------------------------------------------------------- node table
    def _reset(self) -> None:
        self.ht_k[:] = 0
        self.ht_i[:] = -1
        self.node_wv[: self.n_node] = [None] * self.n_node
        self.n_node = 0
        self.n_opt = 0
        self.qt.reset()
        self.trials = 0
        self.expansions = 0
        self.certified = False
        self.cycle_prunes = 0

    def _phys_key(self, ctx: PL.Ctx, nd: tuple) -> np.ndarray:
        return PL.node_key(*nd, int(ctx.d), int(ctx.ne))

    def _bkey(self, pk: int, conf: int, ref: int, h: int) -> int:
        k = mix64(mix64(int(pk) ^ (conf * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)) ^ (ref * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF) ^ (h + 0x51))
        k = k & 0x7FFFFFFFFFFFFFFF
        return k if k != 0 else 1

    def _hfkey(self, pk: int, conf: int, ref: int) -> int:
        """Horizon-free belief key (s_phys, conf, ref): equal keys at different h are the same belief state."""
        return self._bkey(pk, conf, ref, -0x51)

    def _wbkey(self, ctx: PL.Ctx, nd: tuple, r: int, conf: int, ref: int) -> int:
        ent = PL.ent_key(*(x[r : r + 1] for x in nd[2:]), int(ctx.d), int(ctx.ne))
        return self._hfkey(int(ent[0]), conf, ref)

    def _same_wb(self, ctx: PL.Ctx, i: int, nd: tuple, r: int, conf: int, ref: int) -> bool:
        ne, d = int(ctx.ne), int(ctx.d)
        return bool(int(self.conf[i]) == conf and int(self.ref[i]) == ref
                    and int(self.car[i]) == int(nd[2][r]) and int(self.v2[i]) == int(nd[5][r])
                    and np.array_equal(self.es[i, :ne], nd[3][r, :ne])
                    and np.array_equal(self.ep[i, :ne, :d], nd[4][r, :ne, :d]))

    def _dominated_by_anc(self, ctx: PL.Ctx, ma_ids: np.ndarray, ndz: tuple, cz_: int, rz_: int,
                          hfz: int, wbz: int, hz: int) -> bool:
        if bool(np.any(self.hf[ma_ids] == hfz)):
            return True
        if self.primitive:
            return False
        candidates = ma_ids[(self.complete[ma_ids] == 1) & (self.wb[ma_ids] == wbz)]
        if not candidates.size:
            return False
        key = PL.focal_key(ndz[0], ndz[1], int(ctx.d))
        if int(key[0]) == 0:
            return False
        for a in candidates:
            wv = self.node_wv[a]
            if wv is None or not wv.ht_k.size or not self._same_wb(ctx, a, ndz, 0, cz_, rz_):
                continue
            pi = int(PL.ht_lookup(wv.ht_k, wv.ht_i, key)[0])
            if pi >= 0 and int(wv.P_dep[pi]) <= int(self.h[a]) - hz:
                return True
        return False

    def _set_ma(self, i: int, ids: np.ndarray) -> None:
        ancestors = np.unique(ids[ids != i])[:MA_CAP - 1]
        self.ma_id[i, : ancestors.size] = ancestors
        self.ma_id[i, ancestors.size] = i
        self.ma_n[i] = ancestors.size + 1

    def _link_parent(self, ctx: PL.Ctx, c: int, i: int, new: bool) -> None:
        """Intersect incoming parents' must-ancestor sets and include c itself."""
        par = self.ma_id[i, : int(self.ma_n[i])]
        if new:
            self._set_ma(c, par)
            return
        cur = self.ma_id[c, : int(self.ma_n[c])]
        before = cur.size
        self._set_ma(c, np.intersect1d(cur, par))
        if int(self.ma_n[c]) < before and self.expd[c]:
            self._reopen(ctx, c)
            b, n = int(self.o_base[c]), int(self.o_n[c])
            children = self.o_child[b : b + n]
            for child in np.unique(children[children >= 0]):
                self._link_parent(ctx, int(child), c, False)

    def _reopen(self, ctx: PL.Ctx, c: int) -> None:
        """Restore previously dominated outcomes when a new path removes their dominating ancestor."""
        ma = self.ma_id[c, : int(self.ma_n[c])]
        b, n = int(self.o_base[c]), int(self.o_n[c])
        hit = False
        for o in range(b, b + n):
            for z in range(int(self.o_nout[o])):
                if int(self.o_term[o, z]) != TERM_CYCLE:
                    continue
                if self._dominated_by_anc(ctx, ma, self._outcome_nd(o, z), int(self.c_conf[o, z]),
                                          int(self.c_ref[o, z]), int(self.c_hf[o, z]), int(self.c_wb[o, z]),
                                          int(self.c_h[o, z])):
                    continue
                self.o_term[o, z] = TERM_NONE
                self.o_lL[o, z], self.o_lU[o, z] = float(self.c_lL[o, z]), float(self.c_lU[o, z])
                hit = True
        if hit:
            self.U[c] = np.inf
            self._backup(c)
            self._reopened = True

    def _same(self, i: int, nd: tuple, r: int, conf: int, ref: int, h: int) -> bool:
        return bool(int(self.conf[i]) == conf and int(self.ref[i]) == ref and int(self.h[i]) == h
                    and int(self.v[i]) == int(nd[1][r]) and int(self.car[i]) == int(nd[2][r])
                    and int(self.v2[i]) == int(nd[5][r]) and np.array_equal(self.pos[i], nd[0][r])
                    and np.array_equal(self.es[i], nd[3][r]) and np.array_equal(self.ep[i], nd[4][r]))

    def _find_or_alloc(self, ctx: PL.Ctx, nd: tuple, r: int, conf: int, ref: int, h: int, pk: int) -> int:
        key = self._bkey(pk, conf, ref, h)
        mask = HT_BG - 1
        s = key & mask
        for _ in range(HT_BG):
            cur = int(self.ht_k[s])
            if cur == 0:
                break
            if cur == key:
                i = int(self.ht_i[s])
                if self._same(i, nd, r, conf, ref, h):
                    return i
            s = (s + 1) & mask
        if self.n_node >= BG_CAP or int(self.ht_k[s]) != 0:
            return -1
        i = self.n_node
        self.n_node += 1
        self.ht_k[s] = key
        self.ht_i[s] = i
        self.pos[i], self.v[i], self.car[i] = nd[0][r], nd[1][r], nd[2][r]
        self.es[i], self.ep[i], self.v2[i] = nd[3][r], nd[4][r], nd[5][r]
        self.conf[i], self.ref[i], self.h[i] = conf, ref, h
        self.expd[i] = False
        self.goal[i] = False
        self.complete[i] = 1
        self.u_trunc[i] = -np.inf
        self.o_n[i] = 0
        self.hf[i] = self._hfkey(pk, conf, ref)
        self.wb[i] = self._wbkey(ctx, nd, r, conf, ref)
        self.ma_n[i] = 0
        return i

    def _node_nd(self, i: int) -> tuple:
        return (self.pos[i : i + 1].copy(), self.v[i : i + 1].copy(), self.car[i : i + 1].copy(),
                self.es[i : i + 1].copy(), self.ep[i : i + 1].copy(), self.v2[i : i + 1].copy())

    # ---------------------------------------------------------------- level 0 memo
    def _wave(self, ctx: PL.Ctx, ctx_opt: PL.Ctx, nd: tuple, h: int, use_override: bool) -> Wave:
        pk = int(self._phys_key(ctx, nd)[0])
        hit = np.flatnonzero((self.memo_key[: self.memo_n] == pk) & (self.memo_h[: self.memo_n] >= h))
        if hit.size:
            wv = self.memo_w[int(hit[0])]
            self.wave_hits += 1
            if wv.complete or int(self.memo_h[int(hit[0])]) == h:
                return _restrict(wv, h)
        if self.primitive:
            wv = primitive_wave(ctx, ctx_opt, nd, h, use_override)
        else:
            wv = kinwave(ctx, ctx_opt, nd, h, use_override, cap=self.kw_cap)
        self.waves += 1
        slot = self.memo_n if self.memo_n < KW_MEMO else (self.waves % KW_MEMO)
        self.memo_key[slot] = pk
        self.memo_h[slot] = h
        self.memo_w[slot] = wv
        self.memo_n = min(self.memo_n + 1, KW_MEMO)
        return wv

    def clear_memo(self) -> None:
        self.memo_n = 0
        self.memo_w = [None] * KW_MEMO

    # ---------------------------------------------------------------- expansion
    def _q_bounds(self, o: int) -> tuple[float, float]:
        qL = 0.0
        qU = 0.0
        for z in range(int(self.o_nout[o])):
            p = float(self.o_p[o, z])
            c = int(self.o_child[o, z])
            if c >= 0:
                lz, uz = float(self.L[c]), float(self.U[c])
            else:
                lz, uz = float(self.o_lL[o, z]), float(self.o_lU[o, z])
            qL += p * (float(self.o_r[o, z]) + lz)
            qU += p * (float(self.o_r[o, z]) + uz)
        return qL, qU

    def _backup(self, i: int) -> None:
        if not self.expd[i] or self.goal[i]:
            return
        h = int(self.h[i])
        b, n = int(self.o_base[i]), int(self.o_n[i])
        if n == 0:
            lo = hi = v_fail(h, self.b_ep)
        else:
            qs = np.array([self._q_bounds(o) for o in range(b, b + n)], dtype=np.float64)
            lo, hi = float(qs[:, 0].max()), float(qs[:, 1].max())
        if not int(self.complete[i]):
            lo = max(lo, v_fail(h, self.b_ep))
            hi = max(hi, float(self.u_trunc[i]))
        hi = max(hi, lo)
        # monotone interval tightening (BRTDP): L never decreases, U never increases
        self.L[i] = max(float(self.L[i]), lo)
        self.U[i] = min(float(self.U[i]), hi)
        if self.U[i] < self.L[i]:
            self.U[i] = self.L[i]

    def _expand(self, ctx: PL.Ctx, ctx_opt: PL.Ctx, hm: HypModel, i: int, use_override: bool) -> None:
        self.expansions += 1
        h = int(self.h[i])
        nd = self._node_nd(i)
        conf, ref = int(self.conf[i]), int(self.ref[i])
        wv = self._wave(ctx, ctx_opt, nd, h, use_override)
        self.node_wv[i] = wv
        if i == 0:
            self.root_trunc_first = int(wv.trunc_first)
        self.o_base[i] = self.n_opt
        self.complete[i] = wv.complete
        # u_trunc (§2.2.2)
        ut = -np.inf
        if not wv.complete:
            tu = int(wv.tau_unsettled)
            ut = -float(max(tu, 1)) if (0 <= tu <= h) else v_fail(0, self.b_ep)
        n_o = 0
        drop_u = -np.inf
        for k in range(wv.n_opt):
            if self.n_opt >= OPT_CAP:
                drop_u = max(drop_u, -float(wv.tau[k]))
                continue
            o = self.n_opt
            kind = int(wv.kind[k])
            tau = int(wv.tau[k])
            if tau > h or tau < 1:
                continue
            q = -1
            p = 1.0
            two = False
            scheduled = ctx.goal_kind == PL.GK_EVENT and bool(wv.goal_succ[k]) and bool(wv.real_ok[k])
            if (kind == OPT_IX or kind == OPT_DROP) and not scheduled:
                a, kp, kc1, v2 = int(wv.a[k]), int(wv.kp[k]), int(wv.kc1[k]), int(wv.v2[k]) & 0xFF
                mech = int(wv.mech[k])
                hk = int(hyp_key(np.array([a]), np.array([kp]), np.array([kc1]), np.array([v2]))[0])
                if mech == M_SET_V2:
                    evidence_key = np.array([a * (PL.PC + 1) + kp], dtype=np.int64)
                    emp_pos = bool(_in_sorted(evidence_key, hm.v2_pos_keys)[0])
                    emp_neg = bool(_in_sorted(evidence_key, hm.v2_neg_keys)[0])
                else:
                    emp_pos = bool(_in_sorted(np.array([hk]), hm.pos_keys)[0])
                    emp_neg = bool(_in_sorted(np.array([hk]), hm.neg_keys)[0])
                q = self.qt.index(hk, kp, mech, act_bound=bool(hm.act_bound[a, mech])) if hm.use_belief else -1
                if q >= 0 and (ref >> q) & 1:
                    continue  # refuted along this branch
                if emp_neg and not emp_pos:
                    continue  # refuted empirically in this scope
                if not (emp_pos or (q >= 0 and (conf >> q) & 1)):
                    p = p_success(hm, self.qt, a, kp, kc1 - 1, mech, conf, ref)
                    if p <= 0.0:
                        continue
                    two = True
            self.o_kind[o] = kind
            self.o_first[o] = int(wv.first[k])
            self.o_q[o] = q
            nout = 2 if two else 1
            self.o_nout[o] = nout
            self.o_vis[o, :] = 0
            for z in range(nout):
                pz = p if z == 0 else 1.0 - p
                if z == 0:
                    src = wv.succ
                    gz = bool(wv.goal_succ[k])
                    cz_, rz_ = conf | ((1 << q) if (two and q >= 0) else 0), ref
                else:
                    src = wv.fail
                    gz = False
                    cz_, rz_ = conf, ref | ((1 << q) if q >= 0 else 0)
                tz = min(tau, h)
                hz = h - tz
                self.o_p[o, z] = pz
                self.o_tau[o, z] = tz
                self.o_r[o, z] = -float(tz)
                self.o_child[o, z] = -1
                if gz:
                    self.o_term[o, z] = TERM_DONE
                    self.o_lL[o, z] = 0.0
                    self.o_lU[o, z] = 0.0
                    continue
                if hz <= 0:
                    self.o_term[o, z] = TERM_FAIL
                    self.o_lL[o, z] = v_fail(0, self.b_ep)
                    self.o_lU[o, z] = v_fail(0, self.b_ep)
                    continue
                ndz = _nd_one(src, k)
                pkz = int(self._phys_key(ctx, ndz)[0])
                hfz = self._hfkey(pkz, cz_, rz_)
                wbz = self._wbkey(ctx, ndz, 0, cz_, rz_)
                lL, lU = goal_leaf_bounds(ctx, ndz, np.array([hz], dtype=np.int64), self.b_ep)
                self.c_hf[o, z], self.c_wb[o, z] = hfz, wbz
                self.c_lL[o, z], self.c_lU[o, z] = float(lL[0]), float(lU[0])
                if self._dominated_by_anc(ctx, self.ma_id[i, : int(self.ma_n[i])], ndz, cz_, rz_, hfz, wbz, hz):
                    self.o_term[o, z] = TERM_CYCLE
                    self.o_lL[o, z] = v_fail(hz, self.b_ep)
                    self.o_lU[o, z] = v_fail(hz, self.b_ep)
                    self.cycle_prunes += 1
                else:
                    self.o_term[o, z] = TERM_NONE
                    self.o_lL[o, z], self.o_lU[o, z] = float(lL[0]), float(lU[0])
                self.c_pos[o, z], self.c_v[o, z], self.c_car[o, z] = ndz[0][0], ndz[1][0], ndz[2][0]
                self.c_es[o, z], self.c_ep[o, z], self.c_v2[o, z] = ndz[3][0], ndz[4][0], ndz[5][0]
                self.c_conf[o, z], self.c_ref[o, z], self.c_h[o, z], self.c_pk[o, z] = cz_, rz_, hz, pkz
            self.n_opt += 1
            n_o += 1
        if wv.dropped_tau.size:
            drop_u = max(drop_u, -float(wv.dropped_tau.min()))
        self.o_n[i] = n_o
        self.u_trunc[i] = max(ut, drop_u)
        if np.isfinite(drop_u):
            self.complete[i] = 0
        self.expd[i] = True
        self._backup(i)

    def _outcome_nd(self, o: int, z: int) -> tuple:
        return (self.c_pos[o, z : z + 1], self.c_v[o, z : z + 1], self.c_car[o, z : z + 1],
                self.c_es[o, z : z + 1], self.c_ep[o, z : z + 1], self.c_v2[o, z : z + 1])

    def _child(self, ctx: PL.Ctx, i: int, o: int, z: int) -> int:
        """The belief node of outcome (o, z) of node i, allocated on first traversal (-1 when BG_CAP is full)."""
        c = int(self.o_child[o, z])
        if c >= 0:
            return c
        ndz = self._outcome_nd(o, z)
        n_before = self.n_node
        c = self._find_or_alloc(ctx, ndz, 0, int(self.c_conf[o, z]), int(self.c_ref[o, z]), int(self.c_h[o, z]),
                                int(self.c_pk[o, z]))
        if c < 0:
            return -1
        new = self.n_node > n_before
        if new:
            self.L[c], self.U[c] = float(self.o_lL[o, z]), float(self.o_lU[o, z])
        self._link_parent(ctx, c, i, new)
        self.o_child[o, z] = c
        return c

    # ---------------------------------------------------------------- search
    def root_q(self) -> tuple[np.ndarray, np.ndarray]:
        b, n = int(self.o_base[0]), int(self.o_n[0])
        if n == 0:
            return np.zeros(0), np.zeros(0)
        qs = np.array([self._q_bounds(o) for o in range(b, b + n)], dtype=np.float64)
        return qs[:, 0], qs[:, 1]

    def _certified(self) -> bool:
        qL, qU = self.root_q()
        if qL.size == 0:
            return False
        o = int(np.argmax(qL))
        if float(qL[o]) <= v_fail(int(self.h[0]), self.b_ep) + EPS:
            return False
        others = np.delete(qU, o)
        u_comp = float(others.max()) if others.size else -np.inf
        u_chal = u_comp if int(self.complete[0]) else max(float(self.u_trunc[0]), u_comp)
        return bool(qL[o] >= u_chal - EPS)

    def search(self, ctx: PL.Ctx, ctx_opt: PL.Ctx, hm: HypModel, nd0: tuple, h0: int, use_override: bool,
               ver: int, b_ep: float, n_trials: int = -1) -> int:
        """Plan from nd0 with budget h0 and failure penalty b_ep = max(episode budget, h0); returns the first
        primitive action of the chosen root option (-1: none)."""
        self.b_ep = float(max(b_ep, float(h0)))
        if ver != self.memo_ver:
            self.clear_memo()
            self.memo_ver = ver
        self._reset()
        n_trials = self.n_brtdp if n_trials < 0 else int(n_trials)
        pk = int(self._phys_key(ctx, nd0)[0])
        r = self._find_or_alloc(ctx, nd0, 0, 0, 0, int(h0), pk)
        lL, lU = goal_leaf_bounds(ctx, nd0, np.array([h0], dtype=np.int64), self.b_ep)
        self.L[r], self.U[r] = float(lL[0]), float(lU[0])
        self._set_ma(r, np.asarray([r], dtype=np.int64))
        self._expand(ctx, ctx_opt, hm, r, use_override)
        path_n = np.zeros(int(h0) + 2, dtype=np.int64)
        while self.trials < n_trials:
            if self.U[0] - self.L[0] <= EPS or self._certified():
                break
            self.trials += 1
            npth = 0
            i = 0
            while True:
                path_n[npth] = i
                npth += 1
                if not self.expd[i]:
                    self._expand(ctx, ctx_opt, hm, i, use_override)
                    break
                b, n = int(self.o_base[i]), int(self.o_n[i])
                if n == 0:
                    break
                qs = np.array([self._q_bounds(o)[1] for o in range(b, b + n)], dtype=np.float64)
                o = b + int(np.argmax(qs))
                best_z, best_score = -1, 0.0
                for z in range(int(self.o_nout[o])):
                    c = int(self.o_child[o, z])
                    if c >= 0:
                        raw_gap = float(self.o_p[o, z]) * (float(self.U[c]) - float(self.L[c]))
                    elif int(self.o_term[o, z]) == TERM_NONE:
                        raw_gap = float(self.o_p[o, z]) * (float(self.o_lU[o, z]) - float(self.o_lL[o, z]))
                    else:
                        continue
                    if raw_gap <= EPS:
                        continue
                    score = raw_gap / float(1 + self.o_vis[o, z])
                    if score > best_score:
                        best_score, best_z = score, z
                if best_z < 0 or npth >= path_n.size:
                    break
                self.o_vis[o, best_z] += 1
                c = self._child(ctx, i, o, best_z)
                if c < 0:
                    break
                i = c
            for t in range(npth - 1, -1, -1):
                nt = int(path_n[t])
                if self._reopened and self.expd[nt] and not self.goal[nt]:
                    # a reopened cycle may raise U along the trial path: recompute exactly from the children
                    self.U[nt] = np.inf
                self._backup(int(path_n[t]))
            self._reopened = False
        self.certified = self._certified()
        qL, qU = self.root_q()
        self.root_qL, self.root_qU = qL, qU
        if qL.size == 0:
            self.best = -1
            return -1
        if self.certified:
            o = int(np.argmax(qL))
        else:
            o = int(np.lexsort((-qU, -qL))[0])
        self.best = o
        return int(self.o_first[int(self.o_base[0]) + o])

    def best_option(self) -> tuple[int, float, float]:
        """(kind, Q^L, Q^U) of the chosen root option (kind -1 when none)."""
        if self.best < 0:
            return -1, v_fail(0, self.b_ep), v_fail(0, self.b_ep)
        o = int(self.o_base[0]) + self.best
        return int(self.o_kind[o]), float(self.root_qL[self.best]), float(self.root_qU[self.best])


def _restrict(wv: Wave, h: int) -> Wave:
    """A memoized complete wave reused at a smaller budget: options with tau > h are dropped."""
    keep = np.flatnonzero(wv.tau <= h)
    if keep.size == wv.n_opt:
        return wv
    out = Wave()
    out.n_pose, out.complete, out.tau_unsettled, out.poses = wv.n_pose, wv.complete, wv.tau_unsettled, wv.poses
    out.ht_k, out.ht_i, out.P_dep = wv.ht_k, wv.ht_i, wv.P_dep
    out.n_opt = int(keep.size)
    out.kind, out.first, out.tau, out.a, out.kp = wv.kind[keep], wv.first[keep], wv.tau[keep], wv.a[keep], wv.kp[keep]
    out.kc1, out.v2, out.mech, out.real_ok = wv.kc1[keep], wv.v2[keep], wv.mech[keep], wv.real_ok[keep]
    out.goal_succ = wv.goal_succ[keep]
    out.succ = tuple(x[keep] for x in wv.succ)
    out.fail = tuple(x[keep] for x in wv.fail)
    out.dropped_tau = wv.dropped_tau
    out.trunc_first = wv.trunc_first
    return out


def primitive_wave(ctx: PL.Ctx, ctx_opt: PL.Ctx, nd0: tuple, h: int, use_override: bool) -> Wave:
    """primitive_brtdp_no_options_ablation: every option is a single primitive step (tau = 1). As in KinWave, an
    untested guard context that the real model rejects but the optimistic model (ctx_opt) predicts to change an
    entity becomes a 2-outcome OPT_IX / OPT_DROP row (real_ok = False)."""
    d, ne, na = int(ctx.d), int(ctx.ne), int(ctx.na)
    w = Wave()
    if na == 0 or h <= 0:
        return w
    nd1, _, valid, _, app_k, app_ok = PL.successors(ctx, nd0, use_override)
    a_r = np.arange(na, dtype=np.int64)
    ndr = _nd_rows(nd0, np.zeros(na, dtype=np.int64))
    pose_c, ent_c, _ = _changed(ndr, nd1, d, ne)
    gx = _row_goal(ctx, nd1, a_r, app_k, app_ok)
    rows = np.flatnonzero(valid & (pose_c | ent_c | gx))
    succ = _nd_rows(nd1, rows)
    real = np.ones(rows.size, dtype=bool)
    g_all = gx.copy()
    ent_all = ent_c.copy()
    kp_all = app_k.copy()
    if ctx_opt is not None:
        cand = np.flatnonzero(valid & ~ent_c & ~pose_c & ~gx & (app_k >= 0))
        if cand.size:
            nd2, _, val2, _, ak2, ok2 = PL.successors(ctx_opt, nd0, use_override)
            pc2, ec2, _ = _changed(ndr, nd2, d, ne)
            gx2 = PL.is_goal(ctx_opt, nd2)
            opt = cand[val2[cand] & ec2[cand]]
            if opt.size:
                rows = np.concatenate([rows, opt])
                succ = tuple(np.concatenate([x, y[opt]], axis=0) for x, y in zip(succ, nd2))
                real = np.concatenate([real, np.zeros(opt.size, dtype=bool)])
                g_all[opt] = gx2[opt]
                ent_all[opt] = True
                kp_all[opt] = app_k[opt]
    k = int(rows.size)
    w.n_opt = k
    gk = g_all[rows]
    ek = ent_all[rows]
    w.kind = np.where(gk, OPT_GOAL, np.where(ek, OPT_IX, OPT_PUSH)).astype(np.int64)
    car0 = int(nd0[2][0])
    drop = ek & (succ[2] < 0) & (car0 >= 0)
    w.kind = np.where(drop & ~gk, OPT_DROP, w.kind)
    w.first = a_r[rows].copy()
    w.tau = np.ones(k, dtype=np.int64)
    w.a = np.where(ek, a_r[rows], -1)
    w.kp = np.where(ek, kp_all[rows], -1)
    w.kc1 = np.full(k, (int(nd0[3][0][car0]) if car0 >= 0 else -1) + 1, dtype=np.int64)
    w.v2 = np.full(k, int(nd0[5][0]) & 0xFF, dtype=np.int64)
    w.mech = np.array([_mech_of(int(w.kind[t]), ndr, succ, int(rows[t]), t, bool(gk[t])) for t in range(k)],
                      dtype=np.int64)
    w.real_ok = real
    w.goal_succ = gk.copy()
    # pure motion rows are deterministic primitive options (kind OPT_PUSH slot reused as "move")
    mv = ~ek & ~gk
    w.a = np.where(mv, -1, w.a)
    w.succ = succ
    w.fail = _nd_rows(ndr, rows)
    w.complete = 1
    w.dropped_tau = np.zeros(0, dtype=np.int64)
    w.poses = 1
    return w


# ---------------------------------------------------------------------- exploration query (XT_FREE / XT_ANY / XT_NOVEL / XT_IX)
def explore_bfs(ctx: PL.Ctx, nd0: tuple, mode: int, legal: np.ndarray, use_override: bool,
                cap: int = EXPLORE_CAP) -> tuple[int, int]:
    """Exact breadth-first search over the learned model (all valid non-terminal rows) to the nearest node that
    satisfies the exploration predicate of `mode`; returns (first action or -1, nodes expanded)."""
    d, ne, na = int(ctx.d), int(ctx.ne), int(ctx.na)
    if na == 0:
        return -1, 0
    tk = np.zeros(int(2 ** np.ceil(np.log2(4 * cap))), dtype=np.int64)
    ti = np.full(tk.size, -1, dtype=np.int64)
    k0 = PL.node_key(*nd0, d, ne)
    PL.ht_find_insert(tk, ti, k0, np.zeros(1, dtype=np.int64), insert=True)
    front = nd0
    first = np.full(1, -1, dtype=np.int64)
    n = 1
    expanded = 0
    base_ok = np.ones(na, dtype=bool)
    if ctx.commit.size:
        base_ok &= ~ctx.commit[:na]
    if ctx.forbid.size:
        base_ok &= ~ctx.forbid[:na]
    keep_carry = mode != PL.XT_IX or int(ctx.ix_pref_k) != -1 or bool(ctx.ix_floor)
    while front[0].shape[0] and expanded < cap:
        B = front[0].shape[0]
        expanded += B
        nd1, _, valid, nov, _, _ = PL.successors(ctx, front, use_override)
        src = np.repeat(np.arange(B, dtype=np.int64), na)
        a_r = np.tile(np.arange(na, dtype=np.int64), B)
        ok = valid & np.tile(base_ok, B)
        if keep_carry:
            ok &= nd1[2] == front[2][src]
        if first[0] < 0 and B == 1 and np.all(first < 0):
            ok &= np.tile(legal[:na], B)
        keys = PL.node_key(*nd1, d, ne)
        fr = np.where(first[src] >= 0, first[src], a_r)
        par = PL.node_key(*_nd_rows(front, src), d, ne)
        cand = np.flatnonzero(ok & (keys != par))
        if cand.size == 0:
            break
        sub = _nd_rows(nd1, cand)
        hits = _explore_hits(ctx, sub, nov[cand], mode)
        if hits.any():
            return int(fr[cand[int(np.flatnonzero(hits)[0])]]), expanded
        idx, is_new, m = PL.ht_claim(tk, ti, keys[cand], n, tk.size // 2 - n)
        nw = np.flatnonzero(is_new)
        if nw.size == 0:
            break
        rows = cand[nw]
        n += int(nw.size)
        front = _nd_rows(nd1, rows)
        first = fr[rows]
    return -1, expanded


def _explore_hits(ctx: PL.Ctx, sub_nd: tuple, nov_sub: np.ndarray, mode: int) -> np.ndarray:
    if mode == PL.XT_NOVEL:
        return nov_sub
    if mode == PL.XT_IX:
        return PL.ix_untried(ctx, sub_nd)
    if mode == PL.XT_FREE:
        return PL.unattempted(ctx, sub_nd[0], sub_nd[1]) & PL.free_pose(ctx, sub_nd[0], sub_nd[4])
    return PL.unattempted(ctx, sub_nd[0], sub_nd[1])
