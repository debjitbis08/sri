"""Role B: pre-action interaction contexts, primary-state effect signatures and their application.

Roles of an action instance (integer indices into the entity table):
  0 = focal, 1 = patient (arg0, or the entity at the action locus), 2 = arg1, 3 = inventory entity.
The locus of a 0-arg action is `focal_pos + d`, where `d` is the action's own learned displacement for
the current focal ego code, or else the learned facing vector of an oriented mover.

Primary-state deltas are expressed relative to roles. Intrinsic mutation counts only changes to an
entity's own (X_disc, X_cont, alive) coordinates; derived geometry is never part of a delta, and
functional pointer reassignment R_obs[r, a, x->y] counts only the source `a`.

Effect signature codes (per role):
  move: 0 none, 1 translate by locus vector, 2 leave grid, 3 placed at locus, 4 placed at focal cell,
        5 translate by raw vector, 6 vanish
Endpoint codes for edge ops: 0..3 role; 16 + rho * R_MAX + r = r-neighbour of role rho; -1 other.
"""

from __future__ import annotations

import numpy as np

from .state import A_MAX, C_MAX, D_MAX, L_MAX, R_MAX, Obs, Scope, hash_ints

N_ROLES = 4
H_MAX = 16  # silent-interaction history codes per scope
DESC_MAX = 192  # V1/V2 candidate descriptors per scope

# descriptor types
D_ATTR_EQ, D_SHARE_NB, D_EDGE, D_HAS_OUT, D_EXISTS, D_WITNESS, D_BEYOND, D_CONST = 0, 1, 2, 3, 4, 5, 6, 7
D_HIST, D_HIST_P, D_INBOX = 10, 11, 12


class PState:
    """Mutable primary state used for planning (copies of the observation arrays + latent/history bits)."""

    __slots__ = ("n", "ids", "focal", "xd", "haspos", "pos", "dims", "cv", "hascv", "E", "hist", "histp", "scope", "occ")

    def copy(self) -> "PState":
        q = PState()
        q.occ = None
        q.n, q.ids, q.focal, q.dims, q.scope = self.n, self.ids, self.focal, self.dims, self.scope
        q.xd = self.xd.copy()
        q.haspos = self.haspos.copy()
        q.pos = self.pos.copy()
        q.cv = self.cv.copy()
        q.hascv = self.hascv.copy()
        q.E = self.E.copy()
        q.hist = self.hist.copy()
        q.histp = self.histp.copy()
        return q

    def key(self) -> bytes:
        e = self.E[np.lexsort(self.E.T[::-1])] if self.E.shape[0] > 1 else self.E
        return b"".join((self.xd.tobytes(), self.haspos.tobytes(), self.pos.tobytes(), np.round(self.cv, 3).tobytes(),
                         e.tobytes(), self.hist.tobytes(), self.histp.tobytes()))


def pstate_from_obs(o: Obs, hist: np.ndarray, histp: np.ndarray) -> PState:
    q = PState()
    q.occ = None
    q.n, q.ids, q.focal, q.dims, q.scope = o.n, o.ids, o.focal, o.dims, o.scope
    q.xd, q.haspos, q.pos, q.cv, q.hascv = o.xd.copy(), o.haspos.copy(), o.pos.copy(), o.cv.copy(), o.hascv.copy()
    q.E = o.E.copy()
    q.hist = hist.copy()
    q.histp = histp.copy()
    return q


# ----------------------------------------------------------------------------- geometry & roles


def occ_map(ps) -> dict:
    """Cell -> first non-focal entity index (integer-keyed hash table over packed coordinates)."""
    m = ps.occ
    if m is None:
        m = {}
        for i in np.flatnonzero(ps.haspos == 1).tolist():
            if i == ps.focal:
                continue
            k = ps.pos[i, : ps.dims].tobytes()
            if k not in m:
                m[k] = i
        ps.occ = m
    return m


def cell_entity(ps, cell: np.ndarray, exclude: int = -1) -> int:
    if ps.dims == 0:
        return -1
    e = occ_map(ps).get(np.asarray(cell[: ps.dims], dtype=np.int64).tobytes(), -1)
    return -1 if e == exclude else e


def possession_rels(sc: Scope) -> np.ndarray:
    """Relations only the focal entity has ever been a source of (possession-like)."""
    m = np.zeros(R_MAX, dtype=bool)
    m[: min(sc.rels.n, R_MAX)] = sc.rel_multi[: min(sc.rels.n, R_MAX)] == 0
    return m


def inventory_entity(ps, poss: np.ndarray) -> int:
    f = ps.focal
    if f < 0:
        return -1
    if ps.E.shape[0]:
        sel = (ps.E[:, 0] == f) & poss[np.clip(ps.E[:, 1], 0, R_MAX - 1)]
        hit = np.flatnonzero(sel)
        if hit.size:
            return int(ps.E[hit[0], 2])
    if ps.dims > 0 and ps.haspos[f] == 1:
        off = np.flatnonzero(ps.haspos == 0)
        off = off[off != f]
        if off.size:
            return int(off[0])
    return -1


def neighbour(ps, rho_ent: int, r: int) -> int:
    if rho_ent < 0 or ps.E.shape[0] == 0:
        return -1
    hit = np.flatnonzero((ps.E[:, 0] == rho_ent) & (ps.E[:, 1] == r))
    return int(ps.E[hit[0], 2]) if hit.size else -1


def ego_slot(ps, sc: Scope, *, register: bool = False) -> int:
    if ps.focal < 0:
        return 0
    h = hash_ints(ps.xd[ps.focal])
    return sc.egos.add(h) if register else sc.egos.find(h)


ROLE_W = 12  # [f, p, q, h, occ, beyond, has_locus, lx, ly, lz, vx, vy] (vz folded below)


def roles_for(ps, sc: Scope, arow: np.ndarray, poss: np.ndarray, unary: np.ndarray | None = None) -> np.ndarray:
    """Integer role record for action row (act_slot, arg0, arg1).

    `unary[a]` marks 0-arg actions learned to change only the focal ego code (no locus)."""
    out = np.full(6 + 2 * D_MAX + 1, -1, dtype=np.int64)
    out[0] = ps.focal
    out[2] = arow[2] if arow[2] >= 0 else -1
    out[3] = inventory_entity(ps, poss)
    out[4], out[5], out[6] = 0, 0, 0
    act = int(arow[0])
    if arow[1] >= 0:
        out[1] = arow[1]
        out[4] = 1
    elif unary is not None and 0 <= act < unary.size and unary[act]:
        out[4] = 2  # ego-only action: no locus
    elif ps.dims > 0 and ps.focal >= 0 and ps.haspos[ps.focal] == 1:
        eg = ego_slot(ps, sc)
        d = sc.act_disp(act, eg, ps.dims) if eg >= 0 else None
        if d is None and eg >= 0:
            d = sc.face_vec(eg, ps.dims)
        if d is not None and np.any(d != 0):
            loc = ps.pos[ps.focal, : ps.dims] + d
            p = cell_entity(ps, loc, exclude=ps.focal)
            out[1] = p
            out[4] = int(p >= 0)
            out[5] = int(cell_entity(ps, loc + d, exclude=ps.focal) >= 0)
            out[6] = 1
            out[7 : 7 + ps.dims] = loc
            out[7 + D_MAX : 7 + D_MAX + ps.dims] = d
        else:
            out[4] = 2  # locus undefined (kinematics of this ego not yet observed): its own context
    if out[3] == out[1]:
        out[3] = -1
    return out


def in_bbox(sc: Scope, cell: np.ndarray, dims: int) -> int:
    if sc.bbox_set == 0:
        return 1
    return int(np.all(cell[:dims] >= sc.bbox[0, :dims]) and np.all(cell[:dims] <= sc.bbox[1, :dims]))


# ----------------------------------------------------------------------------- V1/V2 descriptor candidates


class DescriptorTable:
    """Per-scope candidate predicate table: rows [type, a, b, c] (integer matrix-contraction descriptors)."""

    def __init__(self) -> None:
        self.rows = np.zeros((DESC_MAX, 4), dtype=np.int64)
        self.n = 0

    def add(self, t: int, a: int, b: int, c: int) -> int:
        if self.n:
            hit = np.flatnonzero(np.all(self.rows[: self.n] == np.array([t, a, b, c]), axis=1))
            if hit.size:
                return int(hit[0])
        if self.n >= DESC_MAX:
            return -1
        self.rows[self.n] = (t, a, b, c)
        self.n += 1
        return self.n - 1

    def refresh(self, sc: Scope, n_hist: int) -> None:
        na, nr = min(sc.attrs.n, A_MAX), min(sc.rels.n, R_MAX)
        for a, b in ((1, 3), (1, 2), (0, 1), (2, 3)):
            for k in range(na):
                self.add(D_ATTR_EQ, a, b, k)
            self.add(D_WITNESS, a, b, 0)
        for r in range(nr):
            for a, b in ((0, 1), (0, 2), (1, 3)):
                self.add(D_SHARE_NB, a, b, r)
            for a, b in ((0, 1), (0, 2), (1, 2)):
                self.add(D_EDGE, a, b, r)
            self.add(D_HAS_OUT, 0, r, 0)
            self.add(D_HAS_OUT, 1, r, 0)
        for a in (1, 2, 3):
            self.add(D_EXISTS, a, 0, 0)
        self.add(D_BEYOND, 0, 0, 0)
        self.add(D_INBOX, 0, 0, 0)
        for c in range(min(n_hist, H_MAX)):
            self.add(D_HIST, c, 0, 0)
            self.add(D_HIST_P, c, 0, 0)

    def add_consts(self, ps, rr: np.ndarray) -> None:
        for rho in (1, 2, 3):
            e = int(rr[rho])
            if e < 0:
                continue
            for k in np.flatnonzero(ps.xd[e] >= 0).tolist():
                if self.n < DESC_MAX - 8:
                    self.add(D_CONST, rho, k, int(ps.xd[e, k]))

    def evaluate(self, ps, sc: Scope, rr: np.ndarray) -> np.ndarray:
        out = np.zeros(DESC_MAX, dtype=np.uint8)
        ent = rr[:4]
        E = ps.E
        for j in range(self.n):
            t, a, b, c = (int(x) for x in self.rows[j])
            v = 0
            if t == D_ATTR_EQ:
                ea, eb = ent[a], ent[b]
                v = int(ea >= 0 and eb >= 0 and ea != eb and ps.xd[ea, c] >= 0 and ps.xd[ea, c] == ps.xd[eb, c])
            elif t == D_WITNESS:
                ea, eb = ent[a], ent[b]
                if ea >= 0 and eb >= 0 and ea != eb:
                    xa, xb = ps.xd[ea], ps.xd[eb]
                    m = (xa >= 0) & (xa == xb)
                    nk = int(np.sum((xa >= 0) & (xb >= 0)))
                    v = int(m.any() and int(m.sum()) < nk)  # share some but not all attribute values
            elif t == D_SHARE_NB:
                ea, eb = ent[a], ent[b]
                if ea >= 0 and eb >= 0 and E.shape[0]:
                    na_ = E[(E[:, 0] == ea) & (E[:, 1] == c), 2]
                    nb_ = E[(E[:, 0] == eb) & (E[:, 1] == c), 2]
                    v = int(np.intersect1d(na_, nb_).size > 0 or np.any(na_ == eb) or np.any(nb_ == ea))
            elif t == D_EDGE:
                ea, eb = ent[a], ent[b]
                v = int(ea >= 0 and eb >= 0 and E.shape[0] > 0 and bool(np.any((E[:, 0] == ea) & (E[:, 1] == c) & (E[:, 2] == eb))))
            elif t == D_HAS_OUT:
                ea = ent[a]
                v = int(ea >= 0 and E.shape[0] > 0 and bool(np.any((E[:, 0] == ea) & (E[:, 1] == b))))
            elif t == D_EXISTS:
                v = int(ent[a] >= 0)
            elif t == D_BEYOND:
                v = int(rr[5] == 1)
            elif t == D_INBOX:
                v = in_bbox(sc, rr[7 : 7 + D_MAX], ps.dims) if rr[6] == 1 else 1
            elif t == D_CONST:
                ea = ent[a]
                v = int(ea >= 0 and ps.xd[ea, b] == c)
            elif t == D_HIST:
                v = int(ps.hist[a] > 0) if a < ps.hist.size else 0
            elif t == D_HIST_P:
                e = ent[1]
                v = int(e >= 0 and a < ps.histp.shape[0] and ps.histp[a, e] > 0)
            out[j] = v
        return out


# ----------------------------------------------------------------------------- delta extraction


def _role_index(rr: np.ndarray, e: int) -> int:
    for rho in range(N_ROLES):
        if rr[rho] == e and e >= 0:
            return rho
    return -1


def _endpoint_code(ps, rr: np.ndarray, e: int) -> int:
    rho = _role_index(rr, e)
    if rho >= 0:
        return rho
    if ps.E.shape[0]:
        for rho in range(N_ROLES):
            src = int(rr[rho])
            if src < 0:
                continue
            hit = np.flatnonzero((ps.E[:, 0] == src) & (ps.E[:, 2] == e))
            if hit.size:
                return 16 + rho * R_MAX + int(ps.E[hit[0], 1])
    return -1


def decode_endpoint(ps, rr: np.ndarray, code: int) -> int:
    if 0 <= code < N_ROLES:
        return int(rr[code])
    if code >= 16:
        rho, r = (code - 16) // R_MAX, (code - 16) % R_MAX
        return neighbour(ps, int(rr[rho]), r)
    return -1


def cv_key(cv: np.ndarray, ctx: np.ndarray) -> int:
    """Key of a continuous-attribute value map: old values + attributes of the second argument."""
    return hash_ints(np.concatenate([np.round(cv * 1000).astype(np.int64), [-99], ctx.astype(np.int64)]))


class Delta:
    """Observed primary-state change of one transition, relative to roles."""

    __slots__ = ("sig", "mv", "raw", "attr", "cv", "eops", "other", "empty", "n_changed")


def extract_delta(o: Obs, o2: Obs, rr: np.ndarray, reward: float) -> Delta:
    dl = Delta()
    mv = np.zeros(N_ROLES, dtype=np.int64)
    raw = np.zeros((N_ROLES, D_MAX), dtype=np.int64)
    attr: list[tuple[int, int, int, int]] = []  # (rho, k, old, new)
    cvch: list[tuple[int, int]] = []  # (rho, i2)
    other = 0
    changed = 0
    pos_in2 = np.searchsorted(o2.ids, o.ids)
    pos_in2 = np.clip(pos_in2, 0, max(0, o2.n - 1))
    present = (o2.n > 0) & (o2.ids[pos_in2] == o.ids) if o2.n else np.zeros(o.n, dtype=bool)
    lv = rr[7 + D_MAX : 7 + D_MAX + max(1, o.dims)]
    loc = rr[7 : 7 + max(1, o.dims)]
    for i in range(o.n):
        rho = _role_index(rr, i)
        if not present[i]:
            changed += 1
            if rho >= 0:
                mv[rho] = 6
            else:
                other = 1
            continue
        j = int(pos_in2[i])
        ent_changed = False
        m = 0
        if o.dims > 0:
            hp0, hp1 = int(o.haspos[i]), int(o2.haspos[j])
            if hp0 == 1 and hp1 == 1:
                d = o2.pos[j, : o.dims] - o.pos[i, : o.dims]
                if np.any(d != 0):
                    m = 1 if (rr[6] == 1 and np.array_equal(d, lv[: o.dims])) else 5
                    if m == 5 and rho >= 0:
                        raw[rho, : o.dims] = d
            elif hp0 == 1 and hp1 == 0:
                m = 2
            elif hp0 == 0 and hp1 == 1:
                if rr[6] == 1 and np.array_equal(o2.pos[j, : o.dims], loc[: o.dims]):
                    m = 3
                elif o.focal >= 0 and np.array_equal(o2.pos[j, : o.dims], o.pos[o.focal, : o.dims]):
                    m = 4
                else:
                    m = 5
        if m:
            ent_changed = True
            if rho >= 0:
                mv[rho] = m
        dk = np.flatnonzero(o.xd[i] != o2.xd[j])
        for k in dk.tolist():
            ent_changed = True
            if rho >= 0:
                attr.append((rho, k, int(o.xd[i, k]), int(o2.xd[j, k])))
        if np.any(np.abs(o.cv[i] - o2.cv[j]) > 1e-6):
            ent_changed = True
            if rho >= 0:
                cvch.append((rho, j))
        if ent_changed:
            changed += 1
            if rho < 0:
                other = 1
    # edges, re-indexed into the pre-state entity table
    map2to1 = np.full(o2.n, -1, dtype=np.int64)
    map2to1[pos_in2[present]] = np.flatnonzero(present)
    e1 = o.E
    e2 = o2.E.copy()
    if e2.shape[0]:
        e2[:, 0] = map2to1[e2[:, 0]]
        e2[:, 2] = map2to1[e2[:, 2]]
    k1 = set(map(tuple, e1.tolist()))
    k2 = set(map(tuple, e2.tolist()))
    eops: list[tuple[int, int, int, int]] = []
    for (s, r, d) in sorted(k2 - k1):
        eops.append((1, _endpoint_code(o, rr, s) if s >= 0 else -1, r, _endpoint_code(o, rr, d) if d >= 0 else -1))
    for (s, r, d) in sorted(k1 - k2):
        eops.append((-1, _endpoint_code(o, rr, s), r, _endpoint_code(o, rr, d)))
    if eops:
        changed += 1
    # pointer reassignment: only the source of a retargeted functional edge mutates; endpoints that
    # merely lose/gain an incoming pointer are not counted (they are not role-relative changes here).
    sig: list[int] = mv.tolist() + [-1]
    sig += sorted(rho * A_MAX + k for rho, k, _, _ in attr) + [-2]
    sig += sorted(rho for rho, _ in cvch) + [-3]
    sig += sorted(op * 1_000_000 + (s + 2) * 10_000 + r * 100 + (d + 2) for op, s, r, d in eops) + [-4]
    empty = changed == 0
    if empty and reward > 1e-9:
        sig += [7]
    sig += [other]
    for rho in range(N_ROLES):
        if mv[rho] == 5:
            sig += raw[rho].tolist()
    dl.sig = hash_ints(np.asarray(sig, dtype=np.int64))
    dl.mv, dl.raw, dl.attr, dl.other = mv, raw, attr, other
    q2 = int(rr[2])
    ctx = o.xd[q2] if q2 >= 0 else np.full(1, -1, dtype=np.int64)
    dl.cv = [(rho, o2.cv[j].copy(), o.cv[int(rr[rho])].copy(), ctx.copy()) for rho, j in cvch]
    dl.eops = eops
    dl.empty = bool(empty and reward <= 1e-9)
    dl.n_changed = changed
    return dl


def primary_support(dl: Delta) -> int:
    """||Delta X_primary||_0 over roles: number of role entities with intrinsic change."""
    ch = np.zeros(N_ROLES, dtype=bool)
    ch |= dl.mv != 0
    for rho, _, _, _ in dl.attr:
        ch[rho] = True
    for rho, _, _, _ in dl.cv:
        ch[rho] = True
    for op, s, r, d in dl.eops:
        if 0 <= s < N_ROLES:
            ch[s] = True
    return int(ch.sum())


# ----------------------------------------------------------------------------- effect bank

S_MAX = 224  # bank slots; the top of the core's slot range holds skill initiation slots
K_MAX = 512


class EffectBank:
    """Interaction contexts (kappa) and their effect slots, as flat integer tables."""

    def __init__(self) -> None:
        # kappa: [scope, act, occ, proto_p, proto_q, n_try, n_fail, n_term, n_slots]
        self.kap = np.zeros((K_MAX, 9), dtype=np.int64)
        self.nk = 0
        # slot: [kappa, sig_hash, n_pos, n_neg, n_term_fail, support, reward_x1000_sum]
        self.slot = np.zeros((S_MAX, 7), dtype=np.int64)
        self.ns = 0
        self.mv = np.zeros((S_MAX, N_ROLES), dtype=np.int64)
        self.raw = np.zeros((S_MAX, N_ROLES, D_MAX), dtype=np.int64)
        self.amask = np.zeros((S_MAX, N_ROLES, A_MAX), dtype=np.uint8)
        self.cvmask = np.zeros((S_MAX, N_ROLES), dtype=np.uint8)
        self.vmap = np.zeros((0, 6), dtype=np.int64)  # slot, rho, k, old, new, count
        self.cvkey = np.zeros((0, 3), dtype=np.int64)  # slot, rho, hash(old cv)
        self.cvnew = np.zeros((0, C_MAX), dtype=np.float32)
        self.cvdel = np.zeros((S_MAX, N_ROLES, C_MAX), dtype=np.float32)
        self.cvdel_ok = np.zeros((S_MAX, N_ROLES), dtype=np.int64)  # 1 consistent delta, -1 inconsistent
        self.eops = np.zeros((0, 5), dtype=np.int64)  # slot, op, s_code, r, d_code
        # constant continuous delta per (slot, role, second-argument attributes)
        self.cvctx_key = np.zeros(0, dtype=np.int64)
        self.cvctx_del = np.zeros((0, C_MAX), dtype=np.float32)
        self.cvctx_ok = np.zeros(0, dtype=np.int64)

    # -- kappa
    def kappa(self, scope: int, act: int, occ: int, pp: int, pq: int, *, create: bool) -> int:
        if self.nk:
            hit = np.flatnonzero(np.all(self.kap[: self.nk, :5] == np.array([scope, act, occ, pp, pq]), axis=1))
            if hit.size:
                return int(hit[0])
        if not create or self.nk >= K_MAX:
            return -1
        self.kap[self.nk, :5] = (scope, act, occ, pp, pq)
        self.nk += 1
        return self.nk - 1

    def slots_of(self, k: int) -> np.ndarray:
        if k < 0:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(self.slot[: self.ns, 0] == k)

    def match_slot(self, k: int, sig: int) -> int:
        hit = np.flatnonzero((self.slot[: self.ns, 0] == k) & (self.slot[: self.ns, 1] == sig))
        return int(hit[0]) if hit.size else -1

    def new_slot(self, k: int, dl: Delta) -> int:
        if self.ns >= S_MAX:
            return -1
        s = self.ns
        self.ns += 1
        self.slot[s] = (k, dl.sig, 0, 0, 0, primary_support(dl), 0)
        self.mv[s] = dl.mv
        self.raw[s] = dl.raw
        for rho, kk, _, _ in dl.attr:
            self.amask[s, rho, kk] = 1
        for rho, _, _, _ in dl.cv:
            self.cvmask[s, rho] = 1
        for op, sc_, r, dc in dl.eops:
            self.eops = np.vstack([self.eops, np.array([[s, op, sc_, r, dc]], dtype=np.int64)])
        self.kap[k, 8] += 1
        return s

    def record_positive(self, s: int, dl: Delta, reward: float) -> None:
        self.slot[s, 2] += 1
        self.slot[s, 6] += int(round(reward * 1000))
        for rho, kk, old, new in dl.attr:
            hit = np.flatnonzero((self.vmap[:, 0] == s) & (self.vmap[:, 1] == rho) & (self.vmap[:, 2] == kk) & (self.vmap[:, 3] == old))
            if hit.size:
                if self.vmap[hit[0], 4] == new:
                    self.vmap[hit[0], 5] += 1
                else:
                    self.vmap[hit[0], 4:6] = (new, 1)
            else:
                self.vmap = np.vstack([self.vmap, np.array([[s, rho, kk, old, new, 1]], dtype=np.int64)])
        for rho, new_cv, old_cv, ctx in dl.cv:
            hk = cv_key(old_cv, ctx)
            hit = np.flatnonzero((self.cvkey[:, 0] == s) & (self.cvkey[:, 1] == rho) & (self.cvkey[:, 2] == hk))
            if hit.size:
                self.cvnew[hit[0]] = new_cv
            else:
                self.cvkey = np.vstack([self.cvkey, np.array([[s, rho, hk]], dtype=np.int64)])
                self.cvnew = np.vstack([self.cvnew, new_cv[None, :]])
            d = (new_cv - old_cv).astype(np.float32)
            ck = hash_ints(np.concatenate([[s, rho], ctx.astype(np.int64)]))
            hit2 = np.flatnonzero(self.cvctx_key == ck)
            if hit2.size == 0:
                self.cvctx_key = np.append(self.cvctx_key, ck)
                self.cvctx_del = np.vstack([self.cvctx_del, d[None, :]])
                self.cvctx_ok = np.append(self.cvctx_ok, 1)
            elif np.any(np.abs(self.cvctx_del[hit2[0]] - d) > 1e-4):
                self.cvctx_ok[hit2[0]] = 0
            if self.cvdel_ok[s, rho] == 0:
                self.cvdel[s, rho] = d
                self.cvdel_ok[s, rho] = 1
            elif self.cvdel_ok[s, rho] == 1 and np.any(np.abs(self.cvdel[s, rho] - d) > 1e-4):
                self.cvdel_ok[s, rho] = -1

    # -- application
    def value_after(self, s: int, rho: int, k: int, old: int) -> tuple[int, bool]:
        rows = self.vmap[(self.vmap[:, 0] == s) & (self.vmap[:, 1] == rho) & (self.vmap[:, 2] == k)]
        if rows.shape[0] == 0:
            return old, False
        hit = rows[rows[:, 3] == old]
        if hit.shape[0]:
            return int(hit[0, 4]), True
        news = np.unique(rows[:, 4])
        if news.size == 1:
            return int(news[0]), True
        return old, False

    def apply(self, ps: PState, s: int, rr: np.ndarray) -> tuple[PState, int]:
        """Apply slot `s` effect to a copy of `ps`; returns (new state, n_uncertain)."""
        q = ps.copy()
        unc = 0
        dims = ps.dims
        lv = rr[7 + D_MAX : 7 + D_MAX + max(1, dims)]
        loc = rr[7 : 7 + max(1, dims)]
        for rho in range(N_ROLES):
            e = int(rr[rho])
            m = int(self.mv[s, rho])
            if e < 0:
                if m or self.amask[s, rho].any() or self.cvmask[s, rho]:
                    unc += 1
                continue
            if m == 1 and dims:
                q.pos[e, :dims] = ps.pos[e, :dims] + lv[:dims]
            elif m == 2:
                q.haspos[e] = 0
            elif m == 3 and dims:
                q.haspos[e] = 1
                q.pos[e, :dims] = loc[:dims]
            elif m == 4 and dims and ps.focal >= 0:
                q.haspos[e] = 1
                q.pos[e, :dims] = ps.pos[ps.focal, :dims]
            elif m == 5 and dims:
                q.pos[e, :dims] = ps.pos[e, :dims] + self.raw[s, rho, :dims]
            elif m == 6:
                q.haspos[e] = 0
            for k in np.flatnonzero(self.amask[s, rho]).tolist():
                nv, ok = self.value_after(s, rho, k, int(ps.xd[e, k]))
                q.xd[e, k] = nv
                unc += int(not ok)
            if self.cvmask[s, rho]:
                q2 = int(rr[2])
                hk = cv_key(ps.cv[e], ps.xd[q2] if q2 >= 0 else np.full(1, -1, dtype=np.int64))
                hit = np.flatnonzero((self.cvkey[:, 0] == s) & (self.cvkey[:, 1] == rho) & (self.cvkey[:, 2] == hk))
                ck = hash_ints(np.concatenate([[s, rho], (ps.xd[q2] if q2 >= 0 else np.full(1, -1, dtype=np.int64)).astype(np.int64)]))
                hit2 = np.flatnonzero(self.cvctx_key == ck)
                if hit.size:
                    q.cv[e] = self.cvnew[hit[0]]
                elif hit2.size and self.cvctx_ok[hit2[0]] == 1:
                    q.cv[e] = ps.cv[e] + self.cvctx_del[hit2[0]]
                elif self.cvdel_ok[s, rho] == 1:
                    q.cv[e] = ps.cv[e] + self.cvdel[s, rho]
                else:
                    unc += 1
        ops = self.eops[self.eops[:, 0] == s]
        if ops.shape[0]:
            E = q.E
            rem = np.zeros(E.shape[0], dtype=bool)
            add = []
            for _, op, sc_, r, dc in ops.tolist():
                se = decode_endpoint(ps, rr, sc_)
                de = decode_endpoint(ps, rr, dc)
                if op < 0:
                    if se >= 0:
                        sel = (E[:, 0] == se) & (E[:, 1] == r)
                        if de >= 0:
                            sel &= E[:, 2] == de
                        rem |= sel
                    else:
                        unc += 1
                else:
                    if se >= 0 and de >= 0:
                        add.append((se, r, de))
                    else:
                        unc += 1
            E = E[~rem]
            if add:
                E = np.vstack([E, np.asarray(add, dtype=np.int64)])
            q.E = E
        return q, unc
