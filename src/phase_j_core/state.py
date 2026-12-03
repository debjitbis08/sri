"""Numeric world/search state: scope symbol tables, observation arrays and derived geometry.

All learned and observed structure is held in fixed-rank integer/float arrays. Scopes are keyed by an
integer schema signature (hash of the sorted raw attr/rel/fiber/act keys and action arities), so a
stage whose raw IDs are re-scrambled or recycled opens a new scope without any boundary hint.
"""

from __future__ import annotations

import hashlib

import numpy as np

MASK64 = (1 << 64) - 1
A_MAX = 12  # attribute slots per scope
R_MAX = 8  # observed relation slots per scope
C_MAX = 8  # non-coordinate continuous columns per scope
ACT_MAX = 24  # action slots per scope
EGO_MAX = 16  # focal ego codes per scope
L_MAX = 8  # latent variables per scope
D_MAX = 3


def hash_ints(a) -> int:
    """Deterministic 63-bit hash of an integer array (BLAKE2b-64 over its little-endian int64 bytes)."""
    d = hashlib.blake2b(np.ascontiguousarray(np.asarray(a, dtype="<i8")).tobytes(), digest_size=8).digest()
    return int.from_bytes(d, "little") >> 1


class IntTable:
    """Append-only integer key -> slot table (flat array, linear lookup)."""

    def __init__(self, cap: int = 32) -> None:
        self.keys = np.zeros(cap, dtype=np.int64)
        self.n = 0

    def find(self, k: int) -> int:
        hits = np.flatnonzero(self.keys[: self.n] == int(k))
        return int(hits[0]) if hits.size else -1

    def find_many(self, ks: np.ndarray) -> np.ndarray:
        ks = np.asarray(ks, dtype=np.int64)
        if self.n == 0 or ks.size == 0:
            return np.full(ks.shape, -1, dtype=np.int64)
        eq = ks.reshape(-1, 1) == self.keys[None, : self.n]
        out = np.where(eq.any(axis=1), eq.argmax(axis=1), -1)
        return out.reshape(ks.shape).astype(np.int64)

    def add(self, k: int) -> int:
        j = self.find(k)
        if j >= 0:
            return j
        if self.n >= self.keys.size:
            self.keys = np.concatenate([self.keys, np.zeros(self.keys.size, dtype=np.int64)])
        self.keys[self.n] = int(k)
        self.n += 1
        return self.n - 1

    def to_array(self) -> np.ndarray:
        return self.keys[: self.n].copy()

    @staticmethod
    def from_array(a: np.ndarray) -> "IntTable":
        t = IntTable(max(32, int(a.size) * 2))
        t.keys[: a.size] = a
        t.n = int(a.size)
        return t


class Scope:
    """Per-schema symbol tables + kinematic tables (all integer arrays)."""

    def __init__(self, sig: int, index: int) -> None:
        self.sig = int(sig)
        self.index = int(index)
        self.acts = IntTable()
        self.act_arity = np.zeros(ACT_MAX, dtype=np.int64)
        self.attrs = IntTable()
        self.rels = IntTable()
        self.fibers = IntTable()
        self.fiber_off = np.zeros(16, dtype=np.int64)
        self.fiber_dim = np.zeros(16, dtype=np.int64)
        self.cv_used = 0
        self.protos = IntTable()
        self.egos = IntTable()
        # kinematics: focal displacement per (act, ego) [count, dx, dy, dz]
        self.kin = np.zeros((ACT_MAX, EGO_MAX, 1 + D_MAX), dtype=np.int64)
        self.kin_bad = np.zeros((ACT_MAX, EGO_MAX), dtype=np.int64)
        self.kin_try = np.zeros((ACT_MAX, EGO_MAX), dtype=np.int64)
        # facing offsets inferred from interactions whose single changed entity was adjacent [set, dx, dy, dz]
        self.face_hint = np.zeros((EGO_MAX, 1 + D_MAX), dtype=np.int64)
        self._oriented = None
        self.n_episodes = 0
        # observations in which a non-focal entity is the source of relation r (location-like relations)
        self.rel_multi = np.zeros(R_MAX, dtype=np.int64)
        # observed coordinate bounding box (min, max) per dim
        self.bbox = np.zeros((2, D_MAX), dtype=np.int64)
        self.bbox_set = 0

    # ------------------------------------------------------------------ kinematics
    def record_translation(self, act: int, ego: int, d: np.ndarray) -> None:
        if not (0 <= act < ACT_MAX and 0 <= ego < EGO_MAX):
            return
        row = self.kin[act, ego]
        self._oriented = None
        if row[0] == 0:
            row[1 : 1 + d.size] = d
            row[0] = 1
        elif np.array_equal(row[1 : 1 + d.size], d):
            row[0] += 1
        else:
            self.kin_bad[act, ego] += 1

    def act_disp(self, act: int, ego: int, dims: int) -> np.ndarray | None:
        if not (0 <= act < ACT_MAX and 0 <= ego < EGO_MAX):
            return None
        row = self.kin[act, ego]
        if row[0] > 0 and self.kin_bad[act, ego] <= row[0]:
            return row[1 : 1 + dims].copy()
        # orientation-free mover: same displacement for every observed ego code
        seen = np.flatnonzero(self.kin[act, :, 0] > 0)
        if seen.size >= 1 and self.egos.n <= 1:
            return self.kin[act, seen[0], 1 : 1 + dims].copy()
        return None

    def oriented_acts(self) -> np.ndarray:
        """Actions whose displacement differs across ego codes (oriented movers)."""
        if self._oriented is not None:
            return self._oriented
        out = []
        for a in range(min(self.acts.n, ACT_MAX)):
            seen = np.flatnonzero(self.kin[a, :, 0] > 0)
            if seen.size >= 2:
                ds = self.kin[a, seen, 1:]
                if np.any(ds != ds[0:1]):
                    out.append(a)
        self._oriented = np.asarray(out, dtype=np.int64)
        return self._oriented

    def face_vec(self, ego: int, dims: int) -> np.ndarray | None:
        if not (0 <= ego < EGO_MAX):
            return None
        for a in self.oriented_acts().tolist():
            row = self.kin[a, ego]
            if row[0] > 0:
                return row[1 : 1 + dims].copy()
        if self.face_hint[ego, 0] > 0:
            return self.face_hint[ego, 1 : 1 + dims].copy()
        return None


class Obs:
    """One observation in scope-local numeric coordinates."""

    __slots__ = (
        "n", "ids", "focal", "xd", "haspos", "pos", "dims", "cv", "hascv", "E", "acts", "goals",
        "prompt", "solved", "scope", "nargs",
    )

    def ego_code(self) -> int:
        if self.focal < 0:
            return 0
        return hash_ints(self.xd[self.focal])

    def proto_code(self, i: int) -> int:
        """Coarse structural prototype of entity i: bitmask of attribute slots it carries (+has-position bit)."""
        if i < 0:
            return -1
        bits = np.flatnonzero(self.xd[i] >= 0)
        m = int(np.sum(np.left_shift(np.int64(1), bits))) if bits.size else 0
        return int(m * 2 + int(self.haspos[i]))

    def cell_entity(self, cell: np.ndarray, exclude: int = -1) -> int:
        if self.dims == 0:
            return -1
        hit = np.flatnonzero((self.haspos == 1) & np.all(self.pos == cell[None, :], axis=1))
        hit = hit[hit != exclude]
        return int(hit[0]) if hit.size else -1


def build_scope_signature(raw: tuple[np.ndarray, ...]) -> int:
    ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags = raw
    ak = np.unique(disc[:, 1]) if disc.size else np.zeros(0, dtype=np.int64)
    rk = np.unique(edges[:, 1]) if edges.size else np.zeros(0, dtype=np.int64)
    fk = np.unique(cont[:, 1].astype(np.int64)) if cont.size else np.zeros(0, dtype=np.int64)
    arity = (acts[:, 1] >= 0).astype(np.int64) + (acts[:, 2] >= 0).astype(np.int64)
    act_sig = np.unique(acts[:, 0] * 4 + arity) if acts.size else np.zeros(0, dtype=np.int64)
    parts = [ak, np.array([-7]), fk, np.array([-9]), act_sig, np.array([-11, int(focal[0] >= 0), int(prompt.size > 0)])]
    del rk  # relation keys appear only after the first edge in many worlds; excluded from the schema key
    return hash_ints(np.concatenate(parts))


def make_obs(raw: tuple[np.ndarray, ...], sc: Scope, *, register: bool = True) -> Obs:
    ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags = raw
    n = int(ids.size)
    o = Obs()
    o.n, o.ids, o.focal, o.scope = n, ids, int(focal[0]), sc.index
    o.xd = np.full((n, A_MAX), -1, dtype=np.int64)
    if disc.size:
        slots = np.array([sc.attrs.add(k) if register else sc.attrs.find(k) for k in disc[:, 1].tolist()], dtype=np.int64)
        ok = (slots >= 0) & (slots < A_MAX)
        o.xd[disc[ok, 0], slots[ok]] = disc[ok, 2]
    o.haspos = np.zeros(n, dtype=np.uint8)
    o.cv = np.zeros((n, C_MAX), dtype=np.float32)
    o.hascv = np.zeros(n, dtype=np.uint8)
    coord_rows = np.flatnonzero(cont[:, 2] > 0.5) if cont.size else np.zeros(0, dtype=np.int64)
    o.dims = int(dims[coord_rows].max()) if coord_rows.size else 0
    o.pos = np.zeros((n, max(1, o.dims)), dtype=np.int64)
    for r in coord_rows.tolist():
        e = int(cont[r, 0])
        o.pos[e, : o.dims] = np.rint(cont[r, 3 : 3 + o.dims]).astype(np.int64)
        o.haspos[e] = 1
    if cont.size:
        for r in np.flatnonzero(cont[:, 2] < 0.5).tolist():
            f = sc.fibers.add(int(cont[r, 1])) if register else sc.fibers.find(int(cont[r, 1]))
            if f < 0 or f >= 16:
                continue
            if sc.fiber_dim[f] == 0:
                sc.fiber_off[f] = sc.cv_used
                sc.fiber_dim[f] = int(dims[r])
                sc.cv_used += int(dims[r])
            off, dm = int(sc.fiber_off[f]), int(sc.fiber_dim[f])
            if off + dm <= C_MAX:
                o.cv[int(cont[r, 0]), off : off + dm] = cont[r, 3 : 3 + dm]
                o.hascv[int(cont[r, 0])] = 1
    if edges.size:
        rs = np.array([sc.rels.add(k) if register else sc.rels.find(k) for k in edges[:, 1].tolist()], dtype=np.int64)
        ok = (rs >= 0) & (rs < R_MAX)
        o.E = np.stack([edges[ok, 0], rs[ok], edges[ok, 2]], axis=1).astype(np.int64)
    else:
        o.E = np.zeros((0, 3), dtype=np.int64)
    o.acts = np.zeros((acts.shape[0], 3), dtype=np.int64)
    for i in range(acts.shape[0]):
        a = sc.acts.add(int(acts[i, 0])) if register else sc.acts.find(int(acts[i, 0]))
        if 0 <= a < ACT_MAX:
            sc.act_arity[a] = max(sc.act_arity[a], int(acts[i, 1] >= 0) + int(acts[i, 2] >= 0))
        o.acts[i] = (a, acts[i, 1], acts[i, 2])
    o.goals = goals.copy()
    for g in range(goals.shape[0]):
        kind = int(goals[g, 0])
        if kind == 0:
            o.goals[g, 2] = sc.attrs.add(int(goals[g, 2])) if register else sc.attrs.find(int(goals[g, 2]))
        elif kind == 2:
            o.goals[g, 2] = sc.rels.add(int(goals[g, 2])) if register else sc.rels.find(int(goals[g, 2]))
        elif kind == 1:
            o.goals[g, 5 : 5 + D_MAX] = np.rint(goals[g, 5 : 5 + D_MAX])
    o.prompt = prompt
    o.solved = int(flags[0])
    o.nargs = int(flags[1])
    return o


def edge_tensor(o: Obs) -> np.ndarray:
    Ed = np.zeros((R_MAX, o.n, o.n), dtype=np.uint8)
    if o.E.shape[0]:
        Ed[o.E[:, 1], o.E[:, 0], o.E[:, 2]] = 1
    return Ed
