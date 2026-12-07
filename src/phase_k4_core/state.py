"""K.3 constants, numeric hashing, a numeric PRNG, and perception into a general PState (flat arrays only).

A PState is the perceived world as arrays:
  xd[n, PAIR_CAP]   attribute pair codes per entity (opaque integers, 0 = empty slot)
  pos[n, D_MAX]     integer coordinates (first `d` columns used; d = 0 for purely relational domains)
  haspos[n]         1 if the entity has coordinates
  cv[n, C_MAX]      continuous values in [-1, 1] (hascv[n] = 1 where present); the focal's rounded cv enters its
                    discrete state hash, so a bounded cube of values is a set of discrete focal states
  E[m, 3]           relational edges (src, rel, dst); an edge whose src is the focal is possession (carry := dst,
                    the carried entity has no position)
  prompt[L]         opaque integer instruction tokens (GK_PROMPT when no goal row is given)
plus the per-step reward, the trial-reset flag, the remaining step budget of the current episode / trial, and the
arity of every raw action (1 = unary, 2 = acts on a partner entity), its terminal flag (1 = ends the episode / trial),
its partner entity, and the
derived per-entity attribute hashes and exact packed position keys. Nothing here knows what an
entity, attribute or action means: every id is an opaque integer, every coordinate a number.
"""

from __future__ import annotations

import numpy as np

D_MAX = 3  # coordinate dimensions supported (d_c in [0, D_MAX])
A_MAX = 16  # raw actions per scope
M_MAX = 16  # discrete focal states per scope
SCOPE_CAP = 16
EPH = SCOPE_CAP - 1  # ephemeral scope slot used while weights are frozen (reset every episode)
PROTO_CAP = 64  # entity prototypes per scope
PAIR_CAP = 16  # attribute pairs per entity
C_MAX = 3  # continuous value dimensions (d_v in [0, C_MAX])
CV_Q = 1000.0  # cv quantization inside the focal state hash
F_HASH = 64
F_IN = F_HASH + 1
MASK64 = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15
POS_BITS = 21
POS_OFF = 1 << 20
GK_POS = 0  # goal kind: co-locate the focal with a target entity
GK_ATTR = 1  # goal kind: focal attribute (key, value)
GK_MAX_VAL = 2  # goal kind: maximize undiscounted return (commit actions end the episode / trial)
GK_PROMPT = 3  # goal kind: co-locate the focal with the entity an opaque token prompt refers to
NE_ACT = 8  # active non-focal entities carried in a search node
L_MAX = 12  # prompt tokens
T_CAP = 128  # prompt token slots
P_CAP = 128  # attribute-code slots of the tabular prompt grounder
CONT_COLS = 3 + D_MAX + C_MAX  # (entity, haspos, pos[D_MAX], hascv, cv[C_MAX])


def mix64(x: int) -> int:
    """splitmix64 finaliser on a Python int (returned as a signed int64 value)."""
    z = (int(x) + GOLD) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = z ^ (z >> 31)
    return z - (1 << 64) if z >= (1 << 63) else z


def hash_seq(vals: np.ndarray) -> int:
    h = 0x12345
    for v in np.asarray(vals).tolist():
        h = mix64(h ^ (int(v) & MASK64))
    return h if h != 0 else 1


def pair_code(key: int, val: int) -> int:
    return mix64((int(key) & 0xFFFFFFFF) * 0x1_0000_0001 ^ (int(val) & MASK64))


class Rng:
    """splitmix64 stream with a one-word numeric state (persisted in checkpoints)."""

    def __init__(self, seed: int) -> None:
        self.state = np.array([int(seed) & MASK64], dtype=np.uint64)

    def next_u64(self) -> int:
        s = (int(self.state[0]) + GOLD) & MASK64
        self.state[0] = np.uint64(s)
        z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return float(self.next_u64() >> 11) / float(1 << 53)

    def integers(self, n: int) -> int:
        return int(self.next_u64() % max(1, int(n)))

    def choice(self, n: int, k: int) -> np.ndarray:
        """k distinct indices from range(n) (partial Fisher-Yates)."""
        idx = np.arange(n, dtype=np.int64)
        k = min(int(k), int(n))
        for i in range(k):
            j = i + self.integers(n - i)
            t = int(idx[i])
            idx[i] = idx[j]
            idx[j] = t
        return idx[:k].copy()


C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
GOLD_U = np.uint64(GOLD)
I64_MAX = np.iinfo(np.int64).max


def mix64_v(x: np.ndarray) -> np.ndarray:
    """Vectorized splitmix64 finaliser on uint64 arrays (bit-identical to `mix64`)."""
    z = x + GOLD_U
    z = (z ^ (z >> np.uint64(30))) * C1
    z = (z ^ (z >> np.uint64(27))) * C2
    return z ^ (z >> np.uint64(31))


def mix64_i(x: np.ndarray) -> np.ndarray:
    """mix64_v on int64 input, int64 output."""
    return mix64_v(np.asarray(x, dtype=np.int64).view(np.uint64)).view(np.int64)


def pair_code_v(keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
    k = (keys.astype(np.int64) & 0xFFFFFFFF).astype(np.uint64) * np.uint64(0x1_0000_0001)
    return mix64_v(k ^ vals.astype(np.int64).view(np.uint64)).view(np.int64)


def hash_rows(mat: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """`hash_seq(sort(row[:cnt]))` for every row of an int64 matrix (vectorized)."""
    n = mat.shape[0]
    cols = np.arange(mat.shape[1])
    srt = np.sort(np.where(cols[None, :] < cnt[:, None], mat, I64_MAX), axis=1)
    h = np.full(n, 0x12345, dtype=np.uint64)
    for j in range(int(cnt.max()) if n else 0):
        nh = mix64_v(h ^ srt[:, j].view(np.uint64))
        h = np.where(j < cnt, nh, h)
    out = h.view(np.int64).copy()
    out[out == 0] = 1
    return out


def pack_pos(p: np.ndarray, d: int) -> np.ndarray:
    """Exact injective int64 key of integer coordinates (|coord| < 2^20), any leading shape [..., D_MAX]."""
    if p.dtype != np.int64:
        p = np.asarray(p, dtype=np.int64)
    if d == 2:
        return (p[..., 0] + POS_OFF) | ((p[..., 1] + POS_OFF) << POS_BITS)
    if d == 1:
        return p[..., 0] + POS_OFF
    if d == 0:
        return np.zeros(p.shape[:-1], dtype=np.int64)
    k = np.zeros(p.shape[:-1], dtype=np.int64)
    for i in range(int(d)):
        k = k | ((p[..., i] + POS_OFF) << (POS_BITS * i))
    return k


def estimate_cont_step(fpos: np.ndarray, d: int) -> float:
    """Estimate robust initial physical step length h_s > 0 via median nearest-neighbor L2 distance in fpos[M, d]."""
    m = min(int(fpos.shape[0]), 128)
    if m < 2 or d <= 0:
        return 1.0
    pts = fpos[:m, :d]
    diff = np.sqrt(np.square(pts[:, None, :] - pts[None, :, :]).sum(axis=2))
    diff = np.where(diff > 1e-6, diff, np.inf)
    nn = np.min(diff, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return 1.0
    return float(np.median(nn))


class Percept:
    """One parsed observation (all numeric)."""

    def __init__(self) -> None:
        self.d = 0
        self.n = 0
        self.ids = np.zeros(0, dtype=np.int64)
        self.xd = np.zeros((0, PAIR_CAP), dtype=np.int64)
        self.npairs = np.zeros(0, dtype=np.int64)
        self.pos = np.zeros((0, D_MAX), dtype=np.int64)
        self.fpos = np.zeros((0, D_MAX), dtype=np.float64)
        self.haspos = np.zeros(0, dtype=np.int64)
        self.is_cont = False
        self.pos_scale = 1.0
        self.cv = np.zeros((0, C_MAX), dtype=np.float64)
        self.hascv = np.zeros(0, dtype=np.int64)
        self.dv = 0
        self.E = np.zeros((0, 3), dtype=np.int64)
        self.xk = np.zeros((0, PAIR_CAP), dtype=np.int64)  # attribute keys / values per pair slot
        self.xv = np.zeros((0, PAIR_CAP), dtype=np.int64)
        self.carry = -1  # entity possessed by the focal (-1 none)
        self.prompt = np.zeros(0, dtype=np.int64)
        self.ehash = np.zeros(0, dtype=np.int64)
        self.pkey = np.zeros(0, dtype=np.int64)
        self.f = 0
        self.focal_hash = 0
        self.goal_kind = -1
        self.goal_pos = np.zeros(D_MAX, dtype=np.int64)
        self.goal_fpos = np.zeros(D_MAX, dtype=np.float64)
        self.goal_ent = -1
        self.goal_hash = 0
        self.goal_key = 0
        self.goal_val = 0
        self.raw_acts = np.zeros(0, dtype=np.int64)
        self.act_rows = np.zeros(0, dtype=np.int64)
        self.arity = np.zeros(0, dtype=np.int64)
        self.term = np.zeros(0, dtype=np.int64)
        self.partner = np.zeros(0, dtype=np.int64)
        self.solved = 0
        self.failed = 0
        self.trial_reset = 0
        self.reward = 0.0
        self.budget = -1
        # static-entity lookup (every positioned non-focal entity), sorted by packed key
        self.s_keys = np.zeros(0, dtype=np.int64)
        self.s_ent = np.zeros(0, dtype=np.int64)


def perceive(ids: np.ndarray, focal: np.ndarray, disc: np.ndarray, cont: np.ndarray, dims: np.ndarray,
             edges: np.ndarray, acts: np.ndarray, goals: np.ndarray, prompt: np.ndarray, flags: np.ndarray,
             reward: np.ndarray, pos_scale: float = 1.0) -> Percept:
    p = Percept()
    n = int(ids.shape[0])
    p.n = n
    p.ids = ids.copy()
    p.d = int(dims[0]) if dims.shape[0] else 0
    f = int(focal[0])
    p.f = f
    codes = pair_code_v(disc[:, 1], disc[:, 2])
    e_of = disc[:, 0].astype(np.int64)
    order = np.argsort(e_of, kind="stable")
    e_s, c_s = e_of[order], codes[order]
    first = np.searchsorted(e_s, np.arange(n))
    slot = np.arange(e_s.size) - first[e_s] if e_s.size else np.zeros(0, dtype=np.int64)
    keep = slot < PAIR_CAP
    p.xd = np.zeros((n, PAIR_CAP), dtype=np.int64)
    p.xd[e_s[keep], slot[keep]] = c_s[keep]
    p.xk = np.zeros((n, PAIR_CAP), dtype=np.int64)
    p.xv = np.zeros((n, PAIR_CAP), dtype=np.int64)
    p.xk[e_s[keep], slot[keep]] = disc[order, 1][keep]
    p.xv[e_s[keep], slot[keep]] = disc[order, 2][keep]
    p.npairs = np.minimum(np.bincount(e_s, minlength=n), PAIR_CAP).astype(np.int64)
    p.ehash = hash_rows(p.xd, p.npairs)
    p.pos = np.zeros((n, D_MAX), dtype=np.int64)
    p.fpos = np.zeros((n, D_MAX), dtype=np.float64)
    p.haspos = np.zeros(n, dtype=np.int64)
    p.is_cont = False
    p.cv = np.zeros((n, C_MAX), dtype=np.float64)
    p.hascv = np.zeros(n, dtype=np.int64)
    p.dv = int(dims[1]) if dims.shape[0] > 1 else 0
    if cont.shape[0]:
        ent = cont[:, 0].astype(np.int64)
        hp = cont[:, 1] > 0.5
        p.haspos[ent[hp]] = 1
        raw_p = cont[hp, 2 : 2 + p.d]
        p.fpos[ent[hp], : p.d] = raw_p
        if p.d > 0 and bool(hp.any()):
            p.is_cont = (pos_scale > 0.0 and abs(float(pos_scale) - 1.0) > 1e-9) or bool(
                np.any(np.abs(raw_p - np.rint(raw_p)) > 1e-4))
        if p.is_cont:
            if pos_scale > 0.0 and abs(float(pos_scale) - 1.0) > 1e-9:
                scale = float(pos_scale)
            else:
                step_h = estimate_cont_step(raw_p, p.d)
                scale = 1.0 / max(step_h, 1e-6)
        else:
            scale = 1.0
        p.pos_scale = scale
        p.pos[ent[hp], : p.d] = np.rint(raw_p * scale).astype(np.int64)
        hc = cont[:, 2 + D_MAX] > 0.5
        p.hascv[ent[hc]] = 1
        p.cv[ent[hc], : p.dv] = cont[hc, 3 + D_MAX : 3 + D_MAX + p.dv]
    p.focal_hash = int(p.ehash[f])
    if p.hascv[f]:
        q = np.rint(p.cv[f] * CV_Q).astype(np.int64)
        p.focal_hash = mix64(p.focal_hash ^ hash_seq(q))
    p.pkey = np.where(p.haspos > 0, pack_pos(p.pos, p.d), -1)
    p.E = edges.astype(np.int64).reshape(-1, 3)
    own = np.flatnonzero(p.E[:, 0] == f)
    p.carry = int(p.E[own[0], 2]) if own.size else -1
    p.prompt = prompt.astype(np.int64).reshape(-1)[:L_MAX]
    if goals.shape[0] == 0 and p.prompt.size > 0:
        p.goal_kind = GK_PROMPT
    if goals.shape[0] > 0:
        g = goals[0]
        p.goal_kind = int(g[0])
        if p.goal_kind == GK_POS:
            t = int(g[2])
            p.goal_ent = t
            p.goal_pos = p.pos[t].copy()
            p.goal_fpos = p.fpos[t].copy()
        elif p.goal_kind == GK_ATTR:
            key, val = int(g[3]), int(g[4])
            ge = int(g[1]) if 0 <= int(g[1]) < n else f
            p.goal_ent = ge
            p.goal_key, p.goal_val = key, val
            row = p.xd[ge].copy()
            k = int(p.npairs[ge])
            fk = disc[disc[:, 0] == ge]
            new = pair_code_v(fk[:, 1], np.where(fk[:, 1] == key, val, fk[:, 2]))
            row[:k] = new[:k]
            p.goal_hash = int(hash_rows(row[None, :], np.array([k], dtype=np.int64))[0])
        p.budget = int(g[5]) if g[5] > 0 else -1
    order = np.argsort(acts[:, 0], kind="stable")
    p.raw_acts = acts[order, 0].astype(np.int64)
    p.act_rows = order.astype(np.int64)
    p.arity = np.where(acts[order, 1] >= 0, 2, 1).astype(np.int64)
    p.term = (acts[order, 2] == 1).astype(np.int64)
    p.partner = acts[order, 1].astype(np.int64)
    p.solved = int(flags[0]) if flags.shape[0] else 0
    p.failed = int(flags[1]) if flags.shape[0] > 1 else 0
    p.trial_reset = int(flags[2]) if flags.shape[0] > 2 else 0
    p.reward = float(reward[0]) if reward.shape[0] else 0.0
    sel = np.flatnonzero((p.haspos > 0) & (np.arange(n) != f))
    if p.d == 0:
        sel = sel[:0]
    ks = p.pkey[sel]
    o = np.argsort(ks, kind="stable")
    p.s_keys = ks[o]
    p.s_ent = sel[o]
    return p


def lookup(keys_sorted: np.ndarray, vals: np.ndarray, q: np.ndarray, miss: int) -> np.ndarray:
    """Vectorized exact lookup in a sorted key array (first match), `miss` where absent."""
    q = np.asarray(q, dtype=np.int64)
    if keys_sorted.size == 0:
        return np.full(q.shape, miss, dtype=np.int64)
    i = np.searchsorted(keys_sorted, q)
    i = np.minimum(i, keys_sorted.size - 1)
    hit = keys_sorted[i] == q
    return np.where(hit, vals[i], miss)


def phi_of_pairs(pairs: np.ndarray) -> np.ndarray:
    """Hashed feature vector of an entity's attribute pairs (+ bias): two signed buckets per code."""
    out = np.zeros(F_IN, dtype=np.float64)
    nz = pairs[pairs != 0]
    if nz.size:
        b1, s1, b2, s2 = hash_buckets(nz)
        np.add.at(out, b1, s1)
        np.add.at(out, b2, s2)
    out[F_HASH] = 1.0
    return out


def hash_buckets(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two signed feature-hash buckets per attribute code (a collision of two codes on both buckets is rare)."""
    m = mix64_v(np.asarray(codes, dtype=np.int64).view(np.uint64))
    b1 = (m % np.uint64(F_HASH)).astype(np.int64)
    s1 = np.where(((m >> np.uint64(7)) & np.uint64(1)) == 1, 1.0, -1.0) * 0.7071067811865476
    m2 = mix64_v(m ^ np.uint64(0xA5A5A5A5))
    b2 = (b1 + 1 + (m2 % np.uint64(F_HASH - 1)).astype(np.int64)) % F_HASH  # never b1: the two signs cannot cancel
    s2 = np.where(((m2 >> np.uint64(7)) & np.uint64(1)) == 1, 1.0, -1.0) * 0.7071067811865476
    return b1, s1, b2, s2
