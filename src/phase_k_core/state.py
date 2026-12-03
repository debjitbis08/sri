"""Constants, numeric hashing, a numeric PRNG and per-step perception (flat arrays only).

Perception turns the perimeter arrays (ids, focal, disc, cont, ..., acts, goals) into:
  grid box (x0, y0, W, H), per-cell prototype hash `cell_hash[W*H]` (0 = empty, focal excluded),
  focal cell + ego hash (hash of the focal's discrete attributes), goal cell, raw action ids,
  per-cell entity rows for the feature hashing of prototypes.
No entity, attribute or action has a meaning here: every id is an opaque integer.
"""

from __future__ import annotations

import numpy as np

A_MAX = 8  # raw actions per scope
E_MAX = 4  # ego slots per scope (planner state = cell x ego slot)
SCOPE_CAP = 16
EPH = SCOPE_CAP - 1  # ephemeral scope slot used while weights are frozen and the scope is unknown
PROTO_CAP = 64
PAIR_CAP = 16  # attribute pairs per prototype
F_HASH = 64
F_IN = F_HASH + 1
MASK64 = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15


def mix64(x: int) -> int:
    """splitmix64 finaliser on a Python int (returned as signed int64 value)."""
    z = (int(x) + GOLD) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = z ^ (z >> 31)
    return z - (1 << 64) if z >= (1 << 63) else z


def hash_seq(vals: np.ndarray) -> int:
    h = 0x12345
    for v in vals.tolist():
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


class Percept:
    """One parsed observation (all numeric)."""

    def __init__(self) -> None:
        self.x0 = 0
        self.y0 = 0
        self.W = 1
        self.H = 1
        self.cell_hash = np.zeros(1, dtype=np.int64)
        self.cell_pairs = np.zeros((1, PAIR_CAP), dtype=np.int64)  # attribute pair codes of the cell's entity
        self.focal_cell = 0
        self.ego_hash = 0
        self.goal_cell = -1
        self.raw_acts = np.zeros(0, dtype=np.int64)
        self.act_rows = np.zeros(0, dtype=np.int64)  # perimeter row of each sorted raw action
        self.goal_done = 0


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


def perceive(ids: np.ndarray, focal: np.ndarray, disc: np.ndarray, cont: np.ndarray, acts: np.ndarray,
             goals: np.ndarray, flags: np.ndarray) -> Percept:
    p = Percept()
    n = int(ids.shape[0])
    coord = cont[cont[:, 2] > 0.5]
    ent = coord[:, 0].astype(np.int64)
    xy = np.rint(coord[:, 3:5]).astype(np.int64)
    p.x0 = int(xy[:, 0].min())
    p.y0 = int(xy[:, 1].min())
    p.W = int(xy[:, 0].max()) - p.x0 + 1
    p.H = int(xy[:, 1].max()) - p.y0 + 1
    f = int(focal[0])
    cell = np.full(n, -1, dtype=np.int64)
    cell[ent] = (xy[:, 1] - p.y0) * p.W + (xy[:, 0] - p.x0)
    p.focal_cell = int(cell[f])
    codes = pair_code_v(disc[:, 1], disc[:, 2])
    e_of = disc[:, 0].astype(np.int64)
    order = np.argsort(e_of, kind="stable")
    e_s, c_s = e_of[order], codes[order]
    first = np.searchsorted(e_s, np.arange(n))
    pos = np.arange(e_s.size) - first[e_s]
    keep = pos < PAIR_CAP
    ent_pairs = np.zeros((n, PAIR_CAP), dtype=np.int64)
    ent_pairs[e_s[keep], pos[keep]] = c_s[keep]
    cnt = np.minimum(np.bincount(e_s, minlength=n), PAIR_CAP)
    hashes = hash_rows(ent_pairs, cnt)
    p.ego_hash = int(hashes[f]) if cnt[f] > 0 else hash_seq(np.zeros(0, dtype=np.int64))
    ncell = p.W * p.H
    p.cell_hash = np.zeros(ncell, dtype=np.int64)
    p.cell_pairs = np.zeros((ncell, PAIR_CAP), dtype=np.int64)
    sel = np.flatnonzero((np.arange(n) != f) & (cell >= 0) & (cnt > 0))
    cs = cell[sel]
    uc, ucnt = np.unique(cs, return_counts=True)
    single = np.isin(cs, uc[ucnt == 1])
    p.cell_hash[cs[single]] = hashes[sel[single]]
    p.cell_pairs[cs[single]] = ent_pairs[sel[single]]
    for e in sel[~single].tolist():
        c = int(cell[e])
        h = int(hashes[e])
        p.cell_hash[c] = h if p.cell_hash[c] == 0 else mix64(int(p.cell_hash[c]) ^ h)
        z = int(np.count_nonzero(p.cell_pairs[c]))
        k = min(PAIR_CAP - z, int(cnt[e]))
        if k > 0:
            p.cell_pairs[c, z : z + k] = ent_pairs[e, :k]
    if goals.shape[0] > 0:
        g = int(goals[0, 2])
        p.goal_cell = int(cell[g]) if 0 <= g < n else -1
    order = np.argsort(acts[:, 0], kind="stable")
    p.raw_acts = acts[order, 0].astype(np.int64)
    p.act_rows = order.astype(np.int64)
    p.goal_done = int(flags[0]) if flags.shape[0] else 0
    return p


def phi_of_pairs(pairs: np.ndarray) -> np.ndarray:
    """Hashed feature vector of a prototype's attribute pairs (+ bias)."""
    out = np.zeros(F_IN, dtype=np.float64)
    nz = pairs[pairs != 0]
    if nz.size:
        b = np.mod(nz, F_HASH)
        np.add.at(out, b, 1.0)
    out[F_HASH] = 1.0
    return out
