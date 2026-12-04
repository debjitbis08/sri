"""K.2 benchmark worlds (docs/phase-k2-spec.md §4): deterministic opaque-ID worlds in the numeric perimeter format.

Spatial worlds are the K.1-v2 ones (docs/phase-k1-v2-spec.md §4), with two K.2 changes: S1 episode 0 puts a crate
against the north wall right in front of the start (a blocked-first contact, beyond_empty = 0), and every S2 domain
contains one recombinant-attribute prototype (S1's crate or wall kind code + a novel colour; even domains a crate,
odd domains an obstacle). Ladders (d_c = 0, opaque shuffled tier codes, actions inc / dec / jump2 / noop /
distractors + one binary harvest commit), the 4-trial bounded cube (stone cv in {-1, 1}^3, six potions + deposit +
end_trial commits) and small table worlds (gate tests) are new.
Stream: S1 -> N1a -> N1b -> S2 -> N2 -> N3a -> N3b -> N3c -> N4 (frozen: N4_S1, N4_S2, N4_N1a, N4_N2).

Ground truth (never visible to the agent), oriented plane: canonical actions 0 turn_left, 1 turn_right,
2 forward, 3 backward, 4 noop, 5 interact, 6.. distractors (no effect); orientations 0 N(0,-1), 1 E(1,0),
2 S(0,1), 3 W(-1,0). Translations into a crate push it when the cell beyond holds no entity. Walls and
crates block the focal; ice continues a move while the focal stands on ice and the next cell is not blocked;
stepping onto a pad teleports to the pad exit with the same beacon; entering a pit ends the episode in
failure; while the focal stands on a mirror zone, turn direction and forward/backward polarity invert.
Each schema draws fresh opaque action IDs, orientation codes, attribute keys and values; S2/S3 schemas
report coordinates through a random O(2) element (a D_4 matrix on the integer lattice) plus an offset.
Observations: (ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, reward); cont rows
(entity, haspos, x, y, z, hascv, cv0, cv1, cv2); dims (d, d_v); acts (id, partner or -1, -1); goals
(kind, focal, target, key, value, remaining budget, 0, 0); flags (solved, failed, trial_reset); reward = last step.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

DIRS = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], dtype=np.int64)
TL, TR, FWD, BWD, NOOP, INTERACT = range(6)
KINDS = ("wall", "crate", "goal", "ice", "pit", "pad", "pad_exit", "zone", "decor")
O2 = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
               [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]]], dtype=np.int64)
D_MAX = 3
C_MAX = 3
GK_POS, GK_ATTR, GK_MAX_VAL = 0, 1, 2
STEP_COST = -0.2
STAGE_CODES = {"S1": 1, "S2": 2, "S3a": 31, "S3b": 32, "S3c": 33, "S4_S1": 41, "S4_S2": 42, "N1a": 51, "N1b": 52,
               "N2": 53, "N3a": 54, "N3b": 55, "N3c": 56, "N4_N1a": 61, "N4_N2": 62}
STAGE_EPISODES = {"S1": 12, "S2": 12, "S3a": 12, "S3b": 12, "S3c": 12, "S4_S1": 8, "S4_S2": 8, "N1a": 12, "N1b": 8,
                  "N2": 12, "N3a": 12, "N3b": 12, "N3c": 12, "N4_S1": 8, "N4_S2": 8, "N4_N1a": 8, "N4_N2": 8}
S2_DOMAINS = 4
S2_EPS_PER_DOMAIN = 3
N2_LENGTHS = (7, 10, 13, 16)
BUDGET = {"S1": 2.5, "S2": 1.85, "S3a": 1.85, "S3b": 1.85, "S3c": 1.85, "S4_S1": 2.5, "S4_S2": 1.85, "N4_S1": 2.5,
          "N4_S2": 1.85}


@dataclass
class Schema:
    act_ids: np.ndarray  # raw opaque id per canonical action (incl. distractors)
    ori_codes: np.ndarray
    k_ori: int
    k_kind: int
    k_color: int
    k_focal_extra: int
    k_beacon: int
    kind_vals: dict
    colors: np.ndarray
    frame: np.ndarray
    offset: np.ndarray
    distractors: bool
    rec_pair: tuple = (0, 0)  # (key, value) of the familiar S1 kind code carried by the recombinant prototype
    rec_color: int = 0  # its novel colour value
    rec_is_crate: bool = False


def make_schema(rng: np.random.Generator, *, n_act: int, opaque_frame: bool, distractors: bool) -> Schema:
    ids = rng.choice(np.arange(100, 100_000), size=n_act + 4 + 5 + len(KINDS) + 4, replace=False)
    o = 0
    act_ids = ids[o:o + n_act].astype(np.int64)
    o += n_act
    ori = ids[o:o + 4].astype(np.int64)
    o += 4
    k = ids[o:o + 5].astype(np.int64)
    o += 5
    kv = ids[o:o + len(KINDS)].astype(np.int64)
    o += len(KINDS)
    colors = ids[o:o + 4].astype(np.int64) if distractors else np.zeros(0, dtype=np.int64)
    frame = O2[int(rng.integers(8))] if opaque_frame else O2[0]
    offset = rng.integers(-40, 40, size=2).astype(np.int64) if opaque_frame else np.zeros(2, dtype=np.int64)
    return Schema(act_ids, ori, int(k[0]), int(k[1]), int(k[2]), int(k[3]), int(k[4]),
                  {n: int(v) for n, v in zip(KINDS, kv)}, colors, frame.copy(), offset, distractors)


@dataclass
class Layout:
    w: int
    h: int
    walls: np.ndarray
    ice: np.ndarray
    pit: np.ndarray
    zone: np.ndarray
    decor: np.ndarray
    pads: dict = field(default_factory=dict)  # (x, y) -> (x_out, y_out)
    crates: list = field(default_factory=list)
    wall_color: np.ndarray | None = None
    rec_wall: tuple | None = None  # recombinant obstacle cell (also in walls)
    rec_crate: int = -1  # index of the recombinant crate in crates


@dataclass
class Obs:
    ids: np.ndarray
    focal: np.ndarray
    disc: np.ndarray
    cont: np.ndarray
    dims: np.ndarray
    edges: np.ndarray
    acts: np.ndarray
    goals: np.ndarray
    prompt: np.ndarray
    flags: np.ndarray
    reward: np.ndarray


def _empty(w: int, h: int) -> Layout:
    walls = np.zeros((h, w), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    z = np.zeros((h, w), dtype=bool)
    return Layout(w, h, walls, z.copy(), z.copy(), z.copy(), z.copy())


class World:
    """Oriented plane world (d = 2)."""

    def __init__(self, lay: Layout, schema: Schema, start: tuple, ori: int, goal: tuple, rng: np.random.Generator,
                 budget_mult: float, optimal: int) -> None:
        self.lay, self.sc = lay, schema
        self.pos = np.array(start, dtype=np.int64)
        self.ori = int(ori)
        self.goal = np.array(goal, dtype=np.int64)
        self.crates = [np.array(c, dtype=np.int64) for c in lay.crates]
        self.optimal = int(optimal)
        self.max_steps = int(np.ceil(budget_mult * optimal))
        self.steps = 0
        self.failed = False
        self.ret = 0.0
        self.last_reward = 0.0
        n_static = int(lay.walls.sum() + lay.ice.sum() + lay.pit.sum() + lay.zone.sum() + lay.decor.sum()) + 2 * len(lay.pads) + len(lay.crates) + 4
        raw = rng.integers(1_000, 10_000_000, size=2 * n_static + 16)
        _, first = np.unique(raw, return_index=True)
        self._ids = raw[np.sort(first)][:n_static].astype(np.int64)

    # ------------------------------------------------------------------ dynamics (ground truth)
    def crate_at(self, p: np.ndarray) -> int:
        for i, c in enumerate(self.crates):
            if int(c[0]) == int(p[0]) and int(c[1]) == int(p[1]):
                return i
        return -1

    def wall(self, p: np.ndarray) -> bool:
        x, y = int(p[0]), int(p[1])
        return x < 0 or y < 0 or x >= self.lay.w or y >= self.lay.h or bool(self.lay.walls[y, x])

    def occupied(self, p: np.ndarray) -> bool:
        """Any entity at p (a crate cannot be pushed onto it)."""
        x, y = int(p[0]), int(p[1])
        if self.wall(p) or self.crate_at(p) >= 0:
            return True
        lay = self.lay
        return bool(lay.ice[y, x] or lay.pit[y, x] or lay.zone[y, x] or lay.decor[y, x] or (x, y) in lay.pads
                    or (x, y) in set(lay.pads.values()) or (x == int(self.goal[0]) and y == int(self.goal[1])))

    def step(self, canon_act: int) -> bool:
        self.steps += 1
        self.last_reward = STEP_COST
        self.ret += STEP_COST
        if self.failed:
            return False
        x, y = int(self.pos[0]), int(self.pos[1])
        a = canon_act
        if self.lay.zone[y, x]:
            a = {TL: TR, TR: TL, FWD: BWD, BWD: FWD}.get(a, a)
        if a in (TL, TR):
            self.ori = (self.ori + (-1 if a == TL else 1)) % 4
        elif a in (FWD, BWD):
            dv = DIRS[self.ori] * (1 if a == FWD else -1)
            tgt = self.pos + dv
            ci = self.crate_at(tgt)
            if ci >= 0:
                beyond = tgt + dv
                if not self.occupied(beyond):
                    self.crates[ci] = beyond
                    self.pos = tgt
            elif not self.wall(tgt):
                self.pos = tgt
                while self.lay.ice[int(self.pos[1]), int(self.pos[0])] and not (self.wall(self.pos + dv) or self.crate_at(self.pos + dv) >= 0):
                    self.pos = self.pos + dv
                key = (int(self.pos[0]), int(self.pos[1]))
                if key in self.lay.pads:
                    self.pos = np.array(self.lay.pads[key], dtype=np.int64)
                if self.lay.pit[int(self.pos[1]), int(self.pos[0])]:
                    self.failed = True
        return self.solved()

    def solved(self) -> bool:
        return bool(not self.failed and np.array_equal(self.pos, self.goal))

    def done(self) -> bool:
        return self.solved() or self.failed or self.steps >= self.max_steps

    # ------------------------------------------------------------------ observation (perimeter numeric arrays)
    def _rep(self, x: int, y: int) -> tuple[float, float]:
        v = self.sc.frame @ np.array([x, y], dtype=np.int64) + self.sc.offset
        return float(v[0]), float(v[1])

    def observe(self) -> Obs:
        sc, lay = self.sc, self.lay
        kv = sc.kind_vals
        ents: list[tuple[int, list[tuple[int, int]], int, int]] = []
        k = 0
        for y in range(lay.h):
            for x in range(lay.w):
                if lay.walls[y, x]:
                    a = [(sc.k_kind, kv["wall"])]
                    if lay.rec_wall is not None and (x, y) == tuple(lay.rec_wall):
                        a = [sc.rec_pair, (sc.k_color, sc.rec_color)]
                    elif sc.distractors and lay.wall_color is not None:
                        a.append((sc.k_color, int(sc.colors[1 + int(lay.wall_color[y, x])])))
                    ents.append((int(self._ids[k]), a, x, y))
                    k += 1
                for nm, grid in (("ice", lay.ice), ("pit", lay.pit), ("zone", lay.zone), ("decor", lay.decor)):
                    if grid[y, x]:
                        ents.append((int(self._ids[k]), [(sc.k_kind, kv[nm])], x, y))
                        k += 1
        for i, (px, py) in enumerate(sorted(lay.pads)):
            ox, oy = lay.pads[(px, py)]
            ents.append((int(self._ids[k]), [(sc.k_kind, kv["pad"]), (sc.k_beacon, 7 + i)], px, py))
            ents.append((int(self._ids[k + 1]), [(sc.k_kind, kv["pad_exit"]), (sc.k_beacon, 7 + i)], ox, oy))
            k += 2
        self.rec_entity = -1
        for i, c in enumerate(self.crates):
            at = [(sc.k_kind, kv["crate"])]
            if i == lay.rec_crate:
                at = [sc.rec_pair, (sc.k_color, sc.rec_color)]
                self.rec_entity = int(self._ids[k])
            ents.append((int(self._ids[k]), at, int(c[0]), int(c[1])))
            k += 1
        if lay.rec_wall is not None:
            self.rec_entity = self._rec_wall_id(ents)
        goal_id = int(self._ids[k])
        ents.append((goal_id, [(sc.k_kind, kv["goal"])], int(self.goal[0]), int(self.goal[1])))
        focal_attrs = [(sc.k_ori, int(sc.ori_codes[self.ori]))]
        if sc.distractors:
            focal_attrs.append((sc.k_focal_extra, int(sc.colors[0])))
        ents.append((int(self._ids[k + 1]), focal_attrs, int(self.pos[0]), int(self.pos[1])))
        return _pack(ents, sc, self.solved(), self.failed, 2, lambda x, y: self._rep(x, y), goal_kind=0,
                     reward=self.last_reward, budget=self.max_steps - self.steps)

    def _rec_wall_id(self, ents) -> int:
        rx, ry = self.lay.rec_wall
        for eid, at, x, y in ents:
            if (x, y) == (rx, ry) and at[0] == self.sc.rec_pair:
                return int(eid)
        return -1

    def done(self) -> bool:
        return self.solved() or self.failed or self.steps >= self.max_steps

    def rec_truth(self) -> np.ndarray | None:
        """Ground-truth (k_f, k_p) of the recombinant prototype for b = 0 and b = 1 (None if absent)."""
        if self.lay.rec_wall is None and self.lay.rec_crate < 0:
            return None
        if self.sc.rec_is_crate:
            return np.array([[0, 0], [1, 1]], dtype=np.int64)
        return np.array([[0, 0], [0, 0]], dtype=np.int64)

    def canon_of_raw(self, raw_act: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw_act))[0])


def _pack(ents, sc, solved, failed, d, rep, goal_kind, goal_attr=(0, 0), reward=0.0, budget=0, trial_reset=0,
          cvs=None, dv=0, partner=None, act_ids=None, focal_index=None, goal_index=None) -> Obs:
    """ents: (id, attrs, x, y) rows; cvs: {entity index: cv vector}; partner: {raw action id: entity index} for commit
    (arity 2) actions; the focal is the last entity unless focal_index is given."""
    ids = np.array([e[0] for e in ents], dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    disc, cont = [], []
    cvs = cvs or {}
    for i, (eid, attrs, x, y) in enumerate(ents):
        r = int(rank[i])
        for kk, vv in attrs:
            disc.append((r, kk, vv))
        row = None
        if d > 0:
            rx, ry = rep(x, y)
            row = [r, 1.0, rx, ry if d > 1 else 0.0, 0.0, 0.0] + [0.0] * C_MAX
        if i in cvs:
            row = row or [r, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * C_MAX
            row[2 + D_MAX] = 1.0
            for j, val in enumerate(cvs[i]):
                row[3 + D_MAX + j] = float(val)
        if row is not None:
            cont.append(tuple(row))
    disc_a = np.array(sorted(disc), dtype=np.int64).reshape(-1, 3)
    cont_a = np.array(sorted(cont), dtype=np.float64).reshape(-1, 3 + D_MAX + C_MAX)
    aid = sc.act_ids if act_ids is None else act_ids
    na = aid.size
    part = np.array([int(rank[partner[int(a)]]) if partner and int(a) in partner else -1 for a in aid], dtype=np.int64)
    acts = np.stack([aid, part, -np.ones(na, np.int64)], axis=1)
    acts = acts[np.argsort(aid)]
    fi = len(ents) - 1 if focal_index is None else focal_index
    focal = int(rank[fi])
    gi = len(ents) - 2 if goal_index is None else goal_index
    if goal_kind == GK_POS:
        goals = np.array([[0.0, float(focal), float(rank[gi]), 0, 0, float(budget), 0, 0]], dtype=np.float64)
    elif goal_kind == GK_ATTR:
        goals = np.array([[1.0, float(focal), -1.0, float(goal_attr[0]), float(goal_attr[1]), float(budget), 0, 0]], dtype=np.float64)
    else:
        goals = np.array([[2.0, float(focal), -1.0, 0, 0, float(budget), 0, 0]], dtype=np.float64)
    flags = np.array([int(solved), int(failed), int(trial_reset)], dtype=np.int64)
    return Obs(ids[order], np.array([focal], dtype=np.int64), disc_a, cont_a, np.array([d, dv], dtype=np.int64),
               np.zeros((0, 3), np.int64), acts, goals, np.zeros(0, np.int64), flags, np.array([float(reward)]))


# ---------------------------------------------------------------------- optimal path (BFS on true dynamics)
def optimal_steps(lay: Layout, start: tuple, ori: int, goal: tuple, schema: Schema, cap: int = 400_000) -> int:
    rng = np.random.default_rng(0)
    w = World(lay, schema, start, ori, goal, rng, 1.0, 1)
    s0 = (int(start[0]), int(start[1]), int(ori), tuple(tuple(int(v) for v in c) for c in lay.crates))
    seen = {s0: 0}
    q = deque([s0])
    while q:
        s = q.popleft()
        dist = seen[s]
        if (s[0], s[1]) == (int(goal[0]), int(goal[1])):
            return dist
        if len(seen) > cap:
            break
        for a in (TL, TR, FWD, BWD):
            w.pos = np.array([s[0], s[1]], dtype=np.int64)
            w.ori = s[2]
            w.crates = [np.array(c, dtype=np.int64) for c in s[3]]
            w.failed = False
            w.step(a)
            if w.failed:
                continue
            ns = (int(w.pos[0]), int(w.pos[1]), int(w.ori), tuple(tuple(int(v) for v in c) for c in w.crates))
            if ns not in seen:
                seen[ns] = dist + 1
                q.append(ns)
    return -1


def _free_cells(lay: Layout, exclude: set | None = None) -> list[tuple[int, int]]:
    occ = lay.walls | lay.ice | lay.pit | lay.zone | lay.decor
    ex = set(exclude or set()) | set(lay.pads) | set(lay.pads.values()) | {tuple(c) for c in lay.crates}
    return [(x, y) for y in range(lay.h) for x in range(lay.w) if not occ[y, x] and (x, y) not in ex]


# ---------------------------------------------------------------------- stage generators
def gen_s1_blocked_first(rng: np.random.Generator, schema: Schema, mult: float) -> World:
    """S1 episode 0: a crate against the north wall right in front of the start (facing north), so the first
    contact with a crate is blocked (beyond_empty = 0)."""
    while True:
        n = 7
        lay = _empty(n, n)
        x = int(rng.integers(2, n - 2))
        lay.crates = [(x, 1)]
        s = (x, 2)
        cells = [c for c in _free_cells(lay) if c != s and abs(c[0] - x) + abs(c[1] - 2) >= 3]
        g = cells[int(rng.integers(len(cells)))]
        opt = optimal_steps(lay, s, 0, g, schema)
        if opt >= 4:
            return World(lay, schema, s, 0, g, rng, mult, opt)


def gen_s1(rng: np.random.Generator, schema: Schema, two_crate: bool, mult: float) -> World:
    while True:
        if two_crate:
            n = 9
            lay = _empty(n, n)
            a, b = 2, 5
            lay.walls[1:n - 1, a] = True
            lay.walls[1:n - 1, b] = True
            y1, y2 = (int(v) for v in rng.choice(np.arange(2, n - 2), size=2, replace=False))
            lay.walls[y1, a] = False
            lay.walls[y2, b] = False
            lay.crates = [(a, y1), (b, y2)]
            starts = [(1, y) for y in range(1, n - 1)]
            goals = [(x, y) for x in range(b + 1, n - 1) for y in range(1, n - 1) if (x, y) != (b + 2, y2)]
            s = starts[int(rng.integers(len(starts)))]
            g = goals[int(rng.integers(len(goals)))]
        else:
            n = int(rng.integers(7, 10))
            lay = _empty(n, n)
            for _ in range(int(rng.integers(1, 3))):
                horiz = bool(rng.integers(2))
                ln = int(rng.integers(2, 4))
                x0, y0 = int(rng.integers(2, n - 2)), int(rng.integers(2, n - 2))
                for t in range(ln):
                    x, y = (x0 + t, y0) if horiz else (x0, y0 + t)
                    if 1 <= x < n - 1 and 1 <= y < n - 1:
                        lay.walls[y, x] = True
            inner = [(x, y) for (x, y) in _free_cells(lay) if 2 <= x <= n - 3 and 2 <= y <= n - 3]
            if not inner:
                continue
            for _ in range(int(rng.integers(1, 3))):
                c = inner[int(rng.integers(len(inner)))]
                if c not in lay.crates:
                    lay.crates.append(c)
            cells = _free_cells(lay)
            s, g = (cells[i] for i in rng.choice(len(cells), size=2, replace=False))
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, g, schema)
        if opt >= 4 and (not two_crate or opt >= 12):
            return World(lay, schema, s, ori, g, rng, mult, opt)


def gen_s2(rng: np.random.Generator, schema: Schema, mult: float) -> World:
    while True:
        n = int(rng.integers(9, 12))
        lay = _empty(n, n)
        lay.wall_color = rng.integers(0, 2, size=(n, n))
        vx, hy = int(rng.integers(3, n - 3)), int(rng.integers(3, n - 3))
        lay.walls[1:n - 1, vx] = True
        side = int(rng.integers(2))
        xs = list(range(1, vx) if side == 0 else range(vx + 1, n - 1))
        for x in xs:
            lay.walls[hy, x] = True
        lay.walls[int(rng.integers(1, hy)), vx] = False
        lay.walls[int(rng.integers(hy + 1, n - 1)), vx] = False
        lay.walls[hy, xs[int(rng.integers(len(xs)))]] = False
        for _ in range(int(rng.integers(1, 4))):
            fc = _free_cells(lay)
            x, y = fc[int(rng.integers(len(fc)))]
            lay.decor[y, x] = True
        cells = _free_cells(lay)
        open_cells = [c for c in cells if _open(lay, c)]
        if not open_cells:
            continue
        s = open_cells[int(rng.integers(len(open_cells)))]
        g = [c for c in cells if c != s][int(rng.integers(len(cells) - 1))]
        ori = int(rng.integers(4))
        if not 10 <= _pos_dist(lay, s, g) <= 20:  # cheap filter before the exact BFS over (position, orientation)
            continue
        if schema.rec_pair != (0, 0):
            spots = [c for c in open_cells if c not in (s, g) and abs(c[0] - s[0]) + abs(c[1] - s[1]) >= 2
                     and abs(c[0] - g[0]) + abs(c[1] - g[1]) >= 2]
            if not spots:
                continue
            rc = spots[int(rng.integers(len(spots)))]
            if schema.rec_is_crate:
                lay.crates = [rc]
                lay.rec_crate = 0
            else:
                lay.walls[rc[1], rc[0]] = True
                lay.rec_wall = rc
        opt = optimal_steps(lay, s, ori, g, schema)
        if 16 <= opt <= 22:
            return World(lay, schema, s, ori, g, rng, mult, opt)


def _pos_dist(lay: Layout, s: tuple, g: tuple) -> int:
    """Shortest 4-neighbour path length over wall-free cells (ignores orientation; a lower bound of optimal)."""
    seen = {s: 0}
    q = deque([s])
    while q:
        c = q.popleft()
        if c == g:
            return seen[c]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < lay.w and 0 <= n[1] < lay.h and not lay.walls[n[1], n[0]] and n not in seen:
                seen[n] = seen[c] + 1
                q.append(n)
    return 10_000


def _open(lay: Layout, c: tuple) -> bool:
    """No entity on the cell or on its four neighbours (S2 episodes start in open floor)."""
    occ = lay.walls | lay.ice | lay.pit | lay.zone | lay.decor
    x, y = c
    return not any(occ[y + dy, x + dx] for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))


def _flip(lay: Layout, cells: list) -> tuple[Layout, list]:
    """Mirror a layout left-right (a layout change, not a frame change)."""
    w = lay.w
    out = Layout(lay.w, lay.h, lay.walls[:, ::-1].copy(), lay.ice[:, ::-1].copy(), lay.pit[:, ::-1].copy(),
                 lay.zone[:, ::-1].copy(), lay.decor[:, ::-1].copy(),
                 {(w - 1 - x, y): (w - 1 - ox, oy) for (x, y), (ox, oy) in lay.pads.items()},
                 [(w - 1 - x, y) for (x, y) in lay.crates])
    return out, [(w - 1 - x, y) for (x, y) in cells]


def _decorate(rng: np.random.Generator, lay: Layout, keep: set, k: int) -> None:
    for _ in range(k):
        fc = [c for c in _free_cells(lay) if c not in keep]
        if not fc:
            return
        x, y = fc[int(rng.integers(len(fc)))]
        lay.decor[y, x] = True


def gen_s3a(rng: np.random.Generator, schema: Schema, mult: float) -> World:
    """Ice corridor below the goal room: entering it from the west slides past the ice door into a pit."""
    while True:
        W, H = int(rng.integers(10, 12)), int(rng.integers(9, 11))
        lay = _empty(W, H)
        yw, yc, yb = 3, 4, 5
        lay.walls[yw, :] = True
        lay.walls[yb, :] = True
        di = int(rng.integers(3, W - 5))
        lay.walls[yw, di] = False  # ice door
        lay.walls[yw, W - 2] = False  # rough door
        lay.walls[yb, 1] = False  # corridor entry from the start room
        lay.walls[yb, W - 2] = False  # east column
        lay.ice[yc, 2:W - 3] = True
        lay.pit[yc, W - 3] = True
        goal = (di + int(rng.integers(-1, 2)), int(rng.integers(1, yw)))
        starts = [(x, y) for x in range(1, W // 2) for y in range(yb + 1, H - 1)]
        s = starts[int(rng.integers(len(starts)))]
        _decorate(rng, lay, {s, goal} | {(x, y) for x in (1, W - 2) for y in range(H)}, int(rng.integers(0, 3)))
        cells = [s, goal]
        if rng.integers(2):
            lay, cells = _flip(lay, cells)
        s, goal = cells
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, goal, schema)
        if opt > 0:
            return World(lay, schema, s, ori, goal, rng, mult, opt)


def gen_s3b(rng: np.random.Generator, schema: Schema, mult: float) -> World:
    """Room bisected by a full wall; a beacon-matched pad pair in a non-greedy corner crosses it."""
    while True:
        W, H = int(rng.integers(9, 12)), int(rng.integers(9, 12))
        lay = _empty(W, H)
        yw = int(rng.integers(4, H - 4))
        lay.walls[yw, :] = True
        goal = (int(rng.integers(W // 2, W - 1)), int(rng.integers(1, yw)))
        s = (int(rng.integers(W // 2, W - 1)), int(rng.integers(yw + 1, H - 1)))
        pad_in = (1, H - 2)
        pad_out = (1, 1)
        lay.pads = {pad_in: pad_out}
        _decorate(rng, lay, {s, goal, pad_in, pad_out}, int(rng.integers(0, 3)))
        cells = [s, goal]
        if rng.integers(2):
            lay, cells = _flip(lay, cells)
        s, goal = cells
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, goal, schema)
        if opt > 0:
            return World(lay, schema, s, ori, goal, rng, mult, opt)


def gen_s3c(rng: np.random.Generator, schema: Schema, mult: float) -> World:
    """Two platforms joined only by an L-shaped mirror-zone bridge over pits."""
    while True:
        W, H = int(rng.integers(9, 12)), int(rng.integers(10, 12))
        lay = _empty(W, H)
        top, bot = 2, H - 4  # pit band rows top+1 .. bot-1
        lay.pit[top + 1:bot, 1:W - 1] = True
        bx = int(rng.integers(2, W - 6))
        bl = int(rng.integers(2, 4))
        ym = int(rng.integers(top + 1, bot))
        for y in range(top + 1, ym + 1):
            lay.pit[y, bx] = False
            lay.zone[y, bx] = True
        for x in range(bx, bx + bl + 1):
            lay.pit[ym, x] = False
            lay.zone[ym, x] = True
        for y in range(ym, bot):
            lay.pit[y, bx + bl] = False
            lay.zone[y, bx + bl] = True
        goal = (int(rng.integers(1, W - 1)), int(rng.integers(1, top + 1)))
        s = (int(rng.integers(1, W - 1)), int(rng.integers(bot, H - 1)))
        cells = [s, goal]
        if rng.integers(2):
            lay, cells = _flip(lay, cells)
        s, goal = cells
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, goal, schema)
        if opt > 0:
            return World(lay, schema, s, ori, goal, rng, mult, opt)


# ---------------------------------------------------------------------- stage specs
def stage_schemas(seed: int) -> dict:
    """Schemas: S1 (6 actions, identity frame), S2 domains D0..D3 (8 actions, O(2) frames, one recombinant
    prototype each: S1's crate (even domains) or wall (odd domains) kind code + a novel colour), the ladder and
    cube schemas of N1a, N1b, N2 (D0..D3), N3a, N3b, N3c."""
    out = {"S1": make_schema(np.random.default_rng([int(seed), 7_001, 1]), n_act=6, opaque_frame=False, distractors=False)}
    s1 = out["S1"]
    for dmn in range(S2_DOMAINS):
        g = np.random.default_rng([int(seed), 7_001, 2, dmn])
        sc = make_schema(g, n_act=8, opaque_frame=True, distractors=True)
        crate = dmn % 2 == 0
        sc.rec_pair = (s1.k_kind, s1.kind_vals["crate" if crate else "wall"])
        sc.rec_color = int(g.integers(200_000, 300_000))
        sc.rec_is_crate = crate
        out[f"S2_D{dmn}"] = sc
    out["N1a"] = make_ladder_schema(np.random.default_rng([int(seed), 7_001, 51]), 10, 0)
    out["N1b"] = make_cube_schema(np.random.default_rng([int(seed), 7_001, 52]))
    for dmn in range(S2_DOMAINS):
        out[f"N2_D{dmn}"] = make_ladder_schema(np.random.default_rng([int(seed), 7_001, 53, dmn]), N2_LENGTHS[dmn], 2)
    out["N3a"] = make_ladder_schema(np.random.default_rng([int(seed), 7_001, 54]), 12, 2)
    out["N3b"] = make_ladder_schema(np.random.default_rng([int(seed), 7_001, 55]), 10, 2)
    out["N3c"] = make_cube_schema(np.random.default_rng([int(seed), 7_001, 56]))
    return out


def s2_domain(stage: str, ep: int) -> int:
    if stage in ("S2", "N2"):
        return ep // S2_EPS_PER_DOMAIN
    return ep % S2_DOMAINS


def episode_world(seed: int, stage: str, ep: int, schemas: dict):
    rng = np.random.default_rng([int(seed), 9_013, STAGE_CODES.get(stage, 99), int(ep)])
    if stage in ("S1", "N4_S1", "S4_S1"):
        if stage == "S1" and ep == 0:
            return gen_s1_blocked_first(rng, schemas["S1"], BUDGET[stage])
        return gen_s1(rng, schemas["S1"], two_crate=(ep % 2 == 1), mult=BUDGET[stage])
    if stage in ("S2", "N4_S2", "S4_S2"):
        return gen_s2(rng, schemas[f"S2_D{s2_domain(stage, ep)}"], BUDGET[stage])
    if stage in ("N1a", "N4_N1a"):
        return LadderWorld(schemas["N1a"], rng, start=int(rng.integers(0, 4)), goal_kind=GK_MAX_VAL, target=-1, budget=20)
    if stage == "N1b":
        return CubeWorld(schemas["N1b"], rng, fixed=True, n_trials=4, trial_steps=5)
    if stage in ("N2", "N4_N2"):
        dmn = s2_domain(stage, ep)
        sc = schemas[f"N2_D{dmn}"]
        M = sc.M
        first = (ep % S2_EPS_PER_DOMAIN == 0) if stage == "N2" else ep < S2_DOMAINS
        if first:
            st = int(rng.integers(1, M - 2))
            return LadderWorld(sc, rng, start=st, goal_kind=GK_MAX_VAL, target=-1, budget=sc.n_act + M + 6)
        st, tg = (int(x) for x in rng.choice(M, size=2, replace=False))
        w = LadderWorld(sc, rng, start=st, goal_kind=GK_ATTR, target=tg, budget=1)
        w.max_steps = int(np.ceil(1.75 * w.optimal)) + M
        return w
    if stage == "N3a":
        st, tg = 2 + int(rng.integers(2)), 10 + int(rng.integers(2))
        return LadderWorld(schemas["N3a"], rng, start=st, goal_kind=GK_ATTR, target=tg, budget=22 if ep == 0 else 10,
                           barrier=6, wrap=True)
    if stage == "N3b":
        return LadderWorld(schemas["N3b"], rng, start=int(rng.integers(0, 4)), goal_kind=GK_MAX_VAL, target=-1,
                           budget=16, cliff=7, solve_rule=1)
    if stage == "N3c":
        return CubeWorld(schemas["N3c"], rng, fixed=False, n_trials=4, trial_steps=5)
    return {"S3a": gen_s3a, "S3b": gen_s3b, "S3c": gen_s3c}[stage](rng, schemas[stage], BUDGET[stage])


# ---------------------------------------------------------------------- ladders (d_c = 0, total order)
L_INC, L_DEC, L_J2, L_NOOP, L_HARV = range(5)  # canonical ladder actions; 5.. distractors


@dataclass
class LadderSchema:
    act_ids: np.ndarray  # raw id per canonical ladder action (incl. distractors)
    codes: np.ndarray  # opaque tier code per true rank (shuffled)
    k_tier: int
    k_kind: int
    v_basket: int
    M: int
    n_act: int


def make_ladder_schema(rng: np.random.Generator, M: int, n_dist: int) -> LadderSchema:
    na = 5 + int(n_dist)
    ids = rng.choice(np.arange(100, 1_000_000), size=na + M + 3, replace=False)
    return LadderSchema(ids[:na].astype(np.int64), ids[na:na + M].astype(np.int64), int(ids[na + M]),
                        int(ids[na + M + 1]), int(ids[na + M + 2]), int(M), na)


class LadderWorld:
    """Clamped ladder of M opaque tiers: inc min(r+1, M-1), dec max(r-1, 0), jump2 min(r+2, M-1), noop, distractors,
    and a binary harvest commit (partner = the basket) paying R(r) = -2 + 14 r_n + 2.5 r_n^2, r_n = r / (M - 1), that
    ends the episode; every unary step costs 0.2. Options: an impassable barrier above tier b (inc(b) = b,
    jump2(b-1) = b-1, jump2(b) = b), a modular wrap dec(0) = M - 1, a toxicity cliff R(r >= cliff) = -12.
    Solve rule (GK_MAX_VAL): 0 = harvest at the payout-maximizing tier, 1 = net return >= 0.80 x the best net
    return reachable within the budget; GK_ATTR: the token reaches the target tier."""

    def __init__(self, sc: LadderSchema, rng: np.random.Generator, start: int, goal_kind: int, target: int, budget: int,
                 barrier: int = -1, wrap: bool = False, cliff: int = -1, solve_rule: int = 0) -> None:
        self.sc, self.M = sc, sc.M
        self.r, self.start = int(start), int(start)
        self.goal_kind, self.target = int(goal_kind), int(target)
        self.barrier, self.wrap, self.cliff, self.solve_rule = int(barrier), bool(wrap), int(cliff), int(solve_rule)
        self.steps = 0
        self.max_steps = int(budget)
        self.ret = 0.0
        self.last_reward = 0.0
        self.harvested = -1
        self.failed = False
        self._ids = rng.choice(np.arange(1_000, 10_000_000), size=2, replace=False).astype(np.int64)
        dist = self._dist_from(self.start)
        if self.goal_kind == GK_ATTR:
            self.optimal = int(dist[self.target])
        else:
            vals = np.array([self.payout(t) + STEP_COST * dist[t] if dist[t] < 10_000 else -1e9 for t in range(self.M)])
            self.best_tier = int(np.argmax([self.payout(t) for t in range(self.M)]))
            self.r_star = float(vals.max())
            self.optimal = int(dist[int(np.argmax(vals))]) + 1

    def trans(self, r: int, a: int) -> int:
        M = self.M
        if a == L_INC:
            return r if r == self.barrier else min(r + 1, M - 1)
        if a == L_DEC:
            return M - 1 if (self.wrap and r == 0) else max(r - 1, 0)
        if a == L_J2:
            return r if self.barrier >= 0 and r in (self.barrier - 1, self.barrier) else min(r + 2, M - 1)
        return r

    def _dist_from(self, s: int) -> np.ndarray:
        dist = np.full(self.M, 10_000, dtype=np.int64)
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for a in (L_INC, L_DEC, L_J2):
                w = self.trans(u, a)
                if dist[w] > dist[u] + 1:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return dist

    def payout(self, r: int) -> float:
        if self.cliff >= 0 and r >= self.cliff:
            return -12.0
        rn = r / max(self.M - 1, 1)
        return -2.0 + 14.0 * rn + 2.5 * rn * rn

    def step(self, a: int) -> bool:
        self.steps += 1
        if a == L_HARV:
            rew = self.payout(self.r)
            self.harvested = self.r
        else:
            self.r = self.trans(self.r, a)
            rew = STEP_COST
        self.last_reward = rew
        self.ret += rew
        return self.solved()

    def solved(self) -> bool:
        if self.goal_kind == GK_ATTR:
            return self.r == self.target
        if self.harvested < 0:
            return False
        if self.solve_rule == 0:
            return self.harvested == self.best_tier
        return self.ret >= 0.80 * self.r_star - 1e-9

    def done(self) -> bool:
        return self.solved() or self.harvested >= 0 or self.steps >= self.max_steps

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw))[0])

    def observe(self) -> Obs:
        sc = self.sc
        ents = [(int(self._ids[0]), [(sc.k_kind, sc.v_basket)], 0, 0),
                (int(self._ids[1]), [(sc.k_tier, int(sc.codes[self.r]))], 0, 0)]
        gk = self.goal_kind
        ga = (sc.k_tier, int(sc.codes[self.target])) if gk == GK_ATTR else (0, 0)
        return _pack(ents, sc, self.solved(), False, 0, None, gk, goal_attr=ga, reward=self.last_reward,
                     budget=self.max_steps - self.steps, partner={int(sc.act_ids[L_HARV]): 0})


# ---------------------------------------------------------------------- bounded cube (d_c = 0, d_v = 3)
CUBE_EFF = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]  # potion effect classes: set cv_j := s
C_DEPOSIT, C_END = 6, 7


@dataclass
class CubeSchema:
    act_ids: np.ndarray  # 6 potions, deposit, end_trial
    k_kind: int
    v_stone: int
    v_cauldron: int


def make_cube_schema(rng: np.random.Generator) -> CubeSchema:
    ids = rng.choice(np.arange(100, 1_000_000), size=11, replace=False)
    return CubeSchema(ids[:8].astype(np.int64), int(ids[8]), int(ids[9]), int(ids[10]))


def cube_payout(z: np.ndarray) -> float:
    return float(3.0 * z[0] + 3.0 * z[1] + 6.0 * z[2] - 2.0)


CORNERS = np.array([[-1 + 2 * ((i >> j) & 1) for j in range(3)] for i in range(8)], dtype=np.float64)


class CubeWorld:
    """Episode of n_trials trials on {-1, 1}^3: potions set one coordinate (cost 0.2), deposit pays
    R(z) = 3 z1 + 3 z2 + 6 z3 - 2 and ends the trial, end_trial ends it with 0; a trial also ends after trial_steps.
    fixed: N1b (reference potion map, uniformly random trial starts); else N3c (a fresh random potion bijection per
    episode; trial 1 from a corner with <= 1 positive coordinate, trials 2-4 without replacement from the other
    seven corners). Solved: mean net return of trials 3-4 >= 0.75 x the oracle's."""

    def __init__(self, sc: CubeSchema, rng: np.random.Generator, fixed: bool, n_trials: int, trial_steps: int) -> None:
        self.sc = sc
        self.perm = np.arange(6) if fixed else rng.permutation(6)
        if fixed:
            starts = [CORNERS[int(rng.integers(8))] for _ in range(n_trials)]
        else:
            low = [c for c in CORNERS if (c > 0).sum() <= 1]
            first = low[int(rng.integers(len(low)))]
            rest = [c for c in CORNERS if not np.all(c > 0) and not np.array_equal(c, first)]
            pick = rng.choice(len(rest), size=n_trials - 1, replace=False)
            starts = [first] + [rest[int(i)] for i in pick]
        self.starts = [np.array(c) for c in starts]
        self.n_trials, self.trial_steps = int(n_trials), int(trial_steps)
        self.z = self.starts[0].copy()
        self.trial = 0
        self.tsteps = 0
        self.steps = 0
        self.max_steps = self.n_trials * self.trial_steps
        self.cur = 0.0
        self.trial_returns: list[float] = []
        self.oracle = [self._oracle(c) for c in self.starts]
        self.reset_flag = 1
        self.last_reward = 0.0
        self.ret = 0.0
        self.failed = False
        self.optimal = int(sum(int((c < 0).sum()) + 1 for c in self.starts))
        self._ids = rng.choice(np.arange(1_000, 10_000_000), size=2, replace=False).astype(np.int64)

    def _oracle(self, z0: np.ndarray) -> float:
        ham = (CORNERS != z0[None, :]).sum(axis=1)
        vals = [cube_payout(c) + STEP_COST * h for c, h in zip(CORNERS, ham) if h <= self.trial_steps - 1]
        return float(max(vals))

    def step(self, a: int) -> bool:
        self.steps += 1
        self.tsteps += 1
        self.reset_flag = 0
        end = False
        if a < 6:
            j, sg = CUBE_EFF[int(self.perm[a])]
            self.z[j] = float(sg)
            rew = STEP_COST
        elif a == C_DEPOSIT:
            rew = cube_payout(self.z)
            end = True
        else:
            rew = 0.0
            end = True
        self.last_reward = rew
        self.cur += rew
        self.ret += rew
        if end or self.tsteps >= self.trial_steps:
            self.trial_returns.append(self.cur)
            self.trial += 1
            self.cur = 0.0
            self.tsteps = 0
            if self.trial < self.n_trials:
                self.z = self.starts[self.trial].copy()
                self.reset_flag = 1
        return self.solved()

    def done(self) -> bool:
        return self.trial >= self.n_trials

    def solved(self) -> bool:
        if not self.done():
            return False
        return float(np.mean(self.trial_returns[2:4])) >= 0.75 * float(np.mean(self.oracle[2:4])) - 1e-9

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw))[0])

    def observe(self) -> Obs:
        sc = self.sc
        ents = [(int(self._ids[0]), [(sc.k_kind, sc.v_cauldron)], 0, 0),
                (int(self._ids[1]), [(sc.k_kind, sc.v_stone)], 0, 0)]
        part = {int(sc.act_ids[C_DEPOSIT]): 0, int(sc.act_ids[C_END]): 0}
        return _pack(ents, sc, self.solved(), False, 0, None, GK_MAX_VAL, reward=self.last_reward,
                     budget=self.trial_steps - self.tsteps, trial_reset=self.reset_flag, cvs={1: self.z.copy()}, dv=3,
                     partner=part)


# ---------------------------------------------------------------------- cross-dimensional test domains
class LineWorld:
    """Signed number line (d = 1): actions +1, -1, noop (+ distractors); one discrete focal state."""

    N_CANON = 3

    def __init__(self, seed: int, n_act: int, sign: int, offset: int, length: int, start: int, goal: int) -> None:
        rng = np.random.default_rng([int(seed), 31])
        ids = rng.choice(np.arange(100, 100_000), size=n_act + 6, replace=False)
        self.act_ids = ids[:n_act].astype(np.int64)
        self.k_kind, self.k_tag = int(ids[n_act]), int(ids[n_act + 1])
        self.v_wall, self.v_goal, self.v_focal = int(ids[n_act + 2]), int(ids[n_act + 3]), int(ids[n_act + 4])
        self.sign, self.offset, self.length = int(sign), int(offset), int(length)
        self.pos, self.goal = int(start), int(goal)
        self.steps = 0
        self.max_steps = 4 * abs(goal - start) + 4 * n_act + 8
        self.optimal = abs(goal - start)
        self.ret = 0.0
        self.failed = False
        self._ids = rng.integers(1_000, 10_000_000, size=length + 4)

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.act_ids == int(raw))[0])

    def step(self, a: int) -> bool:
        self.steps += 1
        self.ret += STEP_COST
        nxt = self.pos + (1 if a == 0 else -1 if a == 1 else 0)
        if 1 <= nxt <= self.length - 2:
            self.pos = nxt
        return self.solved()

    def solved(self) -> bool:
        return self.pos == self.goal

    def done(self) -> bool:
        return self.solved() or self.steps >= self.max_steps

    def observe(self) -> Obs:
        ents = [(int(self._ids[0]), [(self.k_kind, self.v_wall)], 0, 0),
                (int(self._ids[1]), [(self.k_kind, self.v_wall)], self.length - 1, 0),
                (int(self._ids[2]), [(self.k_kind, self.v_goal)], self.goal, 0),
                (int(self._ids[3]), [(self.k_tag, self.v_focal)], self.pos, 0)]
        sc = Schema(self.act_ids, np.zeros(0), 0, 0, 0, 0, 0, {}, np.zeros(0), np.eye(2, dtype=np.int64), np.zeros(2), False)
        return _pack(ents, sc, self.solved(), False, 1, lambda x, y: (float(self.sign * x + self.offset), 0.0), goal_kind=0,
                     reward=STEP_COST if self.steps else 0.0, budget=self.max_steps - self.steps)


class TableWorld:
    """Pure relational domain (d = 0): one focal entity whose opaque code is the current node; canonical actions
    follow T[a, u] (rows beyond T.shape[0] are distractors without effect); GK_ATTR goal node."""

    def __init__(self, seed: int, T: np.ndarray, n_act: int, start: int, goal: int, budget: int | None = None) -> None:
        rng = np.random.default_rng([int(seed), 37])
        self.T = np.asarray(T, dtype=np.int64)
        self.M = int(self.T.shape[1])
        ids = rng.choice(np.arange(100, 100_000), size=n_act + self.M + 3, replace=False)
        self.act_ids = ids[:n_act].astype(np.int64)
        self.codes = ids[n_act:n_act + self.M].astype(np.int64)
        self.k_node = int(ids[n_act + self.M])
        self.node, self.goal = int(start), int(goal)
        self.steps = 0
        self.max_steps = int(budget) if budget is not None else 6 * self.M + 4 * n_act
        self.ret = 0.0
        self.failed = False
        self._fid = int(rng.integers(1_000, 10_000_000))
        dist = {self.node: 0}
        q = deque([self.node])
        while q:
            u = q.popleft()
            for a in range(self.T.shape[0]):
                w = int(self.T[a, u])
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        self.optimal = int(dist.get(self.goal, -1))

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.act_ids == int(raw))[0])

    def step(self, a: int) -> bool:
        self.steps += 1
        self.ret += STEP_COST
        if a < self.T.shape[0]:
            self.node = int(self.T[a, self.node])
        return self.solved()

    def solved(self) -> bool:
        return self.node == self.goal

    def done(self) -> bool:
        return self.solved() or self.steps >= self.max_steps

    def observe(self) -> Obs:
        ents = [(self._fid, [(self.k_node, int(self.codes[self.node]))], 0, 0)]
        sc = Schema(self.act_ids, np.zeros(0), 0, 0, 0, 0, 0, {}, np.zeros(0), np.eye(2, dtype=np.int64), np.zeros(2), False)
        return _pack(ents, sc, self.solved(), False, 0, None, goal_kind=GK_ATTR, goal_attr=(self.k_node, int(self.codes[self.goal])),
                     reward=STEP_COST if self.steps else 0.0, budget=self.max_steps - self.steps)


def cycle_table(M: int) -> np.ndarray:
    u = np.arange(M)
    return np.stack([(u + 1) % M, (u - 1) % M, (u + 2) % M, u])


def y_table() -> np.ndarray:
    """7-state Y: 0 -> 2, 1 -> 2, 2 -> 3 -> 4 -> 5 -> 6 (unique sink 6, image size 5); a 7-cycle makes every
    state reachable."""
    a = np.array([2, 2, 3, 4, 5, 6, 6])
    r = (np.arange(7) + 1) % 7
    return np.stack([a, r])
