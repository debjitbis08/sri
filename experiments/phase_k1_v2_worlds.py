"""K.1-v2 benchmark worlds (docs/phase-k1-v2-spec.md §4): deterministic opaque-ID worlds in the numeric perimeter format.

Stages: S1_spatial_teach (12) -> S2_multi_domain_analogy (4 domains x 3) -> S3a_ice_slide / S3b_nonlocal_portal /
S3c_hazard_mirror_bridge (12 each, layouts shifted every episode) -> S4_frozen_retention (8 S1 + 8 S2).
Test domains for the cross-dimensional gate: a signed number line (d = 1) and a 6-node directed cyclic graph (d = 0).

Ground truth (never visible to the agent), oriented plane: canonical actions 0 turn_left, 1 turn_right,
2 forward, 3 backward, 4 noop, 5 interact, 6.. distractors (no effect); orientations 0 N(0,-1), 1 E(1,0),
2 S(0,1), 3 W(-1,0). Translations into a crate push it when the cell beyond holds no entity. Walls and
crates block the focal; ice continues a move while the focal stands on ice and the next cell is not blocked;
stepping onto a pad teleports to the pad exit with the same beacon; entering a pit ends the episode in
failure; while the focal stands on a mirror zone, turn direction and forward/backward polarity invert.
Each schema draws fresh opaque action IDs, orientation codes, attribute keys and values; S2/S3 schemas
report coordinates through a random O(2) element (a D_4 matrix on the integer lattice) plus an offset.
Observations: (ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags), flags = (solved, failed).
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
STAGE_CODES = {"S1": 1, "S2": 2, "S3a": 31, "S3b": 32, "S3c": 33, "S4_S1": 41, "S4_S2": 42}
STAGE_EPISODES = {"S1": 12, "S2": 12, "S3a": 12, "S3b": 12, "S3c": 12, "S4_S1": 8, "S4_S2": 8}
S2_DOMAINS = 4
S2_EPS_PER_DOMAIN = 3
BUDGET = {"S1": 2.5, "S2": 1.85, "S3a": 1.85, "S3b": 1.85, "S3c": 1.85, "S4_S1": 2.5, "S4_S2": 1.85}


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
                    if sc.distractors and lay.wall_color is not None:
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
        for c in self.crates:
            ents.append((int(self._ids[k]), [(sc.k_kind, kv["crate"])], int(c[0]), int(c[1])))
            k += 1
        goal_id = int(self._ids[k])
        ents.append((goal_id, [(sc.k_kind, kv["goal"])], int(self.goal[0]), int(self.goal[1])))
        focal_attrs = [(sc.k_ori, int(sc.ori_codes[self.ori]))]
        if sc.distractors:
            focal_attrs.append((sc.k_focal_extra, int(sc.colors[0])))
        ents.append((int(self._ids[k + 1]), focal_attrs, int(self.pos[0]), int(self.pos[1])))
        return _pack(ents, sc, self.solved(), self.failed, 2, lambda x, y: self._rep(x, y), goal_kind=0)

    def canon_of_raw(self, raw_act: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw_act))[0])


def _pack(ents, sc, solved, failed, d, rep, goal_kind, goal_attr=(0, 0)) -> Obs:
    ids = np.array([e[0] for e in ents], dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    disc, cont = [], []
    for i, (eid, attrs, x, y) in enumerate(ents):
        r = int(rank[i])
        for kk, vv in attrs:
            disc.append((r, kk, vv))
        if d > 0:
            rx, ry = rep(x, y)
            row = [r, 1.0, rx, ry if d > 1 else 0.0, 0.0]
            if d == 1:
                row = [r, 1.0, rx, 0.0, 0.0]
            cont.append(tuple(row))
    disc_a = np.array(sorted(disc), dtype=np.int64).reshape(-1, 3)
    cont_a = np.array(sorted(cont), dtype=np.float64).reshape(-1, 2 + D_MAX)
    na = sc.act_ids.size
    acts = np.stack([sc.act_ids, -np.ones(na, np.int64), -np.ones(na, np.int64)], axis=1)
    acts = acts[np.argsort(sc.act_ids)]
    focal = int(rank[len(ents) - 1])
    if goal_kind == 0:
        goals = np.array([[0.0, float(focal), float(rank[len(ents) - 2]), 0, 0, 0, 0, 0]], dtype=np.float64)
    else:
        goals = np.array([[1.0, float(focal), -1.0, float(goal_attr[0]), float(goal_attr[1]), 0, 0, 0]], dtype=np.float64)
    flags = np.array([int(solved), int(failed)], dtype=np.int64)
    return Obs(ids[order], np.array([focal], dtype=np.int64), disc_a, cont_a, np.array([d], dtype=np.int64),
               np.zeros((0, 3), np.int64), acts, goals, np.zeros(0, np.int64), flags)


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
    """Schemas: S1 (6 actions, identity frame), S2 domains D0..D3 and S3a/b/c (8 actions, O(2) frames)."""
    out = {"S1": make_schema(np.random.default_rng([int(seed), 7_001, 1]), n_act=6, opaque_frame=False, distractors=False)}
    for dmn in range(S2_DOMAINS):
        out[f"S2_D{dmn}"] = make_schema(np.random.default_rng([int(seed), 7_001, 2, dmn]), n_act=8, opaque_frame=True,
                                        distractors=True)
    for name, code in (("S3a", 31), ("S3b", 32), ("S3c", 33)):
        out[name] = make_schema(np.random.default_rng([int(seed), 7_001, code]), n_act=8, opaque_frame=True, distractors=False)
    return out


def s2_domain(stage: str, ep: int) -> int:
    if stage == "S2":
        return ep // S2_EPS_PER_DOMAIN
    return ep % S2_DOMAINS


def episode_world(seed: int, stage: str, ep: int, schemas: dict) -> World:
    rng = np.random.default_rng([int(seed), 9_013, STAGE_CODES[stage], int(ep)])
    mult = BUDGET[stage]
    if stage in ("S1", "S4_S1"):
        return gen_s1(rng, schemas["S1"], two_crate=(ep % 2 == 1), mult=mult)
    if stage in ("S2", "S4_S2"):
        return gen_s2(rng, schemas[f"S2_D{s2_domain(stage, ep)}"], mult)
    return {"S3a": gen_s3a, "S3b": gen_s3b, "S3c": gen_s3c}[stage](rng, schemas[stage], mult)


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
        self._ids = rng.integers(1_000, 10_000_000, size=length + 4)

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.act_ids == int(raw))[0])

    def step(self, a: int) -> bool:
        self.steps += 1
        nxt = self.pos + (1 if a == 0 else -1 if a == 1 else 0)
        if 1 <= nxt <= self.length - 2:
            self.pos = nxt
        return self.solved()

    def solved(self) -> bool:
        return self.pos == self.goal

    def observe(self) -> Obs:
        ents = [(int(self._ids[0]), [(self.k_kind, self.v_wall)], 0, 0),
                (int(self._ids[1]), [(self.k_kind, self.v_wall)], self.length - 1, 0),
                (int(self._ids[2]), [(self.k_kind, self.v_goal)], self.goal, 0),
                (int(self._ids[3]), [(self.k_tag, self.v_focal)], self.pos, 0)]
        sc = Schema(self.act_ids, np.zeros(0), 0, 0, 0, 0, 0, {}, np.zeros(0), np.eye(2, dtype=np.int64), np.zeros(2), False)
        return _pack(ents, sc, self.solved(), False, 1, lambda x, y: (float(self.sign * x + self.offset), 0.0), goal_kind=0)


class GraphWorld:
    """Pure relational domain (d = 0): a directed 6-node cycle with step, back, skip-2, noop (+ distractors)."""

    M = 6

    def __init__(self, seed: int, n_act: int, start: int, goal: int) -> None:
        rng = np.random.default_rng([int(seed), 37])
        ids = rng.choice(np.arange(100, 100_000), size=n_act + self.M + 3, replace=False)
        self.act_ids = ids[:n_act].astype(np.int64)
        self.codes = ids[n_act:n_act + self.M].astype(np.int64)
        self.k_node = int(ids[n_act + self.M])
        self.node, self.goal = int(start), int(goal)
        self.steps = 0
        self.max_steps = 6 * self.M + 4 * n_act
        self._fid = int(rng.integers(1_000, 10_000_000))

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.act_ids == int(raw))[0])

    def step(self, a: int) -> bool:
        self.steps += 1
        if a == 0:
            self.node = (self.node + 1) % self.M
        elif a == 1:
            self.node = (self.node - 1) % self.M
        elif a == 2:
            self.node = (self.node + 2) % self.M
        return self.solved()

    def solved(self) -> bool:
        return self.node == self.goal

    def observe(self) -> Obs:
        ents = [(self._fid, [(self.k_node, int(self.codes[self.node]))], 0, 0)]
        sc = Schema(self.act_ids, np.zeros(0), 0, 0, 0, 0, 0, {}, np.zeros(0), np.eye(2, dtype=np.int64), np.zeros(2), False)
        return _pack(ents, sc, self.solved(), False, 0, None, goal_kind=1, goal_attr=(self.k_node, int(self.codes[self.goal])))
