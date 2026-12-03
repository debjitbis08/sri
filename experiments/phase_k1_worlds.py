"""K.1 benchmark stream (docs/phase-k-program.md §3.2): deterministic opaque-ID oriented grid worlds.

Stages: S1_spatial_teach -> S2_opaque_analogy -> S3a_ice_corridor / S3b_nonlocal_portal / S3c_chirality_zone
-> S4_frozen_retention (fresh S1 and S2 layouts).

Ground truth (never visible to the agent): canonical actions 0 turn_left, 1 turn_right, 2 forward,
3 backward, 4 noop, 5 interact; orientations 0 N(0,-1), 1 E(1,0), 2 S(0,1), 3 W(-1,0).
Each schema draws fresh opaque action IDs, orientation codes, attribute keys and kind values; S2/S3
schemas also report coordinates in a random D4 frame plus offset. Observations are numeric arrays in the
perimeter format (ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

DIRS = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], dtype=np.int64)
N_ACT = 6
TL, TR, FWD, BWD, NOOP, INTERACT = range(6)
KINDS = ("wall", "crate", "goal", "ice", "pad", "zone", "decor")
D4 = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
               [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]]], dtype=np.int64)
STAGE_CODES = {"S1": 1, "S2": 2, "S3a": 31, "S3b": 32, "S3c": 33, "S4_S1": 41, "S4_S2": 42, "S1_crate": 5}


@dataclass
class Schema:
    act_ids: np.ndarray  # raw opaque id per canonical action
    ori_codes: np.ndarray  # raw code per canonical orientation
    k_ori: int
    k_kind: int
    k_color: int
    k_focal_extra: int
    kind_vals: dict
    colors: np.ndarray  # distractor wall colours (empty in S1)
    frame: np.ndarray  # 2x2 D4 element applied to reported coordinates
    offset: np.ndarray
    distractors: bool


def make_schema(rng: np.random.Generator, *, opaque_frame: bool, distractors: bool) -> Schema:
    ids = rng.choice(np.arange(100, 100_000), size=N_ACT + 4 + 4 + len(KINDS) + 3, replace=False)
    act_ids = ids[:N_ACT].astype(np.int64)
    ori = ids[N_ACT:N_ACT + 4].astype(np.int64)
    k = ids[N_ACT + 4:N_ACT + 8].astype(np.int64)
    kv = ids[N_ACT + 8:N_ACT + 8 + len(KINDS)].astype(np.int64)
    colors = ids[N_ACT + 8 + len(KINDS):].astype(np.int64) if distractors else np.zeros(0, dtype=np.int64)
    frame = D4[int(rng.integers(8))] if opaque_frame else D4[0]
    offset = rng.integers(-40, 40, size=2).astype(np.int64) if opaque_frame else np.zeros(2, dtype=np.int64)
    return Schema(act_ids, ori, int(k[0]), int(k[1]), int(k[2]), int(k[3]), {n: int(v) for n, v in zip(KINDS, kv)},
                  colors, frame.copy(), offset, distractors)


@dataclass
class Layout:
    w: int
    h: int
    walls: np.ndarray  # bool[h, w]
    ice: np.ndarray
    zone: np.ndarray
    decor: np.ndarray
    pads: dict = field(default_factory=dict)  # (x, y) -> (x_out, y_out)
    crate: tuple | None = None
    wall_color: np.ndarray | None = None  # int index into schema.colors per wall cell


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


class World:
    def __init__(self, lay: Layout, schema: Schema, start: tuple, ori: int, goal: tuple, rng: np.random.Generator,
                 max_steps: int, optimal: int) -> None:
        self.lay, self.sc = lay, schema
        self.pos = np.array(start, dtype=np.int64)
        self.ori = int(ori)
        self.goal = np.array(goal, dtype=np.int64)
        self.crate = None if lay.crate is None else np.array(lay.crate, dtype=np.int64)
        self.max_steps, self.optimal = int(max_steps), int(optimal)
        self.steps = 0
        # stable opaque entity ids for this episode
        n_static = int(lay.walls.sum() + lay.ice.sum() + lay.zone.sum() + lay.decor.sum()) + len(lay.pads) + 4
        raw = rng.integers(1_000, 10_000_000, size=2 * n_static + 16)
        _, first = np.unique(raw, return_index=True)
        self._ids = raw[np.sort(first)][:n_static].astype(np.int64)

    # ------------------------------------------------------------------ dynamics (ground truth)
    def blocked(self, p: np.ndarray, with_crate: bool = True) -> bool:
        x, y = int(p[0]), int(p[1])
        if x < 0 or y < 0 or x >= self.lay.w or y >= self.lay.h or self.lay.walls[y, x]:
            return True
        return bool(with_crate and self.crate is not None and x == self.crate[0] and y == self.crate[1])

    def step(self, canon_act: int) -> bool:
        self.steps += 1
        x, y = int(self.pos[0]), int(self.pos[1])
        if canon_act in (TL, TR):
            d = -1 if canon_act == TL else 1
            if self.lay.zone[y, x]:
                d = -d
            self.ori = (self.ori + d) % 4
        elif canon_act in (FWD, BWD):
            dv = DIRS[self.ori] * (1 if canon_act == FWD else -1)
            tgt = self.pos + dv
            if self.crate is not None and np.array_equal(tgt, self.crate):
                beyond = tgt + dv
                if canon_act == FWD and not self.blocked(beyond):
                    self.crate = beyond
                    self.pos = tgt
            elif not self.blocked(tgt):
                self.pos = tgt
                while self.lay.ice[int(self.pos[1]), int(self.pos[0])] and not self.blocked(self.pos + dv):
                    self.pos = self.pos + dv
                key = (int(self.pos[0]), int(self.pos[1]))
                if key in self.lay.pads:
                    self.pos = np.array(self.lay.pads[key], dtype=np.int64)
        return self.solved()

    def solved(self) -> bool:
        return bool(np.array_equal(self.pos, self.goal))

    # ------------------------------------------------------------------ observation (perimeter numeric arrays)
    def _rep(self, x: int, y: int) -> tuple[float, float]:
        v = self.sc.frame @ np.array([x, y], dtype=np.int64) + self.sc.offset
        return float(v[0]), float(v[1])

    def observe(self) -> Obs:
        sc, lay = self.sc, self.lay
        ents: list[tuple[int, list[tuple[int, int]], int, int]] = []  # (id, attrs, x, y)
        k = 0
        focal_attrs = [(sc.k_ori, int(sc.ori_codes[self.ori]))]
        if sc.distractors:
            focal_attrs.append((sc.k_focal_extra, int(sc.colors[0])))
        for y in range(lay.h):
            for x in range(lay.w):
                if lay.walls[y, x]:
                    a = [(sc.k_kind, sc.kind_vals["wall"])]
                    if sc.distractors and lay.wall_color is not None:
                        a.append((sc.k_color, int(sc.colors[1 + int(lay.wall_color[y, x])])))
                    ents.append((int(self._ids[k]), a, x, y))
                    k += 1
                for nm, grid in (("ice", lay.ice), ("zone", lay.zone), ("decor", lay.decor)):
                    if grid[y, x]:
                        ents.append((int(self._ids[k]), [(sc.k_kind, sc.kind_vals[nm])], x, y))
                        k += 1
        for (px, py) in sorted(lay.pads):
            ents.append((int(self._ids[k]), [(sc.k_kind, sc.kind_vals["pad"])], px, py))
            k += 1
        if self.crate is not None:
            ents.append((int(self._ids[k]), [(sc.k_kind, sc.kind_vals["crate"])], int(self.crate[0]), int(self.crate[1])))
        k += 1
        goal_id = int(self._ids[k + 1])
        ents.append((goal_id, [(sc.k_kind, sc.kind_vals["goal"])], int(self.goal[0]), int(self.goal[1])))
        focal_id = int(self._ids[k + 2])
        ents.append((focal_id, focal_attrs, int(self.pos[0]), int(self.pos[1])))
        ids = np.array([e[0] for e in ents], dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        disc, cont = [], []
        for i, (eid, attrs, x, y) in enumerate(ents):
            r = int(rank[i])
            for kk, vv in attrs:
                disc.append((r, kk, vv))
            rx, ry = self._rep(x, y)
            cont.append((r, 1, 1.0, rx, ry, 0.0))
        disc_a = np.array(sorted(disc), dtype=np.int64).reshape(-1, 3)
        cont_a = np.array(sorted(cont), dtype=np.float64).reshape(-1, 6)
        acts = np.stack([sc.act_ids, -np.ones(N_ACT, np.int64), -np.ones(N_ACT, np.int64)], axis=1)
        acts = acts[np.argsort(sc.act_ids)]
        goals = np.array([[0.0, float(rank[len(ents) - 1]), float(rank[len(ents) - 2]), 0, 0, 0, 0, 0]], dtype=np.float64)
        flags = np.array([int(self.solved()), 0], dtype=np.int64)
        return Obs(ids[order], np.array([int(rank[len(ents) - 1])], dtype=np.int64), disc_a, cont_a,
                   np.full(cont_a.shape[0], 2, dtype=np.int64), np.zeros((0, 3), np.int64), acts, goals,
                   np.zeros(0, np.int64), flags)

    def canon_of_raw(self, raw_act: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw_act))[0])


# ---------------------------------------------------------------------- optimal path (BFS on true dynamics)
def optimal_steps(lay: Layout, start: tuple, ori: int, goal: tuple, schema: Schema, cap: int = 200_000) -> int:
    rng = np.random.default_rng(0)
    w = World(lay, schema, start, ori, goal, rng, 1, 1)
    s0 = (int(start[0]), int(start[1]), int(ori), None if lay.crate is None else tuple(int(v) for v in lay.crate))
    seen = {s0: 0}
    q = deque([s0])
    while q:
        s = q.popleft()
        d = seen[s]
        if (s[0], s[1]) == (int(goal[0]), int(goal[1])):
            return d
        if len(seen) > cap:
            break
        for a in (TL, TR, FWD, BWD):
            w.pos = np.array([s[0], s[1]], dtype=np.int64)
            w.ori = s[2]
            w.crate = None if s[3] is None else np.array(s[3], dtype=np.int64)
            w.step(a)
            ns = (int(w.pos[0]), int(w.pos[1]), int(w.ori), None if w.crate is None else (int(w.crate[0]), int(w.crate[1])))
            if ns not in seen:
                seen[ns] = d + 1
                q.append(ns)
    return -1


def _empty(w: int, h: int) -> Layout:
    walls = np.zeros((h, w), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    z = np.zeros((h, w), dtype=bool)
    return Layout(w, h, walls, z.copy(), z.copy(), z.copy())


def _free_cells(lay: Layout) -> list[tuple[int, int]]:
    occ = lay.walls | lay.ice | lay.zone | lay.decor
    cells = [(x, y) for y in range(lay.h) for x in range(lay.w) if not occ[y, x] and (x, y) not in lay.pads]
    if lay.crate is not None:
        cells = [c for c in cells if c != tuple(lay.crate)]
    return cells


def _budget(opt: int) -> int:
    return 3 * int(opt)


# ---------------------------------------------------------------------- stage generators
def gen_s1(rng: np.random.Generator, schema: Schema, crate: bool = True) -> World:
    while True:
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
        if crate:
            inner = [(x, y) for (x, y) in _free_cells(lay) if 2 <= x <= n - 3 and 2 <= y <= n - 3]
            if not inner:
                continue
            lay.crate = inner[int(rng.integers(len(inner)))]
        cells = _free_cells(lay)
        s, g = (cells[i] for i in rng.choice(len(cells), size=2, replace=False))
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, g, schema)
        if opt >= 4:
            return World(lay, schema, s, ori, g, rng, _budget(opt), opt)


def gen_s2(rng: np.random.Generator, schema: Schema) -> World:
    while True:
        n = int(rng.integers(9, 12))
        lay = _empty(n, n)
        lay.wall_color = rng.integers(0, max(1, len(schema.colors) - 1), size=(n, n))
        vx, hy = int(rng.integers(3, n - 3)), int(rng.integers(3, n - 3))
        lay.walls[1:n - 1, vx] = True
        side = int(rng.integers(2))  # horizontal wall spans one side of the vertical wall
        xs = range(1, vx) if side == 0 else range(vx + 1, n - 1)
        for x in xs:
            lay.walls[hy, x] = True
        # doors: one in each vertical half, one in the horizontal wall
        dy1 = int(rng.integers(1, hy))
        dy2 = int(rng.integers(hy + 1, n - 1))
        lay.walls[dy1, vx] = False
        lay.walls[dy2, vx] = False
        xs = list(xs)
        lay.walls[hy, xs[int(rng.integers(len(xs)))]] = False
        for _ in range(int(rng.integers(1, 4))):
            fc = _free_cells(lay)
            x, y = fc[int(rng.integers(len(fc)))]
            lay.decor[y, x] = True
        cells = _free_cells(lay)
        s, g = (cells[i] for i in rng.choice(len(cells), size=2, replace=False))
        ori = int(rng.integers(4))
        opt = optimal_steps(lay, s, ori, g, schema)
        if 14 <= opt <= 24:
            return World(lay, schema, s, ori, g, rng, _budget(opt), opt)


def _parse(rows: list[str]) -> Layout:
    h, w = len(rows), len(rows[0])
    lay = _empty(w, h)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            lay.walls[y, x] = ch == "#"
            lay.ice[y, x] = ch == "I"
            lay.zone[y, x] = ch == "Z"
    return lay


S3A_ROWS = ["###########",
            "#.........#",
            "#.........#",
            "#.........#",
            "#####.###.#",
            "#.IIIIII#.#",
            "#.#######.#",
            "#.........#",
            "#.........#",
            "#.........#",
            "###########"]
S3B_ROWS = ["###########",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "###########",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "###########"]
S3C_ROWS = ["###########",
            "#.....#####",
            "#.....#####",
            "#####Z#####",
            "#####Z#####",
            "#####ZZZZZ#",
            "#########.#",
            "#.........#",
            "#.........#",
            "#.........#",
            "###########"]


def gen_s3(rng: np.random.Generator, schema: Schema, which: str) -> World:
    if which == "S3a":
        lay = _parse(S3A_ROWS)
        goal = (5, 2)
        starts = [(x, y) for x in range(1, 5) for y in range(7, 10)]
    elif which == "S3b":
        lay = _parse(S3B_ROWS)
        lay.pads = {(1, 9): (1, 1)}
        goal = (8, 2)
        starts = [(x, y) for x in range(6, 10) for y in range(6, 10)]
    else:
        lay = _parse(S3C_ROWS)
        goal = (2, 1)
        starts = [(x, y) for x in range(3, 10) for y in range(7, 10)]
    s = starts[int(rng.integers(len(starts)))]
    ori = int(rng.integers(4))
    opt = optimal_steps(lay, s, ori, goal, schema)
    return World(lay, schema, s, ori, goal, rng, _budget(opt), opt)


# ---------------------------------------------------------------------- stage specs
STAGE_EPISODES = {"S1": 10, "S2": 12, "S3a": 12, "S3b": 12, "S3c": 12, "S4_S1": 8, "S4_S2": 8}


def stage_schemas(seed: int) -> dict[str, Schema]:
    """One schema per stage; S4 reuses the S1 and S2 schemas."""
    out = {}
    for name, code, opaque, distr in (("S1", 1, False, False), ("S2", 2, True, True), ("S3a", 31, True, False),
                                      ("S3b", 32, True, False), ("S3c", 33, True, False)):
        out[name] = make_schema(np.random.default_rng([int(seed), 7_001, code]), opaque_frame=opaque, distractors=distr)
    out["S4_S1"] = out["S1"]
    out["S4_S2"] = out["S2"]
    return out


def episode_world(seed: int, stage: str, ep: int, schemas: dict[str, Schema]) -> World:
    rng = np.random.default_rng([int(seed), 9_013, STAGE_CODES[stage], int(ep)])
    sc = schemas[stage]
    if stage in ("S1", "S4_S1"):
        return gen_s1(rng, sc, crate=True)
    if stage in ("S2", "S4_S2"):
        return gen_s2(rng, sc)
    return gen_s3(rng, sc, stage)
