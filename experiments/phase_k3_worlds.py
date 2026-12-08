"""K.3 benchmark worlds (docs/phase-k3-spec.md §4): deterministic opaque-ID worlds in the numeric perimeter format.

Reused read-only from the frozen K.2 module: the K.1-v2 / K.2 spatial worlds (S1 with the blocked-first crate, S2
domains with one recombinant prototype each) and the clamped ladders. K.3 additions:
  * Family G (d_c = 2, oriented plane, possession): actions TL, TR, FWD, BWD, PICKUP, DROP, TOGGLE, NOOP (+ distractors).
    Items block movement; PICKUP / TOGGLE / DROP act on the cell in front. DROP needs an empty floor
    cell (one entity per cell: no item, door in any state, object or goal). Doors are LOCKED (TOGGLE opens them iff an
    item of kind key is carried), CLOSED (TOGGLE opens), OPEN (passable) or SEALED (impassable, inert). Carrying is the
    edge (focal, rel_carry, item); a carried item has no position. Prompt rooms (GK_PROMPT, no goal row) hold
    (colour, shape) objects; entering any object ends the episode, reward 1 iff it is the referent.
  * Family R (d_c = 0, relational): the focal's node code on a directed cycle (NEXT / PREV); arity-2 partner actions
    TAKE(item), ACTIVATE(switch), PROCESS(vessel), OPEN(gate), PULL(lever); DROP; NOOP. PROCESS turns the vessel
    PROCESSED iff the reagent is carried and the true switch was activated earlier in the episode (a latent bit).
    Failed attempts do not end the episode. Goals are entity-attribute goals (vessel PROCESSED, gate OPEN).
Ground truth (canonical action indices, roles, the latent bit) is never visible to the agent: every action id,
attribute key, value, entity id and prompt token is an opaque integer drawn per schema. The acts rows carry
(id, partner entity or -1, terminal flag) -- terminal = the action ends the episode / trial (ladder harvest).
Stream: S1 -> N1a -> N2 -> R1a -> R1b -> R1c -> R2a -> R2b -> R3a -> R3b -> R3c -> R4.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from experiments import phase_k2_worlds as K2

DIRS = K2.DIRS
O2 = K2.O2
D_MAX, C_MAX = 3, 3
GK_POS, GK_ATTR, GK_MAX_VAL = 0, 1, 2
STEP_COST = -0.2
G_TL, G_TR, G_FWD, G_BWD, G_PICK, G_DROP, G_TOG, G_NOOP = range(8)
LOCKED, CLOSED, OPEN, SEALED = range(4)
STAGE_EPISODES = {"S1": 10, "N1a": 10, "N2": 8, "R1a": 12, "R1b": 18, "R1c": 10, "R2a": 12, "R2b": 12, "R3a": 12,
                  "R3b": 12, "R3c": 16, "R4_S1": 6, "R4_S2": 6, "R4_N1a": 6, "R4_N2": 8, "R4_R1a": 6, "R4_R1b": 6,
                  "R4_R1c": 6}
STAGE_CODES = {"S1": 1, "N1a": 51, "N2": 53, "R1a": 71, "R1b": 72, "R1c": 73, "R2a": 81, "R2b": 82, "R3a": 91,
               "R3b": 92, "R3c": 93, "R4_S1": 101, "R4_S2": 102, "R4_N1a": 103, "R4_N2": 104, "R4_R1a": 105,
               "R4_R1b": 106, "R4_R1c": 107}
N2_LENGTHS = (7, 10, 13, 16)
N2_EPS_PER_DOMAIN = 2
R2A_DOMAINS = 4
R2A_EPS_PER_DOMAIN = 3
R1A_DECOY_EPS = (3, 5, 8, 10)
R1A_BYPASS_EPS = (6, 9)
R1A_CLOSED_EPS = (2, 7)
R3C_SOURCE = 8


# ---------------------------------------------------------------------- perimeter packing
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


def pack(ents, d: int, rep, act_ids: np.ndarray, *, focal_index: int, goal_row=None, edges=(), prompt=(),
         partner=None, terminal=(), solved=False, failed=False, reward=0.0, trial_reset=0) -> Obs:
    """ents: (id, attrs, x or None, y); entities without a position get no cont row. goal_row: (kind, entity index,
    target entity index, key, value, budget) or None (no goal row). edges: (src index, rel, dst index).
    partner: {raw action id: entity index}; terminal: raw action ids that end the episode / trial."""
    ids = np.array([e[0] for e in ents], dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    disc, cont = [], []
    for i, (eid, attrs, x, y) in enumerate(ents):
        r = int(rank[i])
        for kk, vv in attrs:
            disc.append((r, int(kk), int(vv)))
        if d > 0 and x is not None:
            rx, ry = rep(x, y)
            cont.append(tuple([r, 1.0, rx, ry if d > 1 else 0.0, 0.0, 0.0] + [0.0] * C_MAX))
    disc_a = np.array(sorted(disc), dtype=np.int64).reshape(-1, 3)
    cont_a = np.array(sorted(cont), dtype=np.float64).reshape(-1, 3 + D_MAX + C_MAX)
    partner = partner or {}
    term = set(int(t) for t in terminal)
    part = np.array([int(rank[partner[int(a)]]) if int(a) in partner else -1 for a in act_ids], dtype=np.int64)
    tflag = np.array([1 if int(a) in term else 0 for a in act_ids], dtype=np.int64)
    acts = np.stack([act_ids, part, tflag], axis=1)
    acts = acts[np.argsort(act_ids)]
    focal = int(rank[focal_index])
    if goal_row is None:
        goals = np.zeros((0, 8), dtype=np.float64)
    else:
        kind, ge, gt, key, val, budget = goal_row
        goals = np.array([[float(kind), float(rank[ge]), float(rank[gt]) if gt >= 0 else -1.0, float(key), float(val),
                           float(budget), 0.0, 0.0]], dtype=np.float64)
    ed = np.array([(int(rank[a]), int(r), int(rank[b])) for a, r, b in edges], dtype=np.int64).reshape(-1, 3)
    flags = np.array([int(solved), int(failed), int(trial_reset)], dtype=np.int64)
    return Obs(ids[order], np.array([focal], dtype=np.int64), disc_a, cont_a, np.array([d, 0], dtype=np.int64), ed,
               acts, goals, np.asarray(prompt, dtype=np.int64).reshape(-1), flags, np.array([float(reward)]))


# ---------------------------------------------------------------------- K.2 worlds with terminal flags
class Ladder(K2.LadderWorld):
    """K.2 clamped ladder; the harvest row carries the terminal flag. `decreasing` makes the payout peak at rank 0."""

    def __init__(self, *a, decreasing: bool = False, **k) -> None:
        self.decreasing = bool(decreasing)
        super().__init__(*a, **k)

    def payout(self, r: int) -> float:
        if self.decreasing:
            r = self.M - 1 - r
        return super().payout(r)

    def observe(self):
        o = super().observe()
        o.acts[:, 2] = np.where(o.acts[:, 1] >= 0, 1, 0)
        return o


class Spatial:
    """Wrapper of a K.2 spatial world: identical dynamics and observation (no partner actions, no terminal flags)."""

    def __init__(self, w) -> None:
        self.w = w

    def __getattr__(self, name):
        return getattr(self.w, name)

    def observe(self):
        o = self.w.observe()
        o.acts[:, 2] = 0
        return o


# ---------------------------------------------------------------------- family G (grid, possession)
@dataclass
class GSchema:
    act_ids: np.ndarray
    ori_codes: np.ndarray
    k_ori: int
    k_kind: int
    k_color: int
    k_state: int
    k_shape: int
    kinds: dict
    states: np.ndarray
    colors: np.ndarray
    shapes: np.ndarray
    rel_carry: int
    frame: np.ndarray
    offset: np.ndarray
    fn_toks: np.ndarray
    color_toks: np.ndarray
    shape_toks: np.ndarray
    adj_tok: int
    rec_key: tuple = (0, 0)  # (key, value) of a familiar kind code carried by a recombinant key (R2a)
    rec_color: int = 0


G_KINDS = ("wall", "key", "ball", "door", "goal", "box", "crate")


def make_gschema(rng: np.random.Generator, *, n_dist: int, opaque_frame: bool) -> GSchema:
    n_act = 8 + int(n_dist)
    ids = rng.choice(np.arange(100, 2_000_000), size=n_act + 4 + 6 + len(G_KINDS) + 4 + 8 + 3 + 1 + 3 + 3 + 3 + 1,
                     replace=False).astype(np.int64)
    o = 0

    def take(k: int) -> np.ndarray:
        nonlocal o
        out = ids[o:o + k]
        o += k
        return out
    act_ids = take(n_act)
    ori = take(4)
    keys = take(6)
    kv = take(len(G_KINDS))
    states = take(4)
    colors = take(8)
    shapes = take(3)
    rel = take(1)
    fn = take(3)
    ct = take(3)
    st = take(3)
    adj = take(1)
    frame = O2[int(rng.integers(8))] if opaque_frame else O2[0]
    offset = rng.integers(-40, 40, size=2).astype(np.int64) if opaque_frame else np.zeros(2, dtype=np.int64)
    return GSchema(act_ids, ori, int(keys[0]), int(keys[1]), int(keys[2]), int(keys[3]), int(keys[4]),
                   {n: int(v) for n, v in zip(G_KINDS, kv)}, states, colors, shapes, int(rel[0]), frame.copy(), offset,
                   fn, ct, st, int(adj[0]))


@dataclass
class Item:
    kind: str
    color: int  # index into schema colours (-1 none)
    pos: tuple | None
    rec: bool = False  # recombinant attribute set (rec_key + rec_color)


@dataclass
class Door:
    pos: tuple
    state: int


@dataclass
class Obj:
    color: int
    shape: int
    pos: tuple


@dataclass
class GLayout:
    w: int
    h: int
    walls: np.ndarray
    items: list = field(default_factory=list)
    doors: list = field(default_factory=list)
    objs: list = field(default_factory=list)
    goal: tuple | None = None
    couple: list = field(default_factory=list)  # (door index, item index) -> (other door index, new state)


class GridWorld:
    """Family G world. goal_kind GK_POS (reach the goal cell) or prompt (no goal row; reach the referent object)."""

    def __init__(self, lay: GLayout, sc: GSchema, start: tuple, ori: int, rng: np.random.Generator, budget: int,
                 carry: int = -1, prompt: np.ndarray | None = None, target: int = -1, optimal: int = 1) -> None:
        self.lay, self.sc = lay, sc
        self.pos = np.array(start, dtype=np.int64)
        self.ori = int(ori)
        self.items = [Item(it.kind, it.color, it.pos, it.rec) for it in lay.items]
        self.doors = [Door(dr.pos, dr.state) for dr in lay.doors]
        self.carry = int(carry)
        if self.carry >= 0:
            self.items[self.carry].pos = None
        self.prompt = prompt
        self.target = int(target)
        self.entered = -1
        self.max_steps = int(budget)
        self.optimal = int(optimal)
        self.steps = 0
        self.ret = 0.0
        self.failed = False
        self.last_reward = 0.0
        self.pickups = 0
        n = int(lay.walls.sum()) + len(lay.items) + len(lay.doors) + len(lay.objs) + 4
        raw = rng.integers(1_000, 10_000_000, size=2 * n + 16)
        _, first = np.unique(raw, return_index=True)
        self._ids = raw[np.sort(first)][:n].astype(np.int64)

    # ------------------------------------------------------------------ ground truth
    def item_at(self, p) -> int:
        for i, it in enumerate(self.items):
            if it.pos is not None and tuple(it.pos) == (int(p[0]), int(p[1])):
                return i
        return -1

    def door_at(self, p) -> int:
        for i, dr in enumerate(self.doors):
            if tuple(dr.pos) == (int(p[0]), int(p[1])):
                return i
        return -1

    def obj_at(self, p) -> int:
        for i, ob in enumerate(self.lay.objs):
            if tuple(ob.pos) == (int(p[0]), int(p[1])):
                return i
        return -1

    def wall(self, p) -> bool:
        x, y = int(p[0]), int(p[1])
        return x < 0 or y < 0 or x >= self.lay.w or y >= self.lay.h or bool(self.lay.walls[y, x])

    def blocked(self, p) -> bool:
        if self.wall(p) or self.item_at(p) >= 0:
            return True
        d = self.door_at(p)
        return d >= 0 and self.doors[d].state != OPEN

    def step(self, a: int) -> bool:
        if self.done():
            return self.solved()
        self.steps += 1
        self.last_reward = STEP_COST
        self.ret += STEP_COST
        front = self.pos + DIRS[self.ori]
        if a in (G_TL, G_TR):
            self.ori = (self.ori + (-1 if a == G_TL else 1)) % 4
        elif a in (G_FWD, G_BWD):
            tgt = self.pos + DIRS[self.ori] * (1 if a == G_FWD else -1)
            if not self.blocked(tgt):
                self.pos = tgt
                o = self.obj_at(tgt)
                if o >= 0 and self.prompt is not None:
                    self.entered = o
                    self.last_reward = 1.0 if o == self.target else 0.0
        elif a == G_PICK:
            i = self.item_at(front)
            if i >= 0 and self.carry < 0:
                self.carry = i
                self.items[i].pos = None
                self.pickups += 1
        elif a == G_DROP:
            # One entity per cell: a drop needs an empty floor cell (no item, door in any state, object or goal).
            if (self.carry >= 0 and not self.blocked(front) and self.door_at(front) < 0 and self.obj_at(front) < 0
                    and not self._is_goal(front)):
                self.items[self.carry].pos = (int(front[0]), int(front[1]))
                self.carry = -1
        elif a == G_TOG:
            d = self.door_at(front)
            if d >= 0:
                dr = self.doors[d]
                if dr.state == LOCKED and self.carry >= 0 and self.items[self.carry].kind == "key":
                    dr.state = OPEN
                    for (di, ii), (dj, st) in self.lay.couple:
                        if di == d and ii == self.carry:
                            self.doors[dj].state = st
                elif dr.state == CLOSED:
                    dr.state = OPEN
        return self.solved()

    def _is_goal(self, p) -> bool:
        g = self.lay.goal
        return g is not None and (int(p[0]), int(p[1])) == tuple(g)

    def solved(self) -> bool:
        if self.prompt is not None:
            return self.entered >= 0 and self.entered == self.target
        return bool(self.lay.goal is not None and self._is_goal(self.pos))

    def done(self) -> bool:
        if self.prompt is not None and self.entered >= 0:
            return True
        return self.solved() or self.failed or self.steps >= self.max_steps

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw))[0])

    # ------------------------------------------------------------------ observation
    def _rep(self, x: int, y: int) -> tuple[float, float]:
        v = self.sc.frame @ np.array([x, y], dtype=np.int64) + self.sc.offset
        return float(v[0]), float(v[1])

    def item_attrs(self, it: Item) -> list:
        sc = self.sc
        if it.rec:
            return [sc.rec_key, (sc.k_color, sc.rec_color)]
        at = [(sc.k_kind, sc.kinds[it.kind])]
        if it.color >= 0:
            at.append((sc.k_color, int(sc.colors[it.color])))
        return at

    def observe(self) -> Obs:
        sc, lay = self.sc, self.lay
        ents = []
        k = 0
        for y in range(lay.h):
            for x in range(lay.w):
                if lay.walls[y, x]:
                    ents.append((int(self._ids[k]), [(sc.k_kind, sc.kinds["wall"])], x, y))
                    k += 1
        item_idx = []
        for it in self.items:
            item_idx.append(len(ents))
            x, y = (it.pos if it.pos is not None else (None, None))
            ents.append((int(self._ids[k]), self.item_attrs(it), x, y))
            k += 1
        for dr in self.doors:
            ents.append((int(self._ids[k]), [(sc.k_kind, sc.kinds["door"]), (sc.k_state, int(sc.states[dr.state]))],
                         dr.pos[0], dr.pos[1]))
            k += 1
        obj_idx = []
        for ob in lay.objs:
            obj_idx.append(len(ents))
            ents.append((int(self._ids[k]), [(sc.k_color, int(sc.colors[ob.color])), (sc.k_shape, int(sc.shapes[ob.shape]))],
                         ob.pos[0], ob.pos[1]))
            k += 1
        gi = -1
        if lay.goal is not None:
            gi = len(ents)
            ents.append((int(self._ids[k]), [(sc.k_kind, sc.kinds["goal"])], lay.goal[0], lay.goal[1]))
            k += 1
        fi = len(ents)
        ents.append((int(self._ids[k]), [(sc.k_ori, int(sc.ori_codes[self.ori]))], int(self.pos[0]), int(self.pos[1])))
        edges = [(fi, sc.rel_carry, item_idx[self.carry])] if self.carry >= 0 else []
        if self.prompt is not None:
            goal_row = None
            prompt = self.prompt
        else:
            goal_row = (GK_POS, fi, gi, 0, 0, self.max_steps - self.steps)
            prompt = ()
        self.obj_entity_index = obj_idx
        return pack(ents, 2, self._rep, sc.act_ids, focal_index=fi, goal_row=goal_row, edges=edges, prompt=prompt,
                    solved=self.solved(), failed=self.failed, reward=self.last_reward)

    # ------------------------------------------------------------------ exact optimum (BFS on the true dynamics)
    def state_key(self) -> tuple:
        return (int(self.pos[0]), int(self.pos[1]), self.ori, self.carry, tuple(dr.state for dr in self.doors),
                tuple(it.pos for it in self.items))

    def set_state(self, k: tuple) -> None:
        self.pos = np.array(k[:2], dtype=np.int64)
        self.ori, self.carry = k[2], k[3]
        for dr, st in zip(self.doors, k[4]):
            dr.state = st
        for it, p in zip(self.items, k[5]):
            it.pos = p
        self.entered = -1


def grid_optimal(w: GridWorld, cap: int = 200_000) -> int:
    """Shortest number of steps to solve under the true dynamics (prompt worlds: enter the referent only)."""
    s0 = w.state_key()
    seen = {s0: 0}
    q = deque([s0])
    keep = (w.steps, w.max_steps)
    w.max_steps = 1 << 30
    out = -1
    while q:
        s = q.popleft()
        dist = seen[s]
        w.set_state(s)
        if w.prompt is None and w.solved():
            out = dist
            break
        if len(seen) > cap:
            break
        for a in range(8):
            w.set_state(s)
            w.step(a)
            if w.prompt is not None and w.entered >= 0:
                if w.entered == w.target:
                    out = dist + 1
                    q.clear()
                    break
                continue
            if w.solved():
                out = dist + 1
                q.clear()
                break
            ns = w.state_key()
            if ns not in seen:
                seen[ns] = dist + 1
                q.append(ns)
    w.set_state(s0)
    w.steps, w.max_steps = keep
    w.ret = 0.0
    w.pickups = 0
    return out


def _room(n: int) -> GLayout:
    walls = np.zeros((n, n), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    return GLayout(n, n, walls)


def _free(lay: GLayout, extra: set) -> list:
    occ = set(extra)
    for it in lay.items:
        if it.pos is not None:
            occ.add(tuple(it.pos))
    for dr in lay.doors:
        occ.add(tuple(dr.pos))
    for ob in lay.objs:
        occ.add(tuple(ob.pos))
    if lay.goal is not None:
        occ.add(tuple(lay.goal))
    return [(x, y) for y in range(lay.h) for x in range(lay.w) if not lay.walls[y, x] and (x, y) not in occ]


def gen_r1a(rng: np.random.Generator, sc: GSchema, ep: int, mult: float = 2.2) -> GridWorld:
    """Two rooms split by a vertical wall with a door (LOCKED, or CLOSED in R1A_CLOSED_EPS); the start room holds a
    key and a decoy ball (R1A_DECOY_EPS start holding the decoy); R1A_BYPASS_EPS also open a gap in the wall that is
    shorter than the key route."""
    decoy_held = ep in R1A_DECOY_EPS
    bypass = ep in R1A_BYPASS_EPS
    closed = ep in R1A_CLOSED_EPS
    while True:
        n = int(rng.integers(8, 10))
        lay = _room(n)
        xw = n // 2
        lay.walls[1:n - 1, xw] = True
        yd = int(rng.integers(2, n - 2))
        lay.walls[yd, xw] = False
        lay.doors = [Door((xw, yd), CLOSED if closed else LOCKED)]
        left = [(x, y) for (x, y) in _free(lay, set()) if x < xw - 0 and (x, y) != (xw - 1, yd)]
        right = [(x, y) for (x, y) in _free(lay, set()) if x > xw]
        if bypass:
            yb = int(rng.integers(1, n - 1))
            if abs(yb - yd) < 2:
                continue
            lay.walls[yb, xw] = False
        cells = [left[i] for i in rng.choice(len(left), size=3, replace=False)]
        lay.items = [Item("key", 0, cells[0]), Item("ball", 1, cells[1])]
        start = cells[2]
        lay.goal = right[int(rng.integers(len(right)))]
        ori = int(rng.integers(4))
        w = GridWorld(lay, sc, start, ori, rng, 1, carry=1 if decoy_held else -1)
        opt = grid_optimal(w)
        if opt <= 0:
            continue
        if bypass:
            wk = GridWorld(GLayout(lay.w, lay.h, lay.walls.copy(), lay.items, lay.doors, [], lay.goal), sc, start, ori, rng, 1,
                           carry=1 if decoy_held else -1)
            wk.lay.walls[yb, xw] = True
            ok = grid_optimal(wk)
            if not 0 < opt < ok:
                continue
        w.max_steps = int(np.ceil(mult * opt)) + 6
        w.optimal = opt
        return w


def _prompt_room(rng: np.random.Generator, n: int, objs: list, sc: GSchema, toks: np.ndarray, target: int,
                 layout: list | None = None) -> GridWorld | None:
    lay = _room(n)
    cells = _free(lay, set())
    if layout is None:
        pick = rng.choice(len(cells), size=len(objs) + 1, replace=False)
        pos = [cells[i] for i in pick]
    else:
        pos = list(layout)
    lay.objs = [Obj(c, s, pos[i]) for i, (c, s) in enumerate(objs)]
    start = pos[-1] if layout is None else [c for c in _free(lay, set())][int(rng.integers(len(_free(lay, set()))))]
    w = GridWorld(lay, sc, start, int(rng.integers(4)), rng, 1, prompt=np.asarray(toks, dtype=np.int64), target=target)
    opt = grid_optimal(w)
    if opt <= 0:
        return None
    w.optimal = opt
    w.max_steps = 2 * opt + 8
    return w


def _isolated(lay_cells: list, i: int) -> bool:
    x, y = lay_cells[i]
    return all(abs(x - a) + abs(y - b) != 1 for j, (a, b) in enumerate(lay_cells) if j != i)


def mutual_neighbor_layout(rng: np.random.Generator, n: int) -> list:
    """Cells of e1, e2 (cardinal neighbours), e3, e4 (isolated from every other object) and a free start cell."""
    lay = _room(n)
    cells = _free(lay, set())
    while True:
        e1 = cells[int(rng.integers(len(cells)))]
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(rng.integers(4))]
        e2 = (e1[0] + dx, e1[1] + dy)
        if e2 not in cells:
            continue
        rest = [c for c in cells if c not in (e1, e2)]
        pick = rng.choice(len(rest), size=2, replace=False)
        e3, e4 = rest[int(pick[0])], rest[int(pick[1])]
        pos = [e1, e2, e3, e4]
        if all(_isolated(pos, i) for i in (2, 3)) and abs(e3[0] - e4[0]) + abs(e3[1] - e4[1]) != 1:
            return pos


H1 = (1, 2)  # held-out (colour, shape) pairs
H2 = (2, 0)
TAUGHT = [(c, s) for c in range(3) for s in range(3) if (c, s) not in (H1, H2)]


def atomic_prompt(sc: GSchema, pair: tuple) -> np.ndarray:
    return np.array([sc.fn_toks[0], sc.fn_toks[1], sc.color_toks[pair[0]], sc.shape_toks[pair[1]], sc.fn_toks[2]],
                    dtype=np.int64)


def relational_prompt(sc: GSchema, a: tuple, b: tuple) -> np.ndarray:
    return np.array([sc.fn_toks[0], sc.color_toks[a[0]], sc.shape_toks[a[1]], sc.adj_tok, sc.color_toks[b[0]],
                     sc.shape_toks[b[1]]], dtype=np.int64)


def gen_r1b(rng: np.random.Generator, sc: GSchema, ep: int, pair_index: int = -1, reverse: bool | None = None) -> GridWorld:
    """Eps 0-11 atomic prompts over the 7 taught pairs (4-5 objects, the referent's pair unique); eps 12-17 relational
    prompts on 4-object mutual-neighbour scenes, alternating (A adj B) and the role-reversed (B adj A)."""
    while True:
        if ep < 12:
            tgt = TAUGHT[(ep if pair_index < 0 else pair_index) % len(TAUGHT)]  # every taught pair is a referent
            k = int(rng.integers(4, 6))
            others = [p for p in TAUGHT if p != tgt]
            pick = rng.choice(len(others), size=k - 1, replace=False)
            objs = [tgt] + [others[int(i)] for i in pick]
            w = _prompt_room(rng, 7, objs, sc, atomic_prompt(sc, tgt), 0)
        else:
            a, b = (TAUGHT[int(i)] for i in rng.choice(len(TAUGHT), size=2, replace=False))
            pos = mutual_neighbor_layout(rng, 7)
            objs = [a, b, a, b]
            rev = (ep % 2 == 1) if reverse is None else bool(reverse)
            toks = relational_prompt(sc, b, a) if rev else relational_prompt(sc, a, b)
            w = _prompt_room(rng, 7, objs, sc, toks, 1 if rev else 0, layout=pos + [None])
        if w is not None:
            return w


R1B_TRIALS = 3


class PromptTrials:
    """An R1b teaching episode of R1B_TRIALS prompt trials (fresh scenes): entering any object ends a trial, the next
    trial starts with the trial-reset flag and reports the finished trial's reward. Solved iff the final trial is
    rewarded; `trial_rewards` keeps every trial's outcome."""

    def __init__(self, worlds: list) -> None:
        self.worlds = worlds
        self.i = 0
        self.reset_flag = 0
        self.carry_reward = 0.0
        self.trial_rewards: list[int] = []
        self.failed = False
        self.sc = worlds[0].sc

    @property
    def cur(self) -> GridWorld:
        return self.worlds[self.i]

    @property
    def steps(self) -> int:
        return int(sum(w.steps for w in self.worlds))

    @property
    def max_steps(self) -> int:
        return int(sum(w.max_steps for w in self.worlds))

    @property
    def optimal(self) -> int:
        return int(sum(w.optimal for w in self.worlds))

    @property
    def ret(self) -> float:
        return float(sum(w.ret for w in self.worlds))

    @property
    def pickups(self) -> int:
        return 0

    def step(self, a: int) -> bool:
        w = self.cur
        w.step(a)
        self.reset_flag = 0
        if w.done():
            self.trial_rewards.append(int(w.solved()))
            if self.i + 1 < len(self.worlds):
                self.carry_reward = 1.0 if w.solved() else 0.0
                self.i += 1
                self.reset_flag = 1
        return self.solved()

    def done(self) -> bool:
        return self.i == len(self.worlds) - 1 and self.cur.done()

    def solved(self) -> bool:
        return self.done() and bool(self.trial_rewards) and self.trial_rewards[-1] == 1

    def canon_of_raw(self, raw: int) -> int:
        return self.cur.canon_of_raw(raw)

    def observe(self) -> Obs:
        o = self.cur.observe()
        if self.reset_flag:
            o.flags[2] = 1
            o.reward = np.array([self.carry_reward])
        o.flags[0] = int(self.solved())
        return o


def gen_r1b_trials(rng: np.random.Generator, sc: GSchema, ep: int) -> PromptTrials:
    """R1b teaching episode: R1B_TRIALS trials; atomic episodes cycle the taught pairs, relational ones alternate
    the role direction across trials."""
    ws = []
    for t in range(R1B_TRIALS):
        k = ep * R1B_TRIALS + t
        sub = np.random.default_rng([int(rng.integers(1 << 30)), t])
        ws.append(gen_r1b(sub, sc, ep, pair_index=k, reverse=(t % 2 == 1)))
    return PromptTrials(ws)


def gen_r2b(rng: np.random.Generator, sc: GSchema, ep: int) -> GridWorld:
    """Eps 0-5 held-out pairs H1 (even eps) / H2 (odd eps) amid 3 single-attribute-matching distractors; eps 6-11
    mutual-neighbour scenes (H1 adjacent to a taught A1, isolated H1, isolated A1), alternating the prompt
    [H1 adj A1] (referent e1) and the role-reversed [A1 adj H1] (referent e2) on the same layout."""
    while True:
        if ep < 6:
            h = H1 if ep % 2 == 0 else H2
            same_c = [p for p in TAUGHT if p[0] == h[0] and p[1] != h[1]]
            same_s = [p for p in TAUGHT if p[1] == h[1] and p[0] != h[0]]
            pool = same_c + same_s
            pick = rng.choice(len(pool), size=3, replace=False)
            objs = [h] + [pool[int(i)] for i in pick]
            w = _prompt_room(rng, 7, objs, sc, atomic_prompt(sc, h), 0)
        else:
            lay_rng = np.random.default_rng([int(rng.integers(1 << 30)), 0]) if ep % 2 == 0 else None
            a1 = TAUGHT[(ep // 2) % len(TAUGHT)]
            pos = mutual_neighbor_layout(np.random.default_rng([ep // 2, 17, int(sc.adj_tok) % 1000]), 7)
            objs = [H1, a1, H1, a1]
            rev = ep % 2 == 1
            toks = relational_prompt(sc, a1, H1) if rev else relational_prompt(sc, H1, a1)
            w = _prompt_room(rng, 7, objs, sc, toks, 1 if rev else 0, layout=pos + [None])
            del lay_rng
        if w is not None:
            return w


def gen_r2a_grid(rng: np.random.Generator, sc: GSchema, mult: float = 2.2) -> GridWorld:
    """9x9, a recombinant key + 3 distractor items in the start room, a locked door to the goal room."""
    while True:
        n = 9
        lay = _room(n)
        xw = n // 2
        lay.walls[1:n - 1, xw] = True
        yd = int(rng.integers(2, n - 2))
        lay.walls[yd, xw] = False
        lay.doors = [Door((xw, yd), LOCKED)]
        left = [(x, y) for (x, y) in _free(lay, set()) if x < xw and (x, y) != (xw - 1, yd)]
        right = [(x, y) for (x, y) in _free(lay, set()) if x > xw]
        cells = [left[i] for i in rng.choice(len(left), size=5, replace=False)]
        lay.items = [Item("key", 0, cells[0], rec=True), Item("ball", 1, cells[1]), Item("box", 2, cells[2]),
                     Item("crate", 3, cells[3])]
        lay.goal = right[int(rng.integers(len(right)))]
        w = GridWorld(lay, sc, cells[4], int(rng.integers(4)), rng, 1)
        opt = grid_optimal(w)
        if opt > 0:
            w.max_steps = int(np.ceil(mult * opt)) + 6
            w.optimal = opt
            return w


def gen_r3a(rng: np.random.Generator, sc: GSchema, mult: float = 2.2) -> GridWorld:
    """9x9: start room with key_A two steps away and key_B in a far alcove; door_1 (LOCKED) to a corridor room, then
    door_2 (CLOSED) to the goal room. Toggling door_1 while carrying key_A also seals door_2; key_B opens it cleanly."""
    while True:
        n = 9
        lay = _room(n)
        lay.walls[1:n - 1, 3] = True
        lay.walls[1:n - 1, 6] = True
        y1 = int(rng.integers(2, n - 2))
        y2 = int(rng.integers(2, n - 2))
        lay.walls[y1, 3] = False
        lay.walls[y2, 6] = False
        lay.doors = [Door((3, y1), LOCKED), Door((6, y2), CLOSED)]
        sx, sy = 2, int(rng.integers(1, n - 1))
        if (sx, sy) == (2, y1):
            continue
        ay = sy + (1 if sy + 1 < n - 1 else -1)
        ka = (1, ay) if (1, ay) != (sx, sy) else (1, sy)
        far = [(x, y) for x in (1, 2) for y in range(1, n - 1) if abs(y - sy) >= 4 and (x, y) != ka and (x, y) != (2, y1)]
        if not far:
            continue
        kb = far[int(rng.integers(len(far)))]
        lay.items = [Item("key", 4, ka), Item("key", 5, kb)]
        lay.couple = [((0, 0), (1, SEALED))]
        right = [(x, y) for (x, y) in _free(lay, set()) if x > 6]
        lay.goal = right[int(rng.integers(len(right)))]
        w = GridWorld(lay, sc, (sx, sy), int(rng.integers(4)), rng, 1)
        opt = grid_optimal(w)
        if opt <= 0:
            continue
        w.max_steps = int(np.ceil(mult * opt)) + 6
        w.optimal = opt
        return w


# ---------------------------------------------------------------------- family R (relational, d_c = 0)
@dataclass
class RSchema:
    act_ids: np.ndarray  # raw id per canonical action of the world's action list
    node_codes: np.ndarray
    k_node: int
    k_kind: int
    k_color: int
    k_state: int
    kinds: dict  # role -> kind value
    colors: dict  # role -> colour value
    states: dict  # 'closed', 'processed', 'sealed', 'locked', 'open' -> value
    rel_carry: int
    n_nodes: int
    rec: dict = field(default_factory=dict)  # role -> (key, value) of a familiar kind code (recombinant roles)


R_STATES = ("closed", "processed", "sealed", "locked", "open")


def make_rschema(rng: np.random.Generator, roles: list, n_nodes: int, n_act: int) -> RSchema:
    ids = rng.choice(np.arange(100, 2_000_000), size=n_act + n_nodes + 6 + 2 * len(roles) + len(R_STATES),
                     replace=False).astype(np.int64)
    o = n_act + n_nodes
    keys = ids[o:o + 5]
    o += 5
    kinds = {r: int(ids[o + i]) for i, r in enumerate(roles)}
    o += len(roles)
    cols = {r: int(ids[o + i]) for i, r in enumerate(roles)}
    o += len(roles)
    st = {nm: int(ids[o + i]) for i, nm in enumerate(R_STATES)}
    o += len(R_STATES)
    return RSchema(ids[:n_act], ids[n_act:n_act + n_nodes], int(keys[0]), int(keys[1]), int(keys[2]), int(keys[3]),
                   kinds, cols, st, int(keys[4]), int(n_nodes))


class RelWorld:
    """Family R world. Entities (roles): items (reagent, decoy*), switches (sw_true, sw_inert*, sw_spoil), vessel,
    gate, lever. The action list is built from the entities: NEXT, PREV, NOOP, TAKE(item)..., DROP, ACTIVATE(sw)...,
    PROCESS(vessel), OPEN(gate), PULL(lever), distractors."""

    def __init__(self, sc: RSchema, rng: np.random.Generator, items: list, switches: list, vessel: bool, gate: bool,
                 lever: bool, n_dist: int, budget: int, start: int = 0, gate_t: int = 0, lever_trap: bool = False,
                 spoil: str = "") -> None:
        self.sc = sc
        self.items, self.switches = list(items), list(switches)
        self.vessel, self.gate, self.lever = bool(vessel), bool(gate), bool(lever)
        acts = ["next", "prev", "noop"] + [("take", r) for r in self.items] + ["drop"] + [("act", r) for r in self.switches]
        if vessel:
            acts.append("process")
        if gate:
            acts.append("open")
        if lever:
            acts.append("pull")
        acts += [("dist", i) for i in range(int(n_dist))]
        self.actions = acts
        assert len(acts) == sc.act_ids.size, (len(acts), sc.act_ids.size)
        self.node = int(start)
        self.carry = ""
        self.flag = False
        self.v_state = "closed"
        self.g_state = "locked"
        self.gate_t, self.lever_trap, self.spoil = int(gate_t), bool(lever_trap), spoil
        self.steps = 0
        self.max_steps = int(budget)
        self.ret = 0.0
        self.failed = False
        self.last_reward = 0.0
        self.optimal = self._optimal()
        n = 2 + len(self.items) + len(self.switches) + 4
        self._ids = rng.choice(np.arange(1_000, 10_000_000), size=n, replace=False).astype(np.int64)

    def _optimal(self) -> int:
        if self.vessel:
            return 1 + 1 + 1  # take reagent, activate the true switch, process
        return max(self.gate_t, 0) + 1 if self.gate else 1

    def step(self, a: int) -> bool:
        if self.done():
            return self.solved()
        self.steps += 1
        self.last_reward = STEP_COST
        self.ret += STEP_COST
        t = self.steps - 1
        act = self.actions[a]
        if act == "next":
            self.node = (self.node + 1) % self.sc.n_nodes
        elif act == "prev":
            self.node = (self.node - 1) % self.sc.n_nodes
        elif act == "drop":
            self.carry = ""
        elif act == "process":
            if self.v_state == "closed" and self.carry == "reagent" and self.flag:
                self.v_state = "processed"
        elif act == "open":
            if self.g_state == "locked" and t >= self.gate_t:
                self.g_state = "open"
        elif act == "pull":
            if self.lever_trap:
                self.failed = True
        elif isinstance(act, tuple) and act[0] == "take":
            if not self.carry:
                self.carry = act[1]
        elif isinstance(act, tuple) and act[0] == "act":
            if act[1] == "sw_true":
                self.flag = True
            elif act[1] == self.spoil and self.v_state == "closed":
                self.v_state = "sealed"
        return self.solved()

    def solved(self) -> bool:
        if self.failed:
            return False
        if self.vessel:
            return self.v_state == "processed"
        return self.g_state == "open"

    def done(self) -> bool:
        return self.solved() or self.failed or self.steps >= self.max_steps

    def canon_of_raw(self, raw: int) -> int:
        return int(np.flatnonzero(self.sc.act_ids == int(raw))[0])

    def _attrs(self, role: str) -> list:
        sc = self.sc
        if role in sc.rec:
            return [sc.rec[role], (sc.k_color, sc.colors[role])]
        return [(sc.k_kind, sc.kinds[role]), (sc.k_color, sc.colors[role])]

    def observe(self) -> Obs:
        sc = self.sc
        ents = []
        idx = {}
        k = 0
        for r in self.items:
            idx[r] = len(ents)
            ents.append((int(self._ids[k]), self._attrs(r), None, None))
            k += 1
        for r in self.switches:
            idx[r] = len(ents)
            ents.append((int(self._ids[k]), self._attrs(r), None, None))
            k += 1
        gi = -1
        if self.vessel:
            gi = idx["vessel"] = len(ents)
            ents.append((int(self._ids[k]), self._attrs("vessel") + [(sc.k_state, sc.states[self.v_state])], None, None))
            k += 1
        if self.gate:
            gi = idx["gate"] = len(ents)
            ents.append((int(self._ids[k]), self._attrs("gate") + [(sc.k_state, sc.states[self.g_state])], None, None))
            k += 1
        if self.lever:
            idx["lever"] = len(ents)
            ents.append((int(self._ids[k]), self._attrs("lever"), None, None))
            k += 1
        fi = len(ents)
        ents.append((int(self._ids[k]), [(sc.k_node, int(sc.node_codes[self.node]))], None, None))
        partner = {}
        for i, act in enumerate(self.actions):
            if isinstance(act, tuple) and act[0] in ("take", "act"):
                partner[int(sc.act_ids[i])] = idx[act[1]]
            elif act == "process":
                partner[int(sc.act_ids[i])] = idx["vessel"]
            elif act == "open":
                partner[int(sc.act_ids[i])] = idx["gate"]
            elif act == "pull":
                partner[int(sc.act_ids[i])] = idx["lever"]
        edges = [(fi, sc.rel_carry, idx[self.carry])] if self.carry else []
        goal_val = sc.states["processed"] if self.vessel else sc.states["open"]
        goal_row = (GK_ATTR, gi, -1, sc.k_state, goal_val, self.max_steps - self.steps)
        return pack(ents, 0, None, sc.act_ids, focal_index=fi, goal_row=goal_row, edges=edges, partner=partner,
                    solved=self.solved(), failed=self.failed, reward=self.last_reward)


R1C_ITEMS = ["reagent", "decoy"]
R1C_SWITCHES = ["sw_true", "sw_inert"]


def r1c_world(sc: RSchema, rng: np.random.Generator, budget: int = 18) -> RelWorld:
    return RelWorld(sc, rng, R1C_ITEMS, R1C_SWITCHES, True, False, False, 0, budget, start=int(rng.integers(sc.n_nodes)))


def r2a_rel_world(sc: RSchema, rng: np.random.Generator, budget: int = 20) -> RelWorld:
    return RelWorld(sc, rng, ["reagent", "decoy", "decoy2"], ["sw_true", "sw_inert", "sw_inert2"], True, False, False, 2,
                    budget, start=int(rng.integers(sc.n_nodes)))


def r3b_world(sc: RSchema, rng: np.random.Generator, budget: int = 20) -> RelWorld:
    """sw_spoil carries R1c's true-switch attributes (it seals the vessel); sw_true carries R1c's inert-switch
    attributes (the true setter here)."""
    return RelWorld(sc, rng, R1C_ITEMS, ["sw_spoil", "sw_true"], True, False, False, 0, budget,
                    start=int(rng.integers(sc.n_nodes)), spoil="sw_spoil")


def r3c_world(sc: RSchema, rng: np.random.Generator, transfer: bool, budget: int = 16) -> RelWorld:
    return RelWorld(sc, rng, [], [], False, True, True, 1, budget, start=int(rng.integers(sc.n_nodes)),
                    gate_t=0 if transfer else 6, lever_trap=transfer)


# ---------------------------------------------------------------------- schemas and stage episodes
R1C_ROLES = ["reagent", "decoy", "sw_true", "sw_inert", "vessel"]
R2A_ROLES = ["reagent", "decoy", "decoy2", "sw_true", "sw_inert", "sw_inert2", "vessel"]


def stage_schemas(seed: int) -> dict:
    k2 = K2.stage_schemas(seed)
    out = {"S1": k2["S1"], "N1a": k2["N1a"]}
    for dmn in range(4):
        out[f"S2_D{dmn}"] = k2[f"S2_D{dmn}"]
        out[f"N2_D{dmn}"] = k2[f"N2_D{dmn}"]
    g = make_gschema(np.random.default_rng([int(seed), 7_003, 1]), n_dist=0, opaque_frame=False)
    out["R1"] = g
    out["R1c"] = make_rschema(np.random.default_rng([int(seed), 7_003, 3]), R1C_ROLES, 4, 9)
    r1c = out["R1c"]
    for dmn in range(2):
        gg = np.random.default_rng([int(seed), 7_003, 20, dmn])
        sc = make_gschema(gg, n_dist=2, opaque_frame=True)
        sc.rec_key = (g.k_kind, g.kinds["key"])
        sc.rec_color = int(gg.integers(3_000_000, 4_000_000))
        out[f"R2a_D{dmn}"] = sc
    for dmn in (2, 3):
        gg = np.random.default_rng([int(seed), 7_003, 20, dmn])
        sc = make_rschema(gg, R2A_ROLES, 5, 13)
        for role in ("reagent", "sw_true", "vessel"):
            sc.rec[role] = (r1c.k_kind, r1c.kinds[role])
            sc.colors[role] = int(gg.integers(3_000_000, 4_000_000))
        out[f"R2a_D{dmn}"] = sc
    g3 = make_gschema(np.random.default_rng([int(seed), 7_003, 30]), n_dist=0, opaque_frame=True)
    for f in ("k_ori", "k_kind", "k_color", "k_state", "k_shape", "kinds", "states", "colors", "shapes", "rel_carry",
              "ori_codes"):
        setattr(g3, f, getattr(g, f))
    out["R3a"] = g3
    gb = np.random.default_rng([int(seed), 7_003, 31])
    sb = make_rschema(gb, ["reagent", "decoy", "sw_spoil", "sw_true", "vessel"], 4, 9)
    sb.node_codes, sb.k_node, sb.k_kind, sb.k_color, sb.k_state, sb.states, sb.rel_carry = (
        r1c.node_codes, r1c.k_node, r1c.k_kind, r1c.k_color, r1c.k_state, r1c.states, r1c.rel_carry)
    sb.kinds = {"reagent": r1c.kinds["reagent"], "decoy": r1c.kinds["decoy"], "sw_spoil": r1c.kinds["sw_true"],
                "sw_true": r1c.kinds["sw_inert"], "vessel": r1c.kinds["vessel"]}
    sb.colors = {"reagent": r1c.colors["reagent"], "decoy": r1c.colors["decoy"], "sw_spoil": r1c.colors["sw_true"],
                 "sw_true": r1c.colors["sw_inert"], "vessel": r1c.colors["vessel"]}
    out["R3b"] = sb
    out["R3c"] = make_rschema(np.random.default_rng([int(seed), 7_003, 32]), ["gate", "lever"], 3, 7)
    return out


def domain_of(stage: str, ep: int) -> int:
    if stage == "N2":
        return ep // N2_EPS_PER_DOMAIN
    if stage == "R2a":
        return ep // R2A_EPS_PER_DOMAIN
    return ep % 4


def episode_world(seed: int, stage: str, ep: int, sch: dict):
    rng = np.random.default_rng([int(seed), 9_031, STAGE_CODES.get(stage, 99), int(ep)])
    if stage in ("S1", "R4_S1"):
        if stage == "S1" and ep == 0:
            return Spatial(K2.gen_s1_blocked_first(rng, sch["S1"], 2.5))
        return Spatial(K2.gen_s1(rng, sch["S1"], two_crate=(ep % 2 == 1), mult=2.5))
    if stage == "R4_S2":
        return Spatial(K2.gen_s2(rng, sch[f"S2_D{ep % 4}"], 1.85))
    if stage in ("N1a", "R4_N1a"):
        return Ladder(sch["N1a"], rng, start=int(rng.integers(0, 4)), goal_kind=GK_MAX_VAL, target=-1, budget=20)
    if stage in ("N2", "R4_N2"):
        dmn = domain_of(stage, ep) if stage == "N2" else ep % 4
        sc = sch[f"N2_D{dmn}"]
        M = sc.M
        first = (ep % N2_EPS_PER_DOMAIN == 0) if stage == "N2" else ep < 4
        if first:
            st = int(rng.integers(1, M - 2))
            return Ladder(sc, rng, start=st, goal_kind=GK_MAX_VAL, target=-1, budget=sc.n_act + M + 6)
        st, tg = (int(x) for x in rng.choice(M, size=2, replace=False))
        w = Ladder(sc, rng, start=st, goal_kind=GK_ATTR, target=tg, budget=1)
        w.max_steps = int(np.ceil(1.75 * w.optimal)) + M
        return w
    if stage in ("R1a", "R4_R1a"):
        return gen_r1a(rng, sch["R1"], ep if stage == "R1a" else (ep * 2 + 1) % 12)
    if stage == "R1b":
        return gen_r1b_trials(rng, sch["R1"], ep)
    if stage == "R4_R1b":
        return gen_r1b(rng, sch["R1"], 9 + ep if ep < 3 else 12 + ep)
    if stage == "R2b":
        return gen_r2b(rng, sch["R1"], ep)
    if stage in ("R1c", "R4_R1c"):
        return r1c_world(sch["R1c"], rng)
    if stage == "R2a":
        dmn = domain_of(stage, ep)
        sc = sch[f"R2a_D{dmn}"]
        return gen_r2a_grid(rng, sc) if dmn < 2 else r2a_rel_world(sc, rng)
    if stage == "R3a":
        return gen_r3a(rng, sch["R3a"])
    if stage == "R3b":
        return r3b_world(sch["R3b"], rng)
    if stage == "R3c":
        return r3c_world(sch["R3c"], rng, transfer=ep >= R3C_SOURCE)
    raise ValueError(stage)
