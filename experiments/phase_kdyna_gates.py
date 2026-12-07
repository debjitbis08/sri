"""Pre-curriculum verification gates G-D1 through G-D6 (docs/phase-k-dyna-q-design.md §3).

All six deterministic gates run through the normal `begin_episode / select / observe / end_episode` perimeter
(with call traps armed for PL.astar, PL.Sweep, PL.Search, and PL.h_rel) on Gate Seed 791 in < 10 s total.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import phase_j_contract as PJR
from experiments import phase_k2_worlds as K2W
from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from src.phase_kdyna_core import Config, PhaseKDynaAgent
from src.phase_kdyna_core import analogy as AN
from src.phase_kdyna_core import api as API
from src.phase_kdyna_core import dyna as DY
from src.phase_kdyna_core import planner as PL

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "src" / "phase_kdyna_core"
GATE_SEED = 791
GATE_B = 192


def _arm_trap() -> None:
    PL.CALLS[:] = 0
    PL.TRAP[0] = 1


def _disarm_trap() -> None:
    PL.TRAP[0] = 0


def _two_room_fast(sc, rng: np.random.Generator, max_steps: int = 64, n: int = 9) -> WD.GridWorld:
    """Identical layout to K3R._two_room without redundant grid_optimal BFS when max_steps is fixed."""
    lay = WD._room(n)
    xw = n // 2
    lay.walls[1 : n - 1, xw] = True
    yd = int(rng.integers(2, n - 2))
    lay.walls[yd, xw] = False
    lay.doors = [WD.Door((xw, yd), WD.LOCKED)]
    left = [(x, y) for (x, y) in WD._free(lay, set()) if x < xw and (x, y) != (xw - 1, yd)]
    cells = [left[i] for i in rng.choice(len(left), size=3, replace=False)]
    lay.items = [WD.Item("key", 0, cells[0]), WD.Item("ball", 1, cells[1])]
    right = [(x, y) for (x, y) in WD._free(lay, set()) if x > xw]
    lay.goal = right[int(rng.integers(len(right)))]
    w = WD.GridWorld(lay, sc, cells[2], int(rng.integers(4)), rng, 1)
    w.max_steps = int(max_steps)
    return w


def _r3a_optimal_fast(w: WD.GridWorld) -> int:
    """Exact optimal step count for R3a via 1,296-state integer BFS over (x, y, ori, phase) (~0.3 ms vs 1,800 ms)."""
    lay = w.lay
    n = lay.w
    walls = lay.walls
    d1x, d1y = lay.doors[0].pos
    d2x, d2y = lay.doors[1].pos
    kbx, kby = lay.items[1].pos
    gx, gy = lay.goal
    sx, sy = int(w.pos[0]), int(w.pos[1])
    so = int(w.ori)
    dirs = WD.DIRS
    start = ((sx * n + sy) << 4) | (so << 2) | 0
    vis = {start}
    q = [(start, 0)]
    head = 0
    while head < len(q):
        st, dist = q[head]
        head += 1
        ph = st & 3
        ori = (st >> 2) & 3
        xy = st >> 4
        x, y = xy // n, xy % n
        if x == gx and y == gy:
            return dist
        nd = dist + 1
        # TL, TR
        for no in ((ori - 1) & 3, (ori + 1) & 3):
            ns = (xy << 4) | (no << 2) | ph
            if ns not in vis:
                vis.add(ns)
                q.append((ns, nd))
        dx, dy = dirs[ori]
        # FWD, BACK
        for sign in (1, -1):
            nx, ny = x + sign * dx, y + sign * dy
            if 0 <= nx < n and 0 <= ny < n and not bool(walls[ny, nx]):
                if not (ph < 2 and nx == d1x and ny == d1y) and not (ph < 3 and nx == d2x and ny == d2y):
                    ns = ((nx * n + ny) << 4) | (ori << 2) | ph
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
        # PICK key_B (phase 0 -> 1) or TOG door_1 (1 -> 2) / door_2 (2 -> 3)
        fx, fy = x + dx, y + dy
        if ph == 0 and fx == kbx and fy == kby:
            ns = (xy << 4) | (ori << 2) | 1
            if ns not in vis:
                vis.add(ns)
                q.append((ns, nd))
        elif ph == 1 and fx == d1x and fy == d1y:
            ns = (xy << 4) | (ori << 2) | 2
            if ns not in vis:
                vis.add(ns)
                q.append((ns, nd))
        elif ph == 2 and fx == d2x and fy == d2y:
            ns = (xy << 4) | (ori << 2) | 3
            if ns not in vis:
                vis.add(ns)
                q.append((ns, nd))
    return -1


def _gen_r3a_fast(rng: np.random.Generator, sc, mult: float = 2.2) -> WD.GridWorld:
    """Bit-identical to WD.gen_r3a using exact 1,296-state BFS instead of WD.grid_optimal (~6,000x faster)."""
    while True:
        n = 9
        lay = WD._room(n)
        lay.walls[1 : n - 1, 3] = True
        lay.walls[1 : n - 1, 6] = True
        y1 = int(rng.integers(2, n - 2))
        y2 = int(rng.integers(2, n - 2))
        lay.walls[y1, 3] = False
        lay.walls[y2, 6] = False
        lay.doors = [WD.Door((3, y1), WD.LOCKED), WD.Door((6, y2), WD.CLOSED)]
        sx, sy = 2, int(rng.integers(1, n - 1))
        if (sx, sy) == (2, y1):
            continue
        ay = sy + (1 if sy + 1 < n - 1 else -1)
        ka = (1, ay) if (1, ay) != (sx, sy) else (1, sy)
        far = [(x, y) for x in (1, 2) for y in range(1, n - 1) if abs(y - sy) >= 4 and (x, y) != ka and (x, y) != (2, y1)]
        if not far:
            continue
        kb = far[int(rng.integers(len(far)))]
        lay.items = [WD.Item("key", 4, ka), WD.Item("key", 5, kb)]
        lay.couple = [((0, 0), (1, WD.SEALED))]
        right = [(x, y) for (x, y) in WD._free(lay, set()) if x > 6]
        lay.goal = right[int(rng.integers(len(right)))]
        w = WD.GridWorld(lay, sc, (sx, sy), int(rng.integers(4)), rng, 1)
        opt = _r3a_optimal_fast(w)
        if opt <= 0:
            continue
        w.max_steps = int(np.ceil(mult * opt)) + 6
        w.optimal = opt
        return w


def _r1a_optimal_fast(w: WD.GridWorld) -> int:
    """Exact BFS shortest path for R1a layouts (bit-identical to WD.grid_optimal, ~500x faster)."""
    from collections import deque
    lay = w.lay
    n = int(lay.w)
    walls = lay.walls
    kx, ky = lay.items[0].pos
    dec_pos = lay.items[1].pos if len(lay.items) > 1 else None
    dx_dec = int(dec_pos[0]) if dec_pos is not None else -1
    dy_dec = int(dec_pos[1]) if dec_pos is not None else -1
    dx_d, dy_d = lay.doors[0].pos
    door_locked = (lay.doors[0].state == WD.LOCKED)
    gx, gy = lay.goal
    dirs = WD.DIRS
    init_ph = 0 if int(w.carry) == 1 else 1
    sx, sy = int(w.pos[0]), int(w.pos[1])
    s0 = ((sx * n + sy) << 4) | (int(w.ori) << 2) | init_ph
    vis = {s0}
    q = deque([(s0, 0)])
    while q:
        st, d = q.popleft()
        ph = st & 3
        ori = (st >> 2) & 3
        xy = st >> 4
        x, y = divmod(xy, n)
        if x == gx and y == gy:
            return d
        nd = d + 1
        for no in ((ori - 1) & 3, (ori + 1) & 3):
            ns = (xy << 4) | (no << 2) | ph
            if ns not in vis:
                vis.add(ns)
                q.append((ns, nd))
        dx, dy = dirs[ori]
        for sign in (1, -1):
            nx, ny = x + sign * dx, y + sign * dy
            if 0 <= nx < n and 0 <= ny < n and not bool(walls[ny, nx]):
                if (not (ph < 3 and nx == dx_d and ny == dy_d)
                        and not (ph < 2 and nx == kx and ny == ky)
                        and not (ph != 0 and nx == dx_dec and ny == dy_dec)):
                    ns = ((nx * n + ny) << 4) | (ori << 2) | ph
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
        fx, fy = x + dx, y + dy
        if 0 <= fx < n and 0 <= fy < n:
            if ph == 0:
                if not bool(walls[fy, fx]) and not (fx == dx_d and fy == dy_d) and not (fx == kx and fy == ky):
                    ns = (xy << 4) | (ori << 2) | 1
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
                if not door_locked and fx == dx_d and fy == dy_d:
                    ns = (xy << 4) | (ori << 2) | 3
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
            elif ph == 1:
                if fx == kx and fy == ky:
                    ns = (xy << 4) | (ori << 2) | 2
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
                if dx_dec >= 0 and fx == dx_dec and fy == dy_dec:
                    ns = (xy << 4) | (ori << 2) | 0
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
                if not door_locked and fx == dx_d and fy == dy_d:
                    ns = (xy << 4) | (ori << 2) | 3
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
            elif ph == 2:
                if fx == dx_d and fy == dy_d:
                    ns = (xy << 4) | (ori << 2) | 3
                    if ns not in vis:
                        vis.add(ns)
                        q.append((ns, nd))
    return -1


def _gen_r1a_fast(rng: np.random.Generator, sc, ep: int, mult: float = 2.2) -> WD.GridWorld:
    """Bit-identical to WD.gen_r1a using exact integer BFS instead of WD.grid_optimal."""
    decoy_held = ep in WD.R1A_DECOY_EPS
    bypass = ep in WD.R1A_BYPASS_EPS
    closed = ep in WD.R1A_CLOSED_EPS
    while True:
        n = int(rng.integers(8, 10))
        lay = WD._room(n)
        xw = n // 2
        lay.walls[1 : n - 1, xw] = True
        yd = int(rng.integers(2, n - 2))
        lay.walls[yd, xw] = False
        lay.doors = [WD.Door((xw, yd), WD.CLOSED if closed else WD.LOCKED)]
        left = [(x, y) for (x, y) in WD._free(lay, set()) if x < xw and (x, y) != (xw - 1, yd)]
        right = [(x, y) for (x, y) in WD._free(lay, set()) if x > xw]
        if bypass:
            yb = int(rng.integers(1, n - 1))
            if abs(yb - yd) < 2:
                continue
            lay.walls[yb, xw] = False
        cells = [left[i] for i in rng.choice(len(left), size=3, replace=False)]
        lay.items = [WD.Item("key", 0, cells[0]), WD.Item("ball", 1, cells[1])]
        start = cells[2]
        lay.goal = right[int(rng.integers(len(right)))]
        ori = int(rng.integers(4))
        w = WD.GridWorld(lay, sc, start, ori, rng, 1, carry=1 if decoy_held else -1)
        opt = _r1a_optimal_fast(w)
        if opt <= 0:
            continue
        if bypass:
            wk = WD.GridWorld(WD.GLayout(lay.w, lay.h, lay.walls.copy(), lay.items, lay.doors, [], lay.goal),
                              sc, start, ori, rng, 1, carry=1 if decoy_held else -1)
            wk.lay.walls[yb, xw] = True
            ok = _r1a_optimal_fast(wk)
            if not 0 < opt < ok:
                continue
        w.max_steps = int(np.ceil(mult * opt)) + 6
        w.optimal = opt
        return w


def _episode_world_fast(seed: int, stage: str, ep: int, sch: dict):
    rng = np.random.default_rng([int(seed), 9_031, WD.STAGE_CODES.get(stage, 99), int(ep)])
    if stage in ("R1a", "R4_R1a"):
        return _gen_r1a_fast(rng, sch["R1"], ep if stage == "R1a" else (ep * 2 + 1) % 12)
    if stage == "R3a":
        return _gen_r3a_fast(rng, sch["R3a"])
    return WD.episode_world(seed, stage, ep, sch)


def _run_ep(ag: PhaseKDynaAgent, w) -> dict[str, Any]:
    ag.begin_episode()
    while not w.done():
        raw = ag.select(w.observe())
        w.step(w.canon_of_raw(raw))
        ag.observe(w.observe())
    solved = int(w.solved())
    steps = int(w.steps)
    pickups = int(getattr(w, "pickups", 0))
    ag.end_episode()
    return {"solved": solved, "steps": steps, "pickups": pickups}


def gate_gd1(seed: int = GATE_SEED, s1_blob: bytes | None = None,
             her_blob: bytes | None = None, sc_shared: WD.GSchema | None = None) -> dict[str, Any]:
    """G-D1: Visual + behavioral temporary entity analogy -> permanent consolidation (strict perimeter).

    Zero direct calls to ag.ana.* outside begin_episode / select / observe / end_episode.
    """
    _arm_trap()
    ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B,
                                use_entity_analogy=1, consolidate_analogy=1))
    sc_a = sc_shared if sc_shared is not None else WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    # Domain A: teach S1 movement kinematics + key + locked_door
    if her_blob is not None:
        ag.import_persistent_state(her_blob)
    else:
        if s1_blob is not None:
            ag.import_persistent_state(s1_blob)
        else:
            sch2 = K2W.stage_schemas(seed)
            for ep in range(10):
                _run_ep(ag, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 100, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
                if int(ag.kin.c_n[0]) >= 1:
                    break
        for t in range(3):
            w_a = _two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
            K3R._her_trajectory(ag, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    # Verify Domain A works before Domain B
    w_a_pre = _two_room_fast(sc_a, np.random.default_rng([seed, 104]), max_steps=48)
    r_a_pre = _run_ep(ag, w_a_pre)

    # Snapshot permanent concept bank E* before Domain B episode 1
    e_star_before = ag.bank.e_star.copy()
    n_concepts_before = ag.bank.count()
    bh_a = ag.bank.beta_hat()
    key_r = int(np.argmax(bh_a[:, AN.B_ACQ])) if n_concepts_before > 0 else -1
    door_r = int(np.argmax(bh_a[:, AN.B_MUT])) if n_concepts_before > 0 else -1
    distinct_concepts = bool(n_concepts_before >= 2 and key_r != door_r)

    # Domain B: disjoint action IDs & entity attribute IDs, 1 key + 1 pickable distractor ("ball") + 1 immovable distractor + 1 door
    sc_b = WD.make_gschema(np.random.default_rng([seed, 201]), n_dist=2, opaque_frame=False)
    rng_b = np.random.default_rng([seed, 202])
    w_b = _two_room_fast(sc_b, rng_b, max_steps=128)
    # Place key farther from start and distractors (immovable obj + pickable ball) closer (dist >= 2 so start isn't walled in)
    # so the agent naturally probes and suppresses a distractor on its way to solving Domain B in Episode 1.
    xw = w_b.lay.w // 2
    yd = int(w_b.doors[0].pos[1])
    sx_b, sy_b = int(w_b.pos[0]), int(w_b.pos[1])
    left_all = [(x, y) for (x, y) in WD._free(w_b.lay, set()) if x < xw and (x, y) != (sx_b, sy_b) and (x, y) != (xw - 1, yd)]
    non_adj = [c for c in left_all if abs(c[0] - sx_b) + abs(c[1] - sy_b) >= 2]
    pool_b = non_adj if len(non_adj) >= 3 else left_all
    pool_b.sort(key=lambda c: abs(c[0] - sx_b) + abs(c[1] - sy_b))
    key_cell = pool_b[-1]
    obj_cell = pool_b[0]
    ball_cell = pool_b[1]
    w_b.items[0].pos = key_cell
    w_b.items[1].pos = ball_cell
    w_b.lay.items = list(w_b.items)
    w_b.objs = [WD.Obj(0, 0, obj_cell)]
    w_b.lay.objs = list(w_b.objs)
    w_b.max_steps = 128
    # Deceptive lookalike: the immovable distractor also carries Domain A's familiar key kind code (as R2a recombinant
    # prototypes do), so analogy genuinely prioritizes it, tests it and must suppress it before solving via the true key.
    deceptive_attr = (int(sc_a.k_kind), int(sc_a.kinds["key"]))
    base_observe_b = w_b.observe

    def _observe_deceptive() -> WD.Obs:
        o = base_observe_b()
        hit_e = np.flatnonzero((o.cont[:, 1] > 0.5) & (np.rint(o.cont[:, 2]) == obj_cell[0])
                               & (np.rint(o.cont[:, 3]) == obj_cell[1]))
        if hit_e.size == 0:
            return o
        r_obj = int(o.cont[int(hit_e[0]), 0])
        row = np.array([[r_obj, deceptive_attr[0], deceptive_attr[1]]], dtype=np.int64)
        disc = np.concatenate([o.disc, row], axis=0)
        disc = disc[np.lexsort((disc[:, 2], disc[:, 1], disc[:, 0]))]
        return dataclasses.replace(o, disc=disc)

    w_b.observe = _observe_deceptive

    obs_b0 = w_b.observe()
    kp_pos_b0 = (int(w_b.items[0].pos[0]), int(w_b.items[0].pos[1]))
    # Record opaque entity hashes of both distractors (pickable ball + immovable obj) from initial observation
    p_b0 = API.perceive(*API.IO.encode(obs_b0))
    dist_hashes = set()
    dist_positions = [w_b.items[1].pos] + [ob.pos for ob in w_b.objs]
    for dpos in dist_positions:
        op = np.array([dpos[0], dpos[1]], dtype=np.int64)
        for e in range(p_b0.n):
            if e != p_b0.f and int(p_b0.haspos[e]) and int(p_b0.pos[e, 0]) == op[0] and int(p_b0.pos[e, 1]) == op[1]:
                dist_hashes.add(int(p_b0.ehash[e]))

    ag.begin_episode()
    max_delta_estar_mid = 0.0
    while not w_b.done():
        raw = ag.select(w_b.observe())
        w_b.step(w_b.canon_of_raw(raw))
        ag.observe(w_b.observe())
        delta_mid = float(np.max(np.abs(ag.bank.e_star - e_star_before)))
        if delta_mid > max_delta_estar_mid:
            max_delta_estar_mid = delta_mid
    solved_b = int(w_b.solved())
    # Read-only inspection of live distractor suppression before end_episode()
    s_b = ag.kin.find_scope(obs_b0.acts[:, 0])
    distractor_suppressed = False
    distractor_post_min = 1.0
    if s_b >= 0 and key_r >= 0:
        for dh in dist_hashes:
            dp = ag._proto_index(s_b, dh)
            if 0 <= dp < ag.ana.n_protos and float(ag.ana.n_obs[dp].sum()) > 0.0:
                pv = float(ag.ana.phi_post[dp, key_r])
                distractor_post_min = min(distractor_post_min, pv)
                if pv < 0.05:
                    distractor_suppressed = True
    ag.end_episode()

    # After consolidation, test direct W_e embedding (gamma_p = 0) on Domain B's key prototype
    we_cos = 0.0
    we_margin_over_door = -2.0
    best_r_b = -1
    if s_b >= 0 and key_r >= 0 and door_r >= 0:
        kp_pos = np.array([kp_pos_b0[0], kp_pos_b0[1]], dtype=np.int64)
        key_hash_b = 0
        for e in range(p_b0.n):
            if e != p_b0.f and int(p_b0.haspos[e]) and int(p_b0.pos[e, 0]) == kp_pos[0] and int(p_b0.pos[e, 1]) == kp_pos[1]:
                key_hash_b = int(p_b0.ehash[e])
                break
        kp_b = ag._proto_index(s_b, key_hash_b) if key_hash_b else -1
        _, _, ppairs = ag._p_table(s_b)
        if 0 <= kp_b < ppairs.shape[0]:
            ep_direct = ag.core.embed_pairs(ppairs[kp_b : kp_b + 1])[0]
            best_r_b, we_cos, _ = ag.bank.best_concept_by_embedding(ep_direct)
            cos_key = float(ep_direct @ ag.bank.e_star[key_r].astype(np.float64))
            cos_door = float(ep_direct @ ag.bank.e_star[door_r].astype(np.float64))
            we_margin_over_door = cos_key - cos_door

    # Check Domain A retention after Domain B consolidation
    w_a_post = _two_room_fast(sc_a, np.random.default_rng([seed, 105]), max_steps=64)
    r_a_post = _run_ep(ag, w_a_post)
    calls = PL.CALLS.copy()
    _disarm_trap()
    passed = bool(
        distinct_concepts
        and max_delta_estar_mid == 0.0
        and distractor_suppressed
        and solved_b == 1
        and best_r_b == key_r
        and we_margin_over_door >= 0.25
        and r_a_post["solved"] == 1
        and int(calls.sum()) == 0
    )
    return {
        "gate": "G-D1",
        "passed": passed,
        "domain_a_pre_solved": r_a_pre["solved"],
        "domain_b_solved": solved_b,
        "domain_a_post_solved": r_a_post["solved"],
        "max_delta_estar_mid": max_delta_estar_mid,
        "n_concepts_before": n_concepts_before,
        "n_concepts_after": ag.bank.count(),
        "key_r": key_r,
        "door_r": door_r,
        "best_r_b": best_r_b,
        "distractor_suppressed": distractor_suppressed,
        "distractor_post_min": round(distractor_post_min, 6),
        "we_cos": round(we_cos, 4),
        "we_margin_over_door": round(we_margin_over_door, 4),
        "trapped_calls": calls.tolist(),
    }


def gate_gd2(seed: int = GATE_SEED, s1_blob: bytes | None = None,
             her_blob: bytes | None = None, sc_shared: WD.GSchema | None = None) -> dict[str, Any]:
    """G-D2: Bypass vs. locked route without h_rel.

    On the 8-step open bypass vs 12-step locked crossing pair, table-free Dyna-2 solves the open layout
    in 8 steps (0 pickups) and the closed layout in 12 steps (1 pickup).
    """
    _arm_trap()
    sc = sc_shared if sc_shared is not None else WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    if her_blob is not None:
        ag.import_persistent_state(her_blob)
    else:
        if s1_blob is not None:
            ag.import_persistent_state(s1_blob)
        else:
            sch2 = K2W.stage_schemas(seed)
            for ep in range(10):
                _run_ep(ag, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 100, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
                if int(ag.kin.c_n[0]) >= 1:
                    break
        for t in range(3):
            w = _two_room_fast(sc, np.random.default_rng([seed, 102, t]), max_steps=64)
            K3R._her_trajectory(ag, w, np.random.default_rng([seed, 103, t]), True, 64)
    # One ordinary Domain A episode (as in G-D1's pre-check): the scripted HER fixtures never reach the goal, so
    # V_theta is distilled only from an episode the agent itself solves
    r_warm = _run_ep(ag, _two_room_fast(sc, np.random.default_rng([seed, 104]), max_steps=48))
    w_open = K3R._bypass_world(sc, True, np.random.default_rng([seed, 841, 1]))
    r_open = _run_ep(ag, w_open)
    w_closed = K3R._bypass_world(sc, False, np.random.default_rng([seed, 841, 0]))
    r_closed = _run_ep(ag, w_closed)
    calls = PL.CALLS.copy()
    _disarm_trap()
    passed = bool(
        r_open["solved"] == 1
        and r_open["steps"] == int(w_open.optimal)
        and r_open["pickups"] == 0
        and r_closed["solved"] == 1
        and r_closed["steps"] == int(w_closed.optimal)
        and r_closed["pickups"] == 1
        and int(calls.sum()) == 0
    )
    return {
        "gate": "G-D2",
        "passed": passed,
        "warmup_solved": r_warm["solved"],
        "open_bypass": {"solved": r_open["solved"], "steps": r_open["steps"], "optimal": int(w_open.optimal),
                        "pickups": r_open["pickups"]},
        "locked_route": {"solved": r_closed["solved"], "steps": r_closed["steps"], "optimal": int(w_closed.optimal),
                         "pickups": r_closed["pickups"]},
        "trapped_calls": calls.tolist(),
    }


def gate_gd3(seed: int = GATE_SEED, r1a_blob: bytes | None = None) -> dict[str, Any]:
    """G-D3: Single-surprise coupled override & temporary analogy rejection.

    On the R3a coupled-key fixture (near key_A seals door_2, far key_B opens cleanly), after 1 observed surprise,
    Phi_tilde_E / OverrideTable suppresses key_A and Dyna-2 backups depress the key_A trajectory in w_fast,
    solving the next episode via key_B with 0 key_A pickups.
    """
    _arm_trap()
    sch = WD.stage_schemas(seed)
    ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    if r1a_blob is not None:
        ag.import_persistent_state(r1a_blob)
    else:
        for ep in range(WD.STAGE_EPISODES["S1"]):
            _run_ep(ag, WD.episode_world(seed, "S1", ep, sch))
            if int(ag.kin.c_n[0]) >= 1:
                break
        for ep in (0, 1, 2, 4):
            _run_ep(ag, _episode_world_fast(seed, "R1a", ep, sch))
    # Episode 1: strictly through normal begin_episode / select / observe / end_episode perimeter (zero K3R.inject)
    w = _gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
    _run_ep(ag, w)
    coupled = w.doors[1].state == WD.SEALED
    w2 = _gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
    ag.begin_episode()
    picks: list[int] = []
    while not w2.done():
        raw = ag.select(w2.observe())
        a = w2.canon_of_raw(raw)
        if a == WD.G_PICK and w2.item_at(w2.pos + WD.DIRS[w2.ori]) >= 0:
            picks.append(int(w2.item_at(w2.pos + WD.DIRS[w2.ori])))
        w2.step(a)
        ag.observe(w2.observe())
    solved = int(w2.solved())
    steps = int(w2.steps)
    ag.end_episode()
    wrong_picks = int(sum(1 for k in picks if k == 0))
    calls = PL.CALLS.copy()
    _disarm_trap()
    passed = bool(coupled and solved == 1 and wrong_picks == 0 and int(calls.sum()) == 0)
    return {
        "gate": "G-D3",
        "passed": passed,
        "coupled_effect_happened": bool(coupled),
        "solved": solved,
        "steps": steps,
        "keys_picked": picks,
        "wrong_key_selections": wrong_picks,
        "trapped_calls": calls.tolist(),
    }


def _u_detour_world(sc: WD.GSchema, rng: np.random.Generator, max_steps: int = 48) -> WD.GridWorld:
    """9x5 U-detour room: start (2, 1) facing +x, goal (6, 1), wall x = 4 for y in {1, 2} (gap at y = 3).

    The metric bound |x - g|_1 = 4 under-estimates the true cost-to-go, so only planning backups can lower V(s0).
    """
    walls = np.zeros((5, 9), dtype=bool)
    walls[0, :] = True
    walls[4, :] = True
    walls[:, 0] = True
    walls[:, 8] = True
    walls[1:3, 4] = True
    lay = WD.GLayout(w=9, h=5, walls=walls, items=[], doors=[], goal=(6, 1))
    return WD.GridWorld(lay, sc, (2, 1), 0, rng, int(max_steps), optimal=1)


def _grid_cost_to_go(w: WD.GridWorld) -> int:
    """Exact BFS cost-to-go over (pos, ori) with TL / TR / FWD / BWD (ground truth for G-D4 only)."""
    start = (int(w.pos[0]), int(w.pos[1]), int(w.ori))
    goal = tuple(w.lay.goal)
    seen = {start: 0}
    frontier = [start]
    while frontier:
        nxt = []
        for (x, y, o) in frontier:
            dcur = seen[(x, y, o)]
            if (x, y) == goal:
                return dcur
            cands = [(x, y, (o - 1) % 4), (x, y, (o + 1) % 4)]
            for sgn in (1, -1):
                tx, ty = x + sgn * int(WD.DIRS[o][0]), y + sgn * int(WD.DIRS[o][1])
                if not w.blocked((tx, ty)):
                    cands.append((tx, ty, o))
            for c in cands:
                if c not in seen:
                    seen[c] = dcur + 1
                    nxt.append(c)
        frontier = nxt
    return 10 ** 6


def gate_gd4(seed: int = GATE_SEED, her_blob: bytes | None = None,
             sc_shared: WD.GSchema | None = None) -> dict[str, Any]:
    """G-D4: Prioritized feature backups vs. B = 0 and uniform backups through the agent perimeter.

    On the U-detour room (metric bound 4 << true cost-to-go), one `select()` call at s0 (zero environment steps,
    zero `observe()` calls) with B = 16 prioritized Dyna-2 backups must move V(s0) = V_theta + w_fast closer to the
    exact cost-to-go than B = 0, and no further than B = 16 uniform replay draws; the B = 16 prioritized agent then
    solves the room end to end through begin_episode / select / observe / end_episode.
    """
    _arm_trap()
    sc = sc_shared if sc_shared is not None else WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    if her_blob is None:
        ag_pre = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
        sch2 = K2W.stage_schemas(seed)
        for ep in range(10):
            _run_ep(ag_pre, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 100, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
            if int(ag_pre.kin.c_n[0]) >= 1:
                break
        for t in range(3):
            w = _two_room_fast(sc, np.random.default_rng([seed, 102, t]), max_steps=64)
            K3R._her_trajectory(ag_pre, w, np.random.default_rng([seed, 103, t]), True, 64)
        her_blob = ag_pre.export_persistent_state()
    v_star = -float(_grid_cost_to_go(_u_detour_world(sc, np.random.default_rng([seed, 571]))))
    out: dict[str, Any] = {"v_star_s0": v_star}
    for name, budget, uniform in (("B0", 0, 0), ("B16_uniform", 16, 1), ("B16_prioritized", 16, 0)):
        ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=budget,
                                    dyna_uniform=uniform))
        ag.import_persistent_state(her_blob)
        w = _u_detour_world(sc, np.random.default_rng([seed, 571]))
        ag.begin_episode()
        real_before = ag.dyna.real_updates
        b_before = ag.dyna.backups_total
        ag.select(w.observe())
        ctl = int(ag.ctl)
        sv = ag._dyna_step_vec
        v0 = float(sv[2]) + ag.dyna.v_fast(sv[0]) if sv else float("nan")
        backups = int(ag.dyna.backups_total - b_before)
        zero_env = bool(ag.dyna.real_updates == real_before)
        ag.end_episode()
        out[name] = {
            "v_s0": round(float(v0), 6),
            "abs_err_s0": round(abs(float(v0) - v_star), 6),
            "controller_id": ctl,
            "dyna_goal_controller": bool(ctl == API.CT_Q_GOAL),
            "zero_extra_env_steps": zero_env,
            "backups": backups,
        }
    ag_e = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=16))
    ag_e.import_persistent_state(her_blob)
    r_e2e = _run_ep(ag_e, _u_detour_world(sc, np.random.default_rng([seed, 571])))
    out["B16_prioritized_episode"] = {"solved": r_e2e["solved"], "steps": r_e2e["steps"], "optimal": int(-v_star)}
    calls = PL.CALLS.copy()
    _disarm_trap()
    e_b0 = out["B0"]["abs_err_s0"]
    e_uni = out["B16_uniform"]["abs_err_s0"]
    e_pri = out["B16_prioritized"]["abs_err_s0"]
    passed = bool(
        e_pri < e_b0 - 1e-4
        and e_pri < e_uni - 1e-4
        and out["B16_prioritized"]["zero_extra_env_steps"]
        and out["B16_prioritized"]["backups"] <= 16
        and r_e2e["solved"] == 1
        and int(calls.sum()) == 0
    )
    out["trapped_calls"] = calls.tolist()
    out["gate"] = "G-D4"
    out["passed"] = passed
    return out


class _ContinuousSpatialS1:
    """Continuous-coordinate wrapper around WD.Spatial (S1) with coordinates scaled by 0.75."""

    def __init__(self, w: WD.Spatial, coord_scale: float = 0.75) -> None:
        self._w = w
        self.coord_scale = float(coord_scale)

    def __getattr__(self, name: str):
        return getattr(self._w, name)

    def observe(self) -> WD.Obs:
        o = self._w.observe()
        c = o.cont.copy()
        hp = c[:, 1] > 0.5
        c[hp, 2:4] = c[hp, 2:4] * self.coord_scale
        return WD.Obs(o.ids, o.focal, o.disc, c, o.dims, o.edges, o.acts, o.goals, o.prompt, o.flags, o.reward)


class _ContinuousR2UnlockWorld:
    """Perimeter-compatible non-collinear continuous R^2 locked-door world (coordinates scaled by 0.75, zero oracle).

    start = (0.75, 1.50) facing +x; key = (0.75, 0.75) (strictly off the start->goal line);
    locked door = (2.25, 1.50) on bisecting wall x = 2.25; goal = (3.75, 1.50).
    """

    def __init__(self, sc: WD.GSchema, rng: np.random.Generator, max_steps: int = 64,
                 coord_scale: float = 0.75, key_pos: tuple[int, int] = (1, 1)) -> None:
        self.coord_scale = float(coord_scale)
        walls = np.zeros((5, 7), dtype=bool)
        walls[0, :] = True
        walls[4, :] = True
        walls[:, 0] = True
        walls[:, 6] = True
        walls[1:4, 3] = True
        walls[2, 3] = False
        lay = WD.GLayout(
            w=7, h=5, walls=walls,
            items=[WD.Item("key", 0, key_pos)],
            doors=[WD.Door((3, 2), WD.LOCKED)],
            goal=(5, 2),
        )
        self._w = WD.GridWorld(lay, sc, (1, 2), 0, rng, int(max_steps), optimal=12)
        self.steps = 0

    def __getattr__(self, name: str):
        return getattr(self._w, name)

    def canon_of_raw(self, raw: int) -> int:
        return self._w.canon_of_raw(raw)

    def done(self) -> bool:
        return self._w.done()

    def solved(self) -> bool:
        return self._w.solved()

    def step(self, a: int) -> None:
        self._w.step(a)
        self.steps = int(self._w.steps)

    def observe(self) -> WD.Obs:
        o = self._w.observe()
        c = o.cont.copy()
        hp = c[:, 1] > 0.5
        c[hp, 2:4] = c[hp, 2:4] * self.coord_scale
        return WD.Obs(o.ids, o.focal, o.disc, c, o.dims, o.edges, o.acts, o.goals, o.prompt, o.flags, o.reward)


def gate_gd5(seed: int = GATE_SEED, s1_blob: bytes | None = None,
             her_blob: bytes | None = None, sc_shared: WD.GSchema | None = None) -> dict[str, Any]:
    """G-D5: True in-room rare clutter invariance and end-to-end perimeter continuous R^2 navigation-unlock."""
    _arm_trap()
    sc = sc_shared if sc_shared is not None else WD.make_gschema(np.random.default_rng([seed, 501]), n_dist=0, opaque_frame=False)
    if her_blob is not None:
        base_blob = her_blob
    else:
        ag_pre = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
        if s1_blob is not None:
            ag_pre.import_persistent_state(s1_blob)
        else:
            sch2 = K2W.stage_schemas(seed)
            for ep in range(10):
                _run_ep(ag_pre, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 500, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
                if int(ag_pre.kin.c_n[0]) >= 1:
                    break
        for t in range(3):
            w = _two_room_fast(sc, np.random.default_rng([seed, 502, t]), max_steps=64)
            K3R._her_trajectory(ag_pre, w, np.random.default_rng([seed, 503, t]), True, 64)
        base_blob = ag_pre.export_persistent_state()

    # Paired evaluation from identical base_blob checkpoint (zero sequential training leak between clean and clutter)
    ag_clean = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    ag_clean.import_persistent_state(base_blob)
    w_clean = _two_room_fast(sc, np.random.default_rng([seed, 504]), max_steps=64)
    r_clean = _run_ep(ag_clean, w_clean)

    # Same locked-door room with 32 rare clutter entities (<= 2 instances per attribute code) inside & around room,
    # including 8 clutter entities closer to focal than the key, with per-step random clutter mutations
    ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    ag.import_persistent_state(base_blob)
    w_clut = _two_room_fast(sc, np.random.default_rng([seed, 504]), max_steps=64)
    base_obs = w_clut.observe
    rng_c = np.random.default_rng([seed, 505])
    clut_ids = np.arange(90000, 90032, dtype=np.int64)
    f0 = w_clut.pos.copy()
    # 12 inside-room clutter positions near focal + 20 around the room
    in_room = []
    for dx in (-1, 0, 1, 2):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            cx, cy = int(np.clip(f0[0] + dx, 1, 3)), int(np.clip(f0[1] + dy, 1, 7))
            in_room.append([cx, cy])
    in_room = np.asarray(in_room[:12], dtype=np.int64)
    around = rng_c.integers(10, 24, size=(32 - in_room.shape[0], 2))
    clut_pos = np.concatenate([in_room, around], axis=0)
    clut_attr_k = int(rng_c.integers(50000, 60000))
    # 16 distinct attribute codes x 2 instances each (strictly <= 2 instances per code -> rare prototypes)
    clut_attr_v = np.repeat(np.arange(1000, 1016, dtype=np.int64), 2)

    ag.begin_episode()
    while not w_clut.done():
        o = base_obs()
        n0 = o.ids.shape[0]
        new_ids = np.concatenate([o.ids, clut_ids])
        c_disc = np.stack([np.arange(n0, n0 + 32, dtype=np.int64),
                           np.full(32, clut_attr_k, dtype=np.int64),
                           clut_attr_v.astype(np.int64)], axis=1)
        new_disc = np.concatenate([o.disc, c_disc], axis=0)
        c_cont = np.zeros((32, o.cont.shape[1]), dtype=np.float64)
        c_cont[:, 0] = np.arange(n0, n0 + 32, dtype=np.float64)
        c_cont[:, 1] = 1.0
        c_cont[:, 2] = clut_pos[:, 0].astype(np.float64)
        c_cont[:, 3] = clut_pos[:, 1].astype(np.float64)
        new_cont = np.concatenate([o.cont, c_cont], axis=0)
        o_clut = WD.Obs(new_ids, o.focal, new_disc, new_cont, o.dims, o.edges, o.acts, o.goals,
                        o.prompt, o.flags, o.reward)
        raw = ag.select(o_clut)
        w_clut.step(w_clut.canon_of_raw(raw))
        # Mutate a clutter entity's attribute every step (preserving <= 2 instances/code) to stress causal-only delta_mut_hash
        clut_attr_v[int(w_clut.steps) % 32] ^= 16
        o2 = base_obs()
        n2 = o2.ids.shape[0]
        c_disc2 = np.stack([np.arange(n2, n2 + 32, dtype=np.int64),
                            np.full(32, clut_attr_k, dtype=np.int64),
                            clut_attr_v.astype(np.int64)], axis=1)
        o2_clut = WD.Obs(np.concatenate([o2.ids, clut_ids]), o2.focal, np.concatenate([o2.disc, c_disc2], axis=0),
                         np.concatenate([o2.cont, c_cont], axis=0), o2.dims, o2.edges, o2.acts, o2.goals,
                         o2.prompt, o2.flags, o2.reward)
        ag.observe(o2_clut)
    r_clut = {"solved": int(w_clut.solved()), "steps": int(w_clut.steps)}
    w_fast_bytes = int(ag.dyna.w_fast.nbytes)
    ag.end_episode()

    # Non-collinear continuous-coordinate R^2 locked-door unlock with non-hundredth coord_scale = 1/3 (zero oracle)
    c_scale = 1.0 / 3.0
    sc_cont = WD.make_gschema(np.random.default_rng([seed, 506]), n_dist=0, opaque_frame=False)
    ag_c = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    sch2_c = K2W.stage_schemas(seed)
    for ep_c in range(10):
        w_cs1 = _ContinuousSpatialS1(WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 505, ep_c]),
                                                           sch2_c["S1"], ep_c % 2 == 1, 2.5)), coord_scale=c_scale)
        _run_ep(ag_c, w_cs1)
        if int(ag_c.kin.c_n[0]) >= 1:
            break
    for ci, kpos in enumerate(((1, 3), (2, 1))):
        w_ct = _ContinuousR2UnlockWorld(sc_cont, np.random.default_rng([seed, 508, ci]), max_steps=64,
                                        coord_scale=c_scale, key_pos=kpos)
        K3R._her_trajectory(ag_c, w_ct, np.random.default_rng([seed, 509, ci]), True, 64)
    w_cont = _ContinuousR2UnlockWorld(sc_cont, np.random.default_rng([seed, 507]), max_steps=64,
                                      coord_scale=c_scale, key_pos=(1, 1))
    r_cont = _run_ep(ag_c, w_cont)
    cont_solved = bool(r_cont["solved"] == 1)
    calls = PL.CALLS.copy()
    _disarm_trap()
    ratio = float(r_clut["steps"]) / float(max(r_clean["steps"], 1))
    passed = bool(
        r_clean["solved"] == 1
        and r_clut["solved"] == 1
        and ratio <= 1.10
        and w_fast_bytes == 16384
        and int(ag_c.dyna.w_fast.nbytes) == 16384
        and cont_solved
        and int(calls.sum()) == 0
    )
    return {
        "gate": "G-D5",
        "passed": passed,
        "clean_room": r_clean,
        "clutter_32_room": r_clut,
        "step_ratio": round(ratio, 4),
        "w_fast_bytes": w_fast_bytes,
        "continuous_r2_solved": cont_solved,
        "continuous_r2_steps": r_cont["steps"],
        "trapped_calls": calls.tolist(),
    }


def gate_gd6(seed: int = GATE_SEED, r1a_blob: bytes | None = None) -> dict[str, Any]:
    """G-D6: Language-independence, PI06 < 5.00 MiB, frozen isolation, and R3a ep-6 boundary resume."""
    audit = PJR.verify_language_independence(CORE_DIR)
    _arm_trap()
    sch = WD.stage_schemas(seed)
    ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    # Train lightly on S1 + R1a + R3a[0..3]
    if r1a_blob is not None:
        ag.import_persistent_state(r1a_blob)
    else:
        for ep in range(4):
            _run_ep(ag, WD.episode_world(seed, "S1", ep, sch))
            if int(ag.kin.c_n[0]) >= 1:
                break
        for ep in range(4):
            _run_ep(ag, _episode_world_fast(seed, "R1a", ep, sch))
    for ep in range(6):
        _run_ep(ag, _episode_world_fast(seed, "R3a", ep, sch))

    # PI06 < 5.00 MiB and bit-identical round-trip
    blob = ag.export_persistent_state()
    pi06_bytes = len(blob)
    sha_before = ag.persistent_state_sha256()
    ag_rt = PhaseKDynaAgent(Config(seed=seed + 99, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    ag_rt.import_persistent_state(blob)
    rt_exact = (ag_rt.persistent_state_sha256() == sha_before)

    # Frozen isolation on R2b and R4_R1a
    ag_fr = PhaseKDynaAgent(Config(seed=seed + 100, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    ag_fr.import_persistent_state(blob)
    ag_fr.set_frozen(True)
    learned_before = ag_fr.learned_state_sha256()
    k3_hashes_before = K3R._learned_state_hashes(ag_fr)
    _run_ep(ag_fr, WD.episode_world(seed, "R2b", 0, sch))
    _run_ep(ag_fr, _episode_world_fast(seed, "R4_R1a", 0, sch))
    frozen_unchanged = (ag_fr.learned_state_sha256() == learned_before
                        and K3R._learned_state_hashes(ag_fr) == k3_hashes_before)

    # R3a episode-6 boundary fresh-agent PI06 resume
    res_orig, res_rest = [], []
    for ep in (6, 7):
        res_orig.append(_run_ep(ag, _episode_world_fast(seed, "R3a", ep, sch)))
        res_rest.append(_run_ep(ag_rt, _episode_world_fast(seed, "R3a", ep, sch)))
    resume_outcomes_equal = (res_orig == res_rest)
    resume_pi06_equal = (ag.export_persistent_state() == ag_rt.export_persistent_state())
    calls = PL.CALLS.copy()
    _disarm_trap()
    passed = bool(
        audit["passed"]
        and int(calls.sum()) == 0
        and pi06_bytes < API.PERSISTENT_BUDGET_BYTES
        and rt_exact
        and frozen_unchanged
        and resume_outcomes_equal
        and resume_pi06_equal
    )
    return {
        "gate": "G-D6",
        "passed": passed,
        "audit_violations": int(audit["n_violations"]),
        "trapped_calls": calls.tolist(),
        "pi06_bytes": pi06_bytes,
        "pi06_roundtrip_exact": rt_exact,
        "frozen_isolation_unchanged": frozen_unchanged,
        "r3a_ep6_resume_outcomes_equal": resume_outcomes_equal,
        "r3a_ep6_resume_pi06_equal": resume_pi06_equal,
    }


def run_all_gates(seed: int = GATE_SEED) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Pre-teach S1 once, then branch via PI06 into Domain A HER (G-D1/D2/D5) and R1a (G-D3/D6)
    sch2 = K2W.stage_schemas(seed)
    ag_s1 = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    for ep in range(10):
        _run_ep(ag_s1, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 100, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
        if int(ag_s1.kin.c_n[0]) >= 1:
            break
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = _two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()

    sch = WD.stage_schemas(seed)
    ag_r1a = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATE_B))
    ag_r1a.import_persistent_state(s1_blob)
    for ep in (0, 1, 2, 4):
        _run_ep(ag_r1a, _episode_world_fast(seed, "R1a", ep, sch))
    r1a_blob = ag_r1a.export_persistent_state()

    gates = {}
    runners = (
        ("G-D1", lambda s: gate_gd1(s, her_blob=her_blob, sc_shared=sc_a)),
        ("G-D2", lambda s: gate_gd2(s, her_blob=her_blob, sc_shared=sc_a)),
        ("G-D3", lambda s: gate_gd3(s, r1a_blob=r1a_blob)),
        ("G-D4", lambda s: gate_gd4(s, her_blob=her_blob, sc_shared=sc_a)),
        ("G-D5", lambda s: gate_gd5(s, her_blob=her_blob, sc_shared=sc_a)),
        ("G-D6", lambda s: gate_gd6(s, r1a_blob=r1a_blob)),
    )
    for name, fn in runners:
        g0 = time.perf_counter()
        res = fn(seed)
        res["wall_s"] = round(time.perf_counter() - g0, 3)
        gates[name] = res
    wall = round(time.perf_counter() - t0, 3)
    return {"seed": seed, "passed": all(g["passed"] for g in gates.values()), "wall_s": wall, "gates": gates}


if __name__ == "__main__":
    import json
    print(json.dumps(run_all_gates(GATE_SEED), indent=2))
