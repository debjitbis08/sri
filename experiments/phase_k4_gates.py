"""Phase K.4 startup gates G-K4-1 .. G-K4-6 (docs/phase-k4-design.md §5.1), gate seed 791 only.

Every agent-level check runs through the normal begin_episode / select / observe / end_episode perimeter. World
fixtures are reused read-only from the closed K-Dyna and K.3 experiment modules (no agent code from either is used).
Each gate returns a dict with a boolean `passed` and its raw readings; gates are deterministic. Wall times are
returned separately under `_runtime`.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import phase_j_contract as PJR  # noqa: E402
from experiments import phase_k2_worlds as K2W  # noqa: E402
from experiments import phase_k3_contract as K3R  # noqa: E402
from experiments import phase_k3_worlds as WD  # noqa: E402
from experiments import phase_kdyna_gates as KDG  # noqa: E402  (world fixtures only)
from src.phase_k4_core import Config, PhaseK4Agent  # noqa: E402
from src.phase_k4_core import analogy as AN  # noqa: E402
from src.phase_k4_core import api as API  # noqa: E402
from src.phase_k4_core import causal as CA  # noqa: E402
from src.phase_k4_core import planner as PL  # noqa: E402
from src.phase_k4_core import planner_brtdp as PB  # noqa: E402
from src.phase_k4_core.state import pair_code  # noqa: E402

CORE_DIR = REPO_ROOT / "src" / "phase_k4_core"
GATE_SEED = 791
_two_room_fast = KDG._two_room_fast
_episode_world_fast = KDG._episode_world_fast
_gen_r3a_fast = KDG._gen_r3a_fast


def _agent(seed: int, **kw: int) -> PhaseK4Agent:
    return PhaseK4Agent(Config(seed=seed, **kw))


def _run_ep(ag: PhaseK4Agent, w, obs_fn=None) -> dict[str, Any]:
    """One episode through the perimeter, with the first goal search's readings (plan_info, root option count)
    and the number of empty-handed toggles of a door (world truth, for G-K4-2)."""
    obs = obs_fn if obs_fn is not None else w.observe
    ag.begin_episode()
    first_info, first_opts = None, -1
    bare_toggles = 0
    probe_raw: list[int] = []
    ovr0 = int(ag.stats[API.ST_VALUE_OVR_UNGROUNDED])
    while not w.done():
        n_pr = int(ag.ep[API.EP_PROBES])
        raw = ag.select(obs())
        if int(ag.ep[API.EP_PROBES]) > n_pr:
            probe_raw.append(int(ag.pre[2]) if ag.pre is not None else -1)  # scope action index, not the raw ID
        if first_info is None and float(ag.plan_info[3]) + float(ag.plan_info[4]) > 0.0:
            first_info = ag.plan_info.copy()
            first_opts = int(ag.brtdp.o_n[0]) if ag.brtdp.n_node > 0 else 0
        a = w.canon_of_raw(raw)
        if isinstance(w, WD.GridWorld) and a == WD.G_TOG and int(w.carry) < 0 and w.door_at(w.pos + WD.DIRS[w.ori]) >= 0:
            bare_toggles += 1
        w.step(a)
        ag.observe(obs())
    out = {"solved": int(w.solved()), "steps": int(w.steps), "pickups": int(getattr(w, "pickups", 0)),
           "bare_door_toggles": bare_toggles, "first_plan_info": [] if first_info is None else first_info.round(6).tolist(),
           "first_root_options": first_opts}
    # probes are read before end_episode resets the episode counters; a generator probe is one whose action's column
    # in alignment row 0 at episode end is neither the null (distractor) column nor a canonical identity column
    # (unassigned columns count; every probe counts when the scope has no alignment rows)
    s = int(ag.scope)
    kin = ag.kin
    if 0 <= s < kin.hyp_n.size and int(kin.hyp_n[s]) > 0 and int(kin.s_canon[s]) >= 0:
        c = int(kin.s_canon[s])
        ns = int(kin.c_meta[c, 1])
        gen = 0
        for a in probe_raw:
            col = int(kin.hA[s, 0, a]) if 0 <= a < kin.hA.shape[2] else -1
            if col == API.NULL:
                continue
            if (0 <= col < kin.c_T.shape[1] and np.array_equal(kin.c_T[c, col, :ns], np.arange(ns))
                    and not bool(np.any(kin.c_D[c, col, :ns]))):
                continue
            gen += 1
    else:
        gen = len(probe_raw)
    out["probes"] = int(ag.ep[API.EP_PROBES])
    out["gen_probes"] = int(gen)
    out["value_ovr_ungrounded"] = int(ag.stats[API.ST_VALUE_OVR_UNGROUNDED]) - ovr0
    ag.end_episode()
    return out


def _teach_s1(ag: PhaseK4Agent, seed: int, tag: int = 100) -> None:
    sch2 = K2W.stage_schemas(seed)
    for ep in range(10):
        _run_ep(ag, WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, tag, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
        if int(ag.kin.c_n[0]) >= 1:
            break


# ---------------------------------------------------------------------------------------------------- G-K4-1
def gate_k4_1(seed: int, her_blob: bytes, sc_a) -> dict[str, Any]:
    """Entity analogy across an opaque domain with a deceptive lookalike, Domain A retention, and b+ / b- belief-key
    non-aliasing (pickup -> drop back to the same physical state vs a failed pickup)."""
    ag = _agent(seed)
    ag.import_persistent_state(her_blob)
    r_a_pre = _run_ep(ag, _two_room_fast(sc_a, np.random.default_rng([seed, 104]), max_steps=48))
    e_star_before = ag.bank.e_star.copy()
    n_before = ag.bank.count()
    bh = ag.bank.beta_hat()
    key_r = int(np.argmax(bh[:, AN.B_ACQ])) if n_before > 0 else -1
    door_r = int(np.argmax(bh[:, AN.B_MUT])) if n_before > 0 else -1
    sc_b = WD.make_gschema(np.random.default_rng([seed, 201]), n_dist=2, opaque_frame=False)
    w_b = _two_room_fast(sc_b, np.random.default_rng([seed, 202]), max_steps=128)
    xw, yd = w_b.lay.w // 2, int(w_b.doors[0].pos[1])
    sx, sy = int(w_b.pos[0]), int(w_b.pos[1])
    left = [(x, y) for (x, y) in WD._free(w_b.lay, set()) if x < xw and (x, y) != (sx, sy) and (x, y) != (xw - 1, yd)]
    far = [c for c in left if abs(c[0] - sx) + abs(c[1] - sy) >= 2]
    pool = far if len(far) >= 3 else left
    pool.sort(key=lambda c: (abs(c[0] - (xw - 1)) + abs(c[1] - yd), c))
    key_cell, obj_cell, ball_cell = pool[-1], pool[0], pool[1]
    w_b.items[0].pos, w_b.items[1].pos = key_cell, ball_cell
    w_b.lay.items = list(w_b.items)
    w_b.objs = [WD.Obj(0, 0, obj_cell)]
    w_b.lay.objs = list(w_b.objs)
    w_b.max_steps = 128
    deceptive = (int(sc_a.k_kind), int(sc_a.kinds["key"]))
    base_obs = w_b.observe

    def obs_b() -> WD.Obs:
        o = base_obs()
        hit = np.flatnonzero((o.cont[:, 1] > 0.5) & (np.rint(o.cont[:, 2]) == obj_cell[0])
                             & (np.rint(o.cont[:, 3]) == obj_cell[1]))
        if hit.size == 0:
            return o
        row = np.array([[int(o.cont[int(hit[0]), 0]), deceptive[0], deceptive[1]]], dtype=np.int64)
        disc = np.concatenate([o.disc, row], axis=0)
        return dataclasses.replace(o, disc=disc[np.lexsort((disc[:, 2], disc[:, 1], disc[:, 0]))])

    o0 = obs_b()
    p0 = API.perceive(*API.IO.encode(o0))
    dist_h, key_h = set(), 0
    for e in range(p0.n):
        if e == p0.f or not int(p0.haspos[e]):
            continue
        cell = (int(p0.pos[e, 0]), int(p0.pos[e, 1]))
        if cell in (ball_cell, obj_cell):
            dist_h.add(int(p0.ehash[e]))
        if cell == key_cell:
            key_h = int(p0.ehash[e])
    ag.begin_episode()
    max_d = 0.0
    while not w_b.done():
        raw = ag.select(obs_b())
        w_b.step(w_b.canon_of_raw(raw))
        ag.observe(obs_b())
        max_d = max(max_d, float(np.max(np.abs(ag.bank.e_star - e_star_before))))
    solved_b = int(w_b.solved())
    s_b = ag.kin.find_scope(o0.acts[:, 0])
    post_min = 1.0
    active_distractors = 0
    if s_b >= 0 and key_r >= 0:
        for dh in dist_h:
            dp = ag._proto_index(s_b, dh)
            if 0 <= dp < ag.ana.n_protos and float(ag.ana.n_obs[dp, 1:].sum()) > 0.0:
                active_distractors += 1
                post_min = min(post_min, float(ag.ana.phi_post[dp, key_r]))
    ag.end_episode()
    best_r_b, margin = -1, -2.0
    if s_b >= 0 and key_r >= 0 and door_r >= 0 and key_h:
        kp = ag._proto_index(s_b, key_h)
        _, _, ppairs = ag._p_table(s_b)
        if 0 <= kp < ppairs.shape[0]:
            e_dir = ag.core.embed_pairs(ppairs[kp:kp + 1])[0]
            best_r_b, _, _ = ag.bank.best_concept_by_embedding(e_dir)
            margin = float(e_dir @ ag.bank.e_star[key_r].astype(np.float64)
                           - e_dir @ ag.bank.e_star[door_r].astype(np.float64))
    r_a_post = _run_ep(ag, _two_room_fast(sc_a, np.random.default_rng([seed, 105]), max_steps=64))
    # b+ (picked up then dropped back: same physical state, confirmed bit) vs b- (failed pickup: refuted bit)
    pb = PB.OptionBRTDP()
    pk = 0x5EED
    keys = [pb._bkey(pk, 0, 0, 20), pb._bkey(pk, 1, 0, 20), pb._bkey(pk, 0, 1, 20)]
    non_alias = len(set(keys)) == 3
    passed = bool(n_before >= 2 and key_r != door_r and max_d == 0.0 and active_distractors > 0
                  and post_min < 0.05 and solved_b == 1
                  and best_r_b == key_r and margin >= 0.35 and r_a_post["solved"] == 1 and non_alias)
    return {"gate": "G-K4-1", "passed": passed, "domain_a_pre": r_a_pre, "domain_b_solved": solved_b,
            "domain_a_post": r_a_post, "max_delta_estar_mid": max_d, "n_concepts_before": n_before,
            "key_r": key_r, "door_r": door_r, "best_r_b": best_r_b, "we_margin_over_door": round(margin, 4),
            "distractor_post_min": round(post_min, 6), "active_distractors": active_distractors,
            "belief_keys_distinct": non_alias}


# ---------------------------------------------------------------------------------------------------- G-K4-2
def _closed_door_ball_world(sc, rng: np.random.Generator) -> WD.GridWorld:
    """Two rooms, CLOSED (unlocked) door, a ball and no key: opening the door while holding the ball is no evidence
    that the ball unlocks anything."""
    lay = WD._room(9)
    lay.walls[1:8, 4] = True
    lay.walls[4, 4] = False
    lay.doors = [WD.Door((4, 4), WD.CLOSED)]
    lay.items = [WD.Item("ball", 1, (2, 4))]
    lay.goal = (6, 4)
    w = WD.GridWorld(lay, sc, (1, 4), 0, rng, 1)
    w.optimal = WD.grid_optimal(w)
    w.max_steps = 40
    return w


def gate_k4_2(seed: int, her_blob: bytes, sc_a) -> dict[str, Any]:
    """Certified open bypass and the locked route without h_rel; no empty-handed door toggles once the key route is
    known; the locked route is pruned at h_0 = 9; ball + CLOSED door writes no V1 / C_CARRY_UNLOCK evidence."""
    no_hrel = not any(hasattr(PL, n) for n in ("h_rel", "h_base", "astar", "Sweep", "Search"))
    ag = _agent(seed)
    ag.import_persistent_state(her_blob)
    _run_ep(ag, _two_room_fast(sc_a, np.random.default_rng([seed, 104]), max_steps=48))
    w_open = K3R._bypass_world(sc_a, True, np.random.default_rng([seed, 841, 1]))
    r_open = _run_ep(ag, w_open)
    w_closed = K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0]))
    r_closed = _run_ep(ag, w_closed)
    w_closed2 = K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0]))
    r_closed2 = _run_ep(ag, w_closed2)
    w_short = K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0]))
    w_short.max_steps = 9
    r_short = _run_ep(ag, w_short)
    fi = r_short["first_plan_info"]
    pruned = (bool(fi) and fi[2] <= PB.v_fail(9, float(w_short.max_steps)) + PB.EPS  # b_ep = max(budget, h0) = 9
              and r_short["solved"] == 0)
    # ball + CLOSED door contrast fixture (scripted through the perimeter: pick the ball, open the door, walk on)
    cz_ag = _agent(seed)
    cz_ag.import_persistent_state(her_blob)
    w_c = _closed_door_ball_world(sc_a, np.random.default_rng([seed, 842]))
    cn0 = float(cz_ag.bank.C_n[:, :, AN.C_CARRY_UNLOCK].sum())
    v1_0 = float(cz_ag.ana.n_obs[:, AN.B_V1].sum())
    cz_ag.begin_episode()
    for cell, act in ((w_c.items[0].pos, WD.G_PICK), (w_c.doors[0].pos, WD.G_TOG)):
        for a in (K3R._face_path(w_c, cell) or []) + [act]:
            K3R.inject(cz_ag, w_c, a)
    door_opened = w_c.doors[0].state == WD.OPEN
    # walk through the open door onto the goal so the episode is solved (every attempt is committed at end_episode)
    for a in (K3R._face_path(w_c, w_c.lay.goal) or []) + [WD.G_FWD]:
        if not w_c.done():
            K3R.inject(cz_ag, w_c, a)
    ball_solved = bool(w_c.solved())
    ep_solved = bool(cz_ag.ep_solved)
    ball_h = [int(x[2]) for x in cz_ag.ep_att if int(x[1]) == 1 and int(x[2]) != 0]
    attributed = bool(ball_h)  # the ball-carrying door opening was attributed (the check is not vacuous)
    v1n0 = int(cz_ag.core.v1_n[0])
    cz_ag.end_episode()
    v1_rows_ep = int(cz_ag.core.v1_n[0]) - v1n0
    cn1 = float(cz_ag.bank.C_n[:, :, AN.C_CARRY_UNLOCK].sum())
    v1_1 = float(cz_ag.ana.n_obs[:, AN.B_V1].sum())
    contrast_ok = bool(door_opened and ball_solved and ep_solved and attributed and v1_rows_ep == 0 and cn1 == cn0
                       and v1_1 == v1_0)
    oi = r_open["first_plan_info"]
    passed = bool(no_hrel
                  and r_open["solved"] == 1 and r_open["steps"] == int(w_open.optimal) == 8 and r_open["pickups"] == 0
                  and bool(oi) and oi[0] == 1.0
                  and r_closed["solved"] == 1 and r_closed["steps"] == int(w_closed.optimal) == 12
                  and r_closed["pickups"] == 1
                  and r_closed2["solved"] == 1 and r_closed2["bare_door_toggles"] == 0
                  and pruned and contrast_ok)
    return {"gate": "G-K4-2", "passed": passed, "no_hrel_or_astar": no_hrel,
            "open_bypass": {**r_open, "optimal": int(w_open.optimal)},
            "locked_route": {**r_closed, "optimal": int(w_closed.optimal)},
            "locked_route_repeat": r_closed2, "h0_9": {**r_short, "pruned": pruned},
            "ball_closed_door": {"door_opened": bool(door_opened), "solved": ball_solved,
                                 "agent_ep_solved": ep_solved, "carried_attempt_attributed": attributed,
                                 "v1_rows": v1_rows_ep,
                                 "carry_unlock_trials_added": cn1 - cn0, "b_v1_obs_added": v1_1 - v1_0,
                                 "passed": contrast_ok}}


# ---------------------------------------------------------------------------------------------------- G-K4-3
def _bf_regime(trials_active: list[int], trials_control: list[int], finalize: bool) -> dict[str, Any]:
    cz = CA.Causal()
    tgt = cz.ensure(0, 1, 12345)
    j = cz.add_candidate(tgt, 0, 2, 67890, 6)
    for ya, yc in zip(trials_active, trials_control):
        cz.add_trial(j, True, ya, True)
        cz.add_trial(j, False, yc, True)
    if finalize:
        cz.finalize(j)
    return {"final_state": int(cz.st_meta[j, 4]), "op_set_rows": int(cz.identified(tgt).size)}


def _obj_pairs(sc, pairs: list) -> np.ndarray:
    out = np.zeros((len(pairs), 16), dtype=np.int64)
    for i, (c, s) in enumerate(pairs):
        out[i, 0] = pair_code(sc.k_color, int(sc.colors[c]))
        out[i, 1] = pair_code(sc.k_shape, int(sc.shapes[s]))
    return out


def _prompt_role_reversal(seed: int) -> dict[str, Any]:
    """K.3 test_02a role reversal on one 4-object scene, through the K.4 agent's own prompt learner (backend 0)."""
    sc = WD.make_gschema(np.random.default_rng([seed, 821]), n_dist=0, opaque_frame=False)
    ag = _agent(seed)
    rng = np.random.default_rng([seed, 822])
    for i in range(28):
        tgt = WD.TAUGHT[i % len(WD.TAUGHT)]
        others = [p for p in WD.TAUGHT if p != tgt]
        pick = rng.choice(len(others), size=3, replace=False)
        objs = [tgt] + [others[int(j)] for j in pick]
        cells = [tuple(int(v) for v in c) for c in rng.choice(25, size=4, replace=False)[:, None] // [5, 1] % 5 + 1]
        K3R._teach_prompt(ag, WD.atomic_prompt(sc, tgt), _obj_pairs(sc, objs), K3R._adjacency(cells), 0)
    for i in range(16):
        a, b = (WD.TAUGHT[int(j)] for j in rng.choice(len(WD.TAUGHT), size=2, replace=False))
        cells = WD.mutual_neighbor_layout(np.random.default_rng([seed, 823, i]), 7)
        rev = i % 2 == 1
        toks = WD.relational_prompt(sc, b, a) if rev else WD.relational_prompt(sc, a, b)
        K3R._teach_prompt(ag, toks, _obj_pairs(sc, [a, b, a, b]), K3R._adjacency(cells), 1 if rev else 0)
    ag.set_frozen(True)
    blue_gem, red_box = WD.H1, (0, 0)
    pairs = _obj_pairs(sc, [blue_gem, red_box, blue_gem, red_box])
    adj = K3R._adjacency([(2, 2), (3, 2), (5, 5), (1, 5)])
    i1, s1 = K3R._prompt_choice(ag, WD.relational_prompt(sc, blue_gem, red_box), pairs, adj)
    i2, s2 = K3R._prompt_choice(ag, WD.relational_prompt(sc, red_box, blue_gem), pairs, adj)
    return {"forward_choice": i1, "forward_strict": s1, "reversed_choice": i2, "reversed_strict": s2,
            "passed": bool(i1 == 0 and s1 and i2 == 1 and s2)}


def gate_k4_3(seed: int, r1a_blob: bytes) -> dict[str, Any]:
    """One-surprise coupled override (key_A seals door_2) -> key_B with 0 wrong-key pickups; V2 pre/post-setter
    hypothesis keys separated; the three Beta-Binomial setter regimes; prompt role reversal."""
    sch = WD.stage_schemas(seed)
    ag = _agent(seed)
    ag.import_persistent_state(r1a_blob)
    w = _gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
    _run_ep(ag, w)
    coupled = w.doors[1].state == WD.SEALED
    w2 = _gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
    ag.begin_episode()
    picks: list[int] = []
    while not w2.done():
        a = w2.canon_of_raw(ag.select(w2.observe()))
        if a == WD.G_PICK and w2.item_at(w2.pos + WD.DIRS[w2.ori]) >= 0:
            picks.append(int(w2.item_at(w2.pos + WD.DIRS[w2.ori])))
        w2.step(a)
        ag.observe(w2.observe())
    solved = int(w2.solved())
    ag.end_episode()
    wrong = int(sum(1 for k in picks if k == 0))
    one = np.ones(1, dtype=np.int64)
    k_pre = int(PB.hyp_key(3 * one, 5 * one, 0 * one, 0 * one)[0])
    k_post = int(PB.hyp_key(3 * one, 5 * one, 0 * one, one)[0])
    k_sw2 = int(PB.hyp_key(3 * one, 5 * one, 0 * one, 2 * one)[0])  # a different switch (bit 2) than bit 1
    hm = PB.HypModel(8, 0, AN.F_BETA)
    hm.neg_keys = np.array([k_pre], dtype=np.int64)
    qt = PB.HypTable()
    p_post = PB.p_success(hm, qt, 3, 5, 0, PB.M_SET_V2, 0, 0)
    v2_sep = bool(len({k_pre, k_post, k_sw2}) == 3 and p_post > 0.0)
    ts = _bf_regime([1, 1, 1, 1], [0, 0, 0, 0], False)
    td = _bf_regime([1, 1, 1, 1], [1, 1, 1, 1], False)
    ub = _bf_regime([1, 1], [0, 0], True)
    regimes_ok = bool(ts["final_state"] == CA.IDENTIFIED and ts["op_set_rows"] == 1
                      and td["final_state"] == CA.CONFOUNDED and td["op_set_rows"] == 0
                      and ub["final_state"] == CA.UNRESOLVED and ub["op_set_rows"] == 0)
    rr = _prompt_role_reversal(seed)
    passed = bool(coupled and solved == 1 and wrong == 0 and v2_sep and regimes_ok and rr["passed"])
    return {"gate": "G-K4-3", "passed": passed, "coupled_effect_happened": bool(coupled), "solved": solved,
            "keys_picked": picks, "wrong_key_pickups": wrong, "v2_keys_separated": v2_sep,
            "v2_switch_bits_distinct": bool(k_post != k_sw2),
            "post_setter_p_success": round(float(p_post), 6),
            "regimes": {"true_setter": ts, "timed_decoy": td, "under_budget": ub, "passed": regimes_ok},
            "prompt_role_reversal": rr}


# ---------------------------------------------------------------------------------------------------- G-K4-4
def _detour22(sc, seed: int) -> tuple[WD.GridWorld | None, int]:
    """The first locked two-room layout (key, door, goal: 3 subgoals) whose optimum is 22 steps."""
    for t in range(256):
        w = _two_room_fast(sc, np.random.default_rng([seed, 441, t]), max_steps=64)
        if WD.grid_optimal(w) == 22:
            w.optimal = 22
            return w, t
    return None, -1


def gate_k4_4(seed: int, her_blob: bytes, sc_a) -> dict[str, Any]:
    """Option-BRTDP certifies a 3-subgoal 22-step detour within N_BRTDP <= 32 and beats primitive BRTDP; KW_CAP = 8
    truncation keeps the root interval open; GK_MAX_VAL with all-negative commits keeps L <= U via OPT_WAIT."""
    w, tag = _detour22(sc_a, seed)
    out: dict[str, Any] = {"fixture_tag": tag}
    if w is None:
        return {"gate": "G-K4-4", "passed": False, "error": "no 22-step fixture", **out}
    runs = {}
    for name, kw in (("options", {"n_brtdp": 32}), ("primitive", {"n_brtdp": 32, "use_options": 0})):
        ag = _agent(seed, **kw)
        ag.import_persistent_state(her_blob)
        ww, _ = _detour22(sc_a, seed)
        runs[name] = _run_ep(ag, ww)
    o, pr = runs["options"], runs["primitive"]
    o_cert = bool(o["first_plan_info"]) and o["first_plan_info"][0] == 1.0
    p_cert = bool(pr["first_plan_info"]) and pr["first_plan_info"][0] == 1.0
    beats = bool(o_cert and o["solved"] == 1 and o["steps"] == 22
                 and (not p_cert or pr["steps"] > o["steps"] or pr["solved"] == 0))
    # truncation: KW_CAP = 8 at the same start
    ag_t = _agent(seed, kw_cap=8)
    ag_t.import_persistent_state(her_blob)
    wt, _ = _detour22(sc_a, seed)
    ag_t.begin_episode()
    ag_t.select(wt.observe())
    trunc_open = bool(ag_t.brtdp.n_node > 0 and float(ag_t.brtdp.U[0]) > float(ag_t.brtdp.L[0]) + PB.EPS)
    trunc_l_le_u = bool(ag_t.brtdp.n_node > 0 and float(ag_t.brtdp.L[0]) <= float(ag_t.brtdp.U[0]) + PB.EPS)
    ag_t.end_episode()
    # GK_MAX_VAL: every commit returns -1, waiting to the timeout returns 0
    choice, L, U, _, _ = PB.plan_value(10, 0.0, np.array([2, 3, 5]), np.array([-1.0, -1.0, -1.0]),
                                       np.array([-1.0, -1.0, -1.0]), True)
    lo, hi = PB.value_leaf_bounds(10, 0.0, np.array([-1.0]), np.array([-1.0]), -1.0, True)
    val_ok = bool(choice == -1 and L == 0.0 and U == 0.0 and lo <= hi and lo == 0.0)
    passed = bool(beats and trunc_open and trunc_l_le_u and val_ok)
    return {"gate": "G-K4-4", "passed": passed, **out, "options": o, "primitive": pr, "options_certified": o_cert,
            "primitive_certified": p_cert, "beats_primitive": beats, "kw8_root_open": trunc_open,
            "kw8_L_le_U": trunc_l_le_u,
            "max_val_negative_commits": {"choice": choice, "L": L, "U": U, "leaf_lo": lo, "leaf_hi": hi,
                                         "passed": val_ok}}


# ---------------------------------------------------------------------------------------------------- G-K4-5
def _clutter_obs(base_obs, clut_attr_v: np.ndarray, clut_pos: np.ndarray, attr_k: int):
    def f() -> WD.Obs:
        o = base_obs()
        n0 = o.ids.shape[0]
        ids = np.concatenate([o.ids, np.arange(90000, 90032, dtype=np.int64)])
        disc = np.stack([np.arange(n0, n0 + 32, dtype=np.int64), np.full(32, attr_k, dtype=np.int64),
                         clut_attr_v.astype(np.int64)], axis=1)
        cont = np.zeros((32, o.cont.shape[1]), dtype=np.float64)
        cont[:, 0] = np.arange(n0, n0 + 32, dtype=np.float64)
        cont[:, 1] = 1.0
        cont[:, 2:4] = clut_pos.astype(np.float64)
        return WD.Obs(ids, o.focal, np.concatenate([o.disc, disc], axis=0), np.concatenate([o.cont, cont], axis=0),
                      o.dims, o.edges, o.acts, o.goals, o.prompt, o.flags, o.reward)
    return f


def gate_k4_5(seed: int, her_blob: bytes, sc_a) -> dict[str, Any]:
    """32-clutter invariance (identical root option counts and solves), continuous R^2 at coord_scale 1/3,
    S2 calibration with 2 distractors (each trial solved with <= 6 generator probes and <= 8 probes), and N2 ladders
    M_2 in {7, 13, 16}: Episode 1 solved with 0 ungrounded value overrides, Episode 2 solved with step counts
    identical across opposite action-ID orders from the same start rank."""
    ag_c = _agent(seed)
    ag_c.import_persistent_state(her_blob)
    r_clean = _run_ep(ag_c, _two_room_fast(sc_a, np.random.default_rng([seed, 504]), max_steps=64))
    ag_k = _agent(seed)
    ag_k.import_persistent_state(her_blob)
    w_k = _two_room_fast(sc_a, np.random.default_rng([seed, 504]), max_steps=64)
    rng_c = np.random.default_rng([seed, 505])
    f0 = w_k.pos.copy()
    near = [[int(np.clip(f0[0] + dx, 1, 3)), int(np.clip(f0[1] + dy, 1, 7))]
            for dx in (-1, 0, 1, 2) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)][:12]
    pos = np.concatenate([np.asarray(near, dtype=np.int64), rng_c.integers(10, 24, size=(32 - len(near), 2))], axis=0)
    attr_k = int(rng_c.integers(50000, 60000))
    attr_v = np.repeat(np.arange(1000, 1016, dtype=np.int64), 2)
    r_clut = _run_ep(ag_k, w_k, _clutter_obs(w_k.observe, attr_v, pos, attr_k))
    clutter_ok = bool(r_clean["solved"] == 1 and r_clut["solved"] == 1
                      and r_clean["first_root_options"] == r_clut["first_root_options"] >= 1
                      and r_clean["steps"] == r_clut["steps"])
    # continuous R^2 (approximate spatial abstraction): coord_scale = 1/3
    c_scale = 1.0 / 3.0
    sc_cont = WD.make_gschema(np.random.default_rng([seed, 506]), n_dist=0, opaque_frame=False)
    ag_r = _agent(seed)
    sch2 = K2W.stage_schemas(seed)
    for ep in range(10):
        _run_ep(ag_r, KDG._ContinuousSpatialS1(WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 505, ep]),
                                                                    sch2["S1"], ep % 2 == 1, 2.5)), coord_scale=c_scale))
        if int(ag_r.kin.c_n[0]) >= 1:
            break
    for ci, kpos in enumerate(((1, 3), (2, 1))):
        w_t = KDG._ContinuousR2UnlockWorld(sc_cont, np.random.default_rng([seed, 508, ci]), max_steps=64,
                                           coord_scale=c_scale, key_pos=kpos)
        K3R._her_trajectory(ag_r, w_t, np.random.default_rng([seed, 509, ci]), True, 64)
    r_cont = _run_ep(ag_r, KDG._ContinuousR2UnlockWorld(sc_cont, np.random.default_rng([seed, 507]), max_steps=64,
                                                        coord_scale=c_scale, key_pos=(1, 1)))
    # S2 calibration: D4 plane, A = 8 (2 distractors), opaque frame, after S1 teaching
    ag_s = _agent(seed)
    _teach_s1(ag_s, seed, 501)
    s2 = []
    for trial in range(3):
        sch_s2 = K2W.make_schema(np.random.default_rng([seed, 502, trial]), n_act=8, opaque_frame=True, distractors=True)
        r = _run_ep(ag_s, WD.Spatial(K2W.gen_s2(np.random.default_rng([seed, 503, trial]), sch_s2, 4.0)))
        s2.append({"solved": r["solved"], "probes": r["probes"], "gen_probes": r["gen_probes"], "steps": r["steps"]})
    # user-approved criteria (online worst-case bound): each (independent, 8-button) trial solved with <= 6
    # generator probes and <= 8 probes
    s2_ok = all(t["solved"] == 1 and t["gen_probes"] <= 6 and t["probes"] <= 8 for t in s2)
    # N2 ladders: one N1a teaching (M_1 = 10), then each held-out M_2 under both action-ID orders
    ladders = {}
    lad_ok = True
    for M2 in (7, 13, 16):
        res = []
        for inc_first in (True, False):
            ag_l = _agent(seed)
            sc_l = K3R._ordered_ladder_schema(seed, 10, 10, 0, True)
            for ep in range(WD.STAGE_EPISODES["N1a"]):
                rng = np.random.default_rng([seed, 812, 0, ep])
                _run_ep(ag_l, WD.Ladder(sc_l, rng, start=int(rng.integers(0, 4)), goal_kind=WD.GK_MAX_VAL, target=-1,
                                        budget=20, decreasing=False))
            lsc = K3R._ordered_ladder_schema(seed, 100 + M2, M2, 2, inc_first)
            start = int(np.random.default_rng([seed, 813, M2]).integers(1, M2 - 2))  # one start rank per M_2
            eps_l = []
            for e_i in range(2):  # Episode 1 (calibration) and Episode 2 (comparison), same start rank
                w_l = WD.Ladder(lsc, np.random.default_rng([seed, 813, M2, e_i]), start=start, goal_kind=WD.GK_MAX_VAL,
                                target=-1, budget=lsc.n_act + M2 + 6, decreasing=False)
                r = _run_ep(ag_l, w_l)
                eps_l.append({"solved": r["solved"], "steps": r["steps"], "value_ovr_ungrounded": r["value_ovr_ungrounded"]})
            res.append({"inc_first": inc_first, "start": start, "ep1": eps_l[0], "ep2": eps_l[1]})
        # user-approved Episode-1 pigeonhole fix: Episode 1 solved with 0 ungrounded value overrides under both
        # orders; Episode 2 step counts identical across the two action-ID orders
        same = (all(x["ep1"]["solved"] == 1 and x["ep1"]["value_ovr_ungrounded"] == 0 and x["ep2"]["solved"] == 1
                    for x in res)
                and res[0]["ep2"]["steps"] == res[1]["ep2"]["steps"])
        ladders[str(M2)] = {"runs": res, "identical": bool(same)}
        lad_ok = lad_ok and bool(same)
    passed = bool(clutter_ok and r_cont["solved"] == 1 and s2_ok and lad_ok)
    return {"gate": "G-K4-5", "passed": passed, "clean_room": r_clean, "clutter_32_room": r_clut,
            "clutter_invariant": clutter_ok, "continuous_r2": {**r_cont, "coord_scale": c_scale,
                                                               "note": "approximate spatial abstraction"},
            "s2_calibration": {"trials": s2, "passed": s2_ok}, "n2_ladders": {**ladders, "passed": lad_ok}}


# ---------------------------------------------------------------------------------------------------- G-K4-6
def _anti_shortcut_audit() -> dict[str, Any]:
    """No h_rel / A* / sweep definitions in the core and no constant-label (synthetic) V1 training rows."""
    banned = {"h_rel", "h_base", "astar", "Sweep", "Search", "h_ix"}
    found, synth = [], []
    for f in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in banned:
                found.append(f"{f.name}:{node.lineno}:{node.name}")
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_v1"
                    and len(node.args) >= 3 and isinstance(node.args[2], ast.Constant)):
                synth.append(f"{f.name}:{node.lineno}")
    return {"banned_definitions": found, "constant_label_v1_rows": synth, "passed": not found and not synth}


def _frozen_locks() -> dict[str, Any]:
    hist = K3R.verify_freeze(enforce_k3_lock=True)
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src/phase_kdyna_core"], cwd=REPO_ROOT)
    return {"historical_and_k3_locked": True, "phase_k3_core_sha256": hist["phase_k3_core_freeze"]["core_sha256"],
            "kdyna_core_unchanged_vs_head": bool(r.returncode == 0), "passed": bool(r.returncode == 0)}


def gate_k4_6(seed: int, r1a_blob: bytes) -> dict[str, Any]:
    """Language independence, anti-shortcut audit, PI07 < 5.00 MiB exact round-trip, frozen locks, frozen-stage
    isolation and bit-identical R3a episode-6 resume."""
    audit = PJR.verify_language_independence(CORE_DIR)
    anti = _anti_shortcut_audit()
    locks = _frozen_locks()
    sch = WD.stage_schemas(seed)
    ag = _agent(seed)
    ag.import_persistent_state(r1a_blob)
    for ep in range(6):
        _run_ep(ag, _episode_world_fast(seed, "R3a", ep, sch))
    blob = ag.export_persistent_state()
    sha = ag.persistent_state_sha256()
    ag_rt = _agent(seed + 99)
    ag_rt.import_persistent_state(blob)
    rt_exact = ag_rt.persistent_state_sha256() == sha
    ag_fr = _agent(seed + 100)
    ag_fr.import_persistent_state(blob)
    ag_fr.set_frozen(True)
    before = (ag_fr.learned_state_sha256(), K3R._learned_state_hashes(ag_fr))
    _run_ep(ag_fr, WD.episode_world(seed, "R2b", 0, sch))
    _run_ep(ag_fr, _episode_world_fast(seed, "R4_R1a", 0, sch))
    frozen_ok = before == (ag_fr.learned_state_sha256(), K3R._learned_state_hashes(ag_fr))
    ro, rr = [], []
    for ep in (6, 7):
        ro.append(_run_ep(ag, _episode_world_fast(seed, "R3a", ep, sch)))
        rr.append(_run_ep(ag_rt, _episode_world_fast(seed, "R3a", ep, sch)))
    theta = [np.asarray(x, dtype=np.float64) for x in ag.core.arrays()]
    theta_rt = [np.asarray(x, dtype=np.float64) for x in ag_rt.core.arrays()]
    dmax = max((float(np.max(np.abs(a - b))) if a.size else 0.0) for a, b in zip(theta, theta_rt))
    same_bytes = ag.export_persistent_state() == ag_rt.export_persistent_state()
    passed = bool(audit["passed"] and anti["passed"] and locks["passed"] and len(blob) < API.PERSISTENT_BUDGET_BYTES
                  and rt_exact and frozen_ok and ro == rr and dmax == 0.0 and same_bytes)
    return {"gate": "G-K4-6", "passed": passed, "audit_violations": int(audit["n_violations"]),
            "anti_shortcut": anti, "frozen_locks": locks, "pi07_bytes": len(blob), "pi07_roundtrip_exact": rt_exact,
            "frozen_isolation_unchanged": bool(frozen_ok), "resume_outcomes_equal": bool(ro == rr),
            "resume_max_abs_dtheta": dmax, "resume_pi07_equal": bool(same_bytes)}


# ---------------------------------------------------------------------------------------------------- driver
def run_all_gates(seed: int = GATE_SEED) -> dict[str, Any]:
    if seed != GATE_SEED:
        raise ValueError("the K.4 startup gates run on seed 791 only")
    t0 = time.perf_counter()
    ag_s1 = _agent(seed)
    _teach_s1(ag_s1, seed)
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = _two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    sch = WD.stage_schemas(seed)
    ag_r1a = _agent(seed)
    ag_r1a.import_persistent_state(s1_blob)
    for ep in (0, 1, 2, 4):
        _run_ep(ag_r1a, _episode_world_fast(seed, "R1a", ep, sch))
    r1a_blob = ag_r1a.export_persistent_state()
    gates: dict[str, Any] = {}
    wall: dict[str, float] = {"fixtures": round(time.perf_counter() - t0, 3)}
    for name, fn, args in (("G-K4-1", gate_k4_1, (her_blob, sc_a)), ("G-K4-2", gate_k4_2, (her_blob, sc_a)),
                           ("G-K4-3", gate_k4_3, (r1a_blob,)), ("G-K4-4", gate_k4_4, (her_blob, sc_a)),
                           ("G-K4-5", gate_k4_5, (her_blob, sc_a)), ("G-K4-6", gate_k4_6, (r1a_blob,))):
        g0 = time.perf_counter()
        try:
            gates[name] = fn(seed, *args)
        except Exception as exc:  # a crashing gate is a failing gate; the error is reported verbatim
            gates[name] = {"gate": name, "passed": False, "error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc(limit=-6)}
        wall[name] = round(time.perf_counter() - g0, 3)
    return {"seed": seed, "passed": all(g["passed"] for g in gates.values()), "gates": gates,
            "_runtime": {"gate_wall_s": wall, "total_wall_s": round(time.perf_counter() - t0, 3)}}
