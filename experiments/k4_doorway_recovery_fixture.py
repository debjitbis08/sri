"""Agent-level doorway-recovery fixture for the layout-keyed tried list (synthetic world; gate seed 791 agent).
See docs/phase-k4-layout-keyed-tried.md.

World: the two-room locked-door fixture of tests/test_phase_k4_dev.py (_locked_key_room). A scripted prefix, fed
through the agent's normal select / observe path, picks up the key, opens the door with it and drops the key into
the open doorway, blocking the only passage. The agent then acts on its own from that state with the remaining
budget. The agent is the gate-seed (791) agent after S1 teaching and R1a episode 0, as in the other R1a fixtures;
the fixture world uses that R1a grid schema. Reports: solved, steps, whether and when it picked the key up again, and
the controllers used.

  K4_ROOT=<checkout> [K4_NODROP=1] python experiments/k4_doorway_recovery_fixture.py [budget] [out.json]
  K4_NODROP=1 is the control: the prefix stops after opening the door, the key still carried.
"""

from __future__ import annotations

import json
import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])

import numpy as np  # noqa: E402

SYNTH_SEED = 12345


def _world(WD, sc, budget: int):
    lay = WD._room(9)
    lay.walls[1:8, 4] = True
    lay.walls[4, 4] = False
    lay.doors = [WD.Door((4, 4), WD.LOCKED)]
    lay.items = [WD.Item("key", 0, (2, 2))]
    lay.goal = (6, 4)
    w = WD.GridWorld(lay, sc, (1, 4), 0, np.random.default_rng([SYNTH_SEED, 3]), 1)
    w.optimal = WD.grid_optimal(w)
    w.max_steps = budget
    return w


def main() -> None:
    from experiments import phase_k3_contract as K3R
    from experiments import phase_k3_worlds as WD
    import src.phase_k4_core.api as API
    from src.phase_k4_core import planner as PLK
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    from experiments import phase_k4_gates as G
    seed = G.GATE_SEED
    sch = WD.stage_schemas(seed)
    ag = G._agent(seed)
    G._teach_s1(ag, seed)
    w0 = G._episode_world_fast(seed, "R1a", 0, sch)
    G._run_ep(ag, w0)
    sc = w0.sc  # the R1a grid schema the agent has acted in (raw action ids, appearance)

    def run(w, acts):
        for a in acts:
            if not w.done():
                K3R.inject(ag, w, a)

    w = _world(WD, sc, budget)
    ag.begin_episode()
    run(w, (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK])
    run(w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG])
    door_open = int(w.doors[0].state) == WD.OPEN
    if os.environ.get("K4_NODROP") != "1":  # control: keep carrying the key through the open door
        run(w, [WD.G_DROP])
    key_in_doorway = w.items[0].pos == (4, 4)
    prefix = int(w.steps)
    trace = []
    while not w.done():
        raw = ag.select(w.observe())
        pc = ag._memo[1]
        fk = np.flatnonzero((pc.pkey == int(PLK.pack_pos((np.array(w.pos) + WD.DIRS[w.ori])[None, :], pc.d)[0]))
                            & (np.arange(pc.n) != pc.f))
        cell = [int(ag.ent_proto[e]) for e in fk.tolist()]
        if os.environ.get("K4_DIAG") == "1" and not trace:
            from src.phase_k4_core import planner as PL
            nd, ctx = ag._nd_cur, ag.ctx
            ne = int(ctx.ne)
            front = np.zeros((1, nd[0].shape[1]), dtype=np.int64)
            front[0, :2] = np.array(w.pos) + WD.DIRS[w.ori]
            hit = [j for j in range(ne) if np.all(nd[4][0, j, :2] == front[0, :2])]
            j0, h0 = PL.act_at(nd[4], front, ne, ctx.d)
            print(json.dumps({"front": front[0, :2].tolist(), "entities_on_front_cell": [
                {"slot": j, "proto": int(nd[3][0, j]), "kfp_beyond_empty": ctx.kfp[int(nd[3][0, j]), 1].tolist(),
                 "kfp_beyond_blocked": ctx.kfp[int(nd[3][0, j]), 0].tolist()} for j in hit],
                "act_at_slot": int(j0[0]), "act_at_hit": bool(h0[0])}))
        canon = int(w.canon_of_raw(raw))
        trace.append((int(w.steps), canon, int(ag.ctl), int(w.carry), [int(x) for x in w.pos], int(w.ori)))
        w.step(canon)
        ag.observe(w.observe())
        if os.environ.get("K4_DIAG") == "1" and len(trace) <= 2:
            print(json.dumps({"after_step": int(w.steps) - 1, "moved": trace[-1][4] != [int(x) for x in w.pos],
                              "protos_on_front_cell_in_perception_order": cell,
                              "ep_eff (b=0, b=1; -1 none)": {k: ag.ep_eff[k].tolist() for k in cell},
                              "kfp (known, push) per b": {k: ag._kfp[k].tolist() for k in cell}}))
    ag.end_episode()
    repick = [x[0] for x in trace if x[1] == WD.G_PICK]
    out = {"api_file": API.__file__, "budget": budget, "prefix_steps": prefix, "door_open": door_open,
           "key_in_doorway": bool(key_in_doorway), "solved": bool(w.solved()), "steps": int(w.steps),
           "pickups_after_prefix": int(w.pickups) - 1, "pick_steps": repick,
           "controllers": sorted({x[2] for x in trace}), "trace": trace}
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}))
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
