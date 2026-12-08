"""Record presentation replays of the G-K4-2 and G-K4-3 startup-gate fixtures on gate seed 791.

The fixture preparation and episode order mirror experiments/phase_k4_gates.py exactly, so the agent's state at
every recorded episode equals the gate's. The script only adds read-only world telemetry (positions, door states,
carried item, translated action names) and checks the recorded outcomes against the gate's pass conditions.
Work is linear in the recorded episode lengths plus the underlying agent computation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_k4_gates as G
from outreach.tools.k4_analogy_demo import ACTION_NAMES

OUT = Path(__file__).resolve().parents[2] / "outreach" / "site" / "phase-k4" / "gate-replays.json"
DOOR_STATES = ("locked", "closed", "open", "sealed")


def record(agent, world) -> dict:
    """One episode through the normal perimeter, with world-side frames for display."""
    def frame(action=None, raw=None, changed=False):
        return dict(pos=world.pos.tolist(), heading=int(world.ori), carry=int(world.carry),
                    items=[None if it.pos is None else list(it.pos) for it in world.items],
                    doors=[DOOR_STATES[d.state] for d in world.doors], action=action, raw=raw, changed=bool(changed))

    agent.begin_episode()
    frames = [frame()]
    while not world.done():
        raw = int(agent.select(world.observe()))
        action = world.canon_of_raw(raw)
        before = (world.carry, tuple(d.state for d in world.doors), tuple(map(tuple, (it.pos or (-1, -1) for it in world.items))))
        world.step(action)
        agent.observe(world.observe())
        after = (world.carry, tuple(d.state for d in world.doors), tuple(map(tuple, (it.pos or (-1, -1) for it in world.items))))
        name = ACTION_NAMES[action] if 0 <= action < len(ACTION_NAMES) else "Try unfamiliar control"
        frames.append(frame(name, raw, before != after))
    out = dict(walls=world.lay.walls.astype(int).tolist(), goal=list(world.lay.goal),
               doorCells=[list(d.pos) for d in world.doors], itemKinds=[it.kind for it in world.items],
               itemColors=[int(it.color) for it in world.items], budget=int(world.max_steps),
               optimal=int(getattr(world, "optimal", 0) or 0), solved=bool(world.solved()),
               steps=int(world.steps), pickups=int(world.pickups), frames=frames)
    agent.end_episode()
    return out


def fixtures(seed: int):
    """The same fixture blobs run_all_gates builds before the gates."""
    ag_s1 = G._agent(seed)
    G._teach_s1(ag_s1, seed)
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    sch = WD.stage_schemas(seed)
    ag_r1a = G._agent(seed)
    ag_r1a.import_persistent_state(s1_blob)
    for ep in (0, 1, 2, 4):
        G._run_ep(ag_r1a, G._episode_world_fast(seed, "R1a", ep, sch))
    return sc_a, her_blob, ag_r1a.export_persistent_state(), sch


def main():
    seed = G.GATE_SEED
    sc_a, her_blob, r1a_blob, sch = fixtures(seed)

    # G-K4-2: warm-up room, open bypass, locked route, locked repeat, then the 9-step budget
    ag = G._agent(seed)
    ag.import_persistent_state(her_blob)
    G._run_ep(ag, G._two_room_fast(sc_a, np.random.default_rng([seed, 104]), max_steps=48))
    bypass_open = record(ag, K3R._bypass_world(sc_a, True, np.random.default_rng([seed, 841, 1])))
    bypass_locked = record(ag, K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0])))
    G._run_ep(ag, K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0])))
    short = K3R._bypass_world(sc_a, False, np.random.default_rng([seed, 841, 0]))
    short.max_steps = 9
    bypass_short = record(ag, short)
    assert bypass_open["solved"] and bypass_open["steps"] == 8 and bypass_open["pickups"] == 0
    assert bypass_locked["solved"] and bypass_locked["steps"] == 12 and bypass_locked["pickups"] == 1
    assert not bypass_short["solved"]

    # G-K4-3: the coupled door, first meeting and second attempt on the same layout
    ag = G._agent(seed)
    ag.import_persistent_state(r1a_blob)
    first = record(ag, G._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"]))
    second = record(ag, G._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"]))
    assert "sealed" in first["frames"][-1]["doors"]
    assert second["solved"] and not any(f["carry"] == 0 for f in second["frames"])

    reversal = G._prompt_role_reversal(seed)
    assert reversal["passed"]

    OUT.write_text(json.dumps(dict(seed=seed, bypassOpen=bypass_open, bypassLocked=bypass_locked,
                                   bypassShort=bypass_short, coupledFirst=first, coupledSecond=second,
                                   roleReversal=reversal), separators=(",", ":")) + "\n")
    for name, ep in (("open", bypass_open), ("locked", bypass_locked), ("short", bypass_short),
                     ("coupled 1", first), ("coupled 2", second)):
        print(name, "solved", ep["solved"], "steps", ep["steps"], "pickups", ep["pickups"],
              "doors", ep["frames"][-1]["doors"])
    print("role reversal", reversal)


if __name__ == "__main__":
    main()
