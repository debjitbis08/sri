"""Development diagnostic for tests/test_phase_k4_dev.py::test_end_causal_with_carried_attempts: prints the buffered
attempt rows, their contexts and the contrast verdicts before end_episode. Synthetic RNG seed only."""

from __future__ import annotations

import numpy as np

from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from src.phase_k4_core import Config, PhaseK4Agent
from tests.test_phase_k4_dev import SYNTH_SEED, _locked_key_room, _script


def main() -> None:
    import sys
    sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
    if "--kdyna" in sys.argv:  # the closed K-Dyna agent in Dyna-2 mode (read-only comparison)
        from src.phase_kdyna_core import Config as KDConfig, PhaseKDynaAgent
        ag = PhaseKDynaAgent(KDConfig(seed=SYNTH_SEED, planner_mode=1, sweep=0))
    elif "--k3" in sys.argv:  # the frozen K.3 agent on the same script (read-only comparison)
        from src.phase_k3_core import Config as K3Config, PhaseK3Agent
        ag = PhaseK3Agent(K3Config(seed=SYNTH_SEED))
        ag.ix_tri = getattr(ag, "ix_tri", np.zeros((0, 3)))
    else:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
    if "--twice" in sys.argv:  # one earlier scripted episode on the same layout
        w0 = _locked_key_room(sc)
        ag.begin_episode()
        _script(ag, w0, (K3R._face_path(w0, w0.doors[0].pos) or []) + [WD.G_TOG])
        _script(ag, w0, (K3R._face_path(w0, w0.items[0].pos) or []) + [WD.G_PICK])
        _script(ag, w0, (K3R._face_path(w0, w0.doors[0].pos) or []) + [WD.G_TOG])
        _script(ag, w0, (K3R._face_path(w0, w0.lay.goal) or []) + [WD.G_FWD])
        ag.end_episode()
    w = _locked_key_room(sc)
    ag.begin_episode()
    if "--bump" in sys.argv:  # walk into the locked door first so its blocking role is known
        _script(ag, w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_FWD])
    _script(ag, w, (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK, WD.G_DROP])
    for tag, cell, act in (("toggle-empty", w.doors[0].pos, WD.G_TOG), ("pick", w.items[0].pos, WD.G_PICK),
                           ("toggle-key", w.doors[0].pos, WD.G_TOG)):
        n0 = len(ag.ep_att)
        _script(ag, w, (K3R._face_path(w, cell) or []) + [act])
        print(tag, "door", w.doors[0].state, "carry", int(w.carry), "new ep_att", ag.ep_att[n0:] and
              [(x[0], x[1], x[2], x[6]) for x in ag.ep_att[n0:]], "last_exec", getattr(ag, "_last_exec", None),
              "traj tail (sal, dcarry, carry_pre, adj_pre)", ag.traj[max(ag.traj_n - 2, 0):ag.traj_n, [0, 1, 2, 6]].tolist())
    _script(ag, w, (K3R._face_path(w, w.lay.goal) or []) + [WD.G_FWD])
    print("solved", w.solved(), "scope", ag.scope)
    for i in sorted({int(x[0]) for x in ag.ep_att}):
        print("ctx", i, "meta", ag.cz.cx_meta[i].tolist())
    print("pre-end: contrast(1)", ag._carry_contrast(1), "persist_ok", ag._persist_ok(ag.scope), "scope", ag.scope,
          "ep_att", [(x[0], x[1], x[2]) for x in ag.ep_att], "ep_att_tr", ag.ep_att_tr, "traj_n", ag.traj_n,
          "solved flag", ag.ep_solved)
    v1_0 = int(ag.core.v1_n[0])
    ag.end_episode()
    print("v1 replay rows added", int(ag.core.v1_n[0]) - v1_0, "rows ctx1", ag.cz.rows(1)[:, :3].tolist())


if __name__ == "__main__":
    main()
