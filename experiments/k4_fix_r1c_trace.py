"""Trace the synthetic R1c control-trial fixture of tests/test_phase_k4_dev.py::TestPhaseK4R3aR1cFixes (seed 12345,
no development or reserved seeds): per step the executed action, carry, controller kind, trial state and the
target's ix_need bits. Used for docs/phase-k4-r3a-r1c-fix.md.

  .venv/bin/python -m experiments.k4_cost_ledger --label fix-r1c-trace -- \
      .venv/bin/python -m experiments.k4_fix_r1c_trace
"""

from __future__ import annotations

import numpy as np

from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from src.phase_k4_core import Config, PhaseK4Agent
from src.phase_k4_core import api as API

SEED = 12345
ROLES = [*WD.R1C_ITEMS, *WD.R1C_SWITCHES, "vessel"]
CT = {getattr(API, n): n for n in dir(API) if n.startswith("CT_") and isinstance(getattr(API, n), int)}


def main() -> None:
    sc = WD.make_rschema(np.random.default_rng([SEED, 97]), ROLES, 3, 9)
    ag = PhaseK4Agent(Config(seed=SEED))
    w = WD.RelWorld(sc, np.random.default_rng([SEED, 98]), WD.R1C_ITEMS, WD.R1C_SWITCHES, True, False, False, 0, 24)
    ag.begin_episode()
    prefix = ["next"] * 3 + ["prev"] * 3 + ["noop"]  # kinematics (and a known wait action) first
    for a in prefix + [("take", "reagent"), "process", ("act", "sw_inert"), ("act", "sw_true"), "process"]:
        K3R.inject(ag, w, w.actions.index(a))
    raw = ag.pre[3].raw_acts
    ag.end_episode()
    idx = {n: int(np.flatnonzero(raw == int(sc.act_ids[w.actions.index(n)]))[0])
           for n in (("act", "sw_true"), ("act", "sw_inert"), "process")}
    cz = ag.cz
    rows = cz.st_meta[: int(cz.st_n[0])]
    jt = int(np.flatnonzero(rows[:, 2] == idx[("act", "sw_true")])[0])
    ji = int(np.flatnonzero(rows[:, 2] == idx[("act", "sw_inert")])[0])
    cz.st_cnt[jt] = (3, 3, 0, 3)
    cz.update_state(jt, True)
    cz.st_cnt[ji] = (3, 3, 0, 0)
    print("t_ref", cz.t_ref(ji), "states", rows[:, 4].tolist())
    w = WD.RelWorld(sc, np.random.default_rng([SEED, 99]), WD.R1C_ITEMS, WD.R1C_SWITCHES, True, False, False, 0, 18)
    ag.begin_episode()
    while not w.done():
        a = w.canon_of_raw(ag.select(w.observe()))
        ctx = ag.ctx
        need = int(ctx.ix_need[idx["process"]].max()) if ctx is not None else -1
        print(f"t={w.steps:2d} {str(w.actions[a]):22s} carry={w.carry or '-':8s} ctl={CT.get(ag.ctl, ag.ctl):12s} "
              f"mode={ag.trial_mode} done={int(ag.trial_done)} need(process)={need} "
              f"forbid={np.flatnonzero(ag._forbid).tolist()} pairs={np.argwhere(ag._forbid_pair).tolist() if hasattr(ag, '_forbid_pair') else '-'} "
              f"goal={ctx.goal_kind if ctx is not None else -9} ev=({ctx.ev_a},{ctx.ev_k}) q={ag.ep_qmode.tolist()} "
              f"cons={ag._k4_cons.tolist()}")
        w.step(a)
        ag.observe(w.observe())
    print("solved", w.solved(), "steps", w.steps, "counts", cz.st_cnt[ji].tolist())
    ag.end_episode()


if __name__ == "__main__":
    main()
