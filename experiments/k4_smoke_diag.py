"""Development diagnostic: the synthetic open-room perimeter smoke of tests/test_phase_k4_dev.py, printing solve,
steps and controller counts per episode. Synthetic RNG seed only (no curriculum seed)."""

from __future__ import annotations

import numpy as np

from experiments import phase_k3_worlds as WD
from experiments import phase_k4_step_a as STEPA
from src.phase_k4_core import Config, PhaseK4Agent
from tests.test_phase_k4_dev import SYNTH_SEED, _open_room


def main() -> None:
    sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 2]), n_dist=0, opaque_frame=False)
    ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
    for ep in range(3):
        w = _open_room(sc)
        ag.begin_episode()
        while not w.done():
            w.step(w.canon_of_raw(ag.select(w.observe())))
            ag.observe(w.observe())
        ctl = {n: int(c) for n, c in zip(STEPA.CT_NAMES, ag.ep_ctl.tolist()) if c}
        print(f"ep {ep}: solved={int(w.solved())} steps={int(w.steps)} optimal={WD.grid_optimal(_open_room(sc))} "
              f"ctl={ctl} plan_info={ag.plan_info.round(3).tolist()} ep_plan={ag.ep_plan.tolist()}")
        ag.end_episode()


if __name__ == "__main__":
    main()
