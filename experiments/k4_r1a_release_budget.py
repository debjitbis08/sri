"""Budget test of the release-probe filter on a deterministic key/door fixture (gate seed 791 only; no core edits).
See docs/phase-k4-r1a-regression-diagnosis.md.

Fixture: the gate-seed R1a episode 1 world that experiments/phase_k4_gates builds for G-K4-3 (key, locked door, goal),
entered from the same agent state in both versions (S1 teaching, then R1a episode 0, whose trace is identical
pre / post fix). Its native budget is kept, then the same world is rerun with the step budget cut to each value in
BUDGETS (the agent sees the cut budget through its goal row, as with any world). Everything goes through the normal
entry point (begin_episode / select / observe / end_episode).

  K4_ROOT=<58cb675 or a2e7267 checkout> python experiments/k4_r1a_release_budget.py <out.json>
  (optional K4_REVERT / K4_PRE_ROOT as in experiments/k4_r1a_gate_trace.py)
"""

from __future__ import annotations

import json
import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])

import numpy as np  # noqa: E402

BUDGETS = (18, 19, 20, 22, 24, 25, 26, 28, 30)


def _run(ag, w, WD) -> dict:
    ag.begin_episode()
    picks, toggles_with_key = [], []
    while not w.done():
        a = int(w.canon_of_raw(ag.select(w.observe())))
        front = w.pos + WD.DIRS[w.ori]
        if a == WD.G_PICK and int(w.carry) < 0 and w.item_at(front) >= 0:
            picks.append(int(w.steps))
        if a == WD.G_TOG and int(w.carry) >= 0 and w.door_at(front) >= 0:
            toggles_with_key.append(int(w.steps))
        w.step(a)
        ag.observe(w.observe())
    out = {"solved": int(w.solved()), "steps": int(w.steps), "budget": int(w.max_steps), "pick_steps": picks,
           "toggle_with_key_steps": toggles_with_key}
    ag.end_episode()
    return out


def main() -> None:
    sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
    if os.environ.get("K4_REVERT"):
        import k4_r1a_gate_trace as TR
        TR._revert(os.environ["K4_REVERT"])
    from experiments import phase_k3_worlds as WD
    from experiments import phase_k4_gates as G
    import src.phase_k4_core.api as API
    seed = G.GATE_SEED
    sch = WD.stage_schemas(seed)
    ag = G._agent(seed)
    G._teach_s1(ag, seed)
    G._run_ep(ag, G._episode_world_fast(seed, "R1a", 0, sch))
    blob = ag.export_persistent_state()
    res = {"api_file": API.__file__, "revert": os.environ.get("K4_REVERT", ""), "runs": {}}
    w0 = G._episode_world_fast(seed, "R1a", 1, sch)
    res["native_budget"] = int(w0.max_steps)
    res["optimal"] = int(WD.grid_optimal(G._episode_world_fast(seed, "R1a", 1, sch)))
    for b in (int(w0.max_steps),) + BUDGETS:
        a2 = G._agent(seed)
        a2.import_persistent_state(blob)
        w = G._episode_world_fast(seed, "R1a", 1, sch)
        w.max_steps = b
        res["runs"][str(b)] = _run(a2, w, WD)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(res["api_file"], res["revert"], "native", res["native_budget"], "opt", res["optimal"],
          {b: (r["solved"], r["steps"], len(r["pick_steps"])) for b, r in res["runs"].items()})


if __name__ == "__main__":
    main()
