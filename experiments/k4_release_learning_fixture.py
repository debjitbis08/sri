"""Regression fixture for the release-filter decision and its learning update (gate seed 791 only; no core edits).
See docs/phase-k4-804-paired-diagnosis.md.

Fixture: the gate-seed R1a episode 1 key/door world (experiments/k4_r1a_release_budget.py), entered from the same
state (S1 teaching, then R1a episode 0) under the checkout named by K4_ROOT (a2e7267 or the release-filter repair; the
two differ only in the filter). Through the normal entry point it records:
  - the first decision where the agent carries an item, faces an entity and the context types some action as the
    carried prototype's release: release-typed actions, actions with an observed release, the eligible probes, the
    chosen action and controller;
  - the causal rows the episode adds (the learning update): per (action, partner hash) context, new (carried hash,
    outcome) rows;
  - the outcome (solved, steps, pickups).

  K4_ROOT=<checkout> python experiments/k4_release_learning_fixture.py <out.json>
"""

from __future__ import annotations

import json
import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402,F401


def main() -> None:
    import k4_804_paired as PR
    from experiments import phase_k3_worlds as WD
    from experiments import phase_k4_gates as G
    from experiments import phase_k4_step_a as S
    from src.phase_k4_core import causal as CA
    import src.phase_k4_core.api as API
    seed = G.GATE_SEED
    sch = WD.stage_schemas(seed)
    ag = G._agent(seed)
    G._teach_s1(ag, seed)
    G._run_ep(ag, G._episode_world_fast(seed, "R1a", 0, sch))
    before = {tuple(c["ctx"]): c["rows"] for c in PR._context_detail(ag, CA)}
    w = G._episode_world_fast(seed, "R1a", 1, sch)
    rec = PR.run_episode_traced(ag, w, API, WD, CA, S)
    after = {tuple(c["ctx"]): c["rows"] for c in rec["context_detail_after"]}
    update = {str(k): v[len(before.get(k, [])):] for k, v in after.items() if v != before.get(k)}
    first = next((dict(t=i, **{k: x.get(k) for k in ("carry", "car_proto", "front_item", "front_door", "release_typed",
                                                       "release_observed", "ix_pred", "untried", "a_idx", "canon", "ctl")})
                  for i, x in enumerate(rec["trace"])
                  if x.get("carry", -1) >= 0 and (x.get("front_door", -1) >= 0 or x.get("front_item", -1) >= 0)
                  and x.get("release_typed")), None)
    out = {"api_file": API.__file__, "solved": rec["solved"], "steps": rec["steps"], "pickups": int(w.pickups),
           "first_carried_entity_decision": first, "learning_update_rows": update}
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("api_file", "solved", "steps", "pickups", "first_carried_entity_decision")}))
    print("learning update (new (carried hash, outcome) rows per (scope, action, partner hash)):")
    for k, v in update.items():
        print("  ", k, v)


if __name__ == "__main__":
    main()
