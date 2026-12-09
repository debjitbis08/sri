"""Gate-seed comparison of the frozen K.5 controller and both curiosity policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_gate as gate
from src.phase_k5_core import curiosity as C

BUDGET = 32
EVENTS = ("no admissible grounded plan", "observed prefix cycle",
          "observed evidence supports grounded plan", "verified goal route",
          "curiosity allowance exhausted", "rejected carry requires release")
EVIDENCE = ("task or scene change", "episode evidence update", "new relational binding",
            "new observed unary transition")


def inspect_episode(agent):
    c = agent.curiosity
    if c is None:
        return {"steps": 0, "unique_probes": 0, "routing_steps": 0, "events": [],
                "contexts": 0, "observed_edges": 0, "attempts": 0, "table_bytes": 0,
                "route_searches": 0, "bfs_visits": 0}
    events = []
    for step, reason, witness, bits, raw, outcome, mode, action in c.events[:c.event_count]:
        events.append({"step": int(step), "reason": EVENTS[reason],
                       "transition_step": int(witness), "executed_raw": int(raw),
                       "evidence": [name for i, name in enumerate(EVIDENCE) if bits >= 0 and bits & (1 << i)],
                       "outcome": int(outcome), "option_mode": int(mode), "option_action_row": int(action)})
    return {"steps": c.used, "unique_probes": int(c.probes.sum()), "routing_steps": c.routed,
            "events": events, "contexts": c.n, "observed_edges": int(np.count_nonzero(c.edges >= 0)),
            "attempts": int(c.counts.sum()), "table_bytes": c.storage_bytes(),
            "route_searches": c.searches, "bfs_visits": c.visits}


def free_episodes(prepared, runtime, label, steps, policy):
    run, blob, _, _ = prepared
    return [A.eval_episode(
        runtime, f"{label}_free_{i}", blob, A.ACTIVE,
        lambda client: gate.free_episode(run.transfer(i), client, permuted=run.transfer(i, permuted=True)),
        config={"curiosity_steps": steps, "curiosity_policy": policy},
        inspect_episode=inspect_episode)[0] for i in range(4)]


def execute(runtime):
    prepared = A.prepare_evaluation(runtime)
    _, _, prep, audit = prepared
    historical = json.loads((A.ROOT / "reports/phase-k5-agent-791.json").read_text())
    disabled = free_episodes(prepared, runtime, "disabled", 0, C.FRONTIER)
    # Exact action/effect/outcome trace comparison to the frozen historical receipt.
    historical_free = historical["arms"]["active"]["free"]
    equal = [episode["agent_trace"] == old["agent_trace"]
             for episode, old in zip(disabled, historical_free, strict=True)]
    if not all(equal):
        raise RuntimeError(f"disabled policy diverged from frozen traces: {equal}")
    local = free_episodes(prepared, runtime, "local", BUDGET, C.LOCAL)
    run, blob, _, _ = prepared
    local_fixed, agent = A.eval_episode(runtime, "local_fixed", blob, A.ACTIVE,
                                        lambda client: gate.fixed_probe(run.transfer(0), client),
                                        config={"curiosity_steps": BUDGET, "curiosity_policy": C.LOCAL},
                                        inspect_episode=inspect_episode)
    local_fixed["binding"] = A.pickup_diagnosis(agent)
    full = A.execute(runtime, prepared=prepared, config={"curiosity_steps": BUDGET,
                                                        "curiosity_policy": C.FRONTIER},
                     inspect_episode=inspect_episode)
    return {"seed": A.SEED, "enabled_budget": BUDGET, "disabled_equivalence": equal,
            "preparation": prep, "static_audit": audit, "frontier_full_gate": full,
            "disabled": disabled, "local": local, "local_fixed": local_fixed,
            "historical_fixed": historical["arms"]["active"]["fixed"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[A.SEED], default=A.SEED)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.runtime.resolve():
        parser.error("specify separate outputs")
    runtime = {"phases": {}, "dtype": "int64 curiosity tables, float64 K.5, inherited mixed-dtype K.4",
               "numpy_configuration": np.show_config(mode="dicts")}
    try:
        result = execute(runtime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        print(json.dumps(result["frontier_full_gate"]["gate"], sort_keys=True))
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
