"""Frozen gate comparison with outcome-conditioned probe ranking."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_curiosity as B, phase_k5_gate as gate
from experiments import phase_k5_plan_curiosity as prior
from src.phase_k5_core import curiosity as C, plan_curiosity as PC

MODES = ("acquisition", "release", "guarded interaction", "goal route")


def continuation(row, raws):
    mode, target, first, time, grounded = map(int, row[:5])
    if mode < 0:
        return None
    return {"kind": MODES[mode], "target_id": target, "first_raw": int(raws[first]) if first >= 0 else None,
            "steps": time, "grounded": bool(grounded), "relevance": float(row[5])}


def describe(agent):
    result = prior.describe(agent)
    c = agent.plan_curiosity
    result["outcome_work"] = dict(zip(
        ("ranking_calls", "probes_scored", "continuation_calls", "pose_visits", "motion_edges",
         "truncations", "recovery_calls"), map(int, c.outcome_work))) if c is not None else {}
    result["first_ranking_divergence"] = None
    if c is None or c.comparison_step < 0:
        return result
    records = []
    for i, row in enumerate(c.comparison_rows):
        kind, action, target, _, cost, _ = map(int, row)
        positive, null = (continuation(b, c.comparison_raws) for b in c.comparison_branches[i])
        up, un, recovery, score = map(float, c.comparison_value[i])
        records.append({"question": prior.QUESTIONS[kind], "kind": kind, "target_id": target,
                        "probe_raw": int(c.comparison_raws[action]), "reach_steps": cost - 1,
                        "probe_steps": 1, "probe_position": c.comparison_pos[i, :-1].tolist(),
                        "probe_heading": int(c.comparison_pos[i, -1]),
                        "informative_continuation": positive, "inconclusive_continuation": null,
                        "informative_utility": up, "inconclusive_utility": un,
                        "recovery_steps": int(recovery) if recovery >= 0 else None, "score": score})
    old, revised = map(int, c.comparison_indices)
    for i, record in enumerate((records[old], records[revised])):
        record["prefix"] = [{"raw": int(edge[0]), "heading_after": int(edge[1]),
                             "position_after": edge[2:].tolist()}
                            for edge in c.comparison_prefix[i, :record["reach_steps"]]]
    result["first_ranking_divergence"] = {
        "step": c.comparison_step, "previous": records[old], "revised": records[revised],
        "emitted_candidates": records,
    }
    return result


def free(prepared, runtime, name, policy, inspect):
    run, blob, _, _ = prepared
    return [A.eval_episode(
        runtime, f"{name}_free_{i}", blob, A.ACTIVE,
        lambda client: gate.free_episode(run.transfer(i), client, permuted=run.transfer(i, permuted=True)),
        config={"curiosity_steps": B.BUDGET, "curiosity_policy": policy}, inspect_episode=inspect)[0]
        for i in range(4)]


def first_difference(previous, revised):
    old, new = previous["agent_trace"], revised["agent_trace"]
    for step, (a, b) in enumerate(zip(old, new), 1):
        if a[0] != b[0]:
            return {"step": step, "previous_raw": a[0], "revised_raw": b[0]}
    if len(old) != len(new):
        step = min(len(old), len(new))
        return {"step": step + 1, "previous_raw": old[step][0] if step < len(old) else None,
                "revised_raw": new[step][0] if step < len(new) else None}
    return None


def execute(runtime):
    prepared = A.prepare_evaluation(runtime)
    history = A.ROOT / "reports"
    action_receipt = json.loads((history / "phase-k5-curiosity-791.json").read_text())
    plan_receipt = json.loads((history / "phase-k5-plan-curiosity-791.json").read_text())
    action = free(prepared, runtime, "action_baseline", C.FRONTIER, B.inspect_episode)
    plan = free(prepared, runtime, "plan_baseline", C.PLAN, prior.describe)
    expected = (action_receipt["frontier_full_gate"]["arms"]["active"]["free"],
                plan_receipt["plan_policy"]["arms"]["active"]["free"])
    equal = {label: [a["agent_trace"] == b["agent_trace"] for a, b in zip(actual, old, strict=True)]
             for label, actual, old in zip(("action", "plan"), (action, plan), expected, strict=True)}
    if not all(all(layouts) for layouts in equal.values()):
        raise RuntimeError(f"historical trace mismatch: {equal}")
    result = A.execute(runtime, prepared=prepared, config={"curiosity_steps": B.BUDGET,
                                                          "curiosity_policy": C.OUTCOME},
                       inspect_episode=describe)
    outcome = result["arms"]["active"]
    regression = {label: prior.pickup_regression(probe) for label, probe in outcome["load"].items()}
    differences = [first_difference(a, b) for a, b in zip(plan, outcome["free"], strict=True)]
    return {"seed": A.SEED, "allowance": B.BUDGET, "historical_equivalence": equal,
            "action_baseline": action, "plan_baseline": plan, "outcome_policy": result,
            "first_action_differences": differences, "first_decision_regression": regression}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[A.SEED], default=A.SEED)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.runtime.resolve():
        parser.error("specify separate outputs")
    runtime = {"phases": {}, "dtype": "int64 plans; float64 values and perception",
               "numpy_configuration": np.show_config(mode="dicts")}
    try:
        result = execute(runtime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        print(json.dumps({"gate": result["outcome_policy"]["gate"],
                          "first_decision_regression": result["first_decision_regression"]}, sort_keys=True))
        if not all(result["first_decision_regression"].values()):
            raise SystemExit(1)
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
