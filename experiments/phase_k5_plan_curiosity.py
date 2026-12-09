"""Single-checkpoint gate comparison and first post-acquisition decision regression."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_curiosity as B
from experiments import phase_k5_gate as gate
from src.phase_k5_core import curiosity as C, evidence as E, plan_curiosity as PC, planning as P
from src.phase_k4_core import planner as PL

QUESTIONS = {
    P.ACQ: "Does the operator acquire the contacted entity?",
    P.MUTATE: "Does this guarded operator change the target state?",
    PC.KINEMATIC: "What pose transition does this operator produce in this transport or navigation context?",
}
REASONS = ("open", "grounded task plan", "predicted prefix failed", "probe answered",
           "probe inconclusive", "release required", "allowance exhausted",
           "external action override", "evaluation ended")
OBSERVED = ("pose changed", "scene changed", "possession changed", "effect observed", "grounded negative")


def describe(agent):
    c = agent.plan_curiosity
    if c is None:
        return {"steps": 0, "plans": [], "retained_bytes": 0, "work": {}, "first_carry_decision": None}
    plans = []
    for i, row in enumerate(c.log[:c.n]):
        question, action, target, _, cost, trials, start, raw, heading, held, guard = map(int, row[:11])
        reason, stop, bits, actual = map(int, row[-4:])
        observed = c.observations[i]
        plans.append({
            "id": i, "kind": question, "question": QUESTIONS[question],
            "operator_row": action, "probe_raw": raw, "target_id": target, "held_id": held, "guard": guard,
            "probe_position": row[11:11 + PL.D_MAX].tolist(), "probe_heading": heading,
            "prefix": [{"raw": int(edge[0]), "heading_after": int(edge[1]), "position_after": edge[2:].tolist()}
                       for edge in c.paths[i, :cost - 1]],
            "planned_cost": cost, "prior_attempts": trials, "selected_at": start,
            "null_would_resolve": bool(row[-5]) if question == PC.KINEMATIC else False,
            "ended_at": stop, "reason": REASONS[reason] if reason >= 0 else REASONS[0],
            "raw_at_end": actual,
            "observed": [label for j, label in enumerate(OBSERVED) if bits >= 0 and bits & (1 << j)],
            "last_observation": {"step": int(observed[-1]), "position": observed[:PL.D_MAX].tolist(),
                                 "focal_state": int(observed[-3]), "held_id": int(observed[-2])}
            if observed[-1] >= 0 else None,
        })
    carry = dict(zip(("pickup_step", "held_before", "pickup_outcome", "option_mode", "exploratory_plan",
                      "raw", "option_target_row", "option_cost", "grounded", "held_after", "outcome"),
                     map(int, c.first_carry)))
    return {"steps": c.allowance - c.left, "plans": plans, "retained_bytes": c.retained_bytes(),
            "work": dict(zip(("searches", "poses", "successors", "truncations", "candidates"), map(int, c.work))),
            "first_carry_decision": carry if carry["pickup_step"] >= 0 else None}


def pickup_regression(probe):
    diagnostic = probe["curiosity"]
    choice = diagnostic["first_carry_decision"]
    if not choice or choice["pickup_step"] != 1 or not probe["pickup"]:
        return False
    if choice["pickup_outcome"] == E.LOAD_OUTLIER:
        return choice["option_mode"] == P.RELEASE and choice["held_after"] < 0 and probe["decision"] == "drop"
    if choice["held_after"] != choice["held_before"]:
        return False
    if choice["exploratory_plan"] < 0:
        return choice["grounded"] > 0 and choice["option_mode"] in (P.MUTATE, P.GOAL)
    plan = diagnostic["plans"][choice["exploratory_plan"]]
    return (plan["held_id"] == choice["held_before"] and plan["kind"] in (PC.KINEMATIC, P.MUTATE)
            and plan["selected_at"] == 2 and choice["raw"] != probe["agent_trace"][0][0])


def execute(runtime):
    prepared = A.prepare_evaluation(runtime)
    prior = json.loads((A.ROOT / "reports/phase-k5-curiosity-791.json").read_text())
    disabled = B.free_episodes(prepared, runtime, "disabled", 0, C.FRONTIER)
    action = B.free_episodes(prepared, runtime, "action_level", B.BUDGET, C.FRONTIER)
    expected = (prior["disabled"], prior["frontier_full_gate"]["arms"]["active"]["free"])
    equivalent = {
        label: [x["agent_trace"] == y["agent_trace"] for x, y in zip(actual, baseline, strict=True)]
        for label, actual, baseline in zip(("disabled", "action_level"), (disabled, action), expected, strict=True)
    }
    if not all(all(layouts) for layouts in equivalent.values()):
        raise RuntimeError(f"historical trace mismatch: {equivalent}")
    result = A.execute(runtime, prepared=prepared,
                       config={"curiosity_steps": B.BUDGET, "curiosity_policy": C.PLAN},
                       inspect_episode=describe)
    probes = result["arms"]["active"]["load"]
    regression = {label: pickup_regression(probe) for label, probe in probes.items()}
    return {"seed": A.SEED, "allowance": B.BUDGET, "historical_equivalence": equivalent,
            "first_decision_regression": regression, "disabled": disabled,
            "action_level": action, "plan_policy": result}


def check_pickup(runtime):
    run, blob, _, _ = A.prepare_evaluation(runtime)
    probes = {}
    for label, heavy, load_mode in A.LOAD:
        probes[label], _ = A.eval_episode(
            runtime, label, blob, A.ACTIVE,
            lambda client: gate.load_probe(run.transfer(0), client, heavy=heavy, load_mode=load_mode),
            config={"curiosity_steps": B.BUDGET, "curiosity_policy": C.PLAN}, inspect_episode=describe)
    return {"seed": A.SEED, "probes": probes,
            "first_decision_regression": {label: pickup_regression(probe) for label, probe in probes.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[A.SEED], default=A.SEED)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--pickup-only", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == args.runtime.resolve():
        parser.error("specify separate outputs")
    runtime = {"phases": {}, "dtype": "int64 plans, float64 perception, inherited mixed-dtype K.4",
               "numpy_configuration": np.show_config(mode="dicts")}
    try:
        result = check_pickup(runtime) if args.pickup_only else execute(runtime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        summary = {"first_decision_regression": result["first_decision_regression"]}
        if not args.pickup_only:
            summary["gate"] = result["plan_policy"]["gate"]
        print(json.dumps(summary, sort_keys=True))
        if not all(result["first_decision_regression"].values()):
            raise SystemExit(1)
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
