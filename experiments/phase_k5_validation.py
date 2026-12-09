"""Clean-revision K.5 validation using the frozen scorer and paired checkpoints."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_curiosity as B
from experiments import phase_k5_outcome_curiosity as O, phase_k5_plan_curiosity as P
from experiments.k5_cost_ledger import DEVELOPMENT_SEEDS, LEDGER
from src.phase_k5_core import curiosity as C

DIRECTORY = A.ROOT / "runs/phase_k5/validation"
POLICIES = (
    ("outcome", C.OUTCOME, O.describe),
    ("plan", C.PLAN, P.describe),
    ("frontier", C.FRONTIER, B.inspect_episode),
)
CONTROLS = tuple(arm for arm in A.ARMS if arm[1] != A.COSINE)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def clean_revision():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=A.ROOT):
        raise RuntimeError("validation requires a clean working tree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=A.ROOT, text=True).strip()


def check_startup(revision):
    proof = read(DIRECTORY / "791.json")
    if proof["revision"] != revision or not proof["structural_pass"] or not all(proof["replay_791"].values()):
        raise RuntimeError("missing exact seed-791 replay on the validation revision")
    ledger = [json.loads(line) for line in LEDGER.read_text().splitlines()]
    passed = {e["label"] for e in ledger if e["revision"] == revision and not e["dirty"]
              and e["seed"] == A.SEED and e["status"] == 0}
    required = {"validation-units", "validation-791", "validation-g-k4-1", "validation-g-k4-2"}
    if not required <= passed:
        raise RuntimeError(f"startup executions missing from ledger: {sorted(required - passed)}")
    for name in ("g-k4-1", "g-k4-2"):
        gate, _ = json.JSONDecoder().raw_decode((DIRECTORY / f"{name}.log").read_text().lstrip())
        if not gate["passed"]:
            raise RuntimeError(f"historical startup gate failed: {name}")


def claim(seed, revision):
    if seed not in DEVELOPMENT_SEEDS:
        return
    check_startup(revision)
    if seed != DEVELOPMENT_SEEDS[0]:
        first = read(DIRECTORY / "801.json")
        if first["revision"] != revision or not first["structural_pass"]:
            raise RuntimeError("801 must complete structurally on the same revision first")
    with (DIRECTORY / f"{seed}.started").open("x") as stream:
        stream.write(revision + "\n")


def episodes(result):
    for arm in result["arms"].values():
        if len(arm["free"]) != 4:
            raise RuntimeError("expected exactly four paired transfer layouts")
        yield arm["retention_before"], 64
        for e in arm["free"]:
            yield e, 128
            yield e["retention"], 64
        for e in arm.get("load", {}).values():
            yield e, 9
        if "fixed" in arm:
            yield arm["fixed"], 33


def structural_check(result):
    if not result["checkpoint_trace_equal"] or not all(a["passed"] for a in result["static_audit"].values()):
        raise RuntimeError("checkpoint replay or static audit failed")
    for e, limit in episodes(result):
        if not 0 < e["steps"] <= limit or len(e["agent_trace"]) != e["steps"]:
            raise RuntimeError(f"trace length or budget mismatch: {e['steps']} of {limit}")
        if not 0 <= e["curiosity"]["steps"] <= min(B.BUDGET, e["steps"]):
            raise RuntimeError("curiosity step accounting outside frozen limits")


def workload(result, runtime):
    lookahead = Counter()
    inherited = Counter()
    for e, _ in episodes(result):
        lookahead.update(e["curiosity"].get("outcome_work", {}))
        inherited.update(e["workload"])
    lookahead.update(runtime["replay_work"]["outcome_work"])
    inherited.update(runtime["replay_work"]["workload"])
    return {"continuation_evaluations": lookahead["continuation_calls"],
            "outcome_motion_edge_checks": lookahead["motion_edges"],
            "inherited_motion_edge_checks": inherited["provisional_edges"],
            "lookahead": dict(lookahead), "inherited": dict(inherited)}


def replay_791(results):
    frozen = read(A.ROOT / "reports/phase-k5-outcome-curiosity-791.json")
    outcome = json.loads(json.dumps(results["outcome"]))
    equivalent = {"outcome_receipt": outcome == frozen["outcome_policy"]}
    for policy, key in (("plan", "plan_baseline"), ("frontier", "action_baseline")):
        equivalent[f"{policy}_traces"] = all(
            e["agent_trace"] == old["agent_trace"]
            for e, old in zip(results[policy]["arms"]["active"]["free"], frozen[key], strict=True))
    if not all(equivalent.values()) or not outcome["gate"]["passed"]:
        raise RuntimeError(f"791 deterministic replay or startup gate regressed: {equivalent}")
    return equivalent


def execute(seed, revision, runtime):
    shared = A.prepare_evaluation(runtime, seed=seed)
    _, blob, preparation, _ = shared
    results = {}
    runtime["policies"] = {}
    for name, policy, inspect in POLICIES:
        policy_runtime = {"phases": {}}
        runtime["policies"][name] = policy_runtime
        print(f"{seed} | {name} started", flush=True)
        result = A.execute(policy_runtime, prepared=shared, inspect_episode=inspect,
                           config={"curiosity_steps": B.BUDGET, "curiosity_policy": policy},
                           arms=A.ARMS if seed == A.SEED and policy == C.OUTCOME else CONTROLS)
        structural_check(result)
        policy_runtime["work"] = workload(result, policy_runtime)
        results[name] = result
        print(f"{seed} | {name} | G-K5-1 passed={result['gate']['passed']}", flush=True)
    return {"seed": seed, "revision": revision, "structural_pass": True,
            "checkpoint_sha256": hashlib.sha256(blob).hexdigest(), "preparation": preparation,
            "replay_791": replay_791(results) if seed == A.SEED else {}, "policies": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(A.SEED, *DEVELOPMENT_SEEDS), required=True)
    args = parser.parse_args()
    revision = clean_revision()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    claim(args.seed, revision)
    runtime = {"seed": args.seed, "revision": revision, "phases": {},
               "numpy_configuration": np.show_config(mode="dicts")}
    try:
        receipt = execute(args.seed, revision, runtime)
        if clean_revision() != revision:
            raise RuntimeError("validation revision changed during execution")
        write(DIRECTORY / f"{args.seed}.json", receipt)
    finally:
        write(DIRECTORY / f"{args.seed}-runtime.json", runtime)


if __name__ == "__main__":
    main()
