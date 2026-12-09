"""Clean-revision Phase K.5 closure validation runner (791 and 801-804)."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_curiosity as B
from experiments import phase_k5_outcome_curiosity as O, phase_k5_plan_curiosity as P
from experiments.k5_cost_ledger import DEVELOPMENT_SEEDS
from experiments.phase_k5_validation import structural_check, workload, write
from src.phase_k5_core import curiosity as C

DIRECTORY = A.ROOT / "runs/phase_k5/closure_v2"
POLICIES = (
    ("outcome", C.OUTCOME, O.describe),
    ("plan", C.PLAN, P.describe),
    ("frontier", C.FRONTIER, B.inspect_episode),
)
CONTROLS = tuple(arm for arm in A.ARMS if arm[1] != A.COSINE)


def clean_revision():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=A.ROOT):
        raise RuntimeError("validation requires a clean working tree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=A.ROOT, text=True).strip()


def claim(seed, revision):
    if seed not in DEVELOPMENT_SEEDS:
        return
    proof = json.loads((DIRECTORY / "791.json").read_text())
    if proof["revision"] != revision or not proof["structural_pass"] or not proof["policies"]["outcome"]["gate"]["passed"]:
        raise RuntimeError("missing passing seed-791 closure gate on the validation revision")
    if seed != DEVELOPMENT_SEEDS[0]:
        first = json.loads((DIRECTORY / "801.json").read_text())
        if first["revision"] != revision or not first["structural_pass"]:
            raise RuntimeError("801 must complete structurally on the same revision first")
    with (DIRECTORY / f"{seed}.started").open("x") as stream:
        stream.write(revision + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(A.SEED, *DEVELOPMENT_SEEDS), required=True)
    args = parser.parse_args()
    revision = clean_revision()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    claim(args.seed, revision)
    runtime = {"seed": args.seed, "revision": revision, "phases": {},
               "numpy_configuration": np.show_config(mode="dicts")}
    shared = A.prepare_evaluation(runtime, seed=args.seed)
    _, blob, preparation, _ = shared
    results = {}
    runtime["policies"] = {}
    try:
        for name, policy, inspect in POLICIES:
            pr = {"phases": {}}
            runtime["policies"][name] = pr
            print(f"{args.seed} | {name} started", flush=True)
            res = A.execute(
                pr,
                prepared=shared,
                inspect_episode=inspect,
                config={"curiosity_steps": B.BUDGET, "curiosity_policy": policy},
                arms=A.ARMS if args.seed == A.SEED and policy == C.OUTCOME else CONTROLS,
            )
            structural_check(res)
            pr["work"] = workload(res, pr)
            results[name] = res
            g = res["gate"]
            act = res["arms"]["active"]
            solves = sum(int(e["solved"]) for e in act["free"])
            wrong = sum(e["wrong_tries"] for e in act["free"])
            exp = sum(len(e["expenses"]) for e in act["free"])
            ld = act["load"]
            fx = act["fixed"]
            print(
                f"{args.seed} | {name:8s} | G-K5-1={g['passed']} | solves={solves}/4 wrong={wrong} exp={exp} | "
                f"load={g['criteria']['load_probe']} ({ld['light']['decision']}/{ld['heavy']['decision']}) "
                f"matched={g['criteria']['load_matched']} ablated={g['criteria']['load_ablated']} "
                f"fixed={g['criteria']['fixed_probe']} (carry {fx['pre_carry']}->{fx['post_carry']})",
                flush=True,
            )
        if clean_revision() != revision:
            raise RuntimeError("validation revision changed during execution")
        receipt = {
            "seed": args.seed,
            "revision": revision,
            "structural_pass": True,
            "checkpoint_sha256": hashlib.sha256(blob).hexdigest(),
            "preparation": preparation,
            "policies": results,
        }
        write(DIRECTORY / f"{args.seed}.json", receipt)
    finally:
        write(DIRECTORY / f"{args.seed}-runtime.json", runtime)


if __name__ == "__main__":
    main()
