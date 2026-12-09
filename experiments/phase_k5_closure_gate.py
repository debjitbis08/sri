"""Gate-seed 791 verification for the Phase K.5 closure contract."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k5_agent as A, phase_k5_curiosity as B
from experiments import phase_k5_outcome_curiosity as O, phase_k5_plan_curiosity as P
from src.phase_k5_core import curiosity as C

POLICIES = (
    ("outcome", C.OUTCOME, O.describe),
    ("plan", C.PLAN, P.describe),
    ("frontier", C.FRONTIER, B.inspect_episode),
)
CONTROLS = tuple(arm for arm in A.ARMS if arm[1] != A.COSINE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[A.SEED], default=A.SEED)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    runtime = {"seed": args.seed, "phases": {}, "numpy_configuration": np.show_config(mode="dicts")}
    shared = A.prepare_evaluation(runtime, seed=args.seed)
    results = {}
    runtime["policies"] = {}
    try:
        for name, policy, inspect in POLICIES:
            pr = {"phases": {}}
            runtime["policies"][name] = pr
            res = A.execute(
                pr,
                prepared=shared,
                inspect_episode=inspect,
                config={"curiosity_steps": B.BUDGET, "curiosity_policy": policy},
                arms=A.ARMS if policy == C.OUTCOME else CONTROLS,
            )
            results[name] = res
            g = res["gate"]
            act = res["arms"]["active"]
            solves = sum(int(e["solved"]) for e in act["free"])
            wrong = sum(e["wrong_tries"] for e in act["free"])
            exp = sum(len(e["expenses"]) for e in act["free"])
            ld = act["load"]
            fx = act["fixed"]
            print(
                f"791 | {name:8s} | G-K5-1={g['passed']} | solves={solves}/4 wrong={wrong} exp={exp} | "
                f"load={g['criteria']['load_probe']} ({ld['light']['decision']}/{ld['heavy']['decision']}) "
                f"matched={g['criteria']['load_matched']} ablated={g['criteria']['load_ablated']} "
                f"fixed={g['criteria']['fixed_probe']} (carry {fx['pre_carry']}->{fx['post_carry']})",
                flush=True,
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seed": args.seed, "policies": results}, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
