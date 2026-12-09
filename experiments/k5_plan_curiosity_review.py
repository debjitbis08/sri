"""Read the plan-curiosity receipt and ledger for the research report."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.k5_cost_ledger import LEDGER


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    result = json.loads(args.receipt.read_text())
    plan = result["plan_policy"]
    print("regression", result["first_decision_regression"])
    print("gate", plan["gate"])
    print("baseline equivalence", result["historical_equivalence"])
    for name, episodes in (("disabled", result["disabled"]), ("action_level", result["action_level"]),
                           ("plan", plan["arms"]["active"]["free"])):
        print("arm", name, "workload", dict(sum((Counter(e["workload"]) for e in episodes), Counter())))
        for i, e in enumerate(episodes):
            c = e["curiosity"]
            plans = c.get("plans", [])
            print("  layout", i, e["solved"], e["steps"], e["first_pickup"], e["wrong_tries"],
                  len(e["expenses"]), c["steps"], len(plans), sum(bool(p["prefix"]) for p in plans))
            if plans:
                print("   ", "max prefix", max(len(p["prefix"]) for p in plans), "work", c["work"],
                      "retained bytes", c["retained_bytes"],
                      "handoffs", dict(Counter(p["reason"] for p in plans)),
                      "questions", dict(Counter(p["kind"] for p in plans)))
                for p in plans:
                    print("   ", "plan", p)
    for name, arm in plan["arms"].items():
        print("full gate arm", name, "wrong tries", sum(e["wrong_tries"] for e in arm["free"]),
              "retention", [e["retention"]["solved"] for e in arm["free"]])
    for label, e in plan["arms"]["active"]["load"].items():
        print("load", label, e["decision"], e["curiosity"]["first_carry_decision"], e["curiosity"]["plans"],
              e["agent_trace"])
    fixed = plan["arms"]["active"]["fixed"]
    print("fixed", {k: fixed[k] for k in ("pre_fit", "post_fit", "pre_carry", "post_carry", "binding", "retries")})
    if args.runtime:
        phases = json.loads(args.runtime.read_text())["phases"]
        groups = [("prep", lambda n: n in ("audit_and_world_basis", "preparation")),
                  ("disabled free", lambda n: n.startswith("disabled_free")),
                  ("action free", lambda n: n.startswith("action_level_free")),
                  ("plan free", lambda n: n.startswith("active_free"))]
        groups.append(("other gate evaluation", lambda n: not any(
            pred(n) for _, pred in groups[:-1])))
        for label, match in groups:
            print("timing", label, *(sum(p[k] for n, p in phases.items() if match(n))
                                     for k in ("wall_s", "cpu_s")))
    for line in LEDGER.read_text().splitlines():
        entry = json.loads(line)
        if entry["label"].startswith("plan-curiosity-"):
            print("cost", *(entry[k] for k in ("label", "status", "wall_s", "cpu_s", "peak_child_rss_kib")))


if __name__ == "__main__":
    main()
