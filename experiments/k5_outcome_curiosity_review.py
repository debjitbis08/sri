"""Read deterministic outcomes and separate ledger measurements for reporting."""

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
    r = json.loads(args.receipt.read_text())
    o = r["outcome_policy"]
    active = o["arms"]["active"]
    print("equivalence", r["historical_equivalence"])
    print("gate", o["gate"])
    print("pickup", r["first_decision_regression"])
    for label, arm in (("action", r["action_baseline"]), ("plan", r["plan_baseline"]),
                       ("outcome", active["free"])):
        print("arm", label, dict(sum((Counter(e["workload"]) for e in arm), Counter())))
        for i, e in enumerate(arm):
            c = e["curiosity"]
            print("layout", i, e["solved"], e["steps"], e["first_pickup"], e["wrong_tries"],
                  len(e["expenses"]), c["steps"], len(c.get("plans", [])),
                  Counter(p["reason"] for p in c.get("plans", [])), c.get("retained_bytes"))
            if label == "outcome":
                print("cost work", c["outcome_work"])
                print("pickup attempts", e["attempts"])
                print("first raw difference", r["first_action_differences"][i])
                div = c["first_ranking_divergence"]
                if div:
                    print("first rank difference", div["step"], len(div["emitted_candidates"]))
                    print("previous", json.dumps(div["previous"], sort_keys=True))
                    print("revised", json.dumps(div["revised"], sort_keys=True))
                    actual = next((p for p in c["plans"] if p["selected_at"] == div["step"]), None)
                    print("actual", json.dumps(actual, sort_keys=True))
    for label, arm in o["arms"].items():
        print("wrong tries", label, sum(e["wrong_tries"] for e in arm["free"]))
    for label, probe in active["load"].items():
        print("probe", label, probe["decision"], probe["curiosity"]["first_carry_decision"])
    print("fixed", {k: active["fixed"][k] for k in ("pre_fit", "post_fit", "pre_carry", "post_carry", "retries")})
    if args.runtime:
        phases = json.loads(args.runtime.read_text())["phases"]
        groups = [("preparation", lambda n: n in {"audit_and_world_basis", "preparation"}),
                  ("action", lambda n: n.startswith("action_baseline_free")),
                  ("plan", lambda n: n.startswith("plan_baseline_free")),
                  ("outcome", lambda n: n.startswith("active_free"))]
        groups.append(("remaining gate and replay", lambda n: not any(match(n) for _, match in groups[:-1])))
        for label, match in groups:
            print("timing", label, *(sum(p[k] for n, p in phases.items() if match(n))
                                     for k in ("wall_s", "cpu_s")))
    for line in LEDGER.read_text().splitlines():
        entry = json.loads(line)
        if entry["label"].startswith("outcome-curiosity-"):
            print("ledger", *(entry[k] for k in ("label", "status", "wall_s", "cpu_s", "peak_child_rss_kib")))


if __name__ == "__main__":
    main()
