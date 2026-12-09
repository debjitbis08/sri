"""Summarize the seed-791 comparison and execution ledger for reporting."""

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
    record = json.loads(args.receipt.read_text())
    frontier = record["frontier_full_gate"]
    print("preparation", record["preparation"])
    print("gate verdict", frontier["gate"])
    arms = (("disabled", record["disabled"]), ("local", record["local"]),
            ("frontier", frontier["arms"]["active"]["free"]))
    for label, episodes in arms:
        print(label, dict(sum((Counter(e["workload"]) for e in episodes), Counter())))
        for i, episode in enumerate(episodes):
            c = episode["curiosity"]
            print(i, episode["solved"], episode["steps"], episode["first_pickup"],
                  episode["wrong_tries"], len(episode["expenses"]), c["steps"], c["routing_steps"],
                  c["unique_probes"], c["attempts"], c["contexts"], c["observed_edges"], c["table_bytes"],
                  c["route_searches"], c["bfs_visits"])
            print("  pickups", episode["attempts"])
            print("  last actions", episode["agent_trace"][-8:])
            for event in c["events"]:
                print(" ", event)
    for label, probe in (("historical", record["historical_fixed"]), ("local", record["local_fixed"]),
                         ("frontier", frontier["arms"]["active"]["fixed"])):
        print(label, "fixed", {k: probe[k] for k in ("pre_fit", "post_fit", "pre_carry", "post_carry",
                                                    "binding", "retries")})
    for name, arm in frontier["arms"].items():
        print("gate", name, "tries", sum(e["wrong_tries"] for e in arm["free"]),
              "retention", arm["retention_before"]["solved"], [e["retention"]["solved"] for e in arm["free"]])
        print("load", {label: probe["decision"] for label, probe in arm.get("load", {}).items()})
        if name == "active":
            for label, probe in arm["load"].items():
                print("  load trace", label, probe["agent_trace"], probe["curiosity"]["events"])
    if args.runtime:
        times = json.loads(args.runtime.read_text())["phases"]
        scopes = {
            "audit_and_world_basis": ("audit_and_world_basis",),
            "preparation": ("preparation",),
            "disabled free": tuple(f"disabled_free_{i}" for i in range(4)),
            "local free": tuple(f"local_free_{i}" for i in range(4)),
            "frontier free": tuple(f"active_free_{i}" for i in range(4)),
        }
        scopes["remaining evaluation"] = tuple(key for key in times if not any(
            key in group for group in scopes.values()))
        for label, phases in scopes.items():
            print("runtime", label, *(sum(times[p][k] for p in phases) for k in ("wall_s", "cpu_s")))
    for line in LEDGER.read_text().splitlines():
        entry = json.loads(line)
        if entry["label"].startswith("curiosity-"):
            print("cost", *(entry[k] for k in ("label", "status", "wall_s", "cpu_s", "peak_child_rss_kib")))


if __name__ == "__main__":
    main()
