"""Print compact deterministic Phase K.6 receipts and ledgered command costs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs/phase_k6"


def main():
    for name in ("regressions-791", "gate-821"):
        path = ROOT / (name + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        print(name, "passed", data.get("passed"), data.get("gates"))
        for key in ("G-K4-1", "G-K4-2", "G-K5-1", "bounded_G-K5-1"):
            if key in data:
                print(key, data[key]["passed"])
        for key in ("historical_work", "bounded_work", "per_arm_solves", "appearance_wrong_tries"):
            if key in data:
                print(key, data[key])
        if "training" in data:
            print("training", {k: data["training"][k] for k in (
                "counter_params", "optimizer_iterations", "objective_evaluations", "nonconverged_fits")})
            print("direct", sum(row["passed"] for row in data["direct_interface"]))
        if "checkpoint" in data:
            print("checkpoint", {k: v for k, v in data["checkpoint"].items() if k != "preparation"})
        if "world_a" in data:
            show("a", data["world_a"])
        for name, arm in data.get("arms", {}).items():
            for world, block in arm.items():
                if "strata" not in block:
                    for variant, strata in block.items():
                        show((name, world, variant), strata)
                    continue
                keys = ("solve_rate", "timeout_rate", "under_rate", "over_rate")
                calibration = block["calibration"]
                print(name, world, "online",
                      [tuple(calibration["rates"][k] for k in keys),
                       calibration.get("eliminated"), calibration.get("selected")],
                      [row["steps"] for row in calibration["episodes"]],
                      [row.get("surviving_hypotheses") for row in calibration["episodes"]])
                show((name, world), block["strata"])
                if name == "k6_full_frozen_cnt":
                    if world == "b1":
                        for episode in calibration["episodes"]:
                            trajectory = episode["trajectory"]
                            print("B1 score", episode["target"], episode["scores"],
                                  trajectory[0] if trajectory else None, sum(r[1] for r in trajectory))
                    if world == "b2":
                        for label, stratum in block["strata"].items():
                            print("B2 trial", label, [
                                (r["episode_key"], r["steps"], r["solved"], r["wrong_tries"],
                                 r["expensive_errors"], r["oracle_events"].count(0))
                                for r in stratum["episodes"]])
                print("matched", block.get("matched", {}).get("passed"))
    for line in (ROOT / "cost-ledger.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["label"].startswith("k6-stage2"):
            print(row["label"], round(row["wall_s"], 3), round(row["cpu_s"], 3),
                  row["peak_child_rss_kib"], row["status"])


def show(name, block):
    keys = ("solve_rate", "timeout_rate", "under_rate", "over_rate", "paired_probe_accuracy")
    print(name, {label: [v[k] for k in keys if k in v] for label, v in block.items() if isinstance(v, dict) and "episodes" in v})


if __name__ == "__main__":
    main()
