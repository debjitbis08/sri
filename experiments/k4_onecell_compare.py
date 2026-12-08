"""Development comparison of Step-(a) receipts at three code states: original 9bbc6a1, the fix a2e7267 and e18e6df
(layout-keyed tried list + one entity per cell). Read-only; prints markdown tables for
docs/phase-k4-onecell-dev-comparison.md.

Receipts: runs/phase_k4_dev/step-a-<seed>.json.gz (9bbc6a1), runs/phase_k4_dev/postfix-a2e7267/ (a2e7267) and
runs/phase_k4_dev/onecell-e18e6df/ (e18e6df).

  .venv/bin/python -m experiments.k4_cost_ledger --label onecell-compare -- \
      .venv/bin/python -m experiments.k4_onecell_compare 802 803 804
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

RUNS = Path(__file__).resolve().parents[1] / "runs" / "phase_k4_dev"
STATES = (("9bbc6a1", ""), ("a2e7267", "postfix-a2e7267"), ("e18e6df", "onecell-e18e6df"))
FULL = "k4_relmatrix_full"


def load(seed: int, sub: str) -> dict:
    return json.loads(gzip.open(RUNS / sub / f"step-a-{seed}.json.gz").read())


def stages(arm: dict) -> dict:
    st = arm.get("stages", arm)
    return {k: v for k, v in st.items() if isinstance(v, dict) and "ep_solved" in v}


def solved(r: dict) -> str:
    return f"{sum(r['ep_solved'])}/{len(r['ep_solved'])}"


def main() -> None:
    seeds = [int(x) for x in sys.argv[1:]] or [802, 803, 804]
    rec = {s: [load(s, sub) for _, sub in STATES] for s in seeds}
    names = [n for n, _ in STATES]
    print("\n### Full arm by stage (solved episodes)\n")
    print("| seed | stage | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for s in seeds:
        for st in stages(rec[s][0]["arms"][FULL]):
            row = [solved(stages(r["arms"][FULL])[st]) for r in rec[s]]
            print(f"| {s} | {st} | " + " | ".join(row) + " |")
    print("\n### Totals (solved episodes)\n")
    print("| seed | scope | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    agg = {"full": [0] * len(names), "all": [0] * len(names)}
    for s in seeds:
        full = [sum(sum(v["ep_solved"]) for v in stages(r["arms"][FULL]).values()) for r in rec[s]]
        alla = [sum(sum(v["ep_solved"]) for a in r["arms"].values() for v in stages(a).values()) for r in rec[s]]
        n_full = sum(len(v["ep_solved"]) for v in stages(rec[s][0]["arms"][FULL]).values())
        n_all = sum(len(v["ep_solved"]) for a in rec[s][0]["arms"].values() for v in stages(a).values())
        print(f"| {s} | K.4 full (of {n_full}) | " + " | ".join(map(str, full)) + " |")
        print(f"| {s} | all arms (of {n_all}) | " + " | ".join(map(str, alla)) + " |")
        for i in range(len(names)):
            agg["full"][i] += full[i]
            agg["all"][i] += alla[i]
    print("| total | K.4 full | " + " | ".join(map(str, agg["full"])) + " |")
    print("| total | all arms | " + " | ".join(map(str, agg["all"])) + " |")
    print("\n### Other arms: stages whose solved count changed between a2e7267 and e18e6df\n")
    print("| seed | arm | stage | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for s in seeds:
        for arm in sorted(rec[s][0]["arms"]):
            if arm == FULL:
                continue
            for st in stages(rec[s][0]["arms"][arm]):
                rows = [stages(r["arms"][arm]).get(st) for r in rec[s]]
                if rows[1] is None or rows[2] is None or sum(rows[1]["ep_solved"]) == sum(rows[2]["ep_solved"]):
                    continue
                print(f"| {s} | {arm} | {st} | " + " | ".join(solved(r) if r else "—" for r in rows) + " |")
    for s in seeds:
        r3c = [stages(r["arms"][FULL]).get("R3c", {}).get("transfer_solve_rate") for r in rec[s]]
        res = [r.get("resume", {}).get(FULL, {}).get("passed") for r in rec[s]]
        print(f"\n{s}: R3c transfer rate {r3c}; resume check passed {res}")


if __name__ == "__main__":
    main()
