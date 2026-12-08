"""Read-only check of saved Step-(a) receipts for the R3a / R1c fix pass (no agent runs, no seeds executed).

Prints per-episode belief expansions, fallback steps and controller counts for R3a and R1c, per arm, from
runs/phase_k4_dev/step-a-80{1..4}.json.gz. Used to verify the diagnosis document's receipt claims
(docs/phase-k4-r3a-r1c-fix.md).

  .venv/bin/python -m experiments.k4_cost_ledger --label fix-receipt-check -- \
      .venv/bin/python -m experiments.k4_fix_receipt_check 803 804
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
CT = ("none", "wait", "probe", "q_goal", "ix_probe", "bfs_ix", "random", "lrta", "value", "other")


def main() -> None:
    seeds = [int(x) for x in sys.argv[1:]] or [801, 802, 803, 804]
    stages = ("R3a", "R1c")
    for seed in seeds:
        d = json.loads(gzip.open(REPO / "runs" / "phase_k4_dev" / f"step-a-{seed}.json.gz").read())
        for arm, r in sorted(d["arms"].items()):
            st = r.get("stages", r)
            for sg in stages:
                x = st.get(sg) if isinstance(st, dict) else None
                if not isinstance(x, dict) or "ep_solved" not in x:
                    continue
                print(f"{seed} {arm:28s} {sg} solved={x['ep_solved']}")
                print(f"   steps={x['ep_steps']} budget={x['ep_budget']}")
                print(f"   belief={x['ep_belief_expansions']} fallback={x['ep_fallback_steps']}")
                if sg == "R1c":
                    print(f"   ctl={x['ep_ctl']}")


if __name__ == "__main__":
    main()
