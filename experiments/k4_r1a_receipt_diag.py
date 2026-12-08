"""Receipt-only diagnosis of the post-fix R1a / R2a / R3b changes (docs/phase-k4-r1a-regression-diagnosis.md).

Reads runs/phase_k4_dev/step-a-<seed>.json.gz (9bbc6a1) and runs/phase_k4_dev/postfix-a2e7267/step-a-<seed>.json.gz
(a2e7267). For each arm and stage: the first episode whose recorded behaviour differs (any per-episode field), the first
previously solved episode that now fails, and per-episode records around them. No agent runs.

  .venv/bin/python -m experiments.k4_cost_ledger --label r1a-diag-receipts -- \
      .venv/bin/python -m experiments.k4_r1a_receipt_diag 804 R1a
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

RUNS = Path(__file__).resolve().parents[1] / "runs" / "phase_k4_dev"
FIELDS = ("ep_solved", "ep_steps", "ep_probes", "ep_surprises", "ep_plans", "ep_fallback_steps", "ep_belief_expansions",
          "ep_goal_replans", "ep_ctl", "ep_qmode", "ep_q")
CT = ("none", "probe", "wait", "value", "follow", "u5", "u6", "kin_probe", "ix_probe", "fallback", "lrta", "goal",
      "bfs_free", "bfs_any", "bfs_novel", "bfs_ix")


def st(d: dict, arm: str, stage: str) -> dict | None:
    a = d["arms"].get(arm, {})
    a = a.get("stages", a)
    return a.get(stage)


def ctl_s(c: list) -> str:
    return ",".join(f"{CT[i]}={v}" for i, v in enumerate(c) if v)


def main() -> None:
    seed, stage = int(sys.argv[1]), sys.argv[2]
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    o = json.loads(gzip.open(RUNS / f"step-a-{seed}.json.gz").read())
    n = json.loads(gzip.open(RUNS / "postfix-a2e7267" / f"step-a-{seed}.json.gz").read())
    for arm in sorted(o["arms"]):
        if only and arm not in only:
            continue
        a, b = st(o, arm, stage), st(n, arm, stage)
        if not a or not b or "ep_solved" not in a:
            continue
        k = len(a["ep_solved"])
        diff = [e for e in range(k) if any(a[f][e] != b[f][e] for f in FIELDS if f in a and f in b)]
        lost = [e for e in range(k) if a["ep_solved"][e] and not b["ep_solved"][e]]
        gained = [e for e in range(k) if not a["ep_solved"][e] and b["ep_solved"][e]]
        print(f"\n== {seed} {stage} {arm}: solved {sum(a['ep_solved'])}->{sum(b['ep_solved'])}/{k} "
              f"first_diff={diff[0] if diff else None} lost={lost} gained={gained}")
        if not diff:
            continue
        for e in range(diff[0], k):
            for tag, r in (("orig", a), ("fix ", b)):
                print(f"  ep{e:2d} {tag} solved={r['ep_solved'][e]} steps={r['ep_steps'][e]}/{r['ep_budget'][e]} "
                      f"belief={r['ep_belief_expansions'][e]} surpr={r['ep_surprises'][e]} ctl[{ctl_s(r['ep_ctl'][e])}] "
                      f"goal_sup={r['ep_qmode'][e][1][0]}")


if __name__ == "__main__":
    main()
