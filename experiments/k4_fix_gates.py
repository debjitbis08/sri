"""Run the six Phase K.4 startup gates on gate seed 791 for the R3a / R1c fix pass (docs/phase-k4-r3a-r1c-fix.md).

Same gate code as `experiments.phase_k4_step_a --mode gates`, but the receipts go to new files so the Step-(a) gate
receipts of 9bbc6a1 (runs/phase_k4_dev/gates-791.json, gates-791-runtime.json) are kept unchanged:

  runs/phase_k4_dev/gates-791-r3a-r1c-fix.json          deterministic results
  runs/phase_k4_dev/gates-791-r3a-r1c-fix-runtime.json  timing (nondeterministic)

  .venv/bin/python -m experiments.k4_cost_ledger --label fix-gates --seeds 791 -- \
      .venv/bin/python -m experiments.k4_fix_gates [tag]

An optional tag (default r3a-r1c-fix) names a later fix pass's receipts, gates-791-<tag>.json and
gates-791-<tag>-runtime.json, so earlier receipts are never overwritten (release-filter repair: tag release-filter-repair).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from experiments import phase_k4_gates as GATES

OUT = Path(__file__).resolve().parents[1] / "runs" / "phase_k4_dev"


def main() -> None:
    import experiments.phase_i1_contract as p1
    t0 = time.perf_counter()
    git_start = p1._git_info()
    tag = sys.argv[1] if len(sys.argv) > 1 else "r3a-r1c-fix"
    res = GATES.run_all_gates(GATES.GATE_SEED)
    rt = res.pop("_runtime", {})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gates-791-{tag}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str),
                                                     encoding="utf-8")
    rt.update({"git_at_start": git_start, "git_at_end": p1._git_info(), "command": " ".join(sys.argv),
               "total_wall_seconds": round(time.perf_counter() - t0, 4)})
    (OUT / f"gates-791-{tag}-runtime.json").write_text(json.dumps(rt, indent=1, sort_keys=True),
                                                             encoding="utf-8")
    print(json.dumps({k: v.get("passed") for k, v in res["gates"].items()}, indent=1))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
