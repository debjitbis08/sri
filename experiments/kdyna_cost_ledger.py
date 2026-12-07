"""K-Dyna dev-cost ledger (docs/phase-k-dyna-q-design.md, docs/computation-reporting.md).

Every dev, diagnostic, profiling and unit-test command of K-Dyna runs through this wrapper, which appends
one JSON line per run to the gitignored `runs/phase_kdyna_dev/dev_ledger.jsonl`:

  (timestamp, git_rev, git_dirty, label, command, seeds, wall_s, user_sys_cpu_s, max_rss_kib, status)

CPU and RSS come from `getrusage(RUSAGE_CHILDREN)` deltas, so they cover the wrapped process and all of its
worker processes (Linux: ru_maxrss in KiB, the largest single child).

Usage:
  .venv/bin/python -m experiments.kdyna_cost_ledger --label unit-tests --seeds 811,812,813,814 -- \
      .venv/bin/python -m unittest tests.test_phase_kdyna_dev -v
  .venv/bin/python -m experiments.kdyna_cost_ledger --summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER = REPO_ROOT / "runs" / "phase_kdyna_dev" / "dev_ledger.jsonl"


def _git() -> tuple[str, bool]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        return "unknown", True
    return rev, dirty


def run(cmd: list[str], seeds: str, label: str) -> int:
    rev, dirty = _git()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    w0 = time.perf_counter()
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    wall = time.perf_counter() - w0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec = {
        "timestamp": ts, "git_rev": rev, "git_dirty": dirty, "label": label, "command": " ".join(cmd),
        "seeds": [int(s) for s in seeds.split(",") if s.strip()] if seeds else [],
        "wall_s": round(wall, 3),
        "user_sys_cpu_s": round((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), 3),
        "max_rss_kib": int(r1.ru_maxrss), "status": int(proc.returncode),
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"[ledger] wall={rec['wall_s']}s cpu={rec['user_sys_cpu_s']}s status={rec['status']} -> {LEDGER}", flush=True)
    return int(proc.returncode)


def summary() -> dict[str, Any]:
    rows = [json.loads(x) for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()] if LEDGER.exists() else []
    by_label: dict[str, dict[str, float]] = {}
    for r in rows:
        b = by_label.setdefault(r.get("label") or "unlabelled", {"runs": 0, "failed": 0, "wall_s": 0.0, "cpu_s": 0.0})
        b["runs"] += 1
        b["failed"] += int(int(r["status"]) != 0)
        b["wall_s"] = round(b["wall_s"] + float(r["wall_s"]), 3)
        b["cpu_s"] = round(b["cpu_s"] + float(r["user_sys_cpu_s"]), 3)
    return {
        "ledger": str(LEDGER.relative_to(REPO_ROOT)), "runs": len(rows),
        "failed_runs": sum(1 for r in rows if int(r["status"]) != 0),
        "total_wall_s": round(sum(float(r["wall_s"]) for r in rows), 3),
        "total_user_sys_cpu_s": round(sum(float(r["user_sys_cpu_s"]) for r in rows), 3),
        "max_rss_kib": max((int(r["max_rss_kib"]) for r in rows), default=None),
        "first": rows[0]["timestamp"] if rows else None, "last": rows[-1]["timestamp"] if rows else None,
        "by_label": by_label,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="K-Dyna dev-cost ledger")
    ap.add_argument("--seeds", default="", help="comma-separated seeds the wrapped command uses")
    ap.add_argument("--label", default="", help="short label (e.g. unit-tests, dev-run, profile, diagnostic)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.summary:
        print(json.dumps(summary(), indent=1, sort_keys=True))
        return
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        raise SystemExit("no command given")
    sys.exit(run(cmd, a.seeds, a.label))


if __name__ == "__main__":
    main()
