"""Phase K.7 validation & smoke runner (L1 + L2 + L3a + L3b + feedback curriculum).

- --mode dev: authorizes gate seed 832 and development seeds 833-836.
- --mode smoke: authorizes smoke seed 837 ONLY on a clean git commit, records
  source SHA-256 locks and process metadata, writes deterministic scientific
  and separate runtime receipts, and exits non-zero if any gate fails.
- Confirmation seeds 838-842 are never accepted by this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from experiments import phase_k7_l1_eval as L1E
from experiments import phase_k7_l1_worlds as L1W
from experiments import phase_k7_m2_eval as M2E

ROOT = Path(__file__).resolve().parents[1]
DEV_SEEDS = (L1W.GATE_SEED, *L1W.DEVELOPMENT_SEEDS)
SMOKE_SEED = L1W.SMOKE_SEED


def _git_info() -> tuple[str, bool]:
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode().strip())
    return rev, dirty


def _core_source_hashes() -> dict[str, str]:
    hashes = {}
    for rel_dir, pat in (
        ("src/phase_k7_core", "*.py"),
        ("experiments", "phase_k7_*.py"),
        ("experiments", "k7_cost_ledger.py"),
    ):
        for p in sorted((ROOT / rel_dir).glob(pat)):
            hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "smoke"), default="dev")
    parser.add_argument("--seed", type=int, required=True, choices=(*DEV_SEEDS, SMOKE_SEED))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime-out", type=Path, required=True)
    parser.add_argument("--process-out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "dev" and args.seed not in DEV_SEEDS:
        parser.error(f"seed {args.seed} is not authorized in --mode dev (allowed: {DEV_SEEDS})")
    if args.mode == "smoke" and args.seed != SMOKE_SEED:
        parser.error(f"seed {args.seed} is not authorized in --mode smoke (allowed: {SMOKE_SEED})")

    rev, dirty = _git_info()
    if args.mode == "smoke" and dirty:
        print("ERROR: --mode smoke requires a clean git working tree (git status must be clean).", file=sys.stderr)
        raise SystemExit(2)

    l1_sci, l1_rt = L1E.run_k7_l1_gate(args.seed)
    m2_sci, m2_rt = M2E.run_k7_m2_gate(args.seed)

    gates = {
        **l1_sci["gates"],
        **m2_sci["gates"],
    }
    all_passed = all(bool(v) for v in gates.values())

    combined_sci = {
        "mode": args.mode,
        "seed": int(args.seed),
        "all_gates_passed": all_passed,
        "gates": gates,
        "l1": l1_sci,
        "m2": m2_sci,
    }
    combined_rt = {
        "mode": args.mode,
        "seed": int(args.seed),
        "revision": rev,
        "dirty": dirty,
        "l1": l1_rt,
        "m2": m2_rt,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined_sci, sort_keys=True, indent=2) + "\n")
    args.runtime_out.parent.mkdir(parents=True, exist_ok=True)
    args.runtime_out.write_text(json.dumps(combined_rt, sort_keys=True, indent=2) + "\n")

    if args.process_out is not None or args.mode == "smoke":
        proc_path = args.process_out or args.out.with_name(f"{args.out.stem}-process.json")
        proc_rec = {
            "mode": args.mode,
            "seed": int(args.seed),
            "revision": rev,
            "dirty": dirty,
            "source_sha256": _core_source_hashes(),
            "all_gates_passed": all_passed,
        }
        proc_path.parent.mkdir(parents=True, exist_ok=True)
        proc_path.write_text(json.dumps(proc_rec, sort_keys=True, indent=2) + "\n")

    print(
        f"mode={args.mode} seed={args.seed} all_passed={all_passed} gates={gates} "
        f"fb_curr_attempts={l1_sci['arms']['T1_feedback_curriculum']['total_attempts']} "
        f"l3b={m2_sci['l3b']['primary_pooled']['post_update_solved']}",
        flush=True,
    )
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
