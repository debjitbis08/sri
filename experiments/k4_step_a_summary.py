"""Verify Phase K.4 Step (a) receipts without running a curriculum."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from experiments.phase_k4_step_a import ARMS, OUT_DIR
from src.general_core import compute_core_sha256


def verify(seed: int, revision: str, core_sha256: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    errors = []
    with gzip.open(OUT_DIR / f"step-a-{seed}.json.gz", "rt", encoding="utf-8") as f:
        scientific = json.load(f)
    runtime = json.loads((OUT_DIR / f"step-a-{seed}-runtime.json").read_text(encoding="utf-8"))
    baseline = json.loads((OUT_DIR / "step-a-801-runtime.json").read_text(encoding="utf-8"))
    if scientific["seed"] != seed or runtime["seed"] != seed:
        errors.append("receipt seed mismatch")
    for field in ("git_at_start", "git_at_end"):
        if runtime[field] != {"revision": revision, "dirty": False}:
            errors.append(f"{field} mismatch: {runtime[field]}")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True):
        errors.append("worktree is dirty")
    if compute_core_sha256(root / "src/phase_k4_core")["core_sha256"] != core_sha256:
        errors.append("current core SHA-256 differs from the pre-run baseline")
    if runtime["workers"] != 6 or runtime["threads_per_worker"] != 1:
        errors.append("worker configuration mismatch")
    source_hashes = {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in baseline["source_hashes"]
    }
    if runtime["source_hashes"] != source_hashes or source_hashes != baseline["source_hashes"]:
        errors.append("runtime source hashes differ from the 801 receipt or worktree")

    arms = scientific["arms"]
    expected_jobs = {f"arm/{arm}" for arm in ARMS} | {"resume/k4_relmatrix_full"}
    if set(arms) != set(ARMS) or set(runtime["job_wall_s"]) != expected_jobs:
        errors.append("unexpected arm or job roster")
    isolation = audits = 0
    for arm, result in arms.items():
        for stage, checks in result["isolation"].items():
            isolation += 1
            for check, passed in checks.items():
                if passed is not True:
                    errors.append(f"{arm} {stage}: isolation {check}={passed!r}")
        for stage, audit in result["audits"].items():
            audits += 1
            if (not 0 < audit["persistent_bytes"] < 5 * 1024 * 1024
                    or audit["within_budget"] is not True or audit["roundtrip_sha_exact"] is not True):
                errors.append(f"{arm} {stage}: checkpoint audit {audit}")
    if (isolation, audits) != (58, 178):
        errors.append(f"expected 58 isolation checks and 178 checkpoint audits, found {isolation} and {audits}")
    resume = scientific["resume"]["k4_relmatrix_full"]
    if any(resume[key] is not True for key in ("episodes_equal", "pi07_bytes_equal", "passed")):
        errors.append(f"resume mismatch: {resume}")
    if errors:
        raise SystemExit("\n".join(errors))
    return {"seed": seed, "revision": revision, "core_sha256": core_sha256, "arms": len(arms),
            "isolation_passed": isolation, "checkpoint_audits_passed": audits, "resume": resume}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(802, 803, 804))
    parser.add_argument("revision")
    parser.add_argument("core_sha256")
    args = parser.parse_args()
    print(json.dumps(verify(args.seed, args.revision, args.core_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
