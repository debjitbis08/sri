"""Record every K.8 execution, including failures and pre-freeze probes, in a dedicated JSONL ledger."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "runs/phase_k8/cost-ledger.jsonl"
R1_CONTRACT = ROOT / "docs/phase-k8-r1-world-gate-contract.md"
R2_CONTRACT = ROOT / "docs/phase-k8-r2-world-gate-contract.md"
GATE_SEED = 843
K6_GATE_SEED = 821
K5_GATE_SEED = 791
DEVELOPMENT_SEEDS = (844, 845, 846, 847)
SMOKE_SEED = 848


def metadata():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    versions = {}
    for name in ("numpy", "scipy", "torch", "spacy"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    sources = {}
    for directory in ("experiments", "tests", "src", "docs"):
        pattern = "*.py" if directory != "docs" else "phase-k8-*.md"
        for path in sorted((ROOT / directory).rglob(pattern)):
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "revision": git("rev-parse", "HEAD").decode().strip(),
        "dirty": bool(git("status", "--porcelain")),
        "source_sha256": sources,
        "r1_contract_sha256": hashlib.sha256(R1_CONTRACT.read_bytes()).hexdigest() if R1_CONTRACT.exists() else None,
        "r2_contract_sha256": hashlib.sha256(R2_CONTRACT.read_bytes()).hexdigest() if R2_CONTRACT.exists() else None,
        "python": sys.version,
        "libraries": versions,
        "os": platform.platform(),
        "cpu": next(
            (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")),
            platform.machine(),
        ),
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "device": "CPU",
        "workers": 1,
        "threads": 1,
        "seed_policy": (
            "843 K.8 R1/R2 gate (821 K.6 / 791 K.5 artifacts); "
            "dev 844-847; smoke 848; confirm 849-853 unburned"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--seed",
        type=int,
        choices=(GATE_SEED, K6_GATE_SEED, K5_GATE_SEED, *DEVELOPMENT_SEEDS, SMOKE_SEED),
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command after --")
    record = metadata()
    record.update(label=args.label, command=command, seed=args.seed, timestamp=time.time())
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    status = 130
    try:
        status = subprocess.run(command, env=env, cwd=ROOT).returncode
    except OSError as exc:
        status = 127
        record["error"] = str(exc)
    finally:
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        record.update(
            wall_s=time.perf_counter() - start,
            status=status,
            cpu_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
            peak_child_rss_kib=after.ru_maxrss,
        )
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"K.8 ledger | {args.label} | {record['wall_s']:.3f}s | exit {status}", flush=True)
        timing_path = env.get("K8_VALIDATION_TIMING")
        if timing_path:
            Path(timing_path).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
