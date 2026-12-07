"""Regenerate the analogy page's browser bundle and deterministic seed-791 trace."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from experiments import phase_k4_gates as gates
from outreach.tools import k4_analogy_demo as demo

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "outreach" / "site" / "phase-k4"
CORE = sorted((ROOT / "src" / "phase_k4_core").glob("*.py"))
ADAPTER = [
    ROOT / "experiments" / f"{name}.py"
    for name in ("phase_k2_worlds", "phase_k3_worlds")
] + [Path(demo.__file__)]


def main():
    seed = demo.SEED
    schema = demo.source_schema()
    agent = gates._agent(seed)
    gates._teach_s1(agent, seed)
    for run in range(3):
        rng = np.random.default_rng([seed, 102, run])
        world = gates._two_room_fast(schema, rng, max_steps=64)
        gates.K3R._her_trajectory(agent, world, np.random.default_rng([seed, 103, run]), True, 64)
    checkpoint = agent.export_persistent_state()
    trace = demo.run_demo(checkpoint)

    # Check the presentation fixtures against the original gate on the same state.
    gate = gates.gate_k4_1(seed, checkpoint, schema)
    episodes = trace["episodes"]
    if not gate["passed"] or not all(e["solved"] for e in episodes):
        raise RuntimeError("The gate and all three presentation runs must solve")
    for scene, result in ((episodes[0], gate["domain_a_pre"]), (episodes[2], gate["domain_a_post"])):
        if len(scene["frames"]) - 1 != result["steps"]:
            raise RuntimeError("Presentation and gate step counts differ")
    scores = [frame["scores"] for frame in episodes[1]["frames"]]
    if any(not any(row[i] is not None for row in scores) for i in range(3)):
        raise RuntimeError("Missing transfer telemetry for a candidate object")
    trace["gate"] = gate
    trace["checkpointSha256"] = hashlib.sha256(checkpoint).hexdigest()
    (PAGE / "replay.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")

    with zipfile.ZipFile(PAGE / "runtime.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in CORE + ADAPTER:
            name = path.relative_to(ROOT).as_posix()
            archive.writestr(zipfile.ZipInfo(name), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    (PAGE / "checkpoint.pi07.gz").write_bytes(gzip.compress(checkpoint, mtime=0))
    print("Gate", seed, "steps by scene", [len(e["frames"]) - 1 for e in episodes],
          "checkpoint", trace["checkpointSha256"])


if __name__ == "__main__":
    main()
