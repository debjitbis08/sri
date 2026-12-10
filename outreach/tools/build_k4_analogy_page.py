"""Regenerate the analogy page's browser bundle, its deterministic seed-791 trace, and recorded development-seed runs."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys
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


# Development seed shown as an extra recorded run. 801 was the tuning seed; 805-810 are reserved and never used here.
EXTRA_SEEDS = (801,)
# Development seeds recorded with --dev-seeds (presentation only; the G-K4-1 fixture does not pass on them).
DEV_SEEDS = (802, 803, 804)


def prepare(seed):
    """The gate's checkpoint preparation for one seed."""
    schema = demo.source_schema(seed)
    agent = gates._agent(seed)
    gates._teach_s1(agent, seed)
    for run in range(3):
        rng = np.random.default_rng([seed, 102, run])
        world = gates._two_room_fast(schema, rng, max_steps=64)
        gates.K3R._her_trajectory(agent, world, np.random.default_rng([seed, 103, run]), True, 64)
    return schema, agent.export_persistent_state()


def run_demo_recording_crash(checkpoint, seed):
    """demo.run_demo, except that an exception in an episode's end-of-episode update is recorded instead of raised.
    The steps of that episode are complete; the agent's state after the failed update is not trusted, so later
    episodes are not run. Without an exception the result equals demo.run_demo."""
    agent = demo.PhaseK4Agent(demo.Config(seed=seed))
    agent.import_persistent_state(checkpoint)
    errors = []
    end_episode = agent.end_episode

    def guarded_end_episode():
        try:
            end_episode()
        except Exception as error:  # noqa: BLE001 - recorded for the page, not handled
            errors.append(f"{type(error).__name__}: {error}")

    agent.end_episode = guarded_end_episode
    schema = demo.source_schema(seed)
    episodes = []
    first = demo.room(schema, np.random.default_rng([seed, 104]), 48)
    episodes.append(demo.record_episode(agent, first, first.observe))
    if not errors:
        key_role = int(np.argmax(agent.bank.beta_hat()[:, demo.analogy.B_ACQ]))
        new, observe = demo.transfer_room(schema, seed)
        episodes.append(demo.record_episode(agent, new, observe, key_role))
    if not errors:
        last = demo.room(schema, np.random.default_rng([seed, 105]), 64)
        episodes.append(demo.record_episode(agent, last, last.observe))
    trace = dict(seed=seed, episodes=episodes)
    if errors:
        trace["crash"] = dict(episode=len(episodes) - 1, error=errors[0])
    return trace


def build_dev(seed):
    """Recorded presentation run on a development seed, checked against the G-K4-1 fixture where that completes."""
    schema, checkpoint = prepare(seed)
    trace = run_demo_recording_crash(checkpoint, seed)
    try:
        gate = gates.gate_k4_1(seed, checkpoint, schema)
    except Exception as error:  # noqa: BLE001
        gate = dict(passed=False, crash=f"{type(error).__name__}: {error}")
    episodes = trace["episodes"]
    if "crash" in gate:
        if "crash" not in trace or trace["crash"]["error"] != gate["crash"]:
            raise RuntimeError("Presentation run and gate fixture fail differently")
    else:
        for scene, result in ((episodes[0], gate["domain_a_pre"]), (episodes[2], gate["domain_a_post"])):
            if len(scene["frames"]) - 1 != result["steps"] or scene["solved"] != bool(result["solved"]):
                raise RuntimeError("Presentation and gate familiar-room runs differ")
        if episodes[1]["solved"] != bool(gate["domain_b_solved"]):
            raise RuntimeError("Presentation and gate lookalike-room outcomes differ")
    trace["gate"] = gate
    trace["checkpointSha256"] = hashlib.sha256(checkpoint).hexdigest()
    return trace


def build(seed):
    """The gate's checkpoint preparation and the three presentation episodes for one seed, checked against G-K4-1."""
    schema, checkpoint = prepare(seed)
    trace = demo.run_demo(checkpoint, seed)

    # Check the presentation fixtures against the original gate on the same state.
    gate = gates.gate_k4_1(seed, checkpoint, schema)
    episodes = trace["episodes"]
    for scene, result in ((episodes[0], gate["domain_a_pre"]), (episodes[2], gate["domain_a_post"])):
        if len(scene["frames"]) - 1 != result["steps"] or scene["solved"] != bool(result["solved"]):
            raise RuntimeError("Presentation and gate familiar-room runs differ")
    if episodes[1]["solved"] != bool(gate["domain_b_solved"]):
        raise RuntimeError("Presentation and gate lookalike-room outcomes differ")
    trace["gate"] = gate
    trace["checkpointSha256"] = hashlib.sha256(checkpoint).hexdigest()
    return trace, checkpoint


def main():
    if "--dev-seeds" in sys.argv[1:]:
        for seed in DEV_SEEDS:
            trace = build_dev(seed)
            (PAGE / f"replay-{seed}.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n",
                                                       encoding="utf-8")
            print("Seed", seed, "gate passed", trace["gate"]["passed"], "crash", trace.get("crash"),
                  "solved", [e["solved"] for e in trace["episodes"]],
                  "steps", [len(e["frames"]) - 1 for e in trace["episodes"]])
        return
    seed = demo.SEED
    trace, checkpoint = build(seed)
    episodes = trace["episodes"]
    if not trace["gate"]["passed"] or not all(e["solved"] for e in episodes):
        raise RuntimeError("The gate and all three presentation runs must solve")
    scores = [frame["scores"] for frame in episodes[1]["frames"]]
    if any(not any(row[i] is not None for row in scores) for i in range(3)):
        raise RuntimeError("Missing transfer telemetry for a candidate object")
    (PAGE / "replay.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")
    for extra in EXTRA_SEEDS:
        other, _ = build(extra)
        (PAGE / f"replay-{extra}.json").write_text(json.dumps(other, separators=(",", ":")) + "\n", encoding="utf-8")
        print("Seed", extra, "gate passed", other["gate"]["passed"], "solved", [e["solved"] for e in other["episodes"]],
              "steps", [len(e["frames"]) - 1 for e in other["episodes"]])

    with zipfile.ZipFile(PAGE / "runtime.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in CORE + ADAPTER:
            name = path.relative_to(ROOT).as_posix()
            archive.writestr(zipfile.ZipInfo(name), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    (PAGE / "checkpoint.pi07.gz").write_bytes(gzip.compress(checkpoint, mtime=0))
    print("Gate", seed, "steps by scene", [len(e["frames"]) - 1 for e in episodes],
          "checkpoint", trace["checkpointSha256"])


if __name__ == "__main__":
    main()
