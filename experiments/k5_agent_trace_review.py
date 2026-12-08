"""Replay recorded raw actions on the frozen gate fixtures for diagnosis."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.phase_k5_worlds import PerceptionRun, SEED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    data = json.loads(args.receipt.read_text())
    if data["seed"] != SEED:
        parser.error("trace review is limited to the frozen gate seed")
    run = PerceptionRun()
    for name, arm in data["arms"].items():
        for layout, episode in enumerate(arm["free"]):
            world = run.transfer(layout)
            trace = []
            for raw, mode, target, options, rejected, binding, outcome in episode["agent_trace"]:
                start = (*map(int, world.pos), world.ori)
                action = world.canon_of_raw(raw)
                world.step(action)
                end = (*map(int, world.pos), world.ori)
                trace.append((start, action, end, mode, target, options))
            common = Counter((a, b, c) for a, b, c, *_ in trace).most_common(4)
            print(json.dumps({"arm": name, "layout": layout, "common_pose_transitions": common,
                              "last_steps": trace[-8:], "solved": world.solved()}))


if __name__ == "__main__":
    main()
