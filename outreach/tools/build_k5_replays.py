"""Export all active outcome-ranked K.5 transfer episodes."""

import argparse
import json
from pathlib import Path

from experiments import phase_k3_worlds as grid
from experiments.phase_k5_gate import ROLE_NAMES, expensive_events, interaction
from experiments.phase_k5_worlds import PerceptionRun

SEEDS = (791, 801, 802, 803, 804)
REVISION = "5253f69fc6d74e64667f62afebb93f1e971101ff"
EPISODE_FIELDS = ("solved", "steps", "wrong_tries", "interaction", "attempts", "expenses")


def frame(world):
    items = {ROLE_NAMES[role]: item.pos for role, item in zip(world.roles, world.items, strict=True)}
    return {
        "position": world.pos.tolist(),
        "heading": grid.DIRS[world.ori].tolist(),
        "items": items,
        "door_open": world.doors[0].state == grid.OPEN,
        "carried": ROLE_NAMES[world.roles[world.carry]] if world.carry >= 0 else None,
    }


def replay_grid(run, layout, episode):
    world = run.transfer(layout)
    frames = [frame(world)]
    attempts = []
    expenses = []
    for step, (raw, *_) in enumerate(episode["agent_trace"], start=1):
        if world.done():
            raise ValueError(f"Seed {run.seed}, layout {layout} ended early at step {world.steps}")
        action = world.canon_of_raw(raw)
        target = interaction(world, action)
        old_pos, carried = world.pos.copy(), world.carry
        world.step(action)
        if action == grid.G_PICK and target >= 0:
            attempts.append({
                "step": step,
                "target": ROLE_NAMES[world.roles[target]],
                "success": carried < 0 and world.carry == target,
            })
        expenses.extend(
            {"step": step, "event": event, "target": ROLE_NAMES[world.roles[carried]]}
            for event in expensive_events(world, action, old_pos, carried)
        )
        frames.append(frame(world))
    if (not world.done() or world.steps != episode["steps"] or world.solved() != episode["solved"]
            or attempts != episode["attempts"] or expenses != episode["expenses"]):
        raise ValueError(f"Grid replay differs from the receipt for seed {run.seed}, layout {layout}")
    return {
        "walls": world.lay.walls.tolist(),
        "door": world.doors[0].pos,
        "goal": world.lay.goal,
        "frames": frames,
    }


def export(receipts):
    episodes = []
    for seed in SEEDS:
        receipt = json.loads((receipts / f"{seed}.json").read_text())
        if receipt["revision"] != REVISION or receipt["seed"] != seed:
            raise ValueError(f"Unexpected receipt provenance for seed {seed}")
        recorded = receipt["policies"]["outcome"]["arms"]["active"]["free"]
        if len(recorded) != 4:
            raise ValueError(f"Expected four recorded layouts for seed {seed}")
        run = PerceptionRun(seed)
        for layout, episode in enumerate(recorded):
            episodes.append({
                "seed": seed,
                "layout": layout,
                **{name: episode[name] for name in EPISODE_FIELDS},
                "grid": replay_grid(run, layout, episode),
            })
    return {"revision": REVISION, "policy": "Outcome-ranked", "episodes": episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.receipts), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
