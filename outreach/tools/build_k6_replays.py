"""Record selected K.6 development-seed episodes for the outreach replay page.

The exporter repeats the evaluator's own preparation for one development seed:
World A training, the shared familiar-room checkpoint, per-arm B1 and B2
calibration, then the chosen post-calibration episodes. It wraps the
evaluator's ``execute`` so every step's simulator state and the agent's counter
value are recorded. Core and evaluator code are unchanged. Each recorded
episode must reproduce its outcome in the development receipt, or the export
fails.

Run through the K.6 cost ledger, for example:

    python3 -m experiments.k6_cost_ledger --label outreach-k6-replays-822 --seed 822 -- \
        .venv/bin/python -m outreach.tools.build_k6_replays 822 outreach/site/phase-k6/replays-822.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k6_eval as E
from experiments import phase_k6_worlds as W

ROOT = Path(__file__).resolve().parents[2]
ROLE_NAMES = ("key", "fixed", "heavy", "ball")
A_NAMES = ("accept", "remove", "skip", "done")
B1_NAMES = ("step +", "step −", "no-op", "done")
B2_NAMES = ("turn left", "turn right", "forward", "back", "pick up", "drop", "toggle", "no-op", "done")
B2_EVENTS = (None, "deposit", "floor drop", "rejected")
CHECKED = ("solved", "steps", "emitted_done", "expensive_errors", "wrong_tries", "decoy_deliveries")

# (arm, stratum, episode key) per seed; paired probes use stratum "paired_probes" and the pair index.
SELECTION = {
    822: {
        "a": [("interleaved", 0), ("extrapolation", 753)],
        "b1": [("k6_full_frozen_cnt", "extrapolation", 843), ("k6_full_frozen_cnt", "interleaved", 861),
               ("k6_counter_reset", "extrapolation", 843)],
        "b2": [("k6_full_frozen_cnt", "transfer", 941), ("k6_full_frozen_cnt", "extrapolation", 965),
               ("k6_full_frozen_cnt", "extrapolation", 964), ("k6_full_frozen_cnt", "paired_probes", 0),
               ("k6_counter_reset", "transfer", 941), ("k6_appearance_off_b2", "transfer", 940)],
    },
    825: {"a": [], "b1": [], "b2": [("k6_full_frozen_cnt", "transfer", 941)]},
}

RECORDER = {}
_execute = E.execute


def counter_value():
    counter = RECORDER["counter"]
    return float(counter.counter_params[4] * counter.state[0])


def snapshot(world):
    if isinstance(world, W.WorldB2Box):
        items = {ROLE_NAMES[role]: None if world.item_carried[i] else world.item_pos[i].tolist()
                 for i, role in enumerate(world.roles)}
        return {"pos": world.pos.tolist(), "ori": int(world.ori), "items": items,
                "carry": ROLE_NAMES[world.roles[world.carry]] if world.carry >= 0 else None,
                "box": int(world.hidden_box_count), "errors": int(world.expensive_errors),
                "count": counter_value()}
    if isinstance(world, W.WorldB1Map):
        return {"pos": int(world.pos), "disp": int(world.hidden_disp), "count": counter_value()}
    target = bool(world.stream_is_target[world.steps]) if world.steps < len(world.stream_is_target) else None
    return {"tally": int(world.tally), "item_is_target": target, "count": counter_value()}


def recording_execute(world, action):
    if not RECORDER.get("active"):
        return _execute(world, action)
    frames, actions = RECORDER["frames"], RECORDER["actions"]
    frames.append(snapshot(world))
    canon = int(world._canon_action(action))
    obs = _execute(world, action)
    if isinstance(world, W.WorldB2Box):
        actions.append({"action": B2_NAMES[canon], "event": B2_EVENTS[world.last_event]})
    elif isinstance(world, W.WorldB1Map):
        actions.append({"action": B1_NAMES[canon], "moved": bool(world.last_moved)})
    else:
        actions.append({"action": A_NAMES[canon]})
    return obs


E.execute = recording_execute


def record(world, counter, run_episode, prefix_len=0):
    RECORDER.update(frames=[], actions=[], counter=counter, active=True)
    try:
        result = run_episode()
    finally:
        RECORDER["active"] = False
    RECORDER["frames"].append(snapshot(world))
    return {"target": int(world.target_n), "episode_key": int(world.episode_key), "forced_steps": prefix_len,
            "frames": RECORDER["frames"], "actions": RECORDER["actions"],
            "outcome": {k: result[k] for k in (*CHECKED, "timeout", "under", "over") if k in result}}


def check(recorded, expected, label):
    differs = {k: (recorded["outcome"][k], expected[k]) for k in CHECKED
               if k in expected and recorded["outcome"].get(k) != expected[k]}
    if differs:
        raise ValueError(f"{label} differs from the receipt: {differs}")


def episode_in(receipt_block, key):
    return next(e for e in receipt_block["episodes"] if e["episode_key"] == key)


def b2_world(run, stratum, key):
    starts = {"grounding": (900, (1, 2)), "transfer": (940, (3,)), "extrapolation": (960, (4, 5))}
    start, targets = starts[stratum]
    i, layout = divmod(key - start, 4)
    return run.world_b2(layout, targets[i], key)


def export(seed):
    receipt = json.loads((ROOT / f"runs/phase_k6/dev-{seed}.json").read_text())
    run = W.K6Run(seed)
    counter, grounder, training = E.train_world_a(run)
    if training["counter_params"] != receipt["training"]["counter_params"]:
        raise ValueError("World A counter parameters differ from the receipt")
    out = {"seed": seed, "counter_params": training["counter_params"], "world_a": [], "b1": [], "b2": []}

    for stratum, key in SELECTION[seed]["a"]:
        if stratum == "interleaved":
            prefix = (1, 1, -1, -1)
            world = run.world_a(sum(prefix), 770 + key, forced_stream=[1] * len(prefix))
            ordered = (W.A_REMOVE, W.A_SKIP, W.A_ACCEPT)
            ids = [world.action_id(ordered[x + 1]) for x in prefix]
            rec = record(world, counter, lambda: E.a_episode(world, counter, grounder, ids), len(ids))
            expected = receipt["world_a"]["interleaved"]["episodes"][key]
        else:
            targets = (-5, -4, 4, 5)
            world = run.world_a(targets[key - 750], key)
            rec = record(world, counter, lambda: E.a_episode(world, counter, grounder))
            expected = episode_in(receipt["world_a"][stratum], key)
        check(rec, expected, f"World A {stratum} {key}")
        out["world_a"].append(dict(rec, stratum=stratum))

    blob, _ = E.shared_checkpoint(run, counter, {"phases": {}})
    b1_arms = {arm for arm, *_ in SELECTION[seed]["b1"]}
    b1_state = {}
    for arm in sorted(b1_arms):
        agent = E.clone_agent(seed, blob, arm)
        motion, _ = E.motion_calibration(run, agent.counter)
        b1_state[arm] = (agent.counter, motion)
    for arm, stratum, key in SELECTION[seed]["b1"]:
        ctr, motion = b1_state[arm]
        if stratum == "interleaved":
            index = key - 860
            target, steps = ((0, (1, 1, -1)), (1, (-1, 1, 1)), (-1, (1, -1, -1)), (0, (-1, -1, 1)))[index]
            world = run.world_b1(target, key, bump_steps={1})
            ids = [world.action_id(W.B1_POS if s > 0 else W.B1_NEG) for s in steps]
            rec = record(world, ctr, lambda: E.b1_episode(world, ctr, motion, ids), len(ids))
        else:
            targets, bumps = {"extrapolation": ((-5, -4, 4, 5), {1, 2}), "transfer": ((-3, 3), {1})}[stratum]
            start = {"extrapolation": 840, "transfer": 820}[stratum]
            world = run.world_b1(targets[key - start], key, bump_steps=set(bumps))
            rec = record(world, ctr, lambda: E.b1_episode(world, ctr, motion))
        rec.update(arm=arm, stratum=stratum, x0=int(world.x0), length=int(world.corridor_len),
                   bumps=sorted(world.bump_steps))
        check(rec, episode_in(receipt["arms"][arm]["b1"]["strata"][stratum], key), f"B1 {arm} {key}")
        out["b1"].append(rec)

    b2_arms = {arm for arm, *_ in SELECTION[seed]["b2"]}
    for arm in sorted(b2_arms):
        agent = E.clone_agent(seed, blob, arm)
        calibration = E.calibrate_b2(run, agent)
        if calibration["event"] != receipt["arms"][arm]["b2"]["calibration"]["event"]:
            raise ValueError(f"B2 {arm} calibration selected a different event")
        calibrated = agent.export_k6()
        for chosen_arm, stratum, key in SELECTION[seed]["b2"]:
            if chosen_arm != arm:
                continue
            agent.restore_k6(calibrated, agent.mode)
            block = receipt["arms"][arm]["b2"]["strata"][stratum]
            if stratum == "paired_probes":
                pair = []
                for j, (world, prefix) in enumerate(run.paired_probe_b2(key)):
                    agent.restore_k6(calibrated, agent.mode)
                    rec = record(world, agent.counter, lambda: E.b2_episode(world, agent, prefix), len(prefix))
                    check(rec, block["episodes"][2 * key + j], f"B2 {arm} pair {key}.{j}")
                    pair.append(rec)
                rec = {"pair": pair, "target": pair[0]["target"]}
                world = None
            else:
                world = b2_world(run, stratum, key)
                rec = record(world, agent.counter, lambda: E.b2_episode(world, agent))
                check(rec, episode_in(block, key), f"B2 {arm} {key}")
            rec.update(arm=arm, stratum=stratum, event=calibration["event"],
                       eliminated=calibration["eliminated"])
            if world is not None:
                rec["layout"] = int(world.layout)
            out["b2"].append(rec)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=sorted(SELECTION))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = export(args.seed)
    data["walls"] = W.WorldB2Box(W.K6Run(args.seed), 0, 1, 0).walls.T.astype(int).tolist()
    args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
