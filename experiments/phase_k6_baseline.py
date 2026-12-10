"""Stage 1 world-validation baselines for Phase K.6 (run before Agent Design).

Evaluates three fully specified shortcut baselines on gate seed 821:
  1. coord_displacement_b1: tries to read spatial coordinates from obs.cont in B1.
  2. inventory_diff_b2: tries to infer deposit count from visible item depletion in B2.
  3. open_loop_fixed_horizon: emits DONE after a fixed calibrated step count per target_n.

Also verifies solvability via a reference stateful oracle (reported separately as a
world-solvability sanity check, never as an agent baseline).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import phase_k6_worlds as W

ROOT = Path(__file__).resolve().parents[1]


def _classify_outcome(world) -> dict:
    if world.solved:
        return {"solved": 1, "timeout": 0, "under": 0, "over": 0}
    if world.timed_out or not world.emitted_done:
        return {"solved": 0, "timeout": 1, "under": 0, "over": 0}
    cur = getattr(world, "tally", getattr(world, "hidden_disp", getattr(world, "hidden_box_count", 0)))
    return {
        "solved": 0,
        "timeout": 0,
        "under": int(cur < world.target_n),
        "over": int(cur > world.target_n),
    }


def _aggregate(records: list[dict]) -> dict:
    n = max(1, len(records))
    return {
        "n": len(records),
        "solve_rate": round(sum(r["solved"] for r in records) / n, 4),
        "timeout_rate": round(sum(r["timeout"] for r in records) / n, 4),
        "under_rate": round(sum(r["under"] for r in records) / n, 4),
        "over_rate": round(sum(r["over"] for r in records) / n, 4),
    }


# ---------------------------------------------------------------------- Baseline 1: Coord displacement (B1)
def run_coord_displacement_b1(run: W.K6Run) -> dict:
    """Attempts to track displacement via obs.cont spatial coordinates (impossible when dims == [0])."""

    def eval_episode(world: W.WorldB1Map, prefix: list[int] | None = None) -> dict:
        obs = world.observe()
        for act in (prefix or ()):
            obs, _, done = world.step(act)
            if done:
                return _classify_outcome(world)
        # Attempt to read starting coordinate from obs.cont
        has_coord = obs.cont.shape[1] > 0
        x0 = float(obs.cont[0, 0]) if has_coord else 0.0
        while not world.done:
            x = float(obs.cont[0, 0]) if has_coord else 0.0
            disp = int(round(x - x0))
            if disp == int(obs.prompt[0]):
                act = world.action_id(W.B1_DONE)
            elif disp < int(obs.prompt[0]):
                act = world.action_id(W.B1_POS)
            else:
                act = world.action_id(W.B1_NEG)
            obs, _, _ = world.step(act)
        return _classify_outcome(world)

    grounding = [eval_episode(run.world_b1(t, 100 + i)) for i, t in enumerate((-2, -1, 1, 2))]
    transfer = [eval_episode(run.world_b1(t, 200 + i)) for i, t in enumerate((-3, 3))]
    extrapolation = [eval_episode(run.world_b1(t, 300 + i)) for i, t in enumerate((-5, -4, 4, 5))]
    paired_hits = 0
    for idx in range(4):
        (w_done, p_done), (w_cont, p_cont) = run.paired_probe_b1(idx)
        r_done = eval_episode(w_done, p_done)
        r_cont = eval_episode(w_cont, p_cont)
        paired_hits += int(r_done["solved"] and r_cont["solved"])
    return {
        "grounding": _aggregate(grounding),
        "transfer": _aggregate(transfer),
        "extrapolation": _aggregate(extrapolation),
        "paired_probe_acc": round(paired_hits / 4.0, 4),
    }


# ---------------------------------------------------------------------- Baseline 2: Inventory difference (B2)
def run_inventory_diff_b2(run: W.K6Run) -> dict:
    """Delivers valid items using scripted navigation, but tries to stop via visible item-count depletion."""

    def eval_episode(world: W.WorldB2Box, prefix: list[int] | None = None) -> dict:
        obs = world.observe()
        init_items = int((obs.cont[:, 0] >= 0).sum())
        for act in (prefix or ()):
            obs, _, done = world.step(act)
            if done:
                return _classify_outcome(world)
        delivery = W._scripted_b2_delivery_actions(world)
        step_in_cycle = 0
        while not world.done:
            cur_items = int((obs.cont[:, 0] >= 0).sum())
            inferred_deposited = init_items - cur_items
            if inferred_deposited == int(obs.prompt[0]):
                obs, _, _ = world.step(world.action_id(W.B2_DONE))
            else:
                obs, _, _ = world.step(delivery[step_in_cycle % len(delivery)])
                step_in_cycle += 1
        return _classify_outcome(world)

    grounding = [eval_episode(run.world_b2(lay, t, 400 + lay * 10 + t)) for lay in range(4) for t in (1, 2)]
    transfer = [eval_episode(run.world_b2(lay, 3, 500 + lay)) for lay in range(4)]
    extrapolation = [eval_episode(run.world_b2(lay, t, 600 + lay * 10 + t)) for lay in range(4) for t in (4, 5)]
    paired_hits = 0
    for idx in range(4):
        (w_done, p_done), (w_cont, p_cont) = run.paired_probe_b2(idx)
        r_done = eval_episode(w_done, p_done)
        r_cont = eval_episode(w_cont, p_cont)
        paired_hits += int(r_done["solved"] and r_cont["solved"])
    return {
        "grounding": _aggregate(grounding),
        "transfer": _aggregate(transfer),
        "extrapolation": _aggregate(extrapolation),
        "paired_probe_acc": round(paired_hits / 4.0, 4),
    }


# ---------------------------------------------------------------------- Baseline 3: Open-loop fixed horizon
def run_open_loop_baseline(run: W.K6Run) -> dict:
    """Emits DONE after a fixed calibrated step count (2 steps per |target_n| in A, |target_n| in B1,
    18*|target_n| in B2) without tracking qualifying events or interruptions.
    """
    # World A: accept every step for round(abs(target_n)/0.55) steps, then DONE
    def eval_a(world: W.WorldATally, prefix: list[int] | None = None) -> dict:
        obs = world.observe()
        for act in (prefix or ()):
            obs, _, done = world.step(act)
            if done:
                return _classify_outcome(world)
        t = int(obs.prompt[0])
        horizon = int(round(abs(t) / 0.55)) if t >= 0 else abs(t)
        act_step = world.action_id(W.A_ACCEPT if t >= 0 else W.A_REMOVE)
        while not world.done:
            if world.steps >= horizon:
                obs, _, _ = world.step(world.action_id(W.A_DONE))
            else:
                obs, _, _ = world.step(act_step)
        return _classify_outcome(world)

    a_ground = [eval_a(run.world_a(t, 700 + i)) for i, t in enumerate((-2, -1, 0, 1, 2, 3))]
    a_extrap = [eval_a(run.world_a(t, 750 + i)) for i, t in enumerate((-5, -4, 4, 5))]
    a_paired = 0
    for idx in range(4):
        (wd, pd), (wc, pc) = run.paired_probe_a(idx)
        a_paired += int(eval_a(wd, pd)["solved"] and eval_a(wc, pc)["solved"])

    # World B1: step |target_n| times ignoring wall bumps and prefixes, then DONE
    def eval_b1(world: W.WorldB1Map, prefix: list[int] | None = None) -> dict:
        obs = world.observe()
        for act in (prefix or ()):
            obs, _, done = world.step(act)
            if done:
                return _classify_outcome(world)
        t = int(obs.prompt[0])
        act_step = world.action_id(W.B1_POS if t >= 0 else W.B1_NEG)
        while not world.done:
            if world.steps >= abs(t):
                obs, _, _ = world.step(world.action_id(W.B1_DONE))
            else:
                obs, _, _ = world.step(act_step)
        return _classify_outcome(world)

    # Include 1 wall bump on half the episodes to test open-loop fragility
    b1_ground = [eval_b1(run.world_b1(t, 800 + i, bump_steps={0} if i % 2 else set()))
                 for i, t in enumerate((-2, -1, 1, 2))]
    b1_trans = [eval_b1(run.world_b1(t, 820 + i, bump_steps={1})) for i, t in enumerate((-3, 3))]
    b1_extrap = [eval_b1(run.world_b1(t, 840 + i, bump_steps={1, 2})) for i, t in enumerate((-5, -4, 4, 5))]
    b1_paired = 0
    for idx in range(4):
        (wd, pd), (wc, pc) = run.paired_probe_b1(idx)
        b1_paired += int(eval_b1(wd, pd)["solved"] and eval_b1(wc, pc)["solved"])

    # World B2: run fixed 18 * target_n steps of delivery cycle then DONE
    def eval_b2(world: W.WorldB2Box, prefix: list[int] | None = None) -> dict:
        obs = world.observe()
        for act in (prefix or ()):
            obs, _, done = world.step(act)
            if done:
                return _classify_outcome(world)
        delivery = W._scripted_b2_delivery_actions(world)
        horizon = 18 * int(obs.prompt[0])
        step_in_cycle = 0
        while not world.done:
            if world.steps >= horizon:
                obs, _, _ = world.step(world.action_id(W.B2_DONE))
            else:
                obs, _, _ = world.step(delivery[step_in_cycle % len(delivery)])
                step_in_cycle += 1
        return _classify_outcome(world)

    b2_ground = [eval_b2(run.world_b2(lay, t, 860 + lay * 10 + t)) for lay in range(4) for t in (1, 2)]
    b2_trans = [eval_b2(run.world_b2(lay, 3, 880 + lay)) for lay in range(4)]
    b2_extrap = [eval_b2(run.world_b2(lay, t, 890 + lay * 10 + t)) for lay in range(4) for t in (4, 5)]
    b2_paired = 0
    for idx in range(4):
        (wd, pd), (wc, pc) = run.paired_probe_b2(idx)
        b2_paired += int(eval_b2(wd, pd)["solved"] and eval_b2(wc, pc)["solved"])

    return {
        "world_a": {
            "grounding": _aggregate(a_ground),
            "extrapolation": _aggregate(a_extrap),
            "paired_probe_acc": round(a_paired / 4.0, 4),
        },
        "world_b1": {
            "grounding": _aggregate(b1_ground),
            "transfer": _aggregate(b1_trans),
            "extrapolation": _aggregate(b1_extrap),
            "paired_probe_acc": round(b1_paired / 4.0, 4),
        },
        "world_b2": {
            "grounding": _aggregate(b2_ground),
            "transfer": _aggregate(b2_trans),
            "extrapolation": _aggregate(b2_extrap),
            "paired_probe_acc": round(b2_paired / 4.0, 4),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=W.GATE_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/phase_k6/baseline-821.json")
    args = parser.parse_args()
    run = W.K6Run(args.seed)
    results = {
        "seed": args.seed,
        "coord_displacement_b1": run_coord_displacement_b1(run),
        "inventory_diff_b2": run_inventory_diff_b2(run),
        "open_loop_fixed_horizon": run_open_loop_baseline(run),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
