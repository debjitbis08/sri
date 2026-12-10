"""Trace held-item acquisition and expensive errors in the frozen 821 grounding arm."""
import argparse

import numpy as np

from experiments import phase_k6_eval as E
from experiments import phase_k6_worlds as W
from src.phase_k5_core.evidence import held_id, intrinsic


def trace_case(run, blob, layout, target, verbose):
    agent = E.clone_agent(run.seed, blob, E.ARMS[0])
    world = run.world_b2(layout, target, 900 + 4 * (target - 1) + layout)
    original = world.step
    traces = []

    def step(raw):
        before = world.carry
        errors = world.expensive_errors
        action = world._canon_action(raw)
        result = original(raw)
        if verbose or world.carry != before or world.expensive_errors != errors:
            _, _, _, percept = agent.base.pre
            fit = agent.ep.read(percept, agent.frame, agent.model, True, agent.guard)
            item_fit = dict(zip(map(int, percept.ids), map(float, fit)))
            carried = held_id(percept)
            state = intrinsic(percept)
            evidence = agent.ep.matches(carried, state[percept.carry], agent.guard) if carried >= 0 else []
            traces.append({"step": world.steps, "action": action, "role_before":
                           int(world.roles[before]) if before >= 0 else -1,
                           "role_after": int(world.roles[world.carry]) if world.carry >= 0 else -1,
                           "fit": [round(item_fit[int(eid)], 5) for eid in world.item_ids],
                           "held_evidence": list(map(int, evidence)), "event": world.last_event,
                           "new_expensive": world.expensive_errors - errors,
                           "evidence_by_item": [
                               agent.ep.matches(eid, state[int(np.searchsorted(percept.ids, eid))],
                                                agent.guard).tolist() for eid in world.item_ids],
                           "pose": percept.pos[percept.f].tolist(),
                           "trace": agent.trace[-1].tolist()})
        return result

    world.step = step
    result = E.b2_episode(world, agent)
    print(result["episode_key"], result["solved"], result["expensive_errors"], flush=True)
    for row in traces:
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=int, choices=range(4))
    args = parser.parse_args()
    run = W.K6Run(821)
    counter, _, _ = E.train_world_a(run)
    blob, _ = E.shared_checkpoint(run, counter, {"phases": {}})
    agent = E.clone_agent(run.seed, blob, E.ARMS[0])
    E.calibrate_b2(run, agent)
    blob = agent.export_k6()
    if args.layout is None:
        for target in (1, 2):
            for layout in range(4):
                trace_case(run, blob, layout, target, False)
    else:
        trace_case(run, blob, args.layout, 1, True)


if __name__ == "__main__":
    main()
