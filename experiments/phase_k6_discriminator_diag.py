"""Trace observable embodied decisions and evaluator event labels on seed 821."""
from collections import Counter

import numpy as np
from src.phase_k4_core import planner as PL

from experiments import phase_k6_eval as evaluation
from experiments import phase_k6_worlds as W


def main():
    run = W.K6Run(821)
    counter, _, _ = evaluation.train_world_a(run)
    blob, _ = evaluation.shared_checkpoint(run, counter, {"phases": {}})
    agent = evaluation.clone_agent(821, blob, "k6_full_frozen_cnt")
    calibration = evaluation.calibrate_b2(run, agent)
    print("calibration", calibration["eliminated"], calibration["event"], flush=True)
    world = run.world_b2(0, 3, 940)
    original = world.step
    prior_options = agent.contact_options

    def contact_options(*args):
        p, options, active, held, tried, effects, barrier, _ = args
        result = prior_options(*args)
        if 18 <= world.steps <= 40 and held >= 0:
            ctx = agent.base.ctx
            a = int(np.flatnonzero(p.raw_acts == agent.delivery[0])[0])
            target = int(np.flatnonzero(active == agent.recipient_row(p))[0])
            root = agent.base.pre[1]
            proto = root[3][0, target]
            key = PL.ix_key(np.array([a]), np.array([proto]), root[3][0, held:held + 1] + 1)
            print("admission", world.steps + 1, "options", result[0].tolist(),
                  "tried", bool(tried[a]), "fb", bool(agent.base._fb(ctx)[a]),
                  "pair", bool(ctx.forbid_pair[a, proto]), "contact_col", agent.front_col(ctx),
                  "ix_tried", PL._tried_in(ctx, key, PL.lay_key(root, ctx.d, ctx.ne)).tolist(), flush=True)
        return result

    agent.contact_options = contact_options
    tail_calls = Counter()

    def step(raw):
        before = world.carry, world.pos.tolist(), world.ori, world.hidden_box_count
        action = world._canon_action(raw)
        result = original(raw)
        after = world.carry, world.pos.tolist(), world.ori, world.hidden_box_count
        if world.steps > 55:
            tail_calls[action, before[0], tuple(before[1]), before[2]] += 1
        if world.steps <= 55:
            row = agent.trace[-1].tolist() if agent.trace.size else []
            _, _, _, p = agent.base.pre
            seen = agent.ep.matches(p.ids[p.carry], evaluation_features(p)[p.carry],
                                    agent.guard).tolist() if p.carry >= 0 else []
            print(world.steps, action, before, after, row[1:5], seen, "event", world.last_event)
        return result

    from src.phase_k5_core.evidence import intrinsic as evaluation_features
    world.step = step
    record = evaluation.b2_episode(world, agent)
    print("tail calls", sorted(tail_calls.items()))
    print({k: v for k, v in record.items() if k not in ("signatures", "oracle_events")})


if __name__ == "__main__":
    main()
