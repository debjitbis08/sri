"""Single-factor K.5 free-layout replay on the same seed-791 preparation."""
import argparse

from experiments import phase_k5_agent as K5, phase_k5_curiosity as KC
from experiments import phase_k5_gate as gate, phase_k5_outcome_curiosity as O
from experiments.phase_k5_validation import write
from experiments.phase_k6_eval import OUTPUT, make_agent
from src.phase_k5_core import curiosity as C, evidence as E
from src.phase_k6_core import outcome_curiosity as OC


class FactorAgent:
    @staticmethod
    def build(seed, curiosity_steps, factors):
        agent = make_agent(seed, curiosity_steps=curiosity_steps)
        original = agent.begin_state

        def begin():
            original()
            if not factors[0]:
                agent.ep = E.Episode(agent.model.width)

        original_explore = agent.explore_plans

        def explore(p, *args):
            if agent.plan_curiosity is None:
                agent.plan_curiosity = OC.OutcomePlans(int(p.budget), agent.curiosity_steps, *factors[1:])
            return original_explore(p, *args)

        agent.begin_state = begin
        agent.explore_plans = explore
        return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factor", choices=("baseline", "fix1", "fix2", "fix3", "combined"))
    args = parser.parse_args()
    factors = (args.factor == "combined",) * 3 if args.factor in ("combined", "baseline") else tuple(
        args.factor == f"fix{i}" for i in range(1, 4))
    runtime = {"phases": {}}
    run, blob, _, _ = K5.prepare_evaluation(runtime, seed=791)
    original = K5.core
    options = {"curiosity_steps": KC.BUDGET, "curiosity_policy": C.OUTCOME}
    results = {}
    try:
        K5.core = lambda seed, curiosity_steps, **_: FactorAgent.build(seed, curiosity_steps, factors)
        for label, mode in (K5.ARMS[0], K5.ARMS[-1]):
            results[label] = records = []
            for layout in range(4):
                row, _ = K5.eval_episode(
                    runtime, f"{label}_{layout}", blob, mode,
                    lambda client: gate.free_episode(run.transfer(layout), client,
                                                     permuted=run.transfer(layout, permuted=True)),
                    config=options, inspect_episode=O.describe, seed=791)
                records.append(row)
                print(args.factor, label, layout, row["solved"], row["curiosity"]["outcome_work"], flush=True)
    finally:
        K5.core = original
        write(OUTPUT / f"ablation-791-{args.factor}.json", {"seed": 791, "arms": results, "factors": factors})
        write(OUTPUT / f"ablation-791-{args.factor}-runtime.json", runtime)


if __name__ == "__main__":
    main()
