"""Read-only trace diagnostic for seed 825 B2 calibration episode 1."""

from experiments.phase_k6_eval import b2_episode, clone_agent, shared_checkpoint, train_tally
from experiments.phase_k6_worlds import K6Run
from src.phase_k6_core.counter import Counter
from src.phase_k6_core.grounding import TallyGrounder


def main():
    run = K6Run(825)
    counter = Counter(825)
    train_tally(run.world_a, TallyGrounder(), counter, 825)
    blob, _ = shared_checkpoint(run, counter, {"phases": {}})
    agent = clone_agent(825, blob, "k6_full_frozen_cnt")
    for i, target in enumerate((1, 2)):
        w = run.world_b2(i, target, 300 + i)
        rec = b2_episode(w, agent, calibration=True)
        pc = agent.plan_curiosity
        print(
            f"ep{i} tgt={target} steps={rec['steps']} solved={rec['solved']} "
            f"delivery={agent.delivery.tolist()} pc_left={None if pc is None else pc.left} "
            f"carry={w.carry} pos={w.pos.tolist()} ori={w.ori} "
            f"stats={agent.stats.tolist()}"
        )
        if i == 1:
            print("trace last 15 rows [raw, mode, target, n_opt, rej, _, _]:")
            for row in agent.trace[-15:]:
                print(" ", row.tolist())
            print("trace steps 8..45:")
            for t, row in enumerate(agent.trace[8:45], start=8):
                print(f"  t={t:2d}", row.tolist())


if __name__ == "__main__":
    main()
