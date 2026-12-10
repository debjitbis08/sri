import numpy as np

from .executor import K8ClauseExecutor
from .model import K8LanguageCore


def make_core(counter_params, seed=0):
    core = K8LanguageCore(seed=seed)
    core.set_k6_counter(counter_params)
    return core


def run_clauses_on_world(world, counter_params, clauses, return_actions=False):
    ex = K8ClauseExecutor(counter_params)
    obs = world.obs()
    ex.begin(obs.acts, obs.disc, clauses)
    steps = 0
    actions = []
    while not world.done:
        act = ex.next_action()
        obs = world.step(act)
        steps += 1
        if return_actions:
            actions.append(int(act))
        if not world.done:
            ex.observe(obs.disc)
    if return_actions:
        return int(world.solved), steps, tuple(actions)
    return int(world.solved), steps
