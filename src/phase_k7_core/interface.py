import numpy as np

from .executor import K7ClauseExecutor
from .model import K7LanguageModel, extract_event_blocks


def run_executor_on_world(world, counter_params, goal):
    ex = K7ClauseExecutor(counter_params)
    obs = world.obs()
    ex.begin(obs.acts, obs.disc, goal)
    while not world.done:
        act = ex.next_action()
        obs = world.step(act)
        if not world.done:
            ex.observe(obs.disc)
    return world.learner_feedback()


def pack_feedback_batch(feedbacks, l_max=8):
    n = len(feedbacks)
    tokens_batch = np.zeros((n, l_max), dtype=np.int64)
    blocks_batch = np.full((n, 2, 2), -1, dtype=np.int64)
    n_blocks = np.zeros(n, dtype=np.int64)
    solved_mask = np.zeros(n, dtype=np.int64)
    for i, fb in enumerate(feedbacks):
        tokens_batch[i] = fb.tokens
        blk, nb = extract_event_blocks(fb.realized_event_trace)
        blocks_batch[i] = blk
        n_blocks[i] = nb
        solved_mask[i] = int(fb.solved)
    return tokens_batch, blocks_batch, n_blocks, solved_mask


def pack_goal_spec_batch(tokens_list, ctrl_goals_list, solved_list, l_max=8):
    n = len(tokens_list)
    tokens_batch = np.zeros((n, l_max), dtype=np.int64)
    blocks_batch = np.full((n, 2, 2), -1, dtype=np.int64)
    n_blocks = np.zeros(n, dtype=np.int64)
    solved_mask = np.zeros(n, dtype=np.int64)
    for i in range(n):
        tokens_batch[i] = tokens_list[i]
        g = ctrl_goals_list[i]
        nb = 0
        for j in range(2):
            if int(g[j, 0]) >= 0 and int(g[j, 1]) > 0:
                blocks_batch[i, nb, 0] = int(g[j, 0])
                blocks_batch[i, nb, 1] = int(g[j, 1])
                nb += 1
        n_blocks[i] = nb
        solved_mask[i] = int(solved_list[i])
    return tokens_batch, blocks_batch, n_blocks, solved_mask


def pack_l2_feedback_batch(feedbacks, l_max=8):
    n = len(feedbacks)
    tokens_batch = np.zeros((n, l_max), dtype=np.int64)
    targets_batch = np.full((n, 4), -1, dtype=np.int64)
    solved_mask = np.zeros(n, dtype=np.int64)
    for i, fb in enumerate(feedbacks):
        tokens_batch[i] = fb.tokens
        targets_batch[i, 0] = int(fb.realized_verb)
        targets_batch[i, 1] = int(fb.realized_count)
        targets_batch[i, 2] = int(fb.realized_shape)
        targets_batch[i, 3] = int(fb.realized_load)
        solved_mask[i] = int(fb.solved)
    return tokens_batch, targets_batch, solved_mask


def make_model(counter_params):
    m = K7LanguageModel()
    m.set_k6_counter(counter_params)
    return m
