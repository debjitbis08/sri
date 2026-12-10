import numpy as np

from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, stop


class K8ClauseExecutor:
    def __init__(self, counter_params):
        self.counter_params = np.array(counter_params, dtype=np.float64, copy=True)
        self.clause_idx = 0
        self.value = 0.0
        self.done_act = -1
        self.k_exec = -1
        self.no_exec_code = -1
        self.goal = np.zeros((0, 2), dtype=np.int64)
        self.active_count = 0

    def begin(self, obs_acts, obs_disc, goal):
        done_rows = np.flatnonzero(obs_acts[:, 2] == 1)
        self.done_act = int(obs_acts[done_rows[0], 0])
        self.k_exec = int(obs_disc[0, 1])
        self.no_exec_code = int(obs_disc[0, 2])
        self.goal = np.array(goal, dtype=np.int64, copy=True)
        if self.goal.ndim != 2 or self.goal.shape[1] != 2:
            self.goal = np.zeros((0, 2), dtype=np.int64)
        self.clause_idx = 0
        self.value = 0.0
        self.active_count = 0
        for i in range(self.goal.shape[0]):
            if int(self.goal[i, 0]) >= 0 and int(self.goal[i, 1]) > 0:
                self.active_count = i + 1

    def next_action(self):
        while self.clause_idx < self.active_count:
            act_id = int(self.goal[self.clause_idx, 0])
            target_n = int(self.goal[self.clause_idx, 1])
            if act_id < 0 or target_n <= 0:
                self.clause_idx += 1
                self.value = 0.0
                continue
            if stop(self.counter_params, self.value, float(target_n)):
                self.clause_idx += 1
                self.value = 0.0
                continue
            return act_id
        return self.done_act

    def observe(self, obs_disc):
        if self.clause_idx >= self.active_count:
            return
        rows = np.flatnonzero(obs_disc[:, 1] == self.k_exec)
        succeeded = int(obs_disc[rows[0], 2] != self.no_exec_code) if rows.size > 0 else 0
        evt = EVT_INC if succeeded == 1 else EVT_NULL
        self.value = float(advance(self.counter_params, self.value, EVENTS[evt]))
        if succeeded == 0:
            self.clause_idx = self.active_count
