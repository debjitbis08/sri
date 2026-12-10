from dataclasses import replace

import numpy as np
from src.k6_numeric_runtime import minimize_signed

from src.phase_k4_core.state import CONT_COLS
from src.phase_k5_core.interface import Client as PriorClient



def embodied(obs):
    cont = np.zeros((obs.ids.size, CONT_COLS))
    cont[:, 0] = np.arange(obs.ids.size)
    cont[:, 1] = np.all(obs.cont >= 0, axis=1)
    cont[:, 2:4] = obs.cont
    disc = obs.disc.copy()
    disc[:, 0] = np.searchsorted(obs.ids, disc[:, 0])
    edges = obs.edges.copy()
    edges[:, [0, 2]] = np.searchsorted(obs.ids, edges[:, [0, 2]])
    goals = np.zeros((1, 8))
    goals[0, 0] = -1
    goals[0, 5] = obs.flags[-1]
    flags = np.array([obs.flags[1], obs.flags[0] and not obs.flags[1], 0], dtype=np.int64)
    return replace(obs, focal=np.searchsorted(obs.ids, obs.focal), disc=disc,
                   edges=edges, cont=cont, goals=goals, flags=flags,
                   acts=obs.acts[obs.acts[:, 2] == 0], prompt=obs.prompt)


class EventClient(PriorClient):
    def select(self, obs, *, query=False, reference=False):
        self.agent.feedback_query = query
        target = obs.prompt[0]
        counter = self.agent.counter
        stop = counter.should_stop(target) if reference else self.agent.should_finish(target, query)
        if stop:
            return int(obs.acts[obs.acts[:, 2] == 1, 0][0])
        return self.prepare(obs)

    def prepare(self, obs):
        return super().select(embodied(obs))

    def force(self, raw):
        super().force(raw)
        scope, root, action, percept = self.agent.base.pre
        row = self.agent.facing(percept, root, self.agent.base.ctx, action)
        self.agent.ep.faced = int(percept.ids[row]) if row >= 0 else -1

    def observe(self, obs):
        from src.phase_k4_core import api as API

        agent = self.agent
        obs = embodied(obs)
        post = API.perceive(*API.IO.encode(obs), pos_scale=float(agent.base.pos_scale[agent.base.scope]))
        agent.event_transition(post, np.asarray(obs.load, dtype=np.float64))
        super().observe(obs)
