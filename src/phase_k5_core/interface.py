"""Object perimeter for numeric K.5 policy calls."""

import numpy as np

from src.phase_k4_core import api as API
from .agent import OFF, STAT_READOUTS


class Client:
    def __init__(self, agent):
        self.agent = agent

    def begin(self):
        self.agent.begin()

    def end(self):
        self.agent.end()

    def select(self, obs):
        raw = self.agent.base.select(obs)
        return self.agent.choose(raw, np.asarray(obs.feat, dtype=np.float64))

    def force(self, raw):
        self.agent.force(raw)
        self.probe_pre_fit = self.agent.probe_pre_fit
        self.probe_pre_carry = self.agent.probe_pre_carry

    def observe(self, obs):
        ag = self.agent
        post = API.perceive(*API.IO.encode(obs), pos_scale=float(ag.base.pos_scale[ag.base.scope]))
        ag.transition(post, np.asarray(obs.load, dtype=np.float64))
        ag.base.observe(obs)
        ag.after_observe()

    def scores(self, obs, *, masked=False, carriability=False):
        # The visual fit has no opaque-code term. Intrinsic observations
        # still locate the current scene's episode-local evidence.
        ag = self.agent
        p = API.perceive(*API.IO.encode(obs))
        ag.stats[STAT_READOUTS] += 1
        return ag.ep.read(p, obs.feat, ag.model, ag.mode != OFF, ag.guard, carriability)
