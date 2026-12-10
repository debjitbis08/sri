import numpy as np

from src.phase_k5_core.evidence import Episode as PriorEpisode, held_id, intrinsic, row_of


class Episode(PriorEpisode):
    def __init__(self, width):
        super().__init__(width)
        self.faced = -1

    def role_trials(self, action, pre, post, target, acquired, train, model):
        if target < 0 and held_id(pre) >= 0 and self.faced >= 0:
            row = row_of(pre, self.faced)
            if row >= 0 and np.any(self.blockers == self.faced):
                target = row
        super().role_trials(action, pre, post, target, acquired, train, model)
