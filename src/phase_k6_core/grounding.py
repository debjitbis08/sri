import numpy as np

from .counter import EVT_INC, EVT_DEC, EVT_NULL, EVENTS, rollout, stop

N_A_TRAIN = 120
K_B1 = K_B2 = 4
A_TARGETS = (-2, -1, 0, 1, 2, 3)
B1_TARGETS = (1, -1, 2, -2)
B2_TARGETS = (1, 2, 1, 2)
VALID_PICKUP, ANY_HAND_EMPTY, CONSUMED_DEPOSIT, ANY_CONTACT_AT_RECIPIENT = range(4)


def commands(acts):
    return np.sort(acts[acts[:, 2] == 0, 0]), int(acts[acts[:, 2] == 1, 0][0])


class TallyGrounder:
    def __init__(self):
        self.roles = np.full(3, -1, dtype=np.int64)
        self.vis_model_a = np.zeros(33, dtype=np.float64)

    def event(self, feature, action):
        if action == self.roles[EVT_DEC]:
            return EVENTS[EVT_DEC]
        if action == self.roles[EVT_INC] and feature @ self.vis_model_a[:-1] + self.vis_model_a[-1] > 0:
            return EVENTS[EVT_INC]
        return EVENTS[EVT_NULL]

    def choose(self, counter, target):
        return self.roles[EVT_INC if counter.residual(target) < 0 else EVT_DEC]

    def bind_roles(self, available, trials):
        for event, target in ((EVT_INC, 1), (EVT_DEC, -1)):
            matches = np.unique(trials[(trials[:, 1] == target) & (trials[:, 2] == 0), 0])
            if matches.size != 1:
                raise ValueError
            self.roles[event] = matches[0]
        remaining = available[~np.isin(available, self.roles[:2])]
        probe = trials[trials[:, 0] == remaining[0]]
        if not np.all(probe[:, 1] == -probe[:, 2]):
            raise ValueError
        self.roles[EVT_NULL] = remaining[0]

    def fit_visual(self, examples, labels):
        ridge = np.eye(examples.shape[1]) * 0.01
        self.vis_model_a[:] = np.linalg.solve(examples.T @ examples + ridge, examples.T @ labels)


def mapped_events(history, pair):
    action, moved = history.T
    return EVENTS[np.where(moved & (action == pair[0]), EVT_INC,
                           np.where(moved & (action == pair[1]), EVT_DEC, EVT_NULL))]


class MotionGrounder:
    def __init__(self):
        self.motion = np.full(2, -1, dtype=np.int64)
        self.hypotheses = np.full((6, 2), -1, dtype=np.int64)
        self.scores = np.zeros(6, dtype=np.int64)
        self.contradicted = np.zeros(6, dtype=bool)
        self.selected = 0
        self.moved_seen = np.zeros(3, dtype=np.int64)
        self.tested_count = np.zeros(3, dtype=np.int64)

    def moved(self, disc):
        values = disc[disc[:, 1] == self.motion[0], 2]
        return int(values.size > 0 and values[0] != self.motion[1])

    def event(self, action, disc):
        pair = self.hypotheses[self.selected]
        if self.moved(disc):
            if action == pair[0]:
                return EVENTS[EVT_INC]
            if action == pair[1]:
                return EVENTS[EVT_DEC]
        return EVENTS[EVT_NULL]

    def begin_episode(self, acts, disc, focal, target):
        self.actions, self.done = commands(acts)
        self.hypotheses[:] = [(a, b) for a in self.actions for b in self.actions if a != b]
        focus = disc[disc[:, 0] == focal, 1:]
        self.initial = focus[np.argsort(focus[:, 0])]
        trial_actions = np.searchsorted(self.actions, self.hypotheses[:, int(target < 0)])
        evidence = np.where(self.moved_seen > 0, 2, np.where(self.tested_count == 0, 1, 0))
        indices = np.arange(self.scores.size)
        self.selected = int(np.lexsort((indices, -evidence[trial_actions], -self.scores))[0])
        self.probe = int(self.hypotheses[self.selected, int(target < 0)])

    def select(self, counter, target, remaining):
        return self.done if remaining <= 1 or counter.should_stop(target) else self.probe

    def observe(self, action, disc, focal):
        focus = disc[disc[:, 0] == focal, 1:]
        if self.motion[0] < 0:
            current = focus[np.argsort(focus[:, 0])]
            changed = current[:, 1] != self.initial[:, 1]
            if np.count_nonzero(changed) == 1:
                self.motion[:] = self.initial[changed][0]
        moved = self.moved(disc)
        # Only interior-schema starts are comparable. A null beside a
        # newly observed boundary does not refute the command.
        local_start = self.initial[self.initial[:, 0] != self.motion[0]]
        local = focus[focus[:, 0] != self.motion[0]]
        if moved or (self.motion[0] >= 0 and np.array_equal(local, local_start)):
            slot = np.searchsorted(self.actions, action)
            self.tested_count[slot] += 1
            self.moved_seen[slot] += moved
        return moved

    def end_episode(self, params, history, target, solved):
        for j, pair in enumerate(self.hypotheses):
            events = mapped_events(history, pair)
            correct = stop(params, rollout(params, events), target) == solved
            self.scores[j] += 1 if correct else -1
            self.contradicted[j] |= not correct
        slots = np.searchsorted(self.actions, self.hypotheses)
        supported = (self.moved_seen[slots] > 0).sum(axis=1)
        self.selected = int(np.lexsort((np.arange(self.scores.size), -supported, -self.scores))[0])


def box_signature(before, after, facing, action, delivery, light, landed):
    emptied = before >= 0 and after < 0
    return np.array([before < 0 and after >= 0 and light, emptied,
                     emptied and not landed, action == delivery[0] and facing == delivery[1]], dtype=bool)


def box_audit(counter, signatures, lengths, targets, solved):
    consistent = np.ones(4, dtype=bool)
    for i in range(lengths.size):
        for j in range(4):
            events = EVENTS[np.where(signatures[i, :lengths[i], j], EVT_INC, EVT_NULL)]
            predicted = stop(counter.counter_params, rollout(counter.counter_params, events), targets[i])
            consistent[j] &= predicted == solved[i]
    return consistent
