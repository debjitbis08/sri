"""Contrast admission, interval prediction, and scene-local effect evidence."""

import numpy as np

from src.phase_k4_core.state import PAIR_CAP

# Shared relational effect coordinates from the inherited successor model.
from src.phase_k4_core.planner import EF_ACQUIRE, EF_DROP, EF_SET

UNRESOLVED, ACQUIRED, REFUTED, LOAD_OUTLIER, ROLE_REFUTED = range(5)
ATTR = 2 * PAIR_CAP
T_CRITICAL = np.array([0., 12.706204736, 4.302652730, 3.182446305])


def intrinsic(p):
    return np.column_stack((p.xk, p.xv))


def row_of(p, eid):
    hit = np.flatnonzero(p.ids == eid)
    return int(hit[0]) if hit.size else -1


def held_id(p):
    return int(p.ids[p.carry]) if p.carry >= 0 else -1


def tried_state(p):
    rows = np.column_stack((p.ids, p.haspos, p.pos, intrinsic(p)))
    return np.concatenate(([p.f, held_id(p), p.n, p.E.shape[0]], rows.ravel(), p.E.ravel()))


def load_value(load):
    return float(load[0]) if load.size == 1 and np.isfinite(load[0]) else np.nan


class Model:
    def __init__(self, width):
        self.index = np.zeros((1, 3), dtype=np.int32)
        self.index[0, 0] = EF_ACQUIRE
        self.values = np.zeros((1, width + 2), dtype=np.float64)
        self.width = width

    def add(self, feature, load):
        self.index[0, 1] += 1
        self.values[0, :self.width] += feature
        if np.isfinite(load):
            self.index[0, 2] += 1
            count = self.index[0, 2]
            delta = load - self.values[0, -2]
            self.values[0, -2] += delta / count
            self.values[0, -1] += delta * (load - self.values[0, -2])

    def visual(self, features, enabled):
        total = self.values[0, :self.width]
        norm = np.linalg.norm(total)
        if enabled and norm > 0:
            return np.clip(features @ (total / norm), -1., 1.)
        return np.zeros(features.shape[0])

    def interval(self):
        count = int(self.index[0, 2])
        if count < 2 or count > T_CRITICAL.size or self.values[0, -1] < 0:
            return np.empty(0)
        mu = self.values[0, -2]
        sd = max(np.sqrt(self.values[0, -1] / (count - 1)), 0.05 * max(abs(mu), 1e-6))
        width = T_CRITICAL[count - 1] * sd * np.sqrt(1 + 1 / count)
        return np.array([mu - width, mu + width])


class Episode:
    def __init__(self, width):
        self.context = np.empty((0, 4 + ATTR), dtype=np.int64)
        self.trials = np.empty((0, 2 + 6 + 2 * ATTR), dtype=np.int64)
        self.outcomes = np.empty((0, 2), dtype=np.int64)
        self.witness = np.empty((0, 3), dtype=np.int64)
        self.samples = np.empty((0, width + 1), dtype=np.float64)
        self.admitted = np.empty((0, 3), dtype=np.int64)
        self.learned = np.empty((0, width + 1), dtype=np.float64)
        self.held = -1
        self.first_load = np.nan
        self.outcome = UNRESOLVED
        self.binding = 0
        self.steps = 0
        self.raw_tried = np.empty((0, 4), dtype=np.int64)
        self.raw_states = np.empty(0, dtype=np.int64)
        self.blockers = np.empty(0, dtype=np.int64)

    def record(self, evidence, eid, operator, guard, state):
        row = np.concatenate(([eid, evidence, operator, guard], state))
        if not np.any(np.all(self.context == row, axis=1)):
            self.context = np.vstack((self.context, row))

    def matches(self, eid, state, guard, operator=-1):
        rows = self.context
        same = (rows[:, 0] == eid) & np.all(rows[:, 4:] == state, axis=1)
        contextual = (rows[:, 1] == LOAD_OUTLIER) | (rows[:, 3] == guard)
        operators = (operator < 0) | (rows[:, 2] == operator) | (rows[:, 1] == LOAD_OUTLIER)
        return rows[same & contextual & operators, 1]

    def read(self, p, features, model, visual, guard, carry=False):
        score = np.full(p.n, 0.5) if carry else model.visual(features, visual)
        states = intrinsic(p)
        for i in range(p.n):
            seen = self.matches(p.ids[i], states[i], guard)
            if carry:
                if np.any(seen == REFUTED):
                    score[i] = 0.
                elif np.any(seen == ACQUIRED):
                    score[i] = 1.
            elif np.any(seen >= REFUTED):
                score[i] = -2.
        return score

    def tried_state(self, p):
        return tried_state(p)

    def tried_actions(self, p, guard):
        snapshot = self.tried_state(p)
        tried = np.zeros(p.raw_acts.size, dtype=bool)
        for raw, _, start, size in self.raw_tried[
            (self.raw_tried[:, 1] == guard) & (self.raw_tried[:, 3] == snapshot.size)
        ]:
            if np.array_equal(self.raw_states[start:start + size], snapshot):
                tried |= p.raw_acts == raw
        return tried

    def record_null(self, raw, p, guard):
        snapshot = self.tried_state(p)
        self.raw_tried = np.vstack((self.raw_tried, [raw, guard, self.raw_states.size, snapshot.size]))
        self.raw_states = np.concatenate((self.raw_states, snapshot))

    def role_trials(self, a, pre, post, target, acquired, train, model):
        pre_state, post_state = intrinsic(pre), intrinsic(post)
        cp, cq = held_id(pre), held_id(post)
        stationary = np.array_equal(pre.pos[pre.f], post.pos[post.f]) and np.array_equal(
            pre_state[pre.f], post_state[post.f])
        if not stationary or cp != cq or acquired:
            return
        matched = np.searchsorted(post.ids, pre.ids)
        safe = np.minimum(matched, post.n - 1)
        same_ids = (matched < post.n) & (post.ids[safe] == pre.ids)
        changed = same_ids & np.any(pre_state != post_state[safe], axis=1)
        changed[pre.f] = False
        if target < 0 and np.count_nonzero(changed) == 1:
            target = int(np.flatnonzero(changed)[0])
        targets = np.flatnonzero(pre.haspos & same_ids)
        if target >= 0:
            targets = np.array([target], dtype=np.int64)
        elif changed.any() or cp >= 0:
            return
        pre_pose = np.concatenate((pre.pos[pre.f], pre_state[pre.f]))
        for e in targets:
            if e == pre.f or not same_ids[e]:
                continue
            key = np.concatenate(([a, pre.ids[e]], pre_pose, pre.pos[e], pre_state[e]))
            same = np.all(self.trials == key, axis=1)
            history = self.outcomes[same]
            bare_fail = np.any((history[:, 0] < 0) & (history[:, 1] == 0))
            bare_success = np.any((history[:, 0] < 0) & (history[:, 1] == 1))
            self.trials = np.vstack((self.trials, key))
            self.outcomes = np.vstack((self.outcomes, [cp, int(changed[e])]))
            if cp < 0 or not bare_fail or bare_success:
                continue
            if changed[e]:
                witness = np.flatnonzero(self.witness[:, 0] == cp)
                if train and witness.size and not np.any(self.admitted[:, 0] == cp):
                    j = int(witness[0])
                    model.add(self.samples[j, :-1], self.samples[j, -1])
                    self.admitted = np.vstack((self.admitted, self.witness[j]))
                    self.learned = np.vstack((self.learned, self.samples[j]))
            elif np.any((history[:, 0] >= 0) & (history[:, 1] == 1)):
                held = row_of(pre, cp)
                self.record(ROLE_REFUTED, cp, a, 0, pre_state[held])

    def observe(self, pre, post, features, load, actual, target, effect, operator, guard, train, model, check_load):
        self.steps += 1
        self.outcome = UNRESOLVED
        self.binding = effect
        before, after = held_id(pre), held_id(post)
        state = intrinsic(pre)
        acquired = before < 0 and after >= 0 and row_of(pre, after) >= 0
        if acquired:
            r = row_of(pre, after)
            acquired = bool(pre.haspos[r]) and not bool(post.haspos[post.carry])
        if self.held != after:
            self.held = after
            self.first_load = np.nan
        if acquired:
            self.context = self.context[~((self.context[:, 0] == after) & (self.context[:, 1] == REFUTED))]
            self.record(ACQUIRED, after, operator, guard, state[r])
            self.outcome = ACQUIRED
            if train and not np.any(self.witness[:, 0] == after):
                self.witness = np.vstack((self.witness, [after, self.steps, r]))
                self.samples = np.vstack((self.samples, np.concatenate((features[r], [load_value(load)]))))
        elif effect == EF_ACQUIRE and target >= 0 and before < 0 and after < 0:
            eid = int(pre.ids[target])
            j = row_of(post, eid)
            stationary = np.array_equal(pre.pos[pre.f], post.pos[post.f]) and np.array_equal(
                state[pre.f], intrinsic(post)[post.f])
            if j >= 0 and stationary and np.array_equal(state[target], intrinsic(post)[j]) and np.array_equal(
                    pre.pos[target], post.pos[j]):
                self.record(REFUTED, eid, operator, guard, state[target])
                self.outcome = REFUTED
        value = load_value(load)
        if after >= 0 and not np.isfinite(self.first_load) and np.isfinite(value):
            self.first_load = value
            interval = model.interval()
            if check_load and interval.size and (value < interval[0] or value > interval[1]):
                self.record(LOAD_OUTLIER, after, -1, guard, intrinsic(post)[post.carry])
                self.outcome = LOAD_OUTLIER
        if effect == EF_SET or (effect == 0 and self.outcome == UNRESOLVED):
            self.role_trials(actual, pre, post, target, acquired, train, model)
        if (self.outcome == UNRESOLVED and np.array_equal(pre.pos[pre.f], post.pos[post.f])
                and np.array_equal(state[pre.f], intrinsic(post)[post.f]) and before == after
                and np.array_equal(self.tried_state(pre), self.tried_state(post))):
            self.record_null(actual, pre, guard)
