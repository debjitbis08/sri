import numpy as np

from .interface import minimize_signed
from .persist import pack, unpack

EVT_INC, EVT_DEC, EVT_NULL = range(3)
EVENTS = np.eye(3, dtype=np.float64)
TAU_STOP = 0.45
NULL_L1 = 0.001
FIT_ITERATIONS = 20
BINARY_SWEEPS = 3
BINARY_RADIUS = 0.05


def advance(params, value, event):
    return params[0] * value + event @ params[1:4]


def rollout(params, events):
    value = 0.
    for event in events:
        value = advance(params, value, event)
    return value


def residual(params, value, target):
    return params[4] * value - target


def stop(params, value, target):
    return abs(residual(params, value, target)) <= TAU_STOP


def bptt(params, histories, lengths):
    value = np.zeros(lengths.size)
    jac = np.zeros((lengths.size, 5))
    for t in range(histories.shape[1]):
        active = lengths > t
        event = histories[active, t]
        jac[active, :4] *= params[0]
        jac[active, 0] += value[active]
        jac[active, 1:4] += event
        value[active] = advance(params, value[active], event)
    jac[:, :4] *= params[4]
    jac[:, 4] = value
    return params[4] * value, jac


def signed_objective(params, histories, lengths, targets, signs):
    estimate, jac = bptt(params, histories, lengths)
    error = estimate - targets
    margin = 1. - signs * error
    exact = signs == 0
    loss = np.where(exact, 0.5 * error ** 2, np.maximum(margin, 0.))
    outer = np.where(exact, error, np.where(margin > 0., -signs, 0.))
    grad = outer @ jac / lengths.size
    grad[3] += NULL_L1 * np.sign(params[3])
    return loss.mean() + NULL_L1 * abs(params[3]), grad


def binary_errors(params, histories, lengths, targets, solved):
    estimate, _ = bptt(params, histories, lengths)
    return np.count_nonzero((np.abs(estimate - targets) <= TAU_STOP) != solved)


class Counter:
    def __init__(self, seed):
        self.counter_params = np.empty(5, dtype=np.float64)
        self.freeze_counter = 0
        self.reset_counter_params(seed)
        self.begin_episode()

    def reset_counter_params(self, seed):
        gen = np.random.default_rng(seed)
        self.counter_params[:] = gen.uniform(
            [0.45, 0.30, -0.70, -0.15, 0.50], [0.70, 0.70, -0.30, 0.15, 0.80])

    def begin_episode(self):
        self.state = np.zeros(1, dtype=np.float64)

    def step(self, event):
        self.state[0] = advance(self.counter_params, self.state[0], event)
        return self.state[0]

    def residual(self, target):
        return residual(self.counter_params, self.state[0], target)

    def should_stop(self, target):
        return abs(self.residual(target)) <= TAU_STOP

    def fit_signed(self, histories, lengths, targets, signs):
        if self.freeze_counter:
            return np.zeros(3, dtype=np.int64)
        horizon = int(lengths.max())
        params, work = minimize_signed(
            signed_objective, self.counter_params,
            (histories[:, :horizon], lengths, targets, signs), FIT_ITERATIONS)
        self.counter_params[:] = params
        return work

    def fit_binary(self, histories, lengths, targets, solved):
        if self.freeze_counter:
            return 0
        histories = histories[:, :int(lengths.max())]
        params = self.counter_params
        estimate, jac = bptt(params, histories[-1:], lengths[-1:])
        error = estimate[0] - targets[-1]
        direction = error if solved[-1] else (
            -(1. if error >= 0 else -1.) if abs(error) < TAU_STOP + 0.35 else 0.)
        grad = jac[0] * direction
        params[:] -= 0.05 * grad / max(1., np.linalg.norm(grad))
        params[0] = np.clip(params[0], 0.1, 1.05)
        if solved[-1]:
            return 0
        best = binary_errors(params, histories, lengths, targets, solved)
        scored = 1
        for sweep in range(BINARY_SWEEPS):
            for axis in range(params.size):
                leader = params[axis]
                for sign in (-1, 1):
                    candidate = params.copy()
                    candidate[axis] += sign * BINARY_RADIUS / (sweep + 1)
                    candidate[0] = np.clip(candidate[0], 0.1, 1.05)
                    errors = binary_errors(candidate, histories, lengths, targets, solved)
                    scored += 1
                    if errors < best:
                        best, leader = errors, candidate[axis]
                params[axis] = leader
        return scored

    def export(self):
        return pack((self.counter_params, np.array([self.freeze_counter], dtype=np.uint8)))

    def restore(self, blob):
        params, freeze = unpack(blob)
        if (params.shape != (5,) or params.dtype != np.float64 or not np.isfinite(params).all()
                or freeze.shape != (1,) or freeze.dtype != np.uint8 or freeze[0] > 1):
            raise ValueError
        self.counter_params[:] = params
        self.freeze_counter = int(freeze[0])
        self.begin_episode()
