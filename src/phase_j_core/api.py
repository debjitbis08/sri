"""Agent API used by experiment runners (episode protocol; all decisions delegated to the numeric core)."""

from __future__ import annotations

import time

import numpy as np

from . import interface as IO
from .agent import Config, PhaseJCore


class PhaseJAgent:
    def __init__(self, cfg: Config | None = None, **kw) -> None:
        self.cfg = cfg if cfg is not None else Config(**kw)
        self.core = PhaseJCore(self.cfg)
        self._in_episode = False
        self._remaining = 0
        self._last_idx = -1
        self.step_latencies_ms: list[float] = []

    # -------------------------------------------------------------- episode protocol
    def episode_reset(self) -> None:
        if self._in_episode:
            self.core.end_episode()
        self.core.reset_episode()
        self._in_episode = True

    def select_action(self, st, remaining_steps: int = 50, remaining_trials_in_episode: int = 1):
        t0 = time.perf_counter()
        if not self._in_episode:
            self.episode_reset()
        raw = IO.encode_state(st)
        self._remaining = int(remaining_steps)
        idx = self.core.select(raw, remaining_steps=int(remaining_steps))
        self._last_idx = idx
        self.step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return IO.decode_action(st, idx)

    def observe(self, st, act, nst, reward: float = 0.0, done: bool = False) -> None:
        idx = IO.action_row(st, act)
        if idx < 0:
            return
        self.core.learn(None, idx, IO.encode_state(nst), float(reward), bool(done), self._remaining)

    def set_frozen(self, frozen: bool = True) -> None:
        self.core.learning_frozen = bool(frozen)
        self.core.frozen = bool(frozen) or bool(self.cfg.freeze_weights)
        self.core.core.frozen = self.core.frozen
