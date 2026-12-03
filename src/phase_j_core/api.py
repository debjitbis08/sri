"""Agent API used by experiment runners (episode protocol; all decisions delegated to the numeric core)."""

from __future__ import annotations

import time

import numpy as np

from . import interface as IO
from . import persist as PZ
from . import state_io as SIO
from .agent import Config, PhaseJCore

PERSISTENT_BUDGET_BYTES = 5 * 1024 * 1024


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

    # -------------------------------------------------------------- persistence (PI03)
    def export_persistent_state(self) -> bytes:
        return PZ.pack(SIO.export_arrays(self.core))

    def import_persistent_state(self, blob: bytes) -> None:
        SIO.import_arrays(self.core, PZ.unpack(blob))

    def persistent_state_sha256(self) -> str:
        return PZ.sha256(self.export_persistent_state())

    def inference_subset_bytes(self) -> int:
        arrs = SIO.export_arrays(self.core)
        return SIO.inference_bytes(arrs, len(self.core.core.params))

    # -------------------------------------------------------------- Role C protocol (CLUTRR stage)
    def observe_relational_episode(self, edges, query_triples, online_update: bool = False) -> None:
        story = IO.encode_story(edges)
        for s, r, d, pos in query_triples:
            if pos:
                self.core.observe_relational(story, int(s), int(d), int(r))

    def consolidate_relational_and_discover(self, steps: int = 65, lr: float = 0.025) -> int:
        return self.core.consolidate_relational(int(steps), float(lr))

    def predict_relational_query(self, edges, src: int, dst: int, cands) -> int:
        return self.core.predict_relational(IO.encode_story(edges), int(src), int(dst), np.asarray(list(cands), dtype=np.int64))
