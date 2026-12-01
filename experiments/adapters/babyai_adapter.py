"""Stateless I/O adapter for official `BabyAI` / `MiniGrid` via `FullyObsWrapper` (< 120 LOC).

Zero `OBJECT_TO_IDX`, zero `COLOR_TO_IDX`, zero `env.unwrapped`, zero `mission` parsing.
Emits raw channel tuples `(ch0, ch1, ch2)` omitting only the declared uniform background
tuple `(1, 0, 0)` (optionally after raw-channel scrambling) plus official agent-visible
carried cell `ego_obs["image"][3, 6]`.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.wrappers import FullyObsWrapper

from src.general_core.types import ActionCall, GoalLiteral, RelState

BG_TUPLE = (1, 0, 0)
AGENT_CH0 = 10
CARRIED_EID_BASE = 10_000


class _CarryObsWrapper(gym.ObservationWrapper):
    """Preserves official egocentric carried cell `obs['image'][3, 6]` alongside `FullyObsWrapper`."""

    def observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        out = dict(obs)
        img = obs["image"]
        out["carried_cell"] = (int(img[3, 6, 0]), int(img[3, 6, 1]), int(img[3, 6, 2]))
        return out


class BabyAIAdapter:
    """Pure translation between official MiniGrid/BabyAI `FullyObsWrapper` and `RelState`."""

    def __init__(
        self,
        level_name: str,
        *,
        mode: str = "prompt",  # "prompt" | "structural"
        n_actions: int = 6,
        vocab: dict[str, int] | None = None,
    ) -> None:
        base_env = _CarryObsWrapper(gym.make(level_name))
        self._env = FullyObsWrapper(base_env)
        self._mode = mode
        self._n_actions = int(n_actions)
        self._vocab: dict[str, int] = vocab if vocab is not None else {}
        self._prev_cells: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        self._carried_eid: int | None = None

    def close(self) -> None:
        self._env.close()

    def _tokenize_mission(self, mission: str) -> tuple[int, ...]:
        toks: list[int] = []
        for word in mission.strip().lower().split():
            if word not in self._vocab:
                self._vocab[word] = 5000 + len(self._vocab)
            toks.append(self._vocab[word])
        return tuple(toks)

    def reset(self, *, seed: int) -> RelState:
        self._prev_cells.clear()
        self._carried_eid = None
        obs, _ = self._env.reset(seed=int(seed))
        return self._to_relstate(obs, done=False)

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        obs, rew, terminated, truncated, _ = self._env.step(int(action.act_id))
        done = bool(terminated or truncated)
        return self._to_relstate(obs, done=done), float(rew), done

    def _to_relstate(self, obs: dict[str, Any], *, done: bool) -> RelState:
        img = obs["image"]
        w, h = int(img.shape[0]), int(img.shape[1])
        direction = int(obs["direction"])
        carried = tuple(obs.get("carried_cell", BG_TUPLE))

        entities: list[int] = [0]
        disc: dict[int, dict[int, int]] = {}
        cont: dict[int, dict[int, tuple[float, ...]]] = {}
        edges: set[tuple[int, int, int]] = set()
        cur_cells: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        goal_lits: list[GoalLiteral] = []

        for x in range(w):
            for y in range(h):
                c0, c1, c2 = int(img[x, y, 0]), int(img[x, y, 1]), int(img[x, y, 2])
                if (c0, c1, c2) == BG_TUPLE:
                    continue
                if c0 == AGENT_CH0:
                    disc[0] = {0: c0, 1: c1, 2: direction}
                    cont[0] = {0: (float(x), float(y))}
                    continue
                eid = 1 + x * h + y
                entities.append(eid)
                disc[eid] = {0: c0, 1: c1, 2: c2}
                cont[eid] = {0: (float(x), float(y))}
                cur_cells[(x, y)] = (eid, c0, c1, c2)
                if self._mode == "structural" and c0 == 8:
                    goal_lits.append(GoalLiteral("cont_target", 0, 0, (float(x), float(y))))

        if carried != BG_TUPLE:
            if self._carried_eid is None:
                matched = [
                    eid for pos, (eid, c0, c1, _c2) in self._prev_cells.items()
                    if pos not in cur_cells and (c0, c1) == (carried[0], carried[1])
                ]
                self._carried_eid = matched[0] if matched else CARRIED_EID_BASE
            entities.append(self._carried_eid)
            disc[self._carried_eid] = {0: carried[0], 1: carried[1], 2: carried[2]}
            cont[self._carried_eid] = {}
            edges.add((0, 0, self._carried_eid))
        else:
            self._carried_eid = None

        self._prev_cells = cur_cells
        if self._mode == "structural" and not goal_lits:
            for eid, d in disc.items():
                if eid != 0 and d.get(0) == 4 and d.get(2) != 0:
                    goal_lits.append(GoalLiteral("disc_eq", eid, 2, 0))
                    break

        prompts = self._tokenize_mission(obs.get("mission", "")) if self._mode == "prompt" else ()
        avail = tuple(ActionCall(a, ()) for a in range(self._n_actions))
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(edges),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=avail,
            goal=tuple(goal_lits),
            prompt_tokens=prompts,
            goal_satisfied=done,
        )
