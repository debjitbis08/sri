"""Stateless I/O adapter for official untouched DeepMind `SymbolicAlchemy` (< 120 LOC)."""

from __future__ import annotations

from typing import Any

from src.general_core.types import ActionCall, GoalLiteral, RelState


class SymbolicAlchemyAdapter:
    """Pure translation between `OfficialSymbolicAlchemySession` and `RelState`."""

    ACT_DIP = 0
    ACT_DEPOSIT = 1
    ACT_END_TRIAL = 2

    def __init__(self, session: Any) -> None:
        self._session = session

    def current_state(self) -> RelState:
        return self._to_relstate(self._session.current_obs())

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_DIP and len(action.args) == 2:
            obs, rew, done = self._session.step_dip(action.args[0], action.args[1] - 10)
        elif action.act_id == self.ACT_DEPOSIT and len(action.args) == 1:
            obs, rew, done = self._session.step_deposit(action.args[0])
        else:
            obs, rew, done = self._session.step_end_trial()
        return self._to_relstate(obs), float(rew), bool(done)

    def _to_relstate(self, obs: Any) -> RelState:
        entities: list[int] = []
        disc: dict[int, dict[int, int]] = {}
        cont: dict[int, dict[int, tuple[float, ...]]] = {}
        avail: list[ActionCall] = []

        for s_idx, coords, norm_val in obs.stones:
            eid = int(s_idx)
            entities.append(eid)
            disc[eid] = {0: 0}
            cont[eid] = {0: tuple(float(c) for c in coords), 1: (float(norm_val),)}
            avail.append(ActionCall(self.ACT_DEPOSIT, (eid,)))

        for p_idx, p_type in obs.potions:
            peid = 10 + int(p_idx)
            entities.append(peid)
            disc[peid] = {0: 1, 1: int(p_type)}
            cont[peid] = {}
            for s_idx, _coords, _nv in obs.stones:
                avail.append(ActionCall(self.ACT_DIP, (int(s_idx), peid)))

        avail.append(ActionCall(self.ACT_END_TRIAL, ()))
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=tuple(avail),
            goal=(GoalLiteral("maximize_reward", -1, 0, 0),),
            goal_satisfied=self._session.done(),
        )
