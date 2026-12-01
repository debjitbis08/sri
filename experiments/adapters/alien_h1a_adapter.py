"""Stateless I/O adapter for unseen `Alien-H1a` (`BoxPushEnv` & `AlchemyCraftEnv`)."""

from __future__ import annotations

from typing import Any

from src.general_core.types import ActionCall, GoalLiteral, RelState


class AlienH1aAdapter:
    """Pure translation between `BoxPushEnv` / `AlchemyCraftEnv` and `RelState` (< 120 LOC)."""

    def __init__(self, env: Any) -> None:
        self._env = env

    def reset(self, **kwargs: Any) -> RelState:
        return self._to_relstate(self._env.reset(**kwargs))

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.args:
            obs, rew, done = self._env.step(action.act_id, action.args[0])
        else:
            obs, rew, done = self._env.step(action.act_id)
        return self._to_relstate(obs), float(rew), bool(done)

    def _to_relstate(self, obs: dict[str, Any]) -> RelState:
        if obs["kind"] == "boxpush":
            entities: list[int] = [0, 1]
            disc: dict[int, dict[int, int]] = {
                0: {0: 0, 1: int(obs["agent_dir"])},
                1: {0: 2},
            }
            cont: dict[int, dict[int, tuple[float, ...]]] = {
                0: {0: (float(obs["agent_pos"][0]), float(obs["agent_pos"][1]))},
                1: {0: (float(obs["box_pos"][0]), float(obs["box_pos"][1]))},
            }
            for idx, (wx, wy) in enumerate(obs["walls"], start=2):
                entities.append(idx)
                disc[idx] = {0: 1}
                cont[idx] = {0: (float(wx), float(wy))}
            tx, ty = obs["target_pos"]
            return RelState(
                entities=tuple(entities),
                disc_attrs=disc,
                cont_attrs=cont,
                edges=frozenset(),
                coord_fibers=(0,),
                focal_entities=(0,),
                available_actions=(ActionCall(0), ActionCall(1), ActionCall(2)),
                goal=(GoalLiteral("cont_target", 1, 0, (float(tx), float(ty))),),
                goal_satisfied=bool(obs["done"]),
            )

        entities = [0, 1, 2, 3, 4, 5, 6, 7]
        disc = {
            0: {0: 0},
            1: {0: 1},
            2: {0: 1},
            3: {0: 1},
            4: {0: 2, 1: 1},
            5: {0: 3, 1: 2},
            6: {0: 4, 2: int(obs["vessel_state"])},
            7: {0: 5, 1: 3},
        }
        edges: set[tuple[int, int, int]] = {
            (1, 0, 2), (2, 0, 1), (2, 0, 3), (3, 0, 2), (1, 0, 3), (3, 0, 1),
            (0, 1, int(obs["agent_node"])),
            (6, 1, 3),
        }
        for item_id, node_id in obs["item_nodes"].items():
            if node_id is not None:
                edges.add((int(item_id), 1, int(node_id)))
        if obs["held"] is not None:
            edges.add((0, 2, int(obs["held"])))
        avail = (
            ActionCall(0, (1,)), ActionCall(0, (2,)), ActionCall(0, (3,)),
            ActionCall(1, (4,)), ActionCall(1, (5,)), ActionCall(1, (7,)),
            ActionCall(2, (4,)), ActionCall(2, (5,)), ActionCall(2, (7,)),
            ActionCall(3, (6,)),
        )
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=avail,
            goal=(GoalLiteral("disc_eq", 6, 2, 2),),
            goal_satisfied=bool(obs["done"]),
        )
