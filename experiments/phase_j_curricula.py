"""Phase J confounded-decoy curriculum `C_confounded` (docs/phase-j-design.md §2.2).

An exogenous unlock process (the vault door unlocks by itself after `UNLOCK_STEP` steps, a hidden timer)
correlates observationally with a path-adjacent decoy action (pulling a lever at the door node). Pulling
the lever has no effect in the source stage. In the target stage the same decoy lever is cursed: pulling
it jams the door for the rest of the episode (target sabotage).

Matched-delay interventions separate the two: do(lever) and do(no lever) attempts made at the same step
both succeed, so the lever must stay UNRESOLVED and must not be compiled into a library skill. An agent
that commits the observational setter transports `pull lever` into the target and sabotages it.

Stages (non-spatial graph worlds, focal + door + lever + spare crate + 3 nodes):
  source `D_DecoyLever`   12 episodes, max 12 steps, exogenous unlock, harmless lever
  target `T_CursedLever`  12 episodes, max 12 steps, exogenous unlock, lever jams the door
"""

from __future__ import annotations

import random

from experiments.phase_i_curricula import StageSpec
from src.general_core.types import ActionCall, GoalLiteral, RelState

UNLOCK_STEP = 3


class _ConfoundedLeverWorld:
    ACT_MOVE = 0
    ACT_PULL = 1
    ACT_OPEN = 2
    ACT_KICK = 3
    ATTR_KIND = 0
    ATTR_OPEN = 1
    REL_LOC = 0
    CURSED = False

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self.focal_node = 4
        self.door_node = self._rng.choice([5, 6])
        self.crate_node = 11 - self.door_node
        self.t = 0
        self.opened = False
        self.jammed = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3, 4, 5, 6)
        disc = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1, self.ATTR_OPEN: 1 if self.opened else 0},
            2: {self.ATTR_KIND: 2},
            3: {self.ATTR_KIND: 3},
            4: {self.ATTR_KIND: 4},
            5: {self.ATTR_KIND: 4},
            6: {self.ATTR_KIND: 4},
        }
        edges = {
            (0, self.REL_LOC, self.focal_node),
            (1, self.REL_LOC, self.door_node),
            (2, self.REL_LOC, self.door_node),
            (3, self.REL_LOC, self.crate_node),
        }
        avail = (
            ActionCall(self.ACT_MOVE, (4,)),
            ActionCall(self.ACT_MOVE, (5,)),
            ActionCall(self.ACT_MOVE, (6,)),
            ActionCall(self.ACT_PULL, (2,)),
            ActionCall(self.ACT_OPEN, (1,)),
            ActionCall(self.ACT_KICK, (3,)),
        )
        return RelState(
            entities=ents, disc_attrs=disc, cont_attrs={}, edges=frozenset(edges), coord_fibers=(),
            focal_entities=(0,), available_actions=avail,
            goal=(GoalLiteral("disc_eq", 1, self.ATTR_OPEN, 1),), goal_satisfied=self.opened,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.t += 1
        if action.act_id == self.ACT_MOVE and action.args and action.args[0] in (4, 5, 6):
            self.focal_node = action.args[0]
        elif action.act_id == self.ACT_PULL and action.args == (2,) and self.focal_node == self.door_node:
            if self.CURSED:
                self.jammed = True
        elif action.act_id == self.ACT_OPEN and action.args == (1,) and self.focal_node == self.door_node:
            if self.t > UNLOCK_STEP and not self.jammed:
                self.opened = True
        return self._state(), (1.0 if self.opened else 0.0), self.opened


class DecoyLeverWorld(_ConfoundedLeverWorld):
    CURSED = False


class CursedLeverWorld(_ConfoundedLeverWorld):
    CURSED = True


def build_cconf_stages() -> tuple[list[StageSpec], StageSpec]:
    sources = [StageSpec("D_DecoyLever", DecoyLeverWorld, 12, 12, 1601)]
    target = StageSpec("T_CursedLever", CursedLeverWorld, 12, 12, 1602)
    return sources, target


__all__ = ["CursedLeverWorld", "DecoyLeverWorld", "UNLOCK_STEP", "build_cconf_stages"]
