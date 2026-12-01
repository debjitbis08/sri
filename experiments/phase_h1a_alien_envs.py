"""Unseen Evaluation Environments for Milestone H.1a: `Alien-H1a` (`BoxPush` & `AlchemyCraft`).

Strictly held out from `src/general_core/` development (which was SHA-256 frozen at
commit 514228a before writing this file):
  - `BoxPushEnv`: 6x6 walled grid with an agent, a movable box, and a target coordinate for
    the box. Stepping into the box pushes BOTH agent and box by 1 cell if the space behind
    the box is free (tests CEGAR co-mutated box splitting & multi-step SNLP push regression).
  - `AlchemyCraftEnv`: Resource-bounded crafting world with raw ingredients, 1-slot hand
    clobbering, cauldron brewing (`gather`, `drop`, `add_to_cauldron`, `brew`, `sell`),
    testing multi-ingredient clobbering and finite-horizon reward allocation.
"""

from __future__ import annotations

import random
from typing import Any


class BoxPushEnv:
    """Unseen 6x6 BoxPush environment.

    Actions (5 discrete, unparameterized):
      0: turn_left
      1: turn_right
      2: forward (moves agent; if box is ahead and cell behind box is open, pushes BOTH agent & box!)
    Goal: push box to `target_pos`.
    """

    DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, seed: int = 0, *, size: int = 6) -> None:
        self.rng = random.Random(int(seed))
        self.size = int(size)
        self.walls: set[tuple[int, int]] = set()
        for i in range(self.size):
            self.walls.add((i, 0))
            self.walls.add((i, self.size - 1))
            self.walls.add((0, i))
            self.walls.add((self.size - 1, i))
        self.reset()

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = random.Random(int(seed))
        # Sample clean solvable interior box/target/agent placements
        # Box starts in interior (2..3, 2..3), target is 1-2 pushes away along cardinal axes
        bx = self.rng.choice((2, 3))
        by = self.rng.choice((2, 3))
        self.box_pos = (bx, by)
        dx, dy = self.rng.choice(((1, 0), (-1, 0), (0, 1), (0, -1)))
        steps = self.rng.choice((1, 2))
        tx = max(1, min(self.size - 2, bx + dx * steps))
        ty = max(1, min(self.size - 2, by + dy * steps))
        if (tx, ty) == self.box_pos:
            tx = bx + (1 if bx < self.size - 2 else -1)
        self.target_pos = (tx, ty)
        # Place agent away from box and walls
        candidates = [
            (x, y)
            for x in range(1, self.size - 1)
            for y in range(1, self.size - 1)
            if (x, y) != self.box_pos
        ]
        self.agent_pos = self.rng.choice(candidates)
        self.agent_dir = self.rng.randrange(4)
        self.steps = 0
        self.max_steps = 40
        return self.obs()

    def obs(self) -> dict[str, Any]:
        return {
            "kind": "boxpush",
            "size": self.size,
            "walls": tuple(sorted(self.walls)),
            "agent_pos": self.agent_pos,
            "agent_dir": self.agent_dir,
            "box_pos": self.box_pos,
            "target_pos": self.target_pos,
            "done": self.box_pos == self.target_pos,
        }

    def step(self, act_id: int) -> tuple[dict[str, Any], float, bool]:
        self.steps += 1
        if act_id == 0:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif act_id == 1:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif act_id == 2:
            dx, dy = self.DIRS[self.agent_dir]
            nxt = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
            if nxt in self.walls:
                pass
            elif nxt == self.box_pos:
                behind = (self.box_pos[0] + dx, self.box_pos[1] + dy)
                if behind not in self.walls:
                    self.agent_pos = nxt
                    self.box_pos = behind
            else:
                self.agent_pos = nxt
        done = self.box_pos == self.target_pos or self.steps >= self.max_steps
        rew = 1.0 if self.box_pos == self.target_pos else 0.0
        return self.obs(), rew, done


class AlchemyCraftEnv:
    """Unseen multi-ingredient crafting world testing 1-slot clobbering & causal sequencing.

    Entities:
      0: focal crafter
      1: station_herb (node)
      2: station_crystal (node)
      3: station_cauldron (node)
      4: herb_item (kind=2, quality=1)
      5: crystal_item (kind=3, quality=1)
      6: elixir_vessel (kind=4, state: 0=empty -> 1=has_herb -> 2=brewed_elixir)
      7: junk_item (kind=5, starts in hand when `clobber_start=True`!)
    Actions:
      0: move(node)
      1: gather(item)    [requires hands empty (1-slot!) & co-located with item]
      2: drop(item)      [requires holding item]
      3: infuse(vessel)  [requires at cauldron & holding herb (adds herb -> state=1) OR holding crystal at state=1 -> state=2!]
    Goal: `disc_eq(vessel=6, state=2)` (brewed elixir!).
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(int(seed))
        self.reset()

    def reset(self, *, seed: int | None = None, clobber_start: bool | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = random.Random(int(seed))
        if clobber_start is None:
            clobber_start = bool(self.rng.choice((False, True)))
        self.agent_node = 1
        self.item_nodes: dict[int, int | None] = {4: 1, 5: 2, 7: None if clobber_start else 3}
        self.held: int | None = 7 if clobber_start else None
        self.vessel_state = 0
        self.steps = 0
        self.max_steps = 30
        return self.obs()

    def obs(self) -> dict[str, Any]:
        return {
            "kind": "alchemycraft",
            "agent_node": self.agent_node,
            "item_nodes": dict(self.item_nodes),
            "held": self.held,
            "vessel_state": self.vessel_state,
            "done": self.vessel_state == 2,
        }

    def step(self, act_id: int, arg0: int) -> tuple[dict[str, Any], float, bool]:
        self.steps += 1
        if act_id == 0 and arg0 in (1, 2, 3) and arg0 != self.agent_node:
            self.agent_node = arg0
        elif act_id == 1 and self.held is None and arg0 in self.item_nodes:
            if self.item_nodes[arg0] == self.agent_node:
                self.item_nodes[arg0] = None
                self.held = arg0
        elif act_id == 2 and self.held == arg0:
            self.item_nodes[arg0] = self.agent_node
            self.held = None
        elif act_id == 3 and arg0 == 6 and self.agent_node == 3:
            if self.vessel_state == 0 and self.held == 4:
                self.vessel_state = 1
                self.held = None
            elif self.vessel_state == 1 and self.held == 5:
                self.vessel_state = 2
                self.held = None
        done = self.vessel_state == 2 or self.steps >= self.max_steps
        rew = 1.0 if self.vessel_state == 2 else 0.0
        return self.obs(), rew, done
