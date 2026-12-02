"""Minimal Development Worlds for Phase H.1a core design & debugging ONLY (Section 5.1).

  - Dev-D1 (`LockSwitchWorld`): 6-node graph with switches, 1-slot tool clobbering,
    colored locks (2-literal existential witness), optional 3-hop unlock rule (Stage R1),
    and optional stochastic trap action (Stage R2/R3).
  - Dev-D2 (`VectorShiftGridWorld`, `VectorShiftEpisodicWorld`, `VectorShiftPromptWorld`):
    2D orientation-gated vector shifts + co-mutating floor toggle (CG + CEGAR),
    episodic latent-parameter shift bindings (Scope Splitting + EC^2), and
    delayed-reward 2/5-token unary & relational prompts (`CrossSituationalGoalGrounder`).

STRICT PROTOCOL: `src/general_core/` is developed and debugged exclusively on these
minimal toy worlds and SHA-256 frozen BEFORE touching any held-out evaluation benchmark.
"""

from __future__ import annotations

import random
from typing import Any

from src.general_core.types import ActionCall, GoalLiteral, RelState


# ---------------------------------------------------------------------------
# Dev-D1: LockSwitch (6-node graph, 1-slot tool clobbering, colored locks)
# ---------------------------------------------------------------------------

class LockSwitchWorld:
    """6-node graph:
      n0 -- n1 -- n2 -- n3 -- n4 -- n5
      Entities:
        0: focal agent
        1..6: nodes n0..n5
        7: key_red (color=1) at n1
        8: key_blue (color=2) at n0 (optional wrong key held/nearby)
        9: door_red (color=1, state=0 locked -> 1 open) at n3
        10: switch_1 (state=0 off -> 1 on) at n2 (optional gate for n4)
      Relations:
        0: linked (node -> node)
        1: at (entity -> node)
        2: holds (focal -> key)
      Actions:
        0: move(target_node)   [args=(node,)]
        1: pickup(item)        [args=(item,)]
        2: drop(item)          [args=(item,)]
        3: unlock(door)        [args=(door,)]
        4: flip(switch)        [args=(switch,)]
    """

    ATTR_KIND = 0
    ATTR_COLOR = 1
    ATTR_STATE = 2

    REL_LINKED = 0
    REL_AT = 1
    REL_HOLDS = 2

    ACT_MOVE = 0
    ACT_PICKUP = 1
    ACT_DROP = 2
    ACT_UNLOCK = 3
    ACT_FLIP = 4

    def __init__(
        self,
        seed: int = 0,
        *,
        start_holding_wrong_key: bool = False,
        require_switch_for_n4: bool = False,
        goal_unlock_door: bool = True,
        goal_reach_n5: bool = False,
    ) -> None:
        self.rng = random.Random(seed)
        self.start_holding_wrong_key = start_holding_wrong_key
        self.require_switch_for_n4 = require_switch_for_n4
        self.goal_unlock_door = goal_unlock_door
        self.goal_reach_n5 = goal_reach_n5
        self.reset()

    def reset(self) -> RelState:
        self.agent_node = 1  # n0
        self.key_red_node: int | None = 2  # n1
        self.key_blue_node: int | None = None if self.start_holding_wrong_key else 1
        self.held_item: int | None = 8 if self.start_holding_wrong_key else None
        self.door_state = 0  # 0=locked, 1=open (located at n3=4, blocks move to n4=5)
        self.switch_state = 0  # 0=off, 1=on (located at n2=3)
        self.steps = 0
        return self.to_relstate()

    def to_relstate(self) -> RelState:
        entities = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1},
            2: {self.ATTR_KIND: 1},
            3: {self.ATTR_KIND: 1},
            4: {self.ATTR_KIND: 1},
            5: {self.ATTR_KIND: 1},
            6: {self.ATTR_KIND: 1},
            7: {self.ATTR_KIND: 2, self.ATTR_COLOR: 1},
            8: {self.ATTR_KIND: 2, self.ATTR_COLOR: 2},
            9: {self.ATTR_KIND: 3, self.ATTR_COLOR: 1, self.ATTR_STATE: self.door_state},
            10: {self.ATTR_KIND: 4, self.ATTR_STATE: self.switch_state},
        }
        edges: set[tuple[int, int, int]] = set()
        for a, b in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6)):
            edges.add((a, self.REL_LINKED, b))
            edges.add((b, self.REL_LINKED, a))
        edges.add((0, self.REL_AT, self.agent_node))
        if self.key_red_node is not None:
            edges.add((7, self.REL_AT, self.key_red_node))
        if self.key_blue_node is not None:
            edges.add((8, self.REL_AT, self.key_blue_node))
        if self.held_item is not None:
            edges.add((0, self.REL_HOLDS, self.held_item))
        edges.add((9, self.REL_AT, 4))  # door at n3
        edges.add((10, self.REL_AT, 3))  # switch at n2

        avail: list[ActionCall] = []
        for n in (1, 2, 3, 4, 5, 6):
            avail.append(ActionCall(self.ACT_MOVE, (n,)))
        for item in (7, 8):
            avail.append(ActionCall(self.ACT_PICKUP, (item,)))
            avail.append(ActionCall(self.ACT_DROP, (item,)))
        avail.append(ActionCall(self.ACT_UNLOCK, (9,)))
        avail.append(ActionCall(self.ACT_FLIP, (10,)))

        goals: list[GoalLiteral] = []
        if self.goal_reach_n5:
            goals.append(GoalLiteral("edge_present", 0, self.REL_AT, 6, dst_is_entity=True))
        elif self.goal_unlock_door:
            goals.append(GoalLiteral("disc_eq", 9, self.ATTR_STATE, 1))

        done = self._is_done()
        return RelState(
            entities=entities,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=tuple(goals),
            goal_satisfied=done,
        )

    def _is_done(self) -> bool:
        if self.goal_reach_n5:
            return self.agent_node == 6
        if self.goal_unlock_door:
            return self.door_state == 1
        return False

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        aid = action.act_id
        args = action.args
        if aid == self.ACT_MOVE and len(args) == 1:
            tgt = args[0]
            if abs(tgt - self.agent_node) == 1 and 1 <= tgt <= 6:
                blocked = False
                if self.agent_node == 4 and tgt == 5 and self.door_state == 0:
                    blocked = True
                if self.require_switch_for_n4 and self.agent_node == 3 and tgt == 4 and self.switch_state == 0:
                    blocked = True
                if not blocked:
                    self.agent_node = tgt
        elif aid == self.ACT_PICKUP and len(args) == 1:
            item = args[0]
            if self.held_item is None:
                if item == 7 and self.key_red_node == self.agent_node:
                    self.key_red_node = None
                    self.held_item = 7
                elif item == 8 and self.key_blue_node == self.agent_node:
                    self.key_blue_node = None
                    self.held_item = 8
        elif aid == self.ACT_DROP and len(args) == 1:
            item = args[0]
            if self.held_item == item:
                self.held_item = None
                if item == 7:
                    self.key_red_node = self.agent_node
                elif item == 8:
                    self.key_blue_node = self.agent_node
        elif aid == self.ACT_UNLOCK and len(args) == 1:
            door = args[0]
            if door == 9 and self.agent_node == 4 and self.door_state == 0:
                # Requires holding matching color key (key_red == 7, color 1 == door color 1)!
                if self.held_item == 7:
                    self.door_state = 1
        elif aid == self.ACT_FLIP and len(args) == 1:
            sw = args[0]
            if sw == 10 and self.agent_node == 3:
                self.switch_state = 1 - self.switch_state

        done = self._is_done()
        reward = 1.0 if done else 0.0
        return self.to_relstate(), reward, done


# ---------------------------------------------------------------------------
# Dev-D2a: 2D Orientation-Gated Grid Navigation & Co-Mutating Floor Toggle
# ---------------------------------------------------------------------------

class VectorShiftGridWorld:
    """5x5 2D orientation-gated grid world.

    Actions:
      0: turn_left  (dir = (dir - 1) % 4)
      1: turn_right (dir = (dir + 1) % 4)
      2: forward    (move 1 step in facing dir; blocked by walls or locked door)
      3: pickup     (picks up adjacent key if hands empty)
      4: toggle     (opens adjacent door if unlocked or holding matching key)
    Optional `floor_switch_pos`: stepping onto this cell co-mutates `switch.state` (testing CEGAR!).
    """

    ATTR_TYPE = 0
    ATTR_COLOR = 1
    ATTR_DIR = 2
    ATTR_STATE = 3

    FIBER_COORD = 0
    REL_HOLDS = 0

    DIRS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))

    def __init__(
        self,
        *,
        size: int = 5,
        with_door_and_key: bool = False,
        floor_switch_pos: tuple[int, int] | None = None,
        goal_pos: tuple[int, int] = (3, 3),
        reversible_door: bool = False,
        with_goal_entity: bool = False,
        randomize_color: bool = False,
        occlude_on_overlap: bool = False,
        uniform_wall_attrs: bool = False,
        seed: int = 0,
    ) -> None:
        self.size = size
        self.with_door_and_key = with_door_and_key
        self.floor_switch_pos = floor_switch_pos
        self.goal_pos = goal_pos
        self.reversible_door = reversible_door
        self.with_goal_entity = with_goal_entity
        self.randomize_color = randomize_color
        self.occlude_on_overlap = occlude_on_overlap
        self.uniform_wall_attrs = uniform_wall_attrs
        self._rng = random.Random(seed)
        self.reset()

    def reset(self) -> RelState:
        self.agent_pos = (1, 1)
        self.agent_dir = 0  # East
        self.walls: set[tuple[int, int]] = set()
        for i in range(self.size):
            self.walls.add((i, 0))
            self.walls.add((i, self.size - 1))
            self.walls.add((0, i))
            self.walls.add((self.size - 1, i))
        self.door_pos: tuple[int, int] | None = (2, 2) if self.with_door_and_key else None
        if self.with_door_and_key:
            for y in range(1, self.size - 1):
                if (2, y) != self.door_pos:
                    self.walls.add((2, y))
        self.door_open = False
        # 3-state door when reversible_door=True: 0=open, 1=closed, 2=locked
        self.door_state_val = 2 if self.reversible_door else 0
        self.key_color = self._rng.randrange(6) if self.randomize_color else 1
        self.key_pos: tuple[int, int] | None = (1, 3) if self.with_door_and_key else None
        self.holding_key = False
        self.switch_on = False
        self.steps = 0
        return self.to_relstate()

    def to_relstate(self) -> RelState:
        entities: list[int] = [0]
        disc: dict[int, dict[int, int]] = {0: {self.ATTR_TYPE: 0, self.ATTR_DIR: self.agent_dir}}
        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_COORD: (float(self.agent_pos[0]), float(self.agent_pos[1]))}
        }
        edges: set[tuple[int, int, int]] = set()

        eid = 1
        for wx, wy in sorted(self.walls):
            entities.append(eid)
            if self.uniform_wall_attrs:
                disc[eid] = {self.ATTR_TYPE: 1, self.ATTR_COLOR: 0, self.ATTR_STATE: 0}
            else:
                disc[eid] = {self.ATTR_TYPE: 1}
            cont[eid] = {self.FIBER_COORD: (float(wx), float(wy))}
            eid += 1

        if self.door_pos is not None:
            self._door_eid = eid
            if not (self.occlude_on_overlap and self.agent_pos == self.door_pos):
                entities.append(eid)
                d_st = self.door_state_val if self.reversible_door else (1 if self.door_open else 0)
                disc[eid] = {
                    self.ATTR_TYPE: 2,
                    self.ATTR_COLOR: self.key_color,
                    self.ATTR_STATE: d_st,
                }
                cont[eid] = {self.FIBER_COORD: (float(self.door_pos[0]), float(self.door_pos[1]))}
            eid += 1
        else:
            self._door_eid = -1

        if self.with_door_and_key:
            self._key_eid = eid
            entities.append(eid)
            disc[eid] = {self.ATTR_TYPE: 3, self.ATTR_COLOR: self.key_color}
            if self.key_pos is not None:
                cont[eid] = {self.FIBER_COORD: (float(self.key_pos[0]), float(self.key_pos[1]))}
            else:
                cont[eid] = {}
                if self.holding_key:
                    edges.add((0, self.REL_HOLDS, eid))
            eid += 1
        else:
            self._key_eid = -1

        if self.with_goal_entity:
            self._goal_eid = eid
            if not (self.occlude_on_overlap and self.agent_pos == self.goal_pos):
                entities.append(eid)
                disc[eid] = {self.ATTR_TYPE: 5, self.ATTR_COLOR: 2}
                cont[eid] = {self.FIBER_COORD: (float(self.goal_pos[0]), float(self.goal_pos[1]))}
            eid += 1
        else:
            self._goal_eid = -1

        if self.floor_switch_pos is not None:
            self._sw_eid = eid
            entities.append(eid)
            disc[eid] = {self.ATTR_TYPE: 4, self.ATTR_STATE: 1 if self.switch_on else 0}
            cont[eid] = {
                self.FIBER_COORD: (float(self.floor_switch_pos[0]), float(self.floor_switch_pos[1]))
            }
            eid += 1
        else:
            self._sw_eid = -1

        avail = tuple(ActionCall(a, ()) for a in range(5))
        goal = (
            GoalLiteral("cont_target", 0, self.FIBER_COORD, (float(self.goal_pos[0]), float(self.goal_pos[1]))),
        )
        done = self.agent_pos == self.goal_pos
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(edges),
            coord_fibers=(self.FIBER_COORD,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        aid = action.act_id
        dx, dy = self.DIRS[self.agent_dir]
        front = (self.agent_pos[0] + int(dx), self.agent_pos[1] + int(dy))

        if aid == 0:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif aid == 1:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif aid == 2:
            blocked = (
                front in self.walls
                or (self.door_pos is not None and front == self.door_pos and not self.door_open)
                or (self.key_pos is not None and front == self.key_pos)
            )
            if not blocked:
                self.agent_pos = front
                if self.floor_switch_pos is not None and self.agent_pos == self.floor_switch_pos:
                    self.switch_on = not self.switch_on
        elif aid == 3:
            if not self.holding_key and self.key_pos is not None and front == self.key_pos:
                self.holding_key = True
                self.key_pos = None
        elif aid == 4:
            if self.door_pos is not None and front == self.door_pos:
                if self.reversible_door:
                    if self.door_state_val == 2 and self.holding_key:
                        self.door_state_val = 0
                        self.door_open = True
                    elif self.door_state_val == 1:
                        self.door_state_val = 0
                        self.door_open = True
                    elif self.door_state_val == 0:
                        self.door_state_val = 1
                        self.door_open = False
                elif not self.door_open and self.holding_key:
                    self.door_open = True

        done = self.agent_pos == self.goal_pos
        return self.to_relstate(), (1.0 if done else 0.0), done


# ---------------------------------------------------------------------------
# Dev-D2b: Episodic Latent-Parameter Vector Shifts (Scope Splitting + EC^2)
# ---------------------------------------------------------------------------

class VectorShiftEpisodicWorld:
    """Minimal multi-trial episodic shift world testing Scope Splitting & EC^2 probing.

    Each episode samples a fresh hidden bijection mapping 4 token colors `{0,1,2,3}`
    to 2D shifts `{(+2,0), (-2,0), (0,+2), (0,-2)}` on 2D corners `{-1,+1}^2`.
    Reward on `deposit(obj)` is `2*x + 2*y + (4 if x==1 and y==1 else 0)` (max = +8, min = -4).
    """

    ATTR_KIND = 0
    ATTR_COLOR = 1
    FIBER_VEC = 0

    ACT_SHIFT = 0    # args=(obj_eid, token_eid)
    ACT_DEPOSIT = 1  # args=(obj_eid,)

    SHIFTS = ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0))

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.color_to_shift: dict[int, tuple[float, float]] = {}
        self.reset_episode()

    def reset_episode(self) -> RelState:
        perm = list(self.SHIFTS)
        self.rng.shuffle(perm)
        self.color_to_shift = {c: perm[c] for c in range(4)}
        return self.reset_trial()

    def reset_trial(self) -> RelState:
        corners = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
        self.objs: dict[int, tuple[float, float]] = {
            0: self.rng.choice(corners[:3]),
            1: self.rng.choice(corners[:3]),
        }
        # 6 consumable shift tokens (covering all 4 colors)
        colors = [0, 1, 2, 3, self.rng.randrange(4), self.rng.randrange(4)]
        self.tokens: dict[int, int] = {10 + i: c for i, c in enumerate(colors)}
        self.steps = 0
        return self.to_relstate()

    def _reward_of(self, vec: tuple[float, float]) -> float:
        x, y = vec
        bonus = 4.0 if (x > 0.5 and y > 0.5) else 0.0
        return 2.0 * x + 2.0 * y + bonus

    def to_relstate(self) -> RelState:
        entities = tuple(sorted(self.objs.keys())) + tuple(sorted(self.tokens.keys()))
        disc: dict[int, dict[int, int]] = {}
        cont: dict[int, dict[int, tuple[float, ...]]] = {}
        for oid, vec in self.objs.items():
            disc[oid] = {self.ATTR_KIND: 0}
            cont[oid] = {self.FIBER_VEC: vec}
        for tid, col in self.tokens.items():
            disc[tid] = {self.ATTR_KIND: 1, self.ATTR_COLOR: col}
            cont[tid] = {}
        avail: list[ActionCall] = []
        for oid in sorted(self.objs.keys()):
            avail.append(ActionCall(self.ACT_DEPOSIT, (oid,)))
            for tid in sorted(self.tokens.keys()):
                avail.append(ActionCall(self.ACT_SHIFT, (oid, tid)))
        return RelState(
            entities=entities,
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=tuple(avail),
            goal=(GoalLiteral("maximize_reward", -1, 0, 0),),
            goal_satisfied=len(self.objs) == 0,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        reward = 0.0
        if action.act_id == self.ACT_DEPOSIT and len(action.args) == 1:
            oid = action.args[0]
            if oid in self.objs:
                reward = self._reward_of(self.objs.pop(oid))
        elif action.act_id == self.ACT_SHIFT and len(action.args) == 2:
            oid, tid = action.args
            if oid in self.objs and tid in self.tokens:
                col = self.tokens.pop(tid)
                dx, dy = self.color_to_shift[col]
                x, y = self.objs[oid]
                nx, ny = x + dx, y + dy
                if -1.1 <= nx <= 1.1 and -1.1 <= ny <= 1.1:
                    self.objs[oid] = (nx, ny)
        done = len(self.objs) == 0 or self.steps >= 10
        return self.to_relstate(), reward, done


# ---------------------------------------------------------------------------
# Dev-D2c: Toy Prompt Grounding World (Unary & Relational Pivot Prompts)
# ---------------------------------------------------------------------------

class VectorShiftPromptWorld:
    """Minimal 5x5 grid with disjoint `prompt_tokens` and delayed terminal reward `r_T > 0`.

    Supports:
      - Unary prompts: `(TOK_GOTO, TOK_RED, TOK_BOX)` or `(TOK_PICKUP, TOK_BLUE, TOK_KEY)`
      - Relational pivot prompts: `(TOK_PICKUP, TOK_BOX, TOK_LEFT_OF, TOK_BLUE, TOK_KEY)`
        where TWO identical red boxes exist and only one is left of the blue key!
    """

    ATTR_TYPE = 0
    ATTR_COLOR = 1
    FIBER_COORD = 0
    REL_HOLDS = 0

    # Disjoint prompt token vocabulary (starting at 500 to guarantee disjointness from attr vals 0..5)
    TOK_GOTO = 500
    TOK_PICKUP = 501
    TOK_RED = 510
    TOK_BLUE = 511
    TOK_GREEN = 512
    TOK_BOX = 520
    TOK_KEY = 521
    TOK_LEFT_OF = 530
    TOK_THE = 540
    TOK_UP = 541
    TOK_EGO_FRONT = 550
    TOK_EGO_BEHIND = 551
    TOK_EGO_LEFT = 552
    TOK_EGO_RIGHT = 553

    # 4 cardinal move actions + pickup(target) for fast Dev-D2c prompt testing
    ACT_E = 0
    ACT_S = 1
    ACT_W = 2
    ACT_N = 3
    ACT_PICKUP = 4

    DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.reset(relational=False)

    def reset(self, *, relational: bool = False, mode: str | None = None) -> RelState:
        eff_mode = mode if mode is not None else ("relational" if relational else "unary")
        self.relational = eff_mode == "relational"
        self.prompt_mode = eff_mode
        self.agent_pos = (2, 2)
        self.holding: int | None = None
        self.steps = 0

        if eff_mode == "unary":
            # 3 distinct objects
            objs = [
                (1, (1, 1), 1, 1),  # eid=1, red box (type=1, color=1)
                (2, (3, 1), 2, 2),  # eid=2, blue key (type=2, color=2)
                (3, (1, 3), 1, 3),  # eid=3, green box (type=1, color=3)
            ]
            self.objects = {eid: {"pos": pos, "type": tp, "color": col} for eid, pos, tp, col in objs}
            self.target_eid = self.rng.choice([1, 2, 3])
            self.task_verb = self.rng.choice([self.TOK_GOTO, self.TOK_PICKUP])
            col_tok = {1: self.TOK_RED, 2: self.TOK_BLUE, 3: self.TOK_GREEN}[self.objects[self.target_eid]["color"]]
            tp_tok = {1: self.TOK_BOX, 2: self.TOK_KEY}[self.objects[self.target_eid]["type"]]
            self.prompt = (self.task_verb, col_tok, tp_tok)
        elif eff_mode == "unary_5tok":
            # 5-token UNARY prompt (with filler tokens, e.g. "pick up the red key") — NO anchor!
            objs = [
                (1, (1, 1), 1, 1),
                (2, (3, 1), 2, 2),
                (3, (1, 3), 1, 3),
                (4, (3, 3), 2, 1),
            ]
            self.objects = {eid: {"pos": pos, "type": tp, "color": col} for eid, pos, tp, col in objs}
            self.target_eid = self.rng.choice([1, 2, 3, 4])
            self.task_verb = self.TOK_PICKUP
            col_tok = {1: self.TOK_RED, 2: self.TOK_BLUE, 3: self.TOK_GREEN}[self.objects[self.target_eid]["color"]]
            tp_tok = {1: self.TOK_BOX, 2: self.TOK_KEY}[self.objects[self.target_eid]["type"]]
            self.prompt = (self.TOK_PICKUP, self.TOK_UP, self.TOK_THE, col_tok, tp_tok)
        elif eff_mode == "egocentric":
            # Two identical-attribute targets at opposite cardinal directions from agent_pos=(2,2)
            col_v = self.rng.choice([1, 2, 3])
            tp_v = self.rng.choice([1, 2])
            col_tok = {1: self.TOK_RED, 2: self.TOK_BLUE, 3: self.TOK_GREEN}[col_v]
            tp_tok = {1: self.TOK_BOX, 2: self.TOK_KEY}[tp_v]
            # Place 2 identical objects on opposite sides of (2, 2)
            dir_specs = [
                (self.TOK_EGO_FRONT, (4, 2), (0, 2)),
                (self.TOK_EGO_BEHIND, (0, 2), (4, 2)),
                (self.TOK_EGO_RIGHT, (2, 4), (2, 0)),
                (self.TOK_EGO_LEFT, (2, 0), (2, 4)),
            ]
            dtok, tpos, dpos = self.rng.choice(dir_specs)
            self.objects = {
                1: {"pos": tpos, "type": tp_v, "color": col_v},
                2: {"pos": dpos, "type": tp_v, "color": col_v},
                3: {"pos": (1, 1), "type": 3 - tp_v, "color": (col_v % 3) + 1},
            }
            self.target_eid = 1
            self.task_verb = self.TOK_PICKUP
            self.prompt = (self.TOK_PICKUP, self.TOK_UP, self.TOK_THE, col_tok, tp_tok, dtok)
        else:
            # Two identical red boxes: eid=1 at (1, 1) is LEFT OF blue key eid=3 at (2, 1);
            # distractor red box eid=2 at (3, 3) is NOT left of blue key!
            self.objects = {
                1: {"pos": (1, 1), "type": 1, "color": 1},
                2: {"pos": (3, 3), "type": 1, "color": 1},
                3: {"pos": (2, 1), "type": 2, "color": 2},
            }
            self.target_eid = 1
            self.task_verb = self.TOK_PICKUP
            self.prompt = (self.TOK_PICKUP, self.TOK_RED, self.TOK_BOX, self.TOK_LEFT_OF, self.TOK_BLUE, self.TOK_KEY)

        return self.to_relstate()

    def to_relstate(self) -> RelState:
        entities = (0,) + tuple(sorted(self.objects.keys()))
        disc: dict[int, dict[int, int]] = {0: {self.ATTR_TYPE: 0}}
        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_COORD: (float(self.agent_pos[0]), float(self.agent_pos[1]))}
        }
        edges: set[tuple[int, int, int]] = set()
        for eid, info in self.objects.items():
            disc[eid] = {self.ATTR_TYPE: info["type"], self.ATTR_COLOR: info["color"]}
            if info["pos"] is not None:
                cont[eid] = {self.FIBER_COORD: (float(info["pos"][0]), float(info["pos"][1]))}
            else:
                cont[eid] = {}
        if self.holding is not None:
            edges.add((0, self.REL_HOLDS, self.holding))

        avail = tuple(ActionCall(a, ()) for a in range(5))
        return RelState(
            entities=entities,
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(edges),
            coord_fibers=(self.FIBER_COORD,),
            focal_entities=(0,),
            available_actions=avail,
            goal=(),  # Pure prompt task — NO structured goal given!
            prompt_tokens=self.prompt,
            goal_satisfied=self._is_done(),
        )

    def _is_done(self) -> bool:
        if self.task_verb == self.TOK_PICKUP:
            return self.holding == self.target_eid
        pos = self.objects[self.target_eid]["pos"]
        if pos is None:
            return False
        return abs(self.agent_pos[0] - pos[0]) + abs(self.agent_pos[1] - pos[1]) == 1

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        aid = action.act_id
        if 0 <= aid <= 3:
            dx, dy = self.DELTAS[aid]
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            occ = {info["pos"] for info in self.objects.values() if info["pos"] is not None}
            if 0 <= nx < 5 and 0 <= ny < 5 and (nx, ny) not in occ:
                self.agent_pos = (nx, ny)
        elif aid == self.ACT_PICKUP and self.holding is None:
            for eid, info in self.objects.items():
                pos = info["pos"]
                if pos is not None and abs(self.agent_pos[0] - pos[0]) + abs(self.agent_pos[1] - pos[1]) == 1:
                    self.holding = eid
                    info["pos"] = None
                    break

        done = self._is_done()
        reward = 1.0 if done else 0.0
        return self.to_relstate(), reward, done


# ---------------------------------------------------------------------------
# Dev-D1b: 2-Step Sequential Consume + State-Change Craft World
# ---------------------------------------------------------------------------

class TwoStageCraftWorld:
    """5-node graph testing 2-step sequential ingredient consumption + state progression.

    Entities:
      0: focal agent
      1..5: nodes n0..n4
      6: item A (kind=2, flavor=1) at n1
      7: item B (kind=2, flavor=2) at n3
      8: distractor item C (kind=2, flavor=3) at n0 (held at start if clobber_start=True)
      9: crucible (kind=3, stage=0 -> 1 -> 2) at n2
    """

    ATTR_KIND = 0
    ATTR_FLAVOR = 1
    ATTR_STAGE = 2

    REL_LINKED = 0
    REL_AT = 1
    REL_HOLDS = 2

    ACT_MOVE = 0
    ACT_PICKUP = 1
    ACT_DROP = 2
    ACT_CRAFT = 3

    def __init__(self, seed: int = 0, *, clobber_start: bool = False) -> None:
        self.rng = random.Random(seed)
        self.clobber_start = clobber_start
        self.reset(clobber_start=clobber_start)

    def reset(self, *, clobber_start: bool | None = None) -> RelState:
        if clobber_start is not None:
            self.clobber_start = clobber_start
        self.agent_node = 1
        self.item_nodes: dict[int, int | None] = {
            6: 2,
            7: 4,
            8: None if self.clobber_start else 1,
        }
        self.alive_items: set[int] = {6, 7, 8}
        self.held: int | None = 8 if self.clobber_start else None
        self.stage = 0
        self.steps = 0
        return self.to_relstate()

    def to_relstate(self) -> RelState:
        entities = [0, 1, 2, 3, 4, 5] + sorted(self.alive_items) + [9]
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1},
            2: {self.ATTR_KIND: 1},
            3: {self.ATTR_KIND: 1},
            4: {self.ATTR_KIND: 1},
            5: {self.ATTR_KIND: 1},
            9: {self.ATTR_KIND: 3, self.ATTR_STAGE: self.stage},
        }
        flavors = {6: 1, 7: 2, 8: 3}
        for iid in self.alive_items:
            disc[iid] = {self.ATTR_KIND: 2, self.ATTR_FLAVOR: flavors[iid]}

        edges: set[tuple[int, int, int]] = set()
        for a, b in ((1, 2), (2, 3), (3, 4), (4, 5)):
            edges.add((a, self.REL_LINKED, b))
            edges.add((b, self.REL_LINKED, a))
        edges.add((0, self.REL_AT, self.agent_node))
        edges.add((9, self.REL_AT, 3))  # crucible at n2 (eid=3)
        for iid in self.alive_items:
            nd = self.item_nodes.get(iid)
            if nd is not None:
                edges.add((iid, self.REL_AT, nd))
        if self.held is not None and self.held in self.alive_items:
            edges.add((0, self.REL_HOLDS, self.held))

        avail: list[ActionCall] = [ActionCall(self.ACT_MOVE, (n,)) for n in (1, 2, 3, 4, 5)]
        for iid in sorted(self.alive_items):
            avail.append(ActionCall(self.ACT_PICKUP, (iid,)))
            avail.append(ActionCall(self.ACT_DROP, (iid,)))
        avail.append(ActionCall(self.ACT_CRAFT, (9,)))

        done = self.stage == 2
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=(GoalLiteral("disc_eq", 9, self.ATTR_STAGE, 2),),
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        aid = action.act_id
        args = action.args
        if aid == self.ACT_MOVE and len(args) == 1:
            tgt = args[0]
            if 1 <= tgt <= 5 and abs(tgt - self.agent_node) == 1:
                self.agent_node = tgt
        elif aid == self.ACT_PICKUP and len(args) == 1:
            iid = args[0]
            if self.held is None and iid in self.alive_items and self.item_nodes.get(iid) == self.agent_node:
                self.item_nodes[iid] = None
                self.held = iid
        elif aid == self.ACT_DROP and len(args) == 1:
            iid = args[0]
            if self.held == iid and iid in self.alive_items:
                self.held = None
                self.item_nodes[iid] = self.agent_node
        elif aid == self.ACT_CRAFT and len(args) == 1 and args[0] == 9:
            if self.agent_node == 3:
                if self.stage == 0 and self.held == 6:
                    self.stage = 1
                    self.alive_items.discard(6)
                    self.held = None
                elif self.stage == 1 and self.held == 7:
                    self.stage = 2
                    self.alive_items.discard(7)
                    self.held = None

        done = self.stage == 2
        return self.to_relstate(), (1.0 if done else 0.0), done


# ---------------------------------------------------------------------------
# Dev-D2d: Multi-Entity Push Grid World (BoxPush-style Co-Mutation)
# ---------------------------------------------------------------------------

class VectorShiftPushWorld:
    """6x6 grid with either 4 cardinal 0-arg moves or orientation-gated turn/forward pushing."""

    ATTR_TYPE = 0
    ATTR_DIR = 1
    FIBER_COORD = 0
    DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, seed: int = 0, *, size: int = 6, oriented: bool = False) -> None:
        self.rng = random.Random(seed)
        self.size = size
        self.oriented = oriented
        self.agent_dir = 0
        self.reset()

    def reset(self) -> RelState:
        self.walls: set[tuple[int, int]] = set()
        for i in range(self.size):
            self.walls.add((i, 0))
            self.walls.add((i, self.size - 1))
            self.walls.add((0, i))
            self.walls.add((self.size - 1, i))
        # Crate starts in interior [2..size-3] so it is pushable in all 4 directions
        cx = self.rng.randint(2, self.size - 3)
        cy = self.rng.randint(2, self.size - 3)
        self.crate_pos = (cx, cy)
        # Goal is 1-2 steps away from crate in interior [1..size-2]
        interior = [
            (x, y)
            for x in range(1, self.size - 1)
            for y in range(1, self.size - 1)
            if (x, y) != self.crate_pos
        ]
        self.goal_pos = self.rng.choice(interior)
        # Agent starts on a distinct interior cell
        agent_cands = [p for p in interior if p != self.goal_pos]
        self.agent_pos = self.rng.choice(agent_cands)
        self.agent_dir = self.rng.randrange(4) if self.oriented else 0
        self.steps = 0
        return self.to_relstate()

    def to_relstate(self) -> RelState:
        entities: list[int] = [0, 1]
        agent_disc: dict[int, int] = {self.ATTR_TYPE: 0}
        if self.oriented:
            agent_disc[self.ATTR_DIR] = self.agent_dir
        disc: dict[int, dict[int, int]] = {0: agent_disc, 1: {self.ATTR_TYPE: 2}}
        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_COORD: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
            1: {self.FIBER_COORD: (float(self.crate_pos[0]), float(self.crate_pos[1]))},
        }
        eid = 2
        for wx, wy in sorted(self.walls):
            entities.append(eid)
            disc[eid] = {self.ATTR_TYPE: 1}
            cont[eid] = {self.FIBER_COORD: (float(wx), float(wy))}
            eid += 1
        n_acts = 3 if self.oriented else 4
        avail = tuple(ActionCall(a, ()) for a in range(n_acts))
        done = self.crate_pos == self.goal_pos
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_COORD,),
            focal_entities=(0,),
            available_actions=avail,
            goal=(GoalLiteral("cont_target", 1, self.FIBER_COORD, (float(self.goal_pos[0]), float(self.goal_pos[1]))),),
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        dx, dy = 0, 0
        do_move = False
        if self.oriented:
            if action.act_id == 0:
                self.agent_dir = (self.agent_dir - 1) % 4
            elif action.act_id == 1:
                self.agent_dir = (self.agent_dir + 1) % 4
            elif action.act_id == 2:
                dx, dy = self.DELTAS[self.agent_dir]
                do_move = True
        elif 0 <= action.act_id < 4:
            dx, dy = self.DELTAS[action.act_id]
            do_move = True
        if do_move:
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if (nx, ny) not in self.walls:
                if (nx, ny) == self.crate_pos:
                    bx, by = self.crate_pos[0] + dx, self.crate_pos[1] + dy
                    if (bx, by) not in self.walls:
                        self.agent_pos = (nx, ny)
                        self.crate_pos = (bx, by)
                else:
                    self.agent_pos = (nx, ny)
        done = self.crate_pos == self.goal_pos
        return self.to_relstate(), (1.0 if done else 0.0), done


# ---------------------------------------------------------------------------
# Dev-D2e: 3D Rotated Cube with 6 Antipodal Modifiers, Missing Edges & STOP_TRIAL
# ---------------------------------------------------------------------------

class RotatedCubeStopWorld:
    """3D rotated cube episodic world testing:
      - O(3) per-episode orthogonal rotation + random polarity signs;
      - 6 consumable modifier colors (3 antipodal pairs along +-2*u_r);
      - 2 randomly missing cube edges per episode (state-conditioned blocking!);
      - Negative-reward stones (-3, -1) vs positive (+1, +15 bonus corner);
      - 0-arg STOP_TRIAL action allowing skipping negative-value stones;
      - Multi-fiber stones (1D fiber + 3D fiber).
    """

    ATTR_KIND = 0
    ATTR_COLOR = 1
    FIBER_SCALAR = 0
    FIBER_LATENT = 1

    ACT_APPLY = 0    # args=(stone_eid, mod_eid)
    ACT_HARVEST = 1  # args=(stone_eid,)
    ACT_STOP = 2     # args=()

    def __init__(
        self,
        seed: int = 0,
        *,
        continuous_episode: bool = False,
        n_trials: int = 8,
        force_first_neg: bool = False,
    ) -> None:
        self.rng = random.Random(seed)
        self.continuous_episode = continuous_episode
        self.n_trials = n_trials
        self.force_first_neg = force_first_neg
        self.trial_idx = 0
        self.R: list[list[float]] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.signs: tuple[int, int, int] = (1, 1, 1)
        self.color_to_delta: dict[int, tuple[float, float, float]] = {}
        self.missing_edges: set[tuple[tuple[int, int, int], int]] = set()
        self.reset_episode()

    def _sample_random_o3(self) -> list[list[float]]:
        import numpy as np

        rng_np = np.random.RandomState(self.rng.randrange(1_000_000))
        A = rng_np.randn(3, 3)
        Q, R_mat = np.linalg.qr(A)
        Q = Q @ np.diag(np.sign(np.diag(R_mat) + 1e-12))
        return Q.tolist()

    def _rot(self, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return tuple(
            sum(self.R[i][j] * v[j] for j in range(3)) for i in range(3)
        )  # type: ignore[return-value]

    def reset_episode(self) -> RelState:
        self.R = self._sample_random_o3()
        self.signs = (self.rng.choice([-1, 1]), self.rng.choice([-1, 1]), self.rng.choice([-1, 1]))
        base_deltas = [
            (2.0, 0.0, 0.0), (-2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0), (0.0, -2.0, 0.0),
            (0.0, 0.0, 2.0), (0.0, 0.0, -2.0),
        ]
        self.rng.shuffle(base_deltas)
        self.color_to_delta = {c: base_deltas[c] for c in range(6)}
        # Remove 2 random cube edges (canonical vertex, axis_idx) to test state-conditioned blocking
        verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        self.missing_edges = set()
        for _ in range(2):
            v = self.rng.choice(verts)
            ax = self.rng.randrange(3)
            self.missing_edges.add((v, ax))
        self.trial_idx = 0
        return self.reset_trial()

    @property
    def remaining_trials_in_episode(self) -> int:
        if not self.continuous_episode:
            return 1
        return max(0, self.n_trials - self.trial_idx)

    def reset_trial(self) -> RelState:
        verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        self.stones: dict[int, tuple[int, int, int]] = {
            0: self.rng.choice(verts),
            1: self.rng.choice(verts),
            2: self.rng.choice(verts),
        }
        if self.force_first_neg and self.trial_idx == 0:
            self.stones[0] = (-self.signs[0], -self.signs[1], -self.signs[2])
        # 8 consumable modifiers covering all 6 colors
        cols = [0, 1, 2, 3, 4, 5, self.rng.randrange(6), self.rng.randrange(6)]
        self.mods: dict[int, int] = {10 + i: c for i, c in enumerate(cols)}
        self.steps = 0
        self.stopped = False
        return self.to_relstate()

    def _reward_of(self, v: tuple[int, int, int]) -> float:
        s_coords = (v[0] * self.signs[0], v[1] * self.signs[1], v[2] * self.signs[2])
        tot = float(sum(s_coords))  # in {-3, -1, +1, +3}
        if s_coords == (1, 1, 1):
            tot += 12.0  # +15 bonus corner
        return tot

    def to_relstate(self) -> RelState:
        entities = tuple(sorted(self.stones.keys())) + tuple(sorted(self.mods.keys()))
        disc: dict[int, dict[int, int]] = {}
        cont: dict[int, dict[int, tuple[float, ...]]] = {}
        for sid, v in self.stones.items():
            disc[sid] = {self.ATTR_KIND: 0}
            rv = self._rot((float(v[0]), float(v[1]), float(v[2])))
            cont[sid] = {
                self.FIBER_SCALAR: (1.0,),  # secondary 1D fiber testing multi-fiber handling!
                self.FIBER_LATENT: rv,
            }
        for mid, col in self.mods.items():
            disc[mid] = {self.ATTR_KIND: 1, self.ATTR_COLOR: col}
            cont[mid] = {}
        avail: list[ActionCall] = [ActionCall(self.ACT_STOP, ())]
        for sid in sorted(self.stones.keys()):
            avail.append(ActionCall(self.ACT_HARVEST, (sid,)))
            for mid in sorted(self.mods.keys()):
                avail.append(ActionCall(self.ACT_APPLY, (sid, mid)))
        done = self.stopped or len(self.stones) == 0 or self.steps >= 16
        return RelState(
            entities=entities,
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=tuple(avail),
            goal=(GoalLiteral("maximize_reward", -1, 0, 0),),
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        reward = 0.0
        if action.act_id == self.ACT_STOP:
            self.stopped = True
        elif action.act_id == self.ACT_HARVEST and len(action.args) == 1:
            sid = action.args[0]
            if sid in self.stones:
                reward = self._reward_of(self.stones.pop(sid))
        elif action.act_id == self.ACT_APPLY and len(action.args) == 2:
            sid, mid = action.args
            if sid in self.stones and mid in self.mods:
                col = self.mods.pop(mid)
                dx, dy, dz = self.color_to_delta[col]
                vx, vy, vz = self.stones[sid]
                ax = 0 if abs(dx) > 0.5 else (1 if abs(dy) > 0.5 else 2)
                nx, ny, nz = vx + int(round(dx)), vy + int(round(dy)), vz + int(round(dz))
                if (
                    abs(nx) <= 1 and abs(ny) <= 1 and abs(nz) <= 1
                    and (self.stones[sid], ax) not in self.missing_edges
                ):
                    self.stones[sid] = (nx, ny, nz)
        trial_done = self.stopped or len(self.stones) == 0 or self.steps >= 16
        if self.continuous_episode:
            if trial_done:
                self.trial_idx += 1
                if self.trial_idx < self.n_trials:
                    return self.reset_trial(), reward, False
                return self.to_relstate(), reward, True
            return self.to_relstate(), reward, False
        return self.to_relstate(), reward, trial_done


# ---------------------------------------------------------------------------
# Dev-D2f: 8x8 Oriented Prompt World with 0-arg Drop, Cell-Indexed IDs & Twins
# ---------------------------------------------------------------------------

class OrientedPrompt8World:
    """8x8 oriented grid testing 0-arg drop, cell-indexed entity re-indexing,
    facing-gated 'goto' (cardinal + facing, NOT diagonal), and egocentric twins."""

    ATTR_TYPE = 0
    ATTR_COLOR = 1
    ATTR_DIR = 2
    FIBER_COORD = 0
    REL_HOLDS = 0

    DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    TOK_GOTO = 500
    TOK_PICKUP = 501
    TOK_RED = 510
    TOK_BLUE = 511
    TOK_GREEN = 512
    TOK_BOX = 520
    TOK_KEY = 521
    TOK_BALL = 522
    TOK_THE = 540
    TOK_UP = 541
    TOK_EGO_FRONT = 550
    TOK_EGO_BEHIND = 551
    TOK_EGO_LEFT = 552
    TOK_EGO_RIGHT = 553

    ACT_LEFT = 0
    ACT_RIGHT = 1
    ACT_FWD = 2
    ACT_PICKUP = 3
    ACT_DROP = 4

    def __init__(self, seed: int = 0, *, size: int = 8) -> None:
        self.rng = random.Random(seed)
        self.size = size
        self.reset(mode="pickup")

    def _cell_eid(self, x: int, y: int) -> int:
        return 100 + x * self.size + y

    def reset(self, *, mode: str = "pickup") -> RelState:
        self.mode = mode
        self.walls: set[tuple[int, int]] = set()
        for i in range(self.size):
            self.walls.add((i, 0))
            self.walls.add((i, self.size - 1))
            self.walls.add((0, i))
            self.walls.add((self.size - 1, i))
        self.agent_pos = (self.size // 2, self.size // 2)
        self.agent_dir = self.rng.randrange(4)
        self.holding: tuple[int, int, int] | None = None  # (eid, type, color)
        self.steps = 0

        # Place 5-6 objects in interior with cell-indexed entity IDs
        self.grid_objs: dict[tuple[int, int], tuple[int, int, int]] = {}
        ax, ay = self.agent_pos
        fx, fy = self.DIRS[self.agent_dir]
        # Right vector for (fx, fy) in screen coords (E=(1,0), S=(0,1), W=(-1,0), N=(0,-1)):
        # dir+1 is right, dir-1 is left
        rx, ry = self.DIRS[(self.agent_dir + 1) % 4]
        lx, ly = self.DIRS[(self.agent_dir - 1) % 4]
        bx, by = -fx, -fy

        t_type = self.rng.choice([1, 2, 3])
        t_col = self.rng.choice([1, 2, 3])
        col_tok = {1: self.TOK_RED, 2: self.TOK_BLUE, 3: self.TOK_GREEN}[t_col]
        tp_tok = {1: self.TOK_BOX, 2: self.TOK_KEY, 3: self.TOK_BALL}[t_type]

        def _clamp(px: int, py: int) -> tuple[int, int]:
            return (max(1, min(self.size - 2, px)), max(1, min(self.size - 2, py)))

        if mode == "pickup":
            # Egocentric twins: target in chosen egocentric direction, identical twin opposite!
            dir_choices = [
                (self.TOK_EGO_FRONT, _clamp(ax + 2 * fx, ay + 2 * fy), _clamp(ax + 2 * bx, ay + 2 * by)),
                (self.TOK_EGO_BEHIND, _clamp(ax + 2 * bx, ay + 2 * by), _clamp(ax + 2 * fx, ay + 2 * fy)),
                (self.TOK_EGO_LEFT, _clamp(ax + 2 * lx, ay + 2 * ly), _clamp(ax + 2 * rx, ay + 2 * ry)),
                (self.TOK_EGO_RIGHT, _clamp(ax + 2 * rx, ay + 2 * ry), _clamp(ax + 2 * lx, ay + 2 * ly)),
            ]
            dtok, tpos, dpos = self.rng.choice(dir_choices)
            self.target_eid = self._cell_eid(*tpos)
            self.grid_objs[tpos] = (self.target_eid, t_type, t_col)
            self.grid_objs[dpos] = (self._cell_eid(*dpos), t_type, t_col)
            self.prompt = (self.TOK_PICKUP, self.TOK_UP, self.TOK_THE, col_tok, tp_tok, dtok)
            self.task_verb = self.TOK_PICKUP
        else:
            # Unique target for facing-gated goto
            interior = [
                (x, y)
                for x in range(1, self.size - 1)
                for y in range(1, self.size - 1)
                if abs(x - ax) + abs(y - ay) >= 2
            ]
            tpos = self.rng.choice(interior)
            self.target_eid = self._cell_eid(*tpos)
            self.grid_objs[tpos] = (self.target_eid, t_type, t_col)
            self.prompt = (self.TOK_GOTO, self.TOK_THE, col_tok, tp_tok)
            self.task_verb = self.TOK_GOTO

        # Add 4 distractors of different (type, color)
        used = set(self.grid_objs.keys()) | {self.agent_pos}
        cands = [
            (x, y)
            for x in range(1, self.size - 1)
            for y in range(1, self.size - 1)
            if (x, y) not in used
        ]
        self.rng.shuffle(cands)
        n_added = 0
        for pos in cands:
            if n_added >= 4:
                break
            dt = self.rng.choice([1, 2, 3])
            dc = self.rng.choice([1, 2, 3])
            if dt == t_type and dc == t_col:
                dc = (dc % 3) + 1
            self.grid_objs[pos] = (self._cell_eid(*pos), dt, dc)
            n_added += 1

        self.target_pos: tuple[int, int] | None = None
        for pos, (eid, _dt, _dc) in self.grid_objs.items():
            if eid == self.target_eid:
                self.target_pos = pos
                break
        return self.to_relstate()

    def _front_pos(self) -> tuple[int, int]:
        dx, dy = self.DIRS[self.agent_dir]
        return (self.agent_pos[0] + dx, self.agent_pos[1] + dy)

    def _is_done(self) -> bool:
        if self.task_verb == self.TOK_PICKUP:
            return self.holding is not None and self.holding[0] == self.target_eid
        return self.target_pos is not None and self._front_pos() == self.target_pos

    def to_relstate(self) -> RelState:
        entities: list[int] = [0]
        disc: dict[int, dict[int, int]] = {0: {self.ATTR_TYPE: 0, self.ATTR_DIR: self.agent_dir}}
        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_COORD: (float(self.agent_pos[0]), float(self.agent_pos[1]))}
        }
        edges: set[tuple[int, int, int]] = set()

        weid = 1
        for wx, wy in sorted(self.walls):
            entities.append(weid)
            disc[weid] = {self.ATTR_TYPE: 9}
            cont[weid] = {self.FIBER_COORD: (float(wx), float(wy))}
            weid += 1

        for pos, (eid, tp, col) in sorted(self.grid_objs.items()):
            entities.append(eid)
            disc[eid] = {self.ATTR_TYPE: tp, self.ATTR_COLOR: col}
            cont[eid] = {self.FIBER_COORD: (float(pos[0]), float(pos[1]))}

        if self.holding is not None:
            heid, htp, hcol = self.holding
            entities.append(heid)
            disc[heid] = {self.ATTR_TYPE: htp, self.ATTR_COLOR: hcol}
            cont[heid] = {}
            edges.add((0, self.REL_HOLDS, heid))

        avail = tuple(ActionCall(a, ()) for a in range(5))
        return RelState(
            entities=tuple(entities),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(edges),
            coord_fibers=(self.FIBER_COORD,),
            focal_entities=(0,),
            available_actions=avail,
            goal=(),
            prompt_tokens=self.prompt,
            goal_satisfied=self._is_done(),
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self.steps += 1
        aid = action.act_id
        front = self._front_pos()
        if aid == self.ACT_LEFT:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif aid == self.ACT_RIGHT:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif aid == self.ACT_FWD:
            if front not in self.walls and front not in self.grid_objs:
                self.agent_pos = front
        elif aid == self.ACT_PICKUP:
            if self.holding is None and front in self.grid_objs:
                self.holding = self.grid_objs.pop(front)
                if self.holding[0] == self.target_eid:
                    self.target_pos = None
        elif aid == self.ACT_DROP:
            if self.holding is not None and front not in self.walls and front not in self.grid_objs:
                old_eid, htp, hcol = self.holding
                new_eid = self._cell_eid(*front)
                self.grid_objs[front] = (new_eid, htp, hcol)
                if old_eid == self.target_eid:
                    self.target_eid = new_eid
                    self.target_pos = front
                self.holding = None

        done = self._is_done()
        return self.to_relstate(), (1.0 if done else 0.0), done
