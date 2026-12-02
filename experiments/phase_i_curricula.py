"""Tier A Controlled Cross-Domain Curricula (`experiments/phase_i_curricula.py`).

Implements §3.2 of `docs/phase-i1-design.md`:
  - Curriculum `C1` (`Relational Witness + Hidden Enabler -> VaultHeistWorld`):
      * `Stage 1`: `D1_GraphCatalyst` (`10` eps, max `30` steps) -> induces `V1: WitnessAttrMatch` + `V3: AcquireWitnessAndApply`
      * `Stage 2`: `D2_HiddenBeacon` (`10` eps, max `30` steps) -> induces `V2: SetterSplit` + `LatentCausalMotif`
      * `Stage 3`: `D3_OrientedCorridor` (`10` eps, max `35` steps) -> induces `V3: NavAdjacentAndFace`
      * `Target C1`: `VaultHeistWorld` (`16` eps, max `50` steps) -> 2D oriented grid with color-coded keys/vaults
                     AND masked master power switch (`powered` omitted from `RelState`).
  - Curriculum `C2` (`Spatial Clearance + Diagnostic PSR Probe -> MagneticCratePushWorld`):
      * `Stage 1`: `D1_AntipodalSlider` (`10` eps, max `30` steps) -> induces `rho_inv` + `V1: ClearInDir`
      * `Stage 2`: `D2_DiagnosticStone` (`10` eps, max `30` steps) -> masked `anchored` bit (`p_0 = 0.5`),
                   1-step `inspect` probe + `demagnetize` -> induces `V2: DiagnosticTestSplit` + `V3: DiagnoseAndRepair`
      * `Target C2`: `MagneticCratePushWorld` (`16` eps, max `55` steps) -> 2D oriented crate pushing around obstacles
                     with half of episodes secretly magnetized (`magnetized` bit omitted from `RelState`).
  - Incompatible Controls (`C1_incompat`, `C2_incompat`): step/episode-matched orthogonal worlds
    lacking witness matching, hidden causal setters, and spatial clearance (`D_perp_1..3`).
  - Recycled-ID Stress Test (`C1_recycled_ids`): runs `C1` remapping every stage's raw `act_id`,
    `attr_id`, and `rel_id` into `{0..7}` with zero domain-boundary notification.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from src.general_core.types import ActionCall, GoalLiteral, RelState, RelStateScrambler


class RecycledIdScrambler:
    """Remaps all raw `act_id`, `attr_id`, `rel_id` into overlapping `{0..7}` per stage (zero boundary hint!)."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(int(seed))
        self._act_perm = list(range(8))
        self._attr_perm = list(range(8))
        self._rel_perm = list(range(8))
        self._rng.shuffle(self._act_perm)
        self._rng.shuffle(self._attr_perm)
        self._rng.shuffle(self._rel_perm)
        self._act_fwd: dict[int, int] = {}
        self._act_rev: dict[int, int] = {}
        self._attr_fwd: dict[int, int] = {}
        self._rel_fwd: dict[int, int] = {}

    def _map(self, raw: int, fwd: dict[int, int], perm: list[int], rev: dict[int, int] | None = None) -> int:
        if raw in fwd:
            return fwd[raw]
        idx = len(fwd)
        val = perm[idx] if idx < len(perm) else idx
        fwd[raw] = val
        if rev is not None:
            rev[val] = raw
        return val

    def scramble_state(self, state: RelState) -> RelState:
        disc = {
            e: {self._map(ak, self._attr_fwd, self._attr_perm): av for ak, av in ad.items()}
            for e, ad in state.disc_attrs.items()
        }
        edges = frozenset((s, self._map(r, self._rel_fwd, self._rel_perm), d) for s, r, d in state.edges)
        avail = tuple(ActionCall(self._map(a.act_id, self._act_fwd, self._act_perm, self._act_rev), a.args) for a in state.available_actions)
        goals = []
        for g in state.goal:
            if g.kind == "disc_eq":
                goals.append(GoalLiteral(g.kind, g.src, self._map(g.key, self._attr_fwd, self._attr_perm), g.target, g.dst_is_entity))
            elif g.kind == "edge_present":
                goals.append(GoalLiteral(g.kind, g.src, self._map(g.key, self._rel_fwd, self._rel_perm), g.target, g.dst_is_entity))
            else:
                goals.append(g)
        return RelState(
            entities=state.entities,
            disc_attrs=disc,
            cont_attrs=state.cont_attrs,
            edges=edges,
            coord_fibers=state.coord_fibers,
            focal_entities=state.focal_entities,
            available_actions=avail,
            goal=tuple(goals),
            prompt_tokens=state.prompt_tokens,
            goal_satisfied=state.goal_satisfied,
        )

    def unscramble_action(self, action: ActionCall) -> ActionCall:
        return ActionCall(self._act_rev[action.act_id], action.args)


# =============================================================================
# Curriculum C1 Worlds
# =============================================================================

_DIRS_2D = ((1, 0), (0, 1), (-1, 0), (0, -1))


class D1GraphCatalystWorld:
    """Non-spatial node-and-edge crafting world inducing `V1: WitnessAttrMatch` + `V3: AcquireWitnessAndApply`."""

    ACT_PICKUP = 0
    ACT_DROP = 1
    ACT_APPLY = 2
    ATTR_KIND = 0
    ATTR_TAG = 1
    ATTR_STATE = 2
    REL_HOLDING = 0

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        tags = [0, 1, 2]
        self._rng.shuffle(tags)
        self.item_tags = {1: tags[0], 2: tags[1], 3: tags[2]}
        self.chest_tag = self._rng.choice(tags)
        self.held: int | None = None
        self.chest_open = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3, 4)
        disc = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1, self.ATTR_TAG: self.item_tags[1]},
            2: {self.ATTR_KIND: 1, self.ATTR_TAG: self.item_tags[2]},
            3: {self.ATTR_KIND: 1, self.ATTR_TAG: self.item_tags[3]},
            4: {self.ATTR_KIND: 2, self.ATTR_TAG: self.chest_tag, self.ATTR_STATE: 1 if self.chest_open else 0},
        }
        edges = frozenset({(0, self.REL_HOLDING, self.held)}) if self.held is not None else frozenset()
        avail = [
            ActionCall(self.ACT_PICKUP, (1,)),
            ActionCall(self.ACT_PICKUP, (2,)),
            ActionCall(self.ACT_PICKUP, (3,)),
            ActionCall(self.ACT_APPLY, (4,)),
        ]
        if self.held is not None:
            avail.append(ActionCall(self.ACT_DROP, (self.held,)))
        goal = (GoalLiteral("disc_eq", 4, self.ATTR_STATE, 1),)
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=edges,
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=goal,
            goal_satisfied=self.chest_open,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_PICKUP and action.args and action.args[0] in self.item_tags:
            self.held = action.args[0]
        elif action.act_id == self.ACT_DROP and action.args and action.args[0] == self.held:
            self.held = None
        elif action.act_id == self.ACT_APPLY and action.args == (4,):
            if self.held is not None and self.item_tags.get(self.held) == self.chest_tag:
                self.chest_open = True
        done = self.chest_open
        return self._state(), (1.0 if done else 0.0), done


class D2HiddenBeaconWorld:
    """Non-spatial world with omitted `powered` bit (`p_0 = 0.0`) inducing `V2: SetterSplit` + `LatentCausalMotif`."""

    ACT_PULSE = 0
    ACT_OPEN = 1
    ATTR_KIND = 0
    ATTR_OPENED = 1

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self.powered = False  # OMITTED from RelState!
        self.opened = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3)
        disc = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1},  # beacon (powered bit omitted!)
            2: {self.ATTR_KIND: 2},  # decoy
            3: {self.ATTR_KIND: 3, self.ATTR_OPENED: 1 if self.opened else 0},
        }
        avail = (
            ActionCall(self.ACT_PULSE, (1,)),
            ActionCall(self.ACT_PULSE, (2,)),
            ActionCall(self.ACT_OPEN, (3,)),
        )
        goal = (GoalLiteral("disc_eq", 3, self.ATTR_OPENED, 1),)
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=self.opened,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_PULSE and action.args == (1,):
            self.powered = True
        elif action.act_id == self.ACT_OPEN and action.args == (3,):
            if self.powered:
                self.opened = True
        done = self.opened
        return self._state(), (1.0 if done else 0.0), done


class D3OrientedCorridorWorld:
    """2D oriented grid navigation around walls inducing `V3: NavAdjacentAndFace`."""

    ACT_TURN_L = 0
    ACT_TURN_R = 1
    ACT_FWD = 2
    ATTR_DIR = 0
    ATTR_KIND = 1
    FIBER_POS = 0

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.w = 5
        self.h = 5
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self.walls = {(2, 1), (2, 2)}
        free = [(x, y) for x in range(self.w) for y in range(self.h) if (x, y) not in self.walls]
        self.agent_pos = self._rng.choice([(0, y) for y in range(self.h)])
        self.goal_pos = self._rng.choice([(4, y) for y in range(self.h)])
        while self.goal_pos == self.agent_pos or self.goal_pos not in free:
            self.goal_pos = self._rng.choice(free)
        self.agent_dir = self._rng.randrange(4)
        return self._state()

    def _state(self) -> RelState:
        ents = [0]
        disc: dict[int, dict[int, int]] = {0: {self.ATTR_DIR: self.agent_dir}}
        cont: dict[int, dict[int, tuple[float, ...]]] = {0: {self.FIBER_POS: (float(self.agent_pos[0]), float(self.agent_pos[1]))}}
        eid = 1
        for wx, wy in sorted(self.walls):
            ents.append(eid)
            disc[eid] = {self.ATTR_KIND: 1}
            cont[eid] = {self.FIBER_POS: (float(wx), float(wy))}
            eid += 1
        done = self.agent_pos == self.goal_pos
        goal = (GoalLiteral("cont_target", 0, self.FIBER_POS, (float(self.goal_pos[0]), float(self.goal_pos[1]))),)
        avail = (ActionCall(self.ACT_TURN_L), ActionCall(self.ACT_TURN_R), ActionCall(self.ACT_FWD))
        return RelState(
            entities=tuple(ents),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_POS,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_TURN_L:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action.act_id == self.ACT_TURN_R:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action.act_id == self.ACT_FWD:
            dx, dy = _DIRS_2D[self.agent_dir]
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if 0 <= nx < self.w and 0 <= ny < self.h and (nx, ny) not in self.walls:
                self.agent_pos = (nx, ny)
        done = self.agent_pos == self.goal_pos
        return self._state(), (1.0 if done else 0.0), done


class VaultHeistWorld:
    """Target C1: 2D multi-room oriented grid with color-coded keys/vaults AND masked master power switch!"""

    ACT_TURN_L = 0
    ACT_TURN_R = 1
    ACT_FWD = 2
    ACT_PICKUP = 3
    ACT_INTERACT = 4
    ATTR_DIR = 0
    ATTR_KIND = 1
    ATTR_COLOR = 2
    ATTR_OPENED = 3
    FIBER_POS = 0

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.w = 5
        self.h = 4
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        # Partition wall with doorway gap at (2, 1)
        self.walls = {(2, 0), (2, 3)}
        colors = [0, 1, 2]
        self._rng.shuffle(colors)
        self.vault_color = colors[0]
        self.decoy_color = colors[1]

        self.agent_pos = (1, 1)
        self.agent_dir = self._rng.randrange(4)
        left_cells = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3)]
        self._rng.shuffle(left_cells)
        self.key_pos: dict[int, tuple[int, int] | None] = {
            1: left_cells[0],  # matching key
            2: left_cells[1],  # distractor key
        }
        self.key_colors = {1: self.vault_color, 2: self.decoy_color}
        self.switch_pos = left_cells[2]
        self.vault_pos = (4, self._rng.choice([1, 2]))
        self.held_key: int | None = None
        self.powered = False  # MASKED master power bit — omitted from RelState!
        self.vault_open = False
        return self._state()

    def _state(self) -> RelState:
        ents = [0, 1, 2, 3, 4]
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_DIR: self.agent_dir},
            1: {self.ATTR_KIND: 1, self.ATTR_COLOR: self.key_colors[1]},
            2: {self.ATTR_KIND: 1, self.ATTR_COLOR: self.key_colors[2]},
            3: {self.ATTR_KIND: 2},  # master power switch (powered omitted!)
            4: {self.ATTR_KIND: 3, self.ATTR_COLOR: self.vault_color, self.ATTR_OPENED: 1 if self.vault_open else 0},
        }
        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_POS: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
            3: {self.FIBER_POS: (float(self.switch_pos[0]), float(self.switch_pos[1]))},
            4: {self.FIBER_POS: (float(self.vault_pos[0]), float(self.vault_pos[1]))},
        }
        for kid in (1, 2):
            kp = self.key_pos[kid]
            if kp is not None:
                cont[kid] = {self.FIBER_POS: (float(kp[0]), float(kp[1]))}
        eid = 5
        for wx, wy in sorted(self.walls):
            ents.append(eid)
            disc[eid] = {self.ATTR_KIND: 4}
            cont[eid] = {self.FIBER_POS: (float(wx), float(wy))}
            eid += 1

        avail = (
            ActionCall(self.ACT_TURN_L),
            ActionCall(self.ACT_TURN_R),
            ActionCall(self.ACT_FWD),
            ActionCall(self.ACT_PICKUP),
            ActionCall(self.ACT_INTERACT),
        )
        goal = (GoalLiteral("disc_eq", 4, self.ATTR_OPENED, 1),)
        return RelState(
            entities=tuple(ents),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_POS,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=self.vault_open,
        )

    def _front_pos(self) -> tuple[int, int]:
        dx, dy = _DIRS_2D[self.agent_dir]
        return (self.agent_pos[0] + dx, self.agent_pos[1] + dy)

    def _occupied(self, pos: tuple[int, int]) -> bool:
        if pos in self.walls or pos == self.switch_pos or pos == self.vault_pos:
            return True
        if any(kp == pos for kp in self.key_pos.values()):
            return True
        return False

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_TURN_L:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action.act_id == self.ACT_TURN_R:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action.act_id == self.ACT_FWD:
            fp = self._front_pos()
            if 0 <= fp[0] < self.w and 0 <= fp[1] < self.h and not self._occupied(fp):
                self.agent_pos = fp
        elif action.act_id == self.ACT_PICKUP:
            fp = self._front_pos()
            for kid in (1, 2):
                if self.key_pos[kid] == fp:
                    # Swap if already holding another key
                    if self.held_key is not None:
                        self.key_pos[self.held_key] = fp
                    self.key_pos[kid] = None
                    self.held_key = kid
                    break
        elif action.act_id == self.ACT_INTERACT:
            fp = self._front_pos()
            if fp == self.switch_pos:
                self.powered = True
            elif fp == self.vault_pos:
                if self.powered and self.held_key is not None and self.key_colors[self.held_key] == self.vault_color:
                    self.vault_open = True
        done = self.vault_open
        return self._state(), (1.0 if done else 0.0), done


# =============================================================================
# Curriculum C2 Worlds
# =============================================================================


class D1AntipodalSliderWorld:
    """2D translation & obstacle pushing world inducing `rho_inv` + `V1: ClearInDir`."""

    ACT_RIGHT = 0
    ACT_DOWN = 1
    ACT_LEFT = 2
    ACT_UP = 3
    ATTR_KIND = 0
    FIBER_POS = 0

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.w = 5
        self.h = 5
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self.walls = {(2, 0), (2, 4)}
        self.block_pos = (2, 2)
        self.target_pos = self._rng.choice([(3, 2), (1, 2), (2, 3), (2, 1)])
        # Place agent adjacent or 1 step away
        starts = [(1, 2), (3, 2), (2, 1), (2, 3), (1, 1), (3, 3)]
        self.agent_pos = self._rng.choice([p for p in starts if p != self.block_pos])
        return self._state()

    def _state(self) -> RelState:
        ents = [0, 1]
        disc = {0: {self.ATTR_KIND: 0}, 1: {self.ATTR_KIND: 1}}
        cont = {
            0: {self.FIBER_POS: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
            1: {self.FIBER_POS: (float(self.block_pos[0]), float(self.block_pos[1]))},
        }
        eid = 2
        for wx, wy in sorted(self.walls):
            ents.append(eid)
            disc[eid] = {self.ATTR_KIND: 2}
            cont[eid] = {self.FIBER_POS: (float(wx), float(wy))}
            eid += 1
        done = self.block_pos == self.target_pos
        avail = (ActionCall(0), ActionCall(1), ActionCall(2), ActionCall(3))
        goal = (GoalLiteral("cont_target", 1, self.FIBER_POS, (float(self.target_pos[0]), float(self.target_pos[1]))),)
        return RelState(
            entities=tuple(ents),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_POS,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if 0 <= action.act_id < 4:
            dx, dy = _DIRS_2D[action.act_id]
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if 0 <= nx < self.w and 0 <= ny < self.h and (nx, ny) not in self.walls:
                if (nx, ny) == self.block_pos:
                    bx, by = self.block_pos[0] + dx, self.block_pos[1] + dy
                    if 0 <= bx < self.w and 0 <= by < self.h and (bx, by) not in self.walls:
                        self.block_pos = (bx, by)
                        self.agent_pos = (nx, ny)
                else:
                    self.agent_pos = (nx, ny)
        done = self.block_pos == self.target_pos
        return self._state(), (1.0 if done else 0.0), done


class D2DiagnosticStoneWorld:
    """Non-spatial object-processing world with masked `anchored` bit (`p_0=0.5`) inducing `V2: DiagnosticTestSplit`."""

    ACT_INSPECT = 0
    ACT_DEMAG = 1
    ACT_PROCESS = 2
    ATTR_KIND = 0
    ATTR_DONE = 1

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self._ep_cnt = 0
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        # Balanced 50/50 masked anchored state (omitted from RelState!)
        self.anchored = bool(self._ep_cnt % 2 == 1)
        self._ep_cnt += 1
        self.processed = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1)
        disc = {
            0: {self.ATTR_KIND: 0},
            1: {self.ATTR_KIND: 1, self.ATTR_DONE: 1 if self.processed else 0},
        }
        avail = (
            ActionCall(self.ACT_INSPECT, (1,)),
            ActionCall(self.ACT_DEMAG, (1,)),
            ActionCall(self.ACT_PROCESS, (1,)),
        )
        goal = (GoalLiteral("disc_eq", 1, self.ATTR_DONE, 1),)
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=self.processed,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        rew = 0.0
        if action.act_id == self.ACT_INSPECT and action.args == (1,):
            # 1-step non-destructive PSR probe: positive diagnostic ping when unanchored
            rew = 0.02 if not self.anchored else 0.0
        elif action.act_id == self.ACT_DEMAG and action.args == (1,):
            self.anchored = False
        elif action.act_id == self.ACT_PROCESS and action.args == (1,):
            if not self.anchored:
                self.processed = True
                rew = 1.0
        done = self.processed
        return self._state(), rew, done


class MagneticCratePushWorld:
    """Target C2: 2D oriented crate-pushing around obstacles with 50% secretly magnetized crates!

    Two crates must be pushed around obstacles to target docks; each crate starts secretly
    magnetized with probability 0.5 (balanced across episodes). Attempting to push a magnetized
    crate jams the floor (`done=True, solved=False`) unless `ACT_DEMAG` is applied first.
    `ACT_INSPECT` provides a non-destructive 1-step PSR probe (`+0.02` when clear, `0.0` when magnetized).
    """

    ACT_TURN_L = 0
    ACT_TURN_R = 1
    ACT_FWD = 2
    ACT_DEMAG = 3
    ACT_INSPECT = 4
    ACT_WAIT = 5
    ATTR_DIR = 0
    ATTR_KIND = 1
    FIBER_POS = 0

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self._ep_cnt = 0
        self.w = 5
        self.h = 5
        self.reset()
        self._ep_cnt = 0

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self.walls = {(2, 0), (2, 2), (2, 4)}
        self.crate_positions = {1: (2, 1), 2: (2, 3)}
        self.target_positions = {
            1: (self._rng.choice([3, 4]), 1),
            2: (self._rng.choice([3, 4]), 3),
        }
        self.agent_pos = (0, 2)
        self.agent_dir = self._rng.randrange(4)
        # Balanced 50% magnetism per crate across every 4 episodes: [(T,F), (F,T), (T,T), (F,F)]
        phase = self._ep_cnt % 4
        self.magnetized_map = {
            1: phase in (0, 2),
            2: phase in (1, 2),
        }
        self.crate_pos = self.crate_positions[1]
        self.target_pos = self.target_positions[1]
        self.magnetized = bool(self.magnetized_map[1] or self.magnetized_map[2])
        self.failed_mag_pushes = 0
        self.jammed = False
        self._ep_cnt += 1
        return self._state()

    def _state(self) -> RelState:
        ents = [0, 1, 2]
        disc = {
            0: {self.ATTR_DIR: self.agent_dir},
            1: {self.ATTR_KIND: 1},  # crate 1 (`magnetized` bit omitted!)
            2: {self.ATTR_KIND: 1},  # crate 2 (`magnetized` bit omitted!)
        }
        cont = {
            0: {self.FIBER_POS: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
            1: {self.FIBER_POS: (float(self.crate_positions[1][0]), float(self.crate_positions[1][1]))},
            2: {self.FIBER_POS: (float(self.crate_positions[2][0]), float(self.crate_positions[2][1]))},
        }
        eid = 3
        for wx, wy in sorted(self.walls):
            ents.append(eid)
            disc[eid] = {self.ATTR_KIND: 2}
            cont[eid] = {self.FIBER_POS: (float(wx), float(wy))}
            eid += 1
        solved = all(self.crate_positions[cid] == self.target_positions[cid] for cid in (1, 2))
        avail = (
            ActionCall(self.ACT_TURN_L),
            ActionCall(self.ACT_TURN_R),
            ActionCall(self.ACT_FWD),
            ActionCall(self.ACT_DEMAG),
            ActionCall(self.ACT_INSPECT),
            ActionCall(self.ACT_WAIT),
        )
        goal = (
            GoalLiteral("cont_target", 1, self.FIBER_POS, (float(self.target_positions[1][0]), float(self.target_positions[1][1]))),
            GoalLiteral("cont_target", 2, self.FIBER_POS, (float(self.target_positions[2][0]), float(self.target_positions[2][1]))),
        )
        return RelState(
            entities=tuple(ents),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_POS,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=solved,
        )

    def _front_pos(self) -> tuple[int, int]:
        dx, dy = _DIRS_2D[self.agent_dir]
        return (self.agent_pos[0] + dx, self.agent_pos[1] + dy)

    def _crate_at(self, pos: tuple[int, int]) -> int | None:
        for cid, cpos in self.crate_positions.items():
            if cpos == pos:
                return cid
        return None

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        rew = 0.0
        if action.act_id == self.ACT_TURN_L:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action.act_id == self.ACT_TURN_R:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action.act_id == self.ACT_INSPECT:
            cid = self._crate_at(self._front_pos())
            if cid is not None and not self.magnetized_map[cid]:
                rew = 0.02
        elif action.act_id == self.ACT_DEMAG:
            cid = self._crate_at(self._front_pos())
            if cid is not None:
                self.magnetized_map[cid] = False
        elif action.act_id == self.ACT_FWD:
            fp = self._front_pos()
            if 0 <= fp[0] < self.w and 0 <= fp[1] < self.h and fp not in self.walls:
                cid = self._crate_at(fp)
                if cid is not None:
                    if self.magnetized_map[cid]:
                        self.failed_mag_pushes += 1
                        self.jammed = True
                    else:
                        dx, dy = _DIRS_2D[self.agent_dir]
                        bx, by = fp[0] + dx, fp[1] + dy
                        if (
                            0 <= bx < self.w
                            and 0 <= by < self.h
                            and (bx, by) not in self.walls
                            and self._crate_at((bx, by)) is None
                        ):
                            self.crate_positions[cid] = (bx, by)
                            self.agent_pos = fp
                else:
                    self.agent_pos = fp
        self.crate_pos = self.crate_positions[1]
        self.magnetized = bool(self.magnetized_map[1] or self.magnetized_map[2])
        solved = all(self.crate_positions[cid] == self.target_positions[cid] for cid in (1, 2))
        done = solved or self.jammed
        if solved:
            rew = 1.0
        return self._state(), rew, done


# =============================================================================
# Incompatible Control Worlds (`D_perp_1..3` — Zero Witness/Setter/Clearance)
# =============================================================================


class CyclicPaintWorld:
    """Orthogonal multi-armed cyclic attribute-painting world (no witness, no hidden state, no clearance).

    When `min_steps > 0`, issues fresh random cyclic target shades within the same episode until
    `min_steps` interaction steps are reached, matching `D_perp` episode and step budgets to `C1`/`C2`.
    """

    ATTR_SHADE = 0

    def __init__(self, seed: int = 0, *, n_shades: int = 4, min_steps: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.n_shades = int(n_shades)
        self.min_steps = int(min_steps)
        self._steps = 0
        self._hits = 0
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        self._steps = 0
        self._hits = 0
        self.cur = self._rng.randrange(self.n_shades)
        self.tgt = (self.cur + self._rng.randint(1, self.n_shades - 1)) % self.n_shades
        return self._state()

    def _state(self, *, ep_done: bool = False) -> RelState:
        done = ep_done if self.min_steps > 0 else (self.cur == self.tgt)
        return RelState(
            entities=(0, 1),
            disc_attrs={0: {self.ATTR_SHADE: 0}, 1: {self.ATTR_SHADE: self.cur}},
            cont_attrs={},
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=(ActionCall(0, (1,)), ActionCall(1, (1,))),
            goal=(GoalLiteral("disc_eq", 1, self.ATTR_SHADE, self.tgt),),
            goal_satisfied=done,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        self._steps += 1
        if action.act_id == 0:
            self.cur = (self.cur + 1) % self.n_shades
        elif action.act_id == 1:
            self.cur = (self.cur - 1) % self.n_shades
        hit = self.cur == self.tgt
        if hit:
            self._hits += 1
        if self.min_steps > 0:
            done = self._steps >= self.min_steps
            if hit and not done:
                self.tgt = (self.cur + self._rng.randint(1, self.n_shades - 1)) % self.n_shades
            rew = 1.0 if (done and self._hits > 0) else 0.0
            return self._state(ep_done=done), rew, done
        return self._state(), (1.0 if hit else 0.0), hit


# =============================================================================
# Curriculum Specification & Unified Episode Runner
# =============================================================================


@dataclass(frozen=True)
class StageSpec:
    name: str
    world_cls: type
    episodes: int
    max_steps: int
    scrambler_seed_offset: int
    recycled_ids: bool = False
    world_kwargs: tuple[tuple[str, Any], ...] = ()


def build_c1_stages(*, recycled_ids: bool = False) -> tuple[list[StageSpec], StageSpec]:
    sources = [
        StageSpec("D1_GraphCatalyst", D1GraphCatalystWorld, 10, 30, 101, recycled_ids=recycled_ids),
        StageSpec("D2_HiddenBeacon", D2HiddenBeaconWorld, 10, 30, 202, recycled_ids=recycled_ids),
        StageSpec("D3_OrientedCorridor", D3OrientedCorridorWorld, 10, 35, 303, recycled_ids=recycled_ids),
    ]
    target = StageSpec("VaultHeistWorld", VaultHeistWorld, 16, 50, 404, recycled_ids=recycled_ids)
    return sources, target


def build_c1_incompat_stages() -> tuple[list[StageSpec], StageSpec]:
    # Matched episodes (30) AND interaction steps (300 >= C1 continual_full ~240 source steps)!
    sources = [
        StageSpec("D_perp_1", CyclicPaintWorld, 10, 30, 501, world_kwargs=(("n_shades", 6), ("min_steps", 12))),
        StageSpec("D_perp_2", CyclicPaintWorld, 10, 30, 502, world_kwargs=(("n_shades", 6), ("min_steps", 6))),
        StageSpec("D_perp_3", CyclicPaintWorld, 10, 35, 503, world_kwargs=(("n_shades", 6), ("min_steps", 12))),
    ]
    target = StageSpec("VaultHeistWorld", VaultHeistWorld, 16, 50, 404)
    return sources, target


def build_c2_stages() -> tuple[list[StageSpec], StageSpec]:
    sources = [
        StageSpec("D1_AntipodalSlider", D1AntipodalSliderWorld, 10, 30, 601),
        StageSpec("D2_DiagnosticStone", D2DiagnosticStoneWorld, 10, 30, 602),
    ]
    target = StageSpec("MagneticCratePushWorld", MagneticCratePushWorld, 16, 55, 704)
    return sources, target


def build_c2_incompat_stages() -> tuple[list[StageSpec], StageSpec]:
    # Matched episodes (20) AND interaction steps (160 >= C2 continual_full ~105 source steps)!
    sources = [
        StageSpec("D_perp_1", CyclicPaintWorld, 10, 30, 801, world_kwargs=(("n_shades", 6), ("min_steps", 10))),
        StageSpec("D_perp_2", CyclicPaintWorld, 10, 30, 802, world_kwargs=(("n_shades", 6), ("min_steps", 6))),
    ]
    target = StageSpec("MagneticCratePushWorld", MagneticCratePushWorld, 16, 55, 704)
    return sources, target


def run_stage(
    agent: Any,
    spec: StageSpec,
    seed: int,
    *,
    scramble_coords: bool = True,
    episode_offset: int = 0,
) -> dict[str, Any]:
    """Run one stage on `agent` without calling ANY `set_domain(...)` hint!"""
    scrambler: Any = (
        RecycledIdScrambler(seed * 97 + spec.scrambler_seed_offset)
        if spec.recycled_ids
        else RelStateScrambler(seed * 97 + spec.scrambler_seed_offset, scramble_coords=scramble_coords)
    )
    world = spec.world_cls(seed=seed * 31 + spec.scrambler_seed_offset, **dict(spec.world_kwargs))

    ep_solved: list[int] = []
    ep_steps: list[int] = []
    ep_expansions: list[int] = []
    total_steps = 0
    steps_to_first_solve: int | None = None

    for ep in range(spec.episodes):
        agent.episode_reset()
        raw_st = world.reset(ep_seed=seed * 1009 + spec.scrambler_seed_offset * 17 + episode_offset + ep)
        st = scrambler.scramble_state(raw_st)
        exp_before = int(agent.planner.stats["total_expansions"])
        solved = False
        steps_used = 0
        for step_i in range(spec.max_steps):
            act = agent.select_action(st, remaining_steps=spec.max_steps - step_i)
            raw_act = scrambler.unscramble_action(act)
            raw_nxt, rew, done = world.step(raw_act)
            nxt = scrambler.scramble_state(raw_nxt)
            agent.observe(st, act, nxt, reward=rew, done=done)
            st = nxt
            steps_used += 1
            total_steps += 1
            if done:
                solved = bool(raw_nxt.goal_satisfied) if raw_nxt.goal_satisfied is not None else bool(rew > 0.5)
                if solved and steps_to_first_solve is None:
                    steps_to_first_solve = total_steps
                break
        ep_solved.append(1 if solved else 0)
        ep_steps.append(steps_used)
        ep_expansions.append(int(agent.planner.stats["total_expansions"]) - exp_before)

    early = ep_solved[:6]
    late = ep_solved[8:] if len(ep_solved) >= 9 else ep_solved[len(ep_solved) // 2 :]
    solved_exps = [ex for s, ex in zip(ep_solved, ep_expansions) if s == 1]
    return {
        "stage": spec.name,
        "episodes": spec.episodes,
        "ep_solved": ep_solved,
        "ep_steps": ep_steps,
        "early_aulc_1_6": float(sum(early) / max(1, len(early))),
        "late_solve_rate": float(sum(late) / max(1, len(late))),
        "overall_solve_rate": float(sum(ep_solved) / max(1, len(ep_solved))),
        "total_steps": int(total_steps),
        "steps_to_first_solve": int(steps_to_first_solve) if steps_to_first_solve is not None else int(spec.episodes * spec.max_steps),
        "mean_expansions_per_solved": float(sum(solved_exps) / max(1, len(solved_exps))) if solved_exps else 0.0,
    }
