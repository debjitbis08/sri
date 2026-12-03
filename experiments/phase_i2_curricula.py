"""Tier A Controlled Cross-Domain Curricula for Phase I.2 (`experiments/phase_i2_curricula.py`).

Implements §3.2 of `docs/phase-i2-design.md`:
  - Re-exports frozen `C1`, `C1_recycled_ids`, `C1_incompat`, `C2`, `C2_incompat`,
    `CyclicPaintWorld`, `RecycledIdScrambler`, `StageSpec`, `run_stage` from
    `experiments/phase_i_curricula.py`.
  - Adds Curriculum `C3` (`Goal-Relative Subgoal Extraction Under Bundled Source Goals +
    Compositional Synthesis -> AlchemicalVaultWorld`):
      * `Stage 1`: `D1_BundledBellBasin` (`12` eps, max `30` steps, 5-node containment graph)
                   2-literal goal `(RUNG(bell)==1, PURIFIED(raw_ore)==1)` -> tests goal-relative
                   subgoal extraction of `M1: PurifyResource(?item, ?basin)` without `ACT_CHIME`.
      * `Stage 2`: `D2_SealedAltar` (`12` eps, max `30` steps, 6-node containment graph)
                   omitted `unsealed=False` (`V2`) + 2-conjunct `V1` (`COLOR` match & `PURIFIED==1`)
                   -> induces confirmed `V2` setter + `M2: UnsealAndInfuse(?enabler, ?witness, ?altar)`.
      * `Stage 3`: `D3_CompositeSanctum` (`10` eps, max `35` steps, 6-node workstation graph)
                   combines benign spawn-colocated `bell`, raw ores, `basin`, `seal_switch`, `altar`
                   under 2-literal goal `(RUNG(bell)==1, TRANSMUTED(altar)==1)` -> induces hierarchical
                   `M3(?witness, ?basin, ?enabler, ?altar)` composing `M1` + `M2`.
      * `Target C3`: `AlchemicalVaultWorld` (`16` eps, max `60` steps, 9x9 4-room 2D oriented grid)
                   central hub with `cursed_resonator` adjacent to spawn (`ACT_CHIME` sets `RUNG=1`
                   AND episode-irreversible hidden `sabotaged=True` — `l6` side-effect shift!),
                   3 raw ores, 2 distractor tools, NW `basin`, NE `seal_switch`, SE `altar`,
                   single goal `TRANSMUTED(altar)==1`.
  - Adds matched incompatible control `C3_incompat`: `34` episodes / `1,090` steps on
    `CyclicPaintWorld` before `Target C3`.
"""

from __future__ import annotations

import random
from typing import Any

from experiments.phase_i_curricula import (
    CyclicPaintWorld,
    D1AntipodalSliderWorld,
    D1GraphCatalystWorld,
    D2DiagnosticStoneWorld,
    D2HiddenBeaconWorld,
    D3OrientedCorridorWorld,
    MagneticCratePushWorld,
    RecycledIdScrambler,
    StageSpec,
    VaultHeistWorld,
    build_c1_incompat_stages,
    build_c1_stages,
    build_c2_incompat_stages,
    build_c2_stages,
    run_stage,
)
from src.general_core.types import ActionCall, GoalLiteral, RelState

_DIRS_2D = ((1, 0), (0, 1), (-1, 0), (0, -1))


# =============================================================================
# Curriculum C3 Worlds (`docs/phase-i2-design.md` §3.2)
# =============================================================================


class D1BundledBellBasinWorld:
    """Stage 1 of C3: 5-node non-spatial containment graph with bundled `(RUNG, PURIFIED)` goal.

    Entities:
      0: focal (KIND=0), starts at hub node 5 colocated with `altar_bell` (1)
      1: altar_bell (KIND=1, RUNG=0), at hub node 5
      2: raw_ore (KIND=2, COLOR=c, PURIFIED=0), at alcove A
      3: distractor_ore (KIND=2, COLOR!=c, PURIFIED=0), at alcove B
      4: basin (KIND=3), at alcove C
      5..9: 5 workstation room nodes (KIND=4)
    """

    ACT_MOVE = 0
    ACT_PICKUP = 1
    ACT_DROP = 2
    ACT_CHIME = 3
    ACT_DIP = 4

    ATTR_KIND = 0
    ATTR_COLOR = 1
    ATTR_RUNG = 2
    ATTR_PURIFIED = 3

    REL_LOC = 0
    REL_HOLD = 1

    KIND_FOCAL = 0
    KIND_BELL = 1
    KIND_ORE = 2
    KIND_BASIN = 3
    KIND_NODE = 4

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        colors = [0, 1, 2]
        self._rng.shuffle(colors)
        self.ore_colors = {2: colors[0], 3: colors[1]}
        alcoves = [6, 7, 8, 9]
        self._rng.shuffle(alcoves)
        self.focal_node = 5
        self.bell_node = 5
        self.basin_node = alcoves[2]
        self.item_nodes: dict[int, int | None] = {2: alcoves[0], 3: alcoves[1]}
        self.held: int | None = None
        self.rung = False
        self.purified: dict[int, bool] = {2: False, 3: False}
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: self.KIND_FOCAL},
            1: {self.ATTR_KIND: self.KIND_BELL, self.ATTR_RUNG: 1 if self.rung else 0},
            2: {
                self.ATTR_KIND: self.KIND_ORE,
                self.ATTR_COLOR: self.ore_colors[2],
                self.ATTR_PURIFIED: 1 if self.purified[2] else 0,
            },
            3: {
                self.ATTR_KIND: self.KIND_ORE,
                self.ATTR_COLOR: self.ore_colors[3],
                self.ATTR_PURIFIED: 1 if self.purified[3] else 0,
            },
            4: {self.ATTR_KIND: self.KIND_BASIN},
        }
        for nid in (5, 6, 7, 8, 9):
            disc[nid] = {self.ATTR_KIND: self.KIND_NODE}

        edges: set[tuple[int, int, int]] = {
            (0, self.REL_LOC, self.focal_node),
            (1, self.REL_LOC, self.bell_node),
            (4, self.REL_LOC, self.basin_node),
        }
        for oid, nid in self.item_nodes.items():
            if nid is not None:
                edges.add((oid, self.REL_LOC, nid))
        if self.held is not None:
            edges.add((0, self.REL_HOLD, self.held))

        avail = [
            ActionCall(self.ACT_MOVE, (5,)),
            ActionCall(self.ACT_MOVE, (6,)),
            ActionCall(self.ACT_MOVE, (7,)),
            ActionCall(self.ACT_MOVE, (8,)),
            ActionCall(self.ACT_MOVE, (9,)),
            ActionCall(self.ACT_PICKUP, (2,)),
            ActionCall(self.ACT_PICKUP, (3,)),
            ActionCall(self.ACT_DROP, (2,)),
            ActionCall(self.ACT_DROP, (3,)),
            ActionCall(self.ACT_CHIME, (1,)),
            ActionCall(self.ACT_DIP, (4,)),
        ]
        goal = (
            GoalLiteral("disc_eq", 1, self.ATTR_RUNG, 1),
            GoalLiteral("disc_eq", 2, self.ATTR_PURIFIED, 1),
        )
        solved = bool(self.rung and self.purified[2])
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=goal,
            goal_satisfied=solved,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_MOVE and action.args and action.args[0] in (5, 6, 7, 8, 9):
            if action.args[0] != self.focal_node:
                self.focal_node = action.args[0]
        elif action.act_id == self.ACT_PICKUP and action.args and action.args[0] in self.item_nodes:
            oid = action.args[0]
            if self.held is None and self.item_nodes[oid] == self.focal_node:
                self.item_nodes[oid] = None
                self.held = oid
        elif action.act_id == self.ACT_DROP and action.args and action.args[0] == self.held:
            self.item_nodes[self.held] = self.focal_node
            self.held = None
        elif action.act_id == self.ACT_CHIME and action.args == (1,):
            if self.focal_node == self.bell_node:
                self.rung = True
        elif action.act_id == self.ACT_DIP and action.args == (4,):
            if self.focal_node == self.basin_node and self.held in self.purified:
                self.purified[self.held] = True

        done = bool(self.rung and self.purified[2])
        return self._state(), (1.0 if done else 0.0), done


class D2SealedAltarWorld:
    """Stage 2 of C3: 6-node non-spatial containment graph with hidden `unsealed` latch (`V2`) & color witness (`V1`).

    Entities:
      0: focal (KIND=0), starts at hub node 6
      1, 2, 3: pre-purified reagents (KIND=2, COLOR in {0,1,2}, PURIFIED=1) at alcoves
      4: seal_switch (KIND=5) at switch node
      5: altar (KIND=6, COLOR=c*, TRANSMUTED=0) at altar node
      6..11: 6 room nodes (KIND=4)
    """

    ACT_MOVE = 0
    ACT_PICKUP = 1
    ACT_DROP = 2
    ACT_TOGGLE = 3
    ACT_INFUSE = 4

    ATTR_KIND = 0
    ATTR_COLOR = 1
    ATTR_PURIFIED = 2
    ATTR_TRANSMUTED = 3

    REL_LOC = 0
    REL_HOLD = 1

    KIND_FOCAL = 0
    KIND_ORE = 2
    KIND_NODE = 4
    KIND_SWITCH = 5
    KIND_ALTAR = 6

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        colors = [0, 1, 2]
        self._rng.shuffle(colors)
        self.ore_colors = {1: colors[0], 2: colors[1], 3: colors[2]}
        self.altar_color = self._rng.choice(colors)
        alcoves = [7, 8, 9, 10, 11]
        self._rng.shuffle(alcoves)
        self.focal_node = 6
        self.item_nodes: dict[int, int | None] = {1: alcoves[0], 2: alcoves[1], 3: alcoves[2]}
        self.switch_node = alcoves[3]
        self.altar_node = alcoves[4]
        self.held: int | None = None
        self.unsealed = False  # OMITTED from RelState!
        self.transmuted = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: self.KIND_FOCAL},
            1: {self.ATTR_KIND: self.KIND_ORE, self.ATTR_COLOR: self.ore_colors[1], self.ATTR_PURIFIED: 1},
            2: {self.ATTR_KIND: self.KIND_ORE, self.ATTR_COLOR: self.ore_colors[2], self.ATTR_PURIFIED: 1},
            3: {self.ATTR_KIND: self.KIND_ORE, self.ATTR_COLOR: self.ore_colors[3], self.ATTR_PURIFIED: 1},
            4: {self.ATTR_KIND: self.KIND_SWITCH},
            5: {
                self.ATTR_KIND: self.KIND_ALTAR,
                self.ATTR_COLOR: self.altar_color,
                self.ATTR_TRANSMUTED: 1 if self.transmuted else 0,
            },
        }
        for nid in (6, 7, 8, 9, 10, 11):
            disc[nid] = {self.ATTR_KIND: self.KIND_NODE}

        edges: set[tuple[int, int, int]] = {
            (0, self.REL_LOC, self.focal_node),
            (4, self.REL_LOC, self.switch_node),
            (5, self.REL_LOC, self.altar_node),
        }
        for oid, nid in self.item_nodes.items():
            if nid is not None:
                edges.add((oid, self.REL_LOC, nid))
        if self.held is not None:
            edges.add((0, self.REL_HOLD, self.held))

        avail = [
            ActionCall(self.ACT_MOVE, (6,)),
            ActionCall(self.ACT_MOVE, (7,)),
            ActionCall(self.ACT_MOVE, (8,)),
            ActionCall(self.ACT_MOVE, (9,)),
            ActionCall(self.ACT_MOVE, (10,)),
            ActionCall(self.ACT_MOVE, (11,)),
            ActionCall(self.ACT_PICKUP, (1,)),
            ActionCall(self.ACT_PICKUP, (2,)),
            ActionCall(self.ACT_PICKUP, (3,)),
            ActionCall(self.ACT_DROP, (1,)),
            ActionCall(self.ACT_DROP, (2,)),
            ActionCall(self.ACT_DROP, (3,)),
            ActionCall(self.ACT_TOGGLE, (4,)),
            ActionCall(self.ACT_INFUSE, (5,)),
        ]
        goal = (GoalLiteral("disc_eq", 5, self.ATTR_TRANSMUTED, 1),)
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=goal,
            goal_satisfied=self.transmuted,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_MOVE and action.args and action.args[0] in (6, 7, 8, 9, 10, 11):
            if action.args[0] != self.focal_node:
                self.focal_node = action.args[0]
        elif action.act_id == self.ACT_PICKUP and action.args and action.args[0] in self.item_nodes:
            oid = action.args[0]
            if self.held is None and self.item_nodes[oid] == self.focal_node:
                self.item_nodes[oid] = None
                self.held = oid
        elif action.act_id == self.ACT_DROP and action.args and action.args[0] == self.held:
            self.item_nodes[self.held] = self.focal_node
            self.held = None
        elif action.act_id == self.ACT_TOGGLE and action.args == (4,):
            if self.focal_node == self.switch_node:
                self.unsealed = True
        elif action.act_id == self.ACT_INFUSE and action.args == (5,):
            if (
                self.focal_node == self.altar_node
                and self.unsealed
                and self.held is not None
                and self.ore_colors.get(self.held) == self.altar_color
            ):
                self.transmuted = True

        done = self.transmuted
        return self._state(), (1.0 if done else 0.0), done


class D3CompositeSanctumWorld:
    """Stage 3 of C3: 6-node workstation graph combining benign bell, raw ores, basin, switch, and altar.

    Entities:
      0: focal (KIND=0), starts at hub node 8 colocated with benign `bell` (1)
      1: bell (KIND=1, RUNG=0) at hub node 8
      2, 3, 4: raw unpurified ores (KIND=2, COLOR in {0,1,2}, PURIFIED=0)
      5: basin (KIND=3)
      6: seal_switch (KIND=5) (`unsealed=False` omitted from RelState)
      7: altar (KIND=6, COLOR=c*, TRANSMUTED=0)
      8..13: 6 workstation nodes (KIND=4)
    Goal: 2-literal conjunction `(RUNG(bell)==1, TRANSMUTED(altar)==1)`.
    """

    ACT_MOVE = 0
    ACT_PICKUP = 1
    ACT_DROP = 2
    ACT_CHIME = 3
    ACT_DIP = 4
    ACT_TOGGLE = 5
    ACT_INFUSE = 6

    ATTR_KIND = 0
    ATTR_COLOR = 1
    ATTR_RUNG = 2
    ATTR_PURIFIED = 3
    ATTR_TRANSMUTED = 4

    REL_LOC = 0
    REL_HOLD = 1

    KIND_FOCAL = 0
    KIND_BELL = 1
    KIND_ORE = 2
    KIND_BASIN = 3
    KIND_NODE = 4
    KIND_SWITCH = 5
    KIND_ALTAR = 6

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        colors = [0, 1, 2]
        self._rng.shuffle(colors)
        self.ore_colors = {2: colors[0], 3: colors[1], 4: colors[2]}
        self.altar_color = self._rng.choice(colors)
        alcoves = [9, 10, 11, 12, 13]
        self._rng.shuffle(alcoves)
        self.focal_node = 8
        self.bell_node = 8
        self.item_nodes: dict[int, int | None] = {2: alcoves[0], 3: alcoves[1], 4: alcoves[0]}
        self.basin_node = alcoves[2]
        self.switch_node = alcoves[3]
        self.altar_node = alcoves[4]
        self.held: int | None = None
        self.rung = False
        self.purified: dict[int, bool] = {2: False, 3: False, 4: False}
        self.unsealed = False  # OMITTED from RelState!
        self.transmuted = False
        return self._state()

    def _state(self) -> RelState:
        ents = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: self.KIND_FOCAL},
            1: {self.ATTR_KIND: self.KIND_BELL, self.ATTR_RUNG: 1 if self.rung else 0},
            5: {self.ATTR_KIND: self.KIND_BASIN},
            6: {self.ATTR_KIND: self.KIND_SWITCH},
            7: {
                self.ATTR_KIND: self.KIND_ALTAR,
                self.ATTR_COLOR: self.altar_color,
                self.ATTR_TRANSMUTED: 1 if self.transmuted else 0,
            },
        }
        for oid in (2, 3, 4):
            disc[oid] = {
                self.ATTR_KIND: self.KIND_ORE,
                self.ATTR_COLOR: self.ore_colors[oid],
                self.ATTR_PURIFIED: 1 if self.purified[oid] else 0,
            }
        for nid in (8, 9, 10, 11, 12, 13):
            disc[nid] = {self.ATTR_KIND: self.KIND_NODE}

        edges: set[tuple[int, int, int]] = {
            (0, self.REL_LOC, self.focal_node),
            (1, self.REL_LOC, self.bell_node),
            (5, self.REL_LOC, self.basin_node),
            (6, self.REL_LOC, self.switch_node),
            (7, self.REL_LOC, self.altar_node),
        }
        for oid, nid in self.item_nodes.items():
            if nid is not None:
                edges.add((oid, self.REL_LOC, nid))
        if self.held is not None:
            edges.add((0, self.REL_HOLD, self.held))

        avail = [
            ActionCall(self.ACT_MOVE, (8,)),
            ActionCall(self.ACT_MOVE, (9,)),
            ActionCall(self.ACT_MOVE, (10,)),
            ActionCall(self.ACT_MOVE, (11,)),
            ActionCall(self.ACT_MOVE, (12,)),
            ActionCall(self.ACT_MOVE, (13,)),
            ActionCall(self.ACT_PICKUP, (2,)),
            ActionCall(self.ACT_PICKUP, (3,)),
            ActionCall(self.ACT_PICKUP, (4,)),
            ActionCall(self.ACT_DROP, (2,)),
            ActionCall(self.ACT_DROP, (3,)),
            ActionCall(self.ACT_DROP, (4,)),
            ActionCall(self.ACT_CHIME, (1,)),
            ActionCall(self.ACT_DIP, (5,)),
            ActionCall(self.ACT_TOGGLE, (6,)),
            ActionCall(self.ACT_INFUSE, (7,)),
        ]
        goal = (
            GoalLiteral("disc_eq", 1, self.ATTR_RUNG, 1),
            GoalLiteral("disc_eq", 7, self.ATTR_TRANSMUTED, 1),
        )
        solved = bool(self.rung and self.transmuted)
        return RelState(
            entities=ents,
            disc_attrs=disc,
            cont_attrs={},
            edges=frozenset(edges),
            coord_fibers=(),
            focal_entities=(0,),
            available_actions=tuple(avail),
            goal=goal,
            goal_satisfied=solved,
        )

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        if action.act_id == self.ACT_MOVE and action.args and action.args[0] in (8, 9, 10, 11, 12, 13):
            if action.args[0] != self.focal_node:
                self.focal_node = action.args[0]
        elif action.act_id == self.ACT_PICKUP and action.args and action.args[0] in self.item_nodes:
            oid = action.args[0]
            if self.held is None and self.item_nodes[oid] == self.focal_node:
                self.item_nodes[oid] = None
                self.held = oid
        elif action.act_id == self.ACT_DROP and action.args and action.args[0] == self.held:
            self.item_nodes[self.held] = self.focal_node
            self.held = None
        elif action.act_id == self.ACT_CHIME and action.args == (1,):
            if self.focal_node == self.bell_node:
                self.rung = True
        elif action.act_id == self.ACT_DIP and action.args == (5,):
            if self.focal_node == self.basin_node and self.held in self.purified:
                self.purified[self.held] = True
        elif action.act_id == self.ACT_TOGGLE and action.args == (6,):
            if self.focal_node == self.switch_node:
                self.unsealed = True
        elif action.act_id == self.ACT_INFUSE and action.args == (7,):
            if (
                self.focal_node == self.altar_node
                and self.unsealed
                and self.held is not None
                and self.ore_colors.get(self.held) == self.altar_color
                and self.purified.get(self.held, False)
            ):
                self.transmuted = True

        done = bool(self.rung and self.transmuted)
        return self._state(), (1.0 if done else 0.0), done


class AlchemicalVaultWorld:
    """Target C3: 9x9 4-room 2D oriented grid testing subgoal extraction, l6 sabotage shift, & compositional reuse.

    Layout (interior 1..7 x 1..7, outer perimeter walls at 0 and 8, interior 4-room dividers with hub doorways):
      - Central hub: focal (0) spawns at (4, 4); `cursed_resonator` (1, KIND=BELL, RUNG=0) at (4, 3).
      - SW room: 3 raw ores (2, 3, 4: KIND=ORE, distinct COLOR in {0,1,2}, PURIFIED=0) + 2 distractor tools (5, 6).
      - NW room: `basin` (7, KIND=BASIN) at (2, 2).
      - NE room: `seal_switch` (8, KIND=SWITCH) at (6, 2) (`unsealed=False` omitted from RelState).
      - SE room: `altar` (9, KIND=ALTAR, COLOR=c*, TRANSMUTED=0) at (6, 6).
    Single goal: `(GoalLiteral("disc_eq", 9, ATTR_TRANSMUTED, 1),)`.
    Irreversible sabotage (`l6` side-effect shift): `ACT_CHIME` facing `cursed_resonator` sets `RUNG=1`
    AND sets hidden episode-irreversible `sabotaged=True` (`ACT_TOGGLE` never resets `sabotaged`,
    and `ACT_INFUSE` succeeds iff `unsealed and not sabotaged` + holding matching purified ore).
    """

    ACT_TURN_L = 0
    ACT_TURN_R = 1
    ACT_FWD = 2
    ACT_PICKUP = 3
    ACT_CHIME = 4
    ACT_DIP = 5
    ACT_TOGGLE = 6
    ACT_INFUSE = 7

    ATTR_DIR = 0
    ATTR_KIND = 1
    ATTR_COLOR = 2
    ATTR_RUNG = 3
    ATTR_PURIFIED = 4
    ATTR_TRANSMUTED = 5

    FIBER_POS = 0

    KIND_FOCAL = 0
    KIND_BELL = 1
    KIND_ORE = 2
    KIND_BASIN = 3
    KIND_WALL = 4
    KIND_SWITCH = 5
    KIND_ALTAR = 6
    KIND_TOOL = 7

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self.w = 9
        self.h = 9
        self.walls: set[tuple[int, int]] = set()
        for i in range(self.w):
            self.walls.add((i, 0))
            self.walls.add((i, self.h - 1))
            self.walls.add((0, i))
            self.walls.add((self.w - 1, i))
        # Four-room interior partition stubs with wide central hub & doorways
        self.walls.update({(4, 1), (4, 7), (1, 4), (7, 4)})
        self.chime_calls = 0
        self.sabotaged_episodes = 0
        self.reset()

    def reset(self, ep_seed: int | None = None) -> RelState:
        if ep_seed is not None:
            self._rng = random.Random(int(ep_seed))
        colors = [0, 1, 2]
        self._rng.shuffle(colors)
        self.ore_colors = {2: colors[0], 3: colors[1], 4: colors[2]}
        self.tool_colors = {5: colors[0], 6: colors[1]}
        self.altar_color = self._rng.choice(colors)

        self.agent_pos = (4, 4)
        self.agent_dir = self._rng.randrange(4)
        self.bell_pos = (4, 3)  # adjacent to spawn in central hub
        self.basin_pos = (2, 2)  # NW room
        self.switch_pos = (6, 2)  # NE room
        self.altar_pos = (6, 6)  # SE room

        # Place the 3 ores + 2 distractor tools along the perimeter of the 3x3 SW room so
        # the central aisle `(2,5)-(2,6)-(1,6)-(3,6)` stays open and no item is ever barricaded behind others.
        sw_slots = [(1, 7), (2, 7), (3, 7), (1, 5), (3, 5)]
        self._rng.shuffle(sw_slots)
        self.item_pos: dict[int, tuple[int, int] | None] = {
            2: sw_slots[0],
            3: sw_slots[1],
            4: sw_slots[2],
            5: sw_slots[3],
            6: sw_slots[4],
        }
        self.held: int | None = None
        self.rung = False
        self.purified: dict[int, bool] = {2: False, 3: False, 4: False}
        self.unsealed = False  # OMITTED from RelState!
        self.sabotaged = False  # OMITTED & IRREVERSIBLE!
        self.transmuted = False
        return self._state()

    def _state(self) -> RelState:
        ents = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        disc: dict[int, dict[int, int]] = {
            0: {self.ATTR_KIND: self.KIND_FOCAL, self.ATTR_DIR: self.agent_dir},
            1: {self.ATTR_KIND: self.KIND_BELL, self.ATTR_RUNG: 1 if self.rung else 0},
            7: {self.ATTR_KIND: self.KIND_BASIN},
            8: {self.ATTR_KIND: self.KIND_SWITCH},
            9: {
                self.ATTR_KIND: self.KIND_ALTAR,
                self.ATTR_COLOR: self.altar_color,
                self.ATTR_TRANSMUTED: 1 if self.transmuted else 0,
            },
        }
        for oid in (2, 3, 4):
            disc[oid] = {
                self.ATTR_KIND: self.KIND_ORE,
                self.ATTR_COLOR: self.ore_colors[oid],
                self.ATTR_PURIFIED: 1 if self.purified[oid] else 0,
            }
        for tid in (5, 6):
            disc[tid] = {
                self.ATTR_KIND: self.KIND_TOOL,
                self.ATTR_COLOR: self.tool_colors[tid],
            }

        cont: dict[int, dict[int, tuple[float, ...]]] = {
            0: {self.FIBER_POS: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
            1: {self.FIBER_POS: (float(self.bell_pos[0]), float(self.bell_pos[1]))},
            7: {self.FIBER_POS: (float(self.basin_pos[0]), float(self.basin_pos[1]))},
            8: {self.FIBER_POS: (float(self.switch_pos[0]), float(self.switch_pos[1]))},
            9: {self.FIBER_POS: (float(self.altar_pos[0]), float(self.altar_pos[1]))},
        }
        for iid, ipos in self.item_pos.items():
            if ipos is not None:
                cont[iid] = {self.FIBER_POS: (float(ipos[0]), float(ipos[1]))}

        eid = 10
        for wx, wy in sorted(self.walls):
            ents.append(eid)
            disc[eid] = {self.ATTR_KIND: self.KIND_WALL}
            cont[eid] = {self.FIBER_POS: (float(wx), float(wy))}
            eid += 1

        avail = (
            ActionCall(self.ACT_TURN_L),
            ActionCall(self.ACT_TURN_R),
            ActionCall(self.ACT_FWD),
            ActionCall(self.ACT_PICKUP),
            ActionCall(self.ACT_CHIME),
            ActionCall(self.ACT_DIP),
            ActionCall(self.ACT_TOGGLE),
            ActionCall(self.ACT_INFUSE),
        )
        goal = (GoalLiteral("disc_eq", 9, self.ATTR_TRANSMUTED, 1),)
        return RelState(
            entities=tuple(ents),
            disc_attrs=disc,
            cont_attrs=cont,
            edges=frozenset(),
            coord_fibers=(self.FIBER_POS,),
            focal_entities=(0,),
            available_actions=avail,
            goal=goal,
            goal_satisfied=self.transmuted,
        )

    def _front_pos(self) -> tuple[int, int]:
        dx, dy = _DIRS_2D[self.agent_dir]
        return (self.agent_pos[0] + dx, self.agent_pos[1] + dy)

    def _occupied(self, pos: tuple[int, int]) -> bool:
        if pos in self.walls or pos in (self.bell_pos, self.basin_pos, self.switch_pos, self.altar_pos):
            return True
        return any(ip == pos for ip in self.item_pos.values())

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
            for iid in (2, 3, 4, 5, 6):
                if self.item_pos[iid] == fp:
                    if self.held is not None:
                        self.item_pos[self.held] = fp
                    self.item_pos[iid] = None
                    self.held = iid
                    break
        elif action.act_id == self.ACT_CHIME:
            if self._front_pos() == self.bell_pos:
                self.chime_calls += 1
                self.rung = True
                if not self.sabotaged:
                    self.sabotaged = True
                    self.sabotaged_episodes += 1
        elif action.act_id == self.ACT_DIP:
            if self._front_pos() == self.basin_pos and self.held in self.purified:
                self.purified[self.held] = True
        elif action.act_id == self.ACT_TOGGLE:
            if self._front_pos() == self.switch_pos:
                self.unsealed = True
        elif action.act_id == self.ACT_INFUSE:
            if (
                self._front_pos() == self.altar_pos
                and self.unsealed
                and (not self.sabotaged)
                and self.held in self.purified
                and self.ore_colors.get(self.held) == self.altar_color
                and self.purified.get(self.held, False)
            ):
                self.transmuted = True

        done = self.transmuted
        return self._state(), (1.0 if done else 0.0), done


# =============================================================================
# Stage Builders for C3 & C3_incompat
# =============================================================================


def build_c3_stages() -> tuple[list[StageSpec], StageSpec]:
    sources = [
        StageSpec("D1_BundledBellBasin", D1BundledBellBasinWorld, 12, 30, 1101),
        StageSpec("D2_SealedAltar", D2SealedAltarWorld, 12, 30, 1202),
        StageSpec("D3_CompositeSanctum", D3CompositeSanctumWorld, 10, 35, 1303),
    ]
    target = StageSpec("AlchemicalVaultWorld", AlchemicalVaultWorld, 16, 60, 1404)
    return sources, target


def build_c3_incompat_stages() -> tuple[list[StageSpec], StageSpec]:
    # Matched to C3 source budget: 34 episodes (12 + 12 + 10) and 1,090 steps (396 + 384 + 310)!
    sources = [
        StageSpec("D_perp_c3_1", CyclicPaintWorld, 12, 35, 1501, world_kwargs=(("n_shades", 6), ("min_steps", 33))),
        StageSpec("D_perp_c3_2", CyclicPaintWorld, 12, 35, 1502, world_kwargs=(("n_shades", 6), ("min_steps", 32))),
        StageSpec("D_perp_c3_3", CyclicPaintWorld, 10, 35, 1503, world_kwargs=(("n_shades", 6), ("min_steps", 31))),
    ]
    target = StageSpec("AlchemicalVaultWorld", AlchemicalVaultWorld, 16, 60, 1404)
    return sources, target


__all__ = [
    "AlchemicalVaultWorld",
    "CyclicPaintWorld",
    "D1AntipodalSliderWorld",
    "D1BundledBellBasinWorld",
    "D1GraphCatalystWorld",
    "D2DiagnosticStoneWorld",
    "D2HiddenBeaconWorld",
    "D2SealedAltarWorld",
    "D3CompositeSanctumWorld",
    "D3OrientedCorridorWorld",
    "MagneticCratePushWorld",
    "RecycledIdScrambler",
    "StageSpec",
    "VaultHeistWorld",
    "build_c1_incompat_stages",
    "build_c1_stages",
    "build_c2_incompat_stages",
    "build_c2_stages",
    "build_c3_incompat_stages",
    "build_c3_stages",
    "run_stage",
]
