"""Official Environment Wrappers & Rule #0 Nonce Transforms for Phase G Step G.2.

Wraps the two official Apache-2.0 benchmarks for Step G.2:
1. Official `BabyAI` (`minigrid==3.2.0`, Farama-Foundation/Minigrid, Apache-2.0):
   - Single-clause grounding exposure + multi-room/multi-object/temporal evaluation curriculum
     (`GoToLocal`, `PickupLoc`, `Open`, `Unlock`, `PutNextLocal`, `GoToSeq`, `SynthSeq`).
   - Official `AST-BabyAI` symbolic upper-bound extractor from `env.unwrapped.instrs`.
   - Deterministic bijective nonce-vocabulary transform (replacing all color words, object
     kinds, and action verbs with unseen pronounceable nonces) for Rule #0 audits.
   - Ambiguous-room EVOI benchmark episodes (live BabyAI grids where an underspecified
     instruction matches >= 2 distinct visible objects, requiring `C1` EVOI clarification).
2. Official DeepMind `Alchemy` (`data/phase_g/dm_alchemy`, Apache-2.0):
   - Loads DeepMind's exact official `dm_alchemy.types.{stones_and_potions, graphs}`
     chemistry distribution (`48` `PotionMap`s, `8` `StoneMap`s, `4` rotations, all `109`
     official bottleneck topologies, `RewardWeights(coefficients=(1,1,1), offset=0, bonus=12)`
     yielding `{-3, -1, +1, +15}`, `10` trials/episode, `3` stones + `12` potions/trial).
   - Strictly hides latent coordinates, `PotionMap`, `StoneMap`, `rotation`, and bottleneck
     graph from the agent (exposing only perceived 3D stone features, visible stone reward,
     and perceived potion indices `0..5`).
"""

from __future__ import annotations

import hashlib
import itertools
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import minigrid  # noqa: F401  # registers BabyAI-* environments
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.envs.babyai.core.verifier import (
    AfterInstr,
    AndInstr,
    BeforeInstr,
    GoToInstr,
    OpenInstr,
    PickupInstr,
    PutNextInstr,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DM_ALCHEMY_ROOT = REPO_ROOT / "data" / "phase_g" / "dm_alchemy" / "dm_alchemy"

# Canonical BabyAI integer action IDs (internal opaque codes)
ACT_GOTO = 0
ACT_PICKUP = 1
ACT_OPEN = 2
ACT_PUTNEXT = 3

# Sentinel IDs for wildcard / absent object attributes
ANY_ID = -1
NONE_ID = -2

# Words replaced ONLY inside the Rule #0 bijective BabyAI nonce-lexicon audit (NEVER used by solver!)
_BABYAI_AUDIT_COLORS: tuple[str, ...] = ("red", "green", "blue", "purple", "yellow", "grey")
_BABYAI_AUDIT_KINDS: tuple[str, ...] = ("ball", "box", "key", "door")
_BABYAI_AUDIT_VERBS: tuple[str, ...] = ("open", "pick", "put", "go")

_BABYAI_NONCE_POOL: tuple[str, ...] = (
    "dax", "blicket", "wug", "zorp", "toma", "glorp", "snarf", "plim",
    "krel", "vost", "brem", "quib", "morf", "dran", "velk", "prax",
    "nolv", "trub", "sken", "galt", "fren", "jorb", "cral", "lomp",
)


@dataclass(frozen=True)
class SubGoalSpec:
    """Symbolic BabyAI subgoal (all attributes stored as opaque integer IDs)."""

    action_id: int
    obj1_type: int  # OBJECT_TO_IDX or ANY_ID
    obj1_color: int  # COLOR_TO_IDX or ANY_ID
    obj2_type: int = NONE_ID
    obj2_color: int = NONE_ID
    loc_hint: str | None = None  # optional relative loc ('front', 'behind', 'left', 'right')


@dataclass(frozen=True)
class TaskPlanSpec:
    """Ordered sequence of subgoals plus explicit temporal precedence edges `(before_idx, after_idx)`."""

    subgoals: tuple[SubGoalSpec, ...]
    precedence_edges: tuple[tuple[int, int], ...]  # (i, j) means subgoal i must complete strictly before j


def _obj_desc_to_ids(desc: Any) -> tuple[int, int, str | None]:
    t_str = getattr(desc, "type", None)
    c_str = getattr(desc, "color", None)
    loc = getattr(desc, "loc", None)
    t_id = OBJECT_TO_IDX[t_str] if (t_str is not None and t_str in OBJECT_TO_IDX) else ANY_ID
    c_id = COLOR_TO_IDX[c_str] if (c_str is not None and c_str in COLOR_TO_IDX) else ANY_ID
    return int(t_id), int(c_id), str(loc) if loc is not None else None


def extract_babyai_ast_plan(instr: Any) -> TaskPlanSpec:
    """Extract official `AST-BabyAI` symbolic upper-bound plan directly from `env.unwrapped.instrs`."""
    subgoals: list[SubGoalSpec] = []
    edges: list[tuple[int, int]] = []

    def _visit(node: Any) -> list[int]:
        if isinstance(node, GoToInstr):
            t1, c1, loc = _obj_desc_to_ids(node.desc)
            idx = len(subgoals)
            subgoals.append(SubGoalSpec(ACT_GOTO, t1, c1, NONE_ID, NONE_ID, loc))
            return [idx]
        if isinstance(node, PickupInstr):
            t1, c1, loc = _obj_desc_to_ids(node.desc)
            idx = len(subgoals)
            subgoals.append(SubGoalSpec(ACT_PICKUP, t1, c1, NONE_ID, NONE_ID, loc))
            return [idx]
        if isinstance(node, OpenInstr):
            t1, c1, loc = _obj_desc_to_ids(node.desc)
            idx = len(subgoals)
            subgoals.append(SubGoalSpec(ACT_OPEN, t1, c1, NONE_ID, NONE_ID, loc))
            return [idx]
        if isinstance(node, PutNextInstr):
            t1, c1, loc1 = _obj_desc_to_ids(node.desc_move)
            t2, c2, _ = _obj_desc_to_ids(node.desc_fixed)
            idx = len(subgoals)
            subgoals.append(SubGoalSpec(ACT_PUTNEXT, t1, c1, t2, c2, loc1))
            return [idx]
        if isinstance(node, BeforeInstr):
            a_ids = _visit(node.instr_a)
            b_ids = _visit(node.instr_b)
            for i in a_ids:
                for j in b_ids:
                    edges.append((i, j))
            return a_ids + b_ids
        if isinstance(node, AfterInstr):
            # AfterInstr(instr_a, instr_b): do instr_b BEFORE instr_a!
            b_ids = _visit(node.instr_b)
            a_ids = _visit(node.instr_a)
            for i in b_ids:
                for j in a_ids:
                    edges.append((i, j))
            return b_ids + a_ids
        if isinstance(node, AndInstr):
            a_ids = _visit(node.instr_a)
            b_ids = _visit(node.instr_b)
            return a_ids + b_ids
        raise ValueError(f"Unsupported BabyAI instr node: {type(node).__name__}")

    _visit(instr)
    return TaskPlanSpec(subgoals=tuple(subgoals), precedence_edges=tuple(edges))


def make_babyai_nonce_map(rng: np.random.Generator) -> dict[str, str]:
    """Build deterministic bijective nonce map replacing all BabyAI colors, kinds, and action verbs."""
    words = list(_BABYAI_AUDIT_COLORS) + list(_BABYAI_AUDIT_KINDS) + list(_BABYAI_AUDIT_VERBS)
    pool = list(_BABYAI_NONCE_POOL)
    rng.shuffle(pool)
    return {w: pool[i] for i, w in enumerate(words)}


def apply_babyai_nonce_mission(mission: str, nonce_map: dict[str, str]) -> str:
    """Rewrite a BabyAI mission string bijectively with unseen nonce words (preserving syntax/STN words)."""
    keys = sorted(nonce_map.keys(), key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b", flags=re.IGNORECASE)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(1)
        rep = nonce_map[tok.lower()]
        return rep.capitalize() if tok[0].isupper() else rep

    return pat.sub(_repl, mission)


def make_babyai_env(level_id: str) -> gym.Env:
    """Create an official Minigrid BabyAI environment."""
    return gym.make(level_id)


# ---------------------------------------------------------------------------
# Official DeepMind `dm_alchemy` Loader (Pure Python, Apache-2.0)
# ---------------------------------------------------------------------------

_DM_ALCHEMY_MODS: dict[str, Any] | None = None


def load_official_dm_alchemy_types() -> dict[str, Any]:
    """Import DeepMind's official `dm_alchemy.types.{helpers, stones_and_potions, graphs}` cleanly."""
    global _DM_ALCHEMY_MODS
    if _DM_ALCHEMY_MODS is not None:
        return _DM_ALCHEMY_MODS

    if not DM_ALCHEMY_ROOT.exists():
        raise FileNotFoundError(f"Missing official dm_alchemy directory at {DM_ALCHEMY_ROOT}")

    # Lightweight namespace package avoids triggering Unity binary loader in dm_alchemy/__init__.py
    if "dm_alchemy" not in sys.modules:
        pkg = types.ModuleType("dm_alchemy")
        pkg.__path__ = [str(DM_ALCHEMY_ROOT)]
        sys.modules["dm_alchemy"] = pkg
    if "dm_alchemy.types" not in sys.modules:
        tpkg = types.ModuleType("dm_alchemy.types")
        tpkg.__path__ = [str(DM_ALCHEMY_ROOT / "types")]
        sys.modules["dm_alchemy.types"] = tpkg

    from dm_alchemy.types import graphs, helpers, stones_and_potions as sp  # type: ignore[import-not-found]

    all_pms = [
        sp.PotionMap(list(dm), list(dr))
        for dm in itertools.permutations((0, 1, 2))
        for dr in itertools.product((-1, 1), repeat=3)
    ]
    all_corners = [np.array(c, dtype=int) for c in itertools.product((-1, 1), repeat=3)]
    g_dist = graphs.graph_distr(graphs.possible_constraints())
    rw = sp.RewardWeights(coefficients=(1, 1, 1), offset=0, bonus=12)

    # Provenance hashes of the official DeepMind source modules used
    src_shas = {}
    for rel_fp in ("types/helpers.py", "types/stones_and_potions.py", "types/graphs.py"):
        src_shas[rel_fp] = hashlib.sha256((DM_ALCHEMY_ROOT / rel_fp).read_bytes()).hexdigest()

    _DM_ALCHEMY_MODS = {
        "helpers": helpers,
        "sp": sp,
        "graphs": graphs,
        "all_pms": all_pms,
        "all_corners": all_corners,
        "g_dist": g_dist,
        "rw": rw,
        "source_sha256": src_shas,
    }
    return _DM_ALCHEMY_MODS


class OfficialAlchemyEpisode:
    """Official DeepMind `dm_alchemy` latent-chemistry episode (`10` trials, `3` stones, `12` potions/trial).

    Every episode resamples:
      - `PotionMap` (1 of 48 axis-permutation x sign-flip maps),
      - `StoneMap` (1 of 8 latent coordinate sign reflections),
      - `rotation` (1 of 4 perceived 3D cube rotations),
      - bottleneck `Graph` (1 of 109 official DeepMind constraint topologies).
    All latent parameters remain strictly hidden from the agent; the agent observes ONLY
    each stone's perceived 3D appearance vector, visible stone reward (`{-3, -1, +1, +15}`),
    and available perceived potion type counts (`0..5`).
    """

    def __init__(self, seed: int, *, n_trials: int = 10, n_stones: int = 3, n_potions: int = 12) -> None:
        mods = load_official_dm_alchemy_types()
        sp = mods["sp"]
        graphs = mods["graphs"]
        all_pms = mods["all_pms"]
        all_corners = mods["all_corners"]
        g_dist = mods["g_dist"]
        rw = mods["rw"]

        self.seed = int(seed)
        self.n_trials = int(n_trials)
        self.n_stones = int(n_stones)
        self.n_potions = int(n_potions)

        rng = np.random.RandomState(self.seed)
        self._pm = all_pms[int(rng.randint(len(all_pms)))]
        self._sm = sp.random_stone_map(rng)
        self._rot = sp.random_rotation(rng)
        self._graph = graphs.random_graph(g_dist, rng)

        self._stone_pvec: dict[int, np.ndarray] = {}
        self._stone_rew: dict[int, int] = {}
        latent_to_idx: dict[tuple[int, int, int], int] = {}

        for si, ac in enumerate(all_corners):
            as_tmp = sp.AlignedStone(0, ac)
            ls_st = self._sm.apply(as_tmp)
            rew = int(rw(ls_st.latent_coords))
            as_st = sp.AlignedStone(rew, ac)
            ps_st = sp.unalign(as_st, self._rot)
            pv = np.asarray(ps_st.perceived_coords, dtype=np.float64)
            lc = (int(ls_st.latent_coords[0]), int(ls_st.latent_coords[1]), int(ls_st.latent_coords[2]))
            self._stone_pvec[si] = pv
            self._stone_rew[si] = rew
            latent_to_idx[lc] = si

        self._trans: dict[tuple[int, int], int] = {}
        for si, ac in enumerate(all_corners):
            as_st = sp.AlignedStone(self._stone_rew[si], ac)
            ls_st = self._sm.apply(as_st)
            lc = [int(c) for c in ls_st.latent_coords]
            node = self._graph.node_list.get_node_by_coords(lc)
            for pi in range(6):
                pp = sp.perceived_potion_from_index(sp.PerceivedPotionIndex(pi))
                lp = self._pm.apply(pp)
                nxt = list(lc)
                if nxt[lp.latent_dim] != lp.latent_dir:
                    nxt[lp.latent_dim] = lp.latent_dir
                    nxt_node = self._graph.node_list.get_node_by_coords(nxt)
                    if self._graph.edge_list.has_edge(node, nxt_node):
                        self._trans[(si, pi)] = latent_to_idx[(nxt[0], nxt[1], nxt[2])]
                        continue
                self._trans[(si, pi)] = si

        self.trials: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = tuple(
            (
                tuple(int(rng.randint(8)) for _ in range(self.n_stones)),
                tuple(int(rng.randint(6)) for _ in range(self.n_potions)),
            )
            for _ in range(self.n_trials)
        )
        self.n_graph_edges = len(self._graph.edge_list.edges)

    def stone_obs(self, stone_id: int) -> tuple[np.ndarray, int]:
        """Return agent-visible `(perceived_3d_vec, visible_reward)` for a stone ID."""
        return self._stone_pvec[int(stone_id)].copy(), int(self._stone_rew[int(stone_id)])

    def apply_potion(self, stone_id: int, potion_type: int) -> int:
        """Apply perceived potion `0..5` to `stone_id`, returning new `stone_id`."""
        return int(self._trans[(int(stone_id), int(potion_type))])

    def oracle_chemistry_tables(self) -> tuple[dict[tuple[tuple[int, int, int], int], tuple[int, int, int]], dict[tuple[int, int, int], int]]:
        """Expose ground-truth perceived transition & reward tables ONLY for the Oracle upper bound."""
        def _sig(v: np.ndarray) -> tuple[int, int, int]:
            return (int(round(float(v[0]) * 100)), int(round(float(v[1]) * 100)), int(round(float(v[2]) * 100)))

        trans_true: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]] = {}
        rew_true: dict[tuple[int, int, int], int] = {}
        for si in range(8):
            sg = _sig(self._stone_pvec[si])
            rew_true[sg] = self._stone_rew[si]
            for pi in range(6):
                trans_true[(sg, pi)] = _sig(self._stone_pvec[self._trans[(si, pi)]])
        return trans_true, rew_true
