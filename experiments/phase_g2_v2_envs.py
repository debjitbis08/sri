"""Official BabyAI (with full location/precedence AST + opaque ID permutation) and
official DeepMind `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` wrappers for Step G.2-v2.

Audit remediation (Scope A + B):
  1. BabyAI AST extraction preserves `loc_hint` (`front`/`behind`/`left`/`right`) AND
     `precedence_edges`, and `plan_exact_signature` checks ALL fields (no silent omissions).
  2. `PermutedGridEnvWrapper` bijectively permutes BabyAI action IDs, object-type IDs,
     color IDs, and state IDs so we can prove zero hardcoded MiniGrid constants.
  3. Alchemy executes DeepMind's exact untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy`
     (with official `max_steps_per_trial=20`, explicit cauldron deposit actions, and
     `symbolic_obs` float32 vectors — zero custom chemistry reimplementation).
  4. `solve_alchemy_trial_exact_optimal` computes a mathematically exact joint-allocation
     single-trial optimum under known chemistry and official potion/step constraints.
"""

from __future__ import annotations

import abc
from collections import Counter
import contextlib
from dataclasses import dataclass
import enum
import hashlib
import io
import itertools
from pathlib import Path
import sys
import types
from typing import Any, Sequence

import gymnasium as gym
import minigrid  # noqa: F401
from minigrid.core.constants import COLOR_TO_IDX, IDX_TO_COLOR, IDX_TO_OBJECT, OBJECT_TO_IDX
from minigrid.envs.babyai.core.verifier import (
    AfterInstr,
    AndInstr,
    BeforeInstr,
    GoToInstr,
    ObjDesc,
    OpenInstr,
    PickupInstr,
    PutNextInstr,
)
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DM_ALCHEMY_ROOT = REPO_ROOT / "data" / "phase_g" / "dm_alchemy" / "dm_alchemy"

# Canonical action/location IDs used strictly as opaque integer class labels
ACT_GOTO = 0
ACT_OPEN = 1
ACT_PICKUP = 2
ACT_PUTNEXT = 3
ACT_NAMES = ("goto", "open", "pickup", "putnext")
ACT_VERBS = ("go_to", "open", "pick_up", "put")

ANY_ID = -1

LOC_NONE = 0
LOC_FRONT = 1
LOC_BEHIND = 2
LOC_LEFT = 3
LOC_RIGHT = 4
LOC_STR_TO_ID: dict[str | None, int] = {
    None: LOC_NONE,
    "front": LOC_FRONT,
    "behind": LOC_BEHIND,
    "left": LOC_LEFT,
    "right": LOC_RIGHT,
}
LOC_ID_TO_STR: dict[int, str | None] = {v: k for k, v in LOC_STR_TO_ID.items()}


@dataclass(frozen=True)
class SubGoalSpec:
    """Structured symbolic goal for a single BabyAI clause, including relative location."""

    action_id: int
    obj1_type: int
    obj1_color: int
    obj2_type: int = ANY_ID
    obj2_color: int = ANY_ID
    loc_hint: int = LOC_NONE  # 0=none, 1=front, 2=behind, 3=left, 4=right


@dataclass(frozen=True)
class TaskPlanSpec:
    """Multi-clause BabyAI mission plan with explicit precedence edges `(before, after)`."""

    subgoals: tuple[SubGoalSpec, ...]
    precedence_edges: tuple[tuple[int, int], ...] = ()


def _desc_ids(desc: ObjDesc) -> tuple[int, int, int]:
    ot = OBJECT_TO_IDX[desc.type] if (desc.type is not None and desc.type in OBJECT_TO_IDX) else ANY_ID
    col = COLOR_TO_IDX[desc.color] if (desc.color is not None and desc.color in COLOR_TO_IDX) else ANY_ID
    loc = LOC_STR_TO_ID.get(getattr(desc, "loc", None), LOC_NONE)
    return ot, col, loc


def _extract_leaf_subgoals(instr: Any) -> list[SubGoalSpec]:
    if isinstance(instr, GoToInstr):
        ot, col, loc = _desc_ids(instr.desc)
        return [SubGoalSpec(ACT_GOTO, ot, col, loc_hint=loc)]
    if isinstance(instr, OpenInstr):
        ot, col, loc = _desc_ids(instr.desc)
        return [SubGoalSpec(ACT_OPEN, ot, col, loc_hint=loc)]
    if isinstance(instr, PickupInstr):
        ot, col, loc = _desc_ids(instr.desc)
        return [SubGoalSpec(ACT_PICKUP, ot, col, loc_hint=loc)]
    if isinstance(instr, PutNextInstr):
        t1, c1, l1 = _desc_ids(instr.desc_move)
        t2, c2, _ = _desc_ids(instr.desc_fixed)
        return [SubGoalSpec(ACT_PUTNEXT, t1, c1, t2, c2, loc_hint=l1)]
    if isinstance(instr, AndInstr):
        return _extract_leaf_subgoals(instr.instr_a) + _extract_leaf_subgoals(instr.instr_b)
    if isinstance(instr, BeforeInstr):
        return _extract_leaf_subgoals(instr.instr_a) + _extract_leaf_subgoals(instr.instr_b)
    if isinstance(instr, AfterInstr):
        return _extract_leaf_subgoals(instr.instr_b) + _extract_leaf_subgoals(instr.instr_a)
    raise TypeError(f"Unsupported BabyAI instruction type: {type(instr).__name__}")


def extract_babyai_ast_plan(instr: Any) -> TaskPlanSpec:
    """Extract ground-truth BabyAI `TaskPlanSpec` preserving ALL fields (`loc_hint` + `precedence_edges`)."""
    if isinstance(instr, BeforeInstr):
        a = _extract_leaf_subgoals(instr.instr_a)
        b = _extract_leaf_subgoals(instr.instr_b)
        edges = tuple((i, len(a) + j) for i in range(len(a)) for j in range(len(b)))
        return TaskPlanSpec(subgoals=tuple(a + b), precedence_edges=edges)
    if isinstance(instr, AfterInstr):
        # `A after B` => B strictly precedes A
        b = _extract_leaf_subgoals(instr.instr_b)
        a = _extract_leaf_subgoals(instr.instr_a)
        edges = tuple((i, len(b) + j) for i in range(len(b)) for j in range(len(a)))
        return TaskPlanSpec(subgoals=tuple(b + a), precedence_edges=edges)
    if isinstance(instr, AndInstr):
        a = _extract_leaf_subgoals(instr.instr_a)
        b = _extract_leaf_subgoals(instr.instr_b)
        return TaskPlanSpec(subgoals=tuple(a + b), precedence_edges=())
    return TaskPlanSpec(subgoals=tuple(_extract_leaf_subgoals(instr)), precedence_edges=())


def plan_exact_signature(plan: TaskPlanSpec) -> tuple[Any, ...]:
    """Complete exact signature checking ALL subgoal fields (including `loc_hint`) AND precedence edges."""
    sg_tuples = tuple(
        (s.action_id, s.obj1_type, s.obj1_color, s.obj2_type, s.obj2_color, s.loc_hint)
        for s in plan.subgoals
    )
    # Canonicalize edge set in execution order (independent of unordered AndInstr ordering when edges=())
    edges_sorted = tuple(sorted(set(plan.precedence_edges)))
    if not edges_sorted and len(sg_tuples) > 1:
        # Unordered conjunction: compare sorted multiset of subgoals with empty precedence
        return (tuple(sorted(sg_tuples)), ())
    return (sg_tuples, edges_sorted)


# ---------------------------------------------------------------------------
# Bijective Nonce Vocabulary Map for BabyAI (Colors, Objects, Actions, Locs)
# ---------------------------------------------------------------------------

BABYAI_COLOR_WORDS: tuple[str, ...] = ("red", "green", "blue", "purple", "yellow", "grey")
BABYAI_OBJECT_WORDS: tuple[str, ...] = ("ball", "box", "key", "door")
BABYAI_ACTION_VERBS: tuple[str, ...] = ("go", "open", "pick", "put")
BABYAI_LOC_WORDS: tuple[str, ...] = ("front", "behind", "left", "right")

NONCE_POOL: tuple[str, ...] = (
    "dax", "blicket", "wug", "zorp", "toma", "fep", "kiv", "mep",
    "glint", "vorn", "plim", "sorn", "braz", "clev", "dren", "flim",
    "gorp", "hask", "jolt", "krel", "lump", "misk", "narp", "plok",
    "quib", "ralf", "skid", "trel", "vulk", "wisp", "yark", "zelt",
)


def make_babyai_nonce_map(rng: np.random.Generator, *, include_locs: bool = True) -> dict[str, str]:
    """Bijective English->Nonce map covering colors, objects, action verbs, and optionally locations."""
    words = list(BABYAI_COLOR_WORDS) + list(BABYAI_OBJECT_WORDS) + list(BABYAI_ACTION_VERBS)
    if include_locs:
        words.extend(BABYAI_LOC_WORDS)
    pool = list(NONCE_POOL)
    rng.shuffle(pool)
    return {w: pool[i] for i, w in enumerate(words)}


def apply_babyai_nonce_mission(mission: str, nonce_map: dict[str, str]) -> str:
    """Bijectively replace domain words in a BabyAI mission with unseen nonce tokens."""
    import re

    keys = sorted(nonce_map.keys(), key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b", flags=re.IGNORECASE)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(1)
        rep = nonce_map[tok.lower()]
        return rep.capitalize() if tok[0].isupper() else rep

    return pat.sub(_repl, mission)


def make_babyai_env(level_id: str) -> gym.Env:
    return gym.make(level_id)


# ---------------------------------------------------------------------------
# Opaque ID-Permutation Wrapper for BabyAI (Proves Zero Hardcoded MiniGrid IDs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridIDPermutation:
    """Consistent bijective permutation of action, object-type, color, and state IDs."""

    act_perm: tuple[int, ...]
    type_perm: tuple[int, ...]
    color_perm: tuple[int, ...]
    state_perm: tuple[int, ...]

    @classmethod
    def identity(cls, n_actions: int = 7) -> "GridIDPermutation":
        return cls(
            act_perm=tuple(range(n_actions)),
            type_perm=tuple(range(16)),
            color_perm=tuple(range(8)),
            state_perm=tuple(range(8)),
        )

    @classmethod
    def random(cls, rng: np.random.Generator, n_actions: int = 7) -> "GridIDPermutation":
        return cls(
            act_perm=tuple(int(x) for x in rng.permutation(n_actions)),
            type_perm=tuple(int(x) for x in rng.permutation(16)),
            color_perm=tuple(int(x) for x in rng.permutation(8)),
            state_perm=tuple(int(x) for x in rng.permutation(8)),
        )


class PermutedGridEnvWrapper:
    """Bijectively permutes BabyAI action IDs, object-type IDs, color IDs, and state IDs.

    Exposes ONLY `reset(seed)` and `step(action)` returning egocentric `(obs, reward, term, trunc, info)`
    with zero access to `unwrapped.grid` or `agent_pos`. If an agent hardcodes any MiniGrid
    constant (`OT_DOOR=4`, `OT_KEY=5`, `ST_LOCKED=2`, `MG_TOGGLE=5`, etc.), it fails immediately.
    """

    def __init__(
        self,
        env: gym.Env,
        perm: GridIDPermutation | None = None,
        *,
        rng: np.random.Generator | None = None,
        identity: bool = False,
    ) -> None:
        self._env = env
        self.n_actions = int(env.action_space.n)
        if perm is not None:
            self.perm = perm
        elif identity or rng is None:
            self.perm = GridIDPermutation.identity(self.n_actions)
        else:
            self.perm = GridIDPermutation.random(rng, self.n_actions)

        self.act_perm = list(self.perm.act_perm)
        self.type_perm = list(self.perm.type_perm)
        self.color_perm = list(self.perm.color_perm)
        self.state_perm = list(self.perm.state_perm)

        self.inv_act_perm = [0] * self.n_actions
        for ext_a, raw_a in enumerate(self.act_perm):
            self.inv_act_perm[raw_a] = ext_a

        self._type_lut = np.asarray(self.type_perm, dtype=np.uint8)
        self._color_lut = np.asarray(self.color_perm, dtype=np.uint8)
        self._state_lut = np.asarray(self.state_perm, dtype=np.uint8)

    def map_subgoal_to_opaque(self, sg: SubGoalSpec) -> SubGoalSpec:
        return SubGoalSpec(
            action_id=sg.action_id,
            obj1_type=self.type_perm[sg.obj1_type] if sg.obj1_type >= 0 else ANY_ID,
            obj1_color=self.color_perm[sg.obj1_color] if sg.obj1_color >= 0 else ANY_ID,
            obj2_type=self.type_perm[sg.obj2_type] if sg.obj2_type >= 0 else ANY_ID,
            obj2_color=self.color_perm[sg.obj2_color] if sg.obj2_color >= 0 else ANY_ID,
            loc_hint=sg.loc_hint,
        )

    def map_plan_to_opaque(self, plan: TaskPlanSpec) -> TaskPlanSpec:
        return TaskPlanSpec(
            subgoals=tuple(self.map_subgoal_to_opaque(s) for s in plan.subgoals),
            precedence_edges=plan.precedence_edges,
        )

    def _transform_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        img = obs["image"]
        out_img = np.empty_like(img)
        out_img[:, :, 0] = self._type_lut[img[:, :, 0]]
        out_img[:, :, 1] = self._color_lut[img[:, :, 1]]
        out_img[:, :, 2] = self._state_lut[img[:, :, 2]]
        return {
            "image": out_img,
            "direction": int(obs["direction"]),
            "mission": str(obs["mission"]),
        }

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        with contextlib.redirect_stdout(io.StringIO()):
            obs, info = self._env.reset(seed=seed)
        return self._transform_obs(obs), info

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        raw_act = self.act_perm[int(action)]
        obs, reward, term, trunc, info = self._env.step(raw_act)
        return self._transform_obs(obs), float(reward), bool(term), bool(trunc), info

    def raw_instrs(self) -> Any:
        """Strictly for test harness AST ground-truth extraction (NEVER passed to agent)."""
        return self._env.unwrapped.instrs

    def close(self) -> None:
        self._env.close()


# ---------------------------------------------------------------------------
# Official DeepMind `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` Loader
# ---------------------------------------------------------------------------

_OFFICIAL_ALCHEMY_MODS: dict[str, Any] | None = None


def _install_dm_env_compat_shim() -> None:
    """Install a minimal pure-Python `dm_env` compatibility module ONLY if `dm_env` is absent.

    Provides solely the container classes (`Environment`, `StepType`, `TimeStep`,
    `specs.Array`, `specs.BoundedArray`) imported by DeepMind's untouched
    `dm_alchemy/symbolic_alchemy.py`. Zero game logic lives here.
    """
    if "dm_env" in sys.modules:
        return
    try:
        import dm_env  # type: ignore[import-not-found]  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    dm_env_mod = types.ModuleType("dm_env")
    specs_mod = types.ModuleType("dm_env.specs")

    class StepType(enum.IntEnum):
        FIRST = 0
        MID = 1
        LAST = 2

    @dataclass(frozen=True)
    class TimeStep:
        step_type: StepType
        reward: float | None
        discount: float | None
        observation: Any

        def first(self) -> bool:
            return self.step_type == StepType.FIRST

        def mid(self) -> bool:
            return self.step_type == StepType.MID

        def last(self) -> bool:
            return self.step_type == StepType.LAST

    class Environment(abc.ABC):
        @abc.abstractmethod
        def reset(self) -> TimeStep: ...

        @abc.abstractmethod
        def step(self, action: Any) -> TimeStep: ...

        @abc.abstractmethod
        def observation_spec(self) -> Any: ...

        @abc.abstractmethod
        def action_spec(self) -> Any: ...

    class Array:
        def __init__(self, shape: tuple[int, ...], dtype: Any, name: str | None = None) -> None:
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)
            self.name = name

    class BoundedArray(Array):
        def __init__(
            self,
            shape: tuple[int, ...],
            dtype: Any,
            minimum: Any,
            maximum: Any,
            name: str | None = None,
        ) -> None:
            super().__init__(shape, dtype, name=name)
            self.minimum = minimum
            self.maximum = maximum

    specs_mod.Array = Array  # type: ignore[attr-defined]
    specs_mod.BoundedArray = BoundedArray  # type: ignore[attr-defined]
    dm_env_mod.StepType = StepType  # type: ignore[attr-defined]
    dm_env_mod.TimeStep = TimeStep  # type: ignore[attr-defined]
    dm_env_mod.Environment = Environment  # type: ignore[attr-defined]
    dm_env_mod.specs = specs_mod  # type: ignore[attr-defined]

    sys.modules["dm_env"] = dm_env_mod
    sys.modules["dm_env.specs"] = specs_mod


def load_official_symbolic_alchemy() -> dict[str, Any]:
    """Import DeepMind's exact untouched `dm_alchemy.symbolic_alchemy` environment & types."""
    global _OFFICIAL_ALCHEMY_MODS
    if _OFFICIAL_ALCHEMY_MODS is not None:
        return _OFFICIAL_ALCHEMY_MODS

    if not DM_ALCHEMY_ROOT.exists():
        raise FileNotFoundError(f"Missing official dm_alchemy directory at {DM_ALCHEMY_ROOT}")

    _install_dm_env_compat_shim()

    # Register namespace packages to bypass Unity/absl loader in dm_alchemy/__init__.py
    for pkg_name, pkg_dir in (
        ("dm_alchemy", DM_ALCHEMY_ROOT),
        ("dm_alchemy.types", DM_ALCHEMY_ROOT / "types"),
        ("dm_alchemy.ideal_observer", DM_ALCHEMY_ROOT / "ideal_observer"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[pkg_name] = pkg

    from dm_alchemy.types import graphs, helpers, stones_and_potions as sp  # type: ignore[import-not-found]

    # Provide pure-Python `get_perm_index_conversion` matching precomputed_maps.py:787
    # when optional protobuf/absl/frozendict packages aren't installed offline.
    if "dm_alchemy.ideal_observer.precomputed_maps" not in sys.modules:
        try:
            from dm_alchemy.ideal_observer import precomputed_maps  # type: ignore[import-not-found]
            _ = precomputed_maps
        except ModuleNotFoundError:
            pm_mod = types.ModuleType("dm_alchemy.ideal_observer.precomputed_maps")

            class PrecomputedMaps:  # pragma: no cover - type annotation placeholder
                pass

            def get_perm_index_conversion() -> tuple[np.ndarray, np.ndarray]:
                num_axes = sp.get_num_axes()
                perm_index_to_index = np.array([-1 for _ in range(num_axes ** num_axes)], dtype=object)
                for i, perm in enumerate(itertools.permutations(range(num_axes))):
                    perm_index_to_index[np.ravel_multi_index(tuple(perm), tuple(num_axes for _ in range(num_axes)))] = i
                index_to_perm_index = np.array([-1 for _ in range(len(list(itertools.permutations(range(num_axes)))))], dtype=object)
                for perm_idx, idx in enumerate(perm_index_to_index):
                    if idx != -1:
                        index_to_perm_index[idx] = perm_idx
                return perm_index_to_index, index_to_perm_index

            pm_mod.PrecomputedMaps = PrecomputedMaps  # type: ignore[attr-defined]
            pm_mod.get_perm_index_conversion = get_perm_index_conversion  # type: ignore[attr-defined]
            sys.modules["dm_alchemy.ideal_observer.precomputed_maps"] = pm_mod

    # Provide lightweight symbolic_alchemy_trackers if ideal_observer's protobuf isn't available
    from dm_alchemy import event_tracker, symbolic_alchemy  # type: ignore[import-not-found]
    from dm_alchemy.types import utils as type_utils  # type: ignore[import-not-found]

    src_shas: dict[str, str] = {}
    for rel_fp in (
        "symbolic_alchemy.py",
        "event_tracker.py",
        "types/utils.py",
        "types/helpers.py",
        "types/stones_and_potions.py",
        "types/graphs.py",
    ):
        src_shas[rel_fp] = hashlib.sha256((DM_ALCHEMY_ROOT / rel_fp).read_bytes()).hexdigest()

    _OFFICIAL_ALCHEMY_MODS = {
        "symbolic_alchemy": symbolic_alchemy,
        "event_tracker": event_tracker,
        "type_utils": type_utils,
        "sp": sp,
        "graphs": graphs,
        "helpers": helpers,
        "g_dist_random_bottleneck": graphs.graph_distr(graphs.possible_constraints()),
        "index_to_perm_index": sys.modules["dm_alchemy.ideal_observer.precomputed_maps"].get_perm_index_conversion()[1],
        "source_sha256": src_shas,
    }
    return _OFFICIAL_ALCHEMY_MODS


@dataclass(frozen=True)
class AlchemyObsState:
    """Agent-visible state parsed strictly from official `SymbolicAlchemy` `obs['symbolic_obs']`."""

    # Existing stones: (slot_idx, perceived_3d_vec, norm_value_indicator)
    stones: tuple[tuple[int, tuple[float, float, float], float], ...]
    # Existing potions: (slot_idx, perceived_potion_type_0_to_5)
    potions: tuple[tuple[int, int], ...]
    trial_number: int
    steps_this_trial: int
    max_steps_per_trial: int


def parse_official_symbolic_obs(
    obs_vec: np.ndarray,
    *,
    trial_number: int,
    steps_this_trial: int,
    max_steps_per_trial: int,
    max_stones: int = 3,
    max_potions: int = 12,
    observe_used: bool = True,
) -> AlchemyObsState:
    """Decode official `SymbolicAlchemy.observation()['symbolic_obs']` float32 array without env peeking."""
    stone_stride = 5 if observe_used else 4
    pot_stride = 2 if observe_used else 1
    stones: list[tuple[int, tuple[float, float, float], float]] = []
    for si in range(max_stones):
        base = si * stone_stride
        used = float(obs_vec[base + 4]) if observe_used else 0.0
        if used < 0.5:
            coords = (
                round(float(obs_vec[base + 0]), 4),
                round(float(obs_vec[base + 1]), 4),
                round(float(obs_vec[base + 2]), 4),
            )
            norm_val = round(float(obs_vec[base + 3]), 6)
            stones.append((si, coords, norm_val))

    pot_offset = max_stones * stone_stride
    potions: list[tuple[int, int]] = []
    for pi in range(max_potions):
        base = pot_offset + pi * pot_stride
        used = float(obs_vec[base + 1]) if observe_used else 0.0
        if used < 0.5:
            # Official encoding: (p_idx / 3.0) - 1.0  =>  p_idx = round((val + 1.0) * 3.0)
            p_type = int(round((float(obs_vec[base + 0]) + 1.0) * 3.0))
            potions.append((pi, p_type))

    return AlchemyObsState(
        stones=tuple(stones),
        potions=tuple(potions),
        trial_number=int(trial_number),
        steps_this_trial=int(steps_this_trial),
        max_steps_per_trial=int(max_steps_per_trial),
    )


class OfficialSymbolicAlchemySession:
    """Thin runner around DeepMind's exact untouched `SymbolicAlchemy` environment.

    Exposes ONLY official `symbolic_obs` observations and official `SlotBasedAction` execution
    (`dip`, `deposit`, `end_trial`), enforcing `max_steps_per_trial=20` and `num_trials=10`.
    """

    LEVEL_NAME = "alchemy/perceptual_mapping_randomized_with_rotation_and_random_bottleneck"

    def __init__(
        self,
        seed: int,
        *,
        num_trials: int = 10,
        num_stones_per_trial: int = 3,
        num_potions_per_trial: int = 12,
        max_steps_per_trial: int = 20,
        reward_weights: Any | None = None,
        use_uncached_level_factory: bool = False,
    ) -> None:
        mods = load_official_symbolic_alchemy()
        self._sa = mods["symbolic_alchemy"]
        self._tu = mods["type_utils"]
        self._sp = mods["sp"]
        self.seed = int(seed)
        self.num_trials = int(num_trials)
        self.max_steps_per_trial = int(max_steps_per_trial)
        self.reward_weights = reward_weights or self._sp.RewardWeights(coefficients=(1, 1, 1), offset=0, bonus=12)
        if use_uncached_level_factory:
            self._env = self._sa.get_symbolic_alchemy_level(
                self.LEVEL_NAME,
                observe_used=True,
                end_trial_action=True,
                num_trials=self.num_trials,
                num_stones_per_trial=int(num_stones_per_trial),
                num_potions_per_trial=int(num_potions_per_trial),
                seed=self.seed,
                reward_weights=self.reward_weights,
                max_steps_per_trial=self.max_steps_per_trial,
            )
        else:
            # Identical RNG draw order to `get_symbolic_alchemy_level` (verified by differential test),
            # reusing the immutable pre-enumerated `graph_distr(possible_constraints())`.
            random_state = np.random.RandomState(self.seed)
            idx_to_perm = mods["index_to_perm_index"]
            g_dist = mods["g_dist_random_bottleneck"]
            sp = self._sp
            graphs = mods["graphs"]
            tu = self._tu
            ns = int(num_stones_per_trial)
            npot = int(num_potions_per_trial)

            def _chemistry_gen() -> Any:
                return tu.Chemistry(
                    sp.random_potion_map(idx_to_perm, random_state=random_state),
                    sp.random_stone_map(random_state=random_state),
                    graphs.random_graph(g_dist, random_state=random_state),
                    sp.random_rotation(random_state=random_state),
                )

            def _items_gen(_trial_idx: int) -> Any:
                stones = [sp.random_latent_stone(random_state=random_state) for _ in range(ns)]
                potions = [sp.random_latent_potion(random_state=random_state) for _ in range(npot)]
                return tu.TrialItems(potions=potions, stones=stones)

            self._env = self._sa.SymbolicAlchemy(
                observe_used=True,
                chemistry_gen=_chemistry_gen,
                reward_weights=self.reward_weights,
                items_gen=_items_gen,
                num_trials=self.num_trials,
                end_trial_action=True,
                max_steps_per_trial=self.max_steps_per_trial,
            )
        self._timestep = self._env.reset()
        self.total_reward: float = 0.0
        self.total_steps: int = 0

    def done(self) -> bool:
        return bool(self._timestep.last())

    def current_obs(self) -> AlchemyObsState:
        return parse_official_symbolic_obs(
            self._timestep.observation["symbolic_obs"],
            trial_number=max(0, int(self._env.trial_number)),
            steps_this_trial=int(self._env._steps_this_trial),
            max_steps_per_trial=self.max_steps_per_trial,
        )

    def step_dip(self, stone_slot: int, potion_slot: int) -> tuple[AlchemyObsState, float, bool]:
        act = self._tu.SlotBasedAction(stone_ind=int(stone_slot), potion_ind=int(potion_slot))
        self._timestep = self._env.step_slot_based_action(act)
        r = float(self._timestep.reward or 0.0)
        self.total_reward += r
        self.total_steps += 1
        return self.current_obs(), r, self.done()

    def step_deposit(self, stone_slot: int) -> tuple[AlchemyObsState, float, bool]:
        act = self._tu.SlotBasedAction(stone_ind=int(stone_slot), cauldron=True)
        self._timestep = self._env.step_slot_based_action(act)
        r = float(self._timestep.reward or 0.0)
        self.total_reward += r
        self.total_steps += 1
        return self.current_obs(), r, self.done()

    def step_end_trial(self) -> tuple[AlchemyObsState, float, bool]:
        act = self._tu.SlotBasedAction(end_trial=True)
        self._timestep = self._env.step_slot_based_action(act)
        r = float(self._timestep.reward or 0.0)
        self.total_reward += r
        self.total_steps += 1
        return self.current_obs(), r, self.done()

    def oracle_chemistry_and_trial_state(
        self,
    ) -> tuple[
        dict[tuple[tuple[int, int, int], int], tuple[int, int, int]],
        dict[tuple[int, int, int], int],
    ]:
        """Ground-truth perceived chemistry tables STRICTLY for the exact optimal Oracle upper bound."""
        chem = self._env._chemistry
        sp = self._sp
        all_corners = [np.array(c, dtype=int) for c in itertools.product((-1, 1), repeat=3)]

        def _sig(v: np.ndarray) -> tuple[int, int, int]:
            return (int(round(float(v[0]) * 100)), int(round(float(v[1]) * 100)), int(round(float(v[2]) * 100)))

        latent_to_sig: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        rew_true: dict[tuple[int, int, int], int] = {}
        for ac in all_corners:
            ls = chem.stone_map.apply(sp.AlignedStone(0, ac))
            rew = int(self.reward_weights(ls.latent_coords))
            ps = sp.unalign(sp.AlignedStone(rew, ac), chem.rotation)
            sg = _sig(np.asarray(ps.perceived_coords, dtype=np.float64))
            lc = (int(ls.latent_coords[0]), int(ls.latent_coords[1]), int(ls.latent_coords[2]))
            latent_to_sig[lc] = sg
            rew_true[sg] = rew

        trans_true: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]] = {}
        for ac in all_corners:
            ls = chem.stone_map.apply(sp.AlignedStone(0, ac))
            lc = (int(ls.latent_coords[0]), int(ls.latent_coords[1]), int(ls.latent_coords[2]))
            u_sig = latent_to_sig[lc]
            node = chem.graph.node_list.get_node_by_coords(list(lc))
            for pi in range(6):
                pp = sp.perceived_potion_from_index(sp.PerceivedPotionIndex(pi))
                lp = chem.potion_map.apply(pp)
                nxt = list(lc)
                if nxt[lp.latent_dim] != lp.latent_dir:
                    nxt[lp.latent_dim] = lp.latent_dir
                    nxt_node = chem.graph.node_list.get_node_by_coords(nxt)
                    if chem.graph.edge_list.has_edge(node, nxt_node):
                        trans_true[(u_sig, pi)] = latent_to_sig[(nxt[0], nxt[1], nxt[2])]
                        continue
                trans_true[(u_sig, pi)] = u_sig
        return trans_true, rew_true


def coords_to_sig(coords: Sequence[float]) -> tuple[int, int, int]:
    return (
        int(round(float(coords[0]) * 100)),
        int(round(float(coords[1]) * 100)),
        int(round(float(coords[2]) * 100)),
    )


# ---------------------------------------------------------------------------
# Proven Exact Optimal Joint-Allocation Oracle (Under Official 20-Step Budget)
# ---------------------------------------------------------------------------


def _pareto_stone_plans(
    start_sig: tuple[int, int, int],
    trans_true: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]],
    rew_true: dict[tuple[int, int, int], int],
    avail_counts: tuple[int, ...],
    max_dips: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...], int, bool, int]]:
    """Enumerate all Pareto-optimal simple potion paths for one stone.

    Returns list of `(potion_seq, cost_vec_6, total_steps, should_deposit, reward_gained)`.
    Guaranteed to contain the exact global optimum for any joint 3-stone allocation.
    """
    # DFS over simple paths on the 8-node chemistry graph (every simple path has length <= 7)
    # Option 0: do not touch and do not deposit (0 steps, 0 reward)
    best_by_cost_and_dep: dict[tuple[tuple[int, ...], bool], tuple[tuple[int, ...], int, int]] = {}

    def _record(seq: tuple[int, ...], cvec: tuple[int, ...], end_sig: tuple[int, int, int]) -> None:
        r_end = int(rew_true[end_sig])
        # Deposit option (only beneficial if r_end > 0)
        if r_end > 0:
            key = (cvec, True)
            steps = len(seq) + 1
            cur = best_by_cost_and_dep.get(key)
            if cur is None or r_end > cur[2] or (r_end == cur[2] and steps < cur[1]):
                best_by_cost_and_dep[key] = (seq, steps, r_end)

    # Always allow skipping this stone entirely (0 cost, 0 steps, 0 reward)
    best_by_cost_and_dep[((0, 0, 0, 0, 0, 0), False)] = ((), 0, 0)
    _record((), (0, 0, 0, 0, 0, 0), start_sig)

    # Bounded DFS on simple paths (visited prevents cycles -> strictly <= 7 dips, tiny search space)
    stack: list[tuple[tuple[int, int, int], tuple[int, ...], list[int], frozenset[tuple[int, int, int]]]] = [
        (start_sig, (), [0, 0, 0, 0, 0, 0], frozenset({start_sig}))
    ]
    while stack:
        u, seq, cvec, vis = stack.pop()
        if len(seq) >= max_dips:
            continue
        for p in range(6):
            if cvec[p] + 1 > avail_counts[p]:
                continue
            v = trans_true.get((u, p), u)
            if v == u or v in vis:
                continue
            nc = list(cvec)
            nc[p] += 1
            nseq = seq + (p,)
            nc_t = tuple(nc)
            _record(nseq, nc_t, v)
            stack.append((v, nseq, nc, vis | {v}))

    # Prune strictly dominated plans: plan A dominates B if A uses <= potions on every type,
    # uses <= total steps, and achieves >= reward.
    raw = [
        (seq, cvec, steps, dep, rew)
        for (cvec, dep), (seq, steps, rew) in best_by_cost_and_dep.items()
    ]
    raw.sort(key=lambda x: (-x[4], x[2], sum(x[1])))
    pareto: list[tuple[tuple[int, ...], tuple[int, ...], int, bool, int]] = []
    for cand in raw:
        _, cc, cs, _, cr = cand
        dominated = False
        for kept in pareto:
            _, kc, ks, _, kr = kept
            if kr >= cr and ks <= cs and all(kc[p] <= cc[p] for p in range(6)):
                dominated = True
                break
        if not dominated:
            pareto.append(cand)
    return pareto


def solve_alchemy_trial_exact_optimal(
    stone_sigs: Sequence[tuple[int, int, int]],
    avail_potion_counts: Sequence[int],
    trans_true: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]],
    rew_true: dict[tuple[int, int, int], int],
    *,
    max_steps_per_trial: int = 20,
) -> tuple[int, list[tuple[tuple[int, ...], bool]]]:
    """Proven exact joint-allocation optimal solver for one Alchemy trial.

    Jointly optimizes potion allocation and step budget across all stones simultaneously
    under official `max_steps_per_trial`. Returns `(optimal_reward, [(potion_seq, deposit), ...])`.
    """
    n_stones = len(stone_sigs)
    avail = tuple(int(avail_potion_counts[p]) for p in range(6))
    per_stone = [
        _pareto_stone_plans(stone_sigs[i], trans_true, rew_true, avail, max_dips=min(7, max_steps_per_trial - 1))
        for i in range(n_stones)
    ]

    best_rew = -10**9
    best_steps = 10**9
    best_choice: list[tuple[tuple[int, ...], bool]] = [((), False) for _ in range(n_stones)]

    # Branch-and-bound over stone index (n_stones == 3 -> instantaneous, exact!)
    suffix_max = [0] * (n_stones + 1)
    for i in range(n_stones - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + max(p[4] for p in per_stone[i])

    cur_choice: list[tuple[tuple[int, ...], bool]] = [((), False) for _ in range(n_stones)]

    def _dfs(idx: int, rem_p: list[int], steps_used: int, rew_acc: int) -> None:
        nonlocal best_rew, best_steps, best_choice
        if rew_acc + suffix_max[idx] < best_rew:
            return
        if idx == n_stones:
            if rew_acc > best_rew or (rew_acc == best_rew and steps_used < best_steps):
                best_rew = rew_acc
                best_steps = steps_used
                best_choice = list(cur_choice)
            return
        for seq, cvec, st, dep, rw in per_stone[idx]:
            if steps_used + st > max_steps_per_trial:
                continue
            ok = True
            for p in range(6):
                if cvec[p] > rem_p[p]:
                    ok = False
                    break
            if not ok:
                continue
            for p in range(6):
                rem_p[p] -= cvec[p]
            cur_choice[idx] = (seq, dep)
            _dfs(idx + 1, rem_p, steps_used + st, rew_acc + rw)
            for p in range(6):
                rem_p[p] += cvec[p]

    _dfs(0, list(avail), 0, 0)
    return int(best_rew), best_choice


def eval_official_alchemy_exact_oracle(
    seed: int,
    *,
    num_trials: int = 10,
    max_steps_per_trial: int = 20,
    reward_weights: Any | None = None,
) -> float:
    """Execute the mathematically proven exact optimal single-trial oracle on official `SymbolicAlchemy`."""
    sess = OfficialSymbolicAlchemySession(
        seed,
        num_trials=num_trials,
        max_steps_per_trial=max_steps_per_trial,
        reward_weights=reward_weights,
    )
    trans_true, rew_true = sess.oracle_chemistry_and_trial_state()
    while not sess.done():
        obs = sess.current_obs()
        trial_id = obs.trial_number
        stone_slots = [s[0] for s in obs.stones]
        stone_sigs = [coords_to_sig(s[1]) for s in obs.stones]
        pots_by_type: dict[int, list[int]] = {p: [] for p in range(6)}
        for p_slot, p_type in obs.potions:
            pots_by_type[p_type].append(p_slot)
        avail_counts = [len(pots_by_type[p]) for p in range(6)]
        _, plan = solve_alchemy_trial_exact_optimal(
            stone_sigs,
            avail_counts,
            trans_true,
            rew_true,
            max_steps_per_trial=max_steps_per_trial,
        )
        for s_slot, (p_seq, should_dep) in zip(stone_slots, plan):
            for p_type in p_seq:
                if sess.done() or sess.current_obs().trial_number != trial_id:
                    break
                p_slot = pots_by_type[p_type].pop()
                sess.step_dip(s_slot, p_slot)
            if should_dep and not sess.done() and sess.current_obs().trial_number == trial_id:
                sess.step_deposit(s_slot)
        if not sess.done() and sess.current_obs().trial_number == trial_id:
            sess.step_end_trial()
    return float(sess.total_reward)


def eval_official_alchemy_random_bot(
    seed: int,
    rng: np.random.Generator,
    *,
    num_trials: int = 10,
    max_steps_per_trial: int = 20,
    reward_weights: Any | None = None,
) -> float:
    """Random heuristic matching DeepMind's `RandomActionBot`: dips random stones into random
    potions while reserving steps to deposit positive-indicator stones into the cauldron."""
    sess = OfficialSymbolicAlchemySession(
        seed,
        num_trials=num_trials,
        max_steps_per_trial=max_steps_per_trial,
        reward_weights=reward_weights,
    )
    while not sess.done():
        obs = sess.current_obs()
        trial_id = obs.trial_number
        # Reserve enough steps to deposit all remaining stones
        while not sess.done() and obs.trial_number == trial_id:
            rem_steps = obs.max_steps_per_trial - obs.steps_this_trial
            pos_stones = [s for s in obs.stones if s[2] > 0.0]
            non_max_stones = [s for s in obs.stones if s[2] < 0.99]
            if not obs.potions or not non_max_stones or rem_steps <= len(obs.stones) + 1:
                # Deposit all positive stones and end trial
                for s_slot, _, val in pos_stones:
                    if sess.done() or sess.current_obs().trial_number != trial_id:
                        break
                    obs, _, _ = sess.step_deposit(s_slot)
                if not sess.done() and sess.current_obs().trial_number == trial_id:
                    obs, _, _ = sess.step_end_trial()
                break
            s_choice = non_max_stones[int(rng.integers(len(non_max_stones)))][0]
            p_choice = obs.potions[int(rng.integers(len(obs.potions)))][0]
            obs, _, _ = sess.step_dip(s_choice, p_choice)
    return float(sess.total_reward)
