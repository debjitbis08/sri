"""Phase K.8 Milestone 1 — World R1, Numeric ParseSlate fixtures, and calibration.

Implements the frozen contract `docs/phase-k8-r1-world-gate-contract.md`:
  - Seed-scoped opaque `LemmaTable` (IDs 101..116) and `L1Schema` with shuffled `obs_acts` rows;
  - Opaque `obs_disc: int64[2, 3]` where reset `obs_disc[0, 2]` supplies `no_exec_code`;
  - Controlled `NumericParseSlate` tree fixtures (`k = 1..4`, balanced/left-skewed/right-skewed,
    randomized row/node IDs, pair-shared permutation for nested pairs, byte-identical candidate
    arrays for ambiguity pairs) validated by `validate_numeric_parseslate`;
  - Deterministic kinematic wall-code calibration transitions (`16 x 5 = 80` single-step transitions)
    with explicit coverage assertion over all ambiguity fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments import k8_numeric_parseslate as NPS
from experiments.phase_k5_worlds import D, PerceptionObs

GATE_SEED = 843
DEVELOPMENT_SEEDS = (844, 845, 846, 847)
SMOKE_SEED = 848

ROOM_SIZE = 11
MAX_STEPS = 48

# Canonical R1 action indices (internal to simulator/scorer only; agent sees opaque permuted IDs)
L1_FWD, L1_BWD, L1_TL, L1_TR, L1_NOOP, L1_DONE = range(6)
MOTION_ACTIONS = (L1_FWD, L1_BWD, L1_TL, L1_TR)

# Discourse connective canonical directions (internal to simulator/scorer only)
SEQ_FWD = 0  # `then`: left subtree then right subtree
SEQ_REV = 1  # `after`: right subtree then left subtree

# Shared lexicon slot indices (16 slots, opaque IDs 101..116)
(
    LEX_FWD,
    LEX_BWD,
    LEX_TL,
    LEX_TR,
    LEX_1,
    LEX_2,
    LEX_3,
    LEX_THEN,
    LEX_PICK,
    LEX_PUT,
    LEX_KEY,
    LEX_BALL,
    LEX_LIGHT,
    LEX_HEAVY,
    LEX_NOT,
    LEX_AFTER,
) = range(16)

ACTION_TO_LEX = {
    L1_FWD: LEX_FWD,
    L1_BWD: LEX_BWD,
    L1_TL: LEX_TL,
    L1_TR: LEX_TR,
}
COUNT_TO_LEX = {1: LEX_1, 2: LEX_2, 3: LEX_3}
CONN_TO_LEX = {SEQ_FWD: LEX_THEN, SEQ_REV: LEX_AFTER}

# Direction vectors for ori in {0: N, 1: E, 2: S, 3: W}
ORI_DX = (0, 1, 0, -1)
ORI_DY = (-1, 0, 1, 0)


def rng(seed: int, *stream: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), 8, *[int(s) for s in stream]])


# =============================================================================
# Binary Discourse Tree AST (Simulator-Side Only, Never Exposed to Core)
# =============================================================================


@dataclass(frozen=True)
class LeafClause:
    action: int  # canonical L1_FWD..L1_TR
    count: int   # 1..3


@dataclass(frozen=True)
class BranchNode:
    left: TreeNode
    right: TreeNode
    direction: int  # SEQ_FWD (`then`) or SEQ_REV (`after`)


TreeNode = LeafClause | BranchNode


def flatten_tree(node: TreeNode) -> list[tuple[int, int]]:
    """Expand a canonical binary discourse tree into ordered `(action, count)` clauses."""
    if isinstance(node, LeafClause):
        return [(int(node.action), int(node.count))]
    if node.direction == SEQ_FWD:
        return flatten_tree(node.left) + flatten_tree(node.right)
    return flatten_tree(node.right) + flatten_tree(node.left)


def tree_target_events(node: TreeNode) -> list[int]:
    """Expand a canonical binary discourse tree into scorer-accepted canonical action sequence."""
    events: list[int] = []
    for act, cnt in flatten_tree(node):
        events.extend([act] * cnt)
    return events


def tree_leaves(node: TreeNode) -> list[LeafClause]:
    if isinstance(node, LeafClause):
        return [node]
    return tree_leaves(node.left) + tree_leaves(node.right)


def tree_depth(node: TreeNode) -> int:
    if isinstance(node, LeafClause):
        return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))


# =============================================================================
# Schema, Observations, and Run State
# =============================================================================


@dataclass(frozen=True)
class R1Schema:
    act_ids: tuple[int, ...]         # canonical index -> opaque action ID
    id_to_canon: dict[int, int]      # opaque action ID -> canonical index
    act_row_perm: tuple[int, ...]    # shuffled row order of obs_acts (independent of canonical meaning)
    focal_id: int
    k_exec: int
    exec_codes: tuple[int, int]      # (0=no_exec/bump/noop, 1=succeeded)
    k_local: int
    local_codes: tuple[int, ...]     # 16 permuted codes for 4-bit egocentric wall pattern


@dataclass
class K8R1Obs(PerceptionObs):
    """Exact numeric observation perimeter for Phase K.8 World R1."""

    parse_slate: NPS.NumericParseSlate | None = None
    goal_visible: int = 0


@dataclass(frozen=True)
class CalibrationTransition:
    """One opaque kinematic calibration transition (zero language, zero ctrl_goal)."""

    local_code_pre: int
    opaque_action_id: int
    no_exec_code: int
    exec_code_post: int
    local_code_post: int


@dataclass(frozen=True)
class R1EpisodeSpec:
    episode_key: int
    stratum: str
    tree_alt0: TreeNode
    tree_alt1: TreeNode | None
    gold_alt: int               # 0 or 1 (which candidate is intended/feasible)
    start_x: int
    start_y: int
    start_ori: int
    extra_walls: frozenset[tuple[int, int]]
    parse_slate: NPS.NumericParseSlate
    shape_tag: str = ""
    pair_id: int = -1
    pair_member: int = -1


class K8Run:
    """Seed-scoped opaque LemmaTable (101..116) and World R1 schema."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        # Substream 0: opaque LemmaTable IDs in 101..116 (0 = pad)
        lex_rng = rng(self.seed, 0)
        self.lexicon = (101 + lex_rng.permutation(16)).astype(np.int64)
        self.lex_to_slot = {int(tok): i for i, tok in enumerate(self.lexicon)}

        # Substream 1: opaque action IDs, shuffled obs_acts row order, and attribute codes
        sc_rng = rng(self.seed, 1)
        base = 4_000_000
        act_perm = sc_rng.permutation(6)
        act_ids = tuple(int(base + 10 + x) for x in act_perm)
        id_to_canon = {aid: c for c, aid in enumerate(act_ids)}
        act_row_perm = tuple(int(x) for x in sc_rng.permutation(6))
        attr_perm = sc_rng.permutation(32)
        self.schema = R1Schema(
            act_ids=act_ids,
            id_to_canon=id_to_canon,
            act_row_perm=act_row_perm,
            focal_id=int(base + 1),
            k_exec=int(base + 100 + attr_perm[0]),
            exec_codes=(int(base + 200 + attr_perm[1]), int(base + 200 + attr_perm[2])),
            k_local=int(base + 100 + attr_perm[3]),
            local_codes=tuple(int(base + 300 + i) for i in sc_rng.permutation(16)),
        )

    def encode_tree_to_slot(
        self,
        tree: TreeNode,
        perm_rng: np.random.Generator,
        *,
        fixed_leaf_ids: list[int] | None = None,
        fixed_leaf_row_order: list[int] | None = None,
        fixed_mention_ids: list[int] | None = None,
        fixed_internal_ids: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Encode one canonical `TreeNode` into `(mentions_k, frames_k, edges_k, root_node_id)`
        with randomized (or pair-shared) row order and disjoint node IDs in `1..32`."""
        leaves = tree_leaves(tree)
        n_leaves = len(leaves)
        n_edges = n_leaves - 1
        assert 1 <= n_leaves <= NPS.F_MAX and n_edges <= NPS.E_MAX

        if fixed_leaf_ids is not None and fixed_internal_ids is not None:
            leaf_ids = list(fixed_leaf_ids)
            internal_ids = list(fixed_internal_ids)
        else:
            pool = [int(x) for x in (1 + perm_rng.permutation(32))]
            leaf_ids = pool[:n_leaves]
            internal_ids = pool[n_leaves : n_leaves + n_edges]

        if fixed_mention_ids is not None:
            mention_ids = list(fixed_mention_ids)
        else:
            mention_ids = [int(x) for x in (1 + perm_rng.permutation(16)[:n_leaves])]

        if fixed_leaf_row_order is not None:
            leaf_row_order = list(fixed_leaf_row_order)
        else:
            leaf_row_order = [int(x) for x in perm_rng.permutation(n_leaves)]

        mentions_k = np.zeros((NPS.M_MAX, 6), dtype=np.int64)
        frames_k = np.zeros((NPS.F_MAX, 7), dtype=np.int64)
        edges_k = np.zeros((NPS.E_MAX, 4), dtype=np.int64)

        for row_idx, leaf_idx in enumerate(leaf_row_order):
            lf = leaves[leaf_idx]
            mid = mention_ids[leaf_idx]
            fid = leaf_ids[leaf_idx]
            pred_id = int(self.lexicon[ACTION_TO_LEX[lf.action]])
            num_id = int(self.lexicon[COUNT_TO_LEX[lf.count]])
            mentions_k[row_idx] = [mid, 0, 0, num_id, 1, 0]
            frames_k[row_idx] = [fid, pred_id, 0, mid, 0, 0, 1]

        edge_rows: list[tuple[int, int, int, int]] = []
        leaf_cursor = 0
        int_cursor = 0

        def walk(node: TreeNode) -> int:
            nonlocal leaf_cursor, int_cursor
            if isinstance(node, LeafClause):
                nid = leaf_ids[leaf_cursor]
                leaf_cursor += 1
                return nid
            lc = walk(node.left)
            rc = walk(node.right)
            pid = internal_ids[int_cursor]
            int_cursor += 1
            rel_id = int(self.lexicon[CONN_TO_LEX[node.direction]])
            edge_rows.append((pid, lc, rc, rel_id))
            return pid

        root_node_id = walk(tree)
        if edge_rows:
            edge_perm = perm_rng.permutation(len(edge_rows))
            for out_idx, src_idx in enumerate(edge_perm):
                edges_k[out_idx] = list(edge_rows[int(src_idx)])

        return mentions_k, frames_k, edges_k, root_node_id

    def build_parseslate(
        self,
        tree0: TreeNode,
        perm_rng: np.random.Generator,
        *,
        tree1: TreeNode | None = None,
        tag_margin: float = 0.85,
        fixed_leaf_ids: list[int] | None = None,
        fixed_leaf_row_order: list[int] | None = None,
        fixed_mention_ids: list[int] | None = None,
        fixed_internal_ids: list[int] | None = None,
    ) -> NPS.NumericParseSlate:
        mentions = np.zeros((NPS.K_ALT, NPS.M_MAX, 6), dtype=np.int64)
        frames = np.zeros((NPS.K_ALT, NPS.F_MAX, 7), dtype=np.int64)
        edges = np.zeros((NPS.K_ALT, NPS.E_MAX, 4), dtype=np.int64)
        roots = np.zeros((NPS.K_ALT,), dtype=np.int64)
        alt_valid = np.zeros((NPS.K_ALT,), dtype=np.uint8)

        m0, f0, e0, r0 = self.encode_tree_to_slot(
            tree0,
            perm_rng,
            fixed_leaf_ids=fixed_leaf_ids,
            fixed_leaf_row_order=fixed_leaf_row_order,
            fixed_mention_ids=fixed_mention_ids,
            fixed_internal_ids=fixed_internal_ids,
        )
        mentions[0], frames[0], edges[0], roots[0], alt_valid[0] = m0, f0, e0, r0, 1
        status = NPS.STATUS_OK

        if tree1 is not None:
            # Share exact leaf/mention IDs and row order between alt 0 and alt 1
            m1, f1, e1, r1 = self.encode_tree_to_slot(
                tree1,
                perm_rng,
                fixed_leaf_ids=fixed_leaf_ids,
                fixed_leaf_row_order=fixed_leaf_row_order,
                fixed_mention_ids=fixed_mention_ids,
                fixed_internal_ids=fixed_internal_ids,
            )
            mentions[1], frames[1], edges[1], roots[1], alt_valid[1] = m1, f1, e1, r1, 1
            status = NPS.STATUS_OK_AMBIGUOUS

        nps = NPS.NumericParseSlate(
            mentions=mentions,
            frames=frames,
            discourse_edges=edges,
            root_node_id=roots,
            alt_valid=alt_valid,
            tag_margin=float(tag_margin),
            projection_status=status,
        )
        errs = NPS.validate_numeric_parseslate(nps)
        if errs:
            raise ValueError(f"Invalid R1 NumericParseSlate: {errs}")
        return nps


# =============================================================================
# World R1 Simulator
# =============================================================================


class WorldR1:
    """Locally aliased 11x11 kinematic room with shuffled obs_acts and ordered-event scoring."""

    def __init__(
        self,
        run: K8Run,
        spec: R1EpisodeSpec,
        *,
        goal_visible: int = 0,
        max_steps: int = MAX_STEPS,
        override_act_row_perm: tuple[int, ...] | None = None,
    ) -> None:
        self.run = run
        self.sc = run.schema
        self.spec = spec
        self.goal_visible = int(goal_visible)
        self.max_steps = int(max_steps)
        self.act_row_perm = (
            tuple(int(x) for x in override_act_row_perm)
            if override_act_row_perm is not None
            else self.sc.act_row_perm
        )

        gold_tree = spec.tree_alt0 if spec.gold_alt == 0 else spec.tree_alt1
        assert gold_tree is not None
        self.target_events: list[int] = tree_target_events(gold_tree)
        self.extra_walls = spec.extra_walls

        self.x = int(spec.start_x)
        self.y = int(spec.start_y)
        self.ori = int(spec.start_ori)
        self.steps = 0
        self.done = False
        self.solved = False
        self.emitted_done = False
        self.last_succeeded = 0
        self.qualifying_events: list[int] = []
        self.wall_bumps = 0

    def _is_wall(self, x: int, y: int) -> bool:
        if x <= 0 or x >= ROOM_SIZE - 1 or y <= 0 or y >= ROOM_SIZE - 1:
            return True
        return (x, y) in self.extra_walls

    def _local_wall_bits(self) -> int:
        bits = 0
        for bit_idx, rel in enumerate((0, 1, 2, 3)):
            d = (self.ori + rel) % 4
            if self._is_wall(self.x + ORI_DX[d], self.y + ORI_DY[d]):
                bits |= 1 << bit_idx
        return bits

    def obs(self) -> K8R1Obs:
        sc = self.sc
        acts = np.zeros((6, 3), dtype=np.int64)
        for row_idx, canon in enumerate(self.act_row_perm):
            acts[row_idx, 0] = sc.act_ids[canon]
            acts[row_idx, 1] = 0
            acts[row_idx, 2] = 1 if canon == L1_DONE else 0
        disc = np.array(
            [
                [sc.focal_id, sc.k_exec, sc.exec_codes[self.last_succeeded]],
                [sc.focal_id, sc.k_local, sc.local_codes[self._local_wall_bits()]],
            ],
            dtype=np.int64,
        )
        flags = np.array(
            [int(self.done), int(self.solved), int(self.steps), 0, 0, 0],
            dtype=np.int64,
        )
        return K8R1Obs(
            ids=np.array([sc.focal_id], dtype=np.int64),
            focal=0,
            disc=disc,
            cont=np.zeros((1, 0), dtype=np.float64),
            dims=np.array([0], dtype=np.int64),
            edges=np.zeros((0, 3), dtype=np.int64),
            acts=acts,
            goals=np.zeros((0, 3), dtype=np.int64),
            prompt=np.zeros((0,), dtype=np.int64),
            flags=flags,
            reward=1.0 if self.solved else 0.0,
            feat=np.zeros((1, D), dtype=np.float64),
            load=np.full((1,), np.nan, dtype=np.float64),
            parse_slate=self.spec.parse_slate,
            goal_visible=self.goal_visible,
        )

    def step(self, opaque_action_id: int) -> K8R1Obs:
        if self.done:
            return self.obs()
        canon = self.sc.id_to_canon[int(opaque_action_id)]
        self.steps += 1

        if canon == L1_DONE:
            self.emitted_done = True
            self.done = True
            self.solved = self.qualifying_events == self.target_events
            self.last_succeeded = 0
            return self.obs()

        succeeded = 0
        if canon == L1_FWD:
            nx, ny = self.x + ORI_DX[self.ori], self.y + ORI_DY[self.ori]
            if not self._is_wall(nx, ny):
                self.x, self.y = nx, ny
                succeeded = 1
            else:
                self.wall_bumps += 1
        elif canon == L1_BWD:
            nx, ny = self.x - ORI_DX[self.ori], self.y - ORI_DY[self.ori]
            if not self._is_wall(nx, ny):
                self.x, self.y = nx, ny
                succeeded = 1
            else:
                self.wall_bumps += 1
        elif canon == L1_TL:
            self.ori = (self.ori + 3) % 4
            succeeded = 1
        elif canon == L1_TR:
            self.ori = (self.ori + 1) % 4
            succeeded = 1
        elif canon == L1_NOOP:
            succeeded = 0

        self.last_succeeded = succeeded
        if succeeded == 1 and canon in MOTION_ACTIONS:
            self.qualifying_events.append(canon)
        if self.steps >= self.max_steps:
            self.done = True
            self.solved = False
        return self.obs()


def is_sequence_feasible(
    events: list[int],
    start_x: int,
    start_y: int,
    start_ori: int,
    extra_walls: frozenset[tuple[int, int]],
) -> bool:
    """Return True iff executing `events` from `(start_x, start_y, start_ori)` hits zero walls."""
    x, y, ori = int(start_x), int(start_y), int(start_ori)
    for canon in events:
        if canon == L1_FWD:
            nx, ny = x + ORI_DX[ori], y + ORI_DY[ori]
            if nx <= 0 or nx >= ROOM_SIZE - 1 or ny <= 0 or ny >= ROOM_SIZE - 1 or (nx, ny) in extra_walls:
                return False
            x, y = nx, ny
        elif canon == L1_BWD:
            nx, ny = x - ORI_DX[ori], y - ORI_DY[ori]
            if nx <= 0 or nx >= ROOM_SIZE - 1 or ny <= 0 or ny >= ROOM_SIZE - 1 or (nx, ny) in extra_walls:
                return False
            x, y = nx, ny
        elif canon == L1_TL:
            ori = (ori + 3) % 4
        elif canon == L1_TR:
            ori = (ori + 1) % 4
    return True


# =============================================================================
# Deterministic Kinematic Wall-Code Calibration
# =============================================================================


def build_calibration_transitions(run: K8Run) -> list[CalibrationTransition]:
    """Generate 80 deterministic 1-step calibration transitions covering all 16 wall patterns
    x 5 non-DONE actions. Uses reset `obs_disc[0, 2]` for `no_exec_code` (zero simulator internals)."""
    sc = run.schema
    dummy_slate = NPS.empty_numeric_parseslate(NPS.STATUS_EMPTY_PARSE, tag_margin=0.0)
    transitions: list[CalibrationTransition] = []

    for wb in range(16):
        walls: set[tuple[int, int]] = set()
        for bit_idx, rel in enumerate((0, 1, 2, 3)):
            if wb & (1 << bit_idx):
                walls.add((5 + ORI_DX[rel], 5 + ORI_DY[rel]))
        spec = R1EpisodeSpec(
            episode_key=9000 + wb,
            stratum="calibration",
            tree_alt0=LeafClause(L1_FWD, 1),
            tree_alt1=None,
            gold_alt=0,
            start_x=5,
            start_y=5,
            start_ori=0,
            extra_walls=frozenset(walls),
            parse_slate=dummy_slate,
        )
        for canon in (L1_FWD, L1_BWD, L1_TL, L1_TR, L1_NOOP):
            w = WorldR1(run, spec)
            obs0 = w.obs()
            no_exec_code = int(obs0.disc[0, 2])
            local_pre = int(obs0.disc[1, 2])
            aid = sc.act_ids[canon]
            obs1 = w.step(aid)
            transitions.append(
                CalibrationTransition(
                    local_code_pre=local_pre,
                    opaque_action_id=aid,
                    no_exec_code=no_exec_code,
                    exec_code_post=int(obs1.disc[0, 2]),
                    local_code_post=int(obs1.disc[1, 2]),
                )
            )
    return transitions


def fit_kinematic_table(
    transitions: list[CalibrationTransition],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Build opaque `(P_exec, T_next)` tables strictly from raw calibration transitions."""
    p_exec: dict[tuple[int, int], int] = {}
    t_next: dict[tuple[int, int], int] = {}
    for tr in transitions:
        key = (tr.local_code_pre, tr.opaque_action_id)
        succeeded = int(tr.exec_code_post != tr.no_exec_code)
        p_exec[key] = succeeded
        t_next[key] = tr.local_code_post
    return p_exec, t_next


# =============================================================================
# Fixture Generators (Exact Counts per Frozen Contract)
# =============================================================================


def _open_start(gen: np.random.Generator, margin: int = 3) -> tuple[int, int, int]:
    """Pick a room interior pose with at least `margin` open cells in every direction."""
    lo, hi = margin + 1, ROOM_SIZE - margin - 2
    x = int(gen.integers(lo, hi + 1)) if lo <= hi else 5
    y = int(gen.integers(lo, hi + 1)) if lo <= hi else 5
    ori = int(gen.integers(0, 4))
    return x, y, ori


def build_r1_datasets(run: K8Run) -> dict[str, list[R1EpisodeSpec]]:
    """Build all R1 training (`T1`) and evaluation strata with frozen contract counts."""
    gen = rng(run.seed, 2)
    ep_counter = 0

    def next_key() -> int:
        nonlocal ep_counter
        ep_counter += 1
        return ep_counter

    # --- 1. T1 training: 24 k=1 + 24 identifiable k=2 (strictly excluding (BWD/TL/TR, 3)) ---
    t1_k1: list[R1EpisodeSpec] = []
    # 8 base (act, n in {1,2}) x 2 = 16, plus 4 extra (act, 1..2) + 4 x (FWD, 3) = 24
    k1_templates: list[tuple[int, int]] = []
    for a in MOTION_ACTIONS:
        for n in (1, 2):
            k1_templates.extend([(a, n), (a, n)])
    for a in MOTION_ACTIONS:
        k1_templates.append((a, int(gen.integers(1, 3))))
    k1_templates.extend([(L1_FWD, 3)] * 4)
    assert len(k1_templates) == 24
    for a, n in k1_templates:
        tree = LeafClause(a, n)
        x, y, ori = _open_start(gen, margin=3)
        nps = run.build_parseslate(tree, gen)
        t1_k1.append(
            R1EpisodeSpec(next_key(), "t1_k1", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k1")
        )

    t1_k2: list[R1EpisodeSpec] = []
    # 12 `then` + 12 `after`, every episode has a0 != a1 and n in {1, 2} (strictly no 3!)
    distinct_pairs = [(a, b) for a in MOTION_ACTIONS for b in MOTION_ACTIONS if a != b]
    assert len(distinct_pairs) == 12
    for direction in (SEQ_FWD, SEQ_REV):
        order = gen.permutation(12)
        for idx in order:
            a0, a1 = distinct_pairs[int(idx)]
            n0 = int(gen.integers(1, 3))
            n1 = int(gen.integers(1, 3))
            tree = BranchNode(LeafClause(a0, n0), LeafClause(a1, n1), direction)
            x, y, ori = _open_start(gen, margin=3)
            nps = run.build_parseslate(tree, gen)
            t1_k2.append(
                R1EpisodeSpec(next_key(), "t1_k2", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k2")
            )

    # --- 2. r1_grounding (24 eps): fresh layouts of seen k=1,2 combinations ---
    r1_grounding: list[R1EpisodeSpec] = []
    for idx in range(12):
        a = MOTION_ACTIONS[idx % 4]
        n = 3 if (a == L1_FWD and idx >= 8) else (1 if idx % 2 == 0 else 2)
        tree = LeafClause(a, n)
        x, y, ori = _open_start(gen, margin=3)
        nps = run.build_parseslate(tree, gen)
        r1_grounding.append(
            R1EpisodeSpec(next_key(), "r1_grounding", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k1")
        )
    for idx in range(12):
        direction = SEQ_FWD if idx < 6 else SEQ_REV
        a0, a1 = distinct_pairs[int(gen.integers(0, 12))]
        n0 = int(gen.integers(1, 3))
        n1 = int(gen.integers(1, 3))
        tree = BranchNode(LeafClause(a0, n0), LeafClause(a1, n1), direction)
        x, y, ori = _open_start(gen, margin=3)
        nps = run.build_parseslate(tree, gen)
        r1_grounding.append(
            R1EpisodeSpec(next_key(), "r1_grounding", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k2")
        )

    # --- 3. r1_numeral_transfer (9 eps): dedicated held-out (BWD/TL/TR, 3) ---
    r1_numeral_transfer: list[R1EpisodeSpec] = []
    for a in (L1_BWD, L1_TL, L1_TR):
        for _ in range(3):
            tree = LeafClause(a, 3)
            x, y, ori = _open_start(gen, margin=3)
            nps = run.build_parseslate(tree, gen)
            r1_numeral_transfer.append(
                R1EpisodeSpec(
                    next_key(), "r1_numeral_transfer", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k1_num3"
                )
            )

    # --- 4. r1_length_and_shape_extrap (48 eps: 16 k=3, 12 k=4 bal, 10 k=4 left, 10 k=4 right) ---
    r1_extrap: list[R1EpisodeSpec] = []

    def sample_leaf_seq(k: int) -> list[LeafClause]:
        # Sample leaves with counts in {1, 2} so any 4-leaf chain fits easily in 11x11 from center
        acts = [MOTION_ACTIONS[int(gen.integers(0, 4))] for _ in range(k)]
        # Ensure at least two distinct actions
        if len(set(acts)) == 1:
            acts[-1] = MOTION_ACTIONS[(acts[-1] + 1) % 4]
        return [LeafClause(a, int(gen.integers(1, 3))) for a in acts]

    def sample_feasible_open_pose(tree: TreeNode) -> tuple[int, int, int] | None:
        evts = tree_target_events(tree)
        # Try center first, then scan interior poses (1..9, 1..9) in deterministic seeded order
        cands = [(5, 5, int(o)) for o in gen.permutation(4)]
        xs = [int(v) for v in gen.permutation(np.arange(1, ROOM_SIZE - 1))]
        ys = [int(v) for v in gen.permutation(np.arange(1, ROOM_SIZE - 1))]
        oris = [int(v) for v in gen.permutation(4)]
        for x, y, ori in cands:
            if is_sequence_feasible(evts, x, y, ori, frozenset()):
                return x, y, ori
        for x in xs:
            for y in ys:
                for ori in oris:
                    if is_sequence_feasible(evts, x, y, ori, frozenset()):
                        return x, y, ori
        return None

    def build_feasible_extrap(tree_fn) -> tuple[TreeNode, int, int, int]:
        for _ in range(64):
            tree = tree_fn()
            pose = sample_feasible_open_pose(tree)
            if pose is not None:
                return tree, pose[0], pose[1], pose[2]
        raise RuntimeError("Could not sample feasible extrapolation tree")

    # 16 k=3 (d=2), 8 right-nested + 8 left-nested, mixing then/after
    for i in range(16):
        c0 = SEQ_FWD if i % 2 == 0 else SEQ_REV
        c1 = SEQ_REV if i % 2 == 0 else SEQ_FWD

        def _make_k3() -> TreeNode:
            l0, l1, l2 = sample_leaf_seq(3)
            return BranchNode(l0, BranchNode(l1, l2, c1), c0) if i < 8 else BranchNode(BranchNode(l0, l1, c0), l2, c1)

        tree, x, y, ori = build_feasible_extrap(_make_k3)
        nps = run.build_parseslate(tree, gen)
        r1_extrap.append(
            R1EpisodeSpec(next_key(), "r1_length_and_shape_extrap", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k3")
        )

    # 12 k=4 balanced (d=2): ((l0 c0 l1) c2 (l2 c1 l3))
    for i in range(12):
        c0 = int(gen.integers(0, 2))
        c1 = 1 - c0
        c2 = i % 2

        def _make_k4_bal() -> TreeNode:
            l0, l1, l2, l3 = sample_leaf_seq(4)
            return BranchNode(BranchNode(l0, l1, c0), BranchNode(l2, l3, c1), c2)

        tree, x, y, ori = build_feasible_extrap(_make_k4_bal)
        nps = run.build_parseslate(tree, gen)
        r1_extrap.append(
            R1EpisodeSpec(
                next_key(), "r1_length_and_shape_extrap", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k4_balanced"
            )
        )

    # 10 k=4 left-skewed (d=3): (((l0 c0 l1) c1 l2) c2 l3)
    for i in range(10):
        c0 = i % 2
        c1 = 1 - c0
        c2 = int(gen.integers(0, 2))

        def _make_k4_left() -> TreeNode:
            l0, l1, l2, l3 = sample_leaf_seq(4)
            return BranchNode(BranchNode(BranchNode(l0, l1, c0), l2, c1), l3, c2)

        tree, x, y, ori = build_feasible_extrap(_make_k4_left)
        nps = run.build_parseslate(tree, gen)
        r1_extrap.append(
            R1EpisodeSpec(
                next_key(), "r1_length_and_shape_extrap", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k4_left_skewed"
            )
        )

    # 10 k=4 right-skewed (d=3): (l0 c0 (l1 c1 (l2 c2 l3)))
    for i in range(10):
        c0 = i % 2
        c1 = 1 - c0
        c2 = int(gen.integers(0, 2))

        def _make_k4_right() -> TreeNode:
            l0, l1, l2, l3 = sample_leaf_seq(4)
            return BranchNode(l0, BranchNode(l1, BranchNode(l2, l3, c2), c1), c0)

        tree, x, y, ori = build_feasible_extrap(_make_k4_right)
        nps = run.build_parseslate(tree, gen)
        r1_extrap.append(
            R1EpisodeSpec(
                next_key(), "r1_length_and_shape_extrap", tree, None, 0, x, y, ori, frozenset(), nps, shape_tag="k4_right_skewed"
            )
        )

    # --- 5. r1_nested_precedence_pairs (16 pairs = 32 eps) ---
    r1_nested: list[R1EpisodeSpec] = []
    for pair_id in range(16):
        # Sample 3 leaves ensuring A then (B after C) and (A then B) after C have disjoint target_events
        while True:
            a_act, b_act, c_act = [MOTION_ACTIONS[int(x)] for x in gen.choice(4, size=3, replace=False)]
            la = LeafClause(a_act, int(gen.integers(1, 3)))
            lb = LeafClause(b_act, int(gen.integers(1, 3)))
            lc = LeafClause(c_act, int(gen.integers(1, 3)))
            t_right = BranchNode(la, BranchNode(lb, lc, SEQ_REV), SEQ_FWD)  # [A; C; B]
            t_left = BranchNode(BranchNode(la, lb, SEQ_FWD), lc, SEQ_REV)   # [C; A; B]
            if tree_target_events(t_right) != tree_target_events(t_left):
                break
        x, y, ori = 5, 5, int(gen.integers(0, 4))
        assert is_sequence_feasible(tree_target_events(t_right), x, y, ori, frozenset())
        assert is_sequence_feasible(tree_target_events(t_left), x, y, ori, frozenset())

        # Pair-shared permutation of leaf IDs, mention IDs, row order, and internal node IDs
        pool = [int(v) for v in (1 + gen.permutation(32))]
        shared_leaf_ids = pool[:3]
        shared_internal_ids = pool[3:5]
        shared_mention_ids = [int(v) for v in (1 + gen.permutation(16)[:3])]
        shared_leaf_row_order = [int(v) for v in gen.permutation(3)]

        nps_r = run.build_parseslate(
            t_right,
            gen,
            fixed_leaf_ids=shared_leaf_ids,
            fixed_leaf_row_order=shared_leaf_row_order,
            fixed_mention_ids=shared_mention_ids,
            fixed_internal_ids=shared_internal_ids,
        )
        nps_l = run.build_parseslate(
            t_left,
            gen,
            fixed_leaf_ids=shared_leaf_ids,
            fixed_leaf_row_order=shared_leaf_row_order,
            fixed_mention_ids=shared_mention_ids,
            fixed_internal_ids=shared_internal_ids,
        )
        assert np.array_equal(nps_r.mentions, nps_l.mentions)
        assert np.array_equal(nps_r.frames, nps_l.frames)

        r1_nested.append(
            R1EpisodeSpec(
                next_key(), "r1_nested_precedence_pairs", t_right, None, 0, x, y, ori, frozenset(), nps_r,
                shape_tag="nested_right", pair_id=pair_id, pair_member=0,
            )
        )
        r1_nested.append(
            R1EpisodeSpec(
                next_key(), "r1_nested_precedence_pairs", t_left, None, 0, x, y, ori, frozenset(), nps_l,
                shape_tag="nested_left", pair_id=pair_id, pair_member=1,
            )
        )

    # --- 6. r1_parse_ambiguity (16 pairs = 32 eps) ---
    # Identical lexical leaves (A=TL, B=TR, C=FWD or A=TR, B=TL, C=FWD) in alt 0 and alt 1;
    # paired worlds (W_0, W_1) swap which adjacent wall is open; feasible index flips 50/50.
    r1_ambig: list[R1EpisodeSpec] = []
    for pair_id in range(16):
        ori = pair_id % 4
        use_left_turn = (pair_id // 4) % 2 == 0
        if use_left_turn:
            la, lb, lc = LeafClause(L1_TL, 1), LeafClause(L1_TR, 1), LeafClause(L1_FWD, 1)
            side_dir = (ori + 3) % 4  # left of ori
        else:
            la, lb, lc = LeafClause(L1_TR, 1), LeafClause(L1_TL, 1), LeafClause(L1_FWD, 1)
            side_dir = (ori + 1) % 4  # right of ori

        t_side = BranchNode(la, BranchNode(lb, lc, SEQ_REV), SEQ_FWD)   # [TL/TR, FWD, TR/TL]
        t_front = BranchNode(BranchNode(la, lb, SEQ_FWD), lc, SEQ_REV)  # [FWD, TL/TR, TR/TL]

        front_cell = (5 + ORI_DX[ori], 5 + ORI_DY[ori])
        side_cell = (5 + ORI_DX[side_dir], 5 + ORI_DY[side_dir])
        walls_side_open = frozenset({front_cell})  # front blocked, side open -> only t_side feasible
        walls_front_open = frozenset({side_cell})  # side blocked, front open -> only t_front feasible

        # Balance which tree is alt 0 vs alt 1 across pairs (pairs 0..7 vs 8..15)
        if pair_id < 8:
            alt0_tree, alt1_tree = t_side, t_front
            w0_walls, w1_walls = walls_side_open, walls_front_open
        else:
            alt0_tree, alt1_tree = t_front, t_side
            w0_walls, w1_walls = walls_front_open, walls_side_open

        pool = [int(v) for v in (1 + gen.permutation(32))]
        shared_leaf_ids = pool[:3]
        shared_internal_ids = pool[3:5]
        shared_mention_ids = [int(v) for v in (1 + gen.permutation(16)[:3])]
        shared_leaf_row_order = [int(v) for v in gen.permutation(3)]

        nps_ambig = run.build_parseslate(
            alt0_tree,
            gen,
            tree1=alt1_tree,
            tag_margin=0.02,
            fixed_leaf_ids=shared_leaf_ids,
            fixed_leaf_row_order=shared_leaf_row_order,
            fixed_mention_ids=shared_mention_ids,
            fixed_internal_ids=shared_internal_ids,
        )
        assert is_sequence_feasible(tree_target_events(alt0_tree), 5, 5, ori, w0_walls)
        assert not is_sequence_feasible(tree_target_events(alt1_tree), 5, 5, ori, w0_walls)
        assert not is_sequence_feasible(tree_target_events(alt0_tree), 5, 5, ori, w1_walls)
        assert is_sequence_feasible(tree_target_events(alt1_tree), 5, 5, ori, w1_walls)

        r1_ambig.append(
            R1EpisodeSpec(
                next_key(), "r1_parse_ambiguity", alt0_tree, alt1_tree, 0, 5, 5, ori, w0_walls, nps_ambig,
                shape_tag="ambig_alt0_feasible", pair_id=pair_id, pair_member=0,
            )
        )
        r1_ambig.append(
            R1EpisodeSpec(
                next_key(), "r1_parse_ambiguity", alt0_tree, alt1_tree, 1, 5, 5, ori, w1_walls, nps_ambig,
                shape_tag="ambig_alt1_feasible", pair_id=pair_id, pair_member=1,
            )
        )

    return {
        "t1_k1": t1_k1,
        "t1_k2": t1_k2,
        "r1_grounding": r1_grounding,
        "r1_numeral_transfer": r1_numeral_transfer,
        "r1_length_and_shape_extrap": r1_extrap,
        "r1_nested_precedence_pairs": r1_nested,
        "r1_parse_ambiguity": r1_ambig,
    }
