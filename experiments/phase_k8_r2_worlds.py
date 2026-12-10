"""Phase K.8 Milestone 2 — World R2 (Frozen K.5 + K.6 Raw-Trace Embodied World & Real Reader Fixtures).

Implements frozen contract `docs/phase-k8-r2-world-gate-contract.md`:
  - Reuses `K8Run(seed).lexicon` (preserving exact R1 numeral 1..3 and connective `then`/`after` IDs),
    plus `LEX_NEXT_TO = 16 -> 117` and unseen nonce IDs `>= 901`;
  - Generates held-out object `feat_32d` and `load` from K.5 `PerceptionRun(791)`'s exact distribution;
  - Exposes entity-indexed shuffled `obs_acts` (`ACT_PICK(obj)`, `ACT_MOVE_RECIP`, `ACT_MOVE_FLOOR`,
    `ACT_DROP`, `ACT_TOUCH_RECIP`, `ACT_COMMIT`, `ACT_DONE`), `NaN` empty hand, opaque `obs_disc`,
    and symmetric `edges` adjacency;
  - Builds scripted `E1–E4` calibration trajectories, `T2` (`36` eps), 6 controlled R2 strata,
    `24` frozen English `ReadingSense v1` fixtures, and `12` controlled nonce trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments import k8_numeric_parseslate as NPS
from experiments import phase_k5_worlds as K5W
from experiments import phase_k8_r1_worlds as R1W
from experiments import ud_reading_frozen as UDR
from src.phase_k6_core.counter import EVT_INC, EVT_NULL

MAX_STEPS_R2 = 64
K5_CAL_SEED = 791

# R2 lexicon slot 16 (`next_to`) -> opaque ID 117 (extends R1's 101..116 without collision)
LEX_NEXT_TO = 16
NEXT_TO_ID = 117

# Canonical R2 object roles (scorer-only; never exposed in observations)
ROLE_LIGHT_KEY = K5W.KEY      # 0 (visual ~ +0.95, load ~ 1.0, pickable)
ROLE_FIXED_KEY = K5W.FIXED    # 1 (visual ~ +0.95, immovable)
ROLE_HEAVY_KEY = K5W.HEAVY    # 2 (visual ~ +0.97, load ~ 4.0, pickable)
ROLE_LIGHT_BALL = K5W.BALL    # 3 (visual ~ +0.30, load ~ 1.0, pickable)

# Canonical R2 verbs (scorer-only)
VERB_PICK = 0
VERB_PUT = 1

# Canonical R2 actuator kinds (internal to simulator)
ACT_PICK = 0
ACT_MOVE_RECIP = 1
ACT_MOVE_FLOOR = 2
ACT_DROP = 3
ACT_TOUCH_RECIP = 4
ACT_COMMIT = 5
ACT_DONE = 6


def r2_rng(seed: int, *stream: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), 82, *[int(s) for s in stream]])


@dataclass(frozen=True)
class R2ClauseSpec:
    verb: int                    # VERB_PICK or VERB_PUT
    shape: int                   # 0=key, 1=ball
    weight: int                  # 0=light, 1=heavy
    count: int                   # 1..3 (1 for pick)
    polarity: int = 1            # +1 affirmative, -1 negated (negates weight/shape contrast)
    landmark_shape: int = -1     # -1 none, 0=key, 1=ball
    landmark_weight: int = -1    # -1 none, 0=light, 1=heavy


@dataclass(frozen=True)
class R2BranchSpec:
    left: R2TreeNode
    right: R2TreeNode
    direction: int  # R1W.SEQ_FWD (`then`) or R1W.SEQ_REV (`after`)


R2TreeNode = R2ClauseSpec | R2BranchSpec


def flatten_r2_tree(node: R2TreeNode) -> list[R2ClauseSpec]:
    if isinstance(node, R2ClauseSpec):
        return [node]
    if node.direction == R1W.SEQ_FWD:
        return flatten_r2_tree(node.left) + flatten_r2_tree(node.right)
    return flatten_r2_tree(node.right) + flatten_r2_tree(node.left)


def r2_leaves(node: R2TreeNode) -> list[R2ClauseSpec]:
    if isinstance(node, R2ClauseSpec):
        return [node]
    return r2_leaves(node.left) + r2_leaves(node.right)


def role_matches_clause(role: int, adj_roles: set[int], cl: R2ClauseSpec) -> bool:
    """Return True iff an object of `role` with adjacent roles `adj_roles` satisfies `cl`."""
    if role == ROLE_FIXED_KEY:
        return False
    obj_shape = 0 if role in (ROLE_LIGHT_KEY, ROLE_HEAVY_KEY) else 1
    obj_weight = 1 if role == ROLE_HEAVY_KEY else 0
    if cl.polarity == 1:
        base_ok = (obj_shape == cl.shape) and (obj_weight == cl.weight)
    else:
        # Scope-local negation on modifier: same shape, opposite weight (e.g., "not heavy key" -> light key)
        base_ok = (obj_shape == cl.shape) and (obj_weight != cl.weight)
    if not base_ok:
        return False
    if cl.landmark_shape >= 0:
        want_lm_role = (
            ROLE_LIGHT_BALL
            if cl.landmark_shape == 1
            else (ROLE_HEAVY_KEY if cl.landmark_weight == 1 else ROLE_LIGHT_KEY)
        )
        return want_lm_role in adj_roles
    return True


def role_matches_shape(role: int, want_shape: int) -> bool:
    obj_shape = 0 if role in (ROLE_LIGHT_KEY, ROLE_HEAVY_KEY, ROLE_FIXED_KEY) else 1
    return obj_shape == want_shape


@dataclass(frozen=True)
class R2ObjectSpec:
    role: int
    feat_32d: np.ndarray  # float64[32]
    mass: float


@dataclass(frozen=True)
class R2Schema:
    focal_id: int
    recip_id: int
    k_exec: int
    exec_codes: tuple[int, int]
    k_at_recip: int
    at_recip_codes: tuple[int, int]  # (away, at_recip)
    k_recip_tog: int
    recip_tog_codes: tuple[int, int]  # (tog_0, tog_1)
    k_adj: int
    base_act_ids: tuple[int, ...]     # opaque IDs for MOVE_RECIP, MOVE_FLOOR, DROP, TOUCH_RECIP, COMMIT, DONE


@dataclass(frozen=True)
class R2Obs:
    ids: np.ndarray           # int64[2 + N_obj]
    disc: np.ndarray          # int64[3, 3]
    edges: np.ndarray         # int64[E, 3]
    acts: np.ndarray          # int64[A, 3]: [opaque_act_id, target_entity_id, is_done]
    feat: np.ndarray          # float64[2 + N_obj, 32]
    carried_load: float       # NaN when empty-handed, finite float when carrying
    parse_slate: NPS.NumericParseSlate
    done: bool
    solved: bool
    steps: int


@dataclass(frozen=True)
class R2EpisodeSpec:
    episode_key: int
    stratum: str
    tree: R2TreeNode
    objects: tuple[R2ObjectSpec, ...]
    adj_pairs: tuple[tuple[int, int], ...]  # pairs of object indices 0..N_obj-1
    parse_slate: NPS.NumericParseSlate
    entity_ids: tuple[int, ...]             # opaque IDs for each object 0..N_obj-1
    pick_act_ids: tuple[int, ...]           # opaque ACT_PICK IDs for each object 0..N_obj-1
    act_row_perm: tuple[int, ...]           # shuffled obs_acts row order
    pair_id: int = -1
    pair_member: int = -1
    english_text: str = ""
    projection_covered: bool = True
    nonce_lemma_id: int = 0


class K8R2Run:
    """Extends `K8Run(seed)` with R2 opaque schema & K.5 feature generator (`PerceptionRun(791)`)."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.r1_run = R1W.K8Run(seed)
        # Preserve exact R1 lexicon (slots 0..15 -> 101..116) and extend slot 16 (`next_to` -> 117)
        self.lexicon = np.concatenate([self.r1_run.lexicon, np.array([NEXT_TO_ID], dtype=np.int64)])
        self.k5_run = K5W.PerceptionRun(K5_CAL_SEED)

        sc_rng = r2_rng(self.seed, 1)
        base = 5_000_000
        attr_perm = sc_rng.permutation(32)
        act_perm = sc_rng.permutation(6)
        self.schema = R2Schema(
            focal_id=base + 1,
            recip_id=base + 2,
            k_exec=int(base + 100 + attr_perm[0]),
            exec_codes=(int(base + 200 + attr_perm[1]), int(base + 200 + attr_perm[2])),
            k_at_recip=int(base + 100 + attr_perm[3]),
            at_recip_codes=(int(base + 210 + attr_perm[4]), int(base + 210 + attr_perm[5])),
            k_recip_tog=int(base + 100 + attr_perm[6]),
            recip_tog_codes=(int(base + 220 + attr_perm[7]), int(base + 220 + attr_perm[8])),
            k_adj=int(base + 100 + attr_perm[9]),
            base_act_ids=tuple(int(4_000_050 + x) for x in act_perm),
        )
        # Map English normalized lemmas to the exact R1/R2 shared opaque lexicon IDs
        self.english_to_id: dict[str, int] = {
            "pick": int(self.lexicon[R1W.LEX_PICK]),
            "grab": int(self.lexicon[R1W.LEX_PICK]),
            "put": int(self.lexicon[R1W.LEX_PUT]),
            "drop": int(self.lexicon[R1W.LEX_PUT]),
            "key": int(self.lexicon[R1W.LEX_KEY]),
            "ball": int(self.lexicon[R1W.LEX_BALL]),
            "light": int(self.lexicon[R1W.LEX_LIGHT]),
            "heavy": int(self.lexicon[R1W.LEX_HEAVY]),
            "not": int(self.lexicon[R1W.LEX_NOT]),
            "one": int(self.lexicon[R1W.LEX_1]),
            "1": int(self.lexicon[R1W.LEX_1]),
            "two": int(self.lexicon[R1W.LEX_2]),
            "2": int(self.lexicon[R1W.LEX_2]),
            "three": int(self.lexicon[R1W.LEX_3]),
            "3": int(self.lexicon[R1W.LEX_3]),
            "then": int(self.lexicon[R1W.LEX_THEN]),
            "after": int(self.lexicon[R1W.LEX_AFTER]),
            "next_to": int(self.lexicon[LEX_NEXT_TO]),
        }

    def sample_objects(self, roles: tuple[int, ...], gen: np.random.Generator) -> tuple[R2ObjectSpec, ...]:
        """Sample `feat_32d` and `mass` from K.5 `PerceptionRun(791)`'s exact distribution."""
        k5 = self.k5_run
        n = len(roles)
        appearance = gen.normal(size=(n, K5W.L))
        appearance *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        for i, role in enumerate(roles):
            proto_idx = 1 if role == ROLE_LIGHT_BALL else 0
            appearance[i, :4] += k5.prototypes[proto_idx]
            col = int(gen.integers(0, k5.palette.shape[0]))
            appearance[i, 4:7] = k5.palette[col]
        shift = gen.normal(0.0, 0.12, K5W.D)
        view_noise = gen.normal(0.0, 0.02, (n, K5W.D))
        feats = appearance @ k5.basis.T + shift + view_noise

        objs: list[R2ObjectSpec] = []
        for i, role in enumerate(roles):
            sigma = float(gen.normal(0.0, 0.05))
            mass = 1.0 + sigma + (3.0 if role == ROLE_HEAVY_KEY else 0.0) + float(gen.normal(0.0, 0.02))
            objs.append(R2ObjectSpec(role=role, feat_32d=feats[i].astype(np.float64), mass=mass))
        return tuple(objs)

    def encode_r2_tree(
        self,
        tree: R2TreeNode,
        gen: np.random.Generator,
        *,
        override_lex: dict[int, int] | None = None,
        fixed_ids: tuple[list[int], list[int], list[int], list[int]] | None = None,
    ) -> NPS.NumericParseSlate:
        """Encode an `R2TreeNode` into a validated `NumericParseSlate`."""
        lex = self.lexicon.copy()
        if override_lex:
            for slot, lid in override_lex.items():
                lex[slot] = int(lid)

        leaves = r2_leaves(tree)
        n_l = len(leaves)
        n_e = n_l - 1

        if fixed_ids is not None:
            leaf_ids, internal_ids, mention_pool, leaf_order = fixed_ids
        else:
            pool = [int(x) for x in (1 + gen.permutation(32))]
            leaf_ids = pool[:n_l]
            internal_ids = pool[n_l : n_l + n_e]
            mention_pool = [int(x) for x in (1 + gen.permutation(16))]
            leaf_order = [int(x) for x in gen.permutation(n_l)]

        mentions = np.zeros((NPS.K_ALT, NPS.M_MAX, 6), dtype=np.int64)
        frames = np.zeros((NPS.K_ALT, NPS.F_MAX, 7), dtype=np.int64)
        edges = np.zeros((NPS.K_ALT, NPS.E_MAX, 4), dtype=np.int64)
        roots = np.zeros((NPS.K_ALT,), dtype=np.int64)
        alt_valid = np.zeros((NPS.K_ALT,), dtype=np.uint8)

        m_cursor = 0
        m_id_cursor = 0
        for row_idx, leaf_idx in enumerate(leaf_order):
            cl = leaves[leaf_idx]
            fid = leaf_ids[leaf_idx]
            pred_id = int(lex[R1W.LEX_PICK if cl.verb == VERB_PICK else R1W.LEX_PUT])
            head_id = int(lex[R1W.LEX_KEY if cl.shape == 0 else R1W.LEX_BALL])
            mod_id = int(lex[R1W.LEX_LIGHT if cl.weight == 0 else R1W.LEX_HEAVY])
            num_id = int(lex[R1W.COUNT_TO_LEX[cl.count]])

            tgt_mid = mention_pool[m_id_cursor]
            m_id_cursor += 1
            mentions[0, m_cursor] = [tgt_mid, head_id, mod_id, num_id, cl.polarity, 0]
            m_cursor += 1

            prep_id = 0
            prep_arg_m = 0
            if cl.landmark_shape >= 0:
                lm_mid = mention_pool[m_id_cursor]
                m_id_cursor += 1
                lm_head = int(lex[R1W.LEX_KEY if cl.landmark_shape == 0 else R1W.LEX_BALL])
                lm_mod = int(lex[R1W.LEX_LIGHT if cl.landmark_weight == 0 else R1W.LEX_HEAVY])
                mentions[0, m_cursor] = [lm_mid, lm_head, lm_mod, int(lex[R1W.LEX_1]), 1, 0]
                m_cursor += 1
                prep_id = int(lex[LEX_NEXT_TO])
                prep_arg_m = lm_mid

            frames[0, row_idx] = [fid, pred_id, 0, tgt_mid, prep_id, prep_arg_m, cl.polarity]

        edge_rows: list[tuple[int, int, int, int]] = []
        l_cur = 0
        i_cur = 0

        def walk(node: R2TreeNode) -> int:
            nonlocal l_cur, i_cur
            if isinstance(node, R2ClauseSpec):
                nid = leaf_ids[l_cur]
                l_cur += 1
                return nid
            lc = walk(node.left)
            rc = walk(node.right)
            pid = internal_ids[i_cur]
            i_cur += 1
            rel_id = int(lex[R1W.CONN_TO_LEX[node.direction]])
            edge_rows.append((pid, lc, rc, rel_id))
            return pid

        root_id = walk(tree)
        if edge_rows:
            for out_idx, src_idx in enumerate(gen.permutation(len(edge_rows))):
                edges[0, out_idx] = list(edge_rows[int(src_idx)])
        roots[0] = root_id
        alt_valid[0] = 1

        nps = NPS.NumericParseSlate(mentions, frames, edges, roots, alt_valid, 0.85, NPS.STATUS_OK)
        errs = NPS.validate_numeric_parseslate(nps)
        if errs:
            raise ValueError(f"Invalid R2 NumericParseSlate: {errs}")
        return nps


# =============================================================================
# World R2 Simulator
# =============================================================================


class WorldR2:
    """Embodied raw-trace world with K.5 object features/loads, NaN empty hands, and ordered clause scorer."""

    def __init__(
        self,
        run: K8R2Run,
        spec: R2EpisodeSpec,
        *,
        max_steps: int = MAX_STEPS_R2,
        override_act_row_perm: tuple[int, ...] | None = None,
    ) -> None:
        self.run = run
        self.sc = run.schema
        self.spec = spec
        self.max_steps = int(max_steps)
        self.n_obj = len(spec.objects)
        self.act_row_perm = (
            tuple(int(x) for x in override_act_row_perm)
            if override_act_row_perm is not None
            else spec.act_row_perm
        )

        self.clauses = flatten_r2_tree(spec.tree)
        self.adj_by_idx: dict[int, set[int]] = {i: set() for i in range(self.n_obj)}
        for a, b in spec.adj_pairs:
            self.adj_by_idx[a].add(b)
            self.adj_by_idx[b].add(a)

        # Dynamic state
        self.present = [True] * self.n_obj  # False once deposited
        self.held_idx = -1                  # -1 = empty-handed (carried_load = NaN)
        self.at_recip = 0                   # 0 = floor, 1 = recipient
        self.recip_tog = 0                  # toggles on deposit or empty touch
        self.last_succeeded = 0
        self.steps = 0
        self.done = False
        self.solved = False

        # Scorer-only bookkeeping
        self.physical_deposits = 0
        self.expensive_errors = 0
        self.wrong_shape_probes = 0
        self.oracle_events: list[int] = []
        self.clause_events: list[tuple[Any, ...]] = []
        self._active_put_idx = 0
        self._active_put_deposits = 0
        self._active_put_role_ok = True

        # Action ID lookup table
        self._act_map: dict[int, tuple[int, int]] = {}
        for oi, pid in enumerate(spec.pick_act_ids):
            self._act_map[int(pid)] = (ACT_PICK, oi)
        base_kinds = (ACT_MOVE_RECIP, ACT_MOVE_FLOOR, ACT_DROP, ACT_TOUCH_RECIP, ACT_COMMIT, ACT_DONE)
        for kind, aid in zip(base_kinds, self.sc.base_act_ids):
            self._act_map[int(aid)] = (kind, -1)

    def _current_clause(self) -> R2ClauseSpec | None:
        idx = len(self.clause_events)
        return self.clauses[idx] if idx < len(self.clauses) else None

    def _adj_roles_of(self, obj_idx: int) -> set[int]:
        return {self.spec.objects[j].role for j in self.adj_by_idx[obj_idx] if self.present[j]}

    def obs(self) -> R2Obs:
        sc = self.sc
        ids = np.array([sc.focal_id, sc.recip_id, *self.spec.entity_ids], dtype=np.int64)
        disc = np.array(
            [
                [sc.focal_id, sc.k_exec, sc.exec_codes[self.last_succeeded]],
                [sc.focal_id, sc.k_at_recip, sc.at_recip_codes[self.at_recip]],
                [sc.recip_id, sc.k_recip_tog, sc.recip_tog_codes[self.recip_tog]],
            ],
            dtype=np.int64,
        )
        edge_rows: list[list[int]] = []
        for a, b in self.spec.adj_pairs:
            if self.present[a] and self.present[b]:
                ea, eb = self.spec.entity_ids[a], self.spec.entity_ids[b]
                edge_rows.append([ea, eb, sc.k_adj])
                edge_rows.append([eb, ea, sc.k_adj])
        edges = np.array(edge_rows, dtype=np.int64) if edge_rows else np.zeros((0, 3), dtype=np.int64)

        # Build canonical action rows, then apply shuffled row permutation
        raw_acts: list[tuple[int, int, int]] = []
        for oi in range(self.n_obj):
            raw_acts.append((int(self.spec.pick_act_ids[oi]), int(self.spec.entity_ids[oi]), 0))
        base_kinds = (ACT_MOVE_RECIP, ACT_MOVE_FLOOR, ACT_DROP, ACT_TOUCH_RECIP, ACT_COMMIT, ACT_DONE)
        for kind, aid in zip(base_kinds, sc.base_act_ids):
            raw_acts.append((int(aid), 0, 1 if kind == ACT_DONE else 0))
        acts = np.array([raw_acts[r] for r in self.act_row_perm], dtype=np.int64)

        feat = np.zeros((2 + self.n_obj, K5W.D), dtype=np.float64)
        for oi, obj in enumerate(self.spec.objects):
            if self.present[oi]:
                feat[2 + oi] = obj.feat_32d

        load = float(self.spec.objects[self.held_idx].mass) if self.held_idx >= 0 else float("nan")
        return R2Obs(
            ids=ids,
            disc=disc,
            edges=edges,
            acts=acts,
            feat=feat,
            carried_load=load,
            parse_slate=self.spec.parse_slate,
            done=self.done,
            solved=self.solved,
            steps=self.steps,
        )

    def step(self, opaque_action_id: int) -> R2Obs:
        if self.done:
            return self.obs()
        kind, obj_idx = self._act_map[int(opaque_action_id)]
        self.steps += 1
        succeeded = 0
        step_evt = EVT_NULL

        if kind == ACT_DONE:
            self.done = True
            self.last_succeeded = 0
            # Single-clause pick can complete at DONE if agent is holding a valid target (even without ACT_COMMIT)
            if len(self.clauses) == 1 and self.clauses[0].verb == VERB_PICK and len(self.clause_events) == 0:
                if self.held_idx >= 0:
                    role = self.spec.objects[self.held_idx].role
                    if role_matches_clause(role, self._adj_roles_of(self.held_idx), self.clauses[0]):
                        self.clause_events.append(("PICK_OK", 0))
                    else:
                        self.expensive_errors += 1
            self.solved = (
                self.expensive_errors == 0
                and len(self.clause_events) == len(self.clauses)
                and all(ev[0] in ("PICK_OK", "PUT_OK") for ev in self.clause_events)
            )
            return self.obs()

        if kind == ACT_PICK:
            if self.held_idx < 0 and self.present[obj_idx]:
                role = self.spec.objects[obj_idx].role
                cur_cl = self._current_clause()
                if cur_cl is not None and not role_matches_shape(role, cur_cl.shape):
                    self.wrong_shape_probes += 1
                if role != ROLE_FIXED_KEY:
                    self.held_idx = obj_idx
                    succeeded = 1
        elif kind == ACT_MOVE_RECIP:
            self.at_recip = 1
            succeeded = 1
        elif kind == ACT_MOVE_FLOOR:
            self.at_recip = 0
            succeeded = 1
        elif kind == ACT_TOUCH_RECIP:
            if self.at_recip == 1 and self.held_idx < 0:
                self.recip_tog ^= 1
                succeeded = 1
        elif kind == ACT_COMMIT:
            if self.held_idx >= 0:
                cur_cl = self._current_clause()
                role = self.spec.objects[self.held_idx].role
                if cur_cl is not None and cur_cl.verb == VERB_PICK and role_matches_clause(
                    role, self._adj_roles_of(self.held_idx), cur_cl
                ):
                    self.clause_events.append(("PICK_OK", len(self.clause_events)))
                else:
                    self.clause_events.append(("PICK_ERR", len(self.clause_events)))
                    self.expensive_errors += 1
                succeeded = 1
        elif kind == ACT_DROP:
            if self.held_idx >= 0:
                dropped_idx = self.held_idx
                self.held_idx = -1
                succeeded = 1
                if self.at_recip == 1:
                    # DEPOSIT transition (consumes object, toggles recipient, increments physical_deposits)
                    self.present[dropped_idx] = False
                    self.recip_tog ^= 1
                    self.physical_deposits += 1
                    step_evt = EVT_INC
                    cur_cl = self._current_clause()
                    role = self.spec.objects[dropped_idx].role
                    if cur_cl is not None and cur_cl.verb == VERB_PUT and role_matches_clause(
                        role, self._adj_roles_of(dropped_idx), cur_cl
                    ):
                        self._active_put_deposits += 1
                        if self._active_put_deposits == cur_cl.count:
                            self.clause_events.append(("PUT_OK", len(self.clause_events)))
                            self._active_put_deposits = 0
                    else:
                        self.expensive_errors += 1
                        self.clause_events.append(("PUT_ERR", len(self.clause_events)))

        self.oracle_events.append(step_evt)
        self.last_succeeded = succeeded
        if self.steps >= self.max_steps:
            self.done = True
            self.solved = False
        return self.obs()


# =============================================================================
# Scripted E1–E4 Event-Identifiability Trajectories
# =============================================================================


@dataclass(frozen=True)
class RawTraceEpisode:
    name: str
    target_count: int
    obs_seq: tuple[R2Obs, ...]      # length T+1: obs_0 .. obs_T
    act_seq: tuple[int, ...]        # length T:   act_0 .. act_{T-1}
    solved: int
    oracle_events: tuple[int, ...]  # length T (excluding DONE): EVT_INC / EVT_NULL
    physical_deposits: int


def build_e1_e4_calibration_traces(run: K8R2Run) -> list[RawTraceEpisode]:
    """Execute the 4 scripted calibration trajectories `E1–E4` (target N=2) on `WorldR2`."""
    gen = r2_rng(run.seed, 10)
    cl = R2ClauseSpec(VERB_PUT, shape=0, weight=0, count=2)
    nps = run.encode_r2_tree(cl, gen)
    sc = run.schema
    a_mrec, a_mflr, a_drop, a_touch, _, a_done = sc.base_act_ids

    def run_script(name: str, script_fn) -> RawTraceEpisode:
        objs = run.sample_objects((ROLE_LIGHT_KEY, ROLE_LIGHT_KEY, ROLE_LIGHT_BALL), gen)
        eids = (5_000_010, 5_000_011, 5_000_012)
        pids = (4_000_100, 4_000_101, 4_000_102)
        perm = tuple(int(x) for x in gen.permutation(3 + 6))
        spec = R2EpisodeSpec(9100, "e_cal", cl, objs, (), nps, eids, pids, perm)
        w = WorldR2(run, spec)
        obs_list = [w.obs()]
        acts = script_fn(pids)
        for a in acts:
            obs_list.append(w.step(a))
        return RawTraceEpisode(
            name=name,
            target_count=2,
            obs_seq=tuple(obs_list),
            act_seq=tuple(acts),
            solved=int(w.solved),
            oracle_events=tuple(w.oracle_events),
            physical_deposits=w.physical_deposits,
        )

    e1 = run_script("E1_valid_2_deposits", lambda p: [p[0], a_mrec, a_drop, a_mflr, p[1], a_mrec, a_drop, a_done])
    e2 = run_script("E2_floor_drop_plus_1_deposit", lambda p: [p[0], a_mflr, a_drop, p[1], a_mrec, a_drop, a_done])
    e3 = run_script("E3_empty_touch_plus_1_deposit", lambda p: [a_mrec, a_touch, a_mflr, p[0], a_mrec, a_drop, a_done])
    e4 = run_script("E4_empty_drop_at_recip_plus_1_deposit", lambda p: [a_mrec, a_drop, a_mflr, p[0], a_mrec, a_drop, a_done])
    return [e1, e2, e3, e4]


# =============================================================================
# R2 Dataset & Real `ReadingSense v1` Bridge Fixture Builders
# =============================================================================


# 24 frozen English sentences for `r2_real_reader_bridge` (covering pick, put, negation, next_to, then/after)
FROZEN_ENGLISH_SUITE: tuple[tuple[str, R2TreeNode], ...] = (
    ("pick the light key", R2ClauseSpec(VERB_PICK, 0, 0, 1)),
    ("pick the heavy key", R2ClauseSpec(VERB_PICK, 0, 1, 1)),
    ("pick the light ball", R2ClauseSpec(VERB_PICK, 1, 0, 1)),
    ("grab the light key", R2ClauseSpec(VERB_PICK, 0, 0, 1)),
    ("grab the heavy key", R2ClauseSpec(VERB_PICK, 0, 1, 1)),
    ("grab the light ball", R2ClauseSpec(VERB_PICK, 1, 0, 1)),
    ("put one light key", R2ClauseSpec(VERB_PUT, 0, 0, 1)),
    ("put two light keys", R2ClauseSpec(VERB_PUT, 0, 0, 2)),
    ("put three light keys", R2ClauseSpec(VERB_PUT, 0, 0, 3)),
    ("put one heavy key", R2ClauseSpec(VERB_PUT, 0, 1, 1)),
    ("put two heavy keys", R2ClauseSpec(VERB_PUT, 0, 1, 2)),
    ("put one light ball", R2ClauseSpec(VERB_PUT, 1, 0, 1)),
    ("put two light balls", R2ClauseSpec(VERB_PUT, 1, 0, 2)),
    ("do not pick the heavy key", R2ClauseSpec(VERB_PICK, 0, 1, 1, polarity=-1)),
    ("do not grab the light key", R2ClauseSpec(VERB_PICK, 0, 0, 1, polarity=-1)),
    ("pick the light key next to the light ball", R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 1, 0)),
    ("pick the light key next to the heavy key", R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 0, 1)),
    ("grab the light key next to the light ball", R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 1, 0)),
    ("grab the light key next to the heavy key", R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 0, 1)),
    (
        "pick the light ball and then put one heavy key",
        R2BranchSpec(R2ClauseSpec(VERB_PICK, 1, 0, 1), R2ClauseSpec(VERB_PUT, 0, 1, 1), R1W.SEQ_FWD),
    ),
    (
        "pick the light key and then put two light balls",
        R2BranchSpec(R2ClauseSpec(VERB_PICK, 0, 0, 1), R2ClauseSpec(VERB_PUT, 1, 0, 2), R1W.SEQ_FWD),
    ),
    (
        "put one heavy key after you pick the light ball",
        R2BranchSpec(R2ClauseSpec(VERB_PUT, 0, 1, 1), R2ClauseSpec(VERB_PICK, 1, 0, 1), R1W.SEQ_REV),
    ),
    (
        "put two light keys after you grab the light ball",
        R2BranchSpec(R2ClauseSpec(VERB_PUT, 0, 0, 2), R2ClauseSpec(VERB_PICK, 1, 0, 1), R1W.SEQ_REV),
    ),
    # Intentionally unsupported cross-clause pronoun re-entrancy (counts as projection miss in end-to-end /24!)
    (
        "pick the light key and drop it in the box",
        R2BranchSpec(R2ClauseSpec(VERB_PICK, 0, 0, 1), R2ClauseSpec(VERB_PUT, 0, 0, 1), R1W.SEQ_FWD),
    ),
)


def _rooms_for_tree(tree: R2TreeNode, gen: np.random.Generator) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Generate a solvable room object-role list + adjacency pairs for any `R2TreeNode`."""
    clauses = flatten_r2_tree(tree)
    roles: list[int] = []
    adj: list[tuple[int, int]] = []
    # Check if landmark-conditioned pick is present
    has_lm = any(c.landmark_shape >= 0 for c in clauses)
    if has_lm:
        roles = [ROLE_LIGHT_KEY, ROLE_LIGHT_KEY, ROLE_LIGHT_BALL, ROLE_HEAVY_KEY]
        adj = [(0, 2), (1, 3)]
        return tuple(roles), tuple(adj)

    # Ensure enough copies of each requested object across all clauses (sum, not max!) + distractors
    need_lk = sum(c.count for c in clauses if c.shape == 0 and (c.weight == 0 if c.polarity == 1 else c.weight == 1))
    need_hk = sum(c.count for c in clauses if c.shape == 0 and (c.weight == 1 if c.polarity == 1 else c.weight == 0))
    need_lb = sum(c.count for c in clauses if c.shape == 1)
    roles = [ROLE_LIGHT_KEY] * max(1, need_lk) + [ROLE_HEAVY_KEY] * max(1, need_hk) + [ROLE_LIGHT_BALL] * max(1, need_lb) + [ROLE_FIXED_KEY]
    # Shuffle object order
    perm = gen.permutation(len(roles))
    return tuple(roles[int(i)] for i in perm), ()


def _project_english_via_readingsense(
    run: K8R2Run,
    reader: UDR.FrozenUDReadingSense,
    text: str,
) -> NPS.NumericParseSlate:
    """Project real English via frozen `ReadingSense v1` -> `k8_numeric_parseslate` using R2's shared IDs."""
    slate = reader.parse_one(text)
    lt = NPS.LemmaTable()
    # Pre-seed LemmaTable with R2's exact shared lexicon IDs!
    lt._str_to_id.update(run.english_to_id)
    lt._id_to_str.update({v: k for k, v in run.english_to_id.items()})
    lt.v_known = max(run.english_to_id.values())
    nps, _ = NPS.project_parseslate_to_numeric(slate, lt)
    # Default missing numeral on singular noun mentions (`pick the light key`) to LEX_1
    if nps.projection_status in (NPS.STATUS_OK, NPS.STATUS_OK_AMBIGUOUS):
        m = nps.mentions.copy()
        for row in m[0]:
            if int(row[0]) != 0 and int(row[3]) == 0:
                row[3] = int(run.lexicon[R1W.LEX_1])
        nps = NPS.NumericParseSlate(
            m, nps.frames, nps.discourse_edges, nps.root_node_id, nps.alt_valid, nps.tag_margin, nps.projection_status
        )
    return nps


def _check_complete_grounded_coverage(run: K8R2Run, nps: NPS.NumericParseSlate, gold_tree: R2TreeNode) -> bool:
    """Check whether `nps` (slot 0) matches the complete grounded reading of `gold_tree`."""
    if nps.projection_status not in (NPS.STATUS_OK, NPS.STATUS_OK_AMBIGUOUS) or nps.alt_valid[0] == 0:
        return False
    gold_clauses = flatten_r2_tree(gold_tree)
    n_f = int(np.count_nonzero(nps.frames[0, :, 0] != 0))
    if n_f != len(gold_clauses):
        return False
    # Decode slot 0 using gold R2 lexicon and check exact clause match
    mentions = {int(r[0]): r for r in nps.mentions[0] if int(r[0]) != 0}
    frames = {int(r[0]): r for r in nps.frames[0] if int(r[0]) != 0}
    edges = {int(r[0]): r for r in nps.discourse_edges[0] if int(r[0]) != 0}

    lex = run.lexicon
    v_map = {int(lex[R1W.LEX_PICK]): VERB_PICK, int(lex[R1W.LEX_PUT]): VERB_PUT}
    s_map = {int(lex[R1W.LEX_KEY]): 0, int(lex[R1W.LEX_BALL]): 1}
    w_map = {int(lex[R1W.LEX_LIGHT]): 0, int(lex[R1W.LEX_HEAVY]): 1}
    n_map = {int(lex[R1W.LEX_1]): 1, int(lex[R1W.LEX_2]): 2, int(lex[R1W.LEX_3]): 3}
    c_map = {int(lex[R1W.LEX_THEN]): R1W.SEQ_FWD, int(lex[R1W.LEX_AFTER]): R1W.SEQ_REV}

    decoded: list[R2ClauseSpec] = []
    stack = [int(nps.root_node_id[0])]
    while stack:
        nid = stack.pop()
        if nid in frames:
            fr = frames[nid]
            pred_id, arg1_m, prep_id, prep_m, pol = int(fr[1]), int(fr[3]), int(fr[4]), int(fr[5]), int(fr[6])
            if pred_id not in v_map or arg1_m not in mentions:
                return False
            mr = mentions[arg1_m]
            h_id, mod_id, num_id = int(mr[1]), int(mr[2]), int(mr[3])
            if h_id not in s_map or mod_id not in w_map or num_id not in n_map:
                return False
            lm_s, lm_w = -1, -1
            if prep_id != 0:
                if prep_id != int(lex[LEX_NEXT_TO]) or prep_m not in mentions:
                    return False
                lmr = mentions[prep_m]
                if int(lmr[1]) not in s_map or int(lmr[2]) not in w_map:
                    return False
                lm_s, lm_w = s_map[int(lmr[1])], w_map[int(lmr[2])]
            decoded.append(R2ClauseSpec(v_map[pred_id], s_map[h_id], w_map[mod_id], n_map[num_id], pol, lm_s, lm_w))
        elif nid in edges:
            er = edges[nid]
            rel_id = int(er[3])
            if rel_id not in c_map:
                return False
            if c_map[rel_id] == R1W.SEQ_FWD:
                stack.append(int(er[2]))
                stack.append(int(er[1]))
            else:
                stack.append(int(er[1]))
                stack.append(int(er[2]))
        else:
            return False
    return decoded == gold_clauses


def build_r2_datasets(
    run: K8R2Run,
    *,
    reader: UDR.FrozenUDReadingSense | None = None,
) -> dict[str, Any]:
    """Build all frozen R2 training (`T2`), evaluation, real-reader, and nonce datasets."""
    gen = r2_rng(run.seed, 2)
    ep_key = 0

    def make_ep(
        stratum: str,
        tree: R2TreeNode,
        roles: tuple[int, ...],
        adj: tuple[tuple[int, int], ...],
        *,
        nps: NPS.NumericParseSlate | None = None,
        objs: tuple[R2ObjectSpec, ...] | None = None,
        eids: tuple[int, ...] | None = None,
        pids: tuple[int, ...] | None = None,
        act_perm: tuple[int, ...] | None = None,
        pair_id: int = -1,
        pair_member: int = -1,
        english_text: str = "",
        projection_covered: bool = True,
        nonce_lemma_id: int = 0,
    ) -> R2EpisodeSpec:
        nonlocal ep_key
        ep_key += 1
        n_o = len(roles)
        o = objs if objs is not None else run.sample_objects(roles, gen)
        e = eids if eids is not None else tuple(int(5_000_010 + x) for x in gen.permutation(32)[:n_o])
        p = pids if pids is not None else tuple(int(4_000_100 + x) for x in gen.permutation(32)[:n_o])
        ap = act_perm if act_perm is not None else tuple(int(x) for x in gen.permutation(n_o + 6))
        slate = nps if nps is not None else run.encode_r2_tree(tree, gen)
        return R2EpisodeSpec(
            ep_key, stratum, tree, o, adj, slate, e, p, ap, pair_id, pair_member, english_text, projection_covered, nonce_lemma_id
        )

    # --- 1. T2 training (36 eps: 12 pick, 12 put [N=3 only on light_key], 6 negation, 6 landmark) ---
    t2: list[R2EpisodeSpec] = []
    base_classes = ((0, 0), (0, 1), (1, 0))  # light_key, heavy_key, light_ball
    for s, w in base_classes:
        for _ in range(4):
            cl = R2ClauseSpec(VERB_PICK, s, w, 1)
            roles, adj = _rooms_for_tree(cl, gen)
            t2.append(make_ep("t2_train", cl, roles, adj))
    # 12 put: (0,0) gets counts 1,2,3,3; (0,1) and (1,0) get counts 1,1,2,2
    put_plan = [(0, 0, 1), (0, 0, 2), (0, 0, 3), (0, 0, 3), (0, 1, 1), (0, 1, 1), (0, 1, 2), (0, 1, 2), (1, 0, 1), (1, 0, 1), (1, 0, 2), (1, 0, 2)]
    for s, w, cnt in put_plan:
        cl = R2ClauseSpec(VERB_PUT, s, w, cnt)
        roles, adj = _rooms_for_tree(cl, gen)
        t2.append(make_ep("t2_train", cl, roles, adj))
    for i in range(6):
        cl = R2ClauseSpec(VERB_PICK, 0, i % 2, 1, polarity=-1)
        roles, adj = _rooms_for_tree(cl, gen)
        t2.append(make_ep("t2_train", cl, roles, adj))
    for i in range(6):
        lm_s, lm_w = (1, 0) if i % 2 == 0 else (0, 1)
        cl = R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, lm_s, lm_w)
        roles, adj = _rooms_for_tree(cl, gen)
        t2.append(make_ep("t2_train", cl, roles, adj))

    # --- 2. r2_object_grounding (24 eps) ---
    r2_obj: list[R2EpisodeSpec] = []
    for i in range(24):
        s, w = base_classes[i % 3]
        cl = R2ClauseSpec(VERB_PICK, s, w, 1)
        roles, adj = _rooms_for_tree(cl, gen)
        r2_obj.append(make_ep("r2_object_grounding", cl, roles, adj))

    # --- 3. r2_deposit_counting (24 eps, including held-out N=3 on heavy_key & light_ball) ---
    r2_cnt: list[R2EpisodeSpec] = []
    for i in range(24):
        s, w = base_classes[i % 3]
        cnt = (i // 3) % 3 + 1
        cl = R2ClauseSpec(VERB_PUT, s, w, cnt)
        roles, adj = _rooms_for_tree(cl, gen)
        r2_cnt.append(make_ep("r2_deposit_counting", cl, roles, adj))

    # --- 4. r2_negation_pairs (12 pairs = 24 eps; pair-shared permutation & room) ---
    r2_neg: list[R2EpisodeSpec] = []
    for pid in range(12):
        w_mod = pid % 2
        cl_pos = R2ClauseSpec(VERB_PICK, 0, w_mod, 1, polarity=1)
        cl_neg = R2ClauseSpec(VERB_PICK, 0, w_mod, 1, polarity=-1)
        roles = (ROLE_LIGHT_KEY, ROLE_HEAVY_KEY, ROLE_LIGHT_BALL, ROLE_FIXED_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        pool = [int(x) for x in (1 + gen.permutation(32))]
        m_pool = [int(x) for x in (1 + gen.permutation(16))]
        fixed_ids = (pool[:1], [], m_pool, [0])
        nps_p = run.encode_r2_tree(cl_pos, gen, fixed_ids=fixed_ids)
        nps_n = run.encode_r2_tree(cl_neg, gen, fixed_ids=fixed_ids)
        r2_neg.append(make_ep("r2_negation_pairs", cl_pos, roles, (), nps=nps_p, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=0))
        r2_neg.append(make_ep("r2_negation_pairs", cl_neg, roles, (), nps=nps_n, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=1))

    # --- 5. r2_spatial_room_pairs (12 pairs = 24 eps; fixed utterance, swap which identical key is adjacent to ball) ---
    r2_sp_room: list[R2EpisodeSpec] = []
    for pid in range(12):
        cl = R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 1, 0)  # light key next to light ball
        roles = (ROLE_LIGHT_KEY, ROLE_LIGHT_KEY, ROLE_LIGHT_BALL, ROLE_HEAVY_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        nps = run.encode_r2_tree(cl, gen)
        r2_sp_room.append(make_ep("r2_spatial_room_pairs", cl, roles, ((0, 2), (1, 3)), nps=nps, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=0))
        r2_sp_room.append(make_ep("r2_spatial_room_pairs", cl, roles, ((1, 2), (0, 3)), nps=nps, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=1))

    # --- 6. r2_spatial_language_pairs (12 pairs = 24 eps; FIXED room, vary landmark light_ball vs heavy_key) ---
    r2_sp_lang: list[R2EpisodeSpec] = []
    for pid in range(12):
        cl_b = R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 1, 0)  # next to light ball
        cl_k = R2ClauseSpec(VERB_PICK, 0, 0, 1, 1, 0, 1)  # next to heavy key
        roles = (ROLE_LIGHT_KEY, ROLE_LIGHT_KEY, ROLE_LIGHT_BALL, ROLE_HEAVY_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        adj = ((0, 2), (1, 3)) if pid % 2 == 0 else ((1, 2), (0, 3))
        pool = [int(x) for x in (1 + gen.permutation(32))]
        m_pool = [int(x) for x in (1 + gen.permutation(16))]
        fixed_ids = (pool[:1], [], m_pool, [0])
        nps_b = run.encode_r2_tree(cl_b, gen, fixed_ids=fixed_ids)
        nps_k = run.encode_r2_tree(cl_k, gen, fixed_ids=fixed_ids)
        r2_sp_lang.append(make_ep("r2_spatial_language_pairs", cl_b, roles, adj, nps=nps_b, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=0))
        r2_sp_lang.append(make_ep("r2_spatial_language_pairs", cl_k, roles, adj, nps=nps_k, objs=objs, eids=eids, pids=pids_a, act_perm=ap, pair_id=pid, pair_member=1))

    # --- 7. r2_chained_commands (16 eps: k=2, 3 mixing then/after) ---
    r2_chain: list[R2EpisodeSpec] = []
    for i in range(16):
        c1 = R2ClauseSpec(VERB_PICK, 1 if i % 2 == 0 else 0, 0, 1)
        c2 = R2ClauseSpec(VERB_PUT, 0 if i % 2 == 0 else 1, 1 if i % 2 == 0 else 0, 1 if i % 3 == 0 else 2)
        d0 = R1W.SEQ_FWD if i % 2 == 0 else R1W.SEQ_REV
        if i < 10:
            tree: R2TreeNode = R2BranchSpec(c1, c2, d0)
        else:
            c3 = R2ClauseSpec(VERB_PICK, 0, 1, 1)
            tree = R2BranchSpec(R2BranchSpec(c1, c2, d0), c3, 1 - d0)
        roles, adj = _rooms_for_tree(tree, gen)
        r2_chain.append(make_ep("r2_chained_commands", tree, roles, adj))

    # --- 8. r2_real_reader_english (24 frozen English items via ReadingSense v1) ---
    r2_eng: list[R2EpisodeSpec] = []
    if reader is not None:
        for text, gold_tree in FROZEN_ENGLISH_SUITE:
            nps = _project_english_via_readingsense(run, reader, text)
            covered = _check_complete_grounded_coverage(run, nps, gold_tree)
            roles, adj = _rooms_for_tree(gold_tree, gen)
            r2_eng.append(
                make_ep(
                    "r2_real_reader_english",
                    gold_tree,
                    roles,
                    adj,
                    nps=nps,
                    english_text=text,
                    projection_covered=covered,
                )
            )

    # --- 9. r2_nonce_trials (12 controlled trials, 1 unseen lemma >= 901, 2 teach + 1 test) ---
    r2_nonce: list[dict[str, Any]] = []
    nonce_slots = (
        (R1W.LEX_KEY, 901, "noun_key"),
        (R1W.LEX_BALL, 902, "noun_ball"),
        (R1W.LEX_LIGHT, 903, "mod_light"),
        (R1W.LEX_HEAVY, 904, "mod_heavy"),
        (R1W.LEX_PICK, 905, "verb_pick"),
        (R1W.LEX_PUT, 906, "verb_put"),
    )
    for tid in range(12):
        slot, nid, kind_tag = nonce_slots[tid % len(nonce_slots)]
        ov = {slot: nid}
        # 2 teaching episodes + 1 held-out test episode using the unseen nonce lemma
        if slot in (R1W.LEX_KEY, R1W.LEX_BALL):
            sh = 0 if slot == R1W.LEX_KEY else 1
            teach_trees = [R2ClauseSpec(VERB_PICK, sh, 0, 1), R2ClauseSpec(VERB_PUT, sh, 0, 1)]
            test_tree = R2ClauseSpec(VERB_PUT, sh, 0, 2)
        elif slot in (R1W.LEX_LIGHT, R1W.LEX_HEAVY):
            wt = 0 if slot == R1W.LEX_LIGHT else 1
            teach_trees = [R2ClauseSpec(VERB_PICK, 0, wt, 1), R2ClauseSpec(VERB_PUT, 0, wt, 1)]
            test_tree = R2ClauseSpec(VERB_PUT, 0, wt, 2)
        else:
            vb = VERB_PICK if slot == R1W.LEX_PICK else VERB_PUT
            teach_trees = [R2ClauseSpec(vb, 0, 0, 1), R2ClauseSpec(vb, 1, 0, 1)]
            test_tree = R2ClauseSpec(vb, 0, 1, 1)

        teach_eps = []
        for tt in teach_trees:
            roles, adj = _rooms_for_tree(tt, gen)
            nps = run.encode_r2_tree(tt, gen, override_lex=ov)
            teach_eps.append(make_ep("r2_nonce_teach", tt, roles, adj, nps=nps, nonce_lemma_id=nid))
        roles, adj = _rooms_for_tree(test_tree, gen)
        nps_t = run.encode_r2_tree(test_tree, gen, override_lex=ov)
        test_ep = make_ep("r2_nonce_test", test_tree, roles, adj, nps=nps_t, nonce_lemma_id=nid)
        r2_nonce.append({"trial_id": tid, "kind": kind_tag, "nonce_id": nid, "teach": teach_eps, "test": test_ep})

    return {
        "e1_e4_cal": build_e1_e4_calibration_traces(run),
        "t2_train": t2,
        "r2_object_grounding": r2_obj,
        "r2_deposit_counting": r2_cnt,
        "r2_negation_pairs": r2_neg,
        "r2_spatial_room_pairs": r2_sp_room,
        "r2_spatial_language_pairs": r2_sp_lang,
        "r2_chained_commands": r2_chain,
        "r2_real_reader_english": r2_eng,
        "r2_nonce_trials": r2_nonce,
    }
