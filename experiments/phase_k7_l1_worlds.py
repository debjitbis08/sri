"""Phase K.7 Milestone 1 — World L1 (actions, counts, sequential structure),
Stage 0 oracle executor, and Stage 1 shortcut-checking baselines.

All observations strictly follow the numeric perimeter format (PerceptionObs)
with zero semantic string literals inside observations. During T1 scaffolding,
ctrl_goal is passed only to the embodied controller and never exposed to the
language learner.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from experiments import phase_k3_worlds as G
from experiments.phase_k5_worlds import D, PerceptionObs

GATE_SEED = 832
DEVELOPMENT_SEEDS = (833, 834, 835, 836)
SMOKE_SEED = 837

L_MAX = 8
MAX_STEPS = 32
ROOM_SIZE = 11

# Canonical L1 action indices (internal to simulator/evaluator only; agent sees opaque permuted IDs)
L1_FWD, L1_BWD, L1_TL, L1_TR, L1_NOOP, L1_DONE = range(6)

# Run-scoped shared lexicon slot indices (16 total; 0..7 active in L1, 8..15 reserved for L2/L3)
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

# Direction vectors for ori in {0: N, 1: E, 2: S, 3: W}
ORI_DX = (0, 1, 0, -1)
ORI_DY = (-1, 0, 1, 0)


def rng(seed: int, *stream) -> np.random.Generator:
    return np.random.default_rng([seed, 7, *stream])


@dataclass
class K7L1Obs(PerceptionObs):
    """Exact numeric observation perimeter for Phase K.7 World L1."""

    tokens: np.ndarray = None
    goal_visible: int = 0


@dataclass(frozen=True)
class LearnerEpisodeFeedback:
    """Exact arrays visible to the language learner after an episode (never includes ctrl_goal)."""

    tokens: np.ndarray  # int64[L_MAX]
    realized_event_trace: np.ndarray  # int64[T, 2]: (opaque_action_id, succeeded_flag)
    solved: int  # 0 or 1


@dataclass(frozen=True)
class L1Schema:
    """Opaque permuted action and attribute codes for World L1."""

    act_ids: tuple[int, ...]  # canonical index -> opaque action ID
    id_to_canon: dict[int, int]  # opaque action ID -> canonical index
    focal_id: int
    k_exec: int
    exec_codes: tuple[int, int]  # (0=no_exec/bump/noop, 1=succeeded)
    k_local: int
    local_codes: tuple[int, ...]  # 16 codes for 4-bit wall-adjacency


class K7Run:
    """Seed-scoped shared lexicon and World L1 schema."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        # Substream 0: run-scoped shared opaque lexicon (16 tokens from 101..116, 0=pad)
        lex_rng = rng(self.seed, 0)
        self.lexicon = (101 + lex_rng.permutation(16)).astype(np.int64)
        self.tok_to_lex = {int(tok): i for i, tok in enumerate(self.lexicon)}

        # Substream 1: L1 opaque action and attribute schema (offset 4_000_000)
        sc_rng = rng(self.seed, 1)
        base = 4_000_000
        act_perm = sc_rng.permutation(6)
        act_ids = tuple(int(base + 10 + x) for x in act_perm)
        id_to_canon = {aid: c for c, aid in enumerate(act_ids)}
        attr_perm = sc_rng.permutation(32)
        self.l1_schema = L1Schema(
            act_ids=act_ids,
            id_to_canon=id_to_canon,
            focal_id=int(base + 1),
            k_exec=int(base + 100 + attr_perm[0]),
            exec_codes=(int(base + 200 + attr_perm[1]), int(base + 200 + attr_perm[2])),
            k_local=int(base + 100 + attr_perm[3]),
            local_codes=tuple(int(base + 300 + i) for i in sc_rng.permutation(16)),
        )

    def encode_clauses_to_tokens(self, clauses: tuple[tuple[int, int], ...]) -> np.ndarray:
        """Encode 1 or 2 canonical (action, count) clauses into padded int64[L_MAX] opaque tokens."""
        out = np.zeros(L_MAX, dtype=np.int64)
        if len(clauses) == 1:
            a0, n0 = clauses[0]
            out[0] = self.lexicon[ACTION_TO_LEX[a0]]
            out[1] = self.lexicon[COUNT_TO_LEX[n0]]
        elif len(clauses) == 2:
            a0, n0 = clauses[0]
            a1, n1 = clauses[1]
            out[0] = self.lexicon[ACTION_TO_LEX[a0]]
            out[1] = self.lexicon[COUNT_TO_LEX[n0]]
            out[2] = self.lexicon[LEX_THEN]
            out[3] = self.lexicon[ACTION_TO_LEX[a1]]
            out[4] = self.lexicon[COUNT_TO_LEX[n1]]
        else:
            raise ValueError(f"Unsupported clause count: {len(clauses)}")
        return out

    def clauses_to_ctrl_goal(self, clauses: tuple[tuple[int, int], ...]) -> np.ndarray:
        """Encode canonical clauses into controller-only int64[2, 2] opaque (action_id, count)."""
        goal = np.array([[-1, 0], [-1, 0]], dtype=np.int64)
        for idx, (act_c, cnt) in enumerate(clauses):
            goal[idx, 0] = self.l1_schema.act_ids[act_c]
            goal[idx, 1] = int(cnt)
        return goal


class WorldL1:
    """Locally aliased 11x11 kinematic room with ordered-event scoring and opaque token instructions."""

    def __init__(
        self,
        run: K7Run,
        clauses: tuple[tuple[int, int], ...],
        episode_key: int,
        *,
        goal_visible: int = 0,
        max_steps: int = MAX_STEPS,
    ):
        self.run = run
        self.sc = run.l1_schema
        self.clauses = tuple((int(a), int(n)) for a, n in clauses)
        self.episode_key = int(episode_key)
        self.goal_visible = int(goal_visible)
        self.max_steps = int(max_steps)

        self.tokens = run.encode_clauses_to_tokens(self.clauses)
        self._ctrl_goal = run.clauses_to_ctrl_goal(self.clauses)
        self.target_events: list[int] = []
        for a, n in self.clauses:
            self.target_events.extend([a] * n)

        # Substream 2: deterministic hidden start pose (x0, y0) in [4..6]^2, ori0 in {0..3}
        gen = rng(run.seed, 2, self.episode_key)
        self.x = int(gen.integers(4, 7))
        self.y = int(gen.integers(4, 7))
        self.ori = int(gen.integers(0, 4))

        self.steps = 0
        self.last_succeeded = 0
        self.done = False
        self.solved = False
        self.timed_out = False
        self.emitted_done = False
        self.qualifying_events: list[int] = []
        self._trace_rows: list[tuple[int, int]] = []

    def controller_goal(self) -> np.ndarray:
        """Return ctrl_goal ONLY when goal_visible == 1; zeroed otherwise."""
        if self.goal_visible:
            return self._ctrl_goal.copy()
        return np.array([[-1, 0], [-1, 0]], dtype=np.int64)

    def _is_wall(self, x: int, y: int) -> bool:
        return x <= 0 or x >= ROOM_SIZE - 1 or y <= 0 or y >= ROOM_SIZE - 1

    def _local_wall_bits(self) -> int:
        bits = 0
        # Relative directions: 0=front, 1=right, 2=back, 3=left
        for bit_idx, rel in enumerate((0, 1, 2, 3)):
            d = (self.ori + rel) % 4
            if self._is_wall(self.x + ORI_DX[d], self.y + ORI_DY[d]):
                bits |= 1 << bit_idx
        return bits

    def obs(self) -> K7L1Obs:
        sc = self.sc
        acts = np.zeros((6, 3), dtype=np.int64)
        for c, aid in enumerate(sc.act_ids):
            acts[c, 0] = aid
            acts[c, 1] = 0
            acts[c, 2] = 1 if c == L1_DONE else 0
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
        return K7L1Obs(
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
            tokens=self.tokens.copy(),
            goal_visible=self.goal_visible,
        )

    def step(self, opaque_action_id: int) -> K7L1Obs:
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
        elif canon == L1_BWD:
            nx, ny = self.x - ORI_DX[self.ori], self.y - ORI_DY[self.ori]
            if not self._is_wall(nx, ny):
                self.x, self.y = nx, ny
                succeeded = 1
        elif canon == L1_TL:
            self.ori = (self.ori - 1) % 4
            succeeded = 1
        elif canon == L1_TR:
            self.ori = (self.ori + 1) % 4
            succeeded = 1
        elif canon == L1_NOOP:
            succeeded = 0

        self.last_succeeded = succeeded
        if succeeded:
            self.qualifying_events.append(canon)
        self._trace_rows.append((int(opaque_action_id), int(succeeded)))

        if self.steps >= self.max_steps:
            self.done = True
            self.timed_out = True
            self.solved = False
        return self.obs()

    def learner_feedback(self) -> LearnerEpisodeFeedback:
        """Exact post-episode feedback visible to the language learner (never exposes ctrl_goal)."""
        trace = (
            np.array(self._trace_rows, dtype=np.int64)
            if self._trace_rows
            else np.zeros((0, 2), dtype=np.int64)
        )
        return LearnerEpisodeFeedback(
            tokens=self.tokens.copy(),
            realized_event_trace=trace,
            solved=int(self.solved),
        )


# ---------------------------------------------------------------------------
# Frozen L1 curriculum & evaluation strata
# ---------------------------------------------------------------------------

T1_ONE_CLAUSE: tuple[tuple[tuple[int, int], ...], ...] = (
    ((L1_FWD, 1),),
    ((L1_FWD, 2),),
    ((L1_FWD, 3),),
    ((L1_BWD, 1),),
    ((L1_BWD, 2),),
    ((L1_TL, 1),),
    ((L1_TL, 2),),
    ((L1_TR, 1),),
    ((L1_TR, 2),),
)

# Strictly excludes: numeral 3, BWD in either slot, TL in clause 2, TR in clause 1.
T1_TWO_CLAUSE: tuple[tuple[tuple[int, int], ...], ...] = (
    ((L1_FWD, 1), (L1_TR, 1)),
    ((L1_FWD, 2), (L1_TR, 2)),
    ((L1_TL, 1), (L1_FWD, 1)),
    ((L1_TL, 2), (L1_FWD, 2)),
    ((L1_TL, 1), (L1_TR, 1)),
    ((L1_TL, 2), (L1_TR, 2)),
    ((L1_FWD, 1), (L1_FWD, 2)),
    ((L1_FWD, 2), (L1_FWD, 1)),
    ((L1_TL, 1), (L1_FWD, 2)),
)

EVAL_GROUNDING: tuple[tuple[tuple[int, int], ...], ...] = (
    ((L1_FWD, 1),),
    ((L1_FWD, 3),),
    ((L1_BWD, 2),),
    ((L1_TL, 1),),
    ((L1_TL, 2),),
    ((L1_TR, 1),),
    ((L1_FWD, 1), (L1_TR, 1)),
    ((L1_FWD, 2), (L1_TR, 2)),
    ((L1_TL, 1), (L1_FWD, 1)),
    ((L1_TL, 2), (L1_FWD, 2)),
    ((L1_TL, 1), (L1_TR, 1)),
    ((L1_FWD, 2), (L1_FWD, 1)),
)

# 8 minimal-contrast pairs (4 sequence-order + 4 count-attachment), identical initial obs, disjoint traces
EVAL_MINIMAL_PAIRS: tuple[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]], ...] = (
    # Sequence-order pairs
    (((L1_FWD, 1), (L1_TR, 2)), ((L1_TR, 2), (L1_FWD, 1))),
    (((L1_TL, 1), (L1_TR, 2)), ((L1_TR, 2), (L1_TL, 1))),
    (((L1_TL, 2), (L1_FWD, 1)), ((L1_FWD, 1), (L1_TL, 2))),
    (((L1_FWD, 2), (L1_TR, 1)), ((L1_TR, 1), (L1_FWD, 2))),
    # Count-attachment pairs (exact same 5-token multiset, distinct verbs -> disjoint event traces)
    (((L1_FWD, 2), (L1_TR, 1)), ((L1_FWD, 1), (L1_TR, 2))),
    (((L1_TL, 2), (L1_FWD, 1)), ((L1_TL, 1), (L1_FWD, 2))),
    (((L1_TL, 2), (L1_TR, 1)), ((L1_TL, 1), (L1_TR, 2))),
    (((L1_FWD, 2), (L1_BWD, 1)), ((L1_FWD, 1), (L1_BWD, 2))),
)

EVAL_HELDOUT_VERB_COUNT: tuple[tuple[tuple[int, int], ...], ...] = (
    ((L1_BWD, 3),),
    ((L1_BWD, 3),),
    ((L1_TL, 3),),
    ((L1_TL, 3),),
    ((L1_TR, 3),),
    ((L1_TR, 3),),
)

EVAL_CROSS_CONTEXT: tuple[tuple[tuple[int, int], ...], ...] = (
    ((L1_FWD, 1), (L1_TL, 2)),
    ((L1_FWD, 2), (L1_TL, 1)),
    ((L1_TR, 2), (L1_FWD, 1)),
    ((L1_TR, 1), (L1_FWD, 2)),
    ((L1_BWD, 1), (L1_FWD, 2)),
    ((L1_BWD, 2), (L1_TR, 1)),
    ((L1_FWD, 2), (L1_BWD, 1)),
    ((L1_TL, 1), (L1_BWD, 2)),
)


def build_t1_episodes(run: K7Run) -> list[WorldL1]:
    """Build the frozen 36-episode T1 joint-attention training set (goal_visible = 1)."""
    episodes: list[WorldL1] = []
    ep_key = 0
    for clauses in T1_ONE_CLAUSE + T1_TWO_CLAUSE:
        for _ in range(2):
            episodes.append(WorldL1(run, clauses, episode_key=ep_key, goal_visible=1))
            ep_key += 1
    return episodes


# ---------------------------------------------------------------------------
# Stage 0: Frozen Embodied Executor (with K.6-style clause-local additive counter)
# ---------------------------------------------------------------------------

def execute_opaque_clauses(world: WorldL1, clause_goal: np.ndarray) -> LearnerEpisodeFeedback:
    """Execute a 1- or 2-clause opaque goal spec int64[2, 2] using a clause-local additive counter.

    Reads only obs.acts (to locate terminal done) and obs.disc (to detect succeeded steps).
    """
    obs = world.obs()
    done_idx = int(np.flatnonzero(obs.acts[:, 2] == 1)[0])
    done_act = int(obs.acts[done_idx, 0])
    k_exec = int(obs.disc[0, 1])
    no_exec_code = int(obs.disc[0, 2])  # t=0 always emits exec_codes[0]

    active_clauses = [
        (int(clause_goal[i, 0]), int(clause_goal[i, 1]))
        for i in range(clause_goal.shape[0])
        if int(clause_goal[i, 0]) >= 0 and int(clause_goal[i, 1]) > 0
    ]
    if not active_clauses:
        world.step(done_act)
        return world.learner_feedback()

    for act_id, target_n in active_clauses:
        count = 0.0  # K.6-style clause-local additive counter, reset to 0 per clause
        while count + 0.45 < float(target_n) and not world.done:
            obs = world.step(act_id)
            exec_row = obs.disc[obs.disc[:, 1] == k_exec]
            succeeded = int(exec_row[0, 2] != no_exec_code) if len(exec_row) else 0
            count += float(succeeded)
            if not succeeded:
                # Wall bump: cannot complete this clause in this direction; stop to avoid spinning
                break
    if not world.done:
        world.step(done_act)
    return world.learner_feedback()


def run_oracle_episode(world: WorldL1) -> LearnerEpisodeFeedback:
    """Stage 0 oracle executor: uses evaluator-generated ctrl_goal directly."""
    return execute_opaque_clauses(world, world._ctrl_goal)


# ---------------------------------------------------------------------------
# Trace compression helper for Stage 1 baselines (uses ONLY learner_feedback)
# ---------------------------------------------------------------------------

def trace_to_clause_goal(feedback: LearnerEpisodeFeedback) -> np.ndarray:
    """Extract realized run-length encoded (opaque_action_id, count) clauses from trace."""
    runs: list[tuple[int, int]] = []
    for act_id, succ in feedback.realized_event_trace:
        if int(succ) != 1:
            continue
        a = int(act_id)
        if runs and runs[-1][0] == a:
            runs[-1] = (a, runs[-1][1] + 1)
        else:
            runs.append((a, 1))
    goal = np.array([[-1, 0], [-1, 0]], dtype=np.int64)
    for idx, (a, c) in enumerate(runs[:2]):
        goal[idx, 0] = a
        goal[idx, 1] = c
    return goal


# ---------------------------------------------------------------------------
# Stage 1 Shortcut-Checking Baselines (trained strictly on T1 LearnerEpisodeFeedback)
# ---------------------------------------------------------------------------

class BagOfWordsBaseline:
    """Deterministic multiset baseline: maps unordered token counts to realized clause goal."""

    name = "bag_of_words_l1"

    def __init__(self):
        self.table: dict[tuple[tuple[int, int], ...], np.ndarray] = {}

    @staticmethod
    def _key(tokens: np.ndarray) -> tuple[tuple[int, int], ...]:
        nonpad = [int(t) for t in tokens if int(t) != 0]
        return tuple(sorted(Counter(nonpad).items()))

    def fit(self, feedbacks: list[LearnerEpisodeFeedback]) -> None:
        votes: dict[tuple[tuple[int, int], ...], Counter] = defaultdict(Counter)
        for fb in feedbacks:
            if not fb.solved:
                continue
            g = trace_to_clause_goal(fb)
            votes[self._key(fb.tokens)][tuple(map(int, g.ravel()))] += 1
        self.table = {}
        for k, cnt in votes.items():
            best = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            self.table[k] = np.array(best, dtype=np.int64).reshape(2, 2)

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        k = self._key(tokens)
        if k in self.table:
            return self.table[k].copy()
        return np.array([[-1, 0], [-1, 0]], dtype=np.int64)


class PhraseMemorizerBaseline:
    """Exact token-tuple lookup baseline."""

    name = "phrase_memorizer_l1"

    def __init__(self):
        self.table: dict[tuple[int, ...], np.ndarray] = {}

    def fit(self, feedbacks: list[LearnerEpisodeFeedback]) -> None:
        for fb in feedbacks:
            if not fb.solved:
                continue
            k = tuple(int(t) for t in fb.tokens)
            if k not in self.table:
                self.table[k] = trace_to_clause_goal(fb)

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        k = tuple(int(t) for t in tokens)
        if k in self.table:
            return self.table[k].copy()
        return np.array([[-1, 0], [-1, 0]], dtype=np.int64)


def _infer_connective_token(feedbacks: list[LearnerEpisodeFeedback]) -> int:
    """Identify the most frequent separator token in length-5 utterances (no hardcoded token ID)."""
    mid_counts: Counter = Counter()
    for fb in feedbacks:
        nonpad = [int(t) for t in fb.tokens if int(t) != 0]
        if len(nonpad) == 5:
            mid_counts[nonpad[2]] += 1
    return mid_counts.most_common(1)[0][0] if mid_counts else -1


class OrderedTemplateJointBaseline:
    """Strong ordered template baseline predicting each clause (V_k, N_k) jointly per (len, conn_pos, slot)."""

    name = "ordered_template_joint_l1"

    def __init__(self):
        self.conn_tok = -1
        self.slot_table: dict[tuple[int, int, int, tuple[int, int]], tuple[int, int]] = {}

    def _template_sig(self, tokens: np.ndarray) -> tuple[int, int, list[int]]:
        nonpad = [int(t) for t in tokens if int(t) != 0]
        seq_len = len(nonpad)
        conn_pos = nonpad.index(self.conn_tok) if self.conn_tok in nonpad else -1
        return seq_len, conn_pos, nonpad

    def fit(self, feedbacks: list[LearnerEpisodeFeedback]) -> None:
        self.conn_tok = _infer_connective_token(feedbacks)
        votes: dict[tuple[int, int, int, tuple[int, int]], Counter] = defaultdict(Counter)
        for fb in feedbacks:
            if not fb.solved:
                continue
            seq_len, conn_pos, nonpad = self._template_sig(fb.tokens)
            g = trace_to_clause_goal(fb)
            if seq_len == 2 and conn_pos == -1:
                votes[(seq_len, conn_pos, 0, (nonpad[0], nonpad[1]))][(int(g[0, 0]), int(g[0, 1]))] += 1
            elif seq_len == 5 and conn_pos == 2:
                votes[(seq_len, conn_pos, 0, (nonpad[0], nonpad[1]))][(int(g[0, 0]), int(g[0, 1]))] += 1
                votes[(seq_len, conn_pos, 1, (nonpad[3], nonpad[4]))][(int(g[1, 0]), int(g[1, 1]))] += 1
        self.slot_table = {
            k: sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            for k, cnt in votes.items()
        }

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        seq_len, conn_pos, nonpad = self._template_sig(tokens)
        goal = np.array([[-1, 0], [-1, 0]], dtype=np.int64)
        if seq_len == 2 and conn_pos == -1:
            k0 = (seq_len, conn_pos, 0, (nonpad[0], nonpad[1]))
            if k0 in self.slot_table:
                goal[0, 0], goal[0, 1] = self.slot_table[k0]
        elif seq_len == 5 and conn_pos == 2:
            k0 = (seq_len, conn_pos, 0, (nonpad[0], nonpad[1]))
            k1 = (seq_len, conn_pos, 1, (nonpad[3], nonpad[4]))
            if k0 in self.slot_table:
                goal[0, 0], goal[0, 1] = self.slot_table[k0]
            if k1 in self.slot_table:
                goal[1, 0], goal[1, 1] = self.slot_table[k1]
        return goal


class OrderedTemplateFactoredBaseline:
    """Stronger ordered template baseline: independent per-(len, conn_pos, offset) verb and count heads."""

    name = "ordered_template_factored_l1"

    def __init__(self):
        self.conn_tok = -1
        self.verb_table: dict[tuple[int, int, int, int], int] = {}
        self.count_table: dict[tuple[int, int, int, int], int] = {}

    def _template_sig(self, tokens: np.ndarray) -> tuple[int, int, list[int]]:
        nonpad = [int(t) for t in tokens if int(t) != 0]
        seq_len = len(nonpad)
        conn_pos = nonpad.index(self.conn_tok) if self.conn_tok in nonpad else -1
        return seq_len, conn_pos, nonpad

    def fit(self, feedbacks: list[LearnerEpisodeFeedback]) -> None:
        self.conn_tok = _infer_connective_token(feedbacks)
        v_votes: dict[tuple[int, int, int, int], Counter] = defaultdict(Counter)
        n_votes: dict[tuple[int, int, int, int], Counter] = defaultdict(Counter)
        for fb in feedbacks:
            if not fb.solved:
                continue
            seq_len, conn_pos, nonpad = self._template_sig(fb.tokens)
            g = trace_to_clause_goal(fb)
            if seq_len == 2 and conn_pos == -1:
                v_votes[(seq_len, conn_pos, 0, nonpad[0])][int(g[0, 0])] += 1
                n_votes[(seq_len, conn_pos, 1, nonpad[1])][int(g[0, 1])] += 1
            elif seq_len == 5 and conn_pos == 2:
                v_votes[(seq_len, conn_pos, -2, nonpad[0])][int(g[0, 0])] += 1
                n_votes[(seq_len, conn_pos, -1, nonpad[1])][int(g[0, 1])] += 1
                v_votes[(seq_len, conn_pos, +1, nonpad[3])][int(g[1, 0])] += 1
                n_votes[(seq_len, conn_pos, +2, nonpad[4])][int(g[1, 1])] += 1
        self.verb_table = {
            k: sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            for k, cnt in v_votes.items()
        }
        self.count_table = {
            k: sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            for k, cnt in n_votes.items()
        }

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        seq_len, conn_pos, nonpad = self._template_sig(tokens)
        goal = np.array([[-1, 0], [-1, 0]], dtype=np.int64)
        if seq_len == 2 and conn_pos == -1:
            v0 = self.verb_table.get((seq_len, conn_pos, 0, nonpad[0]), -1)
            n0 = self.count_table.get((seq_len, conn_pos, 1, nonpad[1]), 0)
            goal[0, 0], goal[0, 1] = v0, n0
        elif seq_len == 5 and conn_pos == 2:
            v0 = self.verb_table.get((seq_len, conn_pos, -2, nonpad[0]), -1)
            n0 = self.count_table.get((seq_len, conn_pos, -1, nonpad[1]), 0)
            v1 = self.verb_table.get((seq_len, conn_pos, +1, nonpad[3]), -1)
            n1 = self.count_table.get((seq_len, conn_pos, +2, nonpad[4]), 0)
            goal[0, 0], goal[0, 1] = v0, n0
            goal[1, 0], goal[1, 1] = v1, n1
        return goal


# ---------------------------------------------------------------------------
# Evaluation harness (Stage 0 Oracle + Stage 1 Baselines)
# ---------------------------------------------------------------------------

def _eval_predictor(run: K7Run, predict_fn, *, oracle: bool = False) -> dict:
    def run_stratum(clause_list, base_key: int) -> dict:
        solved = 0
        timeouts = 0
        for idx, clauses in enumerate(clause_list):
            w = WorldL1(run, clauses, episode_key=base_key + idx, goal_visible=0)
            if oracle:
                run_oracle_episode(w)
            else:
                pred = predict_fn(w.obs().tokens)
                execute_opaque_clauses(w, pred)
            solved += int(w.solved)
            timeouts += int(w.timed_out)
        n = len(clause_list)
        return {
            "n": n,
            "solved": solved,
            "solve_rate": round(solved / n, 6) if n else 0.0,
            "timeouts": timeouts,
        }

    # Minimal pairs: identical initial episode_key for both members of each pair
    pair_both = 0
    pair_members_solved = 0
    seq_both = 0
    cnt_both = 0
    for pidx, (cl_a, cl_b) in enumerate(EVAL_MINIMAL_PAIRS):
        ekey = 2000 + pidx
        wa = WorldL1(run, cl_a, episode_key=ekey, goal_visible=0)
        wb = WorldL1(run, cl_b, episode_key=ekey, goal_visible=0)
        if oracle:
            run_oracle_episode(wa)
            run_oracle_episode(wb)
        else:
            execute_opaque_clauses(wa, predict_fn(wa.obs().tokens))
            execute_opaque_clauses(wb, predict_fn(wb.obs().tokens))
        pair_members_solved += int(wa.solved) + int(wb.solved)
        both = int(wa.solved and wb.solved)
        pair_both += both
        if pidx < 4:
            seq_both += both
        else:
            cnt_both += both

    n_pairs = len(EVAL_MINIMAL_PAIRS)
    return {
        "grounding": run_stratum(EVAL_GROUNDING, base_key=1000),
        "minimal_pairs": {
            "n_pairs": n_pairs,
            "both_correct": pair_both,
            "both_correct_rate": round(pair_both / n_pairs, 6),
            "single_member_solved": pair_members_solved,
            "single_member_total": 2 * n_pairs,
            "single_member_rate": round(pair_members_solved / (2 * n_pairs), 6),
            "seq_order_both_correct": seq_both,
            "count_attach_both_correct": cnt_both,
            "stochastic_uniform_chance": {"single_member": 0.5, "both_correct": 0.25},
        },
        "heldout_verb_count": run_stratum(EVAL_HELDOUT_VERB_COUNT, base_key=3000),
        "cross_context_holdout": run_stratum(EVAL_CROSS_CONTEXT, base_key=4000),
    }


def run_stage0_and_stage1(seed: int = GATE_SEED) -> dict:
    run = K7Run(seed)
    # Collect T1 trajectories using the Stage 0 frozen controller (ctrl_goal hidden from learner)
    t1_worlds = build_t1_episodes(run)
    t1_feedbacks: list[LearnerEpisodeFeedback] = []
    t1_solved = 0
    for w in t1_worlds:
        fb = execute_opaque_clauses(w, w.controller_goal())
        t1_feedbacks.append(fb)
        t1_solved += int(fb.solved)

    results = {
        "seed": int(seed),
        "t1_episodes": len(t1_worlds),
        "t1_controller_solved": t1_solved,
        "stage0_oracle": _eval_predictor(run, None, oracle=True),
        "stage1_baselines": {},
    }
    for cls in (
        BagOfWordsBaseline,
        PhraseMemorizerBaseline,
        OrderedTemplateJointBaseline,
        OrderedTemplateFactoredBaseline,
    ):
        model = cls()
        model.fit(t1_feedbacks)
        results["stage1_baselines"][model.name] = _eval_predictor(run, model.predict, oracle=False)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=GATE_SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/phase_k7/l1-baseline-832.json"))
    args = parser.parse_args()
    report = run_stage0_and_stage1(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
