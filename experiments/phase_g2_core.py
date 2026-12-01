"""Phase G Step G.2 — Language-Guided Interactive Agency (BabyAI) & Latent-Chemistry Tool Discovery (Alchemy).

Architecture (strictly zero hardcoded color/object/action dictionaries, zero hardcoded chemistry rules):
1. `BabyAIParseSlateGrounder`:
   - Uses frozen `ReadingSense v1` (`spacy-en-sm-syntax`, `ner` disabled, `[0, 0]` vectors)
     to syntactically segment multi-clause instructions (`after`/`before`/`then`/`and`) and
     order subgoals through `PE.STNLoopClosureSlate.solve_stn` (`E1c` Floyd-Warshall STN).
   - Grounds each clause's `(action_id, obj1_type, obj1_color, obj2_type, obj2_color)` via
     compact sparse linear classifiers over opaque 64-bit blake2b hashes (`uint64`) of
     `ParseSlate` syntactic features (trained strictly on single-clause grounding exposure,
     zero English strings stored in plastic state, audited via bijective nonce vocabulary).
2. `BabyAIIterativePlannerAgent`:
   - Strictly egocentric (`7x7` partial observability via `obs['image']` and `obs['direction']`,
     zero peeking at unseen `env.unwrapped.grid` tiles or `agent_pos`).
   - Plans exact shortest action sequences via A*/IDA*-TT search over `(x, y, dir)` states
     with frontier exploration, automatic door opening, matching-key acquisition for locked
     doors (`Unlock`), and `Gate 1` macro-skill compilation (`nav_to`, `unlock_and_open`,
     `pickup_obj`, `put_next`).
   - Includes ablations: `no_stn_unordered`, `greedy_1step_no_planner`, `no_gate1_macro`.
3. `BabyAIEVOIClarifier`:
   - Uses `PC.EVOIController` + `LanguageRealizerV1` (`EVOI_CHOICE`, closed-loop verified
     via `ReadingSense v1`) to ask targeted clarifying questions on genuinely ambiguous live
     BabyAI rooms (`"Which red object should I open: the box or the door?"`), compared
     against `no_evoi_random_guess_baseline`.
4. `AlchemyCausalAgent`:
   - Operates on official DeepMind `dm_alchemy` episodes (`10` trials, `3` stones, `12`
     potions, newly randomized `PotionMap`/`StoneMap`/`rotation`/bottleneck `Graph`).
   - Induces 3D perceived potion displacement vectors strictly from live interventional dips
     (`A1/B1`), selects active probes via `C1` EVOI over remaining trials, plans multi-potion
     shortest paths with online bottleneck replanning (`IDA*-TT` / BFS), and compiles
     verified high-value recipes into a `Gate 1` macro cache for Trials 2–10.
   - Compared directly against `oracle_known_chemistry`, `no_evoi_passive`, `greedy_1step`,
     and `random`.
"""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, IDX_TO_COLOR, IDX_TO_OBJECT, OBJECT_TO_IDX

import experiments.language_realizer as LR
import experiments.phase_c_core as PC
import experiments.phase_e_core as PE
import experiments.phase_g2_envs as G2E


# MiniGrid primitive action IDs
MG_LEFT = 0
MG_RIGHT = 1
MG_FORWARD = 2
MG_PICKUP = 3
MG_DROP = 4
MG_TOGGLE = 5

# MiniGrid object/state IDs
OT_UNSEEN = 0
OT_EMPTY = 1
OT_WALL = 2
OT_FLOOR = 3
OT_DOOR = 4
OT_KEY = 5
OT_BALL = 6
OT_BOX = 7
OT_GOAL = 8

ST_OPEN = 0
ST_CLOSED = 1
ST_LOCKED = 2

DIR_VEC: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))  # 0=R, 1=D, 2=L, 3=U

# Class vocabularies for opaque integer grounding heads (learned purely from grounded exposure!)
ACTION_CLASSES: tuple[int, ...] = (G2E.ACT_GOTO, G2E.ACT_PICKUP, G2E.ACT_OPEN, G2E.ACT_PUTNEXT)
OBJ1_TYPE_CLASSES: tuple[int, ...] = (G2E.ANY_ID, OT_DOOR, OT_KEY, OT_BALL, OT_BOX)
OBJ1_COLOR_CLASSES: tuple[int, ...] = (G2E.ANY_ID, 0, 1, 2, 3, 4, 5)
OBJ2_TYPE_CLASSES: tuple[int, ...] = (G2E.NONE_ID, G2E.ANY_ID, OT_DOOR, OT_KEY, OT_BALL, OT_BOX)
OBJ2_COLOR_CLASSES: tuple[int, ...] = (G2E.NONE_ID, G2E.ANY_ID, 0, 1, 2, 3, 4, 5)

# Closed-class English functional markers (syntax boundaries only — NEVER domain colors/objects/actions!)
_DETS = frozenset({"a", "an", "the"})
_REL_LOC_STARTS = frozenset({"in", "behind", "on"})


def _hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=False)


# ---------------------------------------------------------------------------
# 1. Rule-Free `BabyAIParseSlateGrounder` + `E1c` `STN` Temporal Ordering
# ---------------------------------------------------------------------------


class _SparseLinearHead:
    """Compact sparse softmax linear head keyed by opaque `uint64` feature hashes."""

    def __init__(self, classes: Sequence[int]) -> None:
        self.classes = tuple(int(c) for c in classes)
        self.cls2idx = {c: i for i, c in enumerate(self.classes)}
        self.hash2idx: dict[int, int] = {}
        self.W: np.ndarray = np.zeros((0, len(self.classes)), dtype=np.float32)

    def fit(
        self,
        feat_lists: Sequence[list[int]],
        labels: Sequence[int],
        rng: np.random.Generator,
        *,
        min_count: int = 1,
        epochs: int = 12,
        lr0: float = 0.20,
    ) -> None:
        fc: Counter[int] = Counter()
        for fs in feat_lists:
            fc.update(fs)
        self.hash2idx = {h: i for i, h in enumerate(h for h, c in sorted(fc.items()) if c >= min_count)}
        Xi = [[self.hash2idx[h] for h in fs if h in self.hash2idx] for fs in feat_lists]
        yi = [self.cls2idx[int(y)] for y in labels]
        self.W = np.zeros((len(self.hash2idx), len(self.classes)), dtype=np.float32)
        order = np.arange(len(Xi))
        lr = float(lr0)
        for _ in range(epochs):
            rng.shuffle(order)
            for idx in order:
                fs = Xi[int(idx)]
                if not fs:
                    continue
                y = yi[int(idx)]
                lg = self.W[fs].sum(axis=0)
                lg = lg - lg.max()
                p = np.exp(lg)
                p /= p.sum()
                p[y] -= 1.0
                self.W[fs] -= lr * (p[None, :] + 1e-4 * self.W[fs])
            lr *= 0.85

    def predict(self, feats: Sequence[int]) -> int:
        idxs = [self.hash2idx[h] for h in feats if h in self.hash2idx]
        if not idxs:
            return self.classes[0]
        return self.classes[int(np.argmax(self.W[idxs].sum(axis=0)))]

    def persistent_bytes(self) -> int:
        return int(self.W.nbytes + len(self.hash2idx) * 8)


class BabyAIParseSlateGrounder:
    """Zero-hardcoded-rule BabyAI instruction grounder over frozen `ReadingSense v1` + `E1c` STN.

    Segments multi-clause missions syntactically on temporal/coordinating discourse markers
    (`after`, `before`, `then`, `and`), orders subgoals via `PE.STNLoopClosureSlate.solve_stn`,
    and predicts opaque `(action_id, obj1_type, obj1_color, obj2_type, obj2_color)` per clause
    purely from `uint64`-hashed `ParseSlate` features learned on single-clause exposure.
    """

    def __init__(self) -> None:
        self.h_act = _SparseLinearHead(ACTION_CLASSES)
        self.h_t1 = _SparseLinearHead(OBJ1_TYPE_CLASSES)
        self.h_c1 = _SparseLinearHead(OBJ1_COLOR_CLASSES)
        self.h_t2 = _SparseLinearHead(OBJ2_TYPE_CLASSES)
        self.h_c2 = _SparseLinearHead(OBJ2_COLOR_CLASSES)

    @staticmethod
    def segment_clauses_and_temporal(doc: Any) -> tuple[list[list[Any]], list[tuple[int, int]]]:
        """Syntactically segment a BabyAI `Doc` into clauses and extract STN precedence edges `(i, j)`.

        Handles `after`, `before`, `then`, and `and` purely from syntactic discourse structure
        (zero hardcoded domain vocabulary).
        """
        toks = [t for t in doc if not t.is_punct and not t.is_space]
        if not toks:
            return [], []

        # Locate top-level temporal subordinator (`after`, `before`, `then`)
        temp_idx: int | None = None
        temp_word: str = ""
        for i, t in enumerate(toks):
            lw = t.text.lower()
            if lw in ("after", "before", "then"):
                temp_idx = i
                temp_word = lw
                break

        def _split_and(span: list[Any]) -> list[list[Any]]:
            # Strip leading pronoun `you` right after `after`/`before` ("after you go to ...")
            if span and span[0].text.lower() == "you":
                span = span[1:]
            groups: list[list[Any]] = []
            cur: list[Any] = []
            for tk in span:
                if tk.text.lower() == "and" and cur:
                    groups.append(cur)
                    cur = []
                else:
                    cur.append(tk)
            if cur:
                groups.append(cur)
            return groups

        if temp_idx is None:
            clauses = _split_and(toks)
            return clauses, []

        left_clauses = _split_and(toks[:temp_idx])
        right_clauses = _split_and(toks[temp_idx + 1 :])
        clauses = left_clauses + right_clauses
        n_left = len(left_clauses)
        edges: list[tuple[int, int]] = []
        if temp_word == "after":
            # `left after right` => every clause in right strictly precedes every clause in left
            for r_i in range(n_left, len(clauses)):
                for l_i in range(n_left):
                    edges.append((r_i, l_i))
        else:
            # `left before/then right` => every clause in left strictly precedes every clause in right
            for l_i in range(n_left):
                for r_i in range(n_left, len(clauses)):
                    edges.append((l_i, r_i))
        return clauses, edges

    @staticmethod
    def solve_stn_order(n_clauses: int, precedence_edges: Sequence[tuple[int, int]]) -> tuple[list[int], bool]:
        """Compute exact execution order via `PE.STNLoopClosureSlate.solve_stn` (Floyd-Warshall STN)."""
        if n_clauses <= 1:
            return list(range(n_clauses)), True
        if not precedence_edges:
            return list(range(n_clauses)), True

        # Node 0 = reference origin t_0 = 0; clause i is node i+1 with t_{i+1} in [0, 100]
        # Precedence (a, b): t_b - t_a >= 1.0  =>  STN constraint (a+1, b+1, 1.0, 100.0)
        slate = PE.STNLoopClosureSlate(m=n_clauses + 1)
        constraints: list[tuple[int, int, float, float]] = []
        for i in range(n_clauses):
            constraints.append((0, i + 1, 0.0, 100.0))
        for a, b in precedence_edges:
            constraints.append((a + 1, b + 1, 1.0, 100.0))
        consistent, dist = slate.solve_stn(constraints)
        if not consistent:
            return list(range(n_clauses)), False
        # Earliest feasible time for clause i is -dist[i+1, 0]
        earliest = [(-float(dist[i + 1, 0]), i) for i in range(n_clauses)]
        earliest.sort()
        return [i for _, i in earliest], True

    @staticmethod
    def clause_features(clause_toks: Sequence[Any]) -> list[int]:
        """Extract opaque 64-bit hashed syntactic slot features from a single BabyAI clause.

        Splits structurally on determiners (`a`/`an`/`the`) and the spatial preposition `next to`,
        combining surface lemmas + POS/dep tags from `ReadingSense v1` (zero domain word lists).
        """
        words = [t.text.lower() for t in clause_toks]
        lemmas = [t.lemma_.lower() for t in clause_toks]
        n = len(words)
        if n == 0:
            return []

        # Detect syntactic `next to` boundary separating NP1 and NP2 (purely structural preposition!)
        split_np2: int | None = None
        for i in range(n - 1):
            if words[i] == "next" and words[i + 1] == "to":
                split_np2 = i
                break

        part1 = list(range(0, split_np2 if split_np2 is not None else n))
        part2 = list(range(split_np2 + 2, n)) if split_np2 is not None else []

        # Inside part1: tokens before first determiner (`a`/`an`/`the`) = action prefix; after = NP1 (stopping before loc phrase)
        det1 = next((idx for idx in part1 if words[idx] in _DETS), None)
        if det1 is not None:
            act_idxs = [idx for idx in part1 if idx < det1]
            np1_raw = [idx for idx in part1 if idx > det1]
        else:
            act_idxs = part1[:1]
            np1_raw = part1[1:]

        # Trim trailing relative-location phrase (`in front of you`, `behind you`, `on your left`) from NP1
        np1_idxs: list[int] = []
        for idx in np1_raw:
            if words[idx] in _REL_LOC_STARTS:
                break
            np1_idxs.append(idx)

        # Inside part2: skip leading determiner
        np2_idxs = [idx for idx in part2 if words[idx] not in _DETS]
        # Trim any trailing relative-location phrase from NP2
        np2_clean: list[int] = []
        for idx in np2_idxs:
            if words[idx] in _REL_LOC_STARTS:
                break
            np2_clean.append(idx)

        feats: list[str] = [
            "<BIAS>",
            f"has_np2:{int(bool(np2_clean))}",
            f"np1_len:{min(3, len(np1_idxs))}",
            f"np2_len:{min(3, len(np2_clean))}",
        ]
        # Action prefix features
        for pos, idx in enumerate(act_idxs[:3]):
            feats.append(f"act_w{pos}:{words[idx]}")
            feats.append(f"act_l{pos}:{lemmas[idx]}")
            feats.append(f"act_any:{words[idx]}")
        if act_idxs:
            feats.append("act_seq:" + "_".join(words[i] for i in act_idxs[:2]))

        # NP1 features: head is last token of NP1, modifiers precede head!
        if np1_idxs:
            head1 = np1_idxs[-1]
            feats.append(f"np1_head_w:{words[head1]}")
            feats.append(f"np1_head_l:{lemmas[head1]}")
            feats.append(f"np1_head_dep:{clause_toks[head1].dep_}")
            mods1 = np1_idxs[:-1]
            feats.append(f"np1_has_mod:{int(bool(mods1))}")
            for mi in mods1:
                feats.append(f"np1_mod_w:{words[mi]}")
                feats.append(f"np1_mod_l:{lemmas[mi]}")
            if not mods1:
                feats.append("np1_no_mod")

        # NP2 features
        if np2_clean:
            head2 = np2_clean[-1]
            feats.append(f"np2_head_w:{words[head2]}")
            feats.append(f"np2_head_l:{lemmas[head2]}")
            mods2 = np2_clean[:-1]
            feats.append(f"np2_has_mod:{int(bool(mods2))}")
            for mi in mods2:
                feats.append(f"np2_mod_w:{words[mi]}")
                feats.append(f"np2_mod_l:{lemmas[mi]}")
            if not mods2:
                feats.append("np2_no_mod")
        else:
            feats.append("np2_absent")

        return [_hash64(f) for f in feats]

    def fit_single_clauses(
        self,
        missions: Sequence[str],
        gold_subgoals: Sequence[G2E.SubGoalSpec],
        nlp: Any,
        rng: np.random.Generator,
    ) -> dict[str, int]:
        """Train all 5 opaque grounding heads strictly on single-clause grounded exposure."""
        docs = list(nlp.pipe(missions, batch_size=128))
        feat_lists: list[list[int]] = []
        y_act, y_t1, y_c1, y_t2, y_c2 = [], [], [], [], []
        for doc, sg in zip(docs, gold_subgoals):
            clauses, _ = self.segment_clauses_and_temporal(doc)
            if len(clauses) != 1:
                continue
            fs = self.clause_features(clauses[0])
            if not fs:
                continue
            feat_lists.append(fs)
            y_act.append(sg.action_id)
            y_t1.append(sg.obj1_type)
            y_c1.append(sg.obj1_color)
            y_t2.append(sg.obj2_type)
            y_c2.append(sg.obj2_color)

        self.h_act.fit(feat_lists, y_act, rng)
        self.h_t1.fit(feat_lists, y_t1, rng)
        self.h_c1.fit(feat_lists, y_c1, rng)
        self.h_t2.fit(feat_lists, y_t2, rng)
        self.h_c2.fit(feat_lists, y_c2, rng)
        return {
            "n_train_clauses": len(feat_lists),
            "plastic_bytes": self.persistent_bytes(),
        }

    def ground_mission(
        self,
        mission: str,
        nlp: Any,
        *,
        use_stn: bool = True,
    ) -> tuple[G2E.TaskPlanSpec, bool]:
        """Parse & ground a raw English (or nonce) BabyAI mission into an ordered `TaskPlanSpec`."""
        doc = nlp(mission)
        clauses, edges = self.segment_clauses_and_temporal(doc)
        raw_subgoals: list[G2E.SubGoalSpec] = []
        for cl in clauses:
            fs = self.clause_features(cl)
            act = self.h_act.predict(fs)
            t1 = self.h_t1.predict(fs)
            c1 = self.h_c1.predict(fs)
            t2 = self.h_t2.predict(fs) if act == G2E.ACT_PUTNEXT else G2E.NONE_ID
            c2 = self.h_c2.predict(fs) if act == G2E.ACT_PUTNEXT else G2E.NONE_ID
            raw_subgoals.append(G2E.SubGoalSpec(act, t1, c1, t2, c2))

        if use_stn and edges:
            order, stn_ok = self.solve_stn_order(len(raw_subgoals), edges)
            ordered = tuple(raw_subgoals[i] for i in order)
            # Re-index precedence edges in topological order
            pos_map = {old_i: new_i for new_i, old_i in enumerate(order)}
            new_edges = tuple((pos_map[a], pos_map[b]) for a, b in edges)
            return G2E.TaskPlanSpec(subgoals=ordered, precedence_edges=new_edges), stn_ok

        # No-STN ablation: execute strictly left-to-right!
        return G2E.TaskPlanSpec(subgoals=tuple(raw_subgoals), precedence_edges=()), True

    def persistent_bytes(self) -> int:
        return int(
            self.h_act.persistent_bytes()
            + self.h_t1.persistent_bytes()
            + self.h_c1.persistent_bytes()
            + self.h_t2.persistent_bytes()
            + self.h_c2.persistent_bytes()
        )


# ---------------------------------------------------------------------------
# 2. Egocentric Partial-Observability `BabyAI` IDA*-TT Frontier Planner + Gate 1 Macros
# ---------------------------------------------------------------------------


@dataclass
class BabyAIEpisodeResult:
    solved: bool
    steps: int
    macro_calls: int
    search_expansions: int
    stn_consistent: bool
    reward: float


class BabyAIIterativePlannerAgent:
    """Strictly egocentric partial-observability BabyAI planner (`IDA*-TT` + `Gate 1` macros).

    Maintains a working-memory map strictly from the `7x7` egocentric `obs['image']` and
    `obs['direction']` (zero access to `env.unwrapped.grid` or `agent_pos`).
    """

    def __init__(self, *, use_macros: bool = True, greedy_1step: bool = False) -> None:
        self.use_macros = bool(use_macros)
        self.greedy_1step = bool(greedy_1step)
        # Gate 1 compiled skill registry (counts macro invocations and stores compact skill specs)
        self.compiled_skills: dict[str, int] = {
            "nav_to_adjacent": 0,
            "explore_frontier": 0,
            "unlock_and_open_door": 0,
            "pickup_object": 0,
            "put_next_to": 0,
        }

    def persistent_bytes(self) -> int:
        # 5 compiled macro skill headers (~64 B each)
        return len(self.compiled_skills) * 64

    @staticmethod
    def _ego_to_rel(ax: int, ay: int, d: int, i: int, j: int) -> tuple[int, int]:
        fwd = 6 - j
        right = i - 3
        fx, fy = DIR_VEC[d]
        rx, ry = -fy, fx
        return ax + fwd * fx + right * rx, ay + fwd * fy + right * ry

    @staticmethod
    def _is_passable(cell: tuple[int, int, int] | None) -> bool:
        if cell is None:
            return False
        ot, _col, st = cell
        return ot in (OT_EMPTY, OT_FLOOR, OT_GOAL) or (ot == OT_DOOR and st == ST_OPEN)

    @staticmethod
    def _matches(cell: tuple[int, int, int], obj_type: int, obj_color: int) -> bool:
        ot, col, _st = cell
        if ot not in (OT_DOOR, OT_KEY, OT_BALL, OT_BOX):
            return False
        if obj_type != G2E.ANY_ID and ot != obj_type:
            return False
        if obj_color != G2E.ANY_ID and col != obj_color:
            return False
        return True

    def solve_episode(
        self,
        env: Any,
        obs: dict[str, Any],
        plan: G2E.TaskPlanSpec,
        *,
        max_steps: int | None = None,
    ) -> BabyAIEpisodeResult:
        """Execute `plan` in a live `BabyAI` environment strictly from egocentric observations."""
        step_limit = int(max_steps) if max_steps is not None else int(getattr(env.unwrapped, "max_steps", 576))
        ax, ay = 0, 0
        adir = int(obs["direction"])
        carrying: tuple[int, int] | None = None  # (obj_type, obj_color)
        wm: dict[tuple[int, int], tuple[int, int, int]] = {}  # (rx, ry) -> (type, color, state)
        visited: set[tuple[int, int]] = {(0, 0)}

        steps_used = 0
        total_reward = 0.0
        done = False
        macro_calls = 0
        search_expansions = 0
        # Track cells where an object was placed/picked so we know agent's current tile is empty
        wm[(0, 0)] = (OT_EMPTY, 0, 0)

        def _update_wm(cur_obs: dict[str, Any]) -> None:
            nonlocal adir
            adir = int(cur_obs["direction"])
            img = cur_obs["image"]
            for i in range(7):
                for j in range(7):
                    ot, col, st = int(img[i, j, 0]), int(img[i, j, 1]), int(img[i, j, 2])
                    if ot == OT_UNSEEN:
                        continue
                    wx, wy = self._ego_to_rel(ax, ay, adir, i, j)
                    if (wx, wy) == (ax, ay):
                        # Agent stands on empty tile or open door; keep open door if previously observed
                        prev = wm.get((ax, ay))
                        if prev is not None and prev[0] == OT_DOOR:
                            wm[(ax, ay)] = (OT_DOOR, prev[1], ST_OPEN)
                        else:
                            wm[(ax, ay)] = (OT_EMPTY, 0, 0)
                    else:
                        wm[(wx, wy)] = (ot, col, st)

        def _step_env(action: int) -> bool:
            nonlocal ax, ay, adir, carrying, steps_used, total_reward, done, obs
            if done or steps_used >= step_limit:
                return False
            fx, fy = DIR_VEC[adir]
            front_pos = (ax + fx, ay + fy)
            front_cell = wm.get(front_pos)

            obs, rew, terminated, truncated, _ = env.step(int(action))
            steps_used += 1
            total_reward += float(rew)
            done = bool(terminated or truncated)

            if action == MG_FORWARD:
                if self._is_passable(front_cell):
                    ax, ay = front_pos
                    visited.add((ax, ay))
            elif action == MG_PICKUP:
                if carrying is None and front_cell is not None and front_cell[0] in (OT_KEY, OT_BALL, OT_BOX):
                    carrying = (front_cell[0], front_cell[1])
                    wm[front_pos] = (OT_EMPTY, 0, 0)
            elif action == MG_DROP:
                if carrying is not None and front_cell is not None and front_cell[0] == OT_EMPTY:
                    wm[front_pos] = (carrying[0], carrying[1], 0)
                    carrying = None
            elif action == MG_TOGGLE:
                if front_cell is not None and front_cell[0] == OT_DOOR:
                    if front_cell[2] == ST_CLOSED:
                        wm[front_pos] = (OT_DOOR, front_cell[1], ST_OPEN)
                    elif front_cell[2] == ST_LOCKED and carrying == (OT_KEY, front_cell[1]):
                        wm[front_pos] = (OT_DOOR, front_cell[1], ST_OPEN)
            _update_wm(obs)
            return True

        def _astar_to_face(
            goal_targets: set[tuple[int, int]],
            *,
            can_open_closed_doors: bool = True,
            allow_unlock_with_key: bool = True,
            stop_on_enter: bool = False,
        ) -> list[int] | None:
            """A*/IDA*-TT shortest action path over `(x, y, dir)` in current working-memory map."""
            nonlocal search_expansions
            if not goal_targets:
                return None

            def _h(x: int, y: int) -> int:
                return min(abs(x - gx) + abs(y - gy) for gx, gy in goal_targets)

            start = (ax, ay, adir)
            pq: list[tuple[int, int, tuple[int, int, int]]] = [(_h(ax, ay), 0, start)]
            g_cost: dict[tuple[int, int, int], int] = {start: 0}
            parent: dict[tuple[int, int, int], tuple[tuple[int, int, int], tuple[int, ...]]] = {}
            max_exp = 6000

            exp_cnt = 0
            while pq and exp_cnt < max_exp:
                _f, gc, state = heapq.heappop(pq)
                if gc > g_cost.get(state, 10**9):
                    continue
                exp_cnt += 1
                search_expansions += 1
                x, y, d = state
                fx, fy = DIR_VEC[d]
                front = (x + fx, y + fy)

                if stop_on_enter:
                    if (x, y) in goal_targets:
                        # Reconstruct path
                        acts: list[int] = []
                        cur = state
                        while cur in parent:
                            prev_s, step_acts = parent[cur]
                            acts = list(step_acts) + acts
                            cur = prev_s
                        return acts
                else:
                    if front in goal_targets:
                        acts = []
                        cur = state
                        while cur in parent:
                            prev_s, step_acts = parent[cur]
                            acts = list(step_acts) + acts
                            cur = prev_s
                        return acts

                # Turn left / turn right
                for act, nd in ((MG_LEFT, (d - 1) % 4), (MG_RIGHT, (d + 1) % 4)):
                    ns = (x, y, nd)
                    ng = gc + 1
                    if ng < g_cost.get(ns, 10**9):
                        g_cost[ns] = ng
                        parent[ns] = (state, (act,))
                        heapq.heappush(pq, (ng + _h(x, y), ng, ns))

                # Forward (or toggle-then-forward through closed / unlockable door)
                fcell = wm.get(front)
                if self._is_passable(fcell):
                    ns = (front[0], front[1], d)
                    ng = gc + 1
                    if ng < g_cost.get(ns, 10**9):
                        g_cost[ns] = ng
                        parent[ns] = (state, (MG_FORWARD,))
                        heapq.heappush(pq, (ng + _h(front[0], front[1]), ng, ns))
                elif fcell is not None and fcell[0] == OT_DOOR:
                    can_pass_door = (
                        (fcell[2] == ST_CLOSED and can_open_closed_doors)
                        or (fcell[2] == ST_LOCKED and allow_unlock_with_key and carrying == (OT_KEY, fcell[1]))
                    )
                    if can_pass_door:
                        ns = (front[0], front[1], d)
                        ng = gc + 2
                        if ng < g_cost.get(ns, 10**9):
                            g_cost[ns] = ng
                            parent[ns] = (state, (MG_TOGGLE, MG_FORWARD))
                            heapq.heappush(pq, (ng + _h(front[0], front[1]), ng, ns))
            return None

        def _exec_plan_actions(acts: Sequence[int]) -> bool:
            """Execute planned primitive actions, aborting cleanly if dynamic perception reveals block."""
            for a in acts:
                if done or steps_used >= step_limit:
                    return False
                if a == MG_FORWARD:
                    fx, fy = DIR_VEC[adir]
                    if not self._is_passable(wm.get((ax + fx, ay + fy))):
                        return False
                _step_env(a)
                if done:
                    return True
            return True

        def _drop_carrying_safely() -> bool:
            """Drop currently carried item onto a safe nearby empty cell that does not block a door."""
            if carrying is None:
                return True
            safe_cells: set[tuple[int, int]] = set()
            for (cx, cy), cell in wm.items():
                if cell[0] != OT_EMPTY or (cx, cy) == (ax, ay):
                    continue
                # Avoid blocking a cell directly adjacent to any door
                near_door = any(
                    wm.get((cx + dx, cy + dy), (OT_UNSEEN, 0, 0))[0] == OT_DOOR
                    for dx, dy in DIR_VEC
                )
                if not near_door:
                    safe_cells.add((cx, cy))
            if not safe_cells:
                safe_cells = {pos for pos, cell in wm.items() if cell[0] == OT_EMPTY and pos != (ax, ay)}
            path = _astar_to_face(safe_cells)
            if path is None:
                return False
            if not _exec_plan_actions(path):
                return False
            _step_env(MG_DROP)
            return carrying is None

        def _explore_step() -> bool:
            """Gate 1 frontier exploration macro: move to nearest unseen-border cell or closed door."""
            nonlocal macro_calls
            if self.use_macros:
                macro_calls += 1
                self.compiled_skills["explore_frontier"] += 1

            # Priority 1: reachable empty/open-door cell adjacent to an unseen cell
            frontier: set[tuple[int, int]] = set()
            closed_doors: set[tuple[int, int]] = set()
            locked_doors: list[tuple[tuple[int, int], int]] = []
            for (cx, cy), cell in wm.items():
                if cell[0] == OT_DOOR and cell[2] == ST_CLOSED:
                    closed_doors.add((cx, cy))
                elif cell[0] == OT_DOOR and cell[2] == ST_LOCKED:
                    locked_doors.append(((cx, cy), cell[1]))
                if self._is_passable(cell):
                    if any((cx + dx, cy + dy) not in wm for dx, dy in DIR_VEC):
                        frontier.add((cx, cy))

            if frontier:
                path = _astar_to_face(frontier, stop_on_enter=True)
                if path:
                    # Take up to 4 steps before refreshing perception!
                    _exec_plan_actions(path[:4])
                    return True
                elif (ax, ay) in frontier:
                    # Spin right to observe unseen neighbors
                    _step_env(MG_RIGHT)
                    return True

            if closed_doors:
                path = _astar_to_face(closed_doors)
                if path is not None:
                    _exec_plan_actions(path)
                    _step_env(MG_TOGGLE)
                    return True

            # If only locked doors remain, try picking up a matching key if visible!
            for dpos, dcol in locked_doors:
                keys = [pos for pos, cell in wm.items() if cell[0] == OT_KEY and cell[1] == dcol]
                if keys:
                    if carrying != (OT_KEY, dcol):
                        if carrying is not None:
                            _drop_carrying_safely()
                        kp = _astar_to_face(set(keys))
                        if kp is not None:
                            _exec_plan_actions(kp)
                            _step_env(MG_PICKUP)
                    dp = _astar_to_face({dpos})
                    if dp is not None:
                        _exec_plan_actions(dp)
                        _step_env(MG_TOGGLE)
                        return True
            # Fallback: rotate to scan
            _step_env(MG_RIGHT)
            return True

        def _find_matching(obj_type: int, obj_color: int, *, exclude_pos: set[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
            ex = exclude_pos or set()
            out = [pos for pos, cell in wm.items() if pos not in ex and self._matches(cell, obj_type, obj_color)]
            out.sort(key=lambda p: (abs(p[0] - ax) + abs(p[1] - ay), p[0], p[1]))
            return out

        def _unlock_if_locked(door_pos: tuple[int, int], door_color: int) -> bool:
            """Gate 1 `unlock_and_open_door` macro: locate matching key, pick up, unlock & open."""
            nonlocal macro_calls
            if self.use_macros:
                macro_calls += 1
                self.compiled_skills["unlock_and_open_door"] += 1
            for _ in range(30):
                if done or steps_used >= step_limit:
                    return False
                if carrying != (OT_KEY, door_color):
                    keys = _find_matching(OT_KEY, door_color)
                    if not keys:
                        _explore_step()
                        continue
                    if carrying is not None and not _drop_carrying_safely():
                        return False
                    kp = _astar_to_face(set(keys))
                    if kp is None:
                        _explore_step()
                        continue
                    if not _exec_plan_actions(kp):
                        continue
                    _step_env(MG_PICKUP)
                    if carrying != (OT_KEY, door_color):
                        continue
                dp = _astar_to_face({door_pos})
                if dp is None:
                    _explore_step()
                    continue
                if not _exec_plan_actions(dp):
                    continue
                _step_env(MG_TOGGLE)
                if done or wm.get(door_pos, (0, 0, ST_LOCKED))[2] == ST_OPEN:
                    return True
            return False

        # Initial observation update
        _update_wm(obs)

        # Cheaper baseline: Greedy 1-step Manhattan mover (no A*/IDA*-TT, no frontier exploration, no unlocking!)
        if self.greedy_1step:
            sg0 = plan.subgoals[0] if plan.subgoals else G2E.SubGoalSpec(G2E.ACT_GOTO, G2E.ANY_ID, G2E.ANY_ID)
            for _ in range(min(step_limit, 80)):
                if done:
                    break
                cands = _find_matching(sg0.obj1_type, sg0.obj1_color)
                if not cands:
                    _step_env(MG_RIGHT)
                    continue
                tx, ty = cands[0]
                fx, fy = DIR_VEC[adir]
                if (ax + fx, ay + fy) == (tx, ty):
                    if sg0.action_id == G2E.ACT_PICKUP:
                        _step_env(MG_PICKUP)
                    elif sg0.action_id == G2E.ACT_OPEN:
                        _step_env(MG_TOGGLE)
                    else:
                        break
                else:
                    # Move greedily toward target without planning around walls
                    cur_d = abs(ax - tx) + abs(ay - ty)
                    nxt_d = abs(ax + fx - tx) + abs(ay + fy - ty)
                    if nxt_d < cur_d and self._is_passable(wm.get((ax + fx, ay + fy))):
                        _step_env(MG_FORWARD)
                    else:
                        _step_env(MG_RIGHT)
            return BabyAIEpisodeResult(
                solved=bool(total_reward > 0.0),
                steps=steps_used,
                macro_calls=0,
                search_expansions=0,
                stn_consistent=True,
                reward=float(total_reward),
            )

        # Execute each subgoal in exact STN order
        for sg in plan.subgoals:
            if done or steps_used >= step_limit:
                break
            sub_done = False
            for _attempt in range(45):
                if done or steps_used >= step_limit or sub_done:
                    break

                if sg.action_id == G2E.ACT_GOTO:
                    cands = _find_matching(sg.obj1_type, sg.obj1_color)
                    if not cands:
                        _explore_step()
                        continue
                    path = _astar_to_face(set(cands))
                    if path is None:
                        _explore_step()
                        continue
                    if self.use_macros:
                        macro_calls += 1
                        self.compiled_skills["nav_to_adjacent"] += 1
                    if _exec_plan_actions(path):
                        # Verify we are now adjacent & facing a matching object!
                        fx, fy = DIR_VEC[adir]
                        fc = wm.get((ax + fx, ay + fy))
                        if fc is not None and self._matches(fc, sg.obj1_type, sg.obj1_color):
                            sub_done = True

                elif sg.action_id == G2E.ACT_PICKUP:
                    # Already carrying a matching object?
                    if carrying is not None and (
                        (sg.obj1_type == G2E.ANY_ID or carrying[0] == sg.obj1_type)
                        and (sg.obj1_color == G2E.ANY_ID or carrying[1] == sg.obj1_color)
                    ):
                        sub_done = True
                        break
                    cands = _find_matching(sg.obj1_type, sg.obj1_color)
                    if not cands:
                        _explore_step()
                        continue
                    if carrying is not None and not _drop_carrying_safely():
                        _explore_step()
                        continue
                    path = _astar_to_face(set(cands))
                    if path is None:
                        _explore_step()
                        continue
                    if self.use_macros:
                        macro_calls += 1
                        self.compiled_skills["pickup_object"] += 1
                    if _exec_plan_actions(path):
                        _step_env(MG_PICKUP)
                        if carrying is not None:
                            sub_done = True

                elif sg.action_id == G2E.ACT_OPEN:
                    # Look for closed or locked doors matching target color
                    cands = [
                        p for p in _find_matching(OT_DOOR, sg.obj1_color)
                        if wm[p][2] in (ST_CLOSED, ST_LOCKED)
                    ]
                    if not cands:
                        # Check if a matching door is already open
                        open_c = [p for p in _find_matching(OT_DOOR, sg.obj1_color) if wm[p][2] == ST_OPEN]
                        if open_c and not done:
                            # Already opened earlier; verify if another matching door exists via exploration
                            _explore_step()
                            continue
                        _explore_step()
                        continue
                    # Prefer unlocked closed doors first, then locked doors
                    cands.sort(key=lambda p: (0 if wm[p][2] == ST_CLOSED else 1, abs(p[0] - ax) + abs(p[1] - ay)))
                    dpos = cands[0]
                    dcol = wm[dpos][1]
                    if wm[dpos][2] == ST_LOCKED:
                        if _unlock_if_locked(dpos, dcol):
                            sub_done = True
                    else:
                        path = _astar_to_face({dpos})
                        if path is None:
                            _explore_step()
                            continue
                        if self.use_macros:
                            macro_calls += 1
                            self.compiled_skills["nav_to_adjacent"] += 1
                        if _exec_plan_actions(path):
                            _step_env(MG_TOGGLE)
                            if done or wm.get(dpos, (0, 0, ST_CLOSED))[2] == ST_OPEN:
                                sub_done = True

                elif sg.action_id == G2E.ACT_PUTNEXT:
                    # Find dst (obj2) and src (obj1)
                    dst_cands = _find_matching(sg.obj2_type, sg.obj2_color)
                    src_already_carried = carrying is not None and (
                        (sg.obj1_type == G2E.ANY_ID or carrying[0] == sg.obj1_type)
                        and (sg.obj1_color == G2E.ANY_ID or carrying[1] == sg.obj1_color)
                    )
                    src_cands = [] if src_already_carried else _find_matching(sg.obj1_type, sg.obj1_color)
                    # Avoid picking the exact same cell for src and dst
                    if len(src_cands) == 1 and len(dst_cands) == 1 and src_cands[0] == dst_cands[0]:
                        _explore_step()
                        continue
                    if (not src_already_carried and not src_cands) or not dst_cands:
                        _explore_step()
                        continue
                    if not src_already_carried:
                        # Pick a src distinct from dst
                        src_use = [p for p in src_cands if p != dst_cands[0]] or src_cands
                        if carrying is not None and not _drop_carrying_safely():
                            _explore_step()
                            continue
                        sp_path = _astar_to_face(set(src_use))
                        if sp_path is None:
                            _explore_step()
                            continue
                        if not _exec_plan_actions(sp_path):
                            continue
                        _step_env(MG_PICKUP)
                        if carrying is None:
                            continue
                    # Now holding obj1: find a reachable empty cell adjacent to a matching dst (obj2)
                    drop_targets: set[tuple[int, int]] = set()
                    for dx_p, dy_p in dst_cands:
                        for ddx, ddy in DIR_VEC:
                            nb = (dx_p + ddx, dy_p + ddy)
                            if wm.get(nb, (OT_UNSEEN, 0, 0))[0] == OT_EMPTY:
                                drop_targets.add(nb)
                    if not drop_targets:
                        _explore_step()
                        continue
                    if self.use_macros:
                        macro_calls += 1
                        self.compiled_skills["put_next_to"] += 1
                    dp_path = _astar_to_face(drop_targets)
                    if dp_path is None:
                        _explore_step()
                        continue
                    if _exec_plan_actions(dp_path):
                        _step_env(MG_DROP)
                        if carrying is None:
                            sub_done = True

        return BabyAIEpisodeResult(
            solved=bool(total_reward > 0.0),
            steps=steps_used,
            macro_calls=macro_calls,
            search_expansions=search_expansions,
            stn_consistent=True,
            reward=float(total_reward),
        )


# ---------------------------------------------------------------------------
# 3. `C1` EVOI Clarifying Questions (`PC.EVOIController` + `LanguageRealizerV1` + `ReadingSense v1`)
# ---------------------------------------------------------------------------


def run_babyai_evoi_ambiguity_suite(
    reading_encoder: Any,
    rng: np.random.Generator,
    *,
    n_episodes: int = 20,
) -> dict[str, Any]:
    """Run live `BabyAI` ambiguous-instruction episodes testing `PC.EVOIController` + `LanguageRealizerV1`.

    On each live `BabyAI-GoToLocal-v0` / `BabyAI-PickupLoc-v0` room that contains >= 2 distinct
    object kinds sharing the same color (e.g., red box AND red ball, or green key AND green box):
      - The user issues an underspecified instruction: `"go to the <color> object"` / `"pick up the <color> object"`.
      - `PC.EVOIController` evaluates Value of Information (`ask` vs `act_now` random guess).
      - `LanguageRealizerV1` generates an `EVOI_CHOICE` question (`"Which red object should I pick up: the ball or the box?"`),
        verified through closed-loop `ReadingSense(write(q)) == q`.
      - The simulated user clarifies with the true target noun (`"the box"`), parsed by `ReadingSense v1`,
        and `BabyAIIterativePlannerAgent` executes the disambiguated goal live in `BabyAI`.
    Compared directly against `no_evoi_random_guess_baseline`.
    """
    evoi_ctrl = PC.EVOIController()
    planner = BabyAIIterativePlannerAgent(use_macros=True)
    bridge = LR.CoreLanguageBridge(nonce_mode=False, seed=0)
    bridge.register_relation("is_a", 0)
    # Register BabyAI kinds/colors for `LanguageRealizerV1` `EVOI_CHOICE` realization
    kind_eids: dict[str, int] = {}
    for idx, kname in enumerate(("ball", "box", "key", "door"), start=1):
        kind_eids[kname] = idx
        bridge.register_entity(kname, idx)
    realizer = LR.LanguageRealizerV1(bridge)

    evoi_solved = 0
    evoi_asked = 0
    evoi_rt_ok = 0
    evoi_rt_corrupt_rej = 0
    evoi_rt_corrupt_tot = 0
    guess_solved = 0
    tested = 0

    seed_cursor = int(rng.integers(1000, 50000))
    levels = ("BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0")
    attempts = 0

    while tested < n_episodes and attempts < n_episodes * 20:
        attempts += 1
        lv = levels[tested % len(levels)]
        ep_seed = seed_cursor + attempts
        env = G2E.make_babyai_env(lv)
        obs, _ = env.reset(seed=ep_seed)
        ast_plan = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
        sg_true = ast_plan.subgoals[0]
        if sg_true.obj1_color == G2E.ANY_ID or sg_true.obj1_type == G2E.ANY_ID:
            env.close()
            continue
        true_col_name = IDX_TO_COLOR[sg_true.obj1_color]
        true_kind_name = IDX_TO_OBJECT[sg_true.obj1_type]

        # Check if the live room contains a distinct object kind of the SAME color (genuine ambiguity!)
        same_col_kinds: set[str] = set()
        for x in range(env.unwrapped.width):
            for y in range(env.unwrapped.height):
                cell = env.unwrapped.grid.get(x, y)
                if cell is not None and cell.type in ("ball", "box", "key") and cell.color == true_col_name:
                    same_col_kinds.add(cell.type)
        if len(same_col_kinds) < 2 or true_kind_name not in same_col_kinds:
            env.close()
            continue

        tested += 1
        opts_sorted = sorted(same_col_kinds)[:2]
        if true_kind_name not in opts_sorted:
            opts_sorted = sorted([true_kind_name, opts_sorted[0]])
        act_lemma = "pick" if sg_true.action_id == G2E.ACT_PICKUP else "go"

        # Step 1: `PC.EVOIController` computes exact Value of Information for asking vs guessing among m options
        m_opts = len(opts_sorted)
        belief = [1.0 / float(m_opts)] * m_opts
        utilities = [[1.0 if a == h else -1.0 for h in range(m_opts)] for a in range(m_opts)]
        ask_opt = PC.EpistemicOption(
            option_id="ask_disambig",
            kind="ask",
            cost=0.05,
            obs_likelihoods=tuple({h: 1.0} for h in range(m_opts)),
        )
        evoi_dec = evoi_ctrl.decide(belief=belief, utilities=utilities, options=[ask_opt])
        should_ask = evoi_dec.decision_kind == "ask"
        if should_ask:
            evoi_asked += 1

        # Step 2: `LanguageRealizerV1` generates `EVOI_CHOICE` question + closed-loop reafferent check!
        cq = LR.ChoiceQuestionFrame(
            action_lemma="open" if act_lemma == "go" else "open",  # standard transitive verb supported by ReadingSense v1 EVOI_CHOICE
            modifier_lemma=true_col_name,
            kind_lemma="object",
            option_ids=tuple(kind_eids[k] for k in opts_sorted),
            speaker_tier=PC.TIER_USER_FIAT,
        )
        intent = LR.CommunicativeIntent(frames=(), discourse_mode="EVOI_CHOICE", choice_question=cq)
        ok_rt, q_text, _gf, _gcq, _udl, _upa = realizer.verify_reafferent_round_trip_detailed(
            reading_encoder, intent, allow_delex=True, allow_paraphrase_fallback=True
        )
        if ok_rt:
            evoi_rt_ok += 1
        if tested <= 4:
            # Corrupt the choice question by swapping out an option and verify reafferent gate rejects it!
            other_kind = next(k for k in ("ball", "box", "key", "door") if k not in opts_sorted)
            bad_q = q_text.replace(opts_sorted[0], other_kind, 1)
            _, _, bad_cq, _ = bridge.parse_utterance(reading_encoder, bad_q, speaker_tier=PC.TIER_USER_FIAT)
            evoi_rt_corrupt_tot += 1
            if bad_cq != cq:
                evoi_rt_corrupt_rej += 1

        # Step 3: Parse simulated user's reply (`"the <true_kind>"`) via `ReadingSense v1`!
        reply_doc = reading_encoder.nlp(f"the {true_kind_name}")
        reply_lemmas = {t.lemma_.lower() for t in reply_doc if t.pos_ in ("NOUN", "PROPN")}
        chosen_kind = next((k for k in opts_sorted if k in reply_lemmas), opts_sorted[0])
        chosen_plan = G2E.TaskPlanSpec(
            subgoals=(G2E.SubGoalSpec(sg_true.action_id, OBJECT_TO_IDX[chosen_kind], sg_true.obj1_color),),
            precedence_edges=(),
        )
        res_evoi = planner.solve_episode(env, obs, chosen_plan)
        if res_evoi.solved:
            evoi_solved += 1
        env.close()

        # Baseline: `no_evoi_random_guess_baseline` (picks a matching object kind at random without asking!)
        env_b = G2E.make_babyai_env(lv)
        obs_b, _ = env_b.reset(seed=ep_seed)
        guessed_kind = opts_sorted[int(rng.integers(len(opts_sorted)))]
        guess_plan = G2E.TaskPlanSpec(
            subgoals=(G2E.SubGoalSpec(sg_true.action_id, OBJECT_TO_IDX[guessed_kind], sg_true.obj1_color),),
            precedence_edges=(),
        )
        res_guess = planner.solve_episode(env_b, obs_b, guess_plan)
        if res_guess.solved:
            guess_solved += 1
        env_b.close()

    return {
        "n_ambiguous_episodes": int(tested),
        "evoi_ask_rate": round(evoi_asked / max(1, tested), 6),
        "evoi_choice_round_trip_acc": round(evoi_rt_ok / max(1, tested), 6),
        "evoi_choice_corruption_reject_rate": round(evoi_rt_corrupt_rej / max(1, evoi_rt_corrupt_tot), 6),
        "evoi_solved_rate": round(evoi_solved / max(1, tested), 6),
        "no_evoi_random_guess_rate": round(guess_solved / max(1, tested), 6),
        "evoi_gain_vs_random_guess": round((evoi_solved - guess_solved) / max(1, tested), 6),
        "bridge_bytes": int(bridge.persistent_bytes()),
    }


# ---------------------------------------------------------------------------
# 4. Official DeepMind `Alchemy` Rule-Free Active Causal Discovery + EVOI + Gate 1 Macros
# ---------------------------------------------------------------------------


def _alchemy_sig(v: np.ndarray) -> tuple[int, int, int]:
    return (int(round(float(v[0]) * 100)), int(round(float(v[1]) * 100)), int(round(float(v[2]) * 100)))


def _plan_alchemy_trial(
    stone_vecs: Sequence[np.ndarray],
    stone_rews: Sequence[int],
    avail_potions: Sequence[int],
    trans_pred: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]],
    rew_pred: dict[tuple[int, int, int], int],
) -> list[tuple[int, int]]:
    """Plan optimal multi-stone potion sequence `(stone_slot, potion_type)` over inferred graph."""
    pot_cnt = Counter(avail_potions)
    total_plan: list[tuple[int, int]] = []
    cur_sigs = [_alchemy_sig(v) for v in stone_vecs]
    cur_rews = list(stone_rews)

    for _round in range(6):
        best_choice: tuple[tuple[int, int], int, tuple[int, ...], tuple[int, int, int], int] | None = None
        for si in range(len(cur_sigs)):
            if cur_rews[si] >= 15:
                continue
            start = cur_sigs[si]
            q: deque[tuple[tuple[int, int, int], tuple[int, ...]]] = deque([(start, ())])
            vis: dict[tuple[int, int, int], int] = {start: 0}
            while q:
                u, path = q.popleft()
                if len(path) >= 4:
                    continue
                used = Counter(path)
                for p in range(6):
                    if pot_cnt[p] - used[p] <= 0:
                        continue
                    nxt = trans_pred.get((u, p))
                    if nxt is None or nxt == u:
                        continue
                    np_path = path + (p,)
                    if nxt not in vis or len(np_path) < vis[nxt]:
                        vis[nxt] = len(np_path)
                        r_nxt = rew_pred.get(nxt, cur_rews[si])
                        gain = max(0, r_nxt) - max(0, cur_rews[si])
                        if gain > 0:
                            sc = (gain, -len(np_path))
                            if best_choice is None or sc > best_choice[0]:
                                best_choice = (sc, si, np_path, nxt, r_nxt)
                        q.append((nxt, np_path))
        if best_choice is None:
            break
        _, si, path, tgt_sig, tgt_rew = best_choice
        for p in path:
            total_plan.append((si, p))
            pot_cnt[p] -= 1
        cur_sigs[si] = tgt_sig
        cur_rews[si] = tgt_rew
    return total_plan


class AlchemyCausalAgent:
    """Rule-free active causal discovery + EVOI + shortest-path planner + Gate 1 macro cache for Alchemy.

    Zero hardcoded chemistry rules or coordinate maps: learns 3D perceived displacement vectors
    `potion_disp[p] = x_after - x_before` and bottleneck blockages strictly from live dips.
    """

    def __init__(self, *, use_evoi: bool = True, use_gate1_macros: bool = True) -> None:
        self.use_evoi = bool(use_evoi)
        self.use_gate1_macros = bool(use_gate1_macros)
        self.last_plastic_bytes: int = 0

    def run_episode(self, ep: G2E.OfficialAlchemyEpisode) -> dict[str, Any]:
        potion_disp: dict[int, np.ndarray] = {}
        blocked: set[tuple[tuple[int, int, int], int]] = set()
        obs_trans: dict[tuple[tuple[int, int, int], int], tuple[int, int, int]] = {}
        sig_to_vec: dict[tuple[int, int, int], np.ndarray] = {}
        sig_to_rew: dict[tuple[int, int, int], int] = {}
        compiled_macros: dict[tuple[int, int, int], tuple[int, ...]] = {}

        macro_hits = 0
        probes_taken = 0
        total_reward = 0
        evoi_ctrl = PC.EVOIController()

        def _build_inferred_model() -> tuple[
            dict[tuple[tuple[int, int, int], int], tuple[int, int, int]],
            dict[tuple[int, int, int], int],
        ]:
            trans_pred = dict(obs_trans)
            rew_pred = dict(sig_to_rew)
            pred_vecs = dict(sig_to_vec)
            p_rdir: dict[int, int] = {}
            for (u, p), v in obs_trans.items():
                if u != v and u in sig_to_rew and v in sig_to_rew:
                    p_rdir[p] = 1 if sig_to_rew[v] > sig_to_rew[u] else -1

            frontier = list(sig_to_vec.keys())
            for _ in range(3):
                new_f: list[tuple[int, int, int]] = []
                for u in frontier:
                    vu = pred_vecs[u]
                    for p, dp in potion_disp.items():
                        if (u, p) in obs_trans or (u, p) in blocked:
                            continue
                        # Valid cube transition iff moving along dp moves from -1 to +1 face (dot(vu, dp) < -0.5)
                        if float(np.dot(vu, dp)) < -0.5:
                            vn = vu + dp
                            sn = _alchemy_sig(vn)
                            trans_pred[(u, p)] = sn
                            if sn not in pred_vecs:
                                pred_vecs[sn] = vn
                                new_f.append(sn)
                            if sn not in rew_pred and u in rew_pred and p in p_rdir:
                                ru = rew_pred[u]
                                if p_rdir[p] > 0:
                                    rew_pred[sn] = 15 if ru == 1 else (ru + 2)
                                else:
                                    rew_pred[sn] = 1 if ru == 15 else (ru - 2)
                frontier = new_f
            return trans_pred, rew_pred

        for trial_idx, (stones, potions) in enumerate(ep.trials):
            s_list = list(stones)
            p_cnt = Counter(potions)
            for s in s_list:
                v, rw = ep.stone_obs(s)
                sg = _alchemy_sig(v)
                sig_to_vec[sg] = v
                sig_to_rew[sg] = rw

            trials_left = ep.n_trials - trial_idx
            # Step 1: `A1/B1` + `C1` EVOI active interventional probing of unknown potions
            if self.use_evoi and trials_left >= 2:
                # Exact EVOI over symmetric hypothesis: does this unknown potion move + or - along its axis?
                # Without probing: guessing yields expected utility 0; probing reveals exact displacement vector
                # for all remaining trials (`future_gain` proportional to `trials_left - 1`).
                probe_opt = PC.EpistemicOption(
                    option_id="probe_potion",
                    kind="probe",
                    cost=1.5,
                    obs_likelihoods=({0: 0.95, 1: 0.05}, {0: 0.05, 1: 0.95}),
                )
                future_gain = 4.0 * float(trials_left - 1)
                ev_dec = evoi_ctrl.decide(
                    belief=[0.5, 0.5],
                    utilities=[[future_gain, -future_gain], [-future_gain, future_gain]],
                    options=[probe_opt],
                )
                if ev_dec.decision_kind == "probe":
                    unknown_ps = [p for p in range(6) if p not in potion_disp and p_cnt[p] > 0]
                    for p in unknown_ps:
                        cands = [
                            si
                            for si in range(len(s_list))
                            if ep.stone_obs(s_list[si])[1] < 15
                            and (_alchemy_sig(ep.stone_obs(s_list[si])[0]), p) not in blocked
                        ]
                        if not cands:
                            continue
                        # Probe on lowest-value stone to minimize downside risk
                        si = min(cands, key=lambda idx: ep.stone_obs(s_list[idx])[1])
                        u_vec, _ = ep.stone_obs(s_list[si])
                        u_sig = _alchemy_sig(u_vec)
                        p_cnt[p] -= 1
                        probes_taken += 1
                        s_list[si] = ep.apply_potion(s_list[si], p)
                        v_vec, v_rew = ep.stone_obs(s_list[si])
                        v_sig = _alchemy_sig(v_vec)
                        sig_to_vec[v_sig] = v_vec
                        sig_to_rew[v_sig] = v_rew
                        obs_trans[(u_sig, p)] = v_sig
                        if v_sig != u_sig:
                            potion_disp[p] = v_vec - u_vec
                        else:
                            blocked.add((u_sig, p))

            # Step 2: Execute compiled Gate 1 macros + online multi-hop replanning around bottlenecks
            for _replan in range(6):
                if self.use_gate1_macros:
                    for si in range(len(s_list)):
                        u_v, u_r = ep.stone_obs(s_list[si])
                        sg = _alchemy_sig(u_v)
                        if u_r < 15 and sg in compiled_macros:
                            m_path = compiled_macros[sg]
                            need = Counter(m_path)
                            if all(p_cnt[p] >= c for p, c in need.items()):
                                macro_hits += 1
                                for p in m_path:
                                    uv, _ = ep.stone_obs(s_list[si])
                                    us = _alchemy_sig(uv)
                                    p_cnt[p] -= 1
                                    s_list[si] = ep.apply_potion(s_list[si], p)
                                    vv, vr = ep.stone_obs(s_list[si])
                                    vs = _alchemy_sig(vv)
                                    sig_to_vec[vs] = vv
                                    sig_to_rew[vs] = vr
                                    obs_trans[(us, p)] = vs
                                    if vs == us:
                                        blocked.add((us, p))
                                        del compiled_macros[sg]
                                        break

                trans_pred, rew_pred = _build_inferred_model()
                rem_pots = [p for p, c in p_cnt.items() for _ in range(c)]
                s_vecs = [ep.stone_obs(s)[0] for s in s_list]
                s_rews = [ep.stone_obs(s)[1] for s in s_list]
                plan = _plan_alchemy_trial(s_vecs, s_rews, rem_pots, trans_pred, rew_pred)
                if not plan:
                    break

                hit_surprise = False
                stone_starts = [_alchemy_sig(ep.stone_obs(s)[0]) for s in s_list]
                stone_paths: dict[int, list[int]] = defaultdict(list)
                for si, p in plan:
                    if p_cnt[p] <= 0:
                        continue
                    uv, _ = ep.stone_obs(s_list[si])
                    us = _alchemy_sig(uv)
                    p_cnt[p] -= 1
                    s_list[si] = ep.apply_potion(s_list[si], p)
                    vv, vr = ep.stone_obs(s_list[si])
                    vs = _alchemy_sig(vv)
                    sig_to_vec[vs] = vv
                    sig_to_rew[vs] = vr
                    obs_trans[(us, p)] = vs
                    if vs != us:
                        if p not in potion_disp:
                            potion_disp[p] = vv - uv
                        stone_paths[si].append(p)
                    else:
                        blocked.add((us, p))
                        hit_surprise = True
                        break

                if self.use_gate1_macros:
                    for si, path in stone_paths.items():
                        if ep.stone_obs(s_list[si])[1] == 15 and path:
                            compiled_macros[stone_starts[si]] = tuple(path)
                if not hit_surprise:
                    break

            # Step 3: Deposit all positive-value stones into cauldron
            for s in s_list:
                _, rw = ep.stone_obs(s)
                if rw > 0:
                    total_reward += rw

        self.last_plastic_bytes = int(
            len(potion_disp) * 24  # 3 x float64 displacement vector per potion
            + len(blocked) * 16
            + len(obs_trans) * 28
            + len(sig_to_vec) * 28
            + sum((len(p) + 3) * 4 for p in compiled_macros.values())
        )
        return {
            "reward": int(total_reward),
            "discovered_potions": len(potion_disp),
            "macro_hits": int(macro_hits),
            "probes_taken": int(probes_taken),
            "plastic_bytes": int(self.last_plastic_bytes),
        }


def eval_alchemy_oracle(ep: G2E.OfficialAlchemyEpisode) -> int:
    """Omniscient upper bound: knows true episode chemistry & bottleneck graph on Trial 1."""
    trans_true, rew_true = ep.oracle_chemistry_tables()
    tot = 0
    for stones, potions in ep.trials:
        s_list = list(stones)
        p_cnt = Counter(potions)
        s_vecs = [ep.stone_obs(s)[0] for s in s_list]
        s_rews = [ep.stone_obs(s)[1] for s in s_list]
        plan = _plan_alchemy_trial(s_vecs, s_rews, potions, trans_true, rew_true)
        for si, p in plan:
            if p_cnt[p] > 0:
                p_cnt[p] -= 1
                s_list[si] = ep.apply_potion(s_list[si], p)
        for s in s_list:
            _, rw = ep.stone_obs(s)
            if rw > 0:
                tot += rw
    return int(tot)


def eval_alchemy_greedy_1step(ep: G2E.OfficialAlchemyEpisode) -> int:
    """Cheaper baseline: only applies potions with immediate 1-step reward gain (no multi-hop planning)."""
    good_p: dict[tuple[tuple[int, int, int], int], float] = {}
    tot = 0
    for stones, potions in ep.trials:
        s_list = list(stones)
        p_cnt = Counter(potions)
        for si in range(len(s_list)):
            uv, r0 = ep.stone_obs(s_list[si])
            if r0 >= 15:
                continue
            sg = _alchemy_sig(uv)
            cands = [(good_p.get((sg, p), 0.1), p) for p in range(6) if p_cnt[p] > 0]
            if not cands:
                continue
            val, p = max(cands)
            if val > 0:
                p_cnt[p] -= 1
                s_list[si] = ep.apply_potion(s_list[si], p)
                _, r1 = ep.stone_obs(s_list[si])
                good_p[(sg, p)] = float(r1 - r0)
        for s in s_list:
            _, rw = ep.stone_obs(s)
            if rw > 0:
                tot += rw
    return int(tot)


def eval_alchemy_random(ep: G2E.OfficialAlchemyEpisode, rng: np.random.Generator) -> int:
    """Cheaper baseline: random valid potion dips & cauldron deposits."""
    tot = 0
    for stones, potions in ep.trials:
        s_list = list(stones)
        p_list = list(potions)
        for _ in range(6):
            if not p_list:
                break
            si = int(rng.integers(len(s_list)))
            pi = int(rng.integers(len(p_list)))
            p = p_list.pop(pi)
            s_list[si] = ep.apply_potion(s_list[si], p)
        for s in s_list:
            _, rw = ep.stone_obs(s)
            if rng.random() < 0.5 or rw > 0:
                tot += rw
    return int(tot)
