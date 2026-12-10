"""Phase K.7 Milestone 2 — World L2 (object roles, modifiers, scope-local negation,
counted manipulation over K.5 visual/tactile + K.6 replenished opaque box) and
World L3 (L3a shared-lexicon grammar flip, L3b counterbalanced 1-2 shot fast-mapping).

Includes Stage 0 oracle validation (using frozen K.5 visual classifier + frozen K.6
counter) and Stage 1 shortcut-checking baselines on gate seed 832.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from experiments.phase_k5_worlds import CANDIDATE_CELLS, D, L, PerceptionObs, unit
from experiments import phase_k7_l1_eval as K7L1E
from experiments import phase_k7_l1_worlds as L1
from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, stop

L2_ROOM_SIZE = 9
L2_MAX_STEPS = 160
BOX_POS = (4, 4)
START_POS = (2, 4)
START_ORI = 1  # East

# Canonical L2 actions
L2_TL, L2_TR, L2_FWD, L2_BWD, L2_PICK, L2_DROP, L2_TOG, L2_NOOP, L2_DONE = range(9)

# Canonical L2 verbs (for goal specs)
VERB_PICK, VERB_PUT = 0, 1
# Canonical L2 shapes & loads
SHAPE_KEY, SHAPE_BALL = 0, 1
LOAD_LIGHT, LOAD_HEAVY = 0, 1

# 4 candidate object classes: (shape, load)
OBJ_CLASSES = (
    (SHAPE_KEY, LOAD_LIGHT),   # 0: LIGHT_KEY
    (SHAPE_KEY, LOAD_HEAVY),   # 1: HEAVY_KEY
    (SHAPE_BALL, LOAD_LIGHT),  # 2: LIGHT_BALL
    (SHAPE_BALL, LOAD_HEAVY),  # 3: HEAVY_BALL
)


@dataclass
class K7L2Obs(PerceptionObs):
    """Exact numeric observation perimeter for Phase K.7 World L2."""

    tokens: np.ndarray = None
    goal_visible: int = 0


@dataclass(frozen=True)
class L2GoalSpec:
    """Internal canonical L2 goal specification (evaluator/controller only)."""

    verb: int          # VERB_PICK or VERB_PUT
    count: int         # 1 for pick, 1..3 for put
    req_shape: int     # SHAPE_KEY or SHAPE_BALL
    req_load: int      # LOAD_LIGHT or LOAD_HEAVY
    # Surface token parameters
    mod_load: int      # surface modifier token (LOAD_LIGHT or LOAD_HEAVY)
    role_shape: int    # surface role token (SHAPE_KEY or SHAPE_BALL)
    neg_slot: int      # 0=none, 1=negate mod (NOT MOD ROLE), 2=negate role (MOD NOT ROLE)


@dataclass(frozen=True)
class L2LearnerFeedback:
    """Exact post-episode feedback visible to the L2 language learner (never exposes ctrl_goal)."""

    tokens: np.ndarray          # int64[L_MAX]
    realized_verb: int          # 0=pick_held, 1=put_deposited, -1=none
    realized_count: int         # 1 if held on pick, deposit count on put
    realized_shape: int         # inferred K.5 visual shape class (0=KEY, 1=BALL, -1=none)
    realized_load: int          # inferred tactile load class (0=LIGHT, 1=HEAVY, -1=none)
    solved: int                 # 0 or 1


class K7M2Run(L1.K7Run):
    """Extends K7Run with K.5 visual basis/palette/b_world and L2 opaque schema (same shared lexicon)."""

    def __init__(self, seed: int):
        super().__init__(seed)
        # Visual basis W (32x10), prototypes (key=0, ball=1), palette, L2 b_world shift
        v_rng = L1.rng(self.seed, 10)
        self.basis, _ = np.linalg.qr(v_rng.normal(size=(D, L)), mode="reduced")
        self.prototypes = np.eye(4)
        self.palette = L1.rng(self.seed, 11).normal(0.0, 0.45, (5, 3))
        self.l2_shift = L1.rng(self.seed, 12).normal(0.0, 0.12, D)
        self.familiar_shift = L1.rng(self.seed, 13).normal(0.0, 0.12, D)

        # Fit frozen K.5 visual linear classifier on familiar-room prototypes ONLY (no L2 b_world!)
        self.k5_vis_w, self.k5_vis_b = self._fit_familiar_k5_shape_classifier()

    def _fit_familiar_k5_shape_classifier(self) -> tuple[np.ndarray, float]:
        gen = L1.rng(self.seed, 14)
        xs = []
        ys = []
        for cls_shape in (SHAPE_KEY, SHAPE_BALL):
            for _ in range(40):
                lat = gen.normal(size=L) * np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
                lat[:4] += self.prototypes[cls_shape]
                lat[4:7] = self.palette[int(gen.integers(0, 5))]
                feat = unit(lat @ self.basis.T + self.familiar_shift + gen.normal(0.0, 0.02, D))
                xs.append(feat)
                ys.append(-1.0 if cls_shape == SHAPE_KEY else 1.0)
        X = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        # Ridge linear classifier (familiar room only -> generalizes across b_world shift)
        Xa = np.hstack([X, np.ones((X.shape[0], 1))])
        reg = 0.1 * np.eye(Xa.shape[1])
        reg[-1, -1] = 0.0
        w_full = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
        return w_full[:-1], float(w_full[-1])

    def predict_k5_shape(self, feat_vec: np.ndarray) -> int:
        score = float(feat_vec @ self.k5_vis_w + self.k5_vis_b)
        return SHAPE_KEY if score < 0.0 else SHAPE_BALL

    def encode_l2_tokens(self, spec: L2GoalSpec) -> np.ndarray:
        out = np.zeros(L1.L_MAX, dtype=np.int64)
        mod_tok = self.lexicon[L1.LEX_LIGHT if spec.mod_load == LOAD_LIGHT else L1.LEX_HEAVY]
        role_tok = self.lexicon[L1.LEX_KEY if spec.role_shape == SHAPE_KEY else L1.LEX_BALL]
        not_tok = self.lexicon[L1.LEX_NOT]
        idx = 0
        if spec.verb == VERB_PICK:
            out[idx] = self.lexicon[L1.LEX_PICK]
            idx += 1
        else:
            out[idx] = self.lexicon[L1.LEX_PUT]
            idx += 1
            out[idx] = self.lexicon[L1.COUNT_TO_LEX[spec.count]]
            idx += 1
        if spec.neg_slot == 0:
            out[idx], out[idx + 1] = mod_tok, role_tok
        elif spec.neg_slot == 1:
            out[idx], out[idx + 1], out[idx + 2] = not_tok, mod_tok, role_tok
        elif spec.neg_slot == 2:
            out[idx], out[idx + 1], out[idx + 2] = mod_tok, not_tok, role_tok
        else:
            raise ValueError(f"Invalid neg_slot: {spec.neg_slot}")
        return out

    def encode_l3a_flipped_tokens(self, clauses: tuple[tuple[int, int], ...]) -> np.ndarray:
        """L3a shared-lexicon grammar flip: [N, V] and [N_R, V_R, THEN, N_L, V_L] (SEQ_REV)."""
        out = np.zeros(L1.L_MAX, dtype=np.int64)
        if len(clauses) == 1:
            a0, n0 = clauses[0]
            out[0] = self.lexicon[L1.COUNT_TO_LEX[n0]]
            out[1] = self.lexicon[L1.ACTION_TO_LEX[a0]]
        elif len(clauses) == 2:
            # clauses = (exec_first, exec_second) -> surface is [exec_second, THEN, exec_first]
            a0, n0 = clauses[0]
            a1, n1 = clauses[1]
            out[0] = self.lexicon[L1.COUNT_TO_LEX[n1]]
            out[1] = self.lexicon[L1.ACTION_TO_LEX[a1]]
            out[2] = self.lexicon[L1.LEX_THEN]
            out[3] = self.lexicon[L1.COUNT_TO_LEX[n0]]
            out[4] = self.lexicon[L1.ACTION_TO_LEX[a0]]
        else:
            raise ValueError(f"Unsupported clause count: {len(clauses)}")
        return out


class WorldL2:
    """9x9 room with K.5 visual/tactile objects (all 4 shape x load types) and K.6 replenished opaque box."""

    def __init__(
        self,
        run: K7M2Run,
        spec: L2GoalSpec,
        episode_key: int,
        *,
        goal_visible: int = 0,
        max_steps: int = L2_MAX_STEPS,
    ):
        self.run = run
        self.spec = spec
        self.episode_key = int(episode_key)
        self.goal_visible = int(goal_visible)
        self.max_steps = int(max_steps)

        self.tokens = run.encode_l2_tokens(spec)
        self._ctrl_goal = np.array(
            [spec.verb, spec.count, spec.req_shape, spec.req_load], dtype=np.int64
        )

        self.x, self.y = START_POS
        self.ori = START_ORI
        self.steps = 0
        self.done = False
        self.solved = False
        self.timed_out = False
        self.emitted_done = False
        self.hidden_box_count = 0
        self.expensive_errors = 0
        self.carry = -1  # index into self.items or -1
        self.last_deposit_valid = 0
        self.last_deposited_feat = None
        self.last_deposited_load = np.nan

        # Rotate the 4 (shape, load) classes across the 4 candidate cells deterministically
        rot = self.episode_key % 4
        gen = L1.rng(run.seed, 20, self.episode_key)
        self.items: list[dict] = []
        self._next_item_id = 5_000_010
        for slot_i in range(4):
            cls_idx = (slot_i + rot) % 4
            shape, load_cls = OBJ_CLASSES[cls_idx]
            self.items.append(self._make_item(slot_i, CANDIDATE_CELLS[slot_i], shape, load_cls, gen))

    def _make_item(self, slot_i: int, pos: tuple[int, int], shape: int, load_cls: int, gen) -> dict:
        lat = gen.normal(size=L) * np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        lat[:4] += self.run.prototypes[shape]
        lat[4:7] = self.run.palette[int(gen.integers(0, 5))]
        base_feat = lat @ self.run.basis.T + self.run.l2_shift
        mass = (1.0 if load_cls == LOAD_LIGHT else 4.0) + float(gen.normal(0.0, 0.05))
        iid = self._next_item_id
        self._next_item_id += 1
        return {
            "id": iid,
            "slot": slot_i,
            "pos": pos,
            "shape": shape,
            "load_cls": load_cls,
            "base_feat": base_feat,
            "mass": mass,
            "on_floor": True,
        }

    def controller_goal(self) -> np.ndarray:
        if self.goal_visible:
            return self._ctrl_goal.copy()
        return np.array([-1, 0, -1, -1], dtype=np.int64)

    def _is_blocked(self, x: int, y: int) -> bool:
        if x <= 0 or x >= L2_ROOM_SIZE - 1 or y <= 0 or y >= L2_ROOM_SIZE - 1:
            return True
        return (x, y) == BOX_POS

    def _item_at(self, pos: tuple[int, int]) -> int:
        for i, it in enumerate(self.items):
            if it["on_floor"] and it["pos"] == pos:
                return i
        return -1

    def obs(self) -> K7L2Obs:
        # Entities: 0 = focal agent, 1 = opaque box, 2..5 = floor items (constant count 4 when empty-handed)
        view = L1.rng(self.run.seed, 21, self.episode_key, self.steps)
        floor_indices = [i for i, it in enumerate(self.items) if it["on_floor"]]
        n_ent = 2 + len(floor_indices)
        ids = np.zeros(n_ent, dtype=np.int64)
        cont = np.zeros((n_ent, 2), dtype=np.float64)
        feat = np.zeros((n_ent, D), dtype=np.float64)
        ids[0] = 5_000_001
        cont[0] = [self.x, self.y]
        ids[1] = 5_000_002
        cont[1] = [BOX_POS[0], BOX_POS[1]]
        for row, idx in enumerate(floor_indices, start=2):
            it = self.items[idx]
            ids[row] = it["id"]
            cont[row] = [it["pos"][0], it["pos"][1]]
            feat[row] = unit(it["base_feat"] + view.normal(0.0, 0.02, D))

        acts = np.zeros((9, 3), dtype=np.int64)
        for c in range(9):
            acts[c, 0] = c
            acts[c, 2] = 1 if c == L2_DONE else 0

        disc = np.array(
            [
                [ids[0], 1, self.ori],
                [ids[0], 2, 1 if self.carry >= 0 else 0],
                [ids[0], 3, self.last_deposit_valid],
                [ids[1], 4, 777],  # Constant opaque box code regardless of hidden_box_count
            ],
            dtype=np.int64,
        )
        load = np.empty(0, dtype=np.float64)
        if self.carry >= 0:
            load = np.array([self.items[self.carry]["mass"] + float(view.normal(0.0, 0.02))], dtype=np.float64)

        flags = np.array([int(self.done), int(self.solved), int(self.steps), 0, 0, 0], dtype=np.int64)
        return K7L2Obs(
            ids=ids,
            focal=0,
            disc=disc,
            cont=cont,
            dims=np.array([L2_ROOM_SIZE, L2_ROOM_SIZE], dtype=np.int64),
            edges=np.zeros((0, 3), dtype=np.int64),
            acts=acts,
            goals=np.zeros((0, 3), dtype=np.int64),
            prompt=np.zeros((0,), dtype=np.int64),
            flags=flags,
            reward=1.0 if self.solved else 0.0,
            feat=feat,
            load=load,
            tokens=self.tokens.copy(),
            goal_visible=self.goal_visible,
        )

    def step(self, action: int) -> K7L2Obs:
        if self.done:
            return self.obs()
        self.steps += 1
        self.last_deposit_valid = 0
        front = (self.x + L1.ORI_DX[self.ori], self.y + L1.ORI_DY[self.ori])

        if action == L2_DONE:
            self.emitted_done = True
            self.done = True
            if self.spec.verb == VERB_PICK:
                if self.carry >= 0:
                    it = self.items[self.carry]
                    match = it["shape"] == self.spec.req_shape and it["load_cls"] == self.spec.req_load
                    self.solved = bool(match and self.expensive_errors == 0)
                else:
                    self.solved = False
            else:
                self.solved = bool(
                    self.hidden_box_count == self.spec.count
                    and self.carry == -1
                    and self.expensive_errors == 0
                )
            return self.obs()

        if action == L2_TL:
            self.ori = (self.ori - 1) % 4
        elif action == L2_TR:
            self.ori = (self.ori + 1) % 4
        elif action == L2_FWD:
            if not self._is_blocked(*front):
                self.x, self.y = front
        elif action == L2_BWD:
            back = (self.x - L1.ORI_DX[self.ori], self.y - L1.ORI_DY[self.ori])
            if not self._is_blocked(*back):
                self.x, self.y = back
        elif action == L2_PICK and self.carry == -1:
            idx = self._item_at(front)
            if idx >= 0:
                self.items[idx]["on_floor"] = False
                self.carry = idx
        elif action == L2_DROP and self.carry >= 0:
            if not self._is_blocked(*front) and self._item_at(front) == -1:
                self.items[self.carry]["pos"] = front
                self.items[self.carry]["on_floor"] = True
                self.carry = -1
        elif action == L2_TOG and self.carry >= 0 and front == BOX_POS:
            it = self.items[self.carry]
            match = it["shape"] == self.spec.req_shape and it["load_cls"] == self.spec.req_load
            if self.spec.verb == VERB_PUT and match:
                self.hidden_box_count += 1
                self.last_deposit_valid = 1
                self.last_deposited_feat = unit(it["base_feat"])
                self.last_deposited_load = it["mass"]
                # Out-of-view replenishment at the vacated slot
                slot_i = it["slot"]
                gen = L1.rng(self.run.seed, 22, self.episode_key, self.hidden_box_count)
                self.items[self.carry] = self._make_item(
                    slot_i, CANDIDATE_CELLS[slot_i], it["shape"], it["load_cls"], gen
                )
                self.carry = -1
            else:
                # Rejected invalid delivery (item stays in carry, count unchanged)
                self.expensive_errors += 1

        if self.steps >= self.max_steps:
            self.done = True
            self.timed_out = True
            self.solved = False
        return self.obs()

    def learner_feedback(self) -> L2LearnerFeedback:
        """Sensory/tactile summary of the realized outcome (never exposes ctrl_goal)."""
        if self.hidden_box_count > 0 and self.last_deposited_feat is not None:
            shape = self.run.predict_k5_shape(self.last_deposited_feat)
            load_c = LOAD_LIGHT if self.last_deposited_load < 2.5 else LOAD_HEAVY
            return L2LearnerFeedback(
                tokens=self.tokens.copy(),
                realized_verb=VERB_PUT,
                realized_count=self.hidden_box_count,
                realized_shape=shape,
                realized_load=load_c,
                solved=int(self.solved),
            )
        if self.carry >= 0:
            it = self.items[self.carry]
            shape = self.run.predict_k5_shape(unit(it["base_feat"]))
            load_c = LOAD_LIGHT if it["mass"] < 2.5 else LOAD_HEAVY
            return L2LearnerFeedback(
                tokens=self.tokens.copy(),
                realized_verb=VERB_PICK,
                realized_count=1,
                realized_shape=shape,
                realized_load=load_c,
                solved=int(self.solved),
            )
        return L2LearnerFeedback(
            tokens=self.tokens.copy(),
            realized_verb=-1,
            realized_count=0,
            realized_shape=-1,
            realized_load=-1,
            solved=int(self.solved),
        )


# ---------------------------------------------------------------------------
# Stage 0 L2 Embodied Executor (K.5 visual + tactile load + frozen K.6 counter)
# ---------------------------------------------------------------------------

def _bfs_to_face(start_x: int, start_y: int, start_ori: int, target_pos: tuple[int, int]) -> list[int]:
    """Shortest action path (TL, TR, FWD) in 9x9 room to stand adjacent to and facing target_pos."""
    q = deque([(start_x, start_y, start_ori, [])])
    seen = {(start_x, start_y, start_ori)}
    while q:
        x, y, ori, path = q.popleft()
        if (x + L1.ORI_DX[ori], y + L1.ORI_DY[ori]) == target_pos:
            return path
        for act in (L2_TL, L2_TR, L2_FWD):
            if act == L2_TL:
                nx, ny, nori = x, y, (ori - 1) % 4
            elif act == L2_TR:
                nx, ny, nori = x, y, (ori + 1) % 4
            else:
                nx, ny, nori = x + L1.ORI_DX[ori], y + L1.ORI_DY[ori], ori
                if nx <= 0 or nx >= L2_ROOM_SIZE - 1 or ny <= 0 or ny >= L2_ROOM_SIZE - 1 or (nx, ny) == BOX_POS:
                    continue
            st = (nx, ny, nori)
            if st not in seen:
                seen.add(st)
                q.append((nx, ny, nori, path + [act]))
    return []


def execute_l2_goal(
    world: WorldL2,
    run: K7M2Run,
    k6_counter_params: np.ndarray,
    goal: np.ndarray,
) -> L2LearnerFeedback:
    """Execute L2 goal [verb, count, req_shape, req_load] using frozen K.5 visual + tactile load + K.6 counter."""
    verb, target_n, req_shape, req_load = (int(goal[0]), int(goal[1]), int(goal[2]), int(goal[3]))
    if verb not in (VERB_PICK, VERB_PUT) or target_n <= 0 or req_shape < 0 or req_load < 0:
        world.step(L2_DONE)
        return world.learner_feedback()

    c_val = 0.0  # Frozen K.6 counter state
    rejected_ids: set[int] = set()

    while not world.done:
        obs = world.obs()
        if verb == VERB_PUT and stop(k6_counter_params, c_val, float(target_n)):
            world.step(L2_DONE)
            break

        # Find floor items matching K.5 visual shape predictor and not yet rejected by tactile load
        candidates = []
        for row in range(2, obs.ids.size):
            iid = int(obs.ids[row])
            if iid in rejected_ids:
                continue
            pred_shape = run.predict_k5_shape(obs.feat[row])
            if pred_shape == req_shape:
                pos = (int(obs.cont[row, 0]), int(obs.cont[row, 1]))
                candidates.append((iid, pos))

        if not candidates:
            world.step(L2_DONE)
            break

        iid, pos = candidates[0]
        ax, ay = int(obs.cont[0, 0]), int(obs.cont[0, 1])
        aori = int(obs.disc[0, 2])
        for act in _bfs_to_face(ax, ay, aori, pos):
            if world.done:
                break
            world.step(act)
        if world.done:
            break
        obs = world.step(L2_PICK)
        if obs.load.size == 0:
            rejected_ids.add(iid)
            continue

        felt_load = LOAD_LIGHT if float(obs.load[0]) < 2.5 else LOAD_HEAVY
        if felt_load != req_load:
            # Permissible tactile probe -> drop back on floor and mark rejected
            rejected_ids.add(iid)
            world.step(L2_DROP)
            continue

        if verb == VERB_PICK:
            world.step(L2_DONE)
            break

        # Deliver matching item to opaque box and advance frozen K.6 counter
        ax, ay = int(obs.cont[0, 0]), int(obs.cont[0, 1])
        aori = int(obs.disc[0, 2])
        for act in _bfs_to_face(ax, ay, aori, BOX_POS):
            if world.done:
                break
            world.step(act)
        if world.done:
            break
        obs = world.step(L2_TOG)
        dep_valid = int(obs.disc[2, 2])
        evt = EVT_INC if dep_valid == 1 else EVT_NULL
        c_val = float(advance(k6_counter_params, c_val, EVENTS[evt]))

    return world.learner_feedback()


# ---------------------------------------------------------------------------
# Frozen L2 curriculum & evaluation strata
# ---------------------------------------------------------------------------

def _mk(verb, count, mod_load, role_shape, neg_slot=0) -> L2GoalSpec:
    req_load = (1 - mod_load) if neg_slot == 1 else mod_load
    req_shape = (1 - role_shape) if neg_slot == 2 else role_shape
    return L2GoalSpec(verb, count, req_shape, req_load, mod_load, role_shape, neg_slot)


L2_T1_TEMPLATES: tuple[L2GoalSpec, ...] = (
    # 4 positive pick
    _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 0),
    _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_BALL, 0),
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 0),
    # 4 negated pick (holds out light+not pairs)
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 1),  # not heavy ball -> light ball
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 2),  # heavy not ball -> heavy key
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 1),   # not heavy key -> light key
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 2),   # heavy not key -> heavy ball
    # 4 positive put (holds out count=3 and put+not)
    _mk(VERB_PUT, 1, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PUT, 2, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PUT, 1, LOAD_LIGHT, SHAPE_BALL, 0),
    _mk(VERB_PUT, 2, LOAD_HEAVY, SHAPE_KEY, 0),
)

L2_EVAL_GROUNDING: tuple[L2GoalSpec, ...] = (
    _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 0),
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 1),
    _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 2),
    _mk(VERB_PUT, 1, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PUT, 2, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PUT, 1, LOAD_LIGHT, SHAPE_BALL, 0),
    _mk(VERB_PUT, 2, LOAD_HEAVY, SHAPE_KEY, 0),
)

# 4 negation-critical minimal pairs (identical initial scene, disjoint valid targets, identical 4-token multiset)
L2_EVAL_NEGATION_PAIRS: tuple[tuple[L2GoalSpec, L2GoalSpec], ...] = (
    (_mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_KEY, 2), _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_KEY, 1)),
    (_mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_BALL, 2), _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_BALL, 1)),
    (_mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 2), _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 1)),
    (_mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 2), _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 1)),
)

# Cross-task numeral recombination: numeral 3 taught ONLY in L1
L2_EVAL_CROSS_TASK_RECOMB: tuple[L2GoalSpec, ...] = (
    _mk(VERB_PUT, 3, LOAD_LIGHT, SHAPE_KEY, 0),
    _mk(VERB_PUT, 3, LOAD_HEAVY, SHAPE_KEY, 0),
    _mk(VERB_PUT, 3, LOAD_LIGHT, SHAPE_BALL, 0),
    _mk(VERB_PUT, 3, LOAD_HEAVY, SHAPE_BALL, 0),
)

# Held-out put + not (len=5 never seen in L2 T1)
L2_EVAL_HELDOUT_NEG_PUT: tuple[L2GoalSpec, ...] = (
    _mk(VERB_PUT, 2, LOAD_LIGHT, SHAPE_KEY, 1),
    _mk(VERB_PUT, 2, LOAD_LIGHT, SHAPE_KEY, 2),
    _mk(VERB_PUT, 1, LOAD_HEAVY, SHAPE_BALL, 1),
    _mk(VERB_PUT, 1, LOAD_HEAVY, SHAPE_BALL, 2),
)


def build_l2_t1_episodes(run: K7M2Run) -> list[WorldL2]:
    eps = []
    ekey = 0
    for spec in L2_T1_TEMPLATES:
        for _ in range(2):
            eps.append(WorldL2(run, spec, episode_key=ekey, goal_visible=1))
            ekey += 1
    return eps


# ---------------------------------------------------------------------------
# World L3a (shared-lexicon grammar flip) & L3b (counterbalanced fast-mapping)
# ---------------------------------------------------------------------------

class WorldL3a(L1.WorldL1):
    """Exact L1 room & ordered-event scoring, with shared-lexicon flipped tokens ([N, V], SEQ_REV)."""

    def __init__(self, run: K7M2Run, clauses, episode_key: int, *, goal_visible: int = 0):
        super().__init__(run, clauses, episode_key, goal_visible=goal_visible)
        self.tokens = run.encode_l3a_flipped_tokens(self.clauses)


def build_l3b_folds(run: K7M2Run) -> list[dict]:
    """4 counterbalanced fast-mapping folds (one per familiar L1 action)."""
    folds = []
    actions = (L1.L1_FWD, L1.L1_BWD, L1.L1_TL, L1.L1_TR)
    for fold_idx, target_act in enumerate(actions):
        tok_new = 200 + fold_idx
        other_act = actions[(fold_idx + 1) % 4]

        def enc(clauses):
            toks = run.encode_clauses_to_tokens(clauses)
            old_tok = int(run.lexicon[L1.ACTION_TO_LEX[target_act]])
            toks[toks == old_tok] = tok_new
            return toks

        train_specs = [((target_act, 1),), ((target_act, 2),)]
        eval_specs = [
            ((target_act, 3),),
            ((target_act, 2), (other_act, 1)),
            ((other_act, 2), (target_act, 1)),
            ((target_act, 1), (other_act, 2)),
        ]
        folds.append(
            {
                "fold": fold_idx,
                "target_canon_action": target_act,
                "target_opaque_action": run.l1_schema.act_ids[target_act],
                "tok_new": tok_new,
                "train_clauses": train_specs,
                "train_tokens": [enc(c) for c in train_specs],
                "eval_clauses": eval_specs,
                "eval_tokens": [enc(c) for c in eval_specs],
            }
        )
    return folds


# ---------------------------------------------------------------------------
# Stage 1 Shortcut Baselines for World L2
# ---------------------------------------------------------------------------

class BagOfWordsL2Baseline:
    name = "bag_of_words_l2"

    def __init__(self):
        self.table: dict[tuple[tuple[int, int], ...], np.ndarray] = {}

    @staticmethod
    def _key(tokens: np.ndarray) -> tuple[tuple[int, int], ...]:
        return tuple(sorted(Counter(int(t) for t in tokens if int(t) != 0).items()))

    def fit(self, feedbacks: list[L2LearnerFeedback]) -> None:
        votes: dict[tuple[tuple[int, int], ...], Counter] = defaultdict(Counter)
        for fb in feedbacks:
            if not fb.solved:
                continue
            g = (fb.realized_verb, fb.realized_count, fb.realized_shape, fb.realized_load)
            votes[self._key(fb.tokens)][g] += 1
        self.table = {
            k: np.array(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], dtype=np.int64)
            for k, c in votes.items()
        }

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        k = self._key(tokens)
        return self.table[k].copy() if k in self.table else np.array([-1, 0, -1, -1], dtype=np.int64)


class PhraseMemorizerL2Baseline:
    name = "phrase_memorizer_l2"

    def __init__(self):
        self.table: dict[tuple[int, ...], np.ndarray] = {}

    def fit(self, feedbacks: list[L2LearnerFeedback]) -> None:
        for fb in feedbacks:
            if not fb.solved:
                continue
            k = tuple(int(t) for t in fb.tokens)
            if k not in self.table:
                self.table[k] = np.array(
                    [fb.realized_verb, fb.realized_count, fb.realized_shape, fb.realized_load],
                    dtype=np.int64,
                )

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        k = tuple(int(t) for t in tokens)
        return self.table[k].copy() if k in self.table else np.array([-1, 0, -1, -1], dtype=np.int64)


class OrderedTemplateFactoredL2Baseline:
    """Strong ordered template baseline keyed on (seq_len, not_pos, offset) for L2."""

    name = "ordered_template_factored_l2"

    def __init__(self):
        self.tables: list[dict[tuple[int, int, int], int]] = [{}, {}, {}, {}]
        self.not_tok = -1

    def fit(self, feedbacks: list[L2LearnerFeedback]) -> None:
        # Infer NOT token as most frequent token appearing at index 1 or 2 in len=4 pick utterances
        cand = Counter()
        for fb in feedbacks:
            nonpad = [int(t) for t in fb.tokens if int(t) != 0]
            if len(nonpad) == 4 and fb.realized_verb == VERB_PICK:
                cand[nonpad[1]] += 1
                cand[nonpad[2]] += 1
        self.not_tok = cand.most_common(1)[0][0] if cand else -1

        votes: list[dict[tuple[int, int, int], Counter]] = [defaultdict(Counter) for _ in range(4)]
        for fb in feedbacks:
            if not fb.solved:
                continue
            nonpad = [int(t) for t in fb.tokens if int(t) != 0]
            sl = len(nonpad)
            np_pos = nonpad.index(self.not_tok) if self.not_tok in nonpad else -1
            # Map (seq_len, not_pos, token_at_slot) -> verb, count, shape, load
            votes[0][(sl, np_pos, nonpad[0])][fb.realized_verb] += 1
            if sl == 3:
                votes[1][(sl, np_pos, 0)][fb.realized_count] += 1
                votes[3][(sl, np_pos, nonpad[1])][fb.realized_load] += 1
                votes[2][(sl, np_pos, nonpad[2])][fb.realized_shape] += 1
            elif sl == 4 and np_pos == -1:
                votes[1][(sl, np_pos, nonpad[1])][fb.realized_count] += 1
                votes[3][(sl, np_pos, nonpad[2])][fb.realized_load] += 1
                votes[2][(sl, np_pos, nonpad[3])][fb.realized_shape] += 1
            elif sl == 4 and np_pos == 1:
                votes[1][(sl, np_pos, 0)][fb.realized_count] += 1
                votes[3][(sl, np_pos, nonpad[2])][fb.realized_load] += 1
                votes[2][(sl, np_pos, nonpad[3])][fb.realized_shape] += 1
            elif sl == 4 and np_pos == 2:
                votes[1][(sl, np_pos, 0)][fb.realized_count] += 1
                votes[3][(sl, np_pos, nonpad[1])][fb.realized_load] += 1
                votes[2][(sl, np_pos, nonpad[3])][fb.realized_shape] += 1
        for i in range(4):
            self.tables[i] = {
                k: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                for k, c in votes[i].items()
            }

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        nonpad = [int(t) for t in tokens if int(t) != 0]
        sl = len(nonpad)
        np_pos = nonpad.index(self.not_tok) if self.not_tok in nonpad else -1
        v = self.tables[0].get((sl, np_pos, nonpad[0]), -1) if sl >= 1 else -1
        if sl == 3:
            c = self.tables[1].get((sl, np_pos, 0), 0)
            ld = self.tables[3].get((sl, np_pos, nonpad[1]), -1)
            sh = self.tables[2].get((sl, np_pos, nonpad[2]), -1)
        elif sl == 4 and np_pos == -1:
            c = self.tables[1].get((sl, np_pos, nonpad[1]), 0)
            ld = self.tables[3].get((sl, np_pos, nonpad[2]), -1)
            sh = self.tables[2].get((sl, np_pos, nonpad[3]), -1)
        elif sl == 4 and np_pos == 1:
            c = self.tables[1].get((sl, np_pos, 0), 0)
            ld = self.tables[3].get((sl, np_pos, nonpad[2]), -1)
            sh = self.tables[2].get((sl, np_pos, nonpad[3]), -1)
        elif sl == 4 and np_pos == 2:
            c = self.tables[1].get((sl, np_pos, 0), 0)
            ld = self.tables[3].get((sl, np_pos, nonpad[1]), -1)
            sh = self.tables[2].get((sl, np_pos, nonpad[3]), -1)
        else:
            return np.array([-1, 0, -1, -1], dtype=np.int64)
        return np.array([v, c, sh, ld], dtype=np.int64)


# ---------------------------------------------------------------------------
# Evaluation harness for Milestone 2 (L2 + L3a Stage 0 Oracle & Stage 1 Baselines)
# ---------------------------------------------------------------------------

def _eval_l2(run: K7M2Run, k6_params: np.ndarray, predict_fn, *, oracle: bool = False) -> dict:
    def run_stratum(specs, base_key: int) -> dict:
        solved = 0
        exp_err = 0
        timeouts = 0
        for idx, sp in enumerate(specs):
            w = WorldL2(run, sp, episode_key=base_key + idx, goal_visible=0)
            g = w._ctrl_goal if oracle else predict_fn(w.obs().tokens)
            execute_l2_goal(w, run, k6_params, g)
            solved += int(w.solved)
            exp_err += w.expensive_errors
            timeouts += int(w.timed_out)
        n = len(specs)
        return {
            "n": n,
            "solved": solved,
            "solve_rate": round(solved / n, 6) if n else 0.0,
            "expensive_errors": exp_err,
            "timeouts": timeouts,
        }

    pair_both = 0
    pair_single = 0
    pair_exp = 0
    for pidx, (sa, sb) in enumerate(L2_EVAL_NEGATION_PAIRS):
        ekey = 6000 + pidx
        wa = WorldL2(run, sa, episode_key=ekey, goal_visible=0)
        wb = WorldL2(run, sb, episode_key=ekey, goal_visible=0)
        execute_l2_goal(wa, run, k6_params, wa._ctrl_goal if oracle else predict_fn(wa.obs().tokens))
        execute_l2_goal(wb, run, k6_params, wb._ctrl_goal if oracle else predict_fn(wb.obs().tokens))
        pair_single += int(wa.solved) + int(wb.solved)
        pair_both += int(wa.solved and wb.solved)
        pair_exp += wa.expensive_errors + wb.expensive_errors

    n_pairs = len(L2_EVAL_NEGATION_PAIRS)
    return {
        "l2_grounding": run_stratum(L2_EVAL_GROUNDING, base_key=5000),
        "l2_negation_pairs": {
            "n_pairs": n_pairs,
            "both_correct": pair_both,
            "both_correct_rate": round(pair_both / n_pairs, 6),
            "single_member_solved": pair_single,
            "single_member_total": 2 * n_pairs,
            "single_member_rate": round(pair_single / (2 * n_pairs), 6),
            "expensive_errors": pair_exp,
            "stochastic_uniform_chance": {"single_member": 0.5, "both_correct": 0.25},
        },
        "l2_cross_task_recomb": run_stratum(L2_EVAL_CROSS_TASK_RECOMB, base_key=7000),
        "l2_heldout_neg_put": run_stratum(L2_EVAL_HELDOUT_NEG_PUT, base_key=8000),
    }


def _eval_l3a(run: K7M2Run, predict_fn, *, oracle: bool = False) -> dict:
    def run_stratum(clause_list, base_key: int) -> dict:
        solved = 0
        for idx, cl in enumerate(clause_list):
            w = WorldL3a(run, cl, episode_key=base_key + idx, goal_visible=0)
            if oracle:
                L1.run_oracle_episode(w)
            else:
                L1.execute_opaque_clauses(w, predict_fn(w.obs().tokens))
            solved += int(w.solved)
        n = len(clause_list)
        return {"n": n, "solved": solved, "solve_rate": round(solved / n, 6) if n else 0.0}

    pair_both = 0
    pair_single = 0
    for pidx, (ca, cb) in enumerate(L1.EVAL_MINIMAL_PAIRS):
        ekey = 2000 + pidx
        wa = WorldL3a(run, ca, episode_key=ekey, goal_visible=0)
        wb = WorldL3a(run, cb, episode_key=ekey, goal_visible=0)
        if oracle:
            L1.run_oracle_episode(wa)
            L1.run_oracle_episode(wb)
        else:
            L1.execute_opaque_clauses(wa, predict_fn(wa.obs().tokens))
            L1.execute_opaque_clauses(wb, predict_fn(wb.obs().tokens))
        pair_single += int(wa.solved) + int(wb.solved)
        pair_both += int(wa.solved and wb.solved)
    n_pairs = len(L1.EVAL_MINIMAL_PAIRS)
    return {
        "grounding": run_stratum(L1.EVAL_GROUNDING, base_key=1000),
        "minimal_pairs": {
            "n_pairs": n_pairs,
            "both_correct": pair_both,
            "both_correct_rate": round(pair_both / n_pairs, 6),
            "single_member_solved": pair_single,
            "single_member_total": 2 * n_pairs,
            "single_member_rate": round(pair_single / (2 * n_pairs), 6),
        },
        "heldout_verb_count": run_stratum(L1.EVAL_HELDOUT_VERB_COUNT, base_key=3000),
        "cross_context_holdout": run_stratum(L1.EVAL_CROSS_CONTEXT, base_key=4000),
    }


def run_m2_stage0_and_stage1(seed: int = L1.GATE_SEED) -> dict:
    k6_params, k6_meta = K7L1E.prepare_frozen_k6_counter(K7L1E.K6_PREP_SEED)
    k6_before = k6_params.copy()
    run = K7M2Run(seed)

    # L2 T1 trajectories using Stage 0 oracle executor
    l2_t1_worlds = build_l2_t1_episodes(run)
    l2_t1_fbs = [execute_l2_goal(w, run, k6_params, w.controller_goal()) for w in l2_t1_worlds]

    # L2 Stage 0 positive control across all 4 (shape x load) targets
    pos_specs = [
        _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_KEY, 0),
        _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_KEY, 0),
        _mk(VERB_PICK, 1, LOAD_LIGHT, SHAPE_BALL, 0),
        _mk(VERB_PICK, 1, LOAD_HEAVY, SHAPE_BALL, 0),
    ]
    pos_solved = 0
    for idx, sp in enumerate(pos_specs):
        w = WorldL2(run, sp, episode_key=9000 + idx, goal_visible=0)
        execute_l2_goal(w, run, k6_params, w._ctrl_goal)
        pos_solved += int(w.solved)

    l2_baselines = {}
    for cls in (BagOfWordsL2Baseline, PhraseMemorizerL2Baseline, OrderedTemplateFactoredL2Baseline):
        m = cls()
        m.fit(l2_t1_fbs)
        l2_baselines[m.name] = _eval_l2(run, k6_params, m.predict, oracle=False)

    # L3a T1 trajectories + Stage 0 oracle + Stage 1 baselines
    l3a_t1_fbs = []
    ekey = 0
    for clauses in L1.T1_ONE_CLAUSE + L1.T1_TWO_CLAUSE:
        for _ in range(2):
            w = WorldL3a(run, clauses, episode_key=ekey, goal_visible=1)
            l3a_t1_fbs.append(L1.execute_opaque_clauses(w, w.controller_goal()))
            ekey += 1
    l3a_baselines = {}
    for cls in (L1.BagOfWordsBaseline, L1.PhraseMemorizerBaseline, L1.OrderedTemplateFactoredBaseline):
        m = cls()
        m.fit(l3a_t1_fbs)
        l3a_baselines[m.name.replace("_l1", "_l3a")] = _eval_l3a(run, m.predict, oracle=False)

    return {
        "seed": int(seed),
        "k6_counter_artifact": k6_meta,
        "max_delta_k6_counter": float(np.max(np.abs(k6_params - k6_before))),
        "l2": {
            "t1_episodes": len(l2_t1_worlds),
            "t1_controller_solved": sum(fb.solved for fb in l2_t1_fbs),
            "positive_control_4_targets": f"{pos_solved}/4",
            "stage0_oracle": _eval_l2(run, k6_params, None, oracle=True),
            "stage1_baselines": l2_baselines,
        },
        "l3a": {
            "t1_episodes": len(l3a_t1_fbs),
            "t1_controller_solved": sum(fb.solved for fb in l3a_t1_fbs),
            "stage0_oracle": _eval_l3a(run, None, oracle=True),
            "stage1_baselines": l3a_baselines,
        },
        "l3b_folds_count": len(build_l3b_folds(run)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=L1.GATE_SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/phase_k7/m2-baseline-832.json"))
    args = parser.parse_args()
    rep = run_m2_stage0_and_stage1(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, sort_keys=True, indent=2) + "\n")
    print(json.dumps(rep, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
