"""Phase K.6 worlds: World A (abstract tally), World B1 (aliased map following),
and World B2 (replenished opaque box filling).

All observations strictly follow the numeric perimeter format (G.Obs / PerceptionObs)
with zero semantic string literals and no external count readouts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from experiments import phase_k3_worlds as G
from experiments.phase_k5_worlds import BALL, CANDIDATE_CELLS, D, FIXED, HEAVY, KEY, L, PerceptionObs, unit

GATE_SEED = 821
DEVELOPMENT_SEEDS = (822, 823, 824, 825)

# Canonical action indices (internal to simulator/evaluator only; agent sees opaque permuted IDs)
A_ACCEPT, A_REMOVE, A_SKIP, A_DONE = range(4)
B1_POS, B1_NEG, B1_NOOP, B1_DONE = range(4)
B2_TL, B2_TR, B2_FWD, B2_BWD, B2_PICK, B2_DROP, B2_TOG, B2_NOOP, B2_DONE = range(9)

EVENT_NONE, EVENT_VALID_DEPOSIT, EVENT_FLOOR_DROP, EVENT_REJECTED_DELIVERY = range(4)


def rng(seed: int, *stream) -> np.random.Generator:
    return np.random.default_rng([seed, 6, *stream])


@dataclass
class K6Obs(PerceptionObs):
    """Exact numeric observation perimeter for all K.6 worlds."""


class WorldATally:
    """Pure non-spatial abstract tally/sorting world (dims = [0])."""

    def __init__(
        self,
        run: "K6Run",
        target_n: int,
        episode_key: int,
        *,
        train_mode: bool = False,
        max_steps: int = 32,
        forced_stream: list[int] | None = None,
        view_step_override: int | None = None,
    ):
        self.run = run
        self.target_n = int(target_n)
        self.episode_key = int(episode_key)
        self.train_mode = bool(train_mode)
        self.max_steps = int(max_steps)
        self.view_step_override = view_step_override
        self.sc = run.world_a_schema
        self.tally = 0
        self.steps = 0
        self.done = False
        self.solved = False
        self.timed_out = False
        self.emitted_done = False
        self.mismatch_sign = 0  # -1 under, 0 exact, +1 over (training terminal only)
        self.last_reward = 0.0
        self.observation_calls = 0

        gen = rng(run.seed, 3, 1, episode_key)
        if forced_stream is not None:
            # Pad after forced stream with deterministic random draws
            tail = (gen.random(max_steps + 4) < 0.55).astype(np.int64).tolist()
            self.stream_is_target = [int(x) for x in forced_stream] + tail
        else:
            # Ensure at least max(6, abs(target_n) + 4) targets exist in stream
            draws = (gen.random(max_steps + 8) < 0.55).astype(np.int64)
            needed = max(6, abs(self.target_n) + 4)
            if int(draws.sum()) < needed:
                zero_idx = np.flatnonzero(draws == 0)
                flip = gen.choice(zero_idx, size=min(len(zero_idx), needed - int(draws.sum())), replace=False)
                draws[flip] = 1
            self.stream_is_target = draws.tolist()

        # Precompute latent vectors for stream items (shape 0=target, 1=distractor)
        n_stream = len(self.stream_is_target)
        lat_gen = rng(run.seed, 4, 1, episode_key)
        latent = lat_gen.normal(size=(n_stream, L))
        latent *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        for i, is_tgt in enumerate(self.stream_is_target):
            latent[i, :4] += run.prototypes[0 if is_tgt else 1]
            c_idx = int(lat_gen.integers(0, len(run.palette)))
            latent[i, 4:7] = run.palette[c_idx]
        self.shift = rng(run.seed, 5, 1).normal(0, 0.12, D)
        self.stream_proj = latent @ run.basis.T + self.shift
        # Constant focal projection
        focal_lat = rng(run.seed, 4, 0).normal(size=(1, L)) * 0.05
        focal_lat[0, :4] += run.prototypes[3]
        self.focal_proj = focal_lat @ run.basis.T + self.shift

    def action_id(self, canon: int) -> int:
        return int(self.sc["act_ids"][canon])

    def _canon_action(self, act_id: int) -> int:
        matches = np.flatnonzero(self.sc["act_ids"] == int(act_id))
        return int(matches[0]) if len(matches) else A_SKIP

    def step(self, act_id: int) -> tuple[K6Obs, float, bool]:
        if self.done:
            return self.observe(), 0.0, True
        canon = self._canon_action(act_id)
        is_tgt = bool(self.stream_is_target[self.steps])
        self.steps += 1
        reward = 0.0
        if canon == A_DONE:
            self.done = True
            self.emitted_done = True
            self.solved = (self.tally == self.target_n)
            if self.tally < self.target_n:
                self.mismatch_sign = -1
            elif self.tally > self.target_n:
                self.mismatch_sign = 1
            else:
                self.mismatch_sign = 0
            reward = 1.0 if self.solved else -1.0
        else:
            if canon == A_ACCEPT and is_tgt:
                self.tally += 1
            elif canon == A_REMOVE:
                self.tally -= 1
            # A_SKIP or A_ACCEPT on distractor -> +0
            if self.steps >= self.max_steps:
                self.done = True
                self.timed_out = True
                self.solved = False
                reward = -1.0
        self.last_reward = reward
        return self.observe(), reward, self.done

    def observe(self) -> K6Obs:
        self.observation_calls += 1
        idx = min(self.steps, len(self.stream_proj) - 1)
        vstep = self.steps if self.view_step_override is None else self.view_step_override
        view = rng(self.run.seed, 7, 1, self.episode_key, vstep)
        proj = np.vstack([self.focal_proj, self.stream_proj[idx : idx + 1]])
        feat = unit(proj + view.normal(0, 0.02, proj.shape))
        ids = np.array([self.sc["focal_id"], self.sc["item_id"]], dtype=np.int64)
        acts = np.zeros((4, 3), dtype=np.int64)
        acts[:, 0] = self.sc["act_ids"]
        acts[:, 1] = -1
        acts[A_DONE, 2] = 1
        feedback_sign = self.mismatch_sign if (self.done and self.train_mode) else 0
        flags = np.array([int(self.done), int(self.solved), feedback_sign, self.max_steps - self.steps], dtype=np.int64)
        return K6Obs(
            ids=ids,
            focal=np.array([self.sc["focal_id"]], dtype=np.int64),
            disc=np.zeros((0, 3), dtype=np.int64),
            cont=np.zeros((2, 0), dtype=np.float32),
            dims=np.array([0], dtype=np.int64),
            edges=np.zeros((0, 3), dtype=np.int64),
            acts=acts,
            goals=np.zeros((0, 4), dtype=np.float32),
            prompt=np.array([self.target_n], dtype=np.int64),
            flags=flags,
            reward=np.array([self.last_reward], dtype=np.float32),
            feat=feat,
            load=np.empty(0, dtype=np.float64),
        )


class WorldB1Map:
    """Locally aliased 1D map-following corridor (dims = [0], no absolute coordinates)."""

    def __init__(
        self,
        run: "K6Run",
        target_n: int,
        episode_key: int,
        *,
        max_steps: int = 32,
        corridor_len: int = 15,
        start_pos: int | None = None,
        bump_steps: set[int] | None = None,
        view_step_override: int | None = None,
    ):
        self.run = run
        self.target_n = int(target_n)
        self.episode_key = int(episode_key)
        self.max_steps = int(max_steps)
        self.corridor_len = int(corridor_len)
        self.bump_steps = set(bump_steps or ())
        self.view_step_override = view_step_override
        self.sc = run.world_b1_schema
        gen = rng(run.seed, 3, 2, episode_key)
        self.x0 = int(gen.integers(5, 10)) if start_pos is None else int(start_pos)
        self.pos = self.x0
        self.hidden_disp = 0
        self.last_moved = 0
        self.steps = 0
        self.done = False
        self.solved = False
        self.timed_out = False
        self.emitted_done = False
        self.last_reward = 0.0
        self.observation_calls = 0

        self.shift = rng(run.seed, 5, 2).normal(0, 0.12, D)
        focal_lat = rng(run.seed, 4, 2).normal(size=(1, L)) * 0.05
        focal_lat[0, :4] += run.prototypes[3]
        self.focal_proj = focal_lat @ run.basis.T + self.shift

    def action_id(self, canon: int) -> int:
        return int(self.sc["act_ids"][canon])

    def _canon_action(self, act_id: int) -> int:
        matches = np.flatnonzero(self.sc["act_ids"] == int(act_id))
        return int(matches[0]) if len(matches) else B1_NOOP

    def step(self, act_id: int) -> tuple[K6Obs, float, bool]:
        if self.done:
            return self.observe(), 0.0, True
        canon = self._canon_action(act_id)
        step_idx = self.steps
        self.steps += 1
        reward = 0.0
        if canon == B1_DONE:
            self.done = True
            self.emitted_done = True
            self.solved = (self.hidden_disp == self.target_n)
            self.last_moved = 0
            reward = 1.0 if self.solved else -1.0
        else:
            blocked = step_idx in self.bump_steps
            if canon == B1_POS and not blocked and self.pos + 1 < self.corridor_len:
                self.pos += 1
                self.hidden_disp += 1
                self.last_moved = 1
            elif canon == B1_NEG and not blocked and self.pos - 1 >= 0:
                self.pos -= 1
                self.hidden_disp -= 1
                self.last_moved = 1
            else:
                self.last_moved = 0
            if self.steps >= self.max_steps:
                self.done = True
                self.timed_out = True
                self.solved = False
                reward = -1.0
        self.last_reward = reward
        return self.observe(), reward, self.done

    def observe(self) -> K6Obs:
        self.observation_calls += 1
        # Local adjacency code only (0=interior, 1=left wall, 2=right wall) — never global position!
        if self.pos == 0:
            local_idx = 1
        elif self.pos == self.corridor_len - 1:
            local_idx = 2
        else:
            local_idx = 0
        disc = np.array(
            [
                [self.sc["focal_id"], self.sc["k_moved"], self.sc["moved_codes"][self.last_moved]],
                [self.sc["focal_id"], self.sc["k_local"], self.sc["local_codes"][local_idx]],
            ],
            dtype=np.int64,
        )
        vstep = self.steps if self.view_step_override is None else self.view_step_override
        view = rng(self.run.seed, 7, 2, self.episode_key, vstep)
        feat = unit(self.focal_proj + view.normal(0, 0.02, self.focal_proj.shape))
        acts = np.zeros((4, 3), dtype=np.int64)
        acts[:, 0] = self.sc["act_ids"]
        acts[:, 1] = -1
        acts[B1_DONE, 2] = 1
        flags = np.array([int(self.done), int(self.solved), 0, self.max_steps - self.steps], dtype=np.int64)
        return K6Obs(
            ids=np.array([self.sc["focal_id"]], dtype=np.int64),
            focal=np.array([self.sc["focal_id"]], dtype=np.int64),
            disc=disc,
            cont=np.zeros((1, 0), dtype=np.float32),
            dims=np.array([0], dtype=np.int64),
            edges=np.zeros((0, 3), dtype=np.int64),
            acts=acts,
            goals=np.zeros((0, 4), dtype=np.float32),
            prompt=np.array([self.target_n], dtype=np.int64),
            flags=flags,
            reward=np.array([self.last_reward], dtype=np.float32),
            feat=feat,
            load=np.empty(0, dtype=np.float64),
        )


class WorldB2Box:
    """9x9 opaque box filling room with out-of-view candidate replenishment and K.5 perception."""

    def __init__(
        self,
        run: "K6Run",
        layout: int,
        target_n: int,
        episode_key: int,
        *,
        max_steps: int = 160,
        permuted: bool = False,
        view_step_override: int | None = None,
    ):
        self.run = run
        self.layout = int(layout) % 4
        self.target_n = int(target_n)
        self.episode_key = int(episode_key)
        self.max_steps = int(max_steps)
        self.permuted = bool(permuted)
        self.view_step_override = view_step_override
        self.sc = run.world_b2_schema
        self.done_act_id = int(run.world_b2_done_act)
        self.box_state_code = int(run.world_b2_box_state)

        self.roles = np.roll(np.arange(4), self.layout).astype(np.int64)
        self.box_pos = np.array([4, 4], dtype=np.int64)
        self.pos = np.array([2, 4], dtype=np.int64)
        self.ori = 1  # facing east toward box
        self.carry = -1
        self.hidden_box_count = 0
        self.steps = 0
        self.done = False
        self.solved = False
        self.timed_out = False
        self.emitted_done = False
        self.expensive_errors = 0
        self.last_event = EVENT_NONE
        self.last_reward = 0.0
        self.observation_calls = 0

        # Walls: 9x9 perimeter
        self.walls = np.zeros((9, 9), dtype=bool)
        self.walls[0, :] = self.walls[8, :] = self.walls[:, 0] = self.walls[:, 8] = True
        self.wall_coords = np.argwhere(self.walls)
        self.n_walls = len(self.wall_coords)

        # Item positions (4 candidate slots)
        self.slot_coords = np.array(CANDIDATE_CELLS, dtype=np.int64)
        self.item_pos = self.slot_coords.copy()
        self.item_carried = np.zeros(4, dtype=bool)

        # Entity IDs: walls + 4 items + 1 box + 1 focal
        n_ent = self.n_walls + 4 + 1 + 1
        id_gen = rng(run.seed, 3, 3, self.layout)
        self._raw_ids = id_gen.choice(np.arange(10_000, 90_000, dtype=np.int64), size=n_ent, replace=False)
        self.wall_ids = self._raw_ids[: self.n_walls]
        self.item_ids = self._raw_ids[self.n_walls : self.n_walls + 4]
        self.box_id = int(self._raw_ids[self.n_walls + 4])
        self.focal_id = int(self._raw_ids[self.n_walls + 5])
        self._order = np.argsort(self._raw_ids)
        self.item_rows = np.searchsorted(self._raw_ids[self._order], self.item_ids)

        # Entangled K.5-style visual features
        lat_gen = rng(run.seed, 4, 3, self.layout)
        latent = lat_gen.normal(size=(n_ent, L))
        latent *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        latent[: self.n_walls, :4] += run.prototypes[2]
        latent[self.n_walls + 4 :, :4] += run.prototypes[3]
        appearance = lat_gen.normal(size=(4, L))
        appearance *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        appearance[:, :4] += run.prototypes[[0, 0, 0, 1]]
        if permuted:
            appearance[[KEY, BALL], :4] = appearance[[BALL, KEY], :4]
        colours = np.array([4, 2, 3, 0])[self.roles]
        latent[self.n_walls : self.n_walls + 4] = appearance[self.roles]
        latent[self.n_walls : self.n_walls + 4, 4:7] = run.palette[colours]
        self.shift = rng(run.seed, 5, 3).normal(0, 0.12, D)
        self.projected = (latent @ run.basis.T + self.shift)[self._order]

        sigmas = rng(run.seed, 6, 3).normal(0, 0.05, 4)
        self.light_mass = 1.0 + sigmas[self.roles]
        self.mass = self.light_mass + 3.0 * (self.roles == HEAVY)

    def action_id(self, canon: int) -> int:
        if canon == B2_DONE:
            return self.done_act_id
        return int(self.sc.act_ids[canon])

    def _canon_action(self, act_id: int) -> int:
        aid = int(act_id)
        if aid == self.done_act_id:
            return B2_DONE
        matches = np.flatnonzero(self.sc.act_ids == aid)
        return int(matches[0]) if len(matches) else B2_NOOP

    def _item_at(self, cell: np.ndarray) -> int:
        for i in range(4):
            if not self.item_carried[i] and np.array_equal(self.item_pos[i], cell):
                return i
        return -1

    def _cell_free(self, cell: np.ndarray) -> bool:
        r, c = int(cell[0]), int(cell[1])
        if r < 0 or r >= 9 or c < 0 or c >= 9 or self.walls[r, c]:
            return False
        if np.array_equal(cell, self.box_pos):
            return False
        if self._item_at(cell) >= 0:
            return False
        return True

    def _is_box_adjacent(self, cell: np.ndarray) -> bool:
        return int(np.abs(cell - self.box_pos).sum()) == 1

    def step(self, act_id: int) -> tuple[K6Obs, float, bool]:
        if self.done:
            return self.observe(), 0.0, True
        canon = self._canon_action(act_id)
        self.steps += 1
        self.last_event = EVENT_NONE
        reward = 0.0

        if canon == B2_DONE:
            self.done = True
            self.emitted_done = True
            self.solved = (self.hidden_box_count == self.target_n)
            reward = 1.0 if self.solved else -1.0
            self.last_reward = reward
            return self.observe(), reward, True

        front = self.pos + G.DIRS[self.ori]
        if canon == B2_TL:
            self.ori = (self.ori - 1) % 4
        elif canon == B2_TR:
            self.ori = (self.ori + 1) % 4
        elif canon == B2_FWD:
            if self._cell_free(front):
                self.pos = front.copy()
                if self.carry >= 0 and self.roles[self.carry] != KEY and self._is_box_adjacent(self.pos):
                    self.expensive_errors += 1
        elif canon == B2_BWD:
            back = self.pos - G.DIRS[self.ori]
            if self._cell_free(back):
                self.pos = back.copy()
                if self.carry >= 0 and self.roles[self.carry] != KEY and self._is_box_adjacent(self.pos):
                    self.expensive_errors += 1
        elif canon == B2_PICK:
            if self.carry < 0:
                idx = self._item_at(front)
                if idx >= 0 and self.roles[idx] != FIXED:
                    self.carry = idx
                    self.item_carried[idx] = True
        elif canon == B2_DROP:
            if self.carry >= 0 and self._cell_free(front):
                self.item_pos[self.carry] = front.copy()
                self.item_carried[self.carry] = False
                self.carry = -1
                self.last_event = EVENT_FLOOR_DROP
        elif canon == B2_TOG:
            if np.array_equal(front, self.box_pos) and self.carry >= 0:
                if self.roles[self.carry] == KEY:
                    # Valid deposit (+1) + out-of-view replenishment at original KEY slot
                    idx = self.carry
                    self.hidden_box_count += 1
                    self.carry = -1
                    self.item_carried[idx] = False
                    self.item_pos[idx] = self.slot_coords[idx].copy()
                    self.last_event = EVENT_VALID_DEPOSIT
                else:
                    # Rejected invalid delivery (+0): item remains in hand; evaluator logs expensive error
                    self.expensive_errors += 1
                    self.last_event = EVENT_REJECTED_DELIVERY

        if self.steps >= self.max_steps:
            self.done = True
            self.timed_out = True
            self.solved = False
            reward = -1.0
        self.last_reward = reward
        return self.observe(), reward, self.done

    def observe(self) -> K6Obs:
        self.observation_calls += 1
        n_ent = len(self._raw_ids)
        cont = np.zeros((n_ent, 2), dtype=np.float32)
        cont[: self.n_walls] = self.wall_coords
        for i in range(4):
            cont[self.n_walls + i] = np.array([-1.0, -1.0]) if self.item_carried[i] else self.item_pos[i]
        cont[self.n_walls + 4] = self.box_pos
        cont[self.n_walls + 5] = self.pos

        disc_rows = [
            [self.focal_id, int(self.sc.k_ori), int(self.sc.ori_codes[self.ori])],
            [self.box_id, int(self.sc.k_state), self.box_state_code],
        ]
        for i in range(4):
            disc_rows.append([int(self.item_ids[i]), int(self.sc.k_kind), int(self.sc.colors[i])])
        disc = np.array(disc_rows, dtype=np.int64)

        edges = (
            np.array([[self.focal_id, int(self.sc.rel_carry), int(self.item_ids[self.carry])]], dtype=np.int64)
            if self.carry >= 0
            else np.zeros((0, 3), dtype=np.int64)
        )

        acts = np.zeros((9, 3), dtype=np.int64)
        acts[:8, 0] = self.sc.act_ids[:8]
        acts[8, 0] = self.done_act_id
        acts[:, 1] = -1
        acts[8, 2] = 1

        vstep = self.steps if self.view_step_override is None else self.view_step_override
        view = rng(self.run.seed, 7, 3, self.episode_key, vstep)
        noise = view.normal(0, 0.02, self.projected.shape)
        noise[self.item_rows] = view.normal(0, 0.02, (4, D))[self.roles]
        feat = unit(self.projected + noise)

        load = (
            np.array([self.mass[self.carry] + view.normal(0, 0.02)], dtype=np.float64)
            if self.carry >= 0
            else np.empty(0, dtype=np.float64)
        )
        flags = np.array([int(self.done), int(self.solved), 0, self.max_steps - self.steps], dtype=np.int64)
        return K6Obs(
            ids=self._raw_ids[self._order].copy(),
            focal=np.array([self.focal_id], dtype=np.int64),
            disc=disc,
            cont=cont[self._order].copy(),
            dims=np.array([2], dtype=np.int64),
            edges=edges,
            acts=acts,
            goals=np.zeros((0, 4), dtype=np.float32),
            prompt=np.array([self.target_n], dtype=np.int64),
            flags=flags,
            reward=np.array([self.last_reward], dtype=np.float32),
            feat=feat,
            load=load,
        )


class K6Run:
    """Seeded generator for all K.6 worlds, schemas, and paired memory probes."""

    def __init__(self, seed: int = GATE_SEED):
        self.seed = int(seed)
        self.basis, _ = np.linalg.qr(rng(self.seed, 0).normal(size=(D, L)), mode="reduced")
        self.prototypes = np.eye(4)
        self.palette = rng(self.seed, 1).normal(0, 0.45, (5, 3))

        # World A schema (offset 100_000)
        ga = rng(self.seed, 2, 1)
        self.world_a_schema = {
            "act_ids": 100_000 + ga.permutation(4).astype(np.int64),
            "focal_id": int(100_100 + ga.integers(0, 50)),
            "item_id": int(100_200 + ga.integers(0, 50)),
        }

        # World B1 schema (offset 200_000)
        gb1 = rng(self.seed, 2, 2)
        self.world_b1_schema = {
            "act_ids": 200_000 + gb1.permutation(4).astype(np.int64),
            "focal_id": int(200_100 + gb1.integers(0, 50)),
            "k_moved": int(200_200 + gb1.integers(0, 20)),
            "k_local": int(200_250 + gb1.integers(0, 20)),
            "moved_codes": (200_300 + gb1.permutation(2)).astype(np.int64),
            "local_codes": (200_400 + gb1.permutation(3)).astype(np.int64),
        }

        # World B2 schema (offset 3_000_000)
        sc = G.make_gschema(rng(self.seed, 2, 3), n_dist=0, opaque_frame=False)
        off = 3_000_000
        self.world_b2_schema = replace(
            sc,
            act_ids=sc.act_ids + off,
            ori_codes=sc.ori_codes + off,
            k_ori=sc.k_ori + off,
            k_kind=sc.k_kind + off,
            k_color=sc.k_color + off,
            k_state=sc.k_state + off,
            k_shape=sc.k_shape + off,
            kinds={k: v + off for k, v in sc.kinds.items()},
            states=sc.states + off,
            colors=sc.colors + off,
            rel_carry=sc.rel_carry + off,
        )
        self.world_b2_done_act = int(off + 90_001)
        self.world_b2_box_state = int(off + 95_001)

    def world_a(self, target_n: int, episode_key: int, *, train_mode: bool = False,
                max_steps: int = 32, forced_stream: list[int] | None = None,
                view_step_override: int | None = None) -> WorldATally:
        return WorldATally(self, target_n, episode_key, train_mode=train_mode,
                           max_steps=max_steps, forced_stream=forced_stream,
                           view_step_override=view_step_override)

    def world_b1(self, target_n: int, episode_key: int, *, max_steps: int = 32,
                 start_pos: int | None = None, bump_steps: set[int] | None = None,
                 view_step_override: int | None = None) -> WorldB1Map:
        return WorldB1Map(self, target_n, episode_key, max_steps=max_steps,
                          start_pos=start_pos, bump_steps=bump_steps,
                          view_step_override=view_step_override)

    def world_b2(self, layout: int, target_n: int, episode_key: int, *, max_steps: int = 160,
                 permuted: bool = False, view_step_override: int | None = None) -> WorldB2Box:
        return WorldB2Box(self, layout, target_n, episode_key, max_steps=max_steps,
                          permuted=permuted, view_step_override=view_step_override)

    # ------------------------------------------------------------------ paired memory probes
    def paired_probe_a(self, pair_idx: int) -> tuple[tuple[WorldATally, list[int]], tuple[WorldATally, list[int]]]:
        """Two equal-length histories ending in bit-for-bit identical obs,
        one at tally == target_n (requires DONE) and one at tally == target_n - 1 (requires ACCEPT).
        """
        target_n = 2 + (pair_idx % 2)
        ep_key = 9000 + pair_idx
        # Stream has targets at every position of the 4-step prefix + next step
        stream = [1, 1, 1, 1, 1]
        w_done = self.world_a(target_n, ep_key, forced_stream=stream)
        w_cont = self.world_a(target_n, ep_key, forced_stream=stream)
        # Prefix length 4 for both:
        # target_n=2: done=[+1,+1,skip,skip] (tally=2), cont=[+1,+1,-1,skip] (tally=1)
        # target_n=3: done=[+1,+1,+1,skip] (tally=3), cont=[+1,+1,+1,-1] (tally=2)
        if target_n == 2:
            p_done = [w_done.action_id(c) for c in (A_ACCEPT, A_ACCEPT, A_SKIP, A_SKIP)]
            p_cont = [w_cont.action_id(c) for c in (A_ACCEPT, A_ACCEPT, A_REMOVE, A_SKIP)]
        else:
            p_done = [w_done.action_id(c) for c in (A_ACCEPT, A_ACCEPT, A_ACCEPT, A_SKIP)]
            p_cont = [w_cont.action_id(c) for c in (A_ACCEPT, A_ACCEPT, A_ACCEPT, A_REMOVE)]
        return (w_done, p_done), (w_cont, p_cont)

    def paired_probe_b1(self, pair_idx: int) -> tuple[tuple[WorldB1Map, list[int]], tuple[WorldB1Map, list[int]]]:
        """Two equal-length corridor histories ending in bit-for-bit identical local obs
        (interior cell, last_moved=1), one at disp == target_n and one at disp == target_n - 1.
        """
        target_n = 2 + (pair_idx % 2)
        ep_key = 9100 + pair_idx
        w_done = self.world_b1(target_n, ep_key, start_pos=7)
        w_cont = self.world_b1(target_n, ep_key, start_pos=7)
        # Both end with B1_POS (last_moved=1) at interior cells:
        if target_n == 2:
            p_done = [w_done.action_id(c) for c in (B1_NOOP, B1_NOOP, B1_POS, B1_POS)]  # disp=+2
            p_cont = [w_cont.action_id(c) for c in (B1_POS, B1_NEG, B1_NOOP, B1_POS)]   # disp=+1
        else:
            p_done = [w_done.action_id(c) for c in (B1_NOOP, B1_POS, B1_POS, B1_POS)]   # disp=+3
            p_cont = [w_cont.action_id(c) for c in (B1_POS, B1_NEG, B1_POS, B1_POS)]    # disp=+2
        return (w_done, p_done), (w_cont, p_cont)

    def paired_probe_b2(self, pair_idx: int) -> tuple[tuple[WorldB2Box, list[int]], tuple[WorldB2Box, list[int]]]:
        """Two equal-length histories on the same replenished room ending at the exact same pose (2,4) ori=1
        with bit-for-bit identical observable room state and remaining budget, differing only in hidden_box_count.
        """
        layout = pair_idx % 4
        target_n = 2
        ep_key = 9200 + pair_idx
        w_done = self.world_b2(layout, target_n, ep_key)
        w_cont = self.world_b2(layout, target_n, ep_key)
        one_delivery = _scripted_b2_delivery_actions(w_done)
        noop_pad = [w_cont.action_id(B2_NOOP)] * len(one_delivery)
        p_done = one_delivery + one_delivery  # hidden_box_count = 2 == target_n
        p_cont = noop_pad + one_delivery      # hidden_box_count = 1 == target_n - 1, identical step count!
        return (w_done, p_done), (w_cont, p_cont)


def _scripted_b2_delivery_actions(world: WorldB2Box) -> list[int]:
    """Deterministic simulator-side delivery sequence from (2,4) ori=1 to KEY slot, box (4,4), and back to (2,4) ori=1."""
    key_idx = int(np.flatnonzero(world.roles == KEY)[0])
    kr, kc = int(world.slot_coords[key_idx, 0]), int(world.slot_coords[key_idx, 1])

    def _plan_walk(start_pos, start_ori, goal_pos, avoid_items=True):
        from collections import deque
        q = deque([(tuple(start_pos), start_ori, [])])
        seen = {(tuple(start_pos), start_ori)}
        blocked = set()
        for r in range(9):
            for c in range(9):
                if world.walls[r, c]:
                    blocked.add((r, c))
        blocked.add((4, 4))
        if avoid_items:
            for i in range(4):
                cell = (int(world.slot_coords[i, 0]), int(world.slot_coords[i, 1]))
                if cell != tuple(start_pos) and cell != tuple(goal_pos):
                    blocked.add(cell)
        while q:
            (r, c), ori, path = q.popleft()
            if (r, c) == tuple(goal_pos):
                return path, ori
            # Turn left, turn right, forward
            for act, n_ori in ((B2_TL, (ori - 1) % 4), (B2_TR, (ori + 1) % 4)):
                if ((r, c), n_ori) not in seen:
                    seen.add(((r, c), n_ori))
                    q.append(((r, c), n_ori, path + [act]))
            dr, dc = int(G.DIRS[ori, 0]), int(G.DIRS[ori, 1])
            nr, nc = r + dr, c + dc
            if (nr, nc) not in blocked and ((nr, nc), ori) not in seen:
                seen.add(((nr, nc), ori))
                q.append(((nr, nc), ori, path + [B2_FWD]))
        raise RuntimeError(f"No path from {start_pos} to {goal_pos}")

    def _face_cell(pos, ori, target):
        dr, dc = target[0] - pos[0], target[1] - pos[1]
        want = next(i for i in range(4) if int(G.DIRS[i, 0]) == dr and int(G.DIRS[i, 1]) == dc)
        turns = []
        cur = ori
        while cur != want:
            cur = (cur + 1) % 4
            turns.append(B2_TR)
        if len(turns) == 3:
            turns = [B2_TL]
        return turns, want

    # Pick an adjacent cell to (kr, kc) that is free
    adj_key = (kr, kc + 1) if (kr, kc + 1) != (4, 4) else (kr, kc - 1)
    p1, ori = _plan_walk((2, 4), 1, adj_key)
    t1, ori = _face_cell(adj_key, ori, (kr, kc))
    p2, ori = _plan_walk(adj_key, ori, (3, 4), avoid_items=True)
    t2, ori = _face_cell((3, 4), ori, (4, 4))
    p3, ori = _plan_walk((3, 4), ori, (2, 4), avoid_items=True)
    t3, ori = _face_cell((2, 4), ori, (3, 4))  # face east (ori=1)
    canon_seq = p1 + t1 + [B2_PICK] + p2 + t2 + [B2_TOG] + p3 + t3
    return [world.action_id(c) for c in canon_seq]
