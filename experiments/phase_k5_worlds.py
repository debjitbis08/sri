"""Opt-in numerical perception at the Family G simulator boundary."""

from dataclasses import dataclass, replace

import numpy as np

from experiments import phase_k3_worlds as G
from experiments.phase_kdyna_gates import _two_room_fast

SEED = 791
KEY, FIXED, HEAVY, BALL = range(4)
CANDIDATE_CELLS = ((1, 2), (3, 2), (1, 6), (3, 6))
D, L = 32, 10


def rng(seed, *stream):
    return np.random.default_rng([seed, 5, *stream])


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


@dataclass
class PerceptionObs(G.Obs):
    feat: np.ndarray
    load: np.ndarray


class PerceptionGrid(G.GridWorld):
    """K.5 adapter. The only agent-facing entry point is observe()."""

    def __init__(self, lay, schema, start, ori, identifiers, budget, *,
                 run, domain, roles, colours, transfer=False, permuted=False):
        super().__init__(lay, schema, start, ori, identifiers, budget)
        self.run = run
        self.domain = domain
        self.roles = np.asarray(roles, dtype=np.int64)
        self.transfer = transfer
        self.load_mode = 0
        self.observation_calls = 0
        self.item_ids = self._ids[int(lay.walls.sum()):][:len(self.items)].copy()
        generator = rng(run.seed, 4, domain)
        n = int(lay.walls.sum()) + len(self.items) + len(self.doors) + 2
        structural = int(lay.walls.sum())
        latent = generator.normal(size=(n, L))
        latent *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        latent[:structural, :4] += run.prototypes[2]
        latent[structural + len(self.items):, :4] += run.prototypes[3]
        appearance = generator.normal(size=(4, L))
        appearance *= np.array([0.04] * 4 + [0.45] * 3 + [0.20] * 2 + [0.15])
        appearance[:, :4] += run.prototypes[[0, 0, 0, 1]]
        if permuted:
            appearance[[KEY, BALL], :4] = appearance[[BALL, KEY], :4]
        latent[structural:structural + len(self.items)] = appearance[self.roles]
        latent[structural:structural + len(self.items), 4:7] = run.palette[colours]
        self.shift = rng(run.seed, 5, domain).normal(0, 0.12, D)
        order = np.argsort(self._ids[:n])
        self.projected = (latent @ run.basis.T + self.shift)[order]
        sigmas = rng(run.seed, 6, domain).normal(0, 0.05, 4)
        self.light_mass = 1 + sigmas[self.roles]
        self.mass = self.light_mass + 3 * (self.roles == HEAVY)
        self.item_rows = np.searchsorted(self._ids[:n][order], self.item_ids)

    def item_attrs(self, item):
        if not self.transfer:
            return super().item_attrs(item)
        # The opaque colour field serves as a slot code here. It stays paired
        # with location and identity when roles rotate.
        return [(self.sc.k_kind, int(self.sc.colors[item.color]))]

    def step(self, action):
        if action == G.G_PICK:
            target = self.item_at(self.pos + G.DIRS[self.ori])
            if target >= 0 and self.roles[target] == FIXED:
                action = G.G_NOOP
        return super().step(action)

    def observe(self):
        base = super().observe()
        self.observation_calls += 1
        # Candidate viewpoint draws rotate with the semantic appearance, while
        # other rows retain slot-aligned noise.
        view = rng(self.run.seed, 7, self.domain, self.steps)
        noise = view.normal(0, 0.02, self.projected.shape)
        noise[self.item_rows] = view.normal(0, 0.02, (4, D))[self.roles]
        load = np.empty(0)
        if self.carry >= 0 and self.load_mode != 1:
            masses = self.light_mass if self.load_mode == 2 else self.mass
            load = np.array([masses[self.carry] + view.normal(0, 0.02)])
        return PerceptionObs(**vars(base), feat=unit(self.projected + noise), load=load)


class PerceptionRun:
    def __init__(self, seed=SEED):
        self.seed = seed
        self.basis, _ = np.linalg.qr(rng(seed, 0).normal(size=(D, L)), mode="reduced")
        self.prototypes = np.eye(4)
        self.palette = rng(seed, 1).normal(0, 0.45, (5, 3))
        self.familiar_schema = G.make_gschema(rng(seed, 2, 0), n_dist=0, opaque_frame=False)
        sc = G.make_gschema(rng(seed, 2, 1), n_dist=2, opaque_frame=False)
        offset = 2_000_000
        self.transfer_schema = replace(
            sc, act_ids=sc.act_ids + offset, ori_codes=sc.ori_codes + offset,
            k_ori=sc.k_ori + offset, k_kind=sc.k_kind + offset, k_color=sc.k_color + offset,
            k_state=sc.k_state + offset, k_shape=sc.k_shape + offset,
            kinds={key: val + offset for key, val in sc.kinds.items()},
            states=sc.states + offset, colors=sc.colors + offset, rel_carry=sc.rel_carry + offset)

    def familiar(self, index):
        base = _two_room_fast(self.familiar_schema, rng(self.seed, 3, index, 0), max_steps=64)
        for item in base.lay.items:
            item.color = index
        return PerceptionGrid(base.lay, base.sc, tuple(base.pos), base.ori,
                              rng(self.seed, 3, index, 1), 64,
                              run=self, domain=index, roles=[KEY, BALL], colours=[index, index])

    def transfer(self, layout, *, permuted=False):
        roles = np.roll(np.arange(4), layout)
        lay = G._room(9)
        lay.walls[1:8, 4] = True
        lay.walls[4, 4] = False
        lay.doors = [G.Door((4, 4), G.LOCKED)]
        lay.goal = (6, 4)
        lay.items = [G.Item("key" if role == KEY else "ball", slot, cell)
                     for slot, (role, cell) in enumerate(zip(roles, CANDIDATE_CELLS))]
        return PerceptionGrid(lay, self.transfer_schema, (2, 4), 1,
                              rng(self.seed, 3, 4), 128, run=self, domain=4,
                              roles=roles, colours=np.array([4, 2, 3, 0])[roles],
                              transfer=True, permuted=permuted)

    def transfer_calibration(self):
        lay = G._room(9)
        lay.doors = []
        lay.goal = (7, 7)
        lay.items = [G.Item("ball", 0, (4, 3))]
        world = PerceptionGrid(lay, self.transfer_schema, (4, 4), 0,
                               rng(self.seed, 3, 5), 64, run=self, domain=5,
                               roles=[BALL], colours=[0], transfer=True)
        world.load_mode = 1
        return world
