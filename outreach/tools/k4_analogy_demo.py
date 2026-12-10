"""Portable presentation adapter for the G-K4-1 sequence (startup seed 791 by default).

The layouts and observation patch mirror the frozen gate. Scene labels, action
translations and read-only telemetry belong to this adapter, outside the agent.
"""
from __future__ import annotations

import dataclasses
import gzip
import json

import numpy as np

from experiments import phase_k3_worlds as worlds
from src.phase_k4_core import Config, PhaseK4Agent
from src.phase_k4_core import api, analogy

SEED = 791


def room(schema, rng, budget):
    """Mirror the gate's two-room fixture, including RNG consumption."""
    layout = worlds._room(9)
    layout.walls[1:-1, 4] = True
    row = int(rng.integers(2, 7))
    layout.walls[row, 4] = False
    layout.doors = [worlds.Door((4, row), worlds.LOCKED)]
    left = [(x, y) for x, y in worlds._free(layout, set()) if x < 4 and (x, y) != (3, row)]
    key, ball, start = [left[i] for i in rng.choice(len(left), size=3, replace=False)]
    layout.items = [worlds.Item("key", 0, key), worlds.Item("ball", 1, ball)]
    right = [(x, y) for x, y in worlds._free(layout, set()) if x > 4]
    layout.goal = right[int(rng.integers(len(right)))]
    world = worlds.GridWorld(layout, schema, start, int(rng.integers(4)), rng, 1)
    world.max_steps = budget
    return world


def source_schema(seed=SEED):
    return worlds.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)


def transfer_room(schema_a, seed=SEED):
    schema = worlds.make_gschema(np.random.default_rng([seed, 201]), n_dist=2, opaque_frame=False)
    world = room(schema, np.random.default_rng([seed, 202]), 128)
    x, y = map(int, world.pos)
    door_x, door_y = world.doors[0].pos
    left = [cell for cell in worlds._free(world.lay, set()) if cell[0] < door_x
            and cell not in ((x, y), (door_x - 1, door_y))]
    far = [cell for cell in left if abs(cell[0] - x) + abs(cell[1] - y) >= 2]
    candidates = sorted(far if len(far) >= 3 else left,
                        key=lambda cell: abs(cell[0] - door_x + 1) + abs(cell[1] - door_y))
    key, lookalike, ball = candidates[-1], candidates[0], candidates[1]
    world.items[0].pos, world.items[1].pos = key, ball
    world.lay.items = list(world.items)
    world.lay.objs = [worlds.Obj(0, 0, lookalike)]
    original_observe = world.observe

    def observe():
        observation = original_observe()
        cont = observation.cont
        rows = np.flatnonzero((cont[:, 1] > 0.5) & (np.rint(cont[:, 2]) == lookalike[0])
                              & (np.rint(cont[:, 3]) == lookalike[1]))
        if rows.size == 0:
            return observation
        tag = np.array([[int(cont[rows[0], 0]), schema_a.k_kind, schema_a.kinds["key"]]], dtype=np.int64)
        disc = np.concatenate([observation.disc, tag], axis=0)
        return dataclasses.replace(observation, disc=disc[np.lexsort((disc[:, 2], disc[:, 1], disc[:, 0]))])

    return world, observe


ACTION_NAMES = ("Turn left", "Turn right", "Move forward", "Move backward", "Try a pickup", "Put down",
                "Try the door", "Wait")


def record_episode(agent, world, observe, key_role=None):
    observation = observe()
    initial = api.perceive(*api.IO.encode(observation))
    candidates = [it.pos for it in world.items] + [ob.pos for ob in world.lay.objs]
    hashes_by_position = {tuple(initial.pos[e, :initial.d]): int(initial.ehash[e])
                          for e in range(initial.n) if e != initial.f and initial.haspos[e]}
    hashes = [hashes_by_position.get(world._rep(*cell)) for cell in candidates]
    positions = [world._rep(*cell) for cell in (world.items[0].pos, world.doors[0].pos)]
    object_ids = [int(initial.ids[np.flatnonzero(
        (initial.haspos > 0) & (np.arange(initial.n) != initial.f)
        & np.all(initial.pos[:, :initial.d] == pos, axis=1)
    )[0]]) for pos in positions] if key_role is not None else []

    def numeric_state(obs):
        roles = ("Agent", "Candidate", "Door")
        rows = [int(obs.focal[0])] + [int(np.searchsorted(obs.ids, entity_id)) for entity_id in object_ids]
        entities = []
        for label, row in zip(roles, rows):
            cont = obs.cont[obs.cont[:, 0] == row]
            entities.append(dict(label=label, row=row, id=int(obs.ids[row]),
                                 pos=cont[0, 2:4].astype(int).tolist() if cont.size else None,
                                 attrs=obs.disc[obs.disc[:, 0] == row, 1:].tolist()))
        return dict(entities=entities, edges=obs.edges.tolist())

    def snapshot(raw=None, action=None, target=None, changed=False):
        scores = None
        if key_role is not None:
            scores = []
            for h in hashes:
                p = agent._proto_index(agent.scope, h) if h is not None and agent.scope >= 0 else -1
                active = 0 <= p < agent.ana.n_protos and int(agent.ana.scope) == int(agent.scope)
                score = float(agent.ana.phi_post[p, key_role]) if active and agent.ana.gamma[p] > 0.0 else None
                scores.append(None if score is None else round(score, 6))
        return dict(pos=world.pos.tolist(), heading=world.ori, carry=world.carry,
                    items=[it.pos for it in world.items], doorOpen=world.doors[0].state == worlds.OPEN,
                    action=action, raw=raw, target=target, changed=bool(changed), scores=scores)

    agent.begin_episode()
    frames = [snapshot()]
    examples = {}
    opt_before = int(agent.stats[api.ST_OPT])
    v1_before = int(agent.core.v1_n[0])
    while not world.done():
        raw = int(agent.select(observation))
        action = world.canon_of_raw(raw)
        target = (world.pos + worlds.DIRS[world.ori]).tolist()
        before = (world.carry, world.doors[0].state)
        world.step(action)
        observed = observe()
        agent.observe(observed)
        if key_role is not None:
            event = None
            if action in (worlds.G_FWD, worlds.G_BWD) and frames[-1]["pos"] != world.pos.tolist():
                event = "move"
            elif action == worlds.G_PICK and before[0] < 0 and world.carry == 0:
                event = "pickup"
            elif action == worlds.G_TOG and before[1] != world.doors[0].state:
                event = "unlock"
            if event and event not in examples:
                examples[event] = dict(step=len(frames), raw=raw, before=numeric_state(observation),
                                       after=numeric_state(observed))
        observation = observed
        name = ACTION_NAMES[action] if 0 <= action < len(ACTION_NAMES) else "Try unfamiliar control"
        frames.append(snapshot(raw, name, target, before != (world.carry, world.doors[0].state)))
    solved = world.solved()
    contact_examples = len(agent.rows_y)
    agent.end_episode()
    return dict(walls=world.lay.walls.astype(int).tolist(), goal=world.lay.goal, door=world.doors[0].pos,
                decoy=world.lay.objs[0].pos if world.lay.objs else None,
                budget=world.max_steps, frames=frames, solved=solved, examples=examples,
                training=dict(contactRows=contact_examples, guardRows=int(agent.core.v1_n[0]) - v1_before,
                              optimizerSteps=int(agent.stats[api.ST_OPT]) - opt_before))


def run_demo(checkpoint, seed=SEED):
    agent = PhaseK4Agent(Config(seed=seed))
    agent.import_persistent_state(checkpoint)
    schema = source_schema(seed)
    first = room(schema, np.random.default_rng([seed, 104]), 48)
    familiar = record_episode(agent, first, first.observe)
    key_role = int(np.argmax(agent.bank.beta_hat()[:, analogy.B_ACQ]))
    new, observe = transfer_room(schema, seed)
    transfer = record_episode(agent, new, observe, key_role)
    last = room(schema, np.random.default_rng([seed, 105]), 64)
    revisit = record_episode(agent, last, last.observe)
    return dict(seed=seed, episodes=[familiar, transfer, revisit])


def run_json(checkpoint_path):
    with gzip.open(checkpoint_path, "rb") as checkpoint:
        return json.dumps(run_demo(checkpoint.read()), separators=(",", ":"))
