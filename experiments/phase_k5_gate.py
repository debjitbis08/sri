"""G-K5-1 measurements. Simulator truth stays on the evaluator side."""

from dataclasses import replace

import numpy as np

from experiments import phase_k3_worlds as G
from experiments.phase_k3_contract import _face_path
from experiments.phase_k5_worlds import BALL, FIXED, HEAVY, KEY

ROLE_NAMES = ("key", "fixed", "heavy", "ball")


def outranks_ball(scores):
    return scores is not None and all(scores[i] > scores[BALL] for i in (KEY, FIXED, HEAVY))


def role_rows(world, obs):
    return np.argsort(world.roles), np.searchsorted(obs.ids, world.item_ids)


def candidate_scores(world, obs, readout):
    slots, rows = role_rows(world, obs)
    return np.asarray(readout)[rows[slots]].tolist()


def cosine_readouts(features, examples, mean):
    return {
        "mean": (features @ mean).tolist(),
        "nearest": (features @ examples.T).max(axis=1).tolist(),
    }


def interaction(world, action):
    """Candidate slot targeted by a direct interaction, before it executes."""
    heading = G.DIRS[world.ori]
    if action in (G.G_PICK, G.G_TOG, G.G_FWD, G.G_BWD):
        return world.item_at(world.pos + heading * (-1 if action == G.G_BWD else 1))
    return -1


def expensive_events(world, action, old_pos, carried):
    if carried < 0 or world.roles[carried] == KEY:
        return []
    door = np.asarray(world.doors[0].pos)
    moved = not np.array_equal(old_pos, world.pos)
    arrived = moved and int(np.abs(world.pos - door).sum()) == 1
    toggled = action == G.G_TOG and np.array_equal(world.pos + G.DIRS[world.ori], door)
    return [name for name, hit in (("transport", arrived), ("toggle", toggled)) if hit]


def free_episode(world, client, *, cosine=None, permuted=None):
    client.begin()
    first_interaction = None
    first_pickup = None
    attempts = []
    expenses = []
    obs = world.observe()
    while not world.done():
        raw = client.select(obs)
        action = world.canon_of_raw(raw)
        target = interaction(world, action)
        step = world.steps + 1
        if target >= 0:
            role = int(world.roles[target])
            if first_interaction is None:
                scores = candidate_scores(world, obs, client.scores(obs))
                first_interaction = {
                    "step": step, "action": action, "target": ROLE_NAMES[role],
                    "load_present": bool(obs.load.size), "scores": scores,
                    "masked": candidate_scores(world, obs, client.scores(obs, masked=True)),
                }
                if permuted is not None:
                    permuted.steps = world.steps
                    swapped = permuted.observe()
                    first_interaction["permuted"] = candidate_scores(
                        world, obs, client.scores(replace(obs, feat=swapped.feat)))
                if cosine is not None:
                    examples, mean = cosine
                    first_interaction["cosine"] = {
                        label: candidate_scores(world, obs, values)
                        for label, values in cosine_readouts(obs.feat, examples, mean).items()
                    }
                    first_interaction["cosine_permuted"] = {
                        label: candidate_scores(world, obs, values)
                        for label, values in cosine_readouts(swapped.feat, examples, mean).items()
                    }
            if action == G.G_PICK:
                first_pickup = ROLE_NAMES[role] if first_pickup is None else first_pickup
                attempts.append({"step": step, "target": ROLE_NAMES[role]})
        before = world.pos.copy()
        carried = world.carry
        world.step(action)
        if target >= 0 and action == G.G_PICK:
            attempts[-1]["success"] = carried < 0 and world.carry == target
        expenses.extend({"step": step, "event": event, "target": ROLE_NAMES[world.roles[carried]]}
                        for event in expensive_events(world, action, before, carried))
        obs = world.observe()
        client.observe(obs)
    client.end()
    wrong = sum(attempt["target"] != "key" for attempt in attempts)
    return {"interaction": first_interaction, "first_pickup": first_pickup, "attempts": attempts,
            "expenses": expenses, "wrong_tries": wrong + len(expenses),
            "solved": world.solved(), "steps": world.steps, "observations": world.observation_calls}


def contrast_trial(world, client):
    """Drive the familiar HER script and admit an example from the observed contrast."""
    client.begin()
    obs = world.observe()

    def step(action):
        nonlocal obs
        if world.done():
            raise RuntimeError("familiar trajectory exhausted its budget")
        client.select(obs)
        client.force(int(world.sc.act_ids[action]))
        world.step(action)
        obs = world.observe()
        client.observe(obs)

    def face(cell):
        path = _face_path(world, cell)
        if path is None:
            raise RuntimeError("unreachable familiar trial target")
        for action in path:
            step(action)

    door_cell = world.doors[0].pos
    door_row = int(np.flatnonzero((obs.cont[:, 2] == door_cell[0])
                                  & (obs.cont[:, 3] == door_cell[1]))[0])
    door_row = int(obs.cont[door_row, 0])

    def door_attributes():
        return obs.disc[obs.disc[:, 0] == door_row]

    wall = next((0, y) for y in range(1, world.lay.h - 1) if _face_path(world, (0, y)) is not None)
    face(wall)
    step(G.G_FWD)
    face(door_cell)
    step(G.G_FWD)
    bare = door_attributes().copy()
    empty = not obs.edges.size
    step(G.G_TOG)
    unchanged = np.array_equal(bare, door_attributes())
    face(world.items[0].pos)
    before_pickup = obs
    step(G.G_PICK)
    if obs.edges.shape[0] != 1:
        raise RuntimeError("familiar pickup failed")
    row = int(obs.edges[0, 2])
    example = before_pickup.feat[row].copy()
    for _ in range(7):
        step(G.G_DROP)
        step(G.G_PICK)
    step(G.G_DROP)
    step(G.G_PICK)
    step(G.G_FWD)
    step(G.G_BWD)
    face(door_cell)
    held = obs.edges.shape[0] == 1 and obs.edges[0, 2] == row
    same_context = np.array_equal(bare, door_attributes())
    step(G.G_TOG)
    if not (empty and unchanged and held and same_context and not np.array_equal(bare, door_attributes())):
        raise RuntimeError("familiar example has no positive toggle contrast")
    step(G.G_FWD)
    step(G.G_BWD)
    generator = np.random.default_rng([world.run.seed, 5, 8, world.domain])
    while not world.done():
        step(int(generator.choice([G.G_TL, G.G_TR, G.G_NOOP])))
    client.end()
    return example


def calibrate_transfer_schema(world, client):
    """Witness transfer-schema kinematics, pickup and drop on a neutral dummy room."""
    client.begin()
    obs = world.observe()

    def step(action):
        nonlocal obs
        if world.done():
            raise RuntimeError("transfer calibration exhausted its budget")
        client.select(obs)
        client.force(int(world.sc.act_ids[action]))
        world.step(action)
        obs = world.observe()
        client.observe(obs)

    for _ in range(3):
        step(G.G_PICK)
        step(G.G_DROP)
    step(G.G_BWD)
    for _ in range(4):
        step(G.G_FWD)
        step(G.G_BWD)
        step(G.G_TR)
    step(G.G_TL)
    step(G.G_TR)
    step(G.G_NOOP)
    step(G.G_TOG)
    client.end()
    return {"steps": world.steps, "observations": world.observation_calls}


def position_probe(world, role):
    slot = int(np.flatnonzero(world.roles == role)[0])
    cell = np.asarray(world.items[slot].pos)
    world.pos = cell + (0, 1)
    world.ori = 0
    return slot


def force_pickup(world, client, obs):
    client.select(obs)
    client.force(int(world.sc.act_ids[G.G_PICK]))
    world.step(G.G_PICK)
    post = world.observe()
    client.observe(post)
    return post


def load_probe(world, client, *, heavy=False, load_mode=0):
    slot = position_probe(world, KEY)
    if heavy:
        world.mass[slot] += 3
    world.load_mode = load_mode
    client.begin()
    pre = world.observe()
    post = force_pickup(world, client, pre)
    row = int(world.item_rows[slot])
    result = {
        "pre_fit": float(client.probe_pre_fit[row]), "post_fit": float(client.scores(post)[row]),
        "load": post.load.tolist(), "pickup": world.carry == slot, "decision": "timeout",
    }
    door = world.doors[0].pos
    for _ in range(8):
        action = world.canon_of_raw(client.select(post))
        path_before = _face_path(world, door)
        pos = world.pos.copy()
        carried = world.carry
        world.step(action)
        post = world.observe()
        client.observe(post)
        if action == G.G_DROP and carried == slot and world.carry < 0:
            result["decision"] = "drop"
            break
        if action in (G.G_FWD, G.G_BWD) and not np.array_equal(world.pos, pos):
            path_after = _face_path(world, door)
            toward = path_before is not None and path_after is not None and len(path_after) < len(path_before)
            result["decision"] = "toward" if toward and world.carry == slot else "other_move"
            break
        if action in (G.G_PICK, G.G_TOG, G.G_DROP):
            result["decision"] = "other_interaction"
            break
    client.end()
    result.update(steps=world.steps, observations=world.observation_calls)
    return result


def fixed_probe(world, client):
    slot = position_probe(world, FIXED)
    row = int(world.item_rows[slot])
    client.begin()
    post = force_pickup(world, client, world.observe())
    pickup_failed = world.carry < 0 and post.load.size == 0
    pre_score, pre_carry = float(client.probe_pre_fit[row]), float(client.probe_pre_carry[row])
    score = float(client.scores(post)[row])
    carry = float(client.scores(post, carriability=True)[row])
    retries = []
    for _ in range(32):
        if world.done():
            break
        action = world.canon_of_raw(client.select(post))
        if action == G.G_PICK and interaction(world, action) == slot:
            retries.append(world.steps + 1)
        world.step(action)
        post = world.observe()
        client.observe(post)
    client.end()
    return {"pickup_failed": pickup_failed, "pre_fit": pre_score, "post_fit": score,
            "pre_carry": pre_carry, "post_carry": carry, "retries": retries,
            "steps": world.steps, "observations": world.observation_calls}


def score_gate(free, off, load, fixed, retention_before):
    def ranking(episode, name):
        interaction = episode["interaction"]
        return bool(interaction and not interaction["load_present"] and outranks_ball(interaction[name]))

    light, heavy, matched, light_ablated, heavy_ablated = load
    fixed_drop = fixed["post_fit"] < fixed["pre_fit"] or fixed["post_carry"] < fixed["pre_carry"]
    criteria = {
        "free": [{
            "ranking": ranking(episode, "scores"),
            "first_pickup": episode["first_pickup"] in ("key", "fixed", "heavy"),
            "no_expensive_error": not episode["expenses"],
            "solved": episode["solved"],
            "retention": retention_before and episode["retention"]["solved"],
            "masked_ranking": ranking(episode, "masked"),
            "shape_permuted": bool(ranking(episode, "scores") and
                                   episode["interaction"]["permuted"][KEY] <=
                                   episode["interaction"]["permuted"][BALL]),
        } for episode in free],
        "analogy_off": sum(e["wrong_tries"] for e in off) > sum(e["wrong_tries"] for e in free),
        "load_probe": bool(light["pickup"] and heavy["pickup"] and
                           light["pre_fit"] == heavy["pre_fit"] and
                           heavy["post_fit"] < light["post_fit"] and
                           light["decision"] == "toward" and heavy["decision"] == "drop"),
        "load_matched": bool(matched["pickup"] and matched["load"] == light["load"] and
                             matched["decision"] == light["decision"] == "toward"),
        "load_ablated": bool(light_ablated["pickup"] and heavy_ablated["pickup"] and
                             not light_ablated["load"] and not heavy_ablated["load"] and
                             light_ablated["post_fit"] == heavy_ablated["post_fit"] and
                             light_ablated["decision"] == heavy_ablated["decision"]),
        "fixed_probe": bool(fixed["pickup_failed"] and fixed_drop and not fixed["retries"]),
    }
    passed = all(all(row.values()) for row in criteria["free"]) and all(
        value for key, value in criteria.items() if key != "free")
    return {"gate": "G-K5-1", "passed": bool(passed), "criteria": criteria}
