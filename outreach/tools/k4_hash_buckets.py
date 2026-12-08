"""Export the feature-hash buckets behind the K.4 page's seed-791 analogy example.

Builds the familiar and lookalike rooms exactly as the presentation adapter does,
reads each candidate object's numeric attribute pairs from one observation, and
applies K.4's own pair code and two-bucket signed hash. No agent is created and no
model state is read. Work is linear in the number of attribute pairs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from outreach.tools import k4_analogy_demo as demo
from src.phase_k4_core.state import F_HASH, hash_buckets, pair_code_v

OUT = Path(__file__).resolve().parents[2] / "outreach" / "site" / "phase-k4" / "hash-buckets.json"


def objects(observation, cells):
    cont, disc = observation.cont, observation.disc
    out = []
    for label, cell in cells:
        rows = np.flatnonzero((cont[:, 1] > 0.5) & (np.rint(cont[:, 2]) == cell[0])
                              & (np.rint(cont[:, 3]) == cell[1]))
        row = int(cont[rows[0], 0])
        pairs = disc[disc[:, 0] == row, 1:]
        codes = pair_code_v(pairs[:, 0], pairs[:, 1])
        b1, s1, b2, s2 = hash_buckets(codes)
        out.append(dict(label=label, attrs=[
            dict(key=int(k), value=int(v), buckets=[[int(a), int(np.sign(sa))], [int(b), int(np.sign(sb))]])
            for (k, v), a, sa, b, sb in zip(pairs.tolist(), b1, s1, b2, s2)]))
    return out


def main():
    schema = demo.source_schema()
    familiar = demo.room(schema, np.random.default_rng([demo.SEED, 104]), 48)
    source = objects(familiar.observe(), [("Familiar key", familiar.items[0].pos),
                                          ("Familiar ball", familiar.items[1].pos)])
    world, observe = demo.transfer_room(schema)
    transfer = objects(observe(), [("Teal diamond", world.items[0].pos),
                                   ("Purple ball", world.items[1].pos),
                                   ("Key lookalike", world.lay.objs[0].pos)])
    OUT.write_text(json.dumps(dict(seed=demo.SEED, buckets=F_HASH, objects=source + transfer),
                              separators=(",", ":")) + "\n")
    for entry in source + transfer:
        print(entry["label"], [a["buckets"] for a in entry["attrs"]])


if __name__ == "__main__":
    main()
