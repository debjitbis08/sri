"""Development diagnostic (gate seed 791 only): rebuilds the startup-gate fixtures exactly as run_all_gates does and
runs one named gate, printing its record (and a full traceback on a crash). Never a substitute for the full gate run."""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np

from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_k4_gates as G


def main() -> None:
    name = sys.argv[1]
    seed = G.GATE_SEED
    ag_s1 = G._agent(seed)
    G._teach_s1(ag_s1, seed)
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    r1a_blob = b""
    if name in ("G-K4-3", "G-K4-6"):
        sch = WD.stage_schemas(seed)
        ag_r1a = G._agent(seed)
        ag_r1a.import_persistent_state(s1_blob)
        for ep in (0, 1, 2, 4):
            G._run_ep(ag_r1a, G._episode_world_fast(seed, "R1a", ep, sch))
        r1a_blob = ag_r1a.export_persistent_state()
    table = {"G-K4-1": (G.gate_k4_1, (her_blob, sc_a)), "G-K4-2": (G.gate_k4_2, (her_blob, sc_a)),
             "G-K4-3": (G.gate_k4_3, (r1a_blob,)), "G-K4-4": (G.gate_k4_4, (her_blob, sc_a)),
             "G-K4-5": (G.gate_k4_5, (her_blob, sc_a)), "G-K4-6": (G.gate_k4_6, (r1a_blob,))}
    fn, args = table[name]
    try:
        print(json.dumps(fn(seed, *args), default=str, indent=1)[:6000])
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
