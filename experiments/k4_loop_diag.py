"""Development diagnostic (gate seed 791 only): replays the G-K4-4 22-step detour episode with the full K.4 agent
and prints, per step, the executed controller, world carry / pickups, and the root option table of the goal search
(kind, first action, Q^L, Q^U, outcome probabilities)."""

from __future__ import annotations

import numpy as np

from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_k4_gates as G
from experiments import phase_k4_step_a as STEPA

SEED = 791
KIND = ("GOAL", "NAV", "WAIT", "PUSH", "DROP", "IX")


def main() -> None:
    ag_s1 = G._agent(SEED)
    G._teach_s1(ag_s1, SEED)
    sc_a = WD.make_gschema(np.random.default_rng([SEED, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([SEED, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([SEED, 103, t]), True, 64)
    blob = ag_s1.export_persistent_state()
    ag = G._agent(SEED, n_brtdp=32)
    ag.import_persistent_state(blob)
    w, _ = G._detour22(sc_a, SEED)
    print("start", w.pos.tolist(), "ori", int(w.ori), "key", w.items[0].pos, "door", w.doors[0].pos, "goal", w.lay.goal)
    ag.begin_episode()
    for step in range(30):
        if w.done():
            break
        raw = ag.select(w.observe())
        a = w.canon_of_raw(raw)
        pb = ag.brtdp
        opts = []
        if pb.n_node > 0 and int(pb.o_n[0]) > 0:
            b = int(pb.o_base[0])
            qL, qU = pb.root_q()
            for k in range(int(pb.o_n[0])):
                o = b + k
                opts.append((KIND[int(pb.o_kind[o])], int(pb.o_first[o]), round(float(qL[k]), 2), round(float(qU[k]), 2),
                             [round(float(x), 3) for x in pb.o_p[o, : int(pb.o_nout[o])]],
                             [int(x) for x in pb.o_tau[o, : int(pb.o_nout[o])]]))
        print(f"t={step} ctl={STEPA.CT_NAMES[int(ag.ctl)]} canon={a} pos={w.pos.tolist()} ori={int(w.ori)} "
              f"carry={int(w.carry)} b_ep={pb.b_ep} cert={int(pb.certified)} n_opts={len(opts)} "
              f"by_kind={ {k: sum(1 for x in opts if x[0] == k) for k in KIND} } "
              f"root_complete={int(pb.complete[0]) if pb.n_node > 0 else -1} opts={opts[:4]}")
        if step == 9 and pb.memo_n > 0:
            for mi in range(pb.memo_n):
                wv = pb.memo_w[mi]
                if wv is not None and wv.n_opt and int((wv.kind == 4).sum()) > 2:
                    print("  memo", mi, "kind", wv.kind.tolist(), "kp", wv.kp.tolist(), "a", wv.a.tolist(),
                          "tau", wv.tau.tolist())
                    break
        w.step(a)
        ag.observe(w.observe())
    ag.end_episode()


if __name__ == "__main__":
    main()
