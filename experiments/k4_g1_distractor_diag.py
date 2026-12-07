"""Development diagnostic (gate seed 791 only, read-only): runs G-K4-1 exactly as the gate does and, at the end of
each episode of the gate's agent, prints every observed prototype's behaviour counts and concept posterior, so the
distractor posterior can be traced to the evidence that produced it. No core or gate edits."""

from __future__ import annotations

import numpy as np

from experiments import phase_k3_worlds as WD
from experiments import phase_k3_contract as K3R
from experiments import phase_k4_gates as G
from src.phase_k4_core import analogy as AN

FEAT = ("BLOCKS", "MOVES", "ACQ", "DROP", "MUT", "V1", "V2", "TERM")


def main() -> None:
    seed = G.GATE_SEED
    ag_s1 = G._agent(seed)
    G._teach_s1(ag_s1, seed)
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    base_agent = G._agent
    held = []

    def agent_hook(sd):
        ag = base_agent(sd)
        held.append(ag)
        orig_end = ag.end_episode
        n_ep = [0]

        def end_hook():
            n_ep[0] += 1
            r_n = ag.bank.count()
            print(f"--- end of episode {n_ep[0]} (concepts {r_n})")
            bh = ag.bank.beta_hat()
            for r in range(r_n):
                print(f"  concept {r}: beta_hat", np.round(bh[r], 3).tolist())
            for p in range(1, ag.ana.n_protos):
                if float(ag.ana.n_obs[p].sum()) <= 0.0:
                    continue
                k = {FEAT[f]: (float(ag.ana.k_obs[p, f]), float(ag.ana.n_obs[p, f]))
                     for f in range(AN.F_BETA) if ag.ana.n_obs[p, f] > 0}
                print(f"  proto {p}: k/n {k} phi_post {np.round(ag.ana.phi_post[p, :r_n], 4).tolist()}"
                      f" miss {ag.ana._miss(p, ag.bank, r_n).tolist()} S_contra"
                      f" {np.round(ag.ana.S_contra[p, :r_n], 2).tolist()}")
            return orig_end()

        ag.end_episode = end_hook
        return ag

    G._agent = agent_hook
    rec = G.gate_k4_1(seed, her_blob, sc_a)
    print({k: rec[k] for k in ("passed", "key_r", "door_r", "best_r_b", "distractor_post_min")})


if __name__ == "__main__":
    main()
