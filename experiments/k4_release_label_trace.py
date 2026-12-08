"""Provenance of the EF_DROP (release) labels at the first differing decision of the R1a regression (gate seed 791 only).
See docs/phase-k4-release-filter-repair.md. Read-only: no core edits; seeds 801-810 untouched.

Replays the gate-seed R1a fixture (S1 teaching, R1a episode 0, then episode 1) through the normal agent entry point and
stops at every step where the agent carries an item and the context types some action as the carried prototype's
release. For each such (action, carried prototype) label it prints the evidence the context builder had:
  - local causal context of (action, carried-prototype hash) in this scope: counts (successes, failures) and effect;
  - whether the action has any locally observed release (a context with an EF_DROP effect and a success) in the scope;
  - the entity-analogy prediction inputs: expected_beta B_DROP / B_ACQ of the prototype, whether the action is an
    unbound unary verb, whether a unary acquire verb is bound, whether some unary verb is already bound to EF_DROP;
  - whether the (action, empty partner, carried prototype) key was attempted this episode.

  python experiments/k4_release_label_trace.py [max_steps]
"""

from __future__ import annotations

import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])

import numpy as np  # noqa: E402


def _bound(ag, s: int, na: int, CA) -> np.ndarray:
    """Effect each raw action is locally bound to in scope s (as _analogy_ix_rules computes a_eff)."""
    cz = ag.cz
    a_eff = np.zeros(na, dtype=np.int64)
    for ci in cz.scope_contexts(s).tolist():
        ca = int(cz.cx_meta[ci, 1])
        if 0 <= ca < na and cz.counts(ci)[0] > 0:
            a_eff[ca] = int(cz.effect(ci)[0])
    return a_eff


def main() -> None:
    from experiments import phase_k3_worlds as WD
    from experiments import phase_k4_gates as G
    from src.phase_k4_core import analogy as AN
    from src.phase_k4_core import causal as CA
    from src.phase_k4_core import planner as PL
    t_max = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    seed = G.GATE_SEED
    sch = WD.stage_schemas(seed)
    ag = G._agent(seed)
    G._teach_s1(ag, seed)
    G._run_ep(ag, G._episode_world_fast(seed, "R1a", 0, sch))
    w = G._episode_world_fast(seed, "R1a", 1, sch)
    ag.begin_episode()
    t = 0
    while not w.done() and t <= t_max:
        raw = ag.select(w.observe())
        canon = int(w.canon_of_raw(raw))
        ctx, nd, s = ag.ctx, ag._nd_cur, int(ag.scope)
        car = int(nd[2][0]) if nd is not None else -1
        if ctx is not None and car >= 0:
            na = int(ctx.na)
            kc = int(nd[3][0, car])
            raw_acts = ag.pre[3].raw_acts
            canon_of = [int(w.canon_of_raw(int(raw_acts[a]))) for a in range(na)]
            labels = [a for a in range(na) if int(ctx.ix_type[a, kc]) == CA.EF_DROP]
            a_eff = _bound(ag, s, na, CA)
            p = ag.pre[3]
            unary = np.array([not ((a < p.arity.size and int(p.arity[a]) == 2) or int(ctx.part[a]) >= 0)
                              for a in range(na)], dtype=bool)
            eb = ag.ana.expected_beta(kc, ag.bank) if ag.ana is not None and 0 < kc < ag.ana.n_protos else None
            _, pkey, _ = ag._p_table(s)
            h = int(pkey[kc])
            front = w.pos + WD.DIRS[w.ori]
            print(f"t={t} canon={canon} ctl={int(ag.ctl)} carry_proto={kc} front_door={int(w.door_at(front))} "
                  f"release-labelled actions (a: canon)={[(a, canon_of[a]) for a in labels]}")
            print(f"   a_eff (locally bound effect per action, 0 none 1 acq 2 drop 3 set)={a_eff.tolist()} "
                  f"unary={unary.astype(int).tolist()} has_acq_u={bool(np.any((a_eff == CA.EF_ACQUIRE) & unary))} "
                  f"drop_bound_u={bool(np.any((a_eff == CA.EF_DROP) & unary))}")
            if eb is not None:
                print(f"   expected_beta[k={kc}]: B_DROP={float(eb[AN.B_DROP]):.3f} B_ACQ={float(eb[AN.B_ACQ]):.3f} "
                      f"B_V1={float(eb[AN.B_V1]):.3f}")
            for a in labels:
                i = ag.cz.find(s, a, h)
                cnt = tuple(int(x) for x in ag.cz.counts(i)) if i >= 0 else None
                eff = int(ag.cz.effect(i)[0]) if i >= 0 and cnt and sum(cnt) > 0 else None
                fk = int(PL.ix_key(np.array([a]), np.array([0]), np.array([kc + 1]))[0])
                tried = bool(np.any(ag.ix_tried == fk))
                src = ("local rule (observed context)" if eff == CA.EF_DROP else
                       "analogy prediction: unbound unary verb" if a_eff[a] == CA.EF_NONE and unary[a] else
                       "analogy: action locally bound to EF_DROP" if a_eff[a] == CA.EF_DROP else "other")
                print(f"   a={a} canon={canon_of[a]}: local ctx(a, key) counts={cnt} effect={eff} "
                      f"action locally bound={int(a_eff[a])} release-key tried this ep={tried} -> source: {src}")
        w.step(canon)
        ag.observe(w.observe())
        t += 1
    ag.end_episode()


if __name__ == "__main__":
    main()
