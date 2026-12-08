"""Pre-fix / post-fix step trace on gate seed 791 for the R1a regression diagnosis (docs/phase-k4-r1a-regression-diagnosis.md).

Development diagnostic only (gate seed 791; seeds 801-810 untouched; no core edits). The code under test is chosen by
the K4_ROOT environment variable: a checkout of 58cb675 (pre-fix core e54ef874...) or a2e7267 (post-fix core 42bad6c2...).
The fixtures are rebuilt exactly as experiments/phase_k4_gates.run_all_gates does (via the same helpers as
experiments/k4_one_gate.py), so both versions start each gate episode from the same world and agent state as far as
the two codes agree.

  trace:   K4_ROOT=<checkout> python experiments/k4_r1a_gate_trace.py trace <out.json>
  probes:  K4_PROBE=g3_ep2:6,r1a1:11 adds the root-expansion record (_probe) at those (episode, step) pairs
  counterfactual: K4_REVERT=separable|ix_untried K4_PRE_ROOT=<58cb675 checkout> with K4_ROOT=<a2e7267 checkout>
  compare: python experiments/k4_r1a_gate_trace.py compare <pre.json> <post.json>

Traced episodes:
  G-K4-3 ep1 (coupled episode), G-K4-3 ep2 (the keys_picked episode), G-K4-4 options and primitive (detour22).
Per step: world position, orientation, carried item, item / door in front, canonical action, controller, scope action
index, carried prototype, the actions the post-fix release predicate excludes, the per-action untried-interaction mask
the explorers consult, trial state, exclusion masks, causal setter states and separability per context.
"""

from __future__ import annotations

import json
import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])

import numpy as np  # noqa: E402


def _revert(names: str) -> None:
    """Counterfactual inside this diagnostic process only (no file is edited): replace post-fix functions by the
    pre-fix ones loaded as a separate package from K4_PRE_ROOT. names: comma list of separable, ix_untried."""
    import importlib.util
    from src.phase_k4_core import causal as CA
    from src.phase_k4_core import planner as PL
    d = os.path.join(os.environ["K4_PRE_ROOT"], "src", "phase_k4_core")
    spec = importlib.util.spec_from_file_location("k4pre", os.path.join(d, "__init__.py"), submodule_search_locations=[d])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["k4pre"] = mod
    spec.loader.exec_module(mod)
    import k4pre.causal as PCA
    import k4pre.planner as PPL
    for n in names.split(","):
        if n == "separable":
            CA.Causal.separable = PCA.Causal.separable
        elif n == "ix_untried":
            PL.ix_untried = PPL.ix_untried
        elif n:
            raise SystemExit(f"unknown revert {n}")


def _rec(ag, w, WD, PL, STEPA, canon: int) -> dict:
    ctx, nd = ag.ctx, getattr(ag, "_nd_cur", None)
    front = w.pos + WD.DIRS[w.ori]
    r = {"pos": [int(x) for x in w.pos], "ori": int(w.ori), "carry": int(w.carry), "front_item": int(w.item_at(front)),
         "front_door": int(w.door_at(front)), "doors": [int(d.state) for d in w.doors], "canon": canon,
         "ctl": STEPA.CT_NAMES[int(ag.ctl)] if 0 <= int(ag.ctl) < len(STEPA.CT_NAMES) else int(ag.ctl),
         "a_idx": int(ag.pre[2]) if ag.pre is not None else -1, "plan": [round(float(x), 4) for x in ag.plan_info[:6]],
         "trial_mode": int(ag.trial_mode), "trial_done": bool(ag.trial_done)}
    if ctx is not None and nd is not None and int(nd[1][0]) >= 0:
        na = int(ctx.na)
        car = int(nd[2][0])
        kc = int(nd[3][0, car]) if car >= 0 and ctx.ne else 0
        r["car_ent"], r["car_proto"] = car, kc
        r["release_excl"] = [a for a in range(na) if car >= 0 and int(ctx.ix_type[a, max(kc, 0)]) == PL.EF_DROP]
        r["ix_cand"] = np.flatnonzero(ctx.ix_cand[:na]).tolist()
        r["untried"] = np.flatnonzero(ag._ix_novel_here(ctx, nd)).tolist()
        r["forbid"] = np.flatnonzero(ctx.forbid[:na]).tolist() if ctx.forbid.size >= na else []
        fp = getattr(ctx, "forbid_pair", None)
        r["forbid_pair"] = np.argwhere(fp[:na]).tolist() if fp is not None and fp.shape[0] >= na else []
        r["ix_tried_n"] = int(ctx.ix_tried.size)
    cz = ag.cz
    n = int(cz.st_n[0])
    r["setters"] = [[int(x) for x in cz.st_meta[j, :5]] for j in range(n)]
    r["separable"] = [bool(cz.separable(i)) for i in range(int(cz.cx_n[0]))]
    return r


def _probe(ag, PL) -> dict:
    """Root expansion at the real node: for every raw action, whether its planner successor is valid and which
    actions are untried interactions there (the XT_IX search target test, PL.ix_untried per action)."""
    ctx, nd = ag.ctx, ag._nd_cur
    nd2, _cost, valid = PL.successors(ctx, nd, bool(ag.cfg.use_override))[:3]
    out = {}
    for a in range(int(ctx.na)):
        node = tuple(x[a:a + 1] for x in nd2)
        un = [b for b in range(int(ctx.na)) if bool(PL.ix_untried(ctx, node, only=b)[0])] if valid[a] else []
        out[a] = {"valid": bool(valid[a]), "car": int(node[2][0]), "pos": node[0][0].tolist(), "v": int(node[1][0]),
                  "untried_after": un}
    return out


def _episode(ag, w, WD, PL, STEPA, name: str = "") -> dict:
    probes = {x for x in os.environ.get("K4_PROBE", "").split(",") if name and x.startswith(name + ":")}
    ag.begin_episode()
    steps = []
    while not w.done():
        raw = ag.select(w.observe())
        canon = int(w.canon_of_raw(raw))
        steps.append(_rec(ag, w, WD, PL, STEPA, canon))
        if f"{name}:{len(steps) - 1}" in probes:
            steps[-1]["probe"] = _probe(ag, PL)
        w.step(canon)
        ag.observe(w.observe())
    out = {"solved": int(w.solved()), "steps": int(w.steps), "pickups": int(getattr(w, "pickups", 0)), "trace": steps}
    ag.end_episode()
    return out


def trace(path: str) -> None:
    from experiments import phase_k3_contract as K3R
    from experiments import phase_k3_worlds as WD
    from experiments import phase_k4_gates as G
    from experiments import phase_k4_step_a as STEPA
    from src.phase_k4_core import planner as PL
    import src.phase_k4_core.api as API
    if os.environ.get("K4_REVERT"):
        _revert(os.environ["K4_REVERT"])
    seed = G.GATE_SEED
    ag_s1 = G._agent(seed)
    G._teach_s1(ag_s1, seed)
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([seed, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([seed, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    sch = WD.stage_schemas(seed)
    ag_r1a = G._agent(seed)
    ag_r1a.import_persistent_state(s1_blob)
    r1a_eps = {}
    for ep in (0, 1, 2, 4):
        r1a_eps[ep] = _episode(ag_r1a, G._episode_world_fast(seed, "R1a", ep, sch), WD, PL, STEPA, f"r1a{ep}")
    r1a_blob = ag_r1a.export_persistent_state()
    out = {"api_file": API.__file__, "r1a_fixture": r1a_eps, "blob_sizes": [len(s1_blob), len(her_blob), len(r1a_blob)]}
    ag = G._agent(seed)
    ag.import_persistent_state(r1a_blob)
    out["g3_ep1"] = _episode(ag, G._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"]), WD, PL, STEPA, "g3_ep1")
    out["g3_ep2"] = _episode(ag, G._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"]), WD, PL, STEPA, "g3_ep2")
    for name, kw in (("options", {"n_brtdp": 32}), ("primitive", {"n_brtdp": 32, "use_options": 0})):
        a4 = G._agent(seed, **kw)
        a4.import_persistent_state(her_blob)
        w, _ = G._detour22(sc_a, seed)
        out[f"g4_{name}"] = _episode(a4, w, WD, PL, STEPA, f"g4_{name}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(out["api_file"], {k: (v["solved"], v["steps"], v["pickups"]) for k, v in out.items()
                            if isinstance(v, dict) and "solved" in v})


KEYS = ("pos", "ori", "carry", "canon", "ctl", "a_idx")


def compare(pre_p: str, post_p: str) -> None:
    pre, post = (json.load(open(p, encoding="utf-8")) for p in (pre_p, post_p))
    eps = [("r1a_fixture", str(e)) for e in sorted(pre["r1a_fixture"], key=int)] + \
          [(k, None) for k in ("g3_ep1", "g3_ep2", "g4_options", "g4_primitive")]
    for top, sub in eps:
        a = pre[top][sub] if sub else pre[top]
        b = post[top][sub] if sub else post[top]
        name = f"{top}{'/' + sub if sub else ''}"
        print(f"\n== {name}: pre solved={a['solved']} steps={a['steps']} pickups={a['pickups']} | "
              f"post solved={b['solved']} steps={b['steps']} pickups={b['pickups']}")
        ta, tb = a["trace"], b["trace"]
        first = next((t for t in range(min(len(ta), len(tb))) if any(ta[t][k] != tb[t][k] for k in KEYS)), None)
        first_any = next((t for t in range(min(len(ta), len(tb))) if ta[t] != tb[t]), None)
        print(f"   first differing decision: {first}; first differing record (any field): {first_any}")
        if first_any is not None and (first is None or first_any < first):
            t = first_any
            diffs = {k: (ta[t].get(k), tb[t].get(k)) for k in set(ta[t]) | set(tb[t]) if ta[t].get(k) != tb[t].get(k)}
            print(f"   t={t} non-decision field diffs: {diffs}")
        if first is None:
            continue
        lo = max(first - 2, 0)
        for t in range(lo, max(len(ta), len(tb))):
            for tag, tr in (("pre ", ta), ("post", tb)):
                if t < len(tr):
                    r = tr[t]
                    print(f"   t={t:2d} {tag} pos={r['pos']} ori={r['ori']} carry={r['carry']} front=i{r['front_item']}/"
                          f"d{r['front_door']} doors={r['doors']} canon={r['canon']} ctl={r['ctl']} a={r['a_idx']} "
                          f"carP={r.get('car_proto')} relx={r.get('release_excl')} untried={r.get('untried')} "
                          f"fb={r.get('forbid')} fbp={r.get('forbid_pair')} trial={r['trial_mode']}/{int(r['trial_done'])} "
                          f"sep={r['separable']} st={[s[4] for s in r['setters']]}")


if __name__ == "__main__":
    if sys.argv[1] == "trace":
        trace(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
