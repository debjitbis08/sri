"""Paired counterfactual runs on seed 804 (bounded diagnostic, docs/phase-k4-804-paired-diagnosis.md).

The code under test is the checkout named by K4_ROOT (pre-fix 58cb675 = core e54ef874 of 9bbc6a1; a2e7267; or the
release-filter repair). Runner, world and contract code are byte-identical across these versions; only
src/phase_k4_core differs. Seed 804 only; any other seed is refused.

  stream: K4_ROOT=<checkout> python experiments/k4_804_paired.py stream <arm> <upto_stage> <out_prefix>
      Replays experiments.phase_k4_step_a.run_arm for one arm through <upto_stage> (same stage order, use_align
      setting, frozen flags and per-stage round-trip audit). Writes <out_prefix>-<stage>.blob, the persistent state at
      each stage's entry, and <out_prefix>-stream.json, the per-episode records of every streamed stage.
  resume: K4_ROOT=<checkout> python experiments/k4_804_paired.py resume <arm> <start_stage> <entry.blob> <upto_stage> <last_ep> <out.json>
      Whole stages from start_stage (imported entry state) through upto_stage episodes 0..last_ep (crossed histories).
  run:    K4_ROOT=<checkout> python experiments/k4_804_paired.py run <arm> <stage> <entry.blob> <first_ep> <last_ep> <out.json>
      Fresh agent of the arm, the given stage-entry state imported, episodes first_ep..last_ep of the stage with the
      runner's episode worlds (episode_world(804, stage, ep)). Records every step (see _rec) and, at each episode end,
      the causal contexts (scope, action, partner hash, successes, failures, effect), their rows / V1 guard / separability,
      and the persistent-state SHA-256. K4_SAVE_BLOBS=<prefix> also writes each episode's entry state
      (<prefix>-<stage>-ep<N>.blob), so a later run can start mid-stage from either history.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

if os.environ.get("K4_ROOT"):
    sys.path.insert(0, os.environ["K4_ROOT"])

import numpy as np  # noqa: E402

SEED = 804


def _ent_info(w, WD) -> dict:
    out = {}
    if hasattr(w, "pos") and hasattr(w, "ori") and hasattr(w, "item_at"):
        front = w.pos + WD.DIRS[w.ori]
        out = {"pos": [int(x) for x in w.pos], "ori": int(w.ori), "carry": int(w.carry),
               "front_item": int(w.item_at(front)), "front_door": int(w.door_at(front)) if hasattr(w, "door_at") else -1,
               "doors": [int(d.state) for d in getattr(w, "doors", [])]}
    else:
        out = {"carry": int(getattr(w, "carry", -1)) if not isinstance(getattr(w, "carry", -1), str) else -2}
    return out


def _release_observed(ag, s: int, na: int, CA) -> list[int]:
    """Actions with a causal context of at least one success and an EF_DROP effect (version-independent reading)."""
    cz = ag.cz
    out = set()
    for ci in cz.scope_contexts(s).tolist():
        ca = int(cz.cx_meta[ci, 1])
        if 0 <= ca < na and cz.counts(ci)[0] > 0 and int(cz.effect(ci)[0]) == CA.EF_DROP:
            out.add(ca)
    return sorted(out)


def _rec(ag, w, WD, CA, STEPA, canon: int) -> dict:
    ctx, nd = ag.ctx, getattr(ag, "_nd_cur", None)
    r = {"canon": int(canon), "a_idx": int(ag.pre[2]) if ag.pre is not None else -1,
         "ctl": STEPA.CT_NAMES[int(ag.ctl)] if 0 <= int(ag.ctl) < len(STEPA.CT_NAMES) else int(ag.ctl),
         **_ent_info(w, WD)}
    if ctx is not None and nd is not None and int(nd[1][0]) >= 0:
        na = int(ctx.na)
        s = int(ag.scope)
        car = int(nd[2][0])
        kc = int(nd[3][0, car]) if car >= 0 and ctx.ne else 0
        r["car_proto"] = kc
        r["release_typed"] = [a for a in range(na) if car >= 0 and int(ctx.ix_type[a, max(kc, 0)]) == CA.EF_DROP]
        r["release_observed"] = _release_observed(ag, s, na, CA)
        pred = getattr(ctx, "ix_pred", None)
        r["ix_pred"] = ([a for a in range(na) if car >= 0 and pred.shape[0] > a and bool(pred[a, max(kc, 0)])]
                        if pred is not None else None)
        r["untried"] = np.flatnonzero(ag._ix_novel_here(ctx, nd)).tolist()
        r["ix_cand"] = np.flatnonzero(ctx.ix_cand[:na]).tolist()
    return r


def _ctx_dump(ag, CA) -> dict:
    """Interaction-rule arrays of the current context (K4_CTXDUMP=<step>): nonzero ix_type / ix_new / ix_need entries,
    the allowed carried prototypes per typed (action, prototype), the prototype hashes in the scene, the analogy's
    expected B_ACQ / B_MUT / B_DROP per prototype and the goal kind."""
    ctx = ag.ctx
    na = int(ctx.na)
    out = {"goal_kind": int(ctx.goal_kind), "types": [], "plan": [round(float(x), 4) for x in ag.plan_info[:6]]}
    for a, k in np.argwhere(ctx.ix_type[:na] != 0).tolist():
        out["types"].append({"a": a, "k": k, "type": int(ctx.ix_type[a, k]), "new": int(ctx.ix_new[a, k]),
                             "need": int(ctx.ix_need[a, k]), "ok_carry": np.flatnonzero(ctx.ix_ok[a, k]).tolist()})
    _, pkey, _ = ag._p_table(int(ag.scope))
    out["proto_hash"] = {int(k): int(pkey[k]) for k in range(1, min(len(pkey), 12)) if int(pkey[k])}
    if ag.ana is not None and ag.bank is not None and ag.bank.count() > 0:
        from src.phase_k4_core import analogy as AN
        out["eb"] = {int(k): [round(float(x), 3) for x in ag.ana.expected_beta(k, ag.bank)[[AN.B_ACQ, AN.B_MUT, AN.B_DROP]]]
                     for k in out["proto_hash"] if 0 < k < ag.ana.n_protos}
    return out


def _contexts(ag) -> list:
    cz = ag.cz
    out = []
    for ci in range(int(cz.cx_n[0])):
        k1, k0 = (int(x) for x in cz.counts(ci))
        out.append([int(x) for x in cz.cx_meta[ci, :3]] + [k1, k0, int(cz.effect(ci)[0]) if k1 + k0 else -1])
    return out


def _context_detail(ag, CA) -> list:
    """Per causal context: (scope, action, partner hash), its rows' (carried hash, outcome), the V1 guard
    (kind, value) and separable()."""
    cz = ag.cz
    out = []
    for ci in range(int(cz.cx_n[0])):
        if sum(int(x) for x in cz.counts(ci)) == 0:
            continue
        R = cz.rows(ci)
        gk, gv, _ = cz.v1_guard(ci)
        out.append({"ctx": [int(x) for x in cz.cx_meta[ci, :3]], "rows": [[int(r[CA.RC_CARRY]), int(r[CA.RC_Y])] for r in R],
                    "guard": [int(gk), int(gv)], "separable": bool(cz.separable(ci)), "effect": int(cz.effect(ci)[0])})
    return out


def run_episode_traced(agent, w, API, WD, CA, STEPA) -> dict:
    """experiments.phase_k4_step_a.run_episode with a per-step record (same calls, same order)."""
    agent.begin_episode()
    steps = []
    while not w.done():
        raw = agent.select(w.observe())
        canon = int(w.canon_of_raw(raw))
        steps.append(_rec(agent, w, WD, CA, STEPA, canon))
        if os.environ.get("K4_CTXDUMP") == str(len(steps) - 1) and agent.ctx is not None:
            steps[-1]["ctx_dump"] = _ctx_dump(agent, CA)
        w.step(canon)
        agent.observe(w.observe())
    rec = {"solved": int(w.solved()), "steps": int(w.steps), "probes": int(agent.ep[API.EP_PROBES]),
           "surprises": int(agent.ep[API.EP_SURPRISE]), "fallback_steps": int(agent.ep[API.EP_FALLBACK]),
           "ctl": agent.ep_ctl.tolist(), "qmode": agent.ep_qmode.tolist(), "trace": steps}
    agent.end_episode()
    rec["contexts_after"] = _contexts(agent)
    rec["context_detail_after"] = _context_detail(agent, CA)
    if agent.ana is not None and agent.bank is not None and agent.bank.count() > 0:
        from src.phase_k4_core import analogy as AN
        rec["eb_after"] = {int(k): [round(float(x), 4) for x in agent.ana.expected_beta(k, agent.bank)[[AN.B_ACQ, AN.B_MUT, AN.B_DROP]]]
                           for k in range(1, min(int(agent.ana.n_protos), 16))}
    rec["persistent_sha_after"] = agent.persistent_state_sha256()
    return rec


def stream(arm: str, upto: str, prefix: str) -> None:
    from experiments import phase_k4_step_a as S
    import src.phase_k4_core.api as API
    schemas = S.stage_schemas(SEED)
    agent = S.make_agent(arm, SEED)
    out = {"api_file": API.__file__, "arm": arm, "stages": {}, "entry_sha": {}}
    for stage, fresh, frozen in S.ARM_PLAN[arm]:
        if stage not in S.MAIN:
            break
        if fresh:
            agent = S.make_agent(arm, SEED)
        agent.cfg.use_align = 0 if stage in S.NO_ALIGN_IN.get(arm, ()) else S.ARM_CONFIG[arm].get("use_align", 1)
        blob = agent.export_persistent_state()
        with open(f"{prefix}-{stage}.blob", "wb") as f:
            f.write(blob)
        out["entry_sha"][stage] = hashlib.sha256(blob).hexdigest()
        agent.set_frozen(frozen)
        r = S.run_stage(agent, SEED, stage, schemas)
        out["stages"][stage] = {k: r[k] for k in ("ep_solved", "ep_steps", "ep_ctl", "ep_qmode", "ep_belief_expansions",
                                                  "ep_probes", "ep_surprises", "ep_fallback_steps")}
        S.roundtrip_audit(agent, arm, SEED)
        print(stage, sum(r["ep_solved"]), "/", len(r["ep_solved"]), flush=True)
        if stage == upto:
            break
    with open(f"{prefix}-stream.json", "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))


def run(arm: str, stage: str, blob_p: str, e0: int, e1: int, out_p: str) -> None:
    if os.environ.get("K4_REVERT"):
        sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
        import k4_r1a_gate_trace as TR
        TR._revert(os.environ["K4_REVERT"])
    from experiments import phase_k3_worlds as WD
    from experiments import phase_k4_step_a as S
    from src.phase_k4_core import causal as CA
    import src.phase_k4_core.api as API
    schemas = S.stage_schemas(SEED)
    agent = S.make_agent(arm, SEED)
    agent.cfg.use_align = 0 if stage in S.NO_ALIGN_IN.get(arm, ()) else S.ARM_CONFIG[arm].get("use_align", 1)
    with open(blob_p, "rb") as f:
        agent.import_persistent_state(f.read())
    out = {"api_file": API.__file__, "arm": arm, "stage": stage, "blob": blob_p, "episodes": {}}
    save = os.environ.get("K4_SAVE_BLOBS", "")
    for ep in range(e0, e1 + 1):
        if save:  # optional: the persistent state at this episode's entry (for crossed mid-stage runs)
            with open(f"{save}-{stage}-ep{ep}.blob", "wb") as f:
                f.write(agent.export_persistent_state())
        r = run_episode_traced(agent, S.episode_world(SEED, stage, ep, schemas), API, WD, CA, S)
        out["episodes"][str(ep)] = r
        print(stage, ep, "solved", r["solved"], "steps", r["steps"], flush=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))


def resume(arm: str, start: str, blob_p: str, upto: str, last_ep: int, out_p: str) -> None:
    """From a stage-entry state, run the arm's stages start..upto with the runner's run_stage (whole stages, then
    episodes 0..last_ep of upto), as run_arm would continue from that boundary."""
    from experiments import phase_k4_step_a as S
    import src.phase_k4_core.api as API
    schemas = S.stage_schemas(SEED)
    agent = S.make_agent(arm, SEED)
    with open(blob_p, "rb") as f:
        agent.import_persistent_state(f.read())
    out = {"api_file": API.__file__, "arm": arm, "start": start, "blob": blob_p, "stages": {}}
    on = False
    for stage, fresh, frozen in S.ARM_PLAN[arm]:
        on = on or stage == start
        if not on:
            continue
        agent.cfg.use_align = 0 if stage in S.NO_ALIGN_IN.get(arm, ()) else S.ARM_CONFIG[arm].get("use_align", 1)
        agent.set_frozen(frozen)
        r = S.run_stage(agent, SEED, stage, schemas, range(0, last_ep + 1) if stage == upto else None)
        out["stages"][stage] = {k: r[k] for k in ("ep_solved", "ep_steps", "ep_ctl")}
        S.roundtrip_audit(agent, arm, SEED)
        print(stage, r["ep_solved"], flush=True)
        if stage == upto:
            break
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    if sys.argv[1] == "stream":
        stream(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    elif sys.argv[1] == "resume":
        resume(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7])
