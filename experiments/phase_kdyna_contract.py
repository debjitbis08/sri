"""Phase K-Dyna runner: Table-free Neural-Relational Dyna-2 + Temporary-to-Permanent Entity Analogy
(docs/phase-k-dyna-q-design.md).

Six paired arms across the full K.3 curriculum (S1 -> ... -> R3c), the 12-episode frozen R2b reload probe,
and the 44-episode seven-stage frozen R4 retention schedule:
  dyna2_entity_full               Table-free Dyna-2 (V_theta + w_fast) + temporary-to-permanent entity analogy (backend 0)
  astar_k3_parent                 Frozen K.3 weighted A* + h_rel + operator-first align.py (fork identity checked)
  dyna2_no_entity_analogy         Same table-free Dyna-2 planner, Phi_tilde_E disabled (gamma_p = 0)
  dyna2_temp_only_no_consolidate  Temporary Phi_tilde_E online, permanent W_e / concept consolidation disabled
  dyna2_b0                        Same entity analogy + V_theta + w_fast with B = 0 (1-step real TD updates only)
  dyna2_mlp_comparator            Parameter-matched (+-5%) continual MLP replacing self.B inside identical loop

Seed policy: gate seed 791 (`--mode gates`), development 811-814 (`--mode dev`, outputs outside reports/),
smoke 815 on frozen core (`--mode smoke`), confirmation 816-820 behind PHASE_KDYNA_CONFIRM_APPROVED=1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import phase_k3_contract as K3R  # noqa: E402
from experiments import phase_k3_worlds as WD  # noqa: E402
from experiments import phase_kdyna_gates as GATES  # noqa: E402
from experiments.phase_k3_worlds import STAGE_EPISODES, episode_world, stage_schemas  # noqa: E402
from src.general_core import compute_core_sha256  # noqa: E402
from src.phase_kdyna_core import Config, PhaseKDynaAgent  # noqa: E402
from src.phase_kdyna_core import api as API  # noqa: E402
from src.phase_kdyna_core import planner as PL  # noqa: E402
from src.phase_kdyna_core.persist import sha256  # noqa: E402

FROZEN_PHASE_KDYNA_CORE_SHA256 = ""  # recorded at freeze
SELECTED_B: int | None = None  # recorded at freeze from `--mode select`
GATE_SEED: int = 791
DEV_SEEDS: tuple[int, ...] = (811, 812, 813, 814)
SMOKE_SEEDS: tuple[int, ...] = (815,)
CONFIRM_SEEDS: tuple[int, ...] = (816, 817, 818, 819, 820)
DESIGN_DOC = "docs/phase-k-dyna-q-design.md"
CORE_DIR = REPO_ROOT / "src" / "phase_kdyna_core"
LEDGER = "runs/phase_kdyna_dev/dev_ledger.jsonl"
B_GRID = (32, 96, 192)
MAIN, R4 = K3R.MAIN, K3R.R4
FULL_STREAM = [(st, False) for st in MAIN] + [(st, True) for st in R4]
THREE = ("R1a", "R2a", "R3a")
DYNA_ARMS = ("dyna2_entity_full", "dyna2_no_entity_analogy", "dyna2_temp_only_no_consolidate",
             "dyna2_b0", "dyna2_mlp_comparator")
ARMS = ("astar_k3_parent",) + DYNA_ARMS
CT_NAMES = ("none", "probe", "wait", "value_policy", "astar_plan_follow", "astar_goal", "astar_explore", "kin_probe",
            "ix_probe", "fallback", "lrta", "q_goal", "q_free", "q_any", "q_novel", "q_ix")
DC_NAMES = ("real_updates", "simulated_backups", "lookahead_expansions", "analogy_updates",
            "analogy_contradictions", "concepts_consolidated", "concepts_registered")
MODE_NAMES = ("XT_GOAL", "XT_FREE", "XT_ANY", "XT_NOVEL", "XT_IX")
CALL_NAMES = ("astar", "sweep_step", "sweep_start", "search_workspace", "h_rel")


def arm_config(arm: str, b: int) -> dict[str, int]:
    return {
        "astar_k3_parent": {"planner_mode": API.PM_ASTAR, "sweep": 1, "backend": 0,
                            "use_entity_analogy": 0, "consolidate_analogy": 0},
        "dyna2_entity_full": {"planner_mode": API.PM_DYNA2, "sweep": 0, "dyna_b": b, "backend": 0,
                              "use_entity_analogy": 1, "consolidate_analogy": 1},
        "dyna2_no_entity_analogy": {"planner_mode": API.PM_DYNA2, "sweep": 0, "dyna_b": b, "backend": 0,
                                    "use_entity_analogy": 0, "consolidate_analogy": 0},
        "dyna2_temp_only_no_consolidate": {"planner_mode": API.PM_DYNA2, "sweep": 0, "dyna_b": b, "backend": 0,
                                           "use_entity_analogy": 1, "consolidate_analogy": 0},
        "dyna2_b0": {"planner_mode": API.PM_DYNA2, "sweep": 0, "dyna_b": 0, "backend": 0,
                     "use_entity_analogy": 1, "consolidate_analogy": 1},
        "dyna2_mlp_comparator": {"planner_mode": API.PM_DYNA2, "sweep": 0, "dyna_b": b, "backend": 1,
                                 "use_entity_analogy": 1, "consolidate_analogy": 1},
    }[arm]


def make_agent(arm: str, seed: int, b: int) -> PhaseKDynaAgent:
    return PhaseKDynaAgent(Config(seed=seed, **arm_config(arm, b)))


def arm_trap(arm: str) -> None:
    """Arm the A* / Sweep / Search / h_rel call trap for all Dyna-2 arms."""
    PL.CALLS[:] = 0
    PL.TRAP[0] = int(arm in DYNA_ARMS)


def late_mask(stage: str, idx: np.ndarray) -> np.ndarray:
    """The K.3 late windows (spec §5.3), as episode masks."""
    n = idx.size
    if stage == "N2":
        return (idx % WD.N2_EPS_PER_DOMAIN) != 0
    if stage == "R2a":
        return (idx % WD.R2A_EPS_PER_DOMAIN) == 2
    if stage == "R3c":
        return idx >= WD.R3C_SOURCE
    return np.arange(n) >= n // 2


def run_episode(agent: PhaseKDynaAgent, w) -> dict[str, Any]:
    agent.begin_episode()
    relational = isinstance(w, WD.RelWorld)
    lever_pulls = 0
    prompt = -1
    while not w.done():
        raw = agent.select(w.observe())
        if prompt < 0:
            prompt = int(agent._memo[1].goal_kind == API.GK_PROMPT)
        canon = w.canon_of_raw(raw)
        if relational:
            lever_pulls += int(w.actions[canon] == "pull")
        w.step(canon)
        agent.observe(w.observe())
    rec = {"solved": int(w.solved()), "steps": int(w.steps), "failed": int(getattr(w, "failed", False)),
           "return": round(float(getattr(w, "ret", 0.0)), 6), "probes": int(agent.ep[API.EP_PROBES]),
           "surprises": int(agent.ep[API.EP_SURPRISE]), "plans": int(agent.ep[API.EP_PLANS]),
           "fallback_steps": int(agent.ep[API.EP_FALLBACK]), "ctl": agent.ep_ctl.tolist(), "q": agent.ep_q.tolist(),
           "qmode": agent.ep_qmode.tolist(), "prompt": max(prompt, 0)}
    if relational:
        rec["lever_failed"] = int(w.failed)
        rec["lever_pulls"] = lever_pulls
    agent.end_episode()
    return rec


def run_stage(agent: PhaseKDynaAgent, seed: int, stage: str, schemas: dict, eps: range | None = None,
              frozen: bool = False) -> dict[str, Any]:
    eps = eps if eps is not None else range(STAGE_EPISODES[stage])
    keys = ("solved", "steps", "failed", "return", "probes", "surprises", "plans", "fallback_steps", "prompt")
    out: dict[str, Any] = {"stage": stage, **{f"ep_{k}": [] for k in keys}, "ep_par2": [], "ep_budget": [],
                           "ep_optimal": [], "ep_ctl": [], "ep_q": [], "ep_qmode": [], "ep_extra": []}
    n_lat = len(agent.step_latencies_ms)
    st0, dc0, calls0 = agent.stats.copy(), agent.dyna_cnt.copy(), PL.CALLS.copy()
    w0, c0 = time.perf_counter(), time.process_time()
    for ep in eps:
        w = episode_world(seed, stage, ep, schemas)
        r = run_episode(agent, w)
        for k in keys:
            out[f"ep_{k}"].append(r[k])
        out["ep_ctl"].append(r["ctl"])
        out["ep_q"].append(r["q"])
        out["ep_qmode"].append(r["qmode"])
        out["ep_extra"].append({k: r[k] for k in ("lever_failed", "lever_pulls") if k in r})
        out["ep_par2"].append(int(w.steps) if r["solved"] else 2 * int(w.max_steps))
        out["ep_budget"].append(int(w.max_steps))
        out["ep_optimal"].append(int(w.optimal))
        if stage == "R3c" and ep == WD.R3C_SOURCE - 1:
            out["source_setters"] = K3R._setter_report(agent, w)
    lat = agent.step_latencies_ms[n_lat:]
    sol = np.asarray(out["ep_solved"], dtype=np.float64)
    par2 = np.asarray(out["ep_par2"], dtype=np.float64)
    idx = np.arange(sol.size) + (eps[0] if sol.size else 0)
    lm = late_mask(stage, idx)
    out["late_solve_rate"] = round(float(sol[lm].mean()), 6) if lm.any() else None
    out["late_solved"] = int(sol[lm].sum())
    out["late_n"] = int(lm.sum())
    out["late_mean_par2"] = round(float(par2[lm].mean()), 4) if lm.any() else None
    out["overall_solve_rate"] = round(float(sol.mean()), 6) if sol.size else None
    out["mean_par2_steps"] = round(float(par2.mean()), 4) if sol.size else None
    if stage == "R2b":
        out["first_exposure_solve"] = round(float(sol[np.isin(idx, (0, 1, 6, 7))].mean()), 6) if sol.size else None
    if stage == "R3c":
        tr = idx >= WD.R3C_SOURCE
        out["transfer_solve_rate"] = round(float(sol[tr].mean()), 6) if tr.any() else None
        out["transfer_lever_pulls"] = int(sum(e.get("lever_pulls", 0) for e, i in zip(out["ep_extra"], idx) if i >= WD.R3C_SOURCE))
        out["transfer_lever_failures"] = int(sum(e.get("lever_failed", 0) for e, i in zip(out["ep_extra"], idx) if i >= WD.R3C_SOURCE))
    sur = np.asarray(out["ep_surprises"]) > 0
    out["post_surprise_solve_rate"] = round(float(sol[sur].mean()), 6) if sur.any() else None
    out["post_surprise_episodes"] = int(sur.sum())
    ctl = np.asarray(out["ep_ctl"], dtype=np.int64).reshape(-1, API.N_CT)
    pr = np.asarray(out["ep_prompt"], dtype=bool)
    out["controller_steps"] = dict(zip(CT_NAMES, ctl.sum(axis=0).tolist()))
    out["controller_steps_prompt_goal_episodes"] = dict(zip(CT_NAMES, ctl[pr].sum(axis=0).tolist()))
    qm = np.asarray(out["ep_qmode"], dtype=np.int64).reshape(-1, 2, 5)
    out["consults_by_mode"] = dict(zip(MODE_NAMES, qm[:, 0].sum(axis=0).tolist()))
    out["supplied_by_mode"] = dict(zip(MODE_NAMES, qm[:, 1].sum(axis=0).tolist()))
    d = agent.stats - st0
    out["counters"] = {"astar_plans": int(d[API.ST_PLANS]), "astar_expansions": int(d[API.ST_EXPANSIONS]),
                       "sweep_pops": int(d[API.ST_SWEEP_POPS]), "probes": int(d[API.ST_PROBES]),
                       "fallback_steps": int(d[API.ST_RANDOM]), "surprises": int(d[API.ST_SURPRISE]),
                       "inference_calls": int(d[API.ST_INFER]), "optimizer_steps": int(d[API.ST_OPT]),
                       "persistent_writes": int(d[API.ST_PERSIST_W])}
    out["dyna_counters"] = dict(zip(DC_NAMES, (agent.dyna_cnt - dc0).tolist()))
    out["planner_calls"] = dict(zip(CALL_NAMES, (PL.CALLS - calls0).tolist()))
    out["n_episodes"] = int(sol.size)
    out["_latencies_ms"] = lat
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out


def r2b_frozen(post_r1c: PhaseKDynaAgent, seed: int, schemas: dict) -> dict[str, Any]:
    """Strict zero-shot R2b: a frozen clone of the post-R1c agent, reloaded before every episode."""
    sol, first = [], []
    h_before = post_r1c.learned_state_sha256()
    k_before = K3R._learned_state_hashes(post_r1c)
    for ep in range(STAGE_EPISODES["R2b"]):
        clone = copy.deepcopy(post_r1c)
        clone.set_frozen(True)
        r = run_episode(clone, episode_world(seed, "R2b", ep, schemas))
        sol.append(r["solved"])
        first.append(CT_NAMES[int(r["q"][API.EQ_FIRST_CTL])] if int(r["q"][API.EQ_FIRST_CTL]) >= 0 else "none")
    s = np.asarray(sol, dtype=np.float64)
    return {"ep_solved": [int(x) for x in sol], "solve_rate": round(float(s.mean()), 6),
            "solved": int(s.sum()), "role_reversed_solved": int(s[6:].sum()), "first_action_controller": first,
            "source_unchanged": bool(h_before == post_r1c.learned_state_sha256()),
            "source_learned_state_unchanged": bool(k_before == K3R._learned_state_hashes(post_r1c))}


def roundtrip_audit(agent: PhaseKDynaAgent, arm: str, seed: int, b: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999, b)
    clone.import_persistent_state(blob)
    return {"persistent_bytes": len(blob), "within_budget": bool(len(blob) < API.PERSISTENT_BUDGET_BYTES),
            "roundtrip_sha_exact": bool(sha1 == clone.persistent_state_sha256())}


def _scratch_bytes(agent: PhaseKDynaAgent) -> dict[str, int]:
    if agent.qm != API.PM_ASTAR:
        sb = agent.dyna.scratch_bytes()
        out = {
            "w_fast": int(sb[0]),
            "priority_ring": int(sb[1]),
            "rollout_fringe": int(sb[2]),
            "search_workspace": int(sb[3]),
            "component_cache": int(sb[4]),
            "traj_buffer": int(sb[5]),
            "temp_analogy": agent.ana.scratch_bytes(),
            "sweep": 0,
        }
        out["total_scratch"] = int(sum(out.values()))
        return out
    ws, sw = agent._ws, agent.sweep
    ws_b = int(sum(x.nbytes for x in (ws.key, ws.g, ws.f, ws.h, ws.par, ws.act, ws.pos, ws.v,
                                      ws.car, ws.es, ws.ep, ws.v2, ws.open, ws.nov, ws.ev,
                                      ws.ht_key, ws.ht_idx, ws.ekey)))
    sw_b = int(sum(x.nbytes for x in (sw.key, sw.pos, sw.dist, sw.state, sw.ht, sw.hi)))
    return {"search_workspace": ws_b, "sweep": sw_b, "total_scratch": ws_b + sw_b}


def run_arm(arm: str, seed: int, b: int) -> dict[str, Any]:
    arm_trap(arm)
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed, b)
    res: dict[str, Any] = {"arm": arm, "b": b if arm not in ("astar_k3_parent", "dyna2_b0") else 0,
                           "stages": {}, "audits": {}, "isolation": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    post_r1c = None
    for stage, frozen in FULL_STREAM:
        if stage == "R2a":
            post_r1c = copy.deepcopy(agent)
        if stage == "R2b" and post_r1c is not None:
            w0, c0 = time.perf_counter(), time.process_time()
            res["r2b_frozen_zero_shot"] = r2b_frozen(post_r1c, seed, schemas)
            costs["R2b_reload_probe"] = {"wall_s": round(time.perf_counter() - w0, 4), "cpu_s": round(time.process_time() - c0, 4)}
        agent.set_frozen(frozen)
        before = (agent.learned_state_sha256(), K3R._learned_state_hashes(agent)) if frozen else None
        r = run_stage(agent, seed, stage, schemas, frozen=frozen)
        if frozen:
            after = (agent.learned_state_sha256(), K3R._learned_state_hashes(agent))
            res["isolation"][stage] = {"learned_state_sha_unchanged": bool(before[0] == after[0]),
                                       "k3_learned_state_unchanged": bool(before[1] == after[1])}
        lat[stage] = r.pop("_latencies_ms")
        costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}
        r["weights_frozen"] = bool(frozen)
        res["stages"][stage] = r
        res["audits"][stage] = roundtrip_audit(agent, arm, seed, b)
    res["planner_calls_total"] = dict(zip(CALL_NAMES, PL.CALLS.tolist()))
    res["dyna_counters_total"] = dict(zip(DC_NAMES, agent.dyna_cnt.tolist()))
    bb = K3R._byte_breakdown(agent)
    if agent.bank is not None:
        bb["entity_concept_bank"] = int(sum(x.nbytes for x in agent.bank.arrays()))
    res["persistent_bytes_breakdown"] = bb
    res["scratch_bytes"] = _scratch_bytes(agent)
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    PL.TRAP[0] = 0
    return res


def resume_check(arm: str, seed: int, b: int) -> dict[str, Any]:
    """Fresh-agent PI06 restore at the R3a episode-6 boundary: actions, outcomes, RNG states, final PI06 bytes."""
    arm_trap(arm)
    schemas = stage_schemas(seed)
    a = make_agent(arm, seed, b)
    for st in MAIN[:8]:
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "R3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    c = make_agent(arm, seed + 999, b)
    c.import_persistent_state(blob)
    ra = [run_stage(a, seed, "R3a", schemas, range(6, 12)), run_stage(a, seed, "R3b", schemas)]
    rc = [run_stage(c, seed, "R3a", schemas, range(6, 12)), run_stage(c, seed, "R3b", schemas)]
    eq = all(x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"] for x, y in zip(ra, rc))
    pi06_eq = (a.export_persistent_state() == c.export_persistent_state())
    PL.TRAP[0] = 0
    return {"arm": arm, "episodes_equal": bool(eq), "pi06_bytes_equal": bool(pi06_eq),
            "checkpoint_bytes": len(blob), "passed": bool(eq and pi06_eq)}


def identity_job(seed: int) -> dict[str, Any]:
    """The frozen K.3 full arm (src/phase_k3_core) on the same seed, for fork-identity check of astar_k3_parent."""
    r = K3R.run_arm("k3_relmatrix_full", seed)
    return {"stages": {k: {"ep_solved": v["ep_solved"], "ep_steps": v["ep_steps"]} for k, v in r["stages"].items()},
            "r2b_frozen_zero_shot": r.get("r2b_frozen_zero_shot", {}).get("ep_solved")}


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def quality(st: dict[str, Any]) -> dict[str, Any]:
    return {"late_solve": {w: st[w]["late_solve_rate"] for w in THREE},
            "late_par2": {w: st[w]["late_mean_par2"] for w in THREE},
            "late_solved": sum(int(st[w]["late_solved"]) for w in THREE),
            "late_n": sum(int(st[w]["late_n"]) for w in THREE),
            "mean_late_solve": round(_mean([st[w]["late_solve_rate"] for w in THREE]), 6),
            "mean_late_par2": round(_mean([st[w]["late_mean_par2"] for w in THREE]), 4)}


def evaluate_smoke_gates(arms: dict[str, Any], resume: dict[str, Any], ident: dict[str, Any] | None,
                         gates_791: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Section 4 smoke gates from docs/phase-k-dyna-q-design.md."""
    F = arms["dyna2_entity_full"]
    A = arms["astar_k3_parent"]
    NA = arms["dyna2_no_entity_analogy"]
    B0 = arms["dyna2_b0"]
    MLP = arms["dyna2_mlp_comparator"]
    qf, qa, qb0 = quality(F["stages"]), quality(A["stages"]), quality(B0["stages"])

    g_joint = {
        "passed": bool(qf["mean_late_solve"] > qa["mean_late_solve"]
                       and qf["mean_late_par2"] <= qa["mean_late_par2"]
                       and F["stages"]["R2a"]["late_solve_rate"] >= 0.75),
        "dyna_full": qf, "astar_parent": qa, "r2a_late": F["stages"]["R2a"]["late_solve_rate"],
    }
    r2a_delta = round(F["stages"]["R2a"]["overall_solve_rate"] - NA["stages"]["R2a"]["overall_solve_rate"], 6)
    par_ratio_b0 = qf["mean_late_par2"] / max(qb0["mean_late_par2"], 1e-9)
    r4_f = _mean([F["stages"][w]["overall_solve_rate"] for w in R4])
    r4_mlp = _mean([MLP["stages"][w]["overall_solve_rate"] for w in R4])
    r2b_f = F.get("r2b_frozen_zero_shot", {}).get("solved", 0)
    r2b_mlp = MLP.get("r2b_frozen_zero_shot", {}).get("solved", 0)
    g_iso = {
        "passed": bool(r2a_delta >= 0.30
                       and (qf["mean_late_solve"] > qb0["mean_late_solve"] or par_ratio_b0 <= 0.85)
                       and r4_f >= r4_mlp and r2b_f >= r2b_mlp),
        "r2a_vs_no_analogy": r2a_delta, "par2_ratio_vs_b0": round(par_ratio_b0, 4),
        "r4_full": round(r4_f, 4), "r4_mlp": round(r4_mlp, 4), "r2b_full": r2b_f, "r2b_mlp": r2b_mlp,
    }
    zs = F.get("r2b_frozen_zero_shot", {})
    rc = F["stages"]["R3c"]
    fid = rc.get("source_setters", {}).get("n_identified")
    g_pres = {
        "passed": bool(zs.get("solved") == 12 and zs.get("role_reversed_solved") == 6
                       and fid == 0 and rc["transfer_lever_pulls"] == 0
                       and F["stages"]["S1"]["late_solve_rate"] >= A["stages"]["S1"]["late_solve_rate"]
                       and F["stages"]["N2"]["overall_solve_rate"] >= A["stages"]["N2"]["overall_solve_rate"]
                       and r4_f >= 0.90),
        "r2b_solved": zs.get("solved"), "r2b_rev": zs.get("role_reversed_solved"),
        "r3c_false_id": fid, "r3c_decoy_pulls": rc["transfer_lever_pulls"], "r4_mean": round(r4_f, 4),
    }
    traps_ok = all(all(v == 0 for v in arms[a]["planner_calls_total"].values()) for a in DYNA_ARMS if a in arms)
    audits_ok = all(au["within_budget"] and au["roundtrip_sha_exact"] for v in arms.values() for au in v["audits"].values())
    iso_ok = all(x["learned_state_sha_unchanged"] and x["k3_learned_state_unchanged"]
                 for v in arms.values() for x in v["isolation"].values())
    ident_ok = True
    if ident is not None:
        diff = [s for s, v in ident["stages"].items()
                if v["ep_solved"] != A["stages"][s]["ep_solved"] or v["ep_steps"] != A["stages"][s]["ep_steps"]]
        ident_ok = (not diff and ident["r2b_frozen_zero_shot"] == A.get("r2b_frozen_zero_shot", {}).get("ep_solved"))
    res_ok = bool(resume) and all(v["passed"] for v in resume.values())
    g_integ = {
        "passed": bool(traps_ok and audits_ok and iso_ok and ident_ok and res_ok and gates_791["passed"]),
        "traps_ok": traps_ok, "audits_ok": audits_ok, "isolation_ok": iso_ok,
        "fork_identity_ok": ident_ok, "resume_ok": res_ok, "gates_791_ok": gates_791["passed"],
    }
    return {"joint_improvement": g_joint, "analogy_and_sim_isolation": g_iso,
            "preservation": g_pres, "integrity_and_scalability": g_integ,
            "all_passed": bool(g_joint["passed"] and g_iso["passed"] and g_pres["passed"] and g_integ["passed"])}


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    tag, spec = job
    w0, c0 = time.perf_counter(), time.process_time()
    kind = spec["kind"]
    if kind == "arm":
        res = run_arm(spec["arm"], spec["seed"], spec["b"])
        q = quality(res["stages"])
        summ = f"late R1a/R2a/R3a solve={q['mean_late_solve']:.3f} par2={q['mean_late_par2']:.1f}"
    elif kind == "resume":
        res = resume_check(spec["arm"], spec["seed"], spec["b"])
        summ = f"passed={res['passed']}"
    else:
        res = identity_job(spec["seed"])
        summ = "frozen K.3 full arm"
    w_s, c_s = round(time.perf_counter() - w0, 4), round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summ} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def build_jobs(seed: int, mode: str, b: int, dev_grid: tuple[int, ...]) -> list[tuple[str, dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any]]] = [
        ("identity/k3_frozen", {"kind": "identity", "seed": seed}),
        ("arm/astar_k3_parent", {"kind": "arm", "arm": "astar_k3_parent", "seed": seed, "b": 0}),
        ("arm/dyna2_b0", {"kind": "arm", "arm": "dyna2_b0", "seed": seed, "b": 0}),
    ]
    for bb in (dev_grid if mode == "dev" else (b,)):
        jobs.append((f"arm/dyna2_entity_full/B{bb}", {"kind": "arm", "arm": "dyna2_entity_full", "seed": seed, "b": bb}))
    for a in ("dyna2_no_entity_analogy", "dyna2_temp_only_no_consolidate", "dyna2_mlp_comparator"):
        jobs.append((f"arm/{a}", {"kind": "arm", "arm": a, "seed": seed, "b": b}))
    jobs.append(("resume/dyna2_entity_full", {"kind": "resume", "arm": "dyna2_entity_full", "seed": seed, "b": b}))
    return jobs


def verify_freeze(enforce: bool) -> dict[str, Any]:
    k3 = K3R.verify_freeze(enforce_k3_lock=True)
    import experiments.phase_j_contract as pj
    li = pj.verify_language_independence(CORE_DIR)
    core = compute_core_sha256(CORE_DIR)
    if enforce and core["core_sha256"] != FROZEN_PHASE_KDYNA_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_kdyna_core/ SHA is {core['core_sha256']}")
    if not li["passed"]:
        raise RuntimeError(f"LANGUAGE-INDEPENDENCE AUDIT FAILED: {li['violations'][:5]}")
    return {"phase_kdyna_core": core, "core_freeze_verified": bool(enforce), "language_independence": li,
            "phase_k3_core_sha256": k3["phase_k3_core_freeze"]["core_sha256"], "historical": k3}


def select_b(dev_dir: Path) -> dict[str, Any]:
    """Select B in {32, 96, 192} by highest equal-stage mean late solve on (R1a, R2a, R3a), then lowest PAR-2, then CPU."""
    rows = {}
    for bb in B_GRID:
        solves, pars, cpus, per = [], [], [], {}
        for s in DEV_SEEDS:
            fp = dev_dir / str(s) / "phase-kdyna-dev.json.gz"
            if not fp.exists():
                raise SystemExit(f"missing development receipt {fp}")
            d = json.loads(gzip.decompress(fp.read_bytes()))
            q = quality(d["per_seed"][str(s)]["arms"][f"dyna2_entity_full/B{bb}"]["stages"])
            solves.append(q["mean_late_solve"])
            pars.append(q["mean_late_par2"])
            per[s] = q
            rt_fp = dev_dir / str(s) / "phase-kdyna-dev-runtime.json"
            if rt_fp.exists():
                rt = json.loads(rt_fp.read_text(encoding="utf-8"))
                cpus.append(float(rt["per_seed"][str(s)]["job_cpu_s"].get(f"arm/dyna2_entity_full/B{bb}", 0.0)))
        rows[bb] = {"mean_late_solve": round(_mean(solves), 6), "mean_late_par2": round(_mean(pars), 4),
                    "mean_cpu_s": round(_mean(cpus), 4) if cpus else 0.0, "per_seed": per}
    best = sorted(B_GRID, key=lambda x: (-rows[x]["mean_late_solve"], rows[x]["mean_late_par2"], rows[x]["mean_cpu_s"]))[0]
    return {"rule": "max mean late solve (R1a, R2a, R3a), then min mean PAR-2, then min CPU", "candidates": rows,
            "selected_b": int(best)}


def run_seed(seed: int, *, mode: str, b: int, workers: int, dev_grid: tuple[int, ...] = B_GRID,
             only: tuple[str, ...] = ()) -> tuple[dict, dict]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed, mode, b, dev_grid)
    if only:
        jobs = [j for j in jobs if j[0] in only]
    print(f"\nRunning Phase K-Dyna seed={seed} ({len(jobs)} jobs, workers={workers}, B={b})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            raw = list(ex.map(_run_job, jobs))
    else:
        raw = [_run_job(j) for j in jobs]
    rt: dict[str, Any] = {"seed": seed, "job_wall_s": {}, "job_cpu_s": {}, "job_peak_rss_kib": {},
                          "latencies_ms": {}, "stage_costs": {}}
    runs: dict[str, Any] = {}
    resume, ident = {}, None
    for tag, r, w_s, c_s, rss in raw:
        rt["job_wall_s"][tag], rt["job_cpu_s"][tag], rt["job_peak_rss_kib"][tag] = w_s, c_s, rss
        kind = tag.split("/")[0]
        if kind == "arm":
            name = tag[4:]
            for stg, ll in r.pop("_latencies_ms").items():
                rt["latencies_ms"][f"{name}/{stg}"] = K3R._latency_summary(ll[10:] if len(ll) > 10 else [])
            rt["stage_costs"][name] = r.pop("_stage_costs")
            runs[name] = r
        elif kind == "resume":
            resume[r["arm"]] = r
        else:
            ident = r
    rt["wall_seconds"] = round(time.perf_counter() - w0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - c0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(sum(rt["job_cpu_s"].values()), 4)
    rt["max_worker_peak_rss_kib"] = max(rt["job_peak_rss_kib"].values()) if rt["job_peak_rss_kib"] else 0
    if only:
        return {"seed": seed, "mode": mode, "b": b, "jobs": list(only), "arms": runs, "resume": resume}, rt
    gates_791 = GATES.run_all_gates(GATE_SEED)
    variants = {}
    for bb in (dev_grid if mode == "dev" else (b,)):
        arms_v = {
            "astar_k3_parent": runs["astar_k3_parent"],
            "dyna2_entity_full": runs[f"dyna2_entity_full/B{bb}"],
            "dyna2_no_entity_analogy": runs["dyna2_no_entity_analogy"],
            "dyna2_temp_only_no_consolidate": runs["dyna2_temp_only_no_consolidate"],
            "dyna2_b0": runs["dyna2_b0"],
            "dyna2_mlp_comparator": runs["dyna2_mlp_comparator"],
        }
        variants[f"B{bb}"] = evaluate_smoke_gates(arms_v, resume, ident, gates_791)
    sci = {"seed": seed, "mode": mode, "b": b, "arms": runs, "resume": resume, "identity": ident,
           "gates_791": gates_791, "variants": variants}
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K-Dyna runner")
    ap.add_argument("--mode", choices=("gates", "dev", "smoke", "confirm", "select"), default="gates")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None, help="dev mode: one of DEV_SEEDS")
    ap.add_argument("--out", type=str, default=None, help="dev / select mode: directory outside reports/")
    ap.add_argument("--b", type=int, default=192, help="dev mode: B for ablation arms and resume")
    ap.add_argument("--jobs", type=str, default="", help="dev mode: comma-separated job tags to run")
    args = ap.parse_args()
    if args.mode == "gates":
        res = GATES.run_all_gates(GATE_SEED)
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            raise SystemExit(1)
        return
    if args.mode == "select":
        if not args.out:
            raise SystemExit("--mode select needs --out (the development directory)")
        sel = select_b(Path(args.out))
        (Path(args.out) / "selection.json").write_text(json.dumps(sel, indent=1, sort_keys=True), encoding="utf-8")
        print(json.dumps(sel, indent=2))
        return
    if args.mode == "dev":
        if args.seed not in DEV_SEEDS or not args.out or Path(args.out).resolve().is_relative_to((REPO_ROOT / "reports").resolve()):
            raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS} and --out outside reports/")
        b = int(args.b)
    else:
        if args.jobs or args.seed is not None or args.out is not None:
            raise SystemExit("--jobs / --seed / --out are dev-mode options")
        if SELECTED_B is None or not FROZEN_PHASE_KDYNA_CORE_SHA256:
            raise SystemExit("smoke and confirmation need FROZEN_PHASE_KDYNA_CORE_SHA256 and SELECTED_B recorded")
        b = int(SELECTED_B)
    if args.mode == "confirm" and os.environ.get("PHASE_KDYNA_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 816-820 require PHASE_KDYNA_CONFIRM_APPROVED=1.")
    import experiments.phase_i1_contract as p1
    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce=args.mode != "dev")
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    only = tuple(x for x in args.jobs.split(",") if x)
    results = [run_seed(s, mode=args.mode, b=b, workers=workers, only=only) for s in seeds]
    out_dir = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    sci_path = out_dir / f"phase-kdyna-{args.mode}.json.gz"
    rt_path = out_dir / f"phase-kdyna-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps({"design": DESIGN_DOC, "mode": args.mode, "seeds": list(seeds), "b": b,
                             "phase_kdyna_core_sha256": audit["phase_kdyna_core"]["core_sha256"],
                             "freeze_audit": audit, "per_seed": {s["seed"]: s for s, _ in results}},
                            sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "design": DESIGN_DOC, "mode": args.mode, "seeds": list(seeds), "b": b, "git_at_start": git_start,
        "git_at_end": p1._git_info(), "command": " ".join(sys.argv),
        "source_hashes": {n: sha256((REPO_ROOT / n).read_bytes()) for n in (
            DESIGN_DOC, "experiments/phase_kdyna_contract.py", "experiments/phase_kdyna_gates.py")},
        "selection_ledger": LEDGER, "python": sys.version, "numpy": np.__version__,
        "blas_backend": p1._blas_backend(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "workers": workers, "threads_per_worker": 1, "mp_start_method": "spawn",
        "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "per_seed": {r["seed"]: r for _, r in results},
    }
    rt_path.write_text(json.dumps(rt_payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"\nWrote {sci_path} and {rt_path}")


if __name__ == "__main__":
    main()
