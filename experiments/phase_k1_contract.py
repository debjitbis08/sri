"""Phase K.1 evaluation runner (docs/phase-k1-contract.md; program docs/phase-k-program.md §3).

  1. Freeze audits: SHA-256 lock on `src/phase_k_core/` (`FROZEN_PHASE_K1_CORE_SHA256`), all historical core
     locks (Phase J / I.2 / I / trained / general + adapters, reused read-only), and the static
     language-independence audit of `src/phase_k_core/` (the Phase J audit applied to the new package).
  2. Arms (11 jobs) over the K.1 stream S1 -> S2 -> S3a/b/c -> S4, plus the PI04 mid-S3 resume job.
  3. Deterministic receipt `reports/phase-k1-{mode}.json.gz` (mtime=0) + separate runtime receipt.

Seed policy: DEV_SEEDS 761-764 (dev mode writes outside reports/), smoke = 765 only. Confirmation seeds
766-770 need explicit human approval (`PHASE_K1_CONFIRM_APPROVED=1`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from experiments.phase_k1_worlds import STAGE_EPISODES, episode_world, stage_schemas
from src.general_core import compute_core_sha256
from src.phase_k_core import Config, PhaseK1Agent
from src.phase_k_core.api import (
    EP_ALIGN_DONE, EP_FALLBACK, EP_PROBES, EP_SURPRISE, PERSISTENT_BUDGET_BYTES, ST_CANON_W, ST_DESTRUCT, ST_INFER,
    ST_OPT, ST_OVR_W, ST_PROBES, ST_REBUILDS, ST_SOLVE_ITERS, ST_SOLVES, ST_SURPRISE, ST_XSOLVES,
)
from src.phase_k_core.state import Rng, pair_code, phi_of_pairs

FROZEN_PHASE_K1_CORE_SHA256 = "e7f2b610534dfe597c69c8f43338f5a736ca8814813a21f4b401fc1917d64ca9"
FROZEN_PHASE_J_CORE_SHA256 = "1ce694ec036d4982c324eda5ac06468082a8e095c347e71ade8f2f0def5c6b6a"

DEV_SEEDS: tuple[int, ...] = (761, 762, 763, 764)
SMOKE_SEEDS: tuple[int, ...] = (765,)
CONFIRM_SEEDS: tuple[int, ...] = (766, 767, 768, 769, 770)
CONTRACT_DOC = "docs/phase-k1-contract.md"
S3 = ("S3a", "S3b", "S3c")

ARM_CONFIG: dict[str, dict[str, int]] = {
    "k1_relmatrix_full": {},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "cold_start_k1": {},
    "no_analogy_ablation": {"use_align": 0},
    "zero_train_analogy_probe": {},
    "rigid_analogy_no_override": {"use_override": 0},
    "no_backward_sweep_ablation": {"sweep": 0},
    "tabular_lrta_star_baseline": {"planner_lrta": 1, "use_align": 0},
    "destructive_global_update_ablation": {"use_override": 0, "destructive": 1, "ewc_mode": 2},
    "naive_ewc_overwrite_control": {"ewc_mode": 1},
    "untrained_random_weights_core": {"freeze_weights": 1},
}
# (stage, fresh agent before this stage, weights frozen during this stage)
FULL_STREAM = [("S1", False, False), ("S2", False, False), ("S3a", False, False), ("S3b", False, False),
               ("S3c", False, False), ("S4_S1", False, True), ("S4_S2", False, True)]
ARM_PLAN: dict[str, list[tuple[str, bool, bool]]] = {
    "k1_relmatrix_full": FULL_STREAM,
    "fair_adapted_mlp_numeric": FULL_STREAM,
    "cold_start_k1": [("S2", True, False), ("S3a", True, False), ("S3b", True, False), ("S3c", True, False)],
    "no_analogy_ablation": FULL_STREAM[:5],
    "zero_train_analogy_probe": [("S1", False, False), ("S2", False, True)],
    "rigid_analogy_no_override": FULL_STREAM[:5],
    "no_backward_sweep_ablation": FULL_STREAM[:5],
    "tabular_lrta_star_baseline": [("S1", True, False), ("S2", True, False), ("S3a", True, False),
                                   ("S3b", True, False), ("S3c", True, False)],
    "destructive_global_update_ablation": FULL_STREAM,
    "naive_ewc_overwrite_control": FULL_STREAM,
    "untrained_random_weights_core": [("S1", False, True), ("S2", False, True), ("S3a", False, True),
                                      ("S3b", False, True), ("S3c", False, True)],
}
EARLY_EPS = {"S2": 4, "S3a": 6, "S3b": 6, "S3c": 6}


def make_agent(arm: str, seed: int) -> PhaseK1Agent:
    return PhaseK1Agent(Config(seed=seed, **ARM_CONFIG[arm]))


# ---------------------------------------------------------------------------
# Static audits
# ---------------------------------------------------------------------------


def verify_language_independence() -> dict[str, Any]:
    """The Phase J static audit (frozen, imported read-only) applied to `src/phase_k_core/`."""
    import experiments.phase_j_contract as pj

    return pj.verify_language_independence(REPO_ROOT / "src" / "phase_k_core")


def verify_freeze(*, enforce_k1_lock: bool = True) -> dict[str, Any]:
    import experiments.phase_j_contract as pj

    hist = pj.verify_freeze(enforce_j_lock=True)
    k1 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_core")
    if enforce_k1_lock and k1["core_sha256"] != FROZEN_PHASE_K1_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_k_core/ SHA is {k1['core_sha256']}, expected {FROZEN_PHASE_K1_CORE_SHA256}")
    li = verify_language_independence()
    if not li["passed"]:
        raise RuntimeError(f"LANGUAGE-INDEPENDENCE AUDIT FAILED: {li['violations'][:5]}")
    return {
        "phase_k_core_freeze": k1, "core_freeze_verified": bool(enforce_k1_lock), "language_independence": li,
        "phase_j_core_sha256": hist["phase_j_core_freeze"]["core_sha256"], "phase_i2_core_sha256": hist["phase_i2_core_sha256"],
        "historical": hist["historical"], "adapter_audits": hist["adapter_audits"],
    }


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------


def run_stage(agent: PhaseK1Agent, seed: int, stage: str, schemas: dict, ep_range: range | None = None) -> dict[str, Any]:
    eps = ep_range if ep_range is not None else range(STAGE_EPISODES[stage])
    out: dict[str, Any] = {"stage": stage, "ep_solved": [], "ep_steps": [], "ep_optimal": [], "ep_budget": [],
                           "ep_probes": [], "ep_surprises": [], "ep_align_done_step": [], "ep_fallback_steps": []}
    n_lat = len(agent.step_latencies_ms)
    st0 = agent.stats.copy()
    w0, c0 = time.perf_counter(), time.process_time()
    for ep in eps:
        w = episode_world(seed, stage, ep, schemas)
        agent.begin_episode()
        solved = False
        while w.steps < w.max_steps and not solved:
            raw = agent.select(w.observe())
            solved = w.step(w.canon_of_raw(raw))
            agent.observe(w.observe())
        out["ep_probes"].append(int(agent.ep[EP_PROBES]))
        out["ep_surprises"].append(int(agent.ep[EP_SURPRISE]))
        out["ep_align_done_step"].append(int(agent.ep[EP_ALIGN_DONE]))
        out["ep_fallback_steps"].append(int(agent.ep[EP_FALLBACK]))
        agent.end_episode()
        out["ep_solved"].append(int(solved))
        out["ep_steps"].append(int(w.steps))
        out["ep_optimal"].append(int(w.optimal))
        out["ep_budget"].append(int(w.max_steps))
    n = len(out["ep_solved"])
    half = n // 2
    sol = np.asarray(out["ep_solved"], dtype=np.float64)
    out["late_solve_rate"] = round(float(sol[half:].mean()), 6) if n else None
    out["overall_solve_rate"] = round(float(sol.mean()), 6) if n else None
    k = EARLY_EPS.get(stage, 0)
    if k:
        out["early_solve_rate"] = round(float(sol[:k].mean()), 6)
        out["early_mean_steps"] = round(float(np.mean(out["ep_steps"][:k])), 4)
    d = agent.stats - st0
    out["counters"] = {"inference_calls": int(d[ST_INFER]), "probes": int(d[ST_PROBES]), "surprises": int(d[ST_SURPRISE]),
                       "value_solves": int(d[ST_SOLVES]), "explore_solves": int(d[ST_XSOLVES]),
                       "solve_sweeps": int(d[ST_SOLVE_ITERS]), "graph_rebuilds": int(d[ST_REBUILDS]),
                       "optimizer_steps": int(d[ST_OPT]), "canon_writes": int(d[ST_CANON_W]),
                       "override_writes": int(d[ST_OVR_W]), "destructive_writes": int(d[ST_DESTRUCT])}
    out["_latencies_ms"] = list(agent.step_latencies_ms[n_lat:])
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out


def _roundtrip_audit(agent: PhaseK1Agent, arm: str, seed: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999)
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    return {"persistent_bytes": len(blob), "budget_bytes": PERSISTENT_BUDGET_BYTES,
            "within_budget": bool(len(blob) < PERSISTENT_BUDGET_BYTES), "roundtrip_sha_exact": bool(sha1 == sha2),
            "sha256": sha1}


def _scorer_kind_accuracy(agent: PhaseK1Agent, schemas: dict) -> dict[str, Any]:
    """Perimeter-side diagnostic: scorer contact classes for the S1 scope's prototypes (wall, crate, goal)."""
    sc = schemas["S1"]
    s = agent.kin.find_scope(np.sort(sc.act_ids))
    if s < 0:
        return {"n": 0, "accuracy": None}
    truth = {pair_code(sc.k_kind, sc.kind_vals["wall"]): 2, pair_code(sc.k_kind, sc.kind_vals["crate"]): 1,
             pair_code(sc.k_kind, sc.kind_vals["goal"]): 0}
    hits = n = 0
    for k in range(1, int(agent.kin.p_n[s])):
        code = int(agent.kin.p_pairs[s, k, 0])
        if code not in truth:
            continue
        pp, pu = agent.scorer.predict(s, phi_of_pairs(agent.kin.p_pairs[s, k]))
        cls = 0 if pp >= 0.5 else (1 if pu >= 0.5 else 2)
        hits += int(cls == truth[code])
        n += 1
    return {"n": n, "accuracy": round(hits / n, 6) if n else None}


def _composition(agent: PhaseK1Agent, seed: int) -> dict[str, Any]:
    """k-step unsnapped operator rollouts on the canonical ego table (both probe models in one scorer)."""
    kin = agent.kin
    if int(kin.c_n[0]) == 0 or int(agent.scorer.probe_trained[0]) == 0:
        return {"trained": False}
    rng = Rng(seed * 31 + 5)
    comp: dict[str, Any] = {"trained": True}
    for k in (1, 4, 5, 6):
        rel, mlp = agent.scorer.probe_composition(kin.c_next[0], int(kin.c_nact[0]), k, 200, rng)
        comp[str(k)] = {"relmatrix": round(rel, 6), "mlp": round(mlp, 6)}
    return comp


def run_arm(arm: str, seed: int) -> dict[str, Any]:
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed)
    res: dict[str, Any] = {"arm": arm, "stages": {}, "audits": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    for stage, fresh, frozen in ARM_PLAN[arm]:
        if fresh:
            agent = make_agent(arm, seed)
        agent.set_frozen(frozen)
        if stage == "S4_S1" and "S3c" in res["stages"]:
            res["scorer_s1_kind_accuracy_post_s3"] = _scorer_kind_accuracy(agent, schemas)
        r = run_stage(agent, seed, stage, schemas)
        lat[stage] = r.pop("_latencies_ms")
        costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}
        r["weights_frozen"] = bool(frozen)
        r["fresh_agent"] = bool(fresh)
        res["stages"][stage] = r
        if stage == "S1" and not frozen:
            res["scorer_s1_kind_accuracy_post_s1"] = _scorer_kind_accuracy(agent, schemas)
            if arm == "k1_relmatrix_full":
                res["group_composition_probe"] = _composition(agent, seed)
        res["audits"][stage] = _roundtrip_audit(agent, arm, seed)
    if arm == "k1_relmatrix_full":
        kin = agent.kin
        res["group_composition_probe_end_of_stream"] = _composition(agent, seed)
        res["canon_bank"] = {"entries": int(kin.c_n[0]), "sigma": kin.c_sig[0, : int(kin.c_nact[0])].round(4).tolist(),
                             "J_inverse": kin.c_J[0, : int(kin.c_nact[0]), : int(kin.c_nact[0]), 1].round(4).tolist()}
    res["final_counters"] = {"scopes": int(agent.kin.s_n[0]), "canon_entries": int(agent.kin.c_n[0]),
                             "override_entries": int(agent.ovr.count[0]), "override_dropped": int(agent.ovr.dropped[0]),
                             "aligned_scopes": int(sum(agent.kin.aligned(s) for s in range(int(agent.kin.s_n[0]))))}
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    return res


def midstream_equivalence(seed: int) -> dict[str, Any]:
    """PI04 gate: save at the S3a episode-6 boundary; continue S3a 6-11 + S3b uninterrupted vs from a reload."""
    schemas = stage_schemas(seed)
    a = make_agent("k1_relmatrix_full", seed)
    for st in ("S1", "S2"):
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "S3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    b = make_agent("k1_relmatrix_full", seed + 999)
    b.import_persistent_state(blob)
    ra = [run_stage(a, seed, "S3a", schemas, range(6, 12)), run_stage(a, seed, "S3b", schemas)]
    rb = [run_stage(b, seed, "S3a", schemas, range(6, 12)), run_stage(b, seed, "S3b", schemas)]
    pa = [x for x in a.scorer.params()] + [a.kin.c_next, a.ovr.n]
    pb = [x for x in b.scorer.params()] + [b.kin.c_next, b.ovr.n]
    md = max(float(np.max(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)))) for x, y in zip(pa, pb))
    sha_eq = a.persistent_state_sha256() == b.persistent_state_sha256()
    eq = all(x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"] for x, y in zip(ra, rb))
    return {"max_abs_param_diff": md, "state_sha_equal": bool(sha_eq), "episodes_equal": bool(eq),
            "checkpoint_bytes": len(blob), "passed": bool(md == 0.0 and sha_eq and eq)}


# ---------------------------------------------------------------------------
# Jobs, pass bars, orchestration
# ---------------------------------------------------------------------------


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    tag, spec = job
    w0, c0 = time.perf_counter(), time.process_time()
    if spec["kind"] == "arm":
        res = run_arm(spec["arm"], spec["seed"])
        summ = " ".join(f"{k}={v['late_solve_rate']:.2f}" for k, v in res["stages"].items())
    else:
        res = midstream_equivalence(spec["seed"])
        summ = f"passed={res['passed']} max_diff={res['max_abs_param_diff']}"
    w_s, c_s = round(time.perf_counter() - w0, 4), round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summ} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def build_jobs(seed: int) -> list[tuple[str, dict[str, Any]]]:
    jobs = [(f"arm/{a}", {"kind": "arm", "arm": a, "seed": seed}) for a in ARM_CONFIG]
    jobs.append(("pi04/midstream", {"kind": "midstream", "seed": seed}))
    return jobs


def _latency_summary(lats: list[float]) -> dict[str, Any]:
    if not lats:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
    a = np.asarray(lats, dtype=np.float64)
    return {"count": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 4), "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4), "mean_ms": round(float(a.mean()), 4)}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    A = sci["arms"]
    st = {a: v["stages"] for a, v in A.items()}
    full, chk = "k1_relmatrix_full", {}
    s1u = st["untrained_random_weights_core"]["S1"]["late_solve_rate"]
    chk["B1_s1_late_ge_0_95_untrained_le_0_20"] = {
        "passed": bool(st[full]["S1"]["late_solve_rate"] >= 0.95 and s1u <= 0.20),
        "full_late": st[full]["S1"]["late_solve_rate"], "untrained_late": s1u}
    f2 = st[full]["S2"]
    by = {}
    for c in ("cold_start_k1", "no_analogy_ablation"):
        x = st[c]["S2"]
        delta = round(f2["early_solve_rate"] - x["early_solve_rate"], 6)
        ceil = bool(f2["early_solve_rate"] >= 0.90 and f2["early_mean_steps"] <= 0.60 * x["early_mean_steps"])
        by[c] = {"passed": bool(delta >= 0.30 or ceil), "early_delta": delta, "ceiling_clause": ceil,
                 "control_early_solve": x["early_solve_rate"], "control_early_mean_steps": x["early_mean_steps"]}
    chk["B2_s2_early_transfer"] = {"passed": bool(all(v["passed"] for v in by.values()) and f2["late_solve_rate"] >= 0.95),
                                   "full_early_solve": f2["early_solve_rate"], "full_early_mean_steps": f2["early_mean_steps"],
                                   "full_late": f2["late_solve_rate"], "by_control": by}
    z, u = st["zero_train_analogy_probe"]["S2"]["late_solve_rate"], st["untrained_random_weights_core"]["S2"]["late_solve_rate"]
    chk["B3_s2_zero_training_ge_0_85_untrained_le_0_15"] = {"passed": bool(z >= 0.85 and u <= 0.15),
                                                            "zero_train_late": z, "untrained_late": u}
    per = {w: {"full_late": st[full][w]["late_solve_rate"], "rigid_late": st["rigid_analogy_no_override"][w]["late_solve_rate"]} for w in S3}
    chk["B4_s3_override_over_rigid_bias"] = {
        "passed": all(v["full_late"] >= 0.85 and v["rigid_late"] <= 0.35 and v["full_late"] - v["rigid_late"] >= 0.50 for v in per.values()),
        "by_subworld": per}

    def s3_steps(arm: str) -> float:
        return float(np.mean([np.mean(st[arm][w]["ep_steps"][:6]) for w in S3]))

    fs, cs, ls = s3_steps(full), s3_steps("cold_start_k1"), s3_steps("tabular_lrta_star_baseline")
    fb, nb = st[full]["S3b"], st["no_backward_sweep_ablation"]["S3b"]
    sweep_ok = bool(fb["overall_solve_rate"] - nb["overall_solve_rate"] >= 0.35
                    or np.mean(fb["ep_steps"]) <= 0.65 * np.mean(nb["ep_steps"]))
    chk["B5_s3_synergy_vs_cold_lrta_and_sweep"] = {
        "passed": bool(fs <= 0.75 * cs and fs <= 0.75 * ls and sweep_ok),
        "full_mean_steps_eps1_6": round(fs, 4), "cold_mean_steps_eps1_6": round(cs, 4), "lrta_mean_steps_eps1_6": round(ls, 4),
        "s3b_full_solve": fb["overall_solve_rate"], "s3b_no_sweep_solve": nb["overall_solve_rate"],
        "s3b_full_mean_steps": round(float(np.mean(fb["ep_steps"])), 4), "s3b_no_sweep_mean_steps": round(float(np.mean(nb["ep_steps"])), 4),
        "sweep_clause": sweep_ok}
    r1, r2 = st[full]["S4_S1"]["overall_solve_rate"], st[full]["S4_S2"]["overall_solve_rate"]
    d = st["destructive_global_update_ablation"]
    chk["B6_s4_retention_ge_0_95"] = {"passed": bool(r1 >= 0.95 and r2 >= 0.95), "full_s4_s1": r1, "full_s4_s2": r2,
                                      "destructive_s4_s1": d["S4_S1"]["overall_solve_rate"],
                                      "destructive_s4_s2": d["S4_S2"]["overall_solve_rate"],
                                      "naive_ewc_s4_s1": st["naive_ewc_overwrite_control"]["S4_S1"]["overall_solve_rate"],
                                      "naive_ewc_s4_s2": st["naive_ewc_overwrite_control"]["S4_S2"]["overall_solve_rate"]}
    gaps = {w: round(st["fair_adapted_mlp_numeric"][w]["late_solve_rate"] - st[full][w]["late_solve_rate"], 6)
            for w in ("S1", "S2") + S3}
    comp = A[full]["group_composition_probe"]
    comp_ok = bool(comp.get("trained")) and all(comp[k]["relmatrix"] >= comp[k]["mlp"] for k in ("4", "5", "6"))
    chk["B7_fair_mlp_parity_and_composition"] = {"passed": bool(all(g <= 0.10 for g in gaps.values()) and comp_ok),
                                                 "mlp_minus_full_late": gaps, "group_composition": comp}
    p50 = {k: v["p50_ms"] for k, v in rt["latencies_ms"].items() if v["p50_ms"] is not None}
    p95 = {k: v["p95_ms"] for k, v in rt["latencies_ms"].items() if v["p95_ms"] is not None}
    chk["B8_latency_and_wall"] = {
        "passed": bool(max(p50.values()) <= 2.0 and max(p95.values()) <= 6.0 and rt["wall_seconds"] <= 180.0),
        "max_p50_ms": max(p50.values()), "max_p50_track": max(p50, key=p50.get), "max_p95_ms": max(p95.values()),
        "max_p95_track": max(p95, key=p95.get), "seed_wall_s": rt["wall_seconds"],
        "tracks_over_p50": sorted(k for k, v in p50.items() if v > 2.0), "tracks_over_p95": sorted(k for k, v in p95.items() if v > 6.0)}
    bad = sorted(f"{a}/{s}" for a, v in A.items() for s, au in v["audits"].items() if not (au["within_budget"] and au["roundtrip_sha_exact"]))
    mx = max(au["persistent_bytes"] for v in A.values() for au in v["audits"].values())
    chk["B9_pi04_budget_roundtrip_midstream"] = {"passed": bool(not bad and sci["pi04_midstream"]["passed"]),
                                                 "failed_audits": bad, "max_bytes": mx, "midstream": sci["pi04_midstream"]}
    unt = {s: v["counters"]["inference_calls"] for s, v in st["untrained_random_weights_core"].items()}
    chk["B10_language_independence_locks_untrained_inference"] = {
        "passed": bool(sci["language_independence_passed"] and all(x > 0 for x in unt.values())),
        "language_independence_passed": sci["language_independence_passed"], "untrained_inference_calls": unt}
    return {"all_passed": all(c["passed"] for c in chk.values()), "passed_count": sum(1 for c in chk.values() if c["passed"]),
            "total_checks": len(chk), "checks": chk}


def run_seed(seed: int, *, workers: int, li_passed: bool, only: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed)
    if only:
        jobs = [j for j in jobs if j[0].startswith(only)]
    print(f"\nRunning Phase K.1 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            raw = list(ex.map(_run_job, jobs))
    else:
        raw = [_run_job(j) for j in jobs]
    rt: dict[str, Any] = {"seed": seed, "workers": workers, "job_wall_s": {}, "job_cpu_s": {}, "job_peak_rss_kib": {},
                          "latencies_ms": {}, "stage_costs": {}}
    arms: dict[str, Any] = {}
    mid = None
    agg = 0.0
    for tag, r, w_s, c_s, rss in raw:
        rt["job_wall_s"][tag], rt["job_cpu_s"][tag], rt["job_peak_rss_kib"][tag] = w_s, c_s, rss
        agg += c_s
        if tag.startswith("arm/"):
            for st, ll in r.pop("_latencies_ms").items():
                rt["latencies_ms"][f"{r['arm']}/{st}"] = _latency_summary(ll)
            rt["stage_costs"][r["arm"]] = r.pop("_stage_costs")
            arms[r["arm"]] = r
        else:
            mid = r
    rt["wall_seconds"] = round(time.perf_counter() - w0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - c0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg, 4)
    rt["max_worker_peak_rss_kib"] = max(rt["job_peak_rss_kib"].values()) if rt["job_peak_rss_kib"] else None
    sci: dict[str, Any] = {"seed": seed, "arms": arms, "pi04_midstream": mid, "language_independence_passed": li_passed}
    if only is None:
        sci["pass_bars"] = evaluate_pass_bars(sci, rt)
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K.1 evaluation runner")
    ap.add_argument("--mode", choices=("smoke", "confirm", "dev"), default="smoke")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--seed", type=int, default=None, help="dev mode only: one of DEV_SEEDS")
    ap.add_argument("--out", type=str, default=None, help="dev mode only: output directory (not reports/)")
    ap.add_argument("--only", type=str, default=None, help="dev mode only: run jobs whose tag starts with this prefix")
    args = ap.parse_args()
    if args.mode == "dev":
        if args.seed not in DEV_SEEDS or not args.out or Path(args.out).resolve().is_relative_to((REPO_ROOT / "reports").resolve()):
            raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS} and --out outside reports/")
    elif args.seed is not None or args.out is not None or args.only is not None:
        raise SystemExit("--seed/--out/--only are only valid in dev mode")
    if args.mode == "confirm" and os.environ.get("PHASE_K1_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 766-770 need explicit human approval (set PHASE_K1_CONFIRM_APPROVED=1).")
    import experiments.phase_i1_contract as p1

    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_k1_lock=args.mode != "dev")
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers, li_passed=bool(audit["language_independence"]["passed"]), only=args.only) for s in seeds]
    sci_payload = {"contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds),
                   "phase_k_core_sha256": audit["phase_k_core_freeze"]["core_sha256"], "freeze_audit": audit,
                   "per_seed": {s["seed"]: s for s, _ in results}}
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-k1-{args.mode}.json.gz"
    rt_path = reports / f"phase-k1-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds), "git_at_start": git_start, "git_at_end": p1._git_info(),
        "phase_k_core_sha256": audit["phase_k_core_freeze"]["core_sha256"], "command": " ".join(sys.argv),
        "python": sys.version, "numpy": np.__version__, "blas_backend": p1._blas_backend(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "workers": workers, "mp_start_method": "spawn", "threads_per_worker": 1,
        "dtype": "float64 (scorer parameters), int64 (tables, graph)", "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
        "latency_scope": "select + observe per environment step (perception, model rebuild/solve when triggered, learning "
                         "updates); excludes end-of-episode scorer training, reported under stage costs",
        "per_seed": {r["seed"]: r for _, r in results},
    }
    rt_path.write_text(json.dumps(rt_payload, sort_keys=True, indent=1), encoding="utf-8")
    print(f"\nWrote {sci_path} ({sci_path.stat().st_size} B) and {rt_path}")
    for s, _ in results:
        pb = s.get("pass_bars")
        if pb:
            print(f"\nSeed {s['seed']} pass bars: {pb['passed_count']}/{pb['total_checks']} (all_passed={pb['all_passed']})")
            for k, v in pb["checks"].items():
                print(f"  [{'PASS' if v['passed'] else 'FAIL'}] {k}")


if __name__ == "__main__":
    main()
