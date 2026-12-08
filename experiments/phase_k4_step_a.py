"""Phase K.4 Step (a) runner (docs/phase-k4-design.md §5–§6).

Modes:
  --mode gates   the six startup gates G-K4-1 .. G-K4-6 on gate seed 791 (experiments/phase_k4_gates.py);
                 writes runs/phase_k4_dev/gates-791.json (deterministic) + gates-791-runtime.json.
  --mode dev     one development seed in DEV_SEEDS = 801..804 across the 14 single-factor arms of §5.2 on the
                 S1 -> ... -> R3c -> R4 stream (experiments/phase_k3_worlds.py), plus the mid-R3 PI07 resume job.
                 Refuses to start unless the gate receipt records every gate passed and every unit test passed
                 (--tests-receipt, written by the caller from the unittest run). Outputs stay under runs/phase_k4_dev/.
There is no smoke or confirmation mode: Step (a) never touches 805-810.

--trace (dev mode, for visualisation and diagnosis) also writes step-a-<seed>-trace.json.gz: for every main-stream
episode of the k4_relmatrix_full arm, the world's starting state and, per step, the raw and canonical action, the
agent's controller and the world state after the step. It only reads public world attributes and agent.ctl, so the
science receipt is unchanged; cloned R2b probe episodes and the resume job are not traced. Size: O(total steps x world
state size).

Every invocation must be wrapped in experiments/k4_cost_ledger.py. Deterministic results and nondeterministic
timing are written to separate files.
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
from experiments.phase_k3_worlds import STAGE_EPISODES, episode_world, stage_schemas  # noqa: E402
from src.phase_k4_core import Config, PhaseK4Agent  # noqa: E402
from src.phase_k4_core import api as API  # noqa: E402
from src.phase_k4_core.persist import sha256  # noqa: E402

GATE_SEED: int = 791
DEV_SEEDS: tuple[int, ...] = (801, 802, 803, 804)
RESERVED_SEEDS: tuple[int, ...] = (805, 806, 807, 808, 809, 810)  # smoke + confirmation: never used in Step (a)
DESIGN_DOC = "docs/phase-k4-design.md"
CORE_DIR = REPO_ROOT / "src" / "phase_k4_core"
OUT_DIR = REPO_ROOT / "runs" / "phase_k4_dev"
LEDGER = "runs/phase_k4_dev/dev_ledger.jsonl"
MAIN, R4 = K3R.MAIN, K3R.R4

ARM_CONFIG: dict[str, dict[str, int]] = {
    "k4_relmatrix_full": {},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "symbolic_tabular_planner_baseline": {"backend": 2},
    "primitive_brtdp_no_options_ablation": {"use_options": 0},
    "physical_only_no_belief_ablation": {"use_belief": 0},
    "no_entity_analogy_ablation": {"use_entity_analogy": 0, "consolidate_analogy": 0},
    "no_operator_align_ablation": {},
    "zero_train_transfer_probe": {},
    "no_her_slice_ablation": {"use_her_slice": 0},
    "no_override_ablation": {"use_override": 0},
    "observational_no_confirm_ablation": {"require_intervention": 0},
    "tabular_lrta_star_baseline": {"planner_lrta": 1, "use_align": 0},
    "destructive_global_update_ablation": {"use_override": 0, "destructive": 1, "ewc_mode": 2},
    "untrained_random_weights_core": {"freeze_weights": 1, "learn_transitions": 0},
}
ARMS = tuple(ARM_CONFIG)
# (stage, fresh agent before this stage, weights frozen during this stage): the K.3 plans of the same-named arms
FULL_STREAM = [(st, False, False) for st in MAIN] + [(st, False, True) for st in R4]
ARM_PLAN: dict[str, list[tuple[str, bool, bool]]] = {a: FULL_STREAM for a in ARMS}
ARM_PLAN["no_operator_align_ablation"] = K3R.TO_R3
ARM_PLAN["zero_train_transfer_probe"] = K3R.TO_R2B
ARM_PLAN["no_her_slice_ablation"] = K3R.TO_R1C
ARM_PLAN["no_override_ablation"] = K3R.TO_R3
ARM_PLAN["observational_no_confirm_ablation"] = K3R.TO_R3
ARM_PLAN["tabular_lrta_star_baseline"] = K3R.ARM_PLAN["tabular_lrta_star_baseline"]
ARM_PLAN["untrained_random_weights_core"] = K3R.ARM_PLAN["untrained_random_weights_core"]
NO_ALIGN_IN = {"no_operator_align_ablation": ("N2", "R2a", "R3a", "R3b")}
ZT_FROZEN = K3R.ZT_FROZEN
CLONE_ARMS = {"k4_relmatrix_full", "fair_adapted_mlp_numeric", "symbolic_tabular_planner_baseline"}
CT_NAMES = ("none", "probe", "wait", "value_policy", "follow", "unused5", "unused6", "kin_probe", "ix_probe",
            "fallback", "lrta", "brtdp_goal", "bfs_free", "bfs_any", "bfs_novel", "bfs_ix")
DC_NAMES = ("goal_replans", "brtdp_trials", "kinwave_waves", "analogy_updates", "analogy_contradictions",
            "concepts_consolidated", "concepts_registered")
MODE_NAMES = ("XT_GOAL", "XT_FREE", "XT_ANY", "XT_NOVEL", "XT_IX")


def make_agent(arm: str, seed: int) -> PhaseK4Agent:
    return PhaseK4Agent(Config(seed=seed, **ARM_CONFIG[arm]))


_TRACE: list | None = None  # set in a worker process when its job is traced
_TRACE_SKIP = frozenset({"sc", "rng", "schema", "prompt"})
_TRACE_STATIC = frozenset({"lay", "max_steps", "optimal", "actions", "target", "gate_t", "lever_trap", "spoil"})


def _js(x: Any, depth: int = 0) -> Any:
    """JSON-ready copy of a world value: numbers, strings, arrays, sequences and the public fields of plain objects."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (np.integer, np.bool_)):
        return int(x)
    if isinstance(x, np.floating):
        return round(float(x), 6)
    if isinstance(x, np.ndarray):
        return x.astype(np.int64).tolist() if x.dtype == bool else x.tolist()
    if isinstance(x, (list, tuple)):
        return [_js(v, depth + 1) for v in x]
    if isinstance(x, dict):
        return {str(k): _js(v, depth + 1) for k, v in x.items()}
    if depth < 3 and hasattr(x, "__dict__") and not isinstance(x, np.random.Generator):
        return {k: _js(v, depth + 1) for k, v in vars(x).items()
                if not k.startswith("_") and k not in _TRACE_SKIP and not callable(v)}
    return None


def _world_state(w, static: bool) -> dict[str, Any]:
    return {k: _js(v) for k, v in vars(w).items()
            if not k.startswith("_") and k not in _TRACE_SKIP and (k in _TRACE_STATIC) == static and not callable(v)}


def late_mask(stage: str, idx: np.ndarray) -> np.ndarray:
    n = idx.size
    if stage == "N2":
        return (idx % WD.N2_EPS_PER_DOMAIN) != 0
    if stage == "R2a":
        return (idx % WD.R2A_EPS_PER_DOMAIN) == 2
    if stage == "R3c":
        return idx >= WD.R3C_SOURCE
    return np.arange(n) >= n // 2


def run_episode(agent: PhaseK4Agent, w) -> dict[str, Any]:
    agent.begin_episode()
    relational = isinstance(w, WD.RelWorld)
    lever_pulls = 0
    prompt = -1
    plan0 = agent.ep_plan.copy()
    tr = None
    if _TRACE is not None:
        tr = {"world": type(w).__name__, "static": _world_state(w, True), "start": _world_state(w, False), "steps": []}
    while not w.done():
        raw = agent.select(w.observe())
        if prompt < 0:
            prompt = int(agent._memo[1].goal_kind == API.GK_PROMPT)
        canon = w.canon_of_raw(raw)
        if relational:
            lever_pulls += int(w.actions[canon] == "pull")
        w.step(canon)
        if tr is not None:
            tr["steps"].append({"raw": int(raw), "canon": int(canon), "ctl": int(agent.ctl),
                                "state": _world_state(w, False)})
        agent.observe(w.observe())
    dp = (agent.ep_plan - plan0).tolist()
    rec = {"solved": int(w.solved()), "steps": int(w.steps), "failed": int(getattr(w, "failed", False)),
           "return": round(float(getattr(w, "ret", 0.0)), 6), "probes": int(agent.ep[API.EP_PROBES]),
           "surprises": int(agent.ep[API.EP_SURPRISE]), "plans": int(agent.ep[API.EP_PLANS]),
           "fallback_steps": int(agent.ep[API.EP_FALLBACK]), "ctl": agent.ep_ctl.tolist(), "q": agent.ep_q.tolist(),
           "qmode": agent.ep_qmode.tolist(), "prompt": max(prompt, 0),
           "goal_replans": int(dp[0]), "certified_replans": int(dp[1]), "belief_expansions": int(dp[2])}
    if relational:
        rec["lever_failed"] = int(w.failed)
        rec["lever_pulls"] = lever_pulls
    if tr is not None:
        tr["solved"], tr["n_steps"] = int(rec["solved"]), int(rec["steps"])
        rec["_trace"] = tr
    agent.end_episode()
    return rec


def run_stage(agent: PhaseK4Agent, seed: int, stage: str, schemas: dict, eps: range | None = None) -> dict[str, Any]:
    eps = eps if eps is not None else range(STAGE_EPISODES[stage])
    keys = ("solved", "steps", "failed", "return", "probes", "surprises", "plans", "fallback_steps", "prompt",
            "goal_replans", "certified_replans", "belief_expansions")
    out: dict[str, Any] = {"stage": stage, **{f"ep_{k}": [] for k in keys}, "ep_par2": [], "ep_budget": [],
                           "ep_optimal": [], "ep_ctl": [], "ep_q": [], "ep_qmode": [], "ep_extra": []}
    n_lat = len(agent.step_latencies_ms)
    st0, dc0 = agent.stats.copy(), agent.dyna_cnt.copy()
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
        if _TRACE is not None and "_trace" in r:
            _TRACE.append({"stage": stage, "ep": int(ep), **r.pop("_trace")})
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
    ctl = np.asarray(out["ep_ctl"], dtype=np.int64).reshape(-1, API.N_CT)
    out["controller_steps"] = dict(zip(CT_NAMES, ctl.sum(axis=0).tolist()))
    qm = np.asarray(out["ep_qmode"], dtype=np.int64).reshape(-1, 2, 5)
    out["consults_by_mode"] = dict(zip(MODE_NAMES, qm[:, 0].sum(axis=0).tolist()))
    out["supplied_by_mode"] = dict(zip(MODE_NAMES, qm[:, 1].sum(axis=0).tolist()))
    d = agent.stats - st0
    out["counters"] = {"plans": int(d[API.ST_PLANS]), "bfs_expansions": int(d[API.ST_EXPANSIONS]),
                       "probes": int(d[API.ST_PROBES]), "fallback_steps": int(d[API.ST_RANDOM]),
                       "surprises": int(d[API.ST_SURPRISE]), "inference_calls": int(d[API.ST_INFER]),
                       "optimizer_steps": int(d[API.ST_OPT]), "persistent_writes": int(d[API.ST_PERSIST_W])}
    out["planner_counters"] = dict(zip(DC_NAMES, (agent.dyna_cnt - dc0).tolist()))
    out["n_episodes"] = int(sol.size)
    out["_latencies_ms"] = lat
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out


def r2b_frozen(post_r1c: PhaseK4Agent, seed: int, schemas: dict) -> dict[str, Any]:
    """Strict zero-shot R2b: a frozen clone of the post-R1c agent, reloaded before every episode."""
    sol = []
    h_before = post_r1c.learned_state_sha256()
    for ep in range(STAGE_EPISODES["R2b"]):
        clone = copy.deepcopy(post_r1c)
        clone.set_frozen(True)
        sol.append(run_episode(clone, episode_world(seed, "R2b", ep, schemas))["solved"])
    s = np.asarray(sol, dtype=np.float64)
    return {"ep_solved": [int(x) for x in sol], "solve_rate": round(float(s.mean()), 6),
            "role_reversed_solved": int(s[6:].sum()), "source_unchanged": bool(h_before == post_r1c.learned_state_sha256())}


def roundtrip_audit(agent: PhaseK4Agent, arm: str, seed: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999)
    clone.import_persistent_state(blob)
    return {"persistent_bytes": len(blob), "within_budget": bool(len(blob) < API.PERSISTENT_BUDGET_BYTES),
            "roundtrip_sha_exact": bool(sha1 == clone.persistent_state_sha256())}


def _pop_costs(r: dict, lat: dict, costs: dict, stage: str) -> None:
    lat[stage] = r.pop("_latencies_ms")
    costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}


def run_arm(arm: str, seed: int) -> dict[str, Any]:
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed)
    res: dict[str, Any] = {"arm": arm, "stages": {}, "audits": {}, "isolation": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    post_r1c = None
    zt = arm == "zero_train_transfer_probe"
    for stage, fresh, frozen in ARM_PLAN[arm]:
        if fresh:
            agent = make_agent(arm, seed)
        agent.cfg.use_align = 0 if stage in NO_ALIGN_IN.get(arm, ()) else ARM_CONFIG[arm].get("use_align", 1)
        if stage == "R2a" and (arm in CLONE_ARMS or zt):
            post_r1c = copy.deepcopy(agent)
        if stage == "R2b" and arm in CLONE_ARMS and post_r1c is not None:
            w0, c0 = time.perf_counter(), time.process_time()
            res["r2b_frozen_zero_shot"] = r2b_frozen(post_r1c, seed, schemas)
            costs["R2b_clone"] = {"wall_s": round(time.perf_counter() - w0, 4),
                                  "cpu_s": round(time.process_time() - c0, 4)}
        if zt and stage in ZT_FROZEN:
            if stage in ("N2", "R2a"):
                probe = copy.deepcopy(agent if stage == "N2" else post_r1c)
                probe.set_frozen(True)
            before = K3R._learned_state_hashes(probe)
            r = run_stage(probe, seed, stage, schemas)
            _pop_costs(r, lat, costs, stage)
            r["weights_frozen"] = True
            res["stages"][stage] = r
            after = K3R._learned_state_hashes(probe)
            res["isolation"][stage] = {"learned_state_unchanged": bool(before == after)}
            if stage == "N2":
                agent.set_frozen(False)
                cont = run_stage(agent, seed, "N2", schemas)
                costs["N2_live_continuation"] = {"wall_s": cont["_wall_s"], "cpu_s": cont["_cpu_s"]}
            continue
        agent.set_frozen(frozen)
        before = (agent.learned_state_sha256(), K3R._learned_state_hashes(agent)) if frozen else None
        r = run_stage(agent, seed, stage, schemas)
        if frozen:
            after = (agent.learned_state_sha256(), K3R._learned_state_hashes(agent))
            res["isolation"][stage] = {"learned_state_sha_unchanged": bool(before[0] == after[0]),
                                       "k3_learned_state_unchanged": bool(before[1] == after[1])}
        _pop_costs(r, lat, costs, stage)
        r["weights_frozen"] = bool(frozen)
        r["fresh_agent"] = bool(fresh)
        res["stages"][stage] = r
        res["audits"][stage] = roundtrip_audit(agent, arm, seed)
    bb = K3R._byte_breakdown(agent)
    bb["entity_concept_bank"] = int(sum(x.nbytes for x in agent.bank.arrays()))
    res["persistent_bytes_breakdown"] = bb
    res["scratch_bytes"] = {"option_brtdp": int(agent.brtdp.scratch_bytes()),
                            "temp_analogy": int(agent.ana.scratch_bytes())}
    res["planner_counters_total"] = dict(zip(DC_NAMES, agent.dyna_cnt.tolist()))
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    return res


def resume_check(arm: str, seed: int) -> dict[str, Any]:
    """Fresh-agent PI07 restore at the R3a episode-6 boundary: identical episodes and final PI07 bytes."""
    schemas = stage_schemas(seed)
    a = make_agent(arm, seed)
    for st in MAIN[:8]:
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "R3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    c = make_agent(arm, seed + 999)
    c.import_persistent_state(blob)
    ra = [run_stage(a, seed, "R3a", schemas, range(6, 12)), run_stage(a, seed, "R3b", schemas)]
    rc = [run_stage(c, seed, "R3a", schemas, range(6, 12)), run_stage(c, seed, "R3b", schemas)]
    eq = all(x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"] for x, y in zip(ra, rc))
    same = a.export_persistent_state() == c.export_persistent_state()
    return {"arm": arm, "episodes_equal": bool(eq), "pi07_bytes_equal": bool(same), "checkpoint_bytes": len(blob),
            "passed": bool(eq and same)}


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    global _TRACE
    tag, spec = job
    w0, c0 = time.perf_counter(), time.process_time()
    _TRACE = [] if spec.get("trace") else None
    if spec["kind"] == "arm":
        res = run_arm(spec["arm"], spec["seed"])
    else:
        res = resume_check(spec["arm"], spec["seed"])
    if _TRACE is not None:
        res["_trace"] = _TRACE
        _TRACE = None
    w_s, c_s = round(time.perf_counter() - w0, 4), round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def build_jobs(seed: int, trace: bool = False) -> list[tuple[str, dict[str, Any]]]:
    jobs = [(f"arm/{a}", {"kind": "arm", "arm": a, "seed": seed, "trace": bool(trace and a == "k4_relmatrix_full")})
            for a in ARMS]
    jobs.append(("resume/k4_relmatrix_full", {"kind": "resume", "arm": "k4_relmatrix_full", "seed": seed}))
    return jobs


def _require_clean_gates(gates_receipt: Path, tests_receipt: Path) -> None:
    """AGENTS.md seed hygiene: development seeds only after 100% of unit tests and all six gates pass."""
    if not gates_receipt.exists() or not tests_receipt.exists():
        raise SystemExit("dev mode needs a passing gate receipt and a passing unit-test receipt")
    g = json.loads(gates_receipt.read_text(encoding="utf-8"))
    t = json.loads(tests_receipt.read_text(encoding="utf-8"))
    names = ("G-K4-1", "G-K4-2", "G-K4-3", "G-K4-4", "G-K4-5", "G-K4-6")
    if int(g.get("seed", -1)) != GATE_SEED or not all(g["gates"].get(n, {}).get("passed") is True for n in names):
        raise SystemExit("gate receipt does not show all six gates passed on seed 791")
    if not (int(t.get("failures", 1)) == 0 and int(t.get("errors", 1)) == 0 and int(t.get("skipped", 1)) == 0
            and int(t.get("tests_run", 0)) > 0):
        raise SystemExit("unit-test receipt does not show 100% passing tests")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K.4 Step (a) runner")
    ap.add_argument("--mode", choices=("gates", "dev"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jobs", type=str, default="", help="dev mode: comma-separated job tags to run")
    ap.add_argument("--trace", action="store_true", help="dev mode: write the k4_relmatrix_full step trace")
    ap.add_argument("--tests-receipt", type=str, default=str(OUT_DIR / "unit-tests.json"))
    args = ap.parse_args()
    if args.seed in RESERVED_SEEDS:
        raise SystemExit("seeds 805-810 are reserved; Step (a) never uses them")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import experiments.phase_i1_contract as p1
    t0 = time.perf_counter()
    git_start = p1._git_info()
    if args.mode == "gates":
        if args.seed != GATE_SEED:
            raise SystemExit(f"gates run on seed {GATE_SEED} only")
        from experiments import phase_k4_gates as GATES
        res = GATES.run_all_gates(GATE_SEED)
        rt = res.pop("_runtime", {})
        (OUT_DIR / f"gates-{GATE_SEED}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str),
                                                         encoding="utf-8")
        rt.update({"git_at_start": git_start, "git_at_end": p1._git_info(), "command": " ".join(sys.argv),
                   "total_wall_seconds": round(time.perf_counter() - t0, 4)})
        (OUT_DIR / f"gates-{GATE_SEED}-runtime.json").write_text(json.dumps(rt, indent=1, sort_keys=True),
                                                                 encoding="utf-8")
        print(json.dumps({k: v.get("passed") for k, v in res["gates"].items()}, indent=1))
        if not res["passed"]:
            raise SystemExit(1)
        return
    if args.seed not in DEV_SEEDS:
        raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS}")
    _require_clean_gates(OUT_DIR / f"gates-{GATE_SEED}.json", Path(args.tests_receipt))
    jobs = build_jobs(args.seed, args.trace)
    only = tuple(x for x in args.jobs.split(",") if x)
    if only:
        jobs = [j for j in jobs if j[0] in only]
    workers = max(1, int(args.workers))
    print(f"Running Phase K.4 Step (a) seed={args.seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            raw = list(ex.map(_run_job, jobs))
    else:
        raw = [_run_job(j) for j in jobs]
    sci: dict[str, Any] = {"design": DESIGN_DOC, "seed": args.seed, "arms": {}, "resume": {}}
    rt: dict[str, Any] = {"seed": args.seed, "job_wall_s": {}, "job_cpu_s": {}, "job_peak_rss_kib": {},
                          "latencies_ms": {}, "stage_costs": {}}
    traces: dict[str, Any] = {}
    for tag, r, w_s, c_s, rss in raw:
        if "_trace" in r:
            traces[tag[4:]] = r.pop("_trace")
        rt["job_wall_s"][tag], rt["job_cpu_s"][tag], rt["job_peak_rss_kib"][tag] = w_s, c_s, rss
        if tag.startswith("arm/"):
            name = tag[4:]
            for stg, ll in r.pop("_latencies_ms").items():
                rt["latencies_ms"][f"{name}/{stg}"] = K3R._latency_summary(ll[10:] if len(ll) > 10 else [])
            rt["stage_costs"][name] = r.pop("_stage_costs")
            sci["arms"][name] = r
        else:
            sci["resume"][r["arm"]] = r
    sci_path = OUT_DIR / f"step-a-{args.seed}.json.gz"
    rt_path = OUT_DIR / f"step-a-{args.seed}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt.update({"design": DESIGN_DOC, "git_at_start": git_start, "git_at_end": p1._git_info(),
               "command": " ".join(sys.argv), "ledger": LEDGER, "python": sys.version, "numpy": np.__version__,
               "blas_backend": p1._blas_backend(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
               "workers": workers, "threads_per_worker": 1, "mp_start_method": "spawn",
               "source_hashes": {n: sha256((REPO_ROOT / n).read_bytes()) for n in (
                   DESIGN_DOC, "experiments/phase_k4_step_a.py", "experiments/phase_k4_gates.py")},
               "total_wall_seconds": round(time.perf_counter() - t0, 4),
               "aggregate_worker_cpu_seconds": round(sum(rt["job_cpu_s"].values()), 4)})
    rt_path.write_text(json.dumps(rt, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"Wrote {sci_path} and {rt_path}")
    if traces:
        tr_path = OUT_DIR / f"step-a-{args.seed}-trace.json.gz"
        with gzip.GzipFile(tr_path, "wb", mtime=0) as gz:
            gz.write(json.dumps({"seed": args.seed, "git": git_start, "arms": traces}, separators=(",", ":"),
                                default=str).encode("utf-8"))
        print(f"Wrote {tr_path}")


if __name__ == "__main__":
    main()
