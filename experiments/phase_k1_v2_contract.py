"""Phase K.1-v2 evaluation runner (docs/phase-k1-v2-contract.md; spec docs/phase-k1-v2-spec.md).

  1. Startup gates (`verify_k1_v2_architecture`, failing immediately on any violation):
     G1 host-language independence (static AST audit of `src/phase_k_v2_core/`, perimeter <= 120 LOC, PI05 < 5 MiB);
     G2 no built-in symmetry groups / orientation counts / grid flattening (static) + the cross-dimensional
        alignment-and-planning test on d_c = 2, 1, 0 with A_2 > A_1;
     G3 one live shared basis B used by Role A and Role C (perturbation test) + MLP parameter parity within 5%;
     G4 general PState planning: learned coupled pushes (two-crate sequential push; immovable-crate control) and
        at most B_SWEEP = 16 sweep pops per environment step;
     G5 layout-invariant overrides (static key audit + override transfer across shifted layouts).
     Plus the SHA-256 locks of every historical core (Phase I / I.2 / J / K.1 v1) and, outside dev mode, of
     `src/phase_k_v2_core/` (`FROZEN_PHASE_K1_V2_CORE_SHA256`).
  2. Arms (11 jobs) over S1 -> S2 (4 domains) -> S3a/b/c -> S4, plus the PI05 mid-S3 resume job.
  3. Deterministic receipt `reports/phase-k1-v2-{mode}.json.gz` (mtime=0) + separate runtime receipt.

Seed policy: DEV_SEEDS 771-774 (dev mode writes outside reports/), smoke = 775 only. Confirmation seeds
776-780 need explicit human approval (`PHASE_K1_V2_CONFIRM_APPROVED=1`).
"""

from __future__ import annotations

import argparse
import ast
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

from experiments import phase_k1_v2_worlds as WD
from experiments.phase_k1_v2_worlds import STAGE_EPISODES, episode_world, stage_schemas
from src.general_core import compute_core_sha256
from src.phase_k_v2_core import Config, PhaseK1V2Agent
from src.phase_k_v2_core import api as API
from src.phase_k_v2_core import override as OV
from src.phase_k_v2_core import planner as PL
from src.phase_k_v2_core import relcore as RC
from src.phase_k_v2_core.state import Rng

FROZEN_PHASE_K1_V2_CORE_SHA256 = "6232f6a21c95285540984536015233c6b570fa9b4b06ff1c0c505155f7fcb326"
FROZEN_PHASE_K1_CORE_SHA256 = "e7f2b610534dfe597c69c8f43338f5a736ca8814813a21f4b401fc1917d64ca9"

DEV_SEEDS: tuple[int, ...] = (771, 772, 773, 774)
SMOKE_SEEDS: tuple[int, ...] = (775,)
CONFIRM_SEEDS: tuple[int, ...] = (776, 777, 778, 779, 780)
GATE_SEED = 771  # the startup gates run on a dev seed only (never touches 775-780)
CONTRACT_DOC = "docs/phase-k1-v2-contract.md"
CORE_DIR = REPO_ROOT / "src" / "phase_k_v2_core"
S3 = ("S3a", "S3b", "S3c")
COMP_K = (1, 4, 5, 6)
COMP_SEQ = 200
PROBE_SLACK = 2  # G2: probe steps per trial <= A_2 + d_c + 2 (the 6-cycle keeps 12 consistent labelings after A_2 probes)

ARM_CONFIG: dict[str, dict[str, int]] = {
    "k1_v2_relmatrix_full": {},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "cold_start_k1_v2": {},
    "no_analogy_ablation": {"use_align": 0},
    "zero_train_analogy_probe": {},
    "rigid_analogy_no_override": {"use_override": 0, "sweep": 0},
    "no_backward_sweep_ablation": {"sweep": 0, "portal_term": 0},
    "tabular_lrta_star_baseline": {"planner_lrta": 1, "use_align": 0},
    "destructive_global_update_ablation": {"use_override": 0, "destructive": 1, "ewc_mode": 2},
    "naive_ewc_overwrite_control": {"ewc_mode": 1},
    "untrained_random_weights_core": {"freeze_weights": 1, "learn_transitions": 0},
}
# (stage, fresh agent before this stage, weights frozen during this stage)
FULL_STREAM = [("S1", False, False), ("S2", False, False), ("S3a", False, False), ("S3b", False, False),
               ("S3c", False, False), ("S4_S1", False, True), ("S4_S2", False, True)]
ARM_PLAN: dict[str, list[tuple[str, bool, bool]]] = {
    "k1_v2_relmatrix_full": FULL_STREAM,
    "fair_adapted_mlp_numeric": FULL_STREAM,
    "cold_start_k1_v2": [("S2", True, False), ("S3a", True, False), ("S3b", True, False), ("S3c", True, False)],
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
FRESH_PER_DOMAIN = {"cold_start_k1_v2", "tabular_lrta_star_baseline"}
COMPOSITION_ARMS = {"k1_v2_relmatrix_full", "fair_adapted_mlp_numeric", "destructive_global_update_ablation",
                    "naive_ewc_overwrite_control"}


def make_agent(arm: str, seed: int) -> PhaseK1V2Agent:
    return PhaseK1V2Agent(Config(seed=seed, **ARM_CONFIG[arm]))


# ---------------------------------------------------------------------------
# Episode / stage execution
# ---------------------------------------------------------------------------


def run_episode(agent: PhaseK1V2Agent, w) -> dict[str, int]:
    agent.begin_episode()
    solved = False
    while w.steps < w.max_steps and not solved and not getattr(w, "failed", False):
        raw = agent.select(w.observe())
        solved = w.step(w.canon_of_raw(raw))
        agent.observe(w.observe())
    rec = {"solved": int(solved), "steps": int(w.steps), "failed": int(getattr(w, "failed", False)),
           "probes": int(agent.ep[API.EP_PROBES]), "surprises": int(agent.ep[API.EP_SURPRISE]),
           "align_done_step": int(agent.ep[API.EP_ALIGN_DONE]), "fallback_steps": int(agent.ep[API.EP_FALLBACK]),
           "explore_plans": int(agent.ep[API.EP_EXPLORE]), "plans": int(agent.ep[API.EP_PLANS]),
           "identified_after_probes": int(agent.ep[API.EP_IDENTIFIED])}
    agent.end_episode()
    return rec


def run_stage(agent: PhaseK1V2Agent, seed: int, stage: str, schemas: dict, ep_range: range | None = None,
              arm: str | None = None, frozen: bool = False) -> tuple[dict[str, Any], PhaseK1V2Agent]:
    eps = ep_range if ep_range is not None else range(STAGE_EPISODES[stage])
    keys = ("solved", "steps", "failed", "probes", "surprises", "align_done_step", "fallback_steps", "explore_plans", "plans",
            "identified_after_probes")
    out: dict[str, Any] = {"stage": stage, **{f"ep_{k}": [] for k in keys}, "ep_charged": [], "ep_par2": [], "ep_optimal": [], "ep_budget": []}
    n_lat = len(agent.step_latencies_ms)
    lat: list[float] = []
    st0 = agent.stats.copy()
    core0 = agent.core.inference_calls
    w0, c0 = time.perf_counter(), time.process_time()
    for ep in eps:
        if arm in FRESH_PER_DOMAIN and stage == "S2" and ep % WD.S2_EPS_PER_DOMAIN == 0 and ep > eps[0]:
            lat += agent.step_latencies_ms[n_lat:]
            agent = make_agent(arm, seed)
            agent.set_frozen(frozen)
            n_lat = 0
        w = episode_world(seed, stage, ep, schemas)
        r = run_episode(agent, w)
        for k in keys:
            out[f"ep_{k}"].append(r[k])
        out["ep_charged"].append(int(w.steps) if r["solved"] else int(w.max_steps))
        out["ep_par2"].append(int(w.steps) if r["solved"] else 2 * int(w.max_steps))
        out["ep_optimal"].append(int(w.optimal))
        out["ep_budget"].append(int(w.max_steps))
    lat += agent.step_latencies_ms[n_lat:]
    sol = np.asarray(out["ep_solved"], dtype=np.float64)
    n = sol.size
    if stage == "S2":
        idx = np.arange(n) + (eps[0] if n else 0)
        first = (idx % WD.S2_EPS_PER_DOMAIN) == 0
        out["first_episode_solve_rate"] = round(float(sol[first].mean()), 6) if first.any() else None
        out["late_solve_rate"] = round(float(sol[~first].mean()), 6) if (~first).any() else None
    else:
        out["late_solve_rate"] = round(float(sol[n // 2:].mean()), 6) if n else None
    out["overall_solve_rate"] = round(float(sol.mean()), 6) if n else None
    out["early4_mean_charged_steps"] = round(float(np.mean(out["ep_charged"][:4])), 4) if n else None
    out["mean_charged_steps"] = round(float(np.mean(out["ep_charged"])), 4) if n else None
    # PAR-2: an unsolved (timed-out or failed) episode costs twice its step budget
    out["early4_mean_par2_steps"] = round(float(np.mean(out["ep_par2"][:4])), 4) if n else None
    out["mean_par2_steps"] = round(float(np.mean(out["ep_par2"])), 4) if n else None
    d = agent.stats - st0 if agent.stats.shape == st0.shape else agent.stats
    out["counters"] = {"inference_calls": int(d[API.ST_INFER]) + int(agent.core.inference_calls - core0 if agent.core.inference_calls >= core0 else agent.core.inference_calls),
                       "probes": int(d[API.ST_PROBES]), "surprises": int(d[API.ST_SURPRISE]),
                       "plans": int(d[API.ST_PLANS]), "astar_expansions": int(d[API.ST_EXPANSIONS]),
                       "sweep_pops": int(d[API.ST_SWEEP_POPS]), "explore_plans": int(d[API.ST_EXPLORE]),
                       "lrta_steps": int(d[API.ST_LRTA]), "random_steps": int(d[API.ST_RANDOM]),
                       "optimizer_steps": int(d[API.ST_OPT]), "canon_writes": int(d[API.ST_CANON_W]),
                       "override_writes": int(d[API.ST_OVR_W]), "destructive_writes": int(d[API.ST_DESTRUCT]),
                       "context_builds": int(d[API.ST_CTX]), "override_fired": int(d[API.ST_OVR_FIRED]),
                       "override_miss": int(d[API.ST_OVR_MISS])}
    out["max_sweeps_per_step"] = int(agent.stats[API.ST_MAX_SWEEPS_STEP])
    out["max_expansions_per_plan"] = int(agent.stats[API.ST_MAX_EXP])
    out["_latencies_ms"] = lat
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out, agent


def _roundtrip_audit(agent: PhaseK1V2Agent, arm: str, seed: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999)
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    return {"persistent_bytes": len(blob), "budget_bytes": API.PERSISTENT_BUDGET_BYTES,
            "within_budget": bool(len(blob) < API.PERSISTENT_BUDGET_BYTES), "roundtrip_sha_exact": bool(sha1 == sha2),
            "sha256": sha1}


def _composition(agent: PhaseK1V2Agent, seed: int, T_ref: np.ndarray | None = None) -> dict[str, Any]:
    """k-step unsnapped Role C rollouts on the live parameters (fixed evaluation RNG per seed), scored against
    T_ref: the canonical transition table as written at the end of S1 (overwritten targets count as errors)."""
    if int(agent.core.rc_meta[0]) == 0:
        return {"trained": False}
    rng = Rng(seed * 31 + 5)
    out: dict[str, Any] = {"trained": True}
    if T_ref is not None:
        out["targets_overwritten"] = int((agent.core.rc_T != T_ref).sum())
    for k in COMP_K:
        out[str(k)] = round(agent.core.compose_accuracy(k, COMP_SEQ, rng, T_ref), 6)
    out["mean_4_6"] = round(float(np.mean([out[str(k)] for k in (4, 5, 6)])), 6)
    return out


def run_arm(arm: str, seed: int) -> dict[str, Any]:
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed)
    res: dict[str, Any] = {"arm": arm, "stages": {}, "audits": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    t_ref = None
    for stage, fresh, frozen in ARM_PLAN[arm]:
        if fresh:
            agent = make_agent(arm, seed)
        agent.set_frozen(frozen)
        if stage == "S4_S1" and arm in COMPOSITION_ARMS:
            res["composition_post_s3"] = _composition(agent, seed, t_ref)
        r, agent = run_stage(agent, seed, stage, schemas, arm=arm, frozen=frozen)
        lat[stage] = r.pop("_latencies_ms")
        costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}
        r["weights_frozen"] = bool(frozen)
        r["fresh_agent"] = bool(fresh)
        res["stages"][stage] = r
        if stage == "S1" and arm in COMPOSITION_ARMS:
            t_ref = agent.core.rc_T.copy()
            res["composition_post_s1"] = _composition(agent, seed, t_ref)
        res["audits"][stage] = _roundtrip_audit(agent, arm, seed)
    kin = agent.kin
    res["final_counters"] = {"scopes": int(kin.s_n[0]), "canon_entries": int(kin.c_n[0]),
                             "override_entries": int(agent.ovr.count[0]), "override_dropped": int(agent.ovr.dropped[0]),
                             "effect_slots": kin.sl[: int(kin.sl_n[0])].tolist(),
                             "aligned_scopes": int(sum(kin.aligned(s) for s in range(int(kin.s_n[0])))),
                             "hypotheses_per_scope": kin.hyp_n[: int(kin.s_n[0])].tolist(),
                             "max_sweeps_per_step": int(agent.stats[API.ST_MAX_SWEEPS_STEP])}
    if arm == "k1_v2_relmatrix_full" and int(kin.c_n[0]):
        na = int(kin.c_meta[0, 0])
        res["canon_bank"] = {"entries": int(kin.c_n[0]), "meta": kin.c_meta[: int(kin.c_n[0])].tolist(),
                             "sigma": kin.c_sig[0, :na].round(4).tolist(),
                             "J_inverse": kin.c_J[0, :na, :na, 1].round(4).tolist()}
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    return res


def midstream_equivalence(seed: int) -> dict[str, Any]:
    """PI05 gate: save at the S3a episode-6 boundary; continue S3a 6-11 + S3b uninterrupted vs from a reload."""
    schemas = stage_schemas(seed)
    arm = "k1_v2_relmatrix_full"
    a = make_agent(arm, seed)
    for st in ("S1", "S2"):
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "S3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    b = make_agent(arm, seed + 999)
    b.import_persistent_state(blob)
    ra = [run_stage(a, seed, "S3a", schemas, range(6, 12))[0], run_stage(a, seed, "S3b", schemas)[0]]
    rb = [run_stage(b, seed, "S3a", schemas, range(6, 12))[0], run_stage(b, seed, "S3b", schemas)[0]]
    pa = a.core.params() + [a.kin.c_T, a.kin.c_D, a.ovr.n, a.kin.hQ]
    pb = b.core.params() + [b.kin.c_T, b.kin.c_D, b.ovr.n, b.kin.hQ]
    md = max(float(np.max(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)))) for x, y in zip(pa, pb))
    sha_eq = a.persistent_state_sha256() == b.persistent_state_sha256()
    eq = all(x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"] for x, y in zip(ra, rb))
    return {"max_abs_param_diff": md, "state_sha_equal": bool(sha_eq), "episodes_equal": bool(eq),
            "checkpoint_bytes": len(blob), "passed": bool(md == 0.0 and sha_eq and eq)}


# ---------------------------------------------------------------------------
# Startup gates G1-G5
# ---------------------------------------------------------------------------

G2_FORBIDDEN_NAMES = {"D4", "PERMS", "E_MAX", "S4", "NF", "frame_tables", "frame_parts"}
G2_GRID_NAMES = {"W", "H", "w", "h", "width", "height"}
G5_FORBIDDEN_NAMES = {"layout", "cell_hash", "layout_hash", "map_hash"}


def verify_language_independence() -> dict[str, Any]:
    """The Phase J static audit (frozen, imported read-only) applied to `src/phase_k_v2_core/`."""
    import experiments.phase_j_contract as pj

    return pj.verify_language_independence(CORE_DIR)


def static_dimension_audit() -> dict[str, Any]:
    """G2 static part: no symmetry tables, fixed ego counts, `% 4` or grid flattening in the core."""
    viol: list[dict[str, Any]] = []
    for fp in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            line = int(getattr(node, "lineno", 0))
            if isinstance(node, ast.Name) and node.id in G2_FORBIDDEN_NAMES:
                viol.append({"file": fp.name, "line": line, "rule": f"forbidden_name:{node.id}"})
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                r = node.right
                if isinstance(r, ast.Constant) and r.value == 4:
                    viol.append({"file": fp.name, "line": line, "rule": "modulo_or_floordiv_by_4"})
                if isinstance(r, ast.Name) and r.id in G2_GRID_NAMES:
                    viol.append({"file": fp.name, "line": line, "rule": f"grid_index:{r.id}"})
                if isinstance(r, ast.Attribute) and r.attr in G2_GRID_NAMES:
                    viol.append({"file": fp.name, "line": line, "rule": f"grid_index:{r.attr}"})
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                names = {x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else None
                         for x in (node.left, node.right)}
                if len(names & G2_GRID_NAMES) == 2:
                    viol.append({"file": fp.name, "line": line, "rule": "grid_flattening_product"})
    return {"passed": not viol, "violations": viol}


def static_override_audit() -> dict[str, Any]:
    """G5 static part: no whole-map or cell-hash keys in override.py."""
    fp = CORE_DIR / "override.py"
    tree = ast.parse(fp.read_text(encoding="utf-8"))
    viol = []
    for node in ast.walk(tree):
        nm = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else node.arg if isinstance(node, ast.arg) else None
        if nm in G5_FORBIDDEN_NAMES:
            viol.append({"line": int(getattr(node, "lineno", 0)), "rule": f"forbidden_name:{nm}"})
    return {"passed": not viol, "violations": viol}


def _teach(agent: PhaseK1V2Agent, make_world, n_eps: int) -> list[int]:
    out = []
    for i in range(n_eps):
        out.append(run_episode(agent, make_world(i))["solved"])
        if int(agent.kin.c_n[0]) > 0:
            break
    return out


def _focal_hash(world, setter) -> int:
    from src.phase_k_v2_core import interface as IO
    from src.phase_k_v2_core.state import perceive

    setter(world)
    return int(perceive(*IO.encode(world.observe())).focal_hash)


def _soundness(agent: PhaseK1V2Agent, act_ids: np.ndarray, truth) -> dict[str, Any]:
    """Every prediction the aligned scope marks known (visited raw states x raw actions) equals ground truth.

    truth(state_hash, raw_action_id) -> (next_state_hash, displacement[d]) in observation coordinates.
    """
    kin = agent.kin
    s = kin.find_scope(np.sort(act_ids))
    if s < 0 or not kin.aligned(s):
        return {"aligned": False, "checked": 0, "wrong": 0, "sound": False}
    act_c, T, Dw, known, _, nst, _ = kin.model(s)
    d = int(kin.s_meta[s, 1])
    seen = kin.s_st[s, : int(kin.s_meta[s, 2])]
    checked = wrong = 0
    for u in range(seen.size):
        v = kin.canon_state(s, u)
        for ai in range(int(kin.s_meta[s, 0])):
            if v < 0 or not known[ai, v]:
                continue
            c = int(act_c[ai])
            nh, disp = truth(int(seen[u]), int(kin.s_raw[s, ai]))
            pr = kin.raw_of(s, int(T[c, v]))
            ok = bool(np.array_equal(Dw[c, v, :d], np.asarray(disp, dtype=np.int64)[:d]))
            ok &= (int(seen[pr]) == nh) if pr >= 0 else (nh not in set(seen.tolist()))
            checked += 1
            wrong += int(not ok)
    return {"aligned": True, "checked": checked, "wrong": wrong, "sound": bool(checked > 0 and wrong == 0)}


def _plane_truth(world):
    hashes = {}
    for o in range(4):
        hashes[_focal_hash(world, lambda w, o=o: setattr(w, "ori", o))] = o
    sc = world.sc

    def truth(h: int, raw: int):
        o = hashes[h]
        c = int(np.flatnonzero(sc.act_ids == raw)[0])
        o2, dv = o, np.zeros(2, dtype=np.int64)
        if c in (WD.TL, WD.TR):
            o2 = (o + (-1 if c == WD.TL else 1)) % 4
        elif c in (WD.FWD, WD.BWD):
            dv = WD.DIRS[o] * (1 if c == WD.FWD else -1)
        inv = {v: k for k, v in hashes.items()}
        return inv[o2], sc.frame @ dv
    return truth


def gate_cross_dimensional(seed: int = GATE_SEED) -> dict[str, Any]:
    """G2 mechanical: the same core aligns (sound, <= A_2 + d_c probes) and plans on d_c = 2, 1, 0 with A_2 > A_1."""
    out: dict[str, Any] = {}
    # (a) oriented plane, M = 4, A_1 = 6 -> A_2 = 8 (2 distractors), random O(2) frame
    sch = stage_schemas(seed)
    ag = make_agent("k1_v2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.gen_s1(np.random.default_rng([seed, 501, i]), sch["S1"], False, 4.0), 8)
    res = []
    for trial in range(3):
        s2 = WD.make_schema(np.random.default_rng([seed, 502, trial]), n_act=8, opaque_frame=True, distractors=True)
        w = WD.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0)
        truth = _plane_truth(WD.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0))
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "identified_after_probes": r["identified_after_probes"],
                    "steps": r["steps"], "optimal": w.optimal, "frame": s2.frame.tolist(), **_soundness(ag, s2.act_ids, truth)})
    a2, dc = 8, 2
    out["plane_d2"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                       "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 4
                                                     and all(t["solved"] and t["probes"] <= a2 + dc + PROBE_SLACK and t["sound"] for t in res))}
    # (b) signed axis, M = 1, A_1 = 3 -> A_2 = 5, sign flips
    ag = make_agent("k1_v2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.LineWorld(seed * 10, 3, 1, 0, 12, 3 + (i % 3), 9), 6)
    res = []
    for trial, (sign, off) in enumerate(((-1, 17), (1, -5), (-1, 40))):
        w = WD.LineWorld(seed * 100 + trial, 5, sign, off, 14, 10 - trial, 3 + trial)

        def tr(h, raw, w=w):
            c = w.canon_of_raw(raw)
            return h, np.array([w.sign * (1 if c == 0 else -1 if c == 1 else 0)])
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "identified_after_probes": r["identified_after_probes"],
                    "steps": r["steps"], "sign": sign, **_soundness(ag, w.act_ids, tr)})
    a2, dc = 5, 1
    out["axis_d1"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                      "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 2]) == 1
                                                    and all(t["solved"] and t["probes"] <= a2 + dc + PROBE_SLACK and t["sound"] for t in res))}
    # (c) relational graph, M = 6, A_1 = 4 -> A_2 = 5, relabelled nodes
    ag = make_agent("k1_v2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.GraphWorld(seed * 10, 4, i % 6, (i + 3) % 6), 24)
    res = []
    for trial in range(3):
        w = WD.GraphWorld(seed * 1000 + trial, 5, trial, (trial + 4) % 6)
        hashes = {}
        for n in range(6):
            hashes[n] = _focal_hash(WD.GraphWorld(seed * 1000 + trial, 5, n, 0), lambda x: None)
        inv = {v: k for k, v in hashes.items()}

        def tr(h, raw, w=w, inv=inv, hashes=hashes):
            c = w.canon_of_raw(raw)
            n = inv[h]
            n2 = (n + 1) % 6 if c == 0 else (n - 1) % 6 if c == 1 else (n + 2) % 6 if c == 2 else n
            return hashes[n2], np.zeros(0)
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "identified_after_probes": r["identified_after_probes"],
                    "steps": r["steps"], **_soundness(ag, w.act_ids, tr)})
    a2, dc = 5, 0
    out["graph_d0"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                       "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 6
                                                     and int(ag.kin.c_meta[0, 2]) == 0
                                                     and all(t["solved"] and t["probes"] <= a2 + dc + PROBE_SLACK and t["sound"] for t in res))}
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def gate_shared_basis(seed: int = GATE_SEED) -> dict[str, Any]:
    """G3: exactly one trainable [H, D, D] basis; Role A and Role C both read the live self.B; MLP parity."""
    core = RC.RelCore(0, seed, 0)
    bases = core.basis_tensors()
    one = len(bases) == 1 and bases[0] is core.B
    core.n_slots[0] = 3
    T = np.full((RC.NC, 16), -1, dtype=np.int64)
    T[:2, :4] = np.array([[1, 2, 3, 0], [3, 0, 1, 2]])
    core.set_canonical(T, 2, 4, 0)
    rng = np.random.default_rng([seed, 77])
    pu = rng.integers(1, 1 << 40, size=(4, 16))
    pv = rng.integers(1, 1 << 40, size=(4, 16))
    g = np.ones((4, 2))
    a0 = core._role_a(pu, pv, g, None)[0].copy()
    h0 = core._roleC_step(core.E_c[:4], np.array([0, 1, 0, 1]))[0].copy()
    others = [x for x in core.arrays() if x.shape == core.B.shape and x is not core.B]
    saved = [x.copy() for x in others]
    for x in others:
        x += 1.0
    a1 = core._role_a(pu, pv, g, None)[0]
    h1 = core._roleC_step(core.E_c[:4], np.array([0, 1, 0, 1]))[0]
    for x, y in zip(others, saved):
        x[...] = y
    copies_inert = bool(np.array_equal(a0, a1) and np.array_equal(h0, h1))
    core.B += 0.05
    a2 = core._role_a(pu, pv, g, None)[0]
    h2 = core._roleC_step(core.E_c[:4], np.array([0, 1, 0, 1]))[0]
    core.B -= 0.05
    both_read_B = bool(np.abs(a2 - a0).max() > 1e-6 and np.abs(h2 - h0).max() > 1e-6)
    n0, n1 = RC.param_count(0), RC.param_count(1)
    parity = abs(n1 - n0) / n0
    return {"single_basis": one, "copies_inert": copies_inert, "roles_read_live_B": both_read_B,
            "param_count_relmatrix": n0, "param_count_mlp": n1, "relative_param_gap": round(parity, 6),
            "passed": bool(one and copies_inert and both_read_B and parity <= 0.05)}


def gate_two_crate(seed: int = GATE_SEED) -> dict[str, Any]:
    """G4: S1 teaching then fresh two-crate sequential-push puzzles; an immovable-crate world must not push."""
    sch = stage_schemas(seed)
    ag = make_agent("k1_v2_relmatrix_full", seed)
    for ep in range(STAGE_EPISODES["S1"]):
        run_episode(ag, episode_world(seed, "S1", ep, sch))
    res = []
    for trial in range(3):
        w = WD.gen_s1(np.random.default_rng([seed, 611, trial]), sch["S1"], True, 2.5)
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "steps": r["steps"], "optimal": w.optimal, "crates_moved":
                    int(sum(not np.array_equal(c, np.array(c0)) for c, c0 in zip(w.crates, w.lay.crates)))})
    slots = ag.kin.sl[: int(ag.kin.sl_n[0])].tolist()
    push_learned = [1, 1] in slots
    sweep_max = int(ag.stats[API.ST_MAX_SWEEPS_STEP])
    out = {"trials": res, "effect_slots": slots, "push_slot_learned": push_learned, "max_sweeps_per_step": sweep_max,
           "max_expansions_per_plan": int(ag.stats[API.ST_MAX_EXP])}
    # control: crates that never move are learned as blockers (no built-in push rule)
    ctl = make_agent("k1_v2_relmatrix_full", seed)
    moved = 0
    for ep in range(6):
        w = WD.gen_s1(np.random.default_rng([seed, 621, ep]), sch["S1"], False, 2.5)
        w.occupied = lambda p: True  # crates can never be pushed in this control world
        run_episode(ctl, w)
        moved += int(sum(not np.array_equal(c, np.array(c0)) for c, c0 in zip(w.crates, w.lay.crates)))
    cslots = ctl.kin.sl[: int(ctl.kin.sl_n[0])].tolist()
    out["immovable_control"] = {"effect_slots": cslots, "crates_moved": moved, "push_slot_learned": [1, 1] in cslots}
    out["passed"] = bool(all(t["solved"] and t["crates_moved"] == 2 for t in res) and push_learned and sweep_max <= PL.B_SWEEP
                         and not out["immovable_control"]["push_slot_learned"] and moved == 0)
    return out


def _transitions_touching(world, mask_fn) -> list[tuple]:
    """(position, orientation, canonical action) of every transition that enters or starts on a masked cell."""
    out = []
    lay = world.lay
    for y in range(lay.h):
        for x in range(lay.w):
            if lay.walls[y, x] or lay.pit[y, x]:
                continue
            for o in range(4):
                for c in (WD.TL, WD.TR, WD.FWD, WD.BWD):
                    tgt = (x + int(WD.DIRS[o][0]) * (1 if c != WD.BWD else -1), y + int(WD.DIRS[o][1]) * (1 if c != WD.BWD else -1))
                    if mask_fn(lay, x, y) or (c in (WD.FWD, WD.BWD) and 0 <= tgt[0] < lay.w and 0 <= tgt[1] < lay.h
                                              and mask_fn(lay, tgt[0], tgt[1])):
                        out.append(((x, y), o, c))
    return out


def gate_override_transfer(seed: int = GATE_SEED) -> dict[str, Any]:
    """G5: after the first ice slide / mirrored-zone surprise in room A, every transition of a shifted room B (new walls,
    start, goal, distractors) on which a learned override changes the prior prediction is predicted exactly, before
    any experience in room B (100% immediate override prediction on first encounter)."""
    from src.phase_k_v2_core import interface as IO
    from src.phase_k_v2_core.state import perceive

    sch = stage_schemas(seed)
    out: dict[str, Any] = {}
    masks = {"S3a": lambda lay, x, y: bool(lay.ice[y, x]), "S3c": lambda lay, x, y: bool(lay.zone[y, x])}
    for stage in ("S3a", "S3c"):
        ag = make_agent("k1_v2_relmatrix_full", seed)
        for ep in range(STAGE_EPISODES["S1"]):
            run_episode(ag, episode_world(seed, "S1", ep, sch))
        target = {"S3a": OV.R_SURFACE, "S3c": OV.R_LOCUS}[stage]
        room_a = []
        for ep_a in range(6):  # room A episodes until the first slide / mirrored-zone surprise is recorded
            room_a.append(run_episode(ag, episode_world(seed, stage, ep_a, sch)))
            scope = ag.kin.find_scope(np.sort(sch[stage].act_ids))
            rows = ag.ovr.scope_rows(scope)
            if any(int(ag.ovr.meta[i, OV.F_ROLE]) == target for i in rows.tolist()):
                break
        ra = {"episodes": len(room_a), "last": room_a[-1]}
        wb = episode_world(seed, stage, ep_a + 1, sch)  # room B: the next, shifted layout
        ag.set_frozen(True)  # evaluation only: nothing learned in room B
        ag.begin_episode()
        ag.select(wb.observe())
        ctx = ag.ctx
        trans = _transitions_touching(wb, masks[stage])
        n = hit = hz_n = hz_hit = 0
        for (x, y), o, c in trans:
            w2 = episode_world(seed, stage, ep_a + 1, sch)
            w2.pos, w2.ori = np.array([x, y]), o
            p = perceive(*IO.encode(w2.observe()))
            rs = ag.kin.state_slot(scope, p.focal_hash, create=False)
            v = ag.kin.canon_state(scope, rs)
            raw = int(sch[stage].act_ids[c])
            ai = int(np.flatnonzero(p.raw_acts == raw)[0])
            if v < 0 or not ctx.known[ai, v]:
                continue
            pos = p.pos[p.f].copy()
            mov = np.zeros((max(ctx.nm, 1), 3), dtype=np.int64)
            haz = ctx.hazard
            ctx.hazard = np.zeros_like(haz)  # score the surprise prototype's overrides; hazards are checked separately
            npos, nv, _, _, valid, _, _ = PL.successors(ctx, pos[None, :], np.array([v]), mov[None], True)
            ppos, pv, _, _, pvalid, _, _ = PL.successors(ctx, pos[None, :], np.array([v]), mov[None], False)
            ctx.hazard = haz
            hpos, _, _, _, hvalid, _, _ = PL.successors(ctx, pos[None, :], np.array([v]), mov[None], True)
            if np.array_equal(npos[ai], ppos[ai]) and int(nv[ai]) == int(pv[ai]):
                continue  # no learned slide / operator override touches this transition
            w2.step(c)
            q = perceive(*IO.encode(w2.observe()))
            truth_pos, truth_v = q.pos[q.f], ag.kin.canon_state(scope, ag.kin.state_slot(scope, q.focal_hash, create=False))
            pred_ok = bool(np.array_equal(npos[ai], truth_pos) and int(nv[ai]) == truth_v)
            haz_ok = bool(hvalid[ai]) != bool(w2.failed)
            hz_n += int(w2.failed)
            hz_hit += int(w2.failed and haz_ok)
            n += 1
            hit += int(pred_ok)
            if not pred_ok and os.environ.get("K1V2_GATE_DEBUG"):
                print("G5 miss", stage, (x, y), o, c, "pred", npos[ai][:2], int(nv[ai]), bool(valid[ai]), "prior", ppos[ai][:2],
                      int(pv[ai]), "truth", truth_pos[:2], truth_v, w2.failed)
        ag.end_episode()
        ag.set_frozen(False)
        out[stage] = {"room_a": ra, "override_rows": int(rows.size), "transitions_checked": n, "predicted_exactly": hit,
                      "accuracy": round(hit / n, 6) if n else None, "terminal_transitions": hz_n,
                      "terminal_predicted": hz_hit,
                      "keys_coordinate_free": bool(all(int(ag.ovr.meta[i, OV.F_ROLE]) != OV.R_EXACT for i in rows.tolist())),
                      "passed": bool(rows.size > 0 and n > 0 and hit == n and hz_hit == hz_n)}
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def verify_k1_v2_architecture(*, run_mechanical: bool = True) -> dict[str, Any]:
    li = verify_language_independence()
    g1 = {"language_independence": li, "passed": bool(li["passed"])}
    g2s = static_dimension_audit()
    g5s = static_override_audit()
    res: dict[str, Any] = {"G1": g1}
    if run_mechanical:
        g2m = gate_cross_dimensional()
        g3 = gate_shared_basis()
        g4 = gate_two_crate()
        g5m = gate_override_transfer()
    else:
        g2m = g4 = g5m = {"passed": None}
        g3 = gate_shared_basis()
    res["G2"] = {"static": g2s, "mechanical": g2m, "passed": bool(g2s["passed"] and g2m["passed"] is not False)}
    res["G3"] = g3
    res["G4"] = g4
    res["G5"] = {"static": g5s, "mechanical": g5m, "passed": bool(g5s["passed"] and g5m["passed"] is not False)}
    res["passed"] = all(bool(v["passed"]) for v in res.values() if isinstance(v, dict) and "passed" in v)
    return res


def verify_freeze(*, enforce_v2_lock: bool = True) -> dict[str, Any]:
    import experiments.phase_j_contract as pj

    hist = pj.verify_freeze(enforce_j_lock=True)
    k1 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_core")
    if k1["core_sha256"] != FROZEN_PHASE_K1_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k_core/ SHA is {k1['core_sha256']}")
    v2 = compute_core_sha256(CORE_DIR)
    if enforce_v2_lock and v2["core_sha256"] != FROZEN_PHASE_K1_V2_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_k_v2_core/ SHA is {v2['core_sha256']}, expected {FROZEN_PHASE_K1_V2_CORE_SHA256}")
    return {"phase_k_v2_core_freeze": v2, "core_freeze_verified": bool(enforce_v2_lock),
            "phase_k_core_sha256": k1["core_sha256"], "phase_j_core_sha256": hist["phase_j_core_freeze"]["core_sha256"],
            "phase_i2_core_sha256": hist["phase_i2_core_sha256"], "historical": hist["historical"],
            "adapter_audits": hist["adapter_audits"]}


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
    jobs.append(("pi05/midstream", {"kind": "midstream", "seed": seed}))
    return jobs


def _latency_summary(lats: list[float]) -> dict[str, Any]:
    if not lats:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "max_ms": None}
    a = np.asarray(lats, dtype=np.float64)
    return {"count": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 4), "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4), "mean_ms": round(float(a.mean()), 4), "max_ms": round(float(a.max()), 4)}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    A = sci["arms"]
    st = {a: v["stages"] for a, v in A.items()}
    full, chk = "k1_v2_relmatrix_full", {}
    unt = "untrained_random_weights_core"
    s1u = st[unt]["S1"]["late_solve_rate"]
    chk["B1_s1_multicrate_late_ge_0_90_untrained_le_0_15"] = {
        "passed": bool(st[full]["S1"]["late_solve_rate"] >= 0.90 and s1u <= 0.15),
        "full_late": st[full]["S1"]["late_solve_rate"], "untrained_late": s1u,
        "full_two_crate_late": round(float(np.mean([s for i, s in enumerate(st[full]["S1"]["ep_solved"]) if i % 2 == 1 and i >= 6])), 6)}
    f2 = st[full]["S2"]
    by = {}
    for c in ("cold_start_k1_v2", "no_analogy_ablation"):
        x = st[c]["S2"]
        by[c] = {"first_episode_solve": x["first_episode_solve_rate"],
                 "first_episode_delta": round(f2["first_episode_solve_rate"] - x["first_episode_solve_rate"], 6),
                 "mean_charged_steps": x["mean_charged_steps"], "mean_par2_steps": x["mean_par2_steps"],
                 "step_ratio": round(f2["mean_par2_steps"] / x["mean_par2_steps"], 6)}
    b2 = bool(f2["first_episode_solve_rate"] >= 0.75 and all(v["first_episode_delta"] >= 0.40 and v["step_ratio"] <= 0.70 for v in by.values())
              and f2["late_solve_rate"] >= 0.95)
    chk["B2_s2_first_episode_multi_domain_transfer"] = {"passed": b2, "full_first_episode_solve": f2["first_episode_solve_rate"],
                                                         "full_mean_charged_steps": f2["mean_charged_steps"],
                                                         "full_mean_par2_steps": f2["mean_par2_steps"],
                                                         "full_late": f2["late_solve_rate"], "by_control": by}
    z, u = st["zero_train_analogy_probe"]["S2"]["overall_solve_rate"], st[unt]["S2"]["overall_solve_rate"]
    chk["B3_s2_zero_training_ge_0_85_untrained_le_0_10"] = {"passed": bool(z >= 0.85 and u <= 0.10),
                                                            "zero_train_overall": z, "untrained_overall": u,
                                                            "zero_train_optimizer_steps": st["zero_train_analogy_probe"]["S2"]["counters"]["optimizer_steps"]}
    per = {w: {"full_late": st[full][w]["late_solve_rate"], "rigid_late": st["rigid_analogy_no_override"][w]["late_solve_rate"]} for w in S3}
    chk["B4_s3_layout_invariant_override_vs_rigid"] = {
        "passed": all(v["full_late"] >= 0.85 and v["rigid_late"] <= 0.20 and v["full_late"] - v["rigid_late"] >= 0.60 for v in per.values()),
        "by_subworld": per}

    def s3_steps(arm: str) -> float:
        return float(np.mean([st[arm][w]["early4_mean_par2_steps"] for w in S3]))

    fs, cs, ls = s3_steps(full), s3_steps("cold_start_k1_v2"), s3_steps("tabular_lrta_star_baseline")
    fb, nb = st[full]["S3b"], st["no_backward_sweep_ablation"]["S3b"]
    sweep_ok = bool(fb["overall_solve_rate"] - nb["overall_solve_rate"] >= 0.35 or fb["mean_par2_steps"] <= 0.65 * nb["mean_par2_steps"])
    chk["B5_s3_analogy_override_sweep_synergy"] = {
        "passed": bool(fs <= 0.72 * cs and fs <= 0.65 * ls and sweep_ok),
        "full_mean_par2_steps_eps1_4": round(fs, 4), "cold_mean_par2_steps_eps1_4": round(cs, 4),
        "lrta_mean_par2_steps_eps1_4": round(ls, 4), "ratio_vs_cold": round(fs / cs, 4), "ratio_vs_lrta": round(fs / ls, 4),
        "s3b_full_solve": fb["overall_solve_rate"], "s3b_no_sweep_solve": nb["overall_solve_rate"],
        "s3b_full_mean_par2_steps": fb["mean_par2_steps"], "s3b_no_sweep_mean_par2_steps": nb["mean_par2_steps"],
        "sweep_clause": sweep_ok}
    r1, r2 = st[full]["S4_S1"]["overall_solve_rate"], st[full]["S4_S2"]["overall_solve_rate"]
    comp = {a: A[a].get("composition_post_s3", {}).get("mean_4_6") for a in COMPOSITION_ARMS}
    cf, cn = comp[full], comp["naive_ewc_overwrite_control"]
    d1 = st["destructive_global_update_ablation"]["S4_S1"]["overall_solve_rate"]
    d2 = st["destructive_global_update_ablation"]["S4_S2"]["overall_solve_rate"]
    ds4 = round((d1 + d2) / 2.0, 6)
    chk["B6_s4_interactive_and_live_basis_retention"] = {
        "passed": bool(r1 >= 0.95 and r2 >= 0.95 and cf is not None and cf >= 0.90 and ds4 <= 0.35
                       and cn is not None and cf > cn),
        "destructive_s4_mean": ds4,
        "full_s4_s1": r1, "full_s4_s2": r2, "composition_post_s3_mean_4_6": comp,
        "destructive_s4_s1": st["destructive_global_update_ablation"]["S4_S1"]["overall_solve_rate"],
        "destructive_s4_s2": st["destructive_global_update_ablation"]["S4_S2"]["overall_solve_rate"],
        "naive_ewc_s4_s1": st["naive_ewc_overwrite_control"]["S4_S1"]["overall_solve_rate"],
        "naive_ewc_s4_s2": st["naive_ewc_overwrite_control"]["S4_S2"]["overall_solve_rate"]}
    gaps = {w: round(st["fair_adapted_mlp_numeric"][w]["late_solve_rate"] - st[full][w]["late_solve_rate"], 6) for w in ("S1", "S2") + S3}
    cm = comp["fair_adapted_mlp_numeric"]
    chk["B7_fair_mlp_parity_and_multihop_advantage"] = {
        "passed": bool(all(g <= 0.10 for g in gaps.values()) and cf is not None and cm is not None and cf - cm >= 0.15),
        "mlp_minus_full_late": gaps, "composition_post_s3_full": cf, "composition_post_s3_mlp": cm,
        "param_counts": {"relmatrix": RC.param_count(0), "mlp": RC.param_count(1)}}
    p50 = {k: v["p50_ms"] for k, v in rt["latencies_ms"].items() if v["p50_ms"] is not None}
    p95 = {k: v["p95_ms"] for k, v in rt["latencies_ms"].items() if v["p95_ms"] is not None}
    msw = max(int(v["final_counters"]["max_sweeps_per_step"]) for v in A.values())
    chk["B8_latency_sweeps_and_wall"] = {
        "passed": bool(max(p50.values()) <= 2.0 and max(p95.values()) <= 6.0 and msw <= PL.B_SWEEP and rt["wall_seconds"] <= 180.0),
        "max_p50_ms": max(p50.values()), "max_p50_track": max(p50, key=p50.get), "max_p95_ms": max(p95.values()),
        "max_p95_track": max(p95, key=p95.get), "max_sweeps_per_step": msw, "seed_wall_s": rt["wall_seconds"],
        "tracks_over_p50": sorted(k for k, v in p50.items() if v > 2.0), "tracks_over_p95": sorted(k for k, v in p95.items() if v > 6.0)}
    bad = sorted(f"{a}/{s}" for a, v in A.items() for s, au in v["audits"].items() if not (au["within_budget"] and au["roundtrip_sha_exact"]))
    mx = max(au["persistent_bytes"] for v in A.values() for au in v["audits"].values())
    chk["B9_pi05_budget_roundtrip_midstream"] = {"passed": bool(not bad and sci["pi05_midstream"]["passed"]),
                                                 "failed_audits": bad, "max_bytes": mx, "midstream": sci["pi05_midstream"]}
    uinf = {s: v["counters"]["inference_calls"] for s, v in st[unt].items()}
    g = sci["architecture_gates"]
    chk["B10_gates_locks_untrained_inference"] = {
        "passed": bool(g["passed"] and sci["historical_locks_hold"] and all(x > 0 for x in uinf.values())),
        "gates": {k: g[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}, "historical_locks_hold": sci["historical_locks_hold"],
        "untrained_inference_calls": uinf}
    return {"all_passed": all(c["passed"] for c in chk.values()), "passed_count": sum(1 for c in chk.values() if c["passed"]),
            "total_checks": len(chk), "checks": chk}


def run_seed(seed: int, *, workers: int, gates: dict[str, Any], locks: bool, only: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed)
    if only:
        jobs = [j for j in jobs if j[0].startswith(only)]
    print(f"\nRunning Phase K.1-v2 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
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
            for stg, ll in r.pop("_latencies_ms").items():
                rt["latencies_ms"][f"{r['arm']}/{stg}"] = _latency_summary(ll)
            rt["stage_costs"][r["arm"]] = r.pop("_stage_costs")
            arms[r["arm"]] = r
        else:
            mid = r
    rt["wall_seconds"] = round(time.perf_counter() - w0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - c0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg, 4)
    rt["max_worker_peak_rss_kib"] = max(rt["job_peak_rss_kib"].values()) if rt["job_peak_rss_kib"] else None
    sci: dict[str, Any] = {"seed": seed, "arms": arms, "pi05_midstream": mid, "architecture_gates": gates,
                           "historical_locks_hold": locks}
    if only is None:
        sci["pass_bars"] = evaluate_pass_bars(sci, rt)
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K.1-v2 evaluation runner")
    ap.add_argument("--mode", choices=("smoke", "confirm", "dev"), default="smoke")
    ap.add_argument("--workers", type=int, default=6, help="worker processes; 6 = physical cores, so latency is not measured under hyperthread contention")
    ap.add_argument("--seed", type=int, default=None, help="dev mode only: one of DEV_SEEDS")
    ap.add_argument("--out", type=str, default=None, help="dev mode only: output directory (not reports/)")
    ap.add_argument("--only", type=str, default=None, help="dev mode only: run jobs whose tag starts with this prefix")
    ap.add_argument("--skip-mechanical-gates", action="store_true", help="dev mode only")
    args = ap.parse_args()
    if args.mode == "dev":
        if args.seed not in DEV_SEEDS or not args.out or Path(args.out).resolve().is_relative_to((REPO_ROOT / "reports").resolve()):
            raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS} and --out outside reports/")
    elif args.seed is not None or args.out is not None or args.only is not None or args.skip_mechanical_gates:
        raise SystemExit("--seed/--out/--only/--skip-mechanical-gates are only valid in dev mode")
    if args.mode == "confirm" and os.environ.get("PHASE_K1_V2_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 776-780 need explicit human approval (set PHASE_K1_V2_CONFIRM_APPROVED=1).")
    import experiments.phase_i1_contract as p1

    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_v2_lock=args.mode != "dev")
    tg = time.perf_counter()
    gates = verify_k1_v2_architecture(run_mechanical=not args.skip_mechanical_gates)
    gate_wall = round(time.perf_counter() - tg, 4)
    print(f"Architecture gates: passed={gates['passed']} ({gate_wall}s) "
          + " ".join(f"{k}={gates[k]['passed']}" for k in ("G1", "G2", "G3", "G4", "G5")), flush=True)
    if args.mode != "dev" and not gates["passed"]:
        raise SystemExit("ARCHITECTURE GATE FAILURE: " + json.dumps({k: gates[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}))
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers, gates=gates, locks=True, only=args.only) for s in seeds]
    sci_payload = {"contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds),
                   "phase_k_v2_core_sha256": audit["phase_k_v2_core_freeze"]["core_sha256"], "freeze_audit": audit,
                   "per_seed": {s["seed"]: s for s, _ in results}}
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-k1-v2-{args.mode}.json.gz"
    rt_path = reports / f"phase-k1-v2-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds), "git_at_start": git_start, "git_at_end": p1._git_info(),
        "phase_k_v2_core_sha256": audit["phase_k_v2_core_freeze"]["core_sha256"], "command": " ".join(sys.argv),
        "python": sys.version, "numpy": np.__version__, "blas_backend": p1._blas_backend(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "workers": workers, "mp_start_method": "spawn", "threads_per_worker": 1,
        "dtype": "float64 (core parameters, frames), int64/int16 (tables, hypotheses, search)",
        "architecture_gate_wall_seconds": gate_wall,
        "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
        "latency_scope": "select + observe per environment step (perception, context rebuilds, sweep pops, alignment "
                         "updates, A* planning, override and contact learning); excludes end-of-episode Role A/C training, "
                         "reported under stage costs",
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
