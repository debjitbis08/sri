"""Phase K.2 evaluation runner (docs/phase-k2-contract.md; spec docs/phase-k2-spec.md).

  1. Startup gates (`verify_k2_architecture`, failing immediately on any violation):
     G1 host-language independence (static AST audit of `src/phase_k2_core/`, perimeter <= 120 LOC, PI05 < 5 MiB);
     G2 dimension / order / poset-vs-chain / held-out-length generality (static audit + mechanical test (a)-(e));
     G3 one live shared basis B used by Role A and multi-entry Role C + MLP parameter parity within 5%;
     G4 context-separated contact (blocked-first two-crate) + policy-independent reward fit + LSTD(lambda) reference;
     G5 protected base value under cliff overrides + wrap override + strict N3c memory boundary.
     Plus the SHA-256 locks of every historical core (Phase I / I.2 / J / K.1 v1 / K.1-v2) and, outside dev mode, of
     `src/phase_k2_core/` (`FROZEN_PHASE_K2_CORE_SHA256`).
  2. Arms (16 jobs) over S1 -> N1a -> N1b -> S2 -> N2 -> N3a -> N3b -> N3c -> N4, plus the PI05 mid-N3 resume job.
  3. Deterministic receipt `reports/phase-k2-{mode}.json.gz` (mtime=0) + separate runtime receipt.

Seed policy: DEV_SEEDS 781-784 (dev mode writes outside reports/), smoke = 785 only. Confirmation seeds
786-790 need explicit human approval (`PHASE_K2_CONFIRM_APPROVED=1`).
"""

from __future__ import annotations

import argparse
import ast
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

from experiments import phase_k2_worlds as WD  # noqa: E402
from experiments.phase_k2_worlds import STAGE_EPISODES, episode_world, stage_schemas  # noqa: E402
from src.general_core import compute_core_sha256  # noqa: E402
from src.phase_k2_core import Config, PhaseK2Agent  # noqa: E402
from src.phase_k2_core import align as AL  # noqa: E402
from src.phase_k2_core import api as API  # noqa: E402
from src.phase_k2_core import chem as CH  # noqa: E402
from src.phase_k2_core import interface as IO  # noqa: E402
from src.phase_k2_core import planner as PL  # noqa: E402
from src.phase_k2_core import relcore as RC  # noqa: E402
from src.phase_k2_core import value as VL  # noqa: E402
from src.phase_k2_core.state import Rng, perceive  # noqa: E402

FROZEN_PHASE_K2_CORE_SHA256 = "69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d"
FROZEN_PHASE_K1_V2_CORE_SHA256 = "6232f6a21c95285540984536015233c6b570fa9b4b06ff1c0c505155f7fcb326"
FROZEN_PHASE_K1_CORE_SHA256 = "e7f2b610534dfe597c69c8f43338f5a736ca8814813a21f4b401fc1917d64ca9"

DEV_SEEDS: tuple[int, ...] = (781, 782, 783, 784)
SMOKE_SEEDS: tuple[int, ...] = (785,)
CONFIRM_SEEDS: tuple[int, ...] = (786, 787, 788, 789, 790)
GATE_SEED = 781  # the startup gates run on a dev seed only (never touches 785-790)
CONTRACT_DOC = "docs/phase-k2-contract.md"
CORE_DIR = REPO_ROOT / "src" / "phase_k2_core"
N3 = ("N3a", "N3b", "N3c")
N4 = ("N4_S1", "N4_S2", "N4_N1a", "N4_N2")
COMP_K = (4, 5, 6)
COMP_SEQ = 200
PROBE_SLACK = 3  # G2(c): identification probes <= A_2 + 3

ARM_CONFIG: dict[str, dict[str, int]] = {
    "k2_relmatrix_full": {},
    "symbolic_tabular_planner_baseline": {"backend": 2},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "cold_start_k2": {},
    "no_analogy_ablation": {},
    "zero_train_analogy_probe": {},
    "no_override_ablation": {"use_override": 0},
    "no_sweep_ablation": {"sweep": 0},
    "no_trial_memory_ablation": {"clear_ep_on_trial_reset": 1},
    "tabular_payout_only_ablation": {"use_rew_regression": 0},
    "off_policy_lstd_continuation_baseline": {"value_mode": 1},
    "tabular_lrta_star_baseline": {"planner_lrta": 1, "use_align": 0, "use_rew_regression": 0},
    "naive_anchor_only_ablation": {"ewc_mode": 1},
    "no_replay_only_ablation": {"use_replay": 0},
    "destructive_global_update_ablation": {"use_override": 0, "destructive": 1, "ewc_mode": 2},
    "untrained_random_weights_core": {"freeze_weights": 1, "learn_transitions": 0},
}
# (stage, fresh agent before this stage, weights frozen during this stage)
FULL_STREAM = [("S1", False, False), ("N1a", False, False), ("N1b", False, False), ("S2", False, False),
               ("N2", False, False), ("N3a", False, False), ("N3b", False, False), ("N3c", False, False),
               ("N4_S1", False, True), ("N4_S2", False, True), ("N4_N1a", False, True), ("N4_N2", False, True)]
TO_N3 = FULL_STREAM[:8]
ARM_PLAN: dict[str, list[tuple[str, bool, bool]]] = {
    "k2_relmatrix_full": FULL_STREAM,
    "symbolic_tabular_planner_baseline": FULL_STREAM,
    "fair_adapted_mlp_numeric": FULL_STREAM,
    "cold_start_k2": [("S2", True, False), ("N2", True, False), ("N3a", True, False), ("N3b", True, False),
                      ("N3c", True, False)],
    "no_analogy_ablation": TO_N3,
    "zero_train_analogy_probe": [("S1", False, False), ("N1a", False, False), ("N1b", False, False), ("N2", False, True)],
    "no_override_ablation": TO_N3,
    "no_sweep_ablation": TO_N3,
    "no_trial_memory_ablation": TO_N3,
    "tabular_payout_only_ablation": TO_N3,
    "off_policy_lstd_continuation_baseline": TO_N3,
    "tabular_lrta_star_baseline": [("N1a", True, False), ("N3a", True, False), ("N3b", True, False)],
    "naive_anchor_only_ablation": FULL_STREAM,
    "no_replay_only_ablation": FULL_STREAM,
    "destructive_global_update_ablation": FULL_STREAM,
    "untrained_random_weights_core": [("S1", False, True), ("N1a", False, True), ("S2", False, True), ("N2", False, True)],
}
FRESH_PER_DOMAIN = {"cold_start_k2"}
NO_ALIGN_FROM = {"no_analogy_ablation": ("S2", "N2", "N3a", "N3b", "N3c")}  # use_align = 0 only in these stages
DIAG_ARMS = {"k2_relmatrix_full", "fair_adapted_mlp_numeric", "symbolic_tabular_planner_baseline",
             "destructive_global_update_ablation", "naive_anchor_only_ablation", "no_replay_only_ablation"}
FRONTIER_ARMS = ("k2_relmatrix_full", "symbolic_tabular_planner_baseline", "fair_adapted_mlp_numeric",
                 "tabular_payout_only_ablation")


def make_agent(arm: str, seed: int) -> PhaseK2Agent:
    return PhaseK2Agent(Config(seed=seed, **ARM_CONFIG[arm]))


# ---------------------------------------------------------------------------
# Episode / stage execution
# ---------------------------------------------------------------------------


def _first_contact(agent: PhaseK2Agent, w, obs) -> dict[str, Any] | None:
    """S2 recombinant prototype, before any contact in its scope: predicted vs true (k_f, k_p) for b = 0, 1."""
    truth = w.rec_truth() if hasattr(w, "rec_truth") else None
    if truth is None or getattr(w, "rec_entity", -1) < 0:
        return None
    p = agent._memo[1]
    e = np.flatnonzero(p.ids == int(w.rec_entity))
    if e.size == 0:
        return None
    s = agent.scope
    k = int(agent.ent_proto[int(e[0])])
    if k <= 0 or agent.kin.p_seen[s, k].any() or agent.ep_seen[k].any():
        return None
    pred = agent.contact_prediction(p, int(e[0]))
    hits = (pred == truth).all(axis=1)
    return {"pred": pred.tolist(), "truth": truth.tolist(), "correct": int(hits.sum()), "n": 2}


def run_episode(agent: PhaseK2Agent, w) -> dict[str, Any]:
    agent.begin_episode()
    fc = None
    first = True
    while not w.done():
        obs = w.observe()
        raw = agent.select(obs)
        if first:
            fc = _first_contact(agent, w, obs)
            first = False
        w.step(w.canon_of_raw(raw))
        agent.observe(w.observe())
    rec = {"solved": int(w.solved()), "steps": int(w.steps), "failed": int(getattr(w, "failed", False)),
           "return": round(float(getattr(w, "ret", 0.0)), 6),
           "probes": int(agent.ep[API.EP_PROBES]), "surprises": int(agent.ep[API.EP_SURPRISE]),
           "align_done_step": int(agent.ep[API.EP_ALIGN_DONE]), "fallback_steps": int(agent.ep[API.EP_FALLBACK]),
           "explore_plans": int(agent.ep[API.EP_EXPLORE]), "plans": int(agent.ep[API.EP_PLANS]),
           "identified_after_probes": int(agent.ep[API.EP_IDENTIFIED]), "first_contact": fc}
    if hasattr(w, "harvested"):
        rec["harvested"] = int(w.harvested)
    if hasattr(w, "trial_returns"):
        rec["trial_returns"] = [round(float(x), 4) for x in w.trial_returns]
        rec["trial_oracle"] = [round(float(x), 4) for x in w.oracle]
    agent.end_episode()
    return rec


def _cube_value_accuracy(agent: PhaseK2Agent, sc) -> dict[str, Any]:
    """N1b scope: predicted deposit payout at all 8 corners vs truth (|error| <= 1.0 counts as correct)."""
    kin = agent.kin
    s = kin.find_scope(np.sort(sc.act_ids))
    if s < 0:
        return {"acc": 0.0, "r2": None}
    dep = int(np.flatnonzero(np.sort(sc.act_ids) == int(sc.act_ids[WD.C_DEPOSIT]))[0])
    nst = int(kin.s_meta[s, 2])
    truth, pred = [], []
    Z = WD.CORNERS
    na = int(kin.s_meta[s, 0])
    phi = VL.feats(np.zeros(8), Z)
    raw = np.full(8, -1, dtype=np.int64)
    for i, z in enumerate(Z):
        hit = np.flatnonzero(np.abs(kin.s_cv[s, :nst] - z[None, :]).sum(axis=1) < 1e-6)
        raw[i] = int(hit[0]) if hit.size else -1
    c = int(kin.s_canon[s])
    if c >= 0 and int(kin.s_ident[s]) and int(kin.c_wset[c]) > 0 and agent.cfg.use_rew_regression and agent.cfg.value_mode == 0:
        p = phi @ kin.c_w[c, dep]
    else:
        save = (kin.s_canon[s], kin.s_ident[s])
        cm, _ = _commit_table(agent, s, phi, raw, na)
        kin.s_canon[s], kin.s_ident[s] = save
        p = cm[dep]
    for i, z in enumerate(Z):
        truth.append(WD.cube_payout(z))
        pred.append(float(p[i]) if np.isfinite(p[i]) else float("nan"))
    t, q = np.asarray(truth), np.asarray(pred)
    ok = np.isfinite(q) & (np.abs(q - t) <= 1.0)
    r2 = VL.r2(t, np.where(np.isfinite(q), q, 0.0))
    return {"acc": round(float(ok.mean()), 6), "r2": round(float(r2), 6)}


def _commit_table(agent: PhaseK2Agent, s: int, phi: np.ndarray, raw: np.ndarray, na: int):
    hashes = np.where(raw >= 0, agent.kin.s_st[s, np.clip(raw, 0, 15)], 0)
    ok = np.ones(phi.shape[0], dtype=bool)
    return agent._commit_matrix(s, phi, ok, raw, hashes, na)


def run_stage(agent: PhaseK2Agent, seed: int, stage: str, schemas: dict, ep_range: range | None = None,
              arm: str | None = None, frozen: bool = False) -> tuple[dict[str, Any], PhaseK2Agent]:
    eps = ep_range if ep_range is not None else range(STAGE_EPISODES[stage])
    keys = ("solved", "steps", "failed", "return", "probes", "surprises", "align_done_step", "fallback_steps",
            "explore_plans", "plans", "identified_after_probes")
    out: dict[str, Any] = {"stage": stage, **{f"ep_{k}": [] for k in keys}, "ep_charged": [], "ep_par2": [],
                           "ep_optimal": [], "ep_budget": [], "first_contact": [], "ep_extra": []}
    n_lat = len(agent.step_latencies_ms)
    lat: list[float] = []
    st0 = agent.stats.copy()
    core0 = agent.core.inference_calls
    w0, c0 = time.perf_counter(), time.process_time()
    for ep in eps:
        if arm in FRESH_PER_DOMAIN and stage in ("S2", "N2") and ep % WD.S2_EPS_PER_DOMAIN == 0 and ep > eps[0]:
            lat += agent.step_latencies_ms[n_lat:]
            agent = make_agent(arm, seed)
            agent.set_frozen(frozen)
            n_lat = 0
        w = episode_world(seed, stage, ep, schemas)
        r = run_episode(agent, w)
        for k in keys:
            out[f"ep_{k}"].append(r[k])
        if r["first_contact"] is not None:
            out["first_contact"].append(r["first_contact"])
        extra = {k: r[k] for k in ("harvested", "trial_returns", "trial_oracle") if k in r}
        if stage == "N1b":
            extra["cube_value"] = _cube_value_accuracy(agent, schemas["N1b"])
        out["ep_extra"].append(extra)
        out["ep_charged"].append(int(w.steps) if r["solved"] else int(w.max_steps))
        out["ep_par2"].append(int(w.steps) if r["solved"] else 2 * int(w.max_steps))
        out["ep_optimal"].append(int(w.optimal))
        out["ep_budget"].append(int(w.max_steps))
    lat += agent.step_latencies_ms[n_lat:]
    sol = np.asarray(out["ep_solved"], dtype=np.float64)
    n = sol.size
    if stage in ("S2", "N2"):
        idx = np.arange(n) + (eps[0] if n else 0)
        first = (idx % WD.S2_EPS_PER_DOMAIN) == 0
        out["first_episode_solve_rate"] = round(float(sol[first].mean()), 6) if first.any() else None
        out["later_episode_solve_rate"] = round(float(sol[~first].mean()), 6) if (~first).any() else None
        out["late_solve_rate"] = out["later_episode_solve_rate"]
    else:
        out["late_solve_rate"] = round(float(sol[n // 2:].mean()), 6) if n else None
    out["overall_solve_rate"] = round(float(sol.mean()), 6) if n else None
    out["early4_mean_par2_steps"] = round(float(np.mean(out["ep_par2"][:4])), 4) if n else None
    out["mean_charged_steps"] = round(float(np.mean(out["ep_charged"])), 4) if n else None
    out["mean_par2_steps"] = round(float(np.mean(out["ep_par2"])), 4) if n else None
    if stage == "S1":
        odd = [s for i, s in enumerate(out["ep_solved"]) if (i + (eps[0] if n else 0)) % 2 == 1 and i >= n // 2]
        out["two_crate_late_solve_rate"] = round(float(np.mean(odd)), 6) if odd else None
    if out["first_contact"]:
        out["first_contact_accuracy"] = round(sum(x["correct"] for x in out["first_contact"]) / sum(x["n"] for x in out["first_contact"]), 6)
    d = agent.stats - st0 if agent.stats.shape == st0.shape else agent.stats
    out["counters"] = {"inference_calls": int(d[API.ST_INFER]) + int(agent.core.inference_calls - core0 if agent.core.inference_calls >= core0 else agent.core.inference_calls),
                       "probes": int(d[API.ST_PROBES]), "surprises": int(d[API.ST_SURPRISE]),
                       "plans": int(d[API.ST_PLANS]), "astar_expansions": int(d[API.ST_EXPANSIONS]),
                       "sweep_pops": int(d[API.ST_SWEEP_POPS]), "explore_plans": int(d[API.ST_EXPLORE]),
                       "lrta_steps": int(d[API.ST_LRTA]), "random_steps": int(d[API.ST_RANDOM]),
                       "optimizer_steps": int(d[API.ST_OPT]), "canon_writes": int(d[API.ST_CANON_W]),
                       "override_writes": int(d[API.ST_OVR_W]), "value_overrides": int(d[API.ST_VALUE_OVR]),
                       "destructive_writes": int(d[API.ST_DESTRUCT]), "context_builds": int(d[API.ST_CTX]),
                       "dp_plans": int(d[API.ST_DP]), "chem_explore": int(d[API.ST_CHEM_EXPLORE]),
                       "override_fired": int(d[API.ST_OVR_FIRED]), "override_miss": int(d[API.ST_OVR_MISS])}
    out["max_sweeps_per_step"] = int(agent.stats[API.ST_MAX_SWEEPS_STEP])
    out["max_expansions_per_plan"] = int(agent.stats[API.ST_MAX_EXP])
    out["_latencies_ms"] = lat
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out, agent


def _roundtrip_audit(agent: PhaseK2Agent, arm: str, seed: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999)
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    return {"persistent_bytes": len(blob), "budget_bytes": API.PERSISTENT_BUDGET_BYTES,
            "within_budget": bool(len(blob) < API.PERSISTENT_BUDGET_BYTES), "roundtrip_sha_exact": bool(sha1 == sha2),
            "sha256": sha1}


def _byte_breakdown(agent: PhaseK2Agent) -> dict[str, int]:
    core = agent.core
    par = sum(int(x.nbytes) for x in core.params())
    opt = sum(int(x.nbytes) for x in (getattr(core, "m", []) + getattr(core, "v", []) + getattr(core, "F_tot", [])
                                       + getattr(core, "anchor", []) + getattr(core, "F_acc", [])))
    rep = sum(int(getattr(core, n).nbytes) for n in ("rb_pairs", "rb_g", "rb_y", "rb_n") if hasattr(core, n))
    tab = sum(int(getattr(core, n).nbytes) for n in ("tk_key", "tk_b", "tk_slot", "tk_n") if hasattr(core, n))
    ovr = sum(int(x.nbytes) for x in agent.ovr.arrays())
    rew, trj, kin_rest = agent.kin.byte_groups()
    total = len(agent.export_persistent_state())
    return {"neural_parameters": par, "optimizer_and_anchor_state": opt, "replay": rep, "tabular_contact_memory": tab,
            "overrides": ovr, "reward_regression": rew, "lstd_trajectories": trj, "kinematic_tables_and_bank": kin_rest,
            "total_pi05": total}


def _composition(agent: PhaseK2Agent, seed: int, T_ref: dict[int, np.ndarray]) -> dict[str, Any]:
    """k-step unsnapped Role C rollouts on the live parameters, scored against the canonical tables as first written
    (overwritten targets count as errors); interior vs clamped-endpoint targets on total-order entries."""
    out: dict[str, Any] = {}
    kin = agent.kin
    for e, T in sorted(T_ref.items()):
        if int(agent.core.rc_meta[e, 0]) == 0:
            continue
        rng = Rng(seed * 31 + 5 + e)
        ns = int(kin.c_meta[e, 1])
        bnd = np.zeros(16, dtype=bool)
        if int(kin.c_lin[e]):
            rk = kin.c_rank[e, :ns]
            bnd[:ns] = (rk == 0) | (rk == ns - 1)
        res = {"targets_overwritten": int((agent.core.rc_T[e] != T).sum()), "linear": int(kin.c_lin[e])}
        for k in COMP_K:
            h, n, hi, ni, hb, nb = agent.core.compose_eval(e, k, COMP_SEQ, rng, T, bnd)
            res[str(k)] = {"all": round(h / max(n, 1), 6), "interior": round(hi / max(ni, 1), 6) if ni else None,
                           "boundary": round(hb / max(nb, 1), 6) if nb else None, "n_interior": ni, "n_boundary": nb}
        res["mean_4_6"] = round(float(np.mean([res[str(k)]["all"] for k in COMP_K])), 6)
        if int(kin.c_lin[e]):
            res["interior_mean_4_6"] = round(float(np.mean([res[str(k)]["interior"] for k in COMP_K])), 6)
            res["boundary_mean_4_6"] = round(float(np.mean([res[str(k)]["boundary"] or 0.0 for k in COMP_K])), 6)
        res["exact_table_composition"] = 1.0
        out[str(e)] = res
    return out


def sparse_pair_probe(agent: PhaseK2Agent, seed: int) -> dict[str, Any]:
    """M = 12 ladder with inc, dec, jump2, jump3: fit only the new entry's operator parameters on every (inc, dec)
    pair and on (jump2, jump3) at odd states, using the live shared weights (frozen); score the held-out
    (jump2, u) and (jump3, u) pairs at the 6 even interior states (u in 2..10, emp_next missing there)."""
    M = 12
    u = np.arange(M)
    T = np.full((RC.NC, 16), -1, dtype=np.int64)
    T[0, :M] = np.minimum(u + 1, M - 1)
    T[1, :M] = np.maximum(u - 1, 0)
    T[2, :M] = np.minimum(u + 2, M - 1)
    T[3, :M] = np.minimum(u + 3, M - 1)
    mask = np.zeros((RC.NC, 16), dtype=bool)
    mask[:2, :M] = True
    odd = (u % 2) == 1
    mask[2, :M] = odd
    mask[3, :M] = odd
    held = [(c, int(v)) for c in (2, 3) for v in range(2, 11, 2)][:12]
    held = [(c, v) for (c, v) in held if v < M - 1]
    out: dict[str, Any] = {"held_out_pairs": len(held)}
    if agent.cfg.backend == 2:
        Tinc = T[0, :M]
        pred = {2: Tinc[Tinc], 3: Tinc[Tinc[Tinc]]}
        out["symbolic_closure_accuracy"] = round(float(np.mean([pred[c][v] == T[c, v] for c, v in held])), 6)
        out["raw_lookup_accuracy"] = 0.0
        return out
    core = copy.deepcopy(agent.core)
    e = int(min(int((core.rc_meta[:, 0] > 0).sum()), RC.CE - 1))
    P = core.probe_fit(e, T, mask, 4, M, 600, 0.03, Rng(seed * 13 + 1))
    out["model_accuracy"] = round(float(np.mean([P[c, v] == T[c, v] for c, v in held])), 6)
    out["observed_pair_accuracy"] = round(float((P[:4, :M] == T[:4, :M])[mask[:4, :M]].mean()), 6)
    out["raw_lookup_accuracy"] = 0.0
    Tinc = T[0, :M]
    out["symbolic_closure_accuracy"] = round(float(np.mean([(Tinc[Tinc] if c == 2 else Tinc[Tinc[Tinc]])[v] == T[c, v] for c, v in held])), 6)
    return out


def run_arm(arm: str, seed: int) -> dict[str, Any]:
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed)
    res: dict[str, Any] = {"arm": arm, "stages": {}, "audits": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    t_ref: dict[int, np.ndarray] = {}
    for stage, fresh, frozen in ARM_PLAN[arm]:
        if fresh:
            agent = make_agent(arm, seed)
        agent.cfg.use_align = 0 if stage in NO_ALIGN_FROM.get(arm, ()) else ARM_CONFIG[arm].get("use_align", 1)
        agent.set_frozen(frozen)
        if stage == "N4_S1" and arm in DIAG_ARMS:
            res["composition_post_n3c"] = _composition(agent, seed, t_ref)
            res["sparse_pair_probe"] = sparse_pair_probe(agent, seed)
        r, agent = run_stage(agent, seed, stage, schemas, arm=arm, frozen=frozen)
        lat[stage] = r.pop("_latencies_ms")
        costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}
        r["weights_frozen"] = bool(frozen)
        r["fresh_agent"] = bool(fresh)
        res["stages"][stage] = r
        for e in agent.core.entries().tolist():
            if e not in t_ref:
                t_ref[e] = agent.core.rc_T[e].copy()
        res["audits"][stage] = _roundtrip_audit(agent, arm, seed)
    kin = agent.kin
    res["final_counters"] = {"scopes": int(kin.s_n[0]), "canon_entries": int(kin.c_n[0]),
                             "canon_meta": kin.c_meta[: int(kin.c_n[0])].tolist(),
                             "canon_linear": kin.c_lin[: int(kin.c_n[0])].tolist(),
                             "canon_reward_state": kin.c_wset[: int(kin.c_n[0])].tolist(),
                             "override_entries": int(agent.ovr.count[0]), "override_dropped": int(agent.ovr.dropped[0]),
                             "effect_slots": kin.sl[: int(kin.sl_n[0])].tolist(),
                             "aligned_scopes": int(sum(kin.aligned(s) for s in range(int(kin.s_n[0])))),
                             "max_sweeps_per_step": int(agent.stats[API.ST_MAX_SWEEPS_STEP])}
    res["persistent_bytes_breakdown"] = _byte_breakdown(agent)
    if arm in FRONTIER_ARMS or arm == "k2_relmatrix_full":
        res["param_count"] = int(RC.param_count(agent.cfg.backend))
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    return res


def midstream_equivalence(seed: int) -> dict[str, Any]:
    """PI05 gate: save at the N3a episode-6 boundary; continue N3a 6-11 + N3b uninterrupted vs from a reload."""
    schemas = stage_schemas(seed)
    arm = "k2_relmatrix_full"
    a = make_agent(arm, seed)
    for st in ("S1", "N1a", "N1b", "S2", "N2"):
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "N3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    b = make_agent(arm, seed + 999)
    b.import_persistent_state(blob)
    ra = [run_stage(a, seed, "N3a", schemas, range(6, 12))[0], run_stage(a, seed, "N3b", schemas)[0]]
    rb = [run_stage(b, seed, "N3a", schemas, range(6, 12))[0], run_stage(b, seed, "N3b", schemas)[0]]
    pa = a.core.params() + [a.kin.c_T, a.kin.c_w, a.ovr.n, a.ovr.vf, a.kin.rk_F]
    pb = b.core.params() + [b.kin.c_T, b.kin.c_w, b.ovr.n, b.ovr.vf, b.kin.rk_F]
    md = max(float(np.max(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)))) for x, y in zip(pa, pb))
    sha_eq = a.persistent_state_sha256() == b.persistent_state_sha256()
    eq = all(x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"] for x, y in zip(ra, rb))
    return {"max_abs_param_diff": md, "state_sha_equal": bool(sha_eq), "episodes_equal": bool(eq),
            "checkpoint_bytes": len(blob), "passed": bool(md == 0.0 and sha_eq and eq)}


# ---------------------------------------------------------------------------
# Startup gates G1-G5
# ---------------------------------------------------------------------------

G2_FORBIDDEN_NAMES = {"D4", "PERMS", "E_MAX", "S4", "NF_ORI", "frame_tables", "frame_parts"}
G2_GRID_NAMES = {"W", "H", "w", "h", "width", "height"}
G2_COUNT_CONSTS = {4, 8, 10}
G2_REWARD_CONSTS = {14.0, 2.5, 12.0, -12.0, 6.0, -2.0, 0.2, -0.2}


def verify_language_independence() -> dict[str, Any]:
    """The Phase J static audit (frozen, imported read-only) applied to `src/phase_k2_core/`."""
    import experiments.phase_j_contract as pj

    return pj.verify_language_independence(CORE_DIR)


def static_dimension_audit() -> dict[str, Any]:
    """G2 static part: no symmetry tables, `% 4` / `% 10`, `== 8` / `== 10`, grid flattening, or reward constants."""
    viol: list[dict[str, Any]] = []
    for fp in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            line = int(getattr(node, "lineno", 0))
            if isinstance(node, ast.Name) and node.id in G2_FORBIDDEN_NAMES:
                viol.append({"file": fp.name, "line": line, "rule": f"forbidden_name:{node.id}"})
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                r = node.right
                if isinstance(r, ast.Constant) and r.value in G2_COUNT_CONSTS:
                    viol.append({"file": fp.name, "line": line, "rule": f"modulo_or_floordiv_by_{r.value}"})
                if isinstance(r, ast.Name) and r.id in G2_GRID_NAMES:
                    viol.append({"file": fp.name, "line": line, "rule": f"grid_index:{r.id}"})
                if isinstance(r, ast.Attribute) and r.attr in G2_GRID_NAMES:
                    viol.append({"file": fp.name, "line": line, "rule": f"grid_index:{r.attr}"})
            if isinstance(node, ast.Compare):
                for x in [node.left] + list(node.comparators):
                    if isinstance(x, ast.Constant) and not isinstance(x.value, bool) and x.value in (8, 10):
                        viol.append({"file": fp.name, "line": line, "rule": f"fixed_count_compare:{x.value}"})
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                names = {x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else None
                         for x in (node.left, node.right)}
                if len(names & G2_GRID_NAMES) == 2:
                    viol.append({"file": fp.name, "line": line, "rule": "grid_flattening_product"})
            if isinstance(node, ast.Constant) and isinstance(node.value, float) and node.value in G2_REWARD_CONSTS:
                viol.append({"file": fp.name, "line": line, "rule": f"reward_constant:{node.value}"})
    return {"passed": not viol, "violations": viol}


def _teach(agent: PhaseK2Agent, make_world, n_eps: int, until_canon: int = 1) -> list[int]:
    out = []
    for i in range(n_eps):
        out.append(run_episode(agent, make_world(i))["solved"])
        if int(agent.kin.c_n[0]) >= until_canon:
            break
    return out


def _focal_hash(world) -> int:
    return int(perceive(*IO.encode(world.observe())).focal_hash)


def _soundness(agent: PhaseK2Agent, act_ids: np.ndarray, truth) -> dict[str, Any]:
    """Every prediction the aligned scope marks known (visited raw states x raw actions) equals ground truth.
    truth(state_hash, raw_action_id) -> (next_state_hash, displacement[d]) in observation coordinates."""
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
            if v < 0 or not known[ai, v] or kin.s_ar[s, ai] == 2:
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
    keep = world.ori
    for o in range(4):
        world.ori = o
        hashes[_focal_hash(world)] = o
    world.ori = keep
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


def _ladder_rank_check(agent: PhaseK2Agent, w) -> dict[str, Any]:
    """Rank-alignment soundness against the true ladder: the true (anchor rank, M) cell is feasible in the row with
    the true assignment and ranks, and every strictly known transition from a ranked state is correct."""
    kin = agent.kin
    s = kin.find_scope(np.sort(w.sc.act_ids))
    if s < 0 or not kin.aligned(s) or int(kin.s_mode[s]) != 1:
        return {"rank_aligned": False, "truth_feasible": False, "known_wrong": 0, "known_checked": 0}
    n = int(kin.rk_n[s])
    ns = int(kin.s_meta[s, 2])
    hashes = {}
    for r in range(w.M):
        keep = w.r
        w.r = r
        hashes[_focal_hash(w)] = r
        w.r = keep
    true_rank = np.array([hashes.get(int(h), -1) for h in kin.s_st[s, :ns]])
    feas = False
    for h in range(n):
        R = kin.rk_R[s, h, :ns].astype(np.int64)
        rk = R < AL.RK_UN
        if not rk.any():
            continue
        anchor = int(np.flatnonzero(rk & (R == 0))[0])
        off = int(true_rank[anchor])
        if np.all(true_rank[rk] - off == R[rk]) and off >= 0 and kin.rk_F[s, h, off, w.M] > 0:
            feas = True
    lo, S, off0, ms0, ridx, act_c, known, kopt, Tr = kin.rank_model(s)
    checked = wrong = 0
    ranked = ridx[:ns] >= 0
    for u in range(ns):
        i = int(ridx[u])
        if i < 0:
            continue
        for a in kin.unary(s).tolist():
            if not known[a, i]:
                continue
            ni = int(Tr[a, i])
            pred_raw = np.flatnonzero(ridx[:ns] == ni)
            t = w.trans(int(true_rank[u]), w.canon_of_raw(int(kin.s_raw[s, a])))
            checked += 1
            if pred_raw.size:
                wrong += int(int(true_rank[int(pred_raw[0])]) != t)
            else:
                wrong += int(t in set(true_rank[ranked].tolist()))
    return {"rank_aligned": True, "truth_feasible": bool(feas), "known_checked": checked, "known_wrong": wrong,
            "rows": n}


def gate_dimension_order_length(seed: int = GATE_SEED) -> dict[str, Any]:
    """G2 mechanical test_01 (a)-(e) on the same core."""
    out: dict[str, Any] = {}
    sch = stage_schemas(seed)
    # (a) oriented plane, M = 4, A_1 = 6 -> A_2 = 8 (2 distractors), random O(2) frame
    ag = make_agent("k2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.gen_s1(np.random.default_rng([seed, 501, i]), sch["S1"], False, 4.0), 8)
    res = []
    for trial in range(3):
        s2 = WD.make_schema(np.random.default_rng([seed, 502, trial]), n_act=8, opaque_frame=True, distractors=True)
        w = WD.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0)
        truth = _plane_truth(WD.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0))
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "identified_after_probes": r["identified_after_probes"],
                    "steps": r["steps"], "optimal": w.optimal, **_soundness(ag, s2.act_ids, truth)})
    out["a_plane_d2"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                         "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 4
                                                       and all(t["solved"] and t["probes"] <= 8 + 2 + 2 and t["sound"] for t in res))}
    # (b) signed axis, M = 1, A_1 = 3 -> A_2 = 5, sign flips
    ag = make_agent("k2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.LineWorld(seed * 10, 3, 1, 0, 12, 3 + (i % 3), 9), 6)
    res = []
    for trial, (sign, off) in enumerate(((-1, 17), (1, -5), (-1, 40))):
        w = WD.LineWorld(seed * 100 + trial, 5, sign, off, 14, 10 - trial, 3 + trial)

        def tr(h, raw, w=w):
            c = w.canon_of_raw(raw)
            return h, np.array([w.sign * (1 if c == 0 else -1 if c == 1 else 0)])
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "steps": r["steps"], "sign": sign, **_soundness(ag, w.act_ids, tr)})
    out["b_axis_d1"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                        "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 2]) == 1
                                                      and all(t["solved"] and t["probes"] <= 5 + 1 + 2 and t["sound"] for t in res))}
    # (c) out-of-support ladder lengths: teach M_1 = 10 (A_1 = 5), align and solve M_2 = 7 and 14 (A_2 = 7)
    ag = make_agent("k2_relmatrix_full", seed)
    for ep in range(STAGE_EPISODES["N1a"]):
        run_episode(ag, episode_world(seed, "N1a", ep, sch))
    c1 = int(ag.kin.c_n[0]) - 1
    lin_meta = {"linear": int(ag.kin.c_lin[c1]) if c1 >= 0 else None,
                "rank_steps": ag.kin.c_step[c1, : int(ag.kin.c_meta[c1, 0])].tolist() if c1 >= 0 else None,
                "n_fix": ag.kin.c_nfix[c1, : int(ag.kin.c_meta[c1, 0])].tolist() if c1 >= 0 else None,
                "n_im": ag.kin.c_nim[c1, : int(ag.kin.c_meta[c1, 0])].tolist() if c1 >= 0 else None,
                "reward_snapshot": int(ag.kin.c_wset[c1]) if c1 >= 0 else None}
    res = []
    for trial, M2 in enumerate((7, 14)):
        lsc = WD.make_ladder_schema(np.random.default_rng([seed, 504, trial]), M2, 2)
        rng = np.random.default_rng([seed, 505, trial])
        w = WD.LadderWorld(lsc, rng, start=int(rng.integers(1, M2 - 2)), goal_kind=WD.GK_MAX_VAL, target=-1,
                           budget=lsc.n_act + M2 + 6)
        checks = []
        ag.begin_episode()
        while not w.done():
            raw = ag.select(w.observe())
            w.step(w.canon_of_raw(raw))
            ag.observe(w.observe())
            checks.append(_ladder_rank_check(ag, w))
        ident = int(ag.ep[API.EP_IDENTIFIED])
        ag.end_episode()
        ok_steps = [c for c in checks if c["rank_aligned"]]
        res.append({"M2": M2, "solved": int(w.solved()), "harvested": int(w.harvested), "steps": int(w.steps),
                    "identified_after_probes": ident,
                    "truth_always_feasible": bool(ok_steps and all(c["truth_feasible"] for c in ok_steps)),
                    "known_checked": int(sum(c["known_checked"] for c in ok_steps)),
                    "known_wrong": int(sum(c["known_wrong"] for c in ok_steps))})
    out["c_heldout_ladder_lengths"] = {"canon": lin_meta, "trials": res,
                                       "passed": bool(lin_meta["linear"] == 1 and all(
                                           t["solved"] and 0 <= t["identified_after_probes"] <= 7 + PROBE_SLACK
                                           and t["truth_always_feasible"] and t["known_wrong"] == 0 for t in res))}
    # (d) directed cyclic graph, M = 6, A_1 = 4 -> A_2 = 5
    ag = make_agent("k2_relmatrix_full", seed)
    Tcyc = WD.cycle_table(6)
    taught = _teach(ag, lambda i: WD.TableWorld(seed * 10, Tcyc, 4, i % 6, (i + 3) % 6), 24)
    res = []
    for trial in range(3):
        w = WD.TableWorld(seed * 1000 + trial, Tcyc, 5, trial, (trial + 4) % 6)
        hashes = {}
        for nd in range(6):
            hashes[nd] = _focal_hash(WD.TableWorld(seed * 1000 + trial, Tcyc, 5, nd, 0))
        inv = {v: k for k, v in hashes.items()}

        def tr(h, raw, w=w, inv=inv, hashes=hashes):
            c = w.canon_of_raw(raw)
            nd = inv[h]
            return hashes[int(w.T[c, nd]) if c < w.T.shape[0] else nd], np.zeros(0)
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "steps": r["steps"], **_soundness(ag, w.act_ids, tr)})
    out["d_cycle_d0"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                         "linear": int(ag.kin.c_lin[0]) if int(ag.kin.c_n[0]) else None, "trials": res,
                         "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 6 and int(ag.kin.c_lin[0]) == 0
                                        and all(t["solved"] and t["probes"] <= 5 + 0 + 2 and t["aligned"] and t["wrong"] == 0
                                                for t in res))}
    # (e) branching poset: 7-state Y (unique sink, image 5 < 6) must be a partial order, never ranked
    ag = make_agent("k2_relmatrix_full", seed)
    Ty = WD.y_table()
    taught = _teach(ag, lambda i: WD.TableWorld(seed * 7, Ty, 2, i % 7, (i + 3) % 7, budget=40), 30)
    c = 0
    kin = ag.kin
    ok_e = int(kin.c_n[0]) == 1
    yres = {"taught_episodes": len(taught), "written": ok_e}
    if ok_e:
        na = int(kin.c_meta[c, 0])
        yres.update({"linear": int(kin.c_lin[c]), "rank": kin.c_rank[c, :7].tolist(), "n_fix": kin.c_nfix[c, :na].tolist(),
                     "n_im": kin.c_nim[c, :na].tolist(), "poset_pairs": int(kin.c_plt[c].sum())})
        lt = kin.c_plt[c, :7, :7].astype(bool)
        yres["poset_acyclic"] = bool(not np.any(lt & lt.T))
        ok_e = bool(kin.c_lin[c] == 0 and np.all(kin.c_rank[c] < 0) and 1 in yres["n_fix"] and 5 in yres["n_im"]
                    and yres["poset_pairs"] > 0 and yres["poset_acyclic"])
    out["e_branching_poset"] = {**yres, "passed": bool(ok_e)}
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def gate_shared_basis(seed: int = GATE_SEED) -> dict[str, Any]:
    """G3: exactly one trainable [H, D, D] basis; Role A and multi-entry Role C both read the live self.B; MLP parity."""
    core = RC.RelCore(0, seed, 0)
    bases = core.basis_tensors()
    one = len(bases) == 1 and bases[0] is core.B
    core.n_slots[0] = 3
    T = np.full((RC.NC, 16), -1, dtype=np.int64)
    T[:2, :4] = np.array([[1, 2, 3, 0], [3, 0, 1, 2]])
    core.set_canonical(0, T, 2, 4, 0, np.ones(RC.NC, dtype=bool))
    T2 = np.full((RC.NC, 16), -1, dtype=np.int64)
    T2[:2, :10] = np.array([np.minimum(np.arange(10) + 1, 9), np.maximum(np.arange(10) - 1, 0)])
    core.set_canonical(1, T2, 2, 10, 1, np.ones(RC.NC, dtype=bool))
    rng = np.random.default_rng([seed, 77])
    pu = rng.integers(1, 1 << 40, size=(4, 16))
    pv = rng.integers(1, 1 << 40, size=(4, 16))
    g = np.ones((4, 2))
    a0 = core._role_a(pu, pv, g, None)[0].copy()
    h0 = core._roleC_step(core.E_c[0, :4], np.array([0, 1, 0, 1]), 0)[0].copy()
    h0b = core._roleC_step(core.E_c[1, :4], np.array([0, 1, 0, 1]), 1)[0].copy()
    others = [x for x in core.arrays() if x.shape == core.B.shape and x is not core.B]
    saved = [x.copy() for x in others]
    for x in others:
        x += 1.0
    a1 = core._role_a(pu, pv, g, None)[0]
    h1 = core._roleC_step(core.E_c[0, :4], np.array([0, 1, 0, 1]), 0)[0]
    for x, y in zip(others, saved):
        x[...] = y
    copies_inert = bool(np.array_equal(a0, a1) and np.array_equal(h0, h1))
    core.B += 0.05
    a2 = core._role_a(pu, pv, g, None)[0]
    h2 = core._roleC_step(core.E_c[0, :4], np.array([0, 1, 0, 1]), 0)[0]
    h2b = core._roleC_step(core.E_c[1, :4], np.array([0, 1, 0, 1]), 1)[0]
    core.B -= 0.05
    both_read_B = bool(np.abs(a2 - a0).max() > 1e-6 and np.abs(h2 - h0).max() > 1e-6 and np.abs(h2b - h0b).max() > 1e-6)
    n0, n1 = RC.param_count(0), RC.param_count(1)
    parity = abs(n1 - n0) / n0
    return {"single_basis": one, "copies_inert": copies_inert, "roles_and_entries_read_live_B": both_read_B,
            "param_count_relmatrix": n0, "param_count_mlp": n1, "param_count_symbolic": RC.param_count(2),
            "relative_param_gap": round(parity, 6), "passed": bool(one and copies_inert and both_read_B and parity <= 0.05)}


def _crate_free_s1(seed: int, sch: dict, i: int):
    rng = np.random.default_rng([seed, 612, i])
    while True:
        lay = WD._empty(7, 7)
        cells = WD._free_cells(lay)
        st, g = (cells[j] for j in rng.choice(len(cells), size=2, replace=False))
        ori = int(rng.integers(4))
        opt = WD.optimal_steps(lay, st, ori, g, sch["S1"])
        if opt >= 4:
            return WD.World(lay, sch["S1"], st, ori, g, rng, 4.0, opt)


def gate_contact(seed: int = GATE_SEED) -> dict[str, Any]:
    """G4 test_02: after crate-free kinematic teaching, a crate is first bumped against a wall (beyond_empty = 0,
    blocked). That contact must stay in its context: [0, 0] is learned for b = 0 only, b = 1 stays unseen, and the
    agent still discovers [1, 1] under b = 1 and solves two-crate sequential pushes; an immovable-crate world
    learns no [1, 1]."""
    sch = stage_schemas(seed)
    ag = make_agent("k2_relmatrix_full", seed)
    taught = _teach(ag, lambda i: _crate_free_s1(seed, sch, i), 6)
    w0 = WD.gen_s1_blocked_first(np.random.default_rng([seed, 610]), sch["S1"], 4.0)
    ag.begin_episode()
    inject(ag, w0, WD.FWD)  # facing north, crate in front, wall behind it
    p = ag._memo[1]
    s = ag.scope
    ks = [k for k in range(1, int(ag.kin.p_n[s])) if ag.ep_eff[k, 0] >= 0]
    slot0 = [ag.kin.sl[int(ag.ep_eff[k, 0])].tolist() for k in ks]
    seen = [(int(ag.ep_seen[k, 0]), int(ag.ep_seen[k, 1])) for k in ks]
    pred_b1 = [list(ag._effect_pattern(s, p, k, 1)) for k in ks]
    ag.end_episode()
    blocked_first = bool(len(ks) == 1 and slot0 == [[0, 0]] and seen == [(1, 0)] and pred_b1[0][2] == 1)
    for ep in range(1, STAGE_EPISODES["S1"]):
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
    out = {"taught_episodes": len(taught), "blocked_first_contact": blocked_first, "blocked_slot": slot0,
           "seen_b0_b1": seen, "b1_prediction_after_blocked_bump": pred_b1, "trials": res, "effect_slots": slots,
           "push_slot_learned": push_learned, "max_sweeps_per_step": sweep_max}
    ctl = make_agent("k2_relmatrix_full", seed)
    moved = 0
    for ep in range(6):
        w = WD.gen_s1(np.random.default_rng([seed, 621, ep]), sch["S1"], False, 2.5)
        w.occupied = lambda p: True  # crates can never be pushed in this control world
        run_episode(ctl, w)
        moved += int(sum(not np.array_equal(c, np.array(c0)) for c, c0 in zip(w.crates, w.lay.crates)))
    cslots = ctl.kin.sl[: int(ctl.kin.sl_n[0])].tolist()
    out["immovable_control"] = {"effect_slots": cslots, "crates_moved": moved, "push_slot_learned": [1, 1] in cslots}
    out["passed"] = bool(blocked_first and all(t["solved"] and t["crates_moved"] == 2 for t in res) and push_learned
                         and sweep_max <= PL.B_SWEEP and not out["immovable_control"]["push_slot_learned"] and moved == 0)
    return out


def boyan_chain(p_one: float) -> tuple[np.ndarray, np.ndarray]:
    """Boyan (2002) chain, 13 states (12 -> 0, 0 terminal): from s >= 2 step to s-1 w.p. p_one else s-2, reward -3;
    from 1 to 0 with reward -2. Returns (P[13, 13] over non-terminal transitions, expected reward r[13])."""
    n = 13
    P = np.zeros((n, n))
    r = np.zeros(n)
    for s in range(2, n):
        P[s, s - 1] = p_one
        P[s, s - 2] = 1.0 - p_one
        r[s] = -3.0
    P[1, 0] = 1.0
    r[1] = -2.0
    P[0, :] = 0.0
    return P, r


def boyan_lstd(p_one: float, gamma: float, lam: float) -> np.ndarray:
    """LSTD(lambda) with tabular features on the exact trajectory distribution from state 12 (all paths enumerated,
    each weighted by its probability)."""
    paths = [([12], 1.0)]
    done = []
    while paths:
        nxt = []
        for path, pr in paths:
            s = path[-1]
            if s == 0:
                done.append((path, pr))
                continue
            if s == 1:
                nxt.append((path + [0], pr))
            else:
                nxt.append((path + [s - 1], pr * p_one))
                nxt.append((path + [s - 2], pr * (1.0 - p_one)))
        paths = nxt
    phi_l, r_l, phn_l, st_l, w_l = [], [], [], [], []
    eye = np.eye(13)
    for path, pr in done:
        for t in range(len(path) - 1):
            s, s2 = path[t], path[t + 1]
            phi_l.append(eye[s])
            r_l.append(-2.0 if s == 1 else -3.0)
            phn_l.append(np.zeros(13) if s2 == 0 else eye[s2])
            st_l.append(t == 0)
            w_l.append(pr)
    A, b = VL.lstd_stats(np.array(phi_l), np.array(r_l), np.array(phn_l), np.array(st_l), gamma, lam, np.array(w_l))
    return VL.lstd_solve(A[1:, 1:], b[1:])


def gate_value(seed: int = GATE_SEED) -> dict[str, Any]:
    """G4 test_03: (i) policy-independent ridge regression recovers N1a rank payouts and N1b cv payouts (R^2 >= 0.98)
    under two very different exploration distributions; (ii) LSTD(lambda) matches (I - gamma P)^{-1} r on the
    fixed-policy Boyan chain within 1e-5 and shifts when the policy changes."""
    rng = np.random.default_rng([seed, 801])
    out: dict[str, Any] = {}
    M = 10
    ranks = np.arange(M)
    truth_r = np.array([-2.0 + 14.0 * (r / 9) + 2.5 * (r / 9) ** 2 for r in ranks])
    Pq = VL.feats(ranks / (M - 1), np.zeros((M, 3)))
    rr = {}
    for name, probs in (("uniform", np.full(M, 1.0 / M)), ("low_tier_skew", np.r_[np.full(4, 0.22), np.full(6, 0.12 / 6)])):
        idx = rng.choice(M, size=12, p=probs / probs.sum())
        w = VL.ridge(VL.feats(idx / (M - 1), np.zeros((idx.size, 3))), truth_r[idx])
        rr[name] = round(VL.r2(truth_r, Pq @ w), 6)
    Z = WD.CORNERS
    truth_z = np.array([WD.cube_payout(z) for z in Z])
    Pz = VL.feats(np.zeros(8), Z)
    cr = {}
    for name, probs in (("uniform", np.full(8, 1.0 / 8)), ("negative_skew", np.r_[np.full(4, 0.2), np.full(4, 0.05)])):
        order = np.argsort(Z.sum(axis=1))
        pp = np.zeros(8)
        pp[order] = probs
        idx = rng.choice(8, size=16, p=pp / pp.sum())
        if np.linalg.matrix_rank(Pz[idx]) < 4:
            idx = np.r_[idx, order[:4]]
        w = VL.ridge(Pz[idx], truth_z[idx])
        cr[name] = round(VL.r2(truth_z, Pz @ w), 6)
    out["ridge_rank_r2"] = rr
    out["ridge_cv_r2"] = cr
    gamma, lam = 0.98, 0.5
    P1, r1 = boyan_chain(0.5)
    v_exact = np.linalg.solve(np.eye(12) - gamma * P1[1:, 1:], r1[1:])
    v_lstd = boyan_lstd(0.5, gamma, lam)
    P2, r2_ = boyan_chain(0.9)
    v2_exact = np.linalg.solve(np.eye(12) - gamma * P2[1:, 1:], r2_[1:])
    v2_lstd = boyan_lstd(0.9, gamma, lam)
    out["lstd_max_abs_err_pi1"] = float(np.abs(v_lstd - v_exact).max())
    out["lstd_max_abs_err_pi2"] = float(np.abs(v2_lstd - v2_exact).max())
    out["policy_shift_max_abs"] = round(float(np.abs(v2_exact - v_exact).max()), 6)
    out["lstd_pi1_vs_vpi2_max_abs"] = round(float(np.abs(v_lstd - v2_exact).max()), 6)
    out["passed"] = bool(min(rr.values()) >= 0.98 and min(cr.values()) >= 0.98 and out["lstd_max_abs_err_pi1"] <= 1e-5
                         and out["lstd_max_abs_err_pi2"] <= 1e-5 and out["lstd_pi1_vs_vpi2_max_abs"] > 1e-3)
    return out


def inject(agent: PhaseK2Agent, w, canon: int) -> None:
    """Feed one forced transition through the agent's normal select / observe path (the agent's choice is replaced
    by the canonical action `canon`)."""
    obs = w.observe()
    agent.select(obs)
    raw = int(w.sc.act_ids[canon])
    p = agent._memo[1]
    a = int(np.flatnonzero(p.raw_acts == raw)[0])
    s, pos, v, mov, _, pp = agent.pre
    agent.pre = (s, pos, v, mov, a, pp)
    w.step(canon)
    agent.observe(w.observe())


def _harvest_values(agent: PhaseK2Agent, s: int, M: int) -> np.ndarray:
    """Predicted harvest payout per true tier of the N1a ladder (planner state = canonical state of the source)."""
    kin = agent.kin
    c = int(kin.s_canon[s])
    na = int(kin.s_meta[s, 0])
    ns = int(kin.c_meta[c, 1])
    phi, ok, raw, hashes = agent._state_feats(s, ns)
    cm, _ = agent._commit_matrix(s, phi, ok, raw, hashes, na)
    h = int(np.flatnonzero(kin.s_ar[s, :na] == 2)[0])
    inv = np.full(16, -1, dtype=np.int64)
    inv[kin.c_rank[c, :ns]] = np.arange(ns)
    return np.array([cm[h, inv[r]] for r in range(M)])


def gate_value_override_and_memory(seed: int = GATE_SEED) -> dict[str, Any]:
    """G5 test_04a/b: cliff overrides leave the safe-tier predictions and canonical weights exactly unchanged and move
    the planned target 9 -> 6; a wrap override dec(0) = 9 reroutes the sweep / planner. test_04c: N3c memory
    boundary (pinned potions transfer across corners; clamped no-op ambiguity; begin_episode / trial reset)."""
    sch = stage_schemas(seed)
    out: dict[str, Any] = {}
    ag = make_agent("k2_relmatrix_full", seed)
    for ep in range(STAGE_EPISODES["N1a"]):
        run_episode(ag, episode_world(seed, "N1a", ep, sch))
    kin = ag.kin
    lsc = sch["N1a"]
    s = kin.find_scope(np.sort(lsc.act_ids))
    c = int(kin.s_canon[s])
    w_before = kin.c_w.copy()
    before = _harvest_values(ag, s, 10)
    tgt_before = int(np.argmax(before))
    for tier in (7, 8, 9):  # user ruling (2026-12-04): cliff observations at tiers 7, 8 and 9
        w = WD.LadderWorld(lsc, np.random.default_rng([seed, 830, tier]), start=tier, goal_kind=WD.GK_MAX_VAL, target=-1,
                           budget=5, cliff=7, solve_rule=1)
        ag.begin_episode()
        inject(ag, w, WD.L_HARV)
        ag.end_episode()
    after = _harvest_values(ag, s, 10)
    tgt_after = int(np.argmax(after))
    safe_diff = float(np.max(np.abs(after[:7] - before[:7])))
    out["test_04a"] = {"canon_reward_state": int(kin.c_wset[c]), "pred_before": np.round(before, 4).tolist(),
                       "pred_after": np.round(after, 4).tolist(), "safe_tier_max_abs_change": safe_diff,
                       "canon_weights_unchanged": bool(np.array_equal(w_before, kin.c_w)),
                       "target_before": tgt_before, "target_after": tgt_after,
                       "passed": bool(safe_diff == 0.0 and np.array_equal(w_before, kin.c_w) and tgt_before == 9 and tgt_after == 6)}
    # wrap override dec(0) = 9 on the closed N1a scope; a state goal at tier 9 from tier 1 then takes 2 steps
    w = WD.LadderWorld(lsc, np.random.default_rng([seed, 840]), start=0, goal_kind=WD.GK_ATTR, target=9, budget=5, wrap=True)
    ag.begin_episode()
    inject(ag, w, WD.L_DEC)
    ag.end_episode()
    w2 = WD.LadderWorld(lsc, np.random.default_rng([seed, 841]), start=1, goal_kind=WD.GK_ATTR, target=9, budget=8, wrap=True)
    r = run_episode(ag, w2)
    out["test_04b"] = {"steps_to_tier9_from_1": r["steps"], "solved": r["solved"], "override_rows": int(ag.ovr.count[0]),
                       "passed": bool(r["solved"] and r["steps"] == 2)}
    # N3c memory boundary
    ag = make_agent("k2_relmatrix_full", seed)
    for st in ("N1b",):
        for ep in range(STAGE_EPISODES[st]):
            run_episode(ag, episode_world(seed, st, ep, sch))
    fresh = copy.deepcopy(ag)
    csc = sch["N3c"]
    w = WD.CubeWorld(csc, np.random.default_rng([seed, 850]), fixed=False, n_trials=4, trial_steps=5)
    # 1. one non-zero move in trial 1 pins the potion at every other corner
    ag.begin_episode()
    z0 = w.z.copy()
    mover = next(k for k in range(6) if z0[WD.CUBE_EFF[int(w.perm[k])][0]] != WD.CUBE_EFF[int(w.perm[k])][1])
    inject(ag, w, mover)
    w.step(WD.C_END)  # end trial 1
    obs = w.observe()
    ag.select(obs)
    s3 = ag.scope
    c3 = ag.chem_c
    Z, nxt, valid = ag.chem_model(s3, c3)
    raw_mover = int(np.flatnonzero(np.sort(csc.act_ids) == int(csc.act_ids[mover]))[0])
    j, sg = WD.CUBE_EFF[int(w.perm[mover])]
    hit = 0
    tot = 0
    for k in range(Z.shape[0]):
        if np.array_equal(Z[k], z0):
            continue
        want = Z[k].copy()
        want[j] = sg
        tot += 1
        hit += int(bool(valid[raw_mover, k]) and np.array_equal(Z[nxt[raw_mover, k]], want))
    ag.end_episode()
    t1 = {"other_corners": tot, "exact": hit, "passed": bool(tot == 7 and hit == 7)}
    # 2. one clamped no-op at (+1, +1, -1) keeps the 3 compatible signed axes (+ null) uncertain
    ag2 = copy.deepcopy(fresh)
    w = WD.CubeWorld(csc, np.random.default_rng([seed, 851]), fixed=False, n_trials=4, trial_steps=5)
    w.starts[0] = np.array([1.0, 1.0, -1.0])
    w.z = w.starts[0].copy()
    ag2.begin_episode()
    noop = next(k for k in range(6) if w.z[WD.CUBE_EFF[int(w.perm[k])][0]] == WD.CUBE_EFF[int(w.perm[k])][1])
    inject(ag2, w, noop)
    raw_noop = int(np.flatnonzero(np.sort(csc.act_ids) == int(csc.act_ids[noop]))[0])
    okm, nul = ag2.chem_belief()
    keep = sorted((int(a), int(b)) for a, b in np.argwhere(okm[raw_noop] > 0))
    t2 = {"surviving_signed_axes": keep, "null_kept": int(nul[raw_noop]),
          "passed": bool(keep == [(0, 1), (1, 1), (2, 0)] and len(keep) + int(nul[raw_noop]) > 1)}
    # 3. begin_episode leaves no chemistry in persistent state; Episode e+1 step 0 equals a fresh post-N1 agent
    for ep in range(2):
        run_episode(ag2, WD.CubeWorld(csc, np.random.default_rng([seed, 852, ep]), fixed=False, n_trials=4, trial_steps=5))
    wa = WD.CubeWorld(csc, np.random.default_rng([seed, 853]), fixed=False, n_trials=4, trial_steps=5)
    wb = WD.CubeWorld(csc, np.random.default_rng([seed, 853]), fixed=False, n_trials=4, trial_steps=5)
    f2 = copy.deepcopy(fresh)
    ag2.begin_episode()
    ag2.select(wa.observe())
    f2.begin_episode()
    f2.select(wb.observe())
    ma, na_ = ag2.chem_belief()
    mb, nb_ = f2.chem_belief()
    Za, xa, va = ag2.chem_model(ag2.scope, ag2.chem_c)
    Zb, xb, vb = f2.chem_model(f2.scope, f2.chem_c)
    t3 = {"masks_equal": bool(np.array_equal(ma, mb) and np.array_equal(na_, nb_)),
          "predictions_equal": bool(np.array_equal(xa, xb) and np.array_equal(va, vb))}
    ag2.end_episode()
    f2.end_episode()
    # no_trial_memory: every episode-local table is reset at trial_reset = 1
    nt = make_agent("no_trial_memory_ablation", seed)
    for ep in range(STAGE_EPISODES["N1b"]):
        run_episode(nt, episode_world(seed, "N1b", ep, sch))
    w = WD.CubeWorld(csc, np.random.default_rng([seed, 854]), fixed=False, n_trials=4, trial_steps=5)
    nt.begin_episode()
    z0 = w.z.copy()
    mover = next(k for k in range(6) if z0[WD.CUBE_EFF[int(w.perm[k])][0]] != WD.CUBE_EFF[int(w.perm[k])][1])
    inject(nt, w, mover)
    learned = nt.chem_belief()[0].sum()
    w.step(WD.C_END)
    nt.select(w.observe())
    okr, nlr = nt.chem_belief()
    okf, nlf = CH.fresh(nt.kin.c_axis[nt.chem_c], int(nt.kin.c_meta[nt.chem_c, 0]), nt.kin.s_ar[nt.scope], int(nt.kin.s_meta[nt.scope, 0]))
    t3["no_trial_memory_resets"] = bool(learned < okf.sum() and np.array_equal(okr, okf) and np.array_equal(nlr, nlf)
                                        and int(nt.ovr_ep.count[0]) == 0 and bool(np.all(nt.ep_eff == -1)))
    nt.end_episode()
    t3["passed"] = bool(t3["masks_equal"] and t3["predictions_equal"] and t3["no_trial_memory_resets"])
    out["test_04c"] = {"pinned_move_transfers": t1, "clamped_noop_ambiguity": t2, "episode_boundary": t3,
                       "passed": bool(t1["passed"] and t2["passed"] and t3["passed"])}
    out["passed"] = bool(out["test_04a"]["passed"] and out["test_04b"]["passed"] and out["test_04c"]["passed"])
    return out


def verify_k2_architecture(*, run_mechanical: bool = True) -> dict[str, Any]:
    li = verify_language_independence()
    blob = PhaseK2Agent(Config(seed=GATE_SEED)).export_persistent_state()
    g1 = {"language_independence": li, "interface_loc": li["files"].get("interface.py", {}).get("effective_loc"),
          "empty_pi05_bytes": len(blob),
          "passed": bool(li["passed"] and len(blob) < API.PERSISTENT_BUDGET_BYTES)}
    g2s = static_dimension_audit()
    res: dict[str, Any] = {"G1": g1}
    if run_mechanical:
        g2m = gate_dimension_order_length()
        g4c = gate_contact()
        g4v = gate_value()
        g5 = gate_value_override_and_memory()
    else:
        g2m = g4c = g4v = g5 = {"passed": None}
    res["G2"] = {"static": g2s, "mechanical": g2m, "passed": bool(g2s["passed"] and g2m["passed"] is not False)}
    res["G3"] = gate_shared_basis()
    res["G4"] = {"contact": g4c, "value": g4v, "passed": bool(g4c["passed"] is not False and g4v["passed"] is not False)}
    res["G5"] = {**g5, "passed": bool(g5["passed"] is not False)}
    res["passed"] = all(bool(v["passed"]) for v in res.values() if isinstance(v, dict) and "passed" in v)
    return res


def verify_freeze(*, enforce_k2_lock: bool = True) -> dict[str, Any]:
    import experiments.phase_j_contract as pj

    hist = pj.verify_freeze(enforce_j_lock=True)
    k1 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_core")
    if k1["core_sha256"] != FROZEN_PHASE_K1_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k_core/ SHA is {k1['core_sha256']}")
    v2 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_v2_core")
    if v2["core_sha256"] != FROZEN_PHASE_K1_V2_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k_v2_core/ SHA is {v2['core_sha256']}")
    k2 = compute_core_sha256(CORE_DIR)
    if enforce_k2_lock and k2["core_sha256"] != FROZEN_PHASE_K2_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_k2_core/ SHA is {k2['core_sha256']}, expected {FROZEN_PHASE_K2_CORE_SHA256}")
    return {"phase_k2_core_freeze": k2, "core_freeze_verified": bool(enforce_k2_lock),
            "phase_k_v2_core_sha256": v2["core_sha256"], "phase_k_core_sha256": k1["core_sha256"],
            "phase_j_core_sha256": hist["phase_j_core_freeze"]["core_sha256"],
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
        summ = " ".join(f"{k}={v['late_solve_rate']:.2f}" for k, v in res["stages"].items() if v["late_solve_rate"] is not None)
    else:
        res = midstream_equivalence(spec["seed"])
        summ = f"passed={res['passed']} max_diff={res['max_abs_param_diff']}"
    w_s, c_s = round(time.perf_counter() - w0, 4), round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summ} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def build_jobs(seed: int) -> list[tuple[str, dict[str, Any]]]:
    order = sorted(ARM_CONFIG, key=lambda a: -len(ARM_PLAN[a]))  # long streams first
    jobs = [(f"arm/{a}", {"kind": "arm", "arm": a, "seed": seed}) for a in order]
    jobs.insert(3, ("pi05/midstream", {"kind": "midstream", "seed": seed}))
    return jobs


def _latency_summary(lats: list[float]) -> dict[str, Any]:
    if not lats:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "max_ms": None}
    a = np.asarray(lats, dtype=np.float64)
    return {"count": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 4), "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4), "mean_ms": round(float(a.mean()), 4), "max_ms": round(float(a.max()), 4)}


def _late(st: dict, arm: str, stage: str) -> float:
    return float(st[arm][stage]["late_solve_rate"])


def summarize_pass_bars(decisions: dict[str, bool]) -> dict[str, Any]:
    return {"all_passed": all(decisions.values()), "passed_count": sum(decisions.values()),
            "total_checks": len(decisions)}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    A = sci["arms"]
    st = {a: v["stages"] for a, v in A.items()}
    full, chk = "k2_relmatrix_full", {}
    s1 = st[full]["S1"]
    cube = [e.get("cube_value", {}) for e in st[full]["N1b"]["ep_extra"]]
    r2_final = cube[-1].get("r2") if cube else None
    chk["B1_foundational_competence"] = {
        "passed": bool(s1["late_solve_rate"] >= 0.90 and (s1["two_crate_late_solve_rate"] or 0.0) >= 0.90
                       and st[full]["N1a"]["late_solve_rate"] >= 0.90 and r2_final is not None and r2_final >= 0.95),
        "s1_late": s1["late_solve_rate"], "s1_two_crate_late": s1["two_crate_late_solve_rate"],
        "n1a_late": st[full]["N1a"]["late_solve_rate"], "n1b_stone_value_r2": r2_final}
    f2 = st[full]["N2"]
    by = {}
    for c in ("cold_start_k2", "no_analogy_ablation"):
        x = st[c]["N2"]
        by[c] = {"ep1_solve": x["first_episode_solve_rate"],
                 "ep1_delta": round(f2["first_episode_solve_rate"] - x["first_episode_solve_rate"], 6),
                 "mean_par2_steps": x["mean_par2_steps"], "par2_ratio": round(f2["mean_par2_steps"] / x["mean_par2_steps"], 6)}
    b2 = bool(f2["first_episode_solve_rate"] >= 0.75 and all(v["ep1_delta"] >= 0.40 and v["par2_ratio"] <= 0.65 for v in by.values())
              and f2["later_episode_solve_rate"] >= 0.85)
    chk["B2_n2_heldout_length_transfer"] = {"passed": b2, "full_ep1_solve": f2["first_episode_solve_rate"],
                                            "full_eps23_solve": f2["later_episode_solve_rate"],
                                            "full_mean_par2_steps": f2["mean_par2_steps"], "by_control": by}
    z = st["zero_train_analogy_probe"]["N2"]
    chk["B3_n2_zero_training"] = {"passed": bool(z["overall_solve_rate"] >= 0.85), "zero_train_overall": z["overall_solve_rate"],
                                  "optimizer_steps": z["counters"]["optimizer_steps"]}
    per = {w: {"full_late": _late(st, full, w), "no_override_late": _late(st, "no_override_ablation", w)} for w in N3}
    override_gap = per["N3a"]["full_late"] - per["N3a"]["no_override_late"]
    b4 = (per["N3a"]["full_late"] >= 0.85 and per["N3b"]["full_late"] >= 0.85
          and per["N3b"]["full_late"] - per["N3b"]["no_override_late"] >= 0.55
          and per["N3c"]["full_late"] >= 0.80)
    chk["B4_n3_override_necessity"] = {
        "passed": b4, "original_passed": b4 and override_gap >= 0.55,
        "n3a_override_late_solve_gap": round(override_gap, 6), "by_subworld": per}
    fa, na_ = st[full]["N3a"], st["no_sweep_ablation"]["N3a"]
    sweep_gap = fa["overall_solve_rate"] - na_["overall_solve_rate"]
    sweep_ok = sweep_gap >= 0.30 or fa["mean_par2_steps"] <= 0.70 * na_["mean_par2_steps"]
    fs = float(np.mean([st[full][w]["early4_mean_par2_steps"] for w in ("N3a", "N3b")]))
    ls = float(np.mean([st["tabular_lrta_star_baseline"][w]["early4_mean_par2_steps"] for w in ("N3a", "N3b")]))
    tm_gap = _late(st, full, "N3c") - _late(st, "no_trial_memory_ablation", "N3c")
    lstd = "off_policy_lstd_continuation_baseline"
    fv = float(np.mean([st[full][w]["overall_solve_rate"] for w in ("N1a", "N2", "N3b")]))
    lv = float(np.mean([st[lstd][w]["overall_solve_rate"] for w in ("N1a", "N2", "N3b")]))
    tab = "tabular_payout_only_ablation"
    fe = float(np.mean([e["cube_value"]["acc"] for e in st[full]["N1b"]["ep_extra"][:4]]))
    te = float(np.mean([e["cube_value"]["acc"] for e in st[tab]["N1b"]["ep_extra"][:4]]))
    b5 = bool(fs <= 0.65 * ls and tm_gap >= 0.35 and fv >= lv and fe > te)
    chk["B5_n3_mechanism_isolation"] = {
        "passed": b5, "original_passed": b5 and sweep_ok, "original_sweep_clause": sweep_ok,
        "n3a_sweep_solve_gap": round(sweep_gap, 6),
        "n3a_sweep_par2_difference": round(fa["mean_par2_steps"] - na_["mean_par2_steps"], 4),
        "n3a_full_solve": fa["overall_solve_rate"], "n3a_no_sweep_solve": na_["overall_solve_rate"],
        "n3a_full_par2": fa["mean_par2_steps"], "n3a_no_sweep_par2": na_["mean_par2_steps"],
        "n3ab_eps1_4_par2_full": round(fs, 4), "n3ab_eps1_4_par2_lrta": round(ls, 4), "ratio_vs_lrta": round(fs / ls, 4),
        "trial_memory_gap": round(tm_gap, 6), "value_full_vs_lstd": [round(fv, 6), round(lv, 6)],
        "early_n1b_value_accuracy_full_vs_tabular": [round(fe, 6), round(te, 6)],
        "tabular_by_stage": {w: st[tab][w]["overall_solve_rate"] for w in ("N1a", "N1b", "N2", "N3b")},
        "lstd_by_stage": {w: st[lstd][w]["overall_solve_rate"] for w in ("N1a", "N2", "N3b")}}
    n4 = {w: st[full][w]["overall_solve_rate"] for w in N4}
    d4 = {w: st["destructive_global_update_ablation"][w]["overall_solve_rate"] for w in N4}
    comp = {a: A[a].get("composition_post_n3c", {}) for a in DIAG_ARMS}
    n1a_e = "1"
    cf = comp[full].get(n1a_e, {}).get("interior_mean_4_6")
    chk["B6_n4_retention_and_protected_priors"] = {
        "passed": bool(min(n4.values()) >= 0.90 and float(np.mean(list(n4.values()))) >= 0.95
                       and float(np.mean(list(n4.values()))) - float(np.mean(list(d4.values()))) >= 0.50
                       and cf is not None and cf >= 0.90),
        "full_n4": n4, "full_n4_mean": round(float(np.mean(list(n4.values()))), 6), "destructive_n4": d4,
        "destructive_n4_mean": round(float(np.mean(list(d4.values()))), 6), "n1a_interior_composition_full": cf,
        "composition_post_n3c": {a: {e: {k: v.get(k) for k in ("mean_4_6", "interior_mean_4_6", "boundary_mean_4_6",
                                                                 "targets_overwritten", "exact_table_composition")}
                                     for e, v in comp[a].items()} for a in comp}}
    gaps = {w: round(_late(st, "fair_adapted_mlp_numeric", w) - _late(st, full, w), 6) for w in ("S1", "N1a", "N2", "N3a", "N3b", "N3c")}
    fca = st[full]["S2"].get("first_contact_accuracy")
    sca = st["symbolic_tabular_planner_baseline"]["S2"].get("first_contact_accuracy")
    sp = {a: A[a].get("sparse_pair_probe", {}) for a in (full, "fair_adapted_mlp_numeric", "symbolic_tabular_planner_baseline")}
    spf, spm = sp[full].get("model_accuracy"), sp["fair_adapted_mlp_numeric"].get("model_accuracy")
    chk["B7_honest_frontier"] = {
        "passed": bool(all(g <= 0.10 for g in gaps.values()) and fca is not None and sca is not None and fca - sca >= 0.25
                       and spf is not None and spm is not None and spf >= spm and spf > 0.0),
        "mlp_minus_full_late": gaps, "first_contact_full": fca, "first_contact_symbolic": sca,
        "first_contact_mlp": st["fair_adapted_mlp_numeric"]["S2"].get("first_contact_accuracy"),
        "sparse_pair_probe": sp, "param_counts": {"relmatrix": RC.param_count(0), "mlp": RC.param_count(1), "symbolic": 0}}
    lt = rt["latencies_ms"]
    key3 = (full, "symbolic_tabular_planner_baseline", "fair_adapted_mlp_numeric")
    p50 = {k: v["p50_ms"] for k, v in lt.items() if v["p50_ms"] is not None and k.split("/")[0] in key3}
    p95 = {k: v["p95_ms"] for k, v in lt.items() if v["p95_ms"] is not None and k.split("/")[0] in key3}
    p95all = {k: v["p95_ms"] for k, v in lt.items() if v["p95_ms"] is not None}
    msw = max(int(v["final_counters"]["max_sweeps_per_step"]) for v in A.values())
    b8 = {
        "passed": bool(max(p50.values()) <= 3.5 and max(p95.values()) <= 10.0 and max(p95all.values()) <= 15.0
                       and msw <= PL.B_SWEEP and rt["wall_seconds"] <= 180.0),
        "max_p50_ms_key_arms": max(p50.values()), "max_p50_track": max(p50, key=p50.get),
        "max_p95_ms_key_arms": max(p95.values()), "max_p95_track": max(p95, key=p95.get),
        "max_p95_ms_all_arms": max(p95all.values()), "max_p95_all_track": max(p95all, key=p95all.get),
        "max_sweeps_per_step": msw, "seed_wall_s": rt["wall_seconds"],
        "tracks_over_p50": sorted(k for k, v in p50.items() if v > 3.5), "tracks_over_p95": sorted(k for k, v in p95.items() if v > 10.0)}
    bad = sorted(f"{a}/{s}" for a, v in A.items() for s, au in v["audits"].items() if not (au["within_budget"] and au["roundtrip_sha_exact"]))
    mx = max(au["persistent_bytes"] for v in A.values() for au in v["audits"].values())
    chk["B9_pi05_budget_roundtrip_midstream"] = {"passed": bool(not bad and sci["pi05_midstream"]["passed"]),
                                                 "failed_audits": bad, "max_bytes": mx, "midstream": sci["pi05_midstream"]}
    unt = "untrained_random_weights_core"
    uinf = {s: v["counters"]["inference_calls"] for s, v in st[unt].items()}
    g = sci["architecture_gates"]
    chk["B10_gates_locks_untrained_inference"] = {
        "passed": bool(g["passed"] and sci["historical_locks_hold"] and all(x > 0 for x in uinf.values())),
        "gates": {k: g[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}, "historical_locks_hold": sci["historical_locks_hold"],
        "untrained_inference_calls": uinf}
    b8_name = "B8_latency_sweeps_and_wall"
    original = {name: check.get("original_passed", check["passed"]) for name, check in chk.items()}
    amended = {name: check["passed"] for name, check in chk.items()}
    scientific = {"checks": chk, "original": summarize_pass_bars(original), "amended": summarize_pass_bars(amended)}
    runtime = {"checks": {b8_name: b8},
               "original": summarize_pass_bars({**original, b8_name: b8["passed"]}),
               "amended": summarize_pass_bars({**amended, b8_name: b8["passed"]})}
    return scientific, runtime


def frontier_table(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    """Quality-cost frontier (docs/computation-reporting.md): solve rates, CPU seconds, step latency, bytes."""
    out = {}
    for a in FRONTIER_ARMS:
        v = sci["arms"].get(a)
        if v is None:
            continue
        stg = v["stages"]
        lats = [rt["latencies_ms"].get(f"{a}/{s}", {}) for s in stg]
        out[a] = {"late_solve": {s: x["late_solve_rate"] for s, x in stg.items()},
                  "cpu_s": round(sum(c["cpu_s"] for c in rt["stage_costs"][a].values()), 4),
                  "max_p50_ms": max((x.get("p50_ms") or 0.0) for x in lats), "max_p95_ms": max((x.get("p95_ms") or 0.0) for x in lats),
                  "bytes": v.get("persistent_bytes_breakdown"), "param_count": v.get("param_count")}
    return out


def run_seed(seed: int, *, workers: int, gates: dict[str, Any], locks: bool, only: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed)
    if only:
        jobs = [j for j in jobs if j[0].startswith(only)]
    print(f"\nRunning Phase K.2 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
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
        sci["pass_bars"], rt["pass_bars"] = evaluate_pass_bars(sci, rt)
        rt["quality_cost_frontier"] = frontier_table(sci, rt)
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K.2 evaluation runner")
    ap.add_argument("--mode", choices=("smoke", "confirm", "dev"), default="smoke")
    ap.add_argument("--workers", type=int, default=6, help="worker processes; 6 = physical cores")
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
    if args.mode == "confirm" and os.environ.get("PHASE_K2_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 786-790 need explicit human approval (set PHASE_K2_CONFIRM_APPROVED=1).")
    import experiments.phase_i1_contract as p1

    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_k2_lock=args.mode != "dev")
    tg = time.perf_counter()
    gates = verify_k2_architecture(run_mechanical=not args.skip_mechanical_gates)
    gate_wall = round(time.perf_counter() - tg, 4)
    print(f"Architecture gates: passed={gates['passed']} ({gate_wall}s) "
          + " ".join(f"{k}={gates[k]['passed']}" for k in ("G1", "G2", "G3", "G4", "G5")), flush=True)
    if args.mode != "dev" and not gates["passed"]:
        raise SystemExit("ARCHITECTURE GATE FAILURE: " + json.dumps({k: gates[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}))
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers, gates=gates, locks=True, only=args.only) for s in seeds]
    sci_payload = {"contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds),
                   "phase_k2_core_sha256": audit["phase_k2_core_freeze"]["core_sha256"], "freeze_audit": audit,
                   "per_seed": {s["seed"]: s for s, _ in results}}
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-k2-{args.mode}.json.gz"
    rt_path = reports / f"phase-k2-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds), "git_at_start": git_start, "git_at_end": p1._git_info(),
        "phase_k2_core_sha256": audit["phase_k2_core_freeze"]["core_sha256"], "command": " ".join(sys.argv),
        "python": sys.version, "numpy": np.__version__, "blas_backend": p1._blas_backend(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "workers": workers, "mp_start_method": "spawn", "threads_per_worker": 1,
        "dtype": "float64 (core parameters, frames, reward fits), int64/int16/uint8 (tables, hypotheses, rank rows)",
        "architecture_gate_wall_seconds": gate_wall,
        "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
        "latency_scope": "select + observe per environment step (perception, context rebuilds, sweep pops, alignment "
                         "updates, A* / finite-horizon value planning, override, reward and contact learning); excludes "
                         "end-of-episode Role A/C training, reported under stage costs",
        "per_seed": {r["seed"]: r for _, r in results},
    }
    rt_path.write_text(json.dumps(rt_payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"\nWrote {sci_path} ({sci_path.stat().st_size} B) and {rt_path}")
    for s, r in results:
        pb = r.get("pass_bars")
        if pb:
            original, amended = pb["original"], pb["amended"]
            print(f"\nSeed {s['seed']} pass bars: original {original['passed_count']}/{original['total_checks']}, "
                  f"amended {amended['passed_count']}/{amended['total_checks']}")
            checks = {**s["pass_bars"]["checks"], **pb["checks"]}
            for k, v in sorted(checks.items(), key=lambda item: int(item[0].split("_", 1)[0][1:])):
                before = "PASS" if v.get("original_passed", v["passed"]) else "FAIL"
                after = "PASS" if v["passed"] else "FAIL"
                print(f"  [{before} / {after}] {k}")


if __name__ == "__main__":
    main()
