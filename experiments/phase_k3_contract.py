"""Phase K.3 evaluation runner (docs/phase-k3-contract.md; spec docs/phase-k3-spec.md).

  1. Startup gates (`verify_k3_architecture`, failing immediately on any violation outside dev mode):
     G1 host-language independence (static AST audit of `src/phase_k3_core/`, perimeter <= 120 LOC, PI06 < 5 MiB);
     G2 order-orientation gauge invariance + held-out lengths + general PState (static audit + test_01 (a)-(b));
     G3 one live shared basis B for Role A / prompt / Role C + MLP parameter parity within 5%;
     G4 ordered prompt role reversal + zero-shot recombination, single-pass O(T) HER slicing with V1 induction,
        bypass-admissible h_rel (test_02a-c);
     G5 Beta-Binomial IDENTIFIED / CONFOUNDED / UNRESOLVED setter gate + protected coupled override (test_03a-b).
     Plus the SHA-256 locks of every historical core (Phase I / I.2 / J / K.1 / K.1-v2 / K.2) and, outside dev mode,
     of `src/phase_k3_core/` (`FROZEN_PHASE_K3_CORE_SHA256`).
  2. Arms (16 jobs) over S1 -> N1a -> N2 -> R1a -> R1b -> R1c -> R2a -> R2b -> R3a -> R3b -> R3c -> R4, plus the
     PI06 mid-R3 resume job.
  3. Deterministic receipt `reports/phase-k3-{mode}.json.gz` (mtime=0) + separate runtime receipt.

Seed policy: DEV_SEEDS 791-794 (dev mode writes outside reports/), smoke = 795 only. Confirmation seeds
796-800 need explicit human approval (`PHASE_K3_CONFIRM_APPROVED=1`).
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

from experiments import phase_k2_worlds as K2W  # noqa: E402
from experiments import phase_k3_worlds as WD  # noqa: E402
from experiments.phase_k3_worlds import STAGE_EPISODES, episode_world, stage_schemas  # noqa: E402
from src.general_core import compute_core_sha256  # noqa: E402
from src.phase_k3_core import Config, PhaseK3Agent  # noqa: E402
from src.phase_k3_core import align as AL  # noqa: E402
from src.phase_k3_core import api as API  # noqa: E402
from src.phase_k3_core import causal as CA  # noqa: E402
from src.phase_k3_core import interface as IO  # noqa: E402
from src.phase_k3_core import planner as PL  # noqa: E402
from src.phase_k3_core import relcore as RC  # noqa: E402
from src.phase_k3_core.persist import pack, sha256  # noqa: E402
from src.phase_k3_core.state import EPH, Rng, perceive  # noqa: E402

FROZEN_PHASE_K3_CORE_SHA256 = "3896dec7ccb739f720ad7f992640a691b3179978f7dff37dc642deed05f1d8dd"
FROZEN_PHASE_K2_CORE_SHA256 = "69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d"
FROZEN_PHASE_K1_V2_CORE_SHA256 = "6232f6a21c95285540984536015233c6b570fa9b4b06ff1c0c505155f7fcb326"
FROZEN_PHASE_K1_CORE_SHA256 = "e7f2b610534dfe597c69c8f43338f5a736ca8814813a21f4b401fc1917d64ca9"

DEV_SEEDS: tuple[int, ...] = (791, 792, 793, 794)
SMOKE_SEEDS: tuple[int, ...] = (795,)
CONFIRM_SEEDS: tuple[int, ...] = (796, 797, 798, 799, 800)
GATE_SEED = 791  # the startup gates run on a dev seed only (never touches 795-800)
CONTRACT_DOC = "docs/phase-k3-contract.md"
CORE_DIR = REPO_ROOT / "src" / "phase_k3_core"
MAIN = ("S1", "N1a", "N2", "R1a", "R1b", "R1c", "R2a", "R2b", "R3a", "R3b", "R3c")
R4 = ("R4_S1", "R4_S2", "R4_N1a", "R4_N2", "R4_R1a", "R4_R1b", "R4_R1c")
COMP_K = (4, 5, 6)
COMP_SEQ = 200

ARM_CONFIG: dict[str, dict[str, int]] = {
    "k3_relmatrix_full": {},
    "symbolic_tabular_planner_baseline": {"backend": 2},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "cold_start_k3": {},
    "no_analogy_ablation": {},
    "zero_train_transfer_probe": {},
    "no_her_slice_ablation": {"use_her_slice": 0},
    "no_prompt_grounding_ablation": {"use_prompt": 0},
    "observational_no_confirm_ablation": {"require_intervention": 0},
    "no_override_ablation": {"use_override": 0},
    "no_sweep_ablation": {"sweep": 0},
    "tabular_lrta_star_baseline": {"planner_lrta": 1, "use_align": 0},
    "naive_anchor_only_ablation": {"ewc_mode": 1},
    "no_replay_only_ablation": {"use_replay": 0},
    "destructive_global_update_ablation": {"use_override": 0, "destructive": 1, "ewc_mode": 2},
    "untrained_random_weights_core": {"freeze_weights": 1, "learn_transitions": 0},
}
# (stage, fresh agent before this stage, weights frozen during this stage)
FULL_STREAM = [(st, False, False) for st in MAIN] + [(st, False, True) for st in R4]
TO_R1C = FULL_STREAM[:6]
TO_R2B = FULL_STREAM[:8]
TO_R3 = FULL_STREAM[:11]
ARM_PLAN: dict[str, list[tuple[str, bool, bool]]] = {
    "k3_relmatrix_full": FULL_STREAM,
    "symbolic_tabular_planner_baseline": FULL_STREAM,
    "fair_adapted_mlp_numeric": FULL_STREAM,
    "cold_start_k3": [("N2", True, False), ("R2a", True, False), ("R2b", True, False), ("R3a", True, False),
                      ("R3b", True, False)],
    "no_analogy_ablation": TO_R3,
    "zero_train_transfer_probe": TO_R2B,
    "no_her_slice_ablation": TO_R1C,
    "no_prompt_grounding_ablation": TO_R2B,
    "observational_no_confirm_ablation": TO_R3,
    "no_override_ablation": TO_R3,
    "no_sweep_ablation": TO_R3,
    "tabular_lrta_star_baseline": [("R3a", True, False), ("R3b", True, False)],
    "naive_anchor_only_ablation": FULL_STREAM,
    "no_replay_only_ablation": FULL_STREAM,
    "destructive_global_update_ablation": FULL_STREAM,
    "untrained_random_weights_core": [(st, False, True) for st in ("S1", "N1a", "N2", "R1a", "R1b", "R1c")],
}
FRESH_PER_DOMAIN = {"cold_start_k3"}
NO_ALIGN_IN = {"no_analogy_ablation": ("N2", "R2a", "R3a", "R3b")}  # use_align = 0 only in these stages
DIAG_ARMS = {"k3_relmatrix_full", "fair_adapted_mlp_numeric", "symbolic_tabular_planner_baseline",
             "destructive_global_update_ablation", "naive_anchor_only_ablation", "no_replay_only_ablation"}
CLONE_ARMS = {"k3_relmatrix_full", "fair_adapted_mlp_numeric", "symbolic_tabular_planner_baseline",
              "no_prompt_grounding_ablation"}
FRONTIER_ARMS = ("k3_relmatrix_full", "symbolic_tabular_planner_baseline", "fair_adapted_mlp_numeric")
ZT_FROZEN = {"N2", "R2a", "R2b"}


def make_agent(arm: str, seed: int) -> PhaseK3Agent:
    return PhaseK3Agent(Config(seed=seed, **ARM_CONFIG[arm]))


# ---------------------------------------------------------------------------
# Episode / stage execution
# ---------------------------------------------------------------------------


def _first_role(agent: PhaseK3Agent, w, stage: str, ep: int, schemas: dict) -> dict[str, Any] | None:
    """R2a first-contact / first-role prediction on the recombinant prototypes, at the first select of a domain:
    grid domains -- does the agent predict that carrying the recombinant key satisfies the canonical door guard
    (truth: yes); relational domains -- is each recombinant partner's raw action mapped to the canonical column of
    the R1c action with the same role (truth: R1c's raw index of that role)."""
    if stage != "R2a" or ep % WD.R2A_EPS_PER_DOMAIN != 0:
        return None
    s = agent.scope
    cz = agent.cz
    if isinstance(w, WD.GridWorld):
        p = agent._memo[1]
        hit = [i for i, it in enumerate(w.items) if it.rec]
        if not hit:
            return None
        eid = int(w._ids[int(w.lay.walls.sum()) + hit[0]])
        e = np.flatnonzero(p.ids == eid)
        if e.size == 0:
            return None
        key_pairs = p.xd[e]
        door_h = 0
        c = _entry_of_stage(agent, schemas["R1"].act_ids)
        if c >= 0:
            for r in cz.canon_rows(c).tolist():
                if int(cz.ci[r, CA.CI_EFF]) == CA.EF_SET and int(cz.ci[r, CA.CI_GK]) == CA.G_CARRY_EQ:
                    door_h = int(cz.ci[r, CA.CI_PH])
        if door_h == 0:
            return {"pred": 0, "truth": 1, "correct": 0, "n": 1, "kind": "grid_key_guard"}
        pr = float(agent.core.v1_prob(key_pairs, cz.pairs_of(door_h)[None])[0])
        return {"pred": int(pr >= API.V1_ACCEPT), "truth": 1, "correct": int(pr >= API.V1_ACCEPT), "n": 1,
                "kind": "grid_key_guard", "prob": round(pr, 4)}
    r1c = schemas["R1c"]
    r1c_raw = np.sort(r1c.act_ids)
    ref = WD.RelWorld(r1c, np.random.default_rng(0), WD.R1C_ITEMS, WD.R1C_SWITCHES, True, False, False, 0, 10)
    raws = np.sort(w.sc.act_ids)
    out = {"correct": 0, "n": 0, "kind": "rel_role_map", "roles": {}}
    for role, act in (("reagent", ("take", "reagent")), ("sw_true", ("act", "sw_true")), ("vessel", "process")):
        if act not in w.actions or act not in ref.actions:
            continue
        a_new = int(np.flatnonzero(raws == int(w.sc.act_ids[w.actions.index(act)]))[0])
        a_ref = int(np.flatnonzero(r1c_raw == int(r1c.act_ids[ref.actions.index(act)]))[0])
        got = int(cz.ix_col[s, a_new])
        source = _entry_of_stage(agent, r1c.act_ids)
        ok = int(source >= 0 and int(cz.ix_ent[s]) == source and got == a_ref)
        out["roles"][role] = {"mapped": got, "truth": a_ref, "correct": ok}
        out["correct"] += ok
        out["n"] += 1
    return out


def run_episode(agent: PhaseK3Agent, w, stage: str = "", ep: int = 0, schemas: dict | None = None) -> dict[str, Any]:
    agent.begin_episode()
    fr = None
    first = True
    relational = isinstance(w, WD.RelWorld)
    lever_pulls = 0
    while not w.done():
        obs = w.observe()
        raw = agent.select(obs)
        if first:
            fr = _first_role(agent, w, stage, ep, schemas) if schemas is not None else None
            first = False
        canon = w.canon_of_raw(raw)
        if relational:
            lever_pulls += int(w.actions[canon] == "pull")
        w.step(canon)
        agent.observe(w.observe())
    rec = {"solved": int(w.solved()), "steps": int(w.steps), "failed": int(getattr(w, "failed", False)),
           "return": round(float(getattr(w, "ret", 0.0)), 6), "probes": int(agent.ep[API.EP_PROBES]),
           "surprises": int(agent.ep[API.EP_SURPRISE]), "align_done_step": int(agent.ep[API.EP_ALIGN_DONE]),
           "fallback_steps": int(agent.ep[API.EP_FALLBACK]), "explore_plans": int(agent.ep[API.EP_EXPLORE]),
           "plans": int(agent.ep[API.EP_PLANS]), "identified_after_probes": int(agent.ep[API.EP_IDENTIFIED]),
           "interactions": int(agent.ep[API.EP_IX]), "slice_visited": int(agent.ep[API.EP_SLICE_VISITED]),
           "trial_mode": int(agent.ep[API.EP_TRIAL_MODE]), "first_role": fr}
    if hasattr(w, "harvested"):
        rec["harvested"] = int(w.harvested)
    if hasattr(w, "pickups"):
        rec["pickups"] = int(w.pickups)
    if relational:
        rec["lever_failed"] = int(w.failed)
        rec["lever_pulls"] = lever_pulls
    agent.end_episode()
    return rec


def _setter_report(agent: PhaseK3Agent, world: WD.RelWorld | None = None) -> dict[str, Any]:
    cz = agent.cz
    scope = candidate = target = -1
    if world is not None:
        raw = np.sort(world.sc.act_ids)
        scope = agent.kin.find_scope(raw)
        candidate = int(np.searchsorted(raw, world.sc.act_ids[world.actions.index("pull")]))
        target = int(np.searchsorted(raw, world.sc.act_ids[world.actions.index("open")]))
    rows = []
    for j in range(int(cz.st_n[0])):
        context, row_scope, action, _, state, bit = (int(x) for x in cz.st_meta[j])
        if world is not None and (row_scope != scope or action != candidate or int(cz.cx_meta[context, 1]) != target):
            continue
        k1, n1, k0, n0 = (int(x) for x in cz.st_cnt[j])
        rows.append({"target_ctx": context, "scope": row_scope, "action": action,
                     "state": state, "bit": bit, "k1": k1, "n1": n1, "k0": k0, "n0": n0,
                     "ln_bf10": round(CA.ln_bf10(k1, n1, k0, n0), 4), "t_ref": cz.t_ref(j)})
    return {"rows": rows, "n_identified": sum(r["state"] == CA.IDENTIFIED for r in rows),
            "n_confounded": sum(r["state"] == CA.CONFOUNDED for r in rows)}



def run_stage(agent: PhaseK3Agent, seed: int, stage: str, schemas: dict, ep_range: range | None = None,
              arm: str | None = None, frozen: bool = False) -> tuple[dict[str, Any], PhaseK3Agent]:
    eps = ep_range if ep_range is not None else range(STAGE_EPISODES[stage])
    keys = ("solved", "steps", "failed", "return", "probes", "surprises", "align_done_step", "fallback_steps",
            "explore_plans", "plans", "identified_after_probes", "interactions", "slice_visited", "trial_mode")
    out: dict[str, Any] = {"stage": stage, **{f"ep_{k}": [] for k in keys}, "ep_charged": [], "ep_par2": [],
                           "ep_optimal": [], "ep_budget": [], "first_role": [], "ep_extra": []}
    n_lat = len(agent.step_latencies_ms)
    lat: list[float] = []
    st0 = agent.stats.copy()
    core0 = agent.core.inference_calls
    ovr0 = int(agent.ovr.count[0])
    w0, c0 = time.perf_counter(), time.process_time()
    for ep in eps:
        if arm in FRESH_PER_DOMAIN and stage in ("N2", "R2a") and ep > eps[0] and (
                (stage == "N2" and ep % WD.N2_EPS_PER_DOMAIN == 0) or (stage == "R2a" and ep % WD.R2A_EPS_PER_DOMAIN == 0)):
            lat += agent.step_latencies_ms[n_lat:]
            agent = make_agent(arm, seed)
            agent.set_frozen(frozen)
            n_lat = 0
        w = episode_world(seed, stage, ep, schemas)
        r = run_episode(agent, w, stage, ep, schemas)
        for k in keys:
            out[f"ep_{k}"].append(r[k])
        if r["first_role"] is not None:
            out["first_role"].append(r["first_role"])
        out["ep_extra"].append({k: r[k] for k in ("harvested", "pickups", "lever_failed", "lever_pulls") if k in r})
        out["ep_charged"].append(int(w.steps) if r["solved"] else int(w.max_steps))
        out["ep_par2"].append(int(w.steps) if r["solved"] else 2 * int(w.max_steps))
        out["ep_optimal"].append(int(w.optimal))
        out["ep_budget"].append(int(w.max_steps))
        if stage == "R3c" and ep == WD.R3C_SOURCE - 1:
            out["source_setters"] = _setter_report(agent, w)
    lat += agent.step_latencies_ms[n_lat:]
    sol = np.asarray(out["ep_solved"], dtype=np.float64)
    n = sol.size
    idx = np.arange(n) + (eps[0] if n else 0)
    if stage == "N2":
        first = (idx % WD.N2_EPS_PER_DOMAIN) == 0
        out["first_episode_solve_rate"] = round(float(sol[first].mean()), 6) if first.any() else None
        out["later_episode_solve_rate"] = round(float(sol[~first].mean()), 6) if (~first).any() else None
        out["late_solve_rate"] = out["later_episode_solve_rate"]
    elif stage == "R2a":
        k = idx % WD.R2A_EPS_PER_DOMAIN
        out["early_solve_rate"] = round(float(sol[k < 2].mean()), 6) if (k < 2).any() else None
        out["late_solve_rate"] = round(float(sol[k == 2].mean()), 6) if (k == 2).any() else None
        out["early_mean_par2_steps"] = round(float(np.mean(np.asarray(out["ep_par2"])[k < 2])), 4) if (k < 2).any() else None
    elif stage == "R2b":
        out["first_exposure_solve"] = round(float(sol[np.isin(idx, (0, 1, 6, 7))].mean()), 6) if n else None
        rep = np.isin(idx, (2, 3, 4, 5, 8, 9, 10, 11))
        out["repeat_exposure_solve"] = round(float(sol[rep].mean()), 6) if rep.any() else None
        out["late_solve_rate"] = round(float(sol[n // 2:].mean()), 6) if n else None
    elif stage == "R3c":
        src, tr = idx < WD.R3C_SOURCE, idx >= WD.R3C_SOURCE
        out["source_solve_rate"] = round(float(sol[src].mean()), 6) if src.any() else None
        out["transfer_solve_rate"] = round(float(sol[tr].mean()), 6) if tr.any() else None
        out["transfer_lever_failures"] = int(sum(e.get("lever_failed", 0) for e, i in zip(out["ep_extra"], idx) if i >= WD.R3C_SOURCE))
        out["transfer_lever_pulls"] = int(sum(e.get("lever_pulls", 0) for e, i in zip(out["ep_extra"], idx) if i >= WD.R3C_SOURCE))
        out["late_solve_rate"] = out["transfer_solve_rate"]
        out["final_setters"] = _setter_report(agent)
    else:
        out["late_solve_rate"] = round(float(sol[n // 2:].mean()), 6) if n else None
    out["overall_solve_rate"] = round(float(sol.mean()), 6) if n else None
    out["early5_solve_rate"] = round(float(sol[:5].mean()), 6) if n else None
    out["early5_mean_par2_steps"] = round(float(np.mean(out["ep_par2"][:5])), 4) if n else None
    out["early6_mean_par2_steps"] = round(float(np.mean(out["ep_par2"][:6])), 4) if n else None
    out["mean_charged_steps"] = round(float(np.mean(out["ep_charged"])), 4) if n else None
    out["mean_par2_steps"] = round(float(np.mean(out["ep_par2"])), 4) if n else None
    if stage == "S1":
        odd = [s for i, s in zip(idx.tolist(), out["ep_solved"]) if i % 2 == 1 and i >= n // 2]
        out["two_crate_late_solve_rate"] = round(float(np.mean(odd)), 6) if odd else None
    if out["first_role"]:
        out["first_role_accuracy"] = round(sum(x["correct"] for x in out["first_role"]) / max(sum(x["n"] for x in out["first_role"]), 1), 6)
    d = agent.stats - st0 if agent.stats.shape == st0.shape else agent.stats
    out["counters"] = {"inference_calls": int(d[API.ST_INFER]) + int(agent.core.inference_calls - core0 if agent.core.inference_calls >= core0 else agent.core.inference_calls),
                       "probes": int(d[API.ST_PROBES]), "surprises": int(d[API.ST_SURPRISE]),
                       "plans": int(d[API.ST_PLANS]), "astar_expansions": int(d[API.ST_EXPANSIONS]),
                       "sweep_pops": int(d[API.ST_SWEEP_POPS]), "explore_plans": int(d[API.ST_EXPLORE]),
                       "lrta_steps": int(d[API.ST_LRTA]), "random_steps": int(d[API.ST_RANDOM]),
                       "optimizer_steps": int(d[API.ST_OPT]), "canon_writes": int(d[API.ST_CANON_W]),
                       "override_writes": int(d[API.ST_OVR_W]), "value_overrides": int(d[API.ST_VALUE_OVR]),
                       "destructive_writes": int(d[API.ST_DESTRUCT]), "context_builds": int(d[API.ST_CTX]),
                       "dp_plans": int(d[API.ST_DP]), "interaction_attempts": int(d[API.ST_IX_ATT]),
                       "interaction_rows": int(d[API.ST_IX_ROWS]), "coupled_overrides": int(d[API.ST_COUPLED]),
                       "trials_scheduled": int(d[API.ST_TRIALS]), "prompt_writes": int(d[API.ST_PROMPT_W]),
                       "persistent_writes": int(d[API.ST_PERSIST_W]), "slice_visits": int(d[API.ST_SLICE_VISITS]),
                       "ungrounded_value_guard_hits": int(d[API.ST_VALUE_OVR_UNGROUNDED]),
                       "persistent_override_rows_added": int(agent.ovr.count[0]) - ovr0}
    out["max_sweeps_per_step"] = int(agent.stats[API.ST_MAX_SWEEPS_STEP])
    out["max_expansions_per_plan"] = int(agent.stats[API.ST_MAX_EXP])
    out["max_slice_visits"] = int(agent.stats[API.ST_SLICE_MAX])
    out["_latencies_ms"] = lat
    out["_wall_s"] = round(time.perf_counter() - w0, 4)
    out["_cpu_s"] = round(time.process_time() - c0, 4)
    return out, agent


def r2b_frozen_clone(post_r1c: PhaseK3Agent, seed: int, schemas: dict) -> dict[str, Any]:
    """Strict zero-shot R2b: a frozen clone of the post-R1c agent, reset to that exact state before each episode."""
    sol = []
    for ep in range(STAGE_EPISODES["R2b"]):
        clone = copy.deepcopy(post_r1c)
        clone.set_frozen(True)
        w = episode_world(seed, "R2b", ep, schemas)
        sol.append(run_episode(clone, w)["solved"])
    s = np.asarray(sol, dtype=np.float64)
    return {"ep_solved": [int(x) for x in sol], "solve_rate": round(float(s.mean()), 6),
            "atomic_solve": round(float(s[:6].mean()), 6), "role_reversed_solve": round(float(s[6:].mean()), 6),
            "role_reversed_solved": int(s[6:].sum())}


def _roundtrip_audit(agent: PhaseK3Agent, arm: str, seed: int) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = agent.persistent_state_sha256()
    clone = make_agent(arm, seed + 999)
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    return {"persistent_bytes": len(blob), "budget_bytes": API.PERSISTENT_BUDGET_BYTES,
            "within_budget": bool(len(blob) < API.PERSISTENT_BUDGET_BYTES), "roundtrip_sha_exact": bool(sha1 == sha2),
            "sha256": sha1}


def _byte_breakdown(agent: PhaseK3Agent) -> dict[str, int]:
    core = agent.core
    par = sum(int(x.nbytes) for x in core.params())
    opt = sum(int(x.nbytes) for x in (getattr(core, "m", []) + getattr(core, "v", []) + getattr(core, "F_tot", [])
                                       + getattr(core, "anchor", []) + getattr(core, "F_acc", [])))
    rep = sum(int(getattr(core, n).nbytes) for n in ("rb_pairs", "rb_g", "rb_y", "rb_n") if hasattr(core, n))
    prep = sum(int(getattr(core, n).nbytes) for n in ("pr_tok", "pr_w", "pr_rho", "pr_pairs", "pr_adj", "pr_meta", "pr_n",
                                                     "v1_c", "v1_p", "v1_y", "v1_n") if hasattr(core, n))
    tab = sum(int(getattr(core, n).nbytes) for n in ("tk_key", "tk_b", "tk_slot", "tk_n", "tv_key", "tv_cnt", "tv_n") if hasattr(core, n))
    ovr = sum(int(x.nbytes) for x in agent.ovr.arrays())
    cz = sum(int(x.nbytes) for x in agent.cz.arrays())
    ps = sum(int(x.nbytes) for x in agent.ps.arrays())
    rew, trj, kin_rest = agent.kin.byte_groups()
    total = len(agent.export_persistent_state())
    return {"neural_parameters": par, "optimizer_and_anchor_state": opt, "replay": rep, "prompt_and_v1_replay": prep,
            "tabular_contact_v1_memory": tab, "overrides": ovr, "causal_contexts_and_setters": cz,
            "prompt_statistics_and_llr": ps, "reward_regression": rew, "lstd_trajectories": trj,
            "kinematic_tables_and_bank": kin_rest, "total_pi06": total}


def _composition(agent: PhaseK3Agent, seed: int, T_ref: dict[int, np.ndarray]) -> dict[str, Any]:
    """k-step unsnapped Role C rollouts on the live parameters, scored against the canonical tables as first written;
    interior vs clamped-endpoint targets on total-order entries."""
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
        res = {"targets_overwritten": int((agent.core.rc_T[e] != T).sum()), "linear": int(kin.c_lin[e]),
               "d": int(kin.c_meta[e, 2]), "n_actions": int(kin.c_meta[e, 0]), "n_states": ns}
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


def _entry_of_stage(agent: PhaseK3Agent, stage_scope_raw: np.ndarray) -> int:
    s = agent.kin.find_scope(np.sort(stage_scope_raw))
    if s < 0:
        return -1
    c = int(agent.kin.s_canon[s])
    return c if c >= 0 and int(agent.kin.c_meta[c, 3]) == s else -1


def _learned_state_hashes(agent: PhaseK3Agent) -> dict[str, str]:
    """Hash learned PI06 buffers after removing the explicitly reserved scratch scope."""
    kin, causal = copy.deepcopy(agent.kin), copy.deepcopy(agent.cz)
    kin.reset_scope(EPH)
    kin.version[EPH] = 0
    causal.reset_scope(EPH)
    return {
        "kinematics": sha256(pack(kin.arrays())),
        "core": sha256(pack(agent.core.arrays())),
        "overrides": sha256(pack(agent.ovr.arrays())),
        "causal": sha256(pack(causal.arrays())),
        "prompt": sha256(pack(agent.ps.arrays())),
    }


def run_arm(arm: str, seed: int) -> dict[str, Any]:
    schemas = stage_schemas(seed)
    agent = make_agent(arm, seed)
    res: dict[str, Any] = {"arm": arm, "stages": {}, "audits": {}}
    lat: dict[str, list[float]] = {}
    costs: dict[str, dict[str, float]] = {}
    t_ref: dict[int, np.ndarray] = {}
    zt = arm == "zero_train_transfer_probe"
    post_r1c = None
    for stage, fresh, frozen in ARM_PLAN[arm]:
        if fresh:
            agent = make_agent(arm, seed)
        agent.cfg.use_align = 0 if stage in NO_ALIGN_IN.get(arm, ()) else ARM_CONFIG[arm].get("use_align", 1)
        if stage == "R2a" and arm in CLONE_ARMS | {"zero_train_transfer_probe"}:
            post_r1c = copy.deepcopy(agent)
        if stage == "R2b" and arm in CLONE_ARMS and post_r1c is not None:
            w0, c0 = time.perf_counter(), time.process_time()
            res["r2b_frozen_zero_shot"] = r2b_frozen_clone(post_r1c, seed, schemas)
            costs["R2b_clone"] = {"wall_s": round(time.perf_counter() - w0, 4), "cpu_s": round(time.process_time() - c0, 4)}
        if stage == "R4_S1" and arm in DIAG_ARMS:
            res["composition_post_r3c"] = _composition(agent, seed, t_ref)
            res["entries"] = {"S1": _entry_of_stage(agent, schemas["S1"].act_ids),
                              "N1a": _entry_of_stage(agent, schemas["N1a"].act_ids),
                              "R1a": _entry_of_stage(agent, schemas["R1"].act_ids),
                              "R1c": _entry_of_stage(agent, schemas["R1c"].act_ids)}
        if zt and stage in ZT_FROZEN:
            # stream-aligned zero-training checkpoints: N2 from the exact post-N1a state, R2a + R2b from the exact
            # post-R1c state (shared with k3_relmatrix_full); the unfrozen stream continues from the same state
            if stage in ("N2", "R2a"):
                probe = copy.deepcopy(agent if stage == "N2" else post_r1c)
                probe.set_frozen(True)
            w0, c0 = time.perf_counter(), time.process_time()
            before = _learned_state_hashes(probe)
            r, probe = run_stage(probe, seed, stage, schemas, arm=arm, frozen=True)
            after = _learned_state_hashes(probe)
            lat[stage] = r.pop("_latencies_ms")
            costs[stage] = {"wall_s": r.pop("_wall_s"), "cpu_s": r.pop("_cpu_s")}
            costs[stage + "_state_audit"] = {
                "wall_s": round(time.perf_counter() - w0 - costs[stage]["wall_s"], 4),
                "cpu_s": round(time.process_time() - c0 - costs[stage]["cpu_s"], 4),
            }
            r["weights_frozen"] = True
            r["fresh_agent"] = False
            res["stages"][stage] = r
            res.setdefault("zero_train_state_sha", {})[stage] = {
                "before": before, "after": after, "changed": [key for key in before if before[key] != after[key]]
            }
            if stage == "N2":
                agent.set_frozen(False)
                continuation, _ = run_stage(agent, seed, "N2", schemas, arm=arm, frozen=False)
                costs["N2_live_continuation"] = {"wall_s": continuation["_wall_s"], "cpu_s": continuation["_cpu_s"]}
            continue
        agent.set_frozen(frozen)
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
                             "canon_interaction_rows": int(agent.cz.ci_n[0]),
                             "override_entries": int(agent.ovr.count[0]), "override_dropped": int(agent.ovr.dropped[0]),
                             "effect_slots": kin.sl[: int(kin.sl_n[0])].tolist(),
                             "contexts": int(agent.cz.cx_n[0]), "setters": _setter_report(agent),
                             "max_sweeps_per_step": int(agent.stats[API.ST_MAX_SWEEPS_STEP]),
                             "max_slice_visits": int(agent.stats[API.ST_SLICE_MAX])}
    res["persistent_bytes_breakdown"] = _byte_breakdown(agent)
    if arm in FRONTIER_ARMS:
        res["param_count"] = int(RC.param_count(agent.cfg.backend))
    res["_latencies_ms"] = lat
    res["_stage_costs"] = costs
    return res


def midstream_equivalence(seed: int) -> dict[str, Any]:
    """PI06 gate: save at the R3a episode-6 boundary; continue R3a 6-11 + R3b uninterrupted vs from a reload."""
    schemas = stage_schemas(seed)
    arm = "k3_relmatrix_full"
    a = make_agent(arm, seed)
    for st in MAIN[:8]:
        run_stage(a, seed, st, schemas)
    run_stage(a, seed, "R3a", schemas, range(0, 6))
    blob = a.export_persistent_state()
    b = make_agent(arm, seed + 999)
    b.import_persistent_state(blob)
    ra = [run_stage(a, seed, "R3a", schemas, range(6, 12))[0], run_stage(a, seed, "R3b", schemas)[0]]
    rb = [run_stage(b, seed, "R3a", schemas, range(6, 12))[0], run_stage(b, seed, "R3b", schemas)[0]]
    pa = a.core.params() + [a.kin.c_T, a.kin.c_w, a.ovr.n, a.ovr.vf, a.kin.rk_F, a.cz.cx_rows, a.cz.st_cnt]
    pb = b.core.params() + [b.kin.c_T, b.kin.c_w, b.ovr.n, b.ovr.vf, b.kin.rk_F, b.cz.cx_rows, b.cz.st_cnt]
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
G2_SEQ_NAMES = {"prompt", "toks", "tokens"}  # token-sequence variables (statistics tables are indexed by slot)
G2_THRESHOLD_NAMES = {"BF_ID"}  # spec decision thresholds that coincide with a reward constant (ln BF >= 2.50)


def verify_language_independence() -> dict[str, Any]:
    """The Phase J static audit (frozen, imported read-only) applied to `src/phase_k3_core/`."""
    import experiments.phase_j_contract as pj

    return pj.verify_language_independence(CORE_DIR)


def _seq_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def static_dimension_audit() -> dict[str, Any]:
    """G2 static part: no symmetry tables, `% 4` / `% 10`, `== 8` / `== 10`, grid flattening, reward constants, or
    hard-coded position slices of token sequences (`prompt[2:4]`)."""
    viol: list[dict[str, Any]] = []
    for fp in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        allowed = {id(n.value) for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id in G2_THRESHOLD_NAMES}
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
            if (isinstance(node, ast.Constant) and isinstance(node.value, float) and node.value in G2_REWARD_CONSTS
                    and id(node) not in allowed):
                viol.append({"file": fp.name, "line": line, "rule": f"reward_constant:{node.value}"})
            if isinstance(node, ast.Subscript) and _seq_name(node.value) in G2_SEQ_NAMES:
                sl = node.slice
                parts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
                for part in parts:
                    if isinstance(part, ast.Slice) and any(isinstance(b, ast.Constant) and isinstance(b.value, int) and b.value > 0
                                                         for b in (part.lower, part.upper)):
                        viol.append({"file": fp.name, "line": line, "rule": "token_position_slice"})
                    if isinstance(part, ast.Constant) and isinstance(part.value, int) and part.value > 0:
                        viol.append({"file": fp.name, "line": line, "rule": "token_position_index"})
    return {"passed": not viol, "violations": viol}


def _teach(agent: PhaseK3Agent, make_world, n_eps: int, until_canon: int = 1) -> list[int]:
    out = []
    for i in range(n_eps):
        out.append(run_episode(agent, make_world(i))["solved"])
        if int(agent.kin.c_n[0]) >= until_canon:
            break
    return out


def _focal_hash(world) -> int:
    return int(perceive(*IO.encode(world.observe())).focal_hash)


def _soundness(agent: PhaseK3Agent, act_ids: np.ndarray, truth) -> dict[str, Any]:
    """Every prediction the aligned scope marks known (visited raw states x raw actions) equals ground truth."""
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
        if c in (K2W.TL, K2W.TR):
            o2 = (o + (-1 if c == K2W.TL else 1)) % 4
        elif c in (K2W.FWD, K2W.BWD):
            dv = K2W.DIRS[o] * (1 if c == K2W.FWD else -1)
        inv = {v: k for k, v in hashes.items()}
        return inv[o2], sc.frame @ dv
    return truth


def _ordered_ladder_schema(seed: int, tag: int, M: int, n_dist: int, inc_first: bool):
    sc = K2W.make_ladder_schema(np.random.default_rng([seed, 811, tag]), M, n_dist)
    a, b = int(sc.act_ids[K2W.L_INC]), int(sc.act_ids[K2W.L_DEC])
    if (a < b) != inc_first:
        sc.act_ids[K2W.L_INC], sc.act_ids[K2W.L_DEC] = b, a
    return sc


def gate_gauge_and_generality(seed: int = GATE_SEED) -> dict[str, Any]:
    """G2 mechanical test_01. (a) K.2 seed-785 gauge regression: three N1a teachings (M_1 = 10) -- increment id
    below decrement id, the opposite order, and a payout peaking at rank 0 -- each followed by Episode-1 GK_MAX_VAL
    on held-out M_2 in {7, 13, 16} (fresh opaque ids each), all solved with 0 value overrides at ungrounded ranks.
    (b) K.2 generality: d_c = 2 oriented plane, d_c = 1 signed line, d_c = 0 cyclic graph, 7-state Y-poset."""
    out: dict[str, Any] = {}
    variants = (("inc_id_first", True, False), ("dec_id_first", False, False), ("payout_peaks_at_rank0", True, True))
    gauge = {}
    for vi, (name, inc_first, dec) in enumerate(variants):
        ag = make_agent("k3_relmatrix_full", seed)
        sc = _ordered_ladder_schema(seed, 10 + vi, 10, 0, inc_first)
        for ep in range(STAGE_EPISODES["N1a"]):
            rng = np.random.default_rng([seed, 812, vi, ep])
            run_episode(ag, WD.Ladder(sc, rng, start=int(rng.integers(0, 4)), goal_kind=WD.GK_MAX_VAL, target=-1,
                                      budget=20, decreasing=dec))
        c = int(ag.kin.c_n[0]) - 1
        steps = ag.kin.c_step[c, : int(ag.kin.c_meta[c, 0])].tolist() if c >= 0 else []
        vo0 = int(ag.stats[API.ST_VALUE_OVR])
        trials = []
        for ti, M2 in enumerate((7, 13, 16)):
            lsc = _ordered_ladder_schema(seed, 100 + 10 * vi + ti, M2, 2, inc_first if ti % 2 == 0 else not inc_first)
            rng = np.random.default_rng([seed, 813, vi, ti])
            w = WD.Ladder(lsc, rng, start=int(rng.integers(1, M2 - 2)), goal_kind=WD.GK_MAX_VAL, target=-1,
                          budget=lsc.n_act + M2 + 6, decreasing=dec)
            r = run_episode(ag, w)
            trials.append({"M2": M2, "solved": r["solved"], "harvested": int(w.harvested), "best_tier": int(w.best_tier),
                           "steps": r["steps"]})
        vo = int(ag.stats[API.ST_VALUE_OVR]) - vo0
        gauge[name] = {"canon_linear": int(ag.kin.c_lin[c]) if c >= 0 else None, "rank_steps": steps, "trials": trials,
                       "value_overrides_written": vo, "ungrounded_guard_hits": int(ag.stats[API.ST_VALUE_OVR_UNGROUNDED]),
                       "passed": bool(c >= 0 and int(ag.kin.c_lin[c]) == 1 and all(t["solved"] for t in trials) and vo == 0
                                      and max(steps) == 2)}
    out["a_gauge_regression"] = {**gauge, "passed": all(v["passed"] for v in gauge.values())}
    sch = K2W.stage_schemas(seed)
    # (b1) oriented plane, M = 4, A_1 = 6 -> A_2 = 8 (2 distractors), random O(2) frame
    ag = make_agent("k3_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 501, i]), sch["S1"], False, 4.0)), 8)
    res = []
    for trial in range(3):
        s2 = K2W.make_schema(np.random.default_rng([seed, 502, trial]), n_act=8, opaque_frame=True, distractors=True)
        w = WD.Spatial(K2W.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0))
        truth = _plane_truth(K2W.gen_s2(np.random.default_rng([seed, 503, trial]), s2, 4.0))
        r = run_episode(ag, w)
        res.append({"solved": r["solved"], "probes": r["probes"], "steps": r["steps"], **_soundness(ag, s2.act_ids, truth)})
    out["b1_plane_d2"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                          "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 4
                                                        and all(t["solved"] and t["probes"] <= 8 + 2 + 2 and t["sound"] for t in res))}
    # (b2) signed axis, M = 1, A_1 = 3 -> A_2 = 5, sign flips
    ag = make_agent("k3_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.Spatial(K2W.LineWorld(seed * 10, 3, 1, 0, 12, 3 + (i % 3), 9)), 6)
    res = []
    for trial, (sign, off) in enumerate(((-1, 17), (1, -5), (-1, 40))):
        lw = K2W.LineWorld(seed * 100 + trial, 5, sign, off, 14, 10 - trial, 3 + trial)

        def tr(h, raw, w=lw):
            c = w.canon_of_raw(raw)
            return h, np.array([w.sign * (1 if c == 0 else -1 if c == 1 else 0)])
        r = run_episode(ag, WD.Spatial(lw))
        res.append({"solved": r["solved"], "probes": r["probes"], "steps": r["steps"], "sign": sign, **_soundness(ag, lw.act_ids, tr)})
    out["b2_axis_d1"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                         "trials": res, "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 2]) == 1
                                                       and all(t["solved"] and t["probes"] <= 5 + 1 + 2 and t["sound"] for t in res))}
    # (b3) directed cyclic graph, M = 6, A_1 = 4 -> A_2 = 5
    ag = make_agent("k3_relmatrix_full", seed)
    Tcyc = K2W.cycle_table(6)
    taught = _teach(ag, lambda i: WD.Spatial(K2W.TableWorld(seed * 10, Tcyc, 4, i % 6, (i + 3) % 6)), 24)
    res = []
    for trial in range(3):
        tw = K2W.TableWorld(seed * 1000 + trial, Tcyc, 5, trial, (trial + 4) % 6)
        hashes = {nd: _focal_hash(K2W.TableWorld(seed * 1000 + trial, Tcyc, 5, nd, 0)) for nd in range(6)}
        inv = {v: k for k, v in hashes.items()}

        def tr(h, raw, w=tw, inv=inv, hashes=hashes):
            c = w.canon_of_raw(raw)
            nd = inv[h]
            return hashes[int(w.T[c, nd]) if c < w.T.shape[0] else nd], np.zeros(0)
        r = run_episode(ag, WD.Spatial(tw))
        res.append({"solved": r["solved"], "probes": r["probes"], "steps": r["steps"], **_soundness(ag, tw.act_ids, tr)})
    out["b3_cycle_d0"] = {"canon_meta": ag.kin.c_meta[0].tolist() if int(ag.kin.c_n[0]) else None, "taught_episodes": taught,
                          "linear": int(ag.kin.c_lin[0]) if int(ag.kin.c_n[0]) else None, "trials": res,
                          "passed": bool(int(ag.kin.c_n[0]) == 1 and int(ag.kin.c_meta[0, 1]) == 6 and int(ag.kin.c_lin[0]) == 0
                                         and all(t["solved"] and t["probes"] <= 5 + 0 + 2 and t["aligned"] and t["wrong"] == 0
                                                 for t in res))}
    # (b4) branching poset: 7-state Y must be a partial order (c_is_linear_order == 0), never ranked
    ag = make_agent("k3_relmatrix_full", seed)
    taught = _teach(ag, lambda i: WD.Spatial(K2W.TableWorld(seed * 7, K2W.y_table(), 2, i % 7, (i + 3) % 7, budget=40)), 30)
    kin = ag.kin
    ok_e = int(kin.c_n[0]) == 1
    yres = {"taught_episodes": len(taught), "written": ok_e}
    if ok_e:
        na = int(kin.c_meta[0, 0])
        yres.update({"linear": int(kin.c_lin[0]), "n_fix": kin.c_nfix[0, :na].tolist(), "n_im": kin.c_nim[0, :na].tolist(),
                     "poset_pairs": int(kin.c_plt[0].sum())})
        lt = kin.c_plt[0, :7, :7].astype(bool)
        ok_e = bool(kin.c_lin[0] == 0 and np.all(kin.c_rank[0] < 0) and yres["poset_pairs"] > 0 and not np.any(lt & lt.T))
    out["b4_branching_poset"] = {**yres, "passed": bool(ok_e)}
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def gate_shared_basis(seed: int = GATE_SEED) -> dict[str, Any]:
    """G3: exactly one trainable [H, D, D] basis; Role A (contact + V1 pair scoring), prompt target / anchor scoring
    and multi-entry Role C all read the live self.B; MLP parameter parity within 5%."""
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
    slots = np.array([3, 5, 9, 11, 7, 2])
    w = np.abs(rng.standard_normal((3, 6)))
    adj = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)

    def probe() -> tuple:
        return (core._role_a(pu, pv, g, None)[0].copy(), core.v1_prob(pu, pv).copy(),
                core.prompt_scores(slots, w, 0.8, pv, adj).copy(),
                core._roleC_step(core.E_c[0, :4], np.array([0, 1, 0, 1]), 0)[0].copy(),
                core._roleC_step(core.E_c[1, :4], np.array([0, 1, 0, 1]), 1)[0].copy())
    base = probe()
    others = [x for x in core.arrays() if x.shape == core.B.shape and x is not core.B]
    saved = [x.copy() for x in others]
    for x in others:
        x += 1.0
    after_copies = probe()
    for x, y in zip(others, saved):
        x[...] = y
    copies_inert = all(np.array_equal(a, b) for a, b in zip(base, after_copies))
    core.B += 0.05
    moved = probe()
    core.B -= 0.05
    read = {name: bool(np.abs(a - b).max() > 1e-9) for name, a, b in
            zip(("role_a_contact", "role_a_v1", "prompt", "role_c_entry0", "role_c_entry1"), base, moved)}
    n0, n1 = RC.param_count(0), RC.param_count(1)
    parity = abs(n1 - n0) / n0
    return {"single_basis": one, "copies_inert": copies_inert, "roles_read_live_B": read,
            "param_count_relmatrix": n0, "param_count_mlp": n1, "param_count_symbolic": RC.param_count(2),
            "relative_param_gap": round(parity, 6),
            "passed": bool(one and copies_inert and all(read.values()) and parity <= 0.05)}


def _obj_pairs(sc, pairs: list) -> np.ndarray:
    """Attribute pair codes of (colour, shape) objects as the perimeter would encode them."""
    from src.phase_k3_core.state import pair_code
    out = np.zeros((len(pairs), 16), dtype=np.int64)
    for i, (c, s) in enumerate(pairs):
        out[i, 0] = pair_code(sc.k_color, int(sc.colors[c]))
        out[i, 1] = pair_code(sc.k_shape, int(sc.shapes[s]))
    return out


def _adjacency(cells: list) -> np.ndarray:
    n = len(cells)
    adj = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for j in range(n):
            if abs(cells[i][0] - cells[j][0]) + abs(cells[i][1] - cells[j][1]) == 1:
                adj[i, j] = 1
    return adj


def _teach_prompt(agent: PhaseK3Agent, toks: np.ndarray, pairs: np.ndarray, adj: np.ndarray, target: int) -> None:
    """One rewarded terminal interaction with the referent, through the agent's own prompt-learning path."""
    agent.ps.update(toks, pairs, adj, target, 1)
    if agent.cfg.backend != 2:
        slots, w, rho = agent.ps.spans(toks)
        agent.core.add_prompt(slots, w, rho, pairs, adj, target, 1, agent.rng)
        m = int(min(agent.core.pr_n[0], agent.core.pr_tok.shape[0]))
        for j in range(m):
            tk = agent.core.pr_tok[j]
            tok = agent.ps.tok_key[np.clip(tk[tk >= 0], 0, agent.ps.tok_key.size - 1)]
            _, wj, rj = agent.ps.spans(tok)
            agent.core.refresh_prompt_weights(j, wj, rj)
        z = np.zeros((0, 16), dtype=np.int64)
        agent.core.train(0, z, z, np.zeros((0, 2)), np.zeros(0, dtype=np.int64), agent.rng, use_prompt=True)


def _prompt_choice(agent: PhaseK3Agent, toks: np.ndarray, pairs: np.ndarray, adj: np.ndarray) -> tuple[int, bool]:
    """(argmax candidate, strict) of the frozen grounder."""
    if agent.cfg.backend == 2:
        sc = agent.ps.tab_scores(toks, pairs, adj)
    else:
        slots, w, rho = agent.ps.spans(toks)
        sc = agent.core.prompt_scores(slots, w, rho, pairs, adj)
    i = int(np.argmax(sc))
    return i, bool(np.sum(sc >= sc[i] - 1e-9) == 1)


def gate_prompt(seed: int = GATE_SEED) -> dict[str, Any]:
    """G4 test_02a: teach 3 x 3 (colour, shape) prompts with 2 held-out pairs (incl. 'blue gem' = H1), one relational
    token and 3 omnipresent function tokens; then, frozen: function-token weights < 0.15 x content weights; 100%
    zero-shot selection of both held-out pairs amid 3 single-attribute-matching distractors; and the mutual-neighbour
    role reversal on one 4-object scene (e1 blue gem adj e2 red box, e3 / e4 isolated copies) -- [fn1 blue gem adj red
    box] selects e1 and [fn1 red box adj blue gem] selects e2, strictly, for backends 0 and 2."""
    sc = WD.make_gschema(np.random.default_rng([seed, 821]), n_dist=0, opaque_frame=False)
    out: dict[str, Any] = {}
    blue, gem = WD.H1
    red_box = (0, 0)
    for arm, backend in (("k3_relmatrix_full", 0), ("symbolic_tabular_planner_baseline", 2)):
        ag = make_agent(arm, seed)
        rng = np.random.default_rng([seed, 822])
        for i in range(28):
            tgt = WD.TAUGHT[i % len(WD.TAUGHT)]
            others = [p for p in WD.TAUGHT if p != tgt]
            pick = rng.choice(len(others), size=3, replace=False)
            objs = [tgt] + [others[int(j)] for j in pick]
            cells = [tuple(int(v) for v in c) for c in rng.choice(25, size=4, replace=False)[:, None] // [5, 1] % 5 + 1]
            _teach_prompt(ag, WD.atomic_prompt(sc, tgt), _obj_pairs(sc, objs), _adjacency(cells), 0)
        for i in range(16):
            a, b = (WD.TAUGHT[int(j)] for j in rng.choice(len(WD.TAUGHT), size=2, replace=False))
            cells = WD.mutual_neighbor_layout(np.random.default_rng([seed, 823, i]), 7)
            rev = i % 2 == 1
            toks = WD.relational_prompt(sc, b, a) if rev else WD.relational_prompt(sc, a, b)
            _teach_prompt(ag, toks, _obj_pairs(sc, [a, b, a, b]), _adjacency(cells), 1 if rev else 0)
        ag.set_frozen(True)
        fn_sl = ag.ps.tok_slots(sc.fn_toks, create=False)
        ct_sl = ag.ps.tok_slots(np.concatenate([sc.color_toks, sc.shape_toks]), create=False)
        g_fn = float(ag.ps.g_of(fn_sl).max())
        g_ct = float(ag.ps.g_of(ct_sl).mean())
        held = []
        for h in (WD.H1, WD.H2):
            for t in range(5):
                same_c = [p for p in WD.TAUGHT if p[0] == h[0] and p[1] != h[1]]
                same_s = [p for p in WD.TAUGHT if p[1] == h[1] and p[0] != h[0]]
                pool = same_c + same_s
                pk = np.random.default_rng([seed, 824, h[0], h[1], t]).choice(len(pool), size=3, replace=False)
                objs = [h] + [pool[int(j)] for j in pk]
                cells = [(1, 1), (3, 1), (1, 3), (3, 3)]
                i, strict = _prompt_choice(ag, WD.atomic_prompt(sc, h), _obj_pairs(sc, objs), _adjacency(cells))
                held.append(int(i == 0 and strict))
        cells = [(2, 2), (3, 2), (5, 5), (1, 5)]  # e1 adj e2; e3, e4 isolated
        pairs = _obj_pairs(sc, [(blue, gem), red_box, (blue, gem), red_box])
        adj = _adjacency(cells)
        i1, s1 = _prompt_choice(ag, WD.relational_prompt(sc, (blue, gem), red_box), pairs, adj)
        i2, s2 = _prompt_choice(ag, WD.relational_prompt(sc, red_box, (blue, gem)), pairs, adj)
        rr = {"forward_choice": i1, "forward_strict": s1, "reversed_choice": i2, "reversed_strict": s2,
              "passed": bool(i1 == 0 and s1 and i2 == 1 and s2)}
        res = {"g_function_max": round(g_fn, 6), "g_content_mean": round(g_ct, 6), "function_ratio": round(g_fn / max(g_ct, 1e-9), 6),
               "heldout_zero_shot": held, "heldout_rate": round(float(np.mean(held)), 6), "role_reversal": rr,
               "dir_llr": ag.ps.dir_llr.round(4).tolist(), "W_dir": ag.core.W_dir.round(4).tolist() if backend == 0 else None}
        res["passed"] = bool(g_fn < 0.15 * g_ct and min(held) == 1 and rr["passed"])
        out[arm] = res
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def inject(agent: PhaseK3Agent, w, canon: int) -> None:
    """Feed one forced transition through the agent's normal select / observe path (the agent's choice is replaced
    by the canonical action `canon`)."""
    obs = w.observe()
    agent.select(obs)
    raw = int(w.sc.act_ids[canon])
    p = agent._memo[1]
    a = int(np.flatnonzero(p.raw_acts == raw)[0])
    s, nd, _, pp = agent.pre
    agent.pre = (s, nd, a, pp)
    w.step(canon)
    agent.observe(w.observe())


def _face_path(w, cell: tuple) -> list[int] | None:
    """Shortest TL / TR / FWD / BWD sequence (true dynamics, current map) ending next to `cell` and facing it."""
    from collections import deque
    s0 = (int(w.pos[0]), int(w.pos[1]), int(w.ori))
    prev = {s0: None}
    q = deque([s0])
    while q:
        s = q.popleft()
        x, y, o = s
        if (x + int(WD.DIRS[o][0]), y + int(WD.DIRS[o][1])) == tuple(cell):
            path = []
            while prev[s] is not None:
                s, a = prev[s]
                path.append(a)
            return path[::-1]
        for a in (WD.G_TL, WD.G_TR, WD.G_FWD, WD.G_BWD):
            if a in (WD.G_TL, WD.G_TR):
                ns = (x, y, (o + (-1 if a == WD.G_TL else 1)) % 4)
            else:
                t = np.array([x, y]) + WD.DIRS[o] * (1 if a == WD.G_FWD else -1)
                if w.blocked(t) or w.obj_at(t) >= 0 or (w.lay.goal is not None and tuple(t) == tuple(w.lay.goal)):
                    continue
                ns = (int(t[0]), int(t[1]), o)
            if ns not in prev:
                prev[ns] = (s, a)
                q.append(ns)
    return None


def _two_room(sc, rng: np.random.Generator, n: int = 9) -> WD.GridWorld:
    lay = WD._room(n)
    xw = n // 2
    lay.walls[1:n - 1, xw] = True
    yd = int(rng.integers(2, n - 2))
    lay.walls[yd, xw] = False
    lay.doors = [WD.Door((xw, yd), WD.LOCKED)]
    left = [(x, y) for (x, y) in WD._free(lay, set()) if x < xw and (x, y) != (xw - 1, yd)]
    cells = [left[i] for i in rng.choice(len(left), size=3, replace=False)]
    lay.items = [WD.Item("key", 0, cells[0]), WD.Item("ball", 1, cells[1])]
    right = [(x, y) for (x, y) in WD._free(lay, set()) if x > xw]
    lay.goal = right[int(rng.integers(len(right)))]
    w = WD.GridWorld(lay, sc, cells[2], int(rng.integers(4)), rng, 1)
    opt = WD.grid_optimal(w)
    w.optimal = opt
    w.max_steps = int(np.ceil(2.2 * opt)) + 6
    return w


def _her_trajectory(agent: PhaseK3Agent, w: WD.GridWorld, rng: np.random.Generator, fail_first: bool, T: int) -> int:
    """A scripted unsuccessful T-step trajectory: >= 16 pickup / drop / toggle events, wandering loops, one clean
    toggle(door) while carrying the key (and, if fail_first, failed toggles without the key first)."""
    door = tuple(w.doors[0].pos)
    events = 0

    def step(a: int) -> None:
        nonlocal events
        if w.steps >= T or w.done():
            raise RuntimeError("HER fixture ended before its scripted transition")
        inject(agent, w, a)
        events += int(a in (WD.G_PICK, WD.G_DROP, WD.G_TOG))

    def face(cell: tuple) -> None:
        path = _face_path(w, cell)
        if path is None:
            raise RuntimeError("HER fixture interaction target is unreachable")
        for a in path:
            step(a)

    agent.begin_episode()
    if fail_first:
        wc = next(c for c in ((0, y) for y in range(1, w.lay.h - 1)) if _face_path(w, c) is not None)
        face(wc)
        step(WD.G_FWD)
        face(door)
        step(WD.G_FWD)
        step(WD.G_TOG)
    face(w.items[0].pos)
    # The drop locus is the vacated pickup cell, so each pair changes possession.
    for _ in range(8):
        step(WD.G_PICK)
        step(WD.G_DROP)
    step(WD.G_PICK)
    step(WD.G_FWD)
    step(WD.G_BWD)
    face(door)
    step(WD.G_TOG)
    if w.doors[0].state != WD.OPEN:
        raise RuntimeError("HER fixture failed to open the door with the key")
    step(WD.G_FWD)
    step(WD.G_BWD)
    while w.steps < T:
        step(int(rng.choice([WD.G_TL, WD.G_TR, WD.G_NOOP])))
    agent.end_episode()
    return events


def gate_her(seed: int = GATE_SEED) -> dict[str, Any]:
    """G4 test_02b: after plane teaching, 5 distinct unsuccessful 64-step trajectories with >= 16 interleaved
    pickup / drop / toggle events, 5 clean toggle(door) successes while carrying the key and >= 2 failed toggles
    without it. Single-pass slicing visits <= T steps per trajectory; with slicing the V1 guard carry == key is
    induced and the next episode is solved, without slicing (use_her_slice = 0) it is not."""
    sch = K2W.stage_schemas(seed)
    sc = WD.make_gschema(np.random.default_rng([seed, 831]), n_dist=0, opaque_frame=False)
    out: dict[str, Any] = {}
    T = 64
    for arm in ("k3_relmatrix_full", "no_her_slice_ablation"):
        ag = make_agent(arm, seed)
        _teach(ag, lambda ep: WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 832, ep]), sch["S1"], ep % 2 == 1, 2.5)), 10)
        visits, events = [], []
        for t in range(5):
            w = _two_room(sc, np.random.default_rng([seed, 833, t]))
            w.max_steps = T
            events.append(_her_trajectory(ag, w, np.random.default_rng([seed, 834, t]), t < 3, T))
            visits.append(int(ag.stats[API.ST_SLICE_MAX]))
        s = ag.kin.find_scope(np.sort(sc.act_ids))
        door_h, key_h, guard = 0, 0, (-1, 0)
        w = _two_room(sc, np.random.default_rng([seed, 835]))
        p = perceive(*IO.encode(w.observe()))
        tog = int(np.flatnonzero(p.raw_acts == int(sc.act_ids[WD.G_TOG]))[0])
        n_doors = int(w.lay.walls.sum()) + len(w.items)
        door_h = int(p.ehash[int(np.flatnonzero(p.ids == int(w._ids[n_doors]))[0])])
        key_h = int(p.ehash[int(np.flatnonzero(p.ids == int(w._ids[int(w.lay.walls.sum())]))[0])])
        i = ag.cz.find(s, tog, door_h) if s >= 0 else -1
        if i >= 0:
            g = ag.cz.v1_guard(i)
            guard = (int(g[0]), int(g[1]))
            rows = ag.cz.rows(i)
            npos, nneg = int((rows[:, CA.RC_Y] > 0).sum()), int((rows[:, CA.RC_Y] == 0).sum())
        else:
            npos = nneg = 0
        r = run_episode(ag, w)
        out[arm] = {"events_per_trajectory": events, "max_slice_visits": max(visits), "T": T,
                    "toggle_rows_pos_neg": [npos, nneg], "guard": guard,
                    "guard_is_carry_key": bool(guard[0] == CA.G_CARRY_EQ and guard[1] == key_h),
                    "next_episode_solved": r["solved"], "next_episode_steps": r["steps"]}
    f, nh = out["k3_relmatrix_full"], out["no_her_slice_ablation"]
    out["passed"] = bool(f["max_slice_visits"] <= T and min(f["events_per_trajectory"]) >= 16 and f["guard_is_carry_key"]
                         and f["next_episode_solved"] == 1 and nh["next_episode_solved"] == 0
                         and f["toggle_rows_pos_neg"][0] >= 5 and f["toggle_rows_pos_neg"][1] >= 2)
    return out


def _bypass_world(sc, bypass_open: bool, rng: np.random.Generator) -> WD.GridWorld:
    lay = WD._room(9)
    lay.walls[1:8, 4] = True
    lay.walls[4, 4] = False
    lay.doors = [WD.Door((4, 4), WD.LOCKED)]
    if bypass_open:
        lay.walls[2, 4] = False
    lay.items = [WD.Item("key", 0, (1, 3))]
    lay.goal = (5, 3)
    w = WD.GridWorld(lay, sc, (3, 4), 1, rng, 1)
    w.optimal = WD.grid_optimal(w)
    w.max_steps = int(np.ceil(2.2 * max(w.optimal, 1))) + 6
    return w


def gate_bypass(seed: int = GATE_SEED, taught: PhaseK3Agent | None = None) -> dict[str, Any]:
    """G4 test_02c: with the sweep settled, h_rel(s0) <= 8 and the agent takes the 8-step open bypass (0 pickups);
    with the bypass walled (a mandatory cut), h_rel(s0) <= h*(s0) = 12 and the agent fetches the key, unlocks the door
    and reaches the goal in 12 steps."""
    sch = K2W.stage_schemas(seed)
    sc = WD.make_gschema(np.random.default_rng([seed, 831]), n_dist=0, opaque_frame=False)
    ag = taught
    if ag is None:
        ag = make_agent("k3_relmatrix_full", seed)
        _teach(ag, lambda ep: WD.Spatial(K2W.gen_s1(np.random.default_rng([seed, 832, ep]), sch["S1"], ep % 2 == 1, 2.5)), 10)
        for t in range(5):
            w = _two_room(sc, np.random.default_rng([seed, 833, t]))
            w.max_steps = 64
            _her_trajectory(ag, w, np.random.default_rng([seed, 834, t]), t < 3, 64)
    out: dict[str, Any] = {"layout": {"bypass_row": 2, "key": [1, 3], "start_ori": 1, "goal": [5, 3]}}
    for name, opened, h_star in (("open_bypass", True, 8), ("closed_bypass", False, 12)):
        w = _bypass_world(sc, opened, np.random.default_rng([seed, 841, int(opened)]))
        ag.begin_episode()
        obs = w.observe()
        ag.select(obs)
        ctx = ag.ctx
        for _ in range(64):
            if ag.sweep.done or not ag.sweep.active:
                break
            ag.sweep.step(ctx, PL.B_SWEEP)
        h0 = float(PL.h_rel(ctx, ag.sweep, ag.pre[1], False)[0])
        ag.end_episode()
        r = run_episode(ag, w)
        out[name] = {"h_rel_s0": round(h0, 4), "h_star": h_star, "optimal": int(w.optimal), "solved": r["solved"],
                     "steps": r["steps"], "pickups": int(w.pickups),
                     "passed": bool(w.optimal == h_star and h0 <= h_star + 1e-9 and r["solved"] and r["steps"] == h_star
                                    and (int(w.pickups) == 0 if opened else int(w.pickups) >= 1))}
    out["passed"] = bool(out["open_bypass"]["passed"] and out["closed_bypass"]["passed"])
    return out


def _bf_regime(trials_active: list[int], trials_control: list[int], finalize: bool) -> dict[str, Any]:
    cz = CA.Causal()
    tgt = cz.ensure(0, 1, 12345)
    j = cz.add_candidate(tgt, 0, 2, 67890, 6)
    path = []
    for ya, yc in zip(trials_active + [None] * 8, trials_control + [None] * 8):
        if ya is None and yc is None:
            break
        if ya is not None:
            cz.add_trial(j, True, ya, True)
        if yc is not None:
            cz.add_trial(j, False, yc, True)
        k1, n1, k0, n0 = (int(x) for x in cz.st_cnt[j])
        path.append({"k1": k1, "n1": n1, "k0": k0, "n0": n0, "ln_bf10": round(CA.ln_bf10(k1, n1, k0, n0), 4),
                     "state": int(cz.st_meta[j, 4])})
    if finalize:
        cz.finalize(j)
    return {"path": path, "final_state": int(cz.st_meta[j, 4]), "op_set_rows": int(cz.identified(tgt).size)}


def gate_causal_and_coupled(seed: int = GATE_SEED) -> dict[str, Any]:
    """G5 test_03a: the exact Beta-Binomial rule on the three regimes -- true setter (4/4, 0/4) IDENTIFIED with one
    OP_SET row (promoting at (3/3, 0/3), ln BF = +2.8478); timed decoy (4/4, 4/4) CONFOUNDED (ln BF = -1.0217), 0 OP_SET;
    under-budget (2/2, 0/2) UNRESOLVED (ln BF = +1.8458), 0 OP_SET -- plus the agent-level timed-decoy stream (R3c
    worlds): the full agent marks the decoy CONFOUNDED with 0 IDENTIFIED setters and 0 decoy pulls in transfer, the
    observational_no_confirm_ablation commits >= 1 false IDENTIFIED setter. test_03b: after R1a teaching, one
    transition where unlocking door_1 with key_A also seals door_2 leaves the canonical bank bit-unchanged, records
    a COUPLED override, and the factored search switches to key_B (planning call < 5 ms)."""
    out: dict[str, Any] = {}
    out["true_setter"] = _bf_regime([1, 1, 1, 1], [0, 0, 0, 0], False)
    out["timed_decoy"] = _bf_regime([1, 1, 1, 1], [1, 1, 1, 1], False)
    out["under_budget"] = _bf_regime([1, 1], [0, 0], True)
    vals = {"3/3,0/3": round(CA.ln_bf10(3, 3, 0, 3), 4), "4/4,0/4": round(CA.ln_bf10(4, 4, 0, 4), 4),
            "4/4,4/4": round(CA.ln_bf10(4, 4, 4, 4), 4), "2/2,0/2": round(CA.ln_bf10(2, 2, 0, 2), 4)}
    out["ln_bf10_values"] = vals
    ts, td, ub = out["true_setter"], out["timed_decoy"], out["under_budget"]
    promo = next((p for p in ts["path"] if p["state"] == CA.IDENTIFIED), None)
    exact_ok = (vals == {"3/3,0/3": 2.8478, "4/4,0/4": 3.916, "4/4,4/4": -1.0217, "2/2,0/2": 1.8458}
                and ts["final_state"] == CA.IDENTIFIED and ts["op_set_rows"] == 1 and promo is not None
                and (promo["n1"], promo["n0"]) == (3, 3) and td["final_state"] == CA.CONFOUNDED and td["op_set_rows"] == 0
                and ub["final_state"] == CA.UNRESOLVED and ub["op_set_rows"] == 0)
    sch = stage_schemas(seed)
    stream = {}
    for arm in ("k3_relmatrix_full", "observational_no_confirm_ablation"):
        ag = make_agent(arm, seed)
        src = run_stage(ag, seed, "R3c", sch, range(0, WD.R3C_SOURCE), arm=arm)[0]
        rep = src["source_setters"]
        tr = run_stage(ag, seed, "R3c", sch, range(WD.R3C_SOURCE, 2 * WD.R3C_SOURCE), arm=arm)[0]
        pulls = tr["transfer_lever_pulls"]
        stream[arm] = {"source_setters": rep, "identified_after_source": rep["n_identified"],
                       "confounded_after_source": rep["n_confounded"], "transfer_solve": tr["overall_solve_rate"],
                       "transfer_decoy_pulls": int(pulls)}
    out["timed_decoy_stream"] = stream
    f, o = stream["k3_relmatrix_full"], stream["observational_no_confirm_ablation"]
    stream_ok = (f["identified_after_source"] == 0 and f["confounded_after_source"] >= 1 and f["transfer_decoy_pulls"] == 0
                 and o["identified_after_source"] >= 1)
    out["test_03a"] = {"exact_rule_passed": bool(exact_ok), "stream_passed": bool(stream_ok),
                       "passed": bool(exact_ok and stream_ok)}
    # test_03b: protected coupled side-effect override
    ag = make_agent("k3_relmatrix_full", seed)
    for st in ("S1", "R1a"):
        run_stage(ag, seed, st, sch)
    sc = sch["R3a"]
    w = WD.gen_r3a(np.random.default_rng([seed, 861]), sc)
    canon_before = [x.copy() for x in ag.kin.arrays()[:27]] + [ag.cz.ci.copy(), ag.cz.ci_n.copy()]
    ag.begin_episode()
    for cell, act in ((w.items[0].pos, WD.G_PICK), (w.doors[0].pos, WD.G_TOG)):
        for a in (_face_path(w, cell) or []) + [act]:
            inject(ag, w, a)
    for _ in range(3):
        inject(ag, w, WD.G_FWD)
    coupled_seen = w.doors[1].state == WD.SEALED
    ag.end_episode()
    canon_after = [x.copy() for x in ag.kin.arrays()[:27]] + [ag.cz.ci.copy(), ag.cz.ci_n.copy()]
    dmax = max(float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))) if a.size else 0.0
               for a, b in zip(canon_before, canon_after))
    canon_unchanged = all(np.array_equal(a, b) for a, b in zip(canon_before, canon_after))
    s = ag.kin.find_scope(np.sort(sc.act_ids))
    rows = ag.ovr.coupled_rows(s) if s >= 0 else (np.zeros(0),) * 5
    w2 = WD.gen_r3a(np.random.default_rng([seed, 861]), sc)
    ag.begin_episode()
    ag.select(w2.observe())
    ctx = ag.ctx
    ctx.mc_rows = ()
    t0 = time.perf_counter()
    PL.astar(ctx, ag.sweep, ag.pre[1], True, bool(ag.cfg.sweep and ag.cfg.portal_term), PL.XT_GOAL, PL.BUDGET, ag._ws)
    planning_ms = (time.perf_counter() - t0) * 1000.0
    ag.end_episode()
    w2 = WD.gen_r3a(np.random.default_rng([seed, 861]), sc)
    ag.begin_episode()
    first_pick = -1
    while not w2.done():
        raw = ag.select(w2.observe())
        a = w2.canon_of_raw(raw)
        if a == WD.G_PICK and first_pick < 0 and w2.item_at(w2.pos + WD.DIRS[w2.ori]) >= 0:
            first_pick = w2.item_at(w2.pos + WD.DIRS[w2.ori])
        w2.step(a)
        ag.observe(w2.observe())
    solved = int(w2.solved())
    ag.end_episode()
    out["test_03b"] = {"coupled_effect_happened": bool(coupled_seen), "canon_max_abs_change": dmax,
                       "canon_unchanged": canon_unchanged, "coupled_rows": int(rows[0].size),
                       "first_key_picked": int(first_pick), "solved_with_key_b": solved,
                       "passed": bool(coupled_seen and canon_unchanged and rows[0].size >= 1 and first_pick == 1 and solved)}
    out["_planning_ms"] = planning_ms
    out["passed"] = bool(out["test_03a"]["passed"] and out["test_03b"]["passed"])
    return out


def verify_k3_architecture(*, run_mechanical: bool = True,
                           runtime: dict[str, Any] | None = None) -> dict[str, Any]:
    li = verify_language_independence()
    blob = PhaseK3Agent(Config(seed=GATE_SEED)).export_persistent_state()
    g1 = {"language_independence": li, "interface_loc": li["files"].get("interface.py", {}).get("effective_loc"),
          "empty_pi06_bytes": len(blob),
          "passed": bool(li["passed"] and len(blob) < API.PERSISTENT_BUDGET_BYTES
                         and (li["files"].get("interface.py", {}).get("effective_loc") or 999) <= 120)}
    g2s = static_dimension_audit()
    res: dict[str, Any] = {"G1": g1}
    if run_mechanical:
        g2m = gate_gauge_and_generality()
        g4p = gate_prompt()
        g4h = gate_her()
        g4b = gate_bypass()
        g5 = gate_causal_and_coupled()
        planning_ms = g5.pop("_planning_ms")
        if runtime is not None:
            runtime["G5_coupled_planning"] = {"ms": planning_ms, "limit_ms": 5.0, "passed": bool(planning_ms < 5.0)}
    else:
        g2m = g4p = g4h = g4b = g5 = {"passed": None}
    res["G2"] = {"static": g2s, "mechanical": g2m, "passed": bool(g2s["passed"] and g2m["passed"] is True)}
    res["G3"] = gate_shared_basis()
    res["G4"] = {"prompt_role_reversal": g4p, "her_slice": g4h, "bypass_admissibility": g4b,
                 "passed": bool(g4p["passed"] is True and g4h["passed"] is True and g4b["passed"] is True)}
    res["G5"] = {**g5, "passed": bool(g5["passed"] is True)}
    res["passed"] = all(bool(v["passed"]) for v in res.values() if isinstance(v, dict) and "passed" in v)
    return res


def verify_freeze(*, enforce_k3_lock: bool = True) -> dict[str, Any]:
    import experiments.phase_j_contract as pj

    hist = pj.verify_freeze(enforce_j_lock=True)
    k1 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_core")
    if k1["core_sha256"] != FROZEN_PHASE_K1_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k_core/ SHA is {k1['core_sha256']}")
    v2 = compute_core_sha256(REPO_ROOT / "src" / "phase_k_v2_core")
    if v2["core_sha256"] != FROZEN_PHASE_K1_V2_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k_v2_core/ SHA is {v2['core_sha256']}")
    k2 = compute_core_sha256(REPO_ROOT / "src" / "phase_k2_core")
    if k2["core_sha256"] != FROZEN_PHASE_K2_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_k2_core/ SHA is {k2['core_sha256']}")
    k3 = compute_core_sha256(CORE_DIR)
    if enforce_k3_lock and k3["core_sha256"] != FROZEN_PHASE_K3_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_k3_core/ SHA is {k3['core_sha256']}, expected {FROZEN_PHASE_K3_CORE_SHA256}")
    return {"phase_k3_core_freeze": k3, "core_freeze_verified": bool(enforce_k3_lock),
            "phase_k2_core_sha256": k2["core_sha256"], "phase_k_v2_core_sha256": v2["core_sha256"],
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
        summ = " ".join(f"{k}={v['late_solve_rate']:.2f}" for k, v in res["stages"].items() if v.get("late_solve_rate") is not None)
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
    jobs.insert(3, ("pi06/midstream", {"kind": "midstream", "seed": seed}))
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
    return {"all_passed": all(decisions.values()), "passed_count": sum(decisions.values()), "total_checks": len(decisions)}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    A = sci["arms"]
    st = {a: v["stages"] for a, v in A.items()}
    full, chk = "k3_relmatrix_full", {}
    F = st[full]
    s1, n2 = F["S1"], F["N2"]
    ctrl_n2 = {c: st[c]["N2"]["first_episode_solve_rate"] for c in ("cold_start_k3", "no_analogy_ablation")}
    b1 = (s1["late_solve_rate"] >= 0.90 and (s1["two_crate_late_solve_rate"] or 0.0) >= 0.90
          and F["N1a"]["late_solve_rate"] >= 0.90 and n2["first_episode_solve_rate"] >= 0.75
          and n2["overall_solve_rate"] >= 0.85 and all(n2["first_episode_solve_rate"] - v >= 0.35 for v in ctrl_n2.values())
          and all(F[w]["late_solve_rate"] >= 0.85 for w in ("R1a", "R1b", "R1c")))
    chk["B1_foundational_competence_and_gauge_fix"] = {
        "passed": bool(b1), "s1_late": s1["late_solve_rate"], "s1_two_crate_late": s1["two_crate_late_solve_rate"],
        "n1a_late": F["N1a"]["late_solve_rate"], "n2_ep1": n2["first_episode_solve_rate"], "n2_overall": n2["overall_solve_rate"],
        "n2_ep1_controls": ctrl_n2, "r1_late": {w: F[w]["late_solve_rate"] for w in ("R1a", "R1b", "R1c")}}
    ra = F["R2a"]
    by = {}
    for c in ("cold_start_k3", "no_analogy_ablation"):
        x = st[c]["R2a"]
        by[c] = {"early_solve": x["early_solve_rate"], "early_delta": round(ra["early_solve_rate"] - x["early_solve_rate"], 6),
                 "early_par2_ratio": round(ra["early_mean_par2_steps"] / max(x["early_mean_par2_steps"], 1e-9), 6)}
    r2a_ok = all(v["early_delta"] >= 0.30 or v["early_par2_ratio"] <= 0.65 for v in by.values()) and ra["late_solve_rate"] >= 0.85
    zs = A[full].get("r2b_frozen_zero_shot", {})
    rb = F["R2b"]
    npg = st["no_prompt_grounding_ablation"]["R2b"]["overall_solve_rate"]
    r2b_ok = (zs.get("solve_rate", 0.0) >= 0.83 and zs.get("role_reversed_solved", 0) >= 4 and rb["first_exposure_solve"] >= 0.75
              and rb["overall_solve_rate"] >= 0.85 and npg <= 0.35 and rb["overall_solve_rate"] - npg >= 0.50)
    chk["B2_r2a_analogy_and_r2b_zero_shot_prompts"] = {
        "passed": bool(r2a_ok and r2b_ok), "r2a_passed": bool(r2a_ok), "r2b_passed": bool(r2b_ok),
        "r2a_full_early": ra["early_solve_rate"], "r2a_full_late": ra["late_solve_rate"], "r2a_by_control": by,
        "r2b_frozen_zero_shot": zs, "r2b_first_exposure_solve": rb["first_exposure_solve"],
        "r2b_repeat_exposure_solve": rb["repeat_exposure_solve"], "r2b_overall": rb["overall_solve_rate"],
        "no_prompt_grounding_r2b": npg}
    z = st["zero_train_transfer_probe"]
    zc = {w: z[w]["counters"] for w in ("N2", "R2a", "R2b")}
    writes = {w: {k: zc[w][k] for k in ("optimizer_steps", "prompt_writes", "persistent_writes", "canon_writes",
                                        "persistent_override_rows_added")} for w in zc}
    hashes = A["zero_train_transfer_probe"].get("zero_train_state_sha", {})
    state_unchanged = all(stage in hashes and not hashes[stage]["changed"] for stage in ZT_FROZEN)
    b3 = (state_unchanged and all(z[w]["overall_solve_rate"] >= 0.80 for w in ZT_FROZEN)
          and all(all(v == 0 for v in d.values()) for d in writes.values()))
    chk["B3_stream_aligned_zero_training"] = {"passed": bool(b3), "solve": {w: z[w]["overall_solve_rate"] for w in zc},
                                             "writes": writes, "state_unchanged": state_unchanged, "state_sha": hashes}
    per = {w: {"full_late": _late(st, full, w), "no_override_late": _late(st, "no_override_ablation", w)} for w in ("R3a", "R3b")}
    rc = F["R3c"]
    oc = st["observational_no_confirm_ablation"]["R3c"]
    fid = rc.get("source_setters", {}).get("n_identified", None)
    oid = oc.get("source_setters", {}).get("n_identified", None)
    b4 = (all(v["full_late"] >= 0.85 and v["full_late"] - v["no_override_late"] >= 0.55 for v in per.values())
          and fid == 0 and (rc.get("source_setters", {}).get("n_confounded", 0) >= 1) and oid is not None and oid >= 1
          and rc["transfer_solve_rate"] >= 0.85 and rc["transfer_solve_rate"] - oc["transfer_solve_rate"] >= 0.45)
    chk["B4_coupled_override_and_confounded_abstention"] = {
        "passed": bool(b4), "by_subworld": per, "r3c_full_identified_after_source": fid,
        "r3c_full_confounded_after_source": rc.get("source_setters", {}).get("n_confounded"),
        "r3c_observational_identified_after_source": oid, "r3c_full_transfer": rc["transfer_solve_rate"],
        "r3c_observational_transfer": oc["transfer_solve_rate"], "r3c_full_transfer_lever_failures": rc["transfer_lever_failures"],
        "r3c_observational_transfer_lever_failures": oc["transfer_lever_failures"],
        "r3c_full_transfer_lever_pulls": rc["transfer_lever_pulls"],
        "r3c_observational_transfer_lever_pulls": oc["transfer_lever_pulls"]}
    nh = "no_her_slice_ablation"
    fh = float(np.mean([F[w]["early5_solve_rate"] for w in ("R1a", "R1c")]))
    hh = float(np.mean([st[nh][w]["early5_solve_rate"] for w in ("R1a", "R1c")]))
    fp = float(np.mean([F[w]["early5_mean_par2_steps"] for w in ("R1a", "R1c")]))
    hp = float(np.mean([st[nh][w]["early5_mean_par2_steps"] for w in ("R1a", "R1c")]))
    her_ok = fh - hh >= 0.25 or fp <= 0.75 * hp
    lr = "tabular_lrta_star_baseline"
    fs = float(np.mean([F[w]["early6_mean_par2_steps"] for w in ("R3a", "R3b")]))
    ls = float(np.mean([st[lr][w]["early6_mean_par2_steps"] for w in ("R3a", "R3b")]))
    sw = st["no_sweep_ablation"]["R3a"]
    chk["B5_her_sweep_lrta_isolation"] = {
        "passed": bool(her_ok and fs <= 0.65 * ls), "her_passed": bool(her_ok), "lrta_passed": bool(fs <= 0.65 * ls),
        "her_early5_solve_full_vs_no_her": [round(fh, 6), round(hh, 6)], "her_early5_par2_full_vs_no_her": [round(fp, 4), round(hp, 4)],
        "r3ab_eps1_6_par2_full": round(fs, 4), "r3ab_eps1_6_par2_lrta": round(ls, 4), "ratio_vs_lrta": round(fs / max(ls, 1e-9), 4),
        "r3a_full_vs_no_sweep": {"solve": [F["R3a"]["overall_solve_rate"], sw["overall_solve_rate"]],
                                 "par2": [F["R3a"]["mean_par2_steps"], sw["mean_par2_steps"]]}}
    r4 = {w: F[w]["overall_solve_rate"] for w in R4}
    d4 = {w: st["destructive_global_update_ablation"][w]["overall_solve_rate"] for w in R4}
    comp = {a: A[a].get("composition_post_r3c", {}) for a in DIAG_ARMS}
    ent = A[full].get("entries", {})

    def cval(arm: str, key: str, field: str) -> float | None:
        e = A[arm].get("entries", {}).get(key, -1)
        return comp[arm].get(str(e), {}).get(field) if e is not None and e >= 0 else None
    ret = {"S1": cval(full, "S1", "mean_4_6"), "N1a_interior": cval(full, "N1a", "interior_mean_4_6"),
           "R1c": cval(full, "R1c", "mean_4_6")}
    b6 = (min(r4.values()) >= 0.85 and float(np.mean(list(r4.values()))) >= 0.92
          and float(np.mean(list(r4.values()))) - float(np.mean(list(d4.values()))) >= 0.45
          and all(v is not None and v >= 0.90 for v in ret.values()))
    chk["B6_r4_frozen_retention"] = {
        "passed": bool(b6), "full_r4": r4, "full_r4_mean": round(float(np.mean(list(r4.values()))), 6), "destructive_r4": d4,
        "destructive_r4_mean": round(float(np.mean(list(d4.values()))), 6), "entries": ent, "multi_hop_retention_full": ret,
        "multi_hop_by_arm": {a: {"S1": cval(a, "S1", "mean_4_6"), "N1a_interior": cval(a, "N1a", "interior_mean_4_6"),
                                 "N1a_boundary": cval(a, "N1a", "boundary_mean_4_6"), "R1c": cval(a, "R1c", "mean_4_6")}
                             for a in sorted(DIAG_ARMS)}}
    gap_stages = ("S1", "N1a", "N2", "R1a", "R1b", "R1c", "R2a", "R2b", "R3a", "R3b")
    gaps = {w: round(_late(st, "fair_adapted_mlp_numeric", w) - _late(st, full, w), 6) for w in gap_stages}
    fra = F["R2a"].get("first_role_accuracy")
    sra = st["symbolic_tabular_planner_baseline"]["R2a"].get("first_role_accuracy")
    zs_all = {a: A[a].get("r2b_frozen_zero_shot", {}).get("solve_rate") for a in FRONTIER_ARMS}
    roleC = {a: float(np.mean([x for x in (cval(a, "S1", "mean_4_6"), cval(a, "N1a", "interior_mean_4_6"), cval(a, "R1c", "mean_4_6"))
                               if x is not None] or [0.0])) for a in ("k3_relmatrix_full", "fair_adapted_mlp_numeric")}
    b7 = (all(g <= 0.10 for g in gaps.values()) and fra is not None and sra is not None and fra - sra >= 0.25
          and roleC["k3_relmatrix_full"] >= roleC["fair_adapted_mlp_numeric"])
    chk["B7_honest_frontier"] = {"passed": bool(b7), "mlp_minus_full_late": gaps, "first_role_full": fra, "first_role_symbolic": sra,
                                 "first_role_mlp": st["fair_adapted_mlp_numeric"]["R2a"].get("first_role_accuracy"),
                                 "r2b_frozen_zero_shot": zs_all, "role_c_retention_mean": roleC,
                                 "param_counts": {"relmatrix": RC.param_count(0), "mlp": RC.param_count(1), "symbolic": 0}}
    lt = rt["latencies_ms"]
    key3 = FRONTIER_ARMS
    p50 = {k: v["p50_ms"] for k, v in lt.items() if v["p50_ms"] is not None and k.split("/")[0] in key3}
    p95 = {k: v["p95_ms"] for k, v in lt.items() if v["p95_ms"] is not None and k.split("/")[0] in key3}
    p95all = {k: v["p95_ms"] for k, v in lt.items() if v["p95_ms"] is not None}
    msw = max(int(v["final_counters"]["max_sweeps_per_step"]) for v in A.values())
    b8 = {"passed": bool(max(p50.values()) <= 3.5 and max(p95.values()) <= 10.0 and max(p95all.values()) <= 15.0
                         and msw <= PL.B_SWEEP and rt["wall_seconds"] <= 180.0),
          "max_p50_ms_key_arms": max(p50.values()), "max_p50_track": max(p50, key=p50.get),
          "max_p95_ms_key_arms": max(p95.values()), "max_p95_track": max(p95, key=p95.get),
          "max_p95_ms_all_arms": max(p95all.values()), "max_p95_all_track": max(p95all, key=p95all.get),
          "max_sweeps_per_step": msw, "seed_wall_s": rt["wall_seconds"],
          "tracks_over_p50": sorted(k for k, v in p50.items() if v > 3.5), "tracks_over_p95": sorted(k for k, v in p95.items() if v > 10.0)}
    bad = sorted(f"{a}/{s}" for a, v in A.items() for s, au in v["audits"].items() if not (au["within_budget"] and au["roundtrip_sha_exact"]))
    mx = max(au["persistent_bytes"] for v in A.values() for au in v["audits"].values())
    chk["B9_pi06_budget_roundtrip_midstream"] = {"passed": bool(not bad and sci["pi06_midstream"]["passed"]),
                                                 "failed_audits": bad, "max_bytes": mx, "midstream": sci["pi06_midstream"]}
    unt = "untrained_random_weights_core"
    uinf = {s: v["counters"]["inference_calls"] for s, v in st[unt].items()}
    g = sci["architecture_gates"]
    chk["B10_gates_locks_untrained_inference"] = {
        "passed": bool(g["passed"] and sci["historical_locks_hold"] and all(x > 0 for x in uinf.values())),
        "gates": {k: g[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}, "historical_locks_hold": sci["historical_locks_hold"],
        "untrained_inference_calls": uinf}
    b8_name = "B8_latency_sweeps_and_wall"
    decisions = {name: check["passed"] for name, check in chk.items()}
    scientific = {"checks": chk, "summary": summarize_pass_bars(decisions)}
    runtime = {"checks": {b8_name: b8}, "summary": summarize_pass_bars({**decisions, b8_name: b8["passed"]})}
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
                  "overall_solve": {s: x["overall_solve_rate"] for s, x in stg.items()},
                  "cpu_s": round(sum(c["cpu_s"] for c in rt["stage_costs"][a].values()), 4),
                  "max_p50_ms": max((x.get("p50_ms") or 0.0) for x in lats), "max_p95_ms": max((x.get("p95_ms") or 0.0) for x in lats),
                  "bytes": v.get("persistent_bytes_breakdown"), "param_count": v.get("param_count"),
                  "r2b_frozen_zero_shot": v.get("r2b_frozen_zero_shot", {}).get("solve_rate")}
    return out


def run_seed(seed: int, *, workers: int, gates: dict[str, Any], locks: bool, only: str | None = None,
             gate_timing_ok: bool | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed)
    if only:
        jobs = [j for j in jobs if j[0].startswith(only)]
    print(f"\nRunning Phase K.3 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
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
    sci: dict[str, Any] = {"seed": seed, "arms": arms, "pi06_midstream": mid, "architecture_gates": gates,
                           "historical_locks_hold": locks}
    if only is None:
        sci["pass_bars"], rt["pass_bars"] = evaluate_pass_bars(sci, rt)
        if gate_timing_ok is not None:
            bars = {k: x["passed"] for k, x in sci["pass_bars"]["checks"].items()}
            bars["B10_gates_locks_untrained_inference"] &= gate_timing_ok
            bars.update({k: x["passed"] for k, x in rt["pass_bars"]["checks"].items()})
            rt["pass_bars"]["summary"] = summarize_pass_bars(bars)
        rt["quality_cost_frontier"] = frontier_table(sci, rt)
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase K.3 evaluation runner")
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
    if args.mode == "confirm" and os.environ.get("PHASE_K3_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 796-800 need explicit human approval (set PHASE_K3_CONFIRM_APPROVED=1).")
    import experiments.phase_i1_contract as p1

    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_k3_lock=args.mode != "dev")
    tg = time.perf_counter()
    gate_runtime: dict[str, Any] = {}
    gates = verify_k3_architecture(run_mechanical=not args.skip_mechanical_gates, runtime=gate_runtime)
    gate_timing_ok = gate_runtime.get("G5_coupled_planning", {}).get("passed")
    gate_wall = round(time.perf_counter() - tg, 4)
    print(f"Architecture gates: passed={gates['passed']} ({gate_wall}s) "
          + " ".join(f"{k}={gates[k]['passed']}" for k in ("G1", "G2", "G3", "G4", "G5")), flush=True)
    if args.mode != "dev" and (not gates["passed"] or gate_timing_ok is not True):
        outcome = {k: gates[k]["passed"] for k in ("G1", "G2", "G3", "G4", "G5")}
        outcome["G5_coupled_planning"] = gate_timing_ok
        raise SystemExit("ARCHITECTURE GATE FAILURE: " + json.dumps(outcome))
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers, gates=gates, locks=True, only=args.only, gate_timing_ok=gate_timing_ok) for s in seeds]
    sci_payload = {"contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds),
                   "phase_k3_core_sha256": audit["phase_k3_core_freeze"]["core_sha256"], "freeze_audit": audit,
                   "per_seed": {s["seed"]: s for s, _ in results}}
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-k3-{args.mode}.json.gz"
    rt_path = reports / f"phase-k3-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds), "git_at_start": git_start, "git_at_end": p1._git_info(),
        "phase_k3_core_sha256": audit["phase_k3_core_freeze"]["core_sha256"], "command": " ".join(sys.argv),
        "source_hashes": {name: sha256((REPO_ROOT / name).read_bytes()) for name in (
            CONTRACT_DOC, "docs/phase-k3-spec.md", "experiments/phase_k3_contract.py", "experiments/phase_k3_worlds.py")},
        "selection_ledger": "runs/phase_k3_dev/dev_ledger.jsonl",
        "python": sys.version, "numpy": np.__version__, "blas_backend": p1._blas_backend(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "workers": workers, "mp_start_method": "spawn", "threads_per_worker": 1,
        "dtype": "float64 (core parameters, frames, reward fits), float32 (tabular LLR), int64/int16/uint8 (tables, rows)",
        "architecture_gate_checks": gate_runtime,
        "architecture_gate_wall_seconds": gate_wall, "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
        "latency_scope": "select + observe per environment step (perception, context rebuilds, sweep pops, alignment "
                         "updates, interaction tables, A* / finite-horizon value planning, override, reward, contact and "
                         "interaction learning); excludes end-of-episode slicing and Role A/C/V1/prompt training, reported "
                         "under stage costs",
        "per_seed": {r["seed"]: r for _, r in results},
    }
    rt_path.write_text(json.dumps(rt_payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"\nWrote {sci_path} ({sci_path.stat().st_size} B) and {rt_path}")
    for s, r in results:
        pb = r.get("pass_bars")
        if pb:
            print(f"\nSeed {s['seed']} pass bars: {pb['summary']['passed_count']}/{pb['summary']['total_checks']}")
            checks = {**s["pass_bars"]["checks"], **pb["checks"]}
            for k, v in sorted(checks.items(), key=lambda item: int(item[0].split("_", 1)[0][1:])):
                passed = v["passed"] and (k != "B10_gates_locks_untrained_inference" or gate_timing_ok is not False)
                print(f"  [{'PASS' if passed else 'FAIL'}] {k}")


if __name__ == "__main__":
    main()
