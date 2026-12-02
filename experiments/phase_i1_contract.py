"""Phase I.1-v3 Frozen-Core Evaluation & Continual-Transfer Runner (`docs/phase-i1-v3-contract.md`).

Enforces:
  1. Strict SHA-256 locks on `src/phase_i_core/` (`FROZEN_PHASE_I_CORE_SHA256`),
     `src/trained_core/` (`FROZEN_TRAINED_CORE_SHA256`), and
     `src/general_core/` (`FROZEN_GENERAL_CORE_SHA256`).
  2. Static LOC & AST audit on all four untouched adapters in `experiments/adapters/`.
  3. Tier A controlled continual cross-domain curricula (`C1`, `C2`, `C1_incompat`,
     `C2_incompat`, `C1_recycled_ids`) across all 8 §3.1 arms.
  4. Tier B continual external benchmark stream (`Stage B1 CLUTRR -> B2 AlchemyCraft ->
     B3 MiniGrid-Unlock -> B4 Alien-BoxPush -> B5a DoorKey-5x5 -> B5b HiddenLock-DoorKey-5x5 ->
     B5c BabyAI-PickupLoc -> B5d Official SymbolicAlchemy -> B6 Frozen Backward Retention Audit`)
     on ONE persistent zero-`z_ctx` `PhaseICoreAgent` with ZERO `set_domain(...)` calls,
     plus `cold_start_full`, `matched_simple_transition_baseline` (`simple_mlp`),
     `no_latent_var_invention`, `history_k_baseline`, and `untrained_random_weights_core`.
  5. `HiddenLockWrapper` wraps `RelState` inside this runner (aliasing MiniGrid door
     `locked=2` -> `closed=1`) without touching `experiments/adapters/*`.
  6. Anti-Minton branching ratio, `< 5,242,880 B` uncompressed `PI01` exact round-trip SHA-256,
     marginal vs. curriculum-amortized cost accounting (`Q in {1, 3, 5}`), full human-readable
     `V1`/`V2`/`V3` invented vocabulary dumps, and separate deterministic
     `reports/phase-i1-{mode}.json.gz` (`mtime=0`) & `reports/phase-i1-{mode}-runtime.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import phase_g2_v2_envs as G2E
from experiments.adapters.alien_h1a_adapter import AlienH1aAdapter
from experiments.adapters.babyai_adapter import BabyAIAdapter
from experiments.adapters.clutrr_graph_adapter import ClutrrGraphAdapter
from experiments.adapters.symbolic_alchemy_adapter import SymbolicAlchemyAdapter
from experiments.phase_h1a_alien_envs import AlchemyCraftEnv, BoxPushEnv
from experiments.phase_i_curricula import (
    CyclicPaintWorld,
    StageSpec,
    build_c1_incompat_stages,
    build_c1_stages,
    build_c2_incompat_stages,
    build_c2_stages,
    run_stage,
)
from src.general_core import ActionCall, RelState, audit_adapter_file, compute_core_sha256
from src.phase_i_core import (
    PERSISTENT_BUDGET_BYTES,
    PhaseICoreAgent,
    PhaseICoreConfig,
)

FROZEN_PHASE_I_CORE_SHA256 = "a5ebdb89158323b901cfb5b302a485c83108bf5712214d7a97ff020d35473bba"
FROZEN_TRAINED_CORE_SHA256 = "16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4"
FROZEN_GENERAL_CORE_SHA256 = "e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59"

SMOKE_SEEDS: tuple[int, ...] = (534,)
CONFIRM_SEEDS: tuple[int, ...] = (741, 742, 743, 744, 745)

ADAPTER_SPECS: tuple[tuple[Path, int], ...] = (
    (REPO_ROOT / "experiments" / "adapters" / "alien_h1a_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "symbolic_alchemy_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "babyai_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "clutrr_graph_adapter.py", 60),
)

MINIGRID_DOOR_CH0 = 4
MINIGRID_DOOR_CLOSED_CH2 = 1
MINIGRID_DOOR_LOCKED_CH2 = 2
MINIGRID_DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
HIDDEN_UNLATCH_ACT_ID = 6


class HiddenDeadboltWrapper:
    """Runner-level `HiddenLock` wrapper around untouched `BabyAIAdapter` for Stage `B5b`.

    Creates genuine `V2` hidden-state aliasing on official `MiniGrid-DoorKey-5x5-v0` without
    touching `experiments/adapters/*`:
      1. Aliases door `locked (2)` -> `closed (1)` in `RelState`.
      2. Designates one outer-wall tile adjacent to the left room (never blocking walkable cells)
         as a remote silent deadbolt panel (`type=11`) and adds an omitted episode-latent deadbolt
         bit (`deadbolt_latched = True` at episode start) that blocks `toggle (act 5)` on the door
         EVEN while holding the matching key until silent 0-arg `unlatch (act 6)` is executed while
         facing that remote wall-panel switch (producing zero visible state change, so `V1`
         observable predicates cannot separate `toggle` failures and `V2` latent invention is
         causally required).
    """

    def __init__(self, adapter: BabyAIAdapter) -> None:
        self.adapter = adapter
        self.deadbolt_latched = True
        self._last_raw_state: RelState | None = None
        self._switch_eid: int | None = None
        self._switch_pos: tuple[int, int] | None = None

    def _select_switch_wall(self, state: RelState) -> None:
        """Pick an outer-wall tile adjacent to the left room (never blocking walkable cells) as a remote deadbolt switch."""
        self._switch_eid = None
        self._switch_pos = None
        if not state.coord_fibers:
            return
        cf0 = state.coord_fibers[0]
        door_pos: tuple[int, int] | None = None
        occupied: set[tuple[int, int]] = set()
        for eid, attrs in state.disc_attrs.items():
            ep = state.cont_attrs.get(eid, {}).get(cf0)
            if ep is None:
                continue
            pt = (int(round(float(ep[0]))), int(round(float(ep[1]))))
            occupied.add(pt)
            if attrs.get(0) == MINIGRID_DOOR_CH0:
                door_pos = pt
        cands: list[tuple[int, int, int, tuple[int, int]]] = []
        for eid, attrs in state.disc_attrs.items():
            if attrs.get(0) != 2:  # MiniGrid wall tile
                continue
            ep = state.cont_attrs.get(eid, {}).get(cf0)
            if ep is None:
                continue
            wx, wy = int(round(float(ep[0]))), int(round(float(ep[1])))
            if wx == 0 and wy >= 1:
                adj_free = 1 if (1, wy) not in occupied else 0
                dist_d = (abs(wx - door_pos[0]) + abs(wy - door_pos[1])) if door_pos is not None else wy
                cands.append((adj_free, dist_d, -eid, (wx, wy)))
        if cands:
            cands.sort(reverse=True)
            _af, _dd, neg_eid, spos = cands[0]
            self._switch_eid = -neg_eid
            self._switch_pos = spos

    def _transform_state(self, state: RelState) -> RelState:
        new_disc: dict[int, dict[int, int]] = {}
        for eid, attrs in state.disc_attrs.items():
            if self._switch_eid is not None and eid == self._switch_eid:
                dcopy = dict(attrs)
                dcopy[0] = 11  # Remote silent deadbolt panel (never visibly changes!)
                new_disc[eid] = dcopy
            elif attrs.get(0) == MINIGRID_DOOR_CH0 and attrs.get(2) == MINIGRID_DOOR_LOCKED_CH2:
                dcopy = dict(attrs)
                dcopy[2] = MINIGRID_DOOR_CLOSED_CH2
                new_disc[eid] = dcopy
            else:
                new_disc[eid] = attrs
        avail = tuple(state.available_actions) + (ActionCall(HIDDEN_UNLATCH_ACT_ID),)
        return RelState(
            entities=state.entities,
            disc_attrs=new_disc,
            cont_attrs=state.cont_attrs,
            edges=state.edges,
            coord_fibers=state.coord_fibers,
            focal_entities=state.focal_entities,
            available_actions=avail,
            goal=state.goal,
            goal_satisfied=state.goal_satisfied,
            prompt_tokens=state.prompt_tokens,
        )

    def _front_cell(self, state: RelState | None) -> tuple[int, int] | None:
        if state is None or not state.focal_entities or not state.coord_fibers:
            return None
        focal = state.focal_entities[0]
        cf0 = state.coord_fibers[0]
        fpos = state.cont_attrs.get(focal, {}).get(cf0)
        fdir = state.disc_attrs.get(focal, {}).get(2)
        if fpos is None or fdir is None or not (0 <= int(fdir) < 4):
            return None
        dx, dy = MINIGRID_DIRS[int(fdir)]
        return (int(round(float(fpos[0]))) + dx, int(round(float(fpos[1]))) + dy)

    def _facing_door(self, state: RelState | None) -> bool:
        fp = self._front_cell(state)
        if fp is None or state is None or not state.coord_fibers:
            return False
        focal = state.focal_entities[0]
        cf0 = state.coord_fibers[0]
        for eid, attrs in state.disc_attrs.items():
            if eid != focal and attrs.get(0) == MINIGRID_DOOR_CH0:
                ep = state.cont_attrs.get(eid, {}).get(cf0)
                if ep is not None and (int(round(float(ep[0]))), int(round(float(ep[1])))) == fp:
                    return True
        return False

    def _facing_switch(self, state: RelState | None) -> bool:
        fp = self._front_cell(state)
        return fp is not None and self._switch_pos is not None and fp == self._switch_pos

    def reset(self, *, seed: int) -> RelState:
        self.deadbolt_latched = True
        self._last_raw_state = self.adapter.reset(seed=seed)
        self._select_switch_wall(self._last_raw_state)
        return self._transform_state(self._last_raw_state)

    def step(self, action: ActionCall) -> tuple[RelState, float, bool]:
        assert self._last_raw_state is not None
        if action.act_id == HIDDEN_UNLATCH_ACT_ID:
            if self._facing_switch(self._last_raw_state):
                self.deadbolt_latched = False
            # Silent hidden-state flip: zero visible change in RelState!
            return self._transform_state(self._last_raw_state), 0.0, False
        if action.act_id == 5 and self.deadbolt_latched and self._facing_door(self._last_raw_state):
            # Door deadbolt still latched: toggle is blocked even when holding the key!
            return self._transform_state(self._last_raw_state), 0.0, False
        ns, r, d = self.adapter.step(action)
        self._last_raw_state = ns
        return self._transform_state(ns), r, d

    def close(self) -> None:
        self.adapter.close()


# ---------------------------------------------------------------------------
# Helpers: Git, BLAS, Freeze Audit, HiddenLockWrapper, Agent Factory
# ---------------------------------------------------------------------------


def _git_info() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        return subprocess.check_output(cmd, cwd=str(REPO_ROOT), text=True).strip()

    try:
        rev = _run(["git", "rev-parse", "HEAD"])
        dirty = bool(_run(["git", "status", "--porcelain"]))
    except Exception:
        rev, dirty = "unknown", True
    return {"revision": rev, "dirty": dirty}


def _blas_backend() -> str:
    try:
        cfg = np.__config__.show("dicts")  # type: ignore[call-arg]
        name = cfg.get("Build Dependencies", {}).get("blas", {}).get("name")
        if name:
            return str(name)
    except Exception:
        pass
    return "unknown"


def verify_freeze_and_adapters() -> dict[str, Any]:
    pi_info = compute_core_sha256(REPO_ROOT / "src" / "phase_i_core")
    if pi_info["core_sha256"] != FROZEN_PHASE_I_CORE_SHA256:
        raise RuntimeError(
            f"FREEZE VIOLATION: src/phase_i_core/ SHA is {pi_info['core_sha256']}, "
            f"expected {FROZEN_PHASE_I_CORE_SHA256}"
        )
    tr_info = compute_core_sha256(REPO_ROOT / "src" / "trained_core")
    if tr_info["core_sha256"] != FROZEN_TRAINED_CORE_SHA256:
        raise RuntimeError(
            f"HISTORICAL FREEZE VIOLATION: src/trained_core/ SHA is {tr_info['core_sha256']}, "
            f"expected {FROZEN_TRAINED_CORE_SHA256}"
        )
    gen_info = compute_core_sha256(REPO_ROOT / "src" / "general_core")
    if gen_info["core_sha256"] != FROZEN_GENERAL_CORE_SHA256:
        raise RuntimeError(
            f"HISTORICAL FREEZE VIOLATION: src/general_core/ SHA is {gen_info['core_sha256']}, "
            f"expected {FROZEN_GENERAL_CORE_SHA256}"
        )
    adapter_audits = [audit_adapter_file(p, max_loc=limit) for p, limit in ADAPTER_SPECS]
    failed = [a for a in adapter_audits if not a["passed"]]
    if failed:
        raise RuntimeError(f"ADAPTER AUDIT FAILED: {failed}")
    return {
        "phase_i_core_freeze": pi_info,
        "trained_core_freeze": tr_info,
        "general_core_freeze": gen_info,
        "core_freeze_verified": True,
        "adapter_audits": adapter_audits,
    }


def mask_hidden_door_lock(state: RelState) -> RelState:
    """`HiddenLockWrapper` inside runner: alias MiniGrid door `locked (2)` -> `closed (1)`."""
    new_disc: dict[int, dict[int, int]] = {}
    for eid, attrs in state.disc_attrs.items():
        if attrs.get(0) == MINIGRID_DOOR_CH0 and attrs.get(2) == MINIGRID_DOOR_LOCKED_CH2:
            dcopy = dict(attrs)
            dcopy[2] = MINIGRID_DOOR_CLOSED_CH2
            new_disc[eid] = dcopy
        else:
            new_disc[eid] = attrs
    return RelState(
        entities=state.entities,
        disc_attrs=new_disc,
        cont_attrs=state.cont_attrs,
        edges=state.edges,
        coord_fibers=state.coord_fibers,
        focal_entities=state.focal_entities,
        available_actions=state.available_actions,
        goal=state.goal,
        goal_satisfied=state.goal_satisfied,
        prompt_tokens=state.prompt_tokens,
    )


def _make_agent(arm: str, seed: int) -> PhaseICoreAgent:
    if arm in ("continual_full", "cold_start_full", "incompatible_curriculum_control"):
        return PhaseICoreAgent(PhaseICoreConfig(seed=seed))
    if arm == "continual_weights_only_no_vocab":
        return PhaseICoreAgent(
            PhaseICoreConfig(
                seed=seed,
                enable_v1_predicates=False,
                enable_v2_latents=False,
                enable_v3_skills=False,
            )
        )
    if arm == "no_latent_var_invention":
        return PhaseICoreAgent(PhaseICoreConfig(seed=seed, enable_v2_latents=False))
    if arm == "matched_simple_transition_baseline":
        return PhaseICoreAgent(PhaseICoreConfig(seed=seed, core_backend="simple_mlp"))
    if arm == "history_k_baseline":
        return PhaseICoreAgent(
            PhaseICoreConfig(seed=seed, enable_v2_latents=False, enable_history_k=True)
        )
    if arm == "untrained_random_weights_core":
        return PhaseICoreAgent(
            PhaseICoreConfig(
                seed=seed,
                freeze_weights=True,
                enable_v1_predicates=False,
                enable_v2_latents=False,
                enable_v3_skills=False,
            )
        )
    raise ValueError(f"Unknown arm: {arm}")


def _latency_summary(lats_ms: list[float]) -> dict[str, Any]:
    if not lats_ms:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
    arr = np.asarray(lats_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _roundtrip_audit(agent: PhaseICoreAgent) -> dict[str, Any]:
    blob = agent.export_persistent_state()
    sha1 = hashlib.sha256(blob).hexdigest()
    clone = PhaseICoreAgent(PhaseICoreConfig(seed=agent.config.seed + 999, core_backend=agent.config.core_backend))
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    return {
        "persistent_bytes": int(len(blob)),
        "budget_bytes": int(PERSISTENT_BUDGET_BYTES),
        "within_budget": bool(len(blob) < PERSISTENT_BUDGET_BYTES),
        "roundtrip_sha_exact": bool(sha1 == sha2),
        "sha256": sha1,
    }


def _amortized_costs(
    *,
    source_steps: int,
    source_wall_s: float,
    source_cpu_s: float,
    sleep_inv_s: float,
    target_steps: int,
    target_wall_s: float,
    target_cpu_s: float,
) -> dict[str, Any]:
    # Note: `source_wall_s` already encloses source-curriculum sleep/invention (`sleep_inv_s`),
    # so we disclose `source_online_wall_s` and `sleep_invention_wall_s` separately WITHOUT double-counting!
    out: dict[str, Any] = {
        "source_curriculum_steps": int(source_steps),
        "source_online_wall_s": round(max(0.0, float(source_wall_s) - float(sleep_inv_s)), 4),
        "sleep_invention_wall_s": round(float(sleep_inv_s), 4),
        "source_curriculum_wall_s": round(float(source_wall_s), 4),
        "source_curriculum_cpu_s": round(float(source_cpu_s), 4),
        "marginal_target_steps": int(target_steps),
        "marginal_target_wall_s": round(float(target_wall_s), 4),
        "marginal_target_cpu_s": round(float(target_cpu_s), 4),
        "by_Q": {},
    }
    for q in (1, 3, 5):
        out["by_Q"][str(q)] = {
            "total_steps": int(source_steps + q * target_steps),
            "per_target_steps": round((source_steps + q * target_steps) / float(q), 2),
            "total_wall_s": round(source_wall_s + q * target_wall_s, 4),
            "per_target_wall_s": round((source_wall_s + q * target_wall_s) / float(q), 4),
            "total_cpu_s": round(source_cpu_s + q * target_cpu_s, 4),
            "per_target_cpu_s": round((source_cpu_s + q * target_cpu_s) / float(q), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Tier A Runner
# ---------------------------------------------------------------------------


def _run_tier_a_curriculum(
    curriculum: str,
    arm: str,
    seed: int,
    *,
    recycled_ids: bool = False,
) -> dict[str, Any]:
    if curriculum == "C1":
        if arm == "incompatible_curriculum_control":
            sources, target = build_c1_incompat_stages()
        else:
            sources, target = build_c1_stages(recycled_ids=recycled_ids)
    elif curriculum == "C2":
        if arm == "incompatible_curriculum_control":
            sources, target = build_c2_incompat_stages()
        else:
            sources, target = build_c2_stages()
    else:
        raise ValueError(f"Unknown curriculum: {curriculum}")

    if arm in ("cold_start_full", "untrained_random_weights_core"):
        sources_to_run: list[StageSpec] = []
    else:
        sources_to_run = list(sources)

    agent = _make_agent(arm, seed)
    source_results: list[dict[str, Any]] = []
    src_wall0 = time.perf_counter()
    src_cpu0 = time.process_time()
    source_steps = 0
    for sp in sources_to_run:
        r_src = run_stage(agent, sp, seed=seed)
        source_steps += int(r_src["total_steps"])
        source_results.append(r_src)
    src_wall = time.perf_counter() - src_wall0
    src_cpu = time.process_time() - src_cpu0

    # Clear latency list before target to measure clean target P50 as well as overall P50
    all_lats_before = list(agent.compute_stats["step_latencies_ms"])
    sleep_before = float(agent.compute_stats["consolidation_time_s"] + agent.compute_stats["vocab_invention_time_s"])
    inf_before = int(agent.substrate.stats["inference_calls"])

    tgt_wall0 = time.perf_counter()
    tgt_cpu0 = time.process_time()
    tgt_res = run_stage(agent, target, seed=seed)
    tgt_wall = time.perf_counter() - tgt_wall0
    tgt_cpu = time.process_time() - tgt_cpu0

    tgt_lats = list(agent.compute_stats["step_latencies_ms"][len(all_lats_before) :])
    sleep_total = float(agent.compute_stats["consolidation_time_s"] + agent.compute_stats["vocab_invention_time_s"])
    inf_target = int(agent.substrate.stats["inference_calls"]) - inf_before

    # Measure real Anti-Minton WA* node-expansion branching ratio on an unrelated task (skills ON vs OFF)!
    minton_audit: dict[str, Any] | None = None
    if curriculum == "C1" and arm == "continual_full" and not recycled_ids:
        unrelated_skills = agent.skills.get_indexed_skills("edge_present", "UNRELATED_ROLE")
        # Clone trained agent, warm up primitive ops on an unrelated multi-step CyclicPaintWorld,
        # then measure exact WA* expansions on 6 held-out episodes using the SAME scrambler seed
        # (via `episode_offset=100` for disjoint episode layouts) with skills ON vs OFF!
        blob_src = agent.export_persistent_state()
        ag_warm = PhaseICoreAgent(PhaseICoreConfig(seed=seed + 777, core_backend=agent.config.core_backend))
        ag_warm.import_persistent_state(blob_src)
        warm_spec = StageSpec(
            "MintonUnrelatedWarm", CyclicPaintWorld, 4, 20, 911, world_kwargs=(("n_shades", 6), ("min_steps", 8))
        )
        run_stage(ag_warm, warm_spec, seed=seed + 777, episode_offset=0)
        blob_warm = ag_warm.export_persistent_state()

        eval_spec = StageSpec(
            "MintonUnrelatedEval", CyclicPaintWorld, 6, 20, 911, world_kwargs=(("n_shades", 6),)
        )
        ag_on = PhaseICoreAgent(PhaseICoreConfig(seed=seed + 778, core_backend=agent.config.core_backend))
        ag_on.import_persistent_state(blob_warm)
        ag_on.skills.enabled = True
        ag_on.set_frozen(True)
        e0_on = int(ag_on.planner.stats["total_expansions"])
        run_stage(ag_on, eval_spec, seed=seed + 777, episode_offset=100)
        exp_on = int(ag_on.planner.stats["total_expansions"]) - e0_on

        ag_off = PhaseICoreAgent(PhaseICoreConfig(seed=seed + 778, core_backend=agent.config.core_backend))
        ag_off.import_persistent_state(blob_warm)
        ag_off.skills.enabled = False
        ag_off.set_frozen(True)
        e0_off = int(ag_off.planner.stats["total_expansions"])
        run_stage(ag_off, eval_spec, seed=seed + 777, episode_offset=100)
        exp_off = int(ag_off.planner.stats["total_expansions"]) - e0_off

        b_ratio = round(float(exp_on) / float(max(1, exp_off)), 4)
        minton_audit = {
            "unrelated_indexed_skills": len(unrelated_skills),
            "expansions_skills_on": exp_on,
            "expansions_skills_off": exp_off,
            "branching_ratio": b_ratio,
            "passed": bool(exp_off > 0 and b_ratio <= 1.10 and len(unrelated_skills) == 0),
        }

    rt_audit = _roundtrip_audit(agent)
    vocab_dump = agent.dump_invented_vocabulary()
    amort = _amortized_costs(
        source_steps=source_steps,
        source_wall_s=src_wall,
        source_cpu_s=src_cpu,
        sleep_inv_s=sleep_before,
        target_steps=int(tgt_res["total_steps"]),
        target_wall_s=tgt_wall,
        target_cpu_s=tgt_cpu,
    )

    return {
        "curriculum": curriculum,
        "arm": arm,
        "recycled_ids": bool(recycled_ids),
        "sources": [
            {
                "stage": r["stage"],
                "episodes": r["episodes"],
                "overall_solve_rate": round(float(r["overall_solve_rate"]), 6),
                "late_solve_rate": round(float(r["late_solve_rate"]), 6),
                "total_steps": int(r["total_steps"]),
            }
            for r in source_results
        ],
        "target": {
            "stage": tgt_res["stage"],
            "episodes": int(tgt_res["episodes"]),
            "ep_solved": list(tgt_res["ep_solved"]),
            "ep_steps": list(tgt_res["ep_steps"]),
            "early_aulc_1_6": round(float(tgt_res["early_aulc_1_6"]), 6),
            "late_solve_rate": round(float(tgt_res["late_solve_rate"]), 6),
            "overall_solve_rate": round(float(tgt_res["overall_solve_rate"]), 6),
            "total_steps": int(tgt_res["total_steps"]),
            "steps_to_first_solve": int(tgt_res["steps_to_first_solve"]),
            "mean_expansions_per_solved": round(float(tgt_res["mean_expansions_per_solved"]), 4),
            "inference_calls": int(inf_target),
        },
        "minton_audit": minton_audit,
        "roundtrip_audit": rt_audit,
        "invented_vocabulary": vocab_dump,
        "_target_latencies_ms": tgt_lats,
        "_all_latencies_ms": list(agent.compute_stats["step_latencies_ms"]),
        "_amortization": amort,
        "_sleep_total_s": round(sleep_total, 4),
    }


# ---------------------------------------------------------------------------
# Tier B Stage Helpers (Persistent Agent, Zero `set_domain(...)` Calls!)
# ---------------------------------------------------------------------------


def _tier_b_clutrr_train_eval(
    agent: PhaseICoreAgent,
    seed: int,
    *,
    train: bool = True,
    adapter: ClutrrGraphAdapter | None = None,
) -> tuple[dict[str, Any], list[float]]:
    adapter = adapter if adapter is not None else ClutrrGraphAdapter()
    train_rows: list[dict[str, Any]] = []
    if train:
        for k_tr in (2, 3):
            train_rows.extend(adapter.load_split("train", k_values=(k_tr,), limit=500))
    test_rows: list[dict[str, Any]] = []
    for k_te in (3, 4, 5, 6):
        test_rows.extend(adapter.load_split("test", k_values=(k_te,), limit=50))
    all_rels = sorted(adapter.rel_to_id.values())

    rng = random.Random(seed)
    inf_before = int(agent.substrate.stats["inference_calls"])
    train_wall = 0.0
    n_rules = 0

    if train:
        for row in train_rows:
            qs, qd, tgt = int(row["query_src"]), int(row["query_dst"]), int(row["target_rel"])
            q_triples: list[tuple[int, int, int, bool]] = [(qs, tgt, qd, True)]
            wrong_rels = [r for r in all_rels if r != tgt]
            for wr in rng.sample(wrong_rels, min(6, len(wrong_rels))):
                q_triples.append((qs, wr, qd, False))
            agent.observe_relational_episode(row["edges"], q_triples, online_update=False)
        t0 = time.perf_counter()
        tr_info = agent.consolidate_relational_and_discover(steps=65, lr=0.025)
        train_wall = time.perf_counter() - t0
        n_rules = int(tr_info.get("n_rules", 0))

    lats_ms: list[float] = []
    by_k: dict[int, list[int]] = {}
    for row in test_rows:
        t0 = time.perf_counter()
        pred = agent.predict_relational_query(row["edges"], row["query_src"], row["query_dst"], all_rels)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        by_k.setdefault(int(row["k"]), []).append(1 if pred == row["target_rel"] else 0)

    all_hits = [h for hs in by_k.values() for h in hs]
    k56_hits = by_k.get(5, []) + by_k.get(6, [])
    return (
        {
            "accuracy_k3_to_k6": round(sum(all_hits) / max(1, len(all_hits)), 6),
            "accuracy_k5_k6": round(sum(k56_hits) / max(1, len(k56_hits)), 6),
            "per_k_accuracy": {str(k): round(sum(v) / max(1, len(v)), 6) for k, v in sorted(by_k.items())},
            "n_train": len(train_rows),
            "n_eval": len(all_hits),
            "n_compose_rules": n_rules,
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf_before,
            "train_wall_s": round(train_wall, 4),
        },
        lats_ms,
    )


def _tier_b_alchemycraft(
    agent: PhaseICoreAgent,
    seed: int,
    *,
    n_episodes: int = 10,
    max_steps: int = 30,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], list[float]]:
    lats_ms: list[float] = []
    solved_flags: list[int] = []
    total_steps = 0
    inf_before = int(agent.substrate.stats["inference_calls"])
    for ep in range(n_episodes):
        agent.episode_reset()
        env = AlchemyCraftEnv(seed=seed * 1000 + seed_offset + ep)
        adapter = AlienH1aAdapter(env)
        s = adapter.reset(clobber_start=(ep % 2 == 1))
        solved = False
        for step in range(max_steps):
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=max_steps - step)
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            ns, r, d = adapter.step(act)
            agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            s = ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)
    half = n_episodes // 2
    return (
        {
            "n_episodes": n_episodes,
            "ep_solved": solved_flags,
            "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
            "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
            "total_steps": total_steps,
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf_before,
        },
        lats_ms,
    )


def _tier_b_boxpush(
    agent: PhaseICoreAgent,
    seed: int,
    *,
    n_episodes: int = 10,
    max_steps: int = 40,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], list[float]]:
    lats_ms: list[float] = []
    solved_flags: list[int] = []
    total_steps = 0
    inf_before = int(agent.substrate.stats["inference_calls"])
    for ep in range(n_episodes):
        agent.episode_reset()
        env = BoxPushEnv(seed=seed * 1000 + seed_offset + ep, size=6)
        adapter = AlienH1aAdapter(env)
        s = adapter.reset()
        solved = False
        for step in range(max_steps):
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=max_steps - step)
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            ns, r, d = adapter.step(act)
            agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            s = ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)
    half = n_episodes // 2
    return (
        {
            "n_episodes": n_episodes,
            "ep_solved": solved_flags,
            "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
            "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
            "total_steps": total_steps,
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf_before,
        },
        lats_ms,
    )


def _tier_b_babyai(
    agent: PhaseICoreAgent,
    seed: int,
    *,
    level_name: str,
    mode: str,
    n_episodes: int = 12,
    max_steps: int = 60,
    hidden_lock: bool = False,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], list[float]]:
    vocab: dict[str, int] = {}
    base_adapter = BabyAIAdapter(level_name, mode=mode, n_actions=6, vocab=vocab)
    adapter: Any = HiddenDeadboltWrapper(base_adapter) if hidden_lock else base_adapter
    lats_ms: list[float] = []
    solved_flags: list[int] = []
    total_steps = 0
    steps_to_first_solve: int | None = None
    inf_before = int(agent.substrate.stats["inference_calls"])
    try:
        for ep in range(n_episodes):
            agent.episode_reset()
            s = adapter.reset(seed=seed * 1000 + seed_offset + ep)
            solved = False
            for step in range(max_steps):
                t0 = time.perf_counter()
                act = agent.select_action(s, remaining_steps=max_steps - step)
                lats_ms.append((time.perf_counter() - t0) * 1000.0)
                ns, r, d = adapter.step(act)
                agent.observe(s, act, ns, reward=r, done=d)
                total_steps += 1
                s = ns
                if d:
                    solved = r > 0.0
                    if solved and steps_to_first_solve is None:
                        steps_to_first_solve = total_steps
                    break
            solved_flags.append(1 if solved else 0)
    finally:
        adapter.close()
    half = n_episodes // 2
    early_k = min(4, n_episodes)
    return (
        {
            "level": level_name,
            "mode": mode,
            "hidden_lock": bool(hidden_lock),
            "n_episodes": n_episodes,
            "ep_solved": solved_flags,
            "early_solve_1_4": round(sum(solved_flags[:early_k]) / max(1, early_k), 6),
            "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
            "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
            "total_steps": total_steps,
            "steps_to_first_solve": int(steps_to_first_solve) if steps_to_first_solve is not None else int(n_episodes * max_steps),
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf_before,
        },
        lats_ms,
    )


def _tier_b_symbolic_alchemy(
    agent: PhaseICoreAgent,
    seed: int,
    *,
    n_episodes: int = 6,
    num_trials: int = 10,
    compute_oracle: bool = False,
) -> tuple[dict[str, Any], list[float]]:
    lats_ms: list[float] = []
    ep_rewards: list[float] = []
    oracle_rewards: list[float] = []
    total_steps = 0
    inf_before = int(agent.substrate.stats["inference_calls"])

    for ep in range(n_episodes):
        agent.episode_reset()
        ep_seed = seed * 1000 + ep
        session = G2E.OfficialSymbolicAlchemySession(seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20)
        adapter = SymbolicAlchemyAdapter(session)
        if ep >= 2 and compute_oracle:
            oracle_rewards.append(
                float(G2E.eval_official_alchemy_exact_oracle(seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20))
            )
        ep_rew = 0.0
        while not session.done():
            obs = session.current_obs()
            rem_trials = max(1, num_trials - obs.trial_number)
            rem_steps = max(1, obs.max_steps_per_trial - obs.steps_this_trial)
            s = adapter.current_state()
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=rem_steps, remaining_trials_in_episode=rem_trials)
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            ns, r, d = adapter.step(act)
            agent.observe(s, act, ns, reward=r, done=d)
            ep_rew += r
            total_steps += 1
        ep_rewards.append(round(float(ep_rew), 4))

    eval_rews = ep_rewards[2:]
    early_rews = ep_rewards[:2]
    mean_eval = sum(eval_rews) / max(1, len(eval_rews))
    mean_oracle = sum(oracle_rewards) / max(1, len(oracle_rewards)) if oracle_rewards else None
    return (
        {
            "n_episodes": n_episodes,
            "ep_rewards": ep_rewards,
            "mean_reward_early_1_2": round(sum(early_rews) / max(1, len(early_rews)), 6),
            "mean_reward_eval_3_6": round(mean_eval, 6),
            "mean_reward_all": round(sum(ep_rewards) / max(1, len(ep_rewards)), 6),
            "oracle_mean_reward": round(mean_oracle, 6) if mean_oracle is not None else None,
            "oracle_ratio": round(mean_eval / mean_oracle, 6) if (mean_oracle and mean_oracle > 1e-9) else None,
            "total_steps": total_steps,
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf_before,
        },
        lats_ms,
    )


def _run_tier_b_continual_stream(arm: str, seed: int) -> dict[str, Any]:
    """Run ONE persistent `PhaseICoreAgent` sequentially across Stage B1 -> B2 -> B3 -> B4 -> B5a-d -> B6!"""
    agent = _make_agent(arm, seed)
    stages: dict[str, Any] = {}
    stage_lats: dict[str, list[float]] = {}
    stage_wall_s: dict[str, float] = {}

    # Stage B1: CLUTRR (reuse single ClutrrGraphAdapter in Stage B6 to preserve relation-ID table!)
    clutrr_adapter = ClutrrGraphAdapter()
    t0 = time.perf_counter()
    stages["B1_clutrr"], stage_lats["B1_clutrr"] = _tier_b_clutrr_train_eval(
        agent, seed, train=True, adapter=clutrr_adapter
    )
    stage_wall_s["B1_clutrr"] = round(time.perf_counter() - t0, 4)

    # Stage B2: Alien-AlchemyCraft (10 eps)
    t0 = time.perf_counter()
    stages["B2_alchemycraft"], stage_lats["B2_alchemycraft"] = _tier_b_alchemycraft(agent, seed, n_episodes=10)
    stage_wall_s["B2_alchemycraft"] = round(time.perf_counter() - t0, 4)

    # Stage B3: MiniGrid-Unlock (10 eps)
    t0 = time.perf_counter()
    stages["B3_unlock"], stage_lats["B3_unlock"] = _tier_b_babyai(
        agent, seed, level_name="MiniGrid-Unlock-v0", mode="structural", n_episodes=10, max_steps=60
    )
    stage_wall_s["B3_unlock"] = round(time.perf_counter() - t0, 4)

    # Stage B4: Alien-BoxPush (10 eps)
    t0 = time.perf_counter()
    stages["B4_boxpush"], stage_lats["B4_boxpush"] = _tier_b_boxpush(agent, seed, n_episodes=10)
    stage_wall_s["B4_boxpush"] = round(time.perf_counter() - t0, 4)

    # Stage B5a: Clean MiniGrid-DoorKey-5x5 (12 eps)
    t0 = time.perf_counter()
    stages["B5a_doorkey_5x5"], stage_lats["B5a_doorkey_5x5"] = _tier_b_babyai(
        agent, seed, level_name="MiniGrid-DoorKey-5x5-v0", mode="structural", n_episodes=12, max_steps=60, hidden_lock=False
    )
    stage_wall_s["B5a_doorkey_5x5"] = round(time.perf_counter() - t0, 4)

    # Stage B5b: HiddenLock-DoorKey-5x5 (12 eps, door locked aliased -> closed, disjoint seed offset!)
    t0 = time.perf_counter()
    stages["B5b_hiddenlock_doorkey_5x5"], stage_lats["B5b_hiddenlock_doorkey_5x5"] = _tier_b_babyai(
        agent,
        seed,
        level_name="MiniGrid-DoorKey-5x5-v0",
        mode="structural",
        n_episodes=12,
        max_steps=60,
        hidden_lock=True,
        seed_offset=200,
    )
    stage_wall_s["B5b_hiddenlock_doorkey_5x5"] = round(time.perf_counter() - t0, 4)

    # Stage B5c: BabyAI-PickupLoc (16 eps)
    t0 = time.perf_counter()
    stages["B5c_pickup_loc"], stage_lats["B5c_pickup_loc"] = _tier_b_babyai(
        agent, seed, level_name="BabyAI-PickupLoc-v0", mode="prompt", n_episodes=16, max_steps=60
    )
    stage_wall_s["B5c_pickup_loc"] = round(time.perf_counter() - t0, 4)

    # Stage B5d: Official SymbolicAlchemy (6 eps x 10 trials)
    t0 = time.perf_counter()
    stages["B5d_symbolic_alchemy"], stage_lats["B5d_symbolic_alchemy"] = _tier_b_symbolic_alchemy(
        agent, seed, n_episodes=6, num_trials=10, compute_oracle=(arm == "continual_full")
    )
    stage_wall_s["B5d_symbolic_alchemy"] = round(time.perf_counter() - t0, 4)

    # Persistent PI01 round-trip audit after full B1-B5 sequential stream
    rt_audit = _roundtrip_audit(agent)
    vocab_dump = agent.dump_invented_vocabulary()

    # Stage B6: Frozen Post-Stream Backward Retention Audit (freeze weights & vocabulary!)
    t0 = time.perf_counter()
    agent.set_frozen(True)
    b6_clutrr, lats_b6_c = _tier_b_clutrr_train_eval(agent, seed, train=False, adapter=clutrr_adapter)
    b6_alc, lats_b6_a = _tier_b_alchemycraft(agent, seed, n_episodes=4, seed_offset=500)
    b6_unl, lats_b6_u = _tier_b_babyai(
        agent, seed, level_name="MiniGrid-Unlock-v0", mode="structural", n_episodes=4, max_steps=60, seed_offset=500
    )
    b6_box, lats_b6_b = _tier_b_boxpush(agent, seed, n_episodes=4, seed_offset=500)
    stage_wall_s["B6_retention"] = round(time.perf_counter() - t0, 4)
    stage_lats["B6_retention"] = lats_b6_c + lats_b6_a + lats_b6_u + lats_b6_b

    def _ratio(post: float, pre: float) -> float | None:
        if pre <= 1e-9:
            return None
        return round(float(post / pre), 6)

    stages["B6_retention"] = {
        "clutrr": {
            "post_accuracy": b6_clutrr["accuracy_k3_to_k6"],
            "stage_end_accuracy": stages["B1_clutrr"]["accuracy_k3_to_k6"],
            "retention_ratio": _ratio(b6_clutrr["accuracy_k3_to_k6"], stages["B1_clutrr"]["accuracy_k3_to_k6"]),
        },
        "alchemycraft": {
            "post_solve_rate": b6_alc["solve_rate_all"],
            "stage_end_solve_rate": stages["B2_alchemycraft"]["solve_rate_late"],
            "retention_ratio": _ratio(b6_alc["solve_rate_all"], stages["B2_alchemycraft"]["solve_rate_late"]),
        },
        "unlock": {
            "post_solve_rate": b6_unl["solve_rate_all"],
            "stage_end_solve_rate": stages["B3_unlock"]["solve_rate_late"],
            "retention_ratio": _ratio(b6_unl["solve_rate_all"], stages["B3_unlock"]["solve_rate_late"]),
        },
        "boxpush": {
            "post_solve_rate": b6_box["solve_rate_all"],
            "stage_end_solve_rate": stages["B4_boxpush"]["solve_rate_late"],
            "retention_ratio": _ratio(b6_box["solve_rate_all"], stages["B4_boxpush"]["solve_rate_late"]),
        },
    }

    return {
        "arm": arm,
        "stages": stages,
        "roundtrip_audit": rt_audit,
        "invented_vocabulary": vocab_dump,
        "_stage_latencies_ms": stage_lats,
        "_stage_wall_s": stage_wall_s,
    }


def _run_tier_b_cold_target(target_key: str, arm: str, seed: int) -> dict[str, Any]:
    """Run a single Tier B Target B5 task from scratch (`cold_start_full`, `no_v2`, `history_k`)."""
    agent = _make_agent(arm, seed)
    t0 = time.perf_counter()
    if target_key == "B5a_doorkey_5x5":
        res, lats = _tier_b_babyai(
            agent, seed, level_name="MiniGrid-DoorKey-5x5-v0", mode="structural", n_episodes=12, max_steps=60, hidden_lock=False
        )
    elif target_key == "B5b_hiddenlock_doorkey_5x5":
        res, lats = _tier_b_babyai(
            agent,
            seed,
            level_name="MiniGrid-DoorKey-5x5-v0",
            mode="structural",
            n_episodes=12,
            max_steps=60,
            hidden_lock=True,
            seed_offset=200,
        )
    elif target_key == "B5c_pickup_loc":
        res, lats = _tier_b_babyai(
            agent, seed, level_name="BabyAI-PickupLoc-v0", mode="prompt", n_episodes=16, max_steps=60
        )
    elif target_key == "B5d_symbolic_alchemy":
        res, lats = _tier_b_symbolic_alchemy(agent, seed, n_episodes=6, num_trials=10, compute_oracle=False)
    else:
        raise ValueError(f"Unknown Tier B cold target: {target_key}")
    wall_s = round(time.perf_counter() - t0, 4)
    return {
        "target_key": target_key,
        "arm": arm,
        "result": res,
        "roundtrip_audit": _roundtrip_audit(agent),
        "_latencies_ms": lats,
        "_wall_s": wall_s,
    }


# ---------------------------------------------------------------------------
# Multiprocessing Worker Dispatcher
# ---------------------------------------------------------------------------


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    tag, spec = job
    kind = spec["kind"]
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    if kind == "tier_a":
        res = _run_tier_a_curriculum(
            spec["curriculum"],
            spec["arm"],
            spec["seed"],
            recycled_ids=bool(spec.get("recycled_ids", False)),
        )
        summary = f"early={res['target']['early_aulc_1_6']:.3f} late={res['target']['late_solve_rate']:.3f} steps1={res['target']['steps_to_first_solve']}"
    elif kind == "tier_b_stream":
        res = _run_tier_b_continual_stream(spec["arm"], spec["seed"])
        st = res["stages"]
        summary = (
            f"clutrr={st['B1_clutrr']['accuracy_k3_to_k6']:.3f} "
            f"dk={st['B5a_doorkey_5x5']['solve_rate_late']:.2f} "
            f"hdk={st['B5b_hiddenlock_doorkey_5x5']['solve_rate_late']:.2f} "
            f"alc={st['B5d_symbolic_alchemy']['mean_reward_eval_3_6']:.1f}"
        )
    elif kind == "tier_b_cold":
        res = _run_tier_b_cold_target(spec["target_key"], spec["arm"], spec["seed"])
        r = res["result"]
        summary = f"late={r.get('solve_rate_late', r.get('mean_reward_eval_3_6'))}"
    else:
        raise ValueError(f"Unknown job kind: {kind}")

    w_s = round(time.perf_counter() - t_w0, 4)
    c_s = round(time.process_time() - t_c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summary} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def _strip_runtime(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Pass-Bar Evaluator (§5 of `docs/phase-i1-design.md`)
# ---------------------------------------------------------------------------


def _evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    c1 = sci["tier_a"]["C1"]
    c2 = sci["tier_a"]["C2"]
    c1_rec = sci["tier_a"]["C1_recycled_ids"]
    tb_full = sci["tier_b"]["continual_full"]["stages"]
    tb_mlp = sci["tier_b"]["matched_simple_transition_baseline"]["stages"]
    tb_unt = sci["tier_b"]["untrained_random_weights_core"]["stages"]
    tb_cold = sci["tier_b"]["cold_start_targets"]

    checks: dict[str, Any] = {}

    # 1. Tier A C1 & C2 transfer, steps_to_first_solve, late solve & no_v2 inadequacy
    for cname, cd in (("C1", c1), ("C2", c2)):
        cf = cd["continual_full"]["target"]
        cs = cd["cold_start_full"]["target"]
        nw = cd["continual_weights_only_no_vocab"]["target"]
        ic = cd["incompatible_curriculum_control"]["target"]
        nv2 = cd["no_latent_var_invention"]["target"]
        unt = cd["untrained_random_weights_core"]["target"]

        d_cold = round(cf["early_aulc_1_6"] - cs["early_aulc_1_6"], 4)
        d_novoc = round(cf["early_aulc_1_6"] - nw["early_aulc_1_6"], 4)
        d_incomp = round(cf["early_aulc_1_6"] - ic["early_aulc_1_6"], 4)
        ratio_cold = round(cs["steps_to_first_solve"] / max(1.0, float(cf["steps_to_first_solve"])), 3)
        ratio_incomp = round(ic["steps_to_first_solve"] / max(1.0, float(cf["steps_to_first_solve"])), 3)

        checks[f"tier_a_{cname}_early_aulc_beats_controls_by_0_25"] = {
            "passed": bool(d_cold >= 0.25 and d_novoc >= 0.25 and d_incomp >= 0.25),
            "continual_full": cf["early_aulc_1_6"],
            "delta_vs_cold": d_cold,
            "delta_vs_no_vocab": d_novoc,
            "delta_vs_incompat": d_incomp,
        }
        checks[f"tier_a_{cname}_steps_to_first_solve_2x"] = {
            "passed": bool(ratio_cold >= 2.0 and ratio_incomp >= 2.0),
            "continual_full_steps1": cf["steps_to_first_solve"],
            "cold_start_steps1": cs["steps_to_first_solve"],
            "incompat_steps1": ic["steps_to_first_solve"],
            "ratio_vs_cold": ratio_cold,
            "ratio_vs_incompat": ratio_incomp,
        }
        checks[f"tier_a_{cname}_late_ge_0_75_and_no_v2_le_0_35"] = {
            "passed": bool(cf["late_solve_rate"] >= 0.75 and nv2["late_solve_rate"] <= 0.35),
            "continual_full_late": cf["late_solve_rate"],
            "no_v2_late": nv2["late_solve_rate"],
        }
        checks[f"tier_a_{cname}_untrained_collapse_and_inference"] = {
            "passed": bool((cf["late_solve_rate"] - unt["late_solve_rate"]) >= 0.40 and unt["inference_calls"] > 0),
            "delta": round(cf["late_solve_rate"] - unt["late_solve_rate"], 4),
            "untrained_late": unt["late_solve_rate"],
            "untrained_inference_calls": unt["inference_calls"],
        }

    # 2. Tier B CLUTRR, views3 vs simple_mlp, DoorKey/HiddenLock acquisition & late solves, Stage B6 retention
    cl_full = tb_full["B1_clutrr"]
    cl_mlp = tb_mlp["B1_clutrr"]
    checks["tier_b_clutrr_ge_0_85_and_views3_beats_mlp_k56"] = {
        "passed": bool(cl_full["accuracy_k3_to_k6"] >= 0.85 and cl_full["accuracy_k5_k6"] > cl_mlp["accuracy_k5_k6"]),
        "views3_k3_to_k6": cl_full["accuracy_k3_to_k6"],
        "views3_k5_k6": cl_full["accuracy_k5_k6"],
        "simple_mlp_k3_to_k6": cl_mlp["accuracy_k3_to_k6"],
        "simple_mlp_k5_k6": cl_mlp["accuracy_k5_k6"],
    }

    dk_early_delta = round(
        tb_full["B5a_doorkey_5x5"]["early_solve_1_4"] - tb_cold["B5a_doorkey_5x5"]["result"]["early_solve_1_4"], 4
    )
    hdk_early_delta = round(
        tb_full["B5b_hiddenlock_doorkey_5x5"]["early_solve_1_4"]
        - tb_cold["B5b_hiddenlock_doorkey_5x5"]["result"]["early_solve_1_4"],
        4,
    )
    checks["tier_b_doorkey_and_hiddenlock_acquisition"] = {
        "passed": bool(
            dk_early_delta >= 0.20
            and hdk_early_delta >= 0.20
            and tb_full["B5a_doorkey_5x5"]["solve_rate_late"] >= 0.70
            and tb_full["B5b_hiddenlock_doorkey_5x5"]["solve_rate_late"] >= 0.70
        ),
        "doorkey_early_delta": dk_early_delta,
        "doorkey_late": tb_full["B5a_doorkey_5x5"]["solve_rate_late"],
        "hiddenlock_early_delta": hdk_early_delta,
        "hiddenlock_late": tb_full["B5b_hiddenlock_doorkey_5x5"]["solve_rate_late"],
    }
    checks["tier_b_external_competence_bars"] = {
        "passed": bool(
            tb_full["B2_alchemycraft"]["solve_rate_late"] >= 0.70
            and tb_full["B3_unlock"]["solve_rate_late"] >= 0.70
            and tb_full["B4_boxpush"]["solve_rate_late"] >= 0.60
            and tb_full["B5c_pickup_loc"]["solve_rate_late"] >= 0.60
            and tb_full["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"] >= 165.0
        ),
        "alchemycraft_late": tb_full["B2_alchemycraft"]["solve_rate_late"],
        "unlock_late": tb_full["B3_unlock"]["solve_rate_late"],
        "boxpush_late": tb_full["B4_boxpush"]["solve_rate_late"],
        "pickup_loc_late": tb_full["B5c_pickup_loc"]["solve_rate_late"],
        "symbolic_alchemy_eval": tb_full["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"],
    }

    b6 = tb_full["B6_retention"]
    b6_ratios = {k: v["retention_ratio"] for k, v in b6.items()}
    checks["tier_b_stage_b6_retention_ge_0_90"] = {
        "passed": all(r is not None and r >= 0.90 for r in b6_ratios.values()),
        "ratios": b6_ratios,
    }

    # 3. Anti-Minton, C1_recycled_ids, P50 latency, PI01 footprint & roundtrip, untrained inference
    minton = c1["continual_full"]["minton_audit"]
    checks["anti_minton_le_1_10x"] = {
        "passed": bool(minton is not None and minton.get("passed", False) and minton["branching_ratio"] <= 1.10),
        "branching_ratio": minton["branching_ratio"] if minton else None,
        "expansions_skills_on": minton.get("expansions_skills_on") if minton else None,
        "expansions_skills_off": minton.get("expansions_skills_off") if minton else None,
    }
    c1_late = c1["continual_full"]["target"]["late_solve_rate"]
    c1_rec_late = c1_rec["target"]["late_solve_rate"]
    rec_ratio = round(c1_rec_late / max(1e-9, c1_late), 4) if c1_late > 0 else 0.0
    checks["c1_recycled_ids_retention_ge_0_90"] = {
        "passed": bool(rec_ratio >= 0.90),
        "c1_late": c1_late,
        "c1_recycled_late": c1_rec_late,
        "retention_ratio": rec_ratio,
    }

    all_p50s: dict[str, float] = {}
    for k, v in rt["latencies_ms"].items():
        if isinstance(v, dict) and v.get("p50_ms") is not None:
            all_p50s[k] = float(v["p50_ms"])
    max_p50 = max(all_p50s.values()) if all_p50s else 0.0
    checks["p50_latency_le_8_0_ms"] = {
        "passed": bool(max_p50 <= 8.0),
        "max_p50_ms": round(max_p50, 4),
    }

    # Full-suite PI01 budget & exact roundtrip SHA audit across ALL Tier A & Tier B runs!
    all_rt_audits: dict[str, dict[str, Any]] = {}
    for curr_k in ("C1", "C2"):
        for arm_k, arm_v in sci["tier_a"][curr_k].items():
            if isinstance(arm_v, dict) and "roundtrip_audit" in arm_v:
                all_rt_audits[f"tier_a/{curr_k}/{arm_k}"] = arm_v["roundtrip_audit"]
    if "roundtrip_audit" in c1_rec:
        all_rt_audits["tier_a/C1_recycled_ids/continual_full"] = c1_rec["roundtrip_audit"]
    for tb_k in ("continual_full", "matched_simple_transition_baseline", "untrained_random_weights_core"):
        all_rt_audits[f"tier_b/stream/{tb_k}"] = sci["tier_b"][tb_k]["roundtrip_audit"]
    for tk, tv in sci["tier_b"]["cold_start_targets"].items():
        all_rt_audits[f"tier_b/cold/{tk}"] = tv["roundtrip_audit"]
    for hk, hv in sci["tier_b"]["hiddenlock_controls"].items():
        all_rt_audits[f"tier_b/hiddenlock/{hk}"] = hv["roundtrip_audit"]

    failed_rt = [
        k for k, a in sorted(all_rt_audits.items())
        if not (a.get("within_budget") and a.get("roundtrip_sha_exact"))
    ]
    rt_full = sci["tier_b"]["continual_full"]["roundtrip_audit"]
    rt_mlp = sci["tier_b"]["matched_simple_transition_baseline"]["roundtrip_audit"]
    checks["pi01_budget_and_roundtrip_sha_exact"] = {
        "passed": bool(len(all_rt_audits) > 0 and not failed_rt),
        "n_audited_runs": len(all_rt_audits),
        "max_persistent_bytes": max(int(a["persistent_bytes"]) for a in all_rt_audits.values()),
        "failed_runs": failed_rt,
        "views3_bytes": rt_full["persistent_bytes"],
        "views3_sha_exact": rt_full["roundtrip_sha_exact"],
        "simple_mlp_bytes": rt_mlp["persistent_bytes"],
        "simple_mlp_sha_exact": rt_mlp["roundtrip_sha_exact"],
    }

    unt_inf_all_pos = all(
        int(st.get("inference_calls", 0)) > 0
        for st_name, st in tb_unt.items()
        if st_name != "B6_retention"
    )
    checks["tier_b_untrained_inference_gt_0_all_tracks"] = {
        "passed": bool(unt_inf_all_pos),
        "by_stage": {
            st_name: int(st.get("inference_calls", 0))
            for st_name, st in tb_unt.items()
            if st_name != "B6_retention"
        },
    }

    return {
        "all_passed": all(c["passed"] for c in checks.values()),
        "passed_count": sum(1 for c in checks.values() if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Per-Seed Orchestration
# ---------------------------------------------------------------------------


def run_seed(seed: int, *, workers: int = 3) -> tuple[dict[str, Any], dict[str, Any]]:
    t_wall0 = time.perf_counter()
    t_parent_cpu0 = time.process_time()

    tier_a_arms = (
        "continual_full",
        "continual_weights_only_no_vocab",
        "incompatible_curriculum_control",
        "cold_start_full",
        "no_latent_var_invention",
        "matched_simple_transition_baseline",
        "history_k_baseline",
        "untrained_random_weights_core",
    )

    jobs: list[tuple[str, dict[str, Any]]] = []
    # Tier B continual streams first (longest jobs start immediately!)
    for arm in ("continual_full", "matched_simple_transition_baseline", "untrained_random_weights_core"):
        jobs.append((f"tier_b/stream/{arm}", {"kind": "tier_b_stream", "arm": arm, "seed": seed}))

    # Tier B cold-start & HiddenLock controls
    for tk in ("B5a_doorkey_5x5", "B5b_hiddenlock_doorkey_5x5", "B5c_pickup_loc", "B5d_symbolic_alchemy"):
        jobs.append((f"tier_b/cold/{tk}", {"kind": "tier_b_cold", "target_key": tk, "arm": "cold_start_full", "seed": seed}))
    jobs.append(("tier_b/hdk_no_v2", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "no_latent_var_invention", "seed": seed}))
    jobs.append(("tier_b/hdk_history_k", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "history_k_baseline", "seed": seed}))

    # Tier A C1, C1_recycled_ids, C2 across all 8 arms
    for curr in ("C1", "C2"):
        for arm in tier_a_arms:
            jobs.append((f"tier_a/{curr}/{arm}", {"kind": "tier_a", "curriculum": curr, "arm": arm, "seed": seed}))
    jobs.append(("tier_a/C1_recycled_ids/continual_full", {"kind": "tier_a", "curriculum": "C1", "arm": "continual_full", "seed": seed, "recycled_ids": True}))

    print(f"\nRunning Phase I.1 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            raw_out = list(ex.map(_run_job, jobs))
    else:
        raw_out = [_run_job(j) for j in jobs]

    res_map: dict[str, dict[str, Any]] = {}
    rt: dict[str, Any] = {
        "seed": seed,
        "workers": int(workers),
        "phase_wall_s": {},
        "phase_cpu_s": {},
        "latencies_ms": {},
        "amortization": {},
    }
    agg_worker_cpu = 0.0
    max_worker_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    for tag, res, w_s, c_s, rss in raw_out:
        res_map[tag] = res
        rt["phase_wall_s"][tag] = w_s
        rt["phase_cpu_s"][tag] = c_s
        agg_worker_cpu += c_s
        max_worker_rss = max(max_worker_rss, rss)
        if "_target_latencies_ms" in res:
            rt["latencies_ms"][tag] = _latency_summary(res["_target_latencies_ms"])
        elif "_latencies_ms" in res:
            rt["latencies_ms"][tag] = _latency_summary(res["_latencies_ms"])
        elif "_stage_latencies_ms" in res:
            for st_k, llist in res["_stage_latencies_ms"].items():
                rt["latencies_ms"][f"{tag}/{st_k}"] = _latency_summary(llist)
        if "_amortization" in res:
            rt["amortization"][tag] = res["_amortization"]

    sci: dict[str, Any] = {
        "seed": seed,
        "tier_a": {
            "C1": {arm: _strip_runtime(res_map[f"tier_a/C1/{arm}"]) for arm in tier_a_arms},
            "C1_recycled_ids": _strip_runtime(res_map["tier_a/C1_recycled_ids/continual_full"]),
            "C2": {arm: _strip_runtime(res_map[f"tier_a/C2/{arm}"]) for arm in tier_a_arms},
        },
        "tier_b": {
            "continual_full": _strip_runtime(res_map["tier_b/stream/continual_full"]),
            "matched_simple_transition_baseline": _strip_runtime(res_map["tier_b/stream/matched_simple_transition_baseline"]),
            "untrained_random_weights_core": _strip_runtime(res_map["tier_b/stream/untrained_random_weights_core"]),
            "cold_start_targets": {
                tk: _strip_runtime(res_map[f"tier_b/cold/{tk}"])
                for tk in ("B5a_doorkey_5x5", "B5b_hiddenlock_doorkey_5x5", "B5c_pickup_loc", "B5d_symbolic_alchemy")
            },
            "hiddenlock_controls": {
                "no_latent_var_invention": _strip_runtime(res_map["tier_b/hdk_no_v2"]),
                "history_k_baseline": _strip_runtime(res_map["tier_b/hdk_history_k"]),
            },
        },
        "invented_vocabulary_dumps": {
            "C1_continual_full": res_map["tier_a/C1/continual_full"]["invented_vocabulary"],
            "C2_continual_full": res_map["tier_a/C2/continual_full"]["invented_vocabulary"],
            "TierB_continual_full": res_map["tier_b/stream/continual_full"]["invented_vocabulary"],
        },
    }
    sci["pass_bars"] = _evaluate_pass_bars(sci, rt)

    rt["wall_seconds"] = round(time.perf_counter() - t_wall0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - t_parent_cpu0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg_worker_cpu, 4)
    rt["max_worker_peak_rss_kb"] = max_worker_rss
    return sci, rt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase I.1 Frozen-Core Continual Evaluation Runner")
    parser.add_argument("--mode", choices=("smoke", "confirm"), default="smoke")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    t_start = time.perf_counter()
    git_start = _git_info()
    audit = verify_freeze_and_adapters()
    seeds = SMOKE_SEEDS if args.mode == "smoke" else CONFIRM_SEEDS
    n_workers = max(1, min(3, int(args.workers))) if args.workers > 0 else 1

    results = [run_seed(s, workers=n_workers) for s in seeds]
    sci_by_seed = {s["seed"]: s for s, _ in results}
    rt_by_seed = {r["seed"]: r for _, r in results}

    scientific_payload = {
        "contract": "docs/phase-i1-v5-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "phase_i_core_sha256": audit["phase_i_core_freeze"]["core_sha256"],
        "trained_core_sha256": audit["trained_core_freeze"]["core_sha256"],
        "general_core_sha256": audit["general_core_freeze"]["core_sha256"],
        "core_freeze_verified": audit["core_freeze_verified"],
        "adapter_audits": audit["adapter_audits"],
        "per_seed": sci_by_seed,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sci_path = reports_dir / f"phase-i1-v5-{args.mode}.json.gz"
    rt_path = reports_dir / f"phase-i1-v5-{args.mode}-runtime.json"

    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(scientific_payload, sort_keys=True, indent=2).encode("utf-8"))

    runtime_payload = {
        "contract": "docs/phase-i1-v5-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "git_at_start": git_start,
        "git_at_end": _git_info(),
        "phase_i_core_sha256": audit["phase_i_core_freeze"]["core_sha256"],
        "trained_core_sha256": audit["trained_core_freeze"]["core_sha256"],
        "general_core_sha256": audit["general_core_freeze"]["core_sha256"],
        "command": " ".join(sys.argv),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "blas_backend": _blas_backend(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workers": n_workers,
        "torch_num_threads_per_worker": torch.get_num_threads(),
        "dtype": "float32",
        "total_wall_seconds": round(time.perf_counter() - t_start, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "max_worker_peak_rss_kb": max(r["max_worker_peak_rss_kb"] for _, r in results),
        "peak_rss_units": "KiB (Linux getrusage RUSAGE_SELF per worker max)",
        "per_seed": rt_by_seed,
    }
    rt_path.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2), encoding="utf-8")

    print(f"\nWrote deterministic scientific receipt: {sci_path} ({sci_path.stat().st_size} B)")
    print(f"Wrote runtime receipt:                 {rt_path}")
    for s in seeds:
        pb = sci_by_seed[s]["pass_bars"]
        print(f"\nSeed {s} §5 pass bars: {pb['passed_count']}/{pb['total_checks']} passed (all_passed={pb['all_passed']})")
        for k, v in pb["checks"].items():
            mark = "PASS" if v["passed"] else "FAIL"
            print(f"  [{mark}] {k}: {v}")


if __name__ == "__main__":
    main()
