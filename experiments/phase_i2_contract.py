"""Phase I.2 frozen-core evaluation runner (`docs/phase-i2-contract.md`).

Implements the protocol of `docs/phase-i2-design.md` §3 and the pass bars of §5:
  1. SHA-256 lock on `src/phase_i2_core/` (`FROZEN_PHASE_I2_CORE_SHA256`) plus the historical
     locks and adapter audits inherited from the Phase I.1 runner, and an AST audit of zero
     `skill_kind` references in `src/phase_i2_core/planner.py`.
  2. Tier A: `C1`, `C2` (8 retained arms), `C1_recycled_ids`, and `C3` (full, retained controls
     and the §3.1 mechanism ablations).
  3. Tier B: the frozen Phase I.1 continual stream (`B1`–`B6`), cold-start targets and HiddenLock
     controls, reused from `experiments/phase_i1_contract.py` WITHOUT editing it: its agent
     factory and agent classes are rebound to Phase I.2 at import time (also in spawned workers).
  4. Deterministic scientific receipt `reports/phase-i2-{mode}.json.gz` (`mtime=0`) and a separate
     runtime receipt `reports/phase-i2-{mode}-runtime.json`.

Seed policy: smoke = seed 660 only. Confirmation seeds 746-750 require explicit human approval,
enforced by `PHASE_I2_CONFIRM_APPROVED=1`.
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
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.phase_i1_contract as p1  # frozen Phase I.1 runner, reused read-only
from experiments.phase_i2_curricula import (
    CyclicPaintWorld,
    StageSpec,
    build_c1_incompat_stages,
    build_c1_stages,
    build_c2_incompat_stages,
    build_c2_stages,
    build_c3_incompat_stages,
    build_c3_stages,
    run_stage,
)
from src.general_core import compute_core_sha256
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
from src.phase_i2_core.substrate import PERSISTENT_BUDGET_BYTES

FROZEN_PHASE_I2_CORE_SHA256 = "4bbf760b90f4097d0a340267a92405303be8c1e2863998bffbeb2c54309e921e"

DEV_SEEDS: tuple[int, ...] = (31, 33, 35, 37)
SMOKE_SEEDS: tuple[int, ...] = (660,)
CONFIRM_SEEDS: tuple[int, ...] = (746, 747, 748, 749, 750)
CONTRACT_DOC = "docs/phase-i2-contract.md"

RETAINED_ARMS: tuple[str, ...] = (
    "causal_constructor_full",
    "continual_weights_only_no_vocab",
    "incompatible_curriculum_control",
    "cold_start_full",
    "no_latent_var_invention",
    "matched_simple_transition_baseline",
    "history_k_baseline",
    "untrained_random_weights_core",
)
C3_ARMS: tuple[str, ...] = (
    "causal_constructor_full",
    "continual_weights_only_no_vocab",
    "incompatible_curriculum_control",
    "cold_start_full",
    "no_latent_var_invention",
    "untrained_random_weights_core",
    "no_cf_pruning_stitch_ablation",
    "backward_relevance_slicing_ablation",
    "no_l2_setter_confirm_ablation",
    "no_transport_s_nodes_ablation",
    "flat_synthesized_constructor_ablation",
    "fixed_skill_families_i1_baseline",
    "interpreted_constructor_ablation",
    "l1_observational_system_baseline",
)
NO_SOURCE_ARMS = ("cold_start_full", "untrained_random_weights_core")

_ARM_CONFIG: dict[str, dict[str, Any]] = {
    "causal_constructor_full": {},
    "cold_start_full": {},
    "incompatible_curriculum_control": {},
    "continual_weights_only_no_vocab": {
        "enable_v1_predicates": False, "enable_v2_latents": False, "enable_constructor": False,
    },
    "no_latent_var_invention": {"enable_v2_latents": False},
    "matched_simple_transition_baseline": {"core_backend": "simple_mlp"},
    "history_k_baseline": {"enable_v2_latents": False, "enable_history_k": True},
    "untrained_random_weights_core": {
        "freeze_weights": True, "enable_v1_predicates": False, "enable_v2_latents": False, "enable_constructor": False,
    },
    "no_cf_pruning_stitch_ablation": {"pruning_mode": "none"},
    "backward_relevance_slicing_ablation": {"pruning_mode": "backward_slice"},
    "no_l2_setter_confirm_ablation": {"use_l2_setter_confirm": False},
    "no_transport_s_nodes_ablation": {"assume_transport_invariant": True},
    "flat_synthesized_constructor_ablation": {"allow_invoke_module": False},
    "fixed_skill_families_i1_baseline": {"fixed_skill_families_mode": True},
    "interpreted_constructor_ablation": {"use_bytecode_vm": False},
    "l1_observational_system_baseline": {
        "use_contact_gating": False, "use_l2_setter_confirm": False,
        "pruning_mode": "none", "assume_transport_invariant": True,
    },
}
# The frozen Phase I.1 Tier B helpers name the full arm `continual_full`.
_ARM_CONFIG["continual_full"] = _ARM_CONFIG["causal_constructor_full"]


def _make_agent(arm: str, seed: int) -> PhaseI2CoreAgent:
    if arm not in _ARM_CONFIG:
        raise ValueError(f"Unknown arm: {arm}")
    return PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed, **_ARM_CONFIG[arm]))


# Rebind the frozen Phase I.1 Tier B helpers to the Phase I.2 agent. This runs at import time, so
# spawned workers (which re-import this module) get the same bindings.
p1._make_agent = _make_agent
p1.PhaseICoreAgent = PhaseI2CoreAgent
p1.PhaseICoreConfig = PhaseI2CoreConfig
p1.PERSISTENT_BUDGET_BYTES = PERSISTENT_BUDGET_BYTES


# ---------------------------------------------------------------------------
# Freeze & static audits
# ---------------------------------------------------------------------------


def verify_freeze(*, enforce_i2_lock: bool = True) -> dict[str, Any]:
    hist = p1.verify_freeze_and_adapters()  # phase_i_core / trained_core / general_core + adapters
    i2 = compute_core_sha256(REPO_ROOT / "src" / "phase_i2_core")
    if enforce_i2_lock and i2["core_sha256"] != FROZEN_PHASE_I2_CORE_SHA256:
        raise RuntimeError(
            f"FREEZE VIOLATION: src/phase_i2_core/ SHA is {i2['core_sha256']}, expected {FROZEN_PHASE_I2_CORE_SHA256}"
        )
    tree = ast.parse((REPO_ROOT / "src" / "phase_i2_core" / "planner.py").read_text(encoding="utf-8"))
    n_skill_kind = sum(
        1 for n in ast.walk(tree)
        if (isinstance(n, ast.Attribute) and n.attr == "skill_kind") or (isinstance(n, ast.Name) and n.id == "skill_kind")
    )
    if n_skill_kind:
        raise RuntimeError(f"AST AUDIT FAILED: {n_skill_kind} `skill_kind` references in planner.py")
    return {
        "phase_i2_core_freeze": i2,
        "historical": {k: v for k, v in hist.items() if k != "adapter_audits"},
        "adapter_audits": hist["adapter_audits"],
        "planner_skill_kind_refs": n_skill_kind,
        "core_freeze_verified": bool(enforce_i2_lock),
    }


# ---------------------------------------------------------------------------
# Tier A
# ---------------------------------------------------------------------------


def _stages(curriculum: str, arm: str, recycled_ids: bool) -> tuple[list[StageSpec], StageSpec]:
    incompat = arm == "incompatible_curriculum_control"
    if curriculum == "C1":
        return build_c1_incompat_stages() if incompat else build_c1_stages(recycled_ids=recycled_ids)
    if curriculum == "C2":
        return build_c2_incompat_stages() if incompat else build_c2_stages()
    if curriculum == "C3":
        return build_c3_incompat_stages() if incompat else build_c3_stages()
    raise ValueError(f"Unknown curriculum: {curriculum}")


def _minton_audit(agent: PhaseI2CoreAgent, seed: int) -> dict[str, Any]:
    """Expansion ratio on an unrelated task with the program library enabled vs disabled."""
    unrelated = agent.constructor.get_indexed_programs("edge_present", "UNRELATED_ROLE")
    blob_src = agent.export_persistent_state()
    backend = agent.config.core_backend
    ag_warm = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed + 777, core_backend=backend))
    ag_warm.import_persistent_state(blob_src)
    warm = StageSpec("MintonUnrelatedWarm", CyclicPaintWorld, 4, 20, 911, world_kwargs=(("n_shades", 6), ("min_steps", 8)))
    run_stage(ag_warm, warm, seed=seed + 777, episode_offset=0)
    blob_warm = ag_warm.export_persistent_state()
    ev = StageSpec("MintonUnrelatedEval", CyclicPaintWorld, 6, 20, 911, world_kwargs=(("n_shades", 6),))
    exp: dict[bool, int] = {}
    for on in (True, False):
        ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed + 778, core_backend=backend))
        ag.import_persistent_state(blob_warm)
        ag.constructor.enabled = on
        ag.set_frozen(True)
        e0 = int(ag.planner.stats["total_expansions"])
        run_stage(ag, ev, seed=seed + 777, episode_offset=100)
        exp[on] = int(ag.planner.stats["total_expansions"]) - e0
    ratio = round(exp[True] / float(max(1, exp[False])), 4)
    return {
        "unrelated_indexed_programs": len(unrelated),
        "expansions_library_on": exp[True],
        "expansions_library_off": exp[False],
        "branching_ratio": ratio,
        "passed": bool(exp[False] > 0 and ratio <= 1.10 and len(unrelated) == 0),
    }


def _run_tier_a(curriculum: str, arm: str, seed: int, *, recycled_ids: bool = False) -> dict[str, Any]:
    sources, target = _stages(curriculum, arm, recycled_ids)
    agent = _make_agent(arm, seed)
    src_res: list[dict[str, Any]] = []
    w0, c0 = time.perf_counter(), time.process_time()
    source_steps = 0
    for sp in ([] if arm in NO_SOURCE_ARMS else sources):
        r = run_stage(agent, sp, seed=seed)
        source_steps += int(r["total_steps"])
        src_res.append(r)
    src_wall, src_cpu = time.perf_counter() - w0, time.process_time() - c0

    n_lat0 = len(agent.compute_stats["step_latencies_ms"])
    sleep_before = float(agent.compute_stats["consolidation_time_s"] + agent.compute_stats["vocab_invention_time_s"])
    inf0 = int(agent.substrate.stats["inference_calls"])
    exp0 = int(agent.planner.stats["total_expansions"])
    cs0 = dict(agent.constructor.stats)

    # Per-episode hierarchical-module use on the target (episodes with >= 1 use of a program that calls submodules).
    hier_eps: list[int] = []
    h_prev = [int(agent.constructor.stats.get("hierarchical_uses", 0))]
    orig_reset = agent.episode_reset

    def _reset_and_count() -> None:
        h_now = int(agent.constructor.stats.get("hierarchical_uses", 0))
        hier_eps.append(1 if h_now > h_prev[0] else 0)
        orig_reset()
        h_prev[0] = int(agent.constructor.stats.get("hierarchical_uses", 0))

    agent.episode_reset = _reset_and_count  # type: ignore[method-assign]
    w1, c1 = time.perf_counter(), time.process_time()
    tgt = run_stage(agent, target, seed=seed)
    tgt_wall, tgt_cpu = time.perf_counter() - w1, time.process_time() - c1
    h_end = int(agent.constructor.stats.get("hierarchical_uses", 0))
    hier_eps.append(1 if h_end > h_prev[0] else 0)
    agent.episode_reset = orig_reset  # type: ignore[method-assign]
    # run_stage resets before every episode, so the first entry covers the pre-target gap: drop it.
    hier_target_eps = hier_eps[1:][: int(tgt["episodes"])]

    n_solved = max(1, sum(tgt["ep_solved"]))
    ep_steps = list(tgt["ep_steps"])
    cs1 = agent.constructor.stats
    st = agent.collect_stats()
    out: dict[str, Any] = {
        "curriculum": curriculum,
        "arm": arm,
        "recycled_ids": bool(recycled_ids),
        "sources": [
            {
                "stage": r["stage"], "episodes": r["episodes"],
                "overall_solve_rate": round(float(r["overall_solve_rate"]), 6),
                "late_solve_rate": round(float(r["late_solve_rate"]), 6),
                "total_steps": int(r["total_steps"]),
            }
            for r in src_res
        ],
        "target": {
            "stage": tgt["stage"],
            "episodes": int(tgt["episodes"]),
            "ep_solved": list(tgt["ep_solved"]),
            "ep_steps": ep_steps,
            "early_aulc_1_6": round(float(tgt["early_aulc_1_6"]), 6),
            "late_solve_rate": round(float(tgt["late_solve_rate"]), 6),
            "overall_solve_rate": round(float(tgt["overall_solve_rate"]), 6),
            "total_steps": int(tgt["total_steps"]),
            "steps_to_first_solve": int(tgt["steps_to_first_solve"]),
            "mean_early_steps_1_4": round(float(np.mean(ep_steps[:4])), 4) if ep_steps else None,
            "mean_expansions_per_solved": round(float(tgt["mean_expansions_per_solved"]), 4),
            "outer_expansions": int(agent.planner.stats["total_expansions"]) - exp0,
            "mean_outer_expansions_per_solve": round((int(agent.planner.stats["total_expansions"]) - exp0) / float(n_solved), 4),
            "inference_calls": int(agent.substrate.stats["inference_calls"]) - inf0,
            "hierarchical_use_episodes": hier_target_eps,
            "hierarchical_uses": int(cs1.get("hierarchical_uses", 0)) - int(cs0.get("hierarchical_uses", 0)),
        },
        "library": {
            "hierarchical_dag_admitted": bool(st["vocab_counts"]["hierarchical_dag_admitted"]),
            "programs_admitted": int(st["vocab_counts"]["programs_admitted"]),
            "programs_total": int(st["vocab_counts"]["programs_total"]),
            "total_library_ast_nodes": int(st["vocab_counts"]["total_library_ast_nodes"]),
            "constructor_stats": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in sorted(cs1.items()) if not k.endswith("_time_s")},
        },
        "minton_audit": _minton_audit(agent, seed) if (curriculum == "C1" and arm == "causal_constructor_full" and not recycled_ids) else None,
        "roundtrip_audit": p1._roundtrip_audit(agent),
        "invented_vocabulary": agent.dump_invented_vocabulary(),
        "_target_latencies_ms": list(agent.compute_stats["step_latencies_ms"][n_lat0:]),
        "_sleep_times_s": {k: float(v) for k, v in st["compute"].items()},
        "_amortization": p1._amortized_costs(
            source_steps=source_steps, source_wall_s=src_wall, source_cpu_s=src_cpu, sleep_inv_s=sleep_before,
            target_steps=int(tgt["total_steps"]), target_wall_s=tgt_wall, target_cpu_s=tgt_cpu,
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Worker dispatch
# ---------------------------------------------------------------------------


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    tag, spec = job
    w0, c0 = time.perf_counter(), time.process_time()
    kind = spec["kind"]
    if kind == "tier_a":
        res = _run_tier_a(spec["curriculum"], spec["arm"], spec["seed"], recycled_ids=bool(spec.get("recycled_ids")))
        t = res["target"]
        summary = f"early={t['early_aulc_1_6']:.3f} late={t['late_solve_rate']:.3f}"
    elif kind == "tier_b_stream":
        res = p1._run_tier_b_continual_stream(spec["arm"], spec["seed"])
        stg = res["stages"]
        summary = f"hdk={stg['B5b_hiddenlock_doorkey_5x5']['solve_rate_late']:.2f} pick={stg['B5c_pickup_loc']['solve_rate_late']:.2f}"
    elif kind == "tier_b_cold":
        res = p1._run_tier_b_cold_target(spec["target_key"], spec["arm"], spec["seed"])
        r = res["result"]
        summary = f"late={r.get('solve_rate_late', r.get('mean_reward_eval_3_6'))}"
    else:
        raise ValueError(f"Unknown job kind: {kind}")
    w_s = round(time.perf_counter() - w0, 4)
    c_s = round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summary} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Pass bars (docs/phase-i2-design.md §5, as frozen in docs/phase-i2-contract.md)
# ---------------------------------------------------------------------------


def _early_beats(full: dict[str, Any], ctrl: dict[str, Any]) -> dict[str, Any]:
    d = round(full["early_aulc_1_6"] - ctrl["early_aulc_1_6"], 4)
    ceil_ok = bool(
        full["early_aulc_1_6"] >= 0.90
        and full["mean_early_steps_1_4"] is not None and ctrl["mean_early_steps_1_4"]
        and full["mean_early_steps_1_4"] <= 0.60 * ctrl["mean_early_steps_1_4"]
    )
    return {"passed": bool(d >= 0.25 or ceil_ok), "delta": d, "ceiling_clause": ceil_ok}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    ta, tb = sci["tier_a"], sci["tier_b"]
    checks: dict[str, Any] = {}

    # 1a. Continual acquisition on C1, C2, C3.
    for cname in ("C1", "C2", "C3"):
        cd = ta[cname]
        full = cd["causal_constructor_full"]["target"]
        nv2 = cd["no_latent_var_invention"]["target"]
        checks[f"tier_a_{cname}_late_ge_0_80_and_no_v2_le_0_35"] = {
            "passed": bool(full["late_solve_rate"] >= 0.80 and nv2["late_solve_rate"] <= 0.35),
            "full_late": full["late_solve_rate"], "no_v2_late": nv2["late_solve_rate"],
        }
        comps = {c: _early_beats(full, cd[c]["target"]) for c in
                 ("cold_start_full", "continual_weights_only_no_vocab", "incompatible_curriculum_control")}
        checks[f"tier_a_{cname}_early_beats_controls"] = {
            "passed": all(v["passed"] for v in comps.values()), "full_early": full["early_aulc_1_6"], "by_control": comps,
        }
        unt = cd["untrained_random_weights_core"]["target"]
        checks[f"tier_a_{cname}_untrained_collapse_and_inference"] = {
            "passed": bool(full["late_solve_rate"] - unt["late_solve_rate"] >= 0.40 and unt["inference_calls"] > 0),
            "untrained_late": unt["late_solve_rate"], "untrained_inference_calls": unt["inference_calls"],
        }

    c3 = ta["C3"]
    f3 = c3["causal_constructor_full"]
    # 1b. H1a: goal-relative extraction vs unpruned Stitch compression.
    nocf = c3["no_cf_pruning_stitch_ablation"]["target"]
    d_over = round(f3["target"]["overall_solve_rate"] - nocf["overall_solve_rate"], 4)
    d_early = round(f3["target"]["early_aulc_1_6"] - nocf["early_aulc_1_6"], 4)
    checks["c3_h1a_full_beats_no_cf_pruning"] = {
        "passed": bool(d_over >= 0.25 or d_early >= 0.25), "delta_overall": d_over, "delta_early": d_early,
    }
    # 1c. H2a: open-ended synthesis vs fixed skill families.
    fx = c3["fixed_skill_families_i1_baseline"]["target"]
    ratio = round(f3["target"]["mean_outer_expansions_per_solve"] / max(1e-9, fx["mean_outer_expansions_per_solve"]), 4) \
        if fx["mean_outer_expansions_per_solve"] > 0 else None
    d_solve = round(f3["target"]["overall_solve_rate"] - fx["overall_solve_rate"], 4)
    d_e = round(f3["target"]["early_aulc_1_6"] - fx["early_aulc_1_6"], 4)
    alt = bool(d_e >= 0.20 and fx["late_solve_rate"] >= 0.80)
    checks["c3_h2a_synthesis_beats_fixed_families"] = {
        "passed": bool(ratio is not None and ratio <= 0.35 and (d_solve >= 0.20 or alt)),
        "outer_expansion_ratio": ratio, "delta_solve": d_solve, "delta_early": d_e, "early_clause": alt,
    }
    # 1d. H2b: hierarchy admitted and used.
    n_hier = int(sum(f3["target"]["hierarchical_use_episodes"]))
    checks["c3_h2b_hierarchical_dag_and_uses_ge_8_of_16"] = {
        "passed": bool(f3["library"]["hierarchical_dag_admitted"] and n_hier >= 8),
        "hierarchical_dag_admitted": f3["library"]["hierarchical_dag_admitted"], "target_episodes_with_hierarchical_use": n_hier,
    }

    # 2. Tier B.
    st = tb["causal_constructor_full"]["stages"]
    st_mlp = tb["matched_simple_transition_baseline"]["stages"]
    cold = tb["cold_start_targets"]
    cl, cl_m = st["B1_clutrr"], st_mlp["B1_clutrr"]
    checks["tier_b_clutrr_ge_0_85_and_views3_beats_mlp_k56"] = {
        "passed": bool(cl["accuracy_k3_to_k6"] >= 0.85 and cl["accuracy_k5_k6"] > cl_m["accuracy_k5_k6"]),
        "views3_k3_to_k6": cl["accuracy_k3_to_k6"], "views3_k5_k6": cl["accuracy_k5_k6"], "mlp_k5_k6": cl_m["accuracy_k5_k6"],
    }
    checks["tier_b_external_competence"] = {
        "passed": bool(
            st["B2_alchemycraft"]["solve_rate_late"] >= 0.70 and st["B3_unlock"]["solve_rate_late"] >= 0.70
            and st["B4_boxpush"]["solve_rate_late"] >= 0.70 and st["B5c_pickup_loc"]["solve_rate_late"] >= 0.70
            and st["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"] >= 165.0
        ),
        "alchemycraft": st["B2_alchemycraft"]["solve_rate_late"], "unlock": st["B3_unlock"]["solve_rate_late"],
        "boxpush": st["B4_boxpush"]["solve_rate_late"], "pickup_loc": st["B5c_pickup_loc"]["solve_rate_late"],
        "symbolic_alchemy": st["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"],
    }
    for key, name in (("B5a_doorkey_5x5", "doorkey"), ("B5b_hiddenlock_doorkey_5x5", "hiddenlock")):
        c, k = st[key], cold[key]["result"]
        delta = round(c["early_solve_1_4"] - k["early_solve_1_4"], 4)
        ceil_ok = bool(
            c["early_solve_1_4"] >= 0.95 and c.get("steps_to_first_solve") is not None and k.get("steps_to_first_solve")
            and c["steps_to_first_solve"] <= 0.65 * k["steps_to_first_solve"]
        )
        checks[f"tier_b_{name}_late_ge_0_70_and_early_acquisition"] = {
            "passed": bool(c["solve_rate_late"] >= 0.70 and (delta >= 0.20 or ceil_ok)),
            "late": c["solve_rate_late"], "early_delta": delta, "ceiling_clause": ceil_ok,
        }
    b6 = {k: v["retention_ratio"] for k, v in st["B6_retention"].items()}
    checks["tier_b_b6_retention_ge_0_90"] = {"passed": all(r is not None and r >= 0.90 for r in b6.values()), "ratios": b6}

    # 3. Anti-Minton, recycled ids, latency, PI02 integrity.
    m = ta["C1"]["causal_constructor_full"]["minton_audit"]
    checks["anti_minton_le_1_10x"] = {"passed": bool(m and m["passed"]), "audit": m}
    c1_late = ta["C1"]["causal_constructor_full"]["target"]["late_solve_rate"]
    rec_late = ta["C1_recycled_ids"]["target"]["late_solve_rate"]
    rec_ratio = round(rec_late / c1_late, 4) if c1_late > 0 else 0.0
    checks["c1_recycled_ids_late_and_retention_ge_0_875"] = {
        "passed": bool(rec_late >= 0.875 and rec_ratio >= 0.875), "recycled_late": rec_late, "retention_ratio": rec_ratio,
    }
    p50s = {k: v["p50_ms"] for k, v in rt["latencies_ms"].items() if isinstance(v, dict) and v.get("p50_ms") is not None}
    worst = max(p50s.items(), key=lambda kv: kv[1]) if p50s else (None, 0.0)
    checks["p50_latency_le_8_0_ms_all_tracks"] = {
        "passed": bool(worst[1] <= 8.0), "max_p50_ms": worst[1], "max_track": worst[0],
        "tracks_over": sorted(k for k, v in p50s.items() if v > 8.0),
    }
    audits: dict[str, dict[str, Any]] = {}
    for cname in ("C1", "C2", "C3"):
        for arm, v in ta[cname].items():
            audits[f"tier_a/{cname}/{arm}"] = v["roundtrip_audit"]
    audits["tier_a/C1_recycled_ids"] = ta["C1_recycled_ids"]["roundtrip_audit"]
    for arm in ("causal_constructor_full", "matched_simple_transition_baseline", "untrained_random_weights_core"):
        audits[f"tier_b/stream/{arm}"] = tb[arm]["roundtrip_audit"]
    for k, v in tb["cold_start_targets"].items():
        audits[f"tier_b/cold/{k}"] = v["roundtrip_audit"]
    for k, v in tb["hiddenlock_controls"].items():
        audits[f"tier_b/hiddenlock/{k}"] = v["roundtrip_audit"]
    failed = sorted(k for k, a in audits.items() if not (a["within_budget"] and a["roundtrip_sha_exact"]))
    checks["pi02_budget_and_roundtrip_sha_exact"] = {
        "passed": not failed, "n_audited": len(audits), "failed": failed,
        "max_bytes": max(int(a["persistent_bytes"]) for a in audits.values()),
    }
    unt = tb["untrained_random_weights_core"]["stages"]
    inf = {k: int(v.get("inference_calls", 0)) for k, v in unt.items() if k != "B6_retention"}
    checks["tier_b_untrained_inference_gt_0_all_tracks"] = {"passed": all(x > 0 for x in inf.values()), "by_stage": inf}

    return {
        "all_passed": all(c["passed"] for c in checks.values()),
        "passed_count": sum(1 for c in checks.values() if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }


def _reported_comparisons(ta: dict[str, Any]) -> dict[str, Any]:
    """§5 head-to-head comparisons that are reported, not pass/fail bars (H1b, H2b, system baseline)."""
    c3 = ta["C3"]

    def row(arm: str) -> dict[str, Any]:
        v = c3[arm]
        return {
            "overall": v["target"]["overall_solve_rate"], "early": v["target"]["early_aulc_1_6"],
            "late": v["target"]["late_solve_rate"],
            "mean_outer_expansions_per_solve": v["target"]["mean_outer_expansions_per_solve"],
            "library_ast_nodes": v["library"]["total_library_ast_nodes"],
            "programs_admitted": v["library"]["programs_admitted"],
            "hierarchical_dag_admitted": v["library"]["hierarchical_dag_admitted"],
            "stage3_late": next((s["late_solve_rate"] for s in v["sources"] if "D3" in s["stage"]), None),
        }

    return {arm: row(arm) for arm in C3_ARMS}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_seed(seed: int, *, workers: int) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs: list[tuple[str, dict[str, Any]]] = []
    for arm in ("causal_constructor_full", "matched_simple_transition_baseline", "untrained_random_weights_core"):
        jobs.append((f"tier_b/stream/{arm}", {"kind": "tier_b_stream", "arm": arm, "seed": seed}))
    for curr, arms in (("C3", C3_ARMS), ("C1", RETAINED_ARMS), ("C2", RETAINED_ARMS)):
        for arm in arms:
            jobs.append((f"tier_a/{curr}/{arm}", {"kind": "tier_a", "curriculum": curr, "arm": arm, "seed": seed}))
    jobs.append(("tier_a/C1_recycled_ids/causal_constructor_full",
                 {"kind": "tier_a", "curriculum": "C1", "arm": "causal_constructor_full", "seed": seed, "recycled_ids": True}))
    cold_keys = ("B5a_doorkey_5x5", "B5b_hiddenlock_doorkey_5x5", "B5c_pickup_loc", "B5d_symbolic_alchemy")
    for tk in cold_keys:
        jobs.append((f"tier_b/cold/{tk}", {"kind": "tier_b_cold", "target_key": tk, "arm": "cold_start_full", "seed": seed}))
    jobs.append(("tier_b/hdk_no_v2", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "no_latent_var_invention", "seed": seed}))
    jobs.append(("tier_b/hdk_history_k", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "history_k_baseline", "seed": seed}))

    print(f"\nRunning Phase I.2 seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            raw = list(ex.map(_run_job, jobs))
    else:
        raw = [_run_job(j) for j in jobs]

    res: dict[str, dict[str, Any]] = {}
    rt: dict[str, Any] = {"seed": seed, "workers": workers, "job_wall_s": {}, "job_cpu_s": {}, "job_peak_rss_kib": {},
                          "latencies_ms": {}, "amortization": {}, "sleep_times_s": {}}
    agg_cpu = 0.0
    for tag, r, w_s, c_s, rss in raw:
        res[tag] = r
        rt["job_wall_s"][tag], rt["job_cpu_s"][tag], rt["job_peak_rss_kib"][tag] = w_s, c_s, rss
        agg_cpu += c_s
        if "_target_latencies_ms" in r:
            rt["latencies_ms"][tag] = p1._latency_summary(r["_target_latencies_ms"])
        elif "_latencies_ms" in r:
            rt["latencies_ms"][tag] = p1._latency_summary(r["_latencies_ms"])
        elif "_stage_latencies_ms" in r:
            for sk, ll in r["_stage_latencies_ms"].items():
                rt["latencies_ms"][f"{tag}/{sk}"] = p1._latency_summary(ll)
        if "_amortization" in r:
            rt["amortization"][tag] = r["_amortization"]
        if "_sleep_times_s" in r:
            rt["sleep_times_s"][tag] = r["_sleep_times_s"]

    ta = {
        "C1": {a: _strip(res[f"tier_a/C1/{a}"]) for a in RETAINED_ARMS},
        "C2": {a: _strip(res[f"tier_a/C2/{a}"]) for a in RETAINED_ARMS},
        "C3": {a: _strip(res[f"tier_a/C3/{a}"]) for a in C3_ARMS},
        "C1_recycled_ids": _strip(res["tier_a/C1_recycled_ids/causal_constructor_full"]),
    }
    tb = {
        arm: _strip(res[f"tier_b/stream/{arm}"])
        for arm in ("causal_constructor_full", "matched_simple_transition_baseline", "untrained_random_weights_core")
    }
    tb["cold_start_targets"] = {tk: _strip(res[f"tier_b/cold/{tk}"]) for tk in cold_keys}
    tb["hiddenlock_controls"] = {
        "no_latent_var_invention": _strip(res["tier_b/hdk_no_v2"]),
        "history_k_baseline": _strip(res["tier_b/hdk_history_k"]),
    }
    sci: dict[str, Any] = {"seed": seed, "tier_a": ta, "tier_b": tb}
    sci["pass_bars"] = evaluate_pass_bars(sci, rt)
    sci["c3_reported_comparisons"] = _reported_comparisons(ta)
    rt["wall_seconds"] = round(time.perf_counter() - w0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - c0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg_cpu, 4)
    rt["max_worker_peak_rss_kib"] = max(rt["job_peak_rss_kib"].values())
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase I.2 frozen-core evaluation runner")
    ap.add_argument("--mode", choices=("smoke", "confirm", "dev"), default="smoke")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None, help="dev mode only: one of DEV_SEEDS")
    ap.add_argument("--out", type=str, default=None, help="dev mode only: output directory (not reports/)")
    args = ap.parse_args()
    if args.mode == "dev":
        if args.seed not in DEV_SEEDS or not args.out:
            raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS} and --out outside reports/")
    elif args.seed is not None or args.out is not None:
        raise SystemExit("--seed/--out are only valid in dev mode")
    if args.mode == "confirm" and os.environ.get("PHASE_I2_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 746-750 need explicit human approval (set PHASE_I2_CONFIRM_APPROVED=1).")

    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_i2_lock=args.mode != "dev")
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers) for s in seeds]

    sci_payload = {
        "contract": CONTRACT_DOC,
        "mode": args.mode,
        "seeds": list(seeds),
        "phase_i2_core_sha256": audit["phase_i2_core_freeze"]["core_sha256"],
        "freeze_audit": audit,
        "per_seed": {s["seed"]: s for s, _ in results},
    }
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-i2-{args.mode}.json.gz"
    rt_path = reports / f"phase-i2-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC,
        "mode": args.mode,
        "seeds": list(seeds),
        "git_at_start": git_start,
        "git_at_end": p1._git_info(),
        "phase_i2_core_sha256": audit["phase_i2_core_freeze"]["core_sha256"],
        "command": " ".join(sys.argv),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "blas_backend": p1._blas_backend(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workers": workers,
        "mp_start_method": "spawn",
        "torch_num_threads_per_worker": torch.get_num_threads(),
        "dtype": "float32",
        "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
        "per_seed": {r["seed"]: r for _, r in results},
    }
    rt_path.write_text(json.dumps(rt_payload, sort_keys=True, indent=1), encoding="utf-8")

    print(f"\nWrote {sci_path} ({sci_path.stat().st_size} B) and {rt_path}")
    for s, _ in results:
        pb = s["pass_bars"]
        print(f"\nSeed {s['seed']} pass bars: {pb['passed_count']}/{pb['total_checks']} (all_passed={pb['all_passed']})")
        for k, v in pb["checks"].items():
            print(f"  [{'PASS' if v['passed'] else 'FAIL'}] {k}")


if __name__ == "__main__":
    main()
