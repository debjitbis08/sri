"""Phase J frozen-core evaluation runner (`docs/phase-j-contract.md`, design `docs/phase-j-design.md`).

  1. Freeze audits: SHA-256 lock on `src/phase_j_core/` (`FROZEN_PHASE_J_CORE_SHA256`), the historical
     Phase I / I.2 / trained / general core locks and adapter audits (reused read-only), and the static
     language-independence audit `verify_language_independence` of `src/phase_j_core/`.
  2. Tier A: C1, C2, C3 (+ controls and scorer ablations), C1_recycled_ids, C_confounded.
  3. Tier B: the frozen Phase I.1 continual stream B1-B6, cold-start targets and HiddenLock controls, reused
     from `experiments/phase_i1_contract.py` WITHOUT editing it (agent factory rebound at import time).
  4. PI03 audits: budget, exact round trip, mid-stream save/reload continued-learning equivalence.
  5. Deterministic receipt `reports/phase-j-{mode}.json.gz` (mtime=0) + separate runtime receipt.

Seed policy: DEV_SEEDS 751-754 (dev mode writes outside reports/), smoke = 755 only. Confirmation seeds
756-760 need explicit human approval (`PHASE_J_CONFIRM_APPROVED=1`).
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
    StageSpec,
    build_c1_incompat_stages,
    build_c1_stages,
    build_c2_incompat_stages,
    build_c2_stages,
    build_c3_incompat_stages,
    build_c3_stages,
    run_stage,
)
from experiments.phase_j_curricula import build_cconf_stages
from src.general_core import compute_core_sha256
from src.phase_j_core import Config, PhaseJAgent
from src.phase_j_core.agent import (
    ST_EPISODES, ST_EXPAND, ST_FRONTIER, ST_INFER, ST_INVENT, ST_LATENT, ST_OPT_STEPS, ST_PLANFAIL, ST_PLANS,
    ST_PROBES, ST_RANDOM, ST_SLOTS, ST_STEPS, ST_SURPRISE,
)
from src.phase_j_core.api import PERSISTENT_BUDGET_BYTES
from src.phase_j_core.causal import IDENTIFIED

FROZEN_PHASE_J_CORE_SHA256 = "1ce694ec036d4982c324eda5ac06468082a8e095c347e71ade8f2f0def5c6b6a"
FROZEN_PHASE_I2_CORE_SHA256 = "4bbf760b90f4097d0a340267a92405303be8c1e2863998bffbeb2c54309e921e"

DEV_SEEDS: tuple[int, ...] = (751, 752, 753, 754)
SMOKE_SEEDS: tuple[int, ...] = (755,)
CONFIRM_SEEDS: tuple[int, ...] = (756, 757, 758, 759, 760)
CONTRACT_DOC = "docs/phase-j-contract.md"
PERIMETER_FILES = ("interface.py",)
PERIMETER_MAX_LOC = 120

ARM_CONFIG: dict[str, dict[str, Any]] = {
    "numeric_relmatrix_full": {},
    "fair_adapted_mlp_numeric": {"backend": 1},
    "legacy_views3_all_defects_control": {"legacy_norm": 1, "center_lse": 0, "calibrate": 0, "pose_leak": 1},
    "overflow_fixed_only_views3_ablation": {"center_lse": 0, "calibrate": 0, "pose_leak": 1},
    "pose_leaky_relmatrix_ablation": {"pose_leak": 1},
    "uncentered_lse_uncalibrated_ablation": {"center_lse": 0, "calibrate": 0},
    "observational_no_confirm_ablation": {"enable_confirm": 0},
    "no_skill_operator_slot_ablation": {"skill_gate": 0},
    "flat_microcode_no_call_ablation": {"skill_compose": 0},
    "no_transport_s_nodes_ablation": {"skill_gate": 0, "transport_revoke": 0},
    "continual_weights_only_no_vocab": {"enable_v1": 0, "enable_v2": 0, "enable_skills": 0},
    "incompatible_curriculum_control": {},
    "cold_start_full": {},
    "no_latent_var_invention": {"enable_v2": 0},
    "history_k_baseline": {"enable_v2": 0, "enable_history_k": 1},
    "untrained_random_weights_core": {"freeze_weights": 1, "enable_v1": 0, "enable_v2": 0, "enable_skills": 0},
}
NO_SOURCE_ARMS = ("cold_start_full", "untrained_random_weights_core")
TIER_A_ARMS = (
    "numeric_relmatrix_full", "fair_adapted_mlp_numeric", "cold_start_full", "continual_weights_only_no_vocab",
    "incompatible_curriculum_control", "no_latent_var_invention", "history_k_baseline", "untrained_random_weights_core",
    "uncentered_lse_uncalibrated_ablation",
)
C2_EXTRA_ARMS = ("legacy_views3_all_defects_control", "overflow_fixed_only_views3_ablation")
C3_EXTRA_ARMS = ("no_skill_operator_slot_ablation", "flat_microcode_no_call_ablation", "no_transport_s_nodes_ablation")
CCONF_ARMS = ("numeric_relmatrix_full", "observational_no_confirm_ablation")
TIER_B_STREAM_ARMS = ("numeric_relmatrix_full", "fair_adapted_mlp_numeric", "pose_leaky_relmatrix_ablation",
                      "untrained_random_weights_core")
NOT_IMPLEMENTED_ARMS = {
    "rollout_deletion_pruning_ablation": "not implemented in this phase: microcode slicing is O(T) backward slicing "
                                         "only; no rollout-deletion variant exists to compare against",
}
# The frozen Phase I.1 Tier B helpers name the full arm `continual_full`.
ARM_CONFIG["continual_full"] = ARM_CONFIG["numeric_relmatrix_full"]


# ---------------------------------------------------------------------------
# Runner-side protocol shim (perimeter only: counters are read from the core's numeric stats vector)
# ---------------------------------------------------------------------------


class _Stats:
    def __init__(self, ag: PhaseJAgent, idx: int, key: str) -> None:
        self._ag, self._idx, self._key = ag, idx, key

    def __getitem__(self, key: str) -> int:
        return int(self._ag.core.stats[self._idx])

    def get(self, key: str, default: int = 0) -> int:
        return int(self._ag.core.stats[self._idx])


class _Sub:
    def __init__(self, stats: _Stats) -> None:
        self.stats = stats


class ShimConfig:
    def __init__(self, seed: int, core_backend: str) -> None:
        self.seed = int(seed)
        self.core_backend = core_backend  # carries the arm name for clones built by the frozen helpers


class ShimAgent:
    """Adapts `PhaseJAgent` to the frozen Phase I/I.1 runner protocol."""

    def __init__(self, cfg: ShimConfig) -> None:
        self.config = cfg
        self.arm = cfg.core_backend
        self.ag = PhaseJAgent(Config(seed=cfg.seed, **ARM_CONFIG[self.arm]))
        self.substrate = _Sub(_Stats(self.ag, ST_INFER, "inference_calls"))
        self.planner = _Sub(_Stats(self.ag, ST_EXPAND, "total_expansions"))

    @property
    def compute_stats(self) -> dict[str, Any]:
        c = self.ag.core
        return {"step_latencies_ms": self.ag.step_latencies_ms, "consolidation_time_s": float(c.time_train),
                "vocab_invention_time_s": float(c.time_invent)}

    def episode_reset(self) -> None:
        self.ag.episode_reset()

    def select_action(self, st, remaining_steps: int = 50, remaining_trials_in_episode: int = 1):
        self.ag.core.planner.expansions = int(self.ag.core.stats[ST_EXPAND])
        a = self.ag.select_action(st, remaining_steps=remaining_steps, remaining_trials_in_episode=remaining_trials_in_episode)
        self.ag.core.stats[ST_EXPAND] = int(self.ag.core.planner.expansions)
        return a

    def observe(self, st, act, nst, reward: float = 0.0, done: bool = False) -> None:
        self.ag.observe(st, act, nst, reward=reward, done=done)

    def set_frozen(self, frozen: bool = True) -> None:
        self.ag.set_frozen(frozen)

    def export_persistent_state(self) -> bytes:
        return self.ag.export_persistent_state()

    def import_persistent_state(self, blob: bytes) -> None:
        self.ag.import_persistent_state(blob)

    def persistent_state_sha256(self) -> str:
        return self.ag.persistent_state_sha256()

    def observe_relational_episode(self, edges, q_triples, online_update: bool = False) -> None:
        self.ag.observe_relational_episode(edges, q_triples, online_update=online_update)

    def consolidate_relational_and_discover(self, steps: int = 65, lr: float = 0.025) -> dict[str, Any]:
        n = self.ag.consolidate_relational_and_discover(steps=steps, lr=lr)
        return {"steps": int(n), "n_rules": 0, "converse_error": self.ag.core.rel.converse_error()}

    def predict_relational_query(self, edges, src, dst, cands) -> int:
        return self.ag.predict_relational_query(edges, src, dst, cands)

    def dump_invented_vocabulary(self) -> dict[str, Any]:
        return invented_vocabulary(self.ag)


def _make_agent(arm: str, seed: int) -> ShimAgent:
    if arm not in ARM_CONFIG:
        raise ValueError(f"Unknown arm: {arm}")
    return ShimAgent(ShimConfig(seed, arm))


# Rebind the frozen Phase I.1 Tier B helpers (also in spawned workers, which re-import this module).
p1._make_agent = _make_agent
p1.PhaseICoreAgent = ShimAgent
p1.PhaseICoreConfig = ShimConfig
p1.PERSISTENT_BUDGET_BYTES = PERSISTENT_BUDGET_BYTES


def invented_vocabulary(ag: PhaseJAgent) -> dict[str, Any]:
    c = ag.core
    lib = c.library
    return {
        "n_scopes": len(c.scopes),
        "n_slots": int(c.bank.ns),
        "slot_parents": [[int(d) for d in c.parents[s] if d >= 0] for s in range(c.bank.ns)],
        "latents": c.latents.rows[: c.latents.n].tolist(),
        "n_identified_setters": int(np.sum(c.latents.rows[: c.latents.n, 4] == IDENTIFIED)),
        "skills_microcode": [lib.code[i, : int(lib.nrows[i])].tolist() for i in range(lib.n)],
        "skills_meta": lib.meta[: lib.n].tolist(),
    }


# ---------------------------------------------------------------------------
# Freeze & static audits
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORTS = {"json", "pickle", "ast", "marshal", "shelve", "dill", "yaml", "copyreg", "importlib"}
_FORBIDDEN_CALLS = {"isinstance", "issubclass", "eval", "exec", "getattr", "setattr", "hasattr", "type", "globals", "locals"}


def verify_language_independence(core_dir: Path | None = None) -> dict[str, Any]:
    """Static AST audit of `src/phase_j_core/` (docs/language-independent-architecture.md invariants 1, 2, 4).

    Rejects: serialization/reflection imports; isinstance/type/getattr-style dispatch and eval/exec;
    string literals inside comparisons, membership tests, branch conditions or match patterns; string-keyed
    dict literals and string-constant subscripts; nested functions, lambdas and closures; classes defining
    `__call__`. The perimeter (`interface.py`, <= 120 effective LOC) may hold the goal-kind string table.
    """
    from src.general_core.audit import count_effective_loc

    root = core_dir or (REPO_ROOT / "src" / "phase_j_core")
    violations: list[dict[str, Any]] = []
    per_file: dict[str, Any] = {}
    for fp in sorted(p for p in root.glob("*.py")):
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src)
        rel = fp.name
        perimeter = rel in PERIMETER_FILES
        loc = count_effective_loc(src)
        per_file[rel] = {"effective_loc": loc, "perimeter": perimeter}
        if perimeter and loc > PERIMETER_MAX_LOC:
            violations.append({"file": rel, "line": 0, "rule": "perimeter_loc", "detail": loc})

        def bad(node: ast.AST, rule: str) -> None:
            violations.append({"file": rel, "line": int(getattr(node, "lineno", 0)), "rule": rule})

        func_depth: list[int] = []

        def visit(node: ast.AST, depth: int) -> None:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
                if any(n in _FORBIDDEN_IMPORTS for n in names):
                    bad(node, "forbidden_import")
            if not perimeter and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                bad(node, f"reflection_call:{node.func.id}")
            if isinstance(node, ast.Compare):
                for x in [node.left] + list(node.comparators):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str):
                        bad(node, "string_literal_comparison")
            if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
                for sub in ast.walk(node.test):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        bad(node, "string_literal_branch")
                        break
            if isinstance(node, ast.match_case):
                for sub in ast.walk(node.pattern):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        bad(node, "string_match_pattern")
                        break
            if not perimeter:
                if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys if k is not None):
                    bad(node, "string_keyed_dict")
                if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    bad(node, "string_subscript")
            if isinstance(node, ast.Lambda):
                bad(node, "lambda")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if depth >= 1:
                    bad(node, "nested_function_or_closure")
                if node.name == "__call__":
                    bad(node, "callable_object_dispatch")
            for ch in ast.iter_child_nodes(node):
                visit(ch, depth + (1 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else 0))

        visit(tree, 0)
        del func_depth
    return {"passed": not violations, "n_violations": len(violations), "violations": violations[:50], "files": per_file}


def verify_freeze(*, enforce_j_lock: bool = True) -> dict[str, Any]:
    hist = p1.verify_freeze_and_adapters()  # phase_i_core / trained_core / general_core + adapters
    i2 = compute_core_sha256(REPO_ROOT / "src" / "phase_i2_core")
    if i2["core_sha256"] != FROZEN_PHASE_I2_CORE_SHA256:
        raise RuntimeError(f"HISTORICAL FREEZE VIOLATION: src/phase_i2_core/ SHA is {i2['core_sha256']}")
    j = compute_core_sha256(REPO_ROOT / "src" / "phase_j_core")
    if enforce_j_lock and j["core_sha256"] != FROZEN_PHASE_J_CORE_SHA256:
        raise RuntimeError(f"FREEZE VIOLATION: src/phase_j_core/ SHA is {j['core_sha256']}, expected {FROZEN_PHASE_J_CORE_SHA256}")
    li = verify_language_independence()
    if not li["passed"]:
        raise RuntimeError(f"LANGUAGE-INDEPENDENCE AUDIT FAILED: {li['violations'][:5]}")
    return {
        "phase_j_core_freeze": j,
        "phase_i2_core_sha256": i2["core_sha256"],
        "historical": {k: v for k, v in hist.items() if k != "adapter_audits"},
        "adapter_audits": hist["adapter_audits"],
        "language_independence": li,
        "core_freeze_verified": bool(enforce_j_lock),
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
    if curriculum == "CCONF":
        return build_cconf_stages()
    raise ValueError(f"Unknown curriculum: {curriculum}")


def _calibration(rows: np.ndarray) -> dict[str, Any]:
    """Online pre-update calibration of executed-slot predictions: ECE (10 bins), Brier, NLL."""
    if rows.shape[0] == 0:
        return {"n": 0, "ece": None, "brier": None, "nll": None}
    p = np.clip(rows[:, 0], 1e-6, 1 - 1e-6)
    y = rows[:, 1]
    bins = np.minimum((p * 10).astype(np.int64), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return {"n": int(rows.shape[0]), "ece": round(ece, 6), "brier": round(float(np.mean((p - y) ** 2)), 6),
            "nll": round(float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))), 6)}


def _roundtrip_audit(agent: ShimAgent) -> dict[str, Any]:
    out = p1._roundtrip_audit(agent)
    out["inference_subset_bytes"] = int(agent.ag.inference_subset_bytes())
    return out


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
    core = agent.ag.core
    n_lat0 = len(agent.ag.step_latencies_ms)
    n_cal0 = core.calib.shape[0]
    st0 = core.stats.copy()
    sleep_before = float(core.time_train + core.time_invent)
    w1, c1 = time.perf_counter(), time.process_time()
    tgt = run_stage(agent, target, seed=seed)
    tgt_wall, tgt_cpu = time.perf_counter() - w1, time.process_time() - c1
    d = core.stats - st0
    lib = core.library
    out: dict[str, Any] = {
        "curriculum": curriculum, "arm": arm, "recycled_ids": bool(recycled_ids),
        "sources": [{"stage": r["stage"], "episodes": r["episodes"], "ep_solved": list(r["ep_solved"]),
                     "overall_solve_rate": round(float(r["overall_solve_rate"]), 6),
                     "late_solve_rate": round(float(r["late_solve_rate"]), 6), "total_steps": int(r["total_steps"])}
                    for r in src_res],
        "target": {
            "stage": tgt["stage"], "episodes": int(tgt["episodes"]), "ep_solved": list(tgt["ep_solved"]),
            "ep_steps": list(tgt["ep_steps"]), "early_aulc_1_6": round(float(tgt["early_aulc_1_6"]), 6),
            "late_solve_rate": round(float(tgt["late_solve_rate"]), 6),
            "overall_solve_rate": round(float(tgt["overall_solve_rate"]), 6), "total_steps": int(tgt["total_steps"]),
            "steps_to_first_solve": int(tgt["steps_to_first_solve"]),
            "mean_early_steps_1_4": round(float(np.mean(tgt["ep_steps"][:4])), 4),
            "inference_calls": int(d[ST_INFER]), "plans": int(d[ST_PLANS]), "frontier_plans": int(d[ST_FRONTIER]),
            "fallback_actions": int(d[ST_RANDOM]), "plan_failures": int(d[ST_PLANFAIL]),
            "planner_expansions": int(d[ST_EXPAND]), "surprises": int(d[ST_SURPRISE]),
            "optimizer_steps": int(d[ST_OPT_STEPS]),
            "calibration_online_pre_update": _calibration(core.calib[n_cal0:]),
        },
        "library": {
            "skills": int(lib.n),
            "skills_with_identified_setter_rows": int(sum(1 for i in range(lib.n) if np.any(lib.code[i, : int(lib.nrows[i]), 0] == 3))),
            "latents": int(core.latents.n), "identified": int(np.sum(core.latents.rows[: core.latents.n, 4] == IDENTIFIED)),
            "probes": int(core.stats[ST_PROBES]), "slots": int(core.bank.ns), "inventions": int(core.stats[ST_INVENT]),
            "latent_rows_total": int(core.stats[ST_LATENT]),
        },
        "roundtrip_audit": _roundtrip_audit(agent),
        "_target_latencies_ms": list(agent.ag.step_latencies_ms[n_lat0:]),
        "_amortization": p1._amortized_costs(
            source_steps=source_steps, source_wall_s=src_wall, source_cpu_s=src_cpu, sleep_inv_s=sleep_before,
            target_steps=int(tgt["total_steps"]), target_wall_s=tgt_wall, target_cpu_s=tgt_cpu),
        "_sleep_times_s": {"train_s": float(core.time_train), "invent_s": float(core.time_invent)},
    }
    if curriculum == "CCONF":
        # decoy setter compiled into the library from the confounded source stage?
        src_scope = 0
        out["cconf"] = {
            "source_latents": [r.tolist() for r in core.latents.rows[: core.latents.n] if int(r[0]) == src_scope],
            "decoy_setter_identified": bool(np.any((core.latents.rows[: core.latents.n, 0] == src_scope)
                                                   & (core.latents.rows[: core.latents.n, 4] == IDENTIFIED))),
            "set_rows_compiled_from_source": int(sum(int(np.sum(lib.code[i, : int(lib.nrows[i]), 0] == 3))
                                                     for i in range(lib.n) if int(lib.meta[i, 0]) == src_scope)),
        }
    return out


def _midstream_equivalence(seed: int) -> dict[str, Any]:
    """PI03 resumable-checkpoint gate: save after C1 D1-D2, continue D3 uninterrupted vs from a reload."""
    sources, _ = build_c1_stages()
    a = _make_agent("numeric_relmatrix_full", seed)
    for sp in sources[:2]:
        run_stage(a, sp, seed=seed)
    a.episode_reset()
    blob = a.export_persistent_state()
    b = _make_agent("numeric_relmatrix_full", seed + 999)
    b.import_persistent_state(blob)
    b.ag.core.reset_episode()
    b.ag._in_episode = True
    ra = run_stage(a, sources[2], seed=seed)
    rb = run_stage(b, sources[2], seed=seed)
    pa = [t.detach().numpy() for t in a.ag.core.core.params]
    pb = [t.detach().numpy() for t in b.ag.core.core.params]
    md = max(float(np.max(np.abs(x - y))) for x, y in zip(pa, pb))
    return {
        "max_abs_param_diff": md, "state_sha_equal": a.persistent_state_sha256() == b.persistent_state_sha256(),
        "episodes_equal": ra["ep_solved"] == rb["ep_solved"] and ra["ep_steps"] == rb["ep_steps"],
        "checkpoint_bytes": len(blob), "inference_subset_bytes": int(a.ag.inference_subset_bytes()),
        "passed": bool(md == 0.0 and a.persistent_state_sha256() == b.persistent_state_sha256()),
    }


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
        summary = f"clutrr={stg['B1_clutrr']['accuracy_k3_to_k6']:.2f} box={stg['B4_boxpush']['solve_rate_late']:.2f}"
    elif kind == "tier_b_cold":
        res = p1._run_tier_b_cold_target(spec["target_key"], spec["arm"], spec["seed"])
        r = res["result"]
        summary = f"late={r.get('solve_rate_late', r.get('mean_reward_eval_3_6'))}"
    elif kind == "midstream":
        res = _midstream_equivalence(spec["seed"])
        summary = f"max_diff={res['max_abs_param_diff']}"
    else:
        raise ValueError(f"Unknown job kind: {kind}")
    w_s = round(time.perf_counter() - w0, 4)
    c_s = round(time.process_time() - c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"  [done] {tag}: {summary} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def build_jobs(seed: int) -> list[tuple[str, dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any]]] = []
    for arm in TIER_B_STREAM_ARMS:
        jobs.append((f"tier_b/stream/{arm}", {"kind": "tier_b_stream", "arm": arm, "seed": seed}))
    c3 = TIER_A_ARMS + C3_EXTRA_ARMS
    for curr, arms in (("C3", c3), ("C2", TIER_A_ARMS + C2_EXTRA_ARMS), ("C1", TIER_A_ARMS), ("CCONF", CCONF_ARMS)):
        for arm in arms:
            jobs.append((f"tier_a/{curr}/{arm}", {"kind": "tier_a", "curriculum": curr, "arm": arm, "seed": seed}))
    jobs.append(("tier_a/C1_recycled_ids/numeric_relmatrix_full",
                 {"kind": "tier_a", "curriculum": "C1", "arm": "numeric_relmatrix_full", "seed": seed, "recycled_ids": True}))
    cold_keys = ("B5a_doorkey_5x5", "B5b_hiddenlock_doorkey_5x5", "B5c_pickup_loc", "B5d_symbolic_alchemy")
    for tk in cold_keys:
        jobs.append((f"tier_b/cold/{tk}", {"kind": "tier_b_cold", "target_key": tk, "arm": "cold_start_full", "seed": seed}))
    jobs.append(("tier_b/hdk_no_v2", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "no_latent_var_invention", "seed": seed}))
    jobs.append(("tier_b/hdk_history_k", {"kind": "tier_b_cold", "target_key": "B5b_hiddenlock_doorkey_5x5", "arm": "history_k_baseline", "seed": seed}))
    jobs.append(("pi03/midstream", {"kind": "midstream", "seed": seed}))
    return jobs


# ---------------------------------------------------------------------------
# Pass bars (frozen in docs/phase-j-contract.md)
# ---------------------------------------------------------------------------


def _early_beats(full: dict[str, Any], ctrl: dict[str, Any]) -> dict[str, Any]:
    d = round(full["early_aulc_1_6"] - ctrl["early_aulc_1_6"], 4)
    ceil_ok = bool(full["early_aulc_1_6"] >= 0.90 and ctrl["mean_early_steps_1_4"]
                   and full["mean_early_steps_1_4"] <= 0.60 * ctrl["mean_early_steps_1_4"])
    return {"passed": bool(d >= 0.25 or ceil_ok), "delta": d, "ceiling_clause": ceil_ok}


def evaluate_pass_bars(sci: dict[str, Any], rt: dict[str, Any]) -> dict[str, Any]:
    ta, tb = sci["tier_a"], sci["tier_b"]
    checks: dict[str, Any] = {}
    full_arm = "numeric_relmatrix_full"
    for cname in ("C1", "C2", "C3"):
        cd = ta[cname]
        full = cd[full_arm]["target"]
        nv2 = cd["no_latent_var_invention"]["target"]
        checks[f"tier_a_{cname}_late_ge_0_80_and_no_v2_le_0_35"] = {
            "passed": bool(full["late_solve_rate"] >= 0.80 and nv2["late_solve_rate"] <= 0.35),
            "full_late": full["late_solve_rate"], "no_v2_late": nv2["late_solve_rate"]}
        comps = {c: _early_beats(full, cd[c]["target"]) for c in
                 ("cold_start_full", "continual_weights_only_no_vocab", "incompatible_curriculum_control")}
        checks[f"tier_a_{cname}_early_beats_controls"] = {
            "passed": all(v["passed"] for v in comps.values()), "full_early": full["early_aulc_1_6"], "by_control": comps}
        unt = cd["untrained_random_weights_core"]["target"]
        checks[f"tier_a_{cname}_untrained_collapse_and_inference"] = {
            "passed": bool(full["late_solve_rate"] - unt["late_solve_rate"] >= 0.40 and unt["inference_calls"] > 0),
            "untrained_late": unt["late_solve_rate"], "untrained_inference_calls": unt["inference_calls"]}
    # Scorer comparison: fair MLP must not beat the relational core by > 0.125 on single-hop interactive targets
    gaps = {}
    for cname in ("C1", "C2", "C3"):
        gaps[cname] = round(ta[cname]["fair_adapted_mlp_numeric"]["target"]["late_solve_rate"]
                            - ta[cname][full_arm]["target"]["late_solve_rate"], 4)
    st, st_m = tb[full_arm]["stages"], tb["fair_adapted_mlp_numeric"]["stages"]
    gaps["B4"] = round(st_m["B4_boxpush"]["solve_rate_late"] - st["B4_boxpush"]["solve_rate_late"], 4)
    gaps["B5d"] = round((st_m["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"] - st["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"]) / 250.0, 4)
    checks["scorer_matches_fair_mlp_single_hop"] = {"passed": all(g <= 0.125 for g in gaps.values()), "mlp_minus_full": gaps}
    cl, cl_m = st["B1_clutrr"], st_m["B1_clutrr"]
    checks["tier_b_clutrr_ge_0_85_and_relmatrix_beats_mlp_k56"] = {
        "passed": bool(cl["accuracy_k3_to_k6"] >= 0.85 and cl["accuracy_k5_k6"] > cl_m["accuracy_k5_k6"]),
        "full_k3_to_k6": cl["accuracy_k3_to_k6"], "full_k5_k6": cl["accuracy_k5_k6"], "mlp_k5_k6": cl_m["accuracy_k5_k6"]}
    # Calibration: centred + calibrated scoring has lower online ECE than the uncentred/uncalibrated ablation
    ece = {c: (ta[c][full_arm]["target"]["calibration_online_pre_update"]["ece"],
               ta[c]["uncentered_lse_uncalibrated_ablation"]["target"]["calibration_online_pre_update"]["ece"]) for c in ("C1", "C2")}
    checks["calibration_ece_full_le_uncalibrated_c1_c2"] = {
        "passed": all(a is not None and b is not None and a <= b for a, b in ece.values()), "ece_full_vs_ablation": ece}
    # Causal abstention under confounding
    cf, co = ta["CCONF"][full_arm], ta["CCONF"]["observational_no_confirm_ablation"]
    checks["cconf_full_abstains_observational_commits"] = {
        "passed": bool(not cf["cconf"]["decoy_setter_identified"] and cf["cconf"]["set_rows_compiled_from_source"] == 0
                       and co["cconf"]["set_rows_compiled_from_source"] > 0),
        "full": cf["cconf"], "observational": co["cconf"]}
    checks["cconf_full_target_late_ge_observational"] = {
        "passed": bool(cf["target"]["late_solve_rate"] >= co["target"]["late_solve_rate"]),
        "full_late": cf["target"]["late_solve_rate"], "observational_late": co["target"]["late_solve_rate"]}
    # Tier B competence, acquisition, retention
    cold = tb["cold_start_targets"]
    checks["tier_b_external_competence"] = {
        "passed": bool(st["B2_alchemycraft"]["solve_rate_late"] >= 0.70 and st["B3_unlock"]["solve_rate_late"] >= 0.70
                       and st["B4_boxpush"]["solve_rate_late"] >= 0.70 and st["B5c_pickup_loc"]["solve_rate_late"] >= 0.70
                       and st["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"] >= 165.0),
        "alchemycraft": st["B2_alchemycraft"]["solve_rate_late"], "unlock": st["B3_unlock"]["solve_rate_late"],
        "boxpush": st["B4_boxpush"]["solve_rate_late"], "pickup_loc": st["B5c_pickup_loc"]["solve_rate_late"],
        "symbolic_alchemy": st["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"]}
    for key, name in (("B5a_doorkey_5x5", "doorkey"), ("B5b_hiddenlock_doorkey_5x5", "hiddenlock")):
        c, k = st[key], cold[key]["result"]
        delta = round(c["early_solve_1_4"] - k["early_solve_1_4"], 4)
        ceil_ok = bool(c["early_solve_1_4"] >= 0.95 and k.get("steps_to_first_solve")
                       and c["steps_to_first_solve"] <= 0.65 * k["steps_to_first_solve"])
        checks[f"tier_b_{name}_late_ge_0_70_and_early_acquisition"] = {
            "passed": bool(c["solve_rate_late"] >= 0.70 and (delta >= 0.20 or ceil_ok)),
            "late": c["solve_rate_late"], "early_delta": delta, "ceiling_clause": ceil_ok}
    b6 = {k: v["retention_ratio"] for k, v in st["B6_retention"].items()}
    checks["tier_b_b6_retention_ge_0_90"] = {"passed": all(r is not None and r >= 0.90 for r in b6.values()), "ratios": b6}
    c1_late = ta["C1"][full_arm]["target"]["late_solve_rate"]
    rec_late = ta["C1_recycled_ids"]["target"]["late_solve_rate"]
    checks["c1_recycled_ids_late_ge_0_875"] = {"passed": bool(rec_late >= 0.875), "recycled_late": rec_late, "c1_late": c1_late}
    p50s = {k: v["p50_ms"] for k, v in rt["latencies_ms"].items() if isinstance(v, dict) and v.get("p50_ms") is not None}
    worst = max(p50s.items(), key=lambda kv: kv[1]) if p50s else (None, 0.0)
    checks["p50_latency_le_8_0_ms_all_tracks"] = {
        "passed": bool(worst[1] <= 8.0), "max_p50_ms": worst[1], "max_track": worst[0],
        "tracks_over": sorted(k for k, v in p50s.items() if v > 8.0)}
    audits: dict[str, dict[str, Any]] = {}
    for cname in ("C1", "C2", "C3", "CCONF"):
        for arm, v in ta[cname].items():
            audits[f"tier_a/{cname}/{arm}"] = v["roundtrip_audit"]
    audits["tier_a/C1_recycled_ids"] = ta["C1_recycled_ids"]["roundtrip_audit"]
    for arm in TIER_B_STREAM_ARMS:
        audits[f"tier_b/stream/{arm}"] = tb[arm]["roundtrip_audit"]
    for k, v in tb["cold_start_targets"].items():
        audits[f"tier_b/cold/{k}"] = v["roundtrip_audit"]
    failed = sorted(k for k, a in audits.items() if not (a["within_budget"] and a["roundtrip_sha_exact"]))
    checks["pi03_budget_and_roundtrip_sha_exact"] = {
        "passed": not failed, "n_audited": len(audits), "failed": failed,
        "max_bytes": max(int(a["persistent_bytes"]) for a in audits.values())}
    checks["pi03_midstream_continued_learning_equivalence"] = {
        "passed": bool(sci["pi03_midstream"]["passed"]), **sci["pi03_midstream"]}
    unt = tb["untrained_random_weights_core"]["stages"]
    inf = {k: int(v.get("inference_calls", 0)) for k, v in unt.items() if k != "B6_retention"}
    checks["tier_b_untrained_inference_gt_0_all_tracks"] = {"passed": all(x > 0 for x in inf.values()), "by_stage": inf}
    return {"all_passed": all(c["passed"] for c in checks.values()),
            "passed_count": sum(1 for c in checks.values() if c["passed"]), "total_checks": len(checks), "checks": checks}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_seed(seed: int, *, workers: int, only: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    w0, c0 = time.perf_counter(), time.process_time()
    jobs = build_jobs(seed)
    if only:
        jobs = [j for j in jobs if j[0].startswith(only)]
    print(f"\nRunning Phase J seed={seed} ({len(jobs)} jobs, workers={workers})...", flush=True)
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
    sci: dict[str, Any] = {"seed": seed, "jobs": {k: _strip(v) for k, v in res.items()}}
    if only is None:
        ta: dict[str, Any] = {}
        for cname, arms in (("C1", TIER_A_ARMS), ("C2", TIER_A_ARMS + C2_EXTRA_ARMS), ("C3", TIER_A_ARMS + C3_EXTRA_ARMS),
                            ("CCONF", CCONF_ARMS)):
            ta[cname] = {a: _strip(res[f"tier_a/{cname}/{a}"]) for a in arms}
        ta["C1_recycled_ids"] = _strip(res["tier_a/C1_recycled_ids/numeric_relmatrix_full"])
        tb: dict[str, Any] = {arm: _strip(res[f"tier_b/stream/{arm}"]) for arm in TIER_B_STREAM_ARMS}
        cold_keys = ("B5a_doorkey_5x5", "B5b_hiddenlock_doorkey_5x5", "B5c_pickup_loc", "B5d_symbolic_alchemy")
        tb["cold_start_targets"] = {tk: _strip(res[f"tier_b/cold/{tk}"]) for tk in cold_keys}
        tb["hiddenlock_controls"] = {"no_latent_var_invention": _strip(res["tier_b/hdk_no_v2"]),
                                     "history_k_baseline": _strip(res["tier_b/hdk_history_k"])}
        sci = {"seed": seed, "tier_a": ta, "tier_b": tb, "pi03_midstream": res["pi03/midstream"],
               "not_implemented_arms": NOT_IMPLEMENTED_ARMS}
        sci["pass_bars"] = evaluate_pass_bars(sci, rt)
    rt["wall_seconds"] = round(time.perf_counter() - w0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - c0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg_cpu, 4)
    rt["max_worker_peak_rss_kib"] = max(rt["job_peak_rss_kib"].values()) if rt["job_peak_rss_kib"] else None
    return sci, rt


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase J frozen-core evaluation runner")
    ap.add_argument("--mode", choices=("smoke", "confirm", "dev"), default="smoke")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None, help="dev mode only: one of DEV_SEEDS")
    ap.add_argument("--out", type=str, default=None, help="dev mode only: output directory (not reports/)")
    ap.add_argument("--only", type=str, default=None, help="dev mode only: run jobs whose tag starts with this prefix")
    args = ap.parse_args()
    if args.mode == "dev":
        if args.seed not in DEV_SEEDS or not args.out or Path(args.out).resolve().is_relative_to((REPO_ROOT / "reports").resolve()):
            raise SystemExit(f"dev mode needs --seed in {DEV_SEEDS} and --out outside reports/")
    elif args.seed is not None or args.out is not None or args.only is not None:
        raise SystemExit("--seed/--out/--only are only valid in dev mode")
    if args.mode == "confirm" and os.environ.get("PHASE_J_CONFIRM_APPROVED") != "1":
        raise SystemExit("Confirmation seeds 756-760 need explicit human approval (set PHASE_J_CONFIRM_APPROVED=1).")
    t0 = time.perf_counter()
    git_start = p1._git_info()
    audit = verify_freeze(enforce_j_lock=args.mode != "dev")
    seeds = {"smoke": SMOKE_SEEDS, "confirm": CONFIRM_SEEDS, "dev": (args.seed,)}[args.mode]
    workers = max(1, int(args.workers))
    results = [run_seed(s, workers=workers, only=args.only) for s in seeds]
    sci_payload = {"contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds),
                   "phase_j_core_sha256": audit["phase_j_core_freeze"]["core_sha256"], "freeze_audit": audit,
                   "per_seed": {s["seed"]: s for s, _ in results}}
    reports = Path(args.out) if args.mode == "dev" else REPO_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sci_path = reports / f"phase-j-{args.mode}.json.gz"
    rt_path = reports / f"phase-j-{args.mode}-runtime.json"
    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(sci_payload, sort_keys=True, indent=1, default=str).encode("utf-8"))
    rt_payload = {
        "contract": CONTRACT_DOC, "mode": args.mode, "seeds": list(seeds), "git_at_start": git_start,
        "git_at_end": p1._git_info(), "phase_j_core_sha256": audit["phase_j_core_freeze"]["core_sha256"],
        "command": " ".join(sys.argv), "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "blas_backend": p1._blas_backend(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "workers": workers, "mp_start_method": "spawn", "torch_num_threads_per_worker": torch.get_num_threads(),
        "dtype": "float32 (parameters), int64 (tables)", "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["aggregate_worker_cpu_seconds"] for _, r in results), 4),
        "parent_cpu_seconds": round(sum(r["parent_cpu_seconds"] for _, r in results), 4),
        "peak_rss_units": "KiB, Linux getrusage(RUSAGE_SELF) per worker process; not whole-job memory",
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
