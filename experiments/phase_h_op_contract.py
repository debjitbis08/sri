"""Phase H-Op-v5 Frozen-Core Evaluation & Ablation Runner (`docs/phase-h-op-v5-contract.md`).

Enforces:
  1. Strict SHA-256 lock on `src/trained_core/` (`FROZEN_TRAINED_CORE_SHA256`)
     AND untouched `src/general_core/` (`FROZEN_GENERAL_CORE_SHA256`).
  2. Static LOC & AST audit on all four I/O adapters in `experiments/adapters/`.
  3. Full unseen §4.1 benchmark suite (`Alien-H1a BoxPush/AlchemyCraft`, official untouched
     `SymbolicAlchemy`, `MiniGrid DoorKey-5x5/Unlock`, `BabyAI GoToObj/GoToLocal/PickupLoc`,
     `CLUTRR` clean graph `k=2..6`, and `NoisySensoryScrambler(sigma=0.15)` track).
  4. All §4.2 mandatory comparators & ablations (`trained_core_full`,
     `simple_learned_transition_baseline`, `untrained_random_weights_core`,
     `no_meta_relation_discovery`, `h1a_v2_neurosymbolic_baseline`,
     `no_epistemic_prefix_1step_only`, `iid_tube_no_reset_envelope`,
     `random_legal`, and Oracles).
  5. Discrete `RelStateScrambler` invariance & `< 5 MiB` uncompressed round-trip audit
     for both `views3` and `simple_mlp` cores.
  6. Separate deterministic `reports/phase-h-op-v5-{mode}.json.gz` (`mtime=0`) and
     `reports/phase-h-op-v5-{mode}-runtime.json` per `docs/computation-reporting.md`.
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
from src.general_core import (
    CoreConfig,
    GeneralCoreAgent,
    RelStateScrambler,
    audit_adapter_file,
    compute_core_sha256,
)
from src.trained_core import (
    PERSISTENT_BUDGET_BYTES,
    NoisySensoryScrambler,
    TrainedCoreConfig,
    TrainedOperatorAgent,
)

FROZEN_TRAINED_CORE_SHA256 = "16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4"
FROZEN_GENERAL_CORE_SHA256 = "e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59"
SMOKE_SEEDS: tuple[int, ...] = (527,)
CONFIRM_SEEDS: tuple[int, ...] = (736, 737, 738, 739, 740)

ADAPTER_SPECS: tuple[tuple[Path, int], ...] = (
    (REPO_ROOT / "experiments" / "adapters" / "alien_h1a_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "symbolic_alchemy_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "babyai_adapter.py", 120),
    (REPO_ROOT / "experiments" / "adapters" / "clutrr_graph_adapter.py", 60),
)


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
    trained_info = compute_core_sha256(REPO_ROOT / "src" / "trained_core")
    if trained_info["core_sha256"] != FROZEN_TRAINED_CORE_SHA256:
        raise RuntimeError(
            f"FREEZE VIOLATION: src/trained_core/ SHA is {trained_info['core_sha256']}, "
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
        "trained_core_freeze": trained_info,
        "general_core_freeze": gen_info,
        "core_freeze_verified": True,
        "adapter_audits": adapter_audits,
    }


def _make_agent(variant: str, seed: int) -> Any:
    if variant == "trained_core_full":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed))
    if variant == "simple_learned_transition_baseline":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed, core_type="simple_mlp"))
    if variant == "untrained_random_weights_core":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed, freeze_weights=True))
    if variant == "no_meta_relation_discovery":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed, enable_meta_relations=False))
    if variant == "no_epistemic_prefix_1step_only":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed, enable_two_part_prefix=False))
    if variant == "iid_tube_no_reset_envelope":
        return TrainedOperatorAgent(TrainedCoreConfig(seed=seed, enable_k2_and_reset_envelope=False))
    if variant == "h1a_v2_neurosymbolic_baseline":
        return GeneralCoreAgent(CoreConfig(seed=seed))
    if variant == "random_legal":
        return GeneralCoreAgent(CoreConfig(seed=seed, prober_mode="random"))
    raise ValueError(f"Unknown variant: {variant}")


def _latency_summary(lats: list[float]) -> dict[str, Any]:
    if not lats:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
    arr = np.asarray(lats, dtype=np.float64) * 1000.0
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _extract_agent_telemetry(agent: Any) -> dict[str, Any]:
    st = agent.collect_stats()
    out: dict[str, Any] = {
        "persistent_bytes": int(st["persistent_bytes"]),
        "within_budget": bool(st["within_budget"]),
        "persistent_sha256": str(st["persistent_sha256"]),
    }
    if isinstance(agent, TrainedOperatorAgent):
        out["basis_delta_norm"] = round(float(st["basis_delta_norm"]), 6)
        out["snap_delta_norm"] = round(float(st.get("snap_delta_norm", 0.0)), 6)
        out["meta_counts"] = dict(st["meta_counts"])
        out["surprise_rate"] = round(float(st["surprise_rate"]), 6)
        out["substrate_ops"] = {
            "online_updates": int(st["substrate"]["online_updates"]),
            "consolidations": int(st["substrate"]["consolidations"]),
            "adamw_steps": int(st["substrate"]["adamw_steps"]),
            "inference_calls": int(st["substrate"]["inference_calls"]),
        }
        out["compute_breakdown_s"] = {k: round(float(v), 5) for k, v in st["compute"].items()}
    return out


def _strip_runtime(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def _run_alien_boxpush(
    variant: str,
    seed: int,
    *,
    n_episodes: int = 8,
    max_steps: int = 40,
    scramble: bool = False,
    noisy_sigma: float = 0.0,
) -> dict[str, Any]:
    agent = _make_agent(variant, seed)
    scrambler = RelStateScrambler(seed=seed * 101 + 7, scramble_coords=False) if scramble else None
    noisy = NoisySensoryScrambler(sigma=noisy_sigma, seed=seed * 211 + 3) if noisy_sigma > 0 else None
    lats: list[float] = []
    solved_flags: list[int] = []
    late_surprises = 0
    late_steps = 0
    total_steps = 0

    for ep in range(n_episodes):
        agent.episode_reset()
        env = BoxPushEnv(seed=seed * 1000 + ep, size=6)
        adapter = AlienH1aAdapter(env)
        raw_s = adapter.reset()
        solved = False
        for step in range(max_steps):
            s = scrambler.scramble_state(raw_s) if scrambler else raw_s
            s = noisy.scramble_state(s) if noisy else s
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=max_steps - step)
            lats.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            ns = noisy.scramble_state(ns) if noisy else ns
            surp = agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            if ep >= n_episodes // 2:
                late_steps += 1
                late_surprises += int(bool(surp))
            raw_s = raw_ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)

    tel = _extract_agent_telemetry(agent)
    half = n_episodes // 2
    return {
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
        "solved_count": int(sum(solved_flags)),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "late_surprise_rate": round(late_surprises / max(1, late_steps), 6),
        "persistent_bytes": tel["persistent_bytes"],
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "_latencies": lats,
        "_telemetry": tel,
    }


def _run_alien_alchemycraft(
    variant: str,
    seed: int,
    *,
    n_episodes: int = 8,
    max_steps: int = 30,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = _make_agent(variant, seed)
    scrambler = RelStateScrambler(seed=seed * 103 + 11, scramble_coords=False) if scramble else None
    lats: list[float] = []
    solved_flags: list[int] = []
    late_surprises = 0
    late_steps = 0
    total_steps = 0

    for ep in range(n_episodes):
        agent.episode_reset()
        env = AlchemyCraftEnv(seed=seed * 1000 + ep)
        adapter = AlienH1aAdapter(env)
        raw_s = adapter.reset(clobber_start=(ep % 2 == 1))
        solved = False
        for step in range(max_steps):
            s = scrambler.scramble_state(raw_s) if scrambler else raw_s
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=max_steps - step)
            lats.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            surp = agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            if ep >= n_episodes // 2:
                late_steps += 1
                late_surprises += int(bool(surp))
            raw_s = raw_ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)

    tel = _extract_agent_telemetry(agent)
    half = n_episodes // 2
    return {
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
        "solved_count": int(sum(solved_flags)),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "late_surprise_rate": round(late_surprises / max(1, late_steps), 6),
        "persistent_bytes": tel["persistent_bytes"],
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "_latencies": lats,
        "_telemetry": tel,
    }


def _run_symbolic_alchemy(
    variant: str,
    seed: int,
    *,
    n_episodes: int = 6,
    num_trials: int = 10,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = _make_agent(variant, seed)
    scrambler = RelStateScrambler(seed=seed * 107 + 13, scramble_coords=False) if scramble else None
    lats: list[float] = []
    ep_rewards: list[float] = []
    oracle_rewards: list[float] = []
    total_steps = 0

    for ep in range(n_episodes):
        agent.episode_reset()
        ep_seed = seed * 1000 + ep
        session = G2E.OfficialSymbolicAlchemySession(seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20)
        adapter = SymbolicAlchemyAdapter(session)

        if ep >= 2 and not scramble and variant == "trained_core_full":
            oracle_rewards.append(
                float(G2E.eval_official_alchemy_exact_oracle(seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20))
            )

        ep_rew = 0.0
        while not session.done():
            obs = session.current_obs()
            rem_trials = max(1, num_trials - obs.trial_number)
            rem_steps = max(1, obs.max_steps_per_trial - obs.steps_this_trial)
            raw_s = adapter.current_state()
            s = scrambler.scramble_state(raw_s) if scrambler else raw_s
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=rem_steps, remaining_trials_in_episode=rem_trials)
            lats.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            agent.observe(s, act, ns, reward=r, done=d)
            ep_rew += r
            total_steps += 1
        ep_rewards.append(ep_rew)

    eval_rews = ep_rewards[2:]
    mean_eval = sum(eval_rews) / max(1, len(eval_rews))
    mean_oracle = sum(oracle_rewards) / max(1, len(oracle_rewards)) if oracle_rewards else None
    tel = _extract_agent_telemetry(agent)
    return {
        "mean_reward_all": round(sum(ep_rewards) / max(1, len(ep_rewards)), 6),
        "mean_reward_eval": round(mean_eval, 6),
        "oracle_mean_reward": round(mean_oracle, 6) if mean_oracle is not None else None,
        "oracle_ratio": round(mean_eval / mean_oracle, 6) if (mean_oracle and mean_oracle > 1e-9) else None,
        "total_steps": total_steps,
        "persistent_bytes": tel["persistent_bytes"],
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "_latencies": lats,
        "_telemetry": tel,
    }


def _run_babyai_suite(
    variant: str,
    seed: int,
    *,
    level_name: str,
    mode: str,
    n_episodes: int = 8,
    max_steps: int = 60,
    scramble: bool = False,
    noisy_sigma: float = 0.0,
) -> dict[str, Any]:
    agent = _make_agent(variant, seed)
    scrambler = RelStateScrambler(seed=seed * 109 + 17, scramble_coords=False) if scramble else None
    noisy = NoisySensoryScrambler(sigma=noisy_sigma, seed=seed * 223 + 5) if noisy_sigma > 0 else None
    vocab: dict[str, int] = {}
    adapter = BabyAIAdapter(level_name, mode=mode, n_actions=6, vocab=vocab)
    lats: list[float] = []
    solved_flags: list[int] = []
    late_surprises = 0
    late_steps = 0
    total_steps = 0

    try:
        for ep in range(n_episodes):
            agent.episode_reset()
            raw_s = adapter.reset(seed=seed * 1000 + ep)
            solved = False
            for step in range(max_steps):
                s = scrambler.scramble_state(raw_s) if scrambler else raw_s
                s = noisy.scramble_state(s) if noisy else s
                t0 = time.perf_counter()
                act = agent.select_action(s, remaining_steps=max_steps - step)
                lats.append(time.perf_counter() - t0)
                raw_act = scrambler.unscramble_action(act) if scrambler else act
                raw_ns, r, d = adapter.step(raw_act)
                ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
                ns = noisy.scramble_state(ns) if noisy else ns
                surp = agent.observe(s, act, ns, reward=r, done=d)
                total_steps += 1
                if ep >= n_episodes // 2:
                    late_steps += 1
                    late_surprises += int(bool(surp))
                raw_s = raw_ns
                if d:
                    solved = r > 0.0
                    break
            solved_flags.append(1 if solved else 0)
    finally:
        adapter.close()

    half = n_episodes // 2
    tel = _extract_agent_telemetry(agent)
    return {
        "level": level_name,
        "mode": mode,
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
        "solved_count": int(sum(solved_flags)),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "late_surprise_rate": round(late_surprises / max(1, late_steps), 6),
        "persistent_bytes": tel["persistent_bytes"],
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "_latencies": lats,
        "_telemetry": tel,
    }


def _run_clutrr_meta_slice(variant: str, seed: int) -> dict[str, Any]:
    """Evaluate CLUTRR clean graphs (`train k=2,3`, stratified unseen eval `k=3..6`) in frozen `src/trained_core/`.

    Fixes Phase H-Op v1 harness defects:
      - Zero `next_ent % 60` entity aliasing (each story is passed as an isolated episodic graph);
      - Trains across full `k=2` and `k=3` training splits (not capped at 30 `k=2` rows);
      - Evaluates stratified `k in (3, 4, 5, 6)` test rows (50 per `k`, 200 total).
    """
    adapter = ClutrrGraphAdapter()
    train_rows: list[dict[str, Any]] = []
    for k_tr in (2, 3):
        train_rows.extend(adapter.load_split("train", k_values=(k_tr,), limit=500))
    test_rows: list[dict[str, Any]] = []
    for k_te in (3, 4, 5, 6):
        test_rows.extend(adapter.load_split("test", k_values=(k_te,), limit=50))
    all_rels = sorted(adapter.rel_to_id.values())

    rng = random.Random(seed)
    agent = _make_agent(variant, seed)
    assert isinstance(agent, TrainedOperatorAgent)

    for r in all_rels:
        agent.substrate.ensure_relation_slot(r)

    # Ingest every training story as an isolated episodic graph (zero cross-story entity collisions!)
    for row in train_rows:
        qs = int(row["query_src"])
        qd = int(row["query_dst"])
        tgt = int(row["target_rel"])
        q_triples: list[tuple[int, int, int, bool]] = [(qs, tgt, qd, True)]
        wrong_rels = [r for r in all_rels if r != tgt]
        for wr in rng.sample(wrong_rels, min(6, len(wrong_rels))):
            q_triples.append((qs, wr, qd, False))
        agent.observe_relational_episode(row["edges"], q_triples, online_update=False)

    t_tr0 = time.perf_counter()
    train_info = agent.consolidate_relational_and_discover(steps=65, lr=0.025)
    train_wall = time.perf_counter() - t_tr0

    # Evaluate on stratified unseen k=3..6 test episodes
    lats: list[float] = []
    by_k: dict[int, list[int]] = {}
    for row in test_rows:
        t0 = time.perf_counter()
        pred = agent.predict_relational_query(row["edges"], row["query_src"], row["query_dst"], all_rels)
        lats.append(time.perf_counter() - t0)
        hit = 1 if pred == row["target_rel"] else 0
        by_k.setdefault(row["k"], []).append(hit)

    all_hits = [h for hs in by_k.values() for h in hs]
    tel = _extract_agent_telemetry(agent)
    return {
        "accuracy_k3_to_k6": round(sum(all_hits) / max(1, len(all_hits)), 6),
        "n_train": len(train_rows),
        "n_eval": len(all_hits),
        "per_k_accuracy": {str(k): round(sum(v) / max(1, len(v)), 6) for k, v in sorted(by_k.items())},
        "per_k_count": {str(k): len(v) for k, v in sorted(by_k.items())},
        "n_meta_discovered": int(train_info["n_meta_discovered"]),
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "persistent_bytes": tel["persistent_bytes"],
        "_train_wall_s": round(train_wall, 4),
        "_latencies": lats,
        "_telemetry": tel,
    }


def _run_job(job: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], float, float, int]:
    """Execute one independent (benchmark, variant) task on 1 CPU thread and return timing+RSS."""
    tag, spec = job
    kind = spec["kind"]
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    if kind == "boxpush":
        res = _run_alien_boxpush(
            spec["variant"],
            spec["seed"],
            n_episodes=spec.get("n_episodes", 8),
            scramble=spec.get("scramble", False),
            noisy_sigma=spec.get("noisy_sigma", 0.0),
        )
    elif kind == "alchemycraft":
        res = _run_alien_alchemycraft(spec["variant"], spec["seed"], n_episodes=spec.get("n_episodes", 8))
    elif kind == "alchemy":
        res = _run_symbolic_alchemy(spec["variant"], spec["seed"], n_episodes=spec.get("n_episodes", 6), num_trials=10)
    elif kind == "babyai":
        res = _run_babyai_suite(
            spec["variant"],
            spec["seed"],
            level_name=spec["level_name"],
            mode=spec["mode"],
            n_episodes=spec.get("n_episodes", 8),
            max_steps=spec.get("max_steps", 60),
            scramble=spec.get("scramble", False),
            noisy_sigma=spec.get("noisy_sigma", 0.0),
        )
    elif kind == "clutrr":
        res = _run_clutrr_meta_slice(spec["variant"], spec["seed"])
    else:
        raise ValueError(f"Unknown job kind: {kind}")
    w_s = round(time.perf_counter() - t_w0, 4)
    c_s = round(time.process_time() - t_c0, 4)
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    metric = res.get("solve_rate_late", res.get("mean_reward_eval", res.get("accuracy_k3_to_k6")))
    print(f"  [done] {tag}: metric={metric} meta={res.get('meta_counts')} ({w_s}s)", flush=True)
    return tag, res, w_s, c_s, rss


def run_seed(seed: int, *, workers: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    t_wall0 = time.perf_counter()
    t_parent_cpu0 = time.process_time()

    sci: dict[str, Any] = {
        "seed": seed,
        "interactive_core": {
            "alien_boxpush": {},
            "alien_alchemycraft": {},
            "symbolic_alchemy": {},
            "minigrid_doorkey_5x5": {},
            "minigrid_unlock": {},
        },
        "prompt_suite": {
            "babyai_goto_obj": {},
            "babyai_goto_local": {},
            "babyai_pickup_loc": {},
        },
        "clutrr_meta_slice": {},
        "noisy_sensory_track": {"sigma": 0.15},
        "alien_id_scrambling_audit": {},
        "persistence_roundtrip_audit": {},
    }
    rt: dict[str, Any] = {
        "seed": seed,
        "workers": int(workers),
        "phase_wall_s": {},
        "phase_cpu_s": {},
        "latencies_ms": {},
        "telemetry": {},
    }

    core_variants = (
        "trained_core_full",
        "simple_learned_transition_baseline",
        "untrained_random_weights_core",
        "no_meta_relation_discovery",
        "no_epistemic_prefix_1step_only",
        "iid_tube_no_reset_envelope",
        "h1a_v2_neurosymbolic_baseline",
        "random_legal",
    )
    alchemy_variants = (
        "trained_core_full",
        "simple_learned_transition_baseline",
        "untrained_random_weights_core",
        "no_meta_relation_discovery",
        "h1a_v2_neurosymbolic_baseline",
        "random_legal",
    )
    prompt_variants = (
        "trained_core_full",
        "simple_learned_transition_baseline",
        "untrained_random_weights_core",
        "h1a_v2_neurosymbolic_baseline",
        "random_legal",
    )
    clutrr_variants = (
        "trained_core_full",
        "simple_learned_transition_baseline",
        "untrained_random_weights_core",
        "no_meta_relation_discovery",
    )

    jobs: list[tuple[str, dict[str, Any]]] = []
    for v in core_variants:
        jobs.append((f"boxpush/{v}", {"kind": "boxpush", "variant": v, "seed": seed, "n_episodes": 8}))
        jobs.append((f"alchemycraft/{v}", {"kind": "alchemycraft", "variant": v, "seed": seed, "n_episodes": 8}))
    for v in alchemy_variants:
        jobs.append((f"alchemy/{v}", {"kind": "alchemy", "variant": v, "seed": seed, "n_episodes": 6}))
    for lvl_key, lvl_name in (
        ("minigrid_doorkey_5x5", "MiniGrid-DoorKey-5x5-v0"),
        ("minigrid_unlock", "MiniGrid-Unlock-v0"),
    ):
        for v in core_variants:
            jobs.append((f"{lvl_key}/{v}", {"kind": "babyai", "variant": v, "seed": seed, "level_name": lvl_name, "mode": "structural", "n_episodes": 8, "max_steps": 60}))
    for lvl_key, lvl_name in (
        ("babyai_goto_obj", "BabyAI-GoToObj-v0"),
        ("babyai_goto_local", "BabyAI-GoToLocal-v0"),
        ("babyai_pickup_loc", "BabyAI-PickupLoc-v0"),
    ):
        for v in prompt_variants:
            jobs.append((f"{lvl_key}/{v}", {"kind": "babyai", "variant": v, "seed": seed, "level_name": lvl_name, "mode": "prompt", "n_episodes": 16, "max_steps": 60}))
    for v in clutrr_variants:
        jobs.append((f"clutrr/{v}", {"kind": "clutrr", "variant": v, "seed": seed}))

    # Noisy (sigma=0.15) & Discrete Scrambling audits
    jobs.append(("noisy/minigrid_doorkey_5x5", {"kind": "babyai", "variant": "trained_core_full", "seed": seed, "level_name": "MiniGrid-DoorKey-5x5-v0", "mode": "structural", "n_episodes": 8, "max_steps": 60, "noisy_sigma": 0.15}))
    jobs.append(("noisy/alien_boxpush", {"kind": "boxpush", "variant": "trained_core_full", "seed": seed, "n_episodes": 8, "noisy_sigma": 0.15}))
    jobs.append(("noisy/babyai_goto_obj", {"kind": "babyai", "variant": "trained_core_full", "seed": seed, "level_name": "BabyAI-GoToObj-v0", "mode": "prompt", "n_episodes": 16, "max_steps": 60, "noisy_sigma": 0.15}))
    jobs.append(("scramble/alien_boxpush", {"kind": "boxpush", "variant": "trained_core_full", "seed": seed, "n_episodes": 8, "scramble": True}))
    jobs.append(("scramble/minigrid_doorkey_5x5", {"kind": "babyai", "variant": "trained_core_full", "seed": seed, "level_name": "MiniGrid-DoorKey-5x5-v0", "mode": "structural", "n_episodes": 8, "max_steps": 60, "scramble": True}))
    jobs.append(("scramble/babyai_goto_obj", {"kind": "babyai", "variant": "trained_core_full", "seed": seed, "level_name": "BabyAI-GoToObj-v0", "mode": "prompt", "n_episodes": 16, "max_steps": 60, "scramble": True}))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            raw_out = list(ex.map(_run_job, jobs))
    else:
        raw_out = [_run_job(j) for j in jobs]

    res_map: dict[str, dict[str, Any]] = {}
    agg_worker_cpu = 0.0
    max_worker_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for tag, res, w_s, c_s, rss in raw_out:
        res_map[tag] = res
        rt["phase_wall_s"][tag] = w_s
        rt["phase_cpu_s"][tag] = c_s
        rt["latencies_ms"][tag] = _latency_summary(res["_latencies"])
        rt["telemetry"][tag] = res["_telemetry"]
        agg_worker_cpu += c_s
        max_worker_rss = max(max_worker_rss, rss)

    for v in core_variants:
        sci["interactive_core"]["alien_boxpush"][v] = _strip_runtime(res_map[f"boxpush/{v}"])
        sci["interactive_core"]["alien_alchemycraft"][v] = _strip_runtime(res_map[f"alchemycraft/{v}"])
        sci["interactive_core"]["minigrid_doorkey_5x5"][v] = _strip_runtime(res_map[f"minigrid_doorkey_5x5/{v}"])
        sci["interactive_core"]["minigrid_unlock"][v] = _strip_runtime(res_map[f"minigrid_unlock/{v}"])
    for v in alchemy_variants:
        sci["interactive_core"]["symbolic_alchemy"][v] = _strip_runtime(res_map[f"alchemy/{v}"])
    for lvl_key in ("babyai_goto_obj", "babyai_goto_local", "babyai_pickup_loc"):
        for v in prompt_variants:
            sci["prompt_suite"][lvl_key][v] = _strip_runtime(res_map[f"{lvl_key}/{v}"])
    for v in clutrr_variants:
        sci["clutrr_meta_slice"][v] = _strip_runtime(res_map[f"clutrr/{v}"])

    sci["noisy_sensory_track"]["minigrid_doorkey_5x5"] = _strip_runtime(res_map["noisy/minigrid_doorkey_5x5"])
    sci["noisy_sensory_track"]["alien_boxpush"] = _strip_runtime(res_map["noisy/alien_boxpush"])
    sci["noisy_sensory_track"]["babyai_goto_obj"] = _strip_runtime(res_map["noisy/babyai_goto_obj"])

    sci["alien_id_scrambling_audit"] = {
        "boxpush_delta": round(abs(sci["interactive_core"]["alien_boxpush"]["trained_core_full"]["solve_rate_all"] - res_map["scramble/alien_boxpush"]["solve_rate_all"]), 6),
        "doorkey_delta": round(abs(sci["interactive_core"]["minigrid_doorkey_5x5"]["trained_core_full"]["solve_rate_all"] - res_map["scramble/minigrid_doorkey_5x5"]["solve_rate_all"]), 6),
        "goto_delta": round(abs(sci["prompt_suite"]["babyai_goto_obj"]["trained_core_full"]["solve_rate_all"] - res_map["scramble/babyai_goto_obj"]["solve_rate_all"]), 6),
    }

    # Uncompressed < 5 MiB Persistence & Exact Round-Trip Prediction Audit (views3 + simple_mlp)
    rt_audit: dict[str, Any] = {}
    for ctype, key in (("views3", "trained_core_full"), ("simple_mlp", "simple_learned_transition_baseline")):
        ag_rt = TrainedOperatorAgent(TrainedCoreConfig(seed=seed, core_type=ctype))
        env_rt = AlchemyCraftEnv(seed=seed * 77)
        ad_rt = AlienH1aAdapter(env_rt)
        s_rt = ad_rt.reset(clobber_start=True)
        for st in range(15):
            a_rt = ag_rt.select_action(s_rt, remaining_steps=15 - st)
            ns_rt, r_rt, d_rt = ad_rt.step(a_rt)
            ag_rt.observe(s_rt, a_rt, ns_rt, reward=r_rt, done=d_rt)
            s_rt = ns_rt
            if d_rt:
                break
        blob = ag_rt.export_persistent_state()
        sha1 = hashlib.sha256(blob).hexdigest()
        clone = TrainedOperatorAgent(TrainedCoreConfig(seed=seed, core_type=ctype))
        clone.import_persistent_state(blob)
        sha2 = clone.persistent_state_sha256()
        rt_audit[key] = {
            "persistent_bytes": len(blob),
            "budget_bytes": PERSISTENT_BUDGET_BYTES,
            "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
            "roundtrip_sha_exact": sha1 == sha2,
        }
    sci["persistence_roundtrip_audit"] = {
        **rt_audit["trained_core_full"],
        "by_variant": rt_audit,
    }

    rt["wall_seconds"] = round(time.perf_counter() - t_wall0, 4)
    rt["parent_cpu_seconds"] = round(time.process_time() - t_parent_cpu0, 4)
    rt["aggregate_worker_cpu_seconds"] = round(agg_worker_cpu, 4)
    rt["max_worker_peak_rss_kb"] = max_worker_rss
    return sci, rt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase H-Op-v5 Evaluation Runner")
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
        "contract": "docs/phase-h-op-v5-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "trained_core_sha256": audit["trained_core_freeze"]["core_sha256"],
        "general_core_sha256": audit["general_core_freeze"]["core_sha256"],
        "core_freeze_verified": audit["core_freeze_verified"],
        "adapter_audits": audit["adapter_audits"],
        "per_seed": sci_by_seed,
    }

    runtime_payload = {
        "contract": "docs/phase-h-op-v5-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "git_at_start": git_start,
        "git_at_end": _git_info(),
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

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sci_path = reports_dir / f"phase-h-op-v5-{args.mode}.json.gz"
    rt_path = reports_dir / f"phase-h-op-v5-{args.mode}-runtime.json"

    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(scientific_payload, sort_keys=True, indent=2).encode("utf-8"))
    rt_path.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2), encoding="utf-8")
    print(f"\nWrote deterministic scientific receipt: {sci_path} ({sci_path.stat().st_size} B)")
    print(f"Wrote runtime receipt:                 {rt_path}")


if __name__ == "__main__":
    main()
