"""Phase H-Op Frozen-Core Evaluation & Ablation Runner (`docs/phase-h-op-contract.md`).

Enforces:
  1. Strict SHA-256 lock on `src/trained_core/` (`FROZEN_TRAINED_CORE_SHA256`, commit 97fc422)
     AND untouched `src/general_core/` (`FROZEN_GENERAL_CORE_SHA256`).
  2. Static LOC & AST audit on all four I/O adapters in `experiments/adapters/`.
  3. Full unseen §4.1 benchmark suite (`Alien-H1a BoxPush/AlchemyCraft`, official untouched
     `SymbolicAlchemy`, `MiniGrid DoorKey-5x5/Unlock`, `BabyAI GoToObj/GoToLocal/PickupLoc`,
     `CLUTRR` clean graph `k=2..6`, and `NoisySensoryScrambler(sigma=0.15)` track).
  4. All §4.2 mandatory comparators & ablations (`trained_core_full`,
     `untrained_random_weights_core`, `no_meta_relation_discovery`,
     `h1a_v2_neurosymbolic_baseline`, `no_epistemic_prefix_1step_only`,
     `iid_tube_no_reset_envelope`, `random_legal`, and Oracles).
  5. Discrete `RelStateScrambler` invariance & `< 5 MiB` uncompressed round-trip audit.
  6. Separate deterministic `reports/phase-h-op-smoke.json.gz` (`mtime=0`) and
     `reports/phase-h-op-smoke-runtime.json` per `docs/computation-reporting.md`.
"""

from __future__ import annotations

import argparse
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

FROZEN_TRAINED_CORE_SHA256 = "6a77d5ea4c5ff1c480abd56b5e75dfc570d63e746b48708bcbb193f25ea5c113"
FROZEN_GENERAL_CORE_SHA256 = "e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59"
SMOKE_SEEDS: tuple[int, ...] = (523,)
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
    """Evaluate CLUTRR clean graphs (`train k=2,3`, unseen eval `k=3..6`) in frozen `src/trained_core/`."""
    adapter = ClutrrGraphAdapter()
    train_rows = adapter.load_split("train", k_values=(2, 3), limit=200)
    test_rows = adapter.load_split("test", k_values=(3, 4, 5, 6), limit=200)
    all_rels = sorted(adapter.rel_to_id.values())

    rng = random.Random(seed)
    agent = _make_agent(variant, seed)
    assert isinstance(agent, TrainedOperatorAgent)

    # Remap training story graphs into disjoint entity IDs (bounded <= 64 entities for slate audit!)
    # Select balanced k=2 stories covering distinct (r1, r2 -> target) composition rules into a 60-entity training slate
    seen_pairs: dict[tuple[int, int, int], int] = {}
    selected_train: list[dict] = []
    for row in train_rows:
        if row["k"] != 2 or len(row["edges"]) != 2:
            continue
        r1, r2 = row["edges"][0][1], row["edges"][1][1]
        tgt = row["target_rel"]
        key = (r1, r2, tgt)
        if seen_pairs.get(key, 0) < 2 and len(selected_train) < 30:
            seen_pairs[key] = seen_pairs.get(key, 0) + 1
            selected_train.append(row)

    # Pack training triples into entity IDs 0..59 (sliding modulo if > 60) with explicit negatives
    next_ent = 0
    pos_triples: list[tuple[int, int, int]] = []
    for row in selected_train:
        base = next_ent
        # Reuse chain endpoints cleanly inside <= 64 entity working-memory slate
        local_map: dict[int, int] = {}
        edges_mapped = []
        for u, r, v in row["edges"]:
            for x in (u, v):
                if x not in local_map:
                    local_map[x] = next_ent % 60
                    next_ent += 1
            edges_mapped.append((local_map[u], r, local_map[v]))
            pos_triples.append((local_map[u], r, local_map[v]))
        qs = local_map.get(row["query_src"], base % 60)
        qd = local_map.get(row["query_dst"], (base + 2) % 60)
        tgt = row["target_rel"]
        q_triples: list[tuple[int, int, int, bool]] = [(qs, tgt, qd, True)]
        pos_triples.append((qs, tgt, qd))
        # Explicit contrastive negatives on wrong relation labels for the same query pair
        wrong_rels = [r for r in all_rels if r != tgt]
        for wr in rng.sample(wrong_rels, min(4, len(wrong_rels))):
            q_triples.append((qs, wr, qd, False))
        agent.observe_relational_episode(edges_mapped, q_triples, online_update=False)

    # Also register any unseen test relation IDs as slots
    for r in all_rels:
        agent.substrate.ensure_relation_slot(r)

    t_tr0 = time.perf_counter()
    train_info = agent.consolidate_relational_and_discover(steps=60, lr=0.025)
    train_wall = time.perf_counter() - t_tr0

    # Evaluate on unseen k=3..6 test episodes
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
        "n_eval": len(all_hits),
        "per_k_accuracy": {str(k): round(sum(v) / max(1, len(v)), 6) for k, v in sorted(by_k.items())},
        "n_meta_discovered": int(train_info["n_meta_discovered"]),
        "meta_counts": tel.get("meta_counts"),
        "basis_delta_norm": tel.get("basis_delta_norm"),
        "persistent_bytes": tel["persistent_bytes"],
        "_train_wall_s": round(train_wall, 4),
        "_latencies": lats,
        "_telemetry": tel,
    }


def run_seed(seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    sci: dict[str, Any] = {
        "seed": seed,
        "interactive_core": {},
        "prompt_suite": {},
        "clutrr_meta_slice": {},
        "noisy_sensory_track": {},
        "alien_id_scrambling_audit": {},
        "persistence_roundtrip_audit": {},
    }
    rt: dict[str, Any] = {
        "seed": seed,
        "phase_wall_s": {},
        "latencies_ms": {},
        "telemetry": {},
    }

    core_variants = (
        "trained_core_full",
        "untrained_random_weights_core",
        "no_meta_relation_discovery",
        "no_epistemic_prefix_1step_only",
        "iid_tube_no_reset_envelope",
        "h1a_v2_neurosymbolic_baseline",
        "random_legal",
    )

    # 1. Alien-H1a BoxPush & AlchemyCraft
    sci["interactive_core"]["alien_boxpush"] = {}
    sci["interactive_core"]["alien_alchemycraft"] = {}
    for v in core_variants:
        t0 = time.perf_counter()
        res_bp = _run_alien_boxpush(v, seed, n_episodes=8)
        rt["phase_wall_s"][f"boxpush_{v}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"boxpush_{v}"] = _latency_summary(res_bp["_latencies"])
        rt["telemetry"][f"boxpush_{v}"] = res_bp["_telemetry"]
        sci["interactive_core"]["alien_boxpush"][v] = _strip_runtime(res_bp)
        print(f"  [s={seed}] boxpush/{v}: late={res_bp['solve_rate_late']} ({rt['phase_wall_s'][f'boxpush_{v}']}s)", flush=True)

        t0 = time.perf_counter()
        res_ac = _run_alien_alchemycraft(v, seed, n_episodes=8)
        rt["phase_wall_s"][f"alchemycraft_{v}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"alchemycraft_{v}"] = _latency_summary(res_ac["_latencies"])
        rt["telemetry"][f"alchemycraft_{v}"] = res_ac["_telemetry"]
        sci["interactive_core"]["alien_alchemycraft"][v] = _strip_runtime(res_ac)
        print(f"  [s={seed}] alchemycraft/{v}: late={res_ac['solve_rate_late']} ({rt['phase_wall_s'][f'alchemycraft_{v}']}s)", flush=True)

    # 2. Official Untouched SymbolicAlchemy
    sci["interactive_core"]["symbolic_alchemy"] = {}
    for v in (
        "trained_core_full",
        "untrained_random_weights_core",
        "no_meta_relation_discovery",
        "h1a_v2_neurosymbolic_baseline",
        "random_legal",
    ):
        t0 = time.perf_counter()
        res_al = _run_symbolic_alchemy(v, seed, n_episodes=6, num_trials=10)
        rt["phase_wall_s"][f"symbolic_alchemy_{v}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"symbolic_alchemy_{v}"] = _latency_summary(res_al["_latencies"])
        rt["telemetry"][f"symbolic_alchemy_{v}"] = res_al["_telemetry"]
        sci["interactive_core"]["symbolic_alchemy"][v] = _strip_runtime(res_al)
        print(
            f"  [s={seed}] alchemy/{v}: eval={res_al['mean_reward_eval']} oracle={res_al['oracle_mean_reward']} "
            f"meta={res_al.get('meta_counts')} ({rt['phase_wall_s'][f'symbolic_alchemy_{v}']}s)",
            flush=True,
        )

    # 3. MiniGrid Structural (DoorKey-5x5 & Unlock)
    for lvl_key, lvl_name in (
        ("minigrid_doorkey_5x5", "MiniGrid-DoorKey-5x5-v0"),
        ("minigrid_unlock", "MiniGrid-Unlock-v0"),
    ):
        sci["interactive_core"][lvl_key] = {}
        for v in core_variants:
            t0 = time.perf_counter()
            res_mg = _run_babyai_suite(v, seed, level_name=lvl_name, mode="structural", n_episodes=8, max_steps=60)
            rt["phase_wall_s"][f"{lvl_key}_{v}"] = round(time.perf_counter() - t0, 4)
            rt["latencies_ms"][f"{lvl_key}_{v}"] = _latency_summary(res_mg["_latencies"])
            rt["telemetry"][f"{lvl_key}_{v}"] = res_mg["_telemetry"]
            sci["interactive_core"][lvl_key][v] = _strip_runtime(res_mg)
            print(
                f"  [s={seed}] {lvl_key}/{v}: late={res_mg['solve_rate_late']} "
                f"meta={res_mg.get('meta_counts')} ({rt['phase_wall_s'][f'{lvl_key}_{v}']}s)",
                flush=True,
            )

    # 4. BabyAI Prompt Suite (GoToObj, GoToLocal, PickupLoc)
    for lvl_key, lvl_name in (
        ("babyai_goto_obj", "BabyAI-GoToObj-v0"),
        ("babyai_goto_local", "BabyAI-GoToLocal-v0"),
        ("babyai_pickup_loc", "BabyAI-PickupLoc-v0"),
    ):
        sci["prompt_suite"][lvl_key] = {}
        for v in ("trained_core_full", "untrained_random_weights_core", "h1a_v2_neurosymbolic_baseline", "random_legal"):
            t0 = time.perf_counter()
            res_p = _run_babyai_suite(v, seed, level_name=lvl_name, mode="prompt", n_episodes=16, max_steps=60)
            rt["phase_wall_s"][f"{lvl_key}_{v}"] = round(time.perf_counter() - t0, 4)
            rt["latencies_ms"][f"{lvl_key}_{v}"] = _latency_summary(res_p["_latencies"])
            rt["telemetry"][f"{lvl_key}_{v}"] = res_p["_telemetry"]
            sci["prompt_suite"][lvl_key][v] = _strip_runtime(res_p)
            print(f"  [s={seed}] {lvl_key}/{v}: late={res_p['solve_rate_late']} ({rt['phase_wall_s'][f'{lvl_key}_{v}']}s)", flush=True)

    # 5. CLUTRR Clean Graph Meta-Induction Slice (k=2,3 -> k=3..6)
    for v in ("trained_core_full", "untrained_random_weights_core", "no_meta_relation_discovery"):
        t0 = time.perf_counter()
        res_cl = _run_clutrr_meta_slice(v, seed)
        rt["phase_wall_s"][f"clutrr_{v}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"clutrr_{v}"] = _latency_summary(res_cl["_latencies"])
        rt["telemetry"][f"clutrr_{v}"] = res_cl["_telemetry"]
        sci["clutrr_meta_slice"][v] = _strip_runtime(res_cl)
        print(
            f"  [s={seed}] clutrr/{v}: acc={res_cl['accuracy_k3_to_k6']} per_k={res_cl['per_k_accuracy']} "
            f"meta={res_cl['n_meta_discovered']} ({rt['phase_wall_s'][f'clutrr_{v}']}s)",
            flush=True,
        )

    # 6. NoisySensoryScrambler (sigma = 0.15) Track on DoorKey-5x5, BoxPush, GoToObj
    t0 = time.perf_counter()
    ns_dk = _run_babyai_suite("trained_core_full", seed, level_name="MiniGrid-DoorKey-5x5-v0", mode="structural", n_episodes=8, max_steps=60, noisy_sigma=0.15)
    ns_bp = _run_alien_boxpush("trained_core_full", seed, n_episodes=8, noisy_sigma=0.15)
    ns_go = _run_babyai_suite("trained_core_full", seed, level_name="BabyAI-GoToObj-v0", mode="prompt", n_episodes=16, max_steps=60, noisy_sigma=0.15)
    rt["phase_wall_s"]["noisy_sensory_track"] = round(time.perf_counter() - t0, 4)
    sci["noisy_sensory_track"] = {
        "sigma": 0.15,
        "minigrid_doorkey_5x5": _strip_runtime(ns_dk),
        "alien_boxpush": _strip_runtime(ns_bp),
        "babyai_goto_obj": _strip_runtime(ns_go),
    }
    print(
        f"  [s={seed}] noisy(0.15): doorkey={ns_dk['solve_rate_late']} boxpush={ns_bp['solve_rate_late']} "
        f"goto={ns_go['solve_rate_late']} ({rt['phase_wall_s']['noisy_sensory_track']}s)",
        flush=True,
    )

    # 7. Discrete RelStateScrambler Invariance Audit
    t0 = time.perf_counter()
    scr_bp = _run_alien_boxpush("trained_core_full", seed, n_episodes=8, scramble=True)
    scr_dk = _run_babyai_suite("trained_core_full", seed, level_name="MiniGrid-DoorKey-5x5-v0", mode="structural", n_episodes=8, max_steps=60, scramble=True)
    scr_go = _run_babyai_suite("trained_core_full", seed, level_name="BabyAI-GoToObj-v0", mode="prompt", n_episodes=16, max_steps=60, scramble=True)
    rt["phase_wall_s"]["scrambling_audit"] = round(time.perf_counter() - t0, 4)
    sci["alien_id_scrambling_audit"] = {
        "boxpush_delta": round(abs(sci["interactive_core"]["alien_boxpush"]["trained_core_full"]["solve_rate_all"] - scr_bp["solve_rate_all"]), 6),
        "doorkey_delta": round(abs(sci["interactive_core"]["minigrid_doorkey_5x5"]["trained_core_full"]["solve_rate_all"] - scr_dk["solve_rate_all"]), 6),
        "goto_delta": round(abs(sci["prompt_suite"]["babyai_goto_obj"]["trained_core_full"]["solve_rate_all"] - scr_go["solve_rate_all"]), 6),
    }

    # 8. Uncompressed < 5 MiB Persistence & Exact Round-Trip Prediction Audit
    ag_rt = TrainedOperatorAgent(TrainedCoreConfig(seed=seed))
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
    clone = TrainedOperatorAgent(TrainedCoreConfig(seed=seed))
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    sci["persistence_roundtrip_audit"] = {
        "persistent_bytes": len(blob),
        "budget_bytes": PERSISTENT_BUDGET_BYTES,
        "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
        "roundtrip_sha_exact": sha1 == sha2,
    }

    rt["wall_seconds"] = round(time.perf_counter() - t_wall0, 4)
    rt["cpu_seconds"] = round(time.process_time() - t_cpu0, 4)
    rt["peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return sci, rt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase H-Op Evaluation Runner")
    parser.add_argument("--mode", choices=("smoke",), default="smoke")
    args = parser.parse_args()

    t_start = time.perf_counter()
    git_start = _git_info()
    audit = verify_freeze_and_adapters()
    seeds = SMOKE_SEEDS

    results = [run_seed(s) for s in seeds]
    sci_by_seed = {s["seed"]: s for s, _ in results}
    rt_by_seed = {r["seed"]: r for _, r in results}

    scientific_payload = {
        "contract": "docs/phase-h-op-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "trained_core_sha256": audit["trained_core_freeze"]["core_sha256"],
        "general_core_sha256": audit["general_core_freeze"]["core_sha256"],
        "core_freeze_verified": audit["core_freeze_verified"],
        "adapter_audits": audit["adapter_audits"],
        "per_seed": sci_by_seed,
    }

    runtime_payload = {
        "contract": "docs/phase-h-op-contract.md",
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
        "torch_num_threads": torch.get_num_threads(),
        "dtype": "float32",
        "total_wall_seconds": round(time.perf_counter() - t_start, 4),
        "process_cpu_seconds": round(sum(r["cpu_seconds"] for _, r in results), 4),
        "peak_rss_kb": max(r["peak_rss_kb"] for _, r in results),
        "peak_rss_units": "KiB (Linux getrusage RUSAGE_SELF)",
        "per_seed": rt_by_seed,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sci_path = reports_dir / "phase-h-op-smoke.json.gz"
    rt_path = reports_dir / "phase-h-op-smoke-runtime.json"

    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(scientific_payload, sort_keys=True, indent=2).encode("utf-8"))
    rt_path.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2), encoding="utf-8")
    print(f"\nWrote deterministic scientific receipt: {sci_path} ({sci_path.stat().st_size} B)")
    print(f"Wrote runtime receipt:                 {rt_path}")


if __name__ == "__main__":
    main()
