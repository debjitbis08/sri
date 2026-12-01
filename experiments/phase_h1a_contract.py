"""Phase H.1a Frozen-Core Evaluation & Ablation Runner (`docs/phase-h1a-contract.md`).

Enforces:
  1. Strict SHA-256 lock on `src/general_core/` (`FROZEN_CORE_SHA256`, commit 514228a).
  2. Static LOC (< 120) and AST audit on every I/O adapter in `experiments/adapters/`.
  3. Unseen H.1a-Core (`Alien-H1a`, `Official SymbolicAlchemy`, `MiniGrid DoorKey/Unlock`)
     and H.1a-Prompt (`BabyAI GoToObj/GoToLocal/PickupLoc`) evaluation across all
     mandatory baselines and mechanism ablations (Section 5.2).
  4. Raw-boundary `RelStateScrambler` invariance audit (`0.000` delta).
  5. `< 5 MiB` persistent serialization & bit-exact round-trip audit.
  6. Separate deterministic scientific `.json.gz` and `-runtime.json` receipts
     (`docs/computation-reporting.md`).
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import phase_g2_v2_envs as G2E
from experiments.adapters.alien_h1a_adapter import AlienH1aAdapter
from experiments.adapters.babyai_adapter import BabyAIAdapter
from experiments.adapters.symbolic_alchemy_adapter import SymbolicAlchemyAdapter
from experiments.phase_h1a_alien_envs import AlchemyCraftEnv, BoxPushEnv
from src.general_core import (
    ActionCall,
    CoreConfig,
    GeneralCoreAgent,
    PERSISTENT_BUDGET_BYTES,
    RelStateScrambler,
    audit_adapter_file,
    compute_core_sha256,
)

FROZEN_CORE_SHA256 = "e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59"
SMOKE_SEEDS: tuple[int, ...] = (522,)
CONFIRM_SEEDS: tuple[int, ...] = (736, 737, 738, 739, 740)

ADAPTER_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "experiments" / "adapters" / "alien_h1a_adapter.py",
    REPO_ROOT / "experiments" / "adapters" / "symbolic_alchemy_adapter.py",
    REPO_ROOT / "experiments" / "adapters" / "babyai_adapter.py",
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


def verify_freeze_and_adapters() -> dict[str, Any]:
    core_info = compute_core_sha256()
    if core_info["core_sha256"] != FROZEN_CORE_SHA256:
        raise RuntimeError(
            f"FREEZE VIOLATION: src/general_core/ SHA-256 is {core_info['core_sha256']}, "
            f"expected frozen {FROZEN_CORE_SHA256}!"
        )
    adapter_audits = [audit_adapter_file(p, max_loc=120) for p in ADAPTER_PATHS]
    failed = [a for a in adapter_audits if not a["passed"]]
    if failed:
        raise RuntimeError(f"ADAPTER AUDIT FAILED: {failed}")
    return {
        "core_freeze": core_info,
        "core_freeze_verified": True,
        "adapter_audits": adapter_audits,
    }


# ---------------------------------------------------------------------------
# Episode Runners for Each Unseen World
# ---------------------------------------------------------------------------

def _run_alien_boxpush(
    config: CoreConfig,
    seed: int,
    *,
    n_episodes: int = 10,
    max_steps: int = 40,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = GeneralCoreAgent(config)
    scrambler = RelStateScrambler(seed=seed * 101 + 7, scramble_coords=True) if scramble else None
    step_latencies: list[float] = []
    solved_flags: list[int] = []
    total_steps = 0

    for ep in range(n_episodes):
        agent.episode_reset()
        env = BoxPushEnv(seed=seed * 1000 + ep, size=6)
        adapter = AlienH1aAdapter(env)
        raw_s = adapter.reset()
        solved = False
        for step in range(max_steps):
            s = scrambler.scramble_state(raw_s) if scrambler else raw_s
            t0 = time.perf_counter()
            act = agent.select_action(s, remaining_steps=max_steps - step)
            step_latencies.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            raw_s = raw_ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)

    stats = agent.collect_stats()
    return {
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[n_episodes // 2 :]) / max(1, len(solved_flags[n_episodes // 2 :])), 6),
        "solved_count": sum(solved_flags),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "soundness_violations": stats["planner"]["soundness_violations"],
        "persistent_bytes": stats["persistent_bytes"],
        "persistent_sha256": stats["persistent_sha256"],
        "_latencies": step_latencies,
        "_stats": stats,
    }


def _run_alien_alchemycraft(
    config: CoreConfig,
    seed: int,
    *,
    n_episodes: int = 10,
    max_steps: int = 30,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = GeneralCoreAgent(config)
    scrambler = RelStateScrambler(seed=seed * 103 + 11, scramble_coords=True) if scramble else None
    step_latencies: list[float] = []
    solved_flags: list[int] = []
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
            step_latencies.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            agent.observe(s, act, ns, reward=r, done=d)
            total_steps += 1
            raw_s = raw_ns
            if d:
                solved = r > 0.0
                break
        solved_flags.append(1 if solved else 0)

    stats = agent.collect_stats()
    return {
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[n_episodes // 2 :]) / max(1, len(solved_flags[n_episodes // 2 :])), 6),
        "solved_count": sum(solved_flags),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "snlp_threats_resolved": stats["planner"]["snlp_threats_resolved"],
        "soundness_violations": stats["planner"]["soundness_violations"],
        "persistent_bytes": stats["persistent_bytes"],
        "_latencies": step_latencies,
        "_stats": stats,
    }


def _run_symbolic_alchemy(
    config: CoreConfig,
    seed: int,
    *,
    n_episodes: int = 12,
    num_trials: int = 10,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = GeneralCoreAgent(config)
    scrambler = RelStateScrambler(seed=seed * 107 + 13, scramble_coords=False) if scramble else None
    step_latencies: list[float] = []
    ep_rewards: list[float] = []
    oracle_rewards: list[float] = []
    total_steps = 0

    for ep in range(n_episodes):
        agent.episode_reset()
        ep_seed = seed * 1000 + ep
        session = G2E.OfficialSymbolicAlchemySession(seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20)
        adapter = SymbolicAlchemyAdapter(session)

        # Compute exact single-episode oracle upper bound (yardstick only, never shown to agent!)
        if ep >= 2 and not scramble:
            opt_tot = float(
                G2E.eval_official_alchemy_exact_oracle(
                    seed=ep_seed, num_trials=num_trials, max_steps_per_trial=20
                )
            )
            oracle_rewards.append(opt_tot)

        ep_rew = 0.0
        while not session.done():
            obs = session.current_obs()
            rem_trials = max(1, num_trials - obs.trial_number)
            rem_steps = max(1, obs.max_steps_per_trial - obs.steps_this_trial)
            raw_s = adapter.current_state()
            s = scrambler.scramble_state(raw_s) if scrambler else raw_s
            t0 = time.perf_counter()
            act = agent.select_action(
                s,
                remaining_steps=rem_steps,
                remaining_trials_in_episode=rem_trials,
            )
            step_latencies.append(time.perf_counter() - t0)
            raw_act = scrambler.unscramble_action(act) if scrambler else act
            raw_ns, r, d = adapter.step(raw_act)
            ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
            agent.observe(s, act, ns, reward=r, done=d)
            ep_rew += r
            total_steps += 1

        ep_rewards.append(ep_rew)

    eval_rews = ep_rewards[2:]
    mean_eval = sum(eval_rews) / max(1, len(eval_rews))
    mean_oracle = sum(oracle_rewards) / max(1, len(oracle_rewards)) if oracle_rewards else 0.0
    stats = agent.collect_stats()
    return {
        "mean_reward_all": round(sum(ep_rewards) / max(1, len(ep_rewards)), 6),
        "mean_reward_eval": round(mean_eval, 6),
        "oracle_mean_reward": round(mean_oracle, 6) if oracle_rewards else None,
        "oracle_ratio": round(mean_eval / mean_oracle, 6) if mean_oracle > 1e-9 else None,
        "scope_splits": stats["inducer"]["scope_splits"],
        "probes_selected": stats["prober"]["probes_selected"],
        "total_steps": total_steps,
        "persistent_bytes": stats["persistent_bytes"],
        "_latencies": step_latencies,
        "_stats": stats,
    }


def _run_babyai_suite(
    config: CoreConfig,
    seed: int,
    *,
    level_name: str,
    mode: str,  # "structural" | "prompt"
    n_episodes: int = 12,
    max_steps: int = 60,
    scramble: bool = False,
) -> dict[str, Any]:
    agent = GeneralCoreAgent(config)
    scrambler = RelStateScrambler(seed=seed * 109 + 17, scramble_coords=True) if scramble else None
    vocab: dict[str, int] = {}
    adapter = BabyAIAdapter(level_name, mode=mode, n_actions=6, vocab=vocab)
    step_latencies: list[float] = []
    solved_flags: list[int] = []
    total_steps = 0

    try:
        for ep in range(n_episodes):
            agent.episode_reset()
            raw_s = adapter.reset(seed=seed * 1000 + ep)
            solved = False
            for step in range(max_steps):
                s = scrambler.scramble_state(raw_s) if scrambler else raw_s
                t0 = time.perf_counter()
                act = agent.select_action(s, remaining_steps=max_steps - step)
                step_latencies.append(time.perf_counter() - t0)
                raw_act = scrambler.unscramble_action(act) if scrambler else act
                raw_ns, r, d = adapter.step(raw_act)
                ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
                agent.observe(s, act, ns, reward=r, done=d)
                total_steps += 1
                raw_s = raw_ns
                if d:
                    solved = r > 0.0
                    break
            solved_flags.append(1 if solved else 0)
    finally:
        adapter.close()

    half = n_episodes // 2
    stats = agent.collect_stats()
    return {
        "level": level_name,
        "mode": mode,
        "solve_rate_all": round(sum(solved_flags) / max(1, len(solved_flags)), 6),
        "solve_rate_late": round(sum(solved_flags[half:]) / max(1, len(solved_flags[half:])), 6),
        "solved_count": sum(solved_flags),
        "n_episodes": n_episodes,
        "total_steps": total_steps,
        "soundness_violations": stats["planner"]["soundness_violations"],
        "cutset_escalations": stats["planner"]["cutset_escalations"],
        "cegar_refinements": stats["planner"]["cegar_refinements"],
        "persistent_bytes": stats["persistent_bytes"],
        "_latencies": step_latencies,
        "_stats": stats,
    }


def _strip_runtime(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _latency_summary(lats: list[float]) -> dict[str, Any]:
    if not lats:
        return {"count": 0, "p50_ms": None, "p99_ms": None, "mean_ms": None}
    arr = np.array(lats, dtype=np.float64) * 1000.0
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def run_seed(seed: int, *, fast_smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all unseen H.1a worlds, mandatory baselines, ablations, & audits for one seed."""
    t_seed_wall = time.perf_counter()
    t_seed_cpu = time.process_time()

    n_ep_alien = 8 if fast_smoke else 10
    n_ep_alch = 6 if fast_smoke else 10
    n_ep_b_struct = 8 if fast_smoke else 10
    n_ep_b_prompt = 16 if fast_smoke else 20

    variants: dict[str, CoreConfig] = {
        "general_core_full": CoreConfig(seed=seed),
        "random_legal": CoreConfig(seed=seed, prober_mode="random"),
        "matched_epsilon_greedy": CoreConfig(seed=seed, prober_mode="epsilon_greedy", epsilon=0.2),
        "matched_fixed_k_explore": CoreConfig(seed=seed, prober_mode="fixed_k_explore", fixed_k=8),
        "non_lifted_tabular": CoreConfig(seed=seed, non_lifted_tabular=True),
        "position_only_wavefront_no_cegar": CoreConfig(seed=seed, position_only_wavefront_no_cegar=True),
        "ac3_no_snlp_threats": CoreConfig(seed=seed, ac3_no_snlp_threats=True),
        "no_null_h0_no_recovery": CoreConfig(seed=seed, enable_null_recovery=False),
        "naive_relstate_astar": CoreConfig(seed=seed, naive_relstate_astar=True, astar_max_expansions=250),
    }

    sci: dict[str, Any] = {
        "seed": seed,
        "h1a_core": {},
        "h1a_prompt": {},
        "alien_id_scrambling_audit": {},
        "persistence_roundtrip_audit": {},
    }
    rt: dict[str, Any] = {
        "seed": seed,
        "latencies_ms": {},
        "phase_wall_s": {},
        "operation_counts": {},
    }

    # --- 1. H.1a-Core: Alien-H1a (BoxPush & AlchemyCraft) ---
    sci["h1a_core"]["alien_boxpush"] = {}
    sci["h1a_core"]["alien_alchemycraft"] = {}
    for vname in (
        "general_core_full",
        "random_legal",
        "matched_epsilon_greedy",
        "non_lifted_tabular",
        "position_only_wavefront_no_cegar",
        "ac3_no_snlp_threats",
        "naive_relstate_astar",
    ):
        t0 = time.perf_counter()
        res_bp = _run_alien_boxpush(variants[vname], seed, n_episodes=n_ep_alien)
        rt["phase_wall_s"][f"boxpush_{vname}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"boxpush_{vname}"] = _latency_summary(res_bp["_latencies"])
        rt["operation_counts"][f"boxpush_{vname}"] = res_bp["_stats"]
        sci["h1a_core"]["alien_boxpush"][vname] = _strip_runtime(res_bp)
        print(f"  [s={seed}] boxpush/{vname}: late={res_bp['solve_rate_late']} ({rt['phase_wall_s'][f'boxpush_{vname}']}s)", flush=True)

        t0 = time.perf_counter()
        res_ac = _run_alien_alchemycraft(variants[vname], seed, n_episodes=n_ep_alien)
        rt["phase_wall_s"][f"alchemycraft_{vname}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"alchemycraft_{vname}"] = _latency_summary(res_ac["_latencies"])
        rt["operation_counts"][f"alchemycraft_{vname}"] = res_ac["_stats"]
        sci["h1a_core"]["alien_alchemycraft"][vname] = _strip_runtime(res_ac)
        print(f"  [s={seed}] alchemycraft/{vname}: late={res_ac['solve_rate_late']} ({rt['phase_wall_s'][f'alchemycraft_{vname}']}s)", flush=True)

    # --- 2. H.1a-Core: Official Untouched SymbolicAlchemy ---
    sci["h1a_core"]["symbolic_alchemy"] = {}
    for vname in (
        "general_core_full",
        "random_legal",
        "matched_epsilon_greedy",
        "matched_fixed_k_explore",
        "non_lifted_tabular",
        "no_null_h0_no_recovery",
    ):
        t0 = time.perf_counter()
        res_al = _run_symbolic_alchemy(variants[vname], seed, n_episodes=n_ep_alch)
        rt["phase_wall_s"][f"symbolic_alchemy_{vname}"] = round(time.perf_counter() - t0, 4)
        rt["latencies_ms"][f"symbolic_alchemy_{vname}"] = _latency_summary(res_al["_latencies"])
        rt["operation_counts"][f"symbolic_alchemy_{vname}"] = res_al["_stats"]
        sci["h1a_core"]["symbolic_alchemy"][vname] = _strip_runtime(res_al)
        print(f"  [s={seed}] alchemy/{vname}: eval={res_al['mean_reward_eval']} oracle={res_al['oracle_mean_reward']} ({rt['phase_wall_s'][f'symbolic_alchemy_{vname}']}s)", flush=True)

    # --- 3. H.1a-Core: BabyAI / MiniGrid Structural (DoorKey-5x5 & Unlock) ---
    for lvl_key, lvl_name in (
        ("minigrid_doorkey_5x5", "MiniGrid-DoorKey-5x5-v0"),
        ("minigrid_unlock", "MiniGrid-Unlock-v0"),
    ):
        sci["h1a_core"][lvl_key] = {}
        for vname in (
            "general_core_full",
            "random_legal",
            "matched_epsilon_greedy",
            "non_lifted_tabular",
            "position_only_wavefront_no_cegar",
            "ac3_no_snlp_threats",
            "naive_relstate_astar",
        ):
            t0 = time.perf_counter()
            res_b = _run_babyai_suite(
                variants[vname],
                seed,
                level_name=lvl_name,
                mode="structural",
                n_episodes=n_ep_b_struct,
                max_steps=60,
            )
            rt["phase_wall_s"][f"{lvl_key}_{vname}"] = round(time.perf_counter() - t0, 4)
            rt["latencies_ms"][f"{lvl_key}_{vname}"] = _latency_summary(res_b["_latencies"])
            rt["operation_counts"][f"{lvl_key}_{vname}"] = res_b["_stats"]
            sci["h1a_core"][lvl_key][vname] = _strip_runtime(res_b)
            print(f"  [s={seed}] {lvl_key}/{vname}: late={res_b['solve_rate_late']} ({rt['phase_wall_s'][f'{lvl_key}_{vname}']}s)", flush=True)

    # --- 4. H.1a-Prompt: BabyAI Prompt Suite (GoToObj, GoToLocal, PickupLoc) ---
    for lvl_key, lvl_name in (
        ("babyai_goto_obj", "BabyAI-GoToObj-v0"),
        ("babyai_goto_local", "BabyAI-GoToLocal-v0"),
        ("babyai_pickup_loc", "BabyAI-PickupLoc-v0"),
    ):
        sci["h1a_prompt"][lvl_key] = {}
        for vname in ("general_core_full", "random_legal"):
            t0 = time.perf_counter()
            res_p = _run_babyai_suite(
                variants[vname],
                seed,
                level_name=lvl_name,
                mode="prompt",
                n_episodes=n_ep_b_prompt,
                max_steps=60,
            )
            rt["phase_wall_s"][f"{lvl_key}_{vname}"] = round(time.perf_counter() - t0, 4)
            rt["latencies_ms"][f"{lvl_key}_{vname}"] = _latency_summary(res_p["_latencies"])
            rt["operation_counts"][f"{lvl_key}_{vname}"] = res_p["_stats"]
            sci["h1a_prompt"][lvl_key][vname] = _strip_runtime(res_p)
            print(f"  [s={seed}] {lvl_key}/{vname}: late={res_p['solve_rate_late']} ({rt['phase_wall_s'][f'{lvl_key}_{vname}']}s)", flush=True)

    # --- 5. Raw-Boundary Alien-ID Scrambling Audit (0.000 delta) ---
    scr_bp = _run_alien_boxpush(variants["general_core_full"], seed, n_episodes=n_ep_alien, scramble=True)
    scr_al = _run_symbolic_alchemy(variants["general_core_full"], seed, n_episodes=n_ep_alch, scramble=True)
    scr_dk = _run_babyai_suite(
        variants["general_core_full"],
        seed,
        level_name="MiniGrid-DoorKey-5x5-v0",
        mode="structural",
        n_episodes=n_ep_b_struct,
        max_steps=60,
        scramble=True,
    )
    scr_pr = _run_babyai_suite(
        variants["general_core_full"],
        seed,
        level_name="BabyAI-GoToObj-v0",
        mode="prompt",
        n_episodes=n_ep_b_prompt,
        max_steps=60,
        scramble=True,
    )
    sci["alien_id_scrambling_audit"] = {
        "boxpush_delta": round(
            abs(sci["h1a_core"]["alien_boxpush"]["general_core_full"]["solve_rate_all"] - scr_bp["solve_rate_all"]), 6
        ),
        "symbolic_alchemy_delta": round(
            abs(sci["h1a_core"]["symbolic_alchemy"]["general_core_full"]["mean_reward_all"] - scr_al["mean_reward_all"]), 6
        ),
        "doorkey_delta": round(
            abs(sci["h1a_core"]["minigrid_doorkey_5x5"]["general_core_full"]["solve_rate_all"] - scr_dk["solve_rate_all"]), 6
        ),
        "prompt_goto_delta": round(
            abs(sci["h1a_prompt"]["babyai_goto_obj"]["general_core_full"]["solve_rate_all"] - scr_pr["solve_rate_all"]), 6
        ),
    }

    # --- 6. Persistent Serialization (< 5 MiB) & Exact Round-Trip Audit ---
    agent_rt = GeneralCoreAgent(CoreConfig(seed=seed))
    env_rt = AlchemyCraftEnv(seed=seed * 77)
    ad_rt = AlienH1aAdapter(env_rt)
    s_rt = ad_rt.reset(clobber_start=True)
    for st in range(15):
        a_rt = agent_rt.select_action(s_rt, remaining_steps=15 - st)
        ns_rt, r_rt, d_rt = ad_rt.step(a_rt)
        agent_rt.observe(s_rt, a_rt, ns_rt, reward=r_rt, done=d_rt)
        s_rt = ns_rt
        if d_rt:
            break
    blob = agent_rt.export_persistent_state()
    sha1 = hashlib.sha256(blob).hexdigest()
    clone = GeneralCoreAgent(CoreConfig(seed=seed))
    clone.import_persistent_state(blob)
    sha2 = clone.persistent_state_sha256()
    sci["persistence_roundtrip_audit"] = {
        "persistent_bytes": len(blob),
        "budget_bytes": PERSISTENT_BUDGET_BYTES,
        "within_budget": len(blob) < PERSISTENT_BUDGET_BYTES,
        "roundtrip_sha_exact": sha1 == sha2,
        "episodic_bindings_zero_after_import": len(clone.inducer.episodic_bindings) == 0,
    }

    rt["wall_seconds"] = round(time.perf_counter() - t_seed_wall, 4)
    rt["cpu_seconds"] = round(time.process_time() - t_seed_cpu, 4)
    rt["peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return sci, rt


def _worker_run_seed(args: tuple[int, bool]) -> tuple[dict[str, Any], dict[str, Any]]:
    seed, fast_smoke = args
    return run_seed(seed, fast_smoke=fast_smoke)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase H.1a Frozen-Core Evaluation Runner")
    parser.add_argument("--mode", choices=("smoke", "confirm"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    t_start_wall = time.perf_counter()
    audit = verify_freeze_and_adapters()
    seeds = SMOKE_SEEDS if args.mode == "smoke" else CONFIRM_SEEDS
    fast_smoke = args.mode == "smoke"

    if args.workers > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            results = list(ex.map(_worker_run_seed, [(s, fast_smoke) for s in seeds]))
    else:
        results = [run_seed(s, fast_smoke=fast_smoke) for s in seeds]

    sci_by_seed = {sci["seed"]: sci for sci, _ in results}
    rt_by_seed = {rt["seed"]: rt for _, rt in results}

    # Aggregate deterministic scientific summary across seeds
    scientific_payload = {
        "contract": "docs/phase-h1a-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "core_sha256": audit["core_freeze"]["core_sha256"],
        "core_freeze_verified": audit["core_freeze_verified"],
        "adapter_audits": audit["adapter_audits"],
        "per_seed": sci_by_seed,
    }

    runtime_payload = {
        "contract": "docs/phase-h1a-contract.md",
        "mode": args.mode,
        "seeds": list(seeds),
        "git": _git_info(),
        "core_sha256": audit["core_freeze"]["core_sha256"],
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workers": args.workers,
        "total_wall_seconds": round(time.perf_counter() - t_start_wall, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["cpu_seconds"] for _, r in results), 4),
        "max_worker_peak_rss_kb": max(r["peak_rss_kb"] for _, r in results),
        "per_seed": rt_by_seed,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = "phase-h1a-smoke" if args.mode == "smoke" else "phase-h1a-confirm"
    sci_path = reports_dir / f"{stem}.json.gz"
    rt_path = reports_dir / f"{stem}-runtime.json"

    with gzip.GzipFile(sci_path, "wb", mtime=0) as gz:
        gz.write(json.dumps(scientific_payload, sort_keys=True, indent=2).encode("utf-8"))
    rt_path.write_text(json.dumps(runtime_payload, sort_keys=True, indent=2), encoding="utf-8")

    print(f"Wrote deterministic results: {sci_path} ({sci_path.stat().st_size} B)")
    print(f"Wrote runtime receipt:       {rt_path}")
    for s in seeds:
        sc = sci_by_seed[s]
        print(f"\n=== Seed {s} Summary ===")
        for dom, vdict in sc["h1a_core"].items():
            line = ", ".join(
                f"{vn}={vd.get('solve_rate_late', vd.get('mean_reward_eval'))}"
                for vn, vd in vdict.items()
            )
            print(f"  [Core]   {dom:22s}: {line}")
        for dom, vdict in sc["h1a_prompt"].items():
            line = ", ".join(f"{vn}={vd['solve_rate_late']}" for vn, vd in vdict.items())
            print(f"  [Prompt] {dom:22s}: {line}")
        print(f"  [Scramble deltas] {sc['alien_id_scrambling_audit']}")
        print(f"  [Persistence]     {sc['persistence_roundtrip_audit']}")


if __name__ == "__main__":
    main()
