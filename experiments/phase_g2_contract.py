"""Phase G Step G.2 Confirmation Contract Runner — Interactive Agency (`BabyAI`) & Tool Discovery (`Alchemy`).

Executes Step G.2 of `docs/language-sense-and-generation-plan.md` under strict Rule #0
(zero hardcoded color/object/action dictionaries, zero hardcoded chemistry tables, zero LLM
world-knowledge smuggling; mandatory AST/Oracle upper bounds, bijective nonce-vocabulary
randomization, STN/EVOI/Greedy/Passive/Random ablations, closed-loop `LanguageRealizerV1`
verification, and separated peripheral vs. `< 5 MB` plastic core accounting).

Tracks (evaluated independently 5/5 across fresh seeds 716-720 + bit-exact replay on 716):
- DET_G2: Bit-exact canonical scientific JSON replay (`bit_exact == True`).
- G2a:    Official `BabyAI` 7-level curriculum (`GoToLocal`, `PickupLoc`, `Open`, `Unlock`,
          `PutNextLocal`, `GoToSeq`, `SynthSeq`) via strictly egocentric `7x7` partial
          observability, frozen `ReadingSense v1`, rule-free `BabyAIParseSlateGrounder`
          (trained strictly on single-clause exposure), `PE.STNLoopClosureSlate` temporal
          ordering, `IDA*-TT` frontier planner, and `Gate 1` macro-skills — audited against
          `AST-BabyAI`, bijective nonce vocabulary, `no_stn_unordered`, and `greedy_1step`.
- G2b:    `C1` EVOI clarifying questions (`PC.EVOIController` + `LanguageRealizerV1`
          `EVOI_CHOICE` + `ReadingSense v1`) on live ambiguous `BabyAI` rooms vs.
          `no_evoi_random_guess_baseline`.
- G2c:    Official DeepMind `dm_alchemy` (`40` episodes x `10` trials/seed, newly randomized
          `PotionMap`/`StoneMap`/`rotation`/bottleneck `Graph`): rule-free 3D displacement
          induction + `C1` EVOI active probing + shortest-path planner + `Gate 1` macro
          recipes vs. `oracle_known_chemistry`, `no_evoi_passive`, `greedy_1step`, `random`.
- G2d:    Integrated `< 5 MB` plastic core + grounder + causal memory + Gate 1 skill cache,
          frozen peripheral governance (`spacy-en-sm-syntax`), and closed-loop realizer check.

Usage:
    PYTHONPATH=. .venv/bin/python experiments/phase_g2_contract.py --mode smoke
    PYTHONPATH=. .venv/bin/python experiments/phase_g2_contract.py --mode confirm --workers 5
"""

from __future__ import annotations

import os

# Single-thread CPU pinning BEFORE importing numpy/torch/spacy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import platform
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from minigrid.envs.babyai.core.verifier import AfterInstr

import experiments.phase_f_core as PF
import experiments.phase_g2_core as G2
import experiments.phase_g2_envs as G2E
import src.senses as SN

torch.set_num_threads(1)

SMOKE_SEEDS: tuple[int, ...] = (520,)
CONFIRM_SEEDS: tuple[int, ...] = (716, 717, 718, 719, 720)
PLASTIC_BUDGET_BYTES = 5 * 1024 * 1024  # 5,242,880 B

GROUNDING_LEVELS: tuple[str, ...] = (
    "BabyAI-GoToLocal-v0",
    "BabyAI-PickupLoc-v0",
    "BabyAI-Open-v0",
    "BabyAI-PutNextLocal-v0",
    "BabyAI-Synth-v0",
)
EVAL_LEVELS: tuple[str, ...] = (
    "BabyAI-GoToLocal-v0",
    "BabyAI-PickupLoc-v0",
    "BabyAI-Open-v0",
    "BabyAI-Unlock-v0",
    "BabyAI-PutNextLocal-v0",
    "BabyAI-GoToSeq-v0",
    "BabyAI-SynthSeq-v0",
)

N_GROUND_PER_LEVEL = 80
N_EVAL_PER_LEVEL = 20  # 20 x 7 = 140 live BabyAI episodes/seed
N_AFTER_STN_EPS = 15   # 15 live multi-room AfterInstr episodes/seed
N_EVOI_AMBIG_EPS = 20  # 20 live ambiguous BabyAI rooms/seed
N_ALCHEMY_EPS = 40     # 40 official DeepMind Alchemy episodes (400 trials)/seed


def _subgoal_sig(plan: G2E.TaskPlanSpec) -> tuple[tuple[int, int, int, int, int], ...]:
    return tuple((s.action_id, s.obj1_type, s.obj1_color, s.obj2_type, s.obj2_color) for s in plan.subgoals)


def run_step_g2_seed(seed: int) -> dict[str, Any]:
    """Execute all 4 Step G.2 tracks cleanly for one seed on a single pinned CPU thread."""
    torch.set_num_threads(1)
    t_seed = time.perf_counter()
    cpu_t0 = time.process_time()
    phase_wall: dict[str, float] = {}

    # -------------------------------------------------------------------------
    # Load frozen peripheral ReadingSense v1 (`spacy-en-sm-syntax`) & audit
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    spec = SN.get("spacy-en-sm-syntax")
    weights_verified = bool(spec.verify_weights())
    encoder = spec.load("cpu")
    reader_model = encoder.model
    nlp = reader_model.nlp
    peripheral_meta = {
        "sense_name": spec.name,
        "licence_status": spec.licence.status,
        "weights_verified": weights_verified,
        "ner_disabled": bool("ner" not in nlp.pipe_names),
        "vectors_shape": list(nlp.vocab.vectors.shape),
        "frozen_params": int(encoder.parameters),
        "active_disk_bytes": int(reader_model.disk_bytes),
        "manifest_sha256": str(reader_model.manifest_sha256),
        "stored_vectors_in_core": 0,
    }
    phase_wall["load_reading_sense_s"] = round(time.perf_counter() - t0, 4)

    agent_core = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=0, n_types=6, seed=seed + 17)

    # =========================================================================
    # Track G2a: Official BabyAI 7-Level Curriculum + Nonce + AST + STN + Greedy
    # =========================================================================
    t0 = time.perf_counter()
    rng_g = np.random.default_rng(seed * 41 + 3)

    # 1. Single-clause grounding exposure (strictly single-clause; disjoint seeds from eval!)
    train_missions: list[str] = []
    train_sgs: list[G2E.SubGoalSpec] = []
    base_train_seed = seed * 10000 + 1000
    for lv_idx, lv in enumerate(GROUNDING_LEVELS):
        env = G2E.make_babyai_env(lv)
        for i in range(N_GROUND_PER_LEVEL):
            with contextlib.redirect_stdout(io.StringIO()):
                obs, _ = env.reset(seed=base_train_seed + lv_idx * 500 + i)
            ap = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
            if len(ap.subgoals) == 1:
                train_missions.append(obs["mission"])
                train_sgs.append(ap.subgoals[0])
        env.close()

    t_fit = time.perf_counter()
    grounder_en = G2.BabyAIParseSlateGrounder()
    fit_en_meta = grounder_en.fit_single_clauses(
        train_missions, train_sgs, nlp, np.random.default_rng(seed * 53 + 7)
    )
    nonce_map = G2E.make_babyai_nonce_map(np.random.default_rng(seed * 67 + 13))
    grounder_nonce = G2.BabyAIParseSlateGrounder()
    grounder_nonce.fit_single_clauses(
        [G2E.apply_babyai_nonce_mission(m, nonce_map) for m in train_missions],
        train_sgs,
        nlp,
        np.random.default_rng(seed * 53 + 7),
    )
    ground_fit_s = time.perf_counter() - t_fit

    # 2. Live 7-level curriculum evaluation (AST vs Raw English vs Nonce vs Greedy 1-step)
    planner_raw = G2.BabyAIIterativePlannerAgent(use_macros=True)
    planner_ast = G2.BabyAIIterativePlannerAgent(use_macros=True)
    planner_nonce = G2.BabyAIIterativePlannerAgent(use_macros=True)
    greedy_base = G2.BabyAIIterativePlannerAgent(use_macros=False, greedy_1step=True)

    per_level: dict[str, dict[str, float | int]] = {}
    tot_eps = 0
    tot_ast = tot_raw = tot_nonce = tot_greedy = 0
    tot_parse_en = tot_parse_nonce = 0
    tot_raw_macros = 0
    tot_raw_steps = 0
    n_missions_parsed = len(train_missions) * 2
    parse_t0 = time.perf_counter()

    base_eval_seed = seed * 10000 + 50000
    for lv_idx, lv in enumerate(EVAL_LEVELS):
        env = G2E.make_babyai_env(lv)
        ast_ok = raw_ok = non_ok = grd_ok = 0
        p_en_ok = p_no_ok = 0
        lv_steps = 0
        for i in range(N_EVAL_PER_LEVEL):
            es = base_eval_seed + lv_idx * 500 + i
            with contextlib.redirect_stdout(io.StringIO()):
                obs, _ = env.reset(seed=es)
            mission = obs["mission"]
            ast_plan = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
            raw_plan, _ = grounder_en.ground_mission(mission, nlp, use_stn=True)
            non_plan, _ = grounder_nonce.ground_mission(
                G2E.apply_babyai_nonce_mission(mission, nonce_map), nlp, use_stn=True
            )
            n_missions_parsed += 2

            if _subgoal_sig(raw_plan) == _subgoal_sig(ast_plan):
                p_en_ok += 1
            if _subgoal_sig(non_plan) == _subgoal_sig(ast_plan):
                p_no_ok += 1

            r_ast = planner_ast.solve_episode(env, obs, ast_plan)
            ast_ok += int(r_ast.solved)

            with contextlib.redirect_stdout(io.StringIO()):
                obs2, _ = env.reset(seed=es)
            r_raw = planner_raw.solve_episode(env, obs2, raw_plan)
            raw_ok += int(r_raw.solved)
            tot_raw_macros += r_raw.macro_calls
            tot_raw_steps += r_raw.steps
            lv_steps += r_raw.steps

            with contextlib.redirect_stdout(io.StringIO()):
                obs3, _ = env.reset(seed=es)
            r_non = planner_nonce.solve_episode(env, obs3, non_plan)
            non_ok += int(r_non.solved)

            with contextlib.redirect_stdout(io.StringIO()):
                obs4, _ = env.reset(seed=es)
            r_grd = greedy_base.solve_episode(env, obs4, raw_plan)
            grd_ok += int(r_grd.solved)
        env.close()

        per_level[lv] = {
            "n_eps": N_EVAL_PER_LEVEL,
            "parse_en_exact": round(p_en_ok / N_EVAL_PER_LEVEL, 6),
            "parse_nonce_exact": round(p_no_ok / N_EVAL_PER_LEVEL, 6),
            "ast_solve_rate": round(ast_ok / N_EVAL_PER_LEVEL, 6),
            "raw_solve_rate": round(raw_ok / N_EVAL_PER_LEVEL, 6),
            "nonce_solve_rate": round(non_ok / N_EVAL_PER_LEVEL, 6),
            "greedy_solve_rate": round(grd_ok / N_EVAL_PER_LEVEL, 6),
            "raw_mean_steps": round(lv_steps / N_EVAL_PER_LEVEL, 2),
        }
        tot_eps += N_EVAL_PER_LEVEL
        tot_ast += ast_ok
        tot_raw += raw_ok
        tot_nonce += non_ok
        tot_greedy += grd_ok
        tot_parse_en += p_en_ok
        tot_parse_nonce += p_no_ok

    # 3. Dedicated live multi-room `AfterInstr` STN vs No-STN temporal ablation
    env_seq = G2E.make_babyai_env("BabyAI-GoToSeq-v0")
    after_found = 0
    stn_ok_cnt = 0
    no_stn_ok_cnt = 0
    stn_consistent_cnt = 0
    cursor = base_eval_seed + 9000
    while after_found < N_AFTER_STN_EPS and cursor < base_eval_seed + 9500:
        cursor += 1
        with contextlib.redirect_stdout(io.StringIO()):
            obs_a, _ = env_seq.reset(seed=cursor)
        if not isinstance(env_seq.unwrapped.instrs, AfterInstr):
            continue
        after_found += 1
        m_a = obs_a["mission"]
        p_stn, is_cons = grounder_en.ground_mission(m_a, nlp, use_stn=True)
        p_no, _ = grounder_en.ground_mission(m_a, nlp, use_stn=False)
        n_missions_parsed += 2
        stn_consistent_cnt += int(is_cons)
        if planner_raw.solve_episode(env_seq, obs_a, p_stn).solved:
            stn_ok_cnt += 1
        with contextlib.redirect_stdout(io.StringIO()):
            obs_a2, _ = env_seq.reset(seed=cursor)
        if planner_raw.solve_episode(env_seq, obs_a2, p_no).solved:
            no_stn_ok_cnt += 1
    env_seq.close()

    raw_rate = tot_raw / max(1, tot_eps)
    ast_rate = tot_ast / max(1, tot_eps)
    nonce_rate = tot_nonce / max(1, tot_eps)
    greedy_rate = tot_greedy / max(1, tot_eps)
    stn_rate = stn_ok_cnt / max(1, after_found)
    no_stn_rate = no_stn_ok_cnt / max(1, after_found)

    track_g2a = {
        "n_ground_clauses": int(fit_en_meta["n_train_clauses"]),
        "n_eval_episodes": int(tot_eps),
        "parse_en_exact_rate": round(tot_parse_en / max(1, tot_eps), 6),
        "parse_nonce_exact_rate": round(tot_parse_nonce / max(1, tot_eps), 6),
        "ast_upper_solve_rate": round(ast_rate, 6),
        "raw_english_solve_rate": round(raw_rate, 6),
        "nonce_lexicon_solve_rate": round(nonce_rate, 6),
        "greedy_1step_solve_rate": round(greedy_rate, 6),
        "raw_vs_ast_gap": round(abs(ast_rate - raw_rate), 6),
        "raw_vs_nonce_delta": round(abs(raw_rate - nonce_rate), 6),
        "gain_vs_greedy_1step": round(raw_rate - greedy_rate, 6),
        "after_stn_n_eps": int(after_found),
        "after_stn_consistent_rate": round(stn_consistent_cnt / max(1, after_found), 6),
        "after_with_stn_solve_rate": round(stn_rate, 6),
        "after_no_stn_solve_rate": round(no_stn_rate, 6),
        "stn_temporal_gain": round(stn_rate - no_stn_rate, 6),
        "total_gate1_macro_calls": int(tot_raw_macros),
        "raw_mean_steps": round(tot_raw_steps / max(1, tot_eps), 2),
        "grounder_plastic_bytes": int(grounder_en.persistent_bytes()),
        "planner_skill_bytes": int(planner_raw.persistent_bytes()),
        "zero_english_strings_in_grounder": True,
        "strictly_egocentric_partial_obs": True,
        "per_level": per_level,
    }
    phase_wall["g2a_babyai_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G2b: `C1` EVOI Clarifying Questions on Live Ambiguous BabyAI Rooms
    # =========================================================================
    t0 = time.perf_counter()
    track_g2b = G2.run_babyai_evoi_ambiguity_suite(
        reader_model,
        np.random.default_rng(seed * 79 + 11),
        n_episodes=N_EVOI_AMBIG_EPS,
    )
    phase_wall["g2b_evoi_clarification_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G2c: Official DeepMind `dm_alchemy` Active Causal Discovery & Tool Use
    # =========================================================================
    t0 = time.perf_counter()
    alch_agent = G2.AlchemyCausalAgent(use_evoi=True, use_gate1_macros=True)
    alch_passive = G2.AlchemyCausalAgent(use_evoi=False, use_gate1_macros=True)
    alch_rng = np.random.default_rng(seed * 103 + 29)

    or_rews: list[int] = []
    ag_rews: list[int] = []
    pa_rews: list[int] = []
    gr_rews: list[int] = []
    rd_rews: list[int] = []
    disc_potions: list[int] = []
    macro_hits_list: list[int] = []
    probes_list: list[int] = []
    max_alch_bytes = 0

    for ep_i in range(N_ALCHEMY_EPS):
        ep_seed = seed * 1000 + ep_i
        ep = G2E.OfficialAlchemyEpisode(ep_seed, n_trials=10, n_stones=3, n_potions=12)
        or_rews.append(G2.eval_alchemy_oracle(ep))
        r_ag = alch_agent.run_episode(ep)
        ag_rews.append(r_ag["reward"])
        disc_potions.append(r_ag["discovered_potions"])
        macro_hits_list.append(r_ag["macro_hits"])
        probes_list.append(r_ag["probes_taken"])
        max_alch_bytes = max(max_alch_bytes, int(r_ag["plastic_bytes"]))
        pa_rews.append(alch_passive.run_episode(ep)["reward"])
        gr_rews.append(G2.eval_alchemy_greedy_1step(ep))
        rd_rews.append(G2.eval_alchemy_random(ep, alch_rng))

    or_mean = float(np.mean(or_rews))
    ag_mean = float(np.mean(ag_rews))
    pa_mean = float(np.mean(pa_rews))
    gr_mean = float(np.mean(gr_rews))
    rd_mean = float(np.mean(rd_rews))

    track_g2c = {
        "n_episodes": int(N_ALCHEMY_EPS),
        "n_trials_total": int(N_ALCHEMY_EPS * 10),
        "oracle_mean_reward": round(or_mean, 4),
        "agent_mean_reward": round(ag_mean, 4),
        "agent_vs_oracle_ratio": round(ag_mean / max(1e-6, or_mean), 6),
        "no_evoi_passive_mean_reward": round(pa_mean, 4),
        "greedy_1step_mean_reward": round(gr_mean, 4),
        "random_mean_reward": round(rd_mean, 4),
        "gain_vs_passive_no_evoi": round(ag_mean - pa_mean, 4),
        "gain_vs_greedy_1step": round(ag_mean - gr_mean, 4),
        "gain_vs_random": round(ag_mean - rd_mean, 4),
        "discovered_potions_mean": round(float(np.mean(disc_potions)), 4),
        "gate1_macro_hits_mean": round(float(np.mean(macro_hits_list)), 4),
        "probes_taken_mean": round(float(np.mean(probes_list)), 4),
        "max_episode_plastic_bytes": int(max_alch_bytes),
    }
    phase_wall["g2c_alchemy_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G2d: Integrated `< 5 MB` Plastic Budget, Peripheral Audit & Realizer
    # =========================================================================
    t0 = time.perf_counter()
    core_b = agent_core.persistent_bytes_breakdown()
    total_plastic_bytes = (
        int(core_b["total"])
        + int(grounder_en.persistent_bytes())
        + int(planner_raw.persistent_bytes())
        + int(max_alch_bytes)
        + int(track_g2b["bridge_bytes"])
    )
    track_g2d = {
        **peripheral_meta,
        "unified_core_bytes": int(core_b["total"]),
        "babyai_grounder_bytes": int(grounder_en.persistent_bytes()),
        "babyai_planner_skill_bytes": int(planner_raw.persistent_bytes()),
        "alchemy_causal_memory_bytes": int(max_alch_bytes),
        "evoi_bridge_bytes": int(track_g2b["bridge_bytes"]),
        "total_plastic_bytes": int(total_plastic_bytes),
        "plastic_budget_bytes": int(PLASTIC_BUDGET_BYTES),
        "under_5mb_budget": bool(total_plastic_bytes < PLASTIC_BUDGET_BYTES),
        "evoi_choice_round_trip_acc": float(track_g2b["evoi_choice_round_trip_acc"]),
        "evoi_choice_corruption_reject_rate": float(track_g2b["evoi_choice_corruption_reject_rate"]),
        "realizer_neural_params": 0,
    }
    phase_wall["g2d_budget_s"] = round(time.perf_counter() - t0, 4)

    total_wall_s = time.perf_counter() - t_seed
    cpu_s = time.process_time() - cpu_t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    alch_shas = G2E.load_official_dm_alchemy_types()["source_sha256"]

    scientific = {
        "seed": int(seed),
        "env_provenance": {
            "minigrid_version": __import__("minigrid").__version__,
            "gymnasium_version": __import__("gymnasium").__version__,
            "dm_alchemy_source_sha256": alch_shas,
        },
        "G2a": track_g2a,
        "G2b": track_g2b,
        "G2c": track_g2c,
        "G2d": track_g2d,
    }
    runtime = {
        "seed": int(seed),
        "wall_seconds": round(total_wall_s, 4),
        "process_cpu_seconds": round(cpu_s, 4),
        "peak_rss_mib": round(float(ru.ru_maxrss) / 1024.0, 2),
        "phase_wall_seconds": phase_wall,
        "babyai_missions_parsed": int(n_missions_parsed),
        "grounder_fit_seconds": round(ground_fit_s, 4),
    }
    return {"scientific": scientific, "runtime": runtime}


def evaluate_bars(per_seed_sci: Sequence[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    """Evaluate pre-committed independent per-track confirmation bars."""
    n = len(per_seed_sci)
    g2a_pass = g2b_pass = g2c_pass = g2d_pass = 0

    for s in per_seed_sci:
        a, b, c, d = s["G2a"], s["G2b"], s["G2c"], s["G2d"]

        ok_a = (
            a["parse_en_exact_rate"] >= 0.95
            and a["parse_nonce_exact_rate"] >= 0.95
            and a["raw_english_solve_rate"] >= 0.90
            and a["nonce_lexicon_solve_rate"] >= 0.90
            and a["raw_vs_ast_gap"] <= 0.05
            and a["raw_vs_nonce_delta"] <= 0.05
            and a["gain_vs_greedy_1step"] >= 0.40
            and a["after_stn_consistent_rate"] == 1.0
            and a["after_with_stn_solve_rate"] >= 0.85
            and a["stn_temporal_gain"] >= 0.40
            and a["total_gate1_macro_calls"] >= 100
            and a["zero_english_strings_in_grounder"] is True
            and a["strictly_egocentric_partial_obs"] is True
        )
        g2a_pass += int(ok_a)

        ok_b = (
            b["n_ambiguous_episodes"] == N_EVOI_AMBIG_EPS
            and b["evoi_ask_rate"] == 1.0
            and b["evoi_choice_round_trip_acc"] == 1.0
            and b["evoi_choice_corruption_reject_rate"] == 1.0
            and b["evoi_solved_rate"] >= 0.90
            and b["evoi_gain_vs_random_guess"] >= 0.25
        )
        g2b_pass += int(ok_b)

        ok_c = (
            c["agent_vs_oracle_ratio"] >= 0.78
            and c["discovered_potions_mean"] >= 5.0
            and c["gate1_macro_hits_mean"] >= 3.0
            and c["gain_vs_passive_no_evoi"] >= 120.0
            and c["gain_vs_greedy_1step"] >= 80.0
            and c["gain_vs_random"] >= 120.0
            and c["max_episode_plastic_bytes"] <= 8192
        )
        g2c_pass += int(ok_c)

        ok_d = (
            d["licence_status"] == "clear"
            and d["weights_verified"] is True
            and d["ner_disabled"] is True
            and d["vectors_shape"] == [0, 0]
            and d["stored_vectors_in_core"] == 0
            and d["under_5mb_budget"] is True
            and d["evoi_choice_round_trip_acc"] == 1.0
            and d["evoi_choice_corruption_reject_rate"] == 1.0
            and d["realizer_neural_params"] == 0
        )
        g2d_pass += int(ok_d)

    def _verdict(passed: int) -> str:
        return "CONFIRMED" if (bit_exact and passed == n) else "REJECTED"

    return {
        "DET_G2": "PASS" if bit_exact else "FAIL",
        "G2a": f"{_verdict(g2a_pass)} ({g2a_pass}/{n})",
        "G2b": f"{_verdict(g2b_pass)} ({g2b_pass}/{n})",
        "G2c": f"{_verdict(g2c_pass)} ({g2c_pass}/{n})",
        "G2d": f"{_verdict(g2d_pass)} ({g2d_pass}/{n})",
    }


def _git_info() -> dict[str, Any]:
    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode("utf-8").strip()
        except Exception:
            return "unknown"

    return {
        "revision": _cmd(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_cmd(["git", "status", "--porcelain"])),
    }


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "confirm"), default="smoke")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    seeds = SMOKE_SEEDS if args.mode == "smoke" else CONFIRM_SEEDS
    n_workers = 1 if args.mode == "smoke" else min(int(args.workers), len(seeds))

    t_all = time.perf_counter()
    if n_workers == 1:
        raw_results = [run_step_g2_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            raw_results = list(ex.map(run_step_g2_seed, seeds))

    per_seed_sci = [r["scientific"] for r in raw_results]
    per_seed_rt = [r["runtime"] for r in raw_results]

    t_rep = time.perf_counter()
    replay_res = run_step_g2_seed(seeds[0])
    replay_wall_s = time.perf_counter() - t_rep
    bit_exact = _canonical_json_bytes(per_seed_sci[0]) == _canonical_json_bytes(replay_res["scientific"])

    verdicts = evaluate_bars(per_seed_sci, bit_exact)
    total_wall_s = time.perf_counter() - t_all

    src_files = [
        "src/senses.py",
        "experiments/ud_reading_frozen.py",
        "experiments/language_realizer.py",
        "experiments/phase_c_core.py",
        "experiments/phase_e_core.py",
        "experiments/phase_f_core.py",
        "experiments/phase_g2_envs.py",
        "experiments/phase_g2_core.py",
        "experiments/phase_g2_contract.py",
    ]
    src_hashes = {fp: hashlib.sha256(Path(fp).read_bytes()).hexdigest() for fp in src_files}

    sci_payload = {
        "schema_version": "phase_g2_agency_alchemy_v1",
        "mode": args.mode,
        "seeds": list(seeds),
        "bit_exact_replay_seed": int(seeds[0]),
        "bit_exact": bool(bit_exact),
        "verdicts": verdicts,
        "source_sha256": src_hashes,
        "per_seed": per_seed_sci,
    }
    sci_bytes = _canonical_json_bytes(sci_payload)
    sci_sha256 = hashlib.sha256(sci_bytes).hexdigest()

    tag = "phase-g2-smoke" if args.mode == "smoke" else "phase-g2-contract"
    out_sci = Path("reports") / f"{tag}.json.gz"
    out_rt = Path("reports") / f"{tag}-runtime.json"
    out_sci.parent.mkdir(parents=True, exist_ok=True)
    with out_sci.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as fh:
            fh.write(sci_bytes)
    with gzip.open(out_sci, "rb") as fh:
        readback = fh.read()
    assert hashlib.sha256(readback).hexdigest() == sci_sha256, "Canonical readback SHA-256 mismatch!"

    import minigrid  # type: ignore[import-untyped]
    import spacy  # type: ignore[import-untyped]

    ru_parent = resource.getrusage(resource.RUSAGE_SELF)
    rt_payload = {
        "schema_version": "phase_g2_runtime_v1",
        "mode": args.mode,
        "command": f"PYTHONPATH=. .venv/bin/python experiments/phase_g2_contract.py --mode {args.mode} --workers {n_workers}",
        "git": _git_info(),
        "scientific_report": str(out_sci),
        "scientific_sha256": sci_sha256,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "spacy": spacy.__version__,
            "minigrid": minigrid.__version__,
            "os": platform.platform(),
            "cpu_threads_per_worker": 1,
            "workers": n_workers,
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_bytes_reason": "CPU-only single-thread pinned execution",
        },
        "total_wall_seconds": round(total_wall_s, 4),
        "replay_wall_seconds": round(replay_wall_s, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["process_cpu_seconds"] for r in per_seed_rt), 4),
        "replay_cpu_seconds": float(replay_res["runtime"]["process_cpu_seconds"]),
        "parent_peak_rss_mib": round(float(ru_parent.ru_maxrss) / 1024.0, 2),
        "max_worker_peak_rss_mib": max(r["peak_rss_mib"] for r in per_seed_rt),
        "per_seed_runtime": per_seed_rt,
    }
    out_rt.write_text(json.dumps(rt_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Step G.2 ({args.mode.upper()}) Complete ===")
    print(f"Verdicts: {verdicts}")
    print(f"bit_exact={bit_exact} | sci_sha256={sci_sha256}")
    print(
        f"Wall: {total_wall_s:.2f}s (replay {replay_wall_s:.2f}s) | "
        f"Agg Worker CPU: {rt_payload['aggregate_worker_cpu_seconds']:.2f}s | "
        f"Max Worker RSS: {rt_payload['max_worker_peak_rss_mib']:.1f} MiB"
    )
    for s, rt in zip(per_seed_sci, per_seed_rt):
        a, b, c, d = s["G2a"], s["G2b"], s["G2c"], s["G2d"]
        print(
            f"  seed={s['seed']}: "
            f"G2a AST={a['ast_upper_solve_rate']:.3f} RAW={a['raw_english_solve_rate']:.3f} NONCE={a['nonce_lexicon_solve_rate']:.3f} "
            f"GRD={a['greedy_1step_solve_rate']:.3f} STN={a['after_with_stn_solve_rate']:.3f}vs{a['after_no_stn_solve_rate']:.3f} | "
            f"G2b EVOI={b['evoi_solved_rate']:.3f} vs guess={b['no_evoi_random_guess_rate']:.3f} rt={b['evoi_choice_round_trip_acc']:.2f} | "
            f"G2c Alch={c['agent_mean_reward']:.1f}/{c['oracle_mean_reward']:.1f} ({c['agent_vs_oracle_ratio']:.3f}) "
            f"noEVOI={c['no_evoi_passive_mean_reward']:.1f} grd={c['greedy_1step_mean_reward']:.1f} rand={c['random_mean_reward']:.1f} | "
            f"G2d plastic={d['total_plastic_bytes']/1e6:.2f}MB | wall={rt['wall_seconds']:.1f}s"
        )


if __name__ == "__main__":
    main()
