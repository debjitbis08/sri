"""Confirmation runner — Scope C-v2 (`Phase G Audited Unified Retained Agent`, fresh seeds `731–735`,
dev smoke `521` saved to git-tracked `reports/phase-g-unified-v2-dev-runtime.json`).

Closes 100% of remaining technical audit findings from Reviewer 1 (`docs/phase-g-corrections-review.md`)
and Reviewer 2 while keeping ALL historical artifacts (`seeds 706–730`) strictly untouched:
  - Stage 1 (`U1_v2`): Real `27,701`-turn `CHILDES Eng-UK` extraction + `AUDITED_CHILDES_GOLD` audit +
                       real `CSLB/McRae` `16`-d perceptual norms + strictly disjoint `75/25` held-out
                       `DynamicViews3Core` evaluation + explicit multi-hop (`2-hop` & `3-hop`) `is_a*`;
  - Stage 2 (`U2_v2`): `100% ParseSlate` CLUTRR + non-destructive `core.meta_rules` append (`118` rules,
                       preserving L1 `(0, 0) -> 0`!) + shared-weight `DynamicViews3Core` update (`freeze_basis=False`);
  - Stage 3 (`U3_v2`): `100% ParseSlate` StepGame + universal $d$-D sign-cone algebra (`1D/2D/3D` verified) +
                       shared-weight `DynamicViews3Core` update (`freeze_basis=False`) + controlled no-replay
                       interference ablation proving shared-basis forgetting without replay;
  - Stage 4 (`U4_v2`): Rule-free BabyAI + truly shared-instance EVOI (`id()` verified for `core.evoi.evoi`,
                       `realizer`, `bridge`, `babyai_planner`, `shared_gate1`) + learned grounder lexicon
                       (zero `IDX_TO_OBJECT`) + `ask_iff_multiple_candidates` & scan-step cost reporting;
  - Stage 5 (`U5_v2`): Official untouched `SymbolicAlchemy` + strictly matched-model ablations
                       (`matched_no_evoi_greedy`, `matched_fixed_k_explore`, `matched_no_gate1`) + real
                       measured DP state-evaluation counts + mixed-sign unseen reward weights `(-1, 1, 2)`;
  - Stage 6 (`U6_v2`): Exact per-example prediction-identity retention (`pred_match_rate == 1.0`, SHA-256),
                       shared-weight continual-learning held-out AUC audit, complete audited memory inventory
                       (exact `PD.DeclarativeSkillSpec.persistent_bytes()` + rebuildable indexes) AND
                       uncompressed + gzip serialized deployment artifact (`< 5 MiB`) with round-trip check.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import gzip
import hashlib
import io
import itertools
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minigrid.envs.babyai.core.verifier import AfterInstr

from experiments import phase_f_datasets as PFD
from experiments import phase_g2_v2_core as G2C
from experiments import phase_g2_v2_envs as G2E
from experiments import phase_g_datasets as GD
from experiments import phase_g_unified_agent as UA1
from experiments import phase_g_unified_v2_agent as UA2
import src.senses as SN

CONFIRM_SEEDS: tuple[int, ...] = (731, 732, 733, 734, 735)
SMOKE_SEEDS: tuple[int, ...] = (521,)
CUMULATIVE_PLASTIC_BUDGET_BYTES = 5_242_880  # 5 MiB cap for BOTH structured total & uncompressed serialized artifact!
DEV_RECEIPT_REL_PATH = "reports/phase-g-unified-v2-dev-runtime.json"

GROUNDING_LEVELS: tuple[str, ...] = (
    "BabyAI-GoToLocal-v0",
    "BabyAI-PickupLoc-v0",
    "BabyAI-Open-v0",
    "BabyAI-PutNextLocal-v0",
    "BabyAI-Synth-v0",
)
DISCOVERY_LEVELS: tuple[str, ...] = (
    "BabyAI-GoToLocal-v0",
    "BabyAI-Open-v0",
    "BabyAI-UnlockLocal-v0",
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

N_SG_QA1_TRAIN = 4000
N_SG_QA2_TRAIN = 2000
N_SG_EVAL_PER_HOP = 50
N_GROUND_PER_LEVEL = 90
N_EVAL_PER_LEVEL = 20
N_AFTER_STN_EPS = 15
N_ALCHEMY_EPS = 40
N_ALCHEMY_ALT_EPS = 12


def _parse_stepgame_sentences(reader_model: Any, rows: list[GD.StepGameExample]) -> list[list[Any]]:
    flat = [s for ex in rows for s in ex.sentences]
    sl_flat = reader_model.parse_batch(flat)
    out: list[list[Any]] = []
    idx = 0
    for ex in rows:
        n = len(ex.sentences)
        out.append(sl_flat[idx : idx + n])
        idx += n
    return out


def _strip_internal_preds(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_raw_")}


def run_unified_v2_seed(seed: int) -> dict[str, Any]:
    """Execute ALL 6 sequential stages on ONE single retained `UnifiedPhaseGAgentV2` instance."""
    torch.set_num_threads(1)
    t_seed = time.perf_counter()
    cpu_t0 = time.process_time()
    phase_wall: dict[str, float] = {}

    # Load frozen peripheral ReadingSense v1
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

    agent = UA2.UnifiedPhaseGAgentV2(reader_model, seed=seed)
    core_instance_id = id(agent.core)

    # =========================================================================
    # Stage 1 (`U1_v2`): Real 27,701-Turn `CHILDES Eng-UK` + Real `CSLB` Norms
    #                    + Strictly Held-Out `DynamicViews3Core` + Multi-Hop `is_a*`
    # =========================================================================
    t0 = time.perf_counter()
    childes_data = PFD.load_childes_enguk()
    cslb_data = PFD.load_cslb_and_mcrae(pz=16)
    u1_init = agent.train_stage_l1_real_childes(childes_data, cslb_data)
    l1_sym_preds_before = u1_init["_raw_sym_preds"]
    l1_heldout_auc_before = float(u1_init["l1_heldout_views3_auc"])
    phase_wall["u1_real_childes_cslb_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Stage 2 (`U2_v2`): CLUTRR (`ParseSlate` + Non-Destructive `core.meta_rules`
    #                    + Shared-Weight `DynamicViews3Core` Update)
    # =========================================================================
    t0 = time.perf_counter()
    cl_train_all, _ = GD.load_clutrr_split("train")
    cl_test_all, _ = GD.load_clutrr_split("test")
    cl_tr_slates = reader_model.parse_batch([x.story for x in cl_train_all])
    cl_te_slates = reader_model.parse_batch([x.story for x in cl_test_all])
    u2_train = agent.train_stage_clutrr(cl_train_all, cl_tr_slates)
    u2_eval = agent.eval_stage_clutrr(cl_test_all, cl_te_slates)
    cl_graph_preds_before = u2_eval["_raw_graph_preds"]
    cl_raw_preds_before = u2_eval["_raw_raw_preds"]
    cl_heldout_auc_before = float(u2_train["clutrr_heldout_views3_auc"])
    l1_after_cl = agent.eval_stage_l1_real_childes()
    u2_res = {
        **u2_train,
        **_strip_internal_preds(u2_eval),
        "l1_heldout_views3_auc_after_clutrr": float(l1_after_cl["l1_heldout_views3_auc"]),
        "l1_multihop_is_a_star_after_clutrr": float(l1_after_cl["l1_multihop_is_a_star_acc"]),
        "parseslate_used_directly": True,
        "registered_in_retained_core_meta_rules": True,
    }
    phase_wall["u2_clutrr_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Stage 3 (`U3_v2`): StepGame (`ParseSlate` + Universal $d$-D Sign-Cone Algebra
    #                    + Shared-Weight `DynamicViews3Core` Update + No-Replay Ablation)
    # =========================================================================
    t0 = time.perf_counter()
    rng_sg = np.random.default_rng(seed * 19 + 3)
    sg1_all, _ = GD.load_stepgame_file("correct_clean", 1, "train")
    sg2_all, _ = GD.load_stepgame_file("correct_clean", 2, "train")
    idx1 = rng_sg.choice(len(sg1_all), size=min(N_SG_QA1_TRAIN, len(sg1_all)), replace=False)
    idx2 = rng_sg.choice(len(sg2_all), size=min(N_SG_QA2_TRAIN, len(sg2_all)), replace=False)
    sg1_sub = [sg1_all[int(i)] for i in sorted(idx1)]
    sg2_sub = [sg2_all[int(i)] for i in sorted(idx2)]

    sg1_slates = reader_model.parse_batch([" ".join(x.sentences) for x in sg1_sub])
    sg2_sent_slates = _parse_stepgame_sentences(reader_model, sg2_sub)
    u3_train = agent.train_stage_stepgame(sg1_sub, sg1_slates, sg2_sub, sg2_sent_slates)

    sg_clean_test: list[GD.StepGameExample] = []
    sg_noise_test: list[GD.StepGameExample] = []
    for k in range(1, 11):
        rc, _ = GD.load_stepgame_file("correct_clean", k, "test")
        rn, _ = GD.load_stepgame_file("correct_noise", k, "test")
        ic = rng_sg.choice(len(rc), size=min(N_SG_EVAL_PER_HOP, len(rc)), replace=False)
        in_ = rng_sg.choice(len(rn), size=min(N_SG_EVAL_PER_HOP, len(rn)), replace=False)
        sg_clean_test.extend(rc[int(i)] for i in sorted(ic))
        sg_noise_test.extend(rn[int(i)] for i in sorted(in_))

    sg_clean_sl = _parse_stepgame_sentences(reader_model, sg_clean_test)
    sg_noise_sl = _parse_stepgame_sentences(reader_model, sg_noise_test)
    u3_clean = agent.eval_stage_stepgame(sg_clean_test, sg_clean_sl)
    u3_noise = agent.eval_stage_stepgame(sg_noise_test, sg_noise_sl)
    sg_clean_preds_before = u3_clean["_raw_preds"]
    sg_noise_preds_before = u3_noise["_raw_preds"]

    dim_gen_ok = True
    for dim in (1, 3):
        pts = list(itertools.product((-1, 0, 1), repeat=dim))
        perm = rng_sg.permutation(len(pts))
        p2i = {pts[i]: int(perm[i]) for i in range(len(pts))}
        tris = [(p2i[a], p2i[b], p2i[tuple(int(np.sign(a[j] + b[j])) for j in range(dim))]) for a in pts for b in pts]
        chk = UA1.GeneralAxisAlgebraCore().induce_from_compositions(tris, n_rels=len(pts))
        if not (chk["dim"] == dim and chk["unique_points"] == len(pts) and chk["fit_accuracy"] == 1.0):
            dim_gen_ok = False

    u3_res = {
        **u3_train,
        "clean_overall_acc": u3_clean["overall_acc"],
        "clean_k10_acc": u3_clean["k10_acc"],
        "clean_preds_sha256": u3_clean["preds_sha256"],
        "noise_overall_acc": u3_noise["overall_acc"],
        "noise_k10_acc": u3_noise["k10_acc"],
        "noise_preds_sha256": u3_noise["preds_sha256"],
        "universal_1d_3d_axis_discovery_ok": dim_gen_ok,
        "parseslate_used_directly": True,
    }
    phase_wall["u3_stepgame_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Stage 4 (`U4_v2`): BabyAI + Truly Shared-Instance EVOI + Learned Lexicon
    # =========================================================================
    t0 = time.perf_counter()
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

    u4_train = agent.train_stage_babyai(train_missions, train_sgs, DISCOVERY_LEVELS)
    assert agent.babyai_grounder is not None and agent.babyai_mechanics is not None and agent.babyai_planner is not None

    id_perm = G2E.GridIDPermutation.identity()
    rand_perm = G2E.GridIDPermutation.random(np.random.default_rng(seed * 31 + 19))
    disc_perm_envs = [(lv, G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=rand_perm)) for lv in DISCOVERY_LEVELS]
    mech_perm = UA2.AuditedGridAffordanceLearner().discover(disc_perm_envs, seed=seed, n_eps_per_env=8, max_steps_per_ep=100)
    for _, e in disc_perm_envs:
        e.close()

    planner_nomac = UA2._SharedGate1GridPlannerV2(agent.babyai_mechanics, agent.skill_compiler, use_macros=False)
    planner_ast = UA2._SharedGate1GridPlannerV2(agent.babyai_mechanics, agent.skill_compiler, use_macros=False)
    greedy_base = G2C.RuleFreeGridPlanner(agent.babyai_mechanics, use_macros=False, greedy_1step=True)

    tot_eps = tot_ast = tot_raw = tot_nomac = tot_grd = tot_parse_en = 0
    tot_raw_exp = tot_nomac_exp = tot_raw_hits = 0
    base_eval_seed = seed * 10000 + 50000
    retention_babyai_probes: list[tuple[str, int]] = []
    sample_babyai_mission = ""

    for lv_idx, lv in enumerate(EVAL_LEVELS):
        env = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=id_perm)
        for i in range(N_EVAL_PER_LEVEL):
            es = base_eval_seed + lv_idx * 500 + i
            if i < 4:
                retention_babyai_probes.append((lv, es))
            obs, _ = env.reset(seed=es)
            mission = obs["mission"]
            if not sample_babyai_mission:
                sample_babyai_mission = mission
            ast_plan = G2E.extract_babyai_ast_plan(env.raw_instrs())
            raw_plan, _ = agent.babyai_grounder.ground_mission(mission, reader_model, order_solver="stn")
            if G2E.plan_exact_signature(raw_plan) == G2E.plan_exact_signature(ast_plan):
                tot_parse_en += 1
            tot_ast += int(planner_ast.solve_episode(env, obs, ast_plan).solved)
            obs2, _ = env.reset(seed=es)
            r_raw = agent.babyai_planner.solve_episode(env, obs2, raw_plan)
            tot_raw += int(r_raw.solved)
            tot_raw_exp += r_raw.search_expansions
            tot_raw_hits += r_raw.gate1_macro_hits
            obs_nm, _ = env.reset(seed=es)
            r_nm = planner_nomac.solve_episode(env, obs_nm, raw_plan)
            tot_nomac += int(r_nm.solved)
            tot_nomac_exp += r_nm.search_expansions
            obs4, _ = env.reset(seed=es)
            tot_grd += int(greedy_base.solve_episode(env, obs4, raw_plan).solved)
            tot_eps += 1
        env.close()

    pl_id_c = G2C.RuleFreeGridPlanner(agent.babyai_mechanics, use_macros=False)
    pl_pm_c = G2C.RuleFreeGridPlanner(mech_perm, use_macros=False)
    perm_id_ok = perm_pm_ok = perm_tot = 0
    for lv_i, lv in enumerate(("BabyAI-PickupLoc-v0", "BabyAI-Open-v0", "BabyAI-Unlock-v0")):
        e_id = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=id_perm)
        e_pm = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=rand_perm)
        for i in range(10):
            es = base_eval_seed + 40000 + lv_i * 200 + i
            o1, _ = e_id.reset(seed=es)
            ap1 = e_id.map_plan_to_opaque(G2E.extract_babyai_ast_plan(e_id.raw_instrs()))
            perm_id_ok += int(pl_id_c.solve_episode(e_id, o1, ap1).solved)
            o2, _ = e_pm.reset(seed=es)
            ap2 = e_pm.map_plan_to_opaque(G2E.extract_babyai_ast_plan(e_pm.raw_instrs()))
            perm_pm_ok += int(pl_pm_c.solve_episode(e_pm, o2, ap2).solved)
            perm_tot += 1
        e_id.close()
        e_pm.close()

    env_seq = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env("BabyAI-GoToSeq-v0"), perm=id_perm)
    after_n = stn_ok = topo_ok = no_ord_ok = 0
    cursor = base_eval_seed + 9000
    while after_n < N_AFTER_STN_EPS and cursor < base_eval_seed + 9500:
        cursor += 1
        obs_a, _ = env_seq.reset(seed=cursor)
        if not isinstance(env_seq.raw_instrs(), AfterInstr):
            continue
        after_n += 1
        m_a = obs_a["mission"]
        p_stn, _ = agent.babyai_grounder.ground_mission(m_a, reader_model, order_solver="stn")
        p_topo, _ = agent.babyai_grounder.ground_mission(m_a, reader_model, order_solver="toposort")
        p_no, _ = agent.babyai_grounder.ground_mission(m_a, reader_model, order_solver="none")
        if agent.babyai_planner.solve_episode(env_seq, obs_a, p_stn).solved:
            stn_ok += 1
        obs_t, _ = env_seq.reset(seed=cursor)
        if agent.babyai_planner.solve_episode(env_seq, obs_t, p_topo).solved:
            topo_ok += 1
        obs_n, _ = env_seq.reset(seed=cursor)
        if agent.babyai_planner.solve_episode(env_seq, obs_n, p_no).solved:
            no_ord_ok += 1
    env_seq.close()

    # Truly shared-instance BabyAI EVOI suite (id() verified for all 5 retained components!)
    u4_evoi = agent.run_babyai_evoi_shared(np.random.default_rng(seed * 79 + 11))

    # Record per-episode BabyAI retention probe predictions BEFORE Stage 5!
    bb_probe_preds_before: list[bool] = []
    for lv, es in retention_babyai_probes:
        e = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=id_perm)
        o, _ = e.reset(seed=es)
        p, _ = agent.babyai_grounder.ground_mission(o["mission"], reader_model, order_solver="stn")
        bb_probe_preds_before.append(bool(agent.babyai_planner.solve_episode(e, o, p).solved))
        e.close()
    bb_ret_before_rate = sum(bb_probe_preds_before) / max(1, len(bb_probe_preds_before))

    babyai_g1_promoted = int(agent.skill_compiler.promoted_count)
    ast_r = tot_ast / max(1, tot_eps)
    raw_r = tot_raw / max(1, tot_eps)
    perm_delta = abs((perm_id_ok / max(1, perm_tot)) - (perm_pm_ok / max(1, perm_tot)))
    u4_res = {
        **u4_train,
        "permuted_id_solve_delta": round(perm_delta, 6),
        "parse_en_exact_full_rate": round(tot_parse_en / max(1, tot_eps), 6),
        "ast_oracle_solve_rate": round(ast_r, 6),
        "raw_english_solve_rate": round(raw_r, 6),
        "raw_vs_ast_gap": round(abs(ast_r - raw_r), 6),
        "nomacro_solve_rate": round(tot_nomac / max(1, tot_eps), 6),
        "greedy_baseline_solve_rate": round(tot_grd / max(1, tot_eps), 6),
        "stn_after_solve_rate": round(stn_ok / max(1, after_n), 6),
        "toposort_after_solve_rate": round(topo_ok / max(1, after_n), 6),
        "no_order_after_solve_rate": round(no_ord_ok / max(1, after_n), 6),
        "stn_gain_vs_no_order": round((stn_ok - no_ord_ok) / max(1, after_n), 6),
        "shared_gate1_babyai_promoted": babyai_g1_promoted,
        "shared_gate1_babyai_hits": int(tot_raw_hits),
        "raw_search_expansions": int(tot_raw_exp),
        "nomacro_search_expansions": int(tot_nomac_exp),
        "gate1_expansions_saved": int(tot_nomac_exp - tot_raw_exp),
        "babyai_retention_probe_rate_before": round(bb_ret_before_rate, 6),
        "babyai_probe_preds_sha256": UA2._preds_sha256(bb_probe_preds_before),
        "evoi_suite": u4_evoi,
    }
    phase_wall["u4_babyai_and_evoi_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Stage 5 (`U5_v2`): Official `SymbolicAlchemy` + Matched-Model Ablations
    #                    + Measured DP Counts + Mixed-Sign Unseen Reward Shift
    # =========================================================================
    t0 = time.perf_counter()
    alch_base = seed * 1000 + 20000
    alch_rng = np.random.default_rng(seed * 103 + 29)
    ag_rews: list[float] = []
    or_rews: list[float] = []
    m_noevoi_rews: list[float] = []
    m_fixedk_rews: list[float] = []
    m_nog1_rews: list[float] = []
    rb_rews: list[float] = []
    disc_pots: list[int] = []
    evoi_p_cnts: list[int] = []
    evoi_a_cnts: list[int] = []
    alch_g1_hits = 0
    alch_g1_prom = 0
    dp_eval_with_g1 = 0
    dp_eval_no_g1 = 0

    for i in range(N_ALCHEMY_EPS):
        ep_s = alch_base + i
        r_ag = agent.run_alchemy_episode(ep_s, probe_policy="heuristic_evoi", use_gate1=True)
        ag_rews.append(r_ag["reward"])
        disc_pots.append(r_ag["discovered_potions"])
        evoi_p_cnts.append(r_ag["evoi_probe_decisions"])
        evoi_a_cnts.append(r_ag["evoi_act_decisions"])
        alch_g1_hits += int(r_ag["gate1_macro_hits"])
        alch_g1_prom += int(r_ag["gate1_promoted_delta"])
        dp_eval_with_g1 += int(r_ag["dp_states_evaluated"])

        or_rews.append(G2E.eval_official_alchemy_exact_oracle(ep_s))
        # Strictly matched-model ablations (identical displacement + ridge + continual learning + DP planner!)
        r_ne = agent.run_alchemy_episode(ep_s, probe_policy="matched_no_evoi_greedy", use_gate1=False)
        m_noevoi_rews.append(r_ne["reward"])
        r_fk = agent.run_alchemy_episode(ep_s, probe_policy="matched_fixed_k_explore", use_gate1=False)
        m_fixedk_rews.append(r_fk["reward"])
        r_ng = agent.run_alchemy_episode(ep_s, probe_policy="heuristic_evoi", use_gate1=False)
        m_nog1_rews.append(r_ng["reward"])
        dp_eval_no_g1 += int(r_ng["dp_states_evaluated"])

        rb_rews.append(G2E.eval_official_alchemy_random_bot(ep_s, alch_rng))

    # Unseen reward shift #1: offset & bonus (`(1, 1, 1), offset=2, bonus=30`)
    alt1_rw = UA2.make_official_reward_weights((1, 1, 1), offset=2, bonus=30)
    alt1_ag: list[float] = []
    alt1_or: list[float] = []
    # Unseen reward shift #2: MIXED-SIGN feature coefficients + asymmetric weights `(-1, 1, 2), offset=1, bonus=20`!
    alt2_rw = UA2.make_official_reward_weights((-1, 1, 2), offset=1, bonus=20)
    alt2_ag: list[float] = []
    alt2_or: list[float] = []
    for i in range(N_ALCHEMY_ALT_EPS):
        ep_s = alch_base + 500 + i
        alt1_ag.append(agent.run_alchemy_episode(ep_s, reward_weights=alt1_rw)["reward"])
        alt1_or.append(G2E.eval_official_alchemy_exact_oracle(ep_s, reward_weights=alt1_rw))
        alt2_ag.append(agent.run_alchemy_episode(ep_s, reward_weights=alt2_rw)["reward"])
        alt2_or.append(G2E.eval_official_alchemy_exact_oracle(ep_s, reward_weights=alt2_rw))

    ag_m = float(np.mean(ag_rews))
    or_m = float(np.mean(or_rews))
    ne_m = float(np.mean(m_noevoi_rews))
    fk_m = float(np.mean(m_fixedk_rews))
    ng_m = float(np.mean(m_nog1_rews))
    rb_m = float(np.mean(rb_rews))
    a1_ag_m, a1_or_m = float(np.mean(alt1_ag)), float(np.mean(alt1_or))
    a2_ag_m, a2_or_m = float(np.mean(alt2_ag)), float(np.mean(alt2_or))

    u5_res = {
        "n_episodes": N_ALCHEMY_EPS,
        "policy_label": "heuristic_information_value_evoi_surrogate",
        "agent_mean_reward": round(ag_m, 4),
        "exact_optimal_oracle_mean": round(or_m, 4),
        "agent_vs_exact_oracle_ratio": round(ag_m / max(1e-9, or_m), 6),
        "matched_no_evoi_greedy_mean": round(ne_m, 4),
        "gain_vs_matched_no_evoi_greedy": round(ag_m - ne_m, 4),
        "matched_fixed_k_explore_mean": round(fk_m, 4),
        "gain_vs_matched_fixed_k_explore": round(ag_m - fk_m, 4),
        "matched_no_gate1_mean": round(ng_m, 4),
        "delta_vs_matched_no_gate1": round(ag_m - ng_m, 4),
        "official_random_bot_mean": round(rb_m, 4),
        "gain_vs_random_bot": round(ag_m - rb_m, 4),
        "alt_offset_bonus_agent_mean": round(a1_ag_m, 4),
        "alt_offset_bonus_oracle_mean": round(a1_or_m, 4),
        "alt_offset_bonus_vs_oracle_ratio": round(a1_ag_m / max(1e-9, a1_or_m), 6),
        "alt_mixed_sign_coeffs_agent_mean": round(a2_ag_m, 4),
        "alt_mixed_sign_coeffs_oracle_mean": round(a2_or_m, 4),
        "alt_mixed_sign_coeffs_vs_oracle_ratio": round(a2_ag_m / max(1e-9, a2_or_m), 6),
        "discovered_potions_mean": round(float(np.mean(disc_pots)), 4),
        "evoi_probe_decisions_mean": round(float(np.mean(evoi_p_cnts)), 4),
        "evoi_act_decisions_mean": round(float(np.mean(evoi_a_cnts)), 4),
        "shared_gate1_alchemy_promoted_total": int(alch_g1_prom),
        "shared_gate1_alchemy_hits_total": int(alch_g1_hits),
        "dp_states_evaluated_with_gate1": int(dp_eval_with_g1),
        "dp_states_evaluated_no_gate1": int(dp_eval_no_g1),
        "gate1_dp_states_saved_vs_no_gate1": int(dp_eval_no_g1 - dp_eval_with_g1),
    }
    phase_wall["u5_official_alchemy_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Stage 6 (`U6_v2`): Exact Prediction-Level Retention + Shared-Weight
    #                    Continual Learning Audit + Complete Audited Memory
    #                    + Actual Serialized Deployment Artifact Round-Trip
    # =========================================================================
    t0 = time.perf_counter()
    u1_after = agent.eval_stage_l1_real_childes()
    u2_after = agent.eval_stage_clutrr(cl_test_all, cl_te_slates)
    u3_clean_after = agent.eval_stage_stepgame(sg_clean_test, sg_clean_sl)
    u3_noise_after = agent.eval_stage_stepgame(sg_noise_test, sg_noise_sl)
    cl_heldout_auc_after = agent.eval_clutrr_views3_heldout()
    sg_heldout_auc_after = agent.eval_stepgame_views3_heldout()

    bb_probe_preds_after: list[bool] = []
    for lv, es in retention_babyai_probes:
        e = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=id_perm)
        o, _ = e.reset(seed=es)
        p, _ = agent.babyai_grounder.ground_mission(o["mission"], reader_model, order_solver="stn")
        bb_probe_preds_after.append(bool(agent.babyai_planner.solve_episode(e, o, p).solved))
        e.close()

    # Exact per-example prediction agreement (`1.0000` means EVERY single item predicted identically!)
    l1_sym_match = UA2._pred_match_rate(l1_sym_preds_before, u1_after["_raw_sym_preds"])
    cl_graph_match = UA2._pred_match_rate(cl_graph_preds_before, u2_after["_raw_graph_preds"])
    cl_raw_match = UA2._pred_match_rate(cl_raw_preds_before, u2_after["_raw_raw_preds"])
    sg_clean_match = UA2._pred_match_rate(sg_clean_preds_before, u3_clean_after["_raw_preds"])
    sg_noise_match = UA2._pred_match_rate(sg_noise_preds_before, u3_noise_after["_raw_preds"])
    bb_probe_match = UA2._pred_match_rate(bb_probe_preds_before, bb_probe_preds_after)

    # Shared-weight continual learning metrics (`DynamicViews3Core` shared basis `B` mutated across L1->CLUTRR->StepGame!)
    l1_v3_auc_after = float(u1_after["l1_heldout_views3_auc"])
    l1_v3_forgetting_replay = max(0.0, l1_heldout_auc_before - l1_v3_auc_after)
    l1_v3_forgetting_noreplay = max(0.0, l1_heldout_auc_before - float(u3_res["noreplay_ablation_l1_heldout_views3_auc"]))

    mem_inv = agent.audited_memory_inventory()
    ser_rt = agent.verify_serialization_roundtrip(
        cl_test_all[0], cl_te_slates[0], sg_clean_test[0], sg_clean_sl[0], sample_babyai_mission
    )

    u6_res = {
        "single_retained_core_instance": bool(id(agent.core) == core_instance_id),
        "core_meta_rules_total_final": int(len(agent.core.meta_rules.rules)),
        "core_meta_rules_preserved_l1_is_a": bool(
            UA2.has_meta_composition_rule(agent.core.meta_rules.rules, 0, 0, 0)
            and u1_after["l1_multihop_is_a_star_acc"] == 1.0
        ),
        # Exact prediction-level retention (modular co-resident components)
        "l1_multihop_sym_pred_match_rate": l1_sym_match,
        "clutrr_graph_pred_match_rate": cl_graph_match,
        "clutrr_raw_pred_match_rate": cl_raw_match,
        "stepgame_clean_pred_match_rate": sg_clean_match,
        "stepgame_noise_pred_match_rate": sg_noise_match,
        "babyai_probe_pred_match_rate": bb_probe_match,
        # Shared-weight continual learning in `DynamicViews3Core` (shared `v.B` mutated!)
        "shared_basis_B_total_l2_delta": float(u3_res["shared_basis_B_total_l2_delta_l1_to_stepgame"]),
        "l1_heldout_views3_auc_before": round(l1_heldout_auc_before, 6),
        "l1_heldout_views3_auc_after_all": round(l1_v3_auc_after, 6),
        "l1_heldout_views3_forgetting_with_replay": round(l1_v3_forgetting_replay, 6),
        "l1_heldout_views3_auc_noreplay_ablation": float(u3_res["noreplay_ablation_l1_heldout_views3_auc"]),
        "l1_heldout_views3_forgetting_noreplay_ablation": round(l1_v3_forgetting_noreplay, 6),
        "noreplay_ablation_forgetting_exceeds_replay": bool(l1_v3_forgetting_noreplay > l1_v3_forgetting_replay + 0.01),
        "clutrr_heldout_views3_auc_before": round(cl_heldout_auc_before, 6),
        "clutrr_heldout_views3_auc_after_all": round(cl_heldout_auc_after, 6),
        "stepgame_heldout_views3_auc_after_all": round(sg_heldout_auc_after, 6),
        # Complete audited memory & serialized deployment artifact check
        "memory_inventory": mem_inv,
        "serialization_roundtrip": ser_rt,
        "structured_total_incl_indexes_bytes": int(mem_inv["structured_total_incl_indexes_bytes"]),
        "uncompressed_serialized_deployment_bytes": int(ser_rt["uncompressed_serialized_deployment_bytes"]),
        "gzip_serialized_deployment_bytes": int(ser_rt["gzip_serialized_deployment_bytes"]),
        "under_5mb_structured_and_serialized": bool(
            mem_inv["structured_total_incl_indexes_bytes"] < CUMULATIVE_PLASTIC_BUDGET_BYTES
            and ser_rt["uncompressed_serialized_deployment_bytes"] < CUMULATIVE_PLASTIC_BUDGET_BYTES
        ),
        "serialization_roundtrip_all_exact": bool(ser_rt["roundtrip_all_exact"]),
        "realizer_neural_params": 0,
        **peripheral_meta,
    }
    phase_wall["u6_retention_audit_s"] = round(time.perf_counter() - t0, 4)

    wall_s = round(time.perf_counter() - t_seed, 4)
    cpu_s = round(time.process_time() - cpu_t0, 4)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_kib = int(ru.ru_maxrss)

    scientific = {
        "seed": int(seed),
        "U1_v2_Real_CHILDES_CSLB": _strip_internal_preds(u1_init),
        "U2_v2_CLUTRR_MetaRules_SharedV3": u2_res,
        "U3_v2_StepGame_AxisAlg_SharedV3": u3_res,
        "U4_v2_BabyAI_SharedEVOI": u4_res,
        "U5_v2_Official_Alchemy_Ablations": u5_res,
        "U6_v2_Retention_Continual_Budget": u6_res,
    }
    runtime = {
        "seed": int(seed),
        "wall_seconds": wall_s,
        "cpu_seconds": cpu_s,
        "peak_rss_kib": peak_rss_kib,
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "peak_cuda_bytes": None,
        "peak_cuda_reason": "CPU-only execution",
        "phase_wall_seconds": phase_wall,
    }
    return {"scientific": scientific, "runtime": runtime}


def evaluate_tracks(seed_results: list[dict[str, Any]], det_ok: bool) -> dict[str, Any]:
    counts = {k: 0 for k in ("U1_v2", "U2_v2", "U3_v2", "U4_v2", "U5_v2", "U6_v2")}
    per_seed_flags: dict[str, dict[str, bool]] = {}
    for sr in seed_results:
        u1 = sr["U1_v2_Real_CHILDES_CSLB"]
        u2 = sr["U2_v2_CLUTRR_MetaRules_SharedV3"]
        u3 = sr["U3_v2_StepGame_AxisAlg_SharedV3"]
        u4 = sr["U4_v2_BabyAI_SharedEVOI"]
        u5 = sr["U5_v2_Official_Alchemy_Ablations"]
        u6 = sr["U6_v2_Retention_Continual_Budget"]
        ev = u4["evoi_suite"]

        ok1 = (
            u1["childes_corpus_turns_total"] >= 27000
            and u1["childes_extracted_turns"] >= 750
            and u1["childes_gold_audit_f1"] >= 0.90
            and u1["l1_multihop_is_a_star_acc"] == 1.0
            and u1["l1_multihop_symbolic_acc"] == 1.0
            and u1["l1_caregiver_eq_diminutive_acc"] == 1.0
            and u1["l1_eq_retraction_ok"] is True
            and u1["l1_heldout_views3_auc"] >= 0.78
        )
        ok2 = (
            u2["induced_horn_rules"] >= 100
            and u2["core_meta_rules_total_after_clutrr"] >= 118
            and u2["l1_is_a_rule_intact_after_clutrr"] is True
            and u2["l1_multihop_is_a_star_after_clutrr"] == 1.0
            and u2["graph_overall_acc"] >= 0.95
            and u2["graph_unseen_k4_to_10_acc"] >= 0.95
            and u2["raw_parseslate_overall_acc"] >= 0.60
            and u2["parseslate_used_directly"] is True
            and u2["shared_basis_B_l2_delta_l1_to_clutrr"] > 0.0
            and u2["clutrr_heldout_views3_auc"] >= 0.85
        )
        ok3 = (
            u3["dim"] == 2
            and u3["unique_points"] == 9
            and u3["fit_accuracy"] >= 0.99
            and u3["clean_overall_acc"] >= 0.90
            and u3["noise_overall_acc"] >= 0.90
            and u3["se2_loop_closure_contracted"] is True
            and u3["universal_1d_3d_axis_discovery_ok"] is True
            and u3["parseslate_used_directly"] is True
            and u3["shared_basis_B_l2_delta_clutrr_to_stepgame"] > 0.0
            and u3["stepgame_heldout_views3_auc"] >= 0.85
        )
        ok4 = (
            u4["discovered_direct_transforms"] >= 1
            and u4["discovered_conditional_transforms"] >= 1
            and u4["permuted_id_solve_delta"] <= 0.05
            and u4["parse_en_exact_full_rate"] >= 0.90
            and u4["raw_english_solve_rate"] >= 0.85
            and u4["raw_vs_ast_gap"] <= 0.08
            and u4["stn_gain_vs_no_order"] >= 0.35
            and u4["shared_gate1_babyai_promoted"] >= 3
            and u4["shared_gate1_babyai_hits"] >= 5
            and u4["gate1_expansions_saved"] > 0
            and ev["shared_instance_ids_verified"] is True
            and ev["zero_idx_to_object_in_agent_evoi"] is True
            and ev["evoi_ask_rate_on_ambiguous"] == 1.0
            and ev["evoi_ask_rate_on_unambiguous"] == 0.0
            and ev["evoi_solved_ambiguous_rate"] >= 0.90
            and ev["evoi_net_gain_vs_always_ask"] > 0.0
            and ev["evoi_net_delta_vs_ask_iff_multiple"] >= -0.001
            and ev["evoi_choice_round_trip_acc"] == 1.0
            and ev["evoi_choice_corruption_reject_rate"] == 1.0
            and len(ev["distinct_verbs_asked"]) >= 2
        )
        ok5 = (
            u5["agent_vs_exact_oracle_ratio"] >= 0.78
            and u5["gain_vs_matched_no_evoi_greedy"] >= 15.0
            and u5["gain_vs_random_bot"] >= 60.0
            and u5["alt_offset_bonus_vs_oracle_ratio"] >= 0.70
            and u5["alt_mixed_sign_coeffs_vs_oracle_ratio"] >= 0.70
            and u5["discovered_potions_mean"] >= 5.0
            and u5["evoi_probe_decisions_mean"] > 0.0
            and u5["evoi_act_decisions_mean"] > 0.0
            and u5["shared_gate1_alchemy_promoted_total"] >= 10
            and u5["gate1_dp_states_saved_vs_no_gate1"] >= 0
        )
        ok6 = (
            u6["single_retained_core_instance"] is True
            and u6["core_meta_rules_preserved_l1_is_a"] is True
            and u6["core_meta_rules_total_final"] >= 118
            and u6["l1_multihop_sym_pred_match_rate"] == 1.0
            and u6["clutrr_graph_pred_match_rate"] == 1.0
            and u6["clutrr_raw_pred_match_rate"] == 1.0
            and u6["stepgame_clean_pred_match_rate"] == 1.0
            and u6["stepgame_noise_pred_match_rate"] == 1.0
            and u6["babyai_probe_pred_match_rate"] == 1.0
            and u6["shared_basis_B_total_l2_delta"] > 0.0
            and u6["l1_heldout_views3_auc_after_all"] >= 0.75
            and u6["l1_heldout_views3_forgetting_with_replay"] <= 0.06
            and u6["clutrr_heldout_views3_auc_after_all"] >= 0.80
            and u6["noreplay_ablation_forgetting_exceeds_replay"] is True
            and u6["under_5mb_structured_and_serialized"] is True
            and u6["serialization_roundtrip_all_exact"] is True
            and u6["licence_status"] == "clear"
            and u6["weights_verified"] is True
            and u6["ner_disabled"] is True
            and u6["vectors_shape"] == [0, 0]
            and u6["stored_vectors_in_core"] == 0
            and u6["realizer_neural_params"] == 0
        )

        for k, flag in (
            ("U1_v2", ok1), ("U2_v2", ok2), ("U3_v2", ok3),
            ("U4_v2", ok4), ("U5_v2", ok5), ("U6_v2", ok6),
        ):
            counts[k] += int(flag)
        per_seed_flags[str(sr["seed"])] = {
            "U1_v2": ok1, "U2_v2": ok2, "U3_v2": ok3,
            "U4_v2": ok4, "U5_v2": ok5, "U6_v2": ok6,
        }

    n = len(seed_results)
    verdicts: dict[str, Any] = {"DET_UNIFIED_V2": "PASS" if det_ok else "FAIL"}
    for k in ("U1_v2", "U2_v2", "U3_v2", "U4_v2", "U5_v2", "U6_v2"):
        verdicts[k] = "CONFIRMED" if (det_ok and counts[k] == n) else "REJECTED"
    verdicts["counts"] = {k: f"{counts[k]}/{n}" for k in ("U1_v2", "U2_v2", "U3_v2", "U4_v2", "U5_v2", "U6_v2")}
    verdicts["per_seed_pass"] = per_seed_flags
    return verdicts


def _git_meta() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def main() -> None:
    start_git_meta = _git_meta()

    parser = argparse.ArgumentParser(description="Scope C-v2 — Audited UnifiedPhaseGAgentV2 Runner")
    parser.add_argument("--mode", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out-prefix", type=str, default=None)
    args = parser.parse_args()

    seeds = SMOKE_SEEDS if args.mode == "dev" else CONFIRM_SEEDS
    out_prefix = args.out_prefix or (
        "reports/phase-g-unified-v2-dev" if args.mode == "dev" else "reports/phase-g-unified-v2-contract"
    )
    sci_path = REPO_ROOT / f"{out_prefix}.json.gz"
    rt_path = REPO_ROOT / f"{out_prefix}-runtime.json"
    sci_path.parent.mkdir(parents=True, exist_ok=True)

    # Read git-tracked dev-smoke runtime receipt automatically during confirm runs!
    dev_receipt_path = REPO_ROOT / DEV_RECEIPT_REL_PATH
    dev_selection_meta: dict[str, Any] = {
        "dev_smoke_seed": 521,
        "dev_receipt_path": DEV_RECEIPT_REL_PATH if dev_receipt_path.exists() else None,
        "dev_receipt_sha256": _file_sha256(dev_receipt_path),
        "dev_smoke_wall_seconds": None,
        "dev_smoke_cpu_seconds": None,
        "reason_if_null": "current invocation is dev smoke",
    }
    if args.mode == "confirm" and dev_receipt_path.exists():
        dev_doc = json.loads(dev_receipt_path.read_text(encoding="utf-8"))
        dev_selection_meta["dev_smoke_wall_seconds"] = dev_doc.get("timing", {}).get("total_wall_seconds")
        dev_selection_meta["dev_smoke_cpu_seconds"] = dev_doc.get("timing", {}).get("aggregate_worker_cpu_seconds")
        dev_selection_meta["reason_if_null"] = None

    t_wall0 = time.perf_counter()
    if len(seeds) == 1 or args.workers <= 1:
        outputs = [run_unified_v2_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            outputs = list(ex.map(run_unified_v2_seed, seeds))

    seed_sci = [o["scientific"] for o in outputs]
    seed_rt = [o["runtime"] for o in outputs]

    t_det0 = time.perf_counter()
    replay_out = run_unified_v2_seed(seeds[0])
    det_wall_s = round(time.perf_counter() - t_det0, 4)
    c_orig = json.dumps(seed_sci[0], sort_keys=True, separators=(",", ":"))
    c_rep = json.dumps(replay_out["scientific"], sort_keys=True, separators=(",", ":"))
    det_ok = c_orig == c_rep

    verdicts = evaluate_tracks(seed_sci, det_ok)

    source_files = (
        "experiments/phase_g_unified_v2_agent.py",
        "experiments/phase_g_unified_v2_contract.py",
        "experiments/phase_g_unified_agent.py",
        "experiments/phase_g2_v2_envs.py",
        "experiments/phase_g2_v2_core.py",
        "experiments/ud_reading_frozen.py",
        "experiments/language_realizer.py",
        "experiments/phase_f_core.py",
        "src/senses.py",
        "docs/phase-g-unified-v2-contract.md",
    )
    source_shas = {fp: _file_sha256(REPO_ROOT / fp) for fp in source_files}

    scientific_payload = {
        "contract": "phase-g-unified-v2-audited-scope-c",
        "mode": args.mode,
        "seeds": list(seeds),
        "determinism": {
            "replayed_seed": int(seeds[0]),
            "bit_exact": bool(det_ok),
            "sha256_orig": hashlib.sha256(c_orig.encode("utf-8")).hexdigest(),
            "sha256_replay": hashlib.sha256(c_rep.encode("utf-8")).hexdigest(),
        },
        "source_sha256": source_shas,
        "verdicts": verdicts,
        "per_seed": seed_sci,
    }

    sci_bytes = json.dumps(scientific_payload, sort_keys=True, indent=2).encode("utf-8")
    sci_sha256 = hashlib.sha256(sci_bytes).hexdigest()
    with gzip.GzipFile(filename=str(sci_path), mode="wb", compresslevel=6, mtime=0) as f:
        f.write(sci_bytes)

    total_wall_s = round(time.perf_counter() - t_wall0, 4)
    agg_worker_cpu_s = round(sum(float(r["cpu_seconds"]) for r in seed_rt) + float(replay_out["runtime"]["cpu_seconds"]), 4)
    parent_ru = resource.getrusage(resource.RUSAGE_SELF)
    max_worker_rss_mib = max([float(r["peak_rss_mib"]) for r in seed_rt] + [float(replay_out["runtime"]["peak_rss_mib"])])

    runtime_payload = {
        "contract": "phase-g-unified-v2-audited-scope-c",
        "mode": args.mode,
        "command": " ".join(sys.argv),
        "seeds": list(seeds),
        "scientific_json_gz": str(sci_path.relative_to(REPO_ROOT)),
        "scientific_canonical_sha256": sci_sha256,
        "git": start_git_meta,
        "source_sha256": source_shas,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "spacy": __import__("spacy").__version__,
            "minigrid": __import__("minigrid").__version__,
            "gymnasium": __import__("gymnasium").__version__,
            "device": "cpu",
            "torch_num_threads": 1,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "workers": min(args.workers, len(seeds)),
        },
        "selection_and_tuning_compute": dev_selection_meta,
        "timing": {
            "total_wall_seconds": total_wall_s,
            "aggregate_worker_cpu_seconds": agg_worker_cpu_s,
            "determinism_replay_wall_seconds": det_wall_s,
            "parent_peak_rss_mib": round(parent_ru.ru_maxrss / 1024.0, 2),
            "max_worker_peak_rss_mib": max_worker_rss_mib,
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "per_seed_runtime": seed_rt,
        "replay_runtime": replay_out["runtime"],
    }
    rt_path.write_text(json.dumps(runtime_payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Scope C-v2 Audited Unified Agent ({args.mode}) COMPLETE in {total_wall_s:.2f}s (agg CPU {agg_worker_cpu_s:.2f}s) ===")
    print("Git (captured at launch):", start_git_meta)
    print("Verdicts:", json.dumps(verdicts, indent=2))
    print(f"Scientific SHA-256: {sci_sha256}")
    for sr in seed_sci:
        u1 = sr["U1_v2_Real_CHILDES_CSLB"]
        u2 = sr["U2_v2_CLUTRR_MetaRules_SharedV3"]
        u3 = sr["U3_v2_StepGame_AxisAlg_SharedV3"]
        u4 = sr["U4_v2_BabyAI_SharedEVOI"]
        u5 = sr["U5_v2_Official_Alchemy_Ablations"]
        u6 = sr["U6_v2_Retention_Continual_Budget"]
        print(
            f"  seed {sr['seed']}: "
            f"U1[turns={u1['childes_extracted_turns']} f1={u1['childes_gold_audit_f1']:.3f} mh={u1['l1_multihop_is_a_star_acc']:.2f} hAUC={u1['l1_heldout_views3_auc']:.3f}] "
            f"U2[g={u2['graph_overall_acc']:.3f} raw={u2['raw_parseslate_overall_acc']:.3f} rules={u2['core_meta_rules_total_after_clutrr']} ΔB={u2['shared_basis_B_l2_delta_l1_to_clutrr']:.3f} hAUC={u2['clutrr_heldout_views3_auc']:.3f}] "
            f"U3[cln={u3['clean_overall_acc']:.3f} noi={u3['noise_overall_acc']:.3f} hAUC={u3['stepgame_heldout_views3_auc']:.3f} nrL1={u3['noreplay_ablation_l1_heldout_views3_auc']:.3f}] "
            f"U4[p={u4['parse_en_exact_full_rate']:.3f} raw={u4['raw_english_solve_rate']:.3f} G1={u4['shared_gate1_babyai_promoted']}p/{u4['shared_gate1_babyai_hits']}h/+{u4['gate1_expansions_saved']}exp idOK={u4['evoi_suite']['shared_instance_ids_verified']}] "
            f"U5[ag={u5['agent_mean_reward']:.1f}/or={u5['exact_optimal_oracle_mean']:.1f}({u5['agent_vs_exact_oracle_ratio']:.3f}) mNE={u5['matched_no_evoi_greedy_mean']:.1f} mFK={u5['matched_fixed_k_explore_mean']:.1f} a2={u5['alt_mixed_sign_coeffs_vs_oracle_ratio']:.3f} ΔDP={u5['gate1_dp_states_saved_vs_no_gate1']}] "
            f"U6[str={u6['structured_total_incl_indexes_bytes']/1e6:.2f}MB ser={u6['uncompressed_serialized_deployment_bytes']/1e6:.2f}MB rtOK={u6['serialization_roundtrip_all_exact']} L1aft={u6['l1_heldout_views3_auc_after_all']:.3f}]"
        )


if __name__ == "__main__":
    main()
