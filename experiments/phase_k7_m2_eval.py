"""Phase K.7 Milestone 2 — Stage 2 Evaluation for G-K7-2 (World L2) and G-K7-3 (Worlds L3a & L3b).

Writes deterministic scientific results separately from runtime measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k7_l1_eval as L1E
from experiments import phase_k7_l1_worlds as L1W
from experiments import phase_k7_m2_worlds as M2W
from src.phase_k7_core.interface import (
    make_model,
    pack_feedback_batch,
    pack_l2_feedback_batch,
    run_executor_on_world,
)
from src.phase_k7_core.model import K7LanguageModel

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k7_core"


def _eval_l3a_with_k6(run: M2W.K7M2Run, model: K7LanguageModel, k6_params: np.ndarray) -> dict:
    def run_stratum(clause_list, base_key: int) -> dict:
        solved = 0
        for idx, cl in enumerate(clause_list):
            w = M2W.WorldL3a(run, cl, episode_key=base_key + idx, goal_visible=0)
            run_executor_on_world(w, k6_params, model.decode(w.obs().tokens))
            solved += int(w.solved)
        n = len(clause_list)
        return {"n": n, "solved": solved, "solve_rate": round(solved / n, 6) if n else 0.0}

    pair_both = 0
    pair_single = 0
    for pidx, (ca, cb) in enumerate(L1W.EVAL_MINIMAL_PAIRS):
        ekey = 2000 + pidx
        wa = M2W.WorldL3a(run, ca, episode_key=ekey, goal_visible=0)
        wb = M2W.WorldL3a(run, cb, episode_key=ekey, goal_visible=0)
        run_executor_on_world(wa, k6_params, model.decode(wa.obs().tokens))
        run_executor_on_world(wb, k6_params, model.decode(wb.obs().tokens))
        pair_single += int(wa.solved) + int(wb.solved)
        pair_both += int(wa.solved and wb.solved)
    n_pairs = len(L1W.EVAL_MINIMAL_PAIRS)
    return {
        "grounding": run_stratum(L1W.EVAL_GROUNDING, base_key=1000),
        "minimal_pairs": {
            "n_pairs": n_pairs,
            "both_correct": pair_both,
            "both_correct_rate": round(pair_both / n_pairs, 6),
            "single_member_solved": pair_single,
            "single_member_total": 2 * n_pairs,
            "single_member_rate": round(pair_single / (2 * n_pairs), 6),
        },
        "heldout_verb_count": run_stratum(L1W.EVAL_HELDOUT_VERB_COUNT, base_key=3000),
        "cross_context_holdout": run_stratum(L1W.EVAL_CROSS_CONTEXT, base_key=4000),
    }


def _eval_l3b_fold(
    run: M2W.K7M2Run,
    l1_blob: bytes,
    k6_params: np.ndarray,
    fold: dict,
    *,
    reset_struct_control: bool = False,
) -> dict:
    m = K7LanguageModel()
    m.restore_k7(l1_blob)
    if reset_struct_control:
        m.reset_struct()

    n_prev = int(m.flags[3])
    lex_before = m.lex_logp[:n_prev].copy()
    vc_before = m.struct_vc_dir.copy()
    seq_before = m.struct_seq_dir.copy()

    def score_fold_eval(model) -> int:
        solved = 0
        for idx, (cl, toks) in enumerate(zip(fold["eval_clauses"], fold["eval_tokens"])):
            w = L1W.WorldL1(run, cl, episode_key=8500 + fold["fold"] * 10 + idx, goal_visible=0)
            w.tokens = toks.copy()
            run_executor_on_world(w, k6_params, model.decode(toks))
            solved += int(w.solved)
        return solved

    # 1. Zero-shot pre-update control
    zero_shot_solved = score_fold_eval(m)

    # 2. 2-shot scaffolded update with frozen structure and frozen existing lex
    m.flags[0] = 1  # freeze_struct
    m.flags[2] = 1  # freeze_existing_lex
    train_fbs = []
    for idx, (cl, toks) in enumerate(zip(fold["train_clauses"], fold["train_tokens"])):
        w = L1W.WorldL1(run, cl, episode_key=8400 + fold["fold"] * 10 + idx, goal_visible=1)
        w.tokens = toks.copy()
        fb = run_executor_on_world(w, k6_params, w.controller_goal())
        train_fbs.append(fb)
    tb, bb, nb, sm = pack_feedback_batch(train_fbs)
    m.fit_em(tb, bb, nb, sm, n_iters=5, skip_init=True)

    # 3. Post-update compositional eval
    post_solved = score_fold_eval(m)

    # 4. Familiar-word retention eval (full L1 grounding + minimal_pairs)
    l1_ret = L1E.eval_model_on_l1(run, m, k6_params, oracle=False)
    drift_lex = float(np.max(np.abs(m.lex_logp[:n_prev] - lex_before)))
    drift_struct = float(
        max(
            np.max(np.abs(m.struct_vc_dir - vc_before)),
            np.max(np.abs(m.struct_seq_dir - seq_before)),
        )
    )
    return {
        "fold": fold["fold"],
        "zero_shot_solved": zero_shot_solved,
        "post_update_solved": post_solved,
        "eval_total": len(fold["eval_clauses"]),
        "familiar_grounding_rate": l1_ret["grounding"]["solve_rate"],
        "familiar_minimal_pairs_both_rate": l1_ret["minimal_pairs"]["both_correct_rate"],
        "max_delta_existing_lex": drift_lex,
        "max_delta_struct": drift_struct,
    }


def run_k7_m2_gate(seed: int = L1W.GATE_SEED) -> tuple[dict, dict]:
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    k6_params, k6_meta = L1E.prepare_frozen_k6_counter(L1E.K6_PREP_SEED)
    timings["k6_counter_prep_s"] = round(time.perf_counter() - t0, 6)
    k6_initial = k6_params.copy()

    run = M2W.K7M2Run(seed)

    # Step 1: Fit L1 foundation checkpoint
    t0 = time.perf_counter()
    l1_worlds = L1W.build_t1_episodes(run)
    l1_fbs = [run_executor_on_world(w, k6_params, w.controller_goal()) for w in l1_worlds]
    tb1, bb1, nb1, sm1 = pack_feedback_batch(l1_fbs)
    m_l1 = make_model(k6_params)
    m_l1.fit_em(tb1, bb1, nb1, sm1, n_iters=15)
    l1_blob = m_l1.export_k7()
    timings["l1_foundation_fit_s"] = round(time.perf_counter() - t0, 6)

    # Step 2: World L2 (G-K7-2) — extend L1 model with L2 T1 episodes (sharing L1 numerals!)
    t0 = time.perf_counter()
    m_l2 = K7LanguageModel()
    m_l2.restore_k7(l1_blob)
    l2_worlds = M2W.build_l2_t1_episodes(run)
    l2_fbs = [M2W.execute_l2_goal(w, run, k6_params, w.controller_goal()) for w in l2_worlds]
    tb2, tg2, sm2 = pack_l2_feedback_batch(l2_fbs)
    l2_em_stats = m_l2.fit_l2_em(tb2, tg2, sm2, n_iters=15)
    eval_l2 = M2W._eval_l2(run, k6_params, m_l2.decode_l2, oracle=False)
    l2_blob1 = m_l2.export_k7()
    m_l2_reload = K7LanguageModel()
    m_l2_reload.restore_k7(l2_blob1)
    l2_blob2 = m_l2_reload.export_k7()
    timings["l2_fit_and_eval_s"] = round(time.perf_counter() - t0, 6)

    # Step 3: World L3a (G-K7-3a) — shared-lexicon grammar flip (freeze_lex=1, reset_struct)
    t0 = time.perf_counter()
    m_l3a = K7LanguageModel()
    m_l3a.restore_k7(l1_blob)
    lex_before_l3a = m_l3a.lex_logp.copy()
    m_l3a.reset_struct()
    m_l3a.flags[1] = 1  # freeze_lex = 1 -> pure grammar acquisition!
    l3a_fbs = []
    ekey = 0
    for clauses in L1W.T1_ONE_CLAUSE + L1W.T1_TWO_CLAUSE:
        for _ in range(2):
            w = M2W.WorldL3a(run, clauses, episode_key=ekey, goal_visible=1)
            l3a_fbs.append(run_executor_on_world(w, k6_params, w.controller_goal()))
            ekey += 1
    tb3a, bb3a, nb3a, sm3a = pack_feedback_batch(l3a_fbs)
    m_l3a.fit_em(tb3a, bb3a, nb3a, sm3a, n_iters=15, skip_init=True)
    l3a_lex_drift = float(np.max(np.abs(m_l3a.lex_logp - lex_before_l3a)))
    eval_l3a = _eval_l3a_with_k6(run, m_l3a, k6_params)
    timings["l3a_grammar_flip_s"] = round(time.perf_counter() - t0, 6)

    # Step 4: World L3b (G-K7-3b) — 4 counterbalanced fast-mapping folds + structure-reset control
    t0 = time.perf_counter()
    folds = M2W.build_l3b_folds(run)
    l3b_primary = [_eval_l3b_fold(run, l1_blob, k6_params, f, reset_struct_control=False) for f in folds]
    l3b_reset = [_eval_l3b_fold(run, l1_blob, k6_params, f, reset_struct_control=True) for f in folds]
    timings["l3b_fast_mapping_s"] = round(time.perf_counter() - t0, 6)

    max_delta_k6 = float(np.max(np.abs(k6_params - k6_initial)))
    audit = verify_language_independence(CORE_DIR)

    # Pooled L3b summaries
    l3b_zero_tot = sum(r["zero_shot_solved"] for r in l3b_primary)
    l3b_post_tot = sum(r["post_update_solved"] for r in l3b_primary)
    l3b_eval_tot = sum(r["eval_total"] for r in l3b_primary)
    l3b_ret_ok = all(
        r["familiar_grounding_rate"] == 1.0
        and r["familiar_minimal_pairs_both_rate"] == 1.0
        and r["max_delta_existing_lex"] == 0.0
        and r["max_delta_struct"] == 0.0
        for r in l3b_primary
    )
    l3b_reset_post_tot = sum(r["post_update_solved"] for r in l3b_reset)
    l3b_reset_fam_ground = round(float(np.mean([r["familiar_grounding_rate"] for r in l3b_reset])), 6)
    l3b_reset_fam_pairs = round(float(np.mean([r["familiar_minimal_pairs_both_rate"] for r in l3b_reset])), 6)

    g_k7_2 = (
        eval_l2["l2_grounding"]["solve_rate"] == 1.0
        and eval_l2["l2_negation_pairs"]["both_correct_rate"] == 1.0
        and eval_l2["l2_cross_task_recomb"]["solve_rate"] == 1.0
        and eval_l2["l2_heldout_neg_put"]["solve_rate"] == 1.0
        and eval_l2["l2_grounding"]["expensive_errors"] == 0
        and eval_l2["l2_negation_pairs"]["expensive_errors"] == 0
        and eval_l2["l2_cross_task_recomb"]["expensive_errors"] == 0
        and eval_l2["l2_heldout_neg_put"]["expensive_errors"] == 0
        and max_delta_k6 == 0.0
    )
    g_k7_3a = (
        eval_l3a["grounding"]["solve_rate"] == 1.0
        and eval_l3a["minimal_pairs"]["both_correct_rate"] == 1.0
        and eval_l3a["heldout_verb_count"]["solve_rate"] == 1.0
        and eval_l3a["cross_context_holdout"]["solve_rate"] == 1.0
        and l3a_lex_drift == 0.0
    )
    g_k7_3b = (
        l3b_zero_tot == 0
        and l3b_post_tot == l3b_eval_tot
        and l3b_ret_ok
    )

    scientific = {
        "seed": int(seed),
        "k6_counter_artifact": k6_meta,
        "max_delta_k6_counter": max_delta_k6,
        "l2": {
            "em_init_ll": round(float(l2_em_stats[0]), 6),
            "em_final_ll": round(float(l2_em_stats[1]), 6),
            "struct_mr_prob": [round(float(x), 6) for x in np.exp(m_l2.struct_l2_dir[0:2])],
            "struct_neg_prob": [round(float(x), 6) for x in np.exp(m_l2.struct_l2_dir[2:4])],
            "eval": eval_l2,
            "checkpoint_bytes": len(l2_blob1),
            "checkpoint_sha256": hashlib.sha256(l2_blob1).hexdigest(),
            "checkpoint_roundtrip_exact": l2_blob1 == l2_blob2,
        },
        "l3a": {
            "freeze_lex_max_delta": l3a_lex_drift,
            "struct_vc_prob": [round(float(x), 6) for x in np.exp(m_l3a.struct_vc_dir)],
            "struct_seq_prob": [round(float(x), 6) for x in np.exp(m_l3a.struct_seq_dir)],
            "eval": eval_l3a,
        },
        "l3b": {
            "primary_pooled": {
                "zero_shot_solved": f"{l3b_zero_tot}/{l3b_eval_tot}",
                "post_update_solved": f"{l3b_post_tot}/{l3b_eval_tot}",
                "familiar_retention_all_exact": l3b_ret_ok,
            },
            "primary_folds": l3b_primary,
            "structure_reset_control_pooled": {
                "post_update_solved": f"{l3b_reset_post_tot}/{l3b_eval_tot}",
                "mean_familiar_grounding_rate": l3b_reset_fam_ground,
                "mean_familiar_minimal_pairs_both_rate": l3b_reset_fam_pairs,
            },
            "structure_reset_folds": l3b_reset,
        },
        "static_audit": {
            "passed": bool(audit["passed"]),
            "violation_count": len(audit.get("violations", [])),
        },
        "gates": {
            "G-K7-2": g_k7_2,
            "G-K7-3a": g_k7_3a,
            "G-K7-3b": g_k7_3b,
        },
    }
    return scientific, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=L1W.GATE_SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/phase_k7/m2-gate-832.json"))
    parser.add_argument("--runtime-out", type=Path, default=Path("runs/phase_k7/m2-gate-832-runtime.json"))
    args = parser.parse_args()
    sci, rt = run_k7_m2_gate(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sci, sort_keys=True, indent=2) + "\n")
    args.runtime_out.write_text(json.dumps(rt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(sci, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
