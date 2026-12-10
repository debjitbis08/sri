"""Phase K.7 Milestone 1 — Stage 0b K.6-counter oracle validation and Stage 2 L1 evaluation.

Writes deterministic scientific results separately from runtime/latency measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k6_eval as K6E
from experiments import phase_k6_worlds as K6W
from experiments import phase_k7_l1_worlds as W
from src.phase_k6_core.counter import Counter, EVENTS, EVT_DEC, EVT_INC, EVT_NULL, rollout, stop
from src.phase_k6_core.grounding import TallyGrounder
from src.phase_k7_core.interface import (
    make_model,
    pack_feedback_batch,
    pack_goal_spec_batch,
    run_executor_on_world,
)
from src.phase_k7_core.model import A_MAX, C_MAX, K7LanguageModel, extract_event_blocks

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k7_core"
K6_PREP_SEED = 821


def prepare_frozen_k6_counter(k6_seed: int = K6_PREP_SEED) -> tuple[np.ndarray, dict]:
    """Train K.6 World A counter on k6_seed (821) via frozen K.6 code and verify direct probes."""
    run_k6 = K6W.K6Run(k6_seed)
    counter = Counter(k6_seed)
    grounder = TallyGrounder()
    K6E.train_tally(
        lambda target, key, train_mode=False: K6W.WorldATally(
            run_k6, target, key, train_mode=train_mode
        ),
        grounder,
        counter,
        k6_seed,
    )
    params = counter.counter_params.copy()
    # Direct one-hot interface check (k=1..8 inc, k=1..8 dec, 3 cancellations, 2 null delays = 21 probes)
    probe_specs = (
        [([EVT_INC] * k, k) for k in range(1, 9)]
        + [([EVT_DEC] * k, -k) for k in range(1, 9)]
        + [
            ([EVT_INC, EVT_INC, EVT_DEC, EVT_DEC], 0),
            ([EVT_INC, EVT_DEC, EVT_INC, EVT_INC, EVT_DEC], 1),
            ([EVT_DEC, EVT_DEC, EVT_INC], -1),
            ([EVT_INC] + [EVT_NULL] * 20 + [EVT_INC], 2),
            ([EVT_DEC] + [EVT_NULL] * 20 + [EVT_INC], 0),
        ]
    )
    passed = sum(
        int(stop(params, rollout(params, [EVENTS[e] for e in seq]), float(tgt)))
        for seq, tgt in probe_specs
    )
    sha = hashlib.sha256(params.tobytes()).hexdigest()
    meta = {
        "k6_prep_seed": int(k6_seed),
        "params": [float(x) for x in params],
        "params_sha256": sha,
        "direct_probes_passed": passed,
        "direct_probes_total": len(probe_specs),
    }
    return params, meta


def eval_model_on_l1(run: W.K7Run, model: K7LanguageModel, counter_params: np.ndarray, *, oracle: bool = False) -> dict:
    def run_stratum(clause_list, base_key: int) -> dict:
        solved = 0
        timeouts = 0
        for idx, clauses in enumerate(clause_list):
            w = W.WorldL1(run, clauses, episode_key=base_key + idx, goal_visible=0)
            goal = w._ctrl_goal if oracle else model.decode(w.obs().tokens)
            run_executor_on_world(w, counter_params, goal)
            solved += int(w.solved)
            timeouts += int(w.timed_out)
        n = len(clause_list)
        return {
            "n": n,
            "solved": solved,
            "solve_rate": round(solved / n, 6) if n else 0.0,
            "timeouts": timeouts,
        }

    pair_both = 0
    pair_members_solved = 0
    seq_both = 0
    cnt_both = 0
    for pidx, (cl_a, cl_b) in enumerate(W.EVAL_MINIMAL_PAIRS):
        ekey = 2000 + pidx
        wa = W.WorldL1(run, cl_a, episode_key=ekey, goal_visible=0)
        wb = W.WorldL1(run, cl_b, episode_key=ekey, goal_visible=0)
        ga = wa._ctrl_goal if oracle else model.decode(wa.obs().tokens)
        gb = wb._ctrl_goal if oracle else model.decode(wb.obs().tokens)
        run_executor_on_world(wa, counter_params, ga)
        run_executor_on_world(wb, counter_params, gb)
        pair_members_solved += int(wa.solved) + int(wb.solved)
        both = int(wa.solved and wb.solved)
        pair_both += both
        if pidx < 4:
            seq_both += both
        else:
            cnt_both += both

    n_pairs = len(W.EVAL_MINIMAL_PAIRS)
    return {
        "grounding": run_stratum(W.EVAL_GROUNDING, base_key=1000),
        "minimal_pairs": {
            "n_pairs": n_pairs,
            "both_correct": pair_both,
            "both_correct_rate": round(pair_both / n_pairs, 6),
            "single_member_solved": pair_members_solved,
            "single_member_total": 2 * n_pairs,
            "single_member_rate": round(pair_members_solved / (2 * n_pairs), 6),
            "seq_order_both_correct": seq_both,
            "count_attach_both_correct": cnt_both,
        },
        "heldout_verb_count": run_stratum(W.EVAL_HELDOUT_VERB_COUNT, base_key=3000),
        "cross_context_holdout": run_stratum(W.EVAL_CROSS_CONTEXT, base_key=4000),
    }


def _track_tok3_trajectory(run: W.K7Run, tokens_b, blocks_b, n_blocks, solved_mask, counter_params) -> list[float]:
    """Empirically measure P(COUNT=3 | TOK_3) at init and after iterations 1..5."""
    m = make_model(counter_params)
    prev_v = int(m.flags[3])
    tok_list, blk_list = m._prepare_dataset(tokens_b, blocks_b, n_blocks, solved_mask)
    m._init_cooccurrence(tok_list, blk_list, 0.1, prev_v)
    tok3_id = int(run.lexicon[W.LEX_3])
    v3 = m.lookup_token(tok3_id)
    col3 = A_MAX + 3 - 1
    probs = [round(float(np.exp(m.lex_logp[v3, col3])), 6)]
    for _ in range(5):
        e_lex, e_vc, e_seq, _ = m._e_step_and_ll(tok_list, blk_list)
        m._normalize_lex(e_lex, 0.05, prev_v)
        m._normalize_struct(e_vc, e_seq, 0.05)
        probs.append(round(float(np.exp(m.lex_logp[v3, col3])), 6))
    return probs


def run_no_scaffold_arm(run: W.K7Run, counter_params: np.ndarray) -> tuple[K7LanguageModel, dict]:
    """Deterministic sparse-feedback exploration (goal_visible=0, 1 attempt/episode, failed elimination)."""
    model = make_model(counter_params)
    t1_worlds = W.build_t1_episodes(run)
    # Candidate non-terminal actions from obs.acts (strictly excluding terminal done)
    sample_obs = t1_worlds[0].obs()
    nonterm_acts = [int(sample_obs.acts[i, 0]) for i in range(sample_obs.acts.shape[0]) if int(sample_obs.acts[i, 2]) == 0]
    counts_cand = (1, 2, 3)

    # Pre-build deterministic candidate pools for 1-clause and 2-clause lengths
    cand_1 = [(a, n, -1, 0) for a in nonterm_acts for n in counts_cand]
    cand_2 = [
        (a0, n0, a1, n1)
        for a0 in nonterm_acts
        for n0 in (1, 2)
        for a1 in nonterm_acts
        for n1 in (1, 2)
    ]

    eliminated: dict[tuple[int, ...], set[tuple[int, int, int, int]]] = {}
    solved_fbs = []
    solved_templates = set()
    attempts = 0

    for w_src in t1_worlds:
        # Force goal_visible = 0 on the exact same episode_key and clauses
        w = W.WorldL1(run, w_src.clauses, episode_key=w_src.episode_key, goal_visible=0)
        toks = w.obs().tokens
        tkey = tuple(int(x) for x in toks)
        elim = eliminated.setdefault(tkey, set())
        nonpad_len = int(np.count_nonzero(toks))

        # Propose model's MAP decode first if valid and untried; otherwise first untried deterministic candidate
        chosen = None
        if solved_fbs:
            dec = model.decode(toks)
            dtup = (int(dec[0, 0]), int(dec[0, 1]), int(dec[1, 0]), int(dec[1, 1]))
            if dtup[0] >= 0 and dtup[1] > 0 and dtup not in elim:
                chosen = dtup
        if chosen is None:
            pool = cand_1 if nonpad_len == 2 else cand_2
            for c in pool:
                if c not in elim:
                    chosen = c
                    break
        if chosen is None:
            chosen = (-1, 0, -1, 0)

        goal = np.array([[chosen[0], chosen[1]], [chosen[2], chosen[3]]], dtype=np.int64)
        fb = run_executor_on_world(w, counter_params, goal)
        attempts += 1
        if fb.solved:
            solved_fbs.append(fb)
            solved_templates.add(tkey)
            tb, bb, nb, sm = pack_feedback_batch(solved_fbs)
            model.fit_em(tb, bb, nb, sm, n_iters=15)
        else:
            elim.add(chosen)

    stats = {
        "total_attempts": attempts,
        "solved_t1_labels": len(solved_fbs),
        "unique_solved_templates": len(solved_templates),
    }
    return model, stats


def run_feedback_curriculum_arm(
    run: W.K7Run,
    counter_params: np.ndarray,
    *,
    max_retries_1: int = 15,
    max_retries_2: int = 4,
) -> tuple[K7LanguageModel, dict]:
    """Pure feedback-only curriculum (goal_visible=0 from episode 0, zero ctrl_goal ever).

    Stage A: simple 1-clause templates with model-ranked untried proposals + failed-hypothesis elimination.
    Stage B: complex 2-clause templates bootstrapped by Stage A's grounded lexicon (model-ranked proposals).
    """
    model = make_model(counter_params)
    sample_w = W.WorldL1(run, W.T1_ONE_CLAUSE[0], episode_key=0, goal_visible=0)
    sample_obs = sample_w.obs()
    nonterm_acts = [
        int(sample_obs.acts[i, 0])
        for i in range(sample_obs.acts.shape[0])
        if int(sample_obs.acts[i, 2]) == 0
    ]
    cand_1 = [(a, n) for a in nonterm_acts for n in (1, 2, 3)]

    solved_fbs = []
    solved_templates = set()
    stage_a_attempts = 0
    stage_b_attempts = 0
    ep_counter = 0

    def rank_1clause(toks, elim):
        t0 = model.lookup_token(int(toks[0]))
        t1 = model.lookup_token(int(toks[1]))
        scored = []
        for idx_c, (a_id, n) in enumerate(cand_1):
            if (a_id, n) in elim:
                continue
            a_idx = model.lookup_action(a_id)
            if solved_fbs and t0 >= 0 and t1 >= 0 and a_idx >= 0:
                s = max(model.score_1(t0, t1, a_idx, n, 0), model.score_1(t0, t1, a_idx, n, 1))
            elif solved_fbs and a_idx >= 0 and (t0 >= 0 or t1 >= 0):
                # Partial lexical match: use known token's affinity for action or count
                s = -1e9
                c_col = A_MAX + n - 1
                if t0 >= 0:
                    s = max(
                        s,
                        float(model.struct_vc_dir[0] + model.lex_logp[t0, a_idx]),
                        float(model.struct_vc_dir[1] + model.lex_logp[t0, c_col]),
                    )
                if t1 >= 0:
                    s = max(
                        s,
                        float(model.struct_vc_dir[0] + model.lex_logp[t1, c_col]),
                        float(model.struct_vc_dir[1] + model.lex_logp[t1, a_idx]),
                    )
            else:
                s = -1e12
            scored.append((-s, idx_c, a_id, n))
        scored.sort()
        return [(a_id, n) for _, _, a_id, n in scored]

    # Stage A: 1-clause simple templates (goal_visible=0, pass/fail feedback only)
    for clauses in W.T1_ONE_CLAUSE:
        elim = set()
        for _ in range(max_retries_1):
            w = W.WorldL1(run, clauses, episode_key=7000 + ep_counter, goal_visible=0)
            ep_counter += 1
            toks = w.obs().tokens
            ranked = rank_1clause(toks, elim)
            if not ranked:
                break
            a_id, n = ranked[0]
            goal = np.array([[a_id, n], [-1, 0]], dtype=np.int64)
            fb = run_executor_on_world(w, counter_params, goal)
            stage_a_attempts += 1
            if fb.solved:
                solved_fbs.append(fb)
                solved_templates.add(tuple(int(x) for x in toks))
                tb, bb, nb, sm = pack_feedback_batch(solved_fbs)
                model.fit_em(tb, bb, nb, sm, n_iters=15)
                break
            elim.add((a_id, n))

    # Stage B: 2-clause complex templates bootstrapped from Stage A's grounded lexicon
    n_acts = int(model.flags[4])
    for clauses in W.T1_TWO_CLAUSE:
        elim = set()
        for _ in range(max_retries_2):
            w = W.WorldL1(run, clauses, episode_key=7000 + ep_counter, goal_visible=0)
            ep_counter += 1
            toks = w.obs().tokens
            t_idx = [model.lookup_token(int(toks[k])) for k in range(5)]
            # Rank all 4 (d_vc, d_seq) clause decodings under current model
            cand_2 = []
            if n_acts > 0 and all(t >= 0 for t in (t_idx[0], t_idx[1], t_idx[3], t_idx[4])):
                for d_vc in (0, 1):
                    la, ln, ls = model._best_clause_for_dir(t_idx[0], t_idx[1], d_vc, n_acts)
                    ra, rn, rs = model._best_clause_for_dir(t_idx[3], t_idx[4], d_vc, n_acts)
                    for d_seq in (0, 1):
                        s = float(model.struct_vc_dir[d_vc] + model.struct_seq_dir[d_seq] + ls + rs)
                        if d_seq == 0:
                            tup = (int(model.action_ids[la]), int(ln), int(model.action_ids[ra]), int(rn))
                        else:
                            tup = (int(model.action_ids[ra]), int(rn), int(model.action_ids[la]), int(ln))
                        if tup not in elim:
                            cand_2.append((-s, d_vc, d_seq, tup))
            cand_2.sort()
            if not cand_2:
                break
            chosen = cand_2[0][3]
            goal = np.array([[chosen[0], chosen[1]], [chosen[2], chosen[3]]], dtype=np.int64)
            fb = run_executor_on_world(w, counter_params, goal)
            stage_b_attempts += 1
            if fb.solved:
                solved_fbs.append(fb)
                solved_templates.add(tuple(int(x) for x in toks))
                tb, bb, nb, sm = pack_feedback_batch(solved_fbs)
                model.fit_em(tb, bb, nb, sm, n_iters=15)
                break
            elim.add(chosen)

    stats = {
        "stage_a_attempts": stage_a_attempts,
        "stage_b_attempts": stage_b_attempts,
        "total_attempts": stage_a_attempts + stage_b_attempts,
        "solved_t1_labels": len(solved_fbs),
        "unique_solved_templates": len(solved_templates),
    }
    return model, stats


def run_k7_l1_gate(seed: int = W.GATE_SEED) -> tuple[dict, dict]:
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    k6_params, k6_meta = prepare_frozen_k6_counter(K6_PREP_SEED)
    timings["k6_counter_prep_s"] = round(time.perf_counter() - t0, 6)
    k6_params_initial = k6_params.copy()

    run = W.K7Run(seed)

    # Stage 0b: Oracle validation with genuine frozen K.6 counter
    t0 = time.perf_counter()
    dummy = make_model(k6_params)
    stage0b_k6_oracle = eval_model_on_l1(run, dummy, k6_params, oracle=True)
    timings["stage0b_k6_oracle_s"] = round(time.perf_counter() - t0, 6)

    # Collect T1 episodes using frozen K.6 counter executor
    t1_worlds = W.build_t1_episodes(run)
    t1_fbs = []
    t1_tokens_list = []
    t1_ctrl_goals = []
    t1_solved_list = []
    merged_indices = []
    unmerged_indices = []
    for idx, w in enumerate(t1_worlds):
        cg = w.controller_goal()
        fb = run_executor_on_world(w, k6_params, cg)
        t1_fbs.append(fb)
        t1_tokens_list.append(fb.tokens)
        t1_ctrl_goals.append(cg)
        t1_solved_list.append(int(fb.solved))
        _, nb = extract_event_blocks(fb.realized_event_trace)
        is_two_clause = int(np.count_nonzero(fb.tokens)) == 5
        if is_two_clause and nb == 1:
            merged_indices.append(idx)
        else:
            unmerged_indices.append(idx)

    tb_traj, bb_traj, nb_traj, sm_traj = pack_feedback_batch(t1_fbs)
    tb_goal, bb_goal, nb_goal, sm_goal = pack_goal_spec_batch(t1_tokens_list, t1_ctrl_goals, t1_solved_list)

    # Primary arm: T1_trajectory (separated init + EM fit timing)
    m_traj = make_model(k6_params)
    t0 = time.perf_counter()
    prev_v = int(m_traj.flags[3])
    tok_list, blk_list = m_traj._prepare_dataset(tb_traj, bb_traj, nb_traj, sm_traj)
    m_traj._init_cooccurrence(tok_list, blk_list, 0.1, prev_v)
    timings["t1_trajectory_init_s"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()
    em_stats_traj = m_traj.fit_em(tb_traj, bb_traj, nb_traj, sm_traj, n_iters=15, skip_init=True)
    timings["t1_trajectory_em_fit_s"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()
    eval_traj = eval_model_on_l1(run, m_traj, k6_params, oracle=False)
    timings["t1_trajectory_eval_s"] = round(time.perf_counter() - t0, 6)

    # Empirical TOK_3 grounding curve (init + iters 1..5)
    tok3_curve = _track_tok3_trajectory(run, tb_traj, bb_traj, nb_traj, sm_traj, k6_params)

    # Stage 2 control: T1_goal_spec (isolating clause-boundary loss on merged traces)
    t0 = time.perf_counter()
    m_goal = make_model(k6_params)
    em_stats_goal = m_goal.fit_em(tb_goal, bb_goal, nb_goal, sm_goal, n_iters=15)
    eval_goal = eval_model_on_l1(run, m_goal, k6_params, oracle=False)
    timings["t1_goal_spec_fit_eval_s"] = round(time.perf_counter() - t0, 6)

    # Compare T1_trajectory vs T1_goal_spec decode agreement on merged vs unmerged T1 episodes
    merged_agree = sum(
        int(np.array_equal(m_traj.decode(t1_tokens_list[i]), m_goal.decode(t1_tokens_list[i])))
        for i in merged_indices
    )
    unmerged_agree = sum(
        int(np.array_equal(m_traj.decode(t1_tokens_list[i]), m_goal.decode(t1_tokens_list[i])))
        for i in unmerged_indices
    )

    # Stage 2 comparator: enum_4dir_shared_lex
    t0 = time.perf_counter()
    m_enum = make_model(k6_params)
    enum_lls = m_enum.fit_enum_4dir(tb_traj, bb_traj, nb_traj, sm_traj)
    eval_enum = eval_model_on_l1(run, m_enum, k6_params, oracle=False)
    timings["enum_4dir_selection_eval_s"] = round(time.perf_counter() - t0, 6)

    # Stage 2 control: T1_no_scaffold
    t0 = time.perf_counter()
    m_noscaf, noscaf_stats = run_no_scaffold_arm(run, k6_params)
    eval_noscaf = eval_model_on_l1(run, m_noscaf, k6_params, oracle=False)
    timings["t1_no_scaffold_explore_eval_s"] = round(time.perf_counter() - t0, 6)

    # Stage 2 control: T1_feedback_curriculum (pure feedback-only, simple -> complex, zero ctrl_goal)
    t0 = time.perf_counter()
    m_fbcurr, fbcurr_stats = run_feedback_curriculum_arm(run, k6_params)
    eval_fbcurr = eval_model_on_l1(run, m_fbcurr, k6_params, oracle=False)
    timings["t1_feedback_curriculum_eval_s"] = round(time.perf_counter() - t0, 6)

    # Checkpoint K701 round-trip & drift check
    blob1 = m_traj.export_k7()
    m_reload = K7LanguageModel()
    m_reload.restore_k7(blob1)
    blob2 = m_reload.export_k7()
    max_delta_theta = float(
        max(
            np.max(np.abs(m_traj.lex_logp - m_reload.lex_logp)),
            np.max(np.abs(m_traj.struct_vc_dir - m_reload.struct_vc_dir)),
            np.max(np.abs(m_traj.struct_seq_dir - m_reload.struct_seq_dir)),
            np.max(np.abs(m_traj.k6_counter_params - m_reload.k6_counter_params)),
        )
    )
    max_delta_k6 = float(np.max(np.abs(k6_params - k6_params_initial)))

    # Static language-independence audit
    audit = verify_language_independence(CORE_DIR)

    # Warmed-up parse latency benchmark (R=200 repeats over 42 eval utterances)
    eval_tokens = [run.encode_clauses_to_tokens(cl) for cl in W.EVAL_GROUNDING]
    for cl_a, cl_b in W.EVAL_MINIMAL_PAIRS:
        eval_tokens.append(run.encode_clauses_to_tokens(cl_a))
        eval_tokens.append(run.encode_clauses_to_tokens(cl_b))
    eval_tokens.extend(run.encode_clauses_to_tokens(cl) for cl in W.EVAL_HELDOUT_VERB_COUNT)
    eval_tokens.extend(run.encode_clauses_to_tokens(cl) for cl in W.EVAL_CROSS_CONTEXT)

    for _ in range(50):
        for tok in eval_tokens:
            m_traj.decode(tok)
    rep_us = []
    for _ in range(200):
        s_t = time.perf_counter()
        for tok in eval_tokens:
            m_traj.decode(tok)
        rep_us.append((time.perf_counter() - s_t) * 1e6 / len(eval_tokens))
    rep_arr = np.array(rep_us, dtype=np.float64)
    timings["parse_latency_bench"] = {
        "warmup_repeats": 50,
        "measured_repeats": 200,
        "utterances_per_repeat": len(eval_tokens),
        "median_us_per_utterance": round(float(np.median(rep_arr)), 3),
        "iqr_us_per_utterance": round(float(np.percentile(rep_arr, 75) - np.percentile(rep_arr, 25)), 3),
    }

    # Gate checks (G-K7-1a, G-K7-1b, G-K7-1c)
    g_a = (
        stage0b_k6_oracle["grounding"]["solve_rate"] == 1.0
        and stage0b_k6_oracle["minimal_pairs"]["both_correct_rate"] == 1.0
        and stage0b_k6_oracle["heldout_verb_count"]["solve_rate"] == 1.0
        and stage0b_k6_oracle["cross_context_holdout"]["solve_rate"] == 1.0
        and max_delta_k6 == 0.0
    )
    g_b = (
        eval_traj["grounding"]["solve_rate"] == 1.0
        and eval_traj["minimal_pairs"]["both_correct_rate"] == 1.0
        and eval_traj["heldout_verb_count"]["solve_rate"] == 1.0
        and eval_traj["cross_context_holdout"]["solve_rate"] == 1.0
    )
    g_c = (
        bool(audit["passed"])
        and len(blob1) < 64 * 1024
        and blob1 == blob2
        and max_delta_theta == 0.0
        and max_delta_k6 == 0.0
    )

    scientific = {
        "seed": int(seed),
        "k6_counter_artifact": k6_meta,
        "stage0b_k6_oracle": stage0b_k6_oracle,
        "t1_accounting": {
            "total_episodes": len(t1_worlds),
            "controller_solved": sum(t1_solved_list),
            "merged_same_verb_episodes": len(merged_indices),
            "unmerged_episodes": len(unmerged_indices),
        },
        "arms": {
            "T1_trajectory": {
                "total_attempts": len(t1_worlds),
                "solved_t1_labels": sum(t1_solved_list),
                "unique_solved_templates": len(set(tuple(int(x) for x in t) for t in t1_tokens_list)),
                "em_init_ll": round(float(em_stats_traj[0]), 6),
                "em_final_ll": round(float(em_stats_traj[1]), 6),
                "struct_vc_prob": [round(float(x), 6) for x in np.exp(m_traj.struct_vc_dir)],
                "struct_seq_prob": [round(float(x), 6) for x in np.exp(m_traj.struct_seq_dir)],
                "tok3_grounding_curve_init_to_iter5": tok3_curve,
                "eval": eval_traj,
            },
            "T1_goal_spec": {
                "total_attempts": len(t1_worlds),
                "solved_t1_labels": sum(t1_solved_list),
                "unique_solved_templates": len(set(tuple(int(x) for x in t) for t in t1_tokens_list)),
                "em_init_ll": round(float(em_stats_goal[0]), 6),
                "em_final_ll": round(float(em_stats_goal[1]), 6),
                "merged_trace_decode_agreement": f"{merged_agree}/{len(merged_indices)}",
                "unmerged_trace_decode_agreement": f"{unmerged_agree}/{len(unmerged_indices)}",
                "eval": eval_goal,
            },
            "enum_4dir_shared_lex": {
                "total_attempts": len(t1_worlds),
                "solved_t1_labels": sum(t1_solved_list),
                "direction_log_likelihoods_vc0seq0_vc0seq1_vc1seq0_vc1seq1": [
                    round(float(x), 6) for x in enum_lls
                ],
                "selected_vc_dir": int(np.argmax(m_enum.struct_vc_dir)),
                "selected_seq_dir": int(np.argmax(m_enum.struct_seq_dir)),
                "eval": eval_enum,
            },
            "T1_no_scaffold": {
                **noscaf_stats,
                "eval": eval_noscaf,
            },
            "T1_feedback_curriculum": {
                **fbcurr_stats,
                "eval": eval_fbcurr,
            },
        },
        "checkpoint": {
            "bytes": len(blob1),
            "sha256": hashlib.sha256(blob1).hexdigest(),
            "roundtrip_exact": blob1 == blob2,
            "max_delta_theta": max_delta_theta,
            "max_delta_k6_counter": max_delta_k6,
        },
        "static_audit": {
            "passed": bool(audit["passed"]),
            "violation_count": len(audit.get("violations", [])),
        },
        "gates": {
            "G-K7-1a": g_a,
            "G-K7-1b": g_b,
            "G-K7-1c": g_c,
        },
    }
    return scientific, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=W.GATE_SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/phase_k7/l1-gate-832.json"))
    parser.add_argument("--runtime-out", type=Path, default=Path("runs/phase_k7/l1-gate-832-runtime.json"))
    args = parser.parse_args()
    sci, rt = run_k7_l1_gate(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sci, sort_keys=True, indent=2) + "\n")
    args.runtime_out.write_text(json.dumps(rt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(sci, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
