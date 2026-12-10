"""Phase K.8 Milestone 1 — Stage 0 Oracle & Stage 1 Baselines on World R1.

Implements frozen contract `docs/phase-k8-r1-world-gate-contract.md`:
  - Stage 0 Oracle (`G-K8-1-S0`): frozen K.6 counter (seed 821, 21/21 probes),
    calibrated opaque `(P_exec, T_next)` table, reset `no_exec_code` from `obs_disc[0, 2]`,
    and `obs_acts` row-permutation invariance check;
  - Stage 1 Baselines (`G-K8-1-S1`):
      1. `two_entry_table_tree_baseline` (standalone feedback-only learner on T1,
         shared-slate serialized transcript `runs/phase_k8/r1-t1-transcript-<seed>.npz`);
      2. `k7_fixed_frame_baseline`;
      3. `bag_of_leaf_frames_baseline`;
      4. `top1_parse_blind_baseline`.
  - Strictly separates deterministic scientific receipt (`r1-baseline-<seed>.json`)
    from nondeterministic timing receipt (`r1-baseline-<seed>-runtime.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments import k8_numeric_parseslate as NPS
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k8_r1_worlds as W
from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, stop

ROOT = Path(__file__).resolve().parents[1]
R_MAX = 12


# =============================================================================
# Frozen K.6 Clause Executor (Row-Order Invariant, Opaque Reset Reference)
# =============================================================================


class K8R1ClauseExecutor:
    """Executes an ordered list of `(opaque_action_id, count)` clauses using the frozen K.6 counter.

    Reads `done_act` from `obs_acts[obs_acts[:, 2] == 1, 0]` (invariant to `obs_acts` row order)
    and reads `no_exec_code` directly from reset `obs_disc[0, 2]` (zero simulator internals).
    """

    def __init__(self, counter_params: np.ndarray) -> None:
        self.counter_params = np.array(counter_params, dtype=np.float64, copy=True)

    def run(
        self,
        world: W.WorldR1,
        clauses: list[tuple[int, int]],
    ) -> tuple[int, list[tuple[int, np.ndarray]]]:
        """Run `clauses` on `world` until `L1_DONE` or `MAX_STEPS`.

        Returns `(solved, raw_step_trace)` where `raw_step_trace` is `[(act_id, obs_disc_post)]`.
        """
        obs = world.obs()
        done_rows = np.flatnonzero(obs.acts[:, 2] == 1)
        done_act = int(obs.acts[done_rows[0], 0])
        k_exec = int(obs.disc[0, 1])
        no_exec_code = int(obs.disc[0, 2])

        clause_idx = 0
        value = 0.0
        trace: list[tuple[int, np.ndarray]] = []

        while not world.done:
            while clause_idx < len(clauses):
                act_id, target_n = clauses[clause_idx]
                if act_id < 0 or target_n <= 0:
                    clause_idx += 1
                    value = 0.0
                    continue
                if stop(self.counter_params, value, float(target_n)):
                    clause_idx += 1
                    value = 0.0
                    continue
                break

            action = clauses[clause_idx][0] if clause_idx < len(clauses) else done_act
            obs = world.step(action)
            trace.append((int(action), obs.disc.copy()))

            if action == done_act:
                break

            rows = np.flatnonzero(obs.disc[:, 1] == k_exec)
            succeeded = int(obs.disc[rows[0], 2] != no_exec_code) if rows.size > 0 else 0
            evt = EVT_INC if succeeded == 1 else EVT_NULL
            value = float(advance(self.counter_params, value, EVENTS[evt]))
            if succeeded == 0:
                # Wall bump or noop terminates remaining clauses cleanly
                clause_idx = len(clauses)

        return int(world.solved), trace


# =============================================================================
# Generic Binary Tree Traversal & Opaque Prefix Feasibility Checker
# =============================================================================


def traverse_parseslate_slot(
    nps: NPS.NumericParseSlate,
    slot: int,
    pred_map: dict[int, int],
    num_map: dict[int, int],
    conn_map: dict[int, int],
) -> list[tuple[int, int]] | None:
    """Traverse binary tree in `slot` using `(pred_map, num_map, conn_map)`.

    Returns `None` if any required leaf or connective binding is unresolved.
    """
    if nps.alt_valid[slot] == 0:
        return None
    mentions = {int(r[0]): int(r[3]) for r in nps.mentions[slot] if int(r[0]) != 0}
    frames = {
        int(r[0]): (int(r[1]), mentions.get(int(r[3]), 0))
        for r in nps.frames[slot]
        if int(r[0]) != 0
    }
    edges = {
        int(r[0]): (int(r[1]), int(r[2]), int(r[3]))
        for r in nps.discourse_edges[slot]
        if int(r[0]) != 0
    }
    root = int(nps.root_node_id[slot])

    def walk(nid: int) -> list[tuple[int, int]] | None:
        if nid in frames:
            pred_id, num_id = frames[nid]
            if pred_id not in pred_map or num_id not in num_map:
                return None
            return [(pred_map[pred_id], num_map[num_id])]
        lc, rc, rel_id = edges[nid]
        if rel_id not in conn_map:
            return None
        left_res = walk(lc)
        right_res = walk(rc)
        if left_res is None or right_res is None:
            return None
        return (left_res + right_res) if conn_map[rel_id] == W.SEQ_FWD else (right_res + left_res)

    return walk(root)


def simulate_prefix_feasible(
    clauses: list[tuple[int, int]],
    local_code_0: int,
    p_exec: dict[tuple[int, int], int],
    t_next: dict[tuple[int, int], int],
) -> bool:
    """Check feasibility of `clauses` prefix from `local_code_0` using ONLY opaque `(P_exec, T_next)`."""
    cur_code = int(local_code_0)
    for act_id, count in clauses:
        for _ in range(count):
            key = (cur_code, int(act_id))
            if key not in p_exec or p_exec[key] == 0:
                return False
            # Stop after verifying first motion step (local_code only sees 1-step neighborhood)
            nxt = t_next[key]
            if nxt == cur_code:
                # Motion succeeded in open area or unchanged pattern; prefix step succeeded
                return True
            cur_code = nxt
            # Pure turn updates cur_code and continues to check next step
    return True


def choose_feasible_alt(
    nps: NPS.NumericParseSlate,
    local_code_0: int,
    pred_map: dict[int, int],
    num_map: dict[int, int],
    conn_map: dict[int, int],
    p_exec: dict[tuple[int, int], int],
    t_next: dict[tuple[int, int], int],
) -> tuple[int, list[tuple[int, int]] | None]:
    """Commit to `chosen_alt ∈ {0, 1}` BEFORE emitting any action."""
    if nps.alt_valid[1] == 0:
        clauses0 = traverse_parseslate_slot(nps, 0, pred_map, num_map, conn_map)
        return 0, clauses0

    feas: list[tuple[int, list[tuple[int, int]]]] = []
    for k in (0, 1):
        clauses_k = traverse_parseslate_slot(nps, k, pred_map, num_map, conn_map)
        if clauses_k is not None and simulate_prefix_feasible(clauses_k, local_code_0, p_exec, t_next):
            feas.append((k, clauses_k))
    if len(feas) == 1:
        return feas[0]
    if len(feas) == 2:
        return feas[0]
    return -1, None


# =============================================================================
# Evaluation Harness (Frozen Updates & Retries on All Strata)
# =============================================================================


def eval_policy_on_strata(
    run: W.K8Run,
    datasets: dict[str, list[W.R1EpisodeSpec]],
    executor: K8R1ClauseExecutor,
    decide_fn,
    *,
    override_act_row_perm: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen policy (`0` updates, `0` retries) across all 5 R1 evaluation strata."""
    out: dict[str, Any] = {}

    # 1. r1_grounding (/24)
    g_solved = 0
    for spec in datasets["r1_grounding"]:
        w = W.WorldR1(run, spec, override_act_row_perm=override_act_row_perm)
        _, clauses = decide_fn(w.obs())
        solved, _ = executor.run(w, [] if clauses is None else clauses)
        g_solved += solved
    out["r1_grounding"] = {"solved": g_solved, "total": len(datasets["r1_grounding"])}

    # 2. r1_numeral_transfer (/9)
    nt_solved = 0
    for spec in datasets["r1_numeral_transfer"]:
        w = W.WorldR1(run, spec, override_act_row_perm=override_act_row_perm)
        _, clauses = decide_fn(w.obs())
        solved, _ = executor.run(w, [] if clauses is None else clauses)
        nt_solved += solved
    out["r1_numeral_transfer"] = {"solved": nt_solved, "total": len(datasets["r1_numeral_transfer"])}

    # 3. r1_length_and_shape_extrap (/48 + stratified /16, /12, /10, /10)
    by_shape: dict[str, list[int]] = {
        "k3": [0, 0],
        "k4_balanced": [0, 0],
        "k4_left_skewed": [0, 0],
        "k4_right_skewed": [0, 0],
    }
    ext_solved = 0
    for spec in datasets["r1_length_and_shape_extrap"]:
        w = W.WorldR1(run, spec, override_act_row_perm=override_act_row_perm)
        _, clauses = decide_fn(w.obs())
        solved, _ = executor.run(w, [] if clauses is None else clauses)
        ext_solved += solved
        by_shape[spec.shape_tag][0] += solved
        by_shape[spec.shape_tag][1] += 1
    out["r1_length_and_shape_extrap"] = {
        "solved": ext_solved,
        "total": len(datasets["r1_length_and_shape_extrap"]),
        "by_shape": {k: {"solved": v[0], "total": v[1]} for k, v in by_shape.items()},
    }

    # 4. r1_nested_precedence_pairs (/16 pairs, /32 eps)
    nested_by_pair: dict[int, list[int]] = {}
    nested_ep_solved = 0
    for spec in datasets["r1_nested_precedence_pairs"]:
        w = W.WorldR1(run, spec, override_act_row_perm=override_act_row_perm)
        _, clauses = decide_fn(w.obs())
        solved, _ = executor.run(w, [] if clauses is None else clauses)
        nested_ep_solved += solved
        nested_by_pair.setdefault(spec.pair_id, []).append(solved)
    nested_both = sum(1 for vals in nested_by_pair.values() if len(vals) == 2 and all(v == 1 for v in vals))
    out["r1_nested_precedence_pairs"] = {
        "both_correct": nested_both,
        "total_pairs": len(nested_by_pair),
        "episode_solved": nested_ep_solved,
        "total_episodes": len(datasets["r1_nested_precedence_pairs"]),
    }

    # 5. r1_parse_ambiguity (/16 pairs, /32 eps)
    ambig_by_pair: dict[int, list[tuple[int, int]]] = {}
    first_choice_ok = 0
    exec_ok = 0
    wall_bumps = 0
    for spec in datasets["r1_parse_ambiguity"]:
        w = W.WorldR1(run, spec, override_act_row_perm=override_act_row_perm)
        chosen_alt, clauses = decide_fn(w.obs())
        fc = int(chosen_alt == spec.gold_alt)
        solved, _ = executor.run(w, [] if clauses is None else clauses)
        first_choice_ok += fc
        exec_ok += solved
        wall_bumps += w.wall_bumps
        ambig_by_pair.setdefault(spec.pair_id, []).append((fc, solved))
    ambig_both = sum(
        1
        for vals in ambig_by_pair.values()
        if len(vals) == 2 and all(fc == 1 and sv == 1 for fc, sv in vals)
    )
    out["r1_parse_ambiguity"] = {
        "both_worlds_correct": ambig_both,
        "total_pairs": len(ambig_by_pair),
        "first_choice_correct": first_choice_ok,
        "eventual_execution_correct": exec_ok,
        "total_episodes": len(datasets["r1_parse_ambiguity"]),
        "wall_bumps": wall_bumps,
        "mean_sensing_cost": 0.0,
    }
    return out


# =============================================================================
# Stage 1 Standalone Feedback-Only Leaf & Connective Learner (T1)
# =============================================================================


def train_stage1_two_entry_baseline(
    run: W.K8Run,
    t1_episodes: list[W.R1EpisodeSpec],
    executor: K8R1ClauseExecutor,
    transcript_out: Path,
) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[str, Any]]:
    """Train `two_entry_table_tree_baseline` strictly from `T1` terminal `solved` feedback.

    Deterministic proposal order (`attempt 0` + up to `R_MAX = 12` retries per episode):
      - Identifies non-DONE motion action IDs from `obs_acts[:, 2] == 0` (row-order invariant).
      - On `k = 1`: proposes bound `(act_id, count)` if both bound; else enumerates remaining
        un-refuted consistent `(act_id, count)` pairs in seeded deterministic order.
      - On `k = 2`: if both leaves bound and `rel_id` unbound, proposes `SEQ_FWD` on `attempt 0`
        and `SEQ_REV` on `retry 1`; updates `conn_map` on `solved == 1`.
    Saves shared-slate serialized transcript `.npz` (retries share episode slate via `episode_idx`).
    """
    gen = W.rng(run.seed, 99)

    pred_map: dict[int, int] = {}
    num_map: dict[int, int] = {}
    conn_map: dict[int, int] = {}
    # Refuted `(pred_id, num_id) -> set[(act_id, count)]`
    refuted_leaf: dict[tuple[int, int], set[tuple[int, int]]] = {}
    # Refuted `rel_id -> set[dir]`
    refuted_conn: dict[int, set[int]] = {}

    # Shared-slate transcript buffers
    ep_mentions = np.zeros((len(t1_episodes), NPS.K_ALT, NPS.M_MAX, 6), dtype=np.int64)
    ep_frames = np.zeros((len(t1_episodes), NPS.K_ALT, NPS.F_MAX, 7), dtype=np.int64)
    ep_edges = np.zeros((len(t1_episodes), NPS.K_ALT, NPS.E_MAX, 4), dtype=np.int64)
    ep_roots = np.zeros((len(t1_episodes), NPS.K_ALT), dtype=np.int64)
    ep_valid = np.zeros((len(t1_episodes), NPS.K_ALT), dtype=np.uint8)

    att_ep_idx: list[int] = []
    att_num: list[int] = []
    att_solved: list[int] = []
    att_n_steps: list[int] = []
    att_actions: list[np.ndarray] = []
    att_obs_disc: list[np.ndarray] = []

    leaf_train_hits: dict[int, int] = {}
    num_train_hits: dict[int, int] = {}
    conn_train_hits: dict[int, int] = {}
    total_attempts = 0
    total_retries = 0
    total_steps = 0
    total_solved_eps = 0

    # Deterministic candidate action order from sorted non-DONE IDs (invariant to obs_acts row order!)
    obs_probe = W.WorldR1(run, t1_episodes[0]).obs()
    non_done_ids = sorted(int(r[0]) for r in obs_probe.acts if int(r[2]) == 0)
    # Seed-shuffled proposal order over (act_id, count in 1..3)
    all_leaf_cands = [(aid, cnt) for aid in non_done_ids for cnt in (1, 2, 3)]
    cand_order = [all_leaf_cands[int(i)] for i in gen.permutation(len(all_leaf_cands))]

    for ep_i, spec in enumerate(t1_episodes):
        nps = spec.parse_slate
        ep_mentions[ep_i] = nps.mentions
        ep_frames[ep_i] = nps.frames
        ep_edges[ep_i] = nps.discourse_edges
        ep_roots[ep_i] = nps.root_node_id
        ep_valid[ep_i] = nps.alt_valid

        mentions = {int(r[0]): int(r[3]) for r in nps.mentions[0] if int(r[0]) != 0}
        frames = {
            int(r[0]): (int(r[1]), mentions.get(int(r[3]), 0))
            for r in nps.frames[0]
            if int(r[0]) != 0
        }
        edges = {
            int(r[0]): (int(r[1]), int(r[2]), int(r[3]))
            for r in nps.discourse_edges[0]
            if int(r[0]) != 0
        }

        ep_solved = 0
        for attempt in range(1 + R_MAX):
            w = W.WorldR1(run, spec)
            proposal: list[tuple[int, int]] = []
            proposed_meta: tuple[Any, ...] = ()

            if len(frames) == 1:
                pred_id, num_id = next(iter(frames.values()))
                ref = refuted_leaf.setdefault((pred_id, num_id), set())
                used_acts = set(pred_map.values())
                used_nums = set(num_map.values())

                chosen: tuple[int, int] | None = None
                if pred_id in pred_map and num_id in num_map:
                    chosen = (pred_map[pred_id], num_map[num_id])
                else:
                    for aid, cnt in cand_order:
                        if (aid, cnt) in ref:
                            continue
                        if pred_id in pred_map and aid != pred_map[pred_id]:
                            continue
                        if pred_id not in pred_map and aid in used_acts:
                            continue
                        if num_id in num_map and cnt != num_map[num_id]:
                            continue
                        if num_id not in num_map and cnt in used_nums:
                            continue
                        chosen = (aid, cnt)
                        break
                if chosen is not None:
                    proposal = [chosen]
                    proposed_meta = ("k1", pred_id, num_id, chosen[0], chosen[1])
            elif len(frames) == 2 and len(edges) == 1:
                root = int(nps.root_node_id[0])
                lc, rc, rel_id = edges[root]
                p_l, n_l = frames[lc]
                p_r, n_r = frames[rc]
                if p_l in pred_map and n_l in num_map and p_r in pred_map and n_r in num_map:
                    c_l = (pred_map[p_l], num_map[n_l])
                    c_r = (pred_map[p_r], num_map[n_r])
                    ref_c = refuted_conn.setdefault(rel_id, set())
                    if rel_id in conn_map:
                        d_try = conn_map[rel_id]
                    else:
                        d_try = W.SEQ_FWD if W.SEQ_FWD not in ref_c else W.SEQ_REV
                    proposal = [c_l, c_r] if d_try == W.SEQ_FWD else [c_r, c_l]
                    proposed_meta = ("k2", rel_id, d_try)

            solved, trace = executor.run(w, proposal)
            total_attempts += 1
            if attempt > 0:
                total_retries += 1
            total_steps += len(trace)

            # Record shared-slate transcript entry
            act_buf = np.zeros((W.MAX_STEPS,), dtype=np.int64)
            disc_buf = np.zeros((W.MAX_STEPS, 2, 3), dtype=np.int64)
            for s_idx, (a_id, d_arr) in enumerate(trace[: W.MAX_STEPS]):
                act_buf[s_idx] = a_id
                disc_buf[s_idx] = d_arr
            att_ep_idx.append(ep_i)
            att_num.append(attempt)
            att_solved.append(solved)
            att_n_steps.append(len(trace))
            att_actions.append(act_buf)
            att_obs_disc.append(disc_buf)

            # Update bindings strictly from terminal `solved` bit
            if proposed_meta:
                if proposed_meta[0] == "k1":
                    _, pred_id, num_id, aid, cnt = proposed_meta
                    if solved == 1:
                        pred_map[pred_id] = aid
                        num_map[num_id] = cnt
                        leaf_train_hits[pred_id] = leaf_train_hits.get(pred_id, 0) + 1
                        num_train_hits[num_id] = num_train_hits.get(num_id, 0) + 1
                    else:
                        refuted_leaf.setdefault((pred_id, num_id), set()).add((aid, cnt))
                elif proposed_meta[0] == "k2":
                    _, rel_id, d_try = proposed_meta
                    if solved == 1:
                        conn_map[rel_id] = d_try
                        conn_train_hits[rel_id] = conn_train_hits.get(rel_id, 0) + 1
                    else:
                        refuted_conn.setdefault(rel_id, set()).add(d_try)

            if solved == 1:
                ep_solved = 1
                break

        total_solved_eps += ep_solved

    transcript_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        transcript_out,
        ep_mentions=ep_mentions,
        ep_frames=ep_frames,
        ep_edges=ep_edges,
        ep_roots=ep_roots,
        ep_valid=ep_valid,
        att_ep_idx=np.array(att_ep_idx, dtype=np.int64),
        att_num=np.array(att_num, dtype=np.int64),
        att_solved=np.array(att_solved, dtype=np.uint8),
        att_n_steps=np.array(att_n_steps, dtype=np.int64),
        att_actions=np.stack(att_actions, axis=0) if att_actions else np.zeros((0, W.MAX_STEPS), dtype=np.int64),
        att_obs_disc=np.stack(att_obs_disc, axis=0) if att_obs_disc else np.zeros((0, W.MAX_STEPS, 2, 3), dtype=np.int64),
    )

    stats = {
        "t1_episodes": len(t1_episodes),
        "t1_episodes_solved": total_solved_eps,
        "total_attempts": total_attempts,
        "total_retries": total_retries,
        "total_steps": total_steps,
        "pred_bindings_learned": len(pred_map),
        "num_bindings_learned": len(num_map),
        "conn_bindings_learned": len(conn_map),
        "leaf_train_hits_by_id": {str(k): v for k, v in sorted(leaf_train_hits.items())},
        "num_train_hits_by_id": {str(k): v for k, v in sorted(num_train_hits.items())},
        "conn_train_hits_by_id": {str(k): v for k, v in sorted(conn_train_hits.items())},
        "transcript_path": str(transcript_out.relative_to(ROOT)),
        "transcript_bytes": int(transcript_out.stat().st_size),
    }
    return pred_map, num_map, conn_map, stats


# =============================================================================
# Main Stage 0 + Stage 1 Runner
# =============================================================================


def run_stage0_and_stage1(seed: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # 1. Frozen K.6 counter (seed 821, 21/21 direct probes)
    t0 = time.perf_counter()
    k6_params, k6_meta = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)
    k6_params_before = k6_params.copy()
    timings["k6_counter_prep_s"] = round(time.perf_counter() - t0, 6)

    # 2. World R1 fixtures & deterministic kinematic calibration
    t0 = time.perf_counter()
    run = W.K8Run(seed)
    datasets = W.build_r1_datasets(run)
    cal_transitions = W.build_calibration_transitions(run)
    p_exec, t_next = W.fit_kinematic_table(cal_transitions)
    timings["world_and_calibration_s"] = round(time.perf_counter() - t0, 6)

    executor = K8R1ClauseExecutor(k6_params)

    # Gold bindings for Stage 0 oracle & non-learning negative controls
    gold_pred = {int(run.lexicon[W.ACTION_TO_LEX[a]]): run.schema.act_ids[a] for a in W.MOTION_ACTIONS}
    gold_num = {int(run.lexicon[W.COUNT_TO_LEX[n]]): n for n in (1, 2, 3)}
    gold_conn = {int(run.lexicon[W.CONN_TO_LEX[d]]): d for d in (W.SEQ_FWD, W.SEQ_REV)}

    # --- Stage 0 Oracle ---
    t0 = time.perf_counter()

    def oracle_decide(obs: W.K8R1Obs):
        assert obs.parse_slate is not None
        local_code_0 = int(obs.disc[1, 2])
        return choose_feasible_alt(obs.parse_slate, local_code_0, gold_pred, gold_num, gold_conn, p_exec, t_next)

    stage0_res = eval_policy_on_strata(run, datasets, executor, oracle_decide)
    # Row-permutation invariance check on obs_acts
    rev_perm = tuple(reversed(run.schema.act_row_perm))
    stage0_perm_res = eval_policy_on_strata(run, datasets, executor, oracle_decide, override_act_row_perm=rev_perm)
    act_row_perm_invariant = stage0_res == stage0_perm_res
    timings["stage0_oracle_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 1 Baseline 1: two_entry_table_tree_baseline (standalone T1 feedback learner) ---
    t0 = time.perf_counter()
    t1_all = datasets["t1_k1"] + datasets["t1_k2"]
    transcript_path = ROOT / f"runs/phase_k8/r1-t1-transcript-{seed}.npz"
    l_pred, l_num, l_conn, t1_stats = train_stage1_two_entry_baseline(run, t1_all, executor, transcript_path)

    def two_entry_decide(obs: W.K8R1Obs):
        assert obs.parse_slate is not None
        local_code_0 = int(obs.disc[1, 2])
        return choose_feasible_alt(obs.parse_slate, local_code_0, l_pred, l_num, l_conn, p_exec, t_next)

    two_entry_res = eval_policy_on_strata(run, datasets, executor, two_entry_decide)
    timings["stage1_two_entry_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 1 Baseline 2: k7_fixed_frame_baseline (fixed k <= 2 flat parser) ---
    t0 = time.perf_counter()

    def k7_fixed_decide(obs: W.K8R1Obs):
        assert obs.parse_slate is not None
        nps = obs.parse_slate
        n_leaves = int(np.count_nonzero(nps.frames[0, :, 0] != 0))
        if n_leaves > 2:
            return 0, []  # K.7 fixed-frame parser cannot represent k > 2
        return 0, traverse_parseslate_slot(nps, 0, gold_pred, gold_num, gold_conn)

    k7_fixed_res = eval_policy_on_strata(run, datasets, executor, k7_fixed_decide)
    timings["stage1_k7_fixed_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 1 Baseline 3: bag_of_leaf_frames_baseline (strips discourse_edges) ---
    t0 = time.perf_counter()

    def bag_of_frames_decide(obs: W.K8R1Obs):
        assert obs.parse_slate is not None
        nps = obs.parse_slate
        mentions = {int(r[0]): int(r[3]) for r in nps.mentions[0] if int(r[0]) != 0}
        clauses: list[tuple[int, int]] = []
        for r in nps.frames[0]:
            if int(r[0]) == 0:
                continue
            pred_id, num_id = int(r[1]), mentions.get(int(r[3]), 0)
            clauses.append((gold_pred[pred_id], gold_num[num_id]))
        return 0, clauses

    bag_res = eval_policy_on_strata(run, datasets, executor, bag_of_frames_decide)
    timings["stage1_bag_of_frames_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 1 Baseline 4: top1_parse_blind_baseline (always commits alt 0) ---
    t0 = time.perf_counter()

    def top1_blind_decide(obs: W.K8R1Obs):
        assert obs.parse_slate is not None
        return 0, traverse_parseslate_slot(obs.parse_slate, 0, gold_pred, gold_num, gold_conn)

    top1_res = eval_policy_on_strata(run, datasets, executor, top1_blind_decide)
    timings["stage1_top1_blind_s"] = round(time.perf_counter() - t0, 6)

    max_delta_k6 = float(np.max(np.abs(executor.counter_params - k6_params_before)))
    timings["total_s"] = round(time.perf_counter() - t_all, 6)

    # Gate checks (exact integer thresholds per frozen contract §5.1 & §5.2)
    gates = {
        "G-K8-1-S0_grounding": stage0_res["r1_grounding"]["solved"] == 24,
        "G-K8-1-S0_numeral_transfer": stage0_res["r1_numeral_transfer"]["solved"] == 9,
        "G-K8-1-S0_extrap": stage0_res["r1_length_and_shape_extrap"]["solved"] == 48,
        "G-K8-1-S0_nested": stage0_res["r1_nested_precedence_pairs"]["both_correct"] == 16,
        "G-K8-1-S0_ambig_both": stage0_res["r1_parse_ambiguity"]["both_worlds_correct"] == 16,
        "G-K8-1-S0_ambig_first": stage0_res["r1_parse_ambiguity"]["first_choice_correct"] == 32,
        "G-K8-1-S0_ambig_bumps": stage0_res["r1_parse_ambiguity"]["wall_bumps"] == 0,
        "G-K8-1-S0_k6_zero_drift": max_delta_k6 == 0.0,
        "G-K8-1-S0_act_row_perm_invariant": act_row_perm_invariant,
        "G-K8-1-S1_k7_fixed_fails_extrap": k7_fixed_res["r1_length_and_shape_extrap"]["solved"] == 0,
        "G-K8-1-S1_k7_fixed_fails_nested": k7_fixed_res["r1_nested_precedence_pairs"]["both_correct"] == 0,
        "G-K8-1-S1_bag_zero_nested": bag_res["r1_nested_precedence_pairs"]["both_correct"] == 0,
        "G-K8-1-S1_top1_zero_ambig_both": top1_res["r1_parse_ambiguity"]["both_worlds_correct"] == 0,
        "G-K8-1-S1_top1_exact_16_32_first": top1_res["r1_parse_ambiguity"]["first_choice_correct"] == 16,
    }
    all_passed = all(gates.values())

    scientific = {
        "seed": int(seed),
        "k6_counter_artifact": {
            "prep_seed": K7E.K6_PREP_SEED,
            "params_sha256": k6_meta["params_sha256"],
            "direct_probes_passed": k6_meta["direct_probes_passed"],
            "direct_probes_total": k6_meta["direct_probes_total"],
            "counter_bytes": int(k6_params.nbytes),
            "max_delta_k6_counter": max_delta_k6,
        },
        "calibration": {
            "n_transitions": len(cal_transitions),
            "table_entries": len(p_exec),
        },
        "stage0_oracle": {
            "metrics": stage0_res,
            "act_row_perm_invariant": act_row_perm_invariant,
        },
        "stage1_baselines": {
            "two_entry_table_tree": {
                "t1_training": t1_stats,
                "metrics": two_entry_res,
            },
            "k7_fixed_frame": {"metrics": k7_fixed_res},
            "bag_of_leaf_frames": {"metrics": bag_res},
            "top1_parse_blind": {"metrics": top1_res},
        },
        "gates": gates,
        "all_passed": all_passed,
    }
    runtime = {
        "seed": int(seed),
        "timings_s": timings,
    }
    return scientific, runtime, all_passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=W.GATE_SEED)
    args = parser.parse_args()

    scientific, runtime, all_passed = run_stage0_and_stage1(args.seed)
    sci_path = ROOT / f"runs/phase_k8/r1-baseline-{args.seed}.json"
    rt_path = ROOT / f"runs/phase_k8/r1-baseline-{args.seed}-runtime.json"
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    sci_path.write_text(json.dumps(scientific, indent=2, sort_keys=True) + "\n")
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    print(f"=== Phase K.8 R1 Stage 0 & Stage 1 (seed {args.seed}) ===")
    for k, v in scientific["gates"].items():
        print(f"  {k:36s}: {'PASS' if v else 'FAIL'}")
    t2 = scientific["stage1_baselines"]["two_entry_table_tree"]
    print(
        f"  two_entry_table_tree (T1: {t2['t1_training']['total_attempts']} att, "
        f"{t2['t1_training']['total_retries']} retries, {t2['t1_training']['total_steps']} steps):"
    )
    m = t2["metrics"]
    print(
        f"    grounding={m['r1_grounding']['solved']}/24 | "
        f"num3={m['r1_numeral_transfer']['solved']}/9 | "
        f"extrap={m['r1_length_and_shape_extrap']['solved']}/48 | "
        f"nested={m['r1_nested_precedence_pairs']['both_correct']}/16 | "
        f"ambig={m['r1_parse_ambiguity']['both_worlds_correct']}/16 "
        f"(first={m['r1_parse_ambiguity']['first_choice_correct']}/32)"
    )
    print(f"Wrote {sci_path.relative_to(ROOT)} and {rt_path.relative_to(ROOT)}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
