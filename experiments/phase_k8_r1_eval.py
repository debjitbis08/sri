"""Phase K.8 Milestone 1 — Stage 2 `G-K8-1` Gate & Isolated Curriculum Ablation.

Evaluates strictly language-independent `src/phase_k8_core/` (`K801` raw binary)
on gate seed `843` (or development seeds after `843` passes) across:
  - Structural gates: static audit (`0` violations), `K801` round-trip (`0.0` diff, `< 32 KiB`),
    frozen K.6 drift (`max |Δθ_cnt| = 0.0`), bijective lemma-ID renaming invariance (`0` diffs),
    and `obs_acts` row-permutation invariance (`0` diffs);
  - Behavioral gates (`G-K8-1`) on `feedback_ordered` with authoritative integer thresholds;
  - Isolated feedback-curriculum ablation (`feedback_ordered` vs. `feedback_shuffled` vs.
    `feedback_reversed`) using identical episode multiset, layouts, initial parameters,
    retry ceiling (`R_MAX = 12`), and unified proposal/update rules, evaluated (frozen,
    `0` updates / `0` retries) at frozen matched-cost checkpoints `C ∈ {16, 32, 48, 64, 96, 128, 192, 256, FINAL}`.

Writes deterministic scientific receipt `runs/phase_k8/r1-gate-<seed>.json` and separate
runtime receipt `runs/phase_k8/r1-gate-<seed>-runtime.json`. Exits non-zero on any gate failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k8_r1_worlds as W
from src.phase_k8_core.interface import make_core, run_clauses_on_world
from src.phase_k8_core.model import K8LanguageCore

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "src" / "phase_k8_core"
R_MAX = 12
MATCHED_ATTEMPT_CHECKPOINTS: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256)


def eval_core_frozen(
    k8_run: W.K8Run,
    datasets: dict[str, list[W.R1EpisodeSpec]],
    core: K8LanguageCore,
    *,
    override_act_row_perm: tuple[int, ...] | None = None,
    lemma_lut: dict[int, int] | None = None,
    return_traces: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[tuple[int, int, tuple[int, ...]]]]:
    """Evaluate `core` with strictly frozen parameters (`0` updates, `0` retries) on all 5 strata.

    When `return_traces=True`, also returns per-fixture `(episode_key, chosen_alt, emitted_action_ids)`
    for all 145 held-out fixtures to verify exact action-level invariance.
    """
    traces: list[tuple[int, int, tuple[int, ...]]] = []

    def _remap_slate(nps):
        if lemma_lut is None:
            return nps.mentions, nps.frames, nps.discourse_edges
        m = nps.mentions.copy()
        f = nps.frames.copy()
        e = nps.discourse_edges.copy()
        for k in range(m.shape[0]):
            for r in m[k]:
                if int(r[3]) in lemma_lut:
                    r[3] = lemma_lut[int(r[3])]
            for r in f[k]:
                if int(r[1]) in lemma_lut:
                    r[1] = lemma_lut[int(r[1])]
            for r in e[k]:
                if int(r[3]) in lemma_lut:
                    r[3] = lemma_lut[int(r[3])]
        return m, f, e

    def _run_ep(spec: W.R1EpisodeSpec) -> tuple[int, int, int]:
        w = W.WorldR1(k8_run, spec, override_act_row_perm=override_act_row_perm)
        obs0 = w.obs()
        nps = obs0.parse_slate
        assert nps is not None
        m, f, e = _remap_slate(nps)
        local0 = int(obs0.disc[1, 2])
        chosen_alt, clauses = core.choose_alt_and_decode(m, f, e, nps.root_node_id, nps.alt_valid, local0)
        if return_traces:
            solved, _, acts = run_clauses_on_world(w, core.k6_counter_params, clauses, return_actions=True)
            traces.append((int(spec.episode_key), int(chosen_alt), acts))
        else:
            solved, _ = run_clauses_on_world(w, core.k6_counter_params, clauses)
        return chosen_alt, solved, w.wall_bumps

    out: dict[str, Any] = {}

    # 1. r1_grounding (/24)
    g_ok = sum(_run_ep(sp)[1] for sp in datasets["r1_grounding"])
    out["r1_grounding"] = {"solved": g_ok, "total": len(datasets["r1_grounding"])}

    # 2. r1_numeral_transfer (/9)
    nt_ok = sum(_run_ep(sp)[1] for sp in datasets["r1_numeral_transfer"])
    out["r1_numeral_transfer"] = {"solved": nt_ok, "total": len(datasets["r1_numeral_transfer"])}

    # 3. r1_length_and_shape_extrap (/48 + stratified)
    by_shape: dict[str, list[int]] = {
        "k3": [0, 0],
        "k4_balanced": [0, 0],
        "k4_left_skewed": [0, 0],
        "k4_right_skewed": [0, 0],
    }
    ext_ok = 0
    for sp in datasets["r1_length_and_shape_extrap"]:
        _, sv, _ = _run_ep(sp)
        ext_ok += sv
        by_shape[sp.shape_tag][0] += sv
        by_shape[sp.shape_tag][1] += 1
    out["r1_length_and_shape_extrap"] = {
        "solved": ext_ok,
        "total": len(datasets["r1_length_and_shape_extrap"]),
        "by_shape": {k: {"solved": v[0], "total": v[1]} for k, v in by_shape.items()},
    }

    # 4. r1_nested_precedence_pairs (/16 pairs, /32 eps)
    nested_by_pair: dict[int, list[int]] = {}
    nested_ep = 0
    for sp in datasets["r1_nested_precedence_pairs"]:
        _, sv, _ = _run_ep(sp)
        nested_ep += sv
        nested_by_pair.setdefault(sp.pair_id, []).append(sv)
    nested_both = sum(1 for vs in nested_by_pair.values() if len(vs) == 2 and all(v == 1 for v in vs))
    out["r1_nested_precedence_pairs"] = {
        "both_correct": nested_both,
        "total_pairs": len(nested_by_pair),
        "episode_solved": nested_ep,
        "total_episodes": len(datasets["r1_nested_precedence_pairs"]),
    }

    # 5. r1_parse_ambiguity (/16 pairs, /32 eps)
    ambig_by_pair: dict[int, list[tuple[int, int]]] = {}
    fc_ok = 0
    ex_ok = 0
    bumps = 0
    for sp in datasets["r1_parse_ambiguity"]:
        ch, sv, bm = _run_ep(sp)
        fc = int(ch == sp.gold_alt)
        fc_ok += fc
        ex_ok += sv
        bumps += bm
        ambig_by_pair.setdefault(sp.pair_id, []).append((fc, sv))
    ambig_both = sum(
        1 for vs in ambig_by_pair.values() if len(vs) == 2 and all(fc == 1 and sv == 1 for fc, sv in vs)
    )
    out["r1_parse_ambiguity"] = {
        "both_worlds_correct": ambig_both,
        "total_pairs": len(ambig_by_pair),
        "first_choice_correct": fc_ok,
        "eventual_execution_correct": ex_ok,
        "total_episodes": len(datasets["r1_parse_ambiguity"]),
        "wall_bumps": bumps,
        "mean_sensing_cost": 0.0,
    }
    if return_traces:
        return out, traces
    return out


def run_curriculum_arm(
    arm_name: str,
    k8_run: W.K8Run,
    datasets: dict[str, list[W.R1EpisodeSpec]],
    cal_transitions: list[W.CalibrationTransition],
    k6_params: np.ndarray,
    episode_order: list[W.R1EpisodeSpec],
    seed: int,
) -> tuple[K8LanguageCore, dict[str, Any]]:
    """Train a fresh `K8LanguageCore` on `episode_order` with identical proposal/update/retry rules,
    evaluating frozen held-out performance at every frozen matched-cost checkpoint."""
    core = make_core(k6_params, seed=seed)
    obs_init = W.WorldR1(k8_run, episode_order[0]).obs()
    core.register_actions_from_obs(obs_init.acts)
    for tr in cal_transitions:
        core.observe_calibration_step(
            tr.local_code_pre, tr.opaque_action_id, tr.no_exec_code, tr.exec_code_post, tr.local_code_post
        )

    total_attempts = 0
    total_retries = 0
    total_steps = 0
    solved_eps = 0
    checkpoints: dict[str, Any] = {}
    next_cp_idx = 0

    for spec in episode_order:
        nps = spec.parse_slate
        tried = np.zeros((1 + R_MAX, 4), dtype=np.int64)
        n_tried = 0
        ep_solved = 0

        for attempt in range(1 + R_MAX):
            w = W.WorldR1(k8_run, spec)
            clauses, meta = core.propose_attempt(
                nps.mentions[0], nps.frames[0], nps.discourse_edges[0], int(nps.root_node_id[0]), tried, n_tried
            )
            solved, steps = run_clauses_on_world(w, core.k6_counter_params, clauses)
            total_attempts += 1
            if attempt > 0:
                total_retries += 1
            total_steps += steps

            # Record attempted clause sequence in episode tried buffer
            seq_flat = np.zeros(4, dtype=np.int64)
            for ci in range(min(2, clauses.shape[0])):
                seq_flat[2 * ci] = int(clauses[ci, 0])
                seq_flat[2 * ci + 1] = int(clauses[ci, 1])
            tried[n_tried] = seq_flat
            n_tried += 1

            core.observe_outcome(meta, solved)

            # Frozen matched-cost checkpoint evaluation (`0` updates, `0` retries)
            while next_cp_idx < len(MATCHED_ATTEMPT_CHECKPOINTS) and total_attempts >= MATCHED_ATTEMPT_CHECKPOINTS[next_cp_idx]:
                cp = MATCHED_ATTEMPT_CHECKPOINTS[next_cp_idx]
                checkpoints[str(cp)] = {
                    "cumulative_attempts": total_attempts,
                    "cumulative_retries": total_retries,
                    "cumulative_steps": total_steps,
                    "solved_train_episodes": solved_eps + int(solved == 1),
                    "n_updates": int(core.flags[3]),
                    "metrics": eval_core_frozen(k8_run, datasets, core),
                }
                next_cp_idx += 1

            if solved == 1:
                ep_solved = 1
                break

        solved_eps += ep_solved

    final_metrics = eval_core_frozen(k8_run, datasets, core)
    # Fill any remaining higher checkpoints with final state (finished in fewer attempts!)
    while next_cp_idx < len(MATCHED_ATTEMPT_CHECKPOINTS):
        cp = MATCHED_ATTEMPT_CHECKPOINTS[next_cp_idx]
        checkpoints[str(cp)] = {
            "cumulative_attempts": total_attempts,
            "cumulative_retries": total_retries,
            "cumulative_steps": total_steps,
            "solved_train_episodes": solved_eps,
            "n_updates": int(core.flags[3]),
            "finished_early": True,
            "metrics": final_metrics,
        }
        next_cp_idx += 1

    report = {
        "arm": arm_name,
        "training": {
            "t1_episodes": len(episode_order),
            "t1_episodes_solved": solved_eps,
            "total_attempts": total_attempts,
            "total_retries": total_retries,
            "total_steps": total_steps,
            "n_updates": int(core.flags[3]),
        },
        "checkpoints": checkpoints,
        "final_metrics": final_metrics,
    }
    return core, report


def run_stage2_gate(seed: int, *, export_k801_path: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], bool]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # 1. Static language-independence audit
    audit = verify_language_independence(CORE_DIR)

    # 2. Frozen K.6 counter (seed 821)
    t0 = time.perf_counter()
    k6_params, k6_meta = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)
    k6_before = k6_params.copy()
    timings["k6_counter_prep_s"] = round(time.perf_counter() - t0, 6)

    # 3. World R1 & deterministic kinematic calibration
    t0 = time.perf_counter()
    k8_run = W.K8Run(seed)
    datasets = W.build_r1_datasets(k8_run)
    cal = W.build_calibration_transitions(k8_run)
    timings["world_and_calibration_s"] = round(time.perf_counter() - t0, 6)

    # Build the 3 curricula over the EXACT SAME 48-episode T1 multiset
    t1_ordered = list(datasets["t1_k1"]) + list(datasets["t1_k2"])
    shuf_rng = W.rng(seed, 505)
    t1_shuffled = [t1_ordered[int(i)] for i in shuf_rng.permutation(len(t1_ordered))]
    t1_reversed = list(datasets["t1_k2"]) + list(datasets["t1_k1"])

    t0 = time.perf_counter()
    core_ord, rep_ord = run_curriculum_arm("feedback_ordered", k8_run, datasets, cal, k6_params, t1_ordered, seed)
    timings["curriculum_ordered_s"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()
    core_shuf, rep_shuf = run_curriculum_arm("feedback_shuffled", k8_run, datasets, cal, k6_params, t1_shuffled, seed)
    timings["curriculum_shuffled_s"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()
    core_rev, rep_rev = run_curriculum_arm("feedback_reversed", k8_run, datasets, cal, k6_params, t1_reversed, seed)
    timings["curriculum_reversed_s"] = round(time.perf_counter() - t0, 6)

    # 4. Structural checks on core_ord: K801 round-trip, K.6 zero drift, obs_acts perm, bijective renaming
    #    Every behavioral check compares per-fixture `(episode_key, chosen_alt, emitted_action_ids)` across all 145 fixtures!
    t0 = time.perf_counter()
    _, orig_traces = eval_core_frozen(k8_run, datasets, core_ord, return_traces=True)
    n_eval_fixtures = len(orig_traces)

    blob1 = core_ord.export_k8()
    if export_k801_path is not None:
        export_k801_path.parent.mkdir(parents=True, exist_ok=True)
        export_k801_path.write_bytes(blob1)
    core_reload = K8LanguageCore(seed=0)
    core_reload.restore_k8(blob1)
    blob2 = core_reload.export_k8()
    k801_roundtrip_exact = blob1 == blob2 and len(blob1) < 32 * 1024
    _, reload_traces = eval_core_frozen(k8_run, datasets, core_reload, return_traces=True)
    reload_trace_mismatches = sum(int(a != b) for a, b in zip(orig_traces, reload_traces))
    reload_behavior_exact = reload_trace_mismatches == 0 and len(reload_traces) == n_eval_fixtures

    max_delta_k6 = float(
        max(
            np.max(np.abs(core_ord.k6_counter_params - k6_before)),
            np.max(np.abs(core_shuf.k6_counter_params - k6_before)),
            np.max(np.abs(core_rev.k6_counter_params - k6_before)),
            np.max(np.abs(core_reload.k6_counter_params - k6_before)),
        )
    )

    # obs_acts row-permutation invariance (exact per-fixture chosen_alt + emitted action IDs)
    rev_perm = tuple(reversed(k8_run.schema.act_row_perm))
    _, perm_act_traces = eval_core_frozen(
        k8_run, datasets, core_reload, override_act_row_perm=rev_perm, return_traces=True
    )
    act_row_perm_trace_mismatches = sum(int(a != b) for a, b in zip(orig_traces, perm_act_traces))
    act_row_perm_invariant = act_row_perm_trace_mismatches == 0 and len(perm_act_traces) == n_eval_fixtures

    # Bijective lemma-ID renaming invariance (exact per-fixture chosen_alt + emitted action IDs)
    old_ids = k8_run.lexicon.copy()
    new_ids = 700 + np.arange(old_ids.size, dtype=np.int64)
    core_renamed = K8LanguageCore(seed=0)
    core_renamed.restore_k8(blob1)
    core_renamed.permute_vocab_ids(old_ids, new_ids)
    lut = {int(o): int(n) for o, n in zip(old_ids, new_ids)}
    _, renamed_traces = eval_core_frozen(k8_run, datasets, core_renamed, lemma_lut=lut, return_traces=True)
    bijective_renaming_trace_mismatches = sum(int(a != b) for a, b in zip(orig_traces, renamed_traces))
    bijective_renaming_invariant = bijective_renaming_trace_mismatches == 0 and len(renamed_traces) == n_eval_fixtures
    timings["structural_checks_s"] = round(time.perf_counter() - t0, 6)
    timings["total_s"] = round(time.perf_counter() - t_all, 6)

    # Authoritative integer gate thresholds on feedback_ordered (contract §5.3)
    fm = rep_ord["final_metrics"]
    bs = fm["r1_length_and_shape_extrap"]["by_shape"]
    gates = {
        "G-K8-1_static_audit": bool(audit["passed"]),
        "G-K8-1_k801_roundtrip": k801_roundtrip_exact and reload_behavior_exact,
        "G-K8-1_k6_zero_drift": max_delta_k6 == 0.0,
        "G-K8-1_bijective_renaming": bijective_renaming_invariant,
        "G-K8-1_act_row_perm": act_row_perm_invariant,
        "G-K8-1_grounding_23_24": fm["r1_grounding"]["solved"] >= 23,
        "G-K8-1_numeral_transfer_8_9": fm["r1_numeral_transfer"]["solved"] >= 8,
        "G-K8-1_extrap_44_48": fm["r1_length_and_shape_extrap"]["solved"] >= 44,
        "G-K8-1_extrap_k3_14_16": bs["k3"]["solved"] >= 14,
        "G-K8-1_extrap_k4_bal_11_12": bs["k4_balanced"]["solved"] >= 11,
        "G-K8-1_extrap_k4_left_9_10": bs["k4_left_skewed"]["solved"] >= 9,
        "G-K8-1_extrap_k4_right_9_10": bs["k4_right_skewed"]["solved"] >= 9,
        "G-K8-1_nested_15_16": fm["r1_nested_precedence_pairs"]["both_correct"] >= 15,
        "G-K8-1_ambig_both_15_16": fm["r1_parse_ambiguity"]["both_worlds_correct"] >= 15,
        "G-K8-1_ambig_first_30_32": fm["r1_parse_ambiguity"]["first_choice_correct"] >= 30,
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
        "structural": {
            "static_audit_passed": bool(audit["passed"]),
            "static_audit_violations": len(audit.get("violations", [])),
            "k801_checkpoint_bytes": len(blob1),
            "k801_roundtrip_exact": k801_roundtrip_exact,
            "n_eval_fixtures_compared": n_eval_fixtures,
            "k801_reload_trace_mismatches": reload_trace_mismatches,
            "k801_reload_behavior_exact": reload_behavior_exact,
            "act_row_perm_trace_mismatches": act_row_perm_trace_mismatches,
            "act_row_perm_invariant": act_row_perm_invariant,
            "bijective_renaming_trace_mismatches": bijective_renaming_trace_mismatches,
            "bijective_renaming_invariant": bijective_renaming_invariant,
        },
        "matched_attempt_checkpoints": list(MATCHED_ATTEMPT_CHECKPOINTS),
        "curricula": {
            "feedback_ordered": rep_ord,
            "feedback_shuffled": rep_shuf,
            "feedback_reversed": rep_rev,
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
    parser.add_argument("--export-k801", type=Path, default=None)
    args = parser.parse_args()

    scientific, runtime, all_passed = run_stage2_gate(args.seed, export_k801_path=args.export_k801)
    sci_path = ROOT / f"runs/phase_k8/r1-gate-{args.seed}.json"
    rt_path = ROOT / f"runs/phase_k8/r1-gate-{args.seed}-runtime.json"
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    sci_path.write_text(json.dumps(scientific, indent=2, sort_keys=True) + "\n")
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    print(f"=== Phase K.8 R1 Stage 2 G-K8-1 (seed {args.seed}) ===")
    for k, v in scientific["gates"].items():
        print(f"  {k:32s}: {'PASS' if v else 'FAIL'}")
    print(f"  K801 checkpoint bytes: {scientific['structural']['k801_checkpoint_bytes']} B")
    for arm in ("feedback_ordered", "feedback_shuffled", "feedback_reversed"):
        r = scientific["curricula"][arm]
        tr = r["training"]
        m = r["final_metrics"]
        print(
            f"  {arm:18s} | T1={tr['t1_episodes_solved']}/48 ({tr['total_attempts']} att, "
            f"{tr['total_retries']} ret, {tr['total_steps']} steps) | "
            f"grd={m['r1_grounding']['solved']}/24 num3={m['r1_numeral_transfer']['solved']}/9 "
            f"ext={m['r1_length_and_shape_extrap']['solved']}/48 "
            f"nst={m['r1_nested_precedence_pairs']['both_correct']}/16 "
            f"amb={m['r1_parse_ambiguity']['both_worlds_correct']}/16"
        )
    print(f"Wrote {sci_path.relative_to(ROOT)} and {rt_path.relative_to(ROOT)}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
