"""Read-only causal diagnostic on Phase K.8 R2 gate seed 843 (preserves all pass-2 artifacts).

Collects in one ledgered pass:
  1. Exact core-vs-oracle decoded clause and action-trace comparison across all 136 fixtures,
     plus full failure records on every missed fixture (steps, objects remaining, visual scores,
     expected vs. observed clause events, first divergence).
  2. Privileged shape-corrected counterfactual replay on every failed oracle fixture
     (explicitly labeled diagnostic-only, outside gate results).
  3. Three implementation audits:
     (a) Perimeter-grant audit (`at_recip_codes[0]` and semantically ordered `base_act_ids`),
     (b) Full-trace K.6 rollout over ALL predicted step events vs. deposit-only advance on all 24 counting traces,
     (c) Exact per-trial nonce teaching attempts and terminal feedback bits behind 11/12.

Always run via `experiments/k8_cost_ledger.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import phase_k5_agent as K5A
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k8_r1_worlds as R1W
from experiments import phase_k8_r2_eval as R2E
from experiments import phase_k8_r2_worlds as R2W
from src.phase_k5_core.agent import ACTIVE
from src.phase_k6_core.counter import EVENTS, advance, rollout, stop
from src.phase_k8_core.event_encoder import HYP_RELEASED_AND_RECIP, RawTraceEventEncoder
from src.phase_k8_core.r2_core import K8R2Core

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "runs/phase_k8/r2-diag-843.json"


def _privileged_shape_replay(
    run: R2W.K8R2Run,
    spec: R2W.R2EpisodeSpec,
    clauses: np.ndarray,
    k5_model: Any,
    k6_params: np.ndarray,
    event_enc: RawTraceEventEncoder,
) -> dict[str, Any]:
    """Diagnostic-only counterfactual: identical to `execute_r2_clauses` except `shape_matches_vis`
    uses scorer-known shape membership. Actions, weights (`Model.interval`), budgets, and scorer unchanged."""
    w = R2W.WorldR2(run, spec)
    a_mrec, a_mflr, a_drop, _, a_commit, a_done = run.schema.base_act_ids
    lo, hi = [float(x) for x in k5_model.interval()]
    eid_to_role = {int(eid): int(obj.role) for eid, obj in zip(spec.entity_ids, spec.objects)}

    obs = w.obs()
    pred_events: list[int] = []

    def do_step(aid: int) -> R2W.R2Obs:
        nonlocal obs
        pre = obs
        obs = w.step(aid)
        if aid != a_done:
            pe = event_enc.step_event(pre.carried_load, obs.carried_load, pre.disc, obs.disc, aid)
            pred_events.append(int(pe))
        return obs

    known_fixed: set[int] = set()
    known_weight: dict[int, int] = {}
    known_consumed: set[int] = set()

    def adj_neighbors(cur_obs: R2W.R2Obs, eid: int) -> set[int]:
        if cur_obs.edges.shape[0] == 0:
            return set()
        return {int(x) for x in cur_obs.edges[cur_obs.edges[:, 0] == int(eid), 1]}

    def priv_shape_ok(eid: int, want_shape: int) -> bool:
        return R2W.role_matches_shape(eid_to_role[eid], want_shape)

    def ensure_floor() -> None:
        if int(obs.disc[1, 2]) != int(run.schema.at_recip_codes[0]):
            do_step(a_mflr)

    def weigh_if_needed(eid: int) -> tuple[bool, int]:
        if eid in known_fixed or eid in known_consumed:
            return False, -1
        pick_aid = R2E._act_id_for_entity(obs.acts, eid)
        if pick_aid < 0:
            return False, -1
        do_step(pick_aid)
        if not np.isfinite(obs.carried_load):
            known_fixed.add(eid)
            return False, -1
        wt = 0 if (lo <= obs.carried_load <= hi) else 1
        known_weight[eid] = wt
        return True, wt

    def find_and_hold(want_shape: int, want_weight: int, lm_shape: int, lm_weight: int) -> int:
        all_eids = [int(x) for x in obs.ids[2:] if int(x) not in known_consumed and int(x) not in known_fixed]
        valid_landmarks: set[int] | None = None
        if lm_shape >= 0:
            valid_landmarks = set()
            for le in [e for e in all_eids if priv_shape_ok(e, lm_shape)]:
                if lm_shape == 1:
                    valid_landmarks.add(le)
                    continue
                if le in known_weight:
                    if known_weight[le] == lm_weight:
                        valid_landmarks.add(le)
                    continue
                ok, wt = weigh_if_needed(le)
                if ok:
                    ensure_floor()
                    do_step(a_drop)
                    if wt == lm_weight:
                        valid_landmarks.add(le)

        cands = [e for e in all_eids if priv_shape_ok(e, want_shape)]
        if valid_landmarks is not None:
            cands = [e for e in cands if len(adj_neighbors(obs, e) & valid_landmarks) > 0]
            cands = [e for e in cands if e not in valid_landmarks or (want_shape == lm_shape and want_weight == lm_weight)]

        for eid in cands:
            if eid in known_weight and known_weight[eid] != want_weight:
                continue
            ok, wt = weigh_if_needed(eid)
            if not ok:
                continue
            if wt == want_weight:
                return eid
            ensure_floor()
            do_step(a_drop)
        return -1

    n_clauses = int(clauses.shape[0])
    for c_idx in range(n_clauses):
        if w.done:
            break
        vb, sh, wt, cnt, pol, lm_s, lm_w = [int(x) for x in clauses[c_idx]]
        eff_wt = wt if pol == 1 else (1 - wt)
        if vb == R2W.VERB_PICK:
            eid = find_and_hold(sh, eff_wt, lm_s, lm_w)
            if eid >= 0 and n_clauses > 1:
                do_step(a_commit)
                ensure_floor()
                do_step(a_drop)
        elif vb == R2W.VERB_PUT:
            k6_val = 0.0
            while not w.done and not stop(k6_params, k6_val, float(cnt)):
                eid = find_and_hold(sh, eff_wt, lm_s, lm_w)
                if eid < 0:
                    break
                do_step(a_mrec)
                do_step(a_drop)
                known_consumed.add(eid)
                k6_val = float(advance(k6_params, k6_val, EVENTS[pred_events[-1]]))
                ensure_floor()

    if not w.done:
        do_step(a_done)

    return {
        "solved": int(w.solved),
        "steps": int(w.steps),
        "expensive_errors": int(w.expensive_errors),
        "wrong_shape_probes": int(w.wrong_shape_probes),
        "clause_events": [list(ev) for ev in w.clause_events],
        "objects_present_at_end": [bool(p) for p in w.present],
    }


def main() -> None:
    seed = R1W.GATE_SEED
    k5_ag = K5A.core(R2W.K5_CAL_SEED)
    k5_ag.restore(R2E.K5_ARTIFACT.read_bytes(), ACTIVE)
    k6_params, _ = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)

    r2_run = R2W.K8R2Run(seed)
    datasets = R2W.build_r2_datasets(r2_run, reader=None)

    # Fit E1-E4 event encoder and train Stage 2 core identically to r2-readiness-gate-843-pass3
    e_traces = datasets["e1_e4_cal"]
    loads = [np.array([o.carried_load for o in tr.obs_seq], dtype=np.float64) for tr in e_traces]
    discs = [np.stack([o.disc for o in tr.obs_seq], axis=0) for tr in e_traces]
    acts = [np.array(tr.act_seq, dtype=np.int64) for tr in e_traces]
    drop_act_id = r2_run.schema.base_act_ids[2]
    away_code = int(e_traces[0].obs_seq[0].disc[1, 2])

    oracle_enc = RawTraceEventEncoder()
    oracle_enc.selected_hyp[0] = HYP_RELEASED_AND_RECIP
    oracle_enc.meta_ids[:] = [drop_act_id, away_code]

    core = K8R2Core(seed=seed)
    core.load_from_r1_k801(R2E.R1_ARTIFACT_843.read_bytes())
    core.fit_event_encoder(loads, discs, acts, [t.target_count for t in e_traces], [t.solved for t in e_traces], drop_act_id, away_code)
    R2E.train_r2_core_on_t2(r2_run, core, datasets["t2_train"], k5_ag.model)
    pre_teach_blob = core.export_k8()

    # 1 & 2. Per-fixture core-vs-oracle comparison + missed-fixture breakdown + privileged shape replay
    strata = (
        "r2_object_grounding",
        "r2_deposit_counting",
        "r2_negation_pairs",
        "r2_spatial_room_pairs",
        "r2_spatial_language_pairs",
        "r2_chained_commands",
    )
    total_fixtures = 0
    clause_mismatches = 0
    action_trace_mismatches = 0
    missed_records: list[dict[str, Any]] = []
    full_rollout_diffs: list[dict[str, Any]] = []

    for s_name in strata:
        for sp in datasets[s_name]:
            total_fixtures += 1
            gold_cl = R2E._gold_clauses_array(sp.tree)
            nps = sp.parse_slate
            core_cl = core.decode_clauses(nps.mentions[0], nps.frames[0], nps.discourse_edges[0], int(nps.root_node_id[0]))
            cl_match = bool(np.array_equal(gold_cl, core_cl))
            if not cl_match:
                clause_mismatches += 1

            w_or = R2W.WorldR2(r2_run, sp)
            r_or = R2E.execute_r2_clauses(w_or, gold_cl, k5_ag.model, k6_params, oracle_enc, r2_run.schema.base_act_ids)
            w_co = R2W.WorldR2(r2_run, sp)
            r_co = R2E.execute_r2_clauses(w_co, core_cl, k5_ag.model, core.k6_counter_params, core.event_enc, r2_run.schema.base_act_ids)
            act_match = r_or["emitted_actions"] == r_co["emitted_actions"]
            if not act_match:
                action_trace_mismatches += 1

            # Audit 2: Full-trace K.6 rollout over ALL predicted step events vs. deposit-only advance
            if s_name == "r2_deposit_counting":
                ev_seq = EVENTS[np.array(r_co["pred_events"], dtype=np.int64)] if r_co["pred_events"] else np.zeros((0, 3))
                full_val = float(rollout(core.k6_counter_params, ev_seq))
                full_count = int(np.rint(core.k6_counter_params[4] * full_val))
                if full_count != r_co["k6_decoded_count"] or full_count != r_co["physical_deposits"]:
                    full_rollout_diffs.append({
                        "episode_key": sp.episode_key,
                        "n_steps": len(r_co["pred_events"]),
                        "physical_deposits": r_co["physical_deposits"],
                        "deposit_only_k6_count": r_co["k6_decoded_count"],
                        "full_trace_k6_val": round(full_val, 6),
                        "full_trace_k6_count": full_count,
                    })

            if r_or["solved"] == 0 or r_co["solved"] == 0 or r_or["expensive_errors"] > 0:
                init_obs = R2W.WorldR2(r2_run, sp).obs()
                vis_scores = k5_ag.model.visual(init_obs.feat[2:], enabled=True)
                sv = sorted(float(x) for x in vis_scores)
                gaps = [sv[i + 1] - sv[i] for i in range(len(sv) - 1)]
                best_i = int(np.argmax(gaps))
                room_mid = 0.5 * (sv[best_i] + sv[best_i + 1])

                priv = _privileged_shape_replay(r2_run, sp, gold_cl, k5_ag.model, k6_params, oracle_enc)
                missed_records.append({
                    "stratum": s_name,
                    "episode_key": sp.episode_key,
                    "gold_clauses": gold_cl.tolist(),
                    "core_clauses_match_oracle": cl_match,
                    "core_actions_match_oracle": act_match,
                    "oracle_solved": r_or["solved"],
                    "core_solved": r_co["solved"],
                    "steps_used": w_or.steps,
                    "max_steps": w_or.max_steps,
                    "expensive_errors": w_or.expensive_errors,
                    "wrong_shape_probes": w_or.wrong_shape_probes,
                    "expected_clause_count": len(w_or.clauses),
                    "observed_clause_events": [list(ev) for ev in w_or.clause_events],
                    "objects_roles_and_vis": [
                        {
                            "idx": i,
                            "eid": int(sp.entity_ids[i]),
                            "role": int(sp.objects[i].role),
                            "vis": round(float(vis_scores[i]), 4),
                            "above_mid": bool(float(vis_scores[i]) >= room_mid),
                            "mass": round(float(sp.objects[i].mass), 4),
                            "present_at_end": bool(w_or.present[i]),
                        }
                        for i in range(len(sp.objects))
                    ],
                    "room_mid": round(room_mid, 4),
                    "privileged_shape_replay": priv,
                })

    # Audit 3: Detailed per-trial nonce teaching cost
    nonce_details: list[dict[str, Any]] = []
    for tr in datasets["r2_nonce_trials"]:
        c_n = K8R2Core(seed=seed)
        c_n.restore_k8(pre_teach_blob)
        n_existing = int(c_n.flags[0])
        teach_log: list[dict[str, Any]] = []
        for sp in tr["teach"]:
            nps = sp.parse_slate
            tried = np.zeros((1 + R2E.R_MAX, 3), dtype=np.int64)
            n_tried = 0
            bits: list[int] = []
            for _ in range(1 + R2E.R_MAX):
                w = R2W.WorldR2(r2_run, sp)
                cl, meta = c_n.propose_single_clause(nps.mentions[0], nps.frames[0], int(nps.root_node_id[0]), tried, n_tried)
                res = R2E.execute_r2_clauses(w, cl, k5_ag.model, c_n.k6_counter_params, c_n.event_enc, r2_run.schema.base_act_ids)
                bits.append(int(res["solved"]))
                tried[n_tried] = [int(meta[3]), int(meta[4]), int(meta[5])]
                n_tried += 1
                c_n.observe_r2_outcome(meta, res["solved"], freeze_existing_below=n_existing)
                if res["solved"] == 1:
                    break
            teach_log.append({"attempts": len(bits), "solved_bits": bits})

        sp_t = tr["test"]
        nps_t = sp_t.parse_slate
        w_t = R2W.WorldR2(r2_run, sp_t)
        cl_t = c_n.decode_clauses(nps_t.mentions[0], nps_t.frames[0], nps_t.discourse_edges[0], int(nps_t.root_node_id[0]))
        res_t = R2E.execute_r2_clauses(w_t, cl_t, k5_ag.model, c_n.k6_counter_params, c_n.event_enc, r2_run.schema.base_act_ids)
        nonce_details.append({
            "trial_id": tr["trial_id"],
            "kind": tr["kind"],
            "nonce_id": tr["nonce_id"],
            "teach": teach_log,
            "total_teach_attempts": sum(x["attempts"] for x in teach_log),
            "test_solved": int(res_t["solved"]),
        })

    cleared_by_priv = sum(1 for r in missed_records if r["privileged_shape_replay"]["solved"] == 1)
    persisted_in_priv = sum(1 for r in missed_records if r["privileged_shape_replay"]["solved"] == 0)

    payload = {
        "seed": seed,
        "core_vs_oracle_comparison": {
            "total_fixtures": total_fixtures,
            "decoded_clause_mismatches": clause_mismatches,
            "emitted_action_trace_mismatches": action_trace_mismatches,
        },
        "missed_fixtures_summary": {
            "total_missed_or_error": len(missed_records),
            "cleared_by_privileged_shape_replay": cleared_by_priv,
            "persisted_in_privileged_shape_replay": persisted_in_priv,
        },
        "missed_fixtures": missed_records,
        "audit_1_perimeter_grants": {
            "leak_1_at_recip_code": "execute_r2_clauses reads world.run.schema.at_recip_codes[0] directly; should instead read reset obs_0.disc[1, 2] (guaranteed away_code at t=0).",
            "leak_2_base_act_ids": "execute_r2_clauses receives semantically ordered base_act_ids=(MOVE_RECIP, MOVE_FLOOR, DROP, TOUCH_RECIP, COMMIT, DONE); frozen perimeter only marks DONE via obs_acts[:,2]==1 and pickups via obs_acts[:,1]==entity_id, so the 5 non-DONE/non-pick actuators must be calibrated from opaque transitions or explicitly declared.",
        },
        "audit_2_full_trace_k6_rollout": {
            "counting_episodes_checked": len(datasets["r2_deposit_counting"]),
            "full_rollout_vs_deposit_only_discrepancies": len(full_rollout_diffs),
            "discrepancies": full_rollout_diffs,
        },
        "audit_3_nonce_teaching_cost": {
            "passed": sum(x["test_solved"] for x in nonce_details),
            "total": len(nonce_details),
            "total_attempts_across_12_trials": sum(x["total_teach_attempts"] for x in nonce_details),
            "mean_attempts_per_trial": round(sum(x["total_teach_attempts"] for x in nonce_details) / len(nonce_details), 3),
            "trials": nonce_details,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    print(f"=== R2 Read-Only Causal Diagnostic (seed {seed}) ===")
    print(f"  Core vs Oracle ({total_fixtures} fixtures): clause_mismatches={clause_mismatches}, action_mismatches={action_trace_mismatches}")
    print(f"  Missed/error fixtures: {len(missed_records)} | cleared_by_priv_shape={cleared_by_priv} | persisted_in_priv_shape={persisted_in_priv}")
    for r in missed_records:
        print(
            f"    {r['stratum']:26s} ep={r['episode_key']:3d} | steps={r['steps_used']:2d}/{r['max_steps']} "
            f"| exp_err={r['expensive_errors']} | ev={r['observed_clause_events']} (want {r['expected_clause_count']}) "
            f"| priv_solved={r['privileged_shape_replay']['solved']} priv_ev={r['privileged_shape_replay']['clause_events']}"
        )
    print(f"  Audit 2 (full-trace K.6 rollout diffs on 24 counting eps): {len(full_rollout_diffs)}")
    print(
        f"  Audit 3 (nonce 11/12): total_teach_attempts={payload['audit_3_nonce_teaching_cost']['total_attempts_across_12_trials']} "
        f"(mean {payload['audit_3_nonce_teaching_cost']['mean_attempts_per_trial']}/trial)"
    )
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
