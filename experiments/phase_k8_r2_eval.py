"""Phase K.8 Milestone 2 — R2 Readiness Gate on Seed 843 (Stage 0, Stage 1, Stage 2,
K.5-Masked Ablation, and Real `ReadingSense v1` Bridge).

Implements frozen contract `docs/phase-k8-r2-world-gate-contract.md`.
Always run via `experiments/k8_cost_ledger.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k5_agent as K5A
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k8_r1_worlds as R1W
from experiments import phase_k8_r2_worlds as R2W
from experiments import ud_reading_frozen as UDR
from src.phase_k5_core.agent import ACTIVE
from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, stop
from src.phase_k8_core.event_encoder import HYP_RELEASED_AND_RECIP, RawTraceEventEncoder
from src.phase_k8_core.r2_core import K8R2Core

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "src" / "phase_k8_core"
K5_ARTIFACT = ROOT / "runs/phase_k8/artifacts/k5_seed791_calibrated.bin"
R1_ARTIFACT_843 = ROOT / "runs/phase_k8/artifacts/r1_seed843_ordered.k801"
EXPECTED_K5_SHA = "5e30e3a6683415cb20bc79a7c99bfa496375a9c640857247e096a54c2ed485f1"
EXPECTED_R1_SHA_843 = "aa9c9ced497f88563c897838b1c75f0323b21897b9fed0aab05be90184608d9a"
R_MAX = 12


def _two_class_macro_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """2-class `{EVT_INC, EVT_NULL}` macro-F1 + explicit EVT_INC precision/recall."""
    f1s: list[float] = []
    inc_prec = 0.0
    inc_rec = 0.0
    for cls in (EVT_INC, EVT_NULL):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        if cls == EVT_INC:
            inc_prec, inc_rec = prec, rec
    return {
        "macro_f1_2class": round(float(np.mean(f1s)), 6),
        "evt_inc_precision": round(inc_prec, 6),
        "evt_inc_recall": round(inc_rec, 6),
    }


def _act_id_for_entity(acts: np.ndarray, eid: int) -> int:
    hits = np.flatnonzero(acts[:, 1] == int(eid))
    return int(acts[hits[0], 0]) if hits.size > 0 else -1


def execute_r2_clauses(
    world: R2W.WorldR2,
    clauses: np.ndarray,
    k5_model: Any,
    k6_params: np.ndarray,
    event_enc: RawTraceEventEncoder,
    base_act_ids: tuple[int, ...],
    *,
    k5_visual_enabled: bool = True,
    k5_thresh: float = 0.62,
) -> dict[str, Any]:
    """Zero-privilege R2 executor consuming ONLY frozen K.5 (`Model.visual`, `Model.interval`),
    `obs.edges`, `obs.disc`, `obs.carried_load`, `RawTraceEventEncoder`, and frozen K.6 counter.
    """
    a_mrec, a_mflr, a_drop, _, a_commit, a_done = base_act_ids
    lo, hi = [float(x) for x in k5_model.interval()]

    obs = world.obs()
    emitted_actions: list[int] = []
    pred_events: list[int] = []
    k6_final_count = 0

    def do_step(aid: int) -> R2W.R2Obs:
        nonlocal obs
        pre = obs
        obs = world.step(aid)
        emitted_actions.append(int(aid))
        if aid != a_done:
            pe = event_enc.step_event(pre.carried_load, obs.carried_load, pre.disc, obs.disc, aid)
            pred_events.append(int(pe))
        return obs

    # Per-episode discovered object properties (strictly from K.5 visual + reversible pickup/weigh probes)
    known_fixed: set[int] = set()
    known_weight: dict[int, int] = {}  # eid -> 0 (light/in-interval) or 1 (heavy/outlier)
    known_consumed: set[int] = set()

    def obj_visual_scores(cur_obs: R2W.R2Obs) -> dict[int, float]:
        obj_eids = [int(x) for x in cur_obs.ids[2:]]
        scores = k5_model.visual(cur_obs.feat[2:], enabled=k5_visual_enabled)
        return {eid: float(sc) for eid, sc in zip(obj_eids, scores)}

    # Room-relative largest-gap visual split at t=0 (domain-shift invariant; separates ball vs key clusters)
    init_vis = obj_visual_scores(obs)
    if k5_visual_enabled and len(init_vis) >= 2:
        sv = sorted(init_vis.values())
        gaps = [sv[i + 1] - sv[i] for i in range(len(sv) - 1)]
        best_i = int(np.argmax(gaps))
        room_mid = 0.5 * (sv[best_i] + sv[best_i + 1])
    else:
        room_mid = k5_thresh

    def adj_neighbors(cur_obs: R2W.R2Obs, eid: int) -> set[int]:
        if cur_obs.edges.shape[0] == 0:
            return set()
        hits = cur_obs.edges[cur_obs.edges[:, 0] == int(eid), 1]
        return {int(x) for x in hits}

    def shape_matches_vis(sc: float, want_shape: int) -> bool:
        if not k5_visual_enabled:
            return True  # All 0.0 ties when masked -> cannot filter pre-contact
        return (sc >= room_mid) if want_shape == 0 else (sc < room_mid)

    def ensure_floor() -> None:
        if int(obs.disc[1, 2]) != int(world.run.schema.at_recip_codes[0]):
            do_step(a_mflr)

    def weigh_if_needed(eid: int) -> tuple[bool, int]:
        """Reversibly pick up & weigh `eid` (returns `(picked_ok, weight)`). Leaves agent holding `eid` if ok."""
        if eid in known_fixed or eid in known_consumed:
            return False, -1
        pick_aid = _act_id_for_entity(obs.acts, eid)
        if pick_aid < 0:
            return False, -1
        do_step(pick_aid)
        if not np.isfinite(obs.carried_load):
            known_fixed.add(eid)
            return False, -1
        wt = 0 if (lo <= obs.carried_load <= hi) else 1
        known_weight[eid] = wt
        return True, wt

    def find_and_hold_matching(want_shape: int, want_weight: int, lm_shape: int, lm_weight: int) -> int:
        """Find an unconsumed object matching `(want_shape, want_weight, landmark)` using only K.5 + edges."""
        vis = obj_visual_scores(obs)
        all_eids = [int(x) for x in obs.ids[2:] if int(x) not in known_consumed and int(x) not in known_fixed]

        # If landmark is required, first identify verified landmark entities
        valid_landmarks: set[int] | None = None
        if lm_shape >= 0:
            valid_landmarks = set()
            lm_cands = [e for e in all_eids if shape_matches_vis(vis[e], lm_shape)]
            for le in lm_cands:
                if lm_shape == 1 and k5_visual_enabled:
                    # Ball is always light and visually separated pre-contact!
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

        # Filter candidate targets by K.5 visual score (pre-contact) and landmark adjacency
        cands = [e for e in all_eids if shape_matches_vis(vis[e], want_shape)]
        if valid_landmarks is not None:
            cands = [e for e in cands if len(adj_neighbors(obs, e) & valid_landmarks) > 0]
            # Exclude landmark itself if it's a heavy key and we want a light key
            cands = [e for e in cands if e not in valid_landmarks or (want_shape == lm_shape and want_weight == lm_weight)]

        for eid in cands:
            if eid in known_weight and known_weight[eid] != want_weight:
                continue
            ok, wt = weigh_if_needed(eid)
            if not ok:
                continue
            if wt == want_weight:
                return eid
            # Wrong weight -> reversible floor drop!
            ensure_floor()
            do_step(a_drop)
        return -1

    n_clauses = int(clauses.shape[0])
    for c_idx in range(n_clauses):
        if world.done:
            break
        vb, sh, wt, cnt, pol, lm_s, lm_w = [int(x) for x in clauses[c_idx]]
        eff_wt = wt if pol == 1 else (1 - wt)
        if vb == R2W.VERB_PICK:
            eid = find_and_hold_matching(sh, eff_wt, lm_s, lm_w)
            if eid >= 0:
                if n_clauses > 1:
                    do_step(a_commit)
                    ensure_floor()
                    do_step(a_drop)
        elif vb == R2W.VERB_PUT:
            k6_val = 0.0
            while not world.done and not stop(k6_params, k6_val, float(cnt)):
                eid = find_and_hold_matching(sh, eff_wt, lm_s, lm_w)
                if eid < 0:
                    break
                do_step(a_mrec)
                do_step(a_drop)
                known_consumed.add(eid)
                # Advance frozen K.6 counter using ONLY the raw-trace event encoder!
                evt = pred_events[-1]
                k6_val = float(advance(k6_params, k6_val, EVENTS[evt]))
                ensure_floor()
            k6_final_count = int(np.rint(k6_params[4] * k6_val))

    if not world.done:
        do_step(a_done)

    return {
        "solved": int(world.solved),
        "expensive_errors": int(world.expensive_errors),
        "wrong_shape_probes": int(world.wrong_shape_probes),
        "physical_deposits": int(world.physical_deposits),
        "k6_decoded_count": int(k6_final_count),
        "oracle_events": list(world.oracle_events),
        "pred_events": pred_events,
        "emitted_actions": tuple(emitted_actions),
    }


def _gold_clauses_array(tree: R2W.R2TreeNode) -> np.ndarray:
    cls = R2W.flatten_r2_tree(tree)
    return np.array(
        [[c.verb, c.shape, c.weight, c.count, c.polarity, c.landmark_shape, c.landmark_weight] for c in cls],
        dtype=np.int64,
    )


def eval_r2_strata(
    run: R2W.K8R2Run,
    datasets: dict[str, Any],
    decode_fn,
    k5_model: Any,
    k6_params: np.ndarray,
    event_enc: RawTraceEventEncoder,
    *,
    k5_visual_enabled: bool = True,
    override_act_row_perm_fn=None,
    return_traces: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[tuple[int, tuple[int, ...]]]]:
    traces: list[tuple[int, tuple[int, ...]]] = []

    def run_ep(sp: R2W.R2EpisodeSpec) -> dict[str, Any]:
        perm = override_act_row_perm_fn(sp) if override_act_row_perm_fn is not None else None
        w = R2W.WorldR2(run, sp, override_act_row_perm=perm)
        clauses = decode_fn(sp)
        res = execute_r2_clauses(
            w, clauses, k5_model, k6_params, event_enc, run.schema.base_act_ids, k5_visual_enabled=k5_visual_enabled
        )
        if return_traces:
            traces.append((int(sp.episode_key), res["emitted_actions"]))
        return res

    out: dict[str, Any] = {}
    total_exp_err = 0

    # 1. r2_object_grounding (/24)
    g_ok = 0
    g_wsp = 0
    for sp in datasets["r2_object_grounding"]:
        r = run_ep(sp)
        g_ok += r["solved"]
        g_wsp += r["wrong_shape_probes"]
        total_exp_err += r["expensive_errors"]
    out["r2_object_grounding"] = {"solved": g_ok, "total": len(datasets["r2_object_grounding"]), "wrong_shape_probes": g_wsp}

    # 2. r2_deposit_counting (/24 + separate event macro-F1, exact seq, exact count)
    c_ok = 0
    c_cnt_exact = 0
    c_seq_exact = 0
    c_wsp = 0
    all_y_true: list[int] = []
    all_y_pred: list[int] = []
    for sp in datasets["r2_deposit_counting"]:
        r = run_ep(sp)
        c_ok += r["solved"]
        c_cnt_exact += int(r["k6_decoded_count"] == r["physical_deposits"])
        c_seq_exact += int(r["oracle_events"] == r["pred_events"])
        c_wsp += r["wrong_shape_probes"]
        total_exp_err += r["expensive_errors"]
        all_y_true.extend(r["oracle_events"])
        all_y_pred.extend(r["pred_events"])
    f1_stats = _two_class_macro_f1(all_y_true, all_y_pred)
    out["r2_deposit_counting"] = {
        "solved": c_ok,
        "exact_count_matches": c_cnt_exact,
        "exact_event_seq_matches": c_seq_exact,
        "total": len(datasets["r2_deposit_counting"]),
        "wrong_shape_probes": c_wsp,
        **f1_stats,
    }

    # 3-5. Paired strata
    for s_name in ("r2_negation_pairs", "r2_spatial_room_pairs", "r2_spatial_language_pairs"):
        by_pair: dict[int, list[int]] = {}
        ep_ok = 0
        for sp in datasets[s_name]:
            r = run_ep(sp)
            ep_ok += r["solved"]
            total_exp_err += r["expensive_errors"]
            by_pair.setdefault(sp.pair_id, []).append(r["solved"])
        both = sum(1 for vs in by_pair.values() if len(vs) == 2 and all(v == 1 for v in vs))
        out[s_name] = {"both_correct": both, "total_pairs": len(by_pair), "episode_solved": ep_ok, "total_episodes": len(datasets[s_name])}

    # 6. r2_chained_commands (/16)
    ch_ok = 0
    for sp in datasets["r2_chained_commands"]:
        r = run_ep(sp)
        ch_ok += r["solved"]
        total_exp_err += r["expensive_errors"]
    out["r2_chained_commands"] = {"solved": ch_ok, "total": len(datasets["r2_chained_commands"])}
    out["total_expensive_errors"] = total_exp_err

    if return_traces:
        return out, traces
    return out


def train_r2_core_on_t2(
    run: R2W.K8R2Run,
    core: K8R2Core,
    t2_eps: list[R2W.R2EpisodeSpec],
    k5_model: Any,
) -> dict[str, Any]:
    """Train R2 verb/shape/weight bindings strictly from `T2` terminal `solved` feedback."""
    attempts = 0
    retries = 0
    solved_eps = 0
    for sp in t2_eps:
        nps = sp.parse_slate
        tried = np.zeros((1 + R_MAX, 3), dtype=np.int64)
        n_tried = 0
        ep_ok = 0
        for att in range(1 + R_MAX):
            w = R2W.WorldR2(run, sp)
            clauses, meta = core.propose_single_clause(nps.mentions[0], nps.frames[0], int(nps.root_node_id[0]), tried, n_tried)
            res = execute_r2_clauses(
                w, clauses, k5_model, core.k6_counter_params, core.event_enc, run.schema.base_act_ids, k5_visual_enabled=True
            )
            attempts += 1
            if att > 0:
                retries += 1
            tried[n_tried] = [int(meta[3]), int(meta[4]), int(meta[5])]
            n_tried += 1
            core.observe_r2_outcome(meta, res["solved"])
            if res["solved"] == 1:
                ep_ok = 1
                break
        solved_eps += ep_ok
    return {"t2_episodes": len(t2_eps), "t2_solved": solved_eps, "total_attempts": attempts, "total_retries": retries}


def run_nonce_trials(
    run: R2W.K8R2Run,
    pre_teach_blob: bytes,
    nonce_trials: list[dict[str, Any]],
    k5_model: Any,
) -> dict[str, Any]:
    """Run 12 controlled nonce trials: reset to `pre_teach_blob`, teach `B_nonce=2`, freeze, test 1."""
    passed = 0
    for tr in nonce_trials:
        core = K8R2Core(seed=run.seed)
        core.restore_k8(pre_teach_blob)
        n_existing = int(core.flags[0])

        # B_nonce = 2 feedback-only teaching episodes (existing bindings frozen!)
        for sp in tr["teach"]:
            nps = sp.parse_slate
            tried = np.zeros((1 + R_MAX, 3), dtype=np.int64)
            n_tried = 0
            for _ in range(1 + R_MAX):
                w = R2W.WorldR2(run, sp)
                clauses, meta = core.propose_single_clause(nps.mentions[0], nps.frames[0], int(nps.root_node_id[0]), tried, n_tried)
                res = execute_r2_clauses(w, clauses, k5_model, core.k6_counter_params, core.event_enc, run.schema.base_act_ids)
                tried[n_tried] = [int(meta[3]), int(meta[4]), int(meta[5])]
                n_tried += 1
                core.observe_r2_outcome(meta, res["solved"], freeze_existing_below=n_existing)
                if res["solved"] == 1:
                    break

        # Freeze core (`0` updates, `0` retries) and score held-out test episode
        sp_test = tr["test"]
        nps_t = sp_test.parse_slate
        w_t = R2W.WorldR2(run, sp_test)
        clauses_t = core.decode_clauses(nps_t.mentions[0], nps_t.frames[0], nps_t.discourse_edges[0], int(nps_t.root_node_id[0]))
        res_t = execute_r2_clauses(w_t, clauses_t, k5_model, core.k6_counter_params, core.event_enc, run.schema.base_act_ids)
        passed += res_t["solved"]
    return {"passed": passed, "total": len(nonce_trials)}


def run_r2_readiness_gate(seed: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # 1. Startup & pinned artifacts
    audit = verify_language_independence(CORE_DIR)
    k5_blob = K5_ARTIFACT.read_bytes()
    k5_sha = hashlib.sha256(k5_blob).hexdigest()
    k5_ag = K5A.core(R2W.K5_CAL_SEED)
    k5_ag.restore(k5_blob, ACTIVE)
    k5_vals_before = k5_ag.model.values.copy()
    k5_idx_before = k5_ag.model.index.copy()

    r1_blob = R1_ARTIFACT_843.read_bytes()
    r1_sha = hashlib.sha256(r1_blob).hexdigest()

    k6_params, k6_meta = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)
    k6_before = k6_params.copy()

    t0 = time.perf_counter()
    reader = UDR.load(device="cpu", verify=True)
    r2_run = R2W.K8R2Run(seed)
    datasets = R2W.build_r2_datasets(r2_run, reader=reader)
    timings["world_and_reader_prep_s"] = round(time.perf_counter() - t0, 6)

    # 2. Fit RawTraceEventEncoder on scripted E1-E4
    e_traces = datasets["e1_e4_cal"]
    loads = [np.array([o.carried_load for o in tr.obs_seq], dtype=np.float64) for tr in e_traces]
    discs = [np.stack([o.disc for o in tr.obs_seq], axis=0) for tr in e_traces]
    acts = [np.array(tr.act_seq, dtype=np.int64) for tr in e_traces]
    targets = [tr.target_count for tr in e_traces]
    solved = [tr.solved for tr in e_traces]
    drop_act_id = r2_run.schema.base_act_ids[2]
    away_code = int(e_traces[0].obs_seq[0].disc[1, 2])

    oracle_enc = RawTraceEventEncoder()
    oracle_enc.selected_hyp[0] = HYP_RELEASED_AND_RECIP
    oracle_enc.meta_ids[:] = [drop_act_id, away_code]

    # --- Stage 0 Zero-Privilege Oracle ---
    t0 = time.perf_counter()
    s0_res = eval_r2_strata(
        r2_run, datasets, lambda sp: _gold_clauses_array(sp.tree), k5_ag.model, k6_params, oracle_enc, k5_visual_enabled=True
    )
    timings["stage0_oracle_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 1 Targeted Negative Controls ---
    t0 = time.perf_counter()

    def landmark_blind_decode(sp: R2W.R2EpisodeSpec) -> np.ndarray:
        arr = _gold_clauses_array(sp.tree)
        arr[:, 5:7] = -1  # mask prep_lemma_id & prep_arg_mention -> identical policy input!
        return arr

    def polarity_blind_decode(sp: R2W.R2EpisodeSpec) -> np.ndarray:
        arr = _gold_clauses_array(sp.tree)
        arr[:, 4] = 1  # mask polarity_flag -> identical policy input!
        return arr

    s1_lm_blind = eval_r2_strata(
        r2_run, datasets, landmark_blind_decode, k5_ag.model, k6_params, oracle_enc, k5_visual_enabled=True
    )["r2_spatial_language_pairs"]
    s1_pol_blind = eval_r2_strata(
        r2_run, datasets, polarity_blind_decode, k5_ag.model, k6_params, oracle_enc, k5_visual_enabled=True
    )["r2_negation_pairs"]
    timings["stage1_controls_s"] = round(time.perf_counter() - t0, 6)

    # --- Stage 2 K8R2Core (loaded from pinned R1 K801, E1-E4 event encoder, T2 training) ---
    t0 = time.perf_counter()
    core = K8R2Core(seed=seed)
    core.load_from_r1_k801(r1_blob)
    selected_hyp = core.fit_event_encoder(loads, discs, acts, targets, solved, drop_act_id, away_code)
    t2_stats = train_r2_core_on_t2(r2_run, core, datasets["t2_train"], k5_ag.model)
    timings["stage2_t2_train_s"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()

    def core_decode(c_obj: K8R2Core, lut: dict[int, int] | None = None):
        def _fn(sp: R2W.R2EpisodeSpec) -> np.ndarray:
            nps = sp.parse_slate
            if nps.alt_valid[0] == 0:
                return np.zeros((0, 7), dtype=np.int64)
            m, f, e = nps.mentions[0], nps.frames[0], nps.discourse_edges[0]
            if lut is not None:
                m, f, e = m.copy(), f.copy(), e.copy()
                for r in m:
                    for ci in (1, 2, 3):
                        if int(r[ci]) in lut:
                            r[ci] = lut[int(r[ci])]
                for r in f:
                    for ci in (1, 4):
                        if int(r[ci]) in lut:
                            r[ci] = lut[int(r[ci])]
                for r in e:
                    if int(r[3]) in lut:
                        r[3] = lut[int(r[3])]
            return c_obj.decode_clauses(m, f, e, int(nps.root_node_id[0]))
        return _fn

    s2_res, orig_traces = eval_r2_strata(
        r2_run, datasets, core_decode(core), k5_ag.model, core.k6_counter_params, core.event_enc,
        k5_visual_enabled=True, return_traces=True,
    )

    # Matched K.5-masked ablation (exact same trained K801 policy, only Model.visual toggled!)
    s2_masked = eval_r2_strata(
        r2_run, datasets, core_decode(core), k5_ag.model, core.k6_counter_params, core.event_enc,
        k5_visual_enabled=False,
    )

    # K801 round-trip + per-fixture trace invariance (reload, bijective renaming, obs_acts row perm)
    blob1 = core.export_k8()
    core_reload = K8R2Core(seed=0)
    core_reload.restore_k8(blob1)
    blob2 = core_reload.export_k8()
    k801_roundtrip_exact = blob1 == blob2 and len(blob1) < 32 * 1024

    _, reload_traces = eval_r2_strata(
        r2_run, datasets, core_decode(core_reload), k5_ag.model, core_reload.k6_counter_params, core_reload.event_enc,
        k5_visual_enabled=True, return_traces=True,
    )
    reload_mismatches = sum(int(a != b) for a, b in zip(orig_traces, reload_traces))

    _, perm_traces = eval_r2_strata(
        r2_run, datasets, core_decode(core_reload), k5_ag.model, core_reload.k6_counter_params, core_reload.event_enc,
        k5_visual_enabled=True, override_act_row_perm_fn=lambda sp: tuple(reversed(sp.act_row_perm)), return_traces=True,
    )
    act_perm_mismatches = sum(int(a != b) for a, b in zip(orig_traces, perm_traces))

    old_ids = r2_run.lexicon.copy()
    new_ids = 700 + np.arange(old_ids.size, dtype=np.int64)
    core_ren = K8R2Core(seed=0)
    core_ren.restore_k8(blob1)
    core_ren.permute_vocab_ids(old_ids, new_ids)
    lut = {int(o): int(n) for o, n in zip(old_ids, new_ids)}
    _, ren_traces = eval_r2_strata(
        r2_run, datasets, core_decode(core_ren, lut), k5_ag.model, core_ren.k6_counter_params, core_ren.event_enc,
        k5_visual_enabled=True, return_traces=True,
    )
    rename_mismatches = sum(int(a != b) for a, b in zip(orig_traces, ren_traces))
    timings["stage2_eval_and_invariance_s"] = round(time.perf_counter() - t0, 6)

    # Real ReadingSense v1 English bridge (24 items) + controlled nonce acquisition (12 trials)
    t0 = time.perf_counter()
    eng_eps = datasets["r2_real_reader_english"]
    eng_covered = 0
    eng_solved_given_cov = 0
    eng_end_to_end = 0
    eng_orig_traces: list[tuple[int, tuple[int, ...]]] = []
    eng_ren_traces: list[tuple[int, tuple[int, ...]]] = []
    for sp in eng_eps:
        if sp.projection_covered:
            eng_covered += 1
        w = R2W.WorldR2(r2_run, sp)
        r = execute_r2_clauses(
            w, core_decode(core_reload)(sp), k5_ag.model, core_reload.k6_counter_params, core_reload.event_enc,
            r2_run.schema.base_act_ids,
        )
        eng_orig_traces.append((sp.episode_key, r["emitted_actions"]))
        w_ren = R2W.WorldR2(r2_run, sp)
        r_ren = execute_r2_clauses(
            w_ren, core_decode(core_ren, lut)(sp), k5_ag.model, core_ren.k6_counter_params, core_ren.event_enc,
            r2_run.schema.base_act_ids,
        )
        eng_ren_traces.append((sp.episode_key, r_ren["emitted_actions"]))
        if sp.projection_covered and r["solved"] == 1:
            eng_solved_given_cov += 1
        if r["solved"] == 1 and sp.projection_covered:
            eng_end_to_end += 1

    eng_exec_given_cov = (eng_solved_given_cov / eng_covered) if eng_covered > 0 else 0.0
    eng_rename_mismatches = sum(int(a != b) for a, b in zip(eng_orig_traces, eng_ren_traces))
    nonce_res = run_nonce_trials(r2_run, blob1, datasets["r2_nonce_trials"], k5_ag.model)
    timings["stage2_reader_and_nonce_s"] = round(time.perf_counter() - t0, 6)

    # Verify zero drift on frozen K.5 and K.6
    max_delta_k5 = float(
        max(np.max(np.abs(k5_ag.model.values - k5_vals_before)), np.max(np.abs(k5_ag.model.index - k5_idx_before)))
    )
    max_delta_k6 = float(np.max(np.abs(core.k6_counter_params - k6_before)))
    timings["total_s"] = round(time.perf_counter() - t_all, 6)

    active_wsp = s2_res["r2_object_grounding"]["wrong_shape_probes"] + s2_res["r2_deposit_counting"]["wrong_shape_probes"]
    masked_wsp = s2_masked["r2_object_grounding"]["wrong_shape_probes"] + s2_masked["r2_deposit_counting"]["wrong_shape_probes"]

    gates = {
        "G-K8-2-PRE_static_audit": bool(audit["passed"]),
        "G-K8-2-PRE_k5_sha256": k5_sha == EXPECTED_K5_SHA,
        "G-K8-2-PRE_r1_sha256": r1_sha == EXPECTED_R1_SHA_843,
        "G-K8-2-PRE_k5_zero_drift": max_delta_k5 == 0.0,
        "G-K8-2-PRE_k6_zero_drift": max_delta_k6 == 0.0,
        "G-K8-2-PRE_e1_e4_selects_h4": selected_hyp == HYP_RELEASED_AND_RECIP and core.event_enc.hyp_refuted.tolist() == [1, 1, 1, 0],
        "G-K8-2-S0_oracle_all": (
            s0_res["r2_object_grounding"]["solved"] == 24
            and s0_res["r2_deposit_counting"]["solved"] == 24
            and s0_res["r2_deposit_counting"]["exact_count_matches"] == 24
            and s0_res["r2_deposit_counting"]["macro_f1_2class"] == 1.0
            and s0_res["r2_negation_pairs"]["both_correct"] == 12
            and s0_res["r2_spatial_room_pairs"]["both_correct"] == 12
            and s0_res["r2_spatial_language_pairs"]["both_correct"] == 12
            and s0_res["r2_chained_commands"]["solved"] == 16
            and s0_res["total_expensive_errors"] == 0
        ),
        "G-K8-2-S1_landmark_blind_zero": s1_lm_blind["both_correct"] == 0,
        "G-K8-2-S1_polarity_blind_zero": s1_pol_blind["both_correct"] == 0,
        "G-K8-2_k801_roundtrip_and_traces": k801_roundtrip_exact and reload_mismatches == 0 and act_perm_mismatches == 0 and rename_mismatches == 0,
        "G-K8-2_object_grounding_23_24": s2_res["r2_object_grounding"]["solved"] >= 23,
        "G-K8-2_deposit_counting_23_24": (
            s2_res["r2_deposit_counting"]["solved"] >= 23
            and s2_res["r2_deposit_counting"]["exact_count_matches"] >= 23
            and s2_res["r2_deposit_counting"]["macro_f1_2class"] >= 0.98
        ),
        "G-K8-2_negation_11_12": s2_res["r2_negation_pairs"]["both_correct"] >= 11,
        "G-K8-2_spatial_room_11_12": s2_res["r2_spatial_room_pairs"]["both_correct"] >= 11,
        "G-K8-2_spatial_lang_11_12": s2_res["r2_spatial_language_pairs"]["both_correct"] >= 11,
        "G-K8-2_chained_15_16": s2_res["r2_chained_commands"]["solved"] >= 15,
        "G-K8-2_english_bridge": eng_covered >= 18 and eng_exec_given_cov >= 0.90 and eng_end_to_end >= 18 and eng_rename_mismatches == 0,
        "G-K8-2_nonce_10_12": nonce_res["passed"] >= 10,
        "G-K8-2_k5_masked_more_wrong_shape_probes": active_wsp < masked_wsp,
    }
    all_passed = all(gates.values())

    reader_meta = reader.cost()
    scientific = {
        "seed": int(seed),
        "storage_bytes": {
            "readingsense_v1_disk_bytes": reader_meta["disk_bytes"],
            "readingsense_v1_params": reader_meta["parameters"],
            "k5_checkpoint_bytes": len(k5_blob),
            "k5_model_bytes": int(k5_ag.model.index.nbytes + k5_ag.model.values.nbytes),
            "k6_counter_bytes": int(k6_params.nbytes),
            "r1_init_k801_bytes": len(r1_blob),
            "r2_k801_checkpoint_bytes": len(blob1),
        },
        "artifacts": {
            "k5_sha256": k5_sha,
            "r1_k801_sha256": r1_sha,
            "k6_params_sha256": k6_meta["params_sha256"],
            "max_delta_k5": max_delta_k5,
            "max_delta_k6": max_delta_k6,
        },
        "event_encoder_cal": {
            "selected_hyp": selected_hyp,
            "hyp_scores": core.event_enc.hyp_scores.tolist(),
            "hyp_refuted": core.event_enc.hyp_refuted.tolist(),
        },
        "stage0_oracle": s0_res,
        "stage1_controls": {
            "landmark_blind_spatial_lang": s1_lm_blind,
            "polarity_blind_negation": s1_pol_blind,
        },
        "stage2_core": {
            "t2_training": t2_stats,
            "metrics": s2_res,
            "invariance": {
                "n_fixtures_compared": len(orig_traces),
                "reload_trace_mismatches": reload_mismatches,
                "act_row_perm_trace_mismatches": act_perm_mismatches,
                "bijective_renaming_trace_mismatches": rename_mismatches,
            },
            "k5_masked_ablation": {
                "active_grounding_solved": s2_res["r2_object_grounding"]["solved"],
                "active_counting_solved": s2_res["r2_deposit_counting"]["solved"],
                "active_wrong_shape_probes": active_wsp,
                "masked_grounding_solved": s2_masked["r2_object_grounding"]["solved"],
                "masked_counting_solved": s2_masked["r2_deposit_counting"]["solved"],
                "masked_wrong_shape_probes": masked_wsp,
            },
            "real_reader_bridge": {
                "total_english": len(eng_eps),
                "covered_english": eng_covered,
                "solved_given_coverage": eng_solved_given_cov,
                "execution_accuracy_given_coverage": round(eng_exec_given_cov, 6),
                "end_to_end_english_solved": eng_end_to_end,
                "english_renaming_trace_mismatches": eng_rename_mismatches,
                "nonce_acquisition": nonce_res,
            },
        },
        "gates": gates,
        "all_passed": all_passed,
    }
    runtime = {"seed": int(seed), "timings_s": timings}
    return scientific, runtime, all_passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=R1W.GATE_SEED)
    args = parser.parse_args()

    scientific, runtime, all_passed = run_r2_readiness_gate(args.seed)
    sci_path = ROOT / f"runs/phase_k8/r2-gate-{args.seed}.json"
    rt_path = ROOT / f"runs/phase_k8/r2-gate-{args.seed}-runtime.json"
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    sci_path.write_text(json.dumps(scientific, indent=2, sort_keys=True) + "\n")
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    print(f"=== Phase K.8 R2 Readiness Gate (seed {args.seed}) ===")
    for k, v in scientific["gates"].items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    br = scientific["stage2_core"]["real_reader_bridge"]
    ab = scientific["stage2_core"]["k5_masked_ablation"]
    print(
        f"  K801={scientific['storage_bytes']['r2_k801_checkpoint_bytes']} B | "
        f"K.5 probes active={ab['active_wrong_shape_probes']} vs masked={ab['masked_wrong_shape_probes']} | "
        f"English cov={br['covered_english']}/{br['total_english']} e2e={br['end_to_end_english_solved']}/{br['total_english']} | "
        f"Nonce={br['nonce_acquisition']['passed']}/{br['nonce_acquisition']['total']}"
    )
    print(f"Wrote {sci_path.relative_to(ROOT)} and {rt_path.relative_to(ROOT)}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
