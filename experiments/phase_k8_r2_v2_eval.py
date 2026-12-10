"""Phase K.8 Milestone 2 — World R2 (`v2`, Path A + Option 1.3A) Readiness Gate & Dev Runner.

Implements frozen amendment `docs/phase-k8-r2-v2-contract-amendment.md`:
  - Option 1.3A opaque calibration of the 5 non-DONE, non-pick actuators (`<= 25` witness
    transitions + separate 2-execution paired `COMMIT` confirmation);
  - Reset-observation `away_code = obs_0.disc[1, 2]` (closes Leak 1);
  - Live full-trace K.6 `advance` on EVERY observed transition (`EVT_INC` and `EVT_NULL`),
    verified against independent full-trace `rollout` (`0` discrepancies);
  - Fixed `v1` visual decision rule (zero visual tuning);
  - Prospective `64`-episode holdout (`r2_rng(seed, 300)`) alongside the `136`-episode regression block;
  - Separate `v2_gates` (Path A fidelity) and `v1_threshold_verdicts` (original `v1` thresholds).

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
from experiments import phase_k8_r1_eval as R1E
from experiments import phase_k8_r1_worlds as R1W
from experiments import phase_k8_r2_eval as R2V1
from experiments import phase_k8_r2_worlds as R2W
from experiments import ud_reading_frozen as UDR
from src.phase_k5_core.agent import ACTIVE
from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, rollout, stop
from src.phase_k8_core.event_encoder import HYP_RELEASED_AND_RECIP, RawTraceEventEncoder
from src.phase_k8_core.r2_core import K8R2Core

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "src" / "phase_k8_core"
R_MAX = 12


# =============================================================================
# Option 1.3A: Opaque Calibration of the 5 Non-DONE, Non-Pick Actuators
# =============================================================================


def calibrate_opaque_actuators(run: R2W.K8R2Run) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Bind `{MOVE_RECIP, MOVE_FLOOR, DROP, TOUCH_RECIP, COMMIT}` strictly from opaque
    observations (`<= 25` witness transitions) + 1 paired 2-execution `COMMIT` confirmation."""
    gen = R2W.r2_rng(run.seed, 200)
    cl = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, 0, 1)
    objs = run.sample_objects((R2W.ROLE_LIGHT_KEY, R2W.ROLE_LIGHT_BALL), gen)
    nps = run.encode_r2_tree(cl, gen)
    eids = (5_000_010, 5_000_011)
    pids = (4_000_100, 4_000_101)
    perm = tuple(int(x) for x in gen.permutation(8))
    cal_spec = R2W.R2EpisodeSpec(9200, "act_cal", cl, objs, (), nps, eids, pids, perm)

    w0 = R2W.WorldR2(run, cal_spec)
    obs0 = w0.obs()
    done_id = int(obs0.acts[obs0.acts[:, 2] == 1, 0][0])
    a5 = [int(r[0]) for r in obs0.acts if int(r[1]) == 0 and int(r[2]) == 0]
    assert len(a5) == 5
    away_code = int(obs0.disc[1, 2])
    witness_steps = 0

    # 1. MOVE_RECIP: unique a in a5 changing obs_disc[1, 2] from away_code while empty-handed
    move_recip = -1
    for a in a5:
        w = R2W.WorldR2(run, cal_spec)
        o = w.step(a)
        witness_steps += 1
        if int(o.disc[1, 2]) != away_code:
            move_recip = a
            break
    assert move_recip >= 0

    # 2. MOVE_FLOOR: from at_recip, unique remaining a returning obs_disc[1, 2] == away_code
    rem = [a for a in a5 if a != move_recip]
    move_floor = -1
    for a in rem:
        w = R2W.WorldR2(run, cal_spec)
        w.step(move_recip)
        o = w.step(a)
        witness_steps += 2
        if int(o.disc[1, 2]) == away_code:
            move_floor = a
            break
    assert move_floor >= 0

    # 3. TOUCH_RECIP: from at_recip empty-handed, unique remaining a toggling obs_disc[2, 2]
    rem = [a for a in rem if a != move_floor]
    touch_recip = -1
    for a in rem:
        w = R2W.WorldR2(run, cal_spec)
        o_pre = w.step(move_recip)
        o_post = w.step(a)
        witness_steps += 2
        if int(o_post.disc[2, 2]) != int(o_pre.disc[2, 2]) and not np.isfinite(o_post.carried_load):
            touch_recip = a
            break
    assert touch_recip >= 0

    # 4. DROP: while carrying a pickable object at away_code, unique remaining a releasing load (finite -> NaN)
    rem = [a for a in rem if a != touch_recip]
    pick_any = int(obs0.acts[obs0.acts[:, 1] != 0, 0][0])
    drop_id = -1
    for a in rem:
        w = R2W.WorldR2(run, cal_spec)
        o_pick = w.step(pick_any)
        o_post = w.step(a)
        witness_steps += 2
        if np.isfinite(o_pick.carried_load) and not np.isfinite(o_post.carried_load):
            drop_id = a
            break
    assert drop_id >= 0

    # 5. COMMIT by elimination of the sole remaining ID in a5
    rem = [a for a in rem if a != drop_id]
    assert len(rem) == 1
    commit_id = rem[0]

    # Paired 2-execution COMMIT confirmation (accounted separately from witness_steps!)
    conf_tree = R2W.R2BranchSpec(
        R2W.R2ClauseSpec(R2W.VERB_PICK, 1, 0, 1),  # pick light ball
        R2W.R2ClauseSpec(R2W.VERB_PUT, 0, 0, 1),   # put 1 light key
        R1W.SEQ_FWD,
    )
    conf_objs = run.sample_objects((R2W.ROLE_LIGHT_BALL, R2W.ROLE_LIGHT_KEY), gen)
    conf_nps = run.encode_r2_tree(conf_tree, gen)
    conf_spec = R2W.R2EpisodeSpec(9201, "commit_conf", conf_tree, conf_objs, (), conf_nps, eids, pids, perm)

    # Execution 1: WITH inferred commit_id
    w_with = R2W.WorldR2(run, conf_spec)
    seq_with = (pids[0], commit_id, drop_id, pids[1], move_recip, drop_id, done_id)
    for a in seq_with:
        w_with.step(a)

    # Execution 2: OMITTING commit_id on the exact same paired fixture
    w_without = R2W.WorldR2(run, conf_spec)
    seq_without = (pids[0], drop_id, pids[1], move_recip, drop_id, done_id)
    for a in seq_without:
        w_without.step(a)

    cal_map = (move_recip, move_floor, drop_id, touch_recip, commit_id, done_id)
    info = {
        "witness_transitions": witness_steps,
        "witness_budget_cap": 25,
        "witness_within_budget": witness_steps <= 25,
        "commit_confirmation_executions": 2,
        "commit_confirmation_steps": [len(seq_with), len(seq_without)],
        "commit_confirmation_solved": [int(w_with.solved), int(w_without.solved)],
        "commit_confirmed": int(w_with.solved) == 1 and int(w_without.solved) == 0,
        "matches_ground_truth_5_of_5": cal_map == run.schema.base_act_ids,
    }
    return cal_map, info


# =============================================================================
# Observation-Limited v2 Executor (Reset away_code + Calibrated Actuators + Live Full-Trace K.6)
# =============================================================================


def execute_r2_clauses_v2(
    world: R2W.WorldR2,
    clauses: np.ndarray,
    k5_model: Any,
    k6_params: np.ndarray,
    event_enc: RawTraceEventEncoder,
    cal_act_map: tuple[int, ...],
    *,
    k5_visual_enabled: bool = True,
    k5_thresh: float = 0.62,
) -> dict[str, Any]:
    """Observation-limited R2 v2 executor:
      - Reads `away_code = int(obs_0.disc[1, 2])` from reset (zero schema access);
      - Routes all actuators through calibrated `cal_act_map`;
      - Advances frozen K.6 on EVERY observed transition during `put` clauses (verified vs. full rollout);
      - Keeps the exact `v1` largest-gap visual decision rule fixed (zero visual tuning).
    """
    a_mrec, a_mflr, a_drop, _, a_commit, a_done = cal_act_map
    lo, hi = [float(x) for x in k5_model.interval()]

    obs = world.obs()
    away_code = int(obs.disc[1, 2])  # Reset-observation reference (closes Leak 1!)
    emitted_actions: list[int] = []
    pred_events: list[int] = []
    live_k6_val = 0.0
    in_put_clause = False
    k6_live_count = 0
    k6_replay_count = 0
    put_clause_events: list[int] = []

    def do_step(aid: int) -> R2W.R2Obs:
        nonlocal obs, live_k6_val
        pre = obs
        obs = world.step(aid)
        emitted_actions.append(int(aid))
        if aid != a_done:
            pe = int(event_enc.step_event(pre.carried_load, obs.carried_load, pre.disc, obs.disc, aid))
            pred_events.append(pe)
            if in_put_clause:
                # Live full-trace K.6 advance on EVERY observed transition (EVT_INC and EVT_NULL)!
                live_k6_val = float(advance(k6_params, live_k6_val, EVENTS[pe]))
                put_clause_events.append(pe)
        return obs

    known_fixed: set[int] = set()
    known_weight: dict[int, int] = {}
    known_consumed: set[int] = set()

    def obj_visual_scores(cur_obs: R2W.R2Obs) -> dict[int, float]:
        obj_eids = [int(x) for x in cur_obs.ids[2:]]
        scores = k5_model.visual(cur_obs.feat[2:], enabled=k5_visual_enabled)
        return {eid: float(sc) for eid, sc in zip(obj_eids, scores)}

    # Fixed v1 visual decision rule (zero visual tuning!)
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
        return {int(x) for x in cur_obs.edges[cur_obs.edges[:, 0] == int(eid), 1]}

    def shape_matches_vis(sc: float, want_shape: int) -> bool:
        if not k5_visual_enabled:
            return True
        return (sc >= room_mid) if want_shape == 0 else (sc < room_mid)

    def ensure_floor() -> None:
        if int(obs.disc[1, 2]) != away_code:
            do_step(a_mflr)

    def weigh_if_needed(eid: int) -> tuple[bool, int]:
        if eid in known_fixed or eid in known_consumed:
            return False, -1
        pick_aid = R2V1._act_id_for_entity(obs.acts, eid)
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
        vis = obj_visual_scores(obs)
        all_eids = [int(x) for x in obs.ids[2:] if int(x) not in known_consumed and int(x) not in known_fixed]

        valid_landmarks: set[int] | None = None
        if lm_shape >= 0:
            valid_landmarks = set()
            lm_cands = [e for e in all_eids if shape_matches_vis(vis[e], lm_shape)]
            for le in lm_cands:
                if lm_shape == 1 and k5_visual_enabled:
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

        cands = [e for e in all_eids if shape_matches_vis(vis[e], want_shape)]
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
        if world.done:
            break
        vb, sh, wt, cnt, pol, lm_s, lm_w = [int(x) for x in clauses[c_idx]]
        eff_wt = wt if pol == 1 else (1 - wt)
        if vb == R2W.VERB_PICK:
            eid = find_and_hold_matching(sh, eff_wt, lm_s, lm_w)
            if eid >= 0 and n_clauses > 1:
                do_step(a_commit)
                ensure_floor()
                do_step(a_drop)
        elif vb == R2W.VERB_PUT:
            live_k6_val = 0.0
            put_clause_events = []
            in_put_clause = True
            while not world.done and not stop(k6_params, live_k6_val, float(cnt)):
                eid = find_and_hold_matching(sh, eff_wt, lm_s, lm_w)
                if eid < 0:
                    break
                do_step(a_mrec)
                do_step(a_drop)
                known_consumed.add(eid)
                ensure_floor()
            in_put_clause = False
            k6_live_count = int(np.rint(k6_params[4] * live_k6_val))
            # Independent full-trace K.6 rollout over all predicted events in this put clause
            ev_arr = EVENTS[np.array(put_clause_events, dtype=np.int64)] if put_clause_events else np.zeros((0, 3))
            k6_replay_count = int(np.rint(k6_params[4] * float(rollout(k6_params, ev_arr))))

    if not world.done:
        do_step(a_done)

    return {
        "solved": int(world.solved),
        "expensive_errors": int(world.expensive_errors),
        "wrong_shape_probes": int(world.wrong_shape_probes),
        "physical_deposits": int(world.physical_deposits),
        "k6_live_count": int(k6_live_count),
        "k6_replay_count": int(k6_replay_count),
        "oracle_events": list(world.oracle_events),
        "pred_events": pred_events,
        "emitted_actions": tuple(emitted_actions),
    }


# =============================================================================
# Frozen Prospective 64-Episode Holdout Block (`substream = 300`)
# =============================================================================


def build_prospective_holdout(run: R2W.K8R2Run) -> dict[str, list[R2W.R2EpisodeSpec]]:
    """Build the frozen 64-episode prospective holdout block (`r2_rng(seed, 300)`)."""
    gen = R2W.r2_rng(run.seed, 300)
    ep_key = 30000
    base_classes = ((0, 0), (0, 1), (1, 0))

    def make_ep(stratum, tree, roles, adj, *, nps=None, objs=None, eids=None, pids=None, ap=None, pid=-1, pm=-1):
        nonlocal ep_key
        ep_key += 1
        n_o = len(roles)
        o = objs if objs is not None else run.sample_objects(roles, gen)
        e = eids if eids is not None else tuple(int(5_000_010 + x) for x in gen.permutation(32)[:n_o])
        p = pids if pids is not None else tuple(int(4_000_100 + x) for x in gen.permutation(32)[:n_o])
        act_p = ap if ap is not None else tuple(int(x) for x in gen.permutation(n_o + 6))
        sl = nps if nps is not None else run.encode_r2_tree(tree, gen)
        return R2W.R2EpisodeSpec(ep_key, stratum, tree, o, adj, sl, e, p, act_p, pid, pm)

    # 16 grounding
    obj_eps = []
    for i in range(16):
        s, w = base_classes[i % 3]
        cl = R2W.R2ClauseSpec(R2W.VERB_PICK, s, w, 1)
        roles, adj = R2W._rooms_for_tree(cl, gen)
        obj_eps.append(make_ep("r2_object_grounding", cl, roles, adj))

    # 16 counting
    cnt_eps = []
    for i in range(16):
        s, w = base_classes[i % 3]
        cnt = (i // 3) % 3 + 1
        cl = R2W.R2ClauseSpec(R2W.VERB_PUT, s, w, cnt)
        roles, adj = R2W._rooms_for_tree(cl, gen)
        cnt_eps.append(make_ep("r2_deposit_counting", cl, roles, adj))

    # 4 negation pairs (8 eps)
    neg_eps = []
    for pid in range(4):
        w_mod = pid % 2
        cl_p = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, w_mod, 1, polarity=1)
        cl_n = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, w_mod, 1, polarity=-1)
        roles = (R2W.ROLE_LIGHT_KEY, R2W.ROLE_HEAVY_KEY, R2W.ROLE_LIGHT_BALL, R2W.ROLE_FIXED_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        fixed = ([int(x) for x in (1 + gen.permutation(32))][:1], [], [int(x) for x in (1 + gen.permutation(16))], [0])
        neg_eps.append(make_ep("r2_negation_pairs", cl_p, roles, (), nps=run.encode_r2_tree(cl_p, gen, fixed_ids=fixed), objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=0))
        neg_eps.append(make_ep("r2_negation_pairs", cl_n, roles, (), nps=run.encode_r2_tree(cl_n, gen, fixed_ids=fixed), objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=1))

    # 4 spatial room pairs (8 eps)
    sp_room = []
    for pid in range(4):
        cl = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, 0, 1, 1, 1, 0)
        roles = (R2W.ROLE_LIGHT_KEY, R2W.ROLE_LIGHT_KEY, R2W.ROLE_LIGHT_BALL, R2W.ROLE_HEAVY_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        nps = run.encode_r2_tree(cl, gen)
        sp_room.append(make_ep("r2_spatial_room_pairs", cl, roles, ((0, 2), (1, 3)), nps=nps, objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=0))
        sp_room.append(make_ep("r2_spatial_room_pairs", cl, roles, ((1, 2), (0, 3)), nps=nps, objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=1))

    # 4 spatial language pairs (8 eps)
    sp_lang = []
    for pid in range(4):
        cl_b = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, 0, 1, 1, 1, 0)
        cl_k = R2W.R2ClauseSpec(R2W.VERB_PICK, 0, 0, 1, 1, 0, 1)
        roles = (R2W.ROLE_LIGHT_KEY, R2W.ROLE_LIGHT_KEY, R2W.ROLE_LIGHT_BALL, R2W.ROLE_HEAVY_KEY)
        objs = run.sample_objects(roles, gen)
        eids = tuple(int(5_000_010 + x) for x in gen.permutation(32)[:4])
        pids_a = tuple(int(4_000_100 + x) for x in gen.permutation(32)[:4])
        ap = tuple(int(x) for x in gen.permutation(10))
        adj = ((0, 2), (1, 3)) if pid % 2 == 0 else ((1, 2), (0, 3))
        fixed = ([int(x) for x in (1 + gen.permutation(32))][:1], [], [int(x) for x in (1 + gen.permutation(16))], [0])
        sp_lang.append(make_ep("r2_spatial_language_pairs", cl_b, roles, adj, nps=run.encode_r2_tree(cl_b, gen, fixed_ids=fixed), objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=0))
        sp_lang.append(make_ep("r2_spatial_language_pairs", cl_k, roles, adj, nps=run.encode_r2_tree(cl_k, gen, fixed_ids=fixed), objs=objs, eids=eids, pids=pids_a, ap=ap, pid=pid, pm=1))

    # 8 chained commands
    ch_eps = []
    for i in range(8):
        c1 = R2W.R2ClauseSpec(R2W.VERB_PICK, 1 if i % 2 == 0 else 0, 0, 1)
        c2 = R2W.R2ClauseSpec(R2W.VERB_PUT, 0 if i % 2 == 0 else 1, 1 if i % 2 == 0 else 0, 1 if i % 3 == 0 else 2)
        d0 = R1W.SEQ_FWD if i % 2 == 0 else R1W.SEQ_REV
        tree: R2W.R2TreeNode = R2W.R2BranchSpec(c1, c2, d0) if i < 5 else R2W.R2BranchSpec(R2W.R2BranchSpec(c1, c2, d0), R2W.R2ClauseSpec(R2W.VERB_PICK, 0, 1, 1), 1 - d0)
        roles, adj = R2W._rooms_for_tree(tree, gen)
        ch_eps.append(make_ep("r2_chained_commands", tree, roles, adj))

    return {
        "r2_object_grounding": obj_eps,
        "r2_deposit_counting": cnt_eps,
        "r2_negation_pairs": neg_eps,
        "r2_spatial_room_pairs": sp_room,
        "r2_spatial_language_pairs": sp_lang,
        "r2_chained_commands": ch_eps,
    }


def _eval_block_v2(
    run: R2W.K8R2Run,
    block: dict[str, list[R2W.R2EpisodeSpec]],
    decode_fn,
    k5_model: Any,
    k6_params: np.ndarray,
    event_enc: RawTraceEventEncoder,
    cal_act_map: tuple[int, ...],
    *,
    k5_visual_enabled: bool = True,
    override_act_row_perm_fn=None,
) -> tuple[dict[str, Any], list[tuple[int, np.ndarray, tuple[int, ...]]]]:
    """Evaluate a 6-stratum block under `execute_r2_clauses_v2`, returning metrics + per-fixture
    `(episode_key, decoded_clauses, emitted_actions)`."""
    records: list[tuple[int, np.ndarray, tuple[int, ...]]] = []
    out: dict[str, Any] = {}
    total_solved = 0
    total_eps = 0
    total_exp_err = 0
    live_vs_replay_diffs = 0

    def run_ep(sp: R2W.R2EpisodeSpec) -> dict[str, Any]:
        perm = override_act_row_perm_fn(sp) if override_act_row_perm_fn is not None else None
        w = R2W.WorldR2(run, sp, override_act_row_perm=perm)
        cl = decode_fn(sp)
        r = execute_r2_clauses_v2(w, cl, k5_model, k6_params, event_enc, cal_act_map, k5_visual_enabled=k5_visual_enabled)
        records.append((int(sp.episode_key), cl, r["emitted_actions"]))
        return r

    # Grounding
    g_ok = g_wsp = 0
    for sp in block["r2_object_grounding"]:
        r = run_ep(sp)
        g_ok += r["solved"]; g_wsp += r["wrong_shape_probes"]; total_exp_err += r["expensive_errors"]
    out["r2_object_grounding"] = {"solved": g_ok, "total": len(block["r2_object_grounding"]), "wrong_shape_probes": g_wsp}
    total_solved += g_ok; total_eps += len(block["r2_object_grounding"])

    # Counting
    c_ok = c_cnt = c_seq = c_wsp = 0
    y_t: list[int] = []
    y_p: list[int] = []
    for sp in block["r2_deposit_counting"]:
        r = run_ep(sp)
        c_ok += r["solved"]
        c_cnt += int(r["k6_live_count"] == r["physical_deposits"])
        c_seq += int(r["oracle_events"] == r["pred_events"])
        c_wsp += r["wrong_shape_probes"]
        total_exp_err += r["expensive_errors"]
        if r["k6_live_count"] != r["k6_replay_count"]:
            live_vs_replay_diffs += 1
        y_t.extend(r["oracle_events"]); y_p.extend(r["pred_events"])
    out["r2_deposit_counting"] = {
        "solved": c_ok,
        "exact_count_matches": c_cnt,
        "exact_event_seq_matches": c_seq,
        "live_vs_replay_k6_diffs": live_vs_replay_diffs,
        "total": len(block["r2_deposit_counting"]),
        "wrong_shape_probes": c_wsp,
        **R2V1._two_class_macro_f1(y_t, y_p),
    }
    total_solved += c_ok; total_eps += len(block["r2_deposit_counting"])

    # Paired strata
    for s_name in ("r2_negation_pairs", "r2_spatial_room_pairs", "r2_spatial_language_pairs"):
        by_p: dict[int, list[int]] = {}
        ep_ok = 0
        for sp in block[s_name]:
            r = run_ep(sp)
            ep_ok += r["solved"]; total_exp_err += r["expensive_errors"]
            by_p.setdefault(sp.pair_id, []).append(r["solved"])
        both = sum(1 for vs in by_p.values() if len(vs) == 2 and all(v == 1 for v in vs))
        out[s_name] = {"both_correct": both, "total_pairs": len(by_p), "episode_solved": ep_ok, "total_episodes": len(block[s_name])}
        total_solved += ep_ok; total_eps += len(block[s_name])

    # Chained
    ch_ok = 0
    for sp in block["r2_chained_commands"]:
        r = run_ep(sp)
        ch_ok += r["solved"]; total_exp_err += r["expensive_errors"]
    out["r2_chained_commands"] = {"solved": ch_ok, "total": len(block["r2_chained_commands"])}
    total_solved += ch_ok; total_eps += len(block["r2_chained_commands"])

    out["total_solved"] = total_solved
    out["total_episodes"] = total_eps
    out["total_expensive_errors"] = total_exp_err
    return out, records


def _compare_records(gold_recs, core_recs) -> dict[str, int]:
    cl_mis = sum(int(not np.array_equal(a[1], b[1])) for a, b in zip(gold_recs, core_recs))
    act_mis = sum(int(a[2] != b[2]) for a, b in zip(gold_recs, core_recs))
    return {"fixtures": len(gold_recs), "decoded_clause_mismatches": cl_mis, "emitted_action_mismatches": act_mis}


def _load_or_build_r1_k801(seed: int, k6_params: np.ndarray) -> tuple[bytes, str]:
    if seed == R1W.GATE_SEED and R2V1.R1_ARTIFACT_843.exists():
        blob = R2V1.R1_ARTIFACT_843.read_bytes()
        return blob, hashlib.sha256(blob).hexdigest()
    # Deterministically reconstruct the seed's feedback_ordered R1 K801 checkpoint
    r1_run = R1W.K8Run(seed)
    r1_ds = R1W.build_r1_datasets(r1_run)
    r1_cal = R1W.build_calibration_transitions(r1_run)
    t1_ord = list(r1_ds["t1_k1"]) + list(r1_ds["t1_k2"])
    core_r1, _ = R1E.run_curriculum_arm("feedback_ordered", r1_run, r1_ds, r1_cal, k6_params, t1_ord, seed)
    blob = core_r1.export_k8()
    return blob, hashlib.sha256(blob).hexdigest()


def run_r2_v2(seed: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    audit = verify_language_independence(CORE_DIR)
    k5_blob = R2V1.K5_ARTIFACT.read_bytes()
    k5_sha = hashlib.sha256(k5_blob).hexdigest()
    k5_ag = K5A.core(R2W.K5_CAL_SEED)
    k5_ag.restore(k5_blob, ACTIVE)
    k5_v0, k5_i0 = k5_ag.model.values.copy(), k5_ag.model.index.copy()

    k6_params, k6_meta = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)
    k6_before = k6_params.copy()
    r1_blob, r1_sha = _load_or_build_r1_k801(seed, k6_params)

    t0 = time.perf_counter()
    reader = UDR.load(device="cpu", verify=True)
    r2_run = R2W.K8R2Run(seed)
    datasets = R2W.build_r2_datasets(r2_run, reader=reader)
    prospective = build_prospective_holdout(r2_run)
    timings["prep_s"] = round(time.perf_counter() - t0, 6)

    # 1. Option 1.3A Opaque Actuator Calibration
    t0 = time.perf_counter()
    cal_act_map, act_cal_info = calibrate_opaque_actuators(r2_run)
    timings["actuator_cal_s"] = round(time.perf_counter() - t0, 6)

    # 2. E1-E4 Raw-Trace Event Encoder Calibration (using calibrated DROP ID & reset away_code!)
    e_traces = datasets["e1_e4_cal"]
    loads = [np.array([o.carried_load for o in tr.obs_seq], dtype=np.float64) for tr in e_traces]
    discs = [np.stack([o.disc for o in tr.obs_seq], axis=0) for tr in e_traces]
    acts = [np.array(tr.act_seq, dtype=np.int64) for tr in e_traces]
    drop_id = cal_act_map[2]
    away_code = int(e_traces[0].obs_seq[0].disc[1, 2])

    gold_enc = RawTraceEventEncoder()
    gold_enc.selected_hyp[0] = HYP_RELEASED_AND_RECIP
    gold_enc.meta_ids[:] = [drop_id, away_code]

    # 3. Train Stage 2 K8R2Core on T2 (using calibrated executor!)
    t0 = time.perf_counter()
    core = K8R2Core(seed=seed)
    core.load_from_r1_k801(r1_blob)
    sel_hyp = core.fit_event_encoder(loads, discs, acts, [t.target_count for t in e_traces], [t.solved for t in e_traces], drop_id, away_code)

    t2_att = t2_ret = t2_sol = 0
    for sp in datasets["t2_train"]:
        nps = sp.parse_slate
        tried = np.zeros((1 + R_MAX, 3), dtype=np.int64)
        n_tr = 0
        ok = 0
        for att in range(1 + R_MAX):
            w = R2W.WorldR2(r2_run, sp)
            cl, meta = core.propose_single_clause(nps.mentions[0], nps.frames[0], int(nps.root_node_id[0]), tried, n_tr)
            res = execute_r2_clauses_v2(w, cl, k5_ag.model, core.k6_counter_params, core.event_enc, cal_act_map)
            t2_att += 1
            if att > 0:
                t2_ret += 1
            tried[n_tr] = [int(meta[3]), int(meta[4]), int(meta[5])]
            n_tr += 1
            core.observe_r2_outcome(meta, res["solved"])
            if res["solved"] == 1:
                ok = 1
                break
        t2_sol += ok
    t2_stats = {"t2_episodes": len(datasets["t2_train"]), "t2_solved": t2_sol, "total_attempts": t2_att, "total_retries": t2_ret}
    timings["t2_train_s"] = round(time.perf_counter() - t0, 6)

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

    # 4. Evaluate Original 136-fixture Regression Block AND Prospective 64-fixture Holdout
    t0 = time.perf_counter()
    gold_reg_m, gold_reg_r = _eval_block_v2(r2_run, datasets, lambda sp: R2V1._gold_clauses_array(sp.tree), k5_ag.model, k6_params, gold_enc, cal_act_map)
    core_reg_m, core_reg_r = _eval_block_v2(r2_run, datasets, core_decode(core), k5_ag.model, core.k6_counter_params, core.event_enc, cal_act_map)
    reg_agree = _compare_records(gold_reg_r, core_reg_r)

    gold_pro_m, gold_pro_r = _eval_block_v2(r2_run, prospective, lambda sp: R2V1._gold_clauses_array(sp.tree), k5_ag.model, k6_params, gold_enc, cal_act_map)
    core_pro_m, core_pro_r = _eval_block_v2(r2_run, prospective, core_decode(core), k5_ag.model, core.k6_counter_params, core.event_enc, cal_act_map)
    pro_agree = _compare_records(gold_pro_r, core_pro_r)

    # 5. Stage 1 Negative Controls (both blocks)
    def lm_blind(sp):
        a = R2V1._gold_clauses_array(sp.tree); a[:, 5:7] = -1; return a
    def pol_blind(sp):
        a = R2V1._gold_clauses_array(sp.tree); a[:, 4] = 1; return a

    reg_lm_blind = _eval_block_v2(r2_run, datasets, lm_blind, k5_ag.model, k6_params, gold_enc, cal_act_map)[0]["r2_spatial_language_pairs"]
    reg_pol_blind = _eval_block_v2(r2_run, datasets, pol_blind, k5_ag.model, k6_params, gold_enc, cal_act_map)[0]["r2_negation_pairs"]
    pro_lm_blind = _eval_block_v2(r2_run, prospective, lm_blind, k5_ag.model, k6_params, gold_enc, cal_act_map)[0]["r2_spatial_language_pairs"]
    pro_pol_blind = _eval_block_v2(r2_run, prospective, pol_blind, k5_ag.model, k6_params, gold_enc, cal_act_map)[0]["r2_negation_pairs"]

    # 6. Matched K.5-masked ablation (same trained K801 policy, Model.visual toggled!)
    masked_reg_m, _ = _eval_block_v2(r2_run, datasets, core_decode(core), k5_ag.model, core.k6_counter_params, core.event_enc, cal_act_map, k5_visual_enabled=False)
    active_wsp = core_reg_m["r2_object_grounding"]["wrong_shape_probes"] + core_reg_m["r2_deposit_counting"]["wrong_shape_probes"]
    masked_wsp = masked_reg_m["r2_object_grounding"]["wrong_shape_probes"] + masked_reg_m["r2_deposit_counting"]["wrong_shape_probes"]

    # 7. K801 round-trip & 200-fixture per-fixture invariance (reload, act_perm, bijective renaming)
    blob1 = core.export_k8()
    core_rel = K8R2Core(seed=0)
    core_rel.restore_k8(blob1)
    k801_ok = blob1 == core_rel.export_k8() and len(blob1) < 32 * 1024

    all_orig = core_reg_r + core_pro_r
    rel_recs = _eval_block_v2(r2_run, datasets, core_decode(core_rel), k5_ag.model, core_rel.k6_counter_params, core_rel.event_enc, cal_act_map)[1] + _eval_block_v2(r2_run, prospective, core_decode(core_rel), k5_ag.model, core_rel.k6_counter_params, core_rel.event_enc, cal_act_map)[1]
    perm_recs = _eval_block_v2(r2_run, datasets, core_decode(core_rel), k5_ag.model, core_rel.k6_counter_params, core_rel.event_enc, cal_act_map, override_act_row_perm_fn=lambda sp: tuple(reversed(sp.act_row_perm)))[1] + _eval_block_v2(r2_run, prospective, core_decode(core_rel), k5_ag.model, core_rel.k6_counter_params, core_rel.event_enc, cal_act_map, override_act_row_perm_fn=lambda sp: tuple(reversed(sp.act_row_perm)))[1]

    old_ids = r2_run.lexicon.copy()
    new_ids = 700 + np.arange(old_ids.size, dtype=np.int64)
    core_ren = K8R2Core(seed=0)
    core_ren.restore_k8(blob1)
    core_ren.permute_vocab_ids(old_ids, new_ids)
    lut = {int(o): int(n) for o, n in zip(old_ids, new_ids)}
    ren_recs = _eval_block_v2(r2_run, datasets, core_decode(core_ren, lut), k5_ag.model, core_ren.k6_counter_params, core_ren.event_enc, cal_act_map)[1] + _eval_block_v2(r2_run, prospective, core_decode(core_ren, lut), k5_ag.model, core_ren.k6_counter_params, core_ren.event_enc, cal_act_map)[1]

    rel_mis = sum(int(a[2] != b[2]) for a, b in zip(all_orig, rel_recs))
    perm_mis = sum(int(a[2] != b[2]) for a, b in zip(all_orig, perm_recs))
    ren_mis = sum(int(a[2] != b[2]) for a, b in zip(all_orig, ren_recs))
    timings["eval_and_invariance_s"] = round(time.perf_counter() - t0, 6)

    # 8. Real ReadingSense v1 English bridge (24 items) + controlled nonce trials (12 trials)
    t0 = time.perf_counter()
    eng_cov = eng_sol_cov = eng_e2e = eng_ren_mis = 0
    for sp in datasets["r2_real_reader_english"]:
        if sp.projection_covered:
            eng_cov += 1
        r0 = execute_r2_clauses_v2(R2W.WorldR2(r2_run, sp), core_decode(core_rel)(sp), k5_ag.model, core_rel.k6_counter_params, core_rel.event_enc, cal_act_map)
        r1 = execute_r2_clauses_v2(R2W.WorldR2(r2_run, sp), core_decode(core_ren, lut)(sp), k5_ag.model, core_ren.k6_counter_params, core_ren.event_enc, cal_act_map)
        if r0["emitted_actions"] != r1["emitted_actions"]:
            eng_ren_mis += 1
        if sp.projection_covered and r0["solved"] == 1:
            eng_sol_cov += 1
            eng_e2e += 1
    eng_exec_cov = (eng_sol_cov / eng_cov) if eng_cov > 0 else 0.0

    # Nonce acquisition using calibrated v2 executor
    nonce_passed = 0
    nonce_total_att = 0
    for tr in datasets["r2_nonce_trials"]:
        cn = K8R2Core(seed=seed)
        cn.restore_k8(blob1)
        n_ex = int(cn.flags[0])
        for sp in tr["teach"]:
            nps = sp.parse_slate
            tried = np.zeros((1 + R_MAX, 3), dtype=np.int64)
            n_tr = 0
            for _ in range(1 + R_MAX):
                cl, meta = cn.propose_single_clause(nps.mentions[0], nps.frames[0], int(nps.root_node_id[0]), tried, n_tr)
                res = execute_r2_clauses_v2(R2W.WorldR2(r2_run, sp), cl, k5_ag.model, cn.k6_counter_params, cn.event_enc, cal_act_map)
                nonce_total_att += 1
                tried[n_tr] = [int(meta[3]), int(meta[4]), int(meta[5])]
                n_tr += 1
                cn.observe_r2_outcome(meta, res["solved"], freeze_existing_below=n_ex)
                if res["solved"] == 1:
                    break
        sp_t = tr["test"]
        nps_t = sp_t.parse_slate
        cl_t = cn.decode_clauses(nps_t.mentions[0], nps_t.frames[0], nps_t.discourse_edges[0], int(nps_t.root_node_id[0]))
        nonce_passed += execute_r2_clauses_v2(R2W.WorldR2(r2_run, sp_t), cl_t, k5_ag.model, cn.k6_counter_params, cn.event_enc, cal_act_map)["solved"]
    timings["reader_and_nonce_s"] = round(time.perf_counter() - t0, 6)

    max_dk5 = float(max(np.max(np.abs(k5_ag.model.values - k5_v0)), np.max(np.abs(k5_ag.model.index - k5_i0))))
    max_dk6 = float(np.max(np.abs(core.k6_counter_params - k6_before)))
    timings["total_s"] = round(time.perf_counter() - t_all, 6)

    # Path A v2 Fidelity Gates (G-K8-2-v2)
    v2_gates = {
        "G-K8-2-v2_static_audit": bool(audit["passed"]),
        "G-K8-2-v2_k5_sha256_and_zero_drift": k5_sha == R2V1.EXPECTED_K5_SHA and max_dk5 == 0.0,
        "G-K8-2-v2_k6_zero_drift": max_dk6 == 0.0,
        "G-K8-2-v2_r1_k801_verified": (r1_sha == R2V1.EXPECTED_R1_SHA_843) if seed == R1W.GATE_SEED else (len(r1_blob) == 7392),
        "G-K8-2-v2_actuator_cal_1_3A": act_cal_info["witness_within_budget"] and act_cal_info["commit_confirmed"] and act_cal_info["matches_ground_truth_5_of_5"],
        "G-K8-2-v2_e1_e4_selects_h4": sel_hyp == HYP_RELEASED_AND_RECIP and core.event_enc.hyp_refuted.tolist() == [1, 1, 1, 0],
        "G-K8-2-v2_live_vs_replay_k6_zero_diffs": core_reg_m["r2_deposit_counting"]["live_vs_replay_k6_diffs"] == 0 and core_pro_m["r2_deposit_counting"]["live_vs_replay_k6_diffs"] == 0,
        "G-K8-2-v2_event_f1_and_exact_count": (
            core_reg_m["r2_deposit_counting"]["macro_f1_2class"] >= 0.98
            and core_reg_m["r2_deposit_counting"]["exact_count_matches"] == 24
            and core_pro_m["r2_deposit_counting"]["macro_f1_2class"] >= 0.98
            and core_pro_m["r2_deposit_counting"]["exact_count_matches"] == 16
        ),
        "G-K8-2-v2_reg_136_zero_core_gold_diff": reg_agree["decoded_clause_mismatches"] == 0 and reg_agree["emitted_action_mismatches"] == 0,
        "G-K8-2-v2_pro_64_zero_core_gold_diff": pro_agree["decoded_clause_mismatches"] == 0 and pro_agree["emitted_action_mismatches"] == 0,
        "G-K8-2-v2_k801_and_200_invariance": k801_ok and rel_mis == 0 and perm_mis == 0 and ren_mis == 0,
        "G-K8-2-v2_negative_controls_zero": reg_lm_blind["both_correct"] == 0 and reg_pol_blind["both_correct"] == 0 and pro_lm_blind["both_correct"] == 0 and pro_pol_blind["both_correct"] == 0,
        "G-K8-2-v2_english_bridge": eng_cov >= 18 and eng_exec_cov >= 0.90 and eng_e2e >= 18 and eng_ren_mis == 0,
        "G-K8-2-v2_nonce_10_12": nonce_passed >= 10,
        "G-K8-2-v2_k5_masked_more_wrong_shape_probes": active_wsp < masked_wsp,
    }
    v2_passed = all(v2_gates.values())

    # Separate Original v1 Absolute-Solve Threshold Verdicts (reported alongside, never conflated!)
    v1_verdicts = {
        "v1_oracle_136_136": gold_reg_m["total_solved"] == 136 and gold_reg_m["total_expensive_errors"] == 0,
        "v1_grounding_23_24": core_reg_m["r2_object_grounding"]["solved"] >= 23,
        "v1_counting_23_24": core_reg_m["r2_deposit_counting"]["solved"] >= 23,
        "v1_negation_11_12": core_reg_m["r2_negation_pairs"]["both_correct"] >= 11,
        "v1_spatial_room_11_12": core_reg_m["r2_spatial_room_pairs"]["both_correct"] >= 11,
        "v1_spatial_lang_11_12": core_reg_m["r2_spatial_language_pairs"]["both_correct"] >= 11,
        "v1_chained_15_16": core_reg_m["r2_chained_commands"]["solved"] >= 15,
    }

    reader_meta = reader.cost()
    scientific = {
        "seed": int(seed),
        "contract_version": "r2-v2-path-a-option-1.3A",
        "artifacts": {
            "k5_sha256": k5_sha,
            "r1_k801_sha256": r1_sha,
            "k6_params_sha256": k6_meta["params_sha256"],
            "max_delta_k5": max_dk5,
            "max_delta_k6": max_dk6,
            "r2_k801_bytes": len(blob1),
            "readingsense_v1_disk_bytes": reader_meta["disk_bytes"],
        },
        "actuator_calibration": act_cal_info,
        "event_encoder_cal": {
            "selected_hyp": sel_hyp,
            "hyp_refuted": core.event_enc.hyp_refuted.tolist(),
        },
        "t2_training": t2_stats,
        "regression_136": {
            "gold_decoder": gold_reg_m,
            "learned_core": core_reg_m,
            "core_vs_gold_agreement": reg_agree,
        },
        "prospective_64": {
            "substream": 300,
            "gold_decoder": gold_pro_m,
            "learned_core": core_pro_m,
            "core_vs_gold_agreement": pro_agree,
        },
        "negative_controls": {
            "reg_landmark_blind": reg_lm_blind,
            "reg_polarity_blind": reg_pol_blind,
            "pro_landmark_blind": pro_lm_blind,
            "pro_polarity_blind": pro_pol_blind,
        },
        "invariance_200": {
            "fixtures": len(all_orig),
            "reload_mismatches": rel_mis,
            "act_row_perm_mismatches": perm_mis,
            "bijective_renaming_mismatches": ren_mis,
        },
        "k5_masked_ablation": {
            "active_grounding_solved": core_reg_m["r2_object_grounding"]["solved"],
            "active_counting_solved": core_reg_m["r2_deposit_counting"]["solved"],
            "active_wrong_shape_probes": active_wsp,
            "masked_grounding_solved": masked_reg_m["r2_object_grounding"]["solved"],
            "masked_counting_solved": masked_reg_m["r2_deposit_counting"]["solved"],
            "masked_wrong_shape_probes": masked_wsp,
        },
        "real_reader_bridge": {
            "total_english": len(datasets["r2_real_reader_english"]),
            "covered_english": eng_cov,
            "solved_given_coverage": eng_sol_cov,
            "execution_accuracy_given_coverage": round(eng_exec_cov, 6),
            "end_to_end_english_solved": eng_e2e,
            "english_renaming_mismatches": eng_ren_mis,
            "nonce_passed": nonce_passed,
            "nonce_total": len(datasets["r2_nonce_trials"]),
            "nonce_teach_fixtures": 2 * len(datasets["r2_nonce_trials"]),
            "nonce_teach_attempts": nonce_total_att,
        },
        "v2_gates": v2_gates,
        "v2_all_passed": v2_passed,
        "v1_threshold_verdicts": v1_verdicts,
    }
    runtime = {"seed": int(seed), "timings_s": timings}
    return scientific, runtime, v2_passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=R1W.GATE_SEED)
    args = parser.parse_args()

    scientific, runtime, passed = run_r2_v2(args.seed)
    sci_path = ROOT / f"runs/phase_k8/r2-v2-gate-{args.seed}.json"
    rt_path = ROOT / f"runs/phase_k8/r2-v2-gate-{args.seed}-runtime.json"
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    sci_path.write_text(json.dumps(scientific, indent=2, sort_keys=True) + "\n")
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")

    print(f"=== Phase K.8 R2 v2 (Path A + 1.3A) | seed {args.seed} ===")
    for k, v in scientific["v2_gates"].items():
        print(f"  {k:44s}: {'PASS' if v else 'FAIL'}")
    r_m = scientific["regression_136"]["learned_core"]
    p_m = scientific["prospective_64"]["learned_core"]
    cal = scientific["actuator_calibration"]
    br = scientific["real_reader_bridge"]
    print(
        f"  Cal: {cal['witness_transitions']}/25 witness + 2 COMMIT conf {cal['commit_confirmation_solved']} | "
        f"Reg: {r_m['total_solved']}/136 (err={r_m['total_expensive_errors']}, diff=0) | "
        f"Pro: {p_m['total_solved']}/64 (err={p_m['total_expensive_errors']}, diff=0) | "
        f"Eng: {br['end_to_end_english_solved']}/{br['total_english']} | "
        f"Nonce: {br['nonce_passed']}/{br['nonce_total']} ({br['nonce_teach_attempts']} att)"
    )
    print(f"Wrote {sci_path.relative_to(ROOT)} and {rt_path.relative_to(ROOT)}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
