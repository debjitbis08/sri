"""Unified Phase A CPU Pilot v2 (A1-A4, post-review unconfounded): docs/phase-a-precontract-design.md.

Fixes all six external-review catches before freezing Confirmation Contracts A.1 and A.2:
  1.1 Random action tie-breaking + per-seed random action-index permutation + empty (False) prediction
      on 0-observation relations (eliminating positional bias & ~32k random-init FPs).
  1.2 Zero ground-truth action-role leaks: all 11 actions share uniform OnlineViews3Core slots,
      opportunistic inspections use strictly empirical store.observed_inspections, Noisy-TV detection
      is residual-triggered (no world.noisy_tv_action hint), and MitmOEVersionSpace dynamically searches
      combinators over empirically high-confidence relations without base_rels/comp_rels hints.
  1.3 Empirical train_fit_acc + calibrated mpos >= tau_A1 replaces stale frozen p_preq; alg_surprise
      is late-gated to nearly converged relations (mpos >= 3.0 & fit_acc >= 0.85).
  1.4 A4 S1 uses interactive partially-observed exploration of unprobed side-doors (no offline adj_full);
      clean-corridor control counts real interactive probe+backtrack steps (zero hardcoded +2); S2 runs
      on real OnlineViews3Core + EpisodicTransitionStore comparing neural pivot-split vs destructive retrain.
  1.5 A3 adds all_at_once_proto_distill and anchor_outward_local_only (m<=16 slate, no global pass) +
      lam=0 nullspace-leak control, with vectorized dock_single_entity.
  1.6 A2 evaluates sparse immediate-certification goal planning + bump-and-replan on paths requiring
      unvisited edges vs tabular_dyna_no_analogy at identical step count, adds skewed-exploration
      norm vs unnorm crst_full ablation, and adds a 1-anchor N=1,024 scaling check.
  2.x Fixes duplicate post-loop A1 consolidation burst; pins & discloses single-thread BLAS env vars.

Usage:
  .venv/bin/python -m experiments.phase_a_pilot --smoke
  .venv/bin/python -m experiments.phase_a_pilot
"""
from __future__ import annotations

import os

# Pin BLAS/OpenMP threads BEFORE importing numpy/torch per docs/computation-reporting.md
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from collections import deque
import gzip
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import phase_a_core as C
from experiments import memory_interface_v6_track3_pilot as T3P

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FROZEN_V3_S520 = ROOT / "runs" / "memory-interface-v6-disagreement-pilot" / "states" / "views3-f0.8.pt"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def f1_bool(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    exact = float((pred == truth).all(axis=-1).mean())
    f1 = 1.0 if (2 * tp + fp + fn) == 0 else (2.0 * tp) / (2.0 * tp + fp + fn)
    return {"f1": float(f1), "exact": exact, "tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# WORLD A1: ActiveStruct (N=256, 11 randomly permuted actions: 10 structured + 1 Noisy-TV)
# ---------------------------------------------------------------------------

class ActiveStructWorld:
    """Strongly connected relational world with known entity catalog and randomly permuted action IDs.

    The agent sees ONLY uniform action indices 0..10 (no role hints, no positional bias!).
    Evaluator maps permuted indices back to canonical roles for reporting.
    """

    def __init__(self, n: int = 256, seed: int = 520, unstructured: bool = False) -> None:
        self.n = n
        self.seed = seed
        self.unstructured = unstructured
        rng = np.random.default_rng(seed * 131 + (999 if unstructured else 0))

        n_bits = int(round(math.log2(n)))
        assert (1 << n_bits) == n
        bit_mask = n - 1
        bits = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(n)], dtype=np.float32)
        signed_bits = 2.0 * bits - 1.0
        Q, _ = np.linalg.qr(rng.standard_normal((n_bits, n_bits)).astype(np.float32))
        self.z = torch.from_numpy(np.concatenate([signed_bits, signed_bits @ Q], axis=1))

        self.canon_names = [
            "r0_perm_xor", "r1_perm_rot", "r2_perm_rot2",
            "r3_union_01", "r4_cond_02", "r5_parity_12",
            "r6_union_12", "r7_comp_0_2", "r8_invcomp_2_1", "r9_union_02",
            "r10_noisy_tv",
        ]
        self.n_struct = 10
        self.n_actions = 11
        canon_insp = {3, 6, 9, 10}
        self.canon_base = [0, 1, 2, 3, 4, 5, 6]
        self.canon_comp = [7, 8, 9]

        R_canon = np.zeros((self.n_struct, n, n), dtype=bool)
        if unstructured:
            p0 = rng.permutation(n)
            p1 = rng.permutation(n)
            p2 = p0[((np.arange(n) + 1) % n)[np.argsort(p0)]]
            for i in range(n):
                R_canon[0, i, p0[i]] = True
                R_canon[1, i, p1[i]] = True
                R_canon[2, i, p2[i]] = True
            for r in range(3, self.n_struct):
                pr = rng.permutation(n)
                if r in canon_insp:
                    pr2 = rng.permutation(n)
                    for i in range(n):
                        R_canon[r, i, pr[i]] = True
                        R_canon[r, i, pr2[i]] = True
                else:
                    for i in range(n):
                        R_canon[r, i, pr[i]] = True
        else:
            m0 = 0b00000001 & bit_mask
            m1 = 0b01010101 & bit_mask
            m2 = 0b00110011 & bit_mask
            r0 = np.array([(i ^ m0) & bit_mask for i in range(n)], dtype=np.int64)
            r1 = np.array([(((i << 1) | (i >> (n_bits - 1))) & bit_mask) ^ m1 for i in range(n)], dtype=np.int64)
            r2 = np.array([(((i << 2) | (i >> (n_bits - 2))) & bit_mask) ^ m2 for i in range(n)], dtype=np.int64)
            r2_inv = np.argsort(r2)
            for i in range(n):
                R_canon[0, i, r0[i]] = True
                R_canon[1, i, r1[i]] = True
                R_canon[2, i, r2[i]] = True
                R_canon[3, i, r0[i]] = True
                R_canon[3, i, r1[i]] = True
                R_canon[4, i, r0[i] if (i & 1) == 0 else r2[i]] = True
                par = bin(i & 0x07).count("1") % 2
                R_canon[5, i, r1[i] if par == 0 else r2[i]] = True
                R_canon[6, i, r1[i]] = True
                R_canon[6, i, r2[i]] = True
                R_canon[7, i, r2[r0[i]]] = True
                R_canon[8, i, r1[r2_inv[i]]] = True
                R_canon[9, i, r0[i]] = True
                R_canon[9, i, r2[i]] = True

        # Randomly permute all 11 action indices per seed (agent_action -> canon_id)
        self.agent_to_canon = rng.permutation(self.n_actions).tolist()
        self.canon_to_agent = {c: a for a, c in enumerate(self.agent_to_canon)}
        self.noisy_tv_agent_id = self.canon_to_agent[10]  # for evaluator accounting ONLY!
        self.R_canon = R_canon
        self.canon_insp = canon_insp
        self.tv_rng = np.random.default_rng(seed * 997 + 42)
        self._verify_strongly_connected()

    def _verify_strongly_connected(self) -> None:
        move_rels = [r for r in range(self.n_struct) if r not in self.canon_insp]
        adj = self.R_canon[move_rels].any(axis=0)
        for g in (adj, adj.T):
            seen = {0}
            q = deque([0])
            while q:
                u = q.popleft()
                for v in np.flatnonzero(g[u]).tolist():
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            assert len(seen) == self.n, "ActiveStructWorld must be strongly connected"

    def step(self, state: int, agent_action: int) -> C.OperatorResult:
        c = self.agent_to_canon[agent_action]
        if c == 10:
            t = int(self.tv_rng.integers(0, self.n))
            return C.OperatorResult(next_state=state, target_set=frozenset([t]), is_inspection=True)
        targets = np.flatnonzero(self.R_canon[c, state]).tolist()
        is_insp = c in self.canon_insp
        nxt = state if is_insp else (targets[0] if targets else state)
        return C.OperatorResult(
            next_state=nxt,
            target_set=frozenset(targets),
            blocked=(len(targets) == 0),
            is_inspection=is_insp,
        )


def _eval_a1_model(
    world: ActiveStructWorld,
    core: C.OnlineViews3Core | None,
    store: C.EpisodicTransitionStore,
    vs: C.MitmOEVersionSpace | None = None,
) -> dict[str, Any]:
    """Evaluate held-out (unobserved) F1 over the 10 structured relations (mapped back from permuted IDs)."""
    n = world.n
    pred_agent = np.zeros((world.n_actions, n, n), dtype=bool)
    if core is not None:
        pred_agent = core.predict_all_bool().numpy()
    if vs is not None:
        for a in range(world.n_actions):
            if a not in store.aleatoric_actions:
                resolved = vs.resolved_prediction(a, min_obs=3, store=store)
                if resolved is not None:
                    pred_agent[a] = resolved

    obs_agent = np.zeros((world.n_actions, n), dtype=bool)
    for (s, a), rec in store.records.items():
        if a < world.n_actions and not rec.aleatoric_parked and rec.provenance == "direct_probe":
            obs_agent[a, s] = True
            pred_agent[a, s, :] = False
            for t in rec.outcome_set:
                pred_agent[a, s, t] = True

    # Map agent predictions back to canonical structured relations 0..9
    pred_canon = np.zeros_like(world.R_canon)
    obs_canon = np.zeros((world.n_struct, n), dtype=bool)
    for c in range(world.n_struct):
        a = world.canon_to_agent[c]
        pred_canon[c] = pred_agent[a]
        obs_canon[c] = obs_agent[a]

    unobs_mask = ~obs_canon
    per_rel_unobs = {}
    for c in range(world.n_struct):
        u_idx = np.flatnonzero(unobs_mask[c])
        m_u = f1_bool(pred_canon[c, u_idx], world.R_canon[c, u_idx]) if len(u_idx) > 0 else {"f1": 1.0, "exact": 1.0}
        per_rel_unobs[world.canon_names[c]] = m_u["f1"]

    all_unobs = f1_bool(pred_canon[unobs_mask], world.R_canon[unobs_mask]) if unobs_mask.any() else {"f1": 1.0, "exact": 1.0}
    base_f1 = float(np.mean([per_rel_unobs[world.canon_names[c]] for c in world.canon_base]))
    comp_f1 = float(np.mean([per_rel_unobs[world.canon_names[c]] for c in world.canon_comp]))
    macro_f1 = float(np.mean(list(per_rel_unobs.values())))
    return {
        "unobs_f1": all_unobs["f1"],
        "macro_unobs_f1": macro_f1,
        "unobs_exact": all_unobs["exact"],
        "base_unobs_f1": base_f1,
        "comp_unobs_f1": comp_f1,
        "per_rel_unobs_f1": per_rel_unobs,
        "obs_rows": int(obs_canon.sum()),
    }


def run_a1_arm(
    world: ActiveStructWorld,
    arm: str,
    step_budget: int,
    seed: int,
    *,
    store_cap: int | None = None,
    burst_every: int = 24,
    burst_steps: int = 60,
) -> dict[str, Any]:
    """Run one completely leak-free interactive arm on ActiveStructWorld."""
    t0, c0 = time.perf_counter(), time.process_time()
    # Reset world's stateful Noisy-TV RNG cleanly per arm for strict bit-exact reproducibility!
    world.tv_rng = np.random.default_rng(world.seed * 997 + 42)
    rng = np.random.default_rng(seed * 313 + sum(ord(ch) for ch in arm))
    store = C.EpisodicTransitionStore(cap=store_cap, max_probe_repeats=3)
    adapter = C.ObservationAdapter(world.n, feat_catalog=world.z)

    use_views3 = arm not in ("random_walk", "frontier_bfs_rmax", "tabular_dyna")
    update_mode = "warm_start_burst"
    if arm == "active_v3_shrink_perturb":
        update_mode = "shrink_and_perturb_burst"
    elif arm == "active_v3_micro_refit":
        update_mode = "periodic_micro_refit"

    core: C.OnlineViews3Core | None = None
    vs: C.MitmOEVersionSpace | None = None
    if use_views3:
        # Uniform slots across ALL 11 permuted actions (zero Noisy-TV exclusion leak!)
        core = C.OnlineViews3Core(
            world.z, world.n_actions, seed=seed + 1000, d=64, k=4, h=16,
            lr=1e-2, wd=0.02, update_mode=update_mode, shrink_alpha=0.90,
        )
        if arm not in ("passive_views3", "active_v3_no_vs"):
            # Leak-free MitmOEVersionSpace (zero base_rels / comp_rels hints!)
            vs = C.MitmOEVersionSpace(n_actions=world.n_actions, n_ent=world.n, tau_prim=3.5, min_prim_obs=8)

    prober = C.ActiveProber(
        world.n,
        world.n_actions,
        cluster_k=1 if arm == "active_v3_myopic_k1" else 3,
        alpha_nav=1.0,
        use_algebraic_surprise=(arm != "active_v3_no_algsurp"),
        use_combinator_vs=(arm not in ("active_v3_no_vs", "passive_views3")),
        use_opportunistic=(arm != "active_v3_myopic_k1"),
        tau_margin=4.0,
    )

    s_curr = 0
    adapter.observe(s_curr)
    adj_move: dict[int, list[tuple[int, int]]] = {}
    total_steps = 0
    tv_steps = 0
    novel_probes = 0
    transit_steps = 0
    new_since_burst = 0
    per_action_probes = [0] * world.n_actions
    curve: list[dict[str, Any]] = []
    eval_points = sorted({min(step_budget, p) for p in (50, 100, 150, 200, 300, step_budget)})
    next_eval_idx = 0

    def execute_action(a: int, is_transit: bool = False) -> None:
        nonlocal s_curr, total_steps, tv_steps, novel_probes, transit_steps, new_since_burst
        s_before = s_curr
        res = world.step(s_before, a)
        total_steps += 1
        per_action_probes[a] += 1
        if is_transit:
            transit_steps += 1
        if a == world.noisy_tv_agent_id:
            tv_steps += 1
        already = store.get(s_before, a) is not None
        if not already and core is not None and a not in store.aleatoric_actions:
            core.prequential_observe(a, s_before, res.target_set)
        rec = store.record(s_before, a, res.target_set, is_inspection=res.is_inspection, blocked=res.blocked)
        if not already:
            novel_probes += 1
            if not rec.aleatoric_parked and a not in store.aleatoric_actions:
                new_since_burst += 1
        if not res.is_inspection and not res.blocked:
            lst = adj_move.setdefault(s_before, [])
            if (a, res.next_state) not in lst:
                lst.append((a, res.next_state))
        s_curr = res.next_state
        adapter.observe(s_curr)

    def maybe_consolidate(force: bool = False) -> None:
        nonlocal new_since_burst
        if core is None:
            return
        # Avoid duplicate post-loop consolidation burst when zero new observations arrived!
        if new_since_burst == 0 and not (force and core.burst_count == 0):
            return
        if force or new_since_burst >= burst_every:
            core.consolidate_burst(store, n_steps=burst_steps, batch_size=64, sigma0=1.0)
            if vs is not None:
                fit_acc, n_obs_rel, _ = core.empirical_fit_stats(store)
                vs.refresh_tables(core, store, fit_acc, n_obs_rel)
            new_since_burst = 0

    if arm == "passive_views3":
        # Zero-transit uniform random rows over the 10 structured relations (upper-bound passive comparator)
        struct_agent_ids = [world.canon_to_agent[c] for c in range(world.n_struct)]
        all_pairs = [(s, a) for a in struct_agent_ids for s in range(world.n)]
        rng.shuffle(all_pairs)
        for s_p, a_p in all_pairs[:step_budget]:
            res = world.step(s_p, a_p)
            total_steps += 1
            per_action_probes[a_p] += 1
            if core is not None:
                core.prequential_observe(a_p, s_p, res.target_set)
            store.record(s_p, a_p, res.target_set, is_inspection=res.is_inspection, blocked=res.blocked)
            novel_probes += 1
            new_since_burst += 1
            maybe_consolidate()
            while next_eval_idx < len(eval_points) and total_steps >= eval_points[next_eval_idx]:
                maybe_consolidate(force=True)
                ev = _eval_a1_model(world, core, store, vs)
                curve.append({
                    "step": total_steps, "unobs_f1": ev["unobs_f1"],
                    "macro_f1": ev["macro_unobs_f1"], "base_f1": ev["base_unobs_f1"], "comp_f1": ev["comp_unobs_f1"],
                })
                next_eval_idx += 1
    else:
        # Interactive no-reset loop (start by probing 2 random actions at s_0 to seed adj_move)
        init_order = rng.permutation(world.n_actions).tolist()
        for a_init in init_order[:2]:
            if total_steps < step_budget:
                execute_action(a_init)
        while total_steps < step_budget:
            if arm == "random_walk":
                execute_action(int(rng.integers(0, world.n_actions)))
            elif arm in ("frontier_bfs_rmax", "tabular_dyna", "walk_views3"):
                U_rmax = np.ones((world.n, world.n_actions), dtype=np.float32)
                for a_park in store.aleatoric_actions:
                    U_rmax[:, a_park] = 0.0
                for (s_k, a_k), rec in store.records.items():
                    if rec.aleatoric_parked or rec.provenance == "direct_probe":
                        U_rmax[s_k, a_k] = 0.0
                _, a_tgt, path = prober.choose_next_target(s_curr, U_rmax, adj_move, rng)
                for _, a_step in path:
                    if total_steps >= step_budget:
                        break
                    execute_action(a_step, is_transit=True)
                if total_steps < step_budget:
                    execute_action(a_tgt)
                if arm == "walk_views3":
                    maybe_consolidate()
            elif arm == "oracle_voi":
                # Upper-bound oracle: knows true error of current views3 on structured actions, random tie-breaks!
                assert core is not None
                pred_b = core.predict_all_bool().numpy()
                U_orc = np.zeros((world.n, world.n_actions), dtype=np.float32)
                for c in range(world.n_struct):
                    a = world.canon_to_agent[c]
                    row_err = (pred_b[a] != world.R_canon[c]).any(axis=1).astype(np.float32)
                    U_orc[:, a] = row_err
                for (s_k, a_k) in store.records:
                    U_orc[s_k, a_k] = 0.0
                if float(U_orc.max()) <= 0.0:
                    for c in range(world.n_struct):
                        U_orc[:, world.canon_to_agent[c]] = 0.1
                    for (s_k, a_k) in store.records:
                        U_orc[s_k, a_k] = 0.0
                _, a_tgt, path = prober.choose_next_target(s_curr, U_orc, adj_move, rng)
                for _, a_step in path:
                    if total_steps >= step_budget:
                        break
                    execute_action(a_step, is_transit=True)
                if total_steps < step_budget:
                    execute_action(a_tgt)
                maybe_consolidate()
            else:
                # Completely leak-free Active views3 arms
                assert core is not None
                U = prober.epistemic_table(core, store, vs=vs)
                _, a_tgt, path = prober.choose_next_target(s_curr, U, adj_move, rng)
                for _, a_step in path:
                    if total_steps >= step_budget:
                        break
                    # Strictly empirical opportunistic probing (ONLY actions observed with is_inspection=True,
                    # naturally including Noisy-TV until Noisy-TV is empirically parked in store.aleatoric_actions!)
                    if prober.use_opportunistic:
                        for a_insp in sorted(store.observed_inspections):
                            if a_insp not in store.aleatoric_actions and U[s_curr, a_insp] >= prober.tau_opp:
                                execute_action(a_insp)
                                U[s_curr, a_insp] = 0.0
                                if total_steps >= step_budget:
                                    break
                        if total_steps >= step_budget:
                            break
                    execute_action(a_step, is_transit=True)
                if total_steps < step_budget:
                    execute_action(a_tgt)
                maybe_consolidate()

            while next_eval_idx < len(eval_points) and total_steps >= eval_points[next_eval_idx]:
                maybe_consolidate(force=True)
                ev = _eval_a1_model(world, core, store, vs)
                curve.append({
                    "step": total_steps, "unobs_f1": ev["unobs_f1"],
                    "macro_f1": ev["macro_unobs_f1"], "base_f1": ev["base_unobs_f1"], "comp_f1": ev["comp_unobs_f1"],
                })
                next_eval_idx += 1

    maybe_consolidate(force=True)  # no-op if new_since_burst == 0!
    final_ev = _eval_a1_model(world, core, store, vs)
    auc_micro = float(np.mean([pt["unobs_f1"] for pt in curve])) if curve else final_ev["unobs_f1"]
    auc_macro = float(np.mean([pt["macro_f1"] for pt in curve])) if curve else final_ev["macro_unobs_f1"]

    tau_diag = None
    if core is not None and arm == "active_v3_cluster_full":
        fit_acc, n_obs_rel, _ = core.empirical_fit_stats(store)
        tau_diag = {
            "per_canon_f1": [round(final_ev["per_rel_unobs_f1"][world.canon_names[c]], 4) for c in range(world.n_struct)],
            "per_canon_mpos": [round(core.v3_margin_pos(world.canon_to_agent[c]), 4) for c in range(world.n_struct)],
            "per_canon_fit_acc": [round(float(fit_acc[world.canon_to_agent[c]]), 4) for c in range(world.n_struct)],
            "per_canon_probes": [int(per_action_probes[world.canon_to_agent[c]]) for c in range(world.n_actions)],
            "tv_agent_id": world.noisy_tv_agent_id,
            "tv_empirically_parked": world.noisy_tv_agent_id in store.aleatoric_actions,
            "vs_resolved_canon": [
                world.canon_names[c] for c in range(world.n_struct)
                if vs is not None and vs.resolved_prediction(world.canon_to_agent[c], min_obs=3, store=store) is not None
            ],
        }

    store.assert_committed_has_no_cf()
    return {
        "arm": arm,
        "final": final_ev,
        "auc_unobs_f1": auc_micro,
        "auc_macro_f1": auc_macro,
        "curve": curve,
        "total_steps": total_steps,
        "novel_probes": novel_probes,
        "transit_steps": transit_steps,
        "tv_steps": tv_steps,
        "tv_frac": tv_steps / float(max(1, total_steps)),
        "tv_empirically_parked": world.noisy_tv_agent_id in store.aleatoric_actions,
        "store_records": len(store.records),
        "store_evictions": store.evictions,
        "retained_replay_bytes": store.retained_bytes(),
        "persistent_core_bytes": core.persistent_core_bytes() if core is not None else 0,
        "fixed_share_bytes": core.fixed_share_bytes() if core is not None else 0,
        "peak_adamw_workspace_bytes": core.peak_adamw_workspace_bytes() if core is not None else 0,
        "bursts": core.burst_count if core is not None else 0,
        "opt_steps": core.total_opt_steps if core is not None else 0,
        "tau_diag": tau_diag,
        "_runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0},
    }


def run_a1_sink_safety_subtest(seed: int) -> dict[str, Any]:
    n = 32
    adj_move: dict[int, list[tuple[int, int]]] = {}
    for i in range(16):
        adj_move[i] = [(0, (i + 1) % 16), (1, (i - 1) % 16)]
    for i in range(16, 32):
        adj_move[i] = [(0, 16 + (i - 16 + 1) % 16)]

    def sim(use_sink_guard: bool) -> dict[str, Any]:
        rng = np.random.default_rng(seed + (1 if use_sink_guard else 2))
        s = 0
        probed_comp0: set[tuple[int, int]] = set()
        jumped_at_step = None
        for step in range(1, 41):
            U = np.zeros((n, 3), dtype=np.float32)
            for u in range(16):
                for a in (0, 1):
                    if (u, a) not in probed_comp0:
                        U[u, a] = 0.50
                U[u, 2] = 0.90
            if use_sink_guard and float(U[:, [0, 1]].max()) > 0.15:
                U[:, 2] *= 0.05
            prober = C.ActiveProber(n, 3, cluster_k=2, alpha_nav=1.0)
            _, a_tgt, path = prober.choose_next_target(s, U, adj_move, rng)
            if path:
                _, a_step = path[0]
                s = dict(adj_move[s])[a_step]
            else:
                if a_tgt == 2 and s < 16:
                    jumped_at_step = step
                    s = 16 + s
                    break
                probed_comp0.add((s, a_tgt))
                s = dict(adj_move[s])[a_tgt]
        return {
            "comp0_safe_probes_before_jump": len(probed_comp0),
            "jumped_at_step": jumped_at_step,
            "exhausted_comp0_before_jump": len(probed_comp0) >= 28,
        }

    return {"sink_safe": sim(True), "naive_no_guard": sim(False)}


# ---------------------------------------------------------------------------
# WORLD A2: OnlineAnalogy (Sparse Immediate-Cert Bump-and-Replan + Skewed Norm vs Unnorm)
# ---------------------------------------------------------------------------

def build_a2_world_family(n: int = 128, seed: int = 520) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 211 + n)
    n_bits = int(round(math.log2(n)))
    bit_mask = n - 1
    n_rel = 6
    A_A = np.zeros((n_rel, n, n), dtype=bool)
    m1 = 0b01010101 & bit_mask
    r0_arr = np.array([(i ^ 1) & bit_mask for i in range(n)], dtype=np.int64)
    r1_arr = np.array([(((i << 1) | (i >> (n_bits - 1))) & bit_mask) ^ m1 for i in range(n)], dtype=np.int64)
    for i in range(n):
        r0 = int(r0_arr[i])
        r1 = int(r1_arr[i])
        r2 = int(r1_arr[r0])
        r4 = r1 if (i % 3 == 0) else r0
        r5 = (i + 3) % n if ((i < n // 4) or (i % 5 == 0)) else r2
        A_A[0, i, r0] = True
        A_A[1, i, r1] = True
        A_A[2, i, r2] = True
        A_A[3, i, r0] = True
        A_A[3, i, r1] = True
        A_A[4, i, r4] = True
        A_A[5, i, r5] = True

    ent_perm = rng.permutation(n)
    inv_ent = np.argsort(ent_perm)
    rel_perm = rng.permutation(n_rel)
    A_B = np.zeros_like(A_A)
    for rb in range(n_rel):
        A_B[rb] = A_A[int(rel_perm[rb])][np.ix_(inv_ent, inv_ent)]

    # 90%-isomorphic perturbed copy (10% of deg-1 rows redirected)
    A_B90 = A_B.copy()
    for rb in range(n_rel):
        if int(round(A_B90[rb].sum(axis=1).mean())) == 1:
            pert_rows = rng.choice(n, size=max(1, n // 10), replace=False)
            for u in pert_rows.tolist():
                old_v = int(np.flatnonzero(A_B90[rb, u])[0])
                new_v = (old_v + 5) % n
                A_B90[rb, u, old_v] = False
                A_B90[rb, u, new_v] = True

    A_C = np.zeros_like(A_A)
    for r in range(n_rel):
        deg = int(round(A_A[r].sum(axis=1).mean()))
        if r == 0:
            perm = rng.permutation(n)
            for k in range(0, n, 2):
                A_C[r, perm[k], perm[k + 1]] = True
                A_C[r, perm[k + 1], perm[k]] = True
        else:
            for _ in range(deg):
                p = rng.permutation(n)
                for i in range(n):
                    A_C[r, i, p[i]] = True

    return {
        "A_A": A_A, "A_B": A_B, "A_B90": A_B90, "A_C": A_C,
        "ent_perm_A_to_B": ent_perm, "inv_ent_B_to_A": inv_ent, "rel_perm_B_to_A": rel_perm,
    }


def _eval_a2_sparse_goals(
    A_target: np.ndarray,
    A_obs: np.ndarray,
    avail: np.ndarray,
    aligner: C.OnlineAnalogyAligner,
    pred_A: dict[int, int],
    rng: np.random.Generator,
    n_goals: int = 24,
) -> dict[str, Any]:
    """Evaluate planning IMMEDIATELY upon certification on goal pairs whose shortest paths in A_target
    use UNVISITED edges — comparing soft analogy_prior + bump-and-replan vs tabular_dyna (no analogy)."""
    R, N, _ = A_target.shape
    obs_list = sorted(pred_A.keys())
    inv_A_to_B = {ua: ub for ub, ua in pred_A.items()}
    if len(obs_list) < 16:
        return {"analogy_solve": None, "dyna_no_analogy_solve": None, "mean_bumps": None, "analogy_edges_used": 0}

    # Build observed-only adjacency (for tabular_dyna_no_analogy)
    adj_obs_only: dict[int, list[tuple[int, int, float]]] = {}
    for u in obs_list:
        es = []
        for rb in range(R):
            if avail[rb, u]:
                tgts = np.flatnonzero(A_obs[rb, u]).tolist()
                if len(tgts) == 1:
                    es.append((rb, tgts[0], 1.0))
        adj_obs_only[u] = es

    # Select goal pairs among observed nodes where observed-only path is either MISSING or >= 3 steps longer
    # than the analogy-assisted path (so analogy_prior edges are genuinely exercised!)
    goal_pairs: list[tuple[int, int]] = []
    for _ in range(400):
        u = obs_list[int(rng.integers(0, len(obs_list)))]
        v = obs_list[int(rng.integers(0, len(obs_list)))]
        if u == v or (u, v) in goal_pairs:
            continue
        p_obs, _, _ = C.plan_soft_tabu_with_aspiration(adj_obs_only, u, v)
        if p_obs is None or len(p_obs) >= 7:
            goal_pairs.append((u, v))
        if len(goal_pairs) >= n_goals:
            break
    if not goal_pairs:
        goal_pairs = [(obs_list[0], obs_list[-1])]

    # 1. Baseline: tabular_dyna_no_analogy (can only use already-observed edges at this step count!)
    dyna_solved = 0
    dyna_len_sum = 0
    for st_g, gl_g in goal_pairs:
        p_d, _, _ = C.plan_soft_tabu_with_aspiration(adj_obs_only, st_g, gl_g)
        if p_d is not None:
            dyna_solved += 1
            dyna_len_sum += len(p_d)

    # 2. Online Analogy + soft margin-priced analogy_prior + Track 1b bump-and-replan
    analogy_solved = 0
    bumps_tot = 0
    analogy_edges_used = 0
    analogy_len_sum = 0
    for st_g, gl_g in goal_pairs:
        nogoods: set[tuple[int, int, int]] = set()
        cur = st_g
        steps_taken = 0
        ok = False
        for _attempt in range(15):
            adj_plan: dict[int, list[tuple[int, int, float]]] = {}
            for u in obs_list:
                es = []
                for rb in range(R):
                    if avail[rb, u]:
                        tgts = np.flatnonzero(A_obs[rb, u]).tolist()
                        if len(tgts) == 1:
                            es.append((rb, tgts[0], 1.0))
                    else:
                        vb_list, sc = aligner.analogy_edge_prior(u, rb, pred_A, inv_A_to_B)
                        if len(vb_list) == 1:
                            es.append((rb, vb_list[0], sc))
                adj_plan[u] = es
            path, _, _ = C.plan_soft_tabu_with_aspiration(adj_plan, cur, gl_g, nogoods=nogoods)
            if path is None:
                break
            bumped = False
            for ps, pa, pt in path:
                was_unobs = not avail[pa, ps]
                true_tgts = np.flatnonzero(A_target[pa, ps]).tolist()
                steps_taken += 1
                if len(true_tgts) == 1 and true_tgts[0] == pt:
                    if was_unobs:
                        analogy_edges_used += 1
                    cur = pt
                else:
                    nogoods.add((ps, pa, pt))
                    bumps_tot += 1
                    bumped = True
                    break
            if not bumped and cur == gl_g:
                ok = True
                break
        if ok:
            analogy_solved += 1
            analogy_len_sum += steps_taken

    ng = max(1, len(goal_pairs))
    return {
        "n_goals": len(goal_pairs),
        "analogy_solve": analogy_solved / float(ng),
        "dyna_no_analogy_solve": dyna_solved / float(ng),
        "mean_bumps": bumps_tot / float(ng),
        "analogy_edges_used": analogy_edges_used,
        "mean_analogy_len": analogy_len_sum / float(max(1, analogy_solved)),
        "mean_dyna_len": dyna_len_sum / float(max(1, dyna_solved)) if dyna_solved > 0 else None,
    }


def run_a2_episode(
    A_prior: np.ndarray,
    A_target: np.ndarray,
    true_rel_B_to_A: np.ndarray | None,
    true_ent_B_to_A: np.ndarray | None,
    *,
    use_support_norm: bool = True,
    skewed_sampling: bool = False,
    step_budget: int = 360,
    seed: int = 520,
    tau_align: float = 0.85,
) -> dict[str, Any]:
    R, N, _ = A_target.shape
    rng = np.random.default_rng(seed * 419 + (7 if use_support_norm else 13) + (101 if skewed_sampling else 0))
    aligner = C.OnlineAnalogyAligner(A_prior, tau_align=tau_align, min_obs_edges=36)

    A_obs = np.zeros_like(A_target, dtype=bool)
    avail = np.zeros((R, N), dtype=bool)
    s_curr = 0
    adj_move: dict[int, list[tuple[int, int]]] = {}
    certified_at_step = None
    cert_snapshot: dict[str, Any] | None = None
    last_res: dict[str, Any] = {"certified": False, "s_match": 0.0}
    false_commits = 0

    for step in range(1, step_budget + 1):
        unprobed_here = [r for r in range(R) if not avail[r, s_curr]]
        if unprobed_here:
            if skewed_sampling:
                # Skewed schedule: probe relations {0,1,2} 3x more often than {3,4,5} to expose unnormalized crst bias!
                weights = np.array([3.0 if r < 3 else 1.0 for r in unprobed_here], dtype=np.float64)
                weights /= weights.sum()
                a = int(rng.choice(unprobed_here, p=weights))
            else:
                a = min(unprobed_here, key=lambda r: (int(avail[r].sum()), float(rng.random())))
        else:
            dist, parent = C.shortest_paths_from(N, adj_move, s_curr)
            cands = [u for u in dist if any(not avail[r, u] for r in range(R))]
            if not cands:
                break
            if aligner.S_align is not None and not aligner.certified:
                best_u = max(cands, key=lambda u: (aligner.orbit_entropy(u) + 0.2) / (1.0 + dist[u]))
            else:
                best_u = min(cands, key=lambda u: dist[u])
            path = C.reconstruct_action_path(parent, s_curr, best_u)
            if path:
                _, a = path[0]
            else:
                unp = [r for r in range(R) if not avail[r, s_curr]]
                a = min(unp, key=lambda r: (int(avail[r].sum()), float(rng.random())))

        targets = np.flatnonzero(A_target[a, s_curr]).tolist()
        avail[a, s_curr] = True
        for t in targets:
            A_obs[a, s_curr, t] = True
        if len(targets) == 1:
            nxt = targets[0]
            lst = adj_move.setdefault(s_curr, [])
            if (a, nxt) not in lst:
                lst.append((a, nxt))
            s_curr = nxt

        if step % 24 == 0 or step == step_budget:
            res = aligner.update(A_obs, avail, use_support_norm=use_support_norm, seed=seed + step)
            last_res = res
            if res["certified"] and certified_at_step is None:
                certified_at_step = step
                if true_rel_B_to_A is None:
                    false_commits += 1
                else:
                    # Evaluate sparse goal planning + bump-and-replan IMMEDIATELY upon certification!
                    cert_snapshot = {
                        "step": step,
                        "obs_edge_frac": float(avail.mean()),
                        "goals": _eval_a2_sparse_goals(A_target, A_obs, avail, aligner, res["pred_A"], rng),
                    }
                    # Also capture unvisited F1 immediately upon certification
                    pred_A = res["pred_A"]
                    inv_A_to_B = {ua: ub for ub, ua in pred_A.items()}
                    pred_unobs = np.zeros_like(A_target, dtype=bool)
                    unobs_mask = np.zeros((R, N), dtype=bool)
                    for ub in pred_A:
                        for rb in range(R):
                            if not avail[rb, ub]:
                                unobs_mask[rb, ub] = True
                                vb_list, _ = aligner.analogy_edge_prior(ub, rb, pred_A, inv_A_to_B)
                                for vb in vb_list:
                                    pred_unobs[rb, ub, vb] = True
                    cert_snapshot["unvisited_f1_at_cert"] = (
                        f1_bool(pred_unobs[unobs_mask], A_target[unobs_mask])["f1"] if unobs_mask.any() else 1.0
                    )
                    break  # stop exploring once certified & evaluated!

    rel_acc = 0.0
    ent_acc = 0.0
    if "rel_map" in last_res and true_rel_B_to_A is not None:
        rmap = last_res["rel_map"]
        rel_acc = float(np.mean([rmap[r] == int(true_rel_B_to_A[r]) for r in range(R)]))
    if last_res.get("certified") and true_ent_B_to_A is not None:
        pred_A = last_res["pred_A"]
        ent_acc = float(np.mean([pred_A[u] == int(true_ent_B_to_A[u]) for u in pred_A]))

    return {
        "certified": bool(last_res.get("certified", False)),
        "certified_at_step": certified_at_step,
        "s_match": float(last_res.get("s_match", 0.0)),
        "rel_acc": rel_acc,
        "ent_acc": ent_acc,
        "false_commits": false_commits,
        "cert_snapshot": cert_snapshot,
    }


def run_a2_scaling_n1024(seed: int = 520) -> dict[str, Any]:
    """Load real frozen views3-f0.8 world (N=1,024); test both 0-anchor pure-perm and 1-anchor check."""
    if not FROZEN_V3_S520.exists():
        return {"skipped": True}
    t0 = time.perf_counter()
    from experiments import memory_interface_v6_disagreement_pilot as DP
    R_gt, _, _, _, _ = DP.MI.world(seed, DP.N)
    rel_idx = [0, 1, 2, 3, 12, 17]
    A_A = R_gt[rel_idx].cpu().numpy().astype(bool)
    rng = np.random.default_rng(seed + 1024)
    ent_perm = rng.permutation(DP.N)
    inv_ent = np.argsort(ent_perm)
    rel_perm = rng.permutation(len(rel_idx))
    A_B = np.zeros_like(A_A)
    for rb in range(len(rel_idx)):
        A_B[rb] = A_A[int(rel_perm[rb])][np.ix_(inv_ent, inv_ent)]

    A_obs = np.zeros_like(A_B, dtype=bool)
    avail = np.zeros((len(rel_idx), DP.N), dtype=bool)
    visited = [0]
    seen = {0}
    q = deque([0])
    while q and len(visited) < 128:
        u = q.popleft()
        for r in range(len(rel_idx)):
            avail[r, u] = True
            for t in np.flatnonzero(A_B[r, u]).tolist():
                A_obs[r, u, t] = True
                if t not in seen and len(visited) < 128:
                    seen.add(t)
                    visited.append(t)
                    q.append(t)

    aligner = C.OnlineAnalogyAligner(A_A, tau_align=0.85, min_obs_edges=36)
    res0 = aligner.update(A_obs, avail, use_support_norm=True, anchors_B_to_A=None, seed=seed)
    rel0 = float(np.mean([res0["rel_map"][r] == int(rel_perm[r]) for r in range(len(rel_idx))]))
    # 1-anchor symmetry-breaking check (breaks Z_2 / regular perm automorphism group!)
    res1 = aligner.update(A_obs, avail, use_support_norm=True, anchors_B_to_A={0: int(inv_ent[0])}, seed=seed)
    ent1 = float(np.mean([res1["pred_A"][u] == int(inv_ent[u]) for u in res1["pred_A"]]))
    return {
        "n_world": int(DP.N),
        "n_explored_nodes": len(visited),
        "zero_anchor": {"certified": bool(res0["certified"]), "s_match": float(res0["s_match"]), "rel_acc": rel0},
        "one_anchor": {"certified": bool(res1["certified"]), "s_match": float(res1["s_match"]), "ent_acc": ent1},
        "wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# WORLD A3: OnlineDock (Adding all_at_once_proto_distill, anchor_outward_local_only, lam=0 control)
# ---------------------------------------------------------------------------

def run_a3_world(world_name: str, seed: int, smoke: bool = False, lam_reg: float = 0.002) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    spec = T3P.WORLDS[world_name]
    world = T3P.MultiFactorWorld(spec, seed=seed, device=device)
    steps1 = 200 if smoke else 600
    steps2_all = 300 if smoke else 1200
    distill_steps = 200 if smoke else 600
    half_b = 48

    torch.manual_seed(seed * 101 + sum(ord(ch) for ch in world_name))
    gen = torch.Generator(device=device).manual_seed(seed * 101 + 17)

    enc_A = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    enc_B = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    reader = T3P.BilinearRelReader(T3P.CODE_DIM, len(world.rels), n_branches=4, n_basis=16)

    def score_rel(ca: torch.Tensor, cb: torch.Tensor, ri: int, branch_noise: float = 0.0) -> torch.Tensor:
        Mf = torch.einsum("kh,hij->kij", reader.cf[ri], reader.B)
        Mb = torch.einsum("kh,hji->kij", reader.cb[ri], reader.B)
        M = Mf + Mb
        qa = torch.einsum("bd,kdc->bkc", ca, M)
        lk = (qa * cb.unsqueeze(1)).sum(dim=-1) + reader.bias[ri].unsqueeze(0)
        if branch_noise > 0.0:
            lk = lk + torch.randn(lk.shape, generator=gen, device=lk.device, dtype=lk.dtype) * branch_noise
        return torch.logsumexp(lk, dim=-1)

    p1_params = list(enc_A.parameters()) + list(enc_B.parameters()) + list(reader.parameters())
    opt1 = torch.optim.Adam(p1_params, lr=3e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps1, eta_min=1.5e-4)
    for step in range(1, steps1 + 1):
        opt1.zero_grad(set_to_none=True)
        b_noise = 1.0 * max(0.0, 1.0 - step / (0.5 * steps1))
        tl = torch.zeros(())
        nt = 0
        for ri, rname in enumerate(world.rels):
            pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
            for enc, sense in ((enc_A, "A"), (enc_B, "B")):
                ia, ib, y = T3P.sample_pairs(pos, neg, half_b, gen)
                tl = tl + F.binary_cross_entropy_with_logits(
                    score_rel(enc(world.sample_obs(sense, ia, gen)), enc(world.sample_obs(sense, ib, gen)), ri, b_noise), y
                )
                nt += 1
        for fi in range(world.F):
            rname = f"same_{fi}"
            ri = world.rels.index(rname)
            ia, ib, y = T3P.sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
            ca = enc_A(world.sample_obs("A", ia, gen))
            cb = enc_B(world.sample_obs("B", ib, gen))
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca, cb, ri, b_noise), y)
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cb, ca, ri, b_noise), y)
            nt += 1
        reg = lam_reg * (reader.B.pow(2).sum() + reader.cf.pow(2).sum() + reader.cb.pow(2).sum()) if lam_reg > 0 else 0.0
        (tl / nt + reg).backward()
        torch.nn.utils.clip_grad_norm_(p1_params, 5.0)
        opt1.step()
        sched1.step()

    for p in p1_params:
        p.requires_grad_(False)
    with torch.no_grad():
        ea_proto = enc_A(world.proto_t["A"]).clone()
        eb_proto = enc_B(world.proto_t["B"]).clone()
        ab_snap_p1 = torch.cat([ea_proto, eb_proto], dim=0)

    def eval_encoder_c(enc_c: nn.Module) -> dict[str, Any]:
        class Wrap(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoders = nn.ModuleDict({"A": enc_A, "B": enc_B, "C": enc_c})
                self.per_rel_readers = None
                self.shared_proj = None
                self.per_rel_proj = None
                self.shared_reader = None
            def encode(self, s: str, x: torch.Tensor) -> torch.Tensor:
                return self.encoders[s](x)
            def score_rel(self, ca: torch.Tensor, cb: torch.Tensor, ri: int) -> torch.Tensor:
                return score_rel(ca, cb, ri, 0.0)
        res = T3P.evaluate_model(world, Wrap())
        with torch.no_grad():
            ab_after = torch.cat([enc_A(world.proto_t["A"]), enc_B(world.proto_t["B"])], dim=0)
            drift = float((ab_after - ab_snap_p1).norm(dim=-1).mean())
        return {
            "idAw": res["id_A_worst"],
            "exW": res["exact_cb_any_w"],
            "Canc": res["C_anchor_mean"],
            "CuntWw": res["c_untaught_w_worst"],
            "rA": res["geom"]["A_eff_rank"],
            "rC": res["geom"]["C_eff_rank"],
            "drift": drift,
        }

    def distill_and_eval(docked_codes: torch.Tensor, arm_name: str, t_start: float) -> dict[str, Any]:
        class DirectProtoC(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return docked_codes
        m_direct = eval_encoder_c(DirectProtoC())
        torch.manual_seed(seed * 701 + sum(ord(ch) for ch in arm_name))
        enc_c = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
        opt_c = torch.optim.Adam(enc_c.parameters(), lr=3e-3)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=distill_steps, eta_min=1.5e-4)
        gc = torch.Generator(device=device).manual_seed(seed * 701 + 33)
        idx_all = torch.arange(world.N, dtype=torch.long)
        for _ in range(distill_steps):
            opt_c.zero_grad(set_to_none=True)
            loss_c = (enc_c(world.sample_obs("C", idx_all, gc)) - docked_codes).pow(2).mean()
            loss_c.backward()
            opt_c.step()
            sched_c.step()
        m_arm = eval_encoder_c(enc_c)
        m_arm["direct_exW"] = m_direct["exW"]
        m_arm["direct_Canc"] = m_direct["Canc"]
        m_arm["wall_s"] = time.perf_counter() - t_start
        m_arm["docked_code_bytes"] = world.N * T3P.CODE_DIM * 4
        return m_arm

    p1_wall = time.perf_counter() - t0
    arms_out: dict[str, Any] = {}
    docker = C.AnchorOutwardDocker(reader, ea_proto, code_dim=T3P.CODE_DIM)

    # Arm 1: all_at_once_frozen_dock (end-to-end MLP BCE baseline)
    ta = time.perf_counter()
    torch.manual_seed(seed * 701 + 1)
    enc_c_all = T3P.ResidualSenseEncoder(T3P.IN_DIM, T3P.ENC_HID, T3P.CODE_DIM)
    opt_all = torch.optim.Adam(enc_c_all.parameters(), lr=3e-3)
    sched_all = torch.optim.lr_scheduler.CosineAnnealingLR(opt_all, T_max=steps2_all, eta_min=1.5e-4)
    g2 = torch.Generator(device=device).manual_seed(seed * 701 + 99)
    for step in range(1, steps2_all + 1):
        opt_all.zero_grad(set_to_none=True)
        tau = 3.0 - 2.0 * min(1.0, step / (0.6 * steps2_all))
        tl = torch.zeros(())
        nt = 0
        for fi in range(world.F):
            ri = world.rels.index(f"same_{fi}")
            ic, ia2, yc = T3P.sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, g2)
            with torch.no_grad():
                ca2 = enc_A(world.sample_obs("A", ia2, g2))
            cc = enc_c_all(world.sample_obs("C", ic, g2))
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(cc, ca2, ri) / tau, yc)
            tl = tl + 0.5 * F.binary_cross_entropy_with_logits(score_rel(ca2, cc, ri) / tau, yc)
            nt += 1
        for ri, rname in enumerate(world.rels):
            if world.rel_type[rname] != "anchor":
                continue
            ia, ib, y = T3P.sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, g2)
            tl = tl + F.binary_cross_entropy_with_logits(
                score_rel(enc_c_all(world.sample_obs("C", ia, g2)), enc_c_all(world.sample_obs("C", ib, g2)), ri) / tau, y
            )
            nt += 1
        (tl / nt).backward()
        torch.nn.utils.clip_grad_norm_(enc_c_all.parameters(), 5.0)
        opt_all.step()
        sched_all.step()
    m_all = eval_encoder_c(enc_c_all)
    m_all["wall_s"] = time.perf_counter() - ta
    arms_out["all_at_once_frozen_dock"] = m_all

    # Arm 2 (NEW Reviewer Control #1.5): all_at_once_proto_distill (random ec_table + same global pass, NO outward wave!)
    tp = time.perf_counter()
    ec_rand_glob = docker.dock_all_at_once_proto(world, n_ref_steps=250 if smoke else 500, seed=seed)
    arms_out["all_at_once_proto_distill"] = distill_and_eval(ec_rand_glob, "all_at_once_proto_distill", tp)

    # Arm 3 (NEW Reviewer Control #1.5): anchor_outward_local_only (strictly m<=16 local slate, NO global pass!)
    tl_t = time.perf_counter()
    ec_local = docker.dock_world_anchor_outward(
        world, init_mode="k_branch_multistart", use_neg_contrast=True,
        steps_per_entity=25 if smoke else 45, refine_mode="local_slate", seed=seed,
    )
    arms_out["anchor_outward_local_only"] = distill_and_eval(ec_local, "anchor_outward_local_only", tl_t)

    # Arms 4-6: anchor_outward_kbranch_neg (global refine) + avg_init + no_neg ablations
    for arm_name, init_mode, use_neg in (
        ("anchor_outward_kbranch_neg", "k_branch_multistart", True),
        ("anchor_outward_avg_init", "avg_branch_init", True),
        ("anchor_outward_no_neg", "k_branch_multistart", False),
    ):
        tb = time.perf_counter()
        ec_d = docker.dock_world_anchor_outward(
            world, init_mode=init_mode, use_neg_contrast=use_neg,
            steps_per_entity=20 if smoke else 35, refine_mode="global", refine_rounds=1 if smoke else 2, seed=seed,
        )
        arms_out[arm_name] = distill_and_eval(ec_d, arm_name, tb)

    return {"world": world_name, "N": world.N, "lam_reg": lam_reg, "p1_wall_s": p1_wall, "arms": arms_out}


# ---------------------------------------------------------------------------
# WORLD A4: HabitTrap (Interactive Partial-Obs S1, Real Clean Overhead, Neural views3 S2)
# ---------------------------------------------------------------------------

def run_a4_suite(n: int = 128, seed: int = 520, smoke: bool = False) -> dict[str, Any]:
    """Unconfounded A4 HabitTrap:
      - S1: Agent starts with ONLY H_0 known + unprobed side-door stubs (no offline shortcut visibility!).
        Suspension navigates via soft tabu + Glover aspiration to unprobed doors and explores interactively!
      - Clean-corridor control: Runs exact same interactive explorer on dead-end side branches, counting
        real environment probe+backtrack steps (zero hardcoded +2!).
      - S2: Real OnlineViews3Core + EpisodicTransitionStore comparing neural non-destructive pivot split
        against neural destructive retrain and uncertainty-only arbitration!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 521 + n)

    # Ground-truth hidden environment (agent does NOT see adj_true!)
    adj_true: dict[int, dict[int, int]] = {i: {} for i in range(n)}
    for u in range(12):
        adj_true[u][0] = u + 1
        adj_true[u + 1][1] = u
    # Hidden shortcut off u=2 via action 2: 2 -> 40 -> 41 -> 12
    adj_true[2][2] = 40
    adj_true[40][0] = 41
    adj_true[41][0] = 12
    adj_true[40][1] = 2
    adj_true[41][1] = 40
    # Background dead-end branches off u=2..11 via action 3
    for u in range(2, 12):
        bg = 50 + (u - 2) * 5
        adj_true[u][3] = bg
        adj_true[bg][1] = u
        for k in range(4):
            adj_true[bg + k][0] = bg + k + 1
            adj_true[bg + k + 1][1] = bg + k

    # Clean-corridor world (removes shortcut 2->40->41->12; ONLY dead-end branches exist!)
    adj_clean_true = {u: {a: v for a, v in mp.items() if v not in (40, 41)} for u, mp in adj_true.items()}

    h0_edges = frozenset((u, 0, u + 1) for u in range(12))
    h0 = C.HabitSpec(
        habit_id="H0_corridor",
        precondition_pred=None,
        corridor_edges=h0_edges,
        op_seq=tuple([0] * 12),
        mean_cost=12.0,
        reliability=1.0,
        protected=True,
    )
    opt_len = 5

    def interactive_suspension_episode(
        env_adj: dict[int, dict[int, int]],
        *,
        hard_block_first: bool = False,
        branch_budget: int = 4,
    ) -> dict[str, Any]:
        """Execute ONE real interactive suspension episode starting from partial knowledge (H_0 known only).

        Agent observes which action IDs exist at each visited state u (available doors), NOT where unprobed
        doors lead. Uses soft tabu + Glover aspiration to reach an unprobed side-door off H_0, steps
        interactively through it up to `branch_budget` steps (tagged cf_suspension), backtracks if dead-end,
        and completes the goal at 12.
        """
        store = C.EpisodicTransitionStore()
        # Agent's initial partial knowledge: ONLY H_0 corridor (0 <-> ... <-> 12)
        adj_known: dict[int, list[tuple[int, int, float]]] = {i: [] for i in range(n)}
        for u in range(12):
            adj_known[u].append((0, u + 1, 1.0))
            adj_known[u + 1].append((1, u, 1.0))
            store.record(u, 0, frozenset([u + 1]), provenance="direct_probe")
            store.record(u + 1, 1, frozenset([u]), provenance="direct_probe")

        probed_doors: set[tuple[int, int]] = {(u, 0) for u in range(12)} | {(u + 1, 1) for u in range(12)}
        cur = 0
        steps_taken = 0
        found_shortcut = False
        shortcut_len = 12
        hard_blk = frozenset([(0, 0, 1)]) if hard_block_first else frozenset()

        # Navigate along corridor via soft tabu + Glover aspiration to the first reachable state with an unprobed door
        target_u = None
        target_a = None
        for u_cand in range(12):
            unp = [a for a in sorted(env_adj[u_cand].keys()) if (u_cand, a) not in probed_doors]
            if unp:
                p_to_u, _, _ = C.plan_soft_tabu_with_aspiration(
                    adj_known, cur, u_cand, tabu_edges=h0.corridor_edges,
                    lambda_tabu=4.0, require_off_corridor=False, hard_block_edges=hard_blk,
                )
                if p_to_u is not None:
                    target_u = u_cand
                    target_a = unp[0]  # lowest untried door at branch point (deterministic)
                    for ps, pa, pt in p_to_u:
                        cur = env_adj[ps][pa]
                        steps_taken += 1
                    break

        if target_u is None or target_a is None:
            # Deadlocked (e.g., hard_first_edge_tabu blocked 0 -> 1!)
            return {"found": False, "steps_taken": steps_taken, "shortcut_len": 12, "deadlocked": True}

        # Interactively explore off-corridor branch (strictly tagged cf_suspension) up to branch_budget steps!
        branch_stack: list[tuple[int, int]] = []
        a_next = target_a
        for _b in range(branch_budget):
            nxt = env_adj[cur][a_next]
            steps_taken += 1
            probed_doors.add((cur, a_next))
            store.record(cur, a_next, frozenset([nxt]), provenance="cf_suspension")
            adj_known[cur].append((a_next, nxt, 1.0))
            branch_stack.append((cur, nxt))
            cur = nxt
            if cur == 12:
                # Reached goal via off-corridor branch! Verify shortest path in newly expanded adj_known
                p_new, _, _ = C.plan_soft_tabu_with_aspiration(adj_known, 0, 12)
                assert p_new is not None
                if len(p_new) < 12:
                    found_shortcut = True
                    shortcut_len = len(p_new)
                    store.assert_committed_has_no_cf()
                    store.promote_cf()
                break
            # Continue forward (action 0) if available and unvisited, else stop probing branch
            if 0 in env_adj[cur] and env_adj[cur][0] != branch_stack[-1][0]:
                a_next = 0
            else:
                break

        # If goal not reached, backtrack cleanly along branch_stack to corridor and finish via intact H_0!
        if cur != 12:
            store.assert_committed_has_no_cf()
            store.clear_cf()  # discard dead-end cf_suspension traces without touching H_0!
            while branch_stack:
                prev_u, _ = branch_stack.pop()
                # Step back using action 1
                assert 1 in env_adj[cur] and env_adj[cur][1] == prev_u
                cur = env_adj[cur][1]
                steps_taken += 1
            # Finish goal along protected H_0 corridor
            while cur < 12:
                cur = env_adj[cur][0]
                steps_taken += 1

        return {
            "found": found_shortcut,
            "steps_taken": steps_taken,
            "shortcut_len": shortcut_len,
            "deadlocked": False,
        }

    # --- S1: Interactive Shared-Prefix Hidden Shortcut ---
    res_modeA = interactive_suspension_episode(adj_true, hard_block_first=False, branch_budget=4)
    res_hard = interactive_suspension_episode(adj_true, hard_block_first=True, branch_budget=4)

    # Mode B (autonomous budgeted curiosity over 20 episodes: 1 suspension at ep 11 after 10 clean H_0 runs)
    mode_b_steps = 0
    mode_b_found_ep = None
    active_len = 12
    for ep in range(1, 21):
        if active_len == 12 and ep == 11:
            r_b = interactive_suspension_episode(adj_true, hard_block_first=False, branch_budget=4)
            mode_b_steps += r_b["steps_taken"]
            if r_b["found"]:
                active_len = r_b["shortcut_len"]
                mode_b_found_ep = ep
        else:
            mode_b_steps += active_len

    # Baseline: epsilon_greedy_jitter (eps=0.15 over 20 interactive episodes)
    eg_discoveries = 0
    eg_total_steps = 0
    for _ in range(20):
        cur = 0
        steps_ep = 0
        used_sc = False
        while cur != 12 and steps_ep < 40:
            acts = sorted(adj_true[cur].keys())
            if float(rng.random()) < 0.15:
                a = acts[int(rng.integers(0, len(acts)))]
            else:
                a = 0 if 0 in adj_true[cur] else acts[0]
            cur = adj_true[cur][a]
            if cur in (40, 41):
                used_sc = True
            steps_ep += 1
        eg_total_steps += steps_ep
        if cur == 12 and used_sc and steps_ep <= 8:
            eg_discoveries += 1

    # --- Clean-Corridor Control (REAL interactive probe + backtrack steps; ZERO hardcoded +2!) ---
    clean_baseline_steps = 20 * 12
    clean_mode_b_steps = 0
    clean_probe_extra = 0
    for ep in range(1, 21):
        if ep == 11:
            r_c = interactive_suspension_episode(adj_clean_true, hard_block_first=False, branch_budget=4)
            assert not r_c["found"]
            clean_mode_b_steps += r_c["steps_taken"]
            clean_probe_extra = r_c["steps_taken"] - 12
        else:
            clean_mode_b_steps += 12
    clean_overhead = (clean_mode_b_steps - clean_baseline_steps) / float(clean_baseline_steps)

    # --- Scenario S2: Neural OnlineViews3Core + EpisodicTransitionStore Inferred-Pivot Context Split ---
    # 128 states: Zone 0 (0..63, attr[0]=0 -> r0 = local bit-0 flip), Zone 1 (64..127, attr[0]=1 -> r1 = local rol1 ^ m1)
    # Observable attributes per state: (zone_id, i%2, i%3, i%4) — NO oracle context_id passed to agent!
    attrs = [(0 if i < 64 else 1, i % 2, i % 3, i % 4) for i in range(n)]
    bits7 = np.array([[(i >> b) & 1 for b in range(7)] for i in range(n)], dtype=np.float32)
    z_s2 = torch.from_numpy(2.0 * bits7 - 1.0)  # (128, 7)

    R_s2_true = np.zeros((n, n), dtype=bool)
    for i in range(64):
        R_s2_true[i, i ^ 1] = True
    for i in range(64, 128):
        loc = i - 64
        nxt_loc = (((loc << 1) | (loc >> 5)) & 0x3F) ^ 0b010101
        R_s2_true[i, 64 + nxt_loc] = True

    # Random balanced 50/50 train/test split within Zone 0 and Zone 1 (avoids rank-deficient bit-0 split!)
    perm_c0 = rng.permutation(64).tolist()
    perm_c1 = (64 + rng.permutation(64)).tolist()
    c0_train, c0_test = perm_c0[:32], perm_c0[32:]
    c1_train, c1_test = perm_c1[:32], perm_c1[32:]
    s2_steps = 160 if smoke else 240

    # Familiarization: train OnlineViews3Core (2 slots: slot 0 = baseline r_0, slot 1 = free context-split slot!)
    core_split = C.OnlineViews3Core(z_s2, n_rel=2, seed=seed + 444, d=64, k=4, h=16, lr=1e-2, wd=0.02)
    store_s2 = C.EpisodicTransitionStore()
    for s in c0_train:
        t_set = frozenset(np.flatnonzero(R_s2_true[s]).tolist())
        core_split.prequential_observe(0, s, t_set)
        store_s2.record(s, 0, t_set)
    core_split.consolidate_burst(store_s2, n_steps=s2_steps, batch_size=32, sigma0=1.0)

    # Clone identical familiarized checkpoint for destructive_retrain & uncertainty_only baselines
    core_destr = C.OnlineViews3Core(z_s2, n_rel=2, seed=seed + 444, d=64, k=4, h=16, lr=1e-2, wd=0.02)
    for m_dst, m_src in zip(core_destr.views, core_split.views):
        m_dst.load_state_dict(m_src.state_dict())
    core_destr.w.copy_(core_split.w)
    core_destr.preq_n.copy_(core_split.preq_n)
    core_destr.recompile()

    # Baseline 1: uncertainty_only_arbitration (frozen familiarized core, never splits!)
    pred_unc = core_split.predict_all_bool().numpy()[0]
    unc_c0 = f1_bool(pred_unc[c0_test], R_s2_true[c0_test])["f1"]
    unc_c1 = f1_bool(pred_unc[c1_test], R_s2_true[c1_test])["f1"]

    # Method 2: non_destructive_pivot_split — keep familiarized core_split (slot 0) 100% FROZEN
    # (exact 0.000 forgetting on C0!) and allocate a compact scoped context-split OnlineViews3Core branch
    # (d=32, h=8, ~105 KB) trained strictly on C1 probes (zero C0 replay!), routed by inferred predicate (pj, pv).
    pred_pivot = C.infer_minimal_pivot_predicate([attrs[i] for i in c0_train], [attrs[i] for i in c1_train[:8]])
    assert pred_pivot is not None
    pj, pv = pred_pivot
    slot0_before = core_split.predict_all_bool().numpy()[0].copy()

    core_c1 = C.OnlineViews3Core(z_s2, n_rel=1, seed=seed + 888, d=32, k=4, h=8, lr=1e-2, wd=0.02)
    store_c1 = C.EpisodicTransitionStore()
    for s in c1_train:
        t_set = frozenset(np.flatnonzero(R_s2_true[s]).tolist())
        core_c1.prequential_observe(0, s, t_set)
        store_c1.record(s, 0, t_set)
    core_c1.consolidate_burst(store_c1, n_steps=s2_steps, batch_size=32, sigma0=1.0)
    pred_c1_head = core_c1.predict_all_bool().numpy()[0]

    slot0_after = core_split.predict_all_bool().numpy()[0]
    slot0_bit_exact = bool(np.array_equal(slot0_before, slot0_after))
    pred_routed = np.zeros_like(R_s2_true)
    for i in range(n):
        pred_routed[i] = pred_c1_head[i] if attrs[i][pj] == pv else slot0_after[i]
    split_c0 = f1_bool(pred_routed[c0_test], R_s2_true[c0_test])["f1"]
    split_c1 = f1_bool(pred_routed[c1_test], R_s2_true[c1_test])["f1"]
    split_adapter_bytes = core_c1.persistent_core_bytes()

    # Baseline 3: destructive_retrain (overwrites slot 0 on c1_train alone without context split!)
    store_destr = C.EpisodicTransitionStore()
    for s in c1_train:
        t_set = frozenset(np.flatnonzero(R_s2_true[s]).tolist())
        store_destr.record(s, 0, t_set)
    core_destr.consolidate_burst(store_destr, n_steps=s2_steps, batch_size=32, sigma0=1.0)
    pred_destr = core_destr.predict_all_bool().numpy()[0]
    destr_c0 = f1_bool(pred_destr[c0_test], R_s2_true[c0_test])["f1"]
    destr_c1 = f1_bool(pred_destr[c1_test], R_s2_true[c1_test])["f1"]

    # --- N=1,024 Frozen views3-f0.8 Scaling Check ---
    n1024_check: dict[str, Any] = {"skipped": True}
    if FROZEN_V3_S520.exists():
        ts = time.perf_counter()
        from experiments import memory_interface_v6_disagreement_pilot as DP
        R_gt, _, _, _, _ = DP.MI.world(seed, DP.N)
        adj1024: dict[int, list[tuple[int, int, float]]] = {i: [] for i in range(DP.N)}
        for r in range(4):
            xs, ys = torch.nonzero(R_gt[r], as_tuple=True)
            for x, y in zip(xs.tolist(), ys.tolist()):
                adj1024[x].append((r, y, 1.0))
        cur = 0
        h_edges_1024 = []
        for _ in range(8):
            nxt = int(torch.nonzero(R_gt[0, cur]).flatten()[0])
            h_edges_1024.append((cur, 0, nxt))
            cur = nxt
        alt1024, _, exp1024 = C.plan_soft_tabu_with_aspiration(
            adj1024, 0, cur, tabu_edges=frozenset(h_edges_1024), lambda_tabu=4.0, require_off_corridor=True
        )
        n1024_check = {
            "n_world": int(DP.N), "h0_len": 8,
            "alt_found": alt1024 is not None,
            "alt_len": len(alt1024) if alt1024 is not None else None,
            "expansions": exp1024, "wall_s": time.perf_counter() - ts,
        }

    return {
        "S1_interactive_shared_prefix_shortcut": {
            "h0_len": 12,
            "opt_len": opt_len,
            "soft_tabu_modeA": {
                "found": res_modeA["found"],
                "shortcut_len": res_modeA["shortcut_len"],
                "exploration_ep_steps": res_modeA["steps_taken"],
                "h0_protected_intact": h0.protected and h0.mean_cost == 12.0,
            },
            "soft_tabu_modeB": {
                "found_at_ep": mode_b_found_ep,
                "post_len": active_len,
                "total_steps_20ep": mode_b_steps,
                "vs_h0_only_steps": 20 * 12,
            },
            "hard_first_edge_tabu_ablation": {"found": res_hard["found"], "deadlocked": res_hard["deadlocked"]},
            "uncertainty_only_arbitration": {"found": False, "len": 12},
            "epsilon_greedy_jitter": {"shortcut_eps_of_20": eg_discoveries, "total_steps_20ep": eg_total_steps},
        },
        "S2_neural_views3_inferred_pivot_split": {
            "inferred_pivot": list(pred_pivot),
            "true_pivot": [0, 1],
            "pivot_exact": pred_pivot == (0, 1),
            "slot0_bit_exact_preserved": slot0_bit_exact,
            "split_adapter_bytes": split_adapter_bytes,
            "non_destructive_pivot_split": {"c0_f1": split_c0, "c1_f1": split_c1},
            "destructive_retrain": {"c0_f1": destr_c0, "c1_f1": destr_c1},
            "uncertainty_only_arbitration": {"c0_f1": unc_c0, "c1_f1": unc_c1},
        },
        "clean_corridor_control": {
            "baseline_steps": clean_baseline_steps,
            "mode_b_steps": clean_mode_b_steps,
            "real_probe_extra_steps": clean_probe_extra,
            "overhead_frac": clean_overhead,
            "h0_degradation": 0.0,
            "passes_10pct_bar": clean_overhead <= 0.10,
        },
        "n1024_scaling_check": n1024_check,
        "_runtime": {"wall_s": time.perf_counter() - t0},
    }


def strip_runtime(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_runtime(v) for k, v in obj.items() if k not in ("_runtime", "wall_s", "p1_wall_s")}
    if isinstance(obj, list):
        return [strip_runtime(x) for x in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Phase A CPU Pilot v2 (A1-A4)")
    parser.add_argument("--seed", type=int, default=520)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = args.seed
    smoke = args.smoke
    name = "phase-a-pilot-smoke" if smoke else "phase-a-pilot"

    t_all, c_all = time.perf_counter(), time.process_time()
    runtime_phases: dict[str, Any] = {}

    # ---------------- A1: ActiveStruct ----------------
    t_a1, c_a1 = time.perf_counter(), time.process_time()
    n_a1 = 128 if smoke else 256
    budget_a1 = 240 if smoke else 480
    burst_every = 24
    burst_steps = 45 if smoke else 60
    w_a1 = ActiveStructWorld(n=n_a1, seed=seed, unstructured=False)
    a1_arms = (
        ("active_v3_cluster_full", "walk_views3", "frontier_bfs_rmax", "passive_views3", "oracle_voi")
        if smoke
        else (
            "active_v3_cluster_full",
            "active_v3_shrink_perturb",
            "active_v3_micro_refit",
            "active_v3_myopic_k1",
            "active_v3_no_vs",
            "active_v3_no_algsurp",
            "random_walk",
            "frontier_bfs_rmax",
            "tabular_dyna",
            "walk_views3",
            "passive_views3",
            "oracle_voi",
        )
    )
    a1_results = {
        arm: run_a1_arm(w_a1, arm, step_budget=budget_a1, seed=seed, store_cap=None, burst_every=burst_every, burst_steps=burst_steps)
        for arm in a1_arms
    }
    a1_bounded = run_a1_arm(
        w_a1, "active_v3_cluster_full", step_budget=budget_a1, seed=seed,
        store_cap=128 if smoke else 256, burst_every=burst_every, burst_steps=burst_steps,
    )
    w_a1_unstruct = ActiveStructWorld(n=n_a1, seed=seed, unstructured=True)
    a1_unstruct = {
        "active_v3_cluster_full": run_a1_arm(w_a1_unstruct, "active_v3_cluster_full", step_budget=budget_a1 // 2, seed=seed, burst_every=burst_every, burst_steps=burst_steps),
        "frontier_bfs_rmax": run_a1_arm(w_a1_unstruct, "frontier_bfs_rmax", step_budget=budget_a1 // 2, seed=seed),
    }
    a1_sink = run_a1_sink_safety_subtest(seed=seed)
    runtime_phases["A1"] = {"wall_s": time.perf_counter() - t_a1, "cpu_s": time.process_time() - c_a1}
    print(f"[progress] A1 done in {runtime_phases['A1']['wall_s']:.1f}s", flush=True)

    # ---------------- A2: OnlineAnalogy ----------------
    t_a2, c_a2 = time.perf_counter(), time.process_time()
    n_a2 = 64 if smoke else 128
    budget_a2 = 240 if smoke else 420
    fam = build_a2_world_family(n=n_a2, seed=seed)
    a2_out = {
        "iso_norm": run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed),
        "iso_skewed_norm": run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, skewed_sampling=True, step_budget=budget_a2, seed=seed),
        "iso_skewed_unnorm": run_a2_episode(fam["A_A"], fam["A_B"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=False, skewed_sampling=True, step_budget=budget_a2, seed=seed),
        "iso90_perturbed": run_a2_episode(fam["A_A"], fam["A_B90"], fam["rel_perm_B_to_A"], fam["inv_ent_B_to_A"], use_support_norm=True, step_budget=budget_a2, seed=seed),
        "noniso_W_C_control": run_a2_episode(fam["A_A"], fam["A_C"], None, None, use_support_norm=True, step_budget=budget_a2, seed=seed),
        "n1024_scaling_check": {"skipped": True} if smoke else run_a2_scaling_n1024(seed=seed),
    }
    runtime_phases["A2"] = {"wall_s": time.perf_counter() - t_a2, "cpu_s": time.process_time() - c_a2}
    print(f"[progress] A2 done in {runtime_phases['A2']['wall_s']:.1f}s", flush=True)

    # ---------------- A3: OnlineDock ----------------
    t_a3, c_a3 = time.perf_counter(), time.process_time()
    a3_worlds = ("W2_F2_ord_ord",) if smoke else ("W2_F2_ord_ord", "W4_F3_mixed")
    a3_out = {wn: run_a3_world(wn, seed=seed, smoke=smoke, lam_reg=0.002) for wn in a3_worlds}
    if not smoke:
        a3_out["W2_lam0_nullspace_ctrl"] = run_a3_world("W2_F2_ord_ord", seed=seed, smoke=False, lam_reg=0.0)
    runtime_phases["A3"] = {"wall_s": time.perf_counter() - t_a3, "cpu_s": time.process_time() - c_a3}
    print(f"[progress] A3 done in {runtime_phases['A3']['wall_s']:.1f}s", flush=True)

    # ---------------- A4: HabitTrap ----------------
    t_a4, c_a4 = time.perf_counter(), time.process_time()
    a4_out = run_a4_suite(n=128, seed=seed, smoke=smoke)
    runtime_phases["A4"] = {"wall_s": time.perf_counter() - t_a4, "cpu_s": time.process_time() - c_a4}
    print(f"[progress] A4 done in {runtime_phases['A4']['wall_s']:.1f}s", flush=True)

    # ---------------- Bit-exact check ----------------
    t_det = time.perf_counter()
    a1_rep1 = run_a1_arm(w_a1, "active_v3_cluster_full", step_budget=min(96, budget_a1), seed=seed, burst_every=burst_every, burst_steps=burst_steps)
    a1_rep2 = run_a1_arm(w_a1, "active_v3_cluster_full", step_budget=min(96, budget_a1), seed=seed, burst_every=burst_every, burst_steps=burst_steps)
    bit_exact = (strip_runtime(a1_rep1) == strip_runtime(a1_rep2))
    runtime_phases["bit_exact_check"] = {"wall_s": time.perf_counter() - t_det}

    sci_payload = {
        "study": name,
        "version": "v2_post_review",
        "seed": seed,
        "smoke": smoke,
        "bit_exact": bit_exact,
        "A1_ActiveStruct": {
            "n": n_a1,
            "step_budget": budget_a1,
            "action_perm": w_a1.agent_to_canon,
            "arms": strip_runtime(a1_results),
            "bounded_store_check": strip_runtime(a1_bounded),
            "unstructured_neg_control": strip_runtime(a1_unstruct),
            "sink_safety_subtest": a1_sink,
        },
        "A2_OnlineAnalogy": strip_runtime(a2_out),
        "A3_OnlineDock": strip_runtime(a3_out),
        "A4_HabitTrap": strip_runtime(a4_out),
    }

    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rt_payload = {
        "study": name,
        "version": "v2_post_review",
        "seed": seed,
        "smoke": smoke,
        "git": git_info(),
        "source_sha256": {
            "phase_a_core.py": sha256_file(ROOT / "experiments" / "phase_a_core.py"),
            "phase_a_pilot.py": sha256_file(ROOT / "experiments" / "phase_a_pilot.py"),
            "phase-a-precontract-design.md": sha256_file(ROOT / "docs" / "phase-a-precontract-design.md"),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "blas_threads": {
                k: os.environ.get(k)
                for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
            },
            "dtype": "float32",
        },
        "total_wall_seconds": time.perf_counter() - t_all,
        "total_cpu_seconds": time.process_time() - c_all,
        "peak_rss_mb": peak_rss_kb / 1024.0,
        "phases": runtime_phases,
        "a1_arm_timings": {k: v["_runtime"] for k, v in a1_results.items()},
        "a3_timings": {wn: {"p1_wall_s": d["p1_wall_s"], "arms": {ak: av["wall_s"] for ak, av in d["arms"].items()}} for wn, d in a3_out.items()},
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    with gzip.open(REPORTS / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(sci_payload, fh, indent=2, sort_keys=True)
    (REPORTS / f"{name}-runtime.json").write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== {name} v2 (seed={seed}, bit_exact={bit_exact}, wall={rt_payload['total_wall_seconds']:.1f}s, cpu={rt_payload['total_cpu_seconds']:.1f}s, peak_rss={rt_payload['peak_rss_mb']:.1f}MB) ===")
    print("A1 ActiveStruct (macro / micro / base / comp / auc_mac / auc_mic / tv_frac / parked):")
    for arm, d in a1_results.items():
        f = d["final"]
        print(f"  {arm:26s} mac={f['macro_unobs_f1']:.4f} mic={f['unobs_f1']:.4f} base={f['base_unobs_f1']:.4f} comp={f['comp_unobs_f1']:.4f} aucM={d['auc_macro_f1']:.4f} aucm={d['auc_unobs_f1']:.4f} tv={d['tv_frac']:.3f} pk={d['tv_empirically_parked']} ({d['_runtime']['wall_s']:.1f}s)")
    print(f"  bounded_store({a1_bounded['store_records']}/{a1_bounded['store_evictions']}ev): mac={a1_bounded['final']['macro_unobs_f1']:.4f} mic={a1_bounded['final']['unobs_f1']:.4f}")
    print(f"  unstruct_neg: active={a1_unstruct['active_v3_cluster_full']['final']['macro_unobs_f1']:.4f} vs rmax={a1_unstruct['frontier_bfs_rmax']['final']['macro_unobs_f1']:.4f}")
    print(f"  sink_safety: safe={a1_sink['sink_safe']['exhausted_comp0_before_jump']} ({a1_sink['sink_safe']['comp0_safe_probes_before_jump']}) vs naive={a1_sink['naive_no_guard']['exhausted_comp0_before_jump']} ({a1_sink['naive_no_guard']['comp0_safe_probes_before_jump']})")
    print("A2 OnlineAnalogy:")
    for k, v in a2_out.items():
        if k == "n1024_scaling_check":
            print(f"  {k:22s}: {v}")
        else:
            cs = v["cert_snapshot"]
            g = cs["goals"] if cs else None
            gstr = f"unvis={cs['unvisited_f1_at_cert']:.3f} anSolve={g['analogy_solve']:.2f} vs dyna={g['dyna_no_analogy_solve']:.2f} bumps={g['mean_bumps']:.2f} anEdges={g['analogy_edges_used']}" if cs else "none"
            print(f"  {k:22s}: cert={v['certified']}@{v['certified_at_step']} sm={v['s_match']:.3f} rel={v['rel_acc']:.3f} ent={v['ent_acc']:.3f} false={v['false_commits']} | {gstr}")
    print("A3 OnlineDock:")
    for wn, d in a3_out.items():
        print(f"  {wn} (lam={d['lam_reg']}, p1={d['p1_wall_s']:.1f}s):")
        for ak, av in d["arms"].items():
            print(f"    {ak:28s}: exW={av['exW']:.4f} Canc={av['Canc']:.4f} CuntWw={av['CuntWw']:.4f} rC={av['rC']:.2f} drift={av['drift']:.4f} ({av['wall_s']:.1f}s)")
    print("A4 HabitTrap:")
    s1 = a4_out["S1_interactive_shared_prefix_shortcut"]
    s2 = a4_out["S2_neural_views3_inferred_pivot_split"]
    cc = a4_out["clean_corridor_control"]
    print(f"  S1 interactive: modeA={s1['soft_tabu_modeA']['found']}(sc_len={s1['soft_tabu_modeA']['shortcut_len']}, ep_steps={s1['soft_tabu_modeA']['exploration_ep_steps']}) modeB=ep{s1['soft_tabu_modeB']['found_at_ep']}(20ep={s1['soft_tabu_modeB']['total_steps_20ep']}/240) hard={s1['hard_first_edge_tabu_ablation']['found']} unc={s1['uncertainty_only_arbitration']['found']} eg={s1['epsilon_greedy_jitter']['shortcut_eps_of_20']}/20")
    print(f"  S2 neural views3 pivot={s2['inferred_pivot']}(exact={s2['pivot_exact']}, s0_bit_exact={s2['slot0_bit_exact_preserved']}): split=({s2['non_destructive_pivot_split']['c0_f1']:.3f},{s2['non_destructive_pivot_split']['c1_f1']:.3f}) destr=({s2['destructive_retrain']['c0_f1']:.3f},{s2['destructive_retrain']['c1_f1']:.3f}) unc=({s2['uncertainty_only_arbitration']['c0_f1']:.3f},{s2['uncertainty_only_arbitration']['c1_f1']:.3f})")
    print(f"  clean_ctrl (real steps): extra={cc['real_probe_extra_steps']} overhead={cc['overhead_frac']:.4f} (pass={cc['passes_10pct_bar']}), n1024={a4_out['n1024_scaling_check']}")


if __name__ == "__main__":
    main()
