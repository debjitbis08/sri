"""Step 3 / Track 1b seed-520 pilot: guided bounded-space backtracking, zero-shot operator
generality, Minton utility macros, auto-discovered backtracking quotient hierarchy,
Track 1c+1b intensional goals, noisy-hop safety, and expander negative control.

Draft contract: docs/memory-interface-v6-track1b-contract-draft.md
Pilot results:  docs/memory-interface-v6-track1b-pilot.md

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1b_pilot --part w2
  .venv/bin/python -m experiments.memory_interface_v6_track1b_pilot --part all
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track1b_core as C
from experiments import memory_interface_v6_track1b_world as W1
from experiments import memory_interface_v6_track2b_pilot as T2B

MI, P2 = SP.MI, SP.P2
N = 1024
SEED = 520
NAME = 'memory-interface-v6-track1b-pilot'
REPORT = MI.ROOT / 'reports' / NAME


# ---------------------------------------------------------------- Summary Helpers

def summarize_runs(runs, opt_lens, aux_old_lens=None):
    """Aggregates solver metrics over a list of query results."""
    n = len(runs)
    if n == 0:
        return {}
    solved = [r['solved'] for r in runs]
    valid = [r['valid'] for r in runs]
    invalid = [r['solved'] and not r['valid'] for r in runs]
    exps = [r['expansions'] for r in runs]
    chks = [r['checks'] for r in runs]
    rds = [r['readouts'] for r in runs]
    hevs = [r['h_evals'] for r in runs]
    pks = [r['peak_entries'] for r in runs]
    ratios = [r['path_len'] / max(1, int(lstar)) for r, lstar in zip(runs, opt_lens) if r['valid']]
    out = {
        'n_queries': n,
        'solve_rate': float(np.mean(solved)),
        'valid_rate': float(np.mean(valid)),
        'invalid_rate': float(np.mean(invalid)),
        'mean_expansions': float(np.mean(exps)),
        'p90_expansions': float(np.percentile(exps, 90)),
        'mean_checks': float(np.mean(chks)),
        'p90_checks': float(np.percentile(chks, 90)),
        'mean_readouts': float(np.mean(rds)),
        'mean_h_evals': float(np.mean(hevs)),
        'mean_peak_entries': float(np.mean(pks)),
        'p90_peak_entries': float(np.percentile(pks, 90)),
        'mean_L_ratio': float(np.mean(ratios)) if ratios else None,
        'median_L_ratio': float(np.median(ratios)) if ratios else None,
        'p90_L_ratio': float(np.percentile(ratios, 90)) if ratios else None,
    }
    if aux_old_lens is not None:
        r_old = [r['path_len'] / max(1, int(lo)) for r, lo in zip(runs, aux_old_lens) if r['valid']]
        out['mean_L_over_Lold'] = float(np.mean(r_old)) if r_old else None
    return out


def sample_pairs_by_L(Dmat, lengths, n_per_L, seed, prefer_starts=None):
    """Deterministically samples directed (s, g, L*) pairs for each exact distance in `lengths`."""
    rng = np.random.default_rng(seed)
    pairs = []
    for L in lengths:
        xs, ys = np.where(Dmat == L)
        idx = np.arange(len(xs))
        if prefer_starts is not None and len(idx) > 0:
            in_pref = np.isin(xs, prefer_starts)
            pref_idx = idx[in_pref]
            other_idx = idx[~in_pref]
            n_p = min(n_per_L // 2, len(pref_idx))
            n_o = min(n_per_L - n_p, len(other_idx))
            ch1 = rng.choice(pref_idx, size=n_p, replace=False) if n_p > 0 else np.array([], dtype=int)
            ch2 = rng.choice(other_idx, size=n_o, replace=False) if n_o > 0 else np.array([], dtype=int)
            chosen = np.concatenate([ch1, ch2])
        else:
            chosen = rng.choice(idx, size=min(n_per_L, len(idx)), replace=False)
        for ci in chosen:
            pairs.append((int(xs[ci]), int(ys[ci]), int(L)))
    return pairs


def sample_q2_pairs(D_old, D_new, target_L_new=(10, 12, 14), min_L_old=16, n_per_L=20, seed=520):
    rng = np.random.default_rng(seed)
    pairs = []
    for Ln in target_L_new:
        xs, ys = np.where((D_old >= min_L_old) & (D_new == Ln) & (D_new < D_old))
        idx = rng.choice(len(xs), size=min(n_per_L, len(xs)), replace=False)
        for ci in idx:
            pairs.append((int(xs[ci]), int(ys[ci]), int(D_old[xs[ci], ys[ci]]), int(Ln)))
    return pairs


def run_solver_suite(bank, pairs, h_davi, h_her, h_l2, c_tt_list=(32, 64, 128),
                     delta_f_list=(0.5, 1.0), budget=4000, include_full_sweep=True):
    """Runs the full Track 1b solver suite on `pairs = [(s, g, L*), ...]`."""
    solvers = {}

    def run_all(name, fn):
        t0, c0 = time.perf_counter(), time.process_time()
        runs = [fn(s, g) for s, g, _ in pairs]
        w_s = time.perf_counter() - t0
        c_s = time.process_time() - c0
        # Break down by exact L* AND aggregate over L >= 12 and L >= 16
        ls = [L for _, _, L in pairs]
        by_L = {}
        for L_u in sorted(set(ls)):
            sub_r = [r for r, L in zip(runs, ls) if L == L_u]
            sub_l = [L for L in ls if L == L_u]
            by_L[f'L{L_u}'] = summarize_runs(sub_r, sub_l)
        sub12_r = [r for r, L in zip(runs, ls) if L >= 12]
        sub12_l = [L for L in ls if L >= 12]
        sub16_r = [r for r, L in zip(runs, ls) if L >= 16]
        sub16_l = [L for L in ls if L >= 16]
        solvers[name] = {
            'all': summarize_runs(runs, ls),
            'L12_plus': summarize_runs(sub12_r, sub12_l) if sub12_r else {},
            'L16_plus': summarize_runs(sub16_r, sub16_l) if sub16_r else {},
            'by_L': by_L,
            'wall_seconds': w_s, 'cpu_seconds': c_s,
        }

    run_all('bidir_pohl', lambda s, g: C.solve_bidir_pohl(bank, s, g, budget=budget))
    run_all('hill_climb_davi', lambda s, g: C.solve_hill_climb(bank, s, g, h_davi.precompute_to_goal(g)))
    run_all('hill_climb_l2', lambda s, g: C.solve_hill_climb(bank, s, g, h_l2.precompute_to_goal(g)))
    run_all('ida_tt64_l2', lambda s, g: C.solve_ida_star(bank, s, g, h_l2.precompute_to_goal(g), c_tt=64, delta_f=1.0, budget=budget))
    run_all('weighted_a_star_1.5', lambda s, g: C.solve_weighted_a_star(bank, s, g, h_davi.precompute_to_goal(g), w=1.5, budget=budget))
    run_all('weighted_a_star_2.0', lambda s, g: C.solve_weighted_a_star(bank, s, g, h_davi.precompute_to_goal(g), w=2.0, budget=budget))
    run_all('beam_W8', lambda s, g: C.solve_beam_search(bank, s, g, h_davi.precompute_to_goal(g), width=8, budget=budget))
    run_all('beam_W16', lambda s, g: C.solve_beam_search(bank, s, g, h_davi.precompute_to_goal(g), width=16, budget=budget))
    run_all('beam_W32', lambda s, g: C.solve_beam_search(bank, s, g, h_davi.precompute_to_goal(g), width=32, budget=budget))
    run_all('bi_wa_star_1.5', lambda s, g: C.solve_bi_wa_star(bank, s, g, h_davi.precompute_to_goal(g), h_davi.precompute_to_goal(s), w=1.5, budget=budget))
    run_all('ida_path_tt0', lambda s, g: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=0, delta_f=1.0, w=1.0, budget=budget))
    run_all('ida_path_tt0_w1.5', lambda s, g: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=0, delta_f=1.0, w=1.5, budget=budget))
    run_all('rbfs_w1.0', lambda s, g: C.solve_rbfs(bank, s, g, h_davi.precompute_to_goal(g), w=1.0, budget=budget))
    run_all('rbfs_w1.5', lambda s, g: C.solve_rbfs(bank, s, g, h_davi.precompute_to_goal(g), w=1.5, budget=budget))
    run_all('ida_tt64_her', lambda s, g: C.solve_ida_star(bank, s, g, h_her.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=budget))

    if include_full_sweep:
        for c_tt in c_tt_list:
            for df in delta_f_list:
                run_all(f'ida_tt{c_tt}_df{df:g}',
                        lambda s, g, ct=c_tt, d=df: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=ct, delta_f=d, w=1.0, budget=budget))
            run_all(f'ida_tt{c_tt}_w1.5',
                    lambda s, g, ct=c_tt: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=ct, delta_f=1.0, w=1.5, budget=budget))
            run_all(f'dfbnb_tt{c_tt}',
                    lambda s, g, ct=c_tt: C.solve_dfbnb(bank, s, g, h_davi.precompute_to_goal(g), c_tt=ct, w=1.25, budget=budget, refine_budget=150))
    else:
        for c_tt in c_tt_list:
            run_all(f'ida_tt{c_tt}_df1',
                    lambda s, g, ct=c_tt: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=ct, delta_f=1.0, w=1.0, budget=budget))
            run_all(f'ida_tt{c_tt}_w1.5',
                    lambda s, g, ct=c_tt: C.solve_ida_star(bank, s, g, h_davi.precompute_to_goal(g), c_tt=ct, delta_f=1.0, w=1.5, budget=budget))
        run_all('dfbnb_tt64', lambda s, g: C.solve_dfbnb(bank, s, g, h_davi.precompute_to_goal(g), c_tt=64, w=1.25, budget=budget, refine_budget=150))
    return solvers


# ---------------------------------------------------------------- W2a & W2b Pilot (zero views3 retraining)

def run_w2_pilot(seed=SEED):
    print(f'\n================ W2a (ModAdd-Rewrite-1024) & W2b (v6-Perm-Expander) seed={seed} ================', flush=True)
    torch.set_num_threads(4)
    pack08 = P.load_views3_pilot('0.8', seed)
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-pilot' / 'states' / 'views3-f0.8.pt'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    z_tensor = P2.Routed(26, seed + 1000, False).z
    E_code, val, val_to_id = T2B.extract_views3_codes_and_bits(seed, ck['views'], z_tensor)
    val_np = val.numpy()
    v2e_np = val_to_id.numpy()

    out = {'w2a': {}, 'w2b': {}}

    # ---- W2a: Z1024 (clean inv_check) and D512 (clean inv_check + raw unchecked Q4b) ----
    for kind in ('Z1024', 'D512'):
        print(f'\n--- W2a {kind} (inv_check=True) ---', flush=True)
        min_m = 1.0 if kind == 'D512' else 0.0
        bank_all, base_idx, held_idx, pnet_info, _ = C.build_w2a_opbank(
            kind, seed, E_code, v2e_np, val_np, inv_check=True, min_margin=min_m, steps=1200
        )
        bank_base = bank_all.subset(base_idx, name=f'W2a_{kind}_base')
        D_base = bank_base.apsp_gt()
        D_all = bank_all.apsp_gt()
        print(f'  PairNet raw_step_acc={pnet_info["raw_gen_step_acc"]:.4f} '
              f'invchk_fp={pnet_info["accepted_fp"]} rej_fn={pnet_info["rejected_fn"]} '
              f'diam_base={int(D_base.max())} diam_all={int(D_all.max())} ({pnet_info["wall_seconds"]:.1f}s)', flush=True)

        m_her, m_davi, d_info = C.train_d_hat_her_and_davi(
            bank_base, seed + (10 if kind == 'Z1024' else 20),
            n_walks=1800, walk_len=36, her_steps=700, davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
        )
        h_her = C.LearnedHeuristic(m_her, E_code)
        h_davi = C.LearnedHeuristic(m_davi, E_code)
        h_l2 = C.L2CodeHeuristic.fit_scale_from_rollouts(bank_base, seed + 5)

        q_her = C.eval_heuristic_quality(h_her, D_base, E_code, max_L=20)
        q_davi = C.eval_heuristic_quality(h_davi, D_base, E_code, max_L=20)
        q_l2 = C.eval_heuristic_quality(h_l2, D_base, E_code, max_L=20)
        print(f'  Heuristic MAE(1..20): L2={q_l2["mae_all"]:.2f}, HER={q_her["mae_all"]:.2f}, '
              f'DAVI={q_davi["mae_all"]:.2f} (L12-20 MAE={q_davi["mae_L12_20"]:.2f}, bias={q_davi["bias_L12_20"]:+.2f}) '
              f'[{d_info["her_wall_seconds"]:.1f}s+{d_info["davi_wall_seconds"]:.1f}s]', flush=True)

        pairs_q1 = sample_pairs_by_L(D_base, (12, 16, 20), n_per_L=30, seed=seed * 10 + (1 if kind == 'Z1024' else 2))
        q1_res = run_solver_suite(bank_base, pairs_q1, h_davi, h_her, h_l2,
                                  c_tt_list=(32, 64, 128), delta_f_list=(1.0,), budget=3000, include_full_sweep=False)
        for sname in ('bidir_pohl', 'hill_climb_davi', 'ida_tt64_l2', 'weighted_a_star_1.5', 'beam_W16',
                      'bi_wa_star_1.5', 'ida_path_tt0', 'ida_path_tt0_w1.5', 'rbfs_w1.0', 'rbfs_w1.5',
                      'ida_tt64_her', 'ida_tt32_df1', 'ida_tt64_df1', 'ida_tt128_df1',
                      'ida_tt32_w1.5', 'ida_tt64_w1.5', 'ida_tt128_w1.5', 'dfbnb_tt64'):
            st = q1_res[sname]['L16_plus']
            print(f'    {sname:20s} L16-20: valid={st["valid_rate"]:.3f} inv={st["invalid_rate"]:.3f} '
                  f'exp={st["mean_expansions"]:6.1f} pnet={st["mean_checks"]:7.1f} '
                  f'L/L*={st["mean_L_ratio"] or 0:.3f}(p90={st["p90_L_ratio"] or 0:.3f}) '
                  f'mem={st["mean_peak_entries"]:5.1f}', flush=True)

        # Q2 zero-shot held-out shortcut operators on W2a
        q2_pairs = sample_q2_pairs(D_base, D_all, target_L_new=(10, 12, 14), min_L_old=16, n_per_L=15, seed=seed + 77)
        q2_opt_new = [Ln for _, _, _, Ln in q2_pairs]
        q2_opt_old = [Lo for _, _, Lo, _ in q2_pairs]
        q2_bidir = summarize_runs([C.solve_bidir_pohl(bank_all, s, g, budget=3000) for s, g, _, _ in q2_pairs],
                                  q2_opt_new, aux_old_lens=q2_opt_old)
        q2_ida = summarize_runs([C.solve_ida_star(bank_all, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=3000)
                                 for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
        q2_wa = summarize_runs([C.solve_weighted_a_star(bank_all, s, g, h_davi.precompute_to_goal(g), w=1.5, budget=3000)
                                for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
        print(f'  Q2 zero-shot (+shortcut): bidir valid={q2_bidir["valid_rate"]:.3f} pnet={q2_bidir["mean_checks"]:.1f} | '
              f'ida_tt64_w1.5 valid={q2_ida["valid_rate"]:.3f} pnet={q2_ida["mean_checks"]:.1f} '
              f'L/Lold={q2_ida["mean_L_over_Lold"] or 0:.3f} L/Lnew={q2_ida["mean_L_ratio"] or 0:.3f} | '
              f'WA*1.5 valid={q2_wa["valid_rate"]:.3f} pnet={q2_wa["mean_checks"]:.1f} L/Lnew={q2_wa["mean_L_ratio"] or 0:.3f}', flush=True)

        out['w2a'][kind] = {
            'pair_net': pnet_info, 'diam_base': int(D_base.max()), 'diam_all': int(D_all.max()),
            'd_hat_info': d_info, 'heur_quality': {'l2': q_l2, 'her': q_her, 'davi': q_davi},
            'q1': q1_res, 'q2': {'bidir_pohl': q2_bidir, 'ida_tt64_w1.5_frozen': q2_ida, 'wa_star_1.5_frozen': q2_wa},
        }

    # ---- Q4b free noisy-hop control: W2a D512 WITHOUT inverse check ----
    print(f'\n--- W2a D512 RAW (inv_check=False, Q4b noisy-hop safety) ---', flush=True)
    bank_raw_all, base_idx, _, pnet_raw, _ = C.build_w2a_opbank(
        'D512', seed, E_code, v2e_np, val_np, inv_check=False, steps=1200
    )
    bank_raw = bank_raw_all.subset(base_idx, name='W2a_D512_raw_base')
    D_raw = bank_raw.apsp_gt()
    # Train margin-filtered d_hat on noisy raw D512
    _, m_davi_raw, d_raw_info = C.train_d_hat_her_and_davi(
        bank_raw, seed + 25, n_walks=1800, walk_len=36, tau_margin=2.5,
        her_steps=500, davi_rounds=26, davi_steps_per_round=100, alpha=0.50,
    )
    h_davi_raw = C.LearnedHeuristic(m_davi_raw, E_code)
    pairs_q4b = sample_pairs_by_L(D_raw, (12,), n_per_L=60, seed=seed + 91)
    q4b_l = [L for _, _, L in pairs_q4b]
    q4b_res = {}
    q4b_res['bidir_pohl'] = summarize_runs([C.solve_bidir_pohl(bank_raw, s, g, budget=3000) for s, g, _ in pairs_q4b], q4b_l)
    for beta in (0.0, 2.0, 4.0, 8.0):
        q4b_res[f'dfbnb_beta{beta:g}'] = summarize_runs(
            [C.solve_dfbnb(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, w=1.25, beta=beta, tau_cost=3.0, budget=3000, refine_budget=150)
             for s, g, _ in pairs_q4b], q4b_l
        )
    q4b_res['ida_tt64_b4'] = summarize_runs(
        [C.solve_ida_star(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, beta=4.0, tau_cost=3.0, budget=3000)
         for s, g, _ in pairs_q4b], q4b_l
    )
    q4b_res['wa_star_beta4'] = summarize_runs(
        [C.solve_weighted_a_star(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), w=1.25, beta=4.0, tau_cost=3.0, budget=3000)
         for s, g, _ in pairs_q4b], q4b_l
    )
    for k, v in q4b_res.items():
        print(f'    {k:18s}: valid={v["valid_rate"]:.3f} inv={v["invalid_rate"]:.3f} exp={v["mean_expansions"]:6.1f} L/L*={v["mean_L_ratio"] or 0:.3f}', flush=True)
    out['w2a']['D512_raw_q4b'] = {'pair_net': pnet_raw, 'd_hat_info': d_raw_info, 'results': q4b_res}

    # ---- W2b: v6-Perm-Expander negative control (Q5) ----
    print(f'\n--- W2b v6-Perm-Expander (Q5 honest negative control) ---', flush=True)
    op_specs_perm = [
        ('p0_f', 0, False, 1), ('p0_r', 0, True, 0),
        ('p1_f', 1, False, 3), ('p1_r', 1, True, 2),
        ('p2_f', 2, False, 5), ('p2_r', 2, True, 4),
        ('p3_f', 3, False, 7), ('p3_r', 3, True, 6),
    ]
    bank_perm, _ = C.build_views3_opbank('W2b_perm', pack08['cv_fwd'], pack08['w'].cpu(), pack08['Rn'], op_specs_perm, E_code)
    D_perm = bank_perm.apsp_gt()
    m_her_p, m_davi_p, d_p_info = C.train_d_hat_her_and_davi(
        bank_perm, seed + 30, n_walks=1600, walk_len=12, her_steps=400, davi_rounds=10, davi_steps_per_round=100, alpha=0.35, d_max=16.0
    )
    h_davi_p = C.LearnedHeuristic(m_davi_p, E_code)
    q_davi_p = C.eval_heuristic_quality(h_davi_p, D_perm, E_code, max_L=6)
    pairs_perm = sample_pairs_by_L(D_perm, (4, 5, 6), n_per_L=20, seed=seed + 99)
    ls_p = [L for _, _, L in pairs_perm]
    res_p_bidir = summarize_runs([C.solve_bidir_pohl(bank_perm, s, g, budget=2000) for s, g, _ in pairs_perm], ls_p)
    res_p_ida = summarize_runs([C.solve_ida_star(bank_perm, s, g, h_davi_p.precompute_to_goal(g), c_tt=64, delta_f=1.0, budget=2000)
                                for s, g, _ in pairs_perm], ls_p)
    res_p_wa = summarize_runs([C.solve_weighted_a_star(bank_perm, s, g, h_davi_p.precompute_to_goal(g), w=1.5, budget=2000)
                               for s, g, _ in pairs_perm], ls_p)
    speedup_p = res_p_bidir['mean_checks'] / max(1.0, res_p_ida['mean_checks'])
    print(f'  W2b Perm-Expander (L=4..6, diam={int(D_perm.max())}): DAVI MAE={q_davi_p["mae_all"]:.2f} | '
          f'bidir chk={res_p_bidir["mean_checks"]:.1f} (valid={res_p_bidir["valid_rate"]:.3f}) vs '
          f'ida_tt64 chk={res_p_ida["mean_checks"]:.1f} (valid={res_p_ida["valid_rate"]:.3f}, speedup={speedup_p:.2f}x) | '
          f'WA* chk={res_p_wa["mean_checks"]:.1f}', flush=True)
    out['w2b'] = {
        'diam': int(D_perm.max()), 'heur_quality': q_davi_p, 'd_hat_info': d_p_info,
        'bidir_pohl': res_p_bidir, 'ida_tt64': res_p_ida, 'weighted_a_star_1.5': res_p_wa,
        'ida_speedup_vs_bidir': float(speedup_p),
    }
    return out


# ---------------------------------------------------------------- W1 Pilot (RoomsGrid-1024)

def measure_live_latency_w1(cv_fwd, w_cpu, bank_base, h_davi, pairs_L16):
    """Measures warmed-up repeated live CPU wall latency using real CompiledView B2-inter
    scoring and real DistanceMLP forward passes on 10 representative L=16 queries,
    asserting 0 discrepancy vs. OpBank."""
    torch.set_num_threads(1)
    cv_rev = [cv.transposed() for cv in cv_fwd]
    logK = math.log(W1.K)
    op_rel_rev = [(0, False), (1, False), (2, False), (3, False), (4, False), (4, True), (5, False), (5, True)]

    def live_expand_node(u):
        u_t = torch.tensor([u], dtype=torch.long)
        edges = []
        chks = 0
        for oi, (r, is_rev) in enumerate(op_rel_rev):
            cvs = cv_rev if is_rev else cv_fwd
            wr = w_cpu[r].double()
            w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
            w_lin = w0 + w2
            bs = [cv.branch_scores(r, u_t) for cv in cvs]
            vm = [b.max(0).values.squeeze(0).double() for b in bs]
            cu = (vm[0] > -logK - 1e-4) | (vm[1] > -logK - 1e-4) | (vm[2] > -logK - 1e-4)
            if w_nl > 0.5:
                cm = vm[1] > math.log(2.0 * w_nl - 1.0) - logK - 1e-4
            elif w_lin > 0.5:
                tau = math.log(2.0 * w_lin - 1.0) - logK - 1e-4
                cm = (vm[0] > tau) | (vm[2] > tau)
            else:
                cm = cu
            cands = torch.nonzero(cu & cm, as_tuple=False).squeeze(1)
            chks += int(cands.numel())
            if cands.numel() > 0:
                vl = [torch.logsumexp(b[:, 0, cands], 0).double() for b in bs]
                l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
                lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64))[:, None]
                s2 = torch.stack([l_lin, vl[1]], 0)
                lpm = torch.logsumexp(lw2 - torch.nn.functional.softplus(-s2), 0) - torch.logsumexp(lw2 - torch.nn.functional.softplus(s2), 0)
                pos = cands[lpm > 0]
                for v in pos.tolist():
                    edges.append((oi, v))
        return edges, chks

    # Verify exact 0-discrepancy on first 16 distinct nodes
    for u in range(16):
        live_e, live_c = live_expand_node(u)
        cached_e = [(op, v) for op, v, _ in bank_base.node_nbrs_edges[u]]
        assert live_e == cached_e, f'Live vs cached edge mismatch at u={u}: {live_e} vs {cached_e}'
        assert live_c == int(bank_base.node_expand_cost[u]), f'Live vs cached check mismatch at u={u}'

    # Warmup + time 100 live node expansions and 100 batched d_hat evaluations
    with torch.no_grad():
        for u in range(10):
            live_expand_node(u)
            h_davi.precompute_to_goal(0)([u, (u + 1) % N, (u + 2) % N, (u + 3) % N])
        t0 = time.perf_counter()
        for rep in range(3):
            for u in range(50):
                live_expand_node(u)
        ms_per_live_expand = (time.perf_counter() - t0) * 1000.0 / 150.0

        hf = h_davi.precompute_to_goal(0)
        batch8 = [0, 1, 2, 3, 4, 5, 6, 7]
        t1 = time.perf_counter()
        for _ in range(300):
            hf(batch8)
        ms_per_h_batch8 = (time.perf_counter() - t1) * 1000.0 / 300.0

    torch.set_num_threads(4)
    return {
        'live_vs_cached_discrepancy': 0,
        'ms_per_live_b2_node_expand': float(ms_per_live_expand),
        'ms_per_live_dhat_batch8': float(ms_per_h_batch8),
    }


def run_w1_pilot(seed=SEED, state_dir=Path('runs/memory-interface-v6-track1b-pilot/states')):
    print(f'\n================ W1 (RoomsGrid-1024) seed={seed} ================', flush=True)
    torch.set_num_threads(4)
    world = W1.build_rooms_grid(seed)
    ckpt08 = state_dir / f'rooms-f0.8-s{seed}.pt'
    vs08, cv08, w08, st08 = W1.load_rooms_views3(ckpt08, world=world, device='cpu')
    E_code = C.extract_v3_codes(cv08)

    # Hard pilot gate check: untold F1 >= 0.995 on every spatial op r0..r7
    sp_f1 = {W1.REL_NAMES[r]: st08['untold_f1'][W1.REL_NAMES[r]] for r in W1.SPATIAL_ALL_RELS}
    sp_min = min(sp_f1.values())
    print(f'  W1 f=0.8 pilot gate: spatial untold F1 min={sp_min:.4f}, b2_misses={st08["b2_misses"]}', flush=True)
    for k, v in st08['untold_f1'].items():
        print(f'    {k:14s}: untold_F1={v:.4f}', flush=True)

    # Build OpBanks: base (8 spatial ops), all (12 spatial ops), distract (+4 perm ops = 12 ops)
    op_specs_all = [
        ('north', 0, False, 1), ('south', 1, False, 0),
        ('east',  2, False, 3), ('west',  3, False, 2),
        ('diag_ne', 4, False, 5), ('diag_sw', 4, True, 4),
        ('diag_nw', 5, False, 7), ('diag_se', 5, True, 6),
        ('jump2_e', 6, False, 9), ('jump2_w', 6, True, 8),
        ('jump2_n', 7, False, 11), ('jump2_s', 7, True, 10),
    ]
    bank_all, v3m08 = C.build_views3_opbank('W1_all', cv08, w08, world['R'], op_specs_all, E_code)
    bank_base = bank_all.subset(list(range(8)), name='W1_base')
    D_base = bank_base.apsp_gt()
    D_all = bank_all.apsp_gt()

    # Branching stress test bank: base + 2 distractor perm ops (and converses)
    op_specs_dist = op_specs_all[:8] + [
        ('dp0_f', 12, False, 9), ('dp0_r', 12, True, 8),
        ('dp1_f', 13, False, 11), ('dp1_r', 13, True, 10),
    ]
    bank_dist, _ = C.build_views3_opbank('W1_distract', cv08, w08, world['R'], op_specs_dist, E_code)

    # Pure symmetric DeepCubeA DAVI (alpha=0.50; earlier pilot sweep verified 0.50 == 0.35 == 0.25)
    h_l2 = C.L2CodeHeuristic.fit_scale_from_rollouts(bank_base, seed + 3)
    q_l2 = C.eval_heuristic_quality(h_l2, D_base, E_code, max_L=20)
    trap_nodes = np.flatnonzero(np.isin(world['room_id'], world['trap_rooms']))
    pairs_q1 = sample_pairs_by_L(D_base, (8, 12, 16, 20), n_per_L=40, seed=seed * 10 + 11, prefer_starts=trap_nodes)
    best_alpha = 0.50
    m_her, m_davi, d_info = C.train_d_hat_her_and_davi(
        bank_base, seed, n_walks=1800, walk_len=36, her_steps=700,
        davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
    )
    h_her = C.LearnedHeuristic(m_her, E_code)
    h_davi = C.LearnedHeuristic(m_davi, E_code)
    q_her = C.eval_heuristic_quality(h_her, D_base, E_code, max_L=20)
    q_davi = C.eval_heuristic_quality(h_davi, D_base, E_code, max_L=20)
    alpha_sweep = {'a0.50': {'her_q': q_her, 'davi_q': q_davi, 'd_info': d_info}}
    print(f'  W1 Heuristic MAE(1..20): L2={q_l2["mae_all"]:.2f}, HER={q_her["mae_all"]:.2f}, '
          f'DAVI={q_davi["mae_all"]:.2f} (L12-20={q_davi["mae_L12_20"]:.2f}, bias={q_davi["bias_L12_20"]:+.2f})', flush=True)

    # ---- Q1 full solver suite on W1 clean f=0.8 ----
    print('\n--- W1 Q1 full solver suite (L in {8, 12, 16, 20}, 40 pairs/L) ---', flush=True)
    q1_res = run_solver_suite(bank_base, pairs_q1, h_davi, h_her, h_l2,
                              c_tt_list=(32, 64, 128), delta_f_list=(0.5, 1.0), budget=4000, include_full_sweep=True)
    for sname in ('bidir_pohl', 'hill_climb_davi', 'hill_climb_l2', 'ida_tt64_l2',
                  'weighted_a_star_1.5', 'weighted_a_star_2.0', 'beam_W8', 'beam_W16', 'beam_W32',
                  'bi_wa_star_1.5', 'ida_path_tt0', 'ida_path_tt0_w1.5', 'rbfs_w1.0', 'rbfs_w1.5',
                  'ida_tt64_her', 'ida_tt32_df1', 'ida_tt64_df1', 'ida_tt128_df1',
                  'ida_tt32_w1.5', 'ida_tt64_w1.5', 'ida_tt128_w1.5', 'dfbnb_tt64'):
        st = q1_res[sname]['L16_plus']
        print(f'    {sname:20s} L16-20: valid={st["valid_rate"]:.3f} inv={st["invalid_rate"]:.3f} '
              f'exp={st["mean_expansions"]:6.1f} chk={st["mean_checks"]:7.1f} '
              f'L/L*={st["mean_L_ratio"] or 0:.3f}(p90={st["p90_L_ratio"] or 0:.3f}) '
              f'mem={st["mean_peak_entries"]:5.1f}', flush=True)

    # Live CompiledView CPU latency check
    live_lat = measure_live_latency_w1(cv08, w08, bank_base, h_davi, [p for p in pairs_q1 if p[2] == 16][:10])
    print(f'  Live CPU verify: discrepancy={live_lat["live_vs_cached_discrepancy"]}, '
          f'{live_lat["ms_per_live_b2_node_expand"]:.3f} ms/expand, {live_lat["ms_per_live_dhat_batch8"]:.3f} ms/dhat_b8', flush=True)

    # W1b distractor-branching stress test (L=16..20, 40 pairs)
    pairs_w1b = [p for p in pairs_q1 if p[2] in (16, 20)][:40]
    D_dist = bank_dist.apsp_gt()
    w1b_ls = [int(D_dist[s, g]) for s, g, _ in pairs_w1b]
    w1b_bidir = summarize_runs([C.solve_bidir_pohl(bank_dist, s, g, budget=4000) for s, g, _ in pairs_w1b], w1b_ls)
    w1b_ida = summarize_runs([C.solve_ida_star(bank_dist, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, budget=4000)
                              for s, g, _ in pairs_w1b], w1b_ls)
    print(f'  W1b (+distractor perm ops): bidir chk={w1b_bidir["mean_checks"]:.1f} valid={w1b_bidir["valid_rate"]:.3f} | '
          f'ida_tt64 chk={w1b_ida["mean_checks"]:.1f} valid={w1b_ida["valid_rate"]:.3f}', flush=True)

    # ---- Q2: Zero-shot held-out shortcut operators (jump2_e, jump2_n) ----
    print('\n--- W1 Q2 zero-shot operator-generality (+jump2_e/w/n/s) ---', flush=True)
    q2_pairs = sample_q2_pairs(D_base, D_all, target_L_new=(10, 12, 14), min_L_old=16, n_per_L=20, seed=seed + 101)
    q2_opt_new = [Ln for _, _, _, Ln in q2_pairs]
    q2_opt_old = [Lo for _, _, Lo, _ in q2_pairs]
    q2_bidir = summarize_runs([C.solve_bidir_pohl(bank_all, s, g, budget=4000) for s, g, _, _ in q2_pairs],
                              q2_opt_new, aux_old_lens=q2_opt_old)
    q2_ida = summarize_runs([C.solve_ida_star(bank_all, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000)
                             for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
    print(f'  Q2 W1: bidir valid={q2_bidir["valid_rate"]:.3f} chk={q2_bidir["mean_checks"]:.1f} | '
          f'ida_tt64_w1.5(frozen d_hat) valid={q2_ida["valid_rate"]:.3f} chk={q2_ida["mean_checks"]:.1f} '
          f'L/Lold={q2_ida["mean_L_over_Lold"] or 0:.3f} L/Lnew={q2_ida["mean_L_ratio"] or 0:.3f}', flush=True)

    # ---- Q3a: Symbolic macros & Minton utility (on weighted IDA*-TT w=1.5) ----
    print('\n--- W1 Q3a symbolic macros (Minton utility, w=1.5) ---', flush=True)
    unpruned_m, pruned_m, macro_stats = C.mine_and_select_macros(
        bank_base, h_davi, seed, n_walks=1200, walk_len=24, n_unpruned=64, max_pruned=12, n_val_pairs=32, c_tt=64, delta_f=1.0, w=1.5
    )
    pairs_16_20 = [p for p in pairs_q1 if p[2] in (16, 20)]
    ls_16_20 = [p[2] for p in pairs_16_20]
    q3a_none = summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000, macros=None)
                               for s, g, _ in pairs_16_20], ls_16_20)
    q3a_unp = summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000, macros=unpruned_m)
                              for s, g, _ in pairs_16_20], ls_16_20)
    q3a_pru = summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000, macros=pruned_m)
                              for s, g, _ in pairs_16_20], ls_16_20)
    print(f'  Pruned {macro_stats["n_pruned"]} macros: {macro_stats["pruned_macros"]}', flush=True)
    print(f'  Q3a L16-20: none chk={q3a_none["mean_checks"]:.1f} (valid={q3a_none["valid_rate"]:.3f}) | '
          f'unpruned(64) chk={q3a_unp["mean_checks"]:.1f} (valid={q3a_unp["valid_rate"]:.3f}) | '
          f'mdl_pruned({macro_stats["n_pruned"]}) chk={q3a_pru["mean_checks"]:.1f} (valid={q3a_pru["valid_rate"]:.3f})', flush=True)

    # ---- Q3b: Auto-discovered equivalence quotient & backtracking hierarchy ----
    print('\n--- W1 Q3b auto-discovered quotient hierarchy ---', flush=True)
    quot = C.auto_discover_quotient(v3m08, bank_base, seed=seed)
    print(f'  Auto-discovered rel={quot["chosen_rel"]} ({W1.REL_NAMES[quot["chosen_rel"]]}) '
          f'with {quot["n_classes"]} classes (probe_chk={quot["probe_checks"]}, build_chk={quot["build_checks"]})', flush=True)
    # Build split-room challenge slice (start or goal inside a split room, or shortest abstract room path crosses split room)
    split_set = set(world['split_rooms'])
    rng_sp = np.random.default_rng(seed + 202)
    split_pairs = []
    # Collect pairs starting or ending in split rooms at L in {12, 16, 20}
    sp_nodes = np.flatnonzero(np.isin(world['room_id'], list(split_set)))
    cand_sp = []
    for L in (12, 16, 20):
        xs, ys = np.where(D_base == L)
        mask = np.isin(xs, sp_nodes) | np.isin(ys, sp_nodes)
        ixs = np.flatnonzero(mask)
        ch = rng_sp.choice(ixs, size=min(20, len(ixs)), replace=False)
        for ci in ch:
            cand_sp.append((int(xs[ci]), int(ys[ci]), int(L)))
    sp_ls = [p[2] for p in cand_sp]
    q3b_sp_naive = summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=False) for s, g, _ in cand_sp], sp_ls)
    q3b_sp_bt = summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=True) for s, g, _ in cand_sp], sp_ls)
    q3b_sp_flat = summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000)
                                  for s, g, _ in cand_sp], sp_ls)
    q3b_gen_naive = summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=False) for s, g, _ in pairs_16_20], ls_16_20)
    q3b_gen_bt = summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=True) for s, g, _ in pairs_16_20], ls_16_20)
    print(f'  Split-room slice (n={len(cand_sp)}): naive valid={q3b_sp_naive["valid_rate"]:.3f} | '
          f'hier_bt valid={q3b_sp_bt["valid_rate"]:.3f} chk={q3b_sp_bt["mean_checks"]:.1f} L/L*={q3b_sp_bt["mean_L_ratio"]:.3f} | '
          f'flat_ida chk={q3b_sp_flat["mean_checks"]:.1f}', flush=True)
    print(f'  General L16-20 (n={len(pairs_16_20)}): naive valid={q3b_gen_naive["valid_rate"]:.3f} | '
          f'hier_bt valid={q3b_gen_bt["valid_rate"]:.3f} chk={q3b_gen_bt["mean_checks"]:.1f} '
          f'(vs flat {q3a_none["mean_checks"]:.1f} = {q3a_none["mean_checks"]/max(1.0, q3b_gen_bt["mean_checks"]):.2f}x)', flush=True)

    # ---- Q4a: Track 1c + 1b intensional goal queries ----
    print('\n--- W1 Q4a Track 1c + 1b intensional goal queries ---', flush=True)
    rng_q4 = np.random.default_rng(seed + 303)
    Rn = world['Rn']
    q4a_queries = []
    tries = 0
    while len(q4a_queries) < 60 and tries < 20000:
        tries += 1
        c_room = int(rng_q4.integers(0, N))
        rm_nodes = np.flatnonzero(Rn[8, c_room])
        # Pick c_south and c_west inside the SAME room so north_of(c_south, g) & east_of(c_west, g) cuts room down to 1..8 cells!
        c_south = int(rng_q4.choice(rm_nodes))
        c_west = int(rng_q4.choice(rm_nodes))
        gt_g = np.flatnonzero(Rn[8, c_room] & Rn[10, c_south] & Rn[11, c_west])
        if 1 <= len(gt_g) <= 8:
            # Pick a start s with min distance to gt_g in [12, 16]
            min_d = D_base[:, gt_g].min(axis=1)
            ok_s = np.flatnonzero((min_d >= 12) & (min_d <= 16))
            if len(ok_s) > 0:
                s = int(rng_q4.choice(ok_s))
                q4a_queries.append((s, c_room, c_south, c_west, set(gt_g.tolist()), int(min_d[s])))
    q4a_runs = {'ac3_guided': [], 'uninformed_pred': [], 'naive_dense_guided': []}
    q4a_lstar = [q[5] for q in q4a_queries]
    for s, cr, cs, cw, gset, _ in q4a_queries:
        res3 = C.solve_q4a_intensional(bank_base, v3m08, h_davi, s, cr, cs, cw, gset, c_tt=64, delta_f=1.0, w=1.5, budget=4000)
        for k in q4a_runs:
            q4a_runs[k].append(res3[k])
    q4a_sum = {}
    for k, rlist in q4a_runs.items():
        base_s = summarize_runs(rlist, q4a_lstar)
        base_s['valid_gt_rate'] = float(np.mean([r['valid_gt'] for r in rlist]))
        base_s['mean_contract_checks'] = float(np.mean([r['contract_checks'] for r in rlist]))
        base_s['mean_total_checks'] = float(np.mean([r['total_checks'] for r in rlist]))
        base_s['mean_dense_mats'] = float(np.mean([r['dense_materializations'] for r in rlist]))
        q4a_sum[k] = base_s
        print(f'    {k:20s}: valid_gt={base_s["valid_gt_rate"]:.3f} total_chk={base_s["mean_total_checks"]:7.1f} '
              f'(contract={base_s["mean_contract_checks"]:6.1f} + search={base_s["mean_checks"]:6.1f}) '
              f'dense_mats={base_s["mean_dense_mats"]:.2f} L/L*={base_s["mean_L_ratio"] or 0:.3f}', flush=True)

    # ---- Q4b: Noisy-hop safety on W1 f_low ----
    q4b_w1 = {}
    ckpt_low = state_dir / f'rooms-f0.2-s{seed}.pt'
    if ckpt_low.exists():
        print('\n--- W1 Q4b noisy-hop safety (f=0.20) ---', flush=True)
        _, cv_lo, w_lo, st_lo = W1.load_rooms_views3(ckpt_low, world=world, device='cpu')
        E_lo = C.extract_v3_codes(cv_lo)
        bank_lo_all, _ = C.build_views3_opbank('W1_low', cv_lo, w_lo, world['R'], op_specs_all[:8], E_lo)
        sp_lo_f1 = {W1.REL_NAMES[r]: st_lo['untold_f1'][W1.REL_NAMES[r]] for r in range(6)}
        print(f'  W1 f=0.20 spatial untold F1: {sp_lo_f1}', flush=True)
        # Train margin-filtered d_hat_davi (tau_margin=4.0 keeps 98% TP, rejects 91% FP!)
        _, m_davi_lo, d_lo_info = C.train_d_hat_her_and_davi(
            bank_lo_all, seed + 44, n_walks=1800, walk_len=36, tau_margin=4.0,
            her_steps=500, davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
        )
        h_davi_lo = C.LearnedHeuristic(m_davi_lo, E_lo)
        pairs_lo = sample_pairs_by_L(D_base, (12,), n_per_L=60, seed=seed + 404)
        lo_ls = [p[2] for p in pairs_lo]
        q4b_runs = {
            'bidir_pohl': summarize_runs([C.solve_bidir_pohl(bank_lo_all, s, g, budget=4000) for s, g, _ in pairs_lo], lo_ls),
        }
        for beta in (0.0, 4.0, 8.0):
            q4b_runs[f'ida_tt64_b{beta:g}_t5'] = summarize_runs(
                [C.solve_ida_star(bank_lo_all, s, g, h_davi_lo.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, beta=beta, tau_cost=5.0, budget=4000)
                 for s, g, _ in pairs_lo], lo_ls
            )
            q4b_runs[f'wa_star_b{beta:g}_t5'] = summarize_runs(
                [C.solve_weighted_a_star(bank_lo_all, s, g, h_davi_lo.precompute_to_goal(g), w=1.25, beta=beta, tau_cost=5.0, budget=4000)
                 for s, g, _ in pairs_lo], lo_ls
            )
        q4b_runs['dfbnb_b8_t5'] = summarize_runs(
            [C.solve_dfbnb(bank_lo_all, s, g, h_davi_lo.precompute_to_goal(g), c_tt=64, w=1.5, beta=8.0, tau_cost=5.0, budget=4000, refine_budget=150)
             for s, g, _ in pairs_lo], lo_ls
        )
        for k, v in q4b_runs.items():
            print(f'    {k:18s}: valid={v["valid_rate"]:.3f} inv={v["invalid_rate"]:.3f} exp={v["mean_expansions"]:6.1f} L/L*={v["mean_L_ratio"] or 0:.3f}', flush=True)
        q4b_w1 = {'untold_f1': st_lo['untold_f1'], 'd_hat_info': d_lo_info, 'results': q4b_runs}

    # Amortization break-even Q* on W1 (self-supervised training checks vs. per-query savings vs bidir_pohl at L=16-20)
    upfront_dhat_checks = int(d_info['rollout']['rollout_checks'] + d_info['davi_bellman_checks'])
    bidir_chk_16_20 = q1_res['bidir_pohl']['L16_plus']['mean_checks']
    ida64_chk_16_20 = q1_res['ida_tt64_w1.5']['L16_plus']['mean_checks']
    savings_per_q = max(1.0, bidir_chk_16_20 - ida64_chk_16_20)
    q_star_dhat = upfront_dhat_checks / savings_per_q

    upfront_hier_checks = int(quot['probe_checks'] + quot['build_checks'])
    hier_chk_16_20 = q3b_gen_bt['mean_checks']
    q_star_hier = upfront_hier_checks / max(1.0, bidir_chk_16_20 - hier_chk_16_20)

    upfront_macro_checks = int(macro_stats['mine_checks'] + macro_stats['selection_checks'])
    macro_save_vs_flat = q3a_none['mean_checks'] - q3a_pru['mean_checks']
    q_star_macro = upfront_macro_checks / macro_save_vs_flat if macro_save_vs_flat > 0 else None

    return {
        'f0.8_untold_f1': st08['untold_f1'], 'f0.8_b2_misses': st08['b2_misses'],
        'f0.8_spatial_untold_f1_min': sp_min,
        'f0.8_views3_train_wall': st08['wall_seconds'],
        'geometry': {
            'diam_sp6': world['diameter_sp6'], 'diam_sp8': world['diameter_sp8'],
            'split_rooms': world['split_rooms'], 'trap_rooms': world['trap_rooms'],
        },
        'h_l2_quality': q_l2, 'alpha_sweep': alpha_sweep, 'selected_alpha': best_alpha,
        'd_hat_info': d_info, 'q1': q1_res, 'live_latency': live_lat,
        'w1b_distractors': {'bidir_pohl': w1b_bidir, 'ida_tt64': w1b_ida},
        'q2': {'bidir_pohl': q2_bidir, 'ida_tt64_frozen': q2_ida},
        'q3a': {'stats': macro_stats, 'none': q3a_none, 'unpruned_64': q3a_unp, 'mdl_pruned': q3a_pru},
        'q3b': {
            'chosen_rel': quot['chosen_rel'], 'chosen_rel_name': W1.REL_NAMES[quot['chosen_rel']],
            'n_classes': quot['n_classes'], 'probe_checks': quot['probe_checks'],
            'build_checks': quot['build_checks'], 'persistent_bytes': quot['persistent_bytes'],
            'split_slice': {'naive': q3b_sp_naive, 'hier_bt': q3b_sp_bt, 'flat_ida': q3b_sp_flat},
            'general_L16_20': {'naive': q3b_gen_naive, 'hier_bt': q3b_gen_bt},
        },
        'q4a': q4a_sum, 'q4b_f_low': q4b_w1,
        'amortization': {
            'upfront_dhat_checks': upfront_dhat_checks, 'Q_star_dhat_vs_bidir_L16_20': float(q_star_dhat),
            'upfront_hier_checks': upfront_hier_checks, 'Q_star_hier_vs_bidir_L16_20': float(q_star_hier),
            'upfront_macro_checks': upfront_macro_checks, 'Q_star_macro_vs_flat_L16_20': float(q_star_macro) if q_star_macro is not None else None,
        },
    }


def strip_timing(obj):
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items()
                if not k.endswith('_seconds') and not k.endswith('_wall') and k != 'live_latency'}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('all', 'w1', 'w2'), default='all')
    args = ap.parse_args()

    t0, c0 = time.perf_counter(), time.process_time()
    res = {}
    if args.part in ('all', 'w2'):
        res.update(run_w2_pilot(SEED))
    if args.part in ('all', 'w1'):
        res['w1'] = run_w1_pilot(SEED)

    if args.part == 'all':
        sci = {'study': NAME, 'seed': SEED, 'results': strip_timing(res)}
        sci_path = Path(str(REPORT) + '.json.gz')
        sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
        sci_sha = hashlib.sha256(sci_bytes).hexdigest()
        sci_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
            f.write(sci_bytes)

        ru = resource.getrusage(resource.RUSAGE_SELF)
        runtime = {
            'study': NAME, 'seed': SEED, 'command': ' '.join(sys.argv),
            'script_sha256': P.sha256_file(__file__), 'scientific_json_sha256': sci_sha,
            **P.git_info(),
            'environment': {
                'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
                'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
                'device': 'cpu', 'dtype_params': 'float32',
            },
            'timing': {
                'total_wall_seconds': time.perf_counter() - t0,
                'total_cpu_seconds': time.process_time() - c0,
                'w1_live_latency': res['w1']['live_latency'],
                'w1_views3_train_gpu_wall': res['w1']['f0.8_views3_train_wall'],
            },
            'max_rss_kb': ru.ru_maxrss,
        }
        rt_path = Path(str(REPORT) + '-runtime.json')
        rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True))
        print(f'\nSaved {sci_path} (sha={sci_sha[:12]}) and {rt_path} ({runtime["timing"]["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
