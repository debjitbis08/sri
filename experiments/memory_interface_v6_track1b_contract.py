"""Step 3 / Track 1b frozen confirmation contract runner:
  - W1 (RoomsGrid-1024): fresh seeds 561-565 at f = 0.8 (+ 561-563 at f = 0.20 for Q4b)
  - W2a (ModAdd-Rewrite-1024: Z_1024, D_512 clean, D_512 raw Q4b): fresh seeds 556-560
  - W2b (v6-Perm-Expander negative control Q5): fresh seeds 556-560

Contract: docs/memory-interface-v6-track1b-contract.md (frozen strictly before running).

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1b_contract --part w2
  .venv/bin/python -m experiments.memory_interface_v6_track1b_contract --part w1
  .venv/bin/python -m experiments.memory_interface_v6_track1b_contract --part combine
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track1b_core as C
from experiments import memory_interface_v6_track1b_pilot as PL
from experiments import memory_interface_v6_track1b_world as W1
from experiments import memory_interface_v6_track2b_pilot as T2B

MI, P2 = SP.MI, SP.P2
N = 1024
NAME = 'memory-interface-v6-track1b-contract'
RUN_DIR = MI.ROOT / 'runs' / NAME
STATE_DIR = RUN_DIR / 'states'
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-track1b-contract.md'

W1_SEEDS = (561, 562, 563, 564, 565)
W1_LOW_SEEDS = (561, 562, 563)
W2_SEEDS = (556, 557, 558, 559, 560)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_v6_f08_seed(seed):
    """Loads saved fresh confirmation v6 f=0.8 checkpoint for seeds 556-560 (zero views3 retraining)."""
    R, _, _, _, _ = MI.world(seed, N)
    nr = R.shape[0]
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-contract' / 'states' / f'f0.8-s{seed}.pt'
    ck_sha = sha256_file(ck_path)
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    z = P2.Routed(nr, seed + 1000, False).z
    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    cv_fwd = DP.compile_peer_views([vs0[0], vs0[1], lin1])
    w_cpu = ck['w_v3'].cpu()
    E_code, val, val_to_id = T2B.extract_views3_codes_and_bits(seed, ck['views0'], z)
    return {
        'R': R.cpu().bool(), 'Rn': R.cpu().bool().numpy(),
        'cv_fwd': cv_fwd, 'w': w_cpu,
        'E_code': E_code, 'val': val.numpy(), 'val_to_id': val_to_id.numpy(),
        'ck_meta': {'file': str(ck_path.relative_to(MI.ROOT)), 'sha256': ck_sha, 'bytes': ck_path.stat().st_size},
    }


# ---------------------------------------------------------------- Part W2: W2a & W2b on fresh seeds 556-560

def eval_w2_seed(seed):
    print(f'\n========== W2a & W2b Fresh Confirmation Seed {seed} ==========', flush=True)
    t0, c0 = time.perf_counter(), time.process_time()
    v6 = load_v6_f08_seed(seed)
    E_code, val_np, v2e_np = v6['E_code'], v6['val'], v6['val_to_id']
    out = {'seed': seed, 'ck_meta': v6['ck_meta'], 'w2a': {}, 'w2b': {}}

    for kind in ('Z1024', 'D512'):
        min_m = 1.0 if kind == 'D512' else 0.0
        bank_all, base_idx, held_idx, pnet_info, _ = C.build_w2a_opbank(
            kind, seed, E_code, v2e_np, val_np, inv_check=True, min_margin=min_m, steps=1200
        )
        bank_base = bank_all.subset(base_idx, name=f'W2a_{kind}_base')
        D_base = bank_base.apsp_gt()
        D_all = bank_all.apsp_gt()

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

        pairs_q1 = PL.sample_pairs_by_L(D_base, (12, 16, 20), n_per_L=25, seed=seed * 10 + (1 if kind == 'Z1024' else 2))
        q1_res = PL.run_solver_suite(bank_base, pairs_q1, h_davi, h_her, h_l2,
                                     c_tt_list=(32, 64, 128), delta_f_list=(1.0,), budget=3000, include_full_sweep=False)

        q2_pairs = PL.sample_q2_pairs(D_base, D_all, target_L_new=(10, 12, 14), min_L_old=16, n_per_L=12, seed=seed + 77)
        q2_opt_new = [Ln for _, _, _, Ln in q2_pairs]
        q2_opt_old = [Lo for _, _, Lo, _ in q2_pairs]
        q2_bidir = PL.summarize_runs([C.solve_bidir_pohl(bank_all, s, g, budget=3000) for s, g, _, _ in q2_pairs],
                                     q2_opt_new, aux_old_lens=q2_opt_old)
        q2_ida = PL.summarize_runs([C.solve_ida_star(bank_all, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=3000)
                                    for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
        q2_wa = PL.summarize_runs([C.solve_weighted_a_star(bank_all, s, g, h_davi.precompute_to_goal(g), w=1.5, budget=3000)
                                   for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)

        s_bp = q1_res['bidir_pohl']['L16_plus']
        s_wa = q1_res['weighted_a_star_1.5']['L16_plus']
        s_id = q1_res['ida_tt64_w1.5' if kind == 'Z1024' else 'ida_tt128_df1']['L16_plus']
        print(f'  [{kind}] acc={pnet_info["raw_gen_step_acc"]:.4f} fp={pnet_info["accepted_fp"]} | '
              f'MAE HER={q_her["mae_all"]:.2f}->DAVI={q_davi["mae_all"]:.2f} | '
              f'bidir pnet={s_bp["mean_checks"]:.0f} mem={s_bp["mean_peak_entries"]:.0f} | '
              f'WA* valid={s_wa["valid_rate"]:.3f} pnet={s_wa["mean_checks"]:.0f} mem={s_wa["mean_peak_entries"]:.0f} | '
              f'IDA valid={s_id["valid_rate"]:.3f} pnet={s_id["mean_checks"]:.0f} mem={s_id["mean_peak_entries"]:.0f} L/L*={s_id["mean_L_ratio"] or 0:.3f} | '
              f'Q2 WA*={q2_wa["valid_rate"]:.3f}({q2_wa["mean_checks"]:.0f}) IDA={q2_ida["valid_rate"]:.3f}({q2_ida["mean_checks"]:.0f})', flush=True)

        out['w2a'][kind] = {
            'pair_net': pnet_info, 'diam_base': int(D_base.max()), 'diam_all': int(D_all.max()),
            'd_hat_info': d_info, 'heur_quality': {'l2': q_l2, 'her': q_her, 'davi': q_davi},
            'q1': q1_res, 'q2': {'bidir_pohl': q2_bidir, 'ida_tt64_w1.5_frozen': q2_ida, 'wa_star_1.5_frozen': q2_wa},
        }

    # W2a D512 RAW (Q4b noisy-hop safety)
    bank_raw_all, base_idx, _, pnet_raw, _ = C.build_w2a_opbank(
        'D512', seed, E_code, v2e_np, val_np, inv_check=False, min_margin=0.0, steps=1200
    )
    bank_raw = bank_raw_all.subset(base_idx, name='W2a_D512_raw_base')
    D_raw = bank_raw.apsp_gt()
    _, m_davi_raw, d_raw_info = C.train_d_hat_her_and_davi(
        bank_raw, seed + 25, n_walks=1800, walk_len=36, tau_margin=2.5,
        her_steps=500, davi_rounds=26, davi_steps_per_round=100, alpha=0.50,
    )
    h_davi_raw = C.LearnedHeuristic(m_davi_raw, E_code)
    pairs_q4b = PL.sample_pairs_by_L(D_raw, (12,), n_per_L=50, seed=seed + 91)
    q4b_l = [L for _, _, L in pairs_q4b]
    q4b_res = {
        'bidir_pohl': PL.summarize_runs([C.solve_bidir_pohl(bank_raw, s, g, budget=3000) for s, g, _ in pairs_q4b], q4b_l),
        'dfbnb_beta0': PL.summarize_runs(
            [C.solve_dfbnb(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, w=1.25, beta=0.0, tau_cost=3.0, budget=3000, refine_budget=150)
             for s, g, _ in pairs_q4b], q4b_l),
        'dfbnb_beta4': PL.summarize_runs(
            [C.solve_dfbnb(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, w=1.25, beta=4.0, tau_cost=3.0, budget=3000, refine_budget=150)
             for s, g, _ in pairs_q4b], q4b_l),
        'dfbnb_beta8': PL.summarize_runs(
            [C.solve_dfbnb(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, w=1.25, beta=8.0, tau_cost=3.0, budget=3000, refine_budget=150)
             for s, g, _ in pairs_q4b], q4b_l),
        'ida_tt64_b4': PL.summarize_runs(
            [C.solve_ida_star(bank_raw, s, g, h_davi_raw.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, beta=4.0, tau_cost=3.0, budget=3000)
             for s, g, _ in pairs_q4b], q4b_l),
    }
    print(f'  [D512_raw Q4b] bidir valid={q4b_res["bidir_pohl"]["valid_rate"]:.3f} inv={q4b_res["bidir_pohl"]["invalid_rate"]:.3f} | '
          f'dfbnb_b4 valid={q4b_res["dfbnb_beta4"]["valid_rate"]:.3f} inv={q4b_res["dfbnb_beta4"]["invalid_rate"]:.3f} | '
          f'ida_b4 valid={q4b_res["ida_tt64_b4"]["valid_rate"]:.3f} inv={q4b_res["ida_tt64_b4"]["invalid_rate"]:.3f}', flush=True)
    out['w2a']['D512_raw_q4b'] = {'pair_net': pnet_raw, 'd_hat_info': d_raw_info, 'results': q4b_res}

    # W2b v6-Perm-Expander (Q5 honest negative control)
    op_specs_perm = [
        ('p0_f', 0, False, 1), ('p0_r', 0, True, 0),
        ('p1_f', 1, False, 3), ('p1_r', 1, True, 2),
        ('p2_f', 2, False, 5), ('p2_r', 2, True, 4),
        ('p3_f', 3, False, 7), ('p3_r', 3, True, 6),
    ]
    bank_perm, _ = C.build_views3_opbank('W2b_perm', v6['cv_fwd'], v6['w'], v6['Rn'], op_specs_perm, E_code)
    D_perm = bank_perm.apsp_gt()
    _, m_davi_p, d_p_info = C.train_d_hat_her_and_davi(
        bank_perm, seed + 30, n_walks=1600, walk_len=12, her_steps=400, davi_rounds=10, davi_steps_per_round=100, alpha=0.50, d_max=16.0
    )
    h_davi_p = C.LearnedHeuristic(m_davi_p, E_code)
    q_davi_p = C.eval_heuristic_quality(h_davi_p, D_perm, E_code, max_L=6)
    pairs_perm = PL.sample_pairs_by_L(D_perm, (4, 5, 6), n_per_L=20, seed=seed + 99)
    ls_p = [L for _, _, L in pairs_perm]
    res_p_bidir = PL.summarize_runs([C.solve_bidir_pohl(bank_perm, s, g, budget=2000) for s, g, _ in pairs_perm], ls_p)
    res_p_ida = PL.summarize_runs([C.solve_ida_star(bank_perm, s, g, h_davi_p.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.0, budget=2000)
                                   for s, g, _ in pairs_perm], ls_p)
    res_p_wa = PL.summarize_runs([C.solve_weighted_a_star(bank_perm, s, g, h_davi_p.precompute_to_goal(g), w=1.5, budget=2000)
                                  for s, g, _ in pairs_perm], ls_p)
    sp_p = res_p_bidir['mean_checks'] / max(1.0, res_p_ida['mean_checks'])
    print(f'  [W2b Q5] bidir chk={res_p_bidir["mean_checks"]:.1f} vs ida_tt64 chk={res_p_ida["mean_checks"]:.1f} '
          f'(speedup={sp_p:.2f}x) | WA* chk={res_p_wa["mean_checks"]:.1f}', flush=True)
    out['w2b'] = {
        'diam': int(D_perm.max()), 'heur_quality': q_davi_p, 'd_hat_info': d_p_info,
        'bidir_pohl': res_p_bidir, 'ida_tt64': res_p_ida, 'weighted_a_star_1.5': res_p_wa,
        'ida_speedup_vs_bidir': float(sp_p),
    }
    out['wall_seconds'] = time.perf_counter() - t0
    out['cpu_seconds'] = time.process_time() - c0
    return out


# ---------------------------------------------------------------- Part W1: RoomsGrid-1024 on fresh seeds 561-565

def eval_w1_seed(seed, run_live_check=False):
    print(f'\n========== W1 RoomsGrid-1024 Fresh Confirmation Seed {seed} ==========', flush=True)
    t0, c0 = time.perf_counter(), time.process_time()
    world = W1.build_rooms_grid(seed)
    ckpt08 = STATE_DIR / f'rooms-f0.8-s{seed}.pt'
    ck08_sha = sha256_file(ckpt08)
    _, cv08, w08, st08 = W1.load_rooms_views3(ckpt08, world=world, device='cpu')
    E_code = C.extract_v3_codes(cv08)

    sp_f1s = [st08['untold_f1'][W1.REL_NAMES[r]] for r in W1.SPATIAL_ALL_RELS]
    sp_mean, sp_min = float(np.mean(sp_f1s)), float(np.min(sp_f1s))
    print(f'  f=0.8: spatial untold F1 mean={sp_mean:.4f} min={sp_min:.4f} b2_misses={st08["b2_misses"]}', flush=True)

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

    h_l2 = C.L2CodeHeuristic.fit_scale_from_rollouts(bank_base, seed + 3)
    q_l2 = C.eval_heuristic_quality(h_l2, D_base, E_code, max_L=20)
    m_her, m_davi, d_info = C.train_d_hat_her_and_davi(
        bank_base, seed, n_walks=1800, walk_len=36, her_steps=700,
        davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
    )
    h_her = C.LearnedHeuristic(m_her, E_code)
    h_davi = C.LearnedHeuristic(m_davi, E_code)
    q_her = C.eval_heuristic_quality(h_her, D_base, E_code, max_L=20)
    q_davi = C.eval_heuristic_quality(h_davi, D_base, E_code, max_L=20)
    print(f'  Heuristic MAE(1..20): L2={q_l2["mae_all"]:.2f}, HER={q_her["mae_all"]:.2f}, DAVI={q_davi["mae_all"]:.2f}', flush=True)

    trap_nodes = np.flatnonzero(np.isin(world['room_id'], world['trap_rooms']))
    pairs_q1 = PL.sample_pairs_by_L(D_base, (8, 12, 16, 20), n_per_L=30, seed=seed * 10 + 11, prefer_starts=trap_nodes)
    q1_res = PL.run_solver_suite(bank_base, pairs_q1, h_davi, h_her, h_l2,
                                 c_tt_list=(32, 64, 128), delta_f_list=(1.0,), budget=4000, include_full_sweep=False)
    for k in ('bidir_pohl', 'hill_climb_davi', 'ida_tt64_l2', 'ida_tt64_her', 'weighted_a_star_1.5',
              'ida_path_tt0', 'rbfs_w1.0', 'ida_tt64_w1.5', 'ida_tt128_w1.5'):
        s = q1_res[k]['L16_plus']
        print(f'    {k:20s}: valid={s["valid_rate"]:.3f} inv={s["invalid_rate"]:.3f} chk={s["mean_checks"]:7.1f} '
              f'L/L*={s["mean_L_ratio"] or 0:.3f}(p90={s["p90_L_ratio"] or 0:.3f}) mem={s["mean_peak_entries"]:5.1f}', flush=True)

    live_lat = PL.measure_live_latency_w1(cv08, w08, bank_base, h_davi, [p for p in pairs_q1 if p[2] == 16][:10]) if run_live_check else None

    # Q2 zero-shot shortcuts (+jump2)
    q2_pairs = PL.sample_q2_pairs(D_base, D_all, target_L_new=(10, 12, 14), min_L_old=16, n_per_L=15, seed=seed + 101)
    q2_opt_new = [Ln for _, _, _, Ln in q2_pairs]
    q2_opt_old = [Lo for _, _, Lo, _ in q2_pairs]
    q2_bidir = PL.summarize_runs([C.solve_bidir_pohl(bank_all, s, g, budget=4000) for s, g, _, _ in q2_pairs],
                                 q2_opt_new, aux_old_lens=q2_opt_old)
    q2_ida = PL.summarize_runs([C.solve_ida_star(bank_all, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000)
                                for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
    q2_wa = PL.summarize_runs([C.solve_weighted_a_star(bank_all, s, g, h_davi.precompute_to_goal(g), w=1.5, budget=4000)
                               for s, g, _, _ in q2_pairs], q2_opt_new, aux_old_lens=q2_opt_old)
    print(f'  Q2: bidir chk={q2_bidir["mean_checks"]:.1f} | ida64 valid={q2_ida["valid_rate"]:.3f} chk={q2_ida["mean_checks"]:.1f} '
          f'L/Lold={q2_ida["mean_L_over_Lold"] or 0:.3f} L/Lnew={q2_ida["mean_L_ratio"] or 0:.3f} | '
          f'WA* valid={q2_wa["valid_rate"]:.3f} chk={q2_wa["mean_checks"]:.1f}', flush=True)

    # Q3a macros (Minton utility)
    unpruned_m, pruned_m, macro_stats = C.mine_and_select_macros(
        bank_base, h_davi, seed, n_walks=1200, walk_len=24, n_unpruned=64, max_pruned=12, n_val_pairs=32, c_tt=64, delta_f=1.0, w=1.5
    )
    pairs_16_20 = [p for p in pairs_q1 if p[2] in (16, 20)]
    ls_16_20 = [p[2] for p in pairs_16_20]
    q3a_none = q1_res['ida_tt64_w1.5']['L16_plus']
    q3a_unp = PL.summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000, macros=unpruned_m)
                                 for s, g, _ in pairs_16_20], ls_16_20)
    q3a_pru = PL.summarize_runs([C.solve_ida_star(bank_base, s, g, h_davi.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, budget=4000, macros=pruned_m)
                                 for s, g, _ in pairs_16_20], ls_16_20)
    print(f'  Q3a: none={q3a_none["mean_checks"]:.1f} | unpruned(64)={q3a_unp["mean_checks"]:.1f} | '
          f'mdl_pruned({macro_stats["n_pruned"]})={q3a_pru["mean_checks"]:.1f}', flush=True)

    # Q3b auto-discovered quotient hierarchy
    quot = C.auto_discover_quotient(v3m08, bank_base, seed=seed)
    rng_sp = np.random.default_rng(seed + 202)
    sp_nodes = np.flatnonzero(np.isin(world['room_id'], list(world['split_rooms'])))
    cand_sp = []
    for L, cnt in ((12, 16), (16, 17), (20, 17)):
        xs, ys = np.where(D_base == L)
        ixs = np.flatnonzero(np.isin(xs, sp_nodes) | np.isin(ys, sp_nodes))
        for ci in rng_sp.choice(ixs, size=min(cnt, len(ixs)), replace=False):
            cand_sp.append((int(xs[ci]), int(ys[ci]), int(L)))
    sp_ls = [p[2] for p in cand_sp]
    q3b_sp_naive = PL.summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=False) for s, g, _ in cand_sp], sp_ls)
    q3b_sp_bt = PL.summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=True) for s, g, _ in cand_sp], sp_ls)
    q3b_gen_naive = PL.summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=False) for s, g, _ in pairs_16_20], ls_16_20)
    q3b_gen_bt = PL.summarize_runs([C.solve_hierarchical(bank_base, quot, s, g, allow_backtrack=True) for s, g, _ in pairs_16_20], ls_16_20)
    print(f'  Q3b: rel={quot["chosen_rel"]}({W1.REL_NAMES[quot["chosen_rel"]]}, {quot["n_classes"]}cls) | '
          f'split naive={q3b_sp_naive["valid_rate"]:.3f} -> bt={q3b_sp_bt["valid_rate"]:.3f}(L/L*={q3b_sp_bt["mean_L_ratio"] or 0:.3f}) | '
          f'gen bt={q3b_gen_bt["valid_rate"]:.3f}', flush=True)

    # Q4a Track 1c + 1b intensional goals
    rng_q4 = np.random.default_rng(seed + 303)
    Rn = world['Rn']
    q4a_queries = []
    tries = 0
    while len(q4a_queries) < 50 and tries < 20000:
        tries += 1
        c_room = int(rng_q4.integers(0, N))
        rm_nodes = np.flatnonzero(Rn[8, c_room])
        c_south = int(rng_q4.choice(rm_nodes))
        c_west = int(rng_q4.choice(rm_nodes))
        gt_g = np.flatnonzero(Rn[8, c_room] & Rn[10, c_south] & Rn[11, c_west])
        if 1 <= len(gt_g) <= 8:
            min_d = D_base[:, gt_g].min(axis=1)
            ok_s = np.flatnonzero((min_d >= 12) & (min_d <= 16))
            if len(ok_s) > 0:
                s = int(rng_q4.choice(ok_s))
                q4a_queries.append((s, c_room, c_south, c_west, set(gt_g.tolist()), int(min_d[s])))
    q4a_runs = {'ac3_guided': [], 'uninformed_pred': [], 'naive_dense_guided': []}
    q4a_lstar = [q[5] for q in q4a_queries]
    for s, cr, cs, cw, gset, _ in q4a_queries:
        r3 = C.solve_q4a_intensional(bank_base, v3m08, h_davi, s, cr, cs, cw, gset, c_tt=64, delta_f=1.0, w=1.5, budget=4000)
        for k in q4a_runs:
            q4a_runs[k].append(r3[k])
    q4a_sum = {}
    for k, rlist in q4a_runs.items():
        bs = PL.summarize_runs(rlist, q4a_lstar)
        bs['valid_gt_rate'] = float(np.mean([r['valid_gt'] for r in rlist]))
        bs['mean_contract_checks'] = float(np.mean([r['contract_checks'] for r in rlist]))
        bs['mean_total_checks'] = float(np.mean([r['total_checks'] for r in rlist]))
        bs['mean_dense_mats'] = float(np.mean([r['dense_materializations'] for r in rlist]))
        q4a_sum[k] = bs
    print(f'  Q4a: ac3_guided valid={q4a_sum["ac3_guided"]["valid_gt_rate"]:.3f} chk={q4a_sum["ac3_guided"]["mean_total_checks"]:.1f} '
          f'dm={q4a_sum["ac3_guided"]["mean_dense_mats"]:.2f} | uninf={q4a_sum["uninformed_pred"]["mean_total_checks"]:.1f} | '
          f'naive={q4a_sum["naive_dense_guided"]["mean_total_checks"]:.1f}', flush=True)

    # Q4b noisy-hop safety on W1 f=0.20 (seeds 561-563)
    q4b_w1 = None
    ck_lo_meta = None
    ckpt_lo = STATE_DIR / f'rooms-f0.2-s{seed}.pt'
    if seed in W1_LOW_SEEDS and ckpt_lo.exists():
        ck_lo_meta = {'file': str(ckpt_lo.relative_to(MI.ROOT)), 'sha256': sha256_file(ckpt_lo), 'bytes': ckpt_lo.stat().st_size}
        _, cv_lo, w_lo, st_lo = W1.load_rooms_views3(ckpt_lo, world=world, device='cpu')
        E_lo = C.extract_v3_codes(cv_lo)
        bank_lo, _ = C.build_views3_opbank('W1_low', cv_lo, w_lo, world['R'], op_specs_all[:8], E_lo)
        _, m_davi_lo, d_lo_info = C.train_d_hat_her_and_davi(
            bank_lo, seed + 44, n_walks=1800, walk_len=36, tau_margin=4.0,
            her_steps=500, davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
        )
        h_davi_lo = C.LearnedHeuristic(m_davi_lo, E_lo)
        pairs_lo = PL.sample_pairs_by_L(D_base, (12,), n_per_L=50, seed=seed + 404)
        lo_ls = [p[2] for p in pairs_lo]
        q4b_runs = {
            'bidir_pohl': PL.summarize_runs([C.solve_bidir_pohl(bank_lo, s, g, budget=4000) for s, g, _ in pairs_lo], lo_ls),
            'ida_tt64_b8_t5': PL.summarize_runs(
                [C.solve_ida_star(bank_lo, s, g, h_davi_lo.precompute_to_goal(g), c_tt=64, delta_f=1.0, w=1.5, beta=8.0, tau_cost=5.0, budget=4000)
                 for s, g, _ in pairs_lo], lo_ls),
            'dfbnb_b8_t5': PL.summarize_runs(
                [C.solve_dfbnb(bank_lo, s, g, h_davi_lo.precompute_to_goal(g), c_tt=64, w=1.5, beta=8.0, tau_cost=5.0, budget=4000, refine_budget=150)
                 for s, g, _ in pairs_lo], lo_ls),
        }
        print(f'  Q4b W1 f=0.20: bidir inv={q4b_runs["bidir_pohl"]["invalid_rate"]:.3f} valid={q4b_runs["bidir_pohl"]["valid_rate"]:.3f} | '
              f'ida_b8_t5 inv={q4b_runs["ida_tt64_b8_t5"]["invalid_rate"]:.3f} valid={q4b_runs["ida_tt64_b8_t5"]["valid_rate"]:.3f}', flush=True)
        q4b_w1 = {'untold_f1': st_lo['untold_f1'], 'b2_misses': st_lo['b2_misses'],
                  'views3_gpu_wall': st_lo['wall_seconds'], 'd_hat_info': d_lo_info, 'results': q4b_runs}

    return {
        'seed': seed,
        'ck08_meta': {'file': str(ckpt08.relative_to(MI.ROOT)), 'sha256': ck08_sha, 'bytes': ckpt08.stat().st_size},
        'ck20_meta': ck_lo_meta,
        'f0.8_untold_f1': st08['untold_f1'], 'f0.8_b2_misses': st08['b2_misses'],
        'f0.8_spatial_untold_f1_mean': sp_mean, 'f0.8_spatial_untold_f1_min': sp_min,
        'f0.8_views3_gpu_wall': st08['wall_seconds'],
        'heur_quality': {'l2': q_l2, 'her': q_her, 'davi': q_davi},
        'd_hat_info': d_info, 'q1': q1_res, 'live_latency': live_lat,
        'q2': {'bidir_pohl': q2_bidir, 'ida_tt64_w1.5_frozen': q2_ida, 'wa_star_1.5_frozen': q2_wa},
        'q3a': {'stats': macro_stats, 'none': q3a_none, 'unpruned_64': q3a_unp, 'mdl_pruned': q3a_pru},
        'q3b': {
            'chosen_rel': quot['chosen_rel'], 'chosen_rel_name': W1.REL_NAMES[quot['chosen_rel']],
            'n_classes': quot['n_classes'], 'probe_checks': quot['probe_checks'],
            'build_checks': quot['build_checks'], 'persistent_bytes': quot['persistent_bytes'],
            'split_slice': {'naive': q3b_sp_naive, 'hier_bt': q3b_sp_bt},
            'general_L16_20': {'naive': q3b_gen_naive, 'hier_bt': q3b_gen_bt},
        },
        'q4a': q4a_sum, 'q4b_f_low': q4b_w1,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


# ---------------------------------------------------------------- Contract Evaluation & Verdict

def evaluate_contract(w1_by_seed, w2_by_seed):
    """Strictly evaluates all 14 frozen sub-bars in docs/memory-interface-v6-track1b-contract.md."""
    w1s = [w1_by_seed[f's{s}'] for s in W1_SEEDS]
    w1lo = [w1_by_seed[f's{s}'] for s in W1_LOW_SEEDS]
    w2s = [w2_by_seed[f's{s}'] for s in W2_SEEDS]

    def mn(xs): return float(np.mean(xs))

    bars = {}
    # R1.1 W1 substrate integrity
    r1_1_miss = all(x['f0.8_b2_misses'] == 0 for x in w1s)
    r1_1_f1 = mn([x['f0.8_spatial_untold_f1_mean'] for x in w1s])
    bars['R1.1_w1_substrate'] = {'pass': r1_1_miss and r1_1_f1 >= 0.990, 'b2_all_zero': r1_1_miss, 'spatial_f1_mean': r1_1_f1}

    # R1.2 DAVI vs HER MAE >= 50% reduction & >= 70% vs L2 on W1, Z1024, D512
    red_w1_her = 1.0 - mn([x['heur_quality']['davi']['mae_all'] for x in w1s]) / mn([x['heur_quality']['her']['mae_all'] for x in w1s])
    red_w1_l2 = 1.0 - mn([x['heur_quality']['davi']['mae_all'] for x in w1s]) / mn([x['heur_quality']['l2']['mae_all'] for x in w1s])
    red_z_her = 1.0 - mn([x['w2a']['Z1024']['heur_quality']['davi']['mae_all'] for x in w2s]) / mn([x['w2a']['Z1024']['heur_quality']['her']['mae_all'] for x in w2s])
    red_z_l2 = 1.0 - mn([x['w2a']['Z1024']['heur_quality']['davi']['mae_all'] for x in w2s]) / mn([x['w2a']['Z1024']['heur_quality']['l2']['mae_all'] for x in w2s])
    red_d_her = 1.0 - mn([x['w2a']['D512']['heur_quality']['davi']['mae_all'] for x in w2s]) / mn([x['w2a']['D512']['heur_quality']['her']['mae_all'] for x in w2s])
    red_d_l2 = 1.0 - mn([x['w2a']['D512']['heur_quality']['davi']['mae_all'] for x in w2s]) / mn([x['w2a']['D512']['heur_quality']['l2']['mae_all'] for x in w2s])
    bars['R1.2_davi_mae'] = {
        'pass': min(red_w1_her, red_z_her, red_d_her) >= 0.50 and min(red_w1_l2, red_z_l2, red_d_l2) >= 0.70,
        'red_her': {'W1': red_w1_her, 'Z1024': red_z_her, 'D512': red_d_her},
        'red_l2': {'W1': red_w1_l2, 'Z1024': red_z_l2, 'D512': red_d_l2},
    }

    # R1.3 Dead-end & code-geometry controls
    hc_w1 = mn([x['q1']['hill_climb_davi']['L16_plus']['valid_rate'] for x in w1s])
    l2_w1 = mn([x['q1']['ida_tt64_l2']['L16_plus']['valid_rate'] for x in w1s])
    her_w1 = mn([x['q1']['ida_tt64_her']['L16_plus']['valid_rate'] for x in w1s])
    l2_z = mn([x['w2a']['Z1024']['q1']['ida_tt64_l2']['L16_plus']['valid_rate'] for x in w2s])
    her_z = mn([x['w2a']['Z1024']['q1']['ida_tt64_her']['L16_plus']['valid_rate'] for x in w2s])
    l2_d = mn([x['w2a']['D512']['q1']['ida_tt64_l2']['L16_plus']['valid_rate'] for x in w2s])
    her_d = mn([x['w2a']['D512']['q1']['ida_tt64_her']['L16_plus']['valid_rate'] for x in w2s])
    bars['R1.3_controls'] = {
        'pass': hc_w1 <= 0.50 and l2_w1 <= 0.35 and her_w1 <= 0.35 and max(l2_z, her_z, l2_d, her_d) <= 0.15,
        'hc_w1': hc_w1, 'l2_w1': l2_w1, 'her_w1': her_w1, 'w2a_max': max(l2_z, her_z, l2_d, her_d),
    }

    # R1.4 W2a Z1024 ida_tt64_w1.5 frontier
    z_bp_c = mn([x['w2a']['Z1024']['q1']['bidir_pohl']['L16_plus']['mean_checks'] for x in w2s])
    z_bp_m = mn([x['w2a']['Z1024']['q1']['bidir_pohl']['L16_plus']['mean_peak_entries'] for x in w2s])
    z_wa_m = mn([x['w2a']['Z1024']['q1']['weighted_a_star_1.5']['L16_plus']['mean_peak_entries'] for x in w2s])
    z_p0_c = mn([x['w2a']['Z1024']['q1']['ida_path_tt0']['L16_plus']['mean_checks'] for x in w2s])
    z_id_v = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['valid_rate'] for x in w2s])
    z_id_i = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['invalid_rate'] for x in w2s])
    z_id_c = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['mean_checks'] for x in w2s])
    z_id_m = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['mean_peak_entries'] for x in w2s])
    z_id_l = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['mean_L_ratio'] for x in w2s])
    z_id_p90 = mn([x['w2a']['Z1024']['q1']['ida_tt64_w1.5']['L16_plus']['p90_L_ratio'] for x in w2s])
    bars['R1.4_w2a_Z1024'] = {
        'pass': (z_id_v >= 0.98 and z_id_i <= 0.01 and z_id_l <= 1.10 and z_id_p90 <= 1.20 and
                 z_bp_c / z_id_c >= 10.0 and z_p0_c / z_id_c >= 3.0 and
                 z_bp_m / z_id_m >= 10.0 and z_wa_m / z_id_m >= 2.5),
        'valid': z_id_v, 'inv': z_id_i, 'L_ratio': z_id_l, 'p90_L': z_id_p90,
        'speedup_vs_bidir': z_bp_c / z_id_c, 'speedup_vs_tt0': z_p0_c / z_id_c,
        'ram_vs_bidir': z_bp_m / z_id_m, 'ram_vs_wa': z_wa_m / z_id_m,
    }

    # R1.5 W2a D512 clean frontier
    d_bp_c = mn([x['w2a']['D512']['q1']['bidir_pohl']['L16_plus']['mean_checks'] for x in w2s])
    d_bp_m = mn([x['w2a']['D512']['q1']['bidir_pohl']['L16_plus']['mean_peak_entries'] for x in w2s])
    d_wa_v = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['valid_rate'] for x in w2s])
    d_wa_i = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['invalid_rate'] for x in w2s])
    d_wa_c = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['mean_checks'] for x in w2s])
    d_wa_m = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['mean_peak_entries'] for x in w2s])
    d_wa_l = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['mean_L_ratio'] for x in w2s])
    d_wa_p90 = mn([x['w2a']['D512']['q1']['weighted_a_star_1.5']['L16_plus']['p90_L_ratio'] for x in w2s])
    d_id_v = mn([x['w2a']['D512']['q1']['ida_tt128_df1']['L16_plus']['valid_rate'] for x in w2s])
    d_id_i = mn([x['w2a']['D512']['q1']['ida_tt128_df1']['L16_plus']['invalid_rate'] for x in w2s])
    d_id_c = mn([x['w2a']['D512']['q1']['ida_tt128_df1']['L16_plus']['mean_checks'] for x in w2s])
    d_id_m = mn([x['w2a']['D512']['q1']['ida_tt128_df1']['L16_plus']['mean_peak_entries'] for x in w2s])
    d_id_l = mn([x['w2a']['D512']['q1']['ida_tt128_df1']['L16_plus']['mean_L_ratio'] for x in w2s])
    bars['R1.5_w2a_D512'] = {
        'pass': (d_wa_v >= 0.98 and d_wa_i <= 0.01 and d_wa_l <= 1.15 and d_wa_p90 <= 1.25 and d_bp_c / d_wa_c >= 8.0 and
                 d_id_v >= 0.92 and d_id_i <= 0.01 and d_id_l <= 1.15 and d_bp_c / d_id_c >= 2.5 and
                 d_bp_m / d_id_m >= 8.0 and d_wa_m / d_id_m >= 2.0),
        'wa': {'valid': d_wa_v, 'inv': d_wa_i, 'L': d_wa_l, 'p90': d_wa_p90, 'vs_bidir': d_bp_c / d_wa_c},
        'ida128': {'valid': d_id_v, 'inv': d_id_i, 'L': d_id_l, 'vs_bidir': d_bp_c / d_id_c,
                   'ram_vs_bidir': d_bp_m / d_id_m, 'ram_vs_wa': d_wa_m / d_id_m},
    }

    # R1.6 W1 RoomsGrid-1024 frontier
    w_bp_c = mn([x['q1']['bidir_pohl']['L16_plus']['mean_checks'] for x in w1s])
    w_bp_m = mn([x['q1']['bidir_pohl']['L16_plus']['mean_peak_entries'] for x in w1s])
    w_wa_v = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['valid_rate'] for x in w1s])
    w_wa_i = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['invalid_rate'] for x in w1s])
    w_wa_c = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['mean_checks'] for x in w1s])
    w_wa_m = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['mean_peak_entries'] for x in w1s])
    w_wa_l = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['mean_L_ratio'] for x in w1s])
    w_wa_p90 = mn([x['q1']['weighted_a_star_1.5']['L16_plus']['p90_L_ratio'] for x in w1s])
    w_id_v = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['valid_rate'] for x in w1s])
    w_id_i = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['invalid_rate'] for x in w1s])
    w_id_c = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['mean_checks'] for x in w1s])
    w_id_m = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['mean_peak_entries'] for x in w1s])
    w_id_l = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['mean_L_ratio'] for x in w1s])
    w_id_p90 = mn([x['q1']['ida_tt128_w1.5']['L16_plus']['p90_L_ratio'] for x in w1s])
    w_p0_c = mn([x['q1']['ida_path_tt0']['L16_plus']['mean_checks'] for x in w1s])
    w_rb_c = mn([x['q1']['rbfs_w1.0']['L16_plus']['mean_checks'] for x in w1s])
    bars['R1.6_w1_frontier'] = {
        'pass': (w_wa_v >= 0.97 and w_wa_i <= 0.02 and w_wa_l <= 1.10 and w_wa_p90 <= 1.20 and
                 w_bp_c / w_wa_c >= 5.0 and w_bp_m / w_wa_m >= 2.5 and
                 w_id_v >= 0.97 and w_id_i <= 0.02 and w_id_l <= 1.15 and w_id_p90 <= 1.30 and
                 w_id_c < w_bp_c and w_p0_c / w_id_c >= 5.0 and w_rb_c / w_id_c >= 5.0 and
                 w_bp_m / w_id_m >= 4.5 and w_wa_m / w_id_m >= 1.5),
        'wa': {'valid': w_wa_v, 'inv': w_wa_i, 'L': w_wa_l, 'p90': w_wa_p90, 'vs_bidir': w_bp_c / w_wa_c, 'ram_vs_bidir': w_bp_m / w_wa_m},
        'ida128_w1.5': {'valid': w_id_v, 'inv': w_id_i, 'L': w_id_l, 'p90': w_id_p90,
                        'vs_bidir': w_bp_c / w_id_c, 'vs_tt0': w_p0_c / w_id_c, 'vs_rbfs': w_rb_c / w_id_c,
                        'ram_vs_bidir': w_bp_m / w_id_m, 'ram_vs_wa': w_wa_m / w_id_m},
    }

    # R2.1 Q2 W1 zero-shot
    q2w_bp = mn([x['q2']['bidir_pohl']['mean_checks'] for x in w1s])
    q2w_id_v = mn([x['q2']['ida_tt64_w1.5_frozen']['valid_rate'] for x in w1s])
    q2w_id_c = mn([x['q2']['ida_tt64_w1.5_frozen']['mean_checks'] for x in w1s])
    q2w_id_lo = mn([x['q2']['ida_tt64_w1.5_frozen']['mean_L_over_Lold'] for x in w1s])
    q2w_id_ln = mn([x['q2']['ida_tt64_w1.5_frozen']['mean_L_ratio'] for x in w1s])
    q2w_wa_v = mn([x['q2']['wa_star_1.5_frozen']['valid_rate'] for x in w1s])
    q2w_wa_c = mn([x['q2']['wa_star_1.5_frozen']['mean_checks'] for x in w1s])
    bars['R2.1_q2_w1'] = {
        'pass': q2w_id_v >= 0.93 and q2w_id_c < q2w_bp and q2w_id_lo < 0.85 and q2w_id_ln <= 1.20 and q2w_wa_v >= 0.93 and q2w_wa_c < q2w_bp,
        'ida': {'valid': q2w_id_v, 'vs_bidir': q2w_bp / q2w_id_c, 'L_old': q2w_id_lo, 'L_new': q2w_id_ln},
        'wa': {'valid': q2w_wa_v, 'vs_bidir': q2w_bp / q2w_wa_c},
    }

    # R2.2 Q2 W2a zero-shot
    q2_ok = True
    q2_det = {}
    for kind in ('Z1024', 'D512'):
        bp = mn([x['w2a'][kind]['q2']['bidir_pohl']['mean_checks'] for x in w2s])
        wa_v = mn([x['w2a'][kind]['q2']['wa_star_1.5_frozen']['valid_rate'] for x in w2s])
        wa_c = mn([x['w2a'][kind]['q2']['wa_star_1.5_frozen']['mean_checks'] for x in w2s])
        wa_lo = mn([x['w2a'][kind]['q2']['wa_star_1.5_frozen']['mean_L_over_Lold'] for x in w2s])
        wa_ln = mn([x['w2a'][kind]['q2']['wa_star_1.5_frozen']['mean_L_ratio'] for x in w2s])
        id_v = mn([x['w2a'][kind]['q2']['ida_tt64_w1.5_frozen']['valid_rate'] for x in w2s])
        id_c = mn([x['w2a'][kind]['q2']['ida_tt64_w1.5_frozen']['mean_checks'] for x in w2s])
        id_ln = mn([x['w2a'][kind]['q2']['ida_tt64_w1.5_frozen']['mean_L_ratio'] for x in w2s])
        ok_k = (wa_v >= 0.98 and bp / wa_c >= 8.0 and wa_lo < 0.70 and wa_ln <= 1.15 and
                id_v >= 0.90 and bp / id_c >= 1.5 and id_ln <= 1.15)
        q2_ok = q2_ok and ok_k
        q2_det[kind] = {'wa_valid': wa_v, 'wa_vs_bidir': bp / wa_c, 'wa_Lold': wa_lo, 'wa_Lnew': wa_ln,
                        'ida_valid': id_v, 'ida_vs_bidir': bp / id_c, 'ida_Lnew': id_ln}
    bars['R2.2_q2_w2a'] = {'pass': q2_ok, **q2_det}

    # R2.3 Q3a Minton macro utility
    m_none = mn([x['q3a']['none']['mean_checks'] for x in w1s])
    m_unp = mn([x['q3a']['unpruned_64']['mean_checks'] for x in w1s])
    m_pru = mn([x['q3a']['mdl_pruned']['mean_checks'] for x in w1s])
    bars['R2.3_q3a_macros'] = {
        'pass': (m_unp / m_none >= 3.0 and m_unp / m_pru >= 3.0 and m_pru / m_none <= 1.15),
        'none': m_none, 'unpruned_64': m_unp, 'mdl_pruned': m_pru,
        'unp_over_none': m_unp / m_none, 'unp_over_pru': m_unp / m_pru, 'pru_over_none': m_pru / m_none,
    }

    # R2.4 Q3b Auto-discovered quotient + backtracking
    q3b_auto = all(x['q3b']['chosen_rel'] == 8 and x['q3b']['n_classes'] == 16 for x in w1s)
    q3b_sp_n = mn([x['q3b']['split_slice']['naive']['valid_rate'] for x in w1s])
    q3b_sp_b = mn([x['q3b']['split_slice']['hier_bt']['valid_rate'] for x in w1s])
    q3b_sp_l = mn([x['q3b']['split_slice']['hier_bt']['mean_L_ratio'] for x in w1s])
    q3b_gn_b = mn([x['q3b']['general_L16_20']['hier_bt']['valid_rate'] for x in w1s])
    bars['R2.4_q3b_quotient'] = {
        'pass': q3b_auto and q3b_sp_n <= 0.65 and q3b_sp_b >= 0.96 and q3b_sp_l <= 1.10 and q3b_gn_b >= 0.94,
        'auto_all_5': q3b_auto, 'split_naive': q3b_sp_n, 'split_bt': q3b_sp_b, 'split_L': q3b_sp_l, 'gen_bt': q3b_gn_b,
    }

    # R3.1 Q4a Intensional goals
    q4a_v = mn([x['q4a']['ac3_guided']['valid_gt_rate'] for x in w1s])
    q4a_dm = mn([x['q4a']['ac3_guided']['mean_dense_mats'] for x in w1s])
    q4a_c = mn([x['q4a']['ac3_guided']['mean_total_checks'] for x in w1s])
    q4a_u = mn([x['q4a']['uninformed_pred']['mean_total_checks'] for x in w1s])
    q4a_n = mn([x['q4a']['naive_dense_guided']['mean_total_checks'] for x in w1s])
    bars['R3.1_q4a_intensional'] = {
        'pass': q4a_v >= 0.96 and q4a_dm == 0.0 and q4a_u / q4a_c >= 4.0 and q4a_n / q4a_c >= 2.5,
        'valid_gt': q4a_v, 'dense_mats': q4a_dm, 'vs_uninf': q4a_u / q4a_c, 'vs_naive': q4a_n / q4a_c,
    }

    # R3.2 Q4b D512 raw noisy-hop safety (5 seeds)
    d4_bp_i = mn([x['w2a']['D512_raw_q4b']['results']['bidir_pohl']['invalid_rate'] for x in w2s])
    d4_df_v = mn([x['w2a']['D512_raw_q4b']['results']['dfbnb_beta4']['valid_rate'] for x in w2s])
    d4_df_i = mn([x['w2a']['D512_raw_q4b']['results']['dfbnb_beta4']['invalid_rate'] for x in w2s])
    d4_id_v = mn([x['w2a']['D512_raw_q4b']['results']['ida_tt64_b4']['valid_rate'] for x in w2s])
    d4_id_i = mn([x['w2a']['D512_raw_q4b']['results']['ida_tt64_b4']['invalid_rate'] for x in w2s])
    df_red = 1.0 - d4_df_i / max(1e-9, d4_bp_i)
    id_red = 1.0 - d4_id_i / max(1e-9, d4_bp_i)
    bars['R3.2_q4b_D512_raw'] = {
        'pass': df_red >= 0.75 and d4_df_v >= 0.80 and id_red >= 0.70 and d4_id_v >= 0.75,
        'bidir_inv': d4_bp_i, 'dfbnb_b4_valid': d4_df_v, 'dfbnb_b4_inv': d4_df_i, 'dfbnb_inv_red': df_red,
        'ida_b4_valid': d4_id_v, 'ida_b4_inv': d4_id_i, 'ida_inv_red': id_red,
    }

    # R3.3 Q4b W1 f=0.20 noisy-hop safety (3 seeds)
    w4_bp_i = mn([x['q4b_f_low']['results']['bidir_pohl']['invalid_rate'] for x in w1lo])
    w4_id_i = mn([x['q4b_f_low']['results']['ida_tt64_b8_t5']['invalid_rate'] for x in w1lo])
    w4_id_v = mn([x['q4b_f_low']['results']['ida_tt64_b8_t5']['valid_rate'] for x in w1lo])
    w4_red = 1.0 - w4_id_i / max(1e-9, w4_bp_i)
    bars['R3.3_q4b_W1_f020'] = {
        'pass': w4_red >= 0.75,
        'bidir_inv': w4_bp_i, 'ida_b8_inv': w4_id_i, 'ida_b8_valid': w4_id_v, 'inv_red': w4_red,
    }

    # R3.4 Q5 W2b expander negative control (5 seeds)
    q5_sp = mn([x['w2b']['ida_speedup_vs_bidir'] for x in w2s])
    bars['R3.4_q5_expander'] = {'pass': q5_sp <= 1.20, 'ida_speedup_vs_bidir': q5_sp}

    r1_ok = all(bars[k]['pass'] for k in ('R1.1_w1_substrate', 'R1.2_davi_mae', 'R1.3_controls',
                                          'R1.4_w2a_Z1024', 'R1.5_w2a_D512', 'R1.6_w1_frontier'))
    r2_ok = all(bars[k]['pass'] for k in ('R2.1_q2_w1', 'R2.2_q2_w2a', 'R2.3_q3a_macros', 'R2.4_q3b_quotient'))
    r3_ok = all(bars[k]['pass'] for k in ('R3.1_q4a_intensional', 'R3.2_q4b_D512_raw',
                                          'R3.3_q4b_W1_f020', 'R3.4_q5_expander'))
    n_pass = sum(int(v['pass']) for v in bars.values())
    n_tot = len(bars)
    n_read = int(r1_ok) + int(r2_ok) + int(r3_ok)
    if n_read == 3:
        verdict = 'CONFIRMED'
    elif n_read >= 2 or (n_pass / n_tot) >= 0.80:
        verdict = 'PARTIAL'
    else:
        verdict = 'REJECTED'

    return {
        'verdict': verdict,
        'readings': {'Reading_1': r1_ok, 'Reading_2': r2_ok, 'Reading_3': r3_ok},
        'sub_bars_passed': n_pass, 'sub_bars_total': n_tot,
        'bars': bars,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('w2', 'w1', 'combine', 'all'), default='all')
    args = ap.parse_args()

    torch.set_num_threads(4)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    w2_cache = RUN_DIR / 'part_w2_556_560.json.gz'
    w1_cache = RUN_DIR / 'part_w1_561_565.json.gz'

    if args.part in ('w2', 'all'):
        t0, c0 = time.perf_counter(), time.process_time()
        w2_res = {}
        for s in W2_SEEDS:
            w2_res[f's{s}'] = eval_w2_seed(s)
        pack = {'per_seed': w2_res, 'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}
        with gzip.GzipFile(w2_cache, 'wb', mtime=0) as f:
            f.write(json.dumps(pack, indent=2, sort_keys=True).encode('utf-8'))
        print(f'\nSaved W2 confirmation cache to {w2_cache} ({pack["wall_seconds"]:.1f}s)', flush=True)

    if args.part in ('w1', 'all'):
        t0, c0 = time.perf_counter(), time.process_time()
        w1_res = {}
        for idx, s in enumerate(W1_SEEDS):
            w1_res[f's{s}'] = eval_w1_seed(s, run_live_check=(idx == 0))
        pack = {'per_seed': w1_res, 'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}
        with gzip.GzipFile(w1_cache, 'wb', mtime=0) as f:
            f.write(json.dumps(pack, indent=2, sort_keys=True).encode('utf-8'))
        print(f'\nSaved W1 confirmation cache to {w1_cache} ({pack["wall_seconds"]:.1f}s)', flush=True)

    if args.part in ('combine', 'all'):
        with gzip.open(w2_cache, 'rb') as f:
            w2_pack = json.loads(f.read().decode('utf-8'))
        with gzip.open(w1_cache, 'rb') as f:
            w1_pack = json.loads(f.read().decode('utf-8'))
        judgement = evaluate_contract(w1_pack['per_seed'], w2_pack['per_seed'])

        sci = {
            'study': NAME,
            'contract_doc': str(CONTRACT_DOC.relative_to(MI.ROOT)),
            'contract_doc_sha256': sha256_file(CONTRACT_DOC),
            'w1_seeds': list(W1_SEEDS), 'w1_low_seeds': list(W1_LOW_SEEDS), 'w2_seeds': list(W2_SEEDS),
            'judgement': judgement,
            'w1': PL.strip_timing(w1_pack['per_seed']),
            'w2': PL.strip_timing(w2_pack['per_seed']),
        }
        sci_path = Path(str(REPORT) + '.json.gz')
        sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
        sci_sha = hashlib.sha256(sci_bytes).hexdigest()
        sci_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
            f.write(sci_bytes)

        ru = resource.getrusage(resource.RUSAGE_SELF)
        gpu_walls_08 = {k: v['f0.8_views3_gpu_wall'] for k, v in w1_pack['per_seed'].items()}
        gpu_walls_20 = {k: v['q4b_f_low']['views3_gpu_wall'] for k, v in w1_pack['per_seed'].items() if v.get('q4b_f_low')}
        runtime = {
            'study': NAME, 'command': ' '.join(sys.argv),
            'script_sha256': sha256_file(__file__), 'scientific_json_sha256': sci_sha,
            **P.git_info(),
            'environment': {
                'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
                'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
                'device': 'cpu (eval) + NVIDIA GeForce GTX 1650 (W1 views3 training)', 'dtype_params': 'float32',
            },
            'timing': {
                'w2_eval_wall_seconds': w2_pack['wall_seconds'], 'w2_eval_cpu_seconds': w2_pack['cpu_seconds'],
                'w1_eval_wall_seconds': w1_pack['wall_seconds'], 'w1_eval_cpu_seconds': w1_pack['cpu_seconds'],
                'w1_gpu_f0.8_wall_seconds': gpu_walls_08, 'w1_gpu_f0.20_wall_seconds': gpu_walls_20,
                'w1_gpu_total_wall_seconds': float(sum(gpu_walls_08.values()) + sum(gpu_walls_20.values())),
                'w1_s561_live_latency': w1_pack['per_seed']['s561']['live_latency'],
            },
            'max_rss_kb': ru.ru_maxrss,
        }
        rt_path = Path(str(REPORT) + '-runtime.json')
        rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True))

        print(f'\n================ TRACK 1b CONFIRMATION VERDICT: {judgement["verdict"]} '
              f'({judgement["sub_bars_passed"]}/{judgement["sub_bars_total"]} sub-bars) ================', flush=True)
        for bk, bv in judgement['bars'].items():
            print(f'  [{"PASS" if bv["pass"] else "FAIL"}] {bk}: {bv}', flush=True)
        print(f'Saved {sci_path} (sha={sci_sha[:12]}) and {rt_path}', flush=True)


if __name__ == '__main__':
    main()
