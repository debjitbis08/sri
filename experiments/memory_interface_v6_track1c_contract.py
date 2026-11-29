"""Step 3 / Track 1c zero-training confirmation contract on views3 + B2-inter (fresh seeds 556-560).

Contract: docs/memory-interface-v6-track1c-contract.md (frozen before running).

Evaluates the 10 already-saved fresh-seed confirmation checkpoints from
runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt
with zero new training and zero hyperparameter tuning on 556-560:

  Reading 1  f = 0.8 Selective AC-3 / MAC on multi-variable conjunctive & cyclic CSPs
             (Q1_conj2, Q2_cycle3, Q3_diamond4, Q4_rev3, Q5_unsat; 240 queries/seed = 1,200 total).
  Reading 2  f = 0.05 False-negative fragility vs soft min-sum log-odds belief propagation
             (F1_perm_conj2, F2_mixed_cycle3, F3_chain4_noisy, F4_unsat_f05; 256 queries/seed = 1,280 total;
             gated by v3_margin_pos at frozen tau = 2.71, explicit provenance noted in contract).
  Reading 3  Working-memory slate saturation (m in {16, 32, 64} parallel Boolean squaring vs
             full-graph N=1024 closure and single-pair bidir BFS: S1, S2, S3 with r24+r25 order transitivity).

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1c_contract
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track1c_contract
"""
import gc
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

from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_contract as TC
from experiments import memory_interface_v6_track1_f05_margin_followup as MF
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track1c_pilot as P1C

SW, MI = SP.SW, SP.MI
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEEDS = (556,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
NAME = 'memory-interface-v6-track1c-contract' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-track1c-contract.md'

# Frozen hyperparameters (all fixed from pilot seed 520; zero tuning on 556-560)
TAU_V3_MARGIN_POS = 2.71
M_PROBE = 256
TAU_UNSAT = 5.5
TAU_REL_BASELINE = 1.75
UNARY_PRUNE = 8.0
MAX_POOL = 48
BP_ITERS = 20
DAMPING = 0.5
SLATE_SIZES = (16, 32, 64)

N_Q_P1 = 12 if SMOKE else 48
N_Q_P2 = 12 if SMOKE else 64
N_Q_S1 = 16 if SMOKE else 64
N_Q_S2 = 12 if SMOKE else 48
N_Q_S3 = 8 if SMOKE else 32


# ---------------------------------------------------------------- Part 1 (per seed)

def eval_part1_seed(pack08, seed, run_live_bench=False):
    t0, c0 = time.perf_counter(), time.process_time()
    Rn = pack08['Rn']
    gt_oracle = P1C.RelationOracle.from_ground_truth(Rn)
    v3_oracle = P1C.RelationOracle.from_pack(pack08, live=False)

    # Assert exact pointwise CompiledView agreement on every seed
    pw_max_diff = 0.0
    for r in (0, 12, 20, 22, 24):
        src_s = [0, 7, 31, 100, 511]
        dst_s = [1, 15, 63, 255, 700, 1023]
        lg_live, _ = P1C.live_views3_pointwise(pack08['cv_fwd'], pack08['w'], r, src_s, dst_s)
        lg_pre = pack08['v3m_fwd']['l_lpm'][r].numpy()[np.ix_(src_s, dst_s)]
        assert np.array_equal(lg_live > 0, lg_pre > 0), f'Pointwise sign flip s={seed} r={r}'
        pw_max_diff = max(pw_max_diff, float(np.max(np.abs(lg_live - lg_pre))))
    assert pw_max_diff < 1e-3, f'Pointwise CompiledView mismatch s={seed}: {pw_max_diff}'

    fams = P1C.generate_part1_queries(Rn, gt_oracle, seed, N_Q_P1)
    arms = [
        ('naive_fifo_b2',            dict(selective=False, use_pointwise=False, allow_split=True)),
        ('selective_ac3_b2_only',    dict(selective=True,  use_pointwise=False, allow_split=True)),
        ('selective_ac3_pw_nosplit', dict(selective=True,  use_pointwise=True,  allow_split=False)),
        ('mac_selective',            dict(selective=True,  use_pointwise=True,  allow_split=True)),
    ]

    by_fam = {}
    for fname, qs in fams.items():
        fam_out = {}
        is_sat_fam = (fname != 'Q5_unsat')
        for aname, kw in arms:
            valid_sols = false_sats = spurious_unsats = ac3_solved = ac3_stalled = truncs = 0
            splits_l, checks_l, pw_l, b2_l, dense_b2_l = [], [], [], [], []
            for q in qs:
                res = P1C.solve_csp_mac(q, v3_oracle, **kw)
                if res['truncated']:
                    truncs += 1
                if res['ac3_solved']:
                    ac3_solved += 1
                if res['ac3_stalled']:
                    ac3_stalled += 1
                splits_l.append(res['splits'])
                checks_l.append(res['checks'])
                pw_l.append(res['pw_calls'])
                b2_l.append(res['b2_calls'])
                dense_b2_l.append(res['dense_b2_calls'])
                if is_sat_fam:
                    if res['sat'] is True:
                        if P1C.verify_assignment_gt(q, res['assignment'], Rn):
                            valid_sols += 1
                        else:
                            false_sats += 1
                    elif res['sat'] is False:
                        spurious_unsats += 1
                else:
                    if res['sat'] is True:
                        false_sats += 1
                    elif res['sat'] is False:
                        valid_sols += 1
            nq = len(qs)
            fam_out[aname] = {
                'n': nq, 'exact_rate': valid_sols / nq, 'false_sat_rate': false_sats / nq,
                'spurious_unsat_rate': spurious_unsats / nq, 'ac3_solved_rate': ac3_solved / nq,
                'ac3_stalled_rate': ac3_stalled / nq, 'mean_splits': float(np.mean(splits_l)),
                'mean_checks': float(np.mean(checks_l)), 'median_checks': float(np.median(checks_l)),
                'mean_pw_calls': float(np.mean(pw_l)), 'mean_b2_calls': float(np.mean(b2_l)),
                'mean_dense_b2_calls': float(np.mean(dense_b2_l)), 'truncated': truncs,
            }
        fam_out['check_speedup_mac_vs_naive'] = float(
            fam_out['naive_fifo_b2']['mean_checks'] / max(fam_out['mac_selective']['mean_checks'], 1e-9))
        fam_out['check_speedup_mac_vs_sel_b2'] = float(
            fam_out['selective_ac3_b2_only']['mean_checks'] / max(fam_out['mac_selective']['mean_checks'], 1e-9))
        by_fam[fname] = fam_out

    sat_fams = ('Q1_conj2', 'Q2_cycle3', 'Q3_diamond4', 'Q4_rev3')
    agg = {}
    for aname, _ in arms:
        agg[aname] = {
            'exact_rate': float(np.mean([by_fam[f][aname]['exact_rate'] for f in sat_fams])),
            'false_sat_rate': float(np.mean([by_fam[f][aname]['false_sat_rate'] for f in sat_fams])),
            'spurious_unsat_rate': float(np.mean([by_fam[f][aname]['spurious_unsat_rate'] for f in sat_fams])),
            'ac3_stalled_rate': float(np.mean([by_fam[f][aname]['ac3_stalled_rate'] for f in sat_fams])),
            'mean_splits': float(np.mean([by_fam[f][aname]['mean_splits'] for f in sat_fams])),
            'mean_checks': float(np.mean([by_fam[f][aname]['mean_checks'] for f in sat_fams])),
            'mean_dense_b2_calls': float(np.mean([by_fam[f][aname]['mean_dense_b2_calls'] for f in sat_fams])),
        }
    agg['check_speedup_mac_vs_naive'] = float(
        agg['naive_fifo_b2']['mean_checks'] / max(agg['mac_selective']['mean_checks'], 1e-9))
    agg['check_speedup_mac_vs_sel_b2'] = float(
        agg['selective_ac3_b2_only']['mean_checks'] / max(agg['mac_selective']['mean_checks'], 1e-9))

    live_bench = None
    live_agreement = None
    if run_live_bench:
        live_oracle = P1C.RelationOracle.from_pack(pack08, live=True)
        bench_qs = [fams[f][i] for f in sat_fams for i in range(2)]
        agree = 0
        for q in bench_qs:
            r_pre = P1C.solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True)
            r_liv = P1C.solve_csp_mac(q, live_oracle, selective=True, use_pointwise=True, allow_split=True)
            if r_pre['sat'] == r_liv['sat'] and r_pre['assignment'] == r_liv['assignment'] and r_pre['checks'] == r_liv['checks']:
                agree += 1
        assert agree == len(bench_qs), f'Part 1 live mismatch s={seed}: {agree}/{len(bench_qs)}'
        live_agreement = f'{agree}/{len(bench_qs)}'
        live_bench = {}
        for aname, kw in (('mac_selective', dict(selective=True, use_pointwise=True, allow_split=True)),
                          ('naive_fifo_b2', dict(selective=False, use_pointwise=False, allow_split=True))):
            for q in bench_qs[:2]:
                P1C.solve_csp_mac(q, live_oracle, **kw)
            n_rep = 3 if aname == 'naive_fifo_b2' else 5
            rep_ms = []
            tot_chk = 0
            for _ in range(n_rep):
                tb0 = time.perf_counter()
                tot_chk = 0
                for q in bench_qs:
                    tot_chk += P1C.solve_csp_mac(q, live_oracle, **kw)['checks']
                rep_ms.append((time.perf_counter() - tb0) * 1000.0 / len(bench_qs))
            live_bench[aname] = {
                'n_queries': len(bench_qs), 'repeats': n_rep,
                'median_ms_per_query': float(np.median(rep_ms)),
                'min_ms_per_query': float(np.min(rep_ms)),
                'max_ms_per_query': float(np.max(rep_ms)),
                'mean_checks': float(tot_chk / len(bench_qs)),
            }
        live_bench['live_wall_speedup_mac_vs_naive'] = float(
            live_bench['naive_fifo_b2']['median_ms_per_query'] /
            max(live_bench['mac_selective']['median_ms_per_query'], 1e-9))

    return {
        'pw_max_abs_diff': pw_max_diff, 'live_agreement': live_agreement,
        'by_family': by_fam, 'sat_aggregate': agg, 'live_benchmark': live_bench,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


# ---------------------------------------------------------------- Part 2 (per seed)

def eval_part2_seed(pack05, seed, run_live_check=False):
    t0, c0 = time.perf_counter(), time.process_time()
    Rn = pack05['Rn']
    gt_oracle = P1C.RelationOracle.from_ground_truth(Rn)
    v3_oracle = P1C.RelationOracle.from_pack(pack05, live=False)

    # Gate verification: full-n and live m_probe=256 v3_margin_pos (tau = 2.71)
    sig05 = P.compute_relation_signals(pack05, None)
    mpos_full = sig05['margin_pos']
    trusted_full = [r for r in range(26) if mpos_full[r] >= TAU_V3_MARGIN_POS]
    gate_acc_full = sum(1 for r in range(26) if (r in trusted_full) == (r in P1C.LEARNABLE_F05)) / 26.0

    rng_p = np.random.default_rng(seed * 100 + 17)
    probe_idx = np.sort(rng_p.choice(N, M_PROBE, replace=False))
    mpos_p256, p256_rt = MF.live_v3_margin_pos_probe(pack05['cv_fwd'], pack05['w'], probe_idx)
    trusted_p256 = [r for r in range(26) if mpos_p256[r] >= TAU_V3_MARGIN_POS]
    gate_acc_p256 = sum(1 for r in range(26) if (r in trusted_p256) == (r in P1C.LEARNABLE_F05)) / 26.0

    fams = P1C.generate_part2_queries(Rn, gt_oracle, seed, N_Q_P2)
    sat_fams = ('F1_perm_conj2', 'F2_mixed_cycle3', 'F3_chain4_noisy')

    arm_names = ('hard_mac_gated', 'relaxed_thresh_mac', 'soft_bp_pure', 'soft_bp_decimate', 'hard_then_soft_bp')
    by_arm = {a: {} for a in arm_names}

    sat_e_dec, unsat_e_dec = [], []
    sat_e_pure, unsat_e_pure = [], []

    for fname, qs in fams.items():
        is_sat = (fname != 'F4_unsat_f05')
        acc = {a: {'valid': 0, 'fsat': 0, 'sunsat': 0, 'checks': [], 'db2': [], 'max_pool': []} for a in arm_names}

        for q in qs:
            # 1. Hard MAC (l > 0)
            rh = P1C.solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True, thresh=0.0)
            # 2. Relaxed threshold MAC (frozen tau_rel = 1.75)
            rr = P1C.solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True,
                                   thresh=-TAU_REL_BASELINE)
            # 3 & 4. Soft min-sum BP (pure & decimate in one call)
            rb = P1C.solve_csp_soft_bp(q, v3_oracle, tau_unsat=TAU_UNSAT, bp_iters=BP_ITERS, damping=DAMPING,
                                       decimate=True, max_pool=MAX_POOL, unary_prune=UNARY_PRUNE)

            if is_sat:
                sat_e_dec.append(-rb['energy'])
                sat_e_pure.append(-rb['pure_energy'])
            else:
                unsat_e_dec.append(-rb['energy'])
                unsat_e_pure.append(-rb['pure_energy'])

            # Record hard_mac_gated
            acc['hard_mac_gated']['checks'].append(rh['checks'])
            acc['hard_mac_gated']['db2'].append(rh['dense_b2_calls'])
            if is_sat:
                if rh['sat'] and P1C.verify_assignment_gt(q, rh['assignment'], Rn):
                    acc['hard_mac_gated']['valid'] += 1
                elif rh['sat']:
                    acc['hard_mac_gated']['fsat'] += 1
                else:
                    acc['hard_mac_gated']['sunsat'] += 1
            else:
                if rh['sat']:
                    acc['hard_mac_gated']['fsat'] += 1
                else:
                    acc['hard_mac_gated']['valid'] += 1

            # Record relaxed_thresh_mac
            acc['relaxed_thresh_mac']['checks'].append(rr['checks'])
            acc['relaxed_thresh_mac']['db2'].append(rr['dense_b2_calls'])
            if is_sat:
                if rr['sat'] and P1C.verify_assignment_gt(q, rr['assignment'], Rn):
                    acc['relaxed_thresh_mac']['valid'] += 1
                elif rr['sat']:
                    acc['relaxed_thresh_mac']['fsat'] += 1
                else:
                    acc['relaxed_thresh_mac']['sunsat'] += 1
            else:
                if rr['sat']:
                    acc['relaxed_thresh_mac']['fsat'] += 1
                else:
                    acc['relaxed_thresh_mac']['valid'] += 1

            # Record soft_bp_pure & soft_bp_decimate
            for an, e_val, asgn in (('soft_bp_pure', rb['pure_energy'], rb['pure_assignment']),
                                    ('soft_bp_decimate', rb['energy'], rb['raw_assignment'])):
                acc[an]['checks'].append(rb['checks'])
                acc[an]['db2'].append(rb['dense_b2_calls'])
                acc[an]['max_pool'].append(max(rb['pool_sizes']) if rb['pool_sizes'] else 0)
                pred_sat = (e_val <= TAU_UNSAT)
                if is_sat:
                    if pred_sat and P1C.verify_assignment_gt(q, asgn, Rn):
                        acc[an]['valid'] += 1
                    elif pred_sat:
                        acc[an]['fsat'] += 1
                    else:
                        acc[an]['sunsat'] += 1
                else:
                    if pred_sat:
                        acc[an]['fsat'] += 1
                    else:
                        acc[an]['valid'] += 1

            # 5. 2-stage fallback: hard_mac_gated first; invoke soft_bp_decimate ONLY if hard returns UNSAT
            if rh['sat']:
                fb_sat, fb_asgn = True, rh['assignment']
                fb_chk = rh['checks']
                fb_db2 = rh['dense_b2_calls']
            else:
                fb_sat = (rb['energy'] <= TAU_UNSAT)
                fb_asgn = rb['raw_assignment'] if fb_sat else None
                fb_chk = rh['checks'] + rb['checks']
                fb_db2 = rh['dense_b2_calls'] + rb['dense_b2_calls']
            acc['hard_then_soft_bp']['checks'].append(fb_chk)
            acc['hard_then_soft_bp']['db2'].append(fb_db2)
            if is_sat:
                if fb_sat and P1C.verify_assignment_gt(q, fb_asgn, Rn):
                    acc['hard_then_soft_bp']['valid'] += 1
                elif fb_sat:
                    acc['hard_then_soft_bp']['fsat'] += 1
                else:
                    acc['hard_then_soft_bp']['sunsat'] += 1
            else:
                if fb_sat:
                    acc['hard_then_soft_bp']['fsat'] += 1
                else:
                    acc['hard_then_soft_bp']['valid'] += 1

        nq = len(qs)
        for an in arm_names:
            d = acc[an]
            by_arm[an][fname] = {
                'n': nq, 'valid_rate': d['valid'] / nq, 'false_sat_rate': d['fsat'] / nq,
                'spurious_unsat_rate': d['sunsat'] / nq,
                'mean_checks': float(np.mean(d['checks'])),
                'mean_dense_b2_calls': float(np.mean(d['db2'])),
                'mean_max_pool': float(np.mean(d['max_pool'])) if d['max_pool'] else None,
            }

    summary = {}
    for an in arm_names:
        summary[an] = {
            'sat_valid_mean': float(np.mean([by_arm[an][f]['valid_rate'] for f in sat_fams])),
            'sat_spurious_unsat_mean': float(np.mean([by_arm[an][f]['spurious_unsat_rate'] for f in sat_fams])),
            'sat_false_assign_mean': float(np.mean([by_arm[an][f]['false_sat_rate'] for f in sat_fams])),
            'unsat_false_sat': by_arm[an]['F4_unsat_f05']['false_sat_rate'],
            'sat_mean_checks': float(np.mean([by_arm[an][f]['mean_checks'] for f in sat_fams])),
            'all_mean_checks': float(np.mean([by_arm[an][f]['mean_checks'] for f in fams])),
            'sat_mean_dense_b2_calls': float(np.mean([by_arm[an][f]['mean_dense_b2_calls'] for f in sat_fams])),
            'by_family': by_arm[an],
        }

    auroc_dec = P.binary_auroc(sat_e_dec + unsat_e_dec, [1] * len(sat_e_dec) + [0] * len(unsat_e_dec))
    auroc_pure = P.binary_auroc(sat_e_pure + unsat_e_pure, [1] * len(sat_e_pure) + [0] * len(unsat_e_pure))

    live_agreement = None
    if run_live_check:
        live_oracle05 = P1C.RelationOracle.from_pack(pack05, live=True)
        live_qs = [fams[f][i] for f in ('F1_perm_conj2', 'F2_mixed_cycle3', 'F3_chain4_noisy', 'F4_unsat_f05') for i in range(2)]
        agree = 0
        for q in live_qs:
            r_pre = P1C.solve_csp_soft_bp(q, v3_oracle, tau_unsat=TAU_UNSAT, bp_iters=BP_ITERS, damping=DAMPING,
                                          decimate=True, max_pool=MAX_POOL, unary_prune=UNARY_PRUNE)
            r_liv = P1C.solve_csp_soft_bp(q, live_oracle05, tau_unsat=TAU_UNSAT, bp_iters=BP_ITERS, damping=DAMPING,
                                          decimate=True, max_pool=MAX_POOL, unary_prune=UNARY_PRUNE)
            if (r_pre['sat'] == r_liv['sat'] and r_pre['assignment'] == r_liv['assignment'] and
                    abs(r_pre['energy'] - r_liv['energy']) < 1e-4):
                agree += 1
        assert agree == len(live_qs), f'Part 2 live mismatch s={seed}: {agree}/{len(live_qs)}'
        live_agreement = f'{agree}/{len(live_qs)}'

    return {
        'v3_margin_pos_gate_acc_full': gate_acc_full,
        'v3_margin_pos_gate_acc_p256': gate_acc_p256,
        'v3_margin_pos_p256_probe_wall': p256_rt['wall_seconds'],
        'live_agreement': live_agreement,
        'soft_bp_sat_vs_unsat_auroc': {'decimate': auroc_dec, 'pure': auroc_pure},
        'arms': summary,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


# ---------------------------------------------------------------- Part 3 (per seed, corrected r24+r25 order transitivity)

def eval_part3_seed(pack08, pack05, seed, run_cpu_bench=False):
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 100 + 43)
    Rn = pack08['Rn']
    pf08 = pack08['pred_fwd'].numpy()
    pb08 = pack08['pred_bwd'].numpy()
    cf08 = pack08['v3m_fwd']['b2_lpm'].numpy().sum(2)
    cb08 = pack08['v3m_bwd']['b2_lpm'].numpy().sum(2)

    full_k_ref = 6
    full_bit_ops_ref = full_k_ref * (N ** 3)
    full_word_ops_ref = full_k_ref * (N * N * (N // 64))

    s1_rels = (0, 2, 3, 4, 5, 8, 9)
    adj_f_gt = {r: [np.flatnonzero(Rn[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}
    adj_f_08 = {r: [np.flatnonzero(pf08[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}
    adj_b_08 = {r: [np.flatnonzero(pb08[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}

    # S1: Single-relation orbit closure
    s1_queries = []
    for _ in range(N_Q_S1):
        r = int(rng.choice(s1_rels))
        a = int(rng.integers(0, N))
        gt_dist, _ = P1C.full_reach_bfs(adj_f_gt[r], a, max_depth=64)
        s1_queries.append((r, a, set(gt_dist.keys()), max(gt_dist.values())))

    s1_results = {}
    for m in SLATE_SIZES:
        recs, precs, exacts, depths, bit_ops_l, word_ops_l, bfs_chk_l = [], [], [], [], [], [], []
        for r, a, gt_reach, _ in s1_queries:
            slate, bchk, _ = P1C.seed_slate_bfs(adj_f_08[r], adj_b_08[r], a, None, m, bidir=False,
                                                checks_fwd=cf08[r], checks_bwd=cb08[r])
            idx_a = slate.index(a)
            sub_A = pf08[r][np.ix_(slate, slate)]
            clos, steps, bops, wops = P1C.bool_square_closure(sub_A)
            pred_reach = {slate[j] for j in range(len(slate)) if clos[idx_a, j]}
            tp = len(pred_reach & gt_reach)
            recs.append(tp / len(gt_reach))
            precs.append(tp / max(len(pred_reach), 1))
            exacts.append(1.0 if pred_reach == gt_reach else 0.0)
            depths.append(steps)
            bit_ops_l.append(bops)
            word_ops_l.append(wops)
            bfs_chk_l.append(bchk)
        s1_results[f'm{m}'] = {
            'm': m,
            'mean_gt_orbit_size': float(np.mean([len(x[2]) for x in s1_queries])),
            'mean_gt_depth': float(np.mean([x[3] for x in s1_queries])),
            'recall': float(np.mean(recs)), 'precision': float(np.mean(precs)),
            'exact_orbit_rate': float(np.mean(exacts)),
            'mean_squaring_steps': float(np.mean(depths)),
            'mean_bit_ops': float(np.mean(bit_ops_l)),
            'bit_op_speedup_vs_N1024': float(full_bit_ops_ref / max(np.mean(bit_ops_l), 1.0)),
            'mean_word_ops': float(np.mean(word_ops_l)),
            'word_op_speedup_vs_N1024': float(full_word_ops_ref / max(np.mean(word_ops_l), 1.0)),
            'mean_seed_b2_checks': float(np.mean(bfs_chk_l)),
        }

    # S2: Bridge-dependent reachability
    s2_graphs = [('perm_set_r12', 12), ('perm_set_r17', 17), ('ball1_r22', 22)]
    s2_depths = (2, 4, 6, 8)
    s2_results = {}
    for gname, r in s2_graphs:
        g_out = {}
        for d_target in s2_depths:
            pairs = []
            tries = 0
            while len(pairs) < N_Q_S2 and tries < N_Q_S2 * 30:
                tries += 1
                a = int(rng.integers(0, N))
                dist, _ = P1C.full_reach_bfs(adj_f_gt[r], a, max_depth=d_target)
                at_d = [u for u, du in dist.items() if du == d_target]
                if at_d:
                    pairs.append((a, int(at_d[rng.integers(0, len(at_d))])))
            bfs_hits, bfs_chks = [], []
            for a, b in pairs:
                hit, chk, _ = P1C.bidir_reach_check(adj_f_08[r], adj_b_08[r], a, b, max_depth=d_target + 2,
                                                    checks_fwd=cf08[r], checks_bwd=cb08[r])
                bfs_hits.append(1.0 if hit else 0.0)
                bfs_chks.append(chk)
            d_out = {
                'n_pairs': len(pairs),
                'bidir_bfs_baseline': {'recall': float(np.mean(bfs_hits)), 'mean_b2_checks': float(np.mean(bfs_chks))},
            }
            for mode in ('one_sided', 'bidir_seeded'):
                bidir_flag = (mode == 'bidir_seeded')
                m_dict = {}
                for m in SLATE_SIZES:
                    hits, bops_l, schks = [], [], []
                    for a, b in pairs:
                        slate, schk, _ = P1C.seed_slate_bfs(adj_f_08[r], adj_b_08[r], a, b, m, bidir=bidir_flag,
                                                            checks_fwd=cf08[r], checks_bwd=cb08[r])
                        ia, ib = slate.index(a), slate.index(b)
                        sub_A = pf08[r][np.ix_(slate, slate)]
                        clos, _, bops, _ = P1C.bool_square_closure(sub_A)
                        hits.append(1.0 if clos[ia, ib] else 0.0)
                        bops_l.append(bops)
                        schks.append(schk)
                    m_dict[f'm{m}'] = {
                        'recall': float(np.mean(hits)),
                        'mean_bit_ops': float(np.mean(bops_l)),
                        'bit_op_speedup_vs_N1024': float(full_bit_ops_ref / max(np.mean(bops_l), 1.0)),
                        'mean_seed_b2_checks': float(np.mean(schks)),
                        'slate_populate_pw_checks': int(m * m),
                    }
                d_out[mode] = m_dict
            g_out[f'd{d_target}'] = d_out
        s2_results[gname] = g_out

    # S3: Multi-relation Horn saturation using true strict orders r24 & r25 (corrected from pilot)
    gt_union_01 = Rn[0] | Rn[1]
    gt_union_star, _, _, _ = P1C.bool_square_closure(gt_union_01, max_steps=3)
    gt_comp_01 = (Rn[0].astype(np.uint32) @ Rn[1].astype(np.uint32)) > 0
    u_gt_adj = [np.flatnonzero(gt_union_01[u]) for u in range(N)]

    s3_results = {}
    for tag, pack in (('f0.8', pack08), ('f0.05', pack05)):
        pf = pack['pred_fwd'].numpy()
        pb = pack['pred_bwd'].numpy()
        cf = pack['v3m_fwd']['b2_lpm'].numpy().sum(2)
        cb = pack['v3m_bwd']['b2_lpm'].numpy().sum(2)
        u_adj_f = [np.flatnonzero((pf[0] | pf[1])[u]) for u in range(N)]
        u_adj_b = [np.flatnonzero((pb[0] | pb[1])[u]) for u in range(N)]
        s3_pairs = []
        tries = 0
        while len(s3_pairs) < N_Q_S3 and tries < N_Q_S3 * 20:
            tries += 1
            a = int(rng.integers(0, N))
            dist, _ = P1C.full_reach_bfs(u_gt_adj, a, max_depth=4)
            at_d = [u for u, du in dist.items() if du in (3, 4)]
            if at_d:
                s3_pairs.append((a, int(at_d[rng.integers(0, len(at_d))])))
        tag_out = {}
        for m in SLATE_SIZES:
            u_rec, u_prec, c01_rec, c01_prec, ord24_v, ord25_v = [], [], [], [], [], []
            for a, b in s3_pairs:
                slate, _, _ = P1C.seed_slate_bfs(u_adj_f, u_adj_b, a, b, m, bidir=True,
                                                 checks_fwd=cf[0] + cf[1], checks_bwd=cb[0] + cb[1])
                ix = np.ix_(slate, slate)
                A0, A1, Ao24, Ao25 = pf[0][ix], pf[1][ix], pf[24][ix], pf[25][ix]
                U_clos, _, _, _ = P1C.bool_square_closure(A0 | A1, max_steps=3)
                C01 = (A0.astype(np.uint32) @ A1.astype(np.uint32)) > 0
                sq24 = (Ao24.astype(np.uint32) @ Ao24.astype(np.uint32)) > 0
                sq25 = (Ao25.astype(np.uint32) @ Ao25.astype(np.uint32)) > 0
                ord24_v.append(float((sq24 & ~Ao24).sum() / max(sq24.sum(), 1)))
                ord25_v.append(float((sq25 & ~Ao25).sum() / max(sq25.sum(), 1)))
                gt_u = gt_union_star[ix]
                gt_c = gt_comp_01[ix]
                tp_u = int((U_clos & gt_u).sum())
                u_rec.append(tp_u / max(int(gt_u.sum()), 1))
                u_prec.append(tp_u / max(int(U_clos.sum()), 1))
                tp_c = int((C01 & gt_c).sum())
                c01_rec.append(tp_c / max(int(gt_c.sum()), 1))
                c01_prec.append(tp_c / max(int(C01.sum()), 1))
            tag_out[f'm{m}'] = {
                'm': m,
                'union_star_slate_recall': float(np.mean(u_rec)),
                'union_star_slate_precision': float(np.mean(u_prec)),
                'comp01_slate_recall': float(np.mean(c01_rec)),
                'comp01_slate_precision': float(np.mean(c01_prec)),
                'order24_transitivity_violation': float(np.mean(ord24_v)),
                'order25_transitivity_violation': float(np.mean(ord25_v)),
                'pw_checks_4rels': int(4 * m * m),
                'pw_check_reduction_vs_full_N': float((4 * N * N) / (4 * m * m)),
            }
        s3_results[tag] = tag_out

    bench = None
    if run_cpu_bench:
        bench = {}
        for m_b in (16, 32, 64, 1024):
            sub = pf08[12][:m_b, :m_b].copy()
            n_rep = 3 if m_b == 1024 else 20
            P1C.bool_square_closure_packed(sub, max_steps=6)
            times = []
            steps_used = 0
            for _ in range(n_rep):
                tb0 = time.perf_counter()
                _, steps_used = P1C.bool_square_closure_packed(sub, max_steps=6)
                times.append((time.perf_counter() - tb0) * 1000.0)
            bench[f'm{m_b}'] = {
                'm': m_b, 'repeats': n_rep, 'steps': steps_used,
                'median_ms': float(np.median(times)), 'min_ms': float(np.min(times)), 'max_ms': float(np.max(times)),
            }
        t_full = bench['m1024']['median_ms']
        for m_b in (16, 32, 64):
            bench[f'm{m_b}']['wall_speedup_vs_N1024'] = float(t_full / max(bench[f'm{m_b}']['median_ms'], 1e-9))

    return {
        'S1_single_orbit': s1_results, 'S2_bridge_reach': s2_results, 'S3_horn_sat': s3_results,
        'cpu_squaring_benchmark': bench,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


# ---------------------------------------------------------------- Aggregation & frozen verdict

def mean_of(vals):
    return float(np.mean(vals))


def aggregate_and_judge(per_seed, live_p1, bench_p3):
    skeys = [f's{s}' for s in SEEDS]
    ns = len(skeys)

    # --- Reading 1 ---
    r1_exact_per_seed = [per_seed[k]['part1']['sat_aggregate']['mac_selective']['exact_rate'] for k in skeys]
    r1_unsat_fsat = mean_of([per_seed[k]['part1']['by_family']['Q5_unsat']['mac_selective']['false_sat_rate'] for k in skeys])
    r1_dense_b2 = mean_of([per_seed[k]['part1']['sat_aggregate']['mac_selective']['mean_dense_b2_calls'] for k in skeys])
    r1_naive_chk = mean_of([per_seed[k]['part1']['sat_aggregate']['naive_fifo_b2']['mean_checks'] for k in skeys])
    r1_sel_b2_chk = mean_of([per_seed[k]['part1']['sat_aggregate']['selective_ac3_b2_only']['mean_checks'] for k in skeys])
    r1_mac_chk = mean_of([per_seed[k]['part1']['sat_aggregate']['mac_selective']['mean_checks'] for k in skeys])
    r1_stall = mean_of([per_seed[k]['part1']['sat_aggregate']['selective_ac3_pw_nosplit']['ac3_stalled_rate'] for k in skeys])
    r1_ac3_exact = mean_of([per_seed[k]['part1']['sat_aggregate']['selective_ac3_pw_nosplit']['exact_rate'] for k in skeys])
    r1_splits = mean_of([per_seed[k]['part1']['sat_aggregate']['mac_selective']['mean_splits'] for k in skeys])
    r1_speedup_naive = r1_naive_chk / max(r1_mac_chk, 1e-9)
    r1_speedup_sel_b2 = r1_sel_b2_chk / max(r1_mac_chk, 1e-9)
    r1_live_ok = (per_seed[skeys[0]]['part1']['live_agreement'] == '8/8' and
                  live_p1['live_wall_speedup_mac_vs_naive'] >= 3.0)

    r1_bars = {
        'sat_exact_ge_0.99': mean_of(r1_exact_per_seed) >= 0.99,
        'all_seeds_exact_ge_0.96': all(v >= 0.96 for v in r1_exact_per_seed),
        'unsat_fsat_le_0.01': r1_unsat_fsat <= 0.01,
        'zero_dense_b2': r1_dense_b2 == 0.0,
        'speedup_vs_naive_ge_40x': r1_speedup_naive >= 40.0,
        'speedup_vs_sel_b2_ge_15x': r1_speedup_sel_b2 >= 15.0,
        'ac3_stalls_ge_0.25': r1_stall >= 0.25,
        'live_s556_agree_and_3x_wall': r1_live_ok,
    }
    r1_pass = all(r1_bars.values())

    # --- Reading 2 ---
    def p2_arm_mean(arm, field):
        return mean_of([per_seed[k]['part2']['arms'][arm][field] for k in skeys])

    r2_hard_valid = p2_arm_mean('hard_mac_gated', 'sat_valid_mean')
    r2_hard_sunsat = p2_arm_mean('hard_mac_gated', 'sat_spurious_unsat_mean')
    r2_rel_valid = p2_arm_mean('relaxed_thresh_mac', 'sat_valid_mean')
    r2_rel_false_asgn = p2_arm_mean('relaxed_thresh_mac', 'sat_false_assign_mean')
    r2_bp_valid_seeds = [per_seed[k]['part2']['arms']['soft_bp_decimate']['sat_valid_mean'] for k in skeys]
    r2_bp_valid = mean_of(r2_bp_valid_seeds)
    r2_bp_sunsat = p2_arm_mean('soft_bp_decimate', 'sat_spurious_unsat_mean')
    r2_bp_false_asgn = p2_arm_mean('soft_bp_decimate', 'sat_false_assign_mean')
    r2_bp_unsat_fsat = p2_arm_mean('soft_bp_decimate', 'unsat_false_sat')
    r2_bp_auroc = mean_of([per_seed[k]['part2']['soft_bp_sat_vs_unsat_auroc']['decimate'] for k in skeys])
    r2_bp_db2 = p2_arm_mean('soft_bp_decimate', 'sat_mean_dense_b2_calls')
    r2_bp_chk = p2_arm_mean('soft_bp_decimate', 'sat_mean_checks')
    r2_fb_valid = p2_arm_mean('hard_then_soft_bp', 'sat_valid_mean')
    r2_fb_chk = p2_arm_mean('hard_then_soft_bp', 'sat_mean_checks')
    r2_sunsat_red = (r2_hard_sunsat - r2_bp_sunsat) / max(r2_hard_sunsat, 1e-9)
    r2_seeds_ge_93 = sum(1 for v in r2_bp_valid_seeds if v >= 0.93)
    r2_min_seeds_req = max(1, ns - 1) if ns > 1 else 1

    r2_bars = {
        'soft_bp_valid_ge_0.95': r2_bp_valid >= 0.95,
        'soft_bp_seeds_ge_0.93': r2_seeds_ge_93 >= r2_min_seeds_req,
        'beat_hard_by_0.10': (r2_bp_valid - r2_hard_valid) >= 0.10,
        'beat_relaxed_by_0.04': (r2_bp_valid - r2_rel_valid) >= 0.04,
        'sat_false_assign_le_0.01': r2_bp_false_asgn <= 0.01,
        'spurious_unsat_red_ge_0.75': r2_sunsat_red >= 0.75,
        'unsat_fsat_le_0.03': r2_bp_unsat_fsat <= 0.03,
        'auroc_ge_0.99': r2_bp_auroc >= 0.99,
        'zero_dense_b2': r2_bp_db2 == 0.0,
        'live_s556_agree_8_of_8': per_seed[skeys[0]]['part2']['live_agreement'] == '8/8',
        'fallback_matches_valid_and_2.5x_checks': (abs(r2_fb_valid - r2_bp_valid) <= 0.01 and
                                                    (r2_bp_chk / max(r2_fb_chk, 1e-9)) >= 2.5),
    }
    r2_pass = all(r2_bars.values())

    # --- Reading 3 ---
    s1_m16 = mean_of([per_seed[k]['part3']['S1_single_orbit']['m16']['recall'] for k in skeys])
    s1_m32 = mean_of([per_seed[k]['part3']['S1_single_orbit']['m32']['recall'] for k in skeys])
    s1_m64 = mean_of([per_seed[k]['part3']['S1_single_orbit']['m64']['recall'] for k in skeys])
    s1_m64_ex = mean_of([per_seed[k]['part3']['S1_single_orbit']['m64']['exact_orbit_rate'] for k in skeys])
    s1_m64_bspd = mean_of([per_seed[k]['part3']['S1_single_orbit']['m64']['bit_op_speedup_vs_N1024'] for k in skeys])

    s2_d6_bidir = mean_of([per_seed[k]['part3']['S2_bridge_reach'][g]['d6']['bidir_seeded']['m32']['recall']
                           for k in skeys for g in ('perm_set_r12', 'perm_set_r17')])
    s2_d6_1side = mean_of([per_seed[k]['part3']['S2_bridge_reach'][g]['d6']['one_sided']['m32']['recall']
                           for k in skeys for g in ('perm_set_r12', 'perm_set_r17')])
    s2_d8_bidir = mean_of([per_seed[k]['part3']['S2_bridge_reach'][g]['d8']['bidir_seeded']['m64']['recall']
                           for k in skeys for g in ('perm_set_r12', 'perm_set_r17')])
    s2_d8_1side = mean_of([per_seed[k]['part3']['S2_bridge_reach'][g]['d8']['one_sided']['m64']['recall']
                           for k in skeys for g in ('perm_set_r12', 'perm_set_r17')])

    s3_f08_uprec = min(mean_of([per_seed[k]['part3']['S3_horn_sat']['f0.8'][f'm{m}']['union_star_slate_precision']
                                for k in skeys]) for m in SLATE_SIZES)
    s3_f08_cprec = min(mean_of([per_seed[k]['part3']['S3_horn_sat']['f0.8'][f'm{m}']['comp01_slate_precision']
                                for k in skeys]) for m in SLATE_SIZES)
    s3_f08_ord24 = max(mean_of([per_seed[k]['part3']['S3_horn_sat']['f0.8'][f'm{m}']['order24_transitivity_violation']
                                for k in skeys]) for m in SLATE_SIZES)
    s3_f08_ord25 = max(mean_of([per_seed[k]['part3']['S3_horn_sat']['f0.8'][f'm{m}']['order25_transitivity_violation']
                                for k in skeys]) for m in SLATE_SIZES)

    r3_bars = {
        's1_monotonic_recall': (s1_m16 < s1_m32 < s1_m64),
        's1_m64_recall_ge_0.99': s1_m64 >= 0.99,
        's1_m64_exact_ge_0.98': s1_m64_ex >= 0.98,
        's1_m64_bit_speedup_ge_20000x': s1_m64_bspd >= 20000.0,
        's1_m64_wall_speedup_ge_500x': bench_p3['m64']['wall_speedup_vs_N1024'] >= 500.0,
        's2_d6_m32_bidir_ge_0.95_1side_le_0.05': (s2_d6_bidir >= 0.95 and s2_d6_1side <= 0.05),
        's2_d8_m64_bidir_ge_0.95_1side_le_0.05': (s2_d8_bidir >= 0.95 and s2_d8_1side <= 0.05),
        's3_f08_prec_ge_0.995': (s3_f08_uprec >= 0.995 and s3_f08_cprec >= 0.995),
        's3_f08_order_viol_le_0.001': (s3_f08_ord24 <= 0.001 and s3_f08_ord25 <= 0.001),
    }
    r3_pass = all(r3_bars.values())

    if r1_pass and r2_pass and r3_pass:
        verdict = 'CONFIRMED'
    elif r1_pass or r2_pass or r3_pass:
        verdict = 'PARTIAL'
    else:
        verdict = 'REJECTED'

    return {
        'verdict': verdict,
        'reading1': {
            'pass': r1_pass, 'bars': r1_bars,
            'sat_exact_mean': mean_of(r1_exact_per_seed), 'sat_exact_per_seed': r1_exact_per_seed,
            'unsat_false_sat_mean': r1_unsat_fsat, 'dense_b2_mean': r1_dense_b2,
            'naive_checks_mean': r1_naive_chk, 'sel_b2_checks_mean': r1_sel_b2_chk, 'mac_checks_mean': r1_mac_chk,
            'speedup_vs_naive': r1_speedup_naive, 'speedup_vs_sel_b2': r1_speedup_sel_b2,
            'ac3_exact_mean': r1_ac3_exact, 'ac3_stall_mean': r1_stall, 'mac_splits_mean': r1_splits,
        },
        'reading2': {
            'pass': r2_pass, 'bars': r2_bars,
            'gate_acc_full_mean': mean_of([per_seed[k]['part2']['v3_margin_pos_gate_acc_full'] for k in skeys]),
            'gate_acc_p256_mean': mean_of([per_seed[k]['part2']['v3_margin_pos_gate_acc_p256'] for k in skeys]),
            'hard_mac_valid_mean': r2_hard_valid, 'hard_mac_spurious_unsat_mean': r2_hard_sunsat,
            'relaxed_mac_valid_mean': r2_rel_valid, 'relaxed_mac_false_assign_mean': r2_rel_false_asgn,
            'soft_bp_dec_valid_mean': r2_bp_valid, 'soft_bp_dec_valid_per_seed': r2_bp_valid_seeds,
            'soft_bp_dec_spurious_unsat_mean': r2_bp_sunsat, 'spurious_unsat_reduction': r2_sunsat_red,
            'soft_bp_dec_false_assign_mean': r2_bp_false_asgn, 'soft_bp_dec_unsat_fsat_mean': r2_bp_unsat_fsat,
            'soft_bp_auroc_mean': r2_bp_auroc, 'soft_bp_checks_mean': r2_bp_chk, 'soft_bp_dense_b2_mean': r2_bp_db2,
            'hard_then_soft_valid_mean': r2_fb_valid, 'hard_then_soft_checks_mean': r2_fb_chk,
            'fallback_check_speedup': r2_bp_chk / max(r2_fb_chk, 1e-9),
        },
        'reading3': {
            'pass': r3_pass, 'bars': r3_bars,
            's1_recall_m16_m32_m64': [s1_m16, s1_m32, s1_m64], 's1_m64_exact': s1_m64_ex,
            's1_m64_bit_speedup': s1_m64_bspd,
            's2_d6_m32_bidir_vs_1side': [s2_d6_bidir, s2_d6_1side],
            's2_d8_m64_bidir_vs_1side': [s2_d8_bidir, s2_d8_1side],
            's3_f08_min_prec_union_comp': [s3_f08_uprec, s3_f08_cprec],
            's3_f08_max_order_viol_24_25': [s3_f08_ord24, s3_f08_ord25],
        },
    }


def strip_timing(obj):
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items()
                if k not in ('wall_seconds', 'cpu_seconds', 'live_benchmark', 'cpu_squaring_benchmark',
                             'v3_margin_pos_p256_probe_wall')}
    return obj


def main():
    torch.set_num_threads(1)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    contract_sha = TC.sha256_file(CONTRACT_DOC)
    exp_shas = TC.expected_ck_shas()
    print(f'=== Track 1c confirmation contract (seeds={SEEDS}, smoke={SMOKE}, contract={contract_sha[:12]}) ===', flush=True)

    per_seed = {}
    seed_timing = {}
    inputs_meta = {}
    live_p1_bench = None
    cpu_p3_bench = None

    for idx, seed in enumerate(SEEDS):
        ts0, cs0 = time.perf_counter(), time.process_time()
        print(f'\n--- Seed {seed} ({idx + 1}/{len(SEEDS)}) ---', flush=True)
        pack08 = TC.load_views3_confirm('0.8', seed, exp_shas[f'f0.8-s{seed}'])
        pack05 = TC.load_views3_confirm('0.05', seed, exp_shas[f'f0.05-s{seed}'])
        inputs_meta[f'f0.8-s{seed}'] = {'file': pack08['ck_file'], 'sha256': pack08['ck_sha'], 'bytes': pack08['ck_bytes']}
        inputs_meta[f'f0.05-s{seed}'] = {'file': pack05['ck_file'], 'sha256': pack05['ck_sha'], 'bytes': pack05['ck_bytes']}

        is_first = (idx == 0)
        p1 = eval_part1_seed(pack08, seed, run_live_bench=is_first)
        p2 = eval_part2_seed(pack05, seed, run_live_check=is_first)
        p3 = eval_part3_seed(pack08, pack05, seed, run_cpu_bench=is_first)
        if is_first:
            live_p1_bench = p1['live_benchmark']
            cpu_p3_bench = p3['cpu_squaring_benchmark']

        per_seed[f's{seed}'] = {
            'sanity': {'f0.8': pack08['sanity'], 'f0.05': pack05['sanity']},
            'part1': p1, 'part2': p2, 'part3': p3,
        }
        seed_timing[f's{seed}'] = {
            'load_f0.8_wall': pack08['load_wall_seconds'], 'load_f0.05_wall': pack05['load_wall_seconds'],
            'part1_wall': p1['wall_seconds'], 'part2_wall': p2['wall_seconds'], 'part3_wall': p3['wall_seconds'],
            'p256_probe_wall': p2['v3_margin_pos_p256_probe_wall'],
            'seed_total_wall': time.perf_counter() - ts0, 'seed_total_cpu': time.process_time() - cs0,
        }

        print(f'  P1: exact={p1["sat_aggregate"]["mac_selective"]["exact_rate"]:.3f} '
              f'unsat_fsat={p1["by_family"]["Q5_unsat"]["mac_selective"]["false_sat_rate"]:.3f} '
              f'chk={p1["sat_aggregate"]["mac_selective"]["mean_checks"]:.1f} '
              f'({p1["sat_aggregate"]["check_speedup_mac_vs_naive"]:.1f}x vs naive)', flush=True)
        a2 = p2['arms']
        print(f'  P2: gate={p2["v3_margin_pos_gate_acc_full"]:.3f}/{p2["v3_margin_pos_gate_acc_p256"]:.3f} '
              f'hard={a2["hard_mac_gated"]["sat_valid_mean"]:.3f} (sU={a2["hard_mac_gated"]["sat_spurious_unsat_mean"]:.3f}) '
              f'rel={a2["relaxed_thresh_mac"]["sat_valid_mean"]:.3f} '
              f'bp={a2["soft_bp_decimate"]["sat_valid_mean"]:.3f} (sU={a2["soft_bp_decimate"]["sat_spurious_unsat_mean"]:.3f}, '
              f'Ufs={a2["soft_bp_decimate"]["unsat_false_sat"]:.3f}, AUROC={p2["soft_bp_sat_vs_unsat_auroc"]["decimate"]:.4f}) '
              f'fb_chk={a2["hard_then_soft_bp"]["sat_mean_checks"]:.1f}', flush=True)
        print(f'  P3: S1 m16/32/64={p3["S1_single_orbit"]["m16"]["recall"]:.3f}/'
              f'{p3["S1_single_orbit"]["m32"]["recall"]:.3f}/{p3["S1_single_orbit"]["m64"]["recall"]:.3f}', flush=True)

        del pack08, pack05
        gc.collect()

    agg = aggregate_and_judge(per_seed, live_p1_bench, cpu_p3_bench)
    print(f'\n=== VERDICT: {agg["verdict"]} (R1={agg["reading1"]["pass"]}, R2={agg["reading2"]["pass"]}, R3={agg["reading3"]["pass"]}) ===', flush=True)
    for rk in ('reading1', 'reading2', 'reading3'):
        fails = [k for k, v in agg[rk]['bars'].items() if not v]
        print(f'  {rk}: pass={agg[rk]["pass"]} fails={fails}', flush=True)

    sci = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'contract_doc': str(CONTRACT_DOC.relative_to(MI.ROOT)),
        'contract_sha256': contract_sha,
        'inputs': inputs_meta,
        'aggregate': agg,
        'per_seed': strip_timing(per_seed),
    }
    sci_path = Path(str(REPORT) + '.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    runtime = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'script_sha256': TC.sha256_file(__file__),
        'contract_sha256': contract_sha,
        'scientific_json_sha256': sci_sha,
        **TC.git_info(),
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
            'device': 'cpu', 'dtype_params': 'float32', 'dtype_readout': 'float64',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'per_seed': seed_timing,
            'peak_rss_kib': int(ru.ru_maxrss),
            'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None,
            'peak_cuda_reason': 'CPU-only zero-training evaluation',
        },
        'benchmarks': {
            'part1_live_compiled_view_s556': live_p1_bench,
            'part3_cpu_squaring_s556': cpu_p3_bench,
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s ({runtime["timing"]["total_wall_seconds"]/60:.2f} min) '
          f'cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
