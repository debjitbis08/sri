"""Step 3 / Track 2a zero-training confirmation contract on views3 vs independently trained views1 (fresh seeds 556-560).

Contract: docs/memory-interface-v6-track2a-contract.md (frozen before running).

Evaluates the 10 already-saved fresh-seed confirmation checkpoints from
runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt
(each containing Domain A = views3 and independently trained Domain B = views1), with
secret random entity permutations sigma in S_1024 and relation permutations pi in S_R
applied to Domain B, plus 5 real non-isomorphic world pairs (s vs s_next):

  Reading 1  Stage I zero-anchor unlabelled relation discovery (k = 0 entity anchors).
  Reading 2  Stage II f = 0.8 entity alignment vs exact Aut-orbit ceilings (discovered pi_hat).
  Reading 3  Stage II f = 0.05 noisy alignment (soft BP vs hard WL) & 5 real non-isomorphic controls.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track2a_contract
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track2a_contract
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

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_contract as TC
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track2a_pilot as T2

SW, P2, MI = SP.SW, SP.P2, SP.MI
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEEDS = (556, 557) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
NAME = 'memory-interface-v6-track2a-contract' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-track2a-contract.md'

# Frozen hyperparameters (all fixed from pilot seed 520; zero tuning on 556-560)
TAU_V3_MARGIN_POS = 2.71
TAU_ISO_EDGE_F1 = 0.80


def load_domain_pair_confirm(tag, seed, exp_sha):
    """Loads coupled confirmation checkpoint f{tag}-s{seed}.pt (SHA-256 verified), extracting:
      Domain A: views3 = [views0[0], views0[1], lin1], w_v3 (linPoE-mix, exact B2-inter)
      Domain B: independently trained peer1 = views1, w_p1 (mix, exact B2-inter).
    Asserts 0 B2-inter misses for both domains and measures latent unalignment |cos(E^A, E^B)|."""
    t0, c0 = time.perf_counter(), time.process_time()
    R, _, _, _, _ = MI.world(seed, N)
    nr = R.shape[0]
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-contract' / 'states' / f'f{tag}-s{seed}.pt'
    actual_sha = TC.sha256_file(ck_path)
    assert actual_sha == exp_sha, f'SHA mismatch for {ck_path}'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)

    z = P2.Routed(nr, seed + 1000, False).z
    # Domain A: views3
    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    vsA = [vs0[0], vs0[1], lin1]
    wA = ck['w_v3'].cpu()
    cvA = DP.compile_peer_views(vsA)
    v3mA = DC.views3_matrices(cvA, wA)
    lA = v3mA['l_lpm']
    predA_t = lA > 0
    missA = int((predA_t & ~v3mA['b2_lpm']).sum().item())
    assert missA == 0, f'Domain A B2-inter miss s={seed} f={tag}: {missA}'
    predA = predA_t.numpy().astype(bool)
    opA = T2.compute_op_norm_profile(cvA, wA)
    mposA = [float(lA[r][predA_t[r]].mean().item()) if predA_t[r].any() else 0.0 for r in range(nr)]

    # Domain B: independently trained views1
    vsB = [DP.ScaledNoiseView(v, z, nr, seed + 2000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vsB, ck['views1']):
        m.load_state_dict(sd); m.eval()
    wB = ck['w_p1'].cpu()
    cvB = DP.compile_peer_views(vsB)
    lB, _, b2B = DP.peer_full_matrices(cvB, wB)
    predB_t = lB > 0
    missB = int((predB_t & ~b2B).sum().item())
    assert missB == 0, f'Domain B B2-inter miss s={seed} f={tag}: {missB}'
    predB = predB_t.numpy().astype(bool)
    opB = T2.compute_op_norm_profile(cvB, wB)

    latent_cos = {}
    for j, vn in enumerate(('lin', 'nl')):
        EA = cvA[j].E
        EB = cvB[j].E
        EA_n = EA / EA.norm(dim=1, keepdim=True).clamp(min=1e-8)
        EB_n = EB / EB.norm(dim=1, keepdim=True).clamp(min=1e-8)
        latent_cos[vn] = float((EA_n * EB_n).sum(1).abs().mean().item())

    return {
        'tag': tag, 'seed': seed, 'Rn': R.cpu().bool().numpy(),
        'predA': predA, 'predB': predB, 'opA': opA, 'opB': opB,
        'mposA': mposA, 'latent_cos': latent_cos,
        'ck_meta': {'file': str(ck_path.relative_to(MI.ROOT)), 'sha256': actual_sha, 'bytes': ck_path.stat().st_size},
        'sanity': {'missA_fwd': missA, 'missB_fwd': missB},
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


def run_confirm_regime(name, rel_idx, pack, rng, k_list=(0,), stage1_choice='crst_full',
                       sparse_wl_filter=False, run_soft_graph=False, run_soft_op=False, run_opnorm=True):
    """Runs Stage I (unlabelled relation matching) + Stage II (entity alignment using discovered pi_hat)."""
    t0, c0 = time.perf_counter(), time.process_time()
    rel_idx = list(rel_idx)
    Rn_sub = pack['Rn'][rel_idx]
    predA_sub = pack['predA'][rel_idx]
    predB_sub = pack['predB'][rel_idx]
    opA_sub = pack['opA'][rel_idx]
    opB_sub = pack['opB'][rel_idx]

    predB_scr, opB_scr, pi_true, sigma_true = T2.scramble_domain_b(predB_sub, opB_sub, rng)
    invA = T2.compute_relation_invariants(predA_sub, opA_sub)
    invB = T2.compute_relation_invariants(predB_scr, opB_scr)

    rel_modes = ('single_rel_deg_only', 'op_norm_profile_only', 'single_rel_walks', 'crst_full', 'crst_plus_opnorm')
    stage1 = {}
    pi_discovered = None
    for m in rel_modes:
        pi_hat, info = T2.match_relations(invA, invB, mode=m, seed=pack['seed'] + len(rel_idx))
        acc = float((pi_hat == pi_true).mean())
        stage1[m] = {'rel_acc': acc, 'n_correct': int((pi_hat == pi_true).sum()), 'n_rel': len(rel_idx), **info}
        if m == stage1_choice:
            pi_discovered = pi_hat

    predB_matched = predB_scr[pi_discovered]
    opB_matched = opB_scr[pi_discovered]

    max_k = max(k_list)
    anc_pool = rng.choice(N, max_k, replace=False).tolist() if max_k > 0 else []

    # Optional sparse-only filter for discrete WL (Lesson T2a-1: avoids dense degree-512 order boundary shattering)
    wl_idx = ([r for r in range(len(rel_idx)) if predA_sub[r].sum(axis=1).mean() <= 64.0]
              if sparse_wl_filter else list(range(len(rel_idx))))

    stage2 = {}
    for k in k_list:
        anc_uA = anc_pool[:k]
        anc_AB = [(uA, int(sigma_true[uA])) for uA in anc_uA]
        aut_info = T2.compute_exact_aut_ceiling(Rn_sub, anchors=anc_uA)
        k_out = {'k': k, 'aut_ceiling': aut_info}

        dom_wl1 = T2.align_entities_wl_ac3(predA_sub[wl_idx], predB_matched[wl_idx], use_invariants=False, anchors_AB=anc_AB)
        k_out['wl1_plain'] = T2.eval_entity_domains(dom_wl1, sigma_true, predA_sub, predB_matched)

        dom_inv = T2.align_entities_wl_ac3(predA_sub[wl_idx], predB_matched[wl_idx], use_invariants=True, anchors_AB=anc_AB)
        k_out['inv_wl_ac3'] = T2.eval_entity_domains(dom_inv, sigma_true, predA_sub, predB_matched)

        if run_opnorm:
            dom_op = T2.align_entities_opnorm_only(opA_sub, opB_matched, anchors_AB=anc_AB)
            k_out['op_norm_only'] = T2.eval_entity_domains(dom_op, sigma_true, predA_sub, predB_matched)

        if run_soft_graph:
            dom_sg = T2.align_entities_soft_bp(predA_sub, predB_matched, None, None, anchors_AB=anc_AB, use_opnorm=False)
            k_out['soft_align_graph_only'] = T2.eval_entity_domains(dom_sg, sigma_true, predA_sub, predB_matched)

        if run_soft_op:
            dom_so = T2.align_entities_soft_bp(predA_sub, predB_matched, opA_sub, opB_matched, anchors_AB=anc_AB, use_opnorm=True)
            k_out['soft_align_plus_opnorm'] = T2.eval_entity_domains(dom_so, sigma_true, predA_sub, predB_matched)

        stage2[f'k{k}'] = k_out

    return {
        'regime': name, 'n_rel': len(rel_idx), 'stage1_choice': stage1_choice,
        'stage1_relation_matching': stage1, 'stage2_entity_alignment': stage2,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


def run_real_noniso_pair(sA, predA, sB, predB_other, rng):
    """Aligns f=0.8 Domain A of seed sA against secretly scrambled f=0.8 Domain B of distinct world sB."""
    t0 = time.perf_counter()
    pi_d = rng.permutation(26)
    sig_d = rng.permutation(N)
    predB_scr = predB_other[np.argsort(pi_d)][:, np.argsort(sig_d), :][:, :, np.argsort(sig_d)].copy()
    invA = T2.compute_relation_invariants(predA, None)
    invB = T2.compute_relation_invariants(predB_scr, None)
    pi_hat, info = T2.match_relations(invA, invB, mode='crst_full', seed=sA * 10 + sB)
    predB_m = predB_scr[pi_hat]
    dom_soft = T2.align_entities_soft_bp(predA, predB_m, None, None, anchors_AB=(), use_opnorm=False)
    res_soft = T2.eval_entity_domains(dom_soft, sig_d, predA, predB_m)
    return {
        'pair': f's{sA}_vs_s{sB}',
        'crst_l1': info['crst_l1'], 'j_l1': info['j_l1'],
        'rep_edge_f1': res_soft['rep_edge_f1'],
        'rejected_at_0.80': bool(res_soft['rep_edge_f1'] < TAU_ISO_EDGE_F1),
        'wall_seconds': time.perf_counter() - t0,
    }


def mean_of(vals):
    return float(np.mean(vals))


def aggregate_and_judge(per_seed, noniso_list):
    skeys = [f's{s}' for s in SEEDS]

    # --- Reading 1: Stage I zero-anchor relation discovery ---
    def s1_mean(reg, mode):
        return mean_of([per_seed[k]['regimes'][reg]['stage1_relation_matching'][mode]['rel_acc'] for k in skeys])

    r1_all26_crst = s1_mean('f08_all26', 'crst_full')
    r1_all26_deg = s1_mean('f08_all26', 'single_rel_deg_only')
    r1_all26_walk = s1_mean('f08_all26', 'single_rel_walks')
    r1_noord_crst = s1_mean('f08_no_order', 'crst_full')
    r1_noord_deg = s1_mean('f08_no_order', 'single_rel_deg_only')
    r1_noord_walk = s1_mean('f08_no_order', 'single_rel_walks')
    r1_f05_12_op = s1_mean('f05_learnable12', 'crst_plus_opnorm')
    r1_f05_12_crst = s1_mean('f05_learnable12', 'crst_full')
    r1_f05_12_deg = s1_mean('f05_learnable12', 'single_rel_deg_only')
    r1_f05_10_op = s1_mean('f05_no_order10', 'crst_plus_opnorm')
    r1_f05_10_crst = s1_mean('f05_no_order10', 'crst_full')
    r1_f05_10_deg = s1_mean('f05_no_order10', 'single_rel_deg_only')

    r1_bars = {
        'f08_all26_crst_ge_0.98': r1_all26_crst >= 0.98,
        'f08_no_order_crst_ge_0.98': r1_noord_crst >= 0.98,
        'f08_beat_deg_by_0.15': (r1_all26_crst - r1_all26_deg >= 0.15 and r1_noord_crst - r1_noord_deg >= 0.15),
        'f08_beat_walks_by_0.05': (r1_all26_crst - r1_all26_walk >= 0.05 and r1_noord_crst - r1_noord_walk >= 0.05),
        'f05_12_crst_op_ge_0.90': r1_f05_12_op >= 0.90,
        'f05_10_crst_op_ge_0.85': r1_f05_10_op >= 0.85,
        'f05_beat_deg_by_0.30': (r1_f05_12_op - r1_f05_12_deg >= 0.30 and r1_f05_10_op - r1_f05_10_deg >= 0.30),
        'f05_crst_op_ge_crst_full': (r1_f05_12_op >= r1_f05_12_crst - 1e-9 and r1_f05_10_op >= r1_f05_10_crst - 1e-9),
    }
    r1_pass = all(r1_bars.values())

    # --- Reading 2: Stage II f=0.8 entity alignment vs exact Aut ceilings ---
    def s2_vals(reg, kk, arm, field):
        return [per_seed[k]['regimes'][reg]['stage2_entity_alignment'][kk][arm][field] for k in skeys]

    r2_all26_inv = s2_vals('f08_all26', 'k0', 'inv_wl_ac3', 'expected_top1')
    r2_all26_soft = s2_vals('f08_all26', 'k0', 'soft_align_graph_only', 'expected_top1')
    r2_all26_f1 = s2_vals('f08_all26', 'k0', 'soft_align_graph_only', 'rep_edge_f1')
    r2_noord_inv = s2_vals('f08_no_order', 'k0', 'inv_wl_ac3', 'expected_top1')
    r2_noord_f1 = s2_vals('f08_no_order', 'k0', 'inv_wl_ac3', 'rep_edge_f1')

    r2_perm_k0_inv = s2_vals('f08_perm_only', 'k0', 'inv_wl_ac3', 'expected_top1')
    r2_perm_k0_orb = s2_vals('f08_perm_only', 'k0', 'inv_wl_ac3', 'orbit_contain_rate')
    r2_perm_k0_wl1 = s2_vals('f08_perm_only', 'k0', 'wl1_plain', 'expected_top1')
    r2_perm_k0_ceil = [per_seed[k]['regimes']['f08_perm_only']['stage2_entity_alignment']['k0']['aut_ceiling']['ceiling'] for k in skeys]
    r2_perm_k0_ratio = mean_of([a / max(c, 1e-9) for a, c in zip(r2_perm_k0_inv, r2_perm_k0_ceil)])
    r2_perm_k1_inv = s2_vals('f08_perm_only', 'k1', 'inv_wl_ac3', 'expected_top1')

    ball_ks = ('k0', 'k1', 'k2', 'k4')
    r2_ball_top1 = [mean_of(s2_vals('f08_ball1_sym', kk, 'inv_wl_ac3', 'expected_top1')) for kk in ball_ks]
    r2_ball_orb = [mean_of(s2_vals('f08_ball1_sym', kk, 'inv_wl_ac3', 'orbit_contain_rate')) for kk in ball_ks]

    r2_bars = {
        'all26_inv_and_soft_ge_0.99': (mean_of(r2_all26_inv) >= 0.99 and mean_of(r2_all26_soft) >= 0.99),
        'no_order_inv_ge_0.99': mean_of(r2_noord_inv) >= 0.99,
        'all_seeds_ge_0.98': (all(v >= 0.98 for v in r2_all26_inv) and all(v >= 0.98 for v in r2_all26_soft) and
                              all(v >= 0.98 for v in r2_noord_inv)),
        'f08_edge_f1_ge_0.99': (mean_of(r2_all26_f1) >= 0.99 and mean_of(r2_noord_f1) >= 0.99),
        'perm_k0_hits_0.99_aut_ceiling': (r2_perm_k0_ratio >= 0.99 and mean_of(r2_perm_k0_orb) >= 0.99 and
                                          mean_of(r2_perm_k0_wl1) <= 0.01),
        'perm_k1_jumps_to_0.99': (mean_of(r2_perm_k1_inv) >= 0.99 and mean_of(r2_perm_k1_inv) - mean_of(r2_perm_k0_inv) >= 0.45),
        'ball1_orb_ge_0.98_all_k': all(v >= 0.98 for v in r2_ball_orb),
        'ball1_monotonic_and_k4_ge_0.99': (r2_ball_top1[0] < r2_ball_top1[1] <= r2_ball_top1[2] < r2_ball_top1[3] and
                                           r2_ball_top1[3] >= 0.99),
    }
    r2_pass = all(r2_bars.values())

    # --- Reading 3: Stage II f=0.05 noisy alignment & real non-isomorphic controls ---
    r3_12_wl_k0 = mean_of(s2_vals('f05_learnable12', 'k0', 'inv_wl_ac3', 'expected_top1'))
    r3_10_wl_k0 = mean_of(s2_vals('f05_no_order10', 'k0', 'inv_wl_ac3', 'expected_top1'))
    r3_12_op_k0 = mean_of(s2_vals('f05_learnable12', 'k0', 'op_norm_only', 'expected_top1'))
    r3_10_op_k0 = mean_of(s2_vals('f05_no_order10', 'k0', 'op_norm_only', 'expected_top1'))
    r3_12_so_k0 = mean_of(s2_vals('f05_learnable12', 'k0', 'soft_align_plus_opnorm', 'expected_top1'))
    r3_12_so_k5 = mean_of(s2_vals('f05_learnable12', 'k5', 'soft_align_plus_opnorm', 'expected_top1'))
    r3_10_so_k0 = mean_of(s2_vals('f05_no_order10', 'k0', 'soft_align_plus_opnorm', 'expected_top1'))
    r3_10_so_k5 = mean_of(s2_vals('f05_no_order10', 'k5', 'soft_align_plus_opnorm', 'expected_top1'))
    r3_12_sg_k0 = mean_of(s2_vals('f05_learnable12', 'k0', 'soft_align_graph_only', 'expected_top1'))
    r3_10_sg_k0 = mean_of(s2_vals('f05_no_order10', 'k0', 'soft_align_graph_only', 'expected_top1'))

    iso_f1s = r2_all26_f1 + s2_vals('f05_learnable12', 'k0', 'soft_align_plus_opnorm', 'rep_edge_f1')
    noniso_f1s = [x['rep_edge_f1'] for x in noniso_list]
    iso_auroc = P.binary_auroc(iso_f1s + noniso_f1s, [1] * len(iso_f1s) + [0] * len(noniso_f1s))

    r3_bars = {
        'f05_hard_wl_shatters_le_0.05': (r3_12_wl_k0 <= 0.05 and r3_10_wl_k0 <= 0.05),
        'f05_12_soft_ge_0.90_k0_and_0.95_k5': (r3_12_so_k0 >= 0.90 and r3_12_so_k5 >= 0.95),
        'f05_10_soft_ge_0.85_k0_and_0.95_k5': (r3_10_so_k0 >= 0.85 and r3_10_so_k5 >= 0.95),
        'f05_soft_beats_wl_and_opnorm_by_0.50': (
            r3_12_so_k0 - max(r3_12_wl_k0, r3_12_op_k0) >= 0.50 and
            r3_10_so_k0 - max(r3_10_wl_k0, r3_10_op_k0) >= 0.50),
        'noniso_all_rejected_and_le_0.50': all(f < TAU_ISO_EDGE_F1 and f <= 0.50 for f in noniso_f1s),
        'iso_vs_noniso_auroc_1.000': iso_auroc == 1.0,
    }
    r3_pass = all(r3_bars.values())

    verdict = 'CONFIRMED' if (r1_pass and r2_pass and r3_pass) else ('PARTIAL' if (r1_pass or r2_pass or r3_pass) else 'REJECTED')
    return {
        'verdict': verdict,
        'reading1': {
            'pass': r1_pass, 'bars': r1_bars,
            'f08_all26': {'deg': r1_all26_deg, 'walks': r1_all26_walk, 'crst_full': r1_all26_crst,
                          'opnorm': s1_mean('f08_all26', 'op_norm_profile_only'), 'crst_op': s1_mean('f08_all26', 'crst_plus_opnorm')},
            'f08_no_order': {'deg': r1_noord_deg, 'walks': r1_noord_walk, 'crst_full': r1_noord_crst,
                             'opnorm': s1_mean('f08_no_order', 'op_norm_profile_only'), 'crst_op': s1_mean('f08_no_order', 'crst_plus_opnorm')},
            'f05_learnable12': {'deg': r1_f05_12_deg, 'walks': s1_mean('f05_learnable12', 'single_rel_walks'),
                                'opnorm': s1_mean('f05_learnable12', 'op_norm_profile_only'),
                                'crst_full': r1_f05_12_crst, 'crst_op': r1_f05_12_op},
            'f05_no_order10': {'deg': r1_f05_10_deg, 'walks': s1_mean('f05_no_order10', 'single_rel_walks'),
                               'opnorm': s1_mean('f05_no_order10', 'op_norm_profile_only'),
                               'crst_full': r1_f05_10_crst, 'crst_op': r1_f05_10_op},
        },
        'reading2': {
            'pass': r2_pass, 'bars': r2_bars,
            'f08_all26_inv_soft_mean': [mean_of(r2_all26_inv), mean_of(r2_all26_soft)],
            'f08_no_order_inv_mean': mean_of(r2_noord_inv),
            'f08_perm_k0_inv_ceil_wl1': [mean_of(r2_perm_k0_inv), mean_of(r2_perm_k0_ceil), mean_of(r2_perm_k0_wl1)],
            'f08_perm_k1_inv_mean': mean_of(r2_perm_k1_inv),
            'f08_ball1_top1_k0124': r2_ball_top1, 'f08_ball1_orb_k0124': r2_ball_orb,
        },
        'reading3': {
            'pass': r3_pass, 'bars': r3_bars,
            'f05_12_k0_wl_op_sg_so': [r3_12_wl_k0, r3_12_op_k0, r3_12_sg_k0, r3_12_so_k0],
            'f05_12_k5_so': r3_12_so_k5,
            'f05_10_k0_wl_op_sg_so': [r3_10_wl_k0, r3_10_op_k0, r3_10_sg_k0, r3_10_so_k0],
            'f05_10_k5_so': r3_10_so_k5,
            'noniso_edge_f1s': noniso_f1s, 'iso_vs_noniso_auroc': iso_auroc,
        },
    }


def strip_timing(obj):
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if k not in ('wall_seconds', 'cpu_seconds')}
    if isinstance(obj, list):
        return [strip_timing(x) for x in obj]
    return obj


def main():
    torch.set_num_threads(1)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    contract_sha = TC.sha256_file(CONTRACT_DOC)
    exp_shas = TC.expected_ck_shas()
    print(f'=== Track 2a confirmation contract (seeds={SEEDS}, smoke={SMOKE}, contract={contract_sha[:12]}) ===', flush=True)

    per_seed = {}
    seed_timing = {}
    inputs_meta = {}
    # Keep lightweight 3.4 MB bool arrays of f=0.8 predA & predB for the 5 real non-isomorphic world pairs
    saved_f08_A = {}
    saved_f08_B = {}

    for idx, seed in enumerate(SEEDS):
        ts0, cs0 = time.perf_counter(), time.process_time()
        print(f'\n--- Seed {seed} ({idx + 1}/{len(SEEDS)}) ---', flush=True)
        pack08 = load_domain_pair_confirm('0.8', seed, exp_shas[f'f0.8-s{seed}'])
        pack05 = load_domain_pair_confirm('0.05', seed, exp_shas[f'f0.05-s{seed}'])
        saved_f08_A[seed] = pack08['predA'].copy()
        saved_f08_B[seed] = pack08['predB'].copy()
        inputs_meta[f'f0.8-s{seed}'] = {**pack08['ck_meta'], 'latent_cos': pack08['latent_cos'], 'sanity': pack08['sanity']}
        inputs_meta[f'f0.05-s{seed}'] = {**pack05['ck_meta'], 'latent_cos': pack05['latent_cos'], 'sanity': pack05['sanity']}

        rng = np.random.default_rng(seed * 100 + 61)
        regs = {}
        regs['f08_all26'] = run_confirm_regime('f08_all26', T2.ALL26, pack08, rng, k_list=(0,),
                                               stage1_choice='crst_full', sparse_wl_filter=True,
                                               run_soft_graph=True, run_soft_op=False, run_opnorm=True)
        regs['f08_no_order'] = run_confirm_regime('f08_no_order', T2.NO_ORDER, pack08, rng, k_list=(0,),
                                                  stage1_choice='crst_full', sparse_wl_filter=False,
                                                  run_soft_graph=False, run_soft_op=False, run_opnorm=True)
        regs['f08_perm_only'] = run_confirm_regime('f08_perm_only', T2.PERM_ONLY, pack08, rng, k_list=(0, 1),
                                                   stage1_choice='crst_full', sparse_wl_filter=False,
                                                   run_soft_graph=False, run_soft_op=False, run_opnorm=True)
        regs['f08_ball1_sym'] = run_confirm_regime('f08_ball1_sym', T2.BALL1_ONLY, pack08, rng, k_list=(0, 1, 2, 4),
                                                   stage1_choice='crst_full', sparse_wl_filter=False,
                                                   run_soft_graph=False, run_soft_op=False, run_opnorm=False)
        regs['f05_learnable12'] = run_confirm_regime('f05_learnable12', T2.LEARNABLE_ALL, pack05, rng, k_list=(0, 1, 5),
                                                     stage1_choice='crst_plus_opnorm', sparse_wl_filter=False,
                                                     run_soft_graph=True, run_soft_op=True, run_opnorm=True)
        regs['f05_no_order10'] = run_confirm_regime('f05_no_order10', T2.LEARNABLE_NO_ORDER, pack05, rng, k_list=(0, 1, 5),
                                                    stage1_choice='crst_plus_opnorm', sparse_wl_filter=False,
                                                    run_soft_graph=True, run_soft_op=True, run_opnorm=True)

        per_seed[f's{seed}'] = {'regimes': regs}
        seed_timing[f's{seed}'] = {
            'load_f0.8_wall': pack08['wall_seconds'], 'load_f0.05_wall': pack05['wall_seconds'],
            'regimes_wall': {k: v['wall_seconds'] for k, v in regs.items()},
            'seed_total_wall': time.perf_counter() - ts0, 'seed_total_cpu': time.process_time() - cs0,
        }
        print(f'  f08_all26: rel={regs["f08_all26"]["stage1_relation_matching"]["crst_full"]["rel_acc"]:.3f} '
              f'inv_wl={regs["f08_all26"]["stage2_entity_alignment"]["k0"]["inv_wl_ac3"]["expected_top1"]:.4f} '
              f'soft_g={regs["f08_all26"]["stage2_entity_alignment"]["k0"]["soft_align_graph_only"]["expected_top1"]:.4f}', flush=True)
        print(f'  f08_perm : k0={regs["f08_perm_only"]["stage2_entity_alignment"]["k0"]["inv_wl_ac3"]["expected_top1"]:.4f} '
              f'(ceil={regs["f08_perm_only"]["stage2_entity_alignment"]["k0"]["aut_ceiling"]["ceiling"]:.4f}) '
              f'k1={regs["f08_perm_only"]["stage2_entity_alignment"]["k1"]["inv_wl_ac3"]["expected_top1"]:.4f}', flush=True)
        print(f'  f05_12   : rel_crst={regs["f05_learnable12"]["stage1_relation_matching"]["crst_full"]["rel_acc"]:.3f} '
              f'rel_op={regs["f05_learnable12"]["stage1_relation_matching"]["crst_plus_opnorm"]["rel_acc"]:.3f} '
              f'k0 sg/so={regs["f05_learnable12"]["stage2_entity_alignment"]["k0"]["soft_align_graph_only"]["expected_top1"]:.4f}/'
              f'{regs["f05_learnable12"]["stage2_entity_alignment"]["k0"]["soft_align_plus_opnorm"]["expected_top1"]:.4f} '
              f'k5 so={regs["f05_learnable12"]["stage2_entity_alignment"]["k5"]["soft_align_plus_opnorm"]["expected_top1"]:.4f}', flush=True)
        print(f'  f05_10   : rel_crst={regs["f05_no_order10"]["stage1_relation_matching"]["crst_full"]["rel_acc"]:.3f} '
              f'rel_op={regs["f05_no_order10"]["stage1_relation_matching"]["crst_plus_opnorm"]["rel_acc"]:.3f} '
              f'k0 sg/so={regs["f05_no_order10"]["stage2_entity_alignment"]["k0"]["soft_align_graph_only"]["expected_top1"]:.4f}/'
              f'{regs["f05_no_order10"]["stage2_entity_alignment"]["k0"]["soft_align_plus_opnorm"]["expected_top1"]:.4f} '
              f'k5 so={regs["f05_no_order10"]["stage2_entity_alignment"]["k5"]["soft_align_plus_opnorm"]["expected_top1"]:.4f}', flush=True)

        del pack08, pack05
        gc.collect()

    # Real non-isomorphic world pairs: (s_i vs s_{(i+1) % len})
    print('\n--- Real non-isomorphic world controls ---', flush=True)
    noniso_list = []
    rng_ni = np.random.default_rng(55600 + 99)
    for i, sA in enumerate(SEEDS):
        sB = SEEDS[(i + 1) % len(SEEDS)]
        res_ni = run_real_noniso_pair(sA, saved_f08_A[sA], sB, saved_f08_B[sB], rng_ni)
        noniso_list.append(res_ni)
        print(f'  {res_ni["pair"]}: crst_l1={res_ni["crst_l1"]:.4f} edge_f1={res_ni["rep_edge_f1"]:.4f} '
              f'rejected={res_ni["rejected_at_0.80"]}', flush=True)

    agg = aggregate_and_judge(per_seed, noniso_list)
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
        'noniso_controls': strip_timing(noniso_list),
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
            'platform': platform.platform(), 'torch_cpu_threads': torch.get_num_threads(),
            'blas_note': 'NumPy/OpenBLAS default multi-threading enabled for matmuls (reflected in process CPU > wall)',
            'device': 'cpu', 'dtype_params': 'float32', 'dtype_readout': 'float64',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'per_seed': seed_timing,
            'noniso_wall_seconds': [x['wall_seconds'] for x in noniso_list],
            'peak_rss_kib': int(ru.ru_maxrss), 'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None, 'peak_cuda_reason': 'CPU-only zero-training evaluation',
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s ({runtime["timing"]["total_wall_seconds"]/60:.2f} min) '
          f'cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
