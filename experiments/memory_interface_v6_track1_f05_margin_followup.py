"""Targeted 51-row Track 1 follow-up: wiring B4 and C5 to pre-registered R1 winner v3_margin_pos.

Doc: docs/memory-interface-v6-track1-f05-margin-followup.md

Scope & honesty:
  This is a targeted zero-training ablative follow-up on the already-evaluated Track 1
  confirmation seeds (556-560), NOT a fresh-seed confirmation (v3_margin_pos was selected
  after winning R1 as a pre-registered comparator on 556-560; all thresholds remain frozen
  at their seed-520 values: tau_v3_margin_pos = 2.71, margin_beta = 4.0, m_probe = 256).

Checks:
  1. m_probe = 256 unlabelled probe stability and live wall cost for v3_margin_pos at both
     f = 0.05 and f = 0.8 (5 seeds, 130 + 130 = 260 relations).
  2. B4 (f = 0.05, perm targets searched over all 40 sparse ops, d2..d4) under
     v3_margin_pos gating (full n=1024 and m_probe=256), comparing both unweighted
     bidir_pohl and exact two-queue margin_bidir (beta = 4.0) against the contract's
     R3 bars (d2 & d3 individually + d4 margin diagnostic) and live CompiledView + B2-inter
     latency on s556.
  3. C5 (f = 0.05 combinator induction, 40 targets/seed, told-row m in {1,2,3,5,10} and
     positive-only MDL pairs m in {2,3,5,10}) under v3_margin_pos gating (full and p256),
     checked against the contract's R4-f0.05 bars.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1_f05_margin_followup
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track1_f05_margin_followup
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

SW, P2, MI, TF = SP.SW, SP.P2, SP.MI, SP.TF
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEEDS = (556,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
NAME = 'memory-interface-v6-track1-f05-margin-followup' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME

TAU_V3_MARGIN_POS = TC.TAU_V3_MARGIN_POS  # 2.71 (frozen from pilot seed 520)
MARGIN_BETA = TC.MARGIN_BETA              # 4.0
M_PROBE = TC.M_PROBE                      # 256
N_QUERIES_B = 12 if SMOKE else 64


def live_v3_margin_pos_probe(cv_fwd, w_v3, probe_idx):
    """Zero-label unlabelled live probe for v3_margin_pos using exact B2-inter candidate
    verification on probe_idx sources only (never computes full N x N float64 matrices)."""
    t0, c0 = time.perf_counter(), time.process_time()
    nr = w_v3.shape[0]
    probe_list = [int(x) for x in probe_idx]
    probe_t = torch.as_tensor(probe_list, dtype=torch.long)
    logK = float(np.log(K))
    mpos = []
    tot_checks = 0
    with torch.no_grad():
        for r in range(nr):
            wr = w_v3[r].double()
            w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
            w_lin = w0 + w2
            lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64))[:, None]
            bs = [cv.branch_scores(r, probe_t) for cv in cv_fwd]  # (K, P, N)
            vm = [b.max(0).values.double() for b in bs]          # (P, N)
            c0_m = vm[0] > -logK - 1e-4
            cnl_m = vm[1] > -logK - 1e-4
            c2_m = vm[2] > -logK - 1e-4
            cu = c0_m | cnl_m | c2_m
            if w_nl > 0.5:
                cm = vm[1] > float(np.log(2.0 * w_nl - 1.0)) - logK - 1e-4
            elif w_lin > 0.5:
                tau = float(np.log(2.0 * w_lin - 1.0)) - logK - 1e-4
                cm = (vm[0] > tau) | (vm[2] > tau)
            else:
                cm = cu
            cand = cu & cm
            pos_vals = []
            for si in range(len(probe_list)):
                cidx = torch.nonzero(cand[si], as_tuple=False).squeeze(1)
                nc = int(cidx.numel())
                tot_checks += nc
                if nc == 0:
                    continue
                vl = [torch.logsumexp(b[:, si, cidx], dim=0).double() for b in bs]
                l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
                s2 = torch.stack([l_lin, vl[1]], dim=0)
                l_lpm = (torch.logsumexp(lw2 - torch.nn.functional.softplus(-s2), dim=0) -
                         torch.logsumexp(lw2 - torch.nn.functional.softplus(s2), dim=0))
                pv = l_lpm[l_lpm > 0]
                if pv.numel() > 0:
                    pos_vals.append(pv)
            if pos_vals:
                mpos.append(float(torch.cat(pos_vals).mean().item()))
            else:
                mpos.append(0.0)
    return mpos, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
                  'total_b2_checks': tot_checks}


def load_cv_f08_only(seed, exp_sha):
    """Lightweight loader for f=0.8 checkpoint (only compiles views3 for m_probe=256 check; no NxN matrices)."""
    nr = 26
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-contract' / 'states' / f'f0.8-s{seed}.pt'
    actual_sha = TC.sha256_file(ck_path)
    assert actual_sha == exp_sha, f'SHA mismatch for {ck_path}'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    z = P2.Routed(nr, seed + 1000, False).z
    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    cv_fwd = DP.compile_peer_views([vs0[0], vs0[1], lin1])
    return cv_fwd, ck['w_v3'].cpu(), actual_sha


def eval_seed(seed, exp_shas):
    ts0, cs0 = time.perf_counter(), time.process_time()
    pack05 = TC.load_views3_confirm('0.05', seed, exp_shas[f'f0.05-s{seed}'])
    nr = pack05['R'].shape[0]
    Rn05 = pack05['Rn']
    learned = [1 if SW.V6.FAMILY[r] in ('perm', 'class', 'ball', 'order') else 0 for r in range(nr)]

    # 1. Full vs m_probe=256 v3_margin_pos (f=0.05 and f=0.8)
    rng = np.random.default_rng(seed * 100 + 17)
    probe_idx = np.sort(rng.choice(N, M_PROBE, replace=False))
    l_f05 = pack05['v3m_fwd']['l_lpm']
    mpos05_full = [float(l_f05[r][l_f05[r] > 0].mean().item()) if (l_f05[r] > 0).any() else 0.0 for r in range(nr)]
    mpos05_p256, rt_probe05 = live_v3_margin_pos_probe(pack05['cv_fwd'], pack05['w'], probe_idx)

    # Sanity assertion: live B2-inter probe matches matrix slice on probe_idx to float64 precision
    p_t = torch.as_tensor(probe_idx, dtype=torch.long)
    mpos05_p256_ref = [float(l_f05[r, p_t][l_f05[r, p_t] > 0].mean().item())
                       if (l_f05[r, p_t] > 0).any() else 0.0 for r in range(nr)]
    max_probe_ref_diff = float(max(abs(a - b) for a, b in zip(mpos05_p256, mpos05_p256_ref)))
    assert max_probe_ref_diff < 1e-10, f'Live v3_margin_pos probe mismatch: {max_probe_ref_diff}'

    cv08, w08, sha08 = load_cv_f08_only(seed, exp_shas[f'f0.8-s{seed}'])
    mpos08_p256, rt_probe08 = live_v3_margin_pos_probe(cv08, w08, probe_idx)
    del cv08, w08

    trust05_full = [v >= TAU_V3_MARGIN_POS for v in mpos05_full]
    trust05_p256 = [v >= TAU_V3_MARGIN_POS for v in mpos05_p256]
    trust08_p256 = [v >= TAU_V3_MARGIN_POS for v in mpos08_p256]

    def _sep_stats(vals):
        lv = [v for v, y in zip(vals, learned) if y == 1]
        uv = [v for v, y in zip(vals, learned) if y == 0]
        tp = sum(int(v >= TAU_V3_MARGIN_POS and y == 1) for v, y in zip(vals, learned))
        tn = sum(int(v < TAU_V3_MARGIN_POS and y == 0) for v, y in zip(vals, learned))
        return {'auroc': P.binary_auroc(vals, learned), 'min_learned': float(min(lv)),
                'max_unlearned': float(max(uv)), 'gap': float(min(lv) - max(uv)),
                'tp_of_12': tp, 'tn_of_14': tn, 'acc': (tp + tn) / nr}

    probe_summary = {
        'f05_full': _sep_stats(mpos05_full),
        'f05_p256': _sep_stats(mpos05_p256),
        'f05_p256_max_abs_diff_vs_full': float(max(abs(a - b) for a, b in zip(mpos05_full, mpos05_p256))),
        'f05_p256_decision_agreement': int(sum(a == b for a, b in zip(trust05_full, trust05_p256))),
        'f05_live_probe_max_ref_diff': max_probe_ref_diff,
        'f08_p256_min': float(min(mpos08_p256)),
        'f08_p256_accepted_of_26': int(sum(trust08_p256)),
        'trusted_rels_f05_full': [r for r in range(nr) if trust05_full[r]],
        'trusted_rels_f05_p256': [r for r in range(nr) if trust05_p256[r]],
    }

    # 2. B4 (f=0.05, exact same queries as Track 1 contract: rng seed*100+24)
    tb0, cb0 = time.perf_counter(), time.process_time()
    ones = np.ones((nr, N), dtype=np.int64)
    gt_b4_perm = P.DirectedBank(Rn05, Rn05.transpose(0, 2, 1), ones, ones, [0, 1, 2, 3, 12, 17])
    q_b4 = P.sample_shortest_path_queries(gt_b4_perm, (2, 3, 4), N_QUERIES_B, seed * 100 + 24)
    mod_b4_ung = P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), list(range(20)))
    trusted_sparse_full = [r for r in range(20) if trust05_full[r]]
    trusted_sparse_p256 = [r for r in range(20) if trust05_p256[r]]
    mod_b4_full = P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                 pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), trusted_sparse_full)
    mod_b4_p256 = (mod_b4_full if trusted_sparse_p256 == trusted_sparse_full else
                   P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                  pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), trusted_sparse_p256))
    lf05 = pack05['v3m_fwd']['l_lpm'].numpy()
    lb05 = pack05['v3m_bwd']['l_lpm'].numpy()

    b4_res = {'trusted_sparse_full': trusted_sparse_full, 'trusted_sparse_p256': trusted_sparse_p256, 'by_depth': {}}
    for d, qs in q_b4.items():
        b4_res['by_depth'][str(d)] = {}
        arms = [
            ('ungated_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_ung, a, b, dd, 'pohl')),
            ('mpos_full_forward_bfs', lambda a, b, dd: P.search_forward_bfs(mod_b4_full, a, b, dd)),
            ('mpos_full_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_full, a, b, dd, 'pohl')),
            ('mpos_full_margin_bidir', lambda a, b, dd: TC.search_margin_bidir_2q(mod_b4_full, lf05, lb05, a, b, dd, MARGIN_BETA)),
            ('mpos_p256_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_p256, a, b, dd, 'pohl')),
            ('mpos_p256_margin_bidir', lambda a, b, dd: TC.search_margin_bidir_2q(mod_b4_p256, lf05, lb05, a, b, dd, MARGIN_BETA)),
        ]
        for aname, fn in arms:
            recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b, td in qs for p, st in [fn(a, b, td)]]
            b4_res['by_depth'][str(d)][aname] = P.summarize_search_runs(recs, Rn05)
    rt_b4 = {'wall_seconds': time.perf_counter() - tb0, 'cpu_seconds': time.process_time() - cb0}

    # 3. C5 (f=0.05 combinator induction under v3_margin_pos gating, exact same splits as Track 1 contract)
    tc0, cc0 = time.perf_counter(), time.process_time()
    c5_full, rt_c5_full = TC.eval_part_c_regime_v2(
        pack05, [r for r in range(nr) if trust05_full[r]], 'f05', True, seed, 32, run_naive=False, run_pairs=True)
    if trust05_p256 == trust05_full:
        c5_p256, rt_c5_p256 = c5_full, {'reused_identical_mask': True}
    else:
        c5_p256, rt_c5_p256 = TC.eval_part_c_regime_v2(
            pack05, [r for r in range(nr) if trust05_p256[r]], 'f05', True, seed, 32, run_naive=False, run_pairs=True)
    rt_c5 = {'wall_seconds': time.perf_counter() - tc0, 'cpu_seconds': time.process_time() - cc0,
             'full': rt_c5_full, 'p256': rt_c5_p256}

    sci_s = {
        'seed': seed,
        'checkpoints': {'f0.05_sha256': pack05['ck_sha'], 'f0.8_sha256': sha08, 'sanity_f05': pack05['sanity']},
        'probe_v3_margin_pos': probe_summary,
        'B4_f05_search': b4_res,
        'C5_f05_induction_full': c5_full,
        'C5_f05_induction_p256': c5_p256,
    }
    rt_s = {
        'load_f0.05': {'wall_seconds': pack05['load_wall_seconds'], 'cpu_seconds': pack05['load_cpu_seconds']},
        'live_probe_f05_m256': rt_probe05,
        'live_probe_f08_m256': rt_probe08,
        'B4': rt_b4, 'C5': rt_c5,
        'seed_wall_seconds': time.perf_counter() - ts0, 'seed_cpu_seconds': time.process_time() - cs0,
    }
    del pack05
    gc.collect()
    return sci_s, rt_s


def summarize_followup(per_seed):
    seeds = sorted(per_seed.keys())
    ns = len(seeds)
    min4 = 1 if ns == 1 else 4

    # Probe summary
    p_full_acc = [per_seed[s]['probe_v3_margin_pos']['f05_full']['acc'] for s in seeds]
    p_256_acc = [per_seed[s]['probe_v3_margin_pos']['f05_p256']['acc'] for s in seeds]
    p_256_ag = [per_seed[s]['probe_v3_margin_pos']['f05_p256_decision_agreement'] for s in seeds]
    p_08_acc = [per_seed[s]['probe_v3_margin_pos']['f08_p256_accepted_of_26'] for s in seeds]

    # R3 check under v3_margin_pos (full & p256, unweighted bidir_pohl & margin_bidir)
    r3 = {}
    for variant, arm_pohl, arm_marg in (
        ('full', 'mpos_full_bidir_pohl', 'mpos_full_margin_bidir'),
        ('p256', 'mpos_p256_bidir_pohl', 'mpos_p256_margin_bidir'),
    ):
        by_d = {}
        ok_pohl = True
        ok_marg = True
        for d in ('2', '3', '4'):
            u_fp = [per_seed[s]['B4_f05_search']['by_depth'][d]['ungated_bidir_pohl']['false_proof_rate'] for s in seeds]
            p_fp = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_pohl]['false_proof_rate'] for s in seeds]
            p_v = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_pohl]['valid_proof_rate'] for s in seeds]
            p_chk = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_pohl]['mean_pair_checks'] for s in seeds]
            m_fp = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_marg]['false_proof_rate'] for s in seeds]
            m_v = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_marg]['valid_proof_rate'] for s in seeds]
            m_chk = [per_seed[s]['B4_f05_search']['by_depth'][d][arm_marg]['mean_pair_checks'] for s in seeds]
            p_red = 1.0 - float(np.mean(p_fp)) / max(float(np.mean(u_fp)), 1e-9)
            m_red = 1.0 - float(np.mean(m_fp)) / max(float(np.mean(u_fp)), 1e-9)
            p_s75 = sum(int(v >= 0.75) for v in p_v)
            m_s75 = sum(int(v >= 0.75) for v in m_v)
            by_d[d] = {
                'ungated_fp': float(np.mean(u_fp)),
                'pohl_valid': float(np.mean(p_v)), 'pohl_fp': float(np.mean(p_fp)),
                'pohl_fp_red': float(p_red), 'pohl_valid_ge_075_seeds': p_s75, 'pohl_checks': float(np.mean(p_chk)),
                'margin_valid': float(np.mean(m_v)), 'margin_fp': float(np.mean(m_fp)),
                'margin_fp_red': float(m_red), 'margin_valid_ge_075_seeds': m_s75, 'margin_checks': float(np.mean(m_chk)),
            }
            if d in ('2', '3'):
                if p_red < 0.70 or p_s75 < min4:
                    ok_pohl = False
                if m_red < 0.70 or m_s75 < min4:
                    ok_marg = False
        r3[variant] = {'by_depth': by_d, 'pohl_meets_r3_d2_d3': ok_pohl, 'margin_meets_r3_d2_d3': ok_marg}

    # R4-f0.05 check under v3_margin_pos (full & p256)
    m10_key = '5' if SMOKE else '10'
    r4 = {}
    for variant, ckey in (('full', 'C5_f05_induction_full'), ('p256', 'C5_f05_induction_p256')):
        nc3 = float(np.mean([per_seed[s][ckey]['told_row_interface']['mitm_oe']['3']['macro_non_closure']['held_out_f1'] for s in seeds]))
        nc5 = float(np.mean([per_seed[s][ckey]['told_row_interface']['mitm_oe']['5']['macro_non_closure']['held_out_f1'] for s in seeds]))
        nc10 = float(np.mean([per_seed[s][ckey]['told_row_interface']['mitm_oe'][m10_key]['macro_non_closure']['held_out_f1'] for s in seeds]))
        fa5 = float(np.mean([per_seed[s][ckey]['told_row_interface']['mitm_oe']['5']['unrep_false_accept_rate'] for s in seeds]))
        cl5 = float(np.mean([per_seed[s][ckey]['told_row_interface']['mitm_oe']['5']['by_class']['closure']['held_out_f1'] for s in seeds]))
        pf5 = float(np.mean([per_seed[s][ckey]['pos_pair_mdl_interface']['mitm_mdl']['5']['macro_representable']['held_out_f1'] for s in seeds]))
        pfa5 = float(np.mean([per_seed[s][ckey]['pos_pair_mdl_interface']['mitm_mdl']['5']['unrep_false_accept_rate'] for s in seeds]))
        pf10 = float(np.mean([per_seed[s][ckey]['pos_pair_mdl_interface']['mitm_mdl'][m10_key]['macro_representable']['held_out_f1'] for s in seeds]))
        ok = (nc5 >= 0.85 and fa5 <= 0.05 and (nc10 - nc3) >= -0.03 and pf5 >= 0.85 and pfa5 <= 0.05)
        r4[variant] = {
            'told_m3_non_closure_f1': nc3, 'told_m5_non_closure_f1': nc5,
            f'told_m{m10_key}_non_closure_f1': nc10, 'monotonic_diff_3_to_10': float(nc10 - nc3),
            'told_m5_unrep_fa': fa5, 'told_m5_closure_f1_diag': cl5,
            'pair_m5_f1': pf5, f'pair_m{m10_key}_f1': pf10, 'pair_m5_unrep_fa': pfa5,
            'meets_r4_f05_bars': bool(ok),
        }

    return {
        'probe_v3_margin_pos': {
            'f05_full_acc_mean': float(np.mean(p_full_acc)),
            'f05_p256_acc_mean': float(np.mean(p_256_acc)),
            'f05_p256_agreement_mean': float(np.mean(p_256_ag)),
            'f08_p256_accepted_mean': float(np.mean(p_08_acc)),
        },
        'R3_under_v3_margin_pos': r3,
        'R4_f05_under_v3_margin_pos': r4,
    }


def main():
    torch.set_num_threads(1)
    t0, c0 = time.perf_counter(), time.process_time()
    git_meta = TC.git_info()
    runner_sha = TC.sha256_file(__file__)
    exp_shas = TC.expected_ck_shas()
    print(f'[{NAME}] seeds={SEEDS} smoke={SMOKE} tau={TAU_V3_MARGIN_POS} beta={MARGIN_BETA} m_probe={M_PROBE}', flush=True)

    per_seed_sci, per_seed_rt = {}, {}
    for seed in SEEDS:
        sci_s, rt_s = eval_seed(seed, exp_shas)
        per_seed_sci[str(seed)] = sci_s
        per_seed_rt[str(seed)] = rt_s
        pr = sci_s['probe_v3_margin_pos']
        b3p = sci_s['B4_f05_search']['by_depth']['3']['mpos_full_bidir_pohl']
        b3m = sci_s['B4_f05_search']['by_depth']['3']['mpos_full_margin_bidir']
        b4m = sci_s['B4_f05_search']['by_depth']['4']['mpos_full_margin_bidir']
        c5 = sci_s['C5_f05_induction_full']['told_row_interface']['mitm_oe']['5']['macro_non_closure']['held_out_f1']
        print(f'seed={seed} ({rt_s["seed_wall_seconds"]:.1f}s) | '
              f'mpos acc full={pr["f05_full"]["acc"]:.3f} p256={pr["f05_p256"]["acc"]:.3f} (ag={pr["f05_p256_decision_agreement"]}/26, f08={pr["f08_p256_accepted_of_26"]}/26) | '
              f'B4d3 pohl={b3p["valid_proof_rate"]:.3f}/{b3p["false_proof_rate"]:.3f} marg={b3m["valid_proof_rate"]:.3f}/{b3m["false_proof_rate"]:.3f} '
              f'B4d4m={b4m["valid_proof_rate"]:.3f}/{b4m["false_proof_rate"]:.3f} | C5m5nc={c5:.3f}', flush=True)

    summary = summarize_followup(per_seed_sci)
    print(f'SUMMARY: R3(full) pohl={summary["R3_under_v3_margin_pos"]["full"]["pohl_meets_r3_d2_d3"]} '
          f'marg={summary["R3_under_v3_margin_pos"]["full"]["margin_meets_r3_d2_d3"]} | '
          f'R4(full)={summary["R4_f05_under_v3_margin_pos"]["full"]["meets_r4_f05_bars"]} '
          f'R4(p256)={summary["R4_f05_under_v3_margin_pos"]["p256"]["meets_r4_f05_bars"]}', flush=True)

    sci = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'scope_note': 'Targeted ablative follow-up on Track 1 confirmation seeds 556-560 (not an independent fresh-seed confirmation of tau=2.71).',
        'thresholds': {'tau_v3_margin_pos': TAU_V3_MARGIN_POS, 'margin_beta': MARGIN_BETA, 'm_probe': M_PROBE},
        'per_seed': per_seed_sci,
        'summary': summary,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    sci_path = Path(f'{REPORT}.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    rt = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'runner_file': 'experiments/memory_interface_v6_track1_f05_margin_followup.py',
        'runner_sha256': runner_sha,
        'scientific_json_gz': str(sci_path.relative_to(MI.ROOT)),
        'scientific_json_uncompressed_sha256': sci_sha,
        **git_meta,
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_count': os.cpu_count(),
            'torch_num_threads': torch.get_num_threads(), 'device': 'cpu',
        },
        'per_seed': per_seed_rt,
        'total_wall_seconds': time.perf_counter() - t0,
        'total_process_cpu_seconds': time.process_time() - c0,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_cuda_bytes': None,
    }
    rt_path = Path(f'{REPORT}-runtime.json')
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.name} (sha256={sci_sha[:12]}) and {rt_path.name} in {rt["total_wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
