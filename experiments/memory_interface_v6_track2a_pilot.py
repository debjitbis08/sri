"""Step 3 / Track 2a zero-training pilot: cross-domain zero-anchor & sparse-anchor alignment (seed 520).

Doc: docs/memory-interface-v6-track2a-pilot.md

Tests matching unlabelled relations and entity roles across two independently trained,
entity-permuted AND relation-permuted neural worlds (Domain A = views3, Domain B =
independently trained peer-ind views1, with secret bijections sigma in S_N and pi in S_R;
zero access to raw features z, entity IDs, or relation names at alignment time), keeping
all 5 fresh confirmation seeds 556-560 completely untouched:

  Stage I   Zero-anchor unlabelled relation alignment (pi_hat in S_R, k = 0 entity anchors):
            Ablation ladder across all26 (R=26), no_order (R=24), learnable_no_order (R=10),
            and perm_only (R=6) at f = 0.8, plus noisy f = 0.05 (v3_margin_pos gated 12/10 rels):
              - single_rel_deg_only   (cheaper baseline: degree/refl/sym/trans only)
              - op_norm_profile_only  (||M_r E_x|| distributional profiles only)
              - single_rel_walks      (+ walk traces tr(A^m) & cycle-length spectra)
              - crst_full             (100% feature-free: single_rel_walks + J_rs + 3-way C_rst QAP)
              - crst_plus_opnorm      (crst_full + ||M_r E_x|| profiles)

  Stage II  Cross-domain entity alignment (sigma_hat in S_N) using DISCOVERED pi_hat from Stage I,
            measured directly against the exact Aut-orbit ceiling (Section 3.3):
              - f = 0.8 all26 (k = 0; exact Aut ceiling = 1.0000)
              - f = 0.8 no_order (r0..23, k = 0; exact Aut ceiling = 1.0000, no trivial order ranks)
              - f = 0.8 perm_only (r0..3,12,17, k in {0, 1}; exact Z_2 Aut ceiling 0.5000 -> 1.0000!)
              - f = 0.8 ball1_sym (r22, k in {0, 1, 2, 4}; multi-orbit stabilizer ceiling sweep)
              - f = 0.05 learnable_f05 (12 rels w/ order & 10 rels no_order, k in {0, 1, 5, 10}):
                compares fragile hard inv_wl_ac3 vs op_norm_only vs noise-tolerant
                soft_align_graph_only vs soft_align_plus_opnorm (IsoRank/Sinkhorn propagation).

  NegCtrl   Non-isomorphic world control (s520 vs distinct world s521): verifies structural
            C_rst residual & aligned edge-F1 cleanly reject non-isomorphic domains.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track2a_pilot
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track2a_pilot
"""
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P

SW, P2, MI, TF = SP.SW, SP.P2, SP.MI, SP.TF
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEED = int(os.environ.get('EV_SEED', '520'))
NAME = 'memory-interface-v6-track2a-pilot' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME

TAU_V3_MARGIN_POS = 2.71
ALL26 = tuple(range(26))
NO_ORDER = tuple(range(24))
LEARNABLE_ALL = (0, 1, 2, 3, 12, 17, 20, 21, 22, 23, 24, 25)
LEARNABLE_NO_ORDER = (0, 1, 2, 3, 12, 17, 20, 21, 22, 23)
PERM_ONLY = (0, 1, 2, 3, 12, 17)
BALL1_ONLY = (22,)


# ---------------------------------------------------------------- loading Domain A (views3) & Domain B (views1)

def compute_op_norm_profile(cv_list, w):
    """Per-relation, per-entity ||M_r E_x|| weighted norm profile of shape (R, N) in float64."""
    nr = w.shape[0]
    prof = np.zeros((nr, N), dtype=np.float64)
    with torch.no_grad():
        for r in range(nr):
            acc = np.zeros(N, dtype=np.float64)
            for j, cv in enumerate(cv_list):
                wj = float(w[r, j])
                if wj <= 0.0:
                    continue
                q = torch.einsum('kde,ne->knd', cv.M[r], cv.E)  # (K, N, D)
                nrm = q.norm(dim=-1).mean(0).double().numpy()
                acc += wj * nrm
            prof[r] = acc
    return prof


def load_domain_pair_pilot(tag, seed=SEED):
    """Loads independently trained Domain A (views3-f{tag}.pt) and Domain B (peer-ind-f{tag}.pt views1)
    on seed 520, verifies 0 B2-inter misses, checks latent unalignment, and returns unpermuted tensors."""
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, _ = MI.world(seed, N)
    nr = R.shape[0]

    # Domain A: views3
    packA = P.load_views3_pilot(tag, seed)
    predA = packA['pred_fwd'].numpy().astype(bool)
    opA = compute_op_norm_profile(packA['cv_fwd'], packA['w'])
    mposA = P.compute_relation_signals(packA, None)['margin_pos']

    # Domain B: independently trained peer-ind views1 (independent init, encoder, basis, kcode, noise, batch, stream)
    pB_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-pilot' / 'states' / f'peer-ind-f{tag}.pt'
    pB_sha = P.sha256_file(pB_path)
    ckB = torch.load(pB_path, map_location='cpu', weights_only=True)
    z = P2.Routed(nr, seed + 1000, False).z
    vsB = [DP.ScaledNoiseView(v, z, nr, seed + 2000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vsB, ckB['views1']):
        m.load_state_dict(sd); m.eval()
    wB = ckB['w1'].cpu()
    cvB = DP.compile_peer_views(vsB)
    lB, _, b2B = DP.peer_full_matrices(cvB, wB)
    predB = (lB > 0).numpy().astype(bool)
    missB = int(((lB > 0) & ~b2B).sum().item())
    assert missB == 0, f'Domain B B2-inter miss: {missB}'
    opB = compute_op_norm_profile(cvB, wB)
    mposB = [float(lB[r][lB[r] > 0].mean().item()) if (lB[r] > 0).any() else 0.0 for r in range(nr)]

    # Verify Domain A and Domain B live in unaligned latent spaces
    latent_cos = {}
    for j, vn in enumerate(('lin', 'nl')):
        EA = packA['cv_fwd'][j].E
        EB = cvB[j].E
        EA_n = EA / EA.norm(dim=1, keepdim=True).clamp(min=1e-8)
        EB_n = EB / EB.norm(dim=1, keepdim=True).clamp(min=1e-8)
        latent_cos[vn] = float((EA_n * EB_n).sum(1).abs().mean().item())

    return {
        'tag': tag, 'seed': seed, 'Rn': R.cpu().bool().numpy(),
        'predA': predA, 'predB': predB, 'opA': opA, 'opB': opB,
        'mposA': mposA, 'mposB': mposB, 'latent_cos': latent_cos,
        'ckA': {'file': packA['ck_file'], 'sha256': packA['ck_sha'], 'bytes': packA['ck_bytes']},
        'ckB': {'file': str(pB_path.relative_to(MI.ROOT)), 'sha256': pB_sha, 'bytes': pB_path.stat().st_size},
        'sanity': {'missA_fwd': packA['sanity']['miss_fwd'], 'missB_fwd': missB},
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


def scramble_domain_b(predB_sub, opB_sub, rng):
    """Applies secret random entity bijection sigma in S_N and relation bijection pi in S_R to Domain B.
    Domain B's entity v_B = sigma_inv[u_A] corresponds to Domain A's u_A, i.e., sigma[u_A] = v_B:
      predB_scr[pi[r], sigma[u], sigma[v]] == predB_sub[r, u, v].
    Returns (predB_scr, opB_scr, pi_true, sigma_true) where:
      pi_true[r_A] = r_B  and  sigma_true[u_A] = u_B.
    """
    R_sub, n = predB_sub.shape[0], predB_sub.shape[1]
    pi_true = rng.permutation(R_sub)        # r_A -> r_B
    sigma_true = rng.permutation(n)         # u_A -> u_B
    pi_inv = np.argsort(pi_true)            # r_B -> r_A
    sigma_inv = np.argsort(sigma_true)      # u_B -> u_A
    # predB_scr[r_B, u_B, v_B] = predB_sub[pi_inv[r_B], sigma_inv[u_B], sigma_inv[v_B]]
    predB_scr = predB_sub[pi_inv][:, sigma_inv, :][:, :, sigma_inv].copy()
    opB_scr = opB_sub[pi_inv][:, sigma_inv].copy()
    return predB_scr, opB_scr, pi_true, sigma_true


# ---------------------------------------------------------------- Stage I: Unlabelled Relation Matching (k = 0)

def compute_relation_invariants(A_bool, op_norm=None):
    """Computes node-permutation-invariant single-relation descriptors, pairwise overlaps J_rs,
    converse overlaps Jt_rs, and exact 3-way composition containment tensor C_rst (Section 3.3)."""
    nr, n, _ = A_bool.shape
    deg_feats = np.zeros((nr, 10), dtype=np.float64)
    walk_feats = np.zeros((nr, 18), dtype=np.float64)
    op_feats = np.zeros((nr, 9), dtype=np.float64) if op_norm is not None else None

    Af = A_bool.astype(np.float32)
    for r in range(nr):
        Ar = A_bool[r]
        out_d = Ar.sum(axis=1).astype(np.float64)
        in_d = Ar.sum(axis=0).astype(np.float64)
        refl = float(Ar.diagonal().mean())
        sym = float((Ar == Ar.T).mean())
        # Transitivity violation (fast via matmul)
        sq = (Af[r] @ Af[r]) > 0.5
        sq_cnt = int(sq.sum())
        trans_viol = float((sq & ~Ar).sum() / max(sq_cnt, 1))
        trans_cov = float(sq_cnt / (n * n))
        deg_feats[r] = [
            math.log1p(out_d.mean()), math.log1p(out_d.std()),
            math.log1p(out_d.min()), math.log1p(out_d.max()),
            math.log1p(in_d.mean()), math.log1p(in_d.std()),
            refl, sym, trans_viol, trans_cov,
        ]
        # Walk traces tr(A_r^m)/N for m=1..6 (only meaningful for sparse; normalized by mean_deg^m)
        wtr = np.zeros(6, dtype=np.float64)
        scale = max(out_d.mean(), 1.0)
        if out_d.mean() <= 64.0:
            M = Af[r] / scale
            P_mat = M
            wtr[0] = float(np.trace(P_mat) / n)
            for m_i in range(1, 6):
                P_mat = P_mat @ M
                wtr[m_i] = float(np.trace(P_mat) / n)
        # Cycle-length quantiles for near-functional (deg ~ 1) relations
        cyc_q = np.zeros(6, dtype=np.float64)
        if out_d.mean() <= 1.5 and out_d.mean() >= 0.5:
            # Follow unique/first outgoing edge up to 64 steps to extract cycle-length signature
            nxt = np.argmax(Ar, axis=1)
            has_out = out_d > 0
            clens = np.zeros(n, dtype=np.float64)
            for u in range(n):
                if not has_out[u]:
                    continue
                v = u
                for step in range(1, 65):
                    if not has_out[v]:
                        break
                    v = int(nxt[v])
                    if v == u:
                        clens[u] = step
                        break
            cyc_q = np.array([
                float((clens == 1).mean()), float((clens == 2).mean()),
                float(((clens >= 3) & (clens <= 8)).mean()),
                float(((clens >= 9) & (clens <= 16)).mean()),
                float(((clens >= 17) & (clens <= 32)).mean()),
                float((clens > 32).mean() + (clens == 0).mean()),
            ])
        # Second-order degree & 2-hop reach size
        d2 = sq.sum(axis=1).astype(np.float64)
        walk_feats[r] = np.concatenate([
            wtr, cyc_q,
            [math.log1p(d2.mean()), math.log1p(d2.std()),
             float(np.quantile(out_d, 0.25)) / n, float(np.quantile(out_d, 0.50)) / n,
             float(np.quantile(out_d, 0.75)) / n, float((out_d == 0).mean())],
        ])
        if op_norm is not None:
            v = op_norm[r]
            mu, sd = float(v.mean()), float(v.std())
            vn = (v - mu) / max(sd, 1e-8)
            skew = float(np.mean(vn ** 3))
            kurt = float(np.mean(vn ** 4))
            qs = np.quantile(vn, [0.1, 0.25, 0.5, 0.75, 0.9])
            op_feats[r] = np.concatenate([[math.log1p(max(mu, 0.0)), math.log1p(max(sd, 0.0)), skew, kurt], qs])

    # Pairwise overlap J_rs and converse overlap Jt_rs
    J = np.zeros((nr, nr), dtype=np.float64)
    Jt = np.zeros((nr, nr), dtype=np.float64)
    A_flat = Af.reshape(nr, n * n)
    At_flat = Af.transpose(0, 2, 1).reshape(nr, n * n)
    counts = A_flat.sum(axis=1).astype(np.float64)
    inter = (A_flat @ A_flat.T).astype(np.float64)
    inter_t = (A_flat @ At_flat.T).astype(np.float64)
    for r in range(nr):
        for s in range(nr):
            u_cnt = counts[r] + counts[s] - inter[r, s]
            J[r, s] = inter[r, s] / max(u_cnt, 1.0)
            ut_cnt = counts[r] + counts[s] - inter_t[r, s]
            Jt[r, s] = inter_t[r, s] / max(ut_cnt, 1.0)

    # Exact 3-way composition containment tensor C_rst = |(R_r ; R_s) cap R_t| / |R_r ; R_s|
    # Plus emptiness mask E_rs = I[|R_r ; R_s| > 0]
    C = np.zeros((nr, nr, nr), dtype=np.float64)
    E_mask = np.zeros((nr, nr), dtype=np.float64)
    # Fast per-r composition against all s
    for r in range(nr):
        comp_flat = np.empty((nr, n * n), dtype=np.float32)
        Ar_f = Af[r]
        # Fast sparse lookup for deg<=2 relations, float32 matmul otherwise
        out_deg = A_bool[r].sum(axis=1)
        if out_deg.max() <= 2:
            # Sparse gather for up to 2 neighbors per row
            idx0 = np.argmax(A_bool[r], axis=1)
            has0 = out_deg >= 1
            # Second neighbor if deg == 2
            tmp = A_bool[r].copy()
            tmp[np.arange(n), idx0] = False
            idx1 = np.argmax(tmp, axis=1)
            has1 = out_deg >= 2
            for s in range(nr):
                res = np.zeros((n, n), dtype=bool)
                res[has0] = A_bool[s][idx0[has0]]
                res[has1] |= A_bool[s][idx1[has1]]
                comp_flat[s] = res.reshape(-1)
        else:
            for s in range(nr):
                comp_flat[s] = ((Ar_f @ Af[s]) > 0.5).reshape(-1)
        comp_cnt = comp_flat.sum(axis=1).astype(np.float64)
        ov = (comp_flat @ A_flat.T).astype(np.float64)  # (nr, nr) for (s, t)
        for s in range(nr):
            if comp_cnt[s] > 0:
                E_mask[r, s] = 1.0
                C[r, s, :] = ov[s, :] / comp_cnt[s]

    return {
        'deg_feats': deg_feats, 'walk_feats': walk_feats, 'op_feats': op_feats,
        'J': J, 'Jt': Jt, 'C': C, 'E_mask': E_mask,
    }


def _norm_feat_dist(FA, FB):
    """Standardized L1 feature distance matrix (R, R) between Domain A and Domain B."""
    both = np.vstack([FA, FB])
    sd = both.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    An = FA / sd
    Bn = FB / sd
    return np.abs(An[:, None, :] - Bn[None, :, :]).mean(axis=2)


def _eval_rel_perm_obj(pi, D0, invA, invB, w_j=2.0, w_c=4.0):
    """Exact total alignment cost for relation bijection pi (r_A -> r_B)."""
    nr = len(pi)
    c0 = float(D0[np.arange(nr), pi].sum())
    Jb = invB['J'][np.ix_(pi, pi)]
    Jtb = invB['Jt'][np.ix_(pi, pi)]
    cj = float(np.abs(invA['J'] - Jb).mean() + np.abs(invA['Jt'] - Jtb).mean()) * nr
    Cb = invB['C'][np.ix_(pi, pi, pi)]
    Eb = invB['E_mask'][np.ix_(pi, pi)]
    cc = float(np.abs(invA['C'] - Cb).mean() + 0.25 * np.abs(invA['E_mask'] - Eb).mean()) * nr
    return c0 + w_j * cj + w_c * cc


def match_relations(invA, invB, mode='crst_full', seed=0):
    """Matches unlabelled relations from Domain A to Domain B (k = 0 entity anchors).
    Modes: single_rel_deg_only, op_norm_profile_only, single_rel_walks, crst_full, crst_plus_opnorm."""
    nr = invA['deg_feats'].shape[0]
    D_deg = _norm_feat_dist(invA['deg_feats'], invB['deg_feats'])
    if mode == 'single_rel_deg_only':
        _, pi = linear_sum_assignment(D_deg)
        return pi, {'obj': float(D_deg[np.arange(nr), pi].mean())}

    if mode == 'op_norm_profile_only':
        D_op = _norm_feat_dist(invA['op_feats'], invB['op_feats'])
        _, pi = linear_sum_assignment(D_op)
        return pi, {'obj': float(D_op[np.arange(nr), pi].mean())}

    D_walk = _norm_feat_dist(invA['walk_feats'], invB['walk_feats'])
    D0 = D_deg + 0.7 * D_walk
    if mode == 'single_rel_walks':
        _, pi = linear_sum_assignment(D0)
        return pi, {'obj': float(D0[np.arange(nr), pi].mean())}

    if mode == 'crst_plus_opnorm' and invA['op_feats'] is not None:
        D_op = _norm_feat_dist(invA['op_feats'], invB['op_feats'])
        D0 = D0 + 0.5 * D_op

    # Pairwise + 3-way C_rst iterative Hungarian + exact 2-opt refinement with deterministic multi-start
    rng = np.random.default_rng(seed + 911)
    best_pi = None
    best_obj = float('inf')
    n_starts = 1 if nr <= 2 else 6

    for st in range(n_starts):
        D_init = D0 if st == 0 else D0 + rng.normal(0.0, 0.15 * (1 + st * 0.3), size=D0.shape)
        _, pi = linear_sum_assignment(D_init)
        # 4 rounds of linearized QAP (J + Jt + C_rst gradient) -> Hungarian
        for _ in range(4):
            grad = D0.copy()
            # Pairwise J + Jt compatibility for assigning r_A -> s_B given current pi
            J_B_pi = invB['J'][:, pi]   # (nr_B, nr_A)
            Jt_B_pi = invB['Jt'][:, pi]
            for rA in range(nr):
                # L1 diff across all other partners
                dJ = np.abs(invA['J'][rA][None, :] - J_B_pi).mean(axis=1)
                dJt = np.abs(invA['Jt'][rA][None, :] - Jt_B_pi).mean(axis=1)
                grad[rA] += 2.0 * (dJ + dJt)
            # 3-way C_rst compatibility (treating r_A as first, second, or third slot)
            C_B_p23 = invB['C'][:, pi, :][:, :, pi]  # (nr_B, nr_A, nr_A)
            C_B_p13 = invB['C'][pi, :, :][:, :, pi]  # (nr_A, nr_B, nr_A)
            C_B_p12 = invB['C'][pi, :, :][:, pi, :]  # (nr_A, nr_A, nr_B)
            for rA in range(nr):
                dc1 = np.abs(invA['C'][rA][None, :, :] - C_B_p23).mean(axis=(1, 2))
                dc2 = np.abs(invA['C'][:, rA, :][:, None, :] - C_B_p13).mean(axis=(0, 2))
                dc3 = np.abs(invA['C'][:, :, rA][:, :, None] - C_B_p12).mean(axis=(0, 1))
                grad[rA] += 4.0 * (dc1 + dc2 + dc3) / 3.0
            _, pi_new = linear_sum_assignment(grad)
            if np.array_equal(pi_new, pi):
                break
            pi = pi_new

        # Exact 2-opt swap descent on true 3-way objective until local optimum
        cur_obj = _eval_rel_perm_obj(pi, D0, invA, invB)
        for _ in range(20):
            improved = False
            for i in range(nr):
                for j in range(i + 1, nr):
                    pi[i], pi[j] = pi[j], pi[i]
                    cand_obj = _eval_rel_perm_obj(pi, D0, invA, invB)
                    if cand_obj < cur_obj - 1e-9:
                        cur_obj = cand_obj
                        improved = True
                    else:
                        pi[i], pi[j] = pi[j], pi[i]
            if not improved:
                break
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_pi = pi.copy()

    # Record C_rst L1 residual for non-isomorphism detection
    Cb = invB['C'][np.ix_(best_pi, best_pi, best_pi)]
    crst_l1 = float(np.abs(invA['C'] - Cb).mean())
    j_l1 = float(np.abs(invA['J'] - invB['J'][np.ix_(best_pi, best_pi)]).mean())
    return best_pi, {'obj': best_obj, 'crst_l1': crst_l1, 'j_l1': j_l1}


# ---------------------------------------------------------------- Stage II: Exact Aut Ceiling & Entity Alignment

def _cycle_lengths_deg1(Ar):
    n = Ar.shape[0]
    nxt = np.argmax(Ar, axis=1)
    has = Ar.sum(axis=1) > 0
    cl = np.zeros(n, dtype=np.int32)
    for u in range(n):
        if not has[u]:
            continue
        v = u
        for step in range(1, 128):
            if not has[v]:
                break
            v = int(nxt[v])
            if v == u:
                cl[u] = step
                break
    return cl


def run_wl_color_refinement(A_bool, use_invariants=True, anchors=(), max_iters=30):
    """Deterministic WL-1 color refinement (optionally seeded with self-loop + deg-1 cycle-length
    + degree invariants and anchor IDs). Returns canonical color-signature strings per node so
    two isomorphic graphs produce IDENTICAL color signatures for matching roles!"""
    nr, n, _ = A_bool.shape
    anc_map = {a: idx + 1 for idx, a in enumerate(anchors)}

    # Initial node signatures (canonical, domain-independent!)
    cycs = {}
    if use_invariants:
        for r in range(nr):
            out_d = A_bool[r].sum(axis=1)
            if out_d.min() == 1 and out_d.max() == 1:
                cycs[r] = _cycle_lengths_deg1(A_bool[r])

    sigs = []
    for u in range(n):
        s = [anc_map.get(u, 0)]
        for r in range(nr):
            if use_invariants:
                s.append(int(A_bool[r, u, u]))
                s.append(int(A_bool[r, u].sum()))
                s.append(int(A_bool[r, :, u].sum()))
                if r in cycs:
                    s.append(int(cycs[r][u]))
        sigs.append(tuple(s))

    # Canonical rank-encoding of signatures so identical signatures get identical integer IDs across domains!
    def canonical_ids(sig_list):
        uniq_sorted = sorted(set(sig_list))
        lut = {s: i for i, s in enumerate(uniq_sorted)}
        return np.array([lut[s] for s in sig_list], dtype=np.int64), uniq_sorted

    colors, prev_sigs = canonical_ids(sigs)
    adj_f = [[np.flatnonzero(A_bool[r, u]) for u in range(n)] for r in range(nr)]
    adj_b = [[np.flatnonzero(A_bool[r, :, u]) for u in range(n)] for r in range(nr)]

    for _ in range(max_iters):
        new_sigs = []
        for u in range(n):
            parts = [int(colors[u])]
            for r in range(nr):
                af = adj_f[r][u]
                ab = adj_b[r][u]
                if len(af) <= 64:
                    cf = tuple(sorted(int(colors[v]) for v in af))
                else:
                    # Histogram summary for dense relations (canonical & fast)
                    cf = (len(af), int(colors[af].sum()), int((colors[af] * colors[af]).sum()))
                if len(ab) <= 64:
                    cb = tuple(sorted(int(colors[v]) for v in ab))
                else:
                    cb = (len(ab), int(colors[ab].sum()), int((colors[ab] * colors[ab]).sum()))
                parts.append(cf)
                parts.append(cb)
            new_sigs.append(tuple(parts))
        new_colors, cur_sigs = canonical_ids(new_sigs)
        if len(cur_sigs) == len(prev_sigs):
            break
        colors, prev_sigs = new_colors, cur_sigs

    return colors, prev_sigs


def compute_exact_aut_ceiling(Rn_sub, anchors=()):
    """Computes the exact Aut-orbit top-1 ceiling (1/N sum_u 1/|Orbit(u)| = n_orbits / N) on Rn_sub
    using invariant-seeded WL + explicit automorphism verification when orbits have size 2."""
    nr, n, _ = Rn_sub.shape
    colors, _ = run_wl_color_refinement(Rn_sub, use_invariants=True, anchors=anchors)
    counts = np.bincount(colors)
    n_classes = len(counts)
    max_cls = int(counts.max())
    # If all classes are singletons, |Aut| = 1 is mathematically proved!
    if max_cls == 1:
        return {'exact_proved': True, 'ceiling': 1.0, 'n_orbits': n, 'max_orbit': 1}
    # If all classes have size <= 2, check if swapping all size-2 pairs is a verified automorphism!
    if max_cls == 2:
        swap = np.arange(n)
        by_c = defaultdict(list)
        for u, c in enumerate(colors):
            by_c[int(c)].append(u)
        for members in by_c.values():
            if len(members) == 2:
                swap[members[0]] = members[1]
                swap[members[1]] = members[0]
        is_aut = all(np.array_equal(Rn_sub[r][np.ix_(swap, swap)], Rn_sub[r]) for r in range(nr))
        if is_aut:
            return {'exact_proved': True, 'ceiling': float(n_classes / n), 'n_orbits': n_classes, 'max_orbit': 2}
    # General symmetric case (e.g. ball1): WL partition gives a rigorous upper bound on n_orbits/N
    # (every Aut-orbit is a union of WL classes, wait: Aut-orbits are COARSER than or equal to WL classes,
    # so n_wl_classes / N >= n_aut_orbits / N!).
    return {'exact_proved': False, 'ceiling': float(n_classes / n), 'n_orbits': n_classes, 'max_orbit': max_cls}


def align_entities_wl_ac3(predA_sub, predB_matched, use_invariants=True, anchors_AB=()):
    """Cross-domain entity alignment via canonical WL color refinement + Track 1c AC-3 domain
    contraction between Domain A and matched Domain B.
    anchors_AB: list of (u_A, u_B) known anchor pairs.
    Returns expected top-1 accuracy under uniform tie-breaking, exact orbit containment, and edge F1."""
    nr, n, _ = predA_sub.shape
    ancA = [u for u, _ in anchors_AB]
    ancB = [v for _, v in anchors_AB]

    # Run JOINT canonical color refinement over the disjoint union (A + B) so identical structural roles
    # across Domain A and Domain B are GUARANTEED to get the exact same color ID (even if one domain
    # has slightly different extra/missing color classes under noise)!
    anc_mapA = {a: idx + 1 for idx, a in enumerate(ancA)}
    anc_mapB = {b: idx + 1 for idx, b in enumerate(ancB)}

    cycsA, cycsB = {}, {}
    if use_invariants:
        for r in range(nr):
            odA = predA_sub[r].sum(axis=1)
            odB = predB_matched[r].sum(axis=1)
            if odA.mean() <= 1.5 and odA.mean() >= 0.5 and odB.mean() <= 1.5 and odB.mean() >= 0.5:
                cycsA[r] = _cycle_lengths_deg1(predA_sub[r])
                cycsB[r] = _cycle_lengths_deg1(predB_matched[r])

    def init_sig(A, anc_m, cycs, u):
        s = [anc_m.get(u, 0)]
        for r in range(nr):
            if use_invariants:
                s.append(int(A[r, u, u]))
                s.append(int(A[r, u].sum()))
                s.append(int(A[r, :, u].sum()))
                if r in cycs:
                    s.append(int(cycs[r][u]))
        return tuple(s)

    sigsA = [init_sig(predA_sub, anc_mapA, cycsA, u) for u in range(n)]
    sigsB = [init_sig(predB_matched, anc_mapB, cycsB, u) for u in range(n)]
    all_u = sorted(set(sigsA) | set(sigsB))
    lut = {s: i for i, s in enumerate(all_u)}
    cA = np.array([lut[s] for s in sigsA], dtype=np.int64)
    cB = np.array([lut[s] for s in sigsB], dtype=np.int64)

    afA = [[np.flatnonzero(predA_sub[r, u]) for u in range(n)] for r in range(nr)]
    abA = [[np.flatnonzero(predA_sub[r, :, u]) for u in range(n)] for r in range(nr)]
    afB = [[np.flatnonzero(predB_matched[r, u]) for u in range(n)] for r in range(nr)]
    abB = [[np.flatnonzero(predB_matched[r, :, u]) for u in range(n)] for r in range(nr)]

    prev_n_col = len(all_u)
    for _ in range(25):
        nsA, nsB = [], []
        for u in range(n):
            pA = [int(cA[u])]
            pB = [int(cB[u])]
            for r in range(nr):
                fA, bA = afA[r][u], abA[r][u]
                fB, bB = afB[r][u], abB[r][u]
                pA.append(tuple(sorted(int(cA[v]) for v in fA)) if len(fA) <= 64 else (len(fA), int(cA[fA].sum())))
                pA.append(tuple(sorted(int(cA[v]) for v in bA)) if len(bA) <= 64 else (len(bA), int(cA[bA].sum())))
                pB.append(tuple(sorted(int(cB[v]) for v in fB)) if len(fB) <= 64 else (len(fB), int(cB[fB].sum())))
                pB.append(tuple(sorted(int(cB[v]) for v in bB)) if len(bB) <= 64 else (len(bB), int(cB[bB].sum())))
            nsA.append(tuple(pA))
            nsB.append(tuple(pB))
        all_u = sorted(set(nsA) | set(nsB))
        if len(all_u) == prev_n_col:
            break
        prev_n_col = len(all_u)
        lut = {s: i for i, s in enumerate(all_u)}
        cA = np.array([lut[s] for s in nsA], dtype=np.int64)
        cB = np.array([lut[s] for s in nsB], dtype=np.int64)

    # Build candidate domains D[u_A] = {v_B : cB[v_B] == cA[u_A]}
    by_colB = defaultdict(list)
    for vB, cb in enumerate(cB):
        by_colB[int(cb)].append(vB)

    doms = [list(by_colB.get(int(cA[uA]), [])) for uA in range(n)]
    # Pin anchors explicitly
    for uA, vB in anchors_AB:
        doms[uA] = [vB]

    # Track 1c AC-3 constraint propagation pass over sparse relations (deg <= 64) for any non-singleton domains
    sparse_rs = [r for r in range(nr) if predA_sub[r].sum(axis=1).mean() <= 64.0]
    for _ in range(4):
        changed = False
        # Propagate from singletons (exact functional/neighbor contraction!)
        singletons = [uA for uA in range(n) if len(doms[uA]) == 1]
        if not singletons:
            break
        for uA in singletons:
            vB = doms[uA][0]
            for r in sparse_rs:
                imgB = set(afB[r][vB].tolist())
                for wA in afA[r][uA]:
                    if len(doms[wA]) > 1:
                        nd = [x for x in doms[wA] if x in imgB]
                        if nd and len(nd) < len(doms[wA]):
                            doms[wA] = nd
                            changed = True
                imgB_b = set(abB[r][vB].tolist())
                for wA in abA[r][uA]:
                    if len(doms[wA]) > 1:
                        nd = [x for x in doms[wA] if x in imgB_b]
                        if nd and len(nd) < len(doms[wA]):
                            doms[wA] = nd
                            changed = True
        if not changed:
            break

    return doms


def eval_entity_domains(doms, sigma_true, predA_sub, predB_matched):
    """Evaluates candidate domains D[u_A] against ground-truth sigma_true[u_A] = u_B.
    Computes exact expected top-1 accuracy under uniform tie-breaking, exact orbit containment,
    mean domain size, and structural edge-F1 of one deterministic representative mapping."""
    n = len(sigma_true)
    exp_top1 = 0.0
    in_dom = 0
    empty = 0
    dom_sizes = []
    rep_map = np.full(n, -1, dtype=np.int64)
    used = set()
    for uA in range(n):
        d = doms[uA]
        if not d:
            empty += 1
            dom_sizes.append(n)
            continue
        dom_sizes.append(len(d))
        tB = int(sigma_true[uA])
        if tB in d:
            in_dom += 1
            exp_top1 += 1.0 / len(d)
        # Pick first unused member for representative edge-F1 check
        chosen = d[0]
        for cand in d:
            if cand not in used:
                chosen = cand
                break
        rep_map[uA] = chosen
        used.add(chosen)
    # Fill any empty slots arbitrarily for representative edge-F1
    rem = [v for v in range(n) if v not in used]
    ri = 0
    for uA in range(n):
        if rep_map[uA] < 0:
            rep_map[uA] = rem[ri]
            ri += 1

    # Structural edge agreement F1 across sparse relations (deg <= 64)
    sparse_rs = [r for r in range(predA_sub.shape[0]) if predA_sub[r].sum(axis=1).mean() <= 64.0]
    tp = fp = fn = 0
    for r in sparse_rs:
        A = predA_sub[r]
        B_al = predB_matched[r][np.ix_(rep_map, rep_map)]
        tp += int((A & B_al).sum())
        fp += int((~A & B_al).sum())
        fn += int((A & ~B_al).sum())
    edge_f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)

    return {
        'expected_top1': float(exp_top1 / n),
        'orbit_contain_rate': float(in_dom / n),
        'empty_dom_rate': float(empty / n),
        'mean_dom_size': float(np.mean(dom_sizes)),
        'rep_edge_f1': float(edge_f1),
    }


def align_entities_opnorm_only(opA_sub, opB_matched, anchors_AB=()):
    """Entity alignment using ONLY standardized per-entity [||M_r E_x||]_r vectors (zero graph edges!)."""
    # Standardize each relation row across entities independently in Domain A and Domain B
    def std_rows(X):
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        return ((X - mu) / sd).T  # (N, R)

    FA = std_rows(opA_sub)
    FB = std_rows(opB_matched)
    # Pairwise Euclidean distance (N, N)
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    sqA = (FA * FA).sum(axis=1, keepdims=True)
    sqB = (FB * FB).sum(axis=1, keepdims=True).T
    dist2 = np.maximum(sqA + sqB - 2.0 * (FA @ FB.T), 0.0)
    for uA, vB in anchors_AB:
        dist2[uA, :] = 1e6
        dist2[:, vB] = 1e6
        dist2[uA, vB] = 0.0
    # Nearest neighbor (top-1) AND Hungarian 1-to-1 bijection
    _, col_ind = linear_sum_assignment(dist2)
    return [[int(col_ind[u])] for u in range(FA.shape[0])]


def align_entities_soft_bp(predA_sub, predB_matched, opA_sub=None, opB_matched=None,
                           anchors_AB=(), use_opnorm=True, iters=18, gamma=0.85, temp=0.15):
    """Noise-tolerant IsoRank / Sinkhorn soft belief propagation for cross-domain entity alignment
    (Gold & Rangarajan 1996; Singh et al. 2008; Bayati et al. 2013).
    Propagates soft matching mass across sparse relations (forward M and converse M^T) plus
    dense class/order degree similarity, optionally seeded by continuous ||M_r E_x|| profiles."""
    nr, n, _ = predA_sub.shape

    # Build initial node-feature similarity S0 (N, N)
    featsA, featsB = [], []
    for r in range(nr):
        # Soft degree & self-loop features (always coordinate-free & noise-tolerant!)
        odA = predA_sub[r].sum(axis=1).astype(np.float64)
        idA = predA_sub[r].sum(axis=0).astype(np.float64)
        odB = predB_matched[r].sum(axis=1).astype(np.float64)
        idB = predB_matched[r].sum(axis=0).astype(np.float64)
        for vA, vB in ((odA, odB), (idA, idB), (predA_sub[r].diagonal().astype(np.float64),
                                                predB_matched[r].diagonal().astype(np.float64))):
            s = max(float(vA.std()), float(vB.std()))
            if s > 0.05:
                featsA.append((vA - vA.mean()) / s)
                featsB.append((vB - vB.mean()) / s)
        if use_opnorm and opA_sub is not None and opB_matched is not None:
            oA, oB = opA_sub[r], opB_matched[r]
            sA, sB = max(float(oA.std()), 1e-8), max(float(oB.std()), 1e-8)
            featsA.append((oA - oA.mean()) / sA)
            featsB.append((oB - oB.mean()) / sB)

    if featsA:
        FA = np.stack(featsA, axis=1)  # (N, F)
        FB = np.stack(featsB, axis=1)
        sqA = (FA * FA).sum(axis=1, keepdims=True)
        sqB = (FB * FB).sum(axis=1, keepdims=True).T
        d2 = np.maximum(sqA + sqB - 2.0 * (FA @ FB.T), 0.0) / max(FA.shape[1], 1)
        S0 = np.exp(-d2 / max(temp * 4.0, 1e-4))
    else:
        S0 = np.full((n, n), 1.0 / n, dtype=np.float64)

    # Pin anchors strongly in S0
    anc_mask_r = np.zeros(n, dtype=bool)
    anc_mask_c = np.zeros(n, dtype=bool)
    for uA, vB in anchors_AB:
        anc_mask_r[uA] = True
        anc_mask_c[vB] = True

    def pin_anchors(S):
        if not anchors_AB:
            return S
        S[anc_mask_r, :] = 0.0
        S[:, anc_mask_c] = 0.0
        for uA, vB in anchors_AB:
            S[uA, vB] = 1.0
        return S

    # Prepare sparse relations (deg <= 64) for fast message passing A_r S B_r^T + A_r^T S B_r
    sparse_ops = []
    for r in range(nr):
        md = float(predA_sub[r].sum(axis=1).mean())
        if 0.1 < md <= 64.0:
            # Row-normalize so deg-1 perm maps and deg-11 ball_1 contribute cleanly
            Af = predA_sub[r].astype(np.float32)
            Bf = predB_matched[r].astype(np.float32)
            wt = 1.0 / math.sqrt(max(md, 1.0))
            sparse_ops.append((Af, Bf, wt))
    # Also include dense relations (class/order) as soft structural agreement terms (down-weighted)
    dense_ops = []
    for r in range(nr):
        md = float(predA_sub[r].sum(axis=1).mean())
        if md > 64.0:
            # Center to {-1, +1} so A_c S B_c^T measures agreement - disagreement!
            Ac = (2.0 * predA_sub[r].astype(np.float32) - 1.0) / math.sqrt(n)
            Bc = (2.0 * predB_matched[r].astype(np.float32) - 1.0) / math.sqrt(n)
            dense_ops.append((Ac, Bc, 0.25))

    # Sinkhorn normalization helper
    def sinkhorn(M, n_sk=4):
        X = np.maximum(M, 1e-12)
        for _ in range(n_sk):
            X /= np.maximum(X.sum(axis=1, keepdims=True), 1e-12)
            X /= np.maximum(X.sum(axis=0, keepdims=True), 1e-12)
        return X

    S = sinkhorn(pin_anchors(S0.copy()), n_sk=5)
    S = pin_anchors(S)
    S0_norm = S.copy()

    for it in range(iters):
        Sf = S.astype(np.float32)
        msg = np.zeros((n, n), dtype=np.float32)
        for Af, Bf, wt in sparse_ops:
            msg += wt * (Af @ Sf @ Bf.T + Af.T @ Sf @ Bf)
        for Ac, Bc, wt in dense_ops:
            msg += wt * (Ac @ Sf @ Bc.T + Ac.T @ Sf @ Bc)
        msg64 = msg.astype(np.float64)
        # Temperature-sharpened update (Graduated Assignment / Sinkhorn)
        m_scale = max(float(msg64.std()), 1e-8)
        beta = 2.0 + 0.35 * it  # gradual sharpening
        # Combine unary S0 log-prior + neighborhood message
        logits = beta * (msg64 / m_scale) + (1.0 - gamma) * np.log(np.maximum(S0_norm, 1e-12))
        logits -= logits.max(axis=1, keepdims=True)
        S_new = sinkhorn(np.exp(np.clip(logits, -30.0, 0.0)), n_sk=5)
        S_new = pin_anchors(S_new)
        S = 0.5 * S + 0.5 * S_new

    # Project final doubly-stochastic matrix S via exact Hungarian assignment
    cost = -S.copy()
    for uA, vB in anchors_AB:
        cost[uA, :] = 1e6
        cost[:, vB] = 1e6
        cost[uA, vB] = -1e6
    _, col_ind = linear_sum_assignment(cost)
    return [[int(col_ind[u])] for u in range(n)]


# ---------------------------------------------------------------- Experiment driver

def run_regime(name, rel_idx, pack, rng, k_list=(0,), run_soft=False, run_opnorm=True):
    """Runs Stage I (unlabelled relation matching) + Stage II (entity alignment vs Aut ceiling)
    on relation subset `rel_idx`."""
    t0, c0 = time.perf_counter(), time.process_time()
    rel_idx = list(rel_idx)
    Rn_sub = pack['Rn'][rel_idx]
    predA_sub = pack['predA'][rel_idx]
    predB_sub = pack['predB'][rel_idx]
    opA_sub = pack['opA'][rel_idx]
    opB_sub = pack['opB'][rel_idx]

    # Secretly scramble Domain B entities AND relations!
    predB_scr, opB_scr, pi_true, sigma_true = scramble_domain_b(predB_sub, opB_sub, rng)

    # --- Stage I: Unlabelled relation alignment (k = 0 entity anchors) ---
    invA = compute_relation_invariants(predA_sub, opA_sub)
    invB = compute_relation_invariants(predB_scr, opB_scr)

    rel_modes = ('single_rel_deg_only', 'op_norm_profile_only', 'single_rel_walks', 'crst_full', 'crst_plus_opnorm')
    stage1 = {}
    pi_discovered = None
    for m in rel_modes:
        pi_hat, info = match_relations(invA, invB, mode=m, seed=pack['seed'] + len(rel_idx))
        acc = float((pi_hat == pi_true).mean())
        stage1[m] = {'rel_acc': acc, 'n_correct': int((pi_hat == pi_true).sum()), 'n_rel': len(rel_idx), **info}
        if m == 'crst_full':
            pi_discovered = pi_hat

    # Reorder Domain B using DISCOVERED pi_hat (end-to-end zero-label!)
    predB_matched = predB_scr[pi_discovered]
    opB_matched = opB_scr[pi_discovered]

    # --- Stage II: Entity alignment across anchor counts k in k_list ---
    # Sample nested random anchors once
    max_k = max(k_list)
    anc_pool = rng.choice(N, max_k, replace=False).tolist() if max_k > 0 else []

    stage2 = {}
    for k in k_list:
        anc_uA = anc_pool[:k]
        anc_AB = [(uA, int(sigma_true[uA])) for uA in anc_uA]
        aut_info = compute_exact_aut_ceiling(Rn_sub, anchors=anc_uA)

        k_out = {'k': k, 'aut_ceiling': aut_info}

        # 1. Plain 1-WL (no cycle/self-loop invariants)
        dom_wl1 = align_entities_wl_ac3(predA_sub, predB_matched, use_invariants=False, anchors_AB=anc_AB)
        k_out['wl1_plain'] = eval_entity_domains(dom_wl1, sigma_true, predA_sub, predB_matched)

        # 2. Invariant-seeded WL + Track 1c AC-3 (100% feature-free!)
        dom_inv = align_entities_wl_ac3(predA_sub, predB_matched, use_invariants=True, anchors_AB=anc_AB)
        k_out['inv_wl_ac3'] = eval_entity_domains(dom_inv, sigma_true, predA_sub, predB_matched)

        # 3. Continuous ||M_r E_x|| operator-response profile only
        if run_opnorm:
            dom_op = align_entities_opnorm_only(opA_sub, opB_matched, anchors_AB=anc_AB)
            k_out['op_norm_only'] = eval_entity_domains(dom_op, sigma_true, predA_sub, predB_matched)

        # 4. Noise-tolerant soft BP (IsoRank/Sinkhorn) with and without ||M_r E_x||
        if run_soft:
            dom_sg = align_entities_soft_bp(predA_sub, predB_matched, None, None, anchors_AB=anc_AB, use_opnorm=False)
            k_out['soft_align_graph_only'] = eval_entity_domains(dom_sg, sigma_true, predA_sub, predB_matched)
            dom_so = align_entities_soft_bp(predA_sub, predB_matched, opA_sub, opB_matched, anchors_AB=anc_AB, use_opnorm=True)
            k_out['soft_align_plus_opnorm'] = eval_entity_domains(dom_so, sigma_true, predA_sub, predB_matched)

        stage2[f'k{k}'] = k_out

    return {
        'regime': name, 'n_rel': len(rel_idx), 'rel_idx': rel_idx,
        'stage1_relation_matching': stage1, 'stage2_entity_alignment': stage2,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


def run_noniso_control(pack08, rng):
    """Non-isomorphic negative control: aligns Domain A (s520) against a distinct world (s521 GT),
    measuring C_rst L1 residual and aligned edge-F1 vs isomorphic pair."""
    R_other, _, _, _, _ = MI.world(pack08['seed'] + 1, N)
    pred_other = R_other.cpu().bool().numpy()
    # Scramble non-isomorphic world
    pi_dummy = rng.permutation(26)
    sig_dummy = rng.permutation(N)
    pred_other_scr = pred_other[np.argsort(pi_dummy)][:, np.argsort(sig_dummy), :][:, :, np.argsort(sig_dummy)]
    invA = compute_relation_invariants(pack08['predA'], None)
    invO = compute_relation_invariants(pred_other_scr, None)
    pi_hat, info = match_relations(invA, invO, mode='crst_full', seed=pack08['seed'] + 77)
    doms = align_entities_wl_ac3(pack08['predA'], pred_other_scr[pi_hat], use_invariants=True, anchors_AB=())
    res_e = eval_entity_domains(doms, sig_dummy, pack08['predA'], pred_other_scr[pi_hat])
    return {'crst_l1': info['crst_l1'], 'j_l1': info['j_l1'], 'rep_edge_f1': res_e['rep_edge_f1'],
            'empty_dom_rate': res_e['empty_dom_rate']}


def main():
    torch.set_num_threads(1)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    print(f'=== Track 2a pilot (seed={SEED}, smoke={SMOKE}) ===', flush=True)

    pack08 = load_domain_pair_pilot('0.8', SEED)
    pack05 = load_domain_pair_pilot('0.05', SEED)
    print(f'Loaded seed-{SEED} independent Domain A (views3) & Domain B (peer-ind views1): '
          f'f0.8={pack08["wall_seconds"]:.1f}s (lat_cos={pack08["latent_cos"]}), '
          f'f0.05={pack05["wall_seconds"]:.1f}s', flush=True)

    rng = np.random.default_rng(SEED * 100 + 61)
    regimes = {}

    # 1. f=0.8 all26 (k=0)
    regimes['f08_all26'] = run_regime('f08_all26', ALL26, pack08, rng, k_list=(0,), run_soft=False, run_opnorm=True)
    # 2. f=0.8 no_order (r0..23, k=0)
    regimes['f08_no_order'] = run_regime('f08_no_order', NO_ORDER, pack08, rng, k_list=(0,), run_soft=False, run_opnorm=True)
    # 3. f=0.8 perm_only (r0..3,12,17, k in {0, 1}) — exact Z_2 Aut-orbit ceiling (0.500 -> 1.000)!
    regimes['f08_perm_only'] = run_regime('f08_perm_only', PERM_ONLY, pack08, rng, k_list=(0, 1), run_soft=False, run_opnorm=True)
    # 4. f=0.8 ball1_sym (r22, k in {0, 1, 2, 4}) — multi-orbit stabilizer ceiling sweep!
    regimes['f08_ball1_sym'] = run_regime('f08_ball1_sym', BALL1_ONLY, pack08, rng,
                                          k_list=(0, 1, 4) if SMOKE else (0, 1, 2, 4), run_soft=False, run_opnorm=False)
    # 5. f=0.05 noisy learnable (v3_margin_pos gated 12 rels & 10 no_order rels)
    trusted05_A = [r for r in range(26) if pack05['mposA'][r] >= TAU_V3_MARGIN_POS]
    trusted05_B = [r for r in range(26) if pack05['mposB'][r] >= 2.145]  # 2-view base_margin_pos reference logged
    regimes['f05_learnable12'] = run_regime('f05_learnable12', LEARNABLE_ALL, pack05, rng,
                                            k_list=(0, 5) if SMOKE else (0, 1, 5, 10), run_soft=True, run_opnorm=True)
    regimes['f05_no_order10'] = run_regime('f05_no_order10', LEARNABLE_NO_ORDER, pack05, rng,
                                           k_list=(0, 5) if SMOKE else (0, 1, 5, 10), run_soft=True, run_opnorm=True)

    noniso = run_noniso_control(pack08, rng)

    for rn, rv in regimes.items():
        s1 = rv['stage1_relation_matching']
        print(f'\n--- {rn} (R={rv["n_rel"]}, {rv["wall_seconds"]:.1f}s) ---', flush=True)
        print(f'  Stage I rel_acc: deg={s1["single_rel_deg_only"]["rel_acc"]:.3f} '
              f'opnorm={s1["op_norm_profile_only"]["rel_acc"]:.3f} '
              f'walks={s1["single_rel_walks"]["rel_acc"]:.3f} '
              f'crst={s1["crst_full"]["rel_acc"]:.3f} (L1={s1["crst_full"]["crst_l1"]:.4f}) '
              f'crst+op={s1["crst_plus_opnorm"]["rel_acc"]:.3f}', flush=True)
        for kk, kv in rv['stage2_entity_alignment'].items():
            ac = kv['aut_ceiling']
            line = (f'  Stage II {kk} (Aut ceil={ac["ceiling"]:.4f}, proved={ac["exact_proved"]}): '
                    f'wl1={kv["wl1_plain"]["expected_top1"]:.4f} '
                    f'inv_wl_ac3={kv["inv_wl_ac3"]["expected_top1"]:.4f} (orb={kv["inv_wl_ac3"]["orbit_contain_rate"]:.3f}, f1={kv["inv_wl_ac3"]["rep_edge_f1"]:.3f})')
            if 'op_norm_only' in kv:
                line += f' opnorm={kv["op_norm_only"]["expected_top1"]:.4f}'
            if 'soft_align_graph_only' in kv:
                line += (f' soft_g={kv["soft_align_graph_only"]["expected_top1"]:.4f}'
                         f' soft+op={kv["soft_align_plus_opnorm"]["expected_top1"]:.4f} (f1={kv["soft_align_plus_opnorm"]["rep_edge_f1"]:.3f})')
            print(line, flush=True)

    print(f'\n--- Non-isomorphic negative control (s520 vs s521) ---', flush=True)
    print(f'  crst_l1={noniso["crst_l1"]:.4f} (vs iso {regimes["f08_all26"]["stage1_relation_matching"]["crst_full"]["crst_l1"]:.4f}), '
          f'rep_edge_f1={noniso["rep_edge_f1"]:.4f}, empty_dom_rate={noniso["empty_dom_rate"]:.3f}', flush=True)

    def strip_timing(obj):
        if isinstance(obj, dict):
            return {k: strip_timing(v) for k, v in obj.items() if k not in ('wall_seconds', 'cpu_seconds')}
        return obj

    sci = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE,
        'inputs': {
            'f0.8': {'domainA': pack08['ckA'], 'domainB': pack08['ckB'], 'latent_cos': pack08['latent_cos'], 'sanity': pack08['sanity']},
            'f0.05': {'domainA': pack05['ckA'], 'domainB': pack05['ckB'], 'latent_cos': pack05['latent_cos'], 'sanity': pack05['sanity'],
                      'trusted05_A_count': len(trusted05_A), 'trusted05_B_count': len(trusted05_B)},
        },
        'regimes': strip_timing(regimes),
        'noniso_control': noniso,
    }
    sci_path = Path(str(REPORT) + '.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    runtime = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'script_sha256': P.sha256_file(__file__),
        'scientific_json_sha256': sci_sha,
        **P.git_info(),
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
            'device': 'cpu', 'dtype_params': 'float32', 'dtype_readout': 'float64',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'load_f0.8_wall': pack08['wall_seconds'], 'load_f0.05_wall': pack05['wall_seconds'],
            'per_regime_wall': {k: v['wall_seconds'] for k, v in regimes.items()},
            'peak_rss_kib': int(ru.ru_maxrss), 'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None, 'peak_cuda_reason': 'CPU-only zero-training evaluation',
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'\nWrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s '
          f'peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
