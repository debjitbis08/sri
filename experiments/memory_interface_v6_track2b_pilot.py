"""Step 3 / Track 2b pilot: sparse/on-demand event & pair nodes for non-decomposable ternary relations (seed 520).

Doc: docs/memory-interface-v6-track2b-pilot.md

Tests functional projections (pi_1, pi_2, res) on reified pair/event nodes over the frozen
learned views3 entity codes E (N = 1,024, d_in = 128 = [E_lin, E_nl]) from seed 520
(keeping fresh confirmation seeds 556-560 untouched), comparing 5 representations across
5 ternary relation regimes (Section 4.2 #3):

  Ternary regimes (all on N = 1,024 entities):
    - T1_xor             : bitwise XOR (F_2^10, non-decomposable abelian quasigroup)
    - T2_mod_add         : (x + y) mod 1024 (Z_1024, non-decomposable nonlinear carries)
    - T3_dihedral        : non-abelian dihedral group D_512 (non-commutative x o y != y o x)
    - T4_decomposable    : decomposable control R_0(x, y) AND R_1(y, z) (needs 0 pair nodes)
    - T5_episodic_random : M = 8,192 arbitrary non-algebraic random triples (honest limit:
                           on-demand cannot extrapolate; sparse observed storage wins)

  Representation arms:
    1. binary_proj_baseline  : 2-way projections (R_12, R_13, R_23) over U alone (no pair nodes)
    2. full_pair_table       : Theta(N^2) = 1,048,576 materialized pair nodes (analytical/measured cost ref)
    3. sparse_observed_events: O(M) stored observed event nodes (M = 8,192 = 0.78% of N^2), no synthesis
    4. sym_sum_pair          : cheaper orderless pair encoder phi(E_x + E_y, U(E_x)*U(E_y))
    5. on_demand_pair_net    : ordered BilinearPairNet phi(E_x, E_y) with functional projections
                               (pi_1, pi_2, res), trained ONLY on M = 8,192 (0.78% of N^2) pairs,
                               materializing witnesses strictly on demand.

  Query evaluations:
    - obs_fwd        : observed pair lookup (x o y = ?)
    - unseen_fwd     : held-out unobserved pair generalization (x o y = ?) + pi_1 / pi_2 recovery
    - chain2_unseen  : 2-step composition (x o y) o w = ? requiring unobserved intermediate witness
    - unseen_inv     : inverse query (x o ? = z) by on-demand scoring of N = 1,024 candidates
    - ternary_csp    : Track 1c AC-3 + Track 2b on-demand pair nodes solving
                       ball_1(a, x) & ball_1(b, y) & (x o y = z) & class(c, z) & order(d, z),
                       measuring accuracy AND pair nodes created vs N^2 = 1,048,576.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track2b_pilot
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track2b_pilot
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
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P

SW, P2, MI = SP.SW, SP.P2, SP.MI
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEED = int(os.environ.get('EV_SEED', '520'))
NAME = 'memory-interface-v6-track2b-pilot' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME

M_OBS = 4096 if SMOKE else 8192      # 0.78% of N^2 = 1,048,576
N_STEPS = 300 if SMOKE else 1200
BATCH_SIZE = 256
N_TEST_PAIRS = 512 if SMOKE else 2048
N_CHAIN2 = 256 if SMOKE else 1024
N_INV = 128 if SMOKE else 256
N_CSP = 32 if SMOKE else 128


# ---------------------------------------------------------------- entity bank & ternary ops

def extract_views3_codes_and_bits(seed, ck_views, z_tensor):
    """Extracts frozen normalized [E_lin, E_nl] codes (N, 128) and exact 10-bit integer value mapping."""
    nr = 26
    vs = [DP.ScaledNoiseView(v, z_tensor, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs, ck_views[:2]):
        m.load_state_dict(sd); m.eval()
    with torch.no_grad():
        E_lin = F.normalize(vs[0].E, dim=-1)
        E_nl = F.normalize(vs[1].E, dim=-1)
        E = torch.cat([E_lin, E_nl], dim=1) / math.sqrt(2.0)  # (N, 128), unit norm
    bits = (z_tensor > 0).long()
    weights = (1 << torch.arange(bits.shape[1]))
    val = (bits * weights).sum(1)
    val_to_id = torch.empty(N, dtype=torch.long)
    val_to_id[val] = torch.arange(N)
    return E.contiguous(), val, val_to_id


def eval_ternary_op(op_name, x, y, val, val_to_id):
    """Exact ground-truth ternary operation z = x o y aligned with v6's 10-bit entity features."""
    vx, vy = val[x], val[y]
    if op_name == 'T1_xor':
        vz = vx ^ vy
    elif op_name == 'T2_mod_add':
        vz = (vx + vy) % N
    elif op_name == 'T3_dihedral':
        # Non-abelian dihedral group D_512: element = (r^a s^b), a in 0..511, b in 0..1
        a, b = vx >> 1, vx & 1
        c, d = vy >> 1, vy & 1
        r = (a + torch.where(b == 0, c, -c)) % 512
        vz = (r << 1) | (b ^ d)
    else:
        raise ValueError(op_name)
    return val_to_id[vz]


# ---------------------------------------------------------------- ordered & symmetric pair encoders

class BilinearPairNet(nn.Module):
    """Compact compositional pair encoder phi_pair(E_x, E_y) -> pair node e in R^{d_p}
    with bilinear functional projections pi_1(e, x), pi_2(e, y), and ternary result res(e, z).
    When sym=True, enforces orderless binding phi(E_x + E_y, U(E_x) * U(E_y)) as cheaper baseline."""

    def __init__(self, d_in=128, d_p=128, d_h=256, sym=False):
        super().__init__()
        self.sym = sym
        self.d_in, self.d_p, self.d_h = d_in, d_p, d_h
        self.U = nn.Linear(d_in, d_h)
        self.V = self.U if sym else nn.Linear(d_in, d_h)
        in_mlp = (d_in + d_h) if sym else (2 * d_in + d_h)
        self.enc = nn.Sequential(nn.Linear(in_mlp, d_h), nn.GELU(), nn.Linear(d_h, d_p))
        self.W_pi1 = nn.Linear(d_p, d_in, bias=False)
        self.W_pi2 = nn.Linear(d_p, d_in, bias=False)
        self.W_res = nn.Linear(d_p, d_in, bias=False)
        self.temp = nn.Parameter(torch.tensor(12.0))

    def encode(self, ex, ey):
        bilin = self.U(ex) * self.V(ey)
        h = torch.cat([ex + ey, bilin], dim=-1) if self.sym else torch.cat([ex, ey, bilin], dim=-1)
        return F.normalize(self.enc(h), dim=-1)

    def readouts(self, e, E_bank):
        t = self.temp.clamp(1.0, 40.0)
        return (t * (self.W_pi1(e) @ E_bank.T),
                t * (self.W_pi2(e) @ E_bank.T),
                t * (self.W_res(e) @ E_bank.T))

    def res_logits(self, e, E_bank):
        t = self.temp.clamp(1.0, 40.0)
        return t * (self.W_res(e) @ E_bank.T)

    def param_bytes(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())


def train_pair_net(E, x_tr, y_tr, z_tr, seed, sym=False, steps=N_STEPS):
    t0, c0 = time.perf_counter(), time.process_time()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    net = BilinearPairNet(d_in=E.shape[1], d_p=128, d_h=256, sym=sym)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    # Hold peak lr=3e-3 through 75% of training (needed for non-abelian D_512 phase transition), then cool to 3e-4
    decay_start = int(0.75 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 if s < decay_start else max(0.1, 1.0 - 0.9 * (s - decay_start) / max(steps - decay_start, 1))
    )
    m = len(x_tr)
    net.train()
    for _ in range(steps):
        bi = torch.randint(0, m, (BATCH_SIZE,), generator=g)
        e = net.encode(E[x_tr[bi]], E[y_tr[bi]])
        l1, l2, lr_ = net.readouts(e, E)
        loss = F.cross_entropy(lr_, z_tr[bi]) + 0.5 * (F.cross_entropy(l1, x_tr[bi]) + F.cross_entropy(l2, y_tr[bi]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net, {'train_wall_seconds': time.perf_counter() - t0,
                 'train_cpu_seconds': time.process_time() - c0,
                 'param_bytes': net.param_bytes(),
                 'param_count': sum(p.numel() for p in net.parameters())}


# ---------------------------------------------------------------- Evaluators

def eval_algebraic_regime(op_name, E, val, val_to_id, pred_v3, Rn, seed):
    """Evaluates binary_proj, sparse_observed, sym_sum_pair, and on_demand_pair_net on a
    non-decomposable quasigroup ternary relation (T1_xor, T2_mod_add, or T3_dihedral)."""
    g = torch.Generator().manual_seed(seed * 100 + 71 + sum(ord(c) for c in op_name))
    idx = torch.randperm(N * N, generator=g)
    tr_idx = idx[:M_OBS]
    te_idx = idx[M_OBS:M_OBS + N_TEST_PAIRS]

    x_tr, y_tr = tr_idx // N, tr_idx % N
    z_tr = eval_ternary_op(op_name, x_tr, y_tr, val, val_to_id)
    x_te, y_te = te_idx // N, te_idx % N
    z_te = eval_ternary_op(op_name, x_te, y_te, val, val_to_id)
    obs_set = set(tr_idx.tolist())

    # 2-step chained composition queries: (x o y) o w = z_final (assert neither (x, y) nor (u, w) in obs_set)
    c2_x, c2_y, c2_w, c2_u, c2_z = [], [], [], [], []
    rng = np.random.default_rng(seed * 100 + 72 + sum(ord(c) for c in op_name))
    while len(c2_x) < N_CHAIN2:
        x = int(rng.integers(0, N)); y = int(rng.integers(0, N)); w = int(rng.integers(0, N))
        u = int(eval_ternary_op(op_name, torch.tensor([x]), torch.tensor([y]), val, val_to_id)[0])
        if (x * N + y) in obs_set or (u * N + w) in obs_set:
            continue
        zf = int(eval_ternary_op(op_name, torch.tensor([u]), torch.tensor([w]), val, val_to_id)[0])
        c2_x.append(x); c2_y.append(y); c2_w.append(w); c2_u.append(u); c2_z.append(zf)
    c2_x_t = torch.tensor(c2_x); c2_y_t = torch.tensor(c2_y); c2_w_t = torch.tensor(c2_w)
    c2_u_t = torch.tensor(c2_u); c2_z_t = torch.tensor(c2_z)

    # Inverse queries (x, z) -> y (unseen pairs)
    inv_x, inv_y, inv_z = x_te[:N_INV], y_te[:N_INV], z_te[:N_INV]

    # Conjunctive ternary CSP queries (Track 1c AC-3 + Track 2b on-demand pairs):
    #   ball_1(a, x) & ball_1(b, y) & (x o y = z) & class(r_c, c, z) & order(r_o, d, z)
    csp_qs = []
    while len(csp_qs) < N_CSP:
        x0 = int(rng.integers(0, N)); y0 = int(rng.integers(0, N))
        if (x0 * N + y0) in obs_set:
            continue
        z0 = int(eval_ternary_op(op_name, torch.tensor([x0]), torch.tensor([y0]), val, val_to_id)[0])
        a_cands = np.flatnonzero(Rn[22, :, x0])
        b_cands = np.flatnonzero(Rn[22, :, y0])
        rc = int(rng.choice([20, 21]))
        ro = int(rng.choice([24, 25]))
        c_cands = np.flatnonzero(Rn[rc, :, z0])
        d_cands = np.flatnonzero(Rn[ro, :, z0])
        if len(c_cands) == 0 or len(d_cands) == 0:
            continue
        csp_qs.append((int(a_cands[rng.integers(len(a_cands))]),
                       int(b_cands[rng.integers(len(b_cands))]),
                       rc, int(c_cands[rng.integers(len(c_cands))]),
                       ro, int(d_cands[rng.integers(len(d_cands))])))

    # 1. Binary projection baseline (analytical + exact empirical check on quasigroup: all 2-way projections are U x U!)
    # Every (x, y) has a unique z, so R_12 = R_13 = R_23 = U x U -> predicts all N entities for every (x, y) -> F1 = 2/(N+1)
    bin_proj = {
        'unseen_fwd_f1': float(2.0 / (N + 1)),
        'unseen_fwd_top1_expected': float(1.0 / N),
        'note': 'Exact: every 2-way projection of a quasigroup is universal U x U',
    }

    # 2. Sparse observed events (stores ONLY M_OBS observed event nodes, NO on-demand synthesis)
    obs_hit_unseen = sum(1 for idx_i in te_idx.tolist() if idx_i in obs_set) / N_TEST_PAIRS
    # Check how many CSP queries have AT LEAST ONE valid solution inside obs_set
    obs_csp_hit = 0
    for a, b, rc, c, ro, d in csp_qs:
        Dx = np.flatnonzero(pred_v3[22, a])
        Dy = np.flatnonzero(pred_v3[22, b])
        found = False
        for ux in Dx:
            for uy in Dy:
                if int(ux) * N + int(uy) in obs_set:
                    uz = int(eval_ternary_op(op_name, torch.tensor([int(ux)]), torch.tensor([int(uy)]), val, val_to_id)[0])
                    if pred_v3[rc, c, uz] and pred_v3[ro, d, uz]:
                        found = True
                        break
            if found:
                break
        if found:
            obs_csp_hit += 1
    sparse_obs = {
        'obs_fwd_acc': 1.0,
        'unseen_fwd_acc': float(obs_hit_unseen),
        'chain2_unseen_acc': 0.0,
        'unseen_inv_acc': 0.0,
        'ternary_csp_valid_rate': float(obs_csp_hit / N_CSP),
        'missing_witness_rate_unseen': 1.0 - float(obs_hit_unseen),
        'stored_pair_nodes': M_OBS,
        'pair_code_bytes_f32': M_OBS * 128 * 4,
    }

    # 3 & 4. Train sym_sum_pair (cheaper baseline) and on_demand_pair_net (ordered functional projections)
    arms_out = {'binary_proj_baseline': bin_proj, 'sparse_observed_events': sparse_obs}
    for aname, sym_flag in (('sym_sum_pair', True), ('on_demand_pair_net', False)):
        net, tr_meta = train_pair_net(E, x_tr, y_tr, z_tr, seed=seed * 10 + (1 if sym_flag else 2), sym=sym_flag)
        with torch.no_grad():
            # Observed lookup accuracy
            e_obs = net.encode(E[x_tr[:N_TEST_PAIRS]], E[y_tr[:N_TEST_PAIRS]])
            _, _, lr_obs = net.readouts(e_obs, E)
            obs_acc = float((lr_obs.argmax(1) == z_tr[:N_TEST_PAIRS]).float().mean().item())

            # Unseen forward generalization + pi_1, pi_2 projection recovery
            e_te = net.encode(E[x_te], E[y_te])
            l1, l2, lr_te = net.readouts(e_te, E)
            pi1_acc = float((l1.argmax(1) == x_te).float().mean().item())
            pi2_acc = float((l2.argmax(1) == y_te).float().mean().item())
            unseen_acc = float((lr_te.argmax(1) == z_te).float().mean().item())

            # 2-step chained composition with unobserved intermediate witness: e1=<x,y>->u_hat, e2=<u_hat,w>->z_hat
            e1 = net.encode(E[c2_x_t], E[c2_y_t])
            l1_1, l2_1, lr1 = net.readouts(e1, E)
            u_hat = lr1.argmax(1)
            e2 = net.encode(E[u_hat], E[c2_w_t])
            l1_2, l2_2, lr2 = net.readouts(e2, E)
            z_hat = lr2.argmax(1)
            chain2_acc = float((z_hat == c2_z_t).float().mean().item())
            chain2_pi_all = float(((l1_1.argmax(1) == c2_x_t) & (l2_1.argmax(1) == c2_y_t) &
                                   (l1_2.argmax(1) == u_hat) & (l2_2.argmax(1) == c2_w_t)).float().mean().item())

            # Inverse query (x o ? = z): synthesize N = 1,024 on-demand pairs <x, y'> and pick argmax_y' score(z)
            inv_hits = 0
            all_y = torch.arange(N)
            Ey_all = E[all_y]
            for i in range(N_INV):
                xi = int(inv_x[i]); zi = int(inv_z[i]); yi_true = int(inv_y[i])
                ex_rep = E[xi].unsqueeze(0).expand(N, -1)
                e_cand = net.encode(ex_rep, Ey_all)
                # Score ONLY target entity zi via W_res(e_cand) . E[zi]!
                scores = net.temp.clamp(1.0, 40.0) * (net.W_res(e_cand) @ E[zi])
                if int(scores.argmax().item()) == yi_true:
                    inv_hits += 1
            inv_acc = inv_hits / N_INV

            # Conjunctive ternary CSP (Track 1c AC-3 + Track 2b on-demand pair nodes!)
            csp_valid = 0
            csp_pairs_list = []
            for a, b, rc, c, ro, d in csp_qs:
                # Step 1 (Track 1c): narrow D_x and D_y via sparse ball_1 B2-inter
                Dx = np.flatnonzero(pred_v3[22, a])
                Dy = np.flatnonzero(pred_v3[22, b])
                nx, ny = len(Dx), len(Dy)
                csp_pairs_list.append(nx * ny)
                if nx == 0 or ny == 0:
                    continue
                # Step 2 (Track 2b): synthesize ONLY |D_x| * |D_y| (~121) pair nodes on demand!
                gx = torch.tensor(np.repeat(Dx, ny), dtype=torch.long)
                gy = torch.tensor(np.tile(Dy, nx), dtype=torch.long)
                e_grid = net.encode(E[gx], E[gy])
                l_res = net.res_logits(e_grid, E)  # (nx*ny, N)
                z_pred = l_res.argmax(1)
                # Step 3 (Track 1c pointwise filter): check dense class & order on predicted z_pred
                z_np = z_pred.numpy()
                ok_mask = pred_v3[rc, c, z_np] & pred_v3[ro, d, z_np]
                if ok_mask.any():
                    # Pick highest-margin valid candidate
                    margins = l_res.max(1).values.numpy()
                    ok_idxs = np.flatnonzero(ok_mask)
                    best_i = int(ok_idxs[np.argmax(margins[ok_idxs])])
                    ux, uy, uz = int(gx[best_i]), int(gy[best_i]), int(z_np[best_i])
                    # Verify against GROUND-TRUTH R and exact ternary op!
                    gt_z = int(eval_ternary_op(op_name, torch.tensor([ux]), torch.tensor([uy]), val, val_to_id)[0])
                    if Rn[22, a, ux] and Rn[22, b, uy] and uz == gt_z and Rn[rc, c, uz] and Rn[ro, d, uz]:
                        csp_valid += 1
            csp_acc = csp_valid / N_CSP
            mean_csp_pairs = float(np.mean(csp_pairs_list))

        arms_out[aname] = {
            'obs_fwd_acc': obs_acc,
            'unseen_fwd_acc': unseen_acc,
            'pi1_unseen_acc': pi1_acc,
            'pi2_unseen_acc': pi2_acc,
            'chain2_unseen_acc': chain2_acc,
            'chain2_all_pi_acc': chain2_pi_all,
            'unseen_inv_acc': inv_acc,
            'ternary_csp_valid_rate': csp_acc,
            'ternary_csp_mean_ondemand_pairs': mean_csp_pairs,
            'pair_node_reduction_vs_N2': float((N * N) / max(mean_csp_pairs, 1.0)),
            'param_bytes': tr_meta['param_bytes'],
            'param_count': tr_meta['param_count'],
            'storage_reduction_vs_full_table_bytes': float((N * N * 128 * 4) / tr_meta['param_bytes']),
            'train_wall_seconds': tr_meta['train_wall_seconds'],
            'train_cpu_seconds': tr_meta['train_cpu_seconds'],
        }

    return arms_out


def eval_controls(E, pred_v3, Rn, seed):
    """Evaluates:
      - T4_decomposable: A(x, y, z) <=> R_0(x, y) & R_1(y, z) (binary projections suffice, 0 pair nodes)
      - T5_episodic_random: M_OBS arbitrary random non-algebraic triples (sparse observed wins; on-demand cannot extrapolate)."""
    # T4: Decomposable control (exact binary conjunction on views3 pred_v3 vs ground-truth Rn)
    rng = np.random.default_rng(seed * 100 + 75)
    xs = rng.integers(0, N, size=512)
    tp = fp = fn = 0
    for x in xs:
        ys_gt = np.flatnonzero(Rn[0, x])
        gt_pairs = {(int(y), int(z)) for y in ys_gt for z in np.flatnonzero(Rn[1, y])}
        ys_pr = np.flatnonzero(pred_v3[0, x])
        pr_pairs = {(int(y), int(z)) for y in ys_pr for z in np.flatnonzero(pred_v3[1, y])}
        tp += len(gt_pairs & pr_pairs)
        fp += len(pr_pairs - gt_pairs)
        fn += len(gt_pairs - pr_pairs)
    t4_f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)

    # T5: Arbitrary random episodic triples (zero algebraic structure!)
    g = torch.Generator().manual_seed(seed * 100 + 76)
    idx = torch.randperm(N * N, generator=g)
    tr_idx = idx[:M_OBS]; te_idx = idx[M_OBS:M_OBS + N_TEST_PAIRS]
    x_tr, y_tr = tr_idx // N, tr_idx % N
    z_tr = torch.randint(0, N, (M_OBS,), generator=g)
    x_te, y_te = te_idx // N, te_idx % N
    z_te = torch.randint(0, N, (N_TEST_PAIRS,), generator=g)

    net, tr_meta = train_pair_net(E, x_tr, y_tr, z_tr, seed=seed * 10 + 9, sym=False)
    with torch.no_grad():
        e_obs = net.encode(E[x_tr[:N_TEST_PAIRS]], E[y_tr[:N_TEST_PAIRS]])
        _, _, lr_obs = net.readouts(e_obs, E)
        obs_acc = float((lr_obs.argmax(1) == z_tr[:N_TEST_PAIRS]).float().mean().item())
        e_te = net.encode(E[x_te], E[y_te])
        l1, l2, lr_te = net.readouts(e_te, E)
        pi1_acc = float((l1.argmax(1) == x_te).float().mean().item())
        pi2_acc = float((l2.argmax(1) == y_te).float().mean().item())
        unseen_acc = float((lr_te.argmax(1) == z_te).float().mean().item())

    return {
        'T4_decomposable': {
            'binary_proj_baseline': {'f1': float(t4_f1), 'pair_nodes_needed': 0},
        },
        'T5_episodic_random': {
            'sparse_observed_events': {'obs_fwd_acc': 1.0, 'unseen_fwd_acc': 0.0, 'stored_pair_nodes': M_OBS,
                                       'pair_code_bytes_f32': M_OBS * 128 * 4},
            'on_demand_pair_net': {'obs_fwd_acc': obs_acc, 'unseen_fwd_acc': unseen_acc,
                                   'pi1_unseen_acc': pi1_acc, 'pi2_unseen_acc': pi2_acc,
                                   'train_wall_seconds': tr_meta['train_wall_seconds'],
                                   'train_cpu_seconds': tr_meta['train_cpu_seconds']},
        },
    }


def storage_scaling_table(param_bytes, d_p=128):
    """Exact storage comparison across N in {64, 128, 256, 512, 1024} (float32 pair codes)."""
    rows = []
    for n_s in (64, 128, 256, 512, 1024):
        full_b = n_s * n_s * d_p * 4
        m_sparse = min(M_OBS, n_s * n_s // 4)
        sparse_b = m_sparse * d_p * 4
        rows.append({
            'N': n_s,
            'full_pair_table_bytes': full_b,
            'sparse_observed_bytes': sparse_b,
            'on_demand_param_bytes': param_bytes,
            'full_over_ondemand_ratio': float(full_b / param_bytes),
        })
    return rows


def main():
    torch.set_num_threads(4)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    print(f'=== Track 2b pilot (seed={SEED}, smoke={SMOKE}, M_OBS={M_OBS}, steps={N_STEPS}) ===', flush=True)

    pack08 = P.load_views3_pilot('0.8', SEED)
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-pilot' / 'states' / 'views3-f0.8.pt'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    z_tensor = P2.Routed(26, SEED + 1000, False).z
    E, val, val_to_id = extract_views3_codes_and_bits(SEED, ck['views'], z_tensor)
    pred_v3 = pack08['pred_fwd'].numpy().astype(bool)
    Rn = pack08['Rn']

    results = {}
    for op_name in ('T1_xor', 'T2_mod_add', 'T3_dihedral'):
        res = eval_algebraic_regime(op_name, E, val, val_to_id, pred_v3, Rn, SEED)
        results[op_name] = res
        od = res['on_demand_pair_net']
        sy = res['sym_sum_pair']
        sp = res['sparse_observed_events']
        print(f'\n--- {op_name} ---', flush=True)
        print(f'  binary_proj  : unseen_f1={res["binary_proj_baseline"]["unseen_fwd_f1"]:.4f}', flush=True)
        print(f'  sparse_obs   : obs={sp["obs_fwd_acc"]:.3f} unseen={sp["unseen_fwd_acc"]:.4f} chain2={sp["chain2_unseen_acc"]:.3f} csp={sp["ternary_csp_valid_rate"]:.3f}', flush=True)
        print(f'  sym_sum_pair : pi1={sy["pi1_unseen_acc"]:.3f} pi2={sy["pi2_unseen_acc"]:.3f} unseen={sy["unseen_fwd_acc"]:.4f} chain2={sy["chain2_unseen_acc"]:.4f} csp={sy["ternary_csp_valid_rate"]:.3f} ({sy["train_wall_seconds"]:.1f}s)', flush=True)
        print(f'  on_demand_net: pi1={od["pi1_unseen_acc"]:.4f} pi2={od["pi2_unseen_acc"]:.4f} unseen={od["unseen_fwd_acc"]:.4f} '
              f'chain2={od["chain2_unseen_acc"]:.4f} inv={od["unseen_inv_acc"]:.4f} '
              f'csp={od["ternary_csp_valid_rate"]:.4f} ({od["ternary_csp_mean_ondemand_pairs"]:.1f} pairs, {od["pair_node_reduction_vs_N2"]:.0f}x < N^2, '
              f'{od["storage_reduction_vs_full_table_bytes"]:.0f}x < full MB, {od["train_wall_seconds"]:.1f}s)', flush=True)

    ctrls = eval_controls(E, pred_v3, Rn, SEED)
    results.update(ctrls)
    print(f'\n--- Controls ---', flush=True)
    print(f'  T4_decomposable binary_proj F1 = {ctrls["T4_decomposable"]["binary_proj_baseline"]["f1"]:.4f} (0 pair nodes)', flush=True)
    t5 = ctrls['T5_episodic_random']
    print(f'  T5_episodic_random: sparse_obs={t5["sparse_observed_events"]["obs_fwd_acc"]:.3f} vs '
          f'on_demand obs={t5["on_demand_pair_net"]["obs_fwd_acc"]:.3f} unseen={t5["on_demand_pair_net"]["unseen_fwd_acc"]:.4f} '
          f'(pi1={t5["on_demand_pair_net"]["pi1_unseen_acc"]:.3f})', flush=True)

    scaling = storage_scaling_table(results['T1_xor']['on_demand_pair_net']['param_bytes'])

    def strip_timing(obj):
        if isinstance(obj, dict):
            return {k: strip_timing(v) for k, v in obj.items() if not k.endswith('_seconds')}
        return obj

    sci = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE, 'M_OBS': M_OBS, 'N_STEPS': N_STEPS,
        'inputs': {'views3_f0.8': {'file': pack08['ck_file'], 'sha256': pack08['ck_sha'], 'bytes': pack08['ck_bytes']}},
        'regimes': strip_timing(results),
        'storage_scaling': scaling,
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
            'device': 'cpu', 'dtype_params': 'float32',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'load_f0.8_wall': pack08['load_wall_seconds'],
            'train_wall_by_regime': {
                k: {a: v[a]['train_wall_seconds'] for a in v if isinstance(v[a], dict) and 'train_wall_seconds' in v[a]}
                for k, v in results.items()
            },
            'peak_rss_kib': int(ru.ru_maxrss), 'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None, 'peak_cuda_reason': 'CPU-only compact pair-encoder study',
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'\nWrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s '
          f'peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
