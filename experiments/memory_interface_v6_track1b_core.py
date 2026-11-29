"""Reusable Track 1b core: OpBank, self-supervised HER+DAVI d_hat, bounded-space search suite,
Minton utility macros, auto-discovered backtracking quotient hierarchy, and Track 1c+1b intensional goals.

Shared by both pilot (seed 520) and frozen confirmation (W1 561-565, W2a/W2b 556-560).
All search costs, heuristic evaluations, and peak state-entry counts are tracked explicitly.
"""
import heapq
import math
import time
from collections import OrderedDict, Counter, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import memory_interface_v6_checkpoint_diagnostics as CD
from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_track1b_world as W1
from experiments import memory_interface_v6_track2b_pilot as T2B

N = 1024


# ---------------------------------------------------------------- Unified OpBank (B2-inter & BilinearPairNet)

class OpBank:
    """Unified directed-operator bank over either:
      - views3 + exact B2-inter (W1 RoomsGrid-1024, W2b v6-Perm-Expander), or
      - Track 2b BilinearPairNet (W2a ModAdd-Rewrite-1024, with or without inverse-consistency).

    Every operator application reports:
      - neighbors: list of (next_entity: int, margin: float)
      - cost: int (B2-inter candidate pair checks for views3; pair_net forward passes for W2a)
      - readout_dots: int (0 for views3; candidate readout inner products for W2a)
    """

    def __init__(self, name, cost_unit, op_names, nbrs, op_costs, op_readouts,
                 gt_adj, E_code, inv_op=None):
        self.name = name
        self.cost_unit = cost_unit
        self.op_names = list(op_names)
        self.n_ops = len(op_names)
        self.nbrs = nbrs              # list[n_ops][N] of list[(v, margin)]
        self.op_costs = op_costs      # ndarray (n_ops, N) int32
        self.op_readouts = op_readouts  # ndarray (n_ops, N) int32
        self.gt_adj = gt_adj          # ndarray (n_ops, N, N) bool (ground-truth per-op edges for validation ONLY)
        self.E_code = E_code          # float32 tensor (N, D_code), frozen views3 codes
        self.inv_op = inv_op          # list[int] or None: inverse operator index for each op

        # Precompute flattened unique-neighbor adjacency per node for fast Bellman backups & rollouts
        self.node_nbrs = []
        self.node_nbrs_edges = []
        self.node_expand_cost = op_costs.sum(axis=0).astype(np.int64)
        self.node_expand_readouts = op_readouts.sum(axis=0).astype(np.int64)
        for u in range(N):
            seen = {}
            edges = []
            for op in range(self.n_ops):
                for v, m in self.nbrs[op][u]:
                    edges.append((op, v, m))
                    if v not in seen or m > seen[v]:
                        seen[v] = m
            self.node_nbrs.append(list(seen.items()))  # [(v, best_margin), ...]
            self.node_nbrs_edges.append(edges)          # [(op, v, margin), ...]

    def subset(self, op_indices, name=None):
        idx = list(op_indices)
        idx_map = {old: new for new, old in enumerate(idx)}
        inv = None
        if self.inv_op is not None and all(self.inv_op[o] in idx_map for o in idx):
            inv = [idx_map[self.inv_op[o]] for o in idx]
        return OpBank(
            name=name or f'{self.name}_sub{len(idx)}',
            cost_unit=self.cost_unit,
            op_names=[self.op_names[o] for o in idx],
            nbrs=[self.nbrs[o] for o in idx],
            op_costs=self.op_costs[idx],
            op_readouts=self.op_readouts[idx],
            gt_adj=self.gt_adj[idx],
            E_code=self.E_code,
            inv_op=inv,
        )

    def verify_path(self, start, goal_set, path):
        """Strictly validates a candidate path [(op, next_node), ...] against ground-truth gt_adj."""
        if not path and start in goal_set:
            return True
        u = start
        for op, v in path:
            if op < 0 or op >= self.n_ops or not self.gt_adj[op, u, v]:
                return False
            u = v
        return u in goal_set

    def apsp_gt(self):
        """Exact all-pairs shortest-path distances under ground-truth gt_adj (for evaluation ONLY)."""
        adj = self.gt_adj.any(axis=0)
        nbrs = [np.flatnonzero(adj[u]) for u in range(N)]
        Dmat = np.full((N, N), -1, dtype=np.int16)
        for s in range(N):
            Dmat[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                du = int(Dmat[s, u])
                for v in nbrs[u]:
                    if Dmat[s, v] < 0:
                        Dmat[s, v] = du + 1
                        q.append(int(v))
        return Dmat


def build_views3_opbank(name, cv_fwd, w_cpu, R_gt_bool, op_specs, E_code):
    """Builds an OpBank from views3 CompiledViews (exact B2-inter, 0 misses asserted).
    op_specs: list of (op_name, rel_idx, is_converse, inv_op_idx)."""
    # Compute exact forward views3 matrices on CPU
    orig_dev = DC.MI.DEV
    DC.MI.DEV = torch.device('cpu')
    try:
        v3m_fwd = DC.views3_matrices(cv_fwd, w_cpu)
        # Build converse CompiledViews (M^T) for any converse ops
        need_rev = any(rev for _, _, rev, _ in op_specs)
        if need_rev:
            cv_rev = [cv.transposed() for cv in cv_fwd]
            v3m_rev = DC.views3_matrices(cv_rev, w_cpu)
        else:
            v3m_rev = None
    finally:
        DC.MI.DEV = orig_dev

    pred_fwd = v3m_fwd['l_lpm'] > 0
    assert int((pred_fwd & ~v3m_fwd['b2_lpm']).sum().item()) == 0, 'Forward B2-inter miss!'
    if v3m_rev is not None:
        pred_rev = v3m_rev['l_lpm'] > 0
        assert int((pred_rev & ~v3m_rev['b2_lpm']).sum().item()) == 0, 'Converse B2-inter miss!'

    n_ops = len(op_specs)
    op_names = []
    nbrs = []
    op_costs = np.zeros((n_ops, N), dtype=np.int32)
    op_readouts = np.zeros((n_ops, N), dtype=np.int32)
    gt_adj = np.zeros((n_ops, N, N), dtype=bool)
    inv_op = []

    Rn = R_gt_bool.numpy() if isinstance(R_gt_bool, torch.Tensor) else np.asarray(R_gt_bool, dtype=bool)
    for oi, (oname, r, is_rev, inv_i) in enumerate(op_specs):
        op_names.append(oname)
        inv_op.append(inv_i)
        m_src = v3m_rev if is_rev else v3m_fwd
        lg = m_src['l_lpm'][r].numpy()
        b2 = m_src['b2_lpm'][r].numpy()
        pr = lg > 0.0
        op_costs[oi] = b2.sum(axis=1).astype(np.int32)
        gt_adj[oi] = Rn[r].T if is_rev else Rn[r]
        op_list = []
        for u in range(N):
            vs = np.flatnonzero(pr[u])
            op_list.append([(int(v), float(lg[u, v])) for v in vs])
        nbrs.append(op_list)

    bank = OpBank(
        name=name, cost_unit='b2_inter_pair_checks', op_names=op_names,
        nbrs=nbrs, op_costs=op_costs, op_readouts=op_readouts,
        gt_adj=gt_adj, E_code=E_code, inv_op=inv_op,
    )
    return bank, v3m_fwd


def extract_v3_codes(cv_fwd):
    """Extracts frozen normalized 128-d [E_lin0, E_nl0] entity code bank from views3 CompiledViews."""
    e0 = F.normalize(cv_fwd[0].E.detach().cpu().float(), dim=-1)
    e1 = F.normalize(cv_fwd[1].E.detach().cpu().float(), dim=-1)
    return torch.cat([e0, e1], dim=-1).contiguous()


def build_w2a_opbank(kind, seed, E_code, val_to_ent, ent_to_val, inv_check=True, min_margin=0.0, steps=1200):
    """Trains Track 2b BilinearPairNet on T2_mod_add (Z_1024) or T3_dihedral (D_512) and constructs
    the high-diameter Cayley OpBank (base + held-out shortcut generators).
    Returns (bank_all, base_indices, heldout_indices, train_info)."""
    t0, c0 = time.perf_counter(), time.process_time()
    if kind == 'Z1024':
        # Cay(Z_1024, {+-1, +-3, +-9, +-19}) diam=29; heldout +-37 -> aug diam=17
        gens_base = [1, 1023, 3, 1021, 9, 1015, 19, 1005]
        gens_held = [37, 987]
        gens_all = gens_base + gens_held
        op_names = ['+1', '-1', '+3', '-3', '+9', '-9', '+19', '-19', '+37', '-37']
        inv_op = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]

        def gt_fn(vx, vg):
            return (vx + vg) % N

        gt_table_val = np.empty((N, N), dtype=np.int64)
        xs = np.arange(N)[:, None]
        ys = np.arange(N)[None, :]
        gt_table_val = (xs + ys) % N
    elif kind == 'D512':
        # D_512: val = 512*f + r; (r1, f1) * (r2, f2) = ((r1 + (-1)^f1 * r2) mod 512, f1 ^ f2)
        # Base: r^{+-1}, r^{+-4}, r^{+-11}, s=(0,1), r*s=(1,1) -> diam=25; heldout r^{+-25} -> aug diam=13
        gens_base = [1, 511, 4, 508, 11, 501, 512, 513]
        gens_held = [25, 487]
        gens_all = gens_base + gens_held
        op_names = ['r+1', 'r-1', 'r+4', 'r-4', 'r+11', 'r-11', 's', 'rs', 'r+25', 'r-25']
        inv_op = [1, 0, 3, 2, 5, 4, 6, 7, 9, 8]  # s and r*s are involutions!

        def gt_fn(vx, vg):
            f1, r1 = vx >> 9, vx & 511
            f2, r2 = vg >> 9, vg & 511
            rn = (r1 + r2) & 511 if f1 == 0 else (r1 - r2) & 511
            return ((f1 ^ f2) << 9) | rn

        vx = np.arange(N)[:, None]
        vy = np.arange(N)[None, :]
        f1, r1 = vx >> 9, vx & 511
        f2, r2 = vy >> 9, vy & 511
        rn = np.where(f1 == 0, (r1 + r2) & 511, (r1 - r2) & 511)
        gt_table_val = ((f1 ^ f2) << 9) | rn
    else:
        raise ValueError(kind)

    # Convert value-indexed gt_table to entity-indexed table
    gt_ent = val_to_ent[gt_table_val[ent_to_val[:, None], ent_to_val[None, :]]]

    # Train Track 2b BilinearPairNet using exact confirmed Track 2b recipe (M=8,192 = 0.78% of N^2)
    rng = np.random.default_rng(seed * 100 + (21 if kind == 'Z1024' else 31))
    M_obs = 8192
    flat_idx = rng.choice(N * N, size=M_obs, replace=False)
    tr_x = torch.from_numpy((flat_idx // N).astype(np.int64))
    tr_y = torch.from_numpy((flat_idx % N).astype(np.int64))
    tr_z = torch.from_numpy(gt_ent[flat_idx // N, flat_idx % N].astype(np.int64))

    net, net_info = T2B.train_pair_net(
        E_code, tr_x, tr_y, tr_z, seed=seed * 10 + (1 if kind == 'Z1024' else 2), sym=False, steps=steps
    )
    net.eval()
    # Evaluate predicted transitions for all generators
    n_ops = len(gens_all)
    pred_next = np.zeros((n_ops, N), dtype=np.int64)
    pred_margin = np.zeros((n_ops, N), dtype=np.float32)
    gt_adj = np.zeros((n_ops, N, N), dtype=bool)
    all_u = torch.arange(N)
    with torch.no_grad():
        for oi, gv in enumerate(gens_all):
            ge = int(val_to_ent[gv])
            ey = E_code[ge].unsqueeze(0).expand(N, -1)
            e_pair = net.encode(E_code[all_u], ey)
            logits = net.res_logits(e_pair, E_code)
            top2 = torch.topk(logits, 2, dim=-1)
            pred_next[oi] = top2.indices[:, 0].numpy()
            pred_margin[oi] = (top2.values[:, 0] - top2.values[:, 1]).numpy()
            for u in range(N):
                gt_v = int(val_to_ent[gt_fn(int(ent_to_val[u]), gv)])
                gt_adj[oi, u, gt_v] = True

    # Build neighbor lists with optional bidirectional group-inverse consistency check
    nbrs = []
    op_costs = np.zeros((n_ops, N), dtype=np.int32)
    op_readouts = np.zeros((n_ops, N), dtype=np.int32)
    raw_acc = []
    checked_tp = checked_fp = checked_fn = 0
    for oi in range(n_ops):
        ioi = inv_op[oi]
        op_list = []
        for u in range(N):
            v = int(pred_next[oi, u])
            m = float(pred_margin[oi, u])
            raw_acc.append(1.0 if gt_adj[oi, u, v] else 0.0)
            if inv_check:
                op_costs[oi, u] = 2           # 1 forward + 1 inverse pair_net pass
                op_readouts[oi, u] = 2 * N    # 2 * 1024 readout inner products
                m_eff = min(m, float(pred_margin[ioi, v]))
                if int(pred_next[ioi, v]) == u and m_eff >= min_margin:
                    op_list.append([(v, m_eff)])
                    if gt_adj[oi, u, v]:
                        checked_tp += 1
                    else:
                        checked_fp += 1
                else:
                    op_list.append([])
                    checked_fn += 1
            else:
                op_costs[oi, u] = 1
                op_readouts[oi, u] = N
                op_list.append([(v, m)])
                if gt_adj[oi, u, v]:
                    checked_tp += 1
                else:
                    checked_fp += 1
        nbrs.append(op_list)

    train_info = {
        'kind': kind, 'inv_check': inv_check, 'steps': steps, 'M_obs': M_obs,
        'pair_net_params': sum(p.numel() for p in net.parameters()),
        'pair_net_bytes_f32': sum(p.numel() for p in net.parameters()) * 4,
        'raw_gen_step_acc': float(np.mean(raw_acc)),
        'accepted_tp': checked_tp, 'accepted_fp': checked_fp, 'rejected_fn': checked_fn,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }
    bank = OpBank(
        name=f'W2a_{kind}_{"invchk" if inv_check else "raw"}',
        cost_unit='pair_net_forward_passes', op_names=op_names,
        nbrs=nbrs, op_costs=op_costs, op_readouts=op_readouts,
        gt_adj=gt_adj, E_code=E_code, inv_op=inv_op,
    )
    return bank, list(range(len(gens_base))), list(range(len(gens_base), n_ops)), train_info, net


# ---------------------------------------------------------------- Self-Supervised Operator-General Heuristic d_hat

class DistanceMLP(nn.Module):
    """Operator-general state-only heuristic d_hat(E_u, E_b) -> R_{>=0}.
    Reads ONLY frozen entity codes (zero action-ID inputs).
    Uses ordered bilinear interaction U(E_u) * V(E_b) (same compositional capacity as Track 2b
    BilinearPairNet) so modular carries, non-abelian D_512, and maze topology are all expressible."""

    def __init__(self, d_in=128, d_bilin=128, h1=256, h2=128):
        super().__init__()
        self.d_in, self.d_bilin, self.h1, self.h2 = d_in, d_bilin, h1, h2
        self.U = nn.Linear(d_in, d_bilin)
        self.V = nn.Linear(d_in, d_bilin)
        self.head = nn.Sequential(
            nn.Linear(2 * d_in + d_bilin, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Linear(h2, 1),
        )
        # Initialize output bias negative so initial softplus(output) ~ 0.05 (clean DAVI bootstrap from 0!)
        nn.init.constant_(self.head[-1].bias, -3.0)

    def precompute_uv(self, E):
        return E, self.U(E), self.V(E)

    def forward_from_uv(self, eu, eb, uu, vb):
        x = torch.cat([eu, eb, uu * vb], dim=-1)
        return F.softplus(self.head(x).squeeze(-1))

    def forward(self, eu, eb):
        return self.forward_from_uv(eu, eb, self.U(eu), self.V(eb))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def flops_per_pair(self):
        return 2 * ((2 * self.d_in + self.d_bilin) * self.h1 + self.h1 * self.h2 + self.h2 * 1)


def quantile_huber_loss(pred, target, alpha=0.5, delta=1.0):
    """Asymmetric Huber / quantile loss. alpha < 0.5 penalizes overestimation (pred > target)
    more heavily than underestimation to encourage near-admissible search heuristics."""
    diff = pred - target  # >0 means overestimation
    abs_d = diff.abs()
    hub = torch.where(abs_d <= delta, 0.5 * diff * diff / delta, abs_d - 0.5 * delta)
    w = torch.where(diff > 0, 1.0 - alpha, alpha)
    return (2.0 * w * hub).mean()


def generate_hindsight_rollouts(bank, seed, n_walks=1600, walk_len=24, tau_margin=-1e9):
    """Generates self-supervised non-backtracking hindsight walks using ONLY OpBank edges.
    Returns (pairs_u, pairs_v, targets_d, rollout_stats). Raw buffer is discarded after training."""
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 1000 + 73)
    # Build filtered neighbor lists (margin >= tau_margin)
    filt_nbrs = []
    for u in range(N):
        fn = [v for v, m in bank.node_nbrs[u] if m >= tau_margin]
        filt_nbrs.append(fn)

    # Collect loop-erased hindsight pairs + exact op-cost accounting
    pair_best = {}  # temporary training buffer — explicitly discarded after train_d_hat!
    total_walk_checks = 0
    total_walk_steps = 0
    valid_walks = 0
    for wi in range(n_walks):
        u = int(rng.integers(0, N))
        path = [u]
        prev = -1
        for _ in range(walk_len):
            total_walk_checks += int(bank.node_expand_cost[u])
            nbrs = filt_nbrs[u]
            if not nbrs:
                break
            if len(nbrs) > 1 and prev in nbrs:
                cand = [v for v in nbrs if v != prev]
            else:
                cand = nbrs
            nxt = cand[int(rng.integers(0, len(cand)))]
            prev = u
            u = nxt
            path.append(u)
            total_walk_steps += 1
        if len(path) >= 2:
            valid_walks += 1
        # Loop-erase subpaths from multiple anchor starts inside the walk
        L = len(path)
        for s_idx in range(0, L - 1, 3):
            erased = []
            pos = {}
            for k in range(s_idx, L):
                node = path[k]
                if node in pos:
                    cut = pos[node]
                    for rem in erased[cut + 1:]:
                        del pos[rem]
                    erased = erased[:cut + 1]
                else:
                    pos[node] = len(erased)
                    erased.append(node)
                d_est = len(erased) - 1
                if d_est > 0:
                    key = (erased[0], node)
                    old = pair_best.get(key)
                    if old is None or d_est < old:
                        pair_best[key] = d_est

    # Add self-pairs (u, u, 0) and 1-step filtered neighbors (u, v, 1)
    for u in range(N):
        pair_best[(u, u)] = 0
        for v in filt_nbrs[u]:
            pair_best[(u, v)] = 1

    n_pairs = len(pair_best)
    u_arr = np.empty(n_pairs, dtype=np.int64)
    v_arr = np.empty(n_pairs, dtype=np.int64)
    d_arr = np.empty(n_pairs, dtype=np.float32)
    for idx, ((pu, pv), pd) in enumerate(pair_best.items()):
        u_arr[idx] = pu
        v_arr[idx] = pv
        d_arr[idx] = float(pd)

    # Also keep raw walk sequences ONLY if caller wants macro mining (still self-supervised)
    peak_buf_bytes = n_pairs * (8 + 8 + 4) + n_pairs * 64  # arrays + Python dict overhead
    del pair_best  # discard dict immediately
    stats = {
        'n_walks': n_walks, 'walk_len': walk_len, 'tau_margin': tau_margin,
        'valid_walks': valid_walks, 'total_walk_steps': total_walk_steps,
        'rollout_checks': total_walk_checks, 'n_unique_her_pairs': n_pairs,
        'temp_buffer_peak_bytes': peak_buf_bytes,
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }
    return u_arr, v_arr, d_arr, filt_nbrs, stats


def train_d_hat_her_and_davi(bank, seed, n_walks=1800, walk_len=36, tau_margin=-1e9,
                             her_steps=700, davi_rounds=28, davi_steps_per_round=100,
                             alpha=0.50, d_max=32.0, lr=3e-3, bs=512):
    """Trains BOTH:
      1. d_hat_her: pure loop-erased HER regression on non-backtracking rollouts (ablation baseline);
      2. d_hat_davi: DeepCubeA-style 1-step Bellman Value Iteration bootstrapped from 0 using ONLY
         OpBank 1-step neighbors (capped at d_max, exact 0 on u==v, exact 1 on v in N(u), symmetric
         Huber loss during Bellman rounds to prevent compounding quantile-bias collapse; optional
         single non-recursive quantile fine-tune if alpha < 0.50).
    Explicitly discards raw (u, v) rollout arrays before returning."""
    u_arr, v_arr, d_arr, filt_nbrs, roll_stats = generate_hindsight_rollouts(
        bank, seed, n_walks=n_walks, walk_len=walk_len, tau_margin=tau_margin
    )
    E = bank.E_code
    n_pairs = len(u_arr)

    # Build padded neighbor index tensor (N, max_deg) for fast vectorized 1-step Bellman backup
    max_deg = max(1, max(len(x) for x in filt_nbrs))
    nbr_mat = torch.zeros((N, max_deg), dtype=torch.long)
    nbr_mask = torch.zeros((N, max_deg), dtype=torch.bool)
    for u in range(N):
        fn = filt_nbrs[u]
        if fn:
            nbr_mat[u, :len(fn)] = torch.tensor(fn, dtype=torch.long)
            nbr_mask[u, :len(fn)] = True

    u_t = torch.from_numpy(u_arr)
    v_t = torch.from_numpy(v_arr)
    d_t = torch.from_numpy(d_arr).clamp(max=d_max)

    # ---- Stage 1: HER model (loop-erased rollouts only) ----
    t_her0, c_her0 = time.perf_counter(), time.process_time()
    torch.manual_seed(seed * 100 + 17)
    model_her = DistanceMLP(d_in=E.shape[1])
    opt = torch.optim.AdamW(model_her.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(her_steps):
        if step >= int(0.75 * her_steps):
            frac = (step - int(0.75 * her_steps)) / max(1, her_steps - int(0.75 * her_steps))
            for pg in opt.param_groups:
                pg['lr'] = lr * (1.0 - 0.9 * frac)
        idx = torch.randint(0, n_pairs, (bs,))
        bu, bv, bd = u_t[idx], v_t[idx], d_t[idx]
        opt.zero_grad()
        pred = model_her(E[bu], E[bv])
        loss = quantile_huber_loss(pred, bd, alpha=0.50)
        loss.backward()
        opt.step()
    model_her.eval()
    her_wall = time.perf_counter() - t_her0
    her_cpu = time.process_time() - c_her0

    # ---- Stage 2: DeepCubeA 1-step Bellman DAVI (bootstrapped cleanly from 0!) ----
    t_dv0, c_dv0 = time.perf_counter(), time.process_time()
    torch.manual_seed(seed * 100 + 29)
    model_davi = DistanceMLP(d_in=E.shape[1])
    target_net = DistanceMLP(d_in=E.shape[1])
    target_net.load_state_dict(model_davi.state_dict())
    target_net.eval()

    opt_d = torch.optim.AdamW(model_davi.parameters(), lr=lr, weight_decay=1e-4)
    # Build exact 1-step adjacency & 1-step edge lists from filtered OpBank (self-supervised, zero GT)
    adj1 = torch.zeros((N, N), dtype=torch.bool)
    e1_u, e1_v = [], []
    for u in range(N):
        for v in filt_nbrs[u]:
            adj1[u, v] = True
            e1_u.append(u); e1_v.append(v)
    e1_u = torch.tensor(e1_u, dtype=torch.long) if e1_u else torch.zeros(1, dtype=torch.long)
    e1_v = torch.tensor(e1_v, dtype=torch.long) if e1_v else torch.zeros(1, dtype=torch.long)
    n_e1 = len(e1_u)

    davi_bellman_checks = 0
    for rnd in range(davi_rounds):
        with torch.no_grad():
            E_t, U_t, V_t = target_net.precompute_uv(E)
        # Hold lr flat through 75% of rounds, then cool to 0.15*lr
        if rnd >= int(0.75 * davi_rounds):
            frac = (rnd - int(0.75 * davi_rounds)) / max(1, davi_rounds - int(0.75 * davi_rounds))
            lr_r = lr * (1.0 - 0.85 * frac)
        else:
            lr_r = lr
        for pg in opt_d.param_groups:
            pg['lr'] = lr_r

        for step in range(davi_steps_per_round):
            # Mix: 60% uniform random pairs (covers ALL distances up to diameter!),
            # 25% HER rollout pairs (local neighborhood density), 10% 1-step edges, 5% self-pairs
            n_rnd_b = (bs * 60) // 100
            n_her_b = (bs * 25) // 100
            n_e1_b = (bs * 10) // 100
            n_self_b = bs - n_rnd_b - n_her_b - n_e1_b

            bu1 = torch.randint(0, N, (n_rnd_b,))
            bv1 = torch.randint(0, N, (n_rnd_b,))
            i_her = torch.randint(0, n_pairs, (n_her_b,))
            bu2, bv2 = u_t[i_her], v_t[i_her]
            i_e1 = torch.randint(0, n_e1, (n_e1_b,))
            bu3, bv3 = e1_u[i_e1], e1_v[i_e1]
            bu4 = torch.randint(0, N, (n_self_b,))
            bv4 = bu4.clone()

            bu = torch.cat([bu1, bu2, bu3, bu4])
            bv = torch.cat([bv1, bv2, bv3, bv4])

            with torch.no_grad():
                nb = nbr_mat[bu]              # (bs, max_deg)
                mk = nbr_mask[bu]             # (bs, max_deg)
                eu_nb = E_t[nb]               # (bs, max_deg, d_in)
                uu_nb = U_t[nb]               # (bs, max_deg, d_bilin)
                eb_ex = E_t[bv].unsqueeze(1).expand_as(eu_nb)
                vb_ex = V_t[bv].unsqueeze(1).expand_as(uu_nb)
                d_nb = target_net.forward_from_uv(
                    eu_nb.reshape(-1, E.shape[1]), eb_ex.reshape(-1, E.shape[1]),
                    uu_nb.reshape(-1, U_t.shape[1]), vb_ex.reshape(-1, V_t.shape[1]),
                ).reshape(bs, max_deg)
                d_nb = d_nb.masked_fill(~mk, d_max)
                y = (1.0 + d_nb.min(dim=1).values).clamp(max=d_max)
                y = torch.where(adj1[bu, bv], torch.ones_like(y), y)
                y = torch.where(bu == bv, torch.zeros_like(y), y)
                # Cap HER slice with loop-erased rollout upper bound (strictly valid upper bound)
                s_h0, s_h1 = n_rnd_b, n_rnd_b + n_her_b
                y[s_h0:s_h1] = torch.minimum(y[s_h0:s_h1], d_t[i_her])
            davi_bellman_checks += int(bank.node_expand_cost[bu.numpy()].sum())

            opt_d.zero_grad()
            pred = model_davi(E[bu], E[bv])
            # Symmetric Huber during recursive Bellman updates (zero compounding downward drift!)
            loss = quantile_huber_loss(pred, y, alpha=0.50)
            loss.backward()
            opt_d.step()
        target_net.load_state_dict(model_davi.state_dict())
        target_net.eval()

    # Optional single non-recursive conservative calibration pass if alpha < 0.50 (no Bellman compounding!)
    if alpha < 0.50:
        with torch.no_grad():
            E_t, U_t, V_t = target_net.precompute_uv(E)
        for pg in opt_d.param_groups:
            pg['lr'] = lr * 0.15
        for _ in range(davi_steps_per_round):
            bu = torch.randint(0, N, (bs,))
            bv = torch.randint(0, N, (bs,))
            with torch.no_grad():
                y = target_net.forward_from_uv(E_t[bu], E_t[bv], U_t[bu], V_t[bv])
                y = torch.where(adj1[bu, bv], torch.ones_like(y), y)
                y = torch.where(bu == bv, torch.zeros_like(y), y)
            opt_d.zero_grad()
            pred = model_davi(E[bu], E[bv])
            loss = quantile_huber_loss(pred, y, alpha=alpha)
            loss.backward()
            opt_d.step()

    model_davi.eval()
    davi_wall = time.perf_counter() - t_dv0
    davi_cpu = time.process_time() - c_dv0

    # Explicitly discard raw rollout arrays (never retained as an O(N^2) table!)
    del u_arr, v_arr, d_arr, u_t, v_t, d_t

    p_cnt = model_davi.param_count()
    info = {
        'rollout': roll_stats,
        'her_steps': her_steps, 'davi_rounds': davi_rounds,
        'davi_steps_per_round': davi_steps_per_round,
        'alpha': alpha, 'd_max': d_max,
        'param_count': p_cnt,
        'persistent_bytes_f32': p_cnt * 4,
        'temp_adamw_bytes_f32': p_cnt * 8,
        'flops_per_pair': model_davi.flops_per_pair(),
        'her_wall_seconds': her_wall, 'her_cpu_seconds': her_cpu,
        'davi_wall_seconds': davi_wall, 'davi_cpu_seconds': davi_cpu,
        'davi_bellman_checks': davi_bellman_checks,
        'raw_rollout_table_discarded': True,
    }
    return model_her, model_davi, info


# ---------------------------------------------------------------- Fast Heuristic Evaluators

class LearnedHeuristic:
    """Wraps a DistanceMLP for fast single-target or multi-target evaluation during search,
    with exact h_evals counting and precomputed U(E), V(E) projections."""

    def __init__(self, model, E_code):
        self.model = model
        self.model.eval()
        with torch.no_grad():
            self.E, self.U, self.V = model.precompute_uv(E_code)
            self.E = self.E.contiguous()
            self.U = self.U.contiguous()
            self.V = self.V.contiguous()

    def precompute_to_goal(self, goal):
        eb = self.E[goal]
        vb = self.V[goal]
        head = self.model.head

        def eval_batch(us):
            if not us:
                return []
            with torch.no_grad():
                eu = self.E[us]
                uu = self.U[us]
                eb_e = eb.unsqueeze(0).expand(len(us), -1)
                vb_e = vb.unsqueeze(0).expand(len(us), -1)
                x = torch.cat([eu, eb_e, uu * vb_e], dim=-1)
                return F.softplus(head(x).squeeze(-1)).tolist()

        return eval_batch

    def precompute_to_goal_set(self, goals):
        g_list = list(goals)
        E_g = self.E[g_list]
        V_g = self.V[g_list]
        head = self.model.head
        ng = len(g_list)

        def eval_batch(us):
            if not us:
                return [], 0
            with torch.no_grad():
                nu = len(us)
                eu = self.E[us].unsqueeze(1).expand(nu, ng, -1)
                uu = self.U[us].unsqueeze(1).expand(nu, ng, -1)
                eb = E_g.unsqueeze(0).expand(nu, ng, -1)
                vb = V_g.unsqueeze(0).expand(nu, ng, -1)
                x = torch.cat([eu, eb, uu * vb], dim=-1).reshape(nu * ng, -1)
                vals = F.softplus(head(x).squeeze(-1)).reshape(nu, ng).min(dim=1).values
                return vals.tolist(), nu * ng

        return eval_batch

    def full_matrix_eval(self, E_code):
        """Used ONLY for offline MAE/calibration diagnostics against GT APSP (never during search)."""
        D_pred = np.zeros((N, N), dtype=np.float32)
        with torch.no_grad():
            E, U, V = self.E, self.U, self.V
            for g in range(N):
                eb = E[g].unsqueeze(0).expand(N, -1)
                vb = V[g].unsqueeze(0).expand(N, -1)
                x = torch.cat([E, eb, U * vb], dim=-1)
                D_pred[:, g] = F.softplus(self.model.head(x).squeeze(-1)).numpy()
        return D_pred


class L2CodeHeuristic:
    """Zero-training scaled Euclidean code-distance heuristic h_l2(u, b) = scale * ||E_u - E_b||_2.
    Scale calibrated strictly on self-supervised rollout pairs (zero GT labels)."""

    def __init__(self, E_code, scale=1.0):
        self.E = E_code.detach().cpu().numpy().astype(np.float32)
        self.scale = float(scale)

    @classmethod
    def fit_scale_from_rollouts(cls, bank, seed, tau_margin=-1e9):
        u_arr, v_arr, d_arr, _, _ = generate_hindsight_rollouts(
            bank, seed + 999, n_walks=400, walk_len=16, tau_margin=tau_margin
        )
        E = bank.E_code.detach().cpu().numpy().astype(np.float32)
        mask = d_arr > 0
        dists = np.linalg.norm(E[u_arr[mask]] - E[v_arr[mask]], axis=-1)
        scale = float(np.median(d_arr[mask] / np.maximum(dists, 1e-4)))
        return cls(bank.E_code, scale=scale)

    def precompute_to_goal(self, goal):
        eg = self.E[goal]
        scale = self.scale
        E = self.E

        def eval_batch(us):
            if not us:
                return []
            diff = E[us] - eg
            return (scale * np.linalg.norm(diff, axis=-1)).tolist()

        return eval_batch


def eval_heuristic_quality(h_obj, D_gt, E_code, max_L=20):
    """Computes MAE, bias, and underestimation/overestimation rates vs. GT shortest-path distance."""
    if isinstance(h_obj, LearnedHeuristic):
        D_p = h_obj.full_matrix_eval(E_code)
    else:
        E = h_obj.E
        # Pairwise L2 via dot products
        sq = (E * E).sum(axis=1)
        dist2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (E @ E.T))
        D_p = h_obj.scale * np.sqrt(dist2)
    mask = (D_gt >= 1) & (D_gt <= max_L)
    err = D_p[mask] - D_gt[mask]
    m_long = (D_gt >= 12) & (D_gt <= max_L)
    err_long = D_p[m_long] - D_gt[m_long]
    return {
        'mae_all': float(np.abs(err).mean()),
        'bias_all': float(err.mean()),
        'overest_frac': float((err > 0.5).mean()),
        'mae_L12_20': float(np.abs(err_long).mean()) if m_long.any() else 0.0,
        'bias_L12_20': float(err_long.mean()) if m_long.any() else 0.0,
    }


# ---------------------------------------------------------------- Search & Backtracking Suite

def _step_cost(margin, beta, tau_cost=3.0):
    if beta <= 0.0:
        return 1.0
    # 1 + beta * softplus(tau_cost - margin): penalizes uncertain low-margin edges steeply
    # while keeping confident edges (margin >> tau_cost) at cost ~1.0!
    x = tau_cost - margin
    sp = x if x > 20.0 else math.log1p(math.exp(x))
    return 1.0 + beta * sp


def _make_res(solved, path, bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries):
    valid = bank.verify_path(start, goal_set, path) if solved else False
    return {
        'solved': bool(solved),
        'valid': bool(valid),
        'path_len': len(path) if solved else -1,
        'expansions': int(expansions),
        'checks': int(checks),
        'readouts': int(readouts),
        'h_evals': int(h_evals),
        'peak_entries': int(peak_entries),
        'path': path,
    }


def solve_bidir_pohl(bank, start, goal, budget=4000):
    """Uninformed bidirectional Pohl BFS (Track 1a baseline). Always expands smaller frontier."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)

    # Requires converse mapping for backward frontier (uses bank.inv_op if symmetric, else reverse index)
    if bank.inv_op is not None:
        rev_edges = bank.node_nbrs_edges
        use_inv = True
    else:
        rev_edges = [[] for _ in range(N)]
        for u in range(N):
            for op, v, m in bank.node_nbrs_edges[u]:
                rev_edges[v].append((op, u, m))
        use_inv = False

    f_vis = {start: None}  # node -> (parent, op)
    b_vis = {goal: None}   # node -> (child, fwd_op)
    f_q = deque([start])
    b_q = deque([goal])
    expansions = checks = readouts = 0
    peak = 2

    while f_q and b_q and expansions < budget:
        peak = max(peak, len(f_vis) + len(b_vis))
        if len(f_q) <= len(b_q):
            u = f_q.popleft()
            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])
            for op, v, _ in bank.node_nbrs_edges[u]:
                if v not in f_vis:
                    f_vis[v] = (u, op)
                    if v in b_vis:
                        return _reconstruct_bidir(bank, start, goal, v, f_vis, b_vis,
                                                  expansions, checks, readouts, 0, max(peak, len(f_vis) + len(b_vis)))
                    f_q.append(v)
        else:
            u = b_q.popleft()
            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])
            for op, v, _ in rev_edges[u]:
                fwd_op = bank.inv_op[op] if use_inv else op
                if v not in b_vis:
                    b_vis[v] = (u, fwd_op)
                    if v in f_vis:
                        return _reconstruct_bidir(bank, start, goal, v, f_vis, b_vis,
                                                  expansions, checks, readouts, 0, max(peak, len(f_vis) + len(b_vis)))
                    b_q.append(v)

    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, 0, peak)


def _reconstruct_bidir(bank, start, goal, meet, f_vis, b_vis, expansions, checks, readouts, h_evals, peak):
    p_fwd = []
    cur = meet
    while f_vis[cur] is not None:
        par, op = f_vis[cur]
        p_fwd.append((op, cur))
        cur = par
    p_fwd.reverse()
    cur = meet
    while b_vis[cur] is not None:
        nxt, op = b_vis[cur]
        p_fwd.append((op, nxt))
        cur = nxt
    return _make_res(True, p_fwd, bank, start, {goal}, expansions, checks, readouts, h_evals, peak)


def solve_hill_climb(bank, start, goal, h_fn, max_steps=40):
    """Irrevocable greedy hill-climbing (ZERO backtracking). Stops if no unvisited neighbor
    strictly improves h(v) < h(u) (or ties at local minimum)."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)
    u = start
    hu = h_fn([u])[0]
    h_evals = 1
    visited = {start}
    path = []
    expansions = checks = readouts = 0
    for _ in range(max_steps):
        expansions += 1
        checks += int(bank.node_expand_cost[u])
        readouts += int(bank.node_expand_readouts[u])
        cands = [(op, v) for op, v, _ in bank.node_nbrs_edges[u] if v not in visited]
        if not cands:
            break
        # Check immediate goal
        for op, v in cands:
            if v == goal:
                path.append((op, v))
                return _make_res(True, path, bank, start, goal_set, expansions, checks, readouts, h_evals, len(visited))
        vs = [v for _, v in cands]
        hs = h_fn(vs)
        h_evals += len(vs)
        best_i = int(np.argmin(hs))
        if hs[best_i] >= hu:
            # Trapped in local minimum — no backtracking!
            break
        op, v = cands[best_i]
        u = v
        hu = hs[best_i]
        visited.add(u)
        path.append((op, u))
    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, len(visited))


def solve_weighted_a_star(bank, start, goal, h_fn, w=1.5, beta=0.0, tau_cost=3.0, budget=4000):
    """Weighted A* (Pohl 1970): Open heap + Closed best-g dict (O(|Open u Closed|) memory)."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)
    h0 = h_fn([start])[0]
    h_evals = 1
    best_g = {start: 0.0}
    parent = {start: None}
    heap = [(w * h0, 0.0, 0, start)]
    tie = 0
    expansions = checks = readouts = 0
    peak = 1

    while heap and expansions < budget:
        f, g, _, u = heapq.heappop(heap)
        if g > best_g.get(u, 1e18) + 1e-9:
            continue
        if u == goal:
            path = []
            cur = u
            while parent[cur] is not None:
                par, op = parent[cur]
                path.append((op, cur))
                cur = par
            path.reverse()
            return _make_res(True, path, bank, start, goal_set, expansions, checks, readouts, h_evals, peak)
        expansions += 1
        checks += int(bank.node_expand_cost[u])
        readouts += int(bank.node_expand_readouts[u])
        edges = bank.node_nbrs_edges[u]
        to_eval = []
        for op, v, m in edges:
            ng = g + _step_cost(m, beta, tau_cost)
            if ng < best_g.get(v, 1e18) - 1e-9:
                best_g[v] = ng
                parent[v] = (u, op)
                to_eval.append((v, ng))
        if to_eval:
            hs = h_fn([v for v, _ in to_eval])
            h_evals += len(to_eval)
            for (v, ng), hv in zip(to_eval, hs):
                tie += 1
                heapq.heappush(heap, (ng + w * hv, ng, tie, v))
        peak = max(peak, len(best_g))

    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak)


def solve_beam_search(bank, start, goal, h_fn, width=16, max_depth=36, budget=4000):
    """Bounded-width beam search keeping top-W lowest (g + h) states per depth layer."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)
    beam = [(start, [])]
    visited = {start}
    expansions = checks = readouts = h_evals = 0
    peak = 1

    for depth in range(max_depth):
        if not beam or expansions >= budget:
            break
        nxt_cands = {}
        for u, path in beam:
            if expansions >= budget:
                break
            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])
            for op, v, _ in bank.node_nbrs_edges[u]:
                if v == goal:
                    return _make_res(True, path + [(op, v)], bank, start, goal_set,
                                     expansions, checks, readouts, h_evals, max(peak, len(beam) + len(visited)))
                if v not in visited and v not in nxt_cands:
                    nxt_cands[v] = path + [(op, v)]
        if not nxt_cands:
            break
        vs = list(nxt_cands.keys())
        hs = h_fn(vs)
        h_evals += len(vs)
        order = np.argsort(hs)[:width]
        beam = []
        for idx in order:
            v = vs[int(idx)]
            visited.add(v)
            beam.append((v, nxt_cands[v]))
        peak = max(peak, len(visited))

    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak)


def solve_bi_wa_star(bank, start, goal, h_fwd_fn, h_bwd_fn, w=1.5, budget=4000):
    """Bidirectional heuristic search (weighted MM / Bi-WA* baseline)."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)
    assert bank.inv_op is not None
    hf0 = h_fwd_fn([start])[0]
    hb0 = h_bwd_fn([goal])[0]
    h_evals = 2
    f_g = {start: 0.0}
    b_g = {goal: 0.0}
    f_par = {start: None}
    b_par = {goal: None}
    f_heap = [(max(w * hf0, 0.0), 0.0, 0, start)]
    b_heap = [(max(w * hb0, 0.0), 0.0, 0, goal)]
    tie = 0
    expansions = checks = readouts = 0
    peak = 2
    best_cost = 1e18
    best_meet = None

    while f_heap and b_heap and expansions < budget:
        min_pr = min(f_heap[0][0], b_heap[0][0])
        if best_meet is not None and best_cost <= min_pr + 1e-9:
            return _reconstruct_bidir(bank, start, goal, best_meet, f_par, b_par,
                                      expansions, checks, readouts, h_evals, peak)
        if f_heap[0][0] <= b_heap[0][0]:
            pr, g, _, u = heapq.heappop(f_heap)
            if g > f_g.get(u, 1e18) + 1e-9:
                continue
            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])
            to_eval = []
            for op, v, _ in bank.node_nbrs_edges[u]:
                ng = g + 1.0
                if ng < f_g.get(v, 1e18) - 1e-9:
                    f_g[v] = ng
                    f_par[v] = (u, op)
                    if v in b_g and ng + b_g[v] < best_cost:
                        best_cost = ng + b_g[v]
                        best_meet = v
                    to_eval.append((v, ng))
            if to_eval:
                hs = h_fwd_fn([v for v, _ in to_eval])
                h_evals += len(to_eval)
                for (v, ng), hv in zip(to_eval, hs):
                    tie += 1
                    heapq.heappush(f_heap, (max(ng + w * hv, 2.0 * ng), ng, tie, v))
        else:
            pr, g, _, u = heapq.heappop(b_heap)
            if g > b_g.get(u, 1e18) + 1e-9:
                continue
            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])
            to_eval = []
            for op, v, _ in bank.node_nbrs_edges[u]:
                fwd_op = bank.inv_op[op]
                ng = g + 1.0
                if ng < b_g.get(v, 1e18) - 1e-9:
                    b_g[v] = ng
                    b_par[v] = (u, fwd_op)
                    if v in f_g and ng + f_g[v] < best_cost:
                        best_cost = ng + f_g[v]
                        best_meet = v
                    to_eval.append((v, ng))
            if to_eval:
                hs = h_bwd_fn([v for v, _ in to_eval])
                h_evals += len(to_eval)
                for (v, ng), hv in zip(to_eval, hs):
                    tie += 1
                    heapq.heappush(b_heap, (max(ng + w * hv, 2.0 * ng), ng, tie, v))
        peak = max(peak, len(f_g) + len(b_g))

    if best_meet is not None:
        return _reconstruct_bidir(bank, start, goal, best_meet, f_par, b_par,
                                  expansions, checks, readouts, h_evals, peak)
    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak)


def solve_rbfs(bank, start, goal, h_fn, w=1.0, budget=4000, max_depth=40):
    """Korf (1993) Recursive Best-First Search (pure O(bL) linear stack space, C_TT = 0)."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)
    h0 = w * h_fn([start])[0]
    h_evals = 1
    expansions = checks = readouts = 0
    peak_entries = 1
    cur_entries = 1
    path_set = {start}
    sol_path = None

    def rbfs_rec(u, g, f_u, f_limit, depth):
        nonlocal expansions, checks, readouts, h_evals, peak_entries, cur_entries, sol_path
        if u == goal:
            sol_path = []
            return True, f_u
        if expansions >= budget or depth >= max_depth:
            return False, 1e18

        expansions += 1
        checks += int(bank.node_expand_cost[u])
        readouts += int(bank.node_expand_readouts[u])
        cands = [(op, v) for op, v, _ in bank.node_nbrs_edges[u] if v not in path_set]
        if not cands:
            return False, 1e18

        vs = [v for _, v in cands]
        hs = h_fn(vs)
        h_evals += len(vs)
        # Deduplicate same neighbor keeping first op (smallest cost)
        children = []
        seen_c = set()
        for (op, v), hv in zip(cands, hs):
            if v in seen_c:
                continue
            seen_c.add(v)
            fg = g + 1.0 + w * hv
            children.append([max(fg, f_u), g + 1.0, op, v])

        cur_entries += len(children)
        if cur_entries > peak_entries:
            peak_entries = cur_entries

        while True:
            children.sort(key=lambda x: x[0])
            best = children[0]
            if best[0] > f_limit + 1e-9 or expansions >= budget:
                cur_entries -= len(children)
                return False, best[0]
            alt = children[1][0] if len(children) > 1 else 1e18
            _, ng, op, v = best
            path_set.add(v)
            found, new_f = rbfs_rec(v, ng, best[0], min(f_limit, alt), depth + 1)
            path_set.remove(v)
            if found:
                sol_path.append((op, v))
                cur_entries -= len(children)
                return True, new_f
            best[0] = new_f

    found, _ = rbfs_rec(start, 0.0, h0, 1e18, 0)
    if found and sol_path is not None:
        sol_path.reverse()
        return _make_res(True, sol_path, bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)
    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)


def solve_ida_star(bank, start, goal_or_set, h_fn, c_tt=64, delta_f=1.0, w=1.0,
                   beta=0.0, tau_cost=3.0, budget=4000, max_depth=40,
                   multi_goal=False, allowed_nodes=None, macros=None):
    """IDA* with:
      - optional bounded LRU transposition table TT (c_tt=0 => pure O(L) ida_star_path),
      - per-iteration TT clearing for cross-iteration soundness,
      - minimum threshold step bound <- max(min_exceeded_f, bound + delta_f) to prevent continuous-f thrashing,
      - optional additive margin step cost `1 + beta * softplus(tau_cost - margin)`,
      - optional symbolic macro tuples executed live through `bank` (early-stopping on blocked step,
        counting EVERY internal op check and h_eval).
    """
    goal_set = set(goal_or_set) if multi_goal else {goal_or_set}
    if start in goal_set:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)

    if multi_goal:
        hs0, he0 = h_fn([start])
        bound = w * hs0[0]
        h_evals = he0
    else:
        bound = w * h_fn([start])[0]
        h_evals = 1

    expansions = checks = readouts = 0
    peak_entries = 1

    while expansions < budget and bound < 1e9:
        # Clear TT at EVERY IDA* iteration (audit soundness requirement!)
        tt = OrderedDict() if c_tt > 0 else None
        path = []
        path_set = {start}
        min_exceeded = 1e18
        found_sol = False

        def dfs(u, g, depth):
            nonlocal expansions, checks, readouts, h_evals, peak_entries, min_exceeded, found_sol
            if u in goal_set:
                found_sol = True
                return True
            if expansions >= budget or depth >= max_depth:
                return False

            if tt is not None:
                prev_g = tt.get(u)
                if prev_g is not None and g >= prev_g - 1e-9:
                    return False
                tt[u] = g
                tt.move_to_end(u)
                if len(tt) > c_tt:
                    tt.popitem(last=False)

            cur_mem = len(path_set) + (len(tt) if tt is not None else 0)
            if cur_mem > peak_entries:
                peak_entries = cur_mem

            expansions += 1
            checks += int(bank.node_expand_cost[u])
            readouts += int(bank.node_expand_readouts[u])

            # 1. Primitive 1-step successors (keep lowest step_cost per neighbor v)
            best_prim = {}
            for op, v, m in bank.node_nbrs_edges[u]:
                if v in path_set:
                    continue
                if allowed_nodes is not None and v not in allowed_nodes:
                    continue
                sc = _step_cost(m, beta, tau_cost)
                if v not in best_prim or sc < best_prim[v][1]:
                    best_prim[v] = (op, sc)
            cands = [(v, [(op, v)], sc) for v, (op, sc) in best_prim.items()]
            seen_v = set(best_prim.keys())

            # 2. Optional live symbolic macros (early-stop on first blocked step; ALL checks charged!)
            if macros:
                for m_ops in macros:
                    cur_m = u
                    m_steps = []
                    m_cost = 0.0
                    ok = True
                    for si, mop in enumerate(m_ops):
                        if si > 0:
                            checks += int(bank.op_costs[mop, cur_m])
                            readouts += int(bank.op_readouts[mop, cur_m])
                        outs = bank.nbrs[mop][cur_m]
                        if not outs:
                            ok = False
                            break
                        nxt_m, marg_m = outs[0]
                        if nxt_m == u or nxt_m in path_set or (allowed_nodes is not None and nxt_m not in allowed_nodes):
                            ok = False
                            break
                        m_steps.append((mop, nxt_m))
                        m_cost += _step_cost(marg_m, beta, tau_cost)
                        cur_m = nxt_m
                        if cur_m in goal_set:
                            break
                    if ok and cur_m not in seen_v:
                        seen_v.add(cur_m)
                        cands.append((cur_m, m_steps, m_cost))

            if not cands:
                return False

            # Immediate goal check before heuristic eval
            for v, steps_list, sc in cands:
                if v in goal_set:
                    if g + sc <= bound + 1e-9:
                        path.extend(steps_list)
                        found_sol = True
                        return True
                    else:
                        if g + sc < min_exceeded:
                            min_exceeded = g + sc

            vs = [v for v, _, _ in cands]
            if multi_goal:
                hs, he = h_fn(vs)
                h_evals += he
            else:
                hs = h_fn(vs)
                h_evals += len(vs)

            scored = []
            for (v, steps_list, sc), hv in zip(cands, hs):
                fv = g + sc + w * hv
                if fv <= bound + 1e-9:
                    scored.append((fv, -len(steps_list), sc, v, steps_list))
                else:
                    if fv < min_exceeded:
                        min_exceeded = fv
            scored.sort(key=lambda x: (x[0], x[1]))

            for fv, _, sc, v, steps_list in scored:
                path.extend(steps_list)
                path_set.add(v)
                if dfs(v, g + sc, depth + 1):
                    return True
                path_set.remove(v)
                del path[-len(steps_list):]
                if expansions >= budget:
                    return False
            return False

        if dfs(start, 0.0, 0) and found_sol:
            return _make_res(True, path, bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)
        if min_exceeded >= 1e17:
            break
        # Minimum threshold step delta_f prevents continuous-f thrashing!
        bound = max(min_exceeded, bound + delta_f)

    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)


def solve_dfbnb(bank, start, goal, h_fn, c_tt=64, w=1.0, beta=0.0, tau_cost=3.0,
                budget=4000, refine_budget=200, max_depth=40):
    """Depth-First Branch-and-Bound with bounded LRU TT (`c_tt`) and optional additive
    margin step cost `1 + beta * softplus(-margin)` (for Q4b noisy-hop safety).
    Finds a feasible incumbent rapidly via child ordering by `g + w*h`, then refines up to
    `refine_budget` extra expansions (or full optimality within `budget`)."""
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)

    tt = OrderedDict() if c_tt > 0 else None
    best_cost = 1e18
    best_path = None
    first_sol_exp = None
    expansions = checks = readouts = h_evals = 0
    peak_entries = 1
    path = []
    path_set = {start}

    def dfs(u, g_cost, depth):
        nonlocal best_cost, best_path, first_sol_exp, expansions, checks, readouts, h_evals, peak_entries
        if u == goal:
            if g_cost < best_cost:
                best_cost = g_cost
                best_path = list(path)
                if first_sol_exp is None:
                    first_sol_exp = expansions
            return
        if expansions >= budget or depth >= max_depth:
            return
        if first_sol_exp is not None and (expansions - first_sol_exp) >= refine_budget:
            return

        if tt is not None:
            prev_g = tt.get(u)
            if prev_g is not None and g_cost >= prev_g - 1e-9:
                return
            tt[u] = g_cost
            tt.move_to_end(u)
            if len(tt) > c_tt:
                tt.popitem(last=False)

        cur_mem = len(path_set) + (len(tt) if tt is not None else 0)
        if cur_mem > peak_entries:
            peak_entries = cur_mem

        expansions += 1
        checks += int(bank.node_expand_cost[u])
        readouts += int(bank.node_expand_readouts[u])
        cands = []
        best_v_edge = {}
        for op, v, m in bank.node_nbrs_edges[u]:
            if v in path_set:
                continue
            sc = _step_cost(m, beta, tau_cost)
            if v not in best_v_edge or sc < best_v_edge[v][1]:
                best_v_edge[v] = (op, sc)
        if not best_v_edge:
            return
        vs = list(best_v_edge.keys())
        hs = h_fn(vs)
        h_evals += len(vs)
        scored = []
        for v, hv in zip(vs, hs):
            op, sc = best_v_edge[v]
            ng = g_cost + sc
            if ng + hv < best_cost - 1e-9:
                scored.append((ng + w * hv, ng, op, v))
        scored.sort(key=lambda x: x[0])

        for _, ng, op, v in scored:
            if ng >= best_cost - 1e-9:
                continue
            path.append((op, v))
            path_set.add(v)
            dfs(v, ng, depth + 1)
            path_set.remove(v)
            path.pop()
            if expansions >= budget:
                return
            if first_sol_exp is not None and (expansions - first_sol_exp) >= refine_budget:
                return

    dfs(start, 0.0, 0)
    if best_path is not None:
        return _make_res(True, best_path, bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)
    return _make_res(False, [], bank, start, goal_set, expansions, checks, readouts, h_evals, peak_entries)


# ---------------------------------------------------------------- Q3a: Symbolic Macro Extraction & Utility Pruning

def mine_and_select_macros(bank, h_obj, seed, n_walks=1200, walk_len=24,
                           n_unpruned=64, max_pruned=12, n_val_pairs=36,
                           c_tt=64, delta_f=1.0, w=1.0):
    """Extracts candidate symbolic macros (k in {2,3,4}) strictly from self-supervised hindsight
    rollouts (zero GT labels), builds unpruned (top 64) and greedy MDL/utility-pruned (<= 12)
    sets using ONLY self-supervised rollout validation pairs. Returns (unpruned, pruned, stats)."""
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 1000 + 313)
    ngram_counts = Counter()
    val_pairs = []
    mine_checks = 0

    for wi in range(n_walks):
        u = int(rng.integers(0, N))
        ops_seq = []
        nodes_seq = [u]
        prev = -1
        for _ in range(walk_len):
            mine_checks += int(bank.node_expand_cost[u])
            edges = bank.node_nbrs_edges[u]
            if not edges:
                break
            cands = [(op, v) for op, v, _ in edges if v != prev]
            if not cands:
                cands = [(op, v) for op, v, _ in edges]
            op, nxt = cands[int(rng.integers(0, len(cands)))]
            ops_seq.append(op)
            nodes_seq.append(nxt)
            prev = u
            u = nxt
        for k in (2, 3, 4):
            for i in range(len(ops_seq) - k + 1):
                sub = tuple(ops_seq[i:i + k])
                # Skip trivial immediate-inverse cycles
                if bank.inv_op is not None and any(bank.inv_op[sub[j]] == sub[j + 1] for j in range(k - 1)):
                    continue
                ngram_counts[sub] += 1
        # Collect self-supervised validation pairs from later walks (length 12..22 apart)
        if wi >= n_walks - 200 and len(nodes_seq) >= 16 and len(val_pairs) < n_val_pairs * 2:
            if nodes_seq[0] != nodes_seq[-1]:
                val_pairs.append((nodes_seq[0], nodes_seq[-1]))

    val_pairs = val_pairs[:n_val_pairs]
    unpruned = [m for m, _ in ngram_counts.most_common(n_unpruned)]
    # Candidate pool for greedy utility selection: top 24 most frequent (keeps selection fast & disciplined)
    cand_pool = unpruned[:24]

    # Measure baseline checks on self-supervised validation pairs
    sel_checks = 0

    def eval_macro_set(mset):
        nonlocal sel_checks
        tot_chk = 0
        tot_sol = 0
        for s, g in val_pairs:
            hf = h_obj.precompute_to_goal(g)
            r = solve_ida_star(bank, s, g, hf, c_tt=c_tt, delta_f=delta_f, w=w, budget=1200, macros=mset)
            tot_chk += r['checks']
            tot_sol += int(r['solved'])
            sel_checks += r['checks']
        return tot_chk / max(1, len(val_pairs)), tot_sol / max(1, len(val_pairs))

    base_chk, base_sol = eval_macro_set([])
    selected = []
    cur_chk = base_chk
    remaining = list(cand_pool)
    for _ in range(max_pruned):
        best_m = None
        best_c = cur_chk * 0.985  # require >= 1.5% net check reduction per added macro (MDL penalty!)
        for m in remaining:
            c_try, sol_try = eval_macro_set(selected + [m])
            if sol_try >= base_sol - 1e-9 and c_try < best_c:
                best_c = c_try
                best_m = m
        if best_m is None:
            break
        selected.append(best_m)
        remaining.remove(best_m)
        cur_chk = best_c

    stats = {
        'n_unpruned': len(unpruned), 'n_pruned': len(selected),
        'pruned_macros': [[bank.op_names[o] for o in m] for m in selected],
        'val_base_mean_checks': base_chk, 'val_pruned_mean_checks': cur_chk,
        'mine_checks': mine_checks, 'selection_checks': sel_checks,
        'persistent_bytes': sum(len(m) * 4 for m in selected),
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }
    return unpruned, selected, stats


# ---------------------------------------------------------------- Q3b: Auto-Discovered Quotient & Backtracking Hierarchy

def auto_discover_quotient(v3m_fwd, bank, seed=520):
    """Automatically selects the finest non-trivial equivalence relation from all R relations
    using neural B2-inter predictions ONLY (zero hardcoded relation IDs!), and builds the
    coarse quotient graph + portal sets."""
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 100 + 55)
    pred = (v3m_fwd['l_lpm'] > 0).numpy()   # (R, N, N)
    b2 = v3m_fwd['b2_lpm'].numpy()          # (R, N, N)
    n_rel = pred.shape[0]
    probe_nodes = rng.choice(N, size=64, replace=False)

    probe_checks = 0
    candidates = []
    probe_report = []
    for r in range(n_rel):
        # Probe reflexivity, symmetry, transitivity on sample
        sub = pred[r][np.ix_(probe_nodes, probe_nodes)]
        probe_checks += int(b2[r, probe_nodes].sum())
        refl = float(np.diag(sub).mean())
        sym = float((sub == sub.T).mean())
        # Transitivity: where sub[i,j] & sub[j,k], check sub[i,k]
        comp = (sub.astype(np.int32) @ sub.astype(np.int32)) > 0
        if comp.any():
            trans = float(sub[comp].mean())
        else:
            trans = 1.0
        ok = (refl >= 0.99) and (sym >= 0.99) and (trans >= 0.99)
        n_classes = 0
        if ok:
            # Partition all N entities by BFS over symmetric closure of pred[r]
            comp_id = np.full(N, -1, dtype=np.int32)
            cid = 0
            for u in range(N):
                if comp_id[u] >= 0:
                    continue
                probe_checks += int(b2[r, u].sum())
                members = np.flatnonzero(pred[r, u])
                for m in members:
                    if comp_id[m] < 0:
                        comp_id[m] = cid
                if comp_id[u] < 0:
                    comp_id[u] = cid
                cid += 1
            n_classes = cid
            if 1 < n_classes <= N // 8:
                candidates.append((n_classes, r, comp_id))
        probe_report.append({
            'rel': r, 'refl': refl, 'sym': sym, 'trans': trans,
            'equiv': ok, 'n_classes': n_classes,
        })

    assert candidates, f'No non-trivial equivalence relation discovered! {probe_report}'
    # Select FINEST non-trivial equivalence relation (largest n_classes <= N // 8)
    candidates.sort(key=lambda x: -x[0])
    n_classes, chosen_rel, class_of = candidates[0]

    # Build quotient graph & portal sets from neural OpBank edges
    class_members = [set(np.flatnonzero(class_of == c).tolist()) for c in range(n_classes)]
    portals = {}   # (c_from, c_to) -> set of (u_in_c_from, op, v_in_c_to)
    q_adj = [set() for _ in range(n_classes)]
    build_checks = 0
    for u in range(N):
        cu = int(class_of[u])
        build_checks += int(bank.node_expand_cost[u])
        for op, v, _ in bank.node_nbrs_edges[u]:
            cv = int(class_of[v])
            if cv != cu:
                q_adj[cu].add(cv)
                portals.setdefault((cu, cv), []).append((u, op, v))

    q_adj = [sorted(s) for s in q_adj]
    # Precompute all-pairs shortest distances on tiny quotient graph (C x C, C=16)
    q_dist = np.full((n_classes, n_classes), 999, dtype=np.int32)
    for cs in range(n_classes):
        q_dist[cs, cs] = 0
        dq = deque([cs])
        while dq:
            c = dq.popleft()
            for cn in q_adj[c]:
                if q_dist[cs, cn] > q_dist[cs, c] + 1:
                    q_dist[cs, cn] = q_dist[cs, c] + 1
                    dq.append(cn)

    quotient = {
        'chosen_rel': int(chosen_rel), 'n_classes': int(n_classes),
        'class_of': class_of, 'class_members': class_members,
        'portals': portals, 'q_adj': q_adj, 'q_dist': q_dist,
        'probe_report': probe_report,
        'probe_checks': probe_checks, 'build_checks': build_checks,
        'persistent_bytes': N * 4 + sum(len(v) * 12 for v in portals.values()),
        'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }
    return quotient


def _local_intra_class_bfs(bank, start, target_set, allowed_set):
    """Exact bounded intra-class refinement (at most |C| <= 64 nodes!).
    Returns (found, path, end_node, exp, checks, readouts, peak_mem)."""
    if start in target_set:
        return True, [], start, 0, 0, 0, 1
    vis = {start: None}
    q = deque([start])
    exp = checks = readouts = 0
    while q:
        u = q.popleft()
        exp += 1
        checks += int(bank.node_expand_cost[u])
        readouts += int(bank.node_expand_readouts[u])
        for op, v, _ in bank.node_nbrs_edges[u]:
            if v not in allowed_set or v in vis:
                continue
            vis[v] = (u, op)
            if v in target_set:
                p = []
                cur = v
                while vis[cur] is not None:
                    par, pop = vis[cur]
                    p.append((pop, cur))
                    cur = par
                p.reverse()
                return True, p, v, exp, checks, readouts, len(vis)
            q.append(v)
    return False, [], start, exp, checks, readouts, len(vis)


def solve_hierarchical(bank, quotient, start, goal, allow_backtrack=True, budget=4000):
    """Hierarchical quotient planner:
      - allow_backtrack=False (`hier_naive_no_bt`): follows ONE shortest abstract class path
        and refines top-down without backtracking (fails on split rooms lacking downward refinement!).
      - allow_backtrack=True (`hier_bt_verified`): backtracks over abstract room transitions,
        recording sound `(entry_state, target_class)` nogoods (never unsound `(source_class, target_class)`).
    """
    goal_set = {goal}
    if start == goal:
        return _make_res(True, [], bank, start, goal_set, 0, 0, 0, 0, 1)

    class_of = quotient['class_of']
    members = quotient['class_members']
    portals = quotient['portals']
    q_adj = quotient['q_adj']
    q_dist = quotient['q_dist']
    c_start = int(class_of[start])
    c_goal = int(class_of[goal])

    if not allow_backtrack:
        # Shortest abstract path in quotient graph (single plan, no backtracking!)
        q_par = {c_start: None}
        dq = deque([c_start])
        while dq:
            c = dq.popleft()
            if c == c_goal:
                break
            for cn in q_adj[c]:
                if cn not in q_par:
                    q_par[cn] = c
                    dq.append(cn)
        if c_goal not in q_par:
            return _make_res(False, [], bank, start, goal_set, 0, 0, 0, 0, 1)
        c_path = []
        c = c_goal
        while c is not None:
            c_path.append(c)
            c = q_par[c]
        c_path.reverse()

        cur_u = start
        full_path = []
        exp = checks = readouts = 0
        peak = 1
        for idx in range(len(c_path) - 1):
            c_from, c_to = c_path[idx], c_path[idx + 1]
            p_edges = portals.get((c_from, c_to), [])
            p_map = {}
            for pu, pop, pv in p_edges:
                p_map.setdefault(pu, (pop, pv))
            ok, sub_p, end_u, e1, ch1, rd1, pk1 = _local_intra_class_bfs(
                bank, cur_u, set(p_map.keys()), members[c_from]
            )
            exp += e1; checks += ch1; readouts += rd1; peak = max(peak, pk1 + len(c_path))
            if not ok:
                return _make_res(False, [], bank, start, goal_set, exp, checks, readouts, 0, peak)
            pop, pv = p_map[end_u]
            full_path.extend(sub_p)
            full_path.append((pop, pv))
            cur_u = pv
        # Final intra-room refinement inside c_goal
        ok, sub_p, _, e1, ch1, rd1, pk1 = _local_intra_class_bfs(bank, cur_u, goal_set, members[c_goal])
        exp += e1; checks += ch1; readouts += rd1; peak = max(peak, pk1 + len(c_path))
        if not ok:
            return _make_res(False, [], bank, start, goal_set, exp, checks, readouts, 0, peak)
        full_path.extend(sub_p)
        return _make_res(True, full_path, bank, start, goal_set, exp, checks, readouts, 0, peak)

    # Backtracking verified hierarchical refinement with SINGLE intra-class BFS per entry state
    # and sound (entry_state, target_class) nogoods (never unsound (source_class, target_class)!).
    # Best-first search over portal entry states (bounded by number of portals <= ~60 across 16 rooms).
    nogoods = set()   # (entry_state, target_key) recorded whenever intra-class BFS cannot reach target_key
    exp = checks = readouts = 0
    peak = 1

    # Heap entries: (priority = g_steps + 4 * q_dist[c, c_goal], g_steps, tie, entry_u, c_cur)
    tie = 0
    best_g = {start: 0}
    parent_seg = {start: None}  # entry_v -> (prev_entry_u, segment_steps_list)
    heap = [(4 * int(q_dist[c_start, c_goal]), 0, 0, start, c_start)]

    while heap and exp < budget:
        _, g_u, _, u, c_cur = heapq.heappop(heap)
        if g_u > best_g.get(u, 10**9):
            continue

        # ONE single bounded intra-class BFS from u inside members[c_cur] (<= 64 cells; <= 32 in split rooms!)
        allowed = members[c_cur]
        vis = {u: None}
        dq = deque([u])
        while dq and exp < budget:
            cur = dq.popleft()
            if cur == goal:
                # Reconstruct full path!
                seg = []
                x = cur
                while vis[x] is not None:
                    par, pop = vis[x]
                    seg.append((pop, x))
                    x = par
                seg.reverse()
                segs = [seg]
                e_cur = u
                while parent_seg[e_cur] is not None:
                    pe, pseg = parent_seg[e_cur]
                    segs.append(pseg)
                    e_cur = pe
                segs.reverse()
                full_p = [st for s_l in segs for st in s_l]
                return _make_res(True, full_p, bank, start, goal_set, exp, checks, readouts, 0,
                                 max(peak, len(vis) + len(best_g) + len(nogoods)))
            exp += 1
            checks += int(bank.node_expand_cost[cur])
            readouts += int(bank.node_expand_readouts[cur])
            for op, v, _ in bank.node_nbrs_edges[cur]:
                if v in allowed and v not in vis:
                    vis[v] = (cur, op)
                    dq.append(v)

        peak = max(peak, len(vis) + len(best_g) + len(nogoods))
        if c_cur == c_goal and goal not in vis:
            nogoods.add((u, ('goal', goal)))

        # Check every neighboring abstract class cn against the single BFS tree `vis`
        for cn in q_adj[c_cur]:
            if (u, cn) in nogoods:
                continue
            p_edges = portals.get((c_cur, cn), [])
            reachable_exits = []
            for pu, pop, pv in p_edges:
                if pu in vis:
                    # Reconstruct intra-room path u -> pu + crossing (pop, pv)
                    seg = []
                    x = pu
                    while vis[x] is not None:
                        par, p_op = vis[x]
                        seg.append((p_op, x))
                        x = par
                    seg.reverse()
                    seg.append((pop, pv))
                    reachable_exits.append((pv, seg))
            if not reachable_exits:
                # Sound (entry_state, target_class) nogood: from this entry state u in c_cur,
                # target class cn is unreachable inside c_cur (e.g., wrong half of split room!).
                nogoods.add((u, cn))
                continue
            # Push shortest segment to each reachable exit portal pv
            best_pv = {}
            for pv, seg in reachable_exits:
                if pv not in best_pv or len(seg) < len(best_pv[pv]):
                    best_pv[pv] = seg
            for pv, seg in best_pv.items():
                ng = g_u + len(seg)
                if ng < best_g.get(pv, 10**9):
                    best_g[pv] = ng
                    parent_seg[pv] = (u, seg)
                    tie += 1
                    pr = ng + 4 * int(q_dist[cn, c_goal])
                    heapq.heappush(heap, (pr, ng, tie, pv, cn))

    return _make_res(False, [], bank, start, goal_set, exp, checks, readouts, 0, peak)


# ---------------------------------------------------------------- Q4a: Track 1c + 1b Intensional Goal Queries

def solve_q4a_intensional(bank, v3m_fwd, h_obj, start, c_room, c_south, c_west,
                          gt_goal_set, c_tt=64, delta_f=1.0, w=1.0, budget=4000):
    """Evaluates an intensional conjunctive goal query:
        same_room(c_room, g) AND north_of(c_south, g) AND east_of(c_west, g)
    under 3 methods:
      1. ac3_contract_guided: domain-cardinality-ordered AC-3 contracts same_room FIRST (64 cands,
         0 dense north_of/east_of B2-inter materializations!), evaluates north_of & east_of pointwise
         on the 64 survivors -> explicit target set D_g -> guided ida_star_tt(min_{g in D_g} d_hat);
      2. uninformed_goal_pred: BFS from start testing the 3-constraint predicate pointwise at visited nodes
         (cannot call d_hat because no explicit target code E_g is given);
      3. naive_dense_guided: materializes all 3 B2-inter rows (same_room + north_of + east_of) to get
         D_g, then runs guided ida_star_tt.
    """
    pred = (v3m_fwd['l_lpm'] > 0).numpy()
    b2 = v3m_fwd['b2_lpm'].numpy()
    r_room, r_north, r_east = 8, 10, 11

    # ---- Method 1: AC-3 contraction (sparse-first, 0 dense B2-inter calls) + guided IDA*-TT ----
    # Step 1: evaluate medium constraint same_room(c_room, ?) via B2-inter -> 64 candidates
    ac3_b2_checks = int(b2[r_room, c_room].sum())
    d_room = np.flatnonzero(pred[r_room, c_room])
    # Step 2: pointwise check dense north_of(c_south, x) and east_of(c_west, x) ONLY on surviving 64!
    ac3_pw_checks = 0
    d_goal_ac3 = []
    for x in d_room:
        ac3_pw_checks += 1
        if not pred[r_north, c_south, x]:
            continue
        ac3_pw_checks += 1
        if pred[r_east, c_west, x]:
            d_goal_ac3.append(int(x))
    ac3_dense_mat = 0
    if d_goal_ac3:
        hf_set = h_obj.precompute_to_goal_set(d_goal_ac3)
        r_ac3 = solve_ida_star(bank, start, d_goal_ac3, hf_set, c_tt=c_tt, delta_f=delta_f,
                               w=w, budget=budget, multi_goal=True)
        # Validate against GROUND-TRUTH goal set!
        r_ac3['valid_gt'] = bank.verify_path(start, gt_goal_set, r_ac3['path']) if r_ac3['solved'] else False
    else:
        r_ac3 = _make_res(False, [], bank, start, gt_goal_set, 0, 0, 0, 0, 1)
        r_ac3['valid_gt'] = False
    r_ac3['contract_checks'] = ac3_b2_checks + ac3_pw_checks
    r_ac3['total_checks'] = r_ac3['checks'] + r_ac3['contract_checks']
    r_ac3['dense_materializations'] = ac3_dense_mat
    r_ac3['contracted_goal_size'] = len(d_goal_ac3)

    # ---- Method 2: Uninformed goal-predicate BFS (no explicit E_g -> no heuristic!) ----
    vis = {start: None}
    q = deque([start])
    u_exp = u_checks = u_pw = 0
    u_path = None
    while q and u_exp < budget:
        u = q.popleft()
        # Test intensional goal predicate pointwise (short-circuit on same_room first)
        u_pw += 1
        ok_g = bool(pred[r_room, c_room, u])
        if ok_g:
            u_pw += 1
            ok_g = bool(pred[r_north, c_south, u])
        if ok_g:
            u_pw += 1
            ok_g = bool(pred[r_east, c_west, u])
        if ok_g:
            p = []
            cur = u
            while vis[cur] is not None:
                par, pop = vis[cur]
                p.append((pop, cur))
                cur = par
            p.reverse()
            u_path = p
            break
        u_exp += 1
        u_checks += int(bank.node_expand_cost[u])
        for op, v, _ in bank.node_nbrs_edges[u]:
            if v not in vis:
                vis[v] = (u, op)
                q.append(v)
    r_uninf = _make_res(u_path is not None, u_path or [], bank, start, gt_goal_set,
                        u_exp, u_checks, 0, 0, len(vis))
    r_uninf['valid_gt'] = r_uninf['valid']
    r_uninf['contract_checks'] = u_pw
    r_uninf['total_checks'] = u_checks + u_pw
    r_uninf['dense_materializations'] = 0

    # ---- Method 3: Naive dense materialization (all 3 B2-inter rows) + guided IDA*-TT ----
    naive_b2_checks = int(b2[r_room, c_room].sum() + b2[r_north, c_south].sum() + b2[r_east, c_west].sum())
    d_goal_naive = np.flatnonzero(pred[r_room, c_room] & pred[r_north, c_south] & pred[r_east, c_west]).tolist()
    if d_goal_naive:
        hf_set = h_obj.precompute_to_goal_set(d_goal_naive)
        r_naive = solve_ida_star(bank, start, d_goal_naive, hf_set, c_tt=c_tt, delta_f=delta_f,
                                 w=w, budget=budget, multi_goal=True)
        r_naive['valid_gt'] = bank.verify_path(start, gt_goal_set, r_naive['path']) if r_naive['solved'] else False
    else:
        r_naive = _make_res(False, [], bank, start, gt_goal_set, 0, 0, 0, 0, 1)
        r_naive['valid_gt'] = False
    r_naive['contract_checks'] = naive_b2_checks
    r_naive['total_checks'] = r_naive['checks'] + naive_b2_checks
    r_naive['dense_materializations'] = 2  # materialized north_of and east_of!

    return {'ac3_guided': r_ac3, 'uninformed_pred': r_uninf, 'naive_dense_guided': r_naive}
