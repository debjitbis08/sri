"""Step 3 / Track 1c zero-training pilot on confirmed views3 + B2-inter core (seed 520).

Doc: docs/memory-interface-v6-track1c-pilot.md

Evaluates non-search relational reasoning (constraint propagation + working-memory slate
saturation) on the saved seed-520 views3 checkpoints
(runs/memory-interface-v6-disagreement-pilot/states/views3-f{0.05,0.8}.pt), keeping fresh
confirmation seeds 556-560 completely untouched:

  Part 1  f = 0.8 Multi-variable conjunctive & cyclic CSP queries (2-4 unknowns, sparse +
          dense relations + UNSAT negative controls; unexpressible by path search):
            - Q1_conj2   : 2-var conjunctive sparse + dense filter
            - Q2_cycle3  : 3-var cyclic triangle (tests AC-3 stall vs MAC MRV split)
            - Q3_diamond4: 4-var cyclic diamond + dense cross-chord
            - Q4_rev3    : 3-var converse-anchored chain (tests M^T propagation)
            - Q5_unsat   : genuine UNSAT negative controls (0 ground-truth solutions)
          Ablation ladder:
            naive_fifo_b2 -> selective_ac3_b2_only -> selective_ac3_pw_nosplit
            -> mac_selective (selectivity AC-3 + pointwise CompiledView + MRV split)
            vs oracle_mac (ground-truth R), plus warmed-up live CompiledView benchmark.

  Part 2  f = 0.05 False-negative fragility vs soft min-sum log-odds belief propagation:
          Uses v3_margin_pos at frozen tau = 2.71 (explicitly noting its 556-560 selection
          provenance from docs/memory-interface-v6-track1-f05-margin-followup.md).
          Measures hard AC-3/MAC spurious-UNSAT rate on 51-row checkpoints across:
            - F1_perm_conj2 : 2-var noisy perm + dense conjunctive CSP
            - F2_mixed_cycle3: 3-var cyclic ball + perm + dense CSP
            - F3_chain4_noisy: 4-var multi-constraint perm + ball + dense CSP
            - F4_unsat_f05   : genuine UNSAT negative controls at f = 0.05
          Compares:
            - hard_mac_gated (hard l > 0 selective MAC)
            - relaxed_thresh_mac (cheaper baseline: hard MAC with lowered threshold l > -tau_rel)
            - soft_bp_pure (damped min-sum log-odds BP over B2-inter pools + energy cutoff)
            - soft_bp_decimate (min-sum BP + sequential MRV decimation + energy cutoff)
          Sweeps tau_rel and tau_unsat strictly on seed 520 to freeze confirmation settings.

  Part 3  Working-memory slate saturation (m in {16, 32, 64} parallel Boolean squaring vs
          full-graph N=1024 closure and per-query semi-naive BFS):
            - S1_single_orbit : single-relation orbits (cycle lengths up to 33)
            - S2_bridge_reach : expanding deg-2 / ball_1 reachability at d in {2, 4, 6, 8},
                                comparing one-sided vs bidirectional (M, M^T) slate seeding
            - S3_horn_sat     : simultaneous multi-relation Horn / triangular saturation
                                on an m x m slate (f=0.8 primary + f=0.05 diagnostic)
          Includes warmed-up CPU wall-time benchmark comparing m in {16, 32, 64} vs N=1024.

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1c_pilot
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track1c_pilot
"""
import gzip
import hashlib
import heapq
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P

SW, P2, MI, TF = SP.SW, SP.P2, SP.MI, SP.TF
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
SEED = int(os.environ.get('EV_SEED', '520'))
NAME = 'memory-interface-v6-track1c-pilot' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME

# Frozen from Track 1a / f05-margin-followup (explicit provenance noted in doc)
TAU_V3_MARGIN_POS = 2.71
M_PROBE = 256

# Pilot query counts
N_Q_P1 = 12 if SMOKE else 48
N_Q_P2 = 12 if SMOKE else 64
N_Q_S1 = 16 if SMOKE else 64
N_Q_S2 = 12 if SMOKE else 48
N_Q_S3 = 8 if SMOKE else 32
SLATE_SIZES = (16, 32, 64)

# Relation family index sets in v6
PERM_MAPS = (0, 1, 2, 3)
PERM_SETS = (12, 17)
PERM_ALL = (0, 1, 2, 3, 12, 17)
SPARSE_MAPS = tuple(range(12))
SPARSE_SETS = tuple(range(12, 20))
SPARSE_ALL = tuple(range(20))
CLASS_RELS = (20, 21)
BALL_RELS = (22, 23)
ORDER_RELS = (24, 25)
DENSE_RELS = (20, 21, 24, 25)
LEARNABLE_F05 = (0, 1, 2, 3, 12, 17, 20, 21, 22, 23, 24, 25)


# ---------------------------------------------------------------- exact live CompiledView helpers

def live_views3_hop_with_logits(cv_list, w, r, src_nodes):
    """Exact live CompiledView + B2-inter single-hop returning (dict[u -> (cand_ids, cand_logits)], checks)."""
    if not src_nodes:
        return {}, 0
    src_t = torch.tensor(src_nodes, dtype=torch.long)
    wr = w[r].double()
    w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
    w_lin = w0 + w2
    lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64))[:, None]
    logK = math.log(K)
    out = {}
    checks = 0
    with torch.no_grad():
        bs = [cv.branch_scores(r, src_t) for cv in cv_list]  # each (K, S, N)
        vm = [b.max(0).values.double() for b in bs]
        c0 = vm[0] > -logK - 1e-4
        cnl = vm[1] > -logK - 1e-4
        c2 = vm[2] > -logK - 1e-4
        cu = c0 | cnl | c2
        if w_nl > 0.5:
            cm = vm[1] > math.log(2.0 * w_nl - 1.0) - logK - 1e-4
        elif w_lin > 0.5:
            tau = math.log(2.0 * w_lin - 1.0) - logK - 1e-4
            cm = (vm[0] > tau) | (vm[2] > tau)
        else:
            cm = cu
        cand_mask = cu & cm
        for si, u in enumerate(src_nodes):
            cidx = torch.nonzero(cand_mask[si], as_tuple=False).squeeze(1)
            nc = int(cidx.numel())
            checks += nc
            if nc == 0:
                out[u] = ([], [])
                continue
            vl = [torch.logsumexp(b[:, si, cidx], dim=0).double() for b in bs]
            l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
            s2 = torch.stack([l_lin, vl[1]], dim=0)
            l_lpm = (torch.logsumexp(lw2 - F.softplus(-s2), dim=0) -
                     torch.logsumexp(lw2 - F.softplus(s2), dim=0))
            out[u] = (cidx.tolist(), l_lpm.tolist())
    return out, checks


def live_views3_pointwise(cv_fwd, w, r, src_nodes, dst_nodes):
    """Exact live CompiledView pointwise linPoE-mix scoring ONLY on src_nodes x dst_nodes.
    Never scans all N keys; exact pair-check cost is len(src_nodes) * len(dst_nodes)."""
    ns, nd = len(src_nodes), len(dst_nodes)
    if ns == 0 or nd == 0:
        return np.empty((ns, nd), dtype=np.float64), 0
    src_t = torch.tensor(src_nodes, dtype=torch.long)
    dst_t = torch.tensor(dst_nodes, dtype=torch.long)
    wr = w[r].double()
    w0, w_nl, w2 = float(wr[0]), float(wr[1]), float(wr[2])
    w_lin = w0 + w2
    lw2 = torch.log(torch.tensor([w_lin, w_nl], dtype=torch.float64))[:, None, None]
    with torch.no_grad():
        vl = []
        for cv in cv_fwd:
            q = torch.einsum('kde,se->ksd', cv.M[r], cv.E[src_t])          # (K, ns, D)
            s = torch.einsum('ksd,td->kst', q, cv.E[dst_t]) + cv.b[r][:, None, None]
            vl.append(torch.logsumexp(s, dim=0).double())                  # (ns, nd)
        l_lin = (w0 * vl[0] + w2 * vl[2]) / w_lin
        s2 = torch.stack([l_lin, vl[1]], dim=0)                            # (2, ns, nd)
        l_lpm = (torch.logsumexp(lw2 - F.softplus(-s2), dim=0) -
                 torch.logsumexp(lw2 - F.softplus(s2), dim=0))
    return l_lpm.numpy(), ns * nd


# ---------------------------------------------------------------- backend abstraction (precomputed vs live)

class RelationOracle:
    """Uniform operator interface supporting exact precomputed matrices (for bulk sweeps)
    and exact live CompiledView + B2-inter + pointwise execution (for live benchmarks)."""

    def __init__(self, pred_fwd, pred_bwd, logits_fwd, b2_fwd, b2_bwd, mean_deg_fwd, mean_deg_bwd,
                 cv_fwd=None, cv_bwd=None, w=None, live=False):
        self.pred_fwd = pred_fwd      # bool ndarray (R, N, N)
        self.pred_bwd = pred_bwd      # bool ndarray (R, N, N)
        self.logits_fwd = logits_fwd  # float64 ndarray (R, N, N) or None (oracle ground truth)
        self.b2_fwd = b2_fwd          # bool ndarray (R, N, N) or None
        self.b2_bwd = b2_bwd          # bool ndarray (R, N, N) or None
        self.mean_deg_fwd = mean_deg_fwd
        self.mean_deg_bwd = mean_deg_bwd
        self.cv_fwd = cv_fwd
        self.cv_bwd = cv_bwd
        self.w = w
        self.live = live
        # Precomputed adjacency lists & B2 check counts for fast deterministic bulk sweeps
        if not live:
            nr = pred_fwd.shape[0]
            self.checks_fwd = b2_fwd.sum(2).astype(np.int64) if b2_fwd is not None else pred_fwd.sum(2).astype(np.int64)
            self.checks_bwd = b2_bwd.sum(2).astype(np.int64) if b2_bwd is not None else pred_bwd.sum(2).astype(np.int64)
            self._adj_fwd = [[np.flatnonzero(pred_fwd[r, u]) for u in range(N)] for r in range(nr)]
            self._adj_bwd = [[np.flatnonzero(pred_bwd[r, u]) for u in range(N)] for r in range(nr)]
            if b2_fwd is not None:
                self._b2_adj_fwd = [[np.flatnonzero(b2_fwd[r, u]) for u in range(N)] for r in range(nr)]
                self._b2_adj_bwd = [[np.flatnonzero(b2_bwd[r, u]) for u in range(N)] for r in range(nr)]
            else:
                self._b2_adj_fwd = self._adj_fwd
                self._b2_adj_bwd = self._adj_bwd

    @classmethod
    def from_pack(cls, pack, live=False):
        pf = pack['pred_fwd'].numpy()
        pb = pack['pred_bwd'].numpy()
        lf = pack['v3m_fwd']['l_lpm'].numpy()
        bf = pack['v3m_fwd']['b2_lpm'].numpy()
        bb = pack['v3m_bwd']['b2_lpm'].numpy()
        df = [float(bf[r].sum(1).mean()) for r in range(pf.shape[0])]
        db = [float(bb[r].sum(1).mean()) for r in range(pf.shape[0])]
        return cls(pf, pb, lf, bf, bb, df, db, pack['cv_fwd'], pack['cv_bwd'], pack['w'], live=live)

    @classmethod
    def from_ground_truth(cls, Rn):
        nr = Rn.shape[0]
        Rb = Rn.transpose(0, 2, 1).copy()
        df = [float(Rn[r].sum(1).mean()) for r in range(nr)]
        db = [float(Rb[r].sum(1).mean()) for r in range(nr)]
        return cls(Rn, Rb, None, None, None, df, db, live=False)

    def hop_pos(self, r, is_fwd, src_nodes, thresh=0.0):
        """Returns (union_set_of_positives, pair_checks) using B2-inter hop from src_nodes."""
        if not src_nodes:
            return set(), 0
        if self.live:
            cv = self.cv_fwd if is_fwd else self.cv_bwd
            if thresh == 0.0:
                res, checks = P.live_views3_hop(cv, self.w, r, list(src_nodes))
                out = set()
                for vals in res.values():
                    out.update(vals)
                return out, checks
            res, checks = live_views3_hop_with_logits(cv, self.w, r, list(src_nodes))
            out = set()
            for cids, clgs in res.values():
                for c, lg in zip(cids, clgs):
                    if lg > thresh:
                        out.add(c)
            return out, checks
        out = set()
        checks = 0
        chk_arr = self.checks_fwd[r] if is_fwd else self.checks_bwd[r]
        if thresh == 0.0:
            adj = self._adj_fwd[r] if is_fwd else self._adj_bwd[r]
            for u in src_nodes:
                checks += int(chk_arr[u])
                out.update(adj[u].tolist())
            return out, checks
        # Relaxed threshold over B2-inter candidates (plus exact logit check inside B2-inter)
        b2_adj = self._b2_adj_fwd[r] if is_fwd else self._b2_adj_bwd[r]
        for u in src_nodes:
            cands = b2_adj[u]
            checks += int(len(cands))
            if len(cands) == 0:
                continue
            lgs = self.logits_fwd[r, u, cands] if is_fwd else self.logits_fwd[r, cands, u]
            out.update(cands[lgs > thresh].tolist())
        return out, checks

    def hop_b2_cands(self, r, is_fwd, src_nodes):
        """Returns (union_set_of_B2_inter_candidates, pair_checks)."""
        if not src_nodes:
            return set(), 0
        if self.live:
            cv = self.cv_fwd if is_fwd else self.cv_bwd
            res, checks = live_views3_hop_with_logits(cv, self.w, r, list(src_nodes))
            out = set()
            for cids, _ in res.values():
                out.update(cids)
            return out, checks
        b2_adj = self._b2_adj_fwd[r] if is_fwd else self._b2_adj_bwd[r]
        out = set()
        checks = 0
        for u in src_nodes:
            cands = b2_adj[u]
            checks += int(len(cands))
            out.update(cands.tolist())
        return out, checks

    def pointwise_logits(self, r, src_nodes, dst_nodes):
        """Exact linPoE-mix logits on src_nodes x dst_nodes, costing len(src)*len(dst) pair checks."""
        if not src_nodes or not dst_nodes:
            return np.empty((len(src_nodes), len(dst_nodes)), dtype=np.float64), 0
        if self.live:
            return live_views3_pointwise(self.cv_fwd, self.w, r, src_nodes, dst_nodes)
        if self.logits_fwd is None:
            mat = self.pred_fwd[r][np.ix_(src_nodes, dst_nodes)]
            lgs = np.where(mat, 10.0, -10.0)
            return lgs, len(src_nodes) * len(dst_nodes)
        lgs = self.logits_fwd[r][np.ix_(src_nodes, dst_nodes)]
        return lgs, len(src_nodes) * len(dst_nodes)

    def pointwise_bool(self, r, src_nodes, dst_nodes, thresh=0.0):
        if not src_nodes or not dst_nodes:
            return np.empty((len(src_nodes), len(dst_nodes)), dtype=bool), 0
        if self.live or thresh != 0.0:
            lgs, checks = self.pointwise_logits(r, src_nodes, dst_nodes)
            return lgs > thresh, checks
        mat = self.pred_fwd[r][np.ix_(src_nodes, dst_nodes)]
        return mat, len(src_nodes) * len(dst_nodes)


# ---------------------------------------------------------------- CSP verification & solvers (Part 1)

def verify_assignment_gt(query, assign, Rn):
    """Checks whether tuple/list `assign` satisfies ALL unary & binary constraints in ground truth Rn."""
    if assign is None or len(assign) != query['n_vars']:
        return False
    for v, r, is_fwd, a in query['unary']:
        x = assign[v]
        if is_fwd:
            if not Rn[r, a, x]:
                return False
        else:
            if not Rn[r, x, a]:
                return False
    for u, v, r in query['binary']:
        if not Rn[r, assign[u], assign[v]]:
            return False
    return True


def _ac3_propagate(query, domains, oracle, selective=True, use_pointwise=True, thresh=0.0,
                   init_unary=True, max_checks=500000):
    """Runs AC-3 over `domains` (list of None [meaning full V] or sorted list[int]).
    Returns (ok, domains, stats_dict)."""
    nv = query['n_vars']
    doms = [None if d is None else list(d) for d in domains]
    checks = 0
    pw_calls = 0
    b2_calls = 0
    dense_b2_calls = 0
    revisions = 0

    def dom_size(v):
        return N if doms[v] is None else len(doms[v])

    # Build constraint list and adjacency for AC-3 re-enqueue
    # Items in queue: ('u', idx) or ('b', idx, dir_flag) where dir_flag in (0=both/auto, 1=u->v, 2=v->u)
    unaries = query['unary']
    binaries = query['binary']
    inc_bin = [[] for _ in range(nv)]
    for bi, (u, v, r) in enumerate(binaries):
        inc_bin[u].append(bi)
        inc_bin[v].append(bi)

    def unary_cost(ui):
        v, r, is_fwd, a = unaries[ui]
        dv = dom_size(v)
        b2_est = oracle.mean_deg_fwd[r] if is_fwd else oracle.mean_deg_bwd[r]
        if use_pointwise and doms[v] is not None:
            return min(float(dv), b2_est)
        return b2_est

    def binary_cost(bi):
        u, v, r = binaries[bi]
        du, dv = dom_size(u), dom_size(v)
        c_f = du * oracle.mean_deg_fwd[r]
        c_b = dv * oracle.mean_deg_bwd[r]
        if use_pointwise and doms[u] is not None and doms[v] is not None:
            return min(c_f, c_b, float(du * dv))
        return min(c_f, c_b)

    # Queue representation: priority heap if selective else FIFO deque
    if selective:
        heap = []
        seq = 0
        in_q_u = set()
        in_q_b = set()
        if init_unary:
            for ui in range(len(unaries)):
                heapq.heappush(heap, (unary_cost(ui), 0, seq, 'u', ui))
                seq += 1
                in_q_u.add(ui)
        for bi in range(len(binaries)):
            heapq.heappush(heap, (binary_cost(bi), 1, seq, 'b', bi))
            seq += 1
            in_q_b.add(bi)

        def push_bin(bi):
            nonlocal seq
            heapq.heappush(heap, (binary_cost(bi), 1, seq, 'b', bi))
            seq += 1
            in_q_b.add(bi)

        def push_un(ui):
            nonlocal seq
            heapq.heappush(heap, (unary_cost(ui), 0, seq, 'u', ui))
            seq += 1
            in_q_u.add(ui)
    else:
        q = deque()
        in_q_u = set()
        in_q_b = set()
        if init_unary:
            for ui in range(len(unaries)):
                q.append(('u', ui))
                in_q_u.add(ui)
        for bi in range(len(binaries)):
            q.append(('b', bi))
            in_q_b.add(bi)

        def push_bin(bi):
            if bi not in in_q_b:
                q.append(('b', bi))
                in_q_b.add(bi)

        def push_un(ui):
            if ui not in in_q_u:
                q.append(('u', ui))
                in_q_u.add(ui)

    # Track unresolved unary constraints if deferred
    un_done = [False] * len(unaries) if init_unary else [True] * len(unaries)
    inc_un = [[] for _ in range(nv)]
    for ui, (v, _, _, _) in enumerate(unaries):
        inc_un[v].append(ui)

    while (heap if selective else q):
        if checks > max_checks:
            return False, doms, {'checks': checks, 'pw_calls': pw_calls, 'b2_calls': b2_calls,
                                'dense_b2_calls': dense_b2_calls, 'revisions': revisions, 'truncated': True}
        if selective:
            cost_est, _, _, kind, idx = heapq.heappop(heap)
            if kind == 'u':
                if un_done[idx]:
                    continue
                cur_cost = unary_cost(idx)
                if cur_cost > cost_est + 1e-9:
                    heapq.heappush(heap, (cur_cost, 0, seq, 'u', idx))
                    seq += 1
                    continue
                in_q_u.discard(idx)
            else:
                if idx not in in_q_b:
                    continue
                cur_cost = binary_cost(idx)
                if cur_cost > cost_est + 1e-9:
                    heapq.heappush(heap, (cur_cost, 1, seq, 'b', idx))
                    seq += 1
                    continue
                in_q_b.discard(idx)
        else:
            kind, idx = q.popleft()
            if kind == 'u':
                in_q_u.discard(idx)
                if un_done[idx]:
                    continue
            else:
                in_q_b.discard(idx)

        revisions += 1
        if kind == 'u':
            v, r, is_fwd, a = unaries[idx]
            un_done[idx] = True
            b2_est = oracle.mean_deg_fwd[r] if is_fwd else oracle.mean_deg_bwd[r]
            old_n = dom_size(v)
            if use_pointwise and doms[v] is not None and len(doms[v]) <= b2_est:
                if is_fwd:
                    mat, c = oracle.pointwise_bool(r, [a], doms[v], thresh=thresh)
                    new_d = [doms[v][j] for j in range(len(doms[v])) if mat[0, j]]
                else:
                    mat, c = oracle.pointwise_bool(r, doms[v], [a], thresh=thresh)
                    new_d = [doms[v][i] for i in range(len(doms[v])) if mat[i, 0]]
                checks += c
                pw_calls += 1
            else:
                img, c = oracle.hop_pos(r, is_fwd, [a], thresh=thresh)
                checks += c
                b2_calls += 1
                if r in DENSE_RELS:
                    dense_b2_calls += 1
                if doms[v] is None:
                    new_d = sorted(img)
                else:
                    new_d = [x for x in doms[v] if x in img]
            doms[v] = new_d
            if len(new_d) == 0:
                return False, doms, {'checks': checks, 'pw_calls': pw_calls, 'b2_calls': b2_calls,
                                    'dense_b2_calls': dense_b2_calls, 'revisions': revisions, 'truncated': False}
            if len(new_d) < old_n:
                for ui2 in inc_un[v]:
                    if not un_done[ui2]:
                        push_un(ui2)
                for bi2 in inc_bin[v]:
                    push_bin(bi2)
        else:
            u, v, r = binaries[idx]
            du, dv = dom_size(u), dom_size(v)
            # If neither side is materialized yet and non-selective, materialize full V for u
            if doms[u] is None and doms[v] is None:
                if selective:
                    # Wait for unary constraints; if none remain, materialize V
                    if any(not d for d in un_done):
                        continue
                doms[u] = list(range(N))
                du = N
            c_f = du * oracle.mean_deg_fwd[r]
            c_b = dv * oracle.mean_deg_bwd[r]
            c_p = float(du * dv) if (use_pointwise and doms[u] is not None and doms[v] is not None) else float('inf')

            old_u, old_v = du, dv
            if c_p <= c_f and c_p <= c_b:
                # Pointwise check handles BOTH directions simultaneously!
                mat, c = oracle.pointwise_bool(r, doms[u], doms[v], thresh=thresh)
                checks += c
                pw_calls += 1
                keep_u = mat.any(axis=1)
                keep_v = mat.any(axis=0)
                doms[u] = [doms[u][i] for i in range(len(doms[u])) if keep_u[i]]
                doms[v] = [doms[v][j] for j in range(len(doms[v])) if keep_v[j]]
            elif (doms[u] is not None and (doms[v] is None or c_f <= c_b)):
                # Forward B2-inter hop from D_u to filter D_v; if D_v already exists, also filter D_u!
                if doms[v] is None:
                    img, c = oracle.hop_pos(r, True, doms[u], thresh=thresh)
                    checks += c
                    b2_calls += 1
                    if r in DENSE_RELS:
                        dense_b2_calls += 1
                    doms[v] = sorted(img)
                    # Note: every x in doms[u] might not have a neighbor in img if some had empty out-set
                    # Check empty out-set only via per-node hop if needed; re-enqueue handles u <- v
                else:
                    # Need per-node forward check to filter both u and v accurately without extra calls
                    dv_set = set(doms[v])
                    new_u = []
                    hit_v = set()
                    for xu in doms[u]:
                        img, c = oracle.hop_pos(r, True, [xu], thresh=thresh)
                        checks += c
                        b2_calls += 1
                        if r in DENSE_RELS:
                            dense_b2_calls += 1
                        inter = img & dv_set
                        if inter:
                            new_u.append(xu)
                            hit_v.update(inter)
                    doms[u] = new_u
                    doms[v] = [xv for xv in doms[v] if xv in hit_v]
            else:
                # Backward B2-inter hop via M^T from D_v to filter D_u
                if doms[u] is None:
                    img, c = oracle.hop_pos(r, False, doms[v], thresh=thresh)
                    checks += c
                    b2_calls += 1
                    if r in DENSE_RELS:
                        dense_b2_calls += 1
                    doms[u] = sorted(img)
                else:
                    du_set = set(doms[u])
                    new_v = []
                    hit_u = set()
                    for xv in doms[v]:
                        img, c = oracle.hop_pos(r, False, [xv], thresh=thresh)
                        checks += c
                        b2_calls += 1
                        if r in DENSE_RELS:
                            dense_b2_calls += 1
                        inter = img & du_set
                        if inter:
                            new_v.append(xv)
                            hit_u.update(inter)
                    doms[v] = new_v
                    doms[u] = [xu for xu in doms[u] if xu in hit_u]

            if (doms[u] is not None and len(doms[u]) == 0) or (doms[v] is not None and len(doms[v]) == 0):
                return False, doms, {'checks': checks, 'pw_calls': pw_calls, 'b2_calls': b2_calls,
                                    'dense_b2_calls': dense_b2_calls, 'revisions': revisions, 'truncated': False}
            if dom_size(u) < old_u:
                for ui2 in inc_un[u]:
                    if not un_done[ui2]:
                        push_un(ui2)
                for bi2 in inc_bin[u]:
                    if bi2 != idx:
                        push_bin(bi2)
            if dom_size(v) < old_v:
                for ui2 in inc_un[v]:
                    if not un_done[ui2]:
                        push_un(ui2)
                for bi2 in inc_bin[v]:
                    if bi2 != idx:
                        push_bin(bi2)
            # If one side was initialized from None and still needs reverse pruning, re-enqueue once
            if (old_u == N and doms[u] is not None) or (old_v == N and doms[v] is not None):
                push_bin(idx)

    return True, doms, {'checks': checks, 'pw_calls': pw_calls, 'b2_calls': b2_calls,
                        'dense_b2_calls': dense_b2_calls, 'revisions': revisions, 'truncated': False}


def solve_csp_mac(query, oracle, selective=True, use_pointwise=True, allow_split=True,
                  thresh=0.0, max_nodes=64, max_checks=500000):
    """AC-3 / MAC (Maintaining Arc Consistency with MRV split) over CompiledView + B2-inter.
    Returns dict with sat, assignment, ac3_stalled, splits, checks, pw_calls, b2_calls, dense_b2_calls."""
    nv = query['n_vars']
    init_doms = [None] * nv
    ok, doms, st = _ac3_propagate(query, init_doms, oracle, selective=selective,
                                  use_pointwise=use_pointwise, thresh=thresh,
                                  init_unary=True, max_checks=max_checks)
    tot_checks = st['checks']
    tot_pw = st['pw_calls']
    tot_b2 = st['b2_calls']
    tot_dense_b2 = st['dense_b2_calls']
    ac3_dom_sizes = [N if d is None else len(d) for d in doms]

    if not ok:
        return {'sat': False, 'assignment': None, 'ac3_solved': True, 'ac3_stalled': False,
                'splits': 0, 'checks': tot_checks, 'pw_calls': tot_pw, 'b2_calls': tot_b2,
                'dense_b2_calls': tot_dense_b2, 'ac3_max_dom': max(ac3_dom_sizes),
                'truncated': st['truncated']}

    if all(d is not None and len(d) == 1 for d in doms):
        return {'sat': True, 'assignment': [d[0] for d in doms], 'ac3_solved': True, 'ac3_stalled': False,
                'splits': 0, 'checks': tot_checks, 'pw_calls': tot_pw, 'b2_calls': tot_b2,
                'dense_b2_calls': tot_dense_b2, 'ac3_max_dom': 1, 'truncated': False}

    if not allow_split:
        return {'sat': None, 'assignment': None, 'ac3_solved': False, 'ac3_stalled': True,
                'splits': 0, 'checks': tot_checks, 'pw_calls': tot_pw, 'b2_calls': tot_b2,
                'dense_b2_calls': tot_dense_b2, 'ac3_max_dom': max(ac3_dom_sizes), 'truncated': False}

    # MRV backtracking with MAC propagation
    splits = 0
    nodes_visited = 0

    def dfs(cur_doms):
        nonlocal tot_checks, tot_pw, tot_b2, tot_dense_b2, splits, nodes_visited
        if nodes_visited >= max_nodes or tot_checks > max_checks:
            return None
        # Pick variable with Minimum Remaining Values > 1
        cand_vars = [(N if cur_doms[v] is None else len(cur_doms[v]), v)
                     for v in range(nv) if cur_doms[v] is None or len(cur_doms[v]) > 1]
        if not cand_vars:
            return [cur_doms[v][0] for v in range(nv)]
        _, var = min(cand_vars)
        vals = list(range(N)) if cur_doms[var] is None else cur_doms[var]
        splits += 1
        for val in vals:
            nodes_visited += 1
            if nodes_visited > max_nodes or tot_checks > max_checks:
                return None
            next_doms = [None if d is None else list(d) for d in cur_doms]
            next_doms[var] = [val]
            ok2, prop_doms, st2 = _ac3_propagate(query, next_doms, oracle, selective=selective,
                                                 use_pointwise=use_pointwise, thresh=thresh,
                                                 init_unary=False, max_checks=max_checks - tot_checks)
            tot_checks += st2['checks']
            tot_pw += st2['pw_calls']
            tot_b2 += st2['b2_calls']
            tot_dense_b2 += st2['dense_b2_calls']
            if not ok2:
                continue
            sol = dfs(prop_doms)
            if sol is not None:
                return sol
        return None

    sol = dfs(doms)
    return {'sat': sol is not None, 'assignment': sol, 'ac3_solved': False, 'ac3_stalled': True,
            'splits': splits, 'checks': tot_checks, 'pw_calls': tot_pw, 'b2_calls': tot_b2,
            'dense_b2_calls': tot_dense_b2, 'ac3_max_dom': max(ac3_dom_sizes),
            'truncated': nodes_visited >= max_nodes or tot_checks > max_checks}


# ---------------------------------------------------------------- Soft min-sum log-odds BP (Part 2)

def _softplus_neg(x):
    """Numerically stable log(1 + exp(-x)) = softplus(-x) >= 0."""
    return np.logaddexp(0.0, -x)


def solve_csp_soft_bp(query, oracle, tau_unsat=3.0, bp_iters=20, damping=0.5,
                      decimate=True, max_pool=48, unary_prune=8.0):
    """Soft min-sum log-odds belief propagation over B2-inter candidate domains.

    1. Candidate pool construction uses ONLY sparse constraints (mean_deg <= 64) via B2-inter
       (unioning rather than hard-intersecting so single false negatives do not delete x*).
       Dense class/order tables are NEVER materialized.
    2. Unary constraints (including dense class/order) are scored pointwise on candidate pools
       so clearly impossible unary nodes (unary_cost > unary_prune, e.g. wrong class with
       logit ~ -12) are pruned before binary expansion, without dropping borderline FNs.
    3. Exact pointwise CompiledView logits supply unary softplus(-l) and pairwise softplus(-l)
       costs on C_x and C_x x C_y, followed by damped min-sum BP (+ optional MRV decimation),
       declaring SAT iff E(x_hat) <= tau_unsat.
    """
    nv = query['n_vars']
    unaries = query['unary']
    binaries = query['binary']
    checks = 0
    dense_b2_calls = 0

    def is_sparse(r):
        return r not in DENSE_RELS

    # Cache pointwise unary costs per (var, node) so no unary pair is ever scored twice
    unary_cache = [{} for _ in range(nv)]

    def score_unary_nodes(v, nodes):
        nonlocal checks
        new_nodes = [x for x in nodes if x not in unary_cache[v]]
        if not new_nodes:
            return
        costs = np.zeros(len(new_nodes), dtype=np.float64)
        for uv, r, is_fwd, a in unaries:
            if uv != v:
                continue
            if is_fwd:
                lgs, c = oracle.pointwise_logits(r, [a], new_nodes)
                costs += _softplus_neg(lgs[0])
            else:
                lgs, c = oracle.pointwise_logits(r, new_nodes, [a])
                costs += _softplus_neg(lgs[:, 0])
            checks += c
        for x, val in zip(new_nodes, costs):
            unary_cache[v][x] = float(val)

    def viable_nodes(v, pool_set, cap):
        score_unary_nodes(v, list(pool_set))
        ranked = sorted(pool_set, key=lambda x: (unary_cache[v][x], x))
        good = [x for x in ranked if unary_cache[v][x] <= unary_prune]
        if not good:
            good = ranked[:min(8, len(ranked))]
        return good[:cap]

    # Step 1: Build initial pools C_v from B2-inter of sparse unary constraints (union, not hard intersection)
    pools = [set() for _ in range(nv)]
    for v, r, is_fwd, a in unaries:
        if is_sparse(r):
            cands, c = oracle.hop_b2_cands(r, is_fwd, [a])
            checks += c
            pools[v].update(cands)

    # Propagate along sparse binary constraints from viable nodes (including 1 neighbor-rescue pass)
    for pass_i in range(nv + 1):
        changed = False
        bin_order = []
        for bi, (u, v, r) in enumerate(binaries):
            if not is_sparse(r):
                continue
            cu = len(pools[u]) * oracle.mean_deg_fwd[r] if pools[u] else float('inf')
            cv = len(pools[v]) * oracle.mean_deg_bwd[r] if pools[v] else float('inf')
            bin_order.append((min(cu, cv), bi, u, v, r))
        bin_order.sort()
        for _, _, u, v, r in bin_order:
            if pools[u] and (not pools[v] or (pass_i == 1 and len(pools[u]) <= 24 and len(pools[v]) < max_pool)):
                src = viable_nodes(u, pools[u], max_pool)
                cands, c = oracle.hop_b2_cands(r, True, src)
                checks += c
                before = len(pools[v])
                pools[v].update(cands)
                if len(pools[v]) > before:
                    changed = True
            if pools[v] and (not pools[u] or (pass_i == 1 and len(pools[v]) <= 24 and len(pools[u]) < max_pool)):
                src = viable_nodes(v, pools[v], max_pool)
                cands, c = oracle.hop_b2_cands(r, False, src)
                checks += c
                before = len(pools[u])
                pools[u].update(cands)
                if len(pools[u]) > before:
                    changed = True
        if all(len(p) > 0 for p in pools) and pass_i >= 1 and not changed:
            break

    # Fallback if any pool is still empty
    for v in range(nv):
        if not pools[v]:
            for uv, r, is_fwd, a in unaries:
                if uv == v:
                    cands, c = oracle.hop_b2_cands(r, is_fwd, [a])
                    checks += c
                    if r in DENSE_RELS:
                        dense_b2_calls += 1
                    pools[v].update(cands)
                    break
        if not pools[v]:
            return {'sat': False, 'assignment': None, 'energy': float('inf'),
                    'pure_energy': float('inf'), 'raw_assignment': None, 'pure_assignment': None,
                    'checks': checks, 'dense_b2_calls': dense_b2_calls,
                    'pool_sizes': [len(p) for p in pools], 'bp_iters': 0}

    # Step 2: Filter remaining unary nodes (cached; zero duplicate checks) and cap pools by lowest unary cost
    cand_lists = []
    unary_cost = []
    for v in range(nv):
        kept = viable_nodes(v, pools[v], max_pool)
        cand_lists.append(kept)
        unary_cost.append(np.array([unary_cache[v][x] for x in kept], dtype=np.float64))

    # Step 3: Score binary constraints pointwise on C_u x C_v (including dense class/order!)
    # Merge parallel edges between the same unordered pair (u, v)
    pair_pot = {}  # (u, v) with u < v -> ndarray (|C_u|, |C_v|)
    for u, v, r in binaries:
        lgs, c = oracle.pointwise_logits(r, cand_lists[u], cand_lists[v])
        checks += c
        cost = _softplus_neg(lgs)
        if u < v:
            key = (u, v)
            pair_pot[key] = pair_pot[key] + cost if key in pair_pot else cost
        else:
            key = (v, u)
            cost_t = cost.T
            pair_pot[key] = pair_pot[key] + cost_t if key in pair_pot else cost_t

    adj = [[] for _ in range(nv)]
    for (u, v) in pair_pot:
        adj[u].append(v)
        adj[v].append(u)

    def get_pot(u, v):
        return pair_pot[(u, v)] if u < v else pair_pot[(v, u)].T

    def run_bp(fixed):
        """Runs damped min-sum BP with `fixed` dict[var -> local_idx]. Returns (beliefs, iters)."""
        u_eff = [unary_cost[v].copy() for v in range(nv)]
        for v, fidx in fixed.items():
            mask = np.full(len(cand_lists[v]), 1e6, dtype=np.float64)
            mask[fidx] = u_eff[v][fidx]
            u_eff[v] = mask

        msgs = {}
        for u in range(nv):
            for v in adj[u]:
                msgs[(u, v)] = np.zeros(len(cand_lists[v]), dtype=np.float64)

        it_used = 0
        for it in range(1, bp_iters + 1):
            it_used = it
            max_diff = 0.0
            new_msgs = {}
            for u in range(nv):
                for v in adj[u]:
                    # incoming to u excluding v
                    inc = u_eff[u].copy()
                    for k in adj[u]:
                        if k != v:
                            inc += msgs[(k, u)]
                    pot = get_pot(u, v)  # (|C_u|, |C_v|)
                    m_new = (inc[:, None] + pot).min(axis=0)
                    m_new -= m_new.min()
                    m_upd = (1.0 - damping) * msgs[(u, v)] + damping * m_new
                    diff = float(np.max(np.abs(m_upd - msgs[(u, v)])))
                    if diff > max_diff:
                        max_diff = diff
                    new_msgs[(u, v)] = m_upd
            msgs = new_msgs
            if max_diff < 1e-4:
                break

        beliefs = []
        for v in range(nv):
            b = u_eff[v].copy()
            for k in adj[v]:
                b += msgs[(k, v)]
            beliefs.append(b)
        return beliefs, it_used

    def eval_energy(local_idxs):
        e = sum(float(unary_cost[v][local_idxs[v]]) for v in range(nv))
        for (u, v), pot in pair_pot.items():
            e += float(pot[local_idxs[u], local_idxs[v]])
        return e

    # Pure BP pass
    beliefs, it_used = run_bp({})
    pure_idx = [int(np.argmin(beliefs[v])) for v in range(nv)]
    pure_energy = eval_energy(pure_idx)
    pure_assign = [cand_lists[v][pure_idx[v]] for v in range(nv)]

    if not decimate:
        return {'sat': pure_energy <= tau_unsat, 'assignment': pure_assign if pure_energy <= tau_unsat else None,
                'raw_assignment': pure_assign, 'energy': pure_energy,
                'checks': checks, 'dense_b2_calls': dense_b2_calls,
                'pool_sizes': [len(c) for c in cand_lists], 'bp_iters': it_used}

    # Sequential decimation (fix highest belief-gap variable, re-propagate)
    fixed = {}
    cur_beliefs = beliefs
    tot_iters = it_used
    for _ in range(nv):
        unfixed = [v for v in range(nv) if v not in fixed]
        if not unfixed:
            break
        # Pick unfixed var with largest (2nd_min - 1st_min) belief gap (most confident)
        best_v = None
        best_gap = -1.0
        for v in unfixed:
            b = cur_beliefs[v]
            if len(b) == 1:
                gap = 1e9
            else:
                s = np.partition(b, 1)
                gap = float(s[1] - s[0])
            if gap > best_gap:
                best_gap = gap
                best_v = v
        fixed[best_v] = int(np.argmin(cur_beliefs[best_v]))
        if len(fixed) < nv:
            cur_beliefs, it2 = run_bp(fixed)
            tot_iters += it2

    dec_idx = [fixed[v] for v in range(nv)]
    dec_energy = eval_energy(dec_idx)
    dec_assign = [cand_lists[v][dec_idx[v]] for v in range(nv)]
    # Take lower energy of pure vs decimated
    if pure_energy < dec_energy:
        best_energy, best_assign = pure_energy, pure_assign
    else:
        best_energy, best_assign = dec_energy, dec_assign

    return {'sat': best_energy <= tau_unsat, 'assignment': best_assign if best_energy <= tau_unsat else None,
            'raw_assignment': best_assign, 'energy': best_energy,
            'pure_energy': pure_energy, 'pure_assignment': pure_assign,
            'checks': checks, 'dense_b2_calls': dense_b2_calls,
            'pool_sizes': [len(c) for c in cand_lists], 'bp_iters': tot_iters}


# ---------------------------------------------------------------- Query generators (Parts 1 & 2)

def _pick_dense_unary(rng, Rn, x, rel_pool=DENSE_RELS, k=1):
    """Picks k valid dense unary constraints (r, is_fwd, anchor) satisfied by x."""
    out = []
    rels = list(rng.choice(rel_pool, size=min(k, len(rel_pool)), replace=False))
    for r in rels:
        r = int(r)
        is_fwd = bool(rng.integers(0, 2))
        cands = np.flatnonzero(Rn[r, :, x]) if is_fwd else np.flatnonzero(Rn[r, x, :])
        if len(cands) == 0:
            is_fwd = not is_fwd
            cands = np.flatnonzero(Rn[r, :, x]) if is_fwd else np.flatnonzero(Rn[r, x, :])
        if len(cands) > 0:
            a = int(cands[rng.integers(0, len(cands))])
            out.append((r, is_fwd, a))
    return out


def _pick_dense_binary(rng, Rn, u_val, v_val, rel_pool=DENSE_RELS):
    """Picks a dense relation r satisfied by (u_val, v_val) or (v_val, u_val)."""
    order = rng.permutation(len(rel_pool))
    for idx in order:
        r = int(rel_pool[idx])
        if Rn[r, u_val, v_val]:
            return (0, r)  # u -> v
        if Rn[r, v_val, u_val]:
            return (1, r)  # v -> u
    return None


def _shuffle_query(rng, q):
    """Deterministically shuffles unary and binary constraint listing orders (fair FIFO baseline)."""
    u = list(q['unary'])
    b = list(q['binary'])
    rng.shuffle(u)
    rng.shuffle(b)
    return {'n_vars': q['n_vars'], 'unary': u, 'binary': b, 'family': q['family'], 'is_sat': q['is_sat']}


def generate_part1_queries(Rn, gt_oracle, seed, n_per_fam):
    """Generates 5 multi-variable CSP query families (f=0.8) verified against ground-truth Rn."""
    rng = np.random.default_rng(seed * 100 + 41)
    fams = {'Q1_conj2': [], 'Q2_cycle3': [], 'Q3_diamond4': [], 'Q4_rev3': [], 'Q5_unsat': []}

    # Q1: 2-var conjunctive sparse+dense filter (ball_1 on x0 + sparse link + dense class/order filters)
    while len(fams['Q1_conj2']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r_bin = int(rng.choice(SPARSE_ALL))
        xs1 = np.flatnonzero(Rn[r_bin, x0])
        if len(xs1) == 0:
            continue
        x1 = int(xs1[rng.integers(0, len(xs1))])
        bs0 = np.flatnonzero(Rn[22, :, x0])  # ball_1 (deg 11)
        a0 = int(bs0[rng.integers(0, len(bs0))])
        unary = [(0, 22, True, a0)]
        for r, is_f, a in _pick_dense_unary(rng, Rn, x0, k=2):
            unary.append((0, r, is_f, a))
        for r, is_f, a in _pick_dense_unary(rng, Rn, x1, k=2):
            unary.append((1, r, is_f, a))
        binary = [(0, 1, r_bin)]
        db = _pick_dense_binary(rng, Rn, x0, x1)
        if db is not None:
            binary.append((0, 1, db[1]) if db[0] == 0 else (1, 0, db[1]))
        q = _shuffle_query(rng, {'n_vars': 2, 'unary': unary, 'binary': binary, 'family': 'Q1_conj2', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1], Rn)
        fams['Q1_conj2'].append(q)

    # Q2: 3-var cyclic triangle (mixes deg-2 sets + ball_1 + dense class/order)
    # Intentionally leaves non-singleton arc-consistent triangles to exercise MAC MRV split
    while len(fams['Q2_cycle3']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r1 = int(rng.choice(SPARSE_SETS))  # deg 2
        xs1 = np.flatnonzero(Rn[r1, x0])
        if len(xs1) == 0:
            continue
        x1 = int(xs1[rng.integers(0, len(xs1))])
        r2 = int(rng.choice(SPARSE_SETS))  # deg 2
        xs2 = np.flatnonzero(Rn[r2, x1])
        if len(xs2) == 0:
            continue
        x2 = int(xs2[rng.integers(0, len(xs2))])
        # Triangle closing edge (x0, x2): prefer ball_1/ball_2 if true, else dense order/class
        if Rn[22, x0, x2]:
            r3_edge = (0, 2, 22)
        elif Rn[23, x0, x2]:
            r3_edge = (0, 2, 23)
        else:
            db = _pick_dense_binary(rng, Rn, x0, x2)
            if db is None:
                continue
            r3_edge = (0, 2, db[1]) if db[0] == 0 else (2, 0, db[1])
        # Anchor x0 with ball_1 (deg 11) + dense filters on x0, x1, x2
        a0s = np.flatnonzero(Rn[22, :, x0])
        a0 = int(a0s[rng.integers(0, len(a0s))])
        unary = [(0, 22, True, a0)]
        if rng.random() < 0.5:
            a2s = np.flatnonzero(Rn[23, :, x2])
            unary.append((2, 23, True, int(a2s[rng.integers(0, len(a2s))])))
        for v, xv in ((0, x0), (1, x1), (2, x2)):
            for r, is_f, a in _pick_dense_unary(rng, Rn, xv, k=1):
                unary.append((v, r, is_f, a))
        binary = [(0, 1, r1), (1, 2, r2), r3_edge]
        q = _shuffle_query(rng, {'n_vars': 3, 'unary': unary, 'binary': binary, 'family': 'Q2_cycle3', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1, x2], Rn)
        fams['Q2_cycle3'].append(q)

    # Q3: 4-var cyclic diamond + dense cross-chord (two-ended sparse anchors: ball_1 on x0, ball_1 on x2)
    while len(fams['Q3_diamond4']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r1 = int(rng.choice(SPARSE_SETS))
        xs1 = np.flatnonzero(Rn[r1, x0])
        if len(xs1) == 0:
            continue
        x1 = int(xs1[rng.integers(0, len(xs1))])
        r3 = int(rng.choice(SPARSE_SETS))
        xs3 = np.flatnonzero(Rn[r3, x1])
        if len(xs3) == 0:
            continue
        x3 = int(xs3[rng.integers(0, len(xs3))])
        # x2 linked to x3 via sparse set converse or ball_1, and anchored via ball_1
        r4 = int(rng.choice(SPARSE_SETS + (22,)))
        xs2 = np.flatnonzero(Rn[r4, :, x3])
        if len(xs2) == 0:
            continue
        x2 = int(xs2[rng.integers(0, len(xs2))])
        # Closing edge between x0 and x2
        if Rn[22, x0, x2]:
            e02 = (0, 2, 22)
        elif Rn[23, x0, x2]:
            e02 = (0, 2, 23)
        else:
            db02 = _pick_dense_binary(rng, Rn, x0, x2)
            if db02 is None:
                continue
            e02 = (0, 2, db02[1]) if db02[0] == 0 else (2, 0, db02[1])
        db12 = _pick_dense_binary(rng, Rn, x1, x2)
        if db12 is None:
            continue
        e12 = (1, 2, db12[1]) if db12[0] == 0 else (2, 1, db12[1])
        # Sparse ball_1 anchors on x0 and x2 + dense unary on x0, x1, x2, x3
        a0s = np.flatnonzero(Rn[22, :, x0])
        a2s = np.flatnonzero(Rn[22, :, x2])
        unary = [
            (0, 22, True, int(a0s[rng.integers(0, len(a0s))])),
            (2, 22, True, int(a2s[rng.integers(0, len(a2s))])),
        ]
        for v, xv in ((0, x0), (1, x1), (2, x2), (3, x3)):
            for r, is_f, a in _pick_dense_unary(rng, Rn, xv, k=1):
                unary.append((v, r, is_f, a))
        binary = [(0, 1, r1), (1, 3, r3), (2, 3, r4), e02, e12]
        q = _shuffle_query(rng, {'n_vars': 4, 'unary': unary, 'binary': binary, 'family': 'Q3_diamond4', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1, x2, x3], Rn)
        fams['Q3_diamond4'].append(q)

    # Q4: 3-var converse-anchored chain (x0 has ONLY dense unary; x2 has converse sparse anchor R(x2, a))
    while len(fams['Q4_rev3']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r1 = int(rng.choice(SPARSE_ALL))
        xs1 = np.flatnonzero(Rn[r1, x0])
        if len(xs1) == 0:
            continue
        x1 = int(xs1[rng.integers(0, len(xs1))])
        r2 = int(rng.choice(SPARSE_ALL))
        xs2 = np.flatnonzero(Rn[r2, x1])
        if len(xs2) == 0:
            continue
        x2 = int(xs2[rng.integers(0, len(xs2))])
        r_anc = int(rng.choice(PERM_ALL + (22,)))
        a2s = np.flatnonzero(Rn[r_anc, x2, :])
        if len(a2s) == 0:
            continue
        a2 = int(a2s[rng.integers(0, len(a2s))])
        unary = [(2, r_anc, False, a2)]  # Converse anchor! Requires M^T from a2
        for r, is_f, a in _pick_dense_unary(rng, Rn, x0, k=2):
            unary.append((0, r, is_f, a))
        for r, is_f, a in _pick_dense_unary(rng, Rn, x1, k=1):
            unary.append((1, r, is_f, a))
        binary = [(0, 1, r1), (1, 2, r2)]
        db02 = _pick_dense_binary(rng, Rn, x0, x2)
        if db02 is not None:
            binary.append((0, 2, db02[1]) if db02[0] == 0 else (2, 0, db02[1]))
        q = _shuffle_query(rng, {'n_vars': 3, 'unary': unary, 'binary': binary, 'family': 'Q4_rev3', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1, x2], Rn)
        fams['Q4_rev3'].append(q)

    # Q5: Genuine UNSAT negative controls (verified 0 ground-truth solutions via oracle_mac)
    src_fams = ('Q1_conj2', 'Q2_cycle3', 'Q3_diamond4', 'Q4_rev3')
    attempts = 0
    while len(fams['Q5_unsat']) < n_per_fam and attempts < n_per_fam * 40:
        attempts += 1
        base = fams[src_fams[len(fams['Q5_unsat']) % len(src_fams)]][attempts % n_per_fam]
        unary = list(base['unary'])
        binary = list(base['binary'])
        # Perturb one constraint: either add a conflicting sparse/class anchor or replace an anchor
        mode = attempts % 3
        if mode == 0:
            # Replace a sparse unary anchor with a random node
            sp_idxs = [i for i, (_, r, _, _) in enumerate(unary) if r not in DENSE_RELS]
            if not sp_idxs:
                continue
            ii = sp_idxs[0]
            v, r, is_f, a = unary[ii]
            unary[ii] = (v, r, is_f, int((a + rng.integers(1, N)) % N))
        elif mode == 1:
            # Add a contradicting sparse anchor on var 0 (random node via perm map)
            r_c = int(rng.choice(PERM_MAPS))
            unary.append((0, r_c, True, int(rng.integers(0, N))))
        else:
            # Replace a binary sparse relation with a different perm map
            sp_b = [i for i, (_, _, r) in enumerate(binary) if r not in DENSE_RELS]
            if not sp_b:
                continue
            ii = sp_b[0]
            u, v, r = binary[ii]
            r_new = int(rng.choice([x for x in PERM_MAPS if x != r]))
            binary[ii] = (u, v, r_new)
        q = _shuffle_query(rng, {'n_vars': base['n_vars'], 'unary': unary, 'binary': binary,
                                 'family': 'Q5_unsat', 'is_sat': False})
        res = solve_csp_mac(q, gt_oracle, selective=True, use_pointwise=True, allow_split=True, max_nodes=256)
        if not res['sat'] and not res['truncated']:
            fams['Q5_unsat'].append(q)
    assert len(fams['Q5_unsat']) == n_per_fam, f'Only generated {len(fams["Q5_unsat"])} UNSAT queries'
    return fams


def generate_part2_queries(Rn, gt_oracle, seed, n_per_fam):
    """Generates 4 multi-variable CSP query families over the 12 learnable f=0.05 relations
    (perm 0-3,12,17; class 20-21; ball 22-23; order 24-25), including UNSAT negative controls."""
    rng = np.random.default_rng(seed * 100 + 42)
    fams = {'F1_perm_conj2': [], 'F2_mixed_cycle3': [], 'F3_chain4_noisy': [], 'F4_unsat_f05': []}

    # F1: 2-var conjunctive over noisy perm + order/class (3 perm constraints + 2 dense)
    while len(fams['F1_perm_conj2']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r_a0 = int(rng.choice(PERM_ALL))
        a0s = np.flatnonzero(Rn[r_a0, :, x0])
        a0 = int(a0s[rng.integers(0, len(a0s))])
        r_bin = int(rng.choice(PERM_ALL))
        x1s = np.flatnonzero(Rn[r_bin, x0, :])
        x1 = int(x1s[rng.integers(0, len(x1s))])
        r_a1 = int(rng.choice(PERM_ALL))
        a1s = np.flatnonzero(Rn[r_a1, x1, :])
        a1 = int(a1s[rng.integers(0, len(a1s))])
        unary = [(0, r_a0, True, a0), (1, r_a1, False, a1)]
        for v, xv in ((0, x0), (1, x1)):
            for r, is_f, a in _pick_dense_unary(rng, Rn, xv, k=1):
                unary.append((v, r, is_f, a))
        binary = [(0, 1, r_bin)]
        db = _pick_dense_binary(rng, Rn, x0, x1)
        if db is not None:
            binary.append((0, 1, db[1]) if db[0] == 0 else (1, 0, db[1]))
        q = _shuffle_query(rng, {'n_vars': 2, 'unary': unary, 'binary': binary,
                                 'family': 'F1_perm_conj2', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1], Rn)
        fams['F1_perm_conj2'].append(q)

    # F2: 3-var cyclic CSP mixing ball_1 + noisy perm + order/class
    while len(fams['F2_mixed_cycle3']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r1 = int(rng.choice(PERM_ALL))
        x1s = np.flatnonzero(Rn[r1, x0, :])
        x1 = int(x1s[rng.integers(0, len(x1s))])
        r2 = int(rng.choice(PERM_ALL))
        x2s = np.flatnonzero(Rn[r2, x1, :])
        x2 = int(x2s[rng.integers(0, len(x2s))])
        # Anchor x0 with ball_1 (100% recall) AND perm, x2 with converse perm
        b0s = np.flatnonzero(Rn[22, :, x0])
        b0 = int(b0s[rng.integers(0, len(b0s))])
        r_a0 = int(rng.choice(PERM_ALL))
        a0s = np.flatnonzero(Rn[r_a0, :, x0])
        a0 = int(a0s[rng.integers(0, len(a0s))])
        r_a2 = int(rng.choice(PERM_ALL))
        a2s = np.flatnonzero(Rn[r_a2, x2, :])
        a2 = int(a2s[rng.integers(0, len(a2s))])
        unary = [(0, 22, True, b0), (0, r_a0, True, a0), (2, r_a2, False, a2)]
        for v, xv in ((0, x0), (1, x1), (2, x2)):
            for r, is_f, a in _pick_dense_unary(rng, Rn, xv, k=1):
                unary.append((v, r, is_f, a))
        db02 = _pick_dense_binary(rng, Rn, x0, x2)
        if db02 is None:
            continue
        e02 = (0, 2, db02[1]) if db02[0] == 0 else (2, 0, db02[1])
        binary = [(0, 1, r1), (1, 2, r2), e02]
        q = _shuffle_query(rng, {'n_vars': 3, 'unary': unary, 'binary': binary,
                                 'family': 'F2_mixed_cycle3', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1, x2], Rn)
        fams['F2_mixed_cycle3'].append(q)

    # F3: 4-var noisy perm + ball + dense chain/cycle (5 perm constraints + ball + dense)
    while len(fams['F3_chain4_noisy']) < n_per_fam:
        x0 = int(rng.integers(0, N))
        r1 = int(rng.choice(PERM_ALL))
        x1 = int(np.flatnonzero(Rn[r1, x0])[0 if Rn[r1, x0].sum() == 1 else rng.integers(0, int(Rn[r1, x0].sum()))])
        r2 = int(rng.choice(PERM_ALL))
        x2s = np.flatnonzero(Rn[r2, x1])
        x2 = int(x2s[rng.integers(0, len(x2s))])
        r3 = int(rng.choice(PERM_ALL))
        x3s = np.flatnonzero(Rn[r3, x2])
        x3 = int(x3s[rng.integers(0, len(x3s))])
        # Unary: ball_1 + perm on x0, perm on x3, dense on x1, x2, x3
        b0s = np.flatnonzero(Rn[22, :, x0])
        b0 = int(b0s[rng.integers(0, len(b0s))])
        r_a0 = int(rng.choice(PERM_ALL))
        a0s = np.flatnonzero(Rn[r_a0, :, x0])
        a0 = int(a0s[rng.integers(0, len(a0s))])
        r_a3 = int(rng.choice(PERM_ALL))
        a3s = np.flatnonzero(Rn[r_a3, x3, :])
        a3 = int(a3s[rng.integers(0, len(a3s))])
        unary = [(0, 22, True, b0), (0, r_a0, True, a0), (3, r_a3, False, a3)]
        for v, xv in ((1, x1), (2, x2), (3, x3)):
            for r, is_f, a in _pick_dense_unary(rng, Rn, xv, k=1):
                unary.append((v, r, is_f, a))
        db02 = _pick_dense_binary(rng, Rn, x0, x2)
        db13 = _pick_dense_binary(rng, Rn, x1, x3)
        if db02 is None or db13 is None:
            continue
        binary = [
            (0, 1, r1), (1, 2, r2), (2, 3, r3),
            (0, 2, db02[1]) if db02[0] == 0 else (2, 0, db02[1]),
            (1, 3, db13[1]) if db13[0] == 0 else (3, 1, db13[1]),
        ]
        q = _shuffle_query(rng, {'n_vars': 4, 'unary': unary, 'binary': binary,
                                 'family': 'F3_chain4_noisy', 'is_sat': True})
        assert verify_assignment_gt(q, [x0, x1, x2, x3], Rn)
        fams['F3_chain4_noisy'].append(q)

    # F4: Genuine UNSAT negative controls at f = 0.05 (contradict one constraint; verified 0 GT solutions)
    src_fams = ('F1_perm_conj2', 'F2_mixed_cycle3', 'F3_chain4_noisy')
    attempts = 0
    while len(fams['F4_unsat_f05']) < n_per_fam and attempts < n_per_fam * 40:
        attempts += 1
        base = fams[src_fams[len(fams['F4_unsat_f05']) % len(src_fams)]][attempts % n_per_fam]
        unary = list(base['unary'])
        binary = list(base['binary'])
        mode = attempts % 3
        if mode == 0:
            # Flip a perm unary anchor to a random different node
            p_idxs = [i for i, (_, r, _, _) in enumerate(unary) if r in PERM_ALL]
            if not p_idxs:
                continue
            ii = p_idxs[0]
            v, r, is_f, a = unary[ii]
            unary[ii] = (v, r, is_f, int((a + rng.integers(1, N)) % N))
        elif mode == 1:
            # Replace a class unary constraint with an opposite-class node (strong contradiction!)
            c_idxs = [i for i, (_, r, _, _) in enumerate(unary) if r in CLASS_RELS]
            if c_idxs:
                ii = c_idxs[0]
                v, r, is_f, a = unary[ii]
                opp = np.flatnonzero(~Rn[r, a, :]) if is_f else np.flatnonzero(~Rn[r, :, a])
                if len(opp) > 0:
                    unary[ii] = (v, r, is_f, int(opp[rng.integers(0, len(opp))]))
            else:
                r_c = int(rng.choice(PERM_MAPS))
                unary.append((0, r_c, True, int(rng.integers(0, N))))
        else:
            # Swap a binary perm relation to a different perm map
            p_b = [i for i, (_, _, r) in enumerate(binary) if r in PERM_ALL]
            if not p_b:
                continue
            ii = p_b[0]
            u, v, r = binary[ii]
            r_new = int(rng.choice([x for x in PERM_MAPS if x != r]))
            binary[ii] = (u, v, r_new)
        q = _shuffle_query(rng, {'n_vars': base['n_vars'], 'unary': unary, 'binary': binary,
                                 'family': 'F4_unsat_f05', 'is_sat': False})
        res = solve_csp_mac(q, gt_oracle, selective=True, use_pointwise=True, allow_split=True, max_nodes=256)
        if not res['sat'] and not res['truncated']:
            fams['F4_unsat_f05'].append(q)
    assert len(fams['F4_unsat_f05']) == n_per_fam, f'Only generated {len(fams["F4_unsat_f05"])} f05 UNSAT queries'
    return fams


# ---------------------------------------------------------------- Part 3: Working-memory slate saturation

def bool_square_closure(A_bool, max_steps=None):
    """Exact reflexive-transitive closure via parallel Boolean matrix squaring.
    Returns (closure_bool, steps_used, logical_bit_ops, packed_u64_word_ops)."""
    m = A_bool.shape[0]
    if max_steps is None:
        max_steps = max(1, int(math.ceil(math.log2(max(m, 2)))))
    R = A_bool.copy()
    np.fill_diagonal(R, True)
    words = (m + 63) // 64
    steps = 0
    for _ in range(max_steps):
        # Boolean matrix multiply via uint32/float matmul or packed bit ops
        nxt = (R.astype(np.uint32) @ R.astype(np.uint32)) > 0
        steps += 1
        if np.array_equal(nxt, R):
            break
        R = nxt
    logical_bit_ops = steps * (m ** 3)
    packed_word_ops = steps * (m * m * words)
    return R, steps, logical_bit_ops, packed_word_ops


def bool_square_closure_packed(A_bool, max_steps=None):
    """Bit-packed uint64 parallel Boolean squaring (for accurate CPU wall-time benchmark)."""
    m = A_bool.shape[0]
    if max_steps is None:
        max_steps = max(1, int(math.ceil(math.log2(max(m, 2)))))
    R = A_bool.copy()
    np.fill_diagonal(R, True)
    # Use numpy packbits / matmul on uint8->uint32 (fast BLAS/SIMD) and return steps
    steps = 0
    for _ in range(max_steps):
        Rf = R.astype(np.float32)
        nxt = (Rf @ Rf) > 0.5
        steps += 1
        if np.array_equal(nxt, R):
            break
        R = nxt
    return R, steps


def seed_slate_bfs(adj_fwd, adj_bwd, a, b, m, bidir=True, checks_fwd=None, checks_bwd=None):
    """Seeds an m-entity working-memory slate around query (a, b) via forward-only or
    bidirectional B2-inter BFS. Returns (sorted_slate_list, bfs_checks, bfs_expansions)."""
    checks = 0
    expansions = 0
    if not bidir or b is None:
        seen = {a}
        order = [a]
        q = deque([a])
        while q and len(order) < m:
            u = q.popleft()
            expansions += 1
            if checks_fwd is not None:
                checks += int(checks_fwd[u])
            for v in adj_fwd[u]:
                v = int(v)
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    if len(order) >= m:
                        break
                    q.append(v)
        if b is not None and b not in seen:
            if len(order) >= m:
                order[-1] = b
            else:
                order.append(b)
        return sorted(set(order)), checks, expansions

    # Bidirectional slate seeding: alternate expanding smaller frontier from a (M) and b (M^T)
    seen = {a, b}
    order = [a, b] if a != b else [a]
    qf = deque([a])
    qb = deque([b])
    while (qf or qb) and len(order) < m:
        use_f = bool(qf) and (not qb or len(qf) <= len(qb))
        if use_f:
            u = qf.popleft()
            expansions += 1
            if checks_fwd is not None:
                checks += int(checks_fwd[u])
            for v in adj_fwd[u]:
                v = int(v)
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    if len(order) >= m:
                        break
                    qf.append(v)
        else:
            u = qb.popleft()
            expansions += 1
            if checks_bwd is not None:
                checks += int(checks_bwd[u])
            for v in adj_bwd[u]:
                v = int(v)
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    if len(order) >= m:
                        break
                    qb.append(v)
    return sorted(order), checks, expansions


def full_reach_bfs(adj_fwd, start, max_depth=64):
    """Exact semi-naive BFS from `start`; returns (dist_dict, edge_checks_sum)."""
    dist = {start: 0}
    q = deque([start])
    expansions = 0
    while q:
        u = q.popleft()
        du = dist[u]
        if du >= max_depth:
            continue
        expansions += 1
        for v in adj_fwd[u]:
            v = int(v)
            if v not in dist:
                dist[v] = du + 1
                q.append(v)
    return dist, expansions


def bidir_reach_check(adj_fwd, adj_bwd, a, b, max_depth=12, checks_fwd=None, checks_bwd=None):
    """Single-pair Pohl bidirectional BFS reachability baseline for honest break-even comparison."""
    if a == b:
        return True, 0, 0
    df = {a: 0}
    db = {b: 0}
    ff = {a}
    fb = {b}
    checks = 0
    expansions = 0
    for _ in range(max_depth):
        if not ff or not fb:
            return False, checks, expansions
        if len(ff) <= len(fb):
            nf = set()
            for u in ff:
                expansions += 1
                if checks_fwd is not None:
                    checks += int(checks_fwd[u])
                for v in adj_fwd[u]:
                    v = int(v)
                    if v in db:
                        return True, checks, expansions
                    if v not in df:
                        df[v] = df[u] + 1
                        nf.add(v)
            ff = nf
        else:
            nb = set()
            for u in fb:
                expansions += 1
                if checks_bwd is not None:
                    checks += int(checks_bwd[u])
                for v in adj_bwd[u]:
                    v = int(v)
                    if v in df:
                        return True, checks, expansions
                    if v not in db:
                        db[v] = db[u] + 1
                        nb.add(v)
            fb = nb
    return False, checks, expansions


def eval_part3_slates(pack08, pack05, seed):
    """Evaluates working-memory slate saturation (m in {16, 32, 64}) across S1, S2, S3."""
    t0, c0 = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed * 100 + 43)
    Rn = pack08['Rn']
    pf08 = pack08['pred_fwd'].numpy()
    pb08 = pack08['pred_bwd'].numpy()
    cf08 = pack08['v3m_fwd']['b2_lpm'].numpy().sum(2)
    cb08 = pack08['v3m_bwd']['b2_lpm'].numpy().sum(2)

    # Full-graph N=1024 squaring cost reference (for k = 6 steps covering depth 64)
    full_k_ref = 6
    full_bit_ops_ref = full_k_ref * (N ** 3)
    full_word_ops_ref = full_k_ref * (N * N * (N // 64))

    # --- S1: Single-relation orbit closure (r in {0, 2, 3, 4, 5, 8, 9}) ---
    s1_rels = (0, 2, 3, 4, 5, 8, 9)
    adj_f_gt = {r: [np.flatnonzero(Rn[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}
    adj_f_08 = {r: [np.flatnonzero(pf08[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}
    adj_b_08 = {r: [np.flatnonzero(pb08[r, u]) for u in range(N)] for r in s1_rels + (12, 17, 22, 1)}

    s1_queries = []
    for _ in range(N_Q_S1):
        r = int(rng.choice(s1_rels))
        a = int(rng.integers(0, N))
        gt_dist, _ = full_reach_bfs(adj_f_gt[r], a, max_depth=64)
        s1_queries.append((r, a, set(gt_dist.keys()), max(gt_dist.values())))

    s1_results = {}
    for m in SLATE_SIZES:
        recs, precs, exacts, depths, bit_ops_l, word_ops_l, bfs_chk_l = [], [], [], [], [], [], []
        for r, a, gt_reach, gt_d in s1_queries:
            slate, bchk, _ = seed_slate_bfs(adj_f_08[r], adj_b_08[r], a, None, m, bidir=False,
                                            checks_fwd=cf08[r], checks_bwd=cb08[r])
            idx_a = slate.index(a)
            sub_A = pf08[r][np.ix_(slate, slate)]
            clos, steps, bops, wops = bool_square_closure(sub_A)
            pred_reach = {slate[j] for j in range(len(slate)) if clos[idx_a, j]}
            tp = len(pred_reach & gt_reach)
            recs.append(tp / len(gt_reach))
            precs.append(tp / max(len(pred_reach), 1))
            exacts.append(1.0 if pred_reach == gt_reach else 0.0)
            depths.append(steps)
            bit_ops_l.append(bops)
            word_ops_l.append(wops)
            bfs_chk_l.append(bchk)
        # Also report actual full-graph closure bit ops for the same max_depth
        s1_results[f'm{m}'] = {
            'm': m,
            'mean_gt_orbit_size': float(np.mean([len(x[2]) for x in s1_queries])),
            'mean_gt_depth': float(np.mean([x[3] for x in s1_queries])),
            'recall': float(np.mean(recs)),
            'precision': float(np.mean(precs)),
            'exact_orbit_rate': float(np.mean(exacts)),
            'mean_squaring_steps': float(np.mean(depths)),
            'mean_bit_ops': float(np.mean(bit_ops_l)),
            'bit_op_speedup_vs_N1024': float(full_bit_ops_ref / max(np.mean(bit_ops_l), 1.0)),
            'mean_word_ops': float(np.mean(word_ops_l)),
            'word_op_speedup_vs_N1024': float(full_word_ops_ref / max(np.mean(word_ops_l), 1.0)),
            'mean_seed_b2_checks': float(np.mean(bfs_chk_l)),
        }

    # --- S2: Bridge-dependent reachability on expanding graphs (r12, r17, r22) at d in {2, 4, 6, 8} ---
    s2_graphs = [('perm_set_r12', 12), ('perm_set_r17', 17), ('ball1_r22', 22)]
    s2_depths = (2, 4, 6, 8)
    s2_results = {}
    for gname, r in s2_graphs:
        g_out = {}
        # Precompute exact reachability samples by shortest-path distance
        for d_target in s2_depths:
            pairs = []
            tries = 0
            while len(pairs) < N_Q_S2 and tries < N_Q_S2 * 30:
                tries += 1
                a = int(rng.integers(0, N))
                dist, _ = full_reach_bfs(adj_f_gt[r], a, max_depth=d_target)
                at_d = [u for u, du in dist.items() if du == d_target]
                if at_d:
                    b = int(at_d[rng.integers(0, len(at_d))])
                    pairs.append((a, b))
            # Honest baseline: single-pair Pohl bidirectional BFS
            bfs_hits, bfs_chks, bfs_exps = [], [], []
            for a, b in pairs:
                hit, chk, exp = bidir_reach_check(adj_f_08[r], adj_b_08[r], a, b, max_depth=d_target + 2,
                                                  checks_fwd=cf08[r], checks_bwd=cb08[r])
                bfs_hits.append(1.0 if hit else 0.0)
                bfs_chks.append(chk)
                bfs_exps.append(exp)

            d_out = {
                'n_pairs': len(pairs),
                'bidir_bfs_baseline': {
                    'recall': float(np.mean(bfs_hits)) if bfs_hits else None,
                    'mean_b2_checks': float(np.mean(bfs_chks)) if bfs_chks else None,
                    'mean_expansions': float(np.mean(bfs_exps)) if bfs_exps else None,
                },
            }
            for mode in ('one_sided', 'bidir_seeded'):
                bidir_flag = (mode == 'bidir_seeded')
                m_dict = {}
                for m in SLATE_SIZES:
                    hits, bops_l, wops_l, seed_chks, steps_l = [], [], [], [], []
                    for a, b in pairs:
                        slate, schk, _ = seed_slate_bfs(adj_f_08[r], adj_b_08[r], a, b, m, bidir=bidir_flag,
                                                        checks_fwd=cf08[r], checks_bwd=cb08[r])
                        ia, ib = slate.index(a), slate.index(b)
                        sub_A = pf08[r][np.ix_(slate, slate)]
                        clos, steps, bops, wops = bool_square_closure(sub_A)
                        hits.append(1.0 if clos[ia, ib] else 0.0)
                        bops_l.append(bops)
                        wops_l.append(wops)
                        seed_chks.append(schk)
                        steps_l.append(steps)
                    m_dict[f'm{m}'] = {
                        'recall': float(np.mean(hits)) if hits else None,
                        'mean_steps': float(np.mean(steps_l)) if steps_l else None,
                        'mean_bit_ops': float(np.mean(bops_l)) if bops_l else None,
                        'bit_op_speedup_vs_N1024': float(full_bit_ops_ref / max(np.mean(bops_l), 1.0)) if bops_l else None,
                        'mean_seed_b2_checks': float(np.mean(seed_chks)) if seed_chks else None,
                        'slate_populate_pw_checks': int(m * m),
                    }
                d_out[mode] = m_dict
            g_out[f'd{d_target}'] = d_out
        s2_results[gname] = g_out

    # --- S3: Simultaneous multi-relation Horn / triangular saturation on m x m slate (f=0.8 & f=0.05) ---
    # Bundle: r0 (perm map), r1 (perm map), r20 (class), r24 (order)
    # Full-graph ground-truth derived targets:
    #   H1: (r0 U r1)*  (union closure up to depth 8)
    #   H2: r0 ; r1     (2-hop composition)
    #   H3: r24 ; r24 <= r24 (order transitivity check)
    #   H4: r20 ; r20 <= r20 (class transitivity check)
    gt_union_01 = Rn[0] | Rn[1]
    gt_union_star, _, _, _ = bool_square_closure(gt_union_01, max_steps=3)  # depth 8
    gt_comp_01 = (Rn[0].astype(np.uint32) @ Rn[1].astype(np.uint32)) > 0

    s3_results = {}
    for tag, pack in (('f0.8', pack08), ('f0.05', pack05)):
        pf = pack['pred_fwd'].numpy()
        pb = pack['pred_bwd'].numpy()
        cf = pack['v3m_fwd']['b2_lpm'].numpy().sum(2)
        cb = pack['v3m_bwd']['b2_lpm'].numpy().sum(2)
        u_pred = pf[0] | pf[1]
        u_adj_f = [np.flatnonzero(u_pred[u]) for u in range(N)]
        u_adj_b = [np.flatnonzero((pb[0] | pb[1])[u]) for u in range(N)]
        # Seed queries around random pairs connected within 4 hops of r0 U r1
        u_gt_adj = [np.flatnonzero(gt_union_01[u]) for u in range(N)]
        s3_pairs = []
        tries = 0
        while len(s3_pairs) < N_Q_S3 and tries < N_Q_S3 * 20:
            tries += 1
            a = int(rng.integers(0, N))
            dist, _ = full_reach_bfs(u_gt_adj, a, max_depth=4)
            at_d = [u for u, du in dist.items() if du in (3, 4)]
            if at_d:
                s3_pairs.append((a, int(at_d[rng.integers(0, len(at_d))])))
        tag_out = {}
        for m in SLATE_SIZES:
            u_rec, u_prec, c01_rec, c01_prec, ord_viol, cls_viol = [], [], [], [], [], []
            for a, b in s3_pairs:
                slate, _, _ = seed_slate_bfs(u_adj_f, u_adj_b, a, b, m, bidir=True,
                                             checks_fwd=cf[0] + cf[1], checks_bwd=cb[0] + cb[1])
                ix = np.ix_(slate, slate)
                A0, A1, Acls, Aord = pf[0][ix], pf[1][ix], pf[20][ix], pf[24][ix]
                # Parallel saturation on slate
                U_clos, _, _, _ = bool_square_closure(A0 | A1, max_steps=3)
                C01 = (A0.astype(np.uint32) @ A1.astype(np.uint32)) > 0
                # Transitivity violation rates on the slate
                ord_sq = (Aord.astype(np.uint32) @ Aord.astype(np.uint32)) > 0
                cls_sq = (Acls.astype(np.uint32) @ Acls.astype(np.uint32)) > 0
                ord_v = float((ord_sq & ~Aord).sum() / max(ord_sq.sum(), 1))
                cls_v = float((cls_sq & ~Acls).sum() / max(cls_sq.sum(), 1))
                ord_viol.append(ord_v)
                cls_viol.append(cls_v)
                # Compare slate-derived (r0 U r1)* and r0;r1 against full-graph GT restricted to slate pairs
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
                'order_transitivity_violation': float(np.mean(ord_viol)),
                'class_transitivity_violation': float(np.mean(cls_viol)),
                'pw_checks_4rels': int(4 * m * m),
                'pw_check_reduction_vs_full_N': float((4 * N * N) / (4 * m * m)),
            }
        s3_results[tag] = tag_out

    # --- CPU wall-time microbenchmark: parallel Boolean squaring m in {16, 32, 64} vs N = 1024 ---
    bench = {}
    for m_b in (16, 32, 64, 1024):
        sub = pf08[12][:m_b, :m_b].copy()
        # 1 warmup + 5 repeats (3 repeats for N=1024 so it stays fast)
        n_rep = 3 if m_b == 1024 else 20
        bool_square_closure_packed(sub, max_steps=6)
        times = []
        steps_used = 0
        for _ in range(n_rep):
            tb0 = time.perf_counter()
            _, steps_used = bool_square_closure_packed(sub, max_steps=6)
            times.append((time.perf_counter() - tb0) * 1000.0)
        bench[f'm{m_b}'] = {
            'm': m_b, 'repeats': n_rep, 'steps': steps_used,
            'median_ms': float(np.median(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
        }
    t_full = bench['m1024']['median_ms']
    for m_b in (16, 32, 64):
        bench[f'm{m_b}']['wall_speedup_vs_N1024'] = float(t_full / max(bench[f'm{m_b}']['median_ms'], 1e-9))

    return {
        'S1_single_orbit': s1_results,
        'S2_bridge_reach': s2_results,
        'S3_horn_sat': s3_results,
        'cpu_squaring_benchmark': bench,
        'wall_seconds': time.perf_counter() - t0,
        'cpu_seconds': time.process_time() - c0,
    }


# ---------------------------------------------------------------- Part 1 & Part 2 evaluation

def eval_part1(pack08, seed):
    t0, c0 = time.perf_counter(), time.process_time()
    Rn = pack08['Rn']
    gt_oracle = RelationOracle.from_ground_truth(Rn)
    v3_oracle = RelationOracle.from_pack(pack08, live=False)
    live_oracle = RelationOracle.from_pack(pack08, live=True)

    # Sanity-check exact pointwise CompiledView agreement against precomputed matrix
    pw_max_diff = 0.0
    for r in (0, 12, 20, 22, 24):
        src_s = [0, 7, 31, 100, 511]
        dst_s = [1, 15, 63, 255, 700, 1023]
        lg_live, _ = live_views3_pointwise(pack08['cv_fwd'], pack08['w'], r, src_s, dst_s)
        lg_pre = pack08['v3m_fwd']['l_lpm'][r].numpy()[np.ix_(src_s, dst_s)]
        pw_max_diff = max(pw_max_diff, float(np.max(np.abs(lg_live - lg_pre))))
    assert pw_max_diff < 1e-5, f'Pointwise CompiledView mismatch: {pw_max_diff}'

    fams = generate_part1_queries(Rn, gt_oracle, seed, N_Q_P1)
    arms = [
        ('naive_fifo_b2',            dict(selective=False, use_pointwise=False, allow_split=True)),
        ('selective_ac3_b2_only',    dict(selective=True,  use_pointwise=False, allow_split=True)),
        ('selective_ac3_pw_nosplit', dict(selective=True,  use_pointwise=True,  allow_split=False)),
        ('mac_selective',            dict(selective=True,  use_pointwise=True,  allow_split=True)),
    ]

    results = {}
    for fname, qs in fams.items():
        fam_out = {}
        is_sat_fam = (fname != 'Q5_unsat')
        for aname, kw in arms:
            valid_sols = 0
            false_sats = 0
            spurious_unsats = 0
            ac3_solved = 0
            ac3_stalled = 0
            splits_l, checks_l, pw_l, b2_l, dense_b2_l, truncs = [], [], [], [], [], 0
            for q in qs:
                res = solve_csp_mac(q, v3_oracle, **kw)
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
                        if verify_assignment_gt(q, res['assignment'], Rn):
                            valid_sols += 1
                        else:
                            false_sats += 1
                    elif res['sat'] is False:
                        spurious_unsats += 1
                else:
                    if res['sat'] is True:
                        false_sats += 1
                    elif res['sat'] is False:
                        valid_sols += 1  # correctly rejected UNSAT
            nq = len(qs)
            fam_out[aname] = {
                'n': nq,
                'exact_rate': valid_sols / nq,
                'false_sat_rate': false_sats / nq,
                'spurious_unsat_rate': spurious_unsats / nq,
                'ac3_solved_rate': ac3_solved / nq,
                'ac3_stalled_rate': ac3_stalled / nq,
                'mean_splits': float(np.mean(splits_l)),
                'mean_checks': float(np.mean(checks_l)),
                'median_checks': float(np.median(checks_l)),
                'mean_pw_calls': float(np.mean(pw_l)),
                'mean_b2_calls': float(np.mean(b2_l)),
                'mean_dense_b2_calls': float(np.mean(dense_b2_l)),
                'truncated': truncs,
            }
        # Speedup ratios vs naive_fifo_b2
        c_naive = fam_out['naive_fifo_b2']['mean_checks']
        c_sel_b2 = fam_out['selective_ac3_b2_only']['mean_checks']
        c_mac = fam_out['mac_selective']['mean_checks']
        fam_out['check_speedup_mac_vs_naive'] = float(c_naive / max(c_mac, 1e-9))
        fam_out['check_speedup_mac_vs_sel_b2'] = float(c_sel_b2 / max(c_mac, 1e-9))
        results[fname] = fam_out

    # Aggregate over all SAT families (Q1..Q4)
    sat_fams = ('Q1_conj2', 'Q2_cycle3', 'Q3_diamond4', 'Q4_rev3')
    agg = {}
    for aname, _ in arms:
        agg[aname] = {
            'exact_rate': float(np.mean([results[f][aname]['exact_rate'] for f in sat_fams])),
            'false_sat_rate': float(np.mean([results[f][aname]['false_sat_rate'] for f in sat_fams])),
            'spurious_unsat_rate': float(np.mean([results[f][aname]['spurious_unsat_rate'] for f in sat_fams])),
            'ac3_stalled_rate': float(np.mean([results[f][aname]['ac3_stalled_rate'] for f in sat_fams])),
            'mean_checks': float(np.mean([results[f][aname]['mean_checks'] for f in sat_fams])),
            'mean_dense_b2_calls': float(np.mean([results[f][aname]['mean_dense_b2_calls'] for f in sat_fams])),
        }
    agg['check_speedup_mac_vs_naive'] = float(agg['naive_fifo_b2']['mean_checks'] / max(agg['mac_selective']['mean_checks'], 1e-9))
    agg['check_speedup_mac_vs_sel_b2'] = float(agg['selective_ac3_b2_only']['mean_checks'] / max(agg['mac_selective']['mean_checks'], 1e-9))

    # Warmed-up live CompiledView + B2-inter + pointwise timing benchmark on 8 mixed queries (2 per SAT fam)
    bench_qs = [fams[f][i] for f in sat_fams for i in range(2)]
    # Verify 100% live vs precomputed agreement
    live_agree = 0
    for q in bench_qs:
        r_pre = solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True)
        r_liv = solve_csp_mac(q, live_oracle, selective=True, use_pointwise=True, allow_split=True)
        if r_pre['sat'] == r_liv['sat'] and r_pre['assignment'] == r_liv['assignment'] and r_pre['checks'] == r_liv['checks']:
            live_agree += 1
    assert live_agree == len(bench_qs), f'Live vs precomputed mismatch: {live_agree}/{len(bench_qs)}'

    # Warmup + 5 repeats for mac_selective and naive_fifo_b2 (live!)
    live_bench = {}
    for aname, kw in (('mac_selective', dict(selective=True, use_pointwise=True, allow_split=True)),
                      ('naive_fifo_b2', dict(selective=False, use_pointwise=False, allow_split=True))):
        for q in bench_qs[:2]:
            solve_csp_mac(q, live_oracle, **kw)
        n_rep = 3 if aname == 'naive_fifo_b2' else 5
        rep_ms = []
        tot_chk = 0
        for _ in range(n_rep):
            tb0 = time.perf_counter()
            tot_chk = 0
            for q in bench_qs:
                r = solve_csp_mac(q, live_oracle, **kw)
                tot_chk += r['checks']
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
        max(live_bench['mac_selective']['median_ms_per_query'], 1e-9)
    )

    return {
        'pw_max_abs_diff': pw_max_diff,
        'live_agreement': f'{live_agree}/{len(bench_qs)}',
        'by_family': results,
        'sat_aggregate': agg,
        'live_benchmark': live_bench,
        'wall_seconds': time.perf_counter() - t0,
        'cpu_seconds': time.process_time() - c0,
    }


def eval_part2(pack05, seed):
    t0, c0 = time.perf_counter(), time.process_time()
    Rn = pack05['Rn']
    gt_oracle = RelationOracle.from_ground_truth(Rn)
    v3_oracle = RelationOracle.from_pack(pack05, live=False)

    # Verify v3_margin_pos gate at frozen tau = 2.71 (explicit provenance noted in doc)
    sig05 = P.compute_relation_signals(pack05, None)
    mpos = sig05['margin_pos']
    trusted = [r for r in range(26) if mpos[r] >= TAU_V3_MARGIN_POS]
    gate_acc = sum(1 for r in range(26) if (r in trusted) == (r in LEARNABLE_F05)) / 26.0

    fams = generate_part2_queries(Rn, gt_oracle, seed, N_Q_P2)
    sat_fams = ('F1_perm_conj2', 'F2_mixed_cycle3', 'F3_chain4_noisy')

    # 1. Hard MAC (l > 0)
    hard_out = {}
    for fname, qs in fams.items():
        is_sat = (fname != 'F4_unsat_f05')
        valid, fsat, sunsat, chks, db2 = 0, 0, 0, [], []
        for q in qs:
            res = solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True, thresh=0.0)
            chks.append(res['checks'])
            db2.append(res['dense_b2_calls'])
            if is_sat:
                if res['sat'] and verify_assignment_gt(q, res['assignment'], Rn):
                    valid += 1
                elif res['sat']:
                    fsat += 1
                else:
                    sunsat += 1
            else:
                if res['sat']:
                    fsat += 1
                else:
                    valid += 1
        nq = len(qs)
        hard_out[fname] = {
            'n': nq, 'valid_rate': valid / nq, 'false_sat_rate': fsat / nq,
            'spurious_unsat_rate': sunsat / nq, 'mean_checks': float(np.mean(chks)),
            'mean_dense_b2_calls': float(np.mean(db2)),
        }

    # 2. Cheaper baseline: relaxed scalar threshold hard MAC (sweep tau_rel strictly on seed 520)
    rel_sweep = {}
    for tau_rel in (0.75, 1.25, 1.75, 2.25):
        sw_f = {}
        for fname, qs in fams.items():
            is_sat = (fname != 'F4_unsat_f05')
            valid, fsat, sunsat, chks = 0, 0, 0, []
            for q in qs:
                res = solve_csp_mac(q, v3_oracle, selective=True, use_pointwise=True, allow_split=True,
                                    thresh=-tau_rel)
                chks.append(res['checks'])
                if is_sat:
                    if res['sat'] and verify_assignment_gt(q, res['assignment'], Rn):
                        valid += 1
                    elif res['sat']:
                        fsat += 1
                    else:
                        sunsat += 1
                else:
                    if res['sat']:
                        fsat += 1
                    else:
                        valid += 1
            nq = len(qs)
            sw_f[fname] = {'valid_rate': valid / nq, 'false_sat_rate': fsat / nq,
                           'spurious_unsat_rate': sunsat / nq, 'mean_checks': float(np.mean(chks))}
        rel_sweep[f'neg_{tau_rel:.2f}'] = {
            'tau_rel': tau_rel,
            'sat_valid_mean': float(np.mean([sw_f[f]['valid_rate'] for f in sat_fams])),
            'sat_spurious_unsat_mean': float(np.mean([sw_f[f]['spurious_unsat_rate'] for f in sat_fams])),
            'sat_false_assign_mean': float(np.mean([sw_f[f]['false_sat_rate'] for f in sat_fams])),
            'unsat_false_sat': sw_f['F4_unsat_f05']['false_sat_rate'],
            'sat_mean_checks': float(np.mean([sw_f[f]['mean_checks'] for f in sat_fams])),
            'by_family': sw_f,
        }

    # 3. Soft min-sum log-odds BP (collect raw energies & assignments once, then sweep tau_unsat on seed 520)
    raw_bp = {}
    for fname, qs in fams.items():
        rows = []
        for q in qs:
            res = solve_csp_soft_bp(q, v3_oracle, tau_unsat=1e9, bp_iters=20, damping=0.5, decimate=True)
            rows.append({
                'dec_energy': res['energy'],
                'pure_energy': res['pure_energy'],
                'dec_valid_gt': verify_assignment_gt(q, res['raw_assignment'], Rn),
                'pure_valid_gt': verify_assignment_gt(q, res['pure_assignment'], Rn),
                'checks': res['checks'],
                'dense_b2_calls': res['dense_b2_calls'],
                'max_pool': max(res['pool_sizes']),
                'bp_iters': res['bp_iters'],
            })
        raw_bp[fname] = rows

    # Tau-free AUROC separating SAT vs UNSAT by -energy
    sat_e_dec = [-r['dec_energy'] for f in sat_fams for r in raw_bp[f]]
    unsat_e_dec = [-r['dec_energy'] for r in raw_bp['F4_unsat_f05']]
    sat_e_pure = [-r['pure_energy'] for f in sat_fams for r in raw_bp[f]]
    unsat_e_pure = [-r['pure_energy'] for r in raw_bp['F4_unsat_f05']]
    auroc_dec = P.binary_auroc(sat_e_dec + unsat_e_dec, [1] * len(sat_e_dec) + [0] * len(unsat_e_dec))
    auroc_pure = P.binary_auroc(sat_e_pure + unsat_e_pure, [1] * len(sat_e_pure) + [0] * len(unsat_e_pure))

    # Sweep tau_unsat on seed 520
    bp_sweep = {}
    for tau_u in (1.5, 2.5, 3.5, 4.5, 5.5, 7.0):
        for mode_name, e_key, v_key in (('soft_bp_pure', 'pure_energy', 'pure_valid_gt'),
                                        ('soft_bp_decimate', 'dec_energy', 'dec_valid_gt')):
            by_f = {}
            for fname, rows in raw_bp.items():
                is_sat = (fname != 'F4_unsat_f05')
                nq = len(rows)
                if is_sat:
                    valid = sum(1 for r in rows if r[e_key] <= tau_u and r[v_key])
                    fsat = sum(1 for r in rows if r[e_key] <= tau_u and not r[v_key])
                    sunsat = sum(1 for r in rows if r[e_key] > tau_u)
                else:
                    valid = sum(1 for r in rows if r[e_key] > tau_u)
                    fsat = sum(1 for r in rows if r[e_key] <= tau_u)
                    sunsat = 0
                by_f[fname] = {
                    'valid_rate': valid / nq, 'false_sat_rate': fsat / nq,
                    'spurious_unsat_rate': sunsat / nq,
                    'mean_checks': float(np.mean([r['checks'] for r in rows])),
                    'mean_max_pool': float(np.mean([r['max_pool'] for r in rows])),
                    'mean_bp_iters': float(np.mean([r['bp_iters'] for r in rows])),
                    'mean_dense_b2_calls': float(np.mean([r['dense_b2_calls'] for r in rows])),
                }
            bp_sweep[f'{mode_name}_tau{tau_u:.1f}'] = {
                'mode': mode_name, 'tau_unsat': tau_u,
                'sat_valid_mean': float(np.mean([by_f[f]['valid_rate'] for f in sat_fams])),
                'sat_spurious_unsat_mean': float(np.mean([by_f[f]['spurious_unsat_rate'] for f in sat_fams])),
                'sat_false_assign_mean': float(np.mean([by_f[f]['false_sat_rate'] for f in sat_fams])),
                'unsat_false_sat': by_f['F4_unsat_f05']['false_sat_rate'],
                'sat_mean_checks': float(np.mean([by_f[f]['mean_checks'] for f in sat_fams])),
                'sat_mean_max_pool': float(np.mean([by_f[f]['mean_max_pool'] for f in sat_fams])),
                'sat_mean_dense_b2_calls': float(np.mean([by_f[f]['mean_dense_b2_calls'] for f in sat_fams])),
                'by_family': by_f,
            }

    # Live CompiledView agreement check for soft_bp_decimate on 8 queries
    live_oracle05 = RelationOracle.from_pack(pack05, live=True)
    live_qs = [fams[f][i] for f in ('F1_perm_conj2', 'F2_mixed_cycle3', 'F3_chain4_noisy', 'F4_unsat_f05') for i in range(2)]
    live_agree = 0
    for q in live_qs:
        r_pre = solve_csp_soft_bp(q, v3_oracle, tau_unsat=4.5, decimate=True)
        r_liv = solve_csp_soft_bp(q, live_oracle05, tau_unsat=4.5, decimate=True)
        if r_pre['sat'] == r_liv['sat'] and r_pre['assignment'] == r_liv['assignment'] and abs(r_pre['energy'] - r_liv['energy']) < 1e-4:
            live_agree += 1
    assert live_agree == len(live_qs), f'Soft BP live mismatch: {live_agree}/{len(live_qs)}'

    # Energy quantiles for calibration transparency
    sat_es = [r['dec_energy'] for f in sat_fams for r in raw_bp[f]]
    unsat_es = [r['dec_energy'] for r in raw_bp['F4_unsat_f05']]
    energy_quantiles = {
        'sat_q50_q90_q95_q99': [float(np.quantile(sat_es, q)) for q in (0.5, 0.9, 0.95, 0.99)],
        'unsat_q01_q05_q10_q50': [float(np.quantile(unsat_es, q)) for q in (0.01, 0.05, 0.1, 0.5)],
    }

    return {
        'v3_margin_pos_gate_acc': gate_acc,
        'v3_margin_pos_trusted_count': len(trusted),
        'live_agreement': f'{live_agree}/{len(live_qs)}',
        'hard_mac_gated': {
            'sat_valid_mean': float(np.mean([hard_out[f]['valid_rate'] for f in sat_fams])),
            'sat_spurious_unsat_mean': float(np.mean([hard_out[f]['spurious_unsat_rate'] for f in sat_fams])),
            'sat_false_assign_mean': float(np.mean([hard_out[f]['false_sat_rate'] for f in sat_fams])),
            'unsat_false_sat': hard_out['F4_unsat_f05']['false_sat_rate'],
            'sat_mean_checks': float(np.mean([hard_out[f]['mean_checks'] for f in sat_fams])),
            'by_family': hard_out,
        },
        'relaxed_thresh_mac_sweep': rel_sweep,
        'soft_bp_sat_vs_unsat_auroc': {'decimate': auroc_dec, 'pure': auroc_pure},
        'soft_bp_energy_quantiles': energy_quantiles,
        'soft_bp_sweep': bp_sweep,
        'wall_seconds': time.perf_counter() - t0,
        'cpu_seconds': time.process_time() - c0,
    }


def main():
    torch.set_num_threads(1)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    print(f'=== Track 1c pilot (seed={SEED}, smoke={SMOKE}) ===', flush=True)

    pack08 = P.load_views3_pilot('0.8', SEED)
    pack05 = P.load_views3_pilot('0.05', SEED)
    print(f'Loaded seed-{SEED} checkpoints: f0.8={pack08["load_wall_seconds"]:.1f}s, f0.05={pack05["load_wall_seconds"]:.1f}s', flush=True)

    part1 = eval_part1(pack08, SEED)
    print(f'Part 1 (f=0.8 CSP AC-3/MAC) done in {part1["wall_seconds"]:.1f}s:', flush=True)
    agg1 = part1['sat_aggregate']
    print(f'  SAT exact: mac={agg1["mac_selective"]["exact_rate"]:.3f} ac3_nosplit={agg1["selective_ac3_pw_nosplit"]["exact_rate"]:.3f} '
          f'stalled={agg1["selective_ac3_pw_nosplit"]["ac3_stalled_rate"]:.3f} '
          f'UNSAT false_sat={part1["by_family"]["Q5_unsat"]["mac_selective"]["false_sat_rate"]:.3f}', flush=True)
    print(f'  SAT mean checks: naive={agg1["naive_fifo_b2"]["mean_checks"]:.1f} sel_b2={agg1["selective_ac3_b2_only"]["mean_checks"]:.1f} '
          f'mac={agg1["mac_selective"]["mean_checks"]:.1f} '
          f'(speedup {agg1["check_speedup_mac_vs_naive"]:.1f}x vs naive, {agg1["check_speedup_mac_vs_sel_b2"]:.1f}x vs sel_b2)', flush=True)
    print(f'  Live CPU benchmark: mac={part1["live_benchmark"]["mac_selective"]["median_ms_per_query"]:.2f} ms/q vs '
          f'naive={part1["live_benchmark"]["naive_fifo_b2"]["median_ms_per_query"]:.2f} ms/q '
          f'({part1["live_benchmark"]["live_wall_speedup_mac_vs_naive"]:.1f}x wall speedup, agreement {part1["live_agreement"]})', flush=True)

    part2 = eval_part2(pack05, SEED)
    print(f'Part 2 (f=0.05 FN fragility vs Soft BP) done in {part2["wall_seconds"]:.1f}s:', flush=True)
    hm = part2['hard_mac_gated']
    print(f'  hard_mac_gated: valid={hm["sat_valid_mean"]:.3f} spurious_UNSAT={hm["sat_spurious_unsat_mean"]:.3f} '
          f'UNSAT_false_sat={hm["unsat_false_sat"]:.3f} checks={hm["sat_mean_checks"]:.1f}', flush=True)
    print(f'  soft_bp AUROC (SAT vs UNSAT): dec={part2["soft_bp_sat_vs_unsat_auroc"]["decimate"]:.4f} '
          f'pure={part2["soft_bp_sat_vs_unsat_auroc"]["pure"]:.4f}', flush=True)
    for k, v in part2['relaxed_thresh_mac_sweep'].items():
        print(f'  relaxed_mac {k}: valid={v["sat_valid_mean"]:.3f} sUNSAT={v["sat_spurious_unsat_mean"]:.3f} '
              f'UNSAT_fsat={v["unsat_false_sat"]:.3f} checks={v["sat_mean_checks"]:.1f}', flush=True)
    for k, v in part2['soft_bp_sweep'].items():
        if k.startswith('soft_bp_decimate'):
            print(f'  {k}: valid={v["sat_valid_mean"]:.3f} sUNSAT={v["sat_spurious_unsat_mean"]:.3f} '
                  f'UNSAT_fsat={v["unsat_false_sat"]:.3f} checks={v["sat_mean_checks"]:.1f}', flush=True)

    part3 = eval_part3_slates(pack08, pack05, SEED)
    print(f'Part 3 (Working-memory slate saturation) done in {part3["wall_seconds"]:.1f}s:', flush=True)
    for m in SLATE_SIZES:
        s1 = part3['S1_single_orbit'][f'm{m}']
        b = part3['cpu_squaring_benchmark'][f'm{m}']
        print(f'  S1 m={m:2d}: rec={s1["recall"]:.3f} exact={s1["exact_orbit_rate"]:.3f} '
              f'bit_speedup={s1["bit_op_speedup_vs_N1024"]:.0f}x wall={b["median_ms"]:.3f}ms ({b["wall_speedup_vs_N1024"]:.0f}x vs N=1024)', flush=True)

    # Separate deterministic scientific JSON from nondeterministic runtime JSON
    def strip_timing(obj):
        if isinstance(obj, dict):
            return {k: strip_timing(v) for k, v in obj.items()
                    if k not in ('wall_seconds', 'cpu_seconds', 'live_benchmark', 'cpu_squaring_benchmark')}
        return obj

    sci = {
        'study': NAME, 'seed': SEED, 'smoke': SMOKE,
        'inputs': {
            'f0.8': {'file': pack08['ck_file'], 'sha256': pack08['ck_sha'], 'bytes': pack08['ck_bytes']},
            'f0.05': {'file': pack05['ck_file'], 'sha256': pack05['ck_sha'], 'bytes': pack05['ck_bytes']},
        },
        'sanity': {'f0.8': pack08['sanity'], 'f0.05': pack05['sanity']},
        'part1': strip_timing(part1),
        'part2': strip_timing(part2),
        'part3': strip_timing(part3),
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
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'numpy': np.__version__,
            'platform': platform.platform(),
            'cpu_threads': torch.get_num_threads(),
            'device': 'cpu',
            'dtype_params': 'float32',
            'dtype_readout': 'float64',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'load_f0.8_wall_seconds': pack08['load_wall_seconds'],
            'load_f0.8_cpu_seconds': pack08['load_cpu_seconds'],
            'load_f0.05_wall_seconds': pack05['load_wall_seconds'],
            'load_f0.05_cpu_seconds': pack05['load_cpu_seconds'],
            'part1_wall_seconds': part1['wall_seconds'],
            'part1_cpu_seconds': part1['cpu_seconds'],
            'part2_wall_seconds': part2['wall_seconds'],
            'part2_cpu_seconds': part2['cpu_seconds'],
            'part3_wall_seconds': part3['wall_seconds'],
            'part3_cpu_seconds': part3['cpu_seconds'],
            'peak_rss_kib': int(ru.ru_maxrss),
            'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None,
            'peak_cuda_reason': 'CPU-only zero-training evaluation',
        },
        'benchmarks': {
            'part1_live_compiled_view': part1['live_benchmark'],
            'part3_cpu_squaring': part3['cpu_squaring_benchmark'],
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s '
          f'peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
