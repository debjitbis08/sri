"""Track 1b World W1 (RoomsGrid-1024) generator and views3 trainer.

Generates a deterministic 32x32 = 1,024-entity multi-room grid world (P = 14 features:
[5-bit x, 5-bit y, 4 local NSEW passability bits], entity IDs randomly permuted per seed)
with:
  - 16 rooms (4x4 grid of 8x8 cells) connected by narrow doorways;
  - 4 deliberate "split rooms" bisected by internal walls (violating downward refinement
    for the same_room equivalence quotient while keeping the full 1,024-cell maze 100%
    strongly connected);
  - U-shaped dead-end trap corridors inside non-split rooms (trapping irrevocable hill-climb);
  - R = 14 relations:
      r0..r3  : north, south, east, west (partial functions blocked by walls)
      r4..r5  : diag_ne, diag_nw (open room interiors)
      r6..r7  : jump2_e, jump2_n (2-step open-axis hops; held out during d_hat training for Q2)
      r8      : same_room (16-class equivalence relation, deg=64; auto-discoverable)
      r9      : same_quadrant (4-class equivalence relation, deg=256)
      r10..11 : north_of, east_of (strict partial orders, deg ~ 496)
      r12..13 : 2 non-spatial distractor perm maps (deg=1)

Trains a standalone views3 (lin_0, nl_0, lin_1 with 3-way Fixed Share and exact-B2-inter
linPoE-mix) model on RoomsGrid-1024, asserting 0 B2-inter misses and reporting per-relation
untold F1.

Usage (GPU via /data/venvs/sri-cuda/bin/python, or CPU):
  NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_track1b_world --seeds 520 --fracs 0.8,0.20 --out-dir runs/memory-interface-v6-track1b-pilot/states
  .venv/bin/python -m experiments.memory_interface_v6_track1b_world --check-geometry 520
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import memory_interface_v6_checkpoint_diagnostics as CD
from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP

SW, MI, P5, V4, NS = SP.SW, SP.MI, SP.P5, SP.V4, SP.NS
N, K, H, D = 1024, SP.K, SP.H, SP.D
P_FEAT = 14
N_REL = 14

REL_NAMES = (
    'north', 'south', 'east', 'west',
    'diag_ne', 'diag_nw', 'jump2_e', 'jump2_n',
    'same_room', 'same_quadrant', 'north_of', 'east_of',
    'dist_perm0', 'dist_perm1',
)
SPATIAL_BASE_RELS = (0, 1, 2, 3, 4, 5)        # 6 base spatial relations (r6, r7 held out for Q2!)
SPATIAL_HELDOUT_RELS = (6, 7)                  # jump2_e, jump2_n
SPATIAL_ALL_RELS = (0, 1, 2, 3, 4, 5, 6, 7)


# ---------------------------------------------------------------- RoomsGrid-1024 generator

def build_rooms_grid(seed):
    """Deterministically constructs RoomsGrid-1024 for `seed`.
    Returns dict with R (14, 1024, 1024) bool tensor, z (1024, 14) float32 tensor,
    coords (1024, 2) int64 array, room_id (1024,) int64 array, split_rooms list[int],
    and verified graph-connectivity / diameter metadata."""
    rng = np.random.default_rng(seed * 1000 + 137)
    G = 32  # 32 x 32 grid = 1024 cells, 4 x 4 rooms of 8 x 8

    # Edge passability grids:
    #   pass_e[x, y] = True iff (x, y) <-> (x+1, y) is open (for x in 0..30)
    #   pass_n[x, y] = True iff (x, y) <-> (x, y+1) is open (for y in 0..30)
    pass_e = np.ones((G - 1, G), dtype=bool)
    pass_n = np.ones((G, G - 1), dtype=bool)

    # 1. Room boundary walls at x in {7, 15, 23} and y in {7, 15, 23}
    for bx in (7, 15, 23):
        pass_e[bx, :] = False
    for by in (7, 15, 23):
        pass_n[:, by] = False

    # 2. Pick 4 deliberate split rooms from the 4 interior + edge-adjacent rooms so every half has >= 2 exterior doors
    # Use the 4 central rooms (1,1), (1,2), (2,1), (2,2) — each borders 4 other rooms!
    split_coords = [(1, 1), (1, 2), (2, 1), (2, 2)]
    split_orient = [int(rng.integers(0, 2)) for _ in split_coords]  # 0 = vertical wall (E/W halves), 1 = horizontal wall (N/S halves)
    split_rooms = [rx * 4 + ry for rx, ry in split_coords]

    for (rx, ry), ori in zip(split_coords, split_orient):
        x0, y0 = rx * 8, ry * 8
        if ori == 0:
            # Vertical wall between x0+3 and x0+4 across entire room height y0..y0+7
            pass_e[x0 + 3, y0:y0 + 8] = False
        else:
            # Horizontal wall between y0+3 and y0+4 across entire room width x0..x0+7
            pass_n[x0:x0 + 8, y0 + 3] = False

    # 3. Open 1 narrow doorway on every adjacent room boundary
    #    (For split rooms, ensure each half gets doorway(s) on its exterior sides!)
    for rx in range(4):
        for ry in range(4):
            x0, y0 = rx * 8, ry * 8
            # East boundary to (rx+1, ry)
            if rx < 3:
                # If either adjacent room has a horizontal split (N/S halves), open 1 door in lower half AND 1 in upper half
                h_split = (((rx, ry) in split_coords and split_orient[split_coords.index((rx, ry))] == 1) or
                           ((rx + 1, ry) in split_coords and split_orient[split_coords.index((rx + 1, ry))] == 1))
                if h_split:
                    d1 = y0 + int(rng.integers(1, 3))
                    d2 = y0 + int(rng.integers(5, 7))
                    pass_e[x0 + 7, d1] = True
                    pass_e[x0 + 7, d2] = True
                else:
                    d = y0 + int(rng.integers(1, 7))
                    pass_e[x0 + 7, d] = True
            # North boundary to (rx, ry+1)
            if ry < 3:
                v_split = (((rx, ry) in split_coords and split_orient[split_coords.index((rx, ry))] == 0) or
                           ((rx, ry + 1) in split_coords and split_orient[split_coords.index((rx, ry + 1))] == 0))
                if v_split:
                    d1 = x0 + int(rng.integers(1, 3))
                    d2 = x0 + int(rng.integers(5, 7))
                    pass_n[d1, y0 + 7] = True
                    pass_n[d2, y0 + 7] = True
                else:
                    d = x0 + int(rng.integers(1, 7))
                    pass_n[d, y0 + 7] = True

    # 4. Add U-shaped dead-end trap corridors inside 8 non-split rooms (stays strictly interior: offsets 2..5)
    non_split = [(rx, ry) for rx in range(4) for ry in range(4) if (rx, ry) not in split_coords]
    rng.shuffle(non_split)
    trap_rooms = non_split[:8]
    for rx, ry in trap_rooms:
        x0, y0 = rx * 8, ry * 8
        # U-pocket enclosing cells (x0+3..x0+4, y0+3..y0+4), open on one randomly chosen side so greedy hill-climb enters & traps!
        open_side = int(rng.integers(0, 4))  # 0=N, 1=S, 2=E, 3=W
        if open_side != 0:  # block North exit of pocket
            pass_n[x0 + 2:x0 + 6, y0 + 5] = False
        if open_side != 1:  # block South exit
            pass_n[x0 + 2:x0 + 6, y0 + 2] = False
        if open_side != 2:  # block East exit
            pass_e[x0 + 5, y0 + 3:y0 + 6] = False
        if open_side != 3:  # block West exit
            pass_e[x0 + 2, y0 + 3:y0 + 6] = False

    # Build grid-index -> entity-ID random permutation (so entity IDs leak zero spatial info!)
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)  # grid_idx -> ent_id; ent_id -> grid_idx is perm[ent_id]

    def gid(x, y):
        return x * G + y

    # Build entity coordinates, room IDs, and 14-bit features z in {-1, +1}^14
    coords = np.zeros((N, 2), dtype=np.int64)
    room_id = np.zeros(N, dtype=np.int64)
    z_arr = np.full((N, P_FEAT), -1.0, dtype=np.float32)

    for e in range(N):
        g = int(perm[e])
        x, y = g // G, g % G
        coords[e] = (x, y)
        room_id[e] = (x // 8) * 4 + (y // 8)
        for b in range(5):
            if (x >> b) & 1:
                z_arr[e, b] = 1.0
            if (y >> b) & 1:
                z_arr[e, 5 + b] = 1.0
        # 4 strictly local 1-step passability bits [can_N, can_S, can_E, can_W]
        if y < G - 1 and pass_n[x, y]:
            z_arr[e, 10] = 1.0
        if y > 0 and pass_n[x, y - 1]:
            z_arr[e, 11] = 1.0
        if x < G - 1 and pass_e[x, y]:
            z_arr[e, 12] = 1.0
        if x > 0 and pass_e[x - 1, y]:
            z_arr[e, 13] = 1.0

    # Build R (14, N, N) boolean adjacency matrices
    R = np.zeros((N_REL, N, N), dtype=bool)
    for x in range(G):
        for y in range(G):
            u = int(inv_perm[gid(x, y)])
            # r0: north, r1: south, r2: east, r3: west
            if y < G - 1 and pass_n[x, y]:
                R[0, u, int(inv_perm[gid(x, y + 1)])] = True
            if y > 0 and pass_n[x, y - 1]:
                R[1, u, int(inv_perm[gid(x, y - 1)])] = True
            if x < G - 1 and pass_e[x, y]:
                R[2, u, int(inv_perm[gid(x + 1, y)])] = True
            if x > 0 and pass_e[x - 1, y]:
                R[3, u, int(inv_perm[gid(x - 1, y)])] = True
            # r4: diag_ne (valid iff (x,y)->(x+1,y)->(x+1,y+1) AND (x,y)->(x,y+1)->(x+1,y+1) open)
            if (x < G - 1 and y < G - 1 and pass_e[x, y] and pass_n[x + 1, y] and
                    pass_n[x, y] and pass_e[x, y + 1]):
                R[4, u, int(inv_perm[gid(x + 1, y + 1)])] = True
            # r5: diag_nw
            if (x > 0 and y < G - 1 and pass_e[x - 1, y] and pass_n[x - 1, y] and
                    pass_n[x, y] and pass_e[x - 1, y + 1]):
                R[5, u, int(inv_perm[gid(x - 1, y + 1)])] = True
            # r6: jump2_e (2 steps east if both open)
            if x < G - 2 and pass_e[x, y] and pass_e[x + 1, y]:
                R[6, u, int(inv_perm[gid(x + 2, y)])] = True
            # r7: jump2_n (2 steps north if both open)
            if y < G - 2 and pass_n[x, y] and pass_n[x, y + 1]:
                R[7, u, int(inv_perm[gid(x, y + 2)])] = True

    # r8: same_room (16 equivalence classes), r9: same_quadrant (4 equivalence classes)
    quad_id = (coords[:, 0] // 16) * 2 + (coords[:, 1] // 16)
    R[8] = (room_id[:, None] == room_id[None, :])
    R[9] = (quad_id[:, None] == quad_id[None, :])
    # r10: north_of (y_j > y_i), r11: east_of (x_j > x_i)
    R[10] = (coords[None, :, 1] > coords[:, None, 1])
    R[11] = (coords[None, :, 0] > coords[:, None, 0])

    # r12, r13: 2 non-spatial distractor signed-bit-permutation maps on the 10 coord bits
    coord_bits = (z_arr[:, :10] > 0).astype(np.int64)
    val10 = (coord_bits * (1 << np.arange(10))).sum(axis=1)
    val_to_e = np.empty(N, dtype=np.int64)
    val_to_e[val10] = np.arange(N)
    for idx_p, r_p in enumerate((12, 13)):
        bp = rng.permutation(10)
        fl = rng.integers(0, 2, size=10)
        new_bits = coord_bits[:, bp] ^ fl[None, :]
        new_val = (new_bits * (1 << np.arange(10))).sum(axis=1)
        R[r_p, np.arange(N), val_to_e[new_val]] = True

    # Verify full 1,024-cell strong connectivity under base spatial ops (r0..r3)
    adj_base = R[0] | R[1] | R[2] | R[3]
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in np.flatnonzero(adj_base[u]):
            v = int(v)
            if v not in seen:
                seen.add(v); q.append(v)
    assert len(seen) == N, f'RoomsGrid not connected! reached {len(seen)}/{N}'

    # Verify all 4 split rooms genuinely have 2 disconnected intra-room components!
    for sr in split_rooms:
        nodes = np.flatnonzero(room_id == sr).tolist()
        node_set = set(nodes)
        s0 = {nodes[0]}; q = deque([nodes[0]])
        while q:
            u = q.popleft()
            for v in np.flatnonzero(adj_base[u]):
                v = int(v)
                if v in node_set and v not in s0:
                    s0.add(v); q.append(v)
        assert len(s0) == 32, f'Split room {sr} not bisected cleanly: {len(s0)}/64'

    # Compute exact all-pairs shortest-path diameter under base spatial ops (r0..r5 + converses)
    adj_sp6 = np.zeros((N, N), dtype=bool)
    for r in SPATIAL_BASE_RELS:
        adj_sp6 |= R[r] | R[r].T
    adj_sp8 = adj_sp6.copy()
    for r in SPATIAL_HELDOUT_RELS:
        adj_sp8 |= R[r] | R[r].T

    def exact_apsp(adj):
        Dmat = np.full((N, N), -1, dtype=np.int16)
        nbrs = [np.flatnonzero(adj[u]) for u in range(N)]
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

    D_sp6 = exact_apsp(adj_sp6)
    D_sp8 = exact_apsp(adj_sp8)

    return {
        'seed': seed,
        'R': torch.from_numpy(R), 'Rn': R,
        'z': torch.from_numpy(z_arr),
        'coords': coords, 'room_id': room_id,
        'split_rooms': split_rooms, 'trap_rooms': [rx * 4 + ry for rx, ry in trap_rooms],
        'D_sp6': D_sp6, 'D_sp8': D_sp8,
        'diameter_sp6': int(D_sp6.max()), 'diameter_sp8': int(D_sp8.max()),
        'pairs_L12_sp6': int((D_sp6 == 12).sum()),
        'pairs_L16_sp6': int((D_sp6 == 16).sum()),
        'pairs_L20_sp6': int((D_sp6 == 20).sum()),
        'q2_pairs_Lold16_Lnew10': int(((D_sp6 >= 16) & (D_sp8 >= 10) & (D_sp8 < D_sp6)).sum()),
    }


# ---------------------------------------------------------------- Generic P-feature ScaledNoiseView + views3 trainer

class FlexView(nn.Module):
    """Exact replica of SP.View / DP.ScaledNoiseView parameterized by input feature dim P_in = z.shape[1]."""

    def __init__(self, kind, z, n_rel, seed):
        super().__init__()
        self.kind = kind
        self.register_buffer('z', z.clone())
        p_in = z.shape[1]
        g = torch.Generator().manual_seed(seed)
        if kind == 'lin':
            self.W = nn.Parameter(torch.randn(p_in, D, generator=g) / math.sqrt(p_in))
        else:
            self.W1 = nn.Parameter(torch.randn(p_in, 128, generator=g) / math.sqrt(p_in))
            self.b1 = nn.Parameter(torch.zeros(128))
            self.W2 = nn.Parameter(torch.randn(128, D, generator=g) / math.sqrt(128))
            self.b2 = nn.Parameter(torch.zeros(D))
        self.B = nn.Parameter(torch.randn(H, D, D, generator=g) / D)
        self.kcode = nn.Parameter(torch.randn(n_rel, K, 2 * H, generator=g) / math.sqrt(2 * H))
        self.kbias = nn.Parameter(torch.zeros(n_rel, K))
        self.sigma = 0.0
        self.gen = None

    @property
    def E(self):
        h = self.z @ self.W if self.kind == 'lin' else F.gelu(self.z @ self.W1 + self.b1) @ self.W2 + self.b2
        return F.normalize(h, dim=-1)

    def compile_M(self):
        c = self.kcode
        return (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) +
                torch.einsum('rkh,hed->rkde', c[..., H:], self.B)).contiguous()

    def logits(self, rel, src):
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.z.device)
        E, c = self.E, self.kcode[r]
        M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B) +
             torch.einsum('rkh,hed->rkde', c[..., H:], self.B))
        s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E) + self.kbias[r][:, :, None, None]
        if self.training and self.sigma > 0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), device=s.device, generator=self.gen)
        out = torch.logsumexp(s, dim=1)
        return out[0] if one else out


def compile_flex_views(views, device=None):
    with torch.no_grad():
        if device is None:
            return [CD.CompiledView(v.E.detach(), v.compile_M().detach(), v.kbias.detach()) for v in views]
        return [CD.CompiledView(v.E.detach().to(device), v.compile_M().detach().to(device), v.kbias.detach().to(device)) for v in views]


def load_rooms_views3(ckpt_path, world=None, device='cpu'):
    """Loads a saved RoomsGrid-1024 views3 checkpoint and returns (views, cv_fwd, w, state)."""
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    if world is None:
        world = build_rooms_grid(int(st['seed']))
    z = world['z'].to(device)
    nr = int(st['n_rel'])
    s = int(st['seed'])
    vs = [
        FlexView('lin', z, nr, s + 1000).to(device),
        FlexView('nl',  z, nr, s + 1100).to(device),
        FlexView('lin', z, nr, s + 6000).to(device),
    ]
    for v, sd in zip(vs, st['views']):
        v.load_state_dict(sd)
        v.eval()
    cv_fwd = compile_flex_views(vs, device=device)
    return vs, cv_fwd, st['w'].to(device), st


def make_told_mask(seed, frac, nr=N_REL):
    """Per-relation random told-row mask of size round(frac * N)."""
    rng = np.random.default_rng(seed * 100 + int(round(frac * 1000)) + 19)
    m = int(round(frac * N))
    told = torch.zeros((nr, N), dtype=torch.bool)
    for r in range(nr):
        idx = rng.choice(N, m, replace=False)
        told[r, idx] = True
    return told


def train_views3_rooms(world, frac, seed, steps=None):
    """Trains canonical views3 (lin_0, nl_0, lin_1 with 3-way Fixed Share) on RoomsGrid-1024."""
    if MI.DEV.type == 'cuda':
        torch.cuda.synchronize()
    t0, c0 = time.perf_counter(), time.process_time()
    dev = MI.DEV
    R = world['R'].to(dev)
    z = world['z'].to(dev)
    nr = R.shape[0]
    told = make_told_mask(seed, frac, nr).to(dev)

    # Exact canonical views3 asymmetric architecture & separate batch streams (same as DC.train_all_arms)
    views0 = [
        FlexView('lin', z, nr, seed + 1000).to(dev),
        FlexView('nl',  z, nr, seed + 1100).to(dev),
    ]
    lin1 = FlexView('lin', z, nr, seed + 6000).to(dev)
    views0[0].gen = torch.Generator(device=dev).manual_seed(seed + 4000)
    views0[1].gen = torch.Generator(device=dev).manual_seed(seed + 4100)
    lin1.gen = torch.Generator(device=dev).manual_seed(seed + 9000)
    all_v3 = [views0[0], views0[1], lin1]
    for v in all_v3:
        v.eval()

    T = MI.updates(MI.T_HEADS, N) if steps is None else steps
    opt0, sched0 = DP.make_opt(views0, T)
    opt1, sched1 = DP.make_opt([lin1], T)
    events = P5.reveal_schedule(told, seed, T)
    avail = torch.zeros_like(told)
    w = torch.full((nr, 3), 1.0 / 3.0, device=dev)
    L = torch.zeros(nr, 3, device=dev)
    allr = torch.arange(nr, device=dev)
    gen0 = torch.Generator().manual_seed(seed + 7)
    gen1 = torch.Generator().manual_seed(seed + 5007)
    ev_i = 0

    for t in range(T):
        new = []
        while ev_i < len(events) and events[ev_i][0] == t:
            new.append(events[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                rows = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(rows)}
                src = torch.tensor(rows, device=dev)
                lgs = [v.logits(allr, src) for v in all_v3]
                DP.prequential_step(w, L, lgs, new, R, col)
                for r, i in new:
                    avail[r, i] = True
        src0 = torch.randperm(N, generator=gen0)[:MI.BATCH].to(dev)
        src1 = torch.randperm(N, generator=gen1)[:MI.BATCH].to(dev)
        sig = SW.sigma_at(t, T)
        opt0.zero_grad()
        if bool(avail[:, src0].any()):
            for v in views0:
                v.sigma = sig; v.train()
            loss0 = sum(MI.balanced(v.logits(allr, src0), R[:, src0], avail[:, src0]).mean() for v in views0)
            for v in views0:
                v.eval(); v.sigma = 0.0
            loss0.backward()
            opt0.step()
        sched0.step()
        opt1.zero_grad()
        if bool(avail[:, src1].any()):
            lin1.sigma = sig; lin1.train()
            loss1 = MI.balanced(lin1.logits(allr, src1), R[:, src1], avail[:, src1]).mean()
            lin1.eval(); lin1.sigma = 0.0
            loss1.backward()
            opt1.step()
        sched1.step()

    if MI.DEV.type == 'cuda':
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - c0

    # Evaluate exact B2-inter & untold per-relation F1 on dev
    cv_fwd = compile_flex_views(all_v3, device=dev)
    v3m = DC.views3_matrices(cv_fwd, w)
    pred = v3m['l_lpm'] > 0
    miss = int((pred & ~v3m['b2_lpm']).sum().item())
    assert miss == 0, f'B2-inter miss on RoomsGrid s={seed} f={frac}: {miss}'

    R_cpu = world['R'].bool()
    told_cpu = told.cpu()
    w_cpu = w.detach().cpu()
    untold_f1 = {}
    all_f1 = {}
    for r in range(nr):
        ut = ~told_cpu[r]
        pr_u, gt_u = pred[r, ut], R_cpu[r, ut]
        tp = int((pr_u & gt_u).sum()); fp = int((pr_u & ~gt_u).sum()); fn = int((~pr_u & gt_u).sum())
        untold_f1[REL_NAMES[r]] = (2.0 * tp) / max(2 * tp + fp + fn, 1) if (tp + fp + fn) > 0 else 1.0
        tp2 = int((pred[r] & R_cpu[r]).sum()); fp2 = int((pred[r] & ~R_cpu[r]).sum()); fn2 = int((~pred[r] & R_cpu[r]).sum())
        all_f1[REL_NAMES[r]] = (2.0 * tp2) / max(2 * tp2 + fp2 + fn2, 1)

    state = {
        'seed': seed, 'frac': frac, 'steps': T, 'p_feat': P_FEAT, 'n_rel': nr,
        'views': [{k: val.detach().cpu() for k, val in v.state_dict().items()} for v in all_v3],
        'w': w_cpu, 'told': told_cpu,
        'untold_f1': untold_f1, 'all_f1': all_f1, 'b2_misses': miss,
        'wall_seconds': wall_s, 'cpu_seconds': cpu_s,
    }
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-geometry', type=int, default=None, help='Inspect RoomsGrid-1024 geometry for one seed')
    ap.add_argument('--seeds', type=str, default='520')
    ap.add_argument('--fracs', type=str, default='0.8,0.20')
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--out-dir', type=str, default='runs/memory-interface-v6-track1b-pilot/states')
    args = ap.parse_args()

    if args.check_geometry is not None:
        w = build_rooms_grid(args.check_geometry)
        print(f'RoomsGrid-1024 seed={w["seed"]}: diam_sp6={w["diameter_sp6"]}, diam_sp8={w["diameter_sp8"]}')
        print(f'  split_rooms={w["split_rooms"]}, trap_rooms={w["trap_rooms"]}')
        print(f'  directed pairs L=12:{w["pairs_L12_sp6"]} L=16:{w["pairs_L16_sp6"]} L=20:{w["pairs_L20_sp6"]}')
        print(f'  Q2 pairs (L_old>=16 & L_new>=10 & L_new<L_old): {w["q2_pairs_Lold16_Lnew10"]}')
        for r in range(N_REL):
            d = w['Rn'][r].sum(1)
            print(f'  r{r:2d} {REL_NAMES[r]:14s}: deg mean={d.mean():5.2f} [min={d.min():3d}, max={d.max():3d}]')
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',')]
    fracs = [float(f) for f in args.fracs.split(',')]
    print(f'Training views3 on RoomsGrid-1024 (device={MI.DEV}, seeds={seeds}, fracs={fracs})', flush=True)
    for s in seeds:
        world = build_rooms_grid(s)
        for frac in fracs:
            ftag = f'{frac:g}'
            st = train_views3_rooms(world, frac, s, steps=args.steps)
            out_path = out_dir / f'rooms-f{ftag}-s{s}.pt'
            torch.save(st, out_path)
            sp_min = min(st['untold_f1'][REL_NAMES[r]] for r in SPATIAL_ALL_RELS)
            all_min = min(st['untold_f1'].values())
            print(f'  saved {out_path} ({st["wall_seconds"]:.1f}s): spatial_untold_F1_min={sp_min:.4f}, '
                  f'all_untold_F1_min={all_min:.4f}, b2_misses={st["b2_misses"]}', flush=True)
            for r in range(N_REL):
                rn = REL_NAMES[r]
                print(f'    r{r:2d} {rn:14s}: untold_F1={st["untold_f1"][rn]:.4f} w={st["w"][r].tolist()}', flush=True)


if __name__ == '__main__':
    main()
