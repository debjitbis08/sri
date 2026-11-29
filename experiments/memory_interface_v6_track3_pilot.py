"""Step 3 / Track 3 pilot: multi-factor disrupted sparse readers vs. dense subspace & norm controls.

Settles the open sensory-to-core boundary question (direction-review §C1, architecture-and-next-directions
§4.2–4.3 O3 & §5 Track 3, sparse-fan-in-versus-overparametrization-notes):
  Does sparse48 / disrupted sparse fan-in survive F >= 2 independent latent factors (including non-ordinal
  cyclic/categorical factors) under cross-sense systematic transfer, or do dense shared-subspace / norm
  mechanisms outperform it and coexist better with v6-style bilinear relational operators?

Setup (CODE_DIM = 64 matching v6, IN_DIM = 128, 3 unaligned senses A, B, C):
  - Realistic full-rank sensory-to-core adapter: ResidualSenseEncoder (orthogonal linear skip + zero-init
    residual MLP, RMS-normalized to sqrt(CODE_DIM) to close the code-rescaling loophole for all arms).
  - Sense A & B: unaligned smooth/Fourier sensory features + Gaussian noise (std = 0.15).
  - Sense C ("symbolic script"): completely independent random unit prototypes per entity + noise.
  - Sequential curriculum (faithful to fan_in_pilot / limited_memory):
      Phase 1 (800 steps): Senses A & B trained on all relations + A <-> B matching.
      Phase 2 (1200 steps): New symbolic Sense C arrives alongside A & B replay.
        * C <-> A paired ONLY on non-withheld entities (z_f not in W_f for all f).
        * Within-C anchors ONLY on single-factor step edges (succ_f / next_f holding other factors fixed).
        * Untaught global relations (more_f / opp_f) are NEVER trained on Sense C.
        * Sense B NEVER meets Sense C during training.

Worlds (4 regimes spanning F = 1, 2, 3 and ordinal vs. cyclic topologies):
  W1_F1_count   : F=1, d_topo=1, N=12  (count 0..11, W={2,3,6,7,9}) — calibration control
  W2_F2_ord_ord : F=2, d_topo=2, N=49  (count 0..6 x size 0..6, W={2,3,5} x {2,3,5})
  W3_F2_ord_cat : F=2, d_topo=3, N=42  (count 0..6 W={2,3,5} x kind 0..5 cycle W={2,4})
  W4_F3_mixed   : F=3, d_topo=4, N=150 (count 0..4 W={2} x size 0..4 W={2} x kind 0..5 cycle W={2,4})

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track3_pilot [--workers 8] [--smoke]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

CODE_DIM = 64
IN_DIM = 128
ENC_HID = 128
READER_HID = 48
SHARED_TOK_DIM = 8
NOISE_STD = 0.15


# ---------------------------------------------------------------------------
# World specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FactorSpec:
    name: str
    size: int
    kind: str  # 'order' (d_topo=1) or 'cycle' (d_topo=2)
    withheld: tuple[int, ...]

    @property
    def topo_dim(self) -> int:
        return 1 if self.kind == "order" else 2


@dataclass(frozen=True)
class WorldSpec:
    name: str
    factors: tuple[FactorSpec, ...]

    @property
    def n_factors(self) -> int:
        return len(self.factors)

    @property
    def topo_dim(self) -> int:
        return sum(f.topo_dim for f in self.factors)

    @property
    def n_entities(self) -> int:
        n = 1
        for f in self.factors:
            n *= f.size
        return n

    @property
    def relation_names(self) -> list[str]:
        rels = []
        for fi, f in enumerate(self.factors):
            if f.kind == "order":
                rels.extend([f"same_{fi}", f"more_{fi}", f"succ_{fi}"])
            elif f.kind == "cycle":
                rels.extend([f"same_{fi}", f"opp_{fi}", f"next_{fi}"])
            else:
                raise ValueError(f.kind)
        return rels


WORLDS: dict[str, WorldSpec] = {
    "W1_F1_count": WorldSpec(
        name="W1_F1_count",
        factors=(FactorSpec("count", 12, "order", (2, 3, 6, 7, 9)),),
    ),
    "W2_F2_ord_ord": WorldSpec(
        name="W2_F2_ord_ord",
        factors=(
            FactorSpec("count", 7, "order", (2, 3, 5)),
            FactorSpec("size", 7, "order", (2, 3, 5)),
        ),
    ),
    "W3_F2_ord_cat": WorldSpec(
        name="W3_F2_ord_cat",
        factors=(
            FactorSpec("count", 7, "order", (2, 3, 5)),
            FactorSpec("kind", 6, "cycle", (2, 4)),
        ),
    ),
    "W4_F3_mixed": WorldSpec(
        name="W4_F3_mixed",
        factors=(
            FactorSpec("count", 5, "order", (2,)),
            FactorSpec("size", 5, "order", (2,)),
            FactorSpec("kind", 6, "cycle", (2, 4)),
        ),
    ),
}


class MultiFactorWorld:
    """Three-sense multi-factor world with exact relational ground truth and unaligned sensory inputs."""

    def __init__(self, spec: WorldSpec, seed: int, device: torch.device):
        self.spec = spec
        self.seed = seed
        self.device = device
        rng = np.random.default_rng(seed * 1009 + sum(ord(c) for c in spec.name))

        grids = np.meshgrid(*[np.arange(f.size) for f in spec.factors], indexing="ij")
        self.z = np.stack([g.reshape(-1) for g in grids], axis=1)  # (N, F)
        self.N = len(self.z)
        self.F = spec.n_factors

        w_flags = np.zeros((self.N, self.F), dtype=bool)
        for fi, f in enumerate(spec.factors):
            for w in f.withheld:
                w_flags[:, fi] |= (self.z[:, fi] == w)
        self.w_flags = w_flags
        self.n_withheld_per_ent = w_flags.sum(axis=1)
        self.c_paired_idx = np.where(self.n_withheld_per_ent == 0)[0]
        self.c_any_withheld_idx = np.where(self.n_withheld_per_ent > 0)[0]
        self.c_single_withheld_idx = np.where(self.n_withheld_per_ent == 1)[0]
        self.c_multi_withheld_idx = np.where(self.n_withheld_per_ent >= 2)[0]

        self.proto = {
            "A": self._make_grounded_proto(rng),
            "B": self._make_grounded_proto(rng),
            "C": self._make_symbolic_proto(rng),
        }
        self.proto_t = {m: torch.from_numpy(v).to(device) for m, v in self.proto.items()}

        self.rels = spec.relation_names
        self.rel_adj: dict[str, np.ndarray] = {}
        self.rel_pos_pairs: dict[str, torch.Tensor] = {}
        self.rel_neg_pairs: dict[str, torch.Tensor] = {}
        self.rel_factor: dict[str, int] = {}
        self.rel_type: dict[str, str] = {}

        for fi, f in enumerate(spec.factors):
            zf = self.z[:, fi]
            same_adj = (zf[:, None] == zf[None, :])
            self._register_rel(f"same_{fi}", fi, "same", same_adj)
            if f.kind == "order":
                more_adj = (zf[:, None] > zf[None, :])
                succ_adj = (zf[None, :] == zf[:, None] + 1)
                self._register_rel(f"more_{fi}", fi, "untaught", more_adj)
                self._register_rel(f"succ_{fi}", fi, "anchor", succ_adj)
            else:
                half = f.size // 2
                opp_adj = (((zf[:, None] + half) % f.size) == zf[None, :])
                next_adj = (((zf[:, None] + 1) % f.size) == zf[None, :])
                self._register_rel(f"opp_{fi}", fi, "untaught", opp_adj)
                self._register_rel(f"next_{fi}", fi, "anchor", next_adj)

        # Cross-sense C <-> A pairs ONLY for non-withheld C entities
        self.ca_pos_pairs: dict[int, torch.Tensor] = {}
        self.ca_neg_pairs: dict[int, torch.Tensor] = {}
        paired_mask = np.zeros(self.N, dtype=bool)
        paired_mask[self.c_paired_idx] = True
        for fi in range(self.F):
            adj = self.rel_adj[f"same_{fi}"]
            pos = np.argwhere(adj & paired_mask[:, None])
            neg = np.argwhere((~adj) & paired_mask[:, None])
            self.ca_pos_pairs[fi] = torch.from_numpy(pos).long().to(device)
            self.ca_neg_pairs[fi] = torch.from_numpy(neg).long().to(device)

        # Within-C anchor positives: single-factor step edges (holding other factors fixed)
        self.c_anchor_pos: dict[str, torch.Tensor] = {}
        self.c_anchor_neg: dict[str, torch.Tensor] = {}
        for r in self.rels:
            if self.rel_type[r] != "anchor":
                continue
            fi = self.rel_factor[r]
            adj = self.rel_adj[r]
            same_other = np.ones((self.N, self.N), dtype=bool)
            for fj in range(self.F):
                if fj != fi:
                    same_other &= (self.z[:, fj][:, None] == self.z[:, fj][None, :])
            self.c_anchor_pos[r] = torch.from_numpy(np.argwhere(adj & same_other)).long().to(device)
            self.c_anchor_neg[r] = self.rel_neg_pairs[r]

    def _make_grounded_proto(self, rng: np.random.Generator) -> np.ndarray:
        feats = []
        per_f = IN_DIM // self.F
        rem = IN_DIM - per_f * self.F
        for fi, f in enumerate(self.spec.factors):
            df = per_f + (1 if fi < rem else 0)
            vals = np.arange(f.size, dtype=np.float64)
            if f.kind == "order":
                t = vals / max(1, f.size - 1)
                freqs = rng.uniform(0.5, 2.5, size=(1, df))
                phases = rng.uniform(0, 2 * np.pi, size=(1, df))
                emb = np.cos(t[:, None] * freqs * np.pi + phases)
            else:
                theta = 2.0 * np.pi * vals / f.size
                ks = rng.integers(1, 3, size=(1, df))
                phases = rng.uniform(0, 2 * np.pi, size=(1, df))
                emb = np.cos(theta[:, None] * ks + phases)
            feats.append(emb[self.z[:, fi]])
        raw = np.concatenate(feats, axis=1)
        Q, _ = np.linalg.qr(rng.standard_normal((IN_DIM, IN_DIM)))
        mixed = raw @ Q
        mixed = mixed / np.linalg.norm(mixed, axis=1, keepdims=True) * math.sqrt(IN_DIM)
        return mixed.astype(np.float32)

    def _make_symbolic_proto(self, rng: np.random.Generator) -> np.ndarray:
        p = rng.standard_normal((self.N, IN_DIM))
        p = p / np.linalg.norm(p, axis=1, keepdims=True) * math.sqrt(IN_DIM)
        return p.astype(np.float32)

    def _register_rel(self, name: str, fi: int, rtype: str, adj: np.ndarray) -> None:
        self.rel_adj[name] = adj
        self.rel_factor[name] = fi
        self.rel_type[name] = rtype
        self.rel_pos_pairs[name] = torch.from_numpy(np.argwhere(adj)).long().to(self.device)
        self.rel_neg_pairs[name] = torch.from_numpy(np.argwhere(~adj)).long().to(self.device)

    def sample_obs(self, sense: str, idx: torch.Tensor, gen: torch.Generator, noisy: bool = True) -> torch.Tensor:
        x = self.proto_t[sense][idx]
        if noisy and NOISE_STD > 0:
            noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * NOISE_STD
            x = x + noise
        return x


# ---------------------------------------------------------------------------
# Sparse mask & RigL / Rewire / In-place reset utilities
# ---------------------------------------------------------------------------

def balanced_subsets(rng: np.random.Generator, m: int, n: int, k: int) -> list[np.ndarray]:
    used = np.zeros(n, dtype=int)
    out = []
    for _ in range(m):
        order = np.lexsort((rng.random(n), used))
        s = np.sort(order[:k])
        used[s] += 1
        out.append(s)
    return out


class MaskedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__(in_features, out_features)
        self.register_buffer("mask", mask.clone())
        self.register_buffer("swaps", torch.zeros((), dtype=torch.long))
        self.collect = False
        self.probe: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight * self.mask
        if self.collect and self.probe is not None:
            w = w + self.probe
        return F.linear(x, w, self.bias)


def make_operand_mask(
    m: int,
    n_in: int,
    code_dim: int,
    k: int,
    rng: np.random.Generator,
    fixed_coords: tuple[int, ...] | None = None,
) -> torch.Tensor:
    mask = torch.ones(m, n_in)
    mask[:, : 2 * code_dim] = 0.0
    if fixed_coords is not None:
        for c in fixed_coords:
            mask[:, c] = 1.0
            mask[:, code_dim + c] = 1.0
        return mask
    sa = balanced_subsets(rng, m, code_dim, k)
    sb = balanced_subsets(rng, m, code_dim, k)
    for j in range(m):
        mask[j, sa[j]] = 1.0
        mask[j, code_dim + sb[j]] = 1.0
    return mask


@torch.no_grad()
def rigl_step(lin: MaskedLinear, code_dim: int, opt: torch.optim.Optimizer, alpha: float) -> None:
    W, M = lin.weight, lin.mask
    Gd = lin.probe.grad
    assert Gd is not None
    state = opt.state.get(W, {})
    for start in (0, code_dim):
        cols = torch.arange(start, start + code_dim, device=W.device)
        m = M[:, cols]
        k = int(m[0].sum().item())
        if k >= code_dim:
            continue
        n_swap = max(1, round(alpha * k))
        drop = torch.where(m > 0, W[:, cols].abs(), torch.tensor(float("inf"), device=W.device)).topk(
            n_swap, dim=1, largest=False
        ).indices
        after = m.clone().scatter_(1, drop, 0.0)
        grow = torch.where(after > 0, torch.tensor(float("-inf"), device=W.device), Gd[:, cols].abs()).topk(
            n_swap, dim=1
        ).indices
        new = after.clone().scatter_(1, grow, 1.0)
        born = (new > 0) & (m == 0)
        rows, idx = born.nonzero(as_tuple=True)
        full = cols[idx]
        W[rows, full] = 0.0
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][rows, full] = 0.0
        M[:, cols] = new
        lin.swaps += born.sum()


@torch.no_grad()
def rewire_step(lin: MaskedLinear, code_dim: int, opt: torch.optim.Optimizer, rng: np.random.Generator, p: float) -> None:
    W, M = lin.weight, lin.mask
    state = opt.state.get(W, {})
    m_rows = M.shape[0]
    for start in (0, code_dim):
        cols = torch.arange(start, start + code_dim, device=W.device)
        m_sub = M[:, cols].cpu().numpy()
        for r in range(m_rows):
            act = np.where(m_sub[r] > 0.5)[0]
            inact = np.where(m_sub[r] < 0.5)[0]
            if len(inact) == 0:
                continue
            move_mask = rng.random(len(act)) < p
            n_move = min(int(move_mask.sum()), len(inact))
            if n_move == 0:
                continue
            drop_idx = act[move_mask][:n_move]
            grow_idx = rng.choice(inact, size=n_move, replace=False)
            for d_i, g_i in zip(drop_idx, grow_idx):
                M[r, start + int(d_i)] = 0.0
                M[r, start + int(g_i)] = 1.0
                W[r, start + int(g_i)] = 0.0
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in state:
                        state[key][r, start + int(g_i)] = 0.0
                lin.swaps += 1


@torch.no_grad()
def inplace_reset_step(lin: MaskedLinear, code_dim: int, opt: torch.optim.Optimizer, rng: np.random.Generator, p: float) -> None:
    W, M = lin.weight, lin.mask
    state = opt.state.get(W, {})
    rand_u = torch.from_numpy(rng.random((M.shape[0], 2 * code_dim))).to(W.device)
    hit = (M[:, : 2 * code_dim] > 0.5) & (rand_u < p)
    rows, cols = hit.nonzero(as_tuple=True)
    if len(rows) > 0:
        W[rows, cols] = 0.0
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][rows, cols] = 0.0
        lin.swaps += len(rows)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class ResidualSenseEncoder(nn.Module):
    """Full-rank sensory-to-core adapter: orthogonal linear projection + zero-init residual MLP, RMS-normalized."""

    def __init__(self, in_dim: int = IN_DIM, hid: int = ENC_HID, code_dim: int = CODE_DIM):
        super().__init__()
        self.lin = nn.Linear(in_dim, code_dim, bias=False)
        nn.init.orthogonal_(self.lin.weight)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, code_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.scale = math.sqrt(code_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lin(x) + self.mlp(x)
        return F.normalize(h, dim=-1, eps=1e-6) * self.scale


class BilinearRelReader(nn.Module):
    """v6-style K-branch soft-OR bilinear reader over a shared basis (with bias)."""

    def __init__(self, code_dim: int, n_rels: int, n_branches: int = 4, n_basis: int = 16):
        super().__init__()
        self.code_dim = code_dim
        self.n_rels = n_rels
        self.n_branches = n_branches
        self.B = nn.Parameter(torch.randn(n_basis, code_dim, code_dim) / math.sqrt(code_dim * n_basis))
        self.cf = nn.Parameter(torch.randn(n_rels, n_branches, n_basis) / math.sqrt(n_basis))
        self.cb = nn.Parameter(torch.randn(n_rels, n_branches, n_basis) / math.sqrt(n_basis))
        self.bias = nn.Parameter(torch.zeros(n_rels, n_branches))

    def all_operator_matrices(self) -> torch.Tensor:
        # Returns (n_rels, K, d, d)
        Mf = torch.einsum("rkh,hij->rkij", self.cf, self.B)
        Mb = torch.einsum("rkh,hji->rkij", self.cb, self.B)
        return Mf + Mb

    def score(self, ca: torch.Tensor, cb: torch.Tensor, rel_idx: int) -> torch.Tensor:
        Mf = torch.einsum("kh,hij->kij", self.cf[rel_idx], self.B)
        Mb = torch.einsum("kh,hji->kij", self.cb[rel_idx], self.B)
        M = Mf + Mb
        qa = torch.einsum("bd,kdc->bkc", ca, M)
        logits_k = (qa * cb.unsqueeze(1)).sum(dim=-1) + self.bias[rel_idx].unsqueeze(0)
        return torch.logsumexp(logits_k, dim=-1)


class Track3Model(nn.Module):
    def __init__(self, world: WorldSpec, arm: str, seed: int):
        super().__init__()
        self.world = world
        self.arm = arm
        self.rels = world.relation_names
        self.n_rels = len(self.rels)
        self.F = world.n_factors
        self.code_dim = CODE_DIM

        rng = np.random.default_rng(seed * 7919 + sum(ord(c) for c in arm) + sum(ord(c) for c in world.name))

        self.encoders = nn.ModuleDict({m: ResidualSenseEncoder(IN_DIM, ENC_HID, CODE_DIM) for m in ("A", "B", "C")})

        self.shared_proj: nn.Linear | None = None
        self.shared_reader: nn.Sequential | None = None
        self.rel_token: nn.Embedding | None = None
        self.per_rel_readers: nn.ModuleList | None = None
        self.per_rel_proj: nn.ModuleList | None = None
        self.bilinear_reader: BilinearRelReader | None = None
        self.sparse_layers: list[MaskedLinear] = []

        # Factor oracle coordinate slots (1 coord for order, 2 coords for cycle in topo oracle; 1 coord in scalar oracle)
        topo_slots: list[tuple[int, ...]] = []
        cursor = 0
        for f in world.factors:
            topo_slots.append(tuple(range(cursor, cursor + f.topo_dim)))
            cursor += f.topo_dim

        if arm.startswith("shared_lowrank_"):
            # shared_lowrank_F, shared_lowrank_topo, shared_lowrank_2F, shared_lowrank_topo_bilin, shared_lowrank_2F_bilin
            parts = arm.split("_")
            use_bilin = parts[-1] == "bilin"
            r_tag = parts[2]
            if r_tag == "F":
                r_dim = self.F
            elif r_tag == "topo":
                r_dim = world.topo_dim
            elif r_tag == "2F":
                r_dim = 2 * self.F
            else:
                r_dim = int(r_tag)
            self.shared_proj = nn.Linear(CODE_DIM, r_dim, bias=False)
            nn.init.orthogonal_(self.shared_proj.weight)
            if use_bilin:
                # Append constant 1 so affine/bilinear comparisons work cleanly on low-dim r_dim codes!
                self.bilinear_reader = BilinearRelReader(r_dim + 1, self.n_rels, n_branches=4, n_basis=max(8, (r_dim + 1) ** 2))
            else:
                self.per_rel_readers = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(2 * r_dim, READER_HID),
                        nn.ReLU(),
                        nn.Linear(READER_HID, READER_HID),
                        nn.ReLU(),
                        nn.Linear(READER_HID, 1),
                    )
                    for _ in range(self.n_rels)
                ])
        elif arm.startswith("bilinear_ops"):
            self.bilinear_reader = BilinearRelReader(CODE_DIM, self.n_rels, n_branches=4, n_basis=16)
        elif arm == "per_rel_rank1":
            self.per_rel_proj = nn.ModuleList([nn.Linear(CODE_DIM, 1, bias=False) for _ in range(self.n_rels)])
            self.per_rel_readers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(2, READER_HID),
                    nn.ReLU(),
                    nn.Linear(READER_HID, READER_HID),
                    nn.ReLU(),
                    nn.Linear(READER_HID, 1),
                )
                for _ in range(self.n_rels)
            ])
        elif arm.startswith("shared_"):
            k = int(arm.split("_k")[-1])
            self.rel_token = nn.Embedding(self.n_rels, SHARED_TOK_DIM)
            n_in = 2 * CODE_DIM + SHARED_TOK_DIM
            mask = make_operand_mask(READER_HID, n_in, CODE_DIM, k, rng)
            first = MaskedLinear(n_in, READER_HID, mask)
            with torch.no_grad():
                first.weight[:, : 2 * CODE_DIM] *= math.sqrt(CODE_DIM / k)
            self.sparse_layers.append(first)
            self.shared_reader = nn.Sequential(
                first,
                nn.ReLU(),
                nn.Linear(READER_HID, READER_HID),
                nn.ReLU(),
                nn.Linear(READER_HID, 1),
            )
        else:
            readers = []
            for ri, rname in enumerate(self.rels):
                fi = int(rname.split("_")[-1])
                n_in = 2 * CODE_DIM
                if arm == "dense" or arm.startswith("group_lasso") or arm.startswith("nuclear_norm"):
                    first: nn.Module = nn.Linear(n_in, READER_HID)
                elif arm == "fixed_scalar_oracle":
                    mask = make_operand_mask(READER_HID, n_in, CODE_DIM, 1, rng, fixed_coords=(fi,))
                    first = MaskedLinear(n_in, READER_HID, mask)
                    with torch.no_grad():
                        first.weight[:, : 2 * CODE_DIM] *= math.sqrt(CODE_DIM)
                    self.sparse_layers.append(first)
                elif arm == "fixed_topo_oracle":
                    slots = topo_slots[fi]
                    mask = make_operand_mask(READER_HID, n_in, CODE_DIM, len(slots), rng, fixed_coords=slots)
                    first = MaskedLinear(n_in, READER_HID, mask)
                    with torch.no_grad():
                        first.weight[:, : 2 * CODE_DIM] *= math.sqrt(CODE_DIM / len(slots))
                    self.sparse_layers.append(first)
                else:
                    k = int(arm.split("_k")[-1].split("_")[0])
                    mask = make_operand_mask(READER_HID, n_in, CODE_DIM, k, rng)
                    first = MaskedLinear(n_in, READER_HID, mask)
                    with torch.no_grad():
                        first.weight[:, : 2 * CODE_DIM] *= math.sqrt(CODE_DIM / k)
                    self.sparse_layers.append(first)
                readers.append(
                    nn.Sequential(
                        first,
                        nn.ReLU(),
                        nn.Linear(READER_HID, READER_HID),
                        nn.ReLU(),
                        nn.Linear(READER_HID, 1),
                    )
                )
            self.per_rel_readers = nn.ModuleList(readers)

    def encode(self, sense: str, x: torch.Tensor) -> torch.Tensor:
        return self.encoders[sense](x)

    def score_rel(self, ca: torch.Tensor, cb: torch.Tensor, rel_idx: int) -> torch.Tensor:
        if self.shared_proj is not None:
            pa = self.shared_proj(ca)
            pb = self.shared_proj(cb)
            if self.bilinear_reader is not None:
                ones = torch.ones((len(pa), 1), device=pa.device, dtype=pa.dtype)
                scale = math.sqrt(pa.shape[-1] + 1)
                ua = F.normalize(torch.cat([pa, ones], dim=-1), dim=-1, eps=1e-6) * scale
                ub = F.normalize(torch.cat([pb, ones], dim=-1), dim=-1, eps=1e-6) * scale
                return self.bilinear_reader.score(ua, ub, rel_idx)
            assert self.per_rel_readers is not None
            return self.per_rel_readers[rel_idx](torch.cat([pa, pb], dim=-1)).squeeze(-1)
        if self.bilinear_reader is not None:
            return self.bilinear_reader.score(ca, cb, rel_idx)
        if self.per_rel_proj is not None:
            pa = self.per_rel_proj[rel_idx](ca)
            pb = self.per_rel_proj[rel_idx](cb)
            assert self.per_rel_readers is not None
            return self.per_rel_readers[rel_idx](torch.cat([pa, pb], dim=-1)).squeeze(-1)
        if self.shared_reader is not None:
            assert self.rel_token is not None
            tok = self.rel_token.weight[rel_idx].unsqueeze(0).expand(len(ca), -1)
            return self.shared_reader(torch.cat([ca, cb, tok], dim=-1)).squeeze(-1)
        assert self.per_rel_readers is not None
        return self.per_rel_readers[rel_idx](torch.cat([ca, cb], dim=-1)).squeeze(-1)

    def stacked_first_layer_code_weights(self) -> torch.Tensor | None:
        if self.per_rel_readers is not None and self.shared_proj is None and self.per_rel_proj is None:
            mats = []
            for seq in self.per_rel_readers:
                lin = seq[0]
                w = lin.weight * lin.mask if isinstance(lin, MaskedLinear) else lin.weight
                mats.append(w[:, : self.code_dim])
                mats.append(w[:, self.code_dim : 2 * self.code_dim])
            return torch.cat(mats, dim=0)
        if self.bilinear_reader is not None and self.shared_proj is None:
            # Stack all M_{rk} and M_{rk}^T vertically -> (2 * R * K * d, d)
            M = self.bilinear_reader.all_operator_matrices()  # (R, K, d, d)
            M1 = M.reshape(-1, self.code_dim)
            M2 = M.transpose(-1, -2).reshape(-1, self.code_dim)
            return torch.cat([M1, M2], dim=0)
        return None

    def reg_loss(self, lam: float) -> torch.Tensor:
        if lam <= 0:
            return torch.zeros((), device=next(self.parameters()).device)
        W = self.stacked_first_layer_code_weights()
        assert W is not None
        if self.arm.startswith("group_lasso"):
            col_norms = torch.sqrt((W * W).sum(dim=0) + 1e-12)
            return lam * col_norms.sum()
        if self.arm.startswith("nuclear_norm") or self.arm.startswith("bilinear_ops_nuc"):
            return lam * torch.linalg.svdvals(W).sum()
        return torch.zeros((), device=W.device)


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def sample_pairs(pos: torch.Tensor, neg: torch.Tensor, half_b: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pi = torch.randint(0, len(pos), (half_b,), generator=gen, device=pos.device)
    ni = torch.randint(0, len(neg), (half_b,), generator=gen, device=neg.device)
    p, n = pos[pi], neg[ni]
    ia = torch.cat([p[:, 0], n[:, 0]], dim=0)
    ib = torch.cat([p[:, 1], n[:, 1]], dim=0)
    y = torch.cat([torch.ones(half_b, device=pos.device), torch.zeros(half_b, device=pos.device)], dim=0)
    return ia, ib, y


def parse_reg_lambda(arm: str) -> float:
    return float(arm.split("_lam")[-1]) if "_lam" in arm else 0.0


def parse_disrupt_mode(arm: str) -> tuple[str | None, float]:
    if "rigl" in arm:
        return "rigl", 0.30
    if "rewire" in arm:
        return "rewire", 0.35
    if "inplace" in arm:
        return "inplace", 0.35
    return None, 0.0


def train_and_eval(
    world_name: str,
    arm: str,
    seed: int,
    steps1: int,
    steps2: int,
    batch_per_rel: int,
    dt: int = 40,
    lr: float = 3e-3,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    device = torch.device("cpu")
    spec = WORLDS[world_name]
    world = MultiFactorWorld(spec, seed=seed, device=device)

    seed_tag = seed * 101 + sum(ord(c) for c in arm) + sum(ord(c) for c in world_name)
    torch.manual_seed(seed_tag)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_tag + 17)
    disrupt_rng = np.random.default_rng(seed_tag + 31)

    model = Track3Model(spec, arm, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lam = parse_reg_lambda(arm)
    disrupt_mode, disrupt_rate = parse_disrupt_mode(arm)
    total_steps = steps1 + steps2
    end_disrupt = int(0.80 * total_steps)
    half_b = batch_per_rel // 2
    n_params = sum(p.numel() for p in model.parameters())

    model.train()
    for step in range(1, total_steps + 1):
        do_rigl = (disrupt_mode == "rigl") and (step % dt == 0) and (step <= end_disrupt)
        if do_rigl:
            for lin in model.sparse_layers:
                lin.collect = True
                lin.probe = torch.zeros_like(lin.weight, requires_grad=True)

        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        n_terms = 0

        # 1. Within-A and within-B for ALL relations
        for ri, rname in enumerate(world.rels):
            pos, neg = world.rel_pos_pairs[rname], world.rel_neg_pairs[rname]
            for sense in ("A", "B"):
                ia, ib, y = sample_pairs(pos, neg, half_b, gen)
                ca = model.encode(sense, world.sample_obs(sense, ia, gen, True))
                cb = model.encode(sense, world.sample_obs(sense, ib, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
                n_terms += 1

        # 2. Cross-sense A <-> B on ALL entities for same_f
        for fi in range(world.F):
            rname = f"same_{fi}"
            ri = world.rels.index(rname)
            ia, ib, y = sample_pairs(world.rel_pos_pairs[rname], world.rel_neg_pairs[rname], half_b, gen)
            ca = model.encode("A", world.sample_obs("A", ia, gen, True))
            cb = model.encode("B", world.sample_obs("B", ib, gen, True))
            total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
            n_terms += 1

            # 3. Phase 2: Cross-sense C <-> A ONLY on non-withheld entities
            if step > steps1:
                ic, ia2, yc = sample_pairs(world.ca_pos_pairs[fi], world.ca_neg_pairs[fi], half_b, gen)
                cc = model.encode("C", world.sample_obs("C", ic, gen, True))
                ca2 = model.encode("A", world.sample_obs("A", ia2, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(cc, ca2, ri), yc)
                n_terms += 1

        # 4. Phase 2: Within-C single-factor step anchors (succ_f / next_f) across ALL entities
        if step > steps1:
            for ri, rname in enumerate(world.rels):
                if world.rel_type[rname] != "anchor":
                    continue
                ia, ib, y = sample_pairs(world.c_anchor_pos[rname], world.c_anchor_neg[rname], half_b, gen)
                ca = model.encode("C", world.sample_obs("C", ia, gen, True))
                cb = model.encode("C", world.sample_obs("C", ib, gen, True))
                total_loss = total_loss + F.binary_cross_entropy_with_logits(model.score_rel(ca, cb, ri), y)
                n_terms += 1

        loss = total_loss / n_terms + model.reg_loss(lam)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        if do_rigl:
            alpha = disrupt_rate * 0.5 * (1.0 + math.cos(math.pi * step / end_disrupt))
            for lin in model.sparse_layers:
                lin.collect = False
                rigl_step(lin, CODE_DIM, opt, alpha)
                lin.probe = None
        elif disrupt_mode == "rewire" and (step % dt == 0) and (step <= end_disrupt):
            for lin in model.sparse_layers:
                rewire_step(lin, CODE_DIM, opt, disrupt_rng, disrupt_rate)
        elif disrupt_mode == "inplace" and (step % dt == 0) and (step <= end_disrupt):
            for lin in model.sparse_layers:
                inplace_reset_step(lin, CODE_DIM, opt, disrupt_rng, disrupt_rate)

    train_wall = time.perf_counter() - t0
    metrics = evaluate_model(world, model)
    metrics["train_wall_s"] = round(train_wall, 3)
    metrics["n_params"] = n_params
    metrics["total_swaps"] = int(sum(int(lin.swaps.item()) for lin in model.sparse_layers))
    return metrics


@torch.no_grad()
def evaluate_model(world: MultiFactorWorld, model: Track3Model) -> dict[str, Any]:
    model.eval()
    N, F_cnt = world.N, world.F
    codes = {m: model.encode(m, world.proto_t[m]) for m in ("A", "B", "C")}

    def score_matrix(sense_a: str, sense_b: str, rel_idx: int) -> np.ndarray:
        # Chunk rows for larger N (e.g. N=150) to keep memory tiny
        out = np.empty((N, N), dtype=np.float32)
        cb_all = codes[sense_b]
        chunk = 32
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            m = i1 - i0
            ca = codes[sense_a][i0:i1].unsqueeze(1).expand(m, N, CODE_DIM).reshape(m * N, CODE_DIM)
            cb = cb_all.unsqueeze(0).expand(m, N, CODE_DIM).reshape(m * N, CODE_DIM)
            out[i0:i1] = model.score_rel(ca, cb, rel_idx).reshape(m, N).cpu().numpy()
        return out

    def balanced_acc(scores: np.ndarray, adj: np.ndarray, mask: np.ndarray | None = None) -> float:
        pos = adj & mask if mask is not None else adj
        neg = (~adj) & mask if mask is not None else (~adj)
        tpr = float((scores[pos] > 0).mean()) if pos.any() else float("nan")
        tnr = float((scores[neg] <= 0).mean()) if neg.any() else float("nan")
        return 0.5 * (tpr + tnr)

    # 1. In-distribution per-factor fit (detects factor starvation/collapse on Sense A!)
    id_a_per_f = [[] for _ in range(F_cnt)]
    id_b_per_f = [[] for _ in range(F_cnt)]
    for ri, rname in enumerate(world.rels):
        fi = world.rel_factor[rname]
        adj = world.rel_adj[rname]
        id_a_per_f[fi].append(balanced_acc(score_matrix("A", "A", ri), adj))
        id_b_per_f[fi].append(balanced_acc(score_matrix("B", "B", ri), adj))
    id_a_f_means = [float(np.mean(x)) for x in id_a_per_f]
    id_b_f_means = [float(np.mean(x)) for x in id_b_per_f]

    # 2. Zero-shot B <-> C and C untaught relations
    same_cb_scores = [score_matrix("C", "B", world.rels.index(f"same_{fi}")) for fi in range(F_cnt)]
    cb_paired_f, cb_withheld_f = [], []
    c_untaught_all_f, c_untaught_w_f, c_anchor_f = [], [], []
    cross_inv_f = []

    for fi, fspec in enumerate(world.spec.factors):
        S_cb = same_cb_scores[fi]
        zf = world.z[:, fi]
        val_scores_cb = np.stack([S_cb[:, zf == v].mean(axis=1) for v in range(fspec.size)], axis=1)
        hit_cb = (val_scores_cb.argmax(axis=1) == zf).astype(float)
        w_f_mask = world.w_flags[:, fi]
        cb_paired_f.append(float(hit_cb[world.c_paired_idx].mean()))
        cb_withheld_f.append(float(hit_cb[w_f_mask].mean()))

        unt_name = f"more_{fi}" if fspec.kind == "order" else f"opp_{fi}"
        ri_unt = world.rels.index(unt_name)
        S_unt = score_matrix("C", "C", ri_unt)
        adj_unt = world.rel_adj[unt_name]
        w_pair = w_f_mask[:, None] | w_f_mask[None, :]
        c_untaught_all_f.append(balanced_acc(S_unt, adj_unt))
        c_untaught_w_f.append(balanced_acc(S_unt, adj_unt, w_pair))

        anc_name = f"succ_{fi}" if fspec.kind == "order" else f"next_{fi}"
        ri_anc = world.rels.index(anc_name)
        c_anchor_f.append(balanced_acc(score_matrix("C", "C", ri_anc), world.rel_adj[anc_name]))

        if F_cnt >= 2:
            other_same = np.ones((N, N), dtype=bool)
            for fj in range(F_cnt):
                if fj != fi:
                    other_same &= (world.z[:, fj][:, None] == world.z[:, fj][None, :])
            w_rows = w_f_mask[:, None] & np.ones((1, N), dtype=bool)
            cross_inv_f.append(balanced_acc(S_cb, world.rel_adj[f"same_{fi}"], w_rows & (~other_same)))

    joint_cb = sum(F.logsigmoid(torch.from_numpy(s)).numpy() for s in same_cb_scores)
    joint_hit = (joint_cb.argmax(axis=1) == np.arange(N)).astype(float)
    exact_cb_paired = float(joint_hit[world.c_paired_idx].mean())
    exact_cb_any_w = float(joint_hit[world.c_any_withheld_idx].mean())
    exact_cb_single_w = float(joint_hit[world.c_single_withheld_idx].mean()) if len(world.c_single_withheld_idx) else None
    exact_cb_multi_w = float(joint_hit[world.c_multi_withheld_idx].mean()) if len(world.c_multi_withheld_idx) else None

    # 3. Code geometry (effective rank, top-1 PC, top-d_topo PC)
    geom = {}
    d_topo = world.spec.topo_dim
    for sense in ("A", "C"):
        X = codes[sense].cpu().numpy()
        Xc = X - X.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
        ev = sv * sv
        p_ev = ev / (ev.sum() + 1e-12)
        geom[f"{sense}_eff_rank"] = round(float(np.exp(-np.sum(p_ev * np.log(p_ev + 1e-12)))), 3)
        geom[f"{sense}_top1_pc"] = round(float(p_ev[0]), 4)
        geom[f"{sense}_topTopo_pc"] = round(float(p_ev[:d_topo].sum()), 4)

    # 4. Cross-sense linear probe (A -> C withheld) & single-coordinate probes
    XA = codes["A"].cpu().numpy()
    XC = codes["C"].cpu().numpy()
    probe_full, probe_c_mean, probe_c_max = [], [], []
    for fi, fspec in enumerate(world.spec.factors):
        zf = world.z[:, fi]
        w_f_mask = world.w_flags[:, fi]
        Y_oh = np.eye(fspec.size)[zf]
        XA_b = np.concatenate([XA, np.ones((N, 1))], axis=1)
        XC_b = np.concatenate([XC, np.ones((N, 1))], axis=1)
        W_r = np.linalg.solve(XA_b.T @ XA_b + 1e-2 * np.eye(CODE_DIM + 1), XA_b.T @ Y_oh)
        pred = (XC_b @ W_r).argmax(axis=1)
        probe_full.append(float((pred[w_f_mask] == zf[w_f_mask]).mean()))

        coord_accs = []
        for d_i in range(CODE_DIM):
            if fspec.kind == "order":
                xa_1 = np.stack([XA[:, d_i], np.ones(N)], axis=1)
                xc_1 = np.stack([XC[:, d_i], np.ones(N)], axis=1)
                beta = np.linalg.lstsq(xa_1, zf.astype(float), rcond=None)[0]
                yhat = xc_1 @ beta
                gt = zf[:, None] > zf[None, :]
                coord_accs.append(float((yhat[:, None] > yhat[None, :])[gt].mean()))
            else:
                cents = np.array([XA[zf == v, d_i].mean() for v in range(fspec.size)])
                pred_c = np.abs(XC[:, d_i : d_i + 1] - cents[None, :]).argmin(axis=1)
                coord_accs.append(float((pred_c[w_f_mask] == zf[w_f_mask]).mean()))
        probe_c_mean.append(float(np.mean(coord_accs)))
        probe_c_max.append(float(np.max(coord_accs)))

    # 5. Reader coordinate specialization
    spec_stats: dict[str, Any] = {}
    if model.per_rel_readers is not None and model.shared_proj is None and model.per_rel_proj is None:
        factor_mass = np.zeros((F_cnt, CODE_DIM), dtype=np.float64)
        for ri, rname in enumerate(world.rels):
            fi = world.rel_factor[rname]
            lin = model.per_rel_readers[ri][0]
            w = (lin.weight * lin.mask if isinstance(lin, MaskedLinear) else lin.weight).detach().cpu().numpy()
            col_l2 = np.sqrt((w[:, :CODE_DIM] ** 2).sum(axis=0) + (w[:, CODE_DIM : 2 * CODE_DIM] ** 2).sum(axis=0))
            factor_mass[fi] += col_l2
        all_mass = factor_mass.sum(axis=0)
        p_all = all_mass / (all_mass.sum() + 1e-12)
        spec_stats["active_coords_eff"] = round(float(np.exp(-np.sum(p_all * np.log(p_all + 1e-12)))), 3)
        if F_cnt >= 2:
            cos_pairs = []
            for a in range(F_cnt):
                for b in range(a + 1, F_cnt):
                    va, vb = factor_mass[a], factor_mass[b]
                    cos_pairs.append(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)))
            spec_stats["factor_reader_coord_cos"] = round(float(np.mean(cos_pairs)), 4)
    elif model.shared_reader is not None:
        lin = model.shared_reader[0]
        w = (lin.weight * lin.mask).detach().cpu().numpy()
        col_l2 = np.sqrt((w[:, :CODE_DIM] ** 2).sum(axis=0) + (w[:, CODE_DIM : 2 * CODE_DIM] ** 2).sum(axis=0))
        p_all = col_l2 / (col_l2.sum() + 1e-12)
        spec_stats["active_coords_eff"] = round(float(np.exp(-np.sum(p_all * np.log(p_all + 1e-12)))), 3)

    return {
        "id_A_mean": round(float(np.mean(id_a_f_means)), 4),
        "id_A_worst": round(float(np.min(id_a_f_means)), 4),
        "id_A_per_f": [round(x, 4) for x in id_a_f_means],
        "id_B_worst": round(float(np.min(id_b_f_means)), 4),
        "C_anchor_mean": round(float(np.mean(c_anchor_f)), 4),
        "C_anchor_worst": round(float(np.min(c_anchor_f)), 4),
        "cb_paired_per_f": [round(x, 4) for x in cb_paired_f],
        "cb_withheld_per_f": [round(x, 4) for x in cb_withheld_f],
        "cb_withheld_mean": round(float(np.mean(cb_withheld_f)), 4),
        "cb_withheld_worst": round(float(np.min(cb_withheld_f)), 4),
        "c_untaught_all_per_f": [round(x, 4) for x in c_untaught_all_f],
        "c_untaught_w_per_f": [round(x, 4) for x in c_untaught_w_f],
        "c_untaught_w_mean": round(float(np.mean(c_untaught_w_f)), 4),
        "c_untaught_w_worst": round(float(np.min(c_untaught_w_f)), 4),
        "exact_cb_paired": round(exact_cb_paired, 4),
        "exact_cb_any_w": round(exact_cb_any_w, 4),
        "exact_cb_single_w": round(exact_cb_single_w, 4) if exact_cb_single_w is not None else None,
        "exact_cb_multi_w": round(exact_cb_multi_w, 4) if exact_cb_multi_w is not None else None,
        "cross_factor_inv_w": round(float(np.mean(cross_inv_f)), 4) if cross_inv_f else None,
        "probe_full_AtoCw_mean": round(float(np.mean(probe_full)), 4),
        "probe_full_AtoCw_worst": round(float(np.min(probe_full)), 4),
        "probe_coord_mean": [round(x, 4) for x in probe_c_mean],
        "probe_coord_max": [round(x, 4) for x in probe_c_max],
        "geom": geom,
        "spec": spec_stats,
    }


PILOT_ARMS = [
    # Baselines & oracles
    "dense",
    "random_sparse_k1",
    "fixed_scalar_oracle",
    "fixed_topo_oracle",
    # Literal sparse48 shared reader
    "shared_rigl_k1",
    "shared_rigl_k2",
    "shared_rigl_k4",
    "shared_rewire_k1",
    # Per-relation disrupted sparse readers (§C1)
    "rigl_k1",
    "rigl_k2",
    "rigl_k4",
    "rewire_k1",
    "rewire_k2",
    "inplace_k1",
    # Parked dense alternatives (§C1 + sparse-fan-in-versus-overparametrization-notes)
    "shared_lowrank_F",
    "shared_lowrank_topo",
    "shared_lowrank_2F",
    "per_rel_rank1",
    "group_lasso_lam0.005",
    "group_lasso_lam0.015",
    "nuclear_norm_lam0.005",
    "nuclear_norm_lam0.015",
    # v6-style bilinear operator bridge
    "bilinear_ops",
    "bilinear_ops_nuc_lam0.005",
    "shared_lowrank_topo_bilin",
    "shared_lowrank_2F_bilin",
]


def _run_job(job: tuple[str, str, int, int, int, int]) -> tuple[str, str, dict[str, Any]]:
    wname, arm, seed, steps1, steps2, batch = job
    return wname, arm, train_and_eval(wname, arm, seed, steps1, steps2, batch)


def git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=520)
    ap.add_argument("--steps1", type=int, default=800)
    ap.add_argument("--steps2", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--worlds", type=str, default="all")
    ap.add_argument("--arms", type=str, default="all")
    args = ap.parse_args()

    steps1 = 100 if args.smoke else args.steps1
    steps2 = 150 if args.smoke else args.steps2
    batch = 48 if args.smoke else args.batch

    world_names = list(WORLDS.keys()) if args.worlds == "all" else args.worlds.split(",")
    arm_names = PILOT_ARMS if args.arms == "all" else args.arms.split(",")
    if args.smoke and args.worlds == "all":
        world_names = ["W1_F1_count", "W3_F2_ord_cat"]
    if args.smoke and args.arms == "all":
        arm_names = ["dense", "fixed_topo_oracle", "shared_rigl_k1", "rigl_k1", "shared_lowrank_topo", "shared_lowrank_topo_bilin"]

    t_start = time.perf_counter()
    jobs = [(w, a, args.seed, steps1, steps2, batch) for w in world_names for a in arm_names]
    results: dict[str, dict[str, Any]] = {w: {} for w in world_names}

    print(f"Launching Track 3 pilot: {len(jobs)} fits ({len(world_names)} worlds x {len(arm_names)} arms), workers={args.workers}, steps={steps1}+{steps2}", flush=True)
    if args.workers <= 1:
        for job in jobs:
            w, a, m = _run_job(job)
            results[w][a] = m
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for w, a, m in ex.map(_run_job, jobs):
                results[w][a] = m

    total_wall = time.perf_counter() - t_start
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    for wname in world_names:
        spec = WORLDS[wname]
        print(f"\n=== {wname} (F={spec.n_factors}, d_topo={spec.topo_dim}, N={spec.n_entities}, d={CODE_DIM}) ===", flush=True)
        print(
            f"{'arm':26s} | {'idAw':5s} {'Canc':5s} | {'CBw_m':5s} {'CBw_w':5s} | {'CuntW':5s} {'CuntWw':6s} | {'exW':5s} {'exMW':5s} | {'rA':4s} {'rC':4s} | {'actC':4s} {'fCos':5s} | {'s':5s}",
            flush=True,
        )
        for arm in arm_names:
            m = results[wname][arm]
            actc = m["spec"].get("active_coords_eff", float("nan"))
            fcos = m["spec"].get("factor_reader_coord_cos", float("nan"))
            exmw = m["exact_cb_multi_w"]
            exmw_s = f"{exmw:5.3f}" if exmw is not None else "  -  "
            actc_s = f"{actc:4.1f}" if not math.isnan(actc) else "  - "
            fcos_s = f"{fcos:5.3f}" if not math.isnan(fcos) else "  -  "
            print(
                f"{arm:26s} | {m['id_A_worst']:5.3f} {m['C_anchor_worst']:5.3f} | "
                f"{m['cb_withheld_mean']:5.3f} {m['cb_withheld_worst']:5.3f} | "
                f"{m['c_untaught_w_mean']:5.3f} {m['c_untaught_w_worst']:6.3f} | "
                f"{m['exact_cb_any_w']:5.3f} {exmw_s:5s} | "
                f"{m['geom']['A_eff_rank']:4.1f} {m['geom']['C_eff_rank']:4.1f} | "
                f"{actc_s:4s} {fcos_s:5s} | {m['train_wall_s']:5.1f}",
                flush=True,
            )

    sci_results = {}
    fit_times = {}
    for wname, wdict in results.items():
        sci_results[wname] = {}
        fit_times[wname] = {}
        for arm, m in wdict.items():
            sci_results[wname][arm] = {k: v for k, v in m.items() if k != "train_wall_s"}
            fit_times[wname][arm] = m["train_wall_s"]

    sci_payload = {
        "experiment": "memory-interface-v6-track3-pilot",
        "smoke": args.smoke,
        "seed": args.seed,
        "steps1": steps1,
        "steps2": steps2,
        "batch_per_rel": batch,
        "code_dim": CODE_DIM,
        "in_dim": IN_DIM,
        "noise_std": NOISE_STD,
        "results": sci_results,
    }
    sci_bytes = json.dumps(sci_payload, indent=2, sort_keys=True).encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    suffix = "-smoke" if args.smoke else ""
    out_sci = REPORTS / f"memory-interface-v6-track3-pilot{suffix}.json.gz"
    out_rt = REPORTS / f"memory-interface-v6-track3-pilot{suffix}-runtime.json"
    REPORTS.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_sci, "wb") as f:
        f.write(sci_bytes)

    rt_payload = {
        "experiment": "memory-interface-v6-track3-pilot",
        "smoke": args.smoke,
        "command": " ".join(sys.argv),
        "runner_sha256": sha256_file(Path(__file__)),
        "sci_uncompressed_sha256": sci_sha,
        "git": git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "workers": args.workers,
        "torch_num_threads_per_worker": 1,
        "n_fits": len(jobs),
        "total_wall_s": round(total_wall, 3),
        "sum_fit_wall_s": round(sum(t for wd in fit_times.values() for t in wd.values()), 3),
        "parent_peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
        "peak_cuda_bytes": None,
        "fit_wall_s": fit_times,
    }
    out_rt.write_text(json.dumps(rt_payload, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {out_sci.name} (sha256={sci_sha[:12]}...) and {out_rt.name}")
    print(f"Total wall={total_wall:.1f}s, sum_fit_wall={rt_payload['sum_fit_wall_s']:.1f}s, parent_peak_rss={peak_rss_kb/1024:.1f} MiB")


if __name__ == "__main__":
    main()
