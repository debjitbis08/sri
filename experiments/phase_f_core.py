r"""Phase F / Unified Core v0: Integrated Open-World Developmental Relational Core.

Unifies the verified A-E subsystems (`phase_a_core.py` - `phase_e_core.py`) with:
  Five Architectural Tweaks:
    1. Open-world pair-masked OnlineViews3Core (`OpenWorldTransitionStore`,
       `open_world_balanced_bce`) — fixes the closed-world `avail[a, s]` row bug
       in `phase_a_core.py:210-240` (P2: absence-as-refutation).
    2. Decoupled dynamically expandable entity & relation slots (`DynamicViews3Core`,
       `H = 32-64`, `d = 64`, `K = 4`) — Track 3 Frobenius-L2 sensory adapters for
       perceptual arrival, A3 anchor-outward K-branch docking for purely verbal/abstract
       items (`z = None`), and zero-drift dynamic relation row appends.
    3. Defeasible taxonomic inheritance (`DefeasibleTaxonomicEngine`) — upgrades A4
       1-literal catalog-bit splits to `is_a*` specificity overrides (`penguin < bird`
       preserves parent `bird -> flies`) and explicit `SOMETIMES / Nixon-diamond -> U`
       escalation to EVOI (fixing `taught-truth-v1`'s `0.00-0.03` failure on "a dax").
    4. De-scaffolded epistemic control (`EmergentDomainBOCPD`,
       `LureAwareSourceDependenceTracker`, `SelfBuiltEVOIController`) — zero external
       `domain_id`, prototype/popular-lure background error model separating shared human
       misconceptions from Sybil copying, and internally built EVOI slates from candidate
       margins + Track 1c surviving CSP domains + E2b separated hazard clearance.
    5. Unified discrete A-D + continuous E entity handle (`UnifiedEntityHandle`,
       `UnifiedEntityRegistry`) — one `entity_id` carries discrete code `E_a`, provenance,
       and optional continuous/functional fibers (`SE(2)` pose, `KBranchShape`,
       `SysIDBelief`, curried `Op(a, u)`).

  Four Restored Proven Past Components:
    1. Track 1c `mac_selective` + `hard_then_soft_bp` + $O(\log m)$ working-memory Horn
       saturation coupled with E1c `STNLoopClosureSlate` (`UnifiedWorkingMemorySlate`).
    2. Operator-response emergent typing (`OperatorResponseTypeClusterer`,
       `resp-shared-parsimony` from `set-types-geometry-v1`).
    3. Provenance-tracked reversible `eq` quotient merging (`ReversibleQuotientManager`,
       from `equality-relations-v2` + Track 1b).
    4. Fact-level meta-relation rules (`FactLevelMetaRuleEngine`, from
       `amortized-introduction-v1`: `inverse_of`, `sub_relation_of`, `synonym_of`,
       `transitive`, `symmetric`, `composed_of`).

  Explicitly Retired (Invariant M7 — zero imports/implementations):
    - `sparse48` / 1-coord disrupted sensory readers
    - pre-v6 neural conflict-loop middle-item generators
    - truth-as-entity `pred` heads and neural inverse code MLP encoders (`Enc`)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE


# =============================================================================
# 1. Tweak 1: Open-World Pair-Masked Transition Store & Balanced Pair BCE
# =============================================================================


class OpenWorldTransitionStore:
    """Open-world relational store enforcing P2 (absence-as-refutation).

    Unlike `phase_a_core.EpisodicTransitionStore.build_masks` (which marks an entire
    row `avail[a, s] = True`, turning unobserved co-true targets into 0.0 negatives),
    this store maintains explicit `(pos_pairs, explicit_neg_pairs)` so unobserved
    in-type pairs stay strictly `UNKNOWN (U)` during consolidation.
    """

    BYTES_PER_PAIR = 16

    def __init__(self) -> None:
        # (rel_id, subj_id) -> set[target_id]
        self.pos_pairs: dict[tuple[int, int], set[int]] = {}
        self.explicit_neg_pairs: dict[tuple[int, int], set[int]] = {}
        # Raw per-source multiplicity tracking (Phase C "hen->bird" guard)
        self._raw_src_vals: dict[tuple[int, int, int], set[int]] = {}
        self.rel_multi_co_count: dict[int, int] = {}
        self.rel_single_obs_count: dict[int, int] = {}

    def record_positive(
        self,
        subj: int,
        rel: int,
        obj: int,
        *,
        source_id: int = 0,
    ) -> None:
        r, s, t = int(rel), int(subj), int(obj)
        self.pos_pairs.setdefault((r, s), set()).add(t)
        # If previously refuted (e.g., corrected by direct probe), remove from explicit negs
        if (r, s) in self.explicit_neg_pairs:
            self.explicit_neg_pairs[(r, s)].discard(t)
        # Track raw per-source multiplicity
        rk = (r, int(source_id), s)
        prev = self._raw_src_vals.get(rk)
        if prev is None:
            self._raw_src_vals[rk] = {t}
            self.rel_single_obs_count[r] = self.rel_single_obs_count.get(r, 0) + 1
        elif t not in prev:
            if len(prev) == 1:
                self.rel_multi_co_count[r] = self.rel_multi_co_count.get(r, 0) + 1
            prev.add(t)

    def record_refutation(self, subj: int, rel: int, obj: int) -> None:
        """Record an explicit verified refutation or failed probe (confirmed False)."""
        r, s, t = int(rel), int(subj), int(obj)
        if (r, s) in self.pos_pairs:
            self.pos_pairs[(r, s)].discard(t)
        self.explicit_neg_pairs.setdefault((r, s), set()).add(t)

    def is_multi_valued(self, rel: int) -> bool:
        return self.rel_multi_co_count.get(int(rel), 0) >= 1

    def is_inferred_functional(self, rel: int, min_obs: int = 2) -> bool:
        r = int(rel)
        return self.rel_single_obs_count.get(r, 0) >= min_obs and not self.is_multi_valued(r)

    def build_pair_masks(
        self,
        n_rel: int,
        n_ent: int,
        *,
        functional_rels: set[int] | None = None,
        out_of_type_neg_mask: torch.Tensor | None = None,
        closed_world_row_ablation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pos_mask, neg_mask)` bool tensors of shape `(n_rel, n_ent, n_ent)`.

        Under default open-world mode (`closed_world_row_ablation=False`):
          - `pos_mask[r, s, t] = True` iff `(s, r, t)` is a confirmed positive.
          - `neg_mask[r, s, t] = True` ONLY for:
              (1) explicit verified refutations / failed probes,
              (2) functional (`deg = 1`) exclusions for `r in functional_rels`,
              (3) out-of-type pairs supplied by emergent operator-response typing.
          - All other unobserved in-type pairs have `pos_mask = neg_mask = False` (U).
        """
        pos_mask = torch.zeros((n_rel, n_ent, n_ent), dtype=torch.bool)
        neg_mask = torch.zeros((n_rel, n_ent, n_ent), dtype=torch.bool)
        func_set = functional_rels if functional_rels is not None else {
            r for r in range(n_rel) if self.is_inferred_functional(r)
        }

        for (r, s), targets in self.pos_pairs.items():
            if r >= n_rel or s >= n_ent:
                continue
            valid_ts = [t for t in targets if 0 <= t < n_ent]
            if not valid_ts:
                continue
            if closed_world_row_ablation:
                # Reproduces the exact phase_a_core.py row-dense avail[a, s] closed-world bug!
                neg_mask[r, s, :] = True
            for t in valid_ts:
                pos_mask[r, s, t] = True
                neg_mask[r, s, t] = False
            if (not closed_world_row_ablation) and (r in func_set) and len(valid_ts) == 1:
                # Single-valued (deg=1) functional exclusion over observed entities
                neg_mask[r, s, :] = True
                neg_mask[r, s, valid_ts[0]] = False

        for (r, s), neg_targets in self.explicit_neg_pairs.items():
            if r >= n_rel or s >= n_ent:
                continue
            for t in neg_targets:
                if 0 <= t < n_ent and not pos_mask[r, s, t]:
                    neg_mask[r, s, t] = True

        if out_of_type_neg_mask is not None and not closed_world_row_ablation:
            oot = out_of_type_neg_mask[:n_rel, :n_ent, :n_ent].bool()
            neg_mask = neg_mask | (oot & (~pos_mask))

        # Safety invariant: never mark a confirmed positive as negative
        neg_mask = neg_mask & (~pos_mask)
        return pos_mask, neg_mask

    def retained_bytes(self) -> int:
        n_pos = sum(len(v) for v in self.pos_pairs.values())
        n_neg = sum(len(v) for v in self.explicit_neg_pairs.values())
        return (n_pos + n_neg) * self.BYTES_PER_PAIR


def open_world_balanced_bce(
    logits: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
) -> torch.Tensor:
    """Open-world pair-masked balanced BCE over `(R, S, N)` logits.

    Unobserved pairs where `~pos_mask & ~neg_mask` contribute EXACTLY ZERO gradient!
    Returns a 1D tensor of shape `(R,)` with per-relation loss.
    """
    pos = pos_mask.float()
    neg = neg_mask.float()
    pos_cnt = pos.flatten(1).sum(1)
    neg_cnt = neg.flatten(1).sum(1)

    has_pos = (pos_cnt > 0.0).float()
    has_neg = (neg_cnt > 0.0).float()

    lp = (F.softplus(-logits) * pos).flatten(1).sum(1) / pos_cnt.clamp(min=1.0)
    ln = (F.softplus(logits) * neg).flatten(1).sum(1) / neg_cnt.clamp(min=1.0)

    denom = (has_pos + has_neg).clamp(min=1.0)
    return (lp * has_pos + ln * has_neg) / denom


def rms_normalize(x: torch.Tensor) -> torch.Tensor:
    """Track 3 RMS=1 normalization (||x||_2 = sqrt(d)) or L2 normalization helper."""
    return F.normalize(x, dim=-1, eps=1e-8)


# =============================================================================
# 2. Tweak 2: Decoupled Dynamically Expandable DynamicViews3Core (H = 32-64)
# =============================================================================


class SensoryFrobeniusAdapter(nn.Module):
    """Track 3 zero-SVD Frobenius-L2 regularized sensory-to-code adapter (NO sparse48!).

    Maps perceptual feature vectors `z in R^{pz}` into the core's entity code space `R^d`
    via a Frobenius-L2 regularized linear projection (optionally with a residual nonlinear
    branch for `nl` views), supporting replay-free closed-form ridge calibration.
    """

    def __init__(self, pz: int, d: int, kind: str = "lin", seed: int = 0) -> None:
        super().__init__()
        self.pz = int(pz)
        self.d = int(d)
        self.kind = kind
        g = torch.Generator().manual_seed(seed)
        if pz > 0:
            self.W = nn.Parameter(torch.randn(pz, d, generator=g) / math.sqrt(max(1, pz)))
            self.b = nn.Parameter(torch.zeros(d))
            if kind == "nl":
                self.W1 = nn.Parameter(torch.randn(pz, d, generator=g) / math.sqrt(max(1, pz)))
                self.b1 = nn.Parameter(torch.zeros(d))
                self.W2 = nn.Parameter(torch.randn(d, d, generator=g) / math.sqrt(max(1, d)))
                self.b2 = nn.Parameter(torch.zeros(d))
        else:
            self.register_parameter("W", None)
            self.register_parameter("b", None)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.pz <= 0 or self.W is None or self.b is None:
            raise RuntimeError("SensoryFrobeniusAdapter called with pz == 0")
        lin = F.normalize(z @ self.W + self.b, dim=-1, eps=1e-8)
        if self.kind != "nl":
            return lin
        nl = F.normalize(torch.relu(z @ self.W1 + self.b1) @ self.W2 + self.b2, dim=-1, eps=1e-8)
        return F.normalize(lin + nl, dim=-1, eps=1e-8)

    def fit_frobenius_ridge(
        self,
        Z: torch.Tensor,
        E_targets: torch.Tensor,
        lam: float = 0.01,
        *,
        fit_bias: bool = True,
    ) -> None:
        """Closed-form zero-SVD Frobenius-L2 ridge fit aligning sensory vectors to core codes.

        When `fit_bias=False` (for pre-centred orthogonal `src.senses.Joint` blocks), sets `b = 0`
        so modality blocks (e.g. sight vs. hearing) decouple orthogonally with zero cross-sense
        intercept drift under unbalanced modality surges!
        """
        if self.pz <= 0 or self.W is None or self.b is None or Z.shape[0] < 2:
            return
        with torch.no_grad():
            if not fit_bias:
                reg = lam * torch.eye(self.pz, dtype=Z.dtype)
                sol = torch.linalg.solve(Z.T @ Z + reg, Z.T @ E_targets)
                self.W.copy_(sol)
                self.b.zero_()
                if self.kind == "nl":
                    self.W1.zero_()
                    self.b1.zero_()
                    self.W2.zero_()
                    self.b2.zero_()
                return
            ones = torch.ones((Z.shape[0], 1), dtype=Z.dtype)
            Xa = torch.cat([Z, ones], dim=1)  # (M, pz + 1)
            reg = lam * torch.eye(self.pz + 1, dtype=Z.dtype)
            reg[-1, -1] = 1e-6
            sol = torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ E_targets)
            self.W.copy_(sol[:-1])
            self.b.copy_(sol[-1])

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))


class DynamicViews3SingleView(nn.Module):
    """Decoupled, dynamically expandable views3 single view (`lin` or `nl`, H = 32-64).

    Key upgrades over `phase_a_core.Views3SingleView`:
      - Entity table `E_table` in R^{N_cur x d} is DECOUPLED from fixed `z` (supports
        perceptual entities initialized via `SensoryFrobeniusAdapter` AND purely verbal
        entities with `z = None` docked via A3 K-branch multi-start docking).
      - Relation rows `(kcode, kbias)` append dynamically with ZERO drift on old slots.
      - Basis capacity restored to `H = 32` (configurable `32-64`) for multi-factor capacity.
    """

    def __init__(
        self,
        kind: str,
        *,
        d: int = 64,
        k: int = 4,
        h: int = 32,
        pz: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.d = int(d)
        self.k = int(k)
        self.h = int(h)
        self.pz = int(pz)
        self.seed = int(seed)
        self._g = torch.Generator().manual_seed(seed)
        self._noise_g = torch.Generator().manual_seed(seed + 9001)
        self.sigma: float = 0.0

        self.sensory_adapter = SensoryFrobeniusAdapter(pz=pz, d=d, kind=kind, seed=seed + 101)
        self.B = nn.Parameter(torch.randn(h, d, d, generator=self._g) / math.sqrt(d))
        self.E_table = nn.Parameter(torch.empty((0, d), dtype=torch.float32))
        self.kcode = nn.Parameter(torch.empty((0, k, 2 * h), dtype=torch.float32))
        self.kbias = nn.Parameter(torch.empty((0, k), dtype=torch.float32))

    @property
    def n_ent(self) -> int:
        return int(self.E_table.shape[0])

    @property
    def n_rel(self) -> int:
        return int(self.kcode.shape[0])

    @property
    def E(self) -> torch.Tensor:
        if self.E_table.shape[0] == 0:
            return self.E_table
        return F.normalize(self.E_table, dim=-1, eps=1e-8)

    def compile_M(self, rels: torch.Tensor | None = None) -> torch.Tensor:
        c = self.kcode if rels is None else self.kcode[rels]
        nr = int(c.shape[0])
        if nr == 0:
            return torch.empty((0, self.k, self.d, self.d), dtype=self.B.dtype)
        rk = nr * self.k
        Bf = self.B.reshape(self.h, self.d * self.d)
        Bb = self.B.transpose(1, 2).contiguous().reshape(self.h, self.d * self.d)
        M = c[..., : self.h].reshape(rk, self.h) @ Bf + c[..., self.h :].reshape(rk, self.h) @ Bb
        return M.reshape(nr, self.k, self.d, self.d).contiguous()

    def logits_all(self, rels: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        E = self.E
        M = self.compile_M(rels)
        Es = E[src]  # (S, d)
        q = torch.matmul(Es.unsqueeze(0).unsqueeze(0), M.transpose(-1, -2))  # (nr, k, S, d)
        s = torch.matmul(q, E.T) + self.kbias[rels][:, :, None, None]        # (nr, k, S, N)
        if self.training and self.sigma > 0.0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), generator=self._noise_g)
        return torch.logsumexp(s, dim=1)

    def _append_entity_row(self, row: torch.Tensor) -> int:
        row_norm = F.normalize(row.detach().reshape(1, self.d).float(), dim=-1, eps=1e-8)
        with torch.no_grad():
            if self.E_table.shape[0] == 0:
                new_E = row_norm
            else:
                new_E = torch.cat([self.E_table.detach(), row_norm], dim=0)
            self.E_table = nn.Parameter(new_E.contiguous())
        return int(self.E_table.shape[0] - 1)

    def add_entity_perceptual(self, z: torch.Tensor) -> int:
        """Initialize a new entity slot from perceptual norm vector `z` (zero old drift)."""
        with torch.no_grad():
            zv = z.detach().float().reshape(1, self.pz)
            code = self.sensory_adapter(zv).squeeze(0)
        return self._append_entity_row(code)

    def add_entity_verbal(
        self,
        pos_anchor_edges: list[tuple[int, int, bool]],
        neg_anchor_edges: list[tuple[int, int, bool]] | None = None,
        *,
        steps: int = 35,
        lr: float = 0.08,
        seed: int = 0,
    ) -> int:
        """Initialize & dock a purely verbal/abstract entity (`z = None`) via A3 anchor-outward
        K-branch multi-start docking against frozen existing codes & operators (0.0 old drift).

        Each edge tuple is `(rel_id, anchor_entity_id, is_fwd)`:
          - `is_fwd=True`: `(anchor_entity, rel_id, new_entity)`
          - `is_fwd=False`: `(new_entity, rel_id, anchor_entity)` (e.g., `dax is_a bird`)
        """
        neg_edges = neg_anchor_edges or []
        if not pos_anchor_edges or self.n_ent == 0 or self.n_rel == 0:
            g = torch.Generator().manual_seed(seed + self.n_ent * 31 + 7)
            return self._append_entity_row(torch.randn(self.d, generator=g))

        with torch.no_grad():
            E_frozen = self.E.detach()
            M_frozen = self.compile_M().detach()
            b_frozen = self.kbias.detach()

        valid_pos = [
            (r, E_frozen[nb], is_fwd)
            for (r, nb, is_fwd) in pos_anchor_edges
            if 0 <= r < self.n_rel and 0 <= nb < self.n_ent
        ]
        valid_neg = [
            (r, E_frozen[nb], is_fwd)
            for (r, nb, is_fwd) in neg_edges
            if 0 <= r < self.n_rel and 0 <= nb < self.n_ent
        ]
        if not valid_pos:
            g = torch.Generator().manual_seed(seed + self.n_ent * 31 + 13)
            return self._append_entity_row(torch.randn(self.d, generator=g))

        def score_pair(ca: torch.Tensor, cb: torch.Tensor, ri: int) -> torch.Tensor:
            qa = torch.einsum("d,kdc->kc", ca, M_frozen[ri])
            lk = (qa * cb.unsqueeze(0)).sum(dim=-1) + b_frozen[ri]
            return torch.logsumexp(lk, dim=-1)

        def dock_loss(ev_raw: torch.Tensor) -> torch.Tensor:
            ev = F.normalize(ev_raw, dim=-1, eps=1e-8)
            pl = torch.zeros(())
            for ri, nb_c, is_fwd in valid_pos:
                lg = score_pair(nb_c, ev, ri) if is_fwd else score_pair(ev, nb_c, ri)
                pl = pl + F.softplus(-lg)
            pl = pl / float(len(valid_pos))
            if valid_neg:
                nl = torch.zeros(())
                for ri, nb_c, is_fwd in valid_neg:
                    lg = score_pair(nb_c, ev, ri) if is_fwd else score_pair(ev, nb_c, ri)
                    nl = nl + F.softplus(lg)
                return 0.5 * (pl + nl / float(len(valid_neg)))
            return pl

        # K-branch multi-start candidates from first anchor edge + deterministic random
        cands: list[torch.Tensor] = []
        r0, nb0, fwd0 = valid_pos[0]
        with torch.no_grad():
            for k_idx in range(self.k):
                Mk = M_frozen[r0, k_idx]
                proj = (nb0 @ Mk) if fwd0 else (Mk @ nb0)
                cands.append(F.normalize(proj, dim=-1, eps=1e-8))
        g = torch.Generator().manual_seed(seed + self.n_ent * 17 + 3)
        cands.append(F.normalize(torch.randn(self.d, generator=g), dim=-1, eps=1e-8))

        with torch.no_grad():
            best_init = min(cands, key=lambda c: float(dock_loss(c).item()))
        ev_param = best_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([ev_param], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = dock_loss(ev_param)
            loss.backward()
            opt.step()
        return self._append_entity_row(ev_param.detach())

    def add_relation(
        self,
        *,
        init_mode: Literal["random", "inverse", "copy"] = "random",
        partner_rel: int | None = None,
        seed: int = 0,
    ) -> int:
        """Append a new relation row `(kcode, kbias)` with ZERO drift on existing relations."""
        with torch.no_grad():
            if init_mode == "inverse" and partner_rel is not None and 0 <= partner_rel < self.n_rel:
                # Exact algebraic transpose M_new = M_partner^T via swapping (cf, cb)!
                p_code = self.kcode.detach()[partner_rel]  # (K, 2*H)
                cf = p_code[:, : self.h]
                cb = p_code[:, self.h :]
                new_c = torch.cat([cb, cf], dim=-1).unsqueeze(0)
                new_b = self.kbias.detach()[partner_rel : partner_rel + 1].clone()
            elif init_mode == "copy" and partner_rel is not None and 0 <= partner_rel < self.n_rel:
                new_c = self.kcode.detach()[partner_rel : partner_rel + 1].clone()
                new_b = self.kbias.detach()[partner_rel : partner_rel + 1].clone()
            else:
                g = torch.Generator().manual_seed(seed + self.n_rel * 97 + 19)
                new_c = torch.randn(1, self.k, 2 * self.h, generator=g) / math.sqrt(2 * self.h)
                new_b = torch.zeros(1, self.k, dtype=torch.float32)

            if self.n_rel == 0:
                cat_c = new_c
                cat_b = new_b
            else:
                cat_c = torch.cat([self.kcode.detach(), new_c], dim=0)
                cat_b = torch.cat([self.kbias.detach(), new_b], dim=0)
            self.kcode = nn.Parameter(cat_c.contiguous())
            self.kbias = nn.Parameter(cat_b.contiguous())
        return int(self.n_rel - 1)


def _lin_poe_mix(lgs: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    stacked = torch.stack(lgs, dim=-2)
    log_w = torch.log(w.clamp(min=1e-12))[..., :, None]
    log_p = torch.logsumexp(log_w - F.softplus(-stacked), dim=-2)
    log_q = torch.logsumexp(log_w - F.softplus(stacked), dim=-2)
    return log_p - log_q


class DynamicViews3Core:
    """Unified open-world, dynamically expandable 3-view `views3` core (`lin_0, nl_0, lin_1`).

    Defaults to `d = 64, K = 4, H = 32` (`~2.2 MB` total persistent footprint, `<< 5 MB`),
    supports open-world pair-masked consolidation, perceptual + verbal dynamic entity growth,
    dynamic relation appends (including zero-shot `inverse_of` `(cf, cb)` swaps), and
    per-core operator-response profiles for emergent typing.
    """

    def __init__(
        self,
        *,
        d: int = 64,
        k: int = 4,
        h: int = 32,
        pz: int = 0,
        seed: int = 0,
        closed_world_row_ablation: bool = False,
    ) -> None:
        self.d = int(d)
        self.k = int(k)
        self.h = int(h)
        self.pz = int(pz)
        self.seed = int(seed)
        self.closed_world_row_ablation = bool(closed_world_row_ablation)
        self.views = [
            DynamicViews3SingleView("lin", d=d, k=k, h=h, pz=pz, seed=seed + 11),
            DynamicViews3SingleView("nl", d=d, k=k, h=h, pz=pz, seed=seed + 23),
            DynamicViews3SingleView("lin", d=d, k=k, h=h, pz=pz, seed=seed + 37),
        ]
        # Per-relation view weights (R_cur, 3)
        self.view_weights = torch.empty((0, 3), dtype=torch.float32)
        self.rel_obs_count: list[int] = []
        self.update_steps_total: int = 0
        # Cached compiled views: list of (E, M, b)
        self._compiled: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._compile_dirty: bool = True

    @property
    def n_ent(self) -> int:
        return self.views[0].n_ent

    @property
    def n_rel(self) -> int:
        return self.views[0].n_rel

    def _invalidate(self) -> None:
        self._compile_dirty = True

    def ensure_compiled(self) -> None:
        if not self._compile_dirty:
            return
        with torch.no_grad():
            self._compiled = [
                (v.E.detach().clone(), v.compile_M().detach().clone(), v.kbias.detach().clone())
                for v in self.views
            ]
        self._compile_dirty = False

    def add_entity_perceptual(self, z: np.ndarray | torch.Tensor) -> int:
        zt = torch.as_tensor(z, dtype=torch.float32)
        idx = -1
        for v in self.views:
            idx = v.add_entity_perceptual(zt)
        self._invalidate()
        return idx

    def add_entity_verbal(
        self,
        pos_anchor_edges: list[tuple[int, int, bool]],
        neg_anchor_edges: list[tuple[int, int, bool]] | None = None,
        *,
        steps: int = 35,
        lr: float = 0.08,
    ) -> int:
        idx = -1
        for vi, v in enumerate(self.views):
            idx = v.add_entity_verbal(
                pos_anchor_edges,
                neg_anchor_edges,
                steps=steps,
                lr=lr,
                seed=self.seed + vi * 131,
            )
        self._invalidate()
        return idx

    def add_relation(
        self,
        *,
        init_mode: Literal["random", "inverse", "copy"] = "random",
        partner_rel: int | None = None,
    ) -> int:
        r_idx = -1
        for vi, v in enumerate(self.views):
            r_idx = v.add_relation(init_mode=init_mode, partner_rel=partner_rel, seed=self.seed + vi * 257)
        if partner_rel is not None and 0 <= partner_rel < self.view_weights.shape[0] and init_mode in ("inverse", "copy"):
            new_w = self.view_weights[partner_rel : partner_rel + 1].clone()
            obs_c = self.rel_obs_count[partner_rel]
        else:
            new_w = torch.full((1, 3), 1.0 / 3.0, dtype=torch.float32)
            obs_c = 0
        if self.view_weights.shape[0] == 0:
            self.view_weights = new_w
        else:
            self.view_weights = torch.cat([self.view_weights, new_w], dim=0)
        self.rel_obs_count.append(obs_c)
        self._invalidate()
        return r_idx

    def consolidate(
        self,
        store: OpenWorldTransitionStore,
        *,
        functional_rels: set[int] | None = None,
        out_of_type_neg_mask: torch.Tensor | None = None,
        steps: int = 45,
        lr: float = 0.02,
        weight_decay: float = 1e-4,
        freeze_old_entities: int = 0,
        freeze_old_relations: int = 0,
        freeze_basis: bool = False,
        sensory_pairs: tuple[torch.Tensor, list[int]] | None = None,
        fit_sensory_bias: bool = True,
    ) -> dict[str, float]:
        """Consolidate observed pairs into all 3 views using open-world pair-masked BCE."""
        if self.n_ent == 0 or self.n_rel == 0:
            return {"loss": 0.0, "pos_pairs": 0.0, "neg_pairs": 0.0}

        pos_mask, neg_mask = store.build_pair_masks(
            self.n_rel,
            self.n_ent,
            functional_rels=functional_rels,
            out_of_type_neg_mask=out_of_type_neg_mask,
            closed_world_row_ablation=self.closed_world_row_ablation,
        )
        active_rels = [
            r for r in range(self.n_rel)
            if bool(pos_mask[r].any()) or bool(neg_mask[r].any())
        ]
        if not active_rels:
            return {"loss": 0.0, "pos_pairs": 0.0, "neg_pairs": 0.0}

        rels_t = torch.tensor(active_rels, dtype=torch.long)
        all_src = torch.arange(self.n_ent, dtype=torch.long)
        pm_sub = pos_mask[rels_t]
        nm_sub = neg_mask[rels_t]

        # Update observation counts
        for r in active_rels:
            self.rel_obs_count[r] = int(pos_mask[r].sum().item() + neg_mask[r].sum().item())

        final_losses: list[float] = []
        for vi, v in enumerate(self.views):
            v.train()
            v.sigma = 0.15 if steps >= 20 else 0.0
            params = [v.E_table, v.kcode, v.kbias] if freeze_basis else [v.B, v.E_table, v.kcode, v.kbias]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            loss_val = 0.0
            for step_i in range(steps):
                v.sigma = 0.15 * max(0.0, 1.0 - step_i / max(1, steps))
                opt.zero_grad()
                lgs = v.logits_all(rels_t, all_src)  # (R_act, N, N)
                per_r = open_world_balanced_bce(lgs, pm_sub, nm_sub)
                loss = per_r.mean()
                loss.backward()
                if freeze_old_entities > 0 and v.E_table.grad is not None:
                    v.E_table.grad[:freeze_old_entities].zero_()
                if freeze_old_relations > 0:
                    if v.kcode.grad is not None:
                        v.kcode.grad[:freeze_old_relations].zero_()
                    if v.kbias.grad is not None:
                        v.kbias.grad[:freeze_old_relations].zero_()
                opt.step()
                loss_val = float(loss.detach().item())
            v.sigma = 0.0
            v.eval()
            final_losses.append(loss_val)

            # Optional zero-SVD Frobenius-L2 sensory adapter alignment to learned E_table
            if sensory_pairs is not None and v.pz > 0:
                Z_all, ent_ids = sensory_pairs
                if len(ent_ids) >= 2:
                    with torch.no_grad():
                        E_t = v.E[torch.tensor(ent_ids, dtype=torch.long)].detach()
                    v.sensory_adapter.fit_frobenius_ridge(Z_all.float(), E_t, lam=0.01, fit_bias=fit_sensory_bias)

        # Update per-relation view routing weights from held-in pair loss (Fixed Share smoothed)
        with torch.no_grad():
            for idx_r, r in enumerate(active_rels):
                v_losses = []
                for v in self.views:
                    lg_r = v.logits_all(torch.tensor([r], dtype=torch.long), all_src)
                    lr_val = float(open_world_balanced_bce(lg_r, pos_mask[r : r + 1], neg_mask[r : r + 1]).item())
                    v_losses.append(lr_val)
                min_l = min(v_losses)
                unnorm = [math.exp(-2.0 * (lv - min_l)) for lv in v_losses]
                z_w = sum(unnorm)
                self.view_weights[r] = torch.tensor([u / z_w for u in unnorm], dtype=torch.float32)

        self.update_steps_total += steps
        self._invalidate()
        return {
            "loss": float(sum(final_losses) / len(final_losses)),
            "pos_pairs": float(pos_mask.sum().item()),
            "neg_pairs": float(neg_mask.sum().item()),
        }

    def pair_logits(self, rel: int, src_ids: list[int] | torch.Tensor) -> torch.Tensor:
        """Return mixed logits of shape `(len(src_ids), n_ent)` for relation `rel`."""
        self.ensure_compiled()
        if rel < 0 or rel >= self.n_rel or self.n_ent == 0:
            return torch.zeros((len(src_ids), self.n_ent), dtype=torch.float32)
        src_t = torch.as_tensor(src_ids, dtype=torch.long)
        with torch.no_grad():
            lgs = []
            for E, M, b in self._compiled:
                q = torch.matmul(E[src_t].unsqueeze(0), M[rel].transpose(-1, -2))  # (K, S, D)
                bs = torch.matmul(q, E.T) + b[rel][:, None, None]                  # (K, S, N)
                lgs.append(torch.logsumexp(bs, dim=0))                             # (S, N)
            w = self.view_weights[rel]  # (3,)
            return _lin_poe_mix(lgs, w)

    def score_pair(self, rel: int, subj: int, obj: int) -> float:
        lg = self.pair_logits(rel, [subj])
        return float(lg[0, obj].item())

    def predict_pair_status(
        self,
        rel: int,
        subj: int,
        obj: int,
        *,
        tau_pos: float = 0.60,
        tau_neg: float = -0.60,
    ) -> tuple[Literal["SUPPORTED", "OPPOSED", "UNKNOWN"], float]:
        if rel >= self.n_rel or self.rel_obs_count[rel] == 0:
            return "UNKNOWN", 0.0
        sc = self.score_pair(rel, subj, obj)
        if sc >= tau_pos:
            return "SUPPORTED", sc
        if sc <= tau_neg:
            return "OPPOSED", sc
        return "UNKNOWN", sc

    def top_candidates(
        self,
        rel: int,
        subj: int,
        *,
        top_k: int = 6,
        allowed_targets: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        lg = self.pair_logits(rel, [subj])[0].numpy()
        cands = []
        for idx, val in enumerate(lg):
            if allowed_targets is not None and idx not in allowed_targets:
                continue
            cands.append((int(idx), float(val)))
        cands.sort(key=lambda t: (-t[1], t[0]))
        return cands[:top_k]

    def entity_code_numpy(self, ent_id: int) -> np.ndarray:
        """Mean normalized entity code across views (for within-core similarity / lure prior)."""
        self.ensure_compiled()
        if ent_id < 0 or ent_id >= self.n_ent:
            return np.zeros(self.d, dtype=np.float32)
        vecs = [E[ent_id].numpy() for E, _, _ in self._compiled]
        v = np.mean(vecs, axis=0)
        nrm = float(np.linalg.norm(v))
        return (v / nrm) if nrm > 1e-8 else v

    def operator_response_profiles(self) -> np.ndarray:
        """Compute strictly within-core operator-response profile per entity:
        `[ ||M_r E_e||_2, ||M_r^T E_e||_2 ]` averaged over K branches and views (`(N, 2*R)`).
        """
        self.ensure_compiled()
        if self.n_ent == 0 or self.n_rel == 0:
            return np.zeros((self.n_ent, 2 * self.n_rel), dtype=np.float32)
        with torch.no_grad():
            acc = torch.zeros((self.n_ent, 2 * self.n_rel), dtype=torch.float32)
            for E, M, _ in self._compiled:
                # M: (R, K, D, D), E: (N, D)
                # Forward response: M_r E_e -> (R, K, N, D)
                fwd = torch.einsum("rkij,nj->rkni", M, E).norm(dim=-1).mean(dim=1)  # (R, N)
                bwd = torch.einsum("rkji,nj->rkni", M, E).norm(dim=-1).mean(dim=1)  # (R, N)
                prof = torch.cat([fwd.T, bwd.T], dim=1)  # (N, 2*R)
                acc = acc + prof
            acc = acc / float(len(self._compiled))
        return acc.numpy().astype(np.float32)

    def persistent_bytes_breakdown(self) -> dict[str, int]:
        basis_b = sum(v.B.numel() * v.B.element_size() for v in self.views)
        e_b = sum(v.E_table.numel() * v.E_table.element_size() for v in self.views)
        k_b = sum(
            v.kcode.numel() * v.kcode.element_size() + v.kbias.numel() * v.kbias.element_size()
            for v in self.views
        )
        sens_b = sum(v.sensory_adapter.persistent_bytes() for v in self.views)
        w_b = int(self.view_weights.numel() * self.view_weights.element_size())
        return {
            "basis_B": int(basis_b),
            "E_table": int(e_b),
            "kcode_kbias": int(k_b),
            "sensory_adapters": int(sens_b),
            "routing_w": int(w_b),
            "total": int(basis_b + e_b + k_b + sens_b + w_b),
        }


# =============================================================================
# 3. Past Component #2: Operator-Response Emergent Typing (`resp-shared-parsimony`)
# =============================================================================


class OperatorResponseTypeClusterer:
    """Emergent entity typing from within-core operator-response geometry (`resp-shared-parsimony`).

    Restores `docs/set-types-geometry-v1-results.md`:
      - Reads ONLY within-core operator-response profiles `[||M_r E_e||, ||M_r^T E_e||]`
        (never across seeds, never ground-truth type labels).
      - Learns a compact shared pool of `J` type prototypes + per-relation source/target
        parsimony-narrowed gates.
      - Supplies:
          (a) Category-mistake rejection (`"is happiness made_of wood?"`),
          (b) Out-of-type negatives for Tweak 1 open-world consolidation,
          (c) Unlabeled emergent domain buckets `(type_cluster, rel_family)` for BOCPD,
          (d) Zero-shot type reuse on new relations from 1-2 positive examples.
    """

    def __init__(self, n_types: int = 8, parsimony_margin: float = 0.72, seed: int = 0) -> None:
        self.n_types = int(n_types)
        self.parsimony_margin = float(parsimony_margin)
        self.seed = int(seed)
        self.centroids: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.entity_clusters: dict[int, int] = {}
        self.rel_src_types: dict[int, set[int]] = {}
        self.rel_tgt_types: dict[int, set[int]] = {}
        self.rel_families: dict[int, int] = {}
        self._last_profiles: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def _row_normalize(X: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(nrm, 1e-8)

    def fit_from_core(
        self,
        profiles: np.ndarray,
        pos_mask: torch.Tensor,
        *,
        extra_structural_sigs: np.ndarray | None = None,
    ) -> None:
        """Cluster entities deterministically in response space and bind parsimony gates."""
        n_ent = int(profiles.shape[0])
        n_rel = int(pos_mask.shape[0])
        if n_ent == 0:
            return
        if extra_structural_sigs is not None and extra_structural_sigs.shape[0] == n_ent:
            feat = np.concatenate([self._row_normalize(profiles), self._row_normalize(extra_structural_sigs)], axis=1)
        else:
            feat = self._row_normalize(profiles)
        feat = self._row_normalize(feat).astype(np.float32)
        self._last_profiles = feat

        k_eff = min(self.n_types, max(1, n_ent))
        # Deterministic farthest-first initialization + 15 Lloyd iterations (zero RNG drift!)
        centers = np.zeros((k_eff, feat.shape[1]), dtype=np.float32)
        centers[0] = feat[0]
        for ci in range(1, k_eff):
            sims = feat @ centers[:ci].T
            max_sim = sims.max(axis=1)
            next_idx = int(np.argmin(max_sim))
            centers[ci] = feat[next_idx]

        labels = np.zeros(n_ent, dtype=np.int64)
        for _ in range(15):
            sims = feat @ centers.T
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels) and _ > 0:
                break
            labels = new_labels
            for ci in range(k_eff):
                members = feat[labels == ci]
                if len(members) > 0:
                    c = members.mean(axis=0)
                    nrm = float(np.linalg.norm(c))
                    centers[ci] = c / max(nrm, 1e-8)

        self.centroids = centers
        self.entity_clusters = {int(i): int(labels[i]) for i in range(n_ent)}

        # Bind each relation's source & target shared type gates with parsimony narrowness pressure:
        # keep only type clusters that actually participate (and have non-trivial support share)
        pm = pos_mask.numpy()
        self.rel_src_types.clear()
        self.rel_tgt_types.clear()
        for r in range(n_rel):
            srcs, tgts = np.where(pm[r])
            if len(srcs) == 0:
                continue
            src_counts: dict[int, int] = {}
            tgt_counts: dict[int, int] = {}
            for s in srcs:
                c = self.entity_clusters[int(s)]
                src_counts[c] = src_counts.get(c, 0) + 1
            for t in tgts:
                c = self.entity_clusters[int(t)]
                tgt_counts[c] = tgt_counts.get(c, 0) + 1
            # Parsimony (set-types-geometry-v1 Finding 2): exclude unobserved off-type clusters
            # (`cnt == 0`) while NEVER deleting a cluster with confirmed positive observations (`cnt >= 1`).
            self.rel_src_types[r] = {c for c, cnt in src_counts.items() if cnt >= 1}
            self.rel_tgt_types[r] = {c for c, cnt in tgt_counts.items() if cnt >= 1}

        # Relation family buckets: canonical signature of (frozenset(src_types), frozenset(tgt_types))
        sig_to_fam: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        self.rel_families.clear()
        for r in range(n_rel):
            sig = (tuple(sorted(self.rel_src_types.get(r, ()))), tuple(sorted(self.rel_tgt_types.get(r, ()))))
            if sig not in sig_to_fam:
                sig_to_fam[sig] = len(sig_to_fam)
            self.rel_families[r] = sig_to_fam[sig]

    def bind_new_relation_zero_shot(self, rel_id: int, example_pairs: list[tuple[int, int]]) -> None:
        """Zero-shot reuse of existing shared type pool for a newly introduced relation."""
        if not example_pairs:
            return
        s_types = {self.entity_clusters[s] for s, _ in example_pairs if s in self.entity_clusters}
        t_types = {self.entity_clusters[t] for _, t in example_pairs if t in self.entity_clusters}
        if s_types:
            self.rel_src_types[int(rel_id)] = s_types
        if t_types:
            self.rel_tgt_types[int(rel_id)] = t_types
        self.rel_families[int(rel_id)] = len(self.rel_families) % 16

    def entity_type_bucket(self, ent_id: int) -> int:
        return self.entity_clusters.get(int(ent_id), 0)

    def relation_family_bucket(self, rel_id: int) -> int:
        return self.rel_families.get(int(rel_id), int(rel_id) % 16)

    def emergent_domain_bucket(self, ent_id: int, rel_id: int) -> int:
        """Deterministic unlabeled internal domain bucket replacing external `domain_id`."""
        return self.entity_type_bucket(ent_id) * 32 + self.relation_family_bucket(rel_id)

    def is_meaningful_pair(self, rel_id: int, subj_id: int, obj_id: int) -> tuple[bool, str]:
        """Reject category mistakes (`"is happiness made_of wood?"`) via shared type gates."""
        r = int(rel_id)
        if r not in self.rel_src_types or r not in self.rel_tgt_types:
            return True, "unprobed_relation"
        s_cl = self.entity_clusters.get(int(subj_id))
        t_cl = self.entity_clusters.get(int(obj_id))
        if s_cl is None or t_cl is None:
            return True, "untyped_entity"
        if s_cl not in self.rel_src_types[r]:
            return False, "source_category_mistake"
        if t_cl not in self.rel_tgt_types[r]:
            return False, "target_category_mistake"
        return True, "type_valid"

    def out_of_type_neg_mask(self, n_rel: int, n_ent: int) -> torch.Tensor:
        """Return bool mask `(n_rel, n_ent, n_ent)` marking strictly out-of-type pairs as False."""
        mask = torch.zeros((n_rel, n_ent, n_ent), dtype=torch.bool)
        for r in range(n_rel):
            st = self.rel_src_types.get(r)
            tt = self.rel_tgt_types.get(r)
            if not st or not tt:
                continue
            bad_s = [e for e in range(n_ent) if e in self.entity_clusters and self.entity_clusters[e] not in st]
            bad_t = [e for e in range(n_ent) if e in self.entity_clusters and self.entity_clusters[e] not in tt]
            if bad_s:
                mask[r, bad_s, :] = True
            if bad_t:
                mask[r, :, bad_t] = True
        return mask

    def persistent_bytes(self) -> int:
        c_bytes = int(self.centroids.nbytes)
        map_bytes = len(self.entity_clusters) * 8 + len(self.rel_src_types) * 24 + len(self.rel_tgt_types) * 24
        return c_bytes + map_bytes


# =============================================================================
# 4. Past Component #3: Provenance-Tracked Reversible `eq` Quotient Manager
# =============================================================================


@dataclass
class EqEdgeRecord:
    u: int
    v: int
    source_id: int
    tier: int
    active: bool = True
    disputed: bool = False


class ReversibleQuotientManager:
    """Provenance-tracked reversible equivalence relation (`eq`, $V / \\sim$).

    Raw entity handles (e.g., visual object, child word "bunny", adult word "rabbit",
    or homonym "bat" [animal] vs. "bat" [baseball]) keep their raw observations separate.
    Equivalence edges carry `(source_id, tier)` so:
      - C3 source retraction immediately splits false merges grounded in a discredited source;
      - Functional or disjoint-taxonomic contradictions automatically un-merge homonyms
        with 0% cross-contamination of each handle's separate facts!
    """

    def __init__(self, irreversible_ablation: bool = False) -> None:
        self.irreversible_ablation = bool(irreversible_ablation)
        self.edges: list[EqEdgeRecord] = []
        # Raw handle -> list of (rel_id, obj_id, polarity, source_id, tier)
        self.raw_assertions: dict[int, list[tuple[int, int, int, int, int]]] = {}
        # Irreversible ablation only: collapsed permanent map
        self._perm_union: dict[int, int] = {}
        self._quotient_rep: dict[int, int] = {}
        self._quotient_members: dict[int, set[int]] = {}
        self._all_handles: set[int] = set()

    def register_handle(self, handle_id: int) -> None:
        h = int(handle_id)
        self._all_handles.add(h)
        if h not in self._quotient_rep:
            self._quotient_rep[h] = h
            self._quotient_members[h] = {h}
            self._perm_union[h] = h

    def record_raw_assertion(
        self,
        handle_id: int,
        rel_id: int,
        obj_id: int,
        *,
        polarity: int = 1,
        source_id: int = 0,
        tier: int = PC.TIER_EXTERNAL,
    ) -> None:
        h = int(handle_id)
        self.register_handle(h)
        if self.irreversible_ablation:
            # Destructively writes onto the collapsed canonical ID — cannot cleanly un-merge later!
            h = self._perm_find(h)
        self.raw_assertions.setdefault(h, []).append((int(rel_id), int(obj_id), int(polarity), int(source_id), int(tier)))

    def _perm_find(self, x: int) -> int:
        while self._perm_union.get(x, x) != x:
            x = self._perm_union[x]
        return x

    def propose_eq(
        self,
        u: int,
        v: int,
        *,
        source_id: int,
        tier: int = PC.TIER_EXTERNAL,
        disjoint_kind_pairs: set[tuple[int, int]] | None = None,
        is_a_rel: int | None = None,
    ) -> tuple[bool, str]:
        """Propose equivalence `eq(u, v)` with provenance. Checks immediate disjoint-kind conflict."""
        u, v = int(u), int(v)
        self.register_handle(u)
        self.register_handle(v)
        if u == v:
            return True, "self_eq"

        # Check whether merging u and v immediately creates a disjoint-kind contradiction
        if (not self.irreversible_ablation) and disjoint_kind_pairs and is_a_rel is not None:
            u_kinds = self._kinds_for_class(self.canonical(u), is_a_rel)
            v_kinds = self._kinds_for_class(self.canonical(v), is_a_rel)
            for ku in u_kinds:
                for kv in v_kinds:
                    if (ku, kv) in disjoint_kind_pairs or (kv, ku) in disjoint_kind_pairs:
                        self.edges.append(EqEdgeRecord(u, v, int(source_id), int(tier), active=False, disputed=True))
                        return False, "disjoint_kind_conflict"

        self.edges.append(EqEdgeRecord(u, v, int(source_id), int(tier), active=True, disputed=False))
        if self.irreversible_ablation:
            ru, rv = self._perm_find(u), self._perm_find(v)
            if ru != rv:
                keep, drop = (ru, rv) if ru < rv else (rv, ru)
                self._perm_union[drop] = keep
                # Destructively merge raw assertions into `keep`
                self.raw_assertions.setdefault(keep, []).extend(self.raw_assertions.pop(drop, []))
        self._rebuild_quotient()
        return True, "merged"

    def _kinds_for_class(self, rep: int, is_a_rel: int) -> set[int]:
        kinds: set[int] = set()
        for m in self.members(rep):
            for r, o, pol, _, _ in self.raw_assertions.get(m, ()):
                if r == is_a_rel and pol > 0:
                    kinds.add(o)
        return kinds

    def retract_source(self, source_id: int) -> int:
        """C3 selective revision: deactivate all `eq` edges grounded in discredited `source_id`."""
        if self.irreversible_ablation:
            return 0  # Irreversible merge cannot undo collapsed handles!
        retracted = 0
        for e in self.edges:
            if e.active and e.source_id == int(source_id) and e.tier < PC.TIER_USER_FIAT:
                e.active = False
                retracted += 1
        if retracted > 0:
            self._rebuild_quotient()
        return retracted

    def check_and_split_contradictions(
        self,
        *,
        is_a_rel: int,
        disjoint_kind_pairs: set[tuple[int, int]],
    ) -> int:
        """Detect post-merge contradictions (e.g., homonym `bat_1` mammal vs `bat_2` tool)
        and retract the weakest bridging `eq` edge(s) to restore consistent quotient classes.
        """
        if self.irreversible_ablation:
            return 0
        splits = 0
        while True:
            conflict_found = False
            for rep, mems in list(self._quotient_members.items()):
                if len(mems) <= 1:
                    continue
                # Check if two distinct handles in this quotient hold disjoint kinds
                handle_kinds: dict[int, set[int]] = {}
                for m in mems:
                    ks = {o for (r, o, pol, _, _) in self.raw_assertions.get(m, ()) if r == is_a_rel and pol > 0}
                    if ks:
                        handle_kinds[m] = ks
                bad_pair = None
                hlist = sorted(handle_kinds.keys())
                for i in range(len(hlist)):
                    for j in range(i + 1, len(hlist)):
                        hi, hj = hlist[i], hlist[j]
                        for ki in handle_kinds[hi]:
                            for kj in handle_kinds[hj]:
                                if (ki, kj) in disjoint_kind_pairs or (kj, ki) in disjoint_kind_pairs:
                                    bad_pair = (hi, hj)
                                    break
                            if bad_pair is not None:
                                break
                        if bad_pair is not None:
                            break
                    if bad_pair is not None:
                        break
                if bad_pair is not None:
                    # Retract lowest-tier active edge touching this equivalence class
                    cand_edges = [
                        e for e in self.edges
                        if e.active and (e.u in mems and e.v in mems)
                    ]
                    if cand_edges:
                        cand_edges.sort(key=lambda e: (e.tier, e.source_id))
                        cand_edges[0].active = False
                        cand_edges[0].disputed = True
                        splits += 1
                        conflict_found = True
                        self._rebuild_quotient()
                        break
            if not conflict_found:
                break
        return splits

    def _rebuild_quotient(self) -> None:
        if self.irreversible_ablation:
            self._quotient_rep = {h: self._perm_find(h) for h in self._all_handles}
            self._quotient_members = {}
            for h, rep in self._quotient_rep.items():
                self._quotient_members.setdefault(rep, set()).add(h)
            return

        adj: dict[int, set[int]] = {h: set() for h in self._all_handles}
        for e in self.edges:
            if e.active:
                adj.setdefault(e.u, set()).add(e.v)
                adj.setdefault(e.v, set()).add(e.u)

        visited: set[int] = set()
        self._quotient_rep = {}
        self._quotient_members = {}
        for h in sorted(self._all_handles):
            if h in visited:
                continue
            comp: set[int] = set()
            q = deque([h])
            visited.add(h)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            rep = min(comp)
            self._quotient_members[rep] = comp
            for m in comp:
                self._quotient_rep[m] = rep

    def canonical(self, handle_id: int) -> int:
        return self._quotient_rep.get(int(handle_id), int(handle_id))

    def members(self, handle_id: int) -> set[int]:
        rep = self.canonical(handle_id)
        return set(self._quotient_members.get(rep, {int(handle_id)}))

    def assertions_for_quotient(self, handle_id: int) -> list[tuple[int, int, int]]:
        """Return deduplicated `(rel_id, obj_canonical, polarity)` across current quotient members."""
        out: set[tuple[int, int, int]] = set()
        for m in self.members(handle_id):
            for r, o, pol, _, _ in self.raw_assertions.get(m, ()):
                out.add((r, self.canonical(o), pol))
        return sorted(out)

    def persistent_bytes(self) -> int:
        n_assert = sum(len(v) for v in self.raw_assertions.values())
        return len(self.edges) * 40 + n_assert * 24


# =============================================================================
# 5. Past Component #4: Fact-Level Meta-Relation Rules ("Told About a Relation")
# =============================================================================


@dataclass(frozen=True)
class MetaRelationRule:
    kind: Literal["inverse_of", "sub_relation_of", "synonym_of", "transitive", "symmetric", "composed_of"]
    r_target: int
    r_arg1: int
    r_arg2: int = -1


class FactLevelMetaRuleEngine:
    """Fact- and operator-level meta-relation rules (from `amortized-introduction-v1`).

    Compiles caregiver relation definitions ("contains is the opposite of inside",
    "sub-relation", "transitive") directly to operator-level `(cf, cb)` transposes AND
    working-memory Horn saturation rules in 0 instance examples — explicitly avoiding
    the retired neural inverse code MLP (`Enc`, 0.50 accuracy).
    """

    def __init__(self) -> None:
        self.rules: list[MetaRelationRule] = []

    def add_inverse(self, r_new: int, r_known: int, core: DynamicViews3Core | None = None) -> None:
        self.rules.append(MetaRelationRule("inverse_of", int(r_new), int(r_known)))
        if core is not None and 0 <= r_new < core.n_rel and 0 <= r_known < core.n_rel:
            # Copy exact (cb, cf) swapped operator coefficients into r_new
            with torch.no_grad():
                for v in core.views:
                    p = v.kcode.detach()[r_known]
                    v.kcode.data[r_new] = torch.cat([p[:, v.h :], p[:, : v.h]], dim=-1)
                    v.kbias.data[r_new] = v.kbias.detach()[r_known]
                core.view_weights[r_new] = core.view_weights[r_known].clone()
                core.rel_obs_count[r_new] = max(core.rel_obs_count[r_new], core.rel_obs_count[r_known])
                core._invalidate()

    def add_sub_relation(self, r_sub: int, r_sup: int) -> None:
        self.rules.append(MetaRelationRule("sub_relation_of", int(r_sup), int(r_sub)))

    def add_synonym(self, r_new: int, r_known: int, core: DynamicViews3Core | None = None) -> None:
        self.rules.append(MetaRelationRule("synonym_of", int(r_new), int(r_known)))
        if core is not None and 0 <= r_new < core.n_rel and 0 <= r_known < core.n_rel:
            with torch.no_grad():
                for v in core.views:
                    v.kcode.data[r_new] = v.kcode.detach()[r_known]
                    v.kbias.data[r_new] = v.kbias.detach()[r_known]
                core.view_weights[r_new] = core.view_weights[r_known].clone()
                core.rel_obs_count[r_new] = max(core.rel_obs_count[r_new], core.rel_obs_count[r_known])
                core._invalidate()

    def add_transitive(self, r: int) -> None:
        self.rules.append(MetaRelationRule("transitive", int(r), int(r)))

    def add_symmetric(self, r: int) -> None:
        self.rules.append(MetaRelationRule("symmetric", int(r), int(r)))

    def add_composition(self, r_head: int, r1: int, r2: int) -> None:
        self.rules.append(MetaRelationRule("composed_of", int(r_head), int(r1), int(r2)))

    @staticmethod
    def _bool_square_closure(mat: np.ndarray) -> np.ndarray:
        """O(log m) parallel Boolean matrix squaring (Track 1c / Fischer-Meyer)."""
        m = mat.shape[0]
        cur = mat.astype(bool).copy()
        steps = max(1, int(math.ceil(math.log2(max(2, m)))))
        for _ in range(steps):
            nxt = cur | ((cur.astype(np.int32) @ cur.astype(np.int32)) > 0)
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        return cur

    def saturate_matrices(
        self,
        rel_mats: dict[int, np.ndarray],
        *,
        max_rounds: int = 8,
    ) -> dict[int, np.ndarray]:
        """Run deterministic Horn + meta-rule saturation over an m x m working-memory slate."""
        if not rel_mats:
            return {}
        m = next(iter(rel_mats.values())).shape[0]
        out: dict[int, np.ndarray] = {r: mat.astype(bool).copy() for r, mat in rel_mats.items()}
        for rule in self.rules:
            for r in (rule.r_target, rule.r_arg1, rule.r_arg2):
                if r >= 0 and r not in out:
                    out[r] = np.zeros((m, m), dtype=bool)

        for _ in range(max_rounds):
            changed = False
            for rule in self.rules:
                if rule.kind == "transitive":
                    new_m = self._bool_square_closure(out[rule.r_target])
                    if not np.array_equal(new_m, out[rule.r_target]):
                        out[rule.r_target] = new_m
                        changed = True
                elif rule.kind == "symmetric":
                    new_m = out[rule.r_target] | out[rule.r_target].T
                    if not np.array_equal(new_m, out[rule.r_target]):
                        out[rule.r_target] = new_m
                        changed = True
                elif rule.kind == "inverse_of":
                    a, b = rule.r_target, rule.r_arg1
                    na = out[a] | out[b].T
                    nb = out[b] | out[a].T
                    if not np.array_equal(na, out[a]):
                        out[a] = na
                        changed = True
                    if not np.array_equal(nb, out[b]):
                        out[b] = nb
                        changed = True
                elif rule.kind == "sub_relation_of":
                    sup, sub = rule.r_target, rule.r_arg1
                    nsup = out[sup] | out[sub]
                    if not np.array_equal(nsup, out[sup]):
                        out[sup] = nsup
                        changed = True
                elif rule.kind == "synonym_of":
                    a, b = rule.r_target, rule.r_arg1
                    u = out[a] | out[b]
                    if not np.array_equal(u, out[a]) or not np.array_equal(u, out[b]):
                        out[a] = u.copy()
                        out[b] = u.copy()
                        changed = True
                elif rule.kind == "composed_of":
                    h, r1, r2 = rule.r_target, rule.r_arg1, rule.r_arg2
                    comp = (out[r1].astype(np.int32) @ out[r2].astype(np.int32)) > 0
                    nh = out[h] | comp
                    if not np.array_equal(nh, out[h]):
                        out[h] = nh
                        changed = True
            if not changed:
                break
        return out

    def persistent_bytes(self) -> int:
        return len(self.rules) * 32


# =============================================================================
# 6. Tweak 3: Defeasible Taxonomic Inheritance (Upgraded A4 Context-Splitting)
# =============================================================================


Modality = Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"]


@dataclass(frozen=True)
class KindDefaultRule:
    kind_id: int
    prop_rel: int
    prop_val: int
    modality: Modality
    polarity: int  # +1 (holds) or -1 (does not hold); 0 for SOMETIMES
    tier: int = PC.TIER_USER_FIAT


@dataclass(frozen=True)
class TaxonomicInferenceResult:
    truth: Literal["SUPPORTED", "OPPOSED", "UNKNOWN", "DISPUTED"]
    escalate_evoi: bool
    winning_kinds: tuple[int, ...]
    overridden_kinds: tuple[int, ...]
    modality: Modality | Literal["DIRECT", "NONE", "CONFLICT"]
    reason: str


class DefeasibleTaxonomicEngine:
    """Non-monotonic defeasible taxonomic inheritance with specificity override (Touretzky 1986;
    Horty 1994), upgrading Phase A A4's 1-literal catalog-bit `HabitManager` pivots.

    - Resolves `individual -> kind -> default` chains cleanly over Track 1c `is_a*` closures.
    - Sub-kind exceptions (`penguin < bird` overrides `bird -> flies`) never delete or
      corrupt the parent default.
    - `SOMETIMES` defaults and equally-specific conflicting paths (Nixon diamonds) explicitly
      return `UNKNOWN (U)` / `DISPUTED` with `escalate_evoi = True` rather than guessing False.
    """

    def __init__(self) -> None:
        # (prop_rel, prop_val) -> {kind_id: KindDefaultRule}
        self.defaults: dict[tuple[int, int], dict[int, KindDefaultRule]] = {}

    def set_kind_default(
        self,
        kind_id: int,
        prop_rel: int,
        prop_val: int,
        modality: Modality,
        *,
        polarity: int | None = None,
        tier: int = PC.TIER_USER_FIAT,
    ) -> None:
        if polarity is None:
            if modality == "NEVER":
                pol = -1
            elif modality == "SOMETIMES":
                pol = 0
            else:
                pol = 1
        else:
            pol = int(polarity)
        rule = KindDefaultRule(int(kind_id), int(prop_rel), int(prop_val), modality, pol, int(tier))
        self.defaults.setdefault((int(prop_rel), int(prop_val)), {})[int(kind_id)] = rule

    def learn_exception(
        self,
        subkind_id: int,
        prop_rel: int,
        prop_val: int,
        *,
        polarity: int = -1,
        modality: Modality = "NEVER",
        tier: int = PC.TIER_DIRECT_PROBE,
    ) -> None:
        """Attach a specificity-scoped exception to `subkind_id` WITHOUT altering super-kinds."""
        self.set_kind_default(
            subkind_id,
            prop_rel,
            prop_val,
            modality=modality,
            polarity=polarity,
            tier=tier,
        )

    def infer(
        self,
        entity_id: int,
        prop_rel: int,
        prop_val: int,
        *,
        is_a_star: np.ndarray,
        direct_pos: set[tuple[int, int, int]] | None = None,
        direct_neg: set[tuple[int, int, int]] | None = None,
    ) -> TaxonomicInferenceResult:
        """Evaluate `prop_rel(entity_id, prop_val)` via specificity-ordered defeasible inheritance."""
        e, r, v = int(entity_id), int(prop_rel), int(prop_val)
        if direct_pos and (e, r, v) in direct_pos:
            return TaxonomicInferenceResult("SUPPORTED", False, (e,), (), "DIRECT", "direct_positive")
        if direct_neg and (e, r, v) in direct_neg:
            return TaxonomicInferenceResult("OPPOSED", False, (e,), (), "DIRECT", "direct_negative")

        kind_rules = self.defaults.get((r, v))
        if not kind_rules or e >= is_a_star.shape[0]:
            return TaxonomicInferenceResult("UNKNOWN", True, (), (), "NONE", "no_applicable_default")

        # Applicable kinds: entity itself (if it is a kind with a default) + all strict is_a* ancestors
        ancestors = {int(k) for k in np.where(is_a_star[e])[0]}
        ancestors.add(e)
        applicable = [k for k in sorted(ancestors) if k in kind_rules]
        if not applicable:
            return TaxonomicInferenceResult("UNKNOWN", True, (), (), "NONE", "no_applicable_ancestor_default")

        # Strict taxonomic specificity: k1 is strictly more specific than k2 iff
        # k1 == e (when k2 != e) OR (is_a_star[k1, k2] and not is_a_star[k2, k1]).
        def strictly_more_specific(k1: int, k2: int) -> bool:
            if k1 == k2:
                return False
            if k1 == e:
                return True
            if k2 == e:
                return False
            return bool(is_a_star[k1, k2]) and (not bool(is_a_star[k2, k1]))

        minimal: list[int] = []
        overridden: list[int] = []
        for k in applicable:
            if any(strictly_more_specific(other, k) for other in applicable):
                overridden.append(k)
            else:
                minimal.append(k)

        rules_min = [kind_rules[k] for k in minimal]
        polarities = {rl.polarity for rl in rules_min}
        modalities = {rl.modality for rl in rules_min}

        # Nixon diamond / conflicting minimal ancestors -> skeptical DISPUTED + EVOI escalation
        if len(polarities) > 1 or (1 in polarities and -1 in polarities):
            return TaxonomicInferenceResult(
                "DISPUTED",
                True,
                tuple(minimal),
                tuple(overridden),
                "CONFLICT",
                "nixon_diamond_conflict",
            )

        # SOMETIMES default -> explicit UNKNOWN (U) + EVOI ask/probe (fixes taught-truth-v1!)
        if "SOMETIMES" in modalities or polarities == {0}:
            return TaxonomicInferenceResult(
                "UNKNOWN",
                True,
                tuple(minimal),
                tuple(overridden),
                "SOMETIMES",
                "sometimes_default_unknown",
            )

        pol = next(iter(polarities))
        mod = "ALWAYS" if "ALWAYS" in modalities else ("NEVER" if "NEVER" in modalities else "USUALLY")
        if pol > 0:
            return TaxonomicInferenceResult(
                "SUPPORTED",
                False,
                tuple(minimal),
                tuple(overridden),
                mod,
                "inherited_positive_default",
            )
        return TaxonomicInferenceResult(
            "OPPOSED",
            False,
            tuple(minimal),
            tuple(overridden),
            mod,
            "inherited_negative_default",
        )

    def persistent_bytes(self) -> int:
        n_rules = sum(len(v) for v in self.defaults.values())
        return n_rules * 48


# =============================================================================
# 7. Past Component #1 + E1c: Unified Track 1c + E1c Working-Memory Slate
# =============================================================================


@dataclass(frozen=True)
class CSPQuery:
    """Multi-property / multi-variable relational identification query."""

    n_vars: int
    # Unary constraints: (var_idx, rel_id, target_entity_id, polarity_pos)
    unary_constraints: tuple[tuple[int, int, int, bool], ...] = ()
    # Binary constraints: (var_u, rel_id, var_v)
    binary_constraints: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True)
class CSPSolution:
    status: Literal["SOLVED", "AMBIGUOUS", "UNSAT"]
    used_soft_bp: bool
    solutions: tuple[tuple[int, ...], ...]
    surviving_domains: tuple[tuple[int, ...], ...]
    pair_checks: int
    best_energy: float


class UnifiedWorkingMemorySlate:
    """Unified Track 1c + E1c working-memory slate ($m \\le 64$ active entities).

    Combines:
      - Track 1c $O(\\log m)$ parallel Boolean squaring & Horn saturation (`is_a*`,
        `inside*`, `bigger_than*`, fact-level meta-rules);
      - Track 1c `mac_selective` + `hard_then_soft_bp` (damped min-sum log-odds BP
        eliminating noisy-edge spurious UNSATs) feeding surviving ambiguous domains
        directly to `SelfBuiltEVOIController`;
      - Phase E `E1c` `STNLoopClosureSlate` (exact STN interval contraction + SE(2)
        Lie-algebra Gauss-Newton loop closure + KBranchShape containment fit checks).
    """

    def __init__(self, max_slate: int = 64) -> None:
        self.max_slate = int(max_slate)
        self.stn_slate = PE.STNLoopClosureSlate(m=min(16, max_slate))

    def saturate_horn_slate(
        self,
        entity_ids: list[int],
        rel_ids: list[int],
        *,
        store: OpenWorldTransitionStore,
        meta_rules: FactLevelMetaRuleEngine,
        core: DynamicViews3Core | None = None,
        core_tau: float = 1.2,
    ) -> tuple[dict[int, int], dict[int, np.ndarray]]:
        """Build induced $m \\times m$ relation matrices on `entity_ids` and run Horn saturation."""
        slate = [int(e) for e in entity_ids[: self.max_slate]]
        e2i = {e: i for i, e in enumerate(slate)}
        m = len(slate)
        mats: dict[int, np.ndarray] = {}
        for r in rel_ids:
            mat = np.zeros((m, m), dtype=bool)
            for s in slate:
                si = e2i[s]
                for t in store.pos_pairs.get((r, s), ()):
                    if t in e2i:
                        mat[si, e2i[t]] = True
            if core is not None and 0 <= r < core.n_rel and core.rel_obs_count[r] > 0 and m > 0:
                lgs = core.pair_logits(r, slate).numpy()
                for si in range(m):
                    for ti, te in enumerate(slate):
                        if te < lgs.shape[1] and lgs[si, te] > core_tau:
                            if te not in store.explicit_neg_pairs.get((r, slate[si]), ()):
                                mat[si, ti] = True
            mats[r] = mat
        saturated = meta_rules.saturate_matrices(mats)
        return e2i, saturated

    def solve_csp(
        self,
        query: CSPQuery,
        candidate_entities: list[int],
        *,
        core: DynamicViews3Core,
        saturated_mats: dict[int, np.ndarray] | None = None,
        e2i: dict[int, int] | None = None,
        hard_tau: float = 0.0,
        enable_soft_bp: bool = True,
        tau_unsat: float = 4.5,
        bp_iters: int = 20,
        damping: float = 0.5,
        max_solutions: int = 6,
    ) -> CSPSolution:
        """Track 1c `mac_selective` + `hard_then_soft_bp` over `DynamicViews3Core` + saturated Horn mats."""
        cands = sorted(set(int(e) for e in candidate_entities))
        pair_checks = 0
        logit_cache: dict[tuple[int, int, int], float] = {}

        def edge_logit(r: int, s: int, t: int) -> float:
            nonlocal pair_checks
            key = (r, s, t)
            if key in logit_cache:
                return logit_cache[key]
            pair_checks += 1
            # Saturated Horn deduction gives strong positive logit when proven
            if saturated_mats is not None and e2i is not None and r in saturated_mats:
                if s in e2i and t in e2i and bool(saturated_mats[r][e2i[s], e2i[t]]):
                    logit_cache[key] = 4.0
                    return 4.0
            val = core.score_pair(r, s, t)
            logit_cache[key] = val
            return val

        # --- Stage 1: Selective Hard MAC (`mac_selective`) ---
        domains: list[list[int]] = [list(cands) for _ in range(query.n_vars)]
        for var_i, r, tgt, pol_pos in query.unary_constraints:
            new_d = []
            for e in domains[var_i]:
                lg = edge_logit(r, e, tgt)
                ok = (lg > hard_tau) if pol_pos else (lg <= hard_tau)
                if ok:
                    new_d.append(e)
            domains[var_i] = new_d

        def ac3_prune(doms: list[list[int]]) -> list[list[int]] | None:
            doms = [list(d) for d in doms]
            if any(len(d) == 0 for d in doms):
                return None
            # Selective arc queue ordered by smallest domain product |Du|*|Dv|
            arcs = list(query.binary_constraints)
            changed = True
            while changed:
                changed = False
                arcs.sort(key=lambda a: len(doms[a[0]]) * len(doms[a[2]]))
                for vu, r, vv in arcs:
                    # Forward prune vv
                    new_v = [y for y in doms[vv] if any(edge_logit(r, x, y) > hard_tau for x in doms[vu])]
                    if len(new_v) < len(doms[vv]):
                        doms[vv] = new_v
                        changed = True
                        if not new_v:
                            return None
                    # Backward prune vu
                    new_u = [x for x in doms[vu] if any(edge_logit(r, x, y) > hard_tau for y in doms[vv])]
                    if len(new_u) < len(doms[vu]):
                        doms[vu] = new_u
                        changed = True
                        if not new_u:
                            return None
            return doms

        pruned = ac3_prune(domains)
        if pruned is not None:
            sols: list[tuple[int, ...]] = []

            def mac_search(doms: list[list[int]]) -> None:
                if len(sols) >= max_solutions:
                    return
                if all(len(d) == 1 for d in doms):
                    sols.append(tuple(d[0] for d in doms))
                    return
                # MRV variable with |D| > 1
                var_mrv = min((i for i, d in enumerate(doms) if len(d) > 1), key=lambda i: len(doms[i]))
                for val in doms[var_mrv]:
                    sub = [list(d) for d in doms]
                    sub[var_mrv] = [val]
                    nxt = ac3_prune(sub)
                    if nxt is not None:
                        mac_search(nxt)
                        if len(sols) >= max_solutions:
                            return

            mac_search(pruned)
            if sols:
                surv = tuple(tuple(sorted({s[i] for s in sols})) for i in range(query.n_vars))
                status: Literal["SOLVED", "AMBIGUOUS", "UNSAT"] = "SOLVED" if len(sols) == 1 else "AMBIGUOUS"
                return CSPSolution(status, False, tuple(sols), surv, pair_checks, 0.0)

        # --- Stage 2: Damped Min-Sum Log-Odds BP (`hard_then_soft_bp`) ---
        if not enable_soft_bp or not cands:
            return CSPSolution("UNSAT", False, (), tuple(() for _ in range(query.n_vars)), pair_checks, float("inf"))

        n_v = query.n_vars
        m_c = len(cands)
        # Unary softplus(-logit) energy per variable & candidate
        unary_e = np.zeros((n_v, m_c), dtype=np.float64)
        for var_i, r, tgt, pol_pos in query.unary_constraints:
            for ci, e in enumerate(cands):
                lg = edge_logit(r, e, tgt)
                e_val = math.log1p(math.exp(-lg)) if pol_pos else math.log1p(math.exp(lg))
                unary_e[var_i, ci] += e_val

        # Binary edge potential matrices
        bin_mats: list[tuple[int, int, np.ndarray]] = []
        for vu, r, vv in query.binary_constraints:
            mat = np.zeros((m_c, m_c), dtype=np.float64)
            for i, eu in enumerate(cands):
                for j, ev in enumerate(cands):
                    lg = edge_logit(r, eu, ev)
                    mat[i, j] = math.log1p(math.exp(-lg))
            bin_mats.append((vu, vv, mat))

        # Damped min-sum BP messages: msg[(edge_idx, dir)] of shape (m_c,)
        msgs_fwd = [np.zeros(m_c, dtype=np.float64) for _ in bin_mats]
        msgs_bwd = [np.zeros(m_c, dtype=np.float64) for _ in bin_mats]

        for _ in range(bp_iters):
            # Gather total beliefs per variable
            beliefs = unary_e.copy()
            for ei, (vu, vv, _) in enumerate(bin_mats):
                beliefs[vv] += msgs_fwd[ei]
                beliefs[vu] += msgs_bwd[ei]

            new_fwd = []
            new_bwd = []
            for ei, (vu, vv, mat) in enumerate(bin_mats):
                # Message vu -> vv
                in_u = beliefs[vu] - msgs_bwd[ei]
                m_uv = np.min(in_u[:, None] + mat, axis=0)
                m_uv -= np.min(m_uv)
                new_fwd.append(damping * msgs_fwd[ei] + (1.0 - damping) * m_uv)
                # Message vv -> vu
                in_v = beliefs[vv] - msgs_fwd[ei]
                m_vu = np.min(mat + in_v[None, :], axis=1)
                m_vu -= np.min(m_vu)
                new_bwd.append(damping * msgs_bwd[ei] + (1.0 - damping) * m_vu)
            msgs_fwd, msgs_bwd = new_fwd, new_bwd

        beliefs = unary_e.copy()
        for ei, (vu, vv, _) in enumerate(bin_mats):
            beliefs[vv] += msgs_fwd[ei]
            beliefs[vu] += msgs_bwd[ei]

        # Sequential MRV decimation
        assigned = [-1] * n_v
        for _ in range(n_v):
            unassigned = [i for i in range(n_v) if assigned[i] < 0]
            # Pick variable with sharpest margin (lowest best energy)
            vi = min(unassigned, key=lambda i: float(np.min(beliefs[i])))
            best_ci = int(np.argmin(beliefs[vi]))
            assigned[vi] = best_ci
            for vu, vv, mat in bin_mats:
                if vu == vi and assigned[vv] < 0:
                    beliefs[vv] = unary_e[vv] + mat[best_ci]
                elif vv == vi and assigned[vu] < 0:
                    beliefs[vu] = unary_e[vu] + mat[:, best_ci]

        # Exact assignment energy
        tot_e = sum(float(unary_e[i, assigned[i]]) for i in range(n_v))
        for vu, vv, mat in bin_mats:
            tot_e += float(mat[assigned[vu], assigned[vv]])

        if tot_e > tau_unsat:
            return CSPSolution("UNSAT", True, (), tuple(() for _ in range(n_v)), pair_checks, float(tot_e))

        best_sol = tuple(cands[ci] for ci in assigned)
        # Also report near-tied candidates within energy margin 0.65 as surviving domain for EVOI
        surv_list = []
        for vi in range(n_v):
            min_b = float(np.min(beliefs[vi]))
            near = tuple(cands[ci] for ci in range(m_c) if beliefs[vi, ci] <= min_b + 0.65)[:max_solutions]
            surv_list.append(near if near else (best_sol[vi],))
        status_bp: Literal["SOLVED", "AMBIGUOUS", "UNSAT"] = (
            "AMBIGUOUS" if any(len(s) > 1 for s in surv_list) else "SOLVED"
        )
        return CSPSolution(status_bp, True, (best_sol,), tuple(surv_list), pair_checks, float(tot_e))

    @staticmethod
    def check_physical_containment(
        inner_shape: PE.KBranchShape,
        outer_shape: PE.KBranchShape,
        *,
        clearance_margin: float = 0.02,
    ) -> tuple[bool, float]:
        """Geometric fit check coupling discrete `inside(inner, outer)` with E1b `KBranchShape`."""
        def bbox_extents(sh: PE.KBranchShape) -> tuple[float, float]:
            min_x = min(p.cx - p.hx for p in sh.parts)
            max_x = max(p.cx + p.hx for p in sh.parts)
            min_y = min(p.cy - p.hy for p in sh.parts)
            max_y = max(p.cy + p.hy for p in sh.parts)
            return max_x - min_x, max_y - min_y

        iw, ih = bbox_extents(inner_shape)
        ow, oh = bbox_extents(outer_shape)
        # Can rotate by 90 deg in SE(2) to fit
        slack_direct = min(ow - iw, oh - ih)
        slack_rot = min(ow - ih, oh - iw)
        best_slack = max(slack_direct, slack_rot)
        return (best_slack >= clearance_margin), float(best_slack)


# =============================================================================
# 8. Tweak 4: De-Scaffolded BOCPD, Lure-Aware Dong Sybil & Self-Built EVOI
# =============================================================================


class EmergentDomainBOCPD:
    """De-scaffolded BOCPD reliability tracker: ZERO external `domain_id`!

    Routes every `(source_id, entity_id, rel_id)` through `OperatorResponseTypeClusterer`
    to discover reliability domains internally from emergent operator-response geometry.
    """

    def __init__(
        self,
        type_clusterer: OperatorResponseTypeClusterer,
        *,
        global_only_ablation: bool = False,
        **bocpd_kwargs: Any,
    ) -> None:
        self.type_clusterer = type_clusterer
        self.bocpd = PC.BoundedBOCPDTracker(global_only=global_only_ablation, **bocpd_kwargs)

    def _bucket(self, entity_id: int, rel_id: int) -> int:
        return self.type_clusterer.emergent_domain_bucket(entity_id, rel_id)

    def observe(self, source_id: int, entity_id: int, rel_id: int, success: bool) -> float:
        return self.bocpd.observe(source_id, self._bucket(entity_id, rel_id), success)

    def p_hat(self, source_id: int, entity_id: int, rel_id: int, optimistic: bool = False) -> float:
        return self.bocpd.p_hat(source_id, self._bucket(entity_id, rel_id), optimistic=optimistic)

    def persistent_bytes(self) -> int:
        return self.bocpd.persistent_bytes()


class LureAwareSourceDependenceTracker(PC.SourceDependenceTracker):
    """De-scaffolded Sybil/copying detector separating shared human misconceptions from copying.

    Replaces uniform `1 / (V - 1)` error probability with a prototype/popular-lure background
    error distribution `p_lure(v | subj, rel)` computed strictly from the agent's own learned
    entity codes `E` (plus empirical wrong-value frequency), so two independent informants
    saying "a whale is a fish" are NOT collapsed as Sybil clones while bots copying rare
    idiosyncratic errors ("a whale is a toaster") ARE strongly discounted!
    """

    def __init__(
        self,
        *,
        domain_size: int = 64,
        copy_rate: float = 0.85,
        prior_log_odds: float = -2.8,
        lure_temperature: float = 6.0,
        uniform_mix: float = 0.12,
        enable_lure_model: bool = True,
    ) -> None:
        super().__init__(
            domain_size=domain_size,
            copy_rate=copy_rate,
            prior_log_odds=prior_log_odds,
            enable_statistical_llr=True,
            enable_origin_dedup=True,
        )
        self.lure_temperature = float(lure_temperature)
        self.uniform_mix = float(uniform_mix)
        self.enable_lure_model = bool(enable_lure_model)

    def estimate_lure_prob(
        self,
        wrong_val: int,
        ref_val: int,
        candidate_vals: list[int],
        *,
        subj_code: np.ndarray | None = None,
        code_lookup: dict[int, np.ndarray] | None = None,
    ) -> float:
        """Internal prototype-similarity lure probability `p_lure(wrong_val | subj)`."""
        wrong_cands = [v for v in candidate_vals if v != ref_val]
        vm1 = float(max(1, len(wrong_cands), self.domain_size - 1))
        if (not self.enable_lure_model) or subj_code is None or code_lookup is None or not wrong_cands:
            return 1.0 / vm1

        sims = []
        for v in wrong_cands:
            vc = code_lookup.get(v)
            if vc is None:
                sims.append(0.0)
            else:
                sims.append(float(np.dot(subj_code, vc)))
        sims_arr = np.array(sims, dtype=np.float64) * self.lure_temperature
        sims_arr -= float(np.max(sims_arr))
        probs = np.exp(sims_arr)
        probs /= max(float(np.sum(probs)), 1e-12)

        if wrong_val in wrong_cands:
            p_proto = float(probs[wrong_cands.index(wrong_val)])
        else:
            p_proto = 1.0 / vm1
        return float((1.0 - self.uniform_mix) * p_proto + self.uniform_mix * (1.0 / vm1))

    def observe_round_with_lure(
        self,
        source_vals: dict[int, int],
        ref_val: int,
        candidate_vals: list[int],
        *,
        subj_code: np.ndarray | None = None,
        code_lookup: dict[int, np.ndarray] | None = None,
        source_p_hat: dict[int, float] | None = None,
        empirical_wrong_frac: float | None = None,
    ) -> None:
        """Update pairwise copying LLR weighted by internal prototype-lure probability
        (or empirical crowd-lure rate when `empirical_wrong_frac` is supplied on binary tasks).
        """
        if not self.enable_lure_model:
            self.observe_round_outcome(source_vals, ref_val, source_p_hat=source_p_hat)
            return

        sids = sorted(source_vals.keys())
        c = self.copy_rate
        for idx_i in range(len(sids)):
            si = sids[idx_i]
            vi = source_vals[si]
            for idx_j in range(idx_i + 1, len(sids)):
                sj = sids[idx_j]
                vj = source_vals[sj]
                pk = self._pkey(si, sj)
                self.pair_co_obs[pk] = self.pair_co_obs.get(pk, 0) + 1
                pj = 0.70 if source_p_hat is None else max(0.05, min(0.95, source_p_hat.get(sj, 0.70)))
                if vi == vj:
                    if vi != ref_val:
                        if empirical_wrong_frac is not None and self.domain_size <= 2:
                            p_ind = max(0.05, min(0.95, max(1.0 - pj, float(empirical_wrong_frac))))
                        else:
                            p_lure = self.estimate_lure_prob(
                                vi,
                                ref_val,
                                candidate_vals,
                                subj_code=subj_code,
                                code_lookup=code_lookup,
                            )
                            # Whitehill et al. (2009) GLAD item-difficulty + prototype-lure model:
                            # On deceptive high-lure items (high p_lure), conditional on one informant
                            # erring on the lure, item difficulty boosts independent error rate;
                            # on rare idiosyncratic errors (tiny p_lure), p_ind ~ (1 - pj) * p_lure!
                            p_err_item = (1.0 - pj) + pj * min(0.85, p_lure)
                            p_ind = max(1e-5, min(0.95, p_err_item * p_lure))
                        p_cop = c + (1.0 - c) * p_ind
                        delta = math.log(p_cop / p_ind)
                        self.pair_shared_wrong[pk] = self.pair_shared_wrong.get(pk, 0) + 1
                    else:
                        p_ind = max(0.05, pj)
                        p_cop = c + (1.0 - c) * p_ind
                        delta = 0.25 * math.log(p_cop / p_ind)
                else:
                    delta = math.log(max(1e-4, 1.0 - c))
                cur = self.pair_llr.get(pk, 0.0) + delta
                self.pair_llr[pk] = max(-8.0, min(14.0, cur))


class SelfBuiltEVOIController:
    """De-scaffolded EVOI controller building `(H, belief, utilities, obs_likelihoods)`
    strictly from internal candidate margins, surviving CSP domains, defeasible `U` flags,
    and E2b separated hazard clearance — zero harness-passed tensors!
    """

    def __init__(self, base_reward: float = 10.0, base_wrong_penalty: float = -2.0) -> None:
        self.evoi = PC.EVOIController()
        self.base_reward = float(base_reward)
        self.base_wrong_penalty = float(base_wrong_penalty)

    def decide_from_internal_state(
        self,
        candidate_scores: list[tuple[int, float]],
        *,
        probe_cost: float = 1.0,
        ask_cost: float = 3.0,
        probe_reliability: float = 0.92,
        ask_reliability: float = 0.96,
        can_self_probe: bool = True,
        hazard_clearance: float | None = None,
        epistemic_sigma: float = 0.0,
        temperature: float = 1.0,
    ) -> tuple[PC.EVOIDecision, list[int], list[float], float]:
        """Construct internal hypothesis slate & utilities directly from model margins + E2b hazard.

        Returns `(EVOIDecision, hypothesis_ids, internal_belief, estimated_c_fail)`.
        """
        if not candidate_scores:
            dummy = PC.EVOIDecision("ask", None, None, 0.0, 0.0, ())
            return dummy, [], [], abs(self.base_wrong_penalty)

        cands = candidate_scores[:8]
        h_ids = [int(cid) for cid, _ in cands]
        raw_s = np.array([float(sc) / max(1e-4, temperature) for _, sc in cands], dtype=np.float64)
        raw_s -= float(np.max(raw_s))
        exps = np.exp(raw_s)
        belief = [float(x / np.sum(exps)) for x in exps]

        # Estimate consequence stake strictly from E2b separated (phi_hazard, sigma_psi)!
        c_fail = abs(self.base_wrong_penalty)
        if hazard_clearance is not None:
            # Overlap between 3-sigma epistemic uncertainty band and geometric hazard boundary
            overlap = max(0.0, 3.0 * float(epistemic_sigma) - float(hazard_clearance))
            if overlap > 0.0:
                c_fail = abs(self.base_wrong_penalty) + 35.0 * min(1.0, overlap / 0.15)

        n_h = len(h_ids)
        # Internal utility matrix: action i = commit to hypothesis i
        utilities: list[list[float]] = []
        for a_idx in range(n_h):
            row = [self.base_reward if h_idx == a_idx else -c_fail for h_idx in range(n_h)]
            utilities.append(row)

        def make_obs_lh(acc: float) -> tuple[dict[int, float], ...]:
            acc = max(0.51, min(0.999, float(acc)))
            err = (1.0 - acc) / float(max(1, n_h - 1))
            lhs = []
            for h_idx in range(n_h):
                d_h = {o_idx: (acc if o_idx == h_idx else err) for o_idx in range(n_h)}
                lhs.append(d_h)
            return tuple(lhs)

        options: list[PC.EpistemicOption] = []
        if can_self_probe and n_h >= 2:
            options.append(
                PC.EpistemicOption(
                    option_id="internal_probe",
                    kind="probe",
                    cost=float(probe_cost),
                    obs_likelihoods=make_obs_lh(probe_reliability),
                )
            )
        if n_h >= 2:
            options.append(
                PC.EpistemicOption(
                    option_id="internal_ask",
                    kind="ask",
                    cost=float(ask_cost),
                    obs_likelihoods=make_obs_lh(ask_reliability),
                )
            )

        dec = self.evoi.decide(belief, utilities, options)
        return dec, h_ids, belief, float(c_fail)


# =============================================================================
# 9. Tweak 5: Unified Discrete A-D + Continuous E Entity Handle & UnifiedCoreV0
# =============================================================================


@dataclass
class UnifiedEntityHandle:
    """One entity handle carrying BOTH discrete A-D codes and optional continuous Phase E fibers."""

    entity_id: int
    code_idx: int
    surface_tags: set[str] = field(default_factory=set)
    sensory_z: np.ndarray | None = None
    # Optional Phase E continuous & functional fibers
    pose_se2: np.ndarray | None = None
    shape_kbranch: PE.KBranchShape | None = None
    sysid_belief: PE.SysIDBelief | None = None
    curried_op_vec: np.ndarray | None = None
    op_applicable: bool = False
    hazard_clearance: float | None = None

    def fiber_bytes(self) -> int:
        b = 24  # ids & flags
        if self.pose_se2 is not None:
            b += 24
        if self.shape_kbranch is not None:
            b += self.shape_kbranch.persistent_bytes()
        if self.sysid_belief is not None:
            b += 56
        if self.curried_op_vec is not None:
            b += int(self.curried_op_vec.nbytes)
        return b


class UnifiedCoreV0:
    """Complete Pre-Phase-F Unified Core v0 integrating A-E + 5 Tweaks + 4 Restored Components.

    Strictly enforces:
      - Zero harness crutches (M1),
      - Open-world pair-masked consolidation (M2),
      - Zero-drift dynamic entity & relation growth (M3),
      - Defeasible taxonomic inheritance with specificity override & `SOMETIMES -> U` (M4),
      - Reversible provenance-tracked `eq` quotients (M5),
      - Unified discrete + continuous entity handles and Track 1c + E1c slate (M6),
      - Zero retired mechanisms (`sparse48`, conflict-loop generator, `pred` truth heads, `Enc`) (M7),
      - Total persistent footprint `< 5 MB` (M8).
    """

    def __init__(
        self,
        *,
        d: int = 64,
        k: int = 4,
        h: int = 32,
        pz: int = 0,
        n_types: int = 8,
        seed: int = 0,
        closed_world_row_ablation: bool = False,
        irreversible_eq_ablation: bool = False,
        global_bocpd_ablation: bool = False,
        uniform_dong_ablation: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.store = OpenWorldTransitionStore()
        self.core = DynamicViews3Core(
            d=d,
            k=k,
            h=h,
            pz=pz,
            seed=seed,
            closed_world_row_ablation=closed_world_row_ablation,
        )
        self.types = OperatorResponseTypeClusterer(n_types=n_types, seed=seed)
        self.quotient = ReversibleQuotientManager(irreversible_ablation=irreversible_eq_ablation)
        self.meta_rules = FactLevelMetaRuleEngine()
        self.taxonomy = DefeasibleTaxonomicEngine()
        self.wm_slate = UnifiedWorkingMemorySlate(max_slate=64)
        self.bocpd = EmergentDomainBOCPD(self.types, global_only_ablation=global_bocpd_ablation)
        self.dep_tracker = LureAwareSourceDependenceTracker(enable_lure_model=(not uniform_dong_ablation))
        self.ledger = PC.ProvenanceBeliefLedger(self.bocpd.bocpd, self.dep_tracker)
        self.evoi = SelfBuiltEVOIController()
        self.lie_se2 = PE.SE2LieOperatorCore()
        self.entities: dict[int, UnifiedEntityHandle] = {}
        self._sensory_registry: list[tuple[int, np.ndarray]] = []

    def add_perceptual_entity(
        self,
        z: np.ndarray,
        *,
        tag: str | None = None,
        pose_se2: np.ndarray | None = None,
        shape_kbranch: PE.KBranchShape | None = None,
        sysid_belief: PE.SysIDBelief | None = None,
        curried_op_vec: np.ndarray | None = None,
        op_applicable: bool = False,
        hazard_clearance: float | None = None,
    ) -> int:
        z_arr = np.asarray(z, dtype=np.float32)
        eid = self.core.add_entity_perceptual(z_arr)
        self.quotient.register_handle(eid)
        tags = {tag} if tag else set()
        self.entities[eid] = UnifiedEntityHandle(
            entity_id=eid,
            code_idx=eid,
            surface_tags=tags,
            sensory_z=z_arr.copy(),
            pose_se2=None if pose_se2 is None else np.asarray(pose_se2, dtype=np.float64).copy(),
            shape_kbranch=shape_kbranch,
            sysid_belief=sysid_belief,
            curried_op_vec=None if curried_op_vec is None else np.asarray(curried_op_vec, dtype=np.float32).copy(),
            op_applicable=bool(op_applicable),
            hazard_clearance=hazard_clearance,
        )
        self._sensory_registry.append((eid, z_arr.copy()))
        return eid

    def add_verbal_entity(
        self,
        pos_anchor_edges: list[tuple[int, int, bool]],
        neg_anchor_edges: list[tuple[int, int, bool]] | None = None,
        *,
        tag: str | None = None,
        dock_steps: int = 35,
    ) -> int:
        eid = self.core.add_entity_verbal(pos_anchor_edges, neg_anchor_edges, steps=dock_steps)
        self.quotient.register_handle(eid)
        tags = {tag} if tag else set()
        self.entities[eid] = UnifiedEntityHandle(
            entity_id=eid,
            code_idx=eid,
            surface_tags=tags,
            sensory_z=None,
        )
        # Also record the positive anchor edges in the open-world store
        for r, nb, is_fwd in pos_anchor_edges:
            if is_fwd:
                self.store.record_positive(nb, r, eid)
            else:
                self.store.record_positive(eid, r, nb)
        return eid

    def add_relation(
        self,
        *,
        init_mode: Literal["random", "inverse", "copy"] = "random",
        partner_rel: int | None = None,
    ) -> int:
        return self.core.add_relation(init_mode=init_mode, partner_rel=partner_rel)

    def attach_physical_fiber(
        self,
        entity_id: int,
        *,
        pose_se2: np.ndarray | None = None,
        shape_kbranch: PE.KBranchShape | None = None,
        sysid_belief: PE.SysIDBelief | None = None,
        curried_op_vec: np.ndarray | None = None,
        op_applicable: bool | None = None,
        hazard_clearance: float | None = None,
    ) -> None:
        h = self.entities[int(entity_id)]
        if pose_se2 is not None:
            h.pose_se2 = np.asarray(pose_se2, dtype=np.float64).copy()
        if shape_kbranch is not None:
            h.shape_kbranch = shape_kbranch
        if sysid_belief is not None:
            h.sysid_belief = sysid_belief
        if curried_op_vec is not None:
            h.curried_op_vec = np.asarray(curried_op_vec, dtype=np.float32).copy()
        if op_applicable is not None:
            h.op_applicable = bool(op_applicable)
        if hazard_clearance is not None:
            h.hazard_clearance = float(hazard_clearance)

    def consolidate_and_refresh_types(
        self,
        *,
        steps: int = 45,
        lr: float = 0.02,
        functional_rels: set[int] | None = None,
        use_type_negatives: bool = True,
        freeze_old_entities: int = 0,
        freeze_old_relations: int = 0,
        freeze_basis: bool = False,
        fit_sensory_bias: bool = True,
    ) -> dict[str, float]:
        oot_mask = None
        if use_type_negatives and len(self.types.entity_clusters) == self.core.n_ent and self.core.n_ent > 0:
            oot_mask = self.types.out_of_type_neg_mask(self.core.n_rel, self.core.n_ent)

        sens_pair = None
        if self._sensory_registry and self.core.pz > 0:
            eids = [eid for eid, _ in self._sensory_registry]
            Z = torch.tensor(np.stack([z for _, z in self._sensory_registry], axis=0), dtype=torch.float32)
            sens_pair = (Z, eids)

        stats = self.core.consolidate(
            self.store,
            functional_rels=functional_rels,
            out_of_type_neg_mask=oot_mask,
            steps=steps,
            lr=lr,
            freeze_old_entities=freeze_old_entities,
            freeze_old_relations=freeze_old_relations,
            freeze_basis=freeze_basis,
            sensory_pairs=sens_pair,
            fit_sensory_bias=fit_sensory_bias,
        )
        # Refresh emergent operator-response types strictly from this core
        profs = self.core.operator_response_profiles()
        pm, _ = self.store.build_pair_masks(self.core.n_rel, self.core.n_ent, functional_rels=functional_rels)
        # Include coarse structural participation signature (in/out counts per relation)
        pm_np = pm.numpy().astype(np.float32)
        out_deg = pm_np.sum(axis=2).T  # (N, R)
        in_deg = pm_np.sum(axis=1).T   # (N, R)
        struct_sig = np.concatenate([out_deg, in_deg], axis=1)
        self.types.fit_from_core(profs, pm, extra_structural_sigs=struct_sig)
        return stats

    def persistent_bytes_breakdown(self) -> dict[str, int]:
        core_b = self.core.persistent_bytes_breakdown()
        fibers_b = sum(h.fiber_bytes() for h in self.entities.values())
        out = {
            "views3_core": core_b["total"],
            "views3_basis_B": core_b["basis_B"],
            "views3_E_table": core_b["E_table"],
            "views3_kcode_kbias": core_b["kcode_kbias"],
            "views3_sensory_adapters": core_b["sensory_adapters"],
            "open_world_store": self.store.retained_bytes(),
            "emergent_types": self.types.persistent_bytes(),
            "reversible_eq": self.quotient.persistent_bytes(),
            "meta_rules": self.meta_rules.persistent_bytes(),
            "defeasible_taxonomy": self.taxonomy.persistent_bytes(),
            "bocpd_and_sybil": self.bocpd.persistent_bytes() + self.dep_tracker.persistent_bytes(),
            "provenance_ledger": self.ledger.persistent_bytes(),
            "phase_e_fibers_and_lie": fibers_b + self.lie_se2.persistent_bytes(),
        }
        out["total"] = (
            out["views3_core"]
            + out["open_world_store"]
            + out["emergent_types"]
            + out["reversible_eq"]
            + out["meta_rules"]
            + out["defeasible_taxonomy"]
            + out["bocpd_and_sybil"]
            + out["provenance_ledger"]
            + out["phase_e_fibers_and_lie"]
        )
        return out


# =============================================================================
# 11. Shared Exact Bayes Crowd LLR & Computation-Reporting Runtime Helper
# =============================================================================


def score_binary_crowd_bayes_llr(
    bocpd: PC.BoundedBOCPDTracker,
    dep: LureAwareSourceDependenceTracker | None,
    ann_ids: list[int],
    row_votes: np.ndarray | list[int] | tuple[int, ...],
    *,
    copy_weight: float = 1.5,
    prior_log_odds: float = 0.0,
) -> tuple[float, int]:
    """Compute exact Dawid & Skene (1979) Bayes log-likelihood ratio over binary crowd votes.

    Uses BOCPD-tracked class-conditional sensitivity `s1 = P(v=1 | y=1)` (bucket 1) and
    specificity `s0 = P(v=0 | y=0)` (bucket 0), weighted by `1 / (1 + copy_weight * avg_copy)`
    from `LureAwareSourceDependenceTracker`. Summing likelihood ratios (instead of posterior
    log-odds) avoids `A`-fold double-counting of the probed sample's class prior.
    """
    n_ann = len(ann_ids)
    lo_total = float(prior_log_odds)
    for ai, aid in enumerate(ann_ids):
        v = int(row_votes[ai])
        s1 = max(0.05, min(0.95, float(bocpd.p_hat(aid, 1, optimistic=False))))
        s0 = max(0.05, min(0.95, float(bocpd.p_hat(aid, 0, optimistic=False))))
        lo = math.log(s1 / (1.0 - s0)) if v == 1 else math.log((1.0 - s1) / s0)
        if dep is not None and n_ann > 1:
            peers = [ann_ids[aj] for aj in range(n_ann) if aj != ai and int(row_votes[aj]) == v]
            avg_copy = sum(dep.copy_prob(aid, pj) for pj in peers) / max(1.0, float(len(peers)))
            w_eff = 1.0 / (1.0 + float(copy_weight) * avg_copy)
        else:
            w_eff = 1.0
        lo_total += w_eff * lo
    return lo_total, (1 if lo_total >= 0.0 else 0)


def _detect_blas_backend() -> str:
    try:
        cfg = np.__config__.show("dicts")  # type: ignore[call-arg]
        blas_info = cfg.get("Build Dependencies", {}).get("blas", {})
        name = blas_info.get("name")
        if name:
            return str(name)
    except Exception:
        pass
    return "unknown"


def _default_git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def write_runtime_report(
    runtime_path: Path,
    *,
    schema_version: str,
    command: str,
    seeds: list[int],
    seed_policy: str,
    source_hashes: dict[str, str | None],
    scientific_report: Path | str,
    scientific_report_sha256: str,
    bit_exact: bool,
    wall_seconds_total: float,
    aggregate_worker_cpu_seconds: float | None,
    det_replay_wall_seconds: float | None,
    per_worker_timing: list[dict[str, Any]],
    workers: int,
    workload_counters: dict[str, Any] | None = None,
    numeric_dtype: str = "float32/float64",
    git_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a computation-reporting compliant `-runtime.json` per `docs/computation-reporting.md`.

    Always records environment versions, BLAS/PyTorch thread pinning, explicit `peak_cuda_bytes: null`
    with reason on CPU-only runs, per-worker timing, RSS platform convention distinguishing parent vs.
    worker peaks, and explicit workload counters (never substituting zero for unavailable fields).
    """
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    is_darwin = platform.system().lower() == "darwin"
    parent_peak_rss_mib = round(rss_raw / (1024.0 * 1024.0) if is_darwin else rss_raw / 1024.0, 2)
    rss_convention = (
        "macOS ru_maxrss in bytes converted to MiB; max_worker_peak_rss_mib is max over individual workers, distinct from parent_peak_rss_mib"
        if is_darwin
        else "Linux ru_maxrss in KiB converted to MiB; max_worker_peak_rss_mib is max over individual workers, distinct from parent_peak_rss_mib"
    )
    worker_rss_vals = [float(w["peak_rss_mib"]) for w in per_worker_timing if w.get("peak_rss_mib") is not None]
    max_worker_rss = round(max(worker_rss_vals), 2) if worker_rss_vals else None

    cuda_avail = bool(torch.cuda.is_available())
    peak_cuda_bytes = int(torch.cuda.max_memory_allocated()) if cuda_avail else None
    peak_cuda_reason = "CUDA active" if cuda_avail else "CPU-only execution"

    default_counters: dict[str, Any] = {
        "executed_fits": None,
        "candidates_scored": None,
        "independent_examples": None,
        "optimizer_steps": None,
        "solver_iterations": None,
        "convergence_failures": None,
        "inference_calls": None,
        "unavailable_reason": "Caller did not instrument this counter; null recorded per computation-reporting.md",
    }
    if workload_counters:
        default_counters.update(workload_counters)

    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "command": command,
        "seeds": list(seeds),
        "seed_policy": seed_policy,
        "git": git_info if git_info is not None else _default_git_info(),
        "source_hashes": dict(source_hashes),
        "scientific_report": str(scientific_report),
        "scientific_report_sha256": scientific_report_sha256,
        "bit_exact": bool(bit_exact),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "os": platform.platform(),
            "cpu_machine": platform.machine(),
            "cpu_count_logical": os.cpu_count(),
            "numeric_dtype": numeric_dtype,
            "blas_backend": _detect_blas_backend(),
            "blas_threads": {
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            },
            "torch_num_threads": int(torch.get_num_threads()),
            "workers": int(workers),
            "peak_cuda_bytes": peak_cuda_bytes,
            "peak_cuda_reason": peak_cuda_reason,
        },
        "wall_seconds_total": round(float(wall_seconds_total), 4),
        "aggregate_worker_cpu_seconds": (
            round(float(aggregate_worker_cpu_seconds), 4)
            if aggregate_worker_cpu_seconds is not None
            else None
        ),
        "det_replay_wall_seconds": (
            round(float(det_replay_wall_seconds), 4)
            if det_replay_wall_seconds is not None
            else None
        ),
        "per_worker_timing": list(per_worker_timing),
        "rss_convention": rss_convention,
        "parent_peak_rss_mib": parent_peak_rss_mib,
        "max_worker_peak_rss_mib": max_worker_rss,
        "workload_counters": default_counters,
    }
    runtime_path = Path(runtime_path)
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return payload
