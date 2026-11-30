"""Shared InteractiveRelationalAgent substrate for Phase A (A1-A4).

Implements the pre-contract design decisions in docs/phase-a-precontract-design.md (post-review v2):
  - ObservationAdapter & OperatorResult (known-catalog and opaque/frontier-discovered regimes)
  - Unified EpisodicTransitionStore (single bounded store for fast Dyna lookup + slow bursts,
    k_out stochastic detection, action-level aleatoric parking, NogoodSet, provenance tags,
    committed_has_no_cf invariant)
  - OnlineViews3Core (faithful 3-view lin_0/nl_0/lin_1 + CompiledView + B2-inter + Fixed Share
    prequential routing + empirical train_fit_acc + empty prediction on 0-obs relations +
    warm_start / shrink_and_perturb / micro_refit)
  - MitmOEVersionSpace (leak-free dynamic Track 1a combinator version-space halving without
    ground-truth base/composite action role hints)
  - ActiveProber (random action tie-breaking, committee disagreement, late-gated algebraic
    surprise, leak-free combinator VS halving, residual-triggered Noisy-TV determinism check,
    top-k cluster-amortized navigation VoI, opportunistic zero-detour probing, sink safety)
  - OnlineAnalogyAligner (verified-support-normalized conditional crst_full + Sinkhorn/IsoRank +
    soft margin-priced analogy_prior + non-isomorphic rejection + orbit-entropy probe)
  - HabitManager (portable HabitSpec, soft corridor tabu penalty + Glover aspiration, cf_suspension
    quarantine, minimal 1-literal pivot inference for non-destructive Gershman context splits)
  - AnchorOutwardDocker (vectorized K-branch multi-start + negative-anchor contrast + local-slate
    m<=16 refinement + all-at-once prototype ablation on frozen Track 3 core)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Observation & Operator Interface
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OperatorResult:
    """Uniform result returned by environment actions and local set-valued inspections."""
    next_state: int
    target_set: frozenset[int]
    blocked: bool = False
    is_inspection: bool = False
    obs_attrs: tuple[int, ...] = ()


class ObservationAdapter:
    """Narrow one-way seam mapping environment observations to entity handles & optional features."""

    def __init__(self, n_entities: int, feat_catalog: torch.Tensor | None = None) -> None:
        self.n_entities = n_entities
        self.feat_catalog = feat_catalog  # (N, Pz) if known-catalog (A1), else None (A2/A3)
        self.seen_entities: set[int] = set()

    def observe(self, entity_id: int) -> int:
        self.seen_entities.add(int(entity_id))
        return int(entity_id)

    @property
    def has_catalog(self) -> bool:
        return self.feat_catalog is not None


# ---------------------------------------------------------------------------
# 2. Unified EpisodicTransitionStore (Fast Dyna Overlay + Slow Burst Buffer)
# ---------------------------------------------------------------------------

@dataclass
class TransitionRecord:
    outcome_set: frozenset[int]
    n_obs: int = 1
    k_out: int = 1
    seen_outcomes: set[frozenset[int]] = field(default_factory=set)
    aleatoric_parked: bool = False
    deterministic_confirmed: bool = False
    provenance: str = "direct_probe"  # 'direct_probe' | 'analogy_prior' | 'cf_suspension'
    is_inspection: bool = False
    blocked: bool = False
    last_step: int = 0


class EpisodicTransitionStore:
    """Single bounded store serving both O(1) fast lookup and slow views3 consolidation bursts.

    Enforces `committed_has_no_cf`: exploratory `cf_suspension` traces live in a quarantined
    overlay and can never overwrite committed records directly.
    """

    BYTES_PER_RECORD = 32  # compact accounting: (s, a, target/mask, counts, flags, prov)

    def __init__(self, cap: int | None = None, max_probe_repeats: int = 3) -> None:
        self.cap = cap
        self.max_probe_repeats = max_probe_repeats
        self.records: dict[tuple[int, int], TransitionRecord] = {}
        self.cf_records: dict[tuple[int, int], TransitionRecord] = {}
        self.nogoods: set[tuple[int, int, int]] = set()  # (s, a, blocked_or_bad_target)
        self.stochastic_states_by_action: dict[int, set[int]] = {}
        self.aleatoric_actions: set[int] = set()
        self.observed_inspections: set[int] = set()  # strictly inferred from observed res.is_inspection!
        self.step_clock: int = 0
        self.evictions: int = 0

    def record(
        self,
        s: int,
        a: int,
        outcome_set: frozenset[int],
        *,
        is_inspection: bool = False,
        blocked: bool = False,
        provenance: str = "direct_probe",
    ) -> TransitionRecord:
        self.step_clock += 1
        key = (int(s), int(a))
        target_map = self.cf_records if provenance == "cf_suspension" else self.records
        if is_inspection and target_map is self.records:
            self.observed_inspections.add(int(a))

        if key in target_map:
            rec = target_map[key]
            rec.n_obs += 1
            rec.last_step = self.step_clock
            if outcome_set not in rec.seen_outcomes:
                rec.seen_outcomes.add(outcome_set)
                rec.k_out = len(rec.seen_outcomes)
            rec.outcome_set = outcome_set
            rec.blocked = blocked
            # Deterministic action & closed-set inspection semantics: k_out > 1 flags stochastic Noisy-TV
            if rec.n_obs >= 2:
                if rec.k_out > 1:
                    rec.aleatoric_parked = True
                    if target_map is self.records:
                        ss = self.stochastic_states_by_action.setdefault(int(a), set())
                        ss.add(int(s))
                        if len(ss) >= 2:
                            self.aleatoric_actions.add(int(a))
                else:
                    rec.deterministic_confirmed = True
            return rec

        if target_map is self.records and self.cap is not None and len(self.records) >= self.cap:
            # Evict oldest non-parked entry (keep aleatoric_parked flags so Noisy-TV stays parked)
            evict_key = None
            oldest = 10**18
            for k, r in self.records.items():
                if not r.aleatoric_parked and r.last_step < oldest:
                    oldest = r.last_step
                    evict_key = k
            if evict_key is None:
                evict_key = min(self.records.keys(), key=lambda k: self.records[k].last_step)
            del self.records[evict_key]
            self.evictions += 1

        rec = TransitionRecord(
            outcome_set=outcome_set,
            n_obs=1,
            k_out=1,
            seen_outcomes={outcome_set},
            aleatoric_parked=False,
            deterministic_confirmed=False,
            provenance=provenance,
            is_inspection=is_inspection,
            blocked=blocked,
            last_step=self.step_clock,
        )
        target_map[key] = rec
        return rec

    def add_nogood(self, s: int, a: int, t: int) -> None:
        self.nogoods.add((int(s), int(a), int(t)))

    def is_nogood(self, s: int, a: int, t: int) -> bool:
        return (int(s), int(a), int(t)) in self.nogoods

    def get(self, s: int, a: int, include_cf: bool = False) -> TransitionRecord | None:
        key = (int(s), int(a))
        if include_cf and key in self.cf_records:
            return self.cf_records[key]
        return self.records.get(key)

    def clear_cf(self) -> None:
        self.cf_records.clear()

    def promote_cf(self, keys: list[tuple[int, int]] | None = None) -> int:
        """Promote verified cf_suspension records into committed direct_probe records."""
        to_move = list(self.cf_records.keys()) if keys is None else [k for k in keys if k in self.cf_records]
        moved = 0
        for k in to_move:
            rec = self.cf_records.pop(k)
            self.record(
                k[0], k[1], rec.outcome_set,
                is_inspection=rec.is_inspection,
                blocked=rec.blocked,
                provenance="direct_probe",
            )
            moved += 1
        return moved

    def assert_committed_has_no_cf(self) -> None:
        for rec in self.records.values():
            assert rec.provenance != "cf_suspension", "Invariant violation: cf_suspension leaked into committed store"

    def retained_bytes(self) -> int:
        return len(self.records) * self.BYTES_PER_RECORD + len(self.nogoods) * 12

    def build_masks(self, n_rel: int, n_ent: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (R_obs, avail) bool tensors of shape (n_rel, n_ent, n_ent) and (n_rel, n_ent)."""
        R_obs = torch.zeros((n_rel, n_ent, n_ent), dtype=torch.bool)
        avail = torch.zeros((n_rel, n_ent), dtype=torch.bool)
        for (s, a), rec in self.records.items():
            if (
                a < n_rel
                and a not in self.aleatoric_actions
                and not rec.aleatoric_parked
                and rec.provenance == "direct_probe"
            ):
                avail[a, s] = True
                for t in rec.outcome_set:
                    R_obs[a, s, t] = True
        return R_obs, avail


# ---------------------------------------------------------------------------
# 3. Faithful CPU-Native OnlineViews3Core (lin_0, nl_0, lin_1 + B2-inter)
# ---------------------------------------------------------------------------

def balanced_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact v6 balanced BCE over available rows (mask shape: (R, S))."""
    m = mask[..., None].float()
    y = target.float()
    pos = y * m
    neg = (1.0 - y) * m
    lp = (F.softplus(-logits) * pos).flatten(1).sum(1) / pos.flatten(1).sum(1).clamp(min=1.0)
    ln = (F.softplus(logits) * neg).flatten(1).sum(1) / neg.flatten(1).sum(1).clamp(min=1.0)
    return 0.5 * (lp + ln)


def answer_nll(lg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact v6 P6.answer_nll for leak-free Fixed Share prequential routing."""
    yb = y.bool()
    if not bool(yb.any()) or bool(yb.all()):
        return lg.new_zeros(())
    neg = torch.logsumexp(lg[~yb], dim=0)
    a = lg[yb]
    return -(a - torch.logaddexp(a, neg)).mean()


def lin_poe_mix(lgs: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    """Exact log-space mixture logit over V views."""
    stacked = torch.stack(lgs, dim=-2)  # (..., V, N)
    log_w = torch.log(w.clamp(min=1e-12))[..., :, None]  # (..., V, 1)
    log_p = torch.logsumexp(log_w - F.softplus(-stacked), dim=-2)
    log_q = torch.logsumexp(log_w - F.softplus(stacked), dim=-2)
    return log_p - log_q


class Views3SingleView(nn.Module):
    """Exact v6 View (lin or nl) with factorized shared basis B and K-branch soft-OR heads."""

    def __init__(self, kind: str, z: torch.Tensor, n_rel: int, seed: int, d: int = 64, k: int = 4, h: int = 16) -> None:
        super().__init__()
        self.kind = kind
        self.d, self.k, self.h = d, k, h
        self.n_rel = n_rel
        self.register_buffer("z", z.float())
        pz = z.shape[1]
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.l1 = nn.Parameter(rn(pz, d) / (pz ** 0.5))
        self.lb = nn.Parameter(torch.zeros(d))
        if kind == "nl":
            self.e1 = nn.Parameter(rn(pz, 128) / (pz ** 0.5))
            self.eb1 = nn.Parameter(torch.zeros(128))
            self.e2 = nn.Parameter(rn(128, d) / (128 ** 0.5))
            self.eb2 = nn.Parameter(torch.zeros(d))
        self.B = nn.Parameter(rn(h, d, d) / (d ** 0.5))
        self.kcode = nn.Parameter(rn(n_rel, k, 2 * h) / ((2 * h) ** 0.5))
        self.kbias = nn.Parameter(torch.zeros(n_rel, k))
        self.sigma = 0.0
        self.gen = torch.Generator().manual_seed(seed + 9001)

    @property
    def E(self) -> torch.Tensor:
        lin = F.normalize(self.z @ self.l1 + self.lb, dim=1)
        if self.kind != "nl":
            return lin
        nl = F.normalize(torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2, dim=1)
        return F.normalize(lin + nl, dim=1)

    def compile_M(self) -> torch.Tensor:
        c = self.kcode
        rk = self.n_rel * self.k
        Bf = self.B.reshape(self.h, self.d * self.d)
        Bb = self.B.transpose(1, 2).contiguous().reshape(self.h, self.d * self.d)
        M = c[..., : self.h].reshape(rk, self.h) @ Bf + c[..., self.h :].reshape(rk, self.h) @ Bb
        return M.reshape(self.n_rel, self.k, self.d, self.d).contiguous()

    def logits_all(self, rels: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        E = self.E
        c = self.kcode[rels]
        nr = int(rels.numel())
        rk = nr * self.k
        Bf = self.B.reshape(self.h, self.d * self.d)
        Bb = self.B.transpose(1, 2).contiguous().reshape(self.h, self.d * self.d)
        M = (c[..., : self.h].reshape(rk, self.h) @ Bf + c[..., self.h :].reshape(rk, self.h) @ Bb).reshape(nr, self.k, self.d, self.d)
        Es = E[src]  # (S, d)
        q = torch.matmul(Es.unsqueeze(0).unsqueeze(0), M.transpose(-1, -2))  # (nr, k, S, d)
        s = torch.matmul(q, E.T) + self.kbias[rels][:, :, None, None]        # (nr, k, S, N)
        if self.training and self.sigma > 0.0:
            s = s + self.sigma * torch.randn(s.shape[:3] + (1,), generator=self.gen)
        return torch.logsumexp(s, dim=1)


class CompiledViewFast:
    """Zero-parameter CompiledView + exact B2-inter proposer (forward M and transpose M^T)."""

    def __init__(self, E: torch.Tensor, M: torch.Tensor, b: torch.Tensor) -> None:
        self.E = E.detach()
        self.M = M.detach()
        self.b = b.detach()

    def branch_scores(self, rel: int, src: torch.Tensor) -> torch.Tensor:
        q = torch.matmul(self.E[src].unsqueeze(0), self.M[rel].transpose(-1, -2))  # (K, S, D)
        return torch.matmul(q, self.E.T) + self.b[rel][:, None, None]              # (K, S, N)

    def logits(self, rel: int, src: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(self.branch_scores(rel, src), dim=0)

    def b2_inter_candidates(self, rel: int, src: torch.Tensor, tau_branch: float = 0.0) -> torch.Tensor:
        bs = self.branch_scores(rel, src)  # (K, S, N)
        thresh = tau_branch - math.log(bs.shape[0])
        return (bs > thresh).any(dim=0)

    def transposed(self) -> "CompiledViewFast":
        return CompiledViewFast(self.E, self.M.transpose(-1, -2).contiguous(), self.b)


class OnlineViews3Core:
    """Online 3-view asymmetric core (lin_0, nl_0, lin_1) with Fixed Share and matched-CPU update regimes.

    Uniform slots across all n_rel actions (no ground-truth exclusion of Noisy-TV!).
    Relations with 0 observed rows (preq_n[r] == 0) abstain cleanly (predict empty/False rather than
    ~32k random-init FPs).
    """

    def __init__(
        self,
        z: torch.Tensor,
        n_rel: int,
        seed: int,
        *,
        d: int = 64,
        k: int = 4,
        h: int = 16,
        lr: float = 1e-2,
        wd: float = 0.02,
        eta: float = 0.1,
        alpha: float = 0.01,
        update_mode: str = "warm_start_burst",
        shrink_alpha: float = 0.90,
    ) -> None:
        self.z = z.float()
        self.n_ent = int(z.shape[0])
        self.n_rel = int(n_rel)
        self.seed = int(seed)
        self.d, self.k, self.h = d, k, h
        self.lr, self.wd = lr, wd
        self.eta, self.alpha = eta, alpha
        self.update_mode = update_mode
        self.shrink_alpha = shrink_alpha
        self.burst_count = 0
        self.total_opt_steps = 0

        self.views = self._make_views(seed)
        self.w = torch.full((n_rel, 3), 1.0 / 3.0, dtype=torch.float64)
        self.p_preq = torch.full((n_rel,), 0.0, dtype=torch.float64)
        self.preq_n = torch.zeros(n_rel, dtype=torch.long)
        self.opt: torch.optim.AdamW | None = None
        self.batch_gen = torch.Generator().manual_seed(seed + 777)
        self.cviews: list[CompiledViewFast] = []
        self.cviews_T: list[CompiledViewFast] = []
        self._cached_logits: torch.Tensor | None = None
        self._cached_peer_u: torch.Tensor | None = None
        self._cached_mpos: torch.Tensor | None = None
        self.recompile()

    def _make_views(self, seed: int) -> list[Views3SingleView]:
        return [
            Views3SingleView("lin", self.z, self.n_rel, seed + 100, d=self.d, k=self.k, h=self.h),
            Views3SingleView("nl", self.z, self.n_rel, seed + 200, d=self.d, k=self.k, h=self.h),
            Views3SingleView("lin", self.z, self.n_rel, seed + 5000, d=self.d, k=self.k, h=self.h),
        ]

    def _make_opt(self, rel_mask: set[int] | None = None) -> torch.optim.AdamW:
        named = [(k, p) for m in self.views for k, p in m.named_parameters()]
        return torch.optim.AdamW(
            [
                {"params": [p for k, p in named if k in ("B", "kcode")], "weight_decay": self.wd},
                {"params": [p for k, p in named if k not in ("B", "kcode")], "weight_decay": 0.0},
            ],
            lr=self.lr,
        )

    def persistent_core_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for m in self.views for p in m.parameters())

    def fixed_share_bytes(self) -> int:
        return self.w.numel() * self.w.element_size() + self.p_preq.numel() * self.p_preq.element_size()

    def peak_adamw_workspace_bytes(self) -> int:
        return 2 * self.persistent_core_bytes()

    @torch.no_grad()
    def prequential_observe(self, rel: int, src: int, target_set: frozenset[int]) -> float:
        """Score arriving (rel, src) BEFORE any gradient update; update Fixed Share w & online p_preq."""
        if rel >= self.n_rel:
            return 0.0
        st = torch.tensor([src], dtype=torch.long)
        y = torch.zeros(self.n_ent, dtype=torch.bool)
        for t in target_set:
            y[t] = True
        lgs = [cv.logits(rel, st)[0] for cv in self.cviews]
        nll = torch.stack([answer_nll(lg, y) for lg in lgs]).double()
        wr = self.w[rel] * torch.exp(-self.eta * (nll - nll.min()))
        wr = wr / wr.sum().clamp(min=1e-12)
        self.w[rel] = (1.0 - self.alpha) * wr + self.alpha / 3.0

        mix_lg = lin_poe_mix(lgs, self.w[rel].float())
        pred = (mix_lg > 0.0) if int(self.preq_n[rel]) > 0 else torch.zeros_like(y)
        hit = 1.0 if bool(pred.eq(y).all()) else 0.0
        self.preq_n[rel] += 1
        n = int(self.preq_n[rel])
        beta = max(0.15, 1.0 / n)
        self.p_preq[rel] = (1.0 - beta) * self.p_preq[rel] + beta * hit
        return hit

    def consolidate_burst(
        self,
        store: EpisodicTransitionStore,
        n_steps: int = 60,
        batch_size: int = 64,
        sigma0: float = 1.0,
        freeze_rels: set[int] | None = None,
    ) -> int:
        """Run a bounded consolidation burst on the unified EpisodicTransitionStore."""
        R_obs, avail = store.build_masks(self.n_rel, self.n_ent)
        if freeze_rels:
            for fr in freeze_rels:
                if fr < self.n_rel:
                    avail[fr] = False
        if not bool(avail.any()):
            return 0
        self.burst_count += 1

        if self.update_mode == "periodic_micro_refit":
            self.views = self._make_views(self.seed + 37 * self.burst_count)
            opt = self._make_opt()
        elif self.update_mode == "shrink_and_perturb_burst":
            fresh = self._make_views(self.seed + 53 * self.burst_count)
            with torch.no_grad():
                for m, mf in zip(self.views, fresh):
                    for p, pf in zip(m.parameters(), mf.parameters()):
                        p.mul_(self.shrink_alpha).add_(pf, alpha=1.0 - self.shrink_alpha)
            opt = self._make_opt()
        elif self.update_mode == "warm_start_burst":
            if self.opt is None:
                self.opt = self._make_opt()
            opt = self.opt
        else:
            raise ValueError(f"Unknown update_mode: {self.update_mode}")

        # Freeze heads of protected relations cleanly if requested (e.g. A4 S2 non-destructive split)
        frozen_snap: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if freeze_rels:
            frozen_snap = [(m.kcode.detach().clone(), m.kbias.detach().clone()) for m in self.views]

        allr = torch.arange(self.n_rel, dtype=torch.long)
        avail_any_src = avail.any(dim=0).nonzero(as_tuple=False).flatten()
        n_avail_src = int(avail_any_src.numel())
        if n_avail_src == 0:
            return 0

        steps_done = 0
        for step in range(n_steps):
            if n_avail_src <= batch_size:
                src = avail_any_src
            else:
                perm = torch.randperm(n_avail_src, generator=self.batch_gen)[:batch_size]
                src = avail_any_src[perm]
            frac = step / max(1, n_steps - 1)
            sig = sigma0 * max(0.0, 1.0 - 2.0 * frac) if frac < 0.5 else 0.0
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros(())
            for m in self.views:
                m.sigma = sig
                m.train()
                lg = m.logits_all(allr, src)
                loss = loss + balanced_bce(lg, R_obs[:, src], avail[:, src]).mean()
                m.eval()
            loss.backward()
            opt.step()
            if freeze_rels and frozen_snap is not None:
                with torch.no_grad():
                    for m, (kc0, kb0) in zip(self.views, frozen_snap):
                        for fr in freeze_rels:
                            m.kcode[fr].copy_(kc0[fr])
                            m.kbias[fr].copy_(kb0[fr])
            steps_done += 1

        if self.update_mode != "warm_start_burst":
            del opt
        self.total_opt_steps += steps_done
        self.recompile()
        return steps_done

    @torch.no_grad()
    def recompile(self) -> None:
        self.cviews = [CompiledViewFast(m.E, m.compile_M(), m.kbias) for m in self.views]
        self.cviews_T = [cv.transposed() for cv in self.cviews]
        self._cached_logits = None
        self._cached_peer_u = None
        self._cached_mpos = None

    @torch.no_grad()
    def _ensure_cache(self) -> None:
        if self._cached_logits is not None:
            return
        all_s = torch.arange(self.n_ent, dtype=torch.long)
        mix_all = torch.empty((self.n_rel, self.n_ent, self.n_ent), dtype=torch.float32)
        peer_u = torch.empty((self.n_rel, self.n_ent), dtype=torch.float32)
        mpos = torch.empty((self.n_rel,), dtype=torch.float32)
        for r in range(self.n_rel):
            lgs = [cv.logits(r, all_s) for cv in self.cviews]
            mix = lin_poe_mix(lgs, self.w[r].float().expand(self.n_ent, 3))
            mix_all[r] = mix
            probs = torch.stack([torch.sigmoid(lg) for lg in lgs], dim=0)
            spread = probs.max(dim=0).values - probs.min(dim=0).values
            peer_u[r] = spread.max(dim=-1).values
            if int(self.preq_n[r]) == 0:
                mpos[r] = 0.0
            else:
                pos_vals = mix[mix > 0.0]
                mpos[r] = float(pos_vals.mean()) if pos_vals.numel() > 0 else 0.0
        self._cached_logits = mix_all
        self._cached_peer_u = peer_u
        self._cached_mpos = mpos

    @torch.no_grad()
    def predict_all_bool(self) -> torch.Tensor:
        """Predict boolean adjacency (R, N, N), abstaining (False) on any relation with 0 observed rows."""
        self._ensure_cache()
        assert self._cached_logits is not None
        out = self._cached_logits > 0.0
        for r in range(self.n_rel):
            if int(self.preq_n[r]) == 0:
                out[r] = False
        return out

    @torch.no_grad()
    def empirical_fit_stats(self, store: EpisodicTransitionStore) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], bool]]:
        """Return (train_fit_acc[R], n_obs_rel[R], row_error_map[(s,a)]) on current committed store."""
        pred_b = self.predict_all_bool().numpy()
        hits = np.zeros(self.n_rel, dtype=np.int32)
        cnts = np.zeros(self.n_rel, dtype=np.int32)
        row_err: dict[tuple[int, int], bool] = {}
        for (s, a), rec in store.records.items():
            if a < self.n_rel and not rec.aleatoric_parked and rec.provenance == "direct_probe":
                cnts[a] += 1
                pred_set = frozenset(np.flatnonzero(pred_b[a, s]).tolist())
                ok = (pred_set == rec.outcome_set)
                if ok:
                    hits[a] += 1
                row_err[(s, a)] = (not ok)
        fit_acc = np.where(cnts > 0, hits / np.maximum(1, cnts), 0.0).astype(np.float64)
        return fit_acc, cnts, row_err

    @torch.no_grad()
    def v3_margin_pos(self, rel: int) -> float:
        self._ensure_cache()
        assert self._cached_mpos is not None
        return float(self._cached_mpos[rel])


# ---------------------------------------------------------------------------
# 4. Leak-Free Track 1a Active Combinator Version Space (mitm_oe)
# ---------------------------------------------------------------------------

class MitmOEVersionSpace:
    """Dynamically searches short Tarski combinators (r_a;r_b, r_a^{-1};r_b, r_a U r_b) for ANY
    non-parked relation r in terms of OTHER empirically high-confidence relations r' != r.
    Zero ground-truth base_rels / comp_rels role hints!
    """

    def __init__(self, n_actions: int, n_ent: int, tau_prim: float = 3.5, min_prim_obs: int = 8) -> None:
        self.n_actions = n_actions
        self.n_ent = n_ent
        self.tau_prim = tau_prim
        self.min_prim_obs = min_prim_obs
        self.confident_prims: list[int] = []
        self.programs: list[tuple[str, int, int]] = []
        self._prog_tables: list[np.ndarray] = []
        self.surviving: dict[int, list[int]] = {}
        self._disagree_cache: dict[int, np.ndarray] = {}

    def refresh_tables(
        self,
        core: OnlineViews3Core,
        store: EpisodicTransitionStore,
        fit_acc: np.ndarray,
        n_obs_rel: np.ndarray,
    ) -> None:
        pred_bool = core.predict_all_bool().numpy()
        assert core._cached_mpos is not None
        mpos = core._cached_mpos.numpy()

        # Empirically identify high-confidence primitive candidates (strictly excluding aleatoric actions)
        prims = [
            r for r in range(self.n_actions)
            if r not in store.aleatoric_actions
            and int(n_obs_rel[r]) >= self.min_prim_obs
            and float(fit_acc[r]) >= 0.85
            and float(mpos[r]) >= self.tau_prim
        ]
        # Keep only degree <= 2 primitives as combinator building blocks
        prims_clean: list[int] = []
        base_mat: dict[int, np.ndarray] = {}
        for r in prims:
            M = pred_bool[r].copy()
            for (s, a), rec in store.records.items():
                if a == r and not rec.aleatoric_parked and rec.provenance == "direct_probe":
                    M[s, :] = False
                    for t in rec.outcome_set:
                        M[s, t] = True
            mean_deg = float(M.sum(axis=1).mean())
            if 0.5 <= mean_deg <= 2.5:
                prims_clean.append(r)
                base_mat[r] = M

        self.confident_prims = prims_clean
        self.programs = []
        self._prog_tables = []
        self.surviving = {}
        self._disagree_cache = {}
        if len(prims_clean) < 2:
            return

        # Build combinators ONLY from deg-1 primitives (for comp/inv_comp) and all prims_clean (for union)
        deg1_prims = [r for r in prims_clean if float(base_mat[r].sum(axis=1).mean()) <= 1.25]
        base_f32 = {r: base_mat[r].astype(np.float32) for r in prims_clean}
        for ra in deg1_prims:
            for rb in deg1_prims:
                if ra == rb:
                    continue
                self.programs.append(("comp", ra, rb))
                self._prog_tables.append((base_f32[ra] @ base_f32[rb]) > 0.5)
                self.programs.append(("inv_comp", ra, rb))
                self._prog_tables.append((base_f32[ra].T @ base_f32[rb]) > 0.5)
                if ra < rb:
                    self.programs.append(("union", ra, rb))
                    self._prog_tables.append(base_mat[ra] | base_mat[rb])

        if not self.programs:
            return

        # For EVERY non-parked relation rc that is not yet fully converged on neural views3,
        # filter candidate programs using ONLY building blocks r' != rc!
        for rc in range(self.n_actions):
            if rc in store.aleatoric_actions:
                continue
            obs_rows = [
                (s, rec.outcome_set)
                for (s, a), rec in store.records.items()
                if a == rc and not rec.aleatoric_parked and rec.provenance == "direct_probe"
            ]
            # Need at least 2 observed rows to filter combinators cleanly
            if len(obs_rows) < 2:
                continue
            valid_pis = [pi for pi, (_, ra, rb) in enumerate(self.programs) if ra != rc and rb != rc]
            if not valid_pis:
                continue
            exact_hits: list[int] = []
            for pi in valid_pis:
                T = self._prog_tables[pi]
                ok = True
                for s, tset in obs_rows:
                    if frozenset(np.flatnonzero(T[s]).tolist()) != tset:
                        ok = False
                        break
                if ok:
                    exact_hits.append(pi)
            if not exact_hits:
                continue
            self.surviving[rc] = exact_hits
            vec = np.zeros(self.n_ent, dtype=np.float32)
            if len(exact_hits) > 1:
                sub = exact_hits[:32]
                denom = math.log2(len(sub))
                for s in range(self.n_ent):
                    counts: dict[bytes, int] = {}
                    for pi in sub:
                        sig = self._prog_tables[pi][s].tobytes()
                        counts[sig] = counts.get(sig, 0) + 1
                    if len(counts) > 1:
                        tot = float(len(sub))
                        ent = -sum((c / tot) * math.log2(c / tot) for c in counts.values())
                        vec[s] = float(ent / denom)
            self._disagree_cache[rc] = vec

    def disagreement_score(self, rc: int, s: int) -> float:
        vec = self._disagree_cache.get(rc)
        return float(vec[s]) if vec is not None else 0.0

    def resolved_prediction(self, rc: int, min_obs: int = 3, store: EpisodicTransitionStore | None = None) -> np.ndarray | None:
        """Return unique surviving combinator table when verified across >= min_obs rows."""
        cand = self.surviving.get(rc)
        if not cand or not self._prog_tables:
            return None
        if store is not None:
            n_rc = sum(1 for (s, a), rec in store.records.items() if a == rc and not rec.aleatoric_parked and rec.provenance == "direct_probe")
            if n_rc < min_obs:
                return None
        ref = self._prog_tables[cand[0]]
        if len(cand) == 1:
            return ref
        if all(np.array_equal(ref, self._prog_tables[pi]) for pi in cand[1:8]):
            return ref
        return None


# ---------------------------------------------------------------------------
# 5. Travel-Aware Cluster ActiveProber (Leak-Free, Random Action Tie-Break)
# ---------------------------------------------------------------------------

def shortest_paths_from(
    n_ent: int,
    adj_move: dict[int, list[tuple[int, int]]],
    start: int,
) -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
    dist = {start: 0}
    parent: dict[int, tuple[int, int]] = {}
    q = deque([start])
    while q:
        u = q.popleft()
        du = dist[u]
        for a, v in adj_move.get(u, ()):
            if v not in dist:
                dist[v] = du + 1
                parent[v] = (u, a)
                q.append(v)
    return dist, parent


def reconstruct_action_path(
    parent: dict[int, tuple[int, int]], start: int, goal: int
) -> list[tuple[int, int]]:
    if start == goal:
        return []
    path: list[tuple[int, int]] = []
    cur = goal
    while cur != start:
        prev, a = parent[cur]
        path.append((prev, a))
        cur = prev
    path.reverse()
    return path


class ActiveProber:
    """Selects next interactive probe with random action tie-breaking, late-gated algebraic surprise,
    residual-triggered Noisy-TV determinism checking, and top-k cluster amortization."""

    def __init__(
        self,
        n_ent: int,
        n_actions: int,
        *,
        cluster_k: int = 3,
        alpha_nav: float = 1.0,
        use_algebraic_surprise: bool = True,
        use_combinator_vs: bool = True,
        use_opportunistic: bool = True,
        tau_margin: float = 4.0,
        tau_opp: float = 0.35,
    ) -> None:
        self.n_ent = n_ent
        self.n_actions = n_actions
        self.cluster_k = cluster_k
        self.alpha_nav = alpha_nav
        self.use_algebraic_surprise = use_algebraic_surprise
        self.use_combinator_vs = use_combinator_vs
        self.use_opportunistic = use_opportunistic
        self.tau_margin = tau_margin
        self.tau_opp = tau_opp

    def _empirical_deg1_and_bijective(self, store: EpisodicTransitionStore) -> tuple[set[int], set[int]]:
        counts: dict[int, int] = {}
        deg1_ok: dict[int, bool] = {}
        seen_dst: dict[int, set[int]] = {}
        inj_ok: dict[int, bool] = {}
        for (s, a), rec in store.records.items():
            if rec.aleatoric_parked or rec.provenance != "direct_probe" or rec.blocked:
                continue
            counts[a] = counts.get(a, 0) + 1
            if len(rec.outcome_set) != 1:
                deg1_ok[a] = False
                inj_ok[a] = False
            else:
                deg1_ok.setdefault(a, True)
                dst = next(iter(rec.outcome_set))
                sd = seen_dst.setdefault(a, set())
                if dst in sd:
                    inj_ok[a] = False
                else:
                    sd.add(dst)
                    inj_ok.setdefault(a, True)
        deg1_rels = {a for a, c in counts.items() if c >= 8 and deg1_ok.get(a, False)}
        bij_rels = {a for a in deg1_rels if inj_ok.get(a, False)}
        return deg1_rels, bij_rels

    def epistemic_table(
        self,
        core: OnlineViews3Core,
        store: EpisodicTransitionStore,
        vs: MitmOEVersionSpace | None = None,
        risky_actions: set[int] | None = None,
    ) -> np.ndarray:
        """Compute leak-free U(s, a) matrix of shape (N, n_actions)."""
        U = np.zeros((self.n_ent, self.n_actions), dtype=np.float32)
        core._ensure_cache()
        assert core._cached_logits is not None and core._cached_peer_u is not None and core._cached_mpos is not None
        logits_np = core._cached_logits.numpy()
        peer_u_np = core._cached_peer_u.numpy()
        mpos_np = core._cached_mpos.numpy()
        fit_acc, n_obs_rel, row_err = core.empirical_fit_stats(store)

        deg1_rels, bij_rels = self._empirical_deg1_and_bijective(store) if self.use_algebraic_surprise else (set(), set())

        for a in range(self.n_actions):
            if a in store.aleatoric_actions:
                continue
            n_a = int(n_obs_rel[a])
            if n_a == 0:
                # Unprobed relation: high uniform curiosity so every action gets explored early!
                U[:, a] = 0.85
                continue

            # Learnedness via calibrated v3_margin_pos (m_gap) + sample-count uncertainty;
            # NOTE: fit_acc is used ONLY to certify "solved" (never as a bonus for unlearnable/hard rels!)
            vs_resolved = (vs is not None and self.use_combinator_vs and vs.resolved_prediction(a, min_obs=3, store=store) is not None)
            solved_neural = (n_a >= 12 and mpos_np[a] >= self.tau_margin and float(fit_acc[a]) >= 0.95)
            if vs_resolved or solved_neural:
                rel_unlearned = 0.02
            else:
                m_gap = 1.0 / (1.0 + math.exp(mpos_np[a] - self.tau_margin))
                cnt_u = 0.40 / math.sqrt(1.0 + n_a / 4.0)
                rel_unlearned = min(1.0, max(0.20, 0.70 * m_gap + cnt_u))

            pred_deg = (logits_np[a] > 0.0).sum(axis=1)
            min_abs_margin = np.abs(logits_np[a]).min(axis=1)
            row_tie = 0.30 * peer_u_np[a] + 0.15 * np.exp(-0.5 * min_abs_margin)
            u_col = rel_unlearned * (0.70 + row_tie)

            # Late-gated zero-label algebraic surprise (ONLY on nearly converged relations: mpos >= 3.0 & fit >= 0.85)
            nearly_converged = (mpos_np[a] >= 3.0 and float(fit_acc[a]) >= 0.85 and n_a >= 8)
            if self.use_algebraic_surprise and nearly_converged and a in deg1_rels:
                deg_viol = (pred_deg != 1).astype(np.float32)
                u_col = u_col + 0.80 * deg_viol
            if self.use_algebraic_surprise and nearly_converged and a in bij_rels:
                top_y = logits_np[a].argmax(axis=1)
                rev_best = logits_np[a][:, top_y].argmax(axis=0)
                rt_viol = (rev_best != np.arange(self.n_ent)).astype(np.float32)
                u_col = u_col + 0.50 * rt_viol

            # Leak-free combinator version-space halving boost
            if vs is not None and self.use_combinator_vs and a in vs.surviving and not vs_resolved:
                for s in range(self.n_ent):
                    vs_d = vs.disagreement_score(a, s)
                    if vs_d > 0.0:
                        u_col[s] += 1.50 * vs_d

            U[:, a] = u_col

        # Track which actions have already had >= 2 deterministic confirmation checks (leak-free!)
        det_confirmed_cnt: dict[int, int] = {}
        for (_, a), rec in store.records.items():
            if rec.deterministic_confirmed:
                det_confirmed_cnt[a] = det_confirmed_cnt.get(a, 0) + 1

        # Zero out verified direct observations — EXCEPT allow 1 leak-free determinism confirmation check
        # on (a) newly observed local inspection actions (0 transit cost to re-check once!) or
        # (b) any action with poor empirical fit after a consolidation burst.
        # Automatically catches Noisy-TV in 2-4 steps regardless of its permuted index!
        for (s, a), rec in store.records.items():
            if a >= self.n_actions:
                continue
            if rec.aleatoric_parked or a in store.aleatoric_actions:
                U[s, a] = 0.0
            elif rec.provenance == "direct_probe":
                needs_insp_det_check = (
                    rec.is_inspection
                    and rec.n_obs == 1
                    and not rec.deterministic_confirmed
                    and det_confirmed_cnt.get(a, 0) < 1
                    and len(store.stochastic_states_by_action.get(a, ())) < 2
                )
                needs_resid_det_check = (
                    rec.n_obs == 1
                    and not rec.deterministic_confirmed
                    and det_confirmed_cnt.get(a, 0) < 2
                    and core.burst_count >= 1
                    and int(n_obs_rel[a]) >= 2
                    and float(fit_acc[a]) < 0.50
                    and row_err.get((s, a), False)
                )
                if needs_insp_det_check or needs_resid_det_check:
                    U[s, a] = 1.20
                else:
                    U[s, a] = 0.0

        # Sink safety: down-weight unverified potentially non-reversible actions while safe probes remain
        if risky_actions:
            safe_cols = [a for a in range(self.n_actions) if a not in risky_actions]
            if safe_cols and float(U[:, safe_cols].max()) > 0.15:
                for ra in risky_actions:
                    U[:, ra] *= 0.05

        return U

    def choose_next_target(
        self,
        s_curr: int,
        U: np.ndarray,
        adj_move: dict[int, list[tuple[int, int]]],
        rng: np.random.Generator,
    ) -> tuple[int, int, list[tuple[int, int]]]:
        """Return (target_state, target_action, transit_path) with RANDOM tie-breaking over both states AND actions."""
        dist, parent = shortest_paths_from(self.n_ent, adj_move, s_curr)
        best_score = -1.0
        best_s = s_curr
        row0 = U[s_curr]
        best_a = int(np.argmax(row0 + 1e-7 * rng.random(row0.shape)))

        for s, d in dist.items():
            row = U[s]
            pos = row[row > 1e-6]
            if pos.size == 0:
                continue
            k_eff = min(self.cluster_k, int(pos.size))
            top_vals = np.partition(pos, -k_eff)[-k_eff:]
            score = float(top_vals.sum()) / (k_eff + self.alpha_nav * d)
            score += 1e-7 * float(rng.random())
            if score > best_score:
                best_score = score
                best_s = s
                best_a = int(np.argmax(row + 1e-7 * rng.random(row.shape)))

        path = reconstruct_action_path(parent, s_curr, best_s)
        return best_s, best_a, path


# ---------------------------------------------------------------------------
# 6. Online Incremental Track 2a Structural Analogy (Support-Normalized crst_full)
# ---------------------------------------------------------------------------

def _verified_crst_rates(
    A_obs: np.ndarray,  # (R, N, N) bool
    avail: np.ndarray,  # (R, N) bool
) -> tuple[np.ndarray, np.ndarray]:
    """Support-normalized conditional C_rst strictly over verified-closed triples (BLAS float32)."""
    R, N, _ = A_obs.shape
    C = np.zeros((R, R, R), dtype=np.float64)
    supp = np.zeros((R, R, R), dtype=np.int32)
    A_f32 = A_obs.astype(np.float32)
    for r in range(R):
        xs_r = avail[r]
        if not xs_r.any():
            continue
        for s in range(R):
            Mr = A_f32[r] * xs_r[:, None].astype(np.float32) * avail[s][None, :].astype(np.float32)
            if not Mr.any():
                continue
            two_hop = (Mr @ A_f32[s]) > 0.5
            row_counts = two_hop.sum(axis=1)
            for t in range(R):
                valid_x = xs_r & avail[t] & (row_counts > 0)
                if not valid_x.any():
                    continue
                denom = int(two_hop[valid_x].sum())
                if denom == 0:
                    continue
                numer = int((two_hop[valid_x] & A_obs[t, valid_x]).sum())
                C[r, s, t] = numer / float(denom)
                supp[r, s, t] = denom
    return C, supp


class OnlineAnalogyAligner:
    """Incremental feature-free Track 2a alignment (verified-support crst_full + Sinkhorn/IsoRank)."""

    def __init__(
        self,
        A_prior: np.ndarray,
        tau_align: float = 0.85,
        min_obs_edges: int = 24,
        beta_analogy: float = 6.0,
        max_qap_obj: float = 0.45,
    ) -> None:
        self.A_prior = A_prior.astype(bool)
        self.R_A, self.N_A, _ = self.A_prior.shape
        avail_A = np.ones((self.R_A, self.N_A), dtype=bool)
        self.C_A, _ = _verified_crst_rates(self.A_prior, avail_A)
        self.deg_A = self.A_prior.sum(axis=2).mean(axis=1)
        self.sym_A = np.array(
            [(self.A_prior[r] & self.A_prior[r].T).sum() / max(1, self.A_prior[r].sum()) for r in range(self.R_A)]
        )
        self.tau_align = tau_align
        self.min_obs_edges = min_obs_edges
        self.beta_analogy = beta_analogy
        self.max_qap_obj = max_qap_obj

        self.certified: bool = False
        self.rel_map_B_to_A: list[int] | None = None
        self.S_align: np.ndarray | None = None
        self.obs_nodes: list[int] = []
        self.s_match: float = 0.0
        self.match_margin: float = 0.0

    def _fit_rel_perm(
        self,
        C_B: np.ndarray,
        supp_B: np.ndarray,
        deg_B: np.ndarray,
        sym_B: np.ndarray,
        seed: int = 0,
    ) -> tuple[list[int], float, float]:
        R_B = C_B.shape[0]
        assert R_B == self.R_A
        rng = np.random.default_rng(seed)

        D0 = np.abs(deg_B[:, None] - self.deg_A[None, :]) / (1.0 + np.maximum(deg_B[:, None], self.deg_A[None, :]))
        D0 = D0 + 0.5 * np.abs(sym_B[:, None] - self.sym_A[None, :])
        w_mask = supp_B > 0
        w_total = max(1.0, float(w_mask.sum()))

        def obj(pi: list[int]) -> float:
            p = np.asarray(pi, dtype=np.int64)
            unary = float(D0[np.arange(R_B), p].mean())
            if not w_mask.any():
                return unary
            C_A_perm = self.C_A[np.ix_(p, p, p)]
            diff = np.abs(C_B[w_mask] - C_A_perm[w_mask]).sum() / w_total
            return unary + 4.0 * float(diff)

        best_pi = list(range(R_B))
        best_val = obj(best_pi)
        starts = [list(range(R_B))] + [rng.permutation(R_B).tolist() for _ in range(24)]
        seen_local: dict[tuple[int, ...], float] = {}
        for st in starts:
            pi = list(st)
            val = obj(pi)
            improved = True
            while improved:
                improved = False
                for i in range(R_B):
                    for j in range(i + 1, R_B):
                        pi[i], pi[j] = pi[j], pi[i]
                        nv = obj(pi)
                        if nv + 1e-9 < val:
                            val = nv
                            improved = True
                        else:
                            pi[i], pi[j] = pi[j], pi[i]
            seen_local[tuple(pi)] = val
            if val < best_val:
                best_val = val
                best_pi = list(pi)

        sorted_vals = sorted(seen_local.values())
        second_val = sorted_vals[1] if len(sorted_vals) >= 2 else 1e9
        return best_pi, best_val, max(0.0, second_val - best_val)

    def update(
        self,
        A_B_obs: np.ndarray,
        avail_B: np.ndarray,
        use_support_norm: bool = True,
        anchors_B_to_A: dict[int, int] | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        R_B, N_B, _ = A_B_obs.shape
        total_obs_edges = int(A_B_obs.sum())
        obs_nodes_mask = avail_B.any(axis=0) | A_B_obs.any(axis=(0, 2)) | A_B_obs.any(axis=(0, 1))
        obs_nodes = np.flatnonzero(obs_nodes_mask).tolist()
        self.obs_nodes = obs_nodes

        if total_obs_edges < self.min_obs_edges or len(obs_nodes) < 8:
            self.certified = False
            return {"certified": False, "s_match": 0.0, "n_obs_nodes": len(obs_nodes), "n_obs_edges": total_obs_edges}

        deg_B = np.zeros(R_B, dtype=np.float64)
        sym_B = np.zeros(R_B, dtype=np.float64)
        for r in range(R_B):
            vr = avail_B[r]
            if vr.any():
                deg_B[r] = A_B_obs[r, vr].sum(axis=1).mean()
                both = A_B_obs[r] & vr[:, None] & vr[None, :]
                if both.any():
                    sym_B[r] = (both & A_B_obs[r].T).sum() / float(both.sum())
            else:
                deg_B[r] = 1.0

        if use_support_norm:
            C_B, supp_B = _verified_crst_rates(A_B_obs, avail_B)
        else:
            C_B = np.zeros((R_B, R_B, R_B), dtype=np.float64)
            supp_B = np.ones((R_B, R_B, R_B), dtype=np.int32)
            Af = A_B_obs.astype(np.float32)
            for r in range(R_B):
                for s in range(R_B):
                    th = (Af[r] @ Af[s]) > 0.5
                    den = int(th.sum())
                    if den > 0:
                        for t in range(R_B):
                            C_B[r, s, t] = int((th & A_B_obs[t]).sum()) / float(den)

        pi, qap_obj, rel_margin = self._fit_rel_perm(C_B, supp_B, deg_B, sym_B, seed=seed)

        m_obs = len(obs_nodes)
        sub_B = A_B_obs[:, obs_nodes][:, :, obs_nodes].astype(np.float64)
        A_matched = self.A_prior[pi].astype(np.float64)

        S0 = np.zeros((m_obs, self.N_A), dtype=np.float64)
        obs_avail_sub = avail_B[:, obs_nodes]
        for r in range(R_B):
            vr = obs_avail_sub[r]
            if not vr.any():
                continue
            deg_b = A_B_obs[r, obs_nodes].sum(axis=1).astype(np.float64)
            deg_a = A_matched[r].sum(axis=1)
            S0[vr] += np.exp(-2.0 * np.abs(deg_b[:, None] - deg_a[None, :]))[vr]
            c2_b = np.diag(sub_B[r] @ sub_B[r]) > 0.5
            c2_a = np.diag(A_matched[r] @ A_matched[r]) > 0.5
            S0[vr] += 0.5 * (c2_b[vr, None] == c2_a[None, :]).astype(np.float64)
        S = np.exp(S0 - S0.max(axis=1, keepdims=True))
        S /= S.sum(axis=1, keepdims=True).clip(min=1e-12)

        node_to_sub = {u: idx for idx, u in enumerate(obs_nodes)}
        if anchors_B_to_A:
            for ub, ua in anchors_B_to_A.items():
                if ub in node_to_sub:
                    S[node_to_sub[ub], :] = 0.0
                    S[node_to_sub[ub], ua] = 1.0

        for it in range(28):
            G = np.zeros_like(S)
            for r in range(R_B):
                if sub_B[r].any():
                    G += sub_B[r] @ S @ A_matched[r].T + sub_B[r].T @ S @ A_matched[r]
            beta_sk = 3.0 + 1.2 * it
            row_max = G.max(axis=1, keepdims=True)
            scale = np.maximum(row_max, 1e-6)
            W = np.exp(np.clip(beta_sk * (G / scale - 1.0), -25.0, 0.0))
            if anchors_B_to_A:
                for ub, ua in anchors_B_to_A.items():
                    if ub in node_to_sub:
                        W[node_to_sub[ub], :] = 1e-12
                        W[node_to_sub[ub], ua] = 1.0
            for _ in range(5):
                W /= W.sum(axis=1, keepdims=True).clip(min=1e-12)
                col_sum = W.sum(axis=0, keepdims=True)
                W /= np.maximum(col_sum, 1.0)
            S = 0.20 * S + 0.80 * W

        pred_A = self._decode_injective(S)
        matched_edges = 0
        total_checked = 0
        for r in range(R_B):
            ra = pi[r]
            xs, ys = np.nonzero(sub_B[r] > 0.5)
            for xi, yi in zip(xs.tolist(), ys.tolist()):
                total_checked += 1
                if self.A_prior[ra, pred_A[xi], pred_A[yi]]:
                    matched_edges += 1
        s_match = matched_edges / float(max(1, total_checked))

        self.rel_map_B_to_A = pi
        self.S_align = S
        self.s_match = s_match
        self.match_margin = rel_margin
        self.certified = (s_match >= self.tau_align) and (qap_obj <= self.max_qap_obj)

        return {
            "certified": self.certified,
            "s_match": float(s_match),
            "qap_obj": float(qap_obj),
            "rel_margin": float(rel_margin),
            "n_obs_nodes": m_obs,
            "n_obs_edges": total_checked,
            "rel_map": list(pi),
            "pred_A": {obs_nodes[i]: int(pred_A[i]) for i in range(m_obs)},
        }

    @staticmethod
    def _decode_injective(S: np.ndarray) -> list[int]:
        m_obs, n_a = S.shape
        used = np.zeros(n_a, dtype=bool)
        out = [-1] * m_obs
        order = np.argsort(-S.max(axis=1))
        for i in order.tolist():
            row = S[i].copy()
            row[used] = -1.0
            j = int(np.argmax(row))
            out[i] = j
            used[j] = True
        return out

    def orbit_entropy(self, u_b: int) -> float:
        if self.S_align is None or u_b not in self.obs_nodes:
            return 0.0
        idx = self.obs_nodes.index(u_b)
        p = self.S_align[idx]
        p = p / max(1e-12, float(p.sum()))
        nz = p[p > 1e-9]
        return float(-(nz * np.log2(nz)).sum())

    def analogy_edge_prior(
        self,
        u_b: int,
        r_b: int,
        pred_A_map: dict[int, int],
        inv_A_to_B: dict[int, int],
    ) -> tuple[list[int], float]:
        if not self.certified or self.rel_map_B_to_A is None or u_b not in pred_A_map:
            return [], 1e9
        ua = pred_A_map[u_b]
        ra = self.rel_map_B_to_A[r_b]
        va_list = np.flatnonzero(self.A_prior[ra, ua]).tolist()
        vb_list = [inv_A_to_B[va] for va in va_list if va in inv_A_to_B]
        soft_cost = 1.0 + self.beta_analogy * max(0.05, 1.0 - self.s_match)
        return vb_list, soft_cost


# ---------------------------------------------------------------------------
# 7. HabitManager: Portable HabitSpec, Soft Tabu + Aspiration, Pivot Split (A4)
# ---------------------------------------------------------------------------

@dataclass
class HabitSpec:
    """Core-agnostic declarative habit record (forward-compatible with §2.7 Portable Personal State)."""
    habit_id: str
    precondition_pred: tuple[int, int] | None
    corridor_edges: frozenset[tuple[int, int, int]]
    op_seq: tuple[int, ...]
    mean_cost: float
    reliability: float = 1.0
    protected: bool = True
    confirmed_after_suspension: int = 0
    consecutive_clean_runs: int = 0


def plan_soft_tabu_with_aspiration(
    adj: dict[int, list[tuple[int, int, float]]],
    start: int,
    goal: int,
    *,
    tabu_edges: frozenset[tuple[int, int, int]] = frozenset(),
    lambda_tabu: float = 4.0,
    require_off_corridor: bool = False,
    hard_block_edges: frozenset[tuple[int, int, int]] = frozenset(),
    nogoods: set[tuple[int, int, int]] | None = None,
) -> tuple[list[tuple[int, int, int]] | None, float, int]:
    """Dijkstra / A*-style deterministic planner with soft tabu penalty + Glover aspiration."""
    ng = nogoods or set()
    init_state = (start, False if require_off_corridor else True)
    pq: list[tuple[float, int, int, bool]] = [(0.0, 0, start, init_state[1])]
    dist: dict[tuple[int, bool], float] = {init_state: 0.0}
    parent: dict[tuple[int, bool], tuple[tuple[int, bool], int, int, int]] = {}
    expansions = 0
    tie = 0

    while pq:
        g, _, u, off_used = heapq.heappop(pq)
        st = (u, off_used)
        if g > dist.get(st, 1e18) + 1e-12:
            continue
        expansions += 1
        if u == goal and off_used:
            path: list[tuple[int, int, int]] = []
            cur = st
            while cur in parent:
                prev_st, ps, pa, pt = parent[cur]
                path.append((ps, pa, pt))
                cur = prev_st
            path.reverse()
            return path, g, expansions
        for a, v, base_c in adj.get(u, ()):
            edge = (u, a, v)
            if edge in ng or edge in hard_block_edges:
                continue
            is_tabu = edge in tabu_edges
            step_c = base_c + (lambda_tabu if is_tabu else 0.0)
            nxt_off = off_used or (not is_tabu)
            nxt = (v, nxt_off)
            ng_cost = g + step_c
            if ng_cost + 1e-12 < dist.get(nxt, 1e18):
                dist[nxt] = ng_cost
                parent[nxt] = (st, u, a, v)
                tie += 1
                heapq.heappush(pq, (ng_cost, tie, v, nxt_off))
    return None, float("inf"), expansions


def infer_minimal_pivot_predicate(
    c0_attrs: list[tuple[int, ...]],
    c1_attrs: list[tuple[int, ...]],
) -> tuple[int, int] | None:
    """Infer minimal 1-literal observable predicate (attr_idx, attr_val) separating C1 from C0."""
    if not c0_attrs or not c1_attrs:
        return None
    n_attr = len(c0_attrs[0])
    best_pred = None
    best_score = -1.0
    for j in range(n_attr):
        c1_vals = {a[j] for a in c1_attrs}
        for v in sorted(c1_vals):
            tp = sum(1 for a in c1_attrs if a[j] == v)
            fp = sum(1 for a in c0_attrs if a[j] == v)
            fn = len(c1_attrs) - tp
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 0.0 if (prec + rec) == 0.0 else 2.0 * prec * rec / (prec + rec)
            if f1 > best_score:
                best_score = f1
                best_pred = (j, v)
    return best_pred


# ---------------------------------------------------------------------------
# 8. AnchorOutwardDocker: Vectorized K-Branch Multi-Start + Neg Contrast (A3)
# ---------------------------------------------------------------------------

def rms_normalize(x: torch.Tensor) -> torch.Tensor:
    """Track 3 exact RMS = 1 normalization: ||x||_2 = sqrt(d)."""
    return x / x.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()


class AnchorOutwardDocker:
    """Incremental anchor-outward entity docking on a strictly frozen Track 3 bilinear core.

    Vectorized per-relation scoring (~6x faster on CPU), plus explicit controls:
      - anchor_outward_kbranch_neg  (outward wave + global/local refinement)
      - anchor_outward_local_only   (outward wave + strictly bounded m<=16 local-slate refinement only)
      - all_at_once_proto_distill   (random-init ec_table + same global batch pass, NO outward wave)
    """

    def __init__(self, reader: nn.Module, ea_codes: torch.Tensor, code_dim: int = 64) -> None:
        self.reader = reader
        self.ea_codes = ea_codes.detach()
        self.d = code_dim
        with torch.no_grad():
            Mf = torch.einsum("rkh,hij->rkij", reader.cf, reader.B)
            Mb = torch.einsum("rkh,hji->rkij", reader.cb, reader.B)
            self.M = (Mf + Mb).detach()       # (R, K, d, d)
            self.bias = reader.bias.detach()  # (R, K)
            self.K = int(self.M.shape[1])

    def _score_pair_vec(self, ca: torch.Tensor, cb: torch.Tensor, ri: int) -> torch.Tensor:
        qa = torch.einsum("...d,kdc->...kc", ca, self.M[ri])
        lk = (qa * cb.unsqueeze(-2)).sum(dim=-1) + self.bias[ri]
        return torch.logsumexp(lk, dim=-1)

    def _propose_k_branch_inits(
        self,
        anchor_edges: list[tuple[int, torch.Tensor, bool]],
        seed: int,
    ) -> list[torch.Tensor]:
        inits: list[torch.Tensor] = []
        if anchor_edges:
            ri, nb_code, is_fwd = anchor_edges[0]
            with torch.no_grad():
                for k in range(self.K):
                    Mk = self.M[ri, k]
                    proj = (nb_code @ Mk) if is_fwd else (Mk @ nb_code)
                    inits.append(rms_normalize(proj))
        g = torch.Generator().manual_seed(seed)
        inits.append(rms_normalize(torch.randn(self.d, generator=g)))
        return inits

    def dock_single_entity(
        self,
        pos_edges: list[tuple[int, torch.Tensor, bool]],
        neg_edges: list[tuple[int, torch.Tensor, bool]],
        *,
        init_mode: str = "k_branch_multistart",
        use_neg_contrast: bool = True,
        steps: int = 35,
        lr: float = 0.08,
        seed: int = 0,
    ) -> torch.Tensor:
        """Vectorized single-entity code optimization (groups edges by (ri, is_fwd) for ~6x CPU speedup)."""
        if not pos_edges:
            g = torch.Generator().manual_seed(seed)
            return rms_normalize(torch.randn(self.d, generator=g))

        # Pre-group edges by (ri, is_fwd) into stacked tensors once
        def group_edges(edges: list[tuple[int, torch.Tensor, bool]]) -> list[tuple[int, bool, torch.Tensor]]:
            buckets: dict[tuple[int, bool], list[torch.Tensor]] = {}
            for ri, nb, is_fwd in edges:
                buckets.setdefault((ri, is_fwd), []).append(nb)
            return [(ri, is_fwd, torch.stack(lst, dim=0)) for (ri, is_fwd), lst in buckets.items()]

        pos_grp = group_edges(pos_edges)
        neg_grp = group_edges(neg_edges) if (use_neg_contrast and neg_edges) else []

        def loss_for_code(ev_raw: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
            ev = rms_normalize(ev_raw)
            pl_sum = torch.zeros(())
            p_cnt = 0
            for ri, is_fwd, nbs in pos_grp:
                ev_b = ev.unsqueeze(0).expand_as(nbs)
                lg = self._score_pair_vec(nbs, ev_b, ri) if is_fwd else self._score_pair_vec(ev_b, nbs, ri)
                pl_sum = pl_sum + F.softplus(-lg / tau).sum()
                p_cnt += int(nbs.shape[0])
            pos_l = pl_sum / max(1, p_cnt)
            if neg_grp:
                nl_sum = torch.zeros(())
                n_cnt = 0
                for ri, is_fwd, nbs in neg_grp:
                    ev_b = ev.unsqueeze(0).expand_as(nbs)
                    lg = self._score_pair_vec(nbs, ev_b, ri) if is_fwd else self._score_pair_vec(ev_b, nbs, ri)
                    nl_sum = nl_sum + F.softplus(lg / tau).sum()
                    n_cnt += int(nbs.shape[0])
                return 0.5 * (pos_l + nl_sum / max(1, n_cnt))
            return pos_l

        if init_mode == "k_branch_multistart":
            cands = self._propose_k_branch_inits(pos_edges, seed=seed)
            with torch.no_grad():
                best_c = min(cands, key=lambda c: float(loss_for_code(c, tau=2.0)))
            ev_param = best_c.clone().detach().requires_grad_(True)
        elif init_mode == "avg_branch_init":
            cands = self._propose_k_branch_inits(pos_edges, seed=seed)[: self.K]
            ev_param = rms_normalize(torch.stack(cands, dim=0).mean(dim=0)).clone().detach().requires_grad_(True)
        elif init_mode == "random_init":
            g = torch.Generator().manual_seed(seed)
            ev_param = rms_normalize(torch.randn(self.d, generator=g)).requires_grad_(True)
        else:
            raise ValueError(init_mode)

        opt = torch.optim.Adam([ev_param], lr=lr)
        for t in range(steps):
            tau = 2.5 - 1.5 * (t / max(1, steps - 1))
            opt.zero_grad(set_to_none=True)
            loss_for_code(ev_param, tau=tau).backward()
            opt.step()
        return rms_normalize(ev_param.detach())

    def _anchor_loss_eval(self, ec: torch.Tensor, world: Any) -> float:
        """Exact zero-label C<->A + C<->C anchor loss for keep-best checkpointing."""
        anchor_ris = [ri for ri, rname in enumerate(world.rels) if world.rel_type[rname] == "anchor"]
        same_ris = [world.rels.index(f"same_{fi}") for fi in range(world.F)]
        with torch.no_grad():
            tl = 0.0
            nt = 0
            for fi in range(world.F):
                ri = same_ris[fi]
                pp, np_ = world.ca_pos_pairs[fi], world.ca_neg_pairs[fi]
                lg_p1 = self._score_pair_vec(ec[pp[:, 0]], self.ea_codes[pp[:, 1]], ri)
                lg_p2 = self._score_pair_vec(self.ea_codes[pp[:, 1]], ec[pp[:, 0]], ri)
                lg_n1 = self._score_pair_vec(ec[np_[:, 0]], self.ea_codes[np_[:, 1]], ri)
                lg_n2 = self._score_pair_vec(self.ea_codes[np_[:, 1]], ec[np_[:, 0]], ri)
                tl += 0.25 * float(
                    F.softplus(-lg_p1).mean() + F.softplus(-lg_p2).mean()
                    + F.softplus(lg_n1).mean() + F.softplus(lg_n2).mean()
                )
                nt += 1
            for ri in anchor_ris:
                rname = world.rels[ri]
                pp, np_ = world.c_anchor_pos[rname], world.c_anchor_neg[rname]
                lg_p = self._score_pair_vec(ec[pp[:, 0]], ec[pp[:, 1]], ri)
                lg_n = self._score_pair_vec(ec[np_[:, 0]], ec[np_[:, 1]], ri)
                tl += 0.5 * float(F.softplus(-lg_p).mean() + F.softplus(lg_n).mean())
                nt += 1
            return tl / max(1, nt)

    def _global_refine(
        self,
        ec_init: torch.Tensor,
        world: Any,
        n_ref_steps: int,
        seed: int,
        *,
        lr: float = 0.05,
        eta_min: float = 0.003,
        tau0: float = 3.0,
        keep_best: bool = False,
    ) -> torch.Tensor:
        anchor_ris = [ri for ri, rname in enumerate(world.rels) if world.rel_type[rname] == "anchor"]
        same_ris = [world.rels.index(f"same_{fi}") for fi in range(world.F)]
        rng = np.random.default_rng(seed + 41)
        ec_table = ec_init.clone().detach().requires_grad_(True)
        opt_ref = torch.optim.Adam([ec_table], lr=lr)
        sched_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=n_ref_steps, eta_min=eta_min)
        best_ec = rms_normalize(ec_init.detach()).clone()
        best_loss = self._anchor_loss_eval(best_ec, world) if keep_best else float("inf")
        for step in range(n_ref_steps):
            tau = tau0 - (tau0 - 1.0) * min(1.0, step / max(1.0, 0.6 * n_ref_steps))
            opt_ref.zero_grad(set_to_none=True)
            ec = rms_normalize(ec_table)
            tl = torch.zeros(())
            nt = 0
            for fi in range(world.F):
                ri = same_ris[fi]
                pp = world.ca_pos_pairs[fi]
                np_ = world.ca_neg_pairs[fi]
                np_sub = np_[rng.integers(0, len(np_), size=512)] if len(np_) > 512 else np_
                lg_p1 = self._score_pair_vec(ec[pp[:, 0]], self.ea_codes[pp[:, 1]], ri) / tau
                lg_p2 = self._score_pair_vec(self.ea_codes[pp[:, 1]], ec[pp[:, 0]], ri) / tau
                lg_n1 = self._score_pair_vec(ec[np_sub[:, 0]], self.ea_codes[np_sub[:, 1]], ri) / tau
                lg_n2 = self._score_pair_vec(self.ea_codes[np_sub[:, 1]], ec[np_sub[:, 0]], ri) / tau
                tl = tl + 0.25 * (
                    F.softplus(-lg_p1).mean() + F.softplus(-lg_p2).mean()
                    + F.softplus(lg_n1).mean() + F.softplus(lg_n2).mean()
                )
                nt += 1
            for ri in anchor_ris:
                rname = world.rels[ri]
                pp = world.c_anchor_pos[rname]
                np_ = world.c_anchor_neg[rname]
                np_sub = np_[rng.integers(0, len(np_), size=512)] if len(np_) > 512 else np_
                lg_p = self._score_pair_vec(ec[pp[:, 0]], ec[pp[:, 1]], ri) / tau
                lg_n = self._score_pair_vec(ec[np_sub[:, 0]], ec[np_sub[:, 1]], ri) / tau
                tl = tl + 0.5 * (F.softplus(-lg_p).mean() + F.softplus(lg_n).mean())
                nt += 1
            (tl / max(1, nt)).backward()
            opt_ref.step()
            sched_ref.step()
            if keep_best and ((step + 1) % 50 == 0 or step == n_ref_steps - 1):
                cur_ec = rms_normalize(ec_table.detach())
                cur_l = self._anchor_loss_eval(cur_ec, world)
                if cur_l < best_loss:
                    best_loss = cur_l
                    best_ec = cur_ec.clone()
        return best_ec if keep_best else rms_normalize(ec_table.detach())

    def dock_all_at_once_proto(self, world: Any, n_ref_steps: int = 500, seed: int = 0) -> torch.Tensor:
        """Control: random-init ec_table trained with exact same global batch pass (NO anchor-outward wave)."""
        g = torch.Generator().manual_seed(seed * 911 + 5)
        ec_rand = rms_normalize(torch.randn(world.N, self.d, generator=g))
        return self._global_refine(ec_rand, world, n_ref_steps=n_ref_steps, seed=seed)

    def dock_world_anchor_outward(
        self,
        world: Any,
        *,
        init_mode: str = "k_branch_multistart",
        use_neg_contrast: bool = True,
        steps_per_entity: int = 35,
        refine_mode: str = "global",  # 'global' | 'local_slate' | 'local_then_gentle_global' | 'none'
        refine_rounds: int = 2,
        local_slate_steps: int = 15,
        seed: int = 0,
    ) -> torch.Tensor:
        """Dock all N Sense-C entities incrementally outward from non-withheld C<->A seed anchors."""
        N = world.N
        docked: dict[int, torch.Tensor] = {}
        anchor_ris = [ri for ri, rname in enumerate(world.rels) if world.rel_type[rname] == "anchor"]
        same_ris = [world.rels.index(f"same_{fi}") for fi in range(world.F)]

        ca_pos_map: dict[int, list[tuple[int, int]]] = {i: [] for i in range(N)}
        ca_neg_map: dict[int, list[tuple[int, int]]] = {i: [] for i in range(N)}
        non_withheld_c: set[int] = set()
        for fi in range(world.F):
            ri = same_ris[fi]
            for ic, ia in world.ca_pos_pairs[fi].tolist():
                ca_pos_map[ic].append((ri, ia))
                non_withheld_c.add(ic)
            for ic, ia in world.ca_neg_pairs[fi].tolist():
                if len(ca_neg_map[ic]) < 24:
                    ca_neg_map[ic].append((ri, ia))

        cc_fwd: dict[int, list[tuple[int, int]]] = {i: [] for i in range(N)}
        cc_bwd: dict[int, list[tuple[int, int]]] = {i: [] for i in range(N)}
        for ri in anchor_ris:
            rname = world.rels[ri]
            for u, v in world.c_anchor_pos[rname].tolist():
                cc_fwd[u].append((ri, v))
                cc_bwd[v].append((ri, u))

        rng = np.random.default_rng(seed + 11)
        seed_order = sorted(non_withheld_c)
        for ic in seed_order:
            pos_e: list[tuple[int, torch.Tensor, bool]] = []
            neg_e: list[tuple[int, torch.Tensor, bool]] = []
            for ri, ia in ca_pos_map[ic]:
                pos_e.append((ri, self.ea_codes[ia], False))
                pos_e.append((ri, self.ea_codes[ia], True))
            for ri, ia in ca_neg_map[ic]:
                neg_e.append((ri, self.ea_codes[ia], False))
            docked[ic] = self.dock_single_entity(
                pos_e, neg_e, init_mode=init_mode, use_neg_contrast=use_neg_contrast,
                steps=steps_per_entity, seed=seed * 997 + ic,
            )

        while len(docked) < N:
            best_v = -1
            best_deg = -1
            for v in range(N):
                if v in docked:
                    continue
                deg = sum(1 for _, u in cc_bwd[v] if u in docked) + sum(1 for _, w in cc_fwd[v] if w in docked)
                if deg > best_deg:
                    best_deg = deg
                    best_v = v
            if best_v < 0:
                break
            v = best_v
            pos_e = []
            for ri, u in cc_bwd[v]:
                if u in docked:
                    pos_e.append((ri, docked[u], True))
            for ri, w in cc_fwd[v]:
                if w in docked:
                    pos_e.append((ri, docked[w], False))
            neg_e = []
            docked_list = list(docked.keys())
            if docked_list:
                for ri in anchor_ris:
                    adj_r = world.rel_adj[world.rels[ri]]
                    cands = [u for u in docked_list if not adj_r[u, v]]
                    if cands:
                        for u in rng.choice(cands, size=min(8, len(cands)), replace=False).tolist():
                            neg_e.append((ri, docked[u], True))
                    cands_out = [w for w in docked_list if not adj_r[v, w]]
                    if cands_out:
                        for w in rng.choice(cands_out, size=min(8, len(cands_out)), replace=False).tolist():
                            neg_e.append((ri, docked[w], False))
            docked[v] = self.dock_single_entity(
                pos_e, neg_e, init_mode=init_mode, use_neg_contrast=use_neg_contrast,
                steps=steps_per_entity, seed=seed * 997 + v,
            )

            # Strictly bounded m <= 16 local-slate cycle refinement when a cycle closes (2+ docked neighbors)
            if refine_mode in ("local_slate", "local_then_gentle_global") and len(pos_e) >= 2:
                # Gather local neighborhood slate (up to m=16 docked entities around v)
                slate = [v]
                for _, u in cc_bwd[v]:
                    if u in docked and u not in slate and len(slate) < 16:
                        slate.append(u)
                for _, w in cc_fwd[v]:
                    if w in docked and w not in slate and len(slate) < 16:
                        slate.append(w)
                # Expand 1 more hop if room
                for node in list(slate):
                    for _, nb in cc_bwd[node] + cc_fwd[node]:
                        if nb in docked and nb not in slate and len(slate) < 16:
                            slate.append(nb)
                # Refine only withheld nodes inside this m<=16 local slate (20 tiny steps)
                mutable = [u for u in slate if u not in non_withheld_c]
                if mutable:
                    slate_idx = {u: i for i, u in enumerate(slate)}
                    slate_t = torch.stack([docked[u] for u in slate], dim=0).clone().detach().requires_grad_(True)
                    opt_s = torch.optim.Adam([slate_t], lr=0.04)
                    # Collect edges wholly inside slate
                    sl_pos: dict[int, list[tuple[int, int]]] = {}
                    sl_neg: dict[int, list[tuple[int, int]]] = {}
                    for ri in anchor_ris:
                        adj_r = world.rel_adj[world.rels[ri]]
                        p_l, n_l = [], []
                        for u in slate:
                            for w in slate:
                                if u == w:
                                    continue
                                if adj_r[u, w]:
                                    p_l.append((slate_idx[u], slate_idx[w]))
                                else:
                                    n_l.append((slate_idx[u], slate_idx[w]))
                        if p_l:
                            sl_pos[ri] = p_l
                            sl_neg[ri] = n_l[: max(16, 2 * len(p_l))]
                    fixed_mask = torch.tensor([u in non_withheld_c for u in slate], dtype=torch.bool)
                    fixed_vals = slate_t.detach().clone()
                    for _ in range(local_slate_steps):
                        opt_s.zero_grad(set_to_none=True)
                        ec_s = rms_normalize(slate_t)
                        tl = torch.zeros(())
                        nt = 0
                        for ri, p_l in sl_pos.items():
                            pi_t = torch.tensor(p_l, dtype=torch.long)
                            ni_t = torch.tensor(sl_neg[ri], dtype=torch.long)
                            lp = self._score_pair_vec(ec_s[pi_t[:, 0]], ec_s[pi_t[:, 1]], ri)
                            ln = self._score_pair_vec(ec_s[ni_t[:, 0]], ec_s[ni_t[:, 1]], ri)
                            tl = tl + 0.5 * (F.softplus(-lp).mean() + F.softplus(ln).mean())
                            nt += 1
                        if nt > 0:
                            (tl / nt).backward()
                            opt_s.step()
                            with torch.no_grad():
                                slate_t[fixed_mask] = fixed_vals[fixed_mask]
                    ec_fin = rms_normalize(slate_t.detach())
                    for u in mutable:
                        docked[u] = ec_fin[slate_idx[u]]

        ec_out = torch.stack([docked[i] for i in range(N)], dim=0)
        if refine_mode == "global" and refine_rounds > 0:
            return self._global_refine(ec_out, world, n_ref_steps=250 * refine_rounds, seed=seed)
        if refine_mode == "local_then_gentle_global" and refine_rounds > 0:
            return self._global_refine(
                ec_out, world, n_ref_steps=250 * refine_rounds, seed=seed,
                lr=0.015, eta_min=0.002, tau0=1.5, keep_best=True,
            )
        return rms_normalize(ec_out.detach())
