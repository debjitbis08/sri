"""Phase C core: EpistemicRelationalAgent building blocks (Ask-vs.-Probe EVOI,
Bounded-Run-Length Beta-Bernoulli BOCPD, Two-Layer Origin + Dong Statistical
Copying/Sybil Detection, Belnap B4 Provenance Ledger with Separable Selective
Revision & Multi-Valued Guard, Channel Privilege Hierarchy, Wonder Ledger,
and Canonical-Bytes-Exact Scientific Report I/O).

Strictly enforces Phase C engineering invariants M1-M7 (zero canonical-role
leakage, exact full-cost accounting, byte-exact hashing).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from experiments import phase_b_core as PB


# ---------------------------------------------------------------------------
# 0. Canonical-bytes-exact scientific report I/O (Rule M6)
# ---------------------------------------------------------------------------


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize payload once to deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True).encode("utf-8")


def save_scientific_report(path: Path, payload: dict[str, Any]) -> str:
    """Write payload as deterministic gzipped JSON and return exact SHA-256 of
    the uncompressed JSON bytes written inside the archive (verified on readback).
    """
    raw = canonical_json_bytes(payload)
    digest = hashlib.sha256(raw).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    path.write_bytes(compressed)
    # Immediate readback verification (prevents phase_b_pilot compact-vs-indented mismatch!)
    verified_raw = gzip.decompress(path.read_bytes())
    verified_digest = hashlib.sha256(verified_raw).hexdigest()
    if verified_digest != digest:
        raise RuntimeError(f"Scientific report hash mismatch: {verified_digest} != {digest}")
    return digest


def verify_scientific_report(path: Path, expected_sha256: str) -> bool:
    raw = gzip.decompress(path.read_bytes())
    return hashlib.sha256(raw).hexdigest() == expected_sha256


# ---------------------------------------------------------------------------
# 1. Channel Privilege Hierarchy & Structured Relational Queries (Rules M2, §2.9)
# ---------------------------------------------------------------------------

TIER_PROVISIONAL_EXT = 0
TIER_EXTERNAL = 1
TIER_USER_FIAT = 2
TIER_DIRECT_PROBE = 3


class PrivilegeViolationError(RuntimeError):
    """Raised when an untrusted channel attempts to forge a higher privilege tier."""


@dataclass(frozen=True)
class StructuredQuery:
    """Structured relational query language (direction §7 Q4)."""

    kind: Literal[
        "QueryRelation",
        "QueryArbitrate",
        "QueryDisambiguate",
        "QueryPreference",
        "QuerySafety",
    ]
    target: tuple[Any, ...]
    candidates: tuple[Any, ...] = ()
    cost: float = 3.0


@dataclass(frozen=True)
class TestimonyClaim:
    """An incoming claim carrying opaque source_id, optional origin_id, and warrant tier."""

    rel_id: int
    subj_id: int
    val_id: int
    source_id: int
    domain_id: int = 0
    origin_id: int | None = None
    claimed_tier: int = TIER_EXTERNAL
    channel: Literal["ext_read", "user_oracle", "direct_probe"] = "ext_read"


# ---------------------------------------------------------------------------
# 2. Bounded-Run-Length Beta-Bernoulli BOCPD (Adams & MacKay 2007; Rule M4)
# ---------------------------------------------------------------------------


@dataclass
class _RunBin:
    w: float
    alpha: float
    beta: float


class BoundedBOCPDTracker:
    """O(1)-memory per-(source, domain) bounded-run-length Beta-Bernoulli BOCPD.

    Maintains `r_max` exact recent run-length bins + 1 moment-matched stationary
    tail bin (total `r_max + 1 = 9` bins x 24 B = 216 B per `(source, domain)`).

    Automatically scales failure Bayes factor by `(1 - p_tail)^(-1)`:
      - On a previously 100%-reliable source (`1 - p_tail ~ 0.02`), 1 failure
        drops `p_hat` from ~0.98 to ~0.68 < 0.867 -> immediate 1-strike suspension
        on high-stakes tasks (`C_fail = 12, c_live = 3`).
      - On a stationary 80%-noisy source (`1 - p_tail ~ 0.20`), 1 failure keeps
        `p_hat ~ 0.74 >> 0.40` -> retains noisy-but-cheap tool cleanly without
        asymmetric-cliff lock-outs!
    """

    def __init__(
        self,
        r_max: int = 8,
        hazard: float = 0.03,
        prior_alpha: float = 1.5,
        prior_beta: float = 0.5,
        cp_prior_alpha: float = 1.0,
        cp_prior_beta: float = 1.0,
        tail_n_cap: float = 60.0,
        ucb_c: float = 0.55,
        drift_hazard: float = 0.05,
        global_only: bool = False,
    ) -> None:
        self.r_max = r_max
        self.hazard = hazard
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.cp_prior_alpha = cp_prior_alpha
        self.cp_prior_beta = cp_prior_beta
        self.tail_n_cap = tail_n_cap
        self.ucb_c = ucb_c
        self.drift_hazard = drift_hazard
        self.global_only = global_only
        # key = (source_id, domain_id) -> list[_RunBin] of length r_max + 1
        self.bins: dict[tuple[int, int], list[_RunBin]] = {}
        self.total_obs: dict[tuple[int, int], int] = {}
        self.steps_since_check: dict[tuple[int, int], int] = {}
        self.domain_step: dict[int, int] = {}
        self.total_step: int = 0
        self.total_spot_checks: int = 0
        self.disputed_resolved: int = 0
        self.shift_alerts: int = 0

    def _key(self, source_id: int, domain_id: int) -> tuple[int, int]:
        return (int(source_id), 0 if self.global_only else int(domain_id))

    def _ensure(self, source_id: int, domain_id: int) -> list[_RunBin]:
        k = self._key(source_id, domain_id)
        if k not in self.bins:
            # Start with all mass in bin 0 with mild optimistic cold-start prior
            b = [_RunBin(0.0, self.cp_prior_alpha, self.cp_prior_beta) for _ in range(self.r_max + 1)]
            b[0] = _RunBin(1.0, self.prior_alpha, self.prior_beta)
            self.bins[k] = b
            self.total_obs[k] = 0
            self.steps_since_check[k] = 0
        return self.bins[k]

    def p_hat(self, source_id: int, domain_id: int, optimistic: bool = False) -> float:
        b = self._ensure(source_id, domain_id)
        mean = sum(rb.w * (rb.alpha / (rb.alpha + rb.beta)) for rb in b if rb.w > 0.0)
        if optimistic and self.ucb_c > 0.0:
            # Exact Law of Total Variance over BOCPD run-length mixture + per-domain log(t_dom)
            # (Bayes-UCB / variance-aware bonus: shrinks automatically when shifted run settles at low p!)
            d_key = 0 if self.global_only else int(domain_id)
            t_dom = self.domain_step.get(d_key, 1)
            var_p = 0.0
            for rb in b:
                if rb.w <= 0.0:
                    continue
                tot = rb.alpha + rb.beta
                mu_r = rb.alpha / tot
                var_p += rb.w * (mu_r * (1.0 - mu_r) / (tot + 1.0) + (mu_r - mean) ** 2)
            bonus = self.ucb_c * math.sqrt(max(1e-6, var_p) * math.log(t_dom + 2.0))
            return float(min(0.999, mean + bonus))
        return float(max(0.001, min(0.999, mean)))

    def shift_probability(self, source_id: int, domain_id: int) -> float:
        """Posterior probability that a changepoint occurred within the last `r_max` obs."""
        b = self._ensure(source_id, domain_id)
        if self.total_obs.get(self._key(source_id, domain_id), 0) < self.r_max:
            return 0.0
        return float(1.0 - b[self.r_max].w)

    def observe(self, source_id: int, domain_id: int, success: bool) -> float:
        """Exact Adams & MacKay (2007) truncated run-length update. Returns new p_hat."""
        b = self._ensure(source_id, domain_id)
        k = self._key(source_id, domain_id)
        self.total_step += 1
        d_key = 0 if self.global_only else int(domain_id)
        self.domain_step[d_key] = self.domain_step.get(d_key, 0) + 1
        self.total_obs[k] += 1
        y = 1.0 if success else 0.0
        h = self.hazard

        new_b = [_RunBin(0.0, self.cp_prior_alpha, self.cp_prior_beta) for _ in range(self.r_max + 1)]

        # 1. Changepoint into r = 0 (prior predictive likelihood from fresh Beta(cp_a, cp_b))
        p_cp = self.cp_prior_alpha / (self.cp_prior_alpha + self.cp_prior_beta)
        l_cp = p_cp if success else (1.0 - p_cp)
        w_cp = h * l_cp
        new_b[0] = _RunBin(w_cp, self.cp_prior_alpha + y, self.cp_prior_beta + (1.0 - y))

        # 2. Growth for r = 0 .. r_max - 2 -> r + 1
        for r in range(self.r_max - 1):
            rb = b[r]
            if rb.w <= 1e-15:
                continue
            pr = rb.alpha / (rb.alpha + rb.beta)
            lr = pr if success else (1.0 - pr)
            new_b[r + 1] = _RunBin(rb.w * (1.0 - h) * lr, rb.alpha + y, rb.beta + (1.0 - y))

        # 3. Merge growth of r = r_max - 1 and stationary tail (r = r_max) into new tail
        tail_w = 0.0
        tail_a_sum = 0.0
        tail_b_sum = 0.0
        for r in (self.r_max - 1, self.r_max):
            rb = b[r]
            if rb.w <= 1e-15:
                continue
            pr = rb.alpha / (rb.alpha + rb.beta)
            lr = pr if success else (1.0 - pr)
            mw = rb.w * (1.0 - h) * lr
            if mw <= 1e-15:
                continue
            na = rb.alpha + y
            nb = rb.beta + (1.0 - y)
            # Soft cap tail effective sample size so long runs remain responsive
            tot = na + nb
            if tot > self.tail_n_cap:
                scale = self.tail_n_cap / tot
                na *= scale
                nb *= scale
            tail_w += mw
            tail_a_sum += mw * na
            tail_b_sum += mw * nb

        if tail_w > 1e-15:
            new_b[self.r_max] = _RunBin(tail_w, tail_a_sum / tail_w, tail_b_sum / tail_w)
        else:
            new_b[self.r_max] = _RunBin(0.0, self.cp_prior_alpha, self.cp_prior_beta)

        z = sum(rb.w for rb in new_b)
        if z <= 1e-15:
            new_b[0] = _RunBin(1.0, self.cp_prior_alpha + y, self.cp_prior_beta + (1.0 - y))
            z = 1.0
        for rb in new_b:
            rb.w /= z

        prev_shift = self.shift_probability(source_id, domain_id)
        self.bins[k] = new_b
        new_shift = self.shift_probability(source_id, domain_id)
        if prev_shift < 0.50 <= new_shift:
            self.shift_alerts += 1
        return self.p_hat(source_id, domain_id)

    def bellman_expected_cost(
        self,
        source_id: int,
        domain_id: int,
        call_cost: float,
        v_fallback: float,
        c_detect: float = 1.0,
        optimistic: bool = True,
    ) -> float:
        p = self.p_hat(source_id, domain_id, optimistic=optimistic)
        return call_cost + (1.0 - p) * (c_detect + v_fallback)

    def select_tool(
        self,
        candidates: list[tuple[int, float]],
        domain_id: int,
        c_detect: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, list[tuple[int, float]]]:
        """Exact 1-shot Bellman fallback routing using smooth BOCPD posterior.
        Never assumes higher call_cost means higher accuracy.
        """
        assert len(candidates) >= 1
        # Use conservative (non-optimistic) p_hat when stakes are high (c_detect >= 5.0)
        # so 1-strike suspension is never undone by UCB optimism!
        use_opt = c_detect < 5.0
        if len(candidates) == 1:
            return candidates[0][0], []

        scored: list[tuple[float, float, int, float]] = []
        for idx, (op_id, cost) in enumerate(candidates):
            others = [(o, c) for j, (o, c) in enumerate(candidates) if j != idx]
            v_fb = min(
                c + (1.0 - self.p_hat(o, domain_id, optimistic=False)) * (c_detect + c)
                for o, c in others
            )
            ec = self.bellman_expected_cost(
                op_id, domain_id, cost, v_fallback=v_fb, c_detect=c_detect, optimistic=use_opt
            )
            tb = float(rng.random()) if rng is not None else 0.0
            scored.append((ec, tb, op_id, cost))

        scored.sort(key=lambda t: (round(t[0], 6), t[1]))
        primary_op = scored[0][2]
        fallbacks = [(op_id, cost) for _, _, op_id, cost in scored[1:]]
        return primary_op, fallbacks

    def should_spot_check(
        self,
        source_id: int,
        domain_id: int,
        c_fail: float,
        c_check: float,
        max_clean_rate: float = 0.09,
    ) -> bool:
        """Stakes-weighted spot-check trigger. Returns False on cheap reversible steps
        (c_fail <= c_check); checks high-stakes steps when drift hazard * delta_n * c_fail > c_check.
        """
        k = self._key(source_id, domain_id)
        self._ensure(source_id, domain_id)
        self.steps_since_check[k] += 1
        if c_fail <= c_check:
            return False
        min_interval = max(1, int(math.ceil(1.0 / max(1e-6, max_clean_rate))))
        if self.steps_since_check[k] < min_interval:
            return False
        # Effective hazard rises with BOCPD shift probability
        eff_hazard = max(self.drift_hazard, 0.25 * self.shift_probability(source_id, domain_id))
        if eff_hazard * self.steps_since_check[k] * c_fail > c_check:
            self.steps_since_check[k] = 0
            self.total_spot_checks += 1
            return True
        return False

    def persistent_bytes(self) -> int:
        # Exact: (r_max + 1) bins x 3 float64 (24 B) + 16 B counters per (source, domain)
        per_key = (self.r_max + 1) * 24 + 16
        return len(self.bins) * per_key


# ---------------------------------------------------------------------------
# 3. Two-Layer Echo / Sybil Defense (Explicit Origin + Dong et al. 2009 LLR)
# ---------------------------------------------------------------------------


class SourceDependenceTracker:
    """Two-layer echo/Sybil detector over opaque source IDs:
      - Layer 1: Explicit immutable `origin_id` deduplication when shared.
      - Layer 2: Dong, Berti-Equille & Srivastava (2009) pairwise conditional
        shared-error log-likelihood ratio over value domain size `V`, detecting
        forged/stripped-origin Sybil clusters purely from shared wrong outputs.
    """

    def __init__(
        self,
        domain_size: int = 64,
        copy_rate: float = 0.85,
        prior_log_odds: float = -2.8,
        enable_statistical_llr: bool = True,
        enable_origin_dedup: bool = True,
    ) -> None:
        self.domain_size = max(2, int(domain_size))
        self.copy_rate = float(copy_rate)
        self.prior_log_odds = float(prior_log_odds)
        self.enable_statistical_llr = enable_statistical_llr
        self.enable_origin_dedup = enable_origin_dedup
        # Unordered pair (min(i,j), max(i,j)) -> [llr, n_co, n_shared_wrong]
        self.pair_llr: dict[tuple[int, int], float] = {}
        self.pair_co_obs: dict[tuple[int, int], int] = {}
        self.pair_shared_wrong: dict[tuple[int, int], int] = {}

    @staticmethod
    def _pkey(s1: int, s2: int) -> tuple[int, int]:
        return (s1, s2) if s1 < s2 else (s2, s1)

    def copy_prob(self, s1: int, s2: int) -> float:
        if s1 == s2:
            return 1.0
        if not self.enable_statistical_llr:
            return 0.0
        ell = self.prior_log_odds + self.pair_llr.get(self._pkey(s1, s2), 0.0)
        ell = max(-20.0, min(20.0, ell))
        return 1.0 / (1.0 + math.exp(-ell))

    def observe_round_outcome(
        self,
        source_vals: dict[int, int],
        ref_val: int,
        source_p_hat: dict[int, float] | None = None,
    ) -> None:
        """Update pairwise Dong et al. (2009) copying LLR from a verified/arbitrated round."""
        if not self.enable_statistical_llr:
            return
        sids = sorted(source_vals.keys())
        c = self.copy_rate
        vm1 = float(self.domain_size - 1)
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
                        # Shared WRONG value out of V-1 wrong choices: exponential copying Bayes factor!
                        p_ind = max(1e-6, (1.0 - pj) / vm1)
                        p_cop = c + (1.0 - c) * p_ind
                        delta = math.log(p_cop / p_ind)
                        self.pair_shared_wrong[pk] = self.pair_shared_wrong.get(pk, 0) + 1
                    else:
                        # Shared TRUE value: near-zero evidence (accurate independent sources also agree!)
                        p_ind = max(0.05, pj)
                        p_cop = c + (1.0 - c) * p_ind
                        delta = 0.25 * math.log(p_cop / p_ind)
                else:
                    # Disagreement is strong evidence against copying
                    delta = math.log(max(1e-4, 1.0 - c))
                cur = self.pair_llr.get(pk, 0.0) + delta
                self.pair_llr[pk] = max(-8.0, min(14.0, cur))

    def effective_weights(
        self,
        sources_for_val: list[tuple[int, int | None, float]],
    ) -> dict[int, float]:
        """Given list of `(source_id, origin_id, reliability_weight)` supporting one value,
        return discounted independent effective weights `{source_id: w_eff}`.
        """
        if not sources_for_val:
            return {}
        # Layer 1: Immutable origin_id deduplication (keep strongest representative per explicit origin)
        kept: list[tuple[int, float]] = []
        if self.enable_origin_dedup:
            by_origin: dict[int, tuple[int, float]] = {}
            no_origin: list[tuple[int, float]] = []
            for sid, oid, rel_w in sources_for_val:
                if oid is None:
                    no_origin.append((sid, rel_w))
                else:
                    prev = by_origin.get(oid)
                    if prev is None or rel_w > prev[1] or (rel_w == prev[1] and sid < prev[0]):
                        by_origin[oid] = (sid, rel_w)
            kept.extend(by_origin.values())
            kept.extend(no_origin)
        else:
            kept = [(sid, rel_w) for sid, _, rel_w in sources_for_val]

        # Layer 2: Statistical copying discount w_eff(i) = rel_w(i) / (1 + sum_{j != i} p_copy(i, j))
        out: dict[int, float] = {}
        for sid_i, rel_w_i in kept:
            if not self.enable_statistical_llr:
                denom = 1.0
            else:
                denom = 1.0 + sum(
                    self.copy_prob(sid_i, sid_j)
                    for sid_j, _ in kept
                    if sid_j != sid_i
                )
            out[sid_i] = rel_w_i / denom
        return out

    def persistent_bytes(self) -> int:
        # 1 float64 (8 B) + 2 int64 (16 B) = 24 B per tracked source pair
        return len(self.pair_llr) * 24


# ---------------------------------------------------------------------------
# 4. Belnap B4 Provenance Ledger, Selective Revision & Multi-Valued Guard
# ---------------------------------------------------------------------------


@dataclass
class SupportEntry:
    source_id: int
    domain_id: int
    origin_id: int | None
    tier: int
    weight: float


@dataclass(frozen=True)
class BelnapQueryResult:
    truth: Literal["SUPPORTED", "OPPOSED", "UNKNOWN", "DISPUTED"]
    status: Literal["COMMITTED", "PROVISIONAL", "DISPUTED", "UNKNOWN"]
    accepted_values: tuple[int, ...]
    competing_values: tuple[int, ...]
    value_scores: tuple[tuple[int, float], ...]
    multi_valued: bool


class ProvenanceBeliefLedger:
    """Compact provenance-preserving Belnap B4 belief store:
      - Separable per-source support maps capped at `top_k` grounds per value
        (enables O(|claims(s)|) selective revision without raw replay logs).
      - Channel privilege hierarchy blocking untrusted ext_read escalation.
      - Raw-testimony multiplicity inference protecting multi-valued relations
        ("hen->bird" + "hen->female" scar from direction §8.1).
      - Provisional vs. Committed gate (`commit_k` effective independent grounds).
    """

    def __init__(
        self,
        bocpd: BoundedBOCPDTracker,
        dep_tracker: SourceDependenceTracker,
        commit_k: float = 1.35,
        dispute_ratio: float = 0.55,
        top_k: int = 4,
        enforce_privilege: bool = True,
        enable_multi_valued_guard: bool = True,
        domain_size: int = 64,
    ) -> None:
        self.bocpd = bocpd
        self.dep = dep_tracker
        self.commit_k = float(commit_k)
        self.dispute_ratio = float(dispute_ratio)
        self.top_k = int(top_k)
        self.enforce_privilege = enforce_privilege
        self.enable_multi_valued_guard = enable_multi_valued_guard
        self.domain_size = max(2, int(domain_size))

        # (rel_id, subj_id) -> {val_id: {source_id: SupportEntry}}
        self.claims: dict[tuple[int, int], dict[int, dict[int, SupportEntry]]] = {}
        # Reverse index source_id -> set[(rel_id, subj_id, val_id)] for O(|claims(s)|) retraction
        self.source_index: dict[int, set[tuple[int, int, int]]] = {}
        # Discredited sources (retracted; future ext claims rejected unless re-verified)
        self.discredited_sources: set[int] = set()
        # Raw-testimony multiplicity tracking per relation:
        # rel_id -> (co_asserted_subjects_count, single_source_subjects_seen)
        self._raw_by_rel_src_subj: dict[tuple[int, int, int], set[int]] = {}
        self.rel_multi_co_count: dict[int, int] = {}
        self.rel_single_obs_count: dict[int, int] = {}

        # Audit counters
        self.blocked_privilege_escalations: int = 0
        self.blocked_higher_tier_overwrites: int = 0
        self.total_retractions: int = 0

    def _source_trust_weight(self, source_id: int, domain_id: int, tier: int) -> float:
        if tier >= TIER_DIRECT_PROBE:
            return 4.0
        if tier >= TIER_USER_FIAT:
            return 3.0
        if source_id in self.discredited_sources:
            return 0.0
        p = self.bocpd.p_hat(source_id, domain_id, optimistic=False)
        chance = 1.0 / float(self.domain_size)
        if p <= chance + 0.05:
            return 0.0
        # Calibrated log-odds trust weight in [0, 1.25]
        # p=0.95 -> ~1.10, p=0.90 -> ~0.82, p=0.75 -> ~0.41, p=0.50 -> 0.0, p=0.25 -> 0.0
        if p <= 0.50:
            return 0.0
        lo = math.log(p / (1.0 - p))
        return min(1.25, lo / 2.65)

    def _effective_channel_tier(self, claim: TestimonyClaim) -> int | None:
        """Enforce channel privilege hierarchy (Wallace et al. 2024; direction §2.9)."""
        max_allowed = {
            "ext_read": TIER_EXTERNAL,
            "user_oracle": TIER_USER_FIAT,
            "direct_probe": TIER_DIRECT_PROBE,
        }[claim.channel]
        if claim.claimed_tier > max_allowed:
            if self.enforce_privilege:
                self.blocked_privilege_escalations += 1
                return None  # Reject forged privilege-escalation payload outright!
            return claim.claimed_tier  # Vulnerable ablation accepts forged tier!
        return claim.claimed_tier

    def is_multi_valued(self, rel_id: int) -> bool:
        if not self.enable_multi_valued_guard:
            return False
        return self.rel_multi_co_count.get(rel_id, 0) >= 1

    def assert_claim(self, claim: TestimonyClaim) -> bool:
        """Ingest a claim with privilege enforcement & raw-testimony multiplicity tracking."""
        tier = self._effective_channel_tier(claim)
        if tier is None:
            return False
        if tier == TIER_EXTERNAL and claim.source_id in self.discredited_sources:
            return False

        key = (claim.rel_id, claim.subj_id)
        val_map = self.claims.setdefault(key, {})

        # Check if an existing higher-tier committed belief is being attacked by lower-tier ext_read
        if self.enforce_privilege and tier == TIER_EXTERNAL:
            for existing_val, smap in val_map.items():
                if existing_val != claim.val_id and any(se.tier >= TIER_USER_FIAT for se in smap.values()):
                    if not self.is_multi_valued(claim.rel_id):
                        self.blocked_higher_tier_overwrites += 1
                        return False

        # Track raw per-source multiplicity BEFORE commitment ("hen->bird" guard)
        if tier >= TIER_EXTERNAL:
            rk = (claim.rel_id, claim.source_id, claim.subj_id)
            prev_vals = self._raw_by_rel_src_subj.get(rk)
            if prev_vals is None:
                self._raw_by_rel_src_subj[rk] = {claim.val_id}
                self.rel_single_obs_count[claim.rel_id] = self.rel_single_obs_count.get(claim.rel_id, 0) + 1
            elif claim.val_id not in prev_vals:
                if len(prev_vals) == 1:
                    self.rel_multi_co_count[claim.rel_id] = self.rel_multi_co_count.get(claim.rel_id, 0) + 1
                prev_vals.add(claim.val_id)

        smap = val_map.setdefault(claim.val_id, {})
        w = self._source_trust_weight(claim.source_id, claim.domain_id, tier)
        entry = SupportEntry(
            source_id=claim.source_id,
            domain_id=claim.domain_id,
            origin_id=claim.origin_id,
            tier=tier,
            weight=w,
        )
        smap[claim.source_id] = entry
        self.source_index.setdefault(claim.source_id, set()).add((claim.rel_id, claim.subj_id, claim.val_id))

        # Enforce bounded top_k supports per value (never evict Tier >= 2 grounds)
        if len(smap) > self.top_k:
            ranked = sorted(
                smap.items(),
                key=lambda kv: (kv[1].tier, kv[1].weight, -kv[0]),
                reverse=True,
            )
            drop_sid, _ = ranked[-1]
            if smap[drop_sid].tier < TIER_USER_FIAT:
                del smap[drop_sid]
                self.source_index[drop_sid].discard((claim.rel_id, claim.subj_id, claim.val_id))
        return True

    def retract_source(self, source_id: int, discredit: bool = True) -> int:
        """O(|claims(source_id)|) selective belief revision (AGM / ATMS / CRDT style).
        Removes support from `source_id` without touching independently corroborated grounds.
        """
        if discredit:
            self.discredited_sources.add(source_id)
        affected = list(self.source_index.pop(source_id, set()))
        removed = 0
        for rel_id, subj_id, val_id in affected:
            val_map = self.claims.get((rel_id, subj_id))
            if not val_map:
                continue
            smap = val_map.get(val_id)
            if smap and source_id in smap:
                del smap[source_id]
                removed += 1
                if not smap:
                    del val_map[val_id]
            if not val_map:
                del self.claims[(rel_id, subj_id)]
        self.total_retractions += removed
        return removed

    def query_b4(self, rel_id: int, subj_id: int) -> BelnapQueryResult:
        """Evaluate 4-valued Belnap B4 status with live BOCPD + Dong echo discounting."""
        val_map = self.claims.get((rel_id, subj_id))
        multi = self.is_multi_valued(rel_id)
        if not val_map:
            return BelnapQueryResult("UNKNOWN", "UNKNOWN", (), (), (), multi)

        # Tier-3 / Tier-2 authoritative check first
        auth_vals: list[tuple[int, int]] = []
        for v, smap in val_map.items():
            best_t = max(se.tier for se in smap.values())
            if best_t >= TIER_USER_FIAT:
                auth_vals.append((v, best_t))

        if auth_vals:
            max_tier = max(t for _, t in auth_vals)
            winners = tuple(sorted(v for v, t in auth_vals if t == max_tier))
            scores = tuple((v, 4.0 if max_tier >= TIER_DIRECT_PROBE else 3.0) for v in winners)
            if multi or len(winners) == 1:
                return BelnapQueryResult("SUPPORTED", "COMMITTED", winners, winners, scores, multi)
            return BelnapQueryResult("DISPUTED", "DISPUTED", (), winners, scores, multi)

        # External Tier-1 evaluation with live BOCPD weights + two-layer echo discounting
        val_scores: list[tuple[int, float]] = []
        for v, smap in val_map.items():
            src_list = [
                (se.source_id, se.origin_id, self._source_trust_weight(se.source_id, se.domain_id, se.tier))
                for se in smap.values()
                if se.source_id not in self.discredited_sources
            ]
            eff_w = self.dep.effective_weights(src_list)
            score = sum(eff_w.values())
            if score > 1e-6:
                val_scores.append((v, round(score, 6)))

        if not val_scores:
            return BelnapQueryResult("UNKNOWN", "UNKNOWN", (), (), (), multi)

        val_scores.sort(key=lambda t: (-t[1], t[0]))

        if multi:
            # Multi-valued ("hen->bird"): each value evaluated independently against commit_k!
            committed = tuple(sorted(v for v, sc in val_scores if sc >= self.commit_k))
            if committed:
                return BelnapQueryResult("SUPPORTED", "COMMITTED", committed, committed, tuple(val_scores), True)
            prov = tuple(sorted(v for v, _ in val_scores))
            return BelnapQueryResult("SUPPORTED", "PROVISIONAL", prov, prov, tuple(val_scores), True)

        # Functional (deg = 1): check top-1 vs top-2 for Belnap DISPUTED!
        top_v, top_s = val_scores[0]
        if len(val_scores) >= 2:
            sec_v, sec_s = val_scores[1]
            # Comparable competing grounds -> DISPUTED (never silently overwrite!)
            if sec_s >= self.dispute_ratio * top_s and sec_s >= 0.25:
                cands = tuple(v for v, sc in val_scores if sc >= self.dispute_ratio * top_s)
                return BelnapQueryResult("DISPUTED", "DISPUTED", (), cands, tuple(val_scores), False)

        if top_s >= self.commit_k:
            return BelnapQueryResult("SUPPORTED", "COMMITTED", (top_v,), (top_v,), tuple(val_scores), False)
        return BelnapQueryResult("SUPPORTED", "PROVISIONAL", (top_v,), (top_v,), tuple(val_scores), False)

    def persistent_bytes(self) -> int:
        # ~32 B per SupportEntry + 16 B key overhead
        n_entries = sum(len(smap) for vm in self.claims.values() for smap in vm.values())
        return n_entries * 32 + len(self.claims) * 16 + len(self.discredited_sources) * 8


# ---------------------------------------------------------------------------
# 5. Bounded Wonder Ledger with Parking (direction §8.2)
# ---------------------------------------------------------------------------


@dataclass
class WonderItem:
    key: tuple[Any, ...]
    kind: Literal["arbitrate", "confirm", "unknown"]
    net_voi: float
    attempts: int = 0
    parked: bool = False


class WonderLedger:
    """Bounded curiosity queue ranking arbitrate > confirm > unknown with hard parking."""

    _RANK = {"arbitrate": 0, "confirm": 1, "unknown": 2}

    def __init__(self, cap: int = 16, max_attempts: int = 2) -> None:
        self.cap = int(cap)
        self.max_attempts = int(max_attempts)
        self.items: dict[tuple[Any, ...], WonderItem] = {}
        self.parked_count: int = 0

    def push(self, key: tuple[Any, ...], kind: Literal["arbitrate", "confirm", "unknown"], net_voi: float) -> bool:
        if key in self.items:
            it = self.items[key]
            if it.parked:
                return False
            it.kind = kind
            it.net_voi = max(it.net_voi, net_voi)
            return True
        if len(self.items) >= self.cap:
            # Evict lowest-priority item (parked first, else worst rank / lowest net_voi)
            worst_k = max(
                self.items.keys(),
                key=lambda k: (1 if self.items[k].parked else 0, self._RANK[self.items[k].kind], -self.items[k].net_voi),
            )
            del self.items[worst_k]
        self.items[key] = WonderItem(key=key, kind=kind, net_voi=net_voi)
        return True

    def next_active(self) -> WonderItem | None:
        active = [it for it in self.items.values() if not it.parked]
        if not active:
            return None
        active.sort(key=lambda it: (self._RANK[it.kind], -it.net_voi, str(it.key)))
        return active[0]

    def record_attempt(self, key: tuple[Any, ...], resolved: bool) -> None:
        it = self.items.get(key)
        if it is None:
            return
        if resolved:
            del self.items[key]
            return
        it.attempts += 1
        if it.attempts >= self.max_attempts:
            it.parked = True
            self.parked_count += 1

    def transient_bytes(self) -> int:
        return len(self.items) * 64


# ---------------------------------------------------------------------------
# 6. Unified Myopic EVOI Ask-vs.-Probe Controller (Howard 1966; Krause-Guestrin 2009)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpistemicOption:
    """Candidate epistemic action (either self-probe or costed structured user question)."""

    option_id: str
    kind: Literal["probe", "ask"]
    cost: float
    # obs_likelihoods[h_idx] = dict mapping observation_symbol -> P(obs | h_idx)
    obs_likelihoods: tuple[dict[Any, float], ...]
    query: StructuredQuery | None = None


@dataclass(frozen=True)
class EVOIDecision:
    decision_kind: Literal["act", "probe", "ask"]
    chosen_action_idx: int | None
    chosen_option: EpistemicOption | None
    expected_utility_now: float
    best_net_voi: float
    all_net_vois: tuple[tuple[str, float], ...]


class EVOIController:
    """Exact 1-step Expected Value of Information controller over bounded hypothesis
    slates |H| <= 16. Unifies all 5 Phase C question triggers + self-probe selection
    + decision-irrelevant ambiguity rejection in a single decision-theoretic rule.
    """

    def __init__(self, min_net_voi: float = 1e-6) -> None:
        self.min_net_voi = float(min_net_voi)

    @staticmethod
    def _best_action(belief: list[float], utilities: list[list[float]]) -> tuple[int, float]:
        best_a = 0
        best_v = -1e18
        for a_idx, row in enumerate(utilities):
            val = sum(b * u for b, u in zip(belief, row))
            if val > best_v:
                best_v = val
                best_a = a_idx
        return best_a, best_v

    def decide(
        self,
        belief: list[float],
        utilities: list[list[float]],
        options: list[EpistemicOption],
    ) -> EVOIDecision:
        """Compute exact NetVoI for every candidate probe/ask option and pick
        argmax(act, probe, ask). Ties break strictly in favor of probe > ask.
        """
        z = sum(belief)
        b = [x / z for x in belief] if z > 0.0 else [1.0 / len(belief)] * len(belief)
        best_a, v_now = self._best_action(b, utilities)

        all_vois: list[tuple[str, float]] = []
        best_opt: EpistemicOption | None = None
        best_nv = 0.0

        for opt in options:
            # Collect all observation symbols with positive marginal probability
            obs_symbols: set[Any] = set()
            for lh in opt.obs_likelihoods:
                obs_symbols.update(lh.keys())
            v_after = 0.0
            for obs in obs_symbols:
                p_obs = sum(b[h] * opt.obs_likelihoods[h].get(obs, 0.0) for h in range(len(b)))
                if p_obs <= 1e-15:
                    continue
                post = [b[h] * opt.obs_likelihoods[h].get(obs, 0.0) / p_obs for h in range(len(b))]
                _, v_o = self._best_action(post, utilities)
                v_after += p_obs * v_o
            net_voi = (v_after - v_now) - opt.cost
            all_vois.append((opt.option_id, round(net_voi, 6)))
            if net_voi > self.min_net_voi:
                if best_opt is None:
                    best_opt, best_nv = opt, net_voi
                elif net_voi > best_nv + 1e-9:
                    best_opt, best_nv = opt, net_voi
                elif abs(net_voi - best_nv) <= 1e-9 and opt.kind == "probe" and best_opt.kind == "ask":
                    # Prefer cheap/equal self-probe over bothering the user
                    best_opt, best_nv = opt, net_voi

        if best_opt is not None:
            return EVOIDecision(
                decision_kind=best_opt.kind,
                chosen_action_idx=None,
                chosen_option=best_opt,
                expected_utility_now=v_now,
                best_net_voi=best_nv,
                all_net_vois=tuple(all_vois),
            )
        return EVOIDecision(
            decision_kind="act",
            chosen_action_idx=best_a,
            chosen_option=None,
            expected_utility_now=v_now,
            best_net_voi=0.0,
            all_net_vois=tuple(all_vois),
        )


def bayes_update_belief(belief: list[float], obs_likelihoods: tuple[dict[Any, float], ...], obs: Any) -> list[float]:
    post = [belief[h] * obs_likelihoods[h].get(obs, 0.0) for h in range(len(belief))]
    z = sum(post)
    if z <= 1e-15:
        return list(belief)
    return [x / z for x in post]


# ---------------------------------------------------------------------------
# 7. Compact Persistent User-Preference Posterior (Trigger 4; O(|U|) bytes)
# ---------------------------------------------------------------------------


class UserPreferencePosterior:
    """Compact Bayesian posterior over a finite user-preference family |U| <= 8.
    Persisted across episodes so once elicited via QueryPreference, repeated tasks
    with the same user require 0 follow-up questions!
    """

    def __init__(self, n_profiles: int = 4) -> None:
        self.n_profiles = int(n_profiles)
        self.probs: list[float] = [1.0 / n_profiles] * n_profiles

    def update_from_pairwise(self, profile_prefers_a: list[bool], user_chose_a: bool, noise: float = 0.02) -> None:
        for i, pref_a in enumerate(profile_prefers_a):
            like = (1.0 - noise) if (pref_a == user_chose_a) else noise
            self.probs[i] *= like
        z = sum(self.probs)
        if z > 1e-15:
            self.probs = [p / z for p in self.probs]

    def entropy(self) -> float:
        return -sum(p * math.log2(p) for p in self.probs if p > 1e-12)

    def persistent_bytes(self) -> int:
        return self.n_profiles * 8


# ---------------------------------------------------------------------------
# 8. Amortized Curiosity-to-Learn Controller (Golovin-Krause 2011; Oudeyer 2007)
# ---------------------------------------------------------------------------


@dataclass
class RelationCuriosityState:
    seen_count: int = 0
    asked_count: int = 0
    preq_hits: float = 0.0
    preq_trials: int = 0
    compiled: bool = False
    parked_unlearnable: bool = False
    last_preq_acc: float = 0.0


class AmortizedCuriosityController:
    """Multi-horizon curiosity-to-learn gate over opaque unknown relations.

    Decides whether asking the user `QueryRelation(r, x)` (cost `c_ask`) is worth
    investing in **future generalization**, even when single-task gain `< c_ask`:
      NetVoI_curious(r) = H_est(r) * g_gen(r) * delta_u_task + delta_u_now - c_ask

    Enforces two curiosity-discipline safeguards:
      1. Recurrence gating (`seen_count >= min_recurrence`): never wastes curiosity
         queries on one-off relations (`seen_count == 1`).
      2. Learning-progress parking (Oudeyer et al. 2007): tracks online prequential
         generalization `p_preq(r)` on held-out user answers BEFORE updating models.
         If `asked_count >= min_park_probes` and `p_preq(r) < min_progress_acc`
         (and model confidence/margin shows zero compression), parks `r` as
         unlearnable (`parked_unlearnable = True`) so it stops nagging the user!
    """

    def __init__(
        self,
        horizon_window: float = 28.0,
        min_recurrence: int = 2,
        min_park_probes: int = 10,
        min_progress_acc: float = 0.12,
        compile_acc: float = 0.90,
        compile_min_trials: int = 4,
    ) -> None:
        self.horizon_window = float(horizon_window)
        self.min_recurrence = int(min_recurrence)
        self.min_park_probes = int(min_park_probes)
        self.min_progress_acc = float(min_progress_acc)
        self.compile_acc = float(compile_acc)
        self.compile_min_trials = int(compile_min_trials)
        self.states: dict[int, RelationCuriosityState] = {}
        self.total_tasks_seen: int = 0

    def _st(self, rel_id: int) -> RelationCuriosityState:
        if rel_id not in self.states:
            self.states[rel_id] = RelationCuriosityState()
        return self.states[rel_id]

    def observe_task_occurrence(self, rel_id: int) -> RelationCuriosityState:
        self.total_tasks_seen += 1
        st = self._st(rel_id)
        st.seen_count += 1
        return st

    def estimated_future_horizon(self, rel_id: int) -> float:
        st = self._st(rel_id)
        if st.seen_count < self.min_recurrence:
            return 0.0  # One-off relation -> zero amortized future value!
        # Empirical recurrence frequency x remaining planning window (zero oracle horizon!)
        freq = st.seen_count / max(4.0, float(self.total_tasks_seen))
        # Scales smoothly from ~6 future uses (seen=2) up to horizon_window
        return min(self.horizon_window, max(6.0, freq * self.horizon_window * 2.5))

    def should_ask_to_learn(
        self,
        rel_id: int,
        p_correct_now: float,
        reward_correct: float,
        c_ask: float,
        model_confident: bool = False,
    ) -> tuple[bool, float]:
        """Return `(ask_bool, amortized_net_voi)`."""
        st = self._st(rel_id)
        if st.compiled or model_confident or st.parked_unlearnable:
            return False, -c_ask

        delta_u_now = (1.0 - p_correct_now) * reward_correct
        h_rem = self.estimated_future_horizon(rel_id)
        if h_rem <= 0.0:
            # Pure myopic fallback on one-off relations
            nv = delta_u_now - c_ask
            return (nv > 1e-6), nv

        # Generalization value factor g_gen: optimistic during initial discovery,
        # grounded in empirical prequential accuracy once probes accumulate
        if st.asked_count < self.min_park_probes:
            g_gen = 0.65
        else:
            g_gen = max(0.0, min(1.0, st.last_preq_acc + 0.15))

        # Expected future tasks saved by compiling the rule (discounted per-probe progress)
        amortized_gain = delta_u_now + h_rem * g_gen * (1.0 - p_correct_now) * reward_correct * 0.35
        net_voi = amortized_gain - c_ask
        return (net_voi > 1e-6), net_voi

    def record_prequential_answer(
        self,
        rel_id: int,
        predicted_before_update: int | None,
        user_answer: int,
        model_margin: float = 0.0,
        exact_rule_found: bool = False,
    ) -> RelationCuriosityState:
        """Score user answer PREQUENTIALLY (before updating model) to measure learning progress."""
        st = self._st(rel_id)
        st.asked_count += 1
        if predicted_before_update is not None:
            st.preq_trials += 1
            hit = 1.0 if (predicted_before_update == user_answer) else 0.0
            # Exponentially weighted recent prequential accuracy (tracks rapid learning snap!)
            alpha = 0.30 if st.preq_trials > 3 else (1.0 / st.preq_trials)
            st.last_preq_acc = (1.0 - alpha) * st.last_preq_acc + alpha * hit
            st.preq_hits += hit

        if exact_rule_found:
            st.compiled = True
            st.last_preq_acc = 1.0
        elif (
            (st.preq_trials >= self.compile_min_trials and st.last_preq_acc >= self.compile_acc and model_margin >= 2.0)
            or (st.asked_count >= 8 and model_margin >= 2.6 and (st.preq_trials == 0 or st.last_preq_acc >= 0.50))
        ):
            st.compiled = True
        elif (
            st.asked_count >= self.min_park_probes
            and st.preq_trials >= 6
            and st.last_preq_acc < self.min_progress_acc
        ):
            # Oudeyer et al. (2007): zero held-out prequential learning progress across >=6 trials -> park!
            st.parked_unlearnable = True
        return st

    def persistent_bytes(self) -> int:
        # 48 B per tracked relation state
        return len(self.states) * 48

