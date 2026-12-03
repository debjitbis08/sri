"""Three-State Empirical Selection Diagrams & Transportability Engine (`transport.py`).

Implements §2.3.1 of `docs/phase-i2-design.md` (inspired by Bareinboim & Pearl 2016 PNAS;
Richens & Everitt 2024):
  - Because `Phase I.2` receives ZERO prior qualitative selection diagram, absence of
    cross-scope disagreement does NOT establish invariance. Every lifted module/motif
    tracks THREE epistemic states across SIX supported mechanism loci (`l1..l6`):
      * `UNKNOWN` (default when observed in < 2 distinct consolidated scopes, and initial
        local status for unverified `l5`, `l6` in a new scope `pi*`): requires >= 1 local
        `Contact = 1` verification transition before high-confidence multi-step planning.
      * `EMPIRICALLY_INVARIANT` (provisional `S -/-> l`): promoted ONLY after >= 2 distinct
        consolidated source scopes each record >= 3 `Contact = 1` observations with zero
        threshold violations; guarded by immediate online surprise revocation (`surprise_nll > 2.5 nats`).
      * `HETEROGENEOUS` (`S -> l`, absorbing): triggered when two scopes diverge beyond
        threshold (`|theta_a - theta_b| > 0.25` with `n_a, n_b >= 3` or two-sided Beta(1,1)
        `ln BF_10 > 2.0` on `l1`, or any mismatch in aligned role `sim < 0.80`, attachment
        exclusivity `l3`, active parent conjuncts `l4`/`l5`, or post-transition delta signature
        `l6` / `surprise_nll > 2.5 nats`).
  - Three-Tier `pi*` Calibration & Scope-Local Suspension Fallback:
      * Tier 1 (`1-2` probes): resolves scalar/binary loci (`l1`, `l3`, single-candidate `l4`).
      * Tier 2 (`3-8` probes): escalated if locus entropy > 0.35 bits or BCE > 0.35 after 2 probes.
      * Tier 3 (Scope-Local Suspension): if unresolved after `8` probes in `pi*` (or local rollout
        agreement < 0.75 / `NetUtil_EWMA <= 0`), suspend transported module/motif in scope `pi*`
        ONLY without overwriting source-scope library entries.
  - Supports ablation switch `assume_invariant: bool = False` (`no_transport_s_nodes_ablation`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

LocusState = Literal["UNKNOWN", "EMPIRICALLY_INVARIANT", "HETEROGENEOUS"]

LOCUS_PRIOR_P0 = "l1_prior_p0"
LOCUS_SETTER_BINDING = "l2_setter_binding"
LOCUS_ATTACH_RELEASE = "l3_attach_release_mode"
LOCUS_WITNESS_CHANNEL = "l4_witness_channel"
LOCUS_OP_PRECOND_SET = "l5_op_precondition_set"
LOCUS_OP_SIDE_EFFECT = "l6_op_side_effect_law"

ALL_LOCI: tuple[str, ...] = (
    LOCUS_PRIOR_P0,
    LOCUS_SETTER_BINDING,
    LOCUS_ATTACH_RELEASE,
    LOCUS_WITNESS_CHANNEL,
    LOCUS_OP_PRECOND_SET,
    LOCUS_OP_SIDE_EFFECT,
)

SURPRISE_REVOKE_NATS = 2.5
L1_DIFF_THRESH = 0.25
L1_LOG_BF_THRESH = 2.0
MIN_INVARIANT_SCOPES = 2
MIN_OBS_PER_SCOPE = 3
TIER1_MAX_PROBES = 2
TIER2_MAX_PROBES = 8


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def two_sided_beta_binomial_log_bf10(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    """Exact two-sided Beta(1,1) marginal likelihood ratio ln[B(k_a+1,n_a-k_a+1)B(k_b+1,n_b-k_b+1)/B(k_a+k_b+1,n_a+n_b-k_a-k_b+1)]."""
    if n_a <= 0 or n_b <= 0:
        return 0.0
    log_m1 = _log_beta(k_a + 1.0, n_a - k_a + 1.0) + _log_beta(k_b + 1.0, n_b - k_b + 1.0)
    log_m0 = _log_beta(k_a + k_b + 1.0, (n_a + n_b) - (k_a + k_b) + 1.0)
    return float(log_m1 - log_m0)


def _bernoulli_entropy_bits(p: float) -> float:
    p = max(1e-9, min(1.0 - 1e-9, float(p)))
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


@dataclass
class ScopeLocusObs:
    """Per-scope summary observation for one mechanism locus."""

    scope_id: int
    n_obs: int = 0
    k_pos: int = 0  # used for probability locus l1 (or verified count)
    signature: str = ""  # canonical structural signature for l2..l6
    verified_local: bool = False
    local_probes: int = 0
    surprise_revoked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": int(self.scope_id),
            "n_obs": int(self.n_obs),
            "k_pos": int(self.k_pos),
            "signature": self.signature,
            "verified_local": bool(self.verified_local),
            "local_probes": int(self.local_probes),
            "surprise_revoked": bool(self.surprise_revoked),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScopeLocusObs":
        return cls(
            scope_id=int(d["scope_id"]),
            n_obs=int(d.get("n_obs", 0)),
            k_pos=int(d.get("k_pos", 0)),
            signature=str(d.get("signature", "")),
            verified_local=bool(d.get("verified_local", False)),
            local_probes=int(d.get("local_probes", 0)),
            surprise_revoked=bool(d.get("surprise_revoked", False)),
        )


@dataclass
class LocusRecord:
    """Epistemic state and cross-scope evidence for one tracked locus."""

    locus: str
    state: LocusState = "UNKNOWN"
    per_scope: dict[int, ScopeLocusObs] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "locus": self.locus,
            "state": self.state,
            "per_scope": {str(k): v.to_dict() for k, v in sorted(self.per_scope.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LocusRecord":
        return cls(
            locus=str(d["locus"]),
            state=d.get("state", "UNKNOWN"),
            per_scope={int(k): ScopeLocusObs.from_dict(v) for k, v in d.get("per_scope", {}).items()},
        )


@dataclass
class SelectionDiagramSpec:
    """Three-state empirical Selection Diagram attached to a lifted module or motif."""

    item_key: str  # e.g. "prog:0" or "motif:setter:0"
    loci: dict[str, LocusRecord] = field(
        default_factory=lambda: {loc: LocusRecord(locus=loc) for loc in ALL_LOCI}
    )
    # Scope-local suspension set (`pi*` ONLY — never mutates source-scope library entries!)
    suspended_scopes: set[int] = field(default_factory=set)
    # Per-scope local probe counter for Tier 1 -> Tier 2 -> Tier 3 escalation
    scope_probe_counts: dict[int, int] = field(default_factory=dict)
    # Per-scope local rollout agreement tracker
    scope_rollout_ok: dict[int, int] = field(default_factory=dict)
    scope_rollout_total: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_key": self.item_key,
            "loci": {k: v.to_dict() for k, v in sorted(self.loci.items())},
            "suspended_scopes": sorted(int(s) for s in self.suspended_scopes),
            "scope_probe_counts": {str(k): int(v) for k, v in sorted(self.scope_probe_counts.items())},
            "scope_rollout_ok": {str(k): int(v) for k, v in sorted(self.scope_rollout_ok.items())},
            "scope_rollout_total": {str(k): int(v) for k, v in sorted(self.scope_rollout_total.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SelectionDiagramSpec":
        loci = {loc: LocusRecord(locus=loc) for loc in ALL_LOCI}
        for k, v in d.get("loci", {}).items():
            loci[str(k)] = LocusRecord.from_dict(v)
        return cls(
            item_key=str(d["item_key"]),
            loci=loci,
            suspended_scopes={int(s) for s in d.get("suspended_scopes", ())},
            scope_probe_counts={int(k): int(v) for k, v in d.get("scope_probe_counts", {}).items()},
            scope_rollout_ok={int(k): int(v) for k, v in d.get("scope_rollout_ok", {}).items()},
            scope_rollout_total={int(k): int(v) for k, v in d.get("scope_rollout_total", {}).items()},
        )


class TransportEngine:
    """Manages 3-state Empirical Selection Diagrams across scopes, modules, and motifs."""

    def __init__(self, *, assume_invariant: bool = False) -> None:
        self.assume_invariant = bool(assume_invariant)
        self.diagrams: dict[str, SelectionDiagramSpec] = {}
        # Scope-level global locus registry (e.g. attach_release_mode, op_side_effect_law)
        self.global_loci: dict[str, LocusRecord] = {loc: LocusRecord(locus=loc) for loc in ALL_LOCI}
        self.stats: dict[str, int] = {
            "locus_updates": 0,
            "invariant_promotions": 0,
            "heterogeneous_triggers": 0,
            "surprise_revocations": 0,
            "tier1_probes": 0,
            "tier2_probes": 0,
            "tier3_suspensions": 0,
        }

    def get_or_create(self, item_key: str) -> SelectionDiagramSpec:
        if item_key not in self.diagrams:
            self.diagrams[item_key] = SelectionDiagramSpec(item_key=item_key)
        return self.diagrams[item_key]

    def _recompute_locus_state(self, rec: LocusRecord) -> LocusState:
        """Apply exact §2.3.1 3-state transition rules (HETEROGENEOUS is absorbing)."""
        if rec.state == "HETEROGENEOUS":
            return "HETEROGENEOUS"
        if any(obs.surprise_revoked for obs in rec.per_scope.values()):
            rec.state = "HETEROGENEOUS"
            self.stats["heterogeneous_triggers"] += 1
            return "HETEROGENEOUS"

        qualified = [obs for obs in rec.per_scope.values() if obs.n_obs >= MIN_OBS_PER_SCOPE]
        if rec.locus == LOCUS_PRIOR_P0:
            # Pairwise probability divergence test across all scopes with n >= 3
            for i in range(len(qualified)):
                for j in range(i + 1, len(qualified)):
                    oa, ob = qualified[i], qualified[j]
                    pa = oa.k_pos / float(max(1, oa.n_obs))
                    pb = ob.k_pos / float(max(1, ob.n_obs))
                    log_bf = two_sided_beta_binomial_log_bf10(oa.k_pos, oa.n_obs, ob.k_pos, ob.n_obs)
                    if abs(pa - pb) > L1_DIFF_THRESH or log_bf > L1_LOG_BF_THRESH:
                        rec.state = "HETEROGENEOUS"
                        self.stats["heterogeneous_triggers"] += 1
                        return "HETEROGENEOUS"
            if len(qualified) >= MIN_INVARIANT_SCOPES:
                if rec.state != "EMPIRICALLY_INVARIANT":
                    rec.state = "EMPIRICALLY_INVARIANT"
                    self.stats["invariant_promotions"] += 1
                return "EMPIRICALLY_INVARIANT"
            rec.state = "UNKNOWN"
            return "UNKNOWN"

        # Structural loci l2..l6: compare canonical non-empty signatures across scopes
        non_empty_sigs = [obs for obs in rec.per_scope.values() if obs.signature]
        sigs_set = {obs.signature for obs in non_empty_sigs}
        if len(sigs_set) >= 2:
            rec.state = "HETEROGENEOUS"
            self.stats["heterogeneous_triggers"] += 1
            return "HETEROGENEOUS"

        qual_sig = [obs for obs in qualified if obs.signature]
        if len(qual_sig) >= MIN_INVARIANT_SCOPES and len({o.signature for o in qual_sig}) == 1:
            if rec.state != "EMPIRICALLY_INVARIANT":
                rec.state = "EMPIRICALLY_INVARIANT"
                self.stats["invariant_promotions"] += 1
            return "EMPIRICALLY_INVARIANT"
        rec.state = "UNKNOWN"
        return "UNKNOWN"

    def record_locus_observation(
        self,
        item_key: str,
        locus: str,
        scope_id: int,
        *,
        signature: str = "",
        positive: bool | None = None,
        count: int = 1,
        role_sim: float | None = None,
        surprise_nll: float = 0.0,
    ) -> LocusState:
        """Record a Contact=1 observation for `(item_key, locus)` in `scope_id`."""
        self.stats["locus_updates"] += 1
        diag = self.get_or_create(item_key)
        rec = diag.loci.setdefault(locus, LocusRecord(locus=locus))
        obs = rec.per_scope.setdefault(int(scope_id), ScopeLocusObs(scope_id=int(scope_id)))
        obs.n_obs += max(1, int(count))
        if positive is not None and positive:
            obs.k_pos += max(1, int(count))
        if signature:
            if obs.signature and obs.signature != signature:
                # Within-scope signature flip indicates structural shift
                obs.surprise_revoked = True
            obs.signature = signature
        obs.verified_local = True

        # Check immediate revocation criteria (role sim < 0.80 or surprise_nll > 2.5 nats)
        if (role_sim is not None and role_sim < 0.80) or surprise_nll > SURPRISE_REVOKE_NATS:
            if rec.state != "HETEROGENEOUS":
                self.stats["surprise_revocations"] += 1
            obs.surprise_revoked = True
            rec.state = "HETEROGENEOUS"
            self.stats["heterogeneous_triggers"] += 1
        else:
            self._recompute_locus_state(rec)

        # Mirror onto global locus registry when applicable
        if locus in self.global_loci:
            grec = self.global_loci[locus]
            gobs = grec.per_scope.setdefault(int(scope_id), ScopeLocusObs(scope_id=int(scope_id)))
            gobs.n_obs += max(1, int(count))
            if positive is not None and positive:
                gobs.k_pos += max(1, int(count))
            if signature:
                gobs.signature = signature
            gobs.verified_local = True
            if obs.surprise_revoked:
                gobs.surprise_revoked = True
            self._recompute_locus_state(grec)

        return rec.state

    def revoke_on_surprise(
        self,
        item_key: str,
        locus: str,
        scope_id: int,
        *,
        surprise_nll: float,
    ) -> LocusState:
        """Immediate online surprise revocation (`surprise_nll > 2.5 nats` -> `HETEROGENEOUS`)."""
        diag = self.get_or_create(item_key)
        rec = diag.loci.setdefault(locus, LocusRecord(locus=locus))
        obs = rec.per_scope.setdefault(int(scope_id), ScopeLocusObs(scope_id=int(scope_id)))
        if surprise_nll > SURPRISE_REVOKE_NATS:
            if rec.state != "HETEROGENEOUS":
                self.stats["surprise_revocations"] += 1
                self.stats["heterogeneous_triggers"] += 1
            obs.surprise_revoked = True
            rec.state = "HETEROGENEOUS"
        return rec.state

    def effective_locus_state(self, item_key: str, locus: str, scope_id: int) -> LocusState:
        """Return effective state in `scope_id`.

        Under `assume_invariant=True` (`no_transport_s_nodes_ablation`), skips 3-state
        gating and treats all loci as invariant.
        Otherwise:
          - `l5`, `l6` start as `UNKNOWN` in any new scope `pi*` until `verified_local=True`
            unless already promoted to `EMPIRICALLY_INVARIANT` (and never revoked).
          - `HETEROGENEOUS` is absorbing and always requires local calibration in `pi*`.
        """
        if self.assume_invariant:
            return "EMPIRICALLY_INVARIANT"
        diag = self.diagrams.get(item_key)
        if diag is None:
            return "UNKNOWN"
        rec = diag.loci.get(locus)
        if rec is None:
            return "UNKNOWN"
        if rec.state == "HETEROGENEOUS":
            return "HETEROGENEOUS"
        obs_local = rec.per_scope.get(int(scope_id))
        if locus in (LOCUS_OP_PRECOND_SET, LOCUS_OP_SIDE_EFFECT):
            if obs_local is None or not obs_local.verified_local:
                return "UNKNOWN" if rec.state != "EMPIRICALLY_INVARIANT" else "EMPIRICALLY_INVARIANT"
        return rec.state

    def is_locally_verified(self, item_key: str, locus: str, scope_id: int) -> bool:
        if self.assume_invariant:
            return True
        diag = self.diagrams.get(item_key)
        if diag is None:
            return False
        rec = diag.loci.get(locus)
        if rec is None:
            return False
        obs = rec.per_scope.get(int(scope_id))
        if obs is not None and obs.verified_local and not obs.surprise_revoked:
            return True
        return rec.state == "EMPIRICALLY_INVARIANT"

    def local_prior_beta_mean(self, item_key: str, scope_id: int, default_p0: float = 0.5) -> float:
        """Return Beta(1,1)-regularized local prior mean for `l1_prior_p0` in `scope_id`."""
        diag = self.diagrams.get(item_key)
        if diag is None or self.assume_invariant:
            return float(default_p0)
        rec = diag.loci.get(LOCUS_PRIOR_P0)
        if rec is None:
            return float(default_p0)
        obs = rec.per_scope.get(int(scope_id))
        if rec.state == "EMPIRICALLY_INVARIANT" and (obs is None or obs.n_obs == 0):
            return float(default_p0)
        if obs is not None and obs.n_obs > 0:
            return float((obs.k_pos + 1.0) / (obs.n_obs + 2.0))
        # UNKNOWN or HETEROGENEOUS in new scope -> weakly-informative Beta(1,1) prior = 0.5
        return 0.5

    def locus_entropy_bits(self, item_key: str, locus: str, scope_id: int) -> float:
        diag = self.diagrams.get(item_key)
        if diag is None:
            return 1.0
        rec = diag.loci.get(locus)
        if rec is None:
            return 1.0
        obs = rec.per_scope.get(int(scope_id))
        if obs is None or obs.n_obs == 0:
            return 0.0 if rec.state == "EMPIRICALLY_INVARIANT" else 1.0
        if locus == LOCUS_PRIOR_P0:
            p = (obs.k_pos + 1.0) / (obs.n_obs + 2.0)
            return _bernoulli_entropy_bits(p)
        if obs.surprise_revoked:
            return 1.0
        return 0.0 if obs.verified_local else 1.0

    def record_local_probe(
        self,
        item_key: str,
        scope_id: int,
        *,
        resolved: bool = False,
        locus: str | None = None,
    ) -> int:
        """Record a local calibration probe in `scope_id` and return current calibration tier (1, 2, or 3=suspended)."""
        if self.assume_invariant:
            return 1
        diag = self.get_or_create(item_key)
        sid = int(scope_id)
        cnt = diag.scope_probe_counts.get(sid, 0) + 1
        diag.scope_probe_counts[sid] = cnt
        if locus is not None:
            rec = diag.loci.setdefault(locus, LocusRecord(locus=locus))
            obs = rec.per_scope.setdefault(sid, ScopeLocusObs(scope_id=sid))
            obs.local_probes += 1
            if resolved:
                obs.verified_local = True
                obs.surprise_revoked = False

        if cnt <= TIER1_MAX_PROBES:
            self.stats["tier1_probes"] += 1
            return 1
        if cnt <= TIER2_MAX_PROBES:
            self.stats["tier2_probes"] += 1
            return 2
        if not resolved:
            self.suspend_in_scope(item_key, sid)
            return 3
        return 2

    def record_local_rollout_outcome(self, item_key: str, scope_id: int, *, agreed: bool) -> bool:
        """Track local rollout agreement in `scope_id`; triggers Tier-3 scope-local suspension if < 0.75 (n >= 4)."""
        if self.assume_invariant:
            return False
        diag = self.get_or_create(item_key)
        sid = int(scope_id)
        diag.scope_rollout_total[sid] = diag.scope_rollout_total.get(sid, 0) + 1
        if agreed:
            diag.scope_rollout_ok[sid] = diag.scope_rollout_ok.get(sid, 0) + 1
        tot = diag.scope_rollout_total[sid]
        ok = diag.scope_rollout_ok.get(sid, 0)
        if tot >= 4 and (ok / float(tot)) < 0.75:
            self.suspend_in_scope(item_key, sid)
            return True
        return False

    def suspend_in_scope(self, item_key: str, scope_id: int) -> None:
        """Tier-3 fallback: suspend `item_key` in `scope_id` ONLY (preserving source-scope library)."""
        diag = self.get_or_create(item_key)
        sid = int(scope_id)
        if sid not in diag.suspended_scopes:
            diag.suspended_scopes.add(sid)
            self.stats["tier3_suspensions"] += 1

    def is_suspended_in_scope(self, item_key: str, scope_id: int) -> bool:
        if self.assume_invariant:
            return False
        diag = self.diagrams.get(item_key)
        if diag is None:
            return False
        return int(scope_id) in diag.suspended_scopes

    def needs_local_verification(self, item_key: str, scope_id: int, loci_to_check: tuple[str, ...] = ()) -> list[str]:
        """Return list of loci requiring Tier-1/Tier-2 local verification in `scope_id`."""
        if self.assume_invariant or self.is_suspended_in_scope(item_key, scope_id):
            return []
        diag = self.diagrams.get(item_key)
        if diag is None:
            return []
        check = loci_to_check if loci_to_check else ALL_LOCI
        needed: list[str] = []
        sid = int(scope_id)
        for loc in check:
            rec = diag.loci.get(loc)
            if rec is None:
                continue
            obs = rec.per_scope.get(sid)
            if rec.state == "HETEROGENEOUS":
                if obs is None or (not obs.verified_local) or obs.surprise_revoked:
                    needed.append(loc)
                elif loc == LOCUS_PRIOR_P0 and self.locus_entropy_bits(item_key, loc, sid) > 0.35:
                    needed.append(loc)
            elif rec.state == "UNKNOWN":
                if obs is None or not obs.verified_local:
                    needed.append(loc)
        return needed

    def dump_readable(self) -> dict[str, Any]:
        return {
            "assume_invariant": bool(self.assume_invariant),
            "stats": dict(self.stats),
            "global_loci": {k: v.state for k, v in sorted(self.global_loci.items())},
            "diagrams": {
                k: {
                    "loci": {lk: lv.state for lk, lv in sorted(d.loci.items()) if lv.per_scope or lv.state != "UNKNOWN"},
                    "suspended_scopes": sorted(d.suspended_scopes),
                    "scope_probe_counts": dict(sorted(d.scope_probe_counts.items())),
                }
                for k, d in sorted(self.diagrams.items())
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "assume_invariant": bool(self.assume_invariant),
            "diagrams": {k: v.to_dict() for k, v in sorted(self.diagrams.items())},
            "global_loci": {k: v.to_dict() for k, v in sorted(self.global_loci.items())},
            "stats": dict(self.stats),
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.assume_invariant = bool(d.get("assume_invariant", self.assume_invariant))
        self.diagrams = {str(k): SelectionDiagramSpec.from_dict(v) for k, v in d.get("diagrams", {}).items()}
        self.global_loci = {loc: LocusRecord(locus=loc) for loc in ALL_LOCI}
        for k, v in d.get("global_loci", {}).items():
            self.global_loci[str(k)] = LocusRecord.from_dict(v)
        self.stats = {k: int(v) for k, v in d.get("stats", self.stats).items()}
