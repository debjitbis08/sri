"""Mechanism `V2` — Hidden State-Variable / Causal-Mode Invention (`latent_state_inventor.py`).

Implements §2.4 of `docs/phase-i1-design.md` (Littman, Sutton & Singh 2001 PSRs; McCallum 1996 U-Tree):
  - Triggers ONLY when an operator mode has persistent bimodal outcomes (`n_pos >= 3`, `n_neg >= 3`,
    `L_BCE > 0.35`) AND `V1` (`ConceptInventor`) fails to resolve the split (`max_P DeltaMDL < 1.0 nat`).
  - Operational PSR / U-Tree hypothesis search over bounded ephemeral episode trajectories (`<= 32` eps):
      1. `SetterSplit`: remote or prior causal enabler action `a_set` (monotone `count >= 1` OR
         parity `count % 2 == 1`) splitting success probability (`p_on >= 0.80` vs `p_off <= 0.20`)
         with exact Beta-Binomial log-Bayes-factor `ln BF_10 > 3.0`.
      2. `DiagnosticTestSplit`: 1-step PSR core test `a_diag(v)` (or failed attempt of `m(v)` itself!)
         predicting repeated outcomes of `m(v)` and/or partner repair operator `a_repair(v)` flipping
         `0 -> 1` within the same episode (`ln BF_10 > 3.0`).
  - Maintains exact per-episode Bayes belief filter `b_t(z^lat_k(e) = 1) in [0, 1]` via
    transition model `T_k(b, a)` and observation likelihood `O_k(o | z, a)`.
  - Lifts discovered structures into `LatentCausalMotif`s so a single aliased failure in a new
    domain immediately activates candidate `LatentVarSpec` hypotheses against unexplored
    `STATE_TOGGLE` / `REMOTE_MUTATOR` operators (`1-2` episodes vs. cold start).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Literal

from src.general_core.types import ActionCall
from .concept_inventor import PRECOND_BCE_TRIGGER, V1_FAILED_MAX_MDL_NATS
from .role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_ATTACH_DEL,
    OP_ROLE_EGO_TURN,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    OP_ROLE_UNKNOWN,
    RoleAligner,
    StreamSymbolTable,
)
from .substrate import BeliefSlotState, MAX_LATENT_SLOTS, OperatorSlot, PhaseISubstrate

LOG_BF_THRESHOLD = 3.0


def beta_binomial_log_bf10(k1: int, n1: int, k0: int, n0: int) -> float:
    """Exact Beta(1, 1)-Binomial log-Bayes-factor `ln P(D | H1_split) - ln P(D | H0_pooled)`."""
    if n1 <= 0 or n0 <= 0:
        return -10.0

    def _log_beta(a: int, b: int) -> float:
        return math.lgamma(float(a)) + math.lgamma(float(b)) - math.lgamma(float(a + b))

    kt = k1 + k0
    nt = n1 + n0
    log_p_h0 = _log_beta(1 + kt, 1 + (nt - kt))
    log_p_h1 = _log_beta(1 + k1, 1 + (n1 - k1)) + _log_beta(1 + k0, 1 + (n0 - k0))
    return float(log_p_h1 - log_p_h0)


@dataclass
class LatentVarSpec:
    """Invented hidden state variable `z^lat_k` bound to a stream scope."""

    lat_slot: int
    scope_id: int
    kind: Literal["setter", "diagnostic_repair"]
    name: str
    gated_local_act: int
    gated_slot_id: int
    gated_target_sig: tuple[tuple[int, int], ...] | None  # optional entity sig of gated target
    entity_scoped: bool  # False -> episode-global (e=-1); True -> per-entity e
    prior_p0: float
    setter_local_act: int = -1
    setter_target_sig: tuple[tuple[int, int], ...] | None = None
    is_parity: bool = False
    diag_local_act: int = -1  # may equal gated_local_act (self-test!) or explicit inspect action
    repair_local_act: int = -1
    obs_lik_given_1: float = 0.95
    obs_lik_given_0: float = 0.05
    log_bf: float = 0.0
    provisional: bool = False  # True when motif-activated before full BF confirmation

    def to_dict(self) -> dict[str, Any]:
        return {
            "lat_slot": int(self.lat_slot),
            "scope_id": int(self.scope_id),
            "kind": self.kind,
            "name": self.name,
            "gated_local_act": int(self.gated_local_act),
            "gated_slot_id": int(self.gated_slot_id),
            "gated_target_sig": [list(p) for p in self.gated_target_sig] if self.gated_target_sig is not None else None,
            "entity_scoped": bool(self.entity_scoped),
            "prior_p0": round(float(self.prior_p0), 4),
            "setter_local_act": int(self.setter_local_act),
            "setter_target_sig": [list(p) for p in self.setter_target_sig] if self.setter_target_sig is not None else None,
            "is_parity": bool(self.is_parity),
            "diag_local_act": int(self.diag_local_act),
            "repair_local_act": int(self.repair_local_act),
            "obs_lik_given_1": round(float(self.obs_lik_given_1), 4),
            "obs_lik_given_0": round(float(self.obs_lik_given_0), 4),
            "log_bf": round(float(self.log_bf), 4),
            "provisional": bool(self.provisional),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LatentVarSpec":
        gts = d.get("gated_target_sig")
        sts = d.get("setter_target_sig")
        return cls(
            lat_slot=int(d["lat_slot"]),
            scope_id=int(d["scope_id"]),
            kind=d["kind"],
            name=str(d["name"]),
            gated_local_act=int(d["gated_local_act"]),
            gated_slot_id=int(d["gated_slot_id"]),
            gated_target_sig=tuple((int(p[0]), int(p[1])) for p in gts) if gts is not None else None,
            entity_scoped=bool(d["entity_scoped"]),
            prior_p0=float(d["prior_p0"]),
            setter_local_act=int(d.get("setter_local_act", -1)),
            setter_target_sig=tuple((int(p[0]), int(p[1])) for p in sts) if sts is not None else None,
            is_parity=bool(d.get("is_parity", False)),
            diag_local_act=int(d.get("diag_local_act", -1)),
            repair_local_act=int(d.get("repair_local_act", -1)),
            obs_lik_given_1=float(d.get("obs_lik_given_1", 0.95)),
            obs_lik_given_0=float(d.get("obs_lik_given_0", 0.05)),
            log_bf=float(d.get("log_bf", 0.0)),
            provisional=bool(d.get("provisional", False)),
        )


@dataclass(frozen=True)
class LatentCausalMotif:
    """Cross-domain lifted latent causal template saved when `V2` discovers a latent variable."""

    kind: Literal["setter", "diagnostic_repair"]
    setter_op_role: str
    setter_target_role: str
    gated_op_role: str
    is_parity_toggle: bool
    prior_p0: float
    origin_scope: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "setter_op_role": self.setter_op_role,
            "setter_target_role": self.setter_target_role,
            "gated_op_role": self.gated_op_role,
            "is_parity_toggle": bool(self.is_parity_toggle),
            "prior_p0": round(float(self.prior_p0), 4),
            "origin_scope": int(self.origin_scope),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LatentCausalMotif":
        return cls(
            kind=d["kind"],
            setter_op_role=str(d["setter_op_role"]),
            setter_target_role=str(d["setter_target_role"]),
            gated_op_role=str(d["gated_op_role"]),
            is_parity_toggle=bool(d["is_parity_toggle"]),
            prior_p0=float(d["prior_p0"]),
            origin_scope=int(d["origin_scope"]),
        )


@dataclass
class _EpisodeStepRecord:
    local_act: int
    raw_act: int
    target_ent: int | None
    target_sig: tuple[tuple[int, int], ...] | None
    w_change: float
    reward: float
    assigned_mode: int
    # Observable precondition status at step time
    active_preds_on_pair: frozenset[int]
    disc_changed: bool


class LatentStateInventor:
    """Mechanism `V2` — Operational PSR / U-Tree hidden state-variable inventor & Bayes filter."""

    def __init__(self, *, enabled: bool = True, max_latent_vars: int = MAX_LATENT_SLOTS) -> None:
        self.enabled = bool(enabled)
        self.max_latent_vars = int(max_latent_vars)
        self.specs: dict[int, LatentVarSpec] = {}  # lat_slot -> LatentVarSpec
        self.motifs: list[LatentCausalMotif] = []

        # Live episodic belief dictionary: (lat_slot, ent_id_or_-1) -> P(z=1)
        self.beliefs: dict[tuple[int, int], float] = {}

        # Ephemeral RAM trajectory buffer (`<= 32` recent episodes per scope, 0 B disk!)
        self._ep_trajectories: dict[int, deque[list[_EpisodeStepRecord]]] = {}
        self._cur_ep_scope: int = -1
        self._cur_ep_steps: list[_EpisodeStepRecord] = []

        # Track per-scope aliased failures & refuted repair/setter hypotheses
        self._scope_aliased_failures: dict[tuple[int, int], list[tuple[int | None, tuple[tuple[int, int], ...] | None]]] = {}
        self._tried_motif_setters: dict[tuple[int, int], set[tuple[int, tuple[tuple[int, int], ...] | None]]] = {}
        self._refuted_repairs: dict[tuple[int, int], set[int]] = {}
        self._ep_repaired_ents: dict[tuple[int, int], int] = {}  # (ls, ent) -> step index when repair ran
        self._scope_diag_acts: dict[int, set[int]] = {}  # scope_id -> local_acts yielding non-terminal diagnostic ping (0 < r < 0.5)

        self.stats: dict[str, int] = {
            "audits": 0,
            "minted_setter": 0,
            "minted_diagnostic": 0,
            "motif_activations": 0,
            "bayes_updates": 0,
        }

    def episode_reset(self) -> None:
        if self._cur_ep_steps and self._cur_ep_scope >= 0:
            buf = self._ep_trajectories.setdefault(self._cur_ep_scope, deque(maxlen=32))
            buf.append(list(self._cur_ep_steps))
        self._cur_ep_steps.clear()
        self._cur_ep_scope = -1
        self.beliefs.clear()
        self._ep_repaired_ents.clear()

    def init_episode_beliefs(self, slot_state: BeliefSlotState, scope: StreamSymbolTable) -> dict[tuple[int, int], float]:
        if not self.enabled:
            return {}
        for ls, spec in self.specs.items():
            if spec.scope_id != scope.scope_id:
                continue
            if not spec.entity_scoped:
                if (ls, -1) not in self.beliefs:
                    self.beliefs[(ls, -1)] = float(spec.prior_p0)
            else:
                focal_set = set(slot_state.focal_entities)
                for e in slot_state.entities:
                    if e in focal_set:
                        continue
                    if (ls, e) not in self.beliefs:
                        self.beliefs[(ls, e)] = float(spec.prior_p0)
        return dict(self.beliefs)

    def _next_slot(self) -> int:
        for i in range(self.max_latent_vars):
            if i not in self.specs:
                return i
        return -1

    def active_specs_for_scope(self, scope_id: int) -> list[LatentVarSpec]:
        return [sp for sp in self.specs.values() if sp.scope_id == scope_id]

    def record_step_and_filter(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        next_slot: BeliefSlotState,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        *,
        w_change: float,
        reward: float,
        assigned_mode: int,
        disc_changed: bool,
    ) -> dict[tuple[int, int], float]:
        """Record step in ephemeral RAM trajectory and apply exact Bayes belief filter."""
        if not self.enabled:
            return {}
        self.init_episode_beliefs(prev_slot, scope)
        la = scope.act_to_local.get(int(action.act_id), -1)
        u, v = substrate.resolve_uv_for_action(prev_slot, scope, action)
        v_sig = substrate.entity_local_sig(prev_slot, scope, v) if v is not None else None
        vt = u if v is None else v
        ap_pair = frozenset(ps for eu, ps, ev in prev_slot.active_predicates if eu == u and (ev == vt or ev == -1))

        rec = _EpisodeStepRecord(
            local_act=la,
            raw_act=int(action.act_id),
            target_ent=v,
            target_sig=v_sig,
            w_change=float(w_change),
            reward=float(reward),
            assigned_mode=int(assigned_mode),
            active_preds_on_pair=ap_pair,
            disc_changed=bool(disc_changed),
        )
        self._cur_ep_scope = scope.scope_id
        self._cur_ep_steps.append(rec)

        # Detect non-terminal 1-step PSR diagnostic probe pings (0 < reward < 0.5, w_change == 0)
        if 1e-6 < reward < 0.5 and w_change < 0.5 and la >= 0:
            self._scope_diag_acts.setdefault(scope.scope_id, set()).add(la)
            # Upgrade any active diagnostic_repair spec in this scope to use the non-destructive diag_act!
            for _ls_u, sp_u in self.specs.items():
                if sp_u.scope_id == scope.scope_id and sp_u.kind == "diagnostic_repair":
                    if sp_u.diag_local_act == sp_u.gated_local_act and sp_u.repair_local_act != la:
                        sp_u.diag_local_act = la

        # Apply T_k(b, a) and O_k(o | z, a) for all active specs in this scope
        v_sig_set = set(v_sig) if v_sig is not None else set()
        for ls, spec in list(self.specs.items()):
            if spec.scope_id != scope.scope_id:
                continue
            key_ent = -1 if not spec.entity_scoped else (v if v is not None else -1)
            if spec.entity_scoped and key_ent < 0:
                continue
            b = self.beliefs.get((ls, key_ent), spec.prior_p0)

            # 1. Transition update T_k(b, a) (subset-sig matching handles episode-varying tags!)
            if spec.kind == "setter" and la == spec.setter_local_act:
                sig_ok = (spec.setter_target_sig is None) or set(spec.setter_target_sig).issubset(v_sig_set)
                if sig_ok:
                    if spec.is_parity:
                        b = 1.0 - b
                    else:
                        b = 0.98
                    self.beliefs[(ls, key_ent)] = b
                    self.stats["bayes_updates"] += 1
                    continue

            if spec.kind == "diagnostic_repair" and la == spec.repair_local_act:
                if (not spec.entity_scoped) or (v is not None):
                    self.beliefs[(ls, key_ent)] = 0.98
                    self._ep_repaired_ents[(ls, key_ent)] = len(self._cur_ep_steps)
                    self.stats["bayes_updates"] += 1
                    continue

            # 2. Observation update O_k(o | z, a)
            is_diag = (la == spec.diag_local_act) or (la == spec.gated_local_act)
            if is_diag:
                sig_ok = (spec.gated_target_sig is None) or set(spec.gated_target_sig).issubset(v_sig_set)
                if not sig_ok:
                    continue
                # Check if gated mode's V1 predicates held (so failure isn't due to missing key/clearance!)
                mode_obj = substrate.slots.get(spec.gated_slot_id)
                v1_ok = True
                if mode_obj is not None and mode_obj.required_pred_slots:
                    for req_ps in mode_obj.required_pred_slots:
                        if req_ps not in ap_pair:
                            v1_ok = False
                            break
                # Also guard spatial coupled-push refutation even BEFORE gated_slot_id is learned:
                # if pushing a repaired crate failed because the cell behind `v` is occupied by a wall/crate
                # or grid boundary, do NOT falsely refute the repair operator!
                if (
                    v1_ok
                    and spec.kind == "diagnostic_repair"
                    and la == spec.gated_local_act
                    and v is not None
                    and prev_slot.coord_fibers
                    and (mode_obj is None or mode_obj.effect_kind == "translation")
                ):
                    cf0 = prev_slot.coord_fibers[0]
                    up = prev_slot.z_mean.get(u, {}).get(cf0)
                    vp = prev_slot.z_mean.get(v, {}).get(cf0)
                    if up is not None and vp is not None and len(up) == len(vp):
                        diff = vp - up
                        if abs(float(sum(abs(x) for x in diff)) - 1.0) <= 0.35:
                            behind = vp + diff
                            bi = tuple(int(round(float(x))) for x in behind)
                            if bi in substrate.blocked_empty_cells.get(scope.scope_id, set()):
                                v1_ok = False
                            else:
                                for w_e in prev_slot.entities:
                                    if w_e == u or w_e == v or prev_slot.pres.get(w_e, {}).get(cf0, 0.0) < 0.5:
                                        continue
                                    wp = prev_slot.z_mean.get(w_e, {}).get(cf0)
                                    if wp is not None and len(wp) == len(behind):
                                        if float(sum(abs(wp[k] - behind[k]) for k in range(len(behind)))) < 0.45:
                                            v1_ok = False
                                            break
                if not v1_ok and la == spec.gated_local_act:
                    continue

                obs = 1 if (w_change > 0.5 or reward > 0.0) else 0
                if obs == 1:
                    num = spec.obs_lik_given_1 * b
                    den = num + spec.obs_lik_given_0 * (1.0 - b)
                else:
                    num = (1.0 - spec.obs_lik_given_1) * b
                    den = num + (1.0 - spec.obs_lik_given_0) * (1.0 - b)
                b_new = max(0.01, min(0.99, num / max(1e-8, den)))
                self.beliefs[(ls, key_ent)] = b_new
                self.stats["bayes_updates"] += 1

                # Refutation / confirmation check for diagnostic_repair:
                # Works on BOTH gated_local_act AND non-destructive diag_local_act (0 jams needed!).
                if spec.kind == "diagnostic_repair" and (ls, key_ent) in self._ep_repaired_ents:
                    if obs == 0:
                        self._refuted_repairs.setdefault((scope.scope_id, spec.gated_local_act), set()).add(spec.repair_local_act)
                        self._tried_motif_setters.setdefault((scope.scope_id, spec.gated_local_act), set()).add(
                            (spec.repair_local_act, spec.setter_target_sig)
                        )
                        del self.specs[ls]
                        for sl_o in substrate.slots.values():
                            if ls in sl_o.required_lat_slots:
                                sl_o.required_lat_slots.remove(ls)
                        for k_b in [k for k in self.beliefs if k[0] == ls]:
                            del self.beliefs[k_b]
                        break
                    elif obs == 1 and spec.provisional:
                        spec.provisional = False
                        spec.log_bf = max(spec.log_bf, 3.5)
                # If a provisional motif-activated setter succeeded when b was high, confirm it!
                elif spec.provisional and la == spec.gated_local_act:
                    if obs == 1 and b >= 0.75:
                        spec.provisional = False
                        spec.log_bf = max(spec.log_bf, 3.5)
                    elif obs == 0 and b >= 0.75:
                        # For a provisional `setter` before `gated_slot` is even learned, only refute if
                        # a V1 witness precondition actually held (not when attempting to open without a key!).
                        if spec.kind == "setter" and mode_obj is None and not ap_pair:
                            continue
                        self._tried_motif_setters.setdefault((scope.scope_id, spec.gated_local_act), set()).add(
                            (spec.setter_local_act if spec.kind == "setter" else spec.repair_local_act, spec.setter_target_sig)
                        )
                        del self.specs[ls]
                        for sl_o in substrate.slots.values():
                            if ls in sl_o.required_lat_slots:
                                sl_o.required_lat_slots.remove(ls)
                        for k_b in [k for k in self.beliefs if k[0] == ls]:
                            del self.beliefs[k_b]
                        break

        return dict(self.beliefs)

    def _class_sig(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        eid: int,
        *,
        exclude_attrs: set[int] | None = None,
    ) -> tuple[tuple[int, int], ...]:
        """Invariant entity class signature (excluding mutable state attrs & witness-varying tag attrs)."""
        excl = set(exclude_attrs or ())
        excl.update(substrate.role_aligner.get_mutable_attrs(scope))
        full = substrate.entity_local_sig(slot_state, scope, eid)
        filt = tuple((la, lv) for la, lv in full if la not in excl)
        return filt if filt else full

    def maybe_activate_motif_on_aliased_failure(
        self,
        slot_state: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        *,
        w_change: float,
        witness_attr_locals: set[int] | None = None,
    ) -> LatentVarSpec | None:
        """Cross-domain `LatentCausalMotif` fast-activation (§2.4.3).

        When a previously learned `LatentCausalMotif` exists and an action in a new domain
        suffers an aliased failure (all required `V1` predicates already hold, yet `w_change == 0`),
        immediately instantiate a provisional `LatentVarSpec` targeting candidate setter/repair
        operators in the new scope!
        """
        if not self.enabled or not self.motifs or w_change > 0.5:
            return None
        la = scope.act_to_local.get(int(action.act_id), -1)
        if la < 0:
            return None
        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == la:
                return None

        u, v = substrate.resolve_uv_for_action(slot_state, scope, action)
        if v is None:
            return None
        v_sig = self._class_sig(slot_state, scope, substrate, v, exclude_attrs=witness_attr_locals)
        ap_pair = frozenset(ps for eu, ps, ev in slot_state.active_predicates if eu == u and (ev == v or ev == -1))

        modes = substrate.active_modes_for_action(scope, action.act_id)
        # Pick the mode that actually interacts with `v` (never free-space focal-only walking!)
        gated_mode = None
        for m in modes:
            if m.effect_kind == "translation" and len(m.translation_roles) >= 2:
                gated_mode = m
                break
        if gated_mode is None:
            for m in modes:
                if not (m.effect_kind == "translation" and m.translation_roles == ("focal",)):
                    gated_mode = m
                    break
        gated_slot_id = gated_mode.slot_id if gated_mode is not None else -1
        if gated_mode is not None and gated_mode.required_pred_slots:
            if not all(ps in ap_pair for ps in gated_mode.required_pred_slots):
                return None

        op_role = substrate.role_aligner.get_op_role_name(scope, action.act_id)
        tried = self._tried_motif_setters.get((scope.scope_id, la), set())
        refuted_reps = self._refuted_repairs.get((scope.scope_id, la), set())
        focal_set = set(slot_state.focal_entities)
        cf0 = slot_state.coord_fibers[0] if slot_state.coord_fibers else -1
        goal_ents = {g.src for g in slot_state.raw_state.goal if g.src >= 0}

        # Exclude entity classes already known to be pickupable (ATTACH_ADD targets) from remote setters.
        # Identify varying tag attributes (STATIC_TAG attrs with >= 3 distinct values, e.g. color/tag)
        # so ALL items of a pickupable class (matching AND distractor keys!) collapse to the same class sig!
        excl_tag_attrs: set[int] = set(witness_attr_locals or ())
        excl_tag_attrs.update(substrate.role_aligner.get_mutable_attrs(scope))
        for st_la in substrate.role_aligner.get_static_tag_attrs(scope):
            if st_la in excl_tag_attrs:
                continue
            # Exclude static tags that vary across entities sharing another non-excluded static attr (e.g. color vs kind)
            if len(scope.attr_vals_seen.get(st_la, set())) >= 3:
                # Only exclude if another non-excluded static attr exists to identify the entity class
                other_static = [
                    a for a in substrate.role_aligner.get_static_tag_attrs(scope)
                    if a != st_la and a not in excl_tag_attrs
                ]
                if other_static:
                    # Check whether entities sharing `other_static` take multiple values of `st_la`
                    vals_by_other: dict[tuple[int, int], set[int]] = {}
                    raw_st = scope.raw_attr_for_local(st_la)
                    for e_c in slot_state.entities:
                        if e_c in focal_set:
                            continue
                        sv = slot_state.disc.get(e_c, {}).get(raw_st) if raw_st is not None else None
                        if sv is None:
                            continue
                        for oa in other_static:
                            raw_oa = scope.raw_attr_for_local(oa)
                            ov = slot_state.disc.get(e_c, {}).get(raw_oa) if raw_oa is not None else None
                            if ov is not None:
                                vals_by_other.setdefault((oa, ov), set()).add(sv)
                    if any(len(vs) >= 2 for vs in vals_by_other.values()):
                        excl_tag_attrs.add(st_la)

        attach_sigs: set[tuple[tuple[int, int], ...]] = set()
        for sl in substrate.slots.values():
            if sl.scope_id == scope.scope_id and sl.effect_kind == "struct_edge" and (sl.pres_change < 0 or sl.add_rels_local):
                for psg in sl.pos_target_sigs:
                    filt = tuple((a, val) for a, val in psg if a not in excl_tag_attrs)
                    attach_sigs.add(filt if filt else psg)

        v_sig = self._class_sig(slot_state, scope, substrate, v, exclude_attrs=excl_tag_attrs)

        for motif in self.motifs:
            if motif.origin_scope == scope.scope_id:
                continue

            if motif.kind == "setter":
                if not ap_pair:
                    continue
                if v not in goal_ents and gated_mode is None:
                    continue
                if op_role not in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN):
                    continue
                sig_counts: dict[tuple[tuple[int, int], ...], int] = {}
                for e in slot_state.entities:
                    if e in focal_set or e == v:
                        continue
                    if cf0 >= 0 and slot_state.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                        continue
                    esig = self._class_sig(slot_state, scope, substrate, e, exclude_attrs=excl_tag_attrs)
                    if esig in attach_sigs or esig == v_sig:
                        continue
                    sig_counts[esig] = sig_counts.get(esig, 0) + 1
                cand_sigs = [
                    esig for esig, cnt in sorted(sig_counts.items(), key=lambda kv: (kv[1], kv[0]))
                    if cnt <= 2
                ]
                cand_acts = []
                for raw_a in sorted(scope.raw_act_ids):
                    loc_a = scope.act_to_local.get(raw_a, -1)
                    if loc_a < 0:
                        continue
                    rname = substrate.role_aligner.get_op_role_name(scope, raw_a)
                    if rname in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN) or loc_a == la:
                        cand_acts.append(loc_a)
                # Prefer `la` itself if it's an interact/toggle action, then other toggle/unknown acts
                cand_acts.sort(key=lambda a: (0 if a == la else 1, a))

                for c_act in cand_acts:
                    for c_sig in cand_sigs:
                        if (c_act, c_sig) in tried:
                            continue
                        return self._install_provisional_spec(
                            scope=scope,
                            substrate=substrate,
                            motif=motif,
                            gated_local_act=la,
                            gated_slot_id=gated_slot_id,
                            gated_target_sig=v_sig,
                            setter_local_act=c_act,
                            setter_target_sig=c_sig,
                            repair_local_act=-1,
                            entity_scoped=False,
                            v_ent=v,
                        )

            elif motif.kind == "diagnostic_repair":
                # A diagnostic/repair hidden property (anchored/magnetized/locked) transfers to an
                # established world-changing operator (`gated_mode is not None` with `n_pos >= 1` or
                # `op_role` in TRANS_SINGLE/TRANS_COUPLED/STATE_TOGGLE) failing on a goal/pushable entity!
                if v not in goal_ents and gated_mode is None:
                    continue
                if gated_mode is None and op_role not in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED, OP_ROLE_STATE_TOGGLE):
                    continue
                # If spatial translation push, verify the antipodal cell behind `v` is actually clear (not a wall!)
                if cf0 >= 0 and op_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED):
                    focal = slot_state.focal_entities[0] if slot_state.focal_entities else -1
                    vpos = slot_state.z_mean.get(v, {}).get(cf0)
                    fpos = slot_state.z_mean.get(focal, {}).get(cf0) if focal >= 0 else None
                    if vpos is not None and fpos is not None and len(vpos) >= 2:
                        dx = int(round(float(vpos[0] - fpos[0])))
                        dy = int(round(float(vpos[1] - fpos[1])))
                        if abs(dx) + abs(dy) == 1:
                            bx, by = int(round(float(vpos[0]))) + dx, int(round(float(vpos[1]))) + dy
                            behind_occ = False
                            for oe in slot_state.entities:
                                if oe == v or oe == focal or slot_state.pres.get(oe, {}).get(cf0, 0.0) < 0.5:
                                    continue
                                opos = slot_state.z_mean.get(oe, {}).get(cf0)
                                if opos is not None and int(round(float(opos[0]))) == bx and int(round(float(opos[1]))) == by:
                                    behind_occ = True
                                    break
                            if behind_occ or (bx, by) in substrate.blocked_empty_cells.get(scope.scope_id, set()):
                                continue
                diag_acts_sc = self._scope_diag_acts.get(scope.scope_id, set())
                diag_choice = next(iter(sorted(diag_acts_sc)), la)
                for raw_a in sorted(scope.raw_act_ids):
                    loc_a = scope.act_to_local.get(raw_a, -1)
                    if loc_a < 0 or loc_a == la or loc_a in refuted_reps or loc_a in diag_acts_sc:
                        continue
                    rname = substrate.role_aligner.get_op_role_name(scope, raw_a)
                    if rname in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN):
                        if (loc_a, v_sig) in tried:
                            continue
                        spec_new = self._install_provisional_spec(
                            scope=scope,
                            substrate=substrate,
                            motif=motif,
                            gated_local_act=la,
                            gated_slot_id=gated_slot_id,
                            gated_target_sig=v_sig,
                            setter_local_act=-1,
                            setter_target_sig=v_sig,
                            repair_local_act=loc_a,
                            entity_scoped=True,
                            v_ent=v,
                        )
                        if spec_new is not None and diag_choice != la:
                            spec_new.diag_local_act = diag_choice
                        return spec_new
        return None

    def maybe_activate_motif_on_diag_zero(
        self,
        slot_state: BeliefSlotState,
        action: ActionCall,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        *,
        reward: float,
        w_change: float,
    ) -> LatentVarSpec | None:
        """Activate a transferred `diagnostic_repair` motif immediately on a zero PSR probe ping!

        When a non-destructive diagnostic probe (`_scope_diag_acts`) returns `0.0` on a goal entity `v`,
        we already know `z^lat(v) = 0` BEFORE ever risking a destructive/jamming attempt on `v`!
        """
        if not self.enabled or not self.motifs or w_change > 0.5 or reward > 1e-6:
            return None
        la = scope.act_to_local.get(int(action.act_id), -1)
        diag_acts_sc = self._scope_diag_acts.get(scope.scope_id, set())
        if la < 0 or la not in diag_acts_sc:
            return None
        u, v = substrate.resolve_uv_for_action(slot_state, scope, action)
        if v is None:
            return None
        goal_ents = {g.src for g in slot_state.raw_state.goal if g.src >= 0}
        if v not in goal_ents:
            return None
        # Check if a diagnostic_repair spec already exists in this scope
        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.kind == "diagnostic_repair":
                return None

        # Find the gated operator (coupled push / translation / toggle) in this scope
        gated_la = -1
        gated_slot_id = -1
        for m in substrate.slots.values():
            if m.scope_id == scope.scope_id and m.kind == "operator":
                if m.effect_kind == "translation" and len(m.translation_roles) >= 2:
                    gated_la = m.local_act
                    gated_slot_id = m.slot_id
                    break
        if gated_la < 0:
            for raw_a in sorted(scope.raw_act_ids):
                rname = substrate.role_aligner.get_op_role_name(scope, raw_a)
                if rname in (OP_ROLE_TRANS_COUPLED, OP_ROLE_TRANS_SINGLE, OP_ROLE_STATE_TOGGLE):
                    gated_la = scope.act_to_local.get(raw_a, -1)
                    break
        if gated_la < 0:
            return None

        v_sig = self._class_sig(slot_state, scope, substrate, v)
        tried = self._tried_motif_setters.get((scope.scope_id, gated_la), set())
        refuted_reps = self._refuted_repairs.get((scope.scope_id, gated_la), set())
        for motif in self.motifs:
            if motif.origin_scope == scope.scope_id or motif.kind != "diagnostic_repair":
                continue
            for raw_a in sorted(scope.raw_act_ids):
                loc_a = scope.act_to_local.get(raw_a, -1)
                if loc_a < 0 or loc_a == gated_la or loc_a in diag_acts_sc or loc_a in refuted_reps:
                    continue
                rname = substrate.role_aligner.get_op_role_name(scope, raw_a)
                if rname in (OP_ROLE_STATE_TOGGLE, OP_ROLE_REMOTE_MUTATOR, OP_ROLE_UNKNOWN):
                    if (loc_a, v_sig) in tried:
                        continue
                    sp_new = self._install_provisional_spec(
                        scope=scope,
                        substrate=substrate,
                        motif=motif,
                        gated_local_act=gated_la,
                        gated_slot_id=gated_slot_id,
                        gated_target_sig=v_sig,
                        setter_local_act=-1,
                        setter_target_sig=v_sig,
                        repair_local_act=loc_a,
                        entity_scoped=True,
                        v_ent=v,
                    )
                    if sp_new is not None:
                        sp_new.diag_local_act = la
                    return sp_new
        return None

    def _install_provisional_spec(
        self,
        *,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        motif: LatentCausalMotif,
        gated_local_act: int,
        gated_slot_id: int,
        gated_target_sig: tuple[tuple[int, int], ...] | None,
        setter_local_act: int,
        setter_target_sig: tuple[tuple[int, int], ...] | None,
        repair_local_act: int,
        entity_scoped: bool,
        v_ent: int,
    ) -> LatentVarSpec | None:
        # Reuse existing provisional slot for this (scope, gated_local_act) if present
        reuse_ls = -1
        for ls, sp in self.specs.items():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == gated_local_act and sp.provisional:
                reuse_ls = ls
                break
        ls = reuse_ls if reuse_ls >= 0 else self._next_slot()
        if ls < 0:
            return None
        name = (
            f"LatentMotif_Setter(act={setter_local_act}->gate={gated_local_act})"
            if motif.kind == "setter"
            else f"LatentMotif_Repair(rep={repair_local_act}->gate={gated_local_act})"
        )
        spec = LatentVarSpec(
            lat_slot=ls,
            scope_id=scope.scope_id,
            kind=motif.kind,
            name=name,
            gated_local_act=gated_local_act,
            gated_slot_id=gated_slot_id,
            gated_target_sig=gated_target_sig,
            entity_scoped=entity_scoped,
            prior_p0=motif.prior_p0,
            setter_local_act=setter_local_act,
            setter_target_sig=setter_target_sig,
            is_parity=motif.is_parity_toggle,
            diag_local_act=gated_local_act,
            repair_local_act=repair_local_act,
            log_bf=0.0,
            provisional=True,
        )
        self.specs[ls] = spec
        # Because we just observed an aliased failure, immediately set current belief low!
        key_e = v_ent if entity_scoped else -1
        self.beliefs[(ls, key_e)] = 0.05
        if gated_slot_id in substrate.slots and ls not in substrate.slots[gated_slot_id].required_lat_slots:
            substrate.slots[gated_slot_id].required_lat_slots.append(ls)
        self.stats["motif_activations"] += 1
        return spec

    def audit_aliased_mode(
        self,
        mode: OperatorSlot,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        *,
        v1_max_delta_mdl: float,
        current_bce: float,
        witness_attr_locals: set[int] | None = None,
    ) -> LatentVarSpec | None:
        """Run operational PSR / U-Tree hypothesis search when `V1` fails (`max_DeltaMDL < 1.0`)."""
        if not self.enabled:
            return None
        if current_bce <= PRECOND_BCE_TRIGGER or v1_max_delta_mdl >= V1_FAILED_MAX_MDL_NATS:
            return None

        # Never invent hidden latent state variables for pure 1-entity focal locomotion or ego-turns
        # (hitting a wall -> turning -> moving is 2D spatial geometry, not a hidden latent variable!).
        if mode.effect_kind == "translation" and mode.translation_roles == ("focal",):
            return None
        if mode.effect_kind == "disc_overwrite" and mode.target_role == "focal":
            return None

        # Skip if a confirmed LatentVarSpec already gates this mode
        for sp in self.specs.values():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == mode.local_act and not sp.provisional:
                return None

        self.stats["audits"] += 1

        # Collect trajectories for this scope (including current in-progress episode)
        trajs = list(self._ep_trajectories.get(scope.scope_id, ()))
        if self._cur_ep_scope == scope.scope_id and self._cur_ep_steps:
            trajs.append(list(self._cur_ep_steps))
        if not trajs:
            return None

        la_gated = mode.local_act
        req_preds = set(mode.required_pred_slots)

        # Gather all attempts of `la_gated` (where already-known V1 preds held!)
        attempts: list[tuple[int, int, _EpisodeStepRecord, list[_EpisodeStepRecord]]] = []
        for ep_i, ep in enumerate(trajs):
            for t_i, rec in enumerate(ep):
                if rec.local_act != la_gated:
                    continue
                if req_preds and not req_preds.issubset(rec.active_preds_on_pair):
                    continue
                attempts.append((ep_i, t_i, rec, ep[:t_i]))

        n_pos = sum(1 for _, _, r, _ in attempts if r.w_change > 0.5)
        n_neg = sum(1 for _, _, r, _ in attempts if r.w_change <= 0.5)
        if n_pos < 3 or n_neg < 3:
            return None

        # Dominant target signature among positive attempts
        pos_sigs = [r.target_sig for _, _, r, _ in attempts if r.w_change > 0.5 and r.target_sig is not None]
        gated_sig = max(set(pos_sigs), key=pos_sigs.count) if pos_sigs else None

        # Compute invariant entity-class signatures (excluding mutable state attrs, bound witness tag attrs,
        # and any static attribute that varies across positive targets of `mode` while another static
        # class attribute stays constant) + background abundance counts.
        excl_cls_attrs: set[int] = set(substrate.role_aligner.get_mutable_attrs(scope))
        excl_cls_attrs.update(witness_attr_locals or ())
        last_slot = substrate.filter._last_slot
        has_last_slot = last_slot is not None and last_slot.scope_id == scope.scope_id
        pos_sigs_all = list(pos_sigs) + list(mode.pos_target_sigs)
        if pos_sigs_all:
            vals_by_attr: dict[int, set[int]] = {}
            for psg in pos_sigs_all:
                for a_k, v_k in psg:
                    if a_k not in excl_cls_attrs:
                        vals_by_attr.setdefault(a_k, set()).add(v_k)
            const_attrs = [a_k for a_k, vs in vals_by_attr.items() if len(vs) == 1]
            if const_attrs:
                for a_k, vs in vals_by_attr.items():
                    if len(vs) >= 2:
                        excl_cls_attrs.add(a_k)

        def _sig_class(
            sig: tuple[tuple[int, int], ...] | None,
        ) -> tuple[tuple[int, int], ...] | None:
            if sig is None:
                return None
            filt = tuple((a, v) for a, v in sig if a not in excl_cls_attrs)
            return filt if filt else sig

        cls_counts: dict[tuple[tuple[int, int], ...], int] = {}
        if has_last_slot:
            focal_set_l = set(last_slot.focal_entities)
            cf0_l = last_slot.coord_fibers[0] if last_slot.coord_fibers else -1
            for e_l in last_slot.entities:
                if e_l in focal_set_l:
                    continue
                if cf0_l >= 0 and last_slot.pres.get(e_l, {}).get(cf0_l, 0.0) < 0.5:
                    continue
                sc_l = _sig_class(substrate.entity_local_sig(last_slot, scope, e_l))
                if sc_l is not None:
                    cls_counts[sc_l] = cls_counts.get(sc_l, 0) + 1

        gated_cls = _sig_class(gated_sig)

        # Restrict entity-targeted attempts to matching invariant target class so empty-air/wall misses never
        # masquerade as hidden-state failures, while pooling episode-varying tags (e.g. door colors)!
        if gated_cls is not None and mode.target_role != "focal":
            sig_attempts = [a for a in attempts if _sig_class(a[2].target_sig) == gated_cls]
            n_pos_s = sum(1 for _, _, r, _ in sig_attempts if r.w_change > 0.5)
            n_neg_s = sum(1 for _, _, r, _ in sig_attempts if r.w_change <= 0.5)
            if n_pos_s >= 3 and n_neg_s >= 3:
                attempts = sig_attempts
            else:
                return None

        # -----------------------------------------------------------------
        # Hypothesis Class 1: `SetterSplit` (Remote / Prior Causal Enabler)
        # -----------------------------------------------------------------
        cand_setters: set[tuple[int, tuple[tuple[int, int], ...] | None]] = set()
        for _, _, _rec, prefix in attempts:
            for pr in prefix:
                if pr.local_act >= 0:
                    cand_setters.add((pr.local_act, _sig_class(pr.target_sig)))

        best_setter: dict[str, Any] | None = None
        best_setter_bf = LOG_BF_THRESHOLD
        gated_raw = scope.raw_act_for_local(la_gated)
        gated_role = substrate.role_aligner.get_op_role_name(scope, gated_raw) if gated_raw is not None else OP_ROLE_UNKNOWN

        for s_act, s_cls in sorted(cand_setters, key=lambda x: (x[0], str(x[1]))):
            # Ignore self-action setters targeting empty air, walls/abundant background, or the same
            # invariant entity class (e.g. toggling yellow door vs. blue door is NOT a remote enabler!).
            if s_act == la_gated:
                if s_cls is None or gated_cls is None or s_cls == gated_cls:
                    continue
                if cls_counts and cls_counts.get(s_cls, 0) > 3:
                    continue
            raw_s = scope.raw_act_for_local(s_act)
            s_role = substrate.role_aligner.get_op_role_name(scope, raw_s) if raw_s is not None else OP_ROLE_UNKNOWN

            # Count interventional within-episode `fail -> do(setter) -> succeed` flips at the same target class!
            n_interv_flips = 0
            by_ep: dict[int, list[tuple[int, _EpisodeStepRecord]]] = {}
            for ep_i, t_i, rec, _prefix in attempts:
                by_ep.setdefault(ep_i, []).append((t_i, rec))
            for ep_i, ep_recs in by_ep.items():
                ep_full = trajs[ep_i]
                ep_recs.sort(key=lambda x: x[0])
                found_flip = False
                for idx_a in range(len(ep_recs)):
                    t1, r1 = ep_recs[idx_a]
                    if r1.w_change > 0.5:
                        continue
                    for idx_b in range(idx_a + 1, len(ep_recs)):
                        t2, r2 = ep_recs[idx_b]
                        if r2.w_change <= 0.5:
                            continue
                        if _sig_class(r1.target_sig) != _sig_class(r2.target_sig):
                            continue
                        if any(
                            ep_full[ts].local_act == s_act and _sig_class(ep_full[ts].target_sig) == s_cls
                            for ts in range(t1 + 1, t2)
                        ):
                            found_flip = True
                            break
                    if found_flip:
                        break
                if found_flip:
                    n_interv_flips += 1

            # Self-action setters on a distinct rare entity class still require strong interventional proof!
            if s_act == la_gated and n_interv_flips < 2:
                continue

            # Exclude pure locomotor roles (`EGO_TURN`, `TRANS_SINGLE`) unless strong interventional
            # `fail -> do(setter) -> succeed` evidence holds on a distinct non-empty target entity!
            if s_role in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE):
                if n_interv_flips < 2 or s_cls is None or s_cls == gated_cls:
                    continue
            # Exclude observable item attachment (`ATTACH_ADD`, e.g. gather/pickup): holding an item creates
            # an observable relation (`V1` WitnessAttrMatch / ExistsAttachedWithTag), never a hidden V2 state!
            if s_role == OP_ROLE_ATTACH_ADD:
                continue
            # For attachment-creating actions (`ATTACH_ADD`), never treat observable `ATTACH_DEL` (`drop`)
            # as a hidden latent setter (hand-full capacity-1 is observable!) and require interventional evidence.
            if gated_role == OP_ROLE_ATTACH_ADD:
                if s_role == OP_ROLE_ATTACH_DEL or n_interv_flips < 2:
                    continue

            for is_parity in (False, True):
                k1 = n1 = k0 = n0 = 0
                for _, _, rec, prefix in attempts:
                    cnt = sum(1 for pr in prefix if pr.local_act == s_act and _sig_class(pr.target_sig) == s_cls)
                    cond = (cnt % 2 == 1) if is_parity else (cnt >= 1)
                    succ = 1 if rec.w_change > 0.5 else 0
                    if cond:
                        n1 += 1
                        k1 += succ
                    else:
                        n0 += 1
                        k0 += succ
                if n1 < 2 or n0 < 2:
                    continue
                p_on = k1 / float(n1)
                p_off = k0 / float(n0)
                if p_on < 0.80 or p_off > 0.20:
                    continue
                lbf = beta_binomial_log_bf10(k1, n1, k0, n0)
                # Prefer interventional setters over purely correlational prefixes
                eff_score = lbf + (0.5 if n_interv_flips >= 1 else 0.0)
                if eff_score > best_setter_bf and lbf > LOG_BF_THRESHOLD:
                    best_setter_bf = eff_score
                    best_setter = {
                        "setter_act": s_act,
                        "setter_sig": s_cls,
                        "is_parity": is_parity,
                        "p_off": p_off,
                        "log_bf": lbf,
                    }

        if best_setter is not None:
            return self._promote_spec(
                scope=scope,
                substrate=substrate,
                mode=mode,
                kind="setter",
                gated_sig=gated_cls,
                entity_scoped=False,
                prior_p0=float(best_setter["p_off"]),
                setter_act=int(best_setter["setter_act"]),
                setter_sig=best_setter["setter_sig"],
                is_parity=bool(best_setter["is_parity"]),
                diag_act=la_gated,
                repair_act=-1,
                log_bf=float(best_setter["log_bf"]),
            )

        # -----------------------------------------------------------------
        # Hypothesis Class 2: `DiagnosticTestSplit` (1-Step PSR Core Test + Repair)
        # -----------------------------------------------------------------
        def _is_locomotor_act(la_cand: int) -> bool:
            raw_c = scope.raw_act_for_local(la_cand)
            if raw_c is None:
                return False
            r_c = substrate.role_aligner.get_op_role_name(scope, raw_c)
            if r_c in (OP_ROLE_EGO_TURN, OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED):
                return True
            if gated_role == OP_ROLE_ATTACH_ADD and r_c == OP_ROLE_ATTACH_DEL:
                return True
            return False

        cand_repairs: set[int] = set()
        cand_diags: set[int] = {la_gated}
        for _, _, rec, prefix in attempts:
            for pr in prefix:
                if pr.local_act >= 0 and pr.local_act != la_gated and not _is_locomotor_act(pr.local_act):
                    if rec.target_ent is None or pr.target_ent == rec.target_ent:
                        cand_repairs.add(pr.local_act)
                        cand_diags.add(pr.local_act)
        # Also include any non-gated, non-locomotor local actions seen across episodes on same entity
        for ep in trajs:
            for rec in ep:
                if rec.local_act >= 0 and rec.local_act != la_gated and not _is_locomotor_act(rec.local_act):
                    cand_repairs.add(rec.local_act)
                    cand_diags.add(rec.local_act)

        best_diag: dict[str, Any] | None = None
        best_diag_bf = LOG_BF_THRESHOLD

        # 2a. Explicit 1-step non-destructive diagnostic probe `d_act(v)` predicting `la_gated(v)` outcomes
        for d_act in sorted(cand_diags):
            if d_act == la_gated:
                continue
            k1 = n1 = k0 = n0 = 0
            for _, _, rec, prefix in attempts:
                ent = rec.target_ent
                probes = [pr for pr in prefix if pr.local_act == d_act and (ent is None or pr.target_ent == ent)]
                if not probes:
                    continue
                # Ignore if another action intervened between probe and attempt (could be repair!)
                last_p_idx = max(idx for idx, pr in enumerate(prefix) if pr.local_act == d_act and (ent is None or pr.target_ent == ent))
                intervening = {pr.local_act for pr in prefix[last_p_idx + 1 :] if pr.local_act != la_gated and pr.local_act != d_act}
                if intervening:
                    continue
                p_out = 1 if (probes[-1].w_change > 0.5 or probes[-1].reward > 1e-6) else 0
                succ = 1 if rec.w_change > 0.5 else 0
                if p_out == 1:
                    n1 += 1
                    k1 += succ
                else:
                    n0 += 1
                    k0 += succ
            if n1 >= 2 and n0 >= 2:
                p_on = k1 / float(n1)
                p_off = k0 / float(n0)
                lbf_d = beta_binomial_log_bf10(k1, n1, k0, n0)
                if p_on >= 0.80 and p_off <= 0.20 and lbf_d > best_diag_bf:
                    # Identify partner repair action flipping 0 -> 1 after d_act == 0 or failed attempt!
                    best_rep = -1
                    best_rep_rate = 0.0
                    for r_act in sorted(cand_repairs):
                        if r_act == d_act:
                            continue
                        kr = nr = 0
                        for _, _, rec2, pref2 in attempts:
                            ent2 = rec2.target_ent
                            if any(pr.local_act == r_act and (ent2 is None or pr.target_ent == ent2) for pr in pref2):
                                nr += 1
                                kr += 1 if rec2.w_change > 0.5 else 0
                        if nr >= 2 and (kr / float(nr)) > best_rep_rate:
                            best_rep_rate = kr / float(nr)
                            best_rep = r_act
                    best_diag_bf = lbf_d
                    best_diag = {
                        "repair_act": best_rep,
                        "diag_act": d_act,
                        "prior_p0": max(0.15, min(0.85, n1 / float(max(1, n1 + n0)))),
                        "log_bf": lbf_d,
                    }

        # 2b. Partner repair operator `r_act(v)` flipping `0 -> 1` (paired within-episode intervention
        #     with causal recency tie-breaking and refuted-repair exclusion!)
        refuted_reps = self._refuted_repairs.get((scope.scope_id, la_gated), set())
        best_diag_recency = 1e9
        for r_act in sorted(cand_repairs):
            if r_act in refuted_reps:
                continue
            k_rep = n_rep = k_unrep_fail = n_unrep_fail = 0
            k_before_in_rep_ep = n_before_in_rep_ep = 0
            k_after_in_rep_ep = n_after_in_rep_ep = 0
            k_init = n_init = 0
            recency_gaps: list[int] = []
            for ep_i, _t_i, rec, prefix in attempts:
                ent = rec.target_ent
                ep_full = trajs[ep_i]
                ep_had_rep = any(st.local_act == r_act and (ent is None or st.target_ent == ent) for st in ep_full)
                rep_indices = [idx for idx, pr in enumerate(prefix) if pr.local_act == r_act and (ent is None or pr.target_ent == ent)]
                rep_before = bool(rep_indices)
                fail_before = any(
                    pr.local_act == la_gated and (ent is None or pr.target_ent == ent) and pr.w_change <= 0.5
                    for pr in prefix
                )
                succ = 1 if rec.w_change > 0.5 else 0
                if rep_before:
                    n_rep += 1
                    k_rep += succ
                    if succ == 1:
                        recency_gaps.append(len(prefix) - rep_indices[-1])
                    if ep_had_rep:
                        n_after_in_rep_ep += 1
                        k_after_in_rep_ep += succ
                else:
                    n_init += 1
                    k_init += succ
                    if ep_had_rep:
                        n_before_in_rep_ep += 1
                        k_before_in_rep_ep += succ
                    if fail_before:
                        n_unrep_fail += 1
                        k_unrep_fail += succ

            mean_gap = (sum(recency_gaps) / float(len(recency_gaps))) if recency_gaps else 999.0

            # Paired within-episode flip test: on episodes where repair was applied,
            # compare gated attempts BEFORE repair vs AFTER repair!
            if n_after_in_rep_ep >= 3 and n_before_in_rep_ep >= 3:
                lbf_pair = beta_binomial_log_bf10(
                    k_after_in_rep_ep, n_after_in_rep_ep, k_before_in_rep_ep, n_before_in_rep_ep
                )
                p_after = k_after_in_rep_ep / float(n_after_in_rep_ep)
                p_before = k_before_in_rep_ep / float(n_before_in_rep_ep)
                if p_after >= 0.85 and p_before <= 0.20 and (
                    lbf_pair > best_diag_bf + 0.05 or (abs(lbf_pair - best_diag_bf) <= 0.05 and lbf_pair > LOG_BF_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf_pair
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, k_init / float(max(1, n_init)))),
                        "log_bf": lbf_pair,
                    }

            if n_rep >= 2 and n_unrep_fail >= 2:
                lbf = beta_binomial_log_bf10(k_rep, n_rep, k_unrep_fail, n_unrep_fail)
                p_on = k_rep / float(n_rep)
                p_off = k_unrep_fail / float(n_unrep_fail)
                if p_on >= 0.85 and p_off <= 0.20 and (
                    lbf > best_diag_bf + 0.05 or (abs(lbf - best_diag_bf) <= 0.05 and lbf > LOG_BF_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, k_init / float(max(1, n_init)))),
                        "log_bf": lbf,
                    }

            # Cross-episode pre-repair vs unrepaired comparison (handles fatal/jamming failures where
            # no second attempt on the same entity occurs within the same episode!)
            if n_rep >= 3 and n_init >= 3:
                lbf_cross = beta_binomial_log_bf10(k_rep, n_rep, k_init, n_init)
                p_on = k_rep / float(n_rep)
                p_off = k_init / float(n_init)
                if p_on >= 0.90 and p_off <= 0.60 and (
                    lbf_cross > best_diag_bf + 0.05
                    or (abs(lbf_cross - best_diag_bf) <= 0.05 and lbf_cross > LOG_BF_THRESHOLD and mean_gap < best_diag_recency)
                ):
                    best_diag_bf = lbf_cross
                    best_diag_recency = mean_gap
                    best_diag = {
                        "repair_act": r_act,
                        "diag_act": la_gated,
                        "prior_p0": max(0.15, min(0.85, p_off)),
                        "log_bf": lbf_cross,
                    }

        if best_diag is not None:
            return self._promote_spec(
                scope=scope,
                substrate=substrate,
                mode=mode,
                kind="diagnostic_repair",
                gated_sig=gated_sig,
                entity_scoped=True,
                prior_p0=float(best_diag["prior_p0"]),
                setter_act=-1,
                setter_sig=gated_sig,
                is_parity=False,
                diag_act=int(best_diag["diag_act"]),
                repair_act=int(best_diag["repair_act"]),
                log_bf=float(best_diag["log_bf"]),
            )

        return None

    def _promote_spec(
        self,
        *,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        mode: OperatorSlot,
        kind: Literal["setter", "diagnostic_repair"],
        gated_sig: tuple[tuple[int, int], ...] | None,
        entity_scoped: bool,
        prior_p0: float,
        setter_act: int,
        setter_sig: tuple[tuple[int, int], ...] | None,
        is_parity: bool,
        diag_act: int,
        repair_act: int,
        log_bf: float,
    ) -> LatentVarSpec | None:
        # Reuse provisional slot if one exists for (scope, gated_local_act)
        ls = -1
        for k, sp in self.specs.items():
            if sp.scope_id == scope.scope_id and sp.gated_local_act == mode.local_act:
                ls = k
                break
        if ls < 0:
            ls = self._next_slot()
        if ls < 0:
            return None

        name = (
            f"LatentSetter(set_act={setter_act},parity={is_parity}->gate_act={mode.local_act})"
            if kind == "setter"
            else f"LatentPSR(diag={diag_act},rep={repair_act}->gate_act={mode.local_act})"
        )
        spec = LatentVarSpec(
            lat_slot=ls,
            scope_id=scope.scope_id,
            kind=kind,
            name=name,
            gated_local_act=mode.local_act,
            gated_slot_id=mode.slot_id,
            gated_target_sig=gated_sig,
            entity_scoped=entity_scoped,
            prior_p0=prior_p0,
            setter_local_act=setter_act,
            setter_target_sig=setter_sig,
            is_parity=is_parity,
            diag_local_act=diag_act,
            repair_local_act=repair_act,
            log_bf=log_bf,
            provisional=False,
        )
        self.specs[ls] = spec
        if ls not in mode.required_lat_slots:
            mode.required_lat_slots.append(ls)

        if kind == "setter":
            self.stats["minted_setter"] += 1
        else:
            self.stats["minted_diagnostic"] += 1

        # Save cross-domain lifted `LatentCausalMotif`
        setter_raw = scope.raw_act_for_local(setter_act if kind == "setter" else repair_act)
        gated_raw = scope.raw_act_for_local(mode.local_act)
        s_role = substrate.role_aligner.get_op_role_name(scope, setter_raw) if setter_raw is not None else OP_ROLE_STATE_TOGGLE
        g_role = substrate.role_aligner.get_op_role_name(scope, gated_raw) if gated_raw is not None else OP_ROLE_STATE_TOGGLE
        motif = LatentCausalMotif(
            kind=kind,
            setter_op_role=s_role,
            setter_target_role="REMOTE_ENTITY" if not entity_scoped else "SAME_ENTITY",
            gated_op_role=g_role,
            is_parity_toggle=is_parity,
            prior_p0=round(prior_p0, 3),
            origin_scope=scope.scope_id,
        )
        if not any(m.kind == motif.kind and m.origin_scope == motif.origin_scope and m.gated_op_role == motif.gated_op_role for m in self.motifs):
            self.motifs.append(motif)

        return spec

    def dump_readable(self) -> dict[str, Any]:
        return {
            "latent_vars": [
                {
                    "lat_slot": sp.lat_slot,
                    "name": sp.name,
                    "kind": sp.kind,
                    "scope_id": sp.scope_id,
                    "prior_p0": round(sp.prior_p0, 3),
                    "log_bf": round(sp.log_bf, 3),
                    "provisional": sp.provisional,
                    "entity_scoped": sp.entity_scoped,
                }
                for _, sp in sorted(self.specs.items())
            ],
            "lifted_motifs": [m.to_dict() for m in self.motifs],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "specs": {str(k): v.to_dict() for k, v in sorted(self.specs.items())},
            "motifs": [m.to_dict() for m in self.motifs],
            "stats": dict(self.stats),
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.enabled = bool(d.get("enabled", self.enabled))
        self.specs = {int(k): LatentVarSpec.from_dict(v) for k, v in d.get("specs", {}).items()}
        self.motifs = [LatentCausalMotif.from_dict(m) for m in d.get("motifs", ())]
        self.stats = {k: int(v) for k, v in d.get("stats", self.stats).items()}
        self._ep_trajectories.clear()
        self._cur_ep_steps.clear()
        self.beliefs.clear()
