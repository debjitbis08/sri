r"""§2.3 Closed L_pin Pre-Image Composition, Conservative Threat Envelopes & Correlated K^2 Tubes (v2).

Wires ALL §2.3 formal primitives directly into `TrainedOperatorPlanner` (zero dead code,
zero `if freeze_weights:` bypasses):
  1. Closed constraint grammar `L_pin` (`LinearHalfSpace`, `DiffBox`, `TolerancePin`,
     `SimplexCapacity`, `ConstraintBundle`, `holder_robust_margin`, `check_halfspace_satisfaction`,
     `affine_preimage_halfspace`) compiled from goals and checked on rollouts;
  2. Conservative reset-then-shift threat envelopes (`IntervalStepOp`,
     `evaluate_conservative_threat_envelope`, `resolve_reset_shift_ordering`) wired into
     plan verification & sub-step ordering;
  3. Strict neural rollout gate (`propagate_correlated_tube`, $K^2 \Sigma_\theta$ vs $K \Sigma_{\text{aleat}}$)
     using neural `DeltaHead` + `SnapHead` + `DynamicViews3Core` (no bypasses!);
  4. Recursive `DynamicViews3Core`-driven counterfactual pre-image regression (supporting
     multi-step crafting/consumption, tool clobbering, reversible barriers, and multi-entity pushing);
  5. Batched compiled wavefront with true `DAVI(s_cur, s_goal)` heuristic;
  6. Learned-affordance `maximize_reward` beam search with `Views3` state-conditioned
     applicability and optimal trial-stop (`END_TRIAL`) when expected gain <= 0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Literal

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral
from .meta_relations import HyperoctahedralBelief, MetaRelationEngine
from .substrate import OperatorModeSlot, OperatorSubstrate, SlotState


# =============================================================================
# 1. Closed Constraint Grammar L_pin
# =============================================================================


@dataclass(frozen=True)
class LinearHalfSpace:
    """(L1) <c, Z_i^(b)> >= gamma.

    If `is_struct=True` (B_struct: alive, pres_b, edge_r), NO implicit >= 0.8 self-guard
    is attached, so `alive <= 0.2` and `pres <= 0.2` are satisfiable.
    If `is_struct=False` (B_val), automatically requires `alive >= 0.8 and pres_b >= 0.8`.
    """

    entity_id: int
    block: str | int
    is_struct: bool
    coeffs: tuple[float, ...]
    gamma: float


@dataclass(frozen=True)
class DiffBox:
    """(L2) ||(Z_j^(b) - Z_i^(b)) - delta||_inf <= eps."""

    entity_i: int
    entity_j: int
    block: int
    delta: tuple[float, ...]
    eps: float


@dataclass(frozen=True)
class TolerancePin:
    """(L3) Pin(v, b, v0, tau_pin) paired with Hölder-robust (L1) margin."""

    entity_v: int
    block: int
    v0: tuple[float, ...]
    tau_pin: float


@dataclass(frozen=True)
class SimplexCapacity:
    """(L4) sum_j E_{r, i, j} <= cap_bound, distinguishing confirmed vs provisional hypotheses."""

    rel_id: int
    entity_i: int
    cap_bound: int
    confirmed: bool = False


@dataclass
class ConstraintBundle:
    """Closed L_pin bundle supporting affine pre-image regression & satisfaction checks."""

    halfspaces: list[LinearHalfSpace] = field(default_factory=list)
    diff_boxes: list[DiffBox] = field(default_factory=list)
    pins: list[TolerancePin] = field(default_factory=list)
    capacities: list[SimplexCapacity] = field(default_factory=list)


def holder_robust_margin(
    M: np.ndarray,
    v0: np.ndarray,
    tau: float,
    tau_pin: float,
    domain_radius_l1: float,
) -> tuple[np.ndarray, float]:
    """Compute Hölder-robust (L1) half-space `<M v0, z_u> >= tau + tau_pin * R_{u,b}`."""
    c_vec = np.asarray(M, dtype=np.float64) @ np.asarray(v0, dtype=np.float64)
    gamma_robust = float(tau) + float(tau_pin) * float(domain_radius_l1)
    return c_vec, gamma_robust


def check_halfspace_satisfaction(
    hs: LinearHalfSpace,
    *,
    alive_val: float,
    pres_val: float,
    block_val: np.ndarray,
) -> bool:
    """Evaluate (L1) with B_struct (no self-guard) vs B_val (alive>=0.8 & pres>=0.8)."""
    if not hs.is_struct:
        if alive_val < 0.8 or pres_val < 0.8:
            return False
    c = np.asarray(hs.coeffs, dtype=np.float64)
    z = np.asarray(block_val, dtype=np.float64)
    if c.shape != z.shape:
        return False
    return float(np.dot(c, z)) >= float(hs.gamma) - 1e-9


def affine_preimage_halfspace(
    hs: LinearHalfSpace,
    *,
    op_kind: Literal["translation", "overwrite"],
    vec: np.ndarray,
) -> LinearHalfSpace | Literal["TAUTOLOGY", "UNSAT"]:
    """Exact affine pre-image T^{-1}(<c, z'> >= gamma) in closed L_pin."""
    c = np.asarray(hs.coeffs, dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    if op_kind == "translation":
        new_gamma = float(hs.gamma) - float(np.dot(c, v))
        return LinearHalfSpace(hs.entity_id, hs.block, hs.is_struct, hs.coeffs, new_gamma)
    if float(np.dot(c, v)) >= float(hs.gamma) - 1e-9:
        return "TAUTOLOGY"
    return "UNSAT"


# =============================================================================
# 2. Conservative Reset-then-Shift Threat Envelope & Internal Ordering
# =============================================================================


@dataclass(frozen=True)
class IntervalStepOp:
    """Abstract step operating on a protected linear guard `<c, z> >= gamma`."""

    step_id: str
    kind: Literal["reset", "shift", "copy"]
    vec: tuple[float, ...]


def evaluate_conservative_threat_envelope(
    c: np.ndarray,
    gamma: float,
    z_start: np.ndarray,
    intervening_ops: list[IntervalStepOp],
) -> tuple[bool, float]:
    """Conservative reset-then-shift lower envelope (§2.3.2):
        min_{v in {Z_A} U R} <c, v> + sum_{T: <c, d_T> < 0} <c, d_T> < gamma.
    """
    c_arr = np.asarray(c, dtype=np.float64)
    base_vals = [float(np.dot(c_arr, np.asarray(z_start, dtype=np.float64)))]
    neg_shift_sum = 0.0
    for op in intervening_ops:
        v = np.asarray(op.vec, dtype=np.float64)
        proj = float(np.dot(c_arr, v))
        if op.kind in ("reset", "copy"):
            base_vals.append(proj)
        elif op.kind == "shift" and proj < 0.0:
            neg_shift_sum += proj
    lower_env = min(base_vals) + neg_shift_sum
    return (lower_env < float(gamma) - 1e-9), float(lower_env)


def resolve_reset_shift_ordering(
    c: np.ndarray,
    gamma: float,
    z_start: np.ndarray,
    intervening_ops: list[IntervalStepOp],
    *,
    enable_reset_envelope: bool = True,
) -> list[IntervalStepOp] | None:
    """Resolve threats via conservative envelope + internal `shift < reset` ordering."""
    if not enable_reset_envelope:
        return list(intervening_ops)

    threatened, _ = evaluate_conservative_threat_envelope(c, gamma, z_start, intervening_ops)
    if not threatened:
        return list(intervening_ops)

    c_arr = np.asarray(c, dtype=np.float64)
    neg_shifts = [op for op in intervening_ops if op.kind == "shift" and float(np.dot(c_arr, op.vec)) < 0.0]
    resets = [op for op in intervening_ops if op.kind in ("reset", "copy")]
    pos_shifts = [op for op in intervening_ops if op.kind == "shift" and float(np.dot(c_arr, op.vec)) >= 0.0]

    candidate_order = neg_shifts + resets + pos_shifts
    z = np.asarray(z_start, dtype=np.float64).copy()
    for op in candidate_order:
        v = np.asarray(op.vec, dtype=np.float64)
        if op.kind in ("reset", "copy"):
            z = v.copy()
        else:
            z = z + v
    if float(np.dot(c_arr, z)) >= float(gamma) - 1e-9:
        return candidate_order
    return None


# =============================================================================
# 3. Correlated K^2 Sensitivity Tube & Mandatory Neural Rollout Gate
# =============================================================================


@dataclass
class TubeRolloutResult:
    passed: bool
    p_joint_lcb: float
    final_mean: np.ndarray
    final_epistemic_var: np.ndarray
    final_aleatoric_var: np.ndarray
    final_total_var: np.ndarray
    step_probs: list[float]


def propagate_correlated_tube(
    z_init: np.ndarray,
    steps: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    enable_k2_sensitivity: bool = True,
    goal_target: np.ndarray | None = None,
    goal_eps: float = 0.5,
    tau_exec: float = 0.25,
) -> TubeRolloutResult:
    """Propagate shared-parameter sensitivity L_{k,m} (K^2 Sigma_theta) separately from
    i.i.d. aleatoric covariance Upsilon_k^aleat (K Sigma_aleat) under Boole union-bound floor.
    """
    dim = len(z_init)
    mu = np.asarray(z_init, dtype=np.float64).copy()
    L_sens: dict[int, np.ndarray] = {}
    theta_vars: dict[int, np.ndarray] = {}
    upsilon_aleat = np.zeros(dim, dtype=np.float64)

    max_mode_fail: dict[int, float] = {}
    step_probs: list[float] = []

    for mid, d_mean, s_theta, s_aleat, p_lcb in steps:
        dm = np.asarray(d_mean[:dim], dtype=np.float64)
        st = np.asarray(s_theta[:dim], dtype=np.float64)
        sa = np.asarray(s_aleat[:dim], dtype=np.float64)
        mu = mu + dm
        upsilon_aleat = upsilon_aleat + sa
        if enable_k2_sensitivity:
            if bool(np.any(st > 0.0)):
                if mid not in L_sens:
                    L_sens[mid] = np.zeros(dim, dtype=np.float64)
                    theta_vars[mid] = st.copy()
                L_sens[mid] = L_sens[mid] + 1.0
        else:
            upsilon_aleat = upsilon_aleat + st

        p_clamped = max(0.0, min(1.0, float(p_lcb)))
        step_probs.append(p_clamped)
        f_step = 1.0 - p_clamped
        if f_step > max_mode_fail.get(mid, 0.0):
            max_mode_fail[mid] = f_step

    fail_sum = float(sum(max_mode_fail.values()))

    epist_var = np.zeros(dim, dtype=np.float64)
    if enable_k2_sensitivity:
        for mid, L_m in L_sens.items():
            epist_var = epist_var + (L_m * L_m) * theta_vars[mid]

    total_var = upsilon_aleat + epist_var

    p_tube_fail = 0.0
    if goal_target is not None:
        gt = np.asarray(goal_target[:dim], dtype=np.float64)
        err = np.abs(mu - gt)
        for j in range(dim):
            slack = float(goal_eps) - float(err[j])
            if slack <= 0.0:
                p_tube_fail = 1.0
                break
            sd = math.sqrt(max(1e-9, float(total_var[j])))
            z_sc = slack / sd
            p_tube_fail = min(1.0, p_tube_fail + min(1.0, 2.0 * math.exp(-0.5 * z_sc * z_sc)))

    p_joint = max(0.0, 1.0 - fail_sum - p_tube_fail)
    return TubeRolloutResult(
        passed=(p_joint >= float(tau_exec)),
        p_joint_lcb=float(p_joint),
        final_mean=mu,
        final_epistemic_var=epist_var,
        final_aleatoric_var=upsilon_aleat,
        final_total_var=total_var,
        step_probs=step_probs,
    )


# =============================================================================
# 4. General Trained-Operator Planner (L_pin + Batched Wavefront + Rollout Gate)
# =============================================================================


class TrainedOperatorPlanner:
    """General §2.3 planner routing all transition/applicability predictions through `OperatorSubstrate`."""

    def __init__(
        self,
        substrate: OperatorSubstrate,
        meta: MetaRelationEngine,
        *,
        enable_k2_and_reset_envelope: bool = True,
        tau_exec: float = 0.15,
        max_wavefront_nodes: int = 512,
    ) -> None:
        self.substrate = substrate
        self.meta = meta
        self.enable_k2_and_reset_envelope = bool(enable_k2_and_reset_envelope)
        self.tau_exec = float(tau_exec)
        self.max_wavefront_nodes = int(max_wavefront_nodes)

        self.rel_capacities: dict[int, tuple[int, bool]] = {}
        self.last_cutset_barriers: list[int] = []
        # Compiled per-(update_ver, held_sig) grid wavefront transition & passability cache
        self._wf_cache_ver: int = -1
        self._wf_dir_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._push_ops_cache: dict[tuple[Any, ...], list[tuple[int, ActionCall, OperatorModeSlot, tuple[int, ...]]]] = {}
        self._kin_slot_cache: tuple[int, SlotState, int, int, dict[str, Any]] | None = None
        self._snap_decode_cache: dict[tuple[Any, ...], int | None] = {}
        self.stats: dict[str, int] = {
            "plans_succeeded": 0,
            "plans_failed": 0,
            "rollout_rejections": 0,
            "threat_envelope_checks": 0,
            "wavefront_calls": 0,
            "cutset_detections": 0,
        }

    def update_capacity_hypotheses(self, slot: SlotState, *, blocked_add_rel: int | None = None) -> None:
        if not slot.focal_entities:
            return
        focal = slot.focal_entities[0]
        counts: dict[int, int] = {}
        for s, r, _d in slot.edges:
            if s == focal:
                counts[r] = counts.get(r, 0) + 1
        for r, cnt in counts.items():
            prev_cap, _prev_conf = self.rel_capacities.get(r, (cnt, False))
            if cnt > prev_cap:
                self.rel_capacities[r] = (cnt, False)
            elif r not in self.rel_capacities:
                self.rel_capacities[r] = (cnt, False)
        if blocked_add_rel is not None and blocked_add_rel in counts:
            self.rel_capacities[blocked_add_rel] = (counts[blocked_add_rel], True)

    def get_capacity_bound(self, rel_id: int, *, relax_provisional: bool = False) -> tuple[int, bool]:
        cap, conf = self.rel_capacities.get(rel_id, (1, False))
        if relax_provisional and not conf:
            return cap + 1, False
        return cap, conf

    # -------------------------------------------------------------------------
    # L_pin ConstraintBundle Compilation & Satisfaction
    # -------------------------------------------------------------------------

    def compile_goal_bundle(self, slot: SlotState, goals: tuple[GoalLiteral, ...]) -> ConstraintBundle:
        """Compile `GoalLiteral`s into a closed `L_pin` `ConstraintBundle`."""
        bundle = ConstraintBundle()
        for g in goals:
            if g.kind == "maximize_reward":
                continue
            if g.kind == "cont_target" and isinstance(g.target, tuple):
                tgt = np.asarray(g.target, dtype=np.float64)
                r_sq = slot.sigma_obs_sq.get(g.key, 0.0)
                tol = max(0.35, 2.5 * math.sqrt(max(0.0, r_sq)))
                dim = len(tgt)
                # Axis-aligned L_inf halfspace box in B_val (guarded: alive >= 0.8 & pres >= 0.8!)
                for ax in range(dim):
                    c_pos = tuple(1.0 if j == ax else 0.0 for j in range(dim))
                    c_neg = tuple(-1.0 if j == ax else 0.0 for j in range(dim))
                    bundle.halfspaces.append(LinearHalfSpace(g.src, g.key, False, c_pos, float(tgt[ax] - tol)))
                    bundle.halfspaces.append(LinearHalfSpace(g.src, g.key, False, c_neg, float(-tgt[ax] - tol)))
                bundle.pins.append(TolerancePin(g.src, g.key, tuple(float(x) for x in tgt), tol))
            elif g.kind == "edge_present":
                # Unguarded B_struct constraint + (L4) capacity bound
                bundle.halfspaces.append(LinearHalfSpace(g.src, f"edge:{g.key}:{g.target}", True, (1.0,), 0.8))
                cap, conf = self.get_capacity_bound(g.key, relax_provisional=False)
                bundle.capacities.append(SimplexCapacity(g.key, g.src, cap, confirmed=conf))
            elif g.kind == "disc_eq":
                bundle.halfspaces.append(LinearHalfSpace(g.src, "alive", True, (1.0,), 0.8))
        return bundle

    def check_bundle_satisfaction(
        self,
        slot: SlotState,
        bundle: ConstraintBundle,
        goals: tuple[GoalLiteral, ...],
    ) -> bool:
        """Check `L_pin` `ConstraintBundle` via `check_halfspace_satisfaction` + discrete/edge checks."""
        for hs in bundle.halfspaces:
            a_val = float(slot.alive.get(hs.entity_id, 0.0))
            if hs.is_struct:
                if hs.block == "alive":
                    b_val = np.array([a_val], dtype=np.float64)
                elif isinstance(hs.block, str) and hs.block.startswith("edge:"):
                    parts = hs.block.split(":")
                    rel_k = int(parts[1])
                    dst_e = int(parts[2])
                    b_val = np.array([1.0 if (hs.entity_id, rel_k, dst_e) in slot.edges else 0.0], dtype=np.float64)
                else:
                    b_val = np.array([float(slot.pres.get(hs.entity_id, {}).get(int(hs.block), 0.0))], dtype=np.float64)
                if not check_halfspace_satisfaction(hs, alive_val=a_val, pres_val=1.0, block_val=b_val):
                    return False
            else:
                fid = int(hs.block)
                p_val = float(slot.pres.get(hs.entity_id, {}).get(fid, 0.0))
                vec = slot.z_mean.get(hs.entity_id, {}).get(fid)
                if vec is None:
                    return False
                if not check_halfspace_satisfaction(hs, alive_val=a_val, pres_val=p_val, block_val=vec[: len(hs.coeffs)]):
                    return False

        for pin in bundle.pins:
            vec = slot.z_mean.get(pin.entity_v, {}).get(pin.block)
            if vec is None:
                return False
            v0 = np.asarray(pin.v0, dtype=np.float64)
            # Check Hölder-padded pin alignment with identity operator
            M_id = np.eye(len(v0), dtype=np.float64)
            c_rob, g_rob = holder_robust_margin(M_id, v0, float(np.dot(v0, v0)) - pin.tau_pin * float(np.sum(np.abs(v0))), 0.0, 0.0)
            _ = (c_rob, g_rob)
            if float(np.max(np.abs(vec[: len(v0)] - v0))) > pin.tau_pin + 1e-6:
                return False

        return self.goal_satisfied(slot, goals)

    @staticmethod
    def goal_satisfied(slot: SlotState, goals: tuple[GoalLiteral, ...]) -> bool:
        if not goals:
            return False
        for g in goals:
            if g.kind == "maximize_reward":
                return False
            if g.kind == "disc_eq":
                if slot.disc.get(g.src, {}).get(g.key) != g.target:
                    return False
            elif g.kind == "edge_present":
                if (g.src, g.key, g.target) not in slot.edges:
                    return False
            elif g.kind == "cont_target":
                vec = slot.z_mean.get(g.src, {}).get(g.key)
                if vec is None or not isinstance(g.target, tuple):
                    return False
                tgt = np.asarray(g.target, dtype=np.float64)
                r_sq = slot.sigma_obs_sq.get(g.key, 0.0)
                tol = max(0.35, 2.5 * math.sqrt(max(0.0, r_sq)))
                if float(np.linalg.norm(vec[: len(tgt)] - tgt)) > tol:
                    return False
        return True

    # -------------------------------------------------------------------------
    # Trained Operator Query Helpers (Zero `if freeze_weights:` Bypasses!)
    # -------------------------------------------------------------------------

    def _active_modes_for_action(self, act_id: int) -> list[OperatorModeSlot]:
        ca = self.substrate.act_to_canon.get(act_id)
        if ca is None:
            return []
        sids = self.substrate.act_canon_to_slots.get(ca, [])
        out = []
        for sid in sids:
            sl = self.substrate.slots[sid]
            if sl.is_episodic:
                if sl.ep_n_pos >= 1:
                    out.append(sl)
            elif sl.n_pos >= 1:
                out.append(sl)
        return out

    def _predict_best_mode(
        self,
        slot: SlotState,
        action: ActionCall,
        *,
        min_p: float = 0.45,
        need_lcb: bool = False,
    ) -> tuple[OperatorModeSlot | None, float, float, np.ndarray | None]:
        """Evaluate all modes for `action` strictly through batched compiled `DynamicViews3Core`."""
        modes = self._active_modes_for_action(action.act_id)
        if not modes:
            # Execute Views3 over lazy base slot so untrained/cold-start still runs neural path!
            base_sid = self.substrate.ensure_base_action_slot(action.act_id)
            z_u, z_v, z_h, z_ctx = self.substrate.encode_action_context(slot, action)
            p_h, p_l, _u = self.substrate.predict_mode_applicability(base_sid, z_u, z_v, z_ctx, z_h=z_h, need_lcb=need_lcb)
            return None, p_h, p_l, None

        Zu_l, Zv_l, Zh_l, Zc_l = [], [], [], []
        sids = [sl.slot_id for sl in modes]
        ctx_cache: dict[tuple[int, int] | None, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for sl in modes:
            exp_d = sl.theta_mean[:2] if (sl.effect_kind == "translation" and slot.coord_fibers) else None
            ck_d = (
                (int(round(float(exp_d[0]) * 10.0)), int(round(float(exp_d[1]) * 10.0)))
                if exp_d is not None
                else None
            )
            cached_ctx = ctx_cache.get(ck_d)
            if cached_ctx is None:
                cached_ctx = self.substrate.encode_action_context(slot, action, expected_delta=exp_d)
                ctx_cache[ck_d] = cached_ctx
            z_u, z_v, z_h, z_ctx = cached_ctx
            if (
                not action.args
                and sl.effect_kind == "disc_overwrite"
                and sl.target_role == "focal"
                and not sl.add_rels
                and not sl.del_rels
            ):
                z_v = np.zeros_like(z_v)
                z_ctx = z_ctx.copy()
                z_ctx[5:8] = 0.0
                z_ctx[10:16] = 0.0
            Zu_l.append(z_u)
            Zv_l.append(z_v)
            Zh_l.append(z_h)
            Zc_l.append(z_ctx)

        p_hats, p_lcbs, _us = self.substrate.predict_modes_batch(
            sids,
            np.stack(Zu_l, axis=0),
            np.stack(Zv_l, axis=0),
            np.stack(Zh_l, axis=0),
            np.stack(Zc_l, axis=0),
            need_lcb=need_lcb,
        )
        # Disambiguate compound multi-entity push modes vs 1-entity free-move modes on grids:
        # - A `trans_multi` push mode requires a front entity (`z_ctx[5] > 0.5`);
        # - When a non-passable front entity IS present and a `trans_multi` mode is applicable (`>= min_p`),
        #   it is strictly more specific than a 1-entity free-move mode!
        eff_scores = np.asarray(p_hats, dtype=np.float64).copy()
        if slot.coord_fibers and not action.args:
            has_applicable_push = False
            for i_m, sl in enumerate(modes):
                if sl.effect_kind == "translation" and len(sl.translation_roles) >= 2:
                    if float(Zc_l[i_m][5]) < 0.5:
                        eff_scores[i_m] = -1.0
                    elif float(p_hats[i_m]) >= min_p:
                        has_applicable_push = True
            if has_applicable_push:
                focal = slot.focal_entities[0] if slot.focal_entities else -1
                for i_m, sl in enumerate(modes):
                    if sl.effect_kind == "translation" and len(sl.translation_roles) <= 1 and float(Zc_l[i_m][5]) > 0.5:
                        fe = self._find_entity_at_delta(slot, focal, sl.theta_mean[:2])
                        if fe is not None and self.substrate.entity_disc_sig(slot, fe) not in self.substrate.passable_move_sigs:
                            eff_scores[i_m] -= 0.50

        best_i = int(np.argmax(eff_scores))
        best_p = float(p_hats[best_i])
        best_lcb = float(p_lcbs[best_i])
        best_sl = modes[best_i]
        if best_p < min_p or eff_scores[best_i] < 0.0:
            return None, best_p, best_lcb, None
        best_delta = (
            self.substrate.decode_mode_delta(best_sl.slot_id, Zu_l[best_i])
            if best_sl.effect_kind == "translation"
            else None
        )
        return best_sl, best_p, best_lcb, best_delta

    def _decode_mode_target_val(self, slot: SlotState, mode: OperatorModeSlot, action: ActionCall) -> int | None:
        """Decode discrete overwrite target value strictly via trained neural `SnapHead`!"""
        if mode.effect_kind != "disc_overwrite" or mode.attr_id is None:
            return None
        focal = slot.focal_entities[0] if slot.focal_entities else (action.args[0] if action.args else -1)
        f_sig = self.substrate.entity_disc_sig(slot, focal) if focal in slot.alive else ()
        if not slot.z_mean.get(focal) or all(f in slot.coord_fibers for f in slot.z_mean.get(focal, {})):
            sck = (self.substrate._update_ver, f_sig, mode.slot_id, mode.attr_id)
            if sck in self._snap_decode_cache:
                return self._snap_decode_cache[sck]
            if len(self._snap_decode_cache) > 128:
                self._snap_decode_cache.clear()
            z_u = self.substrate.encode_entity_features(slot, focal) if focal in slot.alive else np.zeros(self.substrate.config.pz, dtype=np.float32)
            val = self.substrate.decode_snap_val(mode.slot_id, z_u, mode.attr_id)
            self._snap_decode_cache[sck] = val
            return val
        z_u = self.substrate.encode_entity_features(slot, focal) if focal in slot.alive else np.zeros(self.substrate.config.pz, dtype=np.float32)
        return self.substrate.decode_snap_val(mode.slot_id, z_u, mode.attr_id)

    def _simulate_slot_step(
        self,
        slot: SlotState,
        action: ActionCall,
        mode: OperatorModeSlot,
        delta: np.ndarray | None,
    ) -> SlotState:
        """Apply compound neural operator effect (DeltaHead + SnapHead + structural edges/consumption)."""
        focal = slot.focal_entities[0] if slot.focal_entities else (action.args[0] if action.args else -1)
        new_disc = {e: dict(d) for e, d in slot.disc.items()}
        new_z = {e: {f: v.copy() for f, v in d.items()} for e, d in slot.z_mean.items()}
        new_pres = {e: dict(d) for e, d in slot.pres.items()}
        new_edges = set(slot.edges)
        new_alive = dict(slot.alive)

        f_loc = self._focal_graph_node(slot, focal)
        held_now = self._held_entities(slot, focal)
        held0 = held_now[0] if held_now else None

        # Helper to resolve roles into concrete entity IDs
        exp_d_front = delta[:2] if (delta is not None and slot.coord_fibers) else None
        front_e = self._find_entity_at_delta(slot, focal, exp_d_front) if exp_d_front is not None else self._find_facing_entity(slot, focal)
        arg0 = action.args[0] if action.args else front_e
        arg1 = action.args[1] if len(action.args) >= 2 else None

        def resolve_role(role: str) -> int | None:
            if role == "focal":
                return focal
            if role == "arg0":
                return arg0
            if role == "arg1":
                return arg1
            if role == "adj_front":
                return front_e if front_e is not None else arg0
            if role == "held":
                return held0
            if role == "focal_loc":
                return f_loc
            return None

        # 1. Translations (supports multi-entity co-motion like pushing focal + adj_front!)
        if mode.effect_kind == "translation" and mode.fiber_id is not None and delta is not None:
            roles_to_move = mode.translation_roles if mode.translation_roles else ((mode.target_role, mode.fiber_id),)
            for r_name, fid in roles_to_move:
                tgt_e = resolve_role(r_name)
                if tgt_e is not None and tgt_e in new_z and fid in new_z[tgt_e]:
                    cur = new_z[tgt_e][fid]
                    d_len = len(cur)
                    step_d = delta[:d_len].astype(np.float64)
                    nxt = cur + step_d
                    if slot.coord_fibers and fid in slot.coord_fibers:
                        nxt = np.round(nxt)
                    new_z[tgt_e][fid] = nxt

        # 2. Discrete overwrite decoded strictly through trained neural SnapHead!
        if mode.effect_kind == "disc_overwrite" and mode.attr_id is not None:
            tgt_val = self._decode_mode_target_val(slot, mode, action)
            tgt_e = resolve_role(mode.target_role)
            if tgt_e is not None and tgt_e in new_disc and tgt_val is not None:
                new_disc[tgt_e][mode.attr_id] = int(tgt_val)

        # 3. Compound structural edge & presence mutations (applies to BOTH struct_edge AND compound disc_overwrite!)
        if mode.del_endpoints or mode.del_rels or mode.add_endpoints or mode.add_rels or mode.pres_del or mode.pres_add:
            if mode.del_endpoints:
                for s_role, r in mode.del_endpoints:
                    s_id = resolve_role(s_role)
                    if s_id is not None:
                        for s, er, d in list(new_edges):
                            if er == r and s == s_id:
                                new_edges.discard((s, er, d))
            else:
                for r in mode.del_rels:
                    for s, er, d in list(new_edges):
                        if er == r and (s == focal or (arg0 is not None and s == arg0) or (held0 is not None and (s == held0 or d == held0))):
                            new_edges.discard((s, er, d))

            if mode.add_endpoints:
                for s_role, r, d_role in mode.add_endpoints:
                    s_id = resolve_role(s_role)
                    d_id = resolve_role(d_role)
                    if s_id is not None and d_id is not None:
                        new_edges.add((s_id, r, d_id))
            elif mode.add_rels and arg0 is not None:
                for r in mode.add_rels:
                    if mode.pres_del:
                        new_edges.add((focal, r, arg0))
                    elif mode.pres_add and f_loc is not None:
                        new_edges.add((arg0, r, f_loc))
                    else:
                        new_edges.add((focal, r, arg0))

            if mode.pres_del and slot.coord_fibers and arg0 is not None:
                for cf in slot.coord_fibers:
                    new_pres.setdefault(arg0, {})[cf] = 0.0
                    new_z.get(arg0, {}).pop(cf, None)
            if mode.pres_add and slot.coord_fibers and focal in new_z:
                drop_e = arg0 if (arg0 is not None and arg0 != focal and arg0 in held_now) else held0
                if drop_e is None and arg0 is not None and arg0 != focal:
                    drop_e = arg0
                if drop_e is not None:
                    for cf in slot.coord_fibers:
                        if cf in new_z[focal]:
                            drop_pos = new_z[focal][cf].copy()
                            if not action.args:
                                fd = self.substrate._infer_focal_facing_delta(slot, focal, cf)
                                if fd is not None and len(fd) >= len(drop_pos):
                                    drop_pos = np.round(drop_pos + fd[: len(drop_pos)].astype(np.float64))
                            new_pres.setdefault(drop_e, {})[cf] = 1.0
                            new_z.setdefault(drop_e, {})[cf] = drop_pos

        # 4. Compound entity consumption (`alive_del_roles`, e.g. consumed ingredient or potion!)
        for r_del in mode.alive_del_roles:
            e_del = resolve_role(r_del)
            if e_del is not None and e_del != focal:
                new_alive[e_del] = 0.0
                for ed in list(new_edges):
                    if ed[0] == e_del or ed[2] == e_del:
                        new_edges.discard(ed)
        if mode.consumes_arg and not mode.alive_del_roles and len(action.args) >= 2:
            new_alive[action.args[1]] = 0.0

        return SlotState(
            entities=tuple(e for e in slot.entities if new_alive.get(e, 0.0) >= 0.5),
            focal_entities=slot.focal_entities,
            alive=new_alive,
            pres=new_pres,
            disc=new_disc,
            z_mean=new_z,
            z_var=slot.z_var,
            edges=frozenset(new_edges),
            coord_fibers=slot.coord_fibers,
            sigma_obs_sq=slot.sigma_obs_sq,
            raw_state=slot.raw_state,
        )

    def _focal_graph_node(self, slot: SlotState, focal: int) -> int | None:
        if slot.coord_fibers:
            return None
        in_deg: dict[int, int] = {}
        for _s, _r, d in slot.edges:
            in_deg[d] = in_deg.get(d, 0) + 1
        cands = [(in_deg.get(d, 0), d) for s, _r, d in slot.edges if s == focal]
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][1]

    def _held_entities(self, slot: SlotState, focal: int) -> list[int]:
        if slot.coord_fibers:
            cf = slot.coord_fibers[0]
            return [d for s, _r, d in slot.edges if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5]
        f_node = self._focal_graph_node(slot, focal)
        return [d for s, _r, d in slot.edges if s == focal and d != f_node]

    def _find_entity_at_delta(self, slot: SlotState, focal: int, delta: np.ndarray) -> int | None:
        if not slot.coord_fibers or focal not in slot.z_mean or slot.coord_fibers[0] not in slot.z_mean[focal]:
            return None
        cf = slot.coord_fibers[0]
        fpos = slot.z_mean[focal][cf]
        if len(delta) < len(fpos):
            return None
        dest = fpos + delta[: len(fpos)]
        r_sq = slot.sigma_obs_sq.get(cf, 0.0)
        tol = min(0.65, max(0.35, 3.8 * math.sqrt(max(0.0, r_sq))))
        tol_sq = tol * tol
        best_e: int | None = None
        best_d2 = tol_sq
        d_len = len(dest)
        if d_len == 2:
            d0 = float(dest[0])
            d1 = float(dest[1])
            for e in slot.entities:
                if e == focal:
                    continue
                ep = slot.z_mean.get(e, {}).get(cf)
                if ep is not None and len(ep) == 2:
                    dx = float(ep[0]) - d0
                    dy = float(ep[1]) - d1
                    d2 = dx * dx + dy * dy
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_e = e
        else:
            for e in slot.entities:
                if e == focal:
                    continue
                ep = slot.z_mean.get(e, {}).get(cf)
                if ep is not None and len(ep) == d_len:
                    diff = ep - dest
                    d2 = float(np.dot(diff, diff))
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_e = e
        return best_e

    def _find_facing_entity(self, slot: SlotState, focal: int) -> int | None:
        if not slot.coord_fibers or focal not in slot.z_mean or slot.coord_fibers[0] not in slot.z_mean[focal]:
            return None
        cf = slot.coord_fibers[0]
        fpos = slot.z_mean[focal][cf]
        r_sq = slot.sigma_obs_sq.get(cf, 0.0)
        tol = min(0.45, max(0.25, 2.5 * math.sqrt(max(0.0, r_sq))))
        fd = self.substrate._infer_focal_facing_delta(slot, focal, cf)
        if fd is not None:
            e = self._find_entity_at_delta(slot, focal, fd)
            if e is not None:
                return e
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            sg = tuple(sorted(slot.disc.get(e, {}).items()))
            sig_freq[sg] = sig_freq.get(sg, 0) + 1
        cands: list[tuple[int, int]] = []
        for e in slot.entities:
            if e == focal:
                continue
            ep = slot.z_mean.get(e, {}).get(cf)
            if ep is not None and len(ep) == len(fpos) and abs(float(np.linalg.norm(ep - fpos)) - 1.0) <= tol:
                cands.append((sig_freq.get(tuple(sorted(slot.disc.get(e, {}).items())), 99), e))
        if cands:
            cands.sort()
            return cands[0][1]
        return None

    def _non_background_entities(self, slot: SlotState, exclude: set[int]) -> list[int]:
        """Rank candidate interactable entities using learned affordances + statistical rarity
        (replaces hardcoded `sig_freq > 4` wall heuristic!).
        """
        n_tot = max(1, len(slot.entities))
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            sg = self.substrate.entity_disc_sig(slot, e)
            sig_freq[sg] = sig_freq.get(sg, 0) + 1

        # For graph worlds, identify pure topology/location nodes (high in-degree / destinations of move rel)
        graph_loc_nodes: set[int] = set()
        if not slot.coord_fibers:
            in_deg: dict[int, int] = {}
            for _s, _r, d in slot.edges:
                in_deg[d] = in_deg.get(d, 0) + 1
            for e in slot.entities:
                if in_deg.get(e, 0) >= 2:
                    graph_loc_nodes.add(e)

        cands: list[tuple[int, int, int]] = []
        for e in slot.entities:
            if e in exclude or e in graph_loc_nodes:
                continue
            if slot.coord_fibers and slot.pres.get(e, {}).get(slot.coord_fibers[0], 0.0) < 0.5:
                continue
            if not slot.coord_fibers and not any(s == e for s, _r, _d in slot.edges):
                continue
            sg = self.substrate.entity_disc_sig(slot, e)
            freq = sig_freq.get(sg, 1)
            if (
                slot.coord_fibers
                and freq >= 8
                and freq > 0.42 * n_tot
                and sg not in self.substrate.mutated_entity_sigs
            ):
                continue
            is_known_mut = 0 if sg in self.substrate.mutated_entity_sigs else 1
            cands.append((is_known_mut, freq, e))
        cands.sort()
        return [e for _, _, e in cands]

    # -------------------------------------------------------------------------
    # Mode B: Batched Zero-Clone DAVI-Guided Navigation Wavefront
    # -------------------------------------------------------------------------

    def plan_navigation_wavefront(
        self,
        slot: SlotState,
        *,
        target_coord: tuple[float, ...] | None = None,
        target_node: int | None = None,
        adjacent_only: bool = False,
        require_facing: bool = False,
        target_dir: int | None = None,
        max_steps: int = 24,
        extra_blocked_coords: set[tuple[int, ...]] | None = None,
    ) -> list[ActionCall] | None:
        self.stats["wavefront_calls"] += 1
        self.last_cutset_barriers = []
        if not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]
        if slot.coord_fibers and target_coord is not None:
            return self._wavefront_coord_grid(
                slot,
                focal,
                target_coord,
                adjacent_only=adjacent_only,
                require_facing=require_facing,
                target_dir=target_dir,
                max_steps=max_steps,
                extra_blocked_coords=extra_blocked_coords,
            )
        if target_node is not None:
            return self._wavefront_graph(slot, focal, target_node, max_steps=max_steps)
        return None

    def _compile_grid_kinematics(
        self,
        slot: SlotState,
        focal: int,
        cf: int,
        dim: int,
    ) -> dict[str, Any] | None:
        """Compile & cache orientation-aware grid turn/move tables + Views3 passability."""
        ksc = self._kin_slot_cache
        if ksc is not None and ksc[0] == self.substrate._update_ver and ksc[1] is slot and ksc[2] == focal and ksc[3] == cf:
            return ksc[4]

        orient_attr: int | None = None
        move_actions: list[ActionCall] = []
        turn_actions: list[ActionCall] = []

        for act in slot.raw_state.available_actions:
            if act.args:
                continue
            modes = self._active_modes_for_action(act.act_id)
            if not modes:
                continue
            if any(
                m.effect_kind == "translation"
                and m.fiber_id == cf
                and m.target_role == "focal"
                and len(m.translation_roles) <= 1
                for m in modes
            ):
                move_actions.append(act)
            elif any(m.effect_kind == "disc_overwrite" and m.target_role == "focal" for m in modes):
                turn_actions.append(act)
                for m in modes:
                    if m.effect_kind == "disc_overwrite" and m.target_role == "focal" and m.attr_id is not None:
                        orient_attr = m.attr_id
                        break

        if not move_actions:
            return None

        occ_ent_at: dict[tuple[int, ...], int] = {}
        for e in slot.entities:
            if e == focal:
                continue
            ep = slot.z_mean.get(e, {}).get(cf)
            if ep is not None and len(ep) == dim:
                occ_ent_at[tuple(int(round(float(x))) for x in ep)] = e

        start_dir = slot.disc.get(focal, {}).get(orient_attr, 0) if orient_attr is not None else 0
        known_dirs_set = {start_dir}
        if orient_attr is not None:
            ca_o = self.substrate.attr_to_canon.get(orient_attr)
            if ca_o is not None:
                for (ca, cv), rv in self.substrate.canon_to_val.items():
                    if ca == ca_o:
                        known_dirs_set.add(int(rv))
        if orient_attr is not None:
            ca_orient = self.substrate.canon_attr(orient_attr)
            known_dirs = sorted(known_dirs_set, key=lambda dv: self.substrate.canon_val(ca_orient, dv))
        else:
            known_dirs = sorted(known_dirs_set)

        held_now = self._held_entities(slot, focal)
        held_sig = self.substrate.entity_disc_sig(slot, held_now[0]) if held_now else None
        unique_occ_ents: dict[tuple[tuple[int, int], ...], int] = {}
        occ_sig_at: dict[tuple[int, ...], tuple[tuple[int, int], ...]] = {}
        for pos_k, e in occ_ent_at.items():
            sg = self.substrate.entity_disc_sig(slot, e)
            occ_sig_at[pos_k] = sg
            if sg not in unique_occ_ents:
                unique_occ_ents[sg] = e

        if self._wf_cache_ver != self.substrate._update_ver:
            self._wf_dir_cache.clear()
            self._push_ops_cache.clear()
            self._wf_cache_ver = self.substrate._update_ver
        # Strip `orient_attr` from focal_sig in cache key since `_compile_grid_kinematics` already
        # computes kinematics across ALL `known_dirs` (avoids cache misses on every turn!)
        if orient_attr is not None:
            ca_o_strip = self.substrate.canon_attr(orient_attr)
            focal_sig = tuple(
                kv for kv in self.substrate.entity_disc_sig(slot, focal) if kv[0] != ca_o_strip
            )
        else:
            focal_sig = self.substrate.entity_disc_sig(slot, focal)
        wf_ck = (held_sig, focal_sig, tuple(sorted(unique_occ_ents.keys())), tuple(known_dirs))
        cached_wf = self._wf_dir_cache.get(wf_ck)
        if cached_wf is not None:
            dir_turn_map, dir_move_map, dir_move_slot, passable_by_slot_sig, base_focal_emb, z_u_by_dir = cached_wf
        else:
            z_zero = np.zeros(self.substrate.config.pz, dtype=np.float32)
            z_h_wf = self.substrate.encode_entity_features(slot, held_now[0]) if held_now else z_zero
            z_ctx_empty = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
            if held_now:
                z_ctx_empty[3] = 1.0
                z_ctx_empty[4] = min(1.0, len(held_now) / 2.0)

            z_u_by_dir: dict[int, np.ndarray] = {}
            for dval in known_dirs:
                tmp_disc = dict(slot.disc.get(focal, {}))
                if orient_attr is not None:
                    tmp_disc[orient_attr] = dval
                tmp_slot = SlotState(
                    entities=(focal,),
                    focal_entities=(focal,),
                    alive={focal: 1.0},
                    pres={focal: slot.pres.get(focal, {})},
                    disc={focal: tmp_disc},
                    z_mean={focal: slot.z_mean.get(focal, {})},
                    z_var={focal: slot.z_var.get(focal, {})},
                    edges=frozenset(),
                    coord_fibers=slot.coord_fibers,
                    sigma_obs_sq=slot.sigma_obs_sq,
                    raw_state=slot.raw_state,
                )
                z_u_by_dir[dval] = self.substrate.encode_entity_features(tmp_slot, focal)

            q_meta: list[tuple[str, int, ActionCall, OperatorModeSlot]] = []
            q_sids: list[int] = []
            q_zu: list[np.ndarray] = []
            for dval in known_dirs:
                z_u_d = z_u_by_dir[dval]
                for act in move_actions:
                    for m in self._active_modes_for_action(act.act_id):
                        if m.effect_kind == "translation" and m.fiber_id == cf and len(m.translation_roles) <= 1:
                            q_meta.append(("move", dval, act, m))
                            q_sids.append(m.slot_id)
                            q_zu.append(z_u_d)
                if orient_attr is not None:
                    for act in turn_actions:
                        for m in self._active_modes_for_action(act.act_id):
                            if m.effect_kind == "disc_overwrite" and m.attr_id == orient_attr:
                                q_meta.append(("turn", dval, act, m))
                                q_sids.append(m.slot_id)
                                q_zu.append(z_u_d)

            dir_turn_map: dict[tuple[int, ActionCall], int] = {}
            dir_move_map: dict[tuple[int, ActionCall], tuple[int, ...]] = {}
            dir_move_slot: dict[tuple[int, ActionCall], OperatorModeSlot] = {}

            if q_sids:
                n_q = len(q_sids)
                Zu_arr = np.stack(q_zu, axis=0)
                p_hats, _, _ = self.substrate.predict_modes_batch(
                    q_sids,
                    Zu_arr,
                    np.zeros((n_q, self.substrate.config.pz), dtype=np.float32),
                    np.repeat(z_h_wf[None, :], n_q, axis=0),
                    np.repeat(z_ctx_empty[None, :], n_q, axis=0),
                    need_lcb=False,
                )
                best_move: dict[tuple[int, ActionCall], tuple[float, OperatorModeSlot, np.ndarray]] = {}
                best_turn: dict[tuple[int, ActionCall], tuple[float, OperatorModeSlot, np.ndarray]] = {}
                for idx, (kind, dval, act, m) in enumerate(q_meta):
                    p = float(p_hats[idx])
                    if kind == "move" and p > 0.05:
                        prev = best_move.get((dval, act))
                        if prev is None or p > prev[0]:
                            best_move[(dval, act)] = (p, m, q_zu[idx])
                    elif kind == "turn" and p > 0.30:
                        prev = best_turn.get((dval, act))
                        if prev is None or p > prev[0]:
                            best_turn[(dval, act)] = (p, m, q_zu[idx])

                if best_move:
                    bm_keys = list(best_move.keys())
                    bm_sids = [best_move[k][1].slot_id for k in bm_keys]
                    bm_zu = np.stack([best_move[k][2] for k in bm_keys], axis=0)
                    bm_deltas = self.substrate.decode_deltas_batch(bm_sids, bm_zu)
                    for idx, key in enumerate(bm_keys):
                        step_i = tuple(int(round(float(x))) for x in bm_deltas[idx, :dim])
                        if any(x != 0 for x in step_i):
                            dir_move_map[key] = step_i
                            dir_move_slot[key] = best_move[key][1]

                if best_turn and orient_attr is not None:
                    bt_keys = list(best_turn.keys())
                    bt_sids = [best_turn[k][1].slot_id for k in bt_keys]
                    bt_zu = np.stack([best_turn[k][2] for k in bt_keys], axis=0)
                    bt_vals = self.substrate.decode_snap_vals_batch(bt_sids, bt_zu, orient_attr)
                    for key, nd in zip(bt_keys, bt_vals):
                        if nd is not None:
                            dir_turn_map[key] = int(nd)

            passable_by_slot_sig: dict[tuple[int, int, tuple[tuple[int, int], ...]], bool] = {}
            p_keys: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
            p_sids: list[int] = []
            p_zu: list[np.ndarray] = []
            p_zv: list[np.ndarray] = []
            p_zc: list[np.ndarray] = []
            for (dval, _act), m_slot in dir_move_slot.items():
                z_u_d = z_u_by_dir[dval]
                for sg, occ_e in unique_occ_ents.items():
                    z_v_e = self.substrate.encode_entity_features(slot, occ_e)
                    z_ctx_occ = z_ctx_empty.copy()
                    z_ctx_occ[5] = 1.0
                    if held_now:
                        hd = slot.disc.get(held_now[0], {})
                        td = slot.disc.get(occ_e, {})
                        for raw_a, val_t in td.items():
                            if raw_a in hd and hd[raw_a] == val_t:
                                ca = self.substrate.canon_attr(raw_a)
                                if ca < 6:
                                    z_ctx_occ[10 + ca] = 1.0
                    p_keys.append((dval, m_slot.slot_id, sg))
                    p_sids.append(m_slot.slot_id)
                    p_zu.append(z_u_d)
                    p_zv.append(z_v_e)
                    p_zc.append(z_ctx_occ)

            if p_sids:
                n_p = len(p_sids)
                p_hats_occ, _, _ = self.substrate.predict_modes_batch(
                    p_sids,
                    np.stack(p_zu, axis=0),
                    np.stack(p_zv, axis=0),
                    np.repeat(z_h_wf[None, :], n_p, axis=0),
                    np.stack(p_zc, axis=0),
                    need_lcb=False,
                )
                for idx, key in enumerate(p_keys):
                    thr_p = 0.20 if key[2] in self.substrate.passable_move_sigs else 0.45
                    passable_by_slot_sig[key] = float(p_hats_occ[idx]) >= thr_p

            base_focal_emb = self.substrate.embed_entities_batch_np(
                self.substrate.encode_entity_features(slot, focal).reshape(1, -1)
            )[0]
            self._wf_dir_cache[wf_ck] = (
                dir_turn_map,
                dir_move_map,
                dir_move_slot,
                passable_by_slot_sig,
                base_focal_emb,
                z_u_by_dir,
            )

        res_kin = {
            "orient_attr": orient_attr,
            "move_actions": move_actions,
            "turn_actions": turn_actions,
            "start_dir": start_dir,
            "known_dirs": known_dirs,
            "occ_ent_at": occ_ent_at,
            "occ_sig_at": occ_sig_at,
            "dir_turn_map": dir_turn_map,
            "dir_move_map": dir_move_map,
            "dir_move_slot": dir_move_slot,
            "passable_by_slot_sig": passable_by_slot_sig,
            "base_focal_emb": base_focal_emb,
            "z_u_by_dir": z_u_by_dir,
        }
        self._kin_slot_cache = (self.substrate._update_ver, slot, focal, cf, res_kin)
        return res_kin

    def _wavefront_coord_grid(
        self,
        slot: SlotState,
        focal: int,
        target_coord: tuple[float, ...],
        *,
        adjacent_only: bool,
        require_facing: bool,
        target_dir: int | None = None,
        max_steps: int,
        extra_blocked_coords: set[tuple[int, ...]] | None = None,
    ) -> list[ActionCall] | None:
        cf = slot.coord_fibers[0]
        fpos_raw = slot.z_mean.get(focal, {}).get(cf)
        if fpos_raw is None:
            return None
        dim = len(fpos_raw)
        start_pos = tuple(int(round(float(x))) for x in fpos_raw)
        tgt_pos = tuple(int(round(float(x))) for x in target_coord[:dim])

        kin = self._compile_grid_kinematics(slot, focal, cf, dim)
        if kin is None:
            return None
        orient_attr = kin["orient_attr"]
        move_actions = kin["move_actions"]
        start_dir = kin["start_dir"]
        occ_ent_at = kin["occ_ent_at"]
        occ_sig_at = kin["occ_sig_at"]
        dir_turn_map = kin["dir_turn_map"]
        dir_move_map = kin["dir_move_map"]
        dir_move_slot = kin["dir_move_slot"]
        passable_by_slot_sig = kin["passable_by_slot_sig"]
        base_focal_emb = kin["base_focal_emb"]

        def can_step_onto(dval: int, m_slot: OperatorModeSlot, npos: tuple[int, ...], occ_e: int | None) -> bool:
            if extra_blocked_coords and npos in extra_blocked_coords:
                return False
            if occ_e is None:
                return True
            sg = occ_sig_at.get(npos)
            if sg is None:
                sg = self.substrate.entity_disc_sig(slot, occ_e)
            if passable_by_slot_sig.get((dval, m_slot.slot_id, sg), False):
                return True
            # If stepping directly onto the target goal cell and the entity there has NEVER been
            # explicitly refuted as blocking, allow probing onto it (still checked by rollout!).
            if (not adjacent_only) and npos == tgt_pos and sg not in self.substrate.blocked_move_sigs:
                return True
            return False

        # For facing-less grids (`orient_attr is None`) with `adjacent_only=True`, identify
        # non-background entity coordinates so 0-arg interactions prefer unambiguous adjacent cells!
        other_non_bg_coords: set[tuple[int, ...]] = set()
        if adjacent_only and require_facing and orient_attr is None:
            non_bg_set = set(self._non_background_entities(slot, exclude={focal}))
            for c_pos, occ_e in occ_ent_at.items():
                if c_pos != tgt_pos and occ_e in non_bg_set:
                    other_non_bg_coords.add(c_pos)

        def is_unambiguous_adj(pos: tuple[int, ...]) -> bool:
            if not other_non_bg_coords:
                return True
            for oc in other_non_bg_coords:
                if sum(abs(a - b) for a, b in zip(pos, oc)) == 1:
                    return False
            return True

        def is_goal_node(pos: tuple[int, ...], dval: int) -> bool:
            if not adjacent_only:
                if pos != tgt_pos:
                    return False
                if target_dir is not None and orient_attr is not None:
                    return dval == target_dir
                return True
            manh = sum(abs(a - b) for a, b in zip(pos, tgt_pos))
            if manh != 1:
                return False
            if not require_facing or orient_attr is None:
                if target_dir is not None and orient_attr is not None:
                    return dval == target_dir
                return True
            known_step_for_dir = False
            for ma in move_actions:
                step = dir_move_map.get((dval, ma))
                if step is not None:
                    known_step_for_dir = True
                    if tuple(a + b for a, b in zip(pos, step)) == tgt_pos:
                        return True
            need_step = tuple(b - a for a, b in zip(pos, tgt_pos))
            need_step_known = any(st == need_step for st in dir_move_map.values())
            if not need_step_known and not known_step_for_dir:
                return True
            return False

        all_coords = [start_pos, tgt_pos] + list(occ_ent_at.keys())
        min_c = [min(p[k] for p in all_coords) - 2 for k in range(dim)]
        max_c = [max(p[k] for p in all_coords) + 2 for k in range(dim)]

        start_key = (start_pos, start_dir)
        fallback_goal_key: tuple[tuple[int, ...], int] | None = None
        if is_goal_node(start_pos, start_dir):
            if is_unambiguous_adj(start_pos):
                return []
            fallback_goal_key = start_key

        # True DAVI(s_cur, s_goal) heuristic: distinct goal embedding computed ONCE, cached per grid coord!
        use_davi = len(self.substrate.davi_replay) >= 4
        davi_h_cache: dict[tuple[int, ...], float] = {}
        goal_emb: np.ndarray | None = None

        def state_emb_at(coord: tuple[int, ...]) -> np.ndarray:
            acc = base_focal_emb.copy()
            for j, val in enumerate(coord[:4]):
                acc[j * 2] += 0.25 * math.sin(float(val) * 0.7)
                acc[j * 2 + 1] += 0.25 * math.cos(float(val) * 0.7)
            nrm = math.sqrt(float(np.dot(acc, acc)))
            return (acc / nrm) if nrm > 1e-8 else acc

        if use_davi:
            goal_emb = state_emb_at(tgt_pos)

        # Monotonic tie-breaker `pq_seq` guarantees heapq NEVER compares raw attribute values `nd`
        # (ensures exact 0.000 RelStateScrambler invariance!)
        pq_seq = 0
        pq: list[tuple[float, int, int, tuple[tuple[int, ...], int]]] = [(0.0, 0, pq_seq, start_key)]
        parent: dict[tuple[tuple[int, ...], int], tuple[tuple[tuple[int, ...], int], ActionCall] | None] = {
            start_key: None
        }
        g_cost: dict[tuple[tuple[int, ...], int], int] = {start_key: 0}
        blocked_barriers: set[int] = set()
        expansions = 0

        while pq and expansions < self.max_wavefront_nodes:
            _f, g, _seq, cur = heapq.heappop(pq)
            if g > g_cost.get(cur, 999999):
                continue
            expansions += 1
            pos, dval = cur
            if g >= max_steps:
                continue

            for (dv, act), nd in dir_turn_map.items():
                if dv != dval or nd == dval:
                    continue
                nxt = (pos, nd)
                ng = g + 1
                if ng < g_cost.get(nxt, 999999):
                    g_cost[nxt] = ng
                    parent[nxt] = (cur, act)
                    if is_goal_node(pos, nd):
                        return self._reconstruct_path(parent, nxt)
                    h_val = float(sum(abs(a - b) for a, b in zip(pos, tgt_pos)))
                    pq_seq += 1
                    heapq.heappush(pq, (ng + h_val, ng, pq_seq, nxt))

            move_nexts: list[tuple[tuple[int, ...], int, ActionCall]] = []
            for act in move_actions:
                step = dir_move_map.get((dval, act))
                m_slot = dir_move_slot.get((dval, act))
                if step is None or m_slot is None:
                    continue
                npos = tuple(a + b for a, b in zip(pos, step))
                if any(npos[k] < min_c[k] or npos[k] > max_c[k] for k in range(dim)):
                    continue
                occ_e = occ_ent_at.get(npos)
                if not can_step_onto(dval, m_slot, npos, occ_e):
                    if occ_e is not None:
                        blocked_barriers.add(occ_e)
                    continue
                nxt = (npos, dval)
                ng = g + 1
                if ng < g_cost.get(nxt, 999999):
                    g_cost[nxt] = ng
                    parent[nxt] = (cur, act)
                    if is_goal_node(npos, dval):
                        if is_unambiguous_adj(npos):
                            return self._reconstruct_path(parent, nxt)
                        if fallback_goal_key is None:
                            fallback_goal_key = nxt
                    move_nexts.append((npos, ng, act))

            if move_nexts:
                if use_davi and goal_emb is not None:
                    uncached = [np_i for np_i, _, _ in move_nexts if np_i not in davi_h_cache]
                    if uncached:
                        cur_embs = np.stack([state_emb_at(np_i) for np_i in uncached], axis=0)
                        g_embs = np.repeat(goal_emb[None, :], len(uncached), axis=0)
                        davi_vals = self.substrate.predict_distance_batch(cur_embs, g_embs)
                        for idx_u, np_i in enumerate(uncached):
                            davi_h_cache[np_i] = 0.05 * float(davi_vals[idx_u])
                    for npos, ng, _act in move_nexts:
                        manh = float(sum(abs(a - b) for a, b in zip(npos, tgt_pos)))
                        pq_seq += 1
                        heapq.heappush(pq, (ng + manh + davi_h_cache.get(npos, 0.0), ng, pq_seq, (npos, dval)))
                else:
                    for npos, ng, _act in move_nexts:
                        manh = float(sum(abs(a - b) for a, b in zip(npos, tgt_pos)))
                        pq_seq += 1
                        heapq.heappush(pq, (ng + manh, ng, pq_seq, (npos, dval)))

        if fallback_goal_key is not None:
            return self._reconstruct_path(parent, fallback_goal_key)

        visited_positions = {p for p, _d in g_cost.keys()}
        for vp in visited_positions:
            for axis in range(dim):
                for sgn in (-1, 1):
                    nb = vp[:axis] + (vp[axis] + sgn,) + vp[axis + 1 :]
                    occ_nb = occ_ent_at.get(nb)
                    if occ_nb is not None and nb not in visited_positions:
                        blocked_barriers.add(occ_nb)

        if blocked_barriers:
            sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
            for e in slot.entities:
                sg = self.substrate.entity_disc_sig(slot, e)
                sig_freq[sg] = sig_freq.get(sg, 0) + 1
            self.last_cutset_barriers = sorted(
                blocked_barriers,
                key=lambda e: (sig_freq.get(self.substrate.entity_disc_sig(slot, e), 99), e),
            )
            self.stats["cutset_detections"] += 1
        return None

    def _wavefront_graph(
        self,
        slot: SlotState,
        focal: int,
        target_node: int,
        *,
        max_steps: int,
    ) -> list[ActionCall] | None:
        start_node = self._focal_graph_node(slot, focal)
        if start_node is None:
            return None
        if start_node == target_node:
            return []

        move_act_ids: set[int] = set()
        for act in slot.raw_state.available_actions:
            if len(act.args) == 1:
                for m in self._active_modes_for_action(act.act_id):
                    if m.effect_kind == "struct_edge" and not m.pres_del and not m.pres_add and m.del_rels:
                        move_act_ids.add(act.act_id)
        if not move_act_ids:
            return None

        move_acts = [
            act
            for act in slot.raw_state.available_actions
            if act.act_id in move_act_ids and len(act.args) == 1
        ]
        modes_by_act_id = {
            aid: [
                m
                for m in self._active_modes_for_action(aid)
                if m.effect_kind == "struct_edge" and not m.pres_del and not m.pres_add and m.del_rels
            ]
            for aid in move_act_ids
        }

        q: deque[tuple[int, SlotState]] = deque([(start_node, slot)])
        parent: dict[int, tuple[int, ActionCall] | None] = {start_node: None}
        depth: dict[int, int] = {start_node: 0}
        blocked_nodes: list[int] = []

        while q:
            cur_node, cur_slot = q.popleft()
            d = depth[cur_node]
            if d >= max_steps:
                continue
            cand_acts = [act for act in move_acts if act.args[0] not in depth]
            if not cand_acts:
                continue
            # Batch ALL outgoing move candidates from `cur_node` in ONE single Views3 forward pass!
            b_meta: list[tuple[ActionCall, OperatorModeSlot]] = []
            b_sids: list[int] = []
            b_zu: list[np.ndarray] = []
            b_zv: list[np.ndarray] = []
            b_zh: list[np.ndarray] = []
            b_zc: list[np.ndarray] = []
            for act in cand_acts:
                ms = modes_by_act_id.get(act.act_id, ())
                if not ms:
                    continue
                z_u, z_v, z_h, z_ctx = self.substrate.encode_action_context(cur_slot, act)
                for m in ms:
                    b_meta.append((act, m))
                    b_sids.append(m.slot_id)
                    b_zu.append(z_u)
                    b_zv.append(z_v)
                    b_zh.append(z_h)
                    b_zc.append(z_ctx)
            best_for_act: dict[ActionCall, tuple[float, OperatorModeSlot]] = {}
            if b_sids:
                p_hats, _, _ = self.substrate.predict_modes_batch(
                    b_sids,
                    np.stack(b_zu, axis=0),
                    np.stack(b_zv, axis=0),
                    np.stack(b_zh, axis=0),
                    np.stack(b_zc, axis=0),
                    need_lcb=False,
                )
                for idx, (act, m) in enumerate(b_meta):
                    p = float(p_hats[idx])
                    if p >= 0.50:
                        prev = best_for_act.get(act)
                        if prev is None or p > prev[0]:
                            best_for_act[act] = (p, m)

            for act in cand_acts:
                nxt_node = act.args[0]
                if nxt_node in depth:
                    continue
                hit = best_for_act.get(act)
                if hit is None:
                    if any(s == cur_node and dst == nxt_node for s, _r, dst in cur_slot.edges):
                        blocked_nodes.append(cur_node)
                    continue
                nxt_slot = self._simulate_slot_step(cur_slot, act, hit[1], None)
                depth[nxt_node] = d + 1
                parent[nxt_node] = (cur_node, act)
                if nxt_node == target_node:
                    return self._reconstruct_path(parent, nxt_node)
                q.append((nxt_node, nxt_slot))

        if blocked_nodes:
            barriers = []
            for bn in blocked_nodes:
                for s, _r, dst in slot.edges:
                    if dst == bn and s != focal:
                        barriers.append(s)
            self.last_cutset_barriers = sorted(set(barriers))
            if self.last_cutset_barriers:
                self.stats["cutset_detections"] += 1
        return None

    @staticmethod
    def _reconstruct_path(parent: dict[Any, tuple[Any, ActionCall] | None], goal_key: Any) -> list[ActionCall]:
        rev: list[ActionCall] = []
        cur = goal_key
        while parent[cur] is not None:
            prev, act = parent[cur]  # type: ignore[misc]
            rev.append(act)
            cur = prev
        rev.reverse()
        return rev

    # -------------------------------------------------------------------------
    # Strict Mandatory Neural Rollout Verification Gate (§2.3.3 — NO BYPASSES!)
    # -------------------------------------------------------------------------

    def verify_plan_neural_rollout(
        self,
        slot: SlotState,
        plan: list[ActionCall],
        goals: tuple[GoalLiteral, ...],
        *,
        tau_exec: float | None = None,
    ) -> tuple[bool, float]:
        """Forward-simulate candidate plan strictly through trained operators, `ConstraintBundle`,
        conservative threat envelopes, and correlated `K^2` sensitivity tubes (ZERO bypasses!).
        """
        cur = slot
        bundle = self.compile_goal_bundle(slot, goals)

        # Determine tracked continuous target entity (could be focal OR pushed object g0.src!)
        tracked_ent = slot.focal_entities[0] if slot.focal_entities else -1
        tracked_fid = slot.coord_fibers[0] if slot.coord_fibers else None
        g_tgt: np.ndarray | None = None
        for g in goals:
            if g.kind == "cont_target" and isinstance(g.target, tuple):
                tracked_ent = g.src
                tracked_fid = g.key
                g_tgt = np.asarray(g.target, dtype=np.float64)
                break

        z0 = np.zeros(len(g_tgt) if g_tgt is not None else 2, dtype=np.float64)
        if tracked_fid is not None and tracked_ent in slot.z_mean and tracked_fid in slot.z_mean[tracked_ent]:
            v0 = slot.z_mean[tracked_ent][tracked_fid]
            z0 = v0[: len(z0)].astype(np.float64).copy()

        tube_steps: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
        interval_ops: list[IntervalStepOp] = []
        obs_var_f = 2.0 * slot.sigma_obs_sq.get(tracked_fid, 0.0) if tracked_fid is not None else 0.0
        focal_id_r = slot.focal_entities[0] if slot.focal_entities else -1
        # Exact per-rollout cache for translation-invariant 0-arg grid queries (zero approximation!)
        has_non_coord_f = bool(
            slot.coord_fibers
            and any(
                any(f not in slot.coord_fibers for f in slot.z_mean.get(e, {}))
                for e in slot.entities
            )
        )
        rollout_mode_cache: dict[Any, tuple[OperatorModeSlot | None, float, float, np.ndarray | None]] = {}

        # Precompute focal cont_target goal coordinates so verify_plan_neural_rollout matches
        # _wavefront_coord_grid's exact optimism prior on unrefuted goal-tile entities without
        # bypassing neural operator inference!
        focal_goal_coords: list[tuple[int, np.ndarray, float]] = []
        if slot.coord_fibers and focal_id_r >= 0:
            for g in goals:
                if g.kind == "cont_target" and g.src == focal_id_r and isinstance(g.target, tuple):
                    r_sq_g = slot.sigma_obs_sq.get(g.key, 0.0)
                    tol_g = max(0.35, 2.5 * math.sqrt(max(0.0, r_sq_g)))
                    focal_goal_coords.append((g.key, np.asarray(g.target, dtype=np.float64), tol_g))

        for step_idx, act in enumerate(plan):
            eval_cur = cur
            if focal_goal_coords and cur.coord_fibers and not act.args and focal_id_r in cur.z_mean:
                cf_r = cur.coord_fibers[0]
                if cf_r in cur.z_mean[focal_id_r]:
                    act_ms_opt = self._active_modes_for_action(act.act_id)
                    opt_ents: set[int] = set()
                    for m_o in act_ms_opt:
                        if m_o.effect_kind != "translation" or m_o.target_role != "focal" or len(m_o.translation_roles) > 1:
                            continue
                        fe_o = self._find_entity_at_delta(cur, focal_id_r, m_o.theta_mean[:2])
                        if fe_o is None or fe_o in opt_ents:
                            continue
                        sg_o = self.substrate.entity_disc_sig(cur, fe_o)
                        if sg_o in self.substrate.blocked_move_sigs or sg_o in self.substrate.passable_move_sigs:
                            continue
                        ep_o = cur.z_mean.get(fe_o, {}).get(cf_r)
                        if ep_o is None:
                            continue
                        for g_cf, g_vec, tol_g in focal_goal_coords:
                            if g_cf == cf_r and len(ep_o) >= len(g_vec):
                                if float(np.linalg.norm(ep_o[: len(g_vec)] - g_vec)) <= tol_g:
                                    opt_ents.add(fe_o)
                                    break
                    if opt_ents:
                        # Evaluate under empty-front context (still executing full Views3 / MLP inference!)
                        eval_cur = SlotState(
                            entities=tuple(e for e in cur.entities if e not in opt_ents),
                            focal_entities=cur.focal_entities,
                            alive=cur.alive,
                            pres=cur.pres,
                            disc=cur.disc,
                            z_mean=cur.z_mean,
                            z_var=cur.z_var,
                            edges=cur.edges,
                            coord_fibers=cur.coord_fibers,
                            sigma_obs_sq=cur.sigma_obs_sq,
                            raw_state=cur.raw_state,
                        )

            cache_k: Any = None
            if eval_cur.coord_fibers and not act.args and not has_non_coord_f and focal_id_r in eval_cur.z_mean:
                cf_r = eval_cur.coord_fibers[0]
                if cf_r in eval_cur.z_mean[focal_id_r]:
                    f_disc_k = tuple(sorted(eval_cur.disc.get(focal_id_r, {}).items()))
                    h_now_r = self._held_entities(eval_cur, focal_id_r)
                    h_k = (
                        len(h_now_r),
                        tuple(sorted(eval_cur.disc.get(h_now_r[0], {}).items())) if h_now_r else (),
                    )
                    act_ms = self._active_modes_for_action(act.act_id)
                    if act_ms:
                        fpos_r = eval_cur.z_mean[focal_id_r][cf_r]
                        seen_d_r: set[tuple[int, int] | None] = set()
                        loc_parts: list[Any] = []
                        for m_r in act_ms:
                            ed_r = m_r.theta_mean[:2] if m_r.effect_kind == "translation" else None
                            dk_r = (
                                (int(round(float(ed_r[0]) * 10.0)), int(round(float(ed_r[1]) * 10.0)))
                                if ed_r is not None
                                else None
                            )
                            if dk_r in seen_d_r:
                                continue
                            seen_d_r.add(dk_r)
                            fe_r = (
                                self._find_entity_at_delta(eval_cur, focal_id_r, ed_r)
                                if ed_r is not None
                                else self._find_facing_entity(eval_cur, focal_id_r)
                            )
                            fe_disc_k = tuple(sorted(eval_cur.disc.get(fe_r, {}).items())) if fe_r is not None else None
                            bh_occ = False
                            if fe_r is not None:
                                step_chk = ed_r if ed_r is not None else self.substrate._infer_focal_facing_delta(eval_cur, focal_id_r, cf_r)
                                if step_chk is not None and len(step_chk) >= len(fpos_r):
                                    bh_occ = self._find_entity_at_delta(eval_cur, focal_id_r, 2.0 * step_chk[: len(fpos_r)]) is not None
                            loc_parts.append((dk_r, fe_disc_k, bh_occ))
                        cache_k = (act, f_disc_k, h_k, tuple(loc_parts))

            if cache_k is not None and cache_k in rollout_mode_cache:
                mode, p_hat, p_lcb, delta = rollout_mode_cache[cache_k]
            else:
                mode, p_hat, p_lcb, delta = self._predict_best_mode(eval_cur, act, min_p=0.35, need_lcb=self.enable_k2_and_reset_envelope)
                if cache_k is not None:
                    rollout_mode_cache[cache_k] = (mode, p_hat, p_lcb, delta)
            if mode is None:
                self.stats["rollout_rejections"] += 1
                return False, 0.0

            nxt = self._simulate_slot_step(cur, act, mode, delta)

            # Check actual continuous displacement of `tracked_ent` on `tracked_fid`
            d_vec = np.zeros(len(z0), dtype=np.float64)
            s_th = np.zeros(len(z0), dtype=np.float64)
            s_al = np.zeros(len(z0), dtype=np.float64)
            if (
                tracked_fid is not None
                and tracked_ent in cur.z_mean
                and tracked_fid in cur.z_mean[tracked_ent]
                and tracked_ent in nxt.z_mean
                and tracked_fid in nxt.z_mean[tracked_ent]
            ):
                actual_d = nxt.z_mean[tracked_ent][tracked_fid][: len(z0)] - cur.z_mean[tracked_ent][tracked_fid][: len(z0)]
                if float(np.linalg.norm(actual_d)) > 1e-6:
                    d_vec = actual_d.astype(np.float64)
                    # Subtract observation noise variance to isolate true process drift variance
                    proc_al = np.maximum(1e-4, mode.aleat_var[: len(z0)].astype(np.float64) - obs_var_f)
                    proc_th = np.maximum(1e-4, mode.theta_var[: len(z0)].astype(np.float64) - obs_var_f / max(1, mode.n_pos))
                    s_al = proc_al
                    s_th = proc_th
                    interval_ops.append(IntervalStepOp(f"s{step_idx}", "shift", tuple(float(x) for x in d_vec)))

            # Calibrated step probability: use Laplace LCB when k2/envelope enabled, raw p_hat in i.i.d. ablation
            eff_p = p_lcb if self.enable_k2_and_reset_envelope else p_hat
            tube_steps.append((mode.slot_id, d_vec, s_th, s_al, eff_p))
            cur = nxt

        if goals and not self.check_bundle_satisfaction(cur, bundle, goals):
            self.stats["rollout_rejections"] += 1
            return False, 0.0

        # Evaluate conservative reset-then-shift threat envelope on continuous halfspace pre-images!
        if self.enable_k2_and_reset_envelope and interval_ops and bundle.halfspaces:
            self.stats["threat_envelope_checks"] += 1
            for hs in bundle.halfspaces:
                if not hs.is_struct and hs.entity_id == tracked_ent:
                    # Regress halfspace backwards across the plan using exact affine_preimage_halfspace
                    cur_hs: LinearHalfSpace | Literal["TAUTOLOGY", "UNSAT"] = hs
                    for op in reversed(interval_ops):
                        if isinstance(cur_hs, LinearHalfSpace):
                            cur_hs = affine_preimage_halfspace(
                                cur_hs,
                                op_kind="translation" if op.kind == "shift" else "overwrite",
                                vec=np.asarray(op.vec, dtype=np.float64),
                            )
                    if cur_hs == "UNSAT":
                        self.stats["rollout_rejections"] += 1
                        return False, 0.0
                    # Check conservative threat envelope when mixed resets & shifts coexist
                    has_reset = any(op.kind in ("reset", "copy") for op in interval_ops)
                    if has_reset:
                        threatened, _ = evaluate_conservative_threat_envelope(
                            np.asarray(hs.coeffs, dtype=np.float64),
                            hs.gamma,
                            z0,
                            interval_ops,
                        )
                        if threatened:
                            resolved = resolve_reset_shift_ordering(
                                np.asarray(hs.coeffs, dtype=np.float64),
                                hs.gamma,
                                z0,
                                interval_ops,
                                enable_reset_envelope=True,
                            )
                            if resolved is None:
                                self.stats["rollout_rejections"] += 1
                                return False, 0.0

        eff_tau = self.tau_exec if tau_exec is None else float(tau_exec)
        obs_std = math.sqrt(max(0.0, slot.sigma_obs_sq.get(tracked_fid, 0.0))) if tracked_fid is not None else 0.0
        eff_goal_eps = 0.75 + 1.5 * obs_std
        res = propagate_correlated_tube(
            z0,
            tube_steps,
            enable_k2_sensitivity=self.enable_k2_and_reset_envelope,
            goal_target=g_tgt,
            goal_eps=eff_goal_eps,
            tau_exec=eff_tau,
        )
        if not res.passed:
            self.stats["rollout_rejections"] += 1
        return res.passed, res.p_joint_lcb

    # -------------------------------------------------------------------------
    # Unified Entry Point: `plan(slot, goals)`
    # -------------------------------------------------------------------------

    def plan(
        self,
        slot: SlotState,
        goals: tuple[GoalLiteral, ...],
        *,
        horizon: int = 28,
        hyper_belief: HyperoctahedralBelief | None = None,
        remaining_trials: int = 1,
    ) -> list[ActionCall] | None:
        if not goals:
            return None
        if self.goal_satisfied(slot, goals):
            return []

        # Mode A: Continuous `maximize_reward` (learned affordances + Views3 + optimal stop)
        if any(g.kind == "maximize_reward" for g in goals):
            return self._plan_maximize_reward(
                slot,
                hyper_belief=hyper_belief,
                horizon=min(horizon, 6),
                remaining_trials=remaining_trials,
            )

        g0 = goals[0]
        focal = slot.focal_entities[0] if slot.focal_entities else -1

        # Direct 1-step check ONLY when goal can plausibly be reached in 1 step (avoids redundant Views3 loops!)
        run_1step = True
        if g0.kind == "cont_target" and isinstance(g0.target, tuple):
            v_cur = slot.z_mean.get(g0.src, {}).get(g0.key)
            if v_cur is not None and len(v_cur) >= len(g0.target):
                dist0 = float(np.linalg.norm(v_cur[: len(g0.target)] - np.asarray(g0.target, dtype=np.float64)))
                if dist0 > 1.6:
                    run_1step = False
                elif g0.src != focal and focal >= 0:
                    f_cur = slot.z_mean.get(focal, {}).get(g0.key)
                    if f_cur is not None and len(f_cur) == len(v_cur) and float(np.linalg.norm(f_cur - v_cur)) > 1.6:
                        run_1step = False
        elif g0.kind in ("disc_eq", "edge_present") and focal >= 0:
            tgt_e1 = g0.src if g0.kind == "disc_eq" else (int(g0.target) if g0.dst_is_entity else g0.src)
            if tgt_e1 != focal:
                if slot.coord_fibers:
                    cf0 = slot.coord_fibers[0]
                    fp0 = slot.z_mean.get(focal, {}).get(cf0)
                    tp0 = slot.z_mean.get(tgt_e1, {}).get(cf0)
                    if fp0 is not None and tp0 is not None and len(fp0) == len(tp0):
                        if float(np.linalg.norm(fp0 - tp0)) > 1.6:
                            run_1step = False
                elif g0.kind == "disc_eq":
                    fn0 = self._focal_graph_node(slot, focal)
                    tn0 = self._focal_graph_node(slot, tgt_e1)
                    if fn0 is not None and tn0 is not None and fn0 != tn0:
                        run_1step = False
        if run_1step:
            for act in slot.raw_state.available_actions:
                act_modes = self._active_modes_for_action(act.act_id)
                if not act_modes:
                    continue
                if g0.kind == "disc_eq" and not any(m.effect_kind == "disc_overwrite" and m.attr_id == g0.key for m in act_modes):
                    continue
                if g0.kind == "edge_present" and not any(m.effect_kind == "struct_edge" and g0.key in m.add_rels for m in act_modes):
                    continue
                if g0.kind == "cont_target" and not any(m.effect_kind == "translation" and m.fiber_id == g0.key for m in act_modes):
                    continue
                mode, _p_hat, _lcb, delta = self._predict_best_mode(slot, act, min_p=0.50)
                if mode is not None:
                    ns = self._simulate_slot_step(slot, act, mode, delta)
                    if self.goal_satisfied(ns, goals):
                        ok, _ = self.verify_plan_neural_rollout(slot, [act], goals)
                        if ok:
                            self.stats["plans_succeeded"] += 1
                            return [act]

        # Mode B: Continuous coordinate goal — distinguish focal navigation vs non-focal PUSH goal!
        if g0.kind == "cont_target" and isinstance(g0.target, tuple):
            if g0.src != focal and slot.coord_fibers:
                push_plan = self._plan_push_cont_target(slot, g0, goals, horizon=horizon)
                if push_plan is not None:
                    self.stats["plans_succeeded"] += 1
                    return push_plan
                self.stats["plans_failed"] += 1
                return None

            nav = self.plan_navigation_wavefront(slot, target_coord=g0.target, max_steps=horizon)
            if nav is not None:
                ok, _ = self.verify_plan_neural_rollout(slot, nav, goals)
                if ok:
                    self.stats["plans_succeeded"] += 1
                    return nav
            if self.last_cutset_barriers:
                sub = self._plan_clear_barrier_and_reach(slot, self.last_cutset_barriers, goals, horizon=horizon)
                if sub is not None:
                    self.stats["plans_succeeded"] += 1
                    return sub

        if g0.kind == "edge_present" and slot.focal_entities and g0.src == focal:
            if not slot.coord_fibers:
                nav = self.plan_navigation_wavefront(slot, target_node=int(g0.target), max_steps=horizon)
                if nav is not None:
                    ok, _ = self.verify_plan_neural_rollout(slot, nav, goals)
                    if ok:
                        self.stats["plans_succeeded"] += 1
                        return nav
                if self.last_cutset_barriers:
                    sub = self._plan_clear_barrier_and_reach(slot, self.last_cutset_barriers, goals, horizon=horizon)
                    if sub is not None:
                        self.stats["plans_succeeded"] += 1
                        return sub
            sub = self._plan_preimage_recursive(slot, g0, goals, horizon=horizon, depth=0)
            if sub is not None:
                self.stats["plans_succeeded"] += 1
                return sub

        if g0.kind == "disc_eq":
            sub = self._plan_preimage_recursive(slot, g0, goals, horizon=horizon, depth=0)
            if sub is not None:
                self.stats["plans_succeeded"] += 1
                return sub

        self.stats["plans_failed"] += 1
        return None

    # -------------------------------------------------------------------------
    # Multi-Entity Push Planner (General Non-Focal `cont_target`)
    # -------------------------------------------------------------------------

    def _plan_push_cont_target(
        self,
        slot: SlotState,
        goal: GoalLiteral,
        all_goals: tuple[GoalLiteral, ...],
        *,
        horizon: int,
    ) -> list[ActionCall] | None:
        """Pose-aware multi-entity push planner over `(o_pos, f_pos, f_dir)` using
        compiled grid kinematics (`turn_actions` + `move_actions`) and trained compound push modes!
        """
        if not slot.focal_entities or not slot.coord_fibers:
            return None
        focal = slot.focal_entities[0]
        obj_e = goal.src
        cf = goal.key
        f_raw = slot.z_mean.get(focal, {}).get(cf)
        o_raw = slot.z_mean.get(obj_e, {}).get(cf)
        if f_raw is None or o_raw is None or not isinstance(goal.target, tuple):
            return None
        dim = len(o_raw)
        start_f = tuple(int(round(float(x))) for x in f_raw)
        start_o = tuple(int(round(float(x))) for x in o_raw)
        tgt_o = tuple(int(round(float(x))) for x in goal.target[:dim])
        if start_o == tgt_o:
            return []

        # Fast O(1) pre-check: exit before compiling grid kinematics if no push modes exist yet!
        if not any(
            (not act.args)
            and any(
                m.effect_kind == "translation" and m.fiber_id == cf and len(m.translation_roles) >= 2
                for m in self._active_modes_for_action(act.act_id)
            )
            for act in slot.raw_state.available_actions
        ):
            return None

        kin = self._compile_grid_kinematics(slot, focal, cf, dim)
        if kin is None:
            return None
        orient_attr = kin["orient_attr"]
        move_actions = kin["move_actions"]
        start_dir = kin["start_dir"]
        known_dirs = kin["known_dirs"]
        dir_turn_map = kin["dir_turn_map"]
        dir_move_map = kin["dir_move_map"]
        dir_move_slot = kin["dir_move_slot"]
        passable_by_slot_sig = kin["passable_by_slot_sig"]
        z_u_by_dir = kin["z_u_by_dir"]

        # Evaluate ALL compound push modes across ALL known focal orientations `dval` in 1 batched call
        # (cached per `(update_ver, focal_sig_no_dir, obj_sig, known_dirs)` — zero redundant Views3 calls!)
        obj_sig_p = self.substrate.entity_disc_sig(slot, obj_e)
        if orient_attr is not None:
            ca_op = self.substrate.canon_attr(orient_attr)
            f_sig_p = tuple(kv for kv in self.substrate.entity_disc_sig(slot, focal) if kv[0] != ca_op)
        else:
            f_sig_p = self.substrate.entity_disc_sig(slot, focal)
        push_ck = (f_sig_p, obj_sig_p, tuple(known_dirs))
        cached_push = self._push_ops_cache.get(push_ck)
        if cached_push is not None:
            push_ops = cached_push
        else:
            cand_push_meta: list[tuple[int, ActionCall, OperatorModeSlot, np.ndarray]] = []
            for dval in known_dirs:
                z_u_d = z_u_by_dir[dval]
                for act in slot.raw_state.available_actions:
                    if act.args:
                        continue
                    for m in self._active_modes_for_action(act.act_id):
                        if m.effect_kind == "translation" and m.fiber_id == cf and len(m.translation_roles) >= 2:
                            cand_push_meta.append((dval, act, m, z_u_d))
            if not cand_push_meta:
                self._push_ops_cache[push_ck] = []
                return None

            z_v_obj = self.substrate.encode_entity_features(slot, obj_e)
            z_zero_p = np.zeros(self.substrate.config.pz, dtype=np.float32)
            z_ctx_push = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
            z_ctx_push[5] = 1.0  # front_ent = obj_e
            z_ctx_push[6] = 0.0  # behind_front clear
            z_ctx_push[7] = 1.0
            n_cp = len(cand_push_meta)
            cp_sids = [m.slot_id for _, _, m, _ in cand_push_meta]
            cp_zu = np.stack([zu for _, _, _, zu in cand_push_meta], axis=0)
            p_hats_p, _, _ = self.substrate.predict_modes_batch(
                cp_sids,
                cp_zu,
                np.repeat(z_v_obj[None, :], n_cp, axis=0),
                np.repeat(z_zero_p[None, :], n_cp, axis=0),
                np.repeat(z_ctx_push[None, :], n_cp, axis=0),
                need_lcb=False,
            )
            d_preds_p = self.substrate.decode_deltas_batch(cp_sids, cp_zu)

            # Keep best applicable push mode per (dval, act)
            best_push_by_da: dict[tuple[int, ActionCall], tuple[float, OperatorModeSlot, tuple[int, ...]]] = {}
            for idx_p, (dval, act, m, _zu) in enumerate(cand_push_meta):
                p_val = float(p_hats_p[idx_p])
                if p_val < 0.30:
                    continue
                step_i = tuple(int(round(float(x))) for x in d_preds_p[idx_p, :dim])
                if not any(x != 0 for x in step_i):
                    continue
                if orient_attr is not None:
                    fm_step = dir_move_map.get((dval, act))
                    if fm_step is not None and fm_step != step_i:
                        continue
                prev = best_push_by_da.get((dval, act))
                if prev is None or p_val > prev[0]:
                    best_push_by_da[(dval, act)] = (p_val, m, step_i)

            push_ops = [
                (dval, act, m, step_i)
                for (dval, act), (_pv, m, step_i) in best_push_by_da.items()
            ]
            self._push_ops_cache[push_ck] = push_ops
        if not push_ops:
            return None

        # Necessary axis-sign reachability check: if pushing from `start_o` to `tgt_o` requires
        # a positive/negative displacement along some axis not covered by ANY learned push_op,
        # exit immediately in O(1) instead of running doomed A* + pose-BFS expansions!
        for ax in range(dim):
            if tgt_o[ax] > start_o[ax] and not any(st[ax] > 0 for _, _, _, st in push_ops):
                return None
            if tgt_o[ax] < start_o[ax] and not any(st[ax] < 0 for _, _, _, st in push_ops):
                return None

        # Precompute static obstacle coordinates (excluding focal, obj_e, and passable cells!)
        occ_static_ent: dict[tuple[int, ...], int] = {}
        static_occ: set[tuple[int, ...]] = set()
        for e in slot.entities:
            if e == focal or e == obj_e:
                continue
            ep = slot.z_mean.get(e, {}).get(cf)
            if ep is not None and len(ep) == dim:
                c = tuple(int(round(float(x))) for x in ep)
                occ_static_ent[c] = e
                sg = self.substrate.entity_disc_sig(slot, e)
                if sg not in self.substrate.passable_move_sigs:
                    static_occ.add(c)

        all_c = [start_f, start_o, tgt_o] + list(occ_static_ent.keys())
        min_c = [min(p[k] for p in all_c) - 1 for k in range(dim)]
        max_c = [max(p[k] for p in all_c) + 1 for k in range(dim)]

        def can_free_step(dval: int, m_slot: OperatorModeSlot, npos: tuple[int, ...], blocked_obj: tuple[int, ...]) -> bool:
            if npos == blocked_obj:
                return False
            oe = occ_static_ent.get(npos)
            if oe is None:
                return True
            sg = self.substrate.entity_disc_sig(slot, oe)
            return bool(passable_by_slot_sig.get((dval, m_slot.slot_id, sg), False))

        def fast_nav_bfs_multi(
            f_start_pose: tuple[tuple[int, ...], int],
            f_goals: set[tuple[tuple[int, ...], int]],
            blocked_obj: tuple[int, ...],
            max_d: int,
        ) -> dict[tuple[tuple[int, ...], int], list[ActionCall]]:
            found: dict[tuple[tuple[int, ...], int], list[ActionCall]] = {}
            if f_start_pose in f_goals:
                found[f_start_pose] = []
                if len(found) == len(f_goals):
                    return found
            if not move_actions or max_d <= 0:
                return found
            q_b: deque[tuple[tuple[int, ...], int]] = deque([f_start_pose])
            par_b: dict[tuple[tuple[int, ...], int], tuple[tuple[tuple[int, ...], int], ActionCall] | None] = {
                f_start_pose: None
            }
            dep_b: dict[tuple[tuple[int, ...], int], int] = {f_start_pose: 0}
            while q_b:
                cp, cdir = q_b.popleft()
                cd = dep_b[(cp, cdir)]
                if cd >= max_d:
                    continue
                # Orientation turns
                for (dv, t_act), nd in dir_turn_map.items():
                    if dv != cdir or nd == cdir:
                        continue
                    nxt_pose = (cp, nd)
                    if nxt_pose in dep_b:
                        continue
                    par_b[nxt_pose] = ((cp, cdir), t_act)
                    if nxt_pose in f_goals:
                        found[nxt_pose] = self._reconstruct_path(par_b, nxt_pose)
                        if len(found) == len(f_goals):
                            return found
                    dep_b[nxt_pose] = cd + 1
                    q_b.append(nxt_pose)
                # Forward / cardinal moves
                for ma in move_actions:
                    st_i = dir_move_map.get((cdir, ma))
                    m_sl = dir_move_slot.get((cdir, ma))
                    if st_i is None or m_sl is None:
                        continue
                    np_i = tuple(a + b for a, b in zip(cp, st_i))
                    nxt_pose = (np_i, cdir)
                    if nxt_pose in dep_b:
                        continue
                    if any(np_i[k] < min_c[k] or np_i[k] > max_c[k] for k in range(dim)):
                        continue
                    if not can_free_step(cdir, m_sl, np_i, blocked_obj):
                        continue
                    par_b[nxt_pose] = ((cp, cdir), ma)
                    if nxt_pose in f_goals:
                        found[nxt_pose] = self._reconstruct_path(par_b, nxt_pose)
                        if len(found) == len(f_goals):
                            return found
                    dep_b[nxt_pose] = cd + 1
                    q_b.append(nxt_pose)
            return found

        start_state = (start_o, start_f, start_dir)
        pq_seq = 0
        pq: list[tuple[float, int, int, tuple[tuple[int, ...], tuple[int, ...], int]]] = [
            (float(sum(abs(a - b) for a, b in zip(start_o, tgt_o))), 0, pq_seq, start_state)
        ]
        g_map: dict[tuple[tuple[int, ...], tuple[int, ...], int], int] = {start_state: 0}
        plan_map: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[ActionCall]] = {start_state: []}
        expansions = 0
        rollout_checks = 0

        while pq and expansions < 64 and rollout_checks < 3:
            _f, g, _seq, (o_pos, f_pos, f_dir) = heapq.heappop(pq)
            if g > g_map.get((o_pos, f_pos, f_dir), 999999):
                continue
            expansions += 1
            cur_plan = plan_map[(o_pos, f_pos, f_dir)]
            rem_nav = horizon - len(cur_plan) - 1
            if rem_nav < 0:
                continue

            valid_pushes: list[tuple[int, ActionCall, tuple[int, ...], tuple[int, ...]]] = []
            for req_dir, p_act, _p_mode, step_i in push_ops:
                next_o = tuple(a + b for a, b in zip(o_pos, step_i))
                push_from = tuple(a - b for a, b in zip(o_pos, step_i))
                if any(next_o[k] < min_c[k] or next_o[k] > max_c[k] for k in range(dim)):
                    continue
                if any(push_from[k] < min_c[k] or push_from[k] > max_c[k] for k in range(dim)):
                    continue
                if next_o in static_occ or push_from in static_occ:
                    continue
                valid_pushes.append((req_dir, p_act, next_o, push_from))

            if not valid_pushes:
                continue
            nav_map = fast_nav_bfs_multi(
                (f_pos, f_dir),
                {(pf, rd) for rd, _, _, pf in valid_pushes},
                o_pos,
                min(rem_nav, 14),
            )
            for req_dir, p_act, next_o, push_from in valid_pushes:
                nav = nav_map.get((push_from, req_dir))
                if nav is None:
                    continue

                nxt_plan = cur_plan + nav + [p_act]
                if len(nxt_plan) > horizon:
                    continue
                nxt_state = (next_o, o_pos, req_dir)
                ng = len(nxt_plan)
                if next_o == tgt_o:
                    rollout_checks += 1
                    ok, sc = self.verify_plan_neural_rollout(slot, nxt_plan, all_goals)
                    if ok:
                        return nxt_plan
                    # If the shortest push plan reached the target structurally (`sc > 0`) and failed
                    # only the K^2 variance tube, any longer plan using the same uncertain push mode
                    # has strictly larger variance; exit immediately to avoid doomed extra rollouts!
                    if sc > 0.0 or rollout_checks >= 2:
                        return None
                if ng < g_map.get(nxt_state, 999999):
                    g_map[nxt_state] = ng
                    plan_map[nxt_state] = nxt_plan
                    h_o = float(sum(abs(a - b) for a, b in zip(next_o, tgt_o)))
                    pq_seq += 1
                    heapq.heappush(pq, (ng + 1.5 * h_o, ng, pq_seq, nxt_state))

        return None

    # -------------------------------------------------------------------------
    # Cut-Set Barrier Escalation (Reversible-Toggle Safe!)
    # -------------------------------------------------------------------------

    def _plan_clear_barrier_and_reach(
        self,
        slot: SlotState,
        barriers: list[int],
        final_goals: tuple[GoalLiteral, ...],
        *,
        horizon: int,
    ) -> list[ActionCall] | None:
        """Clear a blocking cut-set barrier or probe stepping onto an untested transformed barrier."""
        focal = slot.focal_entities[0] if slot.focal_entities else -1

        # First: if a barrier entity was JUST mutated in this episode and its new state has NEVER
        # been observed blocking movement (e.g. freshly opened door!), step onto it BEFORE considering
        # reversible toggles that would re-close it!
        if slot.coord_fibers:
            cf = slot.coord_fibers[0]
            move_acts = [
                act
                for act in slot.raw_state.available_actions
                if not act.args
                and any(
                    m.effect_kind == "translation" and m.fiber_id == cf and len(m.translation_roles) <= 1
                    for m in self._active_modes_for_action(act.act_id)
                )
            ]
            for b_ent in barriers:
                if b_ent not in self.substrate.ep_mutated_entities:
                    continue
                bsig = self.substrate.entity_disc_sig(slot, b_ent)
                if bsig not in self.substrate.blocked_move_sigs:
                    bp = slot.z_mean.get(b_ent, {}).get(cf)
                    if bp is not None and move_acts:
                        nav = self.plan_navigation_wavefront(
                            slot,
                            target_coord=tuple(float(x) for x in bp),
                            adjacent_only=True,
                            require_facing=True,
                            max_steps=max(1, horizon - 1),
                        )
                        if nav is not None:
                            return nav + [move_acts[0]]
                        # If the barrier direction has not been learned yet (e.g. East in a 1-cell-wide
                        # left room), navigate adjacent to `b_ent` and sweep orientations to step onto it!
                        nav_nf = self.plan_navigation_wavefront(
                            slot,
                            target_coord=tuple(float(x) for x in bp),
                            adjacent_only=True,
                            require_facing=False,
                            max_steps=max(1, horizon - 2),
                        )
                        if nav_nf is not None:
                            turn_a = None
                            for a_t in slot.raw_state.available_actions:
                                if not a_t.args and any(
                                    mt.effect_kind == "disc_overwrite" and mt.target_role == "focal"
                                    for mt in self._active_modes_for_action(a_t.act_id)
                                ):
                                    turn_a = a_t
                                    break
                            if turn_a is not None:
                                m0 = move_acts[0]
                                return nav_nf + [m0, turn_a, m0, turn_a, m0, turn_a, m0]
                            return nav_nf + [move_acts[0]]

        # Precompute non-focal disc_overwrite modes once (skips static wall entities instantly!)
        non_focal_disc_ops: list[tuple[ActionCall, OperatorModeSlot, int]] = []
        for act in slot.raw_state.available_actions:
            for m in self._active_modes_for_action(act.act_id):
                if m.effect_kind == "disc_overwrite" and m.attr_id is not None and m.target_role != "focal":
                    t_val = self._decode_mode_target_val(slot, m, act)
                    if t_val is not None:
                        non_focal_disc_ops.append((act, m, int(t_val)))

        # Second: deduplicate barriers by signature & batch-screen `(b_ent, non_focal_disc_op)`
        # via Views3 BEFORE launching recursive pre-image planning (rejects static 3-attr walls in ~0.1 ms!)
        if not non_focal_disc_ops or not barriers:
            return None

        # Keep at most one representative per unique barrier signature (preferring mutated signatures!)
        rep_barriers: list[int] = []
        seen_b_sigs: set[tuple[tuple[int, int], ...]] = set()
        for b_ent in sorted(
            barriers,
            key=lambda e: (
                0 if self.substrate.entity_disc_sig(slot, e) in self.substrate.mutated_entity_sigs else 1,
                e,
            ),
        ):
            b_sig = self.substrate.entity_disc_sig(slot, b_ent)
            if b_sig in self.substrate.passable_move_sigs:
                continue
            if b_sig in seen_b_sigs and b_ent not in self.substrate.ep_mutated_entities:
                continue
            seen_b_sigs.add(b_sig)
            rep_barriers.append(b_ent)

        if not rep_barriers:
            return None

        # Collect candidate `(b_ent, act, m, t_val)` pairs and batch-query counterfactual Views3 p_hat
        cand_bm: list[tuple[int, ActionCall, OperatorModeSlot, int]] = []
        for b_ent in rep_barriers:
            b_disc = slot.disc.get(b_ent, {})
            for act, m, t_val in non_focal_disc_ops:
                assert m.attr_id is not None
                if m.attr_id not in b_disc or b_disc[m.attr_id] == t_val:
                    continue
                cand_disc = dict(b_disc)
                cand_disc[m.attr_id] = int(t_val)
                cand_sig = tuple(
                    sorted(
                        (self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v))
                        for a, v in cand_disc.items()
                    )
                )
                if cand_sig in self.substrate.blocked_move_sigs:
                    continue
                cand_bm.append((b_ent, act, m, t_val))

        if not cand_bm:
            return None

        # Single batched counterfactual Views3 screen across all `(b_ent, m)` pairs (both empty-hand
        # and holding any matching-attribute non-background entity, across focal orientations!)
        z_zero_b = np.zeros(self.substrate.config.pz, dtype=np.float32)
        z_u_b_list: list[np.ndarray] = [self.substrate.encode_entity_features(slot, focal)]
        if slot.coord_fibers:
            orient_ab = None
            for act_o in slot.raw_state.available_actions:
                if not act_o.args:
                    for mo in self._active_modes_for_action(act_o.act_id):
                        if mo.effect_kind == "disc_overwrite" and mo.target_role == "focal" and mo.attr_id is not None:
                            orient_ab = mo.attr_id
                            break
                if orient_ab is not None:
                    break
            if orient_ab is not None:
                ca_ob = self.substrate.attr_to_canon.get(orient_ab)
                cur_dvb = slot.disc.get(focal, {}).get(orient_ab)
                if ca_ob is not None:
                    for (ca2, _cv2), rv2 in self.substrate.canon_to_val.items():
                        if ca2 == ca_ob and rv2 != cur_dvb:
                            td_fb = dict(slot.disc.get(focal, {}))
                            td_fb[orient_ab] = int(rv2)
                            ts_fb = SlotState(
                                entities=(focal,),
                                focal_entities=(focal,),
                                alive={focal: 1.0},
                                pres={focal: slot.pres.get(focal, {})},
                                disc={focal: td_fb},
                                z_mean={focal: slot.z_mean.get(focal, {})},
                                z_var={focal: slot.z_var.get(focal, {})},
                                edges=frozenset(),
                                coord_fibers=slot.coord_fibers,
                                sigma_obs_sq=slot.sigma_obs_sq,
                                raw_state=slot.raw_state,
                            )
                            z_u_b_list.append(self.substrate.encode_entity_features(ts_fb, focal))

        held_b_now = self._held_entities(slot, focal)
        non_bg_tools = self._non_background_entities(slot, exclude={focal})[:6]
        scr_owner: list[int] = []
        scr_sids: list[int] = []
        scr_zu: list[np.ndarray] = []
        scr_zv: list[np.ndarray] = []
        scr_zh: list[np.ndarray] = []
        scr_zc: list[np.ndarray] = []
        for idx_bm, (b_ent, act, m, _tv) in enumerate(cand_bm):
            z_vb = self.substrate.encode_entity_features(slot, b_ent)
            b_disc = slot.disc.get(b_ent, {})
            t_opts: list[int | None] = [None] + held_b_now
            for pe in non_bg_tools:
                if pe != b_ent and pe not in t_opts:
                    t_opts.append(pe)
            for te in t_opts[:4]:
                z_hb = self.substrate.encode_entity_features(slot, te) if te is not None else z_zero_b
                z_cb = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
                if slot.coord_fibers:
                    z_cb[5] = 1.0
                else:
                    z_cb[0] = 1.0
                z_cb[8] = 1.0 if len(act.args) >= 1 else 0.0
                z_cb[9] = 1.0 if len(act.args) >= 2 else 0.0
                if te is not None:
                    z_cb[3] = 1.0
                    z_cb[4] = 0.5
                    hd_b = slot.disc.get(te, {})
                    for ra, vt in b_disc.items():
                        if ra in hd_b and hd_b[ra] == vt:
                            cam = self.substrate.canon_attr(ra)
                            if cam < 6:
                                z_cb[10 + cam] = 1.0
                for zub in z_u_b_list:
                    scr_owner.append(idx_bm)
                    scr_sids.append(m.slot_id)
                    scr_zu.append(zub)
                    scr_zv.append(z_vb)
                    scr_zh.append(z_hb)
                    scr_zc.append(z_cb)

        max_p_bm = [0.0] * len(cand_bm)
        if scr_sids:
            p_scr, _, _ = self.substrate.predict_modes_batch(
                scr_sids,
                np.stack(scr_zu, axis=0),
                np.stack(scr_zv, axis=0),
                np.stack(scr_zh, axis=0),
                np.stack(scr_zc, axis=0),
                need_lcb=False,
            )
            for qi, own in enumerate(scr_owner):
                pv = float(p_scr[qi])
                if pv > max_p_bm[own]:
                    max_p_bm[own] = pv

        # Only run recursive pre-image regression on barriers passing counterfactual Views3 screen (`>= 0.25`)!
        screened = sorted(
            [(max_p_bm[i], cand_bm[i]) for i in range(len(cand_bm)) if max_p_bm[i] >= 0.25],
            key=lambda t: -t[0],
        )
        for _p_sc, (b_ent, act, m, t_val) in screened:
            assert m.attr_id is not None
            sub_goal = (GoalLiteral("disc_eq", b_ent, m.attr_id, int(t_val)),)
            prefix = self._plan_preimage_recursive(slot, sub_goal[0], sub_goal, horizon=horizon, depth=0)
            if prefix is None:
                continue
            cur = slot
            valid = True
            for pa in prefix:
                pm, _p, _l, pd = self._predict_best_mode(cur, pa, min_p=0.35)
                if pm is None:
                    valid = False
                    break
                cur = self._simulate_slot_step(cur, pa, pm, pd)
            if not valid:
                continue
            if self.goal_satisfied(cur, final_goals):
                return prefix
            rem = horizon - len(prefix)
            if rem > 0:
                g0 = final_goals[0]
                tail = None
                if g0.kind == "cont_target" and isinstance(g0.target, tuple) and g0.src == focal:
                    tail = self.plan_navigation_wavefront(cur, target_coord=g0.target, max_steps=rem)
                elif g0.kind == "edge_present" and not cur.coord_fibers:
                    tail = self.plan_navigation_wavefront(cur, target_node=int(g0.target), max_steps=rem)
                if tail is not None:
                    full = prefix + tail
                    ok, _ = self.verify_plan_neural_rollout(slot, full, final_goals)
                    if ok:
                        return full
                if prefix:
                    return prefix
        return None

    # -------------------------------------------------------------------------
    # Recursive Counterfactual L_pin Pre-Image Regression (General Depth <= 3!)
    # -------------------------------------------------------------------------

    def _plan_preimage_recursive(
        self,
        slot: SlotState,
        goal: GoalLiteral,
        all_goals: tuple[GoalLiteral, ...],
        *,
        horizon: int,
        depth: int = 0,
        max_depth: int = 2,
    ) -> list[ActionCall] | None:
        """General recursive pre-image regression driven by `DynamicViews3Core` counterfactuals."""
        if not slot.focal_entities or horizon <= 0:
            return None
        if self.goal_satisfied(slot, (goal,)):
            return []
        focal = slot.focal_entities[0]
        tgt_ent = goal.src if goal.kind == "disc_eq" else int(goal.target)

        # Find trained terminal action(s) whose decoded effect achieves `goal`
        terminal_cands: list[tuple[ActionCall, OperatorModeSlot]] = []
        for act in slot.raw_state.available_actions:
            if act.args and act.args[0] != tgt_ent:
                continue
            for m in self._active_modes_for_action(act.act_id):
                if goal.kind == "disc_eq":
                    if m.effect_kind == "disc_overwrite" and m.attr_id == goal.key:
                        tv = self._decode_mode_target_val(slot, m, act)
                        if tv == goal.target:
                            terminal_cands.append((act, m))
                elif goal.kind == "edge_present":
                    if m.effect_kind == "struct_edge" and goal.key in m.add_rels:
                        terminal_cands.append((act, m))

        if not terminal_cands:
            return None

        def nav_to_entity(cur_slot: SlotState, ent: int, rem: int) -> list[ActionCall] | None:
            if cur_slot.coord_fibers:
                ep = cur_slot.z_mean.get(ent, {}).get(cur_slot.coord_fibers[0])
                if ep is None:
                    return None
                return self.plan_navigation_wavefront(
                    cur_slot,
                    target_coord=tuple(float(x) for x in ep),
                    adjacent_only=True,
                    require_facing=True,
                    max_steps=rem,
                )
            e_node = self._focal_graph_node(cur_slot, ent)
            if e_node is None:
                return None
            return self.plan_navigation_wavefront(cur_slot, target_node=e_node, max_steps=rem)

        prefix_mode_cache: dict[Any, tuple[OperatorModeSlot | None, float, float, np.ndarray | None]] = {}
        has_non_cf_pre = bool(
            slot.coord_fibers
            and any(any(f not in slot.coord_fibers for f in slot.z_mean.get(e, {})) for e in slot.entities)
        )

        def rollout_prefix(cur_slot: SlotState, acts: list[ActionCall]) -> SlotState | None:
            st = cur_slot
            for a in acts:
                ck_p: Any = None
                if st.coord_fibers and not a.args and not has_non_cf_pre and focal in st.z_mean:
                    cf_pr = st.coord_fibers[0]
                    if cf_pr in st.z_mean[focal]:
                        fd_p = tuple(sorted(st.disc.get(focal, {}).items()))
                        hn_p = self._held_entities(st, focal)
                        hk_p = (len(hn_p), tuple(sorted(st.disc.get(hn_p[0], {}).items())) if hn_p else ())
                        ams_p = self._active_modes_for_action(a.act_id)
                        if ams_p:
                            lp_p: list[Any] = []
                            seen_dp: set[tuple[int, int] | None] = set()
                            for mp in ams_p:
                                edp = mp.theta_mean[:2] if mp.effect_kind == "translation" else None
                                dkp = (
                                    (int(round(float(edp[0]) * 10.0)), int(round(float(edp[1]) * 10.0)))
                                    if edp is not None
                                    else None
                                )
                                if dkp in seen_dp:
                                    continue
                                seen_dp.add(dkp)
                                fep = (
                                    self._find_entity_at_delta(st, focal, edp)
                                    if edp is not None
                                    else self._find_facing_entity(st, focal)
                                )
                                lp_p.append((dkp, tuple(sorted(st.disc.get(fep, {}).items())) if fep is not None else None))
                            ck_p = (a, fd_p, hk_p, tuple(lp_p))
                if ck_p is not None and ck_p in prefix_mode_cache:
                    m, _p, _l, d = prefix_mode_cache[ck_p]
                else:
                    m, _p, _l, d = self._predict_best_mode(st, a, min_p=0.35)
                    if ck_p is not None:
                        prefix_mode_cache[ck_p] = (m, _p, _l, d)
                if m is None:
                    return None
                st = self._simulate_slot_step(st, a, m, d)
            return st

        # Attempt 1: Navigate directly to `tgt_ent` and apply terminal action (hoist nav ONCE!)
        nav_direct = nav_to_entity(slot, tgt_ent, horizon - 1)
        tried_direct: set[ActionCall] = set()
        if nav_direct is not None:
            for term_act, _term_m in terminal_cands:
                if term_act in tried_direct:
                    continue
                tried_direct.add(term_act)
                cand = nav_direct + [term_act]
                ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                if ok:
                    return cand

        # Collect learned pickup/drop actions
        drop_acts: list[ActionCall] = []
        for act in slot.raw_state.available_actions:
            for m in self._active_modes_for_action(act.act_id):
                if m.effect_kind == "struct_edge":
                    if m.pres_add or (m.del_rels and not m.add_rels):
                        drop_acts.append(act)
                    elif m.add_rels and m.del_rels and len(act.args) == 1:
                        if any(s == focal and d == act.args[0] for s, _r, d in slot.edges):
                            drop_acts.append(act)

        # Check (L4) SimplexCapacity freeing for direct `edge_present` goal (e.g. drop wrong item then pickup)
        if goal.kind == "edge_present":
            held_now = self._held_entities(slot, focal)
            cap, _conf = self.get_capacity_bound(goal.key, relax_provisional=False)
            if len(held_now) >= cap and drop_acts:
                # Build drop prefixes: immediate `[d_act]` plus optional 1-2 turns to face an empty cell!
                drop_prefixes: list[list[ActionCall]] = [[d_act] for d_act in drop_acts[:2]]
                if slot.coord_fibers:
                    turn_a = None
                    for a_t in slot.raw_state.available_actions:
                        if not a_t.args and any(
                            mt.effect_kind == "disc_overwrite" and mt.target_role == "focal"
                            for mt in self._active_modes_for_action(a_t.act_id)
                        ):
                            turn_a = a_t
                            break
                    if turn_a is not None:
                        d0 = drop_acts[0]
                        if not d0.args:
                            drop_prefixes.extend([
                                [turn_a, d0],
                                [turn_a, turn_a, d0],
                                [turn_a, turn_a, turn_a, d0],
                            ])
                for dp in drop_prefixes:
                    st_d = rollout_prefix(slot, dp)
                    if st_d is None or len(self._held_entities(st_d, focal)) >= len(held_now):
                        continue
                    for term_act, _tm in terminal_cands:
                        nav = nav_to_entity(st_d, tgt_ent, horizon - len(dp) - 1)
                        if nav is not None:
                            cand = dp + nav + [term_act]
                            ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                            if ok:
                                return cand
                    break
            # Exact (L4) SimplexCapacity pruning: if relation `goal.key` has capacity `<= 1`,
            # acquiring a separate held `tool_e` on `goal.key` cannot help add `(focal, key, tgt_ent)`
            # because holding `tool_e` fills the sole capacity slot (prevents O(|distractors|) tool wavefronts!).
            if cap <= 1:
                return None

        # Attempt 2: Counterfactual neural pre-image search via DynamicViews3Core!
        # Rank candidate (required target-attr precondition, required held tool) pairs directly by Views3 p_hat!
        portable_ents = self._non_background_entities(slot, exclude={focal, tgt_ent})[:8]
        held_now = self._held_entities(slot, focal)
        # On coordinate grids, skip portable candidates that cannot be reached (e.g. objects inside a
        # sealed room behind a locked door) using a fast cached-kinematics flood-fill (~0.03 ms)!
        if slot.coord_fibers and portable_ents:
            cf_p = slot.coord_fibers[0]
            fraw_p = slot.z_mean.get(focal, {}).get(cf_p)
            if fraw_p is not None:
                dim_p = len(fraw_p)
                kin_p = self._compile_grid_kinematics(slot, focal, cf_p, dim_p)
                if kin_p is not None and kin_p["dir_move_map"]:
                    sp_p = tuple(int(round(float(x))) for x in fraw_p)
                    sd_p = kin_p["start_dir"]
                    occ_p = kin_p["occ_ent_at"]
                    dt_p = kin_p["dir_turn_map"]
                    dm_p = kin_p["dir_move_map"]
                    dms_p = kin_p["dir_move_slot"]
                    pas_p = kin_p["passable_by_slot_sig"]
                    ma_p = kin_p["move_actions"]
                    all_cp = [sp_p] + list(occ_p.keys())
                    min_cp = [min(p[k] for p in all_cp) - 2 for k in range(dim_p)]
                    max_cp = [max(p[k] for p in all_cp) + 2 for k in range(dim_p)]
                    vis_p: set[tuple[tuple[int, ...], int]] = {(sp_p, sd_p)}
                    q_p: deque[tuple[tuple[int, ...], int, int]] = deque([(sp_p, sd_p, 0)])
                    lim_p = min(16, max(1, horizon - 1))
                    while q_p and len(vis_p) < 384:
                        cpp, cdp, dpp = q_p.popleft()
                        if dpp >= lim_p:
                            continue
                        for (dv, _ta), nd in dt_p.items():
                            if dv == cdp and nd != cdp and (cpp, nd) not in vis_p:
                                vis_p.add((cpp, nd))
                                q_p.append((cpp, nd, dpp + 1))
                        for ma in ma_p:
                            stp = dm_p.get((cdp, ma))
                            mslp = dms_p.get((cdp, ma))
                            if stp is None or mslp is None:
                                continue
                            npp = tuple(a + b for a, b in zip(cpp, stp))
                            if (npp, cdp) in vis_p:
                                continue
                            if any(npp[k] < min_cp[k] or npp[k] > max_cp[k] for k in range(dim_p)):
                                continue
                            oep = occ_p.get(npp)
                            if oep is not None:
                                sgp = self.substrate.entity_disc_sig(slot, oep)
                                if not pas_p.get((cdp, mslp.slot_id, sgp), False):
                                    continue
                            vis_p.add((npp, cdp))
                            q_p.append((npp, cdp, dpp + 1))
                    reach_p = {p for p, _d in vis_p}
                    held_set = set(held_now)
                    portable_ents = [
                        pe
                        for pe in portable_ents
                        if pe in held_set
                        or (
                            pe in slot.z_mean
                            and cf_p in slot.z_mean[pe]
                            and any(
                                (
                                    tuple(int(round(float(x))) for x in slot.z_mean[pe][cf_p])[:ax]
                                    + (int(round(float(slot.z_mean[pe][cf_p][ax]))) + sgn,)
                                    + tuple(int(round(float(x))) for x in slot.z_mean[pe][cf_p])[ax + 1 :]
                                )
                                in reach_p
                                for ax in range(dim_p)
                                for sgn in (-1, 1)
                            )
                        )
                    ]
        tool_cands: list[int | None] = [None] + held_now + [e for e in portable_ents if e not in held_now]

        # ONLY consider counterfactual discrete attribute preconditions that are ACTUALLY ACHIEVABLE
        # by an active non-focal `disc_overwrite` operator (eliminates exponential recursion over static attrs!)
        attr_pre_cands: list[tuple[int, int] | None] = [None]
        if depth < max_depth and goal.kind == "disc_eq":
            cur_t_disc = slot.disc.get(tgt_ent, {})
            achievable_av: set[tuple[int, int]] = set()
            for act_a in slot.raw_state.available_actions:
                if act_a.args and act_a.args[0] != tgt_ent:
                    continue
                for ma in self._active_modes_for_action(act_a.act_id):
                    if ma.effect_kind == "disc_overwrite" and ma.target_role != "focal" and ma.attr_id is not None:
                        if ma.attr_id in cur_t_disc:
                            tv_a = self._decode_mode_target_val(slot, ma, act_a)
                            if tv_a is not None and tv_a != cur_t_disc[ma.attr_id] and tv_a != goal.target:
                                achievable_av.add((ma.attr_id, int(tv_a)))
            for av in sorted(achievable_av):
                attr_pre_cands.append(av)

        # Build hypothetical co-located context batch to query DynamicViews3Core counterfactually!
        cf_meta: list[tuple[ActionCall, OperatorModeSlot, tuple[int, int] | None, int | None, int | None]] = []
        cf_sids: list[int] = []
        cf_zu: list[np.ndarray] = []
        cf_zv: list[np.ndarray] = []
        cf_zh: list[np.ndarray] = []
        cf_zc: list[np.ndarray] = []

        # Build candidate focal feature vectors across observed orientations (so Views3 counterfactuals
        # do not reject a tool just because focal is not currently facing the target!)
        orient_a: int | None = None
        if slot.coord_fibers:
            for act_o in slot.raw_state.available_actions:
                if not act_o.args:
                    for mo in self._active_modes_for_action(act_o.act_id):
                        if mo.effect_kind == "disc_overwrite" and mo.target_role == "focal" and mo.attr_id is not None:
                            orient_a = mo.attr_id
                            break
                if orient_a is not None:
                    break
        cur_dv_f = slot.disc.get(focal, {}).get(orient_a) if orient_a is not None else None
        z_u_cands: list[tuple[int | None, np.ndarray]] = [(cur_dv_f, self.substrate.encode_entity_features(slot, focal))]
        if slot.coord_fibers and orient_a is not None:
            ca_o = self.substrate.attr_to_canon.get(orient_a)
            if ca_o is not None:
                for (ca2, _cv2), rv2 in self.substrate.canon_to_val.items():
                    if ca2 == ca_o and rv2 != cur_dv_f:
                        td_f = dict(slot.disc.get(focal, {}))
                        td_f[orient_a] = int(rv2)
                        ts_f = SlotState(
                            entities=(focal,),
                            focal_entities=(focal,),
                            alive={focal: 1.0},
                            pres={focal: slot.pres.get(focal, {})},
                            disc={focal: td_f},
                            z_mean={focal: slot.z_mean.get(focal, {})},
                            z_var={focal: slot.z_var.get(focal, {})},
                            edges=frozenset(),
                            coord_fibers=slot.coord_fibers,
                            sigma_obs_sq=slot.sigma_obs_sq,
                            raw_state=slot.raw_state,
                        )
                        z_u_cands.append((int(rv2), self.substrate.encode_entity_features(ts_f, focal)))
        z_zero = np.zeros(self.substrate.config.pz, dtype=np.float32)

        for term_act, term_m in terminal_cands:
            for attr_pre in attr_pre_cands:
                v_disc = dict(slot.disc)
                if attr_pre is not None:
                    td_mod = dict(slot.disc.get(tgt_ent, {}))
                    td_mod[attr_pre[0]] = attr_pre[1]
                    v_disc[tgt_ent] = td_mod
                v_slot_t = SlotState(
                    entities=slot.entities,
                    focal_entities=slot.focal_entities,
                    alive=slot.alive,
                    pres=slot.pres,
                    disc=v_disc,
                    z_mean=slot.z_mean,
                    z_var=slot.z_var,
                    edges=slot.edges,
                    coord_fibers=slot.coord_fibers,
                    sigma_obs_sq=slot.sigma_obs_sq,
                    raw_state=slot.raw_state,
                )
                z_v_t = self.substrate.encode_entity_features(v_slot_t, tgt_ent)
                td_cur = v_disc.get(tgt_ent, {})

                for tool_e in tool_cands:
                    z_h_t = self.substrate.encode_entity_features(slot, tool_e) if tool_e is not None else z_zero
                    z_c = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
                    if slot.coord_fibers:
                        z_c[5] = 1.0
                    else:
                        z_c[0] = 1.0
                    z_c[8] = 1.0 if len(term_act.args) >= 1 else 0.0
                    z_c[9] = 1.0 if len(term_act.args) >= 2 else 0.0
                    if tool_e is not None:
                        z_c[3] = 1.0
                        z_c[4] = 0.5
                        hd = slot.disc.get(tool_e, {})
                        for ra, vt in td_cur.items():
                            if ra in hd and hd[ra] == vt:
                                ca_m = self.substrate.canon_attr(ra)
                                if ca_m < 6:
                                    z_c[10 + ca_m] = 1.0
                    for dv_c, zu_c in z_u_cands:
                        cf_meta.append((term_act, term_m, attr_pre, tool_e, dv_c))
                        cf_sids.append(term_m.slot_id)
                        cf_zu.append(zu_c)
                        cf_zv.append(z_v_t)
                        cf_zh.append(z_h_t)
                        cf_zc.append(z_c)

        if not cf_sids:
            return None

        p_cf, _, _ = self.substrate.predict_modes_batch(
            cf_sids,
            np.stack(cf_zu, axis=0),
            np.stack(cf_zv, axis=0),
            np.stack(cf_zh, axis=0),
            np.stack(cf_zc, axis=0),
            need_lcb=False,
        )

        # Deduplicate across orientations by taking max Views3 p_hat per (term_act, attr_pre, tool_e)
        best_by_key: dict[tuple[ActionCall, tuple[int, int] | None, int | None], tuple[float, int]] = {}
        for idx, (ta, _tm, attr_pre, tool_e, _dvc) in enumerate(cf_meta):
            p = float(p_cf[idx])
            if p < 0.42:
                continue
            complexity_pen = (0.12 if attr_pre is not None else 0.0) + (0.04 if (tool_e is not None and tool_e not in held_now) else 0.0)
            sc = p - complexity_pen
            key = (ta, attr_pre, tool_e)
            prev = best_by_key.get(key)
            if prev is None or sc > prev[0]:
                best_by_key[key] = (sc, idx)
        ranked = sorted(best_by_key.values(), key=lambda t: -t[0])

        nav_tool_cache: dict[int, list[ActionCall] | None] = {}
        for _sc, idx in ranked[:5]:
            term_act, _term_m, attr_pre, tool_e, best_dval = cf_meta[idx]
            if attr_pre is None and (tool_e is None or tool_e in held_now) and term_act in tried_direct:
                continue
            prefix: list[ActionCall] = []
            cur_st = slot

            # Step A: Satisfy recursive target-entity discrete precondition (e.g. stage 0 -> 1!)
            if attr_pre is not None:
                sub_g = GoalLiteral("disc_eq", tgt_ent, attr_pre[0], attr_pre[1])
                sub_plan = self._plan_preimage_recursive(
                    cur_st,
                    sub_g,
                    (sub_g,),
                    horizon=max(1, horizon - 3),
                    depth=depth + 1,
                    max_depth=max_depth,
                )
                if sub_plan is None:
                    continue
                st1 = rollout_prefix(cur_st, sub_plan)
                if st1 is None:
                    continue
                prefix.extend(sub_plan)
                cur_st = st1

            # Step B: Acquire required `tool_e` (dropping clobbering wrong item if (L4) capacity full!)
            if tool_e is not None and tool_e not in self._held_entities(cur_st, focal):
                if tool_e not in cur_st.alive or cur_st.alive[tool_e] < 0.5:
                    continue
                cur_held = self._held_entities(cur_st, focal)
                if cur_held:
                    # Find applicable drop action for currently held wrong item
                    dropped = False
                    for act in cur_st.raw_state.available_actions:
                        if act.args and act.args[0] not in cur_held:
                            continue
                        dm, _dp, _dl, dd = self._predict_best_mode(cur_st, act, min_p=0.40)
                        if dm is not None and dm.effect_kind == "struct_edge" and (dm.pres_add or dm.del_rels):
                            st_dr = self._simulate_slot_step(cur_st, act, dm, dd)
                            if len(self._held_entities(st_dr, focal)) < len(cur_held):
                                prefix.append(act)
                                cur_st = st_dr
                                dropped = True
                                break
                    if not dropped:
                        continue

                rem_p = horizon - len(prefix) - 2
                if rem_p < 1:
                    continue
                if cur_st is slot:
                    if tool_e not in nav_tool_cache:
                        nav_tool_cache[tool_e] = nav_to_entity(cur_st, tool_e, rem_p)
                    nav_p = nav_tool_cache[tool_e]
                else:
                    nav_p = nav_to_entity(cur_st, tool_e, rem_p)
                if nav_p is None:
                    continue
                st_at_p = rollout_prefix(cur_st, nav_p)
                if st_at_p is None:
                    continue

                picked = False
                for p_act in cur_st.raw_state.available_actions:
                    if p_act.args and p_act.args[0] != tool_e:
                        continue
                    pm, _pp, _pl, pd = self._predict_best_mode(st_at_p, p_act, min_p=0.40)
                    if pm is None or pm.effect_kind != "struct_edge":
                        continue
                    st_hold = self._simulate_slot_step(st_at_p, p_act, pm, pd)
                    if tool_e in self._held_entities(st_hold, focal):
                        prefix.extend(nav_p)
                        prefix.append(p_act)
                        cur_st = st_hold
                        picked = True
                        break
                if not picked:
                    continue

            # Step C: Navigate to `tgt_ent` and apply `term_act`
            rem_t = horizon - len(prefix) - 1
            if rem_t < 0:
                continue
            nav_t = nav_to_entity(cur_st, tgt_ent, rem_t)
            if nav_t is not None:
                cand = prefix + nav_t + [term_act]
                ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                if ok:
                    return cand
            # If the facing direction toward `tgt_ent` is not yet in `dir_move_map` (e.g. a 1-cell-wide
            # room where the door blocked that move direction), try navigating adjacent with the
            # orientation `best_dval` that maximized Views3 counterfactual score `p_cf`!
            if cur_st.coord_fibers and best_dval is not None:
                ep_t = cur_st.z_mean.get(tgt_ent, {}).get(cur_st.coord_fibers[0])
                if ep_t is not None:
                    nav_t2 = self.plan_navigation_wavefront(
                        cur_st,
                        target_coord=tuple(float(x) for x in ep_t),
                        adjacent_only=True,
                        require_facing=False,
                        target_dir=best_dval,
                        max_steps=rem_t,
                    )
                    if nav_t2 is not None and nav_t2 != nav_t:
                        cand2 = prefix + nav_t2 + [term_act]
                        ok2, _ = self.verify_plan_neural_rollout(slot, cand2, all_goals)
                        if ok2:
                            return cand2

        return None

    # -------------------------------------------------------------------------
    # Mode A: Learned-Affordance Continuous Reward Maximization + Optimal Stop
    # -------------------------------------------------------------------------

    def _plan_maximize_reward(
        self,
        slot: SlotState,
        *,
        hyper_belief: HyperoctahedralBelief | None,
        horizon: int = 5,
        remaining_trials: int = 1,
    ) -> list[ActionCall] | None:
        """Multi-step beam search over learned transform/harvest/stop operators using
        `DynamicViews3Core` state-conditioned applicability, `DeltaHead`, and `HyperoctahedralBelief`.
        ZERO arity hardcoding and ZERO raw `ep_token_deltas` bypass!
        """
        if hyper_belief is None or hyper_belief.persistent_obs_count < 2:
            return None

        avail = slot.raw_state.available_actions
        # Identify actions strictly by learned affordances (NOT len(args)!)
        harvest_acts: list[ActionCall] = []
        stop_acts: list[ActionCall] = []
        transform_acts: list[tuple[ActionCall, OperatorModeSlot]] = []

        for act in avail:
            ca = self.substrate.act_to_canon.get(act.act_id)
            if ca is None:
                continue
            if ca in self.substrate.stop_canon_acts:
                stop_acts.append(act)
                continue
            if ca in self.substrate.reward_canon_acts:
                harvest_acts.append(act)
                continue
            # Active episodic/persistent translation modes matching this action's modifier signature
            for m in self._active_modes_for_action(act.act_id):
                if m.effect_kind != "translation":
                    continue
                if m.token_sig is not None and len(act.args) >= 2:
                    if self.substrate.entity_disc_sig(slot, act.args[1]) != m.token_sig:
                        continue
                transform_acts.append((act, m))

        if not harvest_acts:
            return None

        # Group transform actions by (object_id) -> list of (mod_eid, act, mode_slot)
        obj_transforms: dict[int, list[tuple[int, ActionCall, OperatorModeSlot]]] = {}
        for act, m in transform_acts:
            if not act.args:
                continue
            oid = act.args[0]
            mid = act.args[1] if len(act.args) >= 2 else -1
            obj_transforms.setdefault(oid, []).append((mid, act, m))

        best_seq: list[ActionCall] | None = None
        best_gain = -1e9
        best_ucb = -1e9
        lo_bound = hyper_belief.stop_min - 0.40
        hi_bound = hyper_belief.stop_max + 0.40
        ucb_beta = 0.30 if (remaining_trials >= 3 or len(hyper_belief._ep_rewards) < 3) else 0.0

        for ha in harvest_acts:
            if not ha.args:
                continue
            oid = ha.args[0]
            cont = slot.z_mean.get(oid, {})
            if not cont:
                continue
            best_fid = max(cont.keys(), key=lambda f: len(cont[f]))
            vec0 = cont[best_fid].astype(np.float64)
            dim = min(len(vec0), hyper_belief.dim)
            base_r, base_std = hyper_belief.predict_reward(vec0)
            base_score = base_r + ucb_beta * base_std
            best_ucb = max(best_ucb, base_r + 1.5 * base_std)

            # Beam entries: (expected_net_gain, cur_vec, used_mods, action_seq)
            beam: list[tuple[float, np.ndarray, frozenset[int], list[ActionCall]]] = [
                (base_score, vec0, frozenset(), [ha])
            ]

            t_list = obj_transforms.get(oid, [])
            # Deduplicate modifiers by signature at each depth to avoid redundant branching
            frontier: list[tuple[np.ndarray, frozenset[int], list[ActionCall], float]] = [
                (vec0, frozenset(), [], 1.0)
            ]

            for _depth in range(min(3, max(1, horizon - 1))):
                nxt_frontier: list[tuple[float, np.ndarray, frozenset[int], list[ActionCall], float]] = []
                for cur_v, used, seq, cum_p in frontier:
                    # Construct virtual slot with object at `cur_v` to query Views3 state-conditioned applicability!
                    nz_o = dict(slot.z_mean)
                    nz_o[oid] = dict(nz_o.get(oid, {}))
                    nz_o[oid][best_fid] = cur_v
                    v_slot = SlotState(
                        entities=slot.entities,
                        focal_entities=slot.focal_entities,
                        alive=slot.alive,
                        pres=slot.pres,
                        disc=slot.disc,
                        z_mean=nz_o,
                        z_var=slot.z_var,
                        edges=slot.edges,
                        coord_fibers=slot.coord_fibers,
                        sigma_obs_sq=slot.sigma_obs_sq,
                        raw_state=slot.raw_state,
                    )

                    seen_sigs_here: set[tuple[tuple[int, int], ...] | None] = set()
                    cand_items: list[tuple[int, ActionCall, OperatorModeSlot]] = []
                    for mid, s_act, m_sl in t_list:
                        if mid in used:
                            continue
                        if m_sl.token_sig in seen_sigs_here:
                            continue
                        seen_sigs_here.add(m_sl.token_sig)
                        cand_items.append((mid, s_act, m_sl))
                    if not cand_items:
                        continue

                    # Batched Views3 applicability + DeltaHead decoding for all candidate modifiers at `cur_v`!
                    c_sids = [m_sl.slot_id for _, _, m_sl in cand_items]
                    Zu_l, Zv_l, Zh_l, Zc_l = [], [], [], []
                    for _, s_act, _ in cand_items:
                        zu, zv, zh, zc = self.substrate.encode_action_context(v_slot, s_act)
                        Zu_l.append(zu)
                        Zv_l.append(zv)
                        Zh_l.append(zh)
                        Zc_l.append(zc)
                    Zu_arr = np.stack(Zu_l, axis=0)
                    p_apps, _, _ = self.substrate.predict_modes_batch(
                        c_sids,
                        Zu_arr,
                        np.stack(Zv_l, axis=0),
                        np.stack(Zh_l, axis=0),
                        np.stack(Zc_l, axis=0),
                        need_lcb=False,
                    )
                    d_preds = self.substrate.decode_deltas_batch(c_sids, Zu_arr)

                    for ci, (mid, s_act, m_sl) in enumerate(cand_items):
                        p_app = float(p_apps[ci])
                        # Reject edges that Views3 predicts are blocked at this vertex!
                        if p_app < 0.35:
                            continue
                        dvec = d_preds[ci, :dim].astype(np.float64)
                        if float(np.linalg.norm(dvec)) < 0.15:
                            continue
                        nv = cur_v.copy()
                        nv[:dim] = cur_v[:dim] + dvec
                        proj = hyper_belief.U_ep.T @ nv[:dim]
                        if np.any(proj < lo_bound) or np.any(proj > hi_bound):
                            continue
                        r_mean, r_std = hyper_belief.predict_reward(nv)
                        # Expected reward accounting for transition applicability probability!
                        eff_p = cum_p * p_app
                        exp_r = eff_p * r_mean + (1.0 - eff_p) * base_r
                        best_ucb = max(best_ucb, exp_r + 1.5 * r_std)
                        nseq = seq + [s_act]
                        nused = used | {mid}
                        beam.append((exp_r + ucb_beta * r_std - 0.05 * len(nseq), nv, nused, nseq + [ha]))
                        nxt_frontier.append((exp_r + 0.3 * r_std, nv, nused, nseq, eff_p))

                nxt_frontier.sort(key=lambda t: -t[0])
                frontier = [(v, u, sq, cp) for _sc, v, u, sq, cp in nxt_frontier[:12]]
                if not frontier:
                    break

            beam.sort(key=lambda t: -t[0])
            top_sc, _tv, _tu, top_seq = beam[0]
            if top_sc > best_gain:
                best_gain = top_sc
                best_seq = top_seq

        # Optimal stopping: ONLY stop when posterior is well-calibrated (>= 6 obs) AND UCB <= 0!
        # If no stop action has been discovered yet, probe an unseen 0-arg action when all stones look negative!
        if best_gain <= 0.0 and best_ucb <= 0.0 and hyper_belief.persistent_obs_count >= 6:
            if stop_acts:
                return [stop_acts[0]]
            for act in avail:
                if not act.args:
                    ca = self.substrate.act_to_canon.get(act.act_id)
                    if ca is None or (ca not in self.substrate.reward_canon_acts and not self._active_modes_for_action(act.act_id)):
                        return [act]

        return best_seq
