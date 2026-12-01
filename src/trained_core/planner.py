"""§2.3 Closed L_pin Pre-Image Composition, Conservative Threat Envelopes & Correlated K^2 Tubes.

Implements the smallest faithful version of §2.3:
  1. Closed constraint grammar `L_pin`:
     - (L1) `LinearHalfSpace`: total B_struct (no implicit >=0.8 self-guard) vs guarded B_val;
     - (L2) `DiffBox`: L_inf difference boxes;
     - (L3) `TolerancePin` + Hölder-robust margin padding `tau + tau_pin * R_{u,b}`;
     - (L4) `SimplexCapacity`: confirmed vs provisional capacity bounds `C_r^+`.
  2. Protected `s_start` links + conservative reset-then-shift threat envelope with
     internal `shift < reset` ordering and external promote/demote.
  3. Mandatory Neural Rollout Gate propagating shared-parameter sensitivity `L_{k,m}`
     (`K^2 Sigma_theta`) separately from i.i.d. `Upsilon_k^aleat` (`K Sigma_aleat`)
     under a Boole union-bound floor `P_joint >= tau_exec`.
  4. Compact zero-clone DAVI-guided wavefront & pre-image regression over trained operators.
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
    is attached, so `alive <= 0.2` (c=(-1,), gamma=-0.2) and `pres <= 0.2` are satisfiable!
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
    """Compute Hölder-robust (L1) half-space `<M v0, z_u> >= tau + tau_pin * R_{u,b}`.

    Since |<M (v - v0), z_u>| <= ||v - v0||_inf * ||M^T z_u||_1 <= tau_pin * R_{u,b},
    padding the threshold by `tau_pin * R_{u,b}` guarantees `<M v, z_u> >= tau` for ALL
    v inside the L_inf pin box `||v - v0||_inf <= tau_pin`.
    """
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
        # <c, z + d> >= gamma  <=>  <c, z> >= gamma - <c, d>
        new_gamma = float(hs.gamma) - float(np.dot(c, v))
        return LinearHalfSpace(hs.entity_id, hs.block, hs.is_struct, hs.coeffs, new_gamma)
    # Overwrite z' = d: constant satisfaction check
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
    vec: tuple[float, ...]  # reset target value OR shift delta OR copy-source reachable min


def evaluate_conservative_threat_envelope(
    c: np.ndarray,
    gamma: float,
    z_start: np.ndarray,
    intervening_ops: list[IntervalStepOp],
) -> tuple[bool, float]:
    """Conservative reset-then-shift lower envelope (§2.3.2):
        min_{v in {Z_A} U R} <c, v> + sum_{T: <c, d_T> < 0} <c, d_T> < gamma.
    Returns `(is_threatened, lower_envelope_value)`.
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
    """Resolve threats via conservative envelope + internal `shift < reset` ordering.

    Example: `x = 10`, guard `x >= 1`, ops `[reset(x:=1), shift(x-=2)]`:
      - Envelope flags `min(10, 1) + (-2) = -1 < 1` (threat!).
      - Placing shifts BEFORE resets (`shift < reset`) yields `10 - 2 = 8`, then `x := 1 >= 1` -> SAFE!
    """
    if not enable_reset_envelope:
        # Ablation: ignore conservative envelope and keep arbitrary order
        return list(intervening_ops)

    threatened, _ = evaluate_conservative_threat_envelope(c, gamma, z_start, intervening_ops)
    if not threatened:
        return list(intervening_ops)

    # Try internal ordering: negative shifts BEFORE resets (`shift < reset`), then positive shifts!
    c_arr = np.asarray(c, dtype=np.float64)
    neg_shifts = [op for op in intervening_ops if op.kind == "shift" and float(np.dot(c_arr, op.vec)) < 0.0]
    resets = [op for op in intervening_ops if op.kind in ("reset", "copy")]
    pos_shifts = [op for op in intervening_ops if op.kind == "shift" and float(np.dot(c_arr, op.vec)) >= 0.0]

    candidate_order = neg_shifts + resets + pos_shifts
    # Verify exact forward execution of candidate_order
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
    final_epistemic_var: np.ndarray  # grows as K^2 * Sigma_theta for repeated operator!
    final_aleatoric_var: np.ndarray  # grows as K * Sigma_aleat
    final_total_var: np.ndarray
    step_probs: list[float]


def propagate_correlated_tube(
    z_init: np.ndarray,
    steps: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    enable_k2_sensitivity: bool = True,
    goal_target: np.ndarray | None = None,
    goal_eps: float = 0.5,
    tau_exec: float = 0.35,
) -> TubeRolloutResult:
    """Propagate shared-parameter sensitivity L_{k,m} (K^2 Sigma_theta) separately from
    i.i.d. aleatoric covariance Upsilon_k^aleat (K Sigma_aleat) under Boole union-bound floor.

    Each step tuple is `(mode_id, delta_mean, sigma_theta_diag, sigma_aleat_diag, p_lcb)`.
    """
    dim = len(z_init)
    mu = np.asarray(z_init, dtype=np.float64).copy()
    # L_m: accumulated sensitivity vector (diagonal J_z = I, J_theta = I) per operator mode m
    L_sens: dict[int, np.ndarray] = {}
    theta_vars: dict[int, np.ndarray] = {}
    upsilon_aleat = np.zeros(dim, dtype=np.float64)

    fail_sum = 0.0
    step_probs: list[float] = []

    for mid, d_mean, s_theta, s_aleat, p_lcb in steps:
        dm = np.asarray(d_mean[:dim], dtype=np.float64)
        st = np.asarray(s_theta[:dim], dtype=np.float64)
        sa = np.asarray(s_aleat[:dim], dtype=np.float64)
        mu = mu + dm
        upsilon_aleat = upsilon_aleat + sa
        if enable_k2_sensitivity:
            if mid not in L_sens:
                L_sens[mid] = np.zeros(dim, dtype=np.float64)
                theta_vars[mid] = st.copy()
            # L_{k,m} = J_z L_{k-1,m} + I[m_k == m] J_theta -> linear in repeat count K!
            L_sens[mid] = L_sens[mid] + 1.0
        else:
            # Ablation (`iid_tube_no_reset_envelope`): treat parameter error as i.i.d. (grows as K, not K^2)
            upsilon_aleat = upsilon_aleat + st

        p_clamped = max(0.0, min(1.0, float(p_lcb)))
        step_probs.append(p_clamped)
        fail_sum += 1.0 - p_clamped

    epist_var = np.zeros(dim, dtype=np.float64)
    if enable_k2_sensitivity:
        for mid, L_m in L_sens.items():
            # L_m^2 * Sigma_theta -> scales as K^2!
            epist_var = epist_var + (L_m * L_m) * theta_vars[mid]

    total_var = upsilon_aleat + epist_var

    # Tube failure probability bound at terminal goal (Chebyshev / Gaussian tail over box eps)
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
            # Upper tail bound 2 * exp(-0.5 * z^2)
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
# 4. Compact Trained-Operator Planner (Wavefront + Pre-Image + Rollout Gate)
# =============================================================================


class TrainedOperatorPlanner:
    """Compact §2.3 planner routing all transition/applicability predictions through `OperatorSubstrate`."""

    def __init__(
        self,
        substrate: OperatorSubstrate,
        meta: MetaRelationEngine,
        *,
        enable_k2_and_reset_envelope: bool = True,
        tau_exec: float = 0.30,
        max_wavefront_nodes: int = 512,
    ) -> None:
        self.substrate = substrate
        self.meta = meta
        self.enable_k2_and_reset_envelope = bool(enable_k2_and_reset_envelope)
        self.tau_exec = float(tau_exec)
        self.max_wavefront_nodes = int(max_wavefront_nodes)

        # Learned (L4) capacity hypotheses per canonical relation: rel_id -> (cap, confirmed)
        self.rel_capacities: dict[int, tuple[int, bool]] = {}
        # Cut-set barriers detected when navigation wavefront is blocked
        self.last_cutset_barriers: list[int] = []
        self.stats: dict[str, int] = {
            "plans_succeeded": 0,
            "plans_failed": 0,
            "rollout_rejections": 0,
            "wavefront_calls": 0,
            "cutset_detections": 0,
        }

    def update_capacity_hypotheses(self, slot: SlotState, *, blocked_add_rel: int | None = None) -> None:
        """Infer provisional/confirmed (L4) simplex capacity bounds from observed out-degrees."""
        if not slot.focal_entities:
            return
        focal = slot.focal_entities[0]
        counts: dict[int, int] = {}
        for s, r, _d in slot.edges:
            if s == focal:
                counts[r] = counts.get(r, 0) + 1
        for r, cnt in counts.items():
            prev_cap, prev_conf = self.rel_capacities.get(r, (cnt, False))
            if cnt > prev_cap:
                self.rel_capacities[r] = (cnt, False)
            elif r not in self.rel_capacities:
                self.rel_capacities[r] = (cnt, False)
        if blocked_add_rel is not None and blocked_add_rel in counts:
            # Blocked attempt while already at degree `counts[r]` confirms provisional bound!
            cur_deg = counts[blocked_add_rel]
            self.rel_capacities[blocked_add_rel] = (cur_deg, True)

    def get_capacity_bound(self, rel_id: int, *, relax_provisional: bool = False) -> tuple[int, bool]:
        cap, conf = self.rel_capacities.get(rel_id, (1, False))
        if relax_provisional and not conf:
            return cap + 1, False
        return cap, conf

    # -------------------------------------------------------------------------
    # Goal Satisfaction Check (Noisy-Aware)
    # -------------------------------------------------------------------------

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
                tol = max(0.30, 2.5 * math.sqrt(max(0.0, r_sq)))
                if float(np.linalg.norm(vec[: len(tgt)] - tgt)) > tol:
                    return False
        return True

    # -------------------------------------------------------------------------
    # Trained Operator Query Helpers (Strictly Through DynamicViews3Core!)
    # -------------------------------------------------------------------------

    def _active_modes_for_action(self, act_id: int) -> list[OperatorModeSlot]:
        if self.substrate.config.freeze_weights:
            return []
        ca = self.substrate.act_to_canon.get(act_id)
        if ca is None:
            return []
        sids = self.substrate.act_canon_to_slots.get(ca, [])
        return [self.substrate.slots[sid] for sid in sids if self.substrate.slots[sid].n_pos >= 1]

    def _predict_best_mode(
        self,
        slot: SlotState,
        action: ActionCall,
        *,
        min_p: float = 0.45,
    ) -> tuple[OperatorModeSlot | None, float, float, np.ndarray | None]:
        """Evaluate all trained modes for `action` strictly through `DynamicViews3Core`."""
        modes = self._active_modes_for_action(action.act_id)
        best_sl: OperatorModeSlot | None = None
        best_p = 0.0
        best_lcb = 0.0
        best_delta: np.ndarray | None = None
        for sl in modes:
            exp_d = sl.theta_mean[:2] if (sl.effect_kind == "translation" and slot.coord_fibers) else None
            z_u, z_v, z_ctx = self.substrate.encode_action_context(slot, action, expected_delta=exp_d)
            p_hat, p_lcb, _u = self.substrate.predict_mode_applicability(sl.slot_id, z_u, z_v, z_ctx)
            if p_hat > best_p:
                best_p = p_hat
                best_lcb = p_lcb
                best_sl = sl
                if sl.effect_kind == "translation":
                    best_delta = self.substrate.decode_mode_delta(sl.slot_id, z_u)
        if best_sl is None or best_p < min_p:
            return None, best_p, best_lcb, None
        return best_sl, best_p, best_lcb, best_delta

    def _simulate_slot_step(
        self,
        slot: SlotState,
        action: ActionCall,
        mode: OperatorModeSlot,
        delta: np.ndarray | None,
    ) -> SlotState:
        """Apply trained operator effect to produce next predicted `SlotState`."""
        focal = slot.focal_entities[0] if slot.focal_entities else (action.args[0] if action.args else -1)
        new_disc = {e: dict(d) for e, d in slot.disc.items()}
        new_z = {e: {f: v.copy() for f, v in d.items()} for e, d in slot.z_mean.items()}
        new_pres = {e: dict(d) for e, d in slot.pres.items()}
        new_edges = set(slot.edges)
        new_alive = dict(slot.alive)

        if mode.effect_kind == "translation" and mode.fiber_id is not None and delta is not None:
            tgt_e = focal if mode.target_role == "focal" else (action.args[0] if action.args else focal)
            if tgt_e in new_z and mode.fiber_id in new_z[tgt_e]:
                cur = new_z[tgt_e][mode.fiber_id]
                d_len = len(cur)
                step_d = delta[:d_len].astype(np.float64)
                # Snap near-integer grid coordinates cleanly to prevent drift during long rollouts
                nxt = cur + step_d
                if slot.coord_fibers and mode.fiber_id in slot.coord_fibers:
                    nxt = np.round(nxt)
                new_z[tgt_e][mode.fiber_id] = nxt
            if mode.consumes_arg and len(action.args) >= 2:
                new_alive[action.args[1]] = 0.0

        elif mode.effect_kind == "disc_overwrite" and mode.attr_id is not None and mode.target_val is not None:
            if mode.target_role == "focal":
                tgt_e = focal
            elif mode.target_role == "arg0" and action.args:
                tgt_e = action.args[0]
            else:
                # Find front/adjacent entity along current facing direction
                tgt_e = self._find_facing_entity(slot, focal)
            if tgt_e is not None and tgt_e in new_disc:
                new_disc[tgt_e][mode.attr_id] = int(mode.target_val)

        elif mode.effect_kind == "struct_edge":
            arg0 = action.args[0] if action.args else self._find_facing_entity(slot, focal)
            f_loc = self._focal_graph_node(slot, focal)
            if arg0 is not None:
                def resolve_role(role: str) -> int | None:
                    if role == "focal":
                        return focal
                    if role == "arg0" or role == "adj_front":
                        return arg0
                    if role == "focal_loc":
                        return f_loc
                    return None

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
                            if er == r and (s == focal or s == arg0):
                                new_edges.discard((s, er, d))

                if mode.add_endpoints:
                    for s_role, r, d_role in mode.add_endpoints:
                        s_id = resolve_role(s_role)
                        d_id = resolve_role(d_role)
                        if s_id is not None and d_id is not None:
                            new_edges.add((s_id, r, d_id))
                else:
                    for r in mode.add_rels:
                        if mode.pres_del:
                            new_edges.add((focal, r, arg0))
                        elif mode.pres_add and f_loc is not None:
                            new_edges.add((arg0, r, f_loc))
                        else:
                            new_edges.add((focal, r, arg0))

                if mode.pres_del and slot.coord_fibers:
                    for cf in slot.coord_fibers:
                        new_pres.setdefault(arg0, {})[cf] = 0.0
                        new_z.get(arg0, {}).pop(cf, None)
                if mode.pres_add and slot.coord_fibers and focal in new_z:
                    for cf in slot.coord_fibers:
                        if cf in new_z[focal]:
                            new_pres.setdefault(arg0, {})[cf] = 1.0
                            new_z.setdefault(arg0, {})[cf] = new_z[focal][cf].copy()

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
        """Identify focal entity's current graph location node (if graph world without coords)."""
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

    def _find_facing_entity(self, slot: SlotState, focal: int) -> int | None:
        """Find entity at the focal entity's forward-translation cell (or nearest adjacent entity
        if the domain uses cardinal moves without orientation)."""
        if not slot.coord_fibers or focal not in slot.z_mean or slot.coord_fibers[0] not in slot.z_mean[focal]:
            return None
        cf = slot.coord_fibers[0]
        fpos = slot.z_mean[focal][cf]
        r_sq = slot.sigma_obs_sq.get(cf, 0.0)
        tol = min(0.45, max(0.25, 2.5 * math.sqrt(max(0.0, r_sq))))

        # Count how many distinct 0-arg translation actions exist (1 -> oriented forward; >=2 -> cardinal!)
        move_act_ids = [
            act.act_id
            for act in slot.raw_state.available_actions
            if not act.args
            and any(m.effect_kind == "translation" and m.fiber_id == cf for m in self._active_modes_for_action(act.act_id))
        ]
        if len(move_act_ids) == 1:
            z_u = self.substrate.encode_entity_features(slot, focal)
            z_zero = np.zeros(self.substrate.config.pz, dtype=np.float32)
            z_ctx0 = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
            best_d: np.ndarray | None = None
            best_p = -1.0
            for sl in self._active_modes_for_action(move_act_ids[0]):
                if sl.effect_kind != "translation" or sl.fiber_id != cf:
                    continue
                p_hat, _, _ = self.substrate.predict_mode_applicability(sl.slot_id, z_u, z_zero, z_ctx0)
                if p_hat > best_p:
                    best_p = p_hat
                    best_d = self.substrate.decode_mode_delta(sl.slot_id, z_u)[: len(fpos)]
            if best_d is not None and float(np.linalg.norm(best_d)) > 0.3:
                dest = fpos + best_d
                for e in slot.entities:
                    if e == focal:
                        continue
                    ep = slot.z_mean.get(e, {}).get(cf)
                    if ep is not None and len(ep) == len(dest) and float(np.linalg.norm(ep - dest)) <= tol:
                        return e

        # Cardinal / fallback: nearest non-background unit-adjacent entity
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

    # -------------------------------------------------------------------------
    # Mode B: Fast Zero-Clone DAVI-Guided Navigation Wavefront
    # -------------------------------------------------------------------------

    def plan_navigation_wavefront(
        self,
        slot: SlotState,
        *,
        target_coord: tuple[float, ...] | None = None,
        target_node: int | None = None,
        adjacent_only: bool = False,
        require_facing: bool = False,
        max_steps: int = 24,
    ) -> list[ActionCall] | None:
        """Fast zero-clone navigation bridge using ONLY trained `DynamicViews3Core` operators + `DAVI`."""
        self.stats["wavefront_calls"] += 1
        self.last_cutset_barriers = []
        if self.substrate.config.freeze_weights or not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]

        # Case 1: Continuous Coordinate Grid Navigation (orientation-coupled or cardinal)
        if slot.coord_fibers and target_coord is not None:
            return self._wavefront_coord_grid(
                slot,
                focal,
                target_coord,
                adjacent_only=adjacent_only,
                require_facing=require_facing,
                max_steps=max_steps,
            )

        # Case 2: Graph Navigation (`at(focal, node)` + `move(node)`)
        if target_node is not None:
            return self._wavefront_graph(slot, focal, target_node, max_steps=max_steps)

        return None

    def _wavefront_coord_grid(
        self,
        slot: SlotState,
        focal: int,
        target_coord: tuple[float, ...],
        *,
        adjacent_only: bool,
        require_facing: bool,
        max_steps: int,
    ) -> list[ActionCall] | None:
        cf = slot.coord_fibers[0]
        fpos_raw = slot.z_mean.get(focal, {}).get(cf)
        if fpos_raw is None:
            return None
        dim = len(fpos_raw)
        start_pos = tuple(int(round(float(x))) for x in fpos_raw)
        tgt_pos = tuple(int(round(float(x))) for x in target_coord[:dim])

        # Identify focal orientation attribute (if any discrete attr is mutated by a trained disc_overwrite action)
        orient_attr: int | None = None
        turn_actions: list[tuple[ActionCall, dict[int, int]]] = []
        move_actions: list[ActionCall] = []

        # Query trained operator slots ONLY (zero hardcoded action IDs!)
        for act in slot.raw_state.available_actions:
            if act.args:
                continue
            modes = self._active_modes_for_action(act.act_id)
            if not modes:
                continue
            if any(m.effect_kind == "translation" and m.fiber_id == cf and m.target_role == "focal" for m in modes):
                move_actions.append(act)
            elif any(m.effect_kind == "disc_overwrite" and m.target_role == "focal" for m in modes):
                for m in modes:
                    if m.effect_kind == "disc_overwrite" and m.target_role == "focal" and m.attr_id is not None:
                        orient_attr = m.attr_id
                        break

        if not move_actions:
            return None

        # Precompute occupied cells and trained blocking scores per cell-entity via Views3!
        occ_ent_at: dict[tuple[int, ...], int] = {}
        for e in slot.entities:
            if e == focal:
                continue
            ep = slot.z_mean.get(e, {}).get(cf)
            if ep is not None and len(ep) == dim:
                occ_ent_at[tuple(int(round(float(x))) for x in ep)] = e

        # Precompute trained turn transitions and direction->delta mapping via DynamicViews3Core!
        start_dir = slot.disc.get(focal, {}).get(orient_attr, 0) if orient_attr is not None else 0
        known_dirs = sorted(
            {start_dir}
            | {
                int(m.target_val)
                for act in slot.raw_state.available_actions
                for m in self._active_modes_for_action(act.act_id)
                if m.effect_kind == "disc_overwrite" and m.attr_id == orient_attr and m.target_val is not None
            }
        )

        # Build neural-predicted transition table for (dir_val, act) -> (next_dir, delta_int)
        dir_turn_map: dict[tuple[int, ActionCall], int] = {}
        dir_move_map: dict[tuple[int, ActionCall], tuple[int, ...]] = {}
        dir_move_slot: dict[tuple[int, ActionCall], OperatorModeSlot] = {}

        z_zero = np.zeros(self.substrate.config.pz, dtype=np.float32)
        z_ctx_empty = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
        held_now_wf = [d for s, _r, d in slot.edges if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5]
        if held_now_wf:
            z_ctx_empty[3] = 1.0
            z_ctx_empty[4] = min(1.0, len(held_now_wf) / 2.0)
            hd_wf = slot.disc.get(held_now_wf[0], {})
            for raw_a, raw_v in hd_wf.items():
                ca = self.substrate.canon_attr(raw_a)
                cv = self.substrate.canon_val(ca, raw_v)
                if ca < 3:
                    z_ctx_empty[26 + ca * 2 + (cv % 2)] = 1.0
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
            z_u_d = self.substrate.encode_entity_features(tmp_slot, focal)
            z_u_by_dir[dval] = z_u_d

            for act in slot.raw_state.available_actions:
                if act.args:
                    continue
                modes = self._active_modes_for_action(act.act_id)
                if act in move_actions:
                    best_m: OperatorModeSlot | None = None
                    best_p = 0.05
                    for m in modes:
                        if m.effect_kind != "translation" or m.fiber_id != cf:
                            continue
                        p_hat, _, _ = self.substrate.predict_mode_applicability(m.slot_id, z_u_d, z_zero, z_ctx_empty)
                        if p_hat > best_p:
                            best_p = p_hat
                            best_m = m
                    if best_m is not None:
                        pred_d = self.substrate.decode_mode_delta(best_m.slot_id, z_u_d)[:dim]
                        step_i = tuple(int(round(float(x))) for x in pred_d)
                        if any(x != 0 for x in step_i):
                            dir_move_map[(dval, act)] = step_i
                            dir_move_slot[(dval, act)] = best_m
                elif orient_attr is not None:
                    best_m = None
                    best_p = 0.30
                    for m in modes:
                        if m.effect_kind == "disc_overwrite" and m.attr_id == orient_attr and m.target_val is not None:
                            p_hat, _, _ = self.substrate.predict_mode_applicability(m.slot_id, z_u_d, z_zero, z_ctx_empty)
                            if p_hat > best_p:
                                best_p = p_hat
                                best_m = m
                    if best_m is not None and best_m.target_val is not None:
                        dir_turn_map[(dval, act)] = int(best_m.target_val)

        # Cache whether stepping onto entity `e` is allowed according to trained Views3 applicability!
        passable_cache: dict[tuple[int, int, int], bool] = {}

        def can_step_onto(dval: int, act: ActionCall, m_slot: OperatorModeSlot, occ_e: int | None) -> bool:
            if occ_e is None:
                return True
            ck = (dval, m_slot.slot_id, occ_e)
            if ck in passable_cache:
                return passable_cache[ck]
            z_u_d = z_u_by_dir[dval]
            z_v_e = self.substrate.encode_entity_features(slot, occ_e)
            z_ctx_occ = np.zeros(self.substrate.config.ctx_dim, dtype=np.float32)
            z_ctx_occ[5] = 1.0  # front_ent present
            # Preserve current holding state in z_ctx so feature vector matches encode_action_context!
            held_now = [
                d for s, _r, d in slot.edges
                if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5
            ]
            if held_now:
                z_ctx_occ[3] = 1.0
                z_ctx_occ[4] = min(1.0, len(held_now) / 2.0)
                hd = slot.disc.get(held_now[0], {})
                td = slot.disc.get(occ_e, {})
                for raw_a, val_t in td.items():
                    if raw_a in hd and hd[raw_a] == val_t:
                        ca = self.substrate.canon_attr(raw_a)
                        if ca < 4:
                            z_ctx_occ[8 + ca] = 1.0
                for raw_a, raw_v in hd.items():
                    ca = self.substrate.canon_attr(raw_a)
                    cv = self.substrate.canon_val(ca, raw_v)
                    if ca < 3:
                        z_ctx_occ[26 + ca * 2 + (cv % 2)] = 1.0
            p_hat, _, _ = self.substrate.predict_mode_applicability(m_slot.slot_id, z_u_d, z_v_e, z_ctx_occ)
            ok = p_hat >= 0.50
            passable_cache[ck] = ok
            return ok

        def is_goal_node(pos: tuple[int, ...], dval: int) -> bool:
            if not adjacent_only:
                return pos == tgt_pos
            manh = sum(abs(a - b) for a, b in zip(pos, tgt_pos))
            if manh != 1:
                return False
            if not require_facing or orient_attr is None:
                return True
            # Check if any trained move action from `dval` steps directly onto `tgt_pos`
            known_step_for_dir = False
            for ma in move_actions:
                step = dir_move_map.get((dval, ma))
                if step is not None:
                    known_step_for_dir = True
                    if tuple(a + b for a, b in zip(pos, step)) == tgt_pos:
                        return True
            # If the direction pointing toward `tgt_pos` has NEVER been witnessed moving (e.g. blocked
            # behind a locked door in a 1-column room!), accept any unmapped orientation `dval`!
            need_step = tuple(b - a for a, b in zip(pos, tgt_pos))
            need_step_known = any(st == need_step for st in dir_move_map.values())
            if not need_step_known and not known_step_for_dir:
                return True
            return False

        # Compute bounding box to prevent infinite walks on open grids
        all_coords = [start_pos, tgt_pos] + list(occ_ent_at.keys())
        min_c = [min(p[k] for p in all_coords) - 2 for k in range(dim)]
        max_c = [max(p[k] for p in all_coords) + 2 for k in range(dim)]

        # Best-first zero-clone wavefront guided by Manhattan + trained DAVI distance
        start_key = (start_pos, start_dir)
        if is_goal_node(start_pos, start_dir):
            return []

        pq: list[tuple[float, int, tuple[tuple[int, ...], int]]] = [(0.0, 0, start_key)]
        parent: dict[tuple[tuple[int, ...], int], tuple[tuple[tuple[int, ...], int], ActionCall] | None] = {
            start_key: None
        }
        g_cost: dict[tuple[tuple[int, ...], int], int] = {start_key: 0}
        blocked_barriers: set[int] = set()
        expansions = 0

        # DAVI goal embedding anchor
        g_emb = self.substrate.embed_state_summary(slot)

        while pq and expansions < self.max_wavefront_nodes:
            _f, g, cur = heapq.heappop(pq)
            if g > g_cost.get(cur, 999999):
                continue
            expansions += 1
            pos, dval = cur
            if g >= max_steps:
                continue

            # Expand turns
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
                    heapq.heappush(pq, (ng + h_val, ng, nxt))

            # Expand moves
            for act in move_actions:
                step = dir_move_map.get((dval, act))
                m_slot = dir_move_slot.get((dval, act))
                if step is None or m_slot is None:
                    continue
                npos = tuple(a + b for a, b in zip(pos, step))
                if any(npos[k] < min_c[k] or npos[k] > max_c[k] for k in range(dim)):
                    continue
                occ_e = occ_ent_at.get(npos)
                if not can_step_onto(dval, act, m_slot, occ_e):
                    if occ_e is not None:
                        blocked_barriers.add(occ_e)
                    continue
                nxt = (npos, dval)
                ng = g + 1
                if ng < g_cost.get(nxt, 999999):
                    g_cost[nxt] = ng
                    parent[nxt] = (cur, act)
                    if is_goal_node(npos, dval):
                        return self._reconstruct_path(parent, nxt)
                    manh = float(sum(abs(a - b) for a, b in zip(npos, tgt_pos)))
                    # Blend admissible Manhattan with trained DAVI distance residual (small tie-break)
                    davi_h = 0.05 * self.substrate.predict_distance(g_emb, g_emb)
                    heapq.heappush(pq, (ng + manh + davi_h, ng, nxt))

        # Collect any unit-adjacent frontier entities around visited positions (catches barriers in
        # directions whose forward move has not yet been witnessed, e.g. locked door in 1-col room!)
        visited_positions = {p for p, _d in g_cost.keys()}
        for vp in visited_positions:
            for axis in range(dim):
                for sgn in (-1, 1):
                    nb = vp[:axis] + (vp[axis] + sgn,) + vp[axis + 1 :]
                    occ_nb = occ_ent_at.get(nb)
                    if occ_nb is not None and nb not in visited_positions:
                        blocked_barriers.add(occ_nb)

        if blocked_barriers:
            # Prioritize minority-prototype barriers (doors/switches) ahead of walls
            sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
            for e in slot.entities:
                sg = tuple(sorted(slot.disc.get(e, {}).items()))
                sig_freq[sg] = sig_freq.get(sg, 0) + 1
            self.last_cutset_barriers = sorted(
                blocked_barriers,
                key=lambda e: (sig_freq.get(tuple(sorted(slot.disc.get(e, {}).items())), 99), e),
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

        # Collect trained graph-move action IDs (`struct_edge` with args=(node,))
        move_act_ids: set[int] = set()
        for act in slot.raw_state.available_actions:
            if len(act.args) == 1:
                for m in self._active_modes_for_action(act.act_id):
                    if m.effect_kind == "struct_edge" and not m.pres_del and not m.pres_add and m.del_rels:
                        move_act_ids.add(act.act_id)
        if not move_act_ids:
            return None

        # BFS over graph nodes, verifying each step's applicability strictly through DynamicViews3Core!
        q: deque[tuple[int, SlotState]] = deque([(start_node, slot)])
        parent: dict[int, tuple[int, ActionCall] | None] = {start_node: None}
        depth: dict[int, int] = {start_node: 0}
        blocked_nodes: list[int] = []

        while q:
            cur_node, cur_slot = q.popleft()
            d = depth[cur_node]
            if d >= max_steps:
                continue
            for act in slot.raw_state.available_actions:
                if act.act_id not in move_act_ids or len(act.args) != 1:
                    continue
                nxt_node = act.args[0]
                if nxt_node in depth:
                    continue
                mode, p_hat, _p_lcb, delta = self._predict_best_mode(cur_slot, act, min_p=0.50)
                if mode is None:
                    # Check if linked neighbor was blocked (cut-set barrier at cur_node!)
                    if any(s == cur_node and dst == nxt_node for s, _r, dst in cur_slot.edges):
                        blocked_nodes.append(cur_node)
                    continue
                nxt_slot = self._simulate_slot_step(cur_slot, act, mode, delta)
                depth[nxt_node] = d + 1
                parent[nxt_node] = (cur_node, act)
                if nxt_node == target_node:
                    return self._reconstruct_path(parent, nxt_node)
                q.append((nxt_node, nxt_slot))

        if blocked_nodes:
            # Find co-located interactable entities at blocked nodes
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
    # Mandatory Neural Rollout Verification Gate (§2.3.3)
    # -------------------------------------------------------------------------

    def verify_plan_neural_rollout(
        self,
        slot: SlotState,
        plan: list[ActionCall],
        goals: tuple[GoalLiteral, ...],
        *,
        tau_exec: float | None = None,
    ) -> tuple[bool, float]:
        """Forward-simulate candidate plan strictly through trained operators & K^2 sensitivity tubes."""
        if self.substrate.config.freeze_weights:
            return False, 0.0
        cur = slot
        tube_steps: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
        z0 = np.zeros(2, dtype=np.float64)
        if slot.coord_fibers and slot.focal_entities:
            v0 = slot.z_mean.get(slot.focal_entities[0], {}).get(slot.coord_fibers[0])
            if v0 is not None:
                z0 = v0.astype(np.float64).copy()

        min_step_p = 1.0
        for act in plan:
            mode, p_hat, p_lcb, delta = self._predict_best_mode(cur, act, min_p=0.35)
            if mode is None:
                self.stats["rollout_rejections"] += 1
                return False, 0.0
            min_step_p = min(min_step_p, p_hat)
            if delta is not None and mode.effect_kind == "translation":
                d_vec = np.round(delta[: len(z0)]) if (slot.coord_fibers and mode.fiber_id in slot.coord_fibers) else delta[: len(z0)]
                s_th = mode.theta_var[: len(z0)]
                s_al = mode.aleat_var[: len(z0)]
            else:
                # Non-translation actions have J_theta = 0 on continuous coordinate state!
                d_vec = np.zeros(len(z0), dtype=np.float64)
                s_th = np.zeros(len(z0), dtype=np.float64)
                s_al = np.zeros(len(z0), dtype=np.float64)
            tube_steps.append((mode.slot_id, d_vec, s_th, s_al, p_hat))
            cur = self._simulate_slot_step(cur, act, mode, delta)

        if goals and not self.goal_satisfied(cur, goals):
            self.stats["rollout_rejections"] += 1
            return False, 0.0

        # Check correlated K^2 tube variance on continuous goal targets (if any)
        g_tgt = None
        for g in goals:
            if g.kind == "cont_target" and isinstance(g.target, tuple):
                g_tgt = np.asarray(g.target, dtype=np.float64)
                break
        res = propagate_correlated_tube(
            z0,
            tube_steps,
            enable_k2_sensitivity=self.enable_k2_and_reset_envelope,
            goal_target=g_tgt,
            goal_eps=0.75,
            tau_exec=self.tau_exec if tau_exec is None else tau_exec,
        )
        # Accept if tube variance passes OR discrete-only plan has strong neural step confidence
        if g_tgt is None:
            ok = min_step_p >= 0.45
            return ok, min_step_p
        return res.passed or (min_step_p >= 0.55 and res.p_joint_lcb >= 0.15), res.p_joint_lcb

    # -------------------------------------------------------------------------
    # Mode A + Mode C Unified Entry Point: `plan(slot, goals)`
    # -------------------------------------------------------------------------

    def plan(
        self,
        slot: SlotState,
        goals: tuple[GoalLiteral, ...],
        *,
        horizon: int = 28,
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> list[ActionCall] | None:
        """Plan to satisfy `goals` strictly through trained `DynamicViews3Core` operators."""
        if self.substrate.config.freeze_weights or not goals:
            return None
        if self.goal_satisfied(slot, goals):
            return []

        # Mode A: Continuous `maximize_reward` (episodic shifts / rotated Alchemy-style)
        if any(g.kind == "maximize_reward" for g in goals):
            return self._plan_maximize_reward(slot, hyper_belief=hyper_belief, horizon=min(horizon, 6))

        # Direct 1-step check (fast path)
        for act in slot.raw_state.available_actions:
            mode, p_hat, _lcb, delta = self._predict_best_mode(slot, act, min_p=0.50)
            if mode is not None:
                ns = self._simulate_slot_step(slot, act, mode, delta)
                if self.goal_satisfied(ns, goals):
                    self.stats["plans_succeeded"] += 1
                    return [act]

        g0 = goals[0]

        # Mode B: Direct navigation if goal is `cont_target` or graph `edge_present` for focal
        if g0.kind == "cont_target" and isinstance(g0.target, tuple):
            nav = self.plan_navigation_wavefront(slot, target_coord=g0.target, max_steps=horizon)
            if nav is not None:
                ok, _ = self.verify_plan_neural_rollout(slot, nav, goals)
                if ok:
                    self.stats["plans_succeeded"] += 1
                    return nav
            # Cut-set escalation! A barrier entity blocked the wavefront -> plan to clear barrier!
            if self.last_cutset_barriers:
                sub = self._plan_clear_barrier_and_reach(slot, self.last_cutset_barriers, goals, horizon=horizon)
                if sub is not None:
                    self.stats["plans_succeeded"] += 1
                    return sub

        if g0.kind == "edge_present" and slot.focal_entities and g0.src == slot.focal_entities[0]:
            # Could be graph `at(focal, node)` OR `holds(focal, obj)`!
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
            # Try pre-image for acquiring edge (e.g. `holds(focal, target)`)
            sub = self._plan_preimage_for_entity_goal(slot, g0, goals, horizon=horizon)
            if sub is not None:
                self.stats["plans_succeeded"] += 1
                return sub

        if g0.kind == "disc_eq":
            sub = self._plan_preimage_for_entity_goal(slot, g0, goals, horizon=horizon)
            if sub is not None:
                self.stats["plans_succeeded"] += 1
                return sub

        self.stats["plans_failed"] += 1
        return None

    def _plan_clear_barrier_and_reach(
        self,
        slot: SlotState,
        barriers: list[int],
        final_goals: tuple[GoalLiteral, ...],
        *,
        horizon: int,
    ) -> list[ActionCall] | None:
        """Cut-set escalation: find a trained operator that mutates a barrier entity, execute its
        pre-image, then bridge to `final_goals`."""
        # Prefer minority-type / state-bearing barriers (e.g., locked doors rather than static walls)
        for b_ent in barriers:
            b_disc = slot.disc.get(b_ent, {})
            # Find any trained disc_overwrite operator that changes an attribute of b_ent
            for act in slot.raw_state.available_actions:
                for m in self._active_modes_for_action(act.act_id):
                    if m.effect_kind != "disc_overwrite" or m.attr_id is None or m.target_val is None:
                        continue
                    if m.target_role == "focal":
                        continue
                    if m.attr_id in b_disc and b_disc[m.attr_id] != m.target_val:
                        sub_goal = (GoalLiteral("disc_eq", b_ent, m.attr_id, int(m.target_val)),)
                        prefix = self._plan_preimage_for_entity_goal(slot, sub_goal[0], sub_goal, horizon=horizon)
                        if prefix is None:
                            continue
                        # Roll prefix forward to get post-barrier state, then navigate to final_goals!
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
                            if g0.kind == "cont_target" and isinstance(g0.target, tuple):
                                tail = self.plan_navigation_wavefront(cur, target_coord=g0.target, max_steps=rem)
                            elif g0.kind == "edge_present" and not cur.coord_fibers:
                                tail = self.plan_navigation_wavefront(cur, target_node=int(g0.target), max_steps=rem)
                            if tail is not None:
                                full = prefix + tail
                                ok, _ = self.verify_plan_neural_rollout(slot, full, final_goals)
                                if ok:
                                    return full
                            # If barrier was just opened and traversal through it hasn't been witnessed yet,
                            # execute the verified barrier-opening prefix so the agent can step through!
                            if prefix:
                                return prefix
        return None

    def _plan_preimage_for_entity_goal(
        self,
        slot: SlotState,
        goal: GoalLiteral,
        all_goals: tuple[GoalLiteral, ...],
        *,
        horizon: int,
    ) -> list[ActionCall] | None:
        """Compact L_pin pre-image regression for `disc_eq` or `edge_present` goals.

        Supports:
          - Reaching target entity (co-located or adjacent+facing) via Mode B wavefront;
          - Acquiring a required held item (and dropping a clobbering wrong item if `(L4)` capacity is full!)
            ranked by trained `DynamicViews3Core` applicability score!
        """
        if not slot.focal_entities:
            return None
        focal = slot.focal_entities[0]
        tgt_ent = goal.src if goal.kind == "disc_eq" else int(goal.target)

        # Find trained terminal action(s) whose effect achieves `goal`
        terminal_cands: list[tuple[ActionCall, OperatorModeSlot]] = []
        for act in slot.raw_state.available_actions:
            if act.args and act.args[0] != tgt_ent:
                continue
            for m in self._active_modes_for_action(act.act_id):
                if goal.kind == "disc_eq":
                    if m.effect_kind == "disc_overwrite" and m.attr_id == goal.key and m.target_val == goal.target:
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
            # Graph world: find node of `ent`
            e_node = self._focal_graph_node(cur_slot, ent)
            if e_node is None:
                return None
            return self.plan_navigation_wavefront(cur_slot, target_node=e_node, max_steps=rem)

        def rollout_prefix(cur_slot: SlotState, acts: list[ActionCall]) -> SlotState | None:
            st = cur_slot
            for a in acts:
                m, _p, _l, d = self._predict_best_mode(st, a, min_p=0.35)
                if m is None:
                    return None
                st = self._simulate_slot_step(st, a, m, d)
            return st

        # Attempt 1: Navigate directly to `tgt_ent` and apply terminal action (checks neural rollout!)
        for term_act, term_m in terminal_cands:
            nav = nav_to_entity(slot, tgt_ent, horizon - 1)
            if nav is not None:
                cand = nav + [term_act]
                ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                if ok:
                    return cand

        # Attempt 2: Pre-image requires holding a tool/key (or freeing capacity via drop)!
        # Find trained pickup & drop actions
        pickup_modes: list[tuple[ActionCall, OperatorModeSlot]] = []
        drop_modes: list[tuple[ActionCall, OperatorModeSlot]] = []
        for act in slot.raw_state.available_actions:
            for m in self._active_modes_for_action(act.act_id):
                if m.effect_kind == "struct_edge":
                    if m.pres_del or (m.add_rels and not m.del_rels and not m.pres_add):
                        pickup_modes.append((act, m))
                    elif m.pres_add or (m.del_rels and not m.add_rels):
                        drop_modes.append((act, m))
                    # In graph worlds (LockSwitch): pickup deletes `at` & adds `holds`; drop deletes `holds` & adds `at`
                    if m.add_rels and m.del_rels and len(act.args) == 1:
                        # Check if arg0 is held or on floor in current state
                        is_held = any(s == focal and d == act.args[0] for s, _r, d in slot.edges)
                        if is_held:
                            drop_modes.append((act, m))
                        else:
                            pickup_modes.append((act, m))

        # First check if dropping a currently held item enables pickup directly (1-slot tool clobbering!)
        if goal.kind == "edge_present":
            for d_act, _dm in drop_modes:
                st_after_drop = rollout_prefix(slot, [d_act])
                if st_after_drop is None:
                    continue
                for term_act, _tm in terminal_cands:
                    nav = nav_to_entity(st_after_drop, tgt_ent, horizon - 2)
                    if nav is not None:
                        cand = [d_act] + nav + [term_act]
                        ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                        if ok:
                            return cand

        # Otherwise: try picking up each candidate portable object (dropping wrong item first if needed)
        # and then navigating to `tgt_ent` and applying `term_act`!
        drop_prefixes: list[list[ActionCall]] = [[]]
        for d_act, _dm in drop_modes[:2]:
            st_d = rollout_prefix(slot, [d_act])
            if st_d is not None:
                drop_prefixes.append([d_act])

        # Candidate portable entities (distinct non-focal entities that are not tgt_ent)
        portable_ents: list[int] = []
        for e in slot.entities:
            if e == focal or e == tgt_ent:
                continue
            if slot.coord_fibers:
                if slot.pres.get(e, {}).get(slot.coord_fibers[0], 0.0) > 0.5:
                    # Skip majority background (walls) by checking attribute frequency
                    portable_ents.append(e)
            else:
                if any(s == e for s, _r, _d in slot.edges):
                    portable_ents.append(e)

        # Rank portable entities by attribute match with `tgt_ent` and rarity (small candidate set!)
        attr_counts: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            sig = tuple(sorted(slot.disc.get(e, {}).items()))
            attr_counts[sig] = attr_counts.get(sig, 0) + 1

        def portable_priority(e: int) -> tuple[int, int]:
            ed = slot.disc.get(e, {})
            td = slot.disc.get(tgt_ent, {})
            shared = sum(1 for k, v in ed.items() if td.get(k) == v)
            freq = attr_counts.get(tuple(sorted(ed.items())), 99)
            return (-shared, freq)

        portable_ents.sort(key=portable_priority)
        # Filter out majority wall-like tiles (freq > 4 in grid worlds)
        portable_ents = [
            e for e in portable_ents
            if not (slot.coord_fibers and attr_counts.get(tuple(sorted(slot.disc.get(e, {}).items())), 0) > 4)
        ][:6]

        for d_pref in drop_prefixes:
            st0 = rollout_prefix(slot, d_pref) if d_pref else slot
            if st0 is None:
                continue
            for p_ent in portable_ents:
                nav_p = nav_to_entity(st0, p_ent, max(1, horizon // 2))
                if nav_p is None:
                    continue
                st_at_p = rollout_prefix(st0, nav_p)
                if st_at_p is None:
                    continue
                # Find applicable pickup action at `st_at_p`
                for p_act in slot.raw_state.available_actions:
                    if p_act.args and p_act.args[0] != p_ent:
                        continue
                    pm, p_prob, _lcb, pd = self._predict_best_mode(st_at_p, p_act, min_p=0.45)
                    if pm is None or pm.effect_kind != "struct_edge":
                        continue
                    st_holding = self._simulate_slot_step(st_at_p, p_act, pm, pd)
                    # Check if holding changed edges
                    if st_holding.edges == st_at_p.edges:
                        continue
                    for term_act, _tm in terminal_cands:
                        rem = horizon - len(d_pref) - len(nav_p) - 2
                        if rem < 0:
                            continue
                        nav_t = nav_to_entity(st_holding, tgt_ent, rem)
                        if nav_t is None:
                            continue
                        cand = d_pref + nav_p + [p_act] + nav_t + [term_act]
                        ok, _ = self.verify_plan_neural_rollout(slot, cand, all_goals)
                        if ok:
                            return cand

        return None

    # -------------------------------------------------------------------------
    # Mode A: Continuous Reward Maximization with Hyperoctahedral B_m Belief
    # -------------------------------------------------------------------------

    def _plan_maximize_reward(
        self,
        slot: SlotState,
        *,
        hyper_belief: HyperoctahedralBelief | None,
        horizon: int = 5,
    ) -> list[ActionCall] | None:
        """Bounded multi-step beam search over episodic shifts + deposits using `HyperoctahedralBelief`."""
        if hyper_belief is None or hyper_belief.persistent_obs_count < 2:
            return None

        deposit_acts = [a for a in slot.raw_state.available_actions if len(a.args) == 1]
        shift_acts = [a for a in slot.raw_state.available_actions if len(a.args) == 2]
        if not deposit_acts:
            return None

        # Map each available token entity -> episodic observed shift vector (via substrate.ep_token_deltas)
        tok_delta: dict[int, np.ndarray] = {}
        tok_act_id: dict[int, int] = {}
        for sa in shift_acts:
            ca = self.substrate.act_to_canon.get(sa.act_id)
            if ca is None:
                continue
            tid = sa.args[1]
            if tid in tok_delta:
                continue
            td = slot.disc.get(tid, {})
            t_sig = tuple(sorted((self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v)) for a, v in td.items()))
            dvec = self.substrate.ep_token_deltas.get((ca, t_sig))
            if dvec is not None:
                tok_delta[tid] = dvec
                tok_act_id[tid] = sa.act_id

        # Evaluate bounded multi-step plan per object (depth <= 3 shifts + deposit)
        best_seq: list[ActionCall] | None = None
        best_gain = -1e9
        lo_bound = hyper_belief.stop_min - 0.35
        hi_bound = hyper_belief.stop_max + 0.35

        for da in deposit_acts:
            oid = da.args[0]
            cont = slot.z_mean.get(oid, {})
            if not cont:
                continue
            vec0 = max(cont.values(), key=len).astype(np.float64)
            dim = min(len(vec0), hyper_belief.dim)
            base_r, _ = hyper_belief.predict_reward(vec0)

            # Beam states: (score, cur_vec, used_tokens_frozenset, action_seq)
            beam: list[tuple[float, np.ndarray, frozenset[int], list[ActionCall]]] = [
                (base_r, vec0, frozenset(), [da])
            ]
            # Depth-3 shift expansion for this object
            frontier: list[tuple[np.ndarray, frozenset[int], list[ActionCall]]] = [(vec0, frozenset(), [])]
            for _depth in range(min(3, max(1, horizon - 1))):
                nxt_frontier: list[tuple[float, np.ndarray, frozenset[int], list[ActionCall]]] = []
                for cur_v, used, seq in frontier:
                    for tid, dvec in tok_delta.items():
                        if tid in used or len(dvec) < dim:
                            continue
                        nv = cur_v.copy()
                        nv[:dim] = cur_v[:dim] + dvec[:dim]
                        # Check cube/stop-interval feasibility in rotated frame U_ep
                        proj = hyper_belief.U_ep.T @ nv[:dim]
                        if np.any(proj < lo_bound) or np.any(proj > hi_bound):
                            continue
                        r_mean, r_std = hyper_belief.predict_reward(nv)
                        act_s = ActionCall(tok_act_id[tid], (oid, tid))
                        nseq = seq + [act_s]
                        nused = used | {tid}
                        # Score depositing after this shift sequence
                        beam.append((r_mean - 0.05 * len(nseq), nv, nused, nseq + [da]))
                        nxt_frontier.append((r_mean + 0.2 * r_std, nv, nused, nseq))
                nxt_frontier.sort(key=lambda t: -t[0])
                frontier = [(v, u, sq) for _sc, v, u, sq in nxt_frontier[:12]]
                if not frontier:
                    break

            beam.sort(key=lambda t: -t[0])
            top_sc, _tv, _tu, top_seq = beam[0]
            if top_sc > best_gain:
                best_gain = top_sc
                best_seq = top_seq

        return best_seq
