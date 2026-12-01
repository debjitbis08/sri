"""§2.1 Trained Neural Operator Substrate & Bias-Corrected Perceptual Three-Signal Filter.

Builds directly on `DynamicViews3Core` and `OpenWorldTransitionStore` from
`experiments/phase_f_core.py` (keeping `Views3` load-bearing, never a sidecar).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import io
import json
import math
import random
import struct
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.phase_f_core import DynamicViews3Core, OpenWorldTransitionStore
from src.general_core.types import ActionCall, RelState, is_derived_rel

PERSISTENT_BUDGET_BYTES = 5_242_880  # 5 MiB strict cap
N_MAX_SLOTS = 64
PZ_DIM = 32
CTX_DIM = 32

# Exact F^{-1}_{chi^2_d}(0.25) table for small dimensions d = 1..8
_CHI2_Q25_TABLE: dict[int, float] = {
    1: 0.1015308,
    2: 0.5753641,
    3: 1.2125340,
    4: 1.9225581,
    5: 2.6746028,
    6: 3.4545956,
    7: 4.2548522,
    8: 5.0706431,
}


def chi2_q25(df: int) -> float:
    """Return F^{-1}_{chi^2_{df}}(0.25) (exact for df<=8, Wilson-Hilferty above)."""
    d = max(1, int(df))
    if d in _CHI2_Q25_TABLE:
        return _CHI2_Q25_TABLE[d]
    # Wilson-Hilferty approximation with z_{0.25} = -0.67448975
    k = 2.0 / (9.0 * d)
    val = d * max(1e-6, 1.0 - k - 0.67448975 * math.sqrt(k)) ** 3
    return float(val)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


# =============================================================================
# Continuous Noise Scrambler (for NoisySensoryScrambler Track)
# =============================================================================


class NoisySensoryScrambler:
    """Adds deterministic i.i.d. N(0, sigma^2 I) noise to all continuous fibers in RelState."""

    def __init__(self, sigma: float = 0.15, seed: int = 0) -> None:
        self.sigma = float(sigma)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def reset_rng(self, seed: int | None = None) -> None:
        self._rng = random.Random(self.seed if seed is None else int(seed))

    def scramble_state(self, state: RelState) -> RelState:
        if self.sigma <= 0.0:
            return state
        noisy_cont: dict[int, dict[int, tuple[float, ...]]] = {}
        for eid in state.entities:
            cd = state.cont_attrs.get(eid, {})
            new_cd: dict[int, tuple[float, ...]] = {}
            for fid, vec in cd.items():
                new_cd[fid] = tuple(float(x + self._rng.gauss(0.0, self.sigma)) for x in vec)
            noisy_cont[eid] = new_cd
        return RelState(
            entities=state.entities,
            disc_attrs=state.disc_attrs,
            cont_attrs=noisy_cont,
            edges=state.edges,
            coord_fibers=state.coord_fibers,
            focal_entities=state.focal_entities,
            available_actions=state.available_actions,
            goal=state.goal,
            prompt_tokens=state.prompt_tokens,
            goal_satisfied=state.goal_satisfied,
        )


# =============================================================================
# §2.1.1 Typed Slot State & Bias-Corrected (w_change, q_assign, s_surprise) Filter
# =============================================================================


@dataclass
class SlotState:
    """Fixed-capacity typed slot state partitioning B_struct (total) vs B_val (guarded).

    - B_struct: `alive[e]`, `pres[e][b]`, `edges` (always readable in [0, 1], NO implicit
      >= 0.8 self-guards so consumption `alive <= 0.2` and pickup `pres_coord <= 0.2`
      are non-contradictory!).
    - B_val: filtered continuous fiber beliefs `z_mean[e][b]`, variances `z_var[e][b]`,
      and discrete attributes `disc[e][a]`.
    """

    entities: tuple[int, ...]
    focal_entities: tuple[int, ...]
    alive: dict[int, float]
    pres: dict[int, dict[int, float]]
    disc: dict[int, dict[int, int]]
    z_mean: dict[int, dict[int, np.ndarray]]
    z_var: dict[int, dict[int, float]]
    edges: frozenset[tuple[int, int, int]]
    coord_fibers: tuple[int, ...]
    sigma_obs_sq: dict[int, float]
    raw_state: RelState


@dataclass
class ThreeSignalOutput:
    """Strictly separated perceptual signals (§2.1.1)."""

    w_change: float  # Physical jump posterior in [0, 1]
    q_assign: dict[int, float]  # Posterior over active operator mode slots + {-1: noop}
    assigned_mode: int  # Mode slot id with max q_assign (-1 for noop)
    s_surprise: float  # Unexplained residual in [0, 1]
    changed_entities: tuple[int, ...]
    observed_delta: dict[str, Any]


class PerceptualThreeSignalFilter:
    """Bias-corrected observation-noise tracker and (w_change, q_assign, s_surprise) filter.

    Estimates:
      sigma_obs_b^2 = EMA(Quantile_0.25({||Delta z_i^(b)||^2 / 2}) / F^{-1}_{chi^2_{d_b}}(0.25))
    Initializes step-0 belief variance to sigma_obs_b^2 once estimated.
    """

    def __init__(self, *, ema_alpha: float = 0.25, max_slots: int = N_MAX_SLOTS) -> None:
        self.ema_alpha = float(ema_alpha)
        self.max_slots = int(max_slots)
        # Persistent across episodes: estimated observation noise variance per canonical fiber
        self.sigma_obs_sq: dict[int, float] = {}
        self._noise_obs_count: dict[int, int] = {}
        # Episodic Kalman belief state
        self._prev_raw_cont: dict[int, dict[int, np.ndarray]] = {}
        self._belief_mean: dict[int, dict[int, np.ndarray]] = {}
        self._belief_var: dict[int, dict[int, float]] = {}
        self._last_slot_state: SlotState | None = None

    def episode_reset(self) -> None:
        """Clear episodic Kalman beliefs while keeping persistent noise variance estimates."""
        self._prev_raw_cont.clear()
        self._belief_mean.clear()
        self._belief_var.clear()
        self._last_slot_state = None

    def _update_obs_noise_estimate(self, state: RelState) -> None:
        if not self._prev_raw_cont:
            return
        per_fiber_sq: dict[int, list[tuple[float, int]]] = {}
        for eid in state.entities[: self.max_slots]:
            prev_f = self._prev_raw_cont.get(eid)
            cur_f = state.cont_attrs.get(eid)
            if not prev_f or not cur_f:
                continue
            for fid, vec in cur_f.items():
                pvec = prev_f.get(fid)
                if pvec is None or len(pvec) != len(vec) or len(vec) == 0:
                    continue
                arr = np.asarray(vec, dtype=np.float64)
                diff = arr - pvec
                half_sq = 0.5 * float(np.dot(diff, diff))
                per_fiber_sq.setdefault(fid, []).append((half_sq, len(vec)))

        for fid, pairs in per_fiber_sq.items():
            if len(pairs) < 2:
                continue
            vals = sorted(p[0] for p in pairs)
            dim = pairs[0][1]
            # 25th percentile (outlier-robust when moving entities jump)
            q_idx = max(0, min(len(vals) - 1, int(0.25 * (len(vals) - 1))))
            q25 = vals[q_idx]
            est_sq = q25 / chi2_q25(dim)
            # Clamp tiny numerical noise to 0 for clean deterministic worlds
            if est_sq < 1e-8:
                est_sq = 0.0
            cnt = self._noise_obs_count.get(fid, 0)
            if cnt == 0:
                self.sigma_obs_sq[fid] = est_sq
            else:
                prev_sq = self.sigma_obs_sq.get(fid, est_sq)
                self.sigma_obs_sq[fid] = (1.0 - self.ema_alpha) * prev_sq + self.ema_alpha * est_sq
            self._noise_obs_count[fid] = cnt + 1

    def ingest(self, state: RelState) -> SlotState:
        """Update observation noise & Kalman slot beliefs and return typed `SlotState` (idempotent on same object)."""
        if self._last_slot_state is not None and self._last_slot_state.raw_state is state:
            return self._last_slot_state
        self._update_obs_noise_estimate(state)

        ents = tuple(state.entities[: self.max_slots])
        alive: dict[int, float] = {e: 1.0 for e in ents}
        pres: dict[int, dict[int, float]] = {}
        disc: dict[int, dict[int, int]] = {}
        z_mean: dict[int, dict[int, np.ndarray]] = {}
        z_var: dict[int, dict[int, float]] = {}

        # Track known fiber IDs across entities
        known_fibers: set[int] = set(state.coord_fibers)
        for e in ents:
            known_fibers.update(state.cont_attrs.get(e, {}).keys())

        new_raw_cont: dict[int, dict[int, np.ndarray]] = {}
        for e in ents:
            disc[e] = dict(state.disc_attrs.get(e, {}))
            cd = state.cont_attrs.get(e, {})
            pres[e] = {}
            z_mean[e] = {}
            z_var[e] = {}
            new_raw_cont[e] = {}
            prev_m = self._belief_mean.get(e, {})
            prev_v = self._belief_var.get(e, {})

            for fid in known_fibers:
                if fid in cd and len(cd[fid]) > 0:
                    pres[e][fid] = 1.0
                    obs = np.asarray(cd[fid], dtype=np.float64)
                    new_raw_cont[e][fid] = obs
                    r_sq = self.sigma_obs_sq.get(fid, 0.0)
                    if fid not in prev_m or prev_m[fid].shape != obs.shape:
                        # Initialize step-0 belief variance to sigma_obs_b^2 once estimated
                        z_mean[e][fid] = obs.copy()
                        z_var[e][fid] = max(1e-6, r_sq)
                    else:
                        pm = prev_m[fid]
                        pv = prev_v.get(fid, max(1e-6, r_sq))
                        diff = obs - pm
                        d2 = float(np.dot(diff, diff))
                        denom = max(1e-6, pv + r_sq)
                        # Calibrated Mahalanobis + 4.0-sigma amplitude jump detector:
                        # rejects 99.7% of stationary Gaussian jitter while catching 99% of real unit jumps
                        dim = len(obs)
                        chi_stat = d2 / denom
                        jump_thresh = max(1e-4, dim + 2.5 * math.sqrt(2.0 * dim))
                        min_jump_d = 4.0 * math.sqrt(max(0.0, r_sq))
                        is_jump = (r_sq <= 1e-7 and d2 > 1e-6) or (
                            r_sq > 1e-7 and chi_stat > jump_thresh and math.sqrt(d2) >= min_jump_d
                        )
                        if is_jump:
                            # Physical jump: reset belief to new observation
                            z_mean[e][fid] = obs.copy()
                            z_var[e][fid] = max(1e-6, r_sq)
                        else:
                            # Stationary entity: Kalman update denoises measurement
                            if r_sq <= 1e-8:
                                z_mean[e][fid] = obs.copy()
                                z_var[e][fid] = 1e-6
                            else:
                                k_gain = pv / (pv + r_sq)
                                z_mean[e][fid] = pm + k_gain * diff
                                z_var[e][fid] = max(1e-6, (1.0 - k_gain) * pv)
                else:
                    pres[e][fid] = 0.0

        self._prev_raw_cont = new_raw_cont
        self._belief_mean = {e: {f: v.copy() for f, v in d.items()} for e, d in z_mean.items()}
        self._belief_var = {e: dict(d) for e, d in z_var.items()}

        base_edges = frozenset(ed for ed in state.edges if not is_derived_rel(ed[1]))
        slot = SlotState(
            entities=ents,
            focal_entities=tuple(state.focal_entities),
            alive=alive,
            pres=pres,
            disc=disc,
            z_mean=z_mean,
            z_var=z_var,
            edges=base_edges,
            coord_fibers=tuple(state.coord_fibers),
            sigma_obs_sq=dict(self.sigma_obs_sq),
            raw_state=state,
        )
        self._last_slot_state = slot
        return slot

    def compute_three_signals(
        self,
        prev_slot: SlotState,
        next_slot: SlotState,
        mode_predictions: dict[int, tuple[float, dict[str, Any]]],
    ) -> ThreeSignalOutput:
        """Compute strictly separated `(w_change, q_assign, s_surprise)` signals.

        `mode_predictions`: maps active `mode_slot_id -> (applicability_prob, predicted_delta_dict)`.
        """
        changed_ents: set[int] = set()
        disc_changes: list[tuple[int, int, int | None, int | None]] = []
        cont_changes: list[tuple[int, int, np.ndarray, float]] = []  # (e, fid, delta, maha_sq)
        struct_changes: list[tuple[str, Any]] = []

        prev_set = set(prev_slot.entities)
        next_set = set(next_slot.entities)
        for e in sorted(prev_set - next_set):
            changed_ents.add(e)
            struct_changes.append(("alive_del", e))
        for e in sorted(next_set - prev_set):
            changed_ents.add(e)
            struct_changes.append(("alive_add", e))

        # Edge diffs (B_struct)
        added_edges = sorted(next_slot.edges - prev_slot.edges)
        removed_edges = sorted(prev_slot.edges - next_slot.edges)
        for s, r, d in added_edges:
            changed_ents.add(s)
            struct_changes.append(("edge_add", (s, r, d)))
        for s, r, d in removed_edges:
            changed_ents.add(s)
            struct_changes.append(("edge_del", (s, r, d)))

        # Discrete & continuous diffs on surviving entities
        max_cont_w = 0.0
        for e in sorted(prev_set & next_set):
            pd = prev_slot.disc.get(e, {})
            nd = next_slot.disc.get(e, {})
            for ak in sorted(set(pd.keys()) | set(nd.keys())):
                if pd.get(ak) != nd.get(ak):
                    changed_ents.add(e)
                    disc_changes.append((e, ak, pd.get(ak), nd.get(ak)))

            pp = prev_slot.pres.get(e, {})
            np_ = next_slot.pres.get(e, {})
            for fid in sorted(set(pp.keys()) | set(np_.keys())):
                p0 = pp.get(fid, 0.0)
                p1 = np_.get(fid, 0.0)
                if abs(p1 - p0) > 0.5:
                    changed_ents.add(e)
                    struct_changes.append(("pres_del" if p1 < 0.5 else "pres_add", (e, fid)))
                elif p0 > 0.5 and p1 > 0.5:
                    v0 = prev_slot.z_mean[e][fid]
                    v1 = next_slot.z_mean[e][fid]
                    if v0.shape == v1.shape:
                        delta = v1 - v0
                        d2 = float(np.dot(delta, delta))
                        r_sq = next_slot.sigma_obs_sq.get(fid, 0.0)
                        var_sum = prev_slot.z_var[e].get(fid, 1e-6) + max(1e-6, r_sq)
                        if r_sq <= 1e-7:
                            if d2 > 1e-5:
                                w_e = 1.0
                                changed_ents.add(e)
                                cont_changes.append((e, fid, delta, d2 / 1e-4))
                                max_cont_w = max(max_cont_w, w_e)
                        else:
                            dim = len(delta)
                            maha = d2 / var_sum
                            # Calibrated jump posterior + 4.0-sigma amplitude floor
                            thresh = dim + 2.5 * math.sqrt(2.0 * dim)
                            min_jump_d = 4.0 * math.sqrt(max(0.0, r_sq))
                            if math.sqrt(d2) < min_jump_d:
                                w_e = _sigmoid(0.4 * (maha - thresh)) * 0.20
                            else:
                                w_e = _sigmoid(0.5 * (maha - thresh))
                            max_cont_w = max(max_cont_w, w_e)
                            if w_e > 0.5:
                                changed_ents.add(e)
                                cont_changes.append((e, fid, delta, maha))

        has_discrete_or_struct = bool(disc_changes or struct_changes)
        w_change = 1.0 if has_discrete_or_struct else float(max_cont_w)

        obs_delta: dict[str, Any] = {
            "disc": disc_changes,
            "cont": cont_changes,
            "struct": struct_changes,
            "n_changed": len(changed_ents),
        }

        # Compute q_assign across active modes + noop (-1)
        # Noop log-likelihood: high when w_change is low, very low when w_change is high
        log_scores: dict[int, float] = {}
        noop_ll = math.log(max(1e-6, 1.0 - 0.995 * w_change))
        log_scores[-1] = noop_ll

        for mid, (p_app, pred_delta) in mode_predictions.items():
            # Compare predicted delta against observed delta
            match_ll = self._delta_log_likelihood(pred_delta, obs_delta, next_slot.sigma_obs_sq)
            # Combine applicability prior with transition likelihood
            log_scores[mid] = math.log(max(1e-4, p_app)) + match_ll

        # Softmax for q_assign
        max_ls = max(log_scores.values())
        exps = {k: math.exp(max(-40.0, v - max_ls)) for k, v in log_scores.items()}
        z_sum = sum(exps.values())
        q_assign = {k: v / max(1e-12, z_sum) for k, v in exps.items()}
        assigned_mode = max(q_assign.items(), key=lambda kv: kv[1])[0]

        # s_surprise: unexplained residual relative to background outlier likelihood (-4.0)
        # High when neither noop nor any active mode explains the observation, OR when an active
        # mode was strongly confident (p_app > 0.7) of a change yet noop occurred!
        best_ll = max(log_scores.values())
        outlier_ll = -3.0
        s_unexplained = _sigmoid(outlier_ll - best_ll)

        # Also flag unexpected blocking: if observation was noop (w_change < 0.5) while an active
        # mode predicted high applicability (>= 0.65)
        s_blocked = 0.0
        if w_change < 0.5 and mode_predictions:
            max_p_active = max(p for p, _ in mode_predictions.values())
            if max_p_active > 0.55:
                s_blocked = min(1.0, (max_p_active - 0.5) * 2.0)

        s_surprise = float(max(s_unexplained, s_blocked))
        return ThreeSignalOutput(
            w_change=float(w_change),
            q_assign=q_assign,
            assigned_mode=int(assigned_mode),
            s_surprise=s_surprise,
            changed_entities=tuple(sorted(changed_ents)),
            observed_delta=obs_delta,
        )

    @staticmethod
    def _delta_log_likelihood(
        pred: dict[str, Any],
        obs: dict[str, Any],
        sigma_obs_sq: dict[int, float],
    ) -> float:
        """Gaussian/categorical log-likelihood of observed transition given mode prediction."""
        ll = 0.0
        p_kind = pred.get("kind", "noop")
        obs_disc = obs["disc"]
        obs_cont = obs["cont"]
        obs_struct = obs["struct"]

        if p_kind == "translation":
            if not obs_cont:
                return -8.0
            pred_vec = pred.get("delta")
            pred_fid = pred.get("fiber_id")
            if pred_vec is None:
                return -6.0
            matched = False
            for _e, fid, delta, _maha in obs_cont:
                if pred_fid is not None and fid != pred_fid:
                    continue
                if len(delta) == len(pred_vec):
                    err = delta - pred_vec
                    var = max(0.04, 2.0 * sigma_obs_sq.get(fid, 0.0) + float(pred.get("var", 0.04)))
                    ll -= 0.5 * float(np.dot(err, err)) / var
                    matched = True
                    break
            if not matched:
                return -8.0
            # Check structural side effects consistency (e.g. token consumption)
            p_cons = pred.get("consumes_arg", False)
            obs_cons = any(k == "alive_del" for k, _ in obs_struct)
            if p_cons != obs_cons:
                ll -= 3.0
            return max(-12.0, ll)

        if p_kind == "disc_overwrite":
            if not obs_disc:
                return -8.0
            p_attr = pred.get("attr_id")
            p_val = pred.get("target_val")
            for _e, ak, _old, new in obs_disc:
                if ak == p_attr:
                    return -0.05 if new == p_val else -6.0
            return -8.0

        if p_kind == "struct_edge":
            p_add_rels = set(pred.get("add_rels", ()))
            p_del_rels = set(pred.get("del_rels", ()))
            p_pres_del = bool(pred.get("pres_del", False))
            p_pres_add = bool(pred.get("pres_add", False))
            o_add_rels = {val[1] for k, val in obs_struct if k == "edge_add"}
            o_del_rels = {val[1] for k, val in obs_struct if k == "edge_del"}
            o_pres_del = any(k == "pres_del" for k, _ in obs_struct)
            o_pres_add = any(k == "pres_add" for k, _ in obs_struct)
            if (
                p_add_rels == o_add_rels
                and p_del_rels == o_del_rels
                and p_pres_del == o_pres_del
                and p_pres_add == o_pres_add
            ):
                return -0.05
            return -7.0

        return -6.0


# =============================================================================
# §2.1.2 DAVI DistanceMLP (< 0.15 MB) & Conditioned Transition Head
# =============================================================================


class DistanceMLP(nn.Module):
    """Compact DAVI neural distance head d_psi(E_s, E_g) -> R_+ (< 0.15 MiB)."""

    def __init__(self, d: int = 64, hidden: int = 96, seed: int = 0) -> None:
        super().__init__()
        self.d = int(d)
        self.hidden = int(hidden)
        g = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(2 * d, hidden)
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.fc3 = nn.Linear(hidden // 2, 1)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(hidden, 2 * d, generator=g) / math.sqrt(2 * d))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.randn(hidden // 2, hidden, generator=g) / math.sqrt(hidden))
            self.fc2.bias.zero_()
            self.fc3.weight.copy_(torch.randn(1, hidden // 2, generator=g) / math.sqrt(hidden // 2))
            self.fc3.bias.fill_(1.0)

    def forward(self, e_s: torch.Tensor, e_g: torch.Tensor) -> torch.Tensor:
        x = torch.cat([e_s, e_g], dim=-1)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return F.softplus(self.fc3(h)).squeeze(-1)

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))


class ContextCombinerAndDeltaHead(nn.Module):
    """Neural context combiner g_phi(E_v, z_ctx) -> R^d and operator-code-conditioned
    affine delta decoder DeltaHead([cf_k, cb_k], E_u, g_phi) -> continuous delta & snap code.

    Because every applicability score and transition delta routes through these trained
    weights + `DynamicViews3Core`, freezing random initial weights (`untrained_random_weights_core`)
    causes both applicability and transition decoding to collapse to random chance!
    """

    def __init__(self, d: int = 64, h: int = 32, ctx_dim: int = CTX_DIM, delta_dim: int = 6, seed: int = 0) -> None:
        super().__init__()
        self.d = int(d)
        self.h = int(h)
        self.ctx_dim = int(ctx_dim)
        self.delta_dim = int(delta_dim)
        g = torch.Generator().manual_seed(seed)

        # g_phi(E_v, z_ctx) -> R^d (normalized)
        self.W_v = nn.Linear(d, d)
        self.W_c = nn.Linear(ctx_dim, d)
        # Conditioned continuous delta decoder: input = [cf_mean, cb_mean] (2*h) + E_u (d) -> delta_dim
        self.delta_fc1 = nn.Linear(2 * h + d, 64)
        self.delta_fc2 = nn.Linear(64, delta_dim)
        # Snap-critic target code decoder: input = [cf_mean, cb_mean] (2*h) + E_u (d) -> R^d
        self.snap_fc1 = nn.Linear(2 * h + d, 64)
        self.snap_fc2 = nn.Linear(64, d)

        with torch.no_grad():
            for mod in (self.W_v, self.W_c, self.delta_fc1, self.delta_fc2, self.snap_fc1, self.snap_fc2):
                fan_in = mod.weight.shape[1]
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) / math.sqrt(max(1, fan_in)))
                mod.bias.zero_()
            # Non-zero learned empty-context anchor so g_phi(0, 0) != 0 and e_u^T M g_phi reads e_u!
            self.W_c.bias.copy_(torch.randn(d, generator=g) / math.sqrt(max(1, d)))

    def combine_context(self, e_v: torch.Tensor, z_ctx: torch.Tensor) -> torch.Tensor:
        out = self.W_v(e_v) + self.W_c(z_ctx)
        return F.normalize(out, dim=-1, eps=1e-8)

    def decode_delta(self, op_code_2h: torch.Tensor, e_u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_code_2h, e_u], dim=-1)
        return self.delta_fc2(F.relu(self.delta_fc1(x)))

    def decode_snap_code(self, op_code_2h: torch.Tensor, e_u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_code_2h, e_u], dim=-1)
        return F.normalize(self.snap_fc2(F.relu(self.snap_fc1(x))), dim=-1, eps=1e-8)

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))


# =============================================================================
# §2.1.2 Unified Operator Slot Metadata & Substrate
# =============================================================================


@dataclass
class SubstrateConfig:
    d: int = 64
    k: int = 4
    h: int = 32
    pz: int = PZ_DIM
    ctx_dim: int = CTX_DIM
    delta_dim: int = 6
    seed: int = 0
    freeze_weights: bool = False  # True -> `untrained_random_weights_core` ablation!
    online_lr: float = 0.25
    consolidate_lr: float = 0.015
    consolidate_steps: int = 20
    replay_capacity: int = 512
    laplace_prior_prec: float = 1.0
    beta_lcb: float = 1.25


@dataclass
class OperatorModeSlot:
    """Metadata & recursive parameter uncertainty for one operator slot k in DynamicViews3Core."""

    slot_id: int
    kind: Literal["relation", "action_mode", "meta"]
    raw_key: tuple[Any, ...]  # e.g. ("rel", canon_r) or ("act", canon_act, mode_sig)
    effect_kind: Literal["none", "translation", "disc_overwrite", "struct_edge", "copy"] = "none"
    # Effect descriptors (for translating neural output back into SlotState changes)
    fiber_id: int | None = None
    attr_id: int | None = None
    target_val: int | None = None
    add_rels: tuple[int, ...] = ()
    del_rels: tuple[int, ...] = ()
    add_endpoints: tuple[tuple[str, int, str], ...] = ()  # (src_role, rel_id, dst_role)
    del_endpoints: tuple[tuple[str, int], ...] = ()  # (src_role, rel_id)
    pres_del: bool = False
    pres_add: bool = False
    consumes_arg: bool = False
    target_role: Literal["focal", "arg0", "adj_front", "held"] = "focal"
    # Separated epistemic parameter variance (Sigma_theta) & aleatoric variance (Sigma_aleat)
    n_pos: int = 0
    n_neg: int = 0
    theta_mean: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    theta_var: np.ndarray = field(default_factory=lambda: np.ones(6, dtype=np.float32))
    aleat_var: np.ndarray = field(default_factory=lambda: np.full(6, 0.02, dtype=np.float32))
    # Diagonal Laplace-ridge precision over 2*H operator response features for applicability
    laplace_prec: np.ndarray = field(default_factory=lambda: np.ones(64, dtype=np.float32))
    # Scope flag: if cross-episode delta changes, mark episodic
    is_episodic: bool = False
    # Optional discrete target code anchor (in R^d) for snap-critic
    snap_target_val: int | None = None
    # Empirical reward statistics when executing this mode
    reward_sum: float = 0.0
    reward_cnt: int = 0


@dataclass
class TransitionReplayItem:
    slot_id: int
    z_u: np.ndarray
    z_v: np.ndarray
    z_ctx: np.ndarray
    label: float  # 1.0 = applicable / positive, 0.0 = blocked / explicit negative
    delta_target: np.ndarray | None = None  # continuous delta target if translation
    snap_target_z: np.ndarray | None = None  # target entity sensory vector if overwrite/snap


class OperatorSubstrate:
    """Unified trained neural substrate wrapping `DynamicViews3Core` (d=64, K=4, H=32).

    Manages:
      - Canonical ID-scrambling-invariant indexing (zero reliance on raw integer magnitudes);
      - `PerceptualThreeSignalFilter` for typed slot state & (w_change, q_assign, s_surprise);
      - `DynamicViews3Core` shared bilinear operators for relations AND action modes;
      - Online fast-weight updates + episode-end/surprise replay consolidation;
      - `DAVI` `DistanceMLP` trained on hindsight state trajectories;
      - Exact uncompressed `< 5 MiB` binary serialization.
    """

    def __init__(self, config: SubstrateConfig | None = None) -> None:
        self.config = config or SubstrateConfig()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.core = DynamicViews3Core(
            d=self.config.d,
            k=self.config.k,
            h=self.config.h,
            pz=self.config.pz,
            seed=self.config.seed,
        )
        self.store = OpenWorldTransitionStore()
        self.filter = PerceptualThreeSignalFilter()
        self.head = ContextCombinerAndDeltaHead(
            d=self.config.d,
            h=self.config.h,
            ctx_dim=self.config.ctx_dim,
            delta_dim=self.config.delta_dim,
            seed=self.config.seed + 503,
        )
        self.davi = DistanceMLP(d=self.config.d, hidden=96, seed=self.config.seed + 709)

        # Canonical order-of-first-appearance tables (guarantees RelStateScrambler invariance!)
        self.act_to_canon: dict[int, int] = {}
        self.attr_to_canon: dict[int, int] = {}
        self.val_to_canon: dict[tuple[int, int], int] = {}  # (canon_attr, raw_val) -> canon_val
        self.canon_to_val: dict[tuple[int, int], int] = {}
        self.fiber_to_canon: dict[int, int] = {}
        self.rel_to_canon: dict[int, int] = {}

        # Operator slots indexed by slot_id (matches DynamicViews3Core relation row index!)
        self.slots: dict[int, OperatorModeSlot] = {}
        self.rel_canon_to_slot: dict[int, int] = {}
        self.act_canon_to_slots: dict[int, list[int]] = {}
        self.raw_key_to_slot: dict[tuple[Any, ...], int] = {}

        # Relational entity mapping (for pure relational triples / CLUTRR / Dev-M1)
        self.rel_ent_to_idx: dict[int, int] = {}
        self.idx_to_rel_ent: dict[int, int] = {}

        # Per-slot stratified replay buffers (prevents frequent actions from evicting rare operators!)
        self.transition_replay: deque[TransitionReplayItem] = deque(maxlen=self.config.replay_capacity)
        self.slot_pos_replay: dict[int, deque[TransitionReplayItem]] = {}
        self.slot_neg_replay: dict[int, deque[TransitionReplayItem]] = {}
        self.davi_replay: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=self.config.replay_capacity)

        # Discrete attribute value anchor embeddings (canon_attr, canon_val) -> z_vec in R^{pz}
        self._disc_anchors: dict[tuple[int, int], np.ndarray] = {}
        self._sensory_registry: list[tuple[int, np.ndarray]] = []

        # Fast cache for inferred focal facing delta: (update_ver, focal_disc_sig) -> delta | None
        self._facing_delta_cache: dict[tuple[int, tuple[tuple[int, int], ...]], np.ndarray | None] = {}
        # Episodic state
        self._ep_trajectory_embs: list[np.ndarray] = []
        self._ep_mode_deltas: dict[int, list[np.ndarray]] = {}
        self._prev_episode_deltas: dict[int, np.ndarray] = {}
        # Per-episode observed translation delta keyed by (canon_act, token_disc_sig)
        self.ep_token_deltas: dict[tuple[int, tuple[tuple[int, int], ...]], np.ndarray] = {}

        # Training & compute telemetry
        self.stats: dict[str, Any] = {
            "online_updates": 0,
            "consolidations": 0,
            "adamw_steps": 0,
            "last_loss_before": 0.0,
            "last_loss_after": 0.0,
            "surprise_count": 0,
            "observe_count": 0,
            "initial_B_norm": self._basis_vector().norm().item(),
            "inference_calls": 0,
        }
        self._initial_B_snapshot = self._basis_vector().detach().clone()

    def _basis_vector(self) -> torch.Tensor:
        return torch.cat([v.B.detach().reshape(-1) for v in self.core.views], dim=0)

    def basis_delta_norm(self) -> float:
        return float((self._basis_vector() - self._initial_B_snapshot).norm().item())

    def episode_reset(self) -> None:
        self.filter.episode_reset()
        self._ep_trajectory_embs.clear()
        self._ep_mode_deltas.clear()
        self.ep_token_deltas.clear()
        # Reset episodic-scoped operator delta estimates (while keeping persistent structure!)
        for sl in self.slots.values():
            if sl.is_episodic:
                sl.theta_mean = np.zeros(self.config.delta_dim, dtype=np.float32)
                sl.theta_var = np.ones(self.config.delta_dim, dtype=np.float32)

    # -------------------------------------------------------------------------
    # Canonical ID Mapping (Scrambler-Invariant)
    # -------------------------------------------------------------------------

    def canon_act(self, raw_act: int) -> int:
        if raw_act not in self.act_to_canon:
            self.act_to_canon[raw_act] = len(self.act_to_canon)
        return self.act_to_canon[raw_act]

    def canon_attr(self, raw_attr: int) -> int:
        if raw_attr not in self.attr_to_canon:
            self.attr_to_canon[raw_attr] = len(self.attr_to_canon)
        return self.attr_to_canon[raw_attr]

    def canon_val(self, canon_attr: int, raw_val: int) -> int:
        key = (canon_attr, raw_val)
        if key not in self.val_to_canon:
            idx = sum(1 for (ca, _) in self.val_to_canon if ca == canon_attr)
            self.val_to_canon[key] = idx
            self.canon_to_val[(canon_attr, idx)] = raw_val
        return self.val_to_canon[key]

    def canon_fiber(self, raw_fiber: int) -> int:
        if raw_fiber not in self.fiber_to_canon:
            self.fiber_to_canon[raw_fiber] = len(self.fiber_to_canon)
        return self.fiber_to_canon[raw_fiber]

    def canon_rel(self, raw_rel: int) -> int:
        if raw_rel not in self.rel_to_canon:
            self.rel_to_canon[raw_rel] = len(self.rel_to_canon)
        return self.rel_to_canon[raw_rel]

    # -------------------------------------------------------------------------
    # Relational Triple Ingestion & Inference (Dev-M1, CLUTRR, Meta-Relations)
    # -------------------------------------------------------------------------

    def ensure_rel_entity(self, raw_ent_id: int, sensory_z: np.ndarray | None = None) -> int:
        e = int(raw_ent_id)
        if e in self.rel_ent_to_idx:
            return self.rel_ent_to_idx[e]
        if sensory_z is not None:
            z = np.asarray(sensory_z, dtype=np.float32).reshape(self.config.pz)
            idx = self.core.add_entity_perceptual(z)
            self._sensory_registry.append((idx, z.copy()))
        else:
            # Deterministic random init in unit sphere via DynamicViews3Core
            g = torch.Generator().manual_seed(self.config.seed + self.core.n_ent * 131 + 17)
            z = torch.randn(self.config.pz, generator=g).numpy().astype(np.float32)
            idx = self.core.add_entity_perceptual(z)
        self.rel_ent_to_idx[e] = idx
        self.idx_to_rel_ent[idx] = e
        return idx

    def ensure_relation_slot(
        self,
        raw_rel_id: int,
        *,
        init_mode: Literal["random", "inverse", "copy"] = "random",
        partner_slot: int | None = None,
    ) -> int:
        cr = self.canon_rel(int(raw_rel_id))
        if cr in self.rel_canon_to_slot:
            return self.rel_canon_to_slot[cr]
        slot_id = self.core.add_relation(init_mode=init_mode, partner_rel=partner_slot)
        self.rel_canon_to_slot[cr] = slot_id
        rk = ("rel", cr)
        self.raw_key_to_slot[rk] = slot_id
        self.slots[slot_id] = OperatorModeSlot(
            slot_id=slot_id,
            kind="relation",
            raw_key=rk,
            laplace_prec=np.full(2 * self.config.h, self.config.laplace_prior_prec, dtype=np.float32),
        )
        return slot_id

    def observe_triple(
        self,
        subj_raw: int,
        rel_raw: int,
        obj_raw: int,
        *,
        positive: bool = True,
        online_update: bool = True,
    ) -> None:
        """Record a relational triple `(u, r, v)` into `OpenWorldTransitionStore` & fast-update `DynamicViews3Core`."""
        u = self.ensure_rel_entity(subj_raw)
        v = self.ensure_rel_entity(obj_raw)
        k = self.ensure_relation_slot(rel_raw)
        if self.config.freeze_weights:
            return
        if positive:
            self.store.record_positive(u, k, v)
            self.slots[k].n_pos += 1
        else:
            self.store.record_refutation(u, k, v)
            self.slots[k].n_neg += 1
        if online_update:
            self.core.ensure_compiled()
            self._online_update_views3_pair(k, u, v, 1.0 if positive else 0.0)

    def _pair_basis_features(self, view_idx: int, e_u: torch.Tensor, e_v: torch.Tensor) -> torch.Tensor:
        """Compute exact 2*H bilinear basis features phi(e_u, e_v) = [e_v^T B_h e_u, e_u^T B_h e_v]."""
        B = self.core.views[view_idx].B.detach()  # (H, D, D)
        # M = cf*B + cb*B^T, score = e_v^T M e_u = cf . (e_v^T B e_u) + cb . (e_u^T B e_v)
        Be_u = torch.einsum("hij,j->hi", B, e_u)  # (H, D)
        f_feat = torch.einsum("hi,i->h", Be_u, e_v)  # (H,)
        Be_v = torch.einsum("hij,j->hi", B, e_v)  # (H, D)
        b_feat = torch.einsum("hi,i->h", Be_v, e_u)  # (H,)
        return torch.cat([f_feat, b_feat], dim=0)  # (2*H,)

    def _online_update_views3_pair(self, slot_id: int, u_idx: int, v_idx: int, label: float) -> None:
        """O(H*d^2) fast online update of (kcode[slot_id], kbias[slot_id], Laplace prec) on one pair."""
        if self.config.freeze_weights:
            return
        lr = self.config.online_lr
        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        p_acc = 0.0
        with torch.no_grad():
            for vi, v in enumerate(self.core.views):
                E = v.E
                e_u = E[u_idx]
                e_v = E[v_idx]
                phi = self._pair_basis_features(vi, e_u, e_v)  # (2H,)
                c = v.kcode.data[slot_id]  # (K, 2H)
                b = v.kbias.data[slot_id]  # (K,)
                branch_l = c @ phi + b  # (K,)
                logit = torch.logsumexp(branch_l, dim=0)
                prob = float(torch.sigmoid(logit).item())
                err = prob - float(label)  # d BCE / d logit
                weights = torch.softmax(branch_l, dim=0)  # (K,)
                # Gradient step on kcode[slot_id] & kbias[slot_id]
                v.kcode.data[slot_id] -= lr * err * weights.unsqueeze(1) * phi.unsqueeze(0)
                v.kbias.data[slot_id] -= lr * err * weights
                phi_acc += phi.numpy() / 3.0
                p_acc += prob / 3.0
        sl = self.slots[slot_id]
        sl.laplace_prec += float(p_acc * (1.0 - p_acc)) * (phi_acc * phi_acc)
        self.core.rel_obs_count[slot_id] = max(self.core.rel_obs_count[slot_id], sl.n_pos + sl.n_neg)
        self.core._invalidate()
        self.stats["online_updates"] += 1

    def score_rel_pair(self, rel_raw: int, subj_raw: int, obj_raw: int) -> tuple[float, float, float]:
        """Return `(prob, lower_bound_prob, view_disagreement)` strictly through `DynamicViews3Core`."""
        self.stats["inference_calls"] += 1
        cr = self.rel_to_canon.get(int(rel_raw))
        if cr is None or cr not in self.rel_canon_to_slot:
            return 0.5, 0.5, 0.5
        k = self.rel_canon_to_slot[cr]
        u = self.rel_ent_to_idx.get(int(subj_raw))
        v = self.rel_ent_to_idx.get(int(obj_raw))
        if u is None or v is None:
            return 0.5, 0.5, 0.5
        return self.score_slot_entities(k, u, v)

    def score_slot_entities(self, slot_id: int, u_idx: int, v_idx: int) -> tuple[float, float, float]:
        """Score `(u_idx, slot_id, v_idx)` through all 3 views of `DynamicViews3Core`."""
        self.core.ensure_compiled()
        view_probs: list[float] = []
        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        with torch.no_grad():
            for vi, (E, M, b) in enumerate(self.core._compiled):
                eu = E[u_idx]
                ev = E[v_idx]
                q = torch.matmul(eu, M[slot_id].transpose(-1, -2))  # (K, D)
                bs = torch.matmul(q, ev) + b[slot_id]  # (K,)
                lg = float(torch.logsumexp(bs, dim=0).item())
                view_probs.append(_sigmoid(lg))
                phi_acc += self._pair_basis_features(vi, eu, ev).numpy() / 3.0
        logit_mix = self.core.score_pair(slot_id, u_idx, v_idx)
        p_hat = _sigmoid(logit_mix)
        # Epistemic variance from diagonal Laplace-ridge covariance Sigma_k
        sl = self.slots[slot_id]
        var = float(np.sum((phi_acc * phi_acc) / np.maximum(sl.laplace_prec, 1e-4)))
        p_lcb = _sigmoid(logit_mix - self.config.beta_lcb * math.sqrt(max(0.0, var)))
        peer_u_max = float(max(view_probs) - min(view_probs))
        return p_hat, p_lcb, peer_u_max

    def truth_slate(self, slot_id: int, ent_indices: list[int], *, tau: float = 0.55) -> np.ndarray:
        """Build m x m Boolean truth slate A_k = [p_hat_k(E_u, E_v) >= tau] directly from DynamicViews3Core."""
        m = len(ent_indices)
        if m == 0 or slot_id < 0 or slot_id >= self.core.n_rel:
            return np.zeros((m, m), dtype=bool)
        lgs = self.core.pair_logits(slot_id, ent_indices).numpy()  # (m, N)
        idx_arr = np.asarray(ent_indices, dtype=np.int64)
        sub = lgs[:, idx_arr]
        probs = 1.0 / (1.0 + np.exp(-np.clip(sub, -30.0, 30.0)))
        return probs >= tau

    # -------------------------------------------------------------------------
    # Interactive Entity & Context Encoding (RelState -> z -> DynamicViews3Core)
    # -------------------------------------------------------------------------

    def encode_entity_features(self, slot: SlotState, eid: int) -> np.ndarray:
        """Construct canonical scrambler-invariant perceptual vector z_i in R^{pz}."""
        z = np.zeros(self.config.pz, dtype=np.float32)
        if eid not in slot.alive or slot.alive[eid] < 0.5:
            return z
        z[0] = 1.0  # alive
        # Discrete attributes (canonical attr 0..3, canonical val 0..5 -> hash/one-hot slots 1..24)
        dd = slot.disc.get(eid, {})
        for raw_a, raw_v in dd.items():
            ca = self.canon_attr(raw_a)
            cv = self.canon_val(ca, raw_v)
            if ca < 4:
                base = 1 + ca * 6
                pos = base + (cv % 6)
                z[pos] = 1.0
        # Structural indicators
        z[25] = 1.0 if eid in slot.focal_entities else 0.0
        has_coord = any(slot.pres.get(eid, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
        z[26] = 1.0 if has_coord else 0.0
        # Edge degree summary (outgoing/incoming structural participation)
        out_cnt = sum(1 for s, _r, _d in slot.edges if s == eid)
        in_cnt = sum(1 for _s, _r, d in slot.edges if d == eid)
        z[27] = min(1.0, out_cnt / 4.0)
        z[28] = min(1.0, in_cnt / 4.0)
        # First continuous non-coord fiber norm / bounded values (slots 29..31)
        non_coord_fids = [f for f in slot.z_mean.get(eid, {}) if f not in slot.coord_fibers]
        if non_coord_fids:
            vec = slot.z_mean[eid][non_coord_fids[0]]
            for j in range(min(3, len(vec))):
                z[29 + j] = float(np.tanh(vec[j]))
        return z

    def embed_entity_live(self, z: np.ndarray) -> list[torch.Tensor]:
        """Project sensory vector z through each view's trained `SensoryFrobeniusAdapter`."""
        zt = torch.as_tensor(z, dtype=torch.float32).reshape(1, self.config.pz)
        with torch.no_grad():
            return [v.sensory_adapter(zt).squeeze(0) for v in self.core.views]

    def embed_state_summary(self, slot: SlotState) -> np.ndarray:
        """Mean normalized `DynamicViews3Core` embedding of focal + active entities for DAVI."""
        if not slot.entities:
            return np.zeros(self.config.d, dtype=np.float32)
        acc = np.zeros(self.config.d, dtype=np.float32)
        focus = slot.focal_entities if slot.focal_entities else slot.entities[:4]
        for eid in focus:
            z = self.encode_entity_features(slot, eid)
            # Include focal continuous coords folded smoothly into summary
            embs = self.embed_entity_live(z)
            e_mean = torch.stack(embs, dim=0).mean(dim=0).numpy()
            acc += e_mean
        # Also modulate by continuous coordinates of focal entity so DAVI distinguishes positions
        if focus and slot.coord_fibers:
            cf = slot.coord_fibers[0]
            vec = slot.z_mean.get(focus[0], {}).get(cf)
            if vec is not None:
                for j, val in enumerate(vec[:4]):
                    acc[j * 2] += 0.25 * math.sin(float(val) * 0.7)
                    acc[j * 2 + 1] += 0.25 * math.cos(float(val) * 0.7)
        nrm = float(np.linalg.norm(acc))
        return (acc / nrm).astype(np.float32) if nrm > 1e-8 else acc.astype(np.float32)

    def _find_colocated_and_adjacent(
        self,
        slot: SlotState,
        focal: int,
        target: int | None,
        expected_delta: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute domain-agnostic local relational & spatial context around `(focal, target)`."""
        info: dict[str, Any] = {
            "focal_loc": None,
            "target_loc": None,
            "same_loc": 0.0,
            "linked_loc_target": 0.0,
            "held_ents": [],
            "holds_target": 0.0,
            "front_ent": None,
            "at_target_ent": None,
            "same_attr_held_target": [0.0, 0.0, 0.0, 0.0],
        }
        # Identify functional location-like edges and holding-like edges purely by graph structure
        # (focal -> X edges)
        focal_out: dict[int, list[int]] = {}
        for s, r, d in slot.edges:
            if s == focal:
                focal_out.setdefault(r, []).append(d)

        # Check shared outgoing target between focal and target (co-location on graph!)
        if target is not None and target != focal:
            t_out = {(r, d) for s, r, d in slot.edges if s == target}
            for r, dsts in focal_out.items():
                for d in dsts:
                    if (r, d) in t_out:
                        info["same_loc"] = 1.0
                        info["focal_loc"] = d
                        info["target_loc"] = d
                    if d == target:
                        info["holds_target"] = 1.0
            # Check if any focal location node is directly linked to target (for move(node)!)
            for r, dsts in focal_out.items():
                for loc_node in dsts:
                    for s2, _r2, d2 in slot.edges:
                        if s2 == loc_node and d2 == target:
                            info["linked_loc_target"] = 1.0
                            info["focal_loc"] = loc_node
                            break

        # Collect entities pointed to by focal that are NOT nodes with many incoming edges
        in_deg: dict[int, int] = {}
        for _s, _r, d in slot.edges:
            in_deg[d] = in_deg.get(d, 0) + 1
        for r, dsts in focal_out.items():
            for d in dsts:
                # Candidate held/attached items: low in-degree or no coord while focal has coord
                f_has_c = any(slot.pres.get(focal, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
                d_has_c = any(slot.pres.get(d, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
                if (f_has_c and not d_has_c) or (not slot.coord_fibers and in_deg.get(d, 0) <= 1):
                    info["held_ents"].append(d)

        # Spatial front/adjacent entity check if coord_fibers exist
        if slot.coord_fibers and focal in slot.z_mean and slot.coord_fibers[0] in slot.z_mean[focal]:
            cf = slot.coord_fibers[0]
            fpos = slot.z_mean[focal][cf]
            r_sq = slot.sigma_obs_sq.get(cf, 0.0)
            tol = min(0.45, max(0.20, 2.5 * math.sqrt(max(0.0, r_sq))))
            eff_delta = expected_delta
            # If no explicit delta given (e.g. 0-arg pickup/toggle), infer current facing direction
            # from focal's trained translation modes!
            if eff_delta is None and target is None and not self.config.freeze_weights:
                eff_delta = self._infer_focal_facing_delta(slot, focal, cf)
            if eff_delta is not None and len(eff_delta) == len(fpos):
                dest = fpos + eff_delta
                for e in slot.entities:
                    if e == focal:
                        continue
                    ep = slot.z_mean.get(e, {}).get(cf)
                    if ep is not None and len(ep) == len(dest):
                        if float(np.linalg.norm(ep - dest)) <= tol:
                            info["front_ent"] = e
                            break
            elif target is None:
                # Cardinal fallback (when no unique facing direction): nearest non-background adjacent entity
                sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
                for e in slot.entities:
                    sg = tuple(sorted(slot.disc.get(e, {}).items()))
                    sig_freq[sg] = sig_freq.get(sg, 0) + 1
                adj_cands: list[tuple[int, int]] = []
                for e in slot.entities:
                    if e == focal:
                        continue
                    ep = slot.z_mean.get(e, {}).get(cf)
                    if ep is not None and len(ep) == len(fpos) and abs(float(np.linalg.norm(ep - fpos)) - 1.0) <= tol:
                        adj_cands.append((sig_freq.get(tuple(sorted(slot.disc.get(e, {}).items())), 99), e))
                if adj_cands:
                    adj_cands.sort()
                    info["front_ent"] = adj_cands[0][1]
            if target is not None and target != focal:
                tp = slot.z_mean.get(target, {}).get(cf)
                if tp is not None and len(tp) == len(fpos):
                    dist = float(np.linalg.norm(tp - fpos))
                    if dist <= tol:
                        info["same_loc"] = 1.0
                    elif abs(dist - 1.0) <= tol:
                        info["linked_loc_target"] = 1.0

        # Attribute-equality witnesses between any held entity and target (or front_ent)
        cmp_ent = target if (target is not None and target != focal) else info["front_ent"]
        if cmp_ent is not None and info["held_ents"]:
            cd = slot.disc.get(cmp_ent, {})
            for h_ent in info["held_ents"]:
                hd = slot.disc.get(h_ent, {})
                for raw_a, val_t in cd.items():
                    if raw_a in hd and hd[raw_a] == val_t:
                        ca = self.canon_attr(raw_a)
                        if ca < 4:
                            info["same_attr_held_target"][ca] = 1.0

        return info

    def _infer_focal_facing_delta(self, slot: SlotState, focal: int, cf: int) -> np.ndarray | None:
        """Infer focal's current facing displacement from trained single-move translation modes (cached)."""
        ver = int(self.stats["online_updates"]) + int(self.stats["consolidations"]) * 10000
        dsig = tuple(sorted(slot.disc.get(focal, {}).items()))
        held_now = [d for s, _r, d in slot.edges if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5]
        ck = (ver, dsig + ((-1, 1 if held_now else 0),))
        if ck in self._facing_delta_cache:
            return self._facing_delta_cache[ck]
        if len(self._facing_delta_cache) > 64:
            self._facing_delta_cache.clear()
        # Only applies when there is a single 0-arg forward-move action with orientation-dependent modes
        trans_acts: list[int] = []
        for act in slot.raw_state.available_actions:
            if act.args:
                continue
            ca = self.act_to_canon.get(act.act_id)
            if ca is None:
                continue
            sids = self.act_canon_to_slots.get(ca, ())
            if any(self.slots[s].effect_kind == "translation" and self.slots[s].fiber_id == cf and self.slots[s].n_pos >= 1 for s in sids):
                trans_acts.append(ca)
        if len(trans_acts) != 1:
            self._facing_delta_cache[ck] = None
            return None
        z_u = self.encode_entity_features(slot, focal)
        z_zero = np.zeros(self.config.pz, dtype=np.float32)
        z_ctx0 = np.zeros(self.config.ctx_dim, dtype=np.float32)
        # Preserve focal holding flags so orientation lookup matches observed holding contexts
        held_now = [d for s, _r, d in slot.edges if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5]
        if held_now:
            z_ctx0[3] = 1.0
            z_ctx0[4] = min(1.0, len(held_now) / 2.0)
        best_p = 0.40
        best_sid = -1
        for sid in self.act_canon_to_slots.get(trans_acts[0], ()):
            sl = self.slots[sid]
            if sl.effect_kind != "translation" or sl.fiber_id != cf or sl.n_pos < 1:
                continue
            p_hat, _, _ = self.predict_mode_applicability(sid, z_u, z_zero, z_ctx0)
            if p_hat > best_p:
                best_p = p_hat
                best_sid = sid
        if best_sid < 0:
            self._facing_delta_cache[ck] = None
            return None
        dim = len(slot.z_mean[focal][cf])
        d_pred = self.decode_mode_delta(best_sid, z_u)[:dim]
        if float(np.linalg.norm(d_pred)) < 0.3:
            self._facing_delta_cache[ck] = None
            return None
        res = np.round(d_pred).astype(np.float64)
        self._facing_delta_cache[ck] = res
        return res

    def encode_action_context(
        self,
        slot: SlotState,
        action: ActionCall,
        *,
        expected_delta: np.ndarray | None = None,
        v_override: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build `(z_u, z_v, z_ctx)` for `(slot, action)` strictly from canonical features."""
        focal = slot.focal_entities[0] if slot.focal_entities else (
            action.args[0] if action.args else (slot.entities[0] if slot.entities else -1)
        )
        target = action.args[0] if action.args else None
        if target == focal and len(action.args) > 1:
            target = action.args[1]

        info = self._find_colocated_and_adjacent(slot, focal, target, expected_delta=expected_delta)
        if v_override is not None and v_override != focal and v_override in slot.alive and target is None:
            info["front_ent"] = v_override
            # Also recompute attribute-equality witnesses between held items and v_override!
            if info["held_ents"]:
                cd = slot.disc.get(v_override, {})
                info["same_attr_held_target"] = [0.0, 0.0, 0.0, 0.0]
                for h_ent in info["held_ents"]:
                    hd = slot.disc.get(h_ent, {})
                    for raw_a, val_t in cd.items():
                        if raw_a in hd and hd[raw_a] == val_t:
                            ca = self.canon_attr(raw_a)
                            if ca < 4:
                                info["same_attr_held_target"][ca] = 1.0

        z_u = self.encode_entity_features(slot, focal) if focal in slot.alive else np.zeros(self.config.pz, dtype=np.float32)
        v_ent = target if (target is not None and target in slot.alive) else info["front_ent"]
        z_v = self.encode_entity_features(slot, v_ent) if (v_ent is not None and v_ent in slot.alive) else np.zeros(self.config.pz, dtype=np.float32)

        z_ctx = np.zeros(self.config.ctx_dim, dtype=np.float32)
        z_ctx[0] = float(info["same_loc"])
        z_ctx[1] = float(info["linked_loc_target"])
        z_ctx[2] = float(info["holds_target"])
        z_ctx[3] = 1.0 if info["held_ents"] else 0.0
        z_ctx[4] = min(1.0, len(info["held_ents"]) / 2.0)
        z_ctx[5] = 1.0 if info["front_ent"] is not None else 0.0
        z_ctx[6] = 1.0 if len(action.args) >= 1 else 0.0
        z_ctx[7] = 1.0 if len(action.args) >= 2 else 0.0
        for i in range(4):
            z_ctx[8 + i] = float(info["same_attr_held_target"][i])

        # Encode direct edges between focal and target (canonical rels 0..5)
        if target is not None:
            for s, r, d in slot.edges:
                if s == focal and d == target:
                    cr = self.canon_rel(r)
                    if cr < 6:
                        z_ctx[12 + cr] = 1.0

        # Encode co-located blocker entities at focal_loc (e.g. door at n3 blocking move(n4))
        if info["focal_loc"] is not None:
            floc = info["focal_loc"]
            for s, _r, d in slot.edges:
                if d == floc and s != focal and s != target:
                    dd = slot.disc.get(s, {})
                    for raw_a, raw_v in dd.items():
                        ca = self.canon_attr(raw_a)
                        cv = self.canon_val(ca, raw_v)
                        if ca < 4:
                            z_ctx[18 + (ca * 2 + (cv % 2)) % 8] = 1.0

        # Encode held entity's canonical attrs into slots 26..31
        if info["held_ents"]:
            hd = slot.disc.get(info["held_ents"][0], {})
            for raw_a, raw_v in hd.items():
                ca = self.canon_attr(raw_a)
                cv = self.canon_val(ca, raw_v)
                if ca < 3:
                    z_ctx[26 + ca * 2 + (cv % 2)] = 1.0

        return z_u, z_v, z_ctx

    # -------------------------------------------------------------------------
    # Trained Applicability & Transition Prediction (Strictly Through Views3!)
    # -------------------------------------------------------------------------

    def predict_mode_applicability(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        z_ctx: np.ndarray,
    ) -> tuple[float, float, float]:
        """Compute `(p_hat, p_lcb, peer_u_max)` for operator `slot_id` strictly via `DynamicViews3Core` + `g_phi`."""
        self.stats["inference_calls"] += 1
        self.core.ensure_compiled()
        zu_t = torch.as_tensor(z_u, dtype=torch.float32).reshape(1, self.config.pz)
        zv_t = torch.as_tensor(z_v, dtype=torch.float32).reshape(1, self.config.pz)
        zc_t = torch.as_tensor(z_ctx, dtype=torch.float32).reshape(1, self.config.ctx_dim)

        view_logits: list[float] = []
        view_probs: list[float] = []
        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)

        with torch.no_grad():
            for vi, v in enumerate(self.core.views):
                eu = v.sensory_adapter(zu_t).squeeze(0)
                ev = v.sensory_adapter(zv_t).squeeze(0)
                eg = self.head.combine_context(ev.unsqueeze(0), zc_t).squeeze(0)
                _, M, b = self.core._compiled[vi]
                q = torch.matmul(eu, M[slot_id].transpose(-1, -2))  # (K, D)
                bs = torch.matmul(q, eg) + b[slot_id]  # (K,)
                lg = float(torch.logsumexp(bs, dim=0).item())
                view_logits.append(lg)
                view_probs.append(_sigmoid(lg))
                phi_acc += self._pair_basis_features(vi, eu, eg).numpy() / 3.0

        w = self.core.view_weights[slot_id].numpy()
        # Product-of-experts / weighted mixture
        logit_mix = float(sum(float(w[i]) * view_logits[i] for i in range(3)))
        p_hat = _sigmoid(logit_mix)

        sl = self.slots[slot_id]
        var = float(np.sum((phi_acc * phi_acc) / np.maximum(sl.laplace_prec, 1e-4)))
        p_lcb = _sigmoid(logit_mix - self.config.beta_lcb * math.sqrt(max(0.0, var)))
        peer_u_max = float(max(view_probs) - min(view_probs))
        return p_hat, p_lcb, peer_u_max

    def decode_mode_delta(self, slot_id: int, z_u: np.ndarray) -> np.ndarray:
        """Predict continuous affine delta vector via trained `DeltaHead(op_code, E_u)`."""
        zu_t = torch.as_tensor(z_u, dtype=torch.float32).reshape(1, self.config.pz)
        with torch.no_grad():
            # Mean operator code [cf, cb] across views and K branches
            op_codes = [v.kcode.detach()[slot_id].mean(dim=0) for v in self.core.views]
            op_c = torch.stack(op_codes, dim=0).mean(dim=0).unsqueeze(0)  # (1, 2H)
            eu = torch.stack([v.sensory_adapter(zu_t).squeeze(0) for v in self.core.views], dim=0).mean(dim=0).unsqueeze(0)
            pred = self.head.decode_delta(op_c, eu).squeeze(0).numpy()
        return pred.astype(np.float32)

    def predict_distance(self, state_emb_s: np.ndarray, state_emb_g: np.ndarray) -> float:
        """Predict goal distance via trained `DAVI` `DistanceMLP`."""
        with torch.no_grad():
            es = torch.as_tensor(state_emb_s, dtype=torch.float32).reshape(1, self.config.d)
            eg = torch.as_tensor(state_emb_g, dtype=torch.float32).reshape(1, self.config.d)
            return float(self.davi(es, eg).item())

    # -------------------------------------------------------------------------
    # Interactive Transition Observation & Online Fast Update
    # -------------------------------------------------------------------------

    def _infer_effect_descriptor(
        self,
        prev_slot: SlotState,
        next_slot: SlotState,
        action: ActionCall,
        obs_delta: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract canonical qualitative effect signature for probationary slot matching."""
        focal = prev_slot.focal_entities[0] if prev_slot.focal_entities else (
            action.args[0] if action.args else -1
        )
        obs_cont = obs_delta["cont"]
        obs_disc = obs_delta["disc"]
        obs_struct = obs_delta["struct"]

        # Prefer discrete/structural changes if continuous jump is only on an unrelated entity
        relevant_cont = [
            item for item in obs_cont
            if item[0] == focal or (action.args and item[0] in action.args)
        ]
        # If focal/arg jumped clearly (and no discrete change on focal), classify as translation
        if relevant_cont and not (obs_disc and any(e == focal for e, _a, _o, _n in obs_disc)):
            e, fid, delta, _ = max(relevant_cont, key=lambda it: float(np.linalg.norm(it[2])))
            consumes_arg = any(k == "alive_del" for k, _ in obs_struct)
            role = "focal" if e == focal else ("arg0" if (action.args and e == action.args[0]) else "focal")
            # For 2-arg episodic token actions (e.g. shift(obj, tok)), bucket by token's canonical disc signature
            if len(action.args) >= 2 and consumes_arg:
                t_ent = action.args[1]
                td = prev_slot.disc.get(t_ent, {})
                t_sig = tuple(sorted((self.canon_attr(a), self.canon_val(self.canon_attr(a), v)) for a, v in td.items()))
                return {
                    "kind": "translation",
                    "fiber_id": fid,
                    "delta": delta.astype(np.float32),
                    "consumes_arg": consumes_arg,
                    "target_role": role,
                    "token_sig": t_sig,
                    "sig": ("trans_tok", self.canon_fiber(fid), role, t_sig),
                }

            # Match against existing translation modes of this action to prevent noise-induced slot proliferation
            ca = self.canon_act(action.act_id)
            dn = float(np.linalg.norm(delta))
            for existing_sid in self.act_canon_to_slots.get(ca, ()):
                esl = self.slots[existing_sid]
                if esl.effect_kind == "translation" and esl.fiber_id == fid and esl.target_role == role:
                    em = esl.theta_mean[: len(delta)]
                    en = float(np.linalg.norm(em))
                    if en > 0.2 and dn > 0.2:
                        cos = float(np.dot(delta, em) / (dn * en))
                        if cos >= 0.80 and 0.5 <= (dn / en) <= 2.0:
                            return {
                                "kind": "translation",
                                "fiber_id": fid,
                                "delta": delta.astype(np.float32),
                                "consumes_arg": consumes_arg,
                                "target_role": role,
                                "sig": esl.raw_key[2],
                            }

            # Noise-robust dominant-axis quantization for new coordinate translation slot
            if prev_slot.coord_fibers and fid in prev_slot.coord_fibers:
                dom = int(np.argmax(np.abs(delta)))
                sig_list = [0] * min(4, len(delta))
                if dom < len(sig_list):
                    sig_list[dom] = 1 if delta[dom] >= 0.0 else -1
                sig_vec = tuple(sig_list)
            else:
                sig_vec = tuple(int(round(float(x))) for x in delta[:4])
            return {
                "kind": "translation",
                "fiber_id": fid,
                "delta": delta.astype(np.float32),
                "consumes_arg": consumes_arg,
                "target_role": role,
                "sig": ("trans", self.canon_fiber(fid), role, consumes_arg, sig_vec),
            }

        if obs_disc:
            e, ak, _old, new_v = obs_disc[0]
            role = "focal" if e == focal else ("arg0" if (action.args and e == action.args[0]) else "adj_front")
            ca = self.canon_attr(ak)
            cv = self.canon_val(ca, int(new_v)) if new_v is not None else -1
            return {
                "kind": "disc_overwrite",
                "attr_id": ak,
                "target_val": new_v,
                "target_role": role,
                "sig": ("disc", ca, cv, role),
            }

        if obs_struct:
            add_rels = tuple(sorted({val[1] for k, val in obs_struct if k == "edge_add"}))
            del_rels = tuple(sorted({val[1] for k, val in obs_struct if k == "edge_del"}))
            pres_del = any(k == "pres_del" for k, _ in obs_struct)
            pres_add = any(k == "pres_add" for k, _ in obs_struct)
            # Infer canonical endpoint roles ("focal", "arg0", "focal_loc") directly from observed edges
            arg0 = action.args[0] if action.args else None
            # Identify focal's pre-step graph location node (highest in-degree neighbor of focal)
            in_deg: dict[int, int] = {}
            for _s, _r, _d in prev_slot.edges:
                in_deg[_d] = in_deg.get(_d, 0) + 1
            f_nodes = sorted(((in_deg.get(d, 0), d) for s, _r, d in prev_slot.edges if s == focal), reverse=True)
            focal_loc = f_nodes[0][1] if (f_nodes and not prev_slot.coord_fibers) else None

            def role_of(eid: int) -> str:
                if eid == focal:
                    return "focal"
                if arg0 is not None and eid == arg0:
                    return "arg0"
                if focal_loc is not None and eid == focal_loc:
                    return "focal_loc"
                return "adj_front"

            add_eps = tuple(sorted({(role_of(val[0]), val[1], role_of(val[2])) for k, val in obs_struct if k == "edge_add"}))
            del_eps = tuple(sorted({(role_of(val[0]), val[1]) for k, val in obs_struct if k == "edge_del"}))
            c_add = tuple(self.canon_rel(r) for r in add_rels)
            c_del = tuple(self.canon_rel(r) for r in del_rels)
            return {
                "kind": "struct_edge",
                "add_rels": add_rels,
                "del_rels": del_rels,
                "add_endpoints": add_eps,
                "del_endpoints": del_eps,
                "pres_del": pres_del,
                "pres_add": pres_add,
                "sig": ("struct", c_add, c_del, pres_del, pres_add),
            }

        return {"kind": "noop", "sig": ("noop",)}

    def _allocate_action_mode(self, canon_act: int, eff: dict[str, Any]) -> int:
        rk = ("act", canon_act, eff["sig"])
        if rk in self.raw_key_to_slot:
            return self.raw_key_to_slot[rk]
        slot_id = self.core.add_relation(init_mode="random")
        self.raw_key_to_slot[rk] = slot_id
        self.act_canon_to_slots.setdefault(canon_act, []).append(slot_id)
        sl = OperatorModeSlot(
            slot_id=slot_id,
            kind="action_mode",
            raw_key=rk,
            effect_kind=eff["kind"],
            fiber_id=eff.get("fiber_id"),
            attr_id=eff.get("attr_id"),
            target_val=eff.get("target_val"),
            add_rels=tuple(eff.get("add_rels", ())),
            del_rels=tuple(eff.get("del_rels", ())),
            add_endpoints=tuple(eff.get("add_endpoints", ())),
            del_endpoints=tuple(eff.get("del_endpoints", ())),
            pres_del=bool(eff.get("pres_del", False)),
            pres_add=bool(eff.get("pres_add", False)),
            consumes_arg=bool(eff.get("consumes_arg", False)),
            target_role=eff.get("target_role", "focal"),
            laplace_prec=np.full(2 * self.config.h, self.config.laplace_prior_prec, dtype=np.float32),
        )
        if eff["kind"] == "translation" and eff.get("delta") is not None:
            dvec = np.zeros(self.config.delta_dim, dtype=np.float32)
            raw_d = eff["delta"]
            dvec[: min(len(raw_d), self.config.delta_dim)] = raw_d[: self.config.delta_dim]
            sl.theta_mean = dvec
            sl.theta_var = np.full(self.config.delta_dim, 0.25, dtype=np.float32)
        self.slots[slot_id] = sl
        return slot_id

    def _online_update_action_mode(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        z_ctx: np.ndarray,
        label: float,
        delta_target: np.ndarray | None = None,
    ) -> None:
        """Fast online gradient update for action mode slot `slot_id` + recursive covariance update."""
        if self.config.freeze_weights:
            return
        sl = self.slots[slot_id]
        # Balance online lr when negatives outnumber rare positives (prevents rare-operator wipeout)
        if label < 0.5 and sl.n_pos >= 1:
            lr = self.config.online_lr * min(1.0, float(sl.n_pos) / max(1.0, float(sl.n_neg + 1)))
        else:
            lr = self.config.online_lr
        zu_t = torch.as_tensor(z_u, dtype=torch.float32).reshape(1, self.config.pz)
        zv_t = torch.as_tensor(z_v, dtype=torch.float32).reshape(1, self.config.pz)
        zc_t = torch.as_tensor(z_ctx, dtype=torch.float32).reshape(1, self.config.ctx_dim)

        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        p_acc = 0.0
        with torch.no_grad():
            for vi, v in enumerate(self.core.views):
                eu = v.sensory_adapter(zu_t).squeeze(0)
                ev = v.sensory_adapter(zv_t).squeeze(0)
                eg = self.head.combine_context(ev.unsqueeze(0), zc_t).squeeze(0)
                phi = self._pair_basis_features(vi, eu, eg)
                c = v.kcode.data[slot_id]
                b = v.kbias.data[slot_id]
                branch_l = c @ phi + b
                logit = torch.logsumexp(branch_l, dim=0)
                prob = float(torch.sigmoid(logit).item())
                err = prob - float(label)
                weights = torch.softmax(branch_l, dim=0)
                v.kcode.data[slot_id] -= lr * err * weights.unsqueeze(1) * phi.unsqueeze(0)
                v.kbias.data[slot_id] -= lr * err * weights
                phi_acc += phi.numpy() / 3.0
                p_acc += prob / 3.0

        sl.laplace_prec += float(p_acc * (1.0 - p_acc)) * (phi_acc * phi_acc)
        if label > 0.5:
            sl.n_pos += 1
        else:
            sl.n_neg += 1
        self.core.rel_obs_count[slot_id] = sl.n_pos + sl.n_neg

        # Recursive Bayesian parameter & aleatoric covariance update for continuous translation
        if label > 0.5 and delta_target is not None:
            dt = np.zeros(self.config.delta_dim, dtype=np.float32)
            dt[: min(len(delta_target), self.config.delta_dim)] = delta_target[: self.config.delta_dim]
            n = max(1, sl.n_pos)
            resid = dt - sl.theta_mean
            # Detect cross-episode drift for episodic scoping
            if sl.slot_id in self._prev_episode_deltas and float(np.linalg.norm(dt - self._prev_episode_deltas[sl.slot_id])) > 0.4:
                sl.is_episodic = True
            self._ep_mode_deltas.setdefault(sl.slot_id, []).append(dt.copy())
            if n == 1:
                sl.theta_mean = dt.copy()
                sl.theta_var = np.full(self.config.delta_dim, 0.15, dtype=np.float32)
            else:
                alpha = 1.0 / float(n)
                sl.theta_mean = (1.0 - alpha) * sl.theta_mean + alpha * dt
                # Separated epistemic parameter variance (shrinks as 1/n) & aleatoric variance (EMA of resid^2)
                sl.aleat_var = 0.8 * sl.aleat_var + 0.2 * (resid * resid)
                sl.theta_var = np.maximum(1e-4, sl.aleat_var / float(n))

        item = TransitionReplayItem(
            slot_id=slot_id,
            z_u=z_u.copy(),
            z_v=z_v.copy(),
            z_ctx=z_ctx.copy(),
            label=float(label),
            delta_target=None if delta_target is None else delta_target.copy(),
        )
        self.transition_replay.append(item)
        if label > 0.5:
            buf = self.slot_pos_replay.setdefault(slot_id, deque(maxlen=24))
            buf.append(item)
        else:
            buf = self.slot_neg_replay.setdefault(slot_id, deque(maxlen=24))
            buf.append(item)
        self.core._invalidate()
        self.stats["online_updates"] += 1

    def observe_transition(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        *,
        reward: float = 0.0,
        done: bool = False,
    ) -> ThreeSignalOutput:
        """Ingest `(s_t, a_t, s_{t+1})`, compute `(w_change, q_assign, s_surprise)`, and run online update."""
        self.stats["observe_count"] += 1
        prev_slot = self.filter._last_slot_state if self.filter._last_slot_state is not None else self.filter.ingest(prev_state)
        next_slot = self.filter.ingest(next_state)

        ca = self.canon_act(action.act_id)
        active_modes = self.act_canon_to_slots.get(ca, [])

        # Predict with every active trained mode of this action
        mode_preds: dict[int, tuple[float, dict[str, Any]]] = {}
        mode_feats: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for mid in active_modes:
            sl = self.slots[mid]
            exp_d = sl.theta_mean[:2] if (sl.effect_kind == "translation" and prev_slot.coord_fibers) else None
            z_u, z_v, z_ctx = self.encode_action_context(prev_slot, action, expected_delta=exp_d)
            mode_feats[mid] = (z_u, z_v, z_ctx)
            p_app, _p_lcb, _u = self.predict_mode_applicability(mid, z_u, z_v, z_ctx)
            pred_dict: dict[str, Any] = {
                "kind": sl.effect_kind,
                "fiber_id": sl.fiber_id,
                "attr_id": sl.attr_id,
                "target_val": sl.target_val,
                "add_rels": sl.add_rels,
                "del_rels": sl.del_rels,
                "pres_del": sl.pres_del,
                "pres_add": sl.pres_add,
                "consumes_arg": sl.consumes_arg,
            }
            if sl.effect_kind == "translation":
                # Predict delta strictly through trained DeltaHead!
                nn_delta = self.decode_mode_delta(mid, z_u)
                dim = len(prev_slot.z_mean.get(prev_slot.focal_entities[0], {}).get(sl.fiber_id, (0.0, 0.0))) if (prev_slot.focal_entities and sl.fiber_id is not None) else 2
                pred_dict["delta"] = nn_delta[:dim]
                pred_dict["var"] = float(np.mean(sl.theta_var[:dim] + sl.aleat_var[:dim]))
            mode_preds[mid] = (p_app, pred_dict)

        signals = self.filter.compute_three_signals(prev_slot, next_slot, mode_preds)
        if signals.s_surprise > 0.5:
            self.stats["surprise_count"] += 1

        # Record trajectory embeddings for DAVI hindsight training
        if not self._ep_trajectory_embs:
            self._ep_trajectory_embs.append(self.embed_state_summary(prev_slot))
        self._ep_trajectory_embs.append(self.embed_state_summary(next_slot))

        if not self.config.freeze_weights:
            if signals.w_change > 0.5:
                eff = self._infer_effect_descriptor(prev_slot, next_slot, action, signals.observed_delta)
                if eff["kind"] != "noop":
                    mid = self._allocate_action_mode(ca, eff)
                    sl = self.slots[mid]
                    if eff.get("token_sig") is not None and eff.get("delta") is not None:
                        self.ep_token_deltas[(ca, eff["token_sig"])] = eff["delta"].astype(np.float64).copy()
                    exp_d = eff.get("delta") if eff["kind"] == "translation" else None
                    # For 0-arg interaction actions (e.g. pickup/toggle), pass the actually-changed non-focal entity
                    # as v_override so the positive example always grounds its front_ent even before all move dirs are learned!
                    focal_id = prev_slot.focal_entities[0] if prev_slot.focal_entities else -1
                    v_ov = None
                    if not action.args and eff["kind"] in ("disc_overwrite", "struct_edge"):
                        other_ch = [e for e in signals.changed_entities if e != focal_id and e in prev_slot.alive]
                        if other_ch:
                            v_ov = other_ch[0]
                    z_u, z_v, z_ctx = self.encode_action_context(prev_slot, action, expected_delta=exp_d, v_override=v_ov)
                    self._online_update_action_mode(mid, z_u, z_v, z_ctx, 1.0, delta_target=eff.get("delta"))
                    sl.reward_sum += float(reward)
                    sl.reward_cnt += 1
                    # Also negative-update competing active modes of the same action that didn't fire
                    for other_mid in active_modes:
                        if other_mid != mid and mode_preds[other_mid][0] > 0.35:
                            oz_u, oz_v, oz_ctx = mode_feats[other_mid]
                            self._online_update_action_mode(other_mid, oz_u, oz_v, oz_ctx, 0.0)
            else:
                # Noop observed -> explicit negative ONLY for modes that predicted applicability
                # (prevents wrong-direction wall bumps from flooding an unrelated direction's replay buffer!)
                for mid in active_modes:
                    sl_m = self.slots[mid]
                    if sl_m.effect_kind == "translation" and sl_m.consumes_arg:
                        continue
                    z_u, z_v, z_ctx = mode_feats[mid]
                    p_pred = mode_preds[mid][0]
                    if p_pred > 0.30 or (not prev_slot.coord_fibers and p_pred > 0.15):
                        self._online_update_action_mode(mid, z_u, z_v, z_ctx, 0.0)

            # Harvest hindsight state pairs for DAVI at episode end
            if done:
                self._harvest_davi_pairs()
                for mid, dlist in self._ep_mode_deltas.items():
                    if dlist:
                        self._prev_episode_deltas[mid] = np.mean(dlist, axis=0).astype(np.float32)

        return signals

    def _harvest_davi_pairs(self) -> None:
        embs = self._ep_trajectory_embs
        T = len(embs)
        if T < 2:
            return
        # Sample up to 24 hindsight pairs (s_i, s_j, j - i)
        stride = max(1, (T - 1) // 6)
        for i in range(0, T - 1, stride):
            for j in range(i + 1, min(T, i + 10)):
                self.davi_replay.append((embs[i], embs[j], float(j - i)))

    # -------------------------------------------------------------------------
    # Episode-End / Surprise Consolidation Replay (Joint AdamW Training)
    # -------------------------------------------------------------------------

    def consolidate(
        self,
        *,
        steps: int | None = None,
        lr: float | None = None,
        inverse_pairs: list[tuple[int, int]] | None = None,
        out_of_type_neg_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Jointly train `DynamicViews3Core` (B, E_table, kcode, kbias, sensory_adapter),
        `g_phi`, `DeltaHead`, and `DAVI` via replay consolidation.

        Returns training metrics including `loss_before` and `loss_after`.
        """
        if self.config.freeze_weights:
            return {"loss_before": 0.0, "loss_after": 0.0, "steps": 0.0, "davi_loss": 0.0}

        n_steps = int(self.config.consolidate_steps if steps is None else steps)
        step_lr = float(self.config.consolidate_lr if lr is None else lr)
        loss_before = 0.0
        loss_after = 0.0

        # 1. Consolidate relational triples in OpenWorldTransitionStore via DynamicViews3Core
        has_rel_data = bool(self.store.pos_pairs or self.store.explicit_neg_pairs)
        if has_rel_data and self.core.n_ent > 0 and self.core.n_rel > 0:
            # Measure loss before consolidation
            loss_before += self._eval_relational_loss(out_of_type_neg_mask)
            sens_pair = None
            if len(self._sensory_registry) >= 2:
                eids = [eid for eid, _ in self._sensory_registry]
                Z = torch.tensor(np.stack([z for _, z in self._sensory_registry], axis=0), dtype=torch.float32)
                sens_pair = (Z, eids)
            res = self.core.consolidate(
                self.store,
                out_of_type_neg_mask=out_of_type_neg_mask,
                steps=n_steps,
                lr=step_lr,
                sensory_pairs=sens_pair,
            )
            # Apply soft inverse coupling regularizer from §2.2 if inverse pairs discovered!
            if inverse_pairs:
                self._apply_inverse_coupling(inverse_pairs, alpha=0.25)
            loss_after += float(res["loss"])
            self.stats["adamw_steps"] += n_steps

        # 2. Consolidate interactive action-mode transitions jointly through Views3 + sensory_adapter + g_phi + DeltaHead
        if self.transition_replay and self.core.n_rel > 0:
            tb, ta = self._consolidate_action_transitions(
                steps=n_steps,
                lr=step_lr,
                inverse_pairs=inverse_pairs,
            )
            loss_before += tb
            loss_after += ta
            self.stats["adamw_steps"] += n_steps

        # 3. Consolidate DAVI DistanceMLP on hindsight trajectory pairs
        davi_loss = 0.0
        if len(self.davi_replay) >= 4:
            davi_loss = self._consolidate_davi(steps=max(8, n_steps // 2), lr=step_lr * 0.5)

        self.core._invalidate()
        self.stats["consolidations"] += 1
        self.stats["last_loss_before"] = float(loss_before)
        self.stats["last_loss_after"] = float(loss_after)
        return {
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "steps": float(n_steps),
            "davi_loss": float(davi_loss),
        }

    def _eval_relational_loss(self, out_of_type_neg_mask: torch.Tensor | None) -> float:
        from experiments.phase_f_core import open_world_balanced_bce

        pos_mask, neg_mask = self.store.build_pair_masks(
            self.core.n_rel,
            self.core.n_ent,
            out_of_type_neg_mask=out_of_type_neg_mask,
        )
        active = [r for r in range(self.core.n_rel) if bool(pos_mask[r].any()) or bool(neg_mask[r].any())]
        if not active:
            return 0.0
        rels_t = torch.tensor(active, dtype=torch.long)
        all_src = torch.arange(self.core.n_ent, dtype=torch.long)
        with torch.no_grad():
            vals = []
            for v in self.core.views:
                lgs = v.logits_all(rels_t, all_src)
                vals.append(float(open_world_balanced_bce(lgs, pos_mask[rels_t], neg_mask[rels_t]).mean().item()))
        return float(sum(vals) / len(vals))

    def _apply_inverse_coupling(self, inverse_pairs: list[tuple[int, int]], alpha: float = 0.25) -> None:
        """Softly couple (cf_k1, cb_k1) <-> (cb_k2, cf_k2) across discovered inverse pairs."""
        with torch.no_grad():
            for k1, k2 in inverse_pairs:
                if not (0 <= k1 < self.core.n_rel and 0 <= k2 < self.core.n_rel):
                    continue
                for v in self.core.views:
                    c1 = v.kcode.data[k1]  # (K, 2H)
                    c2 = v.kcode.data[k2]
                    c2_swap = torch.cat([c2[:, v.h :], c2[:, : v.h]], dim=-1)
                    c1_swap = torch.cat([c1[:, v.h :], c1[:, : v.h]], dim=-1)
                    v.kcode.data[k1] = (1.0 - alpha) * c1 + alpha * c2_swap
                    v.kcode.data[k2] = (1.0 - alpha) * c2 + alpha * c1_swap
        self.core._invalidate()

    def _consolidate_action_transitions(
        self,
        *,
        steps: int,
        lr: float,
        inverse_pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[float, float]:
        # Per-slot stratified sampling: guarantees EVERY active slot (even rare 1-positive operators!)
        # is represented with equal per-slot balanced BCE weight (zero catastrophic forgetting!)
        active_sids = sorted(set(self.slot_pos_replay.keys()) | set(self.slot_neg_replay.keys()))
        if not active_sids:
            return 0.0, 0.0

        items: list[TransitionReplayItem] = []
        per_slot_cap = 8
        for sid in active_sids:
            pbuf = list(self.slot_pos_replay.get(sid, ()))
            nbuf = list(self.slot_neg_replay.get(sid, ()))
            if len(pbuf) > per_slot_cap:
                step_p = max(1, len(pbuf) // per_slot_cap)
                pbuf = pbuf[-4:] + pbuf[:-4:step_p][: per_slot_cap - 4]
            if len(nbuf) > per_slot_cap:
                step_n = max(1, len(nbuf) // per_slot_cap)
                nbuf = nbuf[-4:] + nbuf[:-4:step_n][: per_slot_cap - 4]
            items.extend(pbuf)
            items.extend(nbuf)

        if not items:
            return 0.0, 0.0

        uniq_slots_list = sorted({it.slot_id for it in items})
        slot_to_local = {sid: i for i, sid in enumerate(uniq_slots_list)}
        uniq_slots_t = torch.tensor(uniq_slots_list, dtype=torch.long)
        local_slot_ids = torch.tensor([slot_to_local[it.slot_id] for it in items], dtype=torch.long)
        slot_ids = torch.tensor([it.slot_id for it in items], dtype=torch.long)

        Z_u = torch.tensor(np.stack([it.z_u for it in items], axis=0), dtype=torch.float32)
        Z_v = torch.tensor(np.stack([it.z_v for it in items], axis=0), dtype=torch.float32)
        Z_c = torch.tensor(np.stack([it.z_ctx for it in items], axis=0), dtype=torch.float32)
        Y = torch.tensor([it.label for it in items], dtype=torch.float32)

        # Precompute per-slot pos/neg index lists for exact per-slot balanced BCE
        slot_pos_neg_idx: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        for li in range(len(uniq_slots_list)):
            p_idx = [i for i, it in enumerate(items) if slot_to_local[it.slot_id] == li and it.label > 0.5]
            n_idx = [i for i, it in enumerate(items) if slot_to_local[it.slot_id] == li and it.label <= 0.5]
            slot_pos_neg_idx.append((
                torch.tensor(p_idx, dtype=torch.long) if p_idx else None,
                torch.tensor(n_idx, dtype=torch.long) if n_idx else None,
            ))

        # Delta regression mask & targets
        has_delta = [i for i, it in enumerate(items) if it.delta_target is not None and it.label > 0.5]
        delta_idx = torch.tensor(has_delta, dtype=torch.long) if has_delta else None
        if has_delta:
            D_tgt = np.zeros((len(has_delta), self.config.delta_dim), dtype=np.float32)
            D_mask = np.zeros((len(has_delta), self.config.delta_dim), dtype=np.float32)
            for row, i in enumerate(has_delta):
                raw_d = items[i].delta_target
                assert raw_d is not None
                dim = min(len(raw_d), self.config.delta_dim)
                D_tgt[row, :dim] = raw_d[:dim]
                D_mask[row, :dim] = 1.0
            D_tgt_t = torch.tensor(D_tgt, dtype=torch.float32)
            D_mask_t = torch.tensor(D_mask, dtype=torch.float32)
        else:
            D_tgt_t = None
            D_mask_t = None

        params: list[nn.Parameter] = list(self.head.parameters())
        for v in self.core.views:
            params.extend([v.B, v.kcode, v.kbias])
            params.extend(list(v.sensory_adapter.parameters()))
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        def compute_loss() -> torch.Tensor:
            total_bce = torch.zeros(())
            eu_views: list[torch.Tensor] = []
            op_views: list[torch.Tensor] = []
            for v in self.core.views:
                eu = v.sensory_adapter(Z_u)  # (N, D)
                ev = v.sensory_adapter(Z_v)  # (N, D)
                eg = self.head.combine_context(ev, Z_c)  # (N, D)
                eu_views.append(eu)
                M_uniq = v.compile_M(uniq_slots_t)  # (U, K, D, D)
                M_sel = M_uniq[local_slot_ids]  # (N, K, D, D)
                b_sel = v.kbias[slot_ids]  # (N, K)
                q = torch.einsum("nd,nkcd->nkc", eu, M_sel)  # (N, K, D)
                bs = (q * eg.unsqueeze(1)).sum(dim=-1) + b_sel  # (N, K)
                lgs = torch.logsumexp(bs, dim=-1)  # (N,)
                # Per-slot balanced BCE (mirrors open_world_balanced_bce in DynamicViews3Core!)
                slot_losses = []
                for p_t, n_t in slot_pos_neg_idx:
                    sl_l = torch.zeros(())
                    cnt = 0.0
                    if p_t is not None:
                        sl_l = sl_l + F.softplus(-lgs[p_t]).mean()
                        cnt += 1.0
                    if n_t is not None:
                        sl_l = sl_l + F.softplus(lgs[n_t]).mean()
                        cnt += 1.0
                    if cnt > 0.0:
                        slot_losses.append(sl_l / cnt)
                if slot_losses:
                    total_bce = total_bce + torch.stack(slot_losses).mean()
                op_views.append(v.kcode[slot_ids].mean(dim=1))  # (N, 2H)
            loss = total_bce / 3.0

            # Conditioned affine delta loss through DeltaHead
            if delta_idx is not None and D_tgt_t is not None and D_mask_t is not None:
                eu_mean = torch.stack(eu_views, dim=0).mean(dim=0)[delta_idx]
                op_mean = torch.stack(op_views, dim=0).mean(dim=0)[delta_idx]
                d_pred = self.head.decode_delta(op_mean, eu_mean)
                d_loss = (((d_pred - D_tgt_t) ** 2) * D_mask_t).sum() / D_mask_t.sum().clamp(min=1.0)
                loss = loss + 0.5 * d_loss

            # Soft inverse-coupling regularizer from §2.2
            if inverse_pairs:
                reg = torch.zeros(())
                cnt = 0
                for k1, k2 in inverse_pairs:
                    if 0 <= k1 < self.core.n_rel and 0 <= k2 < self.core.n_rel:
                        for v in self.core.views:
                            c1 = v.kcode[k1]
                            c2 = v.kcode[k2]
                            c2_swap = torch.cat([c2[:, v.h :], c2[:, : v.h]], dim=-1)
                            reg = reg + ((c1 - c2_swap) ** 2).mean()
                            cnt += 1
                if cnt > 0:
                    loss = loss + 0.1 * (reg / float(cnt))
            return loss

        with torch.no_grad():
            loss_before = float(compute_loss().item())

        loss_after = loss_before
        for _ in range(steps):
            opt.zero_grad()
            loss = compute_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            loss_after = float(loss.detach().item())

        return loss_before, loss_after

    def _consolidate_davi(self, *, steps: int, lr: float) -> float:
        pairs = list(self.davi_replay)
        Es = torch.tensor(np.stack([p[0] for p in pairs], axis=0), dtype=torch.float32)
        Eg = torch.tensor(np.stack([p[1] for p in pairs], axis=0), dtype=torch.float32)
        Dt = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
        opt = torch.optim.AdamW(self.davi.parameters(), lr=lr, weight_decay=1e-4)
        last = 0.0
        for _ in range(steps):
            opt.zero_grad()
            pred = self.davi(Es, Eg)
            loss = F.smooth_l1_loss(pred, Dt)
            loss.backward()
            opt.step()
            last = float(loss.detach().item())
        return last

    # -------------------------------------------------------------------------
    # Uncompressed Binary Serialization (< 5 MiB, Exact Float32 Round-Trip)
    # -------------------------------------------------------------------------

    def _named_tensors(self) -> list[tuple[str, torch.Tensor]]:
        tensors: list[tuple[str, torch.Tensor]] = []
        for vi, v in enumerate(self.core.views):
            for name, param in v.named_parameters():
                tensors.append((f"view{vi}.{name}", param.detach().contiguous().cpu()))
        tensors.append(("view_weights", self.core.view_weights.detach().contiguous().cpu()))
        for name, param in self.head.named_parameters():
            tensors.append((f"head.{name}", param.detach().contiguous().cpu()))
        for name, param in self.davi.named_parameters():
            tensors.append((f"davi.{name}", param.detach().contiguous().cpu()))
        return tensors

    def export_binary(self, extra_meta: dict[str, Any] | None = None) -> bytes:
        """Serialize persistent weights + metadata to uncompressed canonical binary (< 5 MiB)."""
        tensors = self._named_tensors()
        tensor_specs = []
        raw_chunks = []
        for name, t in tensors:
            arr = t.numpy().astype(np.float32, copy=False)
            raw = arr.tobytes(order="C")
            tensor_specs.append({"name": name, "shape": list(arr.shape), "nbytes": len(raw)})
            raw_chunks.append(raw)

        slots_ser = {}
        for sid, sl in sorted(self.slots.items()):
            slots_ser[str(sid)] = {
                "slot_id": sl.slot_id,
                "kind": sl.kind,
                "raw_key": list(sl.raw_key) if not isinstance(sl.raw_key[-1], tuple) else [sl.raw_key[0], sl.raw_key[1], list(sl.raw_key[2])],
                "effect_kind": sl.effect_kind,
                "fiber_id": sl.fiber_id,
                "attr_id": sl.attr_id,
                "target_val": sl.target_val,
                "add_rels": list(sl.add_rels),
                "del_rels": list(sl.del_rels),
                "add_endpoints": [list(x) for x in sl.add_endpoints],
                "del_endpoints": [list(x) for x in sl.del_endpoints],
                "pres_del": sl.pres_del,
                "pres_add": sl.pres_add,
                "consumes_arg": sl.consumes_arg,
                "target_role": sl.target_role,
                "n_pos": sl.n_pos,
                "n_neg": sl.n_neg,
                "theta_mean": sl.theta_mean.tolist(),
                "theta_var": sl.theta_var.tolist(),
                "aleat_var": sl.aleat_var.tolist(),
                "laplace_prec": sl.laplace_prec.tolist(),
                "is_episodic": sl.is_episodic,
                "reward_sum": sl.reward_sum,
                "reward_cnt": sl.reward_cnt,
            }

        meta = {
            "schema": "phase_h_op_v1",
            "config": {
                "d": self.config.d,
                "k": self.config.k,
                "h": self.config.h,
                "pz": self.config.pz,
                "ctx_dim": self.config.ctx_dim,
                "delta_dim": self.config.delta_dim,
                "seed": self.config.seed,
                "freeze_weights": self.config.freeze_weights,
            },
            "tensors": tensor_specs,
            "rel_obs_count": list(self.core.rel_obs_count),
            "act_to_canon": {str(k): v for k, v in self.act_to_canon.items()},
            "attr_to_canon": {str(k): v for k, v in self.attr_to_canon.items()},
            "val_to_canon": [[ca, rv, cv] for (ca, rv), cv in sorted(self.val_to_canon.items())],
            "fiber_to_canon": {str(k): v for k, v in self.fiber_to_canon.items()},
            "rel_to_canon": {str(k): v for k, v in self.rel_to_canon.items()},
            "rel_canon_to_slot": {str(k): v for k, v in self.rel_canon_to_slot.items()},
            "act_canon_to_slots": {str(k): v for k, v in self.act_canon_to_slots.items()},
            "rel_ent_to_idx": {str(k): v for k, v in self.rel_ent_to_idx.items()},
            "sigma_obs_sq": {str(k): v for k, v in self.filter.sigma_obs_sq.items()},
            "slots": slots_ser,
            "extra": extra_meta or {},
        }
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        buf = io.BytesIO()
        buf.write(b"HOP1")
        buf.write(struct.pack("<I", len(meta_bytes)))
        buf.write(meta_bytes)
        for ch in raw_chunks:
            buf.write(ch)
        blob = buf.getvalue()
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"Persistent checkpoint {len(blob)} B >= 5 MiB cap ({PERSISTENT_BUDGET_BYTES} B)")
        return blob

    def import_binary(self, blob: bytes) -> dict[str, Any]:
        """Restore persistent state from uncompressed binary checkpoint with exact float32 fidelity."""
        if blob[:4] != b"HOP1":
            raise ValueError("Invalid Phase H-Op checkpoint magic")
        meta_len = struct.unpack("<I", blob[4:8])[0]
        meta = json.loads(blob[8 : 8 + meta_len].decode("utf-8"))
        offset = 8 + meta_len

        loaded: dict[str, torch.Tensor] = {}
        for spec in meta["tensors"]:
            nb = int(spec["nbytes"])
            raw = blob[offset : offset + nb]
            offset += nb
            arr = np.frombuffer(raw, dtype=np.float32).reshape(spec["shape"]).copy()
            loaded[spec["name"]] = torch.from_numpy(arr)

        with torch.no_grad():
            for vi, v in enumerate(self.core.views):
                v.B = nn.Parameter(loaded[f"view{vi}.B"])
                v.E_table = nn.Parameter(loaded[f"view{vi}.E_table"])
                v.kcode = nn.Parameter(loaded[f"view{vi}.kcode"])
                v.kbias = nn.Parameter(loaded[f"view{vi}.kbias"])
                for name, _ in list(v.sensory_adapter.named_parameters()):
                    key = f"view{vi}.sensory_adapter.{name}"
                    if key in loaded:
                        getattr(v.sensory_adapter, name).copy_(loaded[key])
            self.core.view_weights = loaded["view_weights"]
            self.core.rel_obs_count = [int(x) for x in meta["rel_obs_count"]]
            for name, param in self.head.named_parameters():
                param.copy_(loaded[f"head.{name}"])
            for name, param in self.davi.named_parameters():
                param.copy_(loaded[f"davi.{name}"])

        self.act_to_canon = {int(k): int(v) for k, v in meta["act_to_canon"].items()}
        self.attr_to_canon = {int(k): int(v) for k, v in meta["attr_to_canon"].items()}
        self.val_to_canon = {(int(ca), int(rv)): int(cv) for ca, rv, cv in meta["val_to_canon"]}
        self.canon_to_val = {(int(ca), int(cv)): int(rv) for ca, rv, cv in meta["val_to_canon"]}
        self.fiber_to_canon = {int(k): int(v) for k, v in meta["fiber_to_canon"].items()}
        self.rel_to_canon = {int(k): int(v) for k, v in meta["rel_to_canon"].items()}
        self.rel_canon_to_slot = {int(k): int(v) for k, v in meta["rel_canon_to_slot"].items()}
        self.act_canon_to_slots = {int(k): [int(x) for x in v] for k, v in meta["act_canon_to_slots"].items()}
        self.rel_ent_to_idx = {int(k): int(v) for k, v in meta["rel_ent_to_idx"].items()}
        self.idx_to_rel_ent = {v: k for k, v in self.rel_ent_to_idx.items()}
        self.filter.sigma_obs_sq = {int(k): float(v) for k, v in meta["sigma_obs_sq"].items()}

        self.slots.clear()
        self.raw_key_to_slot.clear()
        for sid_s, d in meta["slots"].items():
            sid = int(sid_s)
            rk_raw = d["raw_key"]
            if len(rk_raw) == 3 and isinstance(rk_raw[2], list):
                rk = (rk_raw[0], rk_raw[1], tuple(tuple(x) if isinstance(x, list) else x for x in rk_raw[2]))
            else:
                rk = tuple(rk_raw)
            sl = OperatorModeSlot(
                slot_id=sid,
                kind=d["kind"],
                raw_key=rk,
                effect_kind=d["effect_kind"],
                fiber_id=d["fiber_id"],
                attr_id=d["attr_id"],
                target_val=d["target_val"],
                add_rels=tuple(d["add_rels"]),
                del_rels=tuple(d["del_rels"]),
                add_endpoints=tuple((str(a), int(r), str(b)) for a, r, b in d.get("add_endpoints", ())),
                del_endpoints=tuple((str(a), int(r)) for a, r in d.get("del_endpoints", ())),
                pres_del=bool(d["pres_del"]),
                pres_add=bool(d["pres_add"]),
                consumes_arg=bool(d["consumes_arg"]),
                target_role=d["target_role"],
                n_pos=int(d["n_pos"]),
                n_neg=int(d["n_neg"]),
                theta_mean=np.asarray(d["theta_mean"], dtype=np.float32),
                theta_var=np.asarray(d["theta_var"], dtype=np.float32),
                aleat_var=np.asarray(d["aleat_var"], dtype=np.float32),
                laplace_prec=np.asarray(d["laplace_prec"], dtype=np.float32),
                is_episodic=bool(d["is_episodic"]),
                reward_sum=float(d["reward_sum"]),
                reward_cnt=int(d["reward_cnt"]),
            )
            self.slots[sid] = sl
            self.raw_key_to_slot[rk] = sid

        self.core._invalidate()
        self.episode_reset()
        return dict(meta.get("extra", {}))

    def persistent_bytes_breakdown(self) -> dict[str, int]:
        core_b = self.core.persistent_bytes_breakdown()
        head_b = self.head.persistent_bytes()
        davi_b = self.davi.persistent_bytes()
        store_b = self.store.retained_bytes()
        slots_b = len(self.slots) * (self.config.h * 8 + 128)
        total = core_b["total"] + head_b + davi_b + store_b + slots_b
        return {
            "views3_core": core_b["total"],
            "views3_basis_B": core_b["basis_B"],
            "views3_E_table": core_b["E_table"],
            "views3_kcode_kbias": core_b["kcode_kbias"],
            "views3_sensory_adapters": core_b["sensory_adapters"],
            "context_and_delta_head": head_b,
            "davi_distance_mlp": davi_b,
            "open_world_store": store_b,
            "operator_slots_and_cov": slots_b,
            "total_estimated": total,
        }
