"""§2.1 Trained Neural Operator Substrate & Bias-Corrected Perceptual Three-Signal Filter (v2).

Built directly on `DynamicViews3Core` and `OpenWorldTransitionStore` from
`experiments/phase_f_core.py`:
  - Compiled float32 batched Views3 / g_phi / DeltaHead / SnapHead / DAVI inference
    (<= 8 ms/step CPU);
  - Genuine neural training of `DynamicViews3Core` (`B`, `E_table`, `kcode`, `kbias`,
    `sensory_adapter`), `g_phi(E_v, E_held, z_ctx)`, `DeltaHead`, `SnapHead`, and `DAVI`;
  - Compound multi-entity effects (e.g. focal + pushed object; disc overwrite + consumed item);
  - Episodic relational graph training separated cleanly from persistent `E_table`
    (zero cross-story entity collisions);
  - Zero `if freeze_weights:` inference/planning bypasses (freezing disables updates only).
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
PZ_DIM = 48
CTX_DIM = 48
MAX_ATTR_SLOTS = 4
MAX_VAL_PER_ATTR = 8  # 4 * 8 = 32 one-hot discrete slots (zero %2 collisions!)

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
    k = 2.0 / (9.0 * d)
    val = d * max(1e-6, 1.0 - k - 0.67448975 * math.sqrt(k)) ** 3
    return float(val)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    nrm = np.sqrt((x * x).sum(axis=-1, keepdims=True))
    return x / np.maximum(nrm, 1e-8)


def _logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(np.clip(x - m, -60.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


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
    """Fixed-capacity typed slot state partitioning B_struct (total) vs B_val (guarded)."""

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
    _sig_cache: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict, repr=False, compare=False)
    _facing_cache: tuple[int, int, int, np.ndarray | None] | None = field(default=None, repr=False, compare=False)


@dataclass
class ThreeSignalOutput:
    """Strictly separated perceptual signals (§2.1.1)."""

    w_change: float
    q_assign: dict[int, float]
    assigned_mode: int
    s_surprise: float
    changed_entities: tuple[int, ...]
    observed_delta: dict[str, Any]
    trial_reset: bool = False


class PerceptualThreeSignalFilter:
    """Bias-corrected observation-noise tracker and (w_change, q_assign, s_surprise) filter."""

    def __init__(self, *, ema_alpha: float = 0.15, max_slots: int = N_MAX_SLOTS) -> None:
        self.ema_alpha = float(ema_alpha)
        self.max_slots = int(max_slots)
        self.sigma_obs_sq: dict[int, float] = {}
        self._noise_obs_count: dict[int, int] = {}
        self._prev_raw_cont: dict[int, dict[int, np.ndarray]] = {}
        self._belief_mean: dict[int, dict[int, np.ndarray]] = {}
        self._belief_var: dict[int, dict[int, float]] = {}
        self._last_slot_state: SlotState | None = None

    def episode_reset(self) -> None:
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
            q_idx = max(0, min(len(vals) - 1, int(0.25 * (len(vals) - 1))))
            q25 = vals[q_idx]
            est_sq = q25 / chi2_q25(dim)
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
        if self._last_slot_state is not None and self._last_slot_state.raw_state is state:
            return self._last_slot_state
        self._update_obs_noise_estimate(state)

        ents = tuple(state.entities[: self.max_slots])
        alive: dict[int, float] = {e: 1.0 for e in ents}
        pres: dict[int, dict[int, float]] = {}
        disc: dict[int, dict[int, int]] = {}
        z_mean: dict[int, dict[int, np.ndarray]] = {}
        z_var: dict[int, dict[int, float]] = {}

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
                        z_mean[e][fid] = obs.copy()
                        z_var[e][fid] = max(1e-6, r_sq)
                    else:
                        pm = prev_m[fid]
                        pv = prev_v.get(fid, max(1e-6, r_sq))
                        diff = obs - pm
                        d2 = float(np.dot(diff, diff))
                        denom = max(1e-6, pv + r_sq)
                        dim = len(obs)
                        chi_stat = d2 / denom
                        jump_thresh = max(1e-4, dim + 2.4 * math.sqrt(2.0 * dim))
                        min_jump_d = 3.6 * math.sqrt(max(0.0, r_sq))
                        is_jump = (r_sq <= 1e-7 and d2 > 1e-6) or (
                            r_sq > 1e-7 and chi_stat > jump_thresh and math.sqrt(d2) >= min_jump_d
                        )
                        if is_jump:
                            z_mean[e][fid] = obs.copy()
                            z_var[e][fid] = max(1e-6, r_sq)
                        else:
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
        changed_ents: set[int] = set()
        disc_changes: list[tuple[int, int, int | None, int | None]] = []
        cont_changes: list[tuple[int, int, np.ndarray, float]] = []
        struct_changes: list[tuple[str, Any]] = []

        prev_set = set(prev_slot.entities)
        next_set = set(next_slot.entities)
        for e in sorted(prev_set - next_set):
            changed_ents.add(e)
            struct_changes.append(("alive_del", e))
        for e in sorted(next_set - prev_set):
            changed_ents.add(e)
            struct_changes.append(("alive_add", e))

        added_edges = sorted(next_slot.edges - prev_slot.edges)
        removed_edges = sorted(prev_slot.edges - next_slot.edges)
        for s, r, d in added_edges:
            changed_ents.add(s)
            struct_changes.append(("edge_add", (s, r, d)))
        for s, r, d in removed_edges:
            changed_ents.add(s)
            struct_changes.append(("edge_del", (s, r, d)))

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
                            thresh = dim + 2.4 * math.sqrt(2.0 * dim)
                            min_jump_d = 3.6 * math.sqrt(max(0.0, r_sq))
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

        log_scores: dict[int, float] = {}
        log_scores[-1] = math.log(max(1e-6, 1.0 - 0.995 * w_change))

        for mid, (p_app, pred_delta) in mode_predictions.items():
            match_ll = self._delta_log_likelihood(pred_delta, obs_delta, next_slot.sigma_obs_sq)
            log_scores[mid] = math.log(max(1e-4, p_app)) + match_ll

        max_ls = max(log_scores.values())
        exps = {k: math.exp(max(-40.0, v - max_ls)) for k, v in log_scores.items()}
        z_sum = sum(exps.values())
        q_assign = {k: v / max(1e-12, z_sum) for k, v in exps.items()}
        assigned_mode = max(q_assign.items(), key=lambda kv: kv[1])[0]

        best_ll = max(log_scores.values())
        outlier_ll = -3.0
        s_unexplained = _sigmoid(outlier_ll - best_ll)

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
            # Distinguish push (2+ continuous entities moved) from single-entity move
            p_multi = bool(pred.get("multi_cont", False))
            o_multi = len(obs_cont) >= 2
            if p_multi != o_multi:
                ll -= 4.0
            if not pred.get("is_spatial_coord", False):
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
                    ll_d = -0.05 if (p_val is None or new == p_val) else -6.0
                    p_del = set(pred.get("del_rels", ()))
                    o_del = {val[1] for k, val in obs_struct if k == "edge_del"}
                    if p_del != o_del:
                        ll_d -= 3.0
                    return ll_d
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
# §2.1.2 DAVI DistanceMLP & Conditioned Context/Delta/Snap Heads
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
    """Neural context combiner g_phi(E_v, E_held, z_ctx) -> R^d, operator-conditioned
    continuous `DeltaHead`, and discrete `SnapHead` (v6 snap-critic, load-bearing!).
    """

    def __init__(self, d: int = 64, h: int = 32, ctx_dim: int = CTX_DIM, delta_dim: int = 6, seed: int = 0) -> None:
        super().__init__()
        self.d = int(d)
        self.h = int(h)
        self.ctx_dim = int(ctx_dim)
        self.delta_dim = int(delta_dim)
        g = torch.Generator().manual_seed(seed)

        # g_phi(E_v, E_held, z_ctx) -> R^d (normalized)
        self.W_v = nn.Linear(d, d)
        self.W_h = nn.Linear(d, d)
        self.W_c = nn.Linear(ctx_dim, d)
        # Conditioned continuous delta decoder: [op_code_2h, E_u] -> delta_dim
        self.delta_fc1 = nn.Linear(2 * h + d, 64)
        self.delta_fc2 = nn.Linear(64, delta_dim)
        # Snap-critic target code decoder: [op_code_2h, E_u] -> R^d (unit sphere)
        self.snap_fc1 = nn.Linear(2 * h + d, 64)
        self.snap_fc2 = nn.Linear(64, d)

        with torch.no_grad():
            for mod in (self.W_v, self.W_h, self.W_c, self.delta_fc1, self.delta_fc2, self.snap_fc1, self.snap_fc2):
                fan_in = mod.weight.shape[1]
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) / math.sqrt(max(1, fan_in)))
                mod.bias.zero_()
            self.W_c.bias.copy_(torch.randn(d, generator=g) / math.sqrt(max(1, d)))

    def combine_context(self, e_v: torch.Tensor, e_h: torch.Tensor, z_ctx: torch.Tensor) -> torch.Tensor:
        out = self.W_v(e_v) + self.W_h(1.5 * e_h) + self.W_c(1.8 * z_ctx)
        return F.normalize(out, dim=-1, eps=1e-8)

    def decode_delta(self, op_code_2h: torch.Tensor, e_u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_code_2h, e_u], dim=-1)
        return self.delta_fc2(F.relu(self.delta_fc1(x)))

    def decode_snap_code(self, op_code_2h: torch.Tensor, e_u: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_code_2h, e_u], dim=-1)
        return F.normalize(self.snap_fc2(F.relu(self.snap_fc1(x))), dim=-1, eps=1e-8)

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))


class SimpleMLPTransitionCore(nn.Module):
    """Matched-width 2-layer MLP transition & relation baseline (`core_type="simple_mlp"`).

    Replaces `DynamicViews3Core`'s 3-view shared bilinear operator bank `{B_h}` and
    `(cf, cb)` algebraic transpose with standard 2-layer MLPs (`d=64`):
      - Sensory encoder: `pz -> d -> d` (L2-normalized entity embeddings `E_u, E_v, E_h`)
      - Action applicability MLP: `(E_u, E_v, E_h, z_ctx, op_emb) -> d -> 1` (+ `op_bias`)
      - Relational scorer (`ER-MLP`): `(E_u, E_v, rel_emb) -> d -> 1` (+ `op_bias`)
      - Episodic path step MLP: `(e_cur, rel_emb, dir_sign) -> d -> d` (no `B_h`, no `M_r^T`)
    """

    def __init__(
        self,
        d: int = 64,
        h: int = 32,
        pz: int = PZ_DIM,
        ctx_dim: int = CTX_DIM,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.h = int(h)
        self.op_dim = 2 * int(h)
        self.pz = int(pz)
        self.ctx_dim = int(ctx_dim)
        self.seed = int(seed)
        self.rel_obs_count: list[int] = []

        g = torch.Generator().manual_seed(self.seed)
        self.sens_fc1 = nn.Linear(self.pz, self.d)
        self.sens_fc2 = nn.Linear(self.d, self.d)
        self.app_fc1 = nn.Linear(3 * self.d + self.ctx_dim + self.op_dim, self.d)
        self.app_fc2 = nn.Linear(self.d, 1)
        self.rel_fc1 = nn.Linear(2 * self.d + self.op_dim, self.d)
        self.rel_fc2 = nn.Linear(self.d, 1)
        self.step_fc1 = nn.Linear(self.d + self.op_dim + 1, self.d)
        self.step_fc2 = nn.Linear(self.d, self.d)

        with torch.no_grad():
            for mod in (
                self.sens_fc1,
                self.sens_fc2,
                self.app_fc1,
                self.app_fc2,
                self.rel_fc1,
                self.rel_fc2,
                self.step_fc1,
                self.step_fc2,
            ):
                fan_in = mod.weight.shape[1]
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) / math.sqrt(max(1, fan_in)))
                mod.bias.zero_()

        self.E_table = nn.Parameter(torch.zeros((0, self.d), dtype=torch.float32))
        self.op_emb = nn.Parameter(torch.zeros((0, self.op_dim), dtype=torch.float32))
        self.op_bias = nn.Parameter(torch.zeros((0,), dtype=torch.float32))

    @property
    def n_ent(self) -> int:
        return int(self.E_table.shape[0])

    @property
    def n_rel(self) -> int:
        return int(self.op_emb.shape[0])

    def ensure_compiled(self) -> None:
        return

    def _invalidate(self) -> None:
        return

    def embed_sensory(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.sens_fc2(F.relu(self.sens_fc1(z))), dim=-1, eps=1e-8)

    def add_entity_perceptual(self, z: np.ndarray) -> int:
        zt = torch.as_tensor(z, dtype=torch.float32).reshape(1, self.pz)
        with torch.no_grad():
            e_new = self.embed_sensory(zt)
            if self.E_table.shape[0] == 0:
                self.E_table = nn.Parameter(e_new.clone())
            else:
                self.E_table = nn.Parameter(torch.cat([self.E_table.detach(), e_new], dim=0))
        return self.n_ent - 1

    def add_relation(
        self,
        init_mode: Literal["random", "inverse", "copy"] = "random",
        partner_rel: int | None = None,
    ) -> int:
        idx = self.n_rel
        g = torch.Generator().manual_seed(self.seed + idx * 137 + 29)
        with torch.no_grad():
            if init_mode == "copy" and partner_rel is not None and 0 <= partner_rel < idx:
                row = self.op_emb.detach()[partner_rel : partner_rel + 1].clone()
                b_row = self.op_bias.detach()[partner_rel : partner_rel + 1].clone()
            else:
                row = torch.randn(1, self.op_dim, generator=g) / math.sqrt(max(1, self.op_dim))
                b_row = torch.zeros(1, dtype=torch.float32)
            if idx == 0:
                self.op_emb = nn.Parameter(row)
                self.op_bias = nn.Parameter(b_row)
            else:
                self.op_emb = nn.Parameter(torch.cat([self.op_emb.detach(), row], dim=0))
                self.op_bias = nn.Parameter(torch.cat([self.op_bias.detach(), b_row], dim=0))
        self.rel_obs_count.append(0)
        return idx

    def forward_action_hidden_and_logit(
        self,
        eu: torch.Tensor,
        ev: torch.Tensor,
        eh: torch.Tensor,
        zc: torch.Tensor,
        slot_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = self.op_emb[slot_ids]
        x = torch.cat([eu, ev, eh, zc, op], dim=-1)
        hid = F.relu(self.app_fc1(x))
        logit = self.app_fc2(hid).squeeze(-1) + self.op_bias[slot_ids]
        return hid, logit

    def forward_rel_hidden_and_logit(
        self,
        eu: torch.Tensor,
        ev: torch.Tensor,
        slot_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = self.op_emb[slot_ids]
        x = torch.cat([eu, ev, op], dim=-1)
        hid = F.relu(self.rel_fc1(x))
        logit = self.rel_fc2(hid).squeeze(-1) + self.op_bias[slot_ids]
        return hid, logit

    def step_episodic_emb(
        self,
        e_cur: torch.Tensor,
        slot_id: int,
        is_fwd: bool,
    ) -> torch.Tensor:
        b_sz = e_cur.shape[0]
        op = self.op_emb[slot_id].unsqueeze(0).expand(b_sz, -1)
        d_flag = torch.full((b_sz, 1), 1.0 if is_fwd else -1.0, dtype=e_cur.dtype, device=e_cur.device)
        x = torch.cat([e_cur, op, d_flag], dim=-1)
        return F.normalize(self.step_fc2(F.relu(self.step_fc1(x))), dim=-1, eps=1e-8)

    def pair_logits(self, slot_id: int, ent_indices: list[int]) -> torch.Tensor:
        if not ent_indices or self.n_ent == 0 or slot_id < 0 or slot_id >= self.n_rel:
            return torch.zeros((len(ent_indices), self.n_ent), dtype=torch.float32)
        with torch.no_grad():
            E = F.normalize(self.E_table, dim=-1, eps=1e-8)
            src = torch.as_tensor(ent_indices, dtype=torch.long)
            m = len(ent_indices)
            n = self.n_ent
            eu = E[src].unsqueeze(1).expand(m, n, self.d).reshape(m * n, self.d)
            ev = E.unsqueeze(0).expand(m, n, self.d).reshape(m * n, self.d)
            sids = torch.full((m * n,), int(slot_id), dtype=torch.long)
            _, lg = self.forward_rel_hidden_and_logit(eu, ev, sids)
            return lg.reshape(m, n)

    def score_pair(self, slot_id: int, u_idx: int, v_idx: int) -> float:
        with torch.no_grad():
            E = F.normalize(self.E_table, dim=-1, eps=1e-8)
            sids = torch.tensor([int(slot_id)], dtype=torch.long)
            _, lg = self.forward_rel_hidden_and_logit(E[u_idx : u_idx + 1], E[v_idx : v_idx + 1], sids)
            return float(lg[0].item())

    def operator_response_profiles(self) -> np.ndarray:
        if self.n_rel == 0 or self.n_ent == 0:
            return np.zeros((self.n_rel, self.n_ent), dtype=np.float32)
        all_idx = list(range(self.n_ent))
        profs = np.zeros((self.n_rel, self.n_ent), dtype=np.float32)
        with torch.no_grad():
            for r in range(self.n_rel):
                lgs = self.pair_logits(r, all_idx)
                profs[r] = torch.sigmoid(lgs).mean(dim=1).numpy()
        return profs

    def weight_vector(self) -> torch.Tensor:
        return torch.cat(
            [
                p.detach().reshape(-1)
                for p in (
                    self.sens_fc1.weight,
                    self.sens_fc2.weight,
                    self.app_fc1.weight,
                    self.app_fc2.weight,
                    self.rel_fc1.weight,
                    self.rel_fc2.weight,
                    self.step_fc1.weight,
                    self.step_fc2.weight,
                )
            ],
            dim=0,
        )

    def persistent_bytes_breakdown(self) -> dict[str, int]:
        sens_b = sum(p.numel() * p.element_size() for m in (self.sens_fc1, self.sens_fc2) for p in m.parameters())
        mlp_b = sum(
            p.numel() * p.element_size()
            for m in (self.app_fc1, self.app_fc2, self.rel_fc1, self.rel_fc2, self.step_fc1, self.step_fc2)
            for p in m.parameters()
        )
        e_b = self.E_table.numel() * self.E_table.element_size()
        op_b = self.op_emb.numel() * self.op_emb.element_size() + self.op_bias.numel() * self.op_bias.element_size()
        return {
            "basis_B": int(mlp_b),
            "E_table": int(e_b),
            "kcode_kbias": int(op_b),
            "sensory_adapters": int(sens_b),
            "total": int(sens_b + mlp_b + e_b + op_b),
        }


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
    core_type: Literal["views3", "simple_mlp"] = "views3"
    freeze_weights: bool = False  # True -> `untrained_random_weights_core` (disables updates ONLY)
    online_lr: float = 0.30
    consolidate_lr: float = 0.018
    consolidate_steps: int = 20
    replay_capacity: int = 512
    laplace_prior_prec: float = 64.0
    beta_lcb: float = 1.15


@dataclass
class OperatorModeSlot:
    """Metadata & recursive parameter uncertainty for one operator slot k in DynamicViews3Core.

    Note: Continuous deltas are decoded via neural `DeltaHead`, and discrete target values
    are decoded via neural `SnapHead` (snapped to learned attribute-value anchor embeddings).
    """

    slot_id: int
    kind: Literal["relation", "action_mode", "meta"]
    raw_key: tuple[Any, ...]
    effect_kind: Literal["none", "translation", "disc_overwrite", "struct_edge", "copy"] = "none"
    # Structural/schema descriptors of WHICH blocks/roles are affected (values come from DeltaHead/SnapHead!)
    fiber_id: int | None = None
    attr_id: int | None = None
    # Compound multi-entity translation roles (e.g. (("focal", 0), ("adj_front", 0)) for pushing!)
    translation_roles: tuple[tuple[str, int], ...] = ()
    add_rels: tuple[int, ...] = ()
    del_rels: tuple[int, ...] = ()
    add_endpoints: tuple[tuple[str, int, str], ...] = ()
    del_endpoints: tuple[tuple[str, int], ...] = ()
    pres_del: bool = False
    pres_add: bool = False
    consumes_arg: bool = False
    alive_del_roles: tuple[str, ...] = ()
    target_role: Literal["focal", "arg0", "adj_front", "held"] = "focal"
    # Episodic modifier signature (for state-conditioned episodic operators, e.g. rotated shifts)
    token_sig: tuple[tuple[int, int], ...] | None = None
    # Separated epistemic parameter variance (Sigma_theta) & aleatoric variance (Sigma_aleat)
    n_pos: int = 0
    n_neg: int = 0
    theta_mean: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    theta_var: np.ndarray = field(default_factory=lambda: np.ones(6, dtype=np.float32))
    aleat_var: np.ndarray = field(default_factory=lambda: np.full(6, 0.02, dtype=np.float32))
    laplace_prec: np.ndarray = field(default_factory=lambda: np.ones(64, dtype=np.float32))
    is_episodic: bool = False
    # Observed episodic active flag (for episodic-scoped slots reset each episode)
    ep_n_pos: int = 0
    ep_n_neg: int = 0
    # Empirical reward & trial-stop flags (learned from transitions, NOT arity-hardcoded!)
    reward_sum: float = 0.0
    reward_cnt: int = 0
    is_reward_action: bool = False
    is_stop_action: bool = False


@dataclass
class TransitionReplayItem:
    slot_id: int
    z_u: np.ndarray
    z_v: np.ndarray
    z_h: np.ndarray
    z_ctx: np.ndarray
    label: float
    delta_target: np.ndarray | None = None
    snap_target_attr: int | None = None  # canonical attr id
    snap_target_val: int | None = None   # canonical val id (snapped via SnapHead!)


@dataclass
class EpisodicRelGraph:
    """Isolated local relational story graph (disjoint from persistent `E_table`)."""

    n_local: int
    edges: list[tuple[int, int, int]]          # (local_u, slot_id, local_v)
    queries: list[tuple[int, int, int, bool]]  # (local_u, slot_id, local_v, is_pos)
    anchor_seed: int


class OperatorSubstrate:
    """Unified trained neural substrate wrapping `DynamicViews3Core` (d=64, K=4, H=32)."""

    def __init__(self, config: SubstrateConfig | None = None) -> None:
        self.config = config or SubstrateConfig()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        if self.config.core_type == "simple_mlp":
            self.core: Any = SimpleMLPTransitionCore(
                d=self.config.d,
                h=self.config.h,
                pz=self.config.pz,
                ctx_dim=self.config.ctx_dim,
                seed=self.config.seed,
            )
        else:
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
        self.val_to_canon: dict[tuple[int, int], int] = {}
        self.canon_to_val: dict[tuple[int, int], int] = {}
        self.fiber_to_canon: dict[int, int] = {}
        self.rel_to_canon: dict[int, int] = {}

        # Operator slots indexed by slot_id (matches DynamicViews3Core relation row index)
        self.slots: dict[int, OperatorModeSlot] = {}
        self.rel_canon_to_slot: dict[int, int] = {}
        self.act_canon_to_slots: dict[int, list[int]] = {}
        self.act_base_slot: dict[int, int] = {}  # lazy base slot per canon_act (used even on step 0 / freeze_weights)
        self.raw_key_to_slot: dict[tuple[Any, ...], int] = {}

        # Learned action-level affordance flags (never arity-hardcoded!)
        self.reward_canon_acts: set[int] = set()
        self.stop_canon_acts: set[int] = set()
        # Learned entity-signature affordance memory (replaces sig_freq > 4 heuristic!)
        self.blocked_move_sigs: set[tuple[tuple[int, int], ...]] = set()
        self.passable_move_sigs: set[tuple[tuple[int, int], ...]] = set()
        self.mutated_entity_sigs: set[tuple[tuple[int, int], ...]] = set()

        # Persistent single-KG relational entity mapping (Dev-M1)
        self.rel_ent_to_idx: dict[int, int] = {}
        self.idx_to_rel_ent: dict[int, int] = {}
        # Isolated episodic relational story graphs (CLUTRR, in-RAM replay, 0 persistent bytes!)
        self.episodic_rel_graphs: list[EpisodicRelGraph] = []

        # Per-slot stratified replay buffers (in-RAM only, 0 persistent bytes)
        self.transition_replay: deque[TransitionReplayItem] = deque(maxlen=self.config.replay_capacity)
        self.slot_pos_replay: dict[int, deque[TransitionReplayItem]] = {}
        self.slot_neg_replay: dict[int, deque[TransitionReplayItem]] = {}
        self.davi_replay: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=self.config.replay_capacity)
        self._sensory_registry: list[tuple[int, np.ndarray]] = []

        # Fast compiled float32 numpy inference cache (rebuilt ONLY on weight change!)
        self._cache_ver: int = -1
        self._update_ver: int = 0
        self._np_cache: dict[str, Any] = {}
        self._facing_delta_cache: dict[tuple[int, tuple[tuple[int, int], ...]], np.ndarray | None] = {}

        # Episodic state (cleared on episode_reset)
        self._episode_counter: int = 0
        self._ep_trajectory_embs: list[np.ndarray] = []
        self._ep_mode_deltas: dict[int, list[np.ndarray]] = {}
        self._prev_episode_deltas: dict[int, np.ndarray] = {}
        self.ep_mutated_entities: set[int] = set()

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
        self._initial_snap_snapshot = self._snap_vector().detach().clone()

    def _basis_vector(self) -> torch.Tensor:
        if self.config.core_type == "simple_mlp":
            return self.core.weight_vector()
        return torch.cat([v.B.detach().reshape(-1) for v in self.core.views], dim=0)

    def _snap_vector(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in (self.head.snap_fc1.weight, self.head.snap_fc2.weight)], dim=0)

    def basis_delta_norm(self) -> float:
        return float((self._basis_vector() - self._initial_B_snapshot).norm().item())

    def snap_delta_norm(self) -> float:
        return float((self._snap_vector() - self._initial_snap_snapshot).norm().item())

    def _mark_dirty(self) -> None:
        self._update_ver += 1
        self.core._invalidate()

    def episode_reset(self) -> None:
        self._episode_counter += 1
        self.filter.episode_reset()
        self._ep_trajectory_embs.clear()
        self._ep_mode_deltas.clear()
        self._facing_delta_cache.clear()
        self.ep_mutated_entities.clear()
        # Reset episodic-scoped operator fast weights & episodic replay cleanly
        reset_any = False
        ep_c = self._episode_counter
        for sid, sl in self.slots.items():
            sl.ep_n_pos = 0
            sl.ep_n_neg = 0
            if sl.is_episodic:
                sl.theta_mean = np.zeros(self.config.delta_dim, dtype=np.float32)
                sl.theta_var = np.ones(self.config.delta_dim, dtype=np.float32)
                sl.laplace_prec = np.full(2 * self.config.h, self.config.laplace_prior_prec, dtype=np.float32)
                self.slot_pos_replay.pop(sid, None)
                self.slot_neg_replay.pop(sid, None)
                if not self.config.freeze_weights and 0 <= sid < self.core.n_rel:
                    with torch.no_grad():
                        if self.config.core_type == "simple_mlp":
                            g = torch.Generator().manual_seed(self.config.seed + ep_c * 997 + sid * 137 + 19)
                            self.core.op_emb.data[sid].copy_(
                                torch.randn(self.core.op_dim, generator=g) / math.sqrt(max(1, self.core.op_dim))
                            )
                            self.core.op_bias.data[sid].zero_()
                        else:
                            for vi, v in enumerate(self.core.views):
                                g = torch.Generator().manual_seed(self.config.seed + ep_c * 997 + sid * 137 + vi * 31)
                                v.kcode.data[sid].copy_(
                                    torch.randn(v.k, 2 * v.h, generator=g) / math.sqrt(2 * v.h)
                                )
                                v.kbias.data[sid].zero_()
                    reset_any = True
        if reset_any:
            # In pure episodic-rotation worlds (no persistent translation slots), also re-seed
            # DeltaHead cleanly so previous-episode rotation weights cannot alias onto fresh kcodes!
            has_persistent_trans = any(
                sl.effect_kind == "translation" and (not sl.is_episodic) and sl.n_pos > 0
                for sl in self.slots.values()
            )
            if not self.config.freeze_weights and not has_persistent_trans:
                with torch.no_grad():
                    gd = torch.Generator().manual_seed(self.config.seed + ep_c * 1009)
                    w1 = self.head.delta_fc1.weight
                    w2 = self.head.delta_fc2.weight
                    w1.copy_(torch.randn(w1.shape, generator=gd) * math.sqrt(2.0 / float(w1.shape[1])))
                    self.head.delta_fc1.bias.zero_()
                    w2.copy_(torch.randn(w2.shape, generator=gd) * math.sqrt(1.0 / float(w2.shape[1])))
                    self.head.delta_fc2.bias.zero_()
            self._mark_dirty()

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
            self._cache_ver = -1  # refresh discrete anchor cache
        return self.val_to_canon[key]

    def canon_fiber(self, raw_fiber: int) -> int:
        if raw_fiber not in self.fiber_to_canon:
            self.fiber_to_canon[raw_fiber] = len(self.fiber_to_canon)
        return self.fiber_to_canon[raw_fiber]

    def canon_rel(self, raw_rel: int) -> int:
        if raw_rel not in self.rel_to_canon:
            self.rel_to_canon[raw_rel] = len(self.rel_to_canon)
        return self.rel_to_canon[raw_rel]

    def entity_disc_sig(self, slot: SlotState, eid: int) -> tuple[tuple[int, int], ...]:
        cached = slot._sig_cache.get(eid)
        if cached is not None:
            return cached
        dd = slot.disc.get(eid, {})
        sig = tuple(
            sorted((self.canon_attr(a), self.canon_val(self.canon_attr(a), v)) for a, v in dd.items())
        )
        slot._sig_cache[eid] = sig
        return sig

    def ensure_base_action_slot(self, raw_act_id: int) -> int:
        """Ensure at least one operator slot exists for `raw_act_id` (even before training / when frozen)."""
        ca = self.canon_act(raw_act_id)
        if ca in self.act_base_slot:
            return self.act_base_slot[ca]
        slot_id = self.core.add_relation(init_mode="random")
        rk = ("act_base", ca)
        self.act_base_slot[ca] = slot_id
        self.raw_key_to_slot[rk] = slot_id
        self.slots[slot_id] = OperatorModeSlot(
            slot_id=slot_id,
            kind="action_mode",
            raw_key=rk,
            effect_kind="none",
            laplace_prec=np.full(2 * self.config.h, self.config.laplace_prior_prec, dtype=np.float32),
        )
        self._mark_dirty()
        return slot_id

    # -------------------------------------------------------------------------
    # Compiled Float32 Batched Inference Cache
    # -------------------------------------------------------------------------

    def _ensure_fast_cache(self) -> dict[str, Any]:
        if self._cache_ver == self._update_ver and self._np_cache:
            return self._np_cache
        self.core.ensure_compiled()
        with torch.no_grad():
            head_np = {
                "W_v": self.head.W_v.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b_v": self.head.W_v.bias.detach().numpy().astype(np.float32, copy=False),
                "W_h": self.head.W_h.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b_h": self.head.W_h.bias.detach().numpy().astype(np.float32, copy=False),
                "W_c": self.head.W_c.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b_c": self.head.W_c.bias.detach().numpy().astype(np.float32, copy=False),
                "d_w1": self.head.delta_fc1.weight.detach().numpy().T.astype(np.float32, copy=False),
                "d_b1": self.head.delta_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                "d_w2": self.head.delta_fc2.weight.detach().numpy().T.astype(np.float32, copy=False),
                "d_b2": self.head.delta_fc2.bias.detach().numpy().astype(np.float32, copy=False),
                "s_w1": self.head.snap_fc1.weight.detach().numpy().T.astype(np.float32, copy=False),
                "s_b1": self.head.snap_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                "s_w2": self.head.snap_fc2.weight.detach().numpy().T.astype(np.float32, copy=False),
                "s_b2": self.head.snap_fc2.bias.detach().numpy().astype(np.float32, copy=False),
            }
            davi_np = {
                "w1": self.davi.fc1.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b1": self.davi.fc1.bias.detach().numpy().astype(np.float32, copy=False),
                "w2": self.davi.fc2.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b2": self.davi.fc2.bias.detach().numpy().astype(np.float32, copy=False),
                "w3": self.davi.fc3.weight.detach().numpy().T.astype(np.float32, copy=False),
                "b3": self.davi.fc3.bias.detach().numpy().astype(np.float32, copy=False),
            }
            if self.config.core_type == "simple_mlp":
                mlp_np = {
                    "sens_w1": np.ascontiguousarray(self.core.sens_fc1.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "sens_b1": self.core.sens_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                    "sens_w2": np.ascontiguousarray(self.core.sens_fc2.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "sens_b2": self.core.sens_fc2.bias.detach().numpy().astype(np.float32, copy=False),
                    "app_w1": np.ascontiguousarray(self.core.app_fc1.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "app_b1": self.core.app_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                    "app_w2": np.ascontiguousarray(self.core.app_fc2.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "app_b2": self.core.app_fc2.bias.detach().numpy().astype(np.float32, copy=False),
                    "rel_w1": np.ascontiguousarray(self.core.rel_fc1.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "rel_b1": self.core.rel_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                    "rel_w2": np.ascontiguousarray(self.core.rel_fc2.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "rel_b2": self.core.rel_fc2.bias.detach().numpy().astype(np.float32, copy=False),
                    "step_w1": np.ascontiguousarray(self.core.step_fc1.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "step_b1": self.core.step_fc1.bias.detach().numpy().astype(np.float32, copy=False),
                    "step_w2": np.ascontiguousarray(self.core.step_fc2.weight.detach().numpy().T.astype(np.float32, copy=False)),
                    "step_b2": self.core.step_fc2.bias.detach().numpy().astype(np.float32, copy=False),
                    "op_emb": np.ascontiguousarray(self.core.op_emb.detach().numpy().astype(np.float32, copy=False)),
                    "op_bias": np.ascontiguousarray(self.core.op_bias.detach().numpy().astype(np.float32, copy=False)),
                }
                views_np: list[dict[str, Any]] = []
                kcode_mean = mlp_np["op_emb"]
                vw = np.ones((max(1, self.core.n_rel), 3), dtype=np.float32) / 3.0
            else:
                mlp_np = None
                views_np = []
                kcodes = []
                for vi, v in enumerate(self.core.views):
                    _, M_t, b_t = self.core._compiled[vi]
                    sa = v.sensory_adapter
                    B_np = v.B.detach().numpy().astype(np.float32, copy=False)  # (H, D, D)
                    M_np = M_t.numpy().astype(np.float32, copy=False)          # (R, K, D, D)
                    M_T_np = np.swapaxes(M_np, -1, -2)                         # (R, K, D, D)
                    # Contiguous (R, D, K*D) layout for zero-copy grouped BLAS SGEMM!
                    if M_T_np.shape[0] > 0:
                        M_T_flat = np.ascontiguousarray(
                            M_T_np.transpose(0, 2, 1, 3).reshape(M_T_np.shape[0], v.d, v.k * v.d)
                        )
                    else:
                        M_T_flat = np.zeros((0, v.d, v.k * v.d), dtype=np.float32)
                    vdict: dict[str, Any] = {
                        "kind": v.kind,
                        "M": M_np,
                        "M_T": M_T_np,
                        "M_T_flat": M_T_flat,
                        "b": b_t.numpy().astype(np.float32, copy=False),          # (R, K)
                        "B": B_np,
                        "B_flat_T": np.ascontiguousarray(B_np.reshape(v.h * v.d, v.d).T),  # (D, H*D) for BLAS SGEMM!
                        "W": sa.W.detach().numpy().astype(np.float32, copy=False),
                        "b_sa": sa.b.detach().numpy().astype(np.float32, copy=False),
                    }
                    if v.kind == "nl":
                        vdict["W1"] = sa.W1.detach().numpy().astype(np.float32, copy=False)
                        vdict["b1"] = sa.b1.detach().numpy().astype(np.float32, copy=False)
                        vdict["W2"] = sa.W2.detach().numpy().astype(np.float32, copy=False)
                        vdict["b2"] = sa.b2.detach().numpy().astype(np.float32, copy=False)
                    views_np.append(vdict)
                    if v.kcode.shape[0] > 0:
                        kcodes.append(v.kcode.detach().mean(dim=1).numpy().astype(np.float32))
                kcode_mean = (
                    np.mean(kcodes, axis=0).astype(np.float32)
                    if kcodes
                    else np.zeros((0, 2 * self.config.h), dtype=np.float32)
                )
                vw = self.core.view_weights.detach().numpy().astype(np.float32, copy=False)

        # Precompute discrete attribute-value anchor embeddings E_anchor(ca, cv) for SnapHead
        by_ca: dict[int, list[int]] = {}
        for ca, cv in sorted(self.canon_to_val.keys()):
            by_ca.setdefault(ca, []).append(cv)
        anchor_cache: dict[int, tuple[list[int], np.ndarray]] = {}
        for ca, cvs in by_ca.items():
            Z_a = np.zeros((len(cvs), self.config.pz), dtype=np.float32)
            for idx, cv in enumerate(cvs):
                Z_a[idx, 0] = 1.0
                if ca < MAX_ATTR_SLOTS:
                    Z_a[idx, 1 + ca * MAX_VAL_PER_ATTR + (cv % MAX_VAL_PER_ATTR)] = 1.0
            if mlp_np is not None:
                mean_e = self._embed_batch_mlp_np(Z_a, mlp_np)
            else:
                embs = self._embed_batch_views_np(Z_a, views_np)
                mean_e = _l2_norm_np(np.mean(embs, axis=0))  # (n_vals, D)
            anchor_cache[ca] = (cvs, mean_e)

        self._np_cache = {
            "views": views_np,
            "mlp": mlp_np,
            "kcode_mean": kcode_mean,
            "view_weights": vw,
            "head": head_np,
            "davi": davi_np,
            "anchors": anchor_cache,
        }
        self._cache_ver = self._update_ver
        return self._np_cache

    @staticmethod
    def _embed_batch_mlp_np(Z: np.ndarray, mlp_np: dict[str, Any]) -> np.ndarray:
        h = np.maximum(0.0, Z @ mlp_np["sens_w1"] + mlp_np["sens_b1"])
        return _l2_norm_np(h @ mlp_np["sens_w2"] + mlp_np["sens_b2"]).astype(np.float32)

    @staticmethod
    def _embed_batch_views_np(Z: np.ndarray, views_np: list[dict[str, Any]]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for vd in views_np:
            lin = _l2_norm_np(Z @ vd["W"] + vd["b_sa"])
            if vd["kind"] != "nl":
                out.append(lin)
            else:
                h1 = np.maximum(0.0, Z @ vd["W1"] + vd["b1"])
                nl = _l2_norm_np(h1 @ vd["W2"] + vd["b2"])
                out.append(_l2_norm_np(lin + nl))
        return out

    def embed_entities_batch_np(self, Z: np.ndarray) -> np.ndarray:
        """Return mean L2-normalized entity embeddings `(N, D)` for sensory batch `Z: (N, pz)`."""
        cache = self._ensure_fast_cache()
        if Z.shape[0] == 0:
            return np.zeros((0, self.config.d), dtype=np.float32)
        Zf = Z.astype(np.float32, copy=False)
        if cache["mlp"] is not None:
            return self._embed_batch_mlp_np(Zf, cache["mlp"])
        embs = self._embed_batch_views_np(Zf, cache["views"])
        return _l2_norm_np(np.mean(embs, axis=0)).astype(np.float32)

    def predict_modes_batch(
        self,
        slot_ids: list[int] | np.ndarray,
        Z_u: np.ndarray,
        Z_v: np.ndarray,
        Z_h: np.ndarray,
        Z_ctx: np.ndarray,
        *,
        need_lcb: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched compiled applicability inference (`Views3` or `simple_mlp`): `(p_hat, p_lcb, peer_u_max)`."""
        sids = np.asarray(slot_ids, dtype=np.int64)
        n = int(len(sids))
        if n == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty
        self.stats["inference_calls"] += n
        cache = self._ensure_fast_cache()

        Zu = np.asarray(Z_u, dtype=np.float32)
        Zv = np.asarray(Z_v, dtype=np.float32)
        Zh = np.asarray(Z_h, dtype=np.float32)
        Zc = np.asarray(Z_ctx, dtype=np.float32)

        # Matched 2-layer MLP baseline path (`core_type="simple_mlp"`)
        mlp_np = cache["mlp"]
        if mlp_np is not None:
            Z_all = np.concatenate([Zu, Zv, Zh], axis=0)
            e_all = self._embed_batch_mlp_np(Z_all, mlp_np)
            eu = e_all[:n]
            ev = e_all[n : 2 * n]
            eh = e_all[2 * n :]
            op = mlp_np["op_emb"][sids]
            X = np.concatenate([eu, ev, eh, Zc, op], axis=-1)
            hid = np.maximum(0.0, X @ mlp_np["app_w1"] + mlp_np["app_b1"])
            logits = (hid @ mlp_np["app_w2"] + mlp_np["app_b2"]).squeeze(-1) + mlp_np["op_bias"][sids]
            p_hat = _sigmoid_np(logits)
            peer_u = np.zeros(n, dtype=np.float32)
            if need_lcb:
                precs = np.stack([self.slots[int(s)].laplace_prec for s in sids], axis=0)
                var = ((hid * hid) / np.maximum(precs, 1.0)).sum(axis=-1)
                p_lcb = _sigmoid_np(logits - self.config.beta_lcb * np.sqrt(np.maximum(0.0, var)))
            else:
                p_lcb = p_hat
            return p_hat.astype(np.float32), p_lcb.astype(np.float32), peer_u

        views_np = cache["views"]
        hd = cache["head"]
        vw = cache["view_weights"][sids]  # (N, 3)
        zc_proj = (1.8 * Zc) @ hd["W_c"] + hd["b_c"]  # (N, D)

        # Fuse (Zu, Zv, Zh) into a single 3N batched projection per view (3x fewer numpy dispatches!)
        Z_all = np.concatenate([Zu, Zv, Zh], axis=0)
        e_all_list = self._embed_batch_views_np(Z_all, views_np)

        view_logits = np.empty((3, n), dtype=np.float32)
        view_probs = np.empty((3, n), dtype=np.float32)
        phi_acc = np.zeros((n, 2 * self.config.h), dtype=np.float32) if need_lcb else None

        # Pre-group queries by unique slot_id ONCE before the 3-view loop so we NEVER allocate
        # or copy `vd["M_T"][sids]` (`N * 64 KB`), keeping hot `(D, K*D)` matrices in L1/L2 cache!
        K_dim = self.config.k
        D_dim = self.config.d
        if n == 1:
            single_sid: int | None = int(sids[0])
            sid_groups: list[tuple[int, np.ndarray]] | None = None
        else:
            uniq_sids, inv_idx = np.unique(sids, return_inverse=True)
            if len(uniq_sids) == 1:
                single_sid = int(uniq_sids[0])
                sid_groups = None
            else:
                single_sid = None
                sid_groups = [(int(u_sid), np.flatnonzero(inv_idx == u_i)) for u_i, u_sid in enumerate(uniq_sids)]

        for vi, vd in enumerate(views_np):
            e_cat = e_all_list[vi]
            eu = e_cat[:n]  # (N, D)
            ev = e_cat[n : 2 * n]
            eh = e_cat[2 * n :]
            eg = _l2_norm_np(ev @ hd["W_v"] + hd["b_v"] + (1.5 * eh) @ hd["W_h"] + hd["b_h"] + zc_proj)  # (N, D)
            M_Tf = vd["M_T_flat"]  # (R, D, K*D)
            b_all = vd["b"]        # (R, K)
            if single_sid is not None:
                q = (eu @ M_Tf[single_sid]).reshape(n, K_dim, D_dim)
                bs = (q * eg[:, None, :]).sum(axis=-1) + b_all[single_sid]
            else:
                assert sid_groups is not None
                bs = np.empty((n, K_dim), dtype=np.float32)
                for u_sid, g_idx in sid_groups:
                    q_g = (eu[g_idx] @ M_Tf[u_sid]).reshape(len(g_idx), K_dim, D_dim)
                    bs[g_idx] = (q_g * eg[g_idx, None, :]).sum(axis=-1) + b_all[u_sid]
            lg = _logsumexp_np(bs, axis=-1)  # (N,)
            view_logits[vi] = lg
            view_probs[vi] = _sigmoid_np(lg)
            if phi_acc is not None:
                # Pure BLAS SGEMM for Laplace features (15x faster than 3-index einsum!)
                B_ft = vd["B_flat_T"]  # (D, H*D)
                H_dim = self.config.h
                Beu = (eu @ B_ft).reshape(n, H_dim, D_dim)
                ff = (Beu * eg[:, None, :]).sum(axis=-1)  # (N, H)
                Beg = (eg @ B_ft).reshape(n, H_dim, D_dim)
                bf = (Beg * eu[:, None, :]).sum(axis=-1)  # (N, H)
                phi_acc += np.concatenate([ff, bf], axis=-1) / 3.0

        logit_mix = (vw.T * view_logits).sum(axis=0)  # (N,)
        p_hat = _sigmoid_np(logit_mix)
        peer_u = np.max(view_probs, axis=0) - np.min(view_probs, axis=0)

        if phi_acc is not None:
            precs = np.stack([self.slots[int(s)].laplace_prec for s in sids], axis=0)  # (N, 2H)
            # Variance normalized by 2*H matching kcode prior scale O(1/(2H))
            var = ((phi_acc * phi_acc) / np.maximum(precs, 1.0)).sum(axis=-1)
            p_lcb = _sigmoid_np(logit_mix - self.config.beta_lcb * np.sqrt(np.maximum(0.0, var)))
        else:
            p_lcb = p_hat
        return p_hat.astype(np.float32), p_lcb.astype(np.float32), peer_u.astype(np.float32)

    def predict_mode_applicability(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        z_ctx: np.ndarray,
        *,
        z_h: np.ndarray | None = None,
        need_lcb: bool = True,
    ) -> tuple[float, float, float]:
        zh = np.zeros(self.config.pz, dtype=np.float32) if z_h is None else z_h
        p_h, p_l, u = self.predict_modes_batch(
            [slot_id],
            z_u.reshape(1, -1),
            z_v.reshape(1, -1),
            zh.reshape(1, -1),
            z_ctx.reshape(1, -1),
            need_lcb=need_lcb,
        )
        return float(p_h[0]), float(p_l[0]), float(u[0])

    def decode_deltas_batch(self, slot_ids: list[int] | np.ndarray, Z_u: np.ndarray) -> np.ndarray:
        """Batched neural `DeltaHead(op_code, E_u)` decoding."""
        sids = np.asarray(slot_ids, dtype=np.int64)
        if len(sids) == 0:
            return np.zeros((0, self.config.delta_dim), dtype=np.float32)
        cache = self._ensure_fast_cache()
        hd = cache["head"]
        op_c = cache["kcode_mean"][sids]  # (N, 2H)
        Zu_f = np.asarray(Z_u, dtype=np.float32)
        if cache["mlp"] is not None:
            eu = self._embed_batch_mlp_np(Zu_f, cache["mlp"]).copy()
        else:
            eu_list = self._embed_batch_views_np(Zu_f, cache["views"])
            eu = np.mean(eu_list, axis=0)  # (N, D)
        # Episodic translation shifts depend strictly on the learned operator code `op_c`
        # (translation-invariant across target coordinates, preventing 1-shot overfitting to starting vertex!)
        for row_i, sid_i in enumerate(sids):
            sl_i = self.slots.get(int(sid_i))
            if sl_i is not None and sl_i.is_episodic:
                eu[row_i] = 0.0
        x = np.concatenate([op_c, eu], axis=-1)
        h = np.maximum(0.0, x @ hd["d_w1"] + hd["d_b1"])
        return (h @ hd["d_w2"] + hd["d_b2"]).astype(np.float32)

    def decode_mode_delta(self, slot_id: int, z_u: np.ndarray) -> np.ndarray:
        return self.decode_deltas_batch([slot_id], z_u.reshape(1, -1))[0]

    def decode_snap_vals_batch(
        self,
        slot_ids: list[int] | np.ndarray,
        Z_u: np.ndarray,
        raw_attr_id: int,
    ) -> list[int | None]:
        """Batched neural `SnapHead(op_code, E_u)` decoding onto canonical anchor domain."""
        sids = np.asarray(slot_ids, dtype=np.int64)
        n = int(len(sids))
        if n == 0:
            return []
        ca = self.attr_to_canon.get(int(raw_attr_id))
        if ca is None:
            return [None] * n
        cache = self._ensure_fast_cache()
        anc = cache["anchors"].get(ca)
        if anc is None:
            return [None] * n
        cvs, anc_embs = anc
        if len(cvs) == 0:
            return [None] * n
        hd = cache["head"]
        n_kc = len(cache["kcode_mean"])
        valid_mask = sids < n_kc
        if not bool(np.all(valid_mask)):
            return [
                self.decode_snap_val(int(sids[i]), Z_u[i], raw_attr_id) if valid_mask[i] else None
                for i in range(n)
            ]
        op_c = cache["kcode_mean"][sids]  # (N, 2H)
        Zu_f = np.asarray(Z_u, dtype=np.float32)
        if cache["mlp"] is not None:
            eu = self._embed_batch_mlp_np(Zu_f, cache["mlp"])
        else:
            eu_list = self._embed_batch_views_np(Zu_f, cache["views"])
            eu = np.mean(eu_list, axis=0)  # (N, D)
        x = np.concatenate([op_c, eu], axis=-1)
        h = np.maximum(0.0, x @ hd["s_w1"] + hd["s_b1"])
        snap_codes = _l2_norm_np(h @ hd["s_w2"] + hd["s_b2"])  # (N, D)
        sims = snap_codes @ anc_embs.T  # (N, n_vals)
        best_idxs = np.argmax(sims, axis=-1)
        return [self.canon_to_val.get((ca, cvs[int(bi)])) for bi in best_idxs]

    def decode_snap_val(self, slot_id: int, z_u: np.ndarray, raw_attr_id: int) -> int | None:
        """Decode discrete target value via trained `SnapHead(op_code, E_u)` snapped to anchor domain!"""
        res = self.decode_snap_vals_batch([slot_id], z_u.reshape(1, -1), raw_attr_id)
        return res[0] if res else None

    def predict_distance_batch(self, E_s: np.ndarray, E_g: np.ndarray) -> np.ndarray:
        """Batched compiled DAVI `DistanceMLP` inference."""
        cache = self._ensure_fast_cache()
        dv = cache["davi"]
        x = np.concatenate([np.asarray(E_s, dtype=np.float32), np.asarray(E_g, dtype=np.float32)], axis=-1)
        h1 = np.maximum(0.0, x @ dv["w1"] + dv["b1"])
        h2 = np.maximum(0.0, h1 @ dv["w2"] + dv["b2"])
        raw = (h2 @ dv["w3"] + dv["b3"]).squeeze(-1)
        # Stable softplus
        return np.where(raw > 20.0, raw, np.log1p(np.exp(np.clip(raw, -40.0, 20.0)))).astype(np.float32)

    def predict_distance(self, state_emb_s: np.ndarray, state_emb_g: np.ndarray) -> float:
        return float(self.predict_distance_batch(state_emb_s.reshape(1, -1), state_emb_g.reshape(1, -1))[0])

    # -------------------------------------------------------------------------
    # Relational Triple & Episodic Story Graph Ingestion / Inference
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
            g = torch.Generator().manual_seed(self.config.seed + self.core.n_ent * 131 + 17)
            z = torch.randn(self.config.pz, generator=g).numpy().astype(np.float32)
            idx = self.core.add_entity_perceptual(z)
        self.rel_ent_to_idx[e] = idx
        self.idx_to_rel_ent[idx] = e
        self._mark_dirty()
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
        self._mark_dirty()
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

    def observe_episodic_rel_graph(
        self,
        story_edges: list[tuple[int, int, int]],
        query_triples: list[tuple[int, int, int, bool]],
    ) -> None:
        """Record an isolated episodic relational story graph (zero cross-story entity collisions!)."""
        ents = sorted(
            {e for u, _r, v in story_edges for e in (u, v)}
            | {e for u, _r, v, _p in query_triples for e in (u, v)}
        )
        e2i = {e: i for i, e in enumerate(ents)}
        mapped_edges: list[tuple[int, int, int]] = []
        for u, r, v in story_edges:
            sid = self.ensure_relation_slot(r)
            mapped_edges.append((e2i[u], sid, e2i[v]))
            if not self.config.freeze_weights:
                self.slots[sid].n_pos += 1
        mapped_queries: list[tuple[int, int, int, bool]] = []
        for u, r, v, is_pos in query_triples:
            sid = self.ensure_relation_slot(r)
            mapped_queries.append((e2i[u], sid, e2i[v], bool(is_pos)))
            if not self.config.freeze_weights:
                if is_pos:
                    self.slots[sid].n_pos += 1
                else:
                    self.slots[sid].n_neg += 1
        if not self.config.freeze_weights:
            self.episodic_rel_graphs.append(
                EpisodicRelGraph(
                    n_local=len(ents),
                    edges=mapped_edges,
                    queries=mapped_queries,
                    anchor_seed=self.config.seed + len(self.episodic_rel_graphs) * 997 + 13,
                )
            )

    @staticmethod
    def _propagate_episode_embeddings_torch(
        M_all: torch.Tensor,
        edges: list[tuple[int, int, int]],
        n_local: int,
        src_idx: int,
        e_anchor: torch.Tensor,
    ) -> tuple[dict[int, torch.Tensor], list[tuple[int, int, int]]]:
        """Differentiable BFS operator propagation from `e_anchor` at `src_idx` using `M_r` / `M_r^T`."""
        adj: dict[int, list[tuple[int, int, bool]]] = {}
        for u, sid, v in edges:
            adj.setdefault(u, []).append((v, sid, True))
            adj.setdefault(v, []).append((u, sid, False))
        # M_prop[sid] = mean across K branches -> (D, D)
        M_prop = M_all.mean(dim=1)
        embs: dict[int, torch.Tensor] = {src_idx: e_anchor}
        q: deque[int] = deque([src_idx])
        while q:
            cur = q.popleft()
            ec = embs[cur]
            for nb, sid, is_fwd in adj.get(cur, ()):
                if nb in embs:
                    continue
                if is_fwd:
                    # Forward operator: e_nb = norm(M_r @ e_cur)
                    en = F.normalize(M_prop[sid] @ ec, dim=-1, eps=1e-8)
                else:
                    # Converse algebraic transpose: e_nb = norm(M_r^T @ e_cur)
                    en = F.normalize(M_prop[sid].T @ ec, dim=-1, eps=1e-8)
                embs[nb] = en
                q.append(nb)
        return embs, edges

    def score_episodic_query_neural(
        self,
        story_edges: list[tuple[int, int, int]],
        src_ent: int,
        dst_ent: int,
        candidate_raw_rels: list[int],
    ) -> dict[int, float]:
        """Score candidate relations on an unseen episode graph via `DynamicViews3Core` operator propagation!

        NEVER indexes training `E_table`! Works honestly under `freeze_weights=True` too.
        """
        ents = sorted({e for u, _r, v in story_edges for e in (u, v)} | {int(src_ent), int(dst_ent)})
        e2i = {e: i for i, e in enumerate(ents)}
        mapped_edges: list[tuple[int, int, int]] = []
        for u, raw_r, v in story_edges:
            sid = self.ensure_relation_slot(raw_r)
            mapped_edges.append((e2i[u], sid, e2i[v]))
        cand_sids = [self.ensure_relation_slot(r) for r in candidate_raw_rels]
        self.stats["inference_calls"] += len(cand_sids)

        cache = self._ensure_fast_cache()
        views_np = cache["views"]
        vw = cache["view_weights"]

        # Deterministic unit anchor vector on S^{d-1} (averaged over 2 orthogonal probes for stability)
        g = np.random.RandomState(self.config.seed + 4242)
        anchors = g.randn(2, self.config.d).astype(np.float32)
        anchors = _l2_norm_np(anchors)

        si = e2i[int(src_ent)]
        di = e2i[int(dst_ent)]
        adj: dict[int, list[tuple[int, int, bool]]] = {}
        for u, sid, v in mapped_edges:
            adj.setdefault(u, []).append((v, sid, True))
            adj.setdefault(v, []).append((u, sid, False))

        # Shortest path from si to di
        parent: dict[int, tuple[int, int, bool] | None] = {si: None}
        q: deque[int] = deque([si])
        while q and di not in parent:
            cur = q.popleft()
            for nb, sid, is_fwd in adj.get(cur, ()):
                if nb not in parent:
                    parent[nb] = (cur, sid, is_fwd)
                    q.append(nb)

        if di not in parent:
            return {r: 0.5 for r in candidate_raw_rels}

        path_steps: list[tuple[int, bool]] = []
        cur = di
        while parent[cur] is not None:
            prev, sid, is_fwd = parent[cur]  # type: ignore[misc]
            path_steps.append((sid, is_fwd))
            cur = prev
        path_steps.reverse()

        # DynamicViews3Core alone covers local <= 2-hop operator compositions; multi-hop k >= 3
        # systematic generalization requires MetaRelationEngine.saturate_episode_slate!
        if len(path_steps) > 2:
            return {r: 0.5 for r in candidate_raw_rels}

        c_arr = np.asarray(cand_sids, dtype=np.int64)
        mlp_np = cache["mlp"]
        if mlp_np is not None:
            # Standard 2-layer MLP path (`simple_mlp`): no bilinear basis B_h, no algebraic M_r^T
            lg_sum = np.zeros(len(cand_sids), dtype=np.float32)
            op_all = mlp_np["op_emb"]
            op_cand = op_all[c_arr]  # (C, op_dim)
            ob_cand = mlp_np["op_bias"][c_arr]  # (C,)
            for a_idx in range(anchors.shape[0]):
                e_src = anchors[a_idx]
                e_cur = e_src
                for sid, is_fwd in path_steps:
                    d_flag = np.array([1.0 if is_fwd else -1.0], dtype=np.float32)
                    x_st = np.concatenate([e_cur, op_all[sid], d_flag], axis=0)
                    h_st = np.maximum(0.0, x_st @ mlp_np["step_w1"] + mlp_np["step_b1"])
                    e_cur = _l2_norm_np((h_st @ mlp_np["step_w2"] + mlp_np["step_b2"]).reshape(1, -1))[0]
                n_c = len(cand_sids)
                eu_c = np.repeat(e_src[None, :], n_c, axis=0)
                ev_c = np.repeat(e_cur[None, :], n_c, axis=0)
                x_r = np.concatenate([eu_c, ev_c, op_cand], axis=-1)
                h_r = np.maximum(0.0, x_r @ mlp_np["rel_w1"] + mlp_np["rel_b1"])
                lg_sum += (h_r @ mlp_np["rel_w2"] + mlp_np["rel_b2"]).squeeze(-1) + ob_cand
            probs = _sigmoid_np(lg_sum / float(anchors.shape[0]))
            return {raw_r: float(probs[i]) for i, raw_r in enumerate(candidate_raw_rels)}

        view_logits = np.zeros((3, len(cand_sids)), dtype=np.float32)
        for vi, vd in enumerate(views_np):
            M = vd["M"]  # (R, K, D, D)
            M_prop = M.mean(axis=1)  # (R, D, D)
            b_sel = vd["b"][c_arr]   # (C, K)
            M_T_sel = vd["M_T"][c_arr]  # (C, K, D, D)
            lg_sum = np.zeros(len(cand_sids), dtype=np.float32)
            for a_idx in range(anchors.shape[0]):
                e_src = anchors[a_idx]
                e_cur = e_src
                for sid, is_fwd in path_steps:
                    if is_fwd:
                        e_cur = _l2_norm_np(M_prop[sid] @ e_cur)
                    else:
                        e_cur = _l2_norm_np(M_prop[sid].T @ e_cur)
                # Score (e_src, c_arr, e_cur)
                qv = np.einsum("j,ckjd->ckd", e_src, M_T_sel)
                bs = np.einsum("ckd,d->ck", qv, e_cur) + b_sel
                lg_sum += _logsumexp_np(bs, axis=-1)
            view_logits[vi] = lg_sum / float(anchors.shape[0])

        w_sel = vw[c_arr]  # (C, 3)
        mix = np.sum(w_sel.T * view_logits, axis=0)
        probs = _sigmoid_np(mix)
        return {raw_r: float(probs[i]) for i, raw_r in enumerate(candidate_raw_rels)}

    def score_episodic_2hop_neural(
        self,
        step1: tuple[int, bool],
        step2: tuple[int, bool],
        rel_slots: list[int],
    ) -> np.ndarray:
        """Evaluate trained operator 2-hop composition `(step1 ; step2) -> rel_slots` on probe vectors."""
        cache = self._ensure_fast_cache()
        r_arr = np.asarray(rel_slots, dtype=np.int64)
        rng_np = np.random.RandomState(self.config.seed + 4242)
        probes = _l2_norm_np(rng_np.randn(4, self.config.d).astype(np.float32))
        s1, f1 = step1
        s2, f2 = step2
        mlp_np = cache["mlp"]
        if mlp_np is not None:
            op_all = mlp_np["op_emb"]
            e1_l, e2_l = [], []
            for sid, is_f, inp in ((s1, f1, probes),):
                d_col = np.full((inp.shape[0], 1), 1.0 if is_f else -1.0, dtype=np.float32)
                op_r = np.repeat(op_all[sid][None, :], inp.shape[0], axis=0)
                h1 = np.maximum(0.0, np.concatenate([inp, op_r, d_col], axis=-1) @ mlp_np["step_w1"] + mlp_np["step_b1"])
                e1 = _l2_norm_np(h1 @ mlp_np["step_w2"] + mlp_np["step_b2"])
            d_col2 = np.full((e1.shape[0], 1), 1.0 if f2 else -1.0, dtype=np.float32)
            op_r2 = np.repeat(op_all[s2][None, :], e1.shape[0], axis=0)
            h2 = np.maximum(0.0, np.concatenate([e1, op_r2, d_col2], axis=-1) @ mlp_np["step_w1"] + mlp_np["step_b1"])
            e2 = _l2_norm_np(h2 @ mlp_np["step_w2"] + mlp_np["step_b2"])
            n_b = probes.shape[0]
            n_c = len(rel_slots)
            eu_c = np.repeat(probes[:, None, :], n_c, axis=1).reshape(n_b * n_c, self.config.d)
            ev_c = np.repeat(e2[:, None, :], n_c, axis=1).reshape(n_b * n_c, self.config.d)
            op_c = np.repeat(op_all[r_arr][None, :, :], n_b, axis=0).reshape(n_b * n_c, op_all.shape[1])
            hr = np.maximum(0.0, np.concatenate([eu_c, ev_c, op_c], axis=-1) @ mlp_np["rel_w1"] + mlp_np["rel_b1"])
            lgs = ((hr @ mlp_np["rel_w2"] + mlp_np["rel_b2"]).reshape(n_b, n_c) + mlp_np["op_bias"][r_arr][None, :]).mean(axis=0)
            return _sigmoid_np(lgs)

        views_np = cache["views"]
        vw = cache["view_weights"]
        v_lgs = np.zeros((3, len(rel_slots)), dtype=np.float32)
        for vi, vd in enumerate(views_np):
            M_prop = vd["M"].mean(axis=1)  # (R, D, D)
            M_T_sel = vd["M_T"][r_arr]
            b_sel = vd["b"][r_arr]
            e1 = _l2_norm_np(probes @ (M_prop[s1].T if f1 else M_prop[s1]))
            e2 = _l2_norm_np(e1 @ (M_prop[s2].T if f2 else M_prop[s2]))
            q = np.einsum("bj,ckjd->bckd", probes, M_T_sel)
            bs = np.einsum("bckd,bd->bck", q, e2) + b_sel[None, :, :]
            v_lgs[vi] = _logsumexp_np(bs, axis=-1).mean(axis=0)
        mix = np.sum(vw[r_arr].T * v_lgs, axis=0)
        return _sigmoid_np(mix)

    def _pair_basis_features(self, view_idx: int, e_u: torch.Tensor, e_v: torch.Tensor) -> torch.Tensor:
        B = self.core.views[view_idx].B.detach()
        Be_u = torch.einsum("hij,j->hi", B, e_u)
        f_feat = torch.einsum("hi,i->h", Be_u, e_v)
        Be_v = torch.einsum("hij,j->hi", B, e_v)
        b_feat = torch.einsum("hi,i->h", Be_v, e_u)
        return torch.cat([f_feat, b_feat], dim=0)

    def _online_update_views3_pair(self, slot_id: int, u_idx: int, v_idx: int, label: float) -> None:
        if self.config.freeze_weights:
            return
        lr = self.config.online_lr
        if self.config.core_type == "simple_mlp":
            E = F.normalize(self.core.E_table.detach(), dim=-1, eps=1e-8)
            eu = E[u_idx : u_idx + 1]
            ev = E[v_idx : v_idx + 1]
            sids = torch.tensor([slot_id], dtype=torch.long)
            hid, lg = self.core.forward_rel_hidden_and_logit(eu, ev, sids)
            loss = F.binary_cross_entropy_with_logits(lg, torch.tensor([float(label)], dtype=torch.float32))
            grads = torch.autograd.grad(loss, [self.core.op_emb, self.core.op_bias, self.core.rel_fc2.weight, self.core.rel_fc2.bias])
            with torch.no_grad():
                self.core.op_emb.data[slot_id] -= lr * grads[0][slot_id].clamp(-2.0, 2.0)
                self.core.op_bias.data[slot_id] -= lr * grads[1][slot_id].clamp(-2.0, 2.0)
                self.core.rel_fc2.weight.data -= (lr * 0.15) * grads[2].clamp(-2.0, 2.0)
                self.core.rel_fc2.bias.data -= (lr * 0.15) * grads[3].clamp(-2.0, 2.0)
                prob = float(torch.sigmoid(lg[0]).item())
                h_np = hid[0].detach().numpy()
            sl = self.slots[slot_id]
            sl.laplace_prec += float(prob * (1.0 - prob)) * (h_np * h_np)
            self.core.rel_obs_count[slot_id] = max(self.core.rel_obs_count[slot_id], sl.n_pos + sl.n_neg)
            self._mark_dirty()
            self.stats["online_updates"] += 1
            return
        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        p_acc = 0.0
        with torch.no_grad():
            for vi, v in enumerate(self.core.views):
                E = v.E
                e_u = E[u_idx]
                e_v = E[v_idx]
                phi = self._pair_basis_features(vi, e_u, e_v)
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
        sl = self.slots[slot_id]
        sl.laplace_prec += float(p_acc * (1.0 - p_acc)) * (phi_acc * phi_acc)
        self.core.rel_obs_count[slot_id] = max(self.core.rel_obs_count[slot_id], sl.n_pos + sl.n_neg)
        self._mark_dirty()
        self.stats["online_updates"] += 1

    def score_rel_pair(self, rel_raw: int, subj_raw: int, obj_raw: int) -> tuple[float, float, float]:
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
        self.core.ensure_compiled()
        if self.config.core_type == "simple_mlp":
            with torch.no_grad():
                E = F.normalize(self.core.E_table, dim=-1, eps=1e-8)
                sids = torch.tensor([slot_id], dtype=torch.long)
                hid, lg = self.core.forward_rel_hidden_and_logit(E[u_idx : u_idx + 1], E[v_idx : v_idx + 1], sids)
                logit_mix = float(lg[0].item())
                h_np = hid[0].numpy()
            p_hat = _sigmoid(logit_mix)
            sl = self.slots[slot_id]
            var = float(np.sum((h_np * h_np) / np.maximum(sl.laplace_prec, 1e-4)))
            p_lcb = _sigmoid(logit_mix - self.config.beta_lcb * math.sqrt(max(0.0, var)))
            return p_hat, p_lcb, 0.0
        view_probs: list[float] = []
        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        with torch.no_grad():
            for vi, (E, M, b) in enumerate(self.core._compiled):
                eu = E[u_idx]
                ev = E[v_idx]
                q = torch.matmul(eu, M[slot_id].transpose(-1, -2))
                bs = torch.matmul(q, ev) + b[slot_id]
                lg = float(torch.logsumexp(bs, dim=0).item())
                view_probs.append(_sigmoid(lg))
                phi_acc += self._pair_basis_features(vi, eu, ev).numpy() / 3.0
        logit_mix = self.core.score_pair(slot_id, u_idx, v_idx)
        p_hat = _sigmoid(logit_mix)
        sl = self.slots[slot_id]
        var = float(np.sum((phi_acc * phi_acc) / np.maximum(sl.laplace_prec, 1e-4)))
        p_lcb = _sigmoid(logit_mix - self.config.beta_lcb * math.sqrt(max(0.0, var)))
        peer_u_max = float(max(view_probs) - min(view_probs))
        return p_hat, p_lcb, peer_u_max

    def truth_slate(self, slot_id: int, ent_indices: list[int], *, tau: float = 0.55) -> np.ndarray:
        m = len(ent_indices)
        if m == 0 or slot_id < 0 or slot_id >= self.core.n_rel:
            return np.zeros((m, m), dtype=bool)
        lgs = self.core.pair_logits(slot_id, ent_indices).numpy()
        idx_arr = np.asarray(ent_indices, dtype=np.int64)
        sub = lgs[:, idx_arr]
        probs = 1.0 / (1.0 + np.exp(-np.clip(sub, -30.0, 30.0)))
        return probs >= tau

    # -------------------------------------------------------------------------
    # Interactive Entity & Context Encoding (Zero %2 Collisions + Push Context)
    # -------------------------------------------------------------------------

    def encode_entity_features(self, slot: SlotState, eid: int) -> np.ndarray:
        """Canonical scrambler-invariant perceptual vector z_i in R^{48}."""
        z = np.zeros(self.config.pz, dtype=np.float32)
        if eid not in slot.alive or slot.alive[eid] < 0.5:
            return z
        z[0] = 1.0
        # 4 canonical attrs x 8 canonical values = slots 1..32 (ZERO %2 collisions!)
        dd = slot.disc.get(eid, {})
        for raw_a, raw_v in dd.items():
            ca = self.canon_attr(raw_a)
            cv = self.canon_val(ca, raw_v)
            if ca < MAX_ATTR_SLOTS:
                z[1 + ca * MAX_VAL_PER_ATTR + (cv % MAX_VAL_PER_ATTR)] = 1.0
        # Structural indicators (slots 33..38)
        z[33] = 1.0 if eid in slot.focal_entities else 0.0
        has_coord = any(slot.pres.get(eid, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
        z[34] = 1.0 if has_coord else 0.0
        out_cnt = sum(1 for s, _r, _d in slot.edges if s == eid)
        in_cnt = sum(1 for _s, _r, d in slot.edges if d == eid)
        z[35] = min(1.0, out_cnt / 4.0)
        z[36] = min(1.0, in_cnt / 4.0)
        z[37] = min(1.0, len(dd) / 4.0)
        if slot.focal_entities:
            f0 = slot.focal_entities[0]
            z[38] = 1.0 if any(s == f0 and d == eid for s, _r, d in slot.edges) else 0.0
        # Highest-dimensional non-coord continuous fiber (handles multi-fiber stones cleanly!)
        non_coord_fids = [f for f in slot.z_mean.get(eid, {}) if f not in slot.coord_fibers]
        if non_coord_fids:
            best_fid = max(non_coord_fids, key=lambda f: len(slot.z_mean[eid][f]))
            vec = slot.z_mean[eid][best_fid]
            for j in range(min(4, len(vec))):
                z[39 + 2 * j] = float(np.tanh(vec[j]))
                z[39 + 2 * j + 1] = 1.0 if vec[j] >= 0.0 else -1.0
            z[47] = float(np.tanh(float(np.linalg.norm(vec)) / 3.0))
        return z

    def embed_entity_live(self, z: np.ndarray) -> list[torch.Tensor]:
        zt = torch.as_tensor(z, dtype=torch.float32).reshape(1, self.config.pz)
        with torch.no_grad():
            if self.config.core_type == "simple_mlp":
                return [self.core.embed_sensory(zt).squeeze(0)]
            return [v.sensory_adapter(zt).squeeze(0) for v in self.core.views]

    def embed_state_summary(
        self,
        slot: SlotState,
        *,
        override_coord: tuple[float, ...] | None = None,
        target_entity: int | None = None,
    ) -> np.ndarray:
        """Mean normalized Views3 embedding of focal/target entity + smooth coord modulation for DAVI."""
        if not slot.entities:
            return np.zeros(self.config.d, dtype=np.float32)
        focus = (
            (target_entity,)
            if target_entity is not None and target_entity in slot.alive
            else (slot.focal_entities if slot.focal_entities else slot.entities[:4])
        )
        Z = np.stack([self.encode_entity_features(slot, eid) for eid in focus], axis=0)
        embs = self.embed_entities_batch_np(Z)
        acc = np.sum(embs, axis=0).astype(np.float32)
        if focus and slot.coord_fibers:
            cf = slot.coord_fibers[0]
            vec = (
                np.asarray(override_coord, dtype=np.float64)
                if override_coord is not None
                else slot.z_mean.get(focus[0], {}).get(cf)
            )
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
        info: dict[str, Any] = {
            "focal_loc": None,
            "target_loc": None,
            "same_loc": 0.0,
            "linked_loc_target": 0.0,
            "held_ents": [],
            "holds_target": 0.0,
            "front_ent": None,
            "behind_front_occ": 0.0,
            "behind_front_in_bounds": 1.0,
            "same_attr_held_target": [0.0] * 6,
        }
        focal_out: dict[int, list[int]] = {}
        for s, r, d in slot.edges:
            if s == focal:
                focal_out.setdefault(r, []).append(d)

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
            for r, dsts in focal_out.items():
                for loc_node in dsts:
                    for s2, _r2, d2 in slot.edges:
                        if s2 == loc_node and d2 == target:
                            info["linked_loc_target"] = 1.0
                            info["focal_loc"] = loc_node
                            break

        in_deg: dict[int, int] = {}
        for _s, _r, d in slot.edges:
            in_deg[d] = in_deg.get(d, 0) + 1
        f_has_c = any(slot.pres.get(focal, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
        for r, dsts in focal_out.items():
            for d in dsts:
                d_has_c = any(slot.pres.get(d, {}).get(cf, 0.0) > 0.5 for cf in slot.coord_fibers)
                if (f_has_c and not d_has_c) or (not slot.coord_fibers and in_deg.get(d, 0) <= 1):
                    info["held_ents"].append(d)

        if slot.coord_fibers and focal in slot.z_mean and slot.coord_fibers[0] in slot.z_mean[focal]:
            cf = slot.coord_fibers[0]
            fpos = slot.z_mean[focal][cf]
            r_sq = slot.sigma_obs_sq.get(cf, 0.0)
            tol = min(0.65, max(0.30, 3.8 * math.sqrt(max(0.0, r_sq))))
            eff_delta = expected_delta
            if eff_delta is None and target is None:
                eff_delta = self._infer_focal_facing_delta(slot, focal, cf)
            if eff_delta is not None and len(eff_delta) == len(fpos):
                dest = fpos + eff_delta
                tol_sq = tol * tol
                front_ep = None
                for e in slot.entities:
                    if e == focal:
                        continue
                    ep = slot.z_mean.get(e, {}).get(cf)
                    if ep is not None and len(ep) == len(dest):
                        diff = ep - dest
                        if float(diff[0] * diff[0] + diff[1] * diff[1]) <= tol_sq if len(diff) == 2 else float(np.dot(diff, diff)) <= tol_sq:
                            info["front_ent"] = e
                            front_ep = ep
                            break
                behind = (front_ep + eff_delta) if front_ep is not None else (fpos + 2.0 * eff_delta)
                for e in slot.entities:
                    if e == focal or e == info["front_ent"]:
                        continue
                    ep = slot.z_mean.get(e, {}).get(cf)
                    if ep is not None and len(ep) == len(behind):
                        diff = ep - behind
                        if float(diff[0] * diff[0] + diff[1] * diff[1]) <= tol_sq if len(diff) == 2 else float(np.dot(diff, diff)) <= tol_sq:
                            info["behind_front_occ"] = 1.0
                            break
            elif target is None:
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

        cmp_ent = target if (target is not None and target != focal) else info["front_ent"]
        if cmp_ent is not None and info["held_ents"]:
            cd = slot.disc.get(cmp_ent, {})
            for h_ent in info["held_ents"]:
                hd = slot.disc.get(h_ent, {})
                for raw_a, val_t in cd.items():
                    if raw_a in hd and hd[raw_a] == val_t:
                        ca = self.canon_attr(raw_a)
                        if ca < 6:
                            info["same_attr_held_target"][ca] = 1.0

        return info

    def _infer_focal_facing_delta(self, slot: SlotState, focal: int, cf: int) -> np.ndarray | None:
        """Infer focal's current facing displacement from trained single-move translation modes."""
        fc = slot._facing_cache
        if fc is not None and fc[0] == self._update_ver and fc[1] == focal and fc[2] == cf:
            return fc[3]
        dsig = tuple(sorted(slot.disc.get(focal, {}).items()))
        held_now = [d for s, _r, d in slot.edges if s == focal and slot.pres.get(d, {}).get(cf, 0.0) < 0.5]
        ck = (self._update_ver, dsig + ((-1, 1 if held_now else 0),))
        if ck in self._facing_delta_cache:
            res_c = self._facing_delta_cache[ck]
            slot._facing_cache = (self._update_ver, focal, cf, res_c)
            return res_c
        if len(self._facing_delta_cache) > 64:
            self._facing_delta_cache.clear()
        trans_acts: list[int] = []
        for act in slot.raw_state.available_actions:
            if act.args:
                continue
            ca = self.act_to_canon.get(act.act_id)
            if ca is None:
                continue
            sids = self.act_canon_to_slots.get(ca, ())
            if any(
                self.slots[s].effect_kind == "translation"
                and self.slots[s].fiber_id == cf
                and self.slots[s].n_pos >= 1
                for s in sids
            ):
                trans_acts.append(ca)
        if len(trans_acts) != 1:
            self._facing_delta_cache[ck] = None
            slot._facing_cache = (self._update_ver, focal, cf, None)
            return None

        cand_sids = [
            sid
            for sid in self.act_canon_to_slots.get(trans_acts[0], ())
            if self.slots[sid].effect_kind == "translation"
            and self.slots[sid].fiber_id == cf
            and self.slots[sid].n_pos >= 1
            and len(self.slots[sid].translation_roles) <= 1
        ]
        if not cand_sids:
            self._facing_delta_cache[ck] = None
            slot._facing_cache = (self._update_ver, focal, cf, None)
            return None
        z_u = self.encode_entity_features(slot, focal)
        z_zero = np.zeros(self.config.pz, dtype=np.float32)
        z_h = self.encode_entity_features(slot, held_now[0]) if held_now else z_zero
        z_ctx0 = np.zeros(self.config.ctx_dim, dtype=np.float32)
        if held_now:
            z_ctx0[3] = 1.0
            z_ctx0[4] = min(1.0, len(held_now) / 2.0)
        n = len(cand_sids)
        p_hats, _, _ = self.predict_modes_batch(
            cand_sids,
            np.repeat(z_u[None, :], n, axis=0),
            np.zeros((n, self.config.pz), dtype=np.float32),
            np.repeat(z_h[None, :], n, axis=0),
            np.repeat(z_ctx0[None, :], n, axis=0),
            need_lcb=False,
        )
        best_i = int(np.argmax(p_hats))
        if float(p_hats[best_i]) < 0.40:
            self._facing_delta_cache[ck] = None
            slot._facing_cache = (self._update_ver, focal, cf, None)
            return None
        dim = len(slot.z_mean[focal][cf])
        d_pred = self.decode_mode_delta(cand_sids[best_i], z_u)[:dim]
        if float(np.linalg.norm(d_pred)) < 0.3:
            self._facing_delta_cache[ck] = None
            slot._facing_cache = (self._update_ver, focal, cf, None)
            return None
        res = np.round(d_pred).astype(np.float64)
        self._facing_delta_cache[ck] = res
        slot._facing_cache = (self._update_ver, focal, cf, res)
        return res

    def encode_action_context(
        self,
        slot: SlotState,
        action: ActionCall,
        *,
        expected_delta: np.ndarray | None = None,
        v_override: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build `(z_u, z_v, z_h, z_ctx)` strictly from canonical features (zero %2 collisions)."""
        focal = slot.focal_entities[0] if slot.focal_entities else (
            action.args[0] if action.args else (slot.entities[0] if slot.entities else -1)
        )
        target = action.args[0] if action.args else None
        if target == focal and len(action.args) > 1:
            target = action.args[1]

        info = self._find_colocated_and_adjacent(slot, focal, target, expected_delta=expected_delta)
        if v_override is not None and v_override != focal and v_override in slot.alive and target is None:
            info["front_ent"] = v_override
            if info["held_ents"]:
                cd = slot.disc.get(v_override, {})
                info["same_attr_held_target"] = [0.0] * 6
                for h_ent in info["held_ents"]:
                    hd = slot.disc.get(h_ent, {})
                    for raw_a, val_t in cd.items():
                        if raw_a in hd and hd[raw_a] == val_t:
                            ca = self.canon_attr(raw_a)
                            if ca < 6:
                                info["same_attr_held_target"][ca] = 1.0

        z_u = self.encode_entity_features(slot, focal) if focal in slot.alive else np.zeros(self.config.pz, dtype=np.float32)
        v_ent = target if (target is not None and target in slot.alive) else info["front_ent"]
        z_v = self.encode_entity_features(slot, v_ent) if (v_ent is not None and v_ent in slot.alive) else np.zeros(self.config.pz, dtype=np.float32)
        h_ent = info["held_ents"][0] if info["held_ents"] else None
        z_h = self.encode_entity_features(slot, h_ent) if (h_ent is not None and h_ent in slot.alive) else np.zeros(self.config.pz, dtype=np.float32)

        z_ctx = np.zeros(self.config.ctx_dim, dtype=np.float32)
        z_ctx[0] = float(info["same_loc"])
        z_ctx[1] = float(info["linked_loc_target"])
        z_ctx[2] = float(info["holds_target"])
        z_ctx[3] = 1.0 if info["held_ents"] else 0.0
        z_ctx[4] = min(1.0, len(info["held_ents"]) / 2.0)
        z_ctx[5] = 1.0 if info["front_ent"] is not None else 0.0
        z_ctx[6] = float(info["behind_front_occ"])
        z_ctx[7] = float(info["behind_front_in_bounds"])
        z_ctx[8] = 1.0 if len(action.args) >= 1 else 0.0
        z_ctx[9] = 1.0 if len(action.args) >= 2 else 0.0
        for i in range(6):
            z_ctx[10 + i] = float(info["same_attr_held_target"][i])

        if target is not None:
            for s, r, d in slot.edges:
                if s == focal and d == target:
                    cr = self.canon_rel(r)
                    if cr < 8:
                        z_ctx[16 + cr] = 1.0

        # Co-located blocker entity features at focal_loc (graph worlds): 4 attrs x 4 vals (slots 24..39)
        if info["focal_loc"] is not None:
            floc = info["focal_loc"]
            for s, _r, d in slot.edges:
                if d == floc and s != focal and s != target:
                    dd = slot.disc.get(s, {})
                    for raw_a, raw_v in dd.items():
                        ca = self.canon_attr(raw_a)
                        cv = self.canon_val(ca, raw_v)
                        if ca < 4:
                            z_ctx[24 + ca * 4 + (cv % 4)] = 1.0

        # Modifier / 2nd argument attributes (slots 40..47) when len(action.args) >= 2
        if len(action.args) >= 2 and action.args[1] in slot.alive:
            md = slot.disc.get(action.args[1], {})
            for raw_a, raw_v in md.items():
                ca = self.canon_attr(raw_a)
                cv = self.canon_val(ca, raw_v)
                z_ctx[40 + ((ca * 3 + cv) % 8)] = 1.0

        return z_u, z_v, z_h, z_ctx

    # -------------------------------------------------------------------------
    # Compound Multi-Entity Transition Effect Inference & Online Fast Update
    # -------------------------------------------------------------------------

    def _infer_effect_descriptor(
        self,
        prev_slot: SlotState,
        next_slot: SlotState,
        action: ActionCall,
        obs_delta: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract general compound multi-entity effect descriptor."""
        focal = prev_slot.focal_entities[0] if prev_slot.focal_entities else (
            action.args[0] if action.args else -1
        )
        obs_cont = obs_delta["cont"]
        obs_disc = obs_delta["disc"]
        obs_struct = obs_delta["struct"]

        # Precompute held entities in prev_slot for role identification
        in_deg: dict[int, int] = {}
        for _s, _r, _d in prev_slot.edges:
            in_deg[_d] = in_deg.get(_d, 0) + 1
        f_nodes = sorted(((in_deg.get(d, 0), d) for s, _r, d in prev_slot.edges if s == focal), reverse=True)
        focal_loc = f_nodes[0][1] if (f_nodes and not prev_slot.coord_fibers) else None
        f_has_c = any(prev_slot.pres.get(focal, {}).get(cf, 0.0) > 0.5 for cf in prev_slot.coord_fibers)
        held_prev = {
            d
            for s, _r, d in prev_slot.edges
            if s == focal
            and (
                (f_has_c and not any(prev_slot.pres.get(d, {}).get(cf, 0.0) > 0.5 for cf in prev_slot.coord_fibers))
                or (not prev_slot.coord_fibers and in_deg.get(d, 0) <= 1)
            )
        }
        arg0 = action.args[0] if action.args else None
        arg1 = action.args[1] if len(action.args) >= 2 else None

        def role_of(eid: int) -> str:
            if eid == focal:
                return "focal"
            if arg0 is not None and eid == arg0:
                return "arg0"
            if arg1 is not None and eid == arg1:
                return "arg1"
            if eid in held_prev:
                return "held"
            if focal_loc is not None and eid == focal_loc:
                return "focal_loc"
            return "adj_front"

        add_rels = tuple(sorted({val[1] for k, val in obs_struct if k == "edge_add"}))
        del_rels = tuple(sorted({val[1] for k, val in obs_struct if k == "edge_del"}))
        add_eps = tuple(sorted({(role_of(val[0]), val[1], role_of(val[2])) for k, val in obs_struct if k == "edge_add"}))
        del_eps = tuple(sorted({(role_of(val[0]), val[1]) for k, val in obs_struct if k == "edge_del"}))
        pres_del = any(k == "pres_del" for k, _ in obs_struct)
        pres_add = any(k == "pres_add" for k, _ in obs_struct)
        alive_del_roles = tuple(sorted({role_of(val) for k, val in obs_struct if k == "alive_del"}))
        consumes_arg = bool(alive_del_roles)

        # 1. Continuous translation(s) — capture ALL moving entities (including co-pushed adj_front!)
        # Under observation noise on coord_fibers, ignore sub-grid jitter (< 0.60) so noisy noops
        # never spawn phantom translation slots on non-move actions!
        relevant_cont = [
            item for item in obs_cont
            if (item[0] == focal or (action.args and item[0] in action.args))
            and not (
                prev_slot.coord_fibers
                and item[1] in prev_slot.coord_fibers
                and self.filter.sigma_obs_sq.get(item[1], 0.0) > 1e-4
                and float(np.linalg.norm(item[2])) < 0.60
            )
        ]
        if relevant_cont and not (obs_disc and any(e == focal for e, _a, _o, _n in obs_disc)):
            primary = max(relevant_cont, key=lambda it: float(np.linalg.norm(it[2])))
            e_prim, fid, delta, _ = primary
            prim_role = "focal" if e_prim == focal else ("arg0" if (arg0 is not None and e_prim == arg0) else "focal")

            # For 0-arg focal spatial translations on coord_fibers, an entity vanishing at the
            # destination cell (e.g. open door or goal tile occluded under the agent) is cell
            # occlusion, NOT argument consumption!
            is_zero_arg_spatial_move = (
                e_prim == focal
                and not action.args
                and bool(prev_slot.coord_fibers)
                and fid in prev_slot.coord_fibers
            )
            trans_alive_del_roles = () if is_zero_arg_spatial_move else alive_del_roles
            trans_consumes_arg = False if is_zero_arg_spatial_move else consumes_arg

            # Detect any co-moving non-focal entity on the same fiber (e.g. pushed box!).
            # On coord_fibers, require BOTH spatial front-alignment AND consistent displacement
            # so Gaussian noise on distant walls never spawns phantom `trans_multi` slots!
            trans_roles: list[tuple[str, int]] = [(prim_role, fid)]
            seen_moved = {e_prim}
            r_sq_f = self.filter.sigma_obs_sq.get(fid, 0.0)
            push_disp_tol = max(0.45, 2.5 * math.sqrt(max(0.0, 2.0 * r_sq_f)))
            f_prev_c = (
                prev_slot.z_mean.get(focal, {}).get(fid)
                if (e_prim == focal and prev_slot.coord_fibers and fid in prev_slot.coord_fibers)
                else None
            )
            dest_p = (f_prev_c + delta) if f_prev_c is not None else None
            d_norm_sq = float(np.dot(delta, delta))
            for e_other, fid_o, d_o, _ in obs_cont:
                if e_other == e_prim or fid_o != fid or float(np.linalg.norm(d_o)) <= 0.25:
                    continue
                if dest_p is not None:
                    p0_o = prev_slot.z_mean.get(e_other, {}).get(fid)
                    if p0_o is None or len(p0_o) != len(dest_p):
                        continue
                    if float(np.linalg.norm(p0_o - dest_p)) > 0.65:
                        continue
                    if float(np.linalg.norm(d_o - delta)) > push_disp_tol:
                        continue
                    if d_norm_sq > 1e-6 and float(np.dot(d_o, delta)) < 0.45 * d_norm_sq:
                        continue
                trans_roles.append((role_of(e_other), fid_o))
                seen_moved.add(e_other)
            # Noisy co-motion check: if focal moved onto an entity's cell and that entity displaced in the same direction
            if dest_p is not None and d_norm_sq > 1e-6:
                for e_o in prev_slot.entities:
                    if e_o in seen_moved or e_o not in next_slot.z_mean:
                        continue
                    p0 = prev_slot.z_mean.get(e_o, {}).get(fid)
                    p1 = next_slot.z_mean.get(e_o, {}).get(fid)
                    if p0 is not None and p1 is not None and len(p0) == len(dest_p):
                        d_eo = p1 - p0
                        if (
                            float(np.linalg.norm(p0 - dest_p)) <= 0.60
                            and float(np.linalg.norm(d_eo - delta)) <= push_disp_tol
                            and float(np.dot(d_eo, delta)) >= 0.45 * d_norm_sq
                        ):
                            trans_roles.append((role_of(e_o), fid))
                            seen_moved.add(e_o)
            trans_roles_t = tuple(sorted(set(trans_roles)))
            is_multi_cont = len(trans_roles_t) >= 2

            # Modifier-conditioned episodic shift (e.g. 2-arg token/potion consumption)
            if len(action.args) >= 2 and trans_consumes_arg:
                t_ent = action.args[1]
                t_sig = self.entity_disc_sig(prev_slot, t_ent)
                return {
                    "kind": "translation",
                    "fiber_id": fid,
                    "delta": delta.astype(np.float32),
                    "translation_roles": trans_roles_t,
                    "consumes_arg": trans_consumes_arg,
                    "alive_del_roles": trans_alive_del_roles,
                    "target_role": prim_role,
                    "token_sig": t_sig,
                    "is_episodic": True,
                    "sig": ("trans_tok", self.canon_fiber(fid), prim_role, t_sig),
                }

            ca = self.canon_act(action.act_id)
            dn = float(np.linalg.norm(delta))
            for existing_sid in self.act_canon_to_slots.get(ca, ()):
                esl = self.slots[existing_sid]
                if (
                    esl.effect_kind == "translation"
                    and esl.fiber_id == fid
                    and esl.target_role == prim_role
                    and esl.translation_roles == trans_roles_t
                ):
                    em = esl.theta_mean[: len(delta)]
                    en = float(np.linalg.norm(em))
                    if en > 0.2 and dn > 0.2:
                        cos = float(np.dot(delta, em) / (dn * en))
                        if cos >= 0.80 and 0.5 <= (dn / en) <= 2.0:
                            return {
                                "kind": "translation",
                                "fiber_id": fid,
                                "delta": delta.astype(np.float32),
                                "translation_roles": trans_roles_t,
                                "consumes_arg": trans_consumes_arg,
                                "alive_del_roles": trans_alive_del_roles,
                                "target_role": prim_role,
                                "sig": esl.raw_key[2],
                            }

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
                "translation_roles": trans_roles_t,
                "consumes_arg": trans_consumes_arg,
                "alive_del_roles": trans_alive_del_roles,
                "target_role": prim_role,
                "sig": ("trans_multi" if is_multi_cont else "trans", self.canon_fiber(fid), trans_roles_t, trans_consumes_arg, sig_vec),
            }

        # 2. Discrete attribute overwrite — RETAINS simultaneous edge_del / alive_del (compound craft!)
        if obs_disc:
            e, ak, _old, new_v = obs_disc[0]
            role = "focal" if e == focal else ("arg0" if (arg0 is not None and e == arg0) else "adj_front")
            ca = self.canon_attr(ak)
            cv = self.canon_val(ca, int(new_v)) if new_v is not None else -1
            c_del = tuple(self.canon_rel(r) for r in del_rels)
            c_add = tuple(self.canon_rel(r) for r in add_rels)
            return {
                "kind": "disc_overwrite",
                "attr_id": ak,
                "canon_attr": ca,
                "canon_val": cv,
                "target_val": new_v,
                "target_role": role,
                "add_rels": add_rels,
                "del_rels": del_rels,
                "add_endpoints": add_eps,
                "del_endpoints": del_eps,
                "pres_del": pres_del,
                "pres_add": pres_add,
                "consumes_arg": consumes_arg,
                "alive_del_roles": alive_del_roles,
                "sig": ("disc", ca, cv, role, c_add, c_del, alive_del_roles),
            }

        # 3. Structural edge/presence/consumption change
        if obs_struct:
            # Unify cell-indexed entity re-indexing on 0-arg spatial drop:
            # deleting a held item (`del_rels` + `alive_del` of held) while spawning an identical-disc
            # spatial entity (`alive_add` with `pres > 0.5`) is the same `pres_add` drop operator!
            eff_pres_add = pres_add
            eff_alive_del_roles = alive_del_roles
            eff_consumes_arg = consumes_arg
            if (
                not action.args
                and prev_slot.coord_fibers
                and del_rels
                and not add_rels
                and "held" in alive_del_roles
            ):
                cf0 = prev_slot.coord_fibers[0]
                del_held_sigs = {
                    self.entity_disc_sig(prev_slot, val)
                    for k, val in obs_struct
                    if k == "alive_del" and val in held_prev
                }
                add_spatial_sigs = {
                    self.entity_disc_sig(next_slot, val)
                    for k, val in obs_struct
                    if k == "alive_add" and next_slot.pres.get(val, {}).get(cf0, 0.0) > 0.5
                }
                if del_held_sigs and (del_held_sigs & add_spatial_sigs):
                    eff_pres_add = True
                    eff_alive_del_roles = tuple(r for r in alive_del_roles if r != "held")
                    eff_consumes_arg = bool(eff_alive_del_roles)
            c_add = tuple(self.canon_rel(r) for r in add_rels)
            c_del = tuple(self.canon_rel(r) for r in del_rels)
            return {
                "kind": "struct_edge",
                "add_rels": add_rels,
                "del_rels": del_rels,
                "add_endpoints": add_eps,
                "del_endpoints": del_eps,
                "pres_del": pres_del,
                "pres_add": eff_pres_add,
                "consumes_arg": eff_consumes_arg,
                "alive_del_roles": eff_alive_del_roles,
                "sig": ("struct", c_add, c_del, pres_del, eff_pres_add, eff_alive_del_roles),
            }

        return {"kind": "noop", "sig": ("noop",)}

    def _allocate_action_mode(self, canon_act: int, eff: dict[str, Any]) -> int:
        rk = ("act", canon_act, eff["sig"])
        if rk in self.raw_key_to_slot:
            return self.raw_key_to_slot[rk]
        # Merge noisy/jittered translation deltas within max(0.65, 3.8 * sqrt(2 * sigma_obs_sq))
        # of an existing slot's mean instead of spawning phantom duplicate/diagonal slots!
        if eff["kind"] == "translation" and eff.get("delta") is not None and not eff.get("is_episodic"):
            fid = eff.get("fiber_id")
            r_sq = self.filter.sigma_obs_sq.get(fid, 0.0) if fid is not None else 0.0
            raw_d = np.asarray(eff["delta"], dtype=np.float32)
            dim = min(len(raw_d), self.config.delta_dim)
            merge_tol = max(0.65, min(0.80, 3.8 * math.sqrt(max(0.0, 2.0 * r_sq))))
            t_roles = tuple(eff.get("translation_roles", ()))
            t_sig = eff.get("token_sig")
            best_sid: int | None = None
            best_dist = merge_tol
            for sid in self.act_canon_to_slots.get(canon_act, ()):
                sl_e = self.slots[sid]
                if (
                    sl_e.effect_kind == "translation"
                    and sl_e.fiber_id == fid
                    and sl_e.translation_roles == t_roles
                    and sl_e.token_sig == t_sig
                    and not sl_e.is_episodic
                ):
                    dist = float(np.linalg.norm(raw_d[:dim] - sl_e.theta_mean[:dim]))
                    if dist <= best_dist:
                        best_dist = dist
                        best_sid = sid
            if best_sid is not None:
                return best_sid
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
            translation_roles=tuple(eff.get("translation_roles", ())),
            add_rels=tuple(eff.get("add_rels", ())),
            del_rels=tuple(eff.get("del_rels", ())),
            add_endpoints=tuple(eff.get("add_endpoints", ())),
            del_endpoints=tuple(eff.get("del_endpoints", ())),
            pres_del=bool(eff.get("pres_del", False)),
            pres_add=bool(eff.get("pres_add", False)),
            consumes_arg=bool(eff.get("consumes_arg", False)),
            alive_del_roles=tuple(eff.get("alive_del_roles", ())),
            target_role=eff.get("target_role", "focal"),
            token_sig=eff.get("token_sig"),
            is_episodic=bool(eff.get("is_episodic", False)),
            laplace_prec=np.full(2 * self.config.h, self.config.laplace_prior_prec, dtype=np.float32),
        )
        if eff["kind"] == "translation" and eff.get("delta") is not None:
            dvec = np.zeros(self.config.delta_dim, dtype=np.float32)
            raw_d = eff["delta"]
            dvec[: min(len(raw_d), self.config.delta_dim)] = raw_d[: self.config.delta_dim]
            sl.theta_mean = dvec
            sl.theta_var = np.full(self.config.delta_dim, 0.25, dtype=np.float32)
        self.slots[slot_id] = sl
        self._mark_dirty()
        return slot_id

    def _online_update_action_mode(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        z_h: np.ndarray,
        z_ctx: np.ndarray,
        label: float,
        delta_target: np.ndarray | None = None,
        snap_target_attr: int | None = None,
        snap_target_val: int | None = None,
    ) -> None:
        """Fast online gradient update for Views3 `kcode/kbias`, `DeltaHead`, and `SnapHead`."""
        if self.config.freeze_weights:
            return
        sl = self.slots[slot_id]
        if label < 0.5 and sl.n_pos >= 1:
            lr = self.config.online_lr * min(1.0, float(sl.n_pos) / max(1.0, float(sl.n_neg + 1)))
        else:
            lr = self.config.online_lr
        zu_t = torch.as_tensor(z_u, dtype=torch.float32).reshape(1, self.config.pz)
        zv_t = torch.as_tensor(z_v, dtype=torch.float32).reshape(1, self.config.pz)
        zh_t = torch.as_tensor(z_h, dtype=torch.float32).reshape(1, self.config.pz)
        zc_t = torch.as_tensor(z_ctx, dtype=torch.float32).reshape(1, self.config.ctx_dim)

        phi_acc = np.zeros(2 * self.config.h, dtype=np.float32)
        p_acc = 0.0
        eu_mean_t = torch.zeros(self.config.d, dtype=torch.float32)
        op_mean_t = torch.zeros(2 * self.config.h, dtype=torch.float32)

        if self.config.core_type == "simple_mlp":
            with torch.no_grad():
                eu_m = self.core.embed_sensory(zu_t)
                ev_m = self.core.embed_sensory(zv_t)
                eh_m = self.core.embed_sensory(zh_t)
            sids_t = torch.tensor([slot_id], dtype=torch.long)
            hid_m, lg_m = self.core.forward_action_hidden_and_logit(eu_m, ev_m, eh_m, zc_t, sids_t)
            loss_m = F.binary_cross_entropy_with_logits(lg_m, torch.tensor([float(label)], dtype=torch.float32))
            grads_m = torch.autograd.grad(
                loss_m,
                [
                    self.core.op_emb,
                    self.core.op_bias,
                    self.core.app_fc1.weight,
                    self.core.app_fc1.bias,
                    self.core.app_fc2.weight,
                    self.core.app_fc2.bias,
                ],
            )
            with torch.no_grad():
                self.core.op_emb.data[slot_id] -= lr * grads_m[0][slot_id].clamp(-2.0, 2.0)
                self.core.op_bias.data[slot_id] -= lr * grads_m[1][slot_id].clamp(-2.0, 2.0)
                if self.stats["consolidations"] == 0:
                    self.core.app_fc1.weight.data -= (lr * 0.15) * grads_m[2].clamp(-2.0, 2.0)
                    self.core.app_fc1.bias.data -= (lr * 0.15) * grads_m[3].clamp(-2.0, 2.0)
                    self.core.app_fc2.weight.data -= (lr * 0.25) * grads_m[4].clamp(-2.0, 2.0)
                    self.core.app_fc2.bias.data -= (lr * 0.25) * grads_m[5].clamp(-2.0, 2.0)
                p_acc = float(torch.sigmoid(lg_m[0]).item())
                phi_acc = hid_m[0].detach().numpy().astype(np.float32)
                eu_mean_t = eu_m.squeeze(0).detach()
                op_mean_t = self.core.op_emb.data[slot_id].detach()
        else:
            with torch.no_grad():
                for vi, v in enumerate(self.core.views):
                    eu = v.sensory_adapter(zu_t).squeeze(0)
                    ev = v.sensory_adapter(zv_t).squeeze(0)
                    eh = v.sensory_adapter(zh_t).squeeze(0)
                    eg = self.head.combine_context(ev.unsqueeze(0), eh.unsqueeze(0), zc_t).squeeze(0)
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
                    eu_mean_t += eu / 3.0
                    op_mean_t += v.kcode.data[slot_id].mean(dim=0) / 3.0

        # Fast online gradient steps on neural DeltaHead (for continuous translations)
        if label > 0.5 and delta_target is not None:
            dt = np.zeros(self.config.delta_dim, dtype=np.float32)
            dm = np.zeros(self.config.delta_dim, dtype=np.float32)
            d_len = min(len(delta_target), self.config.delta_dim)
            dt[:d_len] = delta_target[:d_len]
            dm[:d_len] = 1.0
            dt_t = torch.as_tensor(dt, dtype=torch.float32).unsqueeze(0)
            dm_t = torch.as_tensor(dm, dtype=torch.float32).unsqueeze(0)
            eu_for_delta = torch.zeros_like(eu_mean_t) if sl.is_episodic else eu_mean_t.detach()
            x_in = torch.cat([op_mean_t.detach(), eu_for_delta], dim=-1).unsqueeze(0)
            n_fast = 4 if sl.is_episodic else 2
            for _ in range(n_fast):
                h_act = F.relu(self.head.delta_fc1(x_in))
                pred_d = self.head.delta_fc2(h_act)
                d_loss = (((pred_d - dt_t) ** 2) * dm_t).sum() / max(1.0, float(d_len))
                grads = torch.autograd.grad(
                    d_loss,
                    [self.head.delta_fc1.weight, self.head.delta_fc1.bias, self.head.delta_fc2.weight, self.head.delta_fc2.bias],
                )
                with torch.no_grad():
                    for p, g in zip(
                        (self.head.delta_fc1.weight, self.head.delta_fc1.bias, self.head.delta_fc2.weight, self.head.delta_fc2.bias),
                        grads,
                    ):
                        p -= 0.08 * g

        # Fast online gradient steps on neural SnapHead (for discrete overwrites!)
        if label > 0.5 and snap_target_attr is not None and snap_target_val is not None:
            z_anc = np.zeros((1, self.config.pz), dtype=np.float32)
            z_anc[0, 0] = 1.0
            if snap_target_attr < MAX_ATTR_SLOTS:
                z_anc[0, 1 + snap_target_attr * MAX_VAL_PER_ATTR + (snap_target_val % MAX_VAL_PER_ATTR)] = 1.0
            za_t = torch.as_tensor(z_anc, dtype=torch.float32)
            with torch.no_grad():
                if self.config.core_type == "simple_mlp":
                    tgt_e = self.core.embed_sensory(za_t)
                else:
                    tgt_e = F.normalize(
                        torch.stack([v.sensory_adapter(za_t).squeeze(0) for v in self.core.views], dim=0).mean(dim=0),
                        dim=-1,
                        eps=1e-8,
                    ).unsqueeze(0)
            x_in = torch.cat([op_mean_t.detach(), eu_mean_t.detach()], dim=-1).unsqueeze(0)
            for _ in range(3):
                h_act = F.relu(self.head.snap_fc1(x_in))
                pred_s = F.normalize(self.head.snap_fc2(h_act), dim=-1, eps=1e-8)
                s_loss = 1.0 - (pred_s * tgt_e).sum(dim=-1).mean()
                grads = torch.autograd.grad(
                    s_loss,
                    [self.head.snap_fc1.weight, self.head.snap_fc1.bias, self.head.snap_fc2.weight, self.head.snap_fc2.bias],
                )
                with torch.no_grad():
                    for p, g in zip(
                        (self.head.snap_fc1.weight, self.head.snap_fc1.bias, self.head.snap_fc2.weight, self.head.snap_fc2.bias),
                        grads,
                    ):
                        p -= 0.15 * g

        sl.laplace_prec += float(p_acc * (1.0 - p_acc)) * (phi_acc * phi_acc)
        if label > 0.5:
            sl.n_pos += 1
            sl.ep_n_pos += 1
        else:
            sl.n_neg += 1
            sl.ep_n_neg += 1
        self.core.rel_obs_count[slot_id] = sl.n_pos + sl.n_neg

        if label > 0.5 and delta_target is not None:
            dt = np.zeros(self.config.delta_dim, dtype=np.float32)
            dt[: min(len(delta_target), self.config.delta_dim)] = delta_target[: self.config.delta_dim]
            n = max(1, sl.ep_n_pos if sl.is_episodic else sl.n_pos)
            resid = dt - sl.theta_mean
            r_sq_ep = self.filter.sigma_obs_sq.get(sl.fiber_id, 0.0) if sl.fiber_id is not None else 0.0
            ep_thresh = max(0.65, 5.5 * math.sqrt(max(0.0, 2.0 * r_sq_ep)))
            if sl.slot_id in self._prev_episode_deltas and float(np.linalg.norm(dt - self._prev_episode_deltas[sl.slot_id])) > ep_thresh:
                sl.is_episodic = True
            self._ep_mode_deltas.setdefault(sl.slot_id, []).append(dt.copy())
            if n == 1:
                sl.theta_mean = dt.copy()
                sl.theta_var = np.full(self.config.delta_dim, 0.04, dtype=np.float32)
            else:
                alpha = 1.0 / float(n)
                sl.theta_mean = (1.0 - alpha) * sl.theta_mean + alpha * dt
                sl.aleat_var = 0.8 * sl.aleat_var + 0.2 * (resid * resid)
                sl.theta_var = np.maximum(1e-4, sl.aleat_var / float(n))

        item = TransitionReplayItem(
            slot_id=slot_id,
            z_u=z_u.copy(),
            z_v=z_v.copy(),
            z_h=z_h.copy(),
            z_ctx=z_ctx.copy(),
            label=float(label),
            delta_target=None if delta_target is None else delta_target.copy(),
            snap_target_attr=snap_target_attr,
            snap_target_val=snap_target_val,
        )
        self.transition_replay.append(item)
        if label > 0.5:
            buf = self.slot_pos_replay.setdefault(slot_id, deque(maxlen=24))
            buf.append(item)
        else:
            buf = self.slot_neg_replay.setdefault(slot_id, deque(maxlen=24))
            buf.append(item)
        self._mark_dirty()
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
        self.stats["observe_count"] += 1
        prev_slot = self.filter._last_slot_state if self.filter._last_slot_state is not None else self.filter.ingest(prev_state)
        next_slot = self.filter.ingest(next_state)

        ca = self.canon_act(action.act_id)
        active_modes = self.act_canon_to_slots.get(ca, [])

        mode_preds: dict[int, tuple[float, dict[str, Any]]] = {}
        mode_feats: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if active_modes:
            Zu_l, Zv_l, Zh_l, Zc_l = [], [], [], []
            for mid in active_modes:
                sl = self.slots[mid]
                exp_d = sl.theta_mean[:2] if (sl.effect_kind == "translation" and prev_slot.coord_fibers) else None
                z_u, z_v, z_h, z_ctx = self.encode_action_context(prev_slot, action, expected_delta=exp_d)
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
                mode_feats[mid] = (z_u, z_v, z_h, z_ctx)
                Zu_l.append(z_u)
                Zv_l.append(z_v)
                Zh_l.append(z_h)
                Zc_l.append(z_ctx)
            p_apps, _, _ = self.predict_modes_batch(
                active_modes,
                np.stack(Zu_l, axis=0),
                np.stack(Zv_l, axis=0),
                np.stack(Zh_l, axis=0),
                np.stack(Zc_l, axis=0),
                need_lcb=False,
            )
            for idx, mid in enumerate(active_modes):
                sl = self.slots[mid]
                z_u = Zu_l[idx]
                pred_dict: dict[str, Any] = {
                    "kind": sl.effect_kind,
                    "fiber_id": sl.fiber_id,
                    "attr_id": sl.attr_id,
                    "target_val": self.decode_snap_val(mid, z_u, sl.attr_id) if (sl.effect_kind == "disc_overwrite" and sl.attr_id is not None) else None,
                    "add_rels": sl.add_rels,
                    "del_rels": sl.del_rels,
                    "pres_del": sl.pres_del,
                    "pres_add": sl.pres_add,
                    "consumes_arg": sl.consumes_arg,
                    "multi_cont": len(sl.translation_roles) >= 2,
                    "is_spatial_coord": bool(
                        prev_slot.coord_fibers
                        and sl.fiber_id in prev_slot.coord_fibers
                        and not action.args
                    ),
                }
                if sl.effect_kind == "translation":
                    nn_delta = self.decode_mode_delta(mid, z_u)
                    ref_e = prev_slot.focal_entities[0] if prev_slot.focal_entities else (action.args[0] if action.args else -1)
                    dim = len(prev_slot.z_mean.get(ref_e, {}).get(sl.fiber_id, (0.0, 0.0))) if sl.fiber_id is not None else 2
                    pred_dict["delta"] = nn_delta[:dim]
                    pred_dict["var"] = float(np.mean(sl.theta_var[:dim] + sl.aleat_var[:dim]))
                mode_preds[mid] = (float(p_apps[idx]), pred_dict)

        # Detect inter-trial reset boundary in continuous multi-trial episodes (`done=False`
        # while fresh random entities respawn simultaneously outside `action.args`!)
        is_trial_reset = False
        if (not prev_slot.focal_entities) or any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal):
            arg_set = set(action.args)
            prev_e = set(prev_slot.entities)
            next_e = set(next_slot.entities)
            added_e = next_e - prev_e
            removed_e = prev_e - next_e
            unrelated_ch = 0
            for e in added_e | removed_e:
                if e not in arg_set:
                    unrelated_ch += 1
            for e in prev_e & next_e:
                if e in arg_set:
                    continue
                if prev_slot.disc.get(e) != next_slot.disc.get(e):
                    unrelated_ch += 1
                    continue
                pc = prev_slot.z_mean.get(e, {})
                nc = next_slot.z_mean.get(e, {})
                if set(pc.keys()) != set(nc.keys()) or any(
                    len(pc[f]) != len(nc[f]) or float(np.linalg.norm(pc[f] - nc[f])) > 1e-3
                    for f in pc
                ):
                    unrelated_ch += 1
            if len(added_e) >= 2 or unrelated_ch >= 2:
                is_trial_reset = True

        if is_trial_reset:
            signals = ThreeSignalOutput(
                w_change=0.0,
                q_assign={},
                assigned_mode=-1,
                s_surprise=0.0,
                changed_entities=(),
                observed_delta={
                    "disc": [],
                    "cont": [],
                    "edges_add": [],
                    "edges_del": [],
                    "alive_add": [],
                    "alive_del": [],
                },
                trial_reset=True,
            )
            if not self.config.freeze_weights:
                has_max_rew = any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal)
                if abs(reward) > 1e-6 and has_max_rew:
                    self.reward_canon_acts.add(ca)
                    self.stop_canon_acts.discard(ca)
                elif (
                    abs(reward) <= 1e-9
                    and not action.args
                    and ca not in self.reward_canon_acts
                    and has_max_rew
                    and not any(
                        self.slots[sid].n_pos > 0 and self.slots[sid].effect_kind != "none"
                        for sid in self.act_canon_to_slots.get(ca, ())
                    )
                ):
                    self.stop_canon_acts.add(ca)
                if done:
                    self._harvest_davi_pairs()
                    for mid, dlist in self._ep_mode_deltas.items():
                        if dlist:
                            self._prev_episode_deltas[mid] = np.mean(dlist, axis=0).astype(np.float32)
                if self._cache_ver != self._update_ver:
                    self._ensure_fast_cache()
            return signals

        signals = self.filter.compute_three_signals(prev_slot, next_slot, mode_preds)
        if signals.s_surprise > 0.5:
            self.stats["surprise_count"] += 1

        if not self._ep_trajectory_embs:
            self._ep_trajectory_embs.append(self.embed_state_summary(prev_slot))
        self._ep_trajectory_embs.append(self.embed_state_summary(next_slot))

        if not self.config.freeze_weights:
            # Learn reward-harvest & trial-stop action affordances strictly from experience (NOT arity!)
            if abs(reward) > 1e-6 and any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal):
                self.reward_canon_acts.add(ca)
                self.stop_canon_acts.discard(ca)
            if signals.w_change > 0.5:
                self.stop_canon_acts.discard(ca)
            elif (
                done
                and abs(reward) <= 1e-9
                and ca not in self.reward_canon_acts
                and any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal)
                and not any(
                    self.slots[sid].n_pos > 0 and self.slots[sid].effect_kind != "none"
                    for sid in self.act_canon_to_slots.get(ca, ())
                )
            ):
                self.stop_canon_acts.add(ca)

            focal_id = prev_slot.focal_entities[0] if prev_slot.focal_entities else -1
            if signals.w_change > 0.5:
                for ce in signals.changed_entities:
                    if ce != focal_id and ce in prev_slot.alive:
                        self.mutated_entity_sigs.add(self.entity_disc_sig(prev_slot, ce))
                for e_d, _ak, _ov, _nv in signals.observed_delta["disc"]:
                    if e_d != focal_id:
                        self.ep_mutated_entities.add(e_d)
                eff = self._infer_effect_descriptor(prev_slot, next_slot, action, signals.observed_delta)
                if eff["kind"] != "noop":
                    mid = self._allocate_action_mode(ca, eff)
                    sl = self.slots[mid]
                    exp_d = None
                    if eff["kind"] == "translation":
                        raw_ed = eff.get("delta")
                        if raw_ed is not None:
                            if sl.n_pos >= 1 and not sl.is_episodic:
                                exp_d = sl.theta_mean[: len(raw_ed)]
                            else:
                                exp_d = raw_ed
                    v_ov = None
                    if not action.args and eff["kind"] in ("disc_overwrite", "struct_edge"):
                        if prev_slot.coord_fibers:
                            cf0 = prev_slot.coord_fibers[0]
                            # Only bind `v_override` to entities SPATIALLY PRESENT in `prev_slot`
                            # (NEVER a held item with pres==0 on 0-arg `drop`, which requires an EMPTY front cell!)
                            other_ch = [
                                e
                                for e in signals.changed_entities
                                if e != focal_id
                                and e in prev_slot.alive
                                and prev_slot.pres.get(e, {}).get(cf0, 0.0) > 0.5
                            ]
                        else:
                            other_ch = [e for e in signals.changed_entities if e != focal_id and e in prev_slot.alive]
                        if other_ch:
                            v_ov = other_ch[0]
                    elif not action.args and eff["kind"] == "translation" and len(sl.translation_roles) >= 2:
                        pushed_ents = [e for e, _f, _dv, _mh in signals.observed_delta["cont"] if e != focal_id and e in prev_slot.alive]
                        if pushed_ents:
                            v_ov = pushed_ents[0]
                    # Track passable entity stepped onto (e.g. open door or goal tile!)
                    # Strictly 1-entity translations (`len(sl.translation_roles) <= 1`): a co-pushed
                    # crate (`len(translation_roles) >= 2`) is PUSHABLE, NOT passable!
                    if (
                        eff["kind"] == "translation"
                        and len(sl.translation_roles) <= 1
                        and prev_slot.coord_fibers
                        and focal_id in prev_slot.z_mean
                        and exp_d is not None
                    ):
                        cf = prev_slot.coord_fibers[0]
                        if cf in prev_slot.z_mean[focal_id]:
                            dest = prev_slot.z_mean[focal_id][cf] + exp_d[: len(prev_slot.z_mean[focal_id][cf])]
                            for e in prev_slot.entities:
                                if e != focal_id:
                                    ep = prev_slot.z_mean.get(e, {}).get(cf)
                                    if ep is not None and len(ep) == len(dest) and float(np.linalg.norm(ep - dest)) <= 0.4:
                                        psig = self.entity_disc_sig(prev_slot, e)
                                        self.passable_move_sigs.add(psig)
                                        self.blocked_move_sigs.discard(psig)
                    z_u, z_v, z_h, z_ctx = self.encode_action_context(prev_slot, action, expected_delta=exp_d, v_override=v_ov)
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
                    self._online_update_action_mode(
                        mid,
                        z_u,
                        z_v,
                        z_h,
                        z_ctx,
                        1.0,
                        delta_target=eff.get("delta"),
                        snap_target_attr=eff.get("canon_attr"),
                        snap_target_val=eff.get("canon_val"),
                    )
                    sl.reward_sum += float(reward)
                    sl.reward_cnt += 1
                    if abs(reward) > 1e-6:
                        sl.is_reward_action = True
                    is_push_mid = sl.effect_kind == "translation" and len(sl.translation_roles) >= 2
                    for other_mid in active_modes:
                        if other_mid == mid:
                            continue
                        other_sl = self.slots[other_mid]
                        # Never send cross-modifier negatives to disjoint token_sig slots (e.g. other potion colors!)
                        if other_sl.token_sig is not None and other_sl.token_sig != sl.token_sig:
                            continue
                        thr_neg = (
                            0.10
                            if (is_push_mid and other_sl.effect_kind == "translation" and len(other_sl.translation_roles) <= 1)
                            else 0.35
                        )
                        if mode_preds[other_mid][0] > thr_neg:
                            oz_u, oz_v, oz_h, oz_ctx = mode_feats[other_mid]
                            self._online_update_action_mode(other_mid, oz_u, oz_v, oz_h, oz_ctx, 0.0)
            else:
                # Noop observed -> explicit negative for applicable modes + ALWAYS record blocked entity sigs!
                for mid in active_modes:
                    sl_m = self.slots[mid]
                    if sl_m.effect_kind == "translation" and sl_m.consumes_arg and sl_m.token_sig is not None:
                        if len(action.args) >= 2:
                            if self.entity_disc_sig(prev_slot, action.args[1]) == sl_m.token_sig:
                                z_u, z_v, z_h, z_ctx = mode_feats[mid]
                                self._online_update_action_mode(mid, z_u, z_v, z_h, z_ctx, 0.0)
                        continue
                    z_u, z_v, z_h, z_ctx = mode_feats[mid]
                    p_pred = mode_preds[mid][0]
                    # Always record blocked front entity signature if this translation matches current facing!
                    if (
                        sl_m.effect_kind == "translation"
                        and prev_slot.coord_fibers
                        and focal_id in prev_slot.z_mean
                        and len(sl_m.translation_roles) <= 1
                    ):
                        cf = prev_slot.coord_fibers[0]
                        if cf in prev_slot.z_mean[focal_id]:
                            fd = self._infer_focal_facing_delta(prev_slot, focal_id, cf)
                            trans_modes = [
                                m_i for m_i in active_modes
                                if self.slots[m_i].effect_kind == "translation" and len(self.slots[m_i].translation_roles) <= 1
                            ]
                            use_d = fd if fd is not None else (
                                sl_m.theta_mean[: len(prev_slot.z_mean[focal_id][cf])] if len(trans_modes) == 1 else None
                            )
                            if use_d is not None and float(np.linalg.norm(use_d)) > 0.3:
                                dest = prev_slot.z_mean[focal_id][cf] + use_d[: len(prev_slot.z_mean[focal_id][cf])]
                                for e in prev_slot.entities:
                                    if e != focal_id:
                                        ep = prev_slot.z_mean.get(e, {}).get(cf)
                                        if ep is not None and len(ep) == len(dest) and float(np.linalg.norm(ep - dest)) <= 0.45:
                                            bsig = self.entity_disc_sig(prev_slot, e)
                                            if bsig not in self.passable_move_sigs:
                                                self.blocked_move_sigs.add(bsig)
                    if p_pred > 0.30 or (not prev_slot.coord_fibers and p_pred > 0.15):
                        self._online_update_action_mode(mid, z_u, z_v, z_h, z_ctx, 0.0)

            if done:
                self._harvest_davi_pairs()
                for mid, dlist in self._ep_mode_deltas.items():
                    if dlist:
                        self._prev_episode_deltas[mid] = np.mean(dlist, axis=0).astype(np.float32)

            # Pre-compile inference cache inside observe() so select_action() never pays compile_M()!
            if self._cache_ver != self._update_ver:
                self._ensure_fast_cache()

        return signals

    def _harvest_davi_pairs(self) -> None:
        embs = self._ep_trajectory_embs
        T = len(embs)
        if T < 2:
            return
        stride = max(1, (T - 1) // 6)
        for i in range(0, T - 1, stride):
            for j in range(i + 1, min(T, i + 10)):
                self.davi_replay.append((embs[i], embs[j], float(j - i)))

    # -------------------------------------------------------------------------
    # Consolidation Replay (Joint AdamW: Views3 + g_phi + DeltaHead + SnapHead + DAVI)
    # -------------------------------------------------------------------------

    def consolidate(
        self,
        *,
        steps: int | None = None,
        lr: float | None = None,
        inverse_pairs: list[tuple[int, int]] | None = None,
        out_of_type_neg_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if self.config.freeze_weights:
            return {"loss_before": 0.0, "loss_after": 0.0, "steps": 0.0, "davi_loss": 0.0}

        n_steps = int(self.config.consolidate_steps if steps is None else steps)
        step_lr = float(self.config.consolidate_lr if lr is None else lr)
        loss_before = 0.0
        loss_after = 0.0

        # 1a. Persistent single-KG relational triples (Dev-M1)
        has_rel_data = bool(self.store.pos_pairs or self.store.explicit_neg_pairs)
        if has_rel_data and self.core.n_ent > 0 and self.core.n_rel > 0:
            loss_before += self._eval_relational_loss(out_of_type_neg_mask)
            if self.config.core_type == "simple_mlp":
                la_kg = self._consolidate_persistent_kg_mlp(
                    steps=n_steps,
                    lr=step_lr,
                    out_of_type_neg_mask=out_of_type_neg_mask,
                )
                loss_after += la_kg
            else:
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
                if inverse_pairs:
                    self._apply_inverse_coupling(inverse_pairs, alpha=0.25)
                loss_after += float(res["loss"])
            self.stats["adamw_steps"] += n_steps

        # 1b. Isolated episodic relational story graphs (CLUTRR / Dev-M2, zero entity collision!)
        if self.episodic_rel_graphs and self.core.n_rel > 0:
            eb, ea = self._consolidate_episodic_rel_graphs(
                steps=n_steps,
                lr=step_lr,
                inverse_pairs=inverse_pairs,
            )
            loss_before += eb
            loss_after += ea
            self.stats["adamw_steps"] += n_steps

        # 2. Interactive action-mode transitions (Views3 + g_phi + DeltaHead + SnapHead)
        if self.transition_replay and self.core.n_rel > 0:
            tb, ta = self._consolidate_action_transitions(
                steps=n_steps,
                lr=step_lr,
                inverse_pairs=inverse_pairs,
            )
            loss_before += tb
            loss_after += ta
            self.stats["adamw_steps"] += n_steps

        # 3. DAVI DistanceMLP
        davi_loss = 0.0
        if len(self.davi_replay) >= 4:
            davi_loss = self._consolidate_davi(steps=max(8, n_steps // 2), lr=step_lr * 0.5)

        self._mark_dirty()
        self._ensure_fast_cache()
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
        if self.config.core_type == "simple_mlp":
            all_idx = list(range(self.core.n_ent))
            with torch.no_grad():
                lgs = torch.stack([self.core.pair_logits(r, all_idx) for r in active], dim=0)
                return float(open_world_balanced_bce(lgs, pos_mask[rels_t], neg_mask[rels_t]).mean().item())
        all_src = torch.arange(self.core.n_ent, dtype=torch.long)
        with torch.no_grad():
            vals = []
            for v in self.core.views:
                lgs = v.logits_all(rels_t, all_src)
                vals.append(float(open_world_balanced_bce(lgs, pos_mask[rels_t], neg_mask[rels_t]).mean().item()))
        return float(sum(vals) / len(vals))

    def _consolidate_persistent_kg_mlp(
        self,
        *,
        steps: int,
        lr: float,
        out_of_type_neg_mask: torch.Tensor | None,
    ) -> float:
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
        pm = pos_mask[rels_t]
        nm = neg_mask[rels_t]
        n_ent = self.core.n_ent
        params: list[nn.Parameter] = [
            self.core.E_table,
            self.core.op_emb,
            self.core.op_bias,
            *self.core.rel_fc1.parameters(),
            *self.core.rel_fc2.parameters(),
        ]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)
        last = 0.0
        for _ in range(steps):
            opt.zero_grad()
            E = F.normalize(self.core.E_table, dim=-1, eps=1e-8)
            eu = E.unsqueeze(1).expand(n_ent, n_ent, self.config.d).reshape(n_ent * n_ent, self.config.d)
            ev = E.unsqueeze(0).expand(n_ent, n_ent, self.config.d).reshape(n_ent * n_ent, self.config.d)
            lg_rows = []
            for r in active:
                sids = torch.full((n_ent * n_ent,), r, dtype=torch.long)
                _, lg_r = self.core.forward_rel_hidden_and_logit(eu, ev, sids)
                lg_rows.append(lg_r.reshape(n_ent, n_ent))
            lgs = torch.stack(lg_rows, dim=0)
            loss = open_world_balanced_bce(lgs, pm, nm).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            last = float(loss.detach().item())
        return last

    def _consolidate_episodic_rel_graphs(
        self,
        *,
        steps: int,
        lr: float,
        inverse_pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[float, float]:
        """Train persistent DynamicViews3Core `{B, kcode, kbias}` over disjoint episodic story graphs."""
        graphs = self.episodic_rel_graphs
        if not graphs:
            return 0.0, 0.0

        # Precompute shortest-path edge chains for every labeled query in every episode!
        # Group by path signature (tuple of (sid, is_fwd)) for massive batched speedup!
        path_examples: dict[tuple[tuple[int, bool], ...], tuple[set[int], set[int]]] = {}
        for g in graphs:
            adj: dict[int, list[tuple[int, int, bool]]] = {}
            for u, sid, v in g.edges:
                adj.setdefault(u, []).append((v, sid, True))
                adj.setdefault(v, []).append((u, sid, False))
                # Also 1-hop positive anchor on direct edge
                p1 = ((sid, True),)
                path_examples.setdefault(p1, (set(), set()))[0].add(sid)
            for qs, q_sid, qd, is_pos in g.queries:
                parent: dict[int, tuple[int, int, bool] | None] = {qs: None}
                dq: deque[int] = deque([qs])
                while dq and qd not in parent:
                    cur = dq.popleft()
                    for nb, sid, is_fwd in adj.get(cur, ()):
                        if nb not in parent:
                            parent[nb] = (cur, sid, is_fwd)
                            dq.append(nb)
                if qd not in parent:
                    continue
                p_steps: list[tuple[int, bool]] = []
                cur = qd
                while parent[cur] is not None:
                    prev, sid, is_fwd = parent[cur]  # type: ignore[misc]
                    p_steps.append((sid, is_fwd))
                    cur = prev
                p_steps.reverse()
                pkey = tuple(p_steps)
                pos_s, neg_s = path_examples.setdefault(pkey, (set(), set()))
                if is_pos:
                    pos_s.add(q_sid)
                else:
                    neg_s.add(q_sid)

        path_items = [
            (pkey, sorted(pos_s), sorted(neg_s - pos_s))
            for pkey, (pos_s, neg_s) in sorted(path_examples.items())
            if pos_s
        ]
        if not path_items:
            return 0.0, 0.0

        # Use 4 fixed orthonormal probe vectors on S^{d-1}
        rng_t = torch.Generator().manual_seed(self.config.seed + 4242)
        P_raw = torch.randn(4, self.config.d, generator=rng_t)
        probes = F.normalize(P_raw, dim=-1, eps=1e-8)  # (4, D)

        if self.config.core_type == "simple_mlp":
            params_m: list[nn.Parameter] = [
                self.core.op_emb,
                self.core.op_bias,
                *self.core.rel_fc1.parameters(),
                *self.core.rel_fc2.parameters(),
                *self.core.step_fc1.parameters(),
                *self.core.step_fc2.parameters(),
            ]
            opt_m = torch.optim.AdamW(params_m, lr=lr, weight_decay=3e-4)

            def ep_loss_mlp() -> torch.Tensor:
                v_losses: list[torch.Tensor] = []
                for pkey, pos_list, neg_list in path_items:
                    e_cur = probes  # (4, D)
                    for sid, is_fwd in pkey:
                        e_cur = self.core.step_episodic_emb(e_cur, sid, is_fwd)
                    cand = pos_list + neg_list
                    if not cand:
                        continue
                    n_b = probes.shape[0]
                    n_c = len(cand)
                    ct = torch.tensor(cand, dtype=torch.long)
                    eu_c = probes.unsqueeze(1).expand(n_b, n_c, self.config.d).reshape(n_b * n_c, self.config.d)
                    ev_c = e_cur.unsqueeze(1).expand(n_b, n_c, self.config.d).reshape(n_b * n_c, self.config.d)
                    sids_c = ct.unsqueeze(0).expand(n_b, n_c).reshape(n_b * n_c)
                    _, lgs_flat = self.core.forward_rel_hidden_and_logit(eu_c, ev_c, sids_c)
                    lgs = lgs_flat.reshape(n_b, n_c)
                    np_cnt = len(pos_list)
                    pl = F.softplus(-lgs[:, :np_cnt]).mean()
                    if neg_list:
                        nl = F.softplus(lgs[:, np_cnt:]).mean()
                        v_losses.append(0.5 * (pl + nl))
                    else:
                        v_losses.append(pl)
                return torch.stack(v_losses).mean() if v_losses else torch.zeros(())

            with torch.no_grad():
                lb_m = float(ep_loss_mlp().item())
            la_m = lb_m
            for _ in range(steps):
                opt_m.zero_grad()
                loss_m = ep_loss_mlp()
                loss_m.backward()
                torch.nn.utils.clip_grad_norm_(params_m, 5.0)
                opt_m.step()
                la_m = float(loss_m.detach().item())
            return lb_m, la_m

        params: list[nn.Parameter] = []
        for v in self.core.views:
            params.extend([v.B, v.kcode, v.kbias])
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)

        def ep_loss() -> torch.Tensor:
            tot = torch.zeros(())
            for v in self.core.views:
                M_all = v.compile_M()  # (R, K, D, D)
                M_prop = M_all.mean(dim=1)  # (R, D, D)
                b_all = v.kbias  # (R, K)
                v_losses: list[torch.Tensor] = []
                for pkey, pos_list, neg_list in path_items:
                    e_cur = probes  # (4, D)
                    for sid, is_fwd in pkey:
                        if is_fwd:
                            e_cur = F.normalize(e_cur @ M_prop[sid].T, dim=-1, eps=1e-8)
                        else:
                            e_cur = F.normalize(e_cur @ M_prop[sid], dim=-1, eps=1e-8)
                    # Score all pos and neg candidate slots against (probes, e_cur)
                    cand = pos_list + neg_list
                    if not cand:
                        continue
                    ct = torch.tensor(cand, dtype=torch.long)
                    M_c = M_all[ct]  # (C, K, D, D)
                    b_c = b_all[ct]  # (C, K)
                    q = torch.einsum("bd,ckid->bcki", probes, M_c)  # (4, C, K, D)
                    bs = torch.einsum("bcki,bi->bck", q, e_cur) + b_c.unsqueeze(0)
                    lgs = torch.logsumexp(bs, dim=-1)  # (4, C)
                    np_cnt = len(pos_list)
                    pl = F.softplus(-lgs[:, :np_cnt]).mean()
                    if neg_list:
                        nl = F.softplus(lgs[:, np_cnt:]).mean()
                        v_losses.append(0.5 * (pl + nl))
                    else:
                        v_losses.append(pl)
                if v_losses:
                    tot = tot + torch.stack(v_losses).mean()
            loss = tot / 3.0
            if inverse_pairs:
                # Restrict (cf, cb) transpose coupling strictly to binary `relation` slots:
                # asymmetric `(focal, context)` action modes never swap operands!
                reg = torch.zeros(())
                cnt = 0
                for k1, k2 in inverse_pairs:
                    if 0 <= k1 < self.core.n_rel and 0 <= k2 < self.core.n_rel:
                        s1 = self.slots.get(k1)
                        s2 = self.slots.get(k2)
                        if s1 is None or s2 is None or s1.kind != "relation" or s2.kind != "relation":
                            continue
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
            lb = float(ep_loss().item())
        la = lb
        for _ in range(steps):
            opt.zero_grad()
            loss = ep_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            la = float(loss.detach().item())
        return lb, la

    def _apply_inverse_coupling(self, inverse_pairs: list[tuple[int, int]], alpha: float = 0.25) -> None:
        """Apply (cf, cb) transpose coupling strictly to binary `relation` slots (u, r1, v) <=> (v, r2, u).
        Asymmetric `(focal, context)` action modes never swap operands and are NOT transpose-coupled!
        """
        if self.config.core_type == "simple_mlp":
            return
        with torch.no_grad():
            for k1, k2 in inverse_pairs:
                if not (0 <= k1 < self.core.n_rel and 0 <= k2 < self.core.n_rel):
                    continue
                s1 = self.slots.get(k1)
                s2 = self.slots.get(k2)
                if s1 is None or s2 is None or s1.kind != "relation" or s2.kind != "relation":
                    continue
                for v in self.core.views:
                    c1 = v.kcode.data[k1]
                    c2 = v.kcode.data[k2]
                    c2_swap = torch.cat([c2[:, v.h :], c2[:, : v.h]], dim=-1)
                    c1_swap = torch.cat([c1[:, v.h :], c1[:, : v.h]], dim=-1)
                    v.kcode.data[k1] = (1.0 - alpha) * c1 + alpha * c2_swap
                    v.kcode.data[k2] = (1.0 - alpha) * c2 + alpha * c1_swap
        self._mark_dirty()

    def _consolidate_action_transitions(
        self,
        *,
        steps: int,
        lr: float,
        inverse_pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[float, float]:
        active_sids = sorted(set(self.slot_pos_replay.keys()) | set(self.slot_neg_replay.keys()))
        if not active_sids:
            return 0.0, 0.0

        items: list[TransitionReplayItem] = []
        per_slot_cap = 16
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
        Z_h = torch.tensor(np.stack([it.z_h for it in items], axis=0), dtype=torch.float32)
        Z_c = torch.tensor(np.stack([it.z_ctx for it in items], axis=0), dtype=torch.float32)

        slot_pos_neg_idx: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        for li in range(len(uniq_slots_list)):
            p_idx = [i for i, it in enumerate(items) if slot_to_local[it.slot_id] == li and it.label > 0.5]
            n_idx = [i for i, it in enumerate(items) if slot_to_local[it.slot_id] == li and it.label <= 0.5]
            slot_pos_neg_idx.append((
                torch.tensor(p_idx, dtype=torch.long) if p_idx else None,
                torch.tensor(n_idx, dtype=torch.long) if n_idx else None,
            ))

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

        # SnapHead targets for discrete overwrites (makes SnapHead genuinely trained & load-bearing!)
        has_snap = [
            i for i, it in enumerate(items)
            if it.label > 0.5 and it.snap_target_attr is not None and it.snap_target_val is not None
        ]
        snap_idx = torch.tensor(has_snap, dtype=torch.long) if has_snap else None
        if has_snap:
            Z_snap_anc = np.zeros((len(has_snap), self.config.pz), dtype=np.float32)
            for row, i in enumerate(has_snap):
                ca = items[i].snap_target_attr
                cv = items[i].snap_target_val
                assert ca is not None and cv is not None
                Z_snap_anc[row, 0] = 1.0
                if ca < MAX_ATTR_SLOTS:
                    Z_snap_anc[row, 1 + ca * MAX_VAL_PER_ATTR + (cv % MAX_VAL_PER_ATTR)] = 1.0
            Z_snap_anc_t = torch.tensor(Z_snap_anc, dtype=torch.float32)
        else:
            Z_snap_anc_t = None

        params: list[nn.Parameter] = list(self.head.parameters())
        if self.config.core_type == "simple_mlp":
            params.extend(
                [
                    self.core.op_emb,
                    self.core.op_bias,
                    *self.core.sens_fc1.parameters(),
                    *self.core.sens_fc2.parameters(),
                    *self.core.app_fc1.parameters(),
                    *self.core.app_fc2.parameters(),
                ]
            )
        else:
            for v in self.core.views:
                params.extend([v.B, v.kcode, v.kbias])
                params.extend(list(v.sensory_adapter.parameters()))
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)

        def compute_loss() -> torch.Tensor:
            if self.config.core_type == "simple_mlp":
                eu_m = self.core.embed_sensory(Z_u)
                ev_m = self.core.embed_sensory(Z_v)
                eh_m = self.core.embed_sensory(Z_h)
                _, lgs = self.core.forward_action_hidden_and_logit(eu_m, ev_m, eh_m, Z_c, slot_ids)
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
                loss = torch.stack(slot_losses).mean() if slot_losses else torch.zeros(())
                eu_views = [eu_m]
                op_views = [self.core.op_emb[slot_ids]]
            else:
                total_bce = torch.zeros(())
                eu_views = []
                op_views = []
                for v in self.core.views:
                    eu = v.sensory_adapter(Z_u)
                    ev = v.sensory_adapter(Z_v)
                    eh = v.sensory_adapter(Z_h)
                    eg = self.head.combine_context(ev, eh, Z_c)
                    eu_views.append(eu)
                    M_uniq = v.compile_M(uniq_slots_t)
                    M_sel = M_uniq[local_slot_ids]
                    b_sel = v.kbias[slot_ids]
                    q = torch.einsum("nd,nkcd->nkc", eu, M_sel)
                    bs = (q * eg.unsqueeze(1)).sum(dim=-1) + b_sel
                    lgs = torch.logsumexp(bs, dim=-1)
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
                    op_views.append(v.kcode[slot_ids].mean(dim=1))
                loss = total_bce / 3.0

            if delta_idx is not None and D_tgt_t is not None and D_mask_t is not None:
                eu_mean = torch.stack(eu_views, dim=0).mean(dim=0)[delta_idx]
                ep_mask_d = torch.tensor(
                    [0.0 if self.slots[items[i].slot_id].is_episodic else 1.0 for i in has_delta],
                    dtype=torch.float32,
                ).unsqueeze(-1)
                eu_mean = eu_mean * ep_mask_d
                op_mean = torch.stack(op_views, dim=0).mean(dim=0)[delta_idx]
                d_pred = self.head.decode_delta(op_mean, eu_mean)
                # Soft inverse-sqrt per-operator balancing: boosts rare push/shift operators
                # without letting a single noisy (sigma=0.15) outlier dominate DeltaHead!
                slot_cnt_d: dict[int, int] = {}
                for i_d in has_delta:
                    sd_i = items[i_d].slot_id
                    slot_cnt_d[sd_i] = slot_cnt_d.get(sd_i, 0) + 1
                w_slot_d = torch.tensor(
                    [1.0 / math.sqrt(float(slot_cnt_d[items[i_d].slot_id])) for i_d in has_delta],
                    dtype=torch.float32,
                ).unsqueeze(-1)
                eff_dm = D_mask_t * w_slot_d
                d_loss = (((d_pred - D_tgt_t) ** 2) * eff_dm).sum() / eff_dm.sum().clamp(min=1e-6)
                has_ep_delta = any(self.slots[items[i].slot_id].is_episodic for i in has_delta)
                loss = loss + (2.5 if has_ep_delta else 0.8) * d_loss

            if snap_idx is not None and Z_snap_anc_t is not None:
                eu_mean_s = torch.stack(eu_views, dim=0).mean(dim=0)[snap_idx]
                op_mean_s = torch.stack(op_views, dim=0).mean(dim=0)[snap_idx]
                snap_pred = self.head.decode_snap_code(op_mean_s, eu_mean_s)
                with torch.no_grad():
                    if self.config.core_type == "simple_mlp":
                        anc_tgt = self.core.embed_sensory(Z_snap_anc_t)
                    else:
                        anc_tgt = F.normalize(
                            torch.stack([v.sensory_adapter(Z_snap_anc_t) for v in self.core.views], dim=0).mean(dim=0),
                            dim=-1,
                            eps=1e-8,
                        )
                s_loss = (1.0 - (snap_pred * anc_tgt).sum(dim=-1)).mean()
                loss = loss + 0.6 * s_loss

            if inverse_pairs and self.config.core_type != "simple_mlp":
                # Restrict (cf, cb) transpose coupling strictly to binary `relation` slots:
                # asymmetric `(focal, context)` action modes never swap operands!
                reg = torch.zeros(())
                cnt = 0
                for k1, k2 in inverse_pairs:
                    if 0 <= k1 < self.core.n_rel and 0 <= k2 < self.core.n_rel:
                        s1 = self.slots.get(k1)
                        s2 = self.slots.get(k2)
                        if s1 is None or s2 is None or s1.kind != "relation" or s2.kind != "relation":
                            continue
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

        # Refresh diagonal Laplace-ridge precision on consolidated slots so p_lcb stays calibrated!
        with torch.no_grad():
            for sid in uniq_slots_list:
                sl = self.slots[sid]
                n_obs = sl.ep_n_pos + sl.ep_n_neg if sl.is_episodic else sl.n_pos + sl.n_neg
                sl.laplace_prec = np.full(
                    2 * self.config.h,
                    self.config.laplace_prior_prec + 2.0 * float(n_obs),
                    dtype=np.float32,
                )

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
        if self.config.core_type == "simple_mlp":
            for name, param in self.core.named_parameters():
                tensors.append((f"mlp.{name}", param.detach().contiguous().cpu()))
        else:
            for vi, v in enumerate(self.core.views):
                for name, param in v.named_parameters():
                    tensors.append((f"view{vi}.{name}", param.detach().contiguous().cpu()))
            tensors.append(("view_weights", self.core.view_weights.detach().contiguous().cpu()))
        for name, param in self.head.named_parameters():
            tensors.append((f"head.{name}", param.detach().contiguous().cpu()))
        for name, param in self.davi.named_parameters():
            tensors.append((f"davi.{name}", param.detach().contiguous().cpu()))
        return tensors

    @staticmethod
    def _ser_tuple_nested(obj: Any) -> Any:
        if isinstance(obj, tuple):
            return [OperatorSubstrate._ser_tuple_nested(x) for x in obj]
        return obj

    @staticmethod
    def _deser_tuple_nested(obj: Any) -> Any:
        if isinstance(obj, list):
            return tuple(OperatorSubstrate._deser_tuple_nested(x) for x in obj)
        return obj

    def export_binary(self, extra_meta: dict[str, Any] | None = None) -> bytes:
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
                "raw_key": self._ser_tuple_nested(sl.raw_key),
                "effect_kind": sl.effect_kind,
                "fiber_id": sl.fiber_id,
                "attr_id": sl.attr_id,
                "translation_roles": [list(x) for x in sl.translation_roles],
                "add_rels": list(sl.add_rels),
                "del_rels": list(sl.del_rels),
                "add_endpoints": [list(x) for x in sl.add_endpoints],
                "del_endpoints": [list(x) for x in sl.del_endpoints],
                "pres_del": sl.pres_del,
                "pres_add": sl.pres_add,
                "consumes_arg": sl.consumes_arg,
                "alive_del_roles": list(sl.alive_del_roles),
                "target_role": sl.target_role,
                "token_sig": None if sl.token_sig is None else [list(p) for p in sl.token_sig],
                "n_pos": sl.n_pos,
                "n_neg": sl.n_neg,
                "theta_mean": sl.theta_mean.tolist(),
                "theta_var": sl.theta_var.tolist(),
                "aleat_var": sl.aleat_var.tolist(),
                "laplace_prec": sl.laplace_prec.tolist(),
                "is_episodic": sl.is_episodic,
                "reward_sum": sl.reward_sum,
                "reward_cnt": sl.reward_cnt,
                "is_reward_action": sl.is_reward_action,
                "is_stop_action": sl.is_stop_action,
            }

        meta = {
            "schema": "phase_h_op_v2",
            "config": {
                "d": self.config.d,
                "k": self.config.k,
                "h": self.config.h,
                "pz": self.config.pz,
                "ctx_dim": self.config.ctx_dim,
                "delta_dim": self.config.delta_dim,
                "seed": self.config.seed,
                "core_type": self.config.core_type,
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
            "act_base_slot": {str(k): v for k, v in self.act_base_slot.items()},
            "reward_canon_acts": sorted(self.reward_canon_acts),
            "stop_canon_acts": sorted(self.stop_canon_acts),
            "blocked_move_sigs": [[list(p) for p in sg] for sg in sorted(self.blocked_move_sigs)],
            "passable_move_sigs": [[list(p) for p in sg] for sg in sorted(self.passable_move_sigs)],
            "mutated_entity_sigs": [[list(p) for p in sg] for sg in sorted(self.mutated_entity_sigs)],
            "rel_ent_to_idx": {str(k): v for k, v in self.rel_ent_to_idx.items()},
            "sigma_obs_sq": {str(k): v for k, v in self.filter.sigma_obs_sq.items()},
            "episode_counter": int(self._episode_counter),
            "slots": slots_ser,
            "extra": extra_meta or {},
        }
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        buf = io.BytesIO()
        buf.write(b"HOP2")
        buf.write(struct.pack("<I", len(meta_bytes)))
        buf.write(meta_bytes)
        for ch in raw_chunks:
            buf.write(ch)
        blob = buf.getvalue()
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"Persistent checkpoint {len(blob)} B >= 5 MiB cap ({PERSISTENT_BUDGET_BYTES} B)")
        return blob

    def import_binary(self, blob: bytes) -> dict[str, Any]:
        if blob[:4] != b"HOP2":
            raise ValueError("Invalid Phase H-Op v2 checkpoint magic")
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

        saved_core_type = str(meta.get("config", {}).get("core_type", "views3"))
        if saved_core_type != self.config.core_type:
            raise ValueError(f"Checkpoint core_type={saved_core_type} != agent core_type={self.config.core_type}")

        with torch.no_grad():
            if self.config.core_type == "simple_mlp":
                self.core.E_table = nn.Parameter(loaded["mlp.E_table"])
                self.core.op_emb = nn.Parameter(loaded["mlp.op_emb"])
                self.core.op_bias = nn.Parameter(loaded["mlp.op_bias"])
                for name, param in list(self.core.named_parameters()):
                    if name in ("E_table", "op_emb", "op_bias"):
                        continue
                    key = f"mlp.{name}"
                    if key in loaded:
                        param.copy_(loaded[key])
            else:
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
        self.act_base_slot = {int(k): int(v) for k, v in meta.get("act_base_slot", {}).items()}
        self.reward_canon_acts = {int(x) for x in meta.get("reward_canon_acts", [])}
        self.stop_canon_acts = {int(x) for x in meta.get("stop_canon_acts", [])}
        self.blocked_move_sigs = {tuple((int(a), int(b)) for a, b in sg) for sg in meta.get("blocked_move_sigs", [])}
        self.passable_move_sigs = {tuple((int(a), int(b)) for a, b in sg) for sg in meta.get("passable_move_sigs", [])}
        self.mutated_entity_sigs = {tuple((int(a), int(b)) for a, b in sg) for sg in meta.get("mutated_entity_sigs", [])}
        self.rel_ent_to_idx = {int(k): int(v) for k, v in meta["rel_ent_to_idx"].items()}
        self.idx_to_rel_ent = {v: k for k, v in self.rel_ent_to_idx.items()}
        self.filter.sigma_obs_sq = {int(k): float(v) for k, v in meta["sigma_obs_sq"].items()}
        self._episode_counter = int(meta.get("episode_counter", 0))

        self.slots.clear()
        self.raw_key_to_slot.clear()
        for sid_s, d in meta["slots"].items():
            sid = int(sid_s)
            rk = self._deser_tuple_nested(d["raw_key"])
            tsig = None if d.get("token_sig") is None else tuple((int(a), int(b)) for a, b in d["token_sig"])
            sl = OperatorModeSlot(
                slot_id=sid,
                kind=d["kind"],
                raw_key=rk,
                effect_kind=d["effect_kind"],
                fiber_id=d["fiber_id"],
                attr_id=d["attr_id"],
                translation_roles=tuple((str(r), int(f)) for r, f in d.get("translation_roles", ())),
                add_rels=tuple(d["add_rels"]),
                del_rels=tuple(d["del_rels"]),
                add_endpoints=tuple((str(a), int(r), str(b)) for a, r, b in d.get("add_endpoints", ())),
                del_endpoints=tuple((str(a), int(r)) for a, r in d.get("del_endpoints", ())),
                pres_del=bool(d["pres_del"]),
                pres_add=bool(d["pres_add"]),
                consumes_arg=bool(d["consumes_arg"]),
                alive_del_roles=tuple(str(x) for x in d.get("alive_del_roles", ())),
                target_role=d["target_role"],
                token_sig=tsig,
                n_pos=int(d["n_pos"]),
                n_neg=int(d["n_neg"]),
                theta_mean=np.asarray(d["theta_mean"], dtype=np.float32),
                theta_var=np.asarray(d["theta_var"], dtype=np.float32),
                aleat_var=np.asarray(d["aleat_var"], dtype=np.float32),
                laplace_prec=np.asarray(d["laplace_prec"], dtype=np.float32),
                is_episodic=bool(d["is_episodic"]),
                reward_sum=float(d["reward_sum"]),
                reward_cnt=int(d["reward_cnt"]),
                is_reward_action=bool(d.get("is_reward_action", False)),
                is_stop_action=bool(d.get("is_stop_action", False)),
            )
            self.slots[sid] = sl
            self.raw_key_to_slot[rk] = sid

        self._mark_dirty()
        self.filter.episode_reset()
        self._ep_trajectory_embs.clear()
        self._ep_mode_deltas.clear()
        self._facing_delta_cache.clear()
        self.ep_mutated_entities.clear()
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
