"""Zero-`z_ctx` Dual-Backend Neural Substrate, BeliefSlotState & `PI01` Persistence (`substrate.py`).

Implements §2.2 & §4 of `docs/phase-i1-design.md`:
  - `BeliefSlotState`: filtered observable state + unit-step spatial adjacency
    (`derived_rel_same_coord`, `derived_rel_adj_pos`, `derived_rel_adj_neg`, `derived_rel_adj_any`)
    + materialized invented predicates (`V1`) + latent belief posteriors (`V2`)
    + optional `k=4` ring buffer (`history_k_baseline` ONLY).
  - `RelationalNeighborhoodPooler` (`F_dyn = 48`): ZERO hand-engineered `z_ctx[0..47]` features.
    Strictly direct 1-hop base/spatial edges between `(u, v)` + dynamic `V1` predicate slots
    + dynamic `V2` latent belief slots (all zero at `t = 0` until invented).
  - Dual-backend neural core (`core_backend in {"views3", "simple_mlp"}`):
      * `"views3"`: 3-view shared-basis bilinear `Views3Core` (`d=64, K=4, H=32`), grouped
        zero-copy NumPy float32 SGEMM inference, `(cf, cb)` algebraic transpose on binary
        `relation` slots, and diagonal EWC basis anchoring across continual scopes.
      * `"simple_mlp"`: matched-width `d=64` 2-layer GELU MLP scoring `(E_u, E_v, E_pool, op_emb)`
        and `(E_u, E_v, rel_emb)` with zero shared `d x d` basis and zero algebraic transpose.
  - Shared `DeltaHead`, `SnapHead`, `DAVI` `DistanceMLP`, diagonal Laplace covariances,
    optional internal `HyperoctahedralBelief` for rotated continuous reward frames, and
    `< 5 MiB` uncompressed `PI01` binary checkpoint serialization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import json
import math
import random
import struct
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.general_core.types import (
    ActionCall,
    RelState,
    derived_rel_adj_any,
    derived_rel_adj_neg,
    derived_rel_adj_pos,
    derived_rel_same_coord,
    is_derived_rel,
)
from .role_aligner import (
    ATTR_ROLE_EGO_CYCLIC,
    OP_ROLE_TRANS_SINGLE,
    RoleAligner,
    StreamScopeDetector,
    StreamSymbolTable,
    VIRTUAL_PRES_ATTACH_REL,
)

PERSISTENT_BUDGET_BYTES = 5_242_880  # 5 MiB strict cap
PI02_MAGIC = b"PI02"
PI01_MAGIC = PI02_MAGIC  # alias for internal compatibility
N_MAX_ENTITIES = 64
PZ_DIM = 40  # 4 attrs * 8 vals (32) + is_focal (1) + has_coord (1) + cont_summary (6)
F_DYN = 48   # 8 direct edge slots + 24 V1 predicate slots + 16 V2 latent/history slots
DELTA_DIM = 6
MAX_ATTR_CHANNELS = 4
MAX_VAL_BUCKETS = 8
MAX_PRED_SLOTS = 24
MAX_LATENT_SLOTS = 16
MAX_CORE_SLOTS = 192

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
    d = max(1, int(df))
    if d in _CHI2_Q25_TABLE:
        return _CHI2_Q25_TABLE[d]
    k = 2.0 / (9.0 * d)
    return float(d * max(1e-6, 1.0 - k - 0.67448975 * math.sqrt(k)) ** 3)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(40.0, x)))
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def l2_norm_np(x: np.ndarray) -> np.ndarray:
    nrm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x / np.maximum(nrm, 1e-8)


def logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(np.clip(x - m, -60.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


# =============================================================================
# Continuous Noise Scrambler & Unit-Step Spatial Adjacency Helper
# =============================================================================


class NoisySensoryScrambler:
    """Adds deterministic i.i.d. N(0, sigma^2 I) noise to continuous fibers in RelState."""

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
            noisy_cont[eid] = {
                fid: tuple(float(x + self._rng.gauss(0.0, self.sigma)) for x in vec)
                for fid, vec in cd.items()
            }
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


def compute_coord_adj_edges(
    entities: tuple[int, ...],
    z_mean: dict[int, dict[int, np.ndarray]],
    pres: dict[int, dict[int, float]],
    coord_fibers: tuple[int, ...],
    *,
    tol: float = 0.35,
) -> frozenset[tuple[int, int, int]]:
    """Disclosed Euclidean unit-step spatial adjacency helper on `coord_fibers` (§0.1).

    Emits strictly `derived_rel_same_coord`, `derived_rel_adj_pos`, `derived_rel_adj_neg`,
    and `derived_rel_adj_any` from `src/general_core/types.py`.
    """
    if not coord_fibers:
        return frozenset()
    edges: list[tuple[int, int, int]] = []
    for fslot, fid in enumerate(coord_fibers):
        pts: list[tuple[int, tuple[int, ...], np.ndarray]] = []
        grid: dict[tuple[int, ...], list[int]] = {}
        dim = 0
        for e in entities:
            if pres.get(e, {}).get(fid, 0.0) < 0.5:
                continue
            vec = z_mean.get(e, {}).get(fid)
            if vec is None or len(vec) == 0:
                continue
            if dim == 0:
                dim = len(vec)
            if len(vec) != dim:
                continue
            iv = tuple(int(round(float(x))) for x in vec)
            pts.append((e, iv, vec))
            grid.setdefault(iv, []).append(e)
        if len(pts) < 2:
            continue
        r_same = derived_rel_same_coord(fslot)
        r_any = derived_rel_adj_any(fslot)
        r_pos = [derived_rel_adj_pos(fslot, k) for k in range(dim)]
        r_neg = [derived_rel_adj_neg(fslot, k) for k in range(dim)]
        for e, iv, vec in pts:
            for o in grid.get(iv, ()):
                if o != e:
                    ov = z_mean[o][fid]
                    if float(np.max(np.abs(ov - vec))) <= tol:
                        edges.append((e, r_same, o))
            for k in range(dim):
                plus = iv[:k] + (iv[k] + 1,) + iv[k + 1 :]
                for o in grid.get(plus, ()):
                    ov = z_mean[o][fid]
                    diff = ov - vec
                    if abs(float(diff[k]) - 1.0) <= tol and all(
                        abs(float(diff[j])) <= tol for j in range(dim) if j != k
                    ):
                        edges.append((e, r_pos[k], o))
                        edges.append((e, r_any, o))
                minus = iv[:k] + (iv[k] - 1,) + iv[k + 1 :]
                for o in grid.get(minus, ()):
                    ov = z_mean[o][fid]
                    diff = ov - vec
                    if abs(float(diff[k]) + 1.0) <= tol and all(
                        abs(float(diff[j])) <= tol for j in range(dim) if j != k
                    ):
                        edges.append((e, r_neg[k], o))
                        edges.append((e, r_any, o))
    return frozenset(edges)


# =============================================================================
# BeliefSlotState & Three-Signal Perceptual Filter
# =============================================================================


@dataclass
class BeliefSlotState:
    """Belief-augmented slot state `(S_obs, P_inv(S), b_lat)` (§2.2.1)."""

    entities: tuple[int, ...]
    focal_entities: tuple[int, ...]
    alive: dict[int, float]
    pres: dict[int, dict[int, float]]
    disc: dict[int, dict[int, int]]
    z_mean: dict[int, dict[int, np.ndarray]]
    z_var: dict[int, dict[int, float]]
    base_edges: frozenset[tuple[int, int, int]]
    coord_adj_edges: frozenset[tuple[int, int, int]]
    coord_fibers: tuple[int, ...]
    sigma_obs_sq: dict[int, float]
    scope_id: int
    raw_state: RelState
    active_predicates: frozenset[tuple[int, int, int]] = frozenset()
    latent_beliefs: dict[tuple[int, int], float] = field(default_factory=dict)
    recent_history: tuple[tuple[int, int], ...] = ()
    contact_graph: frozenset[tuple[int, int]] = frozenset()

    @property
    def edges(self) -> frozenset[tuple[int, int, int]]:
        return self.base_edges | self.coord_adj_edges


@dataclass
class ThreeSignalOutput:
    w_change: float
    q_assign: dict[int, float]
    assigned_mode: int
    s_surprise: float
    changed_entities: tuple[int, ...]
    observed_delta: dict[str, Any]
    trial_reset: bool = False


class PerceptualFilter:
    """Bias-corrected observation-noise tracker and Kalman/three-signal filter."""

    def __init__(self, *, ema_alpha: float = 0.15, max_entities: int = N_MAX_ENTITIES) -> None:
        self.ema_alpha = float(ema_alpha)
        self.max_entities = int(max_entities)
        self.sigma_obs_sq: dict[int, float] = {}
        self._noise_obs_count: dict[int, int] = {}
        self._prev_raw_cont: dict[int, dict[int, np.ndarray]] = {}
        self._belief_mean: dict[int, dict[int, np.ndarray]] = {}
        self._belief_var: dict[int, dict[int, float]] = {}
        self._last_slot: BeliefSlotState | None = None

    def episode_reset(self) -> None:
        self._prev_raw_cont.clear()
        self._belief_mean.clear()
        self._belief_var.clear()
        self._last_slot = None

    def _update_noise_est(self, state: RelState) -> None:
        if not self._prev_raw_cont:
            return
        # Discrete multi-trial `maximize_reward` scopes without spatial `coord_fibers` experience
        # inter-trial entity respawns rather than continuous sensor jitter — skip noise estimation.
        if (not state.coord_fibers) and any(g.kind == "maximize_reward" for g in state.goal):
            return
        per_fiber: dict[int, list[tuple[float, int]]] = {}
        for eid in state.entities[: self.max_entities]:
            pf = self._prev_raw_cont.get(eid)
            cf = state.cont_attrs.get(eid)
            if not pf or not cf:
                continue
            for fid, vec in cf.items():
                pvec = pf.get(fid)
                if pvec is None or len(pvec) != len(vec) or not vec:
                    continue
                arr = np.asarray(vec, dtype=np.float64)
                diff = arr - pvec
                per_fiber.setdefault(fid, []).append((0.5 * float(np.dot(diff, diff)), len(vec)))
        for fid, pairs in per_fiber.items():
            if len(pairs) < 2:
                continue
            vals = sorted(p[0] for p in pairs)
            # If even the smallest entity displacement is a large discrete jump (`0.5*||dx||^2 > 0.25`,
            # i.e. `||dx|| > 0.71`), this is a global respawn/trial-reset, NOT Gaussian sensor jitter!
            if vals[0] > 0.25:
                continue
            dim = pairs[0][1]
            q25 = vals[max(0, min(len(vals) - 1, int(0.25 * (len(vals) - 1))))]
            est_sq = q25 / chi2_q25(dim)
            if est_sq < 1e-8:
                est_sq = 0.0
            cnt = self._noise_obs_count.get(fid, 0)
            if cnt == 0:
                self.sigma_obs_sq[fid] = est_sq
            else:
                self.sigma_obs_sq[fid] = (1.0 - self.ema_alpha) * self.sigma_obs_sq.get(fid, est_sq) + self.ema_alpha * est_sq
            self._noise_obs_count[fid] = cnt + 1

    def ingest(self, state: RelState, *, scope_id: int) -> BeliefSlotState:
        if self._last_slot is not None and self._last_slot.raw_state is state and self._last_slot.scope_id == scope_id:
            return self._last_slot
        self._update_noise_est(state)

        ents = tuple(state.entities[: self.max_entities])
        alive = {e: 1.0 for e in ents}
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
            pm_e = self._belief_mean.get(e, {})
            pv_e = self._belief_var.get(e, {})
            for fid in known_fibers:
                if fid in cd and len(cd[fid]) > 0:
                    pres[e][fid] = 1.0
                    obs = np.asarray(cd[fid], dtype=np.float64)
                    new_raw_cont[e][fid] = obs
                    r_sq = self.sigma_obs_sq.get(fid, 0.0)
                    if fid not in pm_e or pm_e[fid].shape != obs.shape:
                        z_mean[e][fid] = obs.copy()
                        z_var[e][fid] = max(1e-6, r_sq)
                    else:
                        pm = pm_e[fid]
                        pv = pv_e.get(fid, max(1e-6, r_sq))
                        diff = obs - pm
                        d2 = float(np.dot(diff, diff))
                        dim = len(obs)
                        denom = max(1e-6, pv + r_sq)
                        chi_stat = d2 / denom
                        jump_thresh = max(1e-4, dim + 2.4 * math.sqrt(2.0 * dim))
                        min_jump_d = 3.6 * math.sqrt(max(0.0, r_sq))
                        is_jump = (r_sq <= 1e-7 and d2 > 1e-6) or (
                            r_sq > 1e-7 and chi_stat > jump_thresh and math.sqrt(d2) >= min_jump_d
                        )
                        if is_jump or r_sq <= 1e-8:
                            z_mean[e][fid] = obs.copy()
                            z_var[e][fid] = max(1e-6, r_sq)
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
        coord_adj = compute_coord_adj_edges(ents, z_mean, pres, tuple(state.coord_fibers))
        slot = BeliefSlotState(
            entities=ents,
            focal_entities=tuple(state.focal_entities),
            alive=alive,
            pres=pres,
            disc=disc,
            z_mean=z_mean,
            z_var=z_var,
            base_edges=base_edges,
            coord_adj_edges=coord_adj,
            coord_fibers=tuple(state.coord_fibers),
            sigma_obs_sq=dict(self.sigma_obs_sq),
            scope_id=int(scope_id),
            raw_state=state,
        )
        self._last_slot = slot
        return slot

    def extract_observed_delta(
        self,
        prev_slot: BeliefSlotState,
        next_slot: BeliefSlotState,
    ) -> tuple[float, tuple[int, ...], dict[str, Any], bool]:
        changed_ents: set[int] = set()
        disc_changes: list[tuple[int, int, int | None, int | None]] = []
        cont_changes: list[tuple[int, int, np.ndarray, float]] = []
        struct_changes: list[tuple[str, Any]] = []

        prev_set = set(prev_slot.entities)
        next_set = set(next_slot.entities)
        del_ents = sorted(prev_set - next_set)
        add_ents = sorted(next_set - prev_set)
        for e in del_ents:
            changed_ents.add(e)
            struct_changes.append(("alive_del", e))
        for e in add_ents:
            changed_ents.add(e)
            struct_changes.append(("alive_add", e))

        for s, r, d in sorted(next_slot.base_edges - prev_slot.base_edges):
            changed_ents.add(s)
            struct_changes.append(("edge_add", (s, r, d)))
        for s, r, d in sorted(prev_slot.base_edges - next_slot.base_edges):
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
                    v0 = prev_slot.z_mean.get(e, {}).get(fid)
                    v1 = next_slot.z_mean.get(e, {}).get(fid)
                    if v0 is not None and v1 is not None and v0.shape == v1.shape:
                        dvec = v1 - v0
                        norm = float(np.linalg.norm(dvec))
                        r_sq = next_slot.sigma_obs_sq.get(fid, 0.0)
                        min_step = max(0.15, 3.6 * math.sqrt(max(0.0, r_sq)))
                        if norm >= min_step:
                            changed_ents.add(e)
                            maha = float(np.dot(dvec, dvec) / max(1e-6, r_sq + prev_slot.z_var.get(e, {}).get(fid, 1e-6)))
                            cont_changes.append((e, fid, dvec, maha))
                            max_cont_w = max(max_cont_w, 1.0)

        # Detect multi-entity inter-trial respawn (e.g. SymbolicAlchemy trial boundary, done=False):
        # (a) Entity replacement (`del_ents >= 2 and add_ents >= 2`),
        # (b) Multi-entity respawn in a non-spatial world (`len(add_ents) >= 2`), OR
        # (c) Multiple continuous entities shifting simultaneously in a non-spatial `maximize_reward` world.
        is_max_rew = any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal)
        trial_reset = False
        if len(del_ents) >= 2 and len(add_ents) >= 2:
            trial_reset = True
        elif not prev_slot.coord_fibers and len(add_ents) >= 2:
            trial_reset = True
        elif is_max_rew and not prev_slot.coord_fibers and len({e for e, *_ in cont_changes}) >= 2:
            trial_reset = True

        w_change = 1.0 if (disc_changes or struct_changes or max_cont_w > 0.5) else 0.0
        obs_delta = {
            "disc": disc_changes,
            "cont": cont_changes,
            "struct": struct_changes,
        }
        return w_change, tuple(sorted(changed_ents)), obs_delta, trial_reset


# =============================================================================
# Optional Internal Continuous-Frame Estimator (`HyperoctahedralBelief`)
# =============================================================================


class HyperoctahedralBelief:
    """Internal B_m rotated-frame continuous reward estimator (§2.6.1)."""

    def __init__(self, dim: int = 3) -> None:
        self.dim = int(dim)
        perms = list(itertools.permutations(range(self.dim)))
        signs = list(itertools.product((-1, 1), repeat=self.dim))
        self.elements = [(p, s) for p in perms for s in signs]
        self._perm_idx = np.asarray([p for p, _ in self.elements], dtype=np.int64)
        self._signs = np.asarray([s for _, s in self.elements], dtype=np.float64)
        self._offset = 0.5 * (1.0 - self._signs)

        self.persistent_w = np.zeros(self.dim, dtype=np.float64)
        self.persistent_bias = 0.0
        self.persistent_bonus = 0.0
        self.persistent_obs_count = 0
        self.episodes_seen = 0
        self._persistent_samples: list[tuple[np.ndarray, float]] = []

        # Optional general monotone/piecewise-linear reward readout on a 1D auxiliary scalar fiber
        # (PAV isotonic regression, calibrated online via R^2 >= 0.80 — zero domain constants!)
        self.aux_knots: list[tuple[float, float]] = []
        self.aux_r2 = 0.0
        self.aux_obs_count = 0
        self._aux_samples: list[tuple[float, float]] = []

        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self._subspace_axes_fitted = 0
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.axis_edge_len = np.full(self.dim, 2.0, dtype=np.float64)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points: list[np.ndarray] = []
        self._ep_rewards: list[tuple[np.ndarray, float]] = []
        self._ep_aux_points: list[tuple[np.ndarray, float]] = []

    def episode_reset(self) -> None:
        if self._ep_rewards:
            self.episodes_seen += 1
        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self._subspace_axes_fitted = 0
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.axis_edge_len = np.full(self.dim, 2.0, dtype=np.float64)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points.clear()
        self._ep_rewards.clear()
        self._ep_aux_points.clear()

    def to_unit_coords(self, z_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            p = np.zeros(self.dim, dtype=np.float64)
            p[: len(arr)] = arr
            arr = p
        z_rot = self.U_ep.T @ arr[: self.dim]
        span = np.maximum(0.5, self.stop_max - self.stop_min)
        return np.clip((z_rot - self.stop_min) / span, 0.0, 1.0)

    def _reflect_all(self, t_unit: np.ndarray) -> np.ndarray:
        return self._offset + self._signs * t_unit[self._perm_idx]

    def _predict_canonical_batch(self, T_mat: np.ndarray) -> np.ndarray:
        is_top = np.all(T_mat > 0.72, axis=-1).astype(np.float64)
        return T_mat @ self.persistent_w + self.persistent_bias + self.persistent_bonus * is_top

    def observe_point(self, z_raw: np.ndarray, *, aux_val: float | None = None) -> None:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        self._ep_points.append(p)
        if aux_val is not None:
            if not any(float(np.linalg.norm(p - prev_p)) < 0.15 for prev_p, _ in self._ep_aux_points[-24:]):
                self._ep_aux_points.append((p, float(aux_val)))
                if len(self._ep_aux_points) > 24:
                    self._ep_aux_points = self._ep_aux_points[-24:]
        z_rot = self.U_ep.T @ p
        if len(self._ep_points) == 1:
            self.stop_min = z_rot - 1.0
            self.stop_max = z_rot + 1.0
        else:
            self.stop_min = np.minimum(self.stop_min, z_rot)
            self.stop_max = np.maximum(self.stop_max, z_rot)
        if aux_val is not None and self.aux_obs_count >= 4 and self.aux_r2 >= 0.80 and self.persistent_obs_count >= 3:
            self._recompute_posterior()

    def predict_aux_reward(self, aux_val: float) -> tuple[float, float]:
        """Return `(predicted_reward, r2)` via piecewise-linear interpolation on PAV isotonic knots (if R^2 >= 0.80)."""
        if self.aux_obs_count < 4 or self.aux_r2 < 0.80 or len(self.aux_knots) < 2:
            return 0.0, 0.0
        x = float(aux_val)
        knots = self.aux_knots
        if x <= knots[0][0]:
            return float(knots[0][1]), float(self.aux_r2)
        if x >= knots[-1][0]:
            return float(knots[-1][1]), float(self.aux_r2)
        for i in range(len(knots) - 1):
            x0, y0 = knots[i]
            x1, y1 = knots[i + 1]
            if x0 <= x <= x1:
                if abs(x1 - x0) < 1e-8:
                    return float(0.5 * (y0 + y1)), float(self.aux_r2)
                t = (x - x0) / (x1 - x0)
                return float(y0 + t * (y1 - y0)), float(self.aux_r2)
        return float(knots[-1][1]), float(self.aux_r2)

    @staticmethod
    def _pav_isotonic(xs: list[float], ys: list[float], ws: list[float], *, increasing: bool = True) -> list[tuple[float, float]]:
        """Weighted Pool-Adjacent-Violators isotonic regression returning monotone `(x_knot, y_hat)` pairs."""
        # Blocks: [sum_wy, sum_w, indices]
        blocks: list[list[Any]] = []
        sign = 1.0 if increasing else -1.0
        for idx, (y_i, w_i) in enumerate(zip(ys, ws)):
            blocks.append([sign * y_i * w_i, w_i, [idx]])
            while len(blocks) >= 2:
                m_prev = blocks[-2][0] / max(1e-12, blocks[-2][1])
                m_cur = blocks[-1][0] / max(1e-12, blocks[-1][1])
                if m_prev > m_cur:
                    b2 = blocks.pop()
                    blocks[-1][0] += b2[0]
                    blocks[-1][1] += b2[1]
                    blocks[-1][2].extend(b2[2])
                else:
                    break
        out: list[tuple[float, float]] = []
        for s_wy, s_w, idxs in blocks:
            y_val = sign * (s_wy / max(1e-12, s_w))
            for idx in idxs:
                out.append((xs[idx], y_val))
        return out

    def _fit_aux_regression(self) -> None:
        if len(self._aux_samples) < 4:
            return
        recent = self._aux_samples[-128:]
        # Bucket by quantized scalar value (0.01 resolution) to collapse exact repeated observations
        buckets: dict[float, list[float]] = {}
        for x_raw, y_raw in recent:
            xb = round(float(x_raw), 2)
            buckets.setdefault(xb, []).append(float(y_raw))
        if len(buckets) < 2:
            self.aux_r2 = 0.0
            self.aux_knots = []
            return
        xs_s = sorted(buckets.keys())
        ys_s = [sum(buckets[x]) / float(len(buckets[x])) for x in xs_s]
        ws_s = [float(len(buckets[x])) for x in xs_s]
        all_y = np.asarray([y for _, y in recent], dtype=np.float64)
        my = float(np.mean(all_y))
        ss_tot = float(np.sum((all_y - my) ** 2))
        if ss_tot < 1e-8:
            self.aux_r2 = 0.0
            self.aux_knots = []
            return

        best_r2 = 0.0
        best_knots: list[tuple[float, float]] = []
        for inc in (True, False):
            knots = self._pav_isotonic(xs_s, ys_s, ws_s, increasing=inc)
            # Compute piecewise-linear R^2 on all samples
            k_map = {round(kx, 2): ky for kx, ky in knots}
            ss_res = sum((y_r - k_map[round(float(x_r), 2)]) ** 2 for x_r, y_r in recent)
            r2 = max(0.0, 1.0 - ss_res / ss_tot)
            # Anti-overfitting guard: when every observation has a unique x (no repeated buckets yet),
            # require at least 5 samples and strong Spearman rank monotonicity (|rho| >= 0.85)!
            if len(buckets) == len(recent):
                if len(recent) < 5:
                    r2 = min(r2, 0.5)
                else:
                    xr = np.argsort(np.argsort([x for x, _ in recent])).astype(np.float64)
                    yr = np.argsort(np.argsort([y for _, y in recent])).astype(np.float64)
                    cx = xr - np.mean(xr)
                    cy = yr - np.mean(yr)
                    denom = math.sqrt(float(np.sum(cx * cx) * np.sum(cy * cy)))
                    rho = abs(float(np.sum(cx * cy)) / max(1e-8, denom))
                    if rho < 0.85:
                        r2 = min(r2, 0.5)
            if r2 > best_r2:
                best_r2 = r2
                best_knots = knots

        # Cap persisted knots to <= 12 evenly spaced summary knots if continuous
        if len(best_knots) > 12:
            idxs = np.linspace(0, len(best_knots) - 1, 12, dtype=int)
            best_knots = [best_knots[int(i)] for i in idxs]
        self.aux_knots = [(round(float(kx), 4), round(float(ky), 4)) for kx, ky in best_knots]
        self.aux_r2 = float(best_r2)
        self.aux_obs_count = len(self._aux_samples)

    def _refresh_bounds(self) -> None:
        if not self._ep_points:
            return
        proj = np.stack([self.U_ep.T @ p for p in self._ep_points], axis=0)
        pmin = np.min(proj, axis=0)
        pmax = np.max(proj, axis=0)
        for r in range(self.dim):
            el = max(0.5, float(self.axis_edge_len[r]))
            if (pmax[r] - pmin[r]) < 0.4 * el:
                mid = 0.5 * (pmin[r] + pmax[r])
                # For origin-centered rotated cubes where all observed stones share one face on axis r,
                # snap the face to 0.0 or 1.0 instead of mapping it to 0.5!
                if abs(mid) >= 0.30 * el:
                    if mid > 0.0:
                        self.stop_min[r] = mid - el
                        self.stop_max[r] = mid
                    else:
                        self.stop_min[r] = mid
                        self.stop_max[r] = mid + el
                else:
                    self.stop_min[r] = min(pmin[r], mid - 0.5 * el)
                    self.stop_max[r] = max(pmax[r], mid + 0.5 * el)
            else:
                self.stop_min[r] = pmin[r]
                self.stop_max[r] = pmax[r]

    def fit_orthogonal_subspace(
        self,
        deltas: list[np.ndarray],
        *,
        antipodal_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        cand: list[np.ndarray] = []
        if antipodal_pairs:
            for d1, d2 in antipodal_pairs:
                v = 0.5 * (np.asarray(d1, dtype=np.float64)[: self.dim] - np.asarray(d2, dtype=np.float64)[: self.dim])
                if len(v) == self.dim and float(np.linalg.norm(v)) > 0.15:
                    cand.append(v)
        for d in deltas:
            arr = np.asarray(d, dtype=np.float64)[: self.dim]
            if len(arr) == self.dim and float(np.linalg.norm(arr)) > 0.15:
                cand.append(arr)
        if not cand:
            return
        axes: list[np.ndarray] = []
        lens: list[float] = []
        for v in cand:
            vn = float(np.linalg.norm(v))
            rem = v / max(1e-8, vn)
            for a in axes:
                rem = rem - float(np.dot(rem, a)) * a
            rn = float(np.linalg.norm(rem))
            if rn > 0.35:
                axes.append(rem / rn)
                lens.append(vn)
                if len(axes) == self.dim:
                    break
        n_obs_axes = len(axes)
        default_len = float(np.mean(lens)) if lens else 2.0
        for k in range(self.dim):
            if len(axes) >= self.dim:
                break
            e = np.zeros(self.dim, dtype=np.float64)
            e[k] = 1.0
            for a in axes:
                e = e - float(np.dot(e, a)) * a
            rn = float(np.linalg.norm(e))
            if rn > 1e-6:
                axes.append(e / rn)
                lens.append(default_len)
        if len(axes) == self.dim:
            self.U_ep = np.stack(axes, axis=1)
            self._subspace_axes_fitted = max(self._subspace_axes_fitted, n_obs_axes)
            self.axis_edge_len = np.array(lens[: self.dim], dtype=np.float64)
            self._refresh_bounds()
            if (self.episodes_seen == 0 or self.persistent_obs_count < 4) and len(self._ep_rewards) >= 2:
                self._refit_initial_gauge()
            else:
                self._recompute_posterior()

    def _fit_canonical_weights(self) -> None:
        if len(self._persistent_samples) < 3:
            return
        samples = self._persistent_samples[-128:]
        non_top = [(ta, rw) for ta, rw in samples if not bool(np.all(ta > 0.72))]
        top = [(ta, rw) for ta, rw in samples if bool(np.all(ta > 0.72))]
        # Two-stage non-negative canonical fit: NEVER fold `all(ta > 0.72)` top-corner bonus
        # samples into linear `w` when any non-top sample exists (prevents linear overfit ~10x!).
        if len(non_top) >= 2:
            Xa = np.asarray([np.concatenate([ta, np.array([1.0])]) for ta, _ in non_top], dtype=np.float64)
            ya = np.asarray([rw for _, rw in non_top], dtype=np.float64)
            reg_w = 1.5 if len(non_top) < 3 else (0.25 if len(non_top) < 8 else 0.08)
            reg = reg_w * np.eye(self.dim + 1, dtype=np.float64)
            reg[self.dim, self.dim] = 1e-4
            sol = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ ya)
            w = np.maximum(0.0, sol[: self.dim])
            bias = float(np.mean(ya - Xa[:, : self.dim] @ w))
        elif len(non_top) == 1:
            # Gentle positive linear slope prior until >= 2 non-top vertices are observed
            w = np.full(self.dim, 1.5, dtype=np.float64)
            bias = float(non_top[0][1] - float(np.dot(non_top[0][0], w)))
        else:
            Xa = np.asarray([np.concatenate([ta, np.array([1.0])]) for ta, _ in samples], dtype=np.float64)
            ya = np.asarray([rw for _, rw in samples], dtype=np.float64)
            reg = 1.0 * np.eye(self.dim + 1, dtype=np.float64)
            reg[self.dim, self.dim] = 1e-4
            sol = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ ya)
            w = np.maximum(0.0, sol[: self.dim])
            bias = float(np.mean(ya - Xa[:, : self.dim] @ w))
        bonus = 0.0
        if len(top) >= 1 and len(non_top) >= 1:
            top_resids = [rw - (float(np.dot(ta, w)) + bias) for ta, rw in top]
            bonus = max(0.0, float(np.mean(top_resids)))
        self.persistent_w = w
        self.persistent_bias = bias
        self.persistent_bonus = bonus

    def _refit_initial_gauge(self) -> None:
        if len(self._ep_rewards) < 2:
            return
        ts = np.stack([self.to_unit_coords(pt) for pt, _ in self._ep_rewards], axis=0)
        rs = np.asarray([rw for _, rw in self._ep_rewards], dtype=np.float64)
        Xa = np.concatenate([ts, np.ones((len(ts), 1), dtype=np.float64)], axis=1)
        reg = 0.1 * np.eye(self.dim + 1, dtype=np.float64)
        reg[-1, -1] = 1e-4
        w_raw = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ rs)[: self.dim]
        best_t = ts[int(np.argmax(rs))]
        perm0 = tuple(int(i) for i in np.argsort(-np.abs(w_raw)))
        signs0 = tuple(
            1 if (w_raw[perm0[r]] > 0.15 or (abs(w_raw[perm0[r]]) <= 0.15 and best_t[perm0[r]] >= 0.5)) else -1
            for r in range(self.dim)
        )
        aligned = []
        for pt, rw in self._ep_rewards:
            tu = self.to_unit_coords(pt)
            ta = np.array([0.5 * (1.0 - signs0[r]) + signs0[r] * tu[perm0[r]] for r in range(self.dim)], dtype=np.float64)
            aligned.append((ta, float(rw)))
        if self.episodes_seen == 0 or not self._persistent_samples:
            self._persistent_samples = aligned
        else:
            self._persistent_samples.append(aligned[-1])
        self.persistent_obs_count = len(self._persistent_samples)
        self._fit_canonical_weights()
        self._recompute_posterior()

    def _recompute_posterior(self, sigma_r: float = 1.2) -> None:
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        if self.persistent_obs_count < 3:
            return
        if not self._ep_rewards and not (self._ep_aux_points and self.aux_obs_count >= 4 and self.aux_r2 >= 0.80):
            return
        inv_2s2 = 0.5 / (sigma_r * sigma_r)
        for p, rw in self._ep_rewards:
            T_all = self._reflect_all(self.to_unit_coords(p))
            preds = self._predict_canonical_batch(T_all)
            errs = rw - preds
            self.log_post -= (errs * errs) * inv_2s2
        # Soft pseudo-evidence from calibrated monotone auxiliary scalar fiber (even when 1D axis fitted!)
        if self._ep_aux_points and self.aux_obs_count >= 4 and self.aux_r2 >= 0.80 and self._subspace_axes_fitted >= 1:
            inv_2s2_aux = 0.5 / (1.8 * 1.8)
            for p, av in self._ep_aux_points:
                rw_hat, _ = self.predict_aux_reward(av)
                T_all = self._reflect_all(self.to_unit_coords(p))
                preds = self._predict_canonical_batch(T_all)
                errs = rw_hat - preds
                self.log_post -= (errs * errs) * inv_2s2_aux
        self.log_post -= float(np.max(self.log_post))

    def observe_reward(self, z_raw: np.ndarray, reward: float, *, aux_val: float | None = None) -> None:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        if aux_val is not None:
            self._aux_samples.append((float(aux_val), float(reward)))
            if len(self._aux_samples) > 128:
                self._aux_samples = self._aux_samples[-128:]
            self._fit_aux_regression()
        self.observe_point(p, aux_val=aux_val)
        self._ep_rewards.append((p, float(reward)))
        if self.episodes_seen == 0 or self.persistent_obs_count < 4:
            self._refit_initial_gauge()
        else:
            self._recompute_posterior()
            probs = np.exp(self.log_post - float(np.max(self.log_post)))
            probs /= max(1e-12, float(np.sum(probs)))
            best_i = int(np.argmax(probs))
            # Permutation-invariant top-corner polarity confidence (handles symmetric w = [w, w, w]!)
            best_signs = self.elements[best_i][1]
            pol_mass = float(sum(probs[idx] for idx, (_p, s) in enumerate(self.elements) if s == best_signs))
            # Only update persistent canonical samples once this episode's orthogonal cube axes are fitted!
            if self._subspace_axes_fitted >= 2 and (pol_mass >= 0.45 or float(probs[best_i]) >= 0.15):
                tu = self.to_unit_coords(p)
                perm, signs = self.elements[best_i]
                ta = np.array([0.5 * (1.0 - signs[r]) + signs[r] * tu[perm[r]] for r in range(self.dim)], dtype=np.float64)
                self._persistent_samples.append((ta, float(reward)))
                if len(self._persistent_samples) > 128:
                    self._persistent_samples = self._persistent_samples[-128:]
                self.persistent_obs_count = len(self._persistent_samples)
                self._fit_canonical_weights()
                self._recompute_posterior()

    def expected_reward(self, z_raw: np.ndarray) -> float:
        if self.persistent_obs_count >= 3:
            probs = np.exp(self.log_post - float(np.max(self.log_post)))
            probs /= max(1e-12, float(np.sum(probs)))
            T_all = self._reflect_all(self.to_unit_coords(z_raw))
            preds = self._predict_canonical_batch(T_all)
            return float(np.dot(probs, preds))
        if self._ep_rewards:
            arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)[: self.dim]
            best_d = 1e9
            best_r = 0.0
            for pt, rw in self._ep_rewards:
                d = float(np.linalg.norm(arr - pt))
                if d < best_d:
                    best_d = d
                    best_r = rw
            return best_r if best_d < 0.6 else 0.0
        return 0.0

    def top_polarity_confidence(self) -> float:
        """Permutation-invariant posterior mass on the most likely top-corner sign polarity."""
        if self.persistent_obs_count < 3 or (not self._ep_rewards and not (self._ep_aux_points and self.aux_r2 >= 0.80 and self._subspace_axes_fitted >= 1)):
            return 0.0
        probs = np.exp(self.log_post - float(np.max(self.log_post)))
        probs /= max(1e-12, float(np.sum(probs)))
        best_i = int(np.argmax(probs))
        best_signs = self.elements[best_i][1]
        return float(sum(probs[idx] for idx, (_p, s) in enumerate(self.elements) if s == best_signs))

    def max_possible_reward(self) -> float:
        if self.persistent_obs_count >= 3:
            top = np.ones((1, self.dim), dtype=np.float64)
            return float(max(1.0, self._predict_canonical_batch(top)[0]))
        if self.aux_r2 >= 0.80 and self.aux_knots:
            return float(max(1.0, max(ky for _, ky in self.aux_knots)))
        if self._ep_rewards:
            return float(max(1.0, max(r for _, r in self._ep_rewards)))
        return 15.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "persistent_w": [round(float(x), 6) for x in self.persistent_w.tolist()],
            "persistent_bias": round(float(self.persistent_bias), 6),
            "persistent_bonus": round(float(self.persistent_bonus), 6),
            "persistent_obs_count": int(self.persistent_obs_count),
            "episodes_seen": int(self.episodes_seen),
            "aux_knots": [[round(float(kx), 4), round(float(ky), 4)] for kx, ky in self.aux_knots],
            "aux_r2": round(float(self.aux_r2), 6),
            "aux_obs_count": int(self.aux_obs_count),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HyperoctahedralBelief":
        hb = cls(dim=int(d["dim"]))
        hb.persistent_w = np.asarray(d["persistent_w"], dtype=np.float64)
        hb.persistent_bias = float(d["persistent_bias"])
        hb.persistent_bonus = float(d["persistent_bonus"])
        hb.persistent_obs_count = int(d["persistent_obs_count"])
        hb.episodes_seen = int(d.get("episodes_seen", 0))
        hb.aux_knots = [(float(p[0]), float(p[1])) for p in d.get("aux_knots", ())]
        hb.aux_r2 = float(d.get("aux_r2", 0.0))
        hb.aux_obs_count = int(d.get("aux_obs_count", 0))
        return hb


# =============================================================================
# Dual-Backend Neural Modules (`Views3` vs. `SimpleMLP`) + Auxiliary Heads
# =============================================================================


class SensoryAdapter(nn.Module):
    def __init__(self, pz: int, d: int, kind: str = "lin", seed: int = 0) -> None:
        super().__init__()
        self.pz = int(pz)
        self.d = int(d)
        self.kind = kind
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(pz, d, generator=g) / math.sqrt(max(1, pz)))
        self.b = nn.Parameter(torch.zeros(d))
        if kind == "nl":
            self.W1 = nn.Parameter(torch.randn(pz, d, generator=g) / math.sqrt(max(1, pz)))
            self.b1 = nn.Parameter(torch.zeros(d))
            self.W2 = nn.Parameter(torch.randn(d, d, generator=g) / math.sqrt(max(1, d)))
            self.b2 = nn.Parameter(torch.zeros(d))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        lin = F.normalize(z @ self.W + self.b, dim=-1, eps=1e-8)
        if self.kind != "nl":
            return lin
        nl = F.normalize(torch.relu(z @ self.W1 + self.b1) @ self.W2 + self.b2, dim=-1, eps=1e-8)
        return F.normalize(lin + nl, dim=-1, eps=1e-8)


class Views3SingleView(nn.Module):
    def __init__(self, kind: str, *, d: int = 64, k: int = 4, h: int = 32, pz: int = PZ_DIM, seed: int = 0) -> None:
        super().__init__()
        self.kind = kind
        self.d = int(d)
        self.k = int(k)
        self.h = int(h)
        self.pz = int(pz)
        g = torch.Generator().manual_seed(seed)
        self.sensory = SensoryAdapter(pz, d, kind=kind, seed=seed + 17)
        self.B = nn.Parameter(torch.randn(h, d, d, generator=g) / math.sqrt(d))
        self.kcode = nn.Parameter(torch.empty((0, k, 2 * h), dtype=torch.float32))
        self.kbias = nn.Parameter(torch.empty((0, k), dtype=torch.float32))

    def add_slot(self, seed: int = 0) -> int:
        g = torch.Generator().manual_seed(seed)
        row_c = torch.randn((1, self.k, 2 * self.h), generator=g) / math.sqrt(2.0 * self.h)
        row_b = torch.zeros((1, self.k), dtype=torch.float32)
        with torch.no_grad():
            if self.kcode.shape[0] == 0:
                self.kcode = nn.Parameter(row_c.contiguous())
                self.kbias = nn.Parameter(row_b.contiguous())
            else:
                self.kcode = nn.Parameter(torch.cat([self.kcode.detach(), row_c], dim=0).contiguous())
                self.kbias = nn.Parameter(torch.cat([self.kbias.detach(), row_b], dim=0).contiguous())
        return int(self.kcode.shape[0] - 1)

    def compile_M(self, slot_ids: torch.Tensor | None = None) -> torch.Tensor:
        c = self.kcode if slot_ids is None else self.kcode[slot_ids]
        nr = int(c.shape[0])
        if nr == 0:
            return torch.empty((0, self.k, self.d, self.d), dtype=self.B.dtype)
        rk = nr * self.k
        Bf = self.B.reshape(self.h, self.d * self.d)
        Bb = self.B.transpose(1, 2).contiguous().reshape(self.h, self.d * self.d)
        M = c[..., : self.h].reshape(rk, self.h) @ Bf + c[..., self.h :].reshape(rk, self.h) @ Bb
        return M.reshape(nr, self.k, self.d, self.d).contiguous()


class DynamicViews3Backend(nn.Module):
    """3-view shared-basis bilinear operator core (`d=64, K=4, H=32`)."""

    def __init__(self, *, d: int = 64, k: int = 4, h: int = 32, pz: int = PZ_DIM, seed: int = 0) -> None:
        super().__init__()
        self.d = int(d)
        self.k = int(k)
        self.h = int(h)
        self.pz = int(pz)
        self.views = nn.ModuleList(
            [
                Views3SingleView("lin", d=d, k=k, h=h, pz=pz, seed=seed + 1),
                Views3SingleView("nl", d=d, k=k, h=h, pz=pz, seed=seed + 2),
                Views3SingleView("nl", d=d, k=k, h=h, pz=pz, seed=seed + 3),
            ]
        )
        # Pooler context modulation g_phi(E_v, g_dyn) -> delta_E_v
        g = torch.Generator().manual_seed(seed + 41)
        self.pool_fc1 = nn.Linear(d + F_DYN, d)
        self.pool_fc2 = nn.Linear(d, d)
        with torch.no_grad():
            self.pool_fc1.weight.copy_(torch.randn(d, d + F_DYN, generator=g) / math.sqrt(d + F_DYN))
            self.pool_fc1.bias.zero_()
            self.pool_fc2.weight.copy_(torch.randn(d, d, generator=g) / math.sqrt(d) * 0.2)
            self.pool_fc2.bias.zero_()
        # Per-slot linear readout on F_DYN (jointly trained; zero/random when frozen!)
        self.slot_pool_w = nn.Parameter(torch.empty((0, F_DYN), dtype=torch.float32))
        self.slot_pool_b = nn.Parameter(torch.empty((0,), dtype=torch.float32))

    @property
    def n_slots(self) -> int:
        return int(self.views[0].kcode.shape[0])

    def add_slot(self, seed: int = 0) -> int:
        sid = -1
        for vi, vw in enumerate(self.views):
            sid = vw.add_slot(seed=seed + vi * 97)
        g = torch.Generator().manual_seed(seed + 503)
        rw = torch.randn((1, F_DYN), generator=g) * 0.05
        rb = torch.zeros((1,), dtype=torch.float32)
        with torch.no_grad():
            if self.slot_pool_w.shape[0] == 0:
                self.slot_pool_w = nn.Parameter(rw.contiguous())
                self.slot_pool_b = nn.Parameter(rb.contiguous())
            else:
                self.slot_pool_w = nn.Parameter(torch.cat([self.slot_pool_w.detach(), rw], dim=0).contiguous())
                self.slot_pool_b = nn.Parameter(torch.cat([self.slot_pool_b.detach(), rb], dim=0).contiguous())
        return sid

    def copy_slot_weights(self, src_sid: int, dst_sid: int) -> None:
        with torch.no_grad():
            for vw in self.views:
                vw.kcode[dst_sid].copy_(vw.kcode[src_sid])
                vw.kbias[dst_sid].copy_(vw.kbias[src_sid])
            self.slot_pool_w[dst_sid].copy_(self.slot_pool_w[src_sid])
            self.slot_pool_b[dst_sid].copy_(self.slot_pool_b[src_sid])

    def score_batch_torch(
        self,
        slot_ids: torch.Tensor,
        z_u: torch.Tensor,
        z_v: torch.Tensor,
        g_dyn: torch.Tensor,
    ) -> torch.Tensor:
        """Score `(B,)` pairs `(slot_ids, z_u, z_v, g_dyn)` across all 3 views via grouped unique-slot matmul."""
        B = int(slot_ids.shape[0])
        logits_acc = torch.zeros((B,), dtype=torch.float32)
        uniq_sids, inv_idx = torch.unique(slot_ids, return_inverse=True)
        for vw in self.views:
            eu = vw.sensory(z_u)
            ev = vw.sensory(z_v)
            dv = self.pool_fc2(F.gelu(self.pool_fc1(torch.cat([ev, g_dyn], dim=-1))))
            ev_eff = F.normalize(ev + dv, dim=-1, eps=1e-8)
            M_u = vw.compile_M(uniq_sids)  # (U, K, d, d) — compiles ONLY unique slots!
            M_u_flat = M_u.permute(0, 2, 1, 3).reshape(int(uniq_sids.shape[0]), self.d, self.k * self.d)
            kb_u = vw.kbias[uniq_sids]     # (U, K)
            view_lg = torch.empty((B,), dtype=torch.float32)
            for ui in range(int(uniq_sids.shape[0])):
                mask = inv_idx == ui
                eu_m = eu[mask]
                # Fast BLAS SGEMM: (m, d) @ (d, K*d) -> (m, K, d)
                q = torch.matmul(eu_m, M_u_flat[ui]).reshape(eu_m.shape[0], self.k, self.d)
                s = (q * ev_eff[mask].unsqueeze(1)).sum(dim=-1) + kb_u[ui].unsqueeze(0)
                view_lg[mask] = torch.logsumexp(s, dim=-1)
            logits_acc = logits_acc + view_lg
        pool_lin = (self.slot_pool_w[slot_ids] * g_dyn).sum(dim=-1) + self.slot_pool_b[slot_ids]
        return logits_acc / float(len(self.views)) + pool_lin


class SimpleMLPBackend(nn.Module):
    """Matched-budget `d=64` 2-layer GELU MLP backend (zero shared `d x d` basis, zero `M_r^T`)."""

    def __init__(self, *, d: int = 64, pz: int = PZ_DIM, seed: int = 0) -> None:
        super().__init__()
        self.d = int(d)
        self.pz = int(pz)
        g = torch.Generator().manual_seed(seed + 11)
        self.sensory = SensoryAdapter(pz, d, kind="nl", seed=seed + 19)
        self.op_emb = nn.Parameter(torch.empty((0, d), dtype=torch.float32))
        self.slot_pool_w = nn.Parameter(torch.empty((0, F_DYN), dtype=torch.float32))
        self.slot_pool_b = nn.Parameter(torch.empty((0,), dtype=torch.float32))

        # 2-layer GELU transition/applicability scorer: (E_u, E_v, g_dyn, op_emb) -> logit
        in_dim = 3 * d + F_DYN
        self.fc1 = nn.Linear(in_dim, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)
        self.fc3 = nn.Linear(d, 1)

        # 2-layer GELU message-passing & relational scorer for episodic graphs (CLUTRR)
        self.msg_fc1 = nn.Linear(2 * d, d)
        self.msg_fc2 = nn.Linear(d, d)
        self.rel_fc1 = nn.Linear(3 * d, d)
        self.rel_fc2 = nn.Linear(d, 1)

        with torch.no_grad():
            for lin in (self.fc1, self.fc2, self.fc3, self.msg_fc1, self.msg_fc2, self.rel_fc1, self.rel_fc2):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / math.sqrt(lin.weight.shape[1]))
                lin.bias.zero_()

    @property
    def n_slots(self) -> int:
        return int(self.op_emb.shape[0])

    def add_slot(self, seed: int = 0) -> int:
        g = torch.Generator().manual_seed(seed + 29)
        row_e = F.normalize(torch.randn((1, self.d), generator=g), dim=-1, eps=1e-8)
        rw = torch.randn((1, F_DYN), generator=g) * 0.05
        rb = torch.zeros((1,), dtype=torch.float32)
        with torch.no_grad():
            if self.op_emb.shape[0] == 0:
                self.op_emb = nn.Parameter(row_e.contiguous())
                self.slot_pool_w = nn.Parameter(rw.contiguous())
                self.slot_pool_b = nn.Parameter(rb.contiguous())
            else:
                self.op_emb = nn.Parameter(torch.cat([self.op_emb.detach(), row_e], dim=0).contiguous())
                self.slot_pool_w = nn.Parameter(torch.cat([self.slot_pool_w.detach(), rw], dim=0).contiguous())
                self.slot_pool_b = nn.Parameter(torch.cat([self.slot_pool_b.detach(), rb], dim=0).contiguous())
        return int(self.op_emb.shape[0] - 1)

    def copy_slot_weights(self, src_sid: int, dst_sid: int) -> None:
        with torch.no_grad():
            self.op_emb[dst_sid].copy_(self.op_emb[src_sid])
            self.slot_pool_w[dst_sid].copy_(self.slot_pool_w[src_sid])
            self.slot_pool_b[dst_sid].copy_(self.slot_pool_b[src_sid])

    def score_batch_torch(
        self,
        slot_ids: torch.Tensor,
        z_u: torch.Tensor,
        z_v: torch.Tensor,
        g_dyn: torch.Tensor,
    ) -> torch.Tensor:
        eu = self.sensory(z_u)
        ev = self.sensory(z_v)
        oe = self.op_emb[slot_ids]
        h = F.gelu(self.fc1(torch.cat([eu, ev, g_dyn, oe], dim=-1)))
        h = F.gelu(self.fc2(h))
        lg = self.fc3(h).squeeze(-1)
        pool_lin = (self.slot_pool_w[slot_ids] * g_dyn).sum(dim=-1) + self.slot_pool_b[slot_ids]
        return lg + pool_lin


class AuxiliaryHeads(nn.Module):
    """Shared DeltaHead, SnapHead, and DAVI DistanceMLP across both backends."""

    def __init__(self, *, d: int = 64, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed + 71)
        self.delta_fc1 = nn.Linear(d + PZ_DIM, 64)
        self.delta_fc2 = nn.Linear(64, DELTA_DIM)
        self.snap_fc1 = nn.Linear(d + PZ_DIM, 64)
        self.snap_fc2 = nn.Linear(64, MAX_VAL_BUCKETS)
        self.davi_fc1 = nn.Linear(2 * PZ_DIM, 64)
        self.davi_fc2 = nn.Linear(64, 1)
        with torch.no_grad():
            for lin in (self.delta_fc1, self.delta_fc2, self.snap_fc1, self.snap_fc2, self.davi_fc1, self.davi_fc2):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / math.sqrt(lin.weight.shape[1]))
                lin.bias.zero_()

    def predict_delta(self, op_vec: torch.Tensor, z_ent: torch.Tensor) -> torch.Tensor:
        return self.delta_fc2(F.gelu(self.delta_fc1(torch.cat([op_vec, z_ent], dim=-1))))

    def predict_snap_logits(self, op_vec: torch.Tensor, z_ent: torch.Tensor) -> torch.Tensor:
        return self.snap_fc2(F.gelu(self.snap_fc1(torch.cat([op_vec, z_ent], dim=-1))))

    def predict_davi(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.davi_fc2(F.gelu(self.davi_fc1(torch.cat([z_cur, z_goal], dim=-1))))).squeeze(-1)


# =============================================================================
# Operator Mode Descriptor & RelationalNeighborhoodPooler (Zero z_ctx!)
# =============================================================================


@dataclass
class OperatorSlot:
    """Learned primitive operator mode or binary relation slot."""

    slot_id: int
    scope_id: int
    kind: Literal["operator", "relation"]
    local_act: int = -1
    local_rel: int = -1
    effect_sig: str = ""
    effect_kind: str = "noop"  # "translation" | "disc_overwrite" | "struct_edge" | "reward_terminal" | "noop"
    target_role: str = "focal"  # "focal" | "front" | "arg0" | "arg1" | "held"
    translation_roles: tuple[str, ...] = ()
    token_sig: tuple[int, ...] | None = None
    theta_mean: np.ndarray = field(default_factory=lambda: np.zeros(DELTA_DIM, dtype=np.float64))
    theta_var: np.ndarray = field(default_factory=lambda: np.full(DELTA_DIM, 0.25, dtype=np.float64))
    aleat_var: np.ndarray = field(default_factory=lambda: np.full(DELTA_DIM, 0.01, dtype=np.float64))
    disc_attr_local: int = -1
    disc_prev_val_local: int = -1
    disc_next_val_local: int = -1
    add_rels_local: tuple[int, ...] = ()
    del_rels_local: tuple[int, ...] = ()
    pres_change: int = 0  # -1 = pres_del (pickup), +1 = pres_add (drop), 0 = none
    consumes_arg: bool = False
    reward_mean: float = 0.0
    is_episodic: bool = False
    n_pos: int = 0
    n_neg: int = 0
    ep_n_pos: int = 0
    ep_n_neg: int = 0
    n_contact_pos: int = 0
    n_noncontact_neg: int = 0
    contact_required: bool = False
    # Bound V1/V2 preconditions (indices into pred_slot / lat_slot discovered to gate this mode)
    required_pred_slots: list[int] = field(default_factory=list)
    required_lat_slots: list[int] = field(default_factory=list)
    # Learned discrete signature of entities that successfully matched `v` (for planner grounding)
    pos_target_sigs: set[tuple[tuple[int, int], ...]] = field(default_factory=set)
    # Learned held-attachment item signature(s) consumed by this mode (e.g. multi-ingredient crafting)
    req_held_sigs: set[tuple[tuple[int, int], ...]] = field(default_factory=set)
    # Ephemeral witnesses for V1/V2 (RAM only, flushed on PI01 export -> 0 B disk!)
    witnesses: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_persistent_dict(self) -> dict[str, Any]:
        # Canonicalize ephemeral per-episode deltas so PI01 export->import->reset->export is bit-exact!
        tm = [0.0] * DELTA_DIM if self.is_episodic else [round(float(x), 5) for x in self.theta_mean.tolist()]
        tv = [0.25] * DELTA_DIM if self.is_episodic else [round(float(x), 5) for x in self.theta_var.tolist()]
        return {
            "slot_id": int(self.slot_id),
            "scope_id": int(self.scope_id),
            "kind": self.kind,
            "local_act": int(self.local_act),
            "local_rel": int(self.local_rel),
            "effect_sig": self.effect_sig,
            "effect_kind": self.effect_kind,
            "target_role": self.target_role,
            "translation_roles": list(self.translation_roles),
            "token_sig": (
                [list(p) if isinstance(p, (tuple, list)) else int(p) for p in self.token_sig]
                if self.token_sig is not None
                else None
            ),
            "theta_mean": tm,
            "theta_var": tv,
            "aleat_var": [round(float(x), 5) for x in self.aleat_var.tolist()],
            "disc_attr_local": int(self.disc_attr_local),
            "disc_prev_val_local": int(self.disc_prev_val_local),
            "disc_next_val_local": int(self.disc_next_val_local),
            "add_rels_local": list(self.add_rels_local),
            "del_rels_local": list(self.del_rels_local),
            "pres_change": int(self.pres_change),
            "consumes_arg": bool(self.consumes_arg),
            "reward_mean": round(float(self.reward_mean), 5),
            "is_episodic": bool(self.is_episodic),
            "n_pos": int(self.n_pos),
            "n_neg": int(self.n_neg),
            "n_contact_pos": int(self.n_contact_pos),
            "n_noncontact_neg": int(self.n_noncontact_neg),
            "contact_required": bool(self.contact_required),
            "required_pred_slots": list(self.required_pred_slots),
            "required_lat_slots": list(self.required_lat_slots),
            "pos_target_sigs": [[list(p) for p in sig] for sig in sorted(self.pos_target_sigs)[:16]],
            "req_held_sigs": [[list(p) for p in sig] for sig in sorted(self.req_held_sigs)[:8]],
        }

    @classmethod
    def from_persistent_dict(cls, d: dict[str, Any]) -> "OperatorSlot":
        return cls(
            slot_id=int(d["slot_id"]),
            scope_id=int(d["scope_id"]),
            kind=d["kind"],
            local_act=int(d.get("local_act", -1)),
            local_rel=int(d.get("local_rel", -1)),
            effect_sig=str(d.get("effect_sig", "")),
            effect_kind=str(d.get("effect_kind", "noop")),
            target_role=str(d.get("target_role", "focal")),
            translation_roles=tuple(d.get("translation_roles", ())),
            token_sig=(
                tuple(tuple(int(y) for y in x) if isinstance(x, (list, tuple)) else int(x) for x in d["token_sig"])
                if d.get("token_sig") is not None
                else None
            ),
            theta_mean=np.asarray(d.get("theta_mean", [0.0] * DELTA_DIM), dtype=np.float64),
            theta_var=np.asarray(d.get("theta_var", [0.25] * DELTA_DIM), dtype=np.float64),
            aleat_var=np.asarray(d.get("aleat_var", [0.01] * DELTA_DIM), dtype=np.float64),
            disc_attr_local=int(d.get("disc_attr_local", -1)),
            disc_prev_val_local=int(d.get("disc_prev_val_local", -1)),
            disc_next_val_local=int(d.get("disc_next_val_local", -1)),
            add_rels_local=tuple(int(x) for x in d.get("add_rels_local", ())),
            del_rels_local=tuple(int(x) for x in d.get("del_rels_local", ())),
            pres_change=int(d.get("pres_change", 0)),
            consumes_arg=bool(d.get("consumes_arg", False)),
            reward_mean=float(d.get("reward_mean", 0.0)),
            is_episodic=bool(d.get("is_episodic", False)),
            n_pos=int(d.get("n_pos", 0)),
            n_neg=int(d.get("n_neg", 0)),
            n_contact_pos=int(d.get("n_contact_pos", 0)),
            n_noncontact_neg=int(d.get("n_noncontact_neg", 0)),
            contact_required=bool(d.get("contact_required", False)),
            required_pred_slots=[int(x) for x in d.get("required_pred_slots", ())],
            required_lat_slots=[int(x) for x in d.get("required_lat_slots", ())],
            pos_target_sigs={tuple((int(p[0]), int(p[1])) for p in sig) for sig in d.get("pos_target_sigs", ())},
            req_held_sigs={tuple((int(p[0]), int(p[1])) for p in sig) for sig in d.get("req_held_sigs", ())},
        )


class RelationalNeighborhoodPooler:
    """Zero-`z_ctx` dynamic neighborhood pooler (`F_dyn = 48`, §2.2.2).

    Layout of `g(u, v; S_tilde) in [0, 1]^48`:
      - `[0]`: `1.0` iff `v is not None`
      - `[1]`: `1.0` iff `v` has coordinate presence (`pres[v][cf0] > 0.5`)
      - `[2]`: `1.0` iff `same_coord(u, v)` in `coord_adj_edges`
      - `[3]`: `1.0` iff `adj_any(u, v)` in `coord_adj_edges`
      - `[4..7]`: `1.0` iff direct base edge `(u, r, v)` or `(v, r, u)` for local base rels `0..3`
      - `[8..31]`: materialized invented predicates `active_predicates` (`pred_slot 0..23`)
      - `[32..47]`: active invented latent beliefs (`lat_slot 0..15`), OR `k=4` ring-buffer
                   history features ONLY when `enable_history_k=True` (`history_k_baseline`).

    At `t = 0` (`V_pred = empty`, `V_lat = empty`), slots `8..47` are strictly 0.0!
    """

    def __init__(self, *, enable_history_k: bool = False) -> None:
        self.enable_history_k = bool(enable_history_k)

    def pool(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
        *,
        active_predicates: frozenset[tuple[int, int, int]] | None = None,
        latent_beliefs: dict[tuple[int, int], float] | None = None,
    ) -> np.ndarray:
        g = np.zeros(F_DYN, dtype=np.float32)
        preds = slot_state.active_predicates if active_predicates is None else active_predicates
        lats = slot_state.latent_beliefs if latent_beliefs is None else latent_beliefs

        if v is not None:
            g[0] = 1.0
            if slot_state.coord_fibers:
                cf0 = slot_state.coord_fibers[0]
                if slot_state.pres.get(v, {}).get(cf0, 0.0) > 0.5:
                    g[1] = 1.0
                if (u, derived_rel_same_coord(0), v) in slot_state.coord_adj_edges:
                    g[2] = 1.0
                if (u, derived_rel_adj_any(0), v) in slot_state.coord_adj_edges:
                    g[3] = 1.0
            for raw_r, loc_r in scope.rel_to_local.items():
                if 0 <= loc_r < 4:
                    if (u, raw_r, v) in slot_state.base_edges or (v, raw_r, u) in slot_state.base_edges:
                        g[4 + loc_r] = 1.0

        # Dynamic V1 invented predicates (slots 8..31)
        if preds:
            vt = u if v is None else v
            for ps in range(MAX_PRED_SLOTS):
                if (u, ps, vt) in preds or (u, ps, -1) in preds or (vt, ps, vt) in preds:
                    g[8 + ps] = 1.0

        # Dynamic V2 latent beliefs (slots 32..47) OR k=4 history baseline
        if lats and not self.enable_history_k:
            for ls in range(MAX_LATENT_SLOTS):
                if v is not None and (ls, v) in lats:
                    g[32 + ls] = float(lats[(ls, v)])
                elif (ls, -1) in lats:
                    g[32 + ls] = float(lats[(ls, -1)])
                elif (ls, u) in lats:
                    g[32 + ls] = float(lats[(ls, u)])
        elif self.enable_history_k and slot_state.recent_history:
            hist = slot_state.recent_history[-4:]
            for idx, (ca, obin) in enumerate(hist):
                base = 32 + idx * 4
                g[base] = 1.0
                g[base + 1] = float((ca % 8) / 7.0)
                g[base + 2] = float(((ca // 8) % 4) / 3.0)
                g[base + 3] = float(obin)
        return g


# =============================================================================
# PhaseISubstrate: Unified Training, Batched NumPy Inference & PI01 Codec
# =============================================================================


@dataclass(frozen=True)
class PhaseI2SubstrateConfig:
    d: int = 64
    k: int = 4
    h: int = 32
    seed: int = 0
    core_backend: Literal["views3", "simple_mlp"] = "views3"
    freeze_weights: bool = False
    enable_history_k: bool = False
    use_contact_gating: bool = True
    consolidate_steps: int = 20
    consolidate_lr: float = 0.018
    ewc_lambda: float = 1.5


PhaseISubstrateConfig = PhaseI2SubstrateConfig


class PhaseI2Substrate:
    """Zero-`z_ctx` dual-backend substrate with compiled NumPy BLAS inference & `PI02` persistence."""

    def __init__(self, config: PhaseI2SubstrateConfig | None = None) -> None:
        self.config = config or PhaseI2SubstrateConfig()
        torch.manual_seed(self.config.seed)
        self._rng = random.Random(self.config.seed)

        self.scope_detector = StreamScopeDetector()
        self.role_aligner = RoleAligner()
        self.filter = PerceptualFilter()
        self.pooler = RelationalNeighborhoodPooler(enable_history_k=self.config.enable_history_k)

        if self.config.core_backend == "views3":
            self.backend: DynamicViews3Backend | SimpleMLPBackend = DynamicViews3Backend(
                d=self.config.d, k=self.config.k, h=self.config.h, pz=PZ_DIM, seed=self.config.seed
            )
        else:
            self.backend = SimpleMLPBackend(d=self.config.d, pz=PZ_DIM, seed=self.config.seed)
        self.aux = AuxiliaryHeads(d=self.config.d, seed=self.config.seed)

        # Operator & relation slots indexed by slot_id
        self.slots: dict[int, OperatorSlot] = {}
        self.op_key_to_slot: dict[tuple[int, int, str], int] = {}  # (scope_id, local_act, effect_sig) -> slot_id
        self.rel_key_to_slot: dict[tuple[int, int], int] = {}       # (scope_id, local_rel) -> slot_id

        # Learned ego-facing translation delta per (scope_id, local_ego_attr, local_ego_val)
        self.facing_delta_by_ego: dict[tuple[int, int, int], np.ndarray] = {}
        # Learned blocked/passable target discrete signatures & empty boundary cells per scope for free translation
        self.blocked_move_sigs: dict[int, set[tuple[tuple[int, int], ...]]] = {}
        self.passable_move_sigs: dict[int, set[tuple[tuple[int, int], ...]]] = {}
        self.blocked_empty_cells: dict[int, set[tuple[int, ...]]] = {}
        # Learned reward & stop local actions per scope
        self.reward_local_acts: dict[int, set[int]] = {}
        self.stop_local_acts: dict[int, set[int]] = {}
        # Learned antipodal slot pairs (rho_inv) + peak count across episodes
        self.inverse_slot_pairs: set[tuple[int, int]] = set()
        self.peak_inverse_pairs: int = 0
        # Discovered 2-hop relational composition rules per scope (CLUTRR / V1)
        # scope_id -> {((slot1, fwd1), (slot2, fwd2)): (slot3, conf)}
        self.oriented_comp_rules: dict[int, dict[tuple[tuple[int, bool], tuple[int, bool]], tuple[int, float]]] = {}

        # Ephemeral RAM replay buffers (flushed on export -> 0 B disk!)
        # Per-slot balanced replay prevents high-frequency walk/turn steps from evicting rare goal operators!
        self.transition_replay: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=512)
        self._slot_pos_replay: dict[int, deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        self._slot_neg_replay: dict[int, deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        self.delta_replay: deque[tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=256)
        self.snap_replay: deque[tuple[int, np.ndarray, int]] = deque(maxlen=256)
        self.davi_replay: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=256)
        self.episodic_rel_stories: list[tuple[int, list[tuple[int, int, int]], list[tuple[int, int, int, bool]]]] = []
        # Bounded RAM-only relational anchor buffer (<= 32 paths, 0 B on PI01 disk!) co-replayed during consolidate()
        self._rel_anchor_paths: list[tuple[int, list[tuple[int, bool]], int]] = []
        self._rel_anchor_scope_id: int = -1
        self._rel_anchor_sids: list[int] = []
        self._ep_reset_counter: int = 0
        self._recent_history: deque[tuple[int, int]] = deque(maxlen=4)

        # Diagonal EWC anchor in RAM (0 B on PI01 disk!) for backward retention across scopes
        self._ewc_anchor: dict[str, torch.Tensor] = {}
        self._ewc_fisher: dict[str, torch.Tensor] = {}

        # Compiled float32 NumPy cache for ultra-fast CPU inference
        self._np_cache: dict[str, Any] = {}
        self._cache_dirty: bool = True
        self._update_ver: int = 0

        # Ephemeral per-episode blocked episodic-modifier vertices (missing cube edges / boundary faces, RAM only)
        self._ep_blocked_mod_verts: set[tuple[int, int, tuple[Any, ...], tuple[float, ...]]] = set()
        # O(1) active mode lookup cache: (scope_id, local_act) -> sorted list[OperatorSlot]
        self._op_modes_cache: dict[tuple[int, int], list[OperatorSlot]] = {}

        # Snapshot initial basis norm for telemetry
        self._init_basis_norm = self._compute_basis_vec().copy()

        self.stats: dict[str, Any] = {
            "inference_calls": 0,
            "observe_count": 0,
            "surprise_count": 0,
            "consolidations": 0,
            "optimizer_steps": 0,
            "bocpd_splits": 0,
        }

    def _compute_basis_vec(self) -> np.ndarray:
        with torch.no_grad():
            if isinstance(self.backend, DynamicViews3Backend):
                return self.backend.views[0].B.detach().cpu().numpy().reshape(-1).astype(np.float32)
            return self.backend.fc1.weight.detach().cpu().numpy().reshape(-1).astype(np.float32)

    def basis_delta_norm(self) -> float:
        cur = self._compute_basis_vec()
        if cur.shape != self._init_basis_norm.shape:
            return 0.0
        return float(np.linalg.norm(cur - self._init_basis_norm))

    def episode_reset(self) -> None:
        self.filter.episode_reset()
        self.scope_detector.episode_reset()
        self._recent_history.clear()
        self._ep_blocked_mod_verts.clear()
        self._ep_reset_counter += 1
        ep_mod_reset = False
        for sid, sl in self.slots.items():
            sl.ep_n_pos = 0
            sl.ep_n_neg = 0
            if sl.is_episodic:
                sl.theta_mean = np.zeros(DELTA_DIM, dtype=np.float64)
                sl.theta_var = np.full(DELTA_DIM, 0.25, dtype=np.float64)
                self._slot_pos_replay.pop(sid, None)
                self._slot_neg_replay.pop(sid, None)
                ep_mod_reset = True
        if ep_mod_reset and not self.config.freeze_weights:
            # Flush episodic delta replay and reset episodic slot fast-weights cleanly without touching shared B_h
            self.delta_replay = deque(
                (item for item in self.delta_replay if not (item[0] in self.slots and self.slots[item[0]].is_episodic)),
                maxlen=256,
            )
            self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._cache_dirty = True
        self._update_ver += 1
        self._op_modes_cache.clear()

    def _ensure_np_cache(self) -> dict[str, Any]:
        if not self._cache_dirty and self._np_cache:
            return self._np_cache
        with torch.no_grad():
            if isinstance(self.backend, DynamicViews3Backend):
                views_np = []
                for vw in self.backend.views:
                    M_np = vw.compile_M().detach().cpu().numpy().astype(np.float32) if vw.kcode.shape[0] > 0 else np.zeros((0, vw.k, vw.d, vw.d), dtype=np.float32)
                    M_T = M_np.transpose(0, 1, 3, 2).reshape(M_np.shape[0], vw.k * vw.d, vw.d) if M_np.shape[0] > 0 else np.zeros((0, vw.k * vw.d, vw.d), dtype=np.float32)
                    vd = {
                        "kind": vw.kind,
                        "W": vw.sensory.W.detach().cpu().numpy().astype(np.float32),
                        "b": vw.sensory.b.detach().cpu().numpy().astype(np.float32),
                        "M": M_np,
                        "M_flat": M_np.transpose(0, 2, 1, 3).reshape(M_np.shape[0], vw.d, vw.k * vw.d) if M_np.shape[0] > 0 else np.zeros((0, vw.d, vw.k * vw.d), dtype=np.float32),
                        "M_T": M_T,
                        "kbias": vw.kbias.detach().cpu().numpy().astype(np.float32),
                    }
                    if vw.kind == "nl":
                        vd["W1"] = vw.sensory.W1.detach().cpu().numpy().astype(np.float32)
                        vd["b1"] = vw.sensory.b1.detach().cpu().numpy().astype(np.float32)
                        vd["W2"] = vw.sensory.W2.detach().cpu().numpy().astype(np.float32)
                        vd["b2"] = vw.sensory.b2.detach().cpu().numpy().astype(np.float32)
                    views_np.append(vd)
                self._np_cache = {
                    "kind": "views3",
                    "views": views_np,
                    "pool_w1": self.backend.pool_fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                    "pool_b1": self.backend.pool_fc1.bias.detach().cpu().numpy().astype(np.float32),
                    "pool_w2": self.backend.pool_fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                    "pool_b2": self.backend.pool_fc2.bias.detach().cpu().numpy().astype(np.float32),
                    "slot_pool_w": self.backend.slot_pool_w.detach().cpu().numpy().astype(np.float32),
                    "slot_pool_b": self.backend.slot_pool_b.detach().cpu().numpy().astype(np.float32),
                }
            else:
                self._np_cache = {
                    "kind": "simple_mlp",
                    "W": self.backend.sensory.W.detach().cpu().numpy().astype(np.float32),
                    "b": self.backend.sensory.b.detach().cpu().numpy().astype(np.float32),
                    "W1": self.backend.sensory.W1.detach().cpu().numpy().astype(np.float32),
                    "b1": self.backend.sensory.b1.detach().cpu().numpy().astype(np.float32),
                    "W2": self.backend.sensory.W2.detach().cpu().numpy().astype(np.float32),
                    "b2": self.backend.sensory.b2.detach().cpu().numpy().astype(np.float32),
                    "op_emb": self.backend.op_emb.detach().cpu().numpy().astype(np.float32),
                    "fc1_w": self.backend.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                    "fc1_b": self.backend.fc1.bias.detach().cpu().numpy().astype(np.float32),
                    "fc2_w": self.backend.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                    "fc2_b": self.backend.fc2.bias.detach().cpu().numpy().astype(np.float32),
                    "fc3_w": self.backend.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
                    "fc3_b": self.backend.fc3.bias.detach().cpu().numpy().astype(np.float32),
                    "slot_pool_w": self.backend.slot_pool_w.detach().cpu().numpy().astype(np.float32),
                    "slot_pool_b": self.backend.slot_pool_b.detach().cpu().numpy().astype(np.float32),
                    "msg1_w": self.backend.msg_fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                    "msg1_b": self.backend.msg_fc1.bias.detach().cpu().numpy().astype(np.float32),
                    "msg2_w": self.backend.msg_fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                    "msg2_b": self.backend.msg_fc2.bias.detach().cpu().numpy().astype(np.float32),
                    "rel1_w": self.backend.rel_fc1.weight.detach().cpu().numpy().T.astype(np.float32),
                    "rel1_b": self.backend.rel_fc1.bias.detach().cpu().numpy().astype(np.float32),
                    "rel2_w": self.backend.rel_fc2.weight.detach().cpu().numpy().T.astype(np.float32),
                    "rel2_b": self.backend.rel_fc2.bias.detach().cpu().numpy().astype(np.float32),
                }
            self._np_cache["davi_w1"] = self.aux.davi_fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            self._np_cache["davi_b1"] = self.aux.davi_fc1.bias.detach().cpu().numpy().astype(np.float32)
            self._np_cache["davi_w2"] = self.aux.davi_fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            self._np_cache["davi_b2"] = self.aux.davi_fc2.bias.detach().cpu().numpy().astype(np.float32)
        self._cache_dirty = False
        return self._np_cache

    def encode_entity_z(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        eid: int | None,
    ) -> np.ndarray:
        """Purely local entity feature vector `z in R^{40}` (ZERO neighbor/held/context peeking!)."""
        z = np.zeros(PZ_DIM, dtype=np.float32)
        if eid is None or eid < 0:
            return z
        dd = slot_state.disc.get(eid, {})
        for raw_a, raw_v in dd.items():
            la = scope.local_attr(raw_a, freeze=self.config.freeze_weights)
            if 0 <= la < MAX_ATTR_CHANNELS:
                lv = scope.local_val(la, raw_v, freeze=self.config.freeze_weights)
                if lv >= 0:
                    z[la * MAX_VAL_BUCKETS + (lv % MAX_VAL_BUCKETS)] = 1.0
        if eid in slot_state.focal_entities:
            z[32] = 1.0
        if slot_state.coord_fibers:
            cf0 = slot_state.coord_fibers[0]
            if slot_state.pres.get(eid, {}).get(cf0, 0.0) > 0.5:
                z[33] = 1.0
        # Bounded continuous summary (up to 6 floats, prioritizing highest-dim fiber)
        cd = slot_state.z_mean.get(eid, {})
        if cd:
            vec = max(cd.values(), key=len)
            ln = min(6, len(vec))
            z[34 : 34 + ln] = np.tanh(vec[:ln] * 0.25).astype(np.float32)
        return z

    def entity_local_sig(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        eid: int,
    ) -> tuple[tuple[int, int], ...]:
        dd = slot_state.disc.get(eid, {})
        items = []
        for raw_a, raw_v in dd.items():
            la = scope.attr_to_local.get(int(raw_a))
            if la is None:
                continue
            lv = scope.val_to_local.get(la, {}).get(int(raw_v), -1)
            items.append((la, lv))
        items.sort()
        return tuple(items)

    def get_focal_facing_delta(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        focal: int | None = None,
    ) -> np.ndarray | None:
        """Return learned facing translation delta for `focal`'s current `EGO_CYCLIC` value (NO hardcoded compass!)."""
        if not slot_state.focal_entities:
            return None
        f = slot_state.focal_entities[0] if focal is None else focal
        ego_attrs = self.role_aligner.get_ego_cyclic_attrs(scope)
        for la in ego_attrs:
            raw_a = scope.raw_attr_for_local(la)
            if raw_a is None:
                continue
            raw_v = slot_state.disc.get(f, {}).get(raw_a)
            if raw_v is None:
                continue
            lv = scope.val_to_local.get(la, {}).get(int(raw_v))
            if lv is None:
                continue
            d = self.facing_delta_by_ego.get((scope.scope_id, la, lv))
            if d is not None:
                return d
        return None

    def get_facing_delta_for_disc(
        self,
        scope: StreamSymbolTable,
        disc_map: dict[int, int],
    ) -> np.ndarray | None:
        for la in self.role_aligner.get_ego_cyclic_attrs(scope):
            raw_a = scope.raw_attr_for_local(la)
            if raw_a is not None and raw_a in disc_map:
                lv = scope.val_to_local.get(la, {}).get(int(disc_map[raw_a]))
                if lv is not None:
                    d = self.facing_delta_by_ego.get((scope.scope_id, la, lv))
                    if d is not None:
                        return d
        return None

    def resolve_front_entity(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        delta_override: np.ndarray | None = None,
    ) -> int | None:
        """Resolve `v_front` strictly via a LEARNED translation delta (§2.2.2)."""
        if not slot_state.focal_entities or not slot_state.coord_fibers:
            return None
        focal = slot_state.focal_entities[0]
        cf0 = slot_state.coord_fibers[0]
        fpos = slot_state.z_mean.get(focal, {}).get(cf0)
        if fpos is None:
            return None
        fd = delta_override if delta_override is not None else self.get_focal_facing_delta(slot_state, scope, focal)
        if fd is None or len(fd) < len(fpos):
            return None
        tgt = fpos + fd[: len(fpos)]
        best_e = None
        best_d2 = 0.45 * 0.45
        for e in slot_state.entities:
            if e == focal or slot_state.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                continue
            ep = slot_state.z_mean.get(e, {}).get(cf0)
            if ep is None or ep.shape != fpos.shape:
                continue
            diff = ep - tgt
            d2 = float(np.dot(diff, diff))
            if d2 < best_d2:
                best_d2 = d2
                best_e = e
        return best_e

    def get_or_create_op_slot(
        self,
        scope: StreamSymbolTable,
        local_act: int,
        effect_sig: str,
        *,
        freeze: bool = False,
    ) -> OperatorSlot | None:
        key = (scope.scope_id, int(local_act), str(effect_sig))
        if key in self.op_key_to_slot:
            return self.slots[self.op_key_to_slot[key]]
        if freeze or self.backend.n_slots >= MAX_CORE_SLOTS:
            return None
        sid = self.backend.add_slot(seed=self.config.seed + len(self.slots) * 37 + 1)
        sl = OperatorSlot(
            slot_id=sid,
            scope_id=scope.scope_id,
            kind="operator",
            local_act=int(local_act),
            effect_sig=str(effect_sig),
        )
        self.slots[sid] = sl
        self.op_key_to_slot[key] = sid
        self._invalidate_cache()
        return sl

    def get_or_create_rel_slot(
        self,
        scope: StreamSymbolTable,
        local_rel: int,
        *,
        freeze: bool = False,
    ) -> OperatorSlot | None:
        key = (scope.scope_id, int(local_rel))
        if key in self.rel_key_to_slot:
            return self.slots[self.rel_key_to_slot[key]]
        if freeze or self.backend.n_slots >= MAX_CORE_SLOTS:
            return None
        sid = self.backend.add_slot(seed=self.config.seed + len(self.slots) * 53 + 7)
        sl = OperatorSlot(
            slot_id=sid,
            scope_id=scope.scope_id,
            kind="relation",
            local_rel=int(local_rel),
            effect_sig=f"rel:{local_rel}",
            effect_kind="relation",
        )
        self.slots[sid] = sl
        self.rel_key_to_slot[key] = sid
        self._invalidate_cache()
        return sl

    def active_modes_for_action(self, scope: StreamSymbolTable, raw_act: int) -> list[OperatorSlot]:
        la = scope.act_to_local.get(int(raw_act))
        if la is None:
            return []
        ckey = (scope.scope_id, la)
        cached = self._op_modes_cache.get(ckey)
        if cached is not None:
            return cached
        out = [
            sl
            for sl in self.slots.values()
            if sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.local_act == la and sl.effect_kind != "noop"
        ]
        out.sort(key=lambda s: (-s.n_pos, s.slot_id))
        self._op_modes_cache[ckey] = out
        return out

    # -------------------------------------------------------------------------
    # Batched Compiled NumPy Float32 Inference (<= 8 ms/step CPU!)
    # -------------------------------------------------------------------------

    def _encode_sensory_np(self, Z: np.ndarray, vd: dict[str, Any]) -> np.ndarray:
        lin = l2_norm_np(Z @ vd["W"] + vd["b"])
        if vd.get("kind", "nl") != "nl":
            return lin
        h = np.maximum(0.0, Z @ vd["W1"] + vd["b1"])
        nl = l2_norm_np(h @ vd["W2"] + vd["b2"])
        return l2_norm_np(lin + nl)

    def predict_modes_batch(
        self,
        slot_ids: list[int] | np.ndarray,
        Z_u: np.ndarray,
        Z_v: np.ndarray,
        G_dyn: np.ndarray,
    ) -> np.ndarray:
        """Grouped zero-copy SGEMM / MLP batch scoring returning probabilities in `(0, 1)`.

        Executes genuine neural inference even when `freeze_weights=True` (anti-bypass!).
        """
        B = len(slot_ids)
        if B == 0:
            return np.zeros((0,), dtype=np.float32)
        sids = np.asarray(slot_ids, dtype=np.int64)
        self.stats["inference_calls"] += int(B)

        cache = self._ensure_np_cache()
        Z_u32 = np.asarray(Z_u, dtype=np.float32)
        Z_v32 = np.asarray(Z_v, dtype=np.float32)
        G32 = np.asarray(G_dyn, dtype=np.float32)

        # Fallback random neural forward if no slots exist yet (still runs sensory + pooler!)
        n_slots = cache["slot_pool_w"].shape[0]
        if n_slots == 0:
            if cache["kind"] == "views3":
                v0 = cache["views"][0]
                eu = self._encode_sensory_np(Z_u32, v0)
                ev = self._encode_sensory_np(Z_v32, v0)
                logits = np.sum(eu * ev, axis=-1)
            else:
                eu = self._encode_sensory_np(Z_u32, cache)
                ev = self._encode_sensory_np(Z_v32, cache)
                logits = np.sum(eu * ev, axis=-1)
            return sigmoid_np(logits).astype(np.float32)

        valid_sids = np.clip(sids, 0, n_slots - 1)
        # Canonical SCM parent isolation `PA(m)`: non-gated focal locomotion/turns, held-mutator, and
        # attachment modes must not suffer spurious confounding from unrelated V1/V2 features!
        g_eff = G32
        copied_g = False
        for bi in range(B):
            sl_m = self.slots.get(int(valid_sids[bi]))
            if sl_m is not None and (sl_m.target_role in ("focal", "held") or sl_m.effect_kind == "struct_edge"):
                mask_v1 = not sl_m.required_pred_slots
                mask_v2 = (not self.config.enable_history_k) and (not sl_m.required_lat_slots)
                if mask_v1 or mask_v2:
                    if not copied_g:
                        g_eff = G32.copy()
                        copied_g = True
                    if mask_v1:
                        g_eff[bi, 8:32] = 0.0
                    if mask_v2:
                        g_eff[bi, 32:48] = 0.0
        pool_lin = np.sum(cache["slot_pool_w"][valid_sids] * g_eff, axis=-1) + cache["slot_pool_b"][valid_sids]

        if cache["kind"] == "views3":
            d = self.config.d
            k = self.config.k
            logits_acc = np.zeros((B,), dtype=np.float32)
            uniq_sids = np.unique(valid_sids)
            groups = [np.flatnonzero(valid_sids == us) for us in uniq_sids]

            for vd in cache["views"]:
                eu = self._encode_sensory_np(Z_u32, vd)
                ev = self._encode_sensory_np(Z_v32, vd)
                # Pooler modulation g_phi(E_v, g_dyn)
                ph = gelu_np(np.concatenate([ev, G32], axis=-1) @ cache["pool_w1"] + cache["pool_b1"])
                dv = ph @ cache["pool_w2"] + cache["pool_b2"]
                ev_eff = l2_norm_np(ev + dv)

                view_lg = np.empty((B,), dtype=np.float32)
                M_flat = vd["M_flat"]  # (S, d, k*d)
                kb = vd["kbias"]       # (S, k)
                for us, idx in zip(uniq_sids, groups):
                    # Zero-copy grouped SGEMM: (m, d) @ (d, k*d) -> (m, k, d)
                    q = (eu[idx] @ M_flat[us]).reshape(len(idx), k, d)
                    sc = np.sum(q * ev_eff[idx, None, :], axis=-1) + kb[us][None, :]
                    view_lg[idx] = logsumexp_np(sc, axis=-1)
                logits_acc += view_lg
            logits = logits_acc / float(len(cache["views"])) + pool_lin
            return sigmoid_np(logits).astype(np.float32)

        # Matched SimpleMLP backend
        eu = self._encode_sensory_np(Z_u32, cache)
        ev = self._encode_sensory_np(Z_v32, cache)
        oe = cache["op_emb"][valid_sids]
        x = np.concatenate([eu, ev, G32, oe], axis=-1)
        h1 = gelu_np(x @ cache["fc1_w"] + cache["fc1_b"])
        h2 = gelu_np(h1 @ cache["fc2_w"] + cache["fc2_b"])
        logits = (h2 @ cache["fc3_w"] + cache["fc3_b"]).reshape(-1) + pool_lin
        return sigmoid_np(logits).astype(np.float32)

    def score_single_mode(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        g_dyn: np.ndarray,
    ) -> float:
        p = self.predict_modes_batch([slot_id], z_u[None, :], z_v[None, :], g_dyn[None, :])
        return float(p[0])

    def predict_davi_distance(self, z_cur: np.ndarray, z_goal: np.ndarray) -> float:
        cache = self._ensure_np_cache()
        x = np.concatenate([z_cur.astype(np.float32), z_goal.astype(np.float32)], axis=-1)[None, :]
        h = gelu_np(x @ cache["davi_w1"] + cache["davi_b1"])
        raw = float((h @ cache["davi_w2"] + cache["davi_b2"]).reshape(-1)[0])
        return math.log1p(math.exp(min(30.0, raw)))

    # -------------------------------------------------------------------------
    # Online Transition Ingestion & Mode Induction
    # -------------------------------------------------------------------------

    def _infer_mode_descriptor(
        self,
        prev_slot: BeliefSlotState,
        action: ActionCall,
        next_slot: BeliefSlotState,
        scope: StreamSymbolTable,
        obs_delta: dict[str, Any],
        reward: float,
        done: bool,
        trial_reset: bool,
    ) -> dict[str, Any] | None:
        focal = prev_slot.focal_entities[0] if prev_slot.focal_entities else -1
        disc_c = obs_delta["disc"]
        cont_c = obs_delta["cont"]
        struct_c = obs_delta["struct"]

        # 1. Reward / terminal harvest or stop-trial mode (in maximize_reward worlds)
        is_max_rew = any(g.kind == "maximize_reward" for g in prev_slot.raw_state.goal)
        if is_max_rew and not action.args and not prev_slot.coord_fibers:
            return {
                "effect_kind": "reward_terminal",
                "effect_sig": "stop_trial",
                "target_role": "focal",
                "reward_val": float(reward),
            }
        if is_max_rew and trial_reset and len(action.args) >= 2 and abs(reward) <= 1e-6:
            return None
        if is_max_rew and (
            trial_reset
            or (abs(reward) > 1e-6 and (not cont_c or len(action.args) == 1))
            or (done and not cont_c and not disc_c)
        ):
            if not action.args:
                return {
                    "effect_kind": "reward_terminal",
                    "effect_sig": "stop_trial",
                    "target_role": "focal",
                    "reward_val": float(reward),
                }
            return {
                "effect_kind": "reward_terminal",
                "effect_sig": "harvest_arg0",
                "target_role": "arg0",
                "reward_val": float(reward),
            }

        # 2. Spatial or continuous translation (1 entity = TRANS_SINGLE, >=2 entities = TRANS_COUPLED)
        if cont_c:
            moved = [(e, fid, dvec) for e, fid, dvec, _m in cont_c if float(np.linalg.norm(dvec)) > 0.20]
            if moved:
                roles = []
                # Prefer highest-dimensional moved fiber (e.g. 3D coordinate vector over 1D scalar aux fiber)
                primary_dvec = max(moved, key=lambda x: (len(x[2]), float(np.linalg.norm(x[2]))))[2]
                for e, fid, dvec in moved:
                    if e == focal:
                        roles.append("focal")
                        if len(dvec) >= len(primary_dvec):
                            primary_dvec = dvec
                    elif action.args and e == action.args[0]:
                        roles.append("arg0")
                    else:
                        roles.append("front")
                # Token signature for parameterized episodic modifiers (e.g. potion color/tag in arg1)
                tok_sig = None
                consumes = False
                if len(action.args) >= 2:
                    arg_mod = action.args[1]
                    tok_sig = tuple(
                        sorted(
                            (scope.local_attr(a), scope.local_val(scope.local_attr(a), v))
                            for a, v in prev_slot.disc.get(arg_mod, {}).items()
                        )
                    )
                    consumes = any(k == "alive_del" and p == arg_mod for k, p in struct_c)
                elif len(action.args) == 1 and focal != action.args[0] and not prev_slot.coord_fibers:
                    tok_sig = (len(action.args),)
                # Distinguish 0-arg free moves (`focal` alone) by ego attr value;
                # keep 0-arg oriented coupled pushes (`focal+front`) lifted as `ego_aligned`
                # so pushing in any learned `facing_delta_by_ego` transfers across all 4 orientations!
                ego_tag = ""
                roles_t = tuple(sorted(set(roles)))
                if not action.args and focal >= 0:
                    ego_attrs = self.role_aligner.get_ego_cyclic_attrs(scope)
                    for la in ego_attrs:
                        raw_a = scope.raw_attr_for_local(la)
                        if raw_a is not None and raw_a in prev_slot.disc.get(focal, {}):
                            if roles_t == ("focal",):
                                lv = scope.local_val(la, prev_slot.disc[focal][raw_a])
                                ego_tag = f":e{la}={lv}"
                            else:
                                ego_tag = ":ego_aligned"
                            break
                tok_str = f":tok{tok_sig}" if tok_sig is not None else ""
                sig = f"trans:{'+'.join(roles_t)}{ego_tag}{tok_str}"
                return {
                    "effect_kind": "translation",
                    "effect_sig": sig,
                    "target_role": "arg0" if "arg0" in roles_t else ("front" if "front" in roles_t else "focal"),
                    "translation_roles": roles_t,
                    "dvec": primary_dvec,
                    "token_sig": tok_sig,
                    "consumes_arg": consumes,
                    "is_episodic": bool(is_max_rew and not prev_slot.coord_fibers),
                }

        # 3. Discrete attribute overwrite (EGO_TURN or STATE_TOGGLE — checked BEFORE struct_c
        #    so multi-effect crafting ops like `infuse(vessel)` that mutate `disc` AND consume a held
        #    attachment edge preserve their discrete effect AND record the consumed attachment!)
        if disc_c:
            eid, raw_a, old_v, new_v = disc_c[0]
            la = scope.local_attr(raw_a)
            lv_old = scope.local_val(la, old_v) if old_v is not None else -1
            lv_new = scope.local_val(la, new_v) if new_v is not None else -1
            if eid == focal:
                return {
                    "effect_kind": "disc_overwrite",
                    "effect_sig": f"disc_f:a{la}:{lv_old}->{lv_new}",
                    "target_role": "focal",
                    "disc_attr_local": la,
                    "disc_prev_val_local": lv_old,
                    "disc_next_val_local": lv_new,
                }
            # Capture any simultaneously deleted focal attachment edge (e.g. consumed ingredient!)
            del_rels: list[int] = []
            consumed_held_sig: tuple[tuple[int, int], ...] | None = None
            for kind, payload in struct_c:
                if kind == "edge_del":
                    s_e, raw_r, d_e = payload
                    if s_e == focal:
                        lr = scope.local_rel(raw_r)
                        if lr not in del_rels:
                            del_rels.append(lr)
                        if consumed_held_sig is None and d_e != eid:
                            consumed_held_sig = self.entity_local_sig(prev_slot, scope, d_e)
            # Detect workstation-transforms-held-entity (`target_role == "held"`, e.g. `ACT_DIP(basin)`)!
            held_ents = self.get_held_entities(prev_slot, scope, focal) if focal >= 0 else set()
            if eid in held_ents and (not action.args or eid not in action.args):
                return {
                    "effect_kind": "disc_overwrite",
                    "effect_sig": f"disc_h:a{la}:{lv_old}->{lv_new}",
                    "target_role": "held",
                    "disc_attr_local": la,
                    "disc_prev_val_local": lv_old,
                    "disc_next_val_local": lv_new,
                    "del_rels": tuple(del_rels),
                    "consumed_held_sig": consumed_held_sig,
                }
            t_role = "arg0" if (action.args and eid in action.args) else "front"
            return {
                "effect_kind": "disc_overwrite",
                "effect_sig": f"disc_t:a{la}:{lv_old}->{lv_new}",
                "target_role": t_role,
                "disc_attr_local": la,
                "disc_prev_val_local": lv_old,
                "disc_next_val_local": lv_new,
                "del_rels": tuple(del_rels),
                "consumed_held_sig": consumed_held_sig,
            }

        # 4. Structural edge add/del or presence-toggle attachment (pickup/drop/graph-move!)
        #    Strictly prioritize edges incident on `focal` (`s == focal`) so `drop(item)` records
        #    `edge_del:r_hold` instead of grabbing the non-focal item's restored location edge!
        add_rels_f: list[int] = []
        del_rels_f: list[int] = []
        t_role_s = "front"
        focal_edge_events = [
            (k, p) for k, p in struct_c if k in ("edge_add", "edge_del") and p[0] == focal
        ]
        use_edge_events = focal_edge_events if focal_edge_events else [
            (k, p) for k, p in struct_c if k in ("edge_add", "edge_del")
        ]
        for kind, payload in use_edge_events:
            s, raw_r, d = payload
            lr = scope.local_rel(raw_r)
            if kind == "edge_add" and lr not in add_rels_f:
                add_rels_f.append(lr)
            elif kind == "edge_del" and lr not in del_rels_f:
                del_rels_f.append(lr)
            if action.args and d in action.args:
                t_role_s = "arg0"
        if add_rels_f or del_rels_f:
            if add_rels_f and del_rels_f and add_rels_f[0] == del_rels_f[0]:
                eff_sig = f"edge_move:r{add_rels_f[0]}"
            elif add_rels_f:
                eff_sig = f"edge_add:r{add_rels_f[0]}"
            else:
                eff_sig = f"edge_del:r{del_rels_f[0]}"
            # Also capture simultaneous spatial presence deletion/restoration (e.g. BabyAI pickup/drop
            # which BOTH adds/deletes `(focal, hold_rel, item)` AND removes/restores `cont[item]`)!
            pres_ch = 0
            for kind_p, payload_p in struct_c:
                if kind_p == "pres_del" and payload_p[0] != focal:
                    pres_ch = -1
                    break
                if kind_p == "pres_add" and payload_p[0] != focal:
                    pres_ch = 1
                    break
            return {
                "effect_kind": "struct_edge",
                "effect_sig": eff_sig,
                "target_role": t_role_s,
                "add_rels": tuple(add_rels_f),
                "del_rels": tuple(del_rels_f),
                "pres_change": pres_ch,
            }

        for kind, payload in struct_c:
            if kind in ("pres_del", "pres_add"):
                e, _fid = payload
                if e != focal:
                    t_role = "arg0" if (action.args and e in action.args) else "front"
                    return {
                        "effect_kind": "struct_edge",
                        "effect_sig": f"{kind}:attach",
                        "target_role": t_role,
                        "add_rels": (VIRTUAL_PRES_ATTACH_REL,) if kind == "pres_del" else (),
                        "del_rels": (VIRTUAL_PRES_ATTACH_REL,) if kind == "pres_add" else (),
                        "pres_change": -1 if kind == "pres_del" else 1,
                    }

        return None

    def get_held_entities(self, slot_state: BeliefSlotState, scope: StreamSymbolTable, focal: int) -> set[int]:
        """Return entities currently attached/held by `focal` via `ATTACHMENT_DEG1` or `pres == 0`."""
        held: set[int] = set()
        if focal < 0:
            return held
        attach_lrs = set(self.role_aligner.get_attachment_rels(scope))
        cont_lrs = set(self.role_aligner.get_containment_rels(scope))
        for s_e, raw_r, d_e in slot_state.base_edges:
            if s_e == focal and d_e != focal and not is_derived_rel(raw_r):
                lr_e = scope.rel_to_local.get(int(raw_r), -1)
                if lr_e in attach_lrs or (lr_e >= 0 and lr_e not in cont_lrs and scope.rel_max_outdeg.get(lr_e, 0) <= 1 and scope.rel_max_indeg.get(lr_e, 0) <= 1):
                    held.add(d_e)
        if slot_state.coord_fibers:
            cf0 = slot_state.coord_fibers[0]
            focal_set = set(slot_state.focal_entities)
            for e in slot_state.entities:
                if e != focal and e not in focal_set and slot_state.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                    held.add(e)
        return held

    def has_contact(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
        *,
        require_facing: bool = False,
    ) -> bool:
        """Observable exposure indicator `Contact(u, v)` (§2.2.1)."""
        if v is None or u < 0 or u == v:
            return True
        if slot_state.coord_fibers:
            cf0 = slot_state.coord_fibers[0]
            # Attached/held entities (`pres == 0`) are always in contact with focal
            if slot_state.pres.get(v, {}).get(cf0, 0.0) < 0.5:
                return True
            up = slot_state.z_mean.get(u, {}).get(cf0)
            vp = slot_state.z_mean.get(v, {}).get(cf0)
            if up is None or vp is None or len(up) != len(vp):
                return False
            d1 = float(np.sum(np.abs(vp - up)))
            if d1 > 1.35:
                return False
            if require_facing and self.role_aligner.get_ego_cyclic_attrs(scope):
                fd = self.get_focal_facing_delta(slot_state, scope)
                if fd is not None and len(fd) >= len(up) and float(np.linalg.norm(fd[: len(up)])) > 0.25:
                    return float(np.sum(np.abs((up + fd[: len(up)]) - vp))) <= 0.45
            return True

        # Non-spatial relational graph scope
        # 1. Direct incident edge between u and v
        for s_e, _r, d_e in slot_state.base_edges:
            if (s_e == u and d_e == v) or (s_e == v and d_e == u):
                return True
        # 2. Shared containment node `r_loc(u) == r_loc(v)` (if scope has a containment relation!)
        cont_lrs = self.role_aligner.get_containment_rels(scope)
        if not cont_lrs:
            # Infer containment rel from max_outdeg <= 1 and max_indeg >= 2 even before role refresh
            cont_lrs = [
                lr for lr, ind in scope.rel_max_indeg.items()
                if ind >= 2 and scope.rel_max_outdeg.get(lr, 0) <= 1
            ]
        if cont_lrs:
            cont_raws = {scope.raw_rel_for_local(lr) for lr in cont_lrs}
            cont_raws.discard(None)
            u_nodes = {d_e for s_e, r_e, d_e in slot_state.base_edges if s_e == u and r_e in cont_raws}
            if u_nodes:
                if v in u_nodes:
                    return True
                v_nodes = {d_e for s_e, r_e, d_e in slot_state.base_edges if s_e == v and r_e in cont_raws}
                if v_nodes:
                    return bool(u_nodes & v_nodes)
                # If v has no containment node (e.g. currently held by u), check attachment
                return v in self.get_held_entities(slot_state, scope, u)
        # Single shared workspace (no containment nodes in scope) -> all entities are in contact
        return True

    def compute_contact_graph(self, slot_state: BeliefSlotState, scope: StreamSymbolTable) -> frozenset[tuple[int, int]]:
        """Compute pairs `(focal, v)` currently satisfying `Contact(focal, v) == True`."""
        if not slot_state.focal_entities:
            return frozenset()
        u = slot_state.focal_entities[0]
        pairs: list[tuple[int, int]] = [(u, u)]
        for v in slot_state.entities:
            if v != u and self.has_contact(slot_state, scope, u, v):
                pairs.append((u, v))
        return frozenset(pairs)

    def resolve_uv_for_action(
        self,
        slot_state: BeliefSlotState,
        scope: StreamSymbolTable,
        action: ActionCall,
        mode: OperatorSlot | None = None,
    ) -> tuple[int, int | None]:
        focal = slot_state.focal_entities[0] if slot_state.focal_entities else -1
        if action.args:
            if len(action.args) >= 2:
                if focal >= 0 and action.args[0] == focal:
                    return focal, action.args[1]
                # Explicitly parameterized binary operator (e.g. `DIP(stone, potion)` with focal_entities=()):
                # operand 0 is `u`, operand 1 is `v` — completely symmetric across all entity IDs including 0!
                return action.args[0], action.args[1]
            if focal >= 0:
                return focal, action.args[0]
            return action.args[0], None
        if focal < 0:
            return -1, None
        # 0-arg action: resolve v_front via learned translation delta if spatial!
        delta_ov = None
        if mode is not None and mode.effect_kind == "translation" and float(np.linalg.norm(mode.theta_mean[:2])) > 0.25:
            delta_ov = mode.theta_mean
        v_front = self.resolve_front_entity(slot_state, scope, delta_override=delta_ov)
        return focal, v_front

    def observe_transition(
        self,
        prev_state: RelState,
        action: ActionCall,
        next_state: RelState,
        *,
        reward: float = 0.0,
        done: bool = False,
        prev_slot_override: BeliefSlotState | None = None,
    ) -> ThreeSignalOutput:
        self.stats["observe_count"] += 1
        scope = self.scope_detector.detect_scope(prev_state, freeze=self.config.freeze_weights)
        sup_pair = self.scope_detector.consume_pending_superset_inherit()
        if sup_pair is not None:
            self._inherit_scope_kinematics(sup_pair[0], sup_pair[1])
        prev_slot = prev_slot_override if prev_slot_override is not None else self.filter.ingest(prev_state, scope_id=scope.scope_id)
        next_slot = self.filter.ingest(next_state, scope_id=scope.scope_id)

        self.role_aligner.update_from_state(scope, prev_state, freeze=self.config.freeze_weights)
        self.role_aligner.update_from_state(scope, next_state, freeze=self.config.freeze_weights)

        w_change, changed_ents, obs_delta, trial_reset = self.filter.extract_observed_delta(prev_slot, next_slot)

        # Update role aligner from observed transition
        self.role_aligner.update_from_transition(
            scope,
            prev_state,
            action.act_id,
            action.args,
            obs_delta,
            reward=reward,
            done=done,
            trial_reset=trial_reset,
            freeze=self.config.freeze_weights,
        )

        # Score active modes for surprise calculation BEFORE updating
        la = scope.local_act(action.act_id, freeze=self.config.freeze_weights)
        existing_modes = self.active_modes_for_action(scope, action.act_id)
        u_eval, v_eval = self.resolve_uv_for_action(prev_slot, scope, action)
        z_u = self.encode_entity_z(prev_slot, scope, u_eval)
        z_v = self.encode_entity_z(prev_slot, scope, v_eval)
        g_dyn = self.pooler.pool(prev_slot, scope, u_eval, v_eval)

        q_assign: dict[int, float] = {}
        max_pred_p = 0.0
        if existing_modes:
            sids = [m.slot_id for m in existing_modes]
            probs = self.predict_modes_batch(
                sids,
                np.repeat(z_u[None, :], len(sids), axis=0),
                np.repeat(z_v[None, :], len(sids), axis=0),
                np.repeat(g_dyn[None, :], len(sids), axis=0),
            )
            for m, p in zip(existing_modes, probs):
                q_assign[m.slot_id] = float(p)
                if float(p) > max_pred_p:
                    max_pred_p = float(p)

        # Update k=4 history ring buffer
        if la >= 0:
            self._recent_history.append((la, 1 if w_change > 0.5 else 0))

        assigned_mode = -1
        s_surprise = 0.0

        if self.config.freeze_weights:
            if (w_change > 0.5 and max_pred_p < 0.35) or (w_change < 0.5 and max_pred_p > 0.65):
                s_surprise = 1.0
                self.stats["surprise_count"] += 1
            return ThreeSignalOutput(
                w_change=w_change,
                q_assign=q_assign,
                assigned_mode=assigned_mode,
                s_surprise=s_surprise,
                changed_entities=changed_ents,
                observed_delta=obs_delta,
                trial_reset=trial_reset,
            )

        # --- Positive transition ---
        if w_change > 0.5 or trial_reset or abs(reward) > 1e-6:
            desc = self._infer_mode_descriptor(prev_slot, action, next_slot, scope, obs_delta, reward, done, trial_reset)
            if desc is not None and la >= 0:
                sl = self.get_or_create_op_slot(scope, la, desc["effect_sig"])
                if sl is not None:
                    assigned_mode = sl.slot_id
                    prev_p = q_assign.get(sl.slot_id, 0.0)
                    if prev_p < 0.35 and sl.n_pos >= 1:
                        s_surprise = 1.0
                    elif sl.n_pos == 0:
                        s_surprise = 1.0

                    sl.effect_kind = desc["effect_kind"]
                    sl.target_role = desc["target_role"]
                    sl.n_pos += 1
                    sl.ep_n_pos += 1
                    self._op_modes_cache.pop((scope.scope_id, la), None)
                    if desc["effect_kind"] == "translation":
                        sl.translation_roles = desc["translation_roles"]
                        sl.token_sig = desc.get("token_sig")
                        sl.consumes_arg = bool(desc.get("consumes_arg", False))
                        sl.is_episodic = bool(desc.get("is_episodic", False))
                        dvec = np.asarray(desc["dvec"], dtype=np.float64)
                        padded = np.zeros(DELTA_DIM, dtype=np.float64)
                        ln = min(DELTA_DIM, len(dvec))
                        padded[:ln] = dvec[:ln]
                        cnt = sl.ep_n_pos if sl.is_episodic else sl.n_pos
                        if cnt <= 1:
                            sl.theta_mean = padded
                            sl.theta_var = np.full(DELTA_DIM, 0.10, dtype=np.float64)
                        else:
                            alpha = 1.0 / float(min(cnt, 20))
                            err = padded - sl.theta_mean
                            sl.theta_mean = sl.theta_mean + alpha * err
                            sl.aleat_var = (1.0 - alpha) * sl.aleat_var + alpha * (err * err)
                            sl.theta_var = np.maximum(1e-4, sl.aleat_var / float(cnt))
                        # Learn facing delta for 0-arg TRANS_SINGLE (ZERO hardcoded compass!)
                        if not action.args and sl.translation_roles == ("focal",) and prev_slot.focal_entities:
                            focal = prev_slot.focal_entities[0]
                            # Remove newly entered cell from blocked_empty_cells if it was ever mis-added
                            if next_slot.coord_fibers and focal in next_slot.z_mean and next_slot.coord_fibers[0] in next_slot.z_mean[focal]:
                                entered = tuple(int(round(float(x))) for x in next_slot.z_mean[focal][next_slot.coord_fibers[0]])
                                self.blocked_empty_cells.get(scope.scope_id, set()).discard(entered)
                            for ego_la in self.role_aligner.get_ego_cyclic_attrs(scope):
                                raw_a = scope.raw_attr_for_local(ego_la)
                                if raw_a is not None and raw_a in prev_slot.disc.get(focal, {}):
                                    lv = scope.local_val(ego_la, prev_slot.disc[focal][raw_a])
                                    self.facing_delta_by_ego[(scope.scope_id, ego_la, lv)] = sl.theta_mean.copy()
                                    self._complete_cyclic_facing_group(scope, ego_la)
                            # If focal stepped onto an existing spatial entity (e.g. open door/goal), mark passable!
                            if v_eval is not None and prev_slot.coord_fibers:
                                v_sig = self.entity_local_sig(prev_slot, scope, v_eval)
                                self.passable_move_sigs.setdefault(scope.scope_id, set()).add(v_sig)
                                self.blocked_move_sigs.setdefault(scope.scope_id, set()).discard(v_sig)
                        # Record delta replay (zero eu for episodic translation-invariant shifts: DeltaHead(op_code, 0)!)
                        z_delta_in = np.zeros_like(z_u) if sl.is_episodic else z_u.copy()
                        self.delta_replay.append((sl.slot_id, z_delta_in, padded.astype(np.float32)))
                    elif desc["effect_kind"] == "disc_overwrite":
                        sl.disc_attr_local = int(desc["disc_attr_local"])
                        sl.disc_prev_val_local = int(desc["disc_prev_val_local"])
                        sl.disc_next_val_local = int(desc["disc_next_val_local"])
                        if desc.get("del_rels"):
                            sl.del_rels_local = tuple(desc["del_rels"])
                        if desc.get("consumed_held_sig") is not None:
                            sl.req_held_sigs.add(desc["consumed_held_sig"])
                        self.snap_replay.append((sl.slot_id, (z_u if sl.target_role == "focal" else z_v).copy(), sl.disc_next_val_local % MAX_VAL_BUCKETS))
                    elif desc["effect_kind"] == "struct_edge":
                        sl.add_rels_local = tuple(desc["add_rels"])
                        sl.del_rels_local = tuple(desc["del_rels"])
                        sl.pres_change = int(desc["pres_change"])
                    elif desc["effect_kind"] == "reward_terminal":
                        sl.reward_mean = sl.reward_mean + (desc["reward_val"] - sl.reward_mean) / float(sl.n_pos)
                        if desc["effect_sig"] == "stop_trial":
                            self.stop_local_acts.setdefault(scope.scope_id, set()).add(la)
                        else:
                            self.reward_local_acts.setdefault(scope.scope_id, set()).add(la)

                    # Resolve actual target entity for witness storage
                    wt_v = v_eval
                    if wt_v is None and action.args:
                        wt_v = action.args[0]
                    elif wt_v is None and sl.effect_kind in ("disc_overwrite", "struct_edge") and obs_delta["disc"]:
                        wt_v = obs_delta["disc"][0][0]
                    elif wt_v is None and sl.effect_kind == "struct_edge" and obs_delta["struct"]:
                        k0, p0 = obs_delta["struct"][0]
                        if k0 in ("edge_add", "edge_del"):
                            wt_v = p0[2]
                        elif k0 in ("pres_del", "pres_add"):
                            wt_v = p0[0]
                    elif wt_v is None and sl.effect_kind == "translation" and len(sl.translation_roles) >= 2:
                        for e_m, _f, _dv, _mh in obs_delta["cont"]:
                            if e_m != u_eval:
                                wt_v = e_m
                                break

                    if wt_v is not None and wt_v != u_eval:
                        sl.pos_target_sigs.add(self.entity_local_sig(prev_slot, scope, wt_v))
                        if self.has_contact(prev_slot, scope, u_eval, wt_v):
                            sl.n_contact_pos += 1
                            if sl.effect_kind in ("disc_overwrite", "struct_edge") and sl.target_role != "focal":
                                is_graph_reloc = (
                                    sl.effect_kind == "struct_edge"
                                    and bool(sl.add_rels_local)
                                    and bool(sl.del_rels_local)
                                    and sl.add_rels_local[0] == sl.del_rels_local[0]
                                )
                                if not is_graph_reloc:
                                    sl.contact_required = True

                    z_vt = self.encode_entity_z(prev_slot, scope, wt_v)
                    g_t = self.pooler.pool(prev_slot, scope, u_eval, wt_v)
                    self.record_transition_sample(sl.slot_id, z_u, z_vt, g_t, 1.0)
                    self._record_witness(sl, prev_slot, u_eval, wt_v, 1)

                    # Record DAVI distance sample (1-step neighbor)
                    if prev_slot.focal_entities and next_slot.focal_entities:
                        z_next_u = self.encode_entity_z(next_slot, scope, next_slot.focal_entities[0])
                        self.davi_replay.append((z_u.copy(), z_next_u.copy(), 1.0))

        # --- Explicit negative (no-op / blocked) transition ---
        else:
            if max_pred_p > 0.55:
                s_surprise = 1.0
            if existing_modes:
                for m in existing_modes:
                    # Resolve v_m using the mode's OWN learned translation delta when 0-arg!
                    v_m = v_eval
                    if (
                        m.effect_kind == "translation"
                        and not action.args
                        and prev_slot.coord_fibers
                        and float(np.linalg.norm(m.theta_mean[:2])) > 0.25
                    ):
                        v_m = self.resolve_front_entity(prev_slot, scope, delta_override=m.theta_mean)

                    # Only attribute negative to matching ego/token/target mode!
                    if m.effect_kind == "translation" and not action.args and m.translation_roles == ("focal",):
                        if not self._ego_matches_mode(prev_slot, scope, m):
                            continue
                        if v_m is not None:
                            v_sig = self.entity_local_sig(prev_slot, scope, v_m)
                            if v_sig not in self.passable_move_sigs.get(scope.scope_id, set()):
                                self.blocked_move_sigs.setdefault(scope.scope_id, set()).add(v_sig)
                        elif prev_slot.coord_fibers and prev_slot.focal_entities:
                            # Empty-front translation blocked => learned grid boundary cell!
                            # Geometric boundary clipping is NOT translation-invariant operator inapplicability,
                            # so record the boundary coordinate and skip poisoning `g_dyn` on empty cells (`v=None`).
                            fpos = prev_slot.z_mean.get(prev_slot.focal_entities[0], {}).get(prev_slot.coord_fibers[0])
                            if fpos is not None and float(np.linalg.norm(m.theta_mean[: len(fpos)])) > 0.25:
                                bcell = tuple(int(round(float(fpos[k]) + float(m.theta_mean[k]))) for k in range(len(fpos)))
                                self.blocked_empty_cells.setdefault(scope.scope_id, set()).add(bcell)
                            continue
                    if m.effect_kind == "translation" and len(m.translation_roles) >= 2:
                        if not self._ego_matches_mode(prev_slot, scope, m):
                            continue
                        if v_m is None:
                            continue
                        # Only record negative on pushable target sigs (never walls!)
                        if m.pos_target_sigs and self.entity_local_sig(prev_slot, scope, v_m) not in m.pos_target_sigs:
                            continue
                    if m.effect_kind == "struct_edge" and m.add_rels_local and not m.del_rels_local and u_eval >= 0:
                        # Pure attachment addition (`ATTACH_ADD`, e.g. gather/pickup) failing while `u_eval`
                        # ALREADY holds a degree-1 attachment edge is a structural capacity-1 conflict (enforced
                        # directly by `planner.py`), NOT operator inapplicability on `v_m`!
                        already_holding = False
                        for lr_a in m.add_rels_local:
                            rr_a = scope.raw_rel_for_local(lr_a)
                            if rr_a is not None and rr_a >= 0:
                                if any(s_e == u_eval and r_e == rr_a and d_e != u_eval for s_e, r_e, d_e in prev_slot.base_edges):
                                    already_holding = True
                                    break
                        if already_holding:
                            continue
                    if m.effect_kind == "disc_overwrite" and m.target_role == "focal":
                        if not self._disc_prev_matches_mode(prev_slot, scope, u_eval, m):
                            continue
                    if m.effect_kind == "disc_overwrite" and m.target_role == "held":
                        if v_m is None:
                            continue
                        if m.pos_target_sigs and self.entity_local_sig(prev_slot, scope, v_m) not in m.pos_target_sigs:
                            continue
                    elif m.effect_kind == "disc_overwrite" and m.target_role != "focal":
                        if v_m is None or not self._disc_prev_matches_mode(prev_slot, scope, v_m, m):
                            continue
                    # §2.2.1 Contact-Conditioned Local SCM Exposure Positivity Rule:
                    # Non-contact failures on contact-requiring ops update `n_noncontact_neg` ONLY
                    # and NEVER pollute `n_neg`, `witnesses`, or negative neural replay!
                    if (
                        self.config.use_contact_gating
                        and m.target_role != "focal"
                        and m.effect_kind in ("disc_overwrite", "struct_edge")
                        and not (
                            m.effect_kind == "struct_edge"
                            and bool(m.add_rels_local)
                            and bool(m.del_rels_local)
                            and m.add_rels_local[0] == m.del_rels_local[0]
                        )
                        and v_m is not None
                        and not self.has_contact(prev_slot, scope, u_eval, v_m, require_facing=(not action.args))
                    ):
                        m.n_noncontact_neg += 1
                        continue
                    if m.token_sig is not None:
                        if len(action.args) < 2:
                            continue
                        arg_mod = action.args[1]
                        cur_tok = tuple(
                            sorted(
                                (scope.local_attr(a), scope.local_val(scope.local_attr(a), v))
                                for a, v in prev_slot.disc.get(arg_mod, {}).items()
                            )
                        )
                        # Strict token_sig isolation: dipping Potion A NEVER poisons Potions B-F!
                        if cur_tok != m.token_sig:
                            continue
                        # Geometric boundary-face clipping on an episodic continuous shift is NOT operator inapplicability
                        if m.is_episodic and m.effect_kind == "translation":
                            continue
                    m.n_neg += 1
                    m.ep_n_neg += 1
                    z_vm = self.encode_entity_z(prev_slot, scope, v_m)
                    g_m = self.pooler.pool(prev_slot, scope, u_eval, v_m)
                    self.record_transition_sample(m.slot_id, z_u, z_vm, g_m, 0.0)
                    self._record_witness(m, prev_slot, u_eval, v_m, 0)

        if s_surprise > 0.5:
            self.stats["surprise_count"] += 1

        # Any cell where focal (or a movable entity) is observed standing is strictly interior, never a boundary!
        bcells = self.blocked_empty_cells.get(scope.scope_id)
        if bcells and next_slot.coord_fibers:
            cf0 = next_slot.coord_fibers[0]
            for fe in next_slot.focal_entities:
                fp = next_slot.z_mean.get(fe, {}).get(cf0)
                if fp is not None:
                    bcells.discard(tuple(int(round(float(x))) for x in fp))

        # Detect single-operator aliasing shift (only on established scopes with n_pos >= 5 so
        # newly entered V2 scopes like B5b never split spuriously on early deadbolt failures!)
        aliasing_split = False
        if s_surprise > 0.5 and w_change < 0.5 and existing_modes and scope.episodes_seen >= 6:
            for m in existing_modes:
                if (
                    m.effect_kind == "disc_overwrite"
                    and m.target_role != "focal"
                    and m.n_pos >= 5
                    and m.n_neg == 0
                    and (not m.required_lat_slots)
                    and v_eval is not None
                    and self.has_contact(prev_slot, scope, u_eval, v_eval, require_facing=(not action.args))
                    and self._disc_prev_matches_mode(prev_slot, scope, v_eval, m)
                    and q_assign.get(m.slot_id, 0.0) >= 0.65
                ):
                    aliasing_split = True
                    break

        # Update BOCPD for unannounced recycled-ID or aliasing stream shifts!
        # Suppress false positive BOCPD splits when `w_change > 0.5` is simply a first-time facing/direction
        # (e.g. stepping East into the right room after unlocking a door) with NO ego-matching prior mode!
        ego_matching_established = any(
            m.n_pos >= 5
            and m.n_neg == 0
            and (not m.required_lat_slots)
            and (not m.required_pred_slots)
            and (
                (m.effect_kind == "translation" and self._ego_matches_mode(prev_slot, scope, m))
                or (m.effect_kind == "disc_overwrite" and self._disc_prev_matches_mode(prev_slot, scope, u_eval if m.target_role == "focal" else (v_eval if v_eval is not None else u_eval), m))
                or m.effect_kind not in ("translation", "disc_overwrite")
            )
            for m in existing_modes
        )
        contact_ok_bocpd = (
            (not self.config.use_contact_gating)
            or (v_eval is None)
            or self.has_contact(prev_slot, scope, u_eval, v_eval, require_facing=(not action.args))
        )
        has_pure_det_mode = any(
            m.n_pos >= 5 and m.n_neg == 0 and (not m.required_lat_slots)
            for m in existing_modes
        )
        high_conf_viol = bool(
            s_surprise > 0.5
            and (
                (w_change < 0.5 and max_pred_p >= 0.72 and has_pure_det_mode and contact_ok_bocpd)
                or (w_change > 0.5 and max_pred_p <= 0.25 and ego_matching_established)
            )
        )
        split_parent_id = self.scope_detector.observe_surprise_for_bocpd(
            prev_state,
            s_surprise > 0.5,
            freeze=self.config.freeze_weights,
            high_conf_violation=high_conf_viol,
            aliasing_split=aliasing_split,
        )
        if split_parent_id is not None:
            self.stats["bocpd_splits"] = self.scope_detector.bocpd_splits
            if aliasing_split:
                new_sc = self.scope_detector.get_active_scope()
                self._inherit_scope_kinematics(split_parent_id, new_sc.scope_id)

        # Discover antipodal translation pairs (rho_inv)
        self._update_inverse_pairs(scope)

        return ThreeSignalOutput(
            w_change=w_change,
            q_assign=q_assign,
            assigned_mode=assigned_mode,
            s_surprise=s_surprise,
            changed_entities=changed_ents,
            observed_delta=obs_delta,
            trial_reset=trial_reset,
        )

    def _ego_matches_mode(self, slot_state: BeliefSlotState, scope: StreamSymbolTable, m: OperatorSlot) -> bool:
        if ":ego_aligned" in m.effect_sig or not slot_state.focal_entities:
            return True
        ego_attrs = self.role_aligner.get_ego_cyclic_attrs(scope)
        if ":e" not in m.effect_sig:
            # Once an EGO_CYCLIC attribute is learned, retire any legacy pre-turn untagged `trans:focal` mode!
            if ego_attrs and m.effect_kind == "translation" and m.translation_roles == ("focal",):
                return False
            return True
        focal = slot_state.focal_entities[0]
        for ego_la in ego_attrs:
            raw_a = scope.raw_attr_for_local(ego_la)
            if raw_a is not None and raw_a in slot_state.disc.get(focal, {}):
                lv = scope.local_val(ego_la, slot_state.disc[focal][raw_a], freeze=True)
                if f":e{ego_la}={lv}" in m.effect_sig:
                    return True
                return False
        return True

    def _disc_prev_matches_mode(self, slot_state: BeliefSlotState, scope: StreamSymbolTable, eid: int, m: OperatorSlot) -> bool:
        if m.disc_attr_local < 0 or m.disc_prev_val_local < 0:
            return True
        raw_a = scope.raw_attr_for_local(m.disc_attr_local)
        if raw_a is None or raw_a not in slot_state.disc.get(eid, {}):
            return False
        lv = scope.val_to_local.get(m.disc_attr_local, {}).get(int(slot_state.disc[eid][raw_a]), -1)
        return lv == m.disc_prev_val_local

    def record_transition_sample(
        self,
        slot_id: int,
        z_u: np.ndarray,
        z_v: np.ndarray,
        g_dyn: np.ndarray,
        label: float,
    ) -> None:
        g_use = g_dyn.copy()
        sl_rec = self.slots.get(int(slot_id))
        if (
            sl_rec is not None
            and (sl_rec.target_role in ("focal", "held") or sl_rec.effect_kind == "struct_edge")
        ):
            # SCM parent isolation `PA(m)`: non-gated focal locomotion/turns, held-mutator, and attachment
            # modes must not suffer spurious confounding from unrelated V1 (`g_dyn[8:32]`) or V2 (`g_dyn[32:48]`)!
            if not sl_rec.required_pred_slots:
                g_use[8:32] = 0.0
            if not self.config.enable_history_k and not sl_rec.required_lat_slots:
                g_use[32:48] = 0.0
        item = (int(slot_id), z_u.copy(), z_v.copy(), g_use, float(label))
        self.transition_replay.append(item)
        if label > 0.5:
            self._slot_pos_replay.setdefault(int(slot_id), deque(maxlen=20)).append(item)
        else:
            self._slot_neg_replay.setdefault(int(slot_id), deque(maxlen=20)).append(item)

    def _record_witness(
        self,
        sl: OperatorSlot,
        slot_state: BeliefSlotState,
        u: int,
        v: int | None,
        y: int,
    ) -> None:
        """Store compact ephemeral witness snapshot for `V1`/`V2` (RAM only, <= 64/mode)."""
        # Keep shallow immutable copies needed for V1 predicate evaluation
        snap = {
            "entities": slot_state.entities,
            "focal_entities": slot_state.focal_entities,
            "pres": {e: dict(d) for e, d in slot_state.pres.items()},
            "disc": {e: dict(d) for e, d in slot_state.disc.items()},
            "base_edges": slot_state.base_edges,
            "coord_adj_edges": slot_state.coord_adj_edges,
            "coord_fibers": slot_state.coord_fibers,
            "active_predicates": slot_state.active_predicates,
            "latent_beliefs": dict(slot_state.latent_beliefs),
            "u": int(u),
            "v": None if v is None else int(v),
            "y": int(y),
        }
        sl.witnesses.append(snap)
        if len(sl.witnesses) > 64:
            # Retain balanced positives & negatives
            pos = [w for w in sl.witnesses if w["y"] == 1][-32:]
            neg = [w for w in sl.witnesses if w["y"] == 0][-32:]
            sl.witnesses = pos + neg

    def _update_inverse_pairs(self, scope: StreamSymbolTable) -> None:
        trans = [
            sl
            for sl in self.slots.values()
            if sl.kind == "operator"
            and sl.scope_id == scope.scope_id
            and sl.effect_kind == "translation"
            and (sl.ep_n_pos >= 1 if sl.is_episodic else sl.n_pos >= 1)
        ]
        cur_pairs: set[tuple[int, int]] = set()
        for i in range(len(trans)):
            d1 = trans[i].theta_mean
            n1 = float(np.linalg.norm(d1))
            if n1 < 0.25:
                continue
            for j in range(i + 1, len(trans)):
                d2 = trans[j].theta_mean
                n2 = float(np.linalg.norm(d2))
                if n2 < 0.25:
                    continue
                cos = float(np.dot(d1, d2) / (n1 * n2))
                if cos <= -0.82 and abs(n1 - n2) / max(n1, n2) <= 0.35:
                    cur_pairs.add((min(trans[i].slot_id, trans[j].slot_id), max(trans[i].slot_id, trans[j].slot_id)))
        self.inverse_slot_pairs = cur_pairs
        if len(cur_pairs) > self.peak_inverse_pairs:
            self.peak_inverse_pairs = len(cur_pairs)

    def current_antipodal_deltas(self) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for s1, s2 in sorted(self.inverse_slot_pairs):
            m1 = self.slots.get(s1)
            m2 = self.slots.get(s2)
            if m1 is not None and m2 is not None:
                out.append((m1.theta_mean, m2.theta_mean))
        return out

    # -------------------------------------------------------------------------
    # Consolidation (20 AdamW steps + EWC Anchor for Continual Retention)
    # -------------------------------------------------------------------------

    def _complete_cyclic_facing_group(self, scope: StreamSymbolTable, ego_la: int) -> None:
        """Complete missing facing vectors by Z_4 group closure (2-hop antipodal negation & 3-of-4 zero-sum)."""
        all_lvs = sorted(set(scope.val_to_local.get(ego_la, {}).values()))
        if len(all_lvs) != 4:
            return
        # 1. Exact 2-hop antipodal closure along any learned cyclic EGO_TURN operator (`v -> v1 -> v2 => delta(v2) = -delta(v)`)
        by_turn_act: dict[int, dict[int, int]] = {}
        for sl in self.slots.values():
            if (
                sl.scope_id == scope.scope_id
                and sl.effect_kind == "disc_overwrite"
                and sl.target_role == "focal"
                and sl.disc_attr_local == ego_la
                and sl.disc_prev_val_local >= 0
                and sl.disc_next_val_local >= 0
                and sl.disc_prev_val_local != sl.disc_next_val_local
            ):
                by_turn_act.setdefault(sl.local_act, {})[sl.disc_prev_val_local] = sl.disc_next_val_local
        for trans in by_turn_act.values():
            for v0, v1 in list(trans.items()):
                v2 = trans.get(v1)
                if v2 is not None and v2 != v0:
                    k0 = (scope.scope_id, ego_la, v0)
                    k2 = (scope.scope_id, ego_la, v2)
                    if k0 in self.facing_delta_by_ego and k2 not in self.facing_delta_by_ego:
                        v_src = self.facing_delta_by_ego[k0]
                        if 0.7 <= float(np.linalg.norm(v_src)) <= 1.3:
                            self.facing_delta_by_ego[k2] = (-v_src).astype(np.float64)
                    elif k2 in self.facing_delta_by_ego and k0 not in self.facing_delta_by_ego:
                        v_src = self.facing_delta_by_ego[k2]
                        if 0.7 <= float(np.linalg.norm(v_src)) <= 1.3:
                            self.facing_delta_by_ego[k0] = (-v_src).astype(np.float64)

        # 2. 3-of-4 zero-sum closure
        known = [
            (lv, self.facing_delta_by_ego[(scope.scope_id, ego_la, lv)])
            for lv in all_lvs
            if (scope.scope_id, ego_la, lv) in self.facing_delta_by_ego
        ]
        if len(known) != 3:
            return
        missing = [lv for lv in all_lvs if (scope.scope_id, ego_la, lv) not in self.facing_delta_by_ego]
        if len(missing) != 1:
            return
        if not all(0.7 <= float(np.linalg.norm(v)) <= 1.3 for _, v in known):
            return
        inferred = -sum(v for _, v in known)
        if 0.7 <= float(np.linalg.norm(inferred)) <= 1.3:
            self.facing_delta_by_ego[(scope.scope_id, ego_la, missing[0])] = np.asarray(inferred, dtype=np.float64)

    def _inherit_scope_kinematics(self, parent_scope_id: int, child_scope_id: int) -> None:
        """Copy learned navigation kinematics & pure focal/attach slots on superset/aliasing child scopes without mutating parent."""
        for (sc, la, lv), vec in list(self.facing_delta_by_ego.items()):
            if sc == parent_scope_id:
                self.facing_delta_by_ego[(child_scope_id, la, lv)] = vec.copy()
        child_scope = self.scope_detector.scopes.get(child_scope_id)
        if child_scope is not None:
            for ego_la in self.role_aligner.get_ego_cyclic_attrs(child_scope):
                self._complete_cyclic_facing_group(child_scope, ego_la)
        if parent_scope_id in self.blocked_move_sigs:
            self.blocked_move_sigs[child_scope_id] = set(self.blocked_move_sigs[parent_scope_id])
        if parent_scope_id in self.passable_move_sigs:
            self.passable_move_sigs[child_scope_id] = set(self.passable_move_sigs[parent_scope_id])
        if parent_scope_id in self.blocked_empty_cells:
            self.blocked_empty_cells[child_scope_id] = set(self.blocked_empty_cells[parent_scope_id])
        child_scope = self.scope_detector.scopes.get(child_scope_id)
        if child_scope is None or self.config.freeze_weights:
            return
        # Clone pure kinematic focal turns/walks & attachment ops (NEVER non-focal disc_overwrite like doors!)
        for sl in list(self.slots.values()):
            if sl.kind != "operator" or sl.scope_id != parent_scope_id:
                continue
            is_kinematic = (
                (sl.effect_kind == "disc_overwrite" and sl.target_role == "focal")
                or (sl.effect_kind == "translation" and sl.translation_roles == ("focal",))
                or (sl.effect_kind == "struct_edge")
            )
            if not is_kinematic:
                continue
            key_c = (child_scope_id, int(sl.local_act), str(sl.effect_sig))
            if key_c in self.op_key_to_slot:
                continue
            dst = self.get_or_create_op_slot(child_scope, sl.local_act, sl.effect_sig, freeze=False)
            if dst is None:
                break
            dst.effect_kind = sl.effect_kind
            dst.target_role = sl.target_role
            dst.translation_roles = sl.translation_roles
            dst.theta_mean = sl.theta_mean.copy()
            dst.theta_var = sl.theta_var.copy()
            dst.aleat_var = sl.aleat_var.copy()
            dst.disc_attr_local = sl.disc_attr_local
            dst.disc_prev_val_local = sl.disc_prev_val_local
            dst.disc_next_val_local = sl.disc_next_val_local
            dst.add_rels_local = sl.add_rels_local
            dst.del_rels_local = sl.del_rels_local
            dst.pres_change = sl.pres_change
            dst.pos_target_sigs = set(sl.pos_target_sigs)
            dst.n_pos = max(1, min(sl.n_pos, 3))
            dst.n_neg = 0
            self.backend.copy_slot_weights(sl.slot_id, dst.slot_id)
            for item in list(self._slot_pos_replay.get(sl.slot_id, ()))[-3:]:
                self.record_transition_sample(dst.slot_id, item[1], item[2], item[3], item[4])
        for ego_la in self.role_aligner.get_ego_cyclic_attrs(child_scope):
            self._complete_cyclic_facing_group(child_scope, ego_la)
        self._invalidate_cache()

    def snapshot_ewc_anchor(self) -> None:
        """Store lightweight RAM-only diagonal anchor on shared basis, sensory & relational weights."""
        with torch.no_grad():
            if isinstance(self.backend, DynamicViews3Backend):
                for vi, vw in enumerate(self.backend.views):
                    key_b = f"v{vi}.B"
                    self._ewc_anchor[key_b] = vw.B.detach().clone()
                    self._ewc_fisher[key_b] = torch.ones_like(vw.B)
                    for pname, p in vw.sensory.named_parameters():
                        ks = f"v{vi}.sens.{pname}"
                        self._ewc_anchor[ks] = p.detach().clone()
                        self._ewc_fisher[ks] = torch.ones_like(p)
                for pname, p in list(self.backend.pool_fc1.named_parameters()) + list(self.backend.pool_fc2.named_parameters()):
                    kp = f"pool.{pname}.{p.shape}"
                    self._ewc_anchor[kp] = p.detach().clone()
                    self._ewc_fisher[kp] = torch.ones_like(p)
            else:
                for pname, p in self.backend.sensory.named_parameters():
                    ks = f"mlp.sens.{pname}"
                    self._ewc_anchor[ks] = p.detach().clone()
                    self._ewc_fisher[ks] = torch.ones_like(p)
                for mod_name, mod in (
                    ("msg_fc1", self.backend.msg_fc1),
                    ("msg_fc2", self.backend.msg_fc2),
                    ("rel_fc1", self.backend.rel_fc1),
                    ("rel_fc2", self.backend.rel_fc2),
                ):
                    for pname, p in mod.named_parameters():
                        kr = f"mlp.{mod_name}.{pname}"
                        self._ewc_anchor[kr] = p.detach().clone()
                        self._ewc_fisher[kr] = torch.ones_like(p)

    def consolidate(
        self,
        *,
        steps: int | None = None,
        lr: float | None = None,
    ) -> dict[str, Any]:
        if self.config.freeze_weights or (not self.transition_replay and not self.episodic_rel_stories):
            return {"steps": 0, "loss": 0.0}
        n_steps = self.config.consolidate_steps if steps is None else int(steps)
        use_lr = self.config.consolidate_lr if lr is None else float(lr)

        active_sc = self.scope_detector.active_scope_id
        active_sc_obj = self.scope_detector.scopes.get(active_sc)
        # Detect episodic maximize_reward scopes from goal_kinds (never fails even before slots exist!)
        active_slots = [sl for sl in self.slots.values() if sl.kind == "operator" and sl.scope_id == active_sc]
        is_episodic_scope = (
            (active_sc_obj is not None and "maximize_reward" in active_sc_obj.goal_kinds)
            or (bool(active_slots) and any(sl.is_episodic for sl in active_slots))
        )

        # Prepare slot-stratified balanced mini-batch across ALL seen interactive scopes!
        has_trans = (bool(self._slot_pos_replay) or len(self.transition_replay) >= 2) and self.backend.n_slots > 0
        replayed_sids: set[int] = set()
        if has_trans:
            act_batch: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
            old_must: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
            old_extra: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
            for sid, sl in self.slots.items():
                if sl.kind != "operator":
                    continue
                if is_episodic_scope and sl.scope_id != active_sc:
                    continue
                pos_d = list(self._slot_pos_replay.get(sid, ()))
                neg_d = list(self._slot_neg_replay.get(sid, ()))
                if sl.scope_id == active_sc:
                    if pos_d:
                        act_batch.extend(pos_d[-5:])
                    if neg_d:
                        act_batch.extend(neg_d[-5:])
                else:
                    # Stratify prior operator slots: guarantee >= 1 pos & >= 1 neg per prior slot!
                    if pos_d:
                        old_must.append(pos_d[-1])
                        if len(pos_d) >= 2:
                            old_extra.append(pos_d[-2])
                    if neg_d:
                        old_must.append(neg_d[-1])
                        if len(neg_d) >= 2:
                            old_extra.append(neg_d[-2])
            if len(act_batch) > 64:
                act_batch = self._rng.sample(act_batch, 64)
            old_cap = max(48, len(old_must))
            if len(old_must) + len(old_extra) > old_cap:
                rem = max(0, old_cap - len(old_must))
                old_batch = old_must + (self._rng.sample(old_extra, rem) if rem > 0 and old_extra else [])
            else:
                old_batch = old_must + old_extra
            batch = act_batch + old_batch
            if len(batch) < 2:
                batch = list(self.transition_replay)[-64:]
            replayed_sids.update(b[0] for b in batch)
            s_t = torch.tensor([b[0] for b in batch], dtype=torch.long)
            zu_t = torch.tensor(np.stack([b[1] for b in batch], axis=0), dtype=torch.float32)
            zv_t = torch.tensor(np.stack([b[2] for b in batch], axis=0), dtype=torch.float32)
            g_t = torch.tensor(np.stack([b[3] for b in batch], axis=0), dtype=torch.float32)
            y_t = torch.tensor([b[4] for b in batch], dtype=torch.float32)
            # Per-slot gentle class balancing (capped at 2.5x): avoids global batch skew where
            # 12 deterministic turn/walk slots (neg=0) inflate a single negative on a push/toggle
            # slot by 15-30x and crush its positive applicability score below `MIN_MODE_PROB`.
            slot_pos_c: dict[int, int] = {}
            slot_neg_c: dict[int, int] = {}
            for b in batch:
                if b[4] > 0.5:
                    slot_pos_c[b[0]] = slot_pos_c.get(b[0], 0) + 1
                else:
                    slot_neg_c[b[0]] = slot_neg_c.get(b[0], 0) + 1
            w_list: list[float] = []
            for b in batch:
                ps_b = slot_pos_c.get(b[0], 0)
                ns_b = slot_neg_c.get(b[0], 0)
                if ps_b > 0 and ns_b > 0:
                    tot_b = float(ps_b + ns_b)
                    if b[4] > 0.5:
                        w_list.append(min(2.5, tot_b / (2.0 * float(ps_b))))
                    else:
                        w_list.append(min(2.5, tot_b / (2.0 * float(ns_b))))
                else:
                    w_list.append(1.0)
            w_t = torch.tensor(w_list, dtype=torch.float32)

        has_davi = (not is_episodic_scope) and len(self.davi_replay) >= 4
        if has_davi:
            db = list(self.davi_replay)
            d_z1 = torch.tensor(np.stack([x[0] for x in db], axis=0), dtype=torch.float32)
            d_z2 = torch.tensor(np.stack([x[1] for x in db], axis=0), dtype=torch.float32)
            d_y = torch.tensor([x[2] for x in db], dtype=torch.float32)

        has_delta = len(self.delta_replay) >= 2 and self.backend.n_slots > 0
        if has_delta:
            dlb = list(self.delta_replay)[-64:]
            dl_s = torch.tensor([x[0] for x in dlb], dtype=torch.long)
            dl_z = torch.tensor(np.stack([x[1] for x in dlb], axis=0), dtype=torch.float32)
            dl_y = torch.tensor(np.stack([x[2] for x in dlb], axis=0), dtype=torch.float32)

        # Co-replay tiny bounded RAM-only relational anchor buffer (<= 32 paths, 0 B disk!)
        has_rel_anchor = (not is_episodic_scope) and bool(self._rel_anchor_paths) and bool(self._rel_anchor_sids)
        if has_rel_anchor:
            rel_sids_t = torch.tensor(self._rel_anchor_sids, dtype=torch.long)
            sid_to_ridx = {s: i for i, s in enumerate(self._rel_anchor_sids)}
            g_anc = torch.Generator().manual_seed(self.config.seed + 777)
            if isinstance(self.backend, DynamicViews3Backend):
                rel_anchors = F.normalize(torch.randn((8, self.config.d), generator=g_anc), dim=-1, eps=1e-8)
            else:
                rel_h0 = F.normalize(torch.randn((1, self.config.d), generator=g_anc), dim=-1, eps=1e-8)
            rel_by_len: dict[int, list[tuple[list[tuple[int, bool]], int]]] = {}
            for _sc, path, q_sid in self._rel_anchor_paths:
                if q_sid in sid_to_ridx and all(ps in sid_to_ridx for ps, _ in path):
                    rel_by_len.setdefault(len(path), []).append((path, q_sid))
            has_rel_anchor = bool(rel_by_len)

        # Select trainable parameters: isolate episodic fast-weights from shared B_h & sensory,
        # and exclude SimpleMLP's relational-only layers from interactive-only AdamW decay!
        if is_episodic_scope:
            if isinstance(self.backend, DynamicViews3Backend):
                params = [self.backend.slot_pool_w, self.backend.slot_pool_b]
                for vw in self.backend.views:
                    params.extend([vw.kcode, vw.kbias])
            else:
                params = [self.backend.op_emb, self.backend.slot_pool_w, self.backend.slot_pool_b]
            params.extend(list(self.aux.delta_fc1.parameters()) + list(self.aux.delta_fc2.parameters()))
        elif isinstance(self.backend, DynamicViews3Backend):
            params = list(self.backend.parameters()) + list(self.aux.parameters())
        else:
            params = (
                list(self.backend.sensory.parameters())
                + [self.backend.op_emb, self.backend.slot_pool_w, self.backend.slot_pool_b]
                + list(self.backend.fc1.parameters())
                + list(self.backend.fc2.parameters())
                + list(self.backend.fc3.parameters())
                + list(self.aux.parameters())
            )
            has_rel_anchor = False  # SimpleMLP relational weights are completely preserved without drift!
        params = [p for p in params if p.numel() > 0]
        if not params:
            return {"steps": 0, "loss": 0.0}

        # Snapshot slot-indexed rows belonging to UNREPLAYED / OTHER / RELATION scopes so AdamW
        # weight_decay NEVER erodes CLUTRR or earlier interactive scopes' slot parameters!
        protected_sids = [
            sid for sid in range(self.backend.n_slots)
            if sid not in replayed_sids
        ]
        saved_slot_rows: dict[str, torch.Tensor] = {}
        if protected_sids:
            prot_idx = torch.tensor(protected_sids, dtype=torch.long)
            with torch.no_grad():
                saved_slot_rows["slot_pool_w"] = self.backend.slot_pool_w.detach()[prot_idx].clone()
                saved_slot_rows["slot_pool_b"] = self.backend.slot_pool_b.detach()[prot_idx].clone()
                if isinstance(self.backend, DynamicViews3Backend):
                    for vi, vw in enumerate(self.backend.views):
                        saved_slot_rows[f"v{vi}.kcode"] = vw.kcode.detach()[prot_idx].clone()
                        saved_slot_rows[f"v{vi}.kbias"] = vw.kbias.detach()[prot_idx].clone()
                else:
                    saved_slot_rows["op_emb"] = self.backend.op_emb.detach()[prot_idx].clone()

        opt = torch.optim.AdamW(params, lr=use_lr, weight_decay=1e-4)
        last_loss = 0.0
        for _ in range(n_steps):
            opt.zero_grad()
            loss = torch.zeros((), dtype=torch.float32)
            if has_trans:
                logits = self.backend.score_batch_torch(s_t, zu_t, zv_t, g_t)
                bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
                loss = loss + (bce * w_t).mean()
            if has_davi:
                pred_d = self.aux.predict_davi(d_z1, d_z2)
                loss = loss + 0.1 * F.mse_loss(pred_d, d_y)
            if has_delta:
                if isinstance(self.backend, DynamicViews3Backend):
                    kc = self.backend.views[0].kcode[dl_s].mean(dim=1)  # (B, H)
                    if kc.shape[-1] < self.config.d:
                        pad = torch.zeros((kc.shape[0], self.config.d - kc.shape[-1]), dtype=torch.float32)
                        op_v = torch.cat([kc, pad], dim=-1)
                    else:
                        op_v = kc[:, : self.config.d]
                else:
                    op_v = self.backend.op_emb[dl_s]
                pred_dl = self.aux.predict_delta(op_v.detach(), dl_z)
                loss = loss + 0.25 * F.mse_loss(pred_dl, dl_y)

            # Co-replay tiny RAM-only relational anchor buffer (<= 32 paths, 0 B disk!)
            if has_rel_anchor:
                rel_loss = torch.zeros((), dtype=torch.float32)
                n_rt = 0
                if isinstance(self.backend, DynamicViews3Backend):
                    vw0 = self.backend.views[0]
                    M_all = vw0.compile_M(rel_sids_t).mean(dim=1)
                    tgt_img = F.normalize(torch.einsum("ad,rde->rae", rel_anchors, M_all), dim=-1, eps=1e-8)
                    for plen, items in rel_by_len.items():
                        B_r = len(items)
                        h = rel_anchors.unsqueeze(0).expand(B_r, -1, -1)
                        for step_i in range(plen):
                            ss = torch.tensor([sid_to_ridx[it[0][step_i][0]] for it in items], dtype=torch.long)
                            sf = torch.tensor([1.0 if it[0][step_i][1] else 0.0 for it in items], dtype=torch.float32)[:, None, None]
                            Ms = M_all[ss]
                            Ms_eff = sf * Ms + (1.0 - sf) * Ms.transpose(-1, -2)
                            h = F.normalize(torch.bmm(h, Ms_eff), dim=-1, eps=1e-8)
                        r_lg = torch.einsum("bad,rad->br", h, tgt_img) * 4.0
                        r_tg = torch.tensor([sid_to_ridx[it[1]] for it in items], dtype=torch.long)
                        rel_loss = rel_loss + F.cross_entropy(r_lg, r_tg)
                        n_rt += 1
                else:
                    rel_embs = self.backend.op_emb[rel_sids_t]
                    for plen, items in rel_by_len.items():
                        B_r = len(items)
                        h = rel_h0.expand(B_r, -1)
                        for step_i in range(plen):
                            ss = torch.tensor([sid_to_ridx[it[0][step_i][0]] for it in items], dtype=torch.long)
                            sg = torch.tensor([1.0 if it[0][step_i][1] else -1.0 for it in items], dtype=torch.float32)[:, None]
                            re = rel_embs[ss] * sg
                            h = F.normalize(self.backend.msg_fc2(F.gelu(self.backend.msg_fc1(torch.cat([h, re], dim=-1)))), dim=-1, eps=1e-8)
                        h_src = rel_h0.expand(B_r, len(self._rel_anchor_sids), -1)
                        h_dst = h.unsqueeze(1).expand(-1, len(self._rel_anchor_sids), -1)
                        r_cand = rel_embs.unsqueeze(0).expand(B_r, -1, -1)
                        r_lg = self.backend.rel_fc2(F.gelu(self.backend.rel_fc1(torch.cat([h_src, h_dst, r_cand], dim=-1)))).squeeze(-1)
                        r_tg = torch.tensor([sid_to_ridx[it[1]] for it in items], dtype=torch.long)
                        rel_loss = rel_loss + F.cross_entropy(r_lg, r_tg)
                        n_rt += 1
                if n_rt > 0:
                    loss = loss + 0.50 * (rel_loss / float(n_rt))

            # Properly scaled diagonal EWC penalty on shared basis B, sensory & relational weights!
            if (not is_episodic_scope) and self._ewc_anchor:
                ewc_pen = torch.zeros((), dtype=torch.float32)
                if isinstance(self.backend, DynamicViews3Backend):
                    for vi, vw in enumerate(self.backend.views):
                        key_b = f"v{vi}.B"
                        if key_b in self._ewc_anchor:
                            ewc_pen = ewc_pen + (self._ewc_fisher[key_b] * (vw.B - self._ewc_anchor[key_b]) ** 2).sum() / 64.0
                        for pname, p in vw.sensory.named_parameters():
                            ks = f"v{vi}.sens.{pname}"
                            if ks in self._ewc_anchor:
                                ewc_pen = ewc_pen + (self._ewc_fisher[ks] * (p - self._ewc_anchor[ks]) ** 2).sum() / 16.0
                else:
                    for pname, p in self.backend.sensory.named_parameters():
                        ks = f"mlp.sens.{pname}"
                        if ks in self._ewc_anchor:
                            ewc_pen = ewc_pen + (self._ewc_fisher[ks] * (p - self._ewc_anchor[ks]) ** 2).sum() / 16.0
                    for mod_name, mod in (
                        ("msg_fc1", self.backend.msg_fc1),
                        ("msg_fc2", self.backend.msg_fc2),
                        ("rel_fc1", self.backend.rel_fc1),
                        ("rel_fc2", self.backend.rel_fc2),
                    ):
                        for pname, p in mod.named_parameters():
                            kr = f"mlp.{mod_name}.{pname}"
                            if kr in self._ewc_anchor:
                                ewc_pen = ewc_pen + (self._ewc_fisher[kr] * (p - self._ewc_anchor[kr]) ** 2).sum() / 8.0
                loss = loss + self.config.ewc_lambda * ewc_pen

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                if protected_sids:
                    with torch.no_grad():
                        self.backend.slot_pool_w.data[prot_idx] = saved_slot_rows["slot_pool_w"]
                        self.backend.slot_pool_b.data[prot_idx] = saved_slot_rows["slot_pool_b"]
                        if isinstance(self.backend, DynamicViews3Backend):
                            for vi, vw in enumerate(self.backend.views):
                                vw.kcode.data[prot_idx] = saved_slot_rows[f"v{vi}.kcode"]
                                vw.kbias.data[prot_idx] = saved_slot_rows[f"v{vi}.kbias"]
                        else:
                            self.backend.op_emb.data[prot_idx] = saved_slot_rows["op_emb"]
                last_loss = float(loss.item())
                self.stats["optimizer_steps"] += 1

        self.stats["consolidations"] += 1
        self._invalidate_cache()
        return {"steps": n_steps, "loss": last_loss}

    # -------------------------------------------------------------------------
    # Isolated Episodic Relational Graphs (`CLUTRR`: Views3 Bilinear vs SimpleMLP)
    # -------------------------------------------------------------------------

    def observe_episodic_rel_graph(
        self,
        story_edges: list[tuple[int, int, int]],
        query_triples: list[tuple[int, int, int, bool]],
    ) -> StreamSymbolTable:
        raw_rels = {int(r) for _, r, _ in story_edges} | {int(r) for _, r, _, _ in query_triples}
        scope = self.scope_detector.detect_scope_for_relational(raw_rels, freeze=self.config.freeze_weights)
        if self.config.freeze_weights:
            return scope
        for rr in sorted(raw_rels):
            lr = scope.local_rel(rr)
            self.get_or_create_rel_slot(scope, lr)
        self.episodic_rel_stories.append((scope.scope_id, list(story_edges), list(query_triples)))
        if len(self.episodic_rel_stories) > 1200:
            self.episodic_rel_stories = self.episodic_rel_stories[-1200:]
        return scope

    def _extract_shortest_oriented_path(
        self,
        story_edges: list[tuple[int, int, int]],
        src: int,
        dst: int,
        scope: StreamSymbolTable,
    ) -> list[tuple[int, bool]] | None:
        adj: dict[int, list[tuple[int, int, bool]]] = {}
        for s, raw_r, d in story_edges:
            lr = scope.rel_to_local.get(int(raw_r))
            if lr is None:
                continue
            sid = self.rel_key_to_slot.get((scope.scope_id, lr))
            if sid is None:
                continue
            adj.setdefault(int(s), []).append((int(d), sid, True))
            adj.setdefault(int(d), []).append((int(s), sid, False))
        q: deque[tuple[int, list[tuple[int, bool]]]] = deque([(int(src), [])])
        vis = {int(src)}
        while q:
            cur, path = q.popleft()
            if cur == int(dst):
                return path
            if len(path) >= 8:
                continue
            for nxt, sid, fwd in adj.get(cur, ()):
                if nxt not in vis:
                    vis.add(nxt)
                    q.append((nxt, path + [(sid, fwd)]))
        return None

    def consolidate_relational(self, *, steps: int = 65, lr: float = 0.025) -> dict[str, Any]:
        """Train relational operators on isolated episodic stories (`views3` bilinear path product vs `simple_mlp`)."""
        if self.config.freeze_weights or not self.episodic_rel_stories:
            return {"steps": 0, "loss": 0.0, "n_comp_rules": 0}

        # Collect path examples `(scope_id, path=[(sid, fwd), ...], target_sid, label)`
        scope_id = self.episodic_rel_stories[-1][0]
        scope = self.scope_detector.scopes[scope_id]
        rel_sids = sorted(
            sid for (sc, _lr), sid in self.rel_key_to_slot.items() if sc == scope_id
        )
        if not rel_sids:
            return {"steps": 0, "loss": 0.0, "n_comp_rules": 0}
        sid_to_idx = {s: i for i, s in enumerate(rel_sids)}

        path_samples: list[tuple[list[tuple[int, bool]], int]] = []
        # Count empirical 2-hop compositions (and 3-hop paths)
        two_hop_counts: dict[tuple[tuple[int, bool], tuple[int, bool]], dict[int, int]] = {}
        for sc_id, edges, queries in self.episodic_rel_stories:
            if sc_id != scope_id:
                continue
            for s, raw_r, d, is_pos in queries:
                if not is_pos:
                    continue
                lr_q = scope.rel_to_local.get(int(raw_r))
                if lr_q is None:
                    continue
                q_sid = self.rel_key_to_slot.get((scope_id, lr_q))
                if q_sid is None:
                    continue
                path = self._extract_shortest_oriented_path(edges, s, d, scope)
                if path and 1 <= len(path) <= 6:
                    path_samples.append((path, q_sid))
                    if len(path) == 2:
                        k2 = (path[0], path[1])
                        two_hop_counts.setdefault(k2, {})
                        two_hop_counts[k2][q_sid] = two_hop_counts[k2].get(q_sid, 0) + 1

        if not path_samples:
            return {"steps": 0, "loss": 0.0, "n_comp_rules": 0}

        # Group by path length for fast vectorized PyTorch training
        by_len: dict[int, list[tuple[list[tuple[int, bool]], int]]] = {}
        for p, q_sid in path_samples:
            by_len.setdefault(len(p), []).append((p, q_sid))

        params = [p for p in self.backend.parameters() if p.numel() > 0]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rel_sids_t = torch.tensor(rel_sids, dtype=torch.long)
        last_loss = 0.0

        if isinstance(self.backend, DynamicViews3Backend):
            # Bilinear shared-basis path composition training:
            # View 0 (linear bilinear view) learns exact compositional operator algebra M_{r1} M_{r2} ~= M_{r3}
            # with exact algebraic transpose M_r^T on reverse edges (fwd=False)!
            vw = self.backend.views[0]
            g_anc = torch.Generator().manual_seed(self.config.seed + 777)
            anchors = F.normalize(torch.randn((8, self.config.d), generator=g_anc), dim=-1, eps=1e-8)

            for _ in range(steps):
                opt.zero_grad()
                M_all = vw.compile_M(rel_sids_t)  # (R, K, d, d)
                # Use branch-averaged bilinear operator per relation (normalized for stable multi-hop composition)
                M_mean = M_all.mean(dim=1)  # (R, d, d)
                # Target anchor images: (R, A, d)
                tgt_img = F.normalize(torch.einsum("ad,rde->rae", anchors, M_mean), dim=-1, eps=1e-8)

                loss = torch.zeros((), dtype=torch.float32)
                n_terms = 0
                for plen, items in by_len.items():
                    # Subsample if huge
                    use_items = items if len(items) <= 256 else self._rng.sample(items, 256)
                    B = len(use_items)
                    # Start state: (B, A, d)
                    h = anchors.unsqueeze(0).expand(B, -1, -1)
                    for step_i in range(plen):
                        step_sids = torch.tensor([sid_to_idx[it[0][step_i][0]] for it in use_items], dtype=torch.long)
                        step_fwd = torch.tensor([1.0 if it[0][step_i][1] else 0.0 for it in use_items], dtype=torch.float32)[:, None, None]
                        Ms = M_mean[step_sids]  # (B, d, d)
                        Ms_eff = step_fwd * Ms + (1.0 - step_fwd) * Ms.transpose(-1, -2)
                        h = F.normalize(torch.bmm(h, Ms_eff), dim=-1, eps=1e-8)
                    # Score cosine similarity against all candidate relation operator images: (B, R)
                    logits = torch.einsum("bad,rad->br", h, tgt_img) * 4.0
                    targets = torch.tensor([sid_to_idx[it[1]] for it in use_items], dtype=torch.long)
                    loss = loss + F.cross_entropy(logits, targets)
                    n_terms += 1

                if n_terms > 0:
                    loss = loss / float(n_terms)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    last_loss = float(loss.item())
                    self.stats["optimizer_steps"] += 1

            # Extract V1 ComposeRel 2-hop rules combining empirical support AND Views3 bilinear matrix product!
            with torch.no_grad():
                M_all = vw.compile_M(rel_sids_t).mean(dim=1)  # (R, d, d)
                M_flat = F.normalize(M_all.reshape(len(rel_sids), -1), dim=-1, eps=1e-8)
                rules: dict[tuple[tuple[int, bool], tuple[int, bool]], tuple[int, float]] = {}
                # 1. High-confidence empirical 2-hop compositions
                for k2, cnts in two_hop_counts.items():
                    tot = sum(cnts.values())
                    best_q, best_c = max(cnts.items(), key=lambda kv: kv[1])
                    conf = best_c / float(max(1, tot))
                    if tot >= 2 and conf >= 0.70:
                        rules[k2] = (best_q, conf)
                # 2. Algebraic bilinear composition completion via Views3 M_{r1}^{pm} @ M_{r2}^{pm}
                for i1, s1 in enumerate(rel_sids):
                    for f1 in (True, False):
                        m1 = M_all[i1] if f1 else M_all[i1].T
                        for i2, s2 in enumerate(rel_sids):
                            for f2 in (True, False):
                                k2 = ((s1, f1), (s2, f2))
                                if k2 in rules:
                                    continue
                                m2 = M_all[i2] if f2 else M_all[i2].T
                                prod = F.normalize((m1 @ m2).reshape(1, -1), dim=-1, eps=1e-8)
                                sims = (prod @ M_flat.T).squeeze(0)
                                top_vals, top_idx = torch.topk(sims, k=min(2, len(rel_sids)))
                                if float(top_vals[0].item()) >= 0.72 and (
                                    len(top_vals) < 2 or float(top_vals[0].item() - top_vals[1].item()) >= 0.12
                                ):
                                    rules[k2] = (rel_sids[int(top_idx[0].item())], float(top_vals[0].item()))
                self.oriented_comp_rules[scope_id] = rules
        else:
            # Honest, unhandicapped SimpleMLP path composition training (2-layer GELU message passing,
            # NO bilinear d x d basis and NO algebraic transpose M_r^T)
            g_anc = torch.Generator().manual_seed(self.config.seed + 777)
            h0_vec = F.normalize(torch.randn((1, self.config.d), generator=g_anc), dim=-1, eps=1e-8)
            for _ in range(steps):
                opt.zero_grad()
                rel_embs = self.backend.op_emb[rel_sids_t]  # (R, d)
                loss = torch.zeros((), dtype=torch.float32)
                n_terms = 0
                for plen, items in by_len.items():
                    use_items = items if len(items) <= 256 else self._rng.sample(items, 256)
                    B = len(use_items)
                    h = h0_vec.expand(B, -1)
                    for step_i in range(plen):
                        step_sids = torch.tensor([sid_to_idx[it[0][step_i][0]] for it in use_items], dtype=torch.long)
                        step_sign = torch.tensor([1.0 if it[0][step_i][1] else -1.0 for it in use_items], dtype=torch.float32)[:, None]
                        re = rel_embs[step_sids] * step_sign
                        h = F.normalize(self.backend.msg_fc2(F.gelu(self.backend.msg_fc1(torch.cat([h, re], dim=-1)))), dim=-1, eps=1e-8)
                    # Score against all R candidates: (B, R)
                    h_src = h0_vec.expand(B, len(rel_sids), -1)
                    h_dst = h.unsqueeze(1).expand(-1, len(rel_sids), -1)
                    r_cand = rel_embs.unsqueeze(0).expand(B, -1, -1)
                    logits = self.backend.rel_fc2(F.gelu(self.backend.rel_fc1(torch.cat([h_src, h_dst, r_cand], dim=-1)))).squeeze(-1)
                    targets = torch.tensor([sid_to_idx[it[1]] for it in use_items], dtype=torch.long)
                    loss = loss + F.cross_entropy(logits, targets)
                    n_terms += 1
                if n_terms > 0:
                    loss = loss / float(n_terms)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    last_loss = float(loss.item())
                    self.stats["optimizer_steps"] += 1

            # Empirical 2-hop rules only (no bilinear M_r matrix product available in SimpleMLP)
            rules = {}
            for k2, cnts in two_hop_counts.items():
                tot = sum(cnts.values())
                best_q, best_c = max(cnts.items(), key=lambda kv: kv[1])
                conf = best_c / float(max(1, tot))
                if tot >= 3 and conf >= 0.75:
                    rules[k2] = (best_q, conf)
            self.oriented_comp_rules[scope_id] = rules

        # Retain tiny bounded RAM-only relational anchor buffer (<= 32 paths, 0 B on PI01 disk!)
        # stratified across path lengths for co-replay during later interactive consolidations.
        anchor_buf: list[tuple[int, list[tuple[int, bool]], int]] = []
        lens_sorted = sorted(by_len.keys())
        per_len = max(1, 32 // max(1, len(lens_sorted)))
        for plen in lens_sorted:
            items_l = by_len[plen]
            take = items_l if len(items_l) <= per_len else self._rng.sample(items_l, per_len)
            for p_seq, q_sid in take:
                anchor_buf.append((scope_id, list(p_seq), int(q_sid)))
        self._rel_anchor_paths = anchor_buf[:32]
        self._rel_anchor_scope_id = scope_id
        self._rel_anchor_sids = list(rel_sids)

        # Snapshot EWC anchor after relational consolidation so later interactive tasks don't corrupt B/sensory!
        self.snapshot_ewc_anchor()
        self.stats["consolidations"] += 1
        self._invalidate_cache()
        n_rules = len(self.oriented_comp_rules.get(scope_id, {}))
        return {
            "steps": steps,
            "loss": last_loss,
            "n_comp_rules": n_rules,
            "n_rules": n_rules,
        }

    def predict_episodic_rel_query(
        self,
        story_edges: list[tuple[int, int, int]],
        src_ent: int,
        dst_ent: int,
        candidate_raw_rels: list[int],
    ) -> int:
        """Predict relation between `(src_ent, dst_ent)` on an unseen episodic graph."""
        raw_rels = {int(r) for _, r, _ in story_edges} | {int(r) for r in candidate_raw_rels}
        scope = self.scope_detector.detect_scope_for_relational(raw_rels, freeze=True)
        path = self._extract_shortest_oriented_path(story_edges, src_ent, dst_ent, scope)

        self.stats["inference_calls"] += max(1, len(candidate_raw_rels))
        cache = self._ensure_np_cache()

        # 1. Tropical fixed-point closure over discovered oriented 2-hop composition rules
        rules = self.oriented_comp_rules.get(scope.scope_id, {})
        closed_scores: dict[int, float] = {}
        if path:
            if len(path) == 1 and path[0][1]:
                closed_scores[path[0][0]] = 1.0
            else:
                # Reduce path via greedy / DP 2-hop composition
                cur_beams: list[tuple[list[tuple[int, bool]], float]] = [(list(path), 1.0)]
                for _round in range(len(path)):
                    nxt_beams: list[tuple[list[tuple[int, bool]], float]] = []
                    for seq, cf in cur_beams:
                        if len(seq) == 1:
                            if seq[0][1]:
                                sid = seq[0][0]
                                if cf > closed_scores.get(sid, 0.0):
                                    closed_scores[sid] = cf
                            continue
                        reduced = False
                        for i in range(len(seq) - 1):
                            k2 = (seq[i], seq[i + 1])
                            if k2 in rules:
                                r_sid, r_cf = rules[k2]
                                nseq = seq[:i] + [(r_sid, True)] + seq[i + 2 :]
                                nxt_beams.append((nseq, cf * r_cf))
                                reduced = True
                                break
                        if not reduced and len(seq) >= 2:
                            # Try reverse orientation reduction
                            rev_seq = [(s, not f) for s, f in reversed(seq)]
                            for i in range(len(rev_seq) - 1):
                                k2 = (rev_seq[i], rev_seq[i + 1])
                                if k2 in rules:
                                    r_sid, r_cf = rules[k2]
                                    nseq = rev_seq[:i] + [(r_sid, True)] + rev_seq[i + 2 :]
                                    # Flip back
                                    nseq_orig = [(s, not f) for s, f in reversed(nseq)]
                                    nxt_beams.append((nseq_orig, cf * r_cf * 0.9))
                                    break
                    if not nxt_beams:
                        break
                    cur_beams = nxt_beams[:8]
                for seq, cf in cur_beams:
                    if len(seq) == 1 and seq[0][1]:
                        sid = seq[0][0]
                        if cf > closed_scores.get(sid, 0.0):
                            closed_scores[sid] = cf

        # 2. Direct neural path propagation score (`views3` matrix product OR `simple_mlp` message passing)
        neural_scores: dict[int, float] = {}
        cand_sids = []
        for rr in candidate_raw_rels:
            lr = scope.rel_to_local.get(int(rr))
            sid = self.rel_key_to_slot.get((scope.scope_id, lr)) if lr is not None else None
            cand_sids.append((rr, sid))

        if path and cache["kind"] == "views3" and cache["views"][0]["M"].shape[0] > 0:
            M_all = cache["views"][0]["M"].mean(axis=1)  # (S, d, d)
            g_anc = torch.Generator().manual_seed(self.config.seed + 777)
            anchors = l2_norm_np(torch.randn((8, self.config.d), generator=g_anc).numpy().astype(np.float32))
            h = anchors.copy()
            for sid, fwd in path:
                if 0 <= sid < M_all.shape[0]:
                    ms = M_all[sid] if fwd else M_all[sid].T
                    h = l2_norm_np(h @ ms)
            for rr, sid in cand_sids:
                if sid is not None and 0 <= sid < M_all.shape[0]:
                    tgt = l2_norm_np(anchors @ M_all[sid])
                    neural_scores[rr] = float(np.sum(h * tgt)) / 8.0
                else:
                    neural_scores[rr] = -1.0
        elif path and cache["kind"] == "simple_mlp" and cache["op_emb"].shape[0] > 0:
            op_emb = cache["op_emb"]
            g_anc = torch.Generator().manual_seed(self.config.seed + 777)
            h0 = l2_norm_np(torch.randn((1, self.config.d), generator=g_anc).numpy().astype(np.float32))
            h = h0.copy()
            for sid, fwd in path:
                if 0 <= sid < op_emb.shape[0]:
                    re = op_emb[sid : sid + 1] * (1.0 if fwd else -1.0)
                    inp = np.concatenate([h, re], axis=-1)
                    h = l2_norm_np(gelu_np(inp @ cache["msg1_w"] + cache["msg1_b"]) @ cache["msg2_w"] + cache["msg2_b"])
            for rr, sid in cand_sids:
                if sid is not None and 0 <= sid < op_emb.shape[0]:
                    inp = np.concatenate([h0, h, op_emb[sid : sid + 1]], axis=-1)
                    lg = float((gelu_np(inp @ cache["rel1_w"] + cache["rel1_b"]) @ cache["rel2_w"] + cache["rel2_b"]).reshape(-1)[0])
                    neural_scores[rr] = sigmoid(lg)
                else:
                    neural_scores[rr] = 0.0

        # Combine tropical composition closure + neural path score
        best_rel = candidate_raw_rels[0]
        best_sc = -1e9
        for rr, sid in cand_sids:
            sc = neural_scores.get(rr, 0.0)
            if sid is not None and sid in closed_scores:
                sc += 5.0 * closed_scores[sid]
            if sc > best_sc:
                best_sc = sc
                best_rel = rr
        return int(best_rel)

    # -------------------------------------------------------------------------
    # `PI01` Uncompressed Binary Persistence (< 5,242,880 B, Exact Round-Trip)
    # -------------------------------------------------------------------------

    def _named_tensors(self) -> list[tuple[str, np.ndarray]]:
        out: list[tuple[str, np.ndarray]] = []
        for name, param in self.backend.named_parameters():
            out.append((f"backend.{name}", param.detach().cpu().numpy().astype(np.float32)))
        for name, param in self.aux.named_parameters():
            out.append((f"aux.{name}", param.detach().cpu().numpy().astype(np.float32)))
        return out

    def persistent_bytes_breakdown(self) -> dict[str, int]:
        backend_b = sum(p.numel() * 4 for p in self.backend.parameters())
        aux_b = sum(p.numel() * 4 for p in self.aux.parameters())
        scopes_b = len(json.dumps(self.scope_detector.to_dict(), separators=(",", ":")).encode("utf-8"))
        slots_b = len(
            json.dumps({str(k): v.to_persistent_dict() for k, v in self.slots.items()}, separators=(",", ":")).encode("utf-8")
        )
        return {
            "backend_weights_bytes": int(backend_b),
            "aux_heads_bytes": int(aux_b),
            "scopes_roles_bytes": int(scopes_b),
            "operator_slots_bytes": int(slots_b),
            "ephemeral_replay_disk_bytes": 0,
        }

    def export_binary(self, *, extra_meta: dict[str, Any] | None = None) -> bytes:
        meta = {
            "config": {
                "d": self.config.d,
                "k": self.config.k,
                "h": self.config.h,
                "seed": self.config.seed,
                "core_backend": self.config.core_backend,
                "enable_history_k": self.config.enable_history_k,
                "use_contact_gating": self.config.use_contact_gating,
            },
            "scope_detector": self.scope_detector.to_dict(),
            "slots": {str(k): v.to_persistent_dict() for k, v in sorted(self.slots.items())},
            "facing_delta_by_ego": {
                f"{sc}:{la}:{lv}": [round(float(x), 5) for x in vec.tolist()]
                for (sc, la, lv), vec in sorted(self.facing_delta_by_ego.items())
            },
            "blocked_move_sigs": {
                str(sc): [[list(p) for p in sig] for sig in sorted(sigs)]
                for sc, sigs in sorted(self.blocked_move_sigs.items())
            },
            "passable_move_sigs": {
                str(sc): [[list(p) for p in sig] for sig in sorted(sigs)]
                for sc, sigs in sorted(self.passable_move_sigs.items())
            },
            "blocked_empty_cells": {
                str(sc): [list(c) for c in sorted(cells)]
                for sc, cells in sorted(self.blocked_empty_cells.items())
            },
            "reward_local_acts": {str(sc): sorted(acts) for sc, acts in sorted(self.reward_local_acts.items())},
            "stop_local_acts": {str(sc): sorted(acts) for sc, acts in sorted(self.stop_local_acts.items())},
            "inverse_slot_pairs": [list(p) for p in sorted(self.inverse_slot_pairs)],
            "peak_inverse_pairs": int(self.peak_inverse_pairs),
            "oriented_comp_rules": {
                str(sc): [
                    [k[0][0], k[0][1], k[1][0], k[1][1], v[0], round(float(v[1]), 5)]
                    for k, v in sorted(rmap.items())
                ]
                for sc, rmap in sorted(self.oriented_comp_rules.items())
            },
            "extra": extra_meta or {},
        }
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tensors = self._named_tensors()
        parts: list[bytes] = [PI02_MAGIC, struct.pack("<II", len(meta_bytes), len(tensors)), meta_bytes]
        for tname, arr in tensors:
            nb = tname.encode("utf-8")
            shape = arr.shape
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            parts.append(struct.pack("<HH", len(nb), len(shape)))
            parts.append(nb)
            if shape:
                parts.append(struct.pack(f"<{len(shape)}I", *shape))
            parts.append(struct.pack("<I", len(raw)))
            parts.append(raw)
        blob = b"".join(parts)
        if len(blob) >= PERSISTENT_BUDGET_BYTES:
            raise ValueError(f"PI02 persistent state {len(blob)} B >= {PERSISTENT_BUDGET_BYTES} B cap")
        return blob

    def import_binary(self, blob: bytes) -> dict[str, Any]:
        if len(blob) < 12 or blob[:4] != PI02_MAGIC:
            raise ValueError("Invalid PI02 binary header")
        meta_len, n_tensors = struct.unpack_from("<II", blob, 4)
        pos = 12
        meta = json.loads(blob[pos : pos + meta_len].decode("utf-8"))
        pos += meta_len

        loaded_tensors: dict[str, np.ndarray] = {}
        for _ in range(n_tensors):
            nlen, ndim = struct.unpack_from("<HH", blob, pos)
            pos += 4
            tname = blob[pos : pos + nlen].decode("utf-8")
            pos += nlen
            shape = struct.unpack_from(f"<{ndim}I", blob, pos) if ndim > 0 else ()
            pos += 4 * ndim
            (rlen,) = struct.unpack_from("<I", blob, pos)
            pos += 4
            arr = np.frombuffer(blob[pos : pos + rlen], dtype="<f4").reshape(shape).copy()
            pos += rlen
            loaded_tensors[tname] = arr

        # Restore config fields (exact SHA-256 round-trip across fresh instances!)
        cfg_d = meta.get("config", {})
        if cfg_d:
            object.__setattr__(self.config, "seed", int(cfg_d.get("seed", self.config.seed)))
            object.__setattr__(self.config, "enable_history_k", bool(cfg_d.get("enable_history_k", self.config.enable_history_k)))
            object.__setattr__(self.config, "use_contact_gating", bool(cfg_d.get("use_contact_gating", self.config.use_contact_gating)))

        # Restore metadata
        self.scope_detector.load_dict(meta.get("scope_detector", {}))
        self.slots = {int(k): OperatorSlot.from_persistent_dict(v) for k, v in meta.get("slots", {}).items()}
        self.op_key_to_slot = {
            (sl.scope_id, sl.local_act, sl.effect_sig): sid
            for sid, sl in self.slots.items()
            if sl.kind == "operator"
        }
        self.rel_key_to_slot = {
            (sl.scope_id, sl.local_rel): sid
            for sid, sl in self.slots.items()
            if sl.kind == "relation"
        }
        self.facing_delta_by_ego = {}
        for kstr, vec in meta.get("facing_delta_by_ego", {}).items():
            sc, la, lv = (int(x) for x in kstr.split(":"))
            self.facing_delta_by_ego[(sc, la, lv)] = np.asarray(vec, dtype=np.float64)
        self.blocked_move_sigs = {
            int(sc): {tuple((int(p[0]), int(p[1])) for p in sig) for sig in sigs}
            for sc, sigs in meta.get("blocked_move_sigs", {}).items()
        }
        self.passable_move_sigs = {
            int(sc): {tuple((int(p[0]), int(p[1])) for p in sig) for sig in sigs}
            for sc, sigs in meta.get("passable_move_sigs", {}).items()
        }
        self.blocked_empty_cells = {
            int(sc): {tuple(int(x) for x in c) for c in cells}
            for sc, cells in meta.get("blocked_empty_cells", {}).items()
        }
        self.reward_local_acts = {int(sc): {int(x) for x in acts} for sc, acts in meta.get("reward_local_acts", {}).items()}
        self.stop_local_acts = {int(sc): {int(x) for x in acts} for sc, acts in meta.get("stop_local_acts", {}).items()}
        self.inverse_slot_pairs = {(int(p[0]), int(p[1])) for p in meta.get("inverse_slot_pairs", ())}
        self.peak_inverse_pairs = int(meta.get("peak_inverse_pairs", 0))
        self.oriented_comp_rules = {}
        for sc, entries in meta.get("oriented_comp_rules", {}).items():
            rmap: dict[tuple[tuple[int, bool], tuple[int, bool]], tuple[int, float]] = {}
            for e in entries:
                rmap[((int(e[0]), bool(e[1])), (int(e[2]), bool(e[3])))] = (int(e[4]), float(e[5]))
            self.oriented_comp_rules[int(sc)] = rmap

        # Restore tensors (handling dynamically expanded parameter shapes!)
        with torch.no_grad():
            for prefix, mod in (("backend.", self.backend), ("aux.", self.aux)):
                for pname, _param in list(mod.named_parameters()):
                    full = f"{prefix}{pname}"
                    if full not in loaded_tensors:
                        continue
                    t = torch.from_numpy(loaded_tensors[full]).float().contiguous()
                    parts = pname.split(".")
                    parent = mod
                    for attr in parts[:-1]:
                        parent = getattr(parent, attr)
                    setattr(parent, parts[-1], nn.Parameter(t))

        # Flush ephemeral RAM buffers
        self.transition_replay.clear()
        self._slot_pos_replay.clear()
        self._slot_neg_replay.clear()
        self.delta_replay.clear()
        self.snap_replay.clear()
        self.davi_replay.clear()
        self.episodic_rel_stories.clear()
        self._rel_anchor_paths.clear()
        self._rel_anchor_sids.clear()
        self._recent_history.clear()
        self._invalidate_cache()
        return meta.get("extra", {})


PhaseISubstrate = PhaseI2Substrate
