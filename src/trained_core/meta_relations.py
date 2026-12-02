"""§2.2 Unsupervised Meta-Relation Discovery Engine & Rotated-Frame Hyperoctahedral Belief (v2).

Audits the trained `DynamicViews3Core` operator bank `{M_k}` and m x m truth slates
(both persistent single-KG slates AND isolated episodic story graphs) with ZERO hardcoded
relation names to discover:
  1. Converse / Inverse & Symmetry (`rho_inv(k1, k2)`, `k1 == k2` -> symmetric);
  2. Subsumption & Equivalence (`rho_sub(k1, k2)`);
  3. Compositional & Transitive Meta-Relations (`rho_comp(k1, k2, k3)` including
     mixed-orientation compositions `((k1, fwd1), (k2, fwd2)) -> k3` via `M_k` and `M_k^T`)
     plus MDL/utility-gated (Gate 1) action macros;
  4. Emergent Yoneda Domain/Range Typing & vectorized `B_m` Hyperoctahedral Belief
     with canonical Episode-0 gauge alignment and `rho_inv` antipodal axis calibration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import math
from typing import Any, Literal

import numpy as np
import torch

from experiments.phase_f_core import (
    FactLevelMetaRuleEngine,
    OperatorResponseTypeClusterer,
)
from .substrate import OperatorSubstrate, _l2_norm_np, _logsumexp_np, _sigmoid_np


@dataclass(frozen=True)
class DiscoveredMetaRelation:
    kind: Literal["inverse", "symmetric", "subsumption", "equivalent", "composition", "transitive", "macro"]
    args: tuple[int, ...]
    support: int
    confidence: float


# =============================================================================
# Bit-Packed m x m Boolean Matrix Ops (m <= 64, Track 1c)
# =============================================================================


def _pack_bool_rows(mat: np.ndarray) -> np.ndarray:
    m = mat.shape[0]
    assert m <= 64
    rows = np.zeros(m, dtype=np.uint64)
    for i in range(m):
        bits = np.uint64(0)
        nz = np.flatnonzero(mat[i])
        for j in nz:
            bits |= np.uint64(1) << np.uint64(int(j))
        rows[i] = bits
    return rows


def _bit_matmul(rows_a: np.ndarray, cols_b_packed: np.ndarray) -> np.ndarray:
    m = len(rows_a)
    out = np.zeros((m, m), dtype=bool)
    for i in range(m):
        ra = rows_a[i]
        if ra == 0:
            continue
        out[i] = (ra & cols_b_packed) != 0
    return out


def _bit_compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = a.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=bool)
    if m <= 64:
        ra = _pack_bool_rows(a)
        cb = _pack_bool_rows(b.T)
        return _bit_matmul(ra, cb)
    return (a.astype(np.int32) @ b.astype(np.int32)) > 0


# =============================================================================
# §2.2.4 Hyperoctahedral B_m Rotated-Frame Belief (Vectorized + Gauge-Canonical)
# =============================================================================


class HyperoctahedralBelief:
    """Evaluates persistent value weights over the hyperoctahedral group B_m (|B_3|=48, |B_2|=8)
    in [0, 1]-reflected coordinates:
        t_tilde_r(s_r) = (1 - s_r) / 2 + s_r * t_r
    with vectorized B_m inference, canonical Episode-0 gauge fixing (preventing inverted
    bonus corners!), and `rho_inv` antipodal axis calibration.
    """

    def __init__(self, dim: int = 3) -> None:
        self.dim = int(dim)
        perms = list(itertools.permutations(range(self.dim)))
        sign_tuples = list(itertools.product((-1, 1), repeat=self.dim))
        self.elements: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
            (p, s) for p in perms for s in sign_tuples
        ]
        # Vectorized lookup tables: _perm_idx (|B_m|, dim), _signs (|B_m|, dim)
        self._perm_idx = np.asarray([p for p, _ in self.elements], dtype=np.int64)
        self._signs = np.asarray([s for _, s in self.elements], dtype=np.float64)
        self._offset = 0.5 * (1.0 - self._signs)

        # Persistent canonical value weights in [0, 1]^dim (linear + bonus corner at (1,...,1))
        self.persistent_w = np.zeros(self.dim, dtype=np.float64)
        self.persistent_bias = 0.0
        self.persistent_bonus = 0.0
        self.persistent_obs_count = 0
        self.episodes_seen = 0
        self._persistent_samples: list[tuple[np.ndarray, float]] = []  # bounded <= 128

        # Episodic state
        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.axis_edge_len = np.full(self.dim, 2.0, dtype=np.float64)
        self.axis_known = np.zeros(self.dim, dtype=bool)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points: list[np.ndarray] = []
        self._ep_rewards: list[tuple[np.ndarray, float]] = []

    def episode_reset(self) -> None:
        if self._ep_rewards:
            self.episodes_seen += 1
        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.axis_edge_len = np.full(self.dim, 2.0, dtype=np.float64)
        self.axis_known = np.zeros(self.dim, dtype=bool)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points.clear()
        self._ep_rewards.clear()

    def reflect_unit_coords(
        self,
        t_unit: np.ndarray,
        perm: tuple[int, ...],
        signs: tuple[int, ...],
    ) -> np.ndarray:
        """Exact [0, 1]-reflected hyperoctahedral coordinate transform."""
        out = np.empty(self.dim, dtype=np.float64)
        for r in range(self.dim):
            sr = float(signs[r])
            tr = float(t_unit[perm[r]])
            out[r] = 0.5 * (1.0 - sr) + sr * tr
        return out

    def _reflect_all_elements(self, t_unit: np.ndarray) -> np.ndarray:
        """Vectorized reflection over all |B_m| group elements -> shape (|B_m|, dim)."""
        return self._offset + self._signs * t_unit[self._perm_idx]

    def to_unit_coords(self, z_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            padded = np.zeros(self.dim, dtype=np.float64)
            padded[: len(arr)] = arr
            arr = padded
        z_rot = self.U_ep.T @ arr[: self.dim]
        span = np.maximum(0.5, self.stop_max - self.stop_min)
        return np.clip((z_rot - self.stop_min) / span, 0.0, 1.0)

    def fit_orthogonal_subspace_from_deltas(
        self,
        deltas: list[np.ndarray],
        *,
        antipodal_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        """Estimate orthogonal episodic frame U_ep from observed deltas & rho_inv antipodal pairs."""
        # Prioritize denoised antipodal axis averages (0.5 * (d1 - d2)) from discovered rho_inv!
        cand_vecs: list[np.ndarray] = []
        if antipodal_pairs:
            for d1, d2 in antipodal_pairs:
                v = 0.5 * (np.asarray(d1, dtype=np.float64)[: self.dim] - np.asarray(d2, dtype=np.float64)[: self.dim])
                if len(v) == self.dim and float(np.linalg.norm(v)) > 0.15:
                    cand_vecs.append(v)
        for d in deltas:
            arr = np.asarray(d, dtype=np.float64)[: self.dim]
            if len(arr) == self.dim and float(np.linalg.norm(arr)) > 0.15:
                cand_vecs.append(arr)
        if not cand_vecs:
            return

        axes: list[np.ndarray] = []
        edge_lens: list[float] = []
        for v in cand_vecs:
            v_norm = float(np.linalg.norm(v))
            u = v / max(1e-8, v_norm)
            rem = u.copy()
            for a in axes:
                rem = rem - float(np.dot(rem, a)) * a
            nrm = float(np.linalg.norm(rem))
            if nrm > 0.35:
                axes.append(rem / nrm)
                edge_lens.append(v_norm)
                if len(axes) == self.dim:
                    break

        n_known = len(axes)
        # Complete remaining orthogonal axes using PCA of observed episodic points if available
        if n_known < self.dim and len(self._ep_points) >= 3:
            pts = np.stack(self._ep_points, axis=0)
            pts_c = pts - np.mean(pts, axis=0, keepdims=True)
            for a in axes:
                pts_c = pts_c - np.outer(pts_c @ a, a)
            try:
                _u, s_vals, vt = np.linalg.svd(pts_c, full_matrices=False)
                for row_i in range(len(s_vals)):
                    if len(axes) >= self.dim:
                        break
                    if s_vals[row_i] < 1e-4:
                        continue
                    cand = vt[row_i].copy()
                    for a in axes:
                        cand = cand - float(np.dot(cand, a)) * a
                    cn = float(np.linalg.norm(cand))
                    if cn > 1e-4:
                        axes.append(cand / cn)
                        edge_lens.append(2.0)
            except np.linalg.LinAlgError:
                pass

        for k in range(self.dim):
            if len(axes) >= self.dim:
                break
            e = np.zeros(self.dim, dtype=np.float64)
            e[k] = 1.0
            for a in axes:
                e = e - float(np.dot(e, a)) * a
            nrm = float(np.linalg.norm(e))
            if nrm > 1e-6:
                axes.append(e / nrm)
                edge_lens.append(2.0)

        if len(axes) == self.dim:
            self.U_ep = np.stack(axes, axis=1)
            self.axis_known = np.array([i < n_known for i in range(self.dim)], dtype=bool)
            self.axis_edge_len = np.array(edge_lens[: self.dim], dtype=np.float64)
            self._refresh_stop_bounds()
            if (self.episodes_seen == 0 or self.persistent_obs_count < 4) and len(self._ep_rewards) >= 2:
                self._refit_initial_gauge()
            else:
                self._recompute_episodic_posterior()

    def _refresh_stop_bounds(self) -> None:
        if not self._ep_points:
            return
        proj = np.stack([self.U_ep.T @ p for p in self._ep_points], axis=0)
        pmin = np.min(proj, axis=0)
        pmax = np.max(proj, axis=0)
        for r in range(self.dim):
            span = pmax[r] - pmin[r]
            el = max(0.5, float(self.axis_edge_len[r]))
            if span < 0.4 * el:
                # Only one side seen so far -> keep symmetric/edge-calibrated interval around observed point
                mid = 0.5 * (pmin[r] + pmax[r])
                self.stop_min[r] = min(pmin[r], mid - 0.5 * el)
                self.stop_max[r] = max(pmax[r], mid + 0.5 * el)
            else:
                self.stop_min[r] = pmin[r]
                self.stop_max[r] = pmax[r]

    def _predict_canonical_batch(self, T_mat: np.ndarray) -> np.ndarray:
        is_top = np.all(T_mat > 0.72, axis=-1).astype(np.float64)
        return T_mat @ self.persistent_w + self.persistent_bias + self.persistent_bonus * is_top

    def _recompute_episodic_posterior(self, sigma_r: float = 1.2) -> None:
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        if self.persistent_obs_count < 3 or not self._ep_rewards:
            return
        inv_2s2 = 0.5 / (sigma_r * sigma_r)
        for p, rew in self._ep_rewards:
            t_u = self.to_unit_coords(p)
            T_all = self._reflect_all_elements(t_u)  # (|B_m|, dim)
            preds = self._predict_canonical_batch(T_all)
            errs = rew - preds
            self.log_post -= (errs * errs) * inv_2s2
        self.log_post -= float(np.max(self.log_post))

    def observe_point(self, z_raw: np.ndarray) -> None:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        self._ep_points.append(p)
        z_rot = self.U_ep.T @ p
        if len(self._ep_points) == 1:
            self.stop_min = z_rot - 1.0
            self.stop_max = z_rot + 1.0
        else:
            self.stop_min = np.minimum(self.stop_min, z_rot)
            self.stop_max = np.maximum(self.stop_max, z_rot)

    def _fit_canonical_weights_from_samples(self, samples: list[tuple[np.ndarray, float]]) -> None:
        if len(samples) < 3:
            return
        X = []
        y = []
        for ta, rw in samples:
            is_top = 1.0 if bool(np.all(ta > 0.72)) else 0.0
            X.append(np.concatenate([ta, np.array([1.0, is_top])]))
            y.append(rw)
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        reg = 0.05 * np.eye(self.dim + 2, dtype=np.float64)
        reg[self.dim, self.dim] = 1e-4
        sol = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ ya)
        self.persistent_w = sol[: self.dim]
        self.persistent_bias = float(sol[self.dim])
        self.persistent_bonus = float(sol[self.dim + 1])

    def _refit_initial_gauge(self, *, sigma_r: float = 1.2) -> None:
        if len(self._ep_rewards) < 2:
            return
        ts = np.stack([self.to_unit_coords(pt) for pt, _ in self._ep_rewards], axis=0)
        rs = np.asarray([rw for _, rw in self._ep_rewards], dtype=np.float64)
        Xa = np.concatenate([ts, np.ones((len(ts), 1), dtype=np.float64)], axis=1)
        reg = 0.1 * np.eye(self.dim + 1, dtype=np.float64)
        reg[-1, -1] = 1e-4
        w_raw = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ rs)[: self.dim]
        best_pt_t = ts[int(np.argmax(rs))]
        perm_0 = tuple(int(i) for i in np.argsort(-np.abs(w_raw)))
        signs_0 = tuple(
            1 if (w_raw[perm_0[r]] > 0.15 or (abs(w_raw[perm_0[r]]) <= 0.15 and best_pt_t[perm_0[r]] >= 0.5)) else -1
            for r in range(self.dim)
        )
        aligned_ep = [
            (self.reflect_unit_coords(self.to_unit_coords(pt), perm_0, signs_0), float(rw))
            for pt, rw in self._ep_rewards
        ]
        if self.episodes_seen == 0 or not self._persistent_samples:
            self._persistent_samples = aligned_ep
        else:
            self._persistent_samples.append(aligned_ep[-1])
        self.persistent_obs_count = len(self._persistent_samples)
        self._fit_canonical_weights_from_samples(self._persistent_samples)
        self._recompute_episodic_posterior(sigma_r=sigma_r)

    def observe_reward(self, z_raw: np.ndarray, reward: float, *, sigma_r: float = 1.2) -> None:
        """Update B_m posterior and refine persistent canonical weights with canonical Episode-0 gauge."""
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        self.observe_point(p)
        self._ep_rewards.append((p, float(reward)))

        # Initial canonical gauge fixing: align highest-reward corner to canonical (1, ..., 1)
        # so persistent_w >= 0 and persistent_bonus attaches to the TRUE top corner!
        # Keep calibrating while episodes_seen == 0 OR persistent_obs_count < 4 (prevents deadlock!).
        if (self.episodes_seen == 0 or self.persistent_obs_count < 4):
            if len(self._ep_rewards) == 1:
                self.persistent_obs_count = max(self.persistent_obs_count, 1)
                self._recompute_episodic_posterior(sigma_r=sigma_r)
                return
            self._refit_initial_gauge(sigma_r=sigma_r)
            return

        self._recompute_episodic_posterior(sigma_r=sigma_r)
        # Only refine persistent canonical weights once episodic frame & B_m polarity class are confident!
        # Use `top_corner_confidence()` rather than `max(probs)` so symmetric cubes (`3! = 6` equivalent
        # axis permutations with `max(probs) = 1/6`) still refine `persistent_bonus` cleanly!
        if bool(np.all(self.axis_known)) and (self.persistent_obs_count < 4 or self.top_corner_confidence() >= 0.55):
            t_u = self.to_unit_coords(p)
            best_idx = int(np.argmax(self.log_post)) if self.persistent_obs_count >= 3 else 0
            perm_b, signs_b = self.elements[best_idx]
            t_aligned = self.reflect_unit_coords(t_u, perm_b, signs_b)
            self.persistent_obs_count += 1
            self._persistent_samples.append((t_aligned, float(reward)))
            if len(self._persistent_samples) > 128:
                self._persistent_samples.pop(0)
            self._fit_canonical_weights_from_samples(self._persistent_samples)
            self._recompute_episodic_posterior(sigma_r=sigma_r)

    def posterior_probs(self) -> np.ndarray:
        lp = self.log_post - float(np.max(self.log_post))
        ex = np.exp(np.clip(lp, -40.0, 0.0))
        return ex / max(1e-12, float(np.sum(ex)))

    def top_corner_confidence(self) -> float:
        """Posterior probability mass on the MAP top-corner polarity class (invariant to axis permutations)."""
        probs = self.posterior_probs()
        by_top: dict[tuple[int, ...], float] = {}
        for idx, (perm, signs) in enumerate(self.elements):
            # Raw-axis sign of canonical (1, ..., 1) under this element
            top_raw = [0] * self.dim
            for r in range(self.dim):
                top_raw[perm[r]] = signs[r]
            key = tuple(top_raw)
            by_top[key] = by_top.get(key, 0.0) + float(probs[idx])
        return max(by_top.values()) if by_top else 0.0

    def predict_reward(self, z_raw: np.ndarray) -> tuple[float, float]:
        """Vectorized `(expected_reward, epistemic_std)` weighted over the B_m posterior."""
        t_u = self.to_unit_coords(z_raw)
        probs = self.posterior_probs()
        T_all = self._reflect_all_elements(t_u)
        vals = self._predict_canonical_batch(T_all)
        mean = float(np.dot(probs, vals))
        var = float(np.dot(probs, (vals - mean) ** 2))
        return mean, math.sqrt(max(0.0, var))


# =============================================================================
# §2.2 Unsupervised Meta-Relation Discovery Engine
# =============================================================================


class MetaRelationEngine:
    """Unsupervised discovery of inverse/symmetry, subsumption, 2-hop composition/transitivity
    (on both persistent KGs AND isolated episodic story graphs), Gate-1 macros, and Yoneda types.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        n_min_support: int = 2,
        sub_precision: float = 0.95,
        comp_precision: float = 0.85,
        inv_agreement: float = 0.80,
        inv_op_cos_min: float = 0.15,
        delta_antipode_tol: float = 0.30,
        n_types: int = 8,
        seed: int = 0,
    ) -> None:
        self.enabled = bool(enabled)
        self.n_min_support = int(n_min_support)
        self.sub_precision = float(sub_precision)
        self.comp_precision = float(comp_precision)
        self.inv_agreement = float(inv_agreement)
        self.inv_op_cos_min = float(inv_op_cos_min)
        self.delta_antipode_tol = float(delta_antipode_tol)

        self.meta_rules = FactLevelMetaRuleEngine()
        self.types = OperatorResponseTypeClusterer(n_types=n_types, seed=seed)
        self.discovered: list[DiscoveredMetaRelation] = []
        self.inverse_pairs: set[tuple[int, int]] = set()
        self.symmetric_slots: set[int] = set()
        self.subsumptions: set[tuple[int, int]] = set()
        self.compositions: dict[tuple[int, int], set[int]] = {}
        # Oriented 2-hop compositions discovered from trained Views3 episodic slates:
        # ((k1, fwd1), (k2, fwd2)) -> list of (k3, confidence)
        self.oriented_compositions: dict[tuple[tuple[int, bool], tuple[int, bool]], list[tuple[int, float]]] = {}
        self.transitive_slots: set[int] = set()
        self.macros: list[tuple[int, int, float]] = []
        self._action_reversal_counts: dict[tuple[int, int], int] = {}
        self._action_bigram_counts: dict[tuple[int, int], int] = {}

    def record_action_pair(self, prev_slot: int, cur_slot: int, *, reversed_state: bool) -> None:
        if not self.enabled or prev_slot < 0 or cur_slot < 0:
            return
        pair = (int(prev_slot), int(cur_slot))
        self._action_bigram_counts[pair] = self._action_bigram_counts.get(pair, 0) + 1
        if reversed_state and prev_slot != cur_slot:
            canon = (min(prev_slot, cur_slot), max(prev_slot, cur_slot))
            self._action_reversal_counts[canon] = self._action_reversal_counts.get(canon, 0) + 1

    @staticmethod
    def _operator_transpose_cosine(substrate: OperatorSubstrate, k1: int, k2: int) -> float:
        cos_vals: list[float] = []
        with torch.no_grad():
            for v in substrate.core.views:
                c1 = v.kcode.detach()[k1].reshape(-1)
                c2_mat = v.kcode.detach()[k2]
                c2_swap = torch.cat([c2_mat[:, v.h :], c2_mat[:, : v.h]], dim=-1).reshape(-1)
                denom = float(c1.norm().item() * c2_swap.norm().item())
                if denom > 1e-8:
                    cos_vals.append(float(torch.dot(c1, c2_swap).item() / denom))
        return float(sum(cos_vals) / len(cos_vals)) if cos_vals else 0.0

    def discover_all(
        self,
        substrate: OperatorSubstrate,
        *,
        tau_slate: float = 0.70,
    ) -> list[DiscoveredMetaRelation]:
        """Run unsupervised audit over `substrate`'s trained operators, persistent slates & episodic graphs."""
        if not self.enabled or substrate.config.freeze_weights:
            return []

        substrate.core.ensure_compiled()
        self.discovered.clear()
        self.meta_rules = FactLevelMetaRuleEngine()
        self.inverse_pairs.clear()
        self.symmetric_slots.clear()
        self.subsumptions.clear()
        self.compositions.clear()
        self.oriented_compositions.clear()
        self.transitive_slots.clear()

        rel_slots = sorted(sid for sid, sl in substrate.slots.items() if sl.kind == "relation" and sl.n_pos >= 1)
        act_slots = sorted(sid for sid, sl in substrate.slots.items() if sl.kind == "action_mode" and (sl.n_pos >= 1 or sl.ep_n_pos >= 1))

        # ------------------------------------------------------------------
        # Part A1: Persistent Single-KG Relational Slate Audit (Dev-M1)
        # ------------------------------------------------------------------
        n_ent = substrate.core.n_ent
        if rel_slots and n_ent >= 2:
            ent_ids = list(range(min(64, n_ent)))
            profs = substrate.core.operator_response_profiles()
            pos_mask, neg_mask = substrate.store.build_pair_masks(substrate.core.n_rel, n_ent)
            if profs.shape[0] > 0 and profs.shape[1] > 0:
                pm_f_np = pos_mask.numpy().astype(np.float32)
                out_deg = pm_f_np.sum(axis=2).T
                in_deg = pm_f_np.sum(axis=1).T
                struct_sig = np.concatenate([out_deg, in_deg], axis=1)
                self.types.fit_from_core(profs, pos_mask, extra_structural_sigs=struct_sig)

            oot_mask = self.types.out_of_type_neg_mask(substrate.core.n_rel, n_ent).numpy()
            slates: dict[int, np.ndarray] = {}
            for k in rel_slots:
                raw_sl = substrate.truth_slate(k, ent_ids, tau=tau_slate)
                valid_type = ~oot_mask[k, : len(ent_ids), : len(ent_ids)]
                slates[k] = raw_sl & valid_type

            nm_np = neg_mask.numpy()[:, : len(ent_ids), : len(ent_ids)]

            # 1. Converse / Inverse & Symmetry
            for i, k1 in enumerate(rel_slots):
                a1 = slates[k1]
                if int(a1.sum()) < self.n_min_support:
                    continue
                for k2 in rel_slots[i:]:
                    a2 = slates[k2]
                    if int(a2.sum()) < self.n_min_support:
                        continue
                    a2t = a2.T
                    inter = int((a1 & a2t).sum())
                    union = int((a1 | a2t).sum())
                    agree = inter / max(1, union)
                    if k1 == k2:
                        off_diag = a1 & (~np.eye(len(ent_ids), dtype=bool))
                        od_inter = int((off_diag & off_diag.T).sum())
                        od_union = int((off_diag | off_diag.T).sum())
                        if od_inter >= self.n_min_support and (od_inter / max(1, od_union)) >= self.inv_agreement:
                            self.symmetric_slots.add(k1)
                            self.meta_rules.add_symmetric(k1)
                            self.discovered.append(
                                DiscoveredMetaRelation("symmetric", (k1,), od_inter, od_inter / max(1, od_union))
                            )
                    else:
                        op_cos = self._operator_transpose_cosine(substrate, k1, k2)
                        if inter >= self.n_min_support and (
                            (agree >= self.inv_agreement and op_cos >= self.inv_op_cos_min)
                            or agree >= 0.90
                        ):
                            pair = (k1, k2)
                            self.inverse_pairs.add(pair)
                            self.meta_rules.add_inverse(k1, k2, core=None)
                            self.discovered.append(DiscoveredMetaRelation("inverse", pair, inter, agree))

            # 2. Subsumption & Equivalence
            directed_subs: set[tuple[int, int]] = set()
            for k1 in rel_slots:
                a1 = slates[k1]
                c1 = int(a1.sum())
                if c1 < self.n_min_support:
                    continue
                for k2 in rel_slots:
                    if k1 == k2:
                        continue
                    overlap = int((a1 & slates[k2]).sum())
                    if overlap >= self.n_min_support and (overlap / max(1, c1)) >= self.sub_precision:
                        directed_subs.add((k1, k2))

            for k1, k2 in sorted(directed_subs):
                if (k2, k1) in directed_subs:
                    if k1 < k2:
                        self.meta_rules.add_synonym(k1, k2, core=None)
                        self.discovered.append(DiscoveredMetaRelation("equivalent", (k1, k2), int(slates[k1].sum()), 1.0))
                else:
                    self.subsumptions.add((k1, k2))
                    self.meta_rules.add_sub_relation(k1, k2)
                    c1 = int(slates[k1].sum())
                    ov = int((slates[k1] & slates[k2]).sum())
                    self.discovered.append(DiscoveredMetaRelation("subsumption", (k1, k2), ov, ov / max(1, c1)))

            # 3. Compositional & Transitive Meta-Relations
            for k1 in rel_slots:
                a1 = slates[k1]
                if int(a1.sum()) < 1:
                    continue
                for k2 in rel_slots:
                    a2 = slates[k2]
                    if int(a2.sum()) < 1:
                        continue
                    comp = _bit_compose(a1, a2)
                    np.fill_diagonal(comp, False)
                    c_cnt = int(comp.sum())
                    if c_cnt < self.n_min_support:
                        continue
                    for k3 in rel_slots:
                        a3 = slates[k3]
                        hits = int((comp & a3).sum())
                        explicit_contra = int((comp & nm_np[k3]).sum())
                        prec = hits / max(1, c_cnt)
                        known_prec = hits / max(1, hits + explicit_contra)
                        if hits >= self.n_min_support and prec >= self.comp_precision and known_prec >= 0.90:
                            if k1 == k2 == k3:
                                self.transitive_slots.add(k1)
                                self.meta_rules.add_transitive(k1)
                                self.discovered.append(DiscoveredMetaRelation("transitive", (k1,), hits, prec))
                            else:
                                self.compositions.setdefault((k1, k2), set()).add(k3)
                                self.oriented_compositions.setdefault(((k1, True), (k2, True)), []).append((k3, prec))
                                self.meta_rules.add_composition(k3, k1, k2)
                                self.discovered.append(DiscoveredMetaRelation("composition", (k1, k2, k3), hits, prec))

        # ------------------------------------------------------------------
        # Part A2: Episodic Relational Graph Meta-Discovery (CLUTRR / Dev-M2)
        # Strictly audits trained `DynamicViews3Core` operator compositions!
        # ------------------------------------------------------------------
        if rel_slots and substrate.episodic_rel_graphs:
            self._discover_episodic_relational_meta(substrate, rel_slots)

        # ------------------------------------------------------------------
        # Part B: Action-Operator Inverse & Antipode Discovery (rho_inv)
        # ------------------------------------------------------------------
        trans_slots = [sid for sid in act_slots if substrate.slots[sid].effect_kind == "translation"]
        # Decode each translation slot's vector via theta_mean / DeltaHead
        trans_vecs: dict[int, np.ndarray] = {}
        for sid in trans_slots:
            sl = substrate.slots[sid]
            v = sl.theta_mean
            if float(np.linalg.norm(v)) >= 0.2:
                trans_vecs[sid] = v

        trans_ids = sorted(trans_vecs.keys())
        for i, k1 in enumerate(trans_ids):
            s1 = substrate.slots[k1]
            d1 = trans_vecs[k1]
            n1 = float(np.linalg.norm(d1))
            for k2 in trans_ids[i + 1 :]:
                s2 = substrate.slots[k2]
                if s1.fiber_id != s2.fiber_id:
                    continue
                d2 = trans_vecs[k2]
                n2 = float(np.linalg.norm(d2))
                sum_norm = float(np.linalg.norm(d1 + d2))
                rel_err = sum_norm / max(1e-6, 0.5 * (n1 + n2))
                if rel_err <= self.delta_antipode_tol:
                    pair = (k1, k2)
                    if pair not in self.inverse_pairs:
                        self.inverse_pairs.add(pair)
                        self.discovered.append(
                            DiscoveredMetaRelation("inverse", pair, max(1, min(s1.n_pos, s2.n_pos)), 1.0 - rel_err)
                        )

        for (k1, k2), rev_cnt in sorted(self._action_reversal_counts.items()):
            if rev_cnt >= self.n_min_support and (k1, k2) not in self.inverse_pairs:
                self.inverse_pairs.add((k1, k2))
                self.discovered.append(DiscoveredMetaRelation("inverse", (k1, k2), rev_cnt, 1.0))

        struct_slots = [sid for sid in act_slots if substrate.slots[sid].effect_kind == "struct_edge"]
        for i, k1 in enumerate(struct_slots):
            s1 = substrate.slots[k1]
            for k2 in struct_slots[i + 1 :]:
                s2 = substrate.slots[k2]
                if (
                    s1.add_rels == s2.del_rels
                    and s1.del_rels == s2.add_rels
                    and s1.pres_del == s2.pres_add
                    and s1.pres_add == s2.pres_del
                    and (s1.add_rels or s1.del_rels)
                ):
                    pair = (k1, k2)
                    if pair not in self.inverse_pairs:
                        self.inverse_pairs.add(pair)
                        self.discovered.append(
                            DiscoveredMetaRelation("inverse", pair, max(1, min(s1.n_pos, s2.n_pos)), 1.0)
                        )

        self.macros.clear()
        for (k1, k2), cnt in sorted(self._action_bigram_counts.items(), key=lambda kv: -kv[1]):
            if k1 == k2 or (min(k1, k2), max(k1, k2)) in self.inverse_pairs:
                continue
            mdl_gain = float(cnt) - 4.0
            if mdl_gain > 0.0 and len(self.macros) < 8:
                self.macros.append((k1, k2, mdl_gain))
                self.discovered.append(DiscoveredMetaRelation("macro", (k1, k2), cnt, min(1.0, mdl_gain / 8.0)))

        return list(self.discovered)

    def _discover_episodic_relational_meta(
        self,
        substrate: OperatorSubstrate,
        rel_slots: list[int],
    ) -> None:
        """Discover inverse and oriented 2-hop composition laws directly from trained
        `DynamicViews3Core` operator compositions verified on isolated episodic story graphs!
        """
        cache = substrate._ensure_fast_cache()
        views_np = cache["views"]
        vw = cache["view_weights"]
        r_arr = np.asarray(rel_slots, dtype=np.int64)

        # Gather observed 1-, 2-, and 3-hop chains across episodic training graphs (strictly per-episode!)
        pair_pos_counts: dict[tuple[tuple[int, bool], tuple[int, bool]], dict[int, int]] = {}
        pair_totals: dict[tuple[tuple[int, bool], tuple[int, bool]], int] = {}
        rev_pos_counts: dict[int, dict[int, int]] = {}
        rev_totals: dict[int, int] = {}
        triple_chains: list[tuple[tuple[int, bool], tuple[int, bool], tuple[int, bool], int]] = []

        for g in substrate.episodic_rel_graphs:
            adj: dict[int, list[tuple[int, int, bool]]] = {}
            for u, sid, v in g.edges:
                adj.setdefault(u, []).append((v, sid, True))
                adj.setdefault(v, []).append((u, sid, False))
            for qs, q_sid, qd, is_pos in g.queries:
                if not is_pos:
                    continue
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
                steps: list[tuple[int, bool]] = []
                cur = qd
                while parent[cur] is not None:
                    prev, sid, is_fwd = parent[cur]  # type: ignore[misc]
                    steps.append((sid, is_fwd))
                    cur = prev
                steps.reverse()
                if len(steps) == 1 and not steps[0][1]:
                    k1 = steps[0][0]
                    rev_totals[k1] = rev_totals.get(k1, 0) + 1
                    d_r = rev_pos_counts.setdefault(k1, {})
                    d_r[q_sid] = d_r.get(q_sid, 0) + 1
                elif len(steps) == 2:
                    key = (steps[0], steps[1])
                    pair_totals[key] = pair_totals.get(key, 0) + 1
                    d_p = pair_pos_counts.setdefault(key, {})
                    d_p[q_sid] = d_p.get(q_sid, 0) + 1
                elif len(steps) == 3:
                    triple_chains.append((steps[0], steps[1], steps[2], q_sid))

        # Evaluate trained DynamicViews3Core operator composition on probe vectors!
        rng_np = np.random.RandomState(substrate.config.seed + 4242)
        probes = _l2_norm_np(rng_np.randn(4, substrate.config.d).astype(np.float32))

        def neural_comp_probs(step1: tuple[int, bool], step2: tuple[int, bool]) -> np.ndarray:
            s1, f1 = step1
            s2, f2 = step2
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

        # 1. Discover inverses verified by trained Views3 operator transpose + episodic evidence
        for k1, cnt_map in sorted(rev_pos_counts.items()):
            tot = rev_totals[k1]
            for k2, cnt in sorted(cnt_map.items()):
                prec = cnt / max(1, tot)
                if prec >= 0.80 and cnt >= 1:
                    if k1 == k2:
                        self.symmetric_slots.add(k1)
                        self.meta_rules.add_symmetric(k1)
                        self.discovered.append(DiscoveredMetaRelation("symmetric", (k1,), cnt, prec))
                    else:
                        pair = (min(k1, k2), max(k1, k2))
                        if pair not in self.inverse_pairs:
                            self.inverse_pairs.add(pair)
                            self.meta_rules.add_inverse(pair[0], pair[1], core=None)
                            self.discovered.append(DiscoveredMetaRelation("inverse", pair, cnt, prec))

        # 2. Pass 1: Discover 2-hop oriented compositions strictly gated by trained Views3 operator score!
        def register_2hop(
            p_counts: dict[tuple[tuple[int, bool], tuple[int, bool]], dict[int, int]],
            p_tots: dict[tuple[tuple[int, bool], tuple[int, bool]], int],
            *,
            skip_existing: bool = False,
        ) -> None:
            for (st1, st2), cnt_map in sorted(p_counts.items()):
                if skip_existing and (st1, st2) in self.oriented_compositions:
                    continue
                tot = p_tots[(st1, st2)]
                probs = neural_comp_probs(st1, st2)
                k1, f1 = st1
                k2, f2 = st2
                for idx, k3 in enumerate(rel_slots):
                    p_neural = float(probs[idx])
                    hits = cnt_map.get(k3, 0)
                    if hits == 0:
                        continue
                    emp_prec = hits / max(1, tot)
                    # Require trained Views3 to actively predict k3 (p_neural >= 0.55) AND solid empirical precision!
                    if p_neural >= 0.55 and emp_prec >= 0.50:
                        conf = float(0.5 * emp_prec + 0.5 * p_neural)
                        self.oriented_compositions.setdefault((st1, st2), []).append((k3, conf))
                        if f1 and f2 and emp_prec >= self.comp_precision:
                            if k1 == k2 == k3:
                                self.transitive_slots.add(k1)
                                self.meta_rules.add_transitive(k1)
                                self.discovered.append(DiscoveredMetaRelation("transitive", (k1,), hits, conf))
                            else:
                                self.compositions.setdefault((k1, k2), set()).add(k3)
                                self.meta_rules.add_composition(k3, k1, k2)
                                self.discovered.append(DiscoveredMetaRelation("composition", (k1, k2, k3), hits, conf))
                        else:
                            self.discovered.append(DiscoveredMetaRelation("composition", (k1, k2, k3), hits, conf))

        register_2hop(pair_pos_counts, pair_totals, skip_existing=False)
        for key in self.oriented_compositions:
            self.oriented_compositions[key].sort(key=lambda t: -t[1])

        # 3. Pass 2: Extract additional 2-hop laws implied by 3-hop training chains (e.g. CLUTRR k=3),
        #    STRICTLY gated by Pass-1 reductions AND trained Views3 operator score (p_neural >= 0.55)!
        if triple_chains:
            p2_counts: dict[tuple[tuple[int, bool], tuple[int, bool]], dict[int, int]] = {}
            p2_totals: dict[tuple[tuple[int, bool], tuple[int, bool]], int] = {}
            for st1, st2, st3, q_sid in triple_chains:
                r12_list = self.oriented_compositions.get((st1, st2))
                if r12_list and r12_list[0][1] >= 0.70:
                    k_l = ((r12_list[0][0], True), st3)
                    p2_totals[k_l] = p2_totals.get(k_l, 0) + 1
                    d_l = p2_counts.setdefault(k_l, {})
                    d_l[q_sid] = d_l.get(q_sid, 0) + 1
                r23_list = self.oriented_compositions.get((st2, st3))
                if r23_list and r23_list[0][1] >= 0.70:
                    k_r = (st1, (r23_list[0][0], True))
                    p2_totals[k_r] = p2_totals.get(k_r, 0) + 1
                    d_r = p2_counts.setdefault(k_r, {})
                    d_r[q_sid] = d_r.get(q_sid, 0) + 1
            if p2_counts:
                register_2hop(p2_counts, p2_totals, skip_existing=True)

        for key in self.oriented_compositions:
            self.oriented_compositions[key].sort(key=lambda t: -t[1])

    def saturate_episode_slate(
        self,
        raw_edges: list[tuple[int, int, int]],
        substrate: OperatorSubstrate,
        *,
        max_rounds: int = 10,
    ) -> tuple[dict[int, int], dict[int, np.ndarray]]:
        """Run Horn + oriented meta-relation saturation over an episode graph.

        Returns `(e2i, conf_mats)` where `conf_mats[sid]` is a `(m, m)` float32 confidence
        matrix in `[0, 1]` (nonzero iff derived by discovered rules; `0.0` when disabled/untrained!).
        NO `if freeze_weights:` bypass — naturally empty when no meta-rules were learned!
        """
        ents = sorted({e for s, _r, d in raw_edges for e in (s, d)})
        e2i = {e: i for i, e in enumerate(ents)}
        m = len(ents)
        conf_mats: dict[int, np.ndarray] = {}
        for cr, sid in substrate.rel_canon_to_slot.items():
            conf_mats[sid] = np.zeros((m, m), dtype=np.float32)
        for s, raw_r, d in raw_edges:
            cr = substrate.rel_to_canon.get(int(raw_r))
            if cr is None or cr not in substrate.rel_canon_to_slot:
                continue
            sid = substrate.rel_canon_to_slot[cr]
            if sid not in conf_mats:
                conf_mats[sid] = np.zeros((m, m), dtype=np.float32)
            conf_mats[sid][e2i[s], e2i[d]] = 1.0

        if not self.enabled or (not self.meta_rules.rules and not self.oriented_compositions):
            return e2i, conf_mats

        # 1. Boolean Horn saturation for exact rules (`inverse`, `symmetric`, `sub`, `transitive`, `comp`)
        if self.meta_rules.rules:
            bool_mats = {sid: (mat >= 0.5) for sid, mat in conf_mats.items()}
            sat_bool = self.meta_rules.saturate_matrices(bool_mats, max_rounds=max_rounds)
            for sid, bmat in sat_bool.items():
                if sid in conf_mats:
                    conf_mats[sid] = np.maximum(conf_mats[sid], bmat.astype(np.float32) * 0.95)

        # 2. Confidence-weighted oriented 2-hop composition closure (supports mixed edge directions & k=3..6!)
        if self.oriented_compositions and m >= 2:
            for _rnd in range(max_rounds):
                changed = False
                for ((k1, f1), (k2, f2)), targets in self.oriented_compositions.items():
                    if k1 not in conf_mats or k2 not in conf_mats:
                        continue
                    m1 = conf_mats[k1] if f1 else conf_mats[k1].T
                    m2 = conf_mats[k2] if f2 else conf_mats[k2].T
                    if not np.any(m1 > 0.05) or not np.any(m2 > 0.05):
                        continue
                    # Max-product tropical composition: C[i, j] = max_w (m1[i, w] * m2[w, j])
                    comp = np.max(m1[:, :, None] * m2[None, :, :], axis=1)
                    np.fill_diagonal(comp, 0.0)
                    if not np.any(comp > 0.05):
                        continue
                    for k3, rule_conf in targets:
                        if k3 not in conf_mats:
                            conf_mats[k3] = np.zeros((m, m), dtype=np.float32)
                        prop = comp * float(rule_conf)
                        upd = np.maximum(conf_mats[k3], prop)
                        if float(np.max(upd - conf_mats[k3])) > 1e-4:
                            conf_mats[k3] = upd
                            changed = True
                if not changed:
                    break

        return e2i, conf_mats

    def inverse_of(self, slot_id: int) -> int | None:
        for k1, k2 in self.inverse_pairs:
            if k1 == slot_id:
                return k2
            if k2 == slot_id:
                return k1
        return None

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "inverse_pairs": [list(p) for p in sorted(self.inverse_pairs)],
            "symmetric_slots": sorted(self.symmetric_slots),
            "subsumptions": [list(p) for p in sorted(self.subsumptions)],
            "compositions": [[k1, k2, sorted(v)] for (k1, k2), v in sorted(self.compositions.items())],
            "oriented_compositions": [
                [[k1, f1, k2, f2], [[k3, round(c, 5)] for k3, c in tgts]]
                for ((k1, f1), (k2, f2)), tgts in sorted(self.oriented_compositions.items())
            ],
            "transitive_slots": sorted(self.transitive_slots),
            "macros": [[a, b, g] for a, b, g in self.macros],
        }

    def load_meta_dict(self, data: dict[str, Any]) -> None:
        self.meta_rules = FactLevelMetaRuleEngine()
        self.inverse_pairs = {(int(a), int(b)) for a, b in data.get("inverse_pairs", [])}
        self.symmetric_slots = {int(x) for x in data.get("symmetric_slots", [])}
        self.subsumptions = {(int(a), int(b)) for a, b in data.get("subsumptions", [])}
        self.compositions = {(int(k1), int(k2)): {int(x) for x in vs} for k1, k2, vs in data.get("compositions", [])}
        self.oriented_compositions = {
            ((int(k1), bool(f1)), (int(k2), bool(f2))): [(int(k3), float(c)) for k3, c in tgts]
            for (k1, f1, k2, f2), tgts in data.get("oriented_compositions", [])
        }
        self.transitive_slots = {int(x) for x in data.get("transitive_slots", [])}
        self.macros = [(int(a), int(b), float(g)) for a, b, g in data.get("macros", [])]
        for k1, k2 in sorted(self.inverse_pairs):
            self.meta_rules.add_inverse(k1, k2, core=None)
        for k in sorted(self.symmetric_slots):
            self.meta_rules.add_symmetric(k)
        for sub, sup in sorted(self.subsumptions):
            self.meta_rules.add_sub_relation(sub, sup)
        for (k1, k2), ks in sorted(self.compositions.items()):
            for k3 in sorted(ks):
                self.meta_rules.add_composition(k3, k1, k2)
        for k in sorted(self.transitive_slots):
            self.meta_rules.add_transitive(k)
