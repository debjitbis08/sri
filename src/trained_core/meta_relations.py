"""§2.2 Unsupervised Meta-Relation Discovery Engine & Rotated-Frame Hyperoctahedral Belief.

Audits the trained `DynamicViews3Core` operator bank `{M_k}` and m x m working-memory
truth slates `A_k = [p_hat_k(E_u, E_v) >= tau]` (m <= 64, bit-packed uint64 ops) with
ZERO hardcoded relation names to discover:
  1. Converse / Inverse & Symmetry (`rho_inv(k1, k2)`, `k1 == k2` -> symmetric);
  2. Subsumption & Equivalence (`rho_sub(k1, k2)`);
  3. Compositional & Transitive Meta-Relations (`rho_comp(k1, k2, k3)`, `k1==k2==k3` -> transitive)
     plus MDL/utility-gated (Gate 1) action macros;
  4. Emergent Yoneda Domain/Range Typing & B_m Hyperoctahedral Rotated-Frame Canonicalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Literal

import numpy as np
import torch

from experiments.phase_f_core import (
    FactLevelMetaRuleEngine,
    OperatorResponseTypeClusterer,
)
from .substrate import OperatorSubstrate


@dataclass(frozen=True)
class DiscoveredMetaRelation:
    kind: Literal["inverse", "symmetric", "subsumption", "equivalent", "composition", "transitive", "macro"]
    args: tuple[int, ...]  # slot_ids: (k1, k2) or (k1, k2, k3) or (k1,)
    support: int
    confidence: float


# =============================================================================
# Bit-Packed m x m Boolean Matrix Ops (m <= 64, Track 1c)
# =============================================================================


def _pack_bool_rows(mat: np.ndarray) -> np.ndarray:
    """Pack an (m, m) bool matrix (m <= 64) into m Python/uint64 row bitmasks."""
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
    """O(m^2) bit-parallel Boolean matrix multiply A @ B for m <= 64."""
    m = len(rows_a)
    out = np.zeros((m, m), dtype=bool)
    for i in range(m):
        ra = rows_a[i]
        if ra == 0:
            continue
        # Vectorized bitwise AND across all m columns of B!
        out[i] = (ra & cols_b_packed) != 0
    return out


def _bit_compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean matrix composition (A ; B) using uint64 bit-packing when m <= 64."""
    m = a.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=bool)
    if m <= 64:
        ra = _pack_bool_rows(a)
        cb = _pack_bool_rows(b.T)
        return _bit_matmul(ra, cb)
    return (a.astype(np.int32) @ b.astype(np.int32)) > 0


# =============================================================================
# §2.2.4 Hyperoctahedral B_m Rotated-Frame Belief ([0, 1]-reflected coordinates)
# =============================================================================


class HyperoctahedralBelief:
    """Evaluates persistent value weights over the hyperoctahedral group B_m (|B_3|=48, |B_2|=8)
    in [0, 1]-reflected coordinates:
        t_tilde_r(s_r) = (1 - s_r) / 2 + s_r * t_r
    while retaining explicit episodic uncertainty over unassigned action correspondence,
    +-1 polarity, and uncentered stop intervals [L_r^min, L_r^max].
    """

    def __init__(self, dim: int = 3) -> None:
        self.dim = int(dim)
        # Enumerate all (perm, signs) in B_dim: |B_2|=8, |B_3|=48
        perms = list(itertools.permutations(range(self.dim)))
        sign_tuples = list(itertools.product((-1, 1), repeat=self.dim))
        self.elements: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
            (p, s) for p in perms for s in sign_tuples
        ]
        # Persistent canonical value weights in [0, 1]^dim (linear + bonus corner)
        self.persistent_w = np.zeros(self.dim, dtype=np.float64)
        self.persistent_bias = 0.0
        self.persistent_bonus = 0.0
        self.persistent_obs_count = 0
        self._persistent_samples: list[tuple[np.ndarray, float]] = []  # bounded <= 128
        # Episodic state
        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points: list[np.ndarray] = []
        self._ep_rewards: list[tuple[np.ndarray, float]] = []

    def episode_reset(self) -> None:
        self.U_ep = np.eye(self.dim, dtype=np.float64)
        self.stop_min = np.full(self.dim, -1.0, dtype=np.float64)
        self.stop_max = np.full(self.dim, 1.0, dtype=np.float64)
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        self._ep_points.clear()
        self._ep_rewards.clear()

    def reflect_unit_coords(
        self,
        t_unit: np.ndarray,
        perm: tuple[int, ...],
        signs: tuple[int, ...],
    ) -> np.ndarray:
        """Exact [0, 1]-reflected hyperoctahedral coordinate transform:
        t_tilde_r(s_r) = (1 - s_r) / 2 + s_r * t_{perm[r]}.
        """
        out = np.empty(self.dim, dtype=np.float64)
        for r in range(self.dim):
            sr = float(signs[r])
            tr = float(t_unit[perm[r]])
            out[r] = 0.5 * (1.0 - sr) + sr * tr
        return out

    def to_unit_coords(self, z_raw: np.ndarray) -> np.ndarray:
        """Project raw episodic vector onto orthogonal subspace U_ep and normalize into [0, 1]^dim."""
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            padded = np.zeros(self.dim, dtype=np.float64)
            padded[: len(arr)] = arr
            arr = padded
        z_rot = self.U_ep.T @ arr[: self.dim]
        span = np.maximum(1e-3, self.stop_max - self.stop_min)
        return np.clip((z_rot - self.stop_min) / span, 0.0, 1.0)

    def fit_orthogonal_subspace_from_deltas(self, deltas: list[np.ndarray]) -> None:
        """Estimate orthogonal episodic frame U_ep from observed antipodal/axis deltas."""
        valid = [
            np.asarray(d, dtype=np.float64)[: self.dim]
            for d in deltas
            if len(d) >= self.dim and float(np.linalg.norm(np.asarray(d, dtype=np.float64)[: self.dim])) > 0.15
        ]
        if not valid:
            return
        # Deduplicate antipodal directions (+v and -v represent the same axis)
        axes: list[np.ndarray] = []
        for v in valid:
            u = v / max(1e-8, float(np.linalg.norm(v)))
            # Gram-Schmidt orthogonalization against already collected axes
            rem = u.copy()
            for a in axes:
                rem = rem - float(np.dot(rem, a)) * a
            nrm = float(np.linalg.norm(rem))
            if nrm > 0.35:
                axes.append(rem / nrm)
                if len(axes) == self.dim:
                    break
        # Complete orthonormal basis if fewer than dim axes seen so far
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
        if len(axes) == self.dim:
            self.U_ep = np.stack(axes, axis=1)  # columns = basis vectors
            # Refresh uncentered stop intervals [L_r^min, L_r^max] from episodic observations
            if self._ep_points:
                proj = np.stack([self.U_ep.T @ p for p in self._ep_points], axis=0)
                self.stop_min = np.min(proj, axis=0)
                self.stop_max = np.max(proj, axis=0)
                # Ensure non-degenerate interval
                deg = (self.stop_max - self.stop_min) < 0.25
                self.stop_min[deg] -= 1.0
                self.stop_max[deg] += 1.0
            self._recompute_episodic_posterior()

    def _recompute_episodic_posterior(self, sigma_r: float = 1.2) -> None:
        """Re-evaluate B_m log-posterior cleanly over all episodic reward observations in current U_ep."""
        self.log_post = np.zeros(len(self.elements), dtype=np.float64)
        if self.persistent_obs_count < 3 or not self._ep_rewards:
            return
        inv_2s2 = 0.5 / (sigma_r * sigma_r)
        for p, rew in self._ep_rewards:
            t_u = self.to_unit_coords(p)
            for idx, (perm, signs) in enumerate(self.elements):
                pred = self._predict_canonical(self.reflect_unit_coords(t_u, perm, signs))
                err = rew - pred
                self.log_post[idx] -= err * err * inv_2s2
        self.log_post -= float(np.max(self.log_post))

    def observe_point(self, z_raw: np.ndarray) -> None:
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        self._ep_points.append(p)
        z_rot = self.U_ep.T @ p
        if len(self._ep_points) == 1:
            self.stop_min = z_rot - 0.5
            self.stop_max = z_rot + 0.5
        else:
            self.stop_min = np.minimum(self.stop_min, z_rot)
            self.stop_max = np.maximum(self.stop_max, z_rot)

    def observe_reward(self, z_raw: np.ndarray, reward: float, *, sigma_r: float = 1.2) -> None:
        """Update posterior over (pi, s) in B_m and refine persistent canonical weights via ridge."""
        arr = np.asarray(z_raw, dtype=np.float64).reshape(-1)
        if len(arr) < self.dim:
            return
        p = arr[: self.dim]
        self.observe_point(p)
        self._ep_rewards.append((p, float(reward)))
        self._recompute_episodic_posterior(sigma_r=sigma_r)

        # Align observation under MAP element (or identity on episode 0 when bootstrapping)
        t_u = self.to_unit_coords(p)
        best_idx = int(np.argmax(self.log_post)) if self.persistent_obs_count >= 4 else 0
        perm_b, signs_b = self.elements[best_idx]
        t_aligned = self.reflect_unit_coords(t_u, perm_b, signs_b)
        self.persistent_obs_count += 1
        self._persistent_samples.append((t_aligned, float(reward)))
        if len(self._persistent_samples) > 128:
            self._persistent_samples.pop(0)

        # Fast closed-form ridge fit for (w, bias, top_corner_bonus) in canonical [0, 1]^dim
        if len(self._persistent_samples) >= 3:
            X = []
            y = []
            for ta, rw in self._persistent_samples:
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
            # Re-evaluate episodic posterior with updated canonical weights
            self._recompute_episodic_posterior(sigma_r=sigma_r)

    def _predict_canonical(self, t_tilde: np.ndarray) -> float:
        is_top = 1.0 if bool(np.all(t_tilde > 0.75)) else 0.0
        return float(np.dot(self.persistent_w, t_tilde) + self.persistent_bias + self.persistent_bonus * is_top)

    def posterior_probs(self) -> np.ndarray:
        lp = self.log_post - float(np.max(self.log_post))
        ex = np.exp(np.clip(lp, -40.0, 0.0))
        return ex / max(1e-12, float(np.sum(ex)))

    def predict_reward(self, z_raw: np.ndarray) -> tuple[float, float]:
        """Return `(expected_reward, epistemic_std)` weighted over the B_m posterior."""
        t_u = self.to_unit_coords(z_raw)
        probs = self.posterior_probs()
        vals = np.empty(len(self.elements), dtype=np.float64)
        for idx, (perm, signs) in enumerate(self.elements):
            vals[idx] = self._predict_canonical(self.reflect_unit_coords(t_u, perm, signs))
        mean = float(np.dot(probs, vals))
        var = float(np.dot(probs, (vals - mean) ** 2))
        return mean, math.sqrt(max(0.0, var))


# =============================================================================
# §2.2 Unsupervised Meta-Relation Discovery Engine
# =============================================================================


class MetaRelationEngine:
    """Unsupervised discovery of inverse/symmetry, subsumption, 2-hop composition/transitivity,
    Gate-1 action macros, and emergent Yoneda types directly from `OperatorSubstrate`.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        n_min_support: int = 2,
        sub_precision: float = 0.95,
        comp_precision: float = 0.88,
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
        self.subsumptions: set[tuple[int, int]] = set()  # (sub, sup)
        self.compositions: dict[tuple[int, int], set[int]] = {}  # (k1, k2) -> {k3}
        self.transitive_slots: set[int] = set()
        self.macros: list[tuple[int, int, float]] = []  # (slot_a1, slot_a2, mdl_gain)
        # Track empirical action-reversal counts (k1 immediately reversed by k2)
        self._action_reversal_counts: dict[tuple[int, int], int] = {}
        self._action_bigram_counts: dict[tuple[int, int], int] = {}

    def record_action_pair(self, prev_slot: int, cur_slot: int, *, reversed_state: bool) -> None:
        """Record consecutive executed operator modes for action-inverse & macro discovery."""
        if not self.enabled or prev_slot < 0 or cur_slot < 0:
            return
        pair = (int(prev_slot), int(cur_slot))
        self._action_bigram_counts[pair] = self._action_bigram_counts.get(pair, 0) + 1
        if reversed_state and prev_slot != cur_slot:
            canon = (min(prev_slot, cur_slot), max(prev_slot, cur_slot))
            self._action_reversal_counts[canon] = self._action_reversal_counts.get(canon, 0) + 1

    @staticmethod
    def _operator_transpose_cosine(substrate: OperatorSubstrate, k1: int, k2: int) -> float:
        """Compute cos([cf_{k1}, cb_{k1}], [cb_{k2}, cf_{k2}]) averaged across views."""
        cos_vals: list[float] = []
        with torch.no_grad():
            for v in substrate.core.views:
                c1 = v.kcode.detach()[k1].reshape(-1)  # (K * 2H,)
                c2_mat = v.kcode.detach()[k2]  # (K, 2H)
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
        """Run unsupervised audit over `substrate`'s trained operators and slates."""
        if not self.enabled or substrate.config.freeze_weights:
            return []

        substrate.core.ensure_compiled()
        self.discovered.clear()
        self.meta_rules = FactLevelMetaRuleEngine()
        self.inverse_pairs.clear()
        self.symmetric_slots.clear()
        self.subsumptions.clear()
        self.compositions.clear()
        self.transitive_slots.clear()

        rel_slots = sorted(sid for sid, sl in substrate.slots.items() if sl.kind == "relation" and sl.n_pos >= 1)
        act_slots = sorted(sid for sid, sl in substrate.slots.items() if sl.kind == "action_mode" and sl.n_pos >= 1)

        # ------------------------------------------------------------------
        # Part A: Relational Slate Audit (strictly from trained Views3!)
        # ------------------------------------------------------------------
        n_ent = substrate.core.n_ent
        if rel_slots and n_ent >= 2:
            ent_ids = list(range(min(64, n_ent)))
            # Fit emergent Yoneda domain/range types first from trained operator-response profiles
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
                # Filter out-of-type category mistakes using emergent Yoneda domain/range gates
                valid_type = ~oot_mask[k, : len(ent_ids), : len(ent_ids)]
                slates[k] = raw_sl & valid_type

            pm_np = pos_mask.numpy()[:, : len(ent_ids), : len(ent_ids)]
            nm_np = neg_mask.numpy()[:, : len(ent_ids), : len(ent_ids)]

            # 1. Converse / Inverse & Symmetry (rho_inv)
            for i, k1 in enumerate(rel_slots):
                a1 = slates[k1]
                cnt1 = int(a1.sum())
                if cnt1 < self.n_min_support:
                    continue
                for k2 in rel_slots[i:]:
                    a2 = slates[k2]
                    cnt2 = int(a2.sum())
                    if cnt2 < self.n_min_support:
                        continue
                    a2t = a2.T
                    inter = int((a1 & a2t).sum())
                    union = int((a1 | a2t).sum())
                    agree = inter / max(1, union)
                    # Exclude trivial diagonal for symmetry check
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
                        # Require BOTH strong slate reversal agreement AND non-opposing operator transpose alignment
                        # (or very high slate agreement >= 0.90 when trained independently before coupling)
                        if inter >= self.n_min_support and (
                            (agree >= self.inv_agreement and op_cos >= self.inv_op_cos_min)
                            or agree >= 0.90
                        ):
                            pair = (k1, k2)
                            self.inverse_pairs.add(pair)
                            self.meta_rules.add_inverse(k1, k2, core=None)
                            self.discovered.append(DiscoveredMetaRelation("inverse", pair, inter, agree))

            # 2. Subsumption & Equivalence (rho_sub)
            directed_subs: set[tuple[int, int]] = set()
            for k1 in rel_slots:
                a1 = slates[k1]
                c1 = int(a1.sum())
                if c1 < self.n_min_support:
                    continue
                for k2 in rel_slots:
                    if k1 == k2:
                        continue
                    a2 = slates[k2]
                    overlap = int((a1 & a2).sum())
                    prec = overlap / max(1, c1)
                    if overlap >= self.n_min_support and prec >= self.sub_precision:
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

            # 3. Compositional & Transitive Meta-Relations (rho_comp, bit-packed m x m!)
            for k1 in rel_slots:
                a1 = slates[k1]
                if int(a1.sum()) < 1:
                    continue
                for k2 in rel_slots:
                    a2 = slates[k2]
                    if int(a2.sum()) < 1:
                        continue
                    comp = _bit_compose(a1, a2)
                    # Remove self-loops (u, u) to prevent inverse pairs (r ; r^-1) from inducing false laws
                    np.fill_diagonal(comp, False)
                    c_cnt = int(comp.sum())
                    if c_cnt < self.n_min_support:
                        continue
                    for k3 in rel_slots:
                        a3 = slates[k3]
                        # Evaluate precision on pairs where k3 is known (positive or explicit negative) or slate-scored
                        hits = int((comp & a3).sum())
                        explicit_contra = int((comp & nm_np[k3]).sum())
                        # Check both slate precision and zero/minimal explicit contradictions
                        prec = hits / max(1, c_cnt)
                        known_tot = hits + explicit_contra
                        known_prec = hits / max(1, known_tot)
                        if hits >= self.n_min_support and prec >= self.comp_precision and known_prec >= 0.90:
                            if k1 == k2 == k3:
                                self.transitive_slots.add(k1)
                                self.meta_rules.add_transitive(k1)
                                self.discovered.append(DiscoveredMetaRelation("transitive", (k1,), hits, prec))
                            else:
                                self.compositions.setdefault((k1, k2), set()).add(k3)
                                self.meta_rules.add_composition(k3, k1, k2)
                                self.discovered.append(DiscoveredMetaRelation("composition", (k1, k2, k3), hits, prec))

            # Note: Emergent Yoneda types were already fit above from trained operator-response profiles.

        # ------------------------------------------------------------------
        # Part B: Action-Operator Inverse & Antipode Discovery (rho_inv)
        # ------------------------------------------------------------------
        # 1. Empirical antipodal continuous displacement sum ||delta_k1 + delta_k2||_2 ~ 0
        trans_slots = [sid for sid in act_slots if substrate.slots[sid].effect_kind == "translation"]
        for i, k1 in enumerate(trans_slots):
            s1 = substrate.slots[k1]
            d1 = s1.theta_mean
            n1 = float(np.linalg.norm(d1))
            if n1 < 0.2:
                continue
            for k2 in trans_slots[i + 1 :]:
                s2 = substrate.slots[k2]
                if s1.fiber_id != s2.fiber_id:
                    continue
                d2 = s2.theta_mean
                n2 = float(np.linalg.norm(d2))
                if n2 < 0.2:
                    continue
                sum_norm = float(np.linalg.norm(d1 + d2))
                rel_err = sum_norm / max(1e-6, 0.5 * (n1 + n2))
                if rel_err <= self.delta_antipode_tol:
                    pair = (k1, k2)
                    if pair not in self.inverse_pairs:
                        self.inverse_pairs.add(pair)
                        self.discovered.append(
                            DiscoveredMetaRelation("inverse", pair, min(s1.n_pos, s2.n_pos), 1.0 - rel_err)
                        )

        # 2. Empirical action-reversal pairs (e.g. turn_left <-> turn_right, pickup <-> drop)
        for (k1, k2), rev_cnt in sorted(self._action_reversal_counts.items()):
            if rev_cnt >= self.n_min_support and (k1, k2) not in self.inverse_pairs:
                self.inverse_pairs.add((k1, k2))
                self.discovered.append(DiscoveredMetaRelation("inverse", (k1, k2), rev_cnt, 1.0))

        # 3. Structural inverse check (e.g. add_rels == other.del_rels and pres_del == other.pres_add)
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
                            DiscoveredMetaRelation("inverse", pair, min(s1.n_pos, s2.n_pos), 1.0)
                        )

        # 4. Gate-1 MDL / net-utility action macro promotion (prevents Minton blowup)
        self.macros.clear()
        for (k1, k2), cnt in sorted(self._action_bigram_counts.items(), key=lambda kv: -kv[1]):
            if k1 == k2 or (min(k1, k2), max(k1, k2)) in self.inverse_pairs:
                continue
            # MDL savings: saves 1 decision step per reuse minus overhead cost (4 units)
            mdl_gain = float(cnt) - 4.0
            if mdl_gain > 0.0 and len(self.macros) < 8:
                self.macros.append((k1, k2, mdl_gain))
                self.discovered.append(DiscoveredMetaRelation("macro", (k1, k2), cnt, min(1.0, mdl_gain / 8.0)))

        return list(self.discovered)

    def saturate_episode_slate(
        self,
        raw_edges: list[tuple[int, int, int]],
        substrate: OperatorSubstrate,
        *,
        max_rounds: int = 8,
    ) -> tuple[dict[int, int], dict[int, np.ndarray]]:
        """Run Horn + discovered meta-relation saturation over an episode graph.

        Routes relation slots strictly through `substrate.rel_canon_to_slot` and
        discovered `self.meta_rules` (so `no_meta_relation_discovery` and
        `untrained_random_weights_core` perform zero multi-hop closure!).
        """
        ents = sorted({e for s, _r, d in raw_edges for e in (s, d)})
        e2i = {e: i for i, e in enumerate(ents)}
        m = len(ents)
        mats: dict[int, np.ndarray] = {}
        for cr, sid in substrate.rel_canon_to_slot.items():
            mats[sid] = np.zeros((m, m), dtype=bool)
        for s, raw_r, d in raw_edges:
            cr = substrate.rel_to_canon.get(int(raw_r))
            if cr is None or cr not in substrate.rel_canon_to_slot:
                continue
            sid = substrate.rel_canon_to_slot[cr]
            if sid not in mats:
                mats[sid] = np.zeros((m, m), dtype=bool)
            mats[sid][e2i[s], e2i[d]] = True

        if not self.enabled or substrate.config.freeze_weights or not self.meta_rules.rules:
            return e2i, mats

        saturated = self.meta_rules.saturate_matrices(mats, max_rounds=max_rounds)
        return e2i, saturated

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
            "transitive_slots": sorted(self.transitive_slots),
            "macros": [[a, b, g] for a, b, g in self.macros],
        }

    def load_meta_dict(self, data: dict[str, Any]) -> None:
        self.meta_rules = FactLevelMetaRuleEngine()
        self.inverse_pairs = {(int(a), int(b)) for a, b in data.get("inverse_pairs", [])}
        self.symmetric_slots = {int(x) for x in data.get("symmetric_slots", [])}
        self.subsumptions = {(int(a), int(b)) for a, b in data.get("subsumptions", [])}
        self.compositions = {(int(k1), int(k2)): {int(x) for x in vs} for k1, k2, vs in data.get("compositions", [])}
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
