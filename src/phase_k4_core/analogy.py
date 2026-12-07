"""Temporary-to-permanent entity analogy and permanent entity concept bank (design §2.1, §2.2).

Strict language-independence: fixed-rank numeric arrays only, zero semantic strings, zero lambdas or closures.
Permanent state (EntityConceptBank, < 24 KiB in PI07) stores canonical entity codes e*_r in RelCore's shared
basis space, behavioral response signatures beta*_r in [0, 1]^8, and pairwise role-coupling strengths C*_{r1, r2}.
Temporary state (TempEntityAnalogy, 0 PI07 bytes) holds the unconfirmed posterior Phi_tilde_E[p, r], confirmation
gate gamma_p, empirical interaction counts, and contradiction counts S_{p, r}.
"""

from __future__ import annotations

import numpy as np

from .relcore import D, snorm
from .state import PAIR_CAP, PROTO_CAP, SCOPE_CAP

R_CAP = 32  # permanent entity concept slots
F_BETA = 8  # behavioral response features
(B_BLOCKS, B_MOVES, B_ACQ, B_DROP, B_MUT, B_V1, B_V2, B_TERM) = range(F_BETA)
C_CARRY_UNLOCK, C_SET_ENABLE, C_COUPLED_SIDE = 0, 1, 2
PI0_C = 0.05  # K.4 §2.4.1 Beta-Binomial coupling prior mean numerator (C_hat = (C_k + PI0_C) / (C_n + 1))

Z_VIS_SCALE = float(np.sqrt(float(D)))  # sqrt(D) z-score against N(0, 1/D) null on S^{D-1}
L_NULL = 1.65  # calibrated null threshold (allows 1-of-4 recombinant transfer while rejecting unrelated clutter)
ALPHA_CONTRA = 6.0  # deterministic behavioral contradiction penalty (design §2.1: e^-6 < 0.0025)
BF_CONFIRM = 2.50
TAU_NOVEL = 0.20
MIN_OBS_NOVEL = 1.0  # is_rare_active already requires one positive interaction feature
F_ACTIVE = np.array([B_ACQ, B_DROP, B_MUT, B_V1, B_V2], dtype=np.int64)  # interaction-concept features
W_AFF = np.array([0.8, 1.0, 0.8], dtype=np.float64)  # weights for [rare_vs_struct, cut_barrier, arity2_partner]
# Null base-rate probabilities per behavioral feature (blocking is common; causal affordances are rare), equal to the
# sparse bank prior P_PRIOR_FEAT so one clean verified causal hit reaches ln(0.999 / 0.05) = 3.0 >= BF_CONFIRM
P_NULL_FEAT = np.array([0.50, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
LOG_P_NULL = np.log(P_NULL_FEAT)
LOG_1M_P_NULL = np.log(1.0 - P_NULL_FEAT)
# Sparse Beta prior for EntityConceptBank.beta_hat(): unobserved causal features start at 0.05 instead of 0.50
P_PRIOR_FEAT = np.array([0.50, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)


class EntityConceptBank:
    """Permanent entity concept bank persisted in PI07 (K.4: Beta-Binomial coupling counts C_k / C_n)."""

    def __init__(self) -> None:
        self.e_star = np.zeros((R_CAP, D), dtype=np.float32)
        self.beta_k = np.zeros((R_CAP, F_BETA), dtype=np.float32)
        self.beta_n = np.zeros((R_CAP, F_BETA), dtype=np.float32)
        self.C_k = np.zeros((R_CAP, R_CAP, 3), dtype=np.float32)  # coupling successes
        self.C_n = np.zeros((R_CAP, R_CAP, 3), dtype=np.float32)  # coupling trials
        self.n_concepts = np.zeros(1, dtype=np.int64)
        self.proto_conf = np.zeros((SCOPE_CAP, PROTO_CAP), dtype=np.uint8)
        self.proto_concept = np.full((SCOPE_CAP, PROTO_CAP), -1, dtype=np.int32)
        self.concept_pairs = np.zeros((R_CAP, PAIR_CAP), dtype=np.int64)
        self.has_pairs = np.zeros(R_CAP, dtype=np.uint8)

    def count(self) -> int:
        return int(self.n_concepts[0])

    def beta_hat(self) -> np.ndarray:
        """Smoothed behavioral probabilities [R, F_BETA] in (0, 1)."""
        r = self.count()
        if r == 0:
            return np.zeros((0, F_BETA), dtype=np.float64)
        k = self.beta_k[:r].astype(np.float64)
        n = self.beta_n[:r].astype(np.float64)
        return np.clip((k + P_PRIOR_FEAT[None, :]) / (n + 1.0), 1e-3, 1.0 - 1e-3)

    def register_concept(self, e_code: np.ndarray, k_obs: np.ndarray, n_obs: np.ndarray,
                         pairs: np.ndarray | None = None) -> int:
        """Allocate a new permanent entity concept slot if capacity remains."""
        r = self.count()
        if r >= R_CAP:
            return -1
        e_u = snorm(np.asarray(e_code, dtype=np.float64).reshape(1, D))[0][0]
        self.e_star[r] = e_u.astype(np.float32)
        self.beta_k[r] = np.asarray(k_obs, dtype=np.float32)
        self.beta_n[r] = np.asarray(n_obs, dtype=np.float32)
        if pairs is not None:
            self.concept_pairs[r] = np.asarray(pairs, dtype=np.int64).reshape(PAIR_CAP)
            self.has_pairs[r] = np.uint8(1)
        self.n_concepts[0] = r + 1
        return r

    def anchor_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (pairs[M, PAIR_CAP], targets_e[M, D]) for previously consolidated concepts to anchor W_e."""
        n = self.count()
        if n == 0:
            return np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, D), dtype=np.float64)
        idx = np.flatnonzero(self.has_pairs[:n] > 0)
        if idx.size == 0:
            return np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, D), dtype=np.float64)
        return self.concept_pairs[idx].copy(), self.e_star[idx].astype(np.float64)

    def update_concept(self, r: int, e_code: np.ndarray, k_obs: np.ndarray, n_obs: np.ndarray,
                       update_e: bool = False) -> None:
        if r < 0 or r >= self.count():
            return
        self.beta_k[r] += np.asarray(k_obs, dtype=np.float32)
        self.beta_n[r] += np.asarray(n_obs, dtype=np.float32)
        if update_e:
            cur = self.e_star[r].astype(np.float64)
            nxt = snorm((0.85 * cur + 0.15 * np.asarray(e_code, dtype=np.float64)).reshape(1, D))[0][0]
            self.e_star[r] = nxt.astype(np.float32)

    def record_coupling(self, r1: int, r2: int, channel: int, success: int = 1) -> None:
        """One Beta-Binomial trial of channel `channel` between concepts r1 and r2 (C_n += 1, C_k += success)."""
        n = self.count()
        if 0 <= r1 < n and 0 <= r2 < n and 0 <= channel < 3:
            self.C_n[r1, r2, channel] = np.float32(float(self.C_n[r1, r2, channel]) + 1.0)
            self.C_k[r1, r2, channel] = np.float32(float(self.C_k[r1, r2, channel]) + float(int(success) != 0))

    def c_hat(self, channel: int) -> np.ndarray:
        """Posterior-mean coupling (C_k + PI0_C) / (C_n + 1) over [R, R] concepts, in (0, 1)."""
        r = self.count()
        k = self.C_k[:r, :r, channel].astype(np.float64)
        n = self.C_n[:r, :r, channel].astype(np.float64)
        return (k + PI0_C) / (n + 1.0)

    def best_concept_by_embedding(self, e_code: np.ndarray) -> tuple[int, float, float]:
        """Return (best_r, best_cos, margin_vs_second) using canonical e*_r directly."""
        n = self.count()
        if n == 0:
            return -1, 0.0, 0.0
        e_u = snorm(np.asarray(e_code, dtype=np.float64).reshape(1, D))[0][0]
        sims = self.e_star[:n].astype(np.float64) @ e_u
        best = int(np.argmax(sims))
        bval = float(sims[best])
        if n == 1:
            return best, bval, bval
        tmp = sims.copy()
        tmp[best] = -1e9
        second = float(np.max(tmp))
        return best, bval, bval - second

    def arrays(self) -> list[np.ndarray]:
        return [self.e_star, self.beta_k, self.beta_n, self.C_k, self.C_n, self.n_concepts,
                self.proto_conf, self.proto_concept, self.concept_pairs, self.has_pairs]

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src


def _scene_affordance_score(scene_aff: np.ndarray, beta_hat: np.ndarray) -> np.ndarray:
    """Compare observable pre-interaction structure [P, 3] against concept signatures beta_hat [R, F_BETA].

    scene_aff[:, 0]: 1 if rare/active entity, 0 if abundant boundary structure;
    scene_aff[:, 1]: 1 if on a spatial cut, 0 otherwise, -1 if unobserved;
    scene_aff[:, 2]: 1 if named arity-2 partner.
    """
    p_n = scene_aff.shape[0]
    r_n = beta_hat.shape[0]
    if p_n == 0 or r_n == 0:
        return np.zeros((p_n, r_n), dtype=np.float64)
    # concept-side structural expectations from beta_hat
    c_active = np.maximum(beta_hat[:, B_ACQ], np.maximum(beta_hat[:, B_MUT], np.maximum(beta_hat[:, B_MOVES], beta_hat[:, B_V2])))
    c_barrier = beta_hat[:, B_BLOCKS] * beta_hat[:, B_MUT]
    c_partner = np.maximum(beta_hat[:, B_MUT], np.maximum(beta_hat[:, B_V2], beta_hat[:, B_ACQ]))
    # Rarity only penalizes abundant wall/floor structure (<= 0), never grants positive log-odds to inert clutter
    s0 = -np.abs(scene_aff[:, 0:1] - c_active[None, :])
    s1 = np.where(scene_aff[:, 1:2] >= 0.0,
                  scene_aff[:, 1:2] * c_barrier[None, :] - (1.0 - scene_aff[:, 1:2]) * 0.25 * c_barrier[None, :], 0.0)
    s2 = scene_aff[:, 2:3] * c_partner[None, :]
    return W_AFF[0] * s0 + W_AFF[1] * s1 + W_AFF[2] * s2


class TempEntityAnalogy:
    """Transient STM posterior Phi_tilde_E[p, r] (0 PI07 bytes). Never mutates EntityConceptBank mid-episode."""

    def __init__(self) -> None:
        self.scope = -1
        self.n_protos = 0
        self.gamma = np.zeros(PROTO_CAP, dtype=np.float64)
        self.k_obs = np.zeros((PROTO_CAP, F_BETA), dtype=np.float64)
        self.n_obs = np.zeros((PROTO_CAP, F_BETA), dtype=np.float64)
        self.S_contra = np.zeros((PROTO_CAP, R_CAP), dtype=np.float64)
        self.S_pair_contra = np.zeros((PROTO_CAP, PROTO_CAP), dtype=np.float32)
        self.n_ana_hits = 0.0
        self.n_ana_contradictions = 0.0
        self.scope_trials = 0.0
        self.scope_inconsistent = 0.0
        self.vis_prior = np.zeros((PROTO_CAP, R_CAP), dtype=np.float64)
        self.phi_post = np.zeros((PROTO_CAP, R_CAP), dtype=np.float64)
        self.e_raw = np.zeros((PROTO_CAP, D), dtype=np.float64)
        self.e_eff = np.zeros((PROTO_CAP, D), dtype=np.float64)
        self.scene_aff = np.zeros((PROTO_CAP, 3), dtype=np.float64)
        self.scene_aff[:, 1] = -1.0
        self.enabled = 1

    def scratch_bytes(self) -> int:
        """Exact byte count of every transient array owned by TempEntityAnalogy."""
        return int(sum(x.nbytes for x in (
            self.gamma, self.k_obs, self.n_obs, self.S_contra, self.S_pair_contra,
            self.vis_prior, self.phi_post, self.e_raw, self.e_eff, self.scene_aff)))

    def reset(self, scope: int = -1) -> None:
        self.scope = int(scope)
        self.n_protos = 0
        self.gamma[...] = 0.0
        self.k_obs[...] = 0.0
        self.n_obs[...] = 0.0
        self.S_contra[...] = 0.0
        self.S_pair_contra[...] = 0.0
        self.n_ana_hits = 0.0
        self.n_ana_contradictions = 0.0
        self.scope_trials = 0.0
        self.scope_inconsistent = 0.0
        self.vis_prior[...] = 0.0
        self.phi_post[...] = 0.0
        self.e_raw[...] = 0.0
        self.e_eff[...] = 0.0
        self.scene_aff[...] = 0.0
        self.scene_aff[:, 1] = -1.0

    def sync_protos(self, scope: int, bank: EntityConceptBank, core, proto_pairs: np.ndarray, n_protos: int,
                    scene_aff: np.ndarray, use_analogy: int) -> None:
        """Refresh visual priors and effective embeddings for prototypes 0..n_protos-1."""
        self.enabled = int(use_analogy)
        n_p = min(int(n_protos), PROTO_CAP)
        if scope != self.scope:
            self.reset(scope)
        self.n_protos = n_p
        if n_p == 0:
            return
        self.e_raw[:n_p] = core.embed_pairs(proto_pairs[:n_p])
        # Episode-level scene affordances only accumulate (a door that unlocks stays a rare cut barrier for this
        # episode's consolidation); reset() clears them at episode start
        self.scene_aff[:n_p] = np.maximum(self.scene_aff[:n_p], scene_aff[:n_p])
        r_n = bank.count()
        if r_n == 0 or not self.enabled:
            self.gamma[:n_p] = 0.0
            self.phi_post[:n_p, :] = 0.0
            self.e_eff[:n_p] = self.e_raw[:n_p]
            return
        e_star = bank.e_star[:r_n].astype(np.float64)
        vis = core.analogy_vis_scores(self.e_raw[:n_p], e_star)
        aff = _scene_affordance_score(self.scene_aff[:n_p], bank.beta_hat())
        self.vis_prior[:n_p, :r_n] = Z_VIS_SCALE * vis + aff
        for p in range(n_p):
            conf = int(bank.proto_conf[scope, p]) if 0 <= scope < SCOPE_CAP else 0
            self.gamma[p] = 0.0 if conf else 1.0
            self.recompute_proto(p, bank)

    def set_scope_noise(self, n_inconsistent: float, n_trials: float) -> None:
        """Update empirical scope transition noise statistics from observed cz/kin counts."""
        self.scope_inconsistent = max(float(n_inconsistent), 0.0)
        self.scope_trials = max(float(n_trials), 0.0)

    def scope_noise(self) -> float:
        """Empirical scope transition noise eps_s = (1 + n_inconsistent) / (2 + n_trials) (1e-3 prior before trials)."""
        if self.scope_trials <= 0.0:
            return 1e-3
        return float(np.clip((1.0 + self.scope_inconsistent) / (2.0 + self.scope_trials), 1e-4, 0.49))

    def _chan_beta(self, bank: EntityConceptBank) -> np.ndarray:
        """Noise-calibrated Bernoulli likelihoods (1 - eps_s) * beta_emp + eps_s * (1 - beta_emp)."""
        r = bank.count()
        if r == 0:
            return np.zeros((0, F_BETA), dtype=np.float64)
        bk = bank.beta_k[:r].astype(np.float64)
        bn = bank.beta_n[:r].astype(np.float64)
        eps = self.scope_noise()
        emp = np.where(bn >= 1.0, bk / np.maximum(bn, 1.0), P_PRIOR_FEAT[None, :])
        return np.clip((1.0 - eps) * emp + eps * (1.0 - emp), 1e-4, 1.0 - 1e-4)

    def scope_trust(self) -> float:
        """Learned scope analogy trust tau_ana in (0, 1] scaled by confirmed hits vs contradictions."""
        return (self.n_ana_hits + 3.0) / (self.n_ana_hits + self.n_ana_contradictions + 3.0)

    def observe_pair_contradiction(self, p1: int, p2: int, penalize_scope: bool = True) -> None:
        """Record a failed/hazardous carry/enable pair (p1, p2), zeroing coupling_score(p1, p2) in 1 try."""
        if 0 <= p1 < PROTO_CAP and 0 <= p2 < PROTO_CAP:
            if penalize_scope and self.S_pair_contra[p1, p2] == 0.0:
                self.n_ana_contradictions += 1.0
            self.S_pair_contra[p1, p2] += 1.0

    def _miss(self, p: int, bank: EntityConceptBank, r_n: int) -> np.ndarray:
        """Per concept: how many positive features prototype p has shown that the concept never exhibited."""
        return ((self.k_obs[p, 1:][None, :] >= 1.0) & (bank.beta_k[:r_n, 1:] <= 0.0)).sum(axis=1).astype(np.float64)

    def recompute_proto(self, p: int, bank: EntityConceptBank) -> None:
        """Update posterior Phi_tilde_E[p, :R] and effective embedding e_tilde_p via calibrated Bernoulli Bayes."""
        if p < 0 or p >= PROTO_CAP:
            return
        r_n = bank.count()
        if r_n == 0 or not self.enabled or self.gamma[p] <= 0.0:
            self.phi_post[p, :] = 0.0
            self.e_eff[p] = self.e_raw[p]
            return
        pb = self._chan_beta(bank)  # [R, F_BETA]
        log_pb = np.log(pb)
        log_1mpb = np.log(1.0 - pb)
        kp = self.k_obs[p]
        np_ = self.n_obs[p]
        ll_beh = ((kp[None, :] * log_pb + (np_ - kp)[None, :] * log_1mpb).sum(axis=1)
                  - ALPHA_CONTRA * self.S_contra[p, :r_n] - ALPHA_CONTRA * self._miss(p, bank, r_n))
        logits = self.scope_trust() * self.vis_prior[p, :r_n] + ll_beh
        # No within-scope explaining-away: several prototypes in one scope may instantiate the same concept
        # (two distinct keys, switches, or doors), so confirming one never suppresses recognition of another.
        # null threshold normalised by the concept count (uniform concept prior); the null-feature likelihood stays in
        # log_bf only (here it cancels the behaviour evidence of unobserved concept features)
        l_null = L_NULL + float(np.log(max(r_n, 1)))
        mx = max(float(np.max(logits)), l_null)
        ex = np.exp(np.clip(logits - mx, -60.0, 0.0))
        ex_null = float(np.exp(np.clip(l_null - mx, -60.0, 0.0)))
        denom = float(ex.sum()) + ex_null
        post = ex / max(denom, 1e-12)
        self.phi_post[p, :r_n] = post
        if r_n < R_CAP:
            self.phi_post[p, r_n:] = 0.0
        mix = (1.0 - self.gamma[p]) * self.e_raw[p] + self.gamma[p] * (post @ bank.e_star[:r_n].astype(np.float64))
        self.e_eff[p] = snorm(mix.reshape(1, D))[0][0]

    def observe_behavior(self, p: int, feat_idx: int, outcome: int, bank: EntityConceptBank,
                         strict_contra: bool = True) -> None:
        """Update behavioral counts and recompute calibrated Bernoulli posterior for prototype p."""
        if p < 0 or p >= PROTO_CAP or feat_idx < 0 or feat_idx >= F_BETA:
            return
        r_n = bank.count()
        trust_changed = False
        if r_n > 0 and self.enabled and self.gamma[p] > 0.0 and self.n_obs[p, feat_idx] == 0.0:
            bh_pre = bank.beta_hat()
            pred = float(self.phi_post[p, :r_n] @ bh_pre[:, feat_idx])
            if pred >= 0.45:
                if outcome:
                    self.n_ana_hits += 1.0
                    trust_changed = True
                elif feat_idx != B_V1:
                    self.n_ana_contradictions += 1.0
                    trust_changed = True
        if strict_contra and r_n > 0:
            bh_c = bank.beta_hat()
            if outcome == 0:
                contra_m = bh_c[:, feat_idx] >= 0.70
                self.S_contra[p, :r_n] += contra_m.astype(np.float64)
            else:
                contra_m = (bh_c[:, feat_idx] <= 0.15) & (bank.beta_n[:r_n, feat_idx] >= 1.0)
                self.S_contra[p, :r_n] += contra_m.astype(np.float64)
        first_pos_causal = (feat_idx >= 1 and outcome == 1 and self.k_obs[p, feat_idx] == 0.0)
        self.n_obs[p, feat_idx] += 1.0
        if outcome:
            self.k_obs[p, feat_idx] += 1.0
        if trust_changed or first_pos_causal:
            for q in range(self.n_protos):
                if self.gamma[q] > 0.0:
                    self.recompute_proto(q, bank)
        else:
            self.recompute_proto(p, bank)

    def observe_contradiction(self, p: int, bank: EntityConceptBank, feat_idx: int) -> None:
        """Record a negative outcome on feat_idx so calibrated Bernoulli likelihood suppresses mismatching concepts."""
        self.observe_behavior(p, feat_idx, 0, bank, strict_contra=False)

    def expected_beta(self, p: int, bank: EntityConceptBank) -> np.ndarray:
        """Predicted behavioral response vector [F_BETA] under Phi_tilde_E[p]."""
        out = np.zeros(F_BETA, dtype=np.float64)
        if p < 0 or p >= PROTO_CAP:
            return out
        r_n = bank.count()
        if r_n > 0 and self.enabled and self.gamma[p] > 0.0:
            out = self.phi_post[p, :r_n] @ bank.beta_hat()
        else:
            c = int(bank.proto_concept[self.scope, p]) if 0 <= self.scope < SCOPE_CAP else -1
            if 0 <= c < r_n:
                out = bank.beta_hat()[c]
        # Blend in any direct empirical observations for this prototype
        obs_m = self.n_obs[p] > 0.0
        if bool(obs_m.any()):
            emp = np.where(obs_m, self.k_obs[p] / np.maximum(self.n_obs[p], 1.0), out)
            out = np.where(obs_m, emp, out)
        return out

    def uncertainty(self, p: int, bank: EntityConceptBank) -> float:
        """Posterior entropy of Phi_tilde_E[p] (higher -> better target for a 1-step disambiguation probe)."""
        r_n = bank.count()
        if p < 0 or p >= PROTO_CAP or r_n == 0 or not self.enabled or self.gamma[p] <= 0.0:
            return 0.0
        post = self.phi_post[p, :r_n]
        p_null = max(1.0 - float(post.sum()), 1e-12)
        h = -p_null * float(np.log(p_null))
        nz = post[post > 1e-12]
        if nz.size:
            h -= float((nz * np.log(nz)).sum())
        return h

    def log_bf(self, p: int, bank: EntityConceptBank) -> tuple[int, float]:
        """Return (best_r, log Bayes factor of best_r vs null/second-best) from behavioral evidence."""
        r_n = bank.count()
        if p < 0 or p >= PROTO_CAP or r_n == 0:
            return -1, -1e9
        tot_n = float(self.n_obs[p].sum())
        if tot_n < 1.0 or float(self.k_obs[p, 1:].sum()) < 1.0:
            return -1, -1e9  # passive blocking contact alone never confirms a prototype into a concept
        pb = self._chan_beta(bank)
        kp = self.k_obs[p]
        np_ = self.n_obs[p]
        ll_beh = ((kp[None, :] * np.log(pb) + (np_ - kp)[None, :] * np.log(1.0 - pb)).sum(axis=1)
                  - ALPHA_CONTRA * self.S_contra[p, :r_n] - ALPHA_CONTRA * self._miss(p, bank, r_n))
        # Null model predicts feature base-rate P_NULL_FEAT on every observed feature
        ll_null = float((kp * np.log(P_NULL_FEAT) + (np_ - kp) * np.log(1.0 - P_NULL_FEAT)).sum())
        scores = self.vis_prior[p, :r_n] + ll_beh
        best = int(np.argmax(scores))
        if float(self.S_contra[p, best]) > 0.0:
            return best, -1e9
        bf_null = float(ll_beh[best] - ll_null)
        if r_n > 1:
            tmp = ll_beh.copy()
            tmp[best] = -1e9
            bf_comp = float(ll_beh[best] - float(np.max(tmp)))
            # Require >= BF_CONFIRM (2.50) vs null and >= 0.5 * BF_CONFIRM (1.25) vs competing concepts
            return best, min(bf_null, 2.0 * bf_comp)
        return best, bf_null

    def concept_dist(self, p: int, bank: EntityConceptBank) -> np.ndarray:
        """Return concept weight vector [R] for prototype p (temporary posterior or confirmed one-hot)."""
        r_n = bank.count()
        if r_n == 0 or p < 0 or p >= PROTO_CAP:
            return np.zeros(r_n, dtype=np.float64)
        if self.enabled and self.gamma[p] > 0.0:
            return self.phi_post[p, :r_n].copy()
        c = int(bank.proto_concept[self.scope, p]) if 0 <= self.scope < SCOPE_CAP else -1
        out = np.zeros(r_n, dtype=np.float64)
        if 0 <= c < r_n:
            out[c] = 1.0
        return out

    def coupling_score(self, p1: int, p2: int, channel: int, bank: EntityConceptBank,
                       cond_mut: bool = False) -> float:
        """Expected role coupling under the concept distributions of (p1, p2): the Beta-Binomial mean C_hat for
        C_CARRY_UNLOCK, the observed-success indicator (C_k > 0) for the other channels."""
        r_n = bank.count()
        if r_n == 0 or channel < 0 or channel >= 3:
            return 0.0
        if channel != C_COUPLED_SIDE and 0 <= p1 < PROTO_CAP and 0 <= p2 < PROTO_CAP and self.S_pair_contra[p1, p2] > 0.0:
            return 0.0
        d1 = self.concept_dist(p1, bank)
        d2 = self.concept_dist(p2, bank)
        if not bool(d1.any()) or not bool(d2.any()):
            return 0.0
        if cond_mut:
            w_mut = d2 * bank.beta_hat()[:, B_MUT]
            w_sum = float(w_mut.sum())
            if w_sum > 1e-6:
                d2 = w_mut / w_sum
        if channel == C_CARRY_UNLOCK:
            cm = bank.c_hat(channel)
        else:
            cm = (bank.C_k[:r_n, :r_n, channel].astype(np.float64) > 0.0).astype(np.float64)
        return float(d1 @ cm @ d2)

    def needs_channel(self, p2: int, channel: int, bank: EntityConceptBank) -> float:
        """Conditional probability that mutable prototype p2 requires a partner on `channel` (e.g., C_CARRY_UNLOCK)."""
        r_n = bank.count()
        if r_n == 0 or channel < 0 or channel >= 3:
            return 0.0
        d2 = self.concept_dist(p2, bank)
        if not bool(d2.any()):
            return 0.0
        req = (bank.C_k[:r_n, :r_n, channel] > 0.0).any(axis=0).astype(np.float64)
        w_mut = d2 * bank.beta_hat()[:, B_MUT]
        w_sum = float(w_mut.sum())
        if w_sum > 1e-6:
            return float((req @ w_mut) / w_sum)
        return float(req @ d2)

    def consolidation_candidates(self, scope: int, bank: EntityConceptBank) -> tuple[list[tuple[int, int]], list[int]]:
        """Identify (proto, concept) pairs ready for permanent consolidation and novel protos for new concepts."""
        confirm: list[tuple[int, int]] = []
        novel: list[int] = []
        if scope < 0 or scope >= SCOPE_CAP:
            return confirm, novel
        r_n = bank.count()
        bh = bank.beta_hat() if r_n > 0 else np.zeros((0, F_BETA), dtype=np.float64)
        for p in range(self.n_protos):
            if int(bank.proto_conf[scope, p]):
                continue
            tot_n = float(self.n_obs[p].sum())
            if tot_n < 1.0:
                continue
            is_rare_active = (float(self.scene_aff[p, 0]) > 0.5
                              and float(self.k_obs[p, 1:].sum()) >= 1.0
                              and float(self.S_pair_contra[p].sum()) == 0.0)
            min_obs = MIN_OBS_NOVEL
            if r_n > 0:
                best_r, bf = self.log_bf(p, bank)
                if (best_r >= 0 and bf >= BF_CONFIRM and float(self.S_contra[p, best_r]) == 0.0
                        and float(self.S_pair_contra[p].sum()) == 0.0):
                    confirm.append((p, best_r))
                    continue
                if tot_n >= min_obs and is_rare_active:
                    if self.enabled:
                        # Probability conservation: only mint a novel concept when unexplained null mass > 0.80
                        # (ambiguous mass split across existing concepts stays in temporary memory until disambiguated)
                        p_null = max(1.0 - float(self.phi_post[p, :r_n].sum()), 0.0)
                        if p_null > 0.80:
                            novel.append(p)
                    else:
                        obs_m = self.n_obs[p] > 0.0
                        emp = np.where(obs_m, self.k_obs[p] / np.maximum(self.n_obs[p], 1.0), 0.0)
                        diffs = np.where(obs_m[None, :], np.abs(emp[None, :] - bh), 0.0).max(axis=1)
                        if float(np.min(diffs)) > 0.45:
                            novel.append(p)
            else:
                if tot_n >= min_obs and is_rare_active:
                    novel.append(p)
        return confirm, novel
