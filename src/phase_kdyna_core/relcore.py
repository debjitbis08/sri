"""Pillar 1: CalibratedRelMatrixCore with ONE live shared basis B, plus a parameter-matched MLP.

backend 0 (CalibratedRelMatrixCore), d = 32, H = 8, K = 2, one basis tensor self.B [H, d, d] used by
  Role A  V1 carry-guard scoring of entity pairs (carried c, partner p): logit = e_c^T M_v1(B) e_p + b_v1, and
  Prompt  ordered target / anchor bilinear goal scoring (K.3, prompt.py supplies the ordered spans):
          S(p, i) = q_tgt^T M_int(B) e(i) + rho_tot max_{j in N(i)} q_anc^T M_rel(B) e(j),
          [q_tgt; q_anc] = W_dir [u_pre; u_post],  u_span = sum_k c_span(k) g(tau_k) U[tau_k],  and
  Role A  contact effect scoring over true entity pairs (focal u, partner v) and dynamic effect slots s:
          M_{s,k}(g) = sum_h (Cf[s,k,h] . g) B_h + (Cb[s,k,h] . g) B_h^T,  g = (1, beyond_empty)
          logit_s = logsumexp_k(e_u^T M_{s,k}(g) e_v) - log K + b_s,   e = snorm(phi W_e)
  Role C  multi-hop operator propagation over the discrete states of every canonical entry e:
          h_{t+1} = snorm(M_{e,a} h_t),  M_{e,a} = sum_h c_op[e,a,h] B_h + c_op[e,a,H+h] B_h^T   (same live B),
          state codes E_c[e, :nst_e], read out against the entry's own states
backend 1 (fair_adapted_mlp_numeric): Role A  logits = W2a tanh(W1a [e_u, e_v, g] + b1a) + b2a;
          Role C  h_{t+1} = snorm(W2c^T tanh(W1c [h_t, onehot (e, a)] + b1c)); prompt scores
          w_p . tanh(W_p [q, e] + b_p) with the same token table U and W_dir; V1 w_v . tanh(W_v [e_c, e_p] + b_v) + c_v;
          total trainable parameters matched to backend 0 within +-5% (asserted at construction).
backend 2 (symbolic_tabular_planner_baseline, `TabCore` below): zero neural parameters; exact (partner attribute
          hash, beyond_empty) -> effect slot contact memory, exact (carried hash, partner hash) V1 memory and exact
          table composition of the canonical entries (the ordered tabular LLR prompt grounder lives in prompt.py).
Continual learning (both backends): empirical diagonal Fisher from squared minibatch gradients; at scope
consolidation (Schwarz et al. 2018 Eq. 6, completed square of the per-scope penalty sum)
  F_tot <- F_tot + F_scope,  theta* <- (F_tot theta* + F_scope theta) / max(F_tot + F_scope, 1e-8)   (mode 0)
  theta* <- theta, F_tot <- F_scope, no cross-scope replay                                       (mode 1, naive)
  no anchor, no replay; a surprise that changes a canonical state transition overwrites the Role C
  target and refits B to it at once, unanchored                                                   (mode 2, destructive)
with stratified cross-scope replay in mode 0 (>= 2 rows per prior scope and slot, plus the canonical Role C
transitions). Per-scope temperature calibration of Role A.
"""

from __future__ import annotations

import math

import numpy as np

from .state import A_MAX, F_HASH, F_IN, M_MAX, PAIR_CAP, SCOPE_CAP, T_CAP, Rng, hash_buckets, hash_rows, mix64

D = 32
H = 8
K = 2
G = 2  # context descriptor (bias, beyond_empty)
S_CAP = 64
HA = 64  # MLP Role A width
HC = 38  # MLP Role C width (parameter parity with backend 0)
NC = A_MAX + 1  # canonical operator columns incl. null
CE = 4  # canonical entries with Role C operators (= effects.CANON_CAP)
EPS = 1e-3
RB_CAP = 64
FAM_CAP = 2048
EWC_LAMBDA = 1.0
TAU_C = 8.0
Z_ANA_TAU = 5.0  # softmax temperature for analogy-operator cross-entropy over permanent concepts
PARAM_TOL = 0.05
HP = 6  # MLP prompt scorer width (parameter parity with backend 0)
HV = 4  # MLP V1 scorer width
PR_CAP = 64  # prompt replay episodes
NCAND = 8  # candidate referents per prompt episode
V1_CAP = 256  # V1 replay rows


def snorm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.sqrt((x * x).sum(axis=-1, keepdims=True) + EPS * EPS)
    return x / r, r


def snorm_back(e: np.ndarray, r: np.ndarray, de: np.ndarray) -> np.ndarray:
    return (de - e * (e * de).sum(axis=-1, keepdims=True)) / r


def phi_rows(pairs: np.ndarray) -> np.ndarray:
    """Hashed attribute features for a batch of pair-code rows [N, PAIR_CAP] -> [N, F_IN] (two signed buckets per
    code, state.hash_buckets)."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, PAIR_CAP)
    n = pairs.shape[0]
    out = np.zeros((n, F_IN))
    r, c = np.nonzero(pairs)
    if r.size:
        b1, s1, b2, s2 = hash_buckets(pairs[r, c])
        np.add.at(out, (r, b1), s1)
        np.add.at(out, (r, b2), s2)
    out[:, F_HASH] = 1.0
    return out


def softmax_ce(lg: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masked softmax probabilities and dL/dlogits (mean over rows)."""
    z = np.where(mask[None, :], lg, -1e30)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    g = p.copy()
    g[np.arange(y.size), y] -= 1.0
    return p, g / max(1, y.size)


def softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class RelCore:
    def __init__(self, backend: int, seed: int, ewc_mode: int, use_replay: int = 1, use_dyna_v: int = 0) -> None:
        self.backend = int(backend)
        self.ewc_mode = int(ewc_mode)
        self.use_replay = int(use_replay)
        self.use_dyna_v = int(use_dyna_v)
        g = np.random.default_rng([int(seed), 5151])
        self.W_e = g.standard_normal((F_IN, D)) / math.sqrt(F_IN)
        e0 = g.standard_normal(D)
        self.e_null = e0 / np.linalg.norm(e0)
        self.E_c = g.standard_normal((CE, M_MAX, D))
        if self.backend == 0:
            self.B = np.linalg.qr(g.standard_normal((H * D, D)))[0].reshape(H, D, D) * math.sqrt(D / H)
            self.C = 0.05 * g.standard_normal((S_CAP, K, 2 * H, G))
            self.bias = np.zeros(S_CAP)
            self.c_op = 0.3 * g.standard_normal((CE, NC, 2 * H))
        self.U = 0.1 * g.standard_normal((T_CAP, D))
        self.W_dir = np.eye(2)  # maps (c_tgt, c_anc) from PromptStats.spans (equal mixture until dir_llr decides)
        if self.backend == 0:
            self.c_int = 0.3 * g.standard_normal(2 * H)
            self.c_rel = 0.3 * g.standard_normal(2 * H)
            self.c_v1 = 0.3 * g.standard_normal(2 * H)
            self.b_v1 = np.zeros(1)
        else:
            self.W1a = g.standard_normal((2 * D + G, HA)) / math.sqrt(2 * D + G)
            self.b1a = np.zeros(HA)
            self.W2a = 0.05 * g.standard_normal((HA, S_CAP))
            self.b2a = np.zeros(S_CAP)
            self.W1c = g.standard_normal((D + CE * NC, HC)) / math.sqrt(D + NC)
            self.b1c = np.zeros(HC)
            self.W2c = g.standard_normal((HC, D)) / math.sqrt(HC)
            self.Wp = g.standard_normal((2 * D, HP)) / math.sqrt(2 * D)
            self.bp = np.zeros(HP)
            self.wp = 0.3 * g.standard_normal(HP)
            self.wpa = 0.3 * g.standard_normal(HP)
            self.Wv = g.standard_normal((2 * D, HV)) / math.sqrt(2 * D)
            self.bv = np.zeros(HV)
            self.wv = 0.3 * g.standard_normal(HV)
            self.cv = np.zeros(1)
        # Phase K-Dyna neural-relational potential V_theta and analogy bilinear operator (separate RNG stream so
        # K.3 parent weights stay bit-for-bit identical when use_dyna_v == 0)
        gd = np.random.default_rng([int(seed), 5152])
        self.w_v = np.array([0.1, 0.1, 0.1, -1.5, -0.5, 0.1], dtype=np.float64)  # [w_self, w_ent, w_blk, b_v, b_lam, w_lam]
        self.b_blk = np.zeros(1, dtype=np.float64)
        if self.backend == 0:
            self.c_ana = 0.05 * gd.standard_normal(2 * H)
            self.c_v_self = 0.1 * gd.standard_normal(2 * H)
            self.c_v_ent = 0.1 * gd.standard_normal(2 * H)
            self.c_v_blk = 0.1 * gd.standard_normal(2 * H)
        else:
            self.Wa_mlp = 0.05 * gd.standard_normal((2 * D, 1))
            self.ba_mlp = np.zeros(1)
            self.Wv_self = 0.1 * gd.standard_normal((2 * D, 1))
            self.Wv_ent = 0.1 * gd.standard_normal((2 * D, 1))
            self.Wv_blk = 0.1 * gd.standard_normal((2 * D, 1))
        n0, n1 = param_count(0, self.use_dyna_v), param_count(1, self.use_dyna_v)
        assert abs(n1 - n0) <= PARAM_TOL * n0, "backend parameter counts not matched within 5%"
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = np.zeros(1, dtype=np.int64)
        self.F_tot = [np.zeros_like(p) for p in self.params()]
        self.anchor = [p.copy() for p in self.params()]
        self.F_acc = [np.zeros_like(p) for p in self.params()]
        self.F_cnt = np.zeros(1, dtype=np.int64)
        self.temp = np.ones(SCOPE_CAP)
        self.rb_pairs = np.zeros((SCOPE_CAP, RB_CAP, 2, PAIR_CAP), dtype=np.int64)
        self.rb_g = np.zeros((SCOPE_CAP, RB_CAP, G))
        self.rb_y = np.zeros((SCOPE_CAP, RB_CAP), dtype=np.int64)
        self.rb_n = np.zeros(SCOPE_CAP, dtype=np.int64)
        self.fam = np.zeros(FAM_CAP, dtype=np.int64)
        self.n_slots = np.zeros(1, dtype=np.int64)
        # canonical Role C transitions (one table per canonical bank entry; commit columns excluded)
        self.rc_T = np.full((CE, NC, M_MAX), -1, dtype=np.int64)
        self.rc_meta = np.zeros((CE, 3), dtype=np.int64)  # (n_cols, n_states, source scope) per entry
        self.rc_meta[:, 2] = -1
        self.steps = np.zeros(1, dtype=np.int64)
        self.inference_calls = 0
        self._v_cache_step = -1
        self._v_mats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # prompt replay: tokens, span weights (pre, post, g), rho_tot, candidate pair codes, adjacency, chosen, reward
        self.pr_tok = np.zeros((PR_CAP, 12), dtype=np.int64)
        self.pr_w = np.zeros((PR_CAP, 3, 12))
        self.pr_rho = np.zeros(PR_CAP)
        self.pr_pairs = np.zeros((PR_CAP, NCAND, PAIR_CAP), dtype=np.int64)
        self.pr_adj = np.zeros((PR_CAP, NCAND, NCAND), dtype=np.uint8)
        self.pr_meta = np.zeros((PR_CAP, 3), dtype=np.int64)  # (n candidates, chosen, reward)
        self.pr_n = np.zeros(1, dtype=np.int64)
        # V1 replay: carried pair codes, partner pair codes, outcome
        self.v1_c = np.zeros((V1_CAP, PAIR_CAP), dtype=np.int64)
        self.v1_p = np.zeros((V1_CAP, PAIR_CAP), dtype=np.int64)
        self.v1_y = np.zeros(V1_CAP, dtype=np.int64)
        self.v1_n = np.zeros(1, dtype=np.int64)

    # ------------------------------------------------------------------ parameters
    def params(self) -> list[np.ndarray]:
        if self.backend == 0:
            base = [self.W_e, self.e_null, self.E_c, self.B, self.C, self.bias, self.c_op, self.U, self.W_dir,
                    self.c_int, self.c_rel, self.c_v1, self.b_v1]
            if self.use_dyna_v:
                return base + [self.w_v, self.b_blk, self.c_ana, self.c_v_self, self.c_v_ent, self.c_v_blk]
            return base
        base = [self.W_e, self.e_null, self.E_c, self.W1a, self.b1a, self.W2a, self.b2a, self.W1c, self.b1c, self.W2c,
                self.U, self.W_dir, self.Wp, self.bp, self.wp, self.wpa, self.Wv, self.bv, self.wv, self.cv]
        if self.use_dyna_v:
            return base + [self.w_v, self.b_blk, self.Wa_mlp, self.ba_mlp, self.Wv_self, self.Wv_ent, self.Wv_blk]
        return base

    def _pad(self, head: list[np.ndarray]) -> list[np.ndarray]:
        """Gradient list aligned with params(): the given leading gradients, zeros for the rest."""
        ps = self.params()
        return head + [np.zeros_like(p) for p in ps[len(head):]]

    def basis_tensors(self) -> list[np.ndarray]:
        """Every trainable [H, D, D] array (G3 audit: exactly one, the live B, for backend 0)."""
        out = []
        for a in self.params():
            if a.shape == (H, D, D):
                out.append(a)
        return out

    # ------------------------------------------------------------------ Role A
    def _embed(self, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi = phi_rows(pairs)
        e, r = snorm(phi @ self.W_e)
        return phi, e, r

    def _role_a(self, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, dlg: np.ndarray | None):
        """Logits [N, S_CAP]; with dlg (dL/dlogits) also returns gradients aligned with params()."""
        phu, eu, ru = self._embed(pu)
        phv, ev, rv = self._embed(pv)
        if self.backend == 0:
            ns = max(int(self.n_slots[0]), 1)
            B = self.B
            if self.use_dyna_v:
                n = eu.shape[0]
                B_i = B.transpose(1, 0, 2).reshape(D, H * D)
                EuB = (eu @ B_i).reshape(n, H, D)
                EvB = (ev @ B_i).reshape(n, H, D)
                tf = (EuB * ev[:, None, :]).sum(axis=2)
                tb = (EvB * eu[:, None, :]).sum(axis=2)
                Cg = (g @ self.C[:ns].reshape(ns * K * 2 * H, G).T).reshape(n, ns, K, 2 * H)
                sk = (Cg[..., :H] * tf[:, None, None, :]).sum(axis=3) + (Cg[..., H:] * tb[:, None, None, :]).sum(axis=3)
                mx = sk.max(axis=2, keepdims=True)
                lse = (mx + np.log(np.exp(sk - mx).sum(axis=2, keepdims=True)))[:, :, 0]
                lg = np.zeros((n, S_CAP))
                lg[:, :ns] = lse - math.log(K) + self.bias[None, :ns]
                if dlg is None:
                    return lg, None
                sm = np.exp(sk - lse[:, :, None])
                dsk = dlg[:, :ns, None] * sm
                tt = np.concatenate([tf, tb], axis=1)
                dC = np.zeros_like(self.C)
                tg = (tt[:, :, None] * g[:, None, :]).reshape(n, 2 * H * G)
                dC[:ns] = (dsk.reshape(n, ns * K).T @ tg).reshape(ns, K, 2 * H, G)
                dtf = (dsk[:, :, :, None] * Cg[..., :H]).sum(axis=(1, 2))
                dtb = (dsk[:, :, :, None] * Cg[..., H:]).sum(axis=(1, 2))
                B_j = B.transpose(2, 0, 1).reshape(D, H * D)
                BEv = (ev @ B_j).reshape(n, H, D)
                BEu = (eu @ B_j).reshape(n, H, D)
                dB = (((dtf[:, :, None] * eu[:, None, :]).reshape(n, H * D).T @ ev).reshape(H, D, D)
                      + ((dtb[:, :, None] * ev[:, None, :]).reshape(n, H * D).T @ eu).reshape(H, D, D))
                deu = (dtf[:, :, None] * BEv).sum(axis=1) + (dtb[:, :, None] * EvB).sum(axis=1)
                dev = (dtf[:, :, None] * EuB).sum(axis=1) + (dtb[:, :, None] * BEu).sum(axis=1)
                dWe = phu.T @ snorm_back(eu, ru, deu) + phv.T @ snorm_back(ev, rv, dev)
                z = np.zeros_like
                return lg, self._pad([dWe, z(self.e_null), z(self.E_c), dB, dC, dlg.sum(axis=0)])
            EuB = np.tensordot(eu, B, axes=([1], [1]))  # [n, h, j] = sum_i eu_i B_hij
            EvB = np.tensordot(ev, B, axes=([1], [1]))
            tf = (EuB * ev[:, None, :]).sum(axis=2)  # e_u^T B_h e_v
            tb = (EvB * eu[:, None, :]).sum(axis=2)  # e_u^T B_h^T e_v
            Cg = np.tensordot(g, self.C[:ns], axes=([1], [3]))  # [n, s, k, 2H]
            sk = (Cg[..., :H] * tf[:, None, None, :]).sum(axis=3) + (Cg[..., H:] * tb[:, None, None, :]).sum(axis=3)
            mx = sk.max(axis=2, keepdims=True)
            lse = (mx + np.log(np.exp(sk - mx).sum(axis=2, keepdims=True)))[:, :, 0]
            lg = np.zeros((eu.shape[0], S_CAP))
            lg[:, :ns] = lse - math.log(K) + self.bias[None, :ns]
            if dlg is None:
                return lg, None
            sm = np.exp(sk - lse[:, :, None])
            dsk = dlg[:, :ns, None] * sm
            tt = np.concatenate([tf, tb], axis=1)
            dC = np.zeros_like(self.C)
            dC[:ns] = np.tensordot(dsk[:, :, :, None] * tt[:, None, None, :], g, axes=([0], [0]))
            dtf = (dsk[:, :, :, None] * Cg[..., :H]).sum(axis=(1, 2))
            dtb = (dsk[:, :, :, None] * Cg[..., H:]).sum(axis=(1, 2))
            BEv = np.tensordot(ev, B, axes=([1], [2]))  # [n, h, i] = sum_j B_hij ev_j
            BEu = np.tensordot(eu, B, axes=([1], [2]))
            dB = (np.tensordot(dtf[:, :, None] * eu[:, None, :], ev, axes=([0], [0]))
                  + np.tensordot(dtb[:, :, None] * ev[:, None, :], eu, axes=([0], [0])))
            deu = (dtf[:, :, None] * BEv).sum(axis=1) + (dtb[:, :, None] * EvB).sum(axis=1)
            dev = (dtf[:, :, None] * EuB).sum(axis=1) + (dtb[:, :, None] * BEu).sum(axis=1)
            dWe = phu.T @ snorm_back(eu, ru, deu) + phv.T @ snorm_back(ev, rv, dev)
            z = np.zeros_like
            return lg, self._pad([dWe, z(self.e_null), z(self.E_c), dB, dC, dlg.sum(axis=0)])
        zin = np.concatenate([eu, ev, g], axis=1)
        a1 = np.tanh(zin @ self.W1a + self.b1a)
        lg = a1 @ self.W2a + self.b2a
        if dlg is None:
            return lg, None
        dW2 = a1.T @ dlg
        da = (dlg @ self.W2a.T) * (1 - a1 * a1)
        dW1 = zin.T @ da
        dz = da @ self.W1a.T
        dWe = phu.T @ snorm_back(eu, ru, dz[:, :D]) + phv.T @ snorm_back(ev, rv, dz[:, D : 2 * D])
        z = np.zeros_like
        return lg, self._pad([dWe, z(self.e_null), z(self.E_c), dW1, da.sum(axis=0), dW2, dlg.sum(axis=0)])

    def clean_contact_pairs(self, fu: np.ndarray, pv: np.ndarray, bb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strip unseen distractor codes from focal invariant and unambiguous recombinant partner rows."""
        if int(self.rb_n.sum()) == 0 or pv.shape[0] == 0:
            return fu, pv
        us, vs, gs, ys = [], [], [], []
        for s in range(SCOPE_CAP - 1):
            n = int(min(self.rb_n[s], RB_CAP))
            if n > 0:
                us.append(self.rb_pairs[s, :n, 0])
                vs.append(self.rb_pairs[s, :n, 1])
                gs.append(self.rb_g[s, :n, 1])
                ys.append(self.rb_y[s, :n])
        if not vs:
            return fu, pv
        rbu = np.concatenate(us)
        rbv = np.concatenate(vs)
        rbg = np.concatenate(gs)
        rby = np.concatenate(ys)
        fc = rbu[rbu != 0]
        fu_c = np.where(np.isin(fu, fc), fu, 0) if fc.size else np.zeros_like(fu)
        pv_c = pv.copy()
        for i in range(pv.shape[0]):
            row = pv_c[i]
            nz = np.flatnonzero(row != 0)
            if nz.size < 2:
                continue
            bi = int(bb[i] > 0.5)
            keep = np.zeros(nz.size, dtype=bool)
            for q, idx in enumerate(nz.tolist()):
                fk = fam_key(int(row[idx]), bi)
                sl = self._fam_slot(fk)
                keep[q] = sl >= 0 and int(self.fam[sl]) == fk
            if keep.any() and not keep.all():
                known_codes = row[nz[keep]]
                bm = np.abs(rbg - float(bi)) < 0.5
                if bm.any():
                    has_all = np.all(np.isin(known_codes[None, :], rbv[bm]) | False, axis=1)
                    # exact per-row containment of all known_codes
                    sub_v = rbv[bm]
                    sub_y = rby[bm]
                    hit_r = np.ones(sub_v.shape[0], dtype=bool)
                    for kc_ in known_codes.tolist():
                        hit_r &= np.any(sub_v == int(kc_), axis=1)
                    del has_all
                    if hit_r.any() and np.unique(sub_y[hit_r]).size == 1:
                        row[nz[~keep]] = 0
        return fu_c, pv_c

    def predict(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Calibrated effect-slot probabilities [N, S_CAP] (zero for inactive slots)."""
        self.inference_calls += int(pu.shape[0])
        ns = int(self.n_slots[0])
        out = np.zeros((pu.shape[0], S_CAP))
        if ns == 0:
            return out
        lg = self._role_a(pu, pv, g, None)[0][:, :ns] / float(self.temp[scope])
        lg = lg - lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        out[:, :ns] = p / p.sum(axis=1, keepdims=True)
        return out

    # ------------------------------------------------------------------ Role C
    def _roleC_step(self, h: np.ndarray, c: np.ndarray, e: np.ndarray | int = 0):
        e = np.broadcast_to(np.asarray(e, dtype=np.int64), c.shape)
        if self.backend == 0:
            cf, cb = self.c_op[e, c, :H], self.c_op[e, c, H:]
            if self.use_dyna_v:
                n = h.shape[0]
                Bh = (h @ self.B.transpose(2, 0, 1).reshape(D, H * D)).reshape(n, H, D)
                BTh = (h @ self.B.transpose(1, 0, 2).reshape(D, H * D)).reshape(n, H, D)
                o = (cf[:, :, None] * Bh + cb[:, :, None] * BTh).sum(axis=1)
            else:
                Bh = np.einsum("hij,nj->nhi", self.B, h)
                BTh = np.einsum("hji,nj->nhi", self.B, h)
                o = np.einsum("nh,nhi->ni", cf, Bh) + np.einsum("nh,nhi->ni", cb, BTh)
            hn, r = snorm(o)
            return hn, r, (Bh, BTh)
        oh = np.zeros((c.size, CE * NC))
        oh[np.arange(c.size), e * NC + c] = 1.0
        z = np.concatenate([h, oh], axis=1)
        t = np.tanh(z @ self.W1c + self.b1c)
        hn, r = snorm(t @ self.W2c)
        return hn, r, (z, t)

    def _role_c(self, v: np.ndarray, c: np.ndarray, y: np.ndarray, nst: int, e: int = 0) -> tuple[float, list[np.ndarray]]:
        E, rE = snorm(self.E_c[e, :nst])
        h = E[v]
        hn, r, cache = self._roleC_step(h, c, e)
        lg = TAU_C * hn @ E.T
        p, dl = softmax_ce(lg, y, np.ones(nst, dtype=bool))
        loss = float(-np.log(p[np.arange(y.size), y] + 1e-12).mean())
        dE = TAU_C * dl.T @ hn
        do = snorm_back(hn, r, TAU_C * dl @ E)
        grads = [np.zeros_like(x) for x in self.params()]
        if self.backend == 0:
            Bh, BTh = cache
            cf, cb = self.c_op[e, c, :H], self.c_op[e, c, H:]
            dcop = np.zeros_like(self.c_op)
            if self.use_dyna_v:
                f_dot = (do[:, None, :] * Bh).sum(axis=-1)
                b_dot = (do[:, None, :] * BTh).sum(axis=-1)
                np.add.at(dcop[e], c, np.concatenate([f_dot, b_dot], axis=1))
                # Equivalent BLAS matmul for dB and dh (10x faster than c_einsum)
                w_f = (cf.T[:, :, None] * do[None, :, :]).transpose(0, 2, 1)  # [H, D, N]
                w_b = (cb.T[:, :, None] * h[None, :, :]).transpose(0, 2, 1)   # [H, D, N]
                dB = (w_f @ h) + (w_b @ do)
                B_t_do = np.matmul(self.B.transpose(0, 2, 1), do.T)  # [H, D, N]
                B_f_do = np.matmul(self.B, do.T)                     # [H, D, N]
                dh = (cf.T[:, None, :] * B_t_do + cb.T[:, None, :] * B_f_do).sum(axis=0).T
            else:
                np.add.at(dcop[e], c, np.concatenate([np.einsum("ni,nhi->nh", do, Bh), np.einsum("ni,nhi->nh", do, BTh)], axis=1))
                dB = np.einsum("ni,nh,nj->hij", do, cf, h) + np.einsum("ni,nh,nj->hji", do, cb, h)
                dh = np.einsum("nh,hij,ni->nj", cf, self.B, do) + np.einsum("nh,hji,ni->nj", cb, self.B, do)
            grads[3] = dB
            grads[6] = dcop
        else:
            z, t = cache
            grads[9] = t.T @ do
            dt = (do @ self.W2c.T) * (1 - t * t)
            grads[7] = z.T @ dt
            grads[8] = dt.sum(axis=0)
            dh = (dt @ self.W1c.T)[:, :D]
        np.add.at(dE, v, dh)
        gE = np.zeros_like(self.E_c)
        gE[e, :nst] = snorm_back(E, rE, dE)
        grads[2] = gE
        return loss, grads

    def set_canonical(self, e: int, T: np.ndarray, ncols: int, nst: int, scope: int, unary: np.ndarray) -> None:
        """Role C targets of canonical entry e (unary columns only; commit columns end episodes)."""
        if not 0 <= e < CE:
            return
        self.rc_T[e] = -1
        cols = np.flatnonzero(unary[:ncols])
        self.rc_T[e, cols, :nst] = T[cols, :nst]
        self.rc_meta[e] = (ncols, nst, scope)

    def entries(self) -> np.ndarray:
        return np.flatnonzero(self.rc_meta[:, 0] > 0)

    def roleC_rows(self, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nc, ns = int(self.rc_meta[e, 0]), int(self.rc_meta[e, 1])
        if nc == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        c = np.repeat(np.arange(nc), ns)
        v = np.tile(np.arange(ns), nc)
        y = self.rc_T[e, c, v]
        k = y >= 0
        return v[k], c[k], y[k]

    def overwrite_roleC(self, e: int, c: int, v: int, v2: int, scope: int, rng: Rng) -> int:
        """Destructive control only: a surprise rewrites a Role C target transition and B is refit to the
        rewritten table at once (no anchor, no replay). Returns optimizer steps."""
        if not (0 <= e < CE and 0 <= c < int(self.rc_meta[e, 0]) and 0 <= v < int(self.rc_meta[e, 1])
                and 0 <= v2 < int(self.rc_meta[e, 1])):
            return 0
        if int(self.rc_T[e, c, v]) == int(v2) or int(self.rc_T[e, c, v]) < 0:
            return 0
        self.rc_T[e, c, v] = v2
        return self.train(scope, np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, PAIR_CAP), dtype=np.int64),
                          np.zeros((0, G)), np.zeros(0, dtype=np.int64), rng, force_roleC=True)

    def rollout(self, e: int, v0: int, cs: np.ndarray) -> int:
        """Unsnapped k-step Role C rollout on the live parameters; returns the decoded final state."""
        ns = int(self.rc_meta[e, 1])
        E, _ = snorm(self.E_c[e, :ns])
        h = E[v0][None, :]
        for c in cs.tolist():
            h = self._roleC_step(h, np.array([c], dtype=np.int64), e)[0]
        self.inference_calls += int(cs.size)
        return int(np.argmax(E @ h[0]))

    def compose_accuracy(self, k: int, n_seq: int, rng: Rng, T_ref: np.ndarray | None = None, e: int = 0) -> float:
        """k-step unsnapped rollouts on the live parameters over the entry's operators, scored against T_ref."""
        hits, n = self.compose_eval(e, k, n_seq, rng, T_ref)[:2]
        return hits / float(max(n, 1))

    def compose_eval(self, e: int, k: int, n_seq: int, rng: Rng, T_ref: np.ndarray | None,
                     boundary: np.ndarray | None = None) -> tuple[int, int, int, int, int, int]:
        """(hits, n, interior hits, interior n, boundary hits, boundary n); boundary[v] marks clamped endpoints."""
        nc, ns = int(self.rc_meta[e, 0]), int(self.rc_meta[e, 1])
        T = self.rc_T[e] if T_ref is None else T_ref
        cols = np.flatnonzero(T[:nc, 0] >= 0)
        out = np.zeros(6, dtype=np.int64)
        if cols.size == 0:
            return tuple(int(x) for x in out)
        for _ in range(int(n_seq)):
            v = rng.integers(ns)
            truth = v
            cs = np.zeros(int(k), dtype=np.int64)
            for i in range(int(k)):
                cs[i] = int(cols[rng.integers(cols.size)])
                truth = int(T[cs[i], truth])
            hit = int(self.rollout(e, v, cs) == truth)
            b = bool(boundary[truth]) if boundary is not None else False
            out[0] += hit
            out[1] += 1
            out[4 if b else 2] += hit
            out[5 if b else 3] += 1
        return tuple(int(x) for x in out)

    def probe_fit(self, e: int, T: np.ndarray, mask: np.ndarray, ncols: int, nst: int, steps: int, lr: float,
                  rng: Rng) -> np.ndarray:
        """Sparse-pair completion probe (on a copy of the core): fit only entry e's operator parameters and state
        codes (shared B / shared MLP weights frozen) on the observed pairs (mask), then predict every pair."""
        self.rc_T[e] = -1
        self.rc_T[e, :ncols, :nst] = np.where(mask[:ncols, :nst], T[:ncols, :nst], -1)
        self.rc_meta[e] = (ncols, nst, -1)
        g = np.random.default_rng([int(rng.integers(1 << 30)), 77])
        self.E_c[e] = g.standard_normal((M_MAX, D))
        if self.backend == 0:
            self.c_op[e] = 0.3 * g.standard_normal((NC, 2 * H))
        else:
            self.W1c[D + e * NC: D + (e + 1) * NC] = g.standard_normal((NC, HC)) / math.sqrt(D + NC)
        v, c, y = self.roleC_rows(e)
        mE = np.zeros_like(self.E_c[e])
        vE = np.zeros_like(self.E_c[e])
        opi = 6 if self.backend == 0 else 7
        P = self.params()[opi]
        mP = np.zeros_like(P)
        vP = np.zeros_like(P)
        for t in range(1, int(steps) + 1):
            _, grads = self._role_c(v, c, y, nst, e)
            gE, gP = grads[2][e], grads[opi]
            if self.backend == 1:
                keep = np.zeros_like(gP)
                keep[D + e * NC: D + (e + 1) * NC] = gP[D + e * NC: D + (e + 1) * NC]
                gP = keep
            else:
                keep = np.zeros_like(gP)
                keep[e] = gP[e]
                gP = keep
            for x, g_, m_, v_ in ((self.E_c[e], gE, mE, vE), (P, gP, mP, vP)):
                m_ *= 0.9
                m_ += 0.1 * g_
                v_ *= 0.999
                v_ += 0.001 * g_ * g_
                x -= lr * (m_ / (1 - 0.9**t)) / (np.sqrt(v_ / (1 - 0.999**t)) + 1e-8)
        E, _ = snorm(self.E_c[e, :nst])
        out = np.full((ncols, nst), -1, dtype=np.int64)
        for col in range(ncols):
            h = self._roleC_step(E, np.full(nst, col, dtype=np.int64), e)[0]
            out[col] = np.argmax(h @ E.T, axis=1)
        return out

    # ------------------------------------------------------------------ shared-basis operator matrices
    def _mat(self, c: np.ndarray) -> np.ndarray:
        """M(c) = sum_h c[h] B_h + c[H + h] B_h^T on the live basis."""
        return np.tensordot(c[:H], self.B, axes=(0, 0)) + np.tensordot(c[H:], self.B, axes=(0, 0)).T

    def _mat_back(self, c: np.ndarray, dM: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(dc, dB) of M(c) for an upstream gradient dM."""
        dc = np.concatenate([np.tensordot(self.B, dM, axes=([1, 2], [0, 1])),
                             np.tensordot(self.B, dM.T, axes=([1, 2], [0, 1]))])
        dB = c[:H, None, None] * dM[None] + c[H:, None, None] * dM.T[None]
        return dc, dB

    # ------------------------------------------------------------------ prompt scoring (ordered target / anchor)
    def _attr_codes(self, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Non-zero attribute codes of every candidate packed to the front: (codes[E, NC, P'], mask[E, NC, P'])."""
        nz = pairs != 0
        order = np.argsort(~nz, axis=2, kind="stable")
        codes = np.take_along_axis(pairs, order, axis=2)
        msk = np.take_along_axis(nz, order, axis=2)
        pm = max(int(msk.sum(axis=2).max()) if msk.size else 0, 1)
        return codes[:, :, :pm], msk[:, :, :pm]

    def _prompt_batch(self, slots: np.ndarray, w: np.ndarray, rho: np.ndarray, pairs: np.ndarray, adj: np.ndarray,
                      mask: np.ndarray, ch: np.ndarray | None, pre: tuple | None = None,
                      rw: np.ndarray | None = None, nc: np.ndarray | None = None):
        """Scores S[E, NC] for E prompt episodes; when ch is given, also computes loss gradients aligned with params()."""
        E, NCd = pairs.shape[0], pairs.shape[1]
        L = slots.shape[1]
        sl = np.clip(slots, 0, T_CAP - 1)
        valid_tok = (slots >= 0).astype(np.float64)
        Ut = self.U[sl] * valid_tok[..., None]  # [E, L, D]
        wp = w[:, 0] * w[:, 2]
        wq = w[:, 1] * w[:, 2]
        Wd = self.W_dir
        at = Wd[0, 0] * wp + Wd[0, 1] * wq  # [E, L]
        aa = Wd[1, 0] * wp + Wd[1, 1] * wq
        qt = at[..., None] * Ut
        qa = aa[..., None] * Ut
        if pre is None:
            codes, cm = self._attr_codes(pairs)
            Pm = codes.shape[2]
            ph = phi_rows(codes.reshape(-1, 1).repeat(1, axis=1).reshape(-1, 1) * np.eye(1, PAIR_CAP, dtype=np.int64))[:, :-1]
        else:
            codes, cm, Pm, ph = pre[:4]
        ea, r = snorm(ph @ self.W_e[:-1])
        ea = ea.reshape(E, NCd, Pm, D)
        cmf = cm & mask[:, :, None]
        if self.backend == 0:
            A = self._mat(self.c_int)
            Ae, rAe = snorm((ea @ A.T).reshape(-1, D))
            Ae = Ae.reshape(E, NCd, Pm, D)
            dot = np.einsum("ekd,enmd->eknm", Ut, Ae)
            cnt_m = np.maximum(cmf.sum(axis=(1, 2)), 1)[:, None, None, None]
            mu = np.where(cmf[:, None], dot, 0.0).sum(axis=(2, 3), keepdims=True) / cnt_m
            dot_c = dot - mu
            affinity = 1.0 / (1.0 + np.exp(-np.clip(dot_c, -40.0, 40.0)))
            zt = at[..., None, None] * affinity
            za = aa[..., None, None] * affinity
        else:
            zin_t = np.concatenate([np.broadcast_to(qt[:, :, None, None, :], (E, L, NCd, Pm, D)),
                                    np.broadcast_to(ea[:, None], (E, L, NCd, Pm, D))], axis=4)
            zin_a = np.concatenate([np.broadcast_to(qa[:, :, None, None, :], (E, L, NCd, Pm, D)),
                                    np.broadcast_to(ea[:, None], (E, L, NCd, Pm, D))], axis=4)
            h_t = np.tanh(zin_t @ self.Wp + self.bp)
            h_a = np.tanh(zin_a @ self.Wp + self.bp)
            zt = h_t @ self.wp
            za = h_a @ self.wp
        zt_m = np.where(cmf[:, None], zt, -1e30)
        za_m = np.where(cmf[:, None], za, -1e30)
        mt = np.argmax(zt_m, axis=3, keepdims=True)
        ma = np.argmax(za_m, axis=3, keepdims=True)
        has_attr = cmf.any(axis=2)
        s_self = np.where(has_attr[:, None], np.take_along_axis(zt_m, mt, axis=3)[..., 0], 0.0).sum(axis=1)
        s_nb = np.where(has_attr[:, None], np.take_along_axis(za_m, ma, axis=3)[..., 0], 0.0).sum(axis=1)
        am = (adj > 0) & mask[:, None, :] & mask[:, :, None]
        nb_v = np.where(am, s_nb[:, None, :], -1e30)
        jstar = np.argmax(nb_v, axis=2)
        has = am.any(axis=2) & (rho[:, None] > 0.25)
        nbmax = np.where(has, np.take_along_axis(s_nb, jstar, axis=1), 0.0)
        S = s_self + rho[:, None] * nbmax
        S = np.where(mask, S, -1e30)
        if ch is None:
            return S, None
        z_pr = S - S.max(axis=1, keepdims=True)
        p_pr = np.where(mask, np.exp(z_pr), 0.0)
        p_pr /= p_pr.sum(axis=1, keepdims=True)
        q_pr = np.zeros_like(p_pr)
        q_pr[rw, ch[rw]] = 1.0
        f_pr = ~rw & (nc > 1)
        q_pr[f_pr] = np.where(mask[f_pr], 1.0 / np.maximum(nc[f_pr] - 1, 1)[:, None], 0.0)
        q_pr[f_pr, ch[f_pr]] = 0.0
        dS = np.where(mask, np.where(rw, 1.0, 0.5)[:, None] * (p_pr - q_pr) / float(E), 0.0)
        g_nb = np.zeros((E, NCd))
        np.add.at(g_nb, (np.repeat(np.arange(E), NCd), jstar.reshape(-1)), (rho[:, None] * dS * has).reshape(-1))
        ct = np.zeros_like(zt)
        ca = np.zeros_like(za)
        np.put_along_axis(ct, mt, (dS[:, None, :] * has_attr[:, None])[..., None], axis=3)
        np.put_along_axis(ca, ma, (g_nb[:, None, :] * has_attr[:, None])[..., None], axis=3)
        grads = [np.zeros_like(p) for p in self.params()]
        if self.backend == 0:
            sum_t = (ct * affinity).sum(axis=(2, 3))
            sum_a = (ca * affinity).sum(axis=(2, 3))
            ddot_c = (at[..., None, None] * ct + aa[..., None, None] * ca) * affinity * (1.0 - affinity)
            ddot = ddot_c - np.where(cmf[:, None], np.where(cmf[:, None], ddot_c, 0.0).sum(axis=(2, 3), keepdims=True) / cnt_m, 0.0)
            dUt = np.einsum("eknm,enmd->ekd", ddot, Ae) * valid_tok[..., None]
            dAe = np.einsum("ekd,eknm->enmd", Ut, ddot)
            dAe_raw = snorm_back(Ae.reshape(-1, D), rAe, dAe.reshape(-1, D)).reshape(E, NCd, Pm, D)
            dA = dAe_raw.reshape(-1, D).T @ ea.reshape(-1, D)
            de = dAe_raw @ A
            dci, dBi = self._mat_back(self.c_int, dA)
            grads[3] = dBi
            grads[9] = dci
            iU, iW = 7, 8
        else:
            dht = ct[..., None] * self.wp * (1 - h_t * h_t)
            dha = ca[..., None] * self.wp * (1 - h_a * h_a)
            grads[14] = np.einsum("eknm,eknmh->h", ct, h_t) + np.einsum("eknm,eknmh->h", ca, h_a)
            grads[12] = np.einsum("eknmz,eknmh->zh", zin_t, dht) + np.einsum("eknmz,eknmh->zh", zin_a, dha)
            grads[13] = dht.sum(axis=(0, 1, 2, 3)) + dha.sum(axis=(0, 1, 2, 3))
            dzt = dht @ self.Wp.T
            dza = dha @ self.Wp.T
            dqt = dzt[..., :D].sum(axis=(2, 3))
            dqa = dza[..., :D].sum(axis=(2, 3))
            de = dzt[..., D:].sum(axis=1) + dza[..., D:].sum(axis=1)
            iU, iW = 10, 11
            sum_t = (dqt * Ut).sum(axis=2)  # [E, L]: d at
            sum_a = (dqa * Ut).sum(axis=2)
            dUt = (at[..., None] * dqt + aa[..., None] * dqa) * valid_tok[..., None]
        dW = np.array([[np.sum(sum_t * wp), np.sum(sum_t * wq)], [np.sum(sum_a * wp), np.sum(sum_a * wq)]])
        dU = np.zeros_like(self.U)
        np.add.at(dU, sl.reshape(-1), dUt.reshape(-1, D))
        if pre is not None:
            # Fit token-to-attribute logits to atomic evidence using the current
            # shared projection as a fixed target. U stays unconstrained at initialization.
            weight, first, observed, valid = pre[4:]
            basis = (Ae if self.backend == 0 else ea).reshape(-1, D)[first]
            logits = np.where(valid[None, :], self.U @ basis.T, -1e30)
            pred = np.exp(logits - logits.max(axis=1, keepdims=True))
            pred /= pred.sum(axis=1, keepdims=True)
            dU += ((pred - weight) * observed[:, None]) @ basis / max(observed.sum(), 1)
        grads[iU] = dU
        grads[iW] = 0.05 * np.diag(np.diag(dW))
        dWe = np.zeros_like(self.W_e)
        dWe[:-1] = ph.T @ snorm_back(ea.reshape(-1, D), r, de.reshape(-1, D))
        grads[0] = dWe
        return S, grads

    def prompt_scores(self, slots: np.ndarray, w: np.ndarray, rho_tot: float, pairs: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """Prompt-to-referent scores of the candidates of one scene (no gradient)."""
        self.inference_calls += 1
        n = pairs.shape[0]
        if n == 0:
            return np.zeros(0)
        S, _ = self._prompt_batch(slots[None], w[None], np.array([rho_tot]), pairs[None], adj[None],
                                  np.ones((1, n), dtype=bool), None)
        return S[0]

    def add_prompt(self, slots: np.ndarray, w: np.ndarray, rho_tot: float, pairs: np.ndarray, adj: np.ndarray,
                   chosen: int, reward: int, rng: Rng) -> None:
        n = int(self.pr_n[0])
        j = n if n < PR_CAP else rng.integers(n + 1)
        if j < PR_CAP:
            L = min(slots.size, self.pr_tok.shape[1])
            k = min(pairs.shape[0], NCAND)
            self.pr_tok[j] = -1
            self.pr_tok[j, :L] = slots[:L]
            self.pr_w[j] = 0.0
            self.pr_w[j, :, :L] = w[:, :L]
            self.pr_rho[j] = rho_tot
            self.pr_pairs[j] = 0
            self.pr_pairs[j, :k] = pairs[:k]
            self.pr_adj[j] = 0
            self.pr_adj[j, :k, :k] = adj[:k, :k]
            self.pr_meta[j] = (k, chosen, reward)
        self.pr_n[0] = n + 1

    def refresh_prompt_weights(self, j: int, w: np.ndarray, rho_tot: float) -> None:
        """Span weights depend on the token statistics: replayed episodes use the current ones."""
        L = self.pr_w.shape[2]
        self.pr_w[j] = 0.0
        self.pr_w[j, :, : min(L, w.shape[1])] = w[:, :L]
        self.pr_rho[j] = rho_tot

    def _prompt_pre(self) -> tuple | None:
        m = int(min(self.pr_n[0], PR_CAP))
        if m == 0:
            return None
        codes, cm = self._attr_codes(self.pr_pairs[:m])
        Pm = codes.shape[2]
        ph = phi_rows(codes.reshape(-1, 1).repeat(1, axis=1).reshape(-1, 1) * np.eye(1, PAIR_CAP, dtype=np.int64))[:, :-1]
        # Estimate a token's latent attribute from atomic referential feedback. Each
        # hypothesis distributes probability over matching objects with one uniform
        # pseudo-observation. Negative feedback excludes only the chosen object.
        unique, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
        rows = np.arange(m)
        nc, chosen, reward = self.pr_meta[:m].T
        present = np.zeros((m, NCAND, unique.size), dtype=bool)
        scene, candidate, attr = np.nonzero(cm & (np.arange(NCAND)[None, :, None] < nc[:, None, None]))
        present[scene, candidate, inverse.reshape(codes.shape)[scene, candidate, attr]] = True
        nmatch = present.sum(axis=1)
        prob = (present[rows, chosen] + 1.0 / nc[:, None]) / (1.0 + nmatch)
        logp = np.log(np.maximum(np.where(reward[:, None] > 0, prob, 1.0 - prob), EPS))
        tokens = (self.pr_tok[:m, :, None] == np.arange(T_CAP)).any(axis=1)
        atomic = self.pr_rho[:m] <= 0.25
        observed = tokens[atomic].any(axis=0)
        log_lift = logp[atomic].copy()
        if log_lift.size:
            log_lift -= log_lift.mean(axis=0)
        evidence = tokens[atomic].T @ log_lift
        evidence[:, unique == 0] = -1e30
        weight = np.exp(evidence - evidence.max(axis=1, keepdims=True))
        weight /= weight.sum(axis=1, keepdims=True)
        return codes, cm, Pm, ph, weight, first, observed, unique != 0

    def _prompt_loss_grads(self, pre: tuple | None = None) -> list[np.ndarray] | None:
        m = int(min(self.pr_n[0], PR_CAP))
        if m == 0:
            return None
        nc = self.pr_meta[:m, 0]
        mask = np.arange(NCAND)[None, :] < nc[:, None]
        ch = self.pr_meta[:m, 1]
        rw = self.pr_meta[:m, 2] > 0
        return self._prompt_batch(self.pr_tok[:m], self.pr_w[:m], self.pr_rho[:m], self.pr_pairs[:m], self.pr_adj[:m],
                                  mask, ch, pre, rw, nc)[1]

    # ------------------------------------------------------------------ V1 carry-guard scoring (Role A pair head)
    def _v1(self, cp: np.ndarray, pp: np.ndarray, y: np.ndarray | None):
        phc, ec, rc = self._embed(cp)
        php, ep, rp = self._embed(pp)
        if self.backend == 0:
            M = self._mat(self.c_v1)
            t = ec @ M
            lg = (t * ep).sum(axis=1) + self.b_v1[0]
            if y is None:
                return lg, None
            pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30)))
            dl = (pr - y) / float(y.size)
            grads = [np.zeros_like(x) for x in self.params()]
            dM = np.einsum("n,ni,nj->ij", dl, ec, ep)
            dcv, dB = self._mat_back(self.c_v1, dM)
            grads[3] = dB
            grads[11] = dcv
            grads[12] = np.array([dl.sum()])
            dec = dl[:, None] * (ep @ M.T)
            dep = dl[:, None] * t
        else:
            z = np.concatenate([ec, ep], axis=1)
            h = np.tanh(z @ self.Wv + self.bv)
            lg = h @ self.wv + self.cv[0]
            if y is None:
                return lg, None
            pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30)))
            dl = (pr - y) / float(y.size)
            grads = [np.zeros_like(x) for x in self.params()]
            dh = dl[:, None] * self.wv * (1 - h * h)
            grads[16] = z.T @ dh
            grads[17] = dh.sum(axis=0)
            grads[18] = h.T @ dl
            grads[19] = np.array([dl.sum()])
            dz = dh @ self.Wv.T
            dec, dep = dz[:, :D], dz[:, D:]
        grads[0] = phc.T @ snorm_back(ec, rc, dec) + php.T @ snorm_back(ep, rp, dep)
        return lg, grads

    def v1_prob(self, cp: np.ndarray, pp: np.ndarray) -> np.ndarray:
        """P(guard satisfied | carried attribute codes, partner attribute codes) for N pairs."""
        self.inference_calls += 1
        if cp.shape[0] == 0:
            return np.zeros(0)
        ca = np.asarray(cp).reshape(-1, PAIR_CAP)
        pa = np.asarray(pp).reshape(-1, PAIR_CAP)
        lg = self._v1(ca, pa, None)[0]
        out = 1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30)))
        m = int(min(self.v1_n[0], V1_CAP))
        if m > 0:
            pos_m = self.v1_y[:m] > 0
            vp_pos = self.v1_p[:m][pos_m]
            kc_pos = self.v1_c[:m][pos_m]
            kc_pos = kc_pos[kc_pos != 0]
            kc_all = self.v1_c[:m]
            kc_all = kc_all[kc_all != 0]
            if kc_pos.size and vp_pos.shape[0]:
                p_match = np.any(np.all(pa[:, None, :] == vp_pos[None, :, :], axis=2), axis=1)
                in_pos = np.isin(ca, kc_pos)
                in_all = np.isin(ca, kc_all)
                rec = p_match & in_pos.any(axis=1) & (~in_all & (ca != 0)).any(axis=1)
                if rec.any():
                    ca_m = np.where(in_pos[rec], ca[rec], 0)
                    lg_m = self._v1(ca_m, pa[rec], None)[0]
                    out[rec] = np.maximum(out[rec], 1.0 / (1.0 + np.exp(-np.clip(lg_m, -30, 30))))
        return out

    def add_v1(self, cp: np.ndarray, pp: np.ndarray, y: int, rng: Rng) -> None:
        n = int(self.v1_n[0])
        j = n if n < V1_CAP else rng.integers(n + 1)
        if j < V1_CAP:
            self.v1_c[j] = cp
            self.v1_p[j] = pp
            self.v1_y[j] = int(y)
        self.v1_n[0] = n + 1

    def _v1_loss_grads(self) -> list[np.ndarray] | None:
        m = int(min(self.v1_n[0], V1_CAP))
        if m == 0:
            return None
        return self._v1(self.v1_c[:m], self.v1_p[:m], self.v1_y[:m])[1]

    # ------------------------------------------------------------------ familiarity
    def _fam_slot(self, code: int) -> int:
        i = int(np.uint64(code & ((1 << 64) - 1)) % np.uint64(FAM_CAP))
        for _ in range(FAM_CAP):
            kk = int(self.fam[i])
            if kk == code or kk == 0:
                return i
            i = (i + 1) % FAM_CAP
        return -1

    def familiar(self, pairs: np.ndarray, b: int) -> bool:
        """Some attribute code of the partner was trained in context b (familiarity is per (code, beyond_empty))."""
        for c in pairs[pairs != 0].tolist():
            key = fam_key(int(c), b)
            i = self._fam_slot(key)
            if i >= 0 and int(self.fam[i]) == key:
                return True
        return False

    def register(self, pairs: np.ndarray, b: int) -> None:
        for c in pairs[pairs != 0].tolist():
            key = fam_key(int(c), b)
            i = self._fam_slot(key)
            if i >= 0:
                self.fam[i] = key

    # ------------------------------------------------------------------ training
    def add_rows(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, y: np.ndarray, rng: Rng) -> None:
        for i in range(pu.shape[0]):
            m = int(min(self.rb_n[scope], RB_CAP))
            if m > 0:
                same = (np.all(self.rb_pairs[scope, :m, 0] == pu[i][None, :], axis=1)
                        & np.all(self.rb_pairs[scope, :m, 1] == pv[i][None, :], axis=1)
                        & (np.abs(self.rb_g[scope, :m, 1] - g[i, 1]) < 1e-6))
                hit = np.flatnonzero(same)
                if hit.size:
                    self.rb_y[scope, int(hit[0])] = y[i]
                    continue
            n = int(self.rb_n[scope])
            j = n if n < RB_CAP else rng.integers(n + 1)
            if j < RB_CAP:
                self.rb_pairs[scope, j, 0] = pu[i]
                self.rb_pairs[scope, j, 1] = pv[i]
                self.rb_g[scope, j] = g[i]
                self.rb_y[scope, j] = y[i]
            self.rb_n[scope] = n + 1

    def _replay(self, scope: int, rng: Rng) -> tuple[np.ndarray, ...]:
        pus, pvs, gs, ys = [], [], [], []
        for s in range(SCOPE_CAP - 1):
            n = int(min(self.rb_n[s], RB_CAP))
            if n == 0:
                continue
            if s == scope or (self.ewc_mode == 0 and self.use_replay and n <= 16):
                idx = np.arange(n)
            elif self.ewc_mode == 0 and self.use_replay:
                parts = []
                for sl in range(int(self.n_slots[0])):
                    cand = np.flatnonzero(self.rb_y[s, :n] == sl)
                    if cand.size:
                        parts.append(cand[rng.choice(cand.size, min(cand.size, 6))])
                if not parts:
                    continue
                idx = np.concatenate(parts)
            else:
                continue
            pus.append(self.rb_pairs[s, idx, 0])
            pvs.append(self.rb_pairs[s, idx, 1])
            gs.append(self.rb_g[s, idx])
            ys.append(self.rb_y[s, idx])
        if not pus:
            return (np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, G)),
                    np.zeros(0, dtype=np.int64))
        return np.concatenate(pus), np.concatenate(pvs), np.concatenate(gs), np.concatenate(ys)

    def _roleC_entries(self, scope: int) -> list[int]:
        """Entries whose canonical transitions join this training pass: every entry with cross-scope replay
        (mode 0), else only the entries written from this scope."""
        out = []
        for e in self.entries().tolist():
            if (self.ewc_mode == 0 and self.use_replay) or int(self.rc_meta[e, 2]) == scope:
                out.append(e)
        return out

    def _adam(self, grads: list[np.ndarray], lr: float, indices: tuple[int, ...] | range | None = None) -> None:
        self.t[0] += 1
        tt = int(self.t[0])
        lam = EWC_LAMBDA if self.ewc_mode in (0, 1) else 0.0
        ps = self.params()
        idx_iter = range(len(ps)) if indices is None else indices
        if self.use_dyna_v:
            inv_b1 = 1.0 / (1.0 - 0.9**tt)
            scale_b2 = math.sqrt(1.0 / (1.0 - 0.999**tt))
            step_lr = lr * inv_b1
            for i in idx_iter:
                p = ps[i]
                gi = grads[i]
                if lam != 0.0:
                    gi = gi + (lam * self.F_tot[i]) * (p - self.anchor[i])
                mi = self.m[i]
                vi = self.v[i]
                mi *= 0.9
                mi += 0.1 * gi
                vi *= 0.999
                vi += 0.001 * (gi * gi)
                p -= (step_lr * mi) / (np.sqrt(vi) * scale_b2 + 1e-8)
        else:
            for i in idx_iter:
                p = ps[i]
                gi = grads[i] + lam * self.F_tot[i] * (p - self.anchor[i])
                self.m[i] = 0.9 * self.m[i] + 0.1 * gi
                self.v[i] = 0.999 * self.v[i] + 0.001 * gi * gi
                p -= lr * (self.m[i] / (1 - 0.9**tt)) / (np.sqrt(self.v[i] / (1 - 0.999**tt)) + 1e-8)
        self.W_dir[0, 0] = max(float(self.W_dir[0, 0]), 0.25)
        self.W_dir[1, 1] = max(float(self.W_dir[1, 1]), 0.25)

    def _role_a_step(self, phu: np.ndarray, phv: np.ndarray, g: np.ndarray, y: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
        """Single-pass Role A forward + softmax_ce + backward reusing precomputed phi_rows (strictly for use_dyna_v)."""
        eu, ru = snorm(phu @ self.W_e)
        ev, rv = snorm(phv @ self.W_e)
        if self.backend == 0:
            ns = max(int(self.n_slots[0]), 1)
            B = self.B
            n = eu.shape[0]
            B_i = B.transpose(1, 0, 2).reshape(D, H * D)
            EuB = (eu @ B_i).reshape(n, H, D)
            EvB = (ev @ B_i).reshape(n, H, D)
            tf = (EuB * ev[:, None, :]).sum(axis=2)
            tb = (EvB * eu[:, None, :]).sum(axis=2)
            Cg = (g @ self.C[:ns].reshape(ns * K * 2 * H, G).T).reshape(n, ns, K, 2 * H)
            sk = (Cg[..., :H] * tf[:, None, None, :]).sum(axis=3) + (Cg[..., H:] * tb[:, None, None, :]).sum(axis=3)
            mx = sk.max(axis=2, keepdims=True)
            lse = (mx + np.log(np.exp(sk - mx).sum(axis=2, keepdims=True)))[:, :, 0]
            lg = np.zeros((n, S_CAP))
            lg[:, :ns] = lse - math.log(K) + self.bias[None, :ns]
            _, dlg = softmax_ce(lg, y, mask)
            sm = np.exp(sk - lse[:, :, None])
            dsk = dlg[:, :ns, None] * sm
            tt = np.concatenate([tf, tb], axis=1)
            dC = np.zeros_like(self.C)
            tg = (tt[:, :, None] * g[:, None, :]).reshape(n, 2 * H * G)
            dC[:ns] = (dsk.reshape(n, ns * K).T @ tg).reshape(ns, K, 2 * H, G)
            dtf = (dsk[:, :, :, None] * Cg[..., :H]).sum(axis=(1, 2))
            dtb = (dsk[:, :, :, None] * Cg[..., H:]).sum(axis=(1, 2))
            B_j = B.transpose(2, 0, 1).reshape(D, H * D)
            BEv = (ev @ B_j).reshape(n, H, D)
            BEu = (eu @ B_j).reshape(n, H, D)
            dB = (((dtf[:, :, None] * eu[:, None, :]).reshape(n, H * D).T @ ev).reshape(H, D, D)
                  + ((dtb[:, :, None] * ev[:, None, :]).reshape(n, H * D).T @ eu).reshape(H, D, D))
            deu = (dtf[:, :, None] * BEv).sum(axis=1) + (dtb[:, :, None] * EvB).sum(axis=1)
            dev = (dtf[:, :, None] * EuB).sum(axis=1) + (dtb[:, :, None] * BEu).sum(axis=1)
            dWe = phu.T @ snorm_back(eu, ru, deu) + phv.T @ snorm_back(ev, rv, dev)
            z = np.zeros_like
            return self._pad([dWe, z(self.e_null), z(self.E_c), dB, dC, dlg.sum(axis=0)])
        zin = np.concatenate([eu, ev, g], axis=1)
        a1 = np.tanh(zin @ self.W1a + self.b1a)
        lg = a1 @ self.W2a + self.b2a
        _, dlg = softmax_ce(lg, y, mask)
        dW2 = a1.T @ dlg
        da = (dlg @ self.W2a.T) * (1 - a1 * a1)
        dW1 = zin.T @ da
        dz = da @ self.W1a.T
        dWe = phu.T @ snorm_back(eu, ru, dz[:, :D]) + phv.T @ snorm_back(ev, rv, dz[:, D : 2 * D])
        z = np.zeros_like
        return self._pad([dWe, z(self.e_null), z(self.E_c), dW1, da.sum(axis=0), dW2, dlg.sum(axis=0)])

    def train(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, y: np.ndarray, rng: Rng,
              steps: int = 40, lr: float = 0.02, force_roleC: bool = False, use_prompt: bool = False,
              use_v1: bool = False) -> int:
        """One consolidation pass at episode end over episode rows + replay (+ Role C rows, + prompt replay when the
        episode was a prompt episode, + V1 replay when it produced guard rows). Returns steps."""
        for i in range(pv.shape[0]):
            self.register(pv[i], int(g[i, 1] > 0.5))
        if pu.shape[0]:
            self.add_rows(scope, pu, pv, g, y, rng)
        rpu, rpv, rg, ry = self._replay(scope, rng)
        ents = self.entries().tolist() if force_roleC else self._roleC_entries(scope)
        useC = len(ents) > 0
        rep_all = self.ewc_mode == 0 and bool(self.use_replay)
        useP = (bool(use_prompt) or rep_all) and int(self.pr_n[0]) > 0
        useV = (bool(use_v1) or rep_all) and int(self.v1_n[0]) > 0
        if rpu.shape[0] == 0 and not useC and not useP and not useV:
            return 0
        crow = [(e, *self.roleC_rows(e), int(self.rc_meta[e, 1])) for e in ents]
        ns = int(self.n_slots[0])
        mask = np.arange(S_CAP) < ns
        ppre = self._prompt_pre() if useP else None
        if self.use_dyna_v:
            has_ra = rpu.shape[0] > 0 and ns > 0
            phu_r = phi_rows(rpu) if has_ra else None
            phv_r = phi_rows(rpv) if has_ra else None
            n_p = len(self.params())
            for it in range(int(steps)):
                if has_ra:
                    grads = self._role_a_step(phu_r, phv_r, rg, ry, mask)
                else:
                    grads = [np.zeros_like(p) for p in self.params()]
                for e, cv, cc, cy, nst in crow:
                    if cv.size:
                        gc = self._role_c(cv, cc, cy, nst, e)[1]
                        for i in range(n_p):
                            grads[i] += gc[i]
                if useP and (use_prompt or (not force_roleC and int(steps) <= 60 and it % 7 == 0)):
                    gp = self._prompt_loss_grads(ppre)
                    if gp is not None:
                        w_p = 1.0 if use_prompt else 0.25
                        for i in range(n_p):
                            grads[i] += w_p * gp[i]
                if useV and (use_v1 or it % 2 == 0):
                    gv = self._v1_loss_grads()
                    if gv is not None:
                        for i in range(n_p):
                            grads[i] += gv[i]
                for i in range(n_p):
                    self.F_acc[i] += grads[i] * grads[i]
                self.F_cnt[0] += 1
                self._adam(grads, lr)
                self.steps[0] += 1
            if rpu.shape[0] >= 4 and ns > 0:
                self._calibrate(scope, rpu, rpv, rg, ry, mask)
            return int(steps)
        for it in range(int(steps)):
            grads = [np.zeros_like(p) for p in self.params()]
            if rpu.shape[0] and ns > 0:
                lg = self._role_a(rpu, rpv, rg, None)[0]
                _, dl = softmax_ce(lg, ry, mask)
                grads = self._role_a(rpu, rpv, rg, dl)[1]
            for e, cv, cc, cy, nst in crow:
                if cv.size:
                    gc = self._role_c(cv, cc, cy, nst, e)[1]
                    grads = [a + b for a, b in zip(grads, gc)]
            if useP and (use_prompt or (not force_roleC and int(steps) <= 60 and it % 7 == 0)):
                gp = self._prompt_loss_grads(ppre)
                if gp is not None:
                    w_p = 1.0 if use_prompt else 0.25
                    grads = [a + w_p * b for a, b in zip(grads, gp)]
            if useV and (use_v1 or it % 2 == 0):
                gv = self._v1_loss_grads()
                if gv is not None:
                    grads = [a + b for a, b in zip(grads, gv)]
            for i in range(len(grads)):
                self.F_acc[i] += grads[i] * grads[i]
            self.F_cnt[0] += 1
            self._adam(grads, lr)
            self.steps[0] += 1
        if rpu.shape[0] >= 4 and ns > 0:
            self._calibrate(scope, rpu, rpv, rg, ry, mask)
        return int(steps)

    def train_prompt_fast(self, steps: int = 6, lr: float = 0.02) -> int:
        ppre = self._prompt_pre()
        if ppre is None:
            return 0
        for _ in range(int(steps)):
            gp = self._prompt_loss_grads(ppre)
            if gp is None:
                return 0
            for i in range(len(gp)):
                self.F_acc[i] += gp[i] * gp[i]
            self.F_cnt[0] += 1
            self._adam(gp, lr)
            self.steps[0] += 1
        return int(steps)

    def train_roleC(self, scope: int, steps: int, lr: float, rng: Rng) -> int:
        """Initial operator training when the canonical entry is written (with current-scope Role A replay)."""
        return self.train(scope, np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, PAIR_CAP), dtype=np.int64),
                          np.zeros((0, G)), np.zeros(0, dtype=np.int64), rng, steps=steps, lr=lr)

    def _calibrate(self, scope: int, pu, pv, g, y, mask) -> None:
        lg = self._role_a(pu, pv, g, None)[0]
        best_t, best = 1.0, float("inf")
        for t in (0.5, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0, 3.0):
            p, _ = softmax_ce(lg / t, y, mask)
            nll = float(-np.log(p[np.arange(y.size), y] + 1e-12).mean())
            if nll < best - 1e-12:
                best_t, best = t, nll
        self.temp[scope] = best_t

    def consolidate_scope(self) -> None:
        """Called when the agent leaves a scope."""
        if int(self.F_cnt[0]) == 0:
            return
        for i, p in enumerate(self.params()):
            Fs = self.F_acc[i] / float(self.F_cnt[0])
            if self.ewc_mode == 0:
                den = self.F_tot[i] + Fs
                self.anchor[i] = np.where(den > 1e-8, (self.F_tot[i] * self.anchor[i] + Fs * p) / np.maximum(den, 1e-8), p)
                self.F_tot[i] = den
            elif self.ewc_mode == 1:
                self.anchor[i] = p.copy()
                self.F_tot[i] = Fs
            self.F_acc[i] = np.zeros_like(p)
        self.F_cnt[0] = 0

    # ------------------------------------------------------------------ Dyna-2 potential & entity analogy
    def embed_pairs(self, pairs: np.ndarray) -> np.ndarray:
        """Unit-norm entity embeddings [N, D] from attribute pair buckets only (excluding shared bias row F_HASH)."""
        phi_a = phi_rows(pairs)[:, :-1]
        e, _ = snorm(phi_a @ self.W_e[:-1])
        return e

    def analogy_vis_scores(self, e_p: np.ndarray, e_star: np.ndarray) -> np.ndarray:
        """Visual similarity [P, R] between raw entity codes e_p [P, D] and canonical concepts e_star [R, D]."""
        p_n, r_n = e_p.shape[0], e_star.shape[0]
        if p_n == 0 or r_n == 0:
            return np.zeros((p_n, r_n), dtype=np.float64)
        cos = e_p @ e_star.T
        if self.backend == 0:
            M = self._mat(self.c_ana)
            return cos + 0.25 * ((e_p @ M) @ e_star.T)
        ep_b = np.broadcast_to(e_p[:, None, :], (p_n, r_n, D))
        es_b = np.broadcast_to(e_star[None, :, :], (p_n, r_n, D))
        z = np.concatenate([ep_b, es_b], axis=2).reshape(p_n * r_n, 2 * D)
        return cos + 0.25 * np.tanh((z @ self.Wa_mlp + self.ba_mlp).reshape(p_n, r_n))

    def _pair_score(self, u: np.ndarray, v: np.ndarray, c_vec: np.ndarray, w_mlp: np.ndarray) -> np.ndarray:
        """Bilinear contraction u^T M(B) v (backend 0) or tanh([u, v] W) (backend 1) over leading batch dims."""
        if self.backend == 0:
            M = self._mat(c_vec)
            return ((u @ M) * v).sum(axis=-1)
        z = np.concatenate([u, v], axis=-1)
        return np.tanh(z @ w_mlp)[..., 0]

    def v_potential(self, d0: np.ndarray, z_self: np.ndarray, q_g: np.ndarray, e_rel: np.ndarray,
                    rel_mask: np.ndarray, e_blk: np.ndarray, blk_mask: np.ndarray,
                    goal_mask: np.ndarray, d_ent: np.ndarray | None = None,
                    d_blk: np.ndarray | None = None) -> np.ndarray:
        """Permanent neural-relational potential V_theta(s, g) [N] (design §2.3), clamped to 0 on goal states.

        d0[N]: pure metric/rank step lower bound (>= 0);
        z_self[N, D]: focal + carried entity code; q_g[N, D]: goal query;
        e_rel[N, M, D], rel_mask[N, M], d_ent[N, M]: active entities and relative coordinate distances;
        e_blk[N, K_b, D], blk_mask[N, K_b], d_blk[N, K_b]: blocking barriers and relative coordinate distances;
        goal_mask[N]: bool. Every learned head contributes in every state (no topological gate).
        """
        n = d0.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        self.inference_calls += n
        if self.backend == 0:
            cur_st = int(self.steps[0])
            if self._v_mats is None or self._v_cache_step != cur_st:
                self._v_mats = (self._mat(self.c_v_self), self._mat(self.c_v_ent), self._mat(self.c_v_blk))
                self._v_cache_step = cur_st
            Ms, Me, Mb = self._v_mats
            s_self = ((z_self @ Ms) * q_g).sum(axis=-1)
        else:
            s_self = self._pair_score(z_self, q_g, self.w_v, self.Wv_self)
        s_ent = np.zeros(n, dtype=np.float64)
        d_att = np.zeros(n, dtype=np.float64)
        has_e = np.zeros(n, dtype=bool)
        if e_rel.shape[1] > 0:
            if self.backend == 0:
                sc_e = np.tanh(((z_self @ Me)[:, None, :] * e_rel).sum(axis=-1))
            else:
                z_b = np.broadcast_to(z_self[:, None, :], e_rel.shape)
                sc_e = self._pair_score(z_b, e_rel, self.w_v, self.Wv_ent)
            has_e = rel_mask.any(axis=1)
            sc_em = np.where(rel_mask, sc_e, -1e9)
            s_ent = np.where(has_e, sc_em.max(axis=1), 0.0)
            if d_ent is not None:
                u_att = sc_em
                u_mx = u_att.max(axis=1, keepdims=True)
                ex_e = np.where(rel_mask, np.exp(np.clip(u_att - u_mx, -30.0, 0.0)), 0.0)
                a_e = ex_e / np.maximum(ex_e.sum(axis=1, keepdims=True), 1e-12)
                d_att = np.where(has_e, (a_e * d_ent).sum(axis=1), 0.0)
        c_blk = np.zeros(n, dtype=np.float64)
        if e_blk.shape[1] > 0:
            if self.backend == 0:
                sc_b = ((z_self @ Mb)[:, None, :] * e_blk).sum(axis=-1)
            else:
                z_k = np.broadcast_to(z_self[:, None, :], e_blk.shape)
                sc_b = self._pair_score(z_k, e_blk, self.w_v, self.Wv_blk)
            cost_b = softplus(sc_b + float(self.b_blk[0]))
            c_blk = np.where(blk_mask, cost_b, 0.0).sum(axis=1)
        del d_blk
        th_self = np.tanh(s_self)
        th_ent = np.tanh(s_ent)
        # Metric bound d0 kept unattenuated (V_theta <= -d0 everywhere); learned entity attraction enters only as an
        # additive non-negative subgoal cost lam * d_att, plus a learned non-negative potential (design §2.3)
        lam = np.where(has_e & (d_ent is not None), sigmoid(float(self.w_v[4]) + float(self.w_v[5]) * th_self), 0.0)
        d_eff = d0 + lam * d_att
        raw_pot = (float(self.w_v[0]) * th_self + float(self.w_v[1]) * th_ent
                   + float(self.w_v[2]) * c_blk + float(self.w_v[3]))
        v = -(d_eff + softplus(raw_pot))
        return np.where(goal_mask, 0.0, v)

    def train_align_we(self, pairs: np.ndarray, targets_e: np.ndarray, steps: int = 25, lr: float = 0.02,
                       weights: np.ndarray | None = None) -> int:
        """EWC-anchored cosine alignment of attribute-bucket rows W_e[:-1] toward canonical concept codes targets_e [M, D]."""
        if not self.use_dyna_v or pairs.shape[0] == 0:
            return 0
        phi_a = phi_rows(pairs)[:, :-1]
        m = float(pairs.shape[0])
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
            w = w / max(float(w.sum()), 1e-9)
        else:
            w = np.full((pairs.shape[0], 1), 1.0 / m, dtype=np.float64)
        n_steps = min(int(steps), 25)
        step_lr = min(float(lr), 0.02)
        for _ in range(n_steps):
            e, r = snorm(phi_a @ self.W_e[:-1])
            diff = (-4.0 * w) * targets_e
            dWe = np.zeros_like(self.W_e)
            dWe[:-1] = phi_a.T @ snorm_back(e, r, diff)
            grads = self._pad([dWe])
            self.F_acc[0] += dWe * dWe
            self.F_cnt[0] += 1
            self._adam(grads, step_lr, indices=(0,))
            self.steps[0] += 1
        return n_steps

    def train_analogy(self, e_p: np.ndarray, e_star: np.ndarray, r_idx: np.ndarray, steps: int = 12,
                      lr: float = 0.02) -> int:
        """EWC-anchored softmax cross-entropy training of the analogy operator (c_ana for backend 0, Wa_mlp / ba_mlp
        for backend 1) on behaviorally confirmed (raw entity code e_p[m], concept r_idx[m]) pairs over e_star [R, D].

        The shared basis self.B is held fixed here (as in V_theta distillation) so Role A/C are not perturbed.
        """
        if not self.use_dyna_v or e_p.shape[0] == 0 or e_star.shape[0] < 2:
            return 0
        m_n, r_n = e_p.shape[0], e_star.shape[0]
        y = np.zeros((m_n, r_n), dtype=np.float64)
        y[np.arange(m_n), r_idx] = 1.0
        ps = self.params()
        idx_wv = len(ps) - (6 if self.backend == 0 else 7)
        idx_a = idx_wv + 2
        tau = Z_ANA_TAU
        for _ in range(int(steps)):
            lg = tau * self.analogy_vis_scores(e_p, e_star)
            lg = lg - lg.max(axis=1, keepdims=True)
            pr = np.exp(lg)
            pr /= pr.sum(axis=1, keepdims=True)
            dlg = (pr - y) * (tau / float(m_n))  # d loss / d score
            grads = [np.zeros_like(p) for p in ps]
            if self.backend == 0:
                dM = 0.25 * (e_p.T @ dlg @ e_star)
                dc, _ = self._mat_back(self.c_ana, dM)
                grads[idx_a] = dc
                idx_list = (idx_a,)
            else:
                ep_b = np.broadcast_to(e_p[:, None, :], (m_n, r_n, D))
                es_b = np.broadcast_to(e_star[None, :, :], (m_n, r_n, D))
                z = np.concatenate([ep_b, es_b], axis=2).reshape(m_n * r_n, 2 * D)
                t = np.tanh(z @ self.Wa_mlp + self.ba_mlp)
                g_t = (0.25 * dlg.reshape(-1, 1)) * (1.0 - t * t)
                grads[idx_a] = z.T @ g_t
                grads[idx_a + 1] = g_t.sum(axis=0)
                idx_list = (idx_a, idx_a + 1)
            for i in idx_list:
                self.F_acc[i] += grads[i] * grads[i]
            self.F_cnt[0] += 1
            self._adam(grads, lr, indices=idx_list)
            self.steps[0] += 1
        return int(steps)

    def train_v_theta(self, d0: np.ndarray, z_self: np.ndarray, q_g: np.ndarray, e_rel: np.ndarray,
                      rel_mask: np.ndarray, e_blk: np.ndarray, blk_mask: np.ndarray,
                      goal_mask: np.ndarray, v_target: np.ndarray, steps: int = 12, lr: float = 0.015,
                      d_ent: np.ndarray | None = None, d_blk: np.ndarray | None = None) -> int:
        """Episode-end EWC-anchored distillation of V_theta(s, g) toward grounded trajectory values v_target [N]."""
        if not self.use_dyna_v or d0.shape[0] == 0:
            return 0
        live = ~goal_mask
        if not bool(live.any()):
            return 0
        d0 = d0[live]
        z_self = z_self[live]
        q_g = q_g[live]
        e_rel = e_rel[live]
        rel_mask = rel_mask[live]
        e_blk = e_blk[live]
        blk_mask = blk_mask[live]
        v_target = v_target[live]
        de_live = d_ent[live] if d_ent is not None else None
        del d_blk
        n = d0.shape[0]
        inv_n = 1.0 / float(n)
        ps = self.params()
        idx_wv = len(ps) - (6 if self.backend == 0 else 7)
        for _ in range(int(steps)):
            grads = [np.zeros_like(p) for p in ps]
            if self.backend == 0:
                Ms = self._mat(self.c_v_self)
                s_self = ((z_self @ Ms) * q_g).sum(axis=1)
            else:
                zs_in = np.concatenate([z_self, q_g], axis=1)
                s_self = np.tanh(zs_in @ self.Wv_self)[:, 0]
            s_ent = np.zeros(n, dtype=np.float64)
            d_att = np.zeros(n, dtype=np.float64)
            best_e = np.zeros(n, dtype=np.int64)
            has_e = np.zeros(n, dtype=bool)
            sc_e_raw = np.zeros((n, e_rel.shape[1]), dtype=np.float64)
            a_e = np.zeros((n, e_rel.shape[1]), dtype=np.float64)
            if e_rel.shape[1] > 0:
                z_b = np.broadcast_to(z_self[:, None, :], e_rel.shape)
                if self.backend == 0:
                    sc_e_raw = np.tanh(self._pair_score(z_b, e_rel, self.c_v_ent, self.w_v))
                else:
                    sc_e_raw = self._pair_score(z_b, e_rel, self.w_v, self.Wv_ent)
                has_e = rel_mask.any(axis=1)
                sc_em = np.where(rel_mask, sc_e_raw, -1e9)
                best_e = sc_em.argmax(axis=1)
                s_ent = np.where(has_e, sc_em[np.arange(n), best_e], 0.0)
                if de_live is not None:
                    u_att = sc_em
                    u_mx = u_att.max(axis=1, keepdims=True)
                    ex_e = np.where(rel_mask, np.exp(np.clip(u_att - u_mx, -30.0, 0.0)), 0.0)
                    a_e = ex_e / np.maximum(ex_e.sum(axis=1, keepdims=True), 1e-12)
                    d_att = np.where(has_e, (a_e * de_live).sum(axis=1), 0.0)
            c_blk = np.zeros(n, dtype=np.float64)
            has_b = np.zeros(n, dtype=bool)
            sc_b_raw = np.zeros((n, e_blk.shape[1]), dtype=np.float64)
            if e_blk.shape[1] > 0:
                z_k = np.broadcast_to(z_self[:, None, :], e_blk.shape)
                if self.backend == 0:
                    sc_b_raw = self._pair_score(z_k, e_blk, self.c_v_blk, self.w_v)
                else:
                    sc_b_raw = self._pair_score(z_k, e_blk, self.w_v, self.Wv_blk)
                cost_b = softplus(sc_b_raw + float(self.b_blk[0]))
                has_b = blk_mask.any(axis=1)
                c_blk = np.where(blk_mask, cost_b, 0.0).sum(axis=1)
            th_self = np.tanh(s_self)
            th_ent = np.tanh(s_ent)
            use_att = has_e & (de_live is not None)
            lam = np.where(use_att, sigmoid(float(self.w_v[4]) + float(self.w_v[5]) * th_self), 0.0)
            d_eff = d0 + lam * d_att
            raw_pot = (float(self.w_v[0]) * th_self + float(self.w_v[1]) * th_ent
                       + float(self.w_v[2]) * c_blk + float(self.w_v[3]))
            v_pred = -(d_eff + softplus(raw_pot))
            # Scale-invariant relative loss: divide squared residual by (1 + d_scale)^2
            d_scale = np.maximum(d0, np.abs(v_target))
            rel_w = 1.0 / ((1.0 + d_scale) * (1.0 + d_scale))
            err = v_pred - v_target
            dv = (err * rel_w) * inv_n
            dtot = -dv
            draw = dtot * sigmoid(raw_pot)
            dlam = np.where(use_att, dtot * d_att, 0.0)
            dsig_lam = dlam * lam * (1.0 - lam)
            grads[idx_wv][0] = float((draw * th_self).sum()) + 0.01 * float(self.w_v[0])
            grads[idx_wv][1] = float((draw * th_ent).sum()) + 0.01 * float(self.w_v[1])
            grads[idx_wv][2] = float((draw * c_blk).sum())
            grads[idx_wv][3] = float(draw.sum())
            grads[idx_wv][4] = float(dsig_lam.sum())
            grads[idx_wv][5] = float((dsig_lam * th_self).sum())
            ds_self = (draw * float(self.w_v[0]) + dsig_lam * float(self.w_v[5])) * (1.0 - th_self * th_self)
            dsc_e = np.zeros((n, e_rel.shape[1]), dtype=np.float64)
            if e_rel.shape[1] > 0 and bool(has_e.any()):
                ds_ent = np.where(has_e, draw * float(self.w_v[1]) * (1.0 - th_ent * th_ent), 0.0)
                dsc_e[np.arange(n), best_e] += ds_ent
                if de_live is not None:
                    du = (dtot * lam)[:, None] * a_e * (de_live - d_att[:, None]) * rel_mask
                    dsc_e += du
            dsc_b = np.zeros((n, e_blk.shape[1]), dtype=np.float64)
            if e_blk.shape[1] > 0 and bool(has_b.any()):
                dc_cost = np.where(blk_mask, (draw * float(self.w_v[2]))[:, None], 0.0)
                dsc_b = dc_cost * sigmoid(sc_b_raw + float(self.b_blk[0])) * blk_mask
                grads[idx_wv + 1][0] = float(dsc_b.sum())
            if self.backend == 0:
                dM_s = (z_self * ds_self[:, None]).T @ q_g
                dc_s, _ = self._mat_back(self.c_v_self, dM_s)
                grads[idx_wv + 3] = dc_s
                if e_rel.shape[1] > 0 and bool(has_e.any()):
                    dsc_e_lin = dsc_e * (1.0 - sc_e_raw * sc_e_raw)
                    e_w = (dsc_e_lin[:, :, None] * e_rel).sum(axis=1)
                    dM_e = z_self.T @ e_w
                    dc_e, _ = self._mat_back(self.c_v_ent, dM_e)
                    grads[idx_wv + 4] = dc_e
                if e_blk.shape[1] > 0 and bool(has_b.any()):
                    b_w = (dsc_b[:, :, None] * e_blk).sum(axis=1)
                    dM_b = z_self.T @ b_w
                    dc_b, _ = self._mat_back(self.c_v_blk, dM_b)
                    grads[idx_wv + 5] = dc_b
                # Stop-grad shared basis self.B inside V_theta distillation to prevent drifting Role A/C
                grads[3] = np.zeros_like(self.B)
            else:
                grads[idx_wv + 4] = zs_in.T @ ((ds_self * (1.0 - s_self * s_self))[:, None])
                if e_rel.shape[1] > 0 and bool(has_e.any()):
                    ze_all = np.concatenate([np.broadcast_to(z_self[:, None, :], e_rel.shape), e_rel], axis=-1).reshape(-1, 2 * D)
                    se_all = sc_e_raw.reshape(-1)
                    ge_all = (dsc_e.reshape(-1) * (1.0 - se_all * se_all))[:, None]
                    grads[idx_wv + 5] = ze_all.T @ ge_all
                if e_blk.shape[1] > 0 and bool(has_b.any()):
                    zb_all = np.concatenate([np.broadcast_to(z_self[:, None, :], e_blk.shape), e_blk], axis=-1).reshape(-1, 2 * D)
                    sb_all = sc_b_raw.reshape(-1)
                    gb_all = (dsc_b.reshape(-1) * (1.0 - sb_all * sb_all))[:, None]
                    grads[idx_wv + 6] = zb_all.T @ gb_all
            for i in range(idx_wv, len(grads)):
                self.F_acc[i] += grads[i] * grads[i]
            self.F_cnt[0] += 1
            self._adam(grads, lr, indices=range(idx_wv, len(ps)))
            self.steps[0] += 1
        return int(steps)

    # ------------------------------------------------------------------ persistence
    def arrays(self) -> list[np.ndarray]:
        core = self.params() + [self.t, self.F_cnt, self.temp, self.rb_pairs, self.rb_g, self.rb_y, self.rb_n,
                                self.fam, self.n_slots, self.rc_T, self.rc_meta, self.steps, self.pr_tok, self.pr_w,
                                self.pr_rho, self.pr_pairs, self.pr_adj, self.pr_meta, self.pr_n, self.v1_c, self.v1_p,
                                self.v1_y, self.v1_n]
        return core + self.m + self.v + self.F_tot + self.anchor + self.F_acc

    def load(self, arrs: list[np.ndarray]) -> None:
        self._v_cache_step = -1
        self._v_mats = None
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src


def fam_key(code: int, b: int) -> int:
    k = mix64(int(code) ^ (0x5BD1E995 * (int(b) + 1)))
    return k if k != 0 else 1


def param_count(backend: int, use_dyna_v: int = 0) -> int:
    """Trainable parameters of a backend (backends 0 and 1 share W_e, e_null and E_c; backend 2 has none)."""
    shared = F_IN * D + D + CE * M_MAX * D + T_CAP * D + 4
    if backend == 0:
        extra = (4 * 2 * H + 7) if use_dyna_v else 0
        return shared + H * D * D + S_CAP * K * 2 * H * G + S_CAP + CE * NC * 2 * H + 3 * 2 * H + 1 + extra
    if backend == 1:
        extra = (4 * 2 * D + 8) if use_dyna_v else 0
        return (shared + (2 * D + G) * HA + HA + HA * S_CAP + S_CAP + (D + CE * NC) * HC + HC + HC * D
                + 2 * D * HP + 3 * HP + 2 * D * HV + 2 * HV + 1 + extra)
    return 0


TAB_CAP = 512


class TabCore:
    """Backend 2 (symbolic_tabular_planner_baseline): exact (partner attribute hash, beyond_empty) -> effect slot
    contact memory and exact composition of the canonical tables. Zero neural parameters."""

    def __init__(self, seed: int) -> None:
        self.backend = 2
        self.ewc_mode = 0
        self.tk_key = np.zeros(TAB_CAP, dtype=np.int64)
        self.tk_b = np.zeros(TAB_CAP, dtype=np.int64)
        self.tk_slot = np.zeros(TAB_CAP, dtype=np.int64)
        self.tk_n = np.zeros(1, dtype=np.int64)
        self.n_slots = np.zeros(1, dtype=np.int64)
        self.rc_T = np.full((CE, NC, M_MAX), -1, dtype=np.int64)
        self.rc_meta = np.zeros((CE, 3), dtype=np.int64)
        self.rc_meta[:, 2] = -1
        self.steps = np.zeros(1, dtype=np.int64)
        self.temp = np.ones(SCOPE_CAP)
        self.inference_calls = 0
        self.tv_key = np.zeros(V1_CAP, dtype=np.int64)  # exact (carried hash, partner hash) -> (successes, failures)
        self.tv_cnt = np.zeros((V1_CAP, 2), dtype=np.int64)
        self.tv_n = np.zeros(1, dtype=np.int64)
        del seed

    def params(self) -> list[np.ndarray]:
        return []

    def basis_tensors(self) -> list[np.ndarray]:
        return []

    def _find(self, key: int, b: int) -> int:
        n = int(self.tk_n[0])
        hit = np.flatnonzero((self.tk_key[:n] == key) & (self.tk_b[:n] == b))
        return int(hit[0]) if hit.size else -1

    def clean_contact_pairs(self, fu: np.ndarray, pv: np.ndarray, bb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        del bb
        return fu, pv

    def predict(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.inference_calls += int(pv.shape[0])
        out = np.zeros((pv.shape[0], S_CAP))
        keys = hash_rows(pv, (pv != 0).sum(axis=1))
        for i in range(pv.shape[0]):
            j = self._find(int(keys[i]), int(g[i, 1] > 0.5))
            if j >= 0:
                out[i, int(self.tk_slot[j])] = 1.0
        del scope, pu
        return out

    def familiar(self, pairs: np.ndarray, b: int) -> bool:
        key = int(hash_rows(pairs[None, :], np.array([int((pairs != 0).sum())]))[0])
        n = int(self.tk_n[0])
        return bool(np.any((self.tk_key[:n] == key) & (self.tk_b[:n] == int(b))))

    @staticmethod
    def _tv(cp: np.ndarray, pp: np.ndarray) -> np.ndarray:
        cp = np.asarray(cp).reshape(-1, PAIR_CAP)
        pp = np.asarray(pp).reshape(-1, PAIR_CAP)
        hc = hash_rows(cp, (cp != 0).sum(axis=1))
        hp = hash_rows(pp, (pp != 0).sum(axis=1))
        k = np.array([mix64(int(a) * 7 + 3) ^ int(b) for a, b in zip(hc.tolist(), hp.tolist())], dtype=np.int64)
        return np.where(k == 0, 1, k)

    def v1_prob(self, cp: np.ndarray, pp: np.ndarray) -> np.ndarray:
        """Exact memory: the observed success rate of this exact (carried hash, partner hash) pair, 0 when unseen."""
        self.inference_calls += 1
        keys = self._tv(cp, pp)
        n = int(self.tv_n[0])
        out = np.zeros(keys.size)
        for i, k in enumerate(keys.tolist()):
            hit = np.flatnonzero(self.tv_key[:n] == k)
            if hit.size:
                s_, f_ = (int(x) for x in self.tv_cnt[int(hit[0])])
                out[i] = s_ / float(max(s_ + f_, 1))
        return out

    def add_v1(self, cp: np.ndarray, pp: np.ndarray, y: int, rng: Rng) -> None:
        k = int(self._tv(cp, pp)[0])
        n = int(self.tv_n[0])
        hit = np.flatnonzero(self.tv_key[:n] == k)
        if hit.size:
            j = int(hit[0])
        elif n < V1_CAP:
            j = n
            self.tv_key[j] = k
            self.tv_n[0] = n + 1
        else:
            return
        self.tv_cnt[j, 0 if y else 1] += 1
        del rng

    def train(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, y: np.ndarray, rng: Rng,
              steps: int = 40, lr: float = 0.02, force_roleC: bool = False, use_prompt: bool = False,
              use_v1: bool = False) -> int:
        del use_prompt, use_v1
        if pv.shape[0] == 0:
            return 0
        keys = hash_rows(pv, (pv != 0).sum(axis=1))
        for i in range(pv.shape[0]):
            b = int(g[i, 1] > 0.5)
            j = self._find(int(keys[i]), b)
            if j < 0 and int(self.tk_n[0]) < TAB_CAP:
                j = int(self.tk_n[0])
                self.tk_n[0] += 1
                self.tk_key[j] = int(keys[i])
                self.tk_b[j] = b
            if j >= 0:
                self.tk_slot[j] = int(y[i])
        del scope, pu, rng, steps, lr, force_roleC
        return 0

    def train_prompt_fast(self, steps: int = 12, lr: float = 0.02) -> int:
        del steps, lr
        return 0

    def train_roleC(self, scope: int, steps: int, lr: float, rng: Rng) -> int:
        return 0

    def consolidate_scope(self) -> None:
        return None

    set_canonical = RelCore.set_canonical
    entries = RelCore.entries
    roleC_rows = RelCore.roleC_rows
    compose_eval = RelCore.compose_eval

    def compose_accuracy(self, k: int, n_seq: int, rng: Rng, T_ref: np.ndarray | None = None, e: int = 0) -> float:
        hits, n = self.compose_eval(e, k, n_seq, rng, T_ref)[:2]
        return hits / float(max(n, 1))

    def rollout(self, e: int, v0: int, cs: np.ndarray) -> int:
        """Exact table composition c_T (the symbolic reference)."""
        v = int(v0)
        for c in cs.tolist():
            v = int(self.rc_T[e, c, v])
        self.inference_calls += int(cs.size)
        return v

    def overwrite_roleC(self, e: int, c: int, v: int, v2: int, scope: int, rng: Rng) -> int:
        if 0 <= e < CE and int(self.rc_T[e, c, v]) >= 0:
            self.rc_T[e, c, v] = v2
        return 0

    def embed_pairs(self, pairs: np.ndarray) -> np.ndarray:
        return np.zeros((pairs.shape[0], D), dtype=np.float64)

    def analogy_vis_scores(self, e_p: np.ndarray, e_star: np.ndarray) -> np.ndarray:
        return np.zeros((e_p.shape[0], e_star.shape[0]), dtype=np.float64)

    def v_potential(self, d0: np.ndarray, z_self: np.ndarray, q_g: np.ndarray, e_rel: np.ndarray,
                    rel_mask: np.ndarray, e_blk: np.ndarray, blk_mask: np.ndarray,
                    goal_mask: np.ndarray, d_ent: np.ndarray | None = None,
                    d_blk: np.ndarray | None = None) -> np.ndarray:
        return np.where(goal_mask, 0.0, -d0)

    def train_align_we(self, pairs: np.ndarray, targets_e: np.ndarray, steps: int = 25, lr: float = 0.02) -> int:
        return 0

    def train_v_theta(self, d0: np.ndarray, z_self: np.ndarray, q_g: np.ndarray, e_rel: np.ndarray,
                      rel_mask: np.ndarray, e_blk: np.ndarray, blk_mask: np.ndarray,
                      goal_mask: np.ndarray, v_target: np.ndarray, steps: int = 12, lr: float = 0.015,
                      d_ent: np.ndarray | None = None, d_blk: np.ndarray | None = None) -> int:
        return 0

    def train_analogy(self, e_p: np.ndarray, e_star: np.ndarray, r_idx: np.ndarray, steps: int = 12,
                      lr: float = 0.02) -> int:
        return 0

    def arrays(self) -> list[np.ndarray]:
        return [self.tk_key, self.tk_b, self.tk_slot, self.tk_n, self.n_slots, self.rc_T, self.rc_meta, self.steps,
                self.temp, self.tv_key, self.tv_cnt, self.tv_n]

    def load(self, arrs: list[np.ndarray]) -> None:
        self._v_cache_step = -1
        self._v_mats = None
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src
