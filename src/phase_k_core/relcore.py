"""Pillar 1: calibrated feasibility scorer + precision-consolidated continual learning (numpy, float64).

Role A scorer over prototype codes (two unary slots: 0 = PASS, 1 = PUSH), null role e_u = e_0:
  backend 0 (CalibratedRelMatrixCore):  M_{s,k} = sum_h C[s,k,h] B_h + C[s,k,H+h] B_h^T,
      logit = logsumexp_k(e_u^T M_{s,k} e_v) - log K + b_s,   e = x / sqrt(|x|^2 + eps^2), x = phi W_e
  backend 1 (fair_adapted_mlp_numeric):  logit = w2 . tanh(W1 [e_u, e_v, slot_emb_s] + b1) + b_s
Continual learning: empirical diagonal Fisher from squared minibatch gradients; at scope consolidation
  F_tot <- F_tot + F_scope,  theta* <- (F_tot theta* + F_scope theta) / (F_tot + F_scope)   (precision mode)
  theta* <- theta, F_tot <- F_scope                                                    (naive control)
with stratified cross-scope replay (>= 2 rows per prior scope and slot). Calibration is per scope
(temperature grid on NLL, Laplace precision per scope and slot).

Group-composition probe (diagnostic for B7): canonical ego transitions learned as operators.
  relmatrix: h <- snorm(M_a h), M_a = sum_h a_f[a,h] B'_h + a_b[a,h] B'_h^T, with B' a trainable copy of the
             shared basis taken when the probe is trained (8,320 parameters + 4 x 32 ego codes)
  MLP:       h <- snorm(W2^T tanh(W1 [h, onehot a] + b1)), width 114 (8,322 parameters + 4 x 32 ego codes)
Both are trained on one-step transitions only and rolled out k = 4..6 steps without snapping.
"""

from __future__ import annotations

import math

import numpy as np

from .state import A_MAX, E_MAX, F_IN, PAIR_CAP, SCOPE_CAP, Rng

D = 32
H = 8
K = 2
HID = 48
SEMB = 8
N_SLOTS = 2
EPS = 1e-3
RB_CAP = 64
FAM_CAP = 2048
EWC_LAMBDA = 1.0
L2 = 0.01
TAU_PROBE = 8.0
PHID = 114  # MLP probe width matched to the operator probe's parameter count (~8.3k each)


def snorm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.sqrt((x * x).sum(axis=-1, keepdims=True) + EPS * EPS)
    return x / r, r


def snorm_back(e: np.ndarray, r: np.ndarray, de: np.ndarray) -> np.ndarray:
    return (de - e * (e * de).sum(axis=-1, keepdims=True)) / r


def _sig(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class Scorer:
    def __init__(self, backend: int, seed: int, ewc_mode: int) -> None:
        self.backend = int(backend)
        self.ewc_mode = int(ewc_mode)  # 0 precision-weighted + replay, 1 naive overwrite, 2 none (destructive)
        g = np.random.default_rng([int(seed), 4242])
        self.W_e = g.standard_normal((F_IN, D)) / math.sqrt(F_IN)
        e0 = g.standard_normal(D)
        self.e0 = e0 / np.linalg.norm(e0)
        q = np.linalg.qr(g.standard_normal((H * D, D)))[0].reshape(H, D, D) * math.sqrt(D / H)
        self.B = q.copy()
        self.C = 0.05 * g.standard_normal((N_SLOTS, K, 2 * H))
        self.bias = np.zeros(N_SLOTS)
        self.semb = 0.1 * g.standard_normal((N_SLOTS, SEMB))
        self.W1 = g.standard_normal((2 * D + SEMB, HID)) / math.sqrt(2 * D + SEMB)
        self.b1 = np.zeros(HID)
        self.W2 = 0.01 * g.standard_normal(HID)
        # group-composition probe parameters
        self.pa = 0.3 * g.standard_normal((A_MAX, 2 * H))
        self.pB = self.B.copy()
        self.pE = g.standard_normal((E_MAX, D))
        self.pEm = g.standard_normal((E_MAX, D))
        self.pW1 = g.standard_normal((D + A_MAX, PHID)) / math.sqrt(D + A_MAX)
        self.pb1 = np.zeros(PHID)
        self.pW2 = g.standard_normal((PHID, D)) / math.sqrt(PHID)
        self.probe_trained = np.zeros(1, dtype=np.int64)
        # continual-learning state
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = np.zeros(1, dtype=np.int64)
        self.F_tot = [np.zeros_like(p) for p in self.params()]
        self.anchor = [p.copy() for p in self.params()]
        self.F_acc = [np.zeros_like(p) for p in self.params()]
        self.F_cnt = np.zeros(1, dtype=np.int64)
        self.temp = np.ones(SCOPE_CAP)
        self.lap = np.ones((SCOPE_CAP, N_SLOTS))
        self.rb_phi = np.zeros((SCOPE_CAP, RB_CAP, F_IN))
        self.rb_slot = np.zeros((SCOPE_CAP, RB_CAP), dtype=np.int64)
        self.rb_y = np.zeros((SCOPE_CAP, RB_CAP))
        self.rb_n = np.zeros(SCOPE_CAP, dtype=np.int64)  # rows offered (reservoir)
        self.fam = np.zeros(FAM_CAP, dtype=np.int64)
        self.steps = np.zeros(1, dtype=np.int64)
        self.inference_calls = 0

    # ------------------------------------------------------------------ parameter list (backend specific)
    def params(self) -> list[np.ndarray]:
        if self.backend == 0:
            return [self.W_e, self.e0, self.B, self.C, self.bias]
        return [self.W_e, self.e0, self.semb, self.W1, self.b1, self.W2, self.bias]

    # ------------------------------------------------------------------ forward / backward
    def _forward(self, phi: np.ndarray, slot: np.ndarray, want_grad: bool, g_out: np.ndarray | None = None):
        x = phi @ self.W_e
        ev, r = snorm(x)
        u, ru = snorm(self.e0[None, :])
        u = u[0]
        if self.backend == 0:
            uB = np.einsum("i,hij->hj", u, self.B)
            Bu = np.einsum("hij,j->hi", self.B, u)
            tf = ev @ uB.T
            tb = ev @ Bu.T
            Cs = self.C[slot]
            sk = np.einsum("nkh,nh->nk", Cs[:, :, :H], tf) + np.einsum("nkh,nh->nk", Cs[:, :, H:], tb)
            m = sk.max(axis=1, keepdims=True)
            lse = (m + np.log(np.exp(sk - m).sum(axis=1, keepdims=True)))[:, 0]
            logit = lse - math.log(K) + self.bias[slot]
            if not want_grad:
                return logit, None
            g = g_out
            sm = np.exp(sk - lse[:, None])
            dsk = g[:, None] * sm
            dC = np.zeros_like(self.C)
            np.add.at(dC, slot, dsk[:, :, None] * np.concatenate([tf, tb], axis=1)[:, None, :])
            dtf = np.einsum("nk,nkh->nh", dsk, Cs[:, :, :H])
            dtb = np.einsum("nk,nkh->nh", dsk, Cs[:, :, H:])
            duB = dtf.T @ ev
            dBu = dtb.T @ ev
            dB = np.einsum("i,hj->hij", u, duB) + np.einsum("hi,j->hij", dBu, u)
            dev = dtf @ uB + dtb @ Bu
            du = np.einsum("hj,hij->i", duB, self.B) + np.einsum("hi,hij->j", dBu, self.B)
            dbias = np.zeros_like(self.bias)
            np.add.at(dbias, slot, g)
            dx = snorm_back(ev, r, dev)
            dWe = phi.T @ dx
            de0 = snorm_back(u[None, :], ru, du[None, :])[0]
            return logit, [dWe, de0, dB, dC, dbias]
        z = np.concatenate([np.broadcast_to(u, ev.shape), ev, self.semb[slot]], axis=1)
        a = z @ self.W1 + self.b1
        h = np.tanh(a)
        logit = h @ self.W2 + self.bias[slot]
        if not want_grad:
            return logit, None
        g = g_out
        dW2 = h.T @ g
        da = (g[:, None] * self.W2[None, :]) * (1.0 - h * h)
        dW1 = z.T @ da
        db1 = da.sum(axis=0)
        dz = da @ self.W1.T
        du = dz[:, :D].sum(axis=0)
        dev = dz[:, D : 2 * D]
        dsemb = np.zeros_like(self.semb)
        np.add.at(dsemb, slot, dz[:, 2 * D :])
        dbias = np.zeros_like(self.bias)
        np.add.at(dbias, slot, g)
        dx = snorm_back(ev, r, dev)
        dWe = phi.T @ dx
        de0 = snorm_back(u[None, :], ru, du[None, :])[0]
        return logit, [dWe, de0, dsemb, dW1, db1, dW2, dbias]

    def logits(self, phi: np.ndarray, slot: np.ndarray) -> np.ndarray:
        self.inference_calls += int(phi.shape[0])
        return self._forward(phi, slot, False)[0]

    def predict(self, scope: int, phi: np.ndarray) -> tuple[float, float]:
        """Moderated (P(pass), P(push)) for one prototype feature vector."""
        lg = self.logits(np.stack([phi, phi]), np.array([0, 1], dtype=np.int64)) / float(self.temp[scope])
        var = 1.0 / self.lap[scope]
        mod = lg / np.sqrt(1.0 + math.pi * var / 8.0)
        p = _sig(mod)
        return float(p[0]), float(p[1])

    # ------------------------------------------------------------------ familiarity of attribute pairs
    def _fam_slot(self, code: int) -> int:
        i = int(np.uint64(code & ((1 << 64) - 1)) % np.uint64(FAM_CAP))
        for _ in range(FAM_CAP):
            k = int(self.fam[i])
            if k == code or k == 0:
                return i
            i = (i + 1) % FAM_CAP
        return -1

    def familiar(self, pairs: np.ndarray) -> bool:
        for c in pairs[pairs != 0].tolist():
            i = self._fam_slot(int(c))
            if i >= 0 and int(self.fam[i]) == int(c):
                return True
        return False

    def register(self, pairs: np.ndarray) -> None:
        for c in pairs[pairs != 0].tolist():
            i = self._fam_slot(int(c))
            if i >= 0:
                self.fam[i] = int(c)

    # ------------------------------------------------------------------ training
    def _replay_rows(self, scope: int, rng: Rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phis, slots, ys = [], [], []
        for s in range(SCOPE_CAP - 1):
            n = int(min(self.rb_n[s], RB_CAP))
            if n == 0:
                continue
            if s == scope:
                phis.append(self.rb_phi[s, :n])
                slots.append(self.rb_slot[s, :n])
                ys.append(self.rb_y[s, :n])
            elif self.ewc_mode == 0:
                for sl in range(N_SLOTS):
                    idx = np.flatnonzero(self.rb_slot[s, :n] == sl)
                    if idx.size == 0:
                        continue
                    pick = idx[rng.choice(idx.size, 4)]
                    phis.append(self.rb_phi[s, pick])
                    slots.append(self.rb_slot[s, pick])
                    ys.append(self.rb_y[s, pick])
        if not phis:
            return np.zeros((0, F_IN)), np.zeros(0, dtype=np.int64), np.zeros(0)
        return np.concatenate(phis), np.concatenate(slots), np.concatenate(ys)

    def add_rows(self, scope: int, phi: np.ndarray, slot: np.ndarray, y: np.ndarray, rng: Rng) -> None:
        for i in range(phi.shape[0]):
            n = int(self.rb_n[scope])
            if n < RB_CAP:
                j = n
            else:
                j = rng.integers(n + 1)
            if j < RB_CAP:
                self.rb_phi[scope, j] = phi[i]
                self.rb_slot[scope, j] = slot[i]
                self.rb_y[scope, j] = y[i]
            self.rb_n[scope] = n + 1

    def train(self, scope: int, phi: np.ndarray, slot: np.ndarray, y: np.ndarray, pairs: np.ndarray, rng: Rng,
              steps: int = 40, lr: float = 0.02) -> int:
        """One consolidation pass at episode end. Returns optimizer steps taken."""
        if phi.shape[0] == 0:
            return 0
        for i in range(pairs.shape[0]):
            self.register(pairs[i])
        self.add_rows(scope, phi, slot, y, rng)
        rp, rs, ry = self._replay_rows(scope, rng)
        X = np.concatenate([phi, rp]) if rp.shape[0] else phi
        S = np.concatenate([slot, rs]) if rs.shape[0] else slot
        Y = np.concatenate([y, ry]) if ry.shape[0] else y
        w = np.ones_like(Y)
        for sl in range(N_SLOTS):
            m = S == sl
            npos, nneg = float(Y[m].sum()), float((1 - Y[m]).sum())
            if npos > 0 and nneg > 0:
                w[m & (Y > 0.5)] = float(np.clip(nneg / npos, 0.4, 2.5))
        params = self.params()
        lam = EWC_LAMBDA if self.ewc_mode in (0, 1) else 0.0
        for _ in range(int(steps)):
            lg, _ = self._forward(X, S, False)
            g = (_sig(lg) - Y) * w / w.sum()
            _, grads = self._forward(X, S, True, g)
            for i in range(len(params)):
                self.F_acc[i] += grads[i] * grads[i]
            self.F_cnt[0] += 1
            self.t[0] += 1
            tt = int(self.t[0])
            for i, p in enumerate(params):
                gi = grads[i] + lam * self.F_tot[i] * (p - self.anchor[i])
                if (self.backend == 0 and i == 3) or (self.backend == 1 and i in (2, 5)):
                    gi = gi + L2 * p
                self.m[i] = 0.9 * self.m[i] + 0.1 * gi
                self.v[i] = 0.999 * self.v[i] + 0.001 * gi * gi
                mh = self.m[i] / (1 - 0.9**tt)
                vh = self.v[i] / (1 - 0.999**tt)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
            self.steps[0] += 1
        self._calibrate(scope, X, S, Y)
        return int(steps)

    def _calibrate(self, scope: int, X: np.ndarray, S: np.ndarray, Y: np.ndarray) -> None:
        if Y.size < 4:
            return
        lg, _ = self._forward(X, S, False)
        best_t, best = 1.0, float("inf")
        for t in (0.5, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0, 3.0):
            z = lg / t
            nll = float(np.mean(np.logaddexp(0.0, z) - Y * z))
            if nll < best - 1e-12:
                best_t, best = t, nll
        self.temp[scope] = best_t
        p = _sig(lg / best_t)
        prec = np.ones(N_SLOTS)
        np.add.at(prec, S, p * (1 - p) * 4.0 + 0.25)
        self.lap[scope] = prec

    def consolidate_scope(self) -> None:
        """Called when the agent leaves a scope (scope consolidation)."""
        if int(self.F_cnt[0]) == 0:
            return
        params = self.params()
        for i, p in enumerate(params):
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

    # ------------------------------------------------------------------ group-composition probe
    def _probe_step_rel(self, a: np.ndarray, hvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        M = np.einsum("nh,hij->nij", self.pa[a, :H], self.pB) + np.einsum("nh,hji->nij", self.pa[a, H:], self.pB)
        o = np.einsum("nij,nj->ni", M, hvec)
        hn, r = snorm(o)
        return hn, r, M

    def _probe_step_mlp(self, a: np.ndarray, hvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple]:
        oh = np.zeros((a.size, A_MAX))
        oh[np.arange(a.size), a] = 1.0
        z = np.concatenate([hvec, oh], axis=1)
        t = np.tanh(z @ self.pW1 + self.pb1)
        o = t @ self.pW2
        hn, r = snorm(o)
        return hn, r, (z, t)

    def train_probe(self, cnext: np.ndarray, nact: int, steps: int = 1000, lr: float = 0.03) -> None:
        """One-step operator training on a canonical ego-transition table (both probe models, separately)."""
        a_idx = np.repeat(np.arange(nact), E_MAX)
        e_in = np.tile(np.arange(E_MAX), nact)
        tgt = cnext[:nact].reshape(-1)
        n = a_idx.size
        self.pB = self.B.copy()
        ps = (self.pa, self.pB, self.pE, self.pW1, self.pb1, self.pW2, self.pEm)
        mp = [np.zeros_like(x) for x in ps]
        vp = [np.zeros_like(x) for x in ps]
        for t in range(1, int(steps) + 1):
            grads = [np.zeros_like(x) for x in ps]
            # operator (relmatrix) model
            E, rE = snorm(self.pE)
            hin = E[e_in]
            hn, r, M = self._probe_step_rel(a_idx, hin)
            lg = TAU_PROBE * hn @ E.T
            sm = np.exp(lg - lg.max(axis=1, keepdims=True))
            sm /= sm.sum(axis=1, keepdims=True)
            dl = sm.copy()
            dl[np.arange(n), tgt] -= 1.0
            dl /= n
            dE = TAU_PROBE * dl.T @ hn
            do = snorm_back(hn, r, TAU_PROBE * dl @ E)
            dM = np.einsum("ni,nj->nij", do, hin)
            np.add.at(dE, e_in, np.einsum("nij,ni->nj", M, do))
            gf = np.einsum("nij,hij->nh", dM, self.pB)
            gb = np.einsum("nij,hji->nh", dM, self.pB)
            np.add.at(grads[0], a_idx, np.concatenate([gf, gb], axis=1))
            grads[1] = np.einsum("nh,nij->hij", self.pa[a_idx, :H], dM) + np.einsum("nh,nji->hij", self.pa[a_idx, H:], dM)
            grads[2] = snorm_back(E, rE, dE)
            # MLP model
            Em, rEm = snorm(self.pEm)
            hin2 = Em[e_in]
            hn2, r2, (z, tt) = self._probe_step_mlp(a_idx, hin2)
            lg2 = TAU_PROBE * hn2 @ Em.T
            sm2 = np.exp(lg2 - lg2.max(axis=1, keepdims=True))
            sm2 /= sm2.sum(axis=1, keepdims=True)
            dl2 = sm2.copy()
            dl2[np.arange(n), tgt] -= 1.0
            dl2 /= n
            dEm = TAU_PROBE * dl2.T @ hn2
            do2 = snorm_back(hn2, r2, TAU_PROBE * dl2 @ Em)
            grads[5] = tt.T @ do2
            dtt = (do2 @ self.pW2.T) * (1 - tt * tt)
            grads[3] = z.T @ dtt
            grads[4] = dtt.sum(axis=0)
            np.add.at(dEm, e_in, (dtt @ self.pW1.T)[:, :D])
            grads[6] = snorm_back(Em, rEm, dEm)
            for i, p in enumerate(ps):
                mp[i] = 0.9 * mp[i] + 0.1 * grads[i]
                vp[i] = 0.999 * vp[i] + 0.001 * grads[i] * grads[i]
                p -= lr * (mp[i] / (1 - 0.9**t)) / (np.sqrt(vp[i] / (1 - 0.999**t)) + 1e-8)
        self.probe_trained[0] = 1

    def probe_composition(self, cnext: np.ndarray, nact: int, k: int, n_seq: int, rng: Rng) -> tuple[float, float]:
        """Accuracy of k-step unsnapped rollouts: (relmatrix, MLP)."""
        E, _ = snorm(self.pE)
        Em, _ = snorm(self.pEm)
        hits_r = hits_m = 0
        for _ in range(int(n_seq)):
            e = rng.integers(E_MAX)
            seq = np.array([rng.integers(nact) for _ in range(k)], dtype=np.int64)
            truth = e
            hr = E[e][None, :]
            hm = Em[e][None, :]
            for a in seq.tolist():
                truth = int(cnext[a, truth])
                hr = self._probe_step_rel(np.array([a]), hr)[0]
                hm = self._probe_step_mlp(np.array([a]), hm)[0]
            hits_r += int(int(np.argmax(E @ hr[0])) == truth)
            hits_m += int(int(np.argmax(Em @ hm[0])) == truth)
        return hits_r / n_seq, hits_m / n_seq

    # ------------------------------------------------------------------ persistence
    def arrays(self) -> list[np.ndarray]:
        core = [self.W_e, self.e0, self.B, self.C, self.bias, self.semb, self.W1, self.b1, self.W2, self.pa, self.pB, self.pE, self.pEm,
                self.pW1, self.pb1, self.pW2, self.probe_trained, self.t, self.F_cnt, self.temp, self.lap, self.rb_phi,
                self.rb_slot, self.rb_y, self.rb_n, self.fam, self.steps]
        return core + self.m + self.v + self.F_tot + self.anchor + self.F_acc

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src


def contact_pairs_dim() -> int:
    return PAIR_CAP
