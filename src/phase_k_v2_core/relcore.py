"""Pillar 1: CalibratedRelMatrixCore with ONE live shared basis B, plus a parameter-matched MLP.

backend 0 (CalibratedRelMatrixCore), d = 32, H = 8, K = 2, one basis tensor self.B [H, d, d] used by
  Role A  contact effect scoring over true entity pairs (focal u, partner v) and dynamic effect slots s:
          M_{s,k}(g) = sum_h (Cf[s,k,h] . g) B_h + (Cb[s,k,h] . g) B_h^T,  g = (1, beyond_empty)
          logit_s = logsumexp_k(e_u^T M_{s,k}(g) e_v) - log K + b_s,   e = snorm(phi W_e)
  Role C  multi-hop operator propagation over canonical discrete states:
          h_{t+1} = snorm(M_a h_t),  M_a = sum_h c_op[a,h] B_h + c_op[a,H+h] B_h^T   (same live B)
backend 1 (fair_adapted_mlp_numeric): Role A  logits = W2a tanh(W1a [e_u, e_v, g] + b1a) + b2a;
          Role C  h_{t+1} = snorm(W2c^T tanh(W1c [h_t, onehot a] + b1c)); total trainable parameters matched
          to backend 0 within +-5% (asserted at construction).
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

from .state import A_MAX, F_HASH, F_IN, M_MAX, PAIR_CAP, SCOPE_CAP, Rng

D = 32
H = 8
K = 2
G = 2  # context descriptor (bias, beyond_empty)
S_CAP = 64
HA = 64  # MLP Role A width
HC = 51  # MLP Role C width
NC = A_MAX + 1  # canonical operator columns incl. null
EPS = 1e-3
RB_CAP = 64
FAM_CAP = 2048
EWC_LAMBDA = 1.0
TAU_C = 8.0
PARAM_TOL = 0.05


def snorm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.sqrt((x * x).sum(axis=-1, keepdims=True) + EPS * EPS)
    return x / r, r


def snorm_back(e: np.ndarray, r: np.ndarray, de: np.ndarray) -> np.ndarray:
    return (de - e * (e * de).sum(axis=-1, keepdims=True)) / r


def phi_rows(pairs: np.ndarray) -> np.ndarray:
    """Hashed attribute features for a batch of pair-code rows [N, PAIR_CAP] -> [N, F_IN]."""
    n = pairs.shape[0]
    out = np.zeros((n, F_IN))
    r, c = np.nonzero(pairs)
    np.add.at(out, (r, np.mod(pairs[r, c], F_HASH)), 1.0)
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


class RelCore:
    def __init__(self, backend: int, seed: int, ewc_mode: int) -> None:
        self.backend = int(backend)
        self.ewc_mode = int(ewc_mode)
        g = np.random.default_rng([int(seed), 5151])
        self.W_e = g.standard_normal((F_IN, D)) / math.sqrt(F_IN)
        e0 = g.standard_normal(D)
        self.e_null = e0 / np.linalg.norm(e0)
        self.E_c = g.standard_normal((M_MAX, D))
        if self.backend == 0:
            self.B = np.linalg.qr(g.standard_normal((H * D, D)))[0].reshape(H, D, D) * math.sqrt(D / H)
            self.C = 0.05 * g.standard_normal((S_CAP, K, 2 * H, G))
            self.bias = np.zeros(S_CAP)
            self.c_op = 0.3 * g.standard_normal((NC, 2 * H))
        else:
            self.W1a = g.standard_normal((2 * D + G, HA)) / math.sqrt(2 * D + G)
            self.b1a = np.zeros(HA)
            self.W2a = 0.05 * g.standard_normal((HA, S_CAP))
            self.b2a = np.zeros(S_CAP)
            self.W1c = g.standard_normal((D + NC, HC)) / math.sqrt(D + NC)
            self.b1c = np.zeros(HC)
            self.W2c = g.standard_normal((HC, D)) / math.sqrt(HC)
        n0, n1 = param_count(0), param_count(1)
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
        # canonical Role C transitions (written with the first canonical bank entry)
        self.rc_T = np.full((NC, M_MAX), -1, dtype=np.int64)
        self.rc_meta = np.array([0, 0, -1], dtype=np.int64)  # (n_cols, n_states, source scope)
        self.steps = np.zeros(1, dtype=np.int64)
        self.inference_calls = 0

    # ------------------------------------------------------------------ parameters
    def params(self) -> list[np.ndarray]:
        if self.backend == 0:
            return [self.W_e, self.e_null, self.E_c, self.B, self.C, self.bias, self.c_op]
        return [self.W_e, self.e_null, self.E_c, self.W1a, self.b1a, self.W2a, self.b2a, self.W1c, self.b1c, self.W2c]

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
            return lg, [dWe, z(self.e_null), z(self.E_c), dB, dC, dlg.sum(axis=0), z(self.c_op)]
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
        return lg, [dWe, z(self.e_null), z(self.E_c), dW1, da.sum(axis=0), dW2, dlg.sum(axis=0), z(self.W1c),
                    z(self.b1c), z(self.W2c)]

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
    def _roleC_step(self, h: np.ndarray, c: np.ndarray):
        if self.backend == 0:
            cf, cb = self.c_op[c, :H], self.c_op[c, H:]
            Bh = np.einsum("hij,nj->nhi", self.B, h)
            BTh = np.einsum("hji,nj->nhi", self.B, h)
            o = np.einsum("nh,nhi->ni", cf, Bh) + np.einsum("nh,nhi->ni", cb, BTh)
            hn, r = snorm(o)
            return hn, r, (Bh, BTh)
        oh = np.zeros((c.size, NC))
        oh[np.arange(c.size), c] = 1.0
        z = np.concatenate([h, oh], axis=1)
        t = np.tanh(z @ self.W1c + self.b1c)
        hn, r = snorm(t @ self.W2c)
        return hn, r, (z, t)

    def _role_c(self, v: np.ndarray, c: np.ndarray, y: np.ndarray, nst: int) -> tuple[float, list[np.ndarray]]:
        E, rE = snorm(self.E_c[:nst])
        h = E[v]
        hn, r, cache = self._roleC_step(h, c)
        lg = TAU_C * hn @ E.T
        p, dl = softmax_ce(lg, y, np.ones(nst, dtype=bool))
        loss = float(-np.log(p[np.arange(y.size), y] + 1e-12).mean())
        dE = TAU_C * dl.T @ hn
        do = snorm_back(hn, r, TAU_C * dl @ E)
        grads = [np.zeros_like(x) for x in self.params()]
        if self.backend == 0:
            Bh, BTh = cache
            cf, cb = self.c_op[c, :H], self.c_op[c, H:]
            dcop = np.zeros_like(self.c_op)
            np.add.at(dcop, c, np.concatenate([np.einsum("ni,nhi->nh", do, Bh), np.einsum("ni,nhi->nh", do, BTh)], axis=1))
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
        gE[:nst] = snorm_back(E, rE, dE)
        grads[2] = gE
        return loss, grads

    def set_canonical(self, T: np.ndarray, ncols: int, nst: int, scope: int) -> None:
        self.rc_T[...] = -1
        self.rc_T[:ncols, :nst] = T[:ncols, :nst]
        self.rc_meta[:] = (ncols, nst, scope)

    def roleC_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nc, ns = int(self.rc_meta[0]), int(self.rc_meta[1])
        if nc == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        c = np.repeat(np.arange(nc), ns)
        v = np.tile(np.arange(ns), nc)
        y = self.rc_T[c, v]
        k = y >= 0
        return v[k], c[k], y[k]

    def overwrite_roleC(self, c: int, v: int, v2: int, scope: int, rng: Rng) -> int:
        """Destructive control only: a surprise rewrites a Role C target transition and B is refit to the
        rewritten table at once (no anchor, no replay). Returns optimizer steps."""
        if not (0 <= c < int(self.rc_meta[0]) and 0 <= v < int(self.rc_meta[1]) and 0 <= v2 < int(self.rc_meta[1])):
            return 0
        if int(self.rc_T[c, v]) == int(v2):
            return 0
        self.rc_T[c, v] = v2
        return self.train(scope, np.zeros((0, PAIR_CAP), dtype=np.int64), np.zeros((0, PAIR_CAP), dtype=np.int64),
                          np.zeros((0, G)), np.zeros(0, dtype=np.int64), rng, force_roleC=True)

    def compose_accuracy(self, k: int, n_seq: int, rng: Rng, T_ref: np.ndarray | None = None) -> float:
        """k-step unsnapped rollouts on the live parameters over all canonical operators, scored against T_ref
        (default: the current Role C targets; evaluations pass the canonical table as first written, so
        overwritten targets count as errors)."""
        nc, ns = int(self.rc_meta[0]), int(self.rc_meta[1])
        if nc == 0:
            return 0.0
        T = self.rc_T if T_ref is None else T_ref
        E, _ = snorm(self.E_c[:ns])
        hits = 0
        for _ in range(int(n_seq)):
            v = rng.integers(ns)
            truth = v
            h = E[v][None, :]
            for _ in range(int(k)):
                c = rng.integers(nc)
                truth = int(T[c, truth])
                h = self._roleC_step(h, np.array([c], dtype=np.int64))[0]
            hits += int(int(np.argmax(E @ h[0])) == truth)
            self.inference_calls += int(k)
        return hits / float(n_seq)

    # ------------------------------------------------------------------ familiarity
    def _fam_slot(self, code: int) -> int:
        i = int(np.uint64(code & ((1 << 64) - 1)) % np.uint64(FAM_CAP))
        for _ in range(FAM_CAP):
            kk = int(self.fam[i])
            if kk == code or kk == 0:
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
    def add_rows(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, y: np.ndarray, rng: Rng) -> None:
        for i in range(pu.shape[0]):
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
            if s == scope:
                idx = np.arange(n)
            elif self.ewc_mode == 0:
                parts = []
                for sl in range(int(self.n_slots[0])):
                    cand = np.flatnonzero(self.rb_y[s, :n] == sl)
                    if cand.size:
                        parts.append(cand[rng.choice(cand.size, 4)])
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

    def _use_roleC(self, scope: int) -> bool:
        if int(self.rc_meta[0]) == 0:
            return False
        return self.ewc_mode == 0 or int(self.rc_meta[2]) == scope

    def _adam(self, grads: list[np.ndarray], lr: float) -> None:
        self.t[0] += 1
        tt = int(self.t[0])
        lam = EWC_LAMBDA if self.ewc_mode in (0, 1) else 0.0
        for i, p in enumerate(self.params()):
            gi = grads[i] + lam * self.F_tot[i] * (p - self.anchor[i])
            self.m[i] = 0.9 * self.m[i] + 0.1 * gi
            self.v[i] = 0.999 * self.v[i] + 0.001 * gi * gi
            p -= lr * (self.m[i] / (1 - 0.9**tt)) / (np.sqrt(self.v[i] / (1 - 0.999**tt)) + 1e-8)

    def train(self, scope: int, pu: np.ndarray, pv: np.ndarray, g: np.ndarray, y: np.ndarray, rng: Rng,
              steps: int = 40, lr: float = 0.02, force_roleC: bool = False) -> int:
        """One consolidation pass at episode end over episode rows + replay (+ Role C rows). Returns steps."""
        for i in range(pv.shape[0]):
            self.register(pv[i])
        if pu.shape[0]:
            self.add_rows(scope, pu, pv, g, y, rng)
        rpu, rpv, rg, ry = self._replay(scope, rng)
        useC = self._use_roleC(scope) or (force_roleC and int(self.rc_meta[0]) > 0)
        if rpu.shape[0] == 0 and not useC:
            return 0
        cv, cc, cy = self.roleC_rows()
        nst = int(self.rc_meta[1])
        ns = int(self.n_slots[0])
        mask = np.arange(S_CAP) < ns
        for _ in range(int(steps)):
            grads = [np.zeros_like(p) for p in self.params()]
            if rpu.shape[0] and ns > 0:
                lg = self._role_a(rpu, rpv, rg, None)[0]
                _, dl = softmax_ce(lg, ry, mask)
                grads = self._role_a(rpu, rpv, rg, dl)[1]
            if useC:
                gc = self._role_c(cv, cc, cy, nst)[1]
                grads = [a + b for a, b in zip(grads, gc)]
            for i in range(len(grads)):
                self.F_acc[i] += grads[i] * grads[i]
            self.F_cnt[0] += 1
            self._adam(grads, lr)
            self.steps[0] += 1
        if rpu.shape[0] >= 4 and ns > 0:
            self._calibrate(scope, rpu, rpv, rg, ry, mask)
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

    # ------------------------------------------------------------------ persistence
    def arrays(self) -> list[np.ndarray]:
        core = self.params() + [self.t, self.F_cnt, self.temp, self.rb_pairs, self.rb_g, self.rb_y, self.rb_n,
                                self.fam, self.n_slots, self.rc_T, self.rc_meta, self.steps]
        return core + self.m + self.v + self.F_tot + self.anchor + self.F_acc

    def load(self, arrs: list[np.ndarray]) -> None:
        for dst, src in zip(self.arrays(), arrs):
            dst[...] = src


def param_count(backend: int) -> int:
    """Trainable parameters of a backend (both backends share W_e, e_null and E_c)."""
    shared = F_IN * D + D + M_MAX * D
    if backend == 0:
        return shared + H * D * D + S_CAP * K * 2 * H * G + S_CAP + NC * 2 * H
    return shared + (2 * D + G) * HA + HA + HA * S_CAP + S_CAP + (D + NC) * HC + HC + HC * D
