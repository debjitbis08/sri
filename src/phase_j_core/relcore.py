"""Role A: calibrated feasibility scoring over entity codes (`CalibratedRelMatrixCore`) + matched MLP.

Slot matrices  M_{s,k} = sum_h c_f[s,k,h](g) B_h + c_b[s,k,h](g) B_h^T  over a shared basis {B_h};
logit          l_s(u, v, g) = logsumexp_k(e_u^T M_{s,k} e_v) - log K + b_s - corr_s,
with e = x / sqrt(|x|^2 + eps^2) applied once per code, a learned unit-norm null role e_0 for absent
partners, translation-invariant entity features (hashed discrete attributes + non-coordinate continuous
values; never grid coordinates), and parent-masked context g_eff gating the coefficients only.

Relational composition (Role C) reuses the same basis: relation r has M_r = sum_h a_rh B_h.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .state import A_MAX, C_MAX

F_HASH = 40
F_POS = 3
F_IN = F_HASH + 1 + C_MAX + F_POS + 1  # hashed attrs, has-position bit, continuous values, (leaked pose), bias
G_MAX = 8
S_CAP = 256
REL_CAP = 64
EPS_NORM = 1e-3


def entity_features(xd_row: np.ndarray, haspos: int, cv_row: np.ndarray, pos: np.ndarray | None = None) -> np.ndarray:
    """Translation-invariant by default; `pos` is supplied only by the pose-leak ablation/control."""
    phi = np.zeros(F_IN, dtype=np.float32)
    ks = np.flatnonzero(xd_row >= 0)
    if ks.size:
        h = (ks.astype(np.int64) * 1_000_003 + xd_row[ks] * 7919) % F_HASH
        np.add.at(phi, h, 1.0)
    phi[F_HASH] = float(haspos)
    phi[F_HASH + 1 : F_HASH + 1 + C_MAX] = np.clip(cv_row, -20.0, 20.0) / 4.0
    if pos is not None:
        phi[F_HASH + 1 + C_MAX : F_HASH + 1 + C_MAX + min(F_POS, pos.size)] = np.tanh(pos[:F_POS] * 0.25)
    phi[-1] = 1.0
    return phi


def snorm_t(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + EPS_NORM**2)


def snorm_np(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + EPS_NORM**2)


class CoreParams(torch.nn.Module):
    """Parameters of both backends (only the selected one is used for scoring)."""

    def __init__(self, *, backend: int, d: int = 32, H: int = 8, K: int = 2, hidden: int = 64, seed: int = 0,
                 center: bool = True, legacy: bool = False) -> None:
        super().__init__()
        self.center = bool(center)
        self.legacy = bool(legacy)
        # legacy control: three stacked hard normalisations with zero-initialised biases
        self.lb = torch.nn.Parameter(torch.zeros(3, d))
        g = torch.Generator().manual_seed(int(seed))
        self.backend, self.d, self.H, self.K = int(backend), d, H, K
        # shared entity encoder ("sensory") and null role
        self.W_e = torch.nn.Parameter(torch.randn(F_IN, d, generator=g) / math.sqrt(F_IN))
        e0 = torch.randn(d, generator=g)
        self.e_null = torch.nn.Parameter(e0 / e0.norm())
        self.bias = torch.nn.Parameter(torch.zeros(S_CAP))
        self.Wb = torch.nn.Parameter(torch.zeros(S_CAP, G_MAX))  # additive parent log-odds (both backends)
        if self.backend == 0:
            q = torch.linalg.qr(torch.randn(H * d, d, generator=g))[0].reshape(H, d, d) * math.sqrt(d / H)
            self.B = torch.nn.Parameter(q.contiguous())
            self.C0 = torch.nn.Parameter(0.05 * torch.randn(S_CAP, K, 2 * H, generator=g))
            self.Wg = torch.nn.Parameter(torch.zeros(S_CAP, G_MAX, K * 2 * H))
            self.A_rel = torch.nn.Parameter(0.3 * torch.randn(REL_CAP, H, generator=g))
        else:
            self.slot_emb = torch.nn.Parameter(0.1 * torch.randn(S_CAP, 16, generator=g))
            self.W1 = torch.nn.Parameter(torch.randn(2 * d + G_MAX + 16, hidden, generator=g) / math.sqrt(2 * d + G_MAX + 16))
            self.b1 = torch.nn.Parameter(torch.zeros(hidden))
            self.W2 = torch.nn.Parameter(0.01 * torch.randn(hidden, generator=g))
            # relation path model for Role C (message function + relation embeddings)
            self.rel_emb = torch.nn.Parameter(0.3 * torch.randn(REL_CAP, d, generator=g))
            self.M1 = torch.nn.Parameter(torch.randn(2 * d, hidden, generator=g) / math.sqrt(2 * d))
            self.M2 = torch.nn.Parameter(torch.randn(hidden, d, generator=g) / math.sqrt(hidden))

    def interaction_l2(self, sl: torch.Tensor) -> torch.Tensor:
        """Shrinkage on the entity-code interaction term of the trained slots (matched across backends)."""
        if self.backend == 0:
            return (self.C0[sl] ** 2).sum() / sl.numel() + (self.Wg[sl] ** 2).sum() / sl.numel()
        return (self.slot_emb[sl] ** 2).sum() / sl.numel() + 0.1 * (self.W2**2).sum()

    def codes(self, phi: torch.Tensor, null: torch.Tensor) -> torch.Tensor:
        if self.legacy:
            x = F.normalize(phi @ self.W_e + self.lb[0], eps=1e-8)
            x = F.normalize(x + self.lb[1], eps=1e-8)
            return F.normalize(x + self.lb[2], eps=1e-8)
        e = snorm_t(phi @ self.W_e)
        en = self.e_null / torch.sqrt((self.e_null * self.e_null).sum() + EPS_NORM**2)
        return torch.where(null[:, None] > 0.5, en[None, :].expand_as(e), e)

    def logits(self, s: torch.Tensor, pu: torch.Tensor, nu: torch.Tensor, pv: torch.Tensor, nv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        eu, ev = self.codes(pu, nu), self.codes(pv, nv)
        if self.backend == 0:
            c = self.C0[s] + torch.einsum("bg,bgm->bm", g, self.Wg[s]).reshape(-1, self.K, 2 * self.H)
            t_f = torch.einsum("bi,hij,bj->bh", eu, self.B, ev)
            t_b = torch.einsum("bj,hij,bi->bh", eu, self.B, ev)
            sk = torch.einsum("bkh,bh->bk", c[:, :, : self.H], t_f) + torch.einsum("bkh,bh->bk", c[:, :, self.H :], t_b)
            off = math.log(self.K) if self.center else 0.0
            return torch.logsumexp(sk, dim=-1) - off + self.bias[s] + (g * self.Wb[s]).sum(-1)
        x = torch.cat([eu, ev, g, self.slot_emb[s]], dim=-1)
        hdn = F.gelu(x @ self.W1 + self.b1)
        return hdn @ self.W2 + self.bias[s] + (g * self.Wb[s]).sum(-1)


class RelCore:
    """Training, calibration, epistemic moderation and continual (EWC) anchoring around `CoreParams`."""

    def __init__(self, *, backend: int, seed: int, ewc_lambda: float = 1.0, frozen: bool = False, center: bool = True,
                 calibrate: bool = True, legacy: bool = False) -> None:
        self.p = CoreParams(backend=backend, seed=seed, center=center, legacy=legacy)
        self.legacy = bool(legacy)
        self.center = bool(center)
        self.calibrate = bool(calibrate)
        self.l2 = 0.05
        self.backend = int(backend)
        self.ewc_lambda = float(ewc_lambda)
        self.frozen = bool(frozen)
        self.temp = np.ones(1, dtype=np.float64)
        self.corr = np.zeros(S_CAP, dtype=np.float64)  # class-weight log-odds correction
        self.lap_prec = np.ones(S_CAP, dtype=np.float64)  # Laplace precision per slot (prior 1)
        self.params = list(self.p.parameters())
        self.anchor = [t.detach().clone() for t in self.params]
        self.fisher = [torch.zeros_like(t) for t in self.params]
        self.fisher_acc = [torch.zeros_like(t) for t in self.params]
        self.fisher_n = 0
        self.steps = 0
        self._cache: dict | None = None
        self._memo: dict = {}

    # ------------------------------------------------------------------ numpy inference
    def _np(self) -> "NumpyCache":
        if self._cache is None:
            self._cache = NumpyCache(self.p)
            self._memo = {}
        return self._cache

    def invalidate(self) -> None:
        self._cache = None
        self._memo = {}

    def raw_logit(self, s: int, pu: np.ndarray | None, pv: np.ndarray | None, g: np.ndarray) -> float:
        key = (s, None if pu is None else pu.tobytes(), None if pv is None else pv.tobytes(), g.tobytes())
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        c = self._np()
        if self.legacy:
            eu = _legacy_np(np.zeros(c.W_e.shape[0], dtype=np.float32) if pu is None else pu, c)
            ev = _legacy_np(np.zeros(c.W_e.shape[0], dtype=np.float32) if pv is None else pv, c)
        else:
            eu = c.en if pu is None else snorm_np(pu @ c.W_e)
            ev = c.en if pv is None else snorm_np(pv @ c.W_e)
        if self.backend == 0:
            H = c.B.shape[0]
            K = c.C0.shape[1]
            coef = c.C0[s] + (g.astype(np.float32) @ c.Wg[s]).reshape(K, 2 * H)
            t_f = np.einsum("i,hij,j->h", eu, c.B, ev)
            t_b = np.einsum("j,hij,i->h", eu, c.B, ev)
            sk = coef[:, :H] @ t_f + coef[:, H:] @ t_b
            m = float(sk.max())
            lg = m + math.log(float(np.exp(sk - m).sum())) - (math.log(K) if self.center else 0.0) + float(c.bias[s])
            lg += float((g.astype(np.float32) * c.Wb[s]).sum())
        else:
            x = np.concatenate([eu, ev, g.astype(np.float32), c.slot_emb[s]])
            z = x @ c.W1 + c.b1
            hdn = 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))
            lg = float(hdn @ c.W2 + c.bias[s] + (g.astype(np.float32) * c.Wb[s]).sum())
        lg -= float(self.corr[s])
        self._memo[key] = lg
        return lg

    def predict(self, s: int, pu, pv, g, *, beta: float = 1.0) -> tuple[float, float, float]:
        """(moderated p, UCB, LCB) after temperature scaling and Laplace moderation."""
        lg = self.raw_logit(s, pu, pv, g) / float(self.temp[0])
        var = 1.0 / float(self.lap_prec[s])
        mod = lg / math.sqrt(1.0 + math.pi * var / 8.0)
        sd = math.sqrt(var)
        return _sig(mod), _sig(lg + beta * sd), _sig(lg - beta * sd)

    # ------------------------------------------------------------------ training
    def train(self, rows: tuple, slots_active: np.ndarray, *, steps: int, lr: float, rng: np.random.Generator,
              class_balance: bool = True, record_fisher: bool = True) -> tuple[int, float]:
        """rows = (s, pu, nu, pv, nv, g, y); returns (optimizer steps, last loss)."""
        rs, rpu, rnu, rpv, rnv, rg, ry = rows
        if self.frozen or ry.size == 0:
            return 0, float("nan")
        s = torch.as_tensor(rs, dtype=torch.long)
        pu = torch.as_tensor(rpu)
        nu = torch.as_tensor(rnu, dtype=torch.float32)
        pv = torch.as_tensor(rpv)
        nv = torch.as_tensor(rnv, dtype=torch.float32)
        g = torch.as_tensor(rg, dtype=torch.float32)
        y = torch.as_tensor(ry, dtype=torch.float32)
        w = torch.ones_like(y)
        if class_balance:
            for sl in np.unique(rs).tolist():
                m = rs == sl
                npos, nneg = float(ry[m].sum()), float((1 - ry[m]).sum())
                if npos > 0 and nneg > 0:
                    wp = float(np.clip(nneg / npos, 1.0 / 2.5, 2.5))
                    w[torch.as_tensor(m) & (y > 0.5)] = wp
                    self.corr[sl] = math.log(wp)
                else:
                    self.corr[sl] = 0.0
        params = self.params
        fast = [self.p.bias, self.p.Wb]
        slow = [t for t in params if all(t is not q for q in fast)]
        opt = torch.optim.Adam(slow, lr=lr)
        opt_fast = torch.optim.Adam(fast, lr=3.0 * lr)
        sl_idx = torch.as_tensor(np.unique(rs), dtype=torch.long)
        last = 0.0
        n = int(y.numel())
        for _ in range(int(steps)):
            if n > 256:
                idx = torch.as_tensor(rng.choice(n, size=256, replace=False))
            else:
                idx = torch.arange(n)
            opt.zero_grad()
            opt_fast.zero_grad()
            lg = self.p.logits(s[idx], pu[idx], nu[idx], pv[idx], nv[idx], g[idx])
            loss = (F.binary_cross_entropy_with_logits(lg, y[idx], reduction="none") * w[idx]).sum() / w[idx].sum()
            loss = loss + self.l2 * self.p.interaction_l2(sl_idx)
            if self.ewc_lambda > 0:
                pen = torch.zeros(())
                for i, t in enumerate(params):
                    fz = self.fisher[i]
                    if float(fz.abs().sum()) > 0:
                        pen = pen + (fz * (t - self.anchor[i]) ** 2).sum()
                loss = loss + 0.5 * self.ewc_lambda * pen
            loss.backward()
            if record_fisher:
                for i, t in enumerate(params):
                    if t.grad is not None:
                        self.fisher_acc[i] += t.grad.detach() ** 2
                self.fisher_n += 1
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            opt_fast.step()
            last = float(loss.item())
            self.steps += 1
        self.invalidate()
        if self.calibrate:
            self._calibrate(rows, slots_active)
        return int(steps), last

    def _calibrate(self, rows: tuple, slots_active: np.ndarray) -> None:
        """Temperature scaling (1-D NLL grid) + per-slot Laplace precision on the replay rows."""
        rs, rpu, rnu, rpv, rnv, rg, ry = rows
        n = ry.size
        if n < 4:
            return
        lg = np.array([self.raw_logit(int(rs[i]), None if rnu[i] > 0.5 else rpu[i], None if rnv[i] > 0.5 else rpv[i], rg[i])
                       for i in range(n)], dtype=np.float64)
        y = ry.astype(np.float64)
        best_t, best_nll = 1.0, float("inf")
        for t in (0.5, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0, 3.0):
            z = lg / t
            nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
            if nll < best_nll - 1e-12:
                best_t, best_nll = t, nll
        self.temp[0] = best_t
        p = 1.0 / (1.0 + np.exp(-lg / best_t))
        prec = np.ones(S_CAP, dtype=np.float64)
        np.add.at(prec, rs.astype(np.int64), p * (1.0 - p) * 4.0 + 0.25)
        for sl in slots_active.tolist():
            self.lap_prec[sl] = prec[sl]

    def and_gate_init(self, s: int, n_par: int) -> None:
        """Warm start of a slot's additive parent log-odds as a soft conjunction (refined by training)."""
        with torch.no_grad():
            self.p.Wb[s].zero_()
            self.p.Wb[s, :n_par] = 4.0
            self.p.bias[s] = 2.0 - 4.0 * n_par
        self.invalidate()

    def snapshot_anchor(self) -> None:
        """EWC anchor with empirical diagonal Fisher from realized squared gradients only."""
        if self.fisher_n > 0:
            for i in range(len(self.params)):
                self.fisher[i] = self.fisher[i] + self.fisher_acc[i] / float(self.fisher_n)
        for i, t in enumerate(self.params):
            self.anchor[i] = t.detach().clone()
            self.fisher_acc[i] = torch.zeros_like(t)
        self.fisher_n = 0


class NumpyCache:
    """Float32 numpy copies of the parameters for fast single-instance inference."""

    def __init__(self, p: CoreParams) -> None:
        with torch.no_grad():
            self.W_e = p.W_e.detach().numpy().copy()
            en = p.e_null.detach().numpy().copy()
            self.en = en / np.sqrt((en * en).sum() + EPS_NORM**2)
            self.bias = p.bias.detach().numpy().copy()
            self.Wb = p.Wb.detach().numpy().copy()
            self.lb = p.lb.detach().numpy().copy()
            if p.backend == 0:
                self.B = p.B.detach().numpy().copy()
                self.C0 = p.C0.detach().numpy().copy()
                self.Wg = p.Wg.detach().numpy().copy()
            else:
                self.slot_emb = p.slot_emb.detach().numpy().copy()
                self.W1 = p.W1.detach().numpy().copy()
                self.b1 = p.b1.detach().numpy().copy()
                self.W2 = p.W2.detach().numpy().copy()


def _legacy_np(phi: np.ndarray, c: "NumpyCache") -> np.ndarray:
    x = phi @ c.W_e + c.lb[0]
    for j in (1, 2):
        x = x / max(float(np.linalg.norm(x)), 1e-8) + c.lb[j]
    return x / max(float(np.linalg.norm(x)), 1e-8)


def _sig(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


__all__ = ["CoreParams", "NumpyCache", "RelCore", "entity_features", "F_IN", "G_MAX", "S_CAP", "REL_CAP", "A_MAX"]
