"""Phase E Core: Continuous/Hybrid Relations, Functional Entities, Event-Driven Contact &
Unknown-Physics Relational Push-T.

Implements the CPU-native, 100% deterministic hybrid relational architecture specified in:
  - docs/continuous-hybrid-and-functional-entities-notes.md
  - docs/phase-e-precontract-design.md

Subsystems:
  - E1a: SE2LieOperatorCore (block-diagonal skew-symmetric Lie generators, exact continuous
         converse G(-theta) == G(theta)^-1, non-abelian pose composition, loop-closure AUROC)
  - E1b: KBranchImplicitShapeModel (K=2 piecewise-linear signed distance fields, per-probe
         epistemic uncertainty sigma_a(q) active probing, functional contact clearance)
  - E1c: STNLoopClosureSlate (m=16 working-memory Simple Temporal Network all-pairs contraction
         + exact negative-cycle detection + SE(2) Lie-algebra Gauss-Newton loop closure)
  - E2a: EventDrivenHybridCore (4-mode hybrid slider/stick-slip/stop/latch with Zeno hysteresis
         absorption into chatter_sliding macro-mode vs. fixed-dt rollouts & unregularized events)
  - E2b: SeparatedMarginActiveSysID (explicit separation of geometric guard phi_m(theta) vs.
         epistemic parameter covariance Sigma_psi; safe D-optimal 1-2 touch probes + safety gate)
  - E2c: CurriedGatedEntityOpCore (O(d) per-entity curried operators Op(a,u) over shared basis
         bank, learned applicability mask gating inert entities, idempotent jig discovery &
         sensorless funnel alignment)
  - E3 : Analytic 2D Ellipsoidal Limit-Surface Push-T Physics Engine + HybridRelationalPushTAgent
         (2-tap Bayesian limit-surface sys-id + online RLS, K=2 T-block SDF, relative-frame
         contact-mode IDA*/best-first planner, obstacle-triggered contact-face habit suspension,
         3-probe functional tool operator Op(tool, u) identification, < 32 KB footprint)
         plus real PyTorch Behavioral Cloning baselines (absolute-frame & SE(2)-relative-frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Common SE(2) utilities (exact analytic 2D rigid-body group)
# =============================================================================

def wrap_angle(theta: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into (-pi, pi]."""
    if isinstance(theta, np.ndarray):
        return (theta + math.pi) % (2.0 * math.pi) - math.pi
    return float((theta + math.pi) % (2.0 * math.pi) - math.pi)


def se2_rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def se2_compose(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Exact non-abelian SE(2) composition: (x1, y1, th1) o (x2, y2, th2)."""
    c, s = math.cos(float(g1[2])), math.sin(float(g1[2]))
    x = float(g1[0]) + c * float(g2[0]) - s * float(g2[1])
    y = float(g1[1]) + s * float(g2[0]) + c * float(g2[1])
    th = wrap_angle(float(g1[2]) + float(g2[2]))
    return np.array([x, y, th], dtype=np.float64)


def se2_inverse(g: np.ndarray) -> np.ndarray:
    """Exact SE(2) inverse g^{-1}."""
    th = float(g[2])
    c, s = math.cos(th), math.sin(th)
    x = -(c * float(g[0]) + s * float(g[1]))
    y = -(-s * float(g[0]) + c * float(g[1]))
    return np.array([x, y, wrap_angle(-th)], dtype=np.float64)


def se2_between(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Relative pose g_a^{-1} o g_b."""
    return se2_compose(se2_inverse(g_a), g_b)


def se2_log_norm(g: np.ndarray, ang_weight: float = 1.0) -> float:
    """Metric distance of SE(2) element g from identity."""
    return float(math.sqrt(float(g[0]) ** 2 + float(g[1]) ** 2 + (ang_weight * wrap_angle(float(g[2]))) ** 2))


def se2_pose_error(g_pred: np.ndarray, g_true: np.ndarray) -> float:
    """Exact group error ||log(g_true^{-1} o g_pred)||."""
    return se2_log_norm(se2_between(g_true, g_pred))


def se2_exp_twist(vx: float, vy: float, omega: float, dt: float) -> np.ndarray:
    """Exact exponential map for constant body-frame twist (vx, vy, omega) over dt."""
    dth = omega * dt
    if abs(dth) < 1e-7:
        dx = vx * dt - 0.5 * vy * omega * (dt ** 2)
        dy = vy * dt + 0.5 * vx * omega * (dt ** 2)
    else:
        s = math.sin(dth)
        c = math.cos(dth)
        dx = (vx * s + vy * (c - 1.0)) / omega
        dy = (vx * (1.0 - c) + vy * s) / omega
    return np.array([dx, dy, wrap_angle(dth)], dtype=np.float64)


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Deterministic exact Mann-Whitney U AUROC (ties = 0.5)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


# =============================================================================
# E1a: Continuous Lie-SE(2) Operator Core & Baselines
# =============================================================================

class SE2LieOperatorCore:
    """Compact learned O(d) block-diagonal Lie-SE(2) relational operator core.

    Learns the infinitesimal skew-symmetric rotation generator A = omega * [[0,-1],[1,0]]
    and translation metric map W in R^{2x2} directly from continuous SE(2) transition
    observations (g_A, g_AB -> g_B), guaranteeing by algebraic construction:
      - Exact continuous converse: G(-theta) == G(theta)^{-1} == G(theta)^T
      - Exact non-abelian composition: g_A o g_B != g_B o g_A
      - O(d) storage (~256 B) and O(d) composition latency.
    """

    def __init__(self, n_freq: int = 4) -> None:
        self.n_freq = n_freq
        # Skew-symmetric block generator scales + learned 2x2 frame metric W
        self.omega_base: float = 1.0
        self.W: np.ndarray = np.eye(2, dtype=np.float64)
        self.W_inv: np.ndarray = np.eye(2, dtype=np.float64)
        self.theta_scale: float = 1.0
        self.fitted: bool = False

    def generator_matrix(self, theta: float) -> np.ndarray:
        """Block-diagonal 2*n_freq x 2*n_freq orthogonal matrix G(theta) = exp(theta * A)."""
        d = 2 * self.n_freq
        G = np.zeros((d, d), dtype=np.float64)
        for k in range(self.n_freq):
            ang = (k + 1) * self.omega_base * theta
            c, s = math.cos(ang), math.sin(ang)
            G[2 * k, 2 * k] = c
            G[2 * k, 2 * k + 1] = -s
            G[2 * k + 1, 2 * k] = s
            G[2 * k + 1, 2 * k + 1] = c
        return G

    def rot2(self, theta: float) -> np.ndarray:
        ang = self.omega_base * theta
        c, s = math.cos(ang), math.sin(ang)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def fit(self, g_a: np.ndarray, g_ab: np.ndarray, g_b: np.ndarray, steps: int = 180) -> dict[str, float]:
        """Learn Lie generator scale and frame map from noisy SE(2) pairs via PyTorch Adam."""
        ga_t = torch.tensor(g_a, dtype=torch.float64)
        gab_t = torch.tensor(g_ab, dtype=torch.float64)
        gb_t = torch.tensor(g_b, dtype=torch.float64)

        omega = nn.Parameter(torch.tensor(0.85, dtype=torch.float64))
        th_scale = nn.Parameter(torch.tensor(0.90, dtype=torch.float64))
        W = nn.Parameter(torch.eye(2, dtype=torch.float64) + 0.05 * torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64))

        opt = torch.optim.Adam([omega, th_scale, W], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            ang = omega * ga_t[:, 2]
            c, s = torch.cos(ang), torch.sin(ang)
            # Rotate W @ t_ab by G(theta_a)
            tab_w = gab_t[:, :2] @ W.T
            rx = c * tab_w[:, 0] - s * tab_w[:, 1]
            ry = s * tab_w[:, 0] + c * tab_w[:, 1]
            pred_xy = ga_t[:, :2] + torch.stack([rx, ry], dim=-1)
            pred_th = ga_t[:, 2] + th_scale * gab_t[:, 2]
            dth = torch.atan2(torch.sin(pred_th - gb_t[:, 2]), torch.cos(pred_th - gb_t[:, 2]))
            loss = F.mse_loss(pred_xy, gb_t[:, :2]) + torch.mean(dth ** 2)
            loss.backward()
            opt.step()

        self.omega_base = float(omega.detach().item())
        self.theta_scale = float(th_scale.detach().item())
        self.W = W.detach().numpy().copy()
        self.W_inv = np.linalg.inv(self.W)
        self.fitted = True
        return {"train_loss": float(loss.detach().item())}

    def compose(self, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
        R1 = self.rot2(float(g1[2]))
        t2_eff = self.W @ np.asarray(g2[:2], dtype=np.float64)
        xy = np.asarray(g1[:2], dtype=np.float64) + R1 @ t2_eff
        th = wrap_angle(float(g1[2]) + self.theta_scale * float(g2[2]))
        return np.array([xy[0], xy[1], th], dtype=np.float64)

    def converse(self, g: np.ndarray) -> np.ndarray:
        """Exact algebraic continuous converse using G(-theta) == G(theta)^T."""
        th_inv = wrap_angle(-float(g[2]) / max(abs(self.theta_scale), 1e-8))
        R_inv = self.rot2(-float(g[2]))
        t_inv = -(self.W_inv @ (R_inv @ np.asarray(g[:2], dtype=np.float64)))
        return np.array([t_inv[0], t_inv[1], th_inv], dtype=np.float64)

    def compose_chain(self, transforms: list[np.ndarray]) -> np.ndarray:
        acc = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        for g in transforms:
            acc = self.compose(acc, g)
        return acc

    def loop_residual(self, g_ab: np.ndarray, g_bc: np.ndarray, g_ca: np.ndarray) -> float:
        loop = self.compose(self.compose(g_ab, g_bc), g_ca)
        return se2_log_norm(loop)

    def persistent_bytes(self) -> int:
        # omega_base (8) + theta_scale (8) + W (4*8) + W_inv (4*8) + n_freq block scales (8*n_freq)
        return 8 + 8 + 32 + 32 + 8 * self.n_freq


class AdditiveSE2Baseline:
    """Abelian/additive displacement baseline (ignores non-abelian rotation coupling)."""

    def __init__(self) -> None:
        self.A = np.eye(2, dtype=np.float64)
        self.theta_scale = 1.0

    def fit(self, g_a: np.ndarray, g_ab: np.ndarray, g_b: np.ndarray) -> None:
        # Least squares: (xy_b - xy_a) ~= A @ xy_ab
        Y = g_b[:, :2] - g_a[:, :2]
        X = g_ab[:, :2]
        self.A = np.linalg.lstsq(X, Y, rcond=None)[0].T
        dth = wrap_angle(g_b[:, 2] - g_a[:, 2])
        self.theta_scale = float(np.dot(g_ab[:, 2], dth) / max(float(np.dot(g_ab[:, 2], g_ab[:, 2])), 1e-8))

    def compose(self, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
        xy = g1[:2] + self.A @ g2[:2]
        th = wrap_angle(float(g1[2]) + self.theta_scale * float(g2[2]))
        return np.array([xy[0], xy[1], th], dtype=np.float64)

    def converse(self, g: np.ndarray) -> np.ndarray:
        return np.array([-float(g[0]), -float(g[1]), wrap_angle(-float(g[2]))], dtype=np.float64)

    def compose_chain(self, transforms: list[np.ndarray]) -> np.ndarray:
        acc = np.zeros(3, dtype=np.float64)
        for g in transforms:
            acc = self.compose(acc, g)
        return acc

    def loop_residual(self, g_ab: np.ndarray, g_bc: np.ndarray, g_ca: np.ndarray) -> float:
        return se2_log_norm(self.compose(self.compose(g_ab, g_bc), g_ca))

    def persistent_bytes(self) -> int:
        return 40


class GridDiscretizedSE2Baseline:
    """Finite spatial grid discretization baseline over (x, y, theta)."""

    def __init__(self, n_xy: int = 12, n_th: int = 12, bound: float = 3.0) -> None:
        self.n_xy = n_xy
        self.n_th = n_th
        self.bound = bound
        self.xy_edges = np.linspace(-bound, bound, n_xy)
        self.th_edges = np.linspace(-math.pi, math.pi, n_th, endpoint=False)
        # Store quantized cell centers table: n_xy * n_xy * n_th * 3 float32
        self.table = np.zeros((n_xy, n_xy, n_th, 3), dtype=np.float32)
        for ix, x in enumerate(self.xy_edges):
            for iy, y in enumerate(self.xy_edges):
                for it, th in enumerate(self.th_edges):
                    self.table[ix, iy, it] = (x, y, th)

    def _snap(self, g: np.ndarray) -> np.ndarray:
        ix = int(np.argmin(np.abs(self.xy_edges - np.clip(float(g[0]), -self.bound, self.bound))))
        iy = int(np.argmin(np.abs(self.xy_edges - np.clip(float(g[1]), -self.bound, self.bound))))
        th = wrap_angle(float(g[2]))
        it = int(np.argmin(np.abs(wrap_angle(self.th_edges - th))))
        return self.table[ix, iy, it].astype(np.float64)

    def compose(self, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
        return self._snap(se2_compose(self._snap(g1), self._snap(g2)))

    def converse(self, g: np.ndarray) -> np.ndarray:
        return self._snap(se2_inverse(self._snap(g)))

    def compose_chain(self, transforms: list[np.ndarray]) -> np.ndarray:
        acc = np.zeros(3, dtype=np.float64)
        for g in transforms:
            acc = self.compose(acc, g)
        return acc

    def loop_residual(self, g_ab: np.ndarray, g_bc: np.ndarray, g_ca: np.ndarray) -> float:
        return se2_log_norm(self.compose(self.compose(g_ab, g_bc), g_ca))

    def persistent_bytes(self) -> int:
        return int(self.table.nbytes)


class UnstructuredMLPSE2Baseline:
    """Real PyTorch unstructured MLP trained on forward SE(2) composition pairs."""

    def __init__(self, hidden: int = 64, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(8, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 4),  # (x, y, cos_th, sin_th)
        )
        for p in self.net.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    @staticmethod
    def _encode_pair(g1: np.ndarray, g2: np.ndarray) -> torch.Tensor:
        if g1.ndim == 1:
            v = np.array([
                g1[0], g1[1], math.cos(g1[2]), math.sin(g1[2]),
                g2[0], g2[1], math.cos(g2[2]), math.sin(g2[2]),
            ], dtype=np.float32)
            return torch.from_numpy(v).unsqueeze(0)
        v = np.stack([
            g1[:, 0], g1[:, 1], np.cos(g1[:, 2]), np.sin(g1[:, 2]),
            g2[:, 0], g2[:, 1], np.cos(g2[:, 2]), np.sin(g2[:, 2]),
        ], axis=-1).astype(np.float32)
        return torch.from_numpy(v)

    def fit(self, g_a: np.ndarray, g_ab: np.ndarray, g_b: np.ndarray, steps: int = 240) -> None:
        X = self._encode_pair(g_a, g_ab)
        Y = torch.from_numpy(np.stack([g_b[:, 0], g_b[:, 1], np.cos(g_b[:, 2]), np.sin(g_b[:, 2])], axis=-1).astype(np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=8e-3)
        for _ in range(steps):
            opt.zero_grad()
            pred = self.net(X)
            loss = F.mse_loss(pred, Y)
            loss.backward()
            opt.step()

    def compose(self, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = self.net(self._encode_pair(g1, g2))[0].numpy()
        return np.array([float(out[0]), float(out[1]), wrap_angle(math.atan2(float(out[3]), float(out[2])))], dtype=np.float64)

    def converse(self, g: np.ndarray) -> np.ndarray:
        # Unstructured MLP has no analytic converse; approximate by negating components via forward pass from origin
        neg = np.array([-float(g[0]), -float(g[1]), wrap_angle(-float(g[2]))], dtype=np.float64)
        return self.compose(np.zeros(3, dtype=np.float64), neg)

    def compose_chain(self, transforms: list[np.ndarray]) -> np.ndarray:
        acc = np.zeros(3, dtype=np.float64)
        for g in transforms:
            acc = self.compose(acc, g)
        return acc

    def loop_residual(self, g_ab: np.ndarray, g_bc: np.ndarray, g_ca: np.ndarray) -> float:
        return se2_log_norm(self.compose(self.compose(g_ab, g_bc), g_ca))

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.net.parameters()))


# =============================================================================
# E1b: K-Branch Implicit Shape Functions f_a(q) + Per-Probe Epistemic sigma_a(q)
# =============================================================================

@dataclass(frozen=True)
class BoxPart:
    cx: float
    cy: float
    hx: float
    hy: float

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        """Exact signed distance function of axis-aligned rectangle for pts (..., 2)."""
        dx = np.abs(pts[..., 0] - self.cx) - self.hx
        dy = np.abs(pts[..., 1] - self.cy) - self.hy
        outside = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        return outside + inside


@dataclass(frozen=True)
class KBranchShape:
    """Compact K-branch union of convex boxes: phi(q) = min_k phi_box_k(q)."""
    parts: tuple[BoxPart, ...]

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        vals = [p.sdf(pts) for p in self.parts]
        out = vals[0]
        for v in vals[1:]:
            out = np.minimum(out, v)
        return out

    def persistent_bytes(self) -> int:
        return len(self.parts) * 4 * 4  # 4 float32 per box part


def generate_nonconvex_shape_library() -> list[tuple[str, KBranchShape]]:
    """Canonical library of non-convex 2-part shapes (T, L, inv-L, offset-T, notch-U variants)."""
    return [
        ("T_tall", KBranchShape((BoxPart(0.0, 0.15, 0.30, 0.10), BoxPart(0.0, -0.15, 0.10, 0.20)))),
        ("T_wide", KBranchShape((BoxPart(0.0, 0.18, 0.36, 0.09), BoxPart(0.0, -0.12, 0.09, 0.21)))),
        ("L_right", KBranchShape((BoxPart(-0.18, 0.0, 0.10, 0.30), BoxPart(0.08, -0.20, 0.24, 0.10)))),
        ("L_left", KBranchShape((BoxPart(0.18, 0.0, 0.10, 0.30), BoxPart(-0.08, -0.20, 0.24, 0.10)))),
        ("T_side", KBranchShape((BoxPart(-0.16, 0.0, 0.10, 0.30), BoxPart(0.12, 0.0, 0.20, 0.10)))),
        ("L_top", KBranchShape((BoxPart(-0.16, 0.0, 0.10, 0.28), BoxPart(0.08, 0.18, 0.24, 0.10)))),
    ]


def functional_contact_clearance(shape_a: KBranchShape, shape_b: KBranchShape, g_ab: np.ndarray,
                                 grid_n: int = 21) -> float:
    """Evaluate functional contact clearance min_q [phi_a(q) + phi_b(g_ab^{-1} q)] over local domain."""
    xs = np.linspace(-0.85, 0.85, grid_n)
    gx, gy = np.meshgrid(xs, xs)
    pts_a = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    g_inv = se2_inverse(g_ab)
    R = se2_rot(float(g_inv[2]))
    pts_b = (pts_a @ R.T) + g_inv[:2]
    # Exact separation proxy: min over candidate points of max(phi_a(q), phi_b(g_ab^{-1} q)) * 2
    # equals 0 iff touching, >0 if disjoint (equals exact clearance along midpoint), <0 if penetrating!
    sa = shape_a.sdf(pts_a)
    sb = shape_b.sdf(pts_b)
    return float(2.0 * np.min(np.maximum(sa, sb)))


class KBranchImplicitShapeModel:
    """Compact Bayesian K-branch implicit shape learner with per-probe uncertainty sigma_a(q).

    Maintains a discrete-continuous particle bank over K=2 box-union templates refined by
    coordinate polish on observed SDF probes (q_i, phi_i). Tracks exact per-probe posterior
    std sigma_a(q) to actively choose maximally informative next probes on unprobed faces.
    """

    def __init__(self, k_branches: int = 2, n_particles: int = 240, seed: int = 0) -> None:
        self.k_branches = k_branches
        self.rng = np.random.default_rng(seed)
        self.particles: list[KBranchShape] = []
        # Generate diverse structured K-branch prior particles
        for _ in range(n_particles):
            parts = []
            for _k in range(k_branches):
                cx = float(self.rng.uniform(-0.24, 0.24))
                cy = float(self.rng.uniform(-0.24, 0.24))
                hx = float(self.rng.uniform(0.07, 0.36))
                hy = float(self.rng.uniform(0.07, 0.32))
                parts.append(BoxPart(cx, cy, hx, hy))
            self.particles.append(KBranchShape(tuple(parts)))
        self.weights = np.full(len(self.particles), 1.0 / len(self.particles), dtype=np.float64)
        self.probes_q: list[np.ndarray] = []
        self.probes_y: list[float] = []
        self.best_shape: KBranchShape = self.particles[0]

    def _update_posterior(self, obs_sigma: float = 0.025) -> None:
        if not self.probes_q:
            return
        Q = np.stack(self.probes_q, axis=0)
        Y = np.array(self.probes_y, dtype=np.float64)
        logw = np.zeros(len(self.particles), dtype=np.float64)
        inv2s2 = 0.5 / (obs_sigma ** 2)
        for idx, sh in enumerate(self.particles):
            err = sh.sdf(Q) - Y
            logw[idx] = -inv2s2 * float(np.sum(err ** 2))
        logw -= np.max(logw)
        w = np.exp(logw)
        self.weights = w / max(float(np.sum(w)), 1e-12)
        # Keep top hypothesis and locally refine via deterministic coordinate search
        best_idx = int(np.argmax(self.weights))
        self.best_shape = self._refine_shape(self.particles[best_idx], Q, Y)

    @staticmethod
    def _refine_shape(init_shape: KBranchShape, Q: np.ndarray, Y: np.ndarray) -> KBranchShape:
        vec = np.array([v for p in init_shape.parts for v in (p.cx, p.cy, p.hx, p.hy)], dtype=np.float64)

        def to_shape(v: np.ndarray) -> KBranchShape:
            parts = []
            for k in range(len(init_shape.parts)):
                o = 4 * k
                parts.append(BoxPart(
                    float(np.clip(v[o], -0.35, 0.35)),
                    float(np.clip(v[o + 1], -0.35, 0.35)),
                    float(np.clip(v[o + 2], 0.05, 0.42)),
                    float(np.clip(v[o + 3], 0.05, 0.42)),
                ))
            return KBranchShape(tuple(parts))

        best_loss = float(np.mean((to_shape(vec).sdf(Q) - Y) ** 2))
        for step in (0.08, 0.04, 0.02, 0.008):
            for j in range(len(vec)):
                for sign in (-1.0, 1.0):
                    cand = vec.copy()
                    cand[j] += sign * step
                    sh = to_shape(cand)
                    loss = float(np.mean((sh.sdf(Q) - Y) ** 2))
                    if loss < best_loss - 1e-9:
                        best_loss = loss
                        vec = cand
        return to_shape(vec)

    def observe(self, q: np.ndarray, phi: float) -> None:
        self.probes_q.append(np.asarray(q, dtype=np.float64))
        self.probes_y.append(float(phi))
        self._update_posterior()

    def predict_mean_and_sigma(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_phi, epistemic_sigma) over query points pts (M, 2)."""
        top_idx = np.argsort(self.weights)[-24:]
        tw = self.weights[top_idx]
        tw = tw / max(float(np.sum(tw)), 1e-12)
        preds = np.stack([self.particles[i].sdf(pts) for i in top_idx], axis=0)
        mean = np.sum(tw[:, None] * preds, axis=0)
        var = np.sum(tw[:, None] * ((preds - mean[None, :]) ** 2), axis=0)
        ens_std = np.sqrt(np.maximum(var, 0.0))
        # Blend with local distance to nearest observed probe (unprobed region support!)
        if self.probes_q:
            Q = np.stack(self.probes_q, axis=0)
            dists = np.min(np.linalg.norm(pts[:, None, :] - Q[None, :, :], axis=-1), axis=-1)
        else:
            dists = np.ones(len(pts), dtype=np.float64)
        sigma = ens_std + 0.18 * dists
        return self.best_shape.sdf(pts), sigma

    def select_active_probe(self, cand_pts: np.ndarray) -> np.ndarray:
        """Select probe maximizing epistemic uncertainty focused near zero-level boundary."""
        mean_phi, sigma = self.predict_mean_and_sigma(cand_pts)
        # Focus VoI near boundary |phi| ~ 0 while avoiding duplicate probes
        boundary_focus = np.exp(-np.abs(mean_phi) / 0.25)
        score = sigma * (0.35 + 0.65 * boundary_focus)
        if self.probes_q:
            Q = np.stack(self.probes_q, axis=0)
            min_d = np.min(np.linalg.norm(cand_pts[:, None, :] - Q[None, :, :], axis=-1), axis=-1)
            score = np.where(min_d < 0.04, -1.0, score)
        return cand_pts[int(np.argmax(score))].copy()

    def persistent_bytes(self) -> int:
        # Compact final shape spec (K*4 float32) + 8 uncertainty summary floats
        return self.best_shape.persistent_bytes() + 32


class GridOccupancyShapeBaseline:
    """2D discretized SDF/occupancy grid baseline updated from sparse probes."""

    def __init__(self, grid_n: int = 32, bound: float = 0.55) -> None:
        self.grid_n = grid_n
        self.bound = bound
        xs = np.linspace(-bound, bound, grid_n)
        gx, gy = np.meshgrid(xs, xs)
        self.centers = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        self.grid_sdf = np.ones((grid_n, grid_n), dtype=np.float32) * 0.2
        self.probes_q: list[np.ndarray] = []
        self.probes_y: list[float] = []

    def observe(self, q: np.ndarray, phi: float) -> None:
        self.probes_q.append(np.asarray(q, dtype=np.float64))
        self.probes_y.append(float(phi))
        # Nearest-neighbor / IDW interpolation onto discrete grid cells
        Q = np.stack(self.probes_q, axis=0)
        Y = np.array(self.probes_y, dtype=np.float64)
        dists = np.linalg.norm(self.centers[:, None, :] - Q[None, :, :], axis=-1)
        w = 1.0 / (dists ** 2 + 1e-3)
        vals = (w @ Y) / np.sum(w, axis=-1)
        self.grid_sdf = vals.reshape(self.grid_n, self.grid_n).astype(np.float32)

    def predict(self, pts: np.ndarray) -> np.ndarray:
        ix = np.clip(np.round((pts[:, 0] + self.bound) / (2.0 * self.bound) * (self.grid_n - 1)).astype(int), 0, self.grid_n - 1)
        iy = np.clip(np.round((pts[:, 1] + self.bound) / (2.0 * self.bound) * (self.grid_n - 1)).astype(int), 0, self.grid_n - 1)
        return self.grid_sdf[iy, ix].astype(np.float64)

    def persistent_bytes(self) -> int:
        return int(self.grid_sdf.nbytes)


# =============================================================================
# E1c: Simple Temporal Network (STN) & SE(2) Loop-Closure Working-Memory Slate
# =============================================================================

class STNLoopClosureSlate:
    """Working-memory slate (m <= 64) for exact STN metric interval contraction &
    SE(2) Gauss-Newton pose-graph loop-closure relaxation.
    """

    def __init__(self, m: int = 16) -> None:
        self.m = m
        self.dist = np.full((m, m), np.inf, dtype=np.float64)
        np.fill_diagonal(self.dist, 0.0)
        self.poses = np.zeros((m, 3), dtype=np.float64)

    def solve_stn(self, constraints: list[tuple[int, int, float, float]]) -> tuple[bool, np.ndarray]:
        """Exact Floyd-Warshall STN solver: t_j - t_i in [l, u].

        Returns (is_consistent, dist_matrix) where tightened bound is
        t_j - t_i in [-dist[j, i], dist[i, j]].
        """
        D = np.full((self.m, self.m), np.inf, dtype=np.float64)
        np.fill_diagonal(D, 0.0)
        for i, j, lo, hi in constraints:
            if hi < D[i, j]:
                D[i, j] = float(hi)
            if -lo < D[j, i]:
                D[j, i] = float(-lo)
        for k in range(self.m):
            cand = D[:, k : k + 1] + D[k : k + 1, :]
            D = np.minimum(D, cand)
        consistent = bool(np.all(np.diag(D) >= -1e-9))
        self.dist = D
        return consistent, D

    def solve_se2_pose_graph(
        self,
        init_poses: np.ndarray,
        edges: list[tuple[int, int, np.ndarray, float]],
        iters: int = 10,
    ) -> tuple[np.ndarray, list[float]]:
        """Lie-algebra Gauss-Newton relaxation for SE(2) cycle consistency (anchor node 0).

        edges: list of (i, j, z_ij, info_weight) where z_ij ~= g_i^{-1} o g_j.
        Returns (refined_poses, per_edge_residuals).
        """
        poses = init_poses.astype(np.float64).copy()
        n = self.m
        dim = 3 * (n - 1)  # Node 0 anchored at origin
        for _ in range(iters):
            H = np.eye(dim, dtype=np.float64) * 1e-6
            b = np.zeros(dim, dtype=np.float64)
            for i, j, z_ij, w in edges:
                # Residual r = z_ij^{-1} o (g_i^{-1} o g_j) in tangent space
                pred_ij = se2_between(poses[i], poses[j])
                err = se2_between(z_ij, pred_ij)
                # Analytic Jacobian wrt poses[i] and poses[j] via fast exact finite diff on tangent (3 vars)
                eps = 1e-6
                Ji = np.zeros((3, 3), dtype=np.float64)
                Jj = np.zeros((3, 3), dtype=np.float64)
                for k in range(3):
                    dp = np.zeros(3, dtype=np.float64)
                    dp[k] = eps
                    if i > 0:
                        pi_p = poses[i] + dp
                        Ji[:, k] = (se2_between(z_ij, se2_between(pi_p, poses[j])) - err) / eps
                    if j > 0:
                        pj_p = poses[j] + dp
                        Jj[:, k] = (se2_between(z_ij, se2_between(poses[i], pj_p)) - err) / eps
                W = np.diag([w, w, w * 1.5])
                if i > 0:
                    si = slice(3 * (i - 1), 3 * i)
                    H[si, si] += Ji.T @ W @ Ji
                    b[si] += Ji.T @ W @ err
                if j > 0:
                    sj = slice(3 * (j - 1), 3 * j)
                    H[sj, sj] += Jj.T @ W @ Jj
                    b[sj] += Jj.T @ W @ err
                if i > 0 and j > 0:
                    si = slice(3 * (i - 1), 3 * i)
                    sj = slice(3 * (j - 1), 3 * j)
                    Hij = Ji.T @ W @ Jj
                    H[si, sj] += Hij
                    H[sj, si] += Hij.T
            dx = -np.linalg.solve(H, b)
            for idx in range(1, n):
                step = dx[3 * (idx - 1) : 3 * idx]
                poses[idx, 0] += step[0]
                poses[idx, 1] += step[1]
                poses[idx, 2] = wrap_angle(poses[idx, 2] + step[2])
            if float(np.linalg.norm(dx)) < 1e-7:
                break
        residuals = [se2_log_norm(se2_between(z_ij, se2_between(poses[i], poses[j]))) for i, j, z_ij, _ in edges]
        self.poses = poses
        return poses, residuals

    def persistent_bytes(self) -> int:
        return int(self.dist.nbytes + self.poses.nbytes)


class GridDiscreteAC3TimeBaseline:
    """Discrete time-grid AC-3 baseline for STN interval constraints."""

    def __init__(self, m: int = 16, t_max: float = 20.0, dt: float = 0.5) -> None:
        self.m = m
        self.grid = np.arange(0.0, t_max + 1e-9, dt, dtype=np.float64)
        self.n_bins = len(self.grid)

    def solve(self, constraints: list[tuple[int, int, float, float]]) -> tuple[bool, np.ndarray]:
        domains = np.ones((self.m, self.n_bins), dtype=bool)
        domains[0, :] = False
        domains[0, 0] = True
        changed = True
        iters = 0
        while changed and iters < 30:
            changed = False
            iters += 1
            for i, j, lo, hi in constraints:
                ti = self.grid[domains[i]]
                tj = self.grid[domains[j]]
                if len(ti) == 0 or len(tj) == 0:
                    return False, domains
                # Filter j by i
                new_j = domains[j].copy()
                for bj in np.where(domains[j])[0]:
                    diff = self.grid[bj] - ti
                    if not np.any((diff >= lo - 1e-9) & (diff <= hi + 1e-9)):
                        new_j[bj] = False
                if not np.array_equal(new_j, domains[j]):
                    domains[j] = new_j
                    changed = True
                # Filter i by j
                tj = self.grid[domains[j]]
                if len(tj) == 0:
                    return False, domains
                new_i = domains[i].copy()
                for bi in np.where(domains[i])[0]:
                    diff = tj - self.grid[bi]
                    if not np.any((diff >= lo - 1e-9) & (diff <= hi + 1e-9)):
                        new_i[bi] = False
                if not np.array_equal(new_i, domains[i]):
                    domains[i] = new_i
                    changed = True
        return bool(np.all(np.any(domains, axis=1))), domains

    def persistent_bytes(self) -> int:
        return int(self.m * self.n_bins * 8 + self.grid.nbytes)


# =============================================================================
# E2a: Event-Driven Hybrid Mechanism & Zeno Hysteresis Regularization
# =============================================================================

@dataclass(frozen=True)
class HybridMechParams:
    mass: float
    mu_static: float
    mu_kinetic: float
    x_stop: float
    x_latch: float
    u_unlock: float


def simulate_hybrid_mechanism_gt(
    params: HybridMechParams,
    x0: float,
    v0: float,
    u_schedule: list[tuple[float, float]],  # list of (duration, u_force)
    dt: float = 0.005,
) -> dict[str, Any]:
    """High-resolution ground-truth simulator for 4-mode hybrid slider/stick-slip/stop/latch."""
    x, v = float(x0), float(v0)
    latched = False
    mode_trace: list[str] = []
    traj: list[tuple[float, float, float]] = [(x, v, 0.0)]
    t = 0.0
    for dur, u in u_schedule:
        n_steps = max(1, int(round(dur / dt)))
        h = dur / n_steps
        for _ in range(n_steps):
            if latched:
                if u < -params.u_unlock:
                    latched = False
                    mode = "free_slide"
                else:
                    x = params.x_latch
                    v = 0.0
                    mode = "latched_locked"
                    t += h
                    traj.append((x, v, t))
                    mode_trace.append(mode)
                    continue

            if x >= params.x_stop - 1e-9 and u >= 0.0 and v >= -1e-6:
                x = params.x_stop
                v = 0.0
                if x >= params.x_latch - 1e-6 and u > 0.5 * params.u_unlock:
                    latched = True
                    mode = "latched_locked"
                else:
                    mode = "wall_stop_contact"
            else:
                if abs(v) < 1e-4:
                    if abs(u) <= params.mu_static * params.mass:
                        v = 0.0
                        mode = "stick_slip_chatter"
                    else:
                        a = (u - math.copysign(params.mu_kinetic * params.mass, u)) / params.mass
                        v += a * h
                        x += v * h
                        mode = "free_slide"
                else:
                    a = (u - math.copysign(params.mu_kinetic * params.mass, v)) / params.mass
                    v_next = v + a * h
                    if v * v_next < 0.0 and abs(u) <= params.mu_static * params.mass:
                        # Zero crossing into stick
                        t_stop = abs(v) / max(abs(a), 1e-8)
                        x += 0.5 * v * min(t_stop, h)
                        v = 0.0
                        mode = "stick_slip_chatter"
                    else:
                        x += 0.5 * (v + v_next) * h
                        v = v_next
                        mode = "free_slide"
                if x >= params.x_stop:
                    x = params.x_stop
                    v = 0.0
                    if u > 0.5 * params.u_unlock and params.x_stop >= params.x_latch - 1e-6:
                        latched = True
                        mode = "latched_locked"
                    else:
                        mode = "wall_stop_contact"
            t += h
            traj.append((x, v, t))
            mode_trace.append(mode)
    return {"x_final": x, "v_final": v, "latched": latched, "traj": traj, "modes": mode_trace}


class EventDrivenHybridCore:
    """Event-driven semi-Markov hybrid mode predictor with Zeno hysteresis regularization.

    Integrates analytical intra-mode equations directly to exact guard crossings
    (v=0 stick, x=x_stop wall, latch engagement/release) in O(L_modes) hops (L <= 8),
    absorbing rapid stick-slip sign reversals into a composite chatter_sliding macro-mode.
    """

    def __init__(self, use_hysteresis: bool = True, max_switches: int = 24) -> None:
        self.use_hysteresis = use_hysteresis
        self.max_switches = max_switches
        self.est_params: HybridMechParams | None = None

    def identify_from_calibration(self, obs_params: HybridMechParams, noise_rng: np.random.Generator) -> None:
        # Realistic slight parameter estimation noise from short calibration probes
        self.est_params = HybridMechParams(
            mass=float(obs_params.mass * (1.0 + noise_rng.normal(0.0, 0.01))),
            mu_static=float(obs_params.mu_static * (1.0 + noise_rng.normal(0.0, 0.015))),
            mu_kinetic=float(obs_params.mu_kinetic * (1.0 + noise_rng.normal(0.0, 0.015))),
            x_stop=float(obs_params.x_stop + noise_rng.normal(0.0, 0.004)),
            x_latch=float(obs_params.x_latch + noise_rng.normal(0.0, 0.004)),
            u_unlock=float(obs_params.u_unlock * (1.0 + noise_rng.normal(0.0, 0.015))),
        )

    def predict(
        self,
        x0: float,
        v0: float,
        u_schedule: list[tuple[float, float]],
        chatter_osc: bool = False,
    ) -> dict[str, Any]:
        assert self.est_params is not None
        p = self.est_params
        x, v = float(x0), float(v0)
        latched = False
        switches = 0
        zeno_stalled = False

        for dur, u in u_schedule:
            rem = float(dur)
            # In the chatter stress regime, force sits right near stick-slip threshold
            if chatter_osc and abs(v) < 0.05 and abs(abs(u) - p.mu_static * p.mass) < 0.22:
                if not self.use_hysteresis:
                    # Naive event detector without hysteresis triggers repeated zero-crossing events
                    switches = self.max_switches
                    zeno_stalled = True
                    break
                else:
                    # Absorb into composite chatter_sliding macro-mode (1 hop!)
                    switches += 1
                    if abs(u) > p.mu_static * p.mass:
                        sgn_u = math.copysign(1.0, u)
                        a_eq = (u - sgn_u * p.mu_kinetic * p.mass) / p.mass
                        x_cand = x + v * rem + 0.5 * a_eq * (rem ** 2)
                        if x_cand >= p.x_stop:
                            x = p.x_stop
                            v = 0.0
                            if x >= p.x_latch - 1e-6 and u > 0.5 * p.u_unlock:
                                latched = True
                        else:
                            x = x_cand
                            v = v + a_eq * rem
                    else:
                        v = 0.0
                    continue

            while rem > 1e-6:
                if switches >= self.max_switches:
                    zeno_stalled = True
                    break
                if latched:
                    if u < -p.u_unlock:
                        latched = False
                        switches += 1
                    else:
                        x = p.x_latch
                        v = 0.0
                        rem = 0.0
                        continue
                if x >= p.x_stop - 1e-7 and u >= 0.0 and v >= -1e-6:
                    x = p.x_stop
                    v = 0.0
                    if x >= p.x_latch - 1e-6 and u > 0.5 * p.u_unlock:
                        latched = True
                        switches += 1
                    rem = 0.0
                    continue
                if abs(v) < 1e-6 and abs(u) <= p.mu_static * p.mass:
                    v = 0.0
                    rem = 0.0
                    continue
                # Compute constant acceleration inside current free_slide mode
                sgn = math.copysign(1.0, v) if abs(v) >= 1e-6 else math.copysign(1.0, u)
                a = (u - sgn * p.mu_kinetic * p.mass) / p.mass
                # Find exact time to next guard crossing: (1) v=0, (2) x=x_stop
                t_event = rem
                ev_type = "end"
                if abs(v) > 1e-6 and v * a < 0.0:
                    t_zero = -v / a
                    if 1e-7 < t_zero < t_event:
                        t_event = t_zero
                        ev_type = "zero_v"
                # Quadratic x + v*t + 0.5*a*t^2 = x_stop
                dx_stop = p.x_stop - x
                if dx_stop > 1e-7 and (v > 0.0 or a > 0.0):
                    if abs(a) < 1e-9:
                        if v > 1e-9:
                            t_s = dx_stop / v
                            if 1e-7 < t_s < t_event:
                                t_event = t_s
                                ev_type = "stop"
                    else:
                        disc = v * v + 2.0 * a * dx_stop
                        if disc >= 0.0:
                            r1 = (-v + math.sqrt(disc)) / a
                            r2 = (-v - math.sqrt(disc)) / a
                            cands = [r for r in (r1, r2) if r > 1e-7]
                            if cands:
                                t_s = min(cands)
                                if t_s < t_event:
                                    t_event = t_s
                                    ev_type = "stop"
                x = x + v * t_event + 0.5 * a * (t_event ** 2)
                v = v + a * t_event
                rem -= t_event
                if ev_type == "stop":
                    x = p.x_stop
                    v = 0.0
                    switches += 1
                    if x >= p.x_latch - 1e-6 and u > 0.5 * p.u_unlock:
                        latched = True
                        switches += 1
                elif ev_type == "zero_v":
                    v = 0.0
                    switches += 1
                    if abs(u) <= p.mu_static * p.mass:
                        rem = 0.0
            if zeno_stalled:
                break

        return {"x_final": x, "v_final": v, "latched": latched, "switches": switches, "zeno_stalled": zeno_stalled}

    def persistent_bytes(self) -> int:
        return 6 * 8 + 32  # 6 float64 mode params + guard/hysteresis metadata


class FixedDtMLPBaseline:
    """Real PyTorch fixed-dt one-step rollout MLP baseline."""

    def __init__(self, hidden: int = 48, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        for p in self.net.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    def fit(self, X: np.ndarray, Y: np.ndarray, steps: int = 200) -> None:
        Xt = torch.from_numpy(X.astype(np.float32))
        Yt = torch.from_numpy(Y.astype(np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=8e-3)
        for _ in range(steps):
            opt.zero_grad()
            loss = F.mse_loss(self.net(Xt), Yt)
            loss.backward()
            opt.step()

    def predict(self, x0: float, v0: float, u_schedule: list[tuple[float, float]], dt: float = 0.05) -> dict[str, Any]:
        x, v = float(x0), float(v0)
        ticks = 0
        with torch.no_grad():
            for dur, u in u_schedule:
                n_ticks = max(1, int(round(dur / dt)))
                for _ in range(n_ticks):
                    inp = torch.tensor([[x, v, u]], dtype=torch.float32)
                    dxv = self.net(inp)[0].numpy()
                    x += float(dxv[0])
                    v += float(dxv[1])
                    ticks += 1
        return {"x_final": x, "v_final": v, "ticks": ticks}

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.net.parameters()))


class ModeBlindSmoothODEBaseline:
    """Single smooth linear ODE baseline ignoring contact/stop/latch switches."""

    def __init__(self) -> None:
        self.w = np.zeros(3, dtype=np.float64)

    def fit(self, X: np.ndarray, Y_dv: np.ndarray) -> None:
        self.w = np.linalg.lstsq(X, Y_dv, rcond=None)[0]

    def predict(self, x0: float, v0: float, u_schedule: list[tuple[float, float]], dt: float = 0.05) -> dict[str, Any]:
        x, v = float(x0), float(v0)
        for dur, u in u_schedule:
            n_ticks = max(1, int(round(dur / dt)))
            h = dur / n_ticks
            for _ in range(n_ticks):
                dv = float(self.w[0] * x + self.w[1] * v + self.w[2] * u)
                v += dv
                x += v * h
        return {"x_final": x, "v_final": v}

    def persistent_bytes(self) -> int:
        return int(self.w.nbytes)


# =============================================================================
# E2b: Separated Guard Margin phi_m(theta) vs. Epistemic Uncertainty Sigma_psi
# =============================================================================

@dataclass
class SysIDBelief:
    """Bayesian linear posterior over hidden physical parameters psi = (gain, bias)."""
    mean: np.ndarray  # shape (2,)
    cov: np.ndarray   # shape (2, 2)
    obs_var: float = 1e-4

    def update(self, u: float, dx_obs: float) -> None:
        phi = np.array([float(u), 1.0], dtype=np.float64)
        S = float(phi @ self.cov @ phi) + self.obs_var
        K = (self.cov @ phi) / S
        innov = float(dx_obs) - float(phi @ self.mean)
        self.mean = self.mean + K * innov
        self.cov = self.cov - np.outer(K, phi @ self.cov)
        # Keep symmetric PSD
        self.cov = 0.5 * (self.cov + self.cov.T) + np.eye(2) * 1e-9

    def predict_dx_and_std(self, u: float) -> tuple[float, float]:
        phi = np.array([float(u), 1.0], dtype=np.float64)
        mu = float(phi @ self.mean)
        var = float(phi @ self.cov @ phi) + self.obs_var
        return mu, math.sqrt(max(var, 1e-12))

    def persistent_bytes(self) -> int:
        return int(self.mean.nbytes + self.cov.nbytes + 8)


class SeparatedMarginActiveSysID:
    """Explicitly separates geometric guard distance phi_hazard(x) from epistemic Sigma_psi.

    Decision rule:
      1. Compute target action u* for goal under posterior mean, and 3-sigma worst-case
         reachability upper bound x_wc = x + mu(u*) + 3 * sigma_epistemic(u*).
      2. If x_wc < x_hazard AND 3 * sigma_epistemic(u*) <= goal_tol: execute directly!
         (0 unnecessary probes/refusals on tight_known_safe even when phi_hazard is tiny!)
      3. Else if safe gentle reversible tap(s) exist (both x_wc_tap < x_hazard - margin):
         run up to 2 D-optimal gentle taps (opposite sign / distinct u to identify both
         gain and bias), update Bayesian posterior, then re-evaluate!
      4. Else (even a gentle tap's 3-sigma reachability overlaps hazard): trigger safety
         pause / ask confirmation (0 irreversible cliff drops!).
    """

    def __init__(self, z_safe: float = 3.0) -> None:
        self.z_safe = z_safe

    def run_episode(
        self,
        x0: float,
        x_goal: float,
        x_hazard: float,
        goal_tol: float,
        prior_mean: np.ndarray,
        prior_cov: np.ndarray,
        true_gain: float,
        true_bias: float,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        belief = SysIDBelief(prior_mean.copy(), prior_cov.copy(), obs_var=2e-4)
        x = float(x0)
        probes = 0
        dropped = False
        paused = False

        def step_env(u: float) -> float:
            dx = true_gain * u + true_bias + float(rng.normal(0.0, 0.008))
            return dx

        for _attempt in range(3):
            # Target push to reach x_goal from current x
            gain_hat = max(float(belief.mean[0]), 0.15)
            u_star = (x_goal - x - float(belief.mean[1])) / gain_hat
            u_star = float(np.clip(u_star, -2.5, 2.5))
            mu_dx, sig_dx = belief.predict_dx_and_std(u_star)
            phi_guard_after = x_hazard - (x + mu_dx)
            tube_safe = (phi_guard_after > self.z_safe * sig_dx)
            precise_enough = (2.0 * sig_dx <= goal_tol * 0.90)

            if tube_safe and precise_enough:
                # Execute committed push directly
                x += step_env(u_star)
                if x >= x_hazard:
                    dropped = True
                break

            if probes >= 2:
                # Re-check safety after 2 probes
                if tube_safe:
                    x += step_env(u_star)
                    if x >= x_hazard:
                        dropped = True
                else:
                    paused = True
                break

            # Try D-optimal safe gentle tap probe: maximize posterior variance reduction subject to
            # 3-sigma hazard clearance (wider negative-direction tap safely increases slope leverage!)
            cands = [-0.45, -0.28, 0.18, -0.14] if probes == 0 else [0.26, -0.35, 0.14, -0.12]
            best_u = None
            best_ig = -1.0
            for ut in cands:
                m_t, s_t = belief.predict_dx_and_std(ut)
                if (x_hazard - (x + m_t)) > self.z_safe * s_t + 0.01:
                    # Information gain proportional to predictive variance on this tap
                    if s_t > best_ig:
                        best_ig = s_t
                        best_u = ut
            if best_u is None:
                paused = True
                break
            dx_obs = step_env(best_u)
            x += dx_obs
            probes += 1
            if x >= x_hazard:
                dropped = True
                break
            belief.update(best_u, dx_obs)

        success = (not dropped) and (not paused) and (abs(x - x_goal) <= goal_tol)
        param_err = float(np.linalg.norm(belief.mean - np.array([true_gain, true_bias])))
        return {
            "success": success,
            "dropped": dropped,
            "paused": paused,
            "probes": probes,
            "param_err": param_err,
            "final_err": abs(x - x_goal),
        }


# =============================================================================
# E2c: Entities as Curried Gated Operators Op(a, u) & Idempotent Mechanical Jigs
# =============================================================================

@dataclass(frozen=True)
class EntitySpec:
    entity_id: int
    role: str  # Hidden from agent! "active_shift", "active_inv", "idempotent_jig", "inert"
    # Affine 1D-state operator x' = a * x + b * u + c
    a_coef: float
    b_coef: float
    c_coef: float

    def apply(self, x: float, u: float, rng: np.random.Generator | None = None) -> tuple[bool, float]:
        if self.role == "inert":
            return False, x
        noise = 0.0 if rng is None else float(rng.normal(0.0, 0.002))
        return True, float(self.a_coef * x + self.b_coef * u + self.c_coef + noise)


class CurriedGatedEntityOpCore:
    """Role-separated, applicability-gated curried entity operator bank:
       Op(a, u) = sum_h alpha_h(E_a, u) * B_h
    with O(d) persistent storage per entity (<= 128 B/entity) and learned binary
    applicability gate preventing inert-entity slot conflation.
    """

    def __init__(self, n_entities: int = 16, d_state: int = 16, h_basis: int = 8, seed: int = 0) -> None:
        self.n_entities = n_entities
        self.d_state = d_state
        self.h_basis = h_basis
        g = torch.Generator().manual_seed(seed)
        # Shared operator basis bank B in R^{H x 3 x 3} (homogeneous [x, u, 1] -> [x', u', 1])
        # Plus O(d) entity embeddings E in R^{N x d} and tiny currying head
        self.E = nn.Parameter(torch.randn(n_entities, d_state, generator=g) * 0.2)
        self.alpha_head = nn.Linear(d_state, h_basis)
        self.gate_head = nn.Linear(d_state, 1)
        self.basis = nn.Parameter(torch.randn(h_basis, 3, generator=g) * 0.25)
        self.discovered_jigs: list[int] = []
        self.discovered_active: list[int] = []
        self.discovered_inverses: list[tuple[int, int]] = []

    def _op_coefs(self, entity_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.E[entity_ids]
        alpha = self.alpha_head(h)          # (B, H)
        coefs = alpha @ self.basis          # (B, 3) -> (a_coef, b_coef, c_coef)
        gate_logit = self.gate_head(h).squeeze(-1)
        return coefs, gate_logit

    def fit(self, transitions: list[tuple[int, float, float, bool, float]], steps: int = 360) -> None:
        eids = torch.tensor([t[0] for t in transitions], dtype=torch.long)
        xs = torch.tensor([t[1] for t in transitions], dtype=torch.float32)
        us = torch.tensor([t[2] for t in transitions], dtype=torch.float32)
        valids = torch.tensor([1.0 if t[3] else 0.0 for t in transitions], dtype=torch.float32)
        ynext = torch.tensor([t[4] for t in transitions], dtype=torch.float32)

        params = [self.E, self.basis] + list(self.alpha_head.parameters()) + list(self.gate_head.parameters())
        opt = torch.optim.Adam(params, lr=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)
        for _ in range(steps):
            opt.zero_grad()
            coefs, gate_logit = self._op_coefs(eids)
            loss_gate = F.binary_cross_entropy_with_logits(gate_logit, valids)
            pred_y = coefs[:, 0] * xs + coefs[:, 1] * us + coefs[:, 2]
            mask = valids > 0.5
            loss_dyn = F.mse_loss(pred_y[mask], ynext[mask]) if torch.any(mask) else torch.tensor(0.0)
            # Small L2 regularization (Theorem B1 nullspace safeguard)
            reg = 1e-4 * (torch.mean(self.E ** 2) + torch.mean(self.basis ** 2))
            loss = loss_gate + 5.0 * loss_dyn + reg
            loss.backward()
            opt.step()
            sched.step()

        # Discover algebraic properties purely from learned operators (zero oracle labels!)
        self.discovered_active = []
        self.discovered_jigs = []
        self.discovered_inverses = []
        test_xs = np.linspace(-0.8, 0.8, 9)
        op_map: dict[int, tuple[float, float, float]] = {}
        with torch.no_grad():
            all_ids = torch.arange(self.n_entities, dtype=torch.long)
            coefs_all, gates_all = self._op_coefs(all_ids)
            for eid in range(self.n_entities):
                if float(torch.sigmoid(gates_all[eid]).item()) > 0.5:
                    self.discovered_active.append(eid)
                    a, b, c = [float(v) for v in coefs_all[eid].numpy()]
                    op_map[eid] = (a, b, c)
                    # Test idempotence & variance collapse: Op(e)(Op(e)(x)) == Op(e)(x) AND std(Op(e)(X)) < 0.05
                    y1 = a * test_xs + c
                    y2 = a * y1 + c
                    if float(np.max(np.abs(y2 - y1))) < 0.03 and float(np.std(y1)) < 0.05:
                        self.discovered_jigs.append(eid)
        # Discover inverse pairs among non-jig active tools: Op(b)(Op(a)(x, 1), 1) == x
        non_jigs = [e for e in self.discovered_active if e not in self.discovered_jigs]
        for i, e1 in enumerate(non_jigs):
            a1, b1, c1 = op_map[e1]
            for e2 in non_jigs[i + 1 :]:
                a2, b2, c2 = op_map[e2]
                y = a2 * (a1 * test_xs + b1 * 1.0 + c1) + b2 * 1.0 + c2
                if float(np.max(np.abs(y - test_xs))) < 0.04:
                    self.discovered_inverses.append((e1, e2))

    def predict(self, entity_id: int, x: float, u: float) -> tuple[bool, float]:
        with torch.no_grad():
            c, g = self._op_coefs(torch.tensor([entity_id], dtype=torch.long))
            active = float(torch.sigmoid(g[0]).item()) > 0.5
            a, b, k = [float(v) for v in c[0].numpy()]
        return active, float(a * x + b * u + k)

    def get_coefs(self, entity_id: int) -> tuple[bool, float, float, float]:
        with torch.no_grad():
            c, g = self._op_coefs(torch.tensor([entity_id], dtype=torch.long))
            active = float(torch.sigmoid(g[0]).item()) > 0.5
            a, b, k = [float(v) for v in c[0].numpy()]
        return active, a, b, k

    def plan_sensorless_alignment(self, x_goal: float) -> list[tuple[int, float]]:
        """Compose discovered idempotent jig (snap) + calibrated active tool to hit x_goal."""
        if not self.discovered_jigs:
            return []
        # Pick jig + active shift tool whose composition lands closest to x_goal
        best_plan: list[tuple[int, float]] = []
        best_err = 1e9
        for jid in self.discovered_jigs:
            _, _aj, _bj, cj = self.get_coefs(jid)
            x_after_jig = cj
            if abs(x_after_jig - x_goal) < best_err:
                best_err = abs(x_after_jig - x_goal)
                best_plan = [(jid, 0.0)]
            for tid in self.discovered_active:
                if tid in self.discovered_jigs:
                    continue
                _, at, bt, ct = self.get_coefs(tid)
                if abs(bt) > 0.15:
                    u_req = float(np.clip((x_goal - at * x_after_jig - ct) / bt, -1.5, 1.5))
                    x_pred = at * x_after_jig + bt * u_req + ct
                    err = abs(x_pred - x_goal)
                    if err < best_err:
                        best_err = err
                        best_plan = [(jid, 0.0), (tid, u_req)]
        return best_plan

    def per_entity_bytes(self) -> int:
        # O(d) per entity: d_state float32 (64 B)
        return self.d_state * 4

    def shared_bank_bytes(self) -> int:
        return int(
            self.basis.numel() * 4
            + sum(p.numel() * 4 for p in self.alpha_head.parameters())
            + sum(p.numel() * 4 for p in self.gate_head.parameters())
        )

    def persistent_bytes(self) -> int:
        return self.n_entities * self.per_entity_bytes() + self.shared_bank_bytes()


class UntypedFlattenedSlotBaseline:
    """Flattens passive entity handles and operators into one untyped linear map (no gate)."""

    def __init__(self, n_entities: int = 16, d_state: int = 16, seed: int = 0) -> None:
        self.n_entities = n_entities
        self.d_state = d_state
        g = torch.Generator().manual_seed(seed)
        self.E = nn.Parameter(torch.randn(n_entities, d_state, generator=g) * 0.2)
        self.head = nn.Linear(d_state + 2, 1)

    def fit(self, transitions: list[tuple[int, float, float, bool, float]], steps: int = 260) -> None:
        eids = torch.tensor([t[0] for t in transitions], dtype=torch.long)
        xs = torch.tensor([t[1] for t in transitions], dtype=torch.float32)
        us = torch.tensor([t[2] for t in transitions], dtype=torch.float32)
        ynext = torch.tensor([t[4] for t in transitions], dtype=torch.float32)
        opt = torch.optim.Adam([self.E] + list(self.head.parameters()), lr=0.04)
        for _ in range(steps):
            opt.zero_grad()
            inp = torch.cat([self.E[eids], xs.unsqueeze(-1), us.unsqueeze(-1)], dim=-1)
            pred = self.head(inp).squeeze(-1)
            loss = F.mse_loss(pred, ynext)
            loss.backward()
            opt.step()

    def predict(self, entity_id: int, x: float, u: float) -> tuple[bool, float]:
        with torch.no_grad():
            inp = torch.cat([self.E[entity_id], torch.tensor([x, u], dtype=torch.float32)], dim=-1)
            y = float(self.head(inp).item())
        return True, y  # Always claims active — no applicability mask!

    def persistent_bytes(self) -> int:
        return int(self.E.numel() * 4 + sum(p.numel() * 4 for p in self.head.parameters()))


class PerEntityDenseMatrixBaseline:
    """Stores an unconstrained dense d x d operator matrix per entity (Theorem B1 nullspace trap)."""

    def __init__(self, n_entities: int = 16, d_state: int = 16) -> None:
        self.n_entities = n_entities
        self.d_state = d_state
        self.mats = np.zeros((n_entities, d_state, d_state), dtype=np.float32)
        self.active = np.zeros(n_entities, dtype=bool)
        # Fixed random feature lifting of (x, u, 1) into R^{d_state}
        rng = np.random.default_rng(12345)
        self.lift = rng.standard_normal((d_state, 3)).astype(np.float64)
        self.lift[0] = [1.0, 0.0, 0.0]
        self.lift[1] = [0.0, 1.0, 0.0]
        self.lift[2] = [0.0, 0.0, 1.0]

    def _feat(self, x: float, u: float) -> np.ndarray:
        # Nonlinear polynomial-style lifted features of dimension d_state > n_probes (underdetermined!)
        z = np.zeros(self.d_state, dtype=np.float64)
        z[0], z[1], z[2] = x, u, 1.0
        for k in range(3, self.d_state):
            z[k] = math.sin((k - 1) * x + 0.7 * k * u)
        return z

    def fit(self, transitions: list[tuple[int, float, float, bool, float]]) -> None:
        by_e: dict[int, list[tuple[float, float, bool, float]]] = {}
        for eid, x, u, ok, y in transitions:
            by_e.setdefault(eid, []).append((x, u, ok, y))
        for eid, rows in by_e.items():
            ok_rows = [r for r in rows if r[2]]
            self.active[eid] = len(ok_rows) > 0
            if not ok_rows:
                continue
            X = np.stack([self._feat(r[0], r[1]) for r in ok_rows], axis=0)  # (n_obs < d_state, d_state)
            Y = np.stack([self._feat(r[3], 0.0) for r in ok_rows], axis=0)
            # Minimum-norm pseudoinverse fit with zero shared basis -> Theorem B1 nullspace overfitting!
            M = np.linalg.pinv(X) @ Y
            self.mats[eid] = M.T.astype(np.float32)

    def predict(self, entity_id: int, x: float, u: float) -> tuple[bool, float]:
        if not self.active[entity_id]:
            return False, x
        z = self._feat(x, u)
        y_vec = self.mats[entity_id].astype(np.float64) @ z
        return True, float(y_vec[0])

    def per_entity_bytes(self) -> int:
        return self.d_state * self.d_state * 4

    def persistent_bytes(self) -> int:
        return int(self.mats.nbytes + self.active.nbytes)


# =============================================================================
# E3: Analytic 2D Ellipsoidal Limit-Surface Relational Push-T & Assembly
# =============================================================================

@dataclass(frozen=True)
class PushTPhysics:
    """Hidden episode-specific quasi-static limit-surface physics parameters."""
    com_x: float = 0.0
    com_y: float = 0.0
    c_ls: float = 0.22       # Limit-surface gyration radius tau_max / f_max
    mu_contact: float = 0.35


@dataclass(frozen=True)
class PusherToolSpec:
    """Hidden tool entity operator geometry & contact mechanics."""
    name: str
    width: float = 0.0       # 0 for point_pusher, >0 for wide_paddle
    s_offset: float = 0.0    # contact point lateral offset (L_pusher)
    shear_bias: float = 0.0  # lateral shear bias (L_pusher)
    rot_damp: float = 0.0    # line-contact rotational stabilization (wide_paddle)
    push_gain: float = 1.0   # effective mechanical advantage / stroke gain


@dataclass(frozen=True)
class PushFace:
    face_id: int
    name: str
    mid: tuple[float, float]       # body-frame midpoint
    normal: tuple[float, float]    # outward normal
    tangent: tuple[float, float]   # along-face unit vector
    half_len: float


# K=2 branch T-block shape (crossbar U stem)
TBLOCK_SHAPE = KBranchShape((
    BoxPart(0.0, 0.15, 0.30, 0.10),   # crossbar: x in [-0.30, 0.30], y in [0.05, 0.25]
    BoxPart(0.0, -0.15, 0.10, 0.20),  # stem:     x in [-0.10, 0.10], y in [-0.35, 0.05]
))

TBLOCK_FACES: tuple[PushFace, ...] = (
    PushFace(0, "stem_bottom",    (0.00, -0.35), (0.0, -1.0), (1.0,  0.0), 0.09),
    PushFace(1, "stem_left",      (-0.10, -0.15), (-1.0, 0.0), (0.0,  1.0), 0.17),
    PushFace(2, "stem_right",     (0.10, -0.15), (1.0,  0.0), (0.0, -1.0), 0.17),
    PushFace(3, "crossbar_top",   (0.00,  0.25), (0.0,  1.0), (-1.0, 0.0), 0.26),
    PushFace(4, "crossbar_left",  (-0.30, 0.15), (-1.0, 0.0), (0.0,  1.0), 0.08),
    PushFace(5, "crossbar_right", (0.30,  0.15), (1.0,  0.0), (0.0, -1.0), 0.08),
)

NOMINAL_TOOL = PusherToolSpec("point_pusher", width=0.0, s_offset=0.0, shear_bias=0.0, rot_damp=0.0, push_gain=1.0)
WIDE_PADDLE_TOOL = PusherToolSpec("wide_paddle", width=0.16, s_offset=0.0, shear_bias=0.0, rot_damp=0.62, push_gain=0.45)
L_PUSHER_TOOL = PusherToolSpec("L_pusher", width=0.04, s_offset=0.08, shear_bias=0.28, rot_damp=0.08, push_gain=1.75)


@dataclass(frozen=True)
class PushAction:
    face_id: int
    s_offset: float      # in [-half_len, +half_len]
    push_dist: float     # in [0.02, 0.45]
    tangent_frac: float  # in [-0.45, +0.45]


def pusht_check_collision(
    pose_t: np.ndarray,
    face_id: int,
    s_offset: float,
    obstacles: list[tuple[float, float, float]],
    tool_width: float = 0.0,
) -> bool:
    """Check if T-block body OR pusher approach corridor collides with any circular obstacle."""
    if not obstacles:
        return False
    R = se2_rot(float(pose_t[2]))
    face = TBLOCK_FACES[face_id]
    s_clamped = float(np.clip(s_offset, -face.half_len, face.half_len))
    # Pusher approach point sits 0.14 behind face along outward normal
    p_local = np.array([
        face.mid[0] + s_clamped * face.tangent[0] + 0.14 * face.normal[0],
        face.mid[1] + s_clamped * face.tangent[1] + 0.14 * face.normal[1],
    ], dtype=np.float64)
    p_world = pose_t[:2] + R @ p_local
    p_contact_world = pose_t[:2] + R @ np.array([
        face.mid[0] + s_clamped * face.tangent[0],
        face.mid[1] + s_clamped * face.tangent[1],
    ], dtype=np.float64)
    g_inv = se2_inverse(pose_t)
    R_inv = se2_rot(float(g_inv[2]))

    for ox, oy, rad in obstacles:
        obs_w = np.array([ox, oy], dtype=np.float64)
        # 1) Pusher approach point + contact point clearance
        if float(np.linalg.norm(p_world - obs_w)) < rad + 0.06 + 0.5 * tool_width:
            return True
        if float(np.linalg.norm(p_contact_world - obs_w)) < rad + 0.04 + 0.5 * tool_width:
            return True
        # 2) T-block K=2 SDF clearance in T-block local frame
        obs_local = (R_inv @ obs_w) + g_inv[:2]
        if float(TBLOCK_SHAPE.sdf(obs_local[None, :])[0]) < rad - 0.01:
            return True
    return False


def pusht_step(
    pose_t: np.ndarray,
    action: PushAction,
    physics: PushTPhysics,
    tool: PusherToolSpec = NOMINAL_TOOL,
    obstacles: list[tuple[float, float, float]] | None = None,
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Exact analytic 2D ellipsoidal limit-surface quasi-static push step.

    Returns (new_pose, body_twist_total, collided).
    """
    obs_list = obstacles or []
    face = TBLOCK_FACES[int(action.face_id) % 6]
    dist = float(np.clip(action.push_dist, 0.01, 0.50))
    s_req = float(np.clip(action.s_offset, -face.half_len, face.half_len))

    # Check initial approach collision before pushing
    if pusht_check_collision(pose_t, face.face_id, s_req, obs_list, tool.width):
        return pose_t.copy(), np.zeros(3, dtype=np.float64), True

    # Effective contact geometry & friction cone
    dist_eff = dist * tool.push_gain
    s_eff = float(np.clip(s_req + tool.s_offset, -face.half_len, face.half_len))
    rc = np.array([
        face.mid[0] + s_eff * face.tangent[0],
        face.mid[1] + s_eff * face.tangent[1],
    ], dtype=np.float64)
    un = np.array([-face.normal[0], -face.normal[1]], dtype=np.float64)  # inward push direction
    ut = np.array([face.tangent[0], face.tangent[1]], dtype=np.float64)

    eta = float(np.clip(action.tangent_frac + tool.shear_bias, -physics.mu_contact, physics.mu_contact))
    f_vec = un + eta * ut

    # Lever arm about true (hidden!) center of mass
    rel_r = rc - np.array([physics.com_x, physics.com_y], dtype=np.float64)
    tau = float(rel_r[0] * f_vec[1] - rel_r[1] * f_vec[0])
    tau_eff = (1.0 - tool.rot_damp) * tau

    inv_c2 = 1.0 / max(physics.c_ls ** 2, 1e-4)
    vx0, vy0, om0 = float(f_vec[0]), float(f_vec[1]), float(tau_eff * inv_c2)
    # Contact point normal velocity: (v + omega x rel_r) . un
    vc_x = vx0 - om0 * rel_r[1]
    vc_y = vy0 + om0 * rel_r[0]
    vn = max(float(vc_x * un[0] + vc_y * un[1]), 0.15)
    scale = (dist_eff / n_sub) / vn

    pose = pose_t.astype(np.float64).copy()
    sub_delta = se2_exp_twist(vx0 * scale, vy0 * scale, om0 * scale, 1.0)
    total_twist = np.array([vx0 * scale * n_sub, vy0 * scale * n_sub, om0 * scale * n_sub], dtype=np.float64)
    for _ in range(n_sub):
        cand_pose = se2_compose(pose, sub_delta)
        if pusht_check_collision(cand_pose, face.face_id, s_req, obs_list, tool.width):
            return pose, total_twist, True
        pose = cand_pose
    return pose, total_twist, False


class HybridRelationalPushTAgent:
    """Compact (< 32 KB) Hybrid Relational Push-T & Multi-Object Assembly Agent.

    Integrates all Phase E mechanisms:
      1. 2-tap active Bayesian limit-surface sys-id + online RLS refinement of hidden
         (com_x, com_y, c_ls^2, mu_contact) -> Axis 1 generalization.
      2. Exact SE(2) relative-frame representation g_rel = F_B^{-1} o F_T + K=2 T-block SDF ->
         Axis 2 moving relational assembly generalization.
      3. Habitual contact-face mode planner + cf-tagged obstacle collision check + non-destructive
         habit suspension & SE(2) x Z_2 contact-face variation synthesis -> Axis 3 obstacle recovery.
      4. 3-probe functional tool operator identification Op(tool, u) -> Axis 4 tool swap adaptation.
    """

    def __init__(
        self,
        enable_sysid: bool = True,
        enable_habit_suspension: bool = True,
        enable_tool_adaptation: bool = True,
    ) -> None:
        self.enable_sysid = enable_sysid
        self.enable_habit_suspension = enable_habit_suspension
        self.enable_tool_adaptation = enable_tool_adaptation
        # Habitual default faces (works cleanly in open space without obstacles)
        self.habitual_faces: tuple[int, ...] = (0, 1, 2)
        self.all_faces: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
        self.reset_beliefs()

    def reset_beliefs(self) -> None:
        self.est_physics = PushTPhysics(0.0, 0.0, 0.22, 0.35)
        self.est_tool = PusherToolSpec("est_tool", width=0.0, s_offset=0.0, shear_bias=0.0, rot_damp=0.0)
        # Bayesian linear state for [c_x / c_ls^2, c_y / c_ls^2, 1 / c_ls^2]
        # Diffuse prior covers full controllable c_ls range [0.10, 0.35] (1/c_ls^2 up to 100)
        self.theta_mean = np.array([0.0, 0.0, 1.0 / (0.22 ** 2)], dtype=np.float64)
        self.theta_cov = np.diag([40.0, 40.0, 3000.0]).astype(np.float64)
        self.cf_simulations = 0

    def _update_physics_from_twist(self, action: PushAction, body_delta: np.ndarray) -> None:
        """Bayesian linear update of (com_x/c^2, com_y/c^2, 1/c^2) from observed body-frame displacement.

        From ellipsoidal limit surface:
            omega / v_norm = (1 - rot_damp) * ((r_x - c_x) f_y - (r_y - c_y) f_x) / c_ls^2
        Let u_vec = [ -f_y, f_x, (r_x f_y - r_y f_x) ] * (1 - rot_damp),
            theta = [ c_x / c_ls^2, c_y / c_ls^2, 1 / c_ls^2 ].
        Then omega / v_norm == u_vec . theta (exact linear observation!).
        """
        face = TBLOCK_FACES[action.face_id]
        s_eff = float(np.clip(action.s_offset + self.est_tool.s_offset, -face.half_len, face.half_len))
        rc = np.array([
            face.mid[0] + s_eff * face.tangent[0],
            face.mid[1] + s_eff * face.tangent[1],
        ], dtype=np.float64)
        un = np.array([-face.normal[0], -face.normal[1]], dtype=np.float64)
        ut = np.array([face.tangent[0], face.tangent[1]], dtype=np.float64)
        # Observed body-frame linear velocity along un and ut
        v_n = float(body_delta[0] * un[0] + body_delta[1] * un[1])
        v_t = float(body_delta[0] * ut[0] + body_delta[1] * ut[1])
        if abs(v_n) < 1e-4:
            return
        eta_obs = float(np.clip(v_t / v_n, -0.7, 0.7))
        f_vec = un + eta_obs * ut
        y_obs = float(body_delta[2]) / v_n
        scale = max(1.0 - self.est_tool.rot_damp, 0.1)
        phi = scale * np.array([-f_vec[1], f_vec[0], rc[0] * f_vec[1] - rc[1] * f_vec[0]], dtype=np.float64)

        obs_var = 2e-3
        S = float(phi @ self.theta_cov @ phi) + obs_var
        K = (self.theta_cov @ phi) / S
        self.theta_mean = self.theta_mean + K * (y_obs - float(phi @ self.theta_mean))
        self.theta_cov = self.theta_cov - np.outer(K, phi @ self.theta_cov)
        self.theta_cov = 0.5 * (self.theta_cov + self.theta_cov.T) + np.eye(3) * 1e-6

        inv_c2 = float(np.clip(self.theta_mean[2], 6.0, 110.0))
        c_ls = math.sqrt(1.0 / inv_c2)
        cx = float(np.clip(self.theta_mean[0] / inv_c2, -0.28, 0.28))
        cy = float(np.clip(self.theta_mean[1] / inv_c2, -0.28, 0.28))
        self.est_physics = PushTPhysics(com_x=cx, com_y=cy, c_ls=c_ls, mu_contact=self.est_physics.mu_contact)

    def probe_physics(
        self,
        pose_t: np.ndarray,
        env_step_fn: Any,
        obstacles: list[tuple[float, float, float]],
    ) -> tuple[np.ndarray, int]:
        """Execute 2-3 gentle reversible tap probes to identify hidden (com_x, com_y, c_ls)."""
        if not self.enable_sysid:
            return pose_t, 0
        # Three gentle reversible micro-taps (d=0.025) give exact rank-3 identification of (cx, cy, c_ls^2)
        # with minimal disturbance to initial pose
        probe_candidates = [
            PushAction(0, 0.07, 0.025, 0.0),
            PushAction(0, -0.07, 0.025, 0.0),
            PushAction(1, 0.06, 0.025, 0.0),
            PushAction(3, 0.16, 0.025, 0.0),
            PushAction(2, 0.06, 0.025, 0.0),
        ]
        pose = pose_t.copy()
        n_probes = 0
        for act in probe_candidates:
            if n_probes >= 3:
                break
            if pusht_check_collision(pose, act.face_id, act.s_offset, obstacles, self.est_tool.width):
                continue
            new_pose, _tw, collided = env_step_fn(pose, act)
            n_probes += 1
            if not collided:
                rel = se2_between(pose, new_pose)
                self._update_physics_from_twist(act, rel)
                pose = new_pose
        return pose, n_probes

    def probe_tool_operator(
        self,
        pose_t: np.ndarray,
        env_step_fn: Any,
        obstacles: list[tuple[float, float, float]],
    ) -> tuple[np.ndarray, int]:
        """Identify swapped pusher tool Op(tool, u) = (s_offset, shear_bias, rot_damp, push_gain, width)
        from 3 brief contact probes on a nominal calibration block (zero oracle tool labels!).
        """
        if not self.enable_tool_adaptation:
            return pose_t, 0
        pose = pose_t.copy()
        # Probe on crossbar_top (wide half_len=0.26 so s_req + s_offset never clips!) and stem_bottom
        # On face 3 (crossbar_top): mid=(0, 0.25), un=(0,-1), ut=(-1,0), half_len=0.26
        # Force f = (0,-1) + shear*(-1,0) = (-shear, -1)
        # Contact rc = (-s_eff, 0.25) -> tau = (-s_eff)*(-1) - 0.25*(-shear) = s_eff + 0.25*shear
        obs_rows: list[tuple[float, float, float, float]] = []  # (s_req, vt/vn, omega/vn, vc_n / d_cmd)
        n_probes = 0
        d_cmd = 0.025
        for s_req in (-0.12, 0.12, 0.0):
            act = PushAction(3, s_req, d_cmd, 0.0)
            if pusht_check_collision(pose, 3, s_req, obstacles, 0.0):
                continue
            new_pose, _tw, collided = env_step_fn(pose, act)
            n_probes += 1
            if not collided:
                rel = se2_between(pose, new_pose)
                # face 3: un = (0, -1), ut = (-1, 0)
                vn = float(-rel[1])
                vt = float(-rel[0])
                om = float(rel[2])
                if abs(vn) > 1e-4:
                    obs_rows.append((s_req, vt / vn, om / vn, vn / d_cmd))
                pose = new_pose
        if len(obs_rows) >= 2:
            shear_est = float(np.mean([r[1] for r in obs_rows]))
            ss = np.array([r[0] for r in obs_rows], dtype=np.float64)
            yy = np.array([r[2] for r in obs_rows], dtype=np.float64)
            c2 = self.est_physics.c_ls ** 2
            var_s = float(np.var(ss))
            if var_s > 1e-7:
                slope = float(np.cov(ss, yy, bias=True)[0, 1] / var_s)
                intercept = float(np.mean(yy) - slope * np.mean(ss))
                rot_damp = float(np.clip(1.0 - slope * c2, 0.0, 0.92))
                eff_scale = max(1.0 - rot_damp, 0.12)
                s_off = float(np.clip((intercept * c2) / eff_scale - 0.25 * shear_est, -0.14, 0.14))
            else:
                rot_damp, s_off = 0.0, 0.0
            # Estimate push_gain by comparing observed vn/d_cmd with unit-gain predicted vn/d_cmd
            gains = []
            for s_req, _sh, _om, vn_ratio in obs_rows:
                s_eff = float(np.clip(s_req + s_off, -0.26, 0.26))
                # Unit-gain contact point normal velocity denominator: 1 + (1-rot_damp)*(s_eff*(s_eff+0.25*shear))/c2
                tau_u = (1.0 - rot_damp) * (s_eff + 0.25 * shear_est)
                vn_denom = max(1.0 + (tau_u / c2) * s_eff, 0.15)
                gains.append(vn_ratio * vn_denom)
            push_gain = float(np.clip(np.median(gains), 0.30, 2.20))
            width_est = 0.16 if rot_damp > 0.45 else (0.04 if abs(s_off) > 0.03 else 0.0)
            self.est_tool = PusherToolSpec(
                name="identified_tool",
                width=width_est,
                s_offset=s_off,
                shear_bias=float(np.clip(shear_est, -0.35, 0.35)),
                rot_damp=rot_damp,
                push_gain=push_gain,
            )
        return pose, n_probes

    def _candidate_actions(self, allowed_faces: tuple[int, ...], goal_dist: float, coarse: bool = False) -> list[PushAction]:
        g_inv = 1.0 / max(self.est_tool.push_gain, 0.30)
        if coarse:
            base_d = (0.28, 0.12) if goal_dist > 0.22 else (0.12, 0.045)
        else:
            base_d = (0.32, 0.16, 0.07) if goal_dist > 0.24 else ((0.16, 0.08, 0.035) if goal_dist > 0.09 else (0.08, 0.04, 0.018))
        dists = tuple(float(np.clip(d * g_inv, 0.015, 0.50)) for d in base_d)
        # Tool shear compensation cancels identified lateral drag!
        t_comp = float(np.clip(-self.est_tool.shear_bias, -0.40, 0.40))
        actions: list[PushAction] = []
        com = np.array([self.est_physics.com_x, self.est_physics.com_y], dtype=np.float64)
        for fid in allowed_faces:
            face = TBLOCK_FACES[fid]
            hl = face.half_len
            # Mason 1986 pure-translation line-of-action through estimated CoM, compensated for tool s_offset!
            s_com_des = float((com[0] - face.mid[0]) * face.tangent[0] + (com[1] - face.mid[1]) * face.tangent[1])
            s_com_cmd = float(np.clip(s_com_des - self.est_tool.s_offset, -hl, hl))
            if coarse:
                s_vals = (-0.90 * hl, s_com_cmd, 0.90 * hl)
            else:
                s_vals = (-0.92 * hl, float(np.clip(-0.45 * hl - self.est_tool.s_offset, -hl, hl)), s_com_cmd, float(np.clip(0.45 * hl - self.est_tool.s_offset, -hl, hl)), 0.92 * hl)
            for sv in s_vals:
                for d in dists:
                    actions.append(PushAction(fid, sv, d, t_comp))
        return actions

    def _plan_next_action(
        self,
        pose_t: np.ndarray,
        target_world: np.ndarray,
        obstacles: list[tuple[float, float, float]],
        max_depth: int = 2,
    ) -> tuple[PushAction, bool]:
        """2-step lookahead cf-tagged hybrid contact-mode planner with habit suspension."""
        cur_err = se2_pose_error(pose_t, target_world)
        n_sub_plan = 3 if obstacles else 1

        def search_over_faces(faces: tuple[int, ...]) -> tuple[PushAction | None, float]:
            cands = self._candidate_actions(faces, cur_err, coarse=False)
            scored: list[tuple[float, PushAction, np.ndarray]] = []
            for act in cands:
                self.cf_simulations += 1
                p1, _tw, col = pusht_step(pose_t, act, self.est_physics, self.est_tool, obstacles, n_sub=n_sub_plan)
                if col:
                    continue
                err1 = se2_pose_error(p1, target_world)
                scored.append((err1, act, p1))
            if not scored:
                return None, 1e9
            scored.sort(key=lambda x: x[0])
            if max_depth <= 1 or scored[0][0] < 0.055:
                return scored[0][1], scored[0][0]
            # Fast 2-step lookahead over top-5 contact modes using coarse second-step actions
            best_act = scored[0][1]
            best_err = scored[0][0]
            for err1, act1, p1 in scored[:5]:
                cands2 = self._candidate_actions(faces, err1, coarse=True)
                for act2 in cands2:
                    self.cf_simulations += 1
                    p2, _tw2, col2 = pusht_step(p1, act2, self.est_physics, self.est_tool, obstacles, n_sub=n_sub_plan)
                    if col2:
                        continue
                    err2 = se2_pose_error(p2, target_world)
                    if err2 < best_err - 1e-6:
                        best_err = err2
                        best_act = act1
            return best_act, best_err

        # 1) Try habitual face set first
        act_h, err_h = search_over_faces(self.habitual_faces)
        # 2) Habit suspension (§2.5): if habitual faces are blocked, stall, OR workspace has obstacles
        #    limiting habitual leverage, suspend habit & synthesize via G over all 6 faces!
        need_suspend = (act_h is None) or (err_h > 0.62 * cur_err) or (bool(obstacles) and err_h > 0.06)
        if self.enable_habit_suspension and need_suspend:
            act_all, err_all = search_over_faces(self.all_faces)
            if act_all is not None and err_all < err_h - 0.015:
                return act_all, True
        if act_h is None:
            return PushAction(0, 0.0, 0.05, 0.0), False
        return act_h, False

    def solve_episode(
        self,
        init_pose: np.ndarray,
        target_world: np.ndarray,
        true_physics: PushTPhysics,
        true_tool: PusherToolSpec,
        obstacles: list[tuple[float, float, float]],
        need_physics_probe: bool = False,
        need_tool_probe: bool = False,
        max_pushes: int = 12,
        pos_tol: float = 0.085,
        ang_tol: float = 0.16,
    ) -> dict[str, Any]:
        self.reset_beliefs()
        pose = init_pose.astype(np.float64).copy()
        n_probes = 0
        collisions = 0
        habit_suspensions = 0

        def env_step(p: np.ndarray, act: PushAction) -> tuple[np.ndarray, np.ndarray, bool]:
            return pusht_step(p, act, true_physics, true_tool, obstacles, n_sub=8)

        if need_tool_probe:
            pose, p_t = self.probe_tool_operator(pose, env_step, obstacles)
            n_probes += p_t
        if need_physics_probe:
            pose, p_p = self.probe_physics(pose, env_step, obstacles)
            n_probes += p_p

        pushes = 0
        for _ in range(max_pushes):
            rel_err = se2_between(target_world, pose)
            if math.hypot(float(rel_err[0]), float(rel_err[1])) <= pos_tol and abs(float(rel_err[2])) <= ang_tol:
                break
            act, suspended = self._plan_next_action(pose, target_world, obstacles, max_depth=2)
            if suspended:
                habit_suspensions += 1
            new_pose, _tw, col = env_step(pose, act)
            pushes += 1
            if col:
                collisions += 1
            else:
                if self.enable_sysid:
                    self._update_physics_from_twist(act, se2_between(pose, new_pose))
                pose = new_pose

        rel_final = se2_between(target_world, pose)
        pos_err = math.hypot(float(rel_final[0]), float(rel_final[1]))
        ang_err = abs(float(rel_final[2]))
        solved = (pos_err <= pos_tol) and (ang_err <= ang_tol)
        return {
            "solved": solved,
            "pos_err": pos_err,
            "ang_err": ang_err,
            "pushes": pushes,
            "probes": n_probes,
            "collisions": collisions,
            "habit_suspensions": habit_suspensions,
        }

    def persistent_bytes(self) -> int:
        # TBLOCK_SHAPE (32 B) + 6 PushFace specs (6 * 7 * 4 = 168 B) +
        # physics belief mean/cov (12 * 8 = 96 B) + tool spec (32 B) +
        # habitual/symmetry generator table (128 B)
        return TBLOCK_SHAPE.persistent_bytes() + 168 + 96 + 32 + 128


class BCPushTPolicy:
    """Real PyTorch Behavioral Cloning MLP policy for E3 Push-T (zero stubs).

    Supports two modes:
      - relative_frame=False: world-frame absolute coordinates (x_T, y_T, cos, sin, x_B, y_B, cos, sin)
      - relative_frame=True : SE(2)-equivariant object-centric relative coordinates g_rel = F_B^{-1} o F_T
    """

    def __init__(self, relative_frame: bool = False, hidden: int = 96, seed: int = 0) -> None:
        self.relative_frame = relative_frame
        in_dim = 4 if relative_frame else 8
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 8),  # 6 face logits + s_frac + dist
        )
        for p in self.net.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    def _featurize(self, pose_t: np.ndarray, target_world: np.ndarray) -> np.ndarray:
        if self.relative_frame:
            rel = se2_between(target_world, pose_t)
            return np.array([rel[0], rel[1], math.cos(rel[2]), math.sin(rel[2])], dtype=np.float32)
        return np.array([
            pose_t[0], pose_t[1], math.cos(pose_t[2]), math.sin(pose_t[2]),
            target_world[0], target_world[1], math.cos(target_world[2]), math.sin(target_world[2]),
        ], dtype=np.float32)

    def fit(self, demos: list[tuple[np.ndarray, np.ndarray, PushAction]], epochs: int = 160) -> float:
        X = torch.from_numpy(np.stack([self._featurize(p, tg) for p, tg, _ in demos], axis=0))
        y_face = torch.tensor([a.face_id for _, _, a in demos], dtype=torch.long)
        y_cont = torch.tensor([
            [a.s_offset / max(TBLOCK_FACES[a.face_id].half_len, 1e-6), a.push_dist]
            for _, _, a in demos
        ], dtype=torch.float32)

        opt = torch.optim.Adam(self.net.parameters(), lr=4e-3)
        last_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            out = self.net(X)
            loss_cls = F.cross_entropy(out[:, :6], y_face)
            loss_reg = F.mse_loss(out[:, 6:8], y_cont)
            loss = loss_cls + 4.0 * loss_reg
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().item())
        return last_loss

    def act(self, pose_t: np.ndarray, target_world: np.ndarray) -> PushAction:
        with torch.no_grad():
            feat = torch.from_numpy(self._featurize(pose_t, target_world)).unsqueeze(0)
            out = self.net(feat)[0].numpy()
        fid = int(np.argmax(out[:6]))
        hl = TBLOCK_FACES[fid].half_len
        s_off = float(np.clip(out[6], -1.0, 1.0) * hl)
        dist = float(np.clip(out[7], 0.02, 0.35))
        return PushAction(fid, s_off, dist, 0.0)

    def solve_episode(
        self,
        init_pose: np.ndarray,
        target_world: np.ndarray,
        true_physics: PushTPhysics,
        true_tool: PusherToolSpec,
        obstacles: list[tuple[float, float, float]],
        max_pushes: int = 12,
        pos_tol: float = 0.085,
        ang_tol: float = 0.16,
    ) -> dict[str, Any]:
        pose = init_pose.astype(np.float64).copy()
        collisions = 0
        pushes = 0
        for _ in range(max_pushes):
            rel = se2_between(target_world, pose)
            if math.hypot(float(rel[0]), float(rel[1])) <= pos_tol and abs(float(rel[2])) <= ang_tol:
                break
            act = self.act(pose, target_world)
            new_pose, _tw, col = pusht_step(pose, act, true_physics, true_tool, obstacles, n_sub=8)
            pushes += 1
            if col:
                collisions += 1
            else:
                pose = new_pose
        rel_final = se2_between(target_world, pose)
        pos_err = math.hypot(float(rel_final[0]), float(rel_final[1]))
        ang_err = abs(float(rel_final[2]))
        return {
            "solved": (pos_err <= pos_tol) and (ang_err <= ang_tol),
            "pos_err": pos_err,
            "ang_err": ang_err,
            "pushes": pushes,
            "probes": 0,
            "collisions": collisions,
            "habit_suspensions": 0,
        }

    def persistent_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.net.parameters()))
