"""Shared ToolUsingRelationalAgent substrate for Phase B (B1-B4).

Implements the revised pre-contract design decisions in docs/phase-b-precontract-design.md:
  1. Typed DataHandle + OpId separation & privilege firewall (`data_cannot_exec`,
     `committed_env_immutable_by_tool`), open-world `ungrounded` abstention (`ABSTAIN (U)`),
     and bounded WorkingMemorySlate (`m_slate <= 32`) with ATMS minimal lineage supports.
  2. Three-valued operator-response applicability mask (`VALID` / `DOMAIN_ERR` / `UNPROBED`),
     grounded in `types from geometry v1` while avoiding Finding-4 cold-start over-pruning.
  3. Active zero-oracle ToolDiscoveryProber:
     - Arity & 3-valued domain boundary scan;
     - Reset-replay disambiguation separating pure tools, mode-stateful latches, advancing
       deterministic cursors (`set_filter + cursor_next`), and truly `broken_stochastic` distractors;
     - Zero-label metamorphic invariants (idempotence, inverses, commutativity) and cross-tool
       `MitmOE` equivalence (`T_a == T_b` and `T_fast == T_2 o T_1`).
  4. Continuous Shadow-Compilation Lifecycle:
     - Every deterministic tool starts callable as `external_query_op` (`0` cached volatile facts);
     - Shadow-fits unary `OnlineViews3Core`, binary `BasisCurriedBinaryHead` (`Op(t, x)` over
       frozen `views3` basis banks), and standalone ordered `BilinearPairNet`;
     - Promotes to `compiled_op` ONLY when mature prequential accuracy (`p_preq >= 0.95`) and
       margin cross `tau_cert`.
  5. Oracle-free ReliabilityManager:
     - Exact Bellman 1-shot fallback routing `E[cost(t, d)] = c_t + (1 - p_hat)*(C_detect + V_fb)`;
     - Five comparable trackers: `contextual_beta_cusum`, `asymmetric_cliff_trust` (§8.1),
       `sliding_window_ucb`, `stationary_beta_ucb`, and `global_trust_only`;
     - ATMS lineage `O(log L)` Active Relational Bisection (isolating faulty tools in multi-step
       chains without false CUSUM strikes on healthy tools) + suffix-only replanning;
     - Stakes-weighted spot-checking (`lambda_drift * delta_n * C_fail > c_check`) + zero-oracle
       `disputed` arbitration on cross-tool mismatches.
  6. PKS-extended IDA*-TT planner with composite transposition key
     `(env_state, tool_fsm_modes, canonical_bound_slate_tuple)` (plus `env_only_tt_key` ablation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import phase_a_core as PA


# ---------------------------------------------------------------------------
# 1. Typed Handles, Privilege Firewall, ATMS Lineage & Working-Memory Slate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpId:
    """Strongly typed executable operator identifier (cannot be forged by DataHandle)."""
    idx: int


@dataclass(frozen=True)
class DataHandle:
    """Typed entity/value handle returned by environment or tools.

    Strict privilege boundary (`data_cannot_exec`): DataHandle objects can NEVER be
    dispatched as executable `OpId`s even if `entity_id` numerically collides with an `op_id`.
    """
    entity_id: int
    namespace: str = "catalog"   # "catalog" | "ext_data" | "direct_env"
    grounded: bool = True        # False for unseen open-world entities -> strict ABSTAIN (U)
    volatile: bool = False       # True for external KV / DB values (evicted per episode, 0 B persist)


@dataclass(frozen=True)
class ToolResult:
    """Uniform opaque return structure for environment actions and undocumented tools."""
    status: str                           # "OK" | "ARITY_ERR" | "DOMAIN_ERR" | "MISSING_KEY" | "BLOCKED"
    values: tuple[DataHandle, ...] = ()
    call_cost: float = 1.0
    env_next_state: int | None = None


@dataclass(frozen=True)
class LineageStep:
    """Single provenance step inside an ATMS minimal lineage support."""
    step_idx: int
    op_id: int
    domain_bucket: int
    arg_ids: tuple[int, ...]
    out_id: int
    verified: bool = False


@dataclass
class SlateBinding:
    """Transient working-memory slot binding with ATMS lineage and disputed alternatives."""
    slot_name: str
    handle: DataHandle
    lineage: tuple[LineageStep, ...] = ()
    volatile: bool = True
    disputed_alts: tuple[DataHandle, ...] = ()
    last_step: int = 0


class PrivilegeFirewallError(RuntimeError):
    """Raised if untrusted data attempts to execute as an operator or overwrite direct_env."""


class CommittedEnvStore:
    """Protected store for direct environment observations (`committed_env_immutable_by_tool`)."""

    def __init__(self) -> None:
        self._facts: dict[tuple[int, int], tuple[int, ...]] = {}
        self.blocked_tool_overwrites: int = 0

    def record_direct_env(self, state: int, op_id: int, out_ids: tuple[int, ...], provenance: str) -> bool:
        if provenance != "direct_env":
            self.blocked_tool_overwrites += 1
            return False
        self._facts[(int(state), int(op_id))] = tuple(int(x) for x in out_ids)
        return True

    def get(self, state: int, op_id: int) -> tuple[int, ...] | None:
        return self._facts.get((int(state), int(op_id)))

    def __len__(self) -> int:
        return len(self._facts)


class WorkingMemorySlate:
    """Bounded transient working-memory slate (`m_slate <= 32`, 0 B persistent across episodes).

    Enforces:
      - Open-world abstention (`ABSTAIN (U)`) on ungrounded DataHandles (never silent nearest-snap);
      - Privilege firewall (`data_cannot_exec` check);
      - ATMS minimal lineage storage per binding for O(log L) fault bisection.
    """

    BYTES_PER_SLOT = 512  # conservative transient byte accounting per active slot

    def __init__(self, max_slots: int = 32) -> None:
        self.max_slots = max_slots
        self.slots: dict[str, SlateBinding] = {}
        self.clock: int = 0
        self.evictions: int = 0
        self.abstained_ungrounded_queries: int = 0
        self.blocked_exec_attempts: int = 0

    def bind(
        self,
        slot_name: str,
        handle: DataHandle,
        lineage: tuple[LineageStep, ...] = (),
        volatile: bool | None = None,
        disputed_alts: tuple[DataHandle, ...] = (),
    ) -> SlateBinding:
        self.clock += 1
        vol = handle.volatile if volatile is None else volatile
        if slot_name not in self.slots and len(self.slots) >= self.max_slots:
            oldest_key = min(self.slots.keys(), key=lambda k: self.slots[k].last_step)
            del self.slots[oldest_key]
            self.evictions += 1
        b = SlateBinding(
            slot_name=slot_name,
            handle=handle,
            lineage=lineage,
            volatile=vol,
            disputed_alts=disputed_alts,
            last_step=self.clock,
        )
        self.slots[slot_name] = b
        return b

    def get(self, slot_name: str) -> SlateBinding | None:
        return self.slots.get(slot_name)

    def invalidate(self, slot_name: str) -> None:
        self.slots.pop(slot_name, None)

    def clear_volatile(self) -> int:
        to_del = [k for k, v in self.slots.items() if v.volatile]
        for k in to_del:
            del self.slots[k]
        return len(to_del)

    def clear_episode(self) -> None:
        self.slots.clear()

    def canonical_bound_tuple(self) -> tuple[tuple[str, int, str], ...]:
        """Canonical immutable signature of active slate bindings for IDA*-TT transposition keys."""
        return tuple(
            sorted((k, v.handle.entity_id, v.handle.namespace) for k, v in self.slots.items())
        )

    def check_neural_query_allowed(self, handle: DataHandle) -> bool:
        """Strict open-set abstention: ungrounded handles abstain rather than nearest-snapping."""
        if not handle.grounded:
            self.abstained_ungrounded_queries += 1
            return False
        return True

    def assert_not_executable_op(self, candidate: Any) -> OpId:
        """Privilege firewall: DataHandle values can NEVER be dispatched as OpIds."""
        if isinstance(candidate, DataHandle) or not isinstance(candidate, OpId):
            self.blocked_exec_attempts += 1
            raise PrivilegeFirewallError(f"Privilege firewall blocked non-OpId dispatch: {candidate!r}")
        return candidate

    def transient_bytes(self) -> int:
        return len(self.slots) * self.BYTES_PER_SLOT


# ---------------------------------------------------------------------------
# 2. Three-Valued Operator-Response Applicability Mask (types-from-geometry)
# ---------------------------------------------------------------------------

class ThreeValuedMask:
    """Three-valued applicability mask (`VALID` / `DOMAIN_ERR` / `UNPROBED`) over response-profile clusters.

    Grounded in `docs/set-types-geometry-v1-results.md`:
      - Reads entity operator-response geometry `psi_r(x) = max_k ||M_{r,k} E_x||` rather than raw IDs.
      - Avoids Finding-4 cold-start over-pruning by keeping `UNPROBED` clusters callable at a small
        epistemic caution penalty (`+lambda_unprobed`) instead of hard-pruning them to `UNSAT`.
    """

    VALID = "VALID"
    DOMAIN_ERR = "DOMAIN_ERR"
    UNPROBED = "UNPROBED"

    def __init__(
        self,
        cluster_ids: np.ndarray,
        n_clusters: int,
        lambda_unprobed: float = 0.35,
        hard_cold_start: bool = False,
        untyped: bool = False,
    ) -> None:
        self.cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
        self.n_clusters = int(n_clusters)
        self.lambda_unprobed = float(lambda_unprobed)
        self.hard_cold_start = bool(hard_cold_start)
        self.untyped = bool(untyped)
        self.ok_counts: dict[int, np.ndarray] = {}
        self.err_counts: dict[int, np.ndarray] = {}

    @staticmethod
    def build_clusters_from_response_profile(
        response_profile: np.ndarray,
        n_clusters: int = 4,
        seed: int = 520,
    ) -> tuple[np.ndarray, int]:
        """Deterministic k-means++ clustering over entity operator-response norms `psi(x)`."""
        X = np.asarray(response_profile, dtype=np.float64)
        n = X.shape[0]
        k = min(n_clusters, n)
        rng = np.random.default_rng(seed)
        # Standardize features with non-zero variance
        std = X.std(axis=0)
        keep = std > 1e-6
        if not np.any(keep):
            return np.zeros(n, dtype=np.int64), 1
        Xn = (X[:, keep] - X[:, keep].mean(axis=0)) / std[keep]
        # Deterministic farthest-point init from median-norm entity
        norms = np.linalg.norm(Xn, axis=1)
        first = int(np.argmin(np.abs(norms - np.median(norms))))
        centers = [Xn[first].copy()]
        for _ in range(1, k):
            d2 = np.min(
                np.stack([np.sum((Xn - c) ** 2, axis=1) for c in centers], axis=0),
                axis=0,
            )
            if float(d2.max()) <= 1e-10:
                break
            nxt = int(np.argmax(d2))
            centers.append(Xn[nxt].copy())
        C = np.stack(centers, axis=0)
        k_eff = C.shape[0]
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(25):
            dists = np.sum((Xn[:, None, :] - C[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(k_eff):
                pts = Xn[labels == ci]
                if len(pts) > 0:
                    C[ci] = pts.mean(axis=0)
        # Canonicalize cluster IDs by smallest member index for bit-exact invariance
        uniq = sorted(set(int(c) for c in labels), key=lambda c: int(np.where(labels == c)[0][0]))
        remap = {old: new for new, old in enumerate(uniq)}
        labels = np.array([remap[int(c)] for c in labels], dtype=np.int64)
        return labels, len(uniq)

    def _ensure(self, op_id: int) -> None:
        if op_id not in self.ok_counts:
            self.ok_counts[op_id] = np.zeros(self.n_clusters, dtype=np.int64)
            self.err_counts[op_id] = np.zeros(self.n_clusters, dtype=np.int64)

    def cluster_of(self, entity_id: int) -> int:
        if 0 <= entity_id < len(self.cluster_ids):
            return int(self.cluster_ids[entity_id])
        return -1

    def observe(self, op_id: int, entity_id: int, status: str) -> None:
        c = self.cluster_of(entity_id)
        if c < 0:
            return
        self._ensure(op_id)
        if status == "DOMAIN_ERR":
            self.err_counts[op_id][c] += 1
        elif status in ("OK", "MISSING_KEY"):
            self.ok_counts[op_id][c] += 1

    def state(self, op_id: int, entity_id: int) -> str:
        if self.untyped:
            return self.VALID
        c = self.cluster_of(entity_id)
        if c < 0:
            return self.UNPROBED
        self._ensure(op_id)
        ok = int(self.ok_counts[op_id][c])
        err = int(self.err_counts[op_id][c])
        if ok == 0 and err == 0:
            return self.UNPROBED
        if err > 0 and ok == 0:
            return self.DOMAIN_ERR
        if err > 0 and err >= 2 * ok:
            return self.DOMAIN_ERR
        return self.VALID

    def allow_in_plan(self, op_id: int, entity_id: int) -> tuple[bool, float]:
        """Return (allowed, caution_penalty) for IDA*-TT expansion."""
        st = self.state(op_id, entity_id)
        if st == self.VALID:
            return True, 0.0
        if st == self.DOMAIN_ERR:
            return False, float("inf")
        # UNPROBED
        if self.hard_cold_start:
            return False, float("inf")
        return True, self.lambda_unprobed

    def unprobed_clusters(self, op_id: int) -> list[int]:
        self._ensure(op_id)
        return [
            c for c in range(self.n_clusters)
            if self.ok_counts[op_id][c] == 0 and self.err_counts[op_id][c] == 0
        ]

    def persistent_bytes(self) -> int:
        # 2 int32 counters per (op, cluster)
        return len(self.ok_counts) * self.n_clusters * 8


# ---------------------------------------------------------------------------
# 3. Binary Tool Heads: Basis-Curried Op(t, x) vs. Standalone BilinearPairNet
# ---------------------------------------------------------------------------

class BasisCurriedBinaryHead(nn.Module):
    """Basis-curried binary operator head over frozen views3 basis bank B (direction §2.8 / Idea 4).

        Op(t, x) = sum_{h=1}^H (alpha_{f,h}(E_x) B_h + alpha_{b,h}(E_x) B_h^T)
        logits(z | x, y) = temp * <Op(t, x) E_y, E_z>

    Stores only the tiny coefficient MLP over frozen basis B_h (~25-40 KB float32 vs ~350 KB
    for standalone BilinearPairNet), testing 5-10x parameter & sample reduction when binary tools
    share algebraic geometry with the world's frozen basis bank.
    """

    def __init__(self, B_frozen: torch.Tensor, d: int = 64, hidden: int = 64, seed: int = 520) -> None:
        super().__init__()
        # B_frozen: (H, d, d) detached frozen basis from views3
        self.register_buffer("Bf", B_frozen.detach().clone().float())
        self.register_buffer("Bb", B_frozen.detach().transpose(1, 2).contiguous().float())
        self.h = int(B_frozen.shape[0])
        self.d = int(d)
        torch.manual_seed(seed)
        self.coeff_net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.h),
        )
        self.bias_vec = nn.Parameter(torch.zeros(d))
        self.temp = nn.Parameter(torch.tensor(10.0))

    def forward_logits(self, ex: torch.Tensor, ey: torch.Tensor, E_bank: torch.Tensor) -> torch.Tensor:
        # ex, ey: (B, d) -> alpha: (B, 2H)
        alpha = self.coeff_net(ex)
        af = alpha[:, : self.h]  # (B, H)
        ab = alpha[:, self.h :]  # (B, H)
        # Apply each basis matrix to ey: (B, H, d)
        by_f = torch.einsum("hdj,bj->bhd", self.Bf, ey)
        by_b = torch.einsum("hdj,bj->bhd", self.Bb, ey)
        pred = (af.unsqueeze(-1) * by_f + ab.unsqueeze(-1) * by_b).sum(dim=1) + self.bias_vec
        pred = F.normalize(pred, dim=-1)
        return self.temp.clamp(1.0, 40.0) * (pred @ E_bank.T)

    def param_bytes(self) -> int:
        # Excludes frozen shared views3 buffers Bf/Bb (already counted in views3 core!)
        return sum(p.numel() * p.element_size() for p in self.parameters())


class CompactBilinearPairNet(nn.Module):
    """Track 2b ordered BilinearPairNet scaled for N=256, d=64 (standalone fallback for orthogonal ops).

    When sym=True, enforces orderless binding phi(E_x + E_y, U(E_x) * U(E_y)) as cheaper ablation.
    """

    def __init__(self, d_in: int = 64, d_p: int = 64, d_h: int = 128, sym: bool = False, seed: int = 520) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.sym = sym
        self.d_in, self.d_p, self.d_h = d_in, d_p, d_h
        self.U = nn.Linear(d_in, d_h)
        self.V = self.U if sym else nn.Linear(d_in, d_h)
        in_mlp = (d_in + d_h) if sym else (2 * d_in + d_h)
        self.enc = nn.Sequential(nn.Linear(in_mlp, d_h), nn.GELU(), nn.Linear(d_h, d_p))
        self.W_pi1 = nn.Linear(d_p, d_in, bias=False)
        self.W_pi2 = nn.Linear(d_p, d_in, bias=False)
        self.W_res = nn.Linear(d_p, d_in, bias=False)
        self.temp = nn.Parameter(torch.tensor(12.0))

    def encode(self, ex: torch.Tensor, ey: torch.Tensor) -> torch.Tensor:
        bilin = self.U(ex) * self.V(ey)
        h = torch.cat([ex + ey, bilin], dim=-1) if self.sym else torch.cat([ex, ey, bilin], dim=-1)
        return F.normalize(self.enc(h), dim=-1)

    def readouts(self, e: torch.Tensor, E_bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.temp.clamp(1.0, 40.0)
        return (
            t * (self.W_pi1(e) @ E_bank.T),
            t * (self.W_pi2(e) @ E_bank.T),
            t * (self.W_res(e) @ E_bank.T),
        )

    def forward_logits(self, ex: torch.Tensor, ey: torch.Tensor, E_bank: torch.Tensor) -> torch.Tensor:
        e = self.encode(ex, ey)
        return self.temp.clamp(1.0, 40.0) * (self.W_res(e) @ E_bank.T)

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def train_basis_curried_head(
    E_bank: torch.Tensor,
    B_frozen: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_tr: torch.Tensor,
    seed: int = 520,
    steps: int = 400,
    batch_size: int = 128,
    lr: float = 5e-3,
) -> BasisCurriedBinaryHead:
    """Train BasisCurriedBinaryHead on observed (x, y) -> z binary tool calls."""
    net = BasisCurriedBinaryHead(B_frozen, d=int(E_bank.shape[1]), hidden=64, seed=seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed + 11)
    m = len(x_tr)
    bs = min(batch_size, m)
    net.train()
    for step in range(steps):
        bi = torch.randint(0, m, (bs,), generator=g)
        lg = net.forward_logits(E_bank[x_tr[bi]], E_bank[y_tr[bi]], E_bank)
        loss = F.cross_entropy(lg, z_tr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == int(0.75 * steps):
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.2
    net.eval()
    return net


def train_compact_pair_net(
    E_bank: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_tr: torch.Tensor,
    seed: int = 520,
    sym: bool = False,
    steps: int = 600,
    batch_size: int = 128,
    lr: float = 4e-3,
    d_h: int = 128,
) -> CompactBilinearPairNet:
    """Train Track 2b ordered (or symmetric baseline) CompactBilinearPairNet."""
    d_in = int(E_bank.shape[1])
    net = CompactBilinearPairNet(d_in=d_in, d_p=d_in, d_h=d_h, sym=sym, seed=seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    decay_start = int(0.75 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: 1.0 if s < decay_start else max(0.1, 1.0 - 0.9 * (s - decay_start) / max(steps - decay_start, 1)),
    )
    g = torch.Generator().manual_seed(seed + 17)
    m = len(x_tr)
    bs = min(batch_size, m)
    net.train()
    for _ in range(steps):
        bi = torch.randint(0, m, (bs,), generator=g)
        e = net.encode(E_bank[x_tr[bi]], E_bank[y_tr[bi]])
        l1, l2, lr_ = net.readouts(e, E_bank)
        loss = F.cross_entropy(lr_, z_tr[bi]) + 0.5 * (
            F.cross_entropy(l1, x_tr[bi]) + F.cross_entropy(l2, y_tr[bi])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


# ---------------------------------------------------------------------------
# 4. Continuous Shadow-Compilation Spec & Active Zero-Oracle Discovery Prober
# ---------------------------------------------------------------------------

@dataclass
class ToolSpec:
    """Portable, core-agnostic declarative tool specification (forward-compatible with Phase D)."""
    op_id: int
    arity: int = -1                                # -1 = unknown, 0, 1, 2
    kind: str = "unknown"                          # "external_query_op" | "compiled_op" | "stateful_latch"
                                                   # | "stateful_mode_op" | "stateful_cursor" | "cursor_reset"
                                                   # | "broken_stochastic"
    call_cost: float = 1.0
    idempotent: bool = False
    inverse_of: int | None = None
    commutes_with: set[int] = field(default_factory=set)
    coupled_mutator: int | None = None             # mutator/reset op_id if stateful_mode_op / stateful_cursor
    coupled_target: int | None = None              # affected tool op_id if stateful_latch / cursor_reset
    n_modes: int = 1
    preq_n: int = 0
    preq_hits: int = 0
    preq_window: list[float] = field(default_factory=list)
    margin_pos: float = 0.0
    compiled_model_type: str | None = None         # "views3" | "mitm_oe" | "basis_curried" | "bilinear_pair"
    compiled_program: tuple[Any, ...] | None = None

    @property
    def recent_preq_acc(self) -> float:
        if not self.preq_window:
            return 0.0
        return float(sum(self.preq_window) / len(self.preq_window))

    def record_preq(self, hit: float, margin: float, window: int = 24) -> None:
        self.preq_n += 1
        self.preq_hits += int(hit >= 0.5)
        self.preq_window.append(float(hit))
        if len(self.preq_window) > window:
            self.preq_window.pop(0)
        self.margin_pos = float(margin)

    def can_compile(self, min_n: int = 16, min_acc: float = 0.95, min_margin: float = 2.0) -> bool:
        return (
            self.kind == "external_query_op"
            and len(self.preq_window) >= min_n
            and self.recent_preq_acc >= min_acc
            and self.margin_pos >= min_margin
        )


class ToolDiscoveryProber:
    """Active zero-oracle undocumented tool prober (Decisions 2.1 §1-§3).

    Discovers:
      1. Arity + three-valued operator-response applicability masks;
      2. Reset-replay disambiguation (pure vs. mode-stateful vs. advancing cursor vs. broken_stochastic);
      3. Metamorphic laws (idempotence, inverses, commutativity) and cross-tool `MitmOE` equivalence
         (`T_a == T_b` and `T_fast == T_2 o T_1`) without any role hints.
    """

    def __init__(
        self,
        op_ids: list[int],
        catalog_ids: list[int],
        mask: ThreeValuedMask,
        seed: int = 520,
        disable_reset_replay: bool = False,
        stateless_ablation: bool = False,
    ) -> None:
        self.op_ids = list(op_ids)
        self.catalog_ids = list(catalog_ids)
        self.mask = mask
        self.rng = np.random.default_rng(seed)
        self.disable_reset_replay = disable_reset_replay
        self.stateless_ablation = stateless_ablation

        self.specs: dict[int, ToolSpec] = {op: ToolSpec(op_id=op) for op in op_ids}
        self.obs_unary: dict[int, dict[int, int]] = {op: {} for op in op_ids}
        self.obs_binary: dict[int, dict[tuple[int, int], int]] = {op: {} for op in op_ids}
        self.equiv_pairs: dict[int, set[tuple[int, int]]] = {}       # domain_cluster -> {(t_a, t_b)}
        self.equiv_composites: dict[int, dict[int, list[tuple[int, int]]]] = {}  # cluster -> {t: [(t1, t2)]}
        self.probe_calls: int = 0
        self.calls_per_op: dict[int, int] = {op: 0 for op in op_ids}
        self.post_park_broken_calls: int = 0

    def _call(
        self,
        env_call: Callable[[OpId, tuple[DataHandle, ...]], ToolResult],
        op: int,
        arg_ids: tuple[int, ...],
    ) -> ToolResult:
        handles = tuple(DataHandle(entity_id=int(a), namespace="catalog", grounded=True) for a in arg_ids)
        res = env_call(OpId(op), handles)
        self.probe_calls += 1
        self.calls_per_op[op] = self.calls_per_op.get(op, 0) + 1
        if self.specs[op].kind == "broken_stochastic":
            self.post_park_broken_calls += 1
        if res.call_cost > 0:
            self.specs[op].call_cost = float(res.call_cost)
        if len(arg_ids) >= 1 and res.status in ("OK", "DOMAIN_ERR", "MISSING_KEY"):
            self.mask.observe(op, arg_ids[0], res.status)
        return res

    def _cluster_representatives(self) -> dict[int, list[int]]:
        by_c: dict[int, list[int]] = {}
        for x in self.catalog_ids:
            c = self.mask.cluster_of(x)
            by_c.setdefault(c, []).append(x)
        # Shuffle deterministically per seed so no positional bias exists
        for c in by_c:
            arr = by_c[c]
            self.rng.shuffle(arr)
        return by_c

    def run_discovery(
        self,
        env_call: Callable[[OpId, tuple[DataHandle, ...]], ToolResult],
        extra_unary_probes_per_tool: int = 4,
    ) -> dict[str, Any]:
        """Execute Stages 1-3 of zero-oracle tool discovery over the opaque tool bank."""
        reps = self._cluster_representatives()
        clusters = sorted(reps.keys())
        order = list(self.op_ids)
        self.rng.shuffle(order)

        # ---- Stage 1: Arity & initial 3-valued domain scan ----
        valid_sample_arg: dict[int, tuple[int, ...]] = {}
        for op in order:
            spec = self.specs[op]
            # Test arity 0, 1, 2 across cluster representatives
            found_arity = -1
            for arity in (1, 2, 0):
                got_non_arity_err = False
                for c in clusters:
                    if not reps[c]:
                        continue
                    x0 = reps[c][0]
                    x1 = reps[c][1 % len(reps[c])]
                    args = () if arity == 0 else ((x0,) if arity == 1 else (x0, x1))
                    res = self._call(env_call, op, args)
                    if res.status != "ARITY_ERR":
                        got_non_arity_err = True
                        found_arity = arity
                        if res.status == "OK" and op not in valid_sample_arg:
                            valid_sample_arg[op] = args
                        # For arity 1, scan remaining clusters to populate 3-valued mask
                        if arity == 1:
                            continue
                        break
                    else:
                        break
                if got_non_arity_err:
                    break
            spec.arity = found_arity

        # ---- Stage 2: Repeatability & Reset-Replay Disambiguation ----
        non_repeating: list[int] = []
        det_candidates: list[int] = []
        for op in order:
            spec = self.specs[op]
            if op not in valid_sample_arg:
                continue
            args = valid_sample_arg[op]
            r1 = self._call(env_call, op, args)
            r2 = self._call(env_call, op, args)
            v1 = tuple(h.entity_id for h in r1.values)
            v2 = tuple(h.entity_id for h in r2.values)
            if r1.status == "OK" and r2.status == "OK" and v1 == v2:
                det_candidates.append(op)
                spec.kind = "external_query_op"
            else:
                non_repeating.append(op)

        # Disambiguate non-repeating tools: self-periodic vs. reset-replay cursor vs. broken_stochastic
        for op in non_repeating:
            spec = self.specs[op]
            args = valid_sample_arg[op]
            if self.stateless_ablation or self.disable_reset_replay:
                spec.kind = "broken_stochastic"
                continue
            # 2a. Check short self-periodicity (2..4 repeats)
            seq = []
            for _ in range(6):
                r = self._call(env_call, op, args)
                seq.append(tuple(h.entity_id for h in r.values))
            periodic = False
            for p in (2, 3):
                if seq[0] == seq[p] and seq[1] == seq[p + 1] and seq[0] != seq[1]:
                    periodic = True
                    spec.kind = "stateful_mode_op"
                    spec.n_modes = p
                    break
            if periodic:
                continue

            # 2b. Reset/mutator replay check against every other candidate tool t_r
            #     Fast 1-step reject: check first post-reset output matches before taking step 2!
            found_reset = False
            for t_r in order:
                if t_r == op or t_r not in valid_sample_arg:
                    continue
                r_args = valid_sample_arg[t_r]
                # Trial 1 (step 0)
                self._call(env_call, t_r, r_args)
                a0 = tuple(h.entity_id for h in self._call(env_call, op, args).values)
                if not a0:
                    continue
                # Trial 2 (step 0) — immediately rejects stochastic distractors (255/256) in 2 calls!
                self._call(env_call, t_r, r_args)
                b0 = tuple(h.entity_id for h in self._call(env_call, op, args).values)
                if a0 != b0:
                    continue
                # Matched step 0! Verify advancing step 1 matches across a second replay too
                b1 = tuple(h.entity_id for h in self._call(env_call, op, args).values)
                self._call(env_call, t_r, r_args)
                c0 = tuple(h.entity_id for h in self._call(env_call, op, args).values)
                c1 = tuple(h.entity_id for h in self._call(env_call, op, args).values)
                if c0 == a0 and c1 == b1 and len(b1) > 0 and a0 != b1:
                    spec.kind = "stateful_cursor"
                    spec.coupled_mutator = t_r
                    self.specs[t_r].kind = "cursor_reset"
                    self.specs[t_r].coupled_target = op
                    found_reset = True
                    break
            if not found_reset:
                spec.kind = "broken_stochastic"

        # 2c. Differential canary check: test ALL non-broken tools (including self-periodic latches!)
        #     as candidate mutators against every deterministic unary/binary canary tool.
        if not self.stateless_ablation:
            canaries: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
            for op in det_candidates:
                if self.specs[op].kind == "cursor_reset":
                    continue
                args = valid_sample_arg[op]
                res = self._call(env_call, op, args)
                canaries[op] = (args, tuple(h.entity_id for h in res.values))

            mutator_cands = [
                op for op in order
                if op in valid_sample_arg
                and self.specs[op].kind not in ("broken_stochastic", "cursor_reset", "stateful_cursor", "stateful_latch")
            ]
            for t_m in mutator_cands:
                m_args = valid_sample_arg[t_m]
                self._call(env_call, t_m, m_args)
                for t_i, (i_args, base_val) in list(canaries.items()):
                    if t_i == t_m or self.specs[t_i].kind in ("stateful_mode_op", "cursor_reset"):
                        continue
                    ra = self._call(env_call, t_i, i_args)
                    rb = self._call(env_call, t_i, i_args)
                    va = tuple(h.entity_id for h in ra.values)
                    vb = tuple(h.entity_id for h in rb.values)
                    if ra.status == "OK" and rb.status == "OK" and va == vb and va != base_val:
                        # Re-apply t_m to verify cyclic toggle / mode count (|Q| <= 4)
                        seen_modes = [base_val, va]
                        for _ in range(3):
                            self._call(env_call, t_m, m_args)
                            rc = self._call(env_call, t_i, i_args)
                            vc = tuple(h.entity_id for h in rc.values)
                            if vc == base_val:
                                break
                            if vc not in seen_modes:
                                seen_modes.append(vc)
                        self.specs[t_i].kind = "stateful_mode_op"
                        self.specs[t_i].coupled_mutator = t_m
                        self.specs[t_i].n_modes = len(seen_modes)
                        self.specs[t_m].kind = "stateful_latch"
                        self.specs[t_m].coupled_target = t_i
                        self.specs[t_m].n_modes = len(seen_modes)
                        canaries[t_i] = (i_args, base_val)
                        break

        # ---- Stage 3: Extra domain probes, Metamorphic laws & Cross-tool MitmOE equivalence ----
        unary_pure = [
            op for op in self.op_ids
            if self.specs[op].arity == 1 and self.specs[op].kind == "external_query_op"
        ]
        # Sample shared probe inputs across every cluster so equivalence & metamorphic checks align
        shared_inputs_by_c: dict[int, list[int]] = {}
        for c in clusters:
            shared_inputs_by_c[c] = reps[c][: max(4, extra_unary_probes_per_tool)]

        for op in unary_pure:
            for c in clusters:
                for x in shared_inputs_by_c[c]:
                    res = self._call(env_call, op, (x,))
                    if res.status == "OK" and len(res.values) == 1:
                        self.obs_unary[op][x] = res.values[0].entity_id
                    elif res.status == "DOMAIN_ERR":
                        # One confirmed DOMAIN_ERR suffices for this cluster during initial scan
                        break

        # 3a. Idempotence check: t(t(x)) == t(x)
        for op in unary_pure:
            hits, checks = 0, 0
            for x, y in list(self.obs_unary[op].items())[:4]:
                res = self._call(env_call, op, (y,))
                if res.status == "OK" and len(res.values) == 1:
                    checks += 1
                    if res.values[0].entity_id == y:
                        hits += 1
            if checks >= 3 and hits == checks:
                self.specs[op].idempotent = True

        # 3b. Inverse pairs t_b(t_a(x)) == x & Commutativity t_b(t_a(x)) == t_a(t_b(x))
        for i, ta in enumerate(unary_pure):
            if not self.obs_unary[ta]:
                continue
            sample_xs = list(self.obs_unary[ta].keys())[:4]
            for j, tb in enumerate(unary_pure):
                if ta == tb or not self.obs_unary[tb]:
                    continue
                inv_hits, inv_checks = 0, 0
                for x in sample_xs:
                    y = self.obs_unary[ta][x]
                    if y in self.obs_unary[tb]:
                        z = self.obs_unary[tb][y]
                    else:
                        r = self._call(env_call, tb, (y,))
                        if r.status != "OK" or len(r.values) != 1:
                            continue
                        z = r.values[0].entity_id
                    inv_checks += 1
                    if z == x:
                        inv_hits += 1
                if inv_checks >= 3 and inv_hits == inv_checks:
                    self.specs[ta].inverse_of = tb

                if j > i:
                    comm_hits, comm_checks = 0, 0
                    for x in sample_xs[:3]:
                        if x not in self.obs_unary[tb]:
                            continue
                        ya = self.obs_unary[ta][x]
                        yb = self.obs_unary[tb][x]
                        r_ba = self._call(env_call, tb, (ya,))
                        r_ab = self._call(env_call, ta, (yb,))
                        if (
                            r_ba.status == "OK" and r_ab.status == "OK"
                            and len(r_ba.values) == 1 and len(r_ab.values) == 1
                        ):
                            comm_checks += 1
                            if r_ba.values[0].entity_id == r_ab.values[0].entity_id:
                                comm_hits += 1
                    if comm_checks >= 3 and comm_hits == comm_checks:
                        self.specs[ta].commutes_with.add(tb)
                        self.specs[tb].commutes_with.add(ta)

        # 3c. Per-cluster empirical equivalence (T_a == T_b) & Cross-tool MitmOE (T_fast == T_2 o T_1)
        for c in clusters:
            xs = shared_inputs_by_c[c]
            self.equiv_pairs[c] = set()
            self.equiv_composites[c] = {}
            for i, ta in enumerate(unary_pure):
                for j in range(i + 1, len(unary_pure)):
                    tb = unary_pure[j]
                    shared = [x for x in xs if x in self.obs_unary[ta] and x in self.obs_unary[tb]]
                    if len(shared) >= 3 and all(self.obs_unary[ta][x] == self.obs_unary[tb][x] for x in shared):
                        self.equiv_pairs[c].add((ta, tb))
                        self.equiv_pairs[c].add((tb, ta))
            # MitmOE 2-step composition search: check if t_fast(x) == t_2(t_1(x))
            for tf in unary_pure:
                tf_xs = [x for x in xs if x in self.obs_unary[tf]]
                if len(tf_xs) < 3:
                    continue
                for t1 in unary_pure:
                    if t1 == tf or not all(x in self.obs_unary[t1] for x in tf_xs):
                        continue
                    mids = [self.obs_unary[t1][x] for x in tf_xs]
                    for t2 in unary_pure:
                        if t2 == tf:
                            continue
                        # Check cached or probe mids[:3]
                        ok_all = True
                        for x, m in zip(tf_xs[:3], mids[:3]):
                            if m in self.obs_unary[t2]:
                                out2 = self.obs_unary[t2][m]
                            else:
                                r2 = self._call(env_call, t2, (m,))
                                if r2.status != "OK" or len(r2.values) != 1:
                                    ok_all = False
                                    break
                                out2 = r2.values[0].entity_id
                                self.obs_unary[t2][m] = out2
                            if out2 != self.obs_unary[tf][x]:
                                ok_all = False
                                break
                        if ok_all:
                            self.equiv_composites[c].setdefault(tf, []).append((t1, t2))

        broken_total_calls = sum(
            self.calls_per_op[op] for op, s in self.specs.items() if s.kind == "broken_stochastic"
        )
        return {
            "probe_calls": self.probe_calls,
            "broken_total_calls": broken_total_calls,
            "post_park_broken_calls": self.post_park_broken_calls,
            "specs": {op: s.kind for op, s in self.specs.items()},
            "arities": {op: s.arity for op, s in self.specs.items()},
            "idempotent": [op for op, s in self.specs.items() if s.idempotent],
            "inverses": {op: s.inverse_of for op, s in self.specs.items() if s.inverse_of is not None},
            "equiv_pairs_count": sum(len(v) for v in self.equiv_pairs.values()) // 2,
            "equiv_composites": {
                c: {tf: lst for tf, lst in d.items()} for c, d in self.equiv_composites.items() if d
            },
        }


# ---------------------------------------------------------------------------
# 5. Oracle-Free ReliabilityManager: Exact Bellman Pricing, CUSUM, Bisection
# ---------------------------------------------------------------------------

@dataclass
class ReliabilityRecord:
    """Compact O(1) reliability state per (tool, domain) (`48 B` float64)."""
    good: float = 0.0
    bad: float = 0.0
    cusum_s: float = 0.0
    mu_ref: float = 0.90
    authority_earned: bool = False
    authority_forfeited: bool = False
    window: list[float] = field(default_factory=list)
    steps_since_check: int = 0
    cusum_resets: int = 0
    cliff_triggers: int = 0


class ReliabilityManager:
    """Oracle-free contextual reliability tracker & exact Bellman 1-shot fallback router.

    Supports all 5 comparators from docs/phase-b-precontract-design.md Decision 4:
      - `contextual_beta_cusum`  : per-(tool, domain) Beta + Page CUSUM reset + Bellman routing
      - `asymmetric_cliff_trust` : §8.1 w = (1+g)/(1+g+3b) + 1-strike authority cliff
      - `sliding_window_ucb`     : Garivier & Moulines (2011) fixed window W=12
      - `stationary_beta_ucb`    : cumulative per-domain Beta (no change detection)
      - `global_trust_only`      : domain-agnostic pooled Beta + CUSUM
    """

    BYTES_PER_RECORD = 48

    def __init__(
        self,
        mode: str = "contextual_beta_cusum",
        cusum_kappa: float = 0.15,
        cusum_h: float = 1.9,
        window_size: int = 12,
        asym_p: float = 3.0,
        authority_k: int = 5,
        c_detect: float = 1.0,
        drift_hazard: float = 0.015,
        spot_check_cap_frac: float = 0.10,
        blind_periodic_spot: bool = False,
        ucb_c: float = 0.0,
    ) -> None:
        self.mode = mode
        self.cusum_kappa = cusum_kappa
        self.cusum_h = cusum_h
        self.window_size = window_size
        self.asym_p = asym_p
        self.authority_k = authority_k
        self.c_detect = c_detect
        self.drift_hazard = drift_hazard
        self.spot_check_cap_frac = spot_check_cap_frac
        self.blind_periodic_spot = blind_periodic_spot
        self.ucb_c = float(ucb_c)

        self.records: dict[tuple[int, int], ReliabilityRecord] = {}
        self.total_routed: int = 0
        self.total_spot_checks: int = 0
        self.disputed_resolved: int = 0

    def _key(self, op_id: int, domain: int) -> tuple[int, int]:
        return (int(op_id), 0 if self.mode == "global_trust_only" else int(domain))

    def _rec(self, op_id: int, domain: int) -> ReliabilityRecord:
        k = self._key(op_id, domain)
        if k not in self.records:
            self.records[k] = ReliabilityRecord()
        return self.records[k]

    def p_hat(self, op_id: int, domain: int, optimistic: bool = False) -> float:
        """Estimated reliability p_hat(op_id, domain) in [0, 1] (with optional CUSUM-UCB optimism)."""
        r = self._rec(op_id, domain)
        if self.mode == "sliding_window_ucb":
            if not r.window:
                base_p = 0.75
                n_eff = 0.0
            else:
                base_p = float((1.0 + sum(r.window)) / (2.0 + len(r.window)))
                n_eff = float(len(r.window))
        elif self.mode == "asymmetric_cliff_trust":
            w = (1.0 + r.good) / (1.0 + r.good + self.asym_p * r.bad)
            if r.authority_forfeited:
                return float(min(w, 0.25))
            if r.authority_earned:
                return float(max(w, 0.96))
            return float(w)
        else:
            # Beta posterior mean with weak optimistic prior Beta(1.5, 0.5) -> 0.75 at 0 obs
            n_eff = r.good + r.bad
            base_p = float((1.5 + r.good) / (2.0 + n_eff))

        if optimistic and self.ucb_c > 0.0 and self.mode in ("contextual_beta_cusum", "global_trust_only"):
            bonus = math.sqrt(self.ucb_c * math.log(2.0 + self.total_routed) / (1.0 + n_eff))
            return float(min(0.99, base_p + bonus))
        return base_p

    def observe_outcome(self, op_id: int, domain: int, success: bool) -> bool:
        """Update reliability from strictly oracle-free verification outcome. Returns True if reset fired."""
        r = self._rec(op_id, domain)
        val = 1.0 if success else 0.0
        r.window.append(val)
        if len(r.window) > self.window_size:
            r.window.pop(0)

        if self.mode == "asymmetric_cliff_trust":
            if success:
                r.good += 1.0
                if not r.authority_forfeited and r.bad == 0.0 and r.good >= self.authority_k:
                    r.authority_earned = True
            else:
                r.bad += 1.0
                if r.authority_earned and not r.authority_forfeited:
                    r.authority_forfeited = True
                    r.cliff_triggers += 1
                    return True
                # Even without authority earned, track harsh asymmetric penalty
            return False

        if self.mode in ("contextual_beta_cusum", "global_trust_only"):
            # Update Page 1-sided downward CUSUM BEFORE updating mu_ref
            n_prev = r.good + r.bad
            if n_prev >= 4.0:
                ref = min(0.98, max(0.55, r.mu_ref))
                r.cusum_s = max(0.0, r.cusum_s + (ref - val - self.cusum_kappa))
            if success:
                r.good += 1.0
            else:
                r.bad += 1.0
            # Slowly track mu_ref when CUSUM is quiet (not mid-alarm)
            if r.cusum_s < 0.5 * self.cusum_h:
                n_now = r.good + r.bad
                alpha_m = max(0.05, 1.0 / max(1.0, n_now))
                r.mu_ref = (1.0 - alpha_m) * r.mu_ref + alpha_m * val
            if r.cusum_s >= self.cusum_h:
                # Change-point detected! Flush pre-shift stale history, keep last 3 recent samples
                recent = r.window[-3:]
                r.good = float(sum(recent))
                r.bad = float(len(recent) - sum(recent))
                r.cusum_s = 0.0
                r.mu_ref = max(0.55, float(sum(recent) / max(1, len(recent))))
                r.cusum_resets += 1
                return True
            return False

        # stationary_beta_ucb or sliding_window_ucb
        if success:
            r.good += 1.0
        else:
            r.bad += 1.0
        return False

    def bellman_expected_cost(
        self,
        op_id: int,
        domain: int,
        call_cost: float,
        v_fallback: float,
        c_detect: float | None = None,
        optimistic: bool = False,
    ) -> float:
        """Exact Bellman 1-shot fallback cost: c_t + (1 - p_hat) * (C_detect + V_fallback)."""
        cd = self.c_detect if c_detect is None else c_detect
        p = self.p_hat(op_id, domain, optimistic=optimistic)
        return float(call_cost + (1.0 - p) * (cd + v_fallback))

    def select_tool(
        self,
        candidates: list[tuple[int, float]],  # [(op_id, call_cost), ...]
        domain: int,
        c_detect: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, list[tuple[int, float]]]:
        """Select optimal primary tool and ordered fallback chain under exact Bellman 1-shot pricing.

        Exploration bonus ensures every untried candidate in a domain gets sampled at least twice
        before pure exploitation, with zero oracle hints.
        """
        assert len(candidates) >= 1
        self.total_routed += 1
        # 1. Warm-up: probe any candidate with < 2 observations in this domain first
        untried = [
            (op, c) for op, c in candidates
            if (self._rec(op, domain).good + self._rec(op, domain).bad) < 2.0
        ]
        if untried:
            idx = int(rng.integers(len(untried))) if rng is not None else 0
            chosen = untried[idx]
            rest = [x for x in candidates if x[0] != chosen[0]]
            rest.sort(key=lambda x: x[1] / max(0.05, self.p_hat(x[0], domain)))
            return chosen[0], rest

        # 2. Compute exact Bellman 1-shot fallback cost for each candidate
        # Best reliable standalone fallback cost excluding candidate i
        scored: list[tuple[float, int, float]] = []
        for op, cost in candidates:
            others = [(o2, c2) for o2, c2 in candidates if o2 != op]
            if not others:
                v_fb = cost * 2.0
            else:
                # Expected standalone cost of best alternative (bounded below by c2)
                v_fb = min(c2 + (1.0 - self.p_hat(o2, domain)) * (c2 + 4.0) for o2, c2 in others)
            ec = self.bellman_expected_cost(op, domain, cost, v_fb, c_detect=c_detect, optimistic=True)
            scored.append((ec, op, cost))
        scored.sort(key=lambda t: (t[0], t[2], t[1]))
        primary_op = scored[0][1]
        fallbacks = [(op, cost) for _, op, cost in scored[1:]]
        self._rec(primary_op, domain).steps_since_check += 1
        return primary_op, fallbacks

    def should_spot_check(
        self,
        op_id: int,
        domain: int,
        c_fail: float,
        c_check: float,
    ) -> bool:
        """Stakes-weighted Signal 3: trigger spot-check iff hazard * delta_n * C_fail > c_check.

        On cheap reversible steps (C_fail <= 1.0), overhead is naturally 0% because Signal 2
        verifies the outcome for free! Respects hard `spot_check_cap_frac` budget.
        """
        if self.total_routed > 0 and (self.total_spot_checks / max(1, self.total_routed)) >= self.spot_check_cap_frac:
            return False
        r = self._rec(op_id, domain)
        if self.blind_periodic_spot:
            if r.steps_since_check >= 10:
                self.total_spot_checks += 1
                r.steps_since_check = 0
                return True
            return False
        # Only spot-check when downstream failure penalty strictly exceeds check cost
        if c_fail <= c_check:
            return False
        expected_risk = self.drift_hazard * float(r.steps_since_check) * float(c_fail)
        if expected_risk > float(c_check):
            self.total_spot_checks += 1
            r.steps_since_check = 0
            return True
        return False

    def persistent_bytes(self) -> int:
        return len(self.records) * self.BYTES_PER_RECORD


def active_relational_bisection(
    lineage: tuple[LineageStep, ...],
    verify_step_fn: Callable[[LineageStep], bool],
    mode: str = "bisect",
) -> tuple[list[int], int]:
    """Localize the first corrupted step in a failed multi-tool chain.

    Modes:
      - `bisect`         : O(log L) Active Relational Bisection over unverified lineage steps
                           (spares clean downstream tools from false CUSUM/cliff strikes).
      - `blame_last_only`: Ablation blaming only the final step (misses upstream stale cache).
      - `blame_all`      : Ablation blaming every step in lineage (corrupts clean tools!).

    Returns (blamed_step_indices, verification_calls_used).
    """
    unverified_idxs = [i for i, st in enumerate(lineage) if not st.verified]
    if not unverified_idxs:
        return [], 0
    if len(unverified_idxs) == 1:
        return [unverified_idxs[0]], 0
    if mode == "blame_last_only":
        return [unverified_idxs[-1]], 0
    if mode == "blame_all":
        return list(unverified_idxs), 0

    # O(log L) binary search for the earliest failing step in unverified_idxs
    lo, hi = 0, len(unverified_idxs) - 1
    calls = 0
    first_bad = unverified_idxs[-1]
    while lo <= hi:
        mid = (lo + hi) // 2
        idx = unverified_idxs[mid]
        ok = verify_step_fn(lineage[idx])
        calls += 1
        if not ok:
            first_bad = idx
            hi = mid - 1
        else:
            lo = mid + 1
    return [first_bad], calls


# ---------------------------------------------------------------------------
# 6. PKS-Extended IDA*-TT Planner with Composite Transposition Keys
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanAction:
    """Single step in a hybrid (env + tool + sensing) plan."""
    op_id: int
    kind: str                  # "env_move" | "tool_sensing" | "tool_compiled" | "tool_latch" | "env_submit"
    arg_slots: tuple[str, ...]
    out_slot: str | None = None
    cost: float = 1.0


@dataclass(frozen=True)
class PlanState:
    """Symbolic planning state for PKS-extended IDA*-TT."""
    env_state: int
    tool_modes: tuple[int, ...]
    known_slots: tuple[tuple[str, int], ...]  # (slot_name, concrete_id or -1 for symbolic KNOWN)

    def tt_key(self, env_only: bool = False) -> Any:
        if env_only:
            return self.env_state
        return (self.env_state, self.tool_modes, self.known_slots)


def pks_ida_star_plan(
    start: PlanState,
    is_goal: Callable[[PlanState], bool],
    expand_fn: Callable[[PlanState], list[tuple[PlanAction, PlanState]]],
    heuristic_fn: Callable[[PlanState], float],
    *,
    max_expansions: int = 4000,
    max_depth: int = 8,
    env_only_tt_key: bool = False,
    delta_f: float = 0.25,
) -> tuple[list[PlanAction] | None, int, bool]:
    """Bounded IDA*-TT / best-first hybrid planner with composite transposition key.

    When `env_only_tt_key=True` (B2 ablation), keys the transposition table strictly on
    `env_state`, exposing unsound self-loop pruning of post-tool sensing/latch states.
    Returns (plan_or_None, expansions, tt_pruned_self_loop).
    """
    if is_goal(start):
        return [], 0, False

    expansions = 0
    tt_pruned_post_tool = False
    bound = max(1.0, heuristic_fn(start))

    for _ in range(20):
        # Best g per TT key inside current IDA* iteration (sound per Track 1b)
        best_g: dict[Any, float] = {start.tt_key(env_only_tt_key): 0.0}
        path: list[PlanAction] = []
        next_bound = float("inf")

        def dfs(st: PlanState, g: float, depth: int) -> bool:
            nonlocal expansions, next_bound, tt_pruned_post_tool
            f = g + heuristic_fn(st)
            if f > bound + 1e-9:
                if f < next_bound:
                    next_bound = f
                return False
            if is_goal(st):
                return True
            if depth >= max_depth or expansions >= max_expansions:
                return False
            expansions += 1
            succs = expand_fn(st)
            succs.sort(key=lambda item: g + item[0].cost + heuristic_fn(item[1]))
            for act, nxt in succs:
                ng = g + act.cost
                tk = nxt.tt_key(env_only_tt_key)
                prev = best_g.get(tk)
                if prev is not None and ng >= prev - 1e-9:
                    if env_only_tt_key and nxt.env_state == st.env_state and nxt != st:
                        tt_pruned_post_tool = True
                    continue
                best_g[tk] = ng
                path.append(act)
                if dfs(nxt, ng, depth + 1):
                    return True
                path.pop()
            return False

        if dfs(start, 0.0, 0):
            return list(path), expansions, tt_pruned_post_tool
        if not math.isfinite(next_bound) or expansions >= max_expansions:
            break
        bound = max(next_bound, bound + delta_f)

    return None, expansions, tt_pruned_post_tool
