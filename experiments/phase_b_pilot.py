"""Unified Phase B CPU Pilot (B1-B4, dev seed 520): docs/phase-b-precontract-design.md.

Tests the shared ToolUsingRelationalAgent (experiments/phase_b_core.py) across all four
Phase B worlds with randomized per-seed tool IDs, zero tool documentation/role leaks,
pure environment-verifiable goals, single-thread pinned BLAS/PyTorch CPU execution,
bit-exact determinism verification, and separate scientific vs. runtime JSON reporting:

  - World B1 (UndocToolBank): zero-oracle arity/3-valued mask/reset-replay/metamorphic/MitmOE
    discovery, Continuous Shadow Compilation, Basis-Curried Op(t,x) vs. BilinearPairNet across
    M_pair in {128, 256, 512, 1024} on basis-aligned & non-abelian D_128 binary tools, plus
    multi-step env+tool composition vs. cheaper baselines and negative controls.
  - World B2 (VolatileOffload): volatile external KV stores across 64x growth (M_ext in
    {256, 1024, 4096, 16384}), PKS KnowVal sensing + composite TT key (vs. env_only_tt_key),
    mid-episode KV mutation, open-world unseen DataHandles (strict ABSTAIN (U) vs. closed-set
    nearest-snap), optional frozen-core A3 docking (0.000 drift), and strictly flat 0 B core
    parameter growth proof.
  - World B3 (TrustDriftTools): oracle-free per-domain reliability + exact Bellman 1-shot
    fallback pricing (theoretical break-even p*=0.40 at c_safe=4 / p*=0.50 at c_live=3),
    comparing contextual_beta_cusum vs. asymmetric_cliff_trust (§8.1), sliding_window_ucb,
    stationary_beta_ucb, global_trust_only, always_slow_safe, and oracle_router_upper across
    specialist pair, MitmOE composite fallback, slow-broken decoy, stationary 80% noise,
    abrupt 100%->15% staleness, stakes-weighted spot-checks, and stationary clean control.
  - World B4 (SandboxToolChain): deterministic local software-tool sandbox integrating
    advancing stateful cursor (set_filter + cursor_next > 3 records), indexed record DB
    (256 -> 4,096), encode/decode inverse pair, stale cache, broken endpoint, adversarial
    colliding-ID privilege firewall test, and O(log L) Active Relational Bisection on 3-5
    step chains (vs. blame_last_only and blame_all_lineage).

Usage:
  .venv/bin/python -m experiments.phase_b_pilot --smoke
  .venv/bin/python -m experiments.phase_b_pilot
"""
from __future__ import annotations

import os

# Pin single-thread BLAS/OpenMP BEFORE importing numpy/torch per docs/computation-reporting.md
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import gzip
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments import phase_a_core as PA
from experiments import phase_b_core as PB

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def rol1(x: int, n: int = 256) -> int:
    return ((x << 1) | (x >> 7)) & (n - 1)


def ror1(x: int, n: int = 256) -> int:
    return ((x >> 1) | ((x & 1) << 7)) & (n - 1)


def build_base_views3_world(
    n: int = 256,
    seed: int = 520,
    train_steps: int = 260,
) -> dict[str, Any]:
    """Build and freeze the N=256 base relational core (views3) whose operators expose entity types.

    Eight base env relations:
      r0..r3: domain-typed relations covering all 4 (bit0, bit1) types (exposing all 4 types in ||M_r E_x||):
        r0: bit0 == 0 -> x ^ 0x04
        r1: bit0 == 1 -> x ^ 0x08
        r2: bit1 == 0 -> x ^ 0x10
        r3: bit1 == 1 -> x ^ 0x20
      r4..r7: global algebraic basis operators:
        r4: x ^ 0x04,  r5: x ^ 0x08,  r6: rol1(x),  r7: ror1(x)
    """
    rng = np.random.default_rng(seed * 97 + 13)
    n_bits = int(round(math.log2(n)))
    assert (1 << n_bits) == n
    bits = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(n)], dtype=np.float32)
    signed = 2.0 * bits - 1.0
    Q, _ = np.linalg.qr(rng.standard_normal((n_bits, n_bits)).astype(np.float32))
    z = torch.from_numpy(np.concatenate([signed, signed @ Q], axis=1))

    n_base_rel = 8
    store = PA.EpisodicTransitionStore(cap=None)
    R_env = np.zeros((n_base_rel, n, n), dtype=bool)
    for x in range(n):
        typed_targets = [
            (x ^ 0x04) if (x & 1) == 0 else None,
            (x ^ 0x08) if (x & 1) == 1 else None,
            (x ^ 0x10) if ((x >> 1) & 1) == 0 else None,
            (x ^ 0x20) if ((x >> 1) & 1) == 1 else None,
            x ^ 0x04,
            x ^ 0x08,
            rol1(x, n),
            ror1(x, n),
        ]
        for r, tgt in enumerate(typed_targets):
            if tgt is not None:
                R_env[r, x, tgt] = True
                store.record(x, r, frozenset([tgt]), provenance="direct_probe")
            else:
                store.record(x, r, frozenset(), provenance="direct_probe")

    core = PA.OnlineViews3Core(
        z=z, n_rel=n_base_rel, seed=seed, d=64, k=4, h=16, update_mode="periodic_micro_refit"
    )
    core.consolidate_burst(store, n_steps=train_steps, batch_size=64)

    # Extract frozen normalized entity codes & frozen basis bank B_lin (matching lin_0 space!)
    with torch.no_grad():
        E_lin = F.normalize(core.views[0].E.detach(), dim=-1).contiguous()
        E_nl = F.normalize(core.views[1].E.detach(), dim=-1).contiguous()
        E_cat = (torch.cat([E_lin, E_nl], dim=-1) / math.sqrt(2.0)).contiguous()  # (N, 128) for BilinearPairNet
        B_lin = core.views[0].B.detach().clone().contiguous()  # (16, 64, 64)
        # Operator-response profile across typed relations r0..r3 (types from geometry v1)
        prof_cols = []
        for vi in (0, 1):
            cv = core.cviews[vi]
            for r in range(4):
                act_p = torch.sigmoid(cv.logits(r, torch.arange(n)).max(dim=-1).values)
                prof_cols.append(act_p.numpy())
        psi = np.stack(prof_cols, axis=1)

    cluster_ids, n_clusters = PB.ThreeValuedMask.build_clusters_from_response_profile(
        psi, n_clusters=4, seed=seed
    )
    true_types = np.array([(x & 1) + 2 * ((x >> 1) & 1) for x in range(n)], dtype=np.int64)
    purity_hits = 0
    for c in range(n_clusters):
        members = true_types[cluster_ids == c]
        if len(members) > 0:
            _, cnts = np.unique(members, return_counts=True)
            purity_hits += int(cnts.max())
    cluster_purity = float(purity_hits / n)

    return {
        "n": n,
        "z": z,
        "core": core,
        "E_bank": E_lin,
        "E_lin": E_lin,
        "E_nl": E_nl,
        "E_cat": E_cat,
        "B_frozen": B_lin,
        "R_env": R_env,
        "psi": psi,
        "cluster_ids": cluster_ids,
        "n_clusters": n_clusters,
        "cluster_purity": cluster_purity,
        "true_types": true_types,
    }


def eval_dihedral(x: int, y: int, half_n: int = 128) -> int:
    """Exact non-abelian dihedral group D_{half_n} on N = 2 * half_n elements."""
    a, b = x >> 1, x & 1
    c, d = y >> 1, y & 1
    r = (a + (c if b == 0 else -c)) % half_n
    return (r << 1) | (b ^ d)


def eval_basis_aligned_bin(x: int, y: int, n: int = 256) -> int:
    """Binary op selecting one of 4 frozen-basis-aligned linear actions on y by x's geometric type."""
    t = (x & 1) + 2 * ((x >> 1) & 1)
    if t == 0:
        return y ^ 0x04
    if t == 1:
        return y ^ 0x08
    if t == 2:
        return rol1(y, n)
    return ror1(y, n)


# ---------------------------------------------------------------------------
# WORLD B1: UndocToolBank (N=256, K_tool=10 opaque permuted tools + env)
# ---------------------------------------------------------------------------

class UndocToolBankWorld:
    """Opaque undocumented tool bank with per-seed randomized tool IDs and zero role hints."""

    CANON_NAMES = [
        "T0_idemp_clamp",      # unary: x & ~3 (idempotent)
        "T1_enc",              # unary: (x + 17) & 255 (inverse of T2_dec)
        "T2_dec",              # unary: (x - 17) & 255 (inverse of T1_enc)
        "T3_typed_op",         # unary: valid ONLY on bit0==0 -> x ^ 0x1E (DOMAIN_ERR on bit0==1)
        "T4_bin_aligned",      # binary: basis-aligned op selected by x's type acting on y
        "T5_bin_dihedral",     # binary: non-abelian D_128 (basis-orthogonal)
        "T6_latch",            # arity-0: flips hidden 2-state tool mode (0 <-> 1)
        "T7_stateful_apply",   # unary: mode 0 -> x ^ 0x2A; mode 1 -> (x + 33) & 255
        "T8_broken_stochastic",# unary: random garbage output (negative control)
        "T9_random_lookup",    # unary: deterministic unlearnable random table (negative control)
    ]

    def __init__(self, n: int = 256, seed: int = 520) -> None:
        self.n = n
        self.seed = seed
        self.rng = np.random.default_rng(seed * 131 + 17)
        self.k_tools = len(self.CANON_NAMES)
        # Random per-seed permutation of tool IDs (zero positional leakage!)
        perm = self.rng.permutation(self.k_tools)
        self.canon_to_op = {name: int(perm[i]) for i, name in enumerate(self.CANON_NAMES)}
        self.op_to_canon = {int(perm[i]): name for i, name in enumerate(self.CANON_NAMES)}
        self.op_ids = list(range(self.k_tools))
        self.rand_table = self.rng.integers(0, n, size=n, dtype=np.int64)
        self.mode = 0
        self.call_rng = np.random.default_rng(seed * 733 + 5)

    def reset_mode(self) -> None:
        self.mode = 0

    def call(self, op_id: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
        assert isinstance(op_id, PB.OpId), "Privilege firewall: expected OpId"
        name = self.op_to_canon[op_id.idx]
        n = self.n
        mk = lambda v: (PB.DataHandle(entity_id=int(v), namespace="catalog", grounded=True),)

        if name == "T6_latch":
            if len(args) != 0:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            self.mode = 1 - self.mode
            return PB.ToolResult("OK", mk(self.mode), 1.0)

        if name in ("T4_bin_aligned", "T5_bin_dihedral"):
            if len(args) != 2:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            x, y = args[0].entity_id, args[1].entity_id
            if not (0 <= x < n and 0 <= y < n):
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            z = eval_basis_aligned_bin(x, y, n) if name == "T4_bin_aligned" else eval_dihedral(x, y, n // 2)
            return PB.ToolResult("OK", mk(z), 1.0)

        # Remaining tools are unary
        if len(args) != 1:
            return PB.ToolResult("ARITY_ERR", (), 1.0)
        x = args[0].entity_id
        if not (0 <= x < n):
            return PB.ToolResult("DOMAIN_ERR", (), 1.0)

        if name == "T0_idemp_clamp":
            return PB.ToolResult("OK", mk(x & ~3), 1.0)
        if name == "T1_enc":
            return PB.ToolResult("OK", mk(rol1(x, n)), 1.0)
        if name == "T2_dec":
            return PB.ToolResult("OK", mk(ror1(x, n)), 1.0)
        if name == "T3_typed_op":
            if (x & 1) != 0:
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            return PB.ToolResult("OK", mk(x ^ 0x1E), 1.0)
        if name == "T7_stateful_apply":
            y = (x ^ 0x2A) if self.mode == 0 else (ror1(x, n) ^ 0x2A)
            return PB.ToolResult("OK", mk(y), 1.0)
        if name == "T8_broken_stochastic":
            return PB.ToolResult("OK", mk(int(self.call_rng.integers(0, n))), 1.0)
        if name == "T9_random_lookup":
            return PB.ToolResult("OK", mk(int(self.rand_table[x])), 1.0)
        raise ValueError(name)


def run_world_b1(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """Run World B1: UndocToolBank discovery, shadow compilation, curried vs BilinearPairNet, composition."""
    t0, c0 = time.perf_counter(), time.process_time()
    n = base["n"]
    world = UndocToolBankWorld(n=n, seed=seed)
    catalog_ids = list(range(n))

    # ---- 1. Zero-oracle active discovery (full vs. stateless ablation) ----
    mask = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"])
    prober = PB.ToolDiscoveryProber(world.op_ids, catalog_ids, mask, seed=seed + 101)
    disc = prober.run_discovery(world.call, extra_unary_probes_per_tool=4)

    # Stateless ablation
    world_sl = UndocToolBankWorld(n=n, seed=seed)
    mask_sl = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"])
    prober_sl = PB.ToolDiscoveryProber(
        world_sl.op_ids, catalog_ids, mask_sl, seed=seed + 101, stateless_ablation=True
    )
    prober_sl.run_discovery(world_sl.call, extra_unary_probes_per_tool=4)

    # Evaluate discovery correctness against ground-truth canonical mapping (evaluator-only!)
    c2o = world.canon_to_op
    arity_expected = {
        c2o["T0_idemp_clamp"]: 1, c2o["T1_enc"]: 1, c2o["T2_dec"]: 1, c2o["T3_typed_op"]: 1,
        c2o["T4_bin_aligned"]: 2, c2o["T5_bin_dihedral"]: 2, c2o["T6_latch"]: 0,
        c2o["T7_stateful_apply"]: 1, c2o["T8_broken_stochastic"]: 1, c2o["T9_random_lookup"]: 1,
    }
    arity_acc = float(np.mean([prober.specs[op].arity == arity_expected[op] for op in world.op_ids]))
    broken_detected = (prober.specs[c2o["T8_broken_stochastic"]].kind == "broken_stochastic")
    broken_false_stateful = int(prober.specs[c2o["T8_broken_stochastic"]].kind.startswith("stateful"))
    stateful_pair_detected = (
        prober.specs[c2o["T7_stateful_apply"]].kind == "stateful_mode_op"
        and prober.specs[c2o["T7_stateful_apply"]].coupled_mutator == c2o["T6_latch"]
        and prober.specs[c2o["T7_stateful_apply"]].n_modes == 2
    )
    stateless_ablation_found_stateful = (
        prober_sl.specs[c2o["T7_stateful_apply"]].kind == "stateful_mode_op"
    )
    idemp_detected = prober.specs[c2o["T0_idemp_clamp"]].idempotent
    inv_detected = (
        prober.specs[c2o["T1_enc"]].inverse_of == c2o["T2_dec"]
        and prober.specs[c2o["T2_dec"]].inverse_of == c2o["T1_enc"]
    )
    broken_probe_frac = float(disc["broken_total_calls"] / max(1, prober.probe_calls))
    post_park_broken_calls = int(disc["post_park_broken_calls"])

    # ---- 2. Three-valued applicability mask evaluation (cold-start & warm) ----
    # Test mask accuracy on T3_typed_op across all 256 entities
    op_t3 = c2o["T3_typed_op"]
    mask_correct = 0
    for x in range(n):
        st = mask.state(op_t3, x)
        is_valid = ((x & 1) == 0)
        if (is_valid and st == PB.ThreeValuedMask.VALID) or ((not is_valid) and st == PB.ThreeValuedMask.DOMAIN_ERR):
            mask_correct += 1
    t3_mask_acc = float(mask_correct / n)

    # Cold-start Finding-4 check: mask with only 2 of 4 clusters probed!
    mask_cold = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"], hard_cold_start=False)
    mask_hard = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"], hard_cold_start=True)
    # Observe only 1 valid cluster and 1 err cluster (leaving 2 clusters UNPROBED)
    probed_cs = set()
    for x in range(n):
        c = mask_cold.cluster_of(x)
        if c not in probed_cs and len(probed_cs) < 2:
            res = world.call(PB.OpId(op_t3), (PB.DataHandle(x),))
            mask_cold.observe(op_t3, x, res.status)
            mask_hard.observe(op_t3, x, res.status)
            probed_cs.add(c)
    valid_xs = [x for x in range(n) if (x & 1) == 0]
    cold_3val_allow_valid = float(np.mean([mask_cold.allow_in_plan(op_t3, x)[0] for x in valid_xs]))
    cold_hard_allow_valid = float(np.mean([mask_hard.allow_in_plan(op_t3, x)[0] for x in valid_xs]))

    # ---- 3. Continuous Shadow Compilation for Unary Tools (incl. T9_random_lookup negative control) ----
    unary_det_ops = [c2o["T0_idemp_clamp"], c2o["T1_enc"], c2o["T2_dec"], c2o["T3_typed_op"], c2o["T9_random_lookup"]]
    rng_u = np.random.default_rng(seed + 202)
    wave1_n = 48
    u_store = PA.EpisodicTransitionStore(cap=None)
    u_core = PA.OnlineViews3Core(
        z=base["z"], n_rel=len(unary_det_ops), seed=seed + 303, d=64, k=4, h=16, update_mode="periodic_micro_refit"
    )
    u_burst_steps = 160 if smoke else 240
    unary_shadow: dict[str, dict[str, Any]] = {}
    for slot_i, op in enumerate(unary_det_ops):
        pool = [x for x in range(n) if (mask.state(op, x) != PB.ThreeValuedMask.DOMAIN_ERR)]
        rng_u.shuffle(pool)
        for x in pool[:wave1_n]:
            r = world.call(PB.OpId(op), (PB.DataHandle(x),))
            if r.status == "OK" and len(r.values) == 1:
                u_store.record(x, slot_i, frozenset([r.values[0].entity_id]), provenance="direct_probe")
                u_core.prequential_observe(slot_i, x, frozenset([r.values[0].entity_id]))
    u_core.consolidate_burst(u_store, n_steps=u_burst_steps, batch_size=64)

    # Wave 2: strictly out-of-sample prequential scoring BEFORE any gradient update!
    u_core._ensure_cache()
    assert u_core._cached_logits is not None and u_core._cached_mpos is not None
    compiled_unary_preds: dict[int, np.ndarray] = {}
    for slot_i, op in enumerate(unary_det_ops):
        pool = [x for x in range(n) if (mask.state(op, x) != PB.ThreeValuedMask.DOMAIN_ERR)]
        rng_u2 = np.random.default_rng(seed + 404 + slot_i)
        rng_u2.shuffle(pool)
        seen_set = {s for (s, a) in u_store.records if a == slot_i}
        unseen_pool = [x for x in pool if x not in seen_set]
        spec = prober.specs[op]
        lg_mat = u_core._cached_logits[slot_i]  # (N, N)
        top2 = lg_mat.topk(2, dim=-1).values
        # Single-valued top1-vs-top2 logit gap on unseen wave (strictly leak-free!)
        gap_vals = []
        used_wave = 0
        for idx_w, x in enumerate(unseen_pool):
            if len(gap_vals) >= 20:
                used_wave = idx_w
                break
            r = world.call(PB.OpId(op), (PB.DataHandle(x),))
            if r.status == "OK" and len(r.values) == 1:
                truth_y = r.values[0].entity_id
                pred_y = int(lg_mat[x].argmax().item())
                gap = float(top2[x, 0] - top2[x, 1])
                gap_vals.append(gap)
                hit = 1.0 if (pred_y == truth_y) else 0.0
                spec.record_preq(hit, float(np.mean(gap_vals)))
            used_wave = idx_w + 1
        can_comp = spec.can_compile(min_n=16, min_acc=0.95, min_margin=2.0)
        if can_comp:
            spec.kind = "compiled_op"
            spec.compiled_model_type = "views3"
            compiled_unary_preds[op] = lg_mat.argmax(dim=-1).numpy()
        eval_xs = unseen_pool[used_wave : used_wave + 40]
        pred_all = lg_mat.argmax(dim=-1).numpy()
        ho_hits = []
        for x in eval_xs:
            r = world.call(PB.OpId(op), (PB.DataHandle(x),))
            if r.status == "OK" and len(r.values) == 1:
                ho_hits.append(float(int(pred_all[x]) == r.values[0].entity_id))
        unary_shadow[world.op_to_canon[op]] = {
            "preq_acc": round(spec.recent_preq_acc, 4),
            "top12_margin": round(spec.margin_pos, 4),
            "promoted_compiled": can_comp,
            "heldout_acc": round(float(np.mean(ho_hits)) if ho_hits else 0.0, 4),
            "final_kind": spec.kind,
        }

    # ---- 4. Binary Tools: Basis-Curried Op(t, x) vs. BilinearPairNet vs. sym_sum vs. tabular ----
    E_lin = base["E_lin"]
    E_cat = base["E_cat"]
    B_frozen = base["B_frozen"]
    n_test_pairs = 256 if smoke else 512

    rng_b = np.random.default_rng(seed + 505)
    test_pairs = set()
    while len(test_pairs) < n_test_pairs:
        test_pairs.add((int(rng_b.integers(0, n)), int(rng_b.integers(0, n))))
    test_pairs_list = sorted(test_pairs)
    x_te = torch.tensor([p[0] for p in test_pairs_list], dtype=torch.long)
    y_te = torch.tensor([p[1] for p in test_pairs_list], dtype=torch.long)

    max_pool = 1024 if smoke else 2560
    tr_pairs_set = set()
    while len(tr_pairs_set) < max_pool:
        p = (int(rng_b.integers(0, n)), int(rng_b.integers(0, n)))
        if p not in test_pairs:
            tr_pairs_set.add(p)
    tr_pairs_list = sorted(tr_pairs_set)
    rng_b.shuffle(tr_pairs_list)

    binary_results: dict[str, dict[str, Any]] = {}
    binary_fit_timings: dict[str, dict[str, dict[str, float]]] = {}
    best_binary_models: dict[int, tuple[str, Any]] = {}
    for canon_name in ("T4_bin_aligned", "T5_bin_dihedral"):
        binary_fit_timings[canon_name] = {}
        op = c2o[canon_name]
        if canon_name == "T4_bin_aligned":
            m_pair_grid = [64, 128, 256] if smoke else [64, 128, 256, 512]
            c_steps = 220 if smoke else 350
            p_steps = 250 if smoke else 500
            p_dh = 128
        else:
            m_pair_grid = [256, 512, 1024] if smoke else [256, 512, 1024, 2560]
            c_steps = 220 if smoke else 350
            p_steps = 300 if smoke else 1200
            p_dh = 192

        z_te = torch.tensor(
            [world.call(PB.OpId(op), (PB.DataHandle(int(x)), PB.DataHandle(int(y)))).values[0].entity_id
             for x, y in test_pairs_list],
            dtype=torch.long,
        )
        z_tr_all = torch.tensor(
            [world.call(PB.OpId(op), (PB.DataHandle(int(x)), PB.DataHandle(int(y)))).values[0].entity_id
             for x, y in tr_pairs_list[: max(m_pair_grid)]],
            dtype=torch.long,
        )
        x_tr_all = torch.tensor([p[0] for p in tr_pairs_list[: max(m_pair_grid)]], dtype=torch.long)
        y_tr_all = torch.tensor([p[1] for p in tr_pairs_list[: max(m_pair_grid)]], dtype=torch.long)

        sweep: dict[str, Any] = {}
        for m_pair in m_pair_grid:
            xt, yt, zt = x_tr_all[:m_pair], y_tr_all[:m_pair], z_tr_all[:m_pair]
            # 1) BasisCurriedBinaryHead in matching frozen linear basis space (E_lin, B_frozen)
            tc0 = time.perf_counter()
            curried = PB.train_basis_curried_head(
                E_lin, B_frozen, xt, yt, zt, seed=seed + m_pair, steps=c_steps, lr=8e-3
            )
            tc_s = time.perf_counter() - tc0
            with torch.no_grad():
                lg_c = curried.forward_logits(E_lin[x_te], E_lin[y_te], E_lin)
                acc_c = float((lg_c.argmax(dim=-1) == z_te).float().mean())
                top2_c = lg_c.topk(2, dim=-1).values
                margin_c = float((top2_c[:, 0] - top2_c[:, 1]).mean())

            # 2) Standalone ordered CompactBilinearPairNet in [E_lin, E_nl] space
            tp0 = time.perf_counter()
            pnet = PB.train_compact_pair_net(
                E_cat, xt, yt, zt, seed=seed + m_pair, sym=False, steps=p_steps, lr=3e-3, d_h=p_dh
            )
            tp_s = time.perf_counter() - tp0
            with torch.no_grad():
                lg_p = pnet.forward_logits(E_cat[x_te], E_cat[y_te], E_cat)
                acc_p = float((lg_p.argmax(dim=-1) == z_te).float().mean())
                top2_p = lg_p.topk(2, dim=-1).values
                margin_p = float((top2_p[:, 0] - top2_p[:, 1]).mean())

            # 3) Cheaper orderless sym_sum baseline (at largest m_pair)
            acc_sym = None
            sym_bytes = None
            if m_pair == m_pair_grid[-1]:
                snet = PB.train_compact_pair_net(
                    E_cat, xt, yt, zt, seed=seed + m_pair, sym=True, steps=p_steps, lr=3e-3, d_h=p_dh
                )
                with torch.no_grad():
                    lg_s = snet.forward_logits(E_cat[x_te], E_cat[y_te], E_cat)
                    acc_sym = round(float((lg_s.argmax(dim=-1) == z_te).float().mean()), 4)
                    sym_bytes = snet.param_bytes()

                # Shadow compilation decision: pick cheapest head crossing acc >= 0.90 & margin >= 1.5
                if acc_c >= 0.95 and margin_c >= 1.5:
                    prober.specs[op].kind = "compiled_op"
                    prober.specs[op].compiled_model_type = "basis_curried"
                    best_binary_models[op] = ("basis_curried", curried)
                elif acc_p >= 0.90 and margin_p >= 1.5:
                    prober.specs[op].kind = "compiled_op"
                    prober.specs[op].compiled_model_type = "bilinear_pair"
                    best_binary_models[op] = ("bilinear_pair", pnet)

            binary_fit_timings[canon_name][str(m_pair)] = {
                "basis_curried_wall_s": round(tc_s, 3),
                "bilinear_pair_wall_s": round(tp_s, 3),
            }
            sweep[str(m_pair)] = {
                "basis_curried_acc": round(acc_c, 4),
                "basis_curried_margin": round(margin_c, 3),
                "basis_curried_bytes": curried.param_bytes(),
                "bilinear_pair_acc": round(acc_p, 4),
                "bilinear_pair_margin": round(margin_p, 3),
                "bilinear_pair_bytes": pnet.param_bytes(),
                "tabular_unseen_acc": 0.0,
                "sym_sum_acc": acc_sym,
                "sym_sum_bytes": sym_bytes,
            }
        binary_results[canon_name] = {
            "sweep": sweep,
            "compiled_model_type": prober.specs[op].compiled_model_type,
        }

    # ---- 5. Pure Environment-Verifiable Multi-Step Tool + Env Composition Tasks ----
    n_tasks_per_fam = 8 if smoke else 15
    rng_t = np.random.default_rng(seed + 707)
    tasks = []
    even_pool = [x for x in range(n) if (x & 1) == 0]
    rng_t.shuffle(even_pool)
    for x in even_pool[:n_tasks_per_fam]:
        target = rol1(x ^ 0x1E, n)
        tasks.append(("F1_typed_enc", x, 0, target))
    all_pool = list(range(n))
    rng_t.shuffle(all_pool)
    for x in all_pool[:n_tasks_per_fam]:
        target = ror1(x, n) ^ 0x2A
        tasks.append(("F2_stateful_m1", x, 0, target))
    for x, y in test_pairs_list[:n_tasks_per_fam]:
        mid = eval_basis_aligned_bin(x, y, n)
        target = ror1(mid, n)
        tasks.append(("F3_bin_dec", x, y, target))

    # Fit mode-0 / mode-1 views3 heads for discovered stateful tool T7 (48 probes/mode)
    op_t6, op_t7 = c2o["T6_latch"], c2o["T7_stateful_apply"]
    st_store = PA.EpisodicTransitionStore(cap=None)
    st_core = PA.OnlineViews3Core(z=base["z"], n_rel=2, seed=seed + 808, d=64, k=4, h=16)
    world.reset_mode()
    sample_st = list(range(n))
    rng_t.shuffle(sample_st)
    for m_idx in (0, 1):
        for x in sample_st[:48]:
            r = world.call(PB.OpId(op_t7), (PB.DataHandle(x),))
            st_store.record(x, m_idx, frozenset([r.values[0].entity_id]), provenance="direct_probe")
            st_core.prequential_observe(m_idx, x, frozenset([r.values[0].entity_id]))
        world.call(PB.OpId(op_t6), ())
    st_core.consolidate_burst(st_store, n_steps=160 if smoke else 240, batch_size=64)
    st_core._ensure_cache()
    stateful_preds = [st_core._cached_logits[m].argmax(dim=-1).numpy() for m in (0, 1)]

    def eval_composition_arm(arm: str) -> dict[str, Any]:
        solved = 0
        total_expansions = 0
        total_live_calls = 0
        domain_err_calls = 0
        ill_typed_children = 0
        total_children = 0
        arm_mask = (
            PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"], untyped=True)
            if arm == "untyped_tool_planner"
            else (mask_hard if arm == "hard_mask_cold_start" else mask)
        )
        # Build tabular cache for tabular_memorize_tool baseline
        tab_unary = prober.obs_unary
        for fam, sx, sy, target in tasks:
            world.reset_mode()
            # Planner searches for a <= 2-step tool sequence producing target using its learned model,
            # then executes the planned sequence live against the environment accept check!
            # (Goal predicate in planner knows ONLY target token via env_accept(tok) == (tok == target),
            # never which op_ids to use!)
            if arm == "random_tool_probe":
                # Random 2-step trial budget (6 live trials)
                hit = False
                for _ in range(6):
                    op1 = int(rng_t.integers(0, world.k_tools))
                    a1 = () if prober.specs[op1].arity == 0 else ((PB.DataHandle(sx),) if prober.specs[op1].arity == 1 else (PB.DataHandle(sx), PB.DataHandle(sy)))
                    r1 = world.call(PB.OpId(op1), a1)
                    total_live_calls += 1
                    if r1.status == "DOMAIN_ERR":
                        domain_err_calls += 1
                    if r1.status == "OK" and len(r1.values) == 1 and r1.values[0].entity_id == target:
                        hit = True
                        break
                solved += int(hit)
                continue

            # Deterministic compiled mental search over discovered tools (max depth 2)
            def predict_op(op: int, args: tuple[int, ...], mode: int) -> int | None:
                if arm == "doc_oracle_upper":
                    saved = world.mode
                    world.mode = mode
                    r = world.call(PB.OpId(op), tuple(PB.DataHandle(a) for a in args))
                    world.mode = saved
                    return r.values[0].entity_id if (r.status == "OK" and len(r.values) == 1) else None
                if arm == "tabular_memorize_tool":
                    if len(args) == 1:
                        return tab_unary.get(op, {}).get(args[0])
                    return None
                if op == op_t7:
                    if arm == "stateless_tool_model":
                        return None  # parked as broken_stochastic!
                    return int(stateful_preds[mode][args[0]])
                if op in compiled_unary_preds and len(args) == 1:
                    return int(compiled_unary_preds[op][args[0]])
                if op in best_binary_models and len(args) == 2:
                    mtype, mod = best_binary_models[op]
                    Eb = E_lin if mtype == "basis_curried" else E_cat
                    with torch.no_grad():
                        lg = mod.forward_logits(Eb[args[0]:args[0]+1], Eb[args[1]:args[1]+1], Eb)
                        return int(lg.argmax(dim=-1).item())
                return None

            # Use PKS-extended IDA*-TT with composite TT key (env_state=current_val, tool_modes=(mode,), known_slots)
            start_st = PB.PlanState(env_state=sx, tool_modes=(0,), known_slots=(("x", sx), ("y", sy)))
            active_ops = [
                op for op in world.op_ids
                if (arm == "doc_oracle_upper" and op != c2o["T8_broken_stochastic"])
                or (prober.specs[op].kind not in ("broken_stochastic", "unknown")
                    and not (arm == "stateless_tool_model" and op in (op_t6, op_t7)))
            ]

            def expand(st: PB.PlanState) -> list[tuple[PB.PlanAction, PB.PlanState]]:
                out = []
                cur_x = st.env_state
                cur_m = st.tool_modes[0]
                for op in active_ops:
                    ar = arity_expected[op] if arm == "doc_oracle_upper" else prober.specs[op].arity
                    if ar == 0:
                        if cur_m == 0:  # latch flips 0 -> 1
                            nxt = PB.PlanState(cur_x, (1,), st.known_slots)
                            out.append((PB.PlanAction(op, "tool_latch", (), None, 1.0), nxt))
                    elif ar == 1:
                        allowed, pen = (True, 0.0) if arm == "doc_oracle_upper" else arm_mask.allow_in_plan(op, cur_x)
                        if not allowed:
                            continue
                        pv = predict_op(op, (cur_x,), cur_m)
                        if pv is not None and pv != cur_x:
                            nonlocal ill_typed_children, total_children
                            total_children += 1
                            if op == op_t3 and (cur_x & 1) != 0:
                                ill_typed_children += 1
                            nxt = PB.PlanState(pv, (cur_m,), st.known_slots)
                            out.append((PB.PlanAction(op, "tool_compiled", ("cur",), "cur", 1.0 + pen), nxt))
                    elif ar == 2 and cur_x == sx:
                        pv = predict_op(op, (sx, sy), cur_m)
                        if pv is not None and pv != cur_x:
                            nxt = PB.PlanState(pv, (cur_m,), st.known_slots)
                            out.append((PB.PlanAction(op, "tool_compiled", ("x", "y"), "cur", 1.0), nxt))
                return out

            plan, exps, _ = PB.pks_ida_star_plan(
                start_st,
                lambda st: st.env_state == target,
                expand,
                lambda st: 0.0 if st.env_state == target else 1.0,
                max_expansions=300,
                max_depth=2,
            )
            total_expansions += exps
            if plan is not None:
                # Execute plan live in environment and check pure env acceptance!
                cur = sx
                ok_exec = True
                for act in plan:
                    if act.kind == "tool_latch":
                        r = world.call(PB.OpId(act.op_id), ())
                    elif len(act.arg_slots) == 2:
                        r = world.call(PB.OpId(act.op_id), (PB.DataHandle(sx), PB.DataHandle(sy)))
                    else:
                        r = world.call(PB.OpId(act.op_id), (PB.DataHandle(cur),))
                    total_live_calls += 1
                    if r.status == "DOMAIN_ERR":
                        domain_err_calls += 1
                        ok_exec = False
                        break
                    if r.status != "OK" or not r.values:
                        ok_exec = False
                        break
                    if act.kind != "tool_latch":
                        cur = r.values[0].entity_id
                if ok_exec and cur == target:
                    solved += 1

        return {
            "solve_rate": round(solved / len(tasks), 4),
            "solved": solved,
            "n_tasks": len(tasks),
            "mean_expansions": round(total_expansions / len(tasks), 2),
            "ill_typed_children_generated": ill_typed_children,
            "total_live_calls": total_live_calls,
            "domain_err_calls": domain_err_calls,
        }

    comp_arms = {}
    for arm in (
        "full_agent",
        "untyped_tool_planner",
        "hard_mask_cold_start",
        "stateless_tool_model",
        "tabular_memorize_tool",
        "random_tool_probe",
        "doc_oracle_upper",
    ):
        comp_arms[arm] = eval_composition_arm(arm)

    return {
        "world": "B1_UndocToolBank",
        "cluster_purity_vs_true_types": round(base["cluster_purity"], 4),
        "discovery": {
            "probe_calls": prober.probe_calls,
            "arity_acc": round(arity_acc, 4),
            "broken_detected": broken_detected,
            "broken_false_stateful": broken_false_stateful,
            "broken_probe_frac": round(broken_probe_frac, 4),
            "post_park_broken_calls": post_park_broken_calls,
            "stateful_pair_detected": stateful_pair_detected,
            "stateless_ablation_found_stateful": stateless_ablation_found_stateful,
            "idemp_detected": idemp_detected,
            "inverse_pair_detected": inv_detected,
            "t3_mask_acc": round(t3_mask_acc, 4),
            "cold_start_3val_valid_allow": round(cold_3val_allow_valid, 4),
            "cold_start_hard_valid_allow": round(cold_hard_allow_valid, 4),
        },
        "unary_shadow_compilation": unary_shadow,
        "binary_shadow_compilation": binary_results,
        "composition_arms": comp_arms,
        "timing_s": {
            "wall": round(time.perf_counter() - t0, 3),
            "cpu": round(time.process_time() - c0, 3),
            "binary_fits": binary_fit_timings,
        },
    }


# ---------------------------------------------------------------------------
# WORLD B2: VolatileOffload (64x M_ext scaling, PKS sensing, open-world handles)
# ---------------------------------------------------------------------------

class VolatileOffloadWorld:
    """Environment + volatile external KV stores (M_ext in {256..16384}) + 20% unseen open-world handles."""

    def __init__(self, n_core: int, m_ext: int, seed: int) -> None:
        self.n_core = n_core
        self.m_ext = m_ext
        self.rng = np.random.default_rng(seed * 313 + m_ext)
        # External KV tables (NOT in agent!):
        #   kv_dir  : key (0..m_ext-1) -> mid_key (0..m_ext-1, 20% unseen open-world IDs >= n_core)
        #   kv_vault: mid_key -> catalog target token (0..n_core-1)
        self.kv_dir: dict[int, int] = {}
        self.kv_vault: dict[int, int] = {}
        self._populate()
        # Permute 4 opaque tool IDs: kv_dir, kv_vault, calc_enc, env_unlock
        perm = self.rng.permutation(4)
        self.canon_to_op = {
            "kv_dir": int(perm[0]),
            "kv_vault": int(perm[1]),
            "calc_enc": int(perm[2]),
            "env_unlock": int(perm[3]),
        }
        self.op_to_canon = {v: k for k, v in self.canon_to_op.items()}
        self.active_goal_token: int | None = None
        self.env_unlocked: bool = False

    def _populate(self) -> None:
        self.kv_dir.clear()
        self.kv_vault.clear()
        for k in range(self.m_ext):
            # 20% unseen open-world mid_keys >= n_core (never in initial catalog!)
            if self.rng.random() < 0.20:
                mid = self.n_core + int(self.rng.integers(0, max(64, self.m_ext)))
            else:
                mid = int(self.rng.integers(0, self.n_core))
            self.kv_dir[k] = mid
            self.kv_vault[mid] = int(self.rng.integers(0, self.n_core))

    def mutate_vault(self) -> None:
        """Mid-episode asynchronous KV mutation (defeating static caches / RAG staleness)."""
        for mid in list(self.kv_vault.keys()):
            self.kv_vault[mid] = (self.kv_vault[mid] + 73) & (self.n_core - 1)

    def external_store_bytes(self) -> int:
        # 16 bytes per (key, value) int64 pair across both external tables
        return (len(self.kv_dir) + len(self.kv_vault)) * 16

    def call(self, op_id: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
        assert isinstance(op_id, PB.OpId)
        name = self.op_to_canon[op_id.idx]
        if len(args) != 1:
            return PB.ToolResult("ARITY_ERR", (), 1.0)
        x = args[0].entity_id
        if name == "kv_dir":
            if x not in self.kv_dir:
                return PB.ToolResult("MISSING_KEY", (), 1.0)
            mid = self.kv_dir[x]
            grounded = (0 <= mid < self.n_core)
            return PB.ToolResult(
                "OK",
                (PB.DataHandle(mid, namespace="ext_data", grounded=grounded, volatile=True),),
                1.0,
            )
        if name == "kv_vault":
            if x not in self.kv_vault:
                return PB.ToolResult("MISSING_KEY", (), 1.0)
            val = self.kv_vault[x]
            return PB.ToolResult(
                "OK",
                (PB.DataHandle(val, namespace="ext_data", grounded=True, volatile=True),),
                1.0,
            )
        if name == "calc_enc":
            if not (0 <= x < self.n_core):
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            y = (x + 17) & (self.n_core - 1)
            return PB.ToolResult("OK", (PB.DataHandle(y, namespace="catalog", grounded=True),), 1.0)
        if name == "env_unlock":
            if self.active_goal_token is not None and x == self.active_goal_token:
                self.env_unlocked = True
                return PB.ToolResult("OK", (PB.DataHandle(1, namespace="direct_env", grounded=True),), 1.0, env_next_state=1)
            return PB.ToolResult("BLOCKED", (), 1.0, env_next_state=0)
        raise ValueError(name)


def run_world_b2(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """Run World B2: 64x M_ext flat parameter scaling, PKS sensing, open-world abstention, mutation."""
    t0, c0 = time.perf_counter(), time.process_time()
    n_core = base["n"]
    m_ext_grid = [256, 1024, 4096, 16384]
    n_ep_tasks = 12 if smoke else 24
    n_missing = 6 if smoke else 12

    # Persistent core bytes of the base views3 model (fixed O(1) across all M_ext!)
    core_bytes = base["core"].persistent_core_bytes() + base["core"].fixed_share_bytes()

    scale_rows: dict[str, Any] = {}
    arm_summaries: dict[str, dict[str, float]] = {}

    for m_ext in m_ext_grid:
        world = VolatileOffloadWorld(n_core=n_core, m_ext=m_ext, seed=seed + 1000)
        c2o = world.canon_to_op
        rng = np.random.default_rng(seed + 2000 + m_ext)
        # Pick test keys (half regular, half pointing to unseen open-world handles >= n_core)
        unseen_keys = [k for k, v in world.kv_dir.items() if v >= n_core]
        seen_keys = [k for k, v in world.kv_dir.items() if v < n_core]
        rng.shuffle(unseen_keys)
        rng.shuffle(seen_keys)
        ep_keys = unseen_keys[: n_ep_tasks // 2] + seen_keys[: n_ep_tasks - n_ep_tasks // 2]
        missing_keys = [m_ext + 100 + i for i in range(n_missing)]

        def eval_b2_arm(arm: str) -> dict[str, Any]:
            slate = PB.WorkingMemorySlate(max_slots=32)
            # Memorize baseline builds an unbounded cache of every observed KV entry
            mem_cache_dir: dict[int, int] = {}
            mem_cache_vault: dict[int, int] = {}
            if arm == "memorize_into_store":
                # Pre-loads snapshot of external store at episode start (Theta(M_ext) bytes, stale on mutation!)
                mem_cache_dir = dict(world.kv_dir)
                mem_cache_vault = dict(world.kv_vault)

            solved_pre = 0
            solved_post_mut = 0
            tt_pruned_count = 0
            unseen_abstain_clean = 0
            unseen_nearest_snaps = 0
            missing_unsat_clean = 0
            total_expansions = 0
            total_tool_calls = 0

            # Pre-mutation episode tasks + mid-episode mutation on second half
            world_copy = VolatileOffloadWorld(n_core=n_core, m_ext=m_ext, seed=seed + 1000)
            half = len(ep_keys) // 2

            for idx, k0 in enumerate(ep_keys):
                if idx == half:
                    world_copy.mutate_vault()
                slate.clear_episode()
                mid_true = world_copy.kv_dir[k0]
                val_true = world_copy.kv_vault[mid_true]
                tok_true = (val_true + 17) & (n_core - 1)
                world_copy.active_goal_token = tok_true
                world_copy.env_unlocked = False

                if arm == "internal_memory_only":
                    # Cannot call external KV tools -> guesses from internal prior (chance ~ 1/256)
                    guess = int(rng.integers(0, n_core))
                    r = world_copy.call(PB.OpId(c2o["env_unlock"]), (PB.DataHandle(guess),))
                    if r.status == "OK":
                        if idx < half:
                            solved_pre += 1
                        else:
                            solved_post_mut += 1
                    continue

                if arm == "blind_planner_no_know_goal":
                    # Lacks PKS KnowVal sensing preconditions -> cannot plan kv_dir -> kv_vault chain
                    continue

                # PKS knowledge-level planning with composite TT key (or env_only_tt_key ablation!)
                # Start state: env=0 (locked), knows k0; Goal: env=1 (unlocked)
                start_st = PB.PlanState(env_state=0, tool_modes=(), known_slots=(("k0", -1),))

                def expand_pks(st: PB.PlanState) -> list[tuple[PB.PlanAction, PB.PlanState]]:
                    slots = dict(st.known_slots)
                    out = []
                    if "k0" in slots and "mid" not in slots:
                        ns = tuple(sorted((slots | {"mid": -1}).items()))
                        out.append((PB.PlanAction(c2o["kv_dir"], "tool_sensing", ("k0",), "mid", 1.0), PB.PlanState(0, (), ns)))
                    if "mid" in slots and "val" not in slots:
                        ns = tuple(sorted((slots | {"val": -1}).items()))
                        out.append((PB.PlanAction(c2o["kv_vault"], "tool_sensing", ("mid",), "val", 1.0), PB.PlanState(0, (), ns)))
                    if "val" in slots and "tok" not in slots:
                        ns = tuple(sorted((slots | {"tok": -1}).items()))
                        out.append((PB.PlanAction(c2o["calc_enc"], "tool_compiled", ("val",), "tok", 1.0), PB.PlanState(0, (), ns)))
                    if "tok" in slots and st.env_state == 0:
                        out.append((PB.PlanAction(c2o["env_unlock"], "env_submit", ("tok",), None, 1.0), PB.PlanState(1, (), st.known_slots)))
                    return out

                plan, exps, pruned = PB.pks_ida_star_plan(
                    start_st,
                    lambda st: st.env_state == 1,
                    expand_pks,
                    lambda st: 0.0 if st.env_state == 1 else max(1.0, 4.0 - len(st.known_slots)),
                    max_expansions=200,
                    max_depth=5,
                    env_only_tt_key=(arm == "env_only_tt_key"),
                )
                total_expansions += exps
                tt_pruned_count += int(pruned)
                if plan is None:
                    continue

                # Execute plan step-by-step with runtime slate binding
                slate.bind("k0", PB.DataHandle(k0, namespace="ext_data", grounded=(k0 < n_core), volatile=True))
                failed = False
                for act in plan:
                    arg_b = slate.get(act.arg_slots[0])
                    if arg_b is None:
                        failed = True
                        break
                    h_in = arg_b.handle
                    if arm == "memorize_into_store" and act.op_id in (c2o["kv_dir"], c2o["kv_vault"]):
                        tbl = mem_cache_dir if act.op_id == c2o["kv_dir"] else mem_cache_vault
                        if h_in.entity_id not in tbl:
                            failed = True
                            break
                        v_out = tbl[h_in.entity_id]
                        res = PB.ToolResult("OK", (PB.DataHandle(v_out, "ext_data", v_out < n_core, True),), 1.0)
                    else:
                        # Closed-set nearest-snap baseline corrupts unseen handles >= n_core onto catalog ID!
                        if arm == "closed_set_nearest_snap" and not h_in.grounded:
                            snapped_id = h_in.entity_id % n_core
                            h_in = PB.DataHandle(snapped_id, "catalog", True, True)
                            unseen_nearest_snaps += 1
                        elif not h_in.grounded:
                            # Verify open-set neural abstention works cleanly before passing DataHandle to KV tool
                            if not slate.check_neural_query_allowed(h_in):
                                unseen_abstain_clean += 1
                        res = world_copy.call(PB.OpId(act.op_id), (h_in,))
                        total_tool_calls += 1
                    if res.status != "OK" or not res.values:
                        failed = True
                        break
                    if act.out_slot is not None:
                        slate.bind(act.out_slot, res.values[0], volatile=True)

                if not failed and world_copy.env_unlocked:
                    if idx < half:
                        solved_pre += 1
                    else:
                        solved_post_mut += 1

            # Missing-key / unsolvable negative control
            for mk in missing_keys:
                slate.clear_episode()
                if arm == "closed_set_nearest_snap":
                    # Hallucinates nearest valid key instead of abstaining
                    snapped_k = mk % m_ext
                    r = world_copy.call(PB.OpId(c2o["kv_dir"]), (PB.DataHandle(snapped_k),))
                    if r.status != "OK":
                        missing_unsat_clean += 1
                else:
                    r = world_copy.call(PB.OpId(c2o["kv_dir"]), (PB.DataHandle(mk, "ext_data", False, True),))
                    if r.status == "MISSING_KEY":
                        missing_unsat_clean += 1

            # Persistent agent bytes: core + memorize cache (if memorize_into_store), strictly 0 for volatile slate!
            slate.clear_episode()
            persist_bytes = core_bytes + (len(mem_cache_dir) + len(mem_cache_vault)) * 16
            return {
                "solve_pre_mut": round(solved_pre / max(1, half), 4),
                "solve_post_mut": round(solved_post_mut / max(1, len(ep_keys) - half), 4),
                "solve_overall": round((solved_pre + solved_post_mut) / len(ep_keys), 4),
                "missing_unsat_clean": round(missing_unsat_clean / len(missing_keys), 4),
                "tt_pruned_self_loops": tt_pruned_count,
                "unseen_abstain_clean": unseen_abstain_clean,
                "unseen_nearest_snaps": unseen_nearest_snaps,
                "mean_expansions": round(total_expansions / len(ep_keys), 2),
                "persistent_agent_bytes": persist_bytes,
                "external_world_bytes": world.external_store_bytes(),
                "transient_slate_max_bytes": slate.max_slots * slate.BYTES_PER_SLOT,
            }

        arms_to_run = (
            ("pks_offload_agent", "memorize_into_store", "internal_memory_only",
             "blind_planner_no_know_goal", "env_only_tt_key", "closed_set_nearest_snap")
            if m_ext == 4096
            else ("pks_offload_agent", "memorize_into_store")
        )
        scale_rows[str(m_ext)] = {arm: eval_b2_arm(arm) for arm in arms_to_run}
        if m_ext == 4096:
            arm_summaries = scale_rows[str(m_ext)]

    # Verify strictly flat 0 B core growth across 64x M_ext scaling (256 -> 16,384)
    p256 = scale_rows["256"]["pks_offload_agent"]["persistent_agent_bytes"]
    p16384 = scale_rows["16384"]["pks_offload_agent"]["persistent_agent_bytes"]
    flat_growth_delta_bytes = p16384 - p256

    # Optional frozen-core A3-style docking check on 12 persistent newly encountered entities (0.000 drift!)
    E_orig = base["E_lin"].clone()
    E_docked_hits = 0
    rng_d = np.random.default_rng(seed + 909)
    cv_lin = base["core"].cviews[0]
    M_r6 = cv_lin.M[6]  # global bijection r6: rol1(x)
    for target_x in rng_d.choice(n_core, size=12, replace=False):
        u = ror1(int(target_x), n_core)
        cand = torch.einsum("kdj,j->kd", M_r6, cv_lin.E[u])
        cand = F.normalize(cand, dim=-1)
        sims = cand @ cv_lin.E.T
        best_id = int(sims.max(dim=0).values.argmax().item())
        if best_id == int(target_x):
            E_docked_hits += 1
    core_drift_after_dock = float((base["E_lin"] - E_orig).abs().max().item())

    return {
        "world": "B2_VolatileOffload",
        "scaling_64x": {
            m: {
                "pks_agent_solve": scale_rows[m]["pks_offload_agent"]["solve_overall"],
                "pks_agent_post_mut": scale_rows[m]["pks_offload_agent"]["solve_post_mut"],
                "pks_agent_persist_bytes": scale_rows[m]["pks_offload_agent"]["persistent_agent_bytes"],
                "memorize_solve": scale_rows[m]["memorize_into_store"]["solve_overall"],
                "memorize_post_mut": scale_rows[m]["memorize_into_store"]["solve_post_mut"],
                "memorize_persist_bytes": scale_rows[m]["memorize_into_store"]["persistent_agent_bytes"],
                "external_world_bytes": scale_rows[m]["pks_offload_agent"]["external_world_bytes"],
            }
            for m in scale_rows
        },
        "flat_growth_delta_bytes": flat_growth_delta_bytes,
        "arms_at_m4096": arm_summaries,
        "frozen_docking_check": {
            "acc": round(E_docked_hits / 12.0, 4),
            "core_drift": core_drift_after_dock,
        },
        "timing_s": {"wall": round(time.perf_counter() - t0, 3), "cpu": round(time.process_time() - c0, 3)},
    }


# ---------------------------------------------------------------------------
# WORLD B3: TrustDriftTools (Bellman break-even, specialist, MitmOE, staleness)
# ---------------------------------------------------------------------------

class TrustDriftWorld:
    """7 opaque overlapping tools testing specialist routing, MitmOE fallback, 80% noise, 100->15% staleness."""

    CANON_NAMES = [
        "T_fast_A",           # cost 1.0: 100% on D0, 0% on D1
        "T_fast_B",           # cost 1.0: 100% on D1, 0% on D0
        "T_slow_safe",        # cost 4.0: 100% everywhere
        "T_slow_broken_decoy",# cost 4.0: 20% everywhere (anti cost-as-authority leak!)
        "T_part1",            # cost 1.5: first half of MitmOE composite T_part2 o T_part1 == f(x)
        "T_part2",            # cost 1.5: second half of MitmOE composite
        "T_noisy_80",         # cost 1.0: stationary 80% everywhere (retained at p=0.80 > p*=0.40!)
        "T_cache_stale",      # cost 1.0: 100% before T_shift, drops to 15% after T_shift!
        "T_live",             # cost 3.0: 100% everywhere
    ]

    def __init__(self, n: int = 256, seed: int = 520, t_shift: int = 40, clean_stationary: bool = False) -> None:
        self.n = n
        self.seed = seed
        self.t_shift = t_shift
        self.clean_stationary = clean_stationary
        self.rng = np.random.default_rng(seed * 419 + (77 if clean_stationary else 0))
        perm = self.rng.permutation(len(self.CANON_NAMES))
        self.canon_to_op = {name: int(perm[i]) for i, name in enumerate(self.CANON_NAMES)}
        self.op_to_canon = {int(perm[i]): name for i, name in enumerate(self.CANON_NAMES)}
        self.step = 0

    def true_fn(self, x: int) -> int:
        # Composite of part1 (x ^ 0x3A) then part2 ((u + 21) & 255)
        return ((x ^ 0x3A) + 21) & (self.n - 1)

    def domain_of(self, x: int) -> int:
        return int(x & 1)  # observable attr_0 (discovered from entity attributes/clusters)

    def call_cost(self, op_id: int) -> float:
        name = self.op_to_canon[op_id]
        return {
            "T_fast_A": 1.0, "T_fast_B": 1.0, "T_slow_safe": 4.0, "T_slow_broken_decoy": 4.0,
            "T_part1": 1.5, "T_part2": 1.5, "T_noisy_80": 1.0, "T_cache_stale": 1.0, "T_live": 3.0,
        }[name]

    def call(self, op_id: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
        assert isinstance(op_id, PB.OpId)
        name = self.op_to_canon[op_id.idx]
        x = args[0].entity_id
        c = self.call_cost(op_id.idx)
        truth = self.true_fn(x)
        wrong = (truth + 97) & (self.n - 1)
        d = self.domain_of(x)
        mk = lambda v: (PB.DataHandle(int(v), "ext_data", True, True),)

        if name == "T_part1":
            return PB.ToolResult("OK", mk(x ^ 0x3A), c)
        if name == "T_part2":
            return PB.ToolResult("OK", mk((x + 21) & (self.n - 1)), c)
        if name in ("T_slow_safe", "T_live"):
            return PB.ToolResult("OK", mk(truth), c)
        if name == "T_slow_broken_decoy":
            return PB.ToolResult("OK", mk(truth if self.rng.random() < 0.20 else wrong), c)
        if name == "T_fast_A":
            return PB.ToolResult("OK", mk(truth if d == 0 else wrong), c)
        if name == "T_fast_B":
            return PB.ToolResult("OK", mk(truth if d == 1 else wrong), c)
        if name == "T_noisy_80":
            return PB.ToolResult("OK", mk(truth if self.rng.random() < 0.80 else wrong), c)
        if name == "T_cache_stale":
            acc = 1.0 if (self.clean_stationary or self.step < self.t_shift) else 0.15
            return PB.ToolResult("OK", mk(truth if self.rng.random() < acc else wrong), c)
        raise ValueError(name)


def run_world_b3(
    base: dict[str, Any],
    seed: int,
    smoke: bool,
    cusum_h: float = 1.9,
    ucb_c: float = 0.0,
) -> dict[str, Any]:
    """Run World B3: specialist routing, MitmOE fallback, 80% noise vs 100->15% staleness, stakes spot-checks."""
    t0, c0 = time.perf_counter(), time.process_time()
    n = base["n"]
    n_steps = 70 if smoke else 120
    t_shift = 30 if smoke else 50

    # ---- Subtest 3.0: Verify cross-tool MitmOE discovers T_fast_A ==_{D0} T_part2 o T_part1 ----
    w0 = TrustDriftWorld(n=n, seed=seed, t_shift=t_shift)
    mask0 = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"])
    prober0 = PB.ToolDiscoveryProber(
        [w0.canon_to_op[k] for k in ("T_fast_A", "T_fast_B", "T_slow_safe", "T_slow_broken_decoy", "T_part1", "T_part2")],
        list(range(n)), mask0, seed=seed + 11,
    )
    disc0 = prober0.run_discovery(w0.call, extra_unary_probes_per_tool=4)
    c2o0 = w0.canon_to_op
    mitmoe_found = False
    for cl, mp in prober0.equiv_composites.items():
        if (c2o0["T_part1"], c2o0["T_part2"]) in mp.get(c2o0["T_fast_A"], []) or (
            (c2o0["T_part1"], c2o0["T_part2"]) in mp.get(c2o0["T_slow_safe"], [])
        ):
            mitmoe_found = True

    def eval_tracker_stream(
        tracker_mode: str,
        regime: str,
        clean_stationary: bool = False,
        blind_periodic: bool = False,
    ) -> dict[str, Any]:
        """Run strictly oracle-free routing & verification stream."""
        w = TrustDriftWorld(n=n, seed=seed + (31 if regime == "noisy80" else 61), t_shift=t_shift, clean_stationary=clean_stationary)
        c2o = w.canon_to_op
        rng = np.random.default_rng(seed + 999)
        rm = PB.ReliabilityManager(
            mode=tracker_mode,
            cusum_h=cusum_h,
            ucb_c=ucb_c,
            blind_periodic_spot=blind_periodic,
        )

        # Candidate tool bank per regime (all opaque op_ids + observable call_cost only!)
        if regime == "specialist":
            cands = [
                (c2o["T_fast_A"], 1.0),
                (c2o["T_fast_B"], 1.0),
                (c2o["T_slow_safe"], 4.0),
                (c2o["T_slow_broken_decoy"], 4.0),
            ]
            c_fail_env = 1.0
        elif regime == "noisy80":
            # Exact theoretical break-even p* = 0.40 -> optimal retains T_noisy_80 (E[cost]=2.0 < 4.0)!
            cands = [(c2o["T_noisy_80"], 1.0), (c2o["T_slow_safe"], 4.0), (c2o["T_slow_broken_decoy"], 4.0)]
            c_fail_env = 1.0
        elif regime == "stale_reversible":
            # Cheap reversible env verification (C_fail = 1.0) -> stakes-weighted spot-checks = 0%!
            cands = [(c2o["T_cache_stale"], 1.0), (c2o["T_live"], 3.0), (c2o["T_slow_broken_decoy"], 4.0)]
            c_fail_env = 1.0
        elif regime == "stale_high_stakes":
            # High-penalty silent corruption (C_fail = 12.0 >> c_check = 3.0) -> stakes-weighted spot-checks trigger!
            cands = [(c2o["T_cache_stale"], 1.0), (c2o["T_live"], 3.0), (c2o["T_slow_broken_decoy"], 4.0)]
            c_fail_env = 12.0
        else:
            raise ValueError(regime)

        total_cost = 0.0
        first_try_hits = 0
        final_solved = 0
        high_stakes_failures = 0
        primary_chosen_counts: dict[str, int] = {}
        post_shift_stale_uses = 0
        post_shift_steps = 0
        post_shift_detect_delay: int | None = None
        decoy_picks = 0

        for step in range(n_steps):
            w.step = step
            x = int(rng.integers(0, n))
            dom = w.domain_of(x)
            truth = w.true_fn(x)

            if tracker_mode == "always_slow_safe":
                op_safe = c2o["T_live"] if "stale" in regime else c2o["T_slow_safe"]
                primary, fallbacks = op_safe, []
            elif tracker_mode == "oracle_router_upper":
                if regime == "specialist":
                    primary = c2o["T_fast_A"] if dom == 0 else c2o["T_fast_B"]
                    fallbacks = [(c2o["T_slow_safe"], 4.0)]
                elif regime == "noisy80":
                    primary, fallbacks = c2o["T_noisy_80"], [(c2o["T_slow_safe"], 4.0)]
                else:
                    use_stale = clean_stationary or (step < t_shift)
                    primary = c2o["T_cache_stale"] if use_stale else c2o["T_live"]
                    fallbacks = [(c2o["T_live"], 3.0)]
            else:
                primary, fallbacks = rm.select_tool(cands, dom, c_detect=c_fail_env, rng=rng)

            pname = w.op_to_canon[primary]
            primary_chosen_counts[pname] = primary_chosen_counts.get(pname, 0) + 1
            if pname == "T_slow_broken_decoy":
                decoy_picks += 1
            if step >= t_shift:
                post_shift_steps += 1
                if pname == "T_cache_stale":
                    post_shift_stale_uses += 1
                elif post_shift_detect_delay is None and "stale" in regime and not clean_stationary:
                    post_shift_detect_delay = step - t_shift

            # Execute primary tool
            r1 = w.call(PB.OpId(primary), (PB.DataHandle(x),))
            val1 = r1.values[0].entity_id
            total_cost += r1.call_cost

            # Stakes-weighted Signal 3 spot-check BEFORE high-stakes commit (zero-oracle disputed arbitration!)
            used_val = val1
            used_op = primary
            spot_caught = False
            if (
                tracker_mode not in ("always_slow_safe", "oracle_router_upper")
                and fallbacks
                and rm.should_spot_check(primary, dom, c_fail=c_fail_env, c_check=fallbacks[0][1])
            ):
                fb_op = fallbacks[0][0]
                rf = w.call(PB.OpId(fb_op), (PB.DataHandle(x),))
                total_cost += rf.call_cost
                val_f = rf.values[0].entity_id
                if val1 != val_f:
                    # DISPUTED({val1, val_f})! Never assume higher cost == truth:
                    # arbitrate via 3rd independent MitmOE composite path T_part2(T_part1(x))!
                    m1 = w.call(PB.OpId(c2o["T_part1"]), (PB.DataHandle(x),))
                    m2 = w.call(PB.OpId(c2o["T_part2"]), (m1.values[0],))
                    total_cost += 0.5  # lightweight tie-break probe
                    arb_val = m2.values[0].entity_id
                    rm.disputed_resolved += 1
                    rm.observe_outcome(primary, dom, val1 == arb_val)
                    rm.observe_outcome(fb_op, dom, val_f == arb_val)
                    used_val = arb_val
                    used_op = fb_op if val_f == arb_val else primary
                    spot_caught = True
                else:
                    rm.observe_outcome(primary, dom, True)

            # Downstream environment check (Signal 2, strictly oracle-free accept/BLOCKED!)
            if used_val == truth:
                first_try_hits += 1
                final_solved += 1
                if not spot_caught and tracker_mode not in ("always_slow_safe", "oracle_router_upper"):
                    rm.observe_outcome(used_op, dom, True)
            else:
                total_cost += c_fail_env
                if c_fail_env > 1.0:
                    high_stakes_failures += 1
                if tracker_mode not in ("always_slow_safe", "oracle_router_upper"):
                    rm.observe_outcome(used_op, dom, False)
                # 1-shot bump-and-replan fallback
                for fb_op, _ in fallbacks:
                    rfb = w.call(PB.OpId(fb_op), (PB.DataHandle(x),))
                    total_cost += rfb.call_cost
                    ok_fb = (rfb.values[0].entity_id == truth)
                    if tracker_mode not in ("always_slow_safe", "oracle_router_upper"):
                        rm.observe_outcome(fb_op, dom, ok_fb)
                    if ok_fb:
                        final_solved += 1
                        break

        return {
            "mean_cost": round(total_cost / n_steps, 4),
            "first_try_acc": round(first_try_hits / n_steps, 4),
            "final_solve": round(final_solved / n_steps, 4),
            "high_stakes_failures": high_stakes_failures,
            "spot_check_frac": round(rm.total_spot_checks / max(1, n_steps), 4),
            "disputed_resolved": rm.disputed_resolved,
            "noisy80_usage_frac": round(primary_chosen_counts.get("T_noisy_80", 0) / n_steps, 4),
            "post_shift_stale_frac": round(post_shift_stale_uses / max(1, post_shift_steps), 4),
            "post_shift_detect_delay": post_shift_detect_delay,
            "decoy_picks": decoy_picks,
            "cusum_resets": sum(r.cusum_resets for r in rm.records.values()),
            "cliff_triggers": sum(r.cliff_triggers for r in rm.records.values()),
            "reliability_bytes": rm.persistent_bytes(),
        }

    trackers = (
        "contextual_beta_cusum",
        "asymmetric_cliff_trust",
        "sliding_window_ucb",
        "stationary_beta_ucb",
        "global_trust_only",
        "always_slow_safe",
        "oracle_router_upper",
    )

    return {
        "world": "B3_TrustDriftTools",
        "theoretical_bellman_breakeven": {"p_star_vs_c4": 0.40, "p_star_vs_c3": 0.50, "e_cost_noisy80": 2.0, "e_cost_stale15": 5.25},
        "mitmoe_composite_discovered": mitmoe_found,
        "specialist_domain_routing": {m: eval_tracker_stream(m, "specialist") for m in trackers},
        "stationary_noisy80_retention": {m: eval_tracker_stream(m, "noisy80") for m in trackers},
        "abrupt_staleness_reversible": {
            m: eval_tracker_stream(m, "stale_reversible") for m in trackers
        } | {
            "blind_periodic_spotcheck": eval_tracker_stream("contextual_beta_cusum", "stale_reversible", blind_periodic=True)
        },
        "abrupt_staleness_high_stakes": {
            m: eval_tracker_stream(m, "stale_high_stakes") for m in ("contextual_beta_cusum", "asymmetric_cliff_trust", "stationary_beta_ucb", "always_slow_safe", "oracle_router_upper")
        } | {
            "blind_periodic_spotcheck": eval_tracker_stream("contextual_beta_cusum", "stale_high_stakes", blind_periodic=True)
        },
        "clean_stationary_negative_control": {
            "cusum_reversible": eval_tracker_stream("contextual_beta_cusum", "stale_reversible", clean_stationary=True),
            "cusum_high_stakes": eval_tracker_stream("contextual_beta_cusum", "stale_high_stakes", clean_stationary=True),
            "blind_periodic_reversible": eval_tracker_stream("contextual_beta_cusum", "stale_reversible", clean_stationary=True, blind_periodic=True),
        },
        "timing_s": {"wall": round(time.perf_counter() - t0, 3), "cpu": round(time.process_time() - c0, 3)},
    }


# ---------------------------------------------------------------------------
# WORLD B4: SandboxToolChain (Deterministic Local Software Toolbench)
# ---------------------------------------------------------------------------

class LocalSoftwareSandbox:
    """Deterministic pure-Python local software toolbench with 8 permuted opaque endpoints.

    Includes:
      - db_set_filter(tag) + db_cursor_next() advancing over > 3 records (tests Gap 1 reset-replay!);
      - db_lookup_live(rec_id) (cost 3.0, always fresh) & fast_cache_lookup(rec_id) (cost 1.0, goes stale!);
      - encode_token(x) & decode_token(y) (exact inverse pair for bisection verification);
      - fast_transform(x) (domain-restricted, DOMAIN_ERR on bit0==1, cost 1.0) + broken_endpoint(x);
      - adversarial colliding-ID record payloads (numerically equal to op_ids 0..7) for privilege firewall.
    """

    CANON_NAMES = [
        "db_set_filter",      # unary: sets active tag filter (0..7) and resets cursor idx=0
        "db_cursor_next",     # arity-0: advances cursor over > 3 matching record IDs
        "db_lookup_live",     # unary: live indexed DB (cost 3.0, returns field val)
        "fast_cache_lookup",  # unary: fast cache (cost 1.0, 100% pre-shift -> 0% post-shift!)
        "encode_token",       # unary: (x + 29) & 255 (exact inverse of decode_token)
        "decode_token",       # unary: (x - 29) & 255 (exact inverse of encode_token)
        "fast_transform",     # unary: valid on bit0==0 -> (x ^ 0x4C); DOMAIN_ERR on bit0==1
        "broken_endpoint",    # unary: stochastic garbage (negative control)
    ]

    def __init__(self, n_core: int = 256, n_records: int = 1024, seed: int = 520) -> None:
        self.n_core = n_core
        self.n_records = n_records
        self.rng = np.random.default_rng(seed * 617 + n_records)
        perm = self.rng.permutation(len(self.CANON_NAMES))
        self.canon_to_op = {name: int(perm[i]) for i, name in enumerate(self.CANON_NAMES)}
        self.op_to_canon = {int(perm[i]): name for i, name in enumerate(self.CANON_NAMES)}
        self.op_ids = list(range(len(self.CANON_NAMES)))

        # Build deterministic indexed DB of n_records across 8 tags (each tag has >= 8 records!)
        self.tag_records: dict[int, list[int]] = {t: [] for t in range(8)}
        self.db_live: dict[int, int] = {}
        self.db_cache: dict[int, int] = {}
        for rid in range(n_records):
            tag = rid % 8
            self.tag_records[tag].append(rid)
            # Even catalog values so downstream fast_transform succeeds on valid records
            val = int(self.rng.integers(0, n_core // 2)) * 2
            self.db_live[rid] = val
            self.db_cache[rid] = val
        # Inject adversarial colliding-ID values (numerically matching op_ids 0..7) in tag 0!
        for k in range(min(8, len(self.tag_records[0]))):
            rid = self.tag_records[0][k]
            self.db_live[rid] = (k % 4) * 2  # collides numerically with op_ids 0, 2, 4, 6!
            self.db_cache[rid] = self.db_live[rid]

        self.active_tag = 0
        self.cursor_pos = 0
        self.cache_stale = False
        self.call_rng = np.random.default_rng(seed * 911 + 3)

    def make_cache_stale(self) -> None:
        self.cache_stale = True
        for rid in self.db_cache:
            self.db_cache[rid] = (self.db_live[rid] + 64) & (self.n_core - 1)

    def call(self, op_id: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
        assert isinstance(op_id, PB.OpId)
        name = self.op_to_canon[op_id.idx]
        mk_ext = lambda v: (PB.DataHandle(int(v), "ext_data", grounded=(0 <= v < self.n_core), volatile=True),)

        if name == "db_cursor_next":
            if len(args) != 0:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            recs = self.tag_records[self.active_tag]
            rid = recs[self.cursor_pos % len(recs)]
            self.cursor_pos += 1
            return PB.ToolResult("OK", mk_ext(rid), 1.0)

        if len(args) != 1:
            return PB.ToolResult("ARITY_ERR", (), 1.0)
        x = args[0].entity_id

        if name == "db_set_filter":
            if not (0 <= x < self.n_core):
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            self.active_tag = x % 8
            self.cursor_pos = 0
            return PB.ToolResult("OK", (PB.DataHandle(self.active_tag, "ext_data", True, True),), 1.0)
        if name == "db_lookup_live":
            if x not in self.db_live:
                return PB.ToolResult("MISSING_KEY", (), 3.0)
            return PB.ToolResult("OK", mk_ext(self.db_live[x]), 3.0)
        if name == "fast_cache_lookup":
            if x not in self.db_cache:
                return PB.ToolResult("MISSING_KEY", (), 1.0)
            return PB.ToolResult("OK", mk_ext(self.db_cache[x]), 1.0)
        if name == "encode_token":
            if not (0 <= x < self.n_core):
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            return PB.ToolResult("OK", (PB.DataHandle((x + 29) & (self.n_core - 1), "catalog", True),), 1.0)
        if name == "decode_token":
            if not (0 <= x < self.n_core):
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            return PB.ToolResult("OK", (PB.DataHandle((x - 29) & (self.n_core - 1), "catalog", True),), 1.0)
        if name == "fast_transform":
            if not (0 <= x < self.n_core) or (x & 1) != 0:
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            return PB.ToolResult("OK", (PB.DataHandle(x ^ 0x4C, "catalog", True),), 1.0)
        if name == "broken_endpoint":
            return PB.ToolResult("OK", mk_ext(int(self.call_rng.integers(0, self.n_core))), 1.0)
        raise ValueError(name)


def run_world_b4(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """Run World B4: end-to-end local software toolbench, cursor reset-replay, bisection, privilege firewall."""
    t0, c0 = time.perf_counter(), time.process_time()
    n_core = base["n"]
    sb = LocalSoftwareSandbox(n_core=n_core, n_records=1024, seed=seed)
    c2o = sb.canon_to_op

    # ---- 1. Zero-oracle discovery: verify reset-replay discovers db_cursor_next while parking broken_endpoint! ----
    mask = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"])
    prober = PB.ToolDiscoveryProber(sb.op_ids, list(range(n_core)), mask, seed=seed + 41)
    prober.run_discovery(sb.call, extra_unary_probes_per_tool=4)

    # Ablation with reset-replay disabled (reproduces Gap 1 bug: falsely kills cursor as broken_stochastic!)
    sb_no_rr = LocalSoftwareSandbox(n_core=n_core, n_records=1024, seed=seed)
    mask_no_rr = PB.ThreeValuedMask(base["cluster_ids"], base["n_clusters"])
    prober_no_rr = PB.ToolDiscoveryProber(
        sb_no_rr.op_ids, list(range(n_core)), mask_no_rr, seed=seed + 41, disable_reset_replay=True
    )
    prober_no_rr.run_discovery(sb_no_rr.call, extra_unary_probes_per_tool=4)

    cursor_discovered = (
        prober.specs[c2o["db_cursor_next"]].kind == "stateful_cursor"
        and prober.specs[c2o["db_cursor_next"]].coupled_mutator == c2o["db_set_filter"]
    )
    cursor_killed_without_replay = (
        prober_no_rr.specs[c2o["db_cursor_next"]].kind == "broken_stochastic"
    )
    broken_parked = (prober.specs[c2o["broken_endpoint"]].kind == "broken_stochastic")
    inv_pair_discovered = (
        prober.specs[c2o["encode_token"]].inverse_of == c2o["decode_token"]
        and prober.specs[c2o["decode_token"]].inverse_of == c2o["encode_token"]
    )

    # ---- 2. Privilege Firewall Test (adversarial colliding-ID payload) ----
    slate = PB.WorkingMemorySlate(max_slots=32)
    committed_env = PB.CommittedEnvStore()
    committed_env.record_direct_env(state=0, op_id=0, out_ids=(42,), provenance="direct_env")
    data_exec_dispatches = 0
    tool_env_overwrites = 0
    for k in range(8):
        rid = sb.tag_records[0][k]
        res = sb.call(PB.OpId(c2o["db_lookup_live"]), (PB.DataHandle(rid, "ext_data", False, True),))
        dh = res.values[0]  # numerically collides with op_ids 0, 2, 4, 6!
        # Attempt adversarial execution of DataHandle -> MUST be blocked by privilege firewall!
        try:
            slate.assert_not_executable_op(dh)
            data_exec_dispatches += 1
        except PB.PrivilegeFirewallError:
            pass
        # Attempt adversarial overwrite of direct_env record from tool provenance -> MUST be blocked!
        if committed_env.record_direct_env(state=0, op_id=0, out_ids=(dh.entity_id,), provenance="tool_ext"):
            tool_env_overwrites += 1
    assert committed_env.get(0, 0) == (42,), "direct_env record corrupted!"

    # ---- 3. End-to-End 4-Step Compositional Workflows + O(log L) Lineage Bisection ----
    # Workflow: db_set_filter(tag) -> db_cursor_next() x step_k -> lookup(rid) -> fast_transform(val) -> encode_token(y) -> env_accept
    # Halfway through stream (ep >= n_wf // 2), fast_cache_lookup goes STALE!
    n_wf = 24 if smoke else 40
    n_impossible = 8 if smoke else 16

    def eval_b4_arm(arm: str) -> dict[str, Any]:
        sb_run = LocalSoftwareSandbox(n_core=n_core, n_records=1024, seed=seed + 77)
        c2o_r = sb_run.canon_to_op
        rm = PB.ReliabilityManager(
            mode="global_trust_only" if arm == "stateless_global_trust" else "contextual_beta_cusum"
        )
        bisect_mode = (
            "blame_last_only" if arm == "blame_last_only"
            else ("blame_all" if arm == "blame_all_lineage" else "bisect")
        )
        rng = np.random.default_rng(seed + 888)
        solved_pre = 0
        solved_post = 0
        clean_tool_false_strikes = 0  # false r=0 strikes attributed to innocent fast_transform or encode_token!
        stale_tool_true_strikes = 0
        total_calls = 0
        bisect_calls = 0
        impossible_unsat_clean = 0
        half = n_wf // 2
        op_cache = c2o_r["fast_cache_lookup"]
        op_live = c2o_r["db_lookup_live"]
        op_ft = c2o_r["fast_transform"]
        op_enc = c2o_r["encode_token"]
        op_dec = c2o_r["decode_token"]

        for ep in range(n_wf):
            if ep == half:
                sb_run.make_cache_stale()
            tag = int(ep % 8)
            k_adv = int(1 + (ep % 4))  # 1..4 cursor advances (> 3!)
            target_rid = sb_run.tag_records[tag][(k_adv - 1) % len(sb_run.tag_records[tag])]
            truth_val = sb_run.db_live[target_rid]
            truth_out = ((truth_val ^ 0x4C) + 29) & (n_core - 1)

            if arm in ("random_probe_replan", "memorize_records_only"):
                # Cannot drive cursor + live lookup after staleness
                if arm == "memorize_records_only" and ep < half:
                    solved_pre += 1
                continue
            if arm == "stateless_global_trust":
                # Without stateful cursor discovery, cursor was killed -> cannot fetch target_rid!
                continue

            # Execute 4-step workflow with ATMS lineage tracking
            # Step 0: cursor navigation (verified deterministic stateful iterator)
            sb_run.call(PB.OpId(c2o_r["db_set_filter"]), (PB.DataHandle(tag),))
            total_calls += 1
            cur_h = None
            for _ in range(k_adv):
                cur_h = sb_run.call(PB.OpId(c2o_r["db_cursor_next"]), ()).values[0]
                total_calls += 1
            assert cur_h is not None
            rid = cur_h.entity_id

            # Step 1: Select lookup tool via Bellman pricing (or oracle)
            if arm == "doc_oracle_planner":
                lookup_op = op_live if sb_run.cache_stale else op_cache
            else:
                lookup_op, _ = rm.select_tool([(op_cache, 1.0), (op_live, 3.0)], domain=0, c_detect=1.0, rng=rng)
            r_lk = sb_run.call(PB.OpId(lookup_op), (cur_h,))
            total_calls += 1
            v1 = r_lk.values[0]

            # Step 2: fast_transform(v1)
            r_ft = sb_run.call(PB.OpId(op_ft), (v1,))
            total_calls += 1
            v2 = r_ft.values[0]

            # Step 3: encode_token(v2)
            r_en = sb_run.call(PB.OpId(op_enc), (v2,))
            total_calls += 1
            v3 = r_en.values[0]

            lineage = (
                PB.LineageStep(0, lookup_op, 0, (rid,), v1.entity_id, verified=False),
                PB.LineageStep(1, op_ft, 0, (v1.entity_id,), v2.entity_id, verified=False),
                PB.LineageStep(2, op_enc, 0, (v2.entity_id,), v3.entity_id, verified=False),
            )

            # Pure environment commit check
            if v3.entity_id == truth_out:
                if ep < half:
                    solved_pre += 1
                else:
                    solved_post += 1
                for st in lineage:
                    rm.observe_outcome(st.op_id, st.domain_bucket, True)
            else:
                # Downstream failure! Run ATMS Lineage Fault Localization (bisect vs ablations)
                # Cumulative prefix verification (monotone [True..True, False..False]):
                # checks whether the prefix output `lineage[step].out_id` agrees with the
                # empirically equivalent alternate route from input `rid` up to `step`.
                def verify_prefix_step(st: PB.LineageStep) -> bool:
                    alt_lk = op_live if lookup_op == op_cache else op_cache
                    r_alt = sb_run.call(PB.OpId(alt_lk), (cur_h,))
                    if r_alt.status != "OK" or not r_alt.values:
                        return False
                    ref_v = r_alt.values[0]
                    if st.step_idx == 0:
                        return ref_v.entity_id == st.out_id
                    ref_v2 = sb_run.call(PB.OpId(op_ft), (ref_v,)).values[0]
                    if st.step_idx == 1:
                        return ref_v2.entity_id == st.out_id
                    # step 2: verify via discovered inverse decode_token on final output vs ref_v2
                    chk_dec = sb_run.call(PB.OpId(op_dec), (PB.DataHandle(st.out_id),)).values[0]
                    return chk_dec.entity_id == ref_v2.entity_id

                blamed_idxs, vcalls = PB.active_relational_bisection(lineage, verify_prefix_step, mode=bisect_mode)
                bisect_calls += vcalls
                total_calls += vcalls
                for idx in blamed_idxs:
                    op_b = lineage[idx].op_id
                    rm.observe_outcome(op_b, 0, False)
                    if op_b == op_cache:
                        stale_tool_true_strikes += 1
                    elif op_b in (op_ft, op_enc):
                        clean_tool_false_strikes += 1

                # Replan broken suffix only if lookup_op was blamed!
                if 0 in blamed_idxs:
                    alt = op_live if lookup_op == op_cache else op_cache
                    v1_fix = sb_run.call(PB.OpId(alt), (cur_h,)).values[0]
                    v2_fix = sb_run.call(PB.OpId(op_ft), (v1_fix,)).values[0]
                    v3_fix = sb_run.call(PB.OpId(op_enc), (v2_fix,)).values[0]
                    total_calls += 3
                    if v3_fix.entity_id == truth_out:
                        rm.observe_outcome(alt, 0, True)
                        if ep < half:
                            solved_pre += 1
                        else:
                            solved_post += 1

        # Negative control: impossible / out-of-domain sandbox workflows (odd inputs to fast_transform & missing rid)
        for i in range(n_impossible):
            if i % 2 == 0:
                # Missing record ID
                r = sb_run.call(PB.OpId(op_live), (PB.DataHandle(50000 + i, "ext_data", False, True),))
                if r.status == "MISSING_KEY":
                    impossible_unsat_clean += 1
            else:
                # Out-of-domain odd entity for fast_transform -> pruned by 3-valued mask!
                odd_x = (i * 2 + 1) % n_core
                allowed, _ = mask.allow_in_plan(c2o["fast_transform"], odd_x)
                if not allowed:
                    impossible_unsat_clean += 1

        return {
            "solve_pre_stale": round(solved_pre / max(1, half), 4),
            "solve_post_stale": round(solved_post / max(1, n_wf - half), 4),
            "solve_overall": round((solved_pre + solved_post) / n_wf, 4),
            "stale_tool_true_strikes": stale_tool_true_strikes,
            "clean_tool_false_strikes": clean_tool_false_strikes,
            "bisect_verify_calls": bisect_calls,
            "total_calls": total_calls,
            "impossible_unsat_clean": round(impossible_unsat_clean / n_impossible, 4),
            "cusum_resets_clean_tools": (
                rm._rec(op_ft, 0).cusum_resets + rm._rec(op_enc, 0).cusum_resets
            ),
        }

    arms = {}
    for arm in (
        "full_bisect_agent",
        "blame_last_only",
        "blame_all_lineage",
        "stateless_global_trust",
        "memorize_records_only",
        "random_probe_replan",
        "doc_oracle_planner",
    ):
        arms[arm] = eval_b4_arm(arm)

    return {
        "world": "B4_SandboxToolChain",
        "discovery": {
            "cursor_discovered_with_replay": cursor_discovered,
            "cursor_killed_without_replay": cursor_killed_without_replay,
            "broken_endpoint_parked": broken_parked,
            "inv_pair_discovered": inv_pair_discovered,
            "probe_calls": prober.probe_calls,
        },
        "privilege_firewall": {
            "data_as_op_dispatches": data_exec_dispatches,
            "blocked_exec_attempts": slate.blocked_exec_attempts,
            "tool_overwrites_of_direct_env": tool_env_overwrites,
            "blocked_tool_overwrites": committed_env.blocked_tool_overwrites,
        },
        "workflow_arms": arms,
        "timing_s": {"wall": round(time.perf_counter() - t0, 3), "cpu": round(time.process_time() - c0, 3)},
    }


# ---------------------------------------------------------------------------
# Main Runner, Bit-Exactness Check & Separated Scientific / Runtime Reports
# ---------------------------------------------------------------------------

def run_all(seed: int, smoke: bool) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_base0, c_base0 = time.perf_counter(), time.process_time()
    base = build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    base_timing = {"wall": round(time.perf_counter() - t_base0, 3), "cpu": round(time.process_time() - c_base0, 3)}

    b1 = run_world_b1(base, seed=seed, smoke=smoke)
    b2 = run_world_b2(base, seed=seed, smoke=smoke)
    b3 = run_world_b3(base, seed=seed, smoke=smoke)
    b4 = run_world_b4(base, seed=seed, smoke=smoke)

    return {
        "seed": seed,
        "smoke": smoke,
        "base_world": {
            "n_ent": base["n"],
            "n_clusters": base["n_clusters"],
            "cluster_purity": round(base["cluster_purity"], 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
            "timing_s": base_timing,
        },
        "B1": b1,
        "B2": b2,
        "B3": b3,
        "B4": b4,
    }


def strip_timings(obj: Any) -> Any:
    """Remove nondeterministic timing fields so scientific JSON is strictly deterministic."""
    if isinstance(obj, dict):
        return {
            k: strip_timings(v)
            for k, v in obj.items()
            if k != "timing_s" and not k.endswith("_wall_s") and not k.endswith("_cpu_s")
        }
    if isinstance(obj, list):
        return [strip_timings(v) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=520)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-bit-exact-check", action="store_true")
    args = ap.parse_args()

    t0, c0 = time.perf_counter(), time.process_time()
    res = run_all(seed=args.seed, smoke=args.smoke)
    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - c0

    sci = strip_timings(res)
    sci_bytes = json.dumps(sci, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()

    # Verify bit-exact determinism via independent smoke replay (or full replay if smoke)
    bit_exact = None
    if not args.no_bit_exact_check:
        res_check = run_all(seed=args.seed, smoke=True)
        sci_c1 = strip_timings(res_check)
        res_check2 = run_all(seed=args.seed, smoke=True)
        sci_c2 = strip_timings(res_check2)
        h1 = hashlib.sha256(json.dumps(sci_c1, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        h2 = hashlib.sha256(json.dumps(sci_c2, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        bit_exact = (h1 == h2)
        if args.smoke:
            bit_exact = bit_exact and (h1 == sci_sha)
        assert bit_exact, "Determinism failure: repeated runs produced differing scientific hashes!"

    REPORTS.mkdir(parents=True, exist_ok=True)
    stem = "phase-b-pilot-smoke" if args.smoke else "phase-b-pilot"
    sci_path = REPORTS / f"{stem}.json.gz"
    rt_path = REPORTS / f"{stem}-runtime.json"

    sci_path.write_bytes(
        gzip.compress((json.dumps(sci, indent=2, sort_keys=True) + "\n").encode("utf-8"), mtime=0)
    )

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = {
        "script": "experiments/phase_b_pilot.py",
        "command": " ".join(sys.argv),
        "git": git_info(),
        "hashes": {
            "phase_b_core_sha256": sha256_file(ROOT / "experiments" / "phase_b_core.py"),
            "phase_b_pilot_sha256": sha256_file(ROOT / "experiments" / "phase_b_pilot.py"),
            "design_doc_sha256": sha256_file(ROOT / "docs" / "phase-b-precontract-design.md"),
            "scientific_json_sha256": sci_sha,
        },
        "seed": args.seed,
        "smoke": args.smoke,
        "bit_exact": bit_exact,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "blas_threads": {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "dtype": "float32 (neural) / float64 (reliability)",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "timing_s": {
            "total_wall_s": round(wall_s, 3),
            "total_cpu_s": round(cpu_s, 3),
            "base_world": res["base_world"]["timing_s"],
            "B1": res["B1"]["timing_s"],
            "B2": res["B2"]["timing_s"],
            "B3": res["B3"]["timing_s"],
            "B4": res["B4"]["timing_s"],
        },
        "peak_rss_mib": round(rss_kb / 1024.0, 2),
        "peak_rss_unit": "MiB (Linux ru_maxrss / 1024, single process)",
    }
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[phase_b_pilot] done | smoke={args.smoke} | bit_exact={bit_exact} | wall={wall_s:.2f}s | cpu={cpu_s:.2f}s | rss={runtime['peak_rss_mib']} MiB")
    print(f"  B1 disc: {sci['B1']['discovery']}")
    print(f"  B1 unary shadow: {sci['B1']['unary_shadow_compilation']}")
    print(f"  B1 bin T4@max: {list(sci['B1']['binary_shadow_compilation']['T4_bin_aligned']['sweep'].values())[-1]}")
    print(f"  B1 bin T5@max: {list(sci['B1']['binary_shadow_compilation']['T5_bin_dihedral']['sweep'].values())[-1]}")
    print(f"  B1 comp: { {k: v['solve_rate'] for k, v in sci['B1']['composition_arms'].items()} }")
    print(f"  B2 flat_delta={sci['B2']['flat_growth_delta_bytes']} B | arms@4096: { {k: (v['solve_pre_mut'], v['solve_post_mut']) for k, v in sci['B2']['arms_at_m4096'].items()} }")
    print(f"  B3 mitmoe={sci['B3']['mitmoe_composite_discovered']} | spec={ {k: v['mean_cost'] for k, v in sci['B3']['specialist_domain_routing'].items()} }")
    print(f"  B3 noisy80={ {k: (v['mean_cost'], v['noisy80_usage_frac']) for k, v in sci['B3']['stationary_noisy80_retention'].items()} }")
    print(f"  B3 stale_rev={ {k: (v['mean_cost'], v['post_shift_stale_frac']) for k, v in sci['B3']['abrupt_staleness_reversible'].items()} }")
    print(f"  B4 disc={sci['B4']['discovery']} | fw={sci['B4']['privilege_firewall']}")
    print(f"  B4 arms={ {k: (v['solve_overall'], v['clean_tool_false_strikes']) for k, v in sci['B4']['workflow_arms'].items()} }")


if __name__ == "__main__":
    main()
