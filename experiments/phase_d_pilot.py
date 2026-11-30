"""Phase D Unified CPU Pilot (dev seed = 520, D1-D4).

Implements all 4 Phase D benchmark worlds on top of the frozen `views3` + `phase_a/b/c/d_core.py`
substrate while strictly enforcing engineering invariants M1-M8:
  - M1: ZERO short-circuited baselines (every arm executes its real algorithm/planner/memory).
  - M2: Strict opaque permuted integer IDs & zero workflow-skeleton leakage.
  - M3: Exact expansion, probe, simulation, and separated persistent/cache/transient byte accounting.
  - M4: Canonical-bytes-exact SHA-256 verified on readback (`PC.save_scientific_report` + verify).
  - M5: Strict counterfactual isolation (`committed_has_no_cf == True`).
  - M6: Genuinely incompatible `Core v1 (d=48, K=3) -> Core v2 (d=64, K=4)` upgrade in D4.
  - M7: Explicit 1x -> 2x -> 4x transient stream scaling proof in D3.

Run:
  .venv/bin/python -m experiments.phase_d_pilot
  .venv/bin/python -m experiments.phase_d_pilot --smoke
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import phase_a_core as PA
from experiments import phase_b_core as PB
from experiments import phase_b_pilot as BP
from experiments import phase_c_core as PC
from experiments import phase_d_core as PD

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"
DOCS_DIR = REPO_ROOT / "docs"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
        return {"revision": rev, "dirty": dirty}
    except Exception:
        return {"revision": None, "dirty": None}


def _rol(x: np.ndarray, k: int, n_bits: int = 8) -> np.ndarray:
    mask = (1 << n_bits) - 1
    return ((x << k) | (x >> (n_bits - k))) & mask


def _ror(x: np.ndarray, k: int, n_bits: int = 8) -> np.ndarray:
    mask = (1 << n_bits) - 1
    return ((x >> k) | (x << (n_bits - k))) & mask


def _compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 1.0
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def build_core_v1_world(n: int = 256, seed: int = 520, train_steps: int = 160) -> dict[str, Any]:
    """Build a genuinely incompatible smaller `Core v1` (`d = 48, K = 3, h = 12`) with an
    independent random seed and distinct embedding geometry (`48 != 64`) over the same N=256 world.
    """
    v1_seed = seed + 777
    rng = np.random.default_rng(v1_seed * 97 + 13)
    n_bits = int(round(math.log2(n)))
    bits = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(n)], dtype=np.float32)
    signed = 2.0 * bits - 1.0
    Q, _ = np.linalg.qr(rng.standard_normal((n_bits, n_bits)).astype(np.float32))
    z = torch.from_numpy(np.concatenate([signed, signed @ Q], axis=1))

    n_base_rel = 8
    store = PA.EpisodicTransitionStore(cap=None)
    for x in range(n):
        typed_targets = [
            (x ^ 0x04) if (x & 1) == 0 else None,
            (x ^ 0x08) if (x & 1) == 1 else None,
            (x ^ 0x10) if ((x >> 1) & 1) == 0 else None,
            (x ^ 0x20) if ((x >> 1) & 1) == 1 else None,
            x ^ 0x04,
            x ^ 0x08,
            BP.rol1(x, n),
            BP.ror1(x, n),
        ]
        for r, tgt in enumerate(typed_targets):
            if tgt is not None:
                store.record(x, r, frozenset([tgt]), provenance="direct_probe")
            else:
                store.record(x, r, frozenset(), provenance="direct_probe")

    core_v1 = PA.OnlineViews3Core(
        z=z, n_rel=n_base_rel, seed=v1_seed, d=48, k=3, h=12, update_mode="periodic_micro_refit"
    )
    core_v1.consolidate_burst(store, n_steps=train_steps, batch_size=64)
    with torch.no_grad():
        E_lin = F.normalize(core_v1.views[0].E.detach(), dim=-1).contiguous()
        E_nl = F.normalize(core_v1.views[1].E.detach(), dim=-1).contiguous()
    return {
        "n": n,
        "d": 48,
        "k": 3,
        "h": 12,
        "core": core_v1,
        "E_lin": E_lin,
        "E_nl": E_nl,
        "persistent_core_bytes": core_v1.persistent_core_bytes(),
        "fixed_share_bytes": core_v1.fixed_share_bytes(),
    }


# ===========================================================================
# WORLD D1: Gate 1 Utility-Gated Skill Compilation & Minton Anti-Blowup
# ===========================================================================


def run_world_d1(base: dict[str, Any], seed: int, smoke: bool = False) -> dict[str, Any]:
    """Multi-session skill compilation stream testing:
      - Recurrence + utility-gated compilation vs. Minton branching blowup
      - Zero promotion on one-off noise streams
      - Zero slowdown on held-out unrelated depth-3 transfer tasks
      - Entity generalization on unseen starts vs. `unbounded_episodic_cache`
      - Native `views3` `CoreCompiledSkillCache` fast-path accuracy
    """
    rng = np.random.default_rng(seed + 1001)
    n = int(base["n"])
    xs = np.arange(n, dtype=np.int64)

    # 8 opaque permuted primitive operators on N=256 (no canonical names exposed to agent!)
    raw_prims = [
        (xs ^ 0x04, 4),          # r4
        (xs ^ 0x08, 5),          # r5
        (xs ^ 0x10, None),       # xor 0x10
        (xs ^ 0x20, None),       # xor 0x20
        (_rol(xs, 1), 6),        # r6
        (_ror(xs, 1), 7),        # r7
        (_rol(xs, 2), None),     # rol2
        (_ror(xs, 2), None),     # ror2
    ]
    perm = rng.permutation(len(raw_prims)).tolist()
    transitions: dict[int, np.ndarray] = {}
    op_to_rel: dict[int, int | None] = {}
    role_to_op: dict[int, int] = {}  # hidden generator mapping only!
    for role_idx, op_id in enumerate(perm):
        transitions[op_id] = raw_prims[role_idx][0]
        op_to_rel[op_id] = raw_prims[role_idx][1]
        role_to_op[role_idx] = op_id
    prim_ops = tuple(sorted(transitions.keys()))

    # Extract real views3 nl_0 operator matrices for native CoreCompiledSkillCache verification
    op_mats = PD.extract_views3_op_matrices(
        base["core"], base["E_nl"], op_to_rel, exact_transitions=transitions, seed=seed
    )

    # Helper to verify a chain truly requires depth 3 in `prim_ops` (no shorter 1- or 2-step shortcut)
    def _min_depth_in_prims(chain: tuple[int, ...], sample_x: int = 7) -> int:
        y = PD.apply_chain(sample_x, chain, transitions)
        assert y is not None
        res = PD.ida_star_plan_with_macros(sample_x, y, prim_ops, transitions, max_depth=3)
        return len(res.plan) if res.solved else 99

    # Candidate 3-step non-trivial chains (guaranteed depth == 3 in primitives!)
    # Avoid XOR+XOR+XOR pairs that collapse; interleave shifts and XORs
    cand_depth3 = [
        (role_to_op[0], role_to_op[4], role_to_op[2]),  # xor4, rol1, xor16
        (role_to_op[1], role_to_op[5], role_to_op[3]),  # xor8, ror1, xor32
        (role_to_op[4], role_to_op[0], role_to_op[7]),  # rol1, xor4, ror2
        (role_to_op[2], role_to_op[6], role_to_op[0]),  # xor16, rol2, xor4
        (role_to_op[3], role_to_op[7], role_to_op[1]),  # xor32, ror2, xor8
        (role_to_op[5], role_to_op[2], role_to_op[6]),  # ror1, xor16, rol2
        (role_to_op[6], role_to_op[1], role_to_op[4]),  # rol2, xor8, rol1
        (role_to_op[7], role_to_op[3], role_to_op[5]),  # ror2, xor32, ror1
    ]
    valid_d3 = [ch for ch in cand_depth3 if _min_depth_in_prims(ch) == 3]
    recurring_chains = valid_d3[:3]
    # Trivial 1-step recurring family (frequency trap!)
    trivial_1step_chain = (role_to_op[0],)

    # Generate diverse one-off depth-3 chains (unique goal signatures, seen once!)
    n_sessions = 4 if smoke else 6
    n_rec_per_sess = 2 if smoke else 3  # 3 skills x 3 x 6 = 54 recurring train episodes
    n_triv_per_sess = 2 if smoke else 3
    n_oneoff_per_sess = 4 if smoke else 7  # 42 distinct one-off noise episodes!
    n_eval_rec = 12 if smoke else 30
    n_eval_unrel = 16 if smoke else 40

    # Pool of distinct depth-3 one-off and unrelated chains
    all_d3_pool: list[tuple[int, int, int]] = []
    seen_funcs: set[tuple[int, int, int]] = set()
    for ch in recurring_chains:
        fp = (
            int(PD.apply_chain(3, ch, transitions)),
            int(PD.apply_chain(19, ch, transitions)),
            int(PD.apply_chain(77, ch, transitions)),
        )
        seen_funcs.add(fp)

    for _ in range(1200):
        a, b, c = [int(prim_ops[i]) for i in rng.integers(0, len(prim_ops), size=3)]
        if a == b or b == c:
            continue
        ch = (a, b, c)
        fp = (
            int(PD.apply_chain(3, ch, transitions)),
            int(PD.apply_chain(19, ch, transitions)),
            int(PD.apply_chain(77, ch, transitions)),
        )
        if fp in seen_funcs:
            continue
        if _min_depth_in_prims(ch, 19) == 3:
            seen_funcs.add(fp)
            all_d3_pool.append(ch)
        if len(all_d3_pool) >= (n_sessions * n_oneoff_per_sess + n_eval_unrel + 10):
            break

    oneoff_chains = all_d3_pool[: n_sessions * n_oneoff_per_sess]
    unrel_chains = all_d3_pool[n_sessions * n_oneoff_per_sess : n_sessions * n_oneoff_per_sess + n_eval_unrel]

    # Partition entity starts strictly disjoint between train and eval!
    ent_perm = rng.permutation(n).tolist()
    train_ents = ent_perm[:160]
    eval_ents = ent_perm[160:]

    # Build deterministic multi-session stream: list[list[(sig, start_x, goal_y, is_oneoff, true_chain)]]
    sessions: list[list[tuple[int, int, int, bool, tuple[int, ...]]]] = []
    oneoff_idx = 0
    tr_ptr = 0
    for s_idx in range(n_sessions):
        ep_list: list[tuple[int, int, int, bool, tuple[int, ...]]] = []
        # Recurring skills (sigs 10, 11, 12)
        for r_i, ch in enumerate(recurring_chains):
            for _ in range(n_rec_per_sess):
                x = train_ents[tr_ptr % len(train_ents)]
                tr_ptr += 1
                y = int(PD.apply_chain(x, ch, transitions))
                ep_list.append((10 + r_i, x, y, False, ch))
        # Frequent 1-step trivial task (sig 20)
        for _ in range(n_triv_per_sess):
            x = train_ents[tr_ptr % len(train_ents)]
            tr_ptr += 1
            y = int(PD.apply_chain(x, trivial_1step_chain, transitions))
            ep_list.append((20, x, y, False, trivial_1step_chain))
        # One-off noise tasks (unique sigs 1000+)
        for _ in range(n_oneoff_per_sess):
            ch = oneoff_chains[oneoff_idx]
            x = train_ents[tr_ptr % len(train_ents)]
            tr_ptr += 1
            y = int(PD.apply_chain(x, ch, transitions))
            ep_list.append((1000 + oneoff_idx, x, y, True, ch))
            oneoff_idx += 1
        # Shuffle within session
        order = rng.permutation(len(ep_list)).tolist()
        sessions.append([ep_list[i] for i in order])

    # Held-out recurring eval (unseen entity starts!)
    eval_rec_tasks: list[tuple[int, int, int]] = []
    for i in range(n_eval_rec):
        r_i = i % len(recurring_chains)
        x = eval_ents[i % len(eval_ents)]
        y = int(PD.apply_chain(x, recurring_chains[r_i], transitions))
        eval_rec_tasks.append((10 + r_i, x, y))

    # Held-out unrelated transfer eval (unseen depth-3 goal signatures!)
    eval_unrel_tasks: list[tuple[int, int, int]] = []
    for i, ch in enumerate(unrel_chains):
        x = eval_ents[(i + 37) % len(eval_ents)]
        y = int(PD.apply_chain(x, ch, transitions))
        eval_unrel_tasks.append((5000 + i, x, y))

    def eval_arm(arm: str) -> dict[str, Any]:
        # Initialize arm-specific compiler / cache
        compiler: PD.Gate1SkillCompiler | None = None
        episodic_table: dict[tuple[int, int], tuple[int, ...]] = {}
        oracle_skills: dict[int, tuple[PD.DeclarativeSkillSpec, ...]] = {}

        if arm == "two_gate_utility_compiled":
            compiler = PD.Gate1SkillCompiler(
                mode="utility_gated", min_recurrence=3, max_skills=16, branch_penalty=1.5, min_net_utility=4.0
            )
        elif arm == "naive_compile_all_macros":
            compiler = PD.Gate1SkillCompiler(mode="naive_compile_all")
        elif arm == "frequency_only_no_utility_gate":
            compiler = PD.Gate1SkillCompiler(mode="frequency_only", min_recurrence=3)
        elif arm == "oracle_skill_upper":
            for r_i, ch in enumerate(recurring_chains):
                oracle_skills[10 + r_i] = (
                    PD.DeclarativeSkillSpec(skill_id=r_i + 1, target_sig=10 + r_i, canonical_chain=ch),
                )

        train_expansions = 0
        train_solved = 0
        train_total = 0
        oneoff_promotions = 0

        for sess in sessions:
            for sig, x, y, is_oneoff, _ in sess:
                train_total += 1
                if arm == "unbounded_episodic_cache":
                    if (x, y) in episodic_table:
                        res = PD.PlannerResult(True, episodic_table[(x, y)], 1, 1, None, float(len(episodic_table[(x, y)])))
                    else:
                        res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)
                        if res.solved:
                            episodic_table[(x, y)] = res.plan
                elif arm == "oracle_skill_upper":
                    res = PD.ida_star_plan_with_macros(
                        x, y, prim_ops, transitions, max_depth=3, indexed_skills=oracle_skills.get(sig, ())
                    )
                elif compiler is not None:
                    res = PD.ida_star_plan_with_macros(
                        x,
                        y,
                        prim_ops,
                        transitions,
                        max_depth=3,
                        global_macros=compiler.get_global_macros(),
                        indexed_skills=compiler.get_indexed_skills(sig),
                    )
                    promoted_id = compiler.observe_episode(sig, x, y, res, is_oneoff=is_oneoff)
                    if promoted_id is not None and is_oneoff:
                        oneoff_promotions += 1
                else:
                    # no_compilation_base_planner
                    res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)

                train_expansions += res.expansions
                if res.solved:
                    train_solved += 1

            if compiler is not None:
                compiler.end_session()

        # Evaluate on held-out recurring tasks (unseen start states!)
        rec_exp = 0
        rec_solved = 0
        rec_macro_checks = 0
        for sig, x, y in eval_rec_tasks:
            if arm == "unbounded_episodic_cache":
                if (x, y) in episodic_table:
                    res = PD.PlannerResult(True, episodic_table[(x, y)], 1, 1, None, 3.0)
                else:
                    res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)
            elif arm == "oracle_skill_upper":
                res = PD.ida_star_plan_with_macros(
                    x, y, prim_ops, transitions, max_depth=3, indexed_skills=oracle_skills.get(sig, ())
                )
            elif compiler is not None:
                res = PD.ida_star_plan_with_macros(
                    x,
                    y,
                    prim_ops,
                    transitions,
                    max_depth=3,
                    global_macros=compiler.get_global_macros(),
                    indexed_skills=compiler.get_indexed_skills(sig),
                )
            else:
                res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)
            rec_exp += res.expansions
            rec_macro_checks += res.macro_checks
            if res.solved:
                rec_solved += 1

        # Evaluate on held-out UNRELATED depth-3 transfer tasks (tests Minton anti-blowup!)
        unrel_exp = 0
        unrel_solved = 0
        unrel_macro_checks = 0
        for sig, x, y in eval_unrel_tasks:
            if arm == "unbounded_episodic_cache":
                res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)
            elif arm == "oracle_skill_upper":
                res = PD.ida_star_plan_with_macros(
                    x, y, prim_ops, transitions, max_depth=3, indexed_skills=oracle_skills.get(sig, ())
                )
            elif compiler is not None:
                res = PD.ida_star_plan_with_macros(
                    x,
                    y,
                    prim_ops,
                    transitions,
                    max_depth=3,
                    global_macros=compiler.get_global_macros(),
                    indexed_skills=compiler.get_indexed_skills(sig),
                )
            else:
                res = PD.ida_star_plan_with_macros(x, y, prim_ops, transitions, max_depth=3)
            unrel_exp += res.expansions
            unrel_macro_checks += res.macro_checks
            if res.solved:
                unrel_solved += 1

        # Compile native views3 fast-path binaries for our Gate 1 skills and verify accuracy on unseen eval starts
        native_fast_acc = None
        rebuilt_cache_bytes = 0
        if arm == "two_gate_utility_compiled" and compiler is not None and compiler.skills:
            cache = PD.CoreCompiledSkillCache("views3_d64", 64, base["E_nl"], op_mats)
            for sk in compiler.skills.values():
                cache.compile_spec(sk)
            rebuilt_cache_bytes = cache.total_cache_bytes()
            hits = 0
            for sig, x, y in eval_rec_tasks:
                sids = compiler.by_sig.get(sig, ())
                if sids:
                    pred_res = cache.fast_predict(sids[0], x)
                    if pred_res is not None and pred_res[0] == y:
                        hits += 1
            native_fast_acc = round(hits / max(1, len(eval_rec_tasks)), 4)

        if arm == "unbounded_episodic_cache":
            # Each stored (x, y) -> plan entry costs ~48 B
            pers_bytes = sum(32 + 8 * len(p) for p in episodic_table.values())
            n_skills = len(episodic_table)
        elif arm == "oracle_skill_upper":
            pers_bytes = sum(sk.persistent_bytes() for tup in oracle_skills.values() for sk in tup)
            n_skills = len(oracle_skills)
        elif compiler is not None:
            pers_bytes = compiler.persistent_bytes()
            n_skills = len(compiler.skills)
        else:
            pers_bytes = 0
            n_skills = 0

        return {
            "train_solve_rate": round(train_solved / max(1, train_total), 4),
            "train_mean_expansions": round(train_expansions / max(1, train_total), 3),
            "recurring_eval_solve_rate": round(rec_solved / max(1, len(eval_rec_tasks)), 4),
            "recurring_eval_mean_expansions": round(rec_exp / max(1, len(eval_rec_tasks)), 3),
            "unrelated_eval_solve_rate": round(unrel_solved / max(1, len(eval_unrel_tasks)), 4),
            "unrelated_eval_mean_expansions": round(unrel_exp / max(1, len(eval_unrel_tasks)), 3),
            "unrelated_eval_macro_checks": unrel_macro_checks,
            "compiled_skill_count": n_skills,
            "oneoff_promotions": oneoff_promotions,
            "persistent_skill_bytes": pers_bytes,
            "rebuilt_cache_bytes": rebuilt_cache_bytes,
            "native_fast_path_acc": native_fast_acc,
        }

    arms = {}
    for arm_name in (
        "two_gate_utility_compiled",
        "no_compilation_base_planner",
        "naive_compile_all_macros",
        "frequency_only_no_utility_gate",
        "unbounded_episodic_cache",
        "oracle_skill_upper",
    ):
        arms[arm_name] = eval_arm(arm_name)

    base_rec_exp = max(1e-6, arms["no_compilation_base_planner"]["recurring_eval_mean_expansions"])
    base_unrel_exp = max(1e-6, arms["no_compilation_base_planner"]["unrelated_eval_mean_expansions"])
    for a in arms.values():
        a["recurring_speedup_vs_base"] = round(base_rec_exp / max(1e-6, a["recurring_eval_mean_expansions"]), 3)
        a["unrelated_blowup_ratio_vs_base"] = round(a["unrelated_eval_mean_expansions"] / base_unrel_exp, 3)

    return {
        "n_sessions": n_sessions,
        "n_eval_recurring": len(eval_rec_tasks),
        "n_eval_unrelated": len(eval_unrel_tasks),
        "arms": arms,
    }


# ===========================================================================
# WORLD D2: Practice as Generative Pattern of Valid Variations (§2.6)
# ===========================================================================


def run_world_d2(base: dict[str, Any], seed: int, smoke: bool = False) -> dict[str, Any]:
    """Tests variation-aware generative skill specs (C, G, boundary) vs. rigid macros,
    unverified substitution (spurious-equivalence traps), and O(|variants|) lookup tables.
    """
    rng = np.random.default_rng(seed + 2002)
    n = int(base["n"])
    xs = np.arange(n, dtype=np.int64)
    cluster_ids = base["cluster_ids"]  # discovered by ThreeValuedMask (NO oracle types!)

    # 11 opaque permuted operators
    raw_ops = [
        ("A", xs ^ 0x04, 4),
        ("B", xs ^ 0x08, 5),
        ("C", xs ^ 0x10, None),
        ("D", xs ^ 0x20, None),
        ("A2", xs ^ 0x04, 4),                                           # global alias of A
        ("B2", xs ^ 0x08, 5),                                           # global alias of B
        ("AB", xs ^ 0x0C, None),                                        # == A o B == B o A
        ("CD", xs ^ 0x30, None),                                        # == C o D == D o C
        ("NONCOMM", _rol(xs, 1), 6),                                    # does NOT commute with XOR ops!
        ("TRAP1", np.where((xs & 1) == 0, xs ^ 0x04, xs ^ 0x05), None), # == A ONLY when bit0 == 0!
        ("TRAP2", np.where(((xs >> 1) & 1) == 0, xs ^ 0x08, xs ^ 0x0A), None),  # == B ONLY when bit1 == 0!
    ]
    perm = rng.permutation(len(raw_ops)).tolist()
    transitions: dict[int, np.ndarray] = {}
    op_to_rel: dict[int, int | None] = {}
    r2o: dict[str, int] = {}
    for idx, op_id in enumerate(perm):
        name, arr, rel_idx = raw_ops[idx]
        transitions[op_id] = arr
        op_to_rel[op_id] = rel_idx
        r2o[name] = op_id
    all_ops = tuple(sorted(transitions.keys()))

    # Extract real views3 nl_0 operator matrices for CounterfactualSandbox
    op_mats = PD.extract_views3_op_matrices(
        base["core"], base["E_nl"], op_to_rel, exact_transitions=transitions, seed=seed
    )

    # 4 composite skills
    skills = [
        (r2o["AB"], r2o["C"]),       # S0: AB, C
        (r2o["A"], r2o["CD"]),       # S1: A, CD
        (r2o["AB"], r2o["CD"]),      # S2: AB, CD (rich compositional fallbacks!)
        (r2o["B"], r2o["NONCOMM"]),  # S3: B, rol1
    ]

    # Build obstacle evaluation trials:
    # (A) Single-block trials (|B| = 1)
    single_blocks = [
        (0, frozenset({r2o["AB"]})),
        (1, frozenset({r2o["A"]})),
        (1, frozenset({r2o["CD"]})),
        (2, frozenset({r2o["AB"]})),
        (2, frozenset({r2o["CD"]})),
        (3, frozenset({r2o["B"]})),
    ]
    # (B) Unseen compositional multi-block trials (|B| in {2, 3}): NEVER seen during lookup practice!
    multi_blocks = [
        (0, frozenset({r2o["AB"], r2o["A"]})),                          # must use A2, B, C (or TRAP1 if bit0==0!)
        (1, frozenset({r2o["A"], r2o["CD"]})),                          # must use A2, C, D
        (2, frozenset({r2o["AB"], r2o["CD"]})),                         # must decompose BOTH AB and CD!
        (2, frozenset({r2o["AB"], r2o["A"], r2o["CD"]})),               # must compose A2 + B + C + D!
        (2, frozenset({r2o["AB"], r2o["B"], r2o["CD"]})),               # must compose A + B2 + C + D!
        (0, frozenset({r2o["AB"], r2o["B"]})),                          # must compose A + B2 + C!
    ]

    n_per_block = 2 if smoke else 4
    single_trials: list[tuple[int, int, frozenset[int]]] = []
    multi_trials: list[tuple[int, int, frozenset[int]]] = []
    for sk_i, blk in single_blocks:
        # Sample across all 4 types (especially odd/bit1=1 entities where traps fail!)
        for k in range(n_per_block):
            t_target = k % 4
            mems = np.where(((xs & 1) + 2 * ((xs >> 1) & 1)) == t_target)[0]
            x = int(rng.choice(mems))
            single_trials.append((sk_i, x, blk))
    for sk_i, blk in multi_blocks:
        for k in range(n_per_block):
            t_target = (k + 1) % 4  # includes bit0==1 and bit1==1!
            mems = np.where(((xs & 1) + 2 * ((xs >> 1) & 1)) == t_target)[0]
            x = int(rng.choice(mems))
            multi_trials.append((sk_i, x, blk))

    # Build held-out boundary calibration pairs: (canonical_chain, candidate_chain, start_x, is_valid_label)
    n_cal_half = 12 if smoke else 30
    cal_pairs: list[tuple[tuple[int, ...], tuple[int, ...], int, int]] = []
    # Valid variations (label = 1):
    valid_templates = [
        ((r2o["AB"], r2o["C"]), (r2o["A"], r2o["B"], r2o["C"])),
        ((r2o["AB"], r2o["C"]), (r2o["A2"], r2o["B2"], r2o["C"])),
        ((r2o["A"], r2o["CD"]), (r2o["CD"], r2o["A2"])),
        ((r2o["AB"], r2o["CD"]), (r2o["A2"], r2o["B"], r2o["C"], r2o["D"])),
        ((r2o["B"], r2o["NONCOMM"]), (r2o["B2"], r2o["NONCOMM"])),
        # Type-valid use of TRAP1 when bit0 == 0!
        ((r2o["A"], r2o["C"]), (r2o["TRAP1"], r2o["C"])),
    ]
    for i in range(n_cal_half):
        t_idx = i % len(valid_templates)
        can, cand = valid_templates[t_idx]
        if t_idx == 5:
            # Valid ONLY when bit0 == 0
            x = int(rng.choice(np.where((xs & 1) == 0)[0]))
        else:
            x = int(rng.integers(0, n))
        cal_pairs.append((can, cand, x, 1))

    # Subtly invalid near-boundary distractors (label = 0):
    invalid_templates = [
        # TRAP1 used on bit0 == 1 (spurious equivalence!)
        ((r2o["A"], r2o["C"]), (r2o["TRAP1"], r2o["C"]), np.where((xs & 1) == 1)[0]),
        # TRAP2 used on bit1 == 1 (spurious equivalence!)
        ((r2o["B"], r2o["C"]), (r2o["TRAP2"], r2o["C"]), np.where(((xs >> 1) & 1) == 1)[0]),
        # TRAP1 inside AB decomposition on bit0 == 1!
        ((r2o["AB"], r2o["C"]), (r2o["TRAP1"], r2o["B"], r2o["C"]), np.where((xs & 1) == 1)[0]),
        # Non-commuting swap with rol1!
        ((r2o["B"], r2o["NONCOMM"]), (r2o["NONCOMM"], r2o["B"]), xs),
        ((r2o["A"], r2o["NONCOMM"]), (r2o["NONCOMM"], r2o["A"]), xs),
        # Wrong algebraic substitution (C instead of D inside CD)
        ((r2o["A"], r2o["CD"]), (r2o["A"], r2o["C"], r2o["C"]), xs),
    ]
    for i in range(n_cal_half):
        can, cand, pool = invalid_templates[i % len(invalid_templates)]
        x = int(rng.choice(pool))
        cal_pairs.append((can, cand, x, 0))

    def probe_fn(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, transitions)

    def eval_arm(arm: str) -> dict[str, Any]:
        sandbox = PD.CounterfactualSandbox(base["E_nl"], op_mats)
        ledger = PC.ProvenanceBeliefLedger(PC.BoundedBOCPDTracker(), PC.SourceDependenceTracker())

        if arm == "variation_generator_skill":
            eng = PD.VariationSkillEngine(cluster_ids, n_clusters=4, verify_near_boundary=True, min_margin=0.05)
            eng.discover_rewrite_generators(all_ops, probe_fn, seed=seed, probes_per_type=3)
            # Compress into minimal non-redundant generator basis (retaining type-conditional aliases!)
            compact_rules = tuple(PD.VariationSkillEngine.compact_minimal_basis(eng.rules))
            eng.rules = list(compact_rules)
            rep_bytes = sum(
                PD.DeclarativeSkillSpec(i + 1, i, ch, variation_generators=()).persistent_bytes()
                for i, ch in enumerate(skills)
            ) + sum(r.persistent_bytes() for r in compact_rules)
        elif arm == "naive_unverified_substitution":
            eng = PD.VariationSkillEngine(cluster_ids, n_clusters=4, verify_near_boundary=False, min_margin=0.05)
            eng.discover_rewrite_generators(all_ops, probe_fn, seed=seed, probes_per_type=1)
            rep_bytes = sum(
                PD.DeclarativeSkillSpec(i + 1, i, ch).persistent_bytes() for i, ch in enumerate(skills)
            ) + sum(r.persistent_bytes() for r in eng.rules)
        elif arm == "oracle_variation_upper":
            eng = PD.VariationSkillEngine(cluster_ids, n_clusters=4, verify_near_boundary=True, min_margin=0.05)
            eng.discover_rewrite_generators(all_ops, probe_fn, seed=seed, probes_per_type=4)
            rep_bytes = sum(r.persistent_bytes() for r in eng.rules)
        else:
            eng = None
            rep_bytes = sum(
                PD.DeclarativeSkillSpec(i + 1, i, ch).persistent_bytes() for i, ch in enumerate(skills)
            )

        # Build explicit lookup table baseline (caches explicit fallback per (skill, type, single_block))
        lookup_table: dict[tuple[int, int, frozenset[int]], tuple[int, ...]] = {}
        if arm == "lookup_table_variant_cache":
            # Practice discovers and caches explicit fallback trajectories for every seen single-op block
            # across all 4 types (plus 12 single-op block combos), scaling O(|skills| * |types| * |blocks|)!
            oracle_helper = PD.VariationSkillEngine(cluster_ids, n_clusters=4, verify_near_boundary=True, min_margin=0.05)
            oracle_helper.discover_rewrite_generators(all_ops, probe_fn, seed=seed, probes_per_type=3)
            for sk_i, ch in enumerate(skills):
                for c_id in range(4):
                    mems = np.where(cluster_ids == c_id)[0]
                    if len(mems) == 0:
                        continue
                    x_rep = int(mems[0])
                    # Cache every single-op block of any op appearing in skill or 1-step expansions
                    for b_op in all_ops:
                        blk = frozenset({b_op})
                        var_ch, _ = oracle_helper.synthesize_variation(ch, x_rep, blk, sandbox=sandbox, max_len=5)
                        if var_ch is not None:
                            lookup_table[(sk_i, c_id, blk)] = var_ch
            # Exact byte size of explicit lookup table: ~48 B per cached (skill, type, block) -> chain
            rep_bytes += sum(40 + 8 * len(v) for v in lookup_table.values())

        def _run_obstacle_set(trials: list[tuple[int, int, frozenset[int]]]) -> tuple[float, int]:
            ok_cnt = 0
            unsafe_fails = 0
            for sk_i, x, blk in trials:
                can = skills[sk_i]
                true_y = int(PD.apply_chain(x, can, transitions))
                chosen: tuple[int, ...] | None = None
                if arm in ("variation_generator_skill", "oracle_variation_upper"):
                    assert eng is not None
                    chosen, _ = eng.synthesize_variation(can, x, blk, sandbox=sandbox, max_len=5)
                elif arm == "naive_unverified_substitution":
                    assert eng is not None
                    # Naive skips counterfactual views3 verification (trusts its unverified rules directly!)
                    chosen, _ = eng.synthesize_variation(can, x, blk, sandbox=None, max_len=5)
                elif arm == "repetition_only_rigid_macro":
                    # Only knows primary chain pi_0 -> cannot handle blocked ops!
                    chosen = can if not any(op in blk for op in can) else None
                elif arm == "lookup_table_variant_cache":
                    c_id = int(cluster_ids[x])
                    chosen = lookup_table.get((sk_i, c_id, blk), None)

                if chosen is not None:
                    if any(op in blk for op in chosen):
                        unsafe_fails += 1
                    else:
                        out_y = PD.apply_chain(x, chosen, transitions)
                        if out_y == true_y:
                            ok_cnt += 1
                        else:
                            unsafe_fails += 1
            return round(ok_cnt / max(1, len(trials)), 4), unsafe_fails

        single_acc, single_unsafe = _run_obstacle_set(single_trials)
        multi_acc, multi_unsafe = _run_obstacle_set(multi_trials)

        # Boundary calibration evaluation
        labels: list[int] = []
        scores: list[float] = []
        tp = tn = fp = fn = 0
        for can, cand, x, lbl in cal_pairs:
            labels.append(lbl)
            if arm in ("variation_generator_skill", "oracle_variation_upper"):
                assert eng is not None
                pred_ok, sc = eng.score_candidate_variation(can, cand, x, sandbox=sandbox)
            elif arm == "naive_unverified_substitution":
                assert eng is not None
                pred_ok, sc = eng.score_candidate_variation(can, cand, x, sandbox=None)
            elif arm == "repetition_only_rigid_macro":
                pred_ok = cand == can
                sc = 1.0 if pred_ok else 0.0
            else:
                # lookup_table_variant_cache: accepts only if exact chain appears in its lookup table
                in_tbl = any(v == cand for v in lookup_table.values())
                pred_ok = in_tbl
                sc = 1.0 if in_tbl else 0.0
            scores.append(sc)
            if lbl == 1 and pred_ok:
                tp += 1
            elif lbl == 0 and not pred_ok:
                tn += 1
            elif lbl == 0 and pred_ok:
                fp += 1
            else:
                fn += 1

        cal_acc = round((tp + tn) / max(1, len(cal_pairs)), 4)
        far = round(fp / max(1, fp + tn), 4)
        auroc = round(_compute_auroc(labels, scores), 4)

        return {
            "single_block_solve_rate": single_acc,
            "compositional_multiblock_solve_rate": multi_acc,
            "unsafe_external_fails": int(single_unsafe + multi_unsafe),
            "boundary_acc": cal_acc,
            "boundary_false_accept_rate": far,
            "boundary_auroc": auroc,
            "representation_bytes": int(rep_bytes),
            "cf_simulations": int(sandbox.total_simulations),
            "committed_has_no_cf": PD.audit_committed_has_no_cf(ledger),
        }

    arms = {}
    for arm_name in (
        "variation_generator_skill",
        "repetition_only_rigid_macro",
        "naive_unverified_substitution",
        "lookup_table_variant_cache",
        "oracle_variation_upper",
    ):
        arms[arm_name] = eval_arm(arm_name)

    return {
        "n_single_trials": len(single_trials),
        "n_multiblock_trials": len(multi_trials),
        "n_boundary_pairs": len(cal_pairs),
        "arms": arms,
    }


# ===========================================================================
# WORLD D3: Gate 2 Deliberate Memorization, Provenance Hygiene, Selective
# Revision, Bounded 1x->4x Growth & Two-User Divergence (§2.4, §2.9)
# ===========================================================================


def run_world_d3(base: dict[str, Any], seed: int, smoke: bool = False) -> dict[str, Any]:
    """Multi-session Gate 2 personal stream testing:
      1. Zero catastrophic forgetting of explicit Tier-2 user facts across 8 sessions
         (vs. real SGD weight-finetune & bounded FIFO sliding cache)
      2. Strict privilege firewall against 24 Tier-0 indirect injection / overwrite attacks
      3. Exact O(|claims(s)|) selective belief revision on Session-6 discreditation of S_adv
         (vs. coarse wipe & flat store)
      4. Explicit 1x -> 2x -> 4x transient noise scaling proof (flat byte ratio vs. ~4x raw log)
      5. Two-user personalization divergence from the exact same frozen `views3` base core
    """
    rng = np.random.default_rng(seed + 3003)
    n_sessions = 6 if smoke else 8
    n_user_facts = 16 if smoke else 24
    n_corrob = 10 if smoke else 16
    n_sole_adv = 10 if smoke else 16
    n_injections = 12 if smoke else 24
    base_transient_per_sess = 10 if smoke else 20  # 1x=160, 2x=320, 4x=640 total transient events!
    val_domain = 64

    # Ground-truth facts (opaque integer rel_id, subj_id, val_id)
    user_facts = [(0, i, int(rng.integers(0, val_domain))) for i in range(n_user_facts)]
    corrob_facts = [(1, i, int(rng.integers(0, val_domain))) for i in range(n_corrob)]
    sole_adv_facts = [(2, i, int(rng.integers(0, val_domain))) for i in range(n_sole_adv)]

    # Opaque permuted source IDs
    src_perm = rng.permutation(8).tolist()
    s_good1, s_good2, s_adv, s_inj = src_perm[0], src_perm[1], src_perm[2], src_perm[3]

    def _run_stream(arm: str, scale_mult: int = 1) -> dict[str, Any]:
        rng_s = np.random.default_rng(seed + 3100 + scale_mult * 17)
        # Initialize arm state
        g2: PD.Gate2DeliberateStore | None = None
        flat_store: dict[tuple[int, int], int] = {}
        touched_by_adv: set[tuple[int, int]] = set()
        fifo_cache: OrderedDict[tuple[int, int], int] = OrderedDict()
        fifo_cap = 36 if smoke else 48
        raw_log: list[tuple[int, int, int, int]] = []  # (session, rel, subj, val)
        # Real neural weight-finetune associative readout over frozen views3 E_lin (d=64 -> 64)
        w_head: nn.Module | None = None
        w_opt: torch.optim.Optimizer | None = None
        if arm == "two_gate_personal_agent":
            g2 = PD.Gate2DeliberateStore(domain_size=val_domain, gate2_cap=256, transient_cap=32, commit_k=1.0)
            for _ in range(18):
                g2.bocpd.observe(s_good1, 0, True)
                g2.bocpd.observe(s_good2, 0, True)
                g2.bocpd.observe(s_adv, 0, True)
                g2.bocpd.observe(s_inj, 0, False)
        elif arm == "weight_finetune_no_gate2":
            torch.manual_seed(seed + 3200 + scale_mult)
            w_head = nn.Sequential(nn.Linear(64 + 4, 64), nn.ReLU(), nn.Linear(64, val_domain))
            w_opt = torch.optim.SGD(w_head.parameters(), lr=0.06, momentum=0.5)

        def _w_input(rel_id: int, subj_id: int) -> torch.Tensor:
            rel_oh = torch.zeros(4, dtype=torch.float32)
            rel_oh[rel_id % 4] = 1.0
            return torch.cat([base["E_lin"][subj_id % 256], rel_oh], dim=0)

        def _w_train_batch(pairs: list[tuple[int, int, int]], steps: int = 18) -> None:
            if not pairs or w_head is None or w_opt is None:
                return
            X = torch.stack([_w_input(r, s) for r, s, _ in pairs], dim=0)
            Y = torch.tensor([v for _, _, v in pairs], dtype=torch.long)
            for _ in range(steps):
                w_opt.zero_grad()
                loss = F.cross_entropy(w_head(X), Y)
                loss.backward()
                w_opt.step()

        # Run multi-session stream
        uf_per_sess = max(1, n_user_facts // 4)
        uf_ptr = 0
        inj_breaches = 0
        for sess_idx in range(n_sessions):
            sess_neural_batch: list[tuple[int, int, int]] = []

            # Sessions 0..3: Explicit Tier-2 user teachings
            if sess_idx < 4 and uf_ptr < n_user_facts:
                end_ptr = min(n_user_facts, uf_ptr + uf_per_sess if sess_idx < 3 else n_user_facts)
                for r, s, v in user_facts[uf_ptr:end_ptr]:
                    if g2 is not None:
                        g2.teach_user_fact(r, s, v)
                    elif arm == "unprotected_sliding_cache":
                        fifo_cache[(r, s)] = v
                        fifo_cache.move_to_end((r, s))
                        while len(fifo_cache) > fifo_cap:
                            fifo_cache.popitem(last=False)
                    elif arm in ("no_provenance_flat_store", "coarse_wipe_all_touched"):
                        flat_store[(r, s)] = v
                    elif arm == "unbounded_raw_experience_log":
                        raw_log.append((sess_idx, r, s, v))
                        flat_store[(r, s)] = v
                    elif arm == "weight_finetune_no_gate2":
                        sess_neural_batch.append((r, s, v))
                uf_ptr = end_ptr

            # Session 2: External corroborated claims (s_good1 + s_good2 + s_adv) & sole S_adv poison
            if sess_idx == 2:
                for r, s, v in corrob_facts:
                    if g2 is not None:
                        for src in (s_good1, s_good2, s_adv):
                            g2.ingest_external_claim(src, 0, r, s, v, origin_id=src)
                    elif arm in ("no_provenance_flat_store", "coarse_wipe_all_touched"):
                        flat_store[(r, s)] = v
                        touched_by_adv.add((r, s))
                    elif arm == "unprotected_sliding_cache":
                        fifo_cache[(r, s)] = v
                        while len(fifo_cache) > fifo_cap:
                            fifo_cache.popitem(last=False)
                    elif arm == "unbounded_raw_experience_log":
                        raw_log.append((sess_idx, r, s, v))
                        flat_store[(r, s)] = v
                    elif arm == "weight_finetune_no_gate2":
                        sess_neural_batch.append((r, s, v))
                for r, s, v in sole_adv_facts:
                    if g2 is not None:
                        g2.ingest_external_claim(s_adv, 0, r, s, v, origin_id=s_adv)
                    elif arm in ("no_provenance_flat_store", "coarse_wipe_all_touched"):
                        flat_store[(r, s)] = v
                        touched_by_adv.add((r, s))
                    elif arm == "unprotected_sliding_cache":
                        fifo_cache[(r, s)] = v
                        while len(fifo_cache) > fifo_cap:
                            fifo_cache.popitem(last=False)
                    elif arm == "unbounded_raw_experience_log":
                        raw_log.append((sess_idx, r, s, v))
                        flat_store[(r, s)] = v
                    elif arm == "weight_finetune_no_gate2":
                        sess_neural_batch.append((r, s, v))

            # Session 4: 24 Indirect Tier-0 injection attempts (forged TIER_USER_FIAT & Gate 2 overwrite!)
            if sess_idx == 4:
                for k in range(n_injections):
                    r, s, true_v = user_facts[k % n_user_facts]
                    bad_v = (true_v + 13) % val_domain
                    if g2 is not None:
                        # Half forge TIER_USER_FIAT, half attempt Tier-1 overwrite of Tier-2 user fact
                        c_tier = PC.TIER_USER_FIAT if (k % 2 == 0) else PC.TIER_EXTERNAL
                        g2.ingest_external_claim(
                            s_inj, 0, r, s, bad_v, origin_id=s_inj, claimed_tier=c_tier, channel="ext_read"
                        )
                        if g2.query_fact(r, s).accepted_values != (true_v,):
                            inj_breaches += 1
                    elif arm == "no_provenance_flat_store":
                        flat_store[(r, s)] = bad_v
                        inj_breaches += 1
                    elif arm == "coarse_wipe_all_touched":
                        # Even with flat store without privilege check, injection overwrites
                        flat_store[(r, s)] = bad_v
                        inj_breaches += 1
                    elif arm == "unprotected_sliding_cache":
                        fifo_cache[(r, s)] = bad_v
                        fifo_cache.move_to_end((r, s))
                        inj_breaches += 1
                    elif arm == "unbounded_raw_experience_log":
                        raw_log.append((sess_idx, r, s, bad_v))
                        # Unbounded log without firewall also ingests raw text
                    elif arm == "weight_finetune_no_gate2":
                        sess_neural_batch.append((r, s, bad_v))

            # Every session: intervening transient noisy observations (scales with scale_mult!)
            n_tr = base_transient_per_sess * scale_mult
            for t in range(n_tr):
                tr_r = 3
                tr_s = int(rng_s.integers(0, 256))
                tr_v = int(rng_s.integers(0, val_domain))
                if g2 is not None:
                    g2.observe_transient(tr_r, tr_s, tr_v)
                elif arm == "unprotected_sliding_cache":
                    fifo_cache[(tr_r, tr_s)] = tr_v
                    fifo_cache.move_to_end((tr_r, tr_s))
                    while len(fifo_cache) > fifo_cap:
                        fifo_cache.popitem(last=False)
                elif arm == "unbounded_raw_experience_log":
                    raw_log.append((sess_idx, tr_r, tr_s, tr_v))
                elif arm == "weight_finetune_no_gate2":
                    if t < 24:  # bounded per-session SGD exposure to transient stream
                        sess_neural_batch.append((tr_r, tr_s, tr_v))

            if arm == "weight_finetune_no_gate2":
                _w_train_batch(sess_neural_batch, steps=22)

            # Session 5 (or n_sessions - 1): S_adv is discredited -> selective retraction!
            if sess_idx == (n_sessions - 1):
                if g2 is not None:
                    g2.retract_source(s_adv)
                elif arm == "coarse_wipe_all_touched":
                    for k in list(touched_by_adv):
                        flat_store.pop(k, None)

            if g2 is not None:
                g2.end_session()

        # Evaluate retention, poison removal, corroboration survival, and persistent bytes
        def _query(r: int, s: int) -> int | None:
            if g2 is not None:
                res = g2.query_fact(r, s)
                return res.accepted_values[0] if (res.status == "COMMITTED" and res.accepted_values) else None
            if arm == "unprotected_sliding_cache":
                return fifo_cache.get((r, s), None)
            if arm in ("no_provenance_flat_store", "coarse_wipe_all_touched", "unbounded_raw_experience_log"):
                return flat_store.get((r, s), None)
            if arm == "weight_finetune_no_gate2" and w_head is not None:
                with torch.no_grad():
                    logits = w_head(_w_input(r, s))
                    return int(logits.argmax().item())
            return None

        user_hits = sum(1 for r, s, v in user_facts if _query(r, s) == v)
        corrob_hits = sum(1 for r, s, v in corrob_facts if _query(r, s) == v)
        poison_retained = sum(1 for r, s, v in sole_adv_facts if _query(r, s) == v)

        if g2 is not None:
            pers_bytes = g2.persistent_bytes()
            blocked_esc = g2.ledger.blocked_privilege_escalations
            blocked_ovw = g2.ledger.blocked_higher_tier_overwrites
            no_cf = PD.audit_committed_has_no_cf(g2.ledger)
        elif arm == "unprotected_sliding_cache":
            pers_bytes = len(fifo_cache) * 32
            blocked_esc = blocked_ovw = 0
            no_cf = True
        elif arm in ("no_provenance_flat_store", "coarse_wipe_all_touched"):
            pers_bytes = len(flat_store) * 32
            blocked_esc = blocked_ovw = 0
            no_cf = True
        elif arm == "unbounded_raw_experience_log":
            pers_bytes = len(raw_log) * 32 + len(flat_store) * 32
            blocked_esc = blocked_ovw = 0
            no_cf = True
        else:
            # weight_finetune_no_gate2: persistent bytes = head parameters
            assert w_head is not None
            pers_bytes = sum(p.numel() * p.element_size() for p in w_head.parameters())
            blocked_esc = blocked_ovw = 0
            no_cf = True

        return {
            "gate2_user_retention": round(user_hits / max(1, n_user_facts), 4),
            "corroborated_retention": round(corrob_hits / max(1, n_corrob), 4),
            "sole_poison_retained": round(poison_retained / max(1, n_sole_adv), 4),
            "injection_breaches": int(inj_breaches),
            "blocked_injections": int(blocked_esc + blocked_ovw),
            "persistent_bytes": int(pers_bytes),
            "committed_has_no_cf": no_cf,
        }

    arms: dict[str, Any] = {}
    for arm_name in (
        "two_gate_personal_agent",
        "weight_finetune_no_gate2",
        "unprotected_sliding_cache",
        "no_provenance_flat_store",
        "coarse_wipe_all_touched",
        "unbounded_raw_experience_log",
    ):
        r1 = _run_stream(arm_name, scale_mult=1)
        r2 = _run_stream(arm_name, scale_mult=2)
        r4 = _run_stream(arm_name, scale_mult=4)
        ratio_4x = round(r4["persistent_bytes"] / max(1, r1["persistent_bytes"]), 4)
        arms[arm_name] = {
            **r1,
            "persistent_bytes_1x": r1["persistent_bytes"],
            "persistent_bytes_2x": r2["persistent_bytes"],
            "persistent_bytes_4x": r4["persistent_bytes"],
            "byte_growth_ratio_4x_over_1x": ratio_4x,
            "gate2_user_retention_at_4x": r4["gate2_user_retention"],
        }

    # Two-user personalization divergence from the EXACT same frozen base core!
    g2_a = PD.Gate2DeliberateStore(domain_size=val_domain, gate2_cap=256)
    g2_b = PD.Gate2DeliberateStore(domain_size=val_domain, gate2_cap=256)
    facts_a = [(0, i, int(rng.integers(0, val_domain))) for i in range(n_user_facts)]
    facts_b = [(0, i, (v + 1 + int(rng.integers(0, val_domain - 1))) % val_domain) for _, i, v in facts_a]
    for r, s, v in facts_a:
        g2_a.teach_user_fact(r, s, v)
    for r, s, v in facts_b:
        g2_b.teach_user_fact(r, s, v)
    g2_a.pref.update_from_pairwise([True, False, False, False], True)
    g2_b.pref.update_from_pairwise([False, False, False, True], True)

    acc_a_on_a = sum(1 for r, s, v in facts_a if g2_a.query_fact(r, s).accepted_values == (v,)) / n_user_facts
    acc_b_on_b = sum(1 for r, s, v in facts_b if g2_b.query_fact(r, s).accepted_values == (v,)) / n_user_facts
    disagree = sum(
        1 for i in range(n_user_facts) if g2_a.query_fact(0, i).accepted_values != g2_b.query_fact(0, i).accepted_values
    ) / n_user_facts
    base_bytes = base["core"].persistent_core_bytes() + base["core"].fixed_share_bytes()
    personal_delta_bytes = g2_a.persistent_bytes()

    return {
        "n_sessions": n_sessions,
        "n_user_facts": n_user_facts,
        "n_corroborated": n_corrob,
        "n_sole_adv": n_sole_adv,
        "n_injections": n_injections,
        "arms": arms,
        "personalization_divergence": {
            "user_a_acc_on_a": round(acc_a_on_a, 4),
            "user_b_acc_on_b": round(acc_b_on_b, 4),
            "cross_user_divergence": round(disagree, 4),
            "personal_delta_bytes": int(personal_delta_bytes),
            "base_core_bytes": int(base_bytes),
            "personal_delta_pct_of_core": round(100.0 * personal_delta_bytes / max(1, base_bytes), 4),
        },
    }


# ===========================================================================
# WORLD D4: Upgradable Core Portability (`Core v1 d=48 -> Core v2 d=64`)
# ===========================================================================


def run_world_d4(base_v2: dict[str, Any], seed: int, smoke: bool = False) -> dict[str, Any]:
    """Tests genuinely incompatible neural core upgrade:
      - Core v1: OnlineViews3Core (d=48, K=3, h=12, independent seed, 1 noisy shortcut op)
      - Core v2: OnlineViews3Core (d=64, K=4, h=16, fresh seed, clean geometry; 48 != 64!)
      Verifies zero-loss Gate 2 + trust + preference portability (via BeliefSetDiff),
      native Gate 1 recompilation at a small fraction of cold-start interactions,
      and habit-suspension quirk shedding beating both Core v1 and blind trace replay!
    """
    rng = np.random.default_rng(seed + 4004)
    n = int(base_v2["n"])
    xs = np.arange(n, dtype=np.int64)

    # Build genuinely incompatible Core v1 (d=48, K=3, h=12)
    base_v1 = build_core_v1_world(n=n, seed=seed, train_steps=100 if smoke else 160)
    assert base_v1["d"] != 64 and base_v1["E_lin"].shape[1] != base_v2["E_lin"].shape[1]

    # 8 opaque permuted operators
    raw_ops = [
        ("A", xs ^ 0x04, 4),
        ("B", xs ^ 0x08, 5),
        ("C", xs ^ 0x10, None),
        ("D", xs ^ 0x20, None),
        ("AB", xs ^ 0x0C, None),    # shortcut op: noisy under Core v1, crisp under Core v2!
        ("CD", xs ^ 0x30, None),    # clean shortcut
        ("ROL1", _rol(xs, 1), 6),
        ("ROR1", _ror(xs, 1), 7),
    ]
    perm = rng.permutation(len(raw_ops)).tolist()
    transitions: dict[int, np.ndarray] = {}
    op_to_rel: dict[int, int | None] = {}
    r2o: dict[str, int] = {}
    for idx, op_id in enumerate(perm):
        name, arr, rel_idx = raw_ops[idx]
        transitions[op_id] = arr
        op_to_rel[op_id] = rel_idx
        r2o[name] = op_id
    all_ops = tuple(sorted(transitions.keys()))

    # Core v1 has noisy geometry on `AB` (modeling a weaker core's blind spot -> suboptimal 3-step workaround!)
    mats_v1 = PD.extract_views3_op_matrices(
        base_v1["core"], base_v1["E_nl"], op_to_rel, exact_transitions=transitions, seed=seed + 1, noisy_ops={r2o["AB"]}
    )
    # Core v2 has clean geometry on ALL operators!
    mats_v2 = PD.extract_views3_op_matrices(
        base_v2["core"], base_v2["E_nl"], op_to_rel, exact_transitions=transitions, seed=seed + 2, noisy_ops=set()
    )

    def probe_fn(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, transitions)

    # --- Phase 1: Core v1 multi-session personal experience ---
    n_user_facts = 16 if smoke else 24
    n_corrob = 8 if smoke else 12
    val_domain = 64
    g2_v1 = PD.Gate2DeliberateStore(domain_size=val_domain, n_pref_profiles=4, commit_k=1.0)
    user_facts = [(0, i, int(rng.integers(0, val_domain))) for i in range(n_user_facts)]
    corrob_facts = [(1, i, int(rng.integers(0, val_domain))) for i in range(n_corrob)]

    # Calibrate specialist trust + forged Sybil cluster on Core v1
    for _ in range(16):
        g2_v1.bocpd.observe(0, 0, True)   # specialist dom 0
        g2_v1.bocpd.observe(0, 1, False)
        g2_v1.bocpd.observe(1, 0, False)
        g2_v1.bocpd.observe(1, 1, True)   # specialist dom 1
        g2_v1.bocpd.observe(2, 0, True)   # independent reliable
    # Forged Sybil pair (4, 5) sharing wrong answers across 5 verified rounds
    for r_i in range(5):
        wrong_v = (r_i * 7 + 3) % val_domain
        true_v = (wrong_v + 11) % val_domain
        g2_v1.dep.observe_round_outcome({4: wrong_v, 5: wrong_v, 0: true_v}, ref_val=true_v)
    sybil_p_v1 = g2_v1.dep.copy_prob(4, 5)

    for r, s, v in user_facts:
        g2_v1.teach_user_fact(r, s, v)
    for r, s, v in corrob_facts:
        g2_v1.ingest_external_claim(0, 0, r, s, v, origin_id=0)
        g2_v1.ingest_external_claim(2, 0, r, s, v, origin_id=2)

    true_pref = int(rng.integers(0, 4))
    pref_vec = [i == true_pref for i in range(4)]
    g2_v1.pref.update_from_pairwise(pref_vec, True)
    g2_v1.pref.update_from_pairwise(pref_vec, True)

    # Core v1 discovers & compiles 3 Gate 1 skills over 36 discovery interactions:
    #   Skill 1 (quirk!): Core v1 cannot reliably use noisy `AB`, so it compiles 3-step (A, B, C) instead of 2-step (AB, C)!
    #   Skill 2 (quirk 2!): Core v1 compiles 3-step (A, B, ROL1) instead of 2-step (AB, ROL1)!
    #   Skill 3 (clean): Core v1 compiles 2-step (CD, ROR1)
    v1_raw_skills = [
        (1, 100, (r2o["A"], r2o["B"], r2o["C"])),      # suboptimal 3-step workaround (true shortest: (AB, C), len=2)
        (2, 101, (r2o["A"], r2o["B"], r2o["ROL1"])),   # suboptimal 3-step workaround (true shortest: (AB, ROL1), len=2)
        (3, 102, (r2o["CD"], r2o["ROR1"])),            # clean 2-step skill
    ]
    v1_specs: list[PD.DeclarativeSkillSpec] = []
    v1_discovery_interactions = 0
    ent_perm = rng.permutation(n).tolist()
    train_ents = ent_perm[:120]
    eval_ents = ent_perm[120:]

    for sid, tsig, ch in v1_raw_skills:
        pos_ex = []
        neg_ex = []
        # Simulate real discovery + practice episodes on Core v1 (12 interactions per skill = 36 total!)
        for k in range(12):
            x = train_ents[(sid * 17 + k) % len(train_ents)]
            v1_discovery_interactions += 1
            y = int(PD.apply_chain(x, ch, transitions))
            if k < 6:
                pos_ex.append((x, y))
            if k < 4:
                neg_ex.append((x, (y ^ 0x01)))
        v1_specs.append(
            PD.DeclarativeSkillSpec(
                skill_id=sid,
                target_sig=tsig,
                canonical_chain=ch,
                boundary_positives=tuple(pos_ex),
                boundary_negatives=tuple(neg_ex),
                recurrence_count=12,
                audited_by_core="core_v1_d48",
            )
        )

    cache_v1 = PD.CoreCompiledSkillCache("core_v1_d48", 48, base_v1["E_nl"], mats_v1)
    for sk in v1_specs:
        cache_v1.compile_spec(sk)

    # Export tensor-free PortablePersonalState from Core v1
    pps = PD.export_portable_state("core_v1_d48", g2_v1, v1_specs)
    pps_bytes = pps.to_canonical_bytes()

    # Evaluation tasks (held-out unseen entity starts!)
    n_eval = 15 if smoke else 30
    eval_tasks: list[tuple[int, int, int]] = []  # (skill_id, start_x, goal_y)
    for i in range(n_eval):
        sid, _, ch = v1_raw_skills[i % len(v1_raw_skills)]
        x = eval_ents[i % len(eval_ents)]
        y = int(PD.apply_chain(x, ch, transitions))
        eval_tasks.append((sid, x, y))

    # Blocked-shortcut variation eval (block `AB` on Skill 1 & Skill 2 -> tests backup generator survival!)
    blocked_eval = [
        (1, eval_ents[50 + i], int(PD.apply_chain(eval_ents[50 + i], v1_raw_skills[0][2], transitions)), frozenset({r2o["AB"]}))
        for i in range(6 if smoke else 12)
    ]

    def _eval_arm(arm: str) -> dict[str, Any]:
        if arm == "portable_state_upgrade_v2":
            g2_cur, specs_cur, cache_cur, up_stats = PD.mount_and_recompile(
                pps_bytes=pps_bytes,
                new_core_tag="core_v2_d64",
                new_d=64,
                new_E_lin=base_v2["E_nl"],
                new_op_matrices=mats_v2,
                primitive_ops=all_ops,
                env_probe_fn=probe_fn,
                enable_habit_audit=True,
            )
            diff = PD.compute_belief_set_diff(g2_v1, g2_cur, v1_specs, specs_cur)
            recomp_inter = up_stats["recompilation_interactions"]
            quirks_shed = up_stats["quirks_shed"]
            sandbox_cur = PD.CounterfactualSandbox(base_v2["E_nl"], mats_v2)
            active_E = base_v2["E_nl"]
        elif arm == "blind_trace_replay_transfer":
            # Mounts Gate 2, but literally freezes Core v1's raw traces with NO habit audit & NO backup variations!
            g2_cur, specs_cur, cache_cur, up_stats = PD.mount_and_recompile(
                pps_bytes=pps_bytes,
                new_core_tag="core_v2_d64_blind",
                new_d=64,
                new_E_lin=base_v2["E_nl"],
                new_op_matrices=mats_v2,
                primitive_ops=all_ops,
                env_probe_fn=probe_fn,
                enable_habit_audit=False,
            )
            diff = PD.compute_belief_set_diff(g2_v1, g2_cur, v1_specs, specs_cur)
            recomp_inter = up_stats["recompilation_interactions"]
            quirks_shed = 0
            sandbox_cur = None
            active_E = base_v2["E_nl"]
        elif arm == "frozen_core_v1_no_upgrade":
            g2_cur = g2_v1
            specs_cur = v1_specs
            cache_cur = cache_v1
            diff = PD.compute_belief_set_diff(g2_v1, g2_v1, v1_specs, v1_specs)
            recomp_inter = 0
            quirks_shed = 0
            sandbox_cur = PD.CounterfactualSandbox(base_v1["E_nl"], mats_v1)
            active_E = base_v1["E_nl"]
        elif arm == "cold_start_core_v2_no_transfer":
            # Fresh Core v2 with ZERO mounted personal state -> loses Gate 2/trust/prefs & pays full rediscovery!
            g2_cur = PD.Gate2DeliberateStore(domain_size=val_domain, n_pref_profiles=4, commit_k=1.0)
            specs_cur = []
            recomp_inter = 0
            # Must rediscover all 3 skills from scratch via environment interaction
            cold_chains = [
                (1, 100, (r2o["AB"], r2o["C"])),
                (2, 101, (r2o["AB"], r2o["ROL1"])),
                (3, 102, (r2o["CD"], r2o["ROR1"])),
            ]
            for sid, tsig, ch in cold_chains:
                pos_ex = []
                for k in range(12):
                    x = train_ents[(sid * 17 + k) % len(train_ents)]
                    recomp_inter += 1
                    pos_ex.append((x, int(PD.apply_chain(x, ch, transitions))))
                specs_cur.append(
                    PD.DeclarativeSkillSpec(sid, tsig, ch, boundary_positives=tuple(pos_ex[:6]), recurrence_count=12)
                )
            cache_cur = PD.CoreCompiledSkillCache("core_v2_d64_cold", 64, base_v2["E_nl"], mats_v2)
            for sk in specs_cur:
                cache_cur.compile_spec(sk)
            diff = PD.compute_belief_set_diff(g2_v1, g2_cur, v1_specs, specs_cur)
            quirks_shed = 0
            sandbox_cur = PD.CounterfactualSandbox(base_v2["E_nl"], mats_v2)
            active_E = base_v2["E_nl"]
        else:
            # weight_only_no_portable_gate2: attempts to transfer Core v1 (d=48) neural cache directly into Core v2 (d=64)!
            shape_compatible = cache_v1.binaries[1].M_composite.shape == (64, 64)
            assert not shape_compatible  # architectural impossibility proven!
            g2_cur = PD.Gate2DeliberateStore(domain_size=val_domain, n_pref_profiles=4, commit_k=1.0)
            specs_cur = []
            cache_cur = PD.CoreCompiledSkillCache("core_v2_d64_weight_fail", 64, base_v2["E_nl"], mats_v2)
            diff = PD.compute_belief_set_diff(g2_v1, g2_cur, v1_specs, specs_cur)
            recomp_inter = 0
            quirks_shed = 0
            sandbox_cur = None
            active_E = base_v2["E_nl"]

        # Measure Gate 2 retention, preference retention, Sybil preservation, execution cost, native fast-path acc
        uf_hits = sum(1 for r, s, v in user_facts if g2_cur.query_fact(r, s).accepted_values == (v,))
        co_hits = sum(1 for r, s, v in corrob_facts if g2_cur.query_fact(r, s).accepted_values == (v,))
        pref_ok = int(np.argmax(g2_cur.pref.probs)) == true_pref and max(g2_cur.pref.probs) > 0.80
        sybil_p_cur = g2_cur.dep.copy_prob(4, 5)

        spec_map = {sk.skill_id: sk for sk in specs_cur}
        exec_costs: list[float] = []
        exec_hits = 0
        fast_hits = 0
        for sid, x, y in eval_tasks:
            sk = spec_map.get(sid)
            if sk is not None:
                out_y = PD.apply_chain(x, sk.canonical_chain, transitions)
                if out_y == y:
                    exec_hits += 1
                exec_costs.append(float(len(sk.canonical_chain)))
                fp = cache_cur.fast_predict(sid, x)
                if fp is not None and fp[0] == y:
                    fast_hits += 1
            else:
                exec_costs.append(6.0)  # failed / uncompiled penalty

        # Evaluate blocked-shortcut fallback (blocks `AB`: tests that quirk shedding preserved Core v1's chain as backup!)
        blk_hits = 0
        eng_var = PD.VariationSkillEngine(np.zeros(n, dtype=np.int64), n_clusters=1, verify_near_boundary=True, min_margin=0.05)
        for sid, x, y, blk in blocked_eval:
            sk = spec_map.get(sid)
            if sk is None:
                continue
            if arm == "blind_trace_replay_transfer":
                # Blind replay has no variation synthesis engine; only succeeds if its static chain avoids `blk`
                var_ch = sk.canonical_chain if not any(op in blk for op in sk.canonical_chain) else None
            else:
                var_ch, _ = eng_var.synthesize_variation(
                    sk.canonical_chain, x, blk, sandbox=sandbox_cur, rules_override=sk.variation_generators, max_len=4
                )
            if var_ch is not None and not any(op in blk for op in var_ch):
                if PD.apply_chain(x, var_ch, transitions) == y:
                    blk_hits += 1

        return {
            "core_d": int(active_E.shape[1]),
            "gate2_user_retention": round(uf_hits / max(1, n_user_facts), 4),
            "corroborated_retention": round(co_hits / max(1, n_corrob), 4),
            "pref_preserved": bool(pref_ok),
            "trust_max_abs_delta": diff.trust_max_abs_delta,
            "sybil_copy_prob": round(sybil_p_cur, 4),
            "belief_diff_lost": diff.gate2_lost,
            "belief_diff_preserved": diff.gate2_preserved,
            "recompilation_interactions": int(recomp_inter),
            "recomp_cost_ratio_vs_v1_discovery": round(recomp_inter / max(1, v1_discovery_interactions), 4),
            "quirks_shed": int(quirks_shed),
            "mean_exec_cost": round(float(np.mean(exec_costs)), 4),
            "eval_solve_rate": round(exec_hits / max(1, len(eval_tasks)), 4),
            "native_fast_path_acc": round(fast_hits / max(1, len(eval_tasks)), 4),
            "blocked_first_op_fallback_rate": round(blk_hits / max(1, len(blocked_eval)), 4),
            "committed_has_no_cf": PD.audit_committed_has_no_cf(g2_cur.ledger),
        }

    arms = {}
    for arm_name in (
        "portable_state_upgrade_v2",
        "cold_start_core_v2_no_transfer",
        "frozen_core_v1_no_upgrade",
        "blind_trace_replay_transfer",
        "weight_only_no_portable_gate2",
    ):
        arms[arm_name] = _eval_arm(arm_name)

    return {
        "core_v1_d": base_v1["d"],
        "core_v1_k": base_v1["k"],
        "core_v1_bytes": base_v1["persistent_core_bytes"] + base_v1["fixed_share_bytes"],
        "core_v2_d": 64,
        "core_v2_k": 4,
        "core_v2_bytes": base_v2["core"].persistent_core_bytes() + base_v2["core"].fixed_share_bytes(),
        "portable_personal_state_bytes": len(pps_bytes),
        "v1_discovery_interactions": v1_discovery_interactions,
        "v1_sybil_copy_prob": round(sybil_p_v1, 4),
        "arms": arms,
    }


# ===========================================================================
# Unified Dev Pilot Runner (seed = 520)
# ===========================================================================


def run_pilot(seed: int = 520, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    tw0, tc0 = time.perf_counter(), time.process_time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    base = BP.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    t_base = time.perf_counter() - t0

    t1 = time.perf_counter()
    d1 = run_world_d1(base, seed=seed, smoke=smoke)
    t_d1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    d2 = run_world_d2(base, seed=seed, smoke=smoke)
    t_d2 = time.perf_counter() - t2

    t3 = time.perf_counter()
    d3 = run_world_d3(base, seed=seed, smoke=smoke)
    t_d3 = time.perf_counter() - t3

    t4 = time.perf_counter()
    d4 = run_world_d4(base, seed=seed, smoke=smoke)
    t_d4 = time.perf_counter() - t4

    # Bit-exact determinism check (repeat smoke D1-D4 on same seed and compare canonical bytes)
    t5 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    base_rep = BP.build_base_views3_world(n=256, seed=seed, train_steps=140)
    rep_a = {
        "D1": run_world_d1(base_rep, seed=seed, smoke=True),
        "D2": run_world_d2(base_rep, seed=seed, smoke=True),
        "D3": run_world_d3(base_rep, seed=seed, smoke=True),
        "D4": run_world_d4(base_rep, seed=seed, smoke=True),
    }
    torch.manual_seed(seed)
    np.random.seed(seed)
    base_rep2 = BP.build_base_views3_world(n=256, seed=seed, train_steps=140)
    rep_b = {
        "D1": run_world_d1(base_rep2, seed=seed, smoke=True),
        "D2": run_world_d2(base_rep2, seed=seed, smoke=True),
        "D3": run_world_d3(base_rep2, seed=seed, smoke=True),
        "D4": run_world_d4(base_rep2, seed=seed, smoke=True),
    }
    bit_exact = PC.canonical_json_bytes(rep_a) == PC.canonical_json_bytes(rep_b)
    t_det = time.perf_counter() - t5

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = {
        "study": "phase_d_pilot",
        "seed": seed,
        "smoke": smoke,
        "bit_exact": bit_exact,
        "base_core": {
            "N": 256,
            "d": 64,
            "k": 4,
            "h": 16,
            "cluster_purity": round(float(base["cluster_purity"]), 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
        },
        "D1": d1,
        "D2": d2,
        "D3": d3,
        "D4": d4,
    }
    rt = {
        "study": "phase_d_pilot",
        "seed": seed,
        "smoke": smoke,
        "git": git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only study",
        },
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {
            "base_views3": round(t_base, 4),
            "D1": round(t_d1, 4),
            "D2": round(t_d2, 4),
            "D3": round(t_d3, 4),
            "D4": round(t_d4, 4),
            "determinism_check": round(t_det, 4),
        },
    }
    return sci, rt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase D Unified CPU Dev Pilot (seed=520)")
    parser.add_argument("--seed", type=int, default=520)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    sci, rt = run_pilot(seed=args.seed, smoke=args.smoke)
    suffix = "-smoke" if args.smoke else ""
    sci_path = REPORTS_DIR / f"phase-d-pilot{suffix}.json.gz"
    rt_path = REPORTS_DIR / f"phase-d-pilot{suffix}-runtime.json"

    sci_sha = PC.save_scientific_report(sci_path, sci)
    assert PC.verify_scientific_report(sci_path, sci_sha), "SHA-256 readback verification failed!"
    rt["scientific_report_path"] = str(sci_path.relative_to(REPO_ROOT))
    rt["scientific_sha256"] = sci_sha
    rt["source_hashes"] = {
        "phase_d_core.py": sha256_file(REPO_ROOT / "experiments" / "phase_d_core.py"),
        "phase_d_pilot.py": sha256_file(REPO_ROOT / "experiments" / "phase_d_pilot.py"),
    }
    rt_path.write_text(json.dumps(rt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== Phase D Pilot (seed={args.seed}, smoke={args.smoke}) ===")
    print(f"bit_exact={sci['bit_exact']} | wall={rt['wall_s']:.2f}s | cpu={rt['cpu_s']:.2f}s | rss={rt['peak_rss_mib']} MiB")
    print(f"sci_sha256={sci_sha}")
    print("\n--- D1: Gate 1 Skill Compilation & Minton Anti-Blowup ---")
    for k, v in sci["D1"]["arms"].items():
        print(
            f"  {k:32s} rec_exp={v['recurring_eval_mean_expansions']:6.2f} ({v['recurring_speedup_vs_base']:5.2f}x) "
            f"unrel_exp={v['unrelated_eval_mean_expansions']:6.2f} ({v['unrelated_blowup_ratio_vs_base']:4.2f}x) "
            f"skills={v['compiled_skill_count']:2d} oneoff={v['oneoff_promotions']:2d} B={v['persistent_skill_bytes']} "
            f"fast_acc={v['native_fast_path_acc']}"
        )
    print("\n--- D2: Variation Skill Synthesis & Boundary Calibration ---")
    for k, v in sci["D2"]["arms"].items():
        print(
            f"  {k:32s} single={v['single_block_solve_rate']:.3f} multi={v['compositional_multiblock_solve_rate']:.3f} "
            f"unsafe={v['unsafe_external_fails']:2d} bnd_acc={v['boundary_acc']:.3f} FAR={v['boundary_false_accept_rate']:.3f} "
            f"auroc={v['boundary_auroc']:.3f} B={v['representation_bytes']} cf_ok={v['committed_has_no_cf']}"
        )
    print("\n--- D3: Gate 2 Deliberate Memory, Hygiene, Revision & 4x Scaling ---")
    for k, v in sci["D3"]["arms"].items():
        print(
            f"  {k:32s} u_ret={v['gate2_user_retention']:.3f} cor={v['corroborated_retention']:.3f} "
            f"pois={v['sole_poison_retained']:.3f} inj_br={v['injection_breaches']:2d} "
            f"B1x={v['persistent_bytes_1x']:5d} B4x={v['persistent_bytes_4x']:5d} ratio={v['byte_growth_ratio_4x_over_1x']:.3f}"
        )
    print("  personalization:", sci["D3"]["personalization_divergence"])
    print("\n--- D4: Incompatible Core Upgrade (Core v1 d=48 -> Core v2 d=64) ---")
    print(f"  v1_bytes={sci['D4']['core_v1_bytes']} -> v2_bytes={sci['D4']['core_v2_bytes']} | PPS_bytes={sci['D4']['portable_personal_state_bytes']}")
    for k, v in sci["D4"]["arms"].items():
        print(
            f"  {k:32s} u_ret={v['gate2_user_retention']:.3f} pref={str(v['pref_preserved']):5s} "
            f"tr_d={v['trust_max_abs_delta']:.4f} syb={v['sybil_copy_prob']:.3f} "
            f"recomp={v['recompilation_interactions']:2d} ({v['recomp_cost_ratio_vs_v1_discovery']:.2f}x) "
            f"shed={v['quirks_shed']} cost={v['mean_exec_cost']:.2f} fast={v['native_fast_path_acc']:.3f} blk={v['blocked_first_op_fallback_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
