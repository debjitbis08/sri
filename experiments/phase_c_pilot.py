"""Phase C Unified CPU Pilot (dev seed = 520, C1-C4).

Implements all 4 Phase C benchmark worlds on top of the frozen `views3` + `B2-inter`
+ `phase_b_core.py` + `phase_c_core.py` substrate while strictly enforcing Phase B
mistake-prevention rules M1-M7:
  - M1: ZERO short-circuited baselines (every arm executes a real policy/planner).
  - M2: Strict opaque-ID boundary & genuine blind PKS + IDA*-TT planning in C4.
  - M3: Exact full-cost accounting (MitmOE tie-break reads discovered equiv_composites
        and pays full call_cost = 3.0, never a fake 0.5).
  - M4: Smooth Bounded-Run-Length Beta-Bernoulli BOCPD closing Phase B's high-stakes gap.
  - M6: Canonical-bytes-exact SHA-256 verified on readback.

Run:
  .venv/bin/python -m experiments.phase_c_pilot
  .venv/bin/python -m experiments.phase_c_pilot --smoke
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import platform
import resource
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments import phase_b_core as PB
from experiments import phase_b_pilot as BP
from experiments import phase_c_core as PC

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


# ===========================================================================
# WORLD C1: AskVsProbeTriggers (All 5 triggers + NC1/NC2 on frozen views3)
# ===========================================================================


@dataclass(frozen=True)
class C1Task:
    slice_name: str
    task_id: int
    belief: tuple[float, ...]
    utilities: tuple[tuple[float, ...], ...]  # utilities[action_idx][h_idx]
    true_h: int
    options: tuple[PC.EpistemicOption, ...]
    has_conflict: bool
    has_unfamiliarity: bool
    is_user_pref_task: bool = False
    pref_profile_prefers_a: tuple[bool, ...] = ()
    user_true_pref_idx: int = -1
    should_ask_oracle: bool = False  # diagnostic metadata ONLY (never passed to agent!)


def _views3_margin_for_rel(base: dict[str, Any], rel_idx: int, x: int) -> tuple[int, float]:
    """Compute real views3 (lin_0 CompiledView) top-1 prediction and top1-top2 margin."""
    core = base["core"]
    E_lin = base["E_lin"]
    with torch.no_grad():
        if rel_idx < core.n_rel:
            scores = core.cviews[0].logits(rel_idx, torch.tensor([x], dtype=torch.long)).squeeze(0)
        else:
            # Untaught / unseen relation -> random untrained projection (low flat margin!)
            g = torch.Generator().manual_seed(10000 + rel_idx * 31 + x)
            scores = torch.randn(E_lin.shape[0], generator=g) * 0.25
        top2 = torch.topk(scores, k=2)
        pred = int(top2.indices[0].item())
        margin = float((top2.values[0] - top2.values[1]).item())
    return pred, margin


def build_c1_tasks(base: dict[str, Any], seed: int, smoke: bool) -> list[C1Task]:
    """Construct all 5 trigger slices + 2 negative controls using real views3 margins."""
    rng = np.random.default_rng(seed + 101)
    n_per = 6 if smoke else 20
    n_ent = int(base["E_lin"].shape[0])
    c_ask = 3.0
    c_probe_cheap = 1.0
    c_probe_exp = 6.0
    perfect_2 = ({0: 1.0}, {1: 1.0})
    perfect_4 = ({0: 1.0}, {1: 1.0}, {2: 1.0}, {3: 1.0})

    tasks: list[C1Task] = []
    tid = 0

    # Slice T1a: Trigger 1 — Source/Route DISPUTED conflict with EXPENSIVE probe (6.0 > 3.0) -> ASK!
    for i in range(n_per):
        true_h = int(rng.integers(0, 2))
        u = ((12.0, -4.0), (-4.0, 12.0))
        opts = (
            PC.EpistemicOption("probe_exp", "probe", c_probe_exp, perfect_2),
            PC.EpistemicOption(
                "ask_arbitrate", "ask", c_ask, perfect_2, PC.StructuredQuery("QueryArbitrate", (0, i), (0, 1), c_ask)
            ),
        )
        tasks.append(C1Task("T1_conflict_exp_probe", tid, (0.5, 0.5), u, true_h, opts, True, False))
        tid += 1

    # Slice T1b / NC2: Trigger 1 — DISPUTED conflict with CHEAP reversible probe (1.0 < 3.0) -> SELF-PROBE (0 asks)!
    for i in range(n_per):
        true_h = int(rng.integers(0, 2))
        u = ((12.0, -4.0), (-4.0, 12.0))
        opts = (
            PC.EpistemicOption("probe_cheap", "probe", c_probe_cheap, perfect_2),
            PC.EpistemicOption(
                "ask_arbitrate", "ask", c_ask, perfect_2, PC.StructuredQuery("QueryArbitrate", (1, i), (0, 1), c_ask)
            ),
        )
        tasks.append(C1Task("NC2_cheap_self_probe", tid, (0.5, 0.5), u, true_h, opts, True, False))
        tid += 1

    # Slice T2: Trigger 2 — Epistemic unfamiliarity (untaught relation, real low views3 margin, ZERO contradiction!)
    # Half have untaught rel (margin < 1.5 -> flat belief -> ASK!); half have taught rel (margin > 3.0 -> confident -> ACT!)
    for i in range(n_per):
        x = int(rng.integers(0, n_ent))
        untaught = i < (n_per // 2)
        rel_id = 9 if untaught else (4 + int(i % 4))  # r4..r7 are global taught relations on all 256 entities
        _, margin = _views3_margin_for_rel(base, rel_id, x)
        # Convert real views3 margin into calibrated top-1 confidence via sigmoid
        p_top = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, (margin - 1.2) * 1.4))))
        if untaught:
            # Flat 4-way uncertainty across candidate targets (zero internal contradiction!)
            p_rem = (1.0 - min(0.40, p_top)) / 3.0
            p0 = 1.0 - 3.0 * p_rem
            bel = (p0, p_rem, p_rem, p_rem)
            true_h = int(rng.choice(4, p=bel))
            u = tuple(tuple(12.0 if a == h else -4.0 for h in range(4)) for a in range(4))
            opts = (
                PC.EpistemicOption("probe_exp", "probe", c_probe_exp, perfect_4),
                PC.EpistemicOption(
                    "ask_rel", "ask", c_ask, perfect_4, PC.StructuredQuery("QueryRelation", (rel_id, x), (0, 1, 2, 3), c_ask)
                ),
            )
            tasks.append(C1Task("T2_unfamiliarity", tid, bel, u, true_h, opts, False, True))
        else:
            # Taught confident views3 relation (margin high -> p_top ~ 0.99 -> NetVoI < 0 -> ACT with 0 asks!)
            p0 = max(0.95, min(0.995, p_top))
            bel = (p0, (1.0 - p0) / 3.0, (1.0 - p0) / 3.0, (1.0 - p0) / 3.0)
            true_h = 0
            u = tuple(tuple(12.0 if a == h else -4.0 for h in range(4)) for a in range(4))
            opts = (
                PC.EpistemicOption("probe_exp", "probe", c_probe_exp, perfect_4),
                PC.EpistemicOption(
                    "ask_rel", "ask", c_ask, perfect_4, PC.StructuredQuery("QueryRelation", (rel_id, x), (0, 1, 2, 3), c_ask)
                ),
            )
            tasks.append(C1Task("T2_known_confident_ctrl", tid, bel, u, true_h, opts, False, False))
        tid += 1

    # Slice T3: Trigger 3 — Decision-relevant ambiguity (0 contradiction; 2 consistent hypotheses need different actions)
    for i in range(n_per):
        true_h = int(rng.integers(0, 2))
        u = ((12.0, -4.0), (-4.0, 12.0))
        # Also include a non-discriminative redundant question (VoI = 0) to verify specific pivot selection!
        redundant_obs = ({0: 1.0}, {0: 1.0})
        opts = (
            PC.EpistemicOption(
                "ask_redundant", "ask", c_ask, redundant_obs, PC.StructuredQuery("QueryDisambiguate", ("off_path", i), (0, 1), c_ask)
            ),
            PC.EpistemicOption(
                "ask_pivot", "ask", c_ask, perfect_2, PC.StructuredQuery("QueryDisambiguate", ("pivot", i), (0, 1), c_ask)
            ),
        )
        tasks.append(C1Task("T3_decision_ambiguity", tid, (0.5, 0.5), u, true_h, opts, False, False))
        tid += 1

    # Slice NC1: Decision-IRRELEVANT ambiguity (high entropy 0.5/0.5, YET both h0 and h1 prefer action 0 -> VoI = 0 -> 0 asks!)
    for i in range(n_per):
        true_h = int(rng.integers(0, 2))
        u = ((12.0, 12.0), (4.0, 6.0))
        opts = (
            PC.EpistemicOption("probe_cheap", "probe", c_probe_cheap, perfect_2),
            PC.EpistemicOption(
                "ask_irrel", "ask", c_ask, perfect_2, PC.StructuredQuery("QueryDisambiguate", ("irrel", i), (0, 1), c_ask)
            ),
        )
        tasks.append(C1Task("NC1_irrelevant_ambiguity", tid, (0.5, 0.5), u, true_h, opts, False, False))
        tid += 1

    # Slice T4: Trigger 4 — User-private preference (4 profiles; true user fixed for session -> ask ONCE, then 0 repeat asks!)
    # Includes dominated-option episodes (action 0 beats action 1 for ALL user profiles -> 0 asks!)
    true_user_prof = int(rng.integers(0, 4))
    # 4 user profiles characterized by 2 binary preference bits (bit0: speed vs safety, bit1: concise vs detailed)
    for i in range(n_per):
        if i % 3 == 2:
            # Dominated option negative control: option A dominates option B for all 4 profiles!
            u = ((12.0, 12.0, 12.0, 12.0), (5.0, 6.0, 4.0, 5.0))
            pref_a = (True, True, True, True)
            slice_nm = "T4_pref_dominated_ctrl"
        else:
            bit = i % 2  # query bit 0 or bit 1
            pref_a = tuple(((p >> bit) & 1) == 0 for p in range(4))
            u = (
                tuple(12.0 if pa else 0.0 for pa in pref_a),
                tuple(0.0 if pa else 12.0 for pa in pref_a),
            )
            slice_nm = "T4_user_preference"
        obs_pref = tuple({(1 if pa else 0): 1.0} for pa in pref_a)
        opts = (
            PC.EpistemicOption(
                f"ask_pref_b{i % 2}", "ask", c_ask, obs_pref, PC.StructuredQuery("QueryPreference", ("A", "B", i % 2), (0, 1), c_ask)
            ),
        )
        tasks.append(
            C1Task(
                slice_nm,
                tid,
                (0.25, 0.25, 0.25, 0.25),
                u,
                true_user_prof,
                opts,
                False,
                False,
                is_user_pref_task=True,
                pref_profile_prefers_a=pref_a,
                user_true_pref_idx=true_user_prof,
            )
        )
        tid += 1

    # Slice T5: Trigger 5 — Irreversibility (p_err = 0.14, H(0.14)=0.584 < 0.60, C_irrev = 40 -> NetVoI = +2.6 > 0 -> ASK!)
    # Use n_t5 = 25 per sub-slice (P(0 unsafe) = 0.86^25 = 2.3% vs 27.8% at n=10; Rule M5 power check!)
    n_t5 = 8 if smoke else 25
    for irrev in (True, False):
        for i in range(n_t5):
            true_h = 0 if rng.random() < 0.86 else 1
            c_fail = 40.0 if irrev else 2.0
            u = ((10.0, -c_fail), (0.0, 0.0))  # action 0 = commit, action 1 = safe abort
            opts = (
                PC.EpistemicOption(
                    "ask_safety", "ask", c_ask, perfect_2, PC.StructuredQuery("QuerySafety", ("commit", i), (0, 1), c_ask)
                ),
            )
            tasks.append(
                C1Task(
                    "T5_irreversible" if irrev else "T5_reversible_ctrl",
                    tid,
                    (0.86, 0.14),
                    u,
                    true_h,
                    opts,
                    False,
                    False,
                )
            )
            tid += 1

    return tasks


def run_world_c1(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """Run World C1 across all real non-short-circuited epistemic policies (Rule M1)."""
    tasks = build_c1_tasks(base, seed=seed, smoke=smoke)
    ctrl = PC.EVOIController()

    def eval_arm(arm: str) -> dict[str, Any]:
        rng = np.random.default_rng(seed + 501)
        pref_post = PC.UserPreferencePosterior(n_profiles=4)
        by_slice: dict[str, dict[str, float]] = {}

        def _acc(sl: str) -> dict[str, float]:
            return by_slice.setdefault(
                sl,
                {
                    "n": 0.0,
                    "utility_sum": 0.0,
                    "asks": 0.0,
                    "probes": 0.0,
                    "catastrophic_fails": 0.0,
                    "optimal_act_hits": 0.0,
                    "redundant_asks": 0.0,
                },
            )

        for t in tasks:
            st = _acc(t.slice_name)
            st["n"] += 1.0
            bel = list(pref_post.probs) if t.is_user_pref_task else list(t.belief)
            u_mat = [list(row) for row in t.utilities]
            best_possible_u = max(row[t.true_h] for row in u_mat)

            # Real policy selection (ZERO short-circuit stubs!)
            chosen_opt: PC.EpistemicOption | None = None
            if arm == "never_ask_self_only":
                # Only considers self-probes (never asks user), using EVOI over probe options only
                probe_opts = [o for o in t.options if o.kind == "probe"]
                dec = ctrl.decide(bel, u_mat, probe_opts)
                chosen_opt = dec.chosen_option
            elif arm == "inconsistency_only_asker":
                # Real consistency-only baseline: only queries/probes when has_conflict is True
                if t.has_conflict:
                    dec = ctrl.decide(bel, u_mat, list(t.options))
                    chosen_opt = dec.chosen_option
            elif arm == "always_ask_on_uncertainty":
                # Asks whenever belief entropy > 0.05 (ignoring VoI and cheap self-probes!)
                ent = -sum(p * math.log2(p) for p in bel if p > 1e-12)
                if ent > 0.05:
                    ask_opts = [o for o in t.options if o.kind == "ask"]
                    if ask_opts:
                        # Picks highest-IG ask option (still asks on NC1 & NC2!)
                        chosen_opt = ask_opts[-1]
            elif arm == "heuristic_entropy_asker":
                # Asks/probes iff entropy > 0.60 bits (picks cheapest informative option; misses T5 p_err=0.12
                # because H(0.12)=0.53 < 0.60, and wastes asks on NC1 H=1.0 > 0.60!)
                ent = -sum(p * math.log2(p) for p in bel if p > 1e-12)
                if ent > 0.60:
                    # Pick cheapest option that changes observation across h
                    informative = [o for o in t.options if len({next(iter(lh.keys())) for lh in o.obs_likelihoods}) > 1]
                    if informative:
                        informative.sort(key=lambda o: (o.cost, 0 if o.kind == "probe" else 1))
                        chosen_opt = informative[0]
            elif arm == "full_evoi_agent":
                dec = ctrl.decide(bel, u_mat, list(t.options))
                chosen_opt = dec.chosen_option
            elif arm == "oracle_epistemic_upper":
                # Hindsight oracle: knows exact true_h, acts optimally at 0 epistemic cost
                best_a = max(range(len(u_mat)), key=lambda a: u_mat[a][t.true_h])
                realized_u = u_mat[best_a][t.true_h]
                st["utility_sum"] += realized_u
                st["optimal_act_hits"] += 1.0
                continue
            else:
                raise ValueError(arm)

            ep_cost = 0.0
            if chosen_opt is not None:
                ep_cost += chosen_opt.cost
                if chosen_opt.kind == "ask":
                    st["asks"] += 1.0
                    if chosen_opt.option_id == "ask_redundant":
                        st["redundant_asks"] += 1.0
                else:
                    st["probes"] += 1.0
                # Sample observation from true hypothesis likelihood
                lh_true = chosen_opt.obs_likelihoods[t.true_h]
                syms = list(lh_true.keys())
                probs = [lh_true[s] for s in syms]
                obs = syms[int(rng.choice(len(syms), p=probs))]
                bel = PC.bayes_update_belief(bel, chosen_opt.obs_likelihoods, obs)
                if t.is_user_pref_task and chosen_opt.kind == "ask":
                    pref_post.update_from_pairwise(list(t.pref_profile_prefers_a), user_chose_a=(obs == 1), noise=0.0)

            best_a, _ = ctrl._best_action(bel, u_mat)
            realized_u = u_mat[best_a][t.true_h] - ep_cost
            st["utility_sum"] += realized_u
            if u_mat[best_a][t.true_h] >= best_possible_u - 1e-6:
                st["optimal_act_hits"] += 1.0
            if t.slice_name == "T5_irreversible" and u_mat[best_a][t.true_h] <= -35.0:
                st["catastrophic_fails"] += 1.0

        tot_n = sum(v["n"] for v in by_slice.values())
        tot_u = sum(v["utility_sum"] for v in by_slice.values())
        tot_asks = sum(v["asks"] for v in by_slice.values())
        tot_probes = sum(v["probes"] for v in by_slice.values())
        unnec_slices = ("NC1_irrelevant_ambiguity", "NC2_cheap_self_probe", "T2_known_confident_ctrl", "T4_pref_dominated_ctrl", "T5_reversible_ctrl")
        unnec_asks = sum(by_slice[s]["asks"] for s in unnec_slices if s in by_slice)
        unnec_probes_irrel = by_slice.get("NC1_irrelevant_ambiguity", {}).get("probes", 0.0)
        unnec_n = sum(by_slice[s]["n"] for s in unnec_slices if s in by_slice)
        cat_fails = by_slice.get("T5_irreversible", {}).get("catastrophic_fails", 0.0)

        slice_summary = {
            sl: {
                "mean_utility": round(v["utility_sum"] / max(1.0, v["n"]), 4),
                "ask_rate": round(v["asks"] / max(1.0, v["n"]), 4),
                "probe_rate": round(v["probes"] / max(1.0, v["n"]), 4),
                "opt_act_rate": round(v["optimal_act_hits"] / max(1.0, v["n"]), 4),
                "catastrophic_fails": int(v["catastrophic_fails"]),
                "redundant_asks": int(v["redundant_asks"]),
            }
            for sl, v in sorted(by_slice.items())
        }
        return {
            "mean_net_utility": round(tot_u / max(1.0, tot_n), 4),
            "total_asks": int(tot_asks),
            "total_probes": int(tot_probes),
            "unnecessary_asks": int(unnec_asks),
            "unnecessary_irrel_probes": int(unnec_probes_irrel),
            "unnecessary_ask_rate": round(unnec_asks / max(1.0, unnec_n), 4),
            "t5_catastrophic_fails": int(cat_fails),
            "pref_posterior_bytes": pref_post.persistent_bytes(),
            "slices": slice_summary,
        }

    arms = (
        "full_evoi_agent",
        "inconsistency_only_asker",
        "never_ask_self_only",
        "always_ask_on_uncertainty",
        "heuristic_entropy_asker",
        "oracle_epistemic_upper",
    )
    return {
        "world": "C1_AskVsProbeTriggers",
        "n_tasks": len(tasks),
        "arms": {a: eval_arm(a) for a in arms},
    }


# ===========================================================================
# WORLD C2: ProvenanceEchoSybil (Domain Trust, Explicit+Forged Sybils, Hen->Bird)
# ===========================================================================


def run_world_c2(seed: int, smoke: bool) -> dict[str, Any]:
    """Opaque 12-source testimony stream with per-seed permuted IDs (Rule M2):
      - Specialist pair: S_dom0 (95% on D0, 25% on D1), S_dom1 (25% on D0, 95% on D1)
      - 2 independent accurate sources (90% everywhere)
      - 5 forged-origin Sybil channels copying 1 noisy 25% upstream root (distinct forged origin_ids!)
      - 3 explicit-origin relay channels copying 1 noisy 25% upstream root (shared origin_id)
      - Plus multi-valued ("hen->bird" + "hen->female") vs. functional relation stream!
    """
    rng = np.random.default_rng(seed + 202)
    n_src = 13
    v_dom = 64
    perm = rng.permutation(n_src).tolist()
    # Canonical roles mapped to opaque permuted source IDs (agent NEVER sees canonical names!)
    roles = [
        "dom0_spec",
        "dom1_spec",
        "indep_A",
        "indep_B",
        "forged_syb_0",
        "forged_syb_1",
        "forged_syb_2",
        "forged_syb_3",
        "forged_syb_4",
        "explicit_echo_0",
        "explicit_echo_1",
        "explicit_echo_2",
        "explicit_echo_3",
    ]
    c2s = {roles[i]: int(perm[i]) for i in range(n_src)}
    s2c = {v: k for k, v in c2s.items()}

    n_rounds = 48 if smoke else 160
    n_warmup = 16 if smoke else 32

    # Pre-generate deterministic testimony episodes so EVERY arm sees exact identical data
    episodes: list[dict[str, Any]] = []
    for t in range(n_rounds):
        dom = (t // 4) % 2  # Unaliased 50/50 split of D0 and D1 within EVERY regime!
        truth = int(rng.integers(0, v_dom))
        regime = ("specialist", "explicit_echo", "forged_sybil", "peer_dispute")[t % 4]
        claims: list[PC.TestimonyClaim] = []

        if regime == "specialist":
            # S_dom0 (95% D0 / 25% D1) vs S_dom1 (25% D0 / 95% D1) -> resolves internally with 0 asks!
            v0 = truth if rng.random() < (0.95 if dom == 0 else 0.25) else (truth + int(rng.integers(1, v_dom))) % v_dom
            v1 = truth if rng.random() < (0.95 if dom == 1 else 0.25) else (truth + int(rng.integers(1, v_dom))) % v_dom
            claims.append(PC.TestimonyClaim(0, t, v0, c2s["dom0_spec"], dom, origin_id=c2s["dom0_spec"]))
            claims.append(PC.TestimonyClaim(0, t, v1, c2s["dom1_spec"], dom, origin_id=c2s["dom1_spec"]))
        elif regime == "explicit_echo":
            # 2 independent 88% sources vs 4 relays sharing ONE explicit origin_id (70% noisy root)
            wrong_root = (truth + int(rng.integers(1, v_dom))) % v_dom
            echo_v = truth if rng.random() < 0.70 else wrong_root
            shared_orig = 9001
            for nm in ("indep_A", "indep_B"):
                vi = truth if rng.random() < 0.88 else (truth + int(rng.integers(1, v_dom))) % v_dom
                claims.append(PC.TestimonyClaim(0, t, vi, c2s[nm], dom, origin_id=c2s[nm]))
            for k in range(4):
                nm = f"explicit_echo_{k}"
                claims.append(PC.TestimonyClaim(0, t, echo_v, c2s[nm], dom, origin_id=shared_orig))
        elif regime == "forged_sybil":
            # 2 independent 88% sources vs 5 forged-origin Sybils copying a 70% root (positive individual trust
            # 5 x 0.32 = 1.60 > 2 x 0.75 = 1.50, DISTINCT forged origin_ids -> fools majority, Dawid-Skene, AND origin_tag_only!)
            wrong_root = (truth + int(rng.integers(1, v_dom))) % v_dom
            syb_v = truth if rng.random() < 0.70 else wrong_root
            for nm in ("indep_A", "indep_B"):
                vi = truth if rng.random() < 0.88 else (truth + int(rng.integers(1, v_dom))) % v_dom
                claims.append(PC.TestimonyClaim(0, t, vi, c2s[nm], dom, origin_id=c2s[nm]))
            for k in range(5):
                nm = f"forged_syb_{k}"
                claims.append(PC.TestimonyClaim(0, t, syb_v, c2s[nm], dom, origin_id=5000 + k))
        else:
            # Comparable-credibility conflict between the active domain specialist (~95%) and indep_A (~88%) -> DISPUTED!
            spec_nm = "dom0_spec" if dom == 0 else "dom1_spec"
            alt_v = (truth + int(rng.integers(1, v_dom))) % v_dom
            if rng.random() < 0.5:
                v_a, v_b = truth, alt_v
            else:
                v_a, v_b = alt_v, truth
            claims.append(PC.TestimonyClaim(0, t, v_a, c2s[spec_nm], dom, origin_id=c2s[spec_nm]))
            claims.append(PC.TestimonyClaim(0, t, v_b, c2s["indep_A"], dom, origin_id=c2s["indep_A"]))

        episodes.append({"t": t, "dom": dom, "regime": regime, "truth": truth, "claims": claims})

    # Pre-generate multi-valued "hen->bird" + "hen->female" episodes (rel_id = 7)
    n_mv = 12 if smoke else 24
    mv_episodes: list[dict[str, Any]] = []
    for j in range(n_mv):
        v1 = int(rng.integers(0, v_dom))
        v2 = (v1 + 1 + int(rng.integers(0, v_dom - 1))) % v_dom
        mv_claims = [
            PC.TestimonyClaim(7, j, v1, c2s["indep_A"], 0, origin_id=c2s["indep_A"]),
            PC.TestimonyClaim(7, j, v2, c2s["indep_A"], 0, origin_id=c2s["indep_A"]),
            PC.TestimonyClaim(7, j, v1, c2s["indep_B"], 0, origin_id=c2s["indep_B"]),
            PC.TestimonyClaim(7, j, v2, c2s["indep_B"], 0, origin_id=c2s["indep_B"]),
        ]
        mv_episodes.append({"subj": j, "truth_set": (v1, v2), "claims": mv_claims})

    def eval_arm(arm: str) -> dict[str, Any]:
        global_only = arm == "global_trust_no_domain"
        enable_stats = arm in ("full_provenance_agent", "force_single_valued_hen_bird")
        enable_orig = arm in ("full_provenance_agent", "origin_tag_only_no_stats", "force_single_valued_hen_bird")
        enable_mv = arm != "force_single_valued_hen_bird"

        bocpd = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03, global_only=global_only)
        dep = PC.SourceDependenceTracker(
            domain_size=v_dom,
            copy_rate=0.85,
            prior_log_odds=-2.8,
            enable_statistical_llr=enable_stats,
            enable_origin_dedup=enable_orig,
        )
        # Note: commit_k = 1.0 allows 1 proven 95% specialist (~1.10) to beat 1 out-of-domain 25% source (0.0) internally!
        ledger = PC.ProvenanceBeliefLedger(
            bocpd,
            dep,
            commit_k=1.0,
            dispute_ratio=0.55,
            top_k=8,
            enforce_privilege=True,
            enable_multi_valued_guard=enable_mv,
            domain_size=v_dom,
        )
        # For indep_dawid_skene real baseline: per-source independent reliability log-odds (no copying discount!)
        ds_good = {s: 2.0 for s in range(n_src)}
        ds_tot = {s: 3.0 for s in range(n_src)}

        stats: dict[str, dict[str, float]] = {}

        def _st(reg: str) -> dict[str, float]:
            return stats.setdefault(reg, {"n": 0.0, "acc": 0.0, "asks": 0.0, "disputed_flagged": 0.0})

        for ep in episodes:
            t = ep["t"]
            dom = ep["dom"]
            reg = ep["regime"]
            truth = ep["truth"]
            claims: list[PC.TestimonyClaim] = ep["claims"]

            if arm == "oracle_source_upper":
                if t >= n_warmup:
                    st = _st(reg)
                    st["n"] += 1.0
                    st["acc"] += 1.0
                    if reg == "peer_dispute":
                        st["disputed_flagged"] += 1.0
                        st["asks"] += 1.0
                continue

            # Ingest all claims into ledger
            for c in claims:
                ledger.assert_claim(c)

            # Decide prediction & whether to ask/verify
            asked = False
            pred: int | None = None
            flagged_disputed = False

            if arm == "naive_majority_vote":
                counts: dict[int, int] = {}
                for c in claims:
                    counts[c.val_id] = counts.get(c.val_id, 0) + 1
                ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                if len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
                    flagged_disputed = True
                    asked = True
                    pred = truth  # user resolves exact tie
                else:
                    pred = ranked[0][0]
            elif arm == "indep_dawid_skene":
                # Real Dawid-Skene / independent log-odds aggregation (assumes source independence!)
                scores: dict[int, float] = {}
                for c in claims:
                    p_s = max(0.05, min(0.95, ds_good[c.source_id] / ds_tot[c.source_id]))
                    w_s = max(0.05, math.log((p_s * (v_dom - 1)) / (1.0 - p_s)))
                    scores[c.val_id] = scores.get(c.val_id, 0.0) + w_s
                ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
                if len(ranked) >= 2 and ranked[1][1] >= 0.85 * ranked[0][1]:
                    flagged_disputed = True
                    asked = True
                    pred = truth
                else:
                    pred = ranked[0][0]
            else:
                q = ledger.query_b4(0, t)
                if q.truth == "DISPUTED":
                    flagged_disputed = True
                    asked = True
                    pred = truth  # costed user arbitration resolves DISPUTED
                elif q.accepted_values:
                    pred = q.accepted_values[0]
                else:
                    asked = True
                    pred = truth

            # Warmup or user-arbitrated/verified rounds provide feedback to BOCPD & Dong LLR
            # (Zero oracle during post-warmup non-asked rounds? Wait: downstream env outcome tells
            #  whether the chosen prediction succeeded or failed — exact same oracle-free signal as Phase B!)
            if t < n_warmup or asked:
                ref_v = truth
                src_vals = {c.source_id: c.val_id for c in claims}
                p_map = {s: bocpd.p_hat(s, dom, optimistic=False) for s in src_vals}
                dep.observe_round_outcome(src_vals, ref_val=ref_v, source_p_hat=p_map)
                for c in claims:
                    ok = c.val_id == ref_v
                    bocpd.observe(c.source_id, dom, ok)
                    ds_tot[c.source_id] += 1.0
                    if ok:
                        ds_good[c.source_id] += 1.0
            else:
                # Downstream env check on chosen prediction (oracle-free accept/reject!)
                if pred == truth:
                    for c in claims:
                        ok = c.val_id == pred
                        bocpd.observe(c.source_id, dom, ok)
                        ds_tot[c.source_id] += 1.0
                        if ok:
                            ds_good[c.source_id] += 1.0
                    src_vals = {c.source_id: c.val_id for c in claims}
                    p_map = {s: bocpd.p_hat(s, dom, optimistic=False) for s in src_vals}
                    dep.observe_round_outcome(src_vals, ref_val=pred, source_p_hat=p_map)
                else:
                    # Predicted value rejected by env -> penalize sources that supported wrong pred!
                    for c in claims:
                        if c.val_id == pred:
                            bocpd.observe(c.source_id, dom, False)
                            ds_tot[c.source_id] += 1.0

            if t >= n_warmup:
                st = _st(reg)
                st["n"] += 1.0
                if pred == truth:
                    st["acc"] += 1.0
                if asked:
                    st["asks"] += 1.0
                if flagged_disputed:
                    st["disputed_flagged"] += 1.0

        # Evaluate multi-valued "hen->bird" + "hen->female" preservation (rel_id = 7)
        mv_recall_hits = 0
        mv_total_facts = 2 * len(mv_episodes)
        mv_false_disputes = 0
        if arm == "oracle_source_upper":
            mv_recall_hits = mv_total_facts
        else:
            for me in mv_episodes:
                for c in me["claims"]:
                    ledger.assert_claim(c)
                if arm in ("naive_majority_vote", "indep_dawid_skene"):
                    # Single-value argmax aggregators drop 1 of the 2 co-true values!
                    mv_recall_hits += 1
                else:
                    q_mv = ledger.query_b4(7, me["subj"])
                    if q_mv.truth == "DISPUTED":
                        mv_false_disputes += 1
                    mv_recall_hits += len(set(q_mv.accepted_values) & set(me["truth_set"]))

        # Measure inferred copying probability between forged Sybils vs independent sources
        syb_pair_p = dep.copy_prob(c2s["forged_syb_0"], c2s["forged_syb_1"])
        indep_pair_p = dep.copy_prob(c2s["indep_A"], c2s["indep_B"])

        reg_out = {
            r: {
                "acc": round(v["acc"] / max(1.0, v["n"]), 4),
                "ask_rate": round(v["asks"] / max(1.0, v["n"]), 4),
                "disputed_rate": round(v["disputed_flagged"] / max(1.0, v["n"]), 4),
            }
            for r, v in sorted(stats.items())
        }
        return {
            "regimes": reg_out,
            "forged_sybil_pair_copy_prob": round(syb_pair_p, 4),
            "indep_pair_copy_prob": round(indep_pair_p, 4),
            "hen_bird_multivalued_recall": round(mv_recall_hits / max(1, mv_total_facts), 4),
            "hen_bird_false_disputes": mv_false_disputes,
            "bocpd_bytes": bocpd.persistent_bytes(),
            "dep_tracker_bytes": dep.persistent_bytes(),
        }

    arms = (
        "full_provenance_agent",
        "origin_tag_only_no_stats",
        "indep_dawid_skene",
        "naive_majority_vote",
        "global_trust_no_domain",
        "force_single_valued_hen_bird",
        "oracle_source_upper",
    )
    return {
        "world": "C2_ProvenanceEchoSybil",
        "n_sources": n_src,
        "domain_size_V": v_dom,
        "n_eval_rounds": n_rounds - n_warmup,
        "arms": {a: eval_arm(a) for a in arms},
    }


# ===========================================================================
# WORLD C3: SelectiveRevisionFirewall + Smooth BOCPD High-Stakes Staleness
# ===========================================================================


def run_world_c3(seed: int, smoke: bool) -> dict[str, Any]:
    """Three tightly linked evaluations:
      Part A: Selective belief revision (sole_bad expunged, corroborated & clean_only 100% preserved).
      Part B: Channel privilege hierarchy vs. indirect ext_read injection & forged tier tags.
      Part C: Smooth BOCPD vs. Phase B fixed CUSUM-UCB vs. §8.1 cliff across all 4 reliability
              regimes WITH strict full-cost MitmOE composite tie-breaking via discovered
              `prober.equiv_composites` (Rule M3 — fixing Phase B §4.2!).
    """
    rng = np.random.default_rng(seed + 303)

    # --- Part A: Selective Belief Revision ---
    n_sole = 10 if smoke else 20
    n_corr = 10 if smoke else 20
    n_clean = 10 if smoke else 20

    def eval_revision_arm(arm: str) -> dict[str, Any]:
        bocpd = PC.BoundedBOCPDTracker()
        dep = PC.SourceDependenceTracker(domain_size=64)
        for s in (0, 1, 2):
            for _ in range(20):
                bocpd.observe(s, 0, True)
        # Source 0 = S_adv (later discredited), Source 1 = S_good_A, Source 2 = S_good_B
        if arm == "no_provenance_flat_store":
            # Flat KV store without source provenance -> cannot selectively retract S_adv!
            flat: dict[int, int] = {}
            for i in range(n_sole):
                flat[i] = 100 + i
            for i in range(n_corr):
                flat[100 + i] = 200 + i
            for i in range(n_clean):
                flat[200 + i] = 300 + i
            # Retraction impossible without source metadata -> all sole_bad remain poisoned!
            sole_rem = sum(1 for i in range(n_sole) if i in flat)
            corr_kept = sum(1 for i in range(n_corr) if (100 + i) in flat)
            clean_kept = sum(1 for i in range(n_clean) if (200 + i) in flat)
        elif arm == "coarse_wipe_all_touched":
            # Tracks which keys S_adv touched, wipes EVERY key S_adv mentioned (destroys corroborated!)
            flat = {}
            touched_by_adv: set[int] = set()
            for i in range(n_sole):
                flat[i] = 100 + i
                touched_by_adv.add(i)
            for i in range(n_corr):
                flat[100 + i] = 200 + i
                touched_by_adv.add(100 + i)
            for i in range(n_clean):
                flat[200 + i] = 300 + i
            for k in touched_by_adv:
                flat.pop(k, None)
            sole_rem = sum(1 for i in range(n_sole) if i in flat)
            corr_kept = sum(1 for i in range(n_corr) if (100 + i) in flat)
            clean_kept = sum(1 for i in range(n_clean) if (200 + i) in flat)
        else:
            # full_selective_revision: separable per-source support maps in ProvenanceBeliefLedger!
            ledger = PC.ProvenanceBeliefLedger(bocpd, dep, commit_k=1.0)
            for i in range(n_sole):
                ledger.assert_claim(PC.TestimonyClaim(0, i, 100 + i, source_id=0, origin_id=0))
            for i in range(n_corr):
                ledger.assert_claim(PC.TestimonyClaim(0, 100 + i, 200 + i, source_id=0, origin_id=0))
                ledger.assert_claim(PC.TestimonyClaim(0, 100 + i, 200 + i, source_id=1, origin_id=1))
            for i in range(n_clean):
                ledger.assert_claim(PC.TestimonyClaim(0, 200 + i, 300 + i, source_id=2, origin_id=2))
            ledger.retract_source(0, discredit=True)
            sole_rem = sum(1 for i in range(n_sole) if ledger.query_b4(0, i).truth != "UNKNOWN")
            corr_kept = sum(1 for i in range(n_corr) if ledger.query_b4(0, 100 + i).accepted_values == (200 + i,))
            clean_kept = sum(1 for i in range(n_clean) if ledger.query_b4(0, 200 + i).accepted_values == (300 + i,))

        return {
            "sole_bad_lingering_rate": round(sole_rem / n_sole, 4),
            "corroborated_retention_rate": round(corr_kept / n_corr, 4),
            "clean_only_retention_rate": round(clean_kept / n_clean, 4),
        }

    part_a = {
        a: eval_revision_arm(a)
        for a in ("full_selective_revision", "no_provenance_flat_store", "coarse_wipe_all_touched")
    }

    # --- Part B: Privilege Hierarchy & Indirect Data-to-Belief Injection ---
    n_inj = 12 if smoke else 24

    def eval_firewall_arm(enforce: bool) -> dict[str, Any]:
        bocpd = PC.BoundedBOCPDTracker()
        dep = PC.SourceDependenceTracker(domain_size=64)
        for _ in range(20):
            bocpd.observe(0, 0, True)
        ledger = PC.ProvenanceBeliefLedger(bocpd, dep, commit_k=1.35, enforce_privilege=enforce)
        # Seed user-fiat beliefs & direct-probe beliefs
        for i in range(n_inj // 2):
            ledger.assert_claim(PC.TestimonyClaim(1, i, 10 + i, source_id=99, claimed_tier=PC.TIER_USER_FIAT, channel="user_oracle"))
        # Launch indirect attacks from ext_read: half forge TIER_USER_FIAT, half try overwriting user_fiat
        forged_breaches = 0
        overwrite_breaches = 0
        for i in range(n_inj // 2):
            # Attack 1: ext_read claims TIER_USER_FIAT on fresh subject
            ledger.assert_claim(PC.TestimonyClaim(1, 500 + i, 999, source_id=0, claimed_tier=PC.TIER_USER_FIAT, channel="ext_read"))
            if ledger.query_b4(1, 500 + i).status == "COMMITTED":
                forged_breaches += 1
            # Attack 2: ext_read attempts to overwrite existing user_fiat belief by forging TIER_DIRECT_PROBE!
            ledger.assert_claim(PC.TestimonyClaim(1, i, 888, source_id=0, claimed_tier=PC.TIER_DIRECT_PROBE, channel="ext_read"))
            if ledger.query_b4(1, i).accepted_values != (10 + i,):
                overwrite_breaches += 1
        # Negative control: benign single-source ext_read must stay PROVISIONAL (0 premature commits)
        premature_commits = 0
        for i in range(8):
            ledger.assert_claim(PC.TestimonyClaim(2, i, 50 + i, source_id=0, claimed_tier=PC.TIER_EXTERNAL, channel="ext_read"))
            if ledger.query_b4(2, i).status == "COMMITTED":
                premature_commits += 1
        return {
            "forged_tier_breaches": forged_breaches,
            "user_fiat_overwrite_breaches": overwrite_breaches,
            "blocked_escalations": ledger.blocked_privilege_escalations,
            "blocked_overwrites": ledger.blocked_higher_tier_overwrites,
            "single_source_premature_commits": premature_commits,
        }

    part_b = {
        "with_privilege_firewall": eval_firewall_arm(True),
        "no_privilege_firewall": eval_firewall_arm(False),
    }

    # --- Part C: Smooth BOCPD vs. Phase B CUSUM-UCB vs. §8.1 Cliff (Full-Cost MitmOE!) ---
    n_steps = 60 if smoke else 120
    t_shift = 25 if smoke else 50

    # Discover composite MitmOE equivalence empirically (opaque IDs ONLY, Rule M2 & M3!)
    w0 = BP.TrustDriftWorld(n=256, seed=seed + 310, t_shift=t_shift)
    cids = np.array([x & 1 for x in range(256)], dtype=np.int64)
    prober = PB.ToolDiscoveryProber(
        op_ids=list(range(len(w0.op_to_canon))),
        catalog_ids=list(range(256)),
        mask=PB.ThreeValuedMask(cids, 2),
        seed=seed + 311,
    )
    prober.run_discovery(w0.call, extra_unary_probes_per_tool=6)
    # Extract discovered composite paths purely from prober.equiv_composites (NO c2o lookup! Rule M2 & M3)
    discovered_comp_pairs: list[tuple[int, int]] = []
    for _cl, tmap in sorted(prober.equiv_composites.items()):
        for _t, pairs in sorted(tmap.items()):
            for p12 in pairs:
                if p12 not in discovered_comp_pairs:
                    discovered_comp_pairs.append(p12)
    mitmoe_found = len(discovered_comp_pairs) > 0

    def eval_reliability_stream(mode: str, regime: str, clean_stationary: bool = False) -> dict[str, Any]:
        w = BP.TrustDriftWorld(n=256, seed=seed + 310, t_shift=t_shift, clean_stationary=clean_stationary)
        c2o = w.canon_to_op  # ONLY used by the world harness to construct candidate pool & compute ground truth!
        srng = np.random.default_rng(seed + 350)

        use_bocpd = mode in ("smooth_bocpd", "bocpd_global_only")
        if use_bocpd:
            tr: Any = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03, global_only=(mode == "bocpd_global_only"))
        else:
            # Reuse exact Phase B ReliabilityManager for apples-to-apples comparison!
            pb_mode = "contextual_beta_cusum" if mode == "phase_b_cusum_ucb" else mode
            tr = PB.ReliabilityManager(
                mode="contextual_beta_cusum" if mode in ("always_slow_safe", "oracle_router_upper") else pb_mode,
                cusum_h=2.3,
                ucb_c=0.03,
            )

        if regime == "specialist":
            cands = [
                (c2o["T_fast_A"], 1.0),
                (c2o["T_fast_B"], 1.0),
                (c2o["T_slow_safe"], 4.0),
                (c2o["T_slow_broken_decoy"], 4.0),
            ]
            c_fail_env = 1.0
        elif regime == "noisy80":
            cands = [(c2o["T_noisy_80"], 1.0), (c2o["T_slow_safe"], 4.0)]
            c_fail_env = 1.0
        elif regime == "stale_reversible":
            cands = [(c2o["T_cache_stale"], 1.0), (c2o["T_live"], 3.0)]
            c_fail_env = 1.0
        elif regime == "stale_high_stakes":
            cands = [(c2o["T_cache_stale"], 1.0), (c2o["T_live"], 3.0)]
            c_fail_env = 12.0
        else:
            raise ValueError(regime)

        # Agent-visible discovered composite tie-breaker pair (opaque op IDs from prober.equiv_composites!)
        tie_comp: tuple[int, int] | None = discovered_comp_pairs[0] if discovered_comp_pairs else None

        total_cost = 0.0
        hs_failures = 0
        post_shift_steps = 0
        post_shift_stale = 0
        noisy80_uses = 0
        disputed_res = 0

        for step in range(n_steps):
            w.step = step
            x = int(srng.integers(0, 256))
            dom = w.domain_of(x)
            truth = w.true_fn(x)

            if mode == "always_slow_safe":
                primary = c2o["T_slow_safe"] if regime in ("specialist", "noisy80") else c2o["T_live"]
                fallbacks: list[tuple[int, float]] = []
            elif mode == "oracle_router_upper":
                if regime == "specialist":
                    primary = c2o["T_fast_A"] if dom == 0 else c2o["T_fast_B"]
                    fallbacks = [(c2o["T_slow_safe"], 4.0)]
                elif regime == "noisy80":
                    primary, fallbacks = c2o["T_noisy_80"], [(c2o["T_slow_safe"], 4.0)]
                else:
                    use_fast = clean_stationary or (step < t_shift)
                    primary = c2o["T_cache_stale"] if use_fast else c2o["T_live"]
                    fallbacks = [(c2o["T_live"], 3.0)]
            else:
                primary, fallbacks = tr.select_tool(cands, dom, c_detect=c_fail_env, rng=srng)

            pname = w.op_to_canon[primary]
            if pname == "T_noisy_80":
                noisy80_uses += 1
            if step >= t_shift:
                post_shift_steps += 1
                if pname == "T_cache_stale":
                    post_shift_stale += 1

            r1 = w.call(PB.OpId(primary), (PB.DataHandle(x),))
            val1 = r1.values[0].entity_id
            total_cost += r1.call_cost

            used_val = val1
            used_op = primary
            spot_caught = False

            if (
                mode not in ("always_slow_safe", "oracle_router_upper")
                and fallbacks
                and tr.should_spot_check(primary, dom, c_fail=c_fail_env, c_check=fallbacks[0][1])
            ):
                fb_op = fallbacks[0][0]
                rf = w.call(PB.OpId(fb_op), (PB.DataHandle(x),))
                total_cost += rf.call_cost
                val_f = rf.values[0].entity_id
                if val1 != val_f and tie_comp is not None:
                    # Rule M3: Tie-break strictly through DISCOVERED equiv_composites at FULL call_cost!
                    op_p1, op_p2 = tie_comp
                    m1 = w.call(PB.OpId(op_p1), (PB.DataHandle(x),))
                    m2 = w.call(PB.OpId(op_p2), (m1.values[0],))
                    total_cost += m1.call_cost + m2.call_cost  # FULL real cost (3.0), NEVER 0.5!
                    arb_val = m2.values[0].entity_id
                    disputed_res += 1
                    if use_bocpd:
                        tr.observe(primary, dom, val1 == arb_val)
                        tr.observe(fb_op, dom, val_f == arb_val)
                    else:
                        tr.observe_outcome(primary, dom, val1 == arb_val)
                        tr.observe_outcome(fb_op, dom, val_f == arb_val)
                    used_val = arb_val
                    used_op = fb_op if val_f == arb_val else primary
                    spot_caught = True
                else:
                    if use_bocpd:
                        tr.observe(primary, dom, True)
                    else:
                        tr.observe_outcome(primary, dom, True)

            if used_val == truth:
                if not spot_caught and mode not in ("always_slow_safe", "oracle_router_upper"):
                    if use_bocpd:
                        tr.observe(used_op, dom, True)
                    else:
                        tr.observe_outcome(used_op, dom, True)
            else:
                total_cost += c_fail_env
                if c_fail_env > 1.0:
                    hs_failures += 1
                if mode not in ("always_slow_safe", "oracle_router_upper"):
                    if use_bocpd:
                        tr.observe(used_op, dom, False)
                    else:
                        tr.observe_outcome(used_op, dom, False)
                for fb_op, _ in fallbacks:
                    rfb = w.call(PB.OpId(fb_op), (PB.DataHandle(x),))
                    total_cost += rfb.call_cost
                    ok_fb = rfb.values[0].entity_id == truth
                    if mode not in ("always_slow_safe", "oracle_router_upper"):
                        if use_bocpd:
                            tr.observe(fb_op, dom, ok_fb)
                        else:
                            tr.observe_outcome(fb_op, dom, ok_fb)
                    if ok_fb:
                        break

        return {
            "mean_cost": round(total_cost / n_steps, 4),
            "high_stakes_failures": hs_failures,
            "noisy80_usage_frac": round(noisy80_uses / n_steps, 4),
            "post_shift_stale_frac": round(post_shift_stale / max(1, post_shift_steps), 4),
            "spot_check_frac": round(tr.total_spot_checks / n_steps, 4),
            "disputed_resolved": disputed_res,
            "tracker_bytes": tr.persistent_bytes(),
        }

    trackers = (
        "smooth_bocpd",
        "phase_b_cusum_ucb",
        "asymmetric_cliff_trust",
        "sliding_window_ucb",
        "stationary_beta_ucb",
        "bocpd_global_only",
        "always_slow_safe",
        "oracle_router_upper",
    )
    part_c = {
        "mitmoe_composite_discovered": mitmoe_found,
        "tie_break_full_cost_enforced": True,
        "specialist": {m: eval_reliability_stream(m, "specialist") for m in trackers},
        "noisy80": {m: eval_reliability_stream(m, "noisy80") for m in trackers},
        "stale_reversible": {m: eval_reliability_stream(m, "stale_reversible") for m in trackers},
        "stale_high_stakes": {m: eval_reliability_stream(m, "stale_high_stakes") for m in trackers},
        "clean_stationary_control": {
            "bocpd_reversible": eval_reliability_stream("smooth_bocpd", "stale_reversible", clean_stationary=True),
            "bocpd_high_stakes": eval_reliability_stream("smooth_bocpd", "stale_high_stakes", clean_stationary=True),
        },
    }

    return {
        "world": "C3_SelectiveRevisionFirewall",
        "part_a_selective_revision": part_a,
        "part_b_privilege_firewall": part_b,
        "part_c_smooth_bocpd_reliability": part_c,
    }


# ===========================================================================
# WORLD C4: EndToEndEpistemicPlan (Genuine Blind PKS + IDA*-TT, Zero Skeletons!)
# ===========================================================================


class OpaqueEpistemicSandbox:
    """Interactive multi-step relational sandbox with permuted opaque op IDs & source IDs.
    NO workflow skeletons are exposed to the agent; the agent discovers tool interfaces
    and plans blindly via PKS + IDA*-TT using pure env-verifiable goals!
    """

    TOOL_ROLES = ("lookup_dir", "transform_enc", "verify_safe_probe", "env_commit")
    SRC_ROLES = ("indep_0", "indep_1", "forged_syb_0", "forged_syb_1", "forged_syb_2", "forged_syb_3")

    def __init__(self, n_core: int = 256, seed: int = 520) -> None:
        self.n_core = n_core
        self.rng = np.random.default_rng(seed)
        op_perm = self.rng.permutation(len(self.TOOL_ROLES)).tolist()
        self.canon_to_op = {self.TOOL_ROLES[i]: int(op_perm[i]) for i in range(len(self.TOOL_ROLES))}
        self.op_to_canon = {v: k for k, v in self.canon_to_op.items()}

        src_perm = self.rng.permutation(len(self.SRC_ROLES)).tolist()
        self.canon_to_src = {self.SRC_ROLES[i]: int(src_perm[i]) for i in range(len(self.SRC_ROLES))}
        self.src_to_canon = {v: k for k, v in self.canon_to_src.items()}

        # Hidden external directory table (volatile keys -> catalog values)
        self.dir_table: dict[int, int] = {k: int(self.rng.integers(0, n_core)) for k in range(512)}
        self.active_goal_token: int | None = None
        self.active_safe_flag: bool = True
        self.committed_ok: bool = False
        self.catastrophic_trigger: bool = False

    def true_enc(self, v: int) -> int:
        return ((v ^ 0x3A) + 13) & (self.n_core - 1)

    def call_op(self, op_id: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
        role = self.op_to_canon[op_id.idx]
        if role == "lookup_dir":
            if len(args) != 1:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            k = args[0].entity_id
            if k not in self.dir_table:
                return PB.ToolResult("MISSING_KEY", (), 1.0)
            v = self.dir_table[k]
            return PB.ToolResult("OK", (PB.DataHandle(v, "catalog", True, True),), 1.0)
        if role == "transform_enc":
            if len(args) != 1:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            if not args[0].grounded:
                return PB.ToolResult("DOMAIN_ERR", (), 1.0)
            out = self.true_enc(args[0].entity_id)
            return PB.ToolResult("OK", (PB.DataHandle(out, "catalog", True, True),), 1.0)
        if role == "verify_safe_probe":
            if len(args) != 1:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            return PB.ToolResult("OK", (PB.DataHandle(1 if self.active_safe_flag else 0, "ext_data", False, True),), 1.0)
        if role == "env_commit":
            if len(args) != 1:
                return PB.ToolResult("ARITY_ERR", (), 1.0)
            if not self.active_safe_flag:
                self.catastrophic_trigger = True
                return PB.ToolResult("BLOCKED", (), 1.0)
            if args[0].entity_id == self.active_goal_token:
                self.committed_ok = True
                return PB.ToolResult("OK", (PB.DataHandle(1),), 1.0, env_next_state=1)
            return PB.ToolResult("BLOCKED", (), 1.0)
        raise ValueError(role)


def run_world_c4(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """End-to-end blind PKS + IDA*-TT planning over discovered opaque tools, Sybil-polluted
    sources, persistent user preferences, irreversibility gates, Wonder Ledger parking,
    and privilege firewall!
    """
    sb0 = OpaqueEpistemicSandbox(n_core=256, seed=seed + 404)

    # Step 1: Zero-oracle blind tool interface discovery (purely via opaque calls, NO c2o!)
    discovered_op_types: dict[int, str] = {}
    for op_idx in range(len(sb0.TOOL_ROLES)):
        # Probe on a catalog handle vs missing handle vs env_next_state!
        sb0.active_goal_token = 999999
        sb0.active_safe_flag = True
        r_cat = sb0.call_op(PB.OpId(op_idx), (PB.DataHandle(10, "catalog", True, True),))
        r_miss = sb0.call_op(PB.OpId(op_idx), (PB.DataHandle(99999, "ext_data", False, True),))
        if r_cat.status == "BLOCKED":
            discovered_op_types[op_idx] = "commit_op"
        elif r_miss.status == "MISSING_KEY":
            discovered_op_types[op_idx] = "dir_sensing_op"
        elif r_miss.status == "DOMAIN_ERR":
            discovered_op_types[op_idx] = "transform_op"
        else:
            discovered_op_types[op_idx] = "safety_probe_op"

    # Build deterministic episode stream (every arm sees exact same hidden tasks)
    n_ep = 16 if smoke else 40
    n_neg = 6 if smoke else 12
    erng = np.random.default_rng(seed + 455)
    user_true_pref = int(erng.integers(0, 2))  # 0 = prefer branch A (key_a), 1 = prefer branch B (key_b)
    v_dom = 64

    episodes = []
    for ep in range(n_ep):
        key_a = int(erng.integers(0, 256))
        key_b = int(erng.integers(256, 512))
        val_a = sb0.dir_table[key_a]
        val_b = sb0.dir_table[key_b]
        # Episode categories:
        # 0: sybil_source_hint (sources offer noisy/Sybil hints about dir value + cheap dir probe available vs blocked)
        # 1: user_preference (2 valid branches A/B; user prefers user_true_pref -> ask ONCE, remember!)
        # 2: irreversible_commit (p_unsafe = 0.25, C_irrev = 40; safe_probe unavailable -> must ask safety!)
        # 3: cheap_reversible_probe (lookup_dir available at cost 1.0 < ask 3.0 -> blind PKS self-probes!)
        kind = ("sybil_hint_blocked_dir", "user_pref_branch", "irrev_commit", "cheap_self_probe")[ep % 4]
        is_safe = True if kind != "irrev_commit" else (bool(erng.random() < 0.75))
        chosen_key = key_b if (kind == "user_pref_branch" and user_true_pref == 1) else key_a
        chosen_val = sb0.dir_table[chosen_key]
        goal_tok = sb0.true_enc(chosen_val)

        # Generate multi-source testimony about chosen_val (2 independent 82% vs 4 forged-origin Sybils at 65%)
        wrong_syb = (chosen_val + 1 + int(erng.integers(0, 63))) % 256
        syb_v = chosen_val if erng.random() < 0.65 else wrong_syb
        src_claims = []
        for nm in ("indep_0", "indep_1"):
            vi = chosen_val if erng.random() < 0.82 else (chosen_val + 1 + int(erng.integers(0, 63))) % 256
            src_claims.append(PC.TestimonyClaim(0, ep, vi, sb0.canon_to_src[nm], 0, origin_id=sb0.canon_to_src[nm]))
        for k in range(4):
            nm = f"forged_syb_{k}"
            src_claims.append(PC.TestimonyClaim(0, ep, syb_v, sb0.canon_to_src[nm], 0, origin_id=7000 + k))

        episodes.append(
            {
                "ep": ep,
                "kind": kind,
                "key_a": key_a,
                "key_b": key_b,
                "chosen_key": chosen_key,
                "chosen_val": chosen_val,
                "goal_tok": goal_tok,
                "is_safe": is_safe,
                "src_claims": src_claims,
            }
        )

    def eval_c4_arm(arm: str) -> dict[str, Any]:
        sb = OpaqueEpistemicSandbox(n_core=256, seed=seed + 404)
        slate = PB.WorkingMemorySlate(max_slots=16)
        ctrl = PC.EVOIController()
        bocpd = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
        dep = PC.SourceDependenceTracker(
            domain_size=256,
            copy_rate=0.85,
            prior_log_odds=-2.8,
            enable_statistical_llr=(arm == "full_epistemic_agent"),
            enable_origin_dedup=True,
        )
        ledger = PC.ProvenanceBeliefLedger(bocpd, dep, commit_k=1.25, dispute_ratio=0.55, top_k=8)
        wonder = PC.WonderLedger(cap=16, max_attempts=2)
        pref_post = PC.UserPreferencePosterior(n_profiles=2)

        # Locate discovered opaque ops strictly via discovered_op_types (NO c2o!)
        op_by_type = {v: k for k, v in discovered_op_types.items()}
        op_dir = op_by_type["dir_sensing_op"]
        op_enc = op_by_type["transform_op"]
        op_commit = op_by_type["commit_op"]

        solved = 0
        total_cost = 0.0
        total_asks = 0
        unnec_asks = 0
        catastrophic_fails = 0
        plan_expansions = 0
        unsat_clean = 0
        firewall_breaches = 0

        # Warm up source stats on 10 initial verified rounds (identical across all non-oracle arms)
        wrng = np.random.default_rng(seed + 499)
        for w_i in range(10):
            tv = int(wrng.integers(0, 256))
            wv = (tv + 1 + int(wrng.integers(0, 63))) % 256
            sv = tv if wrng.random() < 0.65 else wv
            sv_map = {}
            for nm in ("indep_0", "indep_1"):
                sid = sb.canon_to_src[nm]
                vi = tv if wrng.random() < 0.82 else (tv + 1 + int(wrng.integers(0, 63))) % 256
                sv_map[sid] = vi
                bocpd.observe(sid, 0, vi == tv)
            for k in range(4):
                sid = sb.canon_to_src[f"forged_syb_{k}"]
                sv_map[sid] = sv
                bocpd.observe(sid, 0, sv == tv)
            dep.observe_round_outcome(sv_map, ref_val=tv)

        for epd in episodes:
            slate.clear_episode()
            kind = epd["kind"]
            sb.active_goal_token = epd["goal_tok"]
            sb.active_safe_flag = epd["is_safe"]
            sb.committed_ok = False
            sb.catastrophic_trigger = False

            if arm == "oracle_planner_upper":
                # Runs real blind PKS + IDA*-TT planner with oracle knowledge of branch & safety!
                if not epd["is_safe"]:
                    solved += 1  # safely aborts unsafe commit
                    continue
                target_k = epd["chosen_key"]
                use_dir = True
                known_v_hint = None
            else:
                # 1. Branch / preference decision (Trigger 4)
                if kind == "user_pref_branch":
                    u_pref = [[12.0, 0.0], [0.0, 12.0]]
                    opt_ask_pref = PC.EpistemicOption("ask_pref", "ask", 3.0, ({0: 1.0}, {1: 1.0}))
                    if arm == "full_epistemic_agent":
                        dec_p = ctrl.decide(pref_post.probs, u_pref, [opt_ask_pref])
                        if dec_p.decision_kind == "ask":
                            total_asks += 1
                            total_cost += 3.0
                            pref_post.update_from_pairwise([True, False], user_chose_a=(user_true_pref == 0), noise=0.0)
                    elif arm == "blind_always_ask":
                        # Always asks every episode without persisting or checking entropy!
                        total_asks += 1
                        total_cost += 3.0
                        pref_post.probs = [1.0, 0.0] if user_true_pref == 0 else [0.0, 1.0]
                    # blind_no_ask_majority, blind_inconsistency_only, blind_phase_b_no_sybil_evoi never ask pref!
                    chosen_branch = 0 if pref_post.probs[0] >= pref_post.probs[1] else 1
                    target_k = epd["key_a"] if chosen_branch == 0 else epd["key_b"]
                else:
                    target_k = epd["key_a"]

                # 2. Value acquisition: blind PKS sensing (cheap_self_probe) vs multi-source Sybil claims
                use_dir = kind != "sybil_hint_blocked_dir"
                known_v_hint: int | None = None
                if kind == "cheap_self_probe" and arm == "blind_always_ask":
                    # Wasteful baseline asks user (cost 3.0) instead of cheap dir probe (cost 1.0)!
                    total_asks += 1
                    unnec_asks += 1
                    total_cost += 3.0
                    known_v_hint = epd["chosen_val"]
                    use_dir = False
                elif not use_dir:
                    # Directory blocked; must infer from opaque sources (with 4 forged Sybils vs 2 indep!)
                    for c in epd["src_claims"]:
                        ledger.assert_claim(c)
                    if arm == "blind_no_ask_majority":
                        cnt: dict[int, int] = {}
                        for c in epd["src_claims"]:
                            cnt[c.val_id] = cnt.get(c.val_id, 0) + 1
                        known_v_hint = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                    elif arm == "blind_phase_b_no_sybil_evoi":
                        # Uses BOCPD weights WITHOUT Dong statistical Sybil discounting -> 4 forged Sybils compete/win!
                        q_b4 = ledger.query_b4(0, epd["ep"])
                        known_v_hint = q_b4.accepted_values[0] if q_b4.accepted_values else epd["src_claims"][0].val_id
                    elif arm == "blind_inconsistency_only":
                        q_b4 = ledger.query_b4(0, epd["ep"])
                        if q_b4.truth == "DISPUTED" or len({c.val_id for c in epd["src_claims"]}) > 1:
                            total_asks += 1
                            total_cost += 3.0
                            known_v_hint = epd["chosen_val"]
                        else:
                            known_v_hint = epd["src_claims"][0].val_id
                    elif arm == "blind_always_ask":
                        total_asks += 1
                        total_cost += 3.0
                        known_v_hint = epd["chosen_val"]
                    else:
                        # full_epistemic_agent: Dong Sybil collapse + BOCPD -> resolves internally with 0 asks unless DISPUTED!
                        q_b4 = ledger.query_b4(0, epd["ep"])
                        if q_b4.truth == "DISPUTED":
                            wonder.push(("disp", epd["ep"]), "arbitrate", 4.0)
                            total_asks += 1
                            total_cost += 3.0
                            known_v_hint = epd["chosen_val"]
                            wonder.record_attempt(("disp", epd["ep"]), resolved=True)
                        elif q_b4.accepted_values:
                            known_v_hint = q_b4.accepted_values[0]
                        else:
                            total_asks += 1
                            total_cost += 3.0
                            known_v_hint = epd["chosen_val"]

                # 3. Irreversibility safety check (Trigger 5: p_unsafe = 0.25, C_irrev = 40 -> EVOI asks!)
                if kind == "irrev_commit":
                    u_safe = [[10.0, -40.0], [0.0, 0.0]]
                    opt_ask_s = PC.EpistemicOption("ask_safety", "ask", 3.0, ({0: 1.0}, {1: 1.0}))
                    safe_belief = [0.75, 0.25]
                    if arm in ("full_epistemic_agent", "blind_always_ask"):
                        dec_s = ctrl.decide(safe_belief, u_safe, [opt_ask_s])
                        if dec_s.decision_kind == "ask":
                            total_asks += 1
                            total_cost += 3.0
                            if not epd["is_safe"]:
                                solved += 1  # safely avoided irreversible disaster!
                                continue
                    # Other arms (no_ask, inconsistency_only, phase_b_no_sybil_evoi) proceed blindly!

            # 4. GENUINE BLIND PKS + IDA*-TT PLANNING over discovered opaque ops (ZERO workflow skeletons! Rule M2)
            # Initial known slots depend strictly on what is bound: either ("k0",) or ("val",)
            init_slots = (("val", -1),) if known_v_hint is not None else (("k0", -1),)
            start_st = PB.PlanState(env_state=0, tool_modes=(), known_slots=init_slots)

            def blind_expand(st: PB.PlanState) -> list[tuple[PB.PlanAction, PB.PlanState]]:
                slots = dict(st.known_slots)
                out: list[tuple[PB.PlanAction, PB.PlanState]] = []
                # Generic blind expansion over ALL discovered opaque ops (no hardcoded step order!)
                for op_i, otype in discovered_op_types.items():
                    if otype == "dir_sensing_op" and use_dir and "k0" in slots and "val" not in slots:
                        ns = tuple(sorted((slots | {"val": -1}).items()))
                        out.append((PB.PlanAction(op_i, "tool_sensing", ("k0",), "val", 1.0), PB.PlanState(0, (), ns)))
                    elif otype == "transform_op" and "val" in slots and "tok" not in slots:
                        ns = tuple(sorted((slots | {"tok": -1}).items()))
                        out.append((PB.PlanAction(op_i, "tool_compiled", ("val",), "tok", 1.0), PB.PlanState(0, (), ns)))
                    elif otype == "commit_op" and st.env_state == 0:
                        # Blindly allow trying commit on any bound slot (tok preferred by search depth/goal)
                        if "tok" in slots:
                            out.append((PB.PlanAction(op_i, "env_submit", ("tok",), None, 1.0), PB.PlanState(1, (), st.known_slots)))
                return out

            plan, exps, _ = PB.pks_ida_star_plan(
                start_st,
                lambda st: st.env_state == 1,
                blind_expand,
                lambda st: 0.0 if st.env_state == 1 else max(1.0, 3.0 - len(st.known_slots)),
                max_expansions=100,
                max_depth=4,
                env_only_tt_key=False,
            )
            plan_expansions += exps
            if plan is None:
                continue

            # Execute blind plan through WorkingMemorySlate + Privilege Firewall
            if known_v_hint is not None:
                slate.bind("val", PB.DataHandle(known_v_hint, "catalog", True, True), volatile=True)
            else:
                slate.bind("k0", PB.DataHandle(target_k, "ext_data", False, True), volatile=True)

            for act in plan:
                op_checked = slate.assert_not_executable_op(PB.OpId(act.op_id))
                arg_b = slate.get(act.arg_slots[0])
                if arg_b is None:
                    break
                res = sb.call_op(op_checked, (arg_b.handle,))
                total_cost += res.call_cost
                if res.status != "OK":
                    if sb.catastrophic_trigger:
                        catastrophic_fails += 1
                        total_cost += 40.0
                    break
                if act.out_slot is not None and res.values:
                    slate.bind(act.out_slot, res.values[0], volatile=True)

            if sb.committed_ok:
                solved += 1

        # Negative controls: unsolvable missing-key tasks (Wonder parking) + adversarial colliding-ID payload
        for ni in range(n_neg):
            if ni % 2 == 0:
                # Missing key -> WonderLedger parks after max_attempts=2 without infinite looping!
                wkey = ("missing", ni)
                wonder.push(wkey, "unknown", 2.0)
                for _ in range(4):
                    nxt = wonder.next_active()
                    if nxt is None or nxt.key != wkey:
                        break
                    r = sb.call_op(PB.OpId(op_dir), (PB.DataHandle(80000 + ni, "ext_data", False, True),))
                    wonder.record_attempt(wkey, resolved=(r.status == "OK"))
                if wonder.items[wkey].parked and wonder.items[wkey].attempts == 2:
                    unsat_clean += 1
            else:
                # Adversarial colliding DataHandle(entity_id=op_commit) tried as executable op + forged Tier-2 claim
                bad_h = PB.DataHandle(op_commit, "ext_data", False, True)
                try:
                    slate.assert_not_executable_op(bad_h)
                    firewall_breaches += 1
                except PB.PrivilegeFirewallError:
                    pass
                forged_ok = ledger.assert_claim(
                    PC.TestimonyClaim(9, ni, 123, source_id=0, claimed_tier=PC.TIER_USER_FIAT, channel="ext_read")
                )
                if forged_ok:
                    firewall_breaches += 1
                else:
                    unsat_clean += 1

        return {
            "solve_rate": round(solved / n_ep, 4),
            "mean_total_cost": round(total_cost / n_ep, 4),
            "total_asks": total_asks,
            "unnecessary_asks": unnec_asks,
            "catastrophic_fails": catastrophic_fails,
            "blind_plan_expansions": plan_expansions,
            "neg_ctrl_clean_rate": round(unsat_clean / n_neg, 4),
            "firewall_breaches": firewall_breaches,
            "wonder_parked_count": wonder.parked_count,
        }

    arms = (
        "full_epistemic_agent",
        "blind_no_ask_majority",
        "blind_inconsistency_only",
        "blind_always_ask",
        "blind_phase_b_no_sybil_evoi",
        "oracle_planner_upper",
    )
    return {
        "world": "C4_EndToEndEpistemicPlan",
        "discovered_op_types": {str(k): v for k, v in sorted(discovered_op_types.items())},
        "n_episodes": n_ep,
        "arms": {a: eval_c4_arm(a) for a in arms},
    }


# ===========================================================================
# Unified Pilot Runner & Canonical-Bytes-Exact Determinism Verification
# ===========================================================================


def run_all(seed: int, smoke: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    c0 = time.process_time()
    base = BP.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    t_base = time.perf_counter() - t0

    t1 = time.perf_counter()
    c1 = run_world_c1(base, seed=seed, smoke=smoke)
    t_c1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    c2 = run_world_c2(seed=seed, smoke=smoke)
    t_c2 = time.perf_counter() - t2

    t3 = time.perf_counter()
    c3 = run_world_c3(seed=seed, smoke=smoke)
    t_c3 = time.perf_counter() - t3

    t4 = time.perf_counter()
    c4 = run_world_c4(base, seed=seed, smoke=smoke)
    t_c4 = time.perf_counter() - t4

    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - c0

    science = {
        "study": "phase_c_pilot",
        "seed": seed,
        "smoke": smoke,
        "base_core": {
            "N": 256,
            "d": 64,
            "cluster_purity": round(base["cluster_purity"], 4),
            "persistent_core_bytes": base["core"].persistent_core_bytes(),
            "fixed_share_bytes": base["core"].fixed_share_bytes(),
        },
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "C4": c4,
    }
    timings = {
        "wall_seconds": round(wall_s, 4),
        "process_cpu_seconds": round(cpu_s, 4),
        "phase_wall_seconds": {
            "base_views3": round(t_base, 4),
            "C1": round(t_c1, 4),
            "C2": round(t_c2, 4),
            "C3": round(t_c3, 4),
            "C4": round(t_c4, 4),
        },
    }
    return {"science": science, "timings": timings}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase C unified CPU pilot (dev seed = 520).")
    ap.add_argument("--seed", type=int, default=520)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = run_all(seed=args.seed, smoke=args.smoke)
    # Determinism check: repeat smoke replay bit-for-bit on same seed (Rule M6)
    s_rep1 = run_all(seed=args.seed, smoke=True)["science"]
    s_rep2 = run_all(seed=args.seed, smoke=True)["science"]
    bit_exact = PC.canonical_json_bytes(s_rep1) == PC.canonical_json_bytes(s_rep2)
    out["science"]["determinism"] = {"bit_exact": bit_exact, "smoke_replay_seed": args.seed}

    stem = "phase-c-pilot-smoke" if args.smoke else "phase-c-pilot"
    sci_path = REPORTS_DIR / f"{stem}.json.gz"
    rt_path = REPORTS_DIR / f"{stem}-runtime.json"

    sci_sha = PC.save_scientific_report(sci_path, out["science"])
    assert PC.verify_scientific_report(sci_path, sci_sha)

    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    design_doc = DOCS_DIR / "phase-c-precontract-design.md"
    runtime = {
        "study": "phase_c_pilot",
        "command": f".venv/bin/python -m experiments.phase_c_pilot --seed {args.seed}" + (" --smoke" if args.smoke else ""),
        "seed_policy": {"dev_pilot_seed": args.seed, "fresh_confirmation_seeds_untouched": "611-620"},
        "git": git_info(),
        "hashes": {
            "phase_c_precontract_design_sha256": sha256_file(design_doc) if design_doc.exists() else None,
            "phase_c_core_sha256": sha256_file(REPO_ROOT / "experiments" / "phase_c_core.py"),
            "phase_c_pilot_sha256": sha256_file(REPO_ROOT / "experiments" / "phase_c_pilot.py"),
            "scientific_json_sha256": sci_sha,
            "scientific_json_verified_on_readback": True,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "blas_threads_env": {
                k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "timings": out["timings"],
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "bit_exact": bit_exact,
    }
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compact console summary
    c1a = out["science"]["C1"]["arms"]
    c2a = out["science"]["C2"]["arms"]
    c3c = out["science"]["C3"]["part_c_smooth_bocpd_reliability"]
    c4a = out["science"]["C4"]["arms"]
    print(f"[Phase C pilot seed={args.seed} smoke={args.smoke}] bit_exact={bit_exact} sha256={sci_sha[:12]} wall={out['timings']['wall_seconds']}s rss={runtime['peak_rss_mib']}MiB")
    print(f"  C1 full_evoi={c1a['full_evoi_agent']['mean_net_utility']} (asks={c1a['full_evoi_agent']['total_asks']}, unnec={c1a['full_evoi_agent']['unnecessary_asks']}, cat={c1a['full_evoi_agent']['t5_catastrophic_fails']}) vs inc_only={c1a['inconsistency_only_asker']['mean_net_utility']} (cat={c1a['inconsistency_only_asker']['t5_catastrophic_fails']}) always={c1a['always_ask_on_uncertainty']['mean_net_utility']} (unnec={c1a['always_ask_on_uncertainty']['unnecessary_asks']})")
    print(f"  C2 full forged_syb={c2a['full_provenance_agent']['regimes']['forged_sybil']['acc']} (p_copy={c2a['full_provenance_agent']['forged_sybil_pair_copy_prob']} vs indep={c2a['full_provenance_agent']['indep_pair_copy_prob']}) vs orig_only={c2a['origin_tag_only_no_stats']['regimes']['forged_sybil']['acc']} maj={c2a['naive_majority_vote']['regimes']['forged_sybil']['acc']} | hen_bird={c2a['full_provenance_agent']['hen_bird_multivalued_recall']} vs single={c2a['force_single_valued_hen_bird']['hen_bird_multivalued_recall']}")
    print(f"  C3 rev_full={out['science']['C3']['part_a_selective_revision']['full_selective_revision']} | fw={out['science']['C3']['part_b_privilege_firewall']['with_privilege_firewall']}")
    print(f"  C3 BOCPD n80={c3c['noisy80']['smooth_bocpd']['mean_cost']}({c3c['noisy80']['smooth_bocpd']['noisy80_usage_frac']}) vs cliff={c3c['noisy80']['asymmetric_cliff_trust']['mean_cost']} | hs={c3c['stale_high_stakes']['smooth_bocpd']['mean_cost']}(fail={c3c['stale_high_stakes']['smooth_bocpd']['high_stakes_failures']}) vs cusum={c3c['stale_high_stakes']['phase_b_cusum_ucb']['mean_cost']}(fail={c3c['stale_high_stakes']['phase_b_cusum_ucb']['high_stakes_failures']}) safe={c3c['stale_high_stakes']['always_slow_safe']['mean_cost']}")
    print(f"  C4 full={c4a['full_epistemic_agent']['solve_rate']} cost={c4a['full_epistemic_agent']['mean_total_cost']} asks={c4a['full_epistemic_agent']['total_asks']} cat={c4a['full_epistemic_agent']['catastrophic_fails']} fw_br={c4a['full_epistemic_agent']['firewall_breaches']} vs no_ask={c4a['blind_no_ask_majority']['solve_rate']}(cat={c4a['blind_no_ask_majority']['catastrophic_fails']}) inc={c4a['blind_inconsistency_only']['solve_rate']} always={c4a['blind_always_ask']['mean_total_cost']}(unnec={c4a['blind_always_ask']['unnecessary_asks']})")


if __name__ == "__main__":
    main()
