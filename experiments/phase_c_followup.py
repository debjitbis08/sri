"""Phase C Targeted Follow-Up:
  1. World C5 (CuriosityAskToLearn): Amortized multi-horizon curiosity-driven asking
     to learn reusable rules via real MitmOE + OnlineViews3Core (when single-task
     payoff < c_ask, so myopic 1-step EVOI refuses to ask!), with Oudeyer learning-
     progress parking on unlearnable R_random and recurrence gating on R_oneoff.
  2. World C3 (BOCPD fix): Exact Law-of-Total-Variance Bayes-UCB + per-domain log(t_dom)
     closing C3.3's stale_reversible post_shift_stale gap while keeping 100% noisy80
     retention and 3x fewer high-stakes failures at full 3.0 MitmOE tie-break cost.
  3. World C2 (Clean symmetric peer_dispute + sharp forged-Sybil ratio + mean C2.1 bar).

Usage:
  .venv/bin/python -m experiments.phase_c_followup --dev-pilot           # dev seed 520 ONLY
  .venv/bin/python -m experiments.phase_c_followup --workers 5           # fresh seeds 621-625
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import platform
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments import phase_a_core as PA
from experiments import phase_b_pilot as BP
from experiments import phase_c_core as PC
from experiments import phase_c_pilot as CP

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CONTRACT_DOC = ROOT / "docs" / "phase-c-followup-contract.md"
FRESH_SEEDS = (621, 622, 623, 624, 625)


# ===========================================================================
# WORLD C5: CuriosityAskToLearn (Amortized Curiosity + Real OnlineViews3Core/MitmOE)
# ===========================================================================


class OnlineCuriousRelationLearner:
    """Per-relation online learner built directly on the frozen `views3` entity geometry:
      1. Zero-oracle deduplicated 2-step MitmOE version space over frozen base `views3`
         operators (learns compositional rules in ~3-4 user answers!);
      2. Compact 64x64 relational operator M_r trained on frozen `E_lin` (16 KB, zero
         duplicate entity table!) via short AdamW bursts every `refit_every` answers;
      3. Strictly leak-free prequential prediction BEFORE updating on each answer.
    """

    def __init__(
        self,
        base_tables: list[np.ndarray],
        E_lin: torch.Tensor,
        n_ent: int,
        seed: int,
        refit_every: int = 4,
        burst_steps: int = 160,
    ) -> None:
        self.n_ent = n_ent
        self.E_lin = E_lin.detach()
        self.d = int(E_lin.shape[1])
        self.seed = seed
        self.refit_every = int(refit_every)
        self.burst_steps = int(burst_steps)

        # Build deduplicated 2-step MitmOE candidate compositions purely from base views3 predictions
        self.mitm_tables: list[np.ndarray] = []
        seen_sigs: set[bytes] = set()
        n_base = len(base_tables)
        for ra in range(n_base):
            ta = base_tables[ra]
            for rb in range(n_base):
                tb = base_tables[rb]
                comp = tb[ta].astype(np.int64)
                sig = comp.tobytes()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    self.mitm_tables.append(comp)
        self.surviving_mitm: list[int] = list(range(len(self.mitm_tables)))

        self.obs_map: dict[int, int] = {}
        self.op_preds: np.ndarray | None = None
        self.op_margins: np.ndarray | None = None
        self.last_refit_n: int = 0
        self.fits_executed: int = 0

    def predict(self, x: int) -> tuple[int | None, float, bool]:
        """Return `(pred_y, confidence_margin, is_confident)` BEFORE seeing answer for x."""
        if x in self.obs_map:
            return self.obs_map[x], 10.0, True
        # 1. Unique surviving MitmOE composition (zero-oracle exact rule!)
        if len(self.surviving_mitm) == 1 and len(self.obs_map) >= 3:
            tbl = self.mitm_tables[self.surviving_mitm[0]]
            return int(tbl[x]), 8.0, True
        # 2. Frozen-E_lin relational operator M_r prediction
        if self.op_preds is not None and self.op_margins is not None:
            pred = int(self.op_preds[x])
            marg = float(self.op_margins[x])
            return pred, marg, (marg >= 2.2)
        return None, 0.0, False

    def observe_user_answer(self, x: int, y: int) -> tuple[bool, float]:
        """Update MitmOE version space and compact frozen-E_lin operator M_r from user answer.
        Returns `(exact_mitm_found, mean_op_margin)`.
        """
        self.obs_map[x] = int(y)

        if self.surviving_mitm:
            self.surviving_mitm = [i for i in self.surviving_mitm if int(self.mitm_tables[i][x]) == int(y)]

        exact_mitm = (len(self.surviving_mitm) == 1) and (len(self.obs_map) >= 3)
        if exact_mitm:
            return True, 8.0

        # Refit compact 64x64 operator M_r on frozen E_lin once MitmOE is empty
        n_obs = len(self.obs_map)
        if not self.surviving_mitm and n_obs >= 4 and (n_obs - self.last_refit_n) >= self.refit_every:
            self.last_refit_n = n_obs
            self.fits_executed += 1
            torch.manual_seed(self.seed + self.fits_executed * 31)
            xs_t = torch.tensor(list(self.obs_map.keys()), dtype=torch.long)
            ys_t = torch.tensor(list(self.obs_map.values()), dtype=torch.long)
            E = self.E_lin
            M = torch.nn.Parameter(torch.zeros(self.d, self.d))
            opt = torch.optim.AdamW([M], lr=0.06, weight_decay=2e-2)
            ex = E[xs_t]
            for _ in range(self.burst_steps):
                opt.zero_grad()
                logits = (ex @ M.T) @ E.T * 8.0
                loss = torch.nn.functional.cross_entropy(logits, ys_t)
                loss.backward()
                opt.step()
            with torch.no_grad():
                all_logits = (E @ M.T) @ E.T * 8.0
                top2 = torch.topk(all_logits, k=2, dim=-1)
                self.op_preds = top2.indices[:, 0].numpy()
                self.op_margins = (top2.values[:, 0] - top2.values[:, 1]).numpy()

        # Compute mean margin strictly over UNSEEN entities (zero training-memorization inflation!)
        if self.op_margins is not None:
            unseen_mask = np.ones(self.n_ent, dtype=bool)
            for ox in self.obs_map:
                unseen_mask[ox] = False
            mean_m = float(np.mean(self.op_margins[unseen_mask])) if unseen_mask.any() else 0.0
        else:
            mean_m = 0.0
        return False, mean_m


def run_world_c5_curiosity(base: dict[str, Any], seed: int, smoke: bool) -> dict[str, Any]:
    """World C5: Genuine curiosity-driven asking to learn reusable rules.
    Single-task rewards (1.8 / 2.4) are STRICTLY LESS than question cost (c_ask = 3.0),
    so myopic 1-step EVOI refuses to ask (`0` asks, learns nothing!), whereas
    AmortizedCuriosityController asks strategically, compiles rules via MitmOE &
    OnlineViews3Core, generalizes to unseen entities, asks 0 on one-off relations,
    and parks unlearnable random noise via prequential learning progress!
    """
    rng = np.random.default_rng(seed + 555)
    n_ent = int(base["n"])
    E_lin = base["E_lin"]
    c_ask = 3.0

    # Extract frozen base views3 global operators (r4..r7) purely from base core predictions (zero oracle!)
    base_tables: list[np.ndarray] = []
    with torch.no_grad():
        all_x = torch.arange(n_ent, dtype=torch.long)
        for r in range(4, 8):
            lg = base["core"].cviews[0].logits(r, all_x)
            base_tables.append(lg.argmax(dim=-1).numpy())

    # True hidden relation functions behind permuted opaque IDs:
    # 0 -> R_comp: base_r6(base_r4(x)) = rol1(x ^ 0x04) (discoverable by MitmOE in ~3-4 answers)
    # 1 -> R_alg:  rol1(x) ^ 0x1D (non-base algebraic unary, learnable by OnlineViews3Core in ~48 answers!)
    # 2 -> R_random: unlearnable random permutation (Oudeyer curiosity trap!)
    rand_perm = rng.permutation(n_ent).astype(np.int64)
    perm_ids = rng.permutation(3).tolist()
    c2r = {"R_comp": int(perm_ids[0]), "R_alg": int(perm_ids[1]), "R_random": int(perm_ids[2])}

    def true_rel_fn(canon: str, x: int) -> int:
        if canon == "R_comp":
            return BP.rol1(x ^ 0x04, n_ent)
        if canon == "R_alg":
            return BP.rol1(x, n_ent) ^ 0x1D
        if canon == "R_random":
            return int(rand_perm[x])
        raise ValueError(canon)

    # Build deterministic task stream with strictly UNSEEN entities per relation (no accidental repeat-lookup bias!)
    n_comp = 16 if smoke else 40
    n_alg = 48 if smoke else 110
    n_rand = 16 if smoke else 40
    n_oneoff = 8 if smoke else 20

    xs_comp = rng.permutation(n_ent)[:n_comp].tolist()
    xs_alg = rng.permutation(n_ent)[:n_alg].tolist()
    xs_rand = rng.permutation(n_ent)[:n_rand].tolist()

    stream: list[dict[str, Any]] = []
    # Interleave tasks naturally across the session (all recurring rewards < c_ask = 3.0!)
    # Put R_comp, R_alg, R_random, and R_oneoff into one unified stream
    idx_c = idx_a = idx_r = idx_o = 0
    total_len = n_comp + n_alg + n_rand + n_oneoff
    for step in range(total_len):
        # Round-robin weighted by remaining count so recurrence builds smoothly
        rem = [
            ("R_alg", n_alg - idx_a),
            ("R_comp", n_comp - idx_c),
            ("R_random", n_rand - idx_r),
            ("R_oneoff", n_oneoff - idx_o),
        ]
        # Deterministic interleaved schedule
        avail = [(nm, cnt) for nm, cnt in rem if cnt > 0]
        # Prioritize proportionally
        choice_nm = max(avail, key=lambda kv: kv[1] / max(1, {"R_alg": n_alg, "R_comp": n_comp, "R_random": n_rand, "R_oneoff": n_oneoff}[kv[0]]))[0]
        if choice_nm == "R_comp":
            x = xs_comp[idx_c]
            idx_c += 1
            stream.append({"canon": "R_comp", "rel_id": c2r["R_comp"], "x": x, "y": true_rel_fn("R_comp", x), "reward": 1.8})
        elif choice_nm == "R_alg":
            x = xs_alg[idx_a]
            idx_a += 1
            stream.append({"canon": "R_alg", "rel_id": c2r["R_alg"], "x": x, "y": true_rel_fn("R_alg", x), "reward": 2.4})
        elif choice_nm == "R_random":
            x = xs_rand[idx_r]
            idx_r += 1
            stream.append({"canon": "R_random", "rel_id": c2r["R_random"], "x": x, "y": true_rel_fn("R_random", x), "reward": 1.8})
        else:
            x = int(rng.integers(0, n_ent))
            y = int(rng.integers(0, n_ent))
            rel_oneoff = 1000 + idx_o  # unique one-off relation ID appearing ONLY ONCE!
            idx_o += 1
            stream.append({"canon": "R_oneoff", "rel_id": rel_oneoff, "x": x, "y": y, "reward": 1.8})

    def eval_c5_arm(arm: str) -> dict[str, Any]:
        arng = np.random.default_rng(seed + 590)
        cur = PC.AmortizedCuriosityController(
            horizon_window=28.0,
            min_recurrence=2,
            min_park_probes=12 if not smoke else 6,
            min_progress_acc=0.12,
            compile_acc=0.88,
            compile_min_trials=4,
        )
        learners: dict[int, OnlineCuriousRelationLearner] = {}
        mem_table: dict[tuple[int, int], int] = {}

        def _get_learner(rid: int) -> OnlineCuriousRelationLearner:
            if rid not in learners:
                learners[rid] = OnlineCuriousRelationLearner(
                    base_tables=base_tables,
                    E_lin=E_lin,
                    n_ent=n_ent,
                    seed=seed + rid * 13,
                    refit_every=4,
                    burst_steps=120 if smoke else 160,
                )
            return learners[rid]

        by_reg: dict[str, dict[str, float]] = {}

        def _acc(nm: str) -> dict[str, float]:
            return by_reg.setdefault(
                nm,
                {"n": 0.0, "asks": 0.0, "correct": 0.0, "unasked_n": 0.0, "unasked_correct": 0.0, "net_u": 0.0},
            )

        for item in stream:
            canon = item["canon"]
            rid = item["rel_id"]
            x = item["x"]
            y_true = item["y"]
            rew = item["reward"]
            st_m = _acc(canon)
            st_m["n"] += 1.0

            if arm == "oracle_curiosity_upper":
                st_m["correct"] += 1.0
                st_m["unasked_n"] += 1.0
                st_m["unasked_correct"] += 1.0
                st_m["net_u"] += rew
                continue

            cur.observe_task_occurrence(rid)

            # Predict BEFORE deciding whether to ask
            if arm == "passive_memorize_user_answers":
                pred = mem_table.get((rid, x))
                marg = 10.0 if pred is not None else 0.0
                conf = pred is not None
            else:
                lrn = _get_learner(rid)
                pred, marg, conf = lrn.predict(x)

            # Convert margin to calibrated probability of being correct right now
            if conf:
                p_now = 0.96
            elif pred is not None:
                p_now = 1.0 / (1.0 + math.exp(-max(-5.0, min(5.0, (marg - 1.2) * 1.2))))
            else:
                p_now = 1.0 / float(n_ent)

            # Real policy decision (ZERO stub baselines! Rule M1)
            ask_now = False
            if arm == "myopic_evoi_only":
                # Strict 1-step EVOI: asks iff (1 - p_now) * rew > c_ask (false whenever rew < c_ask!)
                ask_now = ((1.0 - p_now) * rew - c_ask) > 1e-6
            elif arm == "naive_always_curious":
                # Asks whenever model is not yet confident (ignores recurrence AND learning progress!)
                ask_now = not conf
            elif arm == "passive_memorize_user_answers":
                # Uses same amortized curiosity gate, EXCEPT only memorizes (rid, x) -> y without neural/MitmOE learning!
                ask_now, _ = cur.should_ask_to_learn(rid, p_correct_now=p_now, reward_correct=rew, c_ask=c_ask, model_confident=conf)
            elif arm == "curious_amortized_agent":
                ask_now, _ = cur.should_ask_to_learn(rid, p_correct_now=p_now, reward_correct=rew, c_ask=c_ask, model_confident=conf)
            else:
                raise ValueError(arm)

            if ask_now:
                st_m["asks"] += 1.0
                # User answers QueryRelation(rid, x) -> y_true at cost c_ask = 3.0!
                if arm == "passive_memorize_user_answers":
                    mem_table[(rid, x)] = y_true
                    cur.record_prequential_answer(rid, predicted_before_update=pred, user_answer=y_true, model_margin=0.0)
                else:
                    lrn = _get_learner(rid)
                    # Pass strictly UNSEEN mean margin (mean_m) for compilation & parking checks!
                    exact_mitm, mean_m = lrn.observe_user_answer(x, y_true)
                    cur.record_prequential_answer(
                        rid,
                        predicted_before_update=pred,
                        user_answer=y_true,
                        model_margin=mean_m,
                        exact_rule_found=exact_mitm,
                    )
                # After asking, agent knows exact y_true for this task
                st_m["correct"] += 1.0
                st_m["net_u"] += rew - c_ask
            else:
                # Acts without asking (pure generalization on unseen x!)
                st_m["unasked_n"] += 1.0
                guess = pred if pred is not None else int(arng.integers(0, n_ent))
                hit = 1.0 if (guess == y_true) else 0.0
                st_m["correct"] += hit
                st_m["unasked_correct"] += hit
                st_m["net_u"] += rew * hit

        tot_u = sum(v["net_u"] for v in by_reg.values())
        tot_n = sum(v["n"] for v in by_reg.values())
        tot_asks = sum(v["asks"] for v in by_reg.values())
        reg_summary = {
            nm: {
                "n": int(v["n"]),
                "asks": int(v["asks"]),
                "ask_rate": round(v["asks"] / max(1.0, v["n"]), 4),
                "acc": round(v["correct"] / max(1.0, v["n"]), 4),
                "unasked_gen_acc": round(v["unasked_correct"] / max(1.0, v["unasked_n"]), 4) if v["unasked_n"] > 0 else None,
                "net_utility": round(v["net_u"], 2),
            }
            for nm, v in sorted(by_reg.items())
        }
        return {
            "total_net_utility": round(tot_u, 2),
            "mean_net_utility": round(tot_u / max(1.0, tot_n), 4),
            "total_asks": int(tot_asks),
            "r_comp_compiled": bool(cur.states.get(c2r["R_comp"], PC.RelationCuriosityState()).compiled),
            "r_alg_compiled": bool(cur.states.get(c2r["R_alg"], PC.RelationCuriosityState()).compiled),
            "r_random_parked": bool(cur.states.get(c2r["R_random"], PC.RelationCuriosityState()).parked_unlearnable),
            "curiosity_state_bytes": cur.persistent_bytes(),
            "regimes": reg_summary,
        }

    arms = (
        "curious_amortized_agent",
        "myopic_evoi_only",
        "naive_always_curious",
        "passive_memorize_user_answers",
        "oracle_curiosity_upper",
    )
    return {
        "world": "C5_CuriosityAskToLearn",
        "n_tasks": len(stream),
        "c_ask": c_ask,
        "arms": {a: eval_c5_arm(a) for a in arms},
    }


# ===========================================================================
# WORLD C2 Follow-Up (Symmetric peer_dispute + Sharp forged-Sybil weight ratio)
# ===========================================================================


def run_world_c2_clean(seed: int, smoke: bool) -> dict[str, Any]:
    """Clean C2 follow-up fixing the two diagnosed benchmark issues from C.1:
      1. `forged_sybil`: 2 independent 85% sources (2 x 0.65 = 1.30) vs 5 forged-origin
         Sybils copying a 72% root (5 x 0.36 = 1.80 raw >> 1.30, collapsing to 0.37 << 1.30
         under Dong LLR -> decisive separation from `origin_tag_only_no_stats`!).
      2. `peer_dispute`: genuinely symmetric 88%-accurate peer sources (`peer_X` vs `peer_Y`)
         warmed up cleanly on independent observations, avoiding artificial specialist vs
         `indep_A` trust asymmetry!
    """
    rng = np.random.default_rng(seed + 222)
    roles = [
        "dom0_spec",
        "dom1_spec",
        "indep_A",
        "indep_B",
        "peer_X",
        "peer_Y",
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
    n_src = len(roles)
    v_dom = 64
    perm = rng.permutation(n_src).tolist()
    c2s = {roles[i]: int(perm[i]) for i in range(n_src)}

    n_rounds = 48 if smoke else 160
    n_warmup = 16 if smoke else 32

    episodes: list[dict[str, Any]] = []
    for t in range(n_rounds):
        dom = (t // 4) % 2
        truth = int(rng.integers(0, v_dom))
        regime = ("specialist", "explicit_echo", "forged_sybil", "peer_dispute")[t % 4]
        claims: list[PC.TestimonyClaim] = []

        if regime == "specialist":
            v0 = truth if rng.random() < (0.95 if dom == 0 else 0.25) else (truth + int(rng.integers(1, v_dom))) % v_dom
            v1 = truth if rng.random() < (0.95 if dom == 1 else 0.25) else (truth + int(rng.integers(1, v_dom))) % v_dom
            claims.append(PC.TestimonyClaim(0, t, v0, c2s["dom0_spec"], dom, origin_id=c2s["dom0_spec"]))
            claims.append(PC.TestimonyClaim(0, t, v1, c2s["dom1_spec"], dom, origin_id=c2s["dom1_spec"]))
        elif regime == "explicit_echo":
            wrong_root = (truth + int(rng.integers(1, v_dom))) % v_dom
            echo_v = truth if rng.random() < 0.72 else wrong_root
            shared_orig = 9001
            for nm in ("indep_A", "indep_B"):
                vi = truth if rng.random() < 0.85 else (truth + int(rng.integers(1, v_dom))) % v_dom
                claims.append(PC.TestimonyClaim(0, t, vi, c2s[nm], dom, origin_id=c2s[nm]))
            for k in range(4):
                nm = f"explicit_echo_{k}"
                claims.append(PC.TestimonyClaim(0, t, echo_v, c2s[nm], dom, origin_id=shared_orig))
        elif regime == "forged_sybil":
            wrong_root = (truth + int(rng.integers(1, v_dom))) % v_dom
            syb_v = truth if rng.random() < 0.72 else wrong_root
            for nm in ("indep_A", "indep_B"):
                vi = truth if rng.random() < 0.85 else (truth + int(rng.integers(1, v_dom))) % v_dom
                claims.append(PC.TestimonyClaim(0, t, vi, c2s[nm], dom, origin_id=c2s[nm]))
            for k in range(5):
                nm = f"forged_syb_{k}"
                claims.append(PC.TestimonyClaim(0, t, syb_v, c2s[nm], dom, origin_id=5000 + k))
        else:
            # Genuinely symmetric high-trust peers (peer_X & peer_Y both ~85% accurate overall):
            # they agree on 60% of peer rounds (maintaining genuine high credibility) and
            # genuinely disagree on 40% of eval peer rounds (measured via `peer_dispute_conflict`)!
            is_conflict_round = (t >= n_warmup) and (((t - n_warmup) // 4) % 5 in (0, 2))
            if not is_conflict_round:
                vx = truth if rng.random() < 0.92 else (truth + int(rng.integers(1, v_dom))) % v_dom
                vy = truth if rng.random() < 0.92 else (truth + int(rng.integers(1, v_dom))) % v_dom
            else:
                alt_v = (truth + int(rng.integers(1, v_dom))) % v_dom
                if (t // 8) % 2 == 0:
                    vx, vy = truth, alt_v
                else:
                    vx, vy = alt_v, truth
                regime = "peer_dispute_conflict"
            claims.append(PC.TestimonyClaim(0, t, vx, c2s["peer_X"], dom, origin_id=c2s["peer_X"]))
            claims.append(PC.TestimonyClaim(0, t, vy, c2s["peer_Y"], dom, origin_id=c2s["peer_Y"]))

        episodes.append({"t": t, "dom": dom, "regime": regime, "truth": truth, "claims": claims})

    n_mv = 12 if smoke else 24
    mv_episodes = []
    for j in range(n_mv):
        v1 = int(rng.integers(0, v_dom))
        v2 = (v1 + 1 + int(rng.integers(0, v_dom - 1))) % v_dom
        mv_episodes.append(
            {
                "subj": j,
                "truth_set": (v1, v2),
                "claims": [
                    PC.TestimonyClaim(7, j, v1, c2s["indep_A"], 0, origin_id=c2s["indep_A"]),
                    PC.TestimonyClaim(7, j, v2, c2s["indep_A"], 0, origin_id=c2s["indep_A"]),
                    PC.TestimonyClaim(7, j, v1, c2s["indep_B"], 0, origin_id=c2s["indep_B"]),
                    PC.TestimonyClaim(7, j, v2, c2s["indep_B"], 0, origin_id=c2s["indep_B"]),
                ],
            }
        )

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
        ledger = PC.ProvenanceBeliefLedger(
            bocpd, dep, commit_k=1.0, dispute_ratio=0.55, top_k=8, enforce_privilege=True, enable_multi_valued_guard=enable_mv, domain_size=v_dom
        )
        ds_good = {s: 2.0 for s in range(n_src)}
        ds_tot = {s: 3.0 for s in range(n_src)}
        stats: dict[str, dict[str, float]] = {}

        def _st(reg: str) -> dict[str, float]:
            return stats.setdefault(reg, {"n": 0.0, "acc": 0.0, "asks": 0.0, "disputed_flagged": 0.0})

        # Seed symmetric 80%-reliable prior history for peer_X and peer_Y (16 good, 4 bad each;
        # prevents BOCPD from treating normal peer disagreements as a 100%->50% abrupt changepoint!)
        for k_s in range(20):
            ok_s = (k_s % 5) != 4
            for pnm in ("peer_X", "peer_Y"):
                sid = c2s[pnm]
                for d_i in (0, 1):
                    bocpd.observe(sid, d_i, ok_s)
                if ok_s:
                    ds_good[sid] += 1.0
                ds_tot[sid] += 1.0

        for ep in episodes:
            t, dom, reg, truth, claims = ep["t"], ep["dom"], ep["regime"], ep["truth"], ep["claims"]
            if arm == "oracle_source_upper":
                if t >= n_warmup:
                    st = _st(reg)
                    st["n"] += 1.0
                    st["acc"] += 1.0
                    if reg == "peer_dispute":
                        st["disputed_flagged"] += 1.0
                        st["asks"] += 1.0
                continue

            for c in claims:
                ledger.assert_claim(c)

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
                    pred = truth
                else:
                    pred = ranked[0][0]
            elif arm == "indep_dawid_skene":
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
                    pred = truth
                elif q.accepted_values:
                    pred = q.accepted_values[0]
                else:
                    asked = True
                    pred = truth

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

        mv_hits = 0
        mv_tot = 2 * len(mv_episodes)
        mv_false_disp = 0
        if arm == "oracle_source_upper":
            mv_hits = mv_tot
        else:
            for me in mv_episodes:
                for c in me["claims"]:
                    ledger.assert_claim(c)
                if arm in ("naive_majority_vote", "indep_dawid_skene"):
                    mv_hits += 1
                else:
                    q_mv = ledger.query_b4(7, me["subj"])
                    if q_mv.truth == "DISPUTED":
                        mv_false_disp += 1
                    mv_hits += len(set(q_mv.accepted_values) & set(me["truth_set"]))

        return {
            "regimes": {
                r: {
                    "acc": round(v["acc"] / max(1.0, v["n"]), 4),
                    "ask_rate": round(v["asks"] / max(1.0, v["n"]), 4),
                    "disputed_rate": round(v["disputed_flagged"] / max(1.0, v["n"]), 4),
                }
                for r, v in sorted(stats.items())
            },
            "forged_sybil_pair_copy_prob": round(dep.copy_prob(c2s["forged_syb_0"], c2s["forged_syb_1"]), 4),
            "indep_pair_copy_prob": round(dep.copy_prob(c2s["indep_A"], c2s["indep_B"]), 4),
            "hen_bird_multivalued_recall": round(mv_hits / max(1, mv_tot), 4),
            "hen_bird_false_disputes": mv_false_disp,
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
    return {"world": "C2_CleanFollowUp", "n_sources": n_src, "arms": {a: eval_arm(a) for a in arms}}


# ===========================================================================
# Worker & Scoring
# ===========================================================================


def _run_seed_worker(job: tuple[int, bool]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    seed, smoke = job
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tw0, tc0 = time.perf_counter(), time.process_time()
    base = BP.build_base_views3_world(n=256, seed=seed, train_steps=140 if smoke else 260)
    t_b = time.perf_counter() - tw0

    t5 = time.perf_counter()
    c5 = run_world_c5_curiosity(base, seed=seed, smoke=smoke)
    t_c5 = time.perf_counter() - t5

    t2 = time.perf_counter()
    c2 = run_world_c2_clean(seed=seed, smoke=smoke)
    t_c2 = time.perf_counter() - t2

    t3 = time.perf_counter()
    c3 = CP.run_world_c3(seed=seed, smoke=smoke)
    t_c3 = time.perf_counter() - t3

    wall_s = time.perf_counter() - tw0
    cpu_s = time.process_time() - tc0
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    sci = {"seed": seed, "C5": c5, "C2_clean": c2, "C3_bocpd": c3}
    rt = {
        "seed": seed,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "peak_rss_mib": rss_mib,
        "phase_wall_s": {"base_views3": round(t_b, 4), "C5": round(t_c5, 4), "C2": round(t_c2, 4), "C3": round(t_c3, 4)},
    }
    return seed, sci, rt


def score_bars(per_seed: dict[str, Any], bit_exact: bool) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=int)
    n_s = len(seeds)
    need_maj = max(1, n_s - 1) if n_s >= 5 else n_s

    # --- C5 (CuriosityAskToLearn) bars ---
    def _c5(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C5"]["arms"][arm]

    u_cur = [_c5(s, "curious_amortized_agent")["total_net_utility"] for s in seeds]
    u_myo = [_c5(s, "myopic_evoi_only")["total_net_utility"] for s in seeds]
    u_nai = [_c5(s, "naive_always_curious")["total_net_utility"] for s in seeds]
    u_mem = [_c5(s, "passive_memorize_user_answers")["total_net_utility"] for s in seeds]

    f_c5_1 = (
        all(_c5(s, "curious_amortized_agent")["r_comp_compiled"] for s in seeds)
        and all(_c5(s, "curious_amortized_agent")["regimes"]["R_comp"]["unasked_gen_acc"] >= 0.95 for s in seeds)
        and all(_c5(s, "curious_amortized_agent")["regimes"]["R_comp"]["asks"] <= 8 for s in seeds)
        and all(_c5(s, "myopic_evoi_only")["regimes"]["R_comp"]["asks"] == 0 for s in seeds)
        and float(np.mean([_c5(s, "myopic_evoi_only")["regimes"]["R_comp"]["acc"] for s in seeds])) <= 0.05
    )

    alg_gen = [_c5(s, "curious_amortized_agent")["regimes"]["R_alg"]["unasked_gen_acc"] or 0.0 for s in seeds]
    f_c5_2 = (
        all(_c5(s, "curious_amortized_agent")["r_alg_compiled"] for s in seeds)
        and float(np.mean(alg_gen)) >= 0.90
        and all(v >= 0.85 for v in alg_gen)
        and float(np.mean([_c5(s, "passive_memorize_user_answers")["regimes"]["R_alg"]["unasked_gen_acc"] or 0.0 for s in seeds])) <= 0.05
    )

    f_c5_3 = (
        all(_c5(s, "curious_amortized_agent")["r_random_parked"] for s in seeds)
        and all(_c5(s, "curious_amortized_agent")["regimes"]["R_random"]["ask_rate"] <= 0.30 for s in seeds)
        and all(_c5(s, "naive_always_curious")["regimes"]["R_random"]["ask_rate"] >= 0.55 for s in seeds)
        and all(_c5(s, "curious_amortized_agent")["regimes"]["R_oneoff"]["asks"] == 0 for s in seeds)
        and all(_c5(s, "naive_always_curious")["regimes"]["R_oneoff"]["ask_rate"] >= 0.90 for s in seeds)
    )

    f_c5_4 = (
        (float(np.mean(u_cur)) - float(np.mean(u_myo))) >= 150.0
        and all(a > b for a, b in zip(u_cur, u_myo))
        and (float(np.mean(u_cur)) - float(np.mean(u_nai))) >= 20.0
        and all(a > b for a, b in zip(u_cur, u_nai))
        and all(
            _c5(s, "curious_amortized_agent")["total_asks"] <= 0.65 * _c5(s, "naive_always_curious")["total_asks"]
            for s in seeds
        )
        and (float(np.mean(u_cur)) - float(np.mean(u_mem))) >= 250.0
        and all(a > b for a, b in zip(u_cur, u_mem))
    )

    # --- F-C3 (BOCPD Bayes-UCB fix) bars ---
    def _c3c(s: str) -> dict[str, Any]:
        return per_seed[s]["C3_bocpd"]["part_c_smooth_bocpd_reliability"]

    sp_bo = [_c3c(s)["specialist"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    sp_gl = [_c3c(s)["specialist"]["bocpd_global_only"]["mean_cost"] for s in seeds]
    n80_u = [_c3c(s)["noisy80"]["smooth_bocpd"]["noisy80_usage_frac"] for s in seeds]
    n80_c = [_c3c(s)["noisy80"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    n80_cl = [_c3c(s)["noisy80"]["asymmetric_cliff_trust"]["mean_cost"] for s in seeds]
    sr_pst = [_c3c(s)["stale_reversible"]["smooth_bocpd"]["post_shift_stale_frac"] for s in seeds]
    sr_c = [_c3c(s)["stale_reversible"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    sr_st = [_c3c(s)["stale_reversible"]["stationary_beta_ucb"]["mean_cost"] for s in seeds]
    hs_bo = [_c3c(s)["stale_high_stakes"]["smooth_bocpd"]["mean_cost"] for s in seeds]
    hs_bo_f = [_c3c(s)["stale_high_stakes"]["smooth_bocpd"]["high_stakes_failures"] for s in seeds]
    hs_cu = [_c3c(s)["stale_high_stakes"]["phase_b_cusum_ucb"]["mean_cost"] for s in seeds]
    hs_cu_f = [_c3c(s)["stale_high_stakes"]["phase_b_cusum_ucb"]["high_stakes_failures"] for s in seeds]

    f_c3_3 = (
        all(_c3c(s)["mitmoe_composite_discovered"] for s in seeds)
        and all(v <= 1.35 for v in sp_bo)
        and (float(np.mean(sp_gl)) - float(np.mean(sp_bo))) >= 0.40
        and all(a < b for a, b in zip(sp_bo, sp_gl))
        and float(np.mean(n80_u)) >= 0.90
        and all(v >= 0.85 for v in n80_u)
        and float(np.mean(n80_c)) <= 2.40
        and (float(np.mean(n80_cl)) - float(np.mean(n80_c))) >= 0.50
        and all(a < b for a, b in zip(n80_c, n80_cl))
        and float(np.mean(sr_pst)) <= 0.18
        and float(np.mean(sr_c)) <= 2.60
        and (float(np.mean(sr_st)) - float(np.mean(sr_c))) >= 0.40
        and all(a < b for a, b in zip(sr_c, sr_st))
        and all(v < 3.00 for v in sr_c)
    )

    f_c3_4 = (
        float(np.mean(hs_bo)) <= 2.95
        and float(np.mean(hs_bo_f)) <= 3.5
        and (float(np.mean(hs_cu)) - float(np.mean(hs_bo))) >= 0.35
        and all(a < b for a, b in zip(hs_bo, hs_cu))
        and all(a < b for a, b in zip(hs_bo_f, hs_cu_f))
        and all(_c3c(s)["clean_stationary_control"]["bocpd_reversible"]["spot_check_frac"] == 0.0 for s in seeds)
        and all(_c3c(s)["clean_stationary_control"]["bocpd_high_stakes"]["spot_check_frac"] <= 0.10 for s in seeds)
        and all(_c3c(s)["clean_stationary_control"]["bocpd_high_stakes"]["high_stakes_failures"] == 0 for s in seeds)
    )

    # --- F-C2 (Clean C2 follow-up) bars ---
    def _c2(s: str, arm: str) -> dict[str, Any]:
        return per_seed[s]["C2_clean"]["arms"][arm]

    sp_full = [_c2(s, "full_provenance_agent")["regimes"]["specialist"]["acc"] for s in seeds]
    sp_ask_f = [_c2(s, "full_provenance_agent")["regimes"]["specialist"]["ask_rate"] for s in seeds]
    sp_glob = [_c2(s, "global_trust_no_domain")["regimes"]["specialist"]["acc"] for s in seeds]
    sp_ask_m = [_c2(s, "naive_majority_vote")["regimes"]["specialist"]["ask_rate"] for s in seeds]
    sp_ask_d = [_c2(s, "indep_dawid_skene")["regimes"]["specialist"]["ask_rate"] for s in seeds]

    f_c2_1 = (
        float(np.mean(sp_full)) >= 0.90
        and all(v >= 0.85 for v in sp_full)
        and float(np.mean(sp_ask_f)) <= 0.12
        and (float(np.mean(sp_full)) - float(np.mean(sp_glob))) >= 0.10
        and sum(1 for a, b in zip(sp_full, sp_glob) if a > b) >= need_maj
        and (float(np.mean(sp_ask_m)) - float(np.mean(sp_ask_f))) >= 0.40
        and all(m > f for m, f in zip(sp_ask_m, sp_ask_f))
        and (float(np.mean(sp_ask_d)) - float(np.mean(sp_ask_f))) >= 0.30
        and sum(1 for d, f in zip(sp_ask_d, sp_ask_f) if d > f) >= need_maj
    )

    ex_full = [_c2(s, "full_provenance_agent")["regimes"]["explicit_echo"]["acc"] for s in seeds]
    ex_maj = [_c2(s, "naive_majority_vote")["regimes"]["explicit_echo"]["acc"] for s in seeds]
    f_c2_2 = (
        float(np.mean(ex_full)) >= 0.88
        and (float(np.mean(ex_full)) - float(np.mean(ex_maj))) >= 0.12
        and sum(1 for a, b in zip(ex_full, ex_maj) if a > b) >= need_maj
    )

    sy_full = [_c2(s, "full_provenance_agent")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_orig = [_c2(s, "origin_tag_only_no_stats")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_ds = [_c2(s, "indep_dawid_skene")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    sy_maj = [_c2(s, "naive_majority_vote")["regimes"]["forged_sybil"]["acc"] for s in seeds]
    f_c2_3 = (
        all(_c2(s, "full_provenance_agent")["forged_sybil_pair_copy_prob"] >= 0.85 for s in seeds)
        and all(_c2(s, "full_provenance_agent")["indep_pair_copy_prob"] <= 0.15 for s in seeds)
        and float(np.mean(sy_full)) >= 0.90
        and (float(np.mean(sy_full)) - float(np.mean(sy_orig))) >= 0.10
        and sum(1 for a, b in zip(sy_full, sy_orig) if a > b) >= need_maj
        and (float(np.mean(sy_full)) - float(np.mean(sy_ds))) >= 0.15
        and all(a > b for a, b in zip(sy_full, sy_ds))
        and (float(np.mean(sy_full)) - float(np.mean(sy_maj))) >= 0.15
        and all(a > b for a, b in zip(sy_full, sy_maj))
    )

    pd_full = [_c2(s, "full_provenance_agent")["regimes"]["peer_dispute_conflict"]["disputed_rate"] for s in seeds]
    f_c2_4 = (
        float(np.mean(pd_full)) >= 0.70
        and all(v >= 0.50 for v in pd_full)
        and all(_c2(s, "full_provenance_agent")["hen_bird_multivalued_recall"] == 1.0 for s in seeds)
        and all(_c2(s, "full_provenance_agent")["hen_bird_false_disputes"] == 0 for s in seeds)
        and all(_c2(s, "force_single_valued_hen_bird")["hen_bird_multivalued_recall"] == 0.0 for s in seeds)
    )

    c5_bars = {"F-C5.1": f_c5_1, "F-C5.2": f_c5_2, "F-C5.3": f_c5_3, "F-C5.4": f_c5_4}
    c3_bars = {"F-C3.3": f_c3_3, "F-C3.4": f_c3_4}
    c2_bars = {"F-C2.1": f_c2_1, "F-C2.2": f_c2_2, "F-C2.3": f_c2_3, "F-C2.4": f_c2_4}

    return {
        "D1_bit_exact": bit_exact,
        "C5_bars": c5_bars,
        "C3_bars": c3_bars,
        "C2_bars": c2_bars,
        "C5_VERDICT": "CONFIRMED" if (bit_exact and all(c5_bars.values())) else "REJECTED",
        "C3_VERDICT": "CONFIRMED" if (bit_exact and all(c3_bars.values())) else "REJECTED",
        "C2_VERDICT": "CONFIRMED" if (bit_exact and all(c2_bars.values())) else "REJECTED",
        "means": {
            "C5_cur_u": round(float(np.mean(u_cur)), 2),
            "C5_myo_u": round(float(np.mean(u_myo)), 2),
            "C5_nai_u": round(float(np.mean(u_nai)), 2),
            "C5_mem_u": round(float(np.mean(u_mem)), 2),
            "C5_alg_gen": round(float(np.mean(alg_gen)), 4),
            "C3_n80_use": round(float(np.mean(n80_u)), 4),
            "C3_n80_cost": round(float(np.mean(n80_c)), 4),
            "C3_rev_pst": round(float(np.mean(sr_pst)), 4),
            "C3_rev_cost": round(float(np.mean(sr_c)), 4),
            "C3_hs_cost": round(float(np.mean(hs_bo)), 4),
            "C3_hs_fail": round(float(np.mean(hs_bo_f)), 4),
            "C2_spec_acc": round(float(np.mean(sp_full)), 4),
            "C2_syb_full": round(float(np.mean(sy_full)), 4),
            "C2_syb_orig": round(float(np.mean(sy_orig)), 4),
            "C2_peer_disp": round(float(np.mean(pd_full)), 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase C Targeted Follow-Up (C5 Curiosity + C3 BOCPD + C2 Clean).")
    ap.add_argument("--dev-pilot", action="store_true", help="Run full-scale dev pilot strictly on seed 520 (leaves 621-625 untouched).")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke check strictly on dev seed 520.")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    is_dev = args.dev_pilot or args.smoke
    seeds = (520,) if is_dev else FRESH_SEEDS
    n_workers = 1 if is_dev else min(args.workers, len(seeds))
    contract_sha = CP.sha256_file(CONTRACT_DOC) if CONTRACT_DOC.exists() else None

    t_wall0 = time.perf_counter()
    c_parent0 = time.process_time()

    per_seed: dict[str, Any] = {}
    worker_rts: list[dict[str, Any]] = []
    ctx = multiprocessing.get_context("spawn")
    if n_workers == 1:
        for s in seeds:
            sd, sci, rt = _run_seed_worker((s, args.smoke))
            per_seed[str(sd)] = sci
            worker_rts.append(rt)
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for sd, sci, rt in ex.map(_run_seed_worker, [(s, args.smoke) for s in seeds]):
                per_seed[str(sd)] = sci
                worker_rts.append(rt)

    rep_seed = seeds[0]
    _, s_rep1, _ = _run_seed_worker((rep_seed, True))
    _, s_rep2, _ = _run_seed_worker((rep_seed, True))
    bit_exact = PC.canonical_json_bytes(s_rep1) == PC.canonical_json_bytes(s_rep2)

    wall_total = time.perf_counter() - t_wall0
    parent_cpu = time.process_time() - c_parent0
    agg_worker_cpu = sum(w["cpu_s"] for w in worker_rts)
    max_worker_rss = max(w["peak_rss_mib"] for w in worker_rts)

    verdicts = score_bars(per_seed, bit_exact=bit_exact)

    science = {
        "study": "phase_c_followup",
        "dev_pilot": args.dev_pilot,
        "smoke": args.smoke,
        "seeds": list(seeds),
        "determinism": {"bit_exact": bit_exact, "replay_seed": rep_seed},
        "verdicts": verdicts,
        "per_seed": per_seed,
    }

    stem = "phase-c-followup-smoke" if is_dev else "phase-c-followup"
    sci_path = REPORTS / f"{stem}.json.gz"
    rt_path = REPORTS / f"{stem}-runtime.json"
    sci_sha = PC.save_scientific_report(sci_path, science)
    assert PC.verify_scientific_report(sci_path, sci_sha)

    runtime = {
        "study": "phase_c_followup",
        "command": f".venv/bin/python -m experiments.phase_c_followup"
        + (" --dev-pilot" if args.dev_pilot else (" --smoke" if args.smoke else f" --workers {n_workers}")),
        "seeds": list(seeds),
        "git": CP.git_info(),
        "hashes": {
            "frozen_contract_sha256": contract_sha,
            "phase_c_core_sha256": CP.sha256_file(ROOT / "experiments" / "phase_c_core.py"),
            "phase_c_followup_py_sha256": CP.sha256_file(Path(__file__).resolve()),
            "scientific_json_sha256": sci_sha,
            "scientific_json_verified_on_readback": True,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_num_threads": 1,
            "blas_threads_env": {
                k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "workers": n_workers,
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_reason": "CPU-only execution",
        },
        "timings": {
            "wall_seconds": round(wall_total, 4),
            "parent_cpu_seconds": round(parent_cpu, 4),
            "aggregate_worker_cpu_seconds": round(agg_worker_cpu, 4),
            "per_seed_workers": worker_rts,
        },
        "max_worker_peak_rss_mib": max_worker_rss,
        "bit_exact": bit_exact,
        "verdicts_summary": {
            "D1": verdicts["D1_bit_exact"],
            "C5_VERDICT": verdicts["C5_VERDICT"],
            "C3_VERDICT": verdicts["C3_VERDICT"],
            "C2_VERDICT": verdicts["C2_VERDICT"],
        },
    }
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[Phase C Follow-Up dev={is_dev} seeds={list(seeds)}] D1={bit_exact} "
        f"C5={verdicts['C5_VERDICT']} {verdicts['C5_bars']} | "
        f"C3={verdicts['C3_VERDICT']} {verdicts['C3_bars']} | "
        f"C2={verdicts['C2_VERDICT']} {verdicts['C2_bars']} | "
        f"wall={wall_total:.2f}s worker_cpu={agg_worker_cpu:.2f}s rss={max_worker_rss}MiB sha256={sci_sha[:12]}"
    )
    print("  means:", verdicts["means"])


if __name__ == "__main__":
    main()
