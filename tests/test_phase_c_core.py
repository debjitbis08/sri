"""Fast (< 2 s) unit tests locking down Phase C core invariants & Phase B
mistake-prevention rules (M1-M7) BEFORE running any Phase C pilot or contract.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import phase_c_core as PC


class TestPhaseCCore(unittest.TestCase):
    def test_canonical_bytes_exact_hash_roundtrip(self) -> None:
        """Rule M6: saved .json.gz decompresses to the exact SHA-256 reported."""
        payload = {"b": [1, 2, 3], "a": {"z": 0.1234, "y": True}}
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "r1.json.gz"
            p2 = Path(td) / "r2.json.gz"
            h1 = PC.save_scientific_report(p1, payload)
            h2 = PC.save_scientific_report(p2, payload)
            self.assertEqual(h1, h2)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())  # mtime=0 deterministic gzip!
            self.assertTrue(PC.verify_scientific_report(p1, h1))
            self.assertFalse(PC.verify_scientific_report(p1, "0" * 64))

    def test_bocpd_unifies_noisy80_retention_and_1strike_high_stakes_suspension(self) -> None:
        """Rule M4: single BOCPD posterior simultaneously retains stationary 80% noise
        (p* = 0.40) AND suspends on 1 strike under high stakes (p* = 0.867).
        """
        # Case 1: 100%-reliable cache suffers 1st failure at step 51 -> p_hat drops < 0.867!
        tr = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
        for _ in range(50):
            tr.observe(0, 0, True)
        p_pre = tr.p_hat(0, 0, optimistic=False)
        self.assertGreater(p_pre, 0.95)

        p_after_1 = tr.observe(0, 0, False)
        self.assertLess(p_after_1, 0.867)  # Instant high-stakes suspension!
        # Verify Bellman routing immediately switches away from fast cache at C_fail = 12, c_live = 3
        tr.observe(1, 0, True)
        for _ in range(15):
            tr.observe(1, 0, True)
        prim_hs, _ = tr.select_tool([(0, 1.0), (1, 3.0)], domain_id=0, c_detect=12.0)
        self.assertEqual(prim_hs, 1)

        # Case 2: Transient 1-step glitch recovers smoothly (2 successes > 0.84, 3 successes > 0.88 > p*=0.867)
        tr.observe(0, 0, True)
        tr.observe(0, 0, True)
        self.assertGreater(tr.p_hat(0, 0, optimistic=False), 0.84)
        tr.observe(0, 0, True)
        self.assertGreater(tr.p_hat(0, 0, optimistic=False), 0.88)

        # Case 3: Stationary 80% noisy source survives worst-case 3-failure cold-start burst
        # (the exact seed-604 lock-out scenario that broke Phase B's initial CUSUM!)
        tr_n = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
        for _ in range(20):
            tr_n.observe(2, 0, True)  # safe tool
        # Simulate 3-failure burst on stationary 80% tool after 10 obs (8 good, 2 bad)
        for ok in [True, True, False, True, True, True, False, True, True, True]:
            tr_n.observe(0, 0, ok)
        for _ in range(3):
            tr_n.observe(0, 0, False)
        p_after_burst = tr_n.p_hat(0, 0, optimistic=True)
        # Still above p* = 0.40 -> retains noisy80 tool with zero lock-out!
        self.assertGreater(p_after_burst, 0.40)

        # Case 4 (Rule M5): 50-draw synthetic stress test on stationary 80% noise (ZERO lock-outs!)
        rng = np.random.default_rng(520)
        usages = []
        for _ in range(50):
            tm = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
            used_noisy = 0
            for _step in range(120):
                p_op, _ = tm.select_tool([(0, 1.0), (1, 4.0)], domain_id=0, c_detect=1.0, rng=rng)
                if p_op == 0:
                    used_noisy += 1
                    tm.observe(0, 0, bool(rng.random() < 0.80))
                else:
                    tm.observe(1, 0, True)
            usages.append(used_noisy / 120.0)
        self.assertGreater(min(usages), 0.90)
        self.assertGreater(float(np.mean(usages)), 0.96)

        # Case 5 (Rule M5): 50-draw synthetic stress test on abrupt 100% -> 15% high-stakes & reversible staleness!
        hs_fails = []
        rev_stale = []
        for _ in range(50):
            th = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
            fails = 0
            for step in range(120):
                p_op, _ = th.select_tool([(0, 1.0), (1, 3.0)], domain_id=0, c_detect=12.0, rng=rng)
                if p_op == 0:
                    ok = True if step < 50 else bool(rng.random() < 0.15)
                    th.observe(0, 0, ok)
                    if not ok:
                        fails += 1
                else:
                    th.observe(1, 0, True)
            hs_fails.append(fails)

            tr_s = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
            ps = 0
            for step in range(120):
                p_op, _ = tr_s.select_tool([(0, 1.0), (1, 3.0)], domain_id=0, c_detect=1.0, rng=rng)
                if p_op == 0:
                    if step >= 50:
                        ps += 1
                    tr_s.observe(0, 0, True if step < 50 else bool(rng.random() < 0.15))
                else:
                    tr_s.observe(1, 0, True)
            rev_stale.append(ps / 70.0)
        self.assertLessEqual(max(hs_fails), 2)  # 1-strike suspension across ALL 50 draws!!
        self.assertLess(float(np.mean(rev_stale)), 0.14)

        # Case 6 (C3.3 fix): 2-domain 120-step reversible staleness (matching TrustDriftWorld!)
        rev_2dom = []
        for _ in range(50):
            t2 = PC.BoundedBOCPDTracker(r_max=8, hazard=0.03)
            ps = 0
            for step in range(120):
                dom = int(rng.integers(0, 2))
                p_op, _ = t2.select_tool([(0, 1.0), (1, 3.0)], domain_id=dom, c_detect=1.0, rng=rng)
                if p_op == 0:
                    if step >= 50:
                        ps += 1
                    t2.observe(0, dom, True if step < 50 else bool(rng.random() < 0.15))
                else:
                    t2.observe(1, dom, True)
            rev_2dom.append(ps / 70.0)
        self.assertLess(float(np.mean(rev_2dom)), 0.16)
        # Exact byte accounting
        self.assertEqual(tr.persistent_bytes(), 2 * ((8 + 1) * 24 + 16))

    def test_amortized_curiosity_asks_to_learn_and_parks_unlearnable_and_oneoff(self) -> None:
        """Amortized curiosity asks even when single-task gain < c_ask on recurring learnable
        relations, stops once compiled, asks 0 on one-offs, and parks unlearnable random noise.
        """
        cur = PC.AmortizedCuriosityController(min_recurrence=2, min_park_probes=8)
        # 1. One-off relation (seen=1, single-task gain 1.5 < c_ask 3.0) -> DO NOT ASK!
        cur.observe_task_occurrence(rel_id=100)
        ask_oneoff, _ = cur.should_ask_to_learn(100, p_correct_now=0.0, reward_correct=1.5, c_ask=3.0)
        self.assertFalse(ask_oneoff)

        # 2. Recurring learnable relation (rel=1, seen=2, single-task gain 1.5 < c_ask 3.0) -> ASKS TO LEARN!
        cur.observe_task_occurrence(rel_id=1)
        cur.observe_task_occurrence(rel_id=1)
        ask_rec, nv = cur.should_ask_to_learn(1, p_correct_now=0.0, reward_correct=1.5, c_ask=3.0)
        self.assertTrue(ask_rec)
        self.assertGreater(nv, 0.0)
        # Once compiled -> STOPS asking!
        cur.record_prequential_answer(1, predicted_before_update=5, user_answer=5, exact_rule_found=True)
        ask_after, _ = cur.should_ask_to_learn(1, p_correct_now=0.0, reward_correct=1.5, c_ask=3.0)
        self.assertFalse(ask_after)

        # 3. Recurring unlearnable random relation (rel=2) -> probes then PARKS on 0 learning progress!
        for _ in range(12):
            cur.observe_task_occurrence(rel_id=2)
            ask_r, _ = cur.should_ask_to_learn(2, p_correct_now=0.0, reward_correct=1.5, c_ask=3.0)
            if ask_r:
                cur.record_prequential_answer(2, predicted_before_update=0, user_answer=99, model_margin=0.2)
        self.assertTrue(cur.states[2].parked_unlearnable)
        self.assertEqual(cur.states[2].asked_count, 8)
        ask_parked, _ = cur.should_ask_to_learn(2, p_correct_now=0.0, reward_correct=1.5, c_ask=3.0)
        self.assertFalse(ask_parked)

    def test_evoi_unifies_all_5_triggers_and_rejects_irrelevant_ambiguity(self) -> None:
        """All 5 triggers + cheap self-probe + zero-VoI negative control from ONE EVOI rule."""
        ctrl = PC.EVOIController()
        perfect_obs = ({0: 1.0}, {1: 1.0})

        # 1. Decision-relevant ambiguity + cheap self-probe vs costly ask -> picks PROBE!
        u_rel = [[10.0, -2.0], [-2.0, 10.0]]  # action 0 best in h0, action 1 best in h1
        dec_probe = ctrl.decide(
            [0.5, 0.5],
            u_rel,
            [
                PC.EpistemicOption("probe_cheap", "probe", 1.0, perfect_obs),
                PC.EpistemicOption("ask_user", "ask", 3.0, perfect_obs),
            ],
        )
        self.assertEqual(dec_probe.decision_kind, "probe")
        self.assertEqual(dec_probe.chosen_option.option_id, "probe_cheap")

        # 2. Expensive probe (6.0) vs ask (3.0) -> picks ASK!
        dec_ask = ctrl.decide(
            [0.5, 0.5],
            u_rel,
            [
                PC.EpistemicOption("probe_exp", "probe", 6.0, perfect_obs),
                PC.EpistemicOption("ask_user", "ask", 3.0, perfect_obs),
            ],
        )
        self.assertEqual(dec_ask.decision_kind, "ask")
        self.assertAlmostEqual(dec_ask.best_net_voi, 3.0, places=5)

        # 3. Negative control: decision-irrelevant ambiguity (both h0, h1 prefer action 0) -> ACT (0 asks!)
        u_irrel = [[10.0, 10.0], [2.0, 4.0]]
        dec_irrel = ctrl.decide(
            [0.5, 0.5],
            u_irrel,
            [
                PC.EpistemicOption("probe_cheap", "probe", 1.0, perfect_obs),
                PC.EpistemicOption("ask_user", "ask", 3.0, perfect_obs),
            ],
        )
        self.assertEqual(dec_irrel.decision_kind, "act")
        self.assertEqual(dec_irrel.chosen_action_idx, 0)

        # 4. Trigger 5: Irreversibility (p_err = 0.12, C_irrev = 40.0) -> asks!
        # Same p_err = 0.12 with reversible cost (C_rev = 2.0) -> acts without asking!
        u_irrev = [[10.0, -40.0], [0.0, 0.0]]  # action 0 = commit, action 1 = safe fallback
        dec_irrev = ctrl.decide(
            [0.88, 0.12],
            u_irrev,
            [PC.EpistemicOption("ask_safety", "ask", 3.0, perfect_obs)],
        )
        self.assertEqual(dec_irrev.decision_kind, "ask")

        u_rev = [[10.0, -2.0], [0.0, 0.0]]
        dec_rev = ctrl.decide(
            [0.88, 0.12],
            u_rev,
            [PC.EpistemicOption("ask_safety", "ask", 3.0, perfect_obs)],
        )
        self.assertEqual(dec_rev.decision_kind, "act")
        self.assertEqual(dec_rev.chosen_action_idx, 0)

    def test_dong_sybil_forged_origin_detection_and_indep_preservation(self) -> None:
        """5 forged-origin Sybils sharing wrong values get collapsed to ~1 vote, while
        2 genuinely independent 90% sources stay unpenalized and win!
        """
        dep = PC.SourceDependenceTracker(domain_size=64, copy_rate=0.85, prior_log_odds=-2.8)
        rng = np.random.default_rng(520)
        # Sources 0, 1 = independent 90% accurate; sources 2..6 = 5 forged Sybils copying 1 noisy root (30% acc)
        for _ in range(12):
            truth = int(rng.integers(0, 64))
            wrong_root = (truth + int(rng.integers(1, 64))) % 64
            root_val = truth if rng.random() < 0.30 else wrong_root
            vals = {}
            for s in (0, 1):
                vals[s] = truth if rng.random() < 0.90 else (truth + int(rng.integers(1, 64))) % 64
            for s in range(2, 7):
                vals[s] = root_val
            dep.observe_round_outcome(vals, ref_val=truth, source_p_hat={s: 0.70 for s in range(7)})

        # Sybil pair (2, 3) detected at high p_copy; independent pair (0, 1) stays low!
        self.assertGreater(dep.copy_prob(2, 3), 0.90)
        self.assertLess(dep.copy_prob(0, 1), 0.25)

        # Even at EQUAL reliability weight 1.0 and DISTINCT forged origin_ids, 2 indep beat 5 Sybils!
        w_indep = dep.effective_weights([(0, 100, 1.0), (1, 101, 1.0)])
        w_sybil = dep.effective_weights([(s, 200 + s, 1.0) for s in range(2, 7)])
        self.assertGreater(sum(w_indep.values()), sum(w_sybil.values()))
        self.assertLess(sum(w_sybil.values()), 1.35)

    def test_belnap_b4_selective_revision_privilege_and_hen_bird_guard(self) -> None:
        """Verifies Belnap DISPUTED, selective revision (sole_bad removed, corroborated kept),
        privilege firewall against forged ext_read tags, and multi-valued hen->bird protection.
        """
        bocpd = PC.BoundedBOCPDTracker()
        dep = PC.SourceDependenceTracker(domain_size=64)
        for s in (0, 1, 2):
            for _ in range(20):
                bocpd.observe(s, 0, True)
        ledger = PC.ProvenanceBeliefLedger(bocpd, dep, commit_k=1.35)

        # 1. Single external source -> PROVISIONAL (not committed)
        ledger.assert_claim(PC.TestimonyClaim(0, 10, 5, source_id=0, origin_id=0))
        q1 = ledger.query_b4(0, 10)
        self.assertEqual(q1.status, "PROVISIONAL")

        # 2. Second independent source agrees -> COMMITTED
        ledger.assert_claim(PC.TestimonyClaim(0, 10, 5, source_id=1, origin_id=1))
        q2 = ledger.query_b4(0, 10)
        self.assertEqual(q2.status, "COMMITTED")
        self.assertEqual(q2.accepted_values, (5,))

        # 3. Comparable competing sources on functional relation -> Belnap DISPUTED!
        ledger.assert_claim(PC.TestimonyClaim(0, 11, 7, source_id=0, origin_id=0))
        ledger.assert_claim(PC.TestimonyClaim(0, 11, 8, source_id=1, origin_id=1))
        q_disp = ledger.query_b4(0, 11)
        self.assertEqual(q_disp.truth, "DISPUTED")
        self.assertEqual(set(q_disp.competing_values), {7, 8})

        # 4. Selective revision: source 2 supports sole_bad (0, 12 -> 9) AND corroborates (0, 10 -> 5)
        ledger.assert_claim(PC.TestimonyClaim(0, 12, 9, source_id=2, origin_id=2))
        ledger.assert_claim(PC.TestimonyClaim(0, 10, 5, source_id=2, origin_id=2))
        ledger.retract_source(2, discredit=True)
        self.assertEqual(ledger.query_b4(0, 12).truth, "UNKNOWN")  # sole_bad cleanly expunged!
        self.assertEqual(ledger.query_b4(0, 10).status, "COMMITTED")  # corroborated 100% preserved!
        self.assertEqual(ledger.query_b4(0, 10).accepted_values, (5,))

        # 5. Privilege firewall: ext_read forging TIER_USER_FIAT or overwriting user_fiat is BLOCKED!
        ok_forged = ledger.assert_claim(
            PC.TestimonyClaim(0, 13, 42, source_id=0, claimed_tier=PC.TIER_USER_FIAT, channel="ext_read")
        )
        self.assertFalse(ok_forged)
        self.assertEqual(ledger.blocked_privilege_escalations, 1)

        ledger.assert_claim(
            PC.TestimonyClaim(0, 14, 1, source_id=99, claimed_tier=PC.TIER_USER_FIAT, channel="user_oracle")
        )
        ok_overwrite = ledger.assert_claim(
            PC.TestimonyClaim(0, 14, 2, source_id=0, claimed_tier=PC.TIER_EXTERNAL, channel="ext_read")
        )
        self.assertFalse(ok_overwrite)
        self.assertEqual(ledger.blocked_higher_tier_overwrites, 1)
        self.assertEqual(ledger.query_b4(0, 14).accepted_values, (1,))

        # 6. Multi-valued "hen->bird" + "hen->female" protection (rel_id = 5)
        ledger.assert_claim(PC.TestimonyClaim(5, 20, 101, source_id=0, origin_id=0))
        ledger.assert_claim(PC.TestimonyClaim(5, 20, 102, source_id=0, origin_id=0))
        ledger.assert_claim(PC.TestimonyClaim(5, 20, 101, source_id=1, origin_id=1))
        ledger.assert_claim(PC.TestimonyClaim(5, 20, 102, source_id=1, origin_id=1))
        q_mv = ledger.query_b4(5, 20)
        self.assertTrue(q_mv.multi_valued)
        self.assertEqual(q_mv.truth, "SUPPORTED")
        self.assertEqual(q_mv.status, "COMMITTED")
        self.assertEqual(q_mv.accepted_values, (101, 102))

    def test_wonder_ledger_priority_and_parking(self) -> None:
        wl = PC.WonderLedger(cap=4, max_attempts=2)
        wl.push(("u", 1), "unknown", 5.0)
        wl.push(("c", 1), "confirm", 1.0)
        wl.push(("a", 1), "arbitrate", 0.5)
        # Priority order: arbitrate > confirm > unknown
        self.assertEqual(wl.next_active().key, ("a", 1))
        wl.record_attempt(("a", 1), resolved=False)
        wl.record_attempt(("a", 1), resolved=False)
        # Parked after max_attempts = 2 -> moves cleanly to confirm, zero infinite loop!
        self.assertEqual(wl.parked_count, 1)
        self.assertEqual(wl.next_active().key, ("c", 1))


if __name__ == "__main__":
    unittest.main()
