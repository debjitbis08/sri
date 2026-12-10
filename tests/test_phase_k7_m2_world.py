"""Unit tests for Phase K.7 Milestone 2 (Worlds L2 & L3, Stage 0 oracle positive controls, Stage 1 baselines)."""

import unittest
import numpy as np

from experiments import phase_k7_l1_worlds as L1
from experiments import phase_k7_m2_worlds as M2


class TestPhaseK7M2Worlds(unittest.TestCase):
    def test_shared_run_scoped_lexicon_matches_l1(self):
        r1 = L1.K7Run(L1.GATE_SEED)
        r2 = M2.K7M2Run(L1.GATE_SEED)
        self.assertTrue(np.array_equal(r1.lexicon, r2.lexicon))

    def test_l2_negation_pairs_identical_initial_obs_and_disjoint_targets(self):
        run = M2.K7M2Run(L1.GATE_SEED)
        for pidx, (sa, sb) in enumerate(M2.L2_EVAL_NEGATION_PAIRS):
            ekey = 6000 + pidx
            wa = M2.WorldL2(run, sa, episode_key=ekey, goal_visible=0)
            wb = M2.WorldL2(run, sb, episode_key=ekey, goal_visible=0)
            oa, ob = wa.obs(), wb.obs()
            self.assertTrue(np.array_equal(oa.disc, ob.disc))
            self.assertTrue(np.array_equal(oa.cont, ob.cont))
            self.assertTrue(np.array_equal(oa.feat, ob.feat))
            self.assertEqual(sorted(oa.tokens.tolist()), sorted(ob.tokens.tolist()))
            self.assertNotEqual((sa.req_shape, sa.req_load), (sb.req_shape, sb.req_load))
            # Verify dropping NOT would select a third object distinct from both negated targets
            self.assertNotEqual((sa.role_shape, sa.mod_load), (sa.req_shape, sa.req_load))
            self.assertNotEqual((sb.role_shape, sb.mod_load), (sb.req_shape, sb.req_load))

    def test_l2_replenishment_and_rejected_delivery(self):
        run = M2.K7M2Run(L1.GATE_SEED)
        spec = M2._mk(M2.VERB_PUT, 2, M2.LOAD_LIGHT, M2.SHAPE_KEY, 0)
        w = M2.WorldL2(run, spec, episode_key=42, goal_visible=0)
        # Empty-handed floor item count is 4
        self.assertEqual(w.obs().ids.size, 6)  # agent + box + 4 floor items
        # Force carrying a non-matching item (HEAVY_BALL) facing box -> rejected + expensive error
        bad_idx = next(i for i, it in enumerate(w.items) if it["shape"] == M2.SHAPE_BALL)
        w.items[bad_idx]["on_floor"] = False
        w.carry = bad_idx
        w.x, w.y, w.ori = 3, 4, 1  # facing BOX_POS (4, 4)
        w.step(M2.L2_TOG)
        self.assertEqual(w.hidden_box_count, 0)
        self.assertEqual(w.carry, bad_idx)
        self.assertEqual(w.expensive_errors, 1)

    def test_l3a_flipped_tokens_share_exact_l1_lexicon(self):
        run = M2.K7M2Run(L1.GATE_SEED)
        clauses = ((L1.L1_FWD, 2), (L1.L1_TR, 1))
        t_l1 = run.encode_clauses_to_tokens(clauses)
        t_l3a = run.encode_l3a_flipped_tokens(clauses)
        # Exact same multiset of opaque tokens, different order!
        self.assertEqual(sorted(t_l1.tolist()), sorted(t_l3a.tolist()))
        self.assertFalse(np.array_equal(t_l1, t_l3a))

    def test_l3b_counterbalanced_4_folds(self):
        run = M2.K7M2Run(L1.GATE_SEED)
        folds = M2.build_l3b_folds(run)
        self.assertEqual(len(folds), 4)
        self.assertEqual({f["target_canon_action"] for f in folds}, {0, 1, 2, 3})

    def test_m2_stage0_oracle_and_stage1_baselines_on_gate_seed(self):
        rep = M2.run_m2_stage0_and_stage1(L1.GATE_SEED)
        self.assertEqual(rep["max_delta_k6_counter"], 0.0)
        self.assertEqual(rep["l2"]["positive_control_4_targets"], "4/4")
        self.assertEqual(rep["l2"]["t1_controller_solved"], 24)
        l2_ora = rep["l2"]["stage0_oracle"]
        self.assertEqual(l2_ora["l2_grounding"]["solve_rate"], 1.0)
        self.assertEqual(l2_ora["l2_negation_pairs"]["both_correct_rate"], 1.0)
        self.assertEqual(l2_ora["l2_cross_task_recomb"]["solve_rate"], 1.0)
        self.assertEqual(l2_ora["l2_heldout_neg_put"]["solve_rate"], 1.0)

        # Stage 1 L2 baselines fail their designated strata
        bow_l2 = rep["l2"]["stage1_baselines"]["bag_of_words_l2"]
        self.assertEqual(bow_l2["l2_negation_pairs"]["both_correct_rate"], 0.0)
        self.assertEqual(bow_l2["l2_cross_task_recomb"]["solve_rate"], 0.0)
        self.assertEqual(bow_l2["l2_heldout_neg_put"]["solve_rate"], 0.0)

        fact_l2 = rep["l2"]["stage1_baselines"]["ordered_template_factored_l2"]
        self.assertEqual(fact_l2["l2_cross_task_recomb"]["solve_rate"], 0.0)
        self.assertEqual(fact_l2["l2_heldout_neg_put"]["solve_rate"], 0.0)

        # L3a Stage 0 oracle passes 1.000 and Stage 1 baselines fail
        l3a_ora = rep["l3a"]["stage0_oracle"]
        self.assertEqual(l3a_ora["grounding"]["solve_rate"], 1.0)
        self.assertEqual(l3a_ora["minimal_pairs"]["both_correct_rate"], 1.0)
        self.assertEqual(l3a_ora["cross_context_holdout"]["solve_rate"], 1.0)
        self.assertEqual(rep["l3a"]["stage1_baselines"]["bag_of_words_l3a"]["minimal_pairs"]["both_correct_rate"], 0.0)
        self.assertEqual(rep["l3a"]["stage1_baselines"]["ordered_template_factored_l3a"]["cross_context_holdout"]["solve_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
