"""Unit tests for Phase K.7 Milestone 1 (World L1, T1 channel split, Stage 0 oracle, Stage 1 baselines)."""

import unittest
import numpy as np

from experiments import phase_k7_l1_worlds as W


class TestPhaseK7L1World(unittest.TestCase):
    def test_lexicon_permuted_across_seeds_and_stable_within_run(self):
        r1 = W.K7Run(W.GATE_SEED)
        r2 = W.K7Run(W.GATE_SEED)
        r3 = W.K7Run(W.GATE_SEED + 1)
        self.assertTrue(np.array_equal(r1.lexicon, r2.lexicon))
        self.assertFalse(np.array_equal(r1.lexicon, r3.lexicon))
        self.assertEqual(len(set(r1.lexicon.tolist())), 16)
        self.assertNotIn(0, r1.lexicon.tolist())

    def test_no_absolute_coordinates_and_t1_channel_isolation(self):
        run = W.K7Run(W.GATE_SEED)
        w_t1 = W.WorldL1(run, ((W.L1_FWD, 2), (W.L1_TR, 1)), episode_key=10, goal_visible=1)
        w_eval = W.WorldL1(run, ((W.L1_FWD, 2), (W.L1_TR, 1)), episode_key=10, goal_visible=0)
        o_t1 = w_t1.obs()
        o_eval = w_eval.obs()

        self.assertEqual(o_t1.dims.tolist(), [0])
        self.assertEqual(o_t1.cont.shape, (1, 0))
        self.assertEqual(o_t1.tokens.shape, (W.L_MAX,))
        self.assertEqual(o_t1.goal_visible, 1)
        self.assertEqual(o_eval.goal_visible, 0)
        # ctrl_goal is available ONLY when goal_visible == 1
        self.assertGreaterEqual(int(w_t1.controller_goal()[0, 0]), 0)
        self.assertEqual(w_eval.controller_goal().tolist(), [[-1, 0], [-1, 0]])
        # Learner feedback never carries ctrl_goal
        fb = W.execute_opaque_clauses(w_t1, w_t1.controller_goal())
        self.assertFalse(hasattr(fb, "ctrl_goal"))
        self.assertEqual(fb.solved, 1)
        self.assertEqual(fb.realized_event_trace.shape[1], 2)

    def test_ordered_event_scoring_rejects_wrong_order_same_events(self):
        run = W.K7Run(W.GATE_SEED)
        # Target: [TL, FWD, FWD]
        w = W.WorldL1(run, ((W.L1_TL, 1), (W.L1_FWD, 2)), episode_key=5, goal_visible=0)
        # Execute wrong order: [FWD, FWD, TL] -> DONE
        for canon in (W.L1_FWD, W.L1_FWD, W.L1_TL, W.L1_DONE):
            w.step(run.l1_schema.act_ids[canon])
        self.assertTrue(w.done)
        self.assertFalse(w.solved)

    def test_timeout_and_omitted_done_count_as_failure(self):
        run = W.K7Run(W.GATE_SEED)
        w = W.WorldL1(run, ((W.L1_FWD, 1),), episode_key=7, goal_visible=0, max_steps=4)
        w.step(run.l1_schema.act_ids[W.L1_FWD])
        for _ in range(3):
            w.step(run.l1_schema.act_ids[W.L1_NOOP])
        self.assertTrue(w.done)
        self.assertTrue(w.timed_out)
        self.assertFalse(w.solved)

    def test_minimal_pairs_have_identical_initial_obs_and_disjoint_targets(self):
        run = W.K7Run(W.GATE_SEED)
        for pidx, (cl_a, cl_b) in enumerate(W.EVAL_MINIMAL_PAIRS):
            ekey = 2000 + pidx
            wa = W.WorldL1(run, cl_a, episode_key=ekey, goal_visible=0)
            wb = W.WorldL1(run, cl_b, episode_key=ekey, goal_visible=0)
            oa, ob = wa.obs(), wb.obs()
            self.assertTrue(np.array_equal(oa.disc, ob.disc))
            self.assertTrue(np.array_equal(oa.cont, ob.cont))
            self.assertTrue(np.array_equal(oa.acts, ob.acts))
            self.assertEqual((wa.x, wa.y, wa.ori), (wb.x, wb.y, wb.ori))
            self.assertNotEqual(wa.target_events, wb.target_events)
            # Verify exact same token multiset on all minimal pairs
            self.assertEqual(sorted(oa.tokens.tolist()), sorted(ob.tokens.tolist()))

    def test_t1_strictly_excludes_heldout_and_cross_context_slots(self):
        for clauses in W.T1_TWO_CLAUSE:
            (v1, n1), (v2, n2) = clauses
            self.assertNotIn(3, (n1, n2))
            self.assertNotEqual(v1, W.L1_BWD)
            self.assertNotEqual(v2, W.L1_BWD)
            self.assertNotEqual(v2, W.L1_TL)
            self.assertNotEqual(v1, W.L1_TR)
        one_clause_with_3 = [c[0][0] for c in W.T1_ONE_CLAUSE if c[0][1] == 3]
        self.assertEqual(one_clause_with_3, [W.L1_FWD])

    def test_stage0_oracle_and_stage1_baselines_on_gate_seed(self):
        rep = W.run_stage0_and_stage1(W.GATE_SEED)
        self.assertEqual(rep["t1_controller_solved"], 36)
        oracle = rep["stage0_oracle"]
        self.assertEqual(oracle["grounding"]["solve_rate"], 1.0)
        self.assertEqual(oracle["minimal_pairs"]["both_correct_rate"], 1.0)
        self.assertEqual(oracle["heldout_verb_count"]["solve_rate"], 1.0)
        self.assertEqual(oracle["cross_context_holdout"]["solve_rate"], 1.0)

        bow = rep["stage1_baselines"]["bag_of_words_l1"]
        self.assertEqual(bow["minimal_pairs"]["both_correct_rate"], 0.0)

        mem = rep["stage1_baselines"]["phrase_memorizer_l1"]
        self.assertEqual(mem["grounding"]["solve_rate"], 1.0)
        self.assertEqual(mem["heldout_verb_count"]["solve_rate"], 0.0)
        self.assertEqual(mem["cross_context_holdout"]["solve_rate"], 0.0)

        joint = rep["stage1_baselines"]["ordered_template_joint_l1"]
        self.assertEqual(joint["cross_context_holdout"]["solve_rate"], 0.0)
        self.assertEqual(joint["heldout_verb_count"]["solve_rate"], 0.0)

        factored = rep["stage1_baselines"]["ordered_template_factored_l1"]
        self.assertEqual(factored["grounding"]["solve_rate"], 1.0)
        self.assertEqual(factored["cross_context_holdout"]["solve_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
