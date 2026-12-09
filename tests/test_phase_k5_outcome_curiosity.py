"""Generic decision fixtures for outcome-conditioned exploratory plans."""

import unittest

import numpy as np

from src.phase_k5_core import outcome_curiosity as O, plan_curiosity as PC, planning as P


class OutcomeCuriosityTests(unittest.TestCase):
    def test_cheap_irrelevant_interaction_loses_to_an_unlocking_probe(self):
        branches = np.array([
            [[P.MUTATE, 54, 1, 4, 0, .15], O.NO_CONTINUATION],
            [[P.GOAL, -1, 3, 6, 1, 1.], O.NO_CONTINUATION],
        ])
        index, values, scores = O.select(np.array([1, 3]), branches, np.array([1, 3]), 20)
        self.assertEqual(index, 1)
        np.testing.assert_allclose(values[:, 0], [.1125, .55])
        self.assertGreater(scores[1], scores[0])

    def test_price_of_continuation_and_inconclusive_recovery_can_reverse_order(self):
        branches = np.array([
            [[P.GOAL, -1, 1, 1, 1, 1.], O.NO_CONTINUATION],
            [[P.GOAL, -1, 2, 3, 1, 1.], O.NO_CONTINUATION],
        ])
        price = np.array([1, 2])
        self.assertEqual(O.select(price, branches, np.array([1, 1]), 16)[0], 0)
        self.assertEqual(O.select(price, branches, np.array([10, 1]), 16)[0], 1)
        self.assertEqual(O.select(price, branches, np.array([-1, 1]), 16)[0], 1)

    def test_no_identifiable_informative_outcome_uses_historical_order(self):
        branches = np.broadcast_to(O.NO_CONTINUATION, (2, 2, 6)).copy()
        self.assertEqual(O.select(np.array([5, 1]), branches, np.array([-1, 1]), 16)[0], 0)

    def test_recovery_prefers_a_fresh_question_at_the_probe_endpoint(self):
        rows = np.array([[P.ACQ, 0, 14, 5, 3, 0], [PC.KINEMATIC, 1, -1, 5, 3, 0]])
        planner = O.OutcomePlans(16, 4)
        self.assertEqual(planner.recover(None, None, None, 4, 5, 0, rows), 1)
