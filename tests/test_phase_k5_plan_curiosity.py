"""Numeric path commitment and first-decision plan arbitration."""

from types import SimpleNamespace
import unittest

import numpy as np

from src.phase_k4_core import planner as PL
from src.phase_k5_core import curiosity, plan_curiosity as C, planning as P
from src.phase_k5_core.agent import Agent


class PlanCuriosityTests(unittest.TestCase):
    def test_grounded_transport_wins_after_pickup(self):
        actions = np.array([10, 20, 30])
        p = SimpleNamespace(budget=12, ids=np.array([51, 60]), raw_acts=actions)
        root = (np.zeros((1, PL.D_MAX), dtype=np.int64), np.array([0]), np.array([0]),
                np.ones((1, 2), dtype=np.int64), np.zeros((1, 2, PL.D_MAX), dtype=np.int64),
                np.array([0]))
        clear = np.zeros(3, dtype=bool)
        ctx = SimpleNamespace(na=3, forbid=clear, commit=clear, ix_type=np.zeros((3, 2), dtype=np.int64))
        base = SimpleNamespace(ctx=ctx, pre=(0, root, 0, p), _fb=lambda _: clear)
        agent = Agent(base, 2, curiosity_steps=4, curiosity_policy=curiosity.PLAN)
        options = np.array([[P.MUTATE, 1, 2, 1, 3, 1]])
        surviving, exploratory = agent.explore_plans(
            p, options, np.zeros(2), np.arange(2), 0, 0, False, False, clear.copy(),
            np.array([PL.EF_ACQUIRE, 0, PL.EF_SET]), np.array([False, True]))
        self.assertEqual(exploratory, -1)
        self.assertEqual(agent.plan_curiosity.left, 4)
        chosen = P.choose(surviving, p.ids, np.zeros(2), 0, 0)
        self.assertEqual((chosen[P.MODE], chosen[P.FIRST]), (P.MUTATE, 1))

    def test_rank_uses_task_relevance_then_novelty_then_cost(self):
        rows = np.array([[C.KINEMATIC, 0, -1, 0, 1, 0], [P.MUTATE, 1, 18, 4, 3, 0],
                         [P.MUTATE, 2, 18, 0, 1, 1], [P.MUTATE, 3, 18, 2, 4, 0]])
        self.assertEqual(C.rank(rows, 0), 1)

    def test_prefix_keeps_same_question_and_rechecks_heading(self):
        tree = np.array([[-1, -1], [0, 0], [1, 1]])
        poses = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0]])
        heading = np.array([0, 1, 2])
        plans = C.Plans(12, 4)
        plans.prefix = C.route(tree, poses, heading, 2, 2)
        plans.active = 0
        plans.log[0, C.ACTION] = 2
        plans.log[0, C.COST] = 3
        plans.guard = 3
        allowed = np.ones(3, dtype=bool)
        frame = SimpleNamespace(budget=12)
        root = (None, np.array([0]), None, None, None, np.array([3]))
        self.assertEqual(plans.next_action(root, allowed, frame, 1), 0)
        plans.cursor = 1
        root[1][0] = 1
        self.assertEqual(plans.next_action(root, allowed, frame, 2), 1)
        self.assertEqual(plans.active, 0)
        plans.cursor = 2
        root[1][0] = 0
        self.assertEqual(plans.next_action(root, allowed, frame, 3), -1)
        self.assertEqual(plans.log[0, -4], C.MISMATCH)

    def test_plan_completion_records_observation_and_handoff(self):
        plans = C.Plans(12, 4)
        plans.active = 0
        plans.finish(C.ANSWER, 3, C.POSE_CHANGED | C.EFFECT_OBSERVED, 51)
        np.testing.assert_array_equal(plans.log[0, -4:], [C.ANSWER, 3, 9, 51])
        self.assertEqual(plans.active, -1)
