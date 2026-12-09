"""Fixtures for the episode attempt table, observed routing and control handback."""

import unittest

import numpy as np

from experiments import phase_k5_agent as runner
from experiments.phase_k5_worlds import PerceptionRun
from src.phase_k5_core import curiosity as C, planning as P
from src.phase_k5_core.interface import Client


class CuriosityTests(unittest.TestCase):
    def test_counts_and_local_escape_from_cycle(self):
        c = C.Curiosity(8, 4, np.array([10, 20, 30]))
        allowed, interactions = np.ones(3, dtype=bool), np.zeros(3, dtype=bool)
        for node, action in ((0, 0), (1, 0)):
            c.arrive(np.array([node]))
            c.record(action, True)
        c.arrive(np.array([0]))
        self.assertEqual(c.select(C.LOCAL, allowed, interactions, 6), 1)
        c.record(1, False)
        c.arrive(np.array([0]))
        self.assertEqual(c.select(C.LOCAL, allowed, interactions, 5), 2)
        self.assertEqual((c.used, c.left), (1, 3))
        self.assertEqual(c.counts[0].tolist(), [1, 1, 0])

    def test_directed_route_persists_and_verifies_each_successor(self):
        c = C.Curiosity(12, 4, np.arange(3))
        all_actions = np.ones(3, dtype=bool)
        none = np.zeros(3, dtype=bool)
        contact = np.array([False, False, True])
        for node, action in ((0, 0), (1, 0), (2, 1)):
            c.arrive(np.array([node]))
            c.record(action, True)
        c.interactions[2] = contact
        c.arrive(np.array([0]))
        self.assertEqual(c.select(C.FRONTIER, all_actions, none, 9), 0)
        self.assertEqual(c.destination, 2)
        c.record(0, True)
        c.arrive(np.array([1]))
        self.assertEqual(c.select(C.FRONTIER, all_actions, contact, 8), 0)
        self.assertEqual(c.destination, 2)
        self.assertEqual(c.searches, 1)
        c.record(0, True)
        c.arrive(np.array([2]))
        self.assertEqual(c.select(C.FRONTIER, all_actions, contact, 7), 2)
        c.record(2, False)
        self.assertEqual((c.used, c.routed, c.left), (3, 2, 1))

    def test_mismatched_successor_clears_route_and_failed_edge(self):
        c = C.Curiosity(8, 4, np.arange(2))
        c.arrive(np.array([0]))
        c.record(0, True)
        c.arrive(np.array([1]))
        c.interactions[1, 1] = True
        c.arrive(np.array([0]))
        self.assertEqual(c.select(C.FRONTIER, np.ones(2, bool), np.zeros(2, bool), 6), 0)
        c.record(0, False)
        c.arrive(np.array([0]))
        self.assertEqual((c.destination, c.edges[0, 0], c.left), (-1, -1, 3))

    def test_cycle_arbitration_handback_and_stalled_option_suppression(self):
        agent = runner.core()
        client = Client(agent)
        client.begin()
        obs = PerceptionRun().transfer(0).observe()
        client.select(obs)
        agent.curiosity_steps = 8
        agent.curiosity = C.Curiosity(128, 8, np.asarray(obs.acts[:, 0]))
        c = agent.curiosity
        s, nd, action, p = agent.base.pre
        active = agent.base._act_idx(p)
        goal = np.array([[P.GOAL, -1, -1, action, 2, 1]])
        all_tried = np.zeros(p.raw_acts.size, bool)
        effects = agent.witnessed_effects(s, p.raw_acts.size)
        fit = np.zeros(active.size)
        agent.cycle = np.array([P.GOAL, -1, agent.guard])
        c.evidence[1] = 0
        remaining, exploratory = agent.explore(
            p, goal, fit, active, -1, action, False, False, all_tried, effects)
        self.assertEqual(remaining.size, 0)
        self.assertGreaterEqual(exploratory, 0)
        self.assertEqual(c.events[c.event_count - 1, 1], C.CYCLE)
        c.evidence[:] = [1, 4, p.raw_acts[exploratory], 0]
        primitive = int(np.flatnonzero(~agent.base._fb(agent.base.ctx) & ~agent.base.ctx.commit)[0])
        target = int(np.flatnonzero(active >= 0)[0])
        grounded = np.array([[P.ACQ, target, primitive, primitive, 2, 1]])
        surviving, exploratory = agent.explore(
            p, np.vstack((goal, grounded)), fit, active, -1, action, False, False, all_tried, effects)
        self.assertEqual(exploratory, -1)
        self.assertFalse(c.active)
        np.testing.assert_array_equal(surviving, grounded)
        self.assertEqual(c.events[c.event_count - 1, 1], C.EVIDENCE)

    def test_confirmed_retry_mask_applies_to_local_and_frontier(self):
        for policy in (C.LOCAL, C.FRONTIER):
            c = C.Curiosity(4, 2, np.arange(2))
            c.arrive(np.array([0]))
            action = c.select(policy, np.array([False, True]), np.array([True, False]), 4)
            self.assertEqual(action, 1)
