"""Numeric mechanics independent of simulator truth or transfer performance."""

import unittest
from pathlib import Path

import numpy as np

from experiments import phase_j_contract
from experiments.phase_k5_worlds import PerceptionRun
from src.phase_k4_core import api as API, planner as PL
from src.phase_k4_core.state import PAIR_CAP
from src.phase_k5_core import evidence as E, planning as P
from src.phase_k5_core.agent import Agent, OFF


class Frame:
    def __init__(self, carry=-1, state=5):
        self.ids = np.array([51, 94, 118])
        self.E = np.empty((0, 3), dtype=np.int64)
        self.raw_acts = np.array([33, 77, 107])
        self.n, self.f, self.carry = 3, 0, carry
        self.pos = np.array([[1, 1, 0], [2, 1, 0], [3, 1, 0]])
        self.haspos = np.ones(3, dtype=np.int64)
        if carry >= 0:
            self.haspos[carry] = 0
        self.xk = np.zeros((3, PAIR_CAP), dtype=np.int64)
        self.xv = self.xk.copy()
        self.xk[:, 0] = [3, 4, 7]
        self.xv[:, 0] = [9, 8, state]


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.model = E.Model(2)
        self.episode = E.Episode(2)
        self.features = np.array([[1., 0.], [0., 1.], [1., 0.]])

    def observe(self, pre, post, raw, effect=0, target=-1, load=None, train=True):
        self.episode.observe(pre, post, self.features, np.array([] if load is None else [load]),
                             raw, target, effect, raw, 0, train, self.model, not train)

    def test_one_contrast_admits_first_readings(self):
        self.observe(Frame(), Frame(), 107)
        self.observe(Frame(), Frame(1), 33, load=1.1)
        self.observe(Frame(1), Frame(), 81, PL.EF_DROP, 1)
        self.observe(Frame(), Frame(1), 33, load=0.9)
        self.observe(Frame(1), Frame(1, state=6), 107)
        np.testing.assert_array_equal(self.model.index[0, 1:], [1, 1])
        np.testing.assert_array_equal(self.model.values, [[0., 1., 1.1, 0.]])
        self.assertEqual(self.episode.admitted[0, 1], 2)

    def test_always_openable_context_admits_no_positive(self):
        self.observe(Frame(), Frame(state=6), 107)
        self.observe(Frame(), Frame(1), 33, load=1.1)
        self.observe(Frame(1), Frame(1, state=6), 107)
        self.assertEqual(self.model.index[0, 1], 0)

    def test_load_ablation_and_refutation_survives_drop(self):
        for load in (0.9, 1.0, 1.05, 1.1):
            self.model.add(self.features[1], load)
        for load, expected in ((None, 1.0), (1.0, 1.0), (4.0, -2.0)):
            self.episode = E.Episode(2)
            self.observe(Frame(), Frame(1), 33, load=load, train=False)
            self.assertEqual(self.episode.read(Frame(1), self.features, self.model, True, 0)[1], expected)
            self.observe(Frame(1), Frame(), 81, PL.EF_DROP, 1, train=False)
            self.assertEqual(self.episode.read(Frame(), self.features, self.model, True, 0)[1], expected)

    def test_unresolved_action_and_grounded_failure_are_distinct(self):
        self.observe(Frame(), Frame(), 77, train=False)
        self.assertEqual(self.episode.read(Frame(), self.features, self.model, False, 0, True)[1], 0.5)
        self.assertEqual(self.episode.raw_tried.shape[0], 1)
        np.testing.assert_array_equal(self.episode.tried_actions(Frame(), 0), [False, True, False])
        self.assertFalse(self.episode.tried_actions(Frame(1), 0).any())
        self.observe(Frame(), Frame(), 33, PL.EF_ACQUIRE, 1, train=False)
        alternate_pose = Frame()
        alternate_pose.pos[0] = [2, 2, 0]
        self.assertEqual(self.episode.read(alternate_pose, self.features, self.model, False, 0, True)[1], 0)
        alternate_pose.xv[1, 0] += 1
        self.assertEqual(self.episode.read(alternate_pose, self.features, self.model, False, 0, True)[1], 0.5)

    def test_narrow_load_sample_uses_relative_dispersion_floor(self):
        for load in (1.0028, 0.9950, 1.0021, 0.9908):
            self.model.add(self.features[1], load)
        lo, hi = self.model.interval()
        self.assertLess(lo, 0.85)
        self.assertGreater(hi, 1.15)
        self.episode = E.Episode(2)
        self.observe(Frame(), Frame(1), 33, load=1.04, train=False)
        self.assertEqual(self.episode.read(Frame(1), self.features, self.model, True, 0)[1], 1.0)
        self.episode = E.Episode(2)
        self.observe(Frame(), Frame(1), 33, load=4.0, train=False)
        self.assertEqual(self.episode.read(Frame(1), self.features, self.model, True, 0)[1], -2.0)

    def test_role_refuted_persists_across_pose_change_under_same_guard(self):
        frame = Frame(1)
        self.episode.record(E.ROLE_REFUTED, E.held_id(frame), -1, 0, E.intrinsic(frame)[frame.carry])
        moved = Frame(1)
        moved.pos[0] = [2, 2, 0]
        self.assertEqual(self.episode.read(moved, self.features, self.model, True, 0)[1], -2.0)
        self.assertEqual(self.episode.read(moved, self.features, self.model, True, 1)[1], 0.0)


class PlanningTests(unittest.TestCase):
    def test_flat_prior_has_feasible_attempt_and_rejects_heavy_transport(self):
        options = np.array([[P.ACQ, 1, 5, 0, 2, 1], [P.ACQ, 0, 5, 1, 3, 1]])
        self.assertEqual(P.choose(options, np.array([10, 20]), np.zeros(2), -1, 7)[P.TARGET], 1)
        self.assertEqual(P.choose(options, np.array([10, 20]), np.array([0.8, 0.4]), -1, 7)[P.TARGET], 0)
        carry = np.array([[P.MUTATE, 1, 6, 2, 2, 1], [P.RELEASE, 0, 4, 4, 1, 1]])
        self.assertEqual(P.choose(carry, np.array([10, 20]), np.array([-2., .2]), 0, 7)[P.MODE], P.RELEASE)
        self.assertEqual(P.choose(carry[1:], np.array([10, 20]), np.array([.8, .2]), 0, 7)[P.FIRST], 7)
        self.assertEqual(P.choose(carry[1:], np.array([10, 20]), np.array([.8, .2]), 0, 7,
                                  exhausted=True)[P.MODE], P.RELEASE)

    def test_observed_prefix_cycle_retires_only_the_closing_edge(self):
        agent = Agent(API.PhaseK4Agent(API.Config(seed=791, use_entity_analogy=0)), 2)
        start, next_pose = Frame(), Frame()
        next_pose.xv[0, 0] += 1
        agent.raw = 33
        agent.start_prefix(start, P.ACQ, 94, 4)
        agent.verify_prefix(start, next_pose)
        self.assertFalse(agent.prefix_block.tried_actions(start, 0).any())
        agent.raw = 77
        agent.start_prefix(next_pose, P.ACQ, 94, 3)
        agent.verify_prefix(next_pose, start)
        np.testing.assert_array_equal(agent.prefix_block.tried_actions(next_pose, 0),
                                      [False, True, False])
        self.assertFalse(agent.prefix_block.tried_actions(start, 0).any())

    def test_checkpoint_and_static_boundary(self):
        directory = Path(__file__).resolve().parents[1] / "src/phase_k5_core"
        self.assertTrue(phase_j_contract.verify_language_independence(directory)["passed"])
        agent = Agent(API.PhaseK4Agent(API.Config(seed=791, use_entity_analogy=0)), 32)
        obs = PerceptionRun().transfer(0).observe()
        agent.model.add(obs.feat[0], 0.9)
        blob = agent.export()
        restored = Agent(API.PhaseK4Agent(API.Config(seed=791, use_entity_analogy=0)), 32)
        restored.restore(blob, OFF)
        np.testing.assert_array_equal(restored.model.values, agent.model.values)
        p = API.perceive(*API.IO.encode(obs))
        other = PerceptionRun().transfer(0).observe()
        other.ids = other.ids + 100_000_000
        other.acts[:, 0] += 100_000_000
        q = API.perceive(*API.IO.encode(other))
        np.testing.assert_array_equal(agent.ep.read(p, obs.feat, agent.model, True, 0),
                                      agent.ep.read(q, other.feat, agent.model, True, 0))

    def test_calibrated_transfer_grounds_fixed_refutation(self):
        from experiments import phase_k5_agent as A, phase_k5_gate as gate
        from src.phase_k5_core.interface import Client

        run = PerceptionRun(791)
        agent = A.core(791)
        model_before = agent.model.values.copy(), agent.model.index.copy()
        gate.calibrate_transfer_schema(run.transfer_calibration(), Client(agent))
        np.testing.assert_array_equal(model_before[0], agent.model.values)
        np.testing.assert_array_equal(model_before[1], agent.model.index)
        blob = agent.export()
        probe_agent = A.core(791)
        probe_agent.restore(blob, A.ACTIVE)
        fixed = gate.fixed_probe(run.transfer(0), Client(probe_agent))
        self.assertTrue(fixed["pickup_failed"])
        self.assertEqual(fixed["pre_carry"], 0.5)
        self.assertEqual(fixed["post_carry"], 0.0)
        self.assertEqual(A.pickup_diagnosis(probe_agent)["status"], "grounded failure updated")
