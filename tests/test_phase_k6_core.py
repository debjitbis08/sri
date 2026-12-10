import ast
import hashlib
from pathlib import Path
from unittest import TestCase

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments.phase_k6_worlds import GATE_SEED, K6Run
from experiments.phase_k6_eval import train_tally, train_motion
from src.phase_k5_core import evidence as prior, plan_curiosity as PC
from src.phase_k6_core.counter import Counter, EVENTS, EVT_INC, EVT_DEC, EVT_NULL
from src.phase_k6_core.evidence import Episode
from src.phase_k6_core.grounding import TallyGrounder, box_signature
from src.phase_k6_core.outcome_curiosity import K_CUR_SHORT, H_CUR_CAP, shortlist

CORE = Path(__file__).resolve().parents[1] / "src/phase_k6_core"


def interface_sequences():
    for sign, event in ((1, EVT_INC), (-1, EVT_DEC)):
        for count in range(1, 9):
            yield [event] * count, count * sign
    yield [EVT_INC, EVT_INC, EVT_DEC, EVT_DEC], 0
    yield [EVT_INC, EVT_DEC, EVT_INC, EVT_INC, EVT_DEC], 1
    yield [EVT_DEC, EVT_DEC, EVT_INC], -1
    yield [EVT_INC] + [EVT_NULL] * 20 + [EVT_INC], 2
    yield [EVT_DEC] + [EVT_NULL] * 20 + [EVT_INC], 0


class CounterTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counter = Counter(GATE_SEED)
        cls.grounder = TallyGrounder()
        cls.training = train_tally(K6Run(GATE_SEED).world_a, cls.grounder, cls.counter, GATE_SEED)

    def test_world_a_and_direct_transfer(self):
        self.assertEqual(self.training[0].shape[0] + self.training[1].size + self.training[2].size, 120)
        self.assertTrue(np.any(self.training[1] == -1))
        self.assertTrue(np.any(self.training[1] == 1))
        for seq, target in interface_sequences():
            self.counter.begin_episode()
            for event in EVENTS[seq]:
                self.counter.step(event)
            with self.subTest(seq=seq, target=target):
                self.assertEqual(round(self.counter.residual(target) + target), target)
                self.assertTrue(self.counter.should_stop(target), self.counter.counter_params)

    def test_binary_roundtrip_reset_and_freeze(self):
        counter = Counter(GATE_SEED)
        counter.restore(self.counter.export())
        counter.freeze_counter = 1
        blob = counter.export()
        self.assertEqual(blob[:4], b"K601")
        self.assertLess(len(blob), 5 * 1024 ** 2)
        clone = Counter(GATE_SEED)
        clone.restore(blob)
        self.assertEqual(hashlib.sha256(blob).digest(), hashlib.sha256(clone.export()).digest())
        self.assertEqual(np.max(abs(counter.counter_params - clone.counter_params)), 0.)
        trajectories = EVENTS[[[EVT_INC]]]
        for solved in (False, True):
            clone.fit_binary(trajectories, np.array([1]), np.array([1]), np.array([solved]))
            clone.fit_signed(trajectories, np.array([1]), np.array([1]), np.array([0]))
            self.assertEqual(clone.export(), blob)
        clone.reset_counter_params(GATE_SEED)
        np.testing.assert_array_equal(clone.counter_params, Counter(GATE_SEED).counter_params)
        self.assertEqual(clone.freeze_counter, 1)


class StructureTests(TestCase):
    def test_language_independence(self):
        report = verify_language_independence(CORE)
        self.assertEqual(report["violations"], [])
        for path in CORE.glob("*.py"):
            tree = ast.parse(path.read_text())
            self.assertEqual([n.value for n in ast.walk(tree)
                              if isinstance(n, ast.Constant) and isinstance(n.value, str)], [])
            self.assertFalse(any(isinstance(n, (ast.Name, ast.Attribute)) and
                                 (n.id if isinstance(n, ast.Name) else n.attr) in
                                 {"box_mode", "discriminator", "route_contact", "structural_candidates"}
                                 for n in ast.walk(tree)))

    def test_stateless_caps_and_kinematic_priority(self):
        interactions = np.array([[0, 0, eid, 0, 1, 0] for eid in range(10)])
        rows = np.vstack((interactions, [PC.KINEMATIC, 1, -1, 0, 2, 0]))
        ids = np.arange(10)
        np.testing.assert_array_equal(shortlist(rows, 0, ids, ids), [10])
        self.assertEqual(shortlist(interactions, 0, ids, ids).size, K_CUR_SHORT)
        self.assertEqual((K_CUR_SHORT, H_CUR_CAP), (6, 24))

    def test_curiosity_extends_only_without_grounded_options_and_caps_retry(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from experiments.phase_k6_eval import make_agent
        from src.phase_k5_core import agent as inherited, planning as P
        from src.phase_k6_core.outcome_curiosity import OutcomePlans

        empty = np.empty((0, P.COLUMNS), dtype=np.int64)
        grounded = np.array([[P.ACQ, 0, 0, 0, 1, 1]])
        provisional = grounded.copy()
        provisional[:, P.GROUND] = 0
        cases = ((129, empty, -1, False, 64), (200, provisional, -1, False, 80),
                 (160, grounded, -1, False, 3), (160, empty, 0, False, 3),
                 (160, empty, -1, True, 3), (7, empty, -1, False, 3))
        for budget, options, selected, rejected, expected in cases:
            with self.subTest(budget=budget, options=options.tolist(), selected=selected, rejected=rejected):
                agent = make_agent(GATE_SEED)
                search = agent.plan_curiosity = OutcomePlans(200, 32)
                search.left = 3
                search.paths[0, 0, 0] = 17
                search.comparison_prefix[0, 0, 0] = 23
                responses = [(options, selected), (options, 1)]
                with patch.object(inherited.Agent, "explore_plans", side_effect=responses) as call:
                    _, action = agent.explore_plans(SimpleNamespace(budget=budget), options, None, None,
                                                    -1, 0, False, rejected, None, None, None)
                self.assertEqual(search.left, expected)
                self.assertLessEqual(search.left, budget // 2)
                self.assertEqual(search.allowance - search.left, 29)
                self.assertGreaterEqual(search.paths.shape[1], expected)
                self.assertGreaterEqual(search.comparison_prefix.shape[1], expected)
                self.assertEqual((search.paths[0, 0, 0], search.comparison_prefix[0, 0, 0]), (17, 23))
                extended = expected > 3
                self.assertEqual(call.call_count, 2 if extended else 1)
                self.assertEqual(action, 1 if extended else selected)

    def test_hand_emptying(self):
        pair = np.array([15, 20])
        np.testing.assert_array_equal(box_signature(4, -1, 20, 15, pair, True, False), [0, 1, 1, 1])
        np.testing.assert_array_equal(box_signature(4, -1, -1, 9, pair, True, True), [0, 1, 0, 0])
        np.testing.assert_array_equal(box_signature(4, 4, 20, 15, pair, False, False), [0, 0, 0, 1])

    def test_unbound_carried_blocker_records_local_trial(self):
        from types import SimpleNamespace

        p = SimpleNamespace(
            ids=np.array([1, 2, 3]), carry=1, f=0, n=3, haspos=np.array([1, 0, 1]),
            pos=np.array([[0, 0, 0], [-1, -1, -1], [1, 0, 0]]),
            xk=np.zeros((3, prior.PAIR_CAP), dtype=np.int64),
            xv=np.zeros((3, prior.PAIR_CAP), dtype=np.int64),
        )
        ep = Episode(32)
        model = prior.Model(32)
        ep.blockers = np.array([3])
        ep.faced = 3
        ep.role_trials(9, p, p, -1, False, True, model)
        np.testing.assert_array_equal(ep.outcomes, [[2, 0]])
        self.assertEqual(ep.trials[0, 1], 3)
        self.assertEqual(model.index[0, 1], 0)

    def test_box_calibration_predicate_elimination(self):
        from src.phase_k6_core.grounding import box_audit

        run = K6Run(GATE_SEED)
        counter = Counter(GATE_SEED)
        train_tally(run.world_a, TallyGrounder(), counter, GATE_SEED)
        pair = np.array([15, 20])
        proposals = [
            box_signature(-1, 4, -1, 17, pair, True, False),
            box_signature(4, -1, -1, 9, pair, True, True),
            box_signature(-1, 4, -1, 17, pair, True, False),
            box_signature(4, -1, 20, 15, pair, True, False),
            box_signature(-1, -1, 20, 15, pair, False, False),
        ]
        np.testing.assert_array_equal(
            box_audit(counter, np.array([proposals]), np.array([5]), np.array([1]), np.array([True])),
            [False, False, True, False],
        )

    def test_world_b1_calibration_is_online_and_frozen(self):
        from src.phase_k6_core.grounding import MotionGrounder

        run = K6Run(GATE_SEED)
        counter = Counter(GATE_SEED)
        train_tally(run.world_a, TallyGrounder(), counter, GATE_SEED)
        counter.freeze_counter = 1
        blob = counter.export()
        motion = MotionGrounder()
        histories, lengths, solved, scores, candidates = train_motion(run.world_b1, motion, counter)
        self.assertEqual(histories.shape, (4, 32, 2))
        self.assertTrue(np.all(lengths < 32))
        self.assertEqual(candidates, 0)
        self.assertEqual(counter.export(), blob)
        self.assertEqual(motion.selected, int(np.argmax(scores[-1])))
        self.assertEqual(solved.shape, (4,))
        self.assertNotEqual(histories[1, 0, 0], histories[3, 0, 0])
        self.assertGreaterEqual(motion.motion[0], 0)

    def test_world_b2_clone_roundtrip_and_matched_transitions(self):
        from experiments.phase_k6_eval import make_agent, matched_b2, shared_checkpoint
        from src.phase_k6_core.agent import ACTIVE

        run = K6Run(GATE_SEED)
        counter = Counter(GATE_SEED)
        train_tally(run.world_a, TallyGrounder(), counter, GATE_SEED)
        blob, summary = shared_checkpoint(run, counter, {"phases": {}})
        agent = make_agent(GATE_SEED)
        agent.restore_k6(blob, ACTIVE)
        self.assertEqual(agent.event_index, -1)
        agent.end_calibration(np.asarray([[[1, 1, 1, 1], [1, 1, 0, 1]]], dtype=bool),
                              np.array([2]), np.array([1]), np.array([True]))
        self.assertEqual(summary["max_delta_theta"], 0.)
        self.assertEqual(matched_b2(run, agent)["passed"], 3)

    def test_world_b2_online_calibration_budget(self):
        from experiments.phase_k6_eval import calibrate_b2, clone_agent, shared_checkpoint

        run = K6Run(GATE_SEED)
        counter = Counter(GATE_SEED)
        train_tally(run.world_a, TallyGrounder(), counter, GATE_SEED)
        blob, _ = shared_checkpoint(run, counter, {"phases": {}})
        agent = clone_agent(GATE_SEED, blob, "k6_full_frozen_cnt")
        params = agent.counter.counter_params.copy()
        calibration = calibrate_b2(run, agent)
        self.assertEqual([r["target"] for r in calibration["episodes"]], [1, 2, 1, 2])
        np.testing.assert_array_equal(params, agent.counter.counter_params)
        self.assertTrue(all(r["steps"] <= 160 for r in calibration["episodes"]))
        self.assertEqual(calibration["eliminated"], ["valid_pickup", "any_hand_empty", "any_toggle_at_box"],
                         [(r["steps"], r["solved"], r["surviving_hypotheses"]) for r in calibration["episodes"]])

    def test_witnessed_contact_survives_three_replenished_deliveries(self):
        from experiments.phase_k6_eval import b2_episode, calibrate_b2, clone_agent, shared_checkpoint
        from experiments.phase_k6_worlds import KEY
        from src.phase_k5_core.evidence import ROLE_REFUTED

        run = K6Run(GATE_SEED)
        counter = Counter(GATE_SEED)
        train_tally(run.world_a, TallyGrounder(), counter, GATE_SEED)
        blob, _ = shared_checkpoint(run, counter, {"phases": {}})
        agent = clone_agent(GATE_SEED, blob, "k6_full_frozen_cnt")
        calibration = calibrate_b2(run, agent)
        self.assertEqual(calibration["event"], "consumed_deposit")
        world = run.world_b2(0, 3, 940)
        result = b2_episode(world, agent)
        valid_item = world.item_ids[np.flatnonzero(world.roles == KEY)[0]]
        self.assertFalse(np.any((agent.ep.context[:, 0] == valid_item)
                                & (agent.ep.context[:, 1] == ROLE_REFUTED)))
        self.assertEqual(world.hidden_box_count, 3)
        self.assertTrue(result["solved"])
