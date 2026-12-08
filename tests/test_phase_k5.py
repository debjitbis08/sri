"""Unit fixtures for K.5 geometry, isolation and evaluator timing."""

import unittest
from dataclasses import fields

import numpy as np

from experiments import phase_k5_gate as gate
from experiments import phase_k5_worlds as W
from experiments import phase_k3_worlds as G
from experiments.phase_k3_contract import _face_path


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.run = W.PerceptionRun()
        self.world = self.run.transfer(0)

    def test_geometry(self):
        w = self.world
        feat = w.observe().feat[w.item_rows]
        same = np.linalg.norm(feat[:3, None] - feat[None, :3], axis=-1)
        different = np.linalg.norm(feat[:3] - feat[3], axis=-1)
        self.assertLess(same.max(), different.min())
        self.assertTrue(np.allclose(np.linalg.norm(feat, axis=1), 1))
        f = self.run.familiar(0)
        self.assertIs(f.run.basis, w.run.basis)
        self.assertIs(f.run.prototypes, w.run.prototypes)
        self.assertTrue(np.allclose(self.run.basis.T @ self.run.basis, np.eye(W.L)))
        self.assertFalse(np.allclose(f.shift, w.shift))
        different_shift = W.unit(w.projected[w.item_rows] - w.shift + f.shift)
        self.assertFalse(np.allclose(feat, different_shift))
        self.assertLess(np.linalg.norm(different_shift[:3, None] - different_shift[None, :3], axis=-1).max(),
                        np.linalg.norm(different_shift[:3] - different_shift[3], axis=-1).min())

    def test_counterbalance_and_shape_intervention(self):
        original = self.world.observe()
        for i in range(4):
            w = self.run.transfer(i)
            obs = w.observe()
            np.testing.assert_array_equal(w.roles, np.roll(np.arange(4), i))
            for field in ("ids", "disc", "cont", "acts"):
                np.testing.assert_array_equal(getattr(original, field), getattr(obs, field))
            np.testing.assert_array_equal(original.feat[self.world.item_rows],
                                          obs.feat[w.item_rows[np.argsort(w.roles)]])
            for item in w.items:
                self.assertIsNotNone(_face_path(w, item.pos))
        f, w = self.run.familiar(0).observe(), original
        self.assertFalse(set(map(tuple, f.disc[:, 1:])) & set(map(tuple, w.disc[:, 1:])))
        perm = self.run.transfer(0, permuted=True)
        delta = (perm.projected - self.world.projected) @ self.run.basis
        np.testing.assert_allclose(delta[:, 4:], 0, atol=1e-14)
        np.testing.assert_allclose(delta[self.world.item_rows[[W.FIXED, W.HEAVY]]], 0)

    def test_load_and_perimeter(self):
        light, heavy = self.run.transfer(0), self.run.transfer(0)
        for w in (light, heavy):
            gate.position_probe(w, W.KEY)
        heavy.mass[W.KEY] += 3
        before_l, before_h = light.observe(), heavy.observe()
        self.assertEqual({field.name for field in fields(before_l)},
                         {field.name for field in fields(G.Obs)} | {"feat", "load"})
        for field in fields(before_l):
            np.testing.assert_array_equal(getattr(before_l, field.name), getattr(before_h, field.name))
            self.assertIsInstance(getattr(before_l, field.name), np.ndarray)
        self.assertEqual(before_l.load.size, 0)
        for w in (light, heavy):
            w.step(G.G_PICK)
            self.assertEqual(w.observe().load.shape, (1,))
        np.testing.assert_array_equal(light.observe().feat, heavy.observe().feat)
        self.assertAlmostEqual(float((heavy.observe().load - light.observe().load)[0]), 3)
        previous = light.observe()
        light.step(G.G_NOOP)
        self.assertFalse(np.array_equal(previous.feat, light.observe().feat))
        self.assertNotEqual(previous.load[0], light.observe().load[0])
        light.step(G.G_DROP)
        self.assertEqual(light.observe().load.size, 0)
        fixed = self.run.transfer(0)
        gate.position_probe(fixed, W.FIXED)
        state = fixed.state_key()
        fixed.step(G.G_PICK)
        self.assertEqual(fixed.state_key(), state)
        self.assertEqual(fixed.observe().load.size, 0)

    def test_layouts_have_feasible_solve_and_probe_paths(self):
        for i in range(4):
            w = self.run.transfer(i)
            slot = int(np.flatnonzero(w.roles == W.KEY)[0])
            for action in _face_path(w, w.items[slot].pos):
                w.step(action)
            w.step(G.G_PICK)
            for action in _face_path(w, w.doors[0].pos):
                w.step(action)
            w.step(G.G_TOG)
            for _ in range(3):
                w.step(G.G_FWD)
            self.assertTrue(w.solved())
        light = self.run.transfer(0)
        gate.position_probe(light, W.KEY)
        light.step(G.G_PICK)
        self.assertTrue(_face_path(light, light.doors[0].pos))


class TapeClient:
    """Unit-only action tape with a sensor that records scoring order."""

    def __init__(self, actions, raw_actions, row_scores):
        self.actions = iter(actions)
        self.raw = raw_actions
        self.row_scores = row_scores
        self.events = []

    def begin(self): pass
    def end(self): pass

    def select(self, obs):
        self.events.append(("select", bool(obs.load.size)))
        return self.raw[next(self.actions)]

    def observe(self, obs):
        self.events.append(("observe", bool(obs.load.size)))

    def scores(self, obs, *, masked=False):
        self.events.append(("score", bool(obs.load.size)))
        return self.row_scores


class ScoringTests(unittest.TestCase):
    def test_precontact_ranking_before_pickup_and_expensive_events(self):
        run = W.PerceptionRun()
        w = run.transfer(0)
        gate.position_probe(w, W.BALL)
        door = w.doors[0].pos
        # Use an independent simulator to produce a mechanically valid tape.
        other = run.transfer(0)
        gate.position_probe(other, W.BALL)
        other.step(G.G_PICK)
        path = _face_path(other, door)
        actions = [G.G_PICK, *path, G.G_TOG]
        w.max_steps = len(actions)
        row_scores = np.zeros(w.observe().ids.size)
        row_scores[w.item_rows] = (3, 2, 1, 0)
        client = TapeClient(actions, w.sc.act_ids, row_scores)
        result = gate.free_episode(w, client)
        self.assertEqual(result["interaction"]["step"], 1)
        self.assertEqual(client.events[:4], [("select", False), ("score", False),
                                             ("score", False), ("observe", True)])
        self.assertEqual(result["first_pickup"], "ball")
        self.assertGreaterEqual(result["wrong_tries"], 3)
        self.assertEqual({entry["event"] for entry in result["expenses"]}, {"transport", "toggle"})
        self.assertFalse(result["solved"])

    def test_gate_requires_controls_and_rejects_ties(self):
        fit = {"scores": [3, 2, 1, 0], "masked": [3, 2, 1, 0], "permuted": [0, 2, 1, 3],
               "load_present": False}
        episode = {"interaction": fit, "first_pickup": "key", "expenses": [], "solved": True,
                   "retention": {"solved": True}, "wrong_tries": 0}
        fixed = {"post_fit": 0.1, "pre_fit": 0.2, "post_carry": 0.5, "pre_carry": 0.5,
                 "pickup_failed": True, "retries": []}
        light = {"pre_fit": 0.6, "post_fit": 0.5, "decision": "toward", "pickup": True, "load": [1]}
        heavy = dict(light, post_fit=0.1, decision="drop", load=[4])
        ablated = dict(light, load=[])
        loads = [light, heavy, light, ablated, ablated]
        self.assertTrue(gate.score_gate([episode], [dict(episode, wrong_tries=1)], loads, fixed, True)["passed"])
        self.assertFalse(gate.score_gate([episode], [episode], loads, fixed, True)["passed"])
        fit["scores"] = [3, 2, 0, 0]
        self.assertFalse(gate.score_gate([episode], [dict(episode, wrong_tries=1)], loads, fixed, True)["passed"])


if __name__ == "__main__":
    unittest.main()
