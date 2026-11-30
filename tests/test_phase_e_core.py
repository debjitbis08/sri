"""Unit tests locking Phase E core invariants (M1-M8) BEFORE running the dev pilot."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from experiments import phase_e_core as PE


class TestPhaseECoreInvariants(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        np.random.seed(7)

    def test_m5_se2_lie_converse_and_nonabelian_composition(self) -> None:
        """M5: Exact continuous converse G(-theta) == G(theta)^{-1} and non-abelian SE(2)."""
        rng = np.random.default_rng(11)
        g_a = np.column_stack([rng.uniform(-1.5, 1.5, 120), rng.uniform(-1.5, 1.5, 120), rng.uniform(-math.pi, math.pi, 120)])
        g_ab = np.column_stack([rng.uniform(-1.0, 1.0, 120), rng.uniform(-1.0, 1.0, 120), rng.uniform(-math.pi, math.pi, 120)])
        g_b = np.stack([PE.se2_compose(g_a[i], g_ab[i]) for i in range(120)], axis=0)

        core = PE.SE2LieOperatorCore(n_freq=4)
        core.fit(g_a, g_ab, g_b, steps=180)
        # Check algebraic orthogonality G(-theta) @ G(theta) == I
        for th in (-2.3, -0.7, 1.15, 2.8):
            prod = core.generator_matrix(-th) @ core.generator_matrix(th)
            self.assertLess(float(np.linalg.norm(prod - np.eye(8))), 1e-6)
        # Check exact converse compose(g, converse(g)) ~= id
        g_test = np.array([0.85, -0.45, 1.25], dtype=np.float64)
        g_inv = core.converse(g_test)
        self.assertLess(PE.se2_log_norm(core.compose(g_test, g_inv)), 1e-5)
        self.assertLess(PE.se2_pose_error(g_inv, PE.se2_inverse(g_test)), 0.02)
        # Check genuine non-abelian order sensitivity
        g1 = np.array([0.7, 0.2, 1.1], dtype=np.float64)
        g2 = np.array([-0.4, 0.6, 0.5], dtype=np.float64)
        self.assertGreater(PE.se2_pose_error(core.compose(g1, g2), core.compose(g2, g1)), 0.5)
        self.assertLess(core.persistent_bytes(), 512)

    def test_m5_stn_exact_contraction_and_negative_cycle(self) -> None:
        """M5: Exact STN transitive tightening and sound/complete negative-cycle detection."""
        slate = PE.STNLoopClosureSlate(m=6)
        # Consistent chain: t1-t0 in [1,2], t2-t1 in [1,2], t2-t0 in [2.5, 3.5]
        ok, D = slate.solve_stn([(0, 1, 1.0, 2.0), (1, 2, 1.0, 2.0), (0, 2, 2.5, 3.5)])
        self.assertTrue(ok)
        # Tightened t1-t0 upper bound must remain <= 2.0 and lower bound tightened >= 0.5
        self.assertAlmostEqual(float(D[0, 2]), 3.5, places=6)
        self.assertAlmostEqual(float(-D[2, 0]), 2.5, places=6)
        # Add inconsistent cycle: t2-t0 in [4.5, 5.0] contradicts 2+2=4.0
        ok_bad, _ = slate.solve_stn([(0, 1, 1.0, 2.0), (1, 2, 1.0, 2.0), (0, 2, 4.5, 5.0)])
        self.assertFalse(ok_bad)

    def test_m6_zeno_hysteresis_and_separated_margins(self) -> None:
        """M6: Zeno chatter absorption bounds mode hops; separated (phi_m, Sigma_psi) handles tight-safe vs hazard."""
        p = PE.HybridMechParams(mass=1.0, mu_static=0.5, mu_kinetic=0.35, x_stop=1.2, x_latch=1.2, u_unlock=1.0)
        sched = [(0.6, 0.55), (0.6, 0.52), (0.6, 1.1)]
        reg = PE.EventDrivenHybridCore(use_hysteresis=True, max_switches=20)
        raw = PE.EventDrivenHybridCore(use_hysteresis=False, max_switches=20)
        reg.est_params = p
        raw.est_params = p
        r_reg = reg.predict(0.0, 0.0, sched, chatter_osc=True)
        r_raw = raw.predict(0.0, 0.0, sched, chatter_osc=True)
        self.assertFalse(r_reg["zeno_stalled"])
        self.assertLessEqual(r_reg["switches"], 8)
        self.assertTrue(r_raw["zeno_stalled"])

        # Separated margin: tight known safe (tiny phi_hazard=0.07, tiny Sigma_psi) -> 0 probes & success!
        sysid = PE.SeparatedMarginActiveSysID(z_safe=3.0)
        rng = np.random.default_rng(19)
        res_tight = sysid.run_episode(
            x0=0.0, x_goal=0.93, x_hazard=1.00, goal_tol=0.06,
            prior_mean=np.array([1.0, 0.0]), prior_cov=np.diag([1e-5, 1e-5]),
            true_gain=1.0, true_bias=0.0, rng=rng,
        )
        self.assertTrue(res_tight["success"])
        self.assertEqual(res_tight["probes"], 0)
        self.assertFalse(res_tight["dropped"])

        # Uncertain irreversible hazard (starts right next to cliff with huge Sigma_psi) -> pauses, 0 drops!
        res_haz = sysid.run_episode(
            x0=0.90, x_goal=0.96, x_hazard=1.00, goal_tol=0.05,
            prior_mean=np.array([1.0, 0.0]), prior_cov=np.diag([0.5, 0.2]),
            true_gain=1.4, true_bias=0.1, rng=rng,
        )
        self.assertTrue(res_haz["paused"])
        self.assertFalse(res_haz["dropped"])

    def test_m7_curried_gated_entity_ops_and_idempotent_jig(self) -> None:
        """M7: O(d) per-entity storage, inert applicability mask, and idempotent jig discovery."""
        rng = np.random.default_rng(23)
        specs = [
            PE.EntitySpec(0, "active_shift", 1.0, 0.4, 0.0),
            PE.EntitySpec(1, "active_inv", 1.0, -0.4, 0.0),
            PE.EntitySpec(2, "idempotent_jig", 0.0, 0.0, -0.25),
            PE.EntitySpec(3, "inert", 1.0, 0.0, 0.0),
            PE.EntitySpec(4, "inert", 1.0, 0.0, 0.0),
        ]
        trans = []
        for sp in specs:
            for _ in range(10):
                x = float(rng.uniform(-0.8, 0.8))
                u = float(rng.uniform(-1.0, 1.0))
                ok, y = sp.apply(x, u)
                trans.append((sp.entity_id, x, u, ok, y))
        core = PE.CurriedGatedEntityOpCore(n_entities=5, d_state=16, h_basis=6, seed=3)
        core.fit(trans, steps=260)
        self.assertEqual(core.per_entity_bytes(), 64)
        self.assertIn(2, core.discovered_jigs)
        self.assertFalse(core.predict(3, 0.2, 0.5)[0])
        self.assertFalse(core.predict(4, -0.1, 0.3)[0])
        plan = core.plan_sensorless_alignment(x_goal=0.15)
        self.assertGreaterEqual(len(plan), 2)
        self.assertEqual(plan[0][0], 2)  # Starts by snapping onto idempotent jig!

    def test_m3_e3_pusht_limit_surface_sysid_and_budget(self) -> None:
        """M3 & E3: Exact limit-surface physics, 3-tap CoM sys-id recovery, and < 32 KB footprint."""
        agent = PE.HybridRelationalPushTAgent(enable_sysid=True, enable_habit_suspension=True, enable_tool_adaptation=True)
        self.assertLess(agent.persistent_bytes(), 1024)
        true_phys = PE.PushTPhysics(com_x=0.11, com_y=-0.12, c_ls=0.25, mu_contact=0.35)
        init_pose = np.array([0.0, 0.0, 0.2], dtype=np.float64)

        def env_step(p: np.ndarray, act: PE.PushAction):
            return PE.pusht_step(p, act, true_phys, PE.NOMINAL_TOOL, [], n_sub=8)

        _p, n_probes = agent.probe_physics(init_pose, env_step, [])
        self.assertEqual(n_probes, 3)
        self.assertLess(abs(agent.est_physics.com_x - true_phys.com_x), 0.04)
        self.assertLess(abs(agent.est_physics.com_y - true_phys.com_y), 0.05)


if __name__ == "__main__":
    unittest.main()
