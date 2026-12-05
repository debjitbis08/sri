"""Development checks for `src/phase_k3_core/` (docs/phase-k3-spec.md §2, §6 step 2). Dev seeds 791-794 only.

Run: .venv/bin/python -m experiments.k3_cost_ledger --label unit-tests --seeds 791,792,793,794 -- \
         .venv/bin/python -m unittest tests.test_phase_k3_dev -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.phase_k3_contract as K  # noqa: E402
from src.phase_k3_core import align as AL  # noqa: E402
from src.phase_k3_core import causal as CA  # noqa: E402
from src.phase_k3_core import planner as PL  # noqa: E402
from src.phase_k3_core import relcore as RC  # noqa: E402

DEV_SEEDS = (791, 792, 793, 794)


class GateTests(unittest.TestCase):
    """The five mechanical anti-shortcut gates (G1-G5) the contract also enforces at startup."""

    def test_01_gauge_invariance_and_generality(self) -> None:
        r = K.gate_gauge_and_generality()
        self.assertTrue(r["a_gauge_regression"]["passed"], r["a_gauge_regression"])
        for dom in ("b1_plane_d2", "b2_axis_d1", "b3_cycle_d0", "b4_branching_poset"):
            self.assertTrue(r[dom]["passed"], (dom, r[dom]))
        for name in ("inc_id_first", "dec_id_first", "payout_peaks_at_rank0"):
            g = r["a_gauge_regression"][name]
            self.assertEqual(max(g["rank_steps"]), 2)  # jump2 always +2 under every raw action order
            self.assertEqual(g["value_overrides_written"], 0)

    def test_02a_prompt_role_reversal_and_zero_shot(self) -> None:
        r = K.gate_prompt()
        for arm in ("k3_relmatrix_full", "symbolic_tabular_planner_baseline"):
            self.assertTrue(r[arm]["passed"], (arm, r[arm]))

    def test_02b_single_pass_her_slice(self) -> None:
        r = K.gate_her()
        self.assertTrue(r["passed"], r)
        self.assertLessEqual(r["k3_relmatrix_full"]["max_slice_visits"], r["k3_relmatrix_full"]["T"])

    def test_02c_bypass_admissible_h_rel(self) -> None:
        r = K.gate_bypass()
        self.assertTrue(r["open_bypass"]["passed"], r)
        self.assertTrue(r["closed_bypass"]["passed"], r)

    def test_03_causal_gate_and_coupled_override(self) -> None:
        r = K.gate_causal_and_coupled()
        self.assertTrue(r["test_03a"]["exact_rule_passed"], r)
        self.assertTrue(r["test_03a"]["stream_passed"], r["timed_decoy_stream"])
        self.assertTrue(r["test_03b"]["passed"], r["test_03b"])
        self.assertLess(r["_planning_ms"], 5.0)

    def test_04_shared_basis_and_static_audits(self) -> None:
        g3 = K.gate_shared_basis()
        self.assertTrue(g3["passed"], g3)
        li = K.verify_language_independence()
        self.assertTrue(li["passed"], li["violations"][:5])
        self.assertLessEqual(li["files"]["interface.py"]["effective_loc"], 120)
        st = K.static_dimension_audit()
        self.assertTrue(st["passed"], st["violations"][:5])


class CoreTests(unittest.TestCase):
    def test_beta_binomial_values(self) -> None:
        for (k1, n1, k0, n0), want in (((3, 3, 0, 3), 2.8478), ((4, 4, 0, 4), 3.9160), ((4, 4, 4, 4), -1.0217),
                                       ((2, 2, 0, 2), 1.8458)):
            self.assertAlmostEqual(CA.ln_bf10(k1, n1, k0, n0), want, places=4)

    def test_beta_binomial_matches_numerical_integration(self) -> None:
        G = 2000
        t = (np.arange(G) + 0.5) / G
        T1, T0 = np.meshgrid(t, t, indexing="ij")
        for k1, n1, k0, n0 in ((3, 3, 0, 3), (2, 4, 1, 3), (1, 2, 2, 2)):
            L = T1 ** k1 * (1 - T1) ** (n1 - k1) * T0 ** k0 * (1 - T0) ** (n0 - k0)
            m1 = 2 * (L * (T1 > T0)).mean()
            m0 = (t ** (k1 + k0) * (1 - t) ** (n1 - k1 + n0 - k0)).mean()
            self.assertAlmostEqual(CA.ln_bf10(k1, n1, k0, n0), float(np.log(m1 / m0)), places=2)

    def test_backward_slice_is_single_pass(self) -> None:
        T = 64
        traj = np.zeros((T, CA.TR_W), dtype=np.int64)
        traj[::2, CA.TR_SAL] = 1  # Theta(T) salient events
        traj[::2, CA.TR_CARRY_PRE] = 7
        traj[1::2, CA.TR_CARRY_POST] = 7
        keep, link, visited = CA.backward_slice(traj, T, 4)
        self.assertEqual(visited, T)
        self.assertTrue(keep[:-1].all())  # every salient step and every step that satisfied a later requirement
        self.assertEqual(int(keep[-1]), 0)  # the last step satisfies no later requirement and is not salient
        self.assertTrue((link[1:-1:2] >= 0).all())

    def test_gauge_orientation_independent_of_action_order(self) -> None:
        M = 10
        u = np.arange(M)
        rows = [np.minimum(u + 1, M - 1), np.maximum(u - 1, 0), np.minimum(u + 2, M - 1), u]
        for order in ((0, 1, 2, 3), (1, 0, 2, 3), (2, 1, 3, 0)):
            T = np.full((17, 16), -1, dtype=np.int64)
            for i, r in enumerate(order):
                T[i, :M] = rows[r]
            lin, rank, _, sh, st, _, _ = AL.order_invariants(T, 4, M, np.zeros(16, dtype=np.uint8))
            self.assertEqual(int(lin[0]), 1)
            self.assertEqual(int(st[order.index(2)]), 2)  # jump2 orients +1 toward its multi-preimage sink

    def test_open_addressed_table(self) -> None:
        tk = np.zeros(64, dtype=np.int64)
        ti = np.full(64, -1, dtype=np.int64)
        idx, is_new, m = PL.ht_claim(tk, ti, np.array([5, 69, 133, 5, 9]), 0, 10)
        self.assertEqual(m, 4)
        self.assertEqual(int(is_new.sum()), 4)
        self.assertEqual(int(idx[0]), int(idx[3]))
        got = PL.ht_find_insert(tk, ti, np.array([69, 133, 77]), np.zeros(3, dtype=np.int64), False)[0]
        self.assertTrue(got[0] >= 0 and got[1] >= 0 and got[2] == -1)

    def test_frozen_audit_excludes_only_scratch_and_execution_state(self) -> None:
        agent = K.make_agent("k3_relmatrix_full", 791)
        before = K._learned_state_hashes(agent)
        agent.stats[K.API.ST_STEPS] += 1
        agent.rng.integers(20)
        agent.kin.p_seen[K.EPH, 1, 0] = True
        agent.cz.ensure(K.EPH, 0, 5)
        self.assertEqual(K._learned_state_hashes(agent), before)
        agent.kin.p_seen[0, 1, 0] = True
        agent.core.B[0, 0, 0] += 1
        agent.cz.remember(5, np.ones(K.API.PAIR_CAP, dtype=np.int64))
        after = K._learned_state_hashes(agent)
        self.assertEqual({key for key in before if before[key] != after[key]}, {"kinematics", "core", "causal"})

    def test_decoy_report_uses_source_scope_and_actions(self) -> None:
        seed = 791
        agent = K.make_agent("k3_relmatrix_full", seed)
        world = K.episode_world(seed, "R3c", 0, K.stage_schemas(seed))
        agent.begin_episode()
        agent.select(world.observe())
        raw = np.sort(world.sc.act_ids)
        pull = int(np.searchsorted(raw, world.sc.act_ids[world.actions.index("pull")]))
        opening = int(np.searchsorted(raw, world.sc.act_ids[world.actions.index("open")]))
        cz, scope = agent.cz, agent.scope
        timed = cz.add_candidate(cz.ensure(scope, opening, 3), scope, pull, 5, 6)
        earlier = cz.add_candidate(cz.ensure(scope + 1, opening, 3), scope + 1, pull, 5, 6)
        other = cz.add_candidate(cz.ensure(scope, pull, 5), scope, opening, 3, 6)
        cz.st_meta[[earlier, other], 4] = CA.IDENTIFIED
        cz.st_meta[timed, 4] = CA.CONFOUNDED
        self.assertEqual(K._setter_report(agent)["n_identified"], 2)
        report = K._setter_report(agent, world)
        self.assertEqual(report["n_identified"], 0)
        self.assertEqual(report["n_confounded"], 1)

    def test_param_parity(self) -> None:
        n0, n1 = RC.param_count(0), RC.param_count(1)
        self.assertLessEqual(abs(n1 - n0) / n0, 0.05)


if __name__ == "__main__":
    unittest.main()
