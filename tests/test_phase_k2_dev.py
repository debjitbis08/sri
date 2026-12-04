"""Development checks for `src/phase_k2_core/` (docs/phase-k2-spec.md §2, §6 step 2). Dev seeds 781-784 only.

Run: .venv/bin/python -m experiments.k2_cost_ledger --label unit-tests --seeds 781,782,783,784 -- \
         .venv/bin/python -m unittest tests.test_phase_k2_dev -v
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

import experiments.phase_k2_contract as K  # noqa: E402
from experiments.phase_k2_worlds import stage_schemas  # noqa: E402
from src.phase_k2_core import align as AL  # noqa: E402
from src.phase_k2_core import api as API  # noqa: E402
from src.phase_k2_core import planner as PL  # noqa: E402
from src.phase_k2_core.override import ALPHA, OverrideTable  # noqa: E402
from src.phase_k2_core.relcore import S_CAP, RelCore, softmax_ce  # noqa: E402

DEV_SEEDS = (781, 782, 783, 784)


class GateTests(unittest.TestCase):
    """The five mechanical anti-shortcut gates (G1-G5) the contract also enforces at startup."""

    def test_01_dimension_order_poset_and_heldout_length(self) -> None:
        r = K.gate_dimension_order_length()
        for dom in ("a_plane_d2", "b_axis_d1", "c_heldout_ladder_lengths", "d_cycle_d0", "e_branching_poset"):
            self.assertTrue(r[dom]["passed"], (dom, r[dom]))
        self.assertEqual(r["a_plane_d2"]["canon_meta"][:3], [6, 4, 2])  # A_1 = 6, M = 4, d_c = 2
        self.assertEqual(r["b_axis_d1"]["canon_meta"][:3], [3, 1, 1])  # A_1 = 3, M = 1, d_c = 1
        self.assertEqual(r["d_cycle_d0"]["canon_meta"][:3], [4, 6, 0])  # A_1 = 4, M = 6, d_c = 0
        self.assertEqual(r["c_heldout_ladder_lengths"]["canon"]["linear"], 1)
        self.assertEqual([t["M2"] for t in r["c_heldout_ladder_lengths"]["trials"]], [7, 14])
        self.assertEqual(r["e_branching_poset"]["linear"], 0)  # Y-shaped functional graph: a poset, never ranked

    def test_02_blocked_first_two_crate_push(self) -> None:
        r = K.gate_contact()
        self.assertTrue(r["passed"], r)
        self.assertTrue(r["blocked_first_contact"])
        self.assertIn([1, 1], r["effect_slots"])
        self.assertNotIn([1, 1], r["immovable_control"]["effect_slots"])
        self.assertLessEqual(r["max_sweeps_per_step"], PL.B_SWEEP)

    def test_03_reward_regression_and_lstd_reference(self) -> None:
        r = K.gate_value()
        self.assertTrue(r["passed"], r)
        self.assertLessEqual(r["lstd_max_abs_err_pi1"], 1e-5)
        self.assertGreater(r["lstd_pi1_vs_vpi2_max_abs"], 1e-3)

    def test_04_value_override_and_memory_boundary(self) -> None:
        r = K.gate_value_override_and_memory()
        self.assertTrue(r["test_04a"]["passed"], r["test_04a"])  # 04a: safe tiers exact, target 9 -> 6
        self.assertEqual(r["test_04a"]["safe_tier_max_abs_change"], 0.0)
        self.assertTrue(r["test_04b"]["passed"], r["test_04b"])  # 04b: wrap override reroutes the planner
        self.assertTrue(r["test_04c"]["passed"], r["test_04c"])  # 04c: N3c memory boundary

    def test_05_shared_basis_and_static_audits(self) -> None:
        g3 = K.gate_shared_basis()
        self.assertTrue(g3["passed"], g3)
        li = K.verify_language_independence()
        self.assertTrue(li["passed"], li["violations"][:5])
        self.assertLessEqual(li["files"]["interface.py"]["effective_loc"], 120)
        self.assertTrue(K.static_dimension_audit()["passed"])


class CoreTests(unittest.TestCase):
    def test_precision_weighted_anchor_schwarz_eq6_and_naive(self) -> None:
        sc = RelCore(0, 781, 0)
        p = sc.params()
        sc.F_tot = [np.full_like(x, 2.0) for x in p]
        sc.anchor = [np.zeros_like(x) for x in p]
        sc.F_acc = [np.full_like(x, 6.0) for x in p]
        sc.F_cnt[0] = 2  # F_scope = 3
        theta = [x.copy() for x in p]
        sc.consolidate_scope()
        for i in range(len(p)):
            np.testing.assert_allclose(sc.anchor[i], 3.0 * theta[i] / 5.0)
            np.testing.assert_allclose(sc.F_tot[i], 5.0)
        naive = RelCore(0, 781, 1)
        naive.F_acc = [np.full_like(x, 6.0) for x in naive.params()]
        naive.F_cnt[0] = 2
        naive.consolidate_scope()
        np.testing.assert_allclose(naive.F_tot[0], 3.0)
        np.testing.assert_allclose(naive.anchor[0], naive.params()[0])

    def test_analytic_gradients_both_backends_multi_entry(self) -> None:
        rng = np.random.default_rng(781)
        for be in (0, 1):
            c = RelCore(be, 7, 0)
            c.n_slots[0] = 3
            pu = rng.integers(1, 1 << 40, size=(5, 16))
            pv = rng.integers(1, 1 << 40, size=(5, 16))
            g = np.c_[np.ones(5), rng.integers(0, 2, 5)]
            y = rng.integers(0, 3, 5)
            mask = np.arange(S_CAP) < 3

            def loss_a() -> float:
                p_, _ = softmax_ce(c._role_a(pu, pv, g, None)[0], y, mask)
                return float(-np.log(p_[np.arange(5), y]).mean())

            _, dl = softmax_ce(c._role_a(pu, pv, g, None)[0], y, mask)
            grads = c._role_a(pu, pv, g, dl)[1]
            T = np.full((17, 16), -1)
            T[:2, :4] = [[1, 2, 3, 0], [3, 0, 1, 2]]
            c.set_canonical(1, T, 2, 4, 0, np.ones(17, dtype=bool))
            v, cc, yy = c.roleC_rows(1)
            gc = c._role_c(v, cc, yy, 4, 1)[1]
            for pi, P in enumerate(c.params()):
                for _ in range(3):
                    idx = tuple(int(rng.integers(0, dd)) for dd in P.shape)
                    old = P[idx]
                    P[idx] = old + 1e-6
                    la, lc = loss_a(), c._role_c(v, cc, yy, 4, 1)[0]
                    P[idx] = old - 1e-6
                    la2, lc2 = loss_a(), c._role_c(v, cc, yy, 4, 1)[0]
                    P[idx] = old
                    self.assertAlmostEqual((la - la2) / 2e-6, grads[pi][idx], places=6)
                    self.assertAlmostEqual((lc - lc2) / 2e-6, gc[pi][idx], places=6)

    def test_single_contradiction_override_weight(self) -> None:
        t = OverrideTable()
        t.record(3, 0, 12345, 2, 2, 0, 0, True)
        i = t.find(t.kfor(3, 0, 12345, 2))
        self.assertAlmostEqual(t.w_prior(i), 0.5 * np.exp(-ALPHA), places=12)
        self.assertTrue(t.active(i))

    def test_rank_filter_clamps_and_order_invariants(self) -> None:
        # clamped ladder f_k(r) = min(r + k, M - 1): n_fix = 1, deficit k, sink pre-image k + 1
        M = 10
        u = np.arange(M)
        T = np.full((17, 16), -1, dtype=np.int64)
        T[0, :M] = np.minimum(u + 1, M - 1)
        T[1, :M] = np.maximum(u - 1, 0)
        T[2, :M] = np.minimum(u + 2, M - 1)
        T[3, :M] = u
        lin, rank, plt, sh, st, nfix, nim = AL.order_invariants(T, 4, M, np.zeros(16, dtype=np.uint8))
        self.assertEqual(int(lin[0]), 1)
        self.assertEqual(nfix[:4].tolist(), [1, 1, 1, M])
        self.assertEqual((M - nim[:3]).tolist(), [1, 1, 2])
        self.assertEqual(sorted(abs(x) for x in st[:4].tolist()), [0, 1, 1, 2])
        # a self-loop under +1 pins the top exactly; under -1 the bottom exactly
        R, F = AL.rk_init(0)
        out = AL._rk_branches(R, F, 0, 0, 1)
        off, ms = np.nonzero(out[0][1])
        self.assertTrue(np.all(off == ms - 1))
        out = AL._rk_branches(R, F, 0, 0, -2)
        off, _ = np.nonzero(out[0][1])
        self.assertTrue(np.all(off == 0))


class StreamTests(unittest.TestCase):
    def test_sweep_bound_and_frozen_live_runtime(self) -> None:
        for seed in DEV_SEEDS[:2]:
            sc = stage_schemas(seed)
            ag = K.make_agent("k2_relmatrix_full", seed)
            for st in ("S1", "N1a", "N1b"):
                K.run_stage(ag, seed, st, sc)
            self.assertLessEqual(int(ag.stats[API.ST_MAX_SWEEPS_STEP]), PL.B_SWEEP)
            ag.set_frozen(True)
            before = [x.copy() for x in ag.core.params()]
            canon = ag.kin.c_T.copy()
            cw = ag.kin.c_w.copy()
            n_ovr, n_scope = int(ag.ovr.count[0]), int(ag.kin.s_n[0])
            r, _ = K.run_stage(ag, seed, "N2", sc, range(0, 3))  # unknown scope while frozen: ephemeral
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(before, ag.core.params())))
            self.assertTrue(np.array_equal(canon, ag.kin.c_T) and np.array_equal(cw, ag.kin.c_w))
            self.assertEqual(int(ag.ovr.count[0]), n_ovr)
            self.assertEqual(int(ag.kin.s_n[0]), n_scope)
            self.assertEqual(r["counters"]["optimizer_steps"], 0)

    def test_pi05_midstream_equivalence(self) -> None:
        r = K.midstream_equivalence(781)
        self.assertEqual(r["max_abs_param_diff"], 0.0)
        self.assertTrue(r["state_sha_equal"] and r["episodes_equal"])
        self.assertLess(r["checkpoint_bytes"], 5 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
