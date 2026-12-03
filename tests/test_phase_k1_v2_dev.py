"""Development checks for `src/phase_k_v2_core/` (docs/phase-k1-v2-spec.md §2, §6 step 2). Dev seeds 771-774 only.

Run: .venv/bin/python -m experiments.k1_v2_cost_ledger --label unit-tests --seeds 771,772,773,774 -- \
         .venv/bin/python -m unittest tests.test_phase_k1_v2_dev -v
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

import experiments.phase_k1_v2_contract as K  # noqa: E402
from experiments.phase_k1_v2_worlds import stage_schemas  # noqa: E402
from src.phase_k_v2_core import api as API  # noqa: E402
from src.phase_k_v2_core import planner as PL  # noqa: E402
from src.phase_k_v2_core.override import ALPHA, OverrideTable  # noqa: E402
from src.phase_k_v2_core.relcore import S_CAP, RelCore, softmax_ce  # noqa: E402

DEV_SEEDS = (771, 772, 773, 774)


class GateTests(unittest.TestCase):
    """The five mechanical anti-shortcut gates (G1-G5) the contract also enforces at startup."""

    def test_01_dimension_and_arity_generality(self) -> None:
        r = K.gate_cross_dimensional()
        for dom in ("plane_d2", "axis_d1", "graph_d0"):
            self.assertTrue(r[dom]["passed"], (dom, r[dom]))
        self.assertEqual(r["plane_d2"]["canon_meta"][:3], [6, 4, 2])  # A_1 = 6, M = 4, d_c = 2
        self.assertEqual(r["axis_d1"]["canon_meta"][:3], [3, 1, 1])  # A_1 = 3, M = 1, d_c = 1
        self.assertEqual(r["graph_d0"]["canon_meta"][:3], [4, 6, 0])  # A_1 = 4, M = 6, d_c = 0

    def test_02_two_crate_sequential_push(self) -> None:
        r = K.gate_two_crate()
        self.assertTrue(r["passed"], r)
        self.assertIn([1, 1], r["effect_slots"])  # coupled translation discovered from transitions
        self.assertNotIn([1, 1], r["immovable_control"]["effect_slots"])  # no built-in push rule
        self.assertLessEqual(r["max_sweeps_per_step"], PL.B_SWEEP)

    def test_03_override_transfers_across_layout_shifts(self) -> None:
        r = K.gate_override_transfer()
        for st in ("S3a", "S3c"):
            self.assertTrue(r[st]["passed"], (st, r[st]))
            self.assertEqual(r[st]["accuracy"], 1.0)
            self.assertTrue(r[st]["keys_coordinate_free"])

    def test_04_single_live_basis_and_param_parity(self) -> None:
        r = K.gate_shared_basis()
        self.assertTrue(r["passed"], r)
        self.assertLessEqual(r["relative_param_gap"], 0.05)

    def test_05_static_audits(self) -> None:
        li = K.verify_language_independence()
        self.assertTrue(li["passed"], li["violations"][:5])
        self.assertLessEqual(li["files"]["interface.py"]["effective_loc"], 120)
        self.assertTrue(K.static_dimension_audit()["passed"])
        self.assertTrue(K.static_override_audit()["passed"])


class CoreTests(unittest.TestCase):
    def test_precision_weighted_anchor_schwarz_eq6_and_naive(self) -> None:
        sc = RelCore(0, 771, 0)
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
        naive = RelCore(0, 771, 1)
        naive.F_acc = [np.full_like(x, 6.0) for x in naive.params()]
        naive.F_cnt[0] = 2
        naive.consolidate_scope()
        np.testing.assert_allclose(naive.F_tot[0], 3.0)
        np.testing.assert_allclose(naive.anchor[0], naive.params()[0])

    def test_analytic_gradients_both_backends(self) -> None:
        rng = np.random.default_rng(771)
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
            c.set_canonical(T, 2, 4, 0)
            v, cc, yy = c.roleC_rows()
            gc = c._role_c(v, cc, yy, 4)[1]
            for pi, P in enumerate(c.params()):
                for _ in range(3):
                    idx = tuple(int(rng.integers(0, dd)) for dd in P.shape)
                    old = P[idx]
                    P[idx] = old + 1e-6
                    la, lc = loss_a(), c._role_c(v, cc, yy, 4)[0]
                    P[idx] = old - 1e-6
                    la2, lc2 = loss_a(), c._role_c(v, cc, yy, 4)[0]
                    P[idx] = old
                    self.assertAlmostEqual((la - la2) / 2e-6, grads[pi][idx], places=6)
                    self.assertAlmostEqual((lc - lc2) / 2e-6, gc[pi][idx], places=6)

    def test_single_contradiction_override_weight(self) -> None:
        t = OverrideTable()
        t.record(3, 0, 12345, 2, 2, 0, 0, True)
        i = t.find(t.kfor(3, 0, 12345, 2))
        self.assertAlmostEqual(t.w_prior(i), 0.5 * np.exp(-ALPHA), places=12)
        self.assertTrue(t.active(i))


class StreamTests(unittest.TestCase):
    def test_sweep_bound_and_frozen_live_runtime_all_dev_seeds(self) -> None:
        for seed in DEV_SEEDS:
            sc = stage_schemas(seed)
            ag = K.make_agent("k1_v2_relmatrix_full", seed)
            for st in ("S1", "S2"):
                K.run_stage(ag, seed, st, sc)
            self.assertLessEqual(int(ag.stats[API.ST_MAX_SWEEPS_STEP]), PL.B_SWEEP)
            ag.set_frozen(True)
            before = [x.copy() for x in ag.core.params()]
            canon = ag.kin.c_T.copy()
            n_ovr, n_scope = int(ag.ovr.count[0]), int(ag.kin.s_n[0])
            r, _ = K.run_stage(ag, seed, "S3b", sc, range(0, 2))  # unknown scope while frozen: ephemeral
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(before, ag.core.params())))
            self.assertTrue(np.array_equal(canon, ag.kin.c_T))
            self.assertEqual(int(ag.ovr.count[0]), n_ovr)
            self.assertEqual(int(ag.kin.s_n[0]), n_scope)
            self.assertGreater(r["counters"]["plans"], 0)
            self.assertEqual(r["counters"]["optimizer_steps"], 0)
            self.assertLessEqual(int(ag.stats[API.ST_MAX_SWEEPS_STEP]), PL.B_SWEEP)

    def test_pi05_midstream_equivalence(self) -> None:
        r = K.midstream_equivalence(771)
        self.assertEqual(r["max_abs_param_diff"], 0.0)
        self.assertTrue(r["state_sha_equal"] and r["episodes_equal"])
        self.assertLess(r["checkpoint_bytes"], 5 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
