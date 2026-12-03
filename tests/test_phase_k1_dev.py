"""Development checks for `src/phase_k_core/` (docs/phase-k-program.md §3.5 step 2). Dev seeds 761-764 only.

Run: .venv/bin/python experiments/k1_cost_ledger.py --label unit-tests --seeds 761,762,763,764 -- \
         .venv/bin/python -m unittest tests.test_phase_k1_dev -v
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

import experiments.phase_k1_contract as K  # noqa: E402
from experiments.phase_k1_worlds import D4, DIRS, stage_schemas  # noqa: E402
from src.phase_k_core import align as AL  # noqa: E402
from src.phase_k_core.effects import Kinematics  # noqa: E402
from src.phase_k_core.override import ALPHA, OverrideTable  # noqa: E402
from src.phase_k_core.relcore import Scorer  # noqa: E402

DEV_SEEDS = (761, 762, 763, 764)


def canonical_table() -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth C4 x Z^2 kinematics: TL, TR, FWD, BWD, NOOP, INTERACT over orientations N, E, S, W."""
    nxt = np.zeros((6, 4), dtype=np.int64)
    disp = np.zeros((6, 4, 2), dtype=np.int64)
    for o in range(4):
        nxt[:, o] = o
        nxt[0, o] = (o - 1) % 4
        nxt[1, o] = (o + 1) % 4
        disp[2, o] = DIRS[o]
        disp[3, o] = -DIRS[o]
    return nxt, disp


class AlignmentTests(unittest.TestCase):
    def _bank(self) -> Kinematics:
        kin = Kinematics()
        raw = np.arange(6, dtype=np.int64) + 100
        s = kin.add_scope(raw, ephemeral=False)
        nxt, disp = canonical_table()
        for e in range(4):
            kin.ego_slot(s, 1000 + e)
        kin.emp_next[s, :6] = nxt
        kin.emp_disp[s, :6] = disp
        kin.emp_n[s, :6] = 1
        self.assertTrue(kin.emp_complete(s))
        kin.write_canon(s)
        return kin

    def test_signatures_pair_inverses_and_conjugation(self) -> None:
        kin = self._bank()
        J = kin.c_J[0]
        self.assertEqual(J[0, 1, 1], 1.0)  # TR after TL is the identity
        self.assertEqual(J[2, 3, 1], 1.0)  # BWD after FWD is the identity
        self.assertEqual(J[0, 2, 0], 0.0)  # turning and moving do not commute
        self.assertEqual(J[1, 1, 2], 1.0)  # TR TR TL = TR (conjugation inside the rotation subgroup)
        sig = kin.c_sig[0]
        self.assertEqual(sig[0, 3], 1.0)  # turn: cycle order 4 (normalised by 4)
        self.assertEqual(sig[2, 1], 1.0)  # forward always translates

    def test_d4_gauge_breaking_within_four_probes_all_dev_seeds(self) -> None:
        """After each action has been executed once, <= 4 disagreement-driven probes complete the alignment."""
        cn, cd = canonical_table()
        for seed in DEV_SEEDS:
            for trial in range(8):
                rng = np.random.default_rng([seed, trial])
                g = D4[int(rng.integers(8))]
                act_perm = rng.permutation(6)  # raw action index -> canonical action
                ori0 = int(rng.integers(4))
                kin = self._bank()
                s = kin.add_scope(np.arange(6, dtype=np.int64) + 500, ephemeral=False)
                kin.start_alignment(s, 0)
                codes = rng.permutation(4) + 7000  # opaque ego hashes per true orientation
                ori = ori0
                seen_o = {ori0}

                def step(a: int, o: int) -> int:
                    c = int(act_perm[a])
                    e = kin.ego_slot(s, int(codes[o]))
                    o2 = int(cn[c, o])
                    e2 = kin.ego_slot(s, int(codes[o2]))
                    kin.observe(s, a, e, e2, g @ cd[c, o], use_align=True)
                    seen_o.add(o2)
                    return o2

                kin.ego_slot(s, int(codes[ori]))
                for a in range(6):  # signature pass: every action once
                    ori = step(a, ori)
                probes = 0
                for _ in range(20):
                    nxt, disp, known, nd = kin.model(s)
                    if known[:6].all():
                        break
                    e = kin.ego_slot(s, int(codes[ori]))
                    unk = np.flatnonzero(~known[:6, e])
                    if unk.size == 0:  # current ego resolved: turn toward an unresolved one
                        a = int(np.flatnonzero(act_perm == 1)[0])
                    else:
                        a = int(unk[int(np.argmax(nd[unk, e]))])
                    ori = step(a, ori)
                    probes += 1
                self.assertTrue(kin.aligned(s))
                self.assertTrue(kin.model(s)[2][:6].all(), f"seed {seed} trial {trial} not complete")
                self.assertLessEqual(probes, 4, f"seed {seed} trial {trial}: {probes} probes")
                # the surviving frames predict the true dynamics for every (action, observed orientation)
                nxt, disp, known, _ = kin.model(s)
                for o in sorted(seen_o):
                    e = kin.ego_slot(s, int(codes[o]))
                    for a in range(6):
                        c = int(act_perm[a])
                        self.assertTrue(np.array_equal(disp[a, e], g @ cd[c, o]))


class OverrideTests(unittest.TestCase):
    def test_single_contradiction_weight(self) -> None:
        t = OverrideTable()
        t.record_exact(3, 77, 12, 2, 40, 1, surprise=True, nonlocal_=True)
        i = t.find(t.k1(3, 77, 12, 2))
        self.assertAlmostEqual(t.w_prior(i), 0.5 * np.exp(-ALPHA), places=12)
        self.assertLess(t.w_prior(i), 0.10)

    def test_s3_single_surprise_decay_without_touching_canon_all_dev_seeds(self) -> None:
        for seed in DEV_SEEDS:
            sc = stage_schemas(seed)
            ag = K.make_agent("k1_relmatrix_full", seed)
            K.run_stage(ag, seed, "S1", sc)
            K.run_stage(ag, seed, "S2", sc)
            c_next, c_disp = ag.kin.c_next.copy(), ag.kin.c_disp.copy()
            for st in ("S3a", "S3b", "S3c"):
                r = K.run_stage(ag, seed, st, sc, range(0, 3))
                self.assertEqual(r["ep_solved"][1:], [1, 1], f"{st} seed {seed}")
            self.assertTrue(np.array_equal(c_next, ag.kin.c_next) and np.array_equal(c_disp, ag.kin.c_disp))
            live = ag.ovr.key != 0
            w = np.exp(-ALPHA * ag.ovr.S[live]) / (1.0 + ag.ovr.n[live])
            first = (ag.ovr.S[live] == 1) & (ag.ovr.n[live] == 1)
            self.assertTrue(first.any())
            self.assertTrue((w[first] < 0.10).all())
            # every S3 sub-world scope holds at least one level-1 or level-2 surprise entry
            for s in range(2, int(ag.kin.s_n[0])):
                m = live & (ag.ovr.meta[:, 1] == s) & (ag.ovr.S > 0)
                self.assertTrue(m.any(), f"scope {s} seed {seed}")


class PlannerTests(unittest.TestCase):
    def test_portal_shortcut_enters_values_all_dev_seeds(self) -> None:
        """After one discovery the full planner routes into the portal; without the sweep it cannot."""
        for seed in DEV_SEEDS:
            sc = stage_schemas(seed)
            out = {}
            for arm in ("k1_relmatrix_full", "no_backward_sweep_ablation"):
                ag = K.make_agent(arm, seed)
                for st in ("S1", "S2"):
                    K.run_stage(ag, seed, st, sc)
                out[arm] = K.run_stage(ag, seed, "S3b", sc, range(0, 4))
            f, n = out["k1_relmatrix_full"], out["no_backward_sweep_ablation"]
            self.assertEqual(f["ep_solved"][1:], [1, 1, 1])
            self.assertTrue(all(s <= o + 3 for s, o in zip(f["ep_steps"][1:], f["ep_optimal"][1:])))
            self.assertLess(sum(n["ep_solved"][1:]), 3)


class ContinualTests(unittest.TestCase):
    def test_precision_weighted_anchor(self) -> None:
        sc = Scorer(0, 761, 0)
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
        naive = Scorer(0, 761, 1)
        naive.F_acc = [np.full_like(x, 6.0) for x in naive.params()]
        naive.F_cnt[0] = 2
        naive.consolidate_scope()
        np.testing.assert_allclose(naive.F_tot[0], 3.0)
        np.testing.assert_allclose(naive.anchor[0], naive.params()[0])

    def test_frozen_weights_live_runtime_all_dev_seeds(self) -> None:
        for seed in DEV_SEEDS:
            sc = stage_schemas(seed)
            ag = K.make_agent("k1_relmatrix_full", seed)
            for st in ("S1", "S2", "S3a"):
                K.run_stage(ag, seed, st, sc)
            ag.set_frozen(True)
            before = [x.copy() for x in ag.scorer.params()]
            canon = ag.kin.c_next.copy()
            n_ovr, n_scope = int(ag.ovr.count[0]), int(ag.kin.s_n[0])
            r = K.run_stage(ag, seed, "S3b", sc, range(0, 2))  # unknown scope while frozen: ephemeral
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(before, ag.scorer.params())))
            self.assertTrue(np.array_equal(canon, ag.kin.c_next))
            self.assertEqual(int(ag.ovr.count[0]), n_ovr)
            self.assertEqual(int(ag.kin.s_n[0]), n_scope)
            self.assertGreater(r["counters"]["value_solves"] + r["counters"]["explore_solves"], 0)
            self.assertEqual(r["counters"]["optimizer_steps"], 0)


class AuditTests(unittest.TestCase):
    def test_language_independence(self) -> None:
        li = K.verify_language_independence()
        self.assertTrue(li["passed"], li["violations"][:5])
        self.assertEqual(li["n_violations"], 0)

    def test_pi04_midstream_equivalence(self) -> None:
        r = K.midstream_equivalence(761)
        self.assertEqual(r["max_abs_param_diff"], 0.0)
        self.assertTrue(r["state_sha_equal"] and r["episodes_equal"])
        self.assertLess(r["checkpoint_bytes"], 5 * 1024 * 1024)

    def test_p50_latency_all_dev_seeds(self) -> None:
        for seed in DEV_SEEDS:
            r = K.run_arm("k1_relmatrix_full", seed)
            for st, lat in r["_latencies_ms"].items():
                self.assertLessEqual(float(np.percentile(lat, 50)), 2.0, f"seed {seed} {st}")


if __name__ == "__main__":
    unittest.main()
