"""Unit tests for Phase K.8 Milestone 1 — Numeric ParseSlate validator & World R1 invariants."""

from __future__ import annotations

import unittest

import numpy as np

from experiments import k8_numeric_parseslate as NPS
from experiments import phase_k8_r1_baselines as B
from experiments import phase_k8_r1_worlds as W


class TestNumericParseSlateValidator(unittest.TestCase):
    def _valid_single_leaf(self) -> NPS.NumericParseSlate:
        m = np.zeros((NPS.K_ALT, NPS.M_MAX, 6), dtype=np.int64)
        f = np.zeros((NPS.K_ALT, NPS.F_MAX, 7), dtype=np.int64)
        e = np.zeros((NPS.K_ALT, NPS.E_MAX, 4), dtype=np.int64)
        r = np.zeros((NPS.K_ALT,), dtype=np.int64)
        v = np.zeros((NPS.K_ALT,), dtype=np.uint8)
        m[0, 0] = [1, 0, 0, 21, 1, 0]
        f[0, 0] = [7, 11, 0, 1, 0, 0, 1]
        r[0] = 7
        v[0] = 1
        return NPS.NumericParseSlate(m, f, e, r, v, 0.5, NPS.STATUS_OK)

    def test_valid_tree_passes(self) -> None:
        self.assertEqual(NPS.validate_numeric_parseslate(self._valid_single_leaf()), [])

    def test_rejects_self_reference(self) -> None:
        nps = self._valid_single_leaf()
        nps.discourse_edges[0, 0] = [9, 9, 7, 31]
        nps.root_node_id[0] = 9
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("self-reference" in e for e in errs), errs)

    def test_rejects_duplicate_child(self) -> None:
        nps = self._valid_single_leaf()
        nps.discourse_edges[0, 0] = [9, 7, 7, 31]
        nps.root_node_id[0] = 9
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("duplicate child" in e for e in errs), errs)

    def test_rejects_unreachable_frame(self) -> None:
        nps = self._valid_single_leaf()
        nps.frames[0, 1] = [8, 12, 0, 1, 0, 0, 1]  # extra populated frame never reached from root 7
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("unreachable" in e for e in errs), errs)

    def test_rejects_cycle(self) -> None:
        nps = self._valid_single_leaf()
        nps.frames[0, 1] = [8, 12, 0, 1, 0, 0, 1]
        nps.discourse_edges[0, 0] = [9, 10, 7, 31]
        nps.discourse_edges[0, 1] = [10, 9, 8, 32]
        nps.root_node_id[0] = 9
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("more than once" in e for e in errs), errs)

    def test_rejects_nonzero_invalid_slot(self) -> None:
        nps = self._valid_single_leaf()
        nps.frames[1, 0, 0] = 5  # alt_valid[1] == 0
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("marked invalid" in e for e in errs), errs)

    def test_rejects_nonzero_padded_row(self) -> None:
        nps = self._valid_single_leaf()
        nps.frames[0, 5, 1] = 99  # row 5 has frame_id == 0
        errs = NPS.validate_numeric_parseslate(nps)
        self.assertTrue(any("padded frame row" in e for e in errs), errs)


class TestWorldR1Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k8_run = W.K8Run(W.GATE_SEED)
        cls.datasets = W.build_r1_datasets(cls.k8_run)
        cls.cal = W.build_calibration_transitions(cls.k8_run)
        cls.p_exec, cls.t_next = W.fit_kinematic_table(cls.cal)

    def test_exact_stratum_counts_and_validation(self) -> None:
        self.assertEqual(len(self.datasets["t1_k1"]), 24)
        self.assertEqual(len(self.datasets["t1_k2"]), 24)
        self.assertEqual(len(self.datasets["r1_grounding"]), 24)
        self.assertEqual(len(self.datasets["r1_numeral_transfer"]), 9)
        self.assertEqual(len(self.datasets["r1_length_and_shape_extrap"]), 48)
        self.assertEqual(len(self.datasets["r1_nested_precedence_pairs"]), 32)
        self.assertEqual(len(self.datasets["r1_parse_ambiguity"]), 32)
        for name, specs in self.datasets.items():
            for sp in specs:
                self.assertEqual(NPS.validate_numeric_parseslate(sp.parse_slate), [], name)
                gold_tree = sp.tree_alt0 if sp.gold_alt == 0 else sp.tree_alt1
                assert gold_tree is not None
                self.assertTrue(
                    W.is_sequence_feasible(
                        W.tree_target_events(gold_tree), sp.start_x, sp.start_y, sp.start_ori, sp.extra_walls
                    ),
                    f"Infeasible fixture in {name} ep {sp.episode_key}",
                )

    def test_numeral_3_strictly_excluded_from_non_fwd_training_leaves(self) -> None:
        for sp in self.datasets["t1_k1"] + self.datasets["t1_k2"]:
            for lf in W.tree_leaves(sp.tree_alt0):
                if lf.count == 3:
                    self.assertEqual(lf.action, W.L1_FWD, f"Forbidden (act={lf.action}, 3) in {sp.stratum}")

    def test_t1_k2_connective_identifiability(self) -> None:
        for sp in self.datasets["t1_k2"]:
            self.assertIsInstance(sp.tree_alt0, W.BranchNode)
            assert isinstance(sp.tree_alt0, W.BranchNode)
            alt_dir = 1 - sp.tree_alt0.direction
            flipped = W.BranchNode(sp.tree_alt0.left, sp.tree_alt0.right, alt_dir)
            ev_true = W.tree_target_events(sp.tree_alt0)
            ev_flip = W.tree_target_events(flipped)
            self.assertNotEqual(ev_true, ev_flip)
            self.assertTrue(W.is_sequence_feasible(ev_true, sp.start_x, sp.start_y, sp.start_ori, sp.extra_walls))
            self.assertTrue(W.is_sequence_feasible(ev_flip, sp.start_x, sp.start_y, sp.start_ori, sp.extra_walls))

    def test_nested_pair_invariant_and_pair_shared_permutation(self) -> None:
        by_pair: dict[int, list[W.R1EpisodeSpec]] = {}
        for sp in self.datasets["r1_nested_precedence_pairs"]:
            by_pair.setdefault(sp.pair_id, []).append(sp)
        self.assertEqual(len(by_pair), 16)
        for pid, pair in by_pair.items():
            self.assertEqual(len(pair), 2)
            m0, m1 = pair
            self.assertEqual((m0.start_x, m0.start_y, m0.start_ori, m0.extra_walls),
                             (m1.start_x, m1.start_y, m1.start_ori, m1.extra_walls))
            self.assertTrue(np.array_equal(m0.parse_slate.mentions, m1.parse_slate.mentions), pid)
            self.assertTrue(np.array_equal(m0.parse_slate.frames, m1.parse_slate.frames), pid)
            ev0 = W.tree_target_events(m0.tree_alt0)
            ev1 = W.tree_target_events(m1.tree_alt0)
            self.assertNotEqual(ev0, ev1)
            self.assertTrue(W.is_sequence_feasible(ev0, m0.start_x, m0.start_y, m0.start_ori, m0.extra_walls))
            self.assertTrue(W.is_sequence_feasible(ev1, m1.start_x, m1.start_y, m1.start_ori, m1.extra_walls))

    def test_ambiguity_pair_invariant_and_calibration_coverage(self) -> None:
        by_pair: dict[int, list[W.R1EpisodeSpec]] = {}
        gold_alt_counts = [0, 0]
        for sp in self.datasets["r1_parse_ambiguity"]:
            by_pair.setdefault(sp.pair_id, []).append(sp)
            gold_alt_counts[sp.gold_alt] += 1
        self.assertEqual(len(by_pair), 16)
        self.assertEqual(gold_alt_counts, [16, 16])

        gold_pred = {int(self.k8_run.lexicon[W.ACTION_TO_LEX[a]]): self.k8_run.schema.act_ids[a] for a in W.MOTION_ACTIONS}
        gold_num = {int(self.k8_run.lexicon[W.COUNT_TO_LEX[n]]): n for n in (1, 2, 3)}
        gold_conn = {int(self.k8_run.lexicon[W.CONN_TO_LEX[d]]): d for d in (W.SEQ_FWD, W.SEQ_REV)}

        for pid, pair in by_pair.items():
            w0, w1 = pair
            # Byte-identical candidate arrays across W_0 and W_1
            self.assertTrue(np.array_equal(w0.parse_slate.mentions, w1.parse_slate.mentions))
            self.assertTrue(np.array_equal(w0.parse_slate.frames, w1.parse_slate.frames))
            self.assertTrue(np.array_equal(w0.parse_slate.discourse_edges, w1.parse_slate.discourse_edges))
            self.assertTrue(np.array_equal(w0.parse_slate.alt_valid, np.array([1, 1], dtype=np.uint8)))
            # Identical lexical leaves in alt 0 and alt 1
            self.assertTrue(np.array_equal(w0.parse_slate.mentions[0], w0.parse_slate.mentions[1]))
            self.assertTrue(np.array_equal(w0.parse_slate.frames[0], w0.parse_slate.frames[1]))
            # Flipped feasible index
            self.assertEqual({w0.gold_alt, w1.gold_alt}, {0, 1})

            # Frozen calibration coverage assertion for EVERY (local_code, act_id) queried by either candidate
            for sp in (w0, w1):
                world = W.WorldR1(self.k8_run, sp)
                obs0 = world.obs()
                # Reset obs_disc[0, 2] supplies no_exec_code
                self.assertEqual(int(obs0.disc[0, 2]), self.k8_run.schema.exec_codes[0])
                local0 = int(obs0.disc[1, 2])
                for k in (0, 1):
                    clauses = B.traverse_parseslate_slot(sp.parse_slate, k, gold_pred, gold_num, gold_conn)
                    assert clauses is not None
                    cur = local0
                    for act_id, cnt in clauses:
                        for _ in range(cnt):
                            self.assertIn((cur, act_id), self.p_exec, f"Missing cal entry for pair {pid} alt {k}")
                            if self.p_exec[(cur, act_id)] == 0:
                                break
                            nxt = self.t_next[(cur, act_id)]
                            if nxt == cur:
                                break
                            cur = nxt
                        break

    def test_obs_acts_shuffled_and_row_order_invariant(self) -> None:
        sp = self.datasets["r1_grounding"][0]
        w_default = W.WorldR1(self.k8_run, sp)
        w_rev = W.WorldR1(self.k8_run, sp, override_act_row_perm=tuple(reversed(self.k8_run.schema.act_row_perm)))
        obs_d = w_default.obs()
        obs_r = w_rev.obs()
        self.assertFalse(np.array_equal(obs_d.acts[:, 0], obs_r.acts[:, 0]))
        self.assertEqual(set(obs_d.acts[:, 0].tolist()), set(obs_r.acts[:, 0].tolist()))
        self.assertEqual(
            int(obs_d.acts[obs_d.acts[:, 2] == 1, 0][0]),
            int(obs_r.acts[obs_r.acts[:, 2] == 1, 0][0]),
        )


if __name__ == "__main__":
    unittest.main()
