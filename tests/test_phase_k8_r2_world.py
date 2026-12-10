"""Unit tests for Phase K.8 Milestone 2 — World R2, E1-E4 identifiability,
identical-final-state chained scorer, spatial/negation pair invariance,
pinned K.5/R1 artifacts, and static language-independence audit.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k8_r1_worlds as R1W
from experiments import phase_k8_r2_worlds as R2W
from src.phase_k8_core.event_encoder import HYP_RELEASED_AND_RECIP, RawTraceEventEncoder
from src.phase_k8_core.r2_core import K8R2Core

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "src" / "phase_k8_core"
K5_ARTIFACT = ROOT / "runs/phase_k8/artifacts/k5_seed791_calibrated.bin"
R1_ARTIFACT = ROOT / "runs/phase_k8/artifacts/r1_seed843_ordered.k801"
EXPECTED_K5_SHA = "5e30e3a6683415cb20bc79a7c99bfa496375a9c640857247e096a54c2ed485f1"
EXPECTED_R1_SHA = "aa9c9ced497f88563c897838b1c75f0323b21897b9fed0aab05be90184608d9a"


class TestPhaseK8R2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r2_run = R2W.K8R2Run(R1W.GATE_SEED)
        cls.datasets = R2W.build_r2_datasets(cls.r2_run, reader=None)
        cls.k6_params, _ = K7E.prepare_frozen_k6_counter(K7E.K6_PREP_SEED)

    def test_static_language_independence_audit_full_k8_core(self) -> None:
        audit = verify_language_independence(CORE_DIR)
        self.assertTrue(audit["passed"], msg=f"Violations: {audit.get('violations')}")

    def test_pinned_k5_and_r1_artifacts_and_r2_k801_roundtrip(self) -> None:
        self.assertEqual(hashlib.sha256(K5_ARTIFACT.read_bytes()).hexdigest(), EXPECTED_K5_SHA)
        r1_blob = R1_ARTIFACT.read_bytes()
        self.assertEqual(hashlib.sha256(r1_blob).hexdigest(), EXPECTED_R1_SHA)

        core = K8R2Core(seed=R1W.GATE_SEED)
        core.load_from_r1_k801(r1_blob)
        # Verify R1 numeral & connective IDs are preserved in R2's vocab
        for slot in (R1W.LEX_1, R1W.LEX_2, R1W.LEX_3, R1W.LEX_THEN, R1W.LEX_AFTER):
            lid = int(self.r2_run.lexicon[slot])
            self.assertGreaterEqual(core.vocab_slot(lid, create=False), 0, f"Missing R1 slot {slot}")

        blob1 = core.export_k8()
        self.assertLess(len(blob1), 32 * 1024)
        core2 = K8R2Core(seed=0)
        core2.restore_k8(blob1)
        self.assertEqual(blob1, core2.export_k8())

    def test_e1_e4_identifiability_refutes_h1_h2_h3_and_selects_h4(self) -> None:
        traces = self.datasets["e1_e4_cal"]
        self.assertEqual([t.solved for t in traces], [1, 0, 0, 0])
        self.assertEqual([t.physical_deposits for t in traces], [2, 1, 1, 1])
        # Verify empty-hand encoding is strictly NaN at t=0 and t=T
        for tr in traces:
            self.assertTrue(np.isnan(tr.obs_seq[0].carried_load))
            self.assertTrue(np.isnan(tr.obs_seq[-1].carried_load))

        loads = [np.array([o.carried_load for o in tr.obs_seq], dtype=np.float64) for tr in traces]
        discs = [np.stack([o.disc for o in tr.obs_seq], axis=0) for tr in traces]
        acts = [np.array(tr.act_seq, dtype=np.int64) for tr in traces]
        targets = [tr.target_count for tr in traces]
        solved = [tr.solved for tr in traces]
        drop_act_id = self.r2_run.schema.base_act_ids[2]
        away_code = int(traces[0].obs_seq[0].disc[1, 2])

        enc = RawTraceEventEncoder()
        selected = enc.fit_from_traces(self.k6_params, loads, discs, acts, targets, solved, drop_act_id, away_code)
        self.assertEqual(selected, HYP_RELEASED_AND_RECIP)
        self.assertEqual(enc.hyp_refuted.tolist(), [1, 1, 1, 0])

    def test_identical_final_state_chained_accepted_vs_rejected(self) -> None:
        """Two legal traces finishing with identical held object (NaN), object placements,
        and deposit count (1), differing only in clause-completion order."""
        gen = R2W.r2_rng(R1W.GATE_SEED, 777)
        tree = R2W.R2BranchSpec(
            R2W.R2ClauseSpec(R2W.VERB_PICK, 1, 0, 1),  # pick light ball
            R2W.R2ClauseSpec(R2W.VERB_PUT, 0, 1, 1),   # put 1 heavy key
            R1W.SEQ_FWD,
        )
        roles = (R2W.ROLE_LIGHT_BALL, R2W.ROLE_HEAVY_KEY, R2W.ROLE_LIGHT_KEY)
        objs = self.r2_run.sample_objects(roles, gen)
        nps = self.r2_run.encode_r2_tree(tree, gen)
        eids = (5_000_010, 5_000_011, 5_000_012)
        pids = (4_000_100, 4_000_101, 4_000_102)
        perm = tuple(range(9))
        spec = R2W.R2EpisodeSpec(9999, "chain_test", tree, objs, (), nps, eids, pids, perm)
        a_mrec, a_mflr, a_drop, _, a_commit, a_done = self.r2_run.schema.base_act_ids

        # Accepted order: pick ball -> commit -> floor drop -> pick heavy key -> deposit -> done
        w_ok = R2W.WorldR2(self.r2_run, spec)
        for a in (pids[0], a_commit, a_mflr, a_drop, pids[1], a_mrec, a_drop, a_done):
            w_ok.step(a)

        # Rejected order: pick heavy key -> deposit -> move floor -> pick ball -> commit -> floor drop -> done
        w_bad = R2W.WorldR2(self.r2_run, spec)
        for a in (pids[1], a_mrec, a_drop, a_mflr, pids[0], a_commit, a_drop, a_done):
            w_bad.step(a)

        # Identical final state: held=NaN, same present mask, same physical_deposits=1
        self.assertEqual(w_ok.held_idx, w_bad.held_idx)
        self.assertEqual(w_ok.present, w_bad.present)
        self.assertEqual(w_ok.physical_deposits, w_bad.physical_deposits)
        self.assertEqual(w_ok.physical_deposits, 1)
        # Disjoint scorer outcomes
        self.assertTrue(w_ok.solved)
        self.assertFalse(w_bad.solved)

    def test_spatial_language_and_negation_pair_masked_byte_identity(self) -> None:
        # Spatial language pairs: masking prep_lemma_id, prep_arg_mention, and landmark mention gives identical inputs
        for i in range(0, len(self.datasets["r2_spatial_language_pairs"]), 2):
            m0, m1 = self.datasets["r2_spatial_language_pairs"][i], self.datasets["r2_spatial_language_pairs"][i + 1]
            self.assertEqual(m0.adj_pairs, m1.adj_pairs)
            self.assertEqual(m0.entity_ids, m1.entity_ids)
            f0 = m0.parse_slate.frames.copy()
            f1 = m1.parse_slate.frames.copy()
            f0[:, :, 4:6] = 0
            f1[:, :, 4:6] = 0
            self.assertTrue(np.array_equal(f0, f1))
            # First mention (target) is identical across members
            self.assertTrue(np.array_equal(m0.parse_slate.mentions[:, 0], m1.parse_slate.mentions[:, 0]))

        # Negation pairs: masking polarity_flag gives identical inputs
        for i in range(0, len(self.datasets["r2_negation_pairs"]), 2):
            m0, m1 = self.datasets["r2_negation_pairs"][i], self.datasets["r2_negation_pairs"][i + 1]
            self.assertEqual(m0.entity_ids, m1.entity_ids)
            f0 = m0.parse_slate.frames.copy()
            f1 = m1.parse_slate.frames.copy()
            f0[:, :, 6] = 1
            f1[:, :, 6] = 1
            men0 = m0.parse_slate.mentions.copy()
            men1 = m1.parse_slate.mentions.copy()
            men0[:, :, 4] = 1
            men1[:, :, 4] = 1
            self.assertTrue(np.array_equal(f0, f1))
            self.assertTrue(np.array_equal(men0, men1))


if __name__ == "__main__":
    unittest.main()
