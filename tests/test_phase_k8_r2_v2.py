"""Unit tests for Phase K.8 R2 v2 (Option 1.3A opaque actuator calibration,
prospective 64-episode holdout invariants, and live vs. replay K.6 agreement).
"""

from __future__ import annotations

import unittest

from experiments import phase_k8_r1_worlds as R1W
from experiments import phase_k8_r2_v2_eval as R2V2
from experiments import phase_k8_r2_worlds as R2W


class TestPhaseK8R2V2(unittest.TestCase):
    def test_opaque_actuator_calibration_option_1_3A(self) -> None:
        run = R2W.K8R2Run(R1W.GATE_SEED)
        cal_map, info = R2V2.calibrate_opaque_actuators(run)
        self.assertTrue(info["witness_within_budget"], info)
        self.assertEqual(info["commit_confirmation_executions"], 2)
        self.assertEqual(info["commit_confirmation_solved"], [1, 0])
        self.assertTrue(info["commit_confirmed"])
        self.assertTrue(info["matches_ground_truth_5_of_5"])
        self.assertEqual(cal_map, run.schema.base_act_ids)

    def test_prospective_holdout_64_counts(self) -> None:
        run = R2W.K8R2Run(R1W.GATE_SEED)
        pro = R2V2.build_prospective_holdout(run)
        self.assertEqual(len(pro["r2_object_grounding"]), 16)
        self.assertEqual(len(pro["r2_deposit_counting"]), 16)
        self.assertEqual(len(pro["r2_negation_pairs"]), 8)
        self.assertEqual(len(pro["r2_spatial_room_pairs"]), 8)
        self.assertEqual(len(pro["r2_spatial_language_pairs"]), 8)
        self.assertEqual(len(pro["r2_chained_commands"]), 8)
        self.assertEqual(sum(len(v) for v in pro.values()), 64)


if __name__ == "__main__":
    unittest.main()
