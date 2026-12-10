"""Unit tests for Phase K.7 Milestone 2 core gates (G-K7-2, G-K7-3a, G-K7-3b) and static audit."""

from pathlib import Path
import unittest

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k7_l1_worlds as L1W
from experiments import phase_k7_m2_eval as M2E

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k7_core"


class TestPhaseK7M2Core(unittest.TestCase):
    def test_static_language_independence_audit_after_l2_extension(self):
        audit = verify_language_independence(CORE_DIR)
        self.assertTrue(audit["passed"], msg=f"Violations: {audit.get('violations')}")

    def test_milestone2_gates_pass_on_seed_832(self):
        sci, _ = M2E.run_k7_m2_gate(L1W.GATE_SEED)
        self.assertTrue(sci["static_audit"]["passed"])
        self.assertTrue(sci["gates"]["G-K7-2"], msg=f"L2 failed: {sci['l2']}")
        self.assertTrue(sci["gates"]["G-K7-3a"], msg=f"L3a failed: {sci['l3a']}")
        self.assertTrue(sci["gates"]["G-K7-3b"], msg=f"L3b failed: {sci['l3b']}")


if __name__ == "__main__":
    unittest.main()
