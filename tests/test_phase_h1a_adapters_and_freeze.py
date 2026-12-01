"""Unit tests verifying Phase H.1a Freeze Gate SHA-256 lock and <120-LOC AST adapter audits."""

from __future__ import annotations

import unittest

from experiments.phase_h1a_contract import ADAPTER_PATHS, FROZEN_CORE_SHA256, verify_freeze_and_adapters
from src.general_core import audit_adapter_file, compute_core_sha256


class TestPhaseH1aFreezeAndAdapters(unittest.TestCase):
    def test_frozen_core_sha256_locked(self) -> None:
        info = compute_core_sha256()
        self.assertEqual(info["core_sha256"], FROZEN_CORE_SHA256)

    def test_all_adapters_pass_loc_and_ast_audit(self) -> None:
        for p in ADAPTER_PATHS:
            res = audit_adapter_file(p, max_loc=120)
            self.assertTrue(res["passed"], f"Adapter {p} failed audit: {res}")
            self.assertLess(res["effective_loc"], 120)

    def test_verify_freeze_and_adapters_entrypoint(self) -> None:
        audit = verify_freeze_and_adapters()
        self.assertTrue(audit["core_freeze_verified"])
        self.assertEqual(len(audit["adapter_audits"]), 3)


if __name__ == "__main__":
    unittest.main()
