"""Unit tests for src/phase_k8_core (static language-independence audit, K801 persistence,
unbound k=2 proposal + retry advancement, bijective lemma renaming, and obs_acts invariance).
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k8_r1_worlds as W
from src.phase_k8_core.interface import make_core
from src.phase_k8_core.model import K8LanguageCore

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k8_core"


class TestPhaseK8Core(unittest.TestCase):
    def test_static_language_independence_audit(self) -> None:
        audit = verify_language_independence(CORE_DIR)
        self.assertTrue(audit["passed"], msg=f"Violations: {audit.get('violations')}")

    def test_k801_checkpoint_roundtrip_and_size(self) -> None:
        k8_run = W.K8Run(W.GATE_SEED)
        datasets = W.build_r1_datasets(k8_run)
        cal = W.build_calibration_transitions(k8_run)

        c_params = np.array([1.0, 1.0, -1.0, 0.0, 1.0], dtype=np.float64)
        core = make_core(c_params, seed=W.GATE_SEED)
        obs0 = W.WorldR1(k8_run, datasets["t1_k1"][0]).obs()
        core.register_actions_from_obs(obs0.acts)
        for tr in cal:
            core.observe_calibration_step(
                tr.local_code_pre, tr.opaque_action_id, tr.no_exec_code, tr.exec_code_post, tr.local_code_post
            )
        core.vocab_slot(105, create=True)

        blob1 = core.export_k8()
        self.assertEqual(blob1[:4], b"K801")
        self.assertLess(len(blob1), 32 * 1024)

        core2 = K8LanguageCore(seed=0)
        core2.restore_k8(blob1)
        blob2 = core2.export_k8()
        self.assertEqual(blob1, blob2)
        self.assertEqual(float(np.max(np.abs(core.pred_logp - core2.pred_logp))), 0.0)
        self.assertEqual(float(np.max(np.abs(core.k6_counter_params - core2.k6_counter_params))), 0.0)
        self.assertTrue(np.array_equal(core.cal_p_exec, core2.cal_p_exec))
        self.assertTrue(np.array_equal(core.cal_t_next, core2.cal_t_next))

    def test_unbound_k2_submits_concrete_proposal_and_advances_on_failed_retry(self) -> None:
        """Explicit gate-seed 843 test: starting with two completely unbound leaves on a k=2
        episode, the core must emit a concrete 2-clause proposal on attempt 0 and advance to
        distinct concrete proposals after failed terminal bits (solved == 0)."""
        k8_run = W.K8Run(W.GATE_SEED)
        datasets = W.build_r1_datasets(k8_run)
        spec_k2 = datasets["t1_k2"][0]
        obs0 = W.WorldR1(k8_run, spec_k2).obs()

        core = make_core(np.array([1.0, 1.0, -1.0, 0.0, 1.0]), seed=W.GATE_SEED)
        core.register_actions_from_obs(obs0.acts)
        nps = spec_k2.parse_slate

        tried = np.zeros((16, 4), dtype=np.int64)
        n_tried = 0
        seen_proposals: list[tuple[int, int, int, int]] = []

        for attempt in range(4):
            clauses, meta = core.propose_attempt(
                nps.mentions[0], nps.frames[0], nps.discourse_edges[0], int(nps.root_node_id[0]), tried, n_tried
            )
            # Must be a concrete 2-clause proposal with valid action IDs and counts in 1..3
            self.assertEqual(clauses.shape, (2, 2), f"attempt {attempt} did not emit 2 clauses")
            self.assertEqual(int(meta[0]), 2)
            self.assertTrue(all(int(clauses[i, 1]) in (1, 2, 3) for i in range(2)))
            flat = (int(clauses[0, 0]), int(clauses[0, 1]), int(clauses[1, 0]), int(clauses[1, 1]))
            self.assertNotIn(flat, seen_proposals, f"attempt {attempt} repeated a failed proposal!")
            seen_proposals.append(flat)

            # Record failed terminal bit (solved == 0) and advance search
            tried[n_tried] = list(flat)
            n_tried += 1
            core.observe_outcome(meta, solved=0)

        self.assertEqual(len(set(seen_proposals)), 4)

    def test_bijective_lemma_renaming_invariance(self) -> None:
        k8_run = W.K8Run(W.GATE_SEED)
        datasets = W.build_r1_datasets(k8_run)
        core = make_core(np.array([1.0, 1.0, -1.0, 0.0, 1.0]), seed=W.GATE_SEED)
        obs0 = W.WorldR1(k8_run, datasets["t1_k1"][0]).obs()
        core.register_actions_from_obs(obs0.acts)

        # Populate deterministic non-uniform bindings for all R1 lexicon lemmas
        for a in W.MOTION_ACTIONS:
            v = core.vocab_slot(int(k8_run.lexicon[W.ACTION_TO_LEX[a]]), create=True)
            a_slot = core.action_slot(k8_run.schema.act_ids[a])
            core.pred_logp[v, a_slot] += 8.0
            core._renorm_pred(v)
        for n in (1, 2, 3):
            v = core.vocab_slot(int(k8_run.lexicon[W.COUNT_TO_LEX[n]]), create=True)
            core.num_logp[v, n - 1] += 8.0
            core._renorm_num(v)
        for d in (W.SEQ_FWD, W.SEQ_REV):
            v = core.vocab_slot(int(k8_run.lexicon[W.CONN_TO_LEX[d]]), create=True)
            core.conn_logp[v, d] += 8.0
            core._renorm_conn(v)

        # Apply an arbitrary bijection old_ids -> new_ids to both core and inputs
        old_ids = k8_run.lexicon.copy()
        new_ids = (500 + np.arange(old_ids.size, dtype=np.int64))
        core_perm = K8LanguageCore(seed=W.GATE_SEED)
        core_perm.restore_k8(core.export_k8())
        core_perm.permute_vocab_ids(old_ids, new_ids)

        lut = {int(o): int(n) for o, n in zip(old_ids, new_ids)}
        for sp in datasets["r1_length_and_shape_extrap"][:12]:
            nps = sp.parse_slate
            c_orig = core.decode_slot(nps.mentions[0], nps.frames[0], nps.discourse_edges[0], int(nps.root_node_id[0]))
            m_p = nps.mentions[0].copy()
            f_p = nps.frames[0].copy()
            e_p = nps.discourse_edges[0].copy()
            for r in m_p:
                if int(r[3]) in lut:
                    r[3] = lut[int(r[3])]
            for r in f_p:
                if int(r[1]) in lut:
                    r[1] = lut[int(r[1])]
            for r in e_p:
                if int(r[3]) in lut:
                    r[3] = lut[int(r[3])]
            c_perm = core_perm.decode_slot(m_p, f_p, e_p, int(nps.root_node_id[0]))
            self.assertTrue(np.array_equal(c_orig, c_perm))


if __name__ == "__main__":
    unittest.main()
