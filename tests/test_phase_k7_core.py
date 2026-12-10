"""Unit tests for src/phase_k7_core (language independence, unified MAP/EM consistency,
freeze/reset isolation, K701 persistence, and Stage 2 L1 gate on seed 832).
"""

from pathlib import Path
import unittest
import numpy as np

from experiments.phase_j_contract import verify_language_independence
from experiments import phase_k7_l1_eval as K7E
from experiments import phase_k7_l1_worlds as W
from src.phase_k7_core.interface import make_model, pack_feedback_batch
from src.phase_k7_core.model import C_MAX, K7LanguageModel

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k7_core"


class TestPhaseK7Core(unittest.TestCase):
    def test_static_language_independence_audit(self):
        audit = verify_language_independence(CORE_DIR)
        self.assertTrue(audit["passed"], msg=f"Violations: {audit.get('violations')}")

    def test_k701_checkpoint_roundtrip_and_size(self):
        m = make_model(np.array([1.0, 1.0, -1.0, 0.0, 1.0]))
        m.register_token(105)
        m.register_action(4_000_010)
        blob1 = m.export_k7()
        self.assertLess(len(blob1), 64 * 1024)
        m2 = K7LanguageModel()
        m2.restore_k7(blob1)
        blob2 = m2.export_k7()
        self.assertEqual(blob1, blob2)
        self.assertEqual(float(np.max(np.abs(m.lex_logp - m2.lex_logp))), 0.0)
        self.assertEqual(float(np.max(np.abs(m.k6_counter_params - m2.k6_counter_params))), 0.0)

    def test_reset_struct_leaves_lex_untouched(self):
        m = make_model(np.array([1.0, 1.0, -1.0, 0.0, 1.0]))
        m.lex_logp[0, 0] = -0.1
        m.struct_vc_dir[:] = np.array([-0.05, -3.0])
        m.struct_seq_dir[:] = np.array([-0.05, -3.0])
        lex_before = m.lex_logp.copy()
        m.reset_struct()
        self.assertEqual(float(np.max(np.abs(m.lex_logp - lex_before))), 0.0)
        self.assertAlmostEqual(float(np.exp(m.struct_vc_dir[0])), 0.5, places=12)
        self.assertAlmostEqual(float(np.exp(m.struct_seq_dir[0])), 0.5, places=12)

    def test_freeze_struct_and_existing_lex_for_synonym_update(self):
        run = W.K7Run(W.GATE_SEED)
        t1_worlds = W.build_t1_episodes(run)
        fbs = [W.execute_opaque_clauses(w, w.controller_goal()) for w in t1_worlds]
        tb, bb, nb, sm = pack_feedback_batch(fbs)

        m = make_model(np.array([1.0, 1.0, -1.0, 0.0, 1.0]))
        m.fit_em(tb, bb, nb, sm, n_iters=15)
        n_prev = int(m.flags[3])
        lex_prev = m.lex_logp[:n_prev].copy()
        vc_prev = m.struct_vc_dir.copy()
        seq_prev = m.struct_seq_dir.copy()

        # Freeze structure and existing lex; introduce a new synonym token 999 for L1_FWD
        m.flags[0] = 1  # freeze_struct
        m.flags[2] = 1  # freeze_existing_lex
        syn_tok = np.zeros((1, W.L_MAX), dtype=np.int64)
        syn_tok[0, 0] = 999
        syn_tok[0, 1] = run.lexicon[W.LEX_1]
        syn_blk = np.full((1, 2, 2), -1, dtype=np.int64)
        syn_blk[0, 0, 0] = run.l1_schema.act_ids[W.L1_FWD]
        syn_blk[0, 0, 1] = 1
        m.fit_em(syn_tok, syn_blk, np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), n_iters=5, skip_init=True)

        self.assertEqual(float(np.max(np.abs(m.lex_logp[:n_prev] - lex_prev))), 0.0)
        self.assertEqual(float(np.max(np.abs(m.struct_vc_dir - vc_prev))), 0.0)
        self.assertEqual(float(np.max(np.abs(m.struct_seq_dir - seq_prev))), 0.0)
        # Verify synonym decodes to L1_FWD with count 2 in an unseen combination [999, TOK_2]
        test_tok = np.zeros(W.L_MAX, dtype=np.int64)
        test_tok[0] = 999
        test_tok[1] = run.lexicon[W.LEX_2]
        dec = m.decode(test_tok)
        self.assertEqual(int(dec[0, 0]), run.l1_schema.act_ids[W.L1_FWD])
        self.assertEqual(int(dec[0, 1]), 2)

    def test_decoder_matches_exact_brute_force_map_of_unified_model(self):
        run = W.K7Run(W.GATE_SEED)
        t1_worlds = W.build_t1_episodes(run)
        fbs = [W.execute_opaque_clauses(w, w.controller_goal()) for w in t1_worlds]
        tb, bb, nb, sm = pack_feedback_batch(fbs)
        m = make_model(np.array([1.0, 1.0, -1.0, 0.0, 1.0]))
        m.fit_em(tb, bb, nb, sm, n_iters=15)

        n_acts = int(m.flags[4])
        # Check 2-clause utterance against brute-force over all (d_vc, d_seq, a0, n0, a1, n1)
        toks = run.encode_clauses_to_tokens(((W.L1_TL, 2), (W.L1_FWD, 1)))
        dec = m.decode(toks)
        ts = [m.lookup_token(int(t)) for t in toks[:5]]
        best_s = -1e30
        best_goal = None
        for d_vc in (0, 1):
            for d_seq in (0, 1):
                for a0 in range(n_acts):
                    for n0 in range(1, C_MAX + 1):
                        for a1 in range(n_acts):
                            for n1 in range(1, C_MAX + 1):
                                s = m.score_2(ts[0], ts[1], ts[2], ts[3], ts[4], a0, n0, a1, n1, d_vc, d_seq)
                                if s > best_s:
                                    best_s = s
                                    best_goal = np.array(
                                        [[m.action_ids[a0], n0], [m.action_ids[a1], n1]],
                                        dtype=np.int64,
                                    )
        self.assertTrue(np.array_equal(dec, best_goal))

    def test_gate_seed_832_passes_all_k7_1_gates(self):
        sci, _ = K7E.run_k7_l1_gate(W.GATE_SEED)
        self.assertTrue(sci["gates"]["G-K7-1a"])
        self.assertTrue(sci["gates"]["G-K7-1b"])
        self.assertTrue(sci["gates"]["G-K7-1c"])
        fb_eval = sci["arms"]["T1_feedback_curriculum"]["eval"]
        self.assertEqual(fb_eval["grounding"]["solve_rate"], 1.0)
        self.assertEqual(fb_eval["minimal_pairs"]["both_correct_rate"], 1.0)
        self.assertEqual(fb_eval["heldout_verb_count"]["solve_rate"], 1.0)
        self.assertEqual(fb_eval["cross_context_holdout"]["solve_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
