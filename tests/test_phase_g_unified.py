"""Unit & integration tests for Scope C — Single Retained `UnifiedPhaseGAgent` across L1, G1, and G2."""

from __future__ import annotations

import contextlib
import io
import itertools
import unittest

import numpy as np

from experiments import phase_g2_v2_envs as G2E
from experiments import phase_g_datasets as GD
from experiments import phase_g_unified_agent as UA
import src.senses as SN


class TestPhaseGUnifiedAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = SN.get("spacy-en-sm-syntax").load("cpu").model

    def test_general_axis_algebra_discovers_1d_2d_3d_4d_without_hardcoding(self) -> None:
        """Closed-form minimal-absorption-degree isomorphism discovers d=1,2,3,4 on permuted opaque IDs."""
        rng = np.random.default_rng(123)
        for dim in (1, 2, 3, 4):
            pts = list(itertools.product((-1, 0, 1), repeat=dim))
            perm = rng.permutation(len(pts))
            p2id = {pts[i]: int(perm[i]) for i in range(len(pts))}
            triples = [
                (p2id[a], p2id[b], p2id[tuple(int(np.sign(a[k] + b[k])) for k in range(dim))])
                for a in pts
                for b in pts
            ]
            alg = UA.GeneralAxisAlgebraCore()
            meta = alg.induce_from_compositions(triples, n_rels=len(pts))
            self.assertEqual(meta["dim"], dim)
            self.assertEqual(meta["unique_points"], len(pts))
            self.assertEqual(meta["fit_accuracy"], 1.0)

    def test_parseslate_entity_extraction_handles_names_and_single_letters(self) -> None:
        """Single ParseSlate extractor handles multi-letter names, 'A', and 3rd-person 'I' without length hacks."""
        for sent, want in (
            ("Dorothy went to the park with her brother Michael.", {"Dorothy", "Michael"}),
            ("A is at the bottom of F.", {"A", "F"}),
            ("I is placed in the left direction of X.", {"I", "X"}),
            ("Z presents right to X.", {"Z", "X"}),
        ):
            sl = self.reader.parse_one(sent)
            got = set(UA.ParseSlateRelationReader.extract_named_entities(sl))
            self.assertTrue(want.issubset(got), f"Expected {want} in {got} for {sent!r}")

    def test_single_retained_agent_zero_forgetting_and_under_5mb(self) -> None:
        """ONE retained UnifiedPhaseGAgent solves L1 (with consolidated DynamicViews3Core) -> CLUTRR ->
        StepGame -> BabyAI -> Official SymbolicAlchemy, retains 0.000 drift, and stays < 5 MB cumulatively."""
        agent = UA.UnifiedPhaseGAgent(self.reader, seed=77)

        # Stage 1: L1 + real DynamicViews3Core consolidation
        l1_0 = agent.train_stage_l1_childes()
        self.assertEqual(l1_0["l1_symbolic_acc"], 1.0)
        self.assertEqual(l1_0["l1_eq_diminutive_acc"], 1.0)
        self.assertGreaterEqual(l1_0["l1_views3_core_auc"], 0.95)

        # Stage 2: CLUTRR via ParseSlate + retained core.meta_rules
        cl_tr, _ = GD.load_clutrr_split("train", limit=800)
        cl_te, _ = GD.load_clutrr_split("test", limit=80)
        cl_tr_sl = self.reader.parse_batch([x.story for x in cl_tr])
        cl_te_sl = self.reader.parse_batch([x.story for x in cl_te])
        m_cl = agent.train_stage_clutrr(cl_tr, cl_tr_sl)
        e_cl_0 = agent.eval_stage_clutrr(cl_te, cl_te_sl)
        self.assertGreaterEqual(m_cl["induced_horn_rules"], 30)
        self.assertGreaterEqual(e_cl_0["graph_overall_acc"], 0.90)

        # Stage 3: StepGame via ParseSlate + universal GeneralAxisAlgebraCore
        sg1, _ = GD.load_stepgame_file("correct_clean", 1, "train", limit=1000)
        sg2, _ = GD.load_stepgame_file("correct_clean", 2, "train", limit=800)
        sg_te, _ = GD.load_stepgame_file("correct_clean", 4, "test", limit=30)
        sg1_sl = self.reader.parse_batch([" ".join(x.sentences) for x in sg1])
        sg2_flat = self.reader.parse_batch([s for x in sg2 for s in x.sentences])
        sg2_sl, idx = [], 0
        for x in sg2:
            sg2_sl.append(sg2_flat[idx : idx + len(x.sentences)])
            idx += len(x.sentences)
        m_sg = agent.train_stage_stepgame(sg1, sg1_sl, sg2, sg2_sl)
        te_flat = self.reader.parse_batch([s for x in sg_te for s in x.sentences])
        te_sl, idx = [], 0
        for x in sg_te:
            te_sl.append(te_flat[idx : idx + len(x.sentences)])
            idx += len(x.sentences)
        e_sg_0 = agent.eval_stage_stepgame(sg_te, te_sl)
        self.assertEqual(m_sg["dim"], 2)
        self.assertEqual(m_sg["unique_points"], 9)
        self.assertGreaterEqual(e_sg_0["overall_acc"], 0.85)

        # Stage 4: BabyAI via shared ParseSlate + shared Gate1SkillCompiler
        tr_ms, tr_sgs = [], []
        for lv in ("BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0"):
            env = G2E.make_babyai_env(lv)
            for i in range(30):
                with contextlib.redirect_stdout(io.StringIO()):
                    obs, _ = env.reset(seed=9500 + i)
                ap = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
                if len(ap.subgoals) == 1:
                    tr_ms.append(obs["mission"])
                    tr_sgs.append(ap.subgoals[0])
            env.close()
        m_bb = agent.train_stage_babyai(tr_ms, tr_sgs, ("BabyAI-GoToLocal-v0", "BabyAI-Open-v0", "BabyAI-UnlockLocal-v0"))
        self.assertGreaterEqual(m_bb["discovered_direct_transforms"], 1)
        self.assertGreaterEqual(m_bb["discovered_conditional_transforms"], 1)

        # Stage 5: Official SymbolicAlchemy via shared core.evoi + shared Gate1SkillCompiler
        alch_r = [agent.run_alchemy_episode(8800 + i) for i in range(4)]
        self.assertGreater(float(np.mean([r["reward"] for r in alch_r])), 150.0)

        # Stage 6: Zero-forgetting retention check on the EXACT SAME instance!
        l1_after = agent.eval_stage_l1_childes()
        e_cl_after = agent.eval_stage_clutrr(cl_te, cl_te_sl)
        e_sg_after = agent.eval_stage_stepgame(sg_te, te_sl)
        self.assertEqual(l1_after["l1_symbolic_acc"], l1_0["l1_symbolic_acc"])
        self.assertEqual(l1_after["l1_views3_core_auc"], l1_0["l1_views3_core_auc"])
        self.assertEqual(e_cl_after, e_cl_0)
        self.assertEqual(e_sg_after, e_sg_0)

        # Single cumulative < 5 MB plastic budget holding ALL retained tasks simultaneously
        bd = agent.cumulative_plastic_bytes_breakdown()
        self.assertLess(bd["cumulative_total_plastic_bytes"], 5_242_880)


if __name__ == "__main__":
    unittest.main()
