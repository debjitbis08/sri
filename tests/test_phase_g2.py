"""Unit tests for Phase G Step G.2 (BabyAI rule-free grounding + STN + IDA*-TT + EVOI + Official Alchemy)."""

from __future__ import annotations

import unittest

import numpy as np

import experiments.phase_g2_core as G2
import experiments.phase_g2_envs as G2E
import src.senses as SN


class TestPhaseG2Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = SN.get("spacy-en-sm-syntax")
        cls.encoder = cls.spec.load("cpu")
        cls.reader = cls.encoder.model
        cls.nlp = cls.reader.nlp

    def test_babyai_stn_temporal_ordering_and_nonce_grounding(self) -> None:
        """BabyAIParseSlateGrounder learns strictly from single-clause exposure, generalizes to
        multi-clause `AfterInstr` via `PE.STNLoopClosureSlate`, and is invariant to bijective nonces."""
        # Collect small single-clause grounding exposure across 4 BabyAI levels
        train_missions: list[str] = []
        train_sgs: list[G2E.SubGoalSpec] = []
        for lv in ("BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0", "BabyAI-Open-v0", "BabyAI-PutNextLocal-v0"):
            env = G2E.make_babyai_env(lv)
            for s in range(100, 145):
                obs, _ = env.reset(seed=s)
                ast_p = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
                if len(ast_p.subgoals) == 1:
                    train_missions.append(obs["mission"])
                    train_sgs.append(ast_p.subgoals[0])
            env.close()

        # Fit English grounder
        g_en = G2.BabyAIParseSlateGrounder()
        g_en.fit_single_clauses(train_missions, train_sgs, self.nlp, np.random.default_rng(7))
        self.assertLess(g_en.persistent_bytes(), 65536)

        # Verify zero-shot multi-clause `AfterInstr` STN ordering ("open the red door after you pick up the blue key")
        m_after = "open the red door after you pick up the blue key"
        plan_stn, stn_ok = g_en.ground_mission(m_after, self.nlp, use_stn=True)
        plan_no_stn, _ = g_en.ground_mission(m_after, self.nlp, use_stn=False)
        self.assertTrue(stn_ok)
        self.assertEqual(len(plan_stn.subgoals), 2)
        # STN puts PICKUP(blue key) BEFORE OPEN(red door); no-STN reverses them!
        self.assertEqual(plan_stn.subgoals[0].action_id, G2E.ACT_PICKUP)
        self.assertEqual(plan_stn.subgoals[1].action_id, G2E.ACT_OPEN)
        self.assertEqual(plan_no_stn.subgoals[0].action_id, G2E.ACT_OPEN)

        # Bijective nonce-vocabulary audit: replace ALL colors/kinds/verbs with unseen nonces!
        nmap = G2E.make_babyai_nonce_map(np.random.default_rng(19))
        train_nonce = [G2E.apply_babyai_nonce_mission(m, nmap) for m in train_missions]
        g_nonce = G2.BabyAIParseSlateGrounder()
        g_nonce.fit_single_clauses(train_nonce, train_sgs, self.nlp, np.random.default_rng(7))

        m_after_nonce = G2E.apply_babyai_nonce_mission(m_after, nmap)
        self.assertNotIn("red", m_after_nonce.lower())
        self.assertNotIn("door", m_after_nonce.lower())
        self.assertNotIn("key", m_after_nonce.lower())
        plan_nonce, stn_ok_n = g_nonce.ground_mission(m_after_nonce, self.nlp, use_stn=True)
        self.assertTrue(stn_ok_n)
        self.assertEqual(plan_nonce.subgoals, plan_stn.subgoals)

    def test_babyai_egocentric_planner_solves_unlock_and_putnext(self) -> None:
        """Strictly egocentric IDA*-TT planner + Gate 1 macros solves multi-room Unlock & PutNextLocal."""
        planner = G2.BabyAIIterativePlannerAgent(use_macros=True)
        for lv in ("BabyAI-GoToLocal-v0", "BabyAI-PutNextLocal-v0", "BabyAI-Unlock-v0"):
            env = G2E.make_babyai_env(lv)
            obs, _ = env.reset(seed=520)
            ast_plan = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
            res = planner.solve_episode(env, obs, ast_plan)
            env.close()
            self.assertTrue(res.solved, f"Failed to solve {lv} seed=520 (steps={res.steps})")
            self.assertGreater(res.macro_calls, 0)

    def test_babyai_evoi_clarifying_questions(self) -> None:
        """PC.EVOIController + LanguageRealizerV1 EVOI_CHOICE resolves ambiguous live BabyAI rooms."""
        res = G2.run_babyai_evoi_ambiguity_suite(self.reader, np.random.default_rng(520), n_episodes=6)
        self.assertEqual(res["n_ambiguous_episodes"], 6)
        self.assertEqual(res["evoi_ask_rate"], 1.0)
        self.assertEqual(res["evoi_choice_round_trip_acc"], 1.0)
        self.assertEqual(res["evoi_choice_corruption_reject_rate"], 1.0)
        self.assertEqual(res["evoi_solved_rate"], 1.0)

    def test_official_dm_alchemy_causal_discovery_and_baselines(self) -> None:
        """Rule-free AlchemyCausalAgent discovers latent chemistry online and strongly beats baselines."""
        agent = G2.AlchemyCausalAgent(use_evoi=True, use_gate1_macros=True)
        passive = G2.AlchemyCausalAgent(use_evoi=False, use_gate1_macros=True)
        or_tot, ag_tot, pa_tot, gr_tot, rd_tot = 0, 0, 0, 0, 0
        rng = np.random.default_rng(520)
        for i in range(15):
            ep = G2E.OfficialAlchemyEpisode(7000 + i)
            or_tot += G2.eval_alchemy_oracle(ep)
            r_ag = agent.run_episode(ep)
            ag_tot += r_ag["reward"]
            pa_tot += passive.run_episode(ep)["reward"]
            gr_tot += G2.eval_alchemy_greedy_1step(ep)
            rd_tot += G2.eval_alchemy_random(ep, rng)
            self.assertLess(r_ag["plastic_bytes"], 8192)

        self.assertGreater(ag_tot / max(1, or_tot), 0.70)
        self.assertGreater(ag_tot, pa_tot * 2.0)
        self.assertGreater(ag_tot, gr_tot * 1.5)
        self.assertGreater(ag_tot, rd_tot * 2.0)


if __name__ == "__main__":
    unittest.main()
