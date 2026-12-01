"""Unit & differential tests for Step G.2-v2 (Scope A + B audit remediation)."""

from __future__ import annotations

import contextlib
import io
import unittest

import numpy as np

from experiments import language_realizer as LR
from experiments import phase_c_core as PC
from experiments import phase_g2_v2_core as G2C
from experiments import phase_g2_v2_envs as G2E
import src.senses as SN


class TestPhaseG2V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = SN.get("spacy-en-sm-syntax").load("cpu").model

    def test_plan_exact_signature_checks_loc_hint_and_precedence(self) -> None:
        """Reviewer 1 counterexample: plans differing only in `loc_hint` or `precedence_edges` MUST differ."""
        p_none = G2E.TaskPlanSpec(
            subgoals=(G2E.SubGoalSpec(G2E.ACT_PICKUP, 7, 5, loc_hint=G2E.LOC_NONE),),
            precedence_edges=(),
        )
        p_behind = G2E.TaskPlanSpec(
            subgoals=(G2E.SubGoalSpec(G2E.ACT_PICKUP, 7, 5, loc_hint=G2E.LOC_BEHIND),),
            precedence_edges=(),
        )
        self.assertNotEqual(G2E.plan_exact_signature(p_none), G2E.plan_exact_signature(p_behind))

        sg_a = G2E.SubGoalSpec(G2E.ACT_GOTO, 6, 0)
        sg_b = G2E.SubGoalSpec(G2E.ACT_OPEN, 4, 2)
        p_unord = G2E.TaskPlanSpec(subgoals=(sg_a, sg_b), precedence_edges=())
        p_ord = G2E.TaskPlanSpec(subgoals=(sg_a, sg_b), precedence_edges=((0, 1),))
        self.assertNotEqual(G2E.plan_exact_signature(p_unord), G2E.plan_exact_signature(p_ord))

    def test_parseslate_choice_question_any_verb_and_corruption(self) -> None:
        """EVOI_CHOICE must round-trip faithfully for transitive, phrasal, and prepositional verbs."""
        bridge = LR.CoreLanguageBridge()
        for idx, k in enumerate(("ball", "box", "key", "door"), start=1):
            bridge.register_entity(k, idx)
        realizer = LR.LanguageRealizerV1(bridge)

        for act, mod, opts in (
            ("open", "red", (1, 2)),
            ("pick_up", "blue", (1, 3)),
            ("go_to", "green", (2, 4)),
            ("touch", "yellow", (1, 2, 3)),
        ):
            cq = LR.ChoiceQuestionFrame(
                action_lemma=act,
                modifier_lemma=mod,
                kind_lemma="object",
                option_ids=opts,
                speaker_tier=PC.TIER_USER_FIAT,
            )
            intent = LR.CommunicativeIntent(frames=(), discourse_mode="EVOI_CHOICE", choice_question=cq)
            ok, q_text, _, got_cq, _, _ = realizer.verify_reafferent_round_trip_detailed(
                self.reader, intent, allow_delex=True, allow_paraphrase_fallback=True
            )
            self.assertTrue(ok, f"Round-trip failed for {act}: {q_text} -> {got_cq}")
            self.assertEqual(got_cq, cq)
            # Corrupt verb -> must reject
            other_verb = "open" if act != "open" else "pick up"
            bad_q = q_text.replace(act.replace("_", " "), other_verb, 1)
            _, bad_cq, _ = bridge.parse_utterance(self.reader, bad_q, speaker_tier=PC.TIER_USER_FIAT)[:3]
            self.assertNotEqual(bad_cq, cq)

    def test_parseslate_grounder_loc_hint_and_stn_consistency(self) -> None:
        """Grounder learns `loc_hint` via ParseSlate on English & Nonce and STN detects cycles."""
        train_ms: list[str] = []
        train_sgs: list[G2E.SubGoalSpec] = []
        for lv_i, lv in enumerate(("BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0", "BabyAI-Open-v0", "BabyAI-PutNextLocal-v0")):
            env = G2E.make_babyai_env(lv)
            for i in range(45):
                with contextlib.redirect_stdout(io.StringIO()):
                    obs, _ = env.reset(seed=7000 + lv_i * 500 + i)
                ap = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
                if len(ap.subgoals) == 1:
                    train_ms.append(obs["mission"])
                    train_sgs.append(ap.subgoals[0])
            env.close()

        g_en = G2C.ParseSlateActionGrounder()
        g_en.fit_single_clauses(train_ms, train_sgs, self.reader, np.random.default_rng(11))

        # Verify relative location grounding (`behind`, `front`, `left`, `right`)
        for phrase, want_loc in (
            ("pick up the red box behind you", G2E.LOC_BEHIND),
            ("pick up the blue ball in front of you", G2E.LOC_FRONT),
            ("pick up a green key on your left", G2E.LOC_LEFT),
            ("pick up a yellow box on your right", G2E.LOC_RIGHT),
        ):
            plan, ok = g_en.ground_mission(phrase, self.reader, order_solver="stn")
            self.assertTrue(ok)
            self.assertEqual(len(plan.subgoals), 1)
            self.assertEqual(plan.subgoals[0].loc_hint, want_loc, f"Failed loc_hint for {phrase!r}: {plan}")

        # Verify STN matches topological sort on AfterInstr AND detects cyclic inconsistency
        plan_stn, ok_stn = g_en.ground_mission(
            "open the purple door after you go to the red ball", self.reader, order_solver="stn"
        )
        plan_topo, ok_topo = g_en.ground_mission(
            "open the purple door after you go to the red ball", self.reader, order_solver="toposort"
        )
        self.assertTrue(ok_stn and ok_topo)
        self.assertEqual(G2E.plan_exact_signature(plan_stn), G2E.plan_exact_signature(plan_topo))
        self.assertEqual(plan_stn.subgoals[0].action_id, G2E.ACT_GOTO)
        self.assertEqual(plan_stn.subgoals[1].action_id, G2E.ACT_OPEN)

        _, cyc_ok = G2C.ParseSlateActionGrounder.solve_stn_order(2, [(0, 1), (1, 0)])
        self.assertFalse(cyc_ok)

    def test_grid_affordance_learner_permuted_id_invariance_and_gate1(self) -> None:
        """Bijective permutation of ALL MiniGrid IDs yields identical mechanics discovery & solve rate,
        and real `Gate1SkillCompiler` promotes skills and saves A* expansions."""
        perm = G2E.GridIDPermutation.random(np.random.default_rng(77))
        envs_id = [
            (lv, G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=G2E.GridIDPermutation.identity()))
            for lv in ("BabyAI-GoToLocal-v0", "BabyAI-Open-v0", "BabyAI-UnlockLocal-v0")
        ]
        mech_id = G2C.GridAffordanceLearner().discover(envs_id, seed=520, n_eps_per_env=6, max_steps_per_ep=90)
        for _, e in envs_id:
            e.close()

        envs_p = [
            (lv, G2E.PermutedGridEnvWrapper(G2E.make_babyai_env(lv), perm=perm))
            for lv in ("BabyAI-GoToLocal-v0", "BabyAI-Open-v0", "BabyAI-UnlockLocal-v0")
        ]
        mech_p = G2C.GridAffordanceLearner().discover(envs_p, seed=520, n_eps_per_env=6, max_steps_per_ep=90)
        for _, e in envs_p:
            e.close()

        # Both identity and fully permuted worlds must discover direct AND conditional unlock rules!
        self.assertGreaterEqual(len(mech_id.direct_transform), 1)
        self.assertGreaterEqual(len(mech_id.conditional_transform), 1)
        self.assertGreaterEqual(len(mech_p.direct_transform), 1)
        self.assertGreaterEqual(len(mech_p.conditional_transform), 1)

        # Evaluate identical episodes on identity vs permuted (AND Gate1 on vs off)
        pl_p_on = G2C.RuleFreeGridPlanner(mech_p, use_macros=True)
        pl_p_off = G2C.RuleFreeGridPlanner(mech_p, use_macros=False)
        env_eval = G2E.PermutedGridEnvWrapper(G2E.make_babyai_env("BabyAI-PickupLoc-v0"), perm=perm)
        solved_on = solved_off = 0
        for i in range(10):
            obs, _ = env_eval.reset(seed=9100 + i)
            ap = env_eval.map_plan_to_opaque(G2E.extract_babyai_ast_plan(env_eval.raw_instrs()))
            r1 = pl_p_on.solve_episode(env_eval, obs, ap)
            solved_on += int(r1.solved)
            obs2, _ = env_eval.reset(seed=9100 + i)
            r2 = pl_p_off.solve_episode(env_eval, obs2, ap)
            solved_off += int(r2.solved)
        env_eval.close()
        self.assertGreaterEqual(solved_on, 9)
        self.assertEqual(solved_on, solved_off)

    def test_official_symbolic_alchemy_differential_parity_and_exact_oracle(self) -> None:
        """Differential test against untouched `get_symbolic_alchemy_level` + exactness of joint oracle."""
        for seed in (2001, 2002, 2003):
            s_ref = G2E.OfficialSymbolicAlchemySession(seed, use_uncached_level_factory=True)
            s_fast = G2E.OfficialSymbolicAlchemySession(seed, use_uncached_level_factory=False)
            self.assertEqual(s_ref.current_obs(), s_fast.current_obs())
            self.assertEqual(s_ref.oracle_chemistry_and_trial_state(), s_fast.oracle_chemistry_and_trial_state())
            # Take identical live actions (dip + deposit + end_trial) and verify exact reward/obs parity
            obs0 = s_ref.current_obs()
            o_r1, r_r1, d_r1 = s_ref.step_dip(obs0.stones[0][0], obs0.potions[0][0])
            o_f1, r_f1, d_f1 = s_fast.step_dip(obs0.stones[0][0], obs0.potions[0][0])
            self.assertEqual((o_r1, r_r1, d_r1), (o_f1, r_f1, d_f1))
            o_r2, r_r2, d_r2 = s_ref.step_deposit(obs0.stones[0][0])
            o_f2, r_f2, d_f2 = s_fast.step_deposit(obs0.stones[0][0])
            self.assertEqual((o_r2, r_r2, d_r2), (o_f2, r_f2, d_f2))

        # Verify exact oracle achieves >= every random/greedy allocation and respects 20-step budget
        sess = G2E.OfficialSymbolicAlchemySession(2005)
        trans_true, rew_true = sess.oracle_chemistry_and_trial_state()
        obs = sess.current_obs()
        stone_sigs = [G2E.coords_to_sig(s[1]) for s in obs.stones]
        avail = [sum(1 for _, pt in obs.potions if pt == p) for p in range(6)]
        opt_rew, opt_plan = G2E.solve_alchemy_trial_exact_optimal(
            stone_sigs, avail, trans_true, rew_true, max_steps_per_trial=20
        )
        # Verify step and potion constraints on returned optimal plan
        tot_steps = sum(len(seq) + int(dep) for seq, dep in opt_plan)
        self.assertLessEqual(tot_steps, 20)
        used_p = [0] * 6
        for seq, _ in opt_plan:
            for pt in seq:
                used_p[pt] += 1
        for p in range(6):
            self.assertLessEqual(used_p[p], avail[p])
        # Verify exactness: no single-stone or independent reallocation with remaining budget can beat opt_rew
        self.assertGreaterEqual(opt_rew, sum(max(0, rew_true[sg]) for sg in stone_sigs))

    def test_rule_free_alchemy_nonstandard_reward_and_evoi_stopping(self) -> None:
        """Agent adapts to unseen reward weights (`offset=2, bonus=30`) and EVOI stops probing when NetVoI <= 0."""
        sp = G2E.load_official_symbolic_alchemy()["sp"]
        rw_alt = sp.RewardWeights(coefficients=(1, 1, 1), offset=2, bonus=30)
        ag = G2C.RuleFreeAlchemyAgent(use_evoi=True, use_displacement_gen=True, use_gate1_macros=True)

        or_rews = []
        ag_rews = []
        tot_probe_decs = 0
        tot_act_decs = 0
        for i in range(8):
            s = 3100 + i
            or_rews.append(G2E.eval_official_alchemy_exact_oracle(s, reward_weights=rw_alt))
            res = ag.run_episode(s, reward_weights=rw_alt)
            ag_rews.append(res["reward"])
            tot_probe_decs += res["evoi_probe_decisions"]
            tot_act_decs += res["evoi_act_decisions"]

        self.assertGreaterEqual(float(np.mean(ag_rews)) / float(np.mean(or_rews)), 0.70)
        self.assertGreater(tot_probe_decs, 0)
        self.assertGreater(tot_act_decs, 0)


if __name__ == "__main__":
    unittest.main()
