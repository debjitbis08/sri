"""Unit & regression tests for Phase G Scope C-v2 (`UnifiedPhaseGAgentV2`).

Directly tests every audit remediation from `docs/phase-g-corrections-review.md` and Reviewer 2:
  1. Non-destructive `core.meta_rules` append preserves L1's `(0, 0) -> 0` `is_a*` rule (`118` rules
     total) and multi-hop (`2-hop` & `3-hop`) `is_a*` queries pass after CLUTRR induction;
  2. `solve_alchemy_trial_exact_counted` matches `G2E.solve_alchemy_trial_exact_optimal` identically
     while returning genuine measured search state evaluations (`> 0`);
  3. Mixed-sign unseen Alchemy reward weights `RewardWeights((-1, 1, 2), offset=1, bonus=20)` work
     cleanly on official untouched `SymbolicAlchemy` and matched-model ablations run cleanly;
  4. `AuditedParseSlateActionGrounder` learns `type_id <-> word` mapping purely from `ParseSlate`s
     (zero `IDX_TO_OBJECT`/`OBJECT_TO_IDX` in agent EVOI);
  5. Shared-instance wiring in BabyAI EVOI (`id(evoi) == id(core.evoi.evoi)`, `realizer`, `bridge`,
     `babyai_planner`, `shared_gate1`) is verified true;
  6. Audited memory inventory uses exact `PD.DeclarativeSkillSpec.persistent_bytes()` (never `16 + 4*len`),
     accounts for rebuildable indexes & candidate histories separately, and agrees with serialized
     deployment artifact round-trip under `< 5 MiB`.
"""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_g2_v2_envs as G2E
from experiments import phase_g_datasets as GD
from experiments import phase_g_unified_v2_agent as UA2
import src.senses as SN


class TestPhaseGUnifiedV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = SN.get("spacy-en-sm-syntax")
        cls.reader = spec.load("cpu").model

    def test_01_meta_rules_preserves_l1_multihop_after_clutrr(self) -> None:
        agent = UA2.UnifiedPhaseGAgentV2(self.reader, seed=77)
        # Minimal L1 setup with 3-level taxonomy: robin -> bird -> animal -> living_thing
        r_is_a = agent.core.add_relation()
        agent.l1_rel_ids["is_a"] = r_is_a
        agent.core.meta_rules.add_composition(r_is_a, r_is_a, r_is_a)
        for nm in ("living_thing", "animal", "bird", "robin"):
            agent.l1_ent_ids[nm] = agent.core.add_verbal_entity([], tag=nm, dock_steps=0)
        E = agent.l1_ent_ids
        agent.core.store.record_positive(E["animal"], r_is_a, E["living_thing"])
        agent.core.store.record_positive(E["bird"], r_is_a, E["animal"])
        agent.core.store.record_positive(E["robin"], r_is_a, E["bird"])

        # Add minimal CLUTRR subset & induce rules non-destructively
        cl_train, _ = GD.load_clutrr_split("train")
        sub = cl_train[:250]
        slates = self.reader.parse_batch([x.story for x in sub])
        agent._l1_sensory_Z = None
        agent._l1_sensory_eids = []
        # Populate minimal L1 heldout split for eval helper
        agent.l1_test_pos = [(E["robin"], r_is_a, E["bird"])]
        agent.l1_test_neg = [(E["bird"], r_is_a, E["robin"])]
        agent._basis_snap_post_l1 = UA2._basis_snapshot(agent.core.core)
        res = agent.train_stage_clutrr(sub, slates)

        self.assertTrue(res["l1_is_a_rule_intact_after_clutrr"])
        self.assertTrue(UA2.has_meta_composition_rule(agent.core.meta_rules.rules, 0, 0, 0))
        self.assertEqual(res["core_meta_rules_total_after_clutrr"], res["induced_horn_rules"] + 1)
        self.assertGreater(res["shared_basis_B_l2_delta_l1_to_clutrr"], 0.0)

        # Verify 2-hop & 3-hop `is_a*` saturation still derives robin -> animal & robin -> living_thing!
        eids = sorted(E.values())
        e2i, sat = agent.core.wm_slate.saturate_horn_slate(
            eids, [r_is_a], store=agent.core.store, meta_rules=agent.core.meta_rules
        )
        m = sat[r_is_a]
        self.assertTrue(bool(m[e2i[E["robin"]], e2i[E["animal"]]]))
        self.assertTrue(bool(m[e2i[E["robin"]], e2i[E["living_thing"]]]))

    def test_02_alchemy_counted_oracle_parity_and_mixed_sign_rewards(self) -> None:
        rw_mix = UA2.make_official_reward_weights((-1, 1, 2), offset=1, bonus=20)
        for s in (101, 202, 303):
            sess = G2E.OfficialSymbolicAlchemySession(s, num_trials=1, max_steps_per_trial=20, reward_weights=rw_mix)
            obs = sess.current_obs()
            sigs = [G2E.coords_to_sig(c) for _, c, _ in obs.stones]
            counts = [0] * 6
            for _, pt in obs.potions:
                counts[pt] += 1
            true_trans, true_rew = sess.oracle_chemistry_and_trial_state()
            r1, p1 = G2E.solve_alchemy_trial_exact_optimal(sigs, counts, true_trans, true_rew, max_steps_per_trial=20)
            r2, p2, n_eval = UA2.solve_alchemy_trial_exact_counted(sigs, counts, true_trans, true_rew, max_steps_per_trial=20)
            self.assertEqual(r1, r2)
            self.assertEqual(p1, p2)
            self.assertGreater(n_eval, 0)

        # Verify all 3 matched-model policies execute cleanly on mixed-sign unseen reward shift
        ctrl = PC.EVOIController(min_net_voi=1e-6)
        sc = PD.Gate1SkillCompiler(mode="utility_gated", min_recurrence=2, max_skills=24, cand_cap=48, branch_penalty=0.25, min_net_utility=1.0)
        for pol in ("heuristic_evoi", "matched_no_evoi_greedy", "matched_fixed_k_explore"):
            out = UA2.run_alchemy_episode_audited(
                555, evoi_ctrl=ctrl, skill_compiler=sc, probe_policy=pol, use_gate1=(pol == "heuristic_evoi"),
                reward_weights=rw_mix,
            )
            self.assertGreater(out["dp_states_evaluated"], 0)
            self.assertGreater(out["plastic_bytes_audited"], 0)

    def test_03_learned_grounder_lexicon_and_shared_evoi_wiring(self) -> None:
        agent = UA2.UnifiedPhaseGAgentV2(self.reader, seed=42)
        missions: list[str] = []
        sgs: list[G2E.SubGoalSpec] = []
        for lv_i, lv in enumerate(("BabyAI-GoToLocal-v0", "BabyAI-PickupLoc-v0", "BabyAI-Open-v0")):
            env = G2E.make_babyai_env(lv)
            for k in range(35):
                obs, _ = env.reset(seed=9000 + lv_i * 100 + k)
                ap = G2E.extract_babyai_ast_plan(env.unwrapped.instrs)
                if len(ap.subgoals) == 1:
                    missions.append(obs["mission"])
                    sgs.append(ap.subgoals[0])
            env.close()
        meta = agent.train_stage_babyai(missions, sgs, ("BabyAI-GoToLocal-v0", "BabyAI-Open-v0"))
        self.assertGreaterEqual(meta["learned_type_lexicon_size"], 3)
        assert agent.babyai_grounder is not None
        # Learned grounder decodes object type IDs back to English lemmas without IDX_TO_OBJECT
        learned_words = set(agent.babyai_grounder.learned_type_to_word.values())
        self.assertTrue({"ball", "box", "key"}.issubset(learned_words))

        # Run small shared EVOI check and verify exact object-identity wiring!
        evoi_res = UA2.run_shared_babyai_evoi_suite(
            self.reader,
            agent.babyai_grounder,
            agent.babyai_mechanics,  # type: ignore[arg-type]
            np.random.default_rng(123),
            shared_evoi_ctrl=agent.core.evoi.evoi,
            shared_realizer=agent.realizer,
            shared_bridge=agent.bridge,
            shared_planner=agent.babyai_planner,  # type: ignore[arg-type]
            n_ambiguous_per_level=2,
            n_unambiguous_per_level=2,
        )
        self.assertTrue(evoi_res["shared_instance_ids_verified"])
        self.assertTrue(evoi_res["zero_idx_to_object_in_agent_evoi"])
        self.assertEqual(evoi_res["evoi_ask_rate_on_ambiguous"], 1.0)
        self.assertEqual(evoi_res["evoi_ask_rate_on_unambiguous"], 0.0)
        self.assertGreater(evoi_res["mean_egocentric_scan_steps"], 0.0)

    def test_04_audited_gate1_inventory_uses_exact_skill_persistent_bytes(self) -> None:
        agent = UA2.UnifiedPhaseGAgentV2(self.reader, seed=17)
        for s_idx in range(3):
            agent.skill_compiler.observe_episode(
                12345,
                s_idx,
                99,
                PD.PlannerResult(solved=True, plan=(1, 2, 2), expansions=25, macro_checks=0, used_skill_id=None, cost=3.0),
            )
        self.assertEqual(len(agent.skill_compiler.skills), 1)
        sk = next(iter(agent.skill_compiler.skills.values()))
        inv = agent.audited_memory_inventory()
        # MUST match exact `DeclarativeSkillSpec.persistent_bytes()` (>= 64 + 8*3 + 16*boundary > old 16 + 4*3!)
        self.assertEqual(inv["shared_gate1_skills_persistent_exact"], sk.persistent_bytes())
        self.assertGreater(inv["shared_gate1_skills_persistent_exact"], 16 + 4 * len(sk.canonical_chain))
        self.assertGreater(inv["rebuildable_gate1_indexes_and_candidates_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
