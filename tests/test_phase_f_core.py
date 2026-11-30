"""Unit tests locking Unified Core v0 / Phase F engineering invariants (M1-M9)
and post-199567e binary lure / Bayes LLR / inductive SVD / computation-reporting invariants.

Discoverable via `python -m unittest discover -s tests` as well as direct execution.
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD


class TestPhaseFCoreInvariants(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_open_world_pair_mask_vs_closed_world_bug(self) -> None:
        store = PF.OpenWorldTransitionStore()
        # Relation 0 = has_part (multi-valued), Relation 1 = capital_of (functional)
        # Entities: 0=dog, 1=cat, 2=tail, 3=ears, 4=paws, 5=wings
        store.record_positive(0, 0, 2, source_id=1)  # dog has_part tail
        store.record_positive(1, 0, 2, source_id=1)  # cat has_part tail
        store.record_positive(1, 0, 3, source_id=1)  # cat has_part ears -> makes rel 0 multi-valued!
        store.record_refutation(0, 0, 5)             # explicit refutation: dog does NOT have wings

        # Functional relation 1: single value per subject
        store.record_positive(0, 1, 2, source_id=1)
        store.record_positive(1, 1, 3, source_id=1)

        self.assertTrue(store.is_multi_valued(0))
        self.assertTrue(store.is_inferred_functional(1))

        pos_ow, neg_ow = store.build_pair_masks(n_rel=2, n_ent=6, closed_world_row_ablation=False)
        # Unobserved in-type pair (dog, has_part, ears) MUST stay strictly UNKNOWN (neither pos nor neg!)
        self.assertTrue(bool(pos_ow[0, 0, 2]))
        self.assertFalse(bool(pos_ow[0, 0, 3]))
        self.assertFalse(bool(neg_ow[0, 0, 3]), "Open-world bug: unobserved dog has_part ears marked False!")
        # Explicit refutation (dog, has_part, wings) MUST be negative
        self.assertTrue(bool(neg_ow[0, 0, 5]))
        # Functional relation 1 excludes other targets for observed subject 0
        self.assertTrue(bool(pos_ow[1, 0, 2]))
        self.assertTrue(bool(neg_ow[1, 0, 3]))

        # Closed-world ablation reproduces the exact phase_a_core.py bug!
        _, neg_cw = store.build_pair_masks(n_rel=2, n_ent=6, closed_world_row_ablation=True)
        self.assertTrue(bool(neg_cw[0, 0, 3]))

        # Exact zero gradient on unobserved pairs in open_world_balanced_bce
        logits = torch.zeros((2, 6, 6), requires_grad=True)
        loss = PF.open_world_balanced_bce(logits, pos_ow, neg_ow).mean()
        loss.backward()
        self.assertIsNotNone(logits.grad)
        assert logits.grad is not None
        self.assertEqual(abs(float(logits.grad[0, 0, 3].item())), 0.0)
        self.assertLess(float(logits.grad[0, 0, 2].item()), 0.0)
        self.assertGreater(float(logits.grad[0, 0, 5].item()), 0.0)

        # End-to-end consolidation check: open-world preserves held-out co-true (dog, has_part, ears)
        # while closed-world row BCE actively drives it strongly negative!
        rng = np.random.default_rng(520)
        z_base = rng.normal(size=(6, 12)).astype(np.float32)
        z_base[0] = z_base[1] + 0.05 * rng.normal(size=12).astype(np.float32)

        agent_ow = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=12, seed=520, closed_world_row_ablation=False)
        agent_cw = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=12, seed=520, closed_world_row_ablation=True)
        for ag in (agent_ow, agent_cw):
            for i in range(6):
                ag.add_perceptual_entity(z_base[i])
            ag.add_relation()
            ag.store.record_positive(0, 0, 2, source_id=1)  # dog has tail
            ag.store.record_positive(1, 0, 2, source_id=1)  # cat has tail
            ag.store.record_positive(1, 0, 3, source_id=1)  # cat has ears
            ag.store.record_positive(1, 0, 4, source_id=1)  # cat has paws
            ag.store.record_refutation(0, 0, 5)             # dog NOT wings
            ag.store.record_refutation(1, 0, 5)             # cat NOT wings
            ag.consolidate_and_refresh_types(steps=60, lr=0.03, use_type_negatives=False)

        lg_ow_ears = agent_ow.core.score_pair(0, 0, 3)
        lg_cw_ears = agent_cw.core.score_pair(0, 0, 3)
        self.assertGreater(lg_ow_ears, lg_cw_ears + 1.5)
        self.assertLess(lg_cw_ears, -1.0)

    def test_dynamic_entity_and_relation_growth_zero_drift(self) -> None:
        rng = np.random.default_rng(77)
        agent = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=16, seed=77)
        r_isa = agent.add_relation()
        r_inside = agent.add_relation()

        for i in range(6):
            agent.add_perceptual_entity(rng.normal(size=16).astype(np.float32), tag=f"e{i}")
        agent.store.record_positive(0, r_isa, 4)
        agent.store.record_positive(1, r_isa, 4)
        agent.store.record_refutation(2, r_isa, 4)
        agent.store.record_positive(0, r_inside, 5)
        agent.store.record_refutation(5, r_inside, 0)
        agent.consolidate_and_refresh_types(steps=45, lr=0.025, use_type_negatives=False)

        old_E = [v.E.detach().clone() for v in agent.core.views]
        old_logits_isa = agent.core.pair_logits(r_isa, list(range(6))).clone()
        old_logits_ins = agent.core.pair_logits(r_inside, list(range(6))).clone()

        # 1. Purely verbal entity ("dax is_a bird", z = None) via A3 anchor-outward docking
        dax = agent.add_verbal_entity(
            pos_anchor_edges=[(r_isa, 4, False)],
            neg_anchor_edges=[(r_isa, 2, False)],
            tag="dax",
            dock_steps=40,
        )
        self.assertEqual(dax, 6)
        self.assertIsNone(agent.entities[dax].sensory_z)

        # 2. Another perceptual entity
        new_perc = agent.add_perceptual_entity(rng.normal(size=16).astype(np.float32), tag="ball")
        self.assertEqual(new_perc, 7)

        # 3. Dynamically append a new relation `contains = inverse_of(inside)` with ZERO examples
        r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
        agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

        for vi, v in enumerate(agent.core.views):
            diff_e = float((v.E[:6] - old_E[vi]).abs().max().item())
            self.assertLess(diff_e, 1e-6)
        diff_isa = float((agent.core.pair_logits(r_isa, list(range(6)))[:, :6] - old_logits_isa).abs().max().item())
        diff_ins = float((agent.core.pair_logits(r_inside, list(range(6)))[:, :6] - old_logits_ins).abs().max().item())
        self.assertLess(diff_isa, 1e-5)
        self.assertLess(diff_ins, 1e-5)

        self.assertGreater(agent.core.score_pair(r_isa, dax, 4), 0.5)

        lg_ins_05 = agent.core.score_pair(r_inside, 0, 5)
        lg_con_50 = agent.core.score_pair(r_contains, 5, 0)
        lg_ins_50 = agent.core.score_pair(r_inside, 5, 0)
        lg_con_05 = agent.core.score_pair(r_contains, 0, 5)
        self.assertLess(abs(lg_ins_05 - lg_con_50), 1e-5)
        self.assertLess(abs(lg_ins_50 - lg_con_05), 1e-5)
        self.assertGreater(lg_con_50, 0.5)
        self.assertLess(lg_con_05, -0.5)

        b_info = agent.persistent_bytes_breakdown()
        self.assertLess(b_info["total"], 5 * 1024 * 1024)

    def test_defeasible_taxonomic_inheritance_and_sometimes_u(self) -> None:
        n = 8
        is_a = np.zeros((n, n), dtype=bool)
        is_a[1, 0] = True
        is_a[2, 1] = True
        is_a[3, 1] = True
        is_a[4, 1] = True
        is_a[5, 6] = True
        is_a[5, 7] = True

        meta = PF.FactLevelMetaRuleEngine()
        meta.add_transitive(0)
        is_a_star = meta.saturate_matrices({0: is_a})[0]
        self.assertTrue(bool(is_a_star[2, 0]))
        self.assertTrue(bool(is_a_star[4, 0]))

        tax = PF.DefeasibleTaxonomicEngine()
        REL_CAN, VAL_FLY, VAL_SWIM, VAL_BREATHE, VAL_PACIFIST, VAL_POISON = 1, 10, 11, 12, 13, 14
        tax.set_kind_default(0, REL_CAN, VAL_BREATHE, "ALWAYS")
        tax.set_kind_default(1, REL_CAN, VAL_FLY, "USUALLY")
        tax.set_kind_default(1, REL_CAN, VAL_SWIM, "SOMETIMES")
        tax.set_kind_default(0, REL_CAN, VAL_POISON, "NEVER")
        tax.learn_exception(2, REL_CAN, VAL_FLY, polarity=-1, modality="NEVER")
        tax.set_kind_default(6, REL_CAN, VAL_PACIFIST, "USUALLY", polarity=1)
        tax.set_kind_default(7, REL_CAN, VAL_PACIFIST, "USUALLY", polarity=-1)

        r_robin = tax.infer(3, REL_CAN, VAL_FLY, is_a_star=is_a_star)
        self.assertEqual(r_robin.truth, "SUPPORTED")
        self.assertFalse(r_robin.escalate_evoi)

        r_peng_fly = tax.infer(2, REL_CAN, VAL_FLY, is_a_star=is_a_star)
        r_peng_br = tax.infer(2, REL_CAN, VAL_BREATHE, is_a_star=is_a_star)
        self.assertEqual(r_peng_fly.truth, "OPPOSED")
        self.assertEqual(r_peng_fly.overridden_kinds, (1,))
        self.assertEqual(r_peng_br.truth, "SUPPORTED")

        r_dax_br = tax.infer(4, REL_CAN, VAL_BREATHE, is_a_star=is_a_star)
        r_dax_pois = tax.infer(4, REL_CAN, VAL_POISON, is_a_star=is_a_star)
        r_dax_swim = tax.infer(4, REL_CAN, VAL_SWIM, is_a_star=is_a_star)
        self.assertEqual(r_dax_br.truth, "SUPPORTED")
        self.assertEqual(r_dax_pois.truth, "OPPOSED")
        self.assertEqual(r_dax_swim.truth, "UNKNOWN")
        self.assertTrue(r_dax_swim.escalate_evoi)

        r_nixon = tax.infer(5, REL_CAN, VAL_PACIFIST, is_a_star=is_a_star)
        self.assertEqual(r_nixon.truth, "DISPUTED")
        self.assertTrue(r_nixon.escalate_evoi)

    def test_descaffolded_bocpd_lure_dong_and_self_built_evoi(self) -> None:
        profiles = np.zeros((8, 4), dtype=np.float32)
        profiles[:4, 0] = 1.0
        profiles[4:, 2] = 1.0
        pos_mask = torch.zeros((2, 8, 8), dtype=torch.bool)
        pos_mask[0, :4, :4] = True
        pos_mask[1, 4:, 4:] = True
        tc = PF.OperatorResponseTypeClusterer(n_types=2)
        tc.fit_from_core(profiles, pos_mask)
        self.assertNotEqual(tc.entity_type_bucket(0), tc.entity_type_bucket(4))

        ebocpd = PF.EmergentDomainBOCPD(tc)
        for step in range(15):
            ebocpd.observe(10, step % 4, 0, True)
            ebocpd.observe(10, 4 + (step % 4), 1, False)
        self.assertGreater(ebocpd.p_hat(10, 0, 0), 0.85)
        self.assertLess(ebocpd.p_hat(10, 4, 1), 0.25)

        whale = np.array([0.9, 0.43, 0.0, 0.0], dtype=np.float32)
        whale /= np.linalg.norm(whale)
        fish = np.array([0.88, 0.47, 0.0, 0.0], dtype=np.float32)
        fish /= np.linalg.norm(fish)
        mammal = np.array([0.5, 0.0, 0.86, 0.0], dtype=np.float32)
        mammal /= np.linalg.norm(mammal)
        toaster = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        cands = [1, 2, 3] + list(range(10, 40))
        code_lookup = {1: mammal, 2: fish, 3: toaster}
        for extra in range(10, 40):
            v = np.zeros(4, dtype=np.float32)
            v[2] = -0.7
            v[3] = 0.7
            code_lookup[extra] = v / np.linalg.norm(v)

        dep_lure = PF.LureAwareSourceDependenceTracker(domain_size=len(cands), enable_lure_model=True)
        dep_unif = PF.LureAwareSourceDependenceTracker(domain_size=len(cands), enable_lure_model=False)
        for _ in range(3):
            dep_lure.observe_round_with_lure({1: 2, 2: 2}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
            dep_unif.observe_round_with_lure({1: 2, 2: 2}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
            dep_lure.observe_round_with_lure({3: 3, 4: 3}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
            dep_unif.observe_round_with_lure({3: 3, 4: 3}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)

        self.assertLess(dep_lure.copy_prob(1, 2), 0.35)
        self.assertGreater(dep_lure.copy_prob(3, 4), 0.90)
        self.assertGreater(dep_unif.copy_prob(1, 2), 0.90)

        sevoi = PF.SelfBuiltEVOIController()
        dec_act, _, _, _ = sevoi.decide_from_internal_state([(0, 4.5), (1, -2.0)], hazard_clearance=0.20, epistemic_sigma=0.01)
        self.assertEqual(dec_act.decision_kind, "act")
        self.assertEqual(dec_act.chosen_action_idx, 0)

        dec_probe, _, _, _ = sevoi.decide_from_internal_state(
            [(0, 0.2), (1, 0.1)], probe_cost=1.0, ask_cost=3.0, can_self_probe=True, hazard_clearance=0.20, epistemic_sigma=0.01
        )
        self.assertEqual(dec_probe.decision_kind, "probe")

        dec_ask, _, _, c_fail_haz = sevoi.decide_from_internal_state(
            [(0, 1.8), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=0.02, epistemic_sigma=0.08
        )
        self.assertGreater(c_fail_haz, 20.0)
        self.assertEqual(dec_ask.decision_kind, "ask")

    def test_reversible_eq_quotient_merge_and_split(self) -> None:
        REL_ISA, REL_PART, REL_MADE = 0, 1, 2
        KIND_MAMMAL, KIND_TOOL, PART_WINGS, MAT_WOOD = 10, 11, 20, 21
        disjoint = {(KIND_MAMMAL, KIND_TOOL)}

        rq = PF.ReversibleQuotientManager(irreversible_ablation=False)
        irrev = PF.ReversibleQuotientManager(irreversible_ablation=True)

        for mgr in (rq, irrev):
            mgr.record_raw_assertion(0, REL_ISA, KIND_MAMMAL, source_id=1)
            mgr.record_raw_assertion(1, REL_PART, 22, source_id=2)
            ok, _ = mgr.propose_eq(0, 1, source_id=2, tier=PC.TIER_USER_FIAT)
            self.assertTrue(ok)

            mgr.record_raw_assertion(2, REL_PART, PART_WINGS, source_id=1)
            mgr.record_raw_assertion(2, REL_ISA, KIND_MAMMAL, source_id=1)
            ok2, _ = mgr.propose_eq(2, 3, source_id=9, tier=PC.TIER_EXTERNAL)
            self.assertTrue(ok2)
            mgr.record_raw_assertion(3, REL_ISA, KIND_TOOL, source_id=1)
            mgr.record_raw_assertion(3, REL_MADE, MAT_WOOD, source_id=1)

        self.assertEqual(rq.canonical(0), rq.canonical(1))
        self.assertIn((REL_PART, 22, 1), rq.assertions_for_quotient(0))

        splits = rq.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint)
        self.assertEqual(splits, 1)
        self.assertNotEqual(rq.canonical(2), rq.canonical(3))
        bat_anim_facts = set(rq.assertions_for_quotient(2))
        bat_tool_facts = set(rq.assertions_for_quotient(3))
        self.assertNotIn((REL_MADE, MAT_WOOD, 1), bat_anim_facts)
        self.assertNotIn((REL_PART, PART_WINGS, 1), bat_tool_facts)

        irrev.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint)
        self.assertEqual(irrev.canonical(2), irrev.canonical(3))
        self.assertIn((REL_MADE, MAT_WOOD, 1), set(irrev.assertions_for_quotient(2)))

        rq.propose_eq(4, 5, source_id=99, tier=PC.TIER_EXTERNAL)
        self.assertEqual(rq.canonical(4), rq.canonical(5))
        self.assertEqual(rq.retract_source(99), 1)
        self.assertNotEqual(rq.canonical(4), rq.canonical(5))

    def test_track1c_horn_csp_meta_rules_and_e1c_unified_handle(self) -> None:
        rng = np.random.default_rng(123)
        agent = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=8, n_types=3, seed=123)
        r_prop = agent.add_relation()
        r_inside = agent.add_relation()
        r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
        agent.meta_rules.add_transitive(r_inside)
        agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

        for i in range(10):
            agent.add_perceptual_entity(rng.normal(size=8).astype(np.float32), tag=f"e{i}")

        for e in (0, 1, 2):
            agent.store.record_positive(e, r_prop, 5)
            agent.store.record_positive(e, r_prop, 6)
        agent.store.record_positive(0, r_prop, 7)
        agent.store.record_positive(1, r_prop, 7)
        agent.store.record_refutation(2, r_prop, 7)
        agent.store.record_positive(2, r_inside, 3)
        agent.store.record_positive(3, r_inside, 4)
        agent.store.record_refutation(4, r_inside, 2)
        agent.consolidate_and_refresh_types(steps=55, lr=0.03, use_type_negatives=False)

        e2i, sat = agent.wm_slate.saturate_horn_slate(
            list(range(10)), [r_prop, r_inside, r_contains], store=agent.store, meta_rules=agent.meta_rules
        )
        self.assertTrue(bool(sat[r_inside][e2i[2], e2i[4]]))
        self.assertTrue(bool(sat[r_contains][e2i[4], e2i[2]]))

        q_amb = PF.CSPQuery(
            n_vars=1,
            unary_constraints=((0, r_prop, 5, True), (0, r_prop, 6, True), (0, r_prop, 7, True)),
        )
        sol_amb = agent.wm_slate.solve_csp(q_amb, [0, 1, 2], core=agent.core, saturated_mats=sat, e2i=e2i)
        self.assertEqual(sol_amb.status, "AMBIGUOUS")
        self.assertEqual(set(sol_amb.surviving_domains[0]), {0, 1})

        orig_score = agent.core.score_pair

        def noisy_score(r: int, s: int, t: int) -> float:
            if r == r_prop and s == 0 and t == 7:
                return -0.25
            return orig_score(r, s, t)

        agent.core.score_pair = noisy_score  # type: ignore[method-assign]
        q_one = PF.CSPQuery(
            n_vars=1,
            unary_constraints=((0, r_prop, 5, True), (0, r_prop, 6, True), (0, r_prop, 7, True)),
        )
        sol_hard = agent.wm_slate.solve_csp(q_one, [0, 2], core=agent.core, enable_soft_bp=False)
        sol_bp = agent.wm_slate.solve_csp(q_one, [0, 2], core=agent.core, enable_soft_bp=True)
        agent.core.score_pair = orig_score  # type: ignore[method-assign]
        self.assertEqual(sol_hard.status, "UNSAT")
        self.assertTrue(sol_bp.used_soft_bp)
        self.assertIn(sol_bp.status, ("SOLVED", "AMBIGUOUS"))
        self.assertEqual(sol_bp.solutions[0], (0,))

        ball_sh = PE.KBranchShape((PE.BoxPart(0.0, 0.0, 0.08, 0.08),))
        box_sh = PE.KBranchShape((PE.BoxPart(0.0, 0.0, 0.20, 0.20),))
        crate_sh = PE.KBranchShape((PE.BoxPart(0.0, 0.0, 0.45, 0.45),))
        agent.attach_physical_fiber(2, pose_se2=np.array([0.0, 0.0, 0.0]), shape_kbranch=ball_sh)
        agent.attach_physical_fiber(3, pose_se2=np.array([0.0, 0.0, 0.0]), shape_kbranch=box_sh, op_applicable=True)
        agent.attach_physical_fiber(4, pose_se2=np.array([0.0, 0.0, 0.0]), shape_kbranch=crate_sh, op_applicable=True)
        fits_ball_box, _ = agent.wm_slate.check_physical_containment(
            agent.entities[2].shape_kbranch, agent.entities[3].shape_kbranch  # type: ignore[arg-type]
        )
        fits_crate_box, _ = agent.wm_slate.check_physical_containment(
            agent.entities[4].shape_kbranch, agent.entities[3].shape_kbranch  # type: ignore[arg-type]
        )
        self.assertTrue(fits_ball_box)
        self.assertFalse(fits_crate_box)

        consistent, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 1.0, 3.0), (1, 2, 1.0, 3.0), (0, 2, 2.0, 6.0)])
        inconsistent, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 2.0, 3.0), (1, 2, 2.0, 3.0), (0, 2, 0.0, 3.5)])
        self.assertTrue(consistent)
        self.assertFalse(inconsistent)
        init_p = np.zeros((16, 3), dtype=np.float64)
        init_p[1] = np.array([1.08, 0.05, 0.02])
        init_p[2] = np.array([1.12, 1.08, 0.04])
        edges_p = [
            (0, 1, np.array([1.0, 0.0, 0.0]), 10.0),
            (1, 2, np.array([0.0, 1.0, 0.0]), 10.0),
            (2, 0, np.array([-1.0, -1.0, 0.0]), 10.0),
        ]
        ref_p, res_p = agent.wm_slate.stn_slate.solve_se2_pose_graph(init_p, edges_p)
        self.assertLess(float(np.linalg.norm(ref_p[2, :2] - np.array([1.0, 1.0]))), 1e-4)
        self.assertLess(max(res_p), 1e-4)

    def test_retired_components_excluded_and_determinism(self) -> None:
        src = inspect.getsource(PF)
        for forbidden in ("class Sparse48", "def sparse48", "ConflictLoopGenerator", "TruthAsEntityPredHead", "InverseCodeMLP"):
            self.assertNotIn(forbidden, src)

        def run_once() -> tuple[float, int]:
            rng = np.random.default_rng(520)
            ag = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=8, seed=520)
            r0 = ag.add_relation()
            for _ in range(5):
                ag.add_perceptual_entity(rng.normal(size=8).astype(np.float32))
            ag.store.record_positive(0, r0, 1)
            ag.store.record_refutation(0, r0, 2)
            ag.consolidate_and_refresh_types(steps=15, lr=0.02)
            return ag.core.score_pair(r0, 0, 1), ag.persistent_bytes_breakdown()["total"]

        self.assertEqual(run_once(), run_once())

    def test_binary_lure_empirical_wrong_frac_branch(self) -> None:
        """Covers 199567e's `empirical_wrong_frac` binary-crowd branch in `observe_round_with_lure`."""
        dep = PF.LureAwareSourceDependenceTracker(
            domain_size=2, copy_rate=0.85, prior_log_odds=-2.8, enable_lure_model=True
        )
        p_hat = {1: 0.90, 2: 0.90, 3: 0.90, 4: 0.90}

        # Sources (1, 2) err together ONLY on hard deceptive birds (75% of crowd wrong) + disagree once.
        # Sources (3, 4) repeatedly echo each other on easy birds (only 8% of crowd wrong) with zero disagreements.
        for _ in range(4):
            dep.observe_round_with_lure(
                {1: 0, 2: 0}, ref_val=1, candidate_vals=[0, 1], source_p_hat=p_hat, empirical_wrong_frac=0.75
            )
            dep.observe_round_with_lure(
                {3: 0, 4: 0}, ref_val=1, candidate_vals=[0, 1], source_p_hat=p_hat, empirical_wrong_frac=0.08
            )
        # One honest disagreement between independent experts (1, 2) strongly clears suspicion (`log(1 - c) = -1.90`)
        dep.observe_round_with_lure(
            {1: 1, 2: 0}, ref_val=1, candidate_vals=[0, 1], source_p_hat=p_hat, empirical_wrong_frac=0.25
        )
        self.assertLess(dep.copy_prob(1, 2), 0.10, "Independent humans on hard binary items falsely flagged as Sybils!")
        self.assertGreater(dep.copy_prob(3, 4), 0.95, "Repeated copying on easy binary items missed!")

    def test_exact_bayes_llr_prevents_prior_double_counting(self) -> None:
        """Covers exact sensitivity/specificity Bayes LLR preventing the 39x class-prior bug from F5b."""
        ann_ids = list(range(39))
        bocpd_llr = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)
        bocpd_naive = PC.BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)

        # Strongly imbalanced probed sample: 6 class-1 items vs 12 class-0 items (1:2 prior skew!).
        # Annotators 0..19 are accurate experts (s1=0.90, s0=0.90); 20..38 are noisy/always-0 spammers (s1=0.20, s0=0.80).
        rng = np.random.default_rng(199567)
        probe_y = [1] * 6 + [0] * 12
        for yg in probe_y:
            for aid in ann_ids:
                if aid < 20:
                    p_correct = 0.90
                else:
                    p_correct = 0.20 if yg == 1 else 0.80
                v = yg if rng.random() < p_correct else (1 - yg)
                # Proper Bayes LLR tracks sensitivity (bucket 1) and specificity (bucket 0) keyed by true yg
                bocpd_llr.observe(aid, yg, v == yg)
                # Naive posterior-vote tracker keys by vote v (absorbs 6:12 prior into every annotator!)
                bocpd_naive.observe(aid, v, v == yg)

        # Evaluate on 40 balanced held-out items (20 true class-1, 20 true class-0)
        llr_correct = 0
        naive_pos_correct = 0
        for idx in range(40):
            yt = 1 if idx < 20 else 0
            row = np.zeros(len(ann_ids), dtype=np.int64)
            for aid in ann_ids:
                p_c = 0.90 if aid < 20 else (0.20 if yt == 1 else 0.80)
                row[aid] = yt if rng.random() < p_c else (1 - yt)

            _, pred_llr = PF.score_binary_crowd_bayes_llr(bocpd_llr, None, ann_ids, row)
            llr_correct += int(pred_llr == yt)

            # Naive summed posterior log-odds reproduces the 39x prior-collapse failure mode on class 1
            lo_naive = 0.0
            for aid in ann_ids:
                v = int(row[aid])
                pa = max(0.05, min(0.95, bocpd_naive.p_hat(aid, v, optimistic=False)))
                lo = math.log(pa / (1.0 - pa))
                lo_naive += lo if v == 1 else -lo
            pred_naive = 1 if lo_naive >= 0.0 else 0
            if yt == 1:
                naive_pos_correct += int(pred_naive == 1)

        self.assertGreaterEqual(llr_correct / 40.0, 0.95, "Exact Bayes LLR failed under imbalanced probes!")
        self.assertLess(naive_pos_correct / 20.0, 0.50, "Expected naive summed posterior log-odds to collapse on minority class 1!")

    def test_modality_disjointness_and_inductive_visual_svd(self) -> None:
        """Verifies strict visual/target modality disjointness and zero transductive PCA leakage."""
        # Self-contained synthetic norms dict so this unit test works even before `data/phase_f/` is fetched.
        seen = [f"seen_{i}" for i in range(12)]
        unseen = [f"unseen_{i}" for i in range(4)]
        norms_seen_only: dict[str, dict[str, dict[str, float]]] = {}
        for i, c in enumerate(seen):
            norms_seen_only[c] = {
                "has_color": {"red": float((i % 3) + 1), "blue": float(((i + 1) % 3) + 1)},
                "size_shape": {"is_circular_round": float((i % 2) + 1), "is_big_large": float(((i + 1) % 2) + 1)},
                "has_part": {"wheels": float((i % 4) + 1), "legs": float(((i + 2) % 4) + 1)},
                "made_of": {"made_of_metal": float((i % 2) + 1)},
                "tactile": {"is_hard": float((i % 2) + 1)},
            }
        # Copy with wild unseen concepts (huge frequencies + extra target features) appended
        norms_with_unseen = {c: {r: dict(fd) for r, fd in rd.items()} for c, rd in norms_seen_only.items()}
        for j, u in enumerate(unseen):
            norms_with_unseen[u] = {
                "has_color": {"red": 999.0 if j % 2 == 0 else 1.0, "neon_unseen": 500.0},
                "size_shape": {"is_big_large": 777.0},
                "has_part": {"wheels": 1.0, "unseen_antenna": 300.0},
                "made_of": {"made_of_metal": 999.0, "made_of_unobtanium": 888.0},
                "tactile": {"is_hard": 999.0},
            }

        basis_a = PFD.fit_visual_basis(norms_seen_only, seen, pz_vis=4, min_count=2)
        basis_b = PFD.fit_visual_basis(norms_with_unseen, seen, pz_vis=4, min_count=2)

        # Strict modality disjointness: ZERO made_of or tactile features enter visual basis
        self.assertTrue(all(r in PFD.VISUAL_RELATIONS for r, _ in basis_a["vis_feats"]))
        self.assertFalse(any(r in PFD.TARGET_PHYSICAL_RELATIONS for r, _ in basis_a["vis_feats"]))

        # Strictly inductive: adding/mutating unseen concepts changes NOTHING in train-only visual basis!
        self.assertEqual(basis_a["vis_feats"], basis_b["vis_feats"])
        self.assertTrue(np.array_equal(basis_a["z_mean"], basis_b["z_mean"]))
        self.assertTrue(np.array_equal(basis_a["proj_basis"], basis_b["proj_basis"]))

        proj_u_a = PFD.project_visual_concepts(norms_with_unseen, unseen, basis_a)
        proj_u_b = PFD.project_visual_concepts(norms_with_unseen, unseen, basis_b)
        for u in unseen:
            self.assertEqual(proj_u_a[u].shape, (basis_a["pz_vis"],))
            self.assertTrue(np.array_equal(proj_u_a[u], proj_u_b[u]))

        # When real CSLB data is present locally, also assert real dataset modality disjointness
        if PFD.CSLB_DIR.exists() and PFD.MCRAE_DIR.exists():
            mp = PFD.load_modality_partitioned_cslb(pz_vis=16)
            self.assertTrue(all(r in PFD.VISUAL_RELATIONS for r, _ in mp["vis_feats"]))
            self.assertTrue(all(r in PFD.TARGET_PHYSICAL_RELATIONS for r, _ in mp["tgt_feats"]))
            self.assertEqual(set(mp["vis_feats"]).intersection(set(mp["tgt_feats"])), set())

    def test_write_runtime_report_computation_reporting_schema(self) -> None:
        """Verifies shared `write_runtime_report` emits all `docs/computation-reporting.md` fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test-runtime.json"
            written = PF.write_runtime_report(
                out_path,
                schema_version="unit_test_runtime_v1",
                command="python unit_test.py --seeds 691",
                seeds=[691],
                seed_policy="fresh_disjoint_test_seed",
                source_hashes={"phase_f_core.py": "abc123"},
                scientific_report="reports/unit-test.json.gz",
                scientific_report_sha256="deadbeef",
                bit_exact=True,
                wall_seconds_total=1.2345,
                aggregate_worker_cpu_seconds=1.1111,
                det_replay_wall_seconds=0.5555,
                per_worker_timing=[{"seed": 691, "wall_s": 1.1, "cpu_s": 1.05, "peak_rss_mib": 250.0}],
                workers=1,
                workload_counters={"executed_fits": 2, "optimizer_steps": 60, "candidates_scored": 96},
            )
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, written)
            for req_key in (
                "schema_version",
                "command",
                "seeds",
                "seed_policy",
                "git",
                "source_hashes",
                "scientific_report",
                "scientific_report_sha256",
                "bit_exact",
                "environment",
                "wall_seconds_total",
                "aggregate_worker_cpu_seconds",
                "det_replay_wall_seconds",
                "per_worker_timing",
                "rss_convention",
                "parent_peak_rss_mib",
                "max_worker_peak_rss_mib",
                "workload_counters",
            ):
                self.assertIn(req_key, loaded)
            env = loaded["environment"]
            for env_key in ("python", "numpy", "torch", "os", "numeric_dtype", "blas_backend", "blas_threads", "torch_num_threads", "workers", "peak_cuda_bytes", "peak_cuda_reason"):
                self.assertIn(env_key, env)
            self.assertEqual(env["torch_num_threads"], 1)
            self.assertEqual(loaded["max_worker_peak_rss_mib"], 250.0)
            self.assertEqual(loaded["workload_counters"]["executed_fits"], 2)
            self.assertIsNone(loaded["workload_counters"]["solver_iterations"])


if __name__ == "__main__":
    unittest.main()
