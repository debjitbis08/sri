"""Unit tests locking Unified Core v0 / Phase F engineering invariants (M1-M9).

Run BEFORE `experiments/phase_f_pilot.py` (Rule M9). Verifies:
  1. Tweak 1 (M2): Open-world pair-masked BCE leaves unobserved in-type pairs strictly U
     (zero negative gradient) and beats the closed-world row-dense `avail[a, s]` bug.
  2. Tweak 2 (M3): Decoupled dynamic entity growth (perceptual Frobenius-L2 + purely verbal
     A3 docking) and dynamic relation appends (including zero-shot `inverse_of` transpose)
     produce 0.0 (<1e-6) drift on old slots and stay strictly < 5 MB at H = 32.
  3. Tweak 3 (M4): Defeasible taxonomic inheritance (`penguin < bird` overrides without
     parent forgetting; `SOMETIMES -> U` + EVOI escalation; Nixon diamond -> DISPUTED).
  4. Tweak 4 (M1): De-scaffolded BOCPD (zero external `domain_id`), Lure-Aware Dong Sybil
     (independent shared misconception vs. rare-error Sybil clones), and Self-Built EVOI
     (internal margins + E2b hazard clearance).
  5. Component #3 (M5): Reversible provenance-tracked `eq` quotients (bunny~rabbit merge,
     C3 source retraction split, homonym bat_animal vs. bat_baseball contradiction split
     with 0% cross-contamination vs. irreversible merge corruption).
  6. Tweak 5 + Components #1, #2, #4 (M6): Unified Track 1c + E1c working-memory contraction
     (Horn saturation, zero-shot meta-rules, noisy CSP `hard_then_soft_bp`, emergent typing
     category-mistake rejection, and unified discrete+continuous entity handles).
  7. M7 & M8: Retired mechanisms strictly absent & bit-exact determinism.
"""
from __future__ import annotations

import inspect
import math
import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF


def _set_single_thread() -> None:
    torch.set_num_threads(1)


def test_open_world_pair_mask_vs_closed_world_bug() -> None:
    _set_single_thread()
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

    assert store.is_multi_valued(0)
    assert store.is_inferred_functional(1)

    pos_ow, neg_ow = store.build_pair_masks(n_rel=2, n_ent=6, closed_world_row_ablation=False)
    # Unobserved in-type pair (dog, has_part, ears) MUST stay strictly UNKNOWN (neither pos nor neg!)
    assert bool(pos_ow[0, 0, 2]) is True
    assert bool(pos_ow[0, 0, 3]) is False
    assert bool(neg_ow[0, 0, 3]) is False, "Open-world bug: unobserved dog has_part ears marked False!"
    # Explicit refutation (dog, has_part, wings) MUST be negative
    assert bool(neg_ow[0, 0, 5]) is True
    # Functional relation 1 excludes other targets for observed subject 0
    assert bool(pos_ow[1, 0, 2]) is True
    assert bool(neg_ow[1, 0, 3]) is True

    # Closed-world ablation reproduces the exact phase_a_core.py bug!
    _, neg_cw = store.build_pair_masks(n_rel=2, n_ent=6, closed_world_row_ablation=True)
    assert bool(neg_cw[0, 0, 3]) is True

    # Exact zero gradient on unobserved pairs in open_world_balanced_bce
    logits = torch.zeros((2, 6, 6), requires_grad=True)
    loss = PF.open_world_balanced_bce(logits, pos_ow, neg_ow).mean()
    loss.backward()
    assert logits.grad is not None
    assert abs(float(logits.grad[0, 0, 3].item())) == 0.0, "Nonzero gradient leaked onto UNKNOWN pair!"
    assert float(logits.grad[0, 0, 2].item()) < 0.0
    assert float(logits.grad[0, 0, 5].item()) > 0.0

    # End-to-end consolidation check: open-world preserves held-out co-true (dog, has_part, ears)
    # while closed-world row BCE actively drives it strongly negative!
    rng = np.random.default_rng(520)
    z_base = rng.normal(size=(6, 12)).astype(np.float32)
    z_base[0] = z_base[1] + 0.05 * rng.normal(size=12).astype(np.float32)  # dog ~ cat perceptually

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
    assert lg_ow_ears > lg_cw_ears + 1.5, f"Expected OW ({lg_ow_ears:.2f}) >> CW ({lg_cw_ears:.2f}) on unobserved co-true!"
    assert lg_cw_ears < -1.0, f"Closed-world bug should drive unobserved ears negative, got {lg_cw_ears:.2f}"


def test_dynamic_entity_and_relation_growth_zero_drift() -> None:
    _set_single_thread()
    rng = np.random.default_rng(77)
    agent = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=16, seed=77)
    r_isa = agent.add_relation()
    r_inside = agent.add_relation()

    # Add 6 perceptual entities
    for i in range(6):
        agent.add_perceptual_entity(rng.normal(size=16).astype(np.float32), tag=f"e{i}")
    agent.store.record_positive(0, r_isa, 4)  # robin is_a bird
    agent.store.record_positive(1, r_isa, 4)  # sparrow is_a bird
    agent.store.record_refutation(2, r_isa, 4)  # chair NOT bird
    agent.store.record_positive(0, r_inside, 5)  # robin inside cage
    agent.store.record_refutation(5, r_inside, 0)  # cage NOT inside robin
    agent.consolidate_and_refresh_types(steps=45, lr=0.025, use_type_negatives=False)

    # Snapshot old codes & old logits before dynamic growth
    old_E = [v.E.detach().clone() for v in agent.core.views]
    old_logits_isa = agent.core.pair_logits(r_isa, list(range(6))).clone()
    old_logits_ins = agent.core.pair_logits(r_inside, list(range(6))).clone()

    # 1. Add purely verbal entity ("dax is_a bird", z = None) via A3 anchor-outward docking
    dax = agent.add_verbal_entity(
        pos_anchor_edges=[(r_isa, 4, False)],
        neg_anchor_edges=[(r_isa, 2, False)],
        tag="dax",
        dock_steps=40,
    )
    assert dax == 6
    assert agent.entities[dax].sensory_z is None

    # 2. Add another perceptual entity
    new_perc = agent.add_perceptual_entity(rng.normal(size=16).astype(np.float32), tag="ball")
    assert new_perc == 7

    # 3. Dynamically append a new relation `contains = inverse_of(inside)` with ZERO examples
    r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
    agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

    # Verify EXACT 0.0 (<1e-6) drift on all old entity codes and old relation logits
    for vi, v in enumerate(agent.core.views):
        diff_e = float((v.E[:6] - old_E[vi]).abs().max().item())
        assert diff_e < 1e-6, f"Entity drift detected on view {vi}: {diff_e}"
    diff_isa = float((agent.core.pair_logits(r_isa, list(range(6)))[:, :6] - old_logits_isa).abs().max().item())
    diff_ins = float((agent.core.pair_logits(r_inside, list(range(6)))[:, :6] - old_logits_ins).abs().max().item())
    assert diff_isa < 1e-5 and diff_ins < 1e-5

    # Verify verbal dax docked positively to bird (4)
    assert agent.core.score_pair(r_isa, dax, 4) > 0.5

    # Verify ZERO-SHOT inverse_of exact transpose: contains(5, 0) == inside(0, 5)
    lg_ins_05 = agent.core.score_pair(r_inside, 0, 5)
    lg_con_50 = agent.core.score_pair(r_contains, 5, 0)
    lg_ins_50 = agent.core.score_pair(r_inside, 5, 0)
    lg_con_05 = agent.core.score_pair(r_contains, 0, 5)
    assert abs(lg_ins_05 - lg_con_50) < 1e-5, f"Transpose mismatch: {lg_ins_05} vs {lg_con_50}"
    assert abs(lg_ins_50 - lg_con_05) < 1e-5
    assert lg_con_50 > 0.5 and lg_con_05 < -0.5

    # Verify < 5 MB persistent budget at H = 32
    b_info = agent.persistent_bytes_breakdown()
    assert b_info["total"] < 5 * 1024 * 1024, f"Exceeded 5 MB cap: {b_info['total']} B"


def test_defeasible_taxonomic_inheritance_and_sometimes_u() -> None:
    _set_single_thread()
    # Taxonomy: 0=animal, 1=bird, 2=penguin, 3=robin, 4=dax (novel bird), 5=quaker_rep_nixon, 6=quaker, 7=republican
    n = 8
    is_a = np.zeros((n, n), dtype=bool)
    is_a[1, 0] = True  # bird is_a animal
    is_a[2, 1] = True  # penguin is_a bird
    is_a[3, 1] = True  # robin is_a bird
    is_a[4, 1] = True  # dax is_a bird (novel verbal entity)
    is_a[5, 6] = True  # nixon is_a quaker
    is_a[5, 7] = True  # nixon is_a republican

    meta = PF.FactLevelMetaRuleEngine()
    meta.add_transitive(0)
    is_a_star = meta.saturate_matrices({0: is_a})[0]
    assert bool(is_a_star[2, 0]) and bool(is_a_star[4, 0])

    tax = PF.DefeasibleTaxonomicEngine()
    REL_CAN, VAL_FLY, VAL_SWIM, VAL_BREATHE, VAL_PACIFIST, VAL_POISON = 1, 10, 11, 12, 13, 14
    tax.set_kind_default(0, REL_CAN, VAL_BREATHE, "ALWAYS")
    tax.set_kind_default(1, REL_CAN, VAL_FLY, "USUALLY")
    tax.set_kind_default(1, REL_CAN, VAL_SWIM, "SOMETIMES")
    tax.set_kind_default(0, REL_CAN, VAL_POISON, "NEVER")
    # Specificity override: penguin does NOT fly, WITHOUT deleting bird->flies
    tax.learn_exception(2, REL_CAN, VAL_FLY, polarity=-1, modality="NEVER")
    # Nixon diamond
    tax.set_kind_default(6, REL_CAN, VAL_PACIFIST, "USUALLY", polarity=1)
    tax.set_kind_default(7, REL_CAN, VAL_PACIFIST, "USUALLY", polarity=-1)

    # Robin inherits flies = SUPPORTED & breathes = SUPPORTED
    r_robin = tax.infer(3, REL_CAN, VAL_FLY, is_a_star=is_a_star)
    assert r_robin.truth == "SUPPORTED" and not r_robin.escalate_evoi

    # Penguin overrides bird -> OPPOSED, while still inheriting animal->breathes = SUPPORTED
    r_peng_fly = tax.infer(2, REL_CAN, VAL_FLY, is_a_star=is_a_star)
    r_peng_br = tax.infer(2, REL_CAN, VAL_BREATHE, is_a_star=is_a_star)
    assert r_peng_fly.truth == "OPPOSED" and r_peng_fly.overridden_kinds == (1,)
    assert r_peng_br.truth == "SUPPORTED"

    # Novel verbal "dax" (a bird): ALWAYS->SUPPORTED, NEVER->OPPOSED, SOMETIMES->UNKNOWN + EVOI!
    r_dax_br = tax.infer(4, REL_CAN, VAL_BREATHE, is_a_star=is_a_star)
    r_dax_pois = tax.infer(4, REL_CAN, VAL_POISON, is_a_star=is_a_star)
    r_dax_swim = tax.infer(4, REL_CAN, VAL_SWIM, is_a_star=is_a_star)
    assert r_dax_br.truth == "SUPPORTED"
    assert r_dax_pois.truth == "OPPOSED"
    assert r_dax_swim.truth == "UNKNOWN" and r_dax_swim.escalate_evoi is True

    # Nixon diamond -> skeptical DISPUTED + EVOI escalation
    r_nixon = tax.infer(5, REL_CAN, VAL_PACIFIST, is_a_star=is_a_star)
    assert r_nixon.truth == "DISPUTED" and r_nixon.escalate_evoi is True


def test_descaffolded_bocpd_lure_dong_and_self_built_evoi() -> None:
    _set_single_thread()
    # 1. EmergentDomainBOCPD discovers reliability domains WITHOUT external domain_id
    # Build two distinct operator-response clusters: animals (0..3) vs artifacts (4..7)
    profiles = np.zeros((8, 4), dtype=np.float32)
    profiles[:4, 0] = 1.0
    profiles[4:, 2] = 1.0
    pos_mask = torch.zeros((2, 8, 8), dtype=torch.bool)
    pos_mask[0, :4, :4] = True
    pos_mask[1, 4:, 4:] = True
    tc = PF.OperatorResponseTypeClusterer(n_types=2)
    tc.fit_from_core(profiles, pos_mask)
    assert tc.entity_type_bucket(0) != tc.entity_type_bucket(4)

    ebocpd = PF.EmergentDomainBOCPD(tc)
    # Source 10 is reliable on animals (ent 0..3, rel 0) and unreliable on artifacts (ent 4..7, rel 1)
    for step in range(15):
        ebocpd.observe(10, step % 4, 0, True)
        ebocpd.observe(10, 4 + (step % 4), 1, False)
    assert ebocpd.p_hat(10, 0, 0) > 0.85
    assert ebocpd.p_hat(10, 4, 1) < 0.25

    # 2. Lure-Aware Dong vs. Uniform Dong:
    # Shared prototype misconception (whale->fish, high cos similarity) vs Sybil rare error (whale->toaster)
    whale = np.array([0.9, 0.43, 0.0, 0.0], dtype=np.float32)
    whale /= np.linalg.norm(whale)
    fish = np.array([0.88, 0.47, 0.0, 0.0], dtype=np.float32)  # very close perceptually (aquatic lure!)
    fish /= np.linalg.norm(fish)
    mammal = np.array([0.5, 0.0, 0.86, 0.0], dtype=np.float32)
    mammal /= np.linalg.norm(mammal)
    toaster = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # orthogonal rare error!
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
        # Independent humans (1, 2) both fall for popular lure `fish` (2) on whale
        dep_lure.observe_round_with_lure({1: 2, 2: 2}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
        dep_unif.observe_round_with_lure({1: 2, 2: 2}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
        # Sybil bots (3, 4) both emit rare idiosyncratic error `toaster` (3)
        dep_lure.observe_round_with_lure({3: 3, 4: 3}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)
        dep_unif.observe_round_with_lure({3: 3, 4: 3}, ref_val=1, candidate_vals=cands, subj_code=whale, code_lookup=code_lookup)

    # Lure-aware protects independent humans (copy_prob << 0.5) while catching Sybil bots (copy_prob > 0.9)!
    assert dep_lure.copy_prob(1, 2) < 0.35, f"False Sybil collapse on shared lure: {dep_lure.copy_prob(1, 2)}"
    assert dep_lure.copy_prob(3, 4) > 0.90, f"Missed rare-error Sybil clone: {dep_lure.copy_prob(3, 4)}"
    # Uniform Dong falsely collapses the independent humans too!
    assert dep_unif.copy_prob(1, 2) > 0.90

    # 3. Self-Built EVOI strictly from internal margins + E2b hazard clearance
    sevoi = PF.SelfBuiltEVOIController()
    # (a) Sharp confident margin + safe clearance -> act directly!
    dec_act, _, _, _ = sevoi.decide_from_internal_state([(0, 4.5), (1, -2.0)], hazard_clearance=0.20, epistemic_sigma=0.01)
    assert dec_act.decision_kind == "act" and dec_act.chosen_action_idx == 0
    # (b) Ambiguous margin + cheap reversible self-probe -> probe (not ask)!
    dec_probe, _, _, _ = sevoi.decide_from_internal_state(
        [(0, 0.2), (1, 0.1)], probe_cost=1.0, ask_cost=3.0, can_self_probe=True, hazard_clearance=0.20, epistemic_sigma=0.01
    )
    assert dec_probe.decision_kind == "probe"
    # (c) Moderate residual uncertainty + tight hazard overlapping 3*sigma (cannot self-probe safely) -> ask!
    dec_ask, _, _, c_fail_haz = sevoi.decide_from_internal_state(
        [(0, 1.8), (1, 0.0)], probe_cost=1.0, ask_cost=3.0, can_self_probe=False, hazard_clearance=0.02, epistemic_sigma=0.08
    )
    assert c_fail_haz > 20.0
    assert dec_ask.decision_kind == "ask"


def test_reversible_eq_quotient_merge_and_split() -> None:
    _set_single_thread()
    REL_ISA, REL_PART, REL_MADE = 0, 1, 2
    KIND_MAMMAL, KIND_TOOL, PART_WINGS, MAT_WOOD = 10, 11, 20, 21
    disjoint = {(KIND_MAMMAL, KIND_TOOL)}

    rq = PF.ReversibleQuotientManager(irreversible_ablation=False)
    irrev = PF.ReversibleQuotientManager(irreversible_ablation=True)

    for mgr in (rq, irrev):
        # Synonym pair: 0=bunny, 1=rabbit (valid merge)
        mgr.record_raw_assertion(0, REL_ISA, KIND_MAMMAL, source_id=1)
        mgr.record_raw_assertion(1, REL_PART, 22, source_id=2)  # long_ears
        ok, _ = mgr.propose_eq(0, 1, source_id=2, tier=PC.TIER_USER_FIAT)
        assert ok

        # Homonym pair: 2=bat_animal, 3=bat_baseball (erroneously merged early by weak source 9)
        mgr.record_raw_assertion(2, REL_PART, PART_WINGS, source_id=1)
        mgr.record_raw_assertion(2, REL_ISA, KIND_MAMMAL, source_id=1)
        ok2, _ = mgr.propose_eq(2, 3, source_id=9, tier=PC.TIER_EXTERNAL)
        assert ok2
        # Later observation reveals bat_baseball (3) is_a sports_tool and made_of wood!
        mgr.record_raw_assertion(3, REL_ISA, KIND_TOOL, source_id=1)
        mgr.record_raw_assertion(3, REL_MADE, MAT_WOOD, source_id=1)

    # Synonym quotient stays merged and shares assertions
    assert rq.canonical(0) == rq.canonical(1)
    assert (REL_PART, 22, 1) in rq.assertions_for_quotient(0)

    # Contradiction-triggered split un-merges bat_animal (2) and bat_baseball (3) with ZERO cross-contamination!
    splits = rq.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint)
    assert splits == 1
    assert rq.canonical(2) != rq.canonical(3)
    bat_anim_facts = set(rq.assertions_for_quotient(2))
    bat_tool_facts = set(rq.assertions_for_quotient(3))
    assert (REL_MADE, MAT_WOOD, 1) not in bat_anim_facts
    assert (REL_PART, PART_WINGS, 1) not in bat_tool_facts

    # Irreversible ablation remains permanently corrupted (cross-contaminated!)
    irrev.check_and_split_contradictions(is_a_rel=REL_ISA, disjoint_kind_pairs=disjoint)
    assert irrev.canonical(2) == irrev.canonical(3)
    assert (REL_MADE, MAT_WOOD, 1) in set(irrev.assertions_for_quotient(2))

    # C3 source retraction also splits an uncontradicted merge grounded solely in a discredited source
    rq.propose_eq(4, 5, source_id=99, tier=PC.TIER_EXTERNAL)
    assert rq.canonical(4) == rq.canonical(5)
    assert rq.retract_source(99) == 1
    assert rq.canonical(4) != rq.canonical(5)


def test_track1c_horn_csp_meta_rules_and_e1c_unified_handle() -> None:
    _set_single_thread()
    rng = np.random.default_rng(123)
    agent = PF.UnifiedCoreV0(d=32, k=4, h=32, pz=8, n_types=3, seed=123)
    # Relations: 0=has_prop, 1=inside, 2=contains (inverse of inside)
    r_prop = agent.add_relation()
    r_inside = agent.add_relation()
    r_contains = agent.add_relation(init_mode="inverse", partner_rel=r_inside)
    agent.meta_rules.add_transitive(r_inside)
    agent.meta_rules.add_inverse(r_contains, r_inside, core=agent.core)

    # Entities: 0=apple, 1=cherry, 2=ball, 3=box, 4=crate, 5=round, 6=red, 7=sweet, 8=happiness, 9=wood
    for i in range(10):
        agent.add_perceptual_entity(rng.normal(size=8).astype(np.float32), tag=f"e{i}")

    # Properties: apple is round, red, sweet; cherry is round, red, sweet; ball is round, red (NOT sweet)
    for e in (0, 1, 2):
        agent.store.record_positive(e, r_prop, 5)  # round
        agent.store.record_positive(e, r_prop, 6)  # red
    agent.store.record_positive(0, r_prop, 7)      # apple sweet
    agent.store.record_positive(1, r_prop, 7)      # cherry sweet
    agent.store.record_refutation(2, r_prop, 7)    # ball NOT sweet
    # Spatial chain: ball (2) inside box (3), box (3) inside crate (4)
    agent.store.record_positive(2, r_inside, 3)
    agent.store.record_positive(3, r_inside, 4)
    agent.store.record_refutation(4, r_inside, 2)
    agent.consolidate_and_refresh_types(steps=55, lr=0.03, use_type_negatives=False)

    # 1. Working-memory Horn saturation proves transitive `ball inside crate` AND zero-shot `crate contains ball`!
    e2i, sat = agent.wm_slate.saturate_horn_slate(
        list(range(10)), [r_prop, r_inside, r_contains], store=agent.store, meta_rules=agent.meta_rules
    )
    assert bool(sat[r_inside][e2i[2], e2i[4]]) is True
    assert bool(sat[r_contains][e2i[4], e2i[2]]) is True

    # 2. Multi-property CSP (`round + red + sweet -> {apple, cherry}` -> AMBIGUOUS surviving domain!)
    q_amb = PF.CSPQuery(
        n_vars=1,
        unary_constraints=((0, r_prop, 5, True), (0, r_prop, 6, True), (0, r_prop, 7, True)),
    )
    sol_amb = agent.wm_slate.solve_csp(q_amb, [0, 1, 2], core=agent.core, saturated_mats=sat, e2i=e2i)
    assert sol_amb.status == "AMBIGUOUS"
    assert set(sol_amb.surviving_domains[0]) == {0, 1}

    # 3. Noisy-edge `hard_then_soft_bp`: simulate a single weak false-negative edge logit (-0.3)
    # Hard MAC alone returns UNSAT; `hard_then_soft_bp` recovers the true assignment (0=apple)!
    orig_score = agent.core.score_pair

    def noisy_score(r: int, s: int, t: int) -> float:
        if r == r_prop and s == 0 and t == 7:
            return -0.25  # mild false negative on apple-sweet!
        return orig_score(r, s, t)

    agent.core.score_pair = noisy_score  # type: ignore[method-assign]
    q_one = PF.CSPQuery(
        n_vars=1,
        unary_constraints=((0, r_prop, 5, True), (0, r_prop, 6, True), (0, r_prop, 7, True)),
    )
    # Without cherry in pool and without saturated override on r_prop, hard MAC gets spurious UNSAT on apple!
    sol_hard = agent.wm_slate.solve_csp(q_one, [0, 2], core=agent.core, enable_soft_bp=False)
    sol_bp = agent.wm_slate.solve_csp(q_one, [0, 2], core=agent.core, enable_soft_bp=True)
    agent.core.score_pair = orig_score  # type: ignore[method-assign]
    assert sol_hard.status == "UNSAT"
    assert sol_bp.used_soft_bp is True and sol_bp.status in ("SOLVED", "AMBIGUOUS")
    assert sol_bp.solutions[0] == (0,)

    # 4. Unified discrete + continuous Phase E entity handle (ball=2, box=3, crate=4)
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
    assert fits_ball_box is True and fits_crate_box is False

    # E1c STN consistency + negative-cycle detection + SE(2) loop closure on the same unified slate
    consistent, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 1.0, 3.0), (1, 2, 1.0, 3.0), (0, 2, 2.0, 6.0)])
    inconsistent, _ = agent.wm_slate.stn_slate.solve_stn([(0, 1, 2.0, 3.0), (1, 2, 2.0, 3.0), (0, 2, 0.0, 3.5)])
    assert consistent is True and inconsistent is False
    init_p = np.zeros((16, 3), dtype=np.float64)
    init_p[1] = np.array([1.08, 0.05, 0.02])
    init_p[2] = np.array([1.12, 1.08, 0.04])
    edges_p = [
        (0, 1, np.array([1.0, 0.0, 0.0]), 10.0),
        (1, 2, np.array([0.0, 1.0, 0.0]), 10.0),
        (2, 0, np.array([-1.0, -1.0, 0.0]), 10.0),
    ]
    ref_p, res_p = agent.wm_slate.stn_slate.solve_se2_pose_graph(init_p, edges_p)
    assert float(np.linalg.norm(ref_p[2, :2] - np.array([1.0, 1.0]))) < 1e-4
    assert max(res_p) < 1e-4


def test_retired_components_excluded_and_determinism() -> None:
    _set_single_thread()
    src = inspect.getsource(PF)
    # Invariant M7: retired mechanisms must not be implemented/imported in Unified Core v0
    for forbidden in ("class Sparse48", "def sparse48", "ConflictLoopGenerator", "TruthAsEntityPredHead", "InverseCodeMLP"):
        assert forbidden not in src, f"Retired component found in phase_f_core: {forbidden}"

    # Invariant M8: bit-exact determinism across two independent instantiations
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

    assert run_once() == run_once()


if __name__ == "__main__":
    test_open_world_pair_mask_vs_closed_world_bug()
    test_dynamic_entity_and_relation_growth_zero_drift()
    test_defeasible_taxonomic_inheritance_and_sometimes_u()
    test_descaffolded_bocpd_lure_dong_and_self_built_evoi()
    test_reversible_eq_quotient_merge_and_split()
    test_track1c_horn_csp_meta_rules_and_e1c_unified_handle()
    test_retired_components_excluded_and_determinism()
    print("ALL 7 PHASE F / UNIFIED CORE V0 UNIT TESTS PASSED!")
