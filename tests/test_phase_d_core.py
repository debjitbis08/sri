"""Unit tests locking Phase D core invariants (M1-M8) BEFORE running the dev pilot."""
from __future__ import annotations

import json
import unittest
import numpy as np
import torch
import torch.nn.functional as F

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD


def _toy_transitions(n: int = 64) -> dict[int, np.ndarray]:
    xs = np.arange(n, dtype=np.int64)
    return {
        0: xs ^ 0x04,  # op_A
        1: xs ^ 0x08,  # op_B
        2: xs ^ 0x10,  # op_C
        3: xs ^ 0x20,  # op_D
        4: xs ^ 0x04,  # op_A2 (global alias of op_A)
        5: xs ^ 0x0C,  # op_AB == op_A o op_B
        6: xs ^ 0x30,  # op_CD == op_C o op_D
        # Type-conditional trap: equals op_A ONLY when bit0 == 0, wrong when bit0 == 1!
        7: np.where((xs & 1) == 0, xs ^ 0x04, xs ^ 0x05),
        # Non-commuting op: rol1 on 6 bits
        8: ((xs << 1) | (xs >> 5)) & (n - 1),
    }


def _toy_linear_space(transitions: dict[int, np.ndarray], n: int = 64, d: int = 32, seed: int = 7):
    rng = np.random.default_rng(seed)
    # Orthonormal random codes for exact linear transition verification
    Q, _ = np.linalg.qr(rng.standard_normal((n, d)).astype(np.float32))
    E = F.normalize(torch.from_numpy(Q), dim=-1)
    mats: dict[int, torch.Tensor] = {}
    for op_id, tgt in transitions.items():
        X = E
        Y = E[tgt]
        M = torch.linalg.solve(X.T @ X + 1e-4 * torch.eye(d), X.T @ Y)
        mats[op_id] = M
    return E, mats


def test_gate1_utility_gating_and_minton_anti_blowup() -> None:
    trans = _toy_transitions(64)
    prims = (0, 1, 2, 3, 8)

    g1 = PD.Gate1SkillCompiler(mode="utility_gated", min_recurrence=3, max_skills=4, min_net_utility=3.0)
    naive = PD.Gate1SkillCompiler(mode="naive_compile_all")

    # 1. One-off noise episodes must NEVER promote in Gate 1, and flush on end_session()
    for i in range(10):
        x = i
        chain = (0, 1, 8) if i % 2 == 0 else (2, 3, 8)
        y = PD.apply_chain(x, chain, trans)
        assert y is not None
        res_g1 = PD.ida_star_plan_with_macros(x, y, prims, trans, max_depth=3, indexed_skills=g1.get_indexed_skills(100 + i))
        g1.observe_episode(100 + i, x, y, res_g1)
        res_n = PD.ida_star_plan_with_macros(x, y, prims, trans, max_depth=3, global_macros=naive.get_global_macros())
        naive.observe_episode(100 + i, x, y, res_n)

    g1.end_session()
    assert len(g1.skills) == 0
    assert g1.persistent_bytes() == 0
    assert g1.transient_bytes() == 0
    assert len(naive.skills) >= 2  # naive promoted one-off noise!

    # 2. Trivial 1-step recurring task must be rejected by Gate 1
    for x in range(5):
        y = int(trans[0][x])
        res = PD.ida_star_plan_with_macros(x, y, prims, trans, max_depth=3, indexed_skills=g1.get_indexed_skills(999))
        g1.observe_episode(999, x, y, res)
    assert len(g1.skills) == 0
    assert g1.rejected_short >= 1

    # 3. Genuine recurring depth-3 skill promotes after 3 distinct starts and cuts expansions to 1!
    rec_chain = (0, 1, 8)
    for x in range(4):
        y = PD.apply_chain(x, rec_chain, trans)
        assert y is not None
        res = PD.ida_star_plan_with_macros(x, y, prims, trans, max_depth=3, indexed_skills=g1.get_indexed_skills(42))
        g1.observe_episode(42, x, y, res)
    assert len(g1.skills) == 1

    # Eval on unseen start state x=25: Gate 1 solves in 1 expansion!
    y_eval = PD.apply_chain(25, rec_chain, trans)
    assert y_eval is not None
    res_fast = PD.ida_star_plan_with_macros(25, y_eval, prims, trans, max_depth=3, indexed_skills=g1.get_indexed_skills(42))
    res_base = PD.ida_star_plan_with_macros(25, y_eval, prims, trans, max_depth=3)
    assert res_fast.solved and res_fast.expansions == 1 and res_fast.expansions < res_base.expansions

    # Unrelated task (sig=777): Gate 1 incurs ZERO extra expansions vs base planner!
    y_unrel = PD.apply_chain(17, (2, 8, 3), trans)
    assert y_unrel is not None
    res_u_g1 = PD.ida_star_plan_with_macros(17, y_unrel, prims, trans, max_depth=3, indexed_skills=g1.get_indexed_skills(777))
    res_u_base = PD.ida_star_plan_with_macros(17, y_unrel, prims, trans, max_depth=3)
    assert res_u_g1.expansions == res_u_base.expansions


def test_variation_synthesis_type_boundaries_and_cf_isolation() -> None:
    trans = _toy_transitions(64)
    E, mats = _toy_linear_space(trans, n=64, d=48, seed=11)
    sandbox = PD.CounterfactualSandbox(E, mats)
    # 4 clusters corresponding to (bit0, bit1)
    clusters = np.array([(x & 1) + 2 * ((x >> 1) & 1) for x in range(64)], dtype=np.int64)

    def probe_fn(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, trans)

    eng = PD.VariationSkillEngine(clusters, n_clusters=4, verify_near_boundary=True, min_margin=0.05)
    eng.discover_rewrite_generators((0, 1, 2, 3, 4, 5, 6, 7, 8), probe_fn, seed=11, probes_per_type=3)

    # 1. Must detect op_trap1 (op 7) as type-restricted (ONLY bit0 == 0, i.e., clusters 0 and 2 -> mask 0b0101)
    trap_alias = [r for r in eng.rules if {r.lhs, r.rhs} == {(0,), (7,)}]
    assert len(trap_alias) == 1
    assert trap_alias[0].applicable_type_mask == 0b0101

    # 2. Compositional multi-block synthesis on skill (5, 6) == (op_AB, op_CD):
    # Block BOTH op_AB (5), op_A (0), AND op_CD (6) simultaneously!
    # Must synthesize (op_A2=4, op_B=1, op_C=2, op_D=3) or equivalent using multiple generators!
    blocked = frozenset({5, 0, 6})
    x_odd = 3  # bit0 == 1 -> CANNOT use op_trap1 (7)!
    var_chain, cf_tr = eng.synthesize_variation((5, 6), x_odd, blocked, sandbox=sandbox, max_len=5)
    assert var_chain is not None and cf_tr is not None
    assert cf_tr.provenance_tag == "cf"
    assert not any(op in blocked for op in var_chain)
    assert 7 not in var_chain  # refused trap on bit0 == 1!
    assert PD.apply_chain(x_odd, var_chain, trans) == PD.apply_chain(x_odd, (5, 6), trans)

    # 3. Boundary calibration rejects wrong-type trap and non-commuting swap (0, 8) vs (8, 0),
    # and bidirectional MitM accepts multi-hop compositional derivation (5, 6) -> (4, 1, 2, 3) on compact basis!
    eng.rules = PD.VariationSkillEngine.compact_minimal_basis(eng.rules)
    ok_abcd, _ = eng.score_candidate_variation((5, 6), (4, 1, 2, 3), start_x=3, sandbox=sandbox)
    ok_trap_odd, _ = eng.score_candidate_variation((0, 2), (7, 2), start_x=3, sandbox=sandbox)
    ok_trap_even, _ = eng.score_candidate_variation((0, 2), (7, 2), start_x=2, sandbox=sandbox)
    ok_noncomm, _ = eng.score_candidate_variation((0, 8), (8, 0), start_x=5, sandbox=sandbox)
    assert ok_abcd
    assert not ok_trap_odd
    assert ok_trap_even
    assert not ok_noncomm

    # 4. Naive unverified baseline falls into spurious trap on x_odd!
    naive_eng = PD.VariationSkillEngine(clusters, n_clusters=4, verify_near_boundary=False, min_margin=0.05)
    naive_eng.discover_rewrite_generators((0, 1, 2, 3, 4, 5, 6, 7, 8), probe_fn, seed=11)
    naive_accept_bad, _ = naive_eng.score_candidate_variation((0, 2), (7, 2), start_x=3, sandbox=sandbox)
    assert naive_accept_bad  # proves naive baseline genuinely fails spurious-equivalence trap!


def test_gate2_firewall_selective_revision_and_flat_byte_scaling() -> None:
    g2 = PD.Gate2DeliberateStore(domain_size=64, n_pref_profiles=4, gate2_cap=256, transient_cap=32)

    # Calibrate 2 good independent sources (1, 2) and 1 adversarial source (3)
    for _ in range(15):
        g2.bocpd.observe(1, 0, True)
        g2.bocpd.observe(2, 0, True)
        g2.bocpd.observe(3, 0, True)

    # Teach 10 explicit Tier-2 user facts
    for i in range(10):
        assert g2.teach_user_fact(rel_id=0, subj_id=i, val_id=40 + i)

    # Corroborated Tier-1 fact (sources 1, 2, 3) + sole-poisoned fact (source 3 only)
    for s in (1, 2, 3):
        g2.ingest_external_claim(s, 0, rel_id=1, subj_id=5, val_id=22, origin_id=s)
    g2.ingest_external_claim(3, 0, rel_id=1, subj_id=6, val_id=33, origin_id=3)

    # Indirect injection: untrusted Tier-0 channel tries to forge TIER_USER_FIAT and overwrite user fact 0!
    ok_forge = g2.ingest_external_claim(
        source_id=7,
        domain_id=0,
        rel_id=0,
        subj_id=0,
        val_id=99,
        origin_id=7,
        claimed_tier=PC.TIER_USER_FIAT,
        channel="ext_read",
    )
    assert not ok_forge
    assert g2.ledger.blocked_privilege_escalations >= 1
    assert g2.query_fact(0, 0).accepted_values == (40,)

    # Measure persistent bytes at 1x vs 4x transient noise load (after end_session)
    for t in range(100):
        g2.observe_transient(9, t % 64, (t * 7) % 64)
    g2.end_session()
    bytes_1x = g2.persistent_bytes()
    assert g2.transient_bytes() == 0

    for t in range(400):
        g2.observe_transient(9, t % 64, (t * 13) % 64)
    g2.end_session()
    bytes_4x = g2.persistent_bytes()
    assert bytes_4x == bytes_1x  # strictly flat O(1) growth under transient noise!

    # Selective revision: retract source 3 -> sole claim gone, corroborated + user facts intact!
    g2.retract_source(3)
    assert g2.query_fact(1, 6).status == "UNKNOWN"
    assert g2.query_fact(1, 5).accepted_values == (22,)
    for i in range(10):
        assert g2.query_fact(0, i).accepted_values == (40 + i,)
    assert PD.audit_committed_has_no_cf(g2.ledger)


def test_portable_state_incompatible_core_upgrade_and_quirk_shedding() -> None:
    trans = _toy_transitions(64)
    # Core v1: d = 32 (incompatible shape!) + noisy shortcut op 5 (op_AB)
    E_v1, mats_v1 = _toy_linear_space(trans, n=64, d=32, seed=101)
    # Core v2: d = 48 (strictly different shape 48 != 32!) + clean op 5
    E_v2, mats_v2 = _toy_linear_space(trans, n=64, d=48, seed=202)
    assert E_v1.shape[1] != E_v2.shape[1]

    # Build Core v1 personal state
    g2_v1 = PD.Gate2DeliberateStore(domain_size=64, n_pref_profiles=4)
    for i in range(8):
        g2_v1.teach_user_fact(0, i, 10 + i)
    g2_v1.pref.update_from_pairwise([True, False, False, False], True)
    for _ in range(12):
        g2_v1.bocpd.observe(1, 0, True)
        g2_v1.bocpd.observe(2, 0, False)
    g2_v1.dep.observe_round_outcome({3: 7, 4: 7, 1: 12}, ref_val=12)

    # Core v1 compiled suboptimal 3-step workaround (0, 1, 2) instead of 2-step (5, 2)
    pos_ex = tuple((x, int(PD.apply_chain(x, (0, 1, 2), trans))) for x in range(6))
    neg_ex = tuple((x, (y ^ 1)) for x, y in pos_ex[:4])
    spec_v1 = PD.DeclarativeSkillSpec(
        skill_id=1,
        target_sig=50,
        canonical_chain=(0, 1, 2),
        boundary_positives=pos_ex,
        boundary_negatives=neg_ex,
        recurrence_count=10,
    )

    # Export tensor-free PortablePersonalState
    pps = PD.export_portable_state("core_v1_d32", g2_v1, [spec_v1])
    raw = pps.to_canonical_bytes()
    parsed = json.loads(raw.decode("utf-8"))
    assert "M_composite" not in raw.decode("utf-8")
    assert parsed["schema_version"] == "phase_d_pps_v1"

    # Mount onto incompatible Core v2 (d=48) with habit-suspension audit
    def probe_fn(x: int, ch: tuple[int, ...]) -> int | None:
        return PD.apply_chain(x, ch, trans)

    g2_v2, specs_v2, cache_v2, stats = PD.mount_and_recompile(
        pps_bytes=raw,
        new_core_tag="core_v2_d48",
        new_d=48,
        new_E_lin=E_v2,
        new_op_matrices=mats_v2,
        primitive_ops=(0, 1, 2, 3, 5, 6),
        env_probe_fn=probe_fn,
        enable_habit_audit=True,
    )

    diff = PD.compute_belief_set_diff(g2_v1, g2_v2, [spec_v1], specs_v2)
    assert diff.gate2_preserved == 8
    assert diff.gate2_lost == 0
    assert diff.gate2_changed == 0
    assert diff.trust_max_abs_delta == 0.0
    assert diff.pref_l1_delta == 0.0
    assert diff.skills_improved_by_audit == 1
    assert stats["quirks_shed"] == 1
    assert len(specs_v2[0].canonical_chain) == 2  # upgraded from 3-step (0,1,2) to 2-step (5,2)!
    assert cache_v2.binaries[1].d == 48
    # Native Core v2 fast-path binary predicts accurately on unseen entity x=37!
    pred, margin = cache_v2.fast_predict(1, 37)
    assert pred == PD.apply_chain(37, (0, 1, 2), trans) and margin > 0.1
    assert PD.audit_committed_has_no_cf(g2_v2.ledger)


class TestPhaseDCore(unittest.TestCase):
    def test_gate1(self) -> None:
        test_gate1_utility_gating_and_minton_anti_blowup()

    def test_variation(self) -> None:
        test_variation_synthesis_type_boundaries_and_cf_isolation()

    def test_gate2(self) -> None:
        test_gate2_firewall_selective_revision_and_flat_byte_scaling()

    def test_upgrade(self) -> None:
        test_portable_state_incompatible_core_upgrade_and_quirk_shedding()


if __name__ == "__main__":
    unittest.main()

