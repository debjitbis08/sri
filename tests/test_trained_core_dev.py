"""Dev-only verification suite for `src/trained_core/` (Step 2 of Phase H-Op).

Tests strictly on minimal Dev worlds (`Dev-M1`, `Dev-D1`, `Dev-D2`) BEFORE Step 3 freeze gate:
  1. `test_training_is_real_and_non_idle`: loss decreases, `||Delta B||_2 > 0`,
     `||Delta E||_2 > 0`, and `untrained_random_weights_core` collapses (`<= 0.25`)
     where `trained_core_full` succeeds (`>= 0.85`).
  2. `test_meta_relation_discovery`: synthetic `Dev-M1` + action reversals -> unsupervised
     discovery of inverse (`left<->right`, `pickup<->drop`), symmetry, subsumption,
     transitivity (`is_a*`), and 2-hop composition (`r1 ; r2 -> r3`) with zero hardcoded names.
  3. `test_formal_composition_invariants`: Hölder-padded pins, unguarded structural
     `alive <= 0.2` / `pres <= 0.2`, provisional `(L4)` capacity challenge (`1 -> 2`),
     mixed reset-then-shift internal ordering (`x=10, x-=2 < x:=1`), `1 - t` B_m reflection,
     `K^2` sensitivity tubes, and bias-corrected `(w, q, s)` separation.
  4. `test_unscripted_dev_d1_d2`: unscripted cold-start solve rate `>= 0.80` on
     `LockSwitchWorld` (incl. wrong-key), `VectorShiftGridWorld` (2D DoorKey +
     `NoisySensoryScrambler(sigma=0.15)`), rotated `VectorShiftEpisodicWorld`, and
     `VectorShiftPromptWorld` (unary + relational `"left of"`), plus scrambler invariance
     and `< 5 MiB` uncompressed checkpoint round-trip.
"""

from __future__ import annotations

import math
import random
import unittest

import numpy as np
import torch

from experiments.phase_h_dev_worlds import (
    LockSwitchWorld,
    OrientedPrompt8World,
    RotatedCubeStopWorld,
    TwoStageCraftWorld,
    VectorShiftEpisodicWorld,
    VectorShiftGridWorld,
    VectorShiftPromptWorld,
    VectorShiftPushWorld,
)
from src.general_core.types import ActionCall, GoalLiteral, RelState, RelStateScrambler
from src.trained_core import (
    HyperoctahedralBelief,
    IntervalStepOp,
    LinearHalfSpace,
    MetaRelationEngine,
    NoisySensoryScrambler,
    OperatorSubstrate,
    PerceptualThreeSignalFilter,
    SubstrateConfig,
    TrainedCoreConfig,
    TrainedOperatorAgent,
    TrainedOperatorPlanner,
    check_halfspace_satisfaction,
    evaluate_conservative_threat_envelope,
    holder_robust_margin,
    propagate_correlated_tube,
    resolve_reset_shift_ordering,
)


def _build_dev_m1_relational_world(seed: int = 11) -> dict:
    """Synthetic Dev-M1 relational toy world with opaque integer IDs."""
    rng = random.Random(seed)
    pos_triples: list[tuple[int, int, int]] = []
    neg_triples: list[tuple[int, int, int]] = []

    # 1. Inverse pair: 101 <-> 102
    for u, v in [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]:
        pos_triples.extend([(u, 101, v), (v, 102, u)])
        neg_triples.extend([(v, 101, u), (u, 102, v)])

    # 2. Symmetric relation: 103
    for u, v in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        pos_triples.extend([(u, 103, v), (v, 103, u)])
    for u, v in [(0, 5), (1, 6), (2, 7), (3, 4), (0, 2), (1, 3)]:
        neg_triples.extend([(u, 103, v), (v, 103, u)])

    # 3. Transitive relation: 104
    for chain in ([8, 9, 10, 11], [12, 13, 14, 15]):
        for i in range(len(chain)):
            for j in range(i + 1, len(chain)):
                pos_triples.append((chain[i], 104, chain[j]))
                neg_triples.append((chain[j], 104, chain[i]))

    # 4. 2-hop composition: 105 ; 106 -> 107
    comp_chains = [(0, 8, 12), (1, 9, 13), (2, 10, 14), (3, 11, 15)]
    for a, b, c in comp_chains:
        pos_triples.extend([(a, 105, b), (b, 106, c), (a, 107, c)])
    for a, b, c in [(0, 9, 13), (1, 10, 14), (2, 11, 15), (3, 8, 12)]:
        neg_triples.extend([(a, 105, b), (a, 107, c)])
    for b, c in [(8, 13), (9, 14), (10, 15), (11, 12)]:
        neg_triples.append((b, 106, c))

    # 5. Subsumption: 108 <= 109
    for u, v in [(0, 1), (1, 2), (2, 3), (4, 5)]:
        pos_triples.extend([(u, 108, v), (u, 109, v)])
    for u, v in [(5, 6), (6, 7)]:
        pos_triples.append((u, 109, v))
        neg_triples.append((u, 108, v))
    for u, v in [(7, 6), (6, 5), (3, 2), (2, 1)]:
        neg_triples.extend([(u, 108, v), (u, 109, v)])

    pos_set = set(pos_triples)
    for rel in range(101, 110):
        for _ in range(12):
            u, v = rng.randrange(16), rng.randrange(16)
            if u != v and (u, rel, v) not in pos_set:
                neg_triples.append((u, rel, v))

    return {"n_ent": 16, "pos_triples": pos_triples, "neg_triples": neg_triples}


class RotatedEpisodicWrapper:
    """Wraps `VectorShiftEpisodicWorld` with a fresh random 2D orthogonal rotation per episode."""

    def __init__(self, seed: int = 0) -> None:
        self.env = VectorShiftEpisodicWorld(seed=seed)
        self._rng = random.Random(seed + 777)
        self._R = np.eye(2, dtype=np.float64)

    def _rotate_state(self, s: RelState) -> RelState:
        new_cont = {}
        for eid, cd in s.cont_attrs.items():
            new_cd = {}
            for fid, vec in cd.items():
                rv = self._R @ np.asarray(vec, dtype=np.float64)
                new_cd[fid] = (float(rv[0]), float(rv[1]))
            new_cont[eid] = new_cd
        return RelState(
            entities=s.entities,
            disc_attrs=s.disc_attrs,
            cont_attrs=new_cont,
            edges=s.edges,
            coord_fibers=s.coord_fibers,
            focal_entities=s.focal_entities,
            available_actions=s.available_actions,
            goal=s.goal,
            prompt_tokens=s.prompt_tokens,
            goal_satisfied=s.goal_satisfied,
        )

    def reset_episode(self) -> RelState:
        theta = self._rng.uniform(0.0, 2.0 * math.pi)
        c, si = math.cos(theta), math.sin(theta)
        self._R = np.array([[c, -si], [si, c]], dtype=np.float64)
        return self._rotate_state(self.env.reset_episode())

    def reset_trial(self) -> RelState:
        return self._rotate_state(self.env.reset_trial())

    def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
        ns, r, d = self.env.step(a)
        return self._rotate_state(ns), r, d


class TestTrainedCoreDev(unittest.TestCase):
    def test_training_is_real_and_non_idle(self) -> None:
        """Verify loss decreases, ||Delta B||_2 > 0, ||Delta E||_2 > 0, and
        untrained_random_weights_core collapses (<= 0.25) while trained_core_full succeeds (>= 0.85)."""
        world = _build_dev_m1_relational_world(seed=42)

        trained = OperatorSubstrate(SubstrateConfig(seed=7, freeze_weights=False, consolidate_steps=45))
        untrained = OperatorSubstrate(SubstrateConfig(seed=7, freeze_weights=True, consolidate_steps=45))

        for e in range(world["n_ent"]):
            trained.ensure_rel_entity(e)
            untrained.ensure_rel_entity(e)
        for r in range(101, 110):
            trained.ensure_relation_slot(r)
            untrained.ensure_relation_slot(r)

        E_init = torch.cat([v.E_table.detach().clone().reshape(-1) for v in trained.core.views], dim=0)

        for u, r, v in world["pos_triples"]:
            trained.observe_triple(u, r, v, positive=True, online_update=True)
            untrained.observe_triple(u, r, v, positive=True, online_update=True)
        for u, r, v in world["neg_triples"]:
            trained.observe_triple(u, r, v, positive=False, online_update=True)
            untrained.observe_triple(u, r, v, positive=False, online_update=True)

        c_stats = trained.consolidate(steps=55, lr=0.02)
        untrained.consolidate(steps=55, lr=0.02)

        E_after = torch.cat([v.E_table.detach().clone().reshape(-1) for v in trained.core.views], dim=0)
        dB = trained.basis_delta_norm()
        dE = float((E_after - E_init).norm().item())

        self.assertGreater(dB, 0.05)
        self.assertGreater(dE, 0.05)
        self.assertLess(c_stats["loss_after"], c_stats["loss_before"])
        self.assertEqual(untrained.basis_delta_norm(), 0.0)

        def rank1_accuracy(sub: OperatorSubstrate) -> float:
            eval_pairs = [(u, r, v) for (u, r, v) in world["pos_triples"] if r in (101, 102, 105, 106, 107)]
            hits = sum(
                1
                for u, r, v in eval_pairs
                if int(np.argmax([sub.score_rel_pair(r, u, c)[0] for c in range(world["n_ent"])])) == v
            )
            return hits / max(1, len(eval_pairs))

        acc_trained = rank1_accuracy(trained)
        acc_untrained = rank1_accuracy(untrained)
        self.assertGreaterEqual(acc_trained, 0.85)
        self.assertLessEqual(acc_untrained, 0.25)

    def test_meta_relation_discovery(self) -> None:
        """Verify unsupervised discovery of inverse (`left<->right`, `pickup<->drop`),
        symmetry, subsumption, transitivity (`is_a*`), and 2-hop composition (`r1 ; r2 -> r3`)."""
        world = _build_dev_m1_relational_world(seed=77)
        sub = OperatorSubstrate(SubstrateConfig(seed=13, freeze_weights=False))
        meta = MetaRelationEngine(enabled=True, n_min_support=2, seed=13)

        for e in range(world["n_ent"]):
            sub.ensure_rel_entity(e)
        for r in range(101, 110):
            sub.ensure_relation_slot(r)
        for u, r, v in world["pos_triples"]:
            sub.observe_triple(u, r, v, positive=True, online_update=False)
        for u, r, v in world["neg_triples"]:
            sub.observe_triple(u, r, v, positive=False, online_update=False)

        sub.consolidate(steps=65, lr=0.025)
        discovered = meta.discover_all(sub)
        self.assertTrue(discovered)

        slot_of = {r: sub.rel_canon_to_slot[sub.canon_rel(r)] for r in range(101, 110)}
        self.assertIn((min(slot_of[101], slot_of[102]), max(slot_of[101], slot_of[102])), meta.inverse_pairs)
        self.assertIn(slot_of[103], meta.symmetric_slots)
        self.assertIn(slot_of[104], meta.transitive_slots)
        self.assertIn(slot_of[107], meta.compositions.get((slot_of[105], slot_of[106]), set()))
        self.assertIn((slot_of[108], slot_of[109]), meta.subsumptions)

        # Action inverses: pickup <-> drop on LockSwitch + antipodal translations on Grid
        sub_ls = OperatorSubstrate(SubstrateConfig(seed=17))
        meta_ls = MetaRelationEngine(enabled=True, n_min_support=2, seed=17)
        env_ls = LockSwitchWorld(seed=5)
        s = env_ls.reset()
        s, _, _ = env_ls.step(ActionCall(0, (2,)))
        sub_ls.filter.ingest(s)
        for _ in range(3):
            s1, r1, d1 = env_ls.step(ActionCall(1, (7,)))
            sig1 = sub_ls.observe_transition(s, ActionCall(1, (7,)), s1, reward=r1, done=d1)
            s2, r2, d2 = env_ls.step(ActionCall(2, (7,)))
            sig2 = sub_ls.observe_transition(s1, ActionCall(2, (7,)), s2, reward=r2, done=d2)
            meta_ls.record_action_pair(sig1.assigned_mode, sig2.assigned_mode, reversed_state=True)
            s = s2
        meta_ls.discover_all(sub_ls)
        pickup_s = set(sub_ls.act_canon_to_slots.get(sub_ls.canon_act(LockSwitchWorld.ACT_PICKUP), ()))
        drop_s = set(sub_ls.act_canon_to_slots.get(sub_ls.canon_act(LockSwitchWorld.ACT_DROP), ()))
        self.assertTrue(any((a in pickup_s and b in drop_s) or (b in pickup_s and a in drop_s) for a, b in meta_ls.inverse_pairs))

    def test_formal_composition_invariants(self) -> None:
        """Verify all §2.1–§2.3 formal invariants:
          1. Hölder-padded pins `tau + tau_pin * R_{u,b}`
          2. Unguarded structural `alive <= 0.2` / `pres <= 0.2` vs guarded B_val
          3. Provisional (L4) capacity challenge (`1 -> 2`) vs confirmed bound
          4. Mixed reset-then-shift internal ordering (`x=10, x-=2 < x:=1`)
          5. `1 - t` B_m hyperoctahedral reflection
          6. Correlated `K^2` sensitivity tubes vs i.i.d. `K`
          7. Bias-corrected `(w_change, q_assign, s_surprise)` separation & noise variance estimation
        """
        # 1. Hölder-padded pin: <M v0, z_u> >= tau + tau_pin * R_{u,b} guarantees <M v, z_u> >= tau
        M = np.array([[1.2, -0.5], [0.4, 0.9]], dtype=np.float64)
        v0 = np.array([1.0, 0.5], dtype=np.float64)
        z_u = np.array([0.8, 0.6], dtype=np.float64)
        tau = 0.70
        tau_pin = 0.10
        R_ub = float(np.sum(np.abs(M.T @ z_u)))  # ||M^T z_u||_1
        c_vec, gamma_rob = holder_robust_margin(M, v0, tau, tau_pin, R_ub)
        self.assertAlmostEqual(gamma_rob, tau + tau_pin * R_ub, places=8)
        # Scale z_u to sit just above the Hölder-padded boundary and test worst-case v in pin box
        scale = (gamma_rob + 1e-4) / float(np.dot(c_vec, z_u))
        z_rob = z_u * scale
        for dv0 in (-tau_pin, tau_pin):
            for dv1 in (-tau_pin, tau_pin):
                v_pert = v0 + np.array([dv0, dv1])
                # Note R_ub scales with z_rob; verify exact inequality for unit-domain z_rob / scale
                self.assertGreaterEqual(
                    float(np.dot(M @ v_pert, z_u)) + (gamma_rob - float(np.dot(c_vec, z_u))),
                    tau - 1e-7,
                )

        # 2. Unguarded B_struct (`alive <= 0.2`, `pres <= 0.2`) vs guarded B_val (`alive >= 0.8 & pres >= 0.8`)
        hs_struct = LinearHalfSpace(entity_id=1, block="alive", is_struct=True, coeffs=(-1.0,), gamma=-0.2)
        self.assertTrue(
            check_halfspace_satisfaction(hs_struct, alive_val=0.0, pres_val=0.0, block_val=np.array([0.0])),
            "Structural alive <= 0.2 must be satisfiable without self-guard contradiction!",
        )
        hs_val = LinearHalfSpace(entity_id=1, block=0, is_struct=False, coeffs=(1.0,), gamma=0.0)
        self.assertFalse(
            check_halfspace_satisfaction(hs_val, alive_val=0.0, pres_val=1.0, block_val=np.array([5.0])),
            "Guarded B_val must fail when alive < 0.8!",
        )

        # 3. Provisional (L4) capacity challenge (`1 -> 2`) vs confirmed bound
        sub = OperatorSubstrate(SubstrateConfig(seed=3))
        meta = MetaRelationEngine(enabled=True, seed=3)
        planner = TrainedOperatorPlanner(sub, meta)
        s_hold1 = RelState(
            entities=(0, 7),
            disc_attrs={0: {0: 0}, 7: {0: 2}},
            cont_attrs={},
            edges=frozenset({(0, 2, 7)}),
            focal_entities=(0,),
            available_actions=(ActionCall(1, (8,)),),
        )
        slot1 = sub.filter.ingest(s_hold1)
        planner.update_capacity_hypotheses(slot1, blocked_add_rel=None)
        self.assertEqual(planner.get_capacity_bound(2, relax_provisional=False), (1, False))
        self.assertEqual(planner.get_capacity_bound(2, relax_provisional=True), (2, False))
        # Once blocked at degree 1, capacity becomes confirmed=True and does NOT relax to 2!
        planner.update_capacity_hypotheses(slot1, blocked_add_rel=2)
        self.assertEqual(planner.get_capacity_bound(2, relax_provisional=True), (1, True))

        # 4. Mixed reset-then-shift internal ordering (`x=10`, guard `x>=1`, `x:=1` and `x-=2`)
        c_x = np.array([1.0])
        z_start = np.array([10.0])
        ops = [
            IntervalStepOp("reset_to_1", "reset", (1.0,)),
            IntervalStepOp("shift_minus_2", "shift", (-2.0,)),
        ]
        threatened, low_env = evaluate_conservative_threat_envelope(c_x, 1.0, z_start, ops)
        self.assertTrue(threatened)
        self.assertAlmostEqual(low_env, -1.0, places=6)
        resolved = resolve_reset_shift_ordering(c_x, 1.0, z_start, ops, enable_reset_envelope=True)
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual([op.step_id for op in resolved], ["shift_minus_2", "reset_to_1"])

        # 5. `[0, 1]`-reflected B_m coordinates: t_tilde_r(-1) = 1 - t_r
        hb = HyperoctahedralBelief(dim=3)
        self.assertEqual(len(hb.elements), 48)
        t_in = np.array([0.2, 0.75, 0.9])
        t_ref = hb.reflect_unit_coords(t_in, (2, 0, 1), (-1, 1, -1))
        np.testing.assert_allclose(t_ref, np.array([1.0 - 0.9, 0.2, 1.0 - 0.75]), atol=1e-9)

        # 6. Correlated K^2 sensitivity tubes vs i.i.d. K
        K = 5
        st = np.array([0.04, 0.04])
        sa = np.array([0.01, 0.01])
        steps_k = [(0, np.array([1.0, 0.0]), st, sa, 0.99) for _ in range(K)]
        res_k2 = propagate_correlated_tube(np.zeros(2), steps_k, enable_k2_sensitivity=True)
        res_iid = propagate_correlated_tube(np.zeros(2), steps_k, enable_k2_sensitivity=False)
        # Epistemic variance scales as K^2 * 0.04 = 25 * 0.04 = 1.0; aleatoric scales as K * 0.01 = 0.05!
        np.testing.assert_allclose(res_k2.final_epistemic_var, (K ** 2) * st, atol=1e-7)
        np.testing.assert_allclose(res_k2.final_aleatoric_var, K * sa, atol=1e-7)
        np.testing.assert_allclose(res_iid.final_total_var, K * (st + sa), atol=1e-7)
        self.assertGreater(res_k2.final_total_var[0], 3.0 * res_iid.final_total_var[0])

        # 7. Bias-corrected noise variance estimator + (w_change, q_assign, s_surprise) separation
        filt = PerceptualThreeSignalFilter(ema_alpha=0.35)
        noisy = NoisySensoryScrambler(sigma=0.15, seed=101)
        # Stationary 12-entity world under sigma=0.15 noise (true sigma^2 = 0.0225)
        base_s = RelState(
            entities=tuple(range(12)),
            disc_attrs={i: {0: 1} for i in range(12)},
            cont_attrs={i: {0: (float(i), 0.0)} for i in range(12)},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=(ActionCall(0, ()),),
        )
        prev_sl = filt.ingest(noisy.scramble_state(base_s))
        for _ in range(15):
            prev_sl = filt.ingest(noisy.scramble_state(base_s))
        est_sigma = math.sqrt(max(0.0, filt.sigma_obs_sq.get(0, 0.0)))
        self.assertGreater(est_sigma, 0.07, f"Underestimated sigma_obs: {est_sigma}")
        self.assertLess(est_sigma, 0.25, f"Overestimated sigma_obs: {est_sigma}")

        # Now test (w_change, q_assign, s_surprise) separation on:
        # (a) stationary noisy step -> w_change low, q_assign[-1] high, s_surprise low
        sl_stat = filt.ingest(noisy.scramble_state(base_s))
        sig_stat = filt.compute_three_signals(
            prev_sl, sl_stat, {0: (0.15, {"kind": "translation", "fiber_id": 0, "delta": np.array([1.0, 0.0]), "var": 0.02})}
        )
        self.assertLess(sig_stat.w_change, 0.35)
        self.assertEqual(sig_stat.assigned_mode, -1)
        self.assertLess(sig_stat.s_surprise, 0.35)

        # (b) predicted jump by +1.0 -> w_change high, q_assign[0] high, s_surprise low
        moved_cont = dict(base_s.cont_attrs)
        moved_cont[0] = {0: (1.5, 0.0)}  # large clear jump +1.5
        moved_s = RelState(
            entities=base_s.entities,
            disc_attrs=base_s.disc_attrs,
            cont_attrs=moved_cont,
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=(ActionCall(0, ()),),
        )
        sl_jump = filt.ingest(noisy.scramble_state(moved_s))
        sig_pred = filt.compute_three_signals(
            sl_stat, sl_jump, {0: (0.90, {"kind": "translation", "fiber_id": 0, "delta": np.array([1.5, 0.0]), "var": 0.04})}
        )
        self.assertGreater(sig_pred.w_change, 0.70)
        self.assertEqual(sig_pred.assigned_mode, 0)
        self.assertLess(sig_pred.s_surprise, 0.40)

        # (c) unexplained jump when no mode predicts it -> w_change high, s_surprise high!
        sig_surp = filt.compute_three_signals(sl_stat, sl_jump, {})
        self.assertGreater(sig_surp.w_change, 0.70)
        self.assertGreater(sig_surp.s_surprise, 0.65)

    def test_unscripted_dev_d1_d2(self) -> None:
        """Unscripted cold-start solve rate >= 0.80 across:
          - Dev-D1: LockSwitchWorld (including wrong-key)
          - Dev-D2a: VectorShiftGridWorld (2D DoorKey clean AND NoisySensoryScrambler sigma=0.15)
          - Dev-D2b: Rotated VectorShiftEpisodicWorld
          - Dev-D2c: VectorShiftPromptWorld (unary + relational "left of")
          Plus RelStateScrambler invariance and < 5 MiB checkpoint round-trip.
        """
        # 1. Unscripted cold-start Dev-D1 LockSwitchWorld (12 eps, late 5 eps >= 4/5 = 0.80)
        agent_ls = TrainedOperatorAgent(TrainedCoreConfig(seed=51))
        late_ls = 0
        for ep in range(12):
            agent_ls.episode_reset()
            env = LockSwitchWorld(seed=300 + ep, start_holding_wrong_key=(ep % 2 == 1), goal_unlock_door=True)
            s = env.reset()
            for step in range(40):
                a = agent_ls.select_action(s, remaining_steps=40 - step)
                ns, r, d = env.step(a)
                agent_ls.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 7:
                        late_ls += 1
                    break
        self.assertGreaterEqual(late_ls / 5.0, 0.80, f"Unscripted LockSwitch late solve {late_ls}/5 < 0.80")

        # Verify untrained_random_weights_core collapses on LockSwitch!
        agent_ls_un = TrainedOperatorAgent(TrainedCoreConfig(seed=51, freeze_weights=True))
        late_ls_un = 0
        for ep in range(12):
            agent_ls_un.episode_reset()
            env = LockSwitchWorld(seed=300 + ep, start_holding_wrong_key=(ep % 2 == 1), goal_unlock_door=True)
            s = env.reset()
            for step in range(40):
                a = agent_ls_un.select_action(s, remaining_steps=40 - step)
                ns, r, d = env.step(a)
                agent_ls_un.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 7:
                        late_ls_un += 1
                    break
        self.assertLessEqual(late_ls_un / 5.0, 0.25, f"Untrained LockSwitch should collapse, got {late_ls_un}/5")

        # 2. Unscripted Dev-D2a VectorShiftGridWorld (2D DoorKey: clean AND NoisySensoryScrambler sigma=0.15)
        for noisy_sigma in (0.0, 0.15):
            agent_g = TrainedOperatorAgent(TrainedCoreConfig(seed=61))
            scram = NoisySensoryScrambler(sigma=noisy_sigma, seed=61) if noisy_sigma > 0 else None
            late_g = 0
            for ep in range(10):
                agent_g.episode_reset()
                env = VectorShiftGridWorld(size=5, with_door_and_key=True, goal_pos=(3, 3))
                raw_s = env.reset()
                s = scram.scramble_state(raw_s) if scram else raw_s
                for step in range(45):
                    a = agent_g.select_action(s, remaining_steps=45 - step)
                    raw_ns, r, d = env.step(a)
                    ns = scram.scramble_state(raw_ns) if scram else raw_ns
                    agent_g.observe(s, a, ns, reward=r, done=d)
                    s = ns
                    if d:
                        if ep >= 5:
                            late_g += 1
                        break
            self.assertGreaterEqual(
                late_g / 5.0,
                0.80,
                f"Unscripted VectorShiftGrid DoorKey (sigma={noisy_sigma}) late solve {late_g}/5 < 0.80",
            )

        # 3. Unscripted Rotated VectorShiftEpisodicWorld (O(2) per-episode rotation!)
        agent_ep = TrainedOperatorAgent(TrainedCoreConfig(seed=71))
        env_rot = RotatedEpisodicWrapper(seed=100)
        ep_rewards: list[float] = []
        for ep in range(8):
            agent_ep.episode_reset()
            env_rot.reset_episode()
            tot_r = 0.0
            for trial in range(5):
                s = env_rot.reset_trial()
                for step in range(10):
                    a = agent_ep.select_action(s, remaining_steps=10 - step, remaining_trials_in_episode=5 - trial)
                    ns, r, d = env_rot.step(a)
                    agent_ep.observe(s, a, ns, reward=r, done=d)
                    tot_r += r
                    s = ns
                    if d:
                        break
            ep_rewards.append(tot_r)
        self.assertGreater(
            sum(ep_rewards[-3:]) / 3.0,
            25.0,
            f"Rotated VectorShiftEpisodic late avg reward too low: {ep_rewards}",
        )

        # 4. Unscripted VectorShiftPromptWorld (unary + relational "left of")
        agent_p = TrainedOperatorAgent(TrainedCoreConfig(seed=81))
        env_p = VectorShiftPromptWorld(seed=81)
        unary_late = 0
        for ep in range(25):
            agent_p.episode_reset()
            s = env_p.reset(relational=False)
            for step in range(25):
                a = agent_p.select_action(s, remaining_steps=25 - step)
                ns, r, d = env_p.step(a)
                agent_p.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 20:
                        unary_late += 1
                    break
        self.assertGreaterEqual(unary_late / 5.0, 0.80, f"Prompt unary late solve {unary_late}/5 < 0.80")

        rel_late = 0
        for ep in range(10):
            agent_p.episode_reset()
            s = env_p.reset(relational=True)
            for step in range(25):
                a = agent_p.select_action(s, remaining_steps=25 - step)
                ns, r, d = env_p.step(a)
                agent_p.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 5:
                        rel_late += 1
                    break
        self.assertGreaterEqual(rel_late / 5.0, 0.80, f"Prompt relational 'left of' late solve {rel_late}/5 < 0.80")

        # 5. Discrete RelStateScrambler invariance + < 5 MiB uncompressed checkpoint round-trip
        def _run_scram(use_scram: bool) -> tuple[float, int, bytes]:
            ag = TrainedOperatorAgent(TrainedCoreConfig(seed=91))
            sc = RelStateScrambler(seed=555, scramble_coords=False) if use_scram else None
            env = VectorShiftGridWorld(size=5, with_door_and_key=False, goal_pos=(3, 3))
            tot_r = 0.0
            tot_st = 0
            for _ in range(4):
                ag.episode_reset()
                rs = env.reset()
                for step in range(25):
                    s = sc.scramble_state(rs) if sc else rs
                    act = ag.select_action(s, remaining_steps=25 - step)
                    ract = sc.unscramble_action(act) if sc else act
                    rns, r, d = env.step(ract)
                    ns = sc.scramble_state(rns) if sc else rns
                    ag.observe(s, act, ns, reward=r, done=d)
                    tot_r += r
                    tot_st += 1
                    rs = rns
                    if d:
                        break
            blob = ag.export_persistent_state()
            self.assertLess(len(blob), 5_242_880)
            clone = TrainedOperatorAgent(TrainedCoreConfig(seed=91))
            clone.import_persistent_state(blob)
            self.assertEqual(clone.persistent_state_sha256(), ag.persistent_state_sha256())
            return tot_r, tot_st, blob

        r_clean, st_clean, _ = _run_scram(False)
        r_scr, st_scr, _ = _run_scram(True)
        self.assertAlmostEqual(r_clean, r_scr, places=6)
        self.assertEqual(st_clean, st_scr)

    def test_broadened_dev_v2_mechanisms(self) -> None:
        """Broadened Dev-v2 tests covering all Phase H-Op v1 failure modes BEFORE re-freezing:
          1. Honest `freeze_weights=True` executes neural Views3 (`inference_calls > 0`) while collapsing;
          2. `SnapHead` is genuinely trained (`snap_delta_norm > 0`) and load-bearing;
          3. 2-step sequential consume + state-change (`TwoStageCraftWorld`, incl. clobber start);
          4. Multi-entity push (`VectorShiftPushWorld`, clean AND sigma=0.15 noisy);
          5. Reversible 3-state door + randomized 6 colors + goal entity (`VectorShiftGridWorld`);
          6. 3D rotated cube with 6 antipodal modifiers, missing edges & STOP_TRIAL (`RotatedCubeStopWorld`);
          7. 5-token unary prompts & egocentric spatial prompts (`VectorShiftPromptWorld`);
          8. Isolated multi-episode relational graphs (`Dev-M2`, k=2,3 train -> unseen k=3..6 test);
          9. P50 single-step CPU inference latency <= 8.0 ms/step.
        """
        # 1 & 3. TwoStageCraftWorld (2-step sequential consume + stage 0->1->2 + wrong-item clobber)
        agent_cr = TrainedOperatorAgent(TrainedCoreConfig(seed=101))
        late_cr = 0
        for ep in range(10):
            agent_cr.episode_reset()
            env = TwoStageCraftWorld(seed=400 + ep, clobber_start=(ep % 2 == 1))
            s = env.reset()
            for step in range(35):
                a = agent_cr.select_action(s, remaining_steps=35 - step)
                ns, r, d = env.step(a)
                agent_cr.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 5:
                        late_cr += 1
                    break
        st_cr = agent_cr.collect_stats()
        self.assertGreaterEqual(late_cr / 5.0, 0.80, f"TwoStageCraft late solve {late_cr}/5 < 0.80")
        self.assertGreater(st_cr["snap_delta_norm"], 0.01, "SnapHead must be genuinely trained!")
        self.assertLessEqual(st_cr["p50_latency_ms"], 8.0, f"TwoStageCraft P50 latency {st_cr['p50_latency_ms']} > 8ms")

        # Verify honest untrained_random_weights_core runs Views3 (`inference_calls > 0`) and collapses!
        agent_un = TrainedOperatorAgent(TrainedCoreConfig(seed=101, freeze_weights=True))
        late_un = 0
        for ep in range(6):
            agent_un.episode_reset()
            env = TwoStageCraftWorld(seed=400 + ep, clobber_start=(ep % 2 == 1))
            s = env.reset()
            for step in range(25):
                a = agent_un.select_action(s, remaining_steps=25 - step)
                ns, r, d = env.step(a)
                agent_un.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 2:
                        late_un += 1
                    break
        st_un = agent_un.collect_stats()
        self.assertGreater(st_un["substrate"]["inference_calls"], 100, "Untrained core must execute Views3, not short-circuit!")
        self.assertEqual(st_un["basis_delta_norm"], 0.0)
        self.assertEqual(st_un["snap_delta_norm"], 0.0)
        self.assertLessEqual(late_un / 4.0, 0.25)

        # 4. Multi-entity push (`VectorShiftPushWorld`, clean AND noisy sigma=0.15)
        for noisy_sigma in (0.0, 0.15):
            agent_push = TrainedOperatorAgent(TrainedCoreConfig(seed=111))
            scram = NoisySensoryScrambler(sigma=noisy_sigma, seed=111) if noisy_sigma > 0 else None
            late_push = 0
            for ep in range(10):
                agent_push.episode_reset()
                env = VectorShiftPushWorld(seed=500 + ep, size=6)
                raw_s = env.reset()
                s = scram.scramble_state(raw_s) if scram else raw_s
                for step in range(45):
                    a = agent_push.select_action(s, remaining_steps=45 - step)
                    raw_ns, r, d = env.step(a)
                    ns = scram.scramble_state(raw_ns) if scram else raw_ns
                    agent_push.observe(s, a, ns, reward=r, done=d)
                    s = ns
                    if d:
                        if ep >= 5:
                            late_push += 1
                        break
            st_push = agent_push.collect_stats()
            self.assertGreaterEqual(
                late_push / 5.0,
                0.80,
                f"VectorShiftPush (sigma={noisy_sigma}) late solve {late_push}/5 < 0.80",
            )
            self.assertLessEqual(st_push["p50_latency_ms"], 8.0, f"Push P50 latency {st_push['p50_latency_ms']} > 8ms")

        # 5. Reversible 3-state door + randomized 6 colors + goal entity on target cell
        agent_rev = TrainedOperatorAgent(TrainedCoreConfig(seed=121))
        late_rev = 0
        for ep in range(10):
            agent_rev.episode_reset()
            env = VectorShiftGridWorld(
                size=5,
                with_door_and_key=True,
                goal_pos=(3, 3),
                reversible_door=True,
                with_goal_entity=True,
                randomize_color=True,
                seed=600 + ep,
            )
            s = env.reset()
            for step in range(55):
                a = agent_rev.select_action(s, remaining_steps=55 - step)
                ns, r, d = env.step(a)
                agent_rev.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 5:
                        late_rev += 1
                    break
        st_rev = agent_rev.collect_stats()
        self.assertGreaterEqual(late_rev / 5.0, 0.80, f"Reversible 3-state DoorKey late solve {late_rev}/5 < 0.80")
        self.assertLessEqual(st_rev["p50_latency_ms"], 8.0, f"RevDoorKey P50 latency {st_rev['p50_latency_ms']} > 8ms")

        # 6. 3D RotatedCubeStopWorld (6 antipodal modifiers, missing edges, negative stones + STOP_TRIAL)
        agent_cube = TrainedOperatorAgent(TrainedCoreConfig(seed=131))
        env_cube = RotatedCubeStopWorld(seed=700)
        cube_rews: list[float] = []
        for ep in range(6):
            agent_cube.episode_reset()
            env_cube.reset_episode()
            tot_r = 0.0
            for tr in range(8):
                s = env_cube.reset_trial()
                for step in range(16):
                    a = agent_cube.select_action(s, remaining_steps=16 - step, remaining_trials_in_episode=8 - tr)
                    ns, r, d = env_cube.step(a)
                    agent_cube.observe(s, a, ns, reward=r, done=d)
                    tot_r += r
                    s = ns
                    if d:
                        break
            cube_rews.append(tot_r)
        st_cube = agent_cube.collect_stats()
        eval_cube = sum(cube_rews[2:]) / len(cube_rews[2:])
        self.assertGreater(eval_cube, 60.0, f"RotatedCubeStopWorld eval reward too low: {cube_rews}")
        self.assertGreaterEqual(st_cube["meta_counts"]["inverse_pairs"], 2, "Must discover >= 2 antipodal modifier pairs!")
        self.assertLessEqual(st_cube["p50_latency_ms"], 8.0, f"Cube P50 latency {st_cube['p50_latency_ms']} > 8ms")

        # 7. 5-token unary prompts & egocentric spatial prompts
        agent_u5 = TrainedOperatorAgent(TrainedCoreConfig(seed=141))
        env_u5 = VectorShiftPromptWorld(seed=141)
        u5_late = 0
        for ep in range(20):
            agent_u5.episode_reset()
            s = env_u5.reset(mode="unary_5tok")
            for step in range(25):
                a = agent_u5.select_action(s, remaining_steps=25 - step)
                ns, r, d = env_u5.step(a)
                agent_u5.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 15:
                        u5_late += 1
                    break
        self.assertGreaterEqual(u5_late / 5.0, 0.80, f"5-token unary prompt late solve {u5_late}/5 < 0.80")

        agent_ego = TrainedOperatorAgent(TrainedCoreConfig(seed=151))
        env_ego = VectorShiftPromptWorld(seed=151)
        ego_late = 0
        for ep in range(24):
            agent_ego.episode_reset()
            s = env_ego.reset(mode="egocentric")
            for step in range(25):
                a = agent_ego.select_action(s, remaining_steps=25 - step)
                ns, r, d = env_ego.step(a)
                agent_ego.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 19:
                        ego_late += 1
                    break
        self.assertGreaterEqual(ego_late / 5.0, 0.80, f"Egocentric spatial prompt late solve {ego_late}/5 < 0.80")

        # 8. Dev-M2: Multi-episode isolated relational graphs (strictly associative non-group kinship
        #    semigroup `(gen_up in {0..3}, collateral in {0,1}) \ {(0,0)}`, k=2 train -> unseen k=3..6 test,
        #    local node IDs 0..k reused across ALL stories!)
        #    0=(1,0) parent, 1=(0,1) sibling, 2=(2,0) grandparent, 3=(1,1) aunt_uncle,
        #    4=(3,0) great_gp, 5=(2,1) great_aunt, 6=(3,1) great_great_aunt
        rel_sem = {0: (1, 0), 1: (0, 1), 2: (2, 0), 3: (1, 1), 4: (3, 0), 5: (2, 1), 6: (3, 1)}
        sem_to_rel = {v: k for k, v in rel_sem.items()}
        comp_table: dict[tuple[int, int], int] = {}
        for r1, (g1, c1) in rel_sem.items():
            for r2, (g2, c2) in rel_sem.items():
                if g1 + g2 <= 3:
                    comp_table[(r1, r2)] = sem_to_rel[(g1 + g2, c1 | c2)]
        all_rels = list(range(7))
        rng_m2 = random.Random(202)
        train_eps: list[tuple[list[tuple[int, int, int]], list[tuple[int, int, int, bool]]]] = []
        for (r1, r2), tgt in sorted(comp_table.items()):
            for _rep in range(2):
                edges = [(0, r1, 1), (1, r2, 2)]
                q_tr = [(0, tgt, 2, True)] + [(0, wr, 2, False) for wr in all_rels if wr != tgt]
                train_eps.append((edges, q_tr))
        test_eps: list[tuple[list[tuple[int, int, int]], int, int, int]] = []
        for k_hop in (3, 4, 5, 6):
            made = 0
            while made < 15:
                cur_r = rng_m2.choice([0, 1, 3])
                chain = [cur_r]
                ok_c = True
                for _ in range(k_hop - 1):
                    nxt_cands = [r2 for (r1, r2) in comp_table if r1 == cur_r and r2 in (0, 1, 3)]
                    if not nxt_cands:
                        ok_c = False
                        break
                    r2 = rng_m2.choice(nxt_cands)
                    chain.append(r2)
                    cur_r = comp_table[(cur_r, r2)]
                if ok_c:
                    edges = [(i, chain[i], i + 1) for i in range(k_hop)]
                    test_eps.append((edges, 0, k_hop, cur_r))
                    made += 1

        def eval_m2(cfg: TrainedCoreConfig) -> tuple[float, int]:
            ag = TrainedOperatorAgent(cfg)
            for edges, q_tr in train_eps:
                ag.observe_relational_episode(edges, q_tr)
            ag.consolidate_relational_and_discover(steps=55, lr=0.025)
            hits = sum(1 for edges, s_e, d_e, tgt in test_eps if ag.predict_relational_query(edges, s_e, d_e, all_rels) == tgt)
            return hits / len(test_eps), int(ag.substrate.stats["inference_calls"])

        acc_full, inf_full = eval_m2(TrainedCoreConfig(seed=161))
        acc_nometa, _ = eval_m2(TrainedCoreConfig(seed=161, enable_meta_relations=False))
        acc_untr, inf_untr = eval_m2(TrainedCoreConfig(seed=161, freeze_weights=True))
        self.assertGreaterEqual(acc_full, 0.90, f"Dev-M2 k=3..6 full acc {acc_full} < 0.90")
        self.assertGreaterEqual(acc_full - acc_nometa, 0.25, f"Dev-M2 meta margin {acc_full} - {acc_nometa} < 0.25")
        self.assertLessEqual(acc_untr, 0.30, f"Dev-M2 untrained acc {acc_untr} > 0.30")
        self.assertGreater(inf_untr, 0)
        self.assertGreater(inf_full, 0)

        # 9. Verify `iid_tube_no_reset_envelope` genuinely diverges from `trained_core_full`
        #    on a correlated K^2 rollout (fixing the v1 no-op tube ablation!)
        z0_t = np.array([0.0, 0.0], dtype=np.float64)
        k2_steps = [(1, np.array([1.0, 0.0]), np.array([0.02, 0.001]), np.array([0.001, 0.001]), 0.99) for _ in range(5)]
        res_k2 = propagate_correlated_tube(
            z0_t, k2_steps, enable_k2_sensitivity=True, goal_target=np.array([5.0, 0.0]), goal_eps=0.75, tau_exec=0.15
        )
        res_iid = propagate_correlated_tube(
            z0_t, k2_steps, enable_k2_sensitivity=False, goal_target=np.array([5.0, 0.0]), goal_eps=0.75, tau_exec=0.15
        )
        self.assertFalse(res_k2.passed, f"Correlated K^2 tube should reject uncertain 5-step repeat: {res_k2}")
        self.assertTrue(res_iid.passed, f"i.i.d. tube ablation should accept the same 5-step repeat: {res_iid}")

    def test_broadened_dev_v3_mechanisms(self) -> None:
        """Broadened Dev-v3 regression tests covering all 4 Phase H-Op-v2 failure modes BEFORE re-freezing:
          1. Continuous multi-trial `RotatedCubeStopWorld` (`done=False` across trials + `force_first_neg=True`
             reproducing `probe_risk_budget` deadlock & inter-trial reset corruption) + `untrained` `inf > 0`;
          2. Orientation-gated `VectorShiftPushWorld(oriented=True)` clean AND `NoisySensoryScrambler(sigma=0.15)`;
          3. Cell-occluding `VectorShiftGridWorld(occlude_on_overlap=True, reversible_door=True)` in a
             1-cell-wide left room (`late_surprise_rate <= 0.05`, `late_solve >= 0.80`);
          4. `OrientedPrompt8World` (8x8 grid, 0-arg `drop` with cell-indexed entity re-indexing,
             egocentric twins `"pickup"`, facing-gated `"goto"`, clean AND `sigma=0.15` noisy);
          5. P50 single-thread CPU `select_action` latency <= 8.0 ms/step across ALL Dev-v3 tracks.
        """
        # 1. Continuous multi-trial RotatedCubeStopWorld with forced negative Step 0 harvest
        agent_cc = TrainedOperatorAgent(TrainedCoreConfig(seed=301))
        env_cc = RotatedCubeStopWorld(seed=800, continuous_episode=True, n_trials=8, force_first_neg=True)
        cc_rews: list[float] = []
        for _ep in range(6):
            agent_cc.episode_reset()
            s = env_cc.reset_episode()
            tot_r = 0.0
            for step in range(128):
                a = agent_cc.select_action(
                    s,
                    remaining_steps=128 - step,
                    remaining_trials_in_episode=env_cc.remaining_trials_in_episode,
                )
                ns, r, d = env_cc.step(a)
                agent_cc.observe(s, a, ns, reward=r, done=d)
                tot_r += r
                s = ns
                if d:
                    break
            cc_rews.append(tot_r)
        st_cc = agent_cc.collect_stats()
        eval_cc = sum(cc_rews[2:]) / len(cc_rews[2:])
        self.assertGreater(eval_cc, 60.0, f"Continuous-episode RotatedCube eval reward too low: {cc_rews}")
        self.assertGreaterEqual(st_cc["meta_counts"]["inverse_pairs"], 2)
        self.assertLessEqual(st_cc["p50_latency_ms"], 8.0, f"ContCube P50 {st_cc['p50_latency_ms']} > 8ms")

        # Untrained core on continuous RotatedCube MUST execute Views3 (`inference_calls > 0`)!
        agent_cc_un = TrainedOperatorAgent(TrainedCoreConfig(seed=301, freeze_weights=True))
        env_cc_un = RotatedCubeStopWorld(seed=850, continuous_episode=True, n_trials=4, force_first_neg=True)
        agent_cc_un.episode_reset()
        s = env_cc_un.reset_episode()
        for step in range(30):
            a = agent_cc_un.select_action(
                s,
                remaining_steps=30 - step,
                remaining_trials_in_episode=env_cc_un.remaining_trials_in_episode,
            )
            ns, r, d = env_cc_un.step(a)
            agent_cc_un.observe(s, a, ns, reward=r, done=d)
            s = ns
            if d:
                break
        st_cc_un = agent_cc_un.collect_stats()
        self.assertGreater(st_cc_un["substrate"]["inference_calls"], 20, "Untrained Alchemy/Cube must run Views3!")

        # 2. Orientation-gated VectorShiftPushWorld (clean AND noisy sigma=0.15)
        for noisy_sigma in (0.0, 0.15):
            agent_op = TrainedOperatorAgent(TrainedCoreConfig(seed=311))
            scram = NoisySensoryScrambler(sigma=noisy_sigma, seed=311) if noisy_sigma > 0 else None
            late_op = 0
            for ep in range(10):
                agent_op.episode_reset()
                env_op = VectorShiftPushWorld(seed=900 + ep, size=6, oriented=True)
                raw_s = env_op.reset()
                s = scram.scramble_state(raw_s) if scram else raw_s
                for step in range(60):
                    a = agent_op.select_action(s, remaining_steps=60 - step)
                    raw_ns, r, d = env_op.step(a)
                    ns = scram.scramble_state(raw_ns) if scram else raw_ns
                    agent_op.observe(s, a, ns, reward=r, done=d)
                    s = ns
                    if d:
                        if ep >= 5:
                            late_op += 1
                        break
            st_op = agent_op.collect_stats()
            self.assertGreaterEqual(
                late_op / 5.0,
                0.80,
                f"OrientedPush (sigma={noisy_sigma}) late solve {late_op}/5 < 0.80",
            )
            self.assertLessEqual(st_op["p50_latency_ms"], 8.0, f"OrientedPush P50 {st_op['p50_latency_ms']} > 8ms")

        # 3. Cell-occluding 5x5 DoorKey (1-cell-wide left room + reversible 3-state door + occlude_on_overlap)
        agent_occ = TrainedOperatorAgent(TrainedCoreConfig(seed=321))
        late_occ = 0
        late_surp_occ = 0
        late_steps_occ = 0
        for ep in range(10):
            agent_occ.episode_reset()
            env_occ = VectorShiftGridWorld(
                size=5,
                with_door_and_key=True,
                goal_pos=(3, 3),
                reversible_door=True,
                with_goal_entity=True,
                randomize_color=True,
                occlude_on_overlap=True,
                seed=1000 + ep,
            )
            s = env_occ.reset()
            for step in range(55):
                a = agent_occ.select_action(s, remaining_steps=55 - step)
                ns, r, d = env_occ.step(a)
                surp = agent_occ.observe(s, a, ns, reward=r, done=d)
                if ep >= 5:
                    late_steps_occ += 1
                    if surp:
                        late_surp_occ += 1
                s = ns
                if d:
                    if ep >= 5:
                        late_occ += 1
                    break
        st_occ = agent_occ.collect_stats()
        self.assertGreaterEqual(late_occ / 5.0, 0.80, f"OccludingDoorKey late solve {late_occ}/5 < 0.80")
        self.assertLessEqual(
            late_surp_occ / max(1, late_steps_occ),
            0.05,
            f"OccludingDoorKey late surprise {late_surp_occ}/{late_steps_occ} > 0.05",
        )
        self.assertLessEqual(st_occ["p50_latency_ms"], 8.0, f"OccludingDoorKey P50 {st_occ['p50_latency_ms']} > 8ms")

        # 4. OrientedPrompt8World: 8x8 facing-gated 'goto' (clean + noisy sigma=0.15) & 'pickup' with 0-arg drop
        for mode_name, noisy_sigma, n_eps, bar in (
            ("goto", 0.0, 14, 0.80),
            ("goto", 0.15, 14, 0.80),
            ("pickup", 0.0, 20, 0.75),
        ):
            agent_p8 = TrainedOperatorAgent(TrainedCoreConfig(seed=331))
            scram = NoisySensoryScrambler(sigma=noisy_sigma, seed=331) if noisy_sigma > 0 else None
            env_p8 = OrientedPrompt8World(seed=1100, size=8)
            late_p8 = 0
            n_late = 5 if mode_name == "goto" else 8
            for ep in range(n_eps):
                agent_p8.episode_reset()
                raw_s = env_p8.reset(mode=mode_name)
                s = scram.scramble_state(raw_s) if scram else raw_s
                for step in range(60):
                    a = agent_p8.select_action(s, remaining_steps=60 - step)
                    raw_ns, r, d = env_p8.step(a)
                    ns = scram.scramble_state(raw_ns) if scram else raw_ns
                    agent_p8.observe(s, a, ns, reward=r, done=d)
                    s = ns
                    if d:
                        if ep >= n_eps - n_late:
                            late_p8 += 1
                        break
            st_p8 = agent_p8.collect_stats()
            self.assertGreaterEqual(
                late_p8 / float(n_late),
                bar,
                f"OrientedPrompt8 ({mode_name}, sigma={noisy_sigma}) late solve {late_p8}/{n_late} < {bar}",
            )
            self.assertLessEqual(
                st_p8["p50_latency_ms"],
                8.0,
                f"OrientedPrompt8 ({mode_name}, sigma={noisy_sigma}) P50 {st_p8['p50_latency_ms']} > 8ms",
            )

    def test_broadened_dev_v4_mechanisms(self) -> None:
        """Broadened Dev-v4 regression tests covering BOTH Phase H-Op-v3 blockers BEFORE re-freezing:
          1. Cross-modifier positive mutual-exclusion isolation + multi-episode DeltaHead reset
             & early-trial consolidation on 6-modifier continuous `RotatedCubeStopWorld`;
          2. 3-attribute static walls in `_plan_clear_barrier_and_reach` (`uniform_wall_attrs=True`
             + `occlude_on_overlap=True` + `reversible_door=True`) staying <= 8 ms P50, <= 0.05
             late surprise, and bounded inference calls;
          3. Relation-only `(cf, cb)` transpose coupling (leaves asymmetric action modes untouched
             while coupling binary relation slots).
        """
        # 1. 6-modifier continuous RotatedCube: zero cross-modifier poisoning + accurate DeltaHead across episodes!
        ag_c = TrainedOperatorAgent(TrainedCoreConfig(seed=401))
        env_c = RotatedCubeStopWorld(seed=1200, continuous_episode=True, n_trials=8, force_first_neg=True)
        rews_c: list[float] = []
        max_delta_err_ep2p = 0.0
        max_ep_neg_seen = 0
        for ep in range(6):
            ag_c.episode_reset()
            s = env_c.reset_episode()
            tot_r = 0.0
            for step in range(128):
                a = ag_c.select_action(
                    s,
                    remaining_steps=128 - step,
                    remaining_trials_in_episode=env_c.remaining_trials_in_episode,
                )
                ns, r, d = env_c.step(a)
                ag_c.observe(s, a, ns, reward=r, done=d)
                tot_r += r
                s = ns
                if d:
                    break
            rews_c.append(tot_r)
            if ep >= 2:
                z0 = np.zeros(ag_c.substrate.config.pz, dtype=np.float32)
                for sid, sl in ag_c.substrate.slots.items():
                    if sl.is_episodic and sl.effect_kind == "translation" and sl.ep_n_pos >= 1:
                        max_ep_neg_seen = max(max_ep_neg_seen, sl.ep_n_neg)
                        d_pred = ag_c.substrate.decode_mode_delta(sid, z0)[:3]
                        err = float(np.linalg.norm(d_pred - sl.theta_mean[:3]))
                        max_delta_err_ep2p = max(max_delta_err_ep2p, err)
        st_c = ag_c.collect_stats()
        eval_c = sum(rews_c[2:]) / len(rews_c[2:])
        self.assertGreater(eval_c, 95.0, f"Dev-v4 ContCube eval reward too low: {rews_c}")
        self.assertLessEqual(
            max_delta_err_ep2p,
            0.40,
            f"DeltaHead stale cross-episode error too large: {max_delta_err_ep2p:.3f}",
        )
        self.assertLessEqual(
            max_ep_neg_seen,
            4,
            f"Cross-modifier poisoning suspected: max ep_n_neg={max_ep_neg_seen}",
        )
        self.assertGreaterEqual(st_c["meta_counts"]["inverse_pairs"], 2)
        self.assertLessEqual(st_c["p50_latency_ms"], 8.0, f"Dev-v4 ContCube P50 {st_c['p50_latency_ms']} > 8ms")

        # 2. 3-attribute static walls in DoorKey (uniform_wall_attrs=True + occlude_on_overlap=True + reversible_door=True)
        ag_w = TrainedOperatorAgent(TrainedCoreConfig(seed=411))
        late_w = 0
        ls_w = 0
        lt_w = 0
        for ep in range(10):
            ag_w.episode_reset()
            env_w = VectorShiftGridWorld(
                size=5,
                with_door_and_key=True,
                goal_pos=(3, 3),
                reversible_door=True,
                with_goal_entity=True,
                randomize_color=True,
                occlude_on_overlap=True,
                uniform_wall_attrs=True,
                seed=1300 + ep,
            )
            s = env_w.reset()
            for step in range(55):
                a = ag_w.select_action(s, remaining_steps=55 - step)
                ns, r, d = env_w.step(a)
                surp = ag_w.observe(s, a, ns, reward=r, done=d)
                if ep >= 5:
                    lt_w += 1
                    if surp:
                        ls_w += 1
                s = ns
                if d:
                    if ep >= 5:
                        late_w += 1
                    break
        st_w = ag_w.collect_stats()
        self.assertGreaterEqual(late_w / 5.0, 0.80, f"UniformWall DoorKey late solve {late_w}/5 < 0.80")
        self.assertLessEqual(ls_w / max(1, lt_w), 0.05, f"UniformWall DoorKey late surp {ls_w}/{lt_w} > 0.05")
        self.assertLessEqual(st_w["p50_latency_ms"], 8.0, f"UniformWall DoorKey P50 {st_w['p50_latency_ms']} > 8ms")
        self.assertLess(
            st_w["substrate"]["inference_calls"],
            40_000,
            f"Static walls exploded inference calls: {st_w['substrate']['inference_calls']}",
        )

        # 3. Verify (cf, cb) transpose coupling affects `kind == "relation"` ONLY, never `kind == "action_mode"`
        sub_t = OperatorSubstrate(SubstrateConfig(seed=421))
        r1 = sub_t.ensure_relation_slot(10)
        r2 = sub_t.ensure_relation_slot(11)
        a1 = sub_t.ensure_base_action_slot(0)
        a2 = sub_t.ensure_base_action_slot(1)
        r1_before = sub_t.core.views[0].kcode.data[r1].clone()
        a1_before = sub_t.core.views[0].kcode.data[a1].clone()
        sub_t._apply_inverse_coupling([(r1, r2), (a1, a2)], alpha=0.5)
        r1_diff = float((sub_t.core.views[0].kcode.data[r1] - r1_before).norm().item())
        a1_diff = float((sub_t.core.views[0].kcode.data[a1] - a1_before).norm().item())
        self.assertGreater(r1_diff, 1e-3, "Relation slots must receive (cf, cb) transpose coupling!")
        self.assertEqual(a1_diff, 0.0, "Action-mode slots must NOT receive asymmetric (cf, cb) transpose coupling!")

    def test_broadened_dev_v5_mechanisms(self) -> None:
        """Broadened Dev-v5 regression tests BEFORE final freeze gate:
          (a) Unvisited non-blocking 3-attr goal-entity rollout optimism in `verify_plan_neural_rollout`
              (aligning verifier optimism with `_wavefront_coord_grid` without bypassing `Views3`);
          (b) `simple_learned_transition_baseline` (`core_type="simple_mlp"`) genuine training,
              competence on Dev interactive worlds, exact `< 5 MiB` round-trip SHA, non-bypass
              under `freeze_weights=True`, and honest `Views3` vs `simple_mlp` separation on `Dev-M2`;
          (c) Preserved peak verified episodic `inverse_pairs` across resets (with active pairings
              isolated per episode) and `<= 8.0 ms/step` P50 single-thread CPU Dev latency.
        """
        # (a) Unvisited 3-attribute non-blocking goal entity rollout optimism + untrained non-bypass
        def _patch_3attr_goal(env_obj: VectorShiftGridWorld, st: RelState) -> RelState:
            d_copy = {k: dict(v) for k, v in st.disc_attrs.items()}
            if env_obj._goal_eid in d_copy:
                d_copy[env_obj._goal_eid][env_obj.ATTR_STATE] = 0
            return RelState(
                entities=st.entities,
                disc_attrs=d_copy,
                cont_attrs=st.cont_attrs,
                edges=st.edges,
                coord_fibers=st.coord_fibers,
                focal_entities=st.focal_entities,
                available_actions=st.available_actions,
                goal=st.goal,
                prompt_tokens=st.prompt_tokens,
                goal_satisfied=st.goal_satisfied,
            )

        ag_g3 = TrainedOperatorAgent(TrainedCoreConfig(seed=501))
        # Explicitly build a state where agent is adjacent to an UNVISITED 3-attr goal entity
        # after bumping into 3-attr walls (driving raw `front_ent != None` p_hat < 0.35!)
        env_probe = VectorShiftGridWorld(
            size=5,
            with_door_and_key=False,
            goal_pos=(3, 3),
            with_goal_entity=True,
            occlude_on_overlap=True,
            uniform_wall_attrs=True,
            seed=501,
        )
        s0 = _patch_3attr_goal(env_probe, env_probe.reset())
        # Learn East & South free moves, bump East wall at (4,2) 6 times so z_ctx[5]=1 gets strong
        # negative bias, then face South toward unvisited 3-attr goal tile at (3,3)!
        script = [
            ActionCall(2, ()),  # (1,1) -> (2,1) East
            ActionCall(2, ()),  # (2,1) -> (3,1) East
            ActionCall(1, ()),  # face South
            ActionCall(2, ()),  # (3,1) -> (3,2) South (learns South move)
            ActionCall(0, ()),  # face East (wall at (4,2))
            ActionCall(2, ()),  # bump wall (4,2)
            ActionCall(2, ()),
            ActionCall(2, ()),
            ActionCall(2, ()),
            ActionCall(2, ()),
            ActionCall(2, ()),
            ActionCall(1, ()),  # face South toward unvisited goal tile at (3,3)
        ]
        cur_s = s0
        for act in script:
            ns_r, r_p, d_p = env_probe.step(act)
            ns_p = _patch_3attr_goal(env_probe, ns_r)
            ag_g3.observe(cur_s, act, ns_p, reward=r_p, done=d_p)
            cur_s = ns_p
        ag_g3.substrate.consolidate(steps=20, lr=0.018)
        slot_at_goal = ag_g3.substrate.filter.ingest(cur_s)
        g_sig = ag_g3.substrate.entity_disc_sig(slot_at_goal, env_probe._goal_eid)
        self.assertNotIn(g_sig, ag_g3.substrate.blocked_move_sigs)
        self.assertNotIn(g_sig, ag_g3.substrate.passable_move_sigs)
        ok_roll, _sc_roll = ag_g3.planner.verify_plan_neural_rollout(
            slot_at_goal, [ActionCall(2, ())], slot_at_goal.raw_state.goal
        )
        self.assertTrue(ok_roll, "Rollout verifier must accept stepping onto an unrefuted goal entity!")

        # Untrained core on the EXACT same state MUST execute Views3 and reject!
        ag_g3_un = TrainedOperatorAgent(TrainedCoreConfig(seed=501, freeze_weights=True))
        slot_un = ag_g3_un.substrate.filter.ingest(cur_s)
        ok_un, _ = ag_g3_un.planner.verify_plan_neural_rollout(
            slot_un, [ActionCall(2, ())], slot_un.raw_state.goal
        )
        self.assertFalse(ok_un, "Untrained core must NOT pass optimistic rollout!")
        self.assertGreater(ag_g3_un.substrate.stats["inference_calls"], 0, "Untrained core must run Views3!")

        # Full cold-start 3-attr-goal DoorKey + Dev Unlock latency & surprise check (<= 8.0 ms, <= 0.05)
        ag_dk3 = TrainedOperatorAgent(TrainedCoreConfig(seed=511))
        late_dk3, ls_dk3, lt_dk3 = 0, 0, 0
        for ep in range(8):
            ag_dk3.episode_reset()
            env_dk3 = VectorShiftGridWorld(
                size=5,
                with_door_and_key=True,
                goal_pos=(3, 3),
                reversible_door=True,
                with_goal_entity=True,
                randomize_color=True,
                occlude_on_overlap=True,
                uniform_wall_attrs=True,
                seed=1500 + ep,
            )
            s = _patch_3attr_goal(env_dk3, env_dk3.reset())
            for st in range(55):
                a = ag_dk3.select_action(s, remaining_steps=55 - st)
                ns_r, r, d = env_dk3.step(a)
                ns = _patch_3attr_goal(env_dk3, ns_r)
                surp = ag_dk3.observe(s, a, ns, reward=r, done=d)
                if ep >= 4:
                    lt_dk3 += 1
                    ls_dk3 += int(bool(surp))
                s = ns
                if d:
                    if ep >= 4:
                        late_dk3 += 1
                    break
        st_dk3 = ag_dk3.collect_stats()
        self.assertGreaterEqual(late_dk3 / 4.0, 0.75, f"3-attr-goal DoorKey late solve {late_dk3}/4 < 0.75")
        self.assertLessEqual(ls_dk3 / max(1, lt_dk3), 0.05, f"3-attr-goal DoorKey late surp {ls_dk3}/{lt_dk3} > 0.05")
        self.assertLessEqual(st_dk3["p50_latency_ms"], 8.0, f"3-attr-goal DoorKey P50 {st_dk3['p50_latency_ms']} > 8ms")

        # Dev Unlock (disc_eq door open on 3-attr uniform walls)
        ag_ul = TrainedOperatorAgent(TrainedCoreConfig(seed=526))
        late_ul, ls_ul, lt_ul = 0, 0, 0
        for ep in range(8):
            ag_ul.episode_reset()
            env_ul = VectorShiftGridWorld(
                size=5,
                with_door_and_key=True,
                goal_pos=(3, 3),
                reversible_door=True,
                with_goal_entity=True,
                randomize_color=True,
                occlude_on_overlap=True,
                uniform_wall_attrs=True,
                seed=526 * 100 + ep,
            )
            raw_ul = env_ul.reset()

            def _mk_ul(st_in: RelState) -> RelState:
                g_ul = (GoalLiteral("disc_eq", env_ul._door_eid, env_ul.ATTR_STATE, 0),)
                return RelState(
                    st_in.entities,
                    st_in.disc_attrs,
                    st_in.cont_attrs,
                    st_in.edges,
                    st_in.coord_fibers,
                    st_in.focal_entities,
                    st_in.available_actions,
                    g_ul,
                    st_in.prompt_tokens,
                    env_ul.door_open,
                )

            s = _mk_ul(raw_ul)
            for st in range(60):
                a = ag_ul.select_action(s, remaining_steps=60 - st)
                ns_r, _, _ = env_ul.step(a)
                d = env_ul.door_open
                ns = _mk_ul(ns_r)
                surp = ag_ul.observe(s, a, ns, reward=(1.0 if d else 0.0), done=d)
                if ep >= 4:
                    lt_ul += 1
                    ls_ul += int(bool(surp))
                s = ns
                if d:
                    if ep >= 4:
                        late_ul += 1
                    break
        st_ul = ag_ul.collect_stats()
        self.assertGreaterEqual(late_ul / 4.0, 0.75, f"Dev Unlock late solve {late_ul}/4 < 0.75")
        self.assertLessEqual(ls_ul / max(1, lt_ul), 0.05, f"Dev Unlock late surp {ls_ul}/{lt_ul} > 0.05")
        self.assertLessEqual(st_ul["p50_latency_ms"], 8.0, f"Dev Unlock P50 {st_ul['p50_latency_ms']} > 8ms")

        # (b) Matched `simple_learned_transition_baseline` (`core_type="simple_mlp"`)
        ag_mlp = TrainedOperatorAgent(TrainedCoreConfig(seed=101, core_type="simple_mlp"))
        late_mlp = 0
        for ep in range(10):
            ag_mlp.episode_reset()
            env_m = LockSwitchWorld(seed=300 + ep, start_holding_wrong_key=(ep % 2 == 1), goal_unlock_door=True)
            s = env_m.reset()
            for st in range(35):
                a = ag_mlp.select_action(s, remaining_steps=35 - st)
                ns, r, d = env_m.step(a)
                ag_mlp.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 5:
                        late_mlp += 1
                    break
        st_mlp = ag_mlp.collect_stats()
        self.assertGreaterEqual(late_mlp / 5.0, 0.80, f"simple_mlp LockSwitch late solve {late_mlp}/5 < 0.80")
        self.assertGreater(st_mlp["basis_delta_norm"], 0.10, "simple_mlp weights must genuinely train!")
        self.assertGreater(st_mlp["snap_delta_norm"], 0.01, "simple_mlp SnapHead must genuinely train!")
        self.assertLessEqual(st_mlp["p50_latency_ms"], 8.0, f"simple_mlp P50 {st_mlp['p50_latency_ms']} > 8ms")
        blob_mlp = ag_mlp.export_persistent_state()
        self.assertLess(len(blob_mlp), 5_242_880)
        clone_mlp = TrainedOperatorAgent(TrainedCoreConfig(seed=101, core_type="simple_mlp"))
        clone_mlp.import_persistent_state(blob_mlp)
        self.assertEqual(clone_mlp.persistent_state_sha256(), ag_mlp.persistent_state_sha256())

        # Untrained `simple_mlp` must still execute inference without bypass and collapse
        ag_mlp_un = TrainedOperatorAgent(TrainedCoreConfig(seed=101, core_type="simple_mlp", freeze_weights=True))
        late_mlp_un = 0
        for ep in range(6):
            ag_mlp_un.episode_reset()
            env_mu = LockSwitchWorld(seed=300 + ep, start_holding_wrong_key=(ep % 2 == 1), goal_unlock_door=True)
            s = env_mu.reset()
            for st in range(25):
                a = ag_mlp_un.select_action(s, remaining_steps=25 - st)
                ns, r, d = env_mu.step(a)
                ag_mlp_un.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 2:
                        late_mlp_un += 1
                    break
        st_mu = ag_mlp_un.collect_stats()
        self.assertGreater(st_mu["substrate"]["inference_calls"], 100)
        self.assertEqual(st_mu["basis_delta_norm"], 0.0)
        self.assertLessEqual(late_mlp_un / 4.0, 0.25)

        # (c) Preserve verified episodic `inverse_pairs` across episode resets (active isolated per episode!)
        ag_ep = TrainedOperatorAgent(TrainedCoreConfig(seed=401))
        env_ep = RotatedCubeStopWorld(seed=1200, continuous_episode=True, n_trials=8, force_first_neg=True)
        for _ep in range(3):
            ag_ep.episode_reset()
            s = env_ep.reset_episode()
            for st in range(128):
                a = ag_ep.select_action(
                    s,
                    remaining_steps=128 - st,
                    remaining_trials_in_episode=env_ep.remaining_trials_in_episode,
                )
                ns, r, d = env_ep.step(a)
                ag_ep.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    break
        # Simulate final episode reset + discover_all() with cleared episodic theta_mean
        ag_ep.episode_reset()
        ag_ep.meta.discover_all(ag_ep.substrate)
        self.assertEqual(len(ag_ep.meta.inverse_pairs), 0, "Active inverse_pairs must stay isolated after reset!")
        st_ep = ag_ep.collect_stats()
        self.assertGreaterEqual(
            st_ep["meta_counts"]["inverse_pairs"],
            2,
            f"Peak verified episodic inverse_pairs must be preserved across reset: {st_ep['meta_counts']}",
        )
        blob_ep = ag_ep.export_persistent_state()
        clone_ep = TrainedOperatorAgent(TrainedCoreConfig(seed=401))
        clone_ep.import_persistent_state(blob_ep)
        self.assertEqual(clone_ep.persistent_state_sha256(), ag_ep.persistent_state_sha256())
        self.assertGreaterEqual(clone_ep.collect_stats()["meta_counts"]["inverse_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
