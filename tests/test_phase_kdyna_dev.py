"""Unit and verification tests for Phase K-Dyna (Table-free Neural-Relational Dyna-2 + Entity Analogy)."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from experiments import phase_j_contract as PJR
from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_kdyna_contract as KDR
from experiments import phase_kdyna_gates as GATES
from src.phase_kdyna_core import Config, PhaseKDynaAgent
from src.phase_kdyna_core import analogy as AN
from src.phase_kdyna_core import api as API
from src.phase_kdyna_core import dyna as DY
from src.phase_kdyna_core import planner as PL
from src.phase_kdyna_core import relcore as RC

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_kdyna_core"


class TestPhaseKDynaCore(unittest.TestCase):
    def test_language_independence_audit(self) -> None:
        res = PJR.verify_language_independence(CORE_DIR)
        self.assertTrue(res["passed"], f"Violations: {res['violations']}")
        self.assertEqual(res["n_violations"], 0)

    def test_parameter_parity_and_single_basis(self) -> None:
        c0 = RC.RelCore(backend=0, seed=791, ewc_mode=0, use_dyna_v=1)
        c1 = RC.RelCore(backend=1, seed=791, ewc_mode=0, use_dyna_v=1)
        self.assertEqual(len(c0.basis_tensors()), 1)
        n0, n1 = RC.param_count(0, 1), RC.param_count(1, 1)
        self.assertLessEqual(abs(n1 - n0), RC.PARAM_TOL * n0)
        self.assertEqual(len(c1.basis_tensors()), 0)

    def test_pi06_budget_and_roundtrip_all_arms(self) -> None:
        for arm in KDR.ARMS:
            ag = KDR.make_agent(arm, seed=791, b=96)
            blob = ag.export_persistent_state()
            self.assertLess(len(blob), API.PERSISTENT_BUDGET_BYTES)
            sha1 = ag.persistent_state_sha256()
            clone = KDR.make_agent(arm, seed=999, b=96)
            clone.import_persistent_state(blob)
            self.assertEqual(sha1, clone.persistent_state_sha256())

    def test_w_fast_fixed_memory_and_delta_invariance(self) -> None:
        pl = DY.Dyna2Planner(seed=791)
        self.assertEqual(pl.w_fast.nbytes, 16384)
        es0 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        ep0 = np.zeros((8, 3), dtype=np.int64)
        pl.set_init_entities(es0, ep0, 8)
        mh_same = DY.delta_mut_hash(es0, ep0, pl.init_es, pl.init_ep, 8, 2)
        es1 = es0.copy()
        es1[2] = 9
        mh_mut = DY.delta_mut_hash(es1, ep0, pl.init_es, pl.init_ep, 8, 2)
        self.assertNotEqual(mh_same, mh_mut)

    def test_h_rel_and_astar_traps_armed(self) -> None:
        PL.CALLS[:] = 0
        PL.TRAP[0] = 1
        try:
            with self.assertRaises(RuntimeError):
                PL.Search()
            with self.assertRaises(RuntimeError):
                PL.h_rel(PL.Ctx(), None, (np.zeros((1, 3), dtype=np.int64), np.zeros(1, dtype=np.int64),
                                          np.full(1, -1, dtype=np.int64), np.zeros((1, 8), dtype=np.int64),
                                          np.zeros((1, 8, 3), dtype=np.int64), np.zeros(1, dtype=np.int64)), False)
        finally:
            PL.TRAP[0] = 0

    def test_entity_analogy_single_contradiction_suppression(self) -> None:
        bank = AN.EntityConceptBank()
        e_key = np.ones(RC.D, dtype=np.float64) / np.sqrt(RC.D)
        k_obs = np.zeros(AN.F_BETA)
        n_obs = np.zeros(AN.F_BETA)
        k_obs[AN.B_ACQ] = 5.0
        n_obs[AN.B_ACQ] = 5.0
        r = bank.register_concept(e_key, k_obs, n_obs)
        ana = AN.TempEntityAnalogy()
        ana.n_protos = 1
        ana.gamma[0] = 1.0
        ana.vis_prior[0, r] = 2.0
        ana.recompute_proto(0, bank)
        p_before = float(ana.phi_post[0, r])
        e_star_before = bank.e_star.copy()
        ana.observe_behavior(0, AN.B_ACQ, 0, bank, strict_contra=True)
        p_after = float(ana.phi_post[0, r])
        self.assertLess(p_after, 0.05 * p_before)
        self.assertTrue(np.array_equal(bank.e_star, e_star_before))

    def test_v_theta_gradient_flow_both_backends(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([791, 911]), n_dist=0, opaque_frame=False)
        for backend in (0, 1):
            ag = PhaseKDynaAgent(Config(seed=791, backend=backend, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=32))
            if backend == 0:
                ent_before = ag.core.c_v_ent.copy()
                blk_before = ag.core.c_v_blk.copy()
            else:
                ent_before = ag.core.Wv_ent.copy()
                blk_before = ag.core.Wv_blk.copy()
            for t in range(3):
                w = K3R._two_room(sc, np.random.default_rng([791, 912, t]))
                w.max_steps = 48
                K3R._her_trajectory(ag, w, np.random.default_rng([791, 913, t]), True, 48)
            w_eval = K3R._two_room(sc, np.random.default_rng([791, 914]))
            w_eval.max_steps = 48
            GATES._run_ep(ag, w_eval)
            if backend == 0:
                d_ent = float(np.linalg.norm(ag.core.c_v_ent - ent_before))
                d_blk = float(np.linalg.norm(ag.core.c_v_blk - blk_before))
            else:
                d_ent = float(np.linalg.norm(ag.core.Wv_ent - ent_before))
                d_blk = float(np.linalg.norm(ag.core.Wv_blk - blk_before))
            self.assertGreater(d_ent, 0.0, f"backend {backend}: zero gradient on entity V_theta head")
            self.assertGreater(d_blk, 0.0, f"backend {backend}: zero gradient on barrier V_theta head")
            ag.core.consolidate_scope()
            ps = ag.core.params()
            self.assertEqual(len(ag.core.F_tot), len(ps))
            self.assertEqual(len(ag.core.anchor), len(ps))
            self.assertGreater(float(np.sum(ag.core.F_tot[-1])), 0.0)
            self.assertGreater(float(np.sum(ag.core.F_tot[-2])), 0.0)

    def test_delta_mut_hash_ignores_passive_clutter(self) -> None:
        es0 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        ep0 = np.zeros((8, 3), dtype=np.int64)
        cm = np.array([True, True, False, False, False, False, False, False], dtype=bool)
        mh0 = DY.delta_mut_hash(es0, ep0, es0, ep0, 8, 2, causal_mask=cm)
        es_clut = es0.copy()
        es_clut[3] = 42
        ep_clut = ep0.copy()
        ep_clut[4, 0] = 9
        mh_clut = DY.delta_mut_hash(es_clut, ep_clut, es0, ep0, 8, 2, causal_mask=cm)
        self.assertEqual(mh0, mh_clut)
        es_causal = es0.copy()
        es_causal[1] = 19
        mh_causal = DY.delta_mut_hash(es_causal, ep0, es0, ep0, 8, 2, causal_mask=cm)
        self.assertNotEqual(mh0, mh_causal)

    def test_multiscale_tile_indices_distinct_scales(self) -> None:
        idx_a, key_a = DY.tile_indices(np.array([2.0, 0.0, 0.0]), 2, 0, -1, 0, 0, 77)
        idx_b, key_b = DY.tile_indices(np.array([3.0, 0.0, 0.0]), 2, 0, -1, 0, 0, 77)
        idx_v, _ = DY.tile_indices(np.array([2.0, 0.0, 0.0]), 2, 1, -1, 0, 0, 77)
        self.assertNotEqual(key_a, key_b)
        self.assertNotEqual(int(idx_a[0]), int(idx_b[0]))  # exact cell differs
        self.assertNotEqual(int(idx_a[1]), int(idx_b[1]))  # unit cell (orientation-free) differs
        self.assertEqual(int(idx_a[2]), int(idx_b[2]))     # 2x coarse tile shared
        self.assertEqual(int(idx_a[3]), int(idx_b[3]))     # 4x coarse tile shared
        self.assertNotEqual(int(idx_a[0]), int(idx_v[0]))  # orientation enters the exact tile only
        self.assertEqual(int(idx_a[1]), int(idx_v[1]))
        # Value transfer: one backup at s_a moves V(s_b) by the shared-tile Gram fraction (coarse tiles 2 and 3)
        tw = DY.TILE_W.astype(np.float64)
        n2 = float(np.dot(tw, tw))
        share_adj = float(tw[2] ** 2 + tw[3] ** 2) / n2
        share_turn = float(tw[1] ** 2 + tw[2] ** 2 + tw[3] ** 2) / n2
        self.assertLess(DY.ALPHA_FAST * share_turn, 0.10)  # diagonally dominant: turning in place cross-talk < 0.10
        self.assertTrue(np.all(DY.BANK_MOD_U == DY.F_FAST // DY.K_TILE))
        pl = DY.Dyna2Planner(seed=791)
        _, key_g = DY.tile_indices(np.array([1.0, 0.0, 0.0]), 2, 0, -1, 0, 0, 77)
        sl = pl.push_state(idx_a, key_a, -10.0, np.array([0], dtype=np.int64), idx_a[None, :],
                           np.array([key_g], dtype=np.int64), np.array([0.0]), np.array([True]), np.array([False]))
        vb_before = pl.v_fast(idx_b)
        pl.run_backups(1)
        delta_a = pl.slot_v(sl) - (-10.0)
        self.assertAlmostEqual(delta_a, DY.ALPHA_FAST * 9.0, places=4)
        self.assertAlmostEqual(pl.v_fast(idx_b) - vb_before, share_adj * delta_a, places=4)

    def test_deceptive_lookalike_decoy_discarded_online(self) -> None:
        seed = 791
        sch2 = GATES.K2W.stage_schemas(seed)
        ag = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATES.GATE_B,
                                    use_entity_analogy=1, consolidate_analogy=1))
        for ep in range(10):
            GATES._run_ep(ag, WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([seed, 950, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
            if int(ag.kin.c_n[0]) >= 1:
                break
        sc = WD.make_gschema(np.random.default_rng([seed, 951]), n_dist=0, opaque_frame=False)
        for t in range(4):
            w = GATES._two_room_fast(sc, np.random.default_rng([seed, 952, t]), max_steps=64)
            K3R._her_trajectory(ag, w, np.random.default_rng([seed, 953, t]), True, 64)
        self.assertGreaterEqual(ag.bank.count(), 2)
        key_r = int(np.argmax(ag.bank.beta_hat()[:, AN.B_ACQ]))
        # Extract Domain A key's visual attribute rows so the decoy looks visually identical to key_r
        w_ref = GATES._two_room_fast(sc, np.random.default_rng([seed, 954]), max_steps=64)
        o_ref = w_ref.observe()
        key_pos_ref = tuple(w_ref.items[0].pos)
        key_e = -1
        for e in range(o_ref.ids.shape[0]):
            if (e != int(o_ref.focal[0]) and o_ref.cont[e, 1] > 0.5
                    and int(round(o_ref.cont[e, 2])) == key_pos_ref[0]
                    and int(round(o_ref.cont[e, 3])) == key_pos_ref[1]):
                key_e = e
                break
        self.assertGreaterEqual(key_e, 0)
        key_disc_rows = o_ref.disc[o_ref.disc[:, 0] == key_e]
        # Novel scope B locked room with a real working key + a visually deceptive lookalike decoy (exact key_r visual)
        sc_b = WD.make_gschema(np.random.default_rng([seed, 955]), n_dist=0, opaque_frame=False)
        w_dec = GATES._two_room_fast(sc_b, np.random.default_rng([seed, 956]), max_steps=128)
        w_dec.lay.items = [w_dec.items[0]]
        w_dec.items = [w_dec.items[0]]
        base_obs = w_dec.observe
        key_pos = tuple(w_dec.items[0].pos)
        # Place decoy adjacent in front of focal (distance 1)
        f0 = w_dec.pos.copy()
        dx_f, dy_f = WD.DIRS[int(w_dec.ori)]
        dec_pos = (int(np.clip(f0[0] + dx_f, 1, w_dec.lay.w // 2 - 1)), int(np.clip(f0[1] + dy_f, 1, w_dec.lay.h - 2)))
        if dec_pos == tuple(f0.tolist()) or dec_pos == key_pos:
            dec_pos = (int(f0[0]), max(1, int(f0[1]) - 1))
        dec_id = np.array([987654], dtype=np.int64)

        def wrap_obs(o: WD.Obs) -> WD.Obs:
            n0 = o.ids.shape[0]
            d_rows = key_disc_rows.copy()
            d_rows[:, 0] = n0
            c_row = np.zeros((1, o.cont.shape[1]), dtype=np.float64)
            c_row[0, 0], c_row[0, 1], c_row[0, 2], c_row[0, 3] = float(n0), 1.0, float(dec_pos[0]), float(dec_pos[1])
            return WD.Obs(np.concatenate([o.ids, dec_id]), o.focal, np.concatenate([o.disc, d_rows], axis=0),
                          np.concatenate([o.cont, c_row], axis=0), o.dims, o.edges, o.acts, o.goals, o.prompt, o.flags, o.reward)

        ag.begin_episode()
        dec_p = -1
        init_phi = 0.0
        min_phi = 1.0
        while not w_dec.done():
            ow = wrap_obs(base_obs())
            raw = ag.select(ow)
            if dec_p < 0:
                p_cur = ag._dyna_p
                hit_d = np.flatnonzero(p_cur.ids == int(dec_id[0]))
                if hit_d.size:
                    dec_p = int(ag.ent_proto[int(hit_d[0])])
                    init_phi = float(ag.ana.phi_post[dec_p, key_r])
            ca = w_dec.canon_of_raw(raw)
            w_dec.step(ca)
            ag.observe(wrap_obs(base_obs()))
            if 0 <= dec_p < ag.ana.n_protos:
                min_phi = min(min_phi, float(ag.ana.phi_post[dec_p, key_r]))
        ag.end_episode()
        self.assertGreater(init_phi, 0.25, f"analogy should initially fire on lookalike decoy, got {init_phi}")
        self.assertLess(min_phi, 0.01, f"decoy should be discarded after failed interaction, got {min_phi}")
        self.assertTrue(w_dec.solved(), f"agent should solve room via real key after discarding decoy (steps={w_dec.steps})")

    def test_gen_r3a_fast_bit_identical(self) -> None:
        sch = WD.stage_schemas(791)
        w_ref = WD.gen_r3a(np.random.default_rng([791, 861]), sch["R3a"])
        w_fast = GATES._gen_r3a_fast(np.random.default_rng([791, 861]), sch["R3a"])
        self.assertEqual(w_fast.optimal, w_ref.optimal)
        self.assertEqual(w_fast.max_steps, w_ref.max_steps)
        self.assertEqual(tuple(w_fast.pos.tolist()), tuple(w_ref.pos.tolist()))
        self.assertEqual(w_fast.ori, w_ref.ori)
        self.assertEqual(w_fast.lay.goal, w_ref.lay.goal)
        self.assertEqual([it.pos for it in w_fast.items], [it.pos for it in w_ref.items])
        self.assertEqual([d.pos for d in w_fast.doors], [d.pos for d in w_ref.doors])

    def test_gen_r1a_fast_bit_identical(self) -> None:
        sch = WD.stage_schemas(791)
        for ep in (0, 1, 2, 4, 8):
            w_ref = WD.gen_r1a(np.random.default_rng([791, 900 + ep]), sch["R1"], ep)
            w_fast = GATES._gen_r1a_fast(np.random.default_rng([791, 900 + ep]), sch["R1"], ep)
            self.assertEqual(w_fast.optimal, w_ref.optimal)
            self.assertEqual(w_fast.max_steps, w_ref.max_steps)
            self.assertEqual(tuple(w_fast.pos.tolist()), tuple(w_ref.pos.tolist()))
            self.assertEqual(w_fast.ori, w_ref.ori)
            self.assertEqual(w_fast.lay.goal, w_ref.lay.goal)
            self.assertEqual([it.pos for it in w_fast.items], [it.pos for it in w_ref.items])
            self.assertEqual([d.pos for d in w_fast.doors], [d.pos for d in w_ref.doors])

    def test_scratch_bytes_dyna_and_astar(self) -> None:
        ag_d = KDR.make_agent("dyna2_entity_full", 791, b=96)
        sb_d = KDR._scratch_bytes(ag_d)
        self.assertEqual(sb_d["w_fast"], 16384)
        self.assertGreater(sb_d["priority_ring"], 0)
        self.assertGreater(sb_d["rollout_fringe"], 0)
        self.assertEqual(sb_d["search_workspace"], 0)
        self.assertGreater(sb_d["temp_analogy"], 0)
        self.assertGreater(sb_d["total_scratch"], sb_d["w_fast"])
        ag_a = KDR.make_agent("astar_k3_parent", 791, b=0)
        sb_a = KDR._scratch_bytes(ag_a)
        self.assertIn("search_workspace", sb_a)
        self.assertIn("sweep", sb_a)
        self.assertGreater(sb_a["total_scratch"], 0)

    def test_b_v2_switch_registration_and_arity2_filter(self) -> None:
        bank = AN.EntityConceptBank()
        ana = AN.TempEntityAnalogy()
        ana.reset(0)
        ana.n_protos = 3
        ana.scene_aff[1, 0] = 1.0
        ana.k_obs[1, AN.B_V2] = 1.0
        ana.n_obs[1, AN.B_V2] = 1.0
        confirm, novel = ana.consolidation_candidates(0, bank)
        self.assertEqual(confirm, [])
        self.assertIn(1, novel)

    def test_strict_budget_le_b_backups(self) -> None:
        for b_lim in (0, 16):
            ag = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=b_lim))
            sch2 = GATES.K2W.stage_schemas(791)
            w = WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([791, 911]), sch2["S1"], False, 2.5))
            ag.begin_episode()
            for _ in range(12):
                if w.done():
                    break
                b_before = ag.dyna.backups_total
                raw = ag.select(w.observe())
                delta_b = ag.dyna.backups_total - b_before
                self.assertLessEqual(delta_b, b_lim, f"backups {delta_b} exceeded dyna_b={b_lim}")
                w.step(w.canon_of_raw(raw))
                ag.observe(w.observe())
            ag.end_episode()

    def test_no_entity_analogy_zero_ix_leakage(self) -> None:
        ag = KDR.make_agent("dyna2_no_entity_analogy", 791, b=96)
        self.assertEqual(int(ag.cfg.use_entity_analogy), 0)
        sch = WD.stage_schemas(791)
        w = GATES._episode_world_fast(791, "R1a", 0, sch)
        GATES._run_ep(ag, w)
        self.assertTrue(bool(np.all(ag.cz.ix_ent == -1)))
        self.assertTrue(bool(np.all(ag.cz.ix_col == -1)))
        self.assertTrue(bool(np.all(ag.ana.phi_post == 0.0)))

    def test_gate_gd4_prioritized_chain(self) -> None:
        res = GATES.gate_gd4(791)
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["B16_prioritized"]["zero_extra_env_steps"])
        self.assertLessEqual(res["B16_prioritized"]["backups"], 16)

    def test_gate_gd2_standalone_strict(self) -> None:
        res = GATES.gate_gd2(791)
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["open_bypass"]["steps"], 8)
        self.assertEqual(res["open_bypass"]["pickups"], 0)
        self.assertEqual(res["locked_route"]["steps"], 12)
        self.assertEqual(res["locked_route"]["pickups"], 1)

    def test_w_fast_non_degenerate_and_no_tr_v(self) -> None:
        pl = DY.Dyna2Planner(seed=791)
        self.assertFalse(hasattr(pl, "tr_v"))
        s0_idx, s0_key = DY.tile_indices(np.array([0, 0, 0], dtype=np.float64), 1, 0, -1, 0, 0, 777)
        s1_idx, s1_key = DY.tile_indices(np.array([1, 0, 0], dtype=np.float64), 1, 0, -1, 0, 0, 777)
        b0 = pl.backups_total
        sl = pl.push_state(s0_idx, s0_key, -10.0, np.array([0], dtype=np.int64),
                           s1_idx[None, :], np.array([s1_key], dtype=np.int64),
                           np.array([0.0], dtype=np.float64), np.array([True], dtype=bool),
                           np.array([False], dtype=bool))
        # push_state must perform 0 uncounted backups
        self.assertEqual(pl.backups_total, b0)
        v_before = pl.slot_v(sl)
        pl.run_backups(1)
        self.assertEqual(pl.backups_total, b0 + 1)
        v_after = pl.slot_v(sl)
        self.assertGreater(v_after, v_before + 1.0)
        # Zeroing w_fast must immediately change slot_v back to V_theta
        pl.w_fast[...] = 0.0
        self.assertAlmostEqual(pl.slot_v(sl), v_before, places=5)

    def test_strict_budget_b1_and_b16_expansions(self) -> None:
        for b_lim in (1, 16):
            ag = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=b_lim))
            sch2 = GATES.K2W.stage_schemas(791)
            w = WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([791, 912]), sch2["S1"], False, 2.5))
            ag.begin_episode()
            for _ in range(10):
                if w.done():
                    break
                b0 = ag.dyna.backups_total
                l0 = ag.dyna.lookahead_expansions
                raw = ag.select(w.observe())
                self.assertLessEqual(ag.dyna.backups_total - b0, b_lim)
                self.assertLessEqual(ag.dyna.lookahead_expansions - l0, b_lim)
                w.step(w.canon_of_raw(raw))
                ag.observe(w.observe())
            ag.end_episode()

    def test_continuous_r2_non_hundredth_scales(self) -> None:
        import math
        for idx_s, c_scale in enumerate((1.0 / 3.0, 1.25, math.sqrt(2.0) / 2.0)):
            sc_c = WD.make_gschema(np.random.default_rng([791, 520 + idx_s]), n_dist=0, opaque_frame=False)
            ag_c = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATES.GATE_B))
            sch2 = GATES.K2W.stage_schemas(791)
            for ep_c in range(10):
                w_cs1 = GATES._ContinuousSpatialS1(
                    WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([791, 530 + idx_s, ep_c]),
                                                sch2["S1"], ep_c % 2 == 1, 2.5)),
                    coord_scale=c_scale,
                )
                GATES._run_ep(ag_c, w_cs1)
                if int(ag_c.kin.c_n[0]) >= 1:
                    break
            for ci, kpos in enumerate(((1, 3), (2, 1))):
                w_ct = GATES._ContinuousR2UnlockWorld(sc_c, np.random.default_rng([791, 540 + idx_s, ci]),
                                                      max_steps=64, coord_scale=c_scale, key_pos=kpos)
                GATES.K3R._her_trajectory(ag_c, w_ct, np.random.default_rng([791, 550 + idx_s, ci]), True, 64)
            w_eval = GATES._ContinuousR2UnlockWorld(sc_c, np.random.default_rng([791, 560 + idx_s]),
                                                    max_steps=64, coord_scale=c_scale, key_pos=(1, 1))
            r_eval = GATES._run_ep(ag_c, w_eval)
            self.assertEqual(r_eval["solved"], 1, f"Failed continuous R^2 at coord_scale={c_scale}: {r_eval}")

    def test_epistemic_open_is_pure_bookkeeping(self) -> None:
        ag = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=16))
        ag.begin_episode()
        ctx = PL.Ctx()
        ctx.d = 1
        ctx.na = 2
        ctx.ne = 1
        ctx.ix_cand = np.array([True, False])
        ctx.forbid = np.zeros(2, dtype=bool)
        ctx.ix_tried = np.zeros(0, dtype=np.int64)
        nd = (np.zeros((1, API.D_MAX), dtype=np.int64), np.zeros(1, dtype=np.int64),
              np.full(1, -1, dtype=np.int64), np.ones((1, API.NE_ACT), dtype=np.int64),
              np.zeros((1, API.NE_ACT, API.D_MAX), dtype=np.int64), np.zeros(1, dtype=np.int64))
        # Not a spatial focal-position goal: goal execution is never vetoed
        self.assertFalse(ag._dyna_epistemic_open(ctx, nd))
        # Spatial goal separated from the focal position (separation stubbed): untried interaction -> probe
        ctx.goal_kind = PL.GK_FOCAL_POS
        ctx.goal_j = -1
        ag.dyna.sep_for = lambda *a, **k: 1.0
        self.assertTrue(ag._dyna_epistemic_open(ctx, nd))
        ctx.ix_tried = np.sort(PL.ix_key(np.array([0]), np.array([1]), np.array([0])))
        self.assertFalse(ag._dyna_epistemic_open(ctx, nd))
        # An open path to the goal: goal value wins, no probe even when untried
        ctx.ix_tried = np.zeros(0, dtype=np.int64)
        ag.dyna.sep_for = lambda *a, **k: 0.0
        self.assertFalse(ag._dyna_epistemic_open(ctx, nd))
        del ag.dyna.sep_for
        ag.end_episode()

    def test_v_theta_ungated_on_open_states(self) -> None:
        for backend in (0, 1):
            core = RC.RelCore(backend=backend, seed=791, ewc_mode=0, use_dyna_v=1)
            n, m = 6, 2
            rng = np.random.default_rng(7)
            d0 = np.arange(1, n + 1, dtype=np.float64)
            z = rng.standard_normal((n, RC.D))
            q = rng.standard_normal((n, RC.D))
            er = rng.standard_normal((n, m, RC.D))
            rm = np.ones((n, m), dtype=bool)
            de = rng.uniform(0, 5, (n, m))
            gm = np.zeros(n, dtype=bool)
            v0 = core.v_potential(d0, z, q, er, rm, er, rm, gm, d_ent=de)
            self.assertFalse(np.allclose(v0, -d0))  # learned heads contribute without any topological gate
            w_before = core.w_v.copy()
            core.train_v_theta(d0, z, q, er, rm, er, rm, gm, -d0 - 3.0, steps=4, d_ent=de)
            self.assertGreater(float(np.abs(core.w_v - w_before).sum()), 0.0)

    def test_analogy_operator_trained(self) -> None:
        for backend in (0, 1):
            core = RC.RelCore(backend=backend, seed=791, ewc_mode=0, use_dyna_v=1)
            rng = np.random.default_rng(8)
            e_star = rng.standard_normal((3, RC.D))
            e_star /= np.linalg.norm(e_star, axis=1, keepdims=True)
            e_p = rng.standard_normal((4, RC.D))
            e_p /= np.linalg.norm(e_p, axis=1, keepdims=True)
            before = [x.copy() for x in ((core.c_ana,) if backend == 0 else (core.Wa_mlp, core.ba_mlp))]
            core.train_analogy(e_p, e_star, np.array([0, 1, 2, 0]), steps=3)
            after = (core.c_ana,) if backend == 0 else (core.Wa_mlp, core.ba_mlp)
            self.assertGreater(sum(float(np.abs(a - b).sum()) for a, b in zip(after, before)), 0.0)

    def test_import_persistent_state_preserves_runtime_cfg(self) -> None:
        ag_src = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=192))
        blob = ag_src.export_persistent_state()
        ag_dst = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=0,
                                        freeze_weights=1, use_entity_analogy=0, consolidate_analogy=0))
        ag_dst.import_persistent_state(blob)
        self.assertEqual(int(ag_dst.cfg.dyna_b), 0)
        self.assertEqual(int(ag_dst.cfg.freeze_weights), 1)
        self.assertTrue(ag_dst.weights_frozen)
        self.assertEqual(int(ag_dst.cfg.use_entity_analogy), 0)
        self.assertEqual(int(ag_dst.cfg.consolidate_analogy), 0)

    def test_plan_explore_b0_zero_rollouts(self) -> None:
        ag = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=0))
        sch2 = GATES.K2W.stage_schemas(791)
        w = WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([791, 913]), sch2["S1"], False, 2.5))
        ag.begin_episode()
        for _ in range(10):
            if w.done():
                break
            raw = ag.select(w.observe())
            self.assertEqual(ag.dyna.lookahead_expansions, 0)
            self.assertEqual(ag.dyna.backups_total, ag.dyna.real_updates)
            self.assertEqual(int(ag.dyna_cnt[API.DC_SIM_BACKUPS]), 0)
            w.step(w.canon_of_raw(raw))
            ag.observe(w.observe())
            self.assertEqual(int(ag.dyna_cnt[API.DC_SIM_BACKUPS]), 0)
        ag.end_episode()

    def test_observe_cont_recalibration_after_turn(self) -> None:
        c_scale = 1.0 / 3.0
        sc_c = WD.make_gschema(np.random.default_rng([791, 571]), n_dist=0, opaque_frame=False)
        w = GATES._ContinuousR2UnlockWorld(sc_c, np.random.default_rng([791, 572]),
                                           max_steps=32, coord_scale=c_scale, key_pos=(1, 1))
        ag = PhaseKDynaAgent(Config(seed=791, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=16))
        ag.begin_episode()
        obs0 = w.observe()
        ag.select(obs0)
        s = ag.scope
        # Step 0: pure turn East (df_l1 == 0) must NOT lock pos_scale
        ag.pos_scale[s] = 1.5
        ag.pos_scale_locked[s] = np.uint8(0)
        w.step(1)  # turn right (East, facing open cell (2, 2))
        ag.observe(w.observe())
        self.assertEqual(int(ag.pos_scale_locked[s]), 0)
        # Step 1: force wrong scale after select() and execute spatial move East (df_l1 == 1/3)
        pos_before = w.pos.copy()
        ag.select(w.observe())
        ag.pos_scale[s] = 1.5
        ag.pos_scale_locked[s] = np.uint8(0)
        w.step(2)  # move forward East -> (2, 2)
        ag.observe(w.observe())
        self.assertGreater(float(np.abs(w.pos - pos_before).sum()), 0.5)
        self.assertEqual(int(ag.pos_scale_locked[s]), 1)
        self.assertAlmostEqual(float(ag.pos_scale[s]), 3.0, places=3)
        ag.end_episode()

    def test_gd3_pi06_resume_bit_identical(self) -> None:
        seed = 791
        sch = WD.stage_schemas(seed)
        sch2 = GATES.K2W.stage_schemas(seed)
        ag_s1 = PhaseKDynaAgent(Config(seed=seed, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATES.GATE_B))
        for ep in range(10):
            GATES._run_ep(ag_s1, WD.Spatial(GATES.K2W.gen_s1(np.random.default_rng([seed, 100, ep]), sch2["S1"], ep % 2 == 1, 2.5)))
            if int(ag_s1.kin.c_n[0]) >= 1:
                break
        for ep in (0, 1, 2, 4):
            GATES._run_ep(ag_s1, GATES._episode_world_fast(seed, "R1a", ep, sch))
        # Episode 1 on R3a
        w1 = GATES._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
        GATES._run_ep(ag_s1, w1)
        self.assertEqual(w1.doors[1].state, WD.SEALED)
        # Export PI06 after Episode 1 and import into a fresh agent
        blob1 = ag_s1.export_persistent_state()
        ag_rt = PhaseKDynaAgent(Config(seed=seed + 77, planner_mode=API.PM_DYNA2, sweep=0, dyna_b=GATES.GATE_B))
        ag_rt.import_persistent_state(blob1)
        # Run Episode 2 on both in-memory ag_s1 and fresh PI06-restored ag_rt
        w2_mem = GATES._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
        w2_rt = GATES._gen_r3a_fast(np.random.default_rng([seed, 861]), sch["R3a"])
        r_mem = GATES._run_ep(ag_s1, w2_mem)
        r_rt = GATES._run_ep(ag_rt, w2_rt)
        self.assertEqual(r_mem["solved"], 1, r_mem)
        self.assertEqual(r_rt, r_mem)
        self.assertEqual(ag_s1.export_persistent_state(), ag_rt.export_persistent_state())

    def test_all_six_verification_gates_seed_791(self) -> None:
        res = GATES.run_all_gates(791)
        for name, g in res["gates"].items():
            self.assertTrue(g["passed"], f"{name} failed: {g}")


if __name__ == "__main__":
    unittest.main()
