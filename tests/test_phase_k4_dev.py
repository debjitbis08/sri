"""Basic unit tests for Phase K.4 (docs/phase-k4-design.md).

Fixtures use synthetic inputs. The tabular backend regression uses seed 791 for agent initialization.
The startup gates and the development and reserved curricula are not run here.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import phase_j_contract as PJR
from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_k4_gates as GATES
from experiments import phase_k4_step_a as STEPA
from src.phase_k4_core import Config, PhaseK4Agent
from src.phase_k4_core import analogy as AN
from src.phase_k4_core import api as API
from src.phase_k4_core import persist as PS
from src.phase_k4_core import planner as PL
from src.phase_k4_core import planner_brtdp as PB
from src.phase_k4_core import relcore as RC

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "phase_k4_core"
SYNTH_SEED = 12345
CA_RC_Y = __import__('src.phase_k4_core.causal', fromlist=['RC_Y']).RC_Y
assert SYNTH_SEED not in (791,) + STEPA.DEV_SEEDS + STEPA.RESERVED_SEEDS


def _open_room(sc, max_steps: int = 30) -> WD.GridWorld:
    walls = np.zeros((5, 7), dtype=bool)
    walls[0, :] = walls[4, :] = True
    walls[:, 0] = walls[:, 6] = True
    lay = WD.GLayout(w=7, h=5, walls=walls, items=[], doors=[], goal=(5, 2))
    return WD.GridWorld(lay, sc, (1, 2), 0, np.random.default_rng([SYNTH_SEED, 1]), int(max_steps), optimal=1)


def _locked_key_room(sc) -> WD.GridWorld:
    """Synthetic two-room LOCKED door with a key in the start room (scripted contrast fixture)."""
    lay = WD._room(9)
    lay.walls[1:8, 4] = True
    lay.walls[4, 4] = False
    lay.doors = [WD.Door((4, 4), WD.LOCKED)]
    lay.items = [WD.Item("key", 0, (2, 2))]
    lay.goal = (6, 4)
    w = WD.GridWorld(lay, sc, (1, 4), 0, np.random.default_rng([SYNTH_SEED, 3]), 1)
    w.optimal = WD.grid_optimal(w)
    w.max_steps = 60
    return w


def _script(ag: PhaseK4Agent, w, acts: list[int]) -> None:
    for a in acts:
        if not w.done():
            K3R.inject(ag, w, a)


class TestPhaseK4Static(unittest.TestCase):
    def test_language_independence_audit(self) -> None:
        res = PJR.verify_language_independence(CORE_DIR)
        self.assertTrue(res["passed"], f"Violations: {res['violations'][:10]}")

    def test_anti_shortcut_audit(self) -> None:
        res = GATES._anti_shortcut_audit()
        self.assertTrue(res["passed"], res)

    def test_no_dyna_module(self) -> None:
        self.assertFalse((CORE_DIR / "dyna.py").exists())

    def test_parameter_parity_and_single_basis(self) -> None:
        c0 = RC.RelCore(backend=0, seed=SYNTH_SEED, ewc_mode=0, use_dyna_v=1)
        c1 = RC.RelCore(backend=1, seed=SYNTH_SEED, ewc_mode=0, use_dyna_v=1)
        self.assertEqual(len(c0.basis_tensors()), 1)
        self.assertEqual(len(c1.basis_tensors()), 0)
        n0, n1 = RC.param_count(0, 1), RC.param_count(1, 1)
        self.assertLessEqual(abs(n1 - n0), RC.PARAM_TOL * n0)


class TestPhaseK4Persistence(unittest.TestCase):
    def test_frozen_unseen_scope_keeps_learned_hash(self) -> None:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED, freeze_weights=1))
        sc = WD.make_rschema(np.random.default_rng([SYNTH_SEED, 80]), ["reagent", "sw_true", "vessel"], 3, 7)
        w = WD.RelWorld(sc, np.random.default_rng([SYNTH_SEED, 81]), ["reagent"], ["sw_true"],
                        True, False, False, 0, 10)
        digest = agent.learned_state_sha256()
        agent.begin_episode()
        _script(agent, w, [w.actions.index(a) for a in ("process", ("take", "reagent"), ("act", "sw_true"), "process")])
        self.assertTrue(w.solved())
        self.assertEqual(agent.scope, API.EPH)
        self.assertGreater(agent.cz.scope_contexts(API.EPH).size, 0)
        agent.bank.proto_conf[API.EPH, 1] = 1
        agent.bank.proto_concept[API.EPH, 1] = 0
        agent.pos_scale[API.EPH], agent.pos_scale_locked[API.EPH] = 3.0, 1
        self.assertEqual(agent.learned_state_sha256(), digest)
        self.assertEqual(float(agent.pos_scale[API.EPH]), 3.0)
        self.assertEqual(int(agent.bank.proto_conf[API.EPH, 1]), 1)
        agent.end_episode()
        self.assertEqual(agent.learned_state_sha256(), digest)

    def test_shared_public_backend_parameter_names_match(self) -> None:
        rel_methods = dict(inspect.getmembers(RC.RelCore, inspect.isfunction))
        tab_methods = dict(inspect.getmembers(RC.TabCore, inspect.isfunction))
        shared = {name for name in rel_methods.keys() & tab_methods.keys() if not name.startswith("_")}
        self.assertTrue({"train_align_we", "train_analogy"} <= shared)
        for name in sorted(shared):
            with self.subTest(method=name):
                self.assertEqual(tuple(inspect.signature(rel_methods[name]).parameters),
                                 tuple(inspect.signature(tab_methods[name]).parameters))

    def test_tabular_backend_confirms_analogy_and_roundtrips(self) -> None:
        agent = PhaseK4Agent(Config(seed=791, backend=2))
        agent.begin_episode()
        source = agent.kin.add_scope(np.array([101]), np.array([1]), 0, 1, ephemeral=False)
        agent.scope = source
        pairs = np.zeros(API.PAIR_CAP, dtype=np.int64)
        pairs[0] = 11
        key = agent.kin.proto(source, 201, pairs)
        pairs[0] = 12
        other = agent.kin.proto(source, 202, pairs)
        n, _, source_pairs = agent._p_table(source)
        scene = np.zeros_like(agent.ana.scene_aff)
        scene[[key, other], 0] = 1.0
        agent.ana.sync_protos(source, agent.bank, agent.core, source_pairs, n, scene, 1)
        for _ in range(8):
            agent.ana.observe_behavior(key, AN.B_ACQ, 1, agent.bank)
            agent.ana.observe_behavior(other, AN.B_MUT, 1, agent.bank)
        agent.end_episode()
        self.assertEqual(agent.bank.count(), 2)
        concept = int(agent.bank.proto_concept[source, key])

        agent.begin_episode()
        target = agent.kin.add_scope(np.array([102]), np.array([1]), 0, 1, ephemeral=False)
        agent.scope = target
        pairs[0] = 13
        target_key = agent.kin.proto(target, 203, pairs)
        n, _, target_pairs = agent._p_table(target)
        scene.fill(0.0)
        scene[target_key, 0] = 1.0
        agent.ana.sync_protos(target, agent.bank, agent.core, target_pairs, n, scene, 1)
        for _ in range(8):
            agent.ana.observe_behavior(target_key, AN.B_ACQ, 1, agent.bank)
        confirm, _ = agent.ana.consolidation_candidates(target, agent.bank)
        self.assertEqual(confirm, [(target_key, concept)])
        agent.end_episode()
        self.assertEqual(int(agent.dyna_cnt[API.DC_CONSOLIDATED]), 1)
        self.assertEqual(int(agent.bank.proto_conf[target, target_key]), 1)
        self.assertEqual(int(agent.bank.proto_concept[target, target_key]), concept)

        blob = agent.export_persistent_state()
        restored = PhaseK4Agent(Config(seed=791, backend=2))
        restored.import_persistent_state(blob)
        self.assertEqual(restored.export_persistent_state(), blob)

    def test_pi07_budget_and_roundtrip_all_arms(self) -> None:
        for arm in STEPA.ARMS:
            ag = STEPA.make_agent(arm, SYNTH_SEED)
            blob = ag.export_persistent_state()
            self.assertLess(len(blob), API.PERSISTENT_BUDGET_BYTES, arm)
            clone = STEPA.make_agent(arm, SYNTH_SEED + 1)
            clone.import_persistent_state(blob)
            self.assertEqual(ag.persistent_state_sha256(), clone.persistent_state_sha256(), arm)

    def test_pi07_magic_rejects_pi06(self) -> None:
        self.assertEqual(PS.MAGIC, 0x50_4B_30_37)
        blob = PS.pack([np.zeros(3)])
        bad = np.asarray([0x50_4B_30_36], dtype="<i8").tobytes() + blob[8:]
        with self.assertRaises(ValueError):
            PS.unpack(bad)
        self.assertTrue(np.array_equal(PS.unpack(blob)[0], np.zeros(3)))

    def test_import_preserves_runtime_cfg(self) -> None:
        src = PhaseK4Agent(Config(seed=SYNTH_SEED))
        blob = src.export_persistent_state()
        dst = PhaseK4Agent(Config(seed=SYNTH_SEED, n_brtdp=7, use_options=0, use_belief=0, freeze_weights=1,
                                  use_entity_analogy=0, consolidate_analogy=0))
        dst.import_persistent_state(blob)
        self.assertEqual((dst.cfg.n_brtdp, dst.cfg.use_options, dst.cfg.use_belief), (7, 0, 0))
        self.assertTrue(dst.weights_frozen)
        self.assertEqual((dst.cfg.use_entity_analogy, dst.cfg.consolidate_analogy), (0, 0))

    def test_config_vector_roundtrip(self) -> None:
        c = Config(seed=SYNTH_SEED, use_options=0, n_brtdp=5, use_belief=0)
        v = c.vector()
        self.assertEqual(v.size, Config.FIELDS)
        d = Config()
        d.load(v)
        self.assertTrue(np.array_equal(d.vector(), v))


class TestPhaseK4BetaBinomial(unittest.TestCase):
    def _bank(self) -> AN.EntityConceptBank:
        bank = AN.EntityConceptBank()
        e = np.ones(RC.D, dtype=np.float64) / np.sqrt(RC.D)
        for _ in range(2):
            bank.register_concept(e, np.zeros(AN.F_BETA), np.zeros(AN.F_BETA))
        return bank

    def test_c_hat_posterior_mean(self) -> None:
        bank = self._bank()
        ch = AN.C_CARRY_UNLOCK
        self.assertAlmostEqual(float(bank.c_hat(ch)[0, 1]), 0.05)
        bank.record_coupling(0, 1, ch, 1)
        self.assertAlmostEqual(float(bank.c_hat(ch)[0, 1]), 1.05 / 2.0)
        bank.record_coupling(0, 1, ch, 0)
        self.assertAlmostEqual(float(bank.c_hat(ch)[0, 1]), 1.05 / 3.0)
        self.assertEqual((float(bank.C_k[0, 1, ch]), float(bank.C_n[0, 1, ch])), (1.0, 2.0))
        c = bank.c_hat(ch)
        self.assertTrue(np.all((c > 0.0) & (c < 1.0)))

    def test_record_coupling_ignores_unregistered(self) -> None:
        bank = self._bank()
        bank.record_coupling(0, 5, AN.C_CARRY_UNLOCK, 1)
        self.assertEqual(float(bank.C_n.sum()), 0.0)

    def test_coupling_score_uses_c_hat(self) -> None:
        bank = self._bank()
        ana = AN.TempEntityAnalogy()
        ana.n_protos = 2
        for p, r in ((0, 0), (1, 1)):
            ana.gamma[p] = 1.0
            ana.vis_prior[p, r] = 50.0
            ana.recompute_proto(p, bank)
        before = ana.coupling_score(0, 1, AN.C_CARRY_UNLOCK, bank)
        bank.record_coupling(0, 1, AN.C_CARRY_UNLOCK, 1)
        after = ana.coupling_score(0, 1, AN.C_CARRY_UNLOCK, bank)
        self.assertGreater(after, before)
        self.assertLess(before, 0.2)


class TestPhaseK4Planner(unittest.TestCase):
    @staticmethod
    def _one_option(kind: int, mech: int, succ: tuple, fail: tuple) -> PB.Wave:
        wave = PB.Wave()
        wave.n_opt = 1
        wave.kind, wave.mech = np.array([kind]), np.array([mech])
        wave.first, wave.a, wave.kp = np.array([0]), np.array([0]), np.array([3])
        wave.tau, wave.kc1, wave.v2 = np.array([1]), np.array([0]), np.array([0])
        wave.goal_succ = np.array([False])
        wave.succ, wave.fail = succ, fail
        return wave

    def test_visit_normalization_expands_rare_success(self) -> None:
        ctx = PL.Ctx()
        ctx.ne = 1
        pb = PB.OptionBRTDP()
        hm = PB.HypModel(1, 0, AN.F_BETA)
        hm.eps_nov = 0.15
        root = pb._node_nd(0)
        root[2][0], root[3][0, 0] = -1, 3

        def wave_for_node(_ctx, _ctx_opt, nd, _h, _override):
            succ = tuple(x.copy() for x in nd)
            if int(nd[1][0]) == 0:
                fail = tuple(x.copy() for x in nd)
                fail[1][0] = 1
                succ[2][0] = 0
                return self._one_option(PB.OPT_IX, PB.M_ACQ, succ, fail)
            succ[1][0] += 1
            return self._one_option(PB.OPT_PUSH, PB.M_SET_PASS, succ, nd)

        # Even a sole root option must resolve whether its continuation improves on timeout.
        with patch.object(pb, "_wave", side_effect=wave_for_node):
            pb.search(ctx, ctx, hm, root, 32, False, 0, 32, n_trials=7)

        self.assertAlmostEqual(float(pb.o_p[0, 0]), 0.15)
        self.assertGreater(int(pb.o_vis[0, 1]), 0)
        self.assertGreaterEqual(int(pb.o_child[0, 0]), 0)
        self.assertTrue(bool(pb.expd[pb.o_child[0, 0]]))
        self.assertLessEqual(int(pb.o_vis[0].sum()), 7)

    def test_timeout_option_does_not_certify(self) -> None:
        ctx = PL.Ctx()
        pb = PB.OptionBRTDP()
        nd = pb._node_nd(0)
        hm = PB.HypModel(1, 0, AN.F_BETA)
        wave = self._one_option(PB.OPT_PUSH, PB.M_SET_PASS, nd, nd)
        with patch.object(pb, "_wave", return_value=wave):
            pb.search(ctx, ctx, hm, nd, 1, False, 0, 1)
            self.assertEqual(pb.best_option(), (PB.OPT_PUSH, -2.0, -2.0))
            self.assertFalse(pb.certified)
            wave.goal_succ[0] = True
            pb.search(ctx, ctx, hm, nd, 1, False, 1, 1)
            self.assertTrue(pb.certified)

    def test_exploration_navigation_filters_carry_changes_except_unguided_ix(self) -> None:
        ctx = PL.Ctx()
        ctx.na, ctx.ne = 2, 1
        start = PB.OptionBRTDP()._node_nd(0)
        successors = tuple(np.repeat(x, 2, axis=0) for x in start)
        successors[1][:] = 1
        successors[2][0] = -1
        valid = np.ones(2, dtype=bool)
        cases = ((PL.XT_ANY, -1, False, 1), (PL.XT_FREE, -1, False, 1), (PL.XT_NOVEL, -1, False, 1),
                 (PL.XT_IX, 3, False, 1), (PL.XT_IX, -2, True, 1), (PL.XT_IX, -1, True, 1),
                 (PL.XT_IX, -1, False, 0))
        with patch.object(PL, "successors", return_value=(successors, None, valid, valid, None, None)):
            for mode, pref, floor, expected in cases:
                with self.subTest(mode=mode, pref=pref, floor=floor):
                    ctx.ix_pref_k, ctx.ix_floor = pref, floor
                    with patch.object(PB, "_explore_hits", side_effect=lambda ctx, nd, nov, mode: np.ones(nd[0].shape[0], bool)):
                        self.assertEqual(PB.explore_bfs(ctx, start, mode, valid, False), (expected, 1))

    def test_wave_component_prunes_only_unchanged_round_trip(self) -> None:
        ctx = PL.Ctx()
        ctx.d, ctx.ne = 1, 1
        for conf, relocated, expected in ((0, False, PB.TERM_CYCLE), (1, False, PB.TERM_NONE),
                                           (0, True, PB.TERM_NONE)):
            with self.subTest(conf=conf, relocated=relocated):
                pb = PB.OptionBRTDP()
                root = pb._node_nd(0)
                root[2][0], root[3][0, 0], root[4][0, 0, 0] = -1, 3, 1
                end = tuple(x.copy() for x in root)
                end[0][0, 0] = 1
                picked = tuple(x.copy() for x in end)
                picked[2][0] = 0
                if relocated:
                    end[4][0, 0, 0] = 2
                ancestor = pb._find_or_alloc(ctx, root, 0, 0, 0, 6, int(pb._phys_key(ctx, root)[0]))
                child = pb._find_or_alloc(ctx, picked, 0, conf, 0, 5, int(pb._phys_key(ctx, picked)[0]))
                pb._set_ma(ancestor, np.array([ancestor]))
                pb._link_parent(ctx, child, ancestor, True)
                wave = PB.Wave()
                wave.ht_k, wave.ht_i = np.zeros(8, dtype=np.int64), np.full(8, -1, dtype=np.int64)
                wave.P_dep = np.array([0, 1])
                PL.ht_find_insert(wave.ht_k, wave.ht_i,
                                  PL.focal_key(np.vstack((root[0], end[0])), np.zeros(2, dtype=np.int64), ctx.d),
                                  np.arange(2), insert=True)
                pb.node_wv[ancestor] = wave
                drop = self._one_option(PB.OPT_DROP, PB.M_DROP, end, picked)
                drop.kc1[0] = 4
                hm = PB.HypModel(1, 0, AN.F_BETA)
                hm.pos_keys = PB.hyp_key(drop.a, drop.kp, drop.kc1, drop.v2)
                with patch.object(pb, "_wave", return_value=drop):
                    pb._expand(ctx, ctx, hm, child, False)

                self.assertNotEqual(int(pb.hf[ancestor]), int(pb.c_hf[0, 0]))
                self.assertEqual(int(pb.o_term[0, 0]), expected)

    def test_planner_relocates_carryable_doorway_obstacle(self) -> None:
        ctx = PL.Ctx()
        pick, drop, south, east, north, west, finish = range(7)
        ctx.d, ctx.ne, ctx.na, ctx.ncols = 2, 2, 7, 7
        ctx.act_c = np.arange(ctx.na)
        ctx.known = np.ones((ctx.na, 1), dtype=bool)
        ctx.T = np.zeros((ctx.ncols, 1), dtype=np.int64)
        ctx.Dw = np.array([(0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 0, 0),
                           (0, -1, 0), (-1, 0, 0), (0, 0, 0)])[:, None, :]
        ctx.part = np.full(ctx.na, -1, dtype=np.int64)
        ctx.locc = ctx.part.copy()
        ctx.locc[[pick, drop, finish]] = east
        ctx.forbid = np.zeros(ctx.na, dtype=bool)
        ctx.ix_cand = np.zeros(ctx.na, dtype=bool)
        ctx.ix_cand[[pick, drop, finish]] = True
        ctx.ix_type = np.zeros((ctx.na, PL.PC), dtype=np.int64)
        ctx.ix_new, ctx.ix_need, ctx.ix_set = (np.zeros_like(ctx.ix_type) for _ in range(3))
        ctx.ix_ok = np.ones((ctx.na, PL.PC, PL.PC + 1), dtype=bool)
        ctx.ix_type[pick, 3], ctx.ix_type[drop, 3] = API.CA.EF_ACQUIRE, API.CA.EF_DROP
        ctx.ix_type[finish, 5], ctx.ix_new[finish, 5] = API.CA.EF_SET, 6
        # The goal interaction requires a free hand.
        ctx.ix_ok[finish, 5, 1:] = False
        ctx.goal_kind, ctx.ev_a, ctx.ev_k = PL.GK_EVENT, finish, 5
        floor = {(0, 1), (1, 1), (2, 1), (3, 1), (0, 2), (1, 2)}
        walls = np.array([(x, y, 0) for x in range(-1, 5) for y in range(4) if (x, y) not in floor])
        ctx.s_keys = np.sort(PL.pack_pos(walls, ctx.d))
        ctx.s_proto = np.ones(len(walls), dtype=np.int64)
        ctx.cls[1] = PL.CL_BLOCK

        pb = PB.OptionBRTDP()
        nd = pb._node_nd(0)
        nd[0][0, :2], nd[2][0] = (0, 1), -1
        nd[3][0, :2], nd[4][0, :2, :2] = (3, 5), ((1, 1), (3, 1))
        hm = PB.HypModel(ctx.na, 0, AN.F_BETA)
        hm.pos_keys = np.sort(PB.hyp_key(np.array([pick, drop, finish]), np.array([3, 3, 5]),
                                         np.array([0, 4, 0]), np.zeros(3, dtype=np.int64)))
        actions = []
        for h in range(8, 0, -1):
            a = pb.search(ctx, ctx, hm, nd, h, False, 0, 8)
            self.assertGreaterEqual(a, 0)
            nd1, _, valid, _, kp, ok = PL.successors(ctx, nd, False)
            self.assertTrue(valid[a])
            actions.append(a)
            nd = PB._nd_one(nd1, a)
            if a == drop:
                self.assertEqual(nd[4][0, 0, :2].tolist(), [1, 2])
            if a == finish and kp[a] == 5 and ok[a]:
                break
        self.assertEqual(actions[0], pick)
        self.assertIn(drop, actions)
        self.assertEqual(int(nd[3][0, 1]), 6)

    def test_hyp_key_separates_carry_and_v2(self) -> None:
        a = np.array([3, 3, 3, 3])
        kp = np.array([5, 5, 5, 5])
        kc1 = np.array([0, 2, 0, 2])
        v2 = np.array([0, 0, 1, 1])
        self.assertEqual(len(set(PB.hyp_key(a, kp, kc1, v2).tolist())), 4)

    def test_belief_keys_distinct(self) -> None:
        pb = PB.OptionBRTDP()
        keys = {pb._bkey(77, c, r, h) for c in (0, 1) for r in (0, 1) for h in (5, 6)}
        self.assertEqual(len(keys), 8)

    def test_p_success_cold_and_bounds(self) -> None:
        hm = PB.HypModel(4, 0, AN.F_BETA)
        qt = PB.HypTable()
        self.assertAlmostEqual(PB.p_success(hm, qt, 1, 3, 0, PB.M_ACQ, 0, 0), 0.5)
        hm.p_act[1, PB.M_ACQ] = 0.0
        self.assertEqual(PB.p_success(hm, qt, 1, 3, 0, PB.M_ACQ, 0, 0), 0.0)

    def test_p_success_convex_mixture_in_open_interval(self) -> None:
        R = 2
        hm = PB.HypModel(4, R, AN.F_BETA)
        hm.phi[3, :] = (0.6, 0.3)
        hm.beta = np.full((R, AN.F_BETA), 0.5)
        hm.beta[:, AN.B_MUT] = (0.9, 0.2)
        hm.needs_unlock[:] = (0.8, 0.1)  # target-concept carry requirement (replaces beta[:, F_V1])
        hm.phi[4, :] = (0.9, 0.0)
        hm.chat = np.array([[0.05, 0.9], [0.05, 0.05]])
        qt = PB.HypTable()
        p_empty = PB.p_success(hm, qt, 1, 3, 0, PB.M_SET_PASS, 0, 0)
        p_carry = PB.p_success(hm, qt, 1, 3, 4, PB.M_SET_PASS, 0, 0)
        for p in (p_empty, p_carry):
            self.assertGreater(p, 0.0)
            self.assertLess(p, 1.0)
        self.assertGreater(p_carry, p_empty)
        expect = 0.1 * 0.15 + 0.9 * (0.6 * 0.9 * (0.2 + 0.8 * 0.0) + 0.3 * 0.2 * (0.9 + 0.1 * 0.0)) / 0.9
        self.assertAlmostEqual(p_empty, expect, places=4)

    def test_branch_refutation_lowers_posterior(self) -> None:
        hm = PB.HypModel(4, 2, AN.F_BETA)
        hm.phi[3, :] = (0.5, 0.5)
        hm.beta = np.full((2, AN.F_BETA), 0.5)
        hm.beta[:, AN.B_ACQ] = (0.95, 0.05)
        qt = PB.HypTable()
        q = qt.index(12345, 3, PB.M_ACQ)
        prior = PB._branch_phi(hm, 3, qt, 0, 0)
        refuted = PB._branch_phi(hm, 3, qt, 0, 1 << q)
        confirmed = PB._branch_phi(hm, 3, qt, 1 << q, 0)
        self.assertLess(refuted[0], 0.05 * prior[0])
        self.assertGreater(confirmed[0], prior[0])

    def test_unbound_unary_failure_leaves_concept_posterior_intact(self) -> None:
        hm = PB.HypModel(2, 2, AN.F_BETA)
        hm.phi[3] = (0.5, 0.3)
        hm.beta[:, AN.B_ACQ] = (0.95, 0.05)
        qt = PB.HypTable()
        unbound = qt.index(11, 3, PB.M_ACQ, act_bound=False)
        bound = qt.index(12, 3, PB.M_ACQ, act_bound=True)
        np.testing.assert_array_equal(PB._branch_phi(hm, 3, qt, 0, 1 << unbound), hm.phi[3])
        self.assertLess(PB._branch_phi(hm, 3, qt, 0, 1 << bound)[0], hm.phi[3, 0])
        self.assertGreater(PB._branch_phi(hm, 3, qt, 1 << unbound, 0)[0], hm.phi[3, 0])

    def test_partner_actions_keep_independent_mechanism_weights(self) -> None:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        agent.scope = 0
        ph = 51
        agent.kin.proto(0, ph, np.zeros(API.PAIR_CAP, dtype=np.int64))
        for action in (0, 2):
            i = agent.cz.ensure(0, action, ph)
            agent.cz.overlay(i, 1, API.CA.EF_ACQUIRE, 0)
        ctx = PL.Ctx()
        ctx.na = 4
        ctx.part = np.array([0, 1, -1, -1], dtype=np.int64)
        hm = agent._hyp_model(ctx)
        self.assertEqual(float(hm.p_act[1, PB.M_ACQ]), 1.0)
        self.assertTrue(bool(hm.act_bound[1].all()))
        self.assertEqual(float(hm.p_act[3, PB.M_ACQ]), 0.0)
        self.assertFalse(bool(hm.act_bound[3].any()))

    @staticmethod
    def _setter_fixture() -> tuple:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        agent.scope = 0
        pairs = np.zeros(API.PAIR_CAP, dtype=np.int64)
        setter_k = agent.kin.proto(0, 51, pairs)
        target_k = agent.kin.proto(0, 52, pairs)
        result_k = agent.kin.proto(0, 53, pairs)
        setter = agent.cz.ensure(0, 0, 51)
        target = agent.cz.ensure(0, 1, 52)
        st = agent.cz.add_candidate(target, 0, 0, 51, 1)
        agent.cz.record(setter, 0, 0, 0, 0, np.empty(0, dtype=np.int64), API.CA.EF_NONE, 0)
        agent.cz.record(target, 1, 0, 1, 1, np.empty(0, dtype=np.int64), API.CA.EF_SET, 53)

        ctx = PL.Ctx()
        ctx.na, ctx.ne = 2, 2
        ctx.act_c = np.zeros(2, dtype=np.int64)
        ctx.part = np.array([0, 1], dtype=np.int64)
        ctx.known = np.ones((2, 1), dtype=bool)
        ctx.ix_cand = np.ones(2, dtype=bool)
        ctx.forbid = np.zeros(2, dtype=bool)
        ctx.ix_type = np.zeros((2, PL.PC), dtype=np.int64)
        ctx.ix_need, ctx.ix_new, ctx.ix_set = (np.zeros_like(ctx.ix_type) for _ in range(3))
        ctx.ix_ok = np.ones((2, PL.PC, PL.PC + 1), dtype=bool)
        ctx.ix_set[0, setter_k] = 1
        ctx.ix_need[1, target_k] = 1
        ctx.ix_type[1, target_k], ctx.ix_new[1, target_k] = API.CA.EF_SET, result_k
        ctx.goal_kind, ctx.goal_j = PL.GK_ENT, 1
        ctx.goal_protos[result_k] = True
        nd = PB.OptionBRTDP()._node_nd(0)
        nd[2][0], nd[3][0, :2] = -1, (setter_k, target_k)
        return agent, ctx, nd, st

    def test_silent_setter_uses_interventional_evidence(self) -> None:
        agent, ctx, nd, st = self._setter_fixture()
        pb = PB.OptionBRTDP()
        setter_key = int(nd[3][0, 0])
        for status, attr in ((API.CA.IDENTIFIED, "v2_pos_keys"), (API.CA.CONFOUNDED, "v2_neg_keys")):
            with self.subTest(status=status):
                agent.cz.st_meta[st, 4] = status
                hm = agent._hyp_model(ctx)
                self.assertIn(setter_key, getattr(hm, attr).tolist())
                self.assertEqual(hm.neg_keys.size, 1)
                a = pb.search(ctx, ctx, hm, nd, 3, False, status, 3)
                if status == API.CA.IDENTIFIED:
                    self.assertEqual(a, 0)
                    self.assertEqual(pb.best_option(), (PB.OPT_IX, -2.0, -2.0))
                    self.assertEqual(int(pb.o_nout[0]), 1)
                else:
                    self.assertEqual(a, -1)
        agent.cfg.use_entity_analogy = 0
        agent.cz.st_meta[st, 4] = API.CA.UNRESOLVED
        self.assertIn(setter_key, agent._hyp_model(ctx).v2_pos_keys.tolist())
        agent.cz.st_meta[st, 4] = API.CA.PROVISIONAL
        self.assertNotIn(setter_key, agent._hyp_model(ctx).v2_pos_keys.tolist())

    def test_event_trial_runs_silent_action_but_rejects_optimistic_carry(self) -> None:
        agent, ctx, nd, st = self._setter_fixture()
        agent.cz.st_meta[st, 4] = API.CA.CONFOUNDED
        setter_k, target_k = (int(k) for k in nd[3][0, :2])
        ctx.goal_kind, ctx.ev_a, ctx.ev_k = PL.GK_EVENT, 0, setter_k
        pb = PB.OptionBRTDP()
        hm = agent._hyp_model(ctx)
        self.assertEqual(pb.search(ctx, ctx, hm, nd, 1, False, 0, 1), 0)
        self.assertEqual(pb.best_option(), (PB.OPT_IX, -1.0, -1.0))
        self.assertTrue(pb.certified)

        ctx.ev_a, ctx.ev_k = 1, target_k
        ctx.ix_need[1, target_k] = 0
        ctx.ix_ok[1, target_k, 0] = False
        optimistic = copy.deepcopy(ctx)
        optimistic.ix_ok[1, target_k, 0] = True
        for wave_builder in (PB.kinwave, PB.primitive_wave):
            with self.subTest(builder=wave_builder.__name__):
                wave = wave_builder(ctx, optimistic, nd, 1, False)
                target = wave.a == 1
                self.assertTrue(target.any())
                self.assertFalse(wave.real_ok[target].any())
                self.assertFalse(wave.goal_succ[target].any())

    def test_value_option_wait_with_negative_commits(self) -> None:
        choice, L, U, qL, qU = PB.plan_value(10, 0.0, np.array([2, 3]), np.array([-1.0, -1.0]),
                                             np.array([-1.0, -1.0]), True)
        self.assertEqual(choice, -1)
        self.assertEqual((L, U), (0.0, 0.0))
        self.assertTrue(np.all(qL <= qU))
        choice2, L2, U2, _, _ = PB.plan_value(10, 0.0, np.array([2]), np.array([1.0]), np.array([2.0]), True)
        self.assertEqual(choice2, 0)
        self.assertLessEqual(L2, U2)

    def test_value_leaf_bounds_ordered(self) -> None:
        rng = np.random.default_rng(SYNTH_SEED)
        for _ in range(50):
            h = int(rng.integers(0, 20))
            rmin = rng.normal(size=3)
            rmax = rmin + rng.random(3)
            lo, hi = PB.value_leaf_bounds(h, -float(rng.random()), rmin, rmax, float(rmax.max()), bool(rng.integers(2)))
            self.assertLessEqual(lo, hi)


class TestPhaseK4Agent(unittest.TestCase):
    def test_carry_contrast_requires_both_outcomes(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        i = ag.cz.ensure(0, 2, 999)
        st = np.zeros(4, dtype=np.int64)
        ag.cz.record(i, 1, 777, 0, 0, st, 0, 0)  # success while carrying hash 777
        self.assertFalse(ag._carry_contrast(i))
        ag.cz.record(i, 1, 0, 1, 0, st, 0, 0)  # an empty-handed success: still no contrast
        self.assertFalse(ag._carry_contrast(i))
        ag.cz.record(i, 0, 0, 2, 0, st, 0, 0)  # an empty-handed failure: contrast
        self.assertTrue(ag._carry_contrast(i))

    def test_open_room_perimeter_smoke(self) -> None:
        """A synthetic open room through begin_episode / select / observe / end_episode without errors; every
        executed step carries a controller tag; persistent bytes stay in budget."""
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 2]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        for _ in range(2):
            w = _open_room(sc)
            ag.begin_episode()
            while not w.done():
                raw = ag.select(w.observe())
                w.step(w.canon_of_raw(raw))
                ag.observe(w.observe())
            self.assertEqual(int(ag.ep_ctl.sum()), int(w.steps))
            ag.end_episode()
        self.assertLess(len(ag.export_persistent_state()), API.PERSISTENT_BUDGET_BYTES)


class TestPhaseK4PreGateFixes(unittest.TestCase):
    """Items 1-4 of the pre-791 fix list."""

    def test_world_holds_one_entity_per_cell(self) -> None:
        """A drop needs an empty floor cell: refused onto a door in any state (here the open doorway) and onto an
        item; accepted onto free floor."""
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        w = _locked_key_room(sc)
        for a in (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK]:
            w.step(a)
        for a in (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG]:
            w.step(a)
        self.assertEqual(int(w.doors[0].state), WD.OPEN)
        self.assertEqual(int(w.carry), 0)
        w.step(WD.G_DROP)  # front cell: the open doorway
        self.assertEqual(int(w.carry), 0)
        self.assertIsNone(w.items[0].pos)
        w.step(WD.G_BWD)
        w.step(WD.G_TR)
        w.step(WD.G_DROP)  # front cell: free floor
        self.assertEqual(int(w.carry), -1)
        self.assertIsNotNone(w.items[0].pos)

    # item 1 -----------------------------------------------------------------------------------------------
    def test_carry_contrast_per_carry_argument(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        i = ag.cz.ensure(0, 2, 999)
        st = np.zeros(4, dtype=np.int64)
        ag.cz.record(i, 1, 777, 0, 0, st, 0, 0)
        ag.cz.record(i, 0, 0, 1, 0, st, 0, 0)
        self.assertTrue(ag._carry_contrast(i, 777))
        self.assertFalse(ag._carry_contrast(i, 888))
        self.assertTrue(ag._carry_contrast(i))

    def _key_door_episode(self, ag: PhaseK4Agent, w) -> tuple[int, list]:
        """Scripted: empty-handed toggle (fails), pick the key, toggle (opens), walk onto the goal. Returns the V1
        replay rows added at end_episode and the buffered (context, y, carried hash) attempts."""
        ag.begin_episode()
        _script(ag, w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG])
        _script(ag, w, (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK])
        _script(ag, w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG])
        _script(ag, w, (K3R._face_path(w, w.lay.goal) or []) + [WD.G_FWD])
        att = [(int(x[0]), int(x[1]), int(x[2])) for x in ag.ep_att]
        v1_0 = int(ag.core.v1_n[0])
        ag.end_episode()
        return int(ag.core.v1_n[0]) - v1_0, att

    def test_end_causal_with_carried_attempts(self) -> None:
        """Item 1: a solved episode with an empty-handed failure and a key + door success on the same context runs
        through end_episode (the _end_causal path that called _carry_contrast with two arguments) and adds one V1
        replay row (the carried success; the empty-handed failure carries nothing). One earlier scripted episode
        precedes it: the inherited K-Dyna causal-entity filter attributes a first-contact change only once the
        prototype has a role."""
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        self._key_door_episode(ag, _locked_key_room(sc))
        w = _locked_key_room(sc)
        added, att = self._key_door_episode(ag, w)
        self.assertTrue(w.solved())
        ctxs = {i for i, y, ch in att if ch != 0 and y == 1}
        self.assertTrue(any(i in ctxs for i, y, ch in att if ch == 0 and y == 0), att)
        self.assertEqual(added, 1)

    def test_closed_door_ball_writes_no_v1(self) -> None:
        """Opening an unlocked door while holding a ball is attributed but writes no V1 row and no C_CARRY_UNLOCK
        trial (no empty-handed failure on that context)."""
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 5]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        for ep in range(2):
            w = GATES._closed_door_ball_world(sc, np.random.default_rng([SYNTH_SEED, 6]))
            ag.begin_episode()
            _script(ag, w, (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK])
            _script(ag, w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG])
            _script(ag, w, (K3R._face_path(w, w.lay.goal) or []) + [WD.G_FWD])
            self.assertTrue(w.solved())
            carried_ok = any(int(x[1]) == 1 and int(x[2]) != 0 for x in ag.ep_att)
            v1_0 = int(ag.core.v1_n[0])
            ag.end_episode()
            self.assertEqual(int(ag.core.v1_n[0]), v1_0)
        self.assertTrue(carried_ok)  # the second episode's ball + door success was attributed
        self.assertEqual(float(ag.bank.C_n.sum()), 0.0)

    # item 2 -----------------------------------------------------------------------------------------------
    def test_option_key_separates_post_option_configuration(self) -> None:
        d = 2
        nd = (np.array([[1, 1], [1, 1], [2, 1]]), np.array([0, 0, 1]), np.full(3, -1),
              np.zeros((3, 8), dtype=np.int64), np.zeros((3, 8, 3), dtype=np.int64), np.zeros(3, dtype=np.int64))
        nd[4][0, 0, :2] = (3, 1)
        nd[4][1, 0, :2] = (1, 3)
        nd[4][2, 0, :2] = (3, 1)
        k_push = [PB._opt_key(PB.OPT_PUSH, 2, 0, -1, nd, r, d) for r in range(3)]
        self.assertNotEqual(k_push[0], k_push[1])  # crate pushed to different cells
        self.assertEqual(k_push[0], k_push[2])  # same crate cell (focal pose ignored for pushes)
        k_ix = [PB._opt_key(PB.OPT_IX, 2, 0, 4, nd, r, d) for r in range(3)]
        self.assertEqual(k_ix[0], k_ix[1])  # same focal pose (pos, v)
        self.assertNotEqual(k_ix[0], k_ix[2])  # different focal pose
        self.assertNotEqual(PB._opt_key(PB.OPT_DROP, 2, 0, 4, nd, 0, d), k_ix[0])

    # item 3 -----------------------------------------------------------------------------------------------
    def _two_hyp_agent(self) -> PhaseK4Agent:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        kin = ag.kin
        s, c = 0, 0
        kin.s_canon[s], kin.s_mode[s], kin.hyp_n[s] = c, 0, 2
        kin.c_meta[c, 0], kin.c_meta[c, 1] = 3, 2
        kin.c_cls[c, :3] = (0, 1, 2)
        kin.c_T[c, 0, :2] = (1, 0)  # column 0 toggles the state
        kin.c_T[c, 1, :2] = (0, 1)  # column 1 is the identity
        kin.c_T[c, 2, :2] = (1, 0)  # column 2 toggles too (a different class with the same outcome)
        for h in range(2):
            kin.hV[s, h, :2] = (0, 1)
            kin.hVi[s, h, :2] = (0, 1)
        kin.hA[s, 0, :3] = (0, 1, 0)
        kin.hA[s, 1, :3] = (1, 0, 2)
        return ag

    def test_hyp_entropy_over_predicted_outcomes(self) -> None:
        ag = self._two_hyp_agent()
        h = ag._hyp_entropy(0, np.array([0, 1, 2]), v=0)
        self.assertAlmostEqual(h[0], 1.0)  # toggle vs identity
        self.assertAlmostEqual(h[1], 1.0)
        self.assertAlmostEqual(h[2], 0.0)  # columns 0 and 2 differ by class but predict the same transition
        self.assertEqual(ag._max_entropy_probe(0, np.array([2, 1]), v=0), 1)
        hc = ag._hyp_entropy(0, np.array([2]), v=-1)  # no state: class labels differ
        self.assertAlmostEqual(hc[0], 1.0)

    def test_local_gen_probe_uses_max_entropy(self) -> None:
        src = inspect.getsource(API.PhaseK4Agent._local_gen_probe)
        self.assertIn("_max_entropy_probe(s, untried, v)", src)
        self.assertNotIn("untried[0]", src)

    # item 4 -----------------------------------------------------------------------------------------------
    def test_hyp_model_keeps_full_v2_mask(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        ag.scope = 0
        ag.ix_tried = np.array([11], dtype=np.int64)
        ag.ix_fail_t = np.array([-1], dtype=np.int64)
        ag.ix_tri = np.array([[2, 3, 0]], dtype=np.int64)
        ag.ix_trv = np.array([2], dtype=np.int64)
        ctx = PL.Ctx()
        ctx.na = 4
        hm = ag._hyp_model(ctx)
        one = np.ones(1, dtype=np.int64)
        k2 = int(PB.hyp_key(2 * one, 3 * one, 0 * one, 2 * one)[0])
        k1 = int(PB.hyp_key(2 * one, 3 * one, 0 * one, one)[0])
        self.assertIn(k2, hm.pos_keys.tolist())
        self.assertNotIn(k1, hm.pos_keys.tolist())
        self.assertNotEqual(k1, k2)
        self.assertEqual(int(PB.hyp_key(one, one, one, 0x1FF * one)[0]), int(PB.hyp_key(one, one, one, 0xFF * one)[0]))

    def test_v_fail_uses_episode_budget(self) -> None:
        self.assertEqual(PB.v_fail(3, 40.0), -43.0)
        self.assertNotIn("B_EP", dir(PB))
        self.assertIn("b_ep", inspect.signature(PB.OptionBRTDP.search).parameters)

    def test_primitive_arm_open_room_smoke(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 2]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED, use_options=0))
        for _ in range(3):
            w = _open_room(sc)
            ag.begin_episode()
            while not w.done():
                w.step(w.canon_of_raw(ag.select(w.observe())))
                ag.observe(w.observe())
            ag.end_episode()
        self.assertGreater(int(ag.dyna_cnt[API.DC_LOOKAHEAD]), 0)

    def test_mech_table_is_numeric(self) -> None:
        self.assertEqual(API.EFF_MECH.dtype, np.bool_)
        self.assertEqual(API.EFF_MECH.shape, (4, PB.N_MECH))


class TestPhaseK4ArchFixes(unittest.TestCase):
    """Architectural / mechanical fixes after the first 791 gate runs."""

    def test_expand_allocates_no_children(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 2]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        w = _open_room(sc)
        ag.begin_episode()
        ag.select(w.observe())
        pb = ag.brtdp
        self.assertGreater(int(pb.n_node), 0)
        # every allocated non-root node is the child of a traversed edge: at most one node per trial step
        self.assertLessEqual(int(pb.n_node), 1 + int(pb.trials) * (int(pb.h[0]) + 1))
        n_edges = int((pb.o_child[: pb.n_opt] >= 0).sum())
        self.assertEqual(n_edges >= int(pb.n_node) - 1, True)
        self.assertEqual((PB.BG_CAP, PB.HT_BG), (256, 512))

    def test_must_anc_intersection(self) -> None:
        pb = PB.OptionBRTDP()
        for i, keys in enumerate(([11, 12, 13], [12, 13, 14])):
            pb._set_ma(i, np.asarray(keys, dtype=np.int64))
        ctx = PL.Ctx()
        pb._link_parent(ctx, 2, 0, True)
        self.assertEqual(set(pb.ma_id[2, : pb.ma_n[2]]), {0, 2, 11, 12, 13})
        pb._link_parent(ctx, 2, 1, False)
        self.assertEqual(set(pb.ma_id[2, : pb.ma_n[2]]), {2, 12, 13})
        self.assertEqual(pb._hfkey(5, 1, 0), pb._hfkey(5, 1, 0))
        self.assertNotEqual(pb._hfkey(5, 1, 0), pb._hfkey(5, 0, 1))

    def test_empty_floor_drop_keyed_by_action(self) -> None:
        d = 2
        nd = (np.array([[1, 1], [2, 3]]), np.array([0, 1]), np.full(2, -1), np.zeros((2, 8), dtype=np.int64),
              np.zeros((2, 8, 3), dtype=np.int64), np.zeros(2, dtype=np.int64))
        k0 = PB._opt_key(PB.OPT_DROP, 5, 0, 4, nd, 0, d)  # kp = the carried prototype (a drop's partner)
        self.assertEqual(k0, PB._opt_key(PB.OPT_DROP, 5, 3, 4, nd, 1, d))  # pose / slot ignored
        self.assertNotEqual(k0, PB._opt_key(PB.OPT_DROP, 6, 0, -1, nd, 0, d))  # one per drop action
        self.assertNotEqual(PB._opt_key(PB.OPT_IX, 5, 0, 2, nd, 0, d), PB._opt_key(PB.OPT_IX, 5, 0, 2, nd, 1, d))

    def test_dist_lb_is_l1(self) -> None:
        ctx = PL.Ctx()
        ctx.d = 2
        ctx.goal_kind = PL.GK_FOCAL_POS
        ctx.disp_set = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.int64)
        ctx.goal_pos = np.array([4, 3, 0], dtype=np.int64)
        nd = (np.array([[1, 1, 0]], dtype=np.int64),) + tuple(np.zeros(1, dtype=np.int64) for _ in range(5))
        self.assertTrue(PB.metric_valid(ctx))
        self.assertEqual(float(PB.dist_lb(ctx, nd)[0]), 5.0)  # |3| + |2|, one unit per step

    def test_p_success_uses_target_needs_unlock(self) -> None:
        hm = PB.HypModel(4, 1, AN.F_BETA)
        hm.phi[3, 0] = 1.0
        hm.beta[0, :] = 0.9
        qt = PB.HypTable()
        hm.needs_unlock[:] = 0.05
        p_lo = PB.p_success(hm, qt, 1, 3, 0, PB.M_SET_PASS, 0, 0)
        hm.needs_unlock[:] = 0.95
        p_hi = PB.p_success(hm, qt, 1, 3, 0, PB.M_SET_PASS, 0, 0)
        self.assertGreater(p_lo, p_hi)  # an empty-handed open is unlikely once the target needs a carried key
        hm.beta[0, PB.F_V1] = 0.01  # the key-side feature no longer enters the target's requirement
        self.assertAlmostEqual(PB.p_success(hm, qt, 1, 3, 0, PB.M_SET_PASS, 0, 0), p_hi)

    def test_ctx_opt_keeps_refuted_triples_vetoed(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        ag.scope = 0
        ag.ix_tried = np.array([11, 12], dtype=np.int64)
        ag.ix_fail_t = np.array([3, -1], dtype=np.int64)
        ag.ix_tri = np.array([[2, 3, 0], [1, 3, 0]], dtype=np.int64)
        ag.ix_trv = np.array([0, 0], dtype=np.int64)
        ctx = PL.Ctx()
        ctx.na = 4
        ctx.ix_ok = np.zeros((4, PL.PC, PL.PC + 1), dtype=bool)
        ctx.ix_veto = np.zeros_like(ctx.ix_ok)
        c2 = ag._ctx_opt(ctx)
        self.assertFalse(bool(c2.ix_ok[2, 3, 0]))  # failed, never succeeded
        self.assertTrue(bool(c2.ix_ok[1, 3, 0]))
        self.assertTrue(bool(c2.ix_ok[2, 3, 1]))  # an untested carry on the same partner stays optimistic

    def test_ctx_opt_keeps_coupled_hazard_vetoes_after_local_success(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        ag.scope = 0
        ag.ix_tried = np.array([11], dtype=np.int64)
        ag.ix_fail_t = np.array([-1], dtype=np.int64)
        ag.ix_tri = np.array([[2, 3, 1]], dtype=np.int64)
        ag.ix_trv = np.array([0], dtype=np.int64)
        ctx = PL.Ctx()
        ctx.na = 4
        ctx.ix_ok = np.zeros((4, PL.PC, PL.PC + 1), dtype=bool)
        ctx.ix_veto = np.zeros_like(ctx.ix_ok)
        ctx.ix_veto[:, 4, :] = True
        ctx.ix_veto[2, 3, 1] = True

        c2 = ag._ctx_opt(ctx)

        self.assertFalse(bool(c2.ix_ok[:, 4, :].any()))
        self.assertFalse(bool(c2.ix_ok[2, 3, 1]))
        self.assertTrue(bool(c2.ix_ok[2, 3, 0]))
        self.assertFalse(bool(ctx.ix_ok.any()))

    def test_null_normalized_by_concept_count(self) -> None:
        mass = []
        for r_n in (1, 4):
            bank = AN.EntityConceptBank()
            bank.n_concepts[0] = r_n
            ana = AN.TempEntityAnalogy()
            ana.gamma[1] = 1.0
            ana.recompute_proto(1, bank)
            mass.append(float(ana.phi_post[1, :r_n].sum()))
        self.assertAlmostEqual(mass[0], mass[1], places=9)  # concept mass no longer grows with R

    def test_gate_episode_records_probes(self) -> None:
        src = inspect.getsource(GATES._run_ep)
        self.assertLess(src.index('out["probes"]'), src.index("ag.end_episode()"))


class TestPhaseK4MechFixes3(unittest.TestCase):
    """Third pre-791 fix list."""

    def test_unsolved_episode_keeps_failures(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        TestPhaseK4PreGateFixes()._key_door_episode(ag, _locked_key_room(sc))  # prime the interaction locus
        w = _locked_key_room(sc)
        ag.begin_episode()
        _script(ag, w, (K3R._face_path(w, w.doors[0].pos) or []) + [WD.G_TOG])
        fails = [(int(x[0])) for x in ag.ep_att if int(x[1]) == 0]
        self.assertTrue(fails)
        n0 = sum(int((ag.cz.rows(i)[:, CA_RC_Y] == 0).sum()) for i in set(fails))
        self.assertFalse(w.solved())
        ag.end_episode()
        n1 = sum(int((ag.cz.rows(i)[:, CA_RC_Y] == 0).sum()) for i in set(fails))
        self.assertGreater(n1, n0)  # the empirical counterexample is committed despite the unsolved episode

    def test_ix_prior_is_bank_only_and_gen_probe_reads_scope(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        src = inspect.getsource(API.PhaseK4Agent._has_ix_prior)
        self.assertNotIn("weights_frozen", src)
        self.assertNotIn("arity == 2", src)
        self.assertFalse(ag._has_ix_prior(0))  # empty bank
        src_g = inspect.getsource(API.PhaseK4Agent._local_gen_probe)
        self.assertNotIn("_has_ix_prior", src_g)
        self.assertIn("not bool(np.any(ctx.ix_type[: ctx.na] != 0)) and self.cz.scope_contexts(s).size == 0", src_g)

    def test_plan_info_tau_on_any_certified_kind(self) -> None:
        src = inspect.getsource(API.PhaseK4Agent._k4_consult)
        self.assertIn("pb.certified and qL > -float(h0) - PB.EPS", src)

    def test_term_cycle_reopens_on_new_parent(self) -> None:
        pb = PB.OptionBRTDP()
        pb.b_ep = 64.0
        c, i = 1, 2
        pb.n_node, pb.n_opt = 3, 1
        pb.expd[c], pb.goal[c], pb.complete[c], pb.h[c], pb.hf[c] = True, False, 1, 10, 55
        pb.o_base[c], pb.o_n[c] = 0, 1
        pb.o_nout[0], pb.o_p[0, 0], pb.o_r[0, 0], pb.o_child[0, 0] = 1, 1.0, -1.0, -1
        pb.o_term[0, 0] = PB.TERM_CYCLE
        pb.c_hf[0, 0], pb.c_lL[0, 0], pb.c_lU[0, 0] = 7, -50.0, -3.0
        pb.o_lL[0, 0] = pb.o_lU[0, 0] = PB.v_fail(9, 64.0)
        pb.hf[0] = 7
        pb._set_ma(c, np.array([0], dtype=np.int64))
        pb.L[c] = pb.U[c] = -1.0 + PB.v_fail(9, 64.0)
        pb._set_ma(i, np.array([i], dtype=np.int64))
        pb._link_parent(PL.Ctx(), c, i, False)
        self.assertEqual(pb.ma_id[c, : pb.ma_n[c]].tolist(), [c])
        self.assertEqual(int(pb.o_term[0, 0]), PB.TERM_NONE)
        self.assertEqual(float(pb.U[c]), -4.0)  # U rose: the prune was not valid on the new path
        self.assertEqual(float(pb.L[c]), -51.0)  # L only rises (restored leaf lower bound -50, minus one step)

    def test_run_ep_records_scope_action_index(self) -> None:
        src = inspect.getsource(GATES._run_ep)
        self.assertIn("int(ag.pre[2])", src)
        self.assertIn("np.arange(ns)", src)


class TestPhaseK4Fixes4(unittest.TestCase):
    """Fourth fix list (door registration, memo invalidation, ix prior and deferral, KW_CAP)."""

    def test_model_version_tracks_effects_and_kinematics(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 2]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        w = _open_room(sc)
        ag.begin_episode()
        ag.select(w.observe())
        v0 = ag._dyna_model_ver(ag.ctx)
        self.assertEqual(v0, ag._dyna_model_ver(ag.ctx))
        ag.ep_eff_ver += 1
        v1 = ag._dyna_model_ver(ag.ctx)
        self.assertNotEqual(v0, v1)
        ag.kin.version[ag.scope] += 1
        self.assertNotEqual(v1, ag._dyna_model_ver(ag.ctx))

    def test_ix_prior_needs_interaction_concept(self) -> None:
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        ag.bank.n_concepts[0] = 1
        ag.bank.beta_k[0, AN.B_TERM] = 2.0
        self.assertFalse(ag._has_ix_prior(0))  # only a goal concept
        ag.bank.beta_k[0, AN.B_ACQ] = 1.0
        self.assertTrue(ag._has_ix_prior(0))  # fresh scope, live weights: transfer stays on

    def test_goal_deferral_on_lower_bound(self) -> None:
        src = inspect.getsource(API.PhaseK4Agent._k4_consult)
        self.assertIn("qL <= PB.v_fail(h0, pb.b_ep) + PB.EPS", src)

    def test_kw_cap_restored(self) -> None:
        self.assertEqual((PB.KW_CAP, PB.HT_KW), (512, 1024))
        self.assertEqual(Config(seed=SYNTH_SEED).kw_cap, 512)


class TestPhaseK4Fixes5(unittest.TestCase):
    """Fifth fix list (pre/post prototypes, pre-locus SET failures, co-located partners, miss penalty, truncated
    progress)."""

    def test_observe_attributes_set_to_pre_transition_prototype(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        TestPhaseK4PreGateFixes()._key_door_episode(ag, _locked_key_room(sc))
        w = _locked_key_room(sc)
        ag.begin_episode()
        _script(ag, w, (K3R._face_path(w, w.items[0].pos) or []) + [WD.G_PICK])
        _script(ag, w, K3R._face_path(w, w.doors[0].pos) or [])
        obs = w.observe()
        ag.select(obs)
        raw = int(w.sc.act_ids[WD.G_TOG])
        pp = ag._memo[1]
        a = int(np.flatnonzero(pp.raw_acts == raw)[0])
        s_, nd_, _, p_ = ag.pre
        ag.pre = (s_, nd_, a, p_)
        door_e = int(np.flatnonzero(np.all(p_.pos[:, :2] == np.asarray(w.doors[0].pos)[None, :], axis=1)
                                    & (np.arange(p_.n) != p_.f))[0])
        pre_k = int(ag.ent_proto[door_e])
        w.step(WD.G_TOG)
        ag.observe(w.observe())
        self.assertEqual(w.doors[0].state, WD.OPEN)
        self.assertEqual(ag._last_exec, (a, pre_k))  # the attempt is keyed by the LOCKED door's prototype
        post = ag._perceive(API.IO.encode(w.observe()))
        door_e2 = int(np.flatnonzero(np.all(post.pos[:, :2] == np.asarray(w.doors[0].pos)[None, :], axis=1)
                                     & (np.arange(post.n) != post.f))[0])
        self.assertNotEqual(int(ag.ent_proto[door_e2]), pre_k)  # post-transition table installed at the end

    def test_partner_of_colocated_uses_active_order(self) -> None:
        from types import SimpleNamespace
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        ctx = PL.Ctx()
        ctx.na, ctx.nst = 1, 1
        ctx.act_c = np.array([-1], dtype=np.int64)
        ctx.locc = np.array([0], dtype=np.int64)
        ctx.Dw = np.zeros((1, 1, 3), dtype=np.int64)
        ctx.Dw[0, 0, :2] = (1, 0)
        ag.ctx = ctx
        p = SimpleNamespace(partner=np.array([-1]), d=2, haspos=np.array([1, 1, 1]), n=3, f=0,
                            pos=np.array([[1, 1, 0], [2, 1, 0], [2, 1, 0]], dtype=np.int64),
                            ids=np.array([10, 50, 60], dtype=np.int64))
        ag.act_e = np.array([60, 50], dtype=np.int64)
        self.assertEqual(ag._partner_of(0, p, 0, 0, np.array([1, 1, 0], dtype=np.int64)), 2)
        ag.act_e = np.array([50, 60], dtype=np.int64)
        self.assertEqual(ag._partner_of(0, p, 0, 0, np.array([1, 1, 0], dtype=np.int64)), 1)
        src = inspect.getsource(API.PhaseK4Agent._observe_ix)
        self.assertIn("every other entity sharing the partner's cell was tried too", src)

    def test_prelocus_set_failures_recorded(self) -> None:
        src = inspect.getsource(API.PhaseK4Agent._attribute_prelocus)
        self.assertIn("self.ep_att.append((i_p, 0, ch_p, t_p", src)
        self.assertIn("eff in (CA.EF_ACQUIRE, CA.EF_SET)", inspect.getsource(API.PhaseK4Agent._observe_ix))

    def test_passive_only_never_confirms_and_miss_penalty(self) -> None:
        bank = AN.EntityConceptBank()
        bank.n_concepts[0] = 2
        bank.beta_k[0, AN.B_ACQ], bank.beta_n[0, AN.B_ACQ] = 3.0, 3.0
        bank.beta_k[1, AN.B_MUT], bank.beta_n[1, AN.B_MUT] = 3.0, 3.0
        ana = AN.TempEntityAnalogy()
        ana.k_obs[1, AN.B_BLOCKS], ana.n_obs[1, AN.B_BLOCKS] = 2.0, 2.0
        self.assertEqual(ana.log_bf(1, bank)[0], -1)  # blocking contact alone
        ana.k_obs[2, AN.B_MUT], ana.n_obs[2, AN.B_MUT] = 1.0, 1.0
        self.assertEqual(ana._miss(2, bank, 2).tolist(), [1.0, 0.0])
        ana.gamma[2] = 1.0
        ana.recompute_proto(2, bank)
        self.assertGreater(float(ana.phi_post[2, 1]), float(ana.phi_post[2, 0]))
        self.assertEqual(AN.MIN_OBS_NOVEL, 1.0)
        self.assertFalse(hasattr(AN.TempEntityAnalogy, "_incompatible"))

    def test_truncated_wave_progress_pose(self) -> None:
        ctx = PL.Ctx()
        self.assertIn("trunc_first", PB.Wave().__dict__)
        src = inspect.getsource(API.PhaseK4Agent._k4_consult)
        self.assertIn("pb.root_trunc_first", src)
        self.assertIn("self.cz.scope_contexts(self.scope).size == 0", src)
        src_p = inspect.getsource(API.PhaseK4Agent._plan_action)
        self.assertIn("allow_ix and has_ix_scene", src_p)
        self.assertIn("rot_mv", inspect.getsource(API.PhaseK4Agent._local_gen_probe))
        del ctx


class TestPhaseK4InteractionNavigation(unittest.TestCase):
    def test_negative_overlay_preserves_unbound_unary_locus(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        w = _open_room(sc)
        agent.begin_episode()
        _script(agent, w, [WD.G_FWD])
        agent.select(w.observe())
        s, _, _, p = agent.pre
        move, bound, unbound = (int(np.flatnonzero(p.raw_acts == sc.act_ids[a])[0])
                                for a in (WD.G_FWD, WD.G_PICK, WD.G_TOG))
        agent.cz.loc_col[s, bound] = move
        candidate = np.zeros(p.raw_acts.size, dtype=bool)
        candidate[unbound] = True
        i = agent.cz.ensure(s, unbound, 999)
        with patch.object(agent, "_ix_candidates", return_value=candidate):
            before = agent._build_ctx(s, p)
            self.assertGreaterEqual(int(before.locc[unbound]), 0)
            agent.cz.overlay(i, 0, API.CA.EF_NONE, 0)
            after = agent._build_ctx(s, p)
            self.assertEqual(int(after.locc[unbound]), int(before.locc[unbound]))

    def test_ix_rules_memo_accounts_for_new_drop_attempt(self) -> None:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        agent.bank.n_concepts[0] = 1
        ctx = PL.Ctx()
        ctx.na = 1
        ctx.ix_cand[0] = True
        p = SimpleNamespace(goal_kind=API.GK_POS)
        drop_key = PL.ix_key(np.array([0]), np.array([0]), np.array([4]))

        def predict_drop(s, p, ctx, protos, carry_opts, hk, goal_k, bit_next):
            if not np.any(agent.ix_tried == drop_key[0]):
                ctx.ix_type[0, 3] = API.CA.EF_DROP

        with patch.object(agent, "_analogy_ix_rules", side_effect=predict_drop) as predict:
            agent._ix_rules(0, p, ctx, [3], False)
            self.assertEqual(int(ctx.ix_type[0, 3]), API.CA.EF_DROP)
            agent._ix_rules(0, p, ctx, [3], False)
            self.assertEqual(predict.call_count, 1)
            agent.ix_tried = drop_key
            agent._ix_rules(0, p, ctx, [3], False)
            self.assertEqual(int(ctx.ix_type[0, 3]), API.CA.EF_NONE)
            self.assertEqual(predict.call_count, 2)

    def test_drop_failure_invalidates_context_and_rules_without_new_key(self) -> None:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        agent.bank.n_concepts[0] = 1
        p = SimpleNamespace(goal_kind=API.GK_POS)
        key = PL.ix_key(np.array([0]), np.array([0]), np.array([4]))
        agent._mark_tried(key, 0)
        agent.ix_fail_t[0] = -1

        def build(s, p):
            ctx = PL.Ctx()
            ctx.na = 1
            ctx.ix_cand[0] = True
            agent._ix_rules(s, p, ctx, [3], False)
            return ctx

        def predict(s, p, ctx, protos, carry_opts, hk, goal_k, bit_next):
            ctx.ix_type[0, 3] = API.CA.EF_DROP if agent.ix_fail_t[0] < 0 else API.CA.EF_NONE

        with (patch.object(agent, "_act_idx", return_value=np.empty(0, dtype=np.int64)),
              patch.object(agent, "_build_ctx", side_effect=build) as build_ctx,
              patch.object(agent, "_analogy_ix_rules", side_effect=predict) as rules):
            first = agent._ensure_ctx_full(0, p)
            self.assertEqual(int(first.ix_type[0, 3]), API.CA.EF_DROP)
            self.assertIs(agent._ensure_ctx_full(0, p), first)
            agent._mark_tried(key, 1)
            second = agent._ensure_ctx_full(0, p)
            self.assertEqual(agent.ix_tried.size, 1)
            self.assertEqual(int(second.ix_type[0, 3]), API.CA.EF_NONE)
            self.assertIsNot(second, first)
            self.assertEqual((build_ctx.call_count, rules.call_count), (2, 2))

    def test_drop_analogy_suppresses_only_active_unbound_failures(self) -> None:
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        agent.ana.n_protos = 4
        pick = agent.cz.ensure(0, 0, 999)
        agent.cz.overlay(pick, 1, API.CA.EF_ACQUIRE, 0)
        p = SimpleNamespace(arity=np.ones(2, dtype=np.int64), partner=np.full(2, -1, dtype=np.int64))
        hk = np.zeros(PL.PC, dtype=np.int64)
        hk[3] = 999
        beta = np.zeros(AN.F_BETA)
        beta[AN.B_DROP] = 1.0
        agent.ix_tried = PL.ix_key(np.array([1]), np.array([0]), np.array([4]))
        drop = agent.cz.ensure(0, 1, 999)
        with patch.object(agent.ana, "expected_beta", return_value=beta):
            for fail_t, last_t, bound, expected in ((-1, 0, False, API.CA.EF_DROP),
                                                    (1, 1, False, API.CA.EF_NONE),
                                                    (1, 2, False, API.CA.EF_DROP),
                                                    (1, 1, True, API.CA.EF_DROP)):
                with self.subTest(fail_t=fail_t, last_t=last_t, bound=bound):
                    if bound:
                        agent.cz.overlay(drop, 1, API.CA.EF_DROP, 0)
                    agent.ix_fail_t, agent.ix_last_t = np.array([fail_t]), last_t
                    ctx = PL.Ctx()
                    ctx.d, ctx.na = 1, 2
                    ctx.part = np.full(2, -1, dtype=np.int64)
                    ctx.ix_cand = np.ones(2, dtype=bool)
                    ctx.ix_type = np.zeros((2, PL.PC), dtype=np.int64)
                    ctx.ix_ok = np.ones((2, PL.PC, PL.PC + 1), dtype=bool)
                    agent._analogy_ix_rules(0, p, ctx, [3], [3], hk, -1, [0])
                    self.assertEqual(int(ctx.ix_type[1, 3]), expected)

    @staticmethod
    def _release_scene() -> tuple[PL.Ctx, tuple]:
        ctx = PL.Ctx()
        ctx.d, ctx.na, ctx.ne = 1, 1, 2
        ctx.ix_cand[0], ctx.locc[0], ctx.Dw[0, 0, 0] = True, 0, 1
        nd = tuple(np.repeat(x, 3, axis=0) for x in PB.OptionBRTDP()._node_nd(0))
        nd[0][:, 0] = (0, 1, 2)
        nd[3][:, :2] = (3, 5)
        nd[4][:, :2, 0] = (-10, 1)
        ctx.s_keys = PL.pack_pos(np.array([[2, 0, 0]]), ctx.d)
        ctx.s_proto = np.array([6])
        return ctx, nd

    def test_release_predicate_requires_empty_floor(self) -> None:
        ctx, nd = self._release_scene()
        ctx.ix_floor = True
        for locus in (0, -1):
            with self.subTest(locus=locus):
                ctx.locc[0] = locus
                ctx.ix_pref_k = -2
                ctx.ix_type[0, 3] = API.CA.EF_NONE
                ctx.ix_tried = np.empty(0, dtype=np.int64)
                np.testing.assert_array_equal(PL.ix_untried(ctx, nd), [False, False, True])
                col = 0 if locus < 0 else -1
                ctx.ix_tried = np.sort(PL.tried_key(PL.ix_key(np.array([0]), np.array([0]), np.array([4]), col),
                                                    PL.lay_key(nd, ctx.d, ctx.ne)))  # tried in each row's layout
                self.assertFalse(PL.ix_untried(ctx, nd).any())
                ctx.ix_type[0, 3] = API.CA.EF_DROP
                np.testing.assert_array_equal(PL.ix_untried(ctx, nd), [False, False, True])
                ctx.ix_pref_k = -1
                self.assertFalse(PL.ix_untried(ctx, nd).any())
        ctx.d, ctx.ix_pref_k = 0, -2
        self.assertTrue(PL.ix_untried(ctx, nd).all())
        ctx.part[0] = 1
        self.assertFalse(PL.ix_untried(ctx, nd).any())

    def test_purposeful_release_navigates_and_restores_context(self) -> None:
        ctx, nd = self._release_scene()
        ctx.ix_type[0, 3] = API.CA.EF_DROP
        ctx.ix_tried = PL.ix_key(np.array([0]), np.array([0]), np.array([4]))
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))

        def navigate(search_ctx, start, mode, budget):
            self.assertEqual((search_ctx.ix_pref_k, search_ctx.ix_floor), (-2, True))
            self.assertEqual((mode, budget), (PL.XT_IX, PB.EXPLORE_CAP))
            self.assertFalse(PL.ix_untried(search_ctx, start)[0])
            return 1

        with patch.object(agent, "_pref_ix_proto", return_value=-2), patch.object(agent, "_xsearch", side_effect=navigate) as search:
            self.assertEqual(agent._explore_ix(ctx, PB._nd_one(nd, 0)), 1)
            self.assertEqual((ctx.ix_pref_k, ctx.ix_floor), (-1, False))
            self.assertEqual(agent._explore_ix(ctx, PB._nd_one(nd, 2)), 0)
            self.assertEqual((ctx.ix_pref_k, ctx.ix_floor), (-1, False))
            self.assertEqual(search.call_count, 1)


class TestPhaseK4RelationalTransfer(unittest.TestCase):
    @staticmethod
    def _run(agent, world):
        agent.begin_episode()
        while not world.done():
            action = world.canon_of_raw(agent.select(world.observe()))
            world.step(action)
            agent.observe(world.observe())
        agent.end_episode()

    def test_recombinant_five_node_transfer_with_and_without_entity_analogy(self) -> None:
        roles = [*WD.R1C_ITEMS, *WD.R1C_SWITCHES, "vessel"]
        source = WD.make_rschema(np.random.default_rng([SYNTH_SEED, 90]), roles, 3, 9)
        target = WD.make_rschema(np.random.default_rng([SYNTH_SEED, 91]), roles, 5, 9)
        target.rec = {role: (source.k_kind, source.kinds[role]) for role in ("reagent", "sw_true", "vessel")}
        for analogy in (1, 0):
            with self.subTest(use_entity_analogy=analogy):
                agent = PhaseK4Agent(Config(seed=SYNTH_SEED, use_entity_analogy=analogy))
                for ep in range(8):
                    w = WD.RelWorld(source, np.random.default_rng([SYNTH_SEED, 92, ep]), WD.R1C_ITEMS,
                                    WD.R1C_SWITCHES, True, False, False, 0, 24)
                    agent.begin_episode()
                    steps = ["next"] * 3 + ["prev"] * 3 + ["noop", "process", ("take", "reagent"), "process"]
                    steps += ([("act", "sw_true"), "process"] if ep % 2 == 0
                              else ["noop", "process", ("act", "sw_true"), "process"])
                    _script(agent, w, [w.actions.index(a) for a in steps])
                    self.assertTrue(w.solved())
                    agent.end_episode()
                self.assertGreater(int(agent.core.v1_n[0]), 0)
                self.assertGreater(agent.cz.n_identified(), 0)
                w = WD.RelWorld(target, np.random.default_rng([SYNTH_SEED, 93]), WD.R1C_ITEMS,
                                WD.R1C_SWITCHES, True, False, False, 0, 24)
                self._run(agent, w)
                self.assertTrue(w.solved())

    def test_matched_controls_distinguish_timed_lever_decoy(self) -> None:
        sc = WD.make_rschema(np.random.default_rng([SYNTH_SEED, 94]), ["gate", "lever"], 3, 7)
        for require in (1, 0):
            with self.subTest(require_intervention=require):
                agent = PhaseK4Agent(Config(seed=SYNTH_SEED, require_intervention=require))
                for ep in range(10):
                    w = WD.r3c_world(sc, np.random.default_rng([SYNTH_SEED, 95, ep]), transfer=False)
                    agent.begin_episode()
                    steps = ["open", "pull" if ep % 2 == 0 else "noop"] + ["noop"] * 4 + ["open"]
                    _script(agent, w, [w.actions.index(a) for a in steps])
                    self.assertTrue(w.solved())
                    pull_raw = int(sc.act_ids[w.actions.index("pull")])
                    pull = int(np.flatnonzero(agent.pre[3].raw_acts == pull_raw)[0])
                    agent.end_episode()
                rows = agent.cz.st_meta[:int(agent.cz.st_n[0])]
                status = API.CA.CONFOUNDED if require else API.CA.IDENTIFIED
                self.assertIn(status, rows[rows[:, 2] == pull, 4].tolist())
                trap = WD.r3c_world(sc, np.random.default_rng([SYNTH_SEED, 96]), transfer=True)
                self._run(agent, trap)
                self.assertEqual(trap.solved(), bool(require))
                self.assertEqual(trap.failed, not bool(require))



class TestPhaseK4R3aR1cFixes(unittest.TestCase):
    """Regressions for docs/phase-k4-r3a-r1c-fix.md (diagnosis: docs/phase-k4-step-a-r3a-r1c-diagnosis.md)."""

    # R3a causal screening ---------------------------------------------------------------------------------
    @staticmethod
    def _rows(cz, i, rows) -> None:
        for y, carry, t, st in rows:
            states = np.asarray(st, dtype=np.int64)
            cz.overlay(i, y, API.CA.EF_SET if y else API.CA.EF_NONE, 4242 if y else 0)
            cz.record(i, y, carry, t, 0, states, 0, 0)
        cz.commit_overlay(np.array([i]))

    def test_two_carriers_explain_target_until_a_carrier_fails(self) -> None:
        h_a, h_b = 7001, 7002
        cz = API.CA.Causal()
        i = cz.ensure(0, 6, 9001)
        self._rows(cz, i, [(0, 0, 0, [0]), (1, h_a, 5, [0]), (1, h_b, 9, [0])])
        self.assertTrue(cz.separable(i))
        self.assertFalse(cz.unexplained(i))  # no V2 screening of a carry-explained target
        self._rows(cz, i, [(0, h_a, 14, [0])])
        self.assertFalse(cz.separable(i))
        self.assertTrue(cz.unexplained(i))  # a previously successful carrier failed: screening reopens
        # ... unless another observable guard still separates the outcomes
        cz2 = API.CA.Causal()
        i2 = cz2.ensure(0, 6, 9001)
        self._rows(cz2, i2, [(0, 0, 0, [55]), (1, h_a, 5, [66]), (1, h_b, 9, [66]), (0, h_a, 14, [55])])
        self.assertTrue(cz2.separable(i2))
        self.assertFalse(cz2.unexplained(i2))
        # a success with an empty hand keeps the set guard out (it would need carry == 0 in the set)
        cz3 = API.CA.Causal()
        i3 = cz3.ensure(0, 6, 9001)
        self._rows(cz3, i3, [(1, 0, 0, [0]), (1, h_a, 5, [0]), (0, h_b, 9, [0]), (0, 0, 11, [0])])
        self.assertTrue(cz3.unexplained(i3))

    # R3a trial exclusions ---------------------------------------------------------------------------------
    @staticmethod
    def _pair_ctx() -> tuple:
        ctx = PL.Ctx()
        pick, drop, south, east, north, west = range(6)
        ctx.d, ctx.ne, ctx.na, ctx.ncols = 2, 2, 6, 6
        ctx.act_c = np.arange(ctx.na)
        ctx.known = np.ones((ctx.na, 1), dtype=bool)
        ctx.T = np.zeros((ctx.ncols, 1), dtype=np.int64)
        ctx.Dw = np.array([(0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)])[:, None, :]
        ctx.part = np.full(ctx.na, -1, dtype=np.int64)
        ctx.locc = ctx.part.copy()
        ctx.locc[[pick, drop]] = east
        ctx.forbid = np.zeros(ctx.na, dtype=bool)
        ctx.forbid_pair = np.zeros((ctx.na, PL.PC), dtype=bool)
        ctx.ix_cand = np.zeros(ctx.na, dtype=bool)
        ctx.ix_cand[[pick, drop]] = True
        ctx.ix_type = np.zeros((ctx.na, PL.PC), dtype=np.int64)
        ctx.ix_new, ctx.ix_need, ctx.ix_set = (np.zeros_like(ctx.ix_type) for _ in range(3))
        ctx.ix_ok = np.ones((ctx.na, PL.PC, PL.PC + 1), dtype=bool)
        ctx.ix_type[pick, 3], ctx.ix_type[drop, 3] = API.CA.EF_ACQUIRE, API.CA.EF_DROP
        ctx.ix_type[pick, 5] = API.CA.EF_ACQUIRE  # a second carryable prototype
        ctx.goal_kind = -1
        floor = {(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)}
        walls = np.array([(x, y, 0) for x in range(-1, 4) for y in range(5) if (x, y) not in floor])
        ctx.s_keys = np.sort(PL.pack_pos(walls, ctx.d))
        ctx.s_proto = np.ones(len(walls), dtype=np.int64)
        ctx.cls[1] = PL.CL_BLOCK
        return ctx, (pick, drop, south, east, north, west)

    def test_excluded_pair_blocks_only_that_partner_at_each_node(self) -> None:
        ctx, (pick, drop, south, _, _, _) = self._pair_ctx()
        nd = PB.OptionBRTDP()._node_nd(0)
        nd[0][0, :2], nd[2][0] = (0, 1), -1
        nd[3][0, :2], nd[4][0, :2, :2] = (3, 5), ((1, 1), (1, 2))  # prototype 3 east of the focal, 5 one row below
        ctx.forbid_pair[pick, 5] = True
        _, _, valid, _, kp, ok = PL.successors(ctx, nd, False)
        self.assertTrue(valid[pick])  # the same verb stays usable on another partner
        self.assertEqual(int(kp[pick]), 3)
        self.assertTrue(ok[pick])
        child = PB._nd_one(PL.successors(ctx, nd, False)[0], south)
        self.assertEqual(child[0][0, :2].tolist(), [0, 2])
        _, _, valid2, _, kp2, _ = PL.successors(ctx, child, False)
        self.assertFalse(valid2[pick])  # the excluded pair is reached only at the future node's locus
        self.assertFalse(bool(PL.ix_untried(ctx, child, only=pick)[0]))
        self.assertTrue(bool(PL.ix_untried(ctx, nd, only=pick)[0]))
        free = tuple(x.copy() for x in nd)
        free[0][0, :2] = (0, 3)  # nothing east of the focal
        self.assertEqual(int(PL.partner_proto(ctx, *free[:5], np.array([drop]))[0]), -1)  # empty hand: none
        free[2][0], free[4][0, 0] = 0, PL.POS_NONE  # carrying prototype 3: a release reaches the carried entity
        self.assertEqual(int(PL.partner_proto(ctx, *free[:5], np.array([drop]))[0]), 3)
        self.assertEqual(int(PL.partner_proto(ctx, *free[:5], np.array([pick]))[0]), -1)  # not a release verb

    def test_controller_scopes_trial_exclusions_to_pairs_and_invalidates_caches(self) -> None:
        sc = WD.make_gschema(np.random.default_rng([SYNTH_SEED, 4]), n_dist=0, opaque_frame=False)
        ag = PhaseK4Agent(Config(seed=SYNTH_SEED))
        TestPhaseK4PreGateFixes()._key_door_episode(ag, _locked_key_room(sc))
        w = _locked_key_room(sc)
        ag.begin_episode()
        ag.select(w.observe())
        s, p = ag.scope, ag._memo[1]
        ai = ag._act_idx(p)
        hs = [int(p.ehash[e]) for e in ai[ai >= 0].tolist()]
        self.assertGreaterEqual(len(set(hs)), 2)
        h_a, h_b = hs[0], next(h for h in hs if h != hs[0])
        k_a, k_b = ag._proto_index(s, h_a), ag._proto_index(s, h_b)
        act = {g: int(np.flatnonzero(p.raw_acts == int(sc.act_ids[g]))[0]) for g in (WD.G_PICK, WD.G_DROP, WD.G_TOG)}
        cz = ag.cz
        i = cz.ensure(s, act[WD.G_TOG], h_b)
        j0 = cz.add_candidate(i, s, act[WD.G_DROP], h_a, 3)
        cz.add_candidate(i, s, act[WD.G_PICK], h_b, 3)
        ag.trial_mode, ag.trial_row, ag.trial_tgt, ag.trial_done = API.TRIAL_ACTIVE, j0, i, False
        ag._controller(s, p, False)
        self.assertFalse(ag._forbid.any())  # no action-wide ban
        self.assertTrue(bool(ag._forbid_pair[act[WD.G_PICK], k_b]))
        self.assertFalse(bool(ag._forbid_pair[act[WD.G_PICK], k_a]))
        self.assertFalse(bool(ag._forbid_pair[act[WD.G_TOG], k_b]))  # the target pair is never excluded
        self.assertFalse(bool(ag._forbid_pair[act[WD.G_DROP], k_a]))  # the scheduled candidate stays executable
        ctx = ag._ensure_ctx(s, p)
        self.assertTrue(bool(ctx.forbid_pair[act[WD.G_PICK], k_b]))
        ver, dver = ag.ctx_ver, ag._dyna_model_ver(ctx)
        ag.trial_done = True  # trial restrictions lifted: every cached plan key must change
        ag._controller(s, p, False)
        ctx2 = ag._ensure_ctx(s, p)
        self.assertIsNot(ctx2, ctx)
        self.assertNotEqual(ag.ctx_ver, ver)
        self.assertFalse(ctx2.forbid_pair.any())
        self.assertNotEqual(ag._dyna_model_ver(ctx2), dver)

    # R3a seed-803 exploration -----------------------------------------------------------------------------
    def test_tried_is_keyed_on_the_world_layout(self) -> None:
        """An attempt counts as tried only in the world layout it was made in (agent pose excluded): an item picked up
        and later left in a passage is untried again; the same attempt in the same layout stays tried."""
        ctx, (pick, drop, south, _, _, _) = self._pair_ctx()
        ctx.ix_cand[:] = False
        ctx.ix_cand[[pick, drop]] = True
        ctx.cls[6] = PL.CL_PASS  # an open passage entity (prototype 6)
        nd = PB.OptionBRTDP()._node_nd(0)
        nd[0][0, :2], nd[2][0] = (0, 1), 0  # carrying prototype 3, the passage east of the focal
        nd[3][0, :2], nd[4][0, :2, :2] = (3, 6), ((PL.POS_NONE, PL.POS_NONE), (1, 1))
        self.assertTrue(bool(PL.ix_untried(ctx, nd, only=pick)[0]))  # verbs probe the entity
        # purposeful placement onto free floor is preserved; facing the passage is not floor
        free = tuple(x.copy() for x in nd)
        free[0][0, :2] = (0, 2)
        ctx.ix_floor, ctx.ix_pref_k = True, -2
        self.assertTrue(bool(PL.ix_untried(ctx, free, only=drop)[0]))
        self.assertFalse(bool(PL.ix_untried(ctx, nd, only=drop)[0]))
        ctx.ix_floor, ctx.ix_pref_k = False, -1
        # the item was picked up where it first lay; it now lies in the passage: a different layout, so untried
        before = tuple(x.copy() for x in nd)
        before[2][0], before[4][0, 0, :2] = -1, (0, 0)
        lying = tuple(x.copy() for x in nd)
        lying[2][0], lying[4][0, 0, :2] = -1, (1, 1)
        k_pick = PL.ix_key(np.array([pick]), np.array([3]), np.array([0]))
        ctx.ix_tried = np.sort(PL.tried_key(k_pick, PL.lay_key(before, ctx.d, ctx.ne)))
        self.assertTrue(bool(PL.ix_untried(ctx, lying, only=pick)[0]))
        # tried in this layout: tried, from any agent pose
        ctx.ix_tried = np.sort(PL.tried_key(k_pick, PL.lay_key(lying, ctx.d, ctx.ne)))
        self.assertFalse(bool(PL.ix_untried(ctx, lying, only=pick)[0]))
        moved = tuple(x.copy() for x in lying)
        moved[0][0, :2], moved[1][0] = (1, 2), (int(lying[1][0]) + 1) % max(ctx.nst, 1)
        self.assertEqual(int(PL.lay_key(moved, ctx.d, ctx.ne)[0]), int(PL.lay_key(lying, ctx.d, ctx.ne)[0]))
        # a hazard key holds in every layout
        ctx.ix_tried = np.zeros(0, dtype=np.int64)
        ctx.ix_haz_keys = np.sort(k_pick)
        self.assertFalse(bool(PL.ix_untried(ctx, lying, only=pick)[0]))

    # R1c control attempts, recovery and timing ------------------------------------------------------------
    ROLES = [*WD.R1C_ITEMS, *WD.R1C_SWITCHES, "vessel"]
    PREFIX = ["next"] * 3 + ["prev"] * 3 + ["noop"]  # kinematics first: the matched delay needs a known wait action

    def _r1c(self, script: list, budget: int = 18):
        sc = WD.make_rschema(np.random.default_rng([SYNTH_SEED, 97]), self.ROLES, 3, 9)
        agent = PhaseK4Agent(Config(seed=SYNTH_SEED))
        w = WD.RelWorld(sc, np.random.default_rng([SYNTH_SEED, 98]), WD.R1C_ITEMS, WD.R1C_SWITCHES, True, False,
                        False, 0, 24)
        agent.begin_episode()
        _script(agent, w, [w.actions.index(a) for a in script])
        self.assertTrue(w.solved())
        raw = agent.pre[3].raw_acts
        agent.end_episode()
        act = {name: int(np.flatnonzero(raw == int(sc.act_ids[w.actions.index(name)]))[0])
               for name in (("act", "sw_true"), ("act", "sw_inert"), "process")}
        rows = agent.cz.st_meta[: int(agent.cz.st_n[0])]
        row = {name: int(np.flatnonzero(rows[:, 2] == act[name])[0]) for name in (("act", "sw_true"), ("act", "sw_inert"))
               if np.any(rows[:, 2] == act[name])}
        return agent, sc, row

    def _episode(self, agent, sc, budget: int, seed: int) -> tuple[WD.RelWorld, list]:
        w = WD.RelWorld(sc, np.random.default_rng([SYNTH_SEED, seed]), WD.R1C_ITEMS, WD.R1C_SWITCHES, True, False,
                        False, 0, budget)
        agent.begin_episode()
        names = []
        while not w.done():
            a = w.canon_of_raw(agent.select(w.observe()))
            names.append((w.actions[a], w.carry))
            w.step(a)
            agent.observe(w.observe())
        self.mode = int(agent.ep[API.EP_TRIAL_MODE])  # the episode's trial mode (end_episode resets it)
        agent.end_episode()
        return w, names

    def test_control_attempt_runs_without_withheld_identified_setter_then_recovers(self) -> None:
        script = self.PREFIX + [("take", "reagent"), "process", ("act", "sw_inert"), ("act", "sw_true"), "process"]
        agent, sc, row = self._r1c(script)
        cz = agent.cz
        j_true, j_inert = row[("act", "sw_true")], row[("act", "sw_inert")]
        self.assertEqual(cz.t_ref(j_inert), 11)
        cz.st_cnt[j_true] = (3, 3, 0, 3)
        self.assertEqual(cz.update_state(j_true, True), API.CA.IDENTIFIED)
        cz.st_cnt[j_inert] = (3, 3, 0, 0)  # active trials succeeded with the identified setter also executed
        w, names = self._episode(agent, sc, 18, 99)
        self.assertEqual(self.mode, API.TRIAL_CONTROL)
        acts = [n for n, _ in names]
        first = acts.index("process")
        self.assertEqual(names[first][1], "reagent")  # the real carry guard is held
        self.assertGreaterEqual(first, cz.t_ref(j_inert))  # matched delay
        self.assertNotIn(("act", "sw_true"), acts[:first])
        self.assertNotIn(("act", "sw_inert"), acts[:first])
        self.assertEqual(cz.st_cnt[j_inert].tolist(), [3, 3, 0, 1])  # counted once
        self.assertEqual(cz.st_cnt[j_true].tolist(), [3, 3, 0, 3])  # IDENTIFIED rows collect no outcomes
        self.assertTrue(w.solved())  # recovery through the normal selection path
        self.assertIn(("act", "sw_true"), acts[first:])
        self.assertLessEqual(w.steps, cz.t_ref(j_inert) + 4)

    def test_control_trial_timing_feasible_and_insufficient_budget(self) -> None:
        for t_succ, feasible in ((11, True), (16, False)):
            with self.subTest(t_ref=t_succ):
                script = (self.PREFIX + [("take", "reagent"), "process"] + ["noop"] * (t_succ - 10)
                          + [("act", "sw_true"), "process"])
                agent, sc, row = self._r1c(script)
                cz = agent.cz
                j = row[("act", "sw_true")]
                self.assertEqual(cz.t_ref(j), t_succ)
                cz.st_cnt[j] = (4, 4, 0, 0)  # active budget spent: only a matched control is wanted
                # an attempt without the observable carry condition contributes nothing, even after t_ref
                probe = copy.deepcopy(agent)
                wp = WD.RelWorld(sc, np.random.default_rng([SYNTH_SEED, 100]), WD.R1C_ITEMS, WD.R1C_SWITCHES, True,
                                 False, False, 0, 18)
                probe.begin_episode()
                _script(probe, wp, [wp.actions.index(a) for a in ["noop"] * t_succ + ["process"]])
                probe.end_episode()
                self.assertEqual(probe.cz.st_cnt[j].tolist(), [4, 4, 0, 0])
                w, names = self._episode(agent, sc, 18, 101)
                acts = [n for n, _ in names]
                self.assertTrue(w.solved())
                if feasible:
                    self.assertEqual(self.mode, API.TRIAL_CONTROL)
                    self.assertEqual(acts.index("process"), t_succ)  # the matched attempt at t_ref
                    self.assertEqual(cz.st_cnt[j].tolist(), [4, 4, 0, 1])
                    self.assertLessEqual(w.steps, t_succ + 3)
                else:
                    # no control fits 18 steps (t_ref 16 + attempt + 2-step recovery): none is scheduled, the early
                    # ordinary success adds no trial evidence, and its time becomes the candidate's t_ref
                    self.assertEqual(self.mode, API.TRIAL_NONE)
                    self.assertLess(acts.index("process"), t_succ)
                    self.assertEqual(cz.st_cnt[j].tolist(), [4, 4, 0, 0])
                    self.assertLess(cz.t_ref(j), t_succ)
                    w2, _ = self._episode(agent, sc, 18, 102)
                    self.assertEqual(self.mode, API.TRIAL_CONTROL)
                    self.assertTrue(w2.solved())
                    self.assertEqual(cz.st_cnt[j].tolist(), [4, 4, 0, 1])


if __name__ == "__main__":
    unittest.main()
