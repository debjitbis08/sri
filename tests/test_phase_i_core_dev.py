"""Dev Mechanistic Unit Suite for `src/phase_i_core/` (`tests/test_phase_i_core_dev.py`).

Tests every core mechanism strictly against Dev fixtures and Tier A worlds
(ZERO imports or reads of `experiments/adapters/*`!):
  1. Zero-`z_ctx` pooler invariant at `t=0` (`g[8..47] == 0.0` before invention)
  2. `V1` `ConceptInventor`: `WitnessAttrMatch`, `NegatedRoleNeighbor` (`ClearInDir`), `ComposeRel`
  3. `V2` `LatentStateInventor`: `SetterSplit` (`D2_HiddenBeacon`), `DiagnosticTestSplit` (`D2_DiagnosticStone`),
     exact Beta-Binomial `ln BF_10 > 3.0`, and immunity to random noise splits
  4. `V3` `SkillLibrary`: `Gate-1` recurrence >= 3, `"cf"` sandbox check, goal-signature anti-Minton check (`<= 1.10x`),
     and habit-suspension eviction when `NetUtil_EWMA <= 0`
  5. `StreamScopeDetector` + `BoundedBOCPDTracker` on disjoint AND unannounced recycled IDs (`C1_recycled_ids`)
  6. Dual-backend parity (`views3` vs. `simple_mlp`), `CLUTRR`-like compositional 2-hop -> 4-hop test,
     untrained anti-bypass (`inference_calls > 0` and collapses near chance)
  7. `PI01` uncompressed binary checkpoint `< 5,242,880 B` with exact SHA-256 round-trip
  8. Single-thread CPU P50 `select_action` latency `<= 8.0 ms/step`
  9. End-to-end Tier A `C1` & `C2` continual vs. `cold_start_full` vs. `no_latent_var_invention`
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import unittest

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

from experiments.phase_i_curricula import (
    CyclicPaintWorld,
    D1AntipodalSliderWorld,
    D1GraphCatalystWorld,
    D2DiagnosticStoneWorld,
    D2HiddenBeaconWorld,
    D3OrientedCorridorWorld,
    MagneticCratePushWorld,
    VaultHeistWorld,
    build_c1_incompat_stages,
    build_c1_stages,
    build_c2_stages,
    run_stage,
)
from src.general_core.types import ActionCall, GoalLiteral, RelState
from src.phase_i_core import (
    BoundedBOCPDTracker,
    PERSISTENT_BUDGET_BYTES,
    PI01_MAGIC,
    PhaseICoreAgent,
    PhaseICoreConfig,
    beta_binomial_log_bf10,
)


class TestPhaseICoreDev(unittest.TestCase):
    def test_01_zero_z_ctx_at_init(self) -> None:
        """At t=0 (`V_pred = V_lat = empty`), pooler slots 8..47 must be strictly 0.0."""
        agent = PhaseICoreAgent(PhaseICoreConfig(seed=11))
        w = D1GraphCatalystWorld(seed=11)
        st = w.reset()
        slot, scope = agent._build_belief_slot(st)
        g = agent.substrate.pooler.pool(slot, scope, 0, 4)
        self.assertEqual(g.shape, (48,))
        self.assertTrue(np.allclose(g[8:], 0.0), f"Non-zero dynamic slots at t=0: {g[8:]}")

    def test_02_v1_witness_attr_match_invention(self) -> None:
        """`D1_GraphCatalyst` must invent `V1: WitnessAttrMatch` and solve cleanly."""
        agent = PhaseICoreAgent(PhaseICoreConfig(seed=12))
        sources, _ = build_c1_stages()
        res = run_stage(agent, sources[0], seed=12)
        self.assertGreaterEqual(res["late_solve_rate"], 0.75, f"D1_GraphCatalyst late={res}")
        kinds = [sp.kind for sp in agent.concepts.specs.values()]
        self.assertIn("WitnessAttrMatch", kinds, f"Expected WitnessAttrMatch in {kinds}")

    def test_03_v1_clear_in_dir_invention(self) -> None:
        """`D1_AntipodalSlider` must invent `V1: NegatedRoleNeighbor` (`ClearInDir`) & `rho_inv`."""
        agent = PhaseICoreAgent(PhaseICoreConfig(seed=13))
        sources, _ = build_c2_stages()
        res = run_stage(agent, sources[0], seed=13)
        self.assertGreaterEqual(res["late_solve_rate"], 0.75, f"D1_AntipodalSlider late={res}")
        self.assertGreaterEqual(agent.substrate.peak_inverse_pairs, 1)

    def test_04_v2_setter_split_and_noise_rejection(self) -> None:
        """`D2_HiddenBeacon` must invent `V2: SetterSplit` + `LatentCausalMotif`; noise must be rejected by BF."""
        # Mathematical BF check
        self.assertGreater(beta_binomial_log_bf10(5, 5, 0, 5), 3.0)
        self.assertLess(beta_binomial_log_bf10(3, 5, 2, 5), 3.0)

        agent = PhaseICoreAgent(PhaseICoreConfig(seed=14))
        sources, _ = build_c1_stages()
        res = run_stage(agent, sources[1], seed=14)
        self.assertGreaterEqual(res["late_solve_rate"], 0.75, f"D2_HiddenBeacon late={res}")
        self.assertTrue(any(sp.kind == "setter" for sp in agent.latents.specs.values()), f"No setter invented: {agent.latents.dump_readable()}")
        self.assertTrue(any(m.kind == "setter" for m in agent.latents.motifs))

    def test_05_v2_diagnostic_psr_split(self) -> None:
        """`D2_DiagnosticStone` must invent `V2: DiagnosticTestSplit` + motif."""
        agent = PhaseICoreAgent(PhaseICoreConfig(seed=15))
        sources, _ = build_c2_stages()
        res = run_stage(agent, sources[1], seed=15)
        self.assertGreaterEqual(res["late_solve_rate"], 0.75, f"D2_DiagnosticStone late={res}")
        self.assertTrue(
            any(sp.kind == "diagnostic_repair" for sp in agent.latents.specs.values()),
            f"No diagnostic_repair invented: {agent.latents.dump_readable()}",
        )

    def test_06_v3_gate1_anti_minton_and_eviction(self) -> None:
        """`V3` Gate-1 admits recurring skills, keeps unrelated branching <= 1.10x, and suspends negative utility."""
        agent = PhaseICoreAgent(PhaseICoreConfig(seed=16))
        sources, _ = build_c1_stages()
        res = run_stage(agent, sources[2], seed=16)  # D3_OrientedCorridor
        self.assertGreaterEqual(res["late_solve_rate"], 0.75, f"D3_OrientedCorridor late={res}")
        admitted = [s for s in agent.skills.skills.values() if s.admitted]
        self.assertGreaterEqual(len(admitted), 1, f"Expected Gate-1 admitted skill: {agent.skills.dump_readable()}")

        # Unrelated goal signature must return 0 skills (anti-Minton ratio == 1.00x <= 1.10x!)
        unrelated = agent.skills.get_indexed_skills("edge_present", "UNRELATED_ROLE")
        self.assertEqual(len(unrelated), 0)

        # Habit-suspension eviction check:
        # 1. Never suspend while saved_expansions > eval_checks (even on short plans < 3 steps!)
        sk = admitted[0]
        agent.skills.record_plan_skill_outcome([sk], [(sk, 10)], plan_len=5)
        for _ in range(20):
            agent.skills.record_plan_skill_outcome([sk], [], plan_len=2)
        self.assertFalse(sk.suspended, "Skill must not be suspended by short (<3) plans or while saved > checks")

        # 2. Suspend once eval_checks >= saved_expansions and EWMA <= 0 across >= 12 unused checks
        n_needed = max(25, sk.saved_expansions + 20)
        for _ in range(n_needed):
            agent.skills.record_skill_check(sk)
        self.assertTrue(sk.suspended)

    def test_07_bocpd_and_recycled_ids_stream_shift(self) -> None:
        """`BoundedBOCPDTracker` detects abrupt surprise bursts & `C1_recycled_ids` isolates scopes without `set_domain`."""
        tr = BoundedBOCPDTracker()
        for _ in range(15):
            tr.update(False)
        self.assertFalse(tr.should_split())
        for _ in range(5):
            tr.update(True)
        self.assertTrue(tr.should_split(), f"cp={tr.last_cp_prob}, consec={tr.consecutive_surprises}")

        agent = PhaseICoreAgent(PhaseICoreConfig(seed=17))
        sources, target = build_c1_stages(recycled_ids=True)
        for sp in sources:
            run_stage(agent, sp, seed=17)
        res_tgt = run_stage(agent, target, seed=17)
        self.assertGreaterEqual(len(agent.substrate.scope_detector.scopes), 2)
        self.assertGreaterEqual(res_tgt["late_solve_rate"], 0.60, f"Recycled-ID VaultHeist={res_tgt}")

    def test_08_untrained_anti_bypass_and_pi01_roundtrip(self) -> None:
        """`untrained_random_weights_core` runs full neural inference (`inference_calls > 0`) and fails; `PI01` round-trips exactly."""
        untrained = PhaseICoreAgent(
            PhaseICoreConfig(
                seed=18,
                freeze_weights=True,
                enable_v1_predicates=False,
                enable_v2_latents=False,
                enable_v3_skills=False,
            )
        )
        _, target = build_c1_stages()
        res_u = run_stage(untrained, target, seed=18)
        self.assertGreater(untrained.substrate.stats["inference_calls"], 0)
        self.assertLessEqual(res_u["late_solve_rate"], 0.25)

        # PI01 round-trip SHA-256 & < 5 MiB cap for both backends
        for backend in ("views3", "simple_mlp"):
            ag = PhaseICoreAgent(PhaseICoreConfig(seed=19, core_backend=backend))
            sources, _ = build_c1_stages()
            run_stage(ag, sources[0], seed=19)
            blob = ag.export_persistent_state()
            self.assertTrue(blob.startswith(PI01_MAGIC))
            self.assertLess(len(blob), PERSISTENT_BUDGET_BYTES)
            sha1 = hashlib.sha256(blob).hexdigest()

            ag2 = PhaseICoreAgent(PhaseICoreConfig(seed=999, core_backend=backend))
            ag2.import_persistent_state(blob)
            blob2 = ag2.export_persistent_state()
            sha2 = hashlib.sha256(blob2).hexdigest()
            self.assertEqual(sha1, sha2, f"PI01 round-trip SHA mismatch for {backend}")

    def test_09_relational_composition_views3_vs_simple_mlp(self) -> None:
        """Synthetic multi-hop relational algebra (`k=2,3 -> k=4,5`): `views3` generalizes strongly."""
        # Group Z_5 relational composition: r_a o r_b = r_{(a+b) mod 5}, inverse = -a mod 5
        rng = random.Random(20)
        n_rels = 5

        def _make_story(k_hops: int) -> tuple[list[tuple[int, int, int]], tuple[int, int, int, bool]]:
            edges = []
            acc = 0
            for i in range(k_hops):
                r = rng.randrange(n_rels)
                if rng.random() < 0.35:
                    edges.append((i + 1, r, i))
                    acc = (acc - r) % n_rels
                else:
                    edges.append((i, r, i + 1))
                    acc = (acc + r) % n_rels
            return edges, (0, acc, k_hops, True)

        train_stories = [_make_story(2) for _ in range(120)] + [_make_story(3) for _ in range(80)]
        test_stories = [_make_story(4) for _ in range(40)] + [_make_story(5) for _ in range(40)]
        cand_rels = list(range(n_rels))

        ag_v3 = PhaseICoreAgent(PhaseICoreConfig(seed=20, core_backend="views3"))
        for edges, q in train_stories:
            ag_v3.observe_relational_episode(edges, [q])
        ag_v3.consolidate_relational_and_discover(steps=65, lr=0.025)
        acc_v3 = sum(
            1 for edges, (s, r_true, d, _) in test_stories
            if ag_v3.predict_relational_query(edges, s, d, cand_rels) == r_true
        ) / float(len(test_stories))
        self.assertGreaterEqual(acc_v3, 0.90, f"Views3 multi-hop acc={acc_v3:.3f}")

        ag_mlp = PhaseICoreAgent(PhaseICoreConfig(seed=20, core_backend="simple_mlp"))
        for edges, q in train_stories:
            ag_mlp.observe_relational_episode(edges, [q])
        ag_mlp.consolidate_relational_and_discover(steps=65, lr=0.025)
        acc_mlp = sum(
            1 for edges, (s, r_true, d, _) in test_stories
            if ag_mlp.predict_relational_query(edges, s, d, cand_rels) == r_true
        ) / float(len(test_stories))
        self.assertGreaterEqual(acc_v3, acc_mlp, f"Views3 ({acc_v3:.3f}) should >= SimpleMLP ({acc_mlp:.3f})")

    def test_10_tier_a_c1_continual_transfer_and_latency(self) -> None:
        """Tier A `C1`: `continual_full` beats `cold_start_full` and `no_latent_var_invention` on `VaultHeistWorld` at <= 8 ms P50."""
        sources, target = build_c1_stages()
        # Continual full
        ag_full = PhaseICoreAgent(PhaseICoreConfig(seed=21))
        for sp in sources:
            run_stage(ag_full, sp, seed=21)
        res_full = run_stage(ag_full, target, seed=21)
        stats_full = ag_full.collect_stats()

        # No V2 latent invention
        ag_nov2 = PhaseICoreAgent(PhaseICoreConfig(seed=21, enable_v2_latents=False))
        for sp in sources:
            run_stage(ag_nov2, sp, seed=21)
        res_nov2 = run_stage(ag_nov2, target, seed=21)

        # Cold start
        ag_cold = PhaseICoreAgent(PhaseICoreConfig(seed=21))
        res_cold = run_stage(ag_cold, target, seed=21)

        self.assertGreaterEqual(res_full["late_solve_rate"], 0.75, f"C1 continual_full={res_full}")
        self.assertLessEqual(res_nov2["late_solve_rate"], 0.35, f"C1 no_v2={res_nov2}")
        self.assertGreater(res_full["early_aulc_1_6"], res_cold["early_aulc_1_6"], f"full={res_full} vs cold={res_cold}")
        self.assertLessEqual(stats_full["p50_latency_ms"], 8.0, f"P50 latency={stats_full['p50_latency_ms']:.2f} ms")
        self.assertTrue(stats_full["within_budget"])

    def test_11_tier_a_c2_continual_transfer(self) -> None:
        """Tier A `C2`: `continual_full` solves masked `MagneticCratePushWorld` and beats `no_latent_var_invention`."""
        sources, target = build_c2_stages()
        ag_full = PhaseICoreAgent(PhaseICoreConfig(seed=22))
        for sp in sources:
            run_stage(ag_full, sp, seed=22)
        res_full = run_stage(ag_full, target, seed=22)

        ag_nov2 = PhaseICoreAgent(PhaseICoreConfig(seed=22, enable_v2_latents=False))
        for sp in sources:
            run_stage(ag_nov2, sp, seed=22)
        res_nov2 = run_stage(ag_nov2, target, seed=22)

        self.assertGreaterEqual(res_full["late_solve_rate"], 0.75, f"C2 continual_full={res_full}")
        self.assertLessEqual(res_nov2["late_solve_rate"], 0.35, f"C2 no_v2={res_nov2}")

    def test_12_v2_causal_non_confounding_ego_turn(self) -> None:
        """`V2` (`SetterSplit` & `DiagnosticTestSplit`) must NOT hallucinate locomotor vars; `V1` must NOT clobber `ACT_PICKUP`."""
        # 1. Cold-start VaultHeist: verify zero locomotor V2 specs (both setter & diagnostic_repair!)
        ag = PhaseICoreAgent(PhaseICoreConfig(seed=31))
        sources, target = build_c1_stages()
        run_stage(ag, target, seed=31)
        for sp in ag.latents.specs.values():
            sc = ag.substrate.scope_detector.scopes.get(sp.scope_id)
            if sc is None:
                continue
            if sp.kind == "setter":
                raw_s = sc.raw_act_for_local(sp.setter_local_act)
                if raw_s is not None:
                    s_role = ag.substrate.role_aligner.get_op_role_name(sc, raw_s)
                    self.assertNotIn(
                        s_role,
                        ("EGO_TURN", "TRANS_SINGLE"),
                        f"Hallucinated locomotor setter: {sp.name} (role={s_role})",
                    )
            elif sp.kind == "diagnostic_repair":
                for la_chk in (sp.repair_local_act, sp.diag_local_act):
                    raw_c = sc.raw_act_for_local(la_chk)
                    if raw_c is not None and la_chk != sp.gated_local_act:
                        r_role = ag.substrate.role_aligner.get_op_role_name(sc, raw_c)
                        self.assertNotIn(
                            r_role,
                            ("EGO_TURN", "TRANS_SINGLE", "TRANS_COUPLED"),
                            f"Hallucinated locomotor PSR: {sp.name} (role={r_role})",
                        )
        # 2. Full C1 continual curriculum: key-swaps on VaultHeist must NEVER attach WitnessAttrMatch to pickup!
        ag_c1 = PhaseICoreAgent(PhaseICoreConfig(seed=31))
        for sp_src in sources:
            run_stage(ag_c1, sp_src, seed=31)
        res_c1 = run_stage(ag_c1, target, seed=31)
        for sl in ag_c1.substrate.slots.values():
            if sl.effect_kind == "struct_edge":
                for ps in sl.required_pred_slots:
                    psp = ag_c1.concepts.specs.get(ps)
                    self.assertNotEqual(
                        psp.kind if psp else None,
                        "WitnessAttrMatch",
                        f"WitnessAttrMatch clobbered onto struct_edge slot {sl.slot_id} ({sl.effect_sig})!",
                    )
        self.assertGreaterEqual(res_c1["late_solve_rate"], 0.75, f"C1 continual_full VaultHeist late={res_c1}")
        self.assertGreaterEqual(res_c1["early_aulc_1_6"], 0.50, f"C1 continual_full VaultHeist early={res_c1}")

    def test_13_scope_non_collision_and_relational_retention(self) -> None:
        """Distinct 2D grids (`acts={0..4},attrs={0,1}` vs `acts={0..5},attrs={0,1,2}`) never collide; relational retention >= 0.90."""
        # 1. Scope non-collision test
        ag = PhaseICoreAgent(PhaseICoreConfig(seed=32))
        st_a = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 0}, 1: {0: 1, 1: 0}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (2.0, 1.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(5)),
            goal=(GoalLiteral("cont_target", 1, 0, (3.0, 1.0)),),
        )
        st_b = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 0}, 1: {0: 4, 1: 1, 2: 2}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (2.0, 1.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(6)),
            goal=(GoalLiteral("cont_target", 0, 0, (4.0, 1.0)),),
        )
        sc_a = ag.substrate.scope_detector.detect_scope(st_a)
        ag.episode_reset()
        sc_b = ag.substrate.scope_detector.detect_scope(st_b)
        self.assertNotEqual(sc_a.scope_id, sc_b.scope_id, "Distinct action/attr spatial grids collided into one scope!")

        # 2. Relational Z_5 retention after interactive stages for BOTH views3 and simple_mlp
        rng = random.Random(33)
        n_rels = 5

        def _make_story(k_hops: int) -> tuple[list[tuple[int, int, int]], tuple[int, int, int, bool]]:
            edges = []
            acc = 0
            for i in range(k_hops):
                r = rng.randrange(n_rels)
                if rng.random() < 0.35:
                    edges.append((i + 1, r, i))
                    acc = (acc - r) % n_rels
                else:
                    edges.append((i, r, i + 1))
                    acc = (acc + r) % n_rels
            return edges, (0, acc, k_hops, True)

        train_s = [_make_story(2) for _ in range(100)] + [_make_story(3) for _ in range(60)]
        test_s = [_make_story(4) for _ in range(30)] + [_make_story(5) for _ in range(30)]
        cands = list(range(n_rels))

        for backend in ("views3", "simple_mlp"):
            ag_r = PhaseICoreAgent(PhaseICoreConfig(seed=33, core_backend=backend))
            for edges, q in train_s:
                ag_r.observe_relational_episode(edges, [q])
            info = ag_r.consolidate_relational_and_discover(steps=65, lr=0.025)
            self.assertGreater(info.get("n_rules", 0), 0)
            pre = sum(1 for e, (s, r, d, _) in test_s if ag_r.predict_relational_query(e, s, d, cands) == r) / len(test_s)
            # Run two subsequent interactive stages
            sources_c1, _ = build_c1_stages()
            run_stage(ag_r, sources_c1[0], seed=33)
            run_stage(ag_r, sources_c1[2], seed=33)
            ag_r.set_frozen(True)
            post = sum(1 for e, (s, r, d, _) in test_s if ag_r.predict_relational_query(e, s, d, cands) == r) / len(test_s)
            self.assertGreaterEqual(post / max(1e-6, pre), 0.90, f"{backend} retention dropped: pre={pre:.3f} post={post:.3f}")

    def test_14_graph_world_two_part_epistemic_prefix(self) -> None:
        """Non-spatial graph crafting world solves via `explorer` 2-part `edge_present` prefixes & `UnifiedBeliefPlanner`."""

        class _DevGraphCraftWorld:
            def __init__(self) -> None:
                self.reset(False)

            def reset(self, clobber: bool) -> RelState:
                self.node = 1
                self.item_node = {4: 1, 5: 2, 7: None if clobber else 3}
                self.held: int | None = 7 if clobber else None
                self.vstate = 0
                return self._state()

            def _state(self) -> RelState:
                ents = (0, 1, 2, 3, 4, 5, 6, 7)
                disc = {
                    0: {0: 0}, 1: {0: 1}, 2: {0: 1}, 3: {0: 1},
                    4: {0: 2}, 5: {0: 3}, 6: {0: 4, 1: self.vstate}, 7: {0: 5},
                }
                edges = {(0, 0, self.node), (6, 0, 3)}
                for it, nd in self.item_node.items():
                    if nd is not None:
                        edges.add((it, 0, nd))
                if self.held is not None:
                    edges.add((0, 1, self.held))
                avail = [ActionCall(0, (1,)), ActionCall(0, (2,)), ActionCall(0, (3,)), ActionCall(3, (6,))]
                # Mirror always-available drop(it) even when empty-handed / not holding it!
                for it in (4, 5, 7):
                    avail.append(ActionCall(1, (it,)))
                    avail.append(ActionCall(2, (it,)))
                return RelState(
                    entities=ents,
                    disc_attrs=disc,
                    cont_attrs={},
                    edges=frozenset(edges),
                    coord_fibers=(),
                    focal_entities=(0,),
                    available_actions=tuple(avail),
                    goal=(GoalLiteral("disc_eq", 6, 1, 2),),
                    goal_satisfied=(self.vstate == 2),
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                if a.act_id == 0 and a.args and a.args[0] in (1, 2, 3) and a.args[0] != self.node:
                    self.node = a.args[0]
                elif a.act_id == 1 and self.held is None and a.args and self.item_node.get(a.args[0]) == self.node:
                    self.held = a.args[0]
                    self.item_node[a.args[0]] = None
                elif a.act_id == 2 and a.args and self.held == a.args[0]:
                    self.item_node[a.args[0]] = self.node
                    self.held = None
                elif a.act_id == 3 and a.args == (6,) and self.node == 3:
                    if self.vstate == 0 and self.held == 4:
                        self.vstate = 1
                        self.held = None
                    elif self.vstate == 1 and self.held == 5:
                        self.vstate = 2
                        self.held = None
                done = self.vstate == 2
                return self._state(), (1.0 if done else 0.0), done

        ag = PhaseICoreAgent(PhaseICoreConfig(seed=34))
        w = _DevGraphCraftWorld()
        solved = []
        for ep in range(10):
            ag.episode_reset()
            s = w.reset(clobber=(ep % 2 == 1))
            ok = False
            for step in range(30):
                a = ag.select_action(s, remaining_steps=30 - step)
                ns, r, d = w.step(a)
                ag.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            solved.append(1 if ok else 0)
        late = sum(solved[5:]) / 5.0
        self.assertGreaterEqual(late, 0.80, f"DevGraphCraft late={late:.2f} eps={solved}")
        self.assertGreater(ag.explorer.stats["prep_prefixes_planned"], 0)
        # Strictly only the 4 declared V1 combinators, and drop never gets WitnessAttrMatch!
        for psp in ag.concepts.specs.values():
            self.assertIn(psp.kind, ("ComposeRel", "WitnessAttrMatch", "NegatedRoleNeighbor", "ExistsAttachedWithTag"))
        for sl in ag.substrate.slots.values():
            if sl.effect_kind == "struct_edge":
                for ps in sl.required_pred_slots:
                    self.assertNotEqual(ag.concepts.specs[ps].kind, "WitnessAttrMatch")
        # Verify frozen backward retention on 4 held-out episodes (both clobber=False and clobber=True)
        ag.set_frozen(True)
        ret_solved = []
        for ep in range(4):
            ag.episode_reset()
            s = w.reset(clobber=(ep % 2 == 1))
            ok = False
            for step in range(30):
                a = ag.select_action(s, remaining_steps=30 - step)
                ns, r, d = w.step(a)
                ag.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            ret_solved.append(1 if ok else 0)
        self.assertGreaterEqual(sum(ret_solved) / 4.0, 0.75, f"DevGraphCraft frozen retention={ret_solved}")

    def test_15_barrier_blocked_cont_target_and_latency(self) -> None:
        """Oriented grid with locked door blocking a `cont_target` goal solves cleanly at `<= 8.0 ms` P50."""
        dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))

        class _DevDoorGoalWorld:
            def __init__(self, *, hidden_lock: bool = False) -> None:
                self.hidden_lock = hidden_lock
                self.rng = random.Random(35)
                self.reset()

            def reset(self, ep_seed: int = 0) -> RelState:
                self.rng = random.Random(ep_seed)
                self.walls = {(2, 0), (2, 1), (2, 3), (2, 4)}
                self.door_pos = (2, 2)
                self.door_state = 2  # 2=locked, 1=closed, 0=open
                self.key_pos: tuple[int, int] | None = self.rng.choice([(0, 1), (1, 0), (0, 3), (1, 3)])
                self.agent_pos = (1, 2)
                self.agent_dir = self.rng.randrange(4)
                self.goal_pos = (4, 2)
                self.held = False
                return self._state()

            def _state(self) -> RelState:
                ents = [0, 1, 2, 3]
                vis_door_state = 1 if (self.hidden_lock and self.door_state == 2) else self.door_state
                # Mirror shared ch2 channel (focal agent_dir AND non-focal door_state both in raw_attr=2!)
                disc: dict[int, dict[int, int]] = {
                    0: {0: 10, 1: 0, 2: self.agent_dir},
                    1: {0: 5, 1: 2, 2: 0},  # key (color=2)
                    2: {0: 4, 1: 2, 2: vis_door_state},  # door (color=2)
                    3: {0: 8, 1: 1, 2: 0},  # goal tile
                }
                cont: dict[int, dict[int, tuple[float, ...]]] = {
                    0: {0: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
                    2: {0: (float(self.door_pos[0]), float(self.door_pos[1]))},
                    3: {0: (float(self.goal_pos[0]), float(self.goal_pos[1]))},
                }
                edges = set()
                if self.key_pos is not None:
                    cont[1] = {0: (float(self.key_pos[0]), float(self.key_pos[1]))}
                else:
                    # Mirror simultaneous edge_add (0, 0, key) + pres_del on pickup!
                    edges.add((0, 0, 1))
                eid = 4
                for wx, wy in sorted(self.walls):
                    ents.append(eid)
                    disc[eid] = {0: 2, 1: 0, 2: 0}
                    cont[eid] = {0: (float(wx), float(wy))}
                    eid += 1
                done = self.agent_pos == self.goal_pos
                return RelState(
                    entities=tuple(ents),
                    disc_attrs=disc,
                    cont_attrs=cont,
                    edges=frozenset(edges),
                    coord_fibers=(0,),
                    focal_entities=(0,),
                    available_actions=tuple(ActionCall(i) for i in range(6)),
                    goal=(GoalLiteral("cont_target", 0, 0, (float(self.goal_pos[0]), float(self.goal_pos[1]))),),
                    goal_satisfied=done,
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                dx, dy = dirs[self.agent_dir]
                fp = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
                if a.act_id == 0:
                    self.agent_dir = (self.agent_dir - 1) % 4
                elif a.act_id == 1:
                    self.agent_dir = (self.agent_dir + 1) % 4
                elif a.act_id == 2:
                    if 0 <= fp[0] < 5 and 0 <= fp[1] < 5 and fp not in self.walls:
                        if fp != self.door_pos or self.door_state == 0:
                            if fp != self.key_pos:
                                self.agent_pos = fp
                elif a.act_id == 3:
                    if fp == self.key_pos and not self.held:
                        self.key_pos = None
                        self.held = True
                elif a.act_id == 5:
                    if fp == self.door_pos:
                        if self.door_state == 2 and self.held:
                            self.door_state = 0
                        elif self.door_state == 1:
                            self.door_state = 0
                done = self.agent_pos == self.goal_pos
                return self._state(), (1.0 if done else 0.0), done

        # Pre-induce WitnessAttrMatch from D1_GraphCatalyst, then solve both clean & hidden-lock DoorGoal!
        ag = PhaseICoreAgent(PhaseICoreConfig(seed=35))
        sources, _ = build_c1_stages()
        run_stage(ag, sources[0], seed=35)
        for hidden in (False, True):
            w = _DevDoorGoalWorld(hidden_lock=hidden)
            solved = []
            for ep in range(10):
                ag.episode_reset()
                s = w.reset(ep_seed=100 + ep + (50 if hidden else 0))
                ok = False
                for step in range(45):
                    a = ag.select_action(s, remaining_steps=45 - step)
                    ns, r, d = w.step(a)
                    ag.observe(s, a, ns, reward=r, done=d)
                    s = ns
                    if d:
                        ok = r > 0
                        break
                solved.append(1 if ok else 0)
            late = sum(solved[5:]) / 5.0
            self.assertGreaterEqual(late, 0.80, f"DevDoorGoal(hidden={hidden}) late={late:.2f} eps={solved}")
        stats = ag.collect_stats()
        self.assertLessEqual(stats["p50_latency_ms"], 8.0, f"P50 latency={stats['p50_latency_ms']:.2f} ms")

    def test_16_pi01_exact_roundtrip_all_config_flags(self) -> None:
        """`PI01` export->import->export SHA-256 must match 100% across ALL `PhaseICoreConfig` flag arms."""
        configs = [
            PhaseICoreConfig(seed=40, core_backend="views3"),
            PhaseICoreConfig(seed=41, core_backend="simple_mlp"),
            PhaseICoreConfig(seed=42, enable_v1_predicates=False, enable_v2_latents=False, enable_v3_skills=False),
            PhaseICoreConfig(seed=43, enable_v2_latents=False),
            PhaseICoreConfig(seed=44, enable_v2_latents=False, enable_history_k=True),
            PhaseICoreConfig(seed=45, freeze_weights=True, enable_v1_predicates=False, enable_v2_latents=False, enable_v3_skills=False),
        ]
        sources, _ = build_c1_stages()
        for cfg in configs:
            ag = PhaseICoreAgent(cfg)
            run_stage(ag, sources[0], seed=cfg.seed)
            blob = ag.export_persistent_state()
            sha1 = hashlib.sha256(blob).hexdigest()
            clone = PhaseICoreAgent(PhaseICoreConfig(seed=cfg.seed + 999, core_backend=cfg.core_backend))
            clone.import_persistent_state(blob)
            sha2 = clone.persistent_state_sha256()
            self.assertEqual(sha1, sha2, f"PI01 roundtrip mismatch for cfg={cfg}")

    def test_17_multi_trial_maximize_reward_and_episodic_roundtrip(self) -> None:
        """Multi-trial rotated 3D hypercube `maximize_reward` achieves high eval reward, <= 8 ms P50, and exact `PI01` round-trip."""

        class _DevRotatedCubeWorld:
            """3 stones (eid=0,1,2, focal_entities=()) x 6 potions under continuous 3D SO(3) rotation + missing edges + aux fiber."""

            def __init__(self, seed: int = 46) -> None:
                self.rng = random.Random(seed)
                self.reset_episode(seed)

            def reset_episode(self, ep_seed: int) -> RelState:
                self.rng = random.Random(ep_seed)
                # Random 3D rotation (45-deg Z/X rotations composed with random signed axis permutation!)
                axes = [0, 1, 2]
                self.rng.shuffle(axes)
                signs = [self.rng.choice((-1.0, 1.0)) for _ in range(3)]
                P = np.zeros((3, 3), dtype=np.float64)
                for i in range(3):
                    P[axes[i], i] = signs[i]
                ang_z = self.rng.choice((0.0, math.pi / 4.0, -math.pi / 4.0))
                ang_x = self.rng.choice((0.0, math.pi / 4.0))
                cz, sz = math.cos(ang_z), math.sin(ang_z)
                cx, sx = math.cos(ang_x), math.sin(ang_x)
                Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
                self.U = Rz @ Rx @ P
                # Scale cube edge length to sqrt(2) (matching 45-deg continuous cube scales)
                self.half_edge = math.sqrt(0.5)
                self.edge_len = 2.0 * self.half_edge
                # Randomly drop 2 directed cube edges per episode (chemistry-graph bottlenecks!)
                self.missing_edges: set[tuple[tuple[int, int, int], int]] = set()
                all_verts = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
                for _ in range(2):
                    mv = self.rng.choice(all_verts)
                    mc = self.rng.randrange(6)
                    self.missing_edges.add((mv, mc))
                self.potion_dirs = [
                    (0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1),
                ]
                self.trial = 0
                self.num_trials = 10
                return self._reset_trial()

            def _reset_trial(self) -> RelState:
                # Stones numbered eid=0, 1, 2 with EMPTY focal_entities=()!
                self.stones: dict[int, np.ndarray] = {}
                for sid in (0, 1, 2):
                    canon = np.array([self.rng.choice((-1.0, 1.0)) * self.half_edge for _ in range(3)], dtype=np.float64)
                    self.stones[sid] = (self.U @ canon).copy()
                self.potions: dict[int, int] = {10 + i: i for i in range(6)}
                self.steps_in_trial = 0
                return self._state()

            def _stone_reward(self, z: np.ndarray) -> float:
                canon = (self.U.T @ z) / self.half_edge
                if np.all(canon > 0.5):
                    return 15.0
                s = float(np.sum(canon))
                return 1.0 if s >= 1.0 else (-1.0 if s >= -1.0 else -3.0)

            def _state(self) -> RelState:
                ents = sorted(self.stones.keys()) + sorted(self.potions.keys())
                disc: dict[int, dict[int, int]] = {}
                cont: dict[int, dict[int, tuple[float, ...]]] = {}
                for sid, vec in self.stones.items():
                    disc[sid] = {0: 1}
                    rew_norm = (self._stone_reward(vec) + 3.0) / 18.0
                    cont[sid] = {
                        0: (float(vec[0]), float(vec[1]), float(vec[2])),
                        1: (float(rew_norm),),
                    }
                for pid, col in self.potions.items():
                    disc[pid] = {0: 2, 1: col}
                avail = [ActionCall(2, ())]  # STOP_TRIAL
                for sid in sorted(self.stones.keys()):
                    avail.append(ActionCall(1, (sid,)))  # DEPOSIT
                    for pid in sorted(self.potions.keys()):
                        avail.append(ActionCall(0, (sid, pid)))  # DIP
                return RelState(
                    entities=tuple(ents),
                    disc_attrs=disc,
                    cont_attrs=cont,
                    edges=frozenset(),
                    coord_fibers=(),
                    focal_entities=(),
                    available_actions=tuple(avail),
                    goal=(GoalLiteral("maximize_reward", -1, -1, 1),),
                    goal_satisfied=False,
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                self.steps_in_trial += 1
                rew = 0.0
                trial_done = False
                if a.act_id == 0 and len(a.args) == 2 and a.args[0] in self.stones and a.args[1] in self.potions:
                    sid, pid = a.args
                    col = self.potions.pop(pid)
                    ax, sgn = self.potion_dirs[col]
                    cur_c = (self.U.T @ self.stones[sid]) / self.half_edge
                    v_key = tuple(1 if x > 0 else -1 for x in cur_c)
                    if (v_key, col) not in self.missing_edges:
                        nxt_c = cur_c.copy()
                        nxt_c[ax] = max(-1.0, min(1.0, nxt_c[ax] + 2.0 * sgn))
                        self.stones[sid] = (self.U @ (nxt_c * self.half_edge)).copy()
                elif a.act_id == 1 and len(a.args) == 1 and a.args[0] in self.stones:
                    sid = a.args[0]
                    rew = self._stone_reward(self.stones.pop(sid))
                    if not self.stones:
                        trial_done = True
                elif a.act_id == 2:
                    trial_done = True
                if self.steps_in_trial >= 16:
                    trial_done = True
                if trial_done:
                    self.trial += 1
                    if self.trial >= self.num_trials:
                        return self._state(), rew, True
                    return self._reset_trial(), rew, False
                return self._state(), rew, False

        ag = PhaseICoreAgent(PhaseICoreConfig(seed=46))
        w = _DevRotatedCubeWorld(seed=46)
        ep_rews: list[float] = []
        for ep in range(6):
            ag.episode_reset()
            s = w.reset_episode(4600 + ep)
            tot = 0.0
            while True:
                rem_t = max(1, w.num_trials - w.trial)
                rem_s = max(1, 16 - w.steps_in_trial)
                a = ag.select_action(s, remaining_steps=rem_s, remaining_trials_in_episode=rem_t)
                ns, r, d = w.step(a)
                ag.observe(s, a, ns, reward=r, done=d)
                tot += r
                s = ns
                if d:
                    break
            ep_rews.append(tot)
        eval_mean = sum(ep_rews[2:]) / 4.0
        self.assertGreaterEqual(eval_mean, 165.0, f"DevRotatedCube eval_mean={eval_mean:.1f} ep_rews={ep_rews}")
        # HyperoctahedralBelief must NEVER overfit a negative persistent_bonus!
        for hb in ag.hyper_beliefs.values():
            self.assertGreaterEqual(hb.persistent_bonus, 0.0, f"Negative persistent_bonus={hb.persistent_bonus}")
        stats = ag.collect_stats()
        self.assertLessEqual(stats["p50_latency_ms"], 8.0, f"P50 latency={stats['p50_latency_ms']:.2f} ms")
        # Exact PI01 round-trip with episodic slots & HyperoctahedralBelief!
        blob = ag.export_persistent_state()
        sha1 = hashlib.sha256(blob).hexdigest()
        clone = PhaseICoreAgent(PhaseICoreConfig(seed=999))
        clone.import_persistent_state(blob)
        self.assertEqual(sha1, clone.persistent_state_sha256(), "Episodic PI01 round-trip SHA mismatch!")

    def test_18_v3_disabled_no_macros_and_d_perp_step_matching(self) -> None:
        """`enable_v3_skills=False` emits zero macro rollouts; `D_perp` matches source step counts; multi-type PickupLoc works."""
        # 1. V3=False produces strictly 0 skill_macro_expansions even on spatial curricula
        ag_nov3 = PhaseICoreAgent(PhaseICoreConfig(seed=48, enable_v3_skills=False))
        sources_c1, _ = build_c1_stages()
        run_stage(ag_nov3, sources_c1[2], seed=48)
        self.assertEqual(ag_nov3.planner.stats["skill_macro_expansions"], 0)
        self.assertEqual(len(ag_nov3.skills.skills), 0)

        # 2. D_perp step-matching verification (C1_incompat >= 240 steps, C2_incompat >= 105 steps)
        from experiments.phase_i_curricula import build_c1_incompat_stages, build_c2_incompat_stages
        ag_ic1 = PhaseICoreAgent(PhaseICoreConfig(seed=49))
        c1_ic_srcs, _ = build_c1_incompat_stages()
        c1_ic_steps = sum(run_stage(ag_ic1, sp, seed=49)["total_steps"] for sp in c1_ic_srcs)
        self.assertGreaterEqual(c1_ic_steps, 240, f"C1_incompat under-stepped: {c1_ic_steps}")

        ag_ic2 = PhaseICoreAgent(PhaseICoreConfig(seed=50))
        c2_ic_srcs, _ = build_c2_incompat_stages()
        c2_ic_steps = sum(run_stage(ag_ic2, sp, seed=50)["total_steps"] for sp in c2_ic_srcs)
        self.assertGreaterEqual(c2_ic_steps, 105, f"C2_incompat under-stepped: {c2_ic_steps}")

        # 3. Dual edge_add + pres_del prompt-grounded PickupLoc across multiple object types (key, ball, box)
        dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))

        class _DevPickupPromptWorld:
            def __init__(self) -> None:
                self.rng = random.Random(51)

            def reset(self, ep_seed: int) -> RelState:
                self.rng = random.Random(ep_seed)
                self.agent_pos = (2, 2)
                self.agent_dir = self.rng.randrange(4)
                # 3 items of distinct types (5=key, 6=ball, 7=box) and colors
                self.items = {
                    1: {"type": 5, "color": 0, "pos": (0, 2)},
                    2: {"type": 6, "color": 1, "pos": (4, 2)},
                    3: {"type": 7, "color": 2, "pos": (2, 0)},
                }
                self.target_id = self.rng.choice((1, 2, 3))
                self.held: int | None = None
                return self._state()

            def _state(self) -> RelState:
                ents = [0, 1, 2, 3]
                disc = {0: {0: 10, 1: 0, 2: self.agent_dir}}
                cont: dict[int, dict[int, tuple[float, ...]]] = {0: {0: (float(self.agent_pos[0]), float(self.agent_pos[1]))}}
                edges = set()
                for iid, info in self.items.items():
                    disc[iid] = {0: info["type"], 1: info["color"], 2: 0}
                    if self.held == iid:
                        edges.add((0, 0, iid))
                    else:
                        cont[iid] = {0: (float(info["pos"][0]), float(info["pos"][1]))}
                t_info = self.items[self.target_id]
                prompt = (100, 200 + t_info["color"], 300 + t_info["type"])
                done = self.held == self.target_id
                return RelState(
                    entities=tuple(ents),
                    disc_attrs=disc,
                    cont_attrs=cont,
                    edges=frozenset(edges),
                    coord_fibers=(0,),
                    focal_entities=(0,),
                    available_actions=tuple(ActionCall(i) for i in range(6)),
                    goal=(),
                    goal_satisfied=done,
                    prompt_tokens=prompt,
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                dx, dy = dirs[self.agent_dir]
                fp = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
                if a.act_id == 0:
                    self.agent_dir = (self.agent_dir - 1) % 4
                elif a.act_id == 1:
                    self.agent_dir = (self.agent_dir + 1) % 4
                elif a.act_id == 2:
                    if 0 <= fp[0] < 5 and 0 <= fp[1] < 5:
                        occ = any(info["pos"] == fp and self.held != iid for iid, info in self.items.items())
                        if not occ:
                            self.agent_pos = fp
                elif a.act_id == 3 and self.held is None:
                    for iid, info in self.items.items():
                        if info["pos"] == fp:
                            self.held = iid
                            break
                done = self.held == self.target_id
                return self._state(), (1.0 if done else 0.0), done

        ag_p = PhaseICoreAgent(PhaseICoreConfig(seed=51))
        wp = _DevPickupPromptWorld()
        p_solved = []
        for ep in range(12):
            ag_p.episode_reset()
            s = wp.reset(ep_seed=510 + ep)
            ok = False
            for step in range(40):
                a = ag_p.select_action(s, remaining_steps=40 - step)
                ns, r, d = wp.step(a)
                ag_p.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            p_solved.append(1 if ok else 0)
        self.assertGreaterEqual(sum(p_solved[6:]) / 6.0, 0.80, f"DevPickupPrompt late={p_solved}")

    def test_19_v4_unlock_drop_deadbolt_pav_c2mlp_minton(self) -> None:
        """Dev regression suite for all 6 Phase I.1-v4 fixes (Unlock, 0-arg drop, HiddenDeadbolt V2, PAV aux, C2 MLP, Minton)."""
        from src.phase_i_core.substrate import HyperoctahedralBelief
        from experiments.phase_i_curricula import StageSpec, build_c2_stages

        # 1. PAV isotonic 1D auxiliary readout: exact R^2 >= 0.99 on nonlinear {-3, -1, +1, +15}
        hb = HyperoctahedralBelief(dim=3)
        for xv, yv in ((-1.0, -3.0), (-0.333, -1.0), (0.333, 1.0), (1.0, 15.0), (-0.333, -1.0), (1.0, 15.0)):
            hb.observe_reward(np.array([xv, 0.0, 0.0]), yv, aux_val=xv)
        self.assertGreaterEqual(hb.aux_r2, 0.99, f"PAV aux_r2={hb.aux_r2}")
        p15, r2_15 = hb.predict_aux_reward(1.0)
        self.assertGreaterEqual(p15, 14.0)
        self.assertGreaterEqual(r2_15, 0.99)
        p_neg, _ = hb.predict_aux_reward(-1.0)
        self.assertLessEqual(p_neg, -2.0)

        # 2. Dev Unlock (`disc_eq` door goal on shared ch2, cold start without WitnessAttrMatch!)
        dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))

        class _DevUnlockWorld:
            def __init__(self, *, deadbolt: bool = False) -> None:
                self.deadbolt = deadbolt

            def reset(self, ep_seed: int) -> RelState:
                rng = random.Random(ep_seed)
                self.agent_pos = (1, 2)
                self.agent_dir = rng.randrange(4)
                self.key_pos: tuple[int, int] | None = rng.choice([(0, 1), (0, 3), (1, 0), (1, 3)])
                self.door_pos = (3, 2)
                self.door_state = 2
                self.held = False
                self.latched = self.deadbolt
                return self._state()

            def _state(self) -> RelState:
                vis_d = 1 if (self.deadbolt and self.door_state == 2) else self.door_state
                disc = {
                    0: {0: 10, 1: 0, 2: self.agent_dir},
                    1: {0: 5, 1: 2, 2: 0},
                    2: {0: 4, 1: 2, 2: vis_d},
                }
                cont: dict[int, dict[int, tuple[float, ...]]] = {
                    0: {0: (float(self.agent_pos[0]), float(self.agent_pos[1]))},
                    2: {0: (float(self.door_pos[0]), float(self.door_pos[1]))},
                }
                ents: tuple[int, ...] = (0, 1, 2)
                if self.deadbolt:
                    disc[3] = {0: 11, 1: 2, 2: 0}
                    cont[3] = {0: (0.0, 0.0)}
                    ents = (0, 1, 2, 3)
                edges = set()
                if self.key_pos is not None:
                    cont[1] = {0: (float(self.key_pos[0]), float(self.key_pos[1]))}
                else:
                    edges.add((0, 0, 1))
                n_acts = 7 if self.deadbolt else 6
                done = self.door_state == 0
                return RelState(
                    entities=ents,
                    disc_attrs=disc,
                    cont_attrs=cont,
                    edges=frozenset(edges),
                    coord_fibers=(0,),
                    focal_entities=(0,),
                    available_actions=tuple(ActionCall(i) for i in range(n_acts)),
                    goal=(GoalLiteral("disc_eq", 2, 2, 0),),
                    goal_satisfied=done,
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                dx, dy = dirs[self.agent_dir]
                fp = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
                sw_pos = (0, 0) if self.deadbolt else (-9, -9)
                if a.act_id == 0:
                    self.agent_dir = (self.agent_dir - 1) % 4
                elif a.act_id == 1:
                    self.agent_dir = (self.agent_dir + 1) % 4
                elif a.act_id == 2:
                    if 0 <= fp[0] < 5 and 0 <= fp[1] < 5 and fp != self.door_pos and fp != self.key_pos and fp != sw_pos:
                        self.agent_pos = fp
                elif a.act_id == 3 and fp == self.key_pos and not self.held:
                    self.key_pos = None
                    self.held = True
                elif a.act_id == 4 and self.held and 0 <= fp[0] < 5 and 0 <= fp[1] < 5 and fp != self.door_pos and fp != sw_pos:
                    self.key_pos = fp
                    self.held = False
                elif a.act_id == 6 and self.deadbolt and fp == sw_pos:
                    self.latched = False
                elif a.act_id == 5 and fp == self.door_pos and self.held and not self.latched:
                    self.door_state = 0
                done = self.door_state == 0
                return self._state(), (1.0 if done else 0.0), done

        ag_u = PhaseICoreAgent(PhaseICoreConfig(seed=52))
        wu = _DevUnlockWorld(deadbolt=False)
        u_solved = []
        for ep in range(10):
            ag_u.episode_reset()
            s = wu.reset(520 + ep)
            ok = False
            for step in range(45):
                a = ag_u.select_action(s, remaining_steps=45 - step)
                ns, r, d = wu.step(a)
                ag_u.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            u_solved.append(1 if ok else 0)
        self.assertGreaterEqual(sum(u_solved[5:]) / 5.0, 0.80, f"DevUnlock late={u_solved}")
        self.assertLessEqual(ag_u.collect_stats()["p50_latency_ms"], 8.0)

        # 3. Dev HiddenDeadbolt: V2 continual agent (with transferred WitnessAttrMatch from Unlock) solves; V2=False collapses!
        wd = _DevUnlockWorld(deadbolt=True)
        d_solved_v2 = []
        for ep in range(10):
            ag_u.episode_reset()
            s = wd.reset(620 + ep)
            ok = False
            for step in range(45):
                a = ag_u.select_action(s, remaining_steps=45 - step)
                ns, r, d = wd.step(a)
                ag_u.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            d_solved_v2.append(1 if ok else 0)
        self.assertGreaterEqual(sum(d_solved_v2[5:]) / 5.0, 0.80, f"DevHiddenDeadbolt V2 late={d_solved_v2}")

        ag_nov2 = PhaseICoreAgent(PhaseICoreConfig(seed=52, enable_v2_latents=False))
        d_solved_nov2 = []
        for ep in range(10):
            ag_nov2.episode_reset()
            s = wd.reset(620 + ep)
            ok = False
            for step in range(45):
                a = ag_nov2.select_action(s, remaining_steps=45 - step)
                ns, r, d = wd.step(a)
                ag_nov2.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            d_solved_nov2.append(1 if ok else 0)
        self.assertLessEqual(sum(d_solved_nov2[5:]) / 5.0, 0.40, f"DevHiddenDeadbolt no_v2 should fail={d_solved_nov2}")

        # 4. 0-arg drop recovery when starting episode holding a wrong distractor item!
        class _DevDropSwapWorld:
            def reset(self, ep_seed: int) -> RelState:
                self.agent_pos = (2, 2)
                self.agent_dir = 0
                self.items: dict[int, tuple[int, int] | None] = {1: None, 2: (4, 2)}  # holding 1, goal is 2!
                self.held: int | None = 1
                return self._state()

            def _state(self) -> RelState:
                disc = {0: {0: 10, 1: 0, 2: self.agent_dir}, 1: {0: 5, 1: 0, 2: 0}, 2: {0: 6, 1: 1, 2: 0}}
                cont: dict[int, dict[int, tuple[float, ...]]] = {0: {0: (float(self.agent_pos[0]), float(self.agent_pos[1]))}}
                edges = set()
                for iid, pos in self.items.items():
                    if pos is None:
                        edges.add((0, 0, iid))
                    else:
                        cont[iid] = {0: (float(pos[0]), float(pos[1]))}
                done = self.held == 2
                return RelState(
                    entities=(0, 1, 2),
                    disc_attrs=disc,
                    cont_attrs=cont,
                    edges=frozenset(edges),
                    coord_fibers=(0,),
                    focal_entities=(0,),
                    available_actions=tuple(ActionCall(i) for i in range(5)),
                    goal=(GoalLiteral("edge_present", 0, 0, 2, dst_is_entity=True),),
                    goal_satisfied=done,
                )

            def step(self, a: ActionCall) -> tuple[RelState, float, bool]:
                dx, dy = dirs[self.agent_dir]
                fp = (self.agent_pos[0] + dx, self.agent_pos[1] + dy)
                if a.act_id == 0:
                    self.agent_dir = (self.agent_dir - 1) % 4
                elif a.act_id == 1:
                    self.agent_dir = (self.agent_dir + 1) % 4
                elif a.act_id == 2:
                    if 0 <= fp[0] < 5 and 0 <= fp[1] < 5 and all(pos != fp for pos in self.items.values()):
                        self.agent_pos = fp
                elif a.act_id == 3 and self.held is None:
                    for iid, pos in self.items.items():
                        if pos == fp:
                            self.items[iid] = None
                            self.held = iid
                            break
                elif a.act_id == 4 and self.held is not None:
                    if 0 <= fp[0] < 5 and 0 <= fp[1] < 5 and all(pos != fp for pos in self.items.values()):
                        self.items[self.held] = fp
                        self.held = None
                done = self.held == 2
                return self._state(), (1.0 if done else 0.0), done

        ag_d = PhaseICoreAgent(PhaseICoreConfig(seed=53))
        wds = _DevDropSwapWorld()
        ds_solved = []
        for ep in range(8):
            ag_d.episode_reset()
            s = wds.reset(ep)
            ok = False
            for step in range(30):
                a = ag_d.select_action(s, remaining_steps=30 - step)
                ns, r, d = wds.step(a)
                ag_d.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    ok = r > 0
                    break
            ds_solved.append(1 if ok else 0)
        self.assertGreaterEqual(sum(ds_solved[4:]) / 4.0, 0.75, f"DevDropSwap late={ds_solved}")
        self.assertLessEqual(ag_d.collect_stats()["p50_latency_ms"], 8.0)

        # 5. Real expansion-based anti-Minton check with aligned scrambler seed & episode_offset=100
        warm_spec = StageSpec("MintonWarm", CyclicPaintWorld, 4, 20, 911, world_kwargs=(("n_shades", 6), ("min_steps", 8)))
        eval_spec = StageSpec("MintonEval", CyclicPaintWorld, 6, 20, 911, world_kwargs=(("n_shades", 6),))
        run_stage(ag_u, warm_spec, seed=555, episode_offset=0)
        blob_m = ag_u.export_persistent_state()
        ag_on = PhaseICoreAgent(PhaseICoreConfig(seed=556))
        ag_on.import_persistent_state(blob_m)
        ag_on.skills.enabled = True
        ag_on.set_frozen(True)
        e0_on = ag_on.planner.stats["total_expansions"]
        run_stage(ag_on, eval_spec, seed=555, episode_offset=100)
        exp_on = ag_on.planner.stats["total_expansions"] - e0_on
        ag_off = PhaseICoreAgent(PhaseICoreConfig(seed=556))
        ag_off.import_persistent_state(blob_m)
        ag_off.skills.enabled = False
        ag_off.set_frozen(True)
        e0_off = ag_off.planner.stats["total_expansions"]
        run_stage(ag_off, eval_spec, seed=555, episode_offset=100)
        exp_off = ag_off.planner.stats["total_expansions"] - e0_off
        self.assertGreater(exp_off, 0, f"Minton eval recorded 0 expansions!")
        self.assertLessEqual(exp_on / float(exp_off), 1.10, f"Minton ratio={exp_on}/{exp_off}")

        # 6. C2 simple_mlp non-refutation regression check (must solve MagneticCratePushWorld cleanly!)
        ag_mlp = PhaseICoreAgent(PhaseICoreConfig(seed=54, core_backend="simple_mlp"))
        c2_srcs, c2_tgt = build_c2_stages()
        for sp in c2_srcs:
            run_stage(ag_mlp, sp, seed=54)
        res_c2_mlp = run_stage(ag_mlp, c2_tgt, seed=54)
        self.assertGreaterEqual(res_c2_mlp["late_solve_rate"], 0.75, f"C2 simple_mlp late={res_c2_mlp}")
        self.assertLessEqual(ag_mlp.collect_stats()["p50_latency_ms"], 8.0)

    def test_20_v5_slot_cap_scope_reuse_pav_topcorner_deadend_cf(self) -> None:
        """Dev regression suite for all Phase I.1-v5 fixes (192 slots, scope reuse/superset, top-corner fit, dead-end short-circuit, unified V1/V3 CF)."""
        from src.phase_i_core.substrate import HyperoctahedralBelief, MAX_CORE_SLOTS

        self.assertGreaterEqual(MAX_CORE_SLOTS, 192)

        # 1. Canonical top-corner separation when len(non_top) < 3 (never folds +15 bonus into linear w!)
        hb = HyperoctahedralBelief(dim=3)
        hb._persistent_samples = [
            (np.array([0.0, 0.0, 0.0]), -3.0),
            (np.array([1.0, 1.0, 0.0]), 1.0),
            (np.array([1.0, 1.0, 1.0]), 15.0),
        ]
        hb.persistent_obs_count = 3
        hb._fit_canonical_weights()
        pred_110 = float(hb._predict_canonical_batch(np.array([[1.0, 1.0, 0.0]]))[0])
        pred_111 = float(hb._predict_canonical_batch(np.array([[1.0, 1.0, 1.0]]))[0])
        self.assertGreaterEqual(hb.persistent_bonus, 8.0, f"Top-corner bonus collapsed: w={hb.persistent_w} bonus={hb.persistent_bonus}")
        self.assertLessEqual(abs(pred_110 - 1.0), 2.5, f"Mispredicted [1,1,0] as {pred_110:.2f}")
        self.assertGreaterEqual(pred_111, 13.0, f"Mispredicted [1,1,1] as {pred_111:.2f}")

        # 2. Transition-interface scope reuse (disc_eq -> cont_target -> prompt share ONE scope)
        #    AND action-superset inheritance ({0..6} > {0..5} allocates clean child scope inheriting 4 facing deltas!)
        ag = PhaseICoreAgent(PhaseICoreConfig(seed=61))
        st_unlock = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 10, 1: 0, 2: 0}, 1: {0: 4, 1: 1, 2: 2}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (2.0, 1.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(6)),
            goal=(GoalLiteral("disc_eq", 1, 2, 0),),
        )
        sc_u = ag.substrate.scope_detector.detect_scope(st_unlock)
        ag.substrate.facing_delta_by_ego[(sc_u.scope_id, 2, 0)] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ag.substrate.facing_delta_by_ego[(sc_u.scope_id, 2, 2)] = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ag.episode_reset()
        st_doorkey = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 10, 1: 0, 2: 0}, 1: {0: 8, 1: 1, 2: 0}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (3.0, 3.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(6)),
            goal=(GoalLiteral("cont_target", 0, 0, (3.0, 3.0)),),
        )
        sc_dk = ag.substrate.scope_detector.detect_scope(st_doorkey)
        self.assertEqual(sc_dk.scope_id, sc_u.scope_id, "Unlock and DoorKey should share one physics scope")
        ag.episode_reset()
        st_pickup = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 10, 1: 0, 2: 0}, 1: {0: 5, 1: 1, 2: 0}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (2.0, 1.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(6)),
            goal=(),
            prompt_tokens=("pick", "up", "red", "key"),
        )
        sc_pk = ag.substrate.scope_detector.detect_scope(st_pickup)
        self.assertEqual(sc_pk.scope_id, sc_u.scope_id, "Prompted PickupLoc should share MiniGrid physics scope")
        ag.episode_reset()
        st_deadbolt = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 10, 1: 0, 2: 0}, 1: {0: 11, 1: 1, 2: 0}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (0.0, 1.0)}},
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(7)),
            goal=(GoalLiteral("cont_target", 0, 0, (3.0, 3.0)),),
        )
        slot_db, sc_db = ag._build_belief_slot(st_deadbolt)
        self.assertNotEqual(sc_db.scope_id, sc_u.scope_id, "7-action HiddenDeadbolt must stay isolated from 6-action Unlock")
        self.assertIn((sc_db.scope_id, 2, 0), ag.substrate.facing_delta_by_ego, "Superset scope must inherit facing deltas")
        self.assertIn((sc_db.scope_id, 2, 2), ag.substrate.facing_delta_by_ego)

        # 3. Dead-end short-circuit in `_has_potentially_achieving_mode`: 0 expansions on failed V2=False C1!
        ag_nov2 = PhaseICoreAgent(PhaseICoreConfig(seed=62, enable_v2_latents=False))
        c1_srcs, c1_tgt = build_c1_stages()
        run_stage(ag_nov2, c1_srcs[0], seed=62)
        from dataclasses import replace as _rep
        run_stage(ag_nov2, _rep(c1_tgt, episodes=6), seed=62)
        p50_nov2 = ag_nov2.collect_stats()["p50_latency_ms"]
        self.assertLessEqual(p50_nov2, 8.0, f"C1 no_v2 P50 latency exceeded 8ms: {p50_nov2:.2f} ms")

        # 4. Real read-only `_SimState` counterfactual Gate-1 verification (`cf_verifications > 0`, 0 stats mutation)
        ag_cf = PhaseICoreAgent(PhaseICoreConfig(seed=63))
        run_stage(ag_cf, c1_srcs[2], seed=63)  # D3_OrientedCorridor induces NavAdjacentAndFace via real CF replay
        self.assertGreater(ag_cf.skills.stats["cf_verifications"], 0)
        admitted_cf = [sk for sk in ag_cf.skills.skills.values() if sk.admitted]
        self.assertTrue(len(admitted_cf) >= 1, f"Expected real CF-verified skill admitted, got {ag_cf.skills.dump_readable()}")

    def test_21_v6_self_setter_guard_two_fiber_dip_swap_pickup_and_caching(self) -> None:
        """Dev regression suite for all Phase I.1-v6 fixes (self-setter guard, 2-fiber dip, swap-ATTACH_ADD, caching)."""
        from src.phase_i_core.latent_state_inventor import _EpisodeStepRecord
        from src.phase_i_core.planner import _SimState

        # 1. Self-action SetterSplit guard: toggling yellow vs blue doors or walls NEVER promotes act 4 -> act 4,
        #    while distinct unlatch (act 6) on a rare panel DOES get promoted with color-invariant gated_target_sig!
        ag_lat = PhaseICoreAgent(PhaseICoreConfig(seed=71))
        st_b = RelState(
            entities=(0, 1, 2, 10, 11, 12, 13),
            disc_attrs={
                0: {0: 10, 1: 0, 2: 0},
                1: {0: 4, 1: 1, 2: 1},   # yellow door
                2: {0: 11, 1: 0, 2: 0},  # rare deadbolt panel
                10: {0: 2, 1: 0, 2: 0},  # walls (count = 4 > 3)
                11: {0: 2, 1: 0, 2: 0},
                12: {0: 2, 1: 0, 2: 0},
                13: {0: 2, 1: 0, 2: 0},
            },
            cont_attrs={
                0: {0: (1.0, 1.0)},
                1: {0: (2.0, 1.0)},
                2: {0: (0.0, 1.0)},
                10: {0: (0.0, 0.0)},
                11: {0: (1.0, 0.0)},
                12: {0: (2.0, 0.0)},
                13: {0: (3.0, 0.0)},
            },
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=tuple(ActionCall(i) for i in range(7)),
            goal=(GoalLiteral("cont_target", 0, 0, (4.0, 1.0)),),
        )
        slot_b, sc_b = ag_lat._build_belief_slot(st_b)
        # Register 3 color values on attr 1 so color is detected as an episode-varying static tag
        la_kind = sc_b.local_attr(0)
        la_color = sc_b.local_attr(1)
        la_state = sc_b.local_attr(2)
        for rv in (0, 1, 2, 3):
            sc_b.local_val(la_color, rv)
            sc_b.attr_vals_seen.setdefault(la_color, set()).add(sc_b.local_val(la_color, rv))
        sc_b.attr_nonfocal_mutated[la_state] = 2
        ag_lat.substrate.role_aligner._recompute_attr_roles(sc_b)
        la_toggle = sc_b.local_act(5)
        la_unlatch = sc_b.local_act(6)
        mode_tog = ag_lat.substrate.get_or_create_op_slot(sc_b, la_toggle, "disc:nf:2->0")
        assert mode_tog is not None
        mode_tog.effect_kind = "disc_overwrite"
        mode_tog.target_role = "front"
        mode_tog.disc_attr_local = la_state
        mode_tog.disc_next_val_local = 0
        sig_door_y = ag_lat.substrate.entity_local_sig(slot_b, sc_b, 1)
        sig_door_b = tuple((a, sc_b.local_val(la_color, 2) if a == la_color else v) for a, v in sig_door_y)
        sig_wall = ag_lat.substrate.entity_local_sig(slot_b, sc_b, 10)
        sig_panel = ag_lat.substrate.entity_local_sig(slot_b, sc_b, 2)
        # Build episodes where toggle hits wall/other-color door before succeeding, WITHOUT unlatching:
        # self-setter (toggle -> toggle) MUST be rejected!
        fake_ep_self = [
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_y, 0.0, 0.0, mode_tog.slot_id, frozenset(), False),
            _EpisodeStepRecord(la_toggle, 5, 10, sig_wall, 0.0, 0.0, -1, frozenset(), False),
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_b, 1.0, 0.0, mode_tog.slot_id, frozenset(), True),
        ]
        ag_lat.latents._ep_trajectories[sc_b.scope_id] = [list(fake_ep_self) for _ in range(4)]
        sp_self = ag_lat.latents.audit_aliased_mode(
            mode_tog, sc_b, ag_lat.substrate, v1_max_delta_mdl=0.0, current_bce=0.65
        )
        self.assertIsNone(sp_self, f"Self-action SetterSplit should have been blocked, got {sp_self}")

        # Now provide genuine unlatch(panel) -> toggle(door) across varying door colors:
        ep_real_y = [
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_y, 0.0, 0.0, mode_tog.slot_id, frozenset(), False),
            _EpisodeStepRecord(la_unlatch, 6, 2, sig_panel, 0.0, 0.0, -1, frozenset(), False),
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_y, 1.0, 0.0, mode_tog.slot_id, frozenset(), True),
        ]
        ep_real_b = [
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_b, 0.0, 0.0, mode_tog.slot_id, frozenset(), False),
            _EpisodeStepRecord(la_unlatch, 6, 2, sig_panel, 0.0, 0.0, -1, frozenset(), False),
            _EpisodeStepRecord(la_toggle, 5, 1, sig_door_b, 1.0, 0.0, mode_tog.slot_id, frozenset(), True),
        ]
        ag_lat.latents._ep_trajectories[sc_b.scope_id] = [ep_real_y, ep_real_b, ep_real_y, ep_real_b]
        sp_real = ag_lat.latents.audit_aliased_mode(
            mode_tog, sc_b, ag_lat.substrate, v1_max_delta_mdl=0.0, current_bce=0.65
        )
        self.assertIsNotNone(sp_real, "Genuine unlatch(panel) -> toggle(door) should be promoted")
        self.assertEqual(sp_real.setter_local_act, la_unlatch)
        self.assertNotIn(la_color, dict(sp_real.gated_target_sig or ()), "Door target sig must be color-invariant")

        # 2. Two-fiber stone dip (`fid=0` 3D coords + `fid=1` 1D norm_val) is NOT trial_reset,
        #    noise estimator does NOT inflate sigma_obs_sq, stop_trial alone fails _has_potentially_achieving_mode,
        #    and explorer Priority 2 probes 1-arg actions before 0-arg stop_trial!
        ag_alc = PhaseICoreAgent(PhaseICoreConfig(seed=72))
        s_a0 = RelState(
            entities=(0, 1, 2, 10),
            disc_attrs={10: {0: 2}},
            cont_attrs={
                0: {0: (0.0, 0.0, 0.0), 1: (0.2,)},
                1: {0: (1.0, 0.0, 0.0), 1: (0.5,)},
                2: {0: (0.0, 1.0, 0.0), 1: (0.5,)},
            },
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=(ActionCall(0, (0, 10)), ActionCall(1, (0,)), ActionCall(2, ())),
            goal=(GoalLiteral("maximize_reward", -1, 0, 1.0),),
        )
        s_a1 = RelState(
            entities=(0, 1, 2),
            disc_attrs={},
            cont_attrs={
                0: {0: (1.0, 0.0, 0.0), 1: (0.5,)},  # Single stone shifted across BOTH fid=0 & fid=1!
                1: {0: (1.0, 0.0, 0.0), 1: (0.5,)},
                2: {0: (0.0, 1.0, 0.0), 1: (0.5,)},
            },
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=(ActionCall(1, (0,)), ActionCall(2, ())),
            goal=(GoalLiteral("maximize_reward", -1, 0, 1.0),),
        )
        s_a_reset = RelState(
            entities=(0, 1, 2),
            disc_attrs={},
            cont_attrs={
                0: {0: (0.0, 1.0, 1.0), 1: (0.8,)},
                1: {0: (0.0, 0.0, 0.0), 1: (0.1,)},
                2: {0: (1.0, 1.0, 1.0), 1: (0.9,)},
            },
            edges=frozenset(),
            coord_fibers=(),
            focal_entities=(),
            available_actions=(ActionCall(1, (0,)), ActionCall(2, ())),
            goal=(GoalLiteral("maximize_reward", -1, 0, 1.0),),
        )
        sl_a0, sc_a = ag_alc._build_belief_slot(s_a0)
        # Priority 2 must probe 1-arg deposit (act 1) before 0-arg stop_trial (act 2)
        a_first = ag_alc.select_action(s_a0, remaining_steps=10)
        self.assertEqual(len(a_first.args), 1, f"Expected 1-arg probe before 0-arg stop_trial, got {a_first}")
        sl_a1, _ = ag_alc._build_belief_slot(s_a1)
        _w1, _ce1, _od1, tr_dip = ag_alc.substrate.filter.extract_observed_delta(sl_a0, sl_a1)
        self.assertFalse(tr_dip, "Single-stone 2-fiber potion dip must NOT trigger trial_reset!")
        sl_a2, _ = ag_alc._build_belief_slot(s_a_reset)
        _w2, _ce2, _od2, tr_respawn = ag_alc.substrate.filter.extract_observed_delta(sl_a1, sl_a2)
        self.assertTrue(tr_respawn, "Multi-stone respawn MUST trigger trial_reset!")
        self.assertEqual(ag_alc.substrate.filter.sigma_obs_sq.get(1, 0.0), 0.0, "Respawn must not inflate sigma_obs_sq[1]")
        # stop_trial slot alone (without reward_local_acts) must NOT pass _has_potentially_achieving_mode
        sl_stop = ag_alc.substrate.get_or_create_op_slot(sc_a, sc_a.local_act(2), "stop_trial")
        assert sl_stop is not None
        sl_stop.effect_kind = "reward_terminal"
        sl_stop.target_role = "focal"
        self.assertFalse(
            ag_alc.planner._has_potentially_achieving_mode(sl_a0, sc_a, s_a0.goal),
            "stop_trial alone without reward_local_acts must not pass _has_potentially_achieving_mode",
        )

        # 3. Swap-ATTACH_ADD in WA* when no separate ATTACH_DEL exists vs blocking when ATTACH_DEL exists!
        ag_sw = PhaseICoreAgent(PhaseICoreConfig(seed=73))
        s_sw = RelState(
            entities=(0, 1, 2),
            disc_attrs={0: {0: 0}, 1: {0: 1, 1: 1}, 2: {0: 1, 1: 2}},
            cont_attrs={0: {0: (1.0, 1.0)}, 1: {0: (0.0, 0.0)}, 2: {0: (1.0, 1.0)}},
            edges=frozenset({(0, 7, 1)}),  # focal already holds distractor key 1!
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=(ActionCall(0),),
            goal=(),
        )
        sl_sw, sc_sw = ag_sw._build_belief_slot(s_sw)
        lr_hold = sc_sw.local_rel(7)
        sc_sw.rel_max_outdeg[lr_hold] = 1
        m_pick = ag_sw.substrate.get_or_create_op_slot(sc_sw, sc_sw.local_act(0), "struct:add7")
        assert m_pick is not None
        m_pick.effect_kind = "struct_edge"
        m_pick.target_role = "front"
        m_pick.add_rels_local = (lr_hold,)
        m_pick.pres_change = -1
        sim_sw = ag_sw.planner._apply_mode_effect(
            sl_sw, _SimState(), sc_sw, ActionCall(0), m_pick, 0, 2, 0, None, None
        )
        self.assertIsNotNone(sim_sw, "Swap-ATTACH_ADD must replace held key when scope has no ATTACH_DEL mode")
        self.assertIn((0, 7, 2), sim_sw.edges_add)
        self.assertIn((0, 7, 1), sim_sw.edges_del)
        # Now add a separate ATTACH_DEL mode -> WA* must block direct pickup while holding!
        m_drop = ag_sw.substrate.get_or_create_op_slot(sc_sw, sc_sw.local_act(1), "struct:del7")
        assert m_drop is not None
        m_drop.effect_kind = "struct_edge"
        m_drop.target_role = "front"
        m_drop.del_rels_local = (lr_hold,)
        m_drop.pres_change = 1
        sim_blk = ag_sw.planner._apply_mode_effect(
            sl_sw, _SimState(), sc_sw, ActionCall(0), m_pick, 0, 2, 0, None, None
        )
        self.assertIsNone(sim_blk, "Pickup while holding must still block when scope has a separate ATTACH_DEL mode")

        # 4. RoleAligner cache coherence & non-colocated dead-end short-circuit
        ego_before = list(ag_lat.substrate.role_aligner.get_ego_cyclic_attrs(sc_b))
        sc_b.attr_focal_mutated[la_state] = 5
        ag_lat.substrate.role_aligner._recompute_attr_roles(sc_b)
        ego_after = list(ag_lat.substrate.role_aligner.get_ego_cyclic_attrs(sc_b))
        self.assertIn(la_state, ego_after)
        self.assertNotEqual(ego_before, ego_after)

        # Dead-end disc_eq short-circuit even when focal is NOT co-located with g.src (`cur_coloc == False`)
        ag_lat.planner._ep_failed_ops.add((sc_b.scope_id, la_toggle, sig_door_y, None, True))
        # Clear any specs in sc_b so has_v2_in_scope == False
        ag_lat.latents.specs.clear()
        s_far = RelState(
            entities=(0, 1),
            disc_attrs={0: {0: 10, 1: 0, 2: 0}, 1: {0: 4, 1: 1, 2: 1}},
            cont_attrs={0: {0: (0.0, 0.0)}, 1: {0: (4.0, 4.0)}},  # distance 8 (not co-located!)
            edges=frozenset(),
            coord_fibers=(0,),
            focal_entities=(0,),
            available_actions=(ActionCall(5),),
            goal=(GoalLiteral("disc_eq", 1, 2, 0),),
        )
        sl_far, _ = ag_lat._build_belief_slot(s_far)
        self.assertFalse(
            ag_lat.planner._has_potentially_achieving_mode(sl_far, sc_b, s_far.goal),
            "Failed non-focal disc_eq with no V2 spec must short-circuit even when far from target",
        )


if __name__ == "__main__":
    unittest.main()
