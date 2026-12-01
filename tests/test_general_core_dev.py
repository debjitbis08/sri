"""Comprehensive unit & integration verification of `src/general_core/` on Dev-D1 & Dev-D2.

Tests every architectural requirement from `docs/phase-h-general-core-reset.md` BEFORE the
Phase H.1a Freeze Gate:
  1. 2-literal FOIL-myopia specialization (`holds(?focal, ?tool) ^ eq_col(?tool, ?door)`)
     + SNLP causal-link threat promotion (`reach key < pickup < reach door < unlock`)
     + 1-slot tool clobbering (`drop wrong key < pickup right key`) on Dev-D1.
  2. Cut-Set Guard Escalation (Case A) when a locked door blocks a navigation wavefront,
     plus CPU speedup vs. `naive_relstate_astar`.
  3. CG SCC orientation coupling `(coord, dir)` vs. `position_only_wavefront_no_cegar`
     and CEGAR refinement on co-mutating floor switch in Dev-D2a.
  4. Orthogonal 2x2 Scope x Epistemic Status + Cross-Episode Scope Splitting +
     EC^2 probing on Dev-D2b (`VectorShiftEpisodicWorld`).
  5. Open-World Null Hypothesis `h_0` + Unrealizability Recovery Ladder:
     Stage R1 (3-hop expansion), Stage R2 (Pasula stochastic fallback), Stage R3 (`UNTRUSTED`).
  6. CrossSituationalGoalGrounder unary & RelMod pivot span binding from delayed terminal reward.
  7. Raw-Boundary Alien-ID Scrambling (`RelStateScrambler`): exact `0.000` delta.
  8. `< 5 MiB` persistent serialization excluding `EPISODIC` working memory & bit-exact roundtrip.
  9. Adapter static AST/LOC audit check (`audit_adapter_file`).
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from experiments.phase_h_dev_worlds import (
    LockSwitchWorld,
    VectorShiftEpisodicWorld,
    VectorShiftGridWorld,
    VectorShiftPromptWorld,
)
from src.general_core import (
    ActionCall,
    CoreConfig,
    EpistemicStatus,
    GeneralCoreAgent,
    RelState,
    RelStateScrambler,
    audit_adapter_file,
    compute_core_sha256,
)


def _teach_lockswitch_basics(agent: GeneralCoreAgent) -> None:
    """Provide minimal transition experience on Dev-D1 (including negative counterexamples)."""
    env = LockSwitchWorld(seed=1, start_holding_wrong_key=False)
    s = env.reset()
    script = [
        ActionCall(1, (7,)),  # remote pickup red key from n0 -> blocked (learns co-location)
        ActionCall(3, (9,)),  # remote unlock door from n0 -> blocked (learns co-location)
        ActionCall(0, (2,)),  # n0 -> n1
        ActionCall(0, (3,)),  # n1 -> n2
        ActionCall(0, (4,)),  # n2 -> n3
        ActionCall(0, (5,)),  # blocked by locked door
        ActionCall(3, (9,)),  # unlock holding nothing -> blocked
        ActionCall(0, (3,)),  # n3 -> n2
        ActionCall(0, (2,)),  # n2 -> n1
        ActionCall(0, (1,)),  # n1 -> n0
        ActionCall(1, (8,)),  # pickup blue key (wrong color)
        ActionCall(0, (2,)),  # n0 -> n1
        ActionCall(1, (7,)),  # pickup red key while holding blue -> blocked (1-slot)
        ActionCall(0, (3,)),  # n1 -> n2
        ActionCall(0, (4,)),  # n2 -> n3
        ActionCall(3, (9,)),  # unlock red door while holding BLUE key -> blocked (FOIL myopia)
        ActionCall(2, (8,)),  # drop blue key
        ActionCall(0, (3,)),  # n3 -> n2
        ActionCall(0, (2,)),  # n2 -> n1
        ActionCall(1, (7,)),  # pickup red key (hands empty)
        ActionCall(3, (9,)),  # remote unlock from n1 while holding red key -> blocked
        ActionCall(0, (3,)),  # n1 -> n2
        ActionCall(0, (4,)),  # n2 -> n3
        ActionCall(3, (9,)),  # unlock red door holding red key -> SUCCESS
    ]
    for a in script:
        ns, r, d = env.step(a)
        agent.observe(s, a, ns, reward=r, done=d)
        s = ns

    agent.episode_reset()
    env2 = LockSwitchWorld(seed=2, goal_unlock_door=False, goal_reach_n5=True)
    s = env2.reset()
    script2 = [
        ActionCall(0, (2,)),
        ActionCall(1, (7,)),
        ActionCall(0, (3,)),
        ActionCall(0, (4,)),
        ActionCall(3, (9,)),
        ActionCall(0, (5,)),
        ActionCall(0, (6,)),
        ActionCall(2, (7,)),
    ]
    for a in script2:
        ns, r, d = env2.step(a)
        agent.observe(s, a, ns, reward=r, done=d)
        s = ns


def _teach_grid_basics(agent: GeneralCoreAgent, *, with_door_and_key: bool = False, floor_switch_pos: tuple[int, int] | None = None) -> None:
    env = VectorShiftGridWorld(
        size=5,
        with_door_and_key=False,
        floor_switch_pos=floor_switch_pos,
        goal_pos=(3, 1),
    )
    teach_acts = [
        ActionCall(2), ActionCall(2), ActionCall(2),
        ActionCall(1), ActionCall(2), ActionCall(2), ActionCall(2),
        ActionCall(1), ActionCall(2), ActionCall(2), ActionCall(2),
        ActionCall(1), ActionCall(2), ActionCall(2), ActionCall(2),
        ActionCall(1),
        ActionCall(0), ActionCall(0), ActionCall(0), ActionCall(0),
    ]
    for _ in range(2):
        s = env.reset()
        for a in teach_acts:
            ns, r, d = env.step(a)
            agent.observe(s, a, ns, reward=r, done=d)
            s = ns

    if with_door_and_key:
        # Teach pickup(key) + blocked door + toggle(door) + walk through open door
        for _ in range(2):
            env_dk = VectorShiftGridWorld(size=5, with_door_and_key=True, goal_pos=(3, 3))
            s = env_dk.reset()
            seq = [
                ActionCall(1), ActionCall(2), ActionCall(0),  # at (1,2) facing E toward locked door (2,2)
                ActionCall(2),  # blocked by locked door!
                ActionCall(4),  # toggle without key -> blocked!
                ActionCall(1),  # face S toward key (1,3)
                ActionCall(2),  # blocked by key!
                ActionCall(3),  # pickup key!
                ActionCall(4),  # toggle while facing S (away from door) -> blocked (learns facing dir!)
                ActionCall(0),  # face E toward door (2,2)
                ActionCall(4),  # toggle WITH key facing E -> opens door!
                ActionCall(2),  # walk through open door to (2,2)!
                ActionCall(2),  # walk to (3,2)!
            ]
            for a in seq:
                ns, r, d = env_dk.step(a)
                agent.observe(s, a, ns, reward=r, done=d)
                s = ns


class TestGeneralCoreDev(unittest.TestCase):
    def test_dev_d1_foil_myopia_snlp_threat_and_clobbering(self) -> None:
        agent = GeneralCoreAgent(CoreConfig(seed=42))
        _teach_lockswitch_basics(agent)

        unlock_cells = list(agent.inducer.cells[LockSwitchWorld.ACT_UNLOCK].values())
        self.assertTrue(unlock_cells)
        uc = unlock_cells[0]
        self.assertEqual(uc.status, EpistemicStatus.COMMITTED)
        self.assertIsNotNone(uc.committed)
        assert uc.committed is not None
        kinds = {lit.kind for lit in uc.committed.precond}
        self.assertTrue("disc_same" in kinds or "disc_eq" in kinds)
        self.assertTrue(
            any(lit.kind == "edge" and lit.args[1] == LockSwitchWorld.REL_HOLDS for lit in uc.committed.precond)
        )

        # Solve LockSwitch from scratch (reach key_red < pickup < reach door < unlock)
        agent.episode_reset()
        env = LockSwitchWorld(seed=10, start_holding_wrong_key=False, goal_unlock_door=True)
        s = env.reset()
        plan = agent.planner.plan(s)
        self.assertIsNotNone(plan)
        assert plan is not None
        done = False
        for act in plan:
            s, _r, done = env.step(act)
        self.assertTrue(done)
        self.assertGreaterEqual(agent.planner.stats["snlp_threats_resolved"], 1)

        # Start holding WRONG key -> SNLP must drop wrong key BEFORE picking up red key!
        agent.episode_reset()
        env_clobber = LockSwitchWorld(seed=11, start_holding_wrong_key=True, goal_unlock_door=True)
        s2 = env_clobber.reset()
        plan2 = agent.planner.plan(s2)
        self.assertIsNotNone(plan2)
        assert plan2 is not None
        done2 = False
        for act in plan2:
            s2, _r, done2 = env_clobber.step(act)
        self.assertTrue(done2)

    def test_dev_d2a_cg_orientation_coupling_and_cegar(self) -> None:
        agent = GeneralCoreAgent(CoreConfig(seed=7))
        _teach_grid_basics(agent, floor_switch_pos=(2, 1))

        # CG orientation coupling on 2D navigation requiring turns + moves
        env_eval = VectorShiftGridWorld(size=5, with_door_and_key=False, floor_switch_pos=None, goal_pos=(3, 3))
        s0 = env_eval.reset()
        plan = agent.planner.plan(s0)
        self.assertIsNotNone(plan)
        assert plan is not None
        done = False
        for a in plan:
            s0, _r, done = env_eval.step(a)
        self.assertTrue(done)
        self.assertEqual(agent.planner.stats["soundness_violations"], 0)

        # Position-only ablation without dir in V_M fails orientation-gated nav
        agent_ab = GeneralCoreAgent(CoreConfig(seed=7, position_only_wavefront_no_cegar=True))
        agent_ab.import_persistent_state(agent.export_persistent_state())
        s_ab = env_eval.reset()
        plan_ab = agent_ab.planner.plan(s_ab)
        reached_ab = False
        if plan_ab:
            for a in plan_ab:
                s_ab, _r, reached_ab = env_eval.step(a)
        self.assertFalse(reached_ab)

        # CEGAR refinement when stepping onto floor_switch_pos co-mutates switch.state
        env_sw = VectorShiftGridWorld(size=5, with_door_and_key=False, floor_switch_pos=(2, 1), goal_pos=(3, 1))
        s_sw = env_sw.reset()
        plan_sw = agent.planner.plan(s_sw)
        self.assertIsNotNone(plan_sw)
        assert plan_sw is not None
        done_sw = False
        for a in plan_sw:
            s_sw, _r, done_sw = env_sw.step(a)
        self.assertTrue(done_sw)

    def test_dev_d2a_cutset_escalation_and_cpu_speedup(self) -> None:
        agent = GeneralCoreAgent(CoreConfig(seed=8))
        _teach_grid_basics(agent, with_door_and_key=True)

        # Locked door blocks direct navigation to (5, 5) on a larger 7x7 grid (size generalization!)
        # -> Case A Cut-Set Escalation to SNLP!
        env_dk = VectorShiftGridWorld(size=7, with_door_and_key=True, goal_pos=(5, 5))
        s0 = env_dk.reset()

        t0 = time.perf_counter()
        plan = agent.planner.plan(s0)
        dt_snlp = time.perf_counter() - t0
        self.assertIsNotNone(plan, "SNLP + Cut-Set Escalation failed on locked door grid")
        assert plan is not None
        done = False
        for a in plan:
            s0, _r, done = env_dk.step(a)
        self.assertTrue(done, f"Cut-Set Escalation plan failed to reach (5,5): {plan}")
        self.assertGreaterEqual(agent.planner.stats["cutset_escalations"], 1)

        # Compare CPU time vs naive_relstate_astar on the exact same frozen rules!
        agent_astar = GeneralCoreAgent(CoreConfig(seed=8, naive_relstate_astar=True))
        agent_astar.import_persistent_state(agent.export_persistent_state())
        s_as = env_dk.reset()
        t1 = time.perf_counter()
        _plan_as = agent_astar.planner.plan(s_as)
        dt_astar = time.perf_counter() - t1
        # SNLP + Wavefront must be dramatically faster than primitive RelState A*!
        self.assertGreater(dt_astar / max(1e-6, dt_snlp), 5.0, f"Expected >=5x speedup: SNLP={dt_snlp:.4f}s vs A*={dt_astar:.4f}s")

    def test_dev_d2b_scope_splitting_and_ec2_probing(self) -> None:
        agent = GeneralCoreAgent(CoreConfig(seed=13))
        env = VectorShiftEpisodicWorld(seed=100)

        env.reset_episode()
        for trial in range(4):
            s = env.reset_trial()
            for _ in range(8):
                a = agent.select_action(s, remaining_steps=8, remaining_trials_in_episode=4 - trial)
                ns, r, d = env.step(a)
                agent.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    break

        total_ep_rewards: list[float] = []
        for _ep in range(5):
            agent.episode_reset()
            self.assertEqual(len(agent.inducer.episodic_bindings), 0)
            env.reset_episode()
            ep_rew = 0.0
            for trial in range(5):
                s = env.reset_trial()
                for step in range(10):
                    a = agent.select_action(
                        s, remaining_steps=10 - step, remaining_trials_in_episode=5 - trial
                    )
                    ns, r, d = env.step(a)
                    agent.observe(s, a, ns, reward=r, done=d)
                    ep_rew += r
                    s = ns
                    if d:
                        break
            total_ep_rewards.append(ep_rew)

        self.assertGreaterEqual(agent.inducer.stats["scope_splits"], 1)
        self.assertIn(VectorShiftEpisodicWorld.ACT_SHIFT, agent.inducer.episodic_schemas)
        self.assertGreater(sum(total_ep_rewards[-3:]) / 3.0, 35.0)

        blob = agent.export_persistent_state()
        self.assertLess(len(blob), 100_000)
        reloaded = GeneralCoreAgent(CoreConfig(seed=13))
        reloaded.import_persistent_state(blob)
        self.assertIn(VectorShiftEpisodicWorld.ACT_SHIFT, reloaded.inducer.episodic_schemas)
        self.assertEqual(len(reloaded.inducer.episodic_bindings), 0)

    def test_unrealizability_h0_r1_r2_r3_recovery(self) -> None:
        # Stage R1: 3-hop witness chain unrealizable under default max_hops=2
        agent_r1 = GeneralCoreAgent(CoreConfig(seed=5, default_max_hops=2, enable_null_recovery=True))
        for trial in range(12):
            active = 1 if trial % 2 == 0 else 0
            s0 = RelState(
                entities=(0, 1, 2, 3),
                disc_attrs={0: {1: 0}, 1: {}, 2: {}, 3: {0: active}},
                cont_attrs={},
                edges=frozenset({(0, 0, 1), (1, 0, 2), (2, 0, 3)}),
                focal_entities=(0,),
                available_actions=(ActionCall(0, ()),),
            )
            s1 = RelState(
                entities=(0, 1, 2, 3),
                disc_attrs={0: {1: 1 if active else 0}, 1: {}, 2: {}, 3: {0: active}},
                cont_attrs={},
                edges=frozenset({(0, 0, 1), (1, 0, 2), (2, 0, 3)}),
                focal_entities=(0,),
                available_actions=(ActionCall(0, ()),),
            )
            agent_r1.observe(s0, ActionCall(0, ()), s1, reward=0.0, done=False)

        self.assertGreaterEqual(agent_r1.inducer.stats["r1_expansions"], 1)
        cell_r1 = agent_r1.inducer.cells[0][0]
        self.assertEqual(cell_r1.status, EpistemicStatus.COMMITTED)
        self.assertIsNotNone(cell_r1.committed)
        assert cell_r1.committed is not None
        self.assertEqual(cell_r1.committed.n_neg, 0)

        # Stage R2 & R3: noisy negative-reward trap -> Pasula fallback + UNTRUSTED quarantine
        agent_r3 = GeneralCoreAgent(CoreConfig(seed=6, enable_null_recovery=True))
        for i in range(10):
            succeeded = i in (0, 4)
            s0 = RelState(
                entities=(0,),
                disc_attrs={0: {0: 0}},
                cont_attrs={},
                edges=frozenset(),
                focal_entities=(0,),
                available_actions=(ActionCall(0, ()),),
            )
            s1 = RelState(
                entities=(0,),
                disc_attrs={0: {0: 1 if succeeded else 0}},
                cont_attrs={},
                edges=frozenset(),
                focal_entities=(0,),
                available_actions=(ActionCall(0, ()),),
            )
            agent_r3.observe(s0, ActionCall(0, ()), s1, reward=-1.0, done=False)

        cell_r3 = agent_r3.inducer.cells[0][0]
        self.assertGreaterEqual(agent_r3.inducer.stats["r2_stochastic_fallbacks"], 1)
        self.assertGreaterEqual(agent_r3.inducer.stats["r3_quarantines"], 1)
        self.assertTrue(cell_r3.untrusted)

    def test_dev_d2c_cross_situational_prompt_grounder_unary_and_relmod(self) -> None:
        agent = GeneralCoreAgent(CoreConfig(seed=19))
        env = VectorShiftPromptWorld(seed=19)

        unary_hits = 0
        for ep in range(30):
            agent.episode_reset()
            s = env.reset(relational=False)
            for step in range(25):
                a = agent.select_action(s, remaining_steps=25 - step)
                ns, r, d = env.step(a)
                agent.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 20:
                        unary_hits += 1
                    break
        self.assertGreaterEqual(unary_hits, 8)

        rel_hits = 0
        for ep in range(12):
            agent.episode_reset()
            s = env.reset(relational=True)
            for step in range(25):
                a = agent.select_action(s, remaining_steps=25 - step)
                ns, r, d = env.step(a)
                agent.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 6:
                        rel_hits += 1
                    break
        self.assertGreaterEqual(rel_hits, 5)

    def test_alien_id_scrambling_zero_delta_and_roundtrip(self) -> None:
        def _run_trial(scramble: bool) -> tuple[float, int, str]:
            agent = GeneralCoreAgent(CoreConfig(seed=31))
            scrambler = RelStateScrambler(seed=999, scramble_coords=True) if scramble else None
            env = VectorShiftGridWorld(size=5, with_door_and_key=False, goal_pos=(3, 3))
            total_r = 0.0
            total_steps = 0
            for _ep in range(4):
                agent.episode_reset()
                raw_s = env.reset()
                for step in range(30):
                    s = scrambler.scramble_state(raw_s) if scrambler else raw_s
                    act = agent.select_action(s, remaining_steps=30 - step)
                    raw_act = scrambler.unscramble_action(act) if scrambler else act
                    raw_ns, r, d = env.step(raw_act)
                    ns = scrambler.scramble_state(raw_ns) if scrambler else raw_ns
                    agent.observe(s, act, ns, reward=r, done=d)
                    total_r += r
                    total_steps += 1
                    raw_s = raw_ns
                    if d:
                        break
            sha = agent.persistent_state_sha256()
            blob = agent.export_persistent_state()
            clone = GeneralCoreAgent(CoreConfig(seed=31))
            clone.import_persistent_state(blob)
            self.assertEqual(clone.persistent_state_sha256(), sha)
            return total_r, total_steps, sha

        r_raw, steps_raw, _ = _run_trial(scramble=False)
        r_scr, steps_scr, _ = _run_trial(scramble=True)
        self.assertEqual(abs(r_raw - r_scr), 0.0)
        self.assertEqual(steps_raw, steps_scr)

    def test_dev_online_unscripted_lockswitch_no_repeat_probe_loop(self) -> None:
        """Purely online unscripted exploration on Dev-D1 (zero scripted teaching):
        verifies zero stuck-in-place repeat probe loops and online rule acquisition + solving."""
        agent = GeneralCoreAgent(CoreConfig(seed=55))
        solved_late = 0
        for ep in range(10):
            agent.episode_reset()
            env = LockSwitchWorld(seed=200 + ep, start_holding_wrong_key=False, goal_unlock_door=True)
            s = env.reset()
            for step in range(35):
                a = agent.select_action(s, remaining_steps=35 - step)
                ns, r, d = env.step(a)
                agent.observe(s, a, ns, reward=r, done=d)
                s = ns
                if d:
                    if ep >= 5:
                        solved_late += 1
                    break
        self.assertGreaterEqual(solved_late, 4, f"Expected >=4/5 late solves on unscripted Dev-D1, got {solved_late}/5")

    def test_dev_global_reset_action_bounded_vars(self) -> None:
        """A global scene-reset action mutating 15 entities simultaneously must stay O(1)
        and never create an unbounded 15-variable lifted rule cell."""
        agent = GeneralCoreAgent(CoreConfig(seed=56))
        s0 = RelState(
            entities=tuple(range(15)),
            disc_attrs={i: {0: i % 3} for i in range(15)},
            cont_attrs={i: {0: (float(i), 0.0)} for i in range(15)},
            edges=frozenset(),
            available_actions=(ActionCall(9, ()),),
        )
        s1 = RelState(
            entities=tuple(range(15)),
            disc_attrs={i: {0: (i + 1) % 3} for i in range(15)},
            cont_attrs={i: {0: (float(i) + 1.0, 1.0)} for i in range(15)},
            edges=frozenset(),
            available_actions=(ActionCall(9, ()),),
        )
        t0 = time.perf_counter()
        for _ in range(10):
            agent.observe(s0, ActionCall(9, ()), s1, reward=0.0, done=False)
        self.assertLess(time.perf_counter() - t0, 0.2)
        self.assertNotIn(9, agent.inducer.cells)

    def test_core_sha256_and_adapter_audit_utility(self) -> None:
        info = compute_core_sha256()
        self.assertGreaterEqual(info["file_count"], 7)
        self.assertEqual(len(info["core_sha256"]), 64)

        with tempfile.TemporaryDirectory() as td:
            clean = Path(td) / "clean_adapter.py"
            clean.write_text("def step(x):\n    return x + 1\n", encoding="utf-8")
            self.assertTrue(audit_adapter_file(clean)["passed"])

            dirty = Path(td) / "dirty_adapter.py"
            dirty.write_text(
                "from minigrid.core.constants import OBJECT_TO_IDX\nwhile True:\n    break\n",
                encoding="utf-8",
            )
            res_dirty = audit_adapter_file(dirty)
            self.assertFalse(res_dirty["passed"])
            self.assertGreaterEqual(len(res_dirty["violations"]), 2)


if __name__ == "__main__":
    unittest.main()
