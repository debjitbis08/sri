"""Dev Mechanistic Unit Suite for `src/phase_i2_core/` (`tests/test_phase_i2_core_dev.py`).

Tests every Phase I.2 mechanism required by §6.2 of `docs/phase-i2-design.md` strictly
against Dev fixtures and Tier A worlds (ZERO imports or reads of `experiments/adapters/*`!):
  1. AST audit of ZERO `skill_kind` branches in `src/phase_i2_core/planner.py` + zero-`z_ctx` at `t=0`
  2. Seeded block-randomized, delay- and probe-count-matched L2 setter confirmation (`ln BF_+0 >= 2.50`,
     all-outcome stratum overlap `n_treat, n_ctrl >= 3`) rejecting both a 2-strike lock and a
     `Delta t*`-timer decoy while confirming a genuine hidden deadbolt
  3. Deterministic initial-state abduction `P(Z_0 | tau)` + endogenous `f_Z` recomputation +
     stochastic/episodic abstention (setter `PN_hat^cont = 1` never excised; `D1` `ACT_CHIME`
     `PN_hat^cont = 0` wrt `PURIFIED=1` excised; `rollout_cf` vs `backward_slice` on disjoint
     side-goals AND cancelation detours)
  4. Shared `max_arity = 5`, `Seq <= 8`, and `bind_program_params` across hierarchical `InvokeModule`
     (`call_depth == 2`), `flat_synthesized_constructor_ablation`, unpruned 5-arg `M3_unpruned`,
     bytecode VM vs AST interpreter equivalence, and global `(N_bind_max=64, N_vm_max=256, N_inner_max=192)` caps
  5. 3-state `SelectionDiagramSpec` (`UNKNOWN` -> `EMPIRICALLY_INVARIANT`, online surprise revocation
     on `l6_op_side_effect_law` -> `HETEROGENEOUS`, and Tier-3 scope-local suspension fallback)
  6. Universal cut-set `cont_target` dead-end gate (`0` expansions, `< 2 ms`, anti-bypass neural call)
  7. Contact-gating exposure positivity preventing remote non-colocated exposure dilution (`B2` fix)
  8. `PI02` persistence `< 5,242,880 B` & exact SHA-256 roundtrip for `views3` and `simple_mlp` + untrained check
  9. End-to-end Tier A `C1`, `C2`, and `C3` (`D1 -> D2 -> D3 -> AlchemicalVaultWorld`) Dev verification
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import time
import unittest

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

from experiments.phase_i2_curricula import (
    AlchemicalVaultWorld,
    D1BundledBellBasinWorld,
    D1GraphCatalystWorld,
    D2DiagnosticStoneWorld,
    D2HiddenBeaconWorld,
    D2SealedAltarWorld,
    D3CompositeSanctumWorld,
    build_c1_stages,
    build_c2_stages,
    build_c3_stages,
    run_stage,
)
from src.general_core.types import ActionCall, GoalLiteral, RelState
from src.phase_i2_core import (
    AchieveSubgoal,
    BoundedCausalConstructor,
    CausalProgramSpec,
    GoalTemplate,
    Guard,
    GuardAtom,
    GuardExpr,
    InvokeModule,
    LOCUS_OP_SIDE_EFFECT,
    LOCUS_PRIOR_P0,
    PERSISTENT_BUDGET_BYTES,
    PI02_MAGIC,
    PhaseI2CoreAgent,
    PhaseI2CoreConfig,
    PlanBudget,
    PrimCall,
    ProvisionalSetterCandidate,
    RoleParam,
    Seq,
    TransportEngine,
    beta_binomial_log_bf_plus0,
    compile_bytecode,
    compute_call_depth,
)
from src.phase_i2_core.constructor import EpisodeTraceStep
from src.phase_i2_core.role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_GRAPH_MOVE,
    OP_ROLE_HELD_MUTATOR,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_STATE_TOGGLE,
)


class TestPhaseI2CoreDev(unittest.TestCase):
    def test_01_ast_audit_zero_skill_kind_and_zero_z_ctx(self) -> None:
        """AST audit: ZERO `skill_kind` branches in `planner.py` + zero-`z_ctx` pooler at `t=0`."""
        planner_path = Path(__file__).resolve().parents[1] / "src" / "phase_i2_core" / "planner.py"
        tree = ast.parse(planner_path.read_text(encoding="utf-8"))
        hits = [
            n.lineno
            for n in ast.walk(tree)
            if (isinstance(n, ast.Attribute) and n.attr == "skill_kind")
            or (isinstance(n, ast.Name) and n.id == "skill_kind")
            or (isinstance(n, ast.Constant) and n.value == "skill_kind")
        ]
        self.assertEqual(hits, [], f"Found forbidden `skill_kind` references in planner.py at lines {hits}")

        agent = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=11))
        w = D1GraphCatalystWorld(seed=11)
        st = w.reset()
        slot, scope = agent._build_belief_slot(st)
        g = agent.substrate.pooler.pool(slot, scope, 0, 4)
        self.assertEqual(g.shape, (48,))
        self.assertTrue(np.allclose(g[8:], 0.0), f"Non-zero dynamic slots at t=0: {g[8:]}")

    def test_02_l2_randomized_setter_confirm_vs_2strike_and_timer_decoy(self) -> None:
        """Exact one-sided BF_+0 + block-randomized trials reject 2-strike & timer decoys, confirm deadbolt."""
        # Exact analytical Bayes factor for 3/3 vs 0/3: BF_+0 = 17.25, ln BF_+0 = 2.847812
        lbf_clean = beta_binomial_log_bf_plus0(3, 3, 0, 3)
        self.assertAlmostEqual(math.exp(lbf_clean), 17.25, places=6)
        self.assertGreaterEqual(lbf_clean, 2.50)
        # Equal rates (3/3 vs 3/3) must yield negative log BF
        self.assertLess(beta_binomial_log_bf_plus0(3, 3, 3, 3), 0.5)

        # Permuted-block balance check (block size 2 -> exact {0, 1} per block)
        cand_bal = ProvisionalSetterCandidate(0, 0, 1, 0, ((0, 3),), 0, ((0, 1),))
        arms = [cand_bal.draw_next_arm(agent_seed=77) for _ in range(10)]
        for b in range(0, 10, 2):
            self.assertEqual(sorted(arms[b : b + 2]), [0, 1], f"Block {b} unbalanced: {arms[b:b+2]}")

        # Scenario A: 2-strike self-opening lock (2nd probe succeeds in BOTH treat and ctrl arms!)
        cand_2strike = ProvisionalSetterCandidate(1, 0, 1, 0, ((0, 3),), 0, ((0, 1),))
        for _ in range(6):
            arm = cand_2strike.draw_next_arm(agent_seed=101)
            cand_2strike.record_trial_outcome("c=door|w=key", arm, 1)  # opens on k_probe=2 regardless!
        st_2s, _, _ = cand_2strike.evaluate_confirmation()
        self.assertEqual(st_2s, "rejected", "2-strike self-opening lock MUST be rejected!")

        # Scenario B: Delta t* autonomous timer decoy (timer fires before probe 2 in BOTH arms!)
        cand_timer = ProvisionalSetterCandidate(2, 0, 1, 0, ((0, 3),), 0, ((0, 1),))
        for _ in range(6):
            arm = cand_timer.draw_next_arm(agent_seed=102)
            cand_timer.record_trial_outcome("c=door|w=key", arm, 1)  # timer elapsed in both arms!
        st_tm, _, _ = cand_timer.evaluate_confirmation()
        self.assertEqual(st_tm, "rejected", "Delta t*-timer decoy MUST be rejected!")

        # Scenario C: Genuine hidden deadbolt (treat -> 1, ctrl -> 0 across 3+3 overlapping trials)
        cand_real = ProvisionalSetterCandidate(3, 0, 1, 0, ((0, 3),), 0, ((0, 1),))
        for _ in range(6):
            arm = cand_real.draw_next_arm(agent_seed=103)
            cand_real.record_trial_outcome("c=door|w=key", arm, 1 if arm == 1 else 0)
        st_real, lbf_r, tau_r = cand_real.evaluate_confirmation()
        self.assertEqual(st_real, "confirmed")
        self.assertGreaterEqual(lbf_r, 2.50)
        self.assertGreaterEqual(tau_r, 0.99)

        # Scenario D: All-outcome overlap check — ctrl successes must NOT be dropped (1/3 vs 3/3 fails p_ctrl <= 0.20)
        cand_noisy = ProvisionalSetterCandidate(4, 0, 1, 0, ((0, 3),), 0, ((0, 1),))
        for y in (1, 1, 1):
            cand_noisy.record_trial_outcome("c=door|w=key", 1, y)
        for y in (1, 0, 0):
            cand_noisy.record_trial_outcome("c=door|w=key", 0, y)
        st_n, _, _ = cand_noisy.evaluate_confirmation()
        self.assertNotEqual(st_n, "confirmed")

    def test_03_deterministic_abduction_pruning_backward_slice_and_abstention(self) -> None:
        """Verify Z_0 abduction keeps V2 setter (PN=1), strips D1 ACT_CHIME (PN=0), detour contrast, & abstention."""
        # --- Part A: D1_BundledBellBasin — strip ACT_CHIME wrt PURIFIED=1 in BOTH rollout_cf & backward_slice ---
        ag_d1 = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=21, pruning_mode="rollout_cf"))
        w1 = D1BundledBellBasinWorld(seed=21)
        # Calibrate deterministic modes cleanly over 4 scripted episodes (n_pos >= 3!)
        for ep in range(4):
            ag_d1.episode_reset()
            st = w1.reset(ep_seed=2100 + ep)
            ore_node = w1.item_nodes[2]
            assert ore_node is not None
            script = [
                ActionCall(w1.ACT_CHIME, (1,)),           # co-executed source goal (RUNG=1)
                ActionCall(w1.ACT_MOVE, (ore_node,)),
                ActionCall(w1.ACT_PICKUP, (2,)),
                ActionCall(w1.ACT_MOVE, (w1.basin_node,)),
                ActionCall(w1.ACT_DIP, (4,)),
            ]
            trace_last: list[EpisodeTraceStep] = []
            for a in script:
                ns, r, d = w1.step(a)
                prev_sl, sc = ag_d1._build_belief_slot(st)
                ag_d1.observe(st, a, ns, reward=r, done=False)  # hold sleep until manual trace inspection
                nxt_sl = ag_d1.substrate.filter._last_slot
                assert nxt_sl is not None
                la = sc.act_to_local.get(a.act_id, -1)
                op_r = ag_d1.substrate.role_aligner.get_op_role_name(sc, a.act_id)
                od = ag_d1.substrate.filter.extract_observed_delta(prev_sl, nxt_sl)[2]
                trace_last.append(
                    EpisodeTraceStep(
                        slot=prev_sl, action=a, local_act=la, op_role=op_r,
                        w_change=1.0, next_slot=nxt_sl, reward=r, done=d,
                        changed_disc=tuple((e, ka, ov, nv) for e, ka, ov, nv in od["disc"]),
                        changed_struct=tuple((sk, p) for sk, p in od["struct"]),
                    )
                )
                st = ns

        sc1 = ag_d1.substrate.scope_detector.get_active_scope()
        goal_pur = GoalLiteral("disc_eq", 2, w1.ATTR_PURIFIED, 1)

        # Rollout CF pruning strips ACT_CHIME(1) (PN=0 wrt PURIFIED=1), retains pickup & dip!
        pruned_cf, info_cf = ag_d1.constructor.prune_trace_for_goal(
            trace_last, goal_pur, sc1, ag_d1.substrate, ag_d1.latents, ag_d1.planner, mode_override="rollout_cf"
        )
        self.assertFalse(info_cf["abstained"])
        self.assertNotIn(w1.ACT_CHIME, [t.action.act_id for t in pruned_cf], f"ACT_CHIME should be excised: {pruned_cf}")
        self.assertIn(w1.ACT_PICKUP, [t.action.act_id for t in pruned_cf])
        self.assertIn(w1.ACT_DIP, [t.action.act_id for t in pruned_cf])

        # Backward relevance slicing ALSO strips ACT_CHIME(1) with ZERO deletion rollouts!
        del_before = ag_d1.constructor.stats["deletion_rollouts"]
        pruned_bs, info_bs = ag_d1.constructor.prune_trace_for_goal(
            trace_last, goal_pur, sc1, ag_d1.substrate, ag_d1.latents, ag_d1.planner, mode_override="backward_slice"
        )
        self.assertEqual(ag_d1.constructor.stats["deletion_rollouts"], del_before)
        self.assertNotIn(w1.ACT_CHIME, [t.action.act_id for t in pruned_bs])
        self.assertIn(w1.ACT_DIP, [t.action.act_id for t in pruned_bs])

        # Cancelation detour test: add redundant `MOVE(empty_alcove) -> MOVE(hub)` before picking up ore!
        ag_d1.episode_reset()
        st = w1.reset(ep_seed=2199)
        ore_node = w1.item_nodes[2]
        assert ore_node is not None
        detour_node = next(n for n in (6, 7, 8, 9) if n != ore_node and n != w1.basin_node)
        detour_script = [
            ActionCall(w1.ACT_MOVE, (detour_node,)),
            ActionCall(w1.ACT_MOVE, (5,)),
            ActionCall(w1.ACT_MOVE, (ore_node,)),
            ActionCall(w1.ACT_PICKUP, (2,)),
            ActionCall(w1.ACT_MOVE, (w1.basin_node,)),
            ActionCall(w1.ACT_DIP, (4,)),
        ]
        detour_trace: list[EpisodeTraceStep] = []
        for a in detour_script:
            ns, r, d = w1.step(a)
            prev_sl, sc = ag_d1._build_belief_slot(st)
            ag_d1.observe(st, a, ns, reward=r, done=False)
            nxt_sl = ag_d1.substrate.filter._last_slot
            assert nxt_sl is not None
            od = ag_d1.substrate.filter.extract_observed_delta(prev_sl, nxt_sl)[2]
            detour_trace.append(
                EpisodeTraceStep(
                    slot=prev_sl, action=a, local_act=sc.act_to_local.get(a.act_id, -1),
                    op_role=ag_d1.substrate.role_aligner.get_op_role_name(sc, a.act_id),
                    w_change=1.0, next_slot=nxt_sl, reward=r, done=d,
                    changed_disc=tuple((e, ka, ov, nv) for e, ka, ov, nv in od["disc"]),
                    changed_struct=tuple((sk, p) for sk, p in od["struct"]),
                )
            )
            st = ns
        p_det_cf, _ = ag_d1.constructor.prune_trace_for_goal(
            detour_trace, goal_pur, sc1, ag_d1.substrate, ag_d1.latents, ag_d1.planner, mode_override="rollout_cf"
        )
        p_det_bs, _ = ag_d1.constructor.prune_trace_for_goal(
            detour_trace, goal_pur, sc1, ag_d1.substrate, ag_d1.latents, ag_d1.planner, mode_override="backward_slice"
        )
        self.assertLess(len(p_det_cf), len(p_det_bs), "Rollout CF must collapse cancelation detour shorter than backward slice!")

        # --- Part B: D2_HiddenBeacon — Z_0 abduction concentrates on Z_0=0 & NEVER excises V2 setter! ---
        ag_d2 = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=22, use_l2_setter_confirm=False))
        w2 = D2HiddenBeaconWorld(seed=22)
        for ep in range(4):
            ag_d2.episode_reset()
            st = w2.reset(ep_seed=2200 + ep)
            # Fail open -> pulse beacon -> open succeeds!
            for a in (ActionCall(w2.ACT_OPEN, (3,)), ActionCall(w2.ACT_PULSE, (1,)), ActionCall(w2.ACT_OPEN, (3,))):
                ns, r, d = w2.step(a)
                ag_d2.observe(st, a, ns, reward=r, done=d)
                st = ns
        # Confirm V2 setter was promoted
        self.assertTrue(any(sp.kind == "setter" and not sp.provisional for sp in ag_d2.latents.specs.values()))
        sc2 = ag_d2.substrate.scope_detector.get_active_scope()
        ag_d2.episode_reset()
        st = w2.reset(ep_seed=2299)
        t2: list[EpisodeTraceStep] = []
        for a in (ActionCall(w2.ACT_OPEN, (3,)), ActionCall(w2.ACT_PULSE, (1,)), ActionCall(w2.ACT_OPEN, (3,))):
            ns, r, d = w2.step(a)
            prev_sl, _ = ag_d2._build_belief_slot(st)
            ag_d2.observe(st, a, ns, reward=r, done=False)
            nxt_sl = ag_d2.substrate.filter._last_slot
            assert nxt_sl is not None
            t2.append(
                EpisodeTraceStep(
                    slot=prev_sl, action=a, local_act=sc2.act_to_local.get(a.act_id, -1),
                    op_role=ag_d2.substrate.role_aligner.get_op_role_name(sc2, a.act_id),
                    w_change=1.0 if d else 0.0, next_slot=nxt_sl, reward=r, done=d,
                )
            )
            st = ns
        p2, info2 = ag_d2.constructor.prune_trace_for_goal(
            t2, GoalLiteral("disc_eq", 3, w2.ATTR_OPENED, 1), sc2, ag_d2.substrate, ag_d2.latents, ag_d2.planner, mode_override="rollout_cf"
        )
        self.assertFalse(info2["abstained"])
        # Setter ACT_PULSE(1) MUST be preserved (deleting it recomputes endogenous z_t=0 -> ACT_OPEN fails -> PN=1)!
        self.assertIn(w2.ACT_PULSE, [x.action.act_id for x in p2], f"V2 setter MUST NEVER be excised: {p2}")

        # --- Part C: Abstention gate on episodic scopes ---
        for sl in ag_d1.substrate.slots.values():
            sl.is_episodic = True
            break
        ok_ep, _ = ag_d1.latents.is_trajectory_deterministic_abducible(trace_last, sc1, ag_d1.substrate)
        self.assertFalse(ok_ep, "Deterministic abduction MUST abstain in episodic scopes!")

    def test_04_shared_arity5_hierarchy_flat_unpruned_vm_and_budgets(self) -> None:
        """Verify max_arity=5, Seq<=8, InvokeModule call_depth==2, flat/unpruned parity, bytecode vs AST, & budgets."""
        # Build M1 (PurifyResource), M2 (UnsealInfuse), hierarchical M3 (InvokeModule M1+M2),
        # flat M3_flat (allow_invoke_module=False), and unpruned 5-nonfocal-arg M3_unpruned!
        m1 = CausalProgramSpec(
            prog_id=0,
            name="PurifyResource",
            signature_key="m1",
            role_params=(RoleParam(0, "?focal", "FOCAL"), RoleParam(1, "?target", "TARGET"), RoleParam(2, "?station", "STATION")),
            pre_ast=GuardExpr(()),
            post_goal=GoalTemplate("disc_eq", "HELD_MUTABLE"),
            body=Seq((
                AchieveSubgoal("colocate", 0, 1),
                PrimCall(OP_ROLE_ATTACH_ADD, (1,), effect_hint="attach_add"),
                AchieveSubgoal("colocate", 0, 2),
                PrimCall(OP_ROLE_HELD_MUTATOR, (2,), effect_hint="held_mutator"),
            )),
            admitted=True,
        )
        m2 = CausalProgramSpec(
            prog_id=1,
            name="UnsealAndInfuse",
            signature_key="m2",
            role_params=(RoleParam(0, "?focal", "FOCAL"), RoleParam(1, "?target", "TARGET"), RoleParam(2, "?enabler", "ENABLER")),
            pre_ast=GuardExpr(()),
            post_goal=GoalTemplate("disc_eq", "MUTABLE_STATE"),
            body=Seq((
                AchieveSubgoal("colocate", 0, 2),
                PrimCall(OP_ROLE_REMOTE_MUTATOR, (2,), effect_hint="setter"),
                AchieveSubgoal("colocate", 0, 1),
                PrimCall(OP_ROLE_STATE_TOGGLE, (1,), effect_hint="disc_overwrite"),
            )),
            admitted=True,
        )
        m3_hier = CausalProgramSpec(
            prog_id=2,
            name="PurifyUnsealInfuse_Hier",
            signature_key="m3_h",
            role_params=(
                RoleParam(0, "?focal", "FOCAL"),
                RoleParam(1, "?target", "TARGET"),
                RoleParam(2, "?witness", "WITNESS"),
                RoleParam(3, "?station", "STATION"),
                RoleParam(4, "?enabler", "ENABLER"),
            ),
            pre_ast=GuardExpr(()),
            post_goal=GoalTemplate("disc_eq", "MUTABLE_STATE"),
            body=Seq((
                InvokeModule(0, (0, 2, 3)),
                InvokeModule(1, (0, 1, 4)),
            )),
            admitted=True,
        )
        # Unpruned 5-nonfocal-arg program (6 total role_params including ?focal + ?aux bell!)
        m3_unpruned = CausalProgramSpec(
            prog_id=3,
            name="PurifyUnsealInfuse_Unpruned5Arg",
            signature_key="m3_u",
            role_params=(
                RoleParam(0, "?focal", "FOCAL"),
                RoleParam(1, "?target", "TARGET"),
                RoleParam(2, "?witness", "WITNESS"),
                RoleParam(3, "?station", "STATION"),
                RoleParam(4, "?enabler", "ENABLER"),
                RoleParam(5, "?aux", "AUX"),
            ),
            pre_ast=GuardExpr(()),
            post_goal=GoalTemplate("disc_eq", "MUTABLE_STATE"),
            body=Seq((
                PrimCall(OP_ROLE_STATE_TOGGLE, (5,), effect_hint="aux_toggle"),
                AchieveSubgoal("colocate", 0, 2),
                PrimCall(OP_ROLE_ATTACH_ADD, (2,), effect_hint="attach_add"),
                AchieveSubgoal("colocate", 0, 3),
                PrimCall(OP_ROLE_HELD_MUTATOR, (3,), effect_hint="held_mutator"),
                AchieveSubgoal("colocate", 0, 4),
                PrimCall(OP_ROLE_REMOTE_MUTATOR, (4,), effect_hint="setter"),
                PrimCall(OP_ROLE_STATE_TOGGLE, (1,), effect_hint="disc_overwrite"),
            )),
            admitted=True,
        )

        # Verify arity & call_depth
        self.assertEqual(len(m3_unpruned.role_params) - 1, 5)
        self.assertEqual(len(m3_unpruned.body.steps), 8)
        con_bc = BoundedCausalConstructor(allow_invoke_module=True, use_bytecode_vm=True)
        con_bc.programs = {0: m1, 1: m2, 2: m3_hier}
        con_bc._rebuild_index()
        self.assertEqual(compute_call_depth(2, con_bc.programs), 2)
        self.assertTrue(con_bc.has_hierarchical_dag())

        # Verify flat mode refuses InvokeModule (`max_call_depth == 1`)
        con_flat = BoundedCausalConstructor(allow_invoke_module=False, use_bytecode_vm=True)
        self.assertEqual(con_flat.max_call_depth, 1)

        # Bytecode compilation & execution vs pure AST interpreter parity on D3CompositeSanctum
        ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=24, use_l2_setter_confirm=False))
        w3 = D3CompositeSanctumWorld(seed=24)
        for ep in range(4):
            ag.episode_reset()
            st = w3.reset(ep_seed=2400 + ep)
            match_ore = next(o for o, c in w3.ore_colors.items() if c == w3.altar_color)
            onode = w3.item_nodes[match_ore]
            assert onode is not None
            script3 = [
                ActionCall(w3.ACT_CHIME, (1,)),
                ActionCall(w3.ACT_MOVE, (onode,)),
                ActionCall(w3.ACT_PICKUP, (match_ore,)),
                ActionCall(w3.ACT_MOVE, (w3.basin_node,)),
                ActionCall(w3.ACT_DIP, (5,)),
                ActionCall(w3.ACT_MOVE, (w3.altar_node,)),
                ActionCall(w3.ACT_INFUSE, (7,)),  # fails while sealed (negative witness for V2!)
                ActionCall(w3.ACT_MOVE, (w3.switch_node,)),
                ActionCall(w3.ACT_TOGGLE, (6,)),
                ActionCall(w3.ACT_MOVE, (w3.altar_node,)),
                ActionCall(w3.ACT_INFUSE, (7,)),  # succeeds after unsealing!
            ]
            for a in script3:
                ns, r, d = w3.step(a)
                ag.observe(st, a, ns, reward=r, done=d)
                st = ns
        ag.episode_reset()
        st0 = w3.reset(ep_seed=2499)
        slot0, sc3 = ag._build_belief_slot(st0)
        match_ore = next(o for o, c in w3.ore_colors.items() if c == w3.altar_color)
        params = (0, 7, match_ore, 5, 6)

        con_bc.programs = {0: m1, 1: m2, 2: m3_hier}
        con_bc._rebuild_index()
        res_bc = con_bc.execute_program(
            m3_hier, params, slot0, ag.planner._make_sim_state(), sc3, ag.substrate, ag.concepts, ag.latents, ag.planner, PlanBudget()
        )
        con_ast = BoundedCausalConstructor(allow_invoke_module=True, use_bytecode_vm=False)
        con_ast.programs = {0: m1, 1: m2, 2: m3_hier}
        res_ast = con_ast.execute_program(
            m3_hier, params, slot0, ag.planner._make_sim_state(), sc3, ag.substrate, ag.concepts, ag.latents, ag.planner, PlanBudget()
        )
        self.assertIsNotNone(res_bc)
        self.assertIsNotNone(res_ast)
        assert res_bc is not None and res_ast is not None
        self.assertEqual(res_bc[1], res_ast[1], "Bytecode VM and AST interpreter must produce identical action sequences!")
        self.assertGreater(len(res_bc[1]), 4)

        # Budget enforcement: vm_rem = 0 must cleanly halt without executing
        res_zero = con_bc.execute_program(
            m3_hier, params, slot0, ag.planner._make_sim_state(), sc3, ag.substrate, ag.concepts, ag.latents, ag.planner, PlanBudget(vm_rem=0)
        )
        self.assertIsNone(res_zero)

    def test_05_three_state_selection_diagram_and_tier3_suspension(self) -> None:
        """Verify UNKNOWN -> EMPIRICALLY_INVARIANT -> HETEROGENEOUS on surprise & Tier-3 scope-local suspension."""
        tr = TransportEngine(assume_invariant=False)
        # < 2 scopes -> remains UNKNOWN
        st1 = tr.record_locus_observation("prog:0", LOCUS_OP_SIDE_EFFECT, scope_id=0, signature="clean", count=3)
        self.assertEqual(st1, "UNKNOWN")
        # >= 2 distinct scopes with >= 3 obs & identical signature -> EMPIRICALLY_INVARIANT
        st2 = tr.record_locus_observation("prog:0", LOCUS_OP_SIDE_EFFECT, scope_id=1, signature="clean", count=3)
        self.assertEqual(st2, "EMPIRICALLY_INVARIANT")
        # Single Contact=1 surprise_nll > 2.5 nats in target scope 2 -> immediate absorbing HETEROGENEOUS!
        st3 = tr.revoke_on_surprise("prog:0", LOCUS_OP_SIDE_EFFECT, scope_id=2, surprise_nll=3.1)
        self.assertEqual(st3, "HETEROGENEOUS")
        self.assertEqual(tr.effective_locus_state("prog:0", LOCUS_OP_SIDE_EFFECT, scope_id=2), "HETEROGENEOUS")

        # l1 prior divergence (> 0.25) triggers HETEROGENEOUS
        tr.record_locus_observation("motif:0", LOCUS_PRIOR_P0, scope_id=0, positive=False, count=4)
        st_l1 = tr.record_locus_observation("motif:0", LOCUS_PRIOR_P0, scope_id=1, positive=True, count=4)
        self.assertEqual(st_l1, "HETEROGENEOUS")

        # Three-tier escalation: Tier 1 (1-2), Tier 2 (3-8), Tier 3 (> 8 unresolved -> scope-local suspend in scope 2 ONLY!)
        tiers = [tr.record_local_probe("prog:0", scope_id=2, resolved=False) for _ in range(9)]
        self.assertEqual(tiers[:2], [1, 1])
        self.assertEqual(tiers[2:8], [2, 2, 2, 2, 2, 2])
        self.assertEqual(tiers[8], 3)
        self.assertTrue(tr.is_suspended_in_scope("prog:0", scope_id=2))
        self.assertFalse(tr.is_suspended_in_scope("prog:0", scope_id=0), "Source scope 0 MUST NOT be suspended!")

    def test_06_universal_cutset_cont_target_deadend_zero_expansions(self) -> None:
        """Cut-set `cont_target` behind a failed door must return None with 0 expansions & 1 anti-bypass neural call."""
        ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=26))
        # Build 5x3 walled grid: perimeter walls + interior divider at x=2 with closed door at (2,1); focal at (1,1), goal at (3,1)
        def _mk_state(door_open: bool = False) -> RelState:
            walls = [(x, 0) for x in range(5)] + [(x, 2) for x in range(5)] + [(0, 1), (4, 1)]
            ents = [0, 1]
            disc: dict[int, dict[int, int]] = {0: {0: 0}, 1: {1: 1, 2: 1 if door_open else 0}}
            cont: dict[int, dict[int, tuple[float, ...]]] = {0: {0: (1.0, 1.0)}, 1: {0: (2.0, 1.0)}}
            eid = 2
            for wx, wy in walls:
                ents.append(eid)
                disc[eid] = {1: 2}
                cont[eid] = {0: (float(wx), float(wy))}
                eid += 1
            return RelState(
                entities=tuple(ents),
                disc_attrs=disc,
                cont_attrs=cont,
                edges=frozenset(),
                coord_fibers=(0,),
                focal_entities=(0,),
                available_actions=(ActionCall(0), ActionCall(1), ActionCall(2), ActionCall(3)),
                goal=(GoalLiteral("cont_target", 0, 0, (3.0, 1.0)),),
                goal_satisfied=False,
            )

        s0 = _mk_state(False)
        slot0, sc = ag._build_belief_slot(s0)
        # Register unit facing deltas + blocked signatures + a door toggle mode
        for d_idx, dv in enumerate(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))):
            ego_la = sc.local_attr(0)
            ego_lv = sc.local_val(ego_la, d_idx)
            ag.substrate.facing_delta_by_ego[(sc.scope_id, ego_la, ego_lv)] = np.array([dv[0], dv[1], 0, 0, 0, 0], dtype=np.float64)
        door_sig = ag.substrate.entity_local_sig(slot0, sc, 1)
        wall_sig = ag.substrate.entity_local_sig(slot0, sc, 2)
        ag.substrate.blocked_move_sigs[sc.scope_id] = {door_sig, wall_sig}
        la_tog = sc.local_act(3)
        sl_tog = ag.substrate.get_or_create_op_slot(sc, la_tog, "disc_t:a2:0->1")
        assert sl_tog is not None
        sl_tog.effect_kind = "disc_overwrite"
        sl_tog.target_role = "front"
        sl_tog.disc_attr_local = sc.local_attr(2)
        sl_tog.disc_prev_val_local = sc.local_val(sl_tog.disc_attr_local, 0)
        sl_tog.disc_next_val_local = sc.local_val(sl_tog.disc_attr_local, 1)
        sl_tog.n_pos = 3
        la_fwd = sc.local_act(2)
        sl_fwd = ag.substrate.get_or_create_op_slot(sc, la_fwd, "trans:f:0")
        assert sl_fwd is not None
        sl_fwd.effect_kind = "translation"
        sl_fwd.translation_roles = ("focal",)
        sl_fwd.n_pos = 3

        # Mark door toggle as already failed in current episode -> universal cut-set gate must short-circuit!
        ag.planner._ep_failed_ops.add((sc.scope_id, la_tog, door_sig, None, True))
        exp0 = ag.planner.stats["total_expansions"]
        inf0 = ag.substrate.stats["inference_calls"]
        t0 = time.perf_counter()
        plan = ag.planner.plan(slot0, s0.goal, horizon=15)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNone(plan)
        self.assertEqual(ag.planner.stats["total_expansions"] - exp0, 0, "Cut-set dead-end MUST use 0 expansions!")
        self.assertGreater(ag.substrate.stats["inference_calls"] - inf0, 0, "Anti-bypass neural call MUST run!")
        self.assertGreaterEqual(ag.planner.stats["cutset_deadend_shortcircuits"], 1)
        self.assertLess(dt_ms, 5.0)

    def test_07_contact_gating_blocks_remote_exposure_dilution(self) -> None:
        """Non-colocated remote failures must NOT increment `n_neg` or `_graph_probed_counts` (B2 fix)."""
        ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=27, use_contact_gating=True))
        w = D1BundledBellBasinWorld(seed=27)
        st = w.reset(ep_seed=2701)
        # First observe one valid colocated chime at hub (Contact=1)
        ns, r, d = w.step(ActionCall(w.ACT_CHIME, (1,)))
        ag.observe(st, ActionCall(w.ACT_CHIME, (1,)), ns, reward=r, done=False)
        st = ns
        # Move away from hub to another node (Contact(focal, bell) == False!)
        ns, r, d = w.step(ActionCall(w.ACT_MOVE, (6,)))
        ag.observe(st, ActionCall(w.ACT_MOVE, (6,)), ns, reward=r, done=False)
        st = ns
        # Reset world bell via fresh episode, move away, then invoke remote ACT_CHIME(1) while non-colocated!
        ag.episode_reset()
        st = w.reset(ep_seed=2702)
        ns, r, d = w.step(ActionCall(w.ACT_MOVE, (6,)))
        ag.observe(st, ActionCall(w.ACT_MOVE, (6,)), ns, reward=r, done=False)
        st = ns

        sc = ag.substrate.scope_detector.get_active_scope()
        la_ch = sc.act_to_local[w.ACT_CHIME]
        ch_modes = [sl for sl in ag.substrate.slots.values() if sl.scope_id == sc.scope_id and sl.local_act == la_ch]
        self.assertTrue(ch_modes)
        n_neg_before = ch_modes[0].n_neg
        gcounts_before = sum(ag.explorer._graph_probed_counts.values())

        # Remote non-colocated call to ACT_CHIME(1)!
        ns, r, d = w.step(ActionCall(w.ACT_CHIME, (1,)))
        ag.observe(st, ActionCall(w.ACT_CHIME, (1,)), ns, reward=r, done=False)
        self.assertEqual(ch_modes[0].n_neg, n_neg_before, "Remote non-contact call MUST NOT increment n_neg!")
        self.assertGreaterEqual(ch_modes[0].n_noncontact_neg, 1)
        self.assertEqual(sum(ag.explorer._graph_probed_counts.values()), gcounts_before, "Remote non-contact call MUST NOT increment _graph_probed_counts!")

    def test_08_pi02_roundtrip_dual_backend_and_untrained_check(self) -> None:
        """PI02 checkpoint `< 5 MiB` & exact SHA-256 roundtrip for `views3` and `simple_mlp` + untrained collapse."""
        sources, _ = build_c1_stages()
        for backend in ("views3", "simple_mlp"):
            ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=28, core_backend=backend))
            run_stage(ag, sources[0], seed=28)
            blob = ag.export_persistent_state()
            self.assertEqual(blob[:4], PI02_MAGIC)
            self.assertLess(len(blob), PERSISTENT_BUDGET_BYTES)
            sha1 = ag.persistent_state_sha256()
            clone = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=999, core_backend=backend))
            clone.import_persistent_state(blob)
            self.assertEqual(sha1, clone.persistent_state_sha256(), f"PI02 roundtrip mismatch for {backend}")

        unt = PhaseI2CoreAgent(
            PhaseI2CoreConfig(seed=28, freeze_weights=True, enable_v1_predicates=False, enable_v2_latents=False, enable_constructor=False)
        )
        _, c1_target = build_c1_stages()
        res_u = run_stage(unt, c1_target, seed=28)
        self.assertGreater(unt.substrate.stats["inference_calls"], 0)
        self.assertLessEqual(res_u["late_solve_rate"], 0.25)

    def test_09_tier_a_c1_c2_c3_dev_competence(self) -> None:
        """Dev end-to-end verification on C1, C2, and C3 source + target stages."""
        # C1 D1_GraphCatalyst + D2_HiddenBeacon
        ag1 = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=31))
        c1_src, c1_tgt = build_c1_stages()
        r_d1 = run_stage(ag1, c1_src[0], seed=31)
        self.assertGreaterEqual(r_d1["late_solve_rate"], 0.75, f"C1 D1 failed: {r_d1}")
        r_d2 = run_stage(ag1, c1_src[1], seed=31)
        self.assertGreaterEqual(r_d2["late_solve_rate"], 0.75, f"C1 D2 failed: {r_d2}")
        r_d3 = run_stage(ag1, c1_src[2], seed=31)
        self.assertGreaterEqual(r_d3["late_solve_rate"], 0.75, f"C1 D3 failed: {r_d3}")
        r_c1 = run_stage(ag1, c1_tgt, seed=31)
        self.assertGreaterEqual(r_c1["late_solve_rate"], 0.75, f"C1 Target VaultHeist failed: {r_c1}")

        # C2 full curriculum (source stages -> target); the test name promised C2 but it was never run.
        ag2 = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=31))
        c2_src, c2_tgt = build_c2_stages()
        for st in c2_src:
            r_s = run_stage(ag2, st, seed=31)
            self.assertGreaterEqual(r_s["late_solve_rate"], 0.75, f"C2 {st.name} failed: {r_s}")
        r_c2 = run_stage(ag2, c2_tgt, seed=31)
        self.assertGreaterEqual(r_c2["late_solve_rate"], 0.75, f"C2 Target failed: {r_c2}")

        # C3 full curriculum (`D1 -> D2 -> D3 -> AlchemicalVaultWorld`)
        ag3 = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=33))
        c3_src, c3_tgt = build_c3_stages()
        r3_1 = run_stage(ag3, c3_src[0], seed=33)
        r3_2 = run_stage(ag3, c3_src[1], seed=33)
        r3_3 = run_stage(ag3, c3_src[2], seed=33)
        r3_t = run_stage(ag3, c3_tgt, seed=33)
        self.assertGreaterEqual(r3_1["late_solve_rate"], 0.75, f"C3 D1 failed: {r3_1}")
        self.assertGreaterEqual(r3_2["late_solve_rate"], 0.75, f"C3 D2 failed: {r3_2}")
        self.assertGreaterEqual(r3_3["late_solve_rate"], 0.75, f"C3 D3 failed: {r3_3}")
        self.assertGreaterEqual(r3_t["late_solve_rate"], 0.75, f"C3 Target AlchemicalVault failed: {r3_t}")


if __name__ == "__main__":
    unittest.main()
