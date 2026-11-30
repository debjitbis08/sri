"""Fast (< 2 s) unit tests locking down Phase B core invariants in experiments/phase_b_core.py."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments import phase_b_core as PB


class TestPhaseBCore(unittest.TestCase):
    def test_privilege_firewall_and_committed_env_immutability(self) -> None:
        slate = PB.WorkingMemorySlate(max_slots=4)
        # Valid OpId passes
        op = slate.assert_not_executable_op(PB.OpId(0))
        self.assertEqual(op.idx, 0)

        # Colliding DataHandle or raw int MUST be blocked by data_cannot_exec firewall
        colliding = PB.DataHandle(entity_id=0, namespace="ext_data", grounded=False, volatile=True)
        with self.assertRaises(PB.PrivilegeFirewallError):
            slate.assert_not_executable_op(colliding)
        with self.assertRaises(PB.PrivilegeFirewallError):
            slate.assert_not_executable_op(0)
        self.assertEqual(slate.blocked_exec_attempts, 2)

        # CommittedEnvStore rejects non-direct_env tool overwrites
        env_store = PB.CommittedEnvStore()
        self.assertTrue(env_store.record_direct_env(0, 1, (42,), provenance="direct_env"))
        self.assertFalse(env_store.record_direct_env(0, 1, (99,), provenance="tool_ext"))
        self.assertEqual(env_store.get(0, 1), (42,))
        self.assertEqual(env_store.blocked_tool_overwrites, 1)

    def test_open_world_abstain_and_bounded_slate(self) -> None:
        slate = PB.WorkingMemorySlate(max_slots=3)
        grounded_h = PB.DataHandle(entity_id=5, namespace="catalog", grounded=True, volatile=False)
        ungrounded_h = PB.DataHandle(entity_id=999, namespace="ext_data", grounded=False, volatile=True)

        self.assertTrue(slate.check_neural_query_allowed(grounded_h))
        self.assertFalse(slate.check_neural_query_allowed(ungrounded_h))
        self.assertEqual(slate.abstained_ungrounded_queries, 1)

        for i in range(5):
            slate.bind(f"s{i}", PB.DataHandle(i, "ext_data", grounded=False, volatile=(i % 2 == 0)))
        self.assertEqual(len(slate.slots), 3)
        self.assertEqual(slate.evictions, 2)
        cleared = slate.clear_volatile()
        self.assertGreaterEqual(cleared, 1)
        for b in slate.slots.values():
            self.assertFalse(b.volatile)

    def test_three_valued_mask_and_cold_start_safety(self) -> None:
        # Four clean 2D response clusters
        prof = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 4, dtype=np.float32)
        cids, nc = PB.ThreeValuedMask.build_clusters_from_response_profile(prof, n_clusters=4, seed=520)
        self.assertEqual(nc, 4)

        mask_3val = PB.ThreeValuedMask(cids, nc, lambda_unprobed=0.35, hard_cold_start=False)
        mask_hard = PB.ThreeValuedMask(cids, nc, lambda_unprobed=0.35, hard_cold_start=True)

        # Observe cluster 0 = OK, cluster 1 = DOMAIN_ERR; leave clusters 2 & 3 UNPROBED
        e_by_c = {int(cids[i]): i for i in range(len(cids))}
        mask_3val.observe(op_id=0, entity_id=e_by_c[0], status="OK")
        mask_3val.observe(op_id=0, entity_id=e_by_c[1], status="DOMAIN_ERR")
        mask_hard.observe(op_id=0, entity_id=e_by_c[0], status="OK")
        mask_hard.observe(op_id=0, entity_id=e_by_c[1], status="DOMAIN_ERR")

        self.assertEqual(mask_3val.allow_in_plan(0, e_by_c[0]), (True, 0.0))
        self.assertEqual(mask_3val.allow_in_plan(0, e_by_c[1])[0], False)
        # UNPROBED cluster 2: allowed with caution penalty in 3-valued mask, falsely pruned in hard_cold_start
        self.assertEqual(mask_3val.allow_in_plan(0, e_by_c[2]), (True, 0.35))
        self.assertEqual(mask_hard.allow_in_plan(0, e_by_c[2])[0], False)

    def test_reset_replay_cursor_vs_broken_stochastic(self) -> None:
        # Minimal opaque bank: op 0 = set_filter(x), op 1 = cursor_next() over 5 items, op 2 = broken_stochastic(x)
        state = {"tag": 0, "pos": 0}
        rng = np.random.default_rng(7)

        def call(op: PB.OpId, args: tuple[PB.DataHandle, ...]) -> PB.ToolResult:
            if op.idx == 0:
                if len(args) != 1:
                    return PB.ToolResult("ARITY_ERR")
                state["tag"] = args[0].entity_id % 3
                state["pos"] = 0
                return PB.ToolResult("OK", (PB.DataHandle(state["tag"]),))
            if op.idx == 1:
                if len(args) != 0:
                    return PB.ToolResult("ARITY_ERR")
                val = state["tag"] * 10 + (state["pos"] % 5)
                state["pos"] += 1
                return PB.ToolResult("OK", (PB.DataHandle(val),))
            if len(args) != 1:
                return PB.ToolResult("ARITY_ERR")
            return PB.ToolResult("OK", (PB.DataHandle(int(rng.integers(0, 1000))),))

        cids = np.zeros(16, dtype=np.int64)
        prober = PB.ToolDiscoveryProber([0, 1, 2], list(range(16)), PB.ThreeValuedMask(cids, 1), seed=11)
        prober.run_discovery(call, extra_unary_probes_per_tool=2)
        self.assertEqual(prober.specs[1].kind, "stateful_cursor")
        self.assertEqual(prober.specs[1].coupled_mutator, 0)
        self.assertEqual(prober.specs[2].kind, "broken_stochastic")
        self.assertEqual(prober.post_park_broken_calls, 0)

        # Disabling reset-replay falsely kills the advancing cursor
        prober_no_rr = PB.ToolDiscoveryProber(
            [0, 1, 2], list(range(16)), PB.ThreeValuedMask(cids, 1), seed=11, disable_reset_replay=True
        )
        prober_no_rr.run_discovery(call, extra_unary_probes_per_tool=2)
        self.assertEqual(prober_no_rr.specs[1].kind, "broken_stochastic")

    def test_active_relational_bisection_all_fault_positions(self) -> None:
        # 4-step chain; verify exact O(log L) localization for earliest fault at index 0, 1, 2, or 3
        lineage = tuple(
            PB.LineageStep(i, op_id=10 + i, domain_bucket=0, arg_ids=(i,), out_id=i + 1, verified=False)
            for i in range(4)
        )
        for bad_idx in range(4):
            blamed, calls = PB.active_relational_bisection(
                lineage, lambda st, b=bad_idx: st.step_idx < b, mode="bisect"
            )
            self.assertEqual(blamed, [bad_idx])
            self.assertLessEqual(calls, 3)  # <= ceil(log2(4)) + 1

        # Ablations expose their exact failure modes
        b_last, c_last = PB.active_relational_bisection(lineage, lambda st: False, mode="blame_last_only")
        b_all, c_all = PB.active_relational_bisection(lineage, lambda st: False, mode="blame_all")
        self.assertEqual((b_last, c_last), ([3], 0))
        self.assertEqual((b_all, c_all), ([0, 1, 2, 3], 0))

    def test_reliability_bellman_breakeven_cusum_ucb_and_stakes(self) -> None:
        rm = PB.ReliabilityManager(mode="contextual_beta_cusum", cusum_h=2.3, ucb_c=0.03)
        # Warm up tool 0 with 100% clean outcomes -> p_hat ~ 0.98
        for _ in range(20):
            self.assertFalse(rm.observe_outcome(0, domain=0, success=True))
        # Exact Bellman break-even check at c_fast=1, v_fb=4, c_detect=1 -> E[cost] < 4 iff p > 0.40
        self.assertLess(rm.bellman_expected_cost(0, 0, call_cost=1.0, v_fallback=4.0, c_detect=1.0), 4.0)

        # 3 consecutive failures trigger CUSUM reset (3 * (0.98 - 0.15) = 2.49 > 2.3)
        resets = [rm.observe_outcome(0, domain=0, success=False) for _ in range(3)]
        self.assertTrue(any(resets))

        # Stakes-weighted spot-check: 0% when c_fail <= c_check, triggers when hazard * delta_n * c_fail > c_check
        rm2 = PB.ReliabilityManager(mode="contextual_beta_cusum", drift_hazard=0.05)
        rm2._rec(0, 0).steps_since_check = 20
        self.assertFalse(rm2.should_spot_check(0, 0, c_fail=1.0, c_check=3.0))
        self.assertTrue(rm2.should_spot_check(0, 0, c_fail=12.0, c_check=3.0))
        self.assertEqual(rm2._rec(0, 0).steps_since_check, 0)

    def test_pks_ida_star_composite_tt_key_vs_env_only_self_loop_pruning(self) -> None:
        start = PB.PlanState(env_state=0, tool_modes=(0,), known_slots=(("k0", -1),))

        def expand(st: PB.PlanState) -> list[tuple[PB.PlanAction, PB.PlanState]]:
            slots = dict(st.known_slots)
            out = []
            if "k0" in slots and "v" not in slots:
                ns = tuple(sorted((slots | {"v": -1}).items()))
                out.append((PB.PlanAction(0, "tool_sensing", ("k0",), "v", 1.0), PB.PlanState(0, st.tool_modes, ns)))
            if "v" in slots and st.tool_modes == (0,):
                out.append((PB.PlanAction(1, "tool_latch", (), None, 1.0), PB.PlanState(0, (1,), st.known_slots)))
            if "v" in slots and st.tool_modes == (1,) and st.env_state == 0:
                out.append((PB.PlanAction(2, "env_submit", ("v",), None, 1.0), PB.PlanState(1, (1,), st.known_slots)))
            return out

        # Composite TT key solves the 3-step sensing -> latch -> submit plan cleanly
        plan_ok, _, pruned_ok = PB.pks_ida_star_plan(
            start,
            lambda st: st.env_state == 1,
            expand,
            lambda st: 0.0 if st.env_state == 1 else 1.0,
            env_only_tt_key=False,
        )
        self.assertIsNotNone(plan_ok)
        self.assertEqual([a.op_id for a in plan_ok], [0, 1, 2])
        self.assertFalse(pruned_ok)

        # env_only_tt_key unsoundly prunes the post-sensing state as a self-loop and fails!
        plan_bad, _, pruned_bad = PB.pks_ida_star_plan(
            start,
            lambda st: st.env_state == 1,
            expand,
            lambda st: 0.0 if st.env_state == 1 else 1.0,
            env_only_tt_key=True,
        )
        self.assertIsNone(plan_bad)
        self.assertTrue(pruned_bad)

    def test_binary_heads_shapes_and_byte_budget(self) -> None:
        torch.set_num_threads(1)
        E_lin = torch.randn(32, 16)
        B_frozen = torch.randn(8, 16, 16)
        curried = PB.BasisCurriedBinaryHead(B_frozen, d=16, hidden=32, seed=520)
        pnet = PB.CompactBilinearPairNet(d_in=16, d_p=16, d_h=64, sym=False, seed=520)
        lg_c = curried.forward_logits(E_lin[:4], E_lin[4:8], E_lin)
        lg_p = pnet.forward_logits(E_lin[:4], E_lin[4:8], E_lin)
        self.assertEqual(tuple(lg_c.shape), (4, 32))
        self.assertEqual(tuple(lg_p.shape), (4, 32))
        self.assertLess(curried.param_bytes(), pnet.param_bytes())


if __name__ == "__main__":
    unittest.main()
