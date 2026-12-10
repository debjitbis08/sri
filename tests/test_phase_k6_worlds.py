"""Unit tests for Phase K.6 worlds and Stage 1 shortcut-proof baselines (gate seed 821)."""

import unittest

import numpy as np

from experiments import phase_k6_baseline as B
from experiments import phase_k6_worlds as W


def _obs_equal(a: W.K6Obs, b: W.K6Obs) -> bool:
    for field in ("ids", "focal", "disc", "cont", "dims", "edges", "acts", "goals", "prompt", "flags", "feat", "load"):
        if not np.array_equal(getattr(a, field), getattr(b, field)):
            return False
    return True


class TestPhaseK6Worlds(unittest.TestCase):
    def setUp(self):
        self.run = W.K6Run(W.GATE_SEED)

    def test_disjoint_opaque_action_schemas(self):
        a_acts = set(self.run.world_a_schema["act_ids"].tolist())
        b1_acts = set(self.run.world_b1_schema["act_ids"].tolist())
        b2_acts = set(self.run.world_b2_schema.act_ids[:8].tolist()) | {self.run.world_b2_done_act}
        self.assertTrue(a_acts.isdisjoint(b1_acts))
        self.assertTrue(a_acts.isdisjoint(b2_acts))
        self.assertTrue(b1_acts.isdisjoint(b2_acts))

    def test_world_a_signed_cancellation_and_feedback(self):
        # Test legal remove at 0, distractor accept = +0, interleaved return-to-zero
        w = self.run.world_a(0, 1, train_mode=True, forced_stream=[1, 0, 1, 1, 1])
        obs0 = w.observe()
        self.assertEqual(obs0.dims.tolist(), [0])
        self.assertEqual(obs0.cont.shape, (2, 0))
        self.assertEqual(obs0.prompt.tolist(), [0])

        # remove at 0 -> -1 (legal signed Z)
        w.step(w.action_id(W.A_REMOVE))
        self.assertEqual(w.tally, -1)
        # accept on distractor (stream[1]==0) -> stays -1
        w.step(w.action_id(W.A_ACCEPT))
        self.assertEqual(w.tally, -1)
        # accept on target (stream[2]==1) -> 0 (cancellation!)
        w.step(w.action_id(W.A_ACCEPT))
        self.assertEqual(w.tally, 0)
        # done at 0 == target_n -> solved
        obs_end, rew, done = w.step(w.action_id(W.A_DONE))
        self.assertTrue(done and w.solved)
        self.assertEqual(rew, 1.0)
        self.assertEqual(int(obs_end.flags[2]), 0)

        # Verify mismatch sign shown in train_mode but masked in eval
        w_tr = self.run.world_a(2, 2, train_mode=True)
        obs_tr, _, _ = w_tr.step(w_tr.action_id(W.A_DONE))
        self.assertEqual(int(obs_tr.flags[2]), -1)

        w_ev = self.run.world_a(2, 2, train_mode=False)
        obs_ev, _, _ = w_ev.step(w_ev.action_id(W.A_DONE))
        self.assertEqual(int(obs_ev.flags[2]), 0)

    def test_world_a_timeout_is_failure(self):
        w = self.run.world_a(0, 3, max_steps=3)
        for _ in range(3):
            w.step(w.action_id(W.A_SKIP))
        self.assertTrue(w.done and w.timed_out and not w.solved and not w.emitted_done)

    def test_world_a_paired_memory_probes_identical_obs(self):
        for idx in range(4):
            (w_done, p_done), (w_cont, p_cont) = self.run.paired_probe_a(idx)
            for a in p_done:
                obs_d, _, _ = w_done.step(a)
            for a in p_cont:
                obs_c, _, _ = w_cont.step(a)
            self.assertTrue(_obs_equal(obs_d, obs_c), f"World A pair {idx} obs differed")
            self.assertEqual(w_done.tally, w_done.target_n)
            self.assertEqual(w_cont.tally, w_cont.target_n - 1)

    def test_world_b1_no_coords_and_cancellation(self):
        w = self.run.world_b1(0, 10, start_pos=7, bump_steps={1})
        obs0 = w.observe()
        self.assertEqual(obs0.dims.tolist(), [0])
        self.assertEqual(obs0.cont.shape, (1, 0))

        # +1
        w.step(w.action_id(W.B1_POS))
        self.assertEqual(w.hidden_disp, 1)
        self.assertEqual(w.last_moved, 1)
        # bumped wall at step 1 -> +0
        w.step(w.action_id(W.B1_POS))
        self.assertEqual(w.hidden_disp, 1)
        self.assertEqual(w.last_moved, 0)
        # -1 -> return to 0
        w.step(w.action_id(W.B1_NEG))
        self.assertEqual(w.hidden_disp, 0)
        self.assertEqual(w.last_moved, 1)
        # done -> solved
        w.step(w.action_id(W.B1_DONE))
        self.assertTrue(w.solved)

    def test_world_b1_paired_memory_probes_identical_obs(self):
        for idx in range(4):
            (w_done, p_done), (w_cont, p_cont) = self.run.paired_probe_b1(idx)
            for a in p_done:
                obs_d, _, _ = w_done.step(a)
            for a in p_cont:
                obs_c, _, _ = w_cont.step(a)
            self.assertTrue(_obs_equal(obs_d, obs_c), f"World B1 pair {idx} obs differed")
            self.assertEqual(w_done.hidden_disp, w_done.target_n)
            self.assertEqual(w_cont.hidden_disp, w_cont.target_n - 1)

    def test_world_b2_opaque_box_replenishment_and_hand_emptying(self):
        w = self.run.world_b2(0, 2, 20)
        obs0 = w.observe()
        self.assertEqual(obs0.load.size, 0)
        init_box_state = int(obs0.disc[obs0.disc[:, 0] == w.box_id][0, 2])
        init_visible_items = int((~w.item_carried).sum())
        self.assertEqual(init_visible_items, 4)

        # Execute one valid delivery
        seq = W._scripted_b2_delivery_actions(w)
        saw_valid = False
        for a in seq:
            w.step(a)
            if w.last_event == W.EVENT_VALID_DEPOSIT:
                saw_valid = True
        self.assertTrue(saw_valid)
        self.assertEqual(w.hidden_box_count, 1)
        self.assertEqual(w.expensive_errors, 0)
        self.assertEqual(w.carry, -1)
        # Replenishment: still 4 visible items on floor, box state unchanged
        self.assertEqual(int((~w.item_carried).sum()), 4)
        obs1 = w.observe()
        post_box_state = int(obs1.disc[obs1.disc[:, 0] == w.box_id][0, 2])
        self.assertEqual(init_box_state, post_box_state)

        # Test ordinary floor drop (+0) and rejected invalid delivery (+0 + expensive error)
        # Place agent next to HEAVY item (layout 0 -> slot 2 at (1, 6))
        heavy_idx = int(np.flatnonzero(w.roles == W.HEAVY)[0])
        hr, hc = int(w.slot_coords[heavy_idx, 0]), int(w.slot_coords[heavy_idx, 1])
        w.pos = np.array([hr, hc + 1], dtype=np.int64)
        w.ori = 0  # (0, -1) toward (hr, hc)
        w.step(w.action_id(W.B2_PICK))
        self.assertEqual(w.carry, heavy_idx)
        obs_heavy = w.observe()
        self.assertGreater(float(obs_heavy.load[0]), 2.5)

        # Ordinary floor drop -> carry == -1, count unchanged
        w.ori = 1  # (+1, 0) toward empty floor (hr + 1, hc + 1)
        w.step(w.action_id(W.B2_DROP))
        self.assertEqual(w.carry, -1)
        self.assertEqual(w.last_event, W.EVENT_FLOOR_DROP)
        self.assertEqual(w.hidden_box_count, 1)

        # Pick heavy back up and attempt rejected delivery at box (4, 4)
        w.step(w.action_id(W.B2_PICK))
        self.assertEqual(w.carry, heavy_idx)
        w.pos = np.array([3, 4], dtype=np.int64)
        w.ori = 1  # (+1, 0) toward (4, 4)
        w.step(w.action_id(W.B2_TOG))
        self.assertEqual(w.last_event, W.EVENT_REJECTED_DELIVERY)
        self.assertEqual(w.carry, heavy_idx)  # not consumed
        self.assertEqual(w.hidden_box_count, 1)
        self.assertGreaterEqual(w.expensive_errors, 1)

    def test_world_b2_paired_memory_probes_identical_obs(self):
        for idx in range(4):
            (w_done, p_done), (w_cont, p_cont) = self.run.paired_probe_b2(idx)
            for a in p_done:
                obs_d, _, _ = w_done.step(a)
            for a in p_cont:
                obs_c, _, _ = w_cont.step(a)
            self.assertTrue(_obs_equal(obs_d, obs_c), f"World B2 pair {idx} obs differed")
            self.assertEqual(w_done.hidden_box_count, w_done.target_n)
            self.assertEqual(w_cont.hidden_box_count, w_cont.target_n - 1)

    def test_stage1_shortcut_baselines_fail_memory_probes(self):
        res_b1 = B.run_coord_displacement_b1(self.run)
        self.assertEqual(res_b1["paired_probe_acc"], 0.0)
        self.assertEqual(res_b1["transfer"]["solve_rate"], 0.0)
        self.assertEqual(res_b1["extrapolation"]["solve_rate"], 0.0)

        res_b2 = B.run_inventory_diff_b2(self.run)
        self.assertEqual(res_b2["paired_probe_acc"], 0.0)
        self.assertEqual(res_b2["grounding"]["solve_rate"], 0.0)
        self.assertEqual(res_b2["transfer"]["solve_rate"], 0.0)
        self.assertEqual(res_b2["extrapolation"]["solve_rate"], 0.0)

        res_ol = B.run_open_loop_baseline(self.run)
        self.assertEqual(res_ol["world_a"]["paired_probe_acc"], 0.0)
        self.assertEqual(res_ol["world_b1"]["paired_probe_acc"], 0.0)
        self.assertEqual(res_ol["world_b2"]["paired_probe_acc"], 0.0)


if __name__ == "__main__":
    unittest.main()
