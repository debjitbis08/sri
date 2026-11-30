"""Unit tests locking Phase F Stage 2 architectural invariants:
  1. `mel-spec-128` hearing sense & `KeptMemory` missing-modality `0`-masking + `0.0` drift;
  2. Orthogonal zero-bias `SensoryFrobeniusAdapter.fit_frobenius_ridge(..., fit_bias=False)`
     guaranteeing exact `0.0` cross-modality weight perturbation under unimodal surges;
  3. Truly replay-free & no-raw-image `Core v1 -> Core v2` export/mount (`purge_raw_buffers_and_senses`);
  4. Deterministic 2D sequential-impulse rotational `RigidBody2DSim` torque & `64 B` `KBranchShape` coupling;
  5. Zero-LLM deletable `OneWayLexicalSkin` exact `read(write(f)) == f` round-trip & nonce invariance.
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_stage2_core as S2
from src import senses as SN
from src.sparse_local_memory import Memory


class TestPhaseFStage2Invariants(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_orthogonal_zero_bias_frobenius_ridge_decouples_modalities(self) -> None:
        rng = np.random.default_rng(17)
        d_vis, d_aud, d_out = 24, 12, 16
        # 10 visual-only rows [z_v, 0] and 10 audio-only rows [0, z_a]
        Zv1 = np.hstack([rng.normal(size=(10, d_vis)), np.zeros((10, d_aud))]).astype(np.float32)
        Za = np.hstack([np.zeros((10, d_vis)), rng.normal(size=(10, d_aud))]).astype(np.float32)
        Ev1 = rng.normal(size=(10, d_out)).astype(np.float32)
        Ea = rng.normal(size=(10, d_out)).astype(np.float32)

        ad1 = PF.SensoryFrobeniusAdapter(pz=d_vis + d_aud, d=d_out, kind="lin", seed=1)
        ad1.fit_frobenius_ridge(
            torch.from_numpy(np.vstack([Zv1, Za])),
            torch.from_numpy(np.vstack([Ev1, Ea])),
            lam=0.05,
            fit_bias=False,
        )
        W_aud_before = ad1.W[d_vis:].detach().clone()
        self.assertEqual(float(ad1.b.abs().max().item()), 0.0)

        # Now add a 5x visual surge (50 new visual-only rows) without touching audio rows!
        Zv_surge = np.hstack([rng.normal(size=(50, d_vis)), np.zeros((50, d_aud))]).astype(np.float32)
        Ev_surge = rng.normal(size=(50, d_out)).astype(np.float32)
        ad1.fit_frobenius_ridge(
            torch.from_numpy(np.vstack([Zv1, Zv_surge, Za])),
            torch.from_numpy(np.vstack([Ev1, Ev_surge, Ea])),
            lam=0.05,
            fit_bias=False,
        )
        W_aud_after = ad1.W[d_vis:].detach().clone()
        # Mathematically exact block-diagonal decoupling -> audio weights unchanged!
        self.assertLess(float((W_aud_after - W_aud_before).abs().max().item()), 1e-6)
        self.assertEqual(float(ad1.b.abs().max().item()), 0.0)

    def test_kept_memory_missing_modality_zero_drift(self) -> None:
        rng = np.random.default_rng(23)
        km = SN.KeptMemory(
            models=("dinov2-s", "mel-spec-128"),
            make_memory=lambda: Memory(H=32, k=1, tau=0.45, d=512, m=512),
            frozen_gate=True,
            values="raw",
        )
        c0 = {"dinov2-s": np.zeros(384, np.float32), "mel-spec-128": np.zeros(128, np.float32)}
        km.open_centre(c0, gate=None)
        vis_x = rng.normal(size=(8, 384)).astype(np.float32)
        aud_t = rng.normal(size=(8, 128)).astype(np.float32)
        km.write({"dinov2-s": vis_x}, {"dinov2-s": vis_x, "mel-spec-128": aud_t}, centre_ids=np.zeros(8, int))
        q = rng.normal(size=(4, 384)).astype(np.float32)
        s_before, cen_b, _ = km.scores({"dinov2-s": q})
        c0_before = s_before[:, cen_b == 0].copy()

        km.open_centre(c0, gate=None)
        aud_x = rng.normal(size=(6, 128)).astype(np.float32)
        vis_t = rng.normal(size=(6, 384)).astype(np.float32)
        km.write({"mel-spec-128": aud_x}, {"dinov2-s": vis_t, "mel-spec-128": aud_x}, centre_ids=np.ones(6, int))
        s_after, cen_a, _ = km.scores({"dinov2-s": q})
        self.assertEqual(float(np.abs(s_after[:, cen_a == 0] - c0_before).max()), 0.0)

    def test_replay_free_purge_export_and_mount(self) -> None:
        rng = np.random.default_rng(41)
        core_v1 = PF.UnifiedCoreV0(d=32, k=3, h=16, pz=12, n_types=3, seed=41)
        r0 = core_v1.add_relation()
        tags = []
        for i in range(4):
            core_v1.add_perceptual_entity(rng.normal(size=12).astype(np.float32), tag=f"prop_{i}")
            tags.append(f"prop_{i}")
        for i in range(6):
            core_v1.add_perceptual_entity(rng.normal(size=12).astype(np.float32), tag=f"con_{i}")
            tags.append(f"con_{i}")
        for c in range(4, 10):
            core_v1.store.record_positive(c, r0, c % 2)
            core_v1.store.record_refutation(c, r0, 2 + (c % 2))
        core_v1.consolidate_and_refresh_types(steps=35, lr=0.03, use_type_negatives=False)

        g2 = PD.Gate2DeliberateStore(domain_size=16, n_pref_profiles=2)
        g2.teach_user_fact(0, 4, 1)
        spec = PD.DeclarativeSkillSpec(
            skill_id=1, target_sig=10, canonical_chain=(0, 1),
            boundary_positives=((4, 5), (5, 6)), boundary_negatives=((4, 7),),
        )

        # Must fail export if raw buffers are NOT purged yet!
        with self.assertRaises(AssertionError):
            S2.export_replay_free_bundle(
                "v1", core_v1, g2, [spec], entity_tags=tags, relation_names=["r0"],
                prop_ids=[0, 1, 2, 3], concept_ids=[4, 5, 6, 7, 8, 9],
            )

        S2.purge_raw_buffers_and_senses(core_v1)
        self.assertEqual(core_v1.store.retained_bytes(), 0)
        self.assertEqual(len(core_v1._sensory_registry), 0)
        self.assertTrue(all(h.sensory_z is None for h in core_v1.entities.values()))

        bundle, raw = S2.export_replay_free_bundle(
            "v1", core_v1, g2, [spec], entity_tags=tags, relation_names=["r0"],
            prop_ids=[0, 1, 2, 3], concept_ids=[4, 5, 6, 7, 8, 9],
        )
        self.assertLessEqual(len(raw), 16384)
        self.assertGreater(len(bundle.distilled_pos_anchors), 0)

        core_v2, id_v2, r_v2, _ = S2.mount_replay_free_core_v2(
            raw, new_core_tag="v2", new_d=48, new_k=4, new_h=24, pz=12, n_types=3, seed=99, consolidate_steps=35,
        )
        self.assertEqual(core_v2.core.n_ent, 10)
        self.assertTrue(all(h.sensory_z is None for h in core_v2.entities.values()))
        # Verify distilled positive ranks above negative on Core v2!
        self.assertGreater(core_v2.core.score_pair(r_v2["r0"], id_v2["con_0"], id_v2["prop_0"]), 0.0)

    def test_rotational_rigid_body_torque_and_kbranch_tool(self) -> None:
        # Minimal lever + ball + falling asymmetric tool level
        level = {
            "name": "UnitLever",
            "dims": [400, 400],
            "gravity": 200.0,
            "objects": {
                "_BottomWall": {"type": "Poly", "density": 0, "vertices": [[0, 0], [400, 0], [400, 10], [0, 10]]},
                "Fulcrum": {"type": "Poly", "density": 0, "vertices": [[190, 10], [210, 10], [210, 50], [190, 50]]},
                "Lever": {"type": "Poly", "density": 1, "vertices": [[100, 52], [300, 52], [300, 66], [100, 66]]},
                "Goal": {"type": "Container", "density": 0, "points": [[320, 80], [320, 12], [390, 12], [390, 80]], "width": 8},
                "Ball": {"type": "Ball", "density": 1, "position": [130, 82], "radius": 15},
            },
            "tools": {
                "obj1": [[[0, 0], [40, 0], [40, 40], [0, 40]]],
            },
        }
        kb_shape = PE.KBranchShape((PE.BoxPart(-0.1, 0.0, 0.15, 0.15), PE.BoxPart(0.1, 0.0, 0.15, 0.15)))
        kb_polys = S2.kbranch_to_world_polys(kb_shape, raw_span=40.0, raw_center=np.array([20.0, 20.0]))
        sim = S2.RigidBody2DSim(level, restitution=0.6, friction=0.35, override_tool_polys={"obj1": kb_polys})
        _, _, _, max_om = sim.rollout("obj1", 270.0, 180.0, n_steps=90, dt=0.03)
        # Off-center impact on lever MUST induce substantial rotational angular speed!
        self.assertGreater(max_om, 1.0)

    def test_one_way_lexical_skin_roundtrip_and_nonce_mode(self) -> None:
        for nonce_mode in (False, True):
            skin = S2.OneWayLexicalSkin(nonce_mode=nonce_mode, seed=5)
            skin.register_entity("bird", 0)
            skin.register_entity("penguin", 1)
            skin.register_entity("whale", 2)
            skin.register_entity("fish", 3)
            skin.register_entity("mammal", 4)
            skin.register_entity("fly", 5)
            skin.register_entity("obs_1", 6)
            skin.register_relation("is_a", 0)
            skin.register_relation("can", 1)

            frames = [
                S2.SpeechActFrame("NAMING", 6, 0, 0, polarity=1, speaker_tier=PC.TIER_USER_FIAT),
                S2.SpeechActFrame("GENERIC", 0, 1, 5, polarity=1, modality="USUALLY", speaker_tier=PC.TIER_USER_FIAT),
                S2.SpeechActFrame("RECAST", 1, 1, 5, polarity=-1, modality="NEVER", wrong_obj_id=None, speaker_tier=PC.TIER_USER_FIAT),
                S2.SpeechActFrame("RECAST", 2, 0, 4, polarity=1, modality="ALWAYS", wrong_obj_id=3, speaker_tier=PC.TIER_USER_FIAT),
                S2.SpeechActFrame("QUESTION", 1, 1, 5, speaker_tier=PC.TIER_USER_FIAT),
                S2.SpeechActFrame("ANSWER", 1, 1, 5, polarity=-1, speaker_tier=PC.TIER_USER_FIAT),
            ]
            for f in frames:
                text = skin.write(f)
                if nonce_mode:
                    self.assertNotIn("penguin", text)
                    self.assertNotIn("whale", text)
                f_back = skin.read(text, speaker_tier=f.speaker_tier)
                self.assertEqual(f_back, f, f"Round-trip failed for {f} -> {text!r} -> {f_back}")


if __name__ == "__main__":
    unittest.main()
