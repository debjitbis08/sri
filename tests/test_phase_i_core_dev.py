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

        # Habit-suspension eviction check when NetUtil_EWMA <= 0
        sk = admitted[0]
        for _ in range(25):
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


if __name__ == "__main__":
    unittest.main()
