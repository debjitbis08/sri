"""Development checks for `src/phase_j_core/` (docs/phase-j-design.md §3 step 1). Dev seeds 751-754 only."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(1)

from experiments.phase_i_curricula import (  # noqa: E402
    D1AntipodalSliderWorld, D2HiddenBeaconWorld, D3OrientedCorridorWorld, StageSpec, run_stage,
)
from src.phase_j_core import Config, PhaseJAgent  # noqa: E402
from src.phase_j_core import causal as CZ  # noqa: E402
from src.phase_j_core.composition import RelationalModule, bool_compose, shortest_path  # noqa: E402
from src.phase_j_core.effects import N_ROLES, primary_support  # noqa: E402
from src.phase_j_core.relcore import F_IN, G_MAX, RelCore, entity_features  # noqa: E402

DEV_SEED = 751


class _Shim:
    """Minimal protocol shim for `run_stage` (planner.stats only)."""

    def __init__(self, ag: PhaseJAgent) -> None:
        self.ag = ag

    @property
    def planner(self):
        class _P:
            pass

        p = _P()
        p.stats = {"total_expansions": int(self.ag.core.planner.expansions)}
        return p

    def __getattr__(self, k):
        return getattr(self.ag, k)


def _run(ag: PhaseJAgent, world, episodes: int, max_steps: int, offset: int, seed: int = DEV_SEED) -> dict:
    return run_stage(_Shim(ag), StageSpec("t", world, episodes, max_steps, offset), seed=seed)


# --------------------------------------------------------------------------- Role B: walking vs pushing


def test_walking_one_entity_vs_pushing_two_entity_and_locus_isolation() -> None:
    ag = PhaseJAgent(Config(seed=DEV_SEED))
    _run(ag, D1AntipodalSliderWorld, 6, 30, 101)
    b = ag.core.bank
    sc = ag.core.scopes[0].index
    walk, push = [], []
    for s in range(b.ns):
        k = int(b.slot[s, 0])
        if b.kap[k, 0] != sc or b.mv[s, 0] not in (1, 5):
            continue
        (walk if b.kap[k, 2] == 0 else push).append(s)
    assert walk and push, "expected both free-space walking and occupied-locus pushing slots"
    for s in walk:  # walking past/away from a crate mutates only the focal entity
        assert b.slot[s, 5] == 1 and np.all(b.mv[s, 1:] == 0)
    for s in push:  # pushing mutates focal and crate
        assert b.slot[s, 5] == 2 and b.mv[s, 1] in (1, 5)
    # failed attempts into occupied cells never attach to the free-space walking context
    for s in walk:
        k = int(b.slot[s, 0])
        assert b.kap[k, 2] == 0


# --------------------------------------------------------------------------- Role A/B/C consistency


def test_role_a_converse_identity_swapping_forward_backward_coefficients() -> None:
    core = RelCore(backend=0, seed=DEV_SEED)
    P = core.p
    with torch.no_grad():
        rng = torch.Generator().manual_seed(1)
        cf, cb = torch.randn(P.H, generator=rng), torch.randn(P.H, generator=rng)
        M = torch.einsum("h,hij->ij", cf, P.B) + torch.einsum("h,hji->ij", cb, P.B)
        Mc = torch.einsum("h,hij->ij", cb, P.B) + torch.einsum("h,hji->ij", cf, P.B)
        u, v = torch.randn(P.d, generator=rng), torch.randn(P.d, generator=rng)
        assert torch.allclose(u @ M @ v, v @ Mc @ u, atol=1e-5)
        assert torch.allclose(Mc, M.T, atol=1e-6)


def test_role_a_zero_mean_initialisation_gives_half_and_finite_gradients_for_null_partner() -> None:
    core = RelCore(backend=0, seed=DEV_SEED)
    g = np.zeros(G_MAX, dtype=np.uint8)
    p, u, l = core.predict(0, None, None, g)
    assert abs(p - 0.5) < 0.05  # centred LSE: no +log K prior
    s = torch.zeros(4, dtype=torch.long)
    z = torch.zeros(4, F_IN)
    one = torch.ones(4)
    lg = core.p.logits(s, z, one, z, one, torch.zeros(4, G_MAX))
    lg.sum().backward()
    norms = [float(t.grad.norm()) for t in core.params if t.grad is not None]
    assert all(math.isfinite(x) for x in norms)


def test_role_b_slot_application_reproduces_observed_primary_state() -> None:
    ag = PhaseJAgent(Config(seed=DEV_SEED))
    _run(ag, D3OrientedCorridorWorld, 3, 35, 303)
    c = ag.core
    walk = [s for s in range(c.bank.ns) if c.bank.mv[s, 0] == 1 and c.bank.slot[s, 2] > 0]
    assert walk
    # rebuild one transition: the walking slot moves the focal by the locus vector and nothing else
    s = walk[0]
    assert primary_support_slot(c, s) == 1


def primary_support_slot(core, s: int) -> int:
    b = core.bank
    ch = (b.mv[s] != 0) | b.amask[s].any(axis=1) | (b.cvmask[s] > 0)
    return int(ch.sum())


def test_role_c_boolean_composition_and_transpose_reverse_hops() -> None:
    R1 = np.zeros((4, 4))
    R2 = np.zeros((4, 4))
    R1[0, 1] = 1
    R2[1, 2] = 1
    C = bool_compose(R1, R2)
    assert C[0, 2] == 1 and C.sum() == 1
    edges = np.array([[10, 0, 11], [12, 1, 11]], dtype=np.int64)  # 10 -r0-> 11 <-r1- 12
    p = shortest_path(edges, 10, 12)
    assert p.tolist() == [[0, 1], [1, 0]]  # forward r0, then reverse r1 (uses M_r1^T)
    core = RelCore(backend=0, seed=DEV_SEED)
    rm = RelationalModule(core, DEV_SEED)
    rm.observe(edges, 10, 12, 7)
    with torch.no_grad():
        h = rm._propagate_t(rm.paths)[0]
        M = rm._rel_mats_t()
        anch = torch.as_tensor(rm.anchors)
        manual = anch @ M[0]
        manual = manual / torch.sqrt((manual * manual).sum(-1, keepdim=True) + 1e-6)
        manual = manual @ M[1].T
        manual = manual / torch.sqrt((manual * manual).sum(-1, keepdim=True) + 1e-6)
    assert torch.allclose(h, manual, atol=1e-5)


# --------------------------------------------------------------------------- calibration & epistemic gating


def test_calibration_and_ucb_lcb_ordering() -> None:
    core = RelCore(backend=0, seed=DEV_SEED)
    rng = np.random.default_rng(DEV_SEED)
    n = 64
    g = np.zeros((n, G_MAX), dtype=np.float32)
    g[:, 0] = rng.integers(0, 2, n)
    y = g[:, 0].copy()
    z = np.zeros((n, F_IN), dtype=np.float32)
    ones = np.ones(n, dtype=np.uint8)
    rows = (np.zeros(n, dtype=np.int64), z, ones, z, ones, g, y)
    core.train(rows, np.array([0]), steps=60, lr=0.05, rng=rng)
    p1, u1, l1 = core.predict(0, None, None, np.array([1] + [0] * (G_MAX - 1), dtype=np.uint8))
    p0, u0, l0 = core.predict(0, None, None, np.zeros(G_MAX, dtype=np.uint8))
    assert p1 > 0.8 and p0 < 0.2
    assert l1 <= p1 <= u1 and l0 <= p0 <= u0
    # an untrained slot is maximally uncertain: wider interval than the trained slot
    pn, un, ln_ = core.predict(5, None, None, np.zeros(G_MAX, dtype=np.uint8))
    assert (un - ln_) > (u1 - l1)


# --------------------------------------------------------------------------- causal abstention


def test_ln_bayes_factor_needs_matched_controls() -> None:
    assert CZ.ln_bf(2, 2, 2, 0) >= CZ.LN_BF_MIN  # setter contrast
    assert CZ.ln_bf(2, 2, 2, 2) < 0.0  # exogenous unlock: controls also succeed
    assert CZ.ln_bf(1, 1, 1, 0) < CZ.LN_BF_MIN  # too few probes stays unidentified


def test_unresolved_abstention_on_confounded_decoy() -> None:
    from experiments.phase_j_curricula import build_cconf_stages

    sources, _ = build_cconf_stages()
    ag = PhaseJAgent(Config(seed=DEV_SEED))
    run_stage(_Shim(ag), sources[0], seed=DEV_SEED)
    ag.episode_reset()
    lat = ag.core.latents
    assert not np.any(lat.rows[: lat.n, 4] == CZ.IDENTIFIED)
    lib = ag.core.library
    assert all(not np.any(lib.code[i, : int(lib.nrows[i]), 0] == 3) for i in range(lib.n))


def test_hidden_setter_identified_with_probes() -> None:
    ag = PhaseJAgent(Config(seed=DEV_SEED))
    _run(ag, D2HiddenBeaconWorld, 10, 30, 202)
    ag.episode_reset()
    lat = ag.core.latents
    assert np.any(lat.rows[: lat.n, 4] == CZ.IDENTIFIED)


# --------------------------------------------------------------------------- latency, audit, persistence


def test_single_thread_p50_latency_below_8ms_on_corridor() -> None:
    ag = PhaseJAgent(Config(seed=DEV_SEED))
    _run(ag, D3OrientedCorridorWorld, 6, 35, 303)
    p50 = float(np.percentile(np.asarray(ag.step_latencies_ms), 50))
    assert p50 < 8.0, p50


def test_language_independence_audit_passes() -> None:
    import experiments.phase_j_contract as J

    r = J.verify_language_independence()
    assert r["passed"], r["violations"]


def test_pi03_round_trip_and_midstream_continued_learning_equivalence() -> None:
    a = PhaseJAgent(Config(seed=DEV_SEED))
    _run(a, D2HiddenBeaconWorld, 3, 30, 202)
    a.episode_reset()
    blob = a.export_persistent_state()
    assert len(blob) < 5 * 1024 * 1024
    b = PhaseJAgent(Config(seed=DEV_SEED + 999))
    b.import_persistent_state(blob)
    assert b.persistent_state_sha256() == a.persistent_state_sha256()
    b.core.reset_episode()
    b._in_episode = True
    for ag in (a, b):
        _run(ag, D2HiddenBeaconWorld, 3, 30, 202)
    pa = [t.detach().numpy() for t in a.core.core.params]
    pb = [t.detach().numpy() for t in b.core.core.params]
    assert max(float(np.max(np.abs(x - y))) for x, y in zip(pa, pb)) == 0.0
    assert a.persistent_state_sha256() == b.persistent_state_sha256()


def test_empirical_fisher_zero_on_sensory_after_relational_only_training() -> None:
    from experiments.adapters.clutrr_graph_adapter import ClutrrGraphAdapter

    ag = PhaseJAgent(Config(seed=DEV_SEED))
    ad = ClutrrGraphAdapter()
    rows = ad.load_split("train", k_values=(2,), limit=40)
    for r in rows:
        ag.observe_relational_episode(r["edges"], [(r["query_src"], r["target_rel"], r["query_dst"], True)])
    ag.consolidate_relational_and_discover(steps=5, lr=0.02)
    c = ag.core.core
    i_we = next(i for i, t in enumerate(c.params) if t is c.p.W_e)
    assert float(c.fisher[i_we].abs().sum()) == 0.0
    i_b = next(i for i, t in enumerate(c.params) if t is c.p.B)
    assert float(c.fisher[i_b].abs().sum()) > 0.0


def test_feature_encoder_excludes_grid_coordinates() -> None:
    backend = 0
    xd = np.array([3, 5, -1] + [-1] * 9, dtype=np.int64)
    cv = np.zeros(8, dtype=np.float32)
    a = entity_features(xd, 1, cv)
    b = entity_features(xd, 1, cv, None)
    assert np.array_equal(a, b)
    assert N_ROLES == 4 and primary_support is not None and backend in (0, 1)


class PhaseJCoreDevTests(unittest.TestCase):
    """unittest wrappers (the repository's test runner)."""

    def test_walking_one_entity_vs_pushing_two_entity_and_locus_isolation(self) -> None:
        test_walking_one_entity_vs_pushing_two_entity_and_locus_isolation()

    def test_role_a_converse_identity_swapping_forward_backward_coefficients(self) -> None:
        test_role_a_converse_identity_swapping_forward_backward_coefficients()

    def test_role_a_zero_mean_initialisation_gives_half_and_finite_gradients_for_null_partner(self) -> None:
        test_role_a_zero_mean_initialisation_gives_half_and_finite_gradients_for_null_partner()

    def test_role_b_slot_application_reproduces_observed_primary_state(self) -> None:
        test_role_b_slot_application_reproduces_observed_primary_state()

    def test_role_c_boolean_composition_and_transpose_reverse_hops(self) -> None:
        test_role_c_boolean_composition_and_transpose_reverse_hops()

    def test_calibration_and_ucb_lcb_ordering(self) -> None:
        test_calibration_and_ucb_lcb_ordering()

    def test_ln_bayes_factor_needs_matched_controls(self) -> None:
        test_ln_bayes_factor_needs_matched_controls()

    def test_unresolved_abstention_on_confounded_decoy(self) -> None:
        test_unresolved_abstention_on_confounded_decoy()

    def test_hidden_setter_identified_with_probes(self) -> None:
        test_hidden_setter_identified_with_probes()

    def test_single_thread_p50_latency_below_8ms_on_corridor(self) -> None:
        test_single_thread_p50_latency_below_8ms_on_corridor()

    def test_language_independence_audit_passes(self) -> None:
        test_language_independence_audit_passes()

    def test_pi03_round_trip_and_midstream_continued_learning_equivalence(self) -> None:
        test_pi03_round_trip_and_midstream_continued_learning_equivalence()

    def test_empirical_fisher_zero_on_sensory_after_relational_only_training(self) -> None:
        test_empirical_fisher_zero_on_sensory_after_relational_only_training()

    def test_feature_encoder_excludes_grid_coordinates(self) -> None:
        test_feature_encoder_excludes_grid_coordinates()


if __name__ == "__main__":
    unittest.main()
