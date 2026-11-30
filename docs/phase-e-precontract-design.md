# Phase E Pre-Contract Design Decisions: Continuous/Hybrid Relations, Functional Entities, Event-Driven Contact & Unknown-Physics Relational Push-T

**Status:** Pre-contract design decisions (completed 2026-11-30; dev CPU pilot [phase-e-pilot.md](phase-e-pilot.md), fresh confirmation contracts [phase-e1-contract.md](phase-e1-contract.md) & [phase-e2-contract.md](phase-e2-contract.md), follow-up [phase-e-followup-contract.md](phase-e-followup-contract.md), and [Phase E boundary checkpoint](phase-e-boundary-checkpoint.md) closed).  
**Scope:** Resolves the pre-Phase-E primary-source literature checkpoint and architectural decisions bridging [Phase D boundary checkpoint](phase-d-boundary-checkpoint.md) into [personal small intelligence direction §5 Phase E](personal-small-intelligence-direction.md#phase-e--continuoushybrid-relations--functional-entities-space-time-and-contact) and [continuous, hybrid, and functional entities notes](continuous-hybrid-and-functional-entities-notes.md), covering the 3-rung CPU-native progression (`E1`, `E2`, `E3`) prior to real-world developmental grounding in `Phase F`. All primary-source literature findings are recorded in [prior work §Phase E](prior-work.md#phase-e-continuoushybrid-relations-functional-entities-event-driven-contact--unknown-physics-manipulation-2026-11-30).

**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Phase E is a **controlled synthetic mechanistic unit specification** over deterministic analytic continuous/hybrid 2D spatial, temporal, and quasi-static rigid-contact worlds—not a claim of real-world robotic transfer. Real-world developmental grounding follows immediately after Phase E in **Phase F**.

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]**, **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 0. Hard Engineering Invariants for Phase E (`M1–M8`)

Carrying forward Phase D's engineering discipline and adding Phase E-specific physical/geometric invariants locked by unit tests in `tests/test_phase_e_core.py` **before** running the dev pilot:

1. **M1 — Zero short-circuited baselines & real equivariant BC comparator:** Every baseline arm in `E1–E3` executes its real algorithm (real grid discretization, real PyTorch MLP training, real fixed-$\delta t$ rollouts, real naive unregularized event switching, real dense per-entity matrices, real PyTorch behavioral cloning trained on expert demonstrations—including BOTH absolute-frame `bc_mlp_trajectory_policy` AND an $\text{SE}(2)$-equivariant `bc_relative_frame_mlp` that genuinely solves Axis 2 while isolating Axis 1/3/4!).
2. **M2 — Strict opaque-ID / hidden-physics boundary:** Agents never read hidden physical parameters $\psi = (\mathbf{c}_{\text{CoM}}, c_{\text{ls}}^2, \mu_c, m, x_{\text{stop}}, \tau_{\text{dz}})$, hidden tool geometry, or ground-truth entity role labels (`inert` vs. `idempotent_jig` vs. `active_tool`). All hidden physics and tool operators must be inferred strictly from observable interaction responses.
3. **M3 — Exact operation, probe, expansion & separated byte accounting:** Every persistent byte category (`lie_core`, `implicit_shapes`, `stn_slate`, `hybrid_mode_bank`, `curried_entity_ops`, `pusht_hybrid_core`, `bc_weights`, `grid_tables`, `transient_ws`), environment probe count, mode hop count, and planner expansion is tracked and reported separately per [computation reporting](computation-reporting.md). Per-entity storage in `E2c` must stay strictly $O(d)$ ($\le 1\text{ KB}$/entity, zero $d \times d$ per-entity matrices); total `E3` hybrid core must stay strictly $< 5\text{ MB}$ (target `< 64 KB`).
4. **M4 — Canonical-bytes-exact SHA-256 verification & bit-exact CPU determinism:** Every runner uses pure deterministic analytic 2D geometry/physics (`numpy`/`torch`, zero external C-physics nondeterminism), single-thread pinned CPU (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`), serializes scientific JSON via `PC.save_scientific_report`, asserts `PC.verify_scientific_report` on readback, verifies `bit_exact == True`, and writes nondeterministic timing separately to `-runtime.json`.
5. **M5 — Exact Lie-group & STN algebraic identities:** `SE2LieOperatorCore` must satisfy $\|G(-\theta) G(\theta) - I\|_F < 10^{-6}$, exact non-abelian pose composition $g_{AB} \circ g_{BC} \ne g_{BC} \circ g_{AB}$ for generic $\theta \ne 0$, and exact STN negative-cycle detection (sound and complete on inconsistent temporal networks).
6. **M6 — Zeno-free bounded mode execution & separated margins $(\phi_m, \Sigma_\psi)$:** `EventDrivenHybridCore` must bound mode switches under stick-slip chatter via explicit hysteresis absorption (`chatter_sliding`), and `SeparatedMarginActiveSysID` must maintain geometric guard margin $\phi_m(\theta)$ and epistemic parameter uncertainty $\Sigma_\psi$ as separate variables—never collapsed into one scalar.
7. **M7 — Role-separated gated entity operators (`dual_route_truth` guardrail) & `cf` counterfactual isolation:** `CurriedGatedEntityOpCore` enforces an explicit learned applicability mask gating inert entities (`Op_gate(inert) == False`) separately from passive handles $E_a$, and all internal contact/obstacle variation simulations in `E3` run inside a `cf`-tagged sandbox without mutating committed world state.
8. **M8 — Tests-first invariant locking:** Complete and pass `tests/test_phase_e_core.py` **before** running `experiments/phase_e_pilot.py` or freezing fresh-seed confirmation contracts `E.1` (`641–645`) and `E.2` (`646–650`).

---

## 1. Literature Synthesis: What Prior Work Predicts & Mandates for Phase E

Our primary-source review ([prior work §Phase E](prior-work.md#phase-e-continuoushybrid-relations-functional-entities-event-driven-contact--unknown-physics-manipulation-2026-11-30)) establishes five structural mandates:

1. **Non-abelian $\text{SE}(2)$ Lie operators & STN/pose-graph contraction vs. grids (Cohen & Welling 2016; Allen 1983; Dechter, Meiri & Pearl 1991; Grisetti et al. 2010) `[abstract, derived]`:**
   - Grid discretization scales $\Theta(\epsilon^{-D})$ in storage and introduces quantization drift; additive displacement encoders fail non-abelian rotation-translation coupling ($g_{AB} \circ g_{BC} \ne g_{BC} \circ g_{AB}$); open-loop chains accumulate $\Theta(\sqrt{L})$ drift and miss global cycle contradictions.
   - **Design mandate (`E1`):** Combine $O(d)$ block-diagonal Givens/Lie $\text{SE}(2)$ operators (giving exact continuous converse $G(-\theta) = G(\theta)^{-1}$ and exact multi-hop composition), $K$-branch piecewise-linear implicit shapes (`DeepSDF`-inspired continuous analogue of `views3` soft-OR) with per-probe uncertainty $\sigma_a(q)$ driving active probing, and working-memory STN + $\text{SE}(2)$ Gauss–Newton loop-closure contraction on $m = 16$ active entities.
2. **Event-driven hybrid automata + Zeno hysteresis vs. fixed-$\delta t$ rollout drift (Henzinger 1996; Sutton et al. 1999; [set stability v1](set-stability-v1-results.md); [Track 1b](memory-interface-v6-track1b-contract.md)) `[abstract, read, derived]`:**
   - Fixed-$\delta t$ latent rollouts drift off-manifold over $40\text{–}80$ steps and explode discrete planner horizons; unregularized event detection stalls in Zeno stick-slip chatter near $\phi_{\text{slip}}(\theta) = 0$.
   - **Design mandate (`E2a`):** Plan and predict over event-driven semi-Markov mode hops ($L \le 6$) with exact intra-mode integration to guard crossings and explicit hysteresis absorption into a `chatter_sliding` macro-mode.
3. **Separated guard distance $\phi_m(\theta)$ vs. epistemic uncertainty $\Sigma_\psi$ (Lynch et al. 1992; [continuous-hybrid notes §3.4](continuous-hybrid-and-functional-entities-notes.md#34-separating-geometric-guard-distance-from-epistemic-uncertainty-derived-hypothesis)) `[abstract, derived]`:**
   - Collapsing geometric proximity to a boundary with parameter uncertainty either triggers false alarms on tight known maneuvers or fails to probe unknown physics before approaching an irreversible hazard.
   - **Design mandate (`E2b`):** Maintain $(\phi_m(\theta), \Sigma_\psi)$ explicitly; trigger D-optimal 1–2 touch reversible probes when $\Sigma_\psi$-inflated reachability overlaps a hazard/bifurcation, and execute tight compliant maneuvers directly when $\Sigma_\psi$ is already collapsed.
4. **Curried applicability-gated entity operators & sensorless mechanical funnels (Ha et al. 2017; Erdmann & Mason 1988; Lozano-Pérez et al. 1984; Burridge et al. 1999; [Track 2b](memory-interface-v6-track2b-contract.md); [types from geometry](set-types-geometry-v1-results.md)) `[abstract, read, derived]`:**
   - Flattening passive arguments and operators degrades relational composition (`1.00 → 0.53`, `dual_route_truth`), while dense per-entity matrices cost $\Theta(N d^2)$ and overfit on few examples (Theorem B1). Conversely, discovering idempotent physical stop/jig entities ($Op(j)^2 = Op(j)$) collapses wide initial uncertainty without precision sensing.
   - **Design mandate (`E2c`):** Parameterize $Op(a, u) = \sum_{h=1}^H \alpha_h(E_a, u) B_h$ over a shared basis bank at $O(d)$ per entity with a learned applicability gate masking inert entities, and compose discovered idempotent stop/jig funnels to collapse $\pm 0.35$ initial pose uncertainty inside $\pm 0.02$ goal tolerance.
5. **Quasi-static limit-surface pushing + relational `SE(2)` frames + habit suspension + tool operators vs. BC (Mason 1986; Goyal et al. 1991; Hogan & Rodriguez 2020; Toussaint 2015; Garrett et al. 2021; Chi et al. 2023) `[abstract, derived]`:**
   - Pure behavioral cloning memorizes nominal trajectories (and even $\text{SE}(2)$-equivariant relative-frame BC memorizes nominal CoM/friction, open corridors, and one pusher geometry).
   - **Design mandate (`E3`):** Build an exact deterministic 2D ellipsoidal limit-surface Push-T & assembly simulator with a $K=2$-branch T-block, hidden $(\mathbf{c}_{\text{CoM}}, c_{\text{ls}}^2, \mu_c)$, moving relational target block $B$, corridor-blocking workspace obstacles, and swappable pusher tools (`point_pusher`, `wide_paddle`, `L_pusher`). Unify 2-tap Bayesian limit-surface sys-id + relative-frame $K$-branch contact-mode `IDA*-TT` + obstacle-triggered contact-face habit suspension + 3-probe functional tool operator $Op(\text{tool}, u)$ identification inside a `< 50 KB` hybrid core.

---

## 2. Locked-In Pre-Phase-E Architecture (`experiments/phase_e_core.py`)

```mermaid
flowchart LR
    Obs["Continuous / Hybrid Observations<br/>SE(2) poses, SDF probes, temporal bounds,<br/>tactile twists, entity-op responses"] --> E1["E1: Continuous Relational Substrate<br/>SE2LieOperatorCore + KBranchImplicitShape<br/>+ STNLoopClosureSlate (m=16)"]
    E1 --> E2["E2: Hybrid Mechanisms & Functional Entities<br/>EventDrivenHybridCore (Zeno hysteresis)<br/>+ SeparatedMarginActiveSysID (phi_m, Sigma_psi)<br/>+ CurriedGatedEntityOpCore Op(a,u)"]
    E2 --> E3["E3: HybridRelationalPushTAgent (< 50 KB)<br/>2-Tap Limit-Surface Sys-ID + K=2 T-Shape<br/>+ Relative-Frame IDA*-TT Contact Modes<br/>+ Habit Suspension (G) + Op(tool, u) Adaptation"]
```

---

## 3. Minimal Phase E Benchmark Suite & Staged Confirmation Plan

Following our strict seed ledger ([Phase D checkpoint §5](phase-d-boundary-checkpoint.md#5-seed-ledger--reproducibility)):
- **Dev pilot:** `seed = 520` (development/calibration only; never counted as confirmation evidence), running all 3 rungs (`E1`, `E2`, `E3`) in `≤ 2 min` single-thread CPU.
- **Fresh unused confirmation seeds (for frozen contracts):** **`641–650`**, split cleanly into two focused 5-seed contracts with independent per-world verdicts:
  - **Contract Phase E.1 (`seeds 641–645`):** Rung **`E1`** (`ContinuousLieShapeSTN`) + Rung **`E2`** (`HybridMechanismOperators`).
  - **Contract Phase E.2 (`seeds 646–650`):** Rung **`E3`** (`UnknownPhysicsRelationalPushT` — in-distribution + all 4 generalization axes + 6 zero-stub comparators/ablations).

| Rung / World | Sub-Tests & Scale | Mandatory Real Baselines (Zero Stubs) | Key Negative Controls |
|---|---|---|---|
| **`E1` `ContinuousLieShapeSTN`** | **`E1a`:** $\text{SE}(2)$ Lie converse, depth `1/2/4` composition & loop-closure AUROC (`160` train, `120` eval); **`E1b`:** $K=2$ non-convex 2D shapes (T/L/U/notch) via active $\sigma_a(q)$ probing (`24` probes) + contact clearance; **`E1c`:** $m=16$ STN + $\text{SE}(2)$ pose-graph contraction + negative-cycle detection | **`E1a`:** `additive_se2_baseline`, `grid_discretized_se2`, `unstructured_mlp_se2`; **`E1b`:** `grid_occupancy_baseline`, `single_convex_hull_baseline`, `random_probe_implicit_shape`; **`E1c`:** `uncontracted_open_loop_chain`, `grid_discrete_ac3_time` | (1) Exact continuous converse $G(-\theta)$; (2) Corrupted pose loops & inconsistent negative-cycle STNs; (3) Unprobed concave notch faces & storage $\ll$ grids |
| **`E2` `HybridMechanismOperators`** | **`E2a`:** 4-mode hybrid slider/stick-slip/stop/latch (`60` eval episodes including chatter regime); **`E2b`:** separated $(\phi_m, \Sigma_\psi)$ active 1–2 touch sys-id across tight-safe vs. uncertain-hazard episodes (`60` episodes); **`E2c`:** curried gated $Op(a, u)$ over `16` opaque entities (`inert`, `tools`, `idempotent jigs`, `inverses`) solving sensorless alignment from $\pm 0.35 \to \pm 0.02$ (`48` trials) | **`E2a`:** `fixed_dt_unconstrained_mlp`, `naive_event_no_hysteresis`, `mode_blind_smooth_ode`; **`E2b`:** `collapsed_scalar_margin_baseline`, `blind_open_loop_no_probe`, `random_tap_sysid`; **`E2c`:** `untyped_flattened_slot_baseline`, `open_loop_no_jig_snap`, `per_entity_dense_matrix_baseline` | (1) Zeno chatter regime (`naive_event_no_hysteresis` stalls; hybrid absorbs); (2) Tight-known-safe vs. uncertain-hazard separation; (3) Inert-entity operator invocation blocked (`0` false activations) & $O(d)$ per-entity bytes |
| **`E3` `UnknownPhysicsRelationalPushT`** | Deterministic 2D ellipsoidal limit-surface Push-T & assembly (`K=2` T-block, `320` expert in-dist demos for BC training, `24` eval episodes $\times$ `5` regimes = `120` eval episodes/seed): `in_dist`, `axis1_physics_shift`, `axis2_relational_moving_goal`, `axis3_obstacle_habit_suspension`, `axis4_tool_swap` (`wide_paddle`, `L_pusher`) | `bc_mlp_trajectory_policy` (abs-frame PyTorch MLP), `bc_relative_frame_mlp` ($\text{SE}(2)$-equivariant PyTorch MLP), `hybrid_no_sysid_ablation`, `hybrid_no_habit_suspension_ablation`, `hybrid_no_tool_op_adaptation_ablation`, `oracle_known_physics_planner` | (1) Both BC policies verified strong on `in_dist` (`>= 0.85`); (2) `bc_relative_frame_mlp` isolates Axis 2 equivariance while failing Axes 1/3/4; (3) Each ablation isolates its exact axis; (4) Total core `< 64 KB` ($\ll 5\text{ MB}$) |

---

## 4. Complexity Orders, Separated Memory Accounting & Computation Reporting Targets

Per [computation reporting](computation-reporting.md):

| Component | Category | Size (`dtype`) | Time Order |
|---|---|---|---|
| **`SE2LieOperatorCore` (`E1a`)** | Persistent continuous core | `~256 B` (`float64`/`float32`, $O(d)$ generators) | Compose/converse: $O(d)$ |
| **`KBranchImplicitShapeModel` (`E1b`, $K=2$)** | Persistent per-shape params | `128 B`/shape (`16` floats + cov summary) vs. `16 KB` `64×64` grid | Probe/clearance: $O(K)$ |
| **`STNLoopClosureSlate` (`E1c`, $m=16$)** | Working-memory slate | `~4.5 KB` (`m×m` distance matrix + `m` poses) | STN: $O(m^3)$; Pose GN: $O(I_{\text{gn}} m^3)$ |
| **`EventDrivenHybridCore` (`E2a`)** | Persistent hybrid mode bank | `~1.5 KB` (`4` modes + guard/hysteresis params) | Rollout/plan: $O(L_{\text{modes}} \cdot K_{\text{ode}})$, $L \le 6$ |
| **`CurriedGatedEntityOpCore` (`E2c`, $N=16, d=16, H=8$)** | Persistent shared bank + $O(d)$ entity handles | `~9.5 KB` bank + **`≤ 128 B`/entity** (vs. dense $d \times d$ per entity) | Eval $Op(a, u)$: $O(H d^2)$ |
| **`HybridRelationalPushTAgent` (`E3`)** | Persistent hybrid manipulation core | **`< 32 KB`** (vs. `~180 KB` BC MLPs & `< 5 MB` cap) | 2-tap sys-id: $O(1)$; Contact-mode `IDA*-TT`: $O(b_m L_m)$, $L_m \le 6$ |

**Measured computation targets (`torch.set_num_threads(1)`, single-thread pinned CPU, zero GPU, `bit_exact = True`):**
- Unit tests (`tests/test_phase_e_core.py`): **`< 3 s` CPU**.
- Unified dev pilot (`seed = 520`, `E1–E3`): **`≤ 90 s` CPU**.
- Fresh confirmation contracts `E.1` (`641–645`) & `E.2` (`646–650`, `5` parallel single-thread workers): **`≤ 2 min` wall each**.
