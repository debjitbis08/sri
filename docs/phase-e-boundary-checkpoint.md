# Phase E Continuous/Hybrid Relations, Functional Entities, Event-Driven Contact & Unknown-Physics Manipulation Boundary Checkpoint

2026-11-30. Closes the **Phase E (Continuous Lie-$\text{SE}(2)$ operators with exact continuous converse, $K$-branch implicit shapes $f_a(q)$ with per-probe $\sigma_a(q)$ active probing, STN + $\text{SE}(2)$ Gauss–Newton loop-closure working-memory contraction, event-driven hybrid modes with Zeno hysteresis, separated $(\phi_m, \Sigma_\psi)$ active sys-id, curried applicability-gated entity operators $Op(a, u)$ with idempotent jig `snaps`, and `< 1 KB` Unknown-Physics Relational Push-T across all 4 OOD generalization axes)** synthetic unit-verification line—completing the entire **`A–E` synthetic mechanistic specification ladder** prior to real-world developmental grounding in **Phase F**.

Spans the primary-source literature review ([prior work §Phase E](prior-work.md#phase-e-continuoushybrid-relations-functional-entities-event-driven-contact--unknown-physics-manipulation-2026-11-30)), pre-contract design ([phase-e-precontract-design.md](phase-e-precontract-design.md)), unit tests ([test_phase_e_core.py](../tests/test_phase_e_core.py), `5/5` PASS), unified CPU dev pilot ([phase-e-pilot.md](phase-e-pilot.md), `seed = 520`), both 5-seed fresh confirmation contracts ([phase-e1-contract.md](phase-e1-contract.md), seeds `641–645`; [phase-e2-contract.md](phase-e2-contract.md), seeds `646–650`), and the targeted 5-seed fresh follow-up ([phase-e-followup-contract.md](phase-e-followup-contract.md), seeds `651–655`).

**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** All Phase E results are **controlled synthetic mechanistic unit verifications** over deterministic analytic 2D spatial, temporal, and quasi-static ellipsoidal limit-surface worlds, not claims of real-world robotic transfer. Real-world developmental grounding now begins immediately in **Phase F ("Child World")** under zero-harness-crutch rules.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`641–655`)** with zero overlap with dev pilot (`520`), post-`v6` (`546–580`), Phase A (`581–595`), Phase B (`596–610`), Phase C (`611–625`), or Phase D (`626–640`), single-thread pinned BLAS/PyTorch CPU execution, verified **`bit_exact = True`**, and canonical byte-for-byte SHA-256 readback verification across every report.

---

## 1. Verified Continuous/Hybrid & Functional-Entity Core (`phase_e_core.py`)

Built as deterministic pure CPU PyTorch/NumPy primitives inside [phase_e_core.py](../experiments/phase_e_core.py) **[read, derived]**:

| Rung / Subsystem | Role in Phase E | Persistent Footprint | Fresh-Seed Status (`641–655`) |
|---|---|---|---|
| **Lie-$\text{SE}(2)$ Operator Core (`E1a`)** | Block-diagonal skew-symmetric generators $G(\theta) = \exp(\theta A)$, exact continuous converse $G(-\theta) = G(\theta)^{-1}$, non-abelian pose composition, and loop-closure residual | **`112 B`** (vs. `20,736 B` grid & `19,984 B` MLP) | **`CONFIRMED` (`E1.1`, `641–645`)**: **`0.0018` converse RMSE**, **`0.0020` depth-4 RMSE**, **`1.000` loop AUROC (`5/5`)**, `> 100×` more accurate than additive, grid, and MLP baselines |
| **$K$-Branch Implicit Shapes (`E1b`)** | $K=2$ piecewise-linear SDF union (`views3` soft-OR continuous analogue) + per-probe $\sigma_a(q)$ boundary-focused active probing + functional contact clearance | **`64 B`/shape** (vs. `4,096 B` `32×32` grid) | **`CONFIRMED` (`E1.2`, `641–645`)**: **`0.919` mean IoU** (`0.833–0.978`) vs. `0.822` random probe, `0.515` single convex hull, `0.164` occupancy grid (`5/5`) |
| **STN & Pose-Graph Slate (`E1c`)** | Working-memory contraction ($m = 16$): exact Floyd–Warshall STN intervals + negative-cycle detection + Lie-algebra Gauss–Newton $\text{SE}(2)$ loop closure | **`2,432 B`** (vs. `6,120 B` grid AC-3) | **`CONFIRMED` (`E1.3`, `641–645`)**: **`1.000` STN consistency (`5/5`)** vs. `0.500` open-loop & grid AC-3; **`3.98×` pose drift reduction** (`3.61×–4.30×`, `5/5`) |
| **Event-Driven Hybrid Modes (`E2a`)** | Analytical intra-mode flow integration to guard crossings (`1.5` hops vs. `40` fixed ticks) + Zeno stick-slip hysteresis absorption (`chatter_sliding`) | **`80 B`** (vs. `10,568 B` fixed-$\delta t$ MLP) | **`CONFIRMED` (`E2.1`, `641–645`)** (`0.0248` MAE, `0.000` Zeno stall vs. `1.000` naive, `5.98×` vs. MLP, `7.45×` vs. ODE); `651–655` repeated `0.0251` MAE & `0.000` Zeno stall (`5.26×` mean MLP / `7.58×` ODE, isolated `2.18×/3.76×` calibration-noise variance on `s652`) |
| **Separated $(\phi_m, \Sigma_\psi)$ Sys-ID (`E2b`)** | Separates geometric guard clearance $\phi_{\text{hazard}}$ from epistemic parameter covariance $\Sigma_\psi$; D-optimal 1–2 touch safe taps + 3-sigma safety pause gate | **`56 B`** (`2×2` Gaussian posterior) | **`CONFIRMED` (`F-E2.2`, `651–655`, `5/5` PERFECT)**: **`1.000` tight-known-safe at `0.0` probes** (vs. `0.000` collapsed), **`1.000` uncertain-probeable at `2.0` probes** (vs. `0.620` random tap & `0.000` blind), **`0.000` hazard drops (`5/5`)** |
| **Curried Gated Entity Ops (`E2c`)** | $Op(a, u) = \sum_h \alpha_h(E_a, u) B_h$ over shared basis bank + learned inert applicability mask + algebraic idempotent jig discovery (`Op(j)^2 = Op(j)`) | **`64 B`/entity** (`1,732 B` total vs. `16,400 B` dense B1) | **`CONFIRMED` (`F-E2.3`, `651–655`, `5/5` PERFECT)**: **`0.00122` held-out MAE**, **`0.000` inert FA** (vs. `1.000` untyped), **`1.000` jig discovery F1**, **`1.000` sensorless align** (vs. `<= 0.12` open-loop & dense B1) |
| **Hybrid Relational Push-T (`E3`)** | Analytic 2D ellipsoidal limit-surface core: 3-tap Bayesian CoM/gyration sys-id + $K=2$ T-SDF + relative $\text{SE}(2)$ contact-mode planner + obstacle habit suspension + 3-probe $Op(\text{tool}, u)$ | **`456 B`** (`0.011×` of `42.3 KB` BC MLP, `≪ 5 MB`) | **`CONFIRMED` (`3/3 + DET2`, `646–650`)**: **`0.990` `in_dist`**, **`0.985` 4-axis OOD mean** (`Axis 1 = 0.970`, `Axis 2 = 1.000`, `Axis 3 = 0.970`, `Axis 4 = 1.000`, vs. `0.998` oracle) vs. `0.320` equivariant BC (`42.3 KB`), `0.090` world-frame BC (`43.8 KB`), and exact ablation drops (`0.110` `no_sysid`, `0.000` `no_habit`, `0.440` `no_tool`) |

---

## 2. Phase E Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Unified Pilot](phase-e-pilot.md) | `520` (dev) | `59.47 s` wall / `59.39 s` CPU (`313.38 MiB`) | Dev baseline (`bit_exact = True`) | Calibrated `E1–E3` with zero stub baselines, non-strawman absolute & equivariant BC policies (`0.85 / 0.95` in-dist), Mason CoM-aligned pushing, and byte-exact SHA-256 readback. |
| [Contract Phase E.1](phase-e1-contract.md) | `641–645` | `14.31 s` wall / `36.53 s` worker CPU (`310.81 MiB`) | **`E1 CONFIRMED` (`3/3`)**, **`E2 REJECTED` (`1/3`)**, `DET1 PASS` | **`E1`:** `3/3` PASS (`0.0018/0.0020` Lie RMSE, `1.000` AUROC; `0.919` active $K$-branch IoU in `64 B`; `1.000` STN, `3.98×` drift reduction). **`E2`:** `E2.1` PASS (`0.0248` MAE, `0.000` vs. `1.000` Zeno stall); isolated `E2.2` narrow two-tap span (`s645` `0.85`) and `E2.3` constant-LR Adam jitter (`s641` `0.771`, `s644` `0.833`). |
| [Contract Phase E.2](phase-e2-contract.md) | `646–650` | `63.66 s` wall / `167.78 s` worker CPU (`306.47 MiB`) | **`E3 CONFIRMED` (`3/3`)**, `DET2 PASS` | **`E3`:** `456 B` hybrid core hit **`0.990` `in_dist`** and **`0.985` 4-axis OOD mean** (`0.970 / 1.000 / 0.970 / 1.000`) vs. `0.320` equivariant BC (`0.920` in-dist, `0.910` Axis 2) & `0.090` absolute BC (`0.910` in-dist), with `5/5` ablation separation on Axes 1, 3, and 4 (`0.00` collisions). |
| [Targeted Follow-Up (`F-E2`)](phase-e-followup-contract.md) | `651–655` | `6.77 s` wall / `12.33 s` worker CPU (`309.90 MiB`) | **`F-E2.2/F-E2.3` PASS `5/5` PERFECT** (`E2` `2/3` overall), `DET_F PASS` | Wider negative-direction D-optimal tap leverage closed **`F-E2.2` (`1.000 / 1.000 / 0.000` `5/5`)** and `CosineAnnealingLR` closed **`F-E2.3` (`0.00122` MAE, `0.000` inert FA, `1.000` jig F1, `1.000` align `5/5`)**; `F-E2.1` hit `0.0251` MAE & `0.000` Zeno stall (`5.26×` mean MLP / `7.58×` ODE), tripping single-seed ratio bar solely on `s652` (`2.18× / 3.76×`). |

---

## 3. Retired / Rejected Patterns from Phase E (Do Not Carry Forward)

1. **Spatial/temporal grid discretization (`grid_discretized_se2`, `grid_occupancy_baseline`, `grid_discrete_ac3_time`):** Blows up storage (`30×–185×` larger) while collapsing shape IoU (`0.164` vs. `0.919`), degrading multi-hop $\text{SE}(2)$ composition (`1.08` vs. `0.0020`), and losing sub-grid STN consistency (`0.500` vs. `1.000`).
2. **Additive/commutative pose encodings & unstructured forward-only MLPs (`additive_se2_baseline`, `unstructured_mlp_se2`):** Fail non-abelian $\text{SE}(2)$ rotation-translation coupling and exact continuous converse $G(-\theta)$.
3. **Fixed-$\delta t$ unconstrained rollouts & unregularized event detection (`fixed_dt_unconstrained_mlp`, `naive_event_no_hysteresis`):** Fixed-$\delta t$ rollouts drift over 40 ticks at `132×` the byte footprint; unregularized events stall `100%` of the time on stick-slip Zeno chatter. Always absorb rapid guard crossings into hysteresis macro-modes.
4. **Collapsed scalar margins (`collapsed_scalar_margin_baseline`):** Conflating geometric guard distance $\phi_m$ with epistemic uncertainty $\Sigma_\psi$ forces either blanket refusal on tight known maneuvers (`0.000` tight-safe acc) or unsafe blind actions on shifted physics.
5. **Untyped flattened entity/operator tables & dense $d \times d$ per-entity matrices (`untyped_flattened_slot_baseline`, `per_entity_dense_matrix_baseline`):** Flattening inert handles and operators yields `100%` inert false activations and `200×` worse operator MAE; dense per-entity matrices blow up bytes `16×` and trigger Theorem B1 nullspace overfitting under few-shot probing.
6. **Pure trajectory behavioral cloning (`bc_mlp_trajectory_policy` & even $\text{SE}(2)$-equivariant `bc_relative_frame_mlp`):** Relative-frame equivariance alone solves Axis 2 (`0.910`) while still collapsing on hidden CoM/gyration shifts (`0.10–0.15`), obstacle-forced contact-face switching (`0.000`), and swapped pusher tools (`0.25–0.30`).

---

## 4. Honest Scope Limits & Handoff to Phase F (Real-World Developmental "Child World" Grounding)

1. **Closure of `A–E` synthetic mechanistic ladder:** Phases A–E have now verified all core interactive, tool, epistemic/provenance, consolidation/portability, and continuous/hybrid/functional mechanisms under strict zero-stub synthetic wind-tunnel specifications (`seeds 581–655`, `bit_exact = True`).
2. **Analytic 2D synthetic boundary of Phase E:** Phase E relied on exact analytic 2D shapes ($K=2$ box unions), 2D quasi-static ellipsoidal limit-surface pushing, and clean state/twist readouts. Real physical play involves noisy perceptual observations, multi-object clutter, non-parametric shapes, and coupled conceptual + physical grounding.
3. **Immediate next phase — Phase F (`Developmental Real-World "Child World" Grounding`, [direction §5 Phase F](personal-small-intelligence-direction.md#phase-f--developmental-real-world-child-world-grounding-post-phase-e)):** Integrate `A–E` end-to-end on real child-scale developmental data (real human multimodal property norms, non-bijective taxonomic/part-whole DAGs with non-monotonic exceptions, correlated-error testimony without discrete `domain_id`s, and coupled conceptual + physical play) under **zero harness crutches** (no harness-supplied `belief`, `utilities`, `domain_id`, or custom error enums).

---

## 5. Seed Ledger & Reproducibility

- **Dev pilot:** `520`
- **Post-`v6` confirmations (historical):** `546–580`
- **Phase A confirmations & follow-up:** `581–595`
- **Phase B confirmations & follow-up:** `596–610`
- **Phase C confirmations & follow-up:** `611–625`
- **Phase D confirmations & follow-up:** `626–640`
- **Phase E.1 confirmation (`E1`, `E2`):** `641–645`
- **Phase E.2 confirmation (`E3` Push-T):** `646–650`
- **Phase E targeted follow-up (`F-E2`):** `651–655`
- **Next fresh unused seed:** **`656`** (Phase F confirmations).
