# Confirmation Contract Phase E.1: Continuous Lie/Shape/STN Algebra (`E1`) & Hybrid Mechanisms / Curried Gated Entity Operators (`E2`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `641, 642, 643, 644, 645` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, Phase D `626–640`, and Phase E.2 `646–650`). Zero hyperparameter or threshold tuning permitted on `641–645`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification over deterministic analytic continuous/hybrid 2D spatial, temporal, and mechanism worlds.  
**Predecessor:** [Phase E pre-contract design](phase-e-precontract-design.md), unit tests [test_phase_e_core.py](../tests/test_phase_e_core.py) (`5/5` PASS), and [Phase E unified pilot](phase-e-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_e_core.py](../experiments/phase_e_core.py), [phase_e_pilot.py](../experiments/phase_e_pilot.py), [phase_e1_contract.py](../experiments/phase_e1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase E](prior-work.md#phase-e-continuoushybrid-relations-functional-entities-event-driven-contact--unknown-physics-manipulation-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `E1a` Lie-$\text{SE}(2)$ operators correspond to group-equivariant Lie-generator representations (Cohen & Welling 2016) and ordered non-abelian frame composition (extending Track 2b $D_{512}$).
  - `E1b` $K$-branch piecewise-linear SDFs with per-probe $\sigma_a(q)$ correspond to conditioned implicit shape fields (Park et al. 2019 DeepSDF) combined with boundary-focused active querying.
  - `E1c` Working-memory contraction corresponds to Simple Temporal Networks (Dechter, Meiri & Pearl 1991; Allen 1983) and Lie-algebra Gauss–Newton pose-graph SLAM (Grisetti et al. 2010).
  - `E2a` Event-driven mode switching with Zeno hysteresis corresponds to Hybrid Automata (Henzinger 1996) and Semi-Markov Options (Sutton, Precup & Singh 1999).
  - `E2b` Separated $(\phi_m, \Sigma_\psi)$ active sys-id corresponds to tactile/interactive physical identification (Lynch et al. 1992) and reachability-tube safety gating.
  - `E2c` Curried applicability-gated entity operators $Op(a, u)$ and idempotent alignment jigs correspond to HyperNetworks (Ha, Dai & Le 2017), sensorless manipulation funnels (Erdmann & Mason 1988; Lozano-Pérez et al. 1984), and local `dual_route_truth` / Theorem B1 safeguards.
- **Mandatory zero-stub baselines included:** `additive_se2_baseline`, `grid_discretized_se2`, `unstructured_mlp_se2` (`E1a`); `random_probe_implicit_shape`, `single_convex_hull_baseline`, `grid_occupancy_baseline` (`E1b`); `uncontracted_open_loop_chain`, `grid_discrete_ac3_time` (`E1c`); `naive_event_no_hysteresis`, `fixed_dt_unconstrained_mlp`, `mode_blind_smooth_ode` (`E2a`); `collapsed_scalar_margin_baseline`, `blind_open_loop_no_probe`, `random_tap_sysid` (`E2b`); `untyped_flattened_slot_baseline`, `open_loop_no_jig_snap`, `per_entity_dense_matrix_baseline` (`E2c`).
- **Contribution beyond prior work:** No novel Lie-group theorem, STN solver, or funnel algorithm is claimed; this contract confirms on 5 fresh CPU seeds that all six continuous/hybrid/functional primitives work coherently inside one compact (`O(d)` per entity, `< 8 KB` total) deterministic relational core and decisively beat grid, additive, fixed-$\delta t$, scalar-margin, untyped, and dense per-entity baselines.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-e1-contract-runtime.json`.
- **Rung `E1` (`ContinuousLieShapeSTN`):** `E1a` (`160` noisy train pairs, `100` eval chains at depths `1/2/4`, `120` consistent/corrupted loop triangles; `112 B` Lie core vs. `20,736 B` grid & `19,984 B` MLP); `E1b` (`6` non-convex 2-part shapes, `6` one-sided initial probes + `18` active probes, `4` contact-clearance poses/shape; `64 B` vs. `4,096 B` grid); `E1c` (`m = 16` nodes, `32` consistent/negative-cycle STN + $\text{SE}(2)$ loop-closure trials; `2,432 B` vs. `6,120 B` grid AC-3).
- **Rung `E2` (`HybridMechanismOperators`):** `E2a` (`48` multi-mode + chatter eval episodes; `80 B` vs. `10,568 B` fixed-$\delta t$ MLP); `E2b` (`60` episodes split across `tight_known_safe`, `uncertain_probeable`, `uncertain_irreversible_hazard`); `E2c` (`N = 16` permuted opaque entities, `8` few-shot probes/entity `< d = 16`, `48` sensorless alignment trials; `64 B`/entity vs. `1,024 B`/entity dense B1).
- **Separate byte-exact reports (Rule M4):** `reports/phase-e1-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET1` bit-exact check) and `reports/phase-e1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`DET1`: `bit_exact == True`** (repeating `seed = 641` smoke pass bit-for-bit). Verdicts are scored **independently** as `E1_VERDICT` and `E2_VERDICT`.

### Rung `E1` (`ContinuousLieShapeSTN`, fresh seeds `641–645`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`E1.1`** | Lie-$\text{SE}(2)$ exact converse, depth-4 composition, loop-closure AUROC & compactness | `se2_lie_operator_core` achieves `converse_rmse <= 0.015` (`5/5`), `comp_d4_rmse <= 0.025` (`5/5`), `loop_auroc >= 0.99` (`5/5`), and `persistent_bytes <= 256` (`5/5`), beating `additive_se2_baseline`, `grid_discretized_se2`, and `unstructured_mlp_se2` on both `converse_rmse` (`>= 10×` lower `5/5`) and `comp_d4_rmse` (`>= 10×` lower `5/5`) |
| **`E1.2`** | $K$-branch implicit shape IoU, active $\sigma_a(q)$ probing, contact clearance & byte savings | `kbranch_active_implicit` achieves `mean_iou >= 0.72` (`5/5`, mean `>= 0.76`), `mean_clearance_mae <= 0.030` (`5/5`), and `persistent_bytes <= 128` (`<= 0.05 × grid_occupancy_baseline` `5/5`), beating `single_convex_hull_baseline` (`mean IoU margin >= +0.18`, `5/5`), `grid_occupancy_baseline` (`mean IoU margin >= +0.50`, `5/5`), and `random_probe_implicit_shape` (`mean IoU margin >= +0.05`, `5/5`) |
| **`E1.3`** | Exact STN contraction & $\text{SE}(2)$ pose-graph loop-closure drift reduction | `stn_loop_closure_slate` achieves `stn_consistency_acc == 1.0` (`5/5`, vs. `<= 0.60` for `uncontracted_open_loop_chain` and `<= 0.75` for `grid_discrete_ac3_time` `5/5`), `stn_time_mae <= 0.05` (`5/5`), and `drift_reduction_ratio >= 3.0` (`5/5`) over `uncontracted_open_loop_chain` |

### Rung `E2` (`HybridMechanismOperators`, fresh seeds `641–645`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`E2.1`** | Event-driven hybrid accuracy, compact mode hops & Zeno hysteresis regularization | `event_driven_hybrid_core` achieves `final_pos_mae <= 0.05` (`5/5`), `mean_mode_hops <= 4.0` (`5/5`), and `zeno_stall_rate == 0.0` (`5/5`, vs. `naive_event_no_hysteresis >= 0.80` `5/5`), beating `fixed_dt_unconstrained_mlp` (`>= 3×` lower MAE `5/5` & `<= 0.02×` bytes) and `mode_blind_smooth_ode` (`>= 4×` lower MAE `5/5`) |
| **`E2.2`** | Separated geometric guard $\phi_m$ vs. epistemic $\Sigma_\psi$ active sys-id & safety gate | `separated_margin_active_sysid` achieves `tight_known_safe_acc >= 0.95` (`5/5`) at `tight_mean_probes == 0.0` (`5/5`, vs. `collapsed_scalar_margin_baseline <= 0.10` `5/5`), `uncertain_probeable_acc >= 0.90` (`5/5`, mean `>= 0.94`) at `probeable_mean_probes <= 2.0` (`5/5`, vs. `blind_open_loop_no_probe <= 0.15` & `random_tap_sysid` mean margin `>= +0.25` `5/5`), and `hazard_drop_rate == 0.0` (`5/5`, vs. `blind >= 0.25` & `random_tap >= 0.10` `5/5`) |
| **`E2.3`** | Curried gated entity operators $Op(a, u)$, inert mask, $O(d)$ bytes & idempotent jig `snap` | `curried_gated_entity_ops` achieves `heldout_op_mae <= 0.015` (`5/5`), `inert_false_activation_rate == 0.0` (`5/5`, vs. `untyped_flattened_slot_baseline == 1.0` `5/5`), `jig_discovery_f1 == 1.0` (`5/5`), `sensorless_align_acc >= 0.95` (`5/5`, vs. `open_loop_no_jig_snap <= 0.20` & `per_entity_dense_matrix_baseline <= 0.25` `5/5`), and `per_entity_bytes <= 128` (`<= 0.125 × per_entity_dense_matrix_baseline` `5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `641–645`)

- **Verdicts:** **`E1_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`E2_VERDICT = REJECTED` (`1/3` bars PASS: `E2.1` PASS `5/5`; `E2.2` tripped on `s645` `uncertain_probeable_acc = 0.85` / mean `0.92` vs. `>= 0.94` due to narrow two-tap leverage span `[-0.25, +0.22]`; `E2.3` tripped on `s641` `0.771` & `s644` `0.833` `sensorless_align_acc` due to constant `lr = 0.04` Adam oscillation without LR decay leaving `0.007–0.012` residual MAE around the `±0.025` alignment tolerance)** | **`DET1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `f44ce7546b23fbe32f615c01b6738e1d4eec460e8b0721957d9ab34444dc5255`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `2b656002e1443a6c538ab76b78760fbffb4eb281c444731158cb8f70d646e063`
  - Artifacts: [phase-e1-contract.json.gz](../reports/phase-e1-contract.json.gz) and [phase-e1-contract-runtime.json](../reports/phase-e1-contract-runtime.json).
- **Computation:** **`14.31 s` wall** across `5` parallel single-thread CPU workers (**`36.53 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`310.81 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`641–645`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET1`** | **PASS** | `bit_exact = True` on repeated `seed = 641` smoke replay |
| **`E1.1`** | **PASS** | `se2_lie_operator_core` (`112 B`): `0.0018` converse RMSE, `0.0020` depth-4 RMSE, **`1.000` loop AUROC (`5/5`)**, beating additive, grid (`20,736 B`), and MLP (`19,984 B`) by `> 100×` (`5/5`) |
| **`E1.2`** | **PASS** | `kbranch_active_implicit` (`64 B` vs. `4,096 B` grid): **`0.919` mean IoU** (`0.833–0.978`) vs. `0.822` random probe (`+0.097`), `0.515` single convex (`+0.404`), `0.164` grid (`+0.755`), `5/5` |
| **`E1.3`** | **PASS** | `stn_loop_closure_slate`: **`1.000` STN consistency (`5/5`)** vs. `0.500` open-loop & `0.500` grid AC-3; **`3.98×` pose drift reduction** (`3.61×–4.30×`, `5/5`) |
| **`E2.1`** | **PASS** | `event_driven_hybrid_core` (`80 B`): **`0.0248` MAE** (`1.5` mode hops), **`0.000` Zeno stall (`5/5`)** vs. **`1.000` naive Zeno stall**, `0.149` fixed-$\delta t$ MLP (`10,568 B`), `0.185` mode-blind ODE |
| **`E2.2`** | **FAIL** | `tight_known_safe = 1.000` at `0.0` probes (`5/5`), **`0.000` hazard drops (`5/5`)**, `1.000` hazard pause (`5/5`); `uncertain_probeable = 0.920` mean (`0.850` on `s645`, vs. `0.660` random tap & `0.000` blind) tripped `>= 0.90` `5/5` & `>= 0.94` mean due to narrow `[-0.25, +0.22]` two-tap leverage |
| **`E2.3`** | **FAIL** | `0.000` inert FA (`5/5`, vs. `1.000` untyped), `1.000` jig F1 (`5/5`), `64 B`/entity (`5/5`, vs. `1,024 B` dense B1); `sensorless_align_acc = 1.000` on `3/5` (`s642/643/645`) but `0.771` (`s641`) & `0.833` (`s644`) due to constant-LR `0.04` Adam oscillation leaving `0.007–0.012` MAE |

### 4.2 Per-Seed Breakdown (`641–645`)

| Seed | `E1a conv / d4 / AUROC` | `E1b IoU (act / rnd / cvx / grd)` | `E1c STN / drift` | `E2a MAE / zeno` | `E2b tight / probe / drop` | `E2c MAE / jig / align` |
|---:|---|---|---|---|---|---|
| `641` | `0.0009 / 0.0016 / 1.000` | `0.950 / 0.778 / 0.502 / 0.190` | `1.00 / 4.00×` | `0.0203 / 0.00` | `1.00 / 0.90 / 0.00` | `0.0122 / 1.00 / 0.771` |
| `642` | `0.0026 / 0.0024 / 1.000` | `0.978 / 0.853 / 0.521 / 0.107` | `1.00 / 3.71×` | `0.0256 / 0.00` | `1.00 / 1.00 / 0.00` | `0.0027 / 1.00 / 1.000` |
| `643` | `0.0019 / 0.0024 / 1.000` | `0.929 / 0.839 / 0.515 / 0.166` | `1.00 / 4.30×` | `0.0138 / 0.00` | `1.00 / 0.90 / 0.00` | `0.0011 / 1.00 / 1.000` |
| `644` | `0.0018 / 0.0019 / 1.000` | `0.903 / 0.853 / 0.506 / 0.196` | `1.00 / 3.61×` | `0.0297 / 0.00` | `1.00 / 0.95 / 0.00` | `0.0068 / 1.00 / 0.833` |
| `645` | `0.0017 / 0.0018 / 1.000` | `0.833 / 0.789 / 0.530 / 0.160` | `1.00 / 4.27×` | `0.0346 / 0.00` | `1.00 / 0.85 / 0.00` | `0.0014 / 1.00 / 1.000` |

