# Phase E Unified CPU Dev Pilot (`seed = 520`, Rungs `E1`, `E2`, `E3`)

**Status:** Development/calibration baseline completed 2026-11-30 (`seed = 520` only; **never counted as confirmation evidence**). Ready to freeze confirmation contracts **Phase E.1 (`641–645`, `E1 + E2`)** and **Phase E.2 (`646–650`, `E3`)**.  
**Predecessor:** [Phase E pre-contract design](phase-e-precontract-design.md) and unit tests [test_phase_e_core.py](../tests/test_phase_e_core.py) (`5/5` PASS in `1.22 s`, locked before running the pilot per Rule M8).  
**Code & Artifacts:** [phase_e_core.py](../experiments/phase_e_core.py), [phase_e_pilot.py](../experiments/phase_e_pilot.py), [phase-e-pilot.json.gz](../reports/phase-e-pilot.json.gz), [phase-e-pilot-runtime.json](../reports/phase-e-pilot-runtime.json).

---

## 1. Determinism, Provenance & Measured Compute

- **Determinism:** **`bit_exact = True`** (repeated smoke replay matched canonical UTF-8 bytes bit-for-bit).
- **Canonical scientific SHA-256 (verified on readback):** `c6fcd5a54a7a5336ba19d27d4af34effa20f5195a84e0e09deb907323258a96b`.
- **Compute (CPU-only, `torch_num_threads = 1`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS = 1`, `peak_cuda_bytes: null`):**
  - **Wall:** `59.47 s` | **Process CPU:** `59.39 s` | **Peak RSS:** `313.38 MiB`.
  - Phase split: `E1 = 5.15 s`, `E2 = 1.09 s`, `E3 = 24.51 s`, `det_replay = 28.73 s`.

---

## 2. Dev Pilot Results Summary (`seed = 520`)

### Rung `E1`: Continuous Lie-$\text{SE}(2)$, $K$-Branch Implicit Shapes & STN/Loop Closure

- **`E1a` (Lie-$\text{SE}(2)$ operators, exact continuous converse & loop closure):**

| Arm (all zero-stub) | Converse RMSE | Depth-1 RMSE | Depth-2 RMSE | Depth-4 RMSE | Loop AUROC | Persistent B |
|---|---:|---:|---:|---:|---:|---:|
| **`se2_lie_operator_core`** | **`0.0021`** | **`0.0008`** | **`0.0018`** | **`0.0022`** | **`1.000`** | **`112 B`** |
| `additive_se2_baseline` | `1.7514` | `0.7655` | `1.0143` | `1.0808` | `0.600` | `40 B` |
| `grid_discretized_se2` | `0.3584` | `0.7879` | `0.9380` | `1.0775` | `0.791` | `20,736 B` |
| `unstructured_mlp_se2` | `1.6387` | `0.1436` | `0.2358` | `0.3024` | `0.869` | `19,984 B` |

- **`E1b` ($K=2$ non-convex implicit shapes + active $\sigma_a(q)$ probing + contact clearance):**

| Arm | Mean IoU | SDF MAE | Clearance MAE | Persistent B |
|---|---:|---:|---:|---:|
| **`kbranch_active_implicit`** | **`0.8116`** | **`0.0173`** | **`0.0167`** | **`64 B`** |
| `random_probe_implicit_shape` | `0.6913` | `0.0274` | `0.0226` | `64 B` |
| `single_convex_hull_baseline` | `0.5217` | `0.0697` | `0.0600` | `48 B` |
| `grid_occupancy_baseline` | `0.1453` | `0.0626` | `0.0514` | `4,096 B` |

- **`E1c` ($m=16$ STN + $\text{SE}(2)$ Gauss–Newton pose-graph working-memory contraction):**

| Arm | STN Consist. Acc | STN Time MAE | $\text{SE}(2)$ Pose RMSE | Drift Reduction | Persistent B |
|---|---:|---:|---:|---:|---:|
| **`stn_loop_closure_slate`** | **`1.000`** | **`0.0270`** | **`0.0684`** | **`4.34×`** | **`2,432 B`** |
| `uncontracted_open_loop_chain` | `0.500` | — | `0.2965` | `1.00×` | `384 B` |
| `grid_discrete_ac3_time` | `0.500` | `1.5000` | — | — | `6,120 B` |

### Rung `E2`: Event-Driven Hybrid Modes, Separated $(\phi_m, \Sigma_\psi)$ & Curried Gated Entity Operators

- **`E2a` (Event-driven modes & Zeno chatter regularization):**
  - `event_driven_hybrid_core` (`80 B`): **`0.0245` MAE**, `1.46` mean mode hops, **`0.000` Zeno stall**.
  - `naive_event_no_hysteresis` (`80 B`): `0.3369` MAE, **`1.000` Zeno stall**.
  - `fixed_dt_unconstrained_mlp` (`10,568 B`): `0.1463` MAE (`40.0` fixed ticks).
  - `mode_blind_smooth_ode` (`24 B`): `0.1851` MAE.
- **`E2b` (Separated geometric guard $\phi_m$ vs. epistemic $\Sigma_\psi$):**
  - `separated_margin_active_sysid`: **`1.000` `tight_known_safe_acc` at `0.0` probes**, **`1.000` `uncertain_probeable_acc` at `2.0` probes**, **`0.000` `hazard_drop_rate`**, **`1.000` `hazard_regime_pause_rate`**.
  - `collapsed_scalar_margin_baseline`: `0.000` tight-safe acc, `0.000` uncertain-probeable acc (`1.000` blanket pause).
  - `blind_open_loop_no_probe`: `1.000` tight-safe, `0.000` uncertain-probeable, **`0.450` hazard drop rate**.
  - `random_tap_sysid`: `1.000` tight-safe (wastes `2.0` probes), `0.500` uncertain-probeable, **`0.233` hazard drop rate**.
- **`E2c` (Curried gated entity operators $Op(a, u)$ & idempotent jig `snap`):**
  - `curried_gated_entity_ops` (`64 B`/entity, `1,732 B` total): **`0.00075` held-out MAE**, **`0.000` inert false activation**, **`1.000` jig discovery F1**, **`1.000` sensorless align acc**.
  - `untyped_flattened_slot_baseline` (`1,100 B`): `0.2560` MAE, **`1.000` inert false activation**.
  - `open_loop_no_jig_snap`: **`0.0208` sensorless align acc**.
  - `per_entity_dense_matrix_baseline` (`1,024 B`/entity, `16,400 B` total): `0.0535` MAE, `0.0833` sensorless align acc (Theorem B1 nullspace overfitting + `16×` per-entity storage).

### Rung `E3`: Unknown-Physics Relational Push-T & Assembly (`in_dist` + 4 OOD Generalization Axes)

| Arm (all zero-stub) | Bytes | `in_dist` | `Axis 1 (Physics)` | `Axis 2 (Moving Goal)` | `Axis 3 (Obstacle)` | `Axis 4 (Tool Swap)` | **4-Axis OOD Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`hybrid_relational_pusht`** | **`456 B`** | **`1.000`** | **`0.900`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.975`** |
| `bc_mlp_trajectory_policy` | `43,808 B` | `0.850` | `0.150` | `0.000` | `0.000` | `0.300` | `0.112` |
| `bc_relative_frame_mlp` | `42,272 B` | `0.950` | `0.100` | `0.800` | `0.000` | `0.250` | `0.288` |
| `hybrid_no_sysid_ablation` | `456 B` | `1.000` | `0.100` | `1.000` | `1.000` | `1.000` | `0.775` |
| `hybrid_no_habit_suspension_ablation` | `456 B` | `0.950` | `0.550` | `0.850` | `0.000` | `1.000` | `0.600` |
| `hybrid_no_tool_op_adaptation_ablation` | `456 B` | `1.000` | `0.900` | `1.000` | `1.000` | `0.400` | `0.825` |
| `oracle_known_physics_planner` | `456 B` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` |
