# Phase H-Op Boundary Checkpoint — Single-Domain Trained-Operator Baseline Closure (`seeds 523–527`)

> **Verdict:** **FROZEN AS COMPLETED DIAGNOSTIC MILESTONE AT COMMIT `866e337` (`seed 527`); CONFIRMATION SEEDS `736–740` PRESERVED UNBURNED.**
> `src/trained_core/` (`SHA-256 16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4`) and `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`) are permanently frozen without further single-domain `Phase H-Op` iterations. Subsequent work moves to **Phase I (`src/phase_i_core/`, [phase-i1-design.md](phase-i1-design.md))**.

**Frozen Artifacts & Smoke Receipts (`docs/computation-reporting.md`):**
- Contracts: [phase-h-op-contract.md](phase-h-op-contract.md) (`v1`), [phase-h-op-v2-contract.md](phase-h-op-v2-contract.md) (`v2`), [phase-h-op-v3-contract.md](phase-h-op-v3-contract.md) (`v3`), [phase-h-op-v4-contract.md](phase-h-op-v4-contract.md) (`v4`), [phase-h-op-v5-contract.md](phase-h-op-v5-contract.md) (`v5`, commit `866e337`).
- Final smoke receipts (`seed 527`): `reports/phase-h-op-v5-smoke.json.gz` (`mtime=0`) and `reports/phase-h-op-v5-smoke-runtime.json` (`git_at_start.dirty == false`, `git_at_end.dirty == false`).
- Unused reserved confirmation seeds: `736, 737, 738, 739, 740` (`0` runs executed).

---

## 1. Empirical Trajectory Across `v1–v5` (`seeds 523–527`) & `Views3` vs. `SimpleMLP` (`seed 527`)

| Benchmark (Metric) | v1 (`523`) | v2 (`524`) | v3 (`525`) | v4 (`526`) | **v5 (`527`) `Views3`** | **v5 (`527`) `SimpleMLP`** | v5 `untrained` | v5 `H.1a-v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CLUTRR`** (`k=3..6` unseen acc) | `0.040` | `0.965` | `0.965` | `0.965` | **`0.980`** *(no_meta `0.125`)* | `0.830` *(k5 `0.72`, k6 `0.80`)* | `0.060` | — |
| **`Alien-AlchemyCraft`** (late solve) | `0.000` | `1.000` | `1.000` | `1.000` | **`1.000`** *(1-step `0.000`)* | **`1.000`** | `0.000` | `0.000` |
| **`Alien-BoxPush`** (late / `σ=0.15`) | `0.25 / 0.00` | `0.00 / 0.25` | `0.75 / 1.00` | `0.75 / 1.00` | **`1.000 / 0.750`** | `0.500` / — | `0.000` | `0.750` |
| **`MiniGrid-DoorKey-5x5`** (late / `σ=0.15`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.75 / 0.75` | `0.00 / 1.00` | **`1.000 / 1.000`** | `0.500` / — | `0.000` | `0.000` |
| **`MiniGrid-Unlock`** (late solve) | `1.000` | `1.000` | `0.750` | `1.000` | **`1.000`** | `0.750` | `0.000` | `0.000` |
| **`SymbolicAlchemy`** (eval reward) | `0.00` | `0.00` | `103.25` | `186.50` | **`184.75`** *(`62.9%` oracle, `inv=3`)* | **`179.00`** *(`61.0%` oracle)* | `44.50` | `0.00` |
| **`BabyAI-GoToObj`** (late / `σ=0.15`) | `1.00 / 1.00` | `1.00 / 0.75` | `1.00 / 1.00` | `1.00 / 0.75` | **`1.000 / 1.000`** | **`1.000`** / — | `0.125` | `0.625` |
| **`BabyAI-GoToLocal`** (late solve) | `0.750` | `0.875` | `1.000` | `0.875` | **`1.000`** | `0.875` | `0.125` | `0.000` |
| **`BabyAI-PickupLoc`** (late solve) | `0.125` | `0.125` | `0.625` | `0.750` | `0.000` *(stop-gate miss)* | **`0.625`** | `0.375` | `0.000` |

### Latency, Invariance & Footprint on `seed 527` (`v5`)
- **Single-thread P50 `select_action` latency (`--workers 3` on 6 physical cores):** Passed `<= 8.0 ms/step` on **12/12** clean and noisy tracks (`0.33 ms` `PickupLoc`, `0.68 ms` `GoToLocal`, `2.71 ms` `AlchemyCraft`, `2.98 ms` `GoToObj`, `3.95 ms` `DoorKey-5x5`, `4.38 ms` `CLUTRR`, `4.93 ms` `BoxPush`, `5.05 ms` `SymbolicAlchemy`, `6.56 ms` `Unlock`; `SimpleMLP` `0.20–3.31 ms`).
- **Invariance & Persistence Audits:** `RelStateScrambler` delta `0.000` across `BoxPush`, `DoorKey-5x5`, and `GoToObj`; uncompressed persistent checkpoints `1,863,530 B` (`1.78 MiB` `Views3`) and `416,109 B` (`0.40 MiB` `SimpleMLP`), both `< 5 MiB` with `roundtrip_sha_exact = True`.

---

## 2. Cumulative Compute & Selection Cost Ledger (`docs/computation-reporting.md`)

| Iteration | Smoke Seed | Workers | Wall Time (s) | Aggregate Worker CPU (s) | Max Worker RSS (KiB) | Gate Outcome |
|---|---:|---:|---:|---:|---:|---|
| Phase H-Op v1 | `523` | `6` | `883.74` | `3,898.78` | `434,324` | Halted (harness + bypass + multi-entity defects) |
| Phase H-Op v2 | `524` | `6` | `323.75` | `1,685.67` | `530,136` | Halted (`probe_risk_budget`, oriented push, occlusion) |
| Phase H-Op v3 | `525` | `6` | `301.17` | `1,589.81` | `519,296` | Halted (`SymbolicAlchemy` `103.25`, `114.1 ms` `DoorKey`) |
| Phase H-Op v4 | `526` | `6` | `270.77` | `1,262.65` | `521,756` | Halted (Clean `DoorKey` goal-optimism rollout veto) |
| Phase H-Op v5 | `527` | `3` | `356.09` | `990.57` | `532,208` | Halted (`PickupLoc 0.00` on `Views3`, `Unlock` surp `0.128`) |
| **Total `v1–v5`** | **`523–527`** | `3–6` | **`2,135.52`** (`35.6 min`) | **`9,427.48`** (`2.62 CPU-h`) | **`532,208`** (`519.7 MiB`) | **Frozen; `736–740` unburned** |

---

## 3. Scientific Conclusions & Why We Pivot to Phase I Instead of `v6`

1. **What genuinely worked (`[read: local artifacts]`):**
   - **Shared-basis bilinear composition:** On `CLUTRR` (`k=2,3 → k=3..6`), `DynamicViews3Core` + oriented 2-hop composition achieved **`0.965–0.980`** (`k=5: 0.98`, `k=6: 1.00`) vs. **`0.125–0.135`** without meta-discovery and **`0.830`** (`k=5: 0.72`, `k=6: 0.80`) for `SimpleMLPTransitionCore`.
   - **Conjunctive `(u, v)` applicability:** `Views3` outperformed `SimpleMLP` (`+0.25` to `+0.50`) on conjunctive binary interactions (`DoorKey-5x5 1.00 vs. 0.50`, `BoxPush 1.00 vs. 0.50`, `Unlock 1.00 vs. 0.75`).
   - **Two-part epistemic prefix exploration (`π_prep ∘ [a_probe]`):** Consistently separated `1.00` from `0.00` (`no_epistemic_prefix_1step_only`) on `AlchemyCraft`, `DoorKey-5x5`, and `Unlock`.
2. **What the `SimpleMLP` baseline and `v2 → v5` trajectory exposed (`[derived]`):**
   - **Planner/context scaffolding carried much of the single-domain load:** Where `z_ctx[0..47]` (`same_attr_held_target`, `behind_front_occ`), `HyperoctahedralBelief`, and specialized sub-planners (`navigation_wavefront`, `_plan_push_cont_target`, `_plan_clear_barrier_and_reach`, `_plan_maximize_reward`) supplied the structure, a `4.5×` smaller MLP nearly tied `Views3` (`AlchemyCraft 1.00 vs. 1.00`, `GoToObj 1.00 vs. 1.00`, `SymbolicAlchemy 179.0 vs. 184.75`, `PickupLoc 0.625 vs. 0.00`).
   - **Fixed-vocabulary & coordination ceiling:** Every agent instance started cold per benchmark, `macros` were logged as telemetry rather than executed as options, no missing state variable or composite predicate could be invented when initial observations were inadequate, and tuning four separate sub-planners produced cross-mode regressions (`DoorKey` in `v4`, `PickupLoc` in `v5`).
3. **Transition to Phase I ([phase-i1-design.md](phase-i1-design.md)):**
   - Rather than patching `PickupLoc` in a `v6` single-domain loop, `Phase H-Op` is closed here as an honest diagnostic baseline, and **Phase I.1** builds a clean-slate, zero-`z_ctx`, single-planner core (`src/phase_i_core/`) that invents composite predicates (`V1`), hidden state variables (`V2`), and `Gate-1` lifted skills (`V3`) across sequential domains.
