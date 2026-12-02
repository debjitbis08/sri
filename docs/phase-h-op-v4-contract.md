# Phase H-Op-v4 Contract — Trained Operator Core, Meta-Relation Discovery & Uncertain Composition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `20/20` unit tests (`tests/test_trained_core_dev.py` broadened Dev-v1/v2/v3/v4 suite + `tests/test_general_core_dev.py` + `tests/test_phase_h1a_adapters_and_freeze.py`) passed `100%` on Dev worlds ONLY without reading or modifying `experiments/adapters/`.
> **Seed Policy:** Dev Smoke = **`seed 526`** ONLY (historical `seed 523` v1 receipts `reports/phase-h-op-smoke.*`, `seed 524` v2 receipts `reports/phase-h-op-v2-smoke.*`, and `seed 525` v3 receipts `reports/phase-h-op-v3-smoke.*` remain strictly untouched). Confirmation seeds **`736–740`** are **strictly reserved** and MUST NOT be run until `seed 526` smoke results are reviewed.
> **Historical Freeze Integrity:** `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, `9` files), `README.md`, all four `experiments/adapters/*` files, and all frozen Phase A–G / H.1a / H-Op v1–v3 artifacts remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase H-Op-v4 Core** | `src/trained_core/` | `7` `.py` files | `30f828e003e22ee7e6f7e603a37ee7b2bddc6f71a6d29d264c44dc2d7c63e371` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/trained_core/` SHA-256 manifest:
- `__init__.py`: `c94b07f35183744f2d7a991439a2f66ec0caa99b4c1f2f42654380b896d23457`
- `agent.py`: `746f7a0e538a1100b695ee14d135be80504dc7b131dbfba1540b1a73b1bf0e35`
- `explorer.py`: `8cb538b8352106e1a4121ea9cb8320f2eeb01b12699c428a330d20b601857fa2`
- `grounder.py`: `da99b0f7c3f8eed213d74d4f757cbc6c8c7c681b1bd4fecb0f07d81556ca9d06`
- `meta_relations.py`: `b69ae9fa21a95882b8d4aa01dc20d453a0f4e659cabc3b966ec5ba0121a86ea4`
- `planner.py`: `792c03733968c0bce5078c4988e4c42c3fec197092e1747bb09d1c26cafc86ab`
- `substrate.py`: `4a6ee6b9df1889252d2169eb6e2b71a63177c1aca617326dfc961b0f859195f2`

---

## 2. Phase H-Op-v4 Architectural Remediation Summary (Domain-General Fixes over v3)

On `seed 525`, Phase H-Op-v3 passed `8/9` primary competence tracks (`CLUTRR 0.965`, `AlchemyCraft 1.000`, `BoxPush 0.750`, `DoorKey-5x5 0.750`, `Unlock 0.750`, `GoToObj 1.000`, `GoToLocal 1.000`, `PickupLoc 0.625`) and `3/3` noisy tracks (`BoxPush 1.000`, `GoToObj 1.000`, `DoorKey-5x5 0.750`), leaving exactly two blockers (`SymbolicAlchemy` plateau at `103.25` and `DoorKey-5x5` / `Unlock` / `BoxPush` latency & `0.061` surprise). Both blockers were reproduced on Dev-v4 worlds (`RotatedCubeStopWorld` 6-modifier multi-episode + `VectorShiftGridWorld(uniform_wall_attrs=True, occlude_on_overlap=True, reversible_door=True)`) and resolved strictly inside `src/trained_core/`:

1. **Cross-Modifier Mutual-Exclusion Isolation, Translation-Invariant Episodic `DeltaHead` & Trial-Boundary Consolidation:**
   - Skips disjoint `other_sl.token_sig != sl.token_sig` slots in `observe_transition`'s positive mutual-exclusion loop (matching the existing noop guard), preventing a positive modifier transition (e.g., dipping Potion A) from poisoning disjoint parameterized modifier slots (Potions B–F).
   - Tracks `_episode_counter` in `OperatorSubstrate`: re-seeds episodic `kcode[sid]` per episode (`seed + ep_c * 997 + sid * 137 + vi * 31`) and deterministically re-seeds `DeltaHead` in pure episodic-rotation worlds (`not has_persistent_trans`) on `episode_reset()` so Episode $e-1$'s rotation weights never alias onto Episode $e$'s fresh codes.
   - Zeros `eu` in `DeltaHead` for `sl.is_episodic` slots (making episodic shifts strictly translation-invariant `DeltaHead(op_code, 0)` across all vertices rather than 1-shot overfitting to starting coordinates), weights episodic `d_loss` by `2.5` (with soft inverse-sqrt per-operator balancing `1 / sqrt(count)` so rare push/shift operators learn cleanly without amplifying `sigma=0.15` noise outliers), and triggers consolidation inside `observe()` (never inside `select_action()`) on `(signals.trial_reset and _ep_episodic_updates > 0)`, completed episodic probes, or `_ep_episodic_updates >= 5`.
2. **Relation-Only `(cf, cb)` Transpose Coupling & Redundant Consolidation Guard:**
   - Restricts `(cf, cb)` transpose regularization (`_apply_inverse_coupling`, `_consolidate_episodic_rel_graphs`, `_consolidate_action_transitions`) strictly to binary `kind == "relation"` slots so asymmetric `(focal, context)` action modes never have their operands transposed, while preserving full `inverse_pairs` discovery for `HyperoctahedralBelief` and macros.
   - Skips redundant zero-surprise episode-end consolidations once `consolidations >= 2`, `_surprises_since_consolidate == 0`, and `_ep_episodic_updates == 0`, preventing post-mastery `Views3` boundary drift (`UniformWall DoorKey` late surprise `<= 0.05`).
3. **Cut-Set Static-Wall Batch Screening, Exact `(L4)` Capacity Pruning & Single-Thread CPU Speedups (`<= 8.0 ms/step` P50):**
   - Deduplicates cut-set barriers by `b_sig` in `_plan_clear_barrier_and_reach` (prioritizing `ep_mutated_entities`), batch-screens `(b_ent, non_focal_disc_op)` through `Views3` (`p >= 0.25`) before launching recursive pre-image regression (rejecting 12+ static 3-attribute walls in `~0.1 ms` instead of `197k` inference calls), and adds an orientation-sweep fallback when stepping onto a freshly mutated barrier whose facing direction is unlearned.
   - Adds exact `(L4) SimplexCapacity` pruning in `_plan_preimage_recursive`: when `goal.kind == "edge_present"` and `cap <= 1`, skips counterfactual held-tool wavefront search immediately (`OrientedPrompt8 (pickup)` `16.03 ms -> 0.59 ms` P50).
   - Adds an exact per-rollout `_predict_best_mode` memo cache in `verify_plan_neural_rollout`, batched `decode_snap_vals_batch` in `_compile_grid_kinematics`, `_push_ops_cache` + O(1) push-mode & axis-sign reachability pre-checks + early `K^2`-tube exit in `_plan_push_cont_target`, non-focal proximity gating on `run_1step`, and squared-distance `_find_entity_at_delta` (aligned to `substrate.py`'s `min(0.65, max(0.35, 3.8 * sqrt(r_sq)))` noise tolerance).

---

## 3. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 3.1 Dimensions, Ranks, Update Cadence & Solver Bounds

- **Neural Operator Core (`DynamicViews3Core`, `experiments/phase_f_core.py`):**
  - `3` prequential views (`lin_0, nl_0, lin_1`), `d = 64`, `K = 4`, `H = 32`, `pz = 48`, `ctx_dim = 48`, `delta_dim = 6`, numeric dtype `float32`.
  - `ContextCombinerAndDeltaHead`: `W_v (64->64)`, `W_h (64->64)`, `W_c (48->64)`, `DeltaHead (128->64->6)`, `SnapHead (128->64->64)`, `float32`.
  - `DAVI` `DistanceMLP`: `128 -> 96 -> 48 -> 1`, `float32`.
- **Perceptual Filter:** `N_max = 64` entity slots, EMA noise smoothing `ema_alpha = 0.25`, bias-corrected $\hat{\sigma}_{\text{obs},b}^2$, sub-grid noise filter (`< 0.60`), noise-scaled translation slot merging (`max(0.65, 3.8 * sqrt(2 * sigma_obs_sq))`), and continuous-episode trial-reset boundary detector.
- **Training Schedule:** `online_lr = 0.30`, `laplace_prior_prec = 64.0`, `beta_lcb = 1.15`; consolidation replay `20` AdamW steps at `lr = 0.018` on `done` (when `consolidations < 2` or surprises/episodic updates occurred), every `6` surprises, early episodic `trial_reset`, or completed episodic probes; `CLUTRR` `65` AdamW steps at `lr = 0.025`.
- **Planner & Explorer Bounds:**
  - Grid wavefront cap: `max_wavefront_nodes = 512`, `horizon <= 28`, orientation-invariant `_compile_grid_kinematics` cache with batched `decode_snap_vals_batch`.
  - Pose-aware push A\* cap: `<= 64` `(o_pos, f_pos, f_dir)` expansions, single multi-goal pose BFS (`depth <= 14`) per expansion, cached `_push_ops_cache`, `<= 2` rollout verification attempts (early exit on `K^2`-tube rejection).
  - Cut-set barrier screen: deduplicated by signature, single batched `Views3` pre-screen (`p >= 0.25`) before recursive pre-image regression.
  - Reachability flood-fill cap: `<= 384` visited `(pos, dir)` states (`~0.03 ms` pure-integer BFS).
  - Continuous `maximize_reward` beam search: depth `<= 3`, beam width `<= 12`, vectorized over `|B_m|` (`|B_2| = 8`, `|B_3| = 48`).
  - Meta-relation saturation: bit-packed `uint64` Horn closure + confidence-weighted tropical composition (`max_rounds = 10`).

### 3.2 Theoretical Time & Storage Complexity

| Phase | Algorithm | Time Complexity | Peak Workspace |
|---|---|---|---|
| **Construction** | Random seeded init (`3` views + `g_phi`/`DeltaHead`/`SnapHead`/`DAVI`) | $O(V H d^2)$ (`V=3`) | $O(V H d^2)$ (`~1.76 MiB`) |
| **Online Update (`observe`)** | Trial-reset check + basis projection + 1-step `kcode`/`DeltaHead`/`SnapHead` SGD + Laplace & Kalman + cache compile | $O(V (K H d^2 + H d^2) + N d_b)$ (`< 1.5 ms` CPU) | $O(V K d^2)$ (`~0.5 MiB`) |
| **Consolidation Replay** | Stratified per-slot AdamW over `U` active slots (`S=20`, batch `B_s <= 32 U`, inverse-sqrt `DeltaHead` balance) + `DAVI` | $O(S \cdot V \cdot (U K H d^2 + B_s K d^2))$ | $O(B_s K d^2)$ (`~5 MiB` autograd) |
| **Meta-Relation Discovery** | Bit-packed `uint64` slate multiply (`m <= 64`) + episodic 2-pass `Views3` probe composition + Lloyd Yoneda clustering | $O(R^2 m^2 + P_2 V K d^2 + 15 J N R)$ | $O(R m^2)$ (`< 0.5 MiB`) |
| **Inference (`select_action`)** | Fused `3N` float32 NumPy BLAS `Views3` + cached kinematics/push-ops/rollout memo + batched barrier screen + wavefront (`<= 512`) / pose push A\* (`<= 64`) + deduplicated `K^2` tube | $O(W_{\text{exp}} + U_{\text{uniq}} V (K d^2 + H d^2))$ | $O(W_{\text{exp}})$ (`< 0.3 MiB`) |

### 3.3 Persistent vs. Replay vs. Ephemeral Storage Accounting

Measured on a fresh `TrainedOperatorAgent` (`HOP2` uncompressed binary `float32`):

- **Persistent Learned Weights (`export_persistent_state`, uncompressed `HOP2`):**
  - `DynamicViews3Core` shared basis `B` (`3 * 32 * 64 * 64 * 4 B`): `1,572,864 B` (`1.50 MiB`)
  - `SensoryFrobeniusAdapter` (`3` views, `pz=48, d=64`): `66,816 B`
  - `ContextCombinerAndDeltaHead` (`W_v, W_h, W_c, DeltaHead, SnapHead`): `130,072 B`
  - `DAVI` `DistanceMLP`: `68,356 B`
  - `kcode`/`kbias`/`view_weights` + slot covariances: `~3.1 KB`/active slot
  - **Total fresh uncompressed persistent checkpoint:** **`1,841,738 B` (`1.756 MiB`, strictly `< 5,242,880 B` 5 MiB cap)**; raw transitions, episodic story graphs, and optimizer states are **NOT** serialized (`0 B` disk footprint).
- **In-RAM Replay Buffers (not serialized):** bounded `slot_pos_replay`/`slot_neg_replay` (`<= 24` items/slot), `transition_replay` (`<= 512` items), `davi_replay` (`<= 512` pairs), `episodic_rel_graphs` (CLUTRR training episodes only).
- **Optimizer State:** transient local `AdamW` per consolidation call (`~3.6 MiB` peak temporary RAM, freed immediately).

---

## 4. Evaluation Suite, Mandatory Ablations & Pre-Committed Pass Bars (`seed 526` Smoke)

### 4.1 Unseen Evaluation Suite
1. `Alien-H1a` (`BoxPush` 6×6 & `AlchemyCraft`, `8` eps each) via `alien_h1a_adapter.py`;
2. Official untouched `SymbolicAlchemy` (`6` eps × `10` trials, eval on eps `3–6`) via `symbolic_alchemy_adapter.py`;
3. `MiniGrid/BabyAI` Structural (`DoorKey-5x5`, `Unlock`, `8` eps each) & Prompt (`GoToObj-v0`, `GoToLocal-v0`, `PickupLoc-v0`, `16` eps each) via `babyai_adapter.py`;
4. `CLUTRR` clean graph (`train`: up to `500` `k=2` + `500` `k=3` isolated episodes; `test`: stratified `50` per `k in {3, 4, 5, 6}` = `200` eval episodes) via `clutrr_graph_adapter.py` using the **exact same frozen `src/trained_core/`**;
5. `NoisySensoryScrambler(sigma=0.15)` track on `DoorKey-5x5`, `BoxPush`, and `GoToObj-v0`; plus discrete `RelStateScrambler` invariance audit and `< 5 MiB` uncompressed round-trip SHA audit.

### 4.2 Mandatory Comparators & Ablations
1. `trained_core_full`
2. `untrained_random_weights_core` (`freeze_weights=True`, running full neural inference/planning/exploration without updates, verified `inference_calls > 0` on ALL tracks including `SymbolicAlchemy`)
3. `no_meta_relation_discovery` (`enable_meta_relations=False`)
4. `h1a_v2_neurosymbolic_baseline` (`src/general_core/`, frozen `SHA e3c3f115...`)
5. `no_epistemic_prefix_1step_only` (`enable_two_part_prefix=False`)
6. `iid_tube_no_reset_envelope` (`enable_k2_and_reset_envelope=False`)
7. `random_legal` & Domain Oracles

### 4.3 Pre-Committed Smoke Pass Bars (`seed 526` Stop-Gate)
1. **Training & Meta-Relation Proof:**
   - `trained_core_full` beats `untrained_random_weights_core` by `>= +0.40` across tasks (with `untrained` executing real `Views3` inference on every track);
   - `CLUTRR` stratified unseen `k=3..6` accuracy `>= 0.85`, beating `no_meta_relation_discovery` by `>= +0.25`;
   - Discovers `>= 2` verified inverse/antipodal operator pairs ($\rho_{\text{inv}}$) online on `SymbolicAlchemy` / `MiniGrid`.
2. **Unseen Interactive Competence:**
   - `DoorKey-5x5`, `Unlock`, `AlchemyCraft` late solve `>= 0.70`;
   - `BoxPush` late solve `>= 0.60`; `SymbolicAlchemy` eval reward `>= 165.0` (`>= 60%` oracle);
   - `PickupLoc` late solve `>= 0.60`, `GoToObj` / `GoToLocal` `>= 0.75`.
3. **Noise Resilience, Invariance, Latency & Budget:**
   - `NoisySensoryScrambler(sigma=0.15)` retains `>= 80%` of clean solve rate;
   - Discrete `RelStateScrambler` delta `<= 0.02`;
   - Late surprise rate `<= 0.05`, P50 single-thread CPU `select_action` latency `<= 8.0 ms/step`, complete uncompressed checkpoint `< 5,242,880 B` with exact round-trip SHA match.
4. **Stop-Gate & Receipts:**
   - Deterministic scientific receipt: `reports/phase-h-op-v4-smoke.json.gz` (`mtime=0`).
   - Separate nondeterministic runtime receipt: `reports/phase-h-op-v4-smoke-runtime.json` (`git_at_start.dirty == false` and `git_at_end.dirty == false`).
   - **STOP after `seed 526` smoke** for full review before touching confirmation seeds `736–740`.
