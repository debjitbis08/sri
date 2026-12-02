# Phase H-Op-v5 Contract — Single-Pass Close-Out of the Single-Domain Trained-Operator Baseline

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `21/21` unit tests (`tests/test_trained_core_dev.py` broadened Dev-v1/v2/v3/v4/v5 suite + `tests/test_general_core_dev.py` + `tests/test_phase_h1a_adapters_and_freeze.py`) passed `100%` on Dev worlds ONLY without reading or modifying `experiments/adapters/`.
> **Seed Policy & Strict Stop-or-Confirm Gate:** Dev Smoke = **`seed 527`** ONLY (historical receipts `reports/phase-h-op-smoke.*` [seed 523], `reports/phase-h-op-v2-smoke.*` [seed 524], `reports/phase-h-op-v3-smoke.*` [seed 525], and `reports/phase-h-op-v4-smoke.*` [seed 526] remain strictly untouched). Reserved confirmation seeds **`736, 737, 738, 739, 740`** may ONLY be executed if **every** pre-committed `seed 527` smoke bar passes without post-smoke edits to `src/trained_core/`. If **any** `seed 527` smoke bar fails, execution **STOPS IMMEDIATELY** without touching `736–740`.
> **Historical Freeze Integrity:** `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, `9` files), `README.md`, all four `experiments/adapters/*` files, and all frozen Phase A–G / H.1a / H-Op v1–v4 artifacts remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/trained_core/` SHA-256 manifest:
- `__init__.py` (`93` LOC): `c94b07f35183744f2d7a991439a2f66ec0caa99b4c1f2f42654380b896d23457`
- `agent.py` (`601` LOC): `4793e7c68ccda5c6d0cb1099ba43885e0803a6b279863c0cc4efe458757a55a6`
- `explorer.py` (`822` LOC): `8cb538b8352106e1a4121ea9cb8320f2eeb01b12699c428a330d20b601857fa2`
- `grounder.py` (`680` LOC): `da99b0f7c3f8eed213d74d4f757cbc6c8c7c681b1bd4fecb0f07d81556ca9d06`
- `meta_relations.py` (`946` LOC): `e418e2c93304b57d3d6aaf2f535f4949ad753469ee352844763135fe3aa9f024`
- `planner.py` (`3,092` LOC): `8409e4fad6f2ec9378447ff1ee7607283730fc9facd4acba8c7cf07931184031`
- `substrate.py` (`4,023` LOC): `102d573c3a13b269932b8f1194d264a66570b809f064d9189714979d23ea70f5`

---

## 2. Prior Work

A full dated literature review for Phase H-Op-v5 is recorded in [`docs/prior-work.md`](prior-work.md) under **Phase H-Op-v5 (2026-12-02)**. Summary of established correspondences, predictions, and failure modes:
- **Planner/verifier optimism consistency (R-max / Dyna / PETS):** Brafman & Tennenholtz (2002) and Sutton (1991) establish that optimism-in-the-face-of-uncertainty must be consistent between search and transition-model verification; an optimistic graph search paired with a pessimistic neural rollout verifier (Chua et al., 2018) suffers model-exploitation/rejection deadlocks on unvisited goal signatures—precisely the `seed 526` `DoorKey-5x5` failure (`p_hat = 0.022 < 0.35`, `587` rollout rejections).
- **Matched MLP transition model vs. shared bilinear relational operators:** Adding `simple_learned_transition_baseline` (`SimpleMLPTransitionCore`, matched width `d = 64`) corresponds to ER-MLP (Dong et al., 2014) / Dyna MLP transition models, whereas `DynamicViews3Core` corresponds to a multi-view shared-basis RESCAL-style bilinear operator bank (Nickel et al., 2011; Yang et al., 2015) with explicit $(c_f, c_b)$ transpose structure. Prior theory predicts that on single-domain grid tasks where the same planner supplies wavefront/preimage/barrier search, the MLP transition model can be competitive with `Views3` (so we explicitly do NOT handicap it), whereas on multi-hop compositional relational generalization (`CLUTRR` `k=2,3 -> k=3..6`), shared bilinear composition + algebraic transpose should strongly outperform an unstructured MLP without `B_h` or $M_r^\top$.

---

## 3. Phase H-Op-v5 Architectural Remediation & New Baseline Summary

Phase H-Op-v4 (`seed 526`) passed `CLUTRR` (`0.965`), `SymbolicAlchemy` (`186.50`, `67.1%` oracle), `AlchemyCraft` (`1.00`), `Unlock` (`1.00`), `BoxPush` (`0.75` clean / `1.00` noisy), `GoToObj` (`1.00`), `GoToLocal` (`0.875`), `PickupLoc` (`0.75`), and noisy `DoorKey-5x5` (`1.00`), leaving three defects plus one missing isomorphic baseline. All four items were implemented strictly inside `src/trained_core/` and `experiments/phase_h_op_contract.py` and verified on Dev-v5 worlds first:

1. **Optimism Alignment in `verify_plan_neural_rollout` (`src/trained_core/planner.py`):**
   - When a 0-arg translation step lands on an entity `fe_r` whose signature is unrefuted (`sig not in blocked_move_sigs` and `sig not in passable_move_sigs`) **and** whose destination coordinate satisfies a focal `cont_target` goal literal, `verify_plan_neural_rollout` evaluates that step under a shallow copy of the simulated state omitting `fe_r` (matching `_wavefront_coord_grid`'s optimism prior) while still executing full `Views3` / `SimpleMLP` inference (`untrained_random_weights_core` continues to run full inference and fail near chance).
2. **Verified Episodic `inverse_pairs` Preservation Across Resets (`src/trained_core/meta_relations.py`, `src/trained_core/agent.py`):**
   - Tracks `peak_inverse_pairs` updated at the end of `discover_all()` and persisted in `to_meta_dict()` / `load_meta_dict()`, reporting `max(len(inverse_pairs), peak_inverse_pairs)` in `meta_counts["inverse_pairs"]` (plus `active_inverse_pairs` for active episode state) while keeping per-episode `HyperoctahedralBelief` pairings strictly isolated across resets.
   - Fixes `import_binary()` / `import_persistent_state()` to clear ephemeral runtime buffers without re-seeding imported episodic weights/counters, preserving exact round-trip SHA-256 on episodic checkpoints.
3. **Single-Thread CPU Latency (`<= 8.0 ms/step` P50) & Residual Surprise (`<= 0.05`):**
   - Precomputes contiguous `M_T_flat` `(R, D, K*D)` in `DynamicViews3Core` and executes grouped-by-`slot_id` zero-copy BLAS SGEMM in `predict_modes_batch` (eliminating per-call `N * 64 KB` stack copies that caused L3 thrashing).
   - Adds strong-reference `_kin_slot_cache`, per-`SlotState` `_sig_cache` / `_facing_cache`, precomputed `occ_sig_at`, `_snap_decode_cache`, `run_1step` mode-kind pre-filtering, and `rollout_prefix` caching in `_plan_preimage_recursive`.
   - Aligns pure focal self-overwrite context (`z_v = 0, z_ctx[5:8] = 0, z_ctx[10:16] = 0`) between `observe_transition` and `_predict_best_mode` / `_compile_grid_kinematics`, and tracks `best_dval` orientation in `_plan_preimage_recursive` Step C (`target_dir` fallback on `adjacent_only=True`).
   - Caps default runner parallelism at `--workers 3` (on 6 physical cores) so physical-core / L3 oversubscription does not distort P50 latency measurements.
4. **Matched Simpler Learned Transition Baseline (`simple_learned_transition_baseline`, `core_type="simple_mlp"`):**
   - Implemented cleanly inside `src/trained_core/substrate.py` as `SimpleMLPTransitionCore` (`d = 64`, `op_dim = 64`): replaces `DynamicViews3Core`'s 3-view shared bilinear `{B_h}` basis + `(cf, cb)` transpose with matched-width 2-layer MLPs (`sens_fc1/2: 48->64->64`, `app_fc1/2: 304->64->1` scoring `(E_u, E_v, E_h, z_ctx, op_emb)`, `rel_fc1/2: 192->64->1` scoring `(E_u, E_v, rel_emb)`, `step_fc1/2: 129->64->64` for 2-hop episodic propagation; zero shared `d x d` bilinear basis `B_h`, zero algebraic $M_r^\top$).
   - Paired with the **exact same** perceptual filter, `ContextCombinerAndDeltaHead`, `DAVI`, `TwoPartEpistemicExplorer`, `MetaRelationEngine`, `TrainedOperatorPlanner`, online SGD + consolidation replay budget, and `HOP2` `< 5 MiB` exact round-trip serialization. Unhandicapped and evaluated across all interactive, prompt, and `CLUTRR` suites.

---

## 4. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 4.1 Dimensions, Ranks, Update Cadence & Solver Bounds

- **Neural Operator Core — `views3` (`DynamicViews3Core`):**
  - `3` prequential views (`lin_0, nl_0, lin_1`), `d = 64`, `K = 4`, `H = 32`, `pz = 48`, `ctx_dim = 48`, `delta_dim = 6`, `float32`.
- **Neural Operator Core — `simple_mlp` (`SimpleMLPTransitionCore`):**
  - Matched width `d = 64`, `op_dim = 64`, `pz = 48`, `ctx_dim = 48`, `float32`: 2-layer GELU MLPs (`sens`: `48->64->64`, `app`: `304->64->1`, `rel`: `192->64->1`, `step`: `129->64->64`), plus per-entity `E_table (N_e, 64)` and per-slot `op_emb (R, 64)` + `op_bias (R,)`.
- **Shared Heads & Planner Bounds (identical for both `views3` and `simple_mlp`):**
  - `ContextCombinerAndDeltaHead` (`130,072 B`), `DAVI` `DistanceMLP` (`68,356 B`), `N_max = 64` entity slots, `online_lr = 0.30`, `laplace_prior_prec = 64.0`, `beta_lcb = 1.15`, consolidation `20` AdamW steps at `lr = 0.018` (`CLUTRR`: `65` AdamW steps at `lr = 0.025`), wavefront `<= 512` nodes / horizon `<= 28`, pose push A\* `<= 64` expansions, reachability flood-fill `<= 384` states, continuous beam depth `<= 3` / width `<= 12`, Horn closure `max_rounds = 10`.

### 4.2 Theoretical Time & Storage Complexity

| Phase | `views3` (`DynamicViews3Core`) | `simple_mlp` (`SimpleMLPTransitionCore`) | Peak Workspace |
|---|---|---|---|
| **Construction** | $O(V H d^2)$ (`V=3`, `~1.76 MiB`) | $O(d \cdot (p_z + d + d_{\text{ctx}}))$ (`~0.39 MiB`) | `1.76 MiB` (`views3`) / `0.39 MiB` (`simple_mlp`) |
| **Online Update (`observe`)** | $O(V (K H d^2 + H d^2) + N d_b)$ | $O(d_{\text{in}} d + N d_b)$ (`d_in = 304`) | `~0.5 MiB` |
| **Consolidation Replay** | $O(S \cdot V \cdot (U K H d^2 + B_s K d^2))$ | $O(S \cdot B_s \cdot d_{\text{in}} d)$ | `~5 MiB` autograd |
| **Meta-Relation Discovery** | $O(R^2 m^2 + P_2 V K d^2 + 15 J N R)$ | $O(R^2 m^2 + P_2 d_{\text{in}} d + 15 J N R)$ | `< 0.5 MiB` |
| **Inference (`select_action`)** | Grouped zero-copy SGEMM $O(W_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | Batched MLP $O(W_{\text{exp}} + U_{\text{uniq}} d_{\text{in}} d)$ | `< 0.3 MiB` |

### 4.3 Persistent vs. Replay vs. Ephemeral Storage Accounting

Measured on fresh `TrainedOperatorAgent` checkpoints (`HOP2` uncompressed binary `float32`, cap `< 5,242,880 B` = `5 MiB`):

| Component | `trained_core_full` (`views3`) | `simple_learned_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Core weights (`B` + `SensoryFrobeniusAdapter` vs. `sens/app/rel/step` MLPs) | `1,639,680 B` (`1,572,864 B` basis + `66,816 B` sens) | `207,112 B` (`sens 29,184 B` + `app 78,340 B` + `rel 49,668 B` + `step 49,920 B`) |
| `ContextCombinerAndDeltaHead` (`W_v, W_h, W_c, DeltaHead, SnapHead`) | `130,072 B` | `130,072 B` |
| `DAVI` `DistanceMLP` (`128->96->48->1`) | `68,356 B` | `68,356 B` |
| Per-slot metadata/codes (`HOP2` header + empty tables) | `3,711 B` (`~3.1 KB`/active slot) | `3,481 B` (`~0.5 KB`/active slot) |
| **Total fresh uncompressed `HOP2` checkpoint** | **`1,841,819 B` (`1.7565 MiB`)** | **`409,021 B` (`0.3901 MiB`)** |
| In-RAM replay buffers (NOT serialized) | `0 B` disk (`<= 24`/slot pos/neg, `<= 512` trans/DAVI) | `0 B` disk (identical buffers) |
| Optimizer state (transient local `AdamW`, NOT serialized) | `0 B` disk (`~3.6 MiB` transient RAM) | `0 B` disk (`~1.2 MiB` transient RAM) |

### 4.4 Cumulative Selection & Tuning Cost Accounting (`v1–v5` Smoke Iterations)

Per `docs/computation-reporting.md`, all prior smoke iterations used to identify and remediate architectural defects before confirmation are accounted explicitly alongside the upcoming `v5` smoke and confirmation runs:

| Iteration | Smoke Seed | Receipt File | Workers | Wall Time (s) | Aggregate Worker CPU (s) | Max Worker RSS (KiB) | Outcome |
|---|---:|---|---:|---:|---:|---:|---|
| Phase H-Op v1 | `523` | `reports/phase-h-op-smoke-runtime.json` | `6` | `883.74` | `3,898.78` | `434,324` | Stopped (harness + core defects identified) |
| Phase H-Op v2 | `524` | `reports/phase-h-op-v2-smoke-runtime.json` | `6` | `323.75` | `1,685.67` | `530,136` | Stopped (`CLUTRR` + `BoxPush` + `DoorKey` fixes) |
| Phase H-Op v3 | `525` | `reports/phase-h-op-v3-smoke-runtime.json` | `6` | `301.17` | `1,589.81` | `519,296` | Stopped (`SymbolicAlchemy` + latency fixes) |
| Phase H-Op v4 | `526` | `reports/phase-h-op-v4-smoke-runtime.json` | `6` | `270.77` | `1,262.65` | `521,756` | Stopped (`DoorKey` goal optimism + `inverse_pairs` + latency) |
| **Subtotal v1–v4** | `523–526` | `4` frozen smoke receipts | `6` | **`1,779.43`** | **`8,436.91`** | `530,136` | Pre-v5 cumulative smoke cost |
| Phase H-Op v5 Smoke | `527` | `reports/phase-h-op-v5-smoke-runtime.json` | `3` | *TBD* | *TBD* | *TBD* | Strict confirmation gate |
| Phase H-Op v5 Confirm | `736–740` | `reports/phase-h-op-v5-confirm-runtime.json` | `3` | *TBD* | *TBD* | *TBD* | Run **only** if all `seed 527` bars pass |

---

## 5. Evaluation Suite, Mandatory Comparators & Strict Stop-or-Confirm Gate

### 5.1 Unseen Evaluation Suite
1. `Alien-H1a` (`BoxPush` 6×6 & `AlchemyCraft`, `8` eps each) via `alien_h1a_adapter.py`;
2. Official untouched `SymbolicAlchemy` (`6` eps × `10` trials, eval on eps `3–6`) via `symbolic_alchemy_adapter.py`;
3. `MiniGrid/BabyAI` Structural (`DoorKey-5x5`, `Unlock`, `8` eps each) & Prompt (`GoToObj-v0`, `GoToLocal-v0`, `PickupLoc-v0`, `16` eps each) via `babyai_adapter.py`;
4. `CLUTRR` clean graph (`train`: up to `500` `k=2` + `500` `k=3` isolated episodes; `test`: stratified `50` per `k in {3, 4, 5, 6}` = `200` eval episodes) via `clutrr_graph_adapter.py`;
5. `NoisySensoryScrambler(sigma=0.15)` track on `DoorKey-5x5`, `BoxPush`, and `GoToObj-v0`; discrete `RelStateScrambler` invariance audit; and `< 5 MiB` uncompressed round-trip SHA audit for both `trained_core_full` (`views3`) and `simple_learned_transition_baseline` (`simple_mlp`).

### 5.2 Mandatory Comparators & Ablations
1. `trained_core_full` (`DynamicViews3Core`, `core_type="views3"`)
2. `simple_learned_transition_baseline` (`SimpleMLPTransitionCore`, `core_type="simple_mlp"`, matched width `d = 64`, same planner/explorer/filter/replay)
3. `untrained_random_weights_core` (`freeze_weights=True`, executing full inference on every track, `inference_calls > 0`)
4. `no_meta_relation_discovery` (`enable_meta_relations=False`)
5. `h1a_v2_neurosymbolic_baseline` (`src/general_core/`, frozen `SHA e3c3f115...`)
6. `no_epistemic_prefix_1step_only` (`enable_two_part_prefix=False`)
7. `iid_tube_no_reset_envelope` (`enable_k2_and_reset_envelope=False`)
8. `random_legal` & Domain Oracles

### 5.3 Pre-Committed Smoke Pass Bars (`seed 527`) & Strict Stop-or-Confirm Rule
1. **Training & Meta-Relation Proof:**
   - `trained_core_full` beats `untrained_random_weights_core` by `>= +0.40` across tasks (with `untrained` executing `inference_calls > 0` on every track);
   - `CLUTRR` stratified unseen `k=3..6` accuracy `>= 0.85` AND beats `no_meta_relation_discovery` by `>= +0.25`;
   - Discovers `>= 2` verified inverse/antipodal operator pairs ($\rho_{\text{inv}}$) online on `SymbolicAlchemy` / `MiniGrid`.
2. **Unseen Interactive Competence:**
   - `DoorKey-5x5`, `Unlock`, `AlchemyCraft` late solve `>= 0.70`;
   - `BoxPush` late solve `>= 0.60`;
   - `SymbolicAlchemy` eval reward `>= 165.0` (`>= 60%` oracle);
   - `PickupLoc` late solve `>= 0.60`; `GoToObj` and `GoToLocal` late solve `>= 0.75`.
3. **Noise Resilience, Invariance, Latency & Storage Budget:**
   - `NoisySensoryScrambler(sigma=0.15)` retains `>= 80%` of clean solve rate;
   - Discrete `RelStateScrambler` delta `<= 0.02`;
   - Clean late surprise rate `<= 0.05`;
   - Uncontended single-thread CPU P50 `select_action` latency `<= 8.0 ms/step` on every track;
   - Complete uncompressed checkpoint `< 5,242,880 B` (`5 MiB`) with exact round-trip SHA match for both `views3` and `simple_mlp`.
4. **Strict Stop-or-Confirm Gate:**
   - **IF ANY `seed 527` smoke bar fails:** **STOP IMMEDIATELY.** Do **NOT** execute confirmation seeds `736–740` and do **NOT** modify `src/trained_core/` post-smoke; report exact `seed 527` receipts and halt.
   - **IF ALL `seed 527` smoke bars pass:** Commit the `seed 527` smoke receipts so `git_at_start.dirty == false`, then execute the one-time reserved 5-seed confirmation (`seeds 736, 737, 738, 739, 740`) via `--mode confirm --workers 3`, verify `git_at_end.dirty == false`, and record full 5-seed results (mean/std/min-max, honest `views3` vs. `simple_mlp` comparison, runtime/memory tables, and cumulative `v1–v5` compute accounting) in `docs/phase-h-op-v5-results.md`.
