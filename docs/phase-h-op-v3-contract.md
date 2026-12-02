# Phase H-Op-v3 Contract — Trained Operator Core, Meta-Relation Discovery & Uncertain Composition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `19/19` unit tests (`tests/test_trained_core_dev.py` broadened Dev-v1/v2/v3 suite + `tests/test_general_core_dev.py` + `tests/test_phase_h1a_adapters_and_freeze.py`) passed `100%` on Dev worlds ONLY without reading or modifying `experiments/adapters/`.
> **Seed Policy:** Dev Smoke = **`seed 525`** ONLY (historical `seed 523` HOLD receipts `reports/phase-h-op-smoke.*` and `seed 524` HOLD receipts `reports/phase-h-op-v2-smoke.*` remain strictly untouched). Confirmation seeds **`736–740`** are **strictly reserved** and MUST NOT be run until `seed 525` smoke results are reviewed.
> **Historical Freeze Integrity:** `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, `9` files), `README.md`, all four `experiments/adapters/*` files, and all frozen Phase A–G / H.1a / H-Op v1 & v2 artifacts remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase H-Op-v3 Core** | `src/trained_core/` | `7` `.py` files | `90ac6e186f2fca2826732c41f6bd0ed30f0b47fe6e1e68b00019c00c3625647d` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/trained_core/` SHA-256 manifest:
- `__init__.py`: `c94b07f35183744f2d7a991439a2f66ec0caa99b4c1f2f42654380b896d23457`
- `agent.py`: `3a750b7c2764e0c52dfc1f9d20a8c8a8763f8ee39ac5eb8fe6b4d6ea37ecd5d3`
- `explorer.py`: `8cb538b8352106e1a4121ea9cb8320f2eeb01b12699c428a330d20b601857fa2`
- `grounder.py`: `da99b0f7c3f8eed213d74d4f757cbc6c8c7c681b1bd4fecb0f07d81556ca9d06`
- `meta_relations.py`: `b69ae9fa21a95882b8d4aa01dc20d453a0f4e659cabc3b966ec5ba0121a86ea4`
- `planner.py`: `47469b6cb2116773ca4f3bcdbea240e3db9afb622bd82b4d8b777a03b6676406`
- `substrate.py`: `3bbebddd15ecd939791c920365b7cc2eaba4e00dfd359c2b8d29cf4799f1edb1`

---

## 2. Phase H-Op-v3 Architectural Remediation Summary (Domain-General Fixes over v2)

All four remaining `seed 524` failure modes (plus P50 latency / surprise overflows) were first reproduced on four new Dev-v3 worlds (`RotatedCubeStopWorld(continuous_episode=True, force_first_neg=True)`, `VectorShiftPushWorld(oriented=True)`, `VectorShiftGridWorld(occlude_on_overlap=True)`, and `OrientedPrompt8World`) and resolved purely inside `src/trained_core/`:

1. **Multi-Trial Continuous Episodes, `HyperoctahedralBelief` Polarity Confidence & Honest Untrained Inference:**
   - Exempts `maximize_reward` tasks from `probe_risk_budget` so an initial negative harvest never permanently deadlocks `HyperoctahedralBelief`; actively gathers diverse calibration harvests while `persistent_obs_count < 4` and auto-probes an unseen 0-arg action when all remaining entities look negative so `stop_canon_acts` is discovered online.
   - Detects continuous-episode inter-trial reset boundaries (`done=False` with `>= 2` unrelated non-focal entity spawns/jumps) inside `observe_transition`: preserves `reward_canon_acts`, `stop_canon_acts`, and `HyperoctahedralBelief.observe_reward` while skipping spurious transition/surprise training across resets and clearing stale cached plans.
   - Replaces `max(probs) >= 0.45` with permutation-invariant `top_corner_confidence() >= 0.55` (summing posterior mass across the `d!` axis permutations sharing the MAP top-corner sign class), fixing locked-out `persistent_bonus` refinement on symmetric cubes (`1/3! = 0.167`).
   - Removes the `unseen_act_ids` early return in `select_unprobed_episodic_modifier` so `untrained_random_weights_core` executes real `DynamicViews3Core` inference on `SymbolicAlchemy` (`inf > 0`), and deduplicates 2-arg combinatorial actions by `(canon_act, modifier_sig, arity)` in cold-start (`216 -> <= 12` queries).
2. **Pose-Aware Compound Push Planning, Probing & Rollout Disambiguation:**
   - Extracts shared cached `_compile_grid_kinematics` (keyed without `orient_attr` so turns never invalidate the cache) and upgrades `_plan_push_cont_target` to search over `(o_pos, f_pos, f_dir)` with batched `Views3` push evaluation across all `known_dirs` and multi-goal pose BFS over `(pos, dir)`.
   - Restricts `passable_move_sigs` strictly to 1-entity translations (`len(sl.translation_roles) <= 1`) so pushed crates are never mistaken for passable tiles; enforces front-alignment + displacement consistency on `trans_multi` under observation noise; sends tighter mutual-exclusion negatives (`p > 0.10`) and disambiguates `trans_multi` vs. 1-entity free-move modes inside `_predict_best_mode`.
   - Generalizes push probing across all directional modes of multi-direction move actions (`n_single >= 2`, confirming each push direction to `n_pos >= 2` with per-episode `_probed_push_dirs` tracking).
3. **Spatial Cell-Occlusion vs. Parameterized Consumption & Noise Jitter Filtering:**
   - Never sets `consumes_arg = True` or `alive_del_roles = ('adj_front',)` for 0-arg focal spatial translations on `coord_fibers`; ignores spatial occlusion `alive_del` in `_delta_log_likelihood`; restricts the noop `consumes_arg` skip in `observe_transition` strictly to parameterized modifier slots (`token_sig is not None`); and ignores sub-grid Gaussian sensor jitter (`< 0.60` when `sigma_obs_sq > 1e-4`).
   - Never attempts to clear an already-passable (`passable_move_sigs`) barrier or mutate a barrier into a known-blocked (`blocked_move_sigs`) state, and lowers `passable_by_slot_sig` to `0.20` for empirically passable signatures.
4. **0-Arg `drop` Context Unpoisoning, Cell-ID Re-Indexing, Deduplicated Union Bound & Facing-Gated `"adjacent"` Goals:**
   - Restricts `v_override` on 0-arg spatial operators strictly to entities spatially present in `prev_slot` (`pres > 0.5`), preventing the held item from poisoning `drop` context (`z_v = 0, z_ctx[5] = 0.0` on empty front cell); unifies cell-indexed entity re-indexing (`del_rels` + `alive_del` held + matching spatial `alive_add`) into `pres_add = True, alive_del_roles = ()`; drops items at `focal_pos + facing_delta` in `_simulate_slot_step`; and tries 0–3 orientation turns to face an empty cell when freeing `(L4)` capacity.
   - Deduplicates shared-operator applicability failure per unique mode `mid` (`sum_m max_{t: m_t=m}(1 - p_lcb_t)`) inside `propagate_correlated_tube` while fully preserving the correlated $K^2$ epistemic variance (`sum_m L_m^2 * theta_var_m`) vs. `iid_tube_no_reset_envelope` divergence.
   - Plans `"adjacent"` prompt goals with `require_facing=True` when turn actions exist, tightens `_prompt_candidate_satisfied` to strict cardinal adjacency (`norm - 1 <= 0.25`) + facing alignment, and avoids eliminating active prompt candidates mid-plan.
5. **Single-Thread CPU Latency Optimizations (`<= 8.0 ms/step` P50):**
   - Strips `orient_attr` from `_compile_grid_kinematics`'s cache key; fuses `(Z_u, Z_v, Z_h)` into a single `3N` batched view projection in `predict_modes_batch`; caches `encode_action_context` by `expected_delta` inside `_predict_best_mode`; gates `run_1step` on local proximity for `disc_eq`/`edge_present`; runs a fast cached-kinematics reachability flood-fill (`~0.03 ms`) in both `TwoPartEpistemicExplorer` and `_plan_preimage_recursive` (skipping sealed rooms and unprobed-empty Stage-B tools before wavefront search); and hoists/caches direct & tool navigation in `_plan_preimage_recursive`.

---

## 3. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 3.1 Dimensions, Ranks, Update Cadence & Solver Bounds

- **Neural Operator Core (`DynamicViews3Core`, `experiments/phase_f_core.py`):**
  - `3` prequential views (`lin_0, nl_0, lin_1`), `d = 64`, `K = 4`, `H = 32`, `pz = 48`, `ctx_dim = 48`, `delta_dim = 6`, numeric dtype `float32`.
  - `ContextCombinerAndDeltaHead`: `W_v (64->64)`, `W_h (64->64)`, `W_c (48->64)`, `DeltaHead (128->64->6)`, `SnapHead (128->64->64)`, `float32`.
  - `DAVI` `DistanceMLP`: `128 -> 96 -> 48 -> 1`, `float32`.
- **Perceptual Filter:** `N_max = 64` entity slots, EMA noise smoothing `ema_alpha = 0.25`, bias-corrected $\hat{\sigma}_{\text{obs},b}^2$, sub-grid noise filter (`< 0.60`), noise-scaled translation slot merging (`max(0.65, 3.8 * sqrt(2 * sigma_obs_sq))`), and continuous-episode trial-reset boundary detector.
- **Training Schedule:** Identical to v2 (`online_lr = 0.30`, `laplace_prior_prec = 64.0`, `beta_lcb = 1.15`; consolidation replay `20` AdamW steps at `lr = 0.018` every episode or `6` surprises; `CLUTRR` `65` AdamW steps at `lr = 0.025`).
- **Planner & Explorer Bounds:**
  - Grid wavefront cap: `max_wavefront_nodes = 512`, `horizon <= 28`, orientation-invariant `_compile_grid_kinematics` cache.
  - Pose-aware push A\* cap: `<= 96` `(o_pos, f_pos, f_dir)` expansions, single multi-goal pose BFS (`depth <= 18`) per expansion, `<= 3` rollout verification attempts.
  - Reachability flood-fill cap: `<= 384` visited `(pos, dir)` states (`~0.03 ms` pure-integer BFS).
  - Continuous `maximize_reward` beam search: depth `<= 3`, beam width `<= 12`, vectorized over `|B_m|` (`|B_2| = 8`, `|B_3| = 48`).
  - Meta-relation saturation: bit-packed `uint64` Horn closure + confidence-weighted tropical composition (`max_rounds = 10`).

### 3.2 Theoretical Time & Storage Complexity

| Phase | Algorithm | Time Complexity | Peak Workspace |
|---|---|---|---|
| **Construction** | Random seeded init (`3` views + `g_phi`/`DeltaHead`/`SnapHead`/`DAVI`) | $O(V H d^2)$ (`V=3`) | $O(V H d^2)$ (`~1.76 MiB`) |
| **Online Update (`observe`)** | Trial-reset check + basis projection + 1-step `kcode`/`DeltaHead`/`SnapHead` SGD + Laplace & Kalman + cache compile | $O(V (K H d^2 + H d^2) + N d_b)$ (`< 1.5 ms` CPU) | $O(V K d^2)$ (`~0.5 MiB`) |
| **Consolidation Replay** | Stratified per-slot AdamW over `U` active slots (`S=20`, batch `B_s <= 32 U`) + `DAVI` | $O(S \cdot V \cdot (U K H d^2 + B_s K d^2))$ | $O(B_s K d^2)$ (`~5 MiB` autograd) |
| **Meta-Relation Discovery** | Bit-packed `uint64` slate multiply (`m <= 64`) + episodic 2-pass `Views3` probe composition + Lloyd Yoneda clustering | $O(R^2 m^2 + P_2 V K d^2 + 15 J N R)$ | $O(R m^2)$ (`< 0.5 MiB`) |
| **Inference (`select_action`)** | Fused `3N` float32 NumPy BLAS `Views3` + cached kinematics/flood-fill + wavefront (`<= 512`) / pose push A\* (`<= 96`) + deduplicated `K^2` tube rollout | $O(W_{\text{exp}} + L_{\text{plan}} V (K d^2 + H d^2))$ | $O(W_{\text{exp}})$ (`< 0.3 MiB`) |

### 3.3 Persistent vs. Replay vs. Ephemeral Storage Accounting

Measured on a fresh `TrainedOperatorAgent` (`HOP2` uncompressed binary `float32`):

- **Persistent Learned Weights (`export_persistent_state`, uncompressed `HOP2`):**
  - `DynamicViews3Core` shared basis `B` (`3 * 32 * 64 * 64 * 4 B`): `1,572,864 B` (`1.50 MiB`)
  - `SensoryFrobeniusAdapter` (`3` views, `pz=48, d=64`): `66,816 B`
  - `ContextCombinerAndDeltaHead` (`W_v, W_h, W_c, DeltaHead, SnapHead`): `130,072 B`
  - `DAVI` `DistanceMLP`: `68,356 B`
  - `kcode`/`kbias`/`view_weights` + slot covariances: `~3.1 KB`/active slot
  - **Total fresh uncompressed persistent checkpoint:** **`1,841,734 B` (`1.76 MiB`, strictly `< 5,242,880 B` 5 MiB cap)**; raw transitions, episodic story graphs, and optimizer states are **NOT** serialized (`0 B` disk footprint).
- **In-RAM Replay Buffers (not serialized):** bounded `slot_pos_replay`/`slot_neg_replay` (`<= 24` items/slot), `transition_replay` (`<= 512` items), `davi_replay` (`<= 512` pairs), `episodic_rel_graphs` (CLUTRR training episodes only).
- **Optimizer State:** transient local `AdamW` per consolidation call (`~3.6 MiB` peak temporary RAM, freed immediately).

---

## 4. Evaluation Suite, Mandatory Ablations & Pre-Committed Pass Bars (`seed 525` Smoke)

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

### 4.3 Pre-Committed Smoke Pass Bars (`seed 525` Stop-Gate)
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
   - Deterministic scientific receipt: `reports/phase-h-op-v3-smoke.json.gz` (`mtime=0`).
   - Separate nondeterministic runtime receipt: `reports/phase-h-op-v3-smoke-runtime.json` (`git_at_start.dirty == false` and `git_at_end.dirty == false`).
   - **STOP after `seed 525` smoke** for full review before touching confirmation seeds `736–740`.
