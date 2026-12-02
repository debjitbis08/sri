# Phase H-Op-v2 Contract — Trained Operator Core, Meta-Relation Discovery & Uncertain Composition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `18/18` unit tests (`tests/test_trained_core_dev.py` broadened Dev-v2 suite + `tests/test_general_core_dev.py` + `tests/test_phase_h1a_adapters_and_freeze.py`) passed `100%` on Dev worlds ONLY without reading or modifying `experiments/adapters/`.
> **Seed Policy:** Dev Smoke = **`seed 524`** ONLY (historical `seed 523` HOLD receipts `reports/phase-h-op-smoke.json.gz` and `reports/phase-h-op-smoke-runtime.json` remain untouched). Confirmation seeds **`736–740`** are **strictly reserved** and MUST NOT be run until `seed 524` smoke results are reviewed.
> **Historical Freeze Integrity:** `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, `9` files), `README.md`, all four `experiments/adapters/*` files, and all frozen Phase A–G / H.1a / H-Op v1 artifacts remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase H-Op-v2 Core** | `src/trained_core/` | `7` `.py` files | `f281f1c2086ee62825e896785b154a7dce40c91a1daff3aa40db13ff4e77c2df` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/trained_core/` SHA-256 manifest:
- `__init__.py`: `c94b07f35183744f2d7a991439a2f66ec0caa99b4c1f2f42654380b896d23457`
- `agent.py`: `08f0dea45e2b8c497a15bd7dd54b97d49e8ab170ac67ffefbaedb70f7d7bc1ef`
- `explorer.py`: `65a5241e40fa0cf149f8d7fb9664e00b4a362d83ec644e687e90196df197d7f7`
- `grounder.py`: `da99b0f7c3f8eed213d74d4f757cbc6c8c7c681b1bd4fecb0f07d81556ca9d06`
- `meta_relations.py`: `c7cc3b87ec1303f95f13b4c88e14086d2a63d0f75e4800c29fe1944de98e1b76`
- `planner.py`: `9fab40fed77c49987c398ac8adab0c37fd5b6beba9dee3d7bcb42d8d30e31e32`
- `substrate.py`: `ed7b9352432edeb8ed44b116e40ddcadf971b00f39d8cbb0626b96967e5c16db`

---

## 2. Phase H-Op-v2 Architectural Remediation Summary

1. **Zero `if freeze_weights:` Inference/Planning/Exploration Bypasses:** `untrained_random_weights_core` executes the exact same compiled `DynamicViews3Core`, `planner.plan()`, `explorer`, and `grounder` paths over frozen random weights (disabling gradient/table updates only).
2. **Trained & Load-Bearing `SnapHead` + Expanded Collision-Free Feature Space:** `pz = 48` (`4` canonical attributes × `8` values = `32` collision-free one-hot slots, zero `% 2` aliasing), `ctx_dim = 48` (including `behind_front_occ`, `same_attr_held_target`, and held-entity `W_h(1.5 * e_h)` + `W_c(1.8 * z_ctx)`). `SnapHead` is trained online and during consolidation to decode discrete attribute targets via nearest anchor embeddings (`snap_delta_norm > 0`).
3. **Formal $\mathcal{L}_{\text{pin}}$, Strict Correlated $K^2$ Tube Gate, Multi-Step Recursive Pre-Image & Multi-Entity Push:** `ConstraintBundle`, `LinearHalfSpace`, `affine_preimage_halfspace`, `IntervalStepOp`, `evaluate_conservative_threat_envelope`, `resolve_reset_shift_ordering`, and `propagate_correlated_tube` are live inside `verify_plan_neural_rollout` with zero `res.passed` bypasses (`iid_tube_no_reset_envelope` genuinely diverges from `trained_core_full`). General recursive counterfactual `Views3` pre-image regression handles 2-step consume+craft chains and `(L4)` drop-before-pickup; `_plan_push_cont_target` plans non-focal `cont_target` pushes via multi-target BFS + compound translation modes; reversible doors probe newly mutated non-blocked barriers before re-toggling.
4. **General Learned-Affordance Continuous Reward Planning & Canonical $B_m$ Gauge:** Eliminates arity hardcoding (`len(args) == 2`, `< 4` cap) and raw `ep_token_deltas`; learns `reward_canon_acts` and `stop_canon_acts` purely from experience, probes all modifier signatures gated by continuous state change (`cont_changed`), feeds discovered $\rho_{\text{inv}}$ antipodal pairs into `HyperoctahedralBelief` with canonical Episode-0 `(perm_0, signs_0)` alignment, and plans over `DynamicViews3Core` state-conditioned transitions with UCB-gated optimal stopping.
5. **General Compositional & Egocentric Prompt Grounder:** Removes `len(ctoks) >= 5`, `sig_freq > 4`, and hardcoded `{"goto", "pickup"}`; learns arbitrary canonical `effect_key`, per-token max attribute coverage for zero-shot compositional generalization, lift-gated allocentric pivots, and Rayleigh-concentrated egocentric vectors in initial pose $Z_0$ with contrastive negative updates on failed twin pickups.
6. **Isolated Episodic Relational Graphs (`CLUTRR`) & Meta-Relation Saturation:** Separates episodic story graphs completely from persistent `E_table` (zero `next_ent % 60` aliasing or test-time `E_table` leakage); trains shared `DynamicViews3Core` operators `{B, kcode, kbias}` on 1–3 hop paths, audits trained operator compositions (`M_r`, `M_r^T`) in `MetaRelationEngine._discover_episodic_relational_meta` (Pass 1 + Pass 2 from 3-hop chains), and closes arbitrary unseen `k = 3..6` graphs via confidence-weighted tropical saturation while base `DynamicViews3Core` inference covers local $\le 2$-hop receptive fields.
7. **Compiled Float32 NumPy BLAS Inference (`<= 8.0 ms/step` CPU):** Pre-compiles `Views3` weights and `B_flat_T` inside `observe()`/`consolidate()`, replaces 4-index `np.einsum` with batched `np.matmul` and `eu @ B_flat_T`, caches wavefront transition/passability tables and true `DAVI(s_cur, s_goal)` heuristics, and batches graph-wavefront and Stage-A explorer queries.

---

## 3. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 3.1 Dimensions, Ranks, Update Cadence & Solver Bounds

- **Neural Operator Core (`DynamicViews3Core`, `experiments/phase_f_core.py`):**
  - `3` prequential views (`lin_0, nl_0, lin_1`), `d = 64`, `K = 4`, `H = 32`, `pz = 48`, `ctx_dim = 48`, `delta_dim = 6`, numeric dtype `float32`.
  - `ContextCombinerAndDeltaHead`: `W_v (64->64)`, `W_h (64->64)`, `W_c (48->64)`, `DeltaHead (128->64->6)`, `SnapHead (128->64->64)`, `float32`.
  - `DAVI` `DistanceMLP`: `128 -> 96 -> 48 -> 1`, `float32`.
- **Perceptual Filter:** `N_max = 64` entity slots, EMA noise smoothing `ema_alpha = 0.25`, bias-corrected $\hat{\sigma}_{\text{obs},b}^2 = \operatorname{EMA}(Q_{0.25}(\|\Delta\tilde{z}\|^2/2) / F_{\chi^2_{d_b}}^{-1}(0.25))$, noise-scaled translation slot merging (`max(0.65, 3.8 * sqrt(2 * sigma_obs_sq))`), and noise-scaled episodic drift detection (`max(0.65, 5.5 * sqrt(2 * sigma_obs_sq))`).
- **Training Schedule:**
  - Online fast-weight step on each `observe()`: `online_lr = 0.30` on `(kcode[k], kbias[k])` + diagonal Laplace precision (`laplace_prior_prec = 64.0`, `beta_lcb = 1.15`) + fast SGD on `DeltaHead` (2–4 steps) and `SnapHead` (3 steps) + recursive $(\hat{\theta}_k, \Sigma_{\theta,k}, \Sigma_{\text{aleat},k})$.
  - Consolidation replay: triggered at episode end or every `6` surprises; `20` mini-batch AdamW steps (`lr = 0.018`, `weight_decay = 3e-4`, per-slot stratified sample cap `16` pos + `16` neg, balanced BCE + `0.8 * d_loss` + `0.6 * s_loss`) + `10` AdamW steps on `DAVI` hindsight pairs.
  - Relational meta-induction (`CLUTRR`): `65` AdamW steps (`lr = 0.025`) over deduplicated path-signature groups from up to `500` `k=2` + `500` `k=3` isolated episodic training graphs, followed by 2-pass `Views3`-gated meta-relation discovery.
- **Planner & Explorer Bounds:**
  - Grid wavefront cap: `max_wavefront_nodes = 512`, `horizon <= 28`, compiled transition/passability cache per `(update_ver, held_sig, focal_sig, occ_sigs)`.
  - Push A\* cap: `<= 64` crate-state expansions, single multi-target `fast_nav_bfs_multi` per expansion, `<= 3` rollout verification attempts.
  - Continuous `maximize_reward` beam search: depth `<= 3`, beam width `<= 12`, vectorized over all `|B_m|` (`|B_2| = 8`, `|B_3| = 48`) elements.
  - Meta-relation saturation: bit-packed `uint64` Horn closure + confidence-weighted tropical composition (`max_rounds = 10`).

### 3.2 Theoretical Time & Storage Complexity

| Phase | Algorithm | Time Complexity | Peak Workspace |
|---|---|---|---|
| **Construction** | Random seeded init (`3` views + `g_phi`/`DeltaHead`/`SnapHead`/`DAVI`) | $O(V H d^2)$ (`V=3`) | $O(V H d^2)$ (`~1.85 MiB`) |
| **Online Update (`observe`)** | Basis projection + 1-step `kcode`/`DeltaHead`/`SnapHead` SGD + Laplace & Kalman + cache compile | $O(V (K H d^2 + H d^2) + N d_b)$ (`< 1.5 ms` CPU) | $O(V K d^2)$ (`~0.5 MiB`) |
| **Consolidation Replay** | Stratified per-slot AdamW over `U` active slots (`S=20`, batch `B_s <= 32 U`) + `DAVI` | $O(S \cdot V \cdot (U K H d^2 + B_s K d^2))$ | $O(B_s K d^2)$ (`~5 MiB` autograd) |
| **Meta-Relation Discovery** | Bit-packed `uint64` slate multiply (`m <= 64`) + episodic 2-pass `Views3` probe composition + Lloyd Yoneda clustering | $O(R^2 m^2 + P_2 V K d^2 + 15 J N R)$ | $O(R m^2)$ (`< 0.5 MiB`) |
| **Inference (`select_action`)** | Compiled float32 NumPy BLAS `Views3` + cached wavefront (`<= 512`) / push A\* (`<= 64`) + `K^2` tube rollout | $O(W_{\text{exp}} + L_{\text{plan}} V (K d^2 + H d^2))$ | $O(W_{\text{exp}})$ (`< 0.3 MiB`) |

### 3.3 Persistent vs. Replay vs. Ephemeral Storage Accounting

Measured on a fresh `16`-slot `TrainedOperatorAgent` (`HOP2` uncompressed binary `float32`):

- **Persistent Learned Weights (`export_persistent_state`, uncompressed `HOP2`):**
  - `DynamicViews3Core` shared basis `B` (`3 * 32 * 64 * 64 * 4 B`): `1,572,864 B` (`1.50 MiB`)
  - `SensoryFrobeniusAdapter` (`3` views, `pz=48, d=64`): `66,816 B`
  - `kcode`/`kbias`/`view_weights` (`16` slots): `49,920 B` (`~3.1 KB`/slot)
  - `ContextCombinerAndDeltaHead` (`W_v, W_h, W_c, DeltaHead, SnapHead`): `130,072 B`
  - `DAVI` `DistanceMLP`: `68,356 B`
  - Metadata (operator covariances, canonical tables, meta-relations, prompt alignments, `HyperoctahedralBelief`): `~20 KB` (`6,144 B` slots + JSON header)
  - **Total uncompressed persistent checkpoint (`16` slots):** **`1,907,911 B` (`1.82 MiB`, strictly `< 5,242,880 B` 5 MiB cap)**; raw transitions, episodic story graphs, and optimizer states are **NOT** serialized (`0 B` disk footprint).
- **In-RAM Replay Buffers (not serialized):** bounded `slot_pos_replay`/`slot_neg_replay` (`<= 24` items/slot), `transition_replay` (`<= 512` items), `davi_replay` (`<= 512` pairs), `episodic_rel_graphs` (CLUTRR training episodes only).
- **Optimizer State:** transient local `AdamW` per consolidation call (`~3.6 MiB` peak temporary RAM, freed immediately).

---

## 4. Evaluation Suite, Mandatory Ablations & Pre-Committed Pass Bars (`seed 524` Smoke)

### 4.1 Unseen Evaluation Suite
1. `Alien-H1a` (`BoxPush` 6×6 & `AlchemyCraft`, `8` eps each) via `alien_h1a_adapter.py`;
2. Official untouched `SymbolicAlchemy` (`6` eps × `10` trials, eval on eps `3–6`) via `symbolic_alchemy_adapter.py`;
3. `MiniGrid/BabyAI` Structural (`DoorKey-5x5`, `Unlock`, `8` eps each) & Prompt (`GoToObj-v0`, `GoToLocal-v0`, `PickupLoc-v0`, `16` eps each) via `babyai_adapter.py`;
4. `CLUTRR` clean graph (`train`: up to `500` `k=2` + `500` `k=3` isolated episodes; `test`: stratified `50` per `k in {3, 4, 5, 6}` = `200` eval episodes) via `clutrr_graph_adapter.py` using the **exact same frozen `src/trained_core/`**;
5. `NoisySensoryScrambler(sigma=0.15)` track on `DoorKey-5x5`, `BoxPush`, and `GoToObj-v0`; plus discrete `RelStateScrambler` invariance audit and `< 5 MiB` uncompressed round-trip SHA audit.

### 4.2 Mandatory Comparators & Ablations
1. `trained_core_full`
2. `untrained_random_weights_core` (`freeze_weights=True`, running full neural inference/planning/exploration without updates)
3. `no_meta_relation_discovery` (`enable_meta_relations=False`)
4. `h1a_v2_neurosymbolic_baseline` (`src/general_core/`, frozen `SHA e3c3f115...`)
5. `no_epistemic_prefix_1step_only` (`enable_two_part_prefix=False`)
6. `iid_tube_no_reset_envelope` (`enable_k2_and_reset_envelope=False`)
7. `random_legal` & Domain Oracles

### 4.3 Pre-Committed Smoke Pass Bars (`seed 524` Stop-Gate)
1. **Training & Meta-Relation Proof:**
   - `trained_core_full` beats `untrained_random_weights_core` by `>= +0.40` across tasks (with `untrained` executing real `Views3` inference);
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
   - Output receipts: deterministic `reports/phase-h-op-v2-smoke.json.gz` (`mtime=0`) and `reports/phase-h-op-v2-smoke-runtime.json` (`git_at_start.dirty == false`, `git_at_end.dirty == false`).
   - **HALT after `seed 524` smoke for review — DO NOT run confirmation seeds `736–740`.**
