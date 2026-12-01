# Phase H-Op Contract — Trained Operator Core, Meta-Relation Discovery & Uncertain Composition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-01`).** Dev-only verification (`tests/test_trained_core_dev.py`) passed `4/4` (`100%`) strictly on Dev worlds (`Dev-M1`, `Dev-D1`, `Dev-D2`) without inspecting or tuning against `experiments/adapters/`.
> **Seed Policy:** Dev Smoke = **`seed 523`** ONLY. Confirmation seeds **`736–740`** are **strictly reserved** and MUST NOT be run until `seed 523` smoke results are reviewed.
> **Historical Freeze Integrity:** `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, `9` files), `README.md`, and all frozen Phase A–G / H.1a artifacts remain untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase H-Op Core** | `src/trained_core/` | `7` `.py` files | `6a77d5ea4c5ff1c480abd56b5e75dfc570d63e746b48708bcbb193f25ea5c113` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

---

## 2. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 2.1 Dimensions, Ranks, Update Cadence & Solver Bounds

- **Neural Operator Core (`DynamicViews3Core`, `experiments/phase_f_core.py`):**
  - `3` prequential views (`lin_0, nl_0, lin_1`), entity code dimension `d = 64`, branch count `K = 4`, shared bilinear basis rank `H = 32`, sensory input dimension `pz = 32`, context dimension `ctx_dim = 32`, delta dimension `delta_dim = 6`, numeric dtype `float32`.
  - `DAVI` `DistanceMLP`: `128 -> 96 -> 48 -> 1` (`float32`).
  - `ContextCombinerAndDeltaHead`: `g_phi` (`64->64` + `32->64`), `DeltaHead` (`128->64->6`), `SnapHead` (`128->64->64`), `float32`.
- **Perceptual Filter:** `N_max = 64` entity slots, EMA noise smoothing `ema_alpha = 0.25`, bias-corrected $\hat{\sigma}_{\text{obs},b}^2 = \operatorname{EMA}(Q_{0.25}(\|\Delta\tilde{z}\|^2/2) / F_{\chi^2_{d_b}}^{-1}(0.25))$, calibrated `4.0 * sigma_obs` + Mahalanobis jump threshold.
- **Training Schedule:**
  - Online fast-weight step on each `observe()`: exact diagonal-feature gradient on `(kcode[k], kbias[k])` + diagonal Laplace precision $\Sigma_k^{-1}$ + recursive $(\hat{\theta}_k, \Sigma_{\theta,k}, \Sigma_{\text{aleat},k})$.
  - Consolidation replay: triggered at episode end or every `6` surprises; `18` mini-batch AdamW steps (`lr = 0.015`, `weight_decay = 1e-4`, per-slot stratified sample cap `8` pos + `8` neg per active slot, per-slot balanced BCE) + `9` AdamW steps on `DAVI` hindsight pairs.
  - Relational meta-induction (`CLUTRR`): `55` AdamW consolidation steps (`lr = 0.025`) over `OpenWorldTransitionStore` (`open_world_balanced_bce`).
- **Planner & Explorer Bounds:**
  - Zero-clone wavefront cap: `max_wavefront_nodes = 512`, `horizon <= 28`.
  - Continuous `maximize_reward` beam search: depth `<= 3`, beam width `<= 12`, over `|B_m|` (`|B_2| = 8`, `|B_3| = 48`) hyperoctahedral posterior.
  - Meta-relation slate audit: bit-packed `uint64` Boolean matrix composition on $m \le 64$ entities (`max_rounds = 10` Horn saturation).

### 2.2 Theoretical Time & Storage Complexity

| Phase | Algorithm | Time Complexity | Peak Workspace |
|---|---|---|---|
| **Construction** | Random seeded init (`3` views + `g_phi`/`DeltaHead`/`DAVI`) | $O(V H d^2)$ (`V=3`) | $O(V H d^2)$ (`~1.7 MiB`) |
| **Online Update (`observe`)** | Per-slot basis-feature projection + 1-step SGD + diagonal Laplace & Kalman filter | $O(V H d^2 + N d_b)$ (`< 0.5 ms` CPU) | $O(H d + N d_b)$ |
| **Consolidation Replay** | Stratified per-slot mini-batch AdamW over `U` unique active slots (`S` steps, batch `B_s <= 16*U`) | $O(S \cdot V \cdot (U K H d^2 + B_s K d^2))$ | $O(B_s K d^2)$ (`~4 MiB` autograd) |
| **Meta-Relation Discovery** | Bit-packed `uint64` Boolean slate multiply (`m <= 64`) + transpose cosine + Lloyd Yoneda clustering (`15` iters) | $O(R^2 m^2 + R K H + 15 J N R)$ | $O(R m^2)$ (`< 0.5 MiB`) |
| **Inference (`select_action`)** | Compiled `Views3` applicability + zero-clone wavefront (`<= 512` nodes) + `K^2` tube rollout | $O(W_{\text{exp}} + L_{\text{plan}} V K d^2)$ | $O(W_{\text{exp}})$ (`< 0.2 MiB`) |

### 2.3 Persistent vs. Replay vs. Ephemeral Storage Accounting

- **Persistent Learned Weights (`export_persistent_state`, uncompressed binary `HOP1`, `float32`):**
  - `DynamicViews3Core` basis `B` (`3 * 32 * 64 * 64 * 4 B`): `1,572,864 B` (`1.50 MiB`)
  - `SensoryFrobeniusAdapter` (`3` views, `pz=32, d=64`): `~50 KB`
  - `E_table` + `kcode`/`kbias` + `view_weights`: `~50–350 KB` (scales with active entities/slots)
  - `ContextCombinerAndDeltaHead` (`g_phi`, `DeltaHead`, `SnapHead`): `~135 KB`
  - `DAVI` `DistanceMLP`: `~70 KB`
  - Metadata (operator covariances $\Sigma_k, \Sigma_{\theta,k}, \Sigma_{\text{aleat},k}$, discovered meta-relations, prompt grounder alignments, `HyperoctahedralBelief` canonical weights): `~20–80 KB`
  - **Total uncompressed persistent checkpoint:** **`~1.85–2.50 MiB` (`< 5,242,880 B` strict 5 MiB cap)**; raw transitions and episodic working memory are **NOT** serialized (`0 B` episodic disk footprint).
- **In-RAM Replay Buffers (not serialized):** bounded `slot_pos_replay`/`slot_neg_replay` (`<= 24` items/slot), `transition_replay` (`<= 512` items), `davi_replay` (`<= 512` pairs).
- **Optimizer State:** transient local `AdamW` per consolidation call (`~3.4 MiB` peak temporary RAM during consolidation, freed immediately).

---

## 3. Evaluation Suite, Mandatory Ablations & Pass Bars (`seed 523` Smoke)

### 3.1 Unseen Evaluation Suite
1. `Alien-H1a` (`BoxPush` 6×6 & `AlchemyCraft`, `8` eps each) via `alien_h1a_adapter.py`;
2. Official untouched `SymbolicAlchemy` (`6` eps × `10` trials, eval on eps `3–6`) via `symbolic_alchemy_adapter.py`;
3. `MiniGrid/BabyAI` Structural (`DoorKey-5x5`, `Unlock`, `8` eps each) & Prompt (`GoToObj-v0`, `GoToLocal-v0`, `PickupLoc-v0`, `16` eps each) via `babyai_adapter.py`;
4. `CLUTRR` clean graph (`train k=2,3`, unseen eval `k=3..6`) via `clutrr_graph_adapter.py` using the **exact same frozen `src/trained_core/`**;
5. `NoisySensoryScrambler(sigma=0.15)` track on `DoorKey-5x5`, `BoxPush`, and `GoToObj-v0`; plus discrete `RelStateScrambler` invariance check.

### 3.2 Mandatory Comparators & Ablations
1. `trained_core_full`
2. `untrained_random_weights_core` (`freeze_weights=True`)
3. `no_meta_relation_discovery` (`enable_meta_relations=False`)
4. `h1a_v2_neurosymbolic_baseline` (`src/general_core/`, frozen `SHA e3c3f115...`)
5. `no_epistemic_prefix_1step_only` (`enable_two_part_prefix=False`)
6. `iid_tube_no_reset_envelope` (`enable_k2_and_reset_envelope=False`)
7. `random_legal` & Domain Oracles

### 3.3 Pre-Committed Smoke Pass Bars (`seed 523` Stop-Gate)
1. **Training & Meta-Relation Proof:**
   - `trained_core_full` beats `untrained_random_weights_core` by `>= +0.40` across tasks;
   - `CLUTRR` unseen `k=3..6` accuracy `>= 0.85`, beating `no_meta_relation_discovery` by `>= +0.25`;
   - Discovers `>= 2` verified inverse/antipodal operator pairs ($\rho_{\text{inv}}$) online on `SymbolicAlchemy` / `MiniGrid`.
2. **Unseen Interactive Competence:**
   - `DoorKey-5x5`, `Unlock`, `AlchemyCraft` late solve `>= 0.70`;
   - `BoxPush` late solve `>= 0.60`; `SymbolicAlchemy` eval reward `>= 165.0` (`>= 60%` oracle);
   - `PickupLoc` late solve `>= 0.60`, `GoToObj` / `GoToLocal` `>= 0.75`.
3. **Noise Resilience, Invariance, Latency & Budget:**
   - `NoisySensoryScrambler(sigma=0.15)` retains `>= 80%` of clean solve rate;
   - Discrete `RelStateScrambler` delta `<= 0.02`;
   - Late surprise rate `<= 0.05`, P50 inference latency `<= 8.0 ms/step` on single-thread CPU, complete uncompressed checkpoint `< 5,242,880 B` with exact round-trip match.
