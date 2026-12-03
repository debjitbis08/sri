# Phase J Boundary Checkpoint — Language-Independent Numerical Relational-Matrix Core Closure (`seed 755`)

> **Verdict:** **FROZEN AS COMPLETED DIAGNOSTIC MILESTONE AT COMMIT `fced745` (`seed 755` SMOKE HOLD: `12 / 23` PASS BARS); CONFIRMATION SEEDS `756–760` PRESERVED UNBURNED.**
> `src/phase_j_core/` (`SHA-256 1ce694ec036d4982c324eda5ac06468082a8e095c347e71ade8f2f0def5c6b6a`, `13` files), along with earlier frozen cores (`src/phase_i2_core/`, `src/phase_i_core/`, `src/trained_core/`, `src/general_core/`), remains permanently frozen without a `Phase J-v2` patching loop. Subsequent work builds a vertical-cut developmental program over the host-language-independent numerical substrate ([language-independent-architecture.md](language-independent-architecture.md)).

**Frozen Artifacts & Smoke Receipts ([computation-reporting.md](computation-reporting.md)):**
- Design, Contract & Smoke Report: [phase-j-design.md](phase-j-design.md), [phase-j-contract.md](phase-j-contract.md) (frozen at `59e1890`), and [phase-j-smoke-results.md](phase-j-smoke-results.md) (`fced745`).
- Deterministic & Runtime Receipt Pair (`seed 755`, `git_at_end.dirty == false` on `59e1890`):
  - `reports/phase-j-smoke.json.gz`
  - `reports/phase-j-smoke-runtime.json`
- Unused reserved confirmation seeds: **`756, 757, 758, 759, 760`** (`0` runs executed).

---

## 1. Empirical Outcome on Held-Out `seed 755` (`12 / 23` Bars Passed)

### 1.1 Tier A Target Competence & Diagnostic Controls

| Arm | `C1` Late (Early) | `C2` Late (Early) | `C3` Late (Early) | `C_confounded` Source `SET` Rows | `C_confounded` Target Late |
|---|---:|---:|---:|---:|---:|
| **`numeric_relmatrix_full`** | **`1.000`** (`0.167`) | **`1.000`** (`0.333`) | `0.000` (`0.000`) | **`0` (abstained)** | **`1.000`** |
| **`fair_adapted_mlp_numeric`** | `0.375` (`0.167`) | `0.625` (`0.500`) | `0.000` (`0.000`) | — | — |
| `cold_start_full` | `0.625` (`0.167`) | `0.750` (`0.500`) | `0.000` (`0.000`) | — | — |
| `incompatible_curriculum_control` | `0.625` (`0.167`) | `0.625` (`0.500`) | `0.000` (`0.000`) | — | — |
| `continual_weights_only_no_vocab` | `0.000` (`0.167`) | `0.000` (`0.000`) | `0.000` (`0.000`) | — | — |
| `no_latent_var_invention` (`no_v2`) | **`0.000`** (`0.000`) | **`0.125`** (`0.000`) | `0.000` (`0.000`) | — | — |
| `history_k_baseline` | `0.250` (`0.167`) | `0.250` (`0.000`) | `0.000` (`0.000`) | — | — |
| `uncentered_lse_uncalibrated_ablation` | `0.250` (`0.167`) | `0.875` (`0.500`) | `0.000` (`0.000`) | — | — |
| `legacy_views3_all_defects_control` | — | `0.875` (`0.333`) | — | — | — |
| `overflow_fixed_only_views3_ablation` | — | `0.125` (`0.000`) | — | — | — |
| `observational_no_confirm_ablation` | — | — | — | `1` (false commit) | `1.000` |
| `untrained_random_weights_core` | **`0.000`** (`0.167`) | **`0.000`** (`0.000`) | `0.000` (`0.000`) | — | — |

*Additional Tier A check:* `C1_recycled_ids` (`numeric_relmatrix_full`) achieved **`1.000` late solve** (**PASS**).

### 1.2 Tier B Continual External Stream (`B1–B6`) & Persistence Gates

| Stage / Check | `numeric_relmatrix_full` | `fair_adapted_mlp` | `pose_leaky_ablation` | `untrained` | Bar Verdict |
|---|---:|---:|---:|---:|---|
| **`B1_clutrr` (`k=3..6` / `k=5,6`)** | **`0.960 / 0.950`** | `0.925 / 0.900` | `0.960 / 0.950` | `0.040 / 0.020` | **PASS** |
| **`B2_alchemycraft` (late)** | **`1.000`** | `1.000` | `1.000` | `0.200` | **PASS** *(sub-check)* |
| **`B3_unlock` (late)** | **`1.000`** | `1.000` | `1.000` | `0.200` | **PASS** *(sub-check)* |
| **`B4_boxpush` (late)** | **`1.000`** (`106` steps) | `1.000` (`107` steps) | **`0.400`** (`331` steps) | `0.000` | **PASS** *(pose-invariance isolated)* |
| **`B5a_doorkey_5x5` (late / early $\Delta$)** | `0.000 / 0.00` | `0.000` | `0.000` | `0.000` | **FAIL** *(cold `0.00`; dev `751–752` was `1.00`)* |
| **`B5b_hiddenlock` (late / early $\Delta$)** | `0.000 / 0.00` | `0.000` | `0.000` | `0.000` | **FAIL** |
| **`B5c_pickup_loc` (late)** | `0.125` | `0.375` | `0.250` | `0.125` | **FAIL** *(no prompt-to-goal binding)* |
| **`B5d_symbolic_alchemy` (eval `3–6`)** | `55.50` | `55.75` | `55.50` | `54.75` | **FAIL** *(`< 165.0`; trial re-polarization)* |
| **`B6_retention` (`clutrr/alch/unlk/box`)** | `0.12 / 0.00 / 1.00 / 0.00` | — | — | — | **FAIL** *(`< 0.90` on `3/4` stages)* |
| **Single-Thread Latency (`<= 8.0 ms`)** | max `820.8 ms` (`C3`) | — | — | — | **FAIL** *(`26` tracks `> 8.0 ms`)* |
| **`PI03` Budget & Round-Trip (`43/43`)** | max `4,486,712 B` | `< 5.00 MiB` | — | `calls > 0` | **PASS** |
| **`PI03` Mid-Stream Resume Equivalence** | `max |Δθ| = 0.0` | `4,188,976 B` (`3.18 MB` inf) | — | — | **PASS** |

---

## 2. Compute & Selection Cost Ledger ([computation-reporting.md](computation-reporting.md))

| Phase | Scope / Seeds | Commit | Workers | Wall Time (s) | Parent CPU (s) | Aggregate Worker CPU (s) | Max Worker RSS (KiB) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| Dev tuning & passes | Dev `751, 752` | pre-`59e1890` | `1` / `10–11` | *unmeasured* | — | *unmeasured* | — | Individual stage runs (`2–500 s`) + 2 full passes (`751`, `752`) not centrally logged ([phase-j-contract.md](phase-j-contract.md) §5) |
| **Frozen Smoke (`seed 755`)** | **`seed 755` (`46` jobs)** | **`59e1890`** | **`11`** | **`998.3989`** | **`0.0537`** | **`9,013.9018`** | **`439,108`** | **`12 / 23` bars — HOLD; `756–760` unburned (`C3` jobs `370–630 s` each)** |

---

## 3. Diagnostic Findings Establishing the Next Program (`[read: code & smoke receipt]`)

1. **What `Phase J` validated permanently:**
   - **Strict language independence (`verify_language_independence` + `PI03`):** Representing states, operators, predicates, latents, and skills purely as fixed-rank numeric arrays (`~2.5k` LOC vs. `Phase I.2`'s `17,484` LOC) passed mechanical AST verification and exact mid-stream resumable learning (`max |Δθ| == 0.0` at `4.19 MB`).
   - **Translation-invariant bilinear operators & causal abstention:** Removing coordinate leakage restored `B4_boxpush` from `0.400` (`pose_leaky_relmatrix_ablation`, reproducing `Phase I.2`'s `0.400`) to **`1.000`**, beat `fair_adapted_mlp_numeric` on `CLUTRR` `k=5,6` (`0.950` vs. `0.900`) and `C1`/`C2` late (`1.000` vs. `0.375`/`0.625`), and cleanly abstained from compiling confounded decoy setters on `C_confounded` (`0` vs. `1` `SET` row).

2. **Root causes of the `11 / 23` misses (`[read: src/phase_j_core/]`):**
   - **Uninformed search + per-expansion BFS (`C3` `820.8 ms` P50, `6.63M` expansions; `DoorKey`/`HiddenLock` `0.00`):** `planner.search` (`src/phase_j_core/planner.py`) runs uniform-cost search ($h = 0$) while invoking `nav_reach` BFS (`<= 500` poses) on every expanded macro state, starving multi-room exploration within `budget = 30` and inflating step latency `> 100×` above target on `C3`.
   - **Missing cross-scope analogical alignment (`0.00` early transfer gain on `C1`/`C2`/`DoorKey`):** Cross-scope operator-graph alignment was omitted ([phase-j-contract.md](phase-j-contract.md) §1). `build_scope_signature` (`src/phase_j_core/state.py`) spawns an empty `Scope` on any schema difference, forcing each target domain to re-discover kinematics, orientations, and roles from scratch.
   - **Missing numeric/order belief & prompt grounding (`B5d` `55.5`, `B5c` `0.125`):** Persistent per-`κ` ridge regression (`rw_X`) averages out per-episode re-polarized stone chemistry in `SymbolicAlchemy`, and `o.prompt` is never bound to goal predicates in `PickupLoc`.
   - **Base-anchor drift & frozen runtime blindness (`B6` `0.12 / 0.00 / 1.00 / 0.00`):**
     1. `RelCore.snapshot_anchor()` (`src/phase_j_core/relcore.py:288-296`) overwrites `self.anchor` with drifted parameters at every scope transition while `consolidate()` trains only the current scope's slots without cross-scope replay and overwrites global `self.temp[0]`, eroding `CLUTRR` (`0.96 -> 0.12`) and `AlchemyCraft` (`1.00 -> 0.00`).
     2. Setting `learning_frozen = True` in `B6` causes `PhaseJCore.learn()` (`src/phase_j_core/agent.py:794-796`) to return before updating episode runtime tracking (`plan_valid`, `failed_ctx_ep`), preventing frozen evaluation from invalidating blocked plans upon runtime surprise (`BoxPush` `1.00 -> 0.00`).

3. **Program transition:**
   - Rather than patching `src/phase_j_core/` against the monolithic `46`-job suite, `Phase J` is closed here with `756–760` untouched. The next program restructures development into **end-to-end vertical cuts**, where each cut couples (a) a foundational skill family, (b) fast cross-domain analogical alignment, and (c) online experience overriding prior biases without corrupting anchored skills.
