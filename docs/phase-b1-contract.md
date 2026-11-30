# Confirmation Contract Phase B.1: Undocumented Tool Discovery (`B1`) & External Volatile Offloading (`B2`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `596, 597, 598, 599, 600` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` seeds `546–580`, Phase A seeds `581–595`, and Phase B.2 seeds `601–605`). Zero hyperparameter or threshold tuning permitted on `596–600`.  
**Predecessor:** [Phase B pre-contract design](phase-b-precontract-design.md) and [Phase B unified pilot](phase-b-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_b_core.py](../experiments/phase_b_core.py), [phase_b_pilot.py](../experiments/phase_b_pilot.py), [phase_b1_contract.py](../experiments/phase_b1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `B1` tool interface discovery corresponds to relational action-model & affordance learning (Pasula et al. 2007; Mourão et al. 2012; Konidaris et al. 2018; Chitnis/Silver et al. 2022 NSRT; Khetarpal et al. 2020), black-box Mealy/Register Automata model learning (Shahbaz & Groz 2009; Cassel et al. 2016; Vaandrager 2017), metamorphic testing (Chen et al. 2018), operator-response typing ([types from geometry v1](set-types-geometry-v1-results.md) **[read]**), curried gated operators ([continuous, hybrid, and functional entities §2](continuous-hybrid-and-functional-entities-notes.md#2-entities-as-functions-and-gated-operators)), and Track 2b ordered `BilinearPairNet` **[read]**.
  - `B2` volatile external offloading corresponds to non-parametric external memory (DNC, Graves et al. 2016; RAG, Lewis et al. 2020), knowledge-level planning with sensing & runtime replanning (XII, Golden et al. 1994; PKS, Petrick & Bacchus 2002; FF-Replan, Yoon et al. 2007), and open-set recognition / open-space risk bounds (Scheirer et al. 2013; Bendale & Boult 2016 OpenMax).
- **What literature predicts & known failure modes:**
  - Conflating passive argument slots with operator slots degrades compositional inference (`1.00 → 0.53` **[read]**); skipping affordance masks inflates ill-typed search branching (Khetarpal et al. 2020), whereas hard-masking unprobed clusters risks spurious `UNSAT` (`types from geometry` Finding 4 **[read]**).
  - RAG-style static caching fails under asynchronous external mutation (`memorize_into_store` post-mutation collapse) and scales bytes linearly as $\Theta(M_{\text{ext}})$; closed-set nearest-entity snapping suffers unbounded open-space risk on unseen external handles (`closed_set_nearest_snap`); keying `IDA*-TT` on `env_state` alone unsoundly prunes post-sensing states as self-loops (`env_only_tt_key`).
- **Mandatory cheaper baselines included:** `untyped_tool_planner`, `hard_mask_cold_start`, `stateless_tool_model`, `tabular_memorize_tool`, `sym_sum_tool_arg`, `random_tool_probe`, `doc_oracle_upper`, `internal_memory_only`, `memorize_into_store`, `blind_planner_no_know_goal`, `env_only_tt_key`, and `closed_set_nearest_snap`.
- **Contribution beyond prior work:** No novel automata-learning or sensing-planning algorithm is claimed; this contract confirms on 5 fresh CPU seeds that the frozen `views3` + `B2-inter` substrate supports zero-oracle undocumented tool discovery, continuous shadow compilation (including `23.5×`-smaller basis-curried binary heads vs. standalone `BilinearPairNet` on basis-orthogonal $D_{128}$), open-world abstention, and strictly flat `0 B` persistent parameter scaling across `64×` external-knowledge growth.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-b1-contract-runtime.json`.
- **Base core (`N = 256`, `d = 64, K = 4, H = 16, R = 8`, `float32`, `260` steps):** `853,888 B` persistent core + `256 B` Fixed Share = `854,144 B`.
- **World B1 (`UndocToolBank`, `N = 256`, `K_tool = 10` permuted opaque tools, zero role hints):**
  - Unary shadow compilation: `48` wave-1 probes, `240` burst steps (`OnlineViews3Core`), `20` strictly unseen wave-2 prequential probes (`min_n = 16, min_acc = 0.95, min_margin = 2.0`), `40` held-out test probes.
  - Binary shadow compilation: `T4_bin_aligned` (`M_pair ∈ {64, 128, 256, 512}`, `350`/`500` steps) and `T5_bin_dihedral` ($D_{128}$, `M_pair ∈ {256, 512, 1024, 2560}`, `350`/`1200` steps, `d_h = 192`), comparing `BasisCurriedBinaryHead` (`25,220 B`, excluding shared frozen views3 buffers) vs. ordered `CompactBilinearPairNet` (`591,876 B` / `838,404 B`) vs. `sym_sum` vs. `tabular`.
  - Pure env-verifiable composition: `45` held-out tasks (`15` per family: `F1_typed_enc`, `F2_stateful_m1`, `F3_bin_dec`).
- **World B2 (`VolatileOffload`, `N_core = 256`, `M_ext ∈ {256, 1024, 4096, 16384}`):**
  - `24` episode tasks (`12` pre-mutation, `12` post-mutation; `50%` via unseen open-world handles `>= N_core`) + `12` missing-key negative controls per scale; bounded transient slate (`m_slate = 32`, `≤ 16 KB`, cleared per episode $\to$ `0 B` persistent); `12`-entity frozen docking drift check.
- **Separate reports:** `reports/phase-b1-contract.json.gz` (deterministic science + bit-exact check) and `reports/phase-b1-contract-runtime.json` (contract/source SHA-256s, env/BLAS, wall/worker CPU seconds, peak RSS).

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 596` `B1 + B2` smoke pass bit-for-bit). Verdicts are scored **independently** as `B1_VERDICT` and `B2_VERDICT` (using `>=` on per-seed bars where `1.000 == 1.000` ceiling ties occur, paired with strict margin wins on 5-seed means).

### World B1 (`UndocToolBank`, fresh seeds `596–600`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`B1.1`** | Zero-oracle discovery & reset-replay disambiguation | `arity_acc == 1.0` (`5/5`), `broken_detected == True` (`5/5`), `broken_false_stateful == 0` (`5/5`), `post_park_broken_calls == 0` (`5/5`), mean `broken_probe_frac ≤ 0.08`, `stateful_pair_detected == True` (`5/5`, vs. `stateless_ablation == False` `5/5`), `idemp_detected == True` (`5/5`), `inverse_pair_detected == True` (`5/5`) |
| **`B1.2`** | Three-valued operator-response mask & Finding-4 cold-start safety | `cluster_purity ≥ 0.95` (`5/5`), `t3_mask_acc ≥ 0.95` (`5/5`), `cold_start_3val_valid_allow == 1.0` (`5/5`), beating `cold_start_hard_valid_allow` (mean margin `≥ +0.25`, `5/5` seeds `>=`) |
| **`B1.3`** | Continuous shadow compilation — unary algebraic vs. `T9_random_lookup` negative control | All 4 algebraic unary tools (`T0–T3`) achieve `promoted_compiled == True` and `heldout_acc ≥ 0.95` (`5/5`); `T9_random_lookup` has `promoted_compiled == False` (`final_kind == external_query_op`) and `heldout_acc ≤ 0.05` (`5/5`) |
| **`B1.4`** | Binary tools — `BasisCurried` (`T4`) vs. ordered `BilinearPairNet` (`T5 D_128`) vs. `sym_sum` / `tabular` | `T4` at `m = 64`: `basis_curried_acc ≥ 0.95` (`5/5`, `≤ 32 KB`, `≥ 15×` smaller than `BilinearPairNet`), beating `bilinear_pair_acc@64` by `≥ +0.50` (mean, `5/5`) and `sym_sum@512` by `≥ +0.70`, `compiled_model_type == 'basis_curried'` (`5/5`). `T5 D_128` at `m = 2560`: mean `bilinear_pair_acc ≥ 0.90` (`≥ 4/5` seeds `≥ 0.90`), beating `basis_curried` (`≤ 0.10`), `sym_sum` (`≤ 0.40`), and `tabular` (`0.0000`) by `≥ +0.50` (`5/5`) |
| **`B1.5`** | Pure env-verifiable multi-step composition & affordance pruning | `full_agent` mean `solve_rate ≥ 0.95` (`5/5` seeds `≥ 0.90`) with **`0` `ill_typed_children_generated`** (`5/5`, vs. `untyped_tool_planner ≥ 20` on `5/5`), beating `stateless_tool_model` (`≤ 0.70`), `hard_mask_cold_start` (`≤ 0.15`), `tabular_memorize_tool` (`≤ 0.10`), and `random_tool_probe` (`≤ 0.20`) on `5/5` seeds |

### World B2 (`VolatileOffload`, fresh seeds `596–600`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`B2.1`** | Strictly flat `O(1)` persistent core across `64×` $M_{\text{ext}}$ growth (`256 → 16,384`) | `flat_growth_delta_bytes == 0` (`5/5` seeds), while `memorize_into_store` grows by `≥ +250,000 B` (`5/5`) |
| **`B2.2`** | External volatile offloading & mid-episode mutation recovery | `pks_offload_agent` achieves `solve_pre_mut ≥ 0.98` and `solve_post_mut ≥ 0.98` across all 4 scales (`5/5`), beating `internal_memory_only` (`≤ 0.05`) and beating `memorize_into_store` post-mutation (`≤ 0.05`) by `≥ +0.90` (`5/5`) |
| **`B2.3`** | PKS `KnowVal` sensing & composite `IDA*-TT` transposition key necessity | At `M = 4,096`: `pks_offload_agent` (`≥ 0.98`) beats `blind_planner_no_know_goal` (`0.000`) and `env_only_tt_key` (`0.000`, `tt_pruned_self_loops > 0` on `5/5`) on `5/5` seeds |
| **`B2.4`** | Open-world abstention, missing-key negative control & zero-drift frozen docking | At `M = 4,096`: `pks_offload_agent` has `missing_unsat_clean == 1.0`, `unseen_nearest_snaps == 0`, `unseen_abstain_clean > 0` (`5/5`), beating `closed_set_nearest_snap` (`solve ≤ 0.10`, `missing_unsat_clean ≤ 0.10`, `unseen_nearest_snaps > 0` on `5/5`); frozen docking `acc ≥ 0.95` and `core_drift == 0.0` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `596–600`)

- **Verdicts:** **`B1_VERDICT = CONFIRMED` (`5/5` bars PASS)** | **`B2_VERDICT = REJECTED` (`3/4` bars PASS; `B2.4` missed solely on baseline `closed_set_nearest_snap` scoring `3/24 = 0.125` vs. `≤ 0.10` on `seed 599`)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `eb4e6e3c2c07638da38992360cf47eb11e8409fcd6e424ef6e0a51fe8e5cbb04`
  - Scientific JSON SHA-256: `5300866580fa1b921ab7eba71389e9fa10a021fd39f8cd8e716bffe24c73e2db`
  - Artifacts: [phase-b1-contract.json.gz](../reports/phase-b1-contract.json.gz) and [phase-b1-contract-runtime.json](../reports/phase-b1-contract-runtime.json).
- **Computation:** **`135.62 s` (`2.26 min`) wall** across `5` parallel single-thread CPU workers (**`467.49 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`356.22 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`596–600`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 596` replay |
| **`B1.1`** | **PASS** | `arity_acc = 1.000` (`5/5`), `broken_detected = True` (`5/5`, `0` false stateful, `0` post-park calls, mean `broken_probe_frac = 0.0546`), `stateful_pair_detected = True` (`5/5`, vs. `stateless_ablation = False` `5/5`), `idemp = True` & `inv = True` (`5/5`) |
| **`B1.2`** | **PASS** | `cluster_purity = 1.000` (`5/5`), `t3_mask_acc = 1.000` (`5/5`), `cold_start_3val = 1.000` (`5/5`) vs. `cold_start_hard = 0.500` (`5/5`, **`+0.500`** margin) |
| **`B1.3`** | **PASS** | All 4 algebraic unary tools (`T0–T3`) compiled (`promoted_compiled = True`, `heldout_acc = 1.000`) on `5/5`; `T9_random_lookup` stayed `external_query_op` (`promoted_compiled = False`, `heldout_acc = 0.000`) on `5/5` |
| **`B1.4`** | **PASS** | `T4` at `m = 64`: **`BasisCurried = 1.0000` (`5/5`, `25,220 B` = `23.5×` smaller)** vs. `BilinearPairNet@64 = 0.2453` (`+0.7547`) and `sym_sum@512 = 0.0981`. `T5 D_128` at `m = 2560`: **`BilinearPairNet = 0.9438` mean (`5/5 ≥ 0.90`: `0.9004–0.9766`)** vs. `BasisCurried = 0.0367`, `sym_sum = 0.2711`, `tabular = 0.0000` |
| **`B1.5`** | **PASS** | **`full_agent = 1.0000` (`5/5`, `0` ill-typed children)** vs. `untyped_tool_planner` (`0.9911`, **`71.8` ill-typed children/seed**, `min 61`), `stateless_tool_model = 0.6756`, `hard_mask_cold_start = 0.0133`, `tabular_memorize = 0.0267`, `random_tool_probe = 0.0667` |
| **`B2.1`** | **PASS** | **`flat_growth_delta_bytes = 0 B` (`5/5`: `854,144 B` constant from `M = 256 → 16,384`)** while `memorize_into_store` grew **`+306,659 B`** mean (`5/5`) |
| **`B2.2`** | **PASS** | `pks_offload_agent = (1.000 pre, 1.000 post)` across all 4 scales (`5/5`) vs. `internal_memory_only = 0.0000` (`5/5`) and `memorize_into_store` post-mutation `= 0.0000` (`5/5`) |
| **`B2.3`** | **PASS** | `pks_offload_agent = 1.0000` (`5/5`) vs. `blind_planner_no_know_goal = 0.0000` (`5/5`) and `env_only_tt_key = 0.0000` (`24/24` TT self-loop prunings, `5/5`) |
| **`B2.4`** | **FAIL** | **`pks_offload_agent` passed every single agent bar `5/5`** (`missing_unsat_clean = 1.000`, `unseen_nearest_snaps = 0`, `frozen_docking = 1.000` at `0.0000` drift). Failed solely because baseline `closed_set_nearest_snap` scored `3/24 = 0.125` (vs. `≤ 0.10`) on `seed 599` when 3 tasks happened to have grounded `< 256` keys at both hops (5-seed mean `0.0333`, `missing_unsat_clean = 0.000` on `5/5`, `23–28` nearest snaps/seed) |

### 4.2 Per-Seed Breakdown (`596–600`)

| Seed | `B1 full` | `B1 untyped ill` | `T4 Curried@64` | `T4 Pair@64` | `T5 D128 Pair@2560` | `B2 PKS (pre/post)` | `B2 flat ΔB` | `B2 snap solve` | `B2 dock (drift)` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `596` | `1.0000` | `101` | `1.0000` | `0.2715` | `0.9414` | `1.00 / 1.00` | `0 B` | `0.0000` | `1.000 (0.0)` |
| `597` | `1.0000` | `63` | `1.0000` | `0.2598` | `0.9570` | `1.00 / 1.00` | `0 B` | `0.0000` | `1.000 (0.0)` |
| `598` | `1.0000` | `61` | `1.0000` | `0.2422` | `0.9004` | `1.00 / 1.00` | `0 B` | `0.0417` | `1.000 (0.0)` |
| `599` | `1.0000` | `62` | `1.0000` | `0.2051` | `0.9434` | `1.00 / 1.00` | `0 B` | `0.1250` *(> 0.10)* | `1.000 (0.0)` |
| `600` | `1.0000` | `72` | `1.0000` | `0.2480` | `0.9766` | `1.00 / 1.00` | `0 B` | `0.0000` | `1.000 (0.0)` |

