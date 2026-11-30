# Confirmation Contract Phase D.1: Gate 1 Skill Compilation (`D1`) & Generative Variation Synthesis (`D2`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `626, 627, 628, 629, 630` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, and Phase D.2 `631–635`). Zero hyperparameter or threshold tuning permitted on `626–630`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification on discrete relational worlds (`views3` + `IDA*-TT` + `ThreeValuedMask`).  
**Predecessor:** [Phase D pre-contract design](phase-d-precontract-design.md) and [Phase D unified pilot](phase-d-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_d_core.py](../experiments/phase_d_core.py), [phase_d_pilot.py](../experiments/phase_d_pilot.py), [phase_d1_contract.py](../experiments/phase_d1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase D](prior-work.md#phase-d-two-gate-consolidation-variation-aware-skill-compilation-bounded-personal-growth--upgradable-core-portability-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `D1` Gate 1 skill compilation corresponds to generalized plan/macro learning and chunking (Fikes, Hart & Nilsson 1972 MACROPS; Laird, Rosenbloom & Newell 1986 Soar; Minton 1988/1990 EBL utility; Botea et al. 2005 Macro-FF; Ellis et al. 2021 DreamCoder; Bowers et al. 2023 Stitch).
  - `D2` Variation-aware generative skill specs `(C, G, boundary)` correspond to variability of practice / schema theory (Schmidt 1975), version spaces with near-boundary negative examples (Mitchell 1982), equality saturation / E-graphs (Willsey et al. 2021 `egg`), and `cf`-tagged counterfactual simulation ([direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)).
- **What literature predicts & known failure modes:**
  - Unfiltered macro accumulation (`naive_compile_all_macros`) and unindexed frequency-only compilation (`frequency_only_no_utility_gate`) trigger **Minton's utility problem** (branching blowup on unrelated tasks); raw `(start, goal) -> plan` episodic caching (`unbounded_episodic_cache`) grows linearly in episodes and yields `0%` speedup on unseen entity starts.
  - Repeating a single fixed trajectory (`repetition_only_rigid_macro`) fails whenever a primary operator is blocked; accepting substitutions without near-boundary cross-type negative checks (`naive_unverified_substitution`) falls into spurious-equivalence traps (`TRAP1`/`TRAP2`); explicit fallback lookup tables (`lookup_table_variant_cache`) scale $O(|\text{variants}|)$ in bytes and fail on unseen compositional multi-blocks $B_1 \land B_2$.
- **Mandatory zero-stub baselines included:** `no_compilation_base_planner`, `naive_compile_all_macros`, `frequency_only_no_utility_gate`, `unbounded_episodic_cache`, `oracle_skill_upper`, `repetition_only_rigid_macro`, `naive_unverified_substitution`, `lookup_table_variant_cache`, and `oracle_variation_upper`.
- **Contribution beyond prior work:** No novel macro-pruning or E-graph algorithm is claimed; this contract confirms on 5 fresh CPU seeds that utility-gated, goal-indexed Gate 1 compilation eliminates Minton slowdown (`1.00×` unrelated) and one-off noise (`0` promotions) while compiling native `views3` fast paths, and that compact `(C, G, boundary)` specs with near-boundary negative probing and `"cf"`-tagged internal verification synthesize unseen compositional fallbacks at `0` unsafe external failures and `< 45%` the storage of explicit lookup tables.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-d1-contract-runtime.json`.
- **Base `views3` core (`N = 256, d = 64, K = 4, H = 16, R = 8`, `float32`, `260` steps):** `854,144 B` persistent core (`853,888 B` + `256 B` Fixed Share).
- **World `D1` (`Gate1SkillCompilation`):** `8` opaque permuted primitive ops, `6` sessions (`3` recurring depth-3 skills, `1` frequent 1-step family, `42` one-off depth-3 noise tasks), held-out `30` unseen-start recurring eval tasks + `40` unrelated depth-3 transfer tasks. Gate 1 spec bank capped at `max_skills = 16` (`~552 B` for 3 skills), transient candidates flushed at session end (`0 B` persistent noise).
- **World `D2` (`VariationSkillSynthesis`):** `11` opaque permuted ops (`A, B, C, D, A2, B2, AB, CD, NONCOMM, TRAP1, TRAP2`), `ThreeValuedMask` discovered clusters (zero oracle types), `4` skills, `24` single-block + `24` unseen compositional multi-block trials, `60` boundary calibration pairs (`30` valid + `30` near-boundary invalid). Minimal rewrite basis $O(|C| + |\mathcal{G}|)$ verified inside `"cf"`-tagged `CounterfactualSandbox`.
- **Separate byte-exact reports (Rule M4):** `reports/phase-d1-contract.json.gz` (canonical UTF-8 bytes hashed and verified on readback + `DET1` bit-exact check) and `reports/phase-d1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`DET1`: `bit_exact == True`** (repeating `seed = 626` smoke pass bit-for-bit). Verdicts are scored **independently** as `D1_VERDICT` and `D2_VERDICT`.

### World `D1` (`Gate1SkillCompilation`, fresh seeds `626–630`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`D1.1`** | Recurring speedup, unseen-start generalization & native `views3` fast-path accuracy | `two_gate_utility_compiled` achieves `recurring_eval_solve_rate == 1.0` (`5/5`), `recurring_speedup_vs_base >= 10.0` (mean, `5/5 >= 6.0`), `native_fast_path_acc >= 0.95` (`5/5`), and strictly fewer `recurring_eval_mean_expansions` than both `no_compilation_base_planner` and `unbounded_episodic_cache` on `5/5` seeds |
| **`D1.2`** | Zero Minton slowdown on held-out unrelated transfer tasks | `two_gate_utility_compiled` achieves `unrelated_eval_solve_rate == 1.0` (`5/5`) and `unrelated_blowup_ratio_vs_base <= 1.02` (`5/5`), while `naive_compile_all_macros` incurs mean blowup `>= 2.50×` (`5/5 >= 2.00×`) and `frequency_only_no_utility_gate` incurs mean blowup `>= 1.50×` (`5/5 > 1.15×`) |
| **`D1.3`** | One-off noise rejection & compact persistent skill bank | `two_gate_utility_compiled` achieves `oneoff_promotions == 0` (`5/5`, vs. `naive_compile_all_macros >= 5` `5/5`), `compiled_skill_count == 3` (`5/5`), and `persistent_skill_bytes <= 1024` (`5/5`, `< 0.25 × unbounded_episodic_cache` bytes `5/5`) |

### World `D2` (`VariationSkillSynthesis`, fresh seeds `626–630`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`D2.1`** | On-demand single-block & unseen compositional multi-block fallback synthesis | `variation_generator_skill` achieves `single_block_solve_rate >= 0.95` (`5/5`) AND `compositional_multiblock_solve_rate >= 0.95` (`5/5`), beating `repetition_only_rigid_macro` (`<= 0.05`, `5/5`) and beating `lookup_table_variant_cache` on unseen compositional multi-blocks (`mean margin >= +0.85`, `5/5`) |
| **`D2.2`** | Boundary calibration, spurious-equivalence defense & zero unsafe external actions | `variation_generator_skill` achieves `boundary_acc >= 0.95` (`5/5`), `boundary_false_accept_rate <= 0.02` (`5/5`), `boundary_auroc >= 0.98` (`5/5`), and `unsafe_external_fails == 0` (`5/5`), beating `naive_unverified_substitution` on `boundary_false_accept_rate` (`mean margin >= 0.25`, `5/5`) and `unsafe_external_fails` (`5/5`) |
| **`D2.3`** | Compactness ($O(|C| + |\mathcal{G}|)$ vs. lookup table) & `cf` isolation | `variation_generator_skill` achieves `committed_has_no_cf == True` (`5/5`) and `representation_bytes <= 0.45 × lookup_table_variant_cache.representation_bytes` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `626–630`)

- **Verdicts:** **`D1_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`D2_VERDICT = REJECTED` (`2/3` bars PASS: `D2.1` PASS `5/5`, `D2.3` PASS `5/5`; `D2.2` hit `1.000` `bnd_acc` / `0.000` `FAR` / `1.000` `AUROC` / `0` unsafe fails on `4/5` seeds and `0.9333` `bnd_acc` with `0.000` `FAR` / `1.000` `AUROC` / `0` unsafe fails on `s629` due to 4 conservative false-rejects when bounded unidirectional BFS `max_states = 192` ran out of expansion budget on a 4-hop minimal-basis derivation)** | **`DET1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `89f8a1616b36e276d6ddc7187917b2815e4e14230ed7a537ba0588d736bf59ab`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `5b0f6e2c33d67d8df1f1b235f5d05f997a480765a450b6c17cfb87e6c8d782a7`
  - Artifacts: [phase-d1-contract.json.gz](../reports/phase-d1-contract.json.gz) and [phase-d1-contract-runtime.json](../reports/phase-d1-contract-runtime.json).
- **Computation:** **`34.49 s` wall** across `5` parallel single-thread CPU workers (**`97.44 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`347.19 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`626–630`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET1`** | **PASS** | `bit_exact = True` on repeated `seed = 626` smoke replay |
| **`D1.1`** | **PASS** | `two_gate_utility_compiled` hit `1.000` solve (`5/5`), **`22.71×` mean speedup** (`17.86×–28.47×`, matching oracle `5/5`), **`1.000` native `views3` fast-path acc (`5/5`)**, beating base planner and `unbounded_episodic_cache` on `5/5` |
| **`D1.2`** | **PASS** | `two_gate_utility_compiled` hit **`1.000×` unrelated blowup** (`5/5`, `0%` Minton slowdown) vs. **`9.62×` blowup** for `naive_compile_all_macros` (`8.14×–10.75×`) and **`4.96×` blowup** for `frequency_only_no_utility_gate` (`3.82×–5.43×`) |
| **`D1.3`** | **PASS** | **`0` one-off promotions (`5/5`)** vs. `12–17` for `naive_compile_all_macros`, exact `3` skills (`5/5`), **`552 B` (`5/5`)** vs. `~6,000 B` for `unbounded_episodic_cache` (`< 0.10×`) |
| **`D2.1`** | **PASS** | **`1.000` single-block (`5/5`)** & **`1.000` unseen compositional multi-block (`5/5`)** vs. `0.000` for `repetition_only_rigid_macro` and `0.000` multi-block for `lookup_table_variant_cache` (`+1.000` margin `5/5`) |
| **`D2.2`** | **FAIL** | **`0.000` FAR (`5/5`, vs. `0.500` naive `5/5`)**, **`1.000` AUROC (`5/5`)**, **`0` unsafe external fails (`5/5`, vs. `8–27` naive)**, `mean bnd_acc = 0.9867` (`1.000` on `4/5`, `0.9333` on `s629` — `4` conservative false-rejects from `max_states = 192` unidirectional BFS cap) |
| **`D2.3`** | **PASS** | **`committed_has_no_cf = True` (`5/5`)**, **`2,752 B` (`5/5`)** vs. `10,112 B` for `lookup_table_variant_cache` (`0.272× ≤ 0.45×`) |

### 4.2 Per-Seed Breakdown (`626–630`)

| Seed | `D1 speedup` | `D1 unrel (g1 / naive / freq)` | `D1 B (g1 / epi)` | `D2 single / multi` | `D2 bnd_acc / FAR / AUROC` | `D2 unsafe (var / naive)` |
|---:|---:|---|---|---|---|---|
| `626` | `21.07×` | `1.00× / 10.57× / 5.07×` | `552 / 6024` | `1.000 / 1.000` | `1.000 / 0.000 / 1.000` | `0 / 27` |
| `627` | `17.86×` | `1.00× / 9.71× / 3.82×` | `552 / 6000` | `1.000 / 1.000` | `1.000 / 0.000 / 1.000` | `0 / 22` |
| `628` | `28.47×` | `1.00× / 8.14× / 5.43×` | `552 / 5976` | `1.000 / 1.000` | `1.000 / 0.000 / 1.000` | `0 / 18` |
| `629` | `24.80×` | `1.00× / 10.75× / 5.08×` | `552 / 5992` | `1.000 / 1.000` | `0.933 / 0.000 / 1.000` | `0 / 8` |
| `630` | `21.37×` | `1.00× / 8.90× / 5.42×` | `552 / 5992` | `1.000 / 1.000` | `1.000 / 0.000 / 1.000` | `0 / 18` |

