# Phase I.2 Boundary Checkpoint — Causal Compositional Constructor Closure (`seed 660`)

> **Verdict:** **FROZEN AS COMPLETED DIAGNOSTIC MILESTONE AT COMMIT `f27bd34` (`seed 660` SMOKE HOLD: `10 / 22` PASS BARS); CONFIRMATION SEEDS `746–750` PRESERVED UNBURNED.**
> `src/phase_i2_core/` (`SHA-256 4bbf760b90f4097d0a340267a92405303be8c1e2863998bffbeb2c54309e921e`, `10` files, `17,484` LOC), `src/phase_i_core/` (`SHA-256 3410c31f...`), `src/trained_core/` (`SHA-256 16bc09a7...`), and `src/general_core/` (`SHA-256 e3c3f115...`) are permanently frozen without a `Phase I.2-v2` symbolic patching loop. Subsequent work transitions under [language-independent-architecture.md](language-independent-architecture.md) to a **host-language-independent, purely numerical relational-matrix core**.

**Frozen Artifacts & Smoke Receipts ([computation-reporting.md](computation-reporting.md)):**
- Design, Diagnosis & Contract: [phase-i2-design.md](phase-i2-design.md) (`d85c366`), [phase-i2-regression-diagnosis.md](phase-i2-regression-diagnosis.md), [phase-i2-remediation.md](phase-i2-remediation.md), [phase-i2-contract.md](phase-i2-contract.md) (frozen at `dac0d14`), and [phase-i2-smoke-results.md](phase-i2-smoke-results.md) (`f27bd34`).
- Deterministic & Runtime Receipt Pair (`mtime=0`, `git_at_start.dirty == false`, `git_at_end.dirty == false` on `dac0d14`):
  - `reports/phase-i2-smoke.json.gz`
  - `reports/phase-i2-smoke-runtime.json`
- Unused reserved confirmation seeds: **`746, 747, 748, 749, 750`** (`0` runs executed).

---

## 1. Empirical Outcome on Held-Out `seed 660` (`10 / 22` Bars Passed)

### 1.1 Tier A Target Competence & Orthogonal `C3` Mechanism Controls

| Arm | `C1` Late (Early) | `C2` Late (Early) | `C3` Late (Early) | `C3` Overall | `C3` Outer Exp / Solve | `C3` AST Nodes (`Progs`) |
|---|---:|---:|---:|---:|---:|---:|
| **`causal_constructor_full` (`views3`)** | `0.625 (0.50)` | `0.125 (0.33)` | `0.375 (0.17)` | `0.3125` | `12,713.4` | `31 (5)` |
| **`matched_simple_transition_baseline` (`simple_mlp`)** | **`1.000 (1.00)`** | **`1.000 (0.67)`** | *not run* | — | — | — |
| `no_l2_setter_confirm_ablation` | — | — | **`1.000 (0.33)`** | `0.6875` | `3,378.7` | `48 (8)` |
| `no_cf_pruning_stitch_ablation` | — | — | **`0.875 (0.50)`** | **`0.7500`** | **`1,307.2`** | `45 (4)` |
| `fixed_skill_families_i1_baseline` | — | — | **`0.625 (0.50)`** | `0.6250` | `9,546.2` | `14 (2)` |
| `backward_relevance_slicing_ablation` | — | — | `0.375 (0.17)` | `0.2500` | `12,487.0` | `47 (8)` |
| `flat_synthesized_constructor_ablation` | — | — | `0.375 (0.17)` | `0.3125` | `13,513.4` | `45 (5)` |
| `interpreted_constructor_ablation` | — | — | `0.375 (0.17)` | `0.3125` | `12,703.4` | `31 (5)` |
| `no_transport_s_nodes_ablation` | — | — | `0.250 (0.17)` | `0.2500` | `13,655.0` | `31 (5)` |
| `l1_observational_system_baseline` | — | — | `0.000 (0.00)` | `0.0625` | `7,908.0` | `44 (4)` |
| `cold_start_full` | `0.000` | `0.125` | `0.000` | `0.0000` | `3,787.0` | `0 (0)` |
| `continual_weights_only_no_vocab` | `0.125` | `0.250` | `0.000` | `0.0000` | `1,399.0` | `0 (0)` |
| `incompatible_curriculum_control` | `0.000` | `0.250` | `0.000` | `0.0000` | `1,331.0` | `35 (4)` |
| `no_latent_var_invention` | `0.000` | `0.250` | `0.000` | `0.0000` | `3,958.0` | `7 (1)` |
| `untrained_random_weights_core` | `0.000` | `0.000` | `0.000` | `0.0000` | `0.0` | `0 (0)` |

*Note:* `C1_recycled_ids` (`causal_constructor_full`) achieved **`1.000` late solve** (PASS).

### 1.2 Tier B Continual External Stream (`B1–B6`)

| Stage / Check | `causal_constructor_full` (`views3`) | `simple_mlp` | `cold_start_full` | `untrained` | Bar Verdict |
|---|---:|---:|---:|---:|---|
| **`B1_clutrr` (`k=3..6` / `k=5,6`)** | **`0.920 / 0.940`** | `0.820` (`k=5,6`) | — | `< chance` | **PASS** |
| **`B2_alchemycraft`** | **`1.000`** | **`1.000`** | — | `0.000` | **PASS** *(Contact SCM fixed `v6`'s `0.00`)* |
| **`B3_unlock`** | **`1.000`** | **`1.000`** | — | `0.000` | **PASS** |
| **`B4_boxpush`** | `0.400` | **`1.000`** | — | `0.000` | **FAIL** *(regressed from `1.00`)* |
| **`B5a_doorkey_5x5` (late / early $\Delta$)** | **`1.000 / +0.75`** | **`1.000`** | `0.25` early | `0.000` | **PASS** |
| **`B5b_hiddenlock` (late / early $\Delta$)** | **`0.833 / +0.75`** | `0.667` | `0.000` | `0.000` | **PASS** *(0 confirmed setters; provisional solved)* |
| **`B5c_pickup_loc`** | `0.250` | `0.250` | **`0.875`** | `<= 0.125` | **FAIL** *(continual stream interference)* |
| **`B5d_symbolic_alchemy`** | **`227.50`** | `5.50` | — | `< chance` | **PASS** |
| **`B6_retention` (`clutrr/alch/unlk/box`)** | **`>= 1.00` all 4** | — | — | — | **PASS** |
| **Anti-Minton / `PI02` (`40/40`)** | `1.00×` / `2,120,386 B` | `< 0.60 MiB` | — | `calls > 0` | **PASS** |
| **Single-Thread Latency (`<= 8.0 ms`)** | `29.9 ms` (`C1`), `42.1 ms` (`B5c`) | — | — | — | **FAIL** *(`9 / 64` tracks `> 8.0 ms`, max `84.9 ms`)* |

---

## 2. Compute & Selection Cost Ledger ([computation-reporting.md](computation-reporting.md))

| Phase | Scope / Seeds | Commit | Workers | Wall Time (s) | Parent CPU (s) | Aggregate Worker CPU (s) | Max Worker RSS (KiB) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| Pre-freeze diagnosis | Dev `31, 32, 35, 37` | untracked | `1` | `>= 589.88` | — | `>= 589.66` | — | Lower bound across 15 logged runs ([phase-i2-regression-diagnosis.md](phase-i2-regression-diagnosis.md)) |
| Remediation tuning | Dev `31, 33, 35, 37` | untracked | `1` | *unmeasured (~60 runs)* | — | *~3,600–36,000 est.* | — | ~60 single-thread curriculum/stream runs (`1–10` CPU min each, [phase-i2-contract.md](phase-i2-contract.md)) |
| Pre-smoke runner dry run | Dev `seed 31` | pre-`dac0d14` | `12` | `372.9` | — | `3,733.7` | `714,556` | `17 / 22` bars on `seed 31` |
| **Frozen Smoke (`seed 660`)** | **`seed 660`** | **`dac0d14`** | **`3`** | **`582.0814`** | **`0.0496`** | **`1,723.4686`** | **`712,788`** | **`10 / 22` bars — HOLD; `746–750` unburned** |

*Selected `C3` sleep-phase cost comparison on `seed 660` (`reports/phase-i2-smoke-runtime.json`):*
- **Rollout deletion vs. symbolic backward slice (`H1b`):** `causal_constructor_full` spent `1.5506 s` on Step-2 rollout pruning + `1.8236 s` on synthesis/Step-3 validation (`3.3742 s` total), whereas `backward_relevance_slicing_ablation` spent **`0.0290 s`** on backward slicing (`53.4×` faster pruning) + `0.1540 s` on synthesis/validation (`0.1830 s` total = **`18.4×` cheaper**) at the **exact same `0.167` early / `0.375` late solve rate**.
- **Bytecode VM vs. AST interpreter:** `bytecode_compile_time_s = 0.00027 s`, with negligible total inference difference (`43.59 s` bytecode vs. `43.36 s` AST interpreter) because Python state/binding overhead dominated VM dispatch.

---

## 3. Architectural Conclusions & Why We Pivot Instead of Running `I.2-v2`

1. **What worked (`[read: local receipt]`):**
   - Contact-conditioned local applicability fixed `Phase I.1-v6`'s `B2_alchemycraft` regression (`0.00 -> 1.00`), relative-entropy `V2` triggering lifted `B5b_hiddenlock` (`0.50 -> 0.833` late, `+0.75` early over cold start), `3`-state transport beat unconditional zero-shot transfer on `C3` (`0.375` vs. `0.250`), `B6` retention held at `>= 1.00` across all four stages, and `Views3` maintained a `+0.12` unseen multi-hop margin over `SimpleMLP` on `CLUTRR` (`0.94` vs. `0.82` on `k=5,6`).
2. **What the orthogonal controls falsified (`[read: local receipt, derived]`):**
   - **Heavy symbolic gates hurt sample-limited interactive transfer:** On `C3`, removing rollout pruning (`no_cf_pruning_stitch_ablation`: `0.875` late) and removing multi-episode randomized setter confirmation (`no_l2_setter_confirm_ablation`: `1.000` late) both **strongly outperformed** `causal_constructor_full` (`0.375` late). Stitch's arity/MDL compression already omitted the extra bell parameter without rollout deletion, while `6+`-episode confirmation budgets starved `16`-episode target stages.
   - **Hierarchy (`InvokeModule`) and bytecode compilation gave compression without solve gains on 2-stage horizons:** `flat_synthesized_constructor_ablation` (`0.375` late, `0.3125` overall) and `interpreted_constructor_ablation` (`0.375` late, `0.3125` overall) tied `causal_constructor_full` (`0.375` late, `0.3125` overall), while `fixed_skill_families_i1_baseline` (`0.625`) solved more often with lower latency.
   - **Host-language symbolic complexity (`17,484` LOC) overfitted dev seeds and obscured a core `Views3` interactive transition bottleneck:** Patches tuned on dev seeds `31–37` (`1.00` dev target solve) failed to generalize to `seed 660` (`0.125–0.625`) and pushed P50 step latency to `29.9–84.9 ms`, while `SimpleMLP` (`0.46 MiB`) solved **`1.00` on `C1`, `1.00` on `C2`, and `1.00` on `B4 BoxPush`** where `Views3` scored `0.625`, `0.125`, and `0.400`.
3. **Architectural Reset Principle ([language-independent-architecture.md](language-independent-architecture.md)):**
   - Rather than adding further Python symbolic patches in an `I.2-v2` loop, `Phase I.2` is closed here with `746–750` unburned. Future cores must satisfy **strict programming-language independence** (pure numerical tensors and relational-matrix coordinates, zero string role/kind tags, zero Python AST skill trees), starting from the targeted diagnosis of why `Views3`'s bilinear applicability scoring trailed `SimpleMLP` on `C1`, `C2`, and `B4` ([phase-i2-views3-vs-mlp-diagnosis.md](phase-i2-views3-vs-mlp-diagnosis.md)).
