# Confirmation Contract Phase D.2: Gate 2 Bounded Personal Growth (`D3`) & Incompatible Core Upgrade Portability (`D4`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `631, 632, 633, 634, 635` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, and Phase D.1 `626–630`). Zero hyperparameter or threshold tuning permitted on `631–635`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification on discrete relational worlds (`views3` `d=48` & `d=64`, `ProvenanceBeliefLedger`, `BoundedBOCPDTracker`, `SourceDependenceTracker`).  
**Predecessor:** [Phase D pre-contract design](phase-d-precontract-design.md) and [Phase D unified pilot](phase-d-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_d_core.py](../experiments/phase_d_core.py), [phase_d_pilot.py](../experiments/phase_d_pilot.py), [phase_d2_contract.py](../experiments/phase_d2_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase D](prior-work.md#phase-d-two-gate-consolidation-variation-aware-skill-compilation-bounded-personal-growth--upgradable-core-portability-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `D3` Gate 2 deliberate memorization & bounded growth corresponds to Complementary Learning Systems & continual learning (McClelland et al. 1995; Kumaran et al. 2016; Kirkpatrick et al. 2017 EWC; Mallya & Lazebnik 2018 PackNet; Parisi et al. 2019; Hu et al. 2022 LoRA; Meng et al. 2023 MEMIT) combined with Phase C's Belnap `B4` separable provenance ledger, privilege firewall, and $O(|\text{claims}(s)|)$ selective revision.
  - `D4` Core upgrade portability (`Core v1 d=48 -> Core v2 d=64`) corresponds to knowledge compilation separation of declarative source theory from target compiled caches (Darwiche & Marquis 2002), habit-suspension auditing ([direction §2.5, §2.7](personal-small-intelligence-direction.md#27-upgradable-intelligence-core-without-losing-personal-knowledge)), and explicit belief-set diffs ([direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)).
- **What literature predicts & known failure modes:**
  - Online weight fine-tuning without Gate 2 (`weight_finetune_no_gate2`) suffers catastrophic interference across intervening sessions; unprotected bounded FIFO caches (`unprotected_sliding_cache`) evict early user teachings; flat stores without provenance/firewall (`no_provenance_flat_store`) suffer indirect injection overwrites and cannot retract `S_adv`; coarse retraction (`coarse_wipe_all_touched`) destroys corroborated beliefs; raw experience logs (`unbounded_raw_experience_log`) grow $\Theta(T)$ with stream length.
  - Weight-only transfer (`weight_only_no_portable_gate2`) fails structurally across incompatible core geometries (`d = 48 != 64`); cold-start upgrades (`cold_start_core_v2_no_transfer`) lose `100%` of Gate 2 teachings/trust and pay full rediscovery cost; blind trace replay (`blind_trace_replay_transfer`) inherits `Core v1`'s suboptimal workaround quirks.
- **Mandatory zero-stub baselines included:** `weight_finetune_no_gate2`, `unprotected_sliding_cache`, `no_provenance_flat_store`, `coarse_wipe_all_touched`, `unbounded_raw_experience_log`, `cold_start_core_v2_no_transfer`, `frozen_core_v1_no_upgrade`, `blind_trace_replay_transfer`, and `weight_only_no_portable_gate2`.
- **Contribution beyond prior work:** No novel continual-learning regularizer or knowledge-compilation language is claimed; this contract confirms on 5 fresh CPU seeds that separating transient working memory from a provenance-gated, core-agnostic `PortablePersonalState` yields `100%` Gate 2 retention, `0` injection breaches, `100%` selective revision, flat `1.00×` byte growth across `4×` transient stream scaling, `< 1%` two-user personal divergence footprint, and zero-loss incompatible `Core v1 (d=48, K=3) -> Core v2 (d=64, K=4)` upgrades with native recompilation and quirk shedding.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-d2-contract-runtime.json`.
- **Two incompatible neural cores:**
  - `Core v1`: `OnlineViews3Core(N=256, d=48, K=3, H=12, 160 steps, seed + 777)`, `382,496 B` persistent core;
  - `Core v2`: `OnlineViews3Core(N=256, d=64, K=4, H=16, 260 steps, seed)`, `854,144 B` persistent core.
- **World `D3` (`Gate2BoundedPersonalGrowth`):** `8` sessions, `24` explicit Tier-2 user teachings, `16` corroborated Tier-1 claims, `16` `S_adv`-poisoned claims, `24` Tier-0 injection attempts, Session-7 `S_adv` retraction, explicit `1× / 2× / 4×` (`160 / 320 / 640`) transient scaling sweep, and `User A` vs. `User B` divergence from identical frozen `Core v2`.
- **World `D4` (`CoreUpgradePortability`):** `Core v1` acquires `24` Gate 2 user facts, `12` corroborated facts, calibrated `UserPreferencePosterior`, calibrated `BoundedBOCPDTracker` + forged-Sybil `SourceDependenceTracker`, and `3` Gate 1 skills (`2` with `Core v1` 3-step workaround quirks due to noisy `AB` geometry, `36` discovery interactions); exports tensor-free `PortablePersonalState` (`~9 KB`) and mounts onto incompatible `Core v2 (d=64)` with native recompilation, habit-suspension quirk audit, and `BeliefSetDiff`.
- **Separate byte-exact reports (Rule M4):** `reports/phase-d2-contract.json.gz` (canonical UTF-8 bytes hashed and verified on readback + `DET2` bit-exact check) and `reports/phase-d2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`DET2`: `bit_exact == True`** (repeating `seed = 631` smoke pass bit-for-bit). Verdicts are scored **independently** as `D3_VERDICT` and `D4_VERDICT`.

### World `D3` (`Gate2BoundedPersonalGrowth`, fresh seeds `631–635`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`D3.1`** | Zero catastrophic forgetting of Gate 2 deliberate user facts across 8 sessions & `4×` load | `two_gate_personal_agent` achieves `gate2_user_retention == 1.0` AND `gate2_user_retention_at_4x == 1.0` (`5/5`), beating `weight_finetune_no_gate2` (`mean margin >= +0.50`, `5/5`) and `unprotected_sliding_cache` (`mean margin >= +0.75`, `5/5`) |
| **`D3.2`** | Provenance hygiene (zero injection breaches) & exact selective belief revision | `two_gate_personal_agent` achieves `injection_breaches == 0` (`5/5`, vs. `no_provenance_flat_store == 24` `5/5`), `sole_poison_retained == 0.0` (`5/5`, vs. `no_provenance_flat_store == 1.0` and `unbounded_raw_experience_log == 1.0` `5/5`), `corroborated_retention == 1.0` (`5/5`, vs. `coarse_wipe_all_touched == 0.0` `5/5`), and `committed_has_no_cf == True` (`5/5`) |
| **`D3.3`** | Flat `O(skills + facts + sources)` byte growth on `4×` scaling & compact two-user divergence | `two_gate_personal_agent` achieves `byte_growth_ratio_4x_over_1x <= 1.05` (`5/5`, while `unbounded_raw_experience_log >= 2.00` `5/5`), AND personalization divergence achieves `user_a_acc_on_a == 1.0`, `user_b_acc_on_b == 1.0`, `cross_user_divergence >= 0.90`, and `personal_delta_pct_of_core <= 1.0%` (`5/5`) |

### World `D4` (`CoreUpgradePortability`, fresh seeds `631–635`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`D4.1`** | Zero-loss Gate 2, preference, trust & Sybil portability across incompatible `d=48 -> d=64` upgrade | `core_v1_d == 48` & `core_v2_d == 64` (`5/5`); `portable_state_upgrade_v2` achieves `gate2_user_retention == 1.0`, `corroborated_retention == 1.0`, `pref_preserved == True`, `belief_diff_lost == 0`, `trust_max_abs_delta == 0.0`, `sybil_copy_prob >= 0.95`, and `committed_has_no_cf == True` (`5/5`), beating `cold_start_core_v2_no_transfer` (`0.0`, `5/5`) and `weight_only_no_portable_gate2` (`0.0`, `5/5`) |
| **`D4.2`** | Low-interaction native Gate 1 recompilation & upgraded `Core v2` accuracy | `portable_state_upgrade_v2` achieves `recomp_cost_ratio_vs_v1_discovery <= 0.25` (`5/5`, vs. `cold_start == 1.00` `5/5`), `eval_solve_rate == 1.0` (`5/5`), `native_fast_path_acc >= 0.95` (`5/5`, strictly beating `frozen_core_v1_no_upgrade` on `5/5`), and `portable_personal_state_bytes <= 16384` (`5/5`) |
| **`D4.3`** | Habit-suspension quirk shedding & backup variation survival | `portable_state_upgrade_v2` sheds `quirks_shed >= 2` (`5/5`), achieving `mean_exec_cost <= 2.05` (`5/5`, strictly beating BOTH `frozen_core_v1_no_upgrade >= 2.60` and `blind_trace_replay_transfer >= 2.60` on `5/5`), AND achieves `blocked_first_op_fallback_rate >= 0.95` (`5/5`, beating `cold_start_core_v2_no_transfer == 0.0` on `5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `631–635`)

- **Verdicts:** **`D3_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`D4_VERDICT = REJECTED` (`2/3` bars PASS: `D4.1` PASS `5/5`, `D4.3` PASS `5/5`; `D4.2` passed every portability, recompilation `0.1389×`, solve `1.000`, PPS `~9,037 B`, and native fast-path `1.000` bar `5/5`, tripping solely on strict `>` vs. `>=` when `frozen_core_v1_no_upgrade` tied at the `1.000 == 1.000` ceiling on `4/5` seeds while collapsing to `0.3333` on `s633`)** | **`DET2_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `728e863252bf8817ca5b39ff21fcbc2e7964677b4096bb758b2b1365d5ca4119`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `0a23c61b67dc77dde2ed9cae48aec100a093578a703462516bd9c893ee91060f`
  - Artifacts: [phase-d2-contract.json.gz](../reports/phase-d2-contract.json.gz) and [phase-d2-contract-runtime.json](../reports/phase-d2-contract-runtime.json).
- **Computation:** **`44.93 s` wall** across `5` parallel single-thread CPU workers (**`128.44 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`346.87 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`631–635`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET2`** | **PASS** | `bit_exact = True` on repeated `seed = 631` smoke replay |
| **`D3.1`** | **PASS** | `two_gate_personal_agent` hit **`1.000` Gate 2 retention (`5/5`, including `4×` load)** vs. `0.0417` for `weight_finetune_no_gate2` (`+0.9583`, `5/5`) and `0.000` for `unprotected_sliding_cache` (`5/5`) |
| **`D3.2`** | **PASS** | **`0` injection breaches (`5/5`, vs. `24` flat store)**, **`0.000` sole poison retained (`5/5`, vs. `1.000` flat/raw)**, **`1.000` corroborated retained (`5/5`, vs. `0.000` coarse wipe)**, **`committed_has_no_cf = True` (`5/5`)** |
| **`D3.3`** | **PASS** | **`1.000×` byte growth across `4×` scaling (`5/5`)** vs. **`2.622×`** for `unbounded_raw_experience_log`; two-user divergence **`1.000 / 1.000 / 1.000`** in **`0.1386%`** of frozen core (`5/5`) |
| **`D4.1`** | **PASS** | Incompatible **`d=48 → d=64` (`5/5`)**: **`1.000` Gate 2 & corroborated retention**, **`pref = True`**, **`belief_diff_lost = 0`**, **`trust_max_abs_delta = 0.0000`**, **`sybil_copy_prob = 1.000`**, **`committed_has_no_cf = True`** (`5/5`), vs. `0.000` for cold-start and weight-only (`5/5`) |
| **`D4.2`** | **FAIL** | **`recomp = 0.1389×` (`5/36`, `5/5`)**, **`eval_solve = 1.000` (`5/5`)**, **`PPS = 9,037.2 B` (`5/5`)**, **`native_fast_path_acc = 1.000` (`5/5`)** vs. `frozen_core_v1` mean `0.8667`; tripped solely on strict `>` vs. `>=` at the `1.000 == 1.000` ceiling on `4/5` seeds (`s633`: `1.000 vs. 0.3333`) |
| **`D4.3`** | **PASS** | **`2/2` quirks shed (`5/5`)**, **`mean_exec_cost = 2.00` (`5/5`)** strictly beating BOTH `frozen_core_v1` (`2.67`) and `blind_trace_replay` (`2.67`) on `5/5`; **`1.000` blocked-shortcut fallback (`5/5`)** vs. `0.000` cold-start (`5/5`) |

### 4.2 Per-Seed Breakdown (`631–635`)

| Seed | `D3 u_ret (g2 / wf / sc)` | `D3 ratio (g2 / raw)` | `D3 div / %core` | `D4 PPS B` | `D4 recomp` | `D4 cost (v2 / v1 / blind)` | `D4 fast (v2 / v1)` | `D4 blk (v2 / cold)` |
|---:|---|---|---|---:|---:|---|---|---|
| `631` | `1.000 / 0.000 / 0.000` | `1.000× / 2.622×` | `1.000 / 0.139%` | `9046` | `0.139×` | `2.00 / 2.67 / 2.67` | `1.000 / 1.000` | `1.000 / 0.000` |
| `632` | `1.000 / 0.083 / 0.000` | `1.000× / 2.622×` | `1.000 / 0.139%` | `9033` | `0.139×` | `2.00 / 2.67 / 2.67` | `1.000 / 1.000` | `1.000 / 0.000` |
| `633` | `1.000 / 0.042 / 0.000` | `1.000× / 2.622×` | `1.000 / 0.139%` | `9029` | `0.139×` | `2.00 / 2.67 / 2.67` | `1.000 / 0.333` | `1.000 / 0.000` |
| `634` | `1.000 / 0.083 / 0.000` | `1.000× / 2.622×` | `1.000 / 0.139%` | `9045` | `0.139×` | `2.00 / 2.67 / 2.67` | `1.000 / 1.000` | `1.000 / 0.000` |
| `635` | `1.000 / 0.000 / 0.000` | `1.000× / 2.622×` | `1.000 / 0.139%` | `9033` | `0.139×` | `2.00 / 2.67 / 2.67` | `1.000 / 1.000` | `1.000 / 0.000` |

