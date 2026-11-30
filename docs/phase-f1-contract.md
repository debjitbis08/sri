# Confirmation Contract Phase F.1: Real-World CSLB/McRae Open-World Concept Learning (`F1`) & Defeasible Taxonomy / Track 1c Noisy CSP / Meta-Rules (`F2`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `656, 657, 658, 659, 660` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, Phase D `626–640`, Phase E `641–655`, and Phase F.2 `661–665`). Zero hyperparameter or threshold tuning permitted on `656–660`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Developmental real-world child-scale grounding on genuine empirical human multimodal property norms (**CSLB**, Devereux et al. 2014, `599` concepts; **McRae**, McRae et al. 2005, `511` concepts) under strict zero-harness-crutch rules.  
**Predecessor:** [Phase F / Unified Core v0 pre-contract design](phase-f-precontract-design.md), unit tests [test_phase_f_core.py](../tests/test_phase_f_core.py) (`7/7` PASS), and [Phase F dev pilot](phase-f-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f1_contract.py](../experiments/phase_f1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `F1` open-world pair-masked consolidation corresponds to Open-World / Positive-Unlabeled (PU) relational learning (Elkan & Noto 2008; Kiryo et al. 2017; Bekker & Davis 2020) over empirical human property norms (McRae et al. 2005; Devereux et al. 2014 CSLB), paired with zero-SVD Frobenius-L2 sensory docking (Track 3) and anchor-outward verbal docking (A3).
  - `F2` defeasible taxonomic inheritance corresponds to non-monotonic specificity-ordered default inheritance (Reiter 1980; Touretzky 1986; Horty 1994) and developmental taxonomic induction (Gelman & Markman 1986; Keil 1989); noisy multi-property CSP solving corresponds to Maintaining Arc Consistency + damped min-sum log-odds BP (`Track 1c`, Mackworth 1977; Sabin & Freuder 1994; Dechter 2003); zero-shot caregiver relation definitions correspond to fact/operator-level meta-rules (`amortized-introduction-v1`).
- **Mandatory zero-stub baselines included:** `closed_world_row_bce_core` (the exact `phase_a_core.py:210-240` `avail[a, s]` row-dense closed-world bug), `fixed_catalog_frozen_slots`, `flat_feature_pivot_only` (1-NN perceptual feature baseline without taxonomic defaults), `hard_ac3_no_soft_bp`, and `code_mlp_inverse_baseline` (real PyTorch `Enc` code-MLP inverse predictor).
- **Contribution beyond prior work:** No novel PU risk estimator, defeasible logic, or BP algorithm is claimed; this contract confirms on 5 fresh CPU seeds over real human CSLB + McRae property norms that Unified Core v0 (`< 5 MB`, `H = 32`) eliminates closed-world false-negative poisoning, generalizes zero-shot to noisy unseen CSLB concepts and across human studies to McRae (2005), grows dynamically with zero drift, and resolves `SOMETIMES → U` and noisy real-concept CSPs without false-SAT collapse.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds and max worker peak RSS recorded separately in `reports/phase-f1-contract-runtime.json`.
- **Track `F1` (`FullCSLBOpenWorldAndMcRaeTransfer`):** Per seed, samples `160` rich real CSLB concepts (`>= 3` empirical traits: `128` seen + `32` completely held-out unseen concepts) + `40` recurring normalized CSLB property entities + `6` purely verbal super-kinds (`P_z = 32` empirical CSLB SVD perceptual space). Holds out `30%` of co-true pairs on multi-trait seen concepts; evaluates (i) seen held-out co-true vs. explicit refutations, (ii) `32` unseen CSLB concepts docked zero-shot with `sigma = 0.08` sensory noise, (iii) held-out **McRae (2005)** concept-property pairs (including McRae-only concepts absent from CSLB) projected into the trained CSLB core, and (iv) `5` purely verbal entities (`z = None`) + zero-shot `contains = inverse_of(inside)` dynamic relation append (`< 5 MB`, target `~1.9 MB` persistent bytes).
- **Track `F2` (`DefeasibleTaxonomyCSPAndMetaRules`):** Per seed, runs (i) `24`-case defeasible taxonomy battery (parent defaults, real biological exceptions `penguin/ostrich/whale/dolphin/bat`, novel verbal `dax/blicket/wug` `SOMETIMES → U`, Nixon diamond `DISPUTED`), (ii) `24` noisy real-CSLB multi-property SAT CSPs (`-0.35` false-negative edge) + `12` genuinely UNSAT negative-control CSPs, and (iii) zero-shot caregiver `inverse_of` and `synonym_of` meta-rules (`0` examples) vs. real PyTorch `code_mlp_inverse_baseline`.
- **Separate byte-exact reports (Rule M8):** `reports/phase-f1-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET1` bit-exact replay on `seed = 656`) and `reports/phase-f1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts)

Both tracks require global determinism bar **`DET1`: `bit_exact == True`** (repeating `seed = 656` bit-for-bit). Verdicts are scored **independently** as `F1_VERDICT` and `F2_VERDICT`.

### Track `F1` (`FullCSLBOpenWorldAndMcRaeTransfer`, fresh seeds `656–660`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F1.1`** | Open-world pair-masked CSLB recall, AUROC & refutation hygiene vs. closed-world bug | `unified_core_v0_open_world` achieves `heldout_cotrue_auroc >= 0.95` (`5/5`), `heldout_cotrue_recall >= 0.90` (`5/5`, beating `closed_world_row_bce_core` by `>= +0.25` `5/5` and `>= +0.30` 5-seed mean), `heldout_cotrue_false_poisoned_rate <= 0.10` (`5/5`, `<= 0.50×` of closed-world `5/5`), and `explicit_refutation_rej_acc >= 0.95` (`5/5`) |
| **`F1.2`** | Zero-shot unseen noisy CSLB concepts & cross-study McRae (2005) transfer | `unseen_cslb_noisy_auroc >= 0.92` (`5/5`, 5-seed mean `>= 0.95`) AND `mcrae_cross_study_auroc >= 0.90` (`5/5`, 5-seed mean `>= 0.93`) |
| **`F1.3`** | Dynamic verbal entity docking, zero-shot inverse relation append, zero drift & `< 5 MB` cap | `verbal_dock_acc >= 0.95` (`5/5`, vs. `0.0` `fixed_catalog_frozen_slots`), `zero_shot_inverse_max_err <= 1e-5` (`5/5`), `old_entity_max_drift <= 1e-6` (`5/5`), `old_logit_max_drift <= 1e-5` (`5/5`), and `persistent_bytes_total < 5 MB` (`5/5`) |

### Track `F2` (`DefeasibleTaxonomyCSPAndMetaRules`, fresh seeds `656–660`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F2.1`** | Defeasible taxonomic inheritance, exception override & `SOMETIMES → U` | `unified_core_v0_acc == 1.0` (`5/5`) and `sometimes_to_U_recall == 1.0` (`5/5`), vs. `flat_feature_pivot_only_acc <= 0.65` and `flat_feature_pivot_sometimes_to_U == 0.0` (`5/5`) |
| **`F2.2`** | Track 1c `hard_then_soft_bp` noisy real-CSLB SAT recovery & genuine UNSAT rejection | `hard_then_soft_bp_sat_valid >= 0.90` (`5/5`, beating `hard_ac3_no_soft_bp` by `>= +0.50` `5/5`) AND `hard_then_soft_bp_unsat_false_sat_rate <= 0.05` (`5/5`) on genuine UNSAT negative controls |
| **`F2.3`** | Zero-shot fact/operator meta-relation rules vs. neural code-MLP baseline | `fact_operator_inverse_acc == 1.0` (`5/5`), `fact_operator_synonym_acc == 1.0` (`5/5`), beating `code_mlp_inverse_baseline_acc` by `>= +0.30` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `656–660`)

- **Verdicts:** **`F1_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`F2_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`DET1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `bab95f4e341ceac7be94fc0db878dac2a31fef96bfc21924a80b383f5571a917`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `336a58a0b61a574e4acf15bbf5e58a0b7d590a62b3b1d4bc8f77c8a65dce5f23`
  - Artifacts: [phase-f1-contract.json.gz](../reports/phase-f1-contract.json.gz) and [phase-f1-contract-runtime.json](../reports/phase-f1-contract-runtime.json).
- **Computation:** **`31.12 s` wall** across `5` parallel single-thread CPU workers (**`105.25 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`349.62 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`656–660`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET1`** | **PASS** | `bit_exact = True` on repeated `seed = 656` replay |
| **`F1.1`** | **PASS** | `unified_core_v0_open_world`: **`0.9965` mean AUROC** (`0.9932–0.9982`), **`0.9704` mean held-out co-true recall** (`0.9451–0.9940`, **`+0.415`** above `closed_world_row_bce_core`'s `0.5552`), **`0.0283` mean false-poisoned rate** (`13.6×` lower than closed-world's `0.3857`), **`0.9983` explicit refutation rejection** (`5/5`) |
| **`F1.2`** | **PASS** | **`0.9948` mean AUROC** (`0.9907–0.9992`) on `32` held-out unseen noisy CSLB concepts (`σ = 0.08`) AND **`0.9947` mean AUROC** (`0.9901–0.9985`) on cross-study **McRae (2005)** transfer trained solely on CSLB (2014) (`5/5`) |
| **`F1.3`** | **PASS** | **`1.000` verbal `z = None` docking (`5/5`)**, **`<= 3.8e-6` zero-shot inverse transpose error (`5/5`)**, **`0.0` old entity & logit drift (`5/5`)**, **`1.88 MB` persistent bytes** (`1,874,608–1,876,520 B`, `≪ 5 MB`) |
| **`F2.1`** | **PASS** | Defeasible taxonomy: **`1.000` overall (`5/5`)** & **`1.000` `sometimes → U` (`5/5`)** vs. `flat_feature_pivot_only` **`0.458` overall** & **`0.000` `sometimes → U`** (`5/5`) |
| **`F2.2`** | **PASS** | Track 1c `hard_then_soft_bp`: **`1.000` noisy real-CSLB SAT valid (`0/120` spurious UNSAT)** AND **`0.000` genuine-UNSAT false-SAT (`0/60`)** vs. `hard_ac3_no_soft_bp` **`0.000` SAT valid (`120/120` spurious UNSAT)** (`5/5`) |
| **`F2.3`** | **PASS** | Fact/operator zero-shot meta-rules: **`1.000` inverse & `1.000` synonym (`5/5`)** vs. PyTorch `code_mlp_inverse_baseline` **`0.100` mean** (`0.000–0.500`, `5/5`) |

### 4.2 Per-Seed Breakdown (`656–660`)

| Seed | `F1` OW / CW Recall | `F1` OW / CW Poisoned | `F1` Unseen / McRae AUROC | `F1` Verb / InvErr / Bytes | `F2` Tax (Core/Flat) | `F2` CSP BP / Hard (UNSAT FA) | `F2` Meta (Fact/MLP) |
|---:|---|---|---|---|---|---|---|
| `656` | `0.9737 / 0.5132` | `0.0197 / 0.4276` | `0.9962 / 0.9975` | `1.00 / 0.0 / 1.88 MB` | `1.00 / 0.458` | `1.00 / 0.00 (0.00)` | `1.00 / 0.000` |
| `657` | `0.9697 / 0.5515` | `0.0303 / 0.3879` | `0.9907 / 0.9917` | `1.00 / 1.9e-6 / 1.88 MB` | `1.00 / 0.458` | `1.00 / 0.00 (0.00)` | `1.00 / 0.500` |
| `658` | `0.9451 / 0.4817` | `0.0549 / 0.4756` | `0.9971 / 0.9957` | `1.00 / 0.0 / 1.88 MB` | `1.00 / 0.458` | `1.00 / 0.00 (0.00)` | `1.00 / 0.000` |
| `659` | `0.9693 / 0.5828` | `0.0307 / 0.3620` | `0.9992 / 0.9985` | `1.00 / 1.9e-6 / 1.88 MB` | `1.00 / 0.458` | `1.00 / 0.00 (0.00)` | `1.00 / 0.000` |
| `660` | `0.9940 / 0.6467` | `0.0060 / 0.2754` | `0.9910 / 0.9901` | `1.00 / 3.8e-6 / 1.88 MB` | `1.00 / 0.458` | `1.00 / 0.00 (0.00)` | `1.00 / 0.000` |

