# Confirmation Contract Phase F.2: Emergent Typing, Reversible `eq` Aliases & De-Scaffolded Epistemic Control (`F3`) + Coupled Conceptual/Physical Play & Multi-Session `Core v1 → Core v2` Portability (`F4`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `661, 662, 663, 664, 665` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phases A–E `581–655`, and Phase F.1 `656–660`). Zero hyperparameter or threshold tuning permitted on `661–665`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Developmental real-world child-scale grounding on empirical **CSLB** human multimodal property norms (`599` concepts) under strict zero-harness-crutch rules (zero external `domain_id`, zero harness-supplied `belief`/`utilities` tensors, zero pre-deduplicated canonical IDs).  
**Predecessor:** [Phase F / Unified Core v0 pre-contract design](phase-f-precontract-design.md), unit tests [test_phase_f_core.py](../tests/test_phase_f_core.py) (`7/7` PASS), [Phase F dev pilot](phase-f-pilot.md) (`seed = 520`), and [Contract Phase F.1](phase-f1-contract.md) (`656–660`, `F1 CONFIRMED`, `F2 CONFIRMED`).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_d_core.py](../experiments/phase_d_core.py), [phase_f2_contract.py](../experiments/phase_f2_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `F3` emergent operator-response typing restores `resp-shared-parsimony` (`set-types-geometry-v1`); unlabeled domain reliability pairs emergent type buckets with bounded-run-length BOCPD (Adams & MacKay 2007); lure-aware Sybil defense combines Dong et al. (2009) shared-error LLR with GLAD item-difficulty / correlated-error modeling (Whitehill et al. 2009; Pochampally et al. 2014) over real CSLB prototype vectors; reversible `eq` alias/homonym resolution corresponds to collective non-destructive entity resolution (Bhattacharya & Getoor 2007; Getoor & Machanavajjhala 2012) + C3 selective revision; self-built EVOI instantiates Howard (1966) / Krause & Guestrin (2009) purely from internal margins and E2b hazard clearance.
  - `F4` coupled play integrates Track 1c Horn saturation + E1c STN/SE(2) loop closure + E1b `KBranchShape` fit clearance + E2b hazard gating on one unified `entity_id` handle, and verifies Phase D Gate 2 bounded consolidation, privilege firewall, selective retraction, and tensor-free `Core v1 (d=48, K=3) → Core v2 (d=64, K=4)` portability with exact `BeliefSetDiff`.
- **Mandatory zero-stub baselines included:** `global_trust_no_type_buckets`, `uniform_dong_no_lure_baseline`, `irreversible_alias_merge`, `discrete_only_no_physical_fiber`, and `collapsed_hazard_no_evoi`.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds and max worker peak RSS recorded separately in `reports/phase-f2-contract-runtime.json`.
- **Track `F3` (`EmergentTypingEqAndDeScaffoldedEpistemic`):** Per seed, samples `20` real CSLB animals + `20` real CSLB artifacts + `8` purely verbal abstract concepts (`48` category-mistake + `48` valid queries); runs `50`-step multi-informant streams (`bio_specialist`, `craft_specialist`, mid-stream `95% → 15%` `drifting_bio`) with ZERO external `domain_id`; evaluates GLAD lure-aware Sybil defense on real CSLB `whale`/`dolphin → fish` misconceptions vs. rare artifact Sybil clones across `V = 30` candidates; runs `6` synonyms + `6` homonym collisions + `4` C3 source retractions; runs `30` zero-crutch `SelfBuiltEVOIController` episodes (`act / probe / ask`).
- **Track `F4` (`CoupledPhysicalPlayAndMultiSessionPortability`):** Per seed, unifies `12` real CSLB objects under one `entity_id` carrying discrete relations + `SE(2)` pose + `KBranchShape` + `SysIDBelief` + curried `Op(container, x)` (`20` containment fit trials, `16` STN + noisy `SE(2)` loop-closure trials, `16` E2b hazard-gated EVOI trials); runs multi-session Gate 2 stream (`16` user-fiat facts, `8` corroborated + `8` sole-bad external claims, `8` indirect-injection attacks, `120` flushed transient noise observations, `1` source retraction) and verifies zero-loss tensor-free export/mount from `Core v1 (d=48, K=3)` to `Core v2 (d=64, K=4)` (`< 16 KB` portable state, `< 5 MB` `Core v2`).
- **Separate byte-exact reports (Rule M8):** `reports/phase-f2-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET2` bit-exact replay on `seed = 661`) and `reports/phase-f2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts)

Both tracks require global determinism bar **`DET2`: `bit_exact == True`** (repeating `seed = 661` bit-for-bit). Verdicts are scored **independently** as `F3_VERDICT` and `F4_VERDICT`.

### Track `F3` (`EmergentTypingEqAndDeScaffoldedEpistemic`, fresh seeds `661–665`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F3.1`** | Emergent operator-response typing & unlabeled `EmergentDomainBOCPD` routing + drift switch | `category_mistake_recall >= 0.90` (`5/5`), `valid_query_accept_rate >= 0.90` (`5/5`), `emergent_domain_bocpd_route_acc >= 0.90` (`5/5`, beating `global_trust_no_type_buckets` by `>= +0.30` `5/5`), and `post_drift_switch_acc >= 0.90` (`5/5`) |
| **`F3.2`** | GLAD lure-aware Sybil defense on real CSLB prototype misconceptions vs. uniform Dong | `lure_aware_indep_misconception_copy_prob <= 0.40` (`5/5`, vs. `uniform_dong_indep_misconception_copy_prob >= 0.90` `5/5`) AND `lure_aware_rare_sybil_copy_prob >= 0.95` (`5/5`) |
| **`F3.3`** | Reversible `eq` synonym preservation, homonym/C3 splits & zero-crutch `SelfBuiltEVOI` | `synonyms_preserved_rate == 1.0` (`5/5`), `reversible_homonym_clean_split_rate == 1.0` (`5/5`, vs. `0.0` irreversible), `reversible_c3_retract_split_rate == 1.0` (`5/5`, vs. `0.0` irreversible), and `self_built_evoi.decision_accuracy >= 0.95` (`5/5`) |

### Track `F4` (`CoupledPhysicalPlayAndMultiSessionPortability`, fresh seeds `661–665`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F4.1`** | Unified discrete+continuous handle play (Horn + `KBranchShape` + STN/`SE(2)` + E2b EVOI) | `horn_inside_and_contains_ok == True` (`5/5`), `unified_physical_fit_acc == 1.0` (`5/5`, vs. `<= 0.60` `discrete_only_no_physical_fiber`), `stn_consistency_acc == 1.0` (`5/5`), `se2_mean_drift_reduction_x >= 3.0` (`5/5`), and `hazard_gated_evoi_acc == 1.0` (`5/5`, vs. `<= 0.60` `collapsed_hazard_no_evoi`) |
| **`F4.2`** | Multi-session bounded consolidation, privilege firewall, selective retraction & `Core v1 → v2` portability | `user_fact_retention_v1 == 1.0` & `user_fact_retention_after_v2_upgrade == 1.0` (`5/5`, `belief_set_diff_lost == 0`), `selective_retract_sole_bad_removed == 1.0` & `selective_retract_corroborated_retained == 1.0` (`5/5`), `indirect_injections_blocked == 8` (`5/5`), `transient_bytes_after_flush == 0` (`5/5`), `portable_state_bytes <= 16,384 B` (`5/5`), and `core_v2_persistent_bytes < 5 MB` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `661–665`)

- **Verdicts:** **`F3_VERDICT = REJECTED` (`2/3` bars PASS `5/5`: `F3.2` PASS `5/5`, `F3.3` PASS `5/5`; `F3.1` tripped solely on `s665` `valid_query_accept_rate = 0.750` vs. `>= 0.90`, while `category_mistake_recall = 1.000` `5/5`, `emergent_domain_bocpd_route_acc = 1.000` `5/5`, and `post_drift_switch_acc = 0.990` mean `5/5 >= 0.95` — diagnosed to `OperatorResponseTypeClusterer`'s `cnt >= 0.05 * total` parsimony threshold pruning rare-but-confirmed positive target clusters)** | **`F4_VERDICT = CONFIRMED` (`2/2` bars PASS `5/5`)** | **`DET2_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `4bb6cdd8a035fa314739368217a45557e323805b12f944fa657f2f8e9f4afd87`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `8a97a7b68b943ae19a264b954097bad322f58f16b6d07ab75f12d2e01ce17a60`
  - Artifacts: [phase-f2-contract.json.gz](../reports/phase-f2-contract.json.gz) and [phase-f2-contract-runtime.json](../reports/phase-f2-contract-runtime.json).
- **Computation:** **`3.41 s` wall** across `5` parallel single-thread CPU workers (**`10.25 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`320.69 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`661–665`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET2`** | **PASS** | `bit_exact = True` on repeated `seed = 661` replay |
| **`F3.1`** | **FAIL** | `category_mistake_recall = 1.000` (`5/5`), `emergent_domain_bocpd_route_acc = 1.000` (`5/5`, vs. `0.500` global), `post_drift_switch_acc = 0.990` (`0.950–1.000`); **`valid_query_accept_rate = 0.917` mean** (`1.000, 0.917, 0.917, 1.000, 0.750`) tripped `>= 0.90` on `s665` due to `0.05 * total` parsimony threshold pruning confirmed-positive minority target clusters |
| **`F3.2`** | **PASS** | GLAD lure-aware Sybil defense on real CSLB `whale/dolphin → fish`: **`0.254` mean copy prob** (`0.238–0.265`, `<< 0.40`) on independent shared misconceptions vs. **`1.0000` (`5/5`)** on rare-error Sybil clones — while `uniform_dong_no_lure_baseline` collapsed BOTH at **`1.0000` (`5/5`)** |
| **`F3.3`** | **PASS** | Reversible `eq`: **`1.000` synonyms kept (`5/5`)**, **`1.000` (`30/30`) clean homonym splits** (`0%` bleed) & **`1.000` (`20/20`) C3 retraction splits** (vs. **`0.000`** irreversible `5/5`); zero-crutch `SelfBuiltEVOI`: **`1.000` (`150/150`) decision accuracy (`5/5`)** |
| **`F4.1`** | **PASS** | Coupled conceptual+physical play: **`True` Horn `inside*`/zero-shot `contains` (`5/5`)**, **`1.000` physical `KBranchShape` fit (`5/5`, vs. `0.500` discrete-only)**, **`1.000` STN consistency (`5/5`)**, **`10.82×` mean `SE(2)` drift reduction (`9.5×–11.6×`, `5/5`)**, **`1.000` E2b hazard-gated EVOI (`5/5`, vs. `0.500` collapsed-hazard)** |
| **`F4.2`** | **PASS** | Multi-session consolidation & incompatible `Core v1 (d=48, K=3) → Core v2 (d=64, K=4)` upgrade: **`1.000` user-fact retention (`0` `BeliefSetDiff` lost, `0.0` trust delta, `5/5`)**, **`1.000` selective retraction (`5/5`)**, **`8/8` indirect injections blocked (`5/5`)**, **`0 B` flushed transient**, **`4,780 B` tensor-free portable state**, **`1.63 MB` `Core v2` (`≪ 5 MB`, `5/5`)** |

### 4.2 Per-Seed Breakdown (`661–665`)

| Seed | `F3.1` Cat / Val / BOCPD / Drift | `F3.2` Lure (Indep / Sybil / Unif) | `F3.3` Eq (Hom / C3) / EVOI | `F4.1` Fit (Uni/Disc) / `SE(2)` / Haz | `F4.2` Upg / Lost / Inj / PPS |
|---:|---|---|---|---|---|
| `661` | `1.000 / 1.000 / 1.000 / 1.000` | `0.263 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` | `1.00 / 0.50 / 9.5× / 1.00` | `1.00 / 0 / 8 / 4,780 B` |
| `662` | `1.000 / 0.917 / 1.000 / 1.000` | `0.265 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` | `1.00 / 0.50 / 10.6× / 1.00` | `1.00 / 0 / 8 / 4,780 B` |
| `663` | `1.000 / 0.917 / 1.000 / 1.000` | `0.246 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` | `1.00 / 0.50 / 11.6× / 1.00` | `1.00 / 0 / 8 / 4,780 B` |
| `664` | `1.000 / 1.000 / 1.000 / 1.000` | `0.238 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` | `1.00 / 0.50 / 11.2× / 1.00` | `1.00 / 0 / 8 / 4,780 B` |
| `665` | `1.000 / 0.750 / 1.000 / 0.950` | `0.258 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` | `1.00 / 0.50 / 11.2× / 1.00` | `1.00 / 0 / 8 / 4,780 B` |

