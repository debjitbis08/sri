# Targeted Follow-Up Confirmation Contract 3 — Phase F (`F-F5a-MC` Modality-Partitioned CSLB with 20-Shuffle Monte Carlo Within-Property Null Control)

**Status:** Executed 2026-11-30 on fresh seeds `686–690` — **`FF5a_MC_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`, `DET_F3 = PASS`, `bit_exact = True`)**.  
**Fresh seeds:** `686, 687, 688, 689, 690` (5 previously unused seeds, strictly disjoint from dev pilot `520`, Phases A–E `546–655`, and Phase F `656–685`). Zero hyperparameter or threshold tuning permitted on `686–690`.  
**Predecessor:** [Phase F.3 contract](phase-f3-contract.md) & [Targeted Follow-Up 2](phase-f-followup2-contract.md) (`FF5b` & `FF6a` CONFIRMED `5/5`; `FF5a` achieved `0.9809` pooled / `0.9473` within-prop AUROC and `+0.425` open-world recall, while its single `N = 1` permutation null draw had `std ≈ 0.106`, causing `s682` to dip to `0.3462 < 0.38` on the lower tail).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f_followup3_contract.py](../experiments/phase_f_followup3_contract.py).

---

## 1. Design & Statistical Fix

Identical zero-leakage modality-partitioned CSLB (`z_vis` from `has_color` + `size_shape` + `has_part` predicting held-out `made_of` + `tactile` on `25%` completely unseen concepts with purely verbal `z = None` target property nodes), replacing the noisy `N = 1` single-shuffle visual permutation null with a **`20`-permutation Monte Carlo visual shuffle null** (`SE ≈ 0.106 / √20 ≈ 0.024`, tightening the anti-leakage tolerance to `|mc_null_within_prop_auroc - 0.50| <= 0.08`!).

---

## 2. Pre-Committed Pass/Fail Bars (`686–690`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`DET_F3`** | Determinism replay | `bit_exact == True` on repeated `seed = 686` |
| **`F-F5a-MC.1`** | Cross-modal CSLB (`z_vis → made_of/tactile`) pooled & within-property AUROC | `unseen_cross_modality_auroc >= 0.84` (`5/5`, mean `>= 0.87`) AND `unseen_within_prop_auroc >= 0.82` (`5/5`) |
| **`F-F5a-MC.2`** | Open-world vs. closed-world recall margin | `unified_core_v0_cross_modal.unseen_pos_recall - closed_world_row_bce_core.unseen_pos_recall >= +0.10` (`5/5`) |
| **`F-F5a-MC.3`** | Tightened `20`-shuffle Monte Carlo within-property anti-leakage null & real-vs-null gap | `|mc_null_within_prop_auroc - 0.50| <= 0.08` (`5/5`) AND `unseen_within_prop_auroc - mc_null_within_prop_auroc >= +0.30` (`5/5`) |

---

## 3. Results (Executed 2026-11-30, Fresh Seeds `686–690`)

- **Verdict:** **`FF5a_MC_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`DET_F3_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `558365d0cdb3463a1f59e43e95be3610147a565287d6df15e9f5aed001713603`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `afd35c02df41d89f5108acefba453858ad25f0dfeca7dc1c155bcf3c3e7f3a8f`
  - Artifacts: [phase-f-followup3-contract.json.gz](../reports/phase-f-followup3-contract.json.gz) and [phase-f-followup3-contract-runtime.json](../reports/phase-f-followup3-contract-runtime.json).
- **Computation:** **`9.28 s` wall** across `5` parallel single-thread CPU workers (**`28.67 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`324.22 MiB`**.

### 3.1 Per-Seed Breakdown (`686–690`)

| Seed | OW Pooled AUROC | OW WProp AUROC | OW / CW Pos Recall | MC-20 Null WProp (Std) | WProp Gap (Real − Null) |
|---:|---|---|---|---|---|
| `686` | `0.9774` | `0.9272` | `0.9701 / 0.5522` (`+0.418`) | `0.5073 (0.122)` | `+0.420` |
| `687` | `0.9944` | `0.9832` | `0.9623 / 0.5094` (`+0.453`) | `0.5472 (0.067)` | `+0.436` |
| `688` | `0.9681` | `0.9420` | `0.9322 / 0.5424` (`+0.390`) | `0.4877 (0.088)` | `+0.454` |
| `689` | `0.9487` | `0.8899` | `0.8958 / 0.5625` (`+0.333`) | `0.5171 (0.113)` | `+0.373` |
| `690` | `0.9771` | `0.9748` | `0.8889 / 0.6111` (`+0.278`) | `0.4874 (0.120)` | `+0.487` |
| **Mean** | **`0.9731`** | **`0.9434`** | **`0.9299 / 0.5555` (`+0.374`)** | **`0.5093`** | **`+0.434`** |
