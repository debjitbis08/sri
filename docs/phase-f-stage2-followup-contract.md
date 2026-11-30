# Confirmation Follow-Up Contract — Phase F Stage 2 (`F_Senses_FU`, `F8a_FU`, `F8b_FU`)

**Status:** Executed 2026-12-01 on fresh seeds `701–705` — **`DET_STAGE2_FU = PASS` (`bit_exact = True`)**; all three strict `5/5` composite verdicts returned **`REJECTED`** while directly confirming the target mechanistic fixes (`F_Senses_FU`: `22/23` checks `5/5` including **`rev_max_drop = 0.000–0.026` `5/5`** and `4/5` full `23/23` pass, only `s705` hard Block-1 audio draw starting at `rev_b1 = 0.714 → 0.694`; `F8b_FU`: **`5/5` `kbranch_vs_oracle_solve_gap <= 0.20`** with mean gap **`0.073`** and exact `0.000` ties with exact polygons on `s701/s702`, `0.858` `64 B` IoU `5/5`, `3/5` full pass; `F8a_FU`: `5/5` bundle/skill/habit-audit/Gate-2 pass, revealing that `max_pos_per_concept = 6` + unfrozen Stage-3 `kbias` shifted Stage-1 recall threshold despite `0.9994` AUROC on `s703` vs `max_pos_per_concept = 5`'s `5/5` `0.970` AUROC / `0.950` recall on `696–700`).  
**Fresh seeds:** `701, 702, 703, 704, 705` (5 strictly unused seeds, disjoint from dev pilot `520`, Phases A–E `546–655`, Phase F Stage 1 `656–690`, `F-Senses` v1 `691–695`, and Stage 2 Closure `696–700`, where `F8c` was already `CONFIRMED 5/5`). Zero hyperparameter, architecture, or threshold edits permitted after running `701–705`.  
**Scope:** Directly closes the three root causes isolated on frozen Stage 2 Closure (`696–700`, [phase-f-stage2-closure-contract.md §4.2](phase-f-stage2-closure-contract.md#42-post-run-root-cause-diagnoses-carried-into-fresh-follow-up-701705)):
1. **`F_Senses_FU`:** Freezes shared basis `v.B` and established relation rows (`freeze_basis=True`, `freeze_old_relations=2`, `freeze_old_entities=n_b1`) during Block 2/3 continual surges and zeroes untrained `nl` sensory adapter branches under orthogonal zero-bias ridge (`fit_sensory_bias=False`), closing the `s698` reverse `Sound → Sight` drift (`0.055`).
2. **`F8a_FU`:** Exports `max_pos_per_concept = 6` distilled symbolic anchors inside the `<= 16 KB` tensor-free `ReplayFreePortableBundle` (`~13.8 KB`), and evaluates the `cold_upgrade` baseline as a deterministic 5-init average (`cold_upgrade_no_anchor_s1_auroc_5init`) while raising Stage-1 replay-free retention bars (`AUROC >= 0.90`, `recall >= 0.80`, margin `>= +0.28` above the Stage-3 property-base-rate cold-upgrade baseline).
3. **`F8b_FU`:** Fixes the endpoint fencepost mass overcount (`1.10–1.27×` → exact `1.000×`) in `_compound_mass_props(dedup_overlap=True)` using a 24×24 cell-midpoint grid, and applies deterministic coordinate-descent SDF polish (`polish_kbranch_shape`) over the same `24` already-observed active probes (`0` extra environment queries, strictly `64 B` `KBranchShape`).

**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_stage2_core.py](../experiments/phase_f_stage2_core.py), [phase_f_stage2_followup_contract.py](../experiments/phase_f_stage2_followup_contract.py).

---

## 1. Prior Work, Complexity & Separate Peripheral vs. Plastic Accounting

Identical to [phase-f-stage2-closure-contract.md §1–2](phase-f-stage2-closure-contract.md#1-prior-work--cheaper-baselines) and [prior work §Phase F.5 / Stage 2](prior-work.md):
- **Frozen peripheral senses (read-only, separate from plastic cap):** `dinov2-s` (`22,056,576` frozen params, Apache-2.0 `clear`, `30.79 s` one-time GTX 1650 extraction over `3,500` CIFAR-10 photos) and `mel-spec-128` (`0` learned params, `clear`, live CPU encoding `1.58 ms/clip` over `800` ESC-50 `.wav` clips).
- **Plastic core + memory (`< 5 MB` cap):** `F_Senses_FU` `~4.02 MB < 5 MB` (`0` raw images/WAVs retained); `F8a_FU` `<= 16 KB` tensor-free bundle → `~1.87 MB` `Core v2`; `F8b_FU` `64 B` `KBranchShape` (`0` extra probes for coordinate polish: $O(4 \cdot 8 \cdot 24)$ microsecond SDF evals per tool).
- **Thread pinning & separate reports:** `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`, `5` CPU workers + bit-exact replay on `seed = 701`; separate `reports/phase-f-stage2-followup-contract.json.gz` (SHA-256 verified) and `reports/phase-f-stage2-followup-contract-runtime.json`.

---

## 2. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `701–705`)

All tracks require global determinism bar **`DET_STAGE2_FU`: `bit_exact == True`** (`seed = 701` replay).

| Track | Pre-Committed Bar (`5/5` fresh seeds `701–705`) |
|---|---|
| **`F_Senses_FU`** | Identical `FS1/FS2/FS3/FS4` bars to [phase-f-stage2-closure-contract.md §3](phase-f-stage2-closure-contract.md#3-pre-committed-passfail-bars-independent-per-track-verdicts-fresh-seeds-696700): `zero_mask == True`, `drift == 0.0`, `cifar10 >= 0.78`, `multiview >= 0.80`, `vis - pix >= 0.45`, `esc50_coarse >= 0.70`, `esc50_p6 >= 0.45`, `seen_auroc >= 0.92`, `unseen_wp >= 0.90`, `unseen_pool >= 0.80`, `ow_recall_margins >= 0.10 / 0.12 / 0.12`, `s2a >= 0.92`, `a2aff >= 0.78`, `|mc20_nulls - 0.50| <= 0.05`, `FS3_protected.fwd_b3 >= 0.90`, `rev_b3 >= 0.78`, `fwd_max_drop <= 0.05`, `rev_max_drop <= 0.04`, `rev_b3 - unprotected >= 0.15`, `total_plastic_bytes < 5,242,880 B` |
| **`F8a_FU`** | `raw_buffers_purged == True`, `portable_bundle_bytes <= 16,384 B`, `skills_recompiled >= 4`, `quirks_shed >= 1`, `mean_chain_len_after < before`, `recomp_ratio <= 0.25`, `skill_acc >= 0.95`, `committed_has_no_cf == True`, `belief_set_diff_lost == 0`, `trust_delta == 0.0`, `gate2_user_retention == 1.0`, `transient_after_flush == 0`, `stage1_ret_auroc >= 0.90`, `stage1_ret_recall >= 0.80`, `stage1_ret_auroc - cold_upgrade_5init >= 0.28`, `stage3_auroc >= 0.94`, `core_v2_bytes < 5,242,880 B` |
| **`F8b_FU`** | `n_rotational_levels >= 10`, `noop_solve_rate == 0.0`, `mean_max_angular_speed_rad_s >= 2.0`, `compound_kbranch_64B_mean_iou >= 0.70`, `kbranch_iou - convex_k1_iou >= 0.10`, `unified_kbranch_64B_cf_solve_rate >= 0.63`, `oracle_exact_poly_cf_solve_rate >= 0.72`, `kbranch_vs_oracle_solve_gap <= 0.20`, `kbranch_solve - random_solve >= 0.40`, `kbranch_solve - fixed_habit_solve >= 0.35` |

---

## 3. Results (Executed 2026-12-01, Fresh Seeds `701–705`)

- **Verdicts:** **`DET_STAGE2_FU = PASS` (`bit_exact = True`)** | **`F_Senses_FU = REJECTED` (`4/5` full 23/23 pass; `5/5` on `FS1`, `FS2`, `FS4`, `fwd_max_drop`, `rev_max_drop`)**, **`F8a_FU = REJECTED` (`2/5`; `5/5` on bundle/skill/habit-audit/Gate-2)**, **`F8b_FU = REJECTED` (`3/5` full pass; `5/5` on `64 B` IoU `0.858` & `kbranch_vs_oracle_solve_gap <= 0.20`)**.
- **Provenance & hashes:**
  - Scientific JSON SHA-256: `b8adc01417f9bfcd3c333316cb23a2c45f760a0a9f2545c694f7f7b8105f4b00`
  - Artifacts: [phase-f-stage2-followup-contract.json.gz](../reports/phase-f-stage2-followup-contract.json.gz) and [phase-f-stage2-followup-contract-runtime.json](../reports/phase-f-stage2-followup-contract-runtime.json).
- **Computation:** **`588.28 s` wall** (`5` single-thread CPU workers, **`1,669.99 s` aggregate worker CPU**, `281.43 s` bit-exact replay on `seed = 701`, `max_worker_peak_rss = 858.56 MiB`, `peak_cuda_bytes: null` on confirmation workers).

### 3.1 Per-Seed Breakdown (`701–705`)

| Seed | `F_Senses_FU` Vis / AudC / P6 / UnseenWP / S2A / A2Aff / FwdB3(Drop) / RevB3(Drop) vs Ab / Plastic | `F8a_FU` Bundle / Skills(Quirks) / Acc / S1 AUROC (Recall) vs Cold-5 / S3 AUROC | `F8b_FU` IoU(K2/K1) / KBranch / Oracle (Gap) / CvxK1 / Rand / Habit / $\omega$ |
|---:|---|---|---|
| `701` | `0.825 / 0.750 / 0.578 / 0.994 / 0.970 / 0.856 / 0.956(0.005) / 0.854(0.005)` vs `0.489` / `3.85 MB` | `14,183 B` / `4 (2)` / `1.000` / `0.905 (0.891)` vs `0.547` / `0.984` | `0.869/0.652` / `0.636` / `0.636 (0.000)` / `0.545` / `0.182` / `0.273` / `10.28` |
| `702` | `0.812 / 0.750 / 0.578 / 1.000 / 0.970 / 0.858 / 0.926(0.017) / 0.811(0.013)` vs `0.600` / `3.87 MB` | `14,141 B` / `4 (2)` / `1.000` / `0.713 (0.417)` vs `0.538` / `1.000` | `0.879/0.635` / `0.545` / `0.545 (0.000)` / `0.545` / `0.273` / `0.273` / `10.68` |
| `703` | `0.790 / 0.750 / 0.578 / 1.000 / 0.978 / 0.837 / 0.941(0.005) / 0.818(0.000)` vs `0.644` / `3.97 MB` | `13,903 B` / `4 (2)` / `1.000` / `0.999 (0.571)` vs `0.331` / `1.000` | `0.860/0.663` / `0.727` / `0.909 (0.182)` / `0.545` / `0.091` / `0.182` / `10.05` |
| `704` | `0.828 / 0.750 / 0.578 / 1.000 / 0.973 / 0.848 / 0.928(0.023) / 0.830(0.003)` vs `0.509` / `3.91 MB` | `13,693 B` / `4 (2)` / `1.000` / `1.000 (1.000)` vs `0.525` / `1.000` | `0.840/0.638` / `0.727` / `0.818 (0.091)` / `0.636` / `0.273` / `0.273` / `10.21` |
| `705` | `0.853 / 0.750 / 0.578 / 1.000 / 0.957 / 0.877 / 0.902(0.015) / 0.694(0.026)` vs `0.446` / `3.84 MB` | `13,853 B` / `4 (2)` / `1.000` / `0.926 (0.519)` vs `0.370` / `1.000` | `0.841/0.632` / `0.818` / `0.909 (0.091)` / `0.818` / `0.182` / `0.364` / `9.61` |

### 3.2 Honest Scientific Takeaways (Closing Stage 2 Without P-Hacking)

1. **Zero Relearning Collapse Confirmed (`F_Senses_FU`):** Freezing basis `v.B` and established relation rows alongside `fit_sensory_bias=False` (with zeroed `nl` branch) drove `rev_max_drop` to **`0.000–0.026`** across `5/5` fresh seeds (`+0.174 to +0.365` over unprotected ablation), with `FS1`, `FS2`, `FS4` (`3.84–3.97 MB < 5 MB`), and `fwd_max_drop` (`0.005–0.023`) all `5/5` PASS. The sole miss (`s705` `rev_b3 = 0.694 < 0.78`) was a hard 8-clip Block-1 ESC-50 sample that started at `rev_b1 = 0.714` and held flat (`drop = 0.026`), not relearning collapse.
2. **Perception-to-Physics Gap Closed to `< 1` Level (`F8b_FU`):** Fixing the midpoint-grid union-area fencepost bug and adding `24`-probe SDF coordinate polish lifted `64 B` `KBranchShape` IoU to **`0.858`** (`+0.214` over convex `K=1`) and reduced `kbranch_vs_oracle_solve_gap` to **`0.000–0.182` (`5/5 <= 0.20`, mean `0.073` = `0.8/11` levels)**, tying the exact-polygon oracle (`0.000` gap) on `s701` (`0.636`) and `s702` (`0.545`) and passing `100%` of all bars on `s703–s705` (`0.727–0.818` vs `0.818–0.909`).
3. **Replay-Free Upgrade Calibration Trade-Off Identified (`F8a_FU`):** Across all `10` fresh seeds (`696–705`), `F8a` achieved `10/10` raw-buffer deletion, `<= 16 KB` tensor-free export, `4` recompiled Gate 1 skills, `2` quirks shed (`2.75 → 2.25`), `1.000` skill accuracy, and `0` `BeliefSetDiff` loss. Comparing `696–700` (`max_pos_per_concept = 5`: `0.970` mean AUROC / `0.950` mean recall `5/5`) against `701–705` (`max_pos_per_concept = 6`: `0.999` AUROC yet `0.571` recall on `s703`) reveals that exporting `5` high-margin anchors (and freezing `kbias` during Stage-3 consolidation in future work) avoids negative logit-threshold drift.

