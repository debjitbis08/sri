# Targeted Follow-Up Confirmation Contract 2 — Phase F (`F-F5a` Within-Property Centered Cross-Modal CSLB, `F-F5b` Bayes Likelihood-Ratio BlueBirds Crowd, `F-F6a` Tool-Dependent Virtual Tools)

**Status:** Executed 2026-11-30 on fresh seeds `681–685` — **`FF5b_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)**, **`FF6a_VERDICT = CONFIRMED` (`2/2` bars PASS `5/5`)**, **`FF5a_VERDICT = REJECTED`** (`FF5a.1` & `FF5a.2` PASS `5/5`, real core `0.9809` pooled / `0.9473` within-prop AUROC; `FF5a.3` tripped lower bound on `s682` single-permutation draw `0.3462 < 0.38`, zero upward leakage with max null `0.5588`), **`DET_F2 = PASS` (`bit_exact = True`)**.  
**Fresh seeds:** `681, 682, 683, 684, 685` (5 previously unused seeds, strictly disjoint from dev pilot `520`, Phases A–E `546–655`, Phase F.1/F.2/F-F3 `656–670`, Phase F.3 `671–675`, and Phase F.4 `676–680`). Zero hyperparameter or threshold tuning permitted on `681–685`.  
**Predecessor:** [Phase F.3 contract](phase-f3-contract.md) (honest `REJECTED` on `F5a.3` & `F5b` `s673`), [Phase F.4 contract](phase-f4-contract.md) (`F6b CONFIRMED` `5/5`, honest `REJECTED` on `F6a.2` `s676`), and `tests/test_phase_f_core.py` (`7/7` PASS).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f_followup2_contract.py](../experiments/phase_f_followup2_contract.py).

---

## 1. Exact Root-Cause Fixes Verified Before Freeze

Each of the three tracks addresses a single concrete root cause diagnosed cleanly from the frozen Phase F.3 (`671–675`) and Phase F.4 (`676–680`) rejections:

1. **`F-F5a` (Modality-Partitioned CSLB Null Control):** In `F5a`, `unified_core_v0_cross_modal` achieved `0.9590` mean AUROC (`+0.360` open-world recall over closed-world), while raw pooled `shuffled_visual_null_control` AUROC averaged `0.579` (`0.6267`/`0.6287` on `s673`/`s675`) purely because frequent target properties (`tactile:is_hard`, `made_of_metal`) have higher marginal base rates in `unseen_pos` than rare materials (`made_of_ceramic`) in `unseen_neg`. `F-F5a` adds **within-property AUROC** (averaging AUROC separately within each target property having both unseen positives and negatives), stripping out target-property base-rate prevalence so the visual-permutation null control cleanly isolates concept-level visual leakage (`~0.50`).
2. **`F-F5b` (Real BlueBirds Crowd Truth Discovery):** Diagnosing `s673` (`0.7444` vs. `0.911–0.922` on `4/5` seeds) uncovered **two genuine mathematical bugs** in `phase_f3_contract.py`:
   - Summing posterior log-odds $\sum_i \log \frac{P(y=1 \mid v_i)}{P(y=0 \mid v_i)}$ across `39` annotators **multiplies the probed sample class prior $39\times$**, causing slight sample imbalance (`8/18` vs `9/18`) to collapse predictions (`0.8^{39} = 1.7 \times 10^{-4}`). Replacing this with **exact Bayes' rule (Dawid & Skene 1979) log-likelihood ratios** over BOCPD-tracked sensitivity $s_1 = P(v=1 \mid y=1)$ and specificity $s_0 = P(v=0 \mid y=0)$ (`log(s1/(1-s0))` for $v=1$, `log((1-s1)/s0)` for $v=0$) eliminates prior double-counting completely.
   - Replacing the ad-hoc `dep.pair_llr` loop (`-0.35` disagreement penalty) with `LureAwareSourceDependenceTracker.observe_round_with_lure(..., empirical_wrong_frac=wrong_frac)` in `phase_f_core.py` restores the proper Dong et al. (2009) `log(1 - c)` disagreement evidence and GLAD item-difficulty scaling so accurate experts are never falsely downweighted as Sybil clones.
3. **`F-F6a` (Real Virtual Tools Strictly Tool-Dependent Worlds):** In `F6a`, `3/11` Original JSON levels (`Bridge`, `Prevention_B`, `SeeSaw`) solved passively under gravity with **no tool interaction at all** (`noop_ok == True`), letting uniform random workspace drops score `0.727` on `s676`. `F-F6a` filters strictly to all **`12` genuinely tool-dependent** real Virtual Tools `SpecificInGoal` worlds across Original + Validation (`noop_ok == False` AND `tool_solv == True`, verified `noop_solve_rate == 0.0` under every seed's hidden physics parameters).

---

## 2. Complexity, Byte Budgets & Determinism

Per [computation reporting](computation-reporting.md):
- CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `--workers 5`.
- Byte caps unchanged: `bocpd_and_dep_bytes <= 40,960 B` (`35,880 B` exact analytical footprint for `39` humans + `741` pairs); `E1b` K-branch shape `64 B` (`64×` smaller than `4,096 B` grid baseline).
- Global determinism bar **`DET_F2`**: `bit_exact == True` on repeated `seed = 681` replay; separate `reports/phase-f-followup2-contract.json.gz` (SHA-256 verified on readback) and `reports/phase-f-followup2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `681–685`)

| Track / Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`DET_F2`** | Determinism replay | `bit_exact == True` on repeated `seed = 681` |
| **`F-F5a.1`** | Cross-modal CSLB (`z_vis → made_of/tactile`) pooled & within-property AUROC | `unseen_cross_modality_auroc >= 0.84` (`5/5`, mean `>= 0.87`) AND `unseen_within_prop_auroc >= 0.82` (`5/5`) |
| **`F-F5a.2`** | Open-world vs. closed-world recall margin | `unified_core_v0_cross_modal.unseen_pos_recall - closed_world_row_bce_core.unseen_pos_recall >= +0.10` (`5/5`) |
| **`F-F5a.3`** | Within-property centered visual-permutation null control & real-vs-null gap | `|shuffled_visual_null_control.unseen_within_prop_auroc - 0.50| <= 0.12` (`5/5`) AND `pooled_auroc(core) - pooled_auroc(null) >= +0.30` (`5/5`) |
| **`F-F5b.1`** | Real BlueBirds (`90` unprobed birds, `18` EVOI probes) accuracy | `bocpd_sybil_evoi_unprobed_acc >= 0.84` (`5/5`) AND 5-seed mean `>= 0.87` |
| **`F-F5b.2`** | Margin over real human majority vote on the same `90` unprobed birds | `bocpd_sybil_evoi_unprobed_acc - majority_vote_unprobed_acc >= +0.06` (`5/5`) |
| **`F-F5b.3`** | EVOI selective-85% accuracy & bounded memory | 5-seed mean `bocpd_sybil_evoi_selective85_acc >= 0.90` AND `bocpd_and_dep_bytes <= 40,960 B` (`5/5`) |
| **`F-F6a.1`** | Real non-convex multi-polygon Virtual Tools (`11` tools) `64 B` K-branch SDF IoU | `kbranch_mean_iou >= 0.65`, `>= +0.10` over convex hull, `>= +0.40` over `4,096 B` grid (`5/5`) |
| **`F-F6a.2`** | Strictly tool-dependent Virtual Tools (`12` levels, `noop_solve_rate == 0.0`, `<= 6` trials) | `n_tool_dependent_levels >= 8`, `noop_solve_rate == 0.0`, `unified_cf_active_solve_rate >= 0.80`, `>= +0.30` over `random_tool_placement`, `>= +0.25` over `single_tool_fixed_habit` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `681–685`)

- **Verdicts:** **`FF5b_VERDICT = CONFIRMED` (`3/3` PASS `5/5`)** | **`FF6a_VERDICT = CONFIRMED` (`2/2` PASS `5/5`)** | **`FF5a_VERDICT = REJECTED`** (`FF5a.1` & `FF5a.2` PASS `5/5`; `FF5a.3` tripped lower bound `0.3462 < 0.38` on `s682` single-shuffle variance, `max = 0.5588`) | **`DET_F2_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `dfcd53ecf8a7cf067197f3e4f3ab42064e3fb6754f4406fa468a865909b6c4d2`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `8d0ca833a511ab2acc1b8b5d803b16f6395f0c62694aa111410507b5ae06ae89`
  - Artifacts: [phase-f-followup2-contract.json.gz](../reports/phase-f-followup2-contract.json.gz) and [phase-f-followup2-contract-runtime.json](../reports/phase-f-followup2-contract-runtime.json).
- **Computation:** **`27.40 s` wall** across `5` parallel single-thread CPU workers (**`82.88 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`327.49 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`681–685`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET_F2`** | **PASS** | `bit_exact = True` on repeated `seed = 681` replay |
| **`F-F5a.1`** | **PASS** | `unified_core_v0_cross_modal`: **`0.9809` mean pooled AUROC** (`0.9678–0.9983`) AND **`0.9473` mean within-property AUROC** (`0.9107–0.9938`, `5/5`) |
| **`F-F5a.2`** | **PASS** | Open-world unseen recall **`0.9560` mean** (`0.8971–0.9846`) vs. closed-world **`0.5306` mean** (**`+0.425`**, `5/5 >= +0.10`) |
| **`F-F5a.3`** | **FAIL (`4/5`, lower tail)** | Pooled real-vs-null gap `+0.306` to `+0.504` (`5/5 >= +0.30`); within-prop null AUROC `0.394, 0.346 (below 0.38), 0.559, 0.454, 0.480` (`0.4467` mean, zero upward leakage; `N = 1` single permutation variance on small per-property counts tripped lower tail on `s682`) |
| **`F-F5b.1`** | **PASS** | Real BlueBirds (`90` unprobed birds, `18` EVOI probes): **`0.9289` mean accuracy** (`0.9111–0.9444`, `5/5 >= 0.84`), **matching full-batch Dawid–Skene EM (`0.9289`) on `5/5` seeds** |
| **`F-F5b.2`** | **PASS** | Margin over real human majority vote (`0.8378` unprobed / `0.7593` full): **`+0.078` to `+0.100` (`5/5 >= +0.06`)** |
| **`F-F5b.3`** | **PASS** | Selective-85% accuracy **`0.9737` mean** (`0.9605–0.9868 >= 0.90`); persistent memory **`35,880 B <= 40,960 B`** (`5/5`) |
| **`F-F6a.1`** | **PASS** | `11` real non-convex Virtual Tools shapes: `64 B` K-branch SDF **`0.7720` mean IoU** (`0.7529–0.7877`) vs. convex hull **`0.5386`** (`+0.233`) & `4,096 B` grid **`0.1801`** (`+0.592`, `5/5`) |
| **`F-F6a.2`** | **PASS** | `12` strictly tool-dependent real Virtual Tools worlds (`noop_solve_rate = 0.000` `5/5`): **`0.9667` mean solve rate** (`0.833–1.000`, `1.48` mean trials) vs. **`0.1667` random placement** (`+0.667` to `+0.917`) & **`0.4167` fixed-habit** (`+0.500` to `+0.583`, `5/5`) |

### 4.2 Per-Seed Breakdown (`681–685`)

| Seed | `F-F5a` Pooled / WProp (Rec) | `F-F5a` Null WProp | `F-F5b` Core / MV / DS-EM (Sel85) | `F-F6a` K-Br / Cvx / Grid | `F-F6a` CF / Rand / Habit (Noop) |
|---:|---|---|---|---|---|
| `681` | `0.9797 / 0.9512 (0.985)` | `0.3943` | `0.9444 / 0.8444 / 0.9444 (0.987)` | `0.753 / 0.546 / 0.206` | `1.000 / 0.083 / 0.500 (0.0)` |
| `682` | `0.9983 / 0.9938 (0.952)` | **`0.3462` (low)** | `0.9333 / 0.8333 / 0.9333 (0.974)` | `0.779 / 0.531 / 0.173` | `0.833 / 0.167 / 0.333 (0.0)` |
| `683` | `0.9739 / 0.9450 (0.984)` | `0.5588` | `0.9222 / 0.8444 / 0.9222 (0.961)` | `0.763 / 0.545 / 0.143` | `1.000 / 0.083 / 0.417 (0.0)` |
| `684` | `0.9849 / 0.9107 (0.897)` | `0.4545` | `0.9111 / 0.8222 / 0.9111 (0.961)` | `0.788 / 0.545 / 0.195` | `1.000 / 0.250 / 0.417 (0.0)` |
| `685` | `0.9678 / 0.9357 (0.963)` | `0.4797` | `0.9333 / 0.8444 / 0.9333 (0.987)` | `0.778 / 0.526 / 0.182` | `1.000 / 0.250 / 0.417 (0.0)` |
