# Confirmation Contract Phase F.4: Real Virtual Tools 2D Geometry & Active Counterfactual Play (`F6a`) + Continuous Kuperman AoA Longitudinal Stream & Live `Core v1 → Core v2` Upgrade (`F6b`)

**Status:** Executed 2026-11-30 on fresh seeds `676–680` — **`F6b_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)**, **`F6a_VERDICT = REJECTED`** (`F6a.1` PASS `5/5`, `unified_cf_active_solve_rate = 0.964` mean vs. `0.473` fixed-habit, `s676` `random_tool_placement_solve_rate = 0.727` narrowed margin to `+0.273 < +0.30`), **`DET4 = PASS` (`bit_exact = True`)**.  
**Fresh seeds:** `676, 677, 678, 679, 680` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phases A–E `581–655`, Phase F.1/F.2/F-F3 `656–670`, and Phase F.3 `671–675`). Zero hyperparameter or threshold tuning permitted on `676–680`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Developmental real-world child-scale grounding on (i) **genuine external 2D physical tool-use worlds** (**Virtual Tools**, Allen, Smith & Tenenbaum 2020, PNAS: `28` real JSON puzzle worlds, `11` real non-convex multi-polygon tools, and `11` solvable real `SpecificInGoal` Original worlds under unknown per-level restitution & impulse physics) and (ii) **one continuous empirical developmental timeline** (**Kuperman et al. 2012 AoA** × **CSLB**, `582` matched real concepts streamed strictly from Early Childhood `~3.95 yr` → Preschool `~5.45 yr` → School-Age `~7.60 yr` with a live mid-stream incompatible `Core v1 → Core v2` upgrade).  
**Predecessor:** [Phase F.1 contract](phase-f1-contract.md), [Phase F.2 contract](phase-f2-contract.md), [Phase F targeted follow-up F-F3](phase-f-followup-contract.md), [Phase F.3 contract](phase-f3-contract.md), and pre-freeze `seed = 520` smoke calibration (`F6a` & `F6b` CONFIRMED, `bit_exact = True`).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f4_contract.py](../experiments/phase_f4_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `F6a` corresponds to physical tool-use reasoning via noisy-simulation counterfactual rollouts and rapid trial-and-error belief updating (Allen, Smith & Tenenbaum 2020 SSUP / Virtual Tools; Bakhtin et al. 2019 PHYRE), paired with `E1b` compact `K`-branch implicit signed-distance shape reconstruction (`64 B`, active max-uncertainty probing) and `E2b` online physics system-identification + habit suspension.
  - `F6b` corresponds to empirical developmental Age-of-Acquisition curriculum streams (Kuperman, Stadthagen-Gonzalez & Brysbaert 2012; Devereux et al. 2014 CSLB), continual open-world entity growth without catastrophic forgetting, and portable personal-state recompilation across incompatible core upgrades (`Phase D` `Gate2DeliberateStore` + `PortablePersonalState` + `BeliefSetDiff`).
- **Mandatory zero-stub baselines included:**
  - `F6a`: `single_convex_hull_mean_iou` (`K = 1` single convex box on identical `24` probes), `grid_occupancy_mean_iou` (`32 × 32 = 4,096 B` occupancy grid on identical `24` probes), `random_tool_placement_solve_rate` (uniform random tool & drop position across the real `600 × 600` Virtual Tools workspace within the exact `6`-trial budget), and `single_tool_fixed_habit_solve_rate` (fixed single tool `obj1` dropped near nominal behind-ball offset without counterfactual simulation).
  - `F6b`: measured directly against zero-drift / zero-loss invariants (`stage2_dynamic_entity_drift <= 1e-6`, `belief_set_diff_lost == 0`, `belief_set_diff_trust_delta == 0.0`, `transient_after_flush == 0`) and empirical cross-stage retention (`Stage 1` toddler concepts evaluated *after* live `Core v1 → Core v2` upgrade and full `Stage 3` school-age consolidation).
- **Contribution beyond prior work:** No new rigid-body physics engine or continual-learning optimizer is claimed; this contract tests whether `E1b` (`64 B` K-branch SDF), `E2b` counterfactual rollouts + online sys-id, `DynamicViews3Core` open-world growth, and `Phase D` portable state recompilation survive unaltered on real external Virtual Tools JSON worlds and an empirical 3-stage Kuperman AoA longitudinal developmental stream under `< 5 MB` persistent core storage.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds and max worker peak RSS recorded separately in `reports/phase-f4-contract-runtime.json`.
- **Track `F6a` (`RealVirtualTools2D`):**
  - **Part 1 (Real non-convex tool geometry):** Extracts all `11` real multi-polygon tools (`len(polys) >= 2`) from `data/phase_f/tool-games/environment/Trials/{Original,Validation}/*.json`, normalizes vertices into `[-0.34, 0.34]^2`, computes exact point-to-polygon SDF on a `25 × 25` evaluation grid, and runs `KBranchImplicitShapeModel(k_branches=2, n_particles=220)` (`64 B`) for `6` boundary-spread + `18` active max-uncertainty probes (`O(P · N_p · K)` per shape) vs. `K = 1` convex box and `4,096 B` `32 × 32` grid occupancy on identical probes.
  - **Part 2 (Real `SpecificInGoal` counterfactual tool-use):** Evaluates all `11` solvable real Original Virtual Tools `SpecificInGoal` JSON levels (`dims`, `gravity = -abs(g)`, exact polygon edge-segment collisions for slopes/tables/blockers, tool mass/dimensions from real JSON vertices) with hidden per-level physical parameters (`restitution ~ U[0.48, 0.78]`, `impulse_gain ~ U[0.80, 1.25]`) unknown to the agent, `max_real_trials = 6`. The agent runs internal `cf`-tagged counterfactual rollouts over `(tool, dx, dy)` candidates (`3 × 8 × 4 = 96` candidates, `O(C · T)` per trial), skips near-duplicate failed trials (habit suspension), and updates `est_gain` online from observed horizontal ball-displacement residuals.
- **Track `F6b` (`KupermanAoALongitudinalAndUpgrade`):**
  - Streams `150` real CSLB concepts matched to `data/phase_f/kuperman-aoa/en.aoa.csv` strictly in empirical Kuperman AoA order (`Stage 1`: `50` Early Childhood concepts `~3.95 yr`; `Stage 2`: `50` Preschool concepts `~5.45 yr`; `Stage 3`: `50` School-Age concepts `~7.60 yr`) + `32` recurring CSLB property entities (`P_z = 32`).
  - Runs `Stage 1` + `Stage 2` on `Core v1 (d = 48, K = 3, H = 24)` (measuring Stage-2 dynamic entity drift on Stage-1 slots, recording `12` Gate 2 user facts, ingesting multi-source external claims, retracting source `12`, and flushing `80` transient noise episodes).
  - Performs a **live incompatible mid-stream upgrade** to `Core v2 (d = 64, K = 4, H = 32)` via `export_portable_state` + `mount_and_recompile` + `compute_belief_set_diff`, then streams `Stage 3` (`50` School-Age concepts + `120` flushed transient noise episodes) on `Core v2`.
  - Evaluates **Stage-1 toddler held-out retention** and **Stage-3 school-age generalization** *after* all three stages and live upgrade, plus Gate 2 user-fact retention and persistent byte budgets (`portable_state_bytes <= 16 KB`, `core_v2_persistent_bytes < 5 MB`, expected `~1.80 MB`).
- **Separate byte-exact reports (Rule M8):** `reports/phase-f4-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET4` bit-exact replay on `seed = 676`) and `reports/phase-f4-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts)

Both tracks require global determinism bar **`DET4`: `bit_exact == True`** (repeating `seed = 676` bit-for-bit). Verdicts are scored **independently** as `F6a_VERDICT` and `F6b_VERDICT`.

### Track `F6a` (`RealVirtualTools2D`, fresh seeds `676–680`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F6a.1`** | Real multi-polygon Virtual Tools `E1b` `64 B` K-branch SDF IoU vs. convex hull & `4,096 B` grid (`11` real non-convex tools) | `kbranch_mean_iou >= 0.65` (`5/5`), beating `single_convex_hull_mean_iou` by `>= +0.10` (`5/5`) AND beating `grid_occupancy_mean_iou` by `>= +0.40` (`5/5`) |
| **`F6a.2`** | Real `SpecificInGoal` Virtual Tools active counterfactual tool-use (`<= 6` trials, hidden physics) vs. random & fixed-habit baselines | `n_solvable_virtual_tools_levels >= 6` (`5/5`), `unified_cf_active_solve_rate >= 0.80` (`5/5`), beating `random_tool_placement_solve_rate` by `>= +0.30` (`5/5`) AND beating `single_tool_fixed_habit_solve_rate` by `>= +0.25` (`5/5`) |

### Track `F6b` (`KupermanAoALongitudinalAndUpgrade`, fresh seeds `676–680`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F6b.1`** | Strictly increasing empirical Kuperman AoA curriculum & zero-drift Stage-2 dynamic entity append | `aoa_stage_means_years[0] < aoa_stage_means_years[1] < aoa_stage_means_years[2]` (`5/5`) AND `stage2_dynamic_entity_drift <= 1e-6` (`5/5`) |
| **`F6b.2`** | Stage-1 toddler retention & Stage-3 school-age generalization after live `Core v1 → Core v2` upgrade | `stage1_toddler_retention_auroc >= 0.94`, `stage1_toddler_retention_recall >= 0.90`, `stage3_school_age_auroc >= 0.94`, `stage3_school_age_recall >= 0.90` (`5/5`) |
| **`F6b.3`** | Gate 2 personal belief survival across live `Core v1 → Core v2` upgrade, noise hygiene & `< 5 MB` cap | `gate2_user_retention_after_v2_and_s3 == 1.0`, `belief_set_diff_lost == 0`, `belief_set_diff_trust_delta == 0.0`, `transient_after_flush == 0`, `portable_state_bytes <= 16,384 B`, and `core_v2_persistent_bytes < 5 MB` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `676–680`)

- **Verdicts:** **`F6b_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`F6a_VERDICT = REJECTED`** (`F6a.1` PASS `5/5`; `F6a.2` passed `4/5` seeds and missed on `s676` by `0.027` margin over `random_tool_placement_solve_rate`) | **`DET4_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `00cdc3ec65375db71484cbdddbca84b3da13763a77977866c68f10c62d20936e`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `3cf3c49222c922441f361d025e4d9fdfac94bfd16c91620b8d3c2c22290f82db`
  - Artifacts: [phase-f4-contract.json.gz](../reports/phase-f4-contract.json.gz) and [phase-f4-contract-runtime.json](../reports/phase-f4-contract-runtime.json).
- **Computation:** **`30.49 s` wall** across `5` parallel single-thread CPU workers (**`96.73 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`364.39 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`676–680`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET4`** | **PASS** | `bit_exact = True` on repeated `seed = 676` replay |
| **`F6a.1`** | **PASS** | Real non-convex multi-polygon Virtual Tools (`11` tools): `64 B` K-branch SDF **`0.7608` mean IoU** (`0.7192–0.8325`) vs. single convex hull **`0.5370`** (`+0.224` mean, `5/5 >= +0.10`) and `4,096 B` occupancy grid **`0.1388`** (`+0.622` mean, `5/5 >= +0.40`) |
| **`F6a.2`** | **FAIL (`4/5`)** | `unified_cf_active_solve_rate` **`0.9636` mean** (`0.909–1.000`, `1.56` mean trials) vs. `single_tool_fixed_habit` **`0.4727` mean** (`5/5 >= +0.25`) and `random_tool_placement` **`0.4545` mean** (`4/5 >= +0.30`; `s676` hit `0.7273`, leaving `+0.2727 < +0.30`) |
| **`F6b.1`** | **PASS** | Empirical Kuperman AoA stages strictly ordered (`4.01 → 5.44 → 7.54 yr`, `5/5`); Stage-2 dynamic entity drift **`0.0` (`5/5`)** |
| **`F6b.2`** | **PASS** | Stage-1 toddler retention after live `Core v1 → Core v2` upgrade & Stage-3 school-age learning: **`0.9990` mean AUROC** (`0.9952–1.0000`), **`0.9869` mean recall** (`0.9344–1.0000`); Stage-3 school-age: **`0.9991` mean AUROC**, **`0.9888` mean recall** (`5/5`) |
| **`F6b.3`** | **PASS** | Gate 2 user-fact retention **`1.000` (`5/5`)**, `belief_set_diff_lost = 0` (`5/5`), `trust_delta = 0.0` (`5/5`), `transient_after_flush = 0` (`5/5`), `portable_state_bytes = 3,703 B <= 16,384 B`, `core_v2_persistent_bytes = 1.80 MB < 5 MB` (`5/5`) |

### 4.2 Per-Seed Breakdown (`676–680`)

| Seed | `F6a` K-Br / Cvx / Grid IoU | `F6a` CF / Rand / Habit (Trials) | `F6b` AoA Means (yr) | `F6b` S1 Ret AUROC (Rec) | `F6b` S3 AUROC (Rec) | `F6b` Drift / Diff / Bytes |
|---:|---|---|---|---|---|---|
| `676` | `0.733 / 0.538 / 0.151` | `1.000 / 0.727 (FAIL) / 0.545 (1.27)` | `3.92 → 5.41 → 7.45` | `1.000 (1.000)` | `1.000 (1.000)` | `0.0 / 0 / 1.80 MB` |
| `677` | `0.736 / 0.510 / 0.182` | `0.909 / 0.545 / 0.455 (1.64)` | `4.09 → 5.47 → 7.76` | `1.000 (1.000)` | `0.995 (0.981)` | `0.0 / 0 / 1.80 MB` |
| `678` | `0.783 / 0.550 / 0.143` | `0.909 / 0.364 / 0.455 (1.73)` | `4.01 → 5.42 → 7.36` | `0.995 (0.934)` | `1.000 (0.963)` | `0.0 / 0 / 1.80 MB` |
| `679` | `0.833 / 0.540 / 0.113` | `1.000 / 0.364 / 0.455 (1.45)` | `3.99 → 5.49 → 7.57` | `1.000 (1.000)` | `1.000 (1.000)` | `0.0 / 0 / 1.80 MB` |
| `680` | `0.719 / 0.547 / 0.104` | `1.000 / 0.273 / 0.455 (1.73)` | `4.02 → 5.42 → 7.58` | `1.000 (1.000)` | `1.000 (1.000)` | `0.0 / 0 / 1.80 MB` |

### 4.3 Post-Run Root-Cause Diagnosis for `F6a.2` (`s676`)

In `phase_f4_contract.py`, `solvable_levels` filtered for levels solvable by at least one tool drop, **without checking whether the level requires tool intervention at all** (i.e., whether a no-op drop far from the ball already lets the ball roll into the goal under gravity in `_VirtualToolsSim`). When a subset of included levels are passively self-solving under certain hidden `restitution` draws (such as `s676`), even uniform random workspace drops automatically collect free solves. Filtering strictly to **genuinely tool-dependent levels** (`no_tool_noop_solves == False` and `tool_solves == True`) removes passive freebies and tests true physical tool-use cleanly in a fresh-seed follow-up (`681–685`).
