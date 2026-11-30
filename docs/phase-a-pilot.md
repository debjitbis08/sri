# Phase A Unified CPU Pilot v2 (`A1–A4`): Post-Review Unconfounded Results & Pre-Contract Calibration

**Status:** Single-seed exploratory pilot v2 complete (`seed = 520`, strictly disjoint from future confirmation seeds `581–585` and `586–590`), incorporating all six scientific review fixes and all computation-reporting items before freezing Confirmation Contracts `Phase A.1` and `Phase A.2`. **Not a confirmation contract.**  
**Design basis:** [Phase A pre-contract design decisions](phase-a-precontract-design.md) and [prior work §Phase A](prior-work.md#phase-a-minimal-unknown-environments-active-probing-online-relational-updates-and-habit-suspension-2026-11-30).  
**Code:** [phase_a_core.py](../experiments/phase_a_core.py), [phase_a_pilot.py](../experiments/phase_a_pilot.py).  
**Artifacts (deterministic science and nondeterministic runtime strictly separated per [computation reporting](computation-reporting.md)):**
- Scientific JSON: [phase-a-pilot.json.gz](../reports/phase-a-pilot.json.gz) (`version = v2_post_review`, `bit_exact = True`)
- Runtime & computation JSON: [phase-a-pilot-runtime.json](../reports/phase-a-pilot-runtime.json) (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `torch_num_threads=1`, `wall = 910.2 s`, `cpu = 910.0 s`)

---

## 1. Review Fixes Verified in Pilot v2

All six scientific catches and three bookkeeping items raised in external review of v1 are resolved and verified in this run:

1. **No positional bias or random-init FP artifact (`A1`):** Random action tie-breaking in `choose_next_target`, per-seed random permutation of all `11` action IDs (`action_perm`), and empty (`False`) abstention on 0-observation relations (`preq_n[r] == 0`). `oracle_voi` is now cleanly the upper bound (`0.9657` macro / `0.9792` micro / `0.6205` AUC) and `walk_views3` / `R-max` no longer get artificial `0.000` Noisy-TV rates (`0.083–0.087`).
2. **Zero ground-truth action-role leaks (`A1`):** All `11` permuted actions share uniform `OnlineViews3Core` slots; opportunistic probing uses strictly empirical `store.observed_inspections`; Noisy-TV is caught empirically via 1-repeat inspection/residual determinism checks (`4` steps, `tv_frac = 0.008`, `pk = True`); and `MitmOEVersionSpace` dynamically discovers combinators without `base_rels`/`comp_rels` hints — spontaneously resolving all five decomposable actions (`r3_union_01`, `r6_union_12`, `r7_comp_0_2`, `r8_invcomp_2_1`, `r9_union_02`).
3. **Stale `p_preq` & unlearnable-relation trap resolved (`A1`):** Epistemic priority uses calibrated `v3_margin_pos` (`τ_A1 = 4.0`) + low-count uncertainty (keeping `train_fit_acc >= 0.95` strictly as a solved gate, never as a bonus that obsesses over hard-to-fit relations); `alg_surprise` is late-gated to nearly converged relations (`mpos >= 3.0 & fit_acc >= 0.85`).
4. **Interactive partial-obs `A4 S1`, real clean-corridor steps, and neural `views3` `S2`:** `S1` explores unprobed side-doors interactively from `H_0`-only knowledge (zero offline `adj_full`); clean-corridor control counts real probe+backtrack steps (`+8` steps = `3.33%` overhead, zero hardcoded `+2`); `S2` runs on real `OnlineViews3Core` + `EpisodicTransitionStore` (`split = (1.000, 1.000)` with `s0_bit_exact = True` via a `119.9 KB` scoped context branch vs. `destructive_retrain (0.071, 0.800)`).
5. **Isolated `A3` anchor-outward controls (`all_at_once_proto_distill` & `anchor_outward_local_only`) + `lam = 0` nullspace control + vectorization:** Proves decisively on `W4_F3_mixed` that `all_at_once_proto_distill` drops to **`0.4767`** while **`anchor_outward_local_only` (`m ≤ 16` slate, NO global pass)** hits **`exW = 1.0000`** (`18.9 s`, `5×` faster than v1)!
6. **Immediate-certification sparse `A2` bump-and-replan vs. `tabular_dyna`, skewed `norm`/`unnorm` `crst_full`, and `1`-anchor $N = 1{,}024$:** Evaluates 24 sparse goal pairs immediately upon certification (`28%–34%` edge coverage), exercising `39–70` `analogy_prior` edges and real `bump-and-replan` (`0.21` bumps/goal on `iso90_perturbed`, `-36%` shorter paths than `tabular_dyna`).
7. **Bookkeeping & BLAS pinning:** Eliminated duplicate post-loop `A1` burst; pinned single-thread OpenBLAS/OMP/MKL (`910.2 s` wall vs. `910.0 s` CPU = exact `1.00×`).

---

## 2. World-by-World Detailed Results (`seed = 520`, `bit_exact = True`)

### 2.1 World A1 — `ActiveStruct` ($N = 256$, `11` permuted actions: `10` structured + Noisy-TV, `480` steps)

| Arm | Macro Unobs F1 | Micro Unobs F1 | Base F1 (`r0..r6`) | Comp F1 (`r7..r9`) | AUC (Macro / Micro) | Noisy-TV Frac (`parked`) | Wall (s) |
|---|---:|---:|---:|---:|---|---:|---:|
| `oracle_voi` *(upper bound)* | `0.9657` | `0.9792` | `0.9517` | `0.9984` | `0.6180 / 0.6205` | `0.000` (`False`) | `59.3` |
| **`active_v3_cluster_full`** *(100% leak-free)* | **`0.9598`** | **`0.9677`** | **`0.9425`** | **`1.0000`** | **`0.4998 / 0.5087`** | **`0.008` (`True`)** | **`56.1`** |
| `active_v3_myopic_k1` *(ablation)* | `0.9641` | `0.9733` | `0.9487` | `1.0000` | `0.5139 / 0.5294` | `0.008` (`True`) | `62.5` |
| `active_v3_no_algsurp` *(ablation)* | `0.9606` | `0.9702` | `0.9437` | `1.0000` | `0.5131 / 0.5283` | `0.008` (`True`) | `49.6` |
| `active_v3_no_vs` *(ablation)* | `0.9602` | `0.9647` | `0.9493` | `0.9855` | `0.4850 / 0.4976` | `0.008` (`True`) | `59.5` |
| `active_v3_shrink_perturb` *(update triad)* | `0.7885` | `0.8054` | `0.8370` | `0.6752` | `0.5256 / 0.5418` | `0.008` (`True`) | `63.5` |
| `active_v3_micro_refit` *(update triad)* | `0.2146` | `0.2091` | `0.2155` | `0.2124` | `0.2042 / 0.1950` | `0.008` (`True`) | `60.8` |
| `walk_views3` *(unguided interactive)* | `0.9482` | `0.9457` | `0.9260` | `1.0000` | `0.5306 / 0.5124` | `0.083` (`False`) | `69.6` |
| `passive_views3` *(0-transit uniform)* | `0.9435` | `0.9444` | `0.9274` | `0.9812` | `0.5698 / 0.5681` | `0.000` (`False`) | `71.3` |
| `frontier_bfs_rmax` / `tabular_dyna` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000 / 0.0000` | `0.087 / 0.085` (`False`) | `0.2` |
| `random_walk` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000 / 0.0000` | `0.108` (`True`) | `0.0` |
| **`bounded_store` (`cap=256`, `177` evict)** | **`0.9438`** | **`0.9507`** | — | — | — | `0.008` (`True`) | — |

**Honest unconfounded pilot findings for Contract Phase A.1:**
1. **Active allocation & Noisy-TV resistance:** Without any action-role hints, `active_v3_cluster_full` automatically allocated `20–34` probes to easy linear `perm`/`union` rules (`1.0000` F1), redirected **`81` and `117` probes** to hard nonlinear `r4_cond_02` (`0.9350`) and `r5_parity_12` (`0.6626`), empirically caught & parked Noisy-TV in **`4/480` steps (`0.8%` — `10.4×` lower waste than `walk_views3` `8.3%` and `R-max` `8.7%`)**, and beat both `walk_views3` (`0.9677` vs. `0.9457`, `+0.022` micro) and 0-transit `passive_views3` (`0.9444`, `+0.023`) while running `~20%` faster (`56.1 s` vs. `69.6–71.3 s`).
2. **Leak-free `MitmOEVersionSpace`:** Dynamically identified and resolved all 5 decomposable relations (`r3, r6, r7, r8, r9`), lifting `comp` (`0.9855 → 1.0000`) and AUC (`0.4850 → 0.4998`).
3. **Honest Cayley-graph diameter caveat (`cluster_k3` vs. `myopic_k1`):** On this low-diameter (`≤ 4`) Cayley graph, `myopic_k1` (`0.9733`, `aucM = 0.5139`) and `cluster_k3` (`0.9677`, `aucM = 0.4998`) are within `~0.01`; cluster amortization only separates strongly on higher-diameter room graphs (worth testing as a secondary comparator in Contract `A.1`, without over-claiming a gap on low-diameter worlds).
4. **Update triad:** `warm_start_burst` (`0.9677`) decisively beat `shrink_and_perturb_burst` (`0.8054`) and `periodic_micro_refit` (`0.2091`) at matched CPU.
5. **Calibrated `τ_A1 = 4.0`:** Learned relations (`f1 ≥ 0.935`) sit at `mpos ∈ [4.85, 6.27]`, cleanly separated from partial `r5_parity` (`f1 = 0.663`, `mpos = 3.84`).
6. **Negative controls:** `unstruct_neg` (`0.0058` vs. `R-max` `0.0000`); `sink_safety` (`28` safe component-0 probes vs. `0` naive).

---

### 2.2 World A2 — `OnlineAnalogy` ($N = 128$ opaque IDs + $N = 1{,}024$ frozen `views3-f0.8` check)

Evaluated on 24 goal pairs **immediately upon certification** (`28%–40%` edge coverage) whose shortest paths require unvisited edges:

| Regime | Cert (@ step, `%` edges) | `s_match` | Rel / Ent Acc | Unvis F1 | Analogy Solve (len) | `tabular_dyna` Solve (len) | Mean Bumps (`anEdges`) | False Commits |
|---|---|---:|---|---:|---|---|---|---:|
| **`iso_norm`** | **`True` @ `216` (`28.1%`)** | **`1.000`** | **`1.000 / 1.000`** | **`0.943`** | **`1.00` (`5.75`)** | `0.71` (`9.65`) | **`0.00` (`70`)** | **`0`** |
| **`iso90_perturbed`** | **`True` @ `264` (`34.2%`)** | **`0.938`** | **`1.000 / 1.000`** | **`0.865`** | **`1.00` (`5.75`)** | `1.00` (`8.96`) | **`0.21` (`52`)** | **`0`** |
| **`iso_skewed_norm`** | **`True` @ `312` (`40.6%`)** | **`0.946`** | **`1.000 / 0.911`** | **`0.790`** | `0.92` (**`6.64`**) | `0.92` (`8.55`) | **`1.12` (`39`)** | **`0`** |
| `iso_skewed_unnorm` *(ablation)* | `True` @ `312` (`40.5%`) | `0.880` | `1.000 / 0.894` | `0.777` | `1.00` (`8.63`) | `0.88` (`7.95`) | `1.75` (`39`) | `0` |
| **`noniso_W_C_control`** | **`False`** | `0.184` | `0.000 / 0.000` | `0.000` | `—` | `—` | `—` | **`0`** |
| **`n1024_scaling_check`** (`128/1024`, `7.8 s`) | `0`-anc: `False` / **`1`-anc: `True`** | `0.228` / **`1.000`** | `rel=1.000` / **`ent=0.828`** | `—` | `—` | `—` | `—` | **`0`** |

**Key findings:** Immediate online analogy yields **`+29%` goal solve rate and `-40.4%` shorter paths** over `tabular_dyna` at step 216 (`28.1%` coverage); on `iso90_perturbed`, soft margin-priced `analogy_prior` + Track 1b `bump-and-replan` recovers **`1.000`** goals at **`0.21` bumps/goal** and **`-35.8%` shorter paths** (`5.75` vs. `8.96`); under skewed exploration, support-normalized `crst_full` lifts `s_match` (`0.880 → 0.946`), cuts bumps (`-36%`), and cuts path length (`8.63 → 6.64`); and `1` anchor breaks `N = 1,024` regular-`perm` symmetry cleanly (`s_match = 1.000, ent_acc = 0.828` in `7.8 s` single-threaded).

---

### 2.3 World A3 — `OnlineDock` (Track 3 `W2` & `W4` + Isolated Controls + `lam = 0` Nullspace Check)

| World | Arm | `exW` | `Canc` | `CuntWw` | `rC` | Drift | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`W2_F2_ord_ord`** (`lam=0.002`, `p1=17.8s`) | `all_at_once_frozen_dock` *(Track 3 MLP)* | `0.7273` | `0.9291` | `0.7931` | `7.47` | `0.0000` | `7.8` |
| | `all_at_once_proto_distill` *(no outward wave)* | `0.8788` | `0.9550` | `0.8802` | `8.02` | `0.0000` | `4.1` |
| | **`anchor_outward_local_only`** *(`m≤16` slate, no global pass)* | **`0.9394`** | `0.9380` | `0.7735` | `14.15` | **`0.0000`** | **`4.9`** |
| | **`anchor_outward_kbranch_neg`** *(+ global refine)* | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`6.46`** | **`0.0000`** | **`6.7`** |
| | `anchor_outward_avg_init` *(ablation)* | `0.9091` | `0.9743` | `0.8993` | `6.79` | `0.0000` | `6.6` |
| | `anchor_outward_no_neg` *(ablation)* | `1.0000` | `1.0000` | `1.0000` | `7.67` | `0.0000` | `5.5` |
| **`W4_F3_mixed`** (`lam=0.002`, `p1=26.9s`) | `all_at_once_frozen_dock` *(Track 3 MLP)* | `0.7442` | `0.9422` | `0.9132` | `11.64` | `0.0000` | `11.8` |
| | `all_at_once_proto_distill` *(no outward wave)* | **`0.4767`** | `0.8713` | `0.8275` | `11.73` | `0.0000` | `11.7` |
| | **`anchor_outward_local_only`** *(`m≤16` slate, no global pass)* | **`1.0000`** | `0.9588` | `0.9492` | `16.47` | **`0.0000`** | **`18.9`** |
| | **`anchor_outward_kbranch_neg`** *(+ global refine)* | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`9.98`** | **`0.0000`** | **`23.7`** |
| | `anchor_outward_avg_init` *(ablation)* | `0.9419` | `0.9877` | `0.9742` | `10.23` | `0.0000` | `22.6` |
| | `anchor_outward_no_neg` *(ablation)* | `0.5465` | `0.8975` | `0.8480` | `17.40` | `0.0000` | `18.8` |
| **`W2_lam0_nullspace_ctrl`** (`lam=0.0`) | All 6 arms (`all_at_once`..`anchor_outward`) | `0.21–0.45` | `0.66–0.81` | `0.60–0.76` | `25.2–29.3` | `0.0000` | `3.8–7.8` |

**Decisive causal isolation:** On `W4_F3_mixed`, random prototype decoupling + 500-step global batch refinement (`all_at_once_proto_distill`) collapsed to **`0.4767`**, whereas **`anchor_outward_local_only` (strictly `m ≤ 16` local slate, zero global pass)** hit **`exW = 1.0000`** in **`18.9 s`**! Adding global refine sharpens `Canc` and `CuntWw` to `1.0000` and compresses `rC` (`16.47 → 9.98`). Meanwhile, `lam = 0` collapses every arm (`rC = 25–29`), confirming Theorem B1 Phase-1 L2 regularization remains essential.

---

### 2.4 World A4 — `HabitTrap` ($N = 128$ Interactive + Neural `views3` + $N = 1{,}024$ Check)

- **S1 (Interactive partial-observability shared-prefix shortcut, `H_0 = 12`, `opt = 5`, zero offline `adj_full`):**
  - `soft_tabu_modeA` (directed): **`found = True`, `shortcut_len = 5`, `ep_steps = 5`**, `H_0` protected intact.
  - `soft_tabu_modeB` (autonomous ep 11): **`found_at_ep = 11`, `20`-ep steps = `170` vs. `240` (`-29.2%`)**.
  - `hard_first_edge_tabu`: **`False`** (deadlocked on mandatory `0 → 1`); `uncertainty_only`: **`False`**; `epsilon_greedy`: `2 / 20`.
- **S2 (Real neural `OnlineViews3Core` + `EpisodicTransitionStore`, inferred minimal pivot `[0, 1]`, zero oracle `context_id`):**
  - **`non_destructive_pivot_split`** (`s0_bit_exact = True`, `119.9 KB` scoped context branch, zero $C_0$ replay): **`(C_0 = 1.000, C_1 = 1.000)`**.
  - `destructive_retrain` (overwriting slot 0 on $C_1$): **`(C_0 = 0.071, C_1 = 0.800)`** (real neural catastrophic forgetting!).
  - `uncertainty_only_arbitration`: **`(C_0 = 1.000, C_1 = 0.021)`**.
- **Clean-corridor control (REAL measured interactive probe+backtrack steps):** `+8` real steps across 20 episodes $\to$ **`3.33%` overhead** (`≤ 10%` bar), `0.000` habit degradation.
- **$N = 1{,}024$ scaling check:** **`alt_found = True` (`len 8 → 4`, `156` expansions, `0.093 s`)**.

---

## 3. Measured Computation & Memory Accounting

All timings from [phase-a-pilot-runtime.json](../reports/phase-a-pilot-runtime.json) (`CPU`, `torch_num_threads = 1`, `OPENBLAS/OMP/MKL_NUM_THREADS = 1`, `float32`, `bit_exact = True`):

- **Total pilot time & RSS:** **`910.2 s` (`15.2 min`) wall / `910.0 s` CPU** (exact `1.00×` single-thread parity: `A1`: `641.2 s`, `A2`: `12.7 s`, `A3`: `240.0 s` across 18 fits, `A4`: `3.8 s`, `bit_exact`: `12.5 s`); **peak RSS: `490.8 MB`**.
- **Per-component byte accounting (`A1` `active_v3_cluster_full`, uniform 11 slots):**
  - Persistent `views3` core (`d = 64, K = 4, H = 16, R = 11`): **`858,640 B` (`0.82 MB`, `float32`)**
  - Persistent Fixed Share + `p_preq`: **`352 B` (`float64`)**
  - Retained raw-sample replay (`EpisodicTransitionStore`): **`12.6 KB`** unbounded (`403` records) or **`8.0 KB`** under binding `cap = 256` (`177` evictions)
  - Transient AdamW peak update workspace: **`1.64 MB`** (`0 B` retained at deployment)
  - `A4 S2` parameter-isolated context-split branch (`d = 32, H = 8, R = 1`): **`122,800 B` (`119.9 KB`)**
  - `A3` docked prototype codes: **`12.5 KB`** (`W2`) / **`38.4 KB`** (`W4`), `0 B` Phase-1 replay.

---

## 4. Ready-to-Freeze Split Confirmation Contracts

With all six review catches closed and verified on `seed = 520`, Phase A is ready to freeze as two focused 5-seed fresh-seed confirmation contracts (independent per-world verdicts, parallelized across CPU workers with pinned `OPENBLAS_NUM_THREADS=1`):

1. **Contract Phase A.1 (`fresh seeds 581–585`):** `A1 ActiveStruct` (`active_v3_cluster_full` vs. `walk_views3`, `passive_views3`, `frontier_bfs_rmax`, `oracle_voi`, `warm_start` vs. `shrink_perturb` vs. `micro_refit`, `bounded_store cap=256`, Noisy-TV `≤ 3%`, `unstruct_neg`, `sink_safety`) + `A4 HabitTrap` (interactive S1 Mode A/B vs. `hard_first_edge_tabu`/`uncertainty_only`/`epsilon_greedy`, neural `views3` S2 pivot split vs. `destructive_retrain`/`uncertainty_only`, real-step clean-corridor `≤ 10%`, $N = 1{,}024$ check).
2. **Contract Phase A.2 (`fresh seeds 586–590`):** `A2 OnlineAnalogy` (`iso_norm`, `iso90_perturbed`, `iso_skewed_norm` vs. `unnorm`, immediate-cert sparse goals vs. `tabular_dyna`, `0` false commits on `noniso_W_C`, $N = 1{,}024$ 0- & 1-anchor check) + `A3 OnlineDock` (`anchor_outward_kbranch_neg` & `anchor_outward_local_only` vs. `all_at_once_frozen_dock`, `all_at_once_proto_distill`, `avg_branch_init`, `no_neg`, and `lam = 0` nullspace control on `W2_F2_ord_ord` & `W4_F3_mixed` at exact `0.0000` drift).
