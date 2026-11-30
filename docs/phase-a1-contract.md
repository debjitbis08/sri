# Confirmation Contract Phase A.1: Active Relational Probing (`A1`) & Non-Destructive Habit Suspension (`A4`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `581, 582, 583, 584, 585` (5 previously unused seeds, strictly disjoint from pilot `seed = 520`, post-`v6` seeds `546–580`, and Phase A.2 seeds `586–590`). Zero hyperparameter or threshold tuning permitted on `581–585`.  
**Predecessor:** [Phase A pre-contract design](phase-a-precontract-design.md) and [Phase A pilot v2](phase-a-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_a_core.py](../experiments/phase_a_core.py), [phase_a1_contract.py](../experiments/phase_a1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase A](prior-work.md#phase-a-minimal-unknown-environments-active-probing-online-relational-updates-and-habit-suspension-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `A1` active probing corresponds to Query-by-Committee / BALD ensemble disagreement (Seung et al. 1992; Houlsby et al. 2011; Shyam et al. 2019; Pathak et al. 2019), active finite-automaton identification without reset (Angluin 1987; Rivest & Schapire 1993), Dyna fast episodic memory (Sutton 1990; Blundell et al. 2016), and Tarski combinator version-space halving (`mitm_oe`, Track 1a **[read]**).
  - `A4` habit suspension corresponds to Glover's (1989) Tabu Search with aspiration criterion over a protected baseline habit (`IDA*-TT` / Dijkstra), paired with Gershman, Blei & Niv's (2010) non-destructive latent-cause / context-split adaptation and parameter-isolated scoped adapters.
- **What literature predicts & known failure modes:**
  - `R-max` / Frontier BFS (Brafman & Tennenholtz 2002; Yamauchi 1997) is near-optimal on unstructured graphs (`A1.6` unstructured negative control verifies honest parity).
  - Prediction-error curiosity stalls on stochastic distractors (Burda et al. 2019 Noisy-TV); `A1` uses deterministic-action / closed-set-inspection `k_out > 1` empirical parking.
  - Uncertainty-only habit arbitration (Daw et al. 2005; Keramati et al. 2011) never suspends a `0`-error habit (local-consistency trap); hard first-edge blocking deadlocks on shared mandatory prefixes.
- **Mandatory cheaper baselines included:** `frontier_bfs_rmax`, `walk_views3` (unguided interactive `views3`), `passive_views3` (zero-transit uniform), `oracle_voi` (upper bound), `active_v3_shrink_perturb` & `active_v3_micro_refit` (matched-CPU update triad), `hard_first_edge_tabu`, `uncertainty_only_arbitration`, `epsilon_greedy_jitter`, and neural `destructive_retrain`.
- **Contribution beyond prior work:** No novel bandit or tabu algorithm is claimed; this contract confirms whether the frozen post-`v6` `views3` + `B2-inter` substrate supports leak-free active relational probing, bounded-memory online updates, and non-destructive neural habit suspension across 5 fresh seeds on CPU.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker; aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-a1-contract-runtime.json`.
- **World A1 (`ActiveStruct`, $N = 256$, `11` randomly permuted actions: `10` structured + Noisy-TV, `480` steps, 100% leak-free):**
  - Persistent core (`d = 64, K = 4, H = 16, R = 11`, `float32`): `858,640 B` (`0.82 MB`); Fixed Share + `p_preq`: `352 B` (`float64`).
  - Retained raw-sample replay (`EpisodicTransitionStore`): `≤ 15.4 KB` unbounded (`≤ 480` records × `32 B`), or **`8.0 KB`** under binding `cap = 256`.
  - Transient peak AdamW `(m, v)` workspace during bursts (`burst_every = 24`, `burst_steps = 60`, `lr = 1e-2`, `wd = 0.02`, `τ_A1 = 4.0`): `1.64 MB` (`0 B` retained at deployment).
  - Time orders: hop inference $O(K d^2 + K N d)$; burst $O(K_{\text{burst}} B d (K d + N))$; probe selection $O(|E_{\text{obs}}| + N k)$.
- **World A4 (`HabitTrap`, $N = 128$ interactive partial-obs `S1`, real-step clean-corridor control, neural `OnlineViews3Core` `S2`, $N = 1{,}024$ scaling check):**
  - Habit spec: `≤ 256 B` declarative JSON/dict; neural `S2` scoped context branch (`d = 32, K = 4, H = 8, R = 1`): `122,800 B` (`119.9 KB`, `0 B` $C_0$ replay).
- **Separate reports:** `reports/phase-a1-contract.json.gz` (deterministic science + bit-exact check) and `reports/phase-a1-contract-runtime.json` (contract/source SHA-256s, env/BLAS settings, wall/worker CPU seconds, peak RSS).

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 581` `A1` `active_v3_cluster_full` bit-for-bit). Verdicts are scored **independently** as `A1_VERDICT` and `A4_VERDICT`.

### World A1 (`ActiveStruct`, fresh seeds `581–585`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`A1.1`** | `active_v3_cluster_full` unobserved F1 & beating tabular `R-max` | Mean micro F1 `≥ 0.92` (`5/5` seeds `≥ 0.88`), mean macro F1 `≥ 0.90`, `5/5` seeds beat `frontier_bfs_rmax` (`0.0000`) by `≥ +0.85` |
| **`A1.2`** | Beating unguided `walk_views3` & competitive with 0-transit `passive_views3` / below `oracle_voi` | Mean micro F1 `active ≥ walk_views3 + 0.005` (`≥ 4/5` seeds win), mean micro F1 `active ≥ passive_views3 - 0.02`, and mean micro F1 `active ≤ oracle_voi + 0.01` |
| **`A1.3`** | Leak-free Noisy-TV empirical parking & waste reduction | `tv_empirically_parked == True` on `5/5` seeds, mean `tv_frac ≤ 0.025`, and `≤ 0.35 ×` `walk_views3` mean `tv_frac` |
| **`A1.4`** | Matched-CPU update triad (`warm_start` vs. `shrink_perturb` & `micro_refit`) | `active_v3_cluster_full` (`warm_start_burst`) beats both `active_v3_shrink_perturb` and `active_v3_micro_refit` on micro F1 on `5/5` seeds |
| **`A1.5`** | Leak-free `MitmOEVersionSpace` & binding bounded-store (`cap = 256`) | Mean `comp_unobs_f1 ≥ 0.98` AND `bounded_store (cap=256)` mean micro F1 `≥ 0.90` with `> 100` evictions on `5/5` seeds |
| **`A1.6`** | Negative controls (`unstruct_neg` & `sink_safety`) | `unstruct_neg` `active` macro F1 `≤ 0.05` on `5/5` seeds AND `sink_safety` exhausts component 0 before jumping on `5/5` seeds (`naive = 0/5`) |

### World A4 (`HabitTrap`, fresh seeds `581–585`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`A4.1`** | Interactive partial-obs `S1` shared-prefix shortcut (`12 → 5`) | `soft_tabu_modeA` finds `len = 5` (`H_0` protected) on `5/5` seeds; `soft_tabu_modeB` finds by ep 11 (`20`-ep steps `< 200` vs. `240`) on `5/5` seeds; `hard_first_edge_tabu` `0/5`, `uncertainty_only` `0/5`, `epsilon_greedy` mean `< 25%` |
| **`A4.2`** | Neural `OnlineViews3Core` `S2` inferred-pivot context split (zero oracle `context_id`) | Exact pivot `[0, 1]` inferred on `5/5` seeds; `slot0_bit_exact == True` on `5/5` seeds; `non_destructive_pivot_split` mean `(C_0 ≥ 0.98, C_1 ≥ 0.95)` (`5/5` seeds `C_0 ≥ 0.95, C_1 ≥ 0.90`), beating `destructive_retrain` on `C_0` by `≥ +0.70` and `uncertainty_only` on `C_1` by `≥ +0.80` |
| **`A4.3`** | Real-step clean-corridor control & $N = 1{,}024$ scaling check | Clean-corridor Mode-B overhead `≤ 0.10` (`0.000` habit degradation) on `5/5` seeds; $N = 1{,}024$ finds shorter alternative on `5/5` seeds |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `581–585`)

- **Verdicts:** **`A1_VERDICT = CONFIRMED` (`6/6` bars PASS)** | **`A4_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`D1_bit_exact = True`**.
- **Artifacts:** [phase-a1-contract.json.gz](../reports/phase-a1-contract.json.gz) (deterministic science) and [phase-a1-contract-runtime.json](../reports/phase-a1-contract-runtime.json) (runtime & hashes).
- **Computation:** `1,569.7 s` (`26.2 min`) wall across `5` parallel single-thread CPU workers (`7,571.1 s` aggregate worker CPU, `OPENBLAS/OMP/MKL_NUM_THREADS=1`, `torch_num_threads=1`; run concurrently alongside Phase A.2 on 6 physical Ryzen 5 3600 cores), `436.3 MB` max worker peak RSS.

### 4.1 Pre-Committed Bar Ledger (`581–585`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 581` `A1` run |
| **`A1.1`** | **PASS** | `active_v3_cluster_full` mean micro **`0.9693`** (`min = 0.9626`), mean macro **`0.9603`**, beats `frontier_bfs_rmax` (`0.0000`) `5/5` |
| **`A1.2`** | **PASS** | Mean micro **`0.9693`** beats `walk_views3` (`0.9484`, **`5/5` wins**) and 0-transit `passive_views3` (`0.9445`, **`5/5` wins**); cleanly beneath `oracle_voi` (`0.9796`) |
| **`A1.3`** | **PASS** | Noisy-TV empirically parked **`5/5`**, mean `tv_frac = 0.0083` (`4/480` steps — **`10.3×` lower** than `walk_views3` `0.0854`) |
| **`A1.4`** | **PASS** | `warm_start_burst` (`0.9693`) beats `shrink_and_perturb_burst` (`0.7810`) and `periodic_micro_refit` (`0.2131`) on **`5/5` seeds** |
| **`A1.5`** | **PASS** | Leak-free `MitmOEVersionSpace` mean `comp_unobs_f1 = 1.0000` (`5/5` seeds); `bounded_store (cap=256, 8.0 KB)` mean micro **`0.9628`** (`min = 145` evictions/seed) |
| **`A1.6`** | **PASS** | Unstructured random-graph `max macro = 0.0057` (`5/5`); `sink_safety` **`5/5`** (`naive = 0/5`) |
| **`A4.1`** | **PASS** | Interactive partial-obs `S1`: Mode A **`5/5`** (`len = 5`, `H_0` protected), Mode B **`5/5`** (ep 11, `< 200/240` steps), `hard_first_edge_tabu = 0/5`, `uncertainty_only = 0/5`, `epsilon_greedy = 1.0%` |
| **`A4.2`** | **PASS** | Neural `OnlineViews3Core` `S2`: exact pivot `[0, 1]` **`5/5`**, `slot0_bit_exact` **`5/5`**, **`split = (1.0000, 1.0000)`** (`5/5` seeds, `119.9 KB` scoped branch) vs. `destructive_retrain` (`C_0 = 0.0636`) and `uncertainty_only` (`C_1 = 0.0216`) |
| **`A4.3`** | **PASS** | Real-step clean-corridor overhead **`3.33%`** (`≤ 10%`, `0.000` habit degradation) `5/5`; $N = 1{,}024$ shorter alt found **`5/5`** (`len 8 → 5–6`) |

### 4.2 Per-Seed Breakdown (`581–585`)

| Seed | `A1` Active Micro | `walk_views3` | `passive_views3` | `oracle_voi` | `bounded` (`evict`) | `tv_frac` | `A4 S2` Split `(C0, C1)` | `A4 S2` Destr `C0` | `A4` `N=1024` Alt |
|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| `581` | `0.9626` | `0.9466` | `0.9481` | `0.9811` | `0.9450` (`168`) | `0.0083` | `(1.000, 1.000)` | `0.0526` | `len 6` (`812` exp) |
| `582` | `0.9738` | `0.9445` | `0.9515` | `0.9804` | `0.9705` (`145`) | `0.0083` | `(1.000, 1.000)` | `0.0889` | `len 6` (`817` exp) |
| `583` | `0.9667` | `0.9474` | `0.9314` | `0.9768` | `0.9528` (`166`) | `0.0083` | `(1.000, 1.000)` | `0.0709` | `len 5` (`616` exp) |
| `584` | `0.9745` | `0.9531` | `0.9559` | `0.9798` | `0.9715` (`164`) | `0.0083` | `(1.000, 1.000)` | `0.0494` | `len 6` (`766` exp) |
| `585` | `0.9689` | `0.9502` | `0.9356` | `0.9796` | `0.9743` (`172`) | `0.0083` | `(1.000, 1.000)` | `0.0563` | `len 6` (`969` exp) |
| **Mean** | **`0.9693`** | `0.9484` | `0.9445` | `0.9796` | **`0.9628`** (`163`) | **`0.0083`** | **`(1.000, 1.000)`** | `0.0636` | **`5/5` shorter** |
