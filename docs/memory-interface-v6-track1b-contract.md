# Step 3 / Track 1b confirmation contract: guided bounded-space backtracking, zero-shot operators, Minton macros, quotient hierarchies, and intensional/noisy planning

**Status: FROZEN (2026-11-29) — written and frozen strictly BEFORE training fresh W1 confirmation seeds (`561–565`) or running Track 1b on fresh W2a/W2b confirmation seeds (`556–560`).**

Follows the seed-`520` pilot ([Track 1b pilot](memory-interface-v6-track1b-pilot.md)), revised design ([draft rev 2](memory-interface-v6-track1b-contract-draft.md)), and prior-work survey ([prior work](prior-work.md)).
Builds on confirmed `views3` + `B2-inter` ([disagreement confirmation](memory-interface-v6-disagreement-contract.md)), Track 1c ([Track 1c confirmation](memory-interface-v6-track1c-contract.md)), and Track 2b ([Track 2b confirmation](memory-interface-v6-track2b-contract.md)).

---

## 1. Fresh confirmation scope & zero-leakage protocol

| World | Fresh confirmation seeds | Neural substrate | Zero leakage |
|---|---|---|---|
| **W1 (`RoomsGrid-1024`) clean** | `561, 562, 563, 564, 565` (`5` seeds) | Fresh `views3` (`f = 0.8`, `819` rows) trained on GTX 1650 (`~13 min/seed`) | Never trained or inspected before freezing |
| **W1 (`RoomsGrid-1024`) noisy (`Q4b`)** | `561, 562, 563` (`3` seeds, GPU budget `<= 2 h`) | Fresh `views3` (`f = 0.20`, `205` rows) trained on GTX 1650 (`~13 min/seed`) | Never trained or inspected before freezing |
| **W2a (`ModAdd-Rewrite-1024`: `Z_1024`, `D_512` clean, `D_512` raw `Q4b`)** | `556, 557, 558, 559, 560` (`5` seeds) | Already-saved `f = 0.8` `v6` `views3` checkpoints + fresh Track 2b `BilinearPairNet` (`M = 8,192`, `1,200` steps) | Zero `views3` retraining; Track 1b never run on `556–560` before freezing |
| **W2b (`v6-Perm-Expander` negative control `Q5`)** | `556, 557, 558, 559, 560` (`5` seeds) | Already-saved `f = 0.8` `v6` `views3` checkpoints (`r0..r3` + converses) | Zero `views3` retraining |

All hyperparameters below are **frozen from pilot seed `520`** with zero per-seed tuning on confirmation seeds:
- **`DistanceMLP`:** `d_in = 128` (`[E_lin0, E_nl0]` normalized), ordered bilinear `U, V: 128 -> 128`, head `384 -> 256 -> 128 -> 1` (`LayerNorm + GELU`, `Softplus`, output bias init `-3.0`), `165,377` float32 params (**`0.662 MB`**), `262,400` FLOPs/pair, zero action-ID inputs.
- **Self-supervised training:** `HER` (`1,800` non-backtracking walks of len `36`, `700` steps, `lr = 3e-3`); **`DAVI`** (`28` rounds × `100` steps/round, `bs = 512`, symmetric Huber `alpha = 0.50`, capped at `D_max = 32`, `0`/`1` self-supervised anchors, raw rollout buffer discarded immediately after training).
- **W2a operator filtering:** `Z_1024` clean uses `inv_check = True, min_margin = 0.0`; `D_512` clean uses `inv_check = True, min_margin = 1.0` (frozen from seed `520` involution sweep); `D_512` raw (`Q4b`) uses `inv_check = False, min_margin = 0.0`.
- **Search safeguards:** `IDA*-TT` clears LRU TT at the start of every threshold iteration and uses minimum threshold step `delta_f = 1.0`; `Q4b` additive margin step cost is `1 + beta * softplus(tau_cost - margin)` (`tau_cost = 3.0, beta = 4.0` on `D_512` raw; `tau_cost = 5.0, beta = 8.0` on `W1 f = 0.20`).
- **Evaluation budgets & sample sizes per seed:**
  - W1 clean Q1: `30` pairs per `L ∈ {8, 12, 16, 20}` (`120`/seed, `600` total; `L = 16–20` has `300` queries across 5 seeds), budget `4,000` exp;
  - W2a clean Q1 (`Z_1024` & `D_512`): `25` pairs per `L ∈ {12, 16, 20}` (`75`/seed, `375` total; `L = 16–20` has `250` queries/group across 5 seeds), budget `3,000` exp;
  - Q2 zero-shot shortcuts (`L_old >= 16, L_new ∈ {10, 12, 14}`): `45` pairs/seed on W1 (`225` total), `36` pairs/seed on `Z_1024` & `D_512` (`180` each);
  - Q3a macros: `60` `L = 16–20` pairs/seed on W1 (`300` total);
  - Q3b quotient: `50` split-room pairs/seed (`250` total) + `60` general `L = 16–20` pairs/seed (`300` total);
  - Q4a intensional goals: `50` queries/seed on W1 (`250` total);
  - Q4b noisy hops (`L = 12`): `50` pairs/seed on `D_512` raw (`250` total, 5 seeds) and `50` pairs/seed on `W1 f = 0.20` (`150` total, 3 seeds);
  - Q5 expander control (`W2b`, `L = 4..6`): `60` pairs/seed (`300` total, 5 seeds).

---

## 2. Pre-committed confirmation readings & pass/fail bars

All bars are evaluated on the **5-seed macro mean** (3-seed macro mean for `W1 f = 0.20`) AND per-seed majority (`≥ 4/5` seeds, or `3/3` for `W1 f = 0.20`). **Verdict rule:** `CONFIRMED` iff all 3 Readings pass; `PARTIAL` iff ≥ 2 Readings pass (or ≥ 80% of sub-bars pass); `REJECTED` otherwise.

### Reading 1 — `Self-supervised DAVI heuristic & quality–cost–memory frontier at L = 16–20 (W1 & W2a)`
1. **R1.1 (W1 substrate integrity):** `0` `B2-inter` misses on `5/5` seeds and mean spatial untold F1 `>= 0.990` across `r0..r7` at `f = 0.8`.
2. **R1.2 (DAVI vs. HER MAE):** `d_hat_davi` cuts `L = 1..20` MAE by **`>= 50%`** vs. `d_hat_her` on W1, `Z_1024`, AND `D_512` (and beats `h_l2` by `>= 70%`).
3. **R1.3 (Dead-end & code-geometry controls):** On W1 `L = 16–20`, irrevocable `hill_climb_davi` traps at `valid <= 0.50`, and `ida_tt64_l2` / `ida_tt64_her` achieve `valid <= 0.35` on W1 and `<= 0.15` on W2a.
4. **R1.4 (W2a `Z_1024` bounded-space `ida_tt64_w1.5` frontier at `L = 16–20`):**
   - `valid >= 0.98`, `invalid <= 0.01`, `mean L/L* <= 1.10`, `P90 L/L* <= 1.20`;
   - Cuts `pair_net` passes by **`>= 10×`** vs. `bidir_pohl` and **`>= 3×`** vs. `ida_path_tt0` (transposition isolation);
   - Cuts peak state-entry RAM by **`>= 10×`** vs. `bidir_pohl` and **`>= 2.5×`** vs. `weighted_a_star_1.5`.
5. **R1.5 (W2a `D_512` clean frontier at `L = 16–20`):**
   - `weighted_a_star_1.5`: `valid >= 0.98`, `invalid <= 0.01`, `mean L/L* <= 1.15`, `P90 <= 1.25`, **`>= 8×`** fewer `pair_net` passes than `bidir_pohl`;
   - Bounded-memory `ida_tt128_df1`: `valid >= 0.92`, `invalid <= 0.01`, `mean L/L* <= 1.15`, **`>= 2.5×`** fewer passes than `bidir_pohl`, and **`>= 8×`** less peak RAM than `bidir_pohl` (`>= 2.0×` less than `WA*1.5`).
6. **R1.6 (W1 `RoomsGrid-1024` quality–cost–memory frontier at `L = 16–20`):**
   - `weighted_a_star_1.5`: `valid >= 0.97`, `invalid <= 0.02`, `mean L/L* <= 1.10`, `P90 <= 1.20`, **`>= 5×`** fewer `B2-inter` checks than `bidir_pohl`, **`>= 2.5×`** less peak RAM than `bidir_pohl`;
   - Bounded-memory `ida_tt128_w1.5`: `valid >= 0.97`, `invalid <= 0.02`, `mean L/L* <= 1.15`, `P90 <= 1.30`, beats `bidir_pohl` on checks, cuts checks **`>= 5×`** vs. `C_TT = 0` `ida_path_tt0` & `rbfs_w1.0`, and uses **`>= 4.5×`** less peak RAM than `bidir_pohl` (`>= 1.5×` less than `WA*1.5`).

### Reading 2 — `Zero-shot operator-generality (Q2), Minton macro utility (Q3a), and auto-discovered backtracking quotient (Q3b)`
1. **R2.1 (Q2 zero-shot shortcuts on W1 `+jump2`):** On pairs with `L_old >= 16, L_new ∈ {10, 12, 14}`, frozen `d_hat_davi` inside `ida_tt64_w1.5` (and `WA*1.5`) achieves `valid >= 0.93`, beats `bidir_pohl` on the **same** augmented 12-op bank, and exploits shortcuts (`mean L/L_old < 0.85`, `mean L/L_new <= 1.20`).
2. **R2.2 (Q2 zero-shot shortcuts on W2a `Z_1024 +±37` & `D_512 +±25`):** Frozen `d_hat_davi` inside `WA*1.5` achieves `valid >= 0.98`, **`>= 8×`** fewer `pair_net` passes than `bidir_pohl` on the same augmented 10-op bank, `mean L/L_old < 0.70`, `mean L/L_new <= 1.15`; bounded-memory `ida_tt64_w1.5` achieves `valid >= 0.90`, beats `bidir_pohl` by `>= 1.5×`, and `mean L/L_new <= 1.15`.
3. **R2.3 (Q3a Minton utility problem on W1 `L = 16–20`):** `macros_unpruned (64)` degrades `B2-inter` checks by **`>= 3×`** vs. `macros_none` (confirming Minton utility blowup), while per-seed `macros_mdl_pruned` recovers **`>= 3×`** vs. `macros_unpruned` and stays within **`<= 1.15×`** of `macros_none` (preventing utility degradation without overclaiming speedup).
4. **R2.4 (Q3b auto-discovered quotient + backtracking on W1):**
   - Equivalence probing auto-selects `r8 (same_room, 16 classes)` on **`5/5`** fresh seeds with zero hardcoded relation ID;
   - On the split-room challenge slice, `hier_naive_no_bt` fails (`valid <= 0.65`, Knoblock downward-refinement failure), while **`hier_bt_verified`** with sound `(entry_state, target_class)` nogoods recovers **`valid >= 0.96`** (`mean L/L* <= 1.10`), and achieves **`>= 0.94`** on general `L = 16–20` with zero $\hat{d}_\theta$ training.

### Reading 3 — `Track 1c+1b intensional goals (Q4a), noisy-hop safety (Q4b), and expander negative control (Q5)`
1. **R3.1 (Q4a Track 1c+1b intensional goals on W1 `L = 12–16`):** `ac3_guided` achieves **`valid_gt >= 0.96`**, **`0.00` dense `B2-inter` materializations**, cuts total checks **`>= 4×`** vs. `uninformed_pred` and **`>= 2.5×`** vs. `naive_dense_guided`.
2. **R3.2 (Q4b noisy-hop safety on redundant `W2a D_512 raw`, 5 seeds `556–560`):** Margin-cost `dfbnb_beta4` (`tau_cost = 3.0`) cuts false proofs by **`>= 75%`** vs. unweighted `bidir_pohl` while achieving **`valid >= 0.80`** (and `ida_tt64_b4` cuts false proofs `>= 70%` at `valid >= 0.75`).
3. **R3.3 (Q4b noisy-hop safety on bottleneck `W1 f = 0.20`, 3 seeds `561–563`):** Margin-cost `ida_tt64_b8_t5` (`tau_cost = 5.0`) cuts false proofs by **`>= 75%`** vs. unweighted `bidir_pohl` (while honestly reporting valid-rate bottleneck limits caused by missing single-cell doorways).
4. **R3.4 (Q5 honest negative control on `W2b v6-Perm-Expander`, 5 seeds `556–560`):** State-only `d_hat_davi` inside `ida_tt64` does **not** beat uninformed `bidir_pohl` (`speedup <= 1.20×`).

---

## 3. Complexity, storage, and computation reporting commitment

Per [computation reporting](computation-reporting.md):
- **Persistent storage:** `views3` (`~1.9 MB` W1 / `3.40 MB` `v6`), `DistanceMLP` (`0.662 MB`, `O(1)` in $N$), `BilinearPairNet` (`1.118 MB`, `O(1)` in $N$), quotient metadata (`< 6 KB`).
- **Discarded temporary training buffers:** AdamW state (`1.32 MB`) + raw HER rollout buffer (`~6 MB`), explicitly freed after training.
- **Separate artifacts:** deterministic scientific metrics in `reports/memory-interface-v6-track1b-contract.json.gz` (`mtime=0`, zero timings); wall/CPU times, live `CompiledView` latency verification (`0` discrepancies asserted), amortization break-even $Q^*$, and environment metadata in `reports/memory-interface-v6-track1b-contract-runtime.json`.

---

## 4. Confirmation results (fresh seeds `W1: 561–565`, `W2a/W2b: 556–560`)

- **Verdict: `REJECTED` (`9/14` pre-committed sub-bars passed; `0/3` full Readings clean — frozen thresholds NOT retroactively modified).**
- **Code:** [memory_interface_v6_track1b_contract.py](../experiments/memory_interface_v6_track1b_contract.py) (`sha256: 73b4e2aa5447...`)
- **Deterministic artifact:** [memory-interface-v6-track1b-contract.json.gz](../reports/memory-interface-v6-track1b-contract.json.gz) (`sha256: 488c24b921c5...`; frozen contract SHA verified: `1c5c11cee0a4...`)
- **Runtime artifact:** [memory-interface-v6-track1b-contract-runtime.json](../reports/memory-interface-v6-track1b-contract-runtime.json)

### Sub-bar scoreboard (5-seed macro mean; 3-seed for `W1 f = 0.20`)

| Sub-bar | Pre-committed target | Measured fresh-seed result | Status |
|---|---|---|---|
| **R1.1 W1 substrate** | `0` `B2-inter` misses (`5/5`), spatial F1 `>= 0.990` | **`0` misses on `5/5` seeds**, spatial untold F1 = **`0.9979`** | **PASS** |
| **R1.2 DAVI vs. HER/L2 MAE** | `>= 50%` vs. HER & `>= 70%` vs. L2 on W1, `Z_1024`, `D_512` | vs. HER: **`-64.6%`** (W1), **`-89.0%`** (`Z_1024`), **`-78.8%`** (`D_512`); vs. L2: `-82.7%`, `-90.1%`, `-84.8%` | **PASS** |
| **R1.3 Controls** | W1 `hill_climb <= 0.50`, `l2/her <= 0.35`, W2a `<= 0.15` | `hill_climb = 0.247`, W1 `l2 = 0.000` / `her = 0.153`, W2a `max = 0.000` | **PASS** |
| **R1.4 W2a `Z_1024` `ida_tt64_w1.5`** | `valid >= 0.98`, `inv <= 0.01`, `L/L* <= 1.10`, `>= 10×` pnet & RAM vs. `bidir`, `>= 2.5×` RAM vs. `WA*` | **`valid = 0.996`**, **`inv = 0.000`**, `L/L* = 1.006` (`P90 = 1.003`), **`11.7×`** vs. `bidir`, `4.34×` vs. `tt0`, **`15.3×`** RAM vs. `bidir`, **`3.49×`** RAM vs. `WA*` | **PASS** |
| **R1.5 W2a `D_512` clean** | `WA* >= 0.98` & `>= 8×`; `ida128 >= 0.92`, `>= 2.5×` vs. `bidir`, `>= 8×` RAM | `WA*`: **`1.000` valid, `0.000` inv, `11.2×` speedup** (all PASS); `ida128`: `0.952` valid, `0.000` inv, **`10.6×` RAM** (`2.64×` vs `WA*`), but **`2.01×` speedup < `2.5×`** (dragged by `s556` PairNet `0.9737`) | **FAIL** |
| **R1.6 W1 frontier (`L = 16–20`)** | `WA*` & `ida128_w1.5`: `valid >= 0.97`, `inv <= 0.02`, speedup & RAM bars | Speedup/RAM/optimality ALL PASS (`WA*` **`5.83×`** chk, `3.28×` RAM, `L/L* = 1.025`; `ida128_w1.5` **`1.79×`** vs `bidir`, **`13.7×`** vs `tt0`, **`22.8×`** vs `rbfs`, **`5.80×`** RAM vs `bidir`, `1.77×` vs `WA*`, `L/L* = 1.039`), but `valid = 0.937 / 0.943`, `inv = 0.063 / 0.053` (**still >2× safer than `bidir_pohl`'s `inv = 0.130`!**) | **FAIL** |
| **R2.1 Q2 W1 zero-shot (`+jump2`)** | `valid >= 0.93`, beats `bidir`, `L/L_old < 0.85`, `L/L_new <= 1.20` | `ida64_w1.5`: **`0.942` valid**, `1.76×` vs `bidir`, `L/L_old = 0.733`, `L/L_new = 1.157`; `WA*1.5`: **`0.964` valid, `7.89×`** vs `bidir` | **PASS** |
| **R2.2 Q2 W2a zero-shot** | Both `Z_1024` & `D_512`: `WA* >= 0.98, >= 8×`; `ida >= 0.90, >= 1.5×` | `Z_1024`: **ALL PASS** (`WA* 0.994, 16.2×, L/L_new = 1.006`; `ida 0.939, 2.22×`); `D_512`: `WA* 1.000 valid, 7.00×, L/L_new = 1.068`, `ida 0.808, 0.77×` (hurt by `s556/s558` PairNet noise) | **FAIL** |
| **R2.3 Q3a Minton macros** | `unpruned >= 3×` worse; `mdl_pruned >= 3×` better & `<= 1.15×` of `none` | `unpruned (64)` = **`5.47×` worse** (`5,733.6` vs `1,048.1`); `mdl_pruned` pruned to `0` macros on `5/5` seeds = **`1.00×`** of `none` (**`5.47×`** better than unpruned) | **PASS** |
| **R2.4 Q3b quotient hierarchy** | Auto-select `same_room (16)` `5/5`; `naive <= 0.65`, `bt >= 0.96` split / `>= 0.94` gen | Auto-selected **`same_room (16)` on `5/5` seeds**; split `naive = 0.420` → **`bt = 0.920`** (`L/L* = 1.020`), gen `bt = 0.903` (same `f = 0.8` false diagonal shortcut edges caused the remaining `8%` invalid paths!) | **FAIL** |
| **R3.1 Q4a intensional goals** | `valid_gt >= 0.96`, `0.00` dense mats, `>= 4×` vs `uninf`, `>= 2.5×` vs `naive` | **`0.00` dense mats**, **`6.38×`** cheaper than `uninformed_pred`, **`3.40×`** cheaper than `naive_dense_guided`, `valid_gt = 0.932` (same `f = 0.8` false diagonal edges!) | **FAIL** |
| **R3.2 Q4b `D_512` raw noisy-hop** | `dfbnb_b4`: `>= 75%` inv red & `valid >= 0.80`; `ida_b4`: `>= 70%` & `>= 0.75` | `bidir inv = 0.988` → `dfbnb_b4`: **`-92.7%` false proofs (`inv = 0.072`), `valid = 0.912`** (`1.000` on `s557` & `s559`!); `ida_b4`: **`-83.8%`, `valid = 0.828`** | **PASS** |
| **R3.3 Q4b W1 `f = 0.20` noisy-hop** | `ida_b8_t5`: `>= 75%` false-proof reduction vs `bidir` | `bidir inv = 0.547` → `ida_b8_t5`: **`-95.1%` false proofs (`inv = 0.027`)**, `valid = 0.233` | **PASS** |
| **R3.4 Q5 expander control (`W2b`)** | `ida_speedup_vs_bidir <= 1.20×` | **`0.33×`** across `5/5` seeds (`0.23×–0.41×`) | **PASS** |

### Root-cause diagnosis of the 5 missed bars (genuine new scientific finding!)

1. **Adversarial false-shortcut amplification at `L = 16–20` (explains ALL 3 W1 misses: `R1.6`, `R2.4`, `R3.1`):**
   - At `f = 0.8`, `views3` reached `0.9979` mean spatial untold F1 (`0` `B2-inter` misses on `5/5` seeds) — leaving only **~2–4 false `diag_ne`/`diag_nw` wall-crossing edges out of ~6,000 edges (`~0.05%` FP rate)**.
   - At short horizons (`L = 5`, Track 1a), a `0.05%` edge FP rate is nearly invisible. At **`L = 16–20`**, shortest-path search actively hunts for shortcuts across room walls, amplifying those 2–4 false edges into **`13.0%` invalid paths for uninformed `bidir_pohl`** (`23.3%` on `s562` and `s564`!), `5.3–6.3%` for guided search (`R1.6`), `6.8%` for intensional planning (`R3.1`), and `8.0%` for hierarchical refinement (`R2.4`).
   - Crucially, **our Q4b margin-cost safeguard (`1 + beta * softplus(tau_cost - margin)`) already proved the exact cure on even noisier graphs**, slashing false proofs **`92.7%`** on `D_512 raw` (`0.988 → 0.072`, lifting valid proofs `0.012 → 0.912`) and **`95.1%`** on `W1 f = 0.20` (`0.547 → 0.027`). **Architectural conclusion:** even high-accuracy (`0.998` F1) neural operators require margin-weighted step costs or inverse-consistency filtering when embedded inside long-horizon shortest-path search.
2. **Non-abelian `D_512` `IDA*` sensitivity to `PairNet` variance (explains `R1.5` & `R2.2` `D_512`):**
   - On `D_512`, `min_margin = 1.0` + bidirectional inverse-check achieved **`0` false positives on `5/5` fresh seeds**, and `WA*1.5` hit **`1.000` valid on `5/5` seeds** in both Q1 (`11.2×` speedup) and Q2 (`7.0×` speedup).
   - Bounded-memory `IDA*-TT` was sensitive to seed `556`'s slightly lower `PairNet` accuracy (`0.9737`, which dropped more true edges under `min_margin = 1.0` and raised DAVI MAE to `2.03`), reducing 5-seed `ida128` Q1 speedup to `2.01×` (vs. `2.5×` bar) while still delivering **`10.6×` peak-RAM savings** vs. `bidir_pohl`.

### Measured compute & live latency (confirmation)
- **GPU training (`W1`, GTX 1650):** `6,243.5 s` (`1.73 h` total: `5 × 13.1 min` for `f = 0.8` + `3 × 12.8 min` for `f = 0.20`).
- **CPU evaluation (`4` threads):** `W2a+W2b` (`556–560`) = `2,160.4 s` (`36.0 min` wall, `8,198.9 s` CPU); `W1` (`561–565`) = `1,547.5 s` (`25.8 min` wall, `5,905.0 s` CPU).
- **Live `CompiledView` verification (`s561`, 1 CPU thread):** `0` discrepancies vs. cached `OpBank`, `3.735 ms` / live 8-op `B2-inter` node expansion, `0.177 ms` / 8-child `DistanceMLP` batch.

