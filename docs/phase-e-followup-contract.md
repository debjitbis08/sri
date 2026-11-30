# Phase E Targeted Follow-Up Contract (`F-E2`: Closing `E2.2` D-Optimal Probe Leverage & `E2.3` Cosine LR Convergence)

**Status:** Frozen pre-run follow-up contract, 2026-11-30. **No follow-up runs executed at freeze time.**  
**Fresh seeds:** `651, 652, 653, 654, 655` (5 previously unused seeds, strictly disjoint from dev pilot `520`, Phase E.1 `641–645`, and Phase E.2 `646–650`). Zero tuning on `651–655`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification closing the two `E2` failure modes exposed on `641–645` ([Phase E.1 results](phase-e1-contract.md#4-results-executed-2026-11-30-fresh-seeds-641645)).  
**Predecessors:** [Phase E.1 Contract](phase-e1-contract.md) (`E1 CONFIRMED 3/3`, `E2 REJECTED 1/3`), [Phase E.2 Contract](phase-e2-contract.md) (`E3 CONFIRMED 3/3`).  
**Code:** [phase_e_core.py](../experiments/phase_e_core.py), [phase_e_pilot.py](../experiments/phase_e_pilot.py), [phase_e_followup.py](../experiments/phase_e_followup.py).

---

## 1. Exact Diagnosed Causes on `641–645` & Targeted Mechanistic Fixes

1. **`E2.2` (`uncertain_probeable_acc = 0.85` on `s645`, mean `0.920` vs. `>= 0.94`):**
   - *Cause:* The two-tap candidate set `[-0.25, +0.22]` had total slope-identification span $\Delta u = 0.47$, causing extrapolated posterior gain variance at $u^* \approx 1.4$ to exceed the $\pm 0.06$ goal band on 3/20 episodes of `s645`.
   - *Fix:* Widen the tube-safe negative-direction tap candidate (`u_0 = -0.45` safely away from `x_hazard = 1.0`, `u_1 = +0.26`, $\Delta u = 0.71$), cutting posterior gain variance by `> 2×` under the exact same 3-sigma reachability safety gate (`0.0` hazard drops, `0.0` probes on `tight_known_safe`).
2. **`E2.3` (`sensorless_align_acc = 0.771` on `s641` & `0.833` on `s644`):**
   - *Cause:* `CurriedGatedEntityOpCore.fit` ran constant `lr = 0.04` Adam for `280` steps without LR decay, leaving `0.007–0.012` residual oscillation around the `±0.025` alignment tolerance on `2/5` seeds (`1.000` on `3/5`).
   - *Fix:* Add deterministic `CosineAnnealingLR` (`0.04 → 0.001` over `360` steps) in `CurriedGatedEntityOpCore.fit`.

---

## 2. Prior Work & Computation Reporting

Prior work citations, baselines, complexity orders, and separated byte accounting remain identical to [Phase E.1 §1–§2](phase-e1-contract.md#1-prior-work--cheaper-baselines). Execution uses 5 parallel single-thread CPU workers (`--workers 5`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`), writing separate canonical SHA-256 verified scientific JSON (`reports/phase-e-followup.json.gz`) and runtime JSON (`reports/phase-e-followup-runtime.json`).

---

## 3. Pre-Committed Pass/Fail Bars (`651–655`, Identical Strict `E2` Bars + `DET_F`)

Requires global determinism bar **`DET_F`: `bit_exact == True`** (repeating `seed = 651` smoke replay bit-for-bit).

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-E2.1`** | Event-driven hybrid accuracy, compact mode hops & Zeno hysteresis | Identical to `E2.1`: `final_pos_mae <= 0.05` (`5/5`), `mean_mode_hops <= 4.0` (`5/5`), `zeno_stall_rate == 0.0` (`5/5`, vs. `naive >= 0.80`), `>= 3×` lower MAE & `<= 0.02×` bytes vs. `fixed_dt_unconstrained_mlp`, `>= 4×` lower MAE vs. `mode_blind_smooth_ode` (`5/5`) |
| **`F-E2.2`** | Separated $(\phi_m, \Sigma_\psi)$ active sys-id & safety gate | Identical to `E2.2`: `tight_known_safe_acc >= 0.95` at `0.0` probes (`5/5`, vs. `collapsed <= 0.10`), `uncertain_probeable_acc >= 0.90` (`5/5`, mean `>= 0.94`) at `<= 2.0` probes (vs. `blind <= 0.15` & `random_tap` mean margin `>= +0.25` `5/5`), `hazard_drop_rate == 0.0` (`5/5`, vs. `blind >= 0.25` & `random_tap >= 0.10` `5/5`) |
| **`F-E2.3`** | Curried gated entity ops $Op(a, u)$, inert mask, $O(d)$ bytes & jig `snap` | Identical to `E2.3`: `heldout_op_mae <= 0.015` (`5/5`), `inert_false_activation_rate == 0.0` (`5/5`, vs. `untyped == 1.0`), `jig_discovery_f1 == 1.0` (`5/5`), `sensorless_align_acc >= 0.95` (`5/5`, vs. `open_loop <= 0.20` & `dense_b1 <= 0.25`), `per_entity_bytes <= 128` (`<= 0.125×` dense B1 `5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `651–655`)

- **Verdict:** **`E2_FOLLOWUP_VERDICT = REJECTED` (`2/3` bars PASS: BOTH targeted fixes `F-E2.2` and `F-E2.3` PASSED `5/5` at `1.000` ceiling; `F-E2.1`—already confirmed `5/5` on `641–645`—passed `final_pos_mae <= 0.05` `5/5` & `zeno_stall_rate == 0.0` `5/5` vs. `1.0` naive, tripping solely on `s652`'s per-seed ratio `2.18×` vs. `3.0×` MLP / `3.76×` vs. `4.0×` ODE while 5-seed means were `5.26×` vs. MLP and `7.58×` vs. ODE)** | **`DET_F_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `9f158dc04226dd772b66a29cb285cdb935dbea844cd285717efb49de7a864921`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `42baf7f0f0d33c7a48eafb057e6f445ee69d26ea16ff5c4be7b154123de2464c`
  - Artifacts: [phase-e-followup.json.gz](../reports/phase-e-followup.json.gz) and [phase-e-followup-runtime.json](../reports/phase-e-followup-runtime.json).
- **Computation:** **`6.77 s` wall** across `5` parallel single-thread CPU workers (**`12.33 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`309.90 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`651–655`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET_F`** | **PASS** | `bit_exact = True` on repeated `seed = 651` smoke replay |
| **`F-E2.1`** | **FAIL** | `event_driven_hybrid_core` (`80 B`): `0.0251` mean MAE (`0.0104–0.0433 <= 0.05` `5/5`), **`0.000` Zeno stall (`5/5`)** vs. **`1.000` naive (`5/5`)**, `5.26×` mean lower MAE than fixed-$\delta t$ MLP (`0.1320`) & `7.58×` lower than ODE (`0.1901`), beating both `5/5`; tripped single-seed ratio bar solely on `s652` (`0.0433` vs. `0.0945` MLP `2.18×` & `0.1628` ODE `3.76×`) |
| **`F-E2.2`** | **PASS** | **Perfect `5/5`:** **`1.000` `tight_known_safe_acc` at `0.0` probes (`5/5`)** vs. `0.000` collapsed, **`1.000` `uncertain_probeable_acc` at `2.0` probes (`5/5`)** vs. `0.620` random tap (`+0.380`) & `0.000` blind, **`0.000` hazard drops (`5/5`)** vs. `0.48` blind & `0.27` random tap |
| **`F-E2.3`** | **PASS** | **Perfect `5/5`:** **`0.00122` held-out MAE** (`0.00105–0.00149`), **`0.000` inert FA (`5/5`)** vs. `1.000` untyped, **`1.000` jig discovery F1 (`5/5`)**, **`1.000` sensorless alignment (`5/5`)** vs. `<= 0.12` open-loop & dense B1, **`64 B`/entity (`5/5`)** vs. `1,024 B` dense B1 |

### 4.2 Per-Seed Breakdown (`651–655`)

| Seed | `E2a MAE (hyb / mlp / ode)` | `E2a zeno (hyb / raw)` | `E2b tight / probe / rnd / drop` | `E2c MAE / inert / jig / align` |
|---:|---|---|---|---|
| `651` | `0.0280 / 0.1636 / 0.2164` (`5.8× / 7.7×`) | `0.00 / 1.00` | `1.00 / 1.00 / 0.55 / 0.00` | `0.00105 / 0.00 / 1.00 / 1.000` |
| `652` | `0.0433 / 0.0945 / 0.1628` (`2.2× / 3.8×`) | `0.00 / 1.00` | `1.00 / 1.00 / 0.65 / 0.00` | `0.00144 / 0.00 / 1.00 / 1.000` |
| `653` | `0.0104 / 0.1051 / 0.1802` (`10.1× / 17.4×`) | `0.00 / 1.00` | `1.00 / 1.00 / 0.60 / 0.00` | `0.00149 / 0.00 / 1.00 / 1.000` |
| `654` | `0.0207 / 0.1497 / 0.1767` (`7.2× / 8.6×`) | `0.00 / 1.00` | `1.00 / 1.00 / 0.60 / 0.00` | `0.00106 / 0.00 / 1.00 / 1.000` |
| `655` | `0.0230 / 0.1469 / 0.2143` (`6.4× / 9.3×`) | `0.00 / 1.00` | `1.00 / 1.00 / 0.70 / 0.00` | `0.00107 / 0.00 / 1.00 / 1.000` |

