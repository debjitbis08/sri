# Phase B.2 Targeted Follow-Up Contract: `B3` CUSUM-UCB Cold-Start Lock-Out Fix (`seeds 606–610`)

**Status:** Frozen pre-run follow-up contract, 2026-11-30. **No runs executed on `606–610` at freeze time.**  
**Fresh seeds:** `606, 607, 608, 609, 610` (5 previously unused seeds, strictly disjoint from pilot `520`, Phase B.1 `596–600`, and Phase B.2 `601–605`).  
**Predecessor:** [Confirmation Contract Phase B.2](phase-b2-contract.md) (`B4 CONFIRMED 4/4`; `B3 REJECTED 3/4` solely on `B3.2` due to greedy cold-start CUSUM false-reset lock-out on `seed 604`, while beating `asymmetric_cliff_trust` on `5/5` seeds by `-0.7233`).  
**Targeted fix (calibrated strictly on dev `seed = 520`):** Raise Page CUSUM threshold `cusum_h: 1.9 → 2.3` (preventing 3-failure `80%`-noise bursts `3 × 0.65 = 1.95` from triggering false resets while keeping 3-failure `100% → 15%` staleness `3 × 0.83 = 2.49 > 2.3` triggering in 3 strikes) and add a light UCB optimism term `ucb_c = 0.03` per Liu, Lee & Shroff (2018) `CUSUM-UCB` ([prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30)).  
**Code:** [phase_b_core.py](../experiments/phase_b_core.py), [phase_b_pilot.py](../experiments/phase_b_pilot.py), [phase_b3_followup.py](../experiments/phase_b3_followup.py).

---

## 1. Pre-Committed Pass/Fail Bars (`seeds 606–610`, identical thresholds to `B3.1–B3.4`)

Requires global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 606` replay bit-for-bit).

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-B3.1`** | Cross-tool `MitmOE` discovery & specialist per-domain routing | `mitmoe_composite_discovered == True` (`5/5`); `contextual_beta_cusum` specialist `mean_cost ≤ 1.60` (`5/5`), beating `global_trust_only` by `≥ 0.30` (mean, `5/5`) and `always_slow_safe` (`4.00`) by `≥ 2.00` (`5/5`) |
| **`F-B3.2`** | Exact Bellman break-even on stationary `80%` noise vs. §8.1 1-strike cliff | `contextual_beta_cusum` achieves `noisy80_usage_frac ≥ 0.80` (mean) and `mean_cost ≤ 2.35` (mean), beating `asymmetric_cliff_trust` on `mean_cost` (mean margin `≥ 0.25`, `≥ 4/5` seeds win) and beating `always_slow_safe` (`4.00`) on `5/5` seeds |
| **`F-B3.3`** | Abrupt `100% → 15%` staleness detection (reversible regime) | `contextual_beta_cusum` achieves `post_shift_stale_frac ≤ 0.20` (mean) and `mean_cost ≤ 2.75` (mean), beating `stationary_beta_ucb` (mean cost margin `≥ 0.40`, `5/5`), `always_slow_safe` (`3.00`, `5/5`), and `sliding_window_ucb` on `post_shift_stale_frac` (mean, `≥ 4/5` seeds `≤`) |
| **`F-B3.4`** | Stakes-weighted spot-checks, zero-oracle `disputed` arbitration & clean stationary control | Clean control: `cusum_reversible` `spot_check_frac == 0.0` (`5/5`, vs. `blind_periodic_reversible ≥ 0.05` `5/5`), `cusum_high_stakes` `spot_check_frac ≤ 0.10` (`5/5`) and `cusum_resets == 0` (`5/5`). High-stakes staleness: `disputed_resolved ≥ 1` (`5/5`) and `contextual_beta_cusum` beats `stationary_beta_ucb` on `mean_cost` and `high_stakes_failures` (`≥ 4/5` seeds win, strict mean margin) |

---

## 2. Results (Executed 2026-11-30, Fresh Seeds `606–610`)

- **Verdict:** **`B3_VERDICT = CONFIRMED` (`4/4` bars PASS)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `8cb8a9b670604a4eadc53824fb9e41a786363a7397974b35c5365e60dc461ba3`
  - Scientific JSON SHA-256: `16d9c602da9dba334e088b3af17324a552a6e99bbedc8de35fc32afb223198fb`
  - Artifacts: [phase-b3-followup.json.gz](../reports/phase-b3-followup.json.gz) and [phase-b3-followup-runtime.json](../reports/phase-b3-followup-runtime.json).
- **Computation:** **`32.49 s` wall** across `5` parallel single-thread CPU workers (**`104.29 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`346.44 MiB`**.

### 2.1 Pre-Committed Bar Ledger (`606–610`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 606` replay |
| **`F-B3.1`** | **PASS** | `mitmoe_composite_discovered = True` (`5/5`); specialist mean **`1.3316`** (`max 1.3333`) vs. `global_trust_only = 2.0767` (`5/5`, `-0.7451`) and `always_slow_safe = 4.0000` (`5/5`) |
| **`F-B3.2`** | **PASS** | Zero cold-start lock-outs: **`noisy80_usage_frac = 0.9417` (`min 0.9333` across `5/5`!)**, mean cost **`2.2583`** (vs. `oracle = 2.0667`, `sliding_window = 2.4017`, **`asymmetric_cliff = 3.0966` — `-0.8383` win on `5/5` seeds!**, `always_slow_safe = 4.0000`) |
| **`F-B3.3`** | **PASS** | Reversible staleness: mean cost **`2.4967`**, `post_shift_stale = 0.0914`, beating `stationary_beta_ucb` (`3.1633`, `0.8571`, `5/5`), `always_slow_safe` (`3.0000`, `5/5`), `blind_periodic_spotcheck` (`2.6408`), and `sliding_window_ucb` (`2.6100`, `0.2171`, `5/5`) |
| **`F-B3.4`** | **PASS** | Clean control: `cusum_reversible` **`0.0000` spot-checks** (`5/5`, vs. `blind_periodic = 0.0833`), `cusum_high_stakes = 0.0450` (`≤ 0.10`, `0` false CUSUM resets `5/5`). High-stakes staleness: `disputed_resolved ≥ 1` (`5/5`), beating `stationary_beta_ucb` on cost (**`3.5108` vs. `4.0050`**, `5/5`) and failures (**`9.8` vs. `14.2`**, `5/5`) |

### 2.2 Per-Seed Breakdown (`606–610`)

| Seed | `spec (c / g)` | `n80 CUSUM-UCB (cost, use)` | `n80 cliff (cost, use)` | `stale rev (c / sw / stat)` | `stale rev post-stale (c / sw / stat)` | `hs fail (c / stat)` |
|---:|---|---|---|---|---|---|
| `606` | `1.325 / 2.183` | `2.367 (0.950)` | `3.083 (0.600)` | `2.483 / 2.617 / 3.200` | `0.086 / 0.200 / 0.900` | `9 / 14` |
| `607` | `1.333 / 2.042` | `2.208 (0.942)` | `3.333 (0.392)` | `2.500 / 2.567 / 3.233` | `0.114 / 0.257 / 0.943` | `11 / 14` |
| `608` | `1.333 / 2.050` | `2.133 (0.942)` | `3.158 (0.483)` | `2.500 / 2.617 / 3.150` | `0.086 / 0.214 / 0.957` | `10 / 15` |
| `609` | `1.333 / 2.133` | `2.150 (0.942)` | `2.833 (0.542)` | `2.500 / 2.617 / 3.233` | `0.086 / 0.214 / 0.829` | `10 / 15` |
| `610` | `1.333 / 1.975` | `2.433 (0.933)` | `3.075 (0.567)` | `2.500 / 2.633 / 3.000` | `0.086 / 0.200 / 0.657` | `9 / 13` |

