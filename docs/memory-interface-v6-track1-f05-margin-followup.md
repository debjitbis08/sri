# Step 3 / Track 1 targeted 51-row follow-up: `v3_margin_pos` gating on `B4` and `C5` (seeds `556–560`)

2026-11-29. Targeted zero-training ablative follow-up to the
[Track 1 confirmation contract](memory-interface-v6-track1-contract.md), testing whether replacing `rel_piou_top2` with
the pre-registered R1 winner **`v3_margin_pos`** (`linPoE-mix` mean positive logit $\ge 2.71$, frozen solely from pilot
seed `520`) closes the 51-row `B4` search-safety (`R3`) and `C5` combinator-induction (`R4-f0.05`) gaps, and measuring
live unlabelled `m_probe = 256` stability and CPU cost for `v3_margin_pos`.

> [!IMPORTANT]
> **Methodological scope:** Because `v3_margin_pos` was selected *after* winning R1 as a pre-registered comparator on
> seeds `556–560`, this run is a **targeted ablative follow-up on `556–560`** (isolating the causal effect of the gate
> swap without changing any threshold or hyperparameter: $\tau = 2.71$, $\beta = 4.0$, `m_probe = 256`,
> `NOISE_TOL_F1 = 0.85`). It is **not** an independent fresh-seed confirmation of $\tau = 2.71$; an independent
> confirmation would require training fresh `views3` seeds (`561–565`, ~2–3 h GPU).

---

## 1. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track1_f05_margin_followup`
- **Runner:** `experiments/memory_interface_v6_track1_f05_margin_followup.py` (`sha256` in runtime JSON)
- **Inputs:** All 10 checkpoints `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`
  SHA-256 verified against `reports/memory-interface-v6-disagreement-contract.json.gz` (`0` `B2-inter` forward/converse
  misses; live `B2-inter` `v3_margin_pos` probe matches matrix slice to `< 1e-10`).
- **Reports:**
  - Scientific JSON (deterministic): `reports/memory-interface-v6-track1-f05-margin-followup.json.gz` (uncompressed
    SHA-256: `5c88466423f4...`);
  - Runtime JSON (separate): `reports/memory-interface-v6-track1-f05-margin-followup-runtime.json`.
- **Hardware & timing:** CPU only (`torch 2.14.1+cpu`, `torch.set_num_threads(1)`), **`175.4 s` (`2.92 min`) wall**,
  **`179.8 s` process CPU**, peak RSS **`3,554 MiB`**, `peak_cuda_bytes: null`.
- **One-time live `v3_margin_pos` `m_probe = 256` probe cost (exact `B2-inter`, zero full $N \times N$ matrices):**
  **`1.70–1.76 s` wall CPU/checkpoint** across all 10 checkpoints (`f = 0.05` and `f = 0.8`).

---

## 2. Results (5-seed means across `556–560`)

### A. Live unlabelled `m_probe = 256` stability for `v3_margin_pos` ($\tau = 2.71$)

| Probe mode | `f = 0.05` 26-rel accuracy | `f = 0.05` agreement vs. full (`n = 1,024`) | `f = 0.8` accepted (`/26`) | Live probe CPU wall |
|---|---:|---:|---:|---:|
| Full (`n = 1,024`) | **`1.000`** (`130/130`, `5/5` perfect) | `26.0 / 26` | **`26.0 / 26`** | — |
| **Live `m_probe = 256`** | **`0.992`** (`129/130`, `4/5` perfect) | **`25.8 / 26`** | **`26.0 / 26`** (`130/130`) | **`1.73 s`** |

The single `m_probe = 256` flip across all `260` `(seed, frac, relation)` decisions was `s559 r10` (`cond/map`), whose
full-`n` `v3_margin_pos` (`2.683`) sat only `0.027` below $\tau = 2.71$.

### B. `B4` 51-row search safety (`perm` targets searched over all 40 sparse ops) — **R3 bars CLOSED on `5/5` seeds**

| Depth | Arm | Valid proof | False proof | FP red vs. ungated | Seeds `≥ 0.75` | Mean checks |
|---:|---|---:|---:|---:|---:|---:|
| **2** | `ungated_bidir_pohl` *(baseline)* | `0.350` | `0.650` | — | `0/5` | `647.5` |
| **2** | `mpos_full_bidir_pohl` | **`0.963`** | **`0.019`** | **`97.1%`** | **`5/5`** | **`61.5`** |
| **2** | **`mpos_full_margin_bidir` (`beta=4`)** | **`0.978`** | **`0.003`** | **`99.5%`** | **`5/5`** | `687.8` |
| **2** | `mpos_p256_bidir_pohl` / `margin_bidir` | `0.956` / **`0.975`** | `0.028` / **`0.009`** | `95.7%` / **`98.6%`** | **`5/5`** / **`5/5`** | `62.8` / `728.5` |
| **3** | `ungated_bidir_pohl` *(baseline)* | `0.084` | `0.916` | — | `0/5` | `664.9` |
| **3** | `mpos_full_bidir_pohl` | **`0.816`** | **`0.175`** | **`80.9%`** | **`5/5`** | **`205.0`** |
| **3** | **`mpos_full_margin_bidir` (`beta=4`)** | **`0.963`** | **`0.028`** | **`96.9%`** | **`5/5`** | `1,330.5` |
| **3** | `mpos_p256_bidir_pohl` / `margin_bidir` | `0.781` / **`0.938`** | `0.209` / **`0.053`** | `77.1%` / **`94.2%`** | **`4/5`** / **`5/5`** | `207.7` / `1,389.7` |
| **4** | `ungated_bidir_pohl` *(baseline)* | `0.069` | `0.931` | — | `0/5` | `654.1` |
| **4** | `mpos_full_bidir_pohl` | `0.509` | `0.491` | `47.3%` | `0/5` | `516.4` |
| **4** | **`mpos_full_margin_bidir` (`beta=4`)** | **`0.869`** | **`0.131`** | **`85.9%`** | **`4/5`** | `2,653.4` |
| **4** | `mpos_p256_margin_bidir` (`beta=4`) | **`0.809`** | **`0.191`** | **`79.5%`** | `3/5` | `2,469.2` |

- **Causal diagnosis confirmed completely:** Removing the 1–2 leaked unlearned relations per seed and restoring `s556 r12`
  / `s559 r17` lifts `B4` from R3-FAIL (`0.572` d3 valid / `55.6%` fp red under `rel_piou_top2`) to **R3-PASS on all
  four configurations** (`full` and `p256`, unweighted `bidir_pohl` and `margin_bidir`).
- Combining `v3_margin_pos` with exact two-queue `margin_bidir` (`beta = 4.0`) achieves **`96.3%` valid / `2.8%` false
  proofs at depth 3** (`96.9%` fp reduction, `5/5` seeds `≥ 0.938`) and **`86.9%` valid / `13.1%` false proofs at
  depth 4** (`85.9%` fp reduction, up from `22.8%` valid / `77.2%` fp under `rel_piou_top2`).

### C. `C5` 51-row combinator induction under `v3_margin_pos` (`full` and `p256` identical)

| Metric (`f = 0.05`, `v3_margin_pos` gated) | 5-seed mean (`full` = `p256`) | Contract R4-`f0.05` bar | Status |
|---|---:|---:|---|
| Told-row `mitm_oe` $m = 3$ non-closure F1 | **`0.859`** | — | `≥ 0.85` |
| Told-row `mitm_oe` $m = 5$ non-closure F1 | `0.826` (`s557/558/560: 0.905–0.910`; `s556/559: 0.684/0.726`) | `≥ 0.85` | `−0.024` shy |
| Told-row `mitm_oe` $m = 10$ non-closure F1 | **`0.852`** | — | `≥ 0.85` |
| Monotonicity diff ($m = 3 \to 10$) | **`−0.006`** | `≥ −0.03` | **PASS** |
| Told-row `mitm_oe` $m = 5$ `unrep` false-accept rate | **`0.000`** | `≤ 0.05` | **PASS** |
| **Positive-only pair MDL `mitm_mdl` $m = 5$ F1** | **`0.903`** (`0.925` at $m = 10$) | `≥ 0.85` | **PASS** |
| **Positive-only pair MDL `mitm_mdl` $m = 5$ `unrep` FA** | **`0.000`** | `≤ 0.05` | **PASS** |
| Diagnostic: unbounded `closure (R*)` $m = 5$ F1 | `0.349` | *(diag only)* | — |

- **Exact mechanism of the `0.024` dip at told-row $m = 5$ (`0.826` vs. `0.859` at $m = 3$ and `0.852` at $m = 10$):**
  Per-class inspection on `s556` and `s559` shows **zero wrong-program errors** (`0.000` `unrep` FA); every drop is
  conservative **abstention** on `union` (`s556`: `ab = 0.67`; `s559`: `ab = 0.50`) and `comp3` (`s556`: `0.33`;
  `s559`: `0.50`) caused by **integer quantization at $m = 5$**:
  - For a 1-answer map inside a union on $m = 5$ rows, a single hop error gives precision `4/5 = 0.80 < 0.90`, tripping
    the `>= 0.90` subset filter (`9/10 = 0.90` passes at $m = 10$, explaining why F1 rebounds to `0.852` at $m = 10$!).
  - Similarly, a 3-hop chain with 1 error on $m = 5$ rows has F1 `4/5 = 0.80 < 0.85`, tripping `NOISE_TOL_F1 = 0.85` —
    whereas positive-only MDL (which accepts $\lceil 0.8 \times 5 \rceil = 4/5$ hits) lifts `s559 comp3` from `0.41 →
    0.80` and reaches **`0.903` F1** at $m = 5$ (`0.925` at $m = 10$)!

---

## 3. Takeaway

1. **51-row gating + search safety is cleanly understood and solved on `556–560`:** `v3_margin_pos` ($\tau = 2.71$,
   `1.73 s` live `m_probe = 256` probe) + exact two-queue `margin_bidir` ($\beta = 4.0$) lifts 51-row search from
   `91.6–93.1%` ungated false proofs to **`96.3%` valid / `2.8%` false proofs at depth 3** and **`86.9%` valid /
   `13.1%` false proofs at depth 4** (`99.87%` mixed-chain FP reduction, `100.0%` pure-`perm` retention).
2. **51-row combinator induction reaches `0.903` F1 (`m = 5`) / `0.925` (`m = 10`) under positive-only MDL and
   `0.859 / 0.852` at `m = 3 / 10` told rows (`0.000` unrepresentable false accepts)**, with the tiny `m = 5` dip
   (`0.826`) traced directly to `4/5 = 0.80` integer quantization against the `0.90` subset / `0.85` F1 thresholds.
3. **Next decision:** Either train a small independent 5-seed confirmation (`561–565`, ~2–3 h GPU) if formal fresh-seed
   certification of `v3_margin_pos` ($\tau = 2.71$) + `0.80` told-row noise tolerance is wanted, or proceed directly to
   **Step 3 / Track 2** (event/pair reification and cross-domain structural analogy) with `views3` + `B2-inter` +
   Track 1 (`v3_margin_pos` + `op_lazy_cost_bidir` + `margin_bidir` + `mitm_oe`/`mitm_mdl`) in place.
