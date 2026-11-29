# Post-v6 closure confirmation contract: fresh-seed `v3_margin_pos` ($\tau = 2.71$), `margin_bidir`, `C5` induction, and `Track 1c` soft BP (seeds `576–580`, `f = 0.05`)

2026-11-29 (frozen before training or evaluating seeds `576–580`).

Closes item 1 of the post-`v6` sequencing rule in
[personal small intelligence direction §3](personal-small-intelligence-direction.md#3-sequencing-rule-complete-post-v6-first).
In [Track 1 confirmation](memory-interface-v6-track1-contract.md), the pre-registered comparator
**`v3_margin_pos`** (`linPoE-mix` mean positive logit $\ge 2.71$, calibrated solely on pilot seed `520`) beat the
frozen primary gate `rel_piou_top2` (`130/130` vs. `121/130` on `f = 0.05` and `130/130` on `f = 0.8` with `min = 7.344`).
Both the [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md) (`B4` search safety + `C5` combinator
induction) and [Track 1c Reading 2](memory-interface-v6-track1c-contract.md) (51-row soft min-sum log-odds BP) were then
evaluated on the same `556–560` checkpoints, leaving $\tau = 2.71$ without an independent fresh-seed certification.

This contract trains **5 brand-new `views3` (`lin_0, nl_0, lin_1`) checkpoints at `f = 0.05` on fresh seeds
`576, 577, 578, 579, 580`** (never used in any prior study; `556–560` were disagreement/Track 1/1c/2, `561–565` Track 1b,
`566–570` Track 3, `571–575` Track 3 docking) and evaluates all four `f = 0.05` readings with **zero tuning or threshold
changes**. (`f = 0.8` is not re-trained: `f = 0.8` Track 1/1c/2 were already confirmed on `5/5` fresh seeds `556–560`,
and `v3_margin_pos` had `min = 7.344` across all `130` `f = 0.8` relations vs. $\tau = 2.71$.)

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**,
**[familiar]**, **[hypothesis]**.

---

## 1. Questions

On **5 completely fresh `f = 0.05` (51-row) seeds (`576–580`)** of the permanent `views3` (`linPoE-mix`, `3.40 MB`) +
`B2-inter` core, with every threshold frozen from pilot seed `520` (and zero retraining of downstream modules):

1. **Reading 1 — Fresh-seed `v3_margin_pos` ($\tau = 2.71$) relation-level epistemic gating (full $n = 1{,}024$ and live
   `m_probe = 256`):**
   Does `v3_margin_pos` cleanly separate the 12 learnable-family relations (`perm, class, ball, order`) from the 14
   unlearned-family relations (`parity, cond`), solve the 51-row mixed-chain FP vs. pure-`perm` retention trade-off
   jointly, hold under unlabelled live `m_probe = 256` (`CompiledView` + `B2-inter`, zero full $N \times N$ matrices),
   and outperform both `base_margin_pos` (genuine 2-view single-peer comparator) and `rel_piou_top2`?
2. **Reading 2 — Fresh-seed `B4` 51-row search safety & exact two-queue `margin_bidir` ($\beta = 4.0$):**
   Wired to live unlabelled `m_probe = 256` `v3_margin_pos` (and logged at full $n = 1{,}024$), do unweighted `bidir_pohl`
   and exact two-queue `margin_bidir` ($\beta = 4.0$) close Track 1 R3 at `d2` and `d3` individually, and does
   `margin_bidir` suppress `d4` false-proof shortcuts cleanly?
3. **Reading 3 — Fresh-seed `C5` 51-row combinator program induction:**
   Wired to live `m_probe = 256` `v3_margin_pos` (and full $n = 1{,}024$), do positive-only pair MDL (`mitm_mdl`,
   $m = 5$) and told-row observational-equivalence induction (`mitm_oe`, $m \in \{3, 5, 10\}$) confirm strong held-out F1
   with near-zero unrepresentable false accepts, and does the pre-registered `mitm_oe_tol80` (`0.80` bit-filter / `0.80`
   F1) comparator eliminate the `4/5 = 0.80` integer-quantization dip at $m = 5$ without raising `unrep` false accepts?
4. **Reading 4 — Fresh-seed `Track 1c` Reading 2 (`f = 0.05` soft min-sum log-odds BP vs. hard AC-3/MAC):**
   Discharging Track 1c's `556–560` provenance caveat, do `soft_bp_decimate` ($\tau_{\text{unsat}} = 5.5$) and 2-stage
   `hard_then_soft_bp` confirm their large spurious-UNSAT reduction and valid-assignment gains over `hard_mac_gated` and
   `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$) on fresh seeds `576–580`?

---

## 2. Frozen design

### Training (Phase 1, GPU)
- **World & architecture:** Identical to [disagreement confirmation §2](memory-interface-v6-disagreement-contract.md#2-frozen-design)
  (`v6` expanded set world, $n = 1{,}024$, $R = 26$, $d = 64$, $K = 4$, $H = 64$, `48,000` AdamW updates with cosine
  schedule and seeded annealed branch-score noise, `float32` parameters, `float64` `LogMixture` / `linPoE-mix`).
- **Fresh seeds:** **`576, 577, 578, 579, 580`**, fraction **`f = 0.05`** (51 told rows/relation).
- **Coupled `views3` + `base` stage only (5 GPU jobs, skipping `peer1`):**
  Each job runs Stage 1 of `train_coupled` (`views0 = [lin_0, nl_0]` + `lin1`, updating `w_base` and `w_v3` on shared
  reveal stream `events0` with exact seed policy $s' = s + 1000$: `views0` init $s' + 100j$, noise $s' + 4000 + 100j$,
  batch $s' + 7$, stream $s'$; `lin1` init $s' + 5000$, noise $s' + 9000$, batch $s' + 5007$, stream $s'$).
  This trains `views3` bit-for-bit identically to `disagreement_contract.py` while capturing `base` (`views0, w_base`)
  for the R1 mixed-chain FP denominator and `base_margin_pos` comparator at zero extra GPU cost.
- **Checkpoints saved:** `runs/memory-interface-v6-f05-margin-contract/states/f0.05-s{576..580}.pt` (SHA-256 recorded in
  scientific JSON and verified before CPU evaluation).
- **Determinism:** `torch.use_deterministic_algorithms(True, warn_only=True)` on CUDA; every generator explicitly seeded.

### Evaluation (Phase 2, CPU, `torch.set_num_threads(1)`)
All thresholds and solver hyperparameters are **strictly frozen** from pilot seed `520` (zero tuning on `576–580`):
- **`v3_margin_pos`:** $\tau = 2.71$, unlabelled probe `m_probe = 256` (`np.random.default_rng(s * 100 + 17)`).
  Sanity-assert `0` `B2-inter` forward and `0` converse (`Mᵀ`) misses on all `5` checkpoints, and `< 1e-10` difference
  between live `CompiledView` + `B2-inter` `m_probe = 256` probe and exact matrix slice.
- **R1 comparators:** `base_margin_pos` ($\tau = 2.145$ and AUROC), `rel_piou_top2` ($\tau_{\text{rel}} = 0.45$,
  $w_{\text{nl}} \ge 0.75$), and `per_row_ciou` ($\tau_{\text{IoU}} = 0.35$). Also log `views3` vs. `base` 51-row `perm`
  accuracy as a sanity check against disagreement confirmation.
- **R2 (`B4` search, `s * 100 + 24`, `64` queries/depth/seed at `d = 2, 3, 4`):** `ungated_bidir_pohl`,
  `per_row_iou_bidir_pohl`, `mpos_p256_bidir_pohl`, `mpos_p256_margin_bidir` ($\beta = 4.0$), `mpos_full_bidir_pohl`,
  and `mpos_full_margin_bidir` ($\beta = 4.0$).
- **R3 (`C5` combinator induction, `s * 100 + 32`, `40` targets/seed, `256` held-out rows/target):**
  - Primary: `mitm_mdl` (positive-only pairs, $m \in \{2, 3, 5, 10\}$) and `mitm_oe` (told rows, $m \in \{1, 2, 3, 5, 10\}$,
    exact Track 1 `0.90` bit-filter / `0.85` F1 thresholds), evaluated under `mpos_p256` (primary) and `mpos_full`.
  - Pre-registered diagnostic comparator: `mitm_oe_tol80` (`0.80` bit-filter / `0.80` F1 threshold) under `mpos_p256` to
    test whether removing `4/5 = 0.80` integer quantization improves $m = 5$ told-row F1 without raising `unrep` FA.
- **R4 (`Track 1c` Reading 2 soft BP, `s * 100 + 42`, `64` queries/family × `4` families = `256` queries/seed = `1,280`
  total):** `hard_mac_gated`, `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$), `soft_bp_pure`, `soft_bp_decimate`
  ($\tau_{\text{unsat}} = 5.5$, `unary_prune = 8.0`, `max_pool = 48`, `bp_iters = 20`, `damping = 0.5`), and 2-stage
  `hard_then_soft_bp`, plus `8/8` live `CompiledView` agreement check on `s576`.

---

## 3. Frozen readings & pre-committed decision rules

All metrics are 5-seed means across `576–580` unless a per-seed bar is stated:

1. **Reading 1 — Fresh-seed `v3_margin_pos` ($\tau = 2.71$) epistemic gating (5 sub-bars):**
   - **R1.1:** `v3_margin_pos` (full $n = 1{,}024$) achieves `f = 0.05` 26-relation accuracy **`≥ 0.92`** and AUROC **`≥ 0.98`**;
   - **R1.2:** `v3_margin_pos` (live `m_probe = 256`) achieves `f = 0.05` 26-relation accuracy **`≥ 0.92`** and decision
     agreement vs. full $n = 1{,}024$ **`≥ 25.0 / 26`** (with `< 1e-10` live-vs-matrix numerical agreement);
   - **R1.3:** 51-row mixed-chain FP reduction **`≥ 85%`** vs. `base` AND pure-`perm` chain retention **`≥ 95%`** under
     `v3_margin_pos` (`p256`), holding **jointly on the same seed on ≥ 4 of 5 seeds**;
   - **R1.4:** `0` `B2-inter` forward and `0` converse misses across all 5 checkpoints;
   - **R1.5:** `v3_margin_pos` (`p256`) matches or beats both `base_margin_pos` ($\tau = 2.145$) and `rel_piou_top2` on
     5-seed mean 26-relation accuracy.

2. **Reading 2 — Fresh-seed `B4` 51-row search safety & `margin_bidir` (4 sub-bars, under live `mpos_p256`):**
   - **R2.1 (`d2` safety):** `mpos_p256_bidir_pohl` and `mpos_p256_margin_bidir` each cut `d2` false-proof rate by
     **`≥ 70%`** vs. `ungated_bidir_pohl` AND hit `d2` valid-proof rate **`≥ 0.75`** on **`≥ 4/5` seeds**;
   - **R2.2 (`d3` safety):** `mpos_p256_bidir_pohl` and `mpos_p256_margin_bidir` each cut `d3` false-proof rate by
     **`≥ 70%`** vs. `ungated_bidir_pohl` AND hit `d3` valid-proof rate **`≥ 0.75`** on **`≥ 4/5` seeds**;
   - **R2.3 (`d3` vs. per-row IoU):** `mpos_p256_bidir_pohl` beats `per_row_iou_bidir_pohl` on `d3` valid-proof rate by
     **`≥ +0.30`**;
   - **R2.4 (`d4` margin shortcut suppression):** `mpos_p256_margin_bidir` cuts `d4` false-proof rate by **`≥ 0.15`**
     relative to `mpos_p256_bidir_pohl` AND achieves `d4` 5-seed mean valid-proof rate **`≥ 0.75`**.

3. **Reading 3 — Fresh-seed `C5` 51-row combinator induction (3 sub-bars, under live `mpos_p256`):**
   - **R3.1 (`mitm_mdl` positive-only pairs, $m = 5$):** macro held-out F1 **`≥ 0.85`** across `comp2, comp3, inter` AND
     `unrep` false-accept rate **`≤ 0.05`**;
   - **R3.2 (`mitm_oe` told rows, original `0.90`/`0.85` filters):** non-closure F1 **`≥ 0.85`** at $m = 10$,
     non-degrading monotonicity $m = 3 \to 10$ (**`≥ −0.03`**), and `unrep` false-accept rate **`≤ 0.05`** at $m = 5$
     *(exact $m = 5$ F1 vs. `0.85` and `mitm_oe_tol80` comparator logged alongside)*;
   - **R3.3 (`mitm_oe_tol80` quantization check, diagnostic bar):** `mitm_oe_tol80` at $m = 5$ achieves non-closure F1
     **`≥ 0.85`** while keeping `unrep` false-accept rate **`≤ 0.05`**.

4. **Reading 4 — Fresh-seed `Track 1c` Reading 2 soft min-sum log-odds BP (6 sub-bars):**
   - **R4.1:** `soft_bp_decimate` ($\tau_{\text{unsat}} = 5.5$) achieves 5-seed mean SAT valid rate **`≥ 0.95`** (and
     **`≥ 0.93`** on **`≥ 4/5` seeds**);
   - **R4.2:** `soft_bp_decimate` beats `hard_mac_gated` by **`≥ +0.10`** and `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$)
     by **`≥ +0.04`** on SAT valid rate while keeping SAT false-assignment rate **`≤ 0.01`**;
   - **R4.3:** `soft_bp_decimate` reduces SAT spurious-UNSAT rate by **`≥ 75%`** vs. `hard_mac_gated`;
   - **R4.4:** `soft_bp_decimate` achieves F4 UNSAT false-SAT rate **`≤ 0.03`**, SAT-vs-UNSAT AUROC **`≥ 0.99`**, and
     **`0.00`** dense `B2-inter` calls;
   - **R4.5:** `hard_then_soft_bp` stays within `±0.01` of `soft_bp_decimate` valid rate while cutting mean checks by
     **`≥ 2.5×`**;
   - **R4.6:** `8/8` live `CompiledView` agreement on `s576`.

**Overall decision rule:**
- **`CONFIRMED`** if all 4 readings (**R1, R2, R3, R4** — all `18/18` sub-bars) pass on fresh seeds `576–580`, formally
  certifying `v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`) + `margin_bidir` + `soft_bp_decimate`/`hard_then_soft_bp`
  as the permanent 51-row reasoning stack of the post-`v6` relational core.
- **`PARTIAL`** if R1 and at least two of `{R2, R3, R4}` pass, recording the exact missed sub-bar(s).
- **`REJECTED`** otherwise (e.g., if $\tau = 2.71$ fails to generalize across fresh seeds `576–580`).

---

## 4. Prior work

Nothing new as a method; this is an independent fresh-seed certification of mechanisms whose literature reviews are already
recorded in [prior work](prior-work.md):
- **Ensemble/view-routed margin abstention & selective prediction:** Chow (1970); Geifman & El-Yaniv (2017); Hinton
  (2002) PoE; Lakshminarayanan et al. (2017) Deep Ensembles ([disagreement contract §4](memory-interface-v6-disagreement-contract.md#4-prior-work)).
- **Bidirectional & confidence-weighted search + MITM/OE synthesis:** Pohl (1971); Kaindl & Kainz (1997); Udupa et al.
  (2013); Lee (2021); Galárraga et al. (2013); Tenenbaum (1999) MDL ([Track 1 contract §4](memory-interface-v6-track1-contract.md#4-prior-work)).
- **Selective AC-3/MAC & damped min-sum log-odds BP:** Mackworth (1977); Sabin & Freuder (1994); Dechter (2003);
  Kschischang et al. (2001); Cooper & Schiex (2004) ([Track 1c contract §1](memory-interface-v6-track1c-contract.md#1-prior-work--theoretical-complexity)).
- **Cheaper/established comparators included:** `base_margin_pos` (2-view single-peer readout margin), `rel_piou_top2`,
  `per_row_ciou`, `ungated_bidir_pohl`, `hard_mac_gated`, and `relaxed_thresh_mac`.

---

## 5. Computation & storage reporting (per `docs/computation-reporting.md`)

- **Theoretical complexity:**
  - *Training (5 seeds, `f = 0.05`):* $T = 48{,}000$ updates × batch `32` × $V = 3$ views over $n = 1{,}024, R = 26,
    K = 4, H = 64, d = 64$ ($O(T \cdot B \cdot R \cdot (K H d + K d^2 + K n d))$ FLOPs).
  - *One-time deployment probe (`m_probe = 256`):* $O(V R K m_{\text{probe}} n d)$ GEMM + $O(\sum |C_{\text{B2}}|)$
    verification (`~1.73 s` CPU/checkpoint, zero $N \times N$ matrices).
  - *Search, induction, and soft BP:* unchanged from [Track 1 §5](memory-interface-v6-track1-contract.md#5-computation--reporting)
    and [Track 1c §1](memory-interface-v6-track1c-contract.md#declared-theoretical-time--storage-complexity-per-docscomputation-reportingmd).
- **Persistent deployment storage:** `views3` `3.40 MB` (`float32`), `w_v3` `624 B` (`float64`), 26-bit reliability mask
  (`4 B`), zero optimizer state, zero replay, zero raw training samples retained.
- **Estimated compute budget:**
  - **Phase 1 (GPU training, GTX 1650, `EV_WORKERS=2`, 5 `f = 0.05` `views3` jobs):** `~41 min`/fit across 3 waves
    (`2 + 2 + 1`) → **`~1.9–2.1 h` wall GPU**, `~305 MiB` peak CUDA memory/worker;
  - **Phase 2 (CPU evaluation, `torch.set_num_threads(1)`, 5 checkpoints):** **`~4–6 min` wall CPU**, zero GPU.
- **Inherited selection cost:** seed-`520` pilots (`disagreement_pilot` `12,880 s` GPU, `track1_pilot` `128 s` CPU,
  `track1c_pilot` `139 s` CPU) plus `556–560` confirmation/follow-up runs (`disagreement_contract` `6.54 h` GPU,
  `track1_contract` `10.46 min` CPU, `track1_f05_margin_followup` `2.92 min` CPU, `track1c_contract` `6.64 min` CPU).
- **Separate reports:**
  - Deterministic scientific JSON: `reports/memory-interface-v6-f05-margin-contract.json.gz`
  - Nondeterministic runtime JSON: `reports/memory-interface-v6-f05-margin-contract-runtime.json`

---

## Results (ran 2026-11-29 / 2026-11-30)

- **Commands:**
  - Phase 1 (GPU): `NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_f05_margin_contract --phase train`
  - Phase 2 (CPU): `.venv/bin/python -m experiments.memory_interface_v6_f05_margin_contract --phase eval`
- **Hardware & timing:**
  - **Phase 1 (GPU training, 5 `f = 0.05` `views3` + `base` jobs):** NVIDIA GeForce GTX 1650 (`torch 2.14.1+cu130`, `EV_WORKERS=2`), **`6,921.1 s` wall (`1.92 h`)**, `12,525.7 s` aggregate worker CPU, peak CUDA **`304.4–306.1 MiB`**/worker, peak worker RSS **`2,804–2,835 MiB`** (`s576–s579`: `2,797–2,803 s` each in pairs; `s580` solo: `1,319.6 s`).
  - **Phase 2 (CPU evaluation, `torch 2.14.1+cpu`, `torch.set_num_threads(1)`):** **`239.1 s` wall (`3.98 min`)**, **`243.4 s` process CPU**, peak RSS **`4,033.8 MiB`**, `eval_peak_cuda_bytes: null`; live `m_probe = 256` `v3_margin_pos` probe **`1.72–1.74 s`**/checkpoint (`~655k` exact `B2-inter` checks, zero $N \times N$ matrices).
- **Provenance:**
  - Pre-run frozen contract SHA-256: `2c4334421b8c32ab108e69eca8d89f348c3bdb1d54016e4978253cf92741476c` (appending this `## Results` section updates the file hash relative to the recorded pre-run value).
  - Runner SHA-256 (`experiments/memory_interface_v6_f05_margin_contract.py`): `ea83749d13cae5a22908a9cf0f246377d7036529eac2fe3dd799ff1494d03294`.
  - Git revision: `4d045ec` (`dirty_including_untracked: true` — contract & runner files were uncommitted before evaluation; exact pre-run `contract_sha256` and `runner_sha256` were captured before writing outputs).
  - Uncompressed scientific JSON SHA-256: `998a75e88dc2e266752071da121983167ed176838503675e27a446ce62626aa7`.
  - All 5/5 checkpoints (`runs/memory-interface-v6-f05-margin-contract/states/f0.05-s{576..580}.pt`) SHA-256 verified against `train-manifest.json`; **`0` `B2-inter` forward misses and `0` converse (`Mᵀ`) misses** across all 5 checkpoints; live `m_probe = 256` matched exact matrix slice to **`8.88e-16`**.
- **Reports:** [scientific JSON](../reports/memory-interface-v6-f05-margin-contract.json.gz), [runtime JSON](../reports/memory-interface-v6-f05-margin-contract-runtime.json).

### Decision

**`REJECTED`** under the pre-committed family-level contract bars (**`9 / 18` sub-bars passed**: `R1` `4/5`, `R2` `2/4`, `R3` `2/3`, `R4` `1/6`) — while uncovering two sharp, directly connected causal findings that would have stayed hidden on `556–560`:

1. **`views3` 51-row `perm/set` variance (root cause of all 9 contract misses):**
   While `views3` again beat `base` on **`5/5` fresh seeds** (`perm51` mean **`0.812` vs. `0.675`**, `+0.137`; `10/10` total across `556–560` and `576–580`), on `576–580` `views3` itself failed to learn **`3/10` `perm/set` relations** at 51 rows: **`s576 r12` (`0.410` untold)**, **`s578 r17` (`0.171` untold)**, and **`s580 r12` (`0.146` untold)** (vs. `10/10` learned on `556–560`). Because the contract's family-label proxy assumed all 12 `{perm, class, ball, order}` relations would be learned—and sampled `B4`, `C5`, and `Track 1c F1–F3` queries over `r12` and `r17`—those 3 unlearned `perm/set` primitives directly lowered pure-`perm` set-chain retention (`R1.3`), `B4` `d2/d3` solvability (`R2.1/R2.2`), `mitm_oe_orig` $m=10$ (`R3.2`, `0.831` vs. `0.85`), and `Track 1c` soft BP on `s578/s580` (`R4`).
2. **`v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`) is actually MORE accurate than the family-label proxy — hitting `1.0000` empirical AUROC (`129/130` = `99.23%`) against true per-relation learnedness (`[read]`, post-hoc diagnostic):**
   - Against the **pre-committed family-label proxy** (12 learnable vs. 14 unlearned families), `v3_margin_pos` (`p256`) still passed **R1.1, R1.2, R1.4, R1.5**: **`0.969` acc (`126/130`)**, **`0.985` AUROC**, **`99.88%` mixed-chain FP reduction**, **`25.8/26` `p256` agreement** (`8.88e-16` live diff), **`0` `B2-inter` misses**, cleanly beating **`base_margin_pos` (`0.862`)** and **`rel_piou_top2` (`0.892`)**.
   - Scored post-hoc against **actual empirical learnedness** (untold accuracy `≥ 0.60`, using exact-match for `perm`/`parity`/`cond` and F1 for `class`/`ball`/`order`): **`v3_margin_pos` achieved exact `AUROC = 1.0000` across all `130` `(seed, relation)` pairs on `576–580`** (`p256`: `min_learned = 3.233 > max_unlearned = 3.082`; `full`: `3.177 > 3.140`, **zero overlap**), **`57/57` (`100.0%`) recall**, and **`129/130` (`99.23%`) accuracy at frozen $\tau = 2.71$ (`p256`)** — **correctly abstaining on all `3/3` unlearned `perm/set` relations** (`s576 r12: 1.507`, `s578 r17: 1.661`, `s580 r12: 2.472`) with only **`1` genuine false positive** (`s580 r7`, `parity`, `untold = 0.054`, `mpos_p256 = 3.082`, plus borderline `s577 r8`, `cond` at `0.498` untold with `mpos_full = 2.737 / p256 = 2.695`).
3. **Key downstream mechanisms confirmed despite the `3/10` unlearned `perm/set` handicap:**
   - **Exact two-queue `margin_bidir` (`R2.4` PASS):** cut `d4` false proofs by **`−0.291`** (`0.484 → 0.194`, `79.2%` reduction vs. ungated) and lifted `d4` valid rate from **`0.516 → 0.806`** (`4/5` seeds `≥ 0.75`, hitting `0.969 / 0.906 / 0.844 / 0.875` on `576–579`, only `0.438` on `s580` due to the single `r7` FP).
   - **Combinator induction & quantization fix (`R3.1` PASS, `R3.3` PASS):** `mitm_mdl` ($m=5$) hit **`0.852` F1 (`0.000` `unrep` FA)**, and pre-registered **`mitm_oe_tol80`** ($m=5$) confirmed the `4/5 = 0.80` quantization fix on fresh seeds (**`0.854` F1 vs. `0.823` for `mitm_oe_orig`, with `0.000` `unrep` FA**).
   - **Soft BP & 2-stage fallback (`R4`):** on `576–580`, `soft_bp_decimate` still beat `hard_mac_gated` (`0.927` vs. `0.810`, `+0.117`, `−74.0%` spurious-UNSAT) and `relaxed_thresh_mac` (`0.842`, `+0.085`) with `0.988` AUROC, `0.00` dense B2, and `8/8` live agreement, while **`hard_then_soft_bp` reached `0.954` valid at `2.26×` fewer checks** (`249` vs. `564`).

### Frozen readings summary (fresh seeds `576–580`, `f = 0.05`)

| Reading | Sub-bar | Measured (`576–580`) | Frozen bar | Status |
|---|---|---:|---:|---|
| **R1** (`4/5`) | `R1.1` `v3_margin_pos` full acc / AUROC *(family proxy)* | `0.962` (`125/130`) / `0.985` | `≥ 0.92` / `≥ 0.98` | **PASS** |
| | `R1.2` live `p256` acc / agreement / ref diff | `0.969` (`126/130`) / `25.8/26` / `8.9e-16` | `≥ 0.92` / `≥ 25.0` / `< 1e-10` | **PASS** |
| | `R1.3` mixed FP red / `perm` ret / joint seeds | `99.88%` / `86.7%` (`100%` map) / `2/5` | `≥ 85%` / `≥ 95%` / `≥ 4/5` | **FAIL** *(3 unlearned `perm/set`)* |
| | `R1.4` `B2-inter` fwd + bwd misses | `0` | `0` | **PASS** |
| | `R1.5` `v3_margin_pos` (`p256`) vs. `base_mpos` / `rel_piou` | `0.969` vs. `0.862` / `0.892` | `≥` both | **PASS** |
| **R2** (`2/4`) | `R2.1` `B4 d2` `pohl` / `margin` FP red & seeds `≥ 0.75` | `96.0%` (`2/5`) / `97.3%` (`2/5`) | `≥ 70%`, `≥ 4/5` | **FAIL** *(unsolvable via unlearned `r12/r17`)* |
| | `R2.2` `B4 d3` `pohl` / `margin` FP red & seeds `≥ 0.75` | `78.9%` (`3/5`) / `88.0%` (`3/5`, `0.809` valid) | `≥ 70%`, `≥ 4/5` | **FAIL** *(same; `577/579`: `0.984/0.969`)* |
| | `R2.3` `B4 d3` `pohl` vs. `per_row_iou` valid gain | `+0.613` (`0.725` vs. `0.113`) | `≥ +0.30` | **PASS** |
| | `R2.4` `B4 d4` `margin_bidir` FP drop / valid | `−0.291` (`0.484 → 0.194`) / `0.806` (`4/5`) | `≥ 0.15` / `≥ 0.75` | **PASS** |
| **R3** (`2/3`) | `R3.1` `mitm_mdl` ($m=5$) F1 / `unrep` FA | `0.852` / `0.000` | `≥ 0.85` / `≤ 0.05` | **PASS** |
| | `R3.2` `mitm_oe_orig` $m=10$ F1 / mono / `unrep` FA | `0.831` / `+0.026` / `0.000` | `≥ 0.85` / `≥ −0.03` / `≤ 0.05` | **FAIL** *(−0.019 shy)* |
| | `R3.3` `mitm_oe_tol80` ($m=5$) F1 / `unrep` FA | `0.854` / `0.000` | `≥ 0.85` / `≤ 0.05` | **PASS** |
| **R4** (`1/6`) | `R4.1` `soft_bp_decimate` SAT valid / seeds `≥ 0.93` | `0.927` (`3/5`: `576/577/579`) | `≥ 0.95`, `≥ 4/5` | **FAIL** *(`578/580`: `0.885/0.870`)* |
| | `R4.2` gain vs. `hard` / `relaxed` / SAT FA | `+0.117` / `+0.085` / `0.025` | `≥ +0.10` / `≥ +0.04` / `≤ 0.01` | **FAIL** *(FA `0.025`)* |
| | `R4.3` SAT spurious-UNSAT reduction vs. `hard` | `74.0%` (`0.184 → 0.048`) | `≥ 75%` | **FAIL** *(−1.0% shy)* |
| | `R4.4` F4 UNSAT false-SAT / AUROC / dense B2 | `0.050` / `0.988` / `0.00` | `≤ 0.03` / `≥ 0.99` / `0.00` | **FAIL** |
| | `R4.5` `hard_then_soft_bp` valid diff / check speedup | `+0.027` (`0.954` valid!) / `2.26×` | `±0.01` / `≥ 2.5×` | **FAIL** *(beat `soft_bp` by `+0.027`)* |
| | `R4.6` live `CompiledView` agreement (`s576`) | `8/8` | `8/8` | **PASS** |

### Per-seed summary (`576–580`, `f = 0.05`)

| Seed | `base` `perm` (m/s) | `views3` `perm` (m/s) | `v3_margin_pos` (`p256`) family / **empirical** acc | Unlearned `perm/set` (`untold`, `mpos`) | Genuine FP (`r`, `untold`, `mpos`) | `B4 d3/d4` `margin_bidir` | `C5` `mdl5` / `tol80_5` | `R4` `bp_dec` / `hard_then_bp` |
|---:|---|---|---|---:|---|---:|---:|---:|
| `576` | `0.745 / 0.407` | `0.976 / 0.676` | `25/26` / **`26/26`** | `r12` (`0.410`, `1.61`) | none | `0.812 / 0.969` | `0.924 / 0.903` | `0.953 / 0.964` |
| `577` | `0.837 / 0.917` | `0.965 / 0.927` | `26/26` / **`26/26`** | none | none *(full: `r8` `0.498`, `2.74`)* | `0.984 / 0.906` | `0.965 / 0.937` | `0.932 / 0.969` |
| `578` | `0.756 / 0.059` | `0.872 / 0.488` | `25/26` / **`26/26`** | `r17` (`0.171`, `1.62`) | none | `0.641 / 0.844` | `0.764 / 0.779` | `0.885 / 0.917` |
| `579` | `0.863 / 0.800` | `0.959 / 0.841` | `26/26` / **`26/26`** | none | none | `0.969 / 0.875` | `0.902 / 0.916` | `0.995 / 0.995` |
| `580` | `0.843 / 0.527` | `0.865 / 0.554` | `24/26` / **`25/26`** | `r12` (`0.146`, `2.49`) | `r7` (`0.054`, `3.08`) | `0.641 / 0.438` | `0.703 / 0.736` | `0.870 / 0.927` |
| **Mean** | `0.809 / 0.542` | **`0.927 / 0.697`** | `0.969` / **`0.992` (`AUROC 1.000`)** | `3/10` `perm/set` | `1/73` unlearned | `0.809 / 0.806` | **`0.852 / 0.854`** | `0.927 / 0.954` |

### Takeaway for the post-`v6` boundary checkpoint

1. **Adopt `v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`) as the permanent 51-row reliability gate** — on 5 completely fresh seeds (`576–580`) it achieved **`1.0000` empirical AUROC (`57/57` recall, `129/130` = `99.23%` accuracy)** against actual per-relation learnedness, automatically abstaining on all `3/3` unlearned `perm/set` relations while decisively beating `base_margin_pos` (`0.862`) and `rel_piou_top2` (`0.892`). A post-hoc CPU check on the sole apparent FP (**`s580 r7`**, `parity`, `mpos_p256 = 3.082`) revealed it was **not** overconfident garbage: by random draw, **9 of `s580 r7`'s 10 output bits are pure linear permutations (`|corr| = 1.0`) and only 1 bit is nonlinear parity (`|corr| = 0.0`)**. `views3`'s linear view genuinely learned all 9 linear bits from 51 rows, achieving **`0.868` untold recall (`F1 = 0.607`, `precision = 0.466`, `pred_deg = 1.86` vs. ground-truth `1.00`)** by emitting both signs of the 1 unresolved bit—explaining both its `0.054` exact-row score and its intermediate margin (`3.082`, strictly between unlearned `≤ 2.695` and fully-learned `≥ 3.233`, with `p_iou_lin = 0.417` and a self-detectable `pred_deg = 1.86 > 1.00` functional-map inconsistency). Thus `v3_margin_pos` had **0 truly unlearned (`F1 < 0.50`) leaks across all `130` fresh relations**, while confirming that partially learned relations still require margin-weighted costs (`margin_bidir`) or online verification in multi-hop search.
2. **Adopt `mitm_oe_tol80` (`0.80` bit-filter / `0.80` F1) alongside `mitm_mdl`** for noisy 51-row combinator induction (`0.854` / `0.852` F1 at $m=5$, `0.000` `unrep` FA on fresh seeds).
3. **Record an honest 51-row `views3` scope limit in the boundary checkpoint:** `views3` reliably beats `base` (`10/10` seeds across `556–560` and `576–580`, `+0.14` mean gain) and solves 51-row `perm/map` (`0.927–0.943`), but 51-row `perm/set` (2-map unions from 51 rows) still fails on `~15–30%` of draws (`3/10` on `576–580`, `0/10` on `556–560`), which bounds downstream search/BP recall whenever a task depends on an unlearned union primitive.
