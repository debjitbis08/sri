# Memory interface: 51-told-row memorisation (diagnostic plan)

2026-11-26. The user asked to "go after the 51-row memorisation next" after [v4](memory-interface-v4-results.md) and
[v5](memory-interface-v5-results.md). This is a diagnostic, not a frozen contract: one probe seed, arms read on the
untold rows. Any remedy it finds needs a contract on fresh seeds. Design choices are mine.

## What is known before any training

[v4](memory-interface-v4-results.md): with 51 told rows per relation at n = 1,024, both the heads and the snap fit
every told row and answer no untold row (0.000), under tuned settings. 51 rows carry about 16 times the information
that fixes a signed permutation of P = 10 features **[derived]**.

Post hoc reads on v4's saved fits (`experiments/memory_interface_v4_small_told_posthoc.py`,
`reports/memory-interface-v4-small-told-posthoc.json`, 3 seeds per told count, map relations, untold rows):

| told rows | heads untold | heads median answer rank (of 1,024) | features decodable from codes (sign acc.) | ridge map on codes, untold | ridge map on raw features, untold |
|---|---|---|---|---|---|
| 819 | 1.000 | 0 | 1.000 | 1.000 | 1.000 |
| 205 | 0.886 | 0 | 1.000 | **1.000** | 1.000 |
| 51 | 0.000 | 64–69 | 0.94–0.95 | **0.02–0.03** | **1.000** |

The ridge map is a linear least-squares map from source code to answer code fitted on the told rows, answered by
the nearest code (best of four ridge values; all similar). Answer ranks are not random at 51 rows (random median
about 512; top 100: 0.58), so the heads keep some structure. 16–21% of untold rows have a source or answer that
appears in no told row of any relation, but untold accuracy is about 0 with or without such entities.

**Readings [read].** (1) The 51 rows suffice for a linear reader on the features, so data is not the limit.
(2) The codes learned from 51 rows are no longer linear in the features. Codes from 205 rows are, and there a linear
map from 205 rows beats both trained readers (1.000 against heads 0.89, snap 0.43). (3) Smoke runs show the random
encoder at initialisation already gives feature-linear codes (decode 1.0, ridge map 1.0). So training on 51 rows
bends the encoder away from a structure it started with. The memorisation is at least partly in the encoder
**[hypothesis until the arms below]**.

## Arms

Heads only, probe seed 520, n = 1,024, the told-fraction f = 0.05 masks (51 told rows per relation, v3's 205 untold
rows), v4 heads settings (AdamW lr 3e-3, decay 0.1 on bilinear forms and relation codes, gain fixed at 1, 48,000
updates, batch 64, cosine) except each arm's change. Runner `experiments/memory_interface_small_told_diagnostic.py`.

| arm | change | question |
|---|---|---|
| `base` | none | does the probe seed reproduce v4's memorisation? |
| `rand-lin` | fixed random linear encoder (reference: fixed codes) | do the heads learn from 51 rows when the codes stay feature-linear? |
| `good-codes` | codes frozen from the stabilisation probe's selected heads (737 told rows of this seed; reference, a cross-read) | the same with codes learned from many rows |
| `lin` | trained linear encoder P → d | is removing the encoder's nonlinearity enough? |
| `enc-wd` | decay 0.1 on the encoder weights too | does decay on the encoder keep it simple? |
| `recon` | linear decoder d → P reconstructs every entity's features from its code (MSE, weight 1, all entities each update) | does the sense's own reconstruction pressure keep codes feature-linear? |

Read 12 times during training: told and untold map exact, untold set F1, feature decodability, the ridge map on the
codes (λ = 0.1), heads' median answer rank.

**Readings (fixed before the run).** Per arm at the end: `learns` if untold map exact ≥ 0.50, `memorises` if told
≥ 0.99 and untold ≤ 0.10, else `partial`. Then:

- `rand-lin` or `good-codes` learns, `base` memorises → **the encoder is the locus**; the learned arms say whether a
  learned encoder can avoid it.
- `rand-lin` and `good-codes` both memorise → **the heads' readout memorises too**; feature-linear codes are not
  enough.
- In every arm, whether untold accuracy peaks early (early stopping would help) and whether the ridge map on the codes
  tracks the heads' untold score.

**Expected [hypothesis].** `rand-lin`, `good-codes` and `lin` learn; `recon` partial or learns; `enc-wd` not predicted.

## Prior work

No new web search; shared notes on [training-fraction sweeps](prior-work.md#training-fraction-sweeps-for-rule-learning-2026-11-25)
and [optimiser settings](prior-work.md#optimiser-settings-for-small-relational-learners-2026-11-25) apply, and a new
note on [small-data memorisation in learned encoders](prior-work.md#memorisation-in-learned-encoders-at-small-data-2026-11-26).

- **Established methods.** `recon` is an auxiliary reconstruction loss (autoencoder regulariser; multi-task
  self-supervision) **[familiar]**. `rand-lin` is a random-features reference. `lin` restricts the hypothesis class.
- **Predicted.** A signed permutation is linear in the features, so a linear reader over feature-linear codes needs
  about P independent rows **[derived]**; the post hoc ridge map confirms it. Grokking work predicts memorisation below
  a critical training fraction and ties escape to weight norm (Power et al. 2022; Liu et al. 2022) **[familiar]**.
  Lazy-to-rich accounts predict that a network whose features move far from their (here feature-linear) initialisation
  can fit with less structured features (Chizat et al. 2019; Kumar et al. 2024) **[familiar]**.
- **Known failure modes.** One seed; arms read on untold rows; a linear encoder will not carry to the nonlinear rule
  families of v5 or to real senses, so `lin` is a locus test, not a remedy **[derived]**.
- **Cheaper alternatives.** The ridge map itself is the cheapest reader that works here; it is a reference, not part
  of the system (a closed-form fit outside the learned components).
- **Adds.** Locates the memorisation; nothing new as method.

## Scaling

Per update as v4: heads O(R · B · H · (d² + n · d)); `recon` adds O(n · d · P); `lin` replaces the encoder's
O(n · (P · 128 + 128 · d)) with O(n · P · d). The ridge read costs O(R · (m · d² + d³ + u · n · d)) for m told and u
untold rows. All at n = 1,024 only.

## Computation

Per arm reports `reports/memory-interface-small-told-diagnostic-<arm>.json` carry wall, CPU and GPU peak; summary in
`-summary.json`. Estimate: about 1,200 s per arm with three sharing the GPU, about 40 min wall. The post hoc reads
took under a minute. Smoke runs (200 updates each) are not counted as results.

## Review and threshold read (2026-11-26, after wave 1)

A reviewer proposed three compounding causes: encoder warping, readers memorising through spare code directions,
and the balanced loss putting the logit-0 threshold at posterior 1/n so that distractors spill above 0. A post hoc
read on v4's fits (`experiments/memory_interface_v4_threshold_posthoc.py`,
`reports/memory-interface-v4-threshold-posthoc.json`; untold map rows, seed ranges) tests the third:

| told rows | learner | top-1 | exact at 0 | predicted set size | false negatives per row | exact, best single threshold read on untold rows (oracle) |
|---|---|---|---|---|---|---|
| 51 | heads | 0.015–0.022 | 0.000–0.001 | 0.04–0.05 | 1.00 | 0.003–0.006 |
| 205 | heads | 1.000 | 0.86–0.91 | 0.87–0.92 | 0.08–0.13 | 0.89–0.93 |
| 205 | snap | 0.87–0.90 | 0.39–0.45 | 0.57–0.69 | 0.45–0.53 | 0.43–0.46 |
| 819 | heads | 1.000 | 1.000 | 1.00 | 0.00 | 1.000 |

**Readings [read].** At 205 rows the heads rank the answer first on every untold row. Their misses are empty answers:
the right answer is first but scored below 0. They are not distractors above 0, so the sign is opposite to the
reviewer's mechanism. A single global threshold recovers at most 0.03 even when chosen on the untold rows themselves.
A threshold chosen on told rows is degenerate (told rows are exact over a wide range, so the lowest such value is
taken) and lowers exact. At 51 rows (v4) the ranking itself fails (top-1 about 0.02), so thresholds are not the issue
there. The finished `rand-lin` and `good-codes` arms have median answer rank 0 with untold exact 0.21 and 0.12, so the
same under-threshold pattern may apply to them; their states were not saved, so this is unread. This repeats the
project's earlier finding that a fixed threshold fails on untold rows ([threshold calibration
v1](set-operators-threshold-calibration-v1-results.md)).

## Waves 1–2: results (2026-11-26)

Six arms, `reports/memory-interface-small-told-diagnostic-<arm>.json` and `-summary.json`. End of training (48,000
updates); peak in brackets where it differs.

| arm | reading | told map exact | untold map exact | ridge map on codes | features decodable | median answer rank |
|---|---|---|---|---|---|---|
| `base` | memorises | 1.000 | 0.001 (0.069 at 4k) | 0.72 → 0.03 | 0.95 | 1 → 63 |
| `enc-wd` | memorises | 1.000 | 0.000 (0.111 at 8k) | 0.95 → 0.05 | 0.92 | 0 → 30 |
| `recon` | memorises | 1.000 | 0.011 (0.154 at 4k) | 0.99 → 0.68 | 1.00 | 1 |
| `lin` | partial | 1.000 | 0.230 (0.233) | 1.00 | 1.00 | 0 |
| `rand-lin` | partial | 0.887 | 0.207 | 1.00 | 1.00 | 0 |
| `good-codes` | partial | 1.000 | 0.117 (0.140 at 8k) | 1.00 | 1.00 | 0 |

**Readings [read, one seed].**
- **Two failures, not one.** Learned nonlinear encoders (`base`, `enc-wd`) lose their feature-linear codes while
  fitting the told rows, and the answer rank degrades with them. Where the codes stay feature-linear (`lin`,
  `rand-lin`, `good-codes`) the answer is ranked first on most untold rows, but untold exact stops at 0.12–0.23. That
  is the readout's limit, as the reviewer predicted. Encoder fixes alone cannot pass it.
- **Encoder decay does not protect the encoder.** It delays the warping (ridge map 0.95 at 8k), then warps it as far.
- **Reconstruction keeps the features in the codes, but not the geometry.** Features stay linearly decodable from the
  codes (1.00), yet the ridge map from source code to answer code falls to 0.68. Reconstruction requires z to be a
  linear function of the code, not the code a linear function of z. Extra nonlinear directions are free.
- **Early stopping helps little.** The best untold point is 0.07–0.15 in the warping arms.

## Wave 3 (queued after waves 1–2)

Report prefix `memory-interface-small-told-diagnostic-w3-`, states saved, with new reads on untold map rows: top-1,
predicted set size, false negatives and false positives per row. `bil-` arms replace the heads' gated forms with pure
bilinear ones (the sigmoid and gate biases removed; the score is linear in each code, a single bilinear form per
relation). Decay as before on the forms and relation codes.

| arm | question |
|---|---|
| `rand-lin`, `good-codes` | reruns with the new reads: are their misses right answers below 0, as at 205 rows in v4? |
| `bil-rand-lin`, `bil-good-codes` | does a readout with no gates learn from 51 rows on feature-linear codes (the ridge map does)? |
| `bil-lin` | the same with a trained linear encoder (fully learned) |
| `bil-base` | with v4's nonlinear encoder: does a simpler readout also stop the encoder warping? |

Readings as for waves 1–2. **Expected [hypothesis]:** `bil-rand-lin`, `bil-good-codes` and `bil-lin` learn;
`bil-base` not predicted. A pure bilinear form cannot represent v5's parity and conditional families on
feature-linear codes [derived from v5's prior-work note], so a gate-free readout is a locus test, not a remedy.
