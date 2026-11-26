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

## Wave 3: results (2026-11-26)

`reports/memory-interface-small-told-diagnostic-w3-<arm>.json`, `-w3-summary.json`; states in
`runs/memory-interface-small-told-diagnostic-w3/states/`. End of training; untold map rows unless stated.

| arm | told map exact | untold map exact | top-1 | predicted set size | false positives per row | false negatives per row | untold set F1 | ridge map on codes |
|---|---|---|---|---|---|---|---|---|
| `rand-lin` (gated, rerun) | 0.887 | 0.207 | 0.61 | 1.33 | 0.79 | 0.46 | 0.18 | 1.00 |
| `good-codes` (gated, rerun) | 1.000 | 0.117 | 0.78 | 0.12 | 0.00 | 0.88 | 0.24 | 1.00 |
| `bil-rand-lin` | 0.000 | 0.000 | 1.00 | 16.0 | 15.0 | 0.00 | 0.03 | 1.00 |
| `bil-good-codes` | 0.051 | 0.173 (0.263 at 8–24k) | 0.80 | 2.2 | 1.5 | 0.27 | 0.29 | 1.00 |
| **`bil-lin`** | **0.998** | **0.969** | **1.00** | 1.07 | 0.07 | 0.00 | 0.04 | 1.00 |
| `bil-base` | 1.000 | 0.011 | 0.09 | 0.26 | 0.21 | 0.95 | 0.07 | 0.40 |

The reruns repeat waves 1–2 to three decimals.

**Readings [read, one seed].**
- **A fully learned system learns the maps from 51 rows: a trained linear encoder with a pure bilinear readout**
  (`bil-lin`, 0.969 untold, told 0.998). Told and untold rise together over training (0.05 / 0.17 at 8k, 0.88 / 0.85 at
  32k), so it does not memorise first. It cannot represent sets, which are unions of two maps: set F1 0.04 **[derived:
  one bilinear form scores the union's two answers no higher than other entities]**.
- **The gates are one locus.** On the same kind of codes the gated heads stop at 0.21–0.23 (`lin`, `rand-lin`).
  Median rank 0 overstated their ranking: top-1 is 0.61 (`rand-lin`) and 0.78 (`good-codes`). The gated heads therefore
  also misrank. They fail on both sides of the threshold (`rand-lin`) or mainly by empty answers (`good-codes`, 0.88
  false negatives per row).
- **The nonlinear encoder is the other, and it warps under either readout.** `bil-base` memorises like `base`
  (ridge map 1.00 at init → 0.40, top-1 0.09). Simplifying the readout does not protect the encoder.
- **Fixed codes do not suit the bilinear readout.** On a fixed random linear encoder the bilinear readout ranks every
  answer first (top-1 1.00) but never separates it by a threshold (16 answers per row, told 0.000). On `good-codes`
  it neither fits nor holds. A trained linear encoder can shape the codes so that one bias separates the answer; fixed
  codes cannot. One untested account: unit-normalising a non-orthogonal linear map spreads score scales across
  sources, so no single bias fits (the reviewer's isometry point) **[hypothesis]**.

## Wave 4 (queued after wave 3)

Report prefix `-w4-`. The question is now whether the readout can keep the gates that sets and v5's rules need without
losing `bil-lin`'s learning, and whether a nonlinear encoder can be kept from warping.

| arm | encoder | readout | question |
|---|---|---|---|
| `lin-hbwd` | linear | gated; decay 0.1 also on gate biases | do undecayed gate biases allow sharp pair gates? |
| `lin-wd0.5` | linear | gated; decay 0.5 on forms, codes, biases | does strong decay make the gates simple? |
| `lin-h16` | linear | gated, H = 16 | fewer forms |
| `mix-lin` | linear | gated (decay 0.5, biases too) + one bilinear form per relation (decay 0.1) | does a cheap linear path plus an expensive gated path learn maps and sets? |
| `bil-recon16` | v4 nonlinear, d = 16, reconstruction loss | bilinear | does closing the code's free dimensions stop the warping? |
| `mix-recon16` | v4 nonlinear, d = 16, reconstruction loss | mix | the combined candidate |

**Expected [hypothesis]:** `mix-lin` learns maps (≥ 0.5) and improves sets over `bil-lin`; the three gated `lin` arms
partial; `bil-recon16` not predicted (16 dimensions still leave 6 beyond the features). The calibrated-loss arms
proposed in review are deferred: with `bil-lin` at 0.07 false positives per row there is little threshold error left
on the readout that learns.

## Wave 4: results (2026-11-26)

`reports/memory-interface-small-told-diagnostic-w4-<arm>.json`, `-w4-summary.json`. End of training (48,000 updates).

| arm | told map exact | untold map exact | top-1 | false positives / negatives per row | told set F1 | untold set F1 | ridge map on codes |
|---|---|---|---|---|---|---|---|
| `lin-hbwd` | 0.998 | 0.223 | 0.61 | 0.51 / 0.54 | 0.995 | 0.184 | 1.00 |
| `lin-wd0.5` | 0.000 | 0.057 | 0.91 | 5.05 / 0.06 | 0.088 | 0.076 | 1.00 |
| `lin-h16` | 0.000 | 0.002 | 0.22 | 15.1 / 0.28 | 0.067 | 0.046 | 1.00 |
| `mix-lin` | 0.714 | **0.637** | **1.00** | 0.90 / 0.00 | 0.135 | 0.104 | 1.00 |
| `bil-recon16` | 0.637 | 0.365 | 0.93 | 1.21 / 0.21 | 0.40 | 0.091 | **0.99** |
| `mix-recon16` | 0.000 | 0.086 | 0.80 | 4.13 / 0.11 | 0.143 | 0.074 | 0.90 |
| (wave 3) `bil-lin` | 0.998 | 0.969 | 1.00 | 0.07 / 0.00 | — | 0.04 | 1.00 |
| (wave 3) `bil-base` | 1.000 | 0.011 | 0.09 | 0.21 / 0.95 | — | 0.07 | 0.40 |

**Readings [read, one seed].**
- **Regularising the gates does not make them learn.** Decay on the gate biases changes nothing (`lin-hbwd` 0.22, as
  `lin`). Strong decay or fewer forms stop the gated heads fitting at all (told 0.000). The gated readout fits told
  sets (0.995) and misranks untold maps: it memorises through the gates on linear codes too.
- **The mixed readout ranks every untold map answer first but returns extra answers** (top-1 1.00, false negatives
  0.00, false positives 0.90 per row; told exact only 0.71). Untold exact is flat over the last 8k updates (0.634,
  0.639, 0.637), as the cosine schedule ends; whether more updates would raise it is untested. Its gated part, at
  decay 0.5, fits sets no better than the bilinear form alone (told set F1 0.135). The post hoc read below finds the
  shortfall is mostly the threshold.
- **Small codes with reconstruction preserve the map structure.** With a nonlinear encoder, d = 16 and the
  reconstruction loss, the ridge map from source to answer code still answers 0.99 of untold rows (`bil-base` 0.40,
  `recon` at d = 64 0.68). A ridge map near 1 shows the map structure survives; it does not show the codes are linear
  in the features. The bilinear readout reaches only 0.365 untold with told 0.64 (flat to falling over the last 8k
  updates: 0.370 → 0.365 untold, 0.654 → 0.637 told). The arm changes the dimension and adds reconstruction at once, so
  the free-dimension account of `recon`'s failure is consistent with it but not isolated: that needs `bil-recon64`
  (reconstruction, d = 64) and `bil-base16` (d = 16, no reconstruction). Adding the decayed gated path
  (`mix-recon16`) loses the structure (0.90) and does not fit.
- **No arm learns sets from 51 rows.** The best untold set F1 is 0.18–0.29 (`lin-hbwd`, `bil-good-codes` peak).
- The wave 3 deferral of calibrated-loss arms rested on `bil-lin`'s small threshold error; `mix-lin` shows the
  threshold can be the main error in another readout.

## Post hoc: thresholds and readout paths (2026-11-26, after review)

Asked in review: why `mix-lin` returns extra answers when it ranks every answer first. Runner
`experiments/memory_interface_small_told_threshold_posthoc.py`, report
`reports/memory-interface-small-told-threshold-posthoc.json` (timing in `-runtime.json`). Saved states, no training.
Thresholds: one global τ, or one per relation, chosen on told rows (maximising told exact; midpoint of the maximising
range), read on untold rows; the same chosen on untold rows is an oracle, a diagnostic only. Paths of `mix-lin`:
`bilinear` = the per-relation bilinear form plus the shared relation bias; `gated` = the gated forms plus the same
bias; `sum` = the trained readout. Untold map rows unless stated.

| arm / path | answer above every distractor | exact at 0 | exact, global τ from told | exact, per-relation τ from told | oracle global / per relation | untold set F1 at 0 / per-relation τ |
|---|---|---|---|---|---|---|
| `mix-lin` sum | **1.000** | 0.637 | **0.916** | **0.934** | 0.978 / 0.984 | 0.104 / 0.244 |
| `mix-lin` bilinear path only | 1.000 | 0.000 | 0.749 | 0.795 | 0.761 / 0.817 | 0.008 / 0.008 |
| `mix-lin` gated path only | 0.061 | 0.000 | 0.007 | 0.006 | 0.007 / 0.014 | 0.000 / 0.102 |
| `bil-lin` | 1.000 | 0.969 | 0.989 | 0.990 | 0.999 / 1.000 | 0.041 / 0.044 |
| `bil-recon16` | 0.926 | 0.365 | 0.350 | 0.376 | 0.427 / 0.455 | 0.091 / 0.113 |

**Readings [read, one seed].**
- **`mix-lin`'s map failure is a threshold failure, recoverable from told rows.** The answer is above every distractor
  on every untold row, and a single threshold chosen on told rows gives 0.916 (per relation 0.934). The trained bias
  sits too low because told rows are not fitted at 0 (told exact 0.71). No single threshold is exact on every row
  (oracle 0.978): score scales differ across sources.
- **The ranking is in the bilinear path; the gated path shifts scores.** The bilinear path alone ranks every answer
  first, but at 0 it accepts about 480 entities per row, so the gated path supplies most of the offset. With a
  told-chosen threshold the sum beats the bilinear path alone (0.92 against 0.75), so the gated path also improves
  separability; on its own it ranks 6% of answers first. It does not disrupt the map scores, and it carries no useful
  set prediction (untold set answers above every distractor 0.15 for the sum, 0.01 gated alone).
- **`bil-recon16` is not a threshold problem.** Thresholds do not help (0.35–0.38; oracle 0.43–0.46) and 7% of answers
  are misranked: it fails in ranking and fit.
- **Sets fail in ranking in every arm**, not in the threshold: the weakest answer is above every distractor on 0.5–15%
  of untold set rows.

## Where the 51-row memorisation sits (after four waves)

1. **The encoder warps.** A learned nonlinear encoder bends its feature-linear initial codes to fit about two told
   rows per entity, under every readout. Weight decay cannot stop it (normalised codes are scale-invariant).
   Reconstruction at d = 64 leaves 54 free dimensions. Reconstruction at d = 16 preserves the map structure (ridge
   0.99), but that arm changes two things at once and its readout fits poorly (0.365).
2. **The gated readout memorises even on linear codes.** It fits told rows with the gates and misranks untold ones
   (top-1 0.61). The pure bilinear readout does not (0.969 with a trained linear encoder), and needs a trained encoder
   to separate answers by a single bias. Adding a decayed gated path (`mix-lin`) keeps the ranking exact and loses
   the threshold (0.637 at 0, 0.92–0.93 at a told-chosen threshold).
3. **Sets need a nonlinearity that 51 rows do not yet teach.** The bilinear readout cannot represent a union of two
   maps; the gated part that could memorises or, under strong decay, does not fit.

## Computation

Timing is in separate files: `reports/memory-interface-small-told-diagnostic[-w3|-w4]-<arm>-runtime.json` (moved out of
the arm reports after review, values unchanged) and `-threshold-posthoc-runtime.json`; the v4 post hoc reads did not
record timing.

| phase | fits or reads | summed arm wall (s) | summed CPU (s) | GPU peak per arm |
|---|---|---|---|---|
| waves 1–2 | 6 fits × 48,000 updates | 7,221 | 7,220 | 265 MB |
| wave 3 | 6 fits | 5,561 | 5,560 | 265 MB |
| wave 4 | 6 fits | 6,209 | 6,209 | 267 MB |
| threshold post hoc | 3 states, 20 relations, 1,201 thresholds | 23 | — | — |
| smoke runs | 12 × 200 updates | about 70 (not recorded per run) | — | — |

Three arms shared one GTX 1650 at a time (about 40 min wall per wave). Every arm is a diagnostic read on the untold
rows, so all 18 fits are selection cost for any remedy carried to a contract.

**Storage (float32, per arm).** Parameters: gated forms H · d² (64 · 64² = 262,144), relation codes R · (2H + 1) =
2,580, encoder P · 128 + 128 · d + biases (9,664 at d = 64), linear encoder P · d (640), mixed readout's forms R · d²
(81,920 at d = 64, 5,120 at d = 16). Saved states 0.14–1.47 MB (they include the fixed features z, 1,024 · 10, and
unused encoder weights in the linear arms). AdamW keeps two moments per trained parameter (2× parameter bytes).
Training workspace is dominated by the logits for all relations over a batch against all entities, R · B · n
(20 · 64 · 1,024 floats, about 5 MB), and by the gate activations H · B · n per direction (64 · 64 · 1,024 floats,
about 17 MB each, several kept for the backward pass); measured peak 265 MB per arm. No raw samples are stored beyond the
told masks.

**Time per update (heads).** Gated forms O(B · H · d² + R · B · H · n · d) for the H forms against all n entities
(a 64 × 64 × 1,024 × 64 contraction per direction); the pure bilinear readout has the same contractions without the
sigmoid; the mixed readout adds O(R · B · d² + R · B · n · d). Reconstruction adds O(n · d · P) per update.

## Wave 5: K-branch disjunctive readout (plan, 2026-11-26)

The user approved this arm after the post hoc read ("yes, run the K-branch readout"). Proposed in review. It
targets the failure left after wave 4: set answers are misranked under every readout. A single bilinear form over a
union T₁ ∪ T₂ gives the same top score to all 2^k entities on the sub-cube spanned by T₁(i) and T₂(i), where k is the
number of features on which the two answers differ **[derived, review]**.

**Readout.** Each relation r has K branches over the shared forms B_h: s_rk(i, j) = E_jᵀ M_rk E_i + b_rk with
M_rk = Σ_h (cf_rkh B_h + cb_rkh B_hᵀ), combined by τ · logsumexp_k(s_rk / τ), a soft OR in logit space. There are no
gates and no negative weights between branches, so the readout cannot subtract one branch from another to carve
pockets around told rows. On a map, spare branches can switch off through their biases. Decay 0.1 on B and the branch
codes, none on branch biases; otherwise v4 settings, linear trained encoder (as `bil-lin`), probe seed 520, 51 told
rows per relation, 48,000 updates.

| arm | K | τ |
|---|---|---|
| `kb2-lin` | 2 | 1 |
| `kb4-lin` | 4 | 1 |
| `kb2-lin-t0.25` | 2 | 0.25 (closer to a hard maximum) |

Reads as wave 3 during training, then the threshold post hoc (`EV_WAVE=5`) on the saved states:
`reports/memory-interface-small-told-threshold-posthoc-w5.json`.

**Readings (fixed before the run).** Per arm at the end: maps `learn` if untold map exact ≥ 0.50 (reference
`bil-lin` 0.969). **`sets learn`** if untold set F1 ≥ 0.50 (best so far 0.18 at the end, `lin-hbwd`; 0.29 at a peak,
`bil-good-codes`). **`sets ranked`** if the weakest set answer is above every distractor on ≥ 0.50 of untold set rows
(best so far 0.15, `mix-lin`). Whether a threshold chosen on told rows changes the exact score is reported for
both kinds.

**Expected [hypothesis].** Maps stay near `bil-lin` in all three arms. Sets ranked and learned with K = 2 (two maps
per set), less clearly with K = 4 (spare branches must switch off). τ = 0.25 changes little.

**Prior work.** A soft maximum over linear scorers is a mixture-of-experts / max-of-linear model (maxout, Goodfellow
et al. 2013; noisy-OR in Bayesian networks) **[familiar]**. A union of K linear maps is exactly representable with K
branches **[derived]**. Known failure modes: branch collapse, where both branches learn the same map
(symmetry broken only by initialisation), and dead branches **[familiar]**. On v5's rule families, K branches over
codes with a constant term could express the conditional rules through a source-only term in each branch, but not
parity **[derived, review; untested]**.

**Scaling.** Per update O(R · K · H · d² + R · K · B · n · d): K times the bilinear readout's cost. Storage adds
R · K · (2H + 1) branch parameters (5,160 at K = 2). Smoke timing: about 3 s per 200 updates alone on the GPU (including setup), close to the bilinear
arms; estimate about 20–25 min wall for the three arms together.

## Wave 5: results (2026-11-26)

`reports/memory-interface-small-told-diagnostic-w5-<arm>.json` (timing in `-runtime.json`), threshold read
`reports/memory-interface-small-told-threshold-posthoc-w5.json`. End of training; told and untold rows per relation
as before (51 told).

| arm | told map exact | untold map exact | told set F1 | untold set F1 | untold set exact | set rows ranked (weakest answer above every distractor) | median untold margin, maps / sets |
|---|---|---|---|---|---|---|---|
| **`kb2-lin`** | 1.000 | **1.000** | 1.000 | **1.000** | **1.000** | 1.000 | 21.5 / 20.4 |
| **`kb2-lin-t0.25`** | 1.000 | **1.000** | 1.000 | **1.000** | **1.000** | 1.000 | 21.5 / 20.4 |
| `kb4-lin` | 1.000 | 1.000 | 0.858 | 0.787 | 0.876 | 0.915 | 14.0 / 12.5 |
| (wave 3) `bil-lin` | 0.998 | 0.969 | — | 0.041 | 0.000 | 0.005 | — |

**Readings (fixed before the run): maps `learn` in all three arms; `sets learn` and `sets ranked` in all three**
(K = 4 at 0.79 F1 and 0.92 ranked). Thresholds chosen on told rows change nothing for K = 2 (already 1.000) and give
K = 4 sets 0.874–0.883 exact.

- **With two branches the readout learns every map and every set from 51 told rows,** with no untold error and a wide
  margin: the weakest answer is about 12 logits above zero and the best distractor about 8 below. Told and untold rise
  together (8k updates: told 0.66, untold 0.70 on maps; sets 0.97 / 0.86), so it does not memorise first. τ makes no
  difference. Maps are also better than with one branch (1.000 against 0.969), although a map needs one; why is not
  read.
- **K = 2 is exactly the world's set structure** (every set is a union of two maps). It is a structural prior given to
  the learner, not learned. K = 4 is the fairer test of a readout that does not know the count.
- **With K = 4, 7 of 8 set relations are exact.** In each, two branches carry the answers and the other two score no
  answer above zero (read per branch on untold rows; spare-branch biases −0.5 to −0.6, live ones −2.1 to −2.6). The
  failing relation (untold exact 0.01) is not branch mixing, although that was the first reading here: recovering the
  world's two maps shows branch 0 carries T₁ and branch 2 carries T₂ (each covers 0.72–0.77 of its own map's answers
  and 0.02–0.03 of the other's). The misses do not follow a source half-space (best single-feature split 0.55). The
  relation never fitted its told rows (told exact 0.10; told misses per branch 0.04–0.06, but scattered across rows),
  its branches rank their own answer first on only 0.76–0.89 of sources, and in the combined readout the weakest
  answer is above every distractor on 0.32 of untold rows. It is a relation that did not converge to its rule; why is
  not read **[read: post hoc on the saved state, recovered maps from the world's generator]**.
- **Scope.** One probe seed. Linear trained encoder only: the nonlinear encoder still warps (wave 3 `bil-base`), so
  this readout is not yet combined with a sense that could carry v5's nonlinear features. The predictor (snap) is
  untouched and still memorises at 51 rows. Parity is not representable by this readout on feature-linear codes
  **[derived]**.

**Computation.** 3 fits × 48,000 updates sharing the GPU: summed arm wall 2,643 s (850, 942, 850), GPU peak 147 MB
(K = 2) and 190 MB (K = 4); threshold read 14 s; per-branch read under 30 s, not recorded. Smoke runs 2 × 200 updates,
about 6 s. Selection: all wave 1–5 arms are read on untold rows, so the 21 fits so far are selection cost for a
contract.
