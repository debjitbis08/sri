# Memory interface v3: heads-only diagnostic (results)

2026-11-25. Not a frozen contract: a diagnostic on probe seed 520 (used only for probes), run after a review of the
[v3 results](memory-interface-v3-results.md#scope-and-caveats) to ask why the heads' untold accuracy stays near 0.4 at
n = 1,024 while the predictor's snap reaches 0.81. Runner `experiments/memory_interface_v3_heads_diagnostic.py`
(at aa12cb5); reports `reports/memory-interface-v3-heads-diagnostic-<variant>-n1024.json`. Heads only, n = 1,024,
v3 heads exactly except the variant's change. Told and untold map exact are read 12 times during training.

**Outcome: the H = 64 heads can generalise much better than v3 measured; the plateau comes from overfitting and
unstable optimisation, not from too few forms. With decoupled weight decay 0.1 and 4× updates the heads answer 0.94 of
untold map rows (set F1 0.98) with told rows at 0.98, against 0.29 under v3's settings on this seed. Without weight
decay the heads generalise early and then lose it as training continues (H = 256: 0.90 untold at 8,000 updates, 0.71 at
the end). Almost every run also has abrupt collapses during training. One probe seed; the 0.94 is the best of eight
variants read on the same rows, so it is a selected value.**

## Single seed, n = 1,024

| Variant | updates | told map exact (end) | untold map exact (end) | best untold (update, told then) | untold set F1 (end) | parameter norm |
|---|---|---|---|---|---|---|
| `base` (v3) | 48,000 | 0.92 | 0.29 | 0.50 (8,000, 1.00) | 0.44 | 484 |
| `h32` | 48,000 | 0.00 | 0.00 | 0.60 (12,000, 1.00) | 0.00 | 295 |
| `h128` | 48,000 | 1.00 | 0.56 | 0.66 (8,000, 1.00) | 0.57 | 521 |
| `h256` | 48,000 | 1.00 | 0.71 | 0.90 (8,000, 1.00) | 0.73 | 614 |
| `long4` | 192,000 | 1.00 | 0.55 | 0.62 (64,000, 1.00) | 0.66 | 568 |
| `wd0.1` (AdamW) | 48,000 | 0.82 | 0.70 | 0.70 (end, 0.82) | 0.85 | 73 |
| `wd1` (AdamW) | 48,000 | 0.00 | 0.00 | 0.00 | 0.05 | 183 |
| `long4-wd0.1` | 192,000 | 0.98 | **0.94** | 0.94 (end, 0.98) | **0.98** | 76 |

## Readings

Revised the same day after two reviews and a second look at the curves. The first version called this
memorise-then-generalise (grokking); the curves do not show that.

- **Generalise early, then overfit (no weight decay).** In `h128` and `h256`, told rows are exact by 4,000–8,000
  updates and untold accuracy is at its peak then. Untold accuracy then falls steadily while the loss on told rows
  drops from about 1e-5 to 2e-9 and the code gain grows (`h256`: 3.97 → 6.87), consistent with margins growing on told
  rows **[hypothesis]**. This is ordinary overfitting under continued training, the opposite order from grokking.
- **With weight decay 0.1, told and untold rise together.** `long4-wd0.1` goes 0.23 / 0.19 → 0.65 / 0.60 → 0.98 / 0.94
  (told / untold), late in the cosine schedule. There is no stage where told rows fit and untold rows do not, so this
  is not grokking either. Weight decay changes which solution is reached; why is not established.
- **Unstable optimisation.** Abrupt collapses occur in most runs: `base` drops to told 0.14 at 16,000 updates and
  recovers only to 0.92, ending at untold 0.29 (so its decline is collapse and partial recovery, not gradual
  overfitting); `wd0.1` collapses at 8,000 and 36,000; `long4-wd0.1` at 32,000 and 128,000. `h32` fits told rows exactly
  at 8,000–20,000 updates and then falls into a dead state by 24,000 (loss ln 2, all logits 0, parameter norm frozen
  to the last digit). Possible causes, none tested: the learning rate (1e-2, 3.3× the predictor's); the code gain
  entering the bilinear score squared; and, in the wd runs, decay on the encoder weights before normalisation. Since
  normalisation is scale-invariant, shrinking those weights raises their effective learning rate (van Laarhoven 2017)
  **[familiar]**. Decaying the gain also caps the margin, which may be why `wd1` never fits and `long4-wd0.1` stops at
  told 0.98. `base` collapses without any decay, so decay is at most part of the cause.
- **Capacity.** More forms raise the early peak (0.50 → 0.66 → 0.90 for H = 64 / 128 / 256), although 28 forms suffice
  to represent the rules **[derived]**. That fits over-parameterisation easing optimisation **[familiar]**, not a
  representational limit at H = 64 **[hypothesis]**.
- **The encoder is not the bottleneck.** In v3 seed 533 at n = 1,024 the heads fit told rows only to 0.67, yet the
  predictor trained on the same frozen codes fits told rows exactly and answers 0.83 of untold rows, the best of the
  four seeds. The heads' failure there is in their readout and its training, not in the codes.
- **What this changes.** v3 compared heads trained with no regulariser, possibly under-trained and unstable, against
  the predictor. The heads are not shown to be the weaker inferrer. The predictor also had no weight decay and was not
  tuned, so whether it gains too is untested. A told accuracy of 0.98 is also not enough for a veto on long chains:
  their false rejects of right snaps and their chain results must be measured again.

## Caveats

One probe seed, one n. The wd runs are noisy within training (see the collapses above), so the end value depends on where the schedule stops. `long4-wd0.1` misses exact told fit (0.98), so it would not pass v3's
`heads fit` bar of 0.99 used in the told-fraction study. The told-fraction run uses v3's settings unchanged, as
frozen.

## Computation

8 heads-only fits, 3 at a time on one GTX 1650: 20,079 s summed fit wall time (1,250 s per 48,000-update fit at H = 64;
2,129 s at H = 128; 4,121 s at H = 256; about 4,500 s per 192,000-update fit), 20,081 CPU seconds. Each report holds its
own runtime. Selection: these are the probe reads themselves; no setting was taken into a frozen study yet.
