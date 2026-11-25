# Memory interface v3: heads-only diagnostic (results)

2026-11-25. Not a frozen contract: a diagnostic on probe seed 520 (used only for probes), run after a review of the
[v3 results](memory-interface-v3-results.md#scope-and-caveats) to ask why the heads' untold accuracy stays near 0.4 at
n = 1,024 while the predictor's snap reaches 0.81. Runner `experiments/memory_interface_v3_heads_diagnostic.py`
(at aa12cb5); reports `reports/memory-interface-v3-heads-diagnostic-<variant>-n1024.json`. Heads only, n = 1,024,
v3 heads exactly except the variant's change. Told and untold map exact are read 12 times during training.

**Outcome: the plateau is memorisation, not a lack of forms. With decoupled weight decay 0.1 and 4× updates the heads
answer 0.94 of untold map rows (set F1 0.98), above the snap's 0.79–0.83 in v3, while told rows stay at 0.98.
Without weight decay every variant answers more untold rows early in training than at the end: the heads find much of
the rule and then memorise. More forms raise both the early peak and the end value (H = 256: 0.90 at 8,000 updates,
0.71 at the end), although 28 forms suffice in principle. One seed; settings chosen on the same reads.**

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

- **Optimisation.** `base` on this seed ends at told 0.92 (as the v2 fit diagnostic found, 0.92). With 4× updates
  told rows fit exactly (`long4` 1.00), and untold rises from 0.29 to 0.55. So part of the n = 1,024 deficit in v3
  (seeds 533 and 534) is under-training. Training is unstable: `h32` fits told rows exactly at 12,000 updates and then
  collapses to 0.00 by the end, at loss 0.69.
- **Memorisation.** Without weight decay, untold accuracy peaks early (at 8,000–12,000 of 48,000 updates) with told
  rows already exact, then falls while told loss goes to 1e-9. Weight decay 0.1 holds the parameter norm near 75
  (against 480–610) and its untold accuracy is still rising at the end. With 4× updates it reaches 0.94. That is the
  memorise-then-generalise pattern of grokking, where weight decay is the known remedy (Power et al. 2022; Liu et al.
  2022) **[familiar]**. Weight decay 1 does not fit at all.
- **Capacity.** More forms help (`h128` 0.56, `h256` 0.71 at the end) even though 28 forms suffice to represent the
  rules **[derived]**. Since the extra forms raise the early peak (0.50 → 0.66 → 0.90), they make the rule easier to
  find. That is the usual benefit of over-parameterisation for optimisation **[familiar]**, not a representational
  limit at H = 64 **[hypothesis]**.
- **What this changes.** v3 compared a regularised-by-nothing, possibly under-trained heads against the predictor. The
  heads are not the weaker inferrer by nature. The predictor also trained without weight decay, so whether it gains
  too is untested. A fair comparison retrains both with the same regulariser and budget.

## Caveats

One probe seed, one n. The wd runs are noisy within training (`long4-wd0.1` untold 0.48 → 0.60 → 0.84 → 0.94 over the
last four reads; `wd0.1` drops to 0.00 once). `long4-wd0.1` misses exact told fit (0.98), so it would not pass v3's
`heads fit` bar of 0.99 used in the told-fraction study. The told-fraction run uses v3's settings unchanged, as
frozen.

## Computation

8 heads-only fits, 3 at a time on one GTX 1650: 20,079 s summed fit wall time (1,250 s per 48,000-update fit at H = 64;
2,129 s at H = 128; 4,121 s at H = 256; about 4,500 s per 192,000-update fit), 20,081 CPU seconds. Each report holds its
own runtime. Selection: these are the probe reads themselves; no setting was taken into a frozen study yet.
