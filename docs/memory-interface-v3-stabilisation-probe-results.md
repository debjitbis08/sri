# Memory interface v3: stabilisation probe (results)

Ran 2026-11-25 under the [plan](memory-interface-v3-stabilisation-probe.md) (0451633), selection rule fixed before the
run. Probe seed 520, n = 1,024; per relation 737 train, 82 validation and 205 untold rows. Reports
`reports/memory-interface-v3-stabilisation-probe-<variant>.json` and `-summary.json`.

**Outcome: both learners reach near-exact untold inference at n = 1,024 with the right settings, chosen on validation
rows only. Selected heads `h-wdBC-lr3e-3-g1` (lr 3e-3, weight decay 0.1 on the bilinear forms and relation codes only,
gain fixed at 1): validation and untold map exact 1.000, set F1 0.99, no collapses, told rows exact from 12,000 updates
on (v3 settings on this seed: untold 0.17 at the end). Selected predictor `p-wd0.1-x4` (weight decay 0.1, 4× updates):
validation 0.974, untold 0.972 (v3 settings: 0.735). The lower learning rate is the main stabiliser for the heads;
weight decay adds generalisation once training is stable. One seed: these are settings for v4, not results across
seeds.**

## End state (selection reads the validation column)

| Variant | updates | train map | **val map** | val set F1 | untold map | untold set F1 | best val (update) | collapses |
|---|---|---|---|---|---|---|---|---|
| `h-base` (v3) | 48,000 | 0.57 | 0.17 | 0.33 | 0.17 | 0.33 | 0.49 (8,000) | 4 |
| `h-lr3e-3` | 48,000 | 1.00 | 0.71 | 0.79 | 0.72 | 0.77 | 0.80 (8,000) | 0 |
| `h-wdBC` | 48,000 | 1.00 | 0.40 | 0.49 | 0.38 | 0.49 | 0.42 (8,000) | 2 |
| `h-wdBC-lr3e-3` | 48,000 | 1.00 | 0.95 | 0.93 | 0.96 | 0.93 | 0.97 (16,000) | 2 |
| **`h-wdBC-lr3e-3-g1`** | 48,000 | 1.00 | **1.00** | 0.99 | 1.00 | 0.99 | 1.00 (36,000) | 0 |
| `h-wdall-lr3e-3` | 48,000 | 1.00 | 0.995 | 0.94 | 0.996 | 0.95 | 0.995 (end) | 3 |
| `h-wdBC-x4` | 192,000 | 1.00 | 0.37 | 0.50 | 0.37 | 0.49 | 0.37 (end) | 1 |
| `h-wdBC-lr3e-3-x4` | 192,000 | 1.00 | 0.29 | 0.43 | 0.28 | 0.43 | 0.96 (16,000) | 1 |
| `p-base` (v3) | 48,000 | 1.00 | 0.72 | 0.65 | 0.74 | 0.65 | 0.72 (end) | 0 |
| `p-wd0.1` | 48,000 | 1.00 | 0.95 | 0.85 | 0.94 | 0.85 | 0.95 (end) | 0 |
| `p-wd1` | 48,000 | 1.00 | 0.87 | 0.76 | 0.87 | 0.75 | 0.87 (end) | 0 |
| **`p-wd0.1-x4`** | 192,000 | 1.00 | **0.97** | 0.87 | 0.97 | 0.87 | 0.97 (end) | 1 |

Validation and untold map exact agree within 0.02 in every run, so the 82 validation rows are a usable stand-in for
the untold rows here.

## Readings

- **Learning rate first.** At lr 1e-2 (v3) every heads variant collapses at least once, and with decay only on B and
  the codes, 1e-2 ends at untold 0.38 (48,000 updates) or 0.37 (192,000). At 3e-3 without decay the heads never
  collapse, fit told rows from 4,000 updates and keep untold 0.72 to the end, though still overfitting from a peak of
  0.80. The diagnostic's unnamed cause of the collapses is mostly the learning rate **[read]** (one seed).
- **Then targeted decay.** At lr 3e-3, decay 0.1 on B and the codes lifts untold from 0.72 to 0.96; fixing the gain
  at 1 as well gives 1.00 with no collapse, and the curve is clean: told, validation and untold rise together from
  0.5 at 8,000 updates to 1.0 at 12,000 and stay there. Decay on every parameter (`h-wdall`) also ends at 0.996 but
  collapses three times on the way (to 0 at 8,000, 20,000 and 32,000) and recovers only late in the schedule, so its
  end value depends on where the schedule stops. Fixing the gain removes the squared-gain term in the score; whether
  that or the restriction of decay is what stabilises is not separated here.
- **Longer training at the same peak learning rate hurts the heads.** `h-wdBC-lr3e-3-x4` is at 0.97 untold at 16,000
  updates, collapses to 0 by 32,000 (the cosine schedule is still near its peak rate there) and refits told rows by
  the end with untold only 0.28: the refit is memorisation. This contradicts the diagnostic's best run (decay on all
  parameters, lr 1e-2, 4×), so "more updates" is not a safe setting; v4 keeps 48,000.
- **The predictor gains from decay as the heads did.** Decay 0.1 raises untold from 0.74 to 0.94, 4× updates to 0.97;
  decay 1 is worse (0.87). The predictor is stable at every setting except one dip in the 4× run (train 0.77 at
  64,000, recovered). Set F1 stays lower than map exact (0.87), as in v3: set answers, which are unions of two maps,
  are the predictor's weaker case.
- **The predictor read collapsed codes.** All predictor variants read the codes of `h-base`, whose heads ended
  collapsed (train 0.57). The predictor still reaches 0.97 on them, which agrees with the diagnostic's finding that
  the encoder is not the bottleneck. In v4 the predictor reads codes from the selected heads settings, so its own
  selection is conditional on different codes.
- **What this changes for v3's comparison.** Under tuned settings on this seed the heads (1.00) are at least as good
  inferrers as the predictor (0.97), the reverse of v3's ordering at n = 1,024. v3's finding that the critic's veto
  removes correctness at n ≥ 256 was made with heads that were unstable and overfit; it must be measured again.

## Caveats

One seed and one n; the selected heads setting won by 0.005 over `h-wdall-lr3e-3` and the predictor's by 0.03 over
`p-wd0.1`. The told-fraction results were run with v3's settings and stand as such; whether tuned settings change the
told-count curve is open. Chains, critic arms and fusion were not run.

## Computation

12 fits at n = 1,024 on one GTX 1650, three at a time: 26,398 s summed fit wall time (heads 21,290, predictor 5,108;
about 1,340–1,670 s per 48,000-update heads fit, 5,994 s per 192,000-update fit, 735–952 s per 48,000-update predictor
fit, 2,469 s at 192,000), 26,388 CPU seconds; GPU peak 289 MB (heads), 125 MB (predictor). All of it is selection
cost for v4.
