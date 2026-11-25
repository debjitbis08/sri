# Memory interface v4: results

Ran 2026-11-26 under the [frozen contract](memory-interface-v4.md) (cd9dde5, fusion read chunked in 6fbebad before
any result). Seeds 537–539, n = 1,024, 9 fits. Reports: `reports/memory-interface-v4.json`, `-summary.json`,
`-runtime.json`.

**Outcome: the probe's settings hold on fresh seeds, and they change what v3 concluded. With 819 told rows per
relation the heads answer every untold map row on all three seeds (1.000) and the snap 0.95–0.99 (`heads confirm`
and `predictor confirm` yes). The critic now separates cleanly (false accepts and false rejects 0.0 on chains), so
the veto no longer costs: snap-critic chains are exact to depth 8 (1.000, snap 0.966). With 205 told rows tuning
lifts the heads from 0.12 to 0.89 untold and the predictor from 0.14 to 0.43; the heads now need far fewer rows than
the predictor. With 51 rows both still memorise exactly (told 1.00, untold 0.000), so tuning does not change the
smallest cell.**

## Untold map exact (seed means; per seed in the summary)

| told rows per relation | heads | snap | `veto` | `fallback` | `sum` | `either` (oracle) | v3 settings: heads / snap |
|---|---|---|---|---|---|---|---|
| 819 (f = 0.8) | **1.000** (1.00, 1.00, 1.00) | 0.979 (0.99, 0.95, 0.99) | 0.999 | 1.000 | 0.999 | 1.000 | 0.42 (fitted seeds) / 0.81 |
| 205 (f = 0.2) | **0.886** (0.91, 0.86, 0.88) | 0.429 (0.44, 0.45, 0.39) | 0.497 | 0.886 | 0.655 | 0.900 | 0.12 / 0.14 |
| 51 (f = 0.05) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.014 / 0.005 |

Told map exact is 1.00 for both learners in every fit. Untold set F1: heads 0.99 / 0.75 / 0.00, snap 0.92 / 0.52 /
0.00 at 819 / 205 / 51 rows (snap at 819: 0.985, 0.805, 0.982 by seed). The v3-settings column is v3 (seeds
533–536) and the told-fraction study, other seeds.

## Readings

- **`heads confirm`: yes; `predictor confirm`: yes.** The probe's single-seed result was not a selection accident.
  Fixed gain stays 1.0; code crowding (median nearest-neighbour cosine 0.60–0.65) is the same as v3's.
- **The heads are now the better inferrer.** v3 found the reverse (predictor 0.81, heads 0.42 at n = 1,024). That
  ordering came from the heads' training, not their form. At 205 rows the gap is 0.89 against 0.43.
- **Chains and the critic (v3's readings at f = 0.8).** Heads, snap and predictor all fit (`heads_fit`,
  `predictor_fit` yes). `critic_separates` yes for the first time: false accepts and false rejects on chains are
  both 0.0, and on untold rows the snap is valid but wrong only 2% of the time. Depth-8 map chains: heads-all 1.000,
  shortlist-query 1.000, snap-critic 1.000 at about 3 head evaluations per row, snap 0.966; depth-3 set F1 0.99 for
  those three, 0.95 for snap. `critic_adds` no only because the snap is already near exact: the gains are +0.011,
  +0.075, +0.016 (mean 0.034, bar 0.05). Shortlist by the source's own code fails as before (0.0).
- **`veto costs`: no.** With exact heads the veto keeps right snaps and removes wrong ones (0.999 against 0.979 at
  819 rows; 0.50 against 0.43 at 205). v3's finding that the veto removes correctness at n ≥ 256 is withdrawn for
  these settings.
- **`sum beats both`: no.** At 819 rows there is nothing left to gain. At 205 rows `sum` (0.66) is below the heads
  (0.89): it scores only the read's top 8, and the predictor's read does not rank the answer that high often enough.
  `fallback`, which keeps the veto when it leaves something and otherwise asks the heads among the top 8, equals the
  heads (0.886). With accurate heads the best fixed rule is heads-led; v3's case for `sum` does not carry over.
- **51 rows: memorisation, untouched by tuning.** Both learners fit all 51 rows per relation exactly and answer no
  untold row, with or without regularisation. 51 rows carry about 16 times the information that fixes each rule
  [told-fraction results](memory-interface-v3-told-fraction-results.md), so this is a learner limit. Between 51 and
  205 rows the heads go from 0.00 to 0.89; where the threshold lies is not measured. Codes learned from 51 rows are
  less crowded (cosine 0.53), consistent with an encoder that separates the told entities without organising them
  by feature **[hypothesis]**.

## Caveats

Three seeds, one n. n = 64 and 256 not run, so the settings' transfer to other sizes is untested. The 51-row cell
uses the same 48,000 updates (3,000 visits per told row) as the others; a different training length or more decay
might move it, untested.

## Computation

9 fits, 3 at a time on one GTX 1650: 5,765 s wall; 17,291 worker CPU seconds (heads 11,052, predictor 6,016, reads
223). Per fit about 1,228 s heads, 668 s predictor, 7 s reads (60 s with chains at f = 0.8); GPU peak 290 MB.
Selection cost: the stabilisation probe (26,398 s summed fit time), counted there. The first launch's lost time is
not included.
