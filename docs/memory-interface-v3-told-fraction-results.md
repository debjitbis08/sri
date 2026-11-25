# Memory interface v3, told fraction: results

Ran 2026-11-25 under the [frozen contract](memory-interface-v3-told-fraction.md) (2da86eb). Seeds 533–536, n = 1,024,
12 new fits; f = 0.8 is v3. Reports: `reports/memory-interface-v3-told-fraction.json`, `-summary.json`,
`-runtime.json`.

**Outcome: neither reading holds (`predictor follows: mixed`, `heads follows: mixed`). At n = 1,024 both components
need far more told rows than at small n. With the told rows v3 had at n = 64 (51 per relation) the snap answers 0.005
of untold map rows (v3 at n = 64: 0.24) and the heads 0.014 (0.51). With n = 256's count (205) the snap answers 0.14
(0.65) and the heads 0.12 (0.45). Untold accuracy rises steeply with the fraction told: snap 0.005 / 0.14 / 0.45 / 0.81
and heads 0.01 / 0.12 / 0.23 / 0.42 (fitted seeds) at f = 0.05 / 0.2 / 0.4 / 0.8. v3's told fraction was 0.8 at
every n, so the snap's rise with n in v3 means told rows grew faster than the task got harder. At equal told rows the
larger cube is much harder for both learners.**

## Untold map exact (seed means; per seed in the summary)

| | f = 0.05 (51 rows) | f = 0.2 (205) | f = 0.4 (410) | f = 0.8 (819, v3) |
|---|---|---|---|---|
| snap | 0.005 (0.004–0.006) | 0.14 (0.12–0.15) | 0.45 (0.39–0.51) | 0.81 (0.79–0.83) |
| heads (fitted seeds) | 0.014 (4 of 4 fit) | 0.12 (4 of 4) | 0.23 (4 of 4) | 0.42 (2 of 4) |
| v3 cell with the same told rows | n = 64: snap 0.24, heads 0.51 | n = 256: snap 0.65, heads 0.45 | — | — |

Told map exact is 1.00 for both components at every f < 0.8. Fewer rows are easier to fit, and the heads fit in every
seed, unlike at f = 0.8.

## Readings

- **Examples per rule are not the explanation, and neither is size alone.** At a fixed told fraction (0.8, v3),
  untold accuracy rises with n for the snap. At a fixed told count it falls with n, steeply, for both learners.
  The answer depends on both.
- **The data is ample in every cell.** A signed permutation of P features takes about log2(P! · 2^P) bits to specify
  (15.5 / 23.3 / 31.8 for P = 6 / 8 / 10), and each told row gives about P bits, so a handful of rows fix each map
  **[derived]**. 51 rows at P = 10 already carry about 16 times the information needed. Both learners are far from
  that, and the gap widens with P **[read]**.
- **What grows with n at a fixed told count:** features (P), entities, and the number of keys a read must reject.
  This study cannot separate those three.
- **Caveat on the snap.** At f < 0.8 the predictor reads codes that the heads learned from the same small f. A post
  hoc cross-read separates the two (below): the codes are not the cause.
- **Caveat on the heads.** These are v3's settings, which the [heads-only diagnostic](memory-interface-v3-heads-diagnostic.md)
  found overfit (no weight decay). Both learners fit 51 told rows exactly while answering about 1% of untold rows,
  which is memorisation. Whether regularisation changes the curve is open; the [stabilisation
  probe](memory-interface-v3-stabilisation-probe.md) chooses settings for that test.

## Cross-read: predictor on v3's codes (post hoc)

Suggested in review, not in the frozen contract; runner `experiments/memory_interface_v3_told_fraction_crossread.py`,
report `reports/memory-interface-v3-told-fraction-crossread.json`. The predictor is trained at each f on v3's saved
n = 1,024 codes (heads trained on all 819 told rows, never on the 205 untold rows), with v3's predictor settings.

| | f = 0.05 | f = 0.2 | f = 0.4 |
|---|---|---|---|
| snap on own-f codes (above) | 0.005 | 0.14 | 0.45 |
| snap on v3's codes | 0.001 (0.000–0.002) | 0.13 (0.11–0.16) | 0.52 (0.49–0.55) |

**Better codes do not change the curve.** The predictor on v3's codes answers about as many untold rows as on codes
learned from the same small f (within 0.07 at f = 0.4, lower at f ≤ 0.2), so the snap's steep told-count curve is the
predictor's own sample need, not worse codes **[read]**. At f = 0.05 it also fails to fit told rows on two of the four
seeds' codes (533: 0.41, 534: 0.56), which it fit exactly on own-f codes. Both settings are v3's untuned ones; the
[stabilisation probe](memory-interface-v3-stabilisation-probe-results.md) later raised the predictor's untold score at
f = 0.8 on the probe seed from 0.74 to 0.97 with weight decay, so the curve under tuned settings is open.

## Computation

7,602 s wall with 2 GPU workers; 15,201 worker CPU seconds (heads 9,797, predictor 5,355); f = 0.8 cost is v3's.
Cross-read: 12 predictor fits, 10,063 s wall, 10,059 CPU seconds (sharing the GPU with the stabilisation probe).
Selection: none.
