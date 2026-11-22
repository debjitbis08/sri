# Relation breadth v1 (results)

2026-11-22. Results of the [frozen contract](relation-breadth-v1.md) at `dccf025`, with the cost amendment of
`ee2cbca` (s = 16 run for `heads` at m = 72 only). Reports: `reports/relation-breadth-v1.json`, `-summary.json`,
`-runtime.json`; post hoc `reports/relation-breadth-v1-codes-posthoc.json`. Seeds 476–479, 72 fits. Design choices
were mine, delegated by the user overnight.

## Headline

| Reading | Outcome |
|---|---|
| `fits` | yes at s = 1 (both arms, both m); at s = 4 only m = 72 (m = 24: 0.80–0.95); `heads` m = 72 at s = 16: `plain` yes (0.99), `meta` no (0.98, 2 of 4 seeds) |
| `general` (new relations reachable, full F1 ≥ 0.95) | **never** |
| `breadth helps` | **yes at m = 72** (both arms, both worlds); no at m = 24 |
| `discovered` | union and intersection at s = 1 as in relation overlap v1; at s = 4 only union in `heads` m = 72 `meta`; nothing at s = 16; converse never |
| `overlap used` at k = 1, 2 | in a few cells (`linear` m = 72 union at k = 2), with F1 under 0.85 |

- **More training relations make the frozen space more general, not general.** At m = 72 a new relation of the family
  is reached by a code with all rows at F1 0.48–0.68 after 40 training relations, 0.72–0.93 after 160 (`linear`) and
  0.69–0.90 after 640 (`heads`). No cell reaches 0.95. At m = 24 more relations do not fit.
- **Breadth dilutes the overlap advantage.** As the space becomes more general, targets and their controls
  converge: intersection from 12 rows in `heads` m = 72 falls from 0.91 (s = 1) to 0.54 (s = 4) and 0.51 (s = 16),
  while its control rises from 0.14 to 0.31. Union: 0.99, 0.82, 0.74 against 0.51, 0.59, 0.72.
- **One or two rows never pin a relation down.** At k = 1 and 2, targets reach at most 0.85 (union, s = 1) and
  intersections and converses at most 0.42.
- **Converse stays at its control** in both arms at every scale (as relation overlap v1). With all rows it rises with
  breadth only because the space reaches more of the family (converse 0.85, control 0.85, `heads` s = 16 `plain`).

## Reads

Seed means, target / control, k = 12 unless stated (full table in the summary report).

| Cell | Train | Converse full | Converse k12 | Intersection full | Intersection k12 | Union full | Union k12 |
|---|---|---|---|---|---|---|---|
| `heads` m72 s1 meta | 1.00 | 0.51 / 0.48 | 0.39 / 0.34 | 0.99 / 0.27 | 0.91 / 0.14 | 1.00 / 0.62 | 0.99 / 0.51 |
| `heads` m72 s4 meta | 1.00 | 0.60 / 0.58 | 0.48 / 0.45 | 0.84 / 0.36 | 0.54 / 0.14 | 0.89 / 0.71 | 0.82 / 0.59 |
| `heads` m72 s16 meta | 0.98 | 0.76 / 0.76 | 0.62 / 0.61 | 0.76 / 0.59 | 0.51 / 0.31 | 0.82 / 0.84 | 0.74 / 0.72 |
| `heads` m72 s16 plain | 0.99 | 0.85 / 0.85 | 0.71 / 0.70 | 0.75 / 0.69 | 0.50 / 0.36 | 0.79 / 0.90 | 0.72 / 0.77 |
| `linear` m72 s1 meta | 1.00 | 0.59 / 0.56 | 0.45 / 0.38 | 0.98 / 0.36 | 0.75 / 0.17 | 0.95 / 0.68 | 0.89 / 0.56 |
| `linear` m72 s4 meta | 1.00 | 0.74 / 0.72 | 0.59 / 0.54 | 0.99 / 0.61 | 0.50 / 0.21 | 0.88 / 0.81 | 0.80 / 0.68 |
| `linear` m72 s4 plain | 1.00 | 0.88 / 0.88 | 0.71 / 0.65 | 0.93 / 0.93 | 0.45 / 0.27 | 0.81 / 0.92 | 0.72 / 0.78 |
| `heads` m24 s4 meta | 0.87 | 0.50 / 0.47 | 0.44 / 0.40 | 0.51 / 0.20 | 0.43 / 0.13 | 0.76 / 0.62 | 0.72 / 0.55 |

Outside the readings (amendment): the 5 stopped `linear` m = 24, s = 16 fits had training F1 0.72–0.74.

## Post hoc: code geometry (outside the contract)

`experiments/relation_breadth_codes_posthoc.py`, no training; rules fitted on the trained pairs of each `meta` state,
predicted codes read on held-out targets (all rows).

| Cell | Converse pairs | Converse: affine map | Intersection: s·(sum) + d | Union: s·(sum) + d |
|---|---|---|---|---|
| `heads` m72 s1 | 8 | 0.35 | 0.96 | 0.99 |
| `heads` m72 s4 | 32 | 0.42 | 0.79 | 0.88 |
| `heads` m72 s16 | 128 | **0.69** | 0.72 | 0.80 |
| `linear` m72 s1 | 8 | 0.11 | 0.39 | 0.93 |
| `linear` m72 s4 | 32 | 0.36 | 0.60 | 0.86 |

- **With many converse pairs a converse map starts to appear in `heads`' code space** (0.35 → 0.69 from 8 to 128
  pairs) although `heads` has no argument-order choice: the shared heads come to include transposed features.
  Not enough to be found from a few rows (k = 12 converse equals its control).
- **The intersection and union operation weakens with breadth** (0.96 → 0.72 in `heads`), consistent with the
  diluted few-row advantage.

## Interpretation

- **[evidence]** Breadth and overlap pull against each other in a fixed-size code space: more training relations make
  unrelated new relations more reachable and make overlapping ones less special. A space in which an overlap is
  reached from a few rows needs the overlap to be cheaper to reach than an arbitrary relation, which the two-way
  structure gives for converse by construction and the shared heads give for intersection and union at small
  breadth.
- **[evidence]** Breadth alone does not give converse at few rows. A converse map can emerge in a shared-head space
  given many converse pairs (0.69 zero-shot with 128 pairs), which says the structure is learnable from examples
  in principle; [two-way heads](relation-twoway-v1-results.md) gives it at once.
- **[hypothesis]** Generality needs a larger or growing code space, or relation codes produced by a learned
  encoder from examples (MetaR-style), rather than gradient fits of a fixed code.

## Limits

One family, 48 entities; s = 16 for `heads` m = 72 only; full-batch training does not scale; code fits from trained
codes.

## Next step

The user's.

## Computation

`reports/relation-breadth-v1-runtime.json`: 6,655 s wall for the 72 fits of the amended run on 4 workers (shared
CPU), summed worker CPU training 20,189 s and code fits 4,620 s. The stopped first run spent about 5 × 49 minutes of
wall time on 5 fits (`linear` m = 24, s = 16) before the amendment. Post hoc read: see its runtime file.
