# Two-way heads under breadth v1 (results)

2026-11-22. Results of the [frozen contract](relation-twoway-breadth-v1.md) at `a7762bd`. Reports:
`reports/relation-twoway-breadth-v1.json`, `-summary.json`, `-runtime.json`. Seeds 504–507, 16 fits, `twoway` at
36 heads.

## Headline

| Reading | s = 1 (40 relations) | s = 4 (160 relations) |
|---|---|---|
| `fits` | yes / yes | yes / yes |
| converse, k = 12 | **discovered** (1.00 / 1.00) | **discovered** (0.92 / 0.89) |
| converse, k = 4 | **discovered** (0.97 / 0.85) | no (0.63 / 0.55) |
| intersection, k = 12 | **discovered** in `meta` (0.82), not `plain` (0.60) | no (0.47 / 0.42) |
| union, k = 12 | **discovered** (0.96 / 0.84) | no (0.79 / 0.73) |
| `general` | no | no |

`meta` / `plain`. `breadth helps` in `plain` only.

- **Converse survives breadth from 12 rows, not from 4.** It stays exactly reachable by a code (full 0.99–1.00 at
  both scales), and from 12 rows it is still found at 0.89–0.92 against controls of 0.48–0.62. From 4 rows it falls
  from 0.97 to 0.63.
- **Intersection and union dilute as in `heads`** (breadth v1): from 12 rows 0.82 → 0.47 and 0.96 → 0.79 in `meta`.
- At 40 relations and 36 heads `twoway` crosses the intersection bar in `meta` (0.82).

## Reads

Seed means, target / control.

| Cell | Converse full | k1 | k2 | k4 | k12 | Intersection k12 | Union k12 |
|---|---|---|---|---|---|---|---|
| s1 meta | 1.00 / 0.50 | 0.41 / 0.20 | 0.76 / 0.23 | 0.97 / 0.30 | 1.00 / 0.37 | 0.82 / 0.12 | 0.96 / 0.52 |
| s1 plain | 1.00 / 0.59 | 0.33 / 0.20 | 0.55 / 0.26 | 0.85 / 0.35 | 1.00 / 0.44 | 0.60 / 0.16 | 0.84 / 0.58 |
| s4 meta | 1.00 / 0.62 | 0.29 / 0.19 | 0.41 / 0.25 | 0.63 / 0.36 | 0.92 / 0.48 | 0.47 / 0.19 | 0.79 / 0.63 |
| s4 plain | 0.99 / 0.76 | 0.24 / 0.20 | 0.38 / 0.24 | 0.55 / 0.40 | 0.89 / 0.62 | 0.42 / 0.27 | 0.73 / 0.73 |

## Interpretation

- **[evidence]** Breadth dilutes every few-row discovery in a fixed code space, the structural one included: with
  more trained relations the code fit from a handful of rows has more ways to fit them. Representability of the
  converse does not dilute (it is exact by construction).
- **[hypothesis]** Few-row discovery at scale needs a prior over codes that favours codes built from trained ones
  (an exchanged code, a combination), which a gradient fit from trained starts only weakly gives; a learned encoder
  from examples, or a search over such combinations, would. Not tested.

## Computation

`reports/relation-twoway-breadth-v1-runtime.json`: 326 s wall on 8 workers, 16 fits; summed worker CPU training
1,788 s and code fits 667 s.
