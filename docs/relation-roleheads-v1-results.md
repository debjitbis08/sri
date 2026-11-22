# Relation role-heads v1 (results)

2026-11-22. Results of the [frozen contract](relation-roleheads-v1.md) at `c8cca7e`. Reports:
`reports/relation-roleheads-v1.json`, `-summary.json`, `-runtime.json`; states in `runs/relation-roleheads-v1/`.
Seeds 480–483. Design choices were mine, delegated by the user overnight.

## Headline

| Arm | Fits (meta / plain) | Converse | Intersection | Union | All three |
|---|---|---|---|---|---|
| `roleheads` | no / no | not read (0.80 / 0.88 against 0.38 / 0.42) | not read (0.33) | not read (0.63) | no |
| `heads` | yes / yes | no | **discovered** / partial | **discovered** / **discovered** | no |
| `linear` | yes / yes | no | partial / partial | **discovered** / partial | no |

- **The combined structure does not combine.** Role-dependent argument maps before shared heads keep converse
  (from 12 rows 0.80 in `meta`, 0.88 in `plain`, against 0.38 and 0.42) and lose intersection (0.33) and union (0.63),
  which `heads` reaches on the same seeds (0.82, 0.89).
- **`roleheads` does not fit** by the rule (training F1 0.96–0.99; 1 of 4 seeds at 0.98 in `meta`, 2 of 4 in `plain`),
  so nothing in it is read.
- **`heads` crosses the intersection bar on these seeds** (0.82, gain 0.64–0.71 in every seed). On relation overlap
  v1's seeds it was 0.77. `learned from overlap` for intersection in `heads` (`plain` 0.74, partial).
- The swap check (construction) reads each base relation's exchanged code on its transpose at 0.98–0.99.

## Reads

Seed means; target / matched control, k = 12 unless stated.

| Arm, world | Converse full | k = 4 | k = 12 | Intersection full | k = 12 | Union full | k = 12 |
|---|---|---|---|---|---|---|---|
| `roleheads` meta | 0.95 / 0.52 | 0.55 / 0.32 | 0.80 / 0.38 | 0.47 / 0.28 | 0.33 / 0.17 | 0.73 / 0.66 | 0.63 / 0.54 |
| `roleheads` plain | 0.96 / 0.56 | 0.55 / 0.31 | 0.88 / 0.42 | 0.49 / 0.34 | 0.33 / 0.21 | 0.73 / 0.69 | 0.64 / 0.57 |
| `heads` meta | 0.46 / 0.45 | 0.33 / 0.32 | 0.39 / 0.37 | 0.88 / 0.20 | 0.82 / 0.14 | 0.91 / 0.56 | 0.89 / 0.51 |
| `heads` plain | 0.47 / 0.44 | 0.35 / 0.33 | 0.40 / 0.38 | 0.80 / 0.22 | 0.74 / 0.16 | 0.85 / 0.59 | 0.82 / 0.53 |
| `linear` meta | 0.51 / 0.49 | 0.36 / 0.35 | 0.44 / 0.41 | 0.92 / 0.24 | 0.79 / 0.17 | 0.91 / 0.62 | 0.89 / 0.56 |
| `linear` plain | 0.52 / 0.50 | 0.35 / 0.35 | 0.44 / 0.43 | 0.83 / 0.27 | 0.68 / 0.20 | 0.81 / 0.64 | 0.78 / 0.57 |

## Interpretation

- **[evidence]** Converse and intersection pull a relation structure two ways. Converse needs the relation to choose
  how its arguments are placed; intersection and union need all relations to read the same features so that a
  relation can be a weighted combination of others. Putting the role choice before the features
  (`roleheads`) makes each relation's features its own, and the combination is lost. The contract's derivation of
  the swap was right (swap check 0.98–0.99); what it did not foresee was the loss of shared features.
- **[evidence]** The same night's [two-way heads v1](relation-twoway-v1-results.md) puts the order choice after
  shared features (each relation reads every shared head in either order) and reaches all three.
- **[evidence]** `heads` and `linear` reproduce relation overlap v1 on fresh seeds, intersection a little higher.

## Limits

As relation overlap v1. `roleheads` has more shared parameters (78,360 against 57,624) and a larger code (41 against
25), and does not fit; its numbers are context, not readings.

## Next step

Superseded the same night by two-way heads v1. The direction after that is the user's.

## Computation

`reports/relation-roleheads-v1-runtime.json`: 3,787 s wall on 4 workers (shared CPU), 24 fits; summed worker CPU
training 10,680 s and code fits 2,931 s. Selection before freezing: two training probes on seed 480 (1,500 updates
each; about 6 and 4.5 minutes) and one smoke run (3 fits, 300 updates).
