# Relation two-way heads v1 (results)

2026-11-22. Results of the [frozen contract](relation-twoway-v1.md) at `43ed22c`. Reports:
`reports/relation-twoway-v1.json`, `-summary.json`, `-runtime.json`; states in `runs/relation-twoway-v1/`. Seeds
488–491. Design choices were mine, delegated by the user overnight.

## Headline

| Arm | Fits | Converse | Intersection | Union | All three |
|---|---|---|---|---|---|
| `twoway` | yes / yes | **discovered** / **discovered** | partial / partial | **discovered** / **discovered** | **yes / yes** |
| `heads` | yes / yes | no / no | partial / partial | **discovered** / **discovered** | no / no |

`meta` / `plain`, k = 12 rows, by the frozen rule.

- **One structure reaches all three.** With one set of 24 shared bilinear heads that each relation may read in either
  argument order, a held-out converse is answered from 12 rows at F1 1.00 (from 4 rows 0.96), against 0.39 for a new
  relation of the same density. Intersections at 0.74 and unions at 0.91, as in `heads` (0.75, 0.91).
- **Converse is found with no converse trained.** In `plain` (no converse among the training relations) the
  held-out converse is still answered at 1.00 from 12 rows (0.87 from 4). It comes from the form, as `roles` did in
  relation overlap v1.
- **Training finds which trained relations are converses, untold.** In `meta`, the trained code of each trained
  converse lies within 7–8% (relative distance) of its base relation's code with the two weight vectors exchanged.
  Nothing in training says which relation is whose converse.
- **Intersection stays under the bar** (0.69–0.79 by seed, gain 0.56–0.65 in every seed), as in every arm so far.

## Reads

Seed means; target / matched control.

| Arm, world | Converse full | k = 4 | k = 12 | Intersection full | k = 4 | k = 12 | Union full | k = 4 | k = 12 |
|---|---|---|---|---|---|---|---|---|---|
| `twoway` meta | 1.00 / 0.50 | 0.96 / 0.31 | 1.00 / 0.39 | 0.91 / 0.25 | 0.55 / 0.09 | 0.74 / 0.14 | 0.95 / 0.62 | 0.85 / 0.46 | 0.91 / 0.53 |
| `twoway` plain | 1.00 / 0.55 | 0.87 / 0.34 | 1.00 / 0.44 | 0.79 / 0.30 | 0.43 / 0.09 | 0.59 / 0.20 | 0.86 / 0.68 | 0.75 / 0.50 | 0.82 / 0.57 |
| `heads` meta | 0.44 / 0.44 | 0.32 / 0.32 | 0.38 / 0.37 | 0.83 / 0.19 | 0.58 / 0.08 | 0.75 / 0.13 | 0.93 / 0.57 | 0.86 / 0.47 | 0.91 / 0.51 |
| `heads` plain | 0.46 / 0.46 | 0.32 / 0.33 | 0.39 / 0.39 | 0.76 / 0.20 | 0.52 / 0.10 | 0.64 / 0.15 | 0.85 / 0.59 | 0.79 / 0.46 | 0.83 / 0.52 |

- Training F1 1.00 in every fit. `representable` (full ≥ 0.95): converse and union in `twoway` `meta`.
- Swap check (construction): each base relation's exchanged code reads its transpose at F1 1.00 in all seeds.
- `copy` (best start, not fitted) is 0.00 for converses: the exchanged code is not among the starts, so the fit
  moves to it from a trained code.
- **Overlap in training helps intersection and union** (`meta` 0.74 and 0.91 against `plain` 0.59 and 0.82), under
  the rule's `learned from overlap` bar because `plain` is `partial` and `discovered` respectively.
- Average precision at k = 12: converse 1.00 against 0.32, intersection 0.83 against 0.09.

## Interpretation

- **[evidence]** A relation space in which (a) features are shared by all relations and (b) each relation chooses in
  which argument order it reads each feature holds converse, intersection and union of trained relations within
  reach of a few rows. Role-heads v1 (same night) shows (a) is what intersection and union need: relation-specific
  argument maps before the heads keep converse and lose intersection (0.30) and union (0.63).
- **[evidence]** The overlap is held internally. Converse pairs among trained relations end up as exchanged codes
  without being told (7–8% apart), and relation overlap v1's post hoc read found intersection and union held as
  one code operation in the same kind of head space.
- **[judgement for the user]** This builds in that a pair can be read in either order, feature by feature. It does
  not build in any converse relation, or which relations are converses: those are learned. Whether reading both
  orders counts as hard-coding transpose is the user's call. A relation over k arguments would generalise this to
  reading features under any assignment of arguments to slots.

## Limits

- One synthetic family, 48 entities, 40 relations, singleton queries, four seeds. The code fit starts from trained
  codes.
- Intersection is under 0.80 in every arm so far; its targets are sparse (about 2 answers per row).
- `twoway`'s code is 49 numbers against `heads`' 25.

## Next step

The user's. Options: run `twoway` on the split code family fixture (as [role-heads family v1](relation-roleheads-family-v1.md)
does for `roleheads`); compositions (`grandparent`) as the next overlap, which no single-hop scorer here can hold
without a hop; minibatched training on a stream of relations for breadth.

## Computation

`reports/relation-twoway-v1-runtime.json`: 1,244 s wall on 3 workers (shared CPU), 16 fits; summed worker CPU training
1,446 s and code fits 1,350 s. 57,624 shared parameters in both arms. One smoke run before freezing (4 fits, 300
updates).
