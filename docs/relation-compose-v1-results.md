# Relation composition v1 (results)

2026-11-22. Results of the [frozen contract](relation-compose-v1.md) at `6eabee5`. Reports:
`reports/relation-compose-v1.json`, `-summary.json`, `-runtime.json`; states in `runs/relation-compose-v1/`. Seeds
496–499. Design choices were mine, delegated by the user overnight.

## Headline

| Arm | Fits | Composition | Converse |
|---|---|---|---|
| `twoway` | yes / yes | no / no | **discovered** / **discovered** |
| `heads` | yes / yes | no / no | no / no |
| `linear` | yes / yes | no / no | no / no |

- **A composition is not reachable as one relation code in any arm.** A held-out composition of two trained relations
  gets the same F1 as a new relation of the same density, from all rows (0.26–0.31 against 0.25–0.32) and from 12 rows
  (0.19–0.23 against 0.18–0.24), in both worlds. Training on 16 other compositions changes nothing.
- **Against my prediction** (partly reached). The derivation that a sparse composition is close to a bilinear form
  was wrong for these spaces, or the closeness is too weak to matter.
- **Converse holds in the sparse world**: `twoway` 0.99 from 12 rows (0.77–0.81 from 4) against 0.15–0.16.

## Reads

Seed means, target / control.

| Arm, world | Compose full | k = 4 | k = 12 | Converse full | k = 4 | k = 12 |
|---|---|---|---|---|---|---|
| `twoway` meta | 0.31 / 0.30 | 0.13 / 0.15 | 0.21 / 0.20 | 1.00 / 0.24 | 0.81 / 0.11 | 0.99 / 0.15 |
| `twoway` plain | 0.29 / 0.32 | 0.13 / 0.16 | 0.20 / 0.23 | 1.00 / 0.25 | 0.77 / 0.10 | 0.99 / 0.16 |
| `heads` meta | 0.26 / 0.25 | 0.14 / 0.15 | 0.19 / 0.18 | 0.18 / 0.19 | 0.11 / 0.11 | 0.14 / 0.13 |
| `heads` plain | 0.25 / 0.25 | 0.14 / 0.15 | 0.19 / 0.19 | 0.20 / 0.19 | 0.11 / 0.10 | 0.15 / 0.14 |
| `linear` meta | 0.31 / 0.28 | 0.16 / 0.15 | 0.23 / 0.20 | 0.23 / 0.22 | 0.10 / 0.11 | 0.17 / 0.16 |
| `linear` plain | 0.28 / 0.29 | 0.16 / 0.17 | 0.21 / 0.24 | 0.24 / 0.23 | 0.11 / 0.12 | 0.18 / 0.17 |

Training F1 0.999–1.00 in every fit. In this sparser world new relations of the family are reached even less than
in relation overlap v1 (controls 0.10–0.32).

## Interpretation

- **[evidence]** The single-code relation spaces tested tonight hold overlaps that are pointwise in the pair
  (converse, intersection, union) and do not hold composition, which needs a sum over a middle entity. This agrees
  with how knowledge-base embeddings handle composition (a product of relation operators, a hop) **[familiar]**.
- **[hypothesis]** Composition belongs to applying relations in turn, as the split code line's set hops do (chains
  were exact there under re-encoding). A relation space for the line then needs both: a shared-feature, two-order
  code space for the pointwise overlaps, and hops for composition.

## Limits

One sparse family, 48 entities, four seeds; composition of exactly two relations; no hop arm was run.

## Next step

The user's.

## Computation

`reports/relation-compose-v1-runtime.json`: 1,015 s wall on 3 workers (shared CPU), 24 fits; summed worker CPU
training 1,719 s and code fits 839 s. One smoke run before freezing.
