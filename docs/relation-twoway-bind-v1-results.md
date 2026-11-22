# Binding a new context to two-way and bank states v1 (results)

2026-11-22. Results of the [frozen contract](relation-twoway-bind-v1.md) at `d3bc683`. Reports:
`reports/relation-twoway-bind-v1.json`, `-summary.json`, `-runtime.json`. 12 saved states; only a new table trained.

## Headline

| Reading | `twoway` (8 states) | `linear` (4 states) |
|---|---|---|
| `placed` | yes (told relations 1.00 in every state) | yes (1.00) |
| `child answered` | **no**: 0.61–0.94 (mean 0.81; 2 of 8 at 0.90) | no: 0.02–0.12 |
| `near answered` | no: 0.47–0.95 (2 of 8) | no: 0.46–0.55 |

- **On a table bound afterwards the direction transfers and the scale does not.** With `twoway`, every true parent is
  ranked first on the new table (0.96–1.00 of queries), and `child`'s scores follow `parent` reversed (agreement
  0.91–0.99), but at threshold 0 the answers are partial and empty-answer rejection varies (0–1.00 by state). This
  is the split code line's pattern on its bound tables (ranked right, scored wrong), now with the direction solved.
- **On jointly trained tables `twoway` answered** (confirmation: 0.94–1.00). The difference is that a bound table
  is fitted only to the told relations: nothing in its fit holds the scale of the relations it was not told.
- `linear` does not transfer at all here (ranked first ≤ 0.21), as on its jointly trained tables.

## Reads

| Read, new table | `twoway` by state | `linear` by state |
|---|---|---|
| Told relations F1 | 1.00 (all 8) | 1.00 (all 4) |
| `child` F1 | 0.78, 0.71, 0.78, 0.94, 0.61, 0.94, 0.88, 0.83 | 0.02, 0.08, 0.08, 0.12 |
| `child` empty-answer rejection | 1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0 | 0 |
| `child` ranked first | 1.00 (7), 0.96 | 0.00–0.21 |
| Converse agreement | 0.91–0.99 | 0.12–0.50 |
| `near` F1 | 0.91, 0.47, 0.72, 0.95, 0.78, 0.64, 0.64, 0.54 | 0.46–0.55 |

States: seeds 492–495 then 500–503 for `twoway`; 492–495 for `linear`.

## Interpretation

- **[evidence]** The two-way structure fixes which way the untold hop points on any table (ranking and agreement),
  including one bound afterwards. Whether it is answered there depends on the score scale on that table, which only
  joint training held.
- **[hypothesis]** A per-relation calibration (score relative to the context's own score distribution, as the
  norm-relative decoder of the set operator line) or binding with a term that keeps scores on the scale of the trained
  tables would close the gap. Not tested.

## Limits

12 states, one bind per state, 3,000 updates, singleton queries.

## Computation

`reports/relation-twoway-bind-v1-runtime.json`: 167 s wall on 3 workers, summed CPU 423 s, 36,000 updates.
