# Two-way heads on the withheld-child fixture: threshold-0 confirmation v1 (results)

2026-11-22. Results of the [frozen contract](relation-twoway-family-confirm-v1.md) at `49f1a76`. Reports:
`reports/relation-twoway-family-confirm-v1.json`, `-summary.json`, `-runtime.json`. Fresh seeds 500–503, `twoway`
only.

## Headline

| Reading | Verdict |
|---|---|
| `fits` | yes (taught contexts 1.00 in every seed) |
| `answered` | **yes**: withheld `child` on contexts 4–7 F1 0.99, 0.94, 1.00, 1.00 |
| `child rejection` | yes: 1.00 |
| `near answered` | **yes**: 1.00 in every seed |
| `no cost on told` | yes: 1.00 |

- **The threshold-0 read of [two-way heads family v1](relation-twoway-family-v1-results.md) replicates on fresh
  seeds.** A `child` relation taught on four contexts and never on four others is answered on the others at the
  trained threshold, with every true parent ranked first and every empty answer rejected; `near` (`step` both ways)
  is answered with both neighbours.
- `child`'s scores on contexts 4–7 correlate with `parent`'s transposed scores at 0.98–1.00. `child`'s code is
  48–85% away from `parent`'s exchanged code, so the agreement does not need the codes to be equal.
- Under the old threshold rule (reported as context) F1 is 0.06–0.20 again: the rule is wrong for this structure.

## Comparison with the line

| | Withheld `child` F1 | Ranked first | `near` |
|---|---|---|---|
| Split code `dense`, threshold rule v1 (seeds 468–471; sets, mapping loss) | 0.75 | 0.93 | 0.45 |
| Line's bank, singleton training (two-way family v1, seeds 492–495) | 0.02 | ≤ 0.11 | ≤ 0.65 |
| `twoway`, threshold 0 (this study, seeds 500–503) | 0.98 | 1.00 | 1.00 |

The rows differ in training (the first row uses set queries and the mapping loss), so the comparison is context;
the arms of two-way family v1 were trained alike.

## Limits

Singleton queries, told tables, four seeds, 16 heads. Sets, chains, binding of a new context and the line's
executor are not read with this structure.

## Computation

`reports/relation-twoway-family-confirm-v1-runtime.json`: 888 s wall on 4 workers (shared CPU), 4 fits, summed
worker CPU 3,395 s.
