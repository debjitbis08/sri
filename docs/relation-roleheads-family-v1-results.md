# Role-heads on the withheld-child fixture v1 (results)

2026-11-22. Results of the [frozen contract](relation-roleheads-family-v1.md) at `6ab4f70`. Reports:
`reports/relation-roleheads-family-v1.json`, `-summary.json`, `-runtime.json`; states in
`runs/relation-roleheads-family-v1/`. Seeds 484–487.

## Headline

| Reading | `roleheads` | `heads` | `linear` |
|---|---|---|---|
| `fits` | yes (0.99) | yes (1.00) | yes (1.00) |
| `answered` (threshold rule) | no: 0.40 (0.13, 0.72, 0.05, 0.70) | no: 0.06 | no: 0.05 |
| `roleheads above linear` | **yes** (4 of 4 seeds) | | |
| `near answered` | no: 0.34 | no: 0.18 | no: 0.13 |

- **Two seeds of four transfer, two do not.** Where `child`'s code lies near `parent`'s swapped code (relative
  distance 0.44 and 0.48), the withheld `child` is answered at 0.72 and 0.70, ranked first 0.93 and 0.84, converse
  agreement 0.90 and 0.87. Where it does not (1.14, 1.17), 0.13 and 0.05. Nothing in training chooses between the two.
- **The threshold is not the issue here**: at threshold 0 the values are about the same (0.19, 0.74, 0.08, 0.71).
- **Shared heads and the bank do not transfer at all** (ranked first ≤ 0.27), as in two-way family v1's `linear`.
- Compared with [two-way family v1](relation-twoway-family-v1-results.md) and its
  [confirmation](relation-twoway-family-confirm-v1-results.md) (withheld `child` 0.94–1.00 at threshold 0, every seed),
  `roleheads` reaches the converse in some seeds and `twoway` in all of them.

## Interpretation

- **[evidence]** Learned continuous role vectors make the converse reachable but training does not reliably land
  there; reading shared features in either order (`twoway`) does, in every seed tried (8 of 8 across the two family
  studies).
- **[evidence]** On this fixture, with singleton training, neither shared heads nor the bank carry `child` to the
  untaught contexts.

## Limits

Four seeds; `roleheads` at 16 heads and token width 32 (cut for CPU); singleton queries.

## Computation

`reports/relation-roleheads-family-v1-runtime.json`: 5,105 s wall on 3 workers (shared CPU), 12 fits, summed worker
CPU 13,872 s (`roleheads` about 53 minutes of training per fit under load). Shared parameters: `roleheads` 44,048,
`heads` 147,472, `linear` 36,864.
