# Two-way heads on the withheld-child fixture v1 (results)

2026-11-22. Results of the [frozen contract](relation-twoway-family-v1.md) at `6cd217f`. Reports:
`reports/relation-twoway-family-v1.json`, `-summary.json`, `-runtime.json`; states in
`runs/relation-twoway-family-v1/`. Seeds 492–495. Design choices were mine, delegated by the user overnight.

## Headline

| Reading | `twoway` | `linear` |
|---|---|---|
| `fits` | yes (1.00) | yes (1.00) |
| `answered` (threshold rule) | **no**: withheld `child` 0.16 (0.05–0.35) | no: 0.02 |
| `twoway above linear` | yes (0.16 against 0.02, 4 of 4 seeds) | |
| `near answered` (threshold rule) | no: 0.29 | no: 0.17 |

- **By the frozen reading, not answered.** The threshold rule chose −4.5 to −5.5 for `child`, which keeps the taught
  contexts exact and lets false answers in on contexts 4–7 (empty-answer rejection 0).
- **At threshold 0 the withheld `child` is answered.** Read in the same run but not a reading: F1 0.89, 0.99, 1.00,
  0.99 on contexts 4–7 (3 of 4 seeds at 0.90), empty-answer rejection 1.00, every true parent ranked first in every
  seed. The withheld `near` (both directions of `step`) is at 1.00 in every seed. A
  [confirmation on fresh seeds](relation-twoway-family-confirm-v1.md) with threshold 0 fixed beforehand was frozen
  and run the same night.
- **The direction of the untaught hop is solved.** `child`'s scores on contexts 4–7 correlate with `parent`'s
  transposed scores at 0.99 (the line's bank: 0.12–0.37 here, and its hop direction was the gap left by threshold
  rule v1).
- **The line's bank, trained on singleton rows here, does not transfer at all** (ranked first 0.00–0.11), unlike the
  line's own training with sets and the mapping loss (ranked first 0.93). The comparison between arms is on equal
  training; the line's numbers are context.

## Reads

Seed values.

| Read | `twoway` | `linear` |
|---|---|---|
| Taught contexts 0–3, all relations, F1 at 0 | 1.00 | 1.00 |
| Told relations on contexts 4–7, F1 under the rule | 0.98–1.00 | 1.00 |
| Withheld `child`, F1 at threshold 0 | 0.89, 0.99, 1.00, 0.99 | 0.02, 0.05, 0.04, 0.02 |
| Withheld `child`, empty rejection at 0 | 1.00 | 0.00 |
| Withheld `child`, ranked first | 1.00 | 0.00–0.11 |
| Withheld `child`, F1 under the rule | 0.05, 0.16, 0.35, 0.08 | 0.02 |
| `child` threshold chosen by the rule | −5.5 to −4.5 | −9.25 to −8.75 |
| Withheld `near`, F1 at threshold 0 | 1.00 in every seed | 0.13–0.65 |
| Converse agreement, contexts 4–7 | 0.99 | 0.12–0.37 |
| `child` code, relative distance to `parent`'s exchanged code | 0.40–0.68 | |
| `parent`'s exchanged code read as `child` on contexts 4–7 | 0.71–1.00 | |

- `child`'s code is not `parent`'s exchanged code (40–68% apart), but the parts that differ do not matter on any
  table: its scores on the withheld contexts follow `parent` reversed (agreement 0.99).
- `near` is answered with both neighbours, the failure of every earlier arm in the line
  ([split code states post hoc](set-split-code-states-posthoc.md): the backward neighbour never supplied).

## Interpretation

- **[evidence]** A relation structure in which each relation reads shared pair features in either argument order
  carries `child` as the converse of `parent` to contexts where `child` was never taught, and `near` as `step` in both
  directions, at the trained threshold.
- **[evidence]** The threshold rule fixed in the contract was the wrong instrument here. It was designed for the
  line's score-scale shift on untaught contexts; with no shift to repair it only lowers the bar. This is my design
  error; the confirmation run fixes threshold 0 beforehand.
- **[hypothesis]** The bank fails here because singleton training gives it nothing that ties `child`'s mixing row to
  `parent`'s; the line's set queries and mapping loss gave it partial transfer (0.75). Not tested.

## Limits

- Singleton queries only; the line's set queries, chains and executor are not read. Fully told tables (no binding of
  a new context). Four seeds. The threshold-0 numbers are a read found after the run.

## Next step

[Confirmation on fresh seeds](relation-twoway-family-confirm-v1.md) (frozen and run the same night). After that the
user's.

## Computation

`reports/relation-twoway-family-v1-runtime.json`: 1,877 s wall on 3 workers (shared CPU), 8 fits, summed worker CPU
4,856 s; `twoway` about 1,000 s of training per fit, `linear` about 400 s. One smoke run before freezing.
