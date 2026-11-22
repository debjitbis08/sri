# Two-way heads on the withheld-child fixture: threshold-0 confirmation v1 (contract)

2026-11-22. Frozen when committed with `experiments/relation_twoway_family_confirm.py`. Eighth study of the night
the user delegated.

## Background

- **[read, two-way heads family v1, seeds 492–495]** By its frozen reading (the threshold rule of threshold rule v1,
  per relation the lowest grid threshold keeping contexts 0–3 at their best F1) the withheld `child` is not
  answered (F1 0.05–0.35; the rule chose −4.5 to −5.5 and empty-answer rejection fell to 0). At threshold 0, read in
  the same run but not a reading, `child` on contexts 4–7 is at 0.89, 0.99, 1.00, 0.99 with rejection 1.00, every
  true parent ranked first, and `near` at 1.00 in every seed. The `linear` arm trained the same way is at 0.02–0.05.
- **[read, threshold rule v1, limits]** The lowest equally good threshold has no margin on the false side by
  construction. On the line's bank it repaired a scale shift; with `twoway` there is no shift to repair, and the
  rule only lowers the bar.
- Found after the run on seeds 492–495; this contract fixes threshold 0 before a run on fresh seeds.

## Question

On fresh seeds, is the withheld `child` (and `near`) answered on contexts 4–7 at threshold 0 by the two-way
structure?

## Setup

`twoway` of [two-way heads family v1](relation-twoway-family-v1.md), unchanged (runner imported). Fresh seeds
500–503, 4 fits. The threshold rule is still computed and reported, as context.

## Readings (fixed before the run)

- `fits`: mean taught F1 on contexts 0–3 at threshold 0 ≥ 0.98 in 3 of 4 seeds.
- `answered`: withheld `child` F1 on contexts 4–7 at threshold 0 ≥ 0.90 in 3 of 4 seeds.
- `child rejection`: withheld `child` empty-answer rejection at threshold 0 ≥ 0.95 (seed mean).
- `near answered`: withheld `near` F1 at threshold 0 ≥ 0.90 in 3 of 4 seeds.
- `no cost on told`: told relations on contexts 4–7 at threshold 0, mean F1 ≥ 0.98.

## Prior work, scaling, computation

As two-way heads family v1. Report `reports/relation-twoway-family-confirm-v1-runtime.json`. No smoke run (the
runner is the earlier one).
