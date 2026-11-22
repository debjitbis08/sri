# Two-way heads on the withheld-child fixture v1 (contract)

2026-11-22. Frozen when committed with `experiments/relation_twoway_family.py`. Sixth study of the night the user
delegated. Design choices are mine.

## Background

- **[read, relation two-way heads v1]** Shared heads read by each relation in either argument order reach held-out
  converses from 4–12 rows (0.96–1.00), and training places trained converse codes within 7–8% of the exchanged
  code of their base relation, untold.
- **[read]** On the split code line's fixture the line's bank answers a withheld `child` at 0.75 under the lowest
  taught-exact threshold ([threshold rule v1](set-split-threshold-rule-v1-results.md)).
- **[derived]** If training places `child`'s code at `parent`'s exchanged code, `child` is answered on every context
  where `parent` is, since the exchange transposes the scores on every table.

## Question

With `child` and `near` taught on contexts 0–3 only, does the two-way structure answer them on contexts 4–7, and
better than the line's bank trained the same way?

## Setup, evaluation and readings

Those of [role-heads on the withheld-child fixture v1](relation-roleheads-family-v1.md), with arm `twoway`
(16 shared bilinear heads on the 96-dimensional table codes; code w, v ∈ ℝ¹⁶ and a bias; score
Σ_h w_h G_h(i, j) + v_h G_h(j, i) + bias) in place of `roleheads`, and `linear` as the reference. The construction
reads are the exchanged `parent` code read as `child`, and the relative distance of `child`'s code from it. Readings:
`fits`, `answered`, `twoway above linear` (as `roleheads above linear`), `near answered`. Fresh seeds 492–495, 8 fits.

**Expected [hypothesis].** `twoway` answers `child` (distance to the exchanged `parent` small, as for trained
converses in two-way v1). `near` = `step` in both orders is a union with a converse inside one code (w and v both
equal to `step`'s w), so it may be answered too.

## Prior work

As [relation two-way heads v1](relation-twoway-v1.md#prior-work).

## Scaling

As role-heads family v1; the heads cost O(C H n² d) per full-batch update.

## Computation

`reports/relation-twoway-family-v1-runtime.json`. One smoke run before freezing (seed 492, 300 updates); nothing chosen
from it.
