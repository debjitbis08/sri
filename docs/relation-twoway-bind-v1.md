# Binding a new context to two-way and bank states v1 (contract)

2026-11-22. Frozen when committed with `experiments/relation_twoway_bind.py`. Ninth study of the night the user
delegated. No shared parameter is trained; only a new context's table.

## Background

- **[read, two-way family confirmation v1]** With `twoway`, a `child` never taught on contexts 4–7 is answered there
  (0.94–1.00). Those contexts' tables were trained jointly with everything else on their told relations.
- **[read, split code states post hoc]** In the split code line a new context bound by fitting only its table, with
  `child` and `near` never told, ranks the withheld `child` right and scores it wrong; `near` returns only the `step`
  neighbour.
- **[derived]** If `child`'s scores follow `parent` reversed on any table (two-way family: agreement 0.98–1.00 on
  jointly trained tables), they should on a table fitted afterwards too, unless the fitted table leaves the region
  where `child`'s code and `parent`'s exchanged code agree.

## Question

When a new context is bound by fitting only its table to the five told relations, with every shared parameter and
relation code frozen, are the never-told `child` and `near` answered on it?

## Setup

- States: two-way heads family v1 (`twoway` and `linear`, seeds 492–495) and its confirmation (`twoway`, seeds
  500–503): 12 states.
- New table: 86 × 96, Gaussian initialisation scaled to the trained tables' mean code norm (seed 9000 + state seed).
  Loss: the balanced singleton loss over the new context's rows of `parent`, `owns`, `made-in`, `step`, `flip`.
  Adam 10⁻² with cosine decay, 3,000 updates.
- Reads at threshold 0 on the new table: told relations, `child`, `near` (F1 over rows with an answer, empty-answer
  rejection, ranked first), converse agreement of `child` with `parent` reversed.

## Readings (fixed before the run)

Per arm, over its states (8 for `twoway`, 4 for `linear`):

- `placed`: told relations' mean F1 ≥ 0.98 in at least three quarters of the states.
- `child answered`: `child` F1 ≥ 0.90 in at least three quarters of the states.
- `near answered`: `near` F1 ≥ 0.90 in at least three quarters of the states.

**Expected [hypothesis].** `twoway` placed and `child` answered; `linear` placed, `child` not answered.

## Prior work, scaling

As two-way heads family v1. Binding costs O(T · H n² d) for one context with everything else frozen; it is the
membership-only fold-in of the set operator line, in a table of its own.

## Computation

`reports/relation-twoway-bind-v1-runtime.json`. Before freezing: one 60-update timing of two binds (reads seen:
training had not converged; nothing chosen from them).
