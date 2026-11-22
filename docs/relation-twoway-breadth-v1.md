# Two-way heads under breadth v1 (contract)

2026-11-22. Frozen when committed with `experiments/relation_twoway_breadth.py`. Tenth study of the night the user
delegated. Design choices are mine.

## Background

- **[read, relation breadth v1]** In `heads` and `linear`, more training relations make new relations more reachable
  and dilute the overlap advantage (intersection from 12 rows 0.91 → 0.54 from 40 to 160 relations in `heads` m = 72);
  converse never beats its control.
- **[read, relation two-way heads v1]** At 40 relations `twoway` reaches converse (1.00), union (0.91) and
  intersection (0.74).

## Question

Does `twoway` keep converse, intersection and union within reach of a few rows when the training relations grow from
40 to 160?

## Setup

Relation breadth v1's worlds and reads at s ∈ {1, 4} (`meta` and `plain`), with `twoway` at 36 heads (code 73
numbers, close to breadth's m = 72). Training and code fit unchanged (runner imported). Fresh seeds 504–507, 16 fits.

## Readings (fixed before the run)

Relation breadth v1's readings for the one arm: `fits`, `general`, `breadth helps`, `discovered` per type and k,
`overlap used`.

**Expected [hypothesis].** Converse discovered at both scales (it is an exchange of a trained code, not diluted by
other relations); intersection and union diluted as in `heads`.

## Prior work, scaling, computation

As relation breadth v1 and two-way heads v1. Report `reports/relation-twoway-breadth-v1-runtime.json`. A 10-update
timing (0.017 s per update at 160 relations) before freezing.
