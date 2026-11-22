# Relation composition v1: composition as an overlap between relations (contract)

2026-11-22. Frozen when committed with `experiments/relation_compose.py`. Seventh study of the night the user
delegated. Design choices are mine.

## Background

- **[read, relation overlap v1, role-heads v1, two-way heads v1]** Shared-feature relation spaces reach
  intersections and unions of trained relations from a few rows; `twoway` adds converses. Composition (`a` then `b`,
  as `grandparent` = `parent` then `parent`) has not been tested.
- **[derived]** For family relations, the count of middle entities Σ_j a(i, j) b(j, k) is a sum of products of two
  thresholded bilinear forms in z; it is not itself a thresholded bilinear form, but it is close to one when the
  thresholds are sparse. Whether a composition is reachable as one relation code, with no hop, is therefore open.
  The split code line answers compositions by applying operators in turn; this study asks the single-code question
  only.

## Question

Is a composition of two trained relations reachable by a code alone (all rows) and from a few rows, with every shared
parameter frozen, better than a new relation of the same density, and more so when compositions were among the
training relations?

## Prior work

As [relation overlap v1](relation-overlap-v1.md#prior-work). **[familiar]** In KB embedding, composition patterns
are held by multiplication of relation operators (RESCAL path composition, Guu et al. 2015; RotatE's rotation
products), that is by a hop, not by a single learned code. Neural LP and DRUM learn chain rules as products of
relation adjacency matrices.

**Expected [hypothesis].** Compositions partly reached (above control, below the bar) by all three arms; converse as
in two-way v1 (`twoway` only).

## Setup

Relation overlap v1's family world, with base relations at density 0.05 (about 2.4 answers per row). A composition
of base relations a and b: (i, k) iff some j has (i, j) in a and (j, k) in b (density 0.06–0.12).

- `meta` (40 training relations): 16 base, the converses of base 0–7, the compositions of 16 random ordered pairs.
- `plain` (40): 16 base, 24 new family relations at the densities of the `meta` relations they replace.
- Targets: compositions of 4 new ordered pairs; converses of base 8–11; a matched control (new family relation at the
  target's density) for each.
- Arms `twoway`, `heads`, `linear` as in two-way heads v1. Training and code fit as relation overlap v1.
- Fresh seeds 496–499. 24 fits.

## Readings (fixed before the run)

Per arm and world: `fits`, `representable`, `discovered`, `partial`, `learned from overlap` for `compose` and
`converse`, as in relation overlap v1.

## Scaling

As relation overlap v1 and two-way heads v1.

## Computation

`reports/relation-compose-v1-runtime.json`. One smoke run before freezing (seed 496, 300 updates); nothing chosen from
it.
