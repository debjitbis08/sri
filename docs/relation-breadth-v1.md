# Relation breadth v1: do more training relations make a frozen relation code space general? (contract)

2026-11-22. Frozen when committed with `experiments/relation_breadth.py`. Second study of the night the user
delegated ("Run as many studies you can by morning"), towards their aim of "a structure capable of representing any
relation" in which "a model should be able to learn such representations" with relation-level overlap. Design
choices are mine.

## Background

- **[read, relation overlap v1, `mlp` arm, partial run]** After training on 40 relations, a frozen MLP scorer with a
  new code fitted on all rows reaches F1 ≈ 0.4 on held-out converses and on new relations of the same family alike.
  A code space trained on 40 relations represents those 40, not the family. (The full v1 results are in
  [its results document](relation-overlap-v1-results.md).)
- **[derived]** Family relations ({z_iᵀ W z_j > t}, W ∈ ℝ^{8×8}) have 65 degrees of freedom. With a code of m = 24
  the `linear` arm reaches a 24-dimensional slice of W at most; at m = 72 every W is reachable if the entity codes
  carry z (a bilinear model with codes holding z represents the whole family).
- **[derived]** When the code space spans the family, any family relation, the converse of a base relation included,
  is pinned down by enough rows without any overlap: 65 unknowns against 48 k labels, so k = 2 is already
  overdetermined in count. Overlap with a trained relation can only add something where the rows do not pin the
  relation down, which is why k = 1 and 2 are read here.

## Questions

1. **Breadth.** Does training on more relations (40, 160, 640) make new relations of the same family reachable by a
   code alone, with every shared parameter frozen?
2. **Overlap at small support.** When the support is too small to pin a relation down (k = 1, 2), is a converse,
   intersection or union of trained relations found better than a new relation of the same density, and more so
   when the training relations had overlaps (`meta`) than when they did not (`plain`)?

## Prior work

As [relation overlap v1](relation-overlap-v1.md#prior-work) and the shared survey
[section](prior-work.md#relation-overlap-and-relation-patterns-2026-11-22). Added here:

- **[familiar]** Meta-learning over many tasks: a shared representation learned from many related tasks is what
  makes few-shot adaptation of a small head possible (ANIL-style "feature reuse"; MAML-family results). The relation
  code fitted with a frozen scorer is a small head over shared features, and the number of training relations is
  the number of tasks.
- **[familiar]** Multi-task subspace learning: with t tasks drawn from a k-dimensional family, a shared subspace is
  identifiable once t is well above k; below that the learned subspace only covers the training tasks. **[derived]**
  Here k ≈ 65, so 40 relations are below, 160 and 640 above.
- **Expected [hypothesis].** Breadth makes controls reachable at m = 72 in `linear` (the family is bilinear) and
  helps less at m = 24. If the space becomes general, overlap targets gain little at k ≥ 4, since the rows alone
  pin them down. At k = 1, 2 a converse is no easier than any family relation unless the space has learned to
  prefer codes near trained relations' transforms, which nothing in training asks for.

**Cheaper alternative.** The analytical answer for `linear` at m = 72 with perfect entity codes is known (the family
is bilinear), so only the learned case is run.

**What the study adds.** A measurement, on this fixture, of how many training relations a frozen code space needs
before new relations are reachable, and whether overlap with trained relations then helps at small support.

## Setup

Unchanged from relation overlap v1 except where stated: same family world construction, training, loss, scorers
and code fit (4 restarts from the trained codes and zero, Adam at 0.05 for 200 updates).

- **Scale s ∈ {1, 4, 16}.** 16 s base relations at density 0.2; `meta` adds the converses of base 0 … 8 s − 1 and the
  intersections and unions of 8 s random pairs each (40 s relations). `plain` replaces each derived relation with a
  new family relation at its density.
- **Targets**, per world: converses of 4 base relations whose converse is not trained, intersections and unions of 4
  new pairs each, and a matched control (new family relation at the same density) for each.
- **Arms:** `linear` and `heads` at m = 24 and m = 72. `mlp` and `roles` are left out by cost (0.3 s per update at
  40 relations on one thread; 640 relations would be 16 times that).
- **Support:** k ∈ {1, 2, 4, 12} complete rows, read on the other rows; `full` fits all rows.
- Fresh seeds 476–479. 96 fits (72 after the amendment below).

## Amendment, 2026-11-22 04:55 (cost), before any target was read

The run was started at `dccf025` and stopped after 5 fits (`linear`, m = 24, s = 16): each took about 47 minutes of
wall time on a shared CPU, so the 32 fits at s = 16 could not finish by morning. Only their training F1 was looked
at (0.72–0.74, below `fits`). Change: **s = 16 is run for `heads` at m = 72 only** (`heads` is the cheaper arm, and
m = 72 is the size at which the family is reachable); every other arm and size is run at s = 1 and 4, and
`breadth helps` compares the largest scale run with s = 1. The 5 stopped fits are kept in
`runs/relation-breadth-v1/outside-readings/` and reported outside the readings. 72 fits.

## Readings (fixed before the run)

Per arm, m, s and world unless stated:

- `fits`: training micro F1 ≥ 0.98 in 3 of 4 seeds.
- `general`: mean `full` F1 over the three control types ≥ 0.95 (new relations reachable by a code).
- `breadth helps` (per arm, m, world): mean control F1 at k = 12 at the largest scale run at least 0.10 above s = 1.
- `discovered` (per type and k): as v1: F1 ≥ 0.80 and gain over the matched control ≥ 0.20 (seed means), gain > 0.10
  in 3 of 4 seeds, read only where `fits`.
- `overlap used` (per type, k, s): gain in `meta` exceeds gain in `plain` by ≥ 0.10 (seed means), in 3 of 4 seeds.

## Scaling

Training cost grows linearly in the number of relations (full batch, O(R n² d) for `linear` scores, O(m n² d + R m n²)
for `heads`); a stream of relations with minibatches would hold the per-update cost fixed. The code fit scores every
trained code once to choose the starts, linear in R; a learned encoder would replace it. Storage per relation is one
code of m numbers.

## Computation

`reports/relation-breadth-v1-runtime.json`: wall and CPU seconds by phase, updates, code-fit updates, peak RSS. The
smoke run (seed 476, s ∈ {1, 4}, 300 updates) is the only run before freezing; nothing was chosen from its reads.
