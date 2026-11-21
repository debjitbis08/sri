# Relation two-way heads v1: shared features read in both argument orders (contract)

2026-11-22. Frozen when committed with `experiments/relation_twoway.py`. Fifth study of the night the user
delegated. Design choices are mine.

## Background

- **[read, relation overlap v1]** Shared bilinear heads (`heads`) reach intersections and unions of trained relations
  from 12 rows (0.77, 0.91) and do not reach converses (0.37, equal to control). Their codes hold intersection and
  union as one learned operation (post hoc: zero-shot 0.87 and 0.94).
- **[read, role-heads v1, first seed of four, seed 480]** Role-dependent argument maps before shared heads reach
  converses (12 rows 0.89 against 0.39) and lose intersection and union (0.40, 0.66). **[derived]** The role maps
  make each relation's features its own, so an intersection of two relations with different role vectors is no
  longer a weighted sum of shared features.

## Question

Does keeping one set of shared features, and letting each relation read them in both argument orders, give converse,
intersection and union together?

## Prior work

As [relation overlap v1](relation-overlap-v1.md#prior-work). Reading the pair in both orders resembles adding
reciprocal relations in KB completion (Lacroix, Usunier and Obozinski 2018 add a reciprocal triple per fact) and
SimplE's averaging of a relation and its inverse embedding (Kazemi and Poole 2018) **[familiar]**. Those tie a
relation to its own reciprocal by construction; here each relation has two free weight vectors over shared heads,
and nothing ties any relation to another. **[derived]** Exchanging a code's two vectors transposes its scores
exactly, so converse is one point of every relation's code space, as in `roles` and `roleheads`.

Whether this counts as building in transpose is for the user to judge: it makes argument order a learned choice of
the relation (which order each feature is read in), as the symmetric heads of role-heads do.

**Expected [hypothesis].** Intersection and union as `heads`; converse discovered from 12 rows, since the target's
code is the exchange of a trained code, which the multi-start reaches only by fitting (the exchanged code is not
among the starts).

## Setup

Relation overlap v1's world, targets, controls, training and code fit unchanged.

| Arm | Code | Score |
|---|---|---|
| `twoway` | w, v ∈ ℝ²⁴, bias (49 numbers) | Σ_h w_h G_h(i, j) + v_h G_h(j, i) + bias, G_h(i, j) = σ(E_jᵀ B_h E_i + b_h), 24 heads |
| `heads` | w ∈ ℝ²⁴, bias | Σ_h w_h G_h(i, j) + bias |

Construction reads (not findings): each base relation's exchanged code read on its transpose; in `meta`, the relative
distance of each trained converse code from its base relation's exchanged code.

Fresh seeds 488–491. 16 fits.

## Readings (fixed before the run)

As relation overlap v1 (`fits`, `representable`, `discovered`, `partial`, `learned from overlap`), plus `all three`
as in role-heads v1 (converse `discovered`, intersection and union `discovered` or `partial`).

## Scaling

As `heads`: shared O(H d²), code 2H + 1 per relation, scoring all candidates O(H n d) per source with the source's
head vectors cached, twice for the two orders.

## Computation

`reports/relation-twoway-v1-runtime.json`. Before freezing: one smoke run (seed 488, 300 updates, 4 fits); nothing was
chosen from it.
