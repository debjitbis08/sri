# Relation role-heads v1: one structure for converse, intersection and union (contract)

2026-11-22. Frozen when committed with `experiments/relation_roleheads.py`. Third study of the night the user
delegated. Design choices are mine.

## Background

[Relation overlap v1](relation-overlap-v1-results.md) (seeds 472–475):

- **[read]** Shared bilinear heads (`heads`) and the bank (`linear`) reach intersections and unions of trained
  relations from 12 rows (intersection 0.77 and 0.75 against 0.12 and 0.16 for matched new relations; union 0.91
  and 0.91 against 0.52 and 0.56), and do not reach converses (0.37 and 0.43, equal to their controls).
- **[read]** Role-tagged arguments pooled by sum (`roles`) reach converses (0.85 against 0.35; 0.76 in `plain`) and
  not intersections (0.26). It does not fit its training relations (0.94 `meta`, 0.83 `plain`), so the frozen rule
  does not read it.
- **[read, selection probe on seed 480, training F1 only]** Putting `roles`' ReLU token (role added before the ReLU)
  under symmetric heads stalls at training F1 0.92 after 1,500 updates; a linear role-dependent token
  t(e, u) = (A₀ + Σ_l u_l A_l) e reaches 0.987 at 1,500 updates. The linear token is the one frozen here.

## Question

Does one structure, role-dependent linear argument tokens read by shared heads symmetric in their two slots, fit its
training relations and reach all three of converse, intersection and union from a few rows with every shared
parameter frozen?

## Prior work

As [relation overlap v1](relation-overlap-v1.md#prior-work). The structure is a neural tensor network
(Socher et al. 2013) with shared heads and argument-role maps: e_iᵀ A(a)ᵀ S_h A(b) e_j, a bilinear form per head
whose two argument maps come from the relation's role vectors **[derived]**. With S_h symmetric, swapping a and b
transposes every head, so the converse of any relation is exactly one point of its code space **[derived]**. The
symmetry of S_h is a constraint of the same kind as `roles`' sum pooling: argument slots have no fixed positions and
the relation code assigns roles. No converse operation is given, and nothing tells a fit to swap.

**Expected [hypothesis].** Fits like `heads`; converse discovered as in `roles`; intersection and union as in `heads`.
A failure on converse would say the code fit does not find the swap point from the trained codes (search), since
the swap check below shows it exists.

## Setup

Relation overlap v1's family world, targets, controls, training (full batch, balanced loss, Adam 10⁻² with cosine
decay, 4,000 updates) and code fit (best 4 of the trained codes and zero, 200 updates at 0.05), unchanged.

| Arm | Code | Score |
|---|---|---|
| `roleheads` | w ∈ ℝ²⁴, a, b ∈ ℝ⁸, bias (41 numbers) | Σ_h w_h σ(t(E_i, a)ᵀ S_h t(E_j, b) + c_h) + bias, t(e, u) = (A₀ + Σ_l u_l A_l) e, S_h = B_h + B_hᵀ, 24 heads, token width 48 |
| `heads` | as v1 (25 numbers) | as v1 |
| `linear` | as v1 (25 numbers) | as v1 |

`roles` and `mlp` are not rerun (cost); their v1 values are context from other seeds. The code of `roleheads` is
larger (41 against 25 numbers); a larger code makes a few-row fit less determined, not more, so it works against
the arm.

**Swap check** (construction, not a finding): for each trained base relation in `meta`, its trained code with a and
b exchanged, read on its transpose. It should equal that relation's training F1.

Fresh seeds 480–483. 24 fits.

## Readings (fixed before the run)

As relation overlap v1 (`fits`, `representable`, `discovered`, `partial`, `learned from overlap`), per arm and world.
Added: `all three` (per arm, world): converse, intersection and union each `discovered` or `partial`, with converse
`discovered`.

## Scaling

Per relation the tokens cost O(Q d h) to form the role maps and O(n d h) to apply; the heads cost O(H n h²) per
source for all candidates. Storage: shared O(Q d h + H h²), code 2Q + H + 1 per relation. Same limits as v1 (full
batch over n² pairs; multi-start linear in relations; singleton queries).

## Computation

`reports/relation-roleheads-v1-runtime.json`. The two selection probes (1,500 updates each on seed 480, training
F1 only) took about 6 and 4.5 minutes of one CPU thread under load.
