# Role-heads on the withheld-child fixture v1 (contract)

2026-11-22. Frozen when committed with `experiments/relation_roleheads_family.py`. Fourth study of the night the
user delegated. It takes the role-heads structure ([role-heads v1](relation-roleheads-v1.md)) back to the problem that
started the night: in the split code line a `child` taught in some contexts and never in others is ranked right and
only partly answered there ([threshold rule v1](set-split-threshold-rule-v1-results.md): F1 0.75 under the lowest
taught-exact threshold). Design choices are mine.

## Background

- **[read]** Split code line, `dense` arm: withheld `child` on contexts 4–7 F1 0.75 (0.59–0.87), ranked first 0.93;
  its operator is not the transpose of `parent`'s (2026-11-22 post hoc: R² 0.12–0.33 on withheld contexts).
- **[read, relation overlap v1]** A structure in which exchanging the arguments is a move inside the relation code
  (`roles`) reaches held-out converses from few rows; the bilinear bank does not.
- **[derived]** In `roleheads`, `parent`'s code with its two role vectors exchanged scores every pair as `parent`
  does reversed, on every table. If training puts `child`'s code at that point, the withheld `child` is answered on
  every context where `parent` is. Nothing in training asks for that point; any code that answers `child` on
  contexts 0–3 is equally good there.

## Question

With `child` and `near` taught on contexts 0–3 only, does the role-heads structure answer them on contexts 4–7, and
better than the line's bank trained the same way?

## Prior work

As [relation overlap v1](relation-overlap-v1.md#prior-work) and [role-heads v1](relation-roleheads-v1.md#prior-work).
The fixture and the threshold rule are those of [split code threshold rule v1](set-split-threshold-rule-v1.md).

**Expected [hypothesis].** `linear` near its line value; `roleheads` above it if `child`'s code lands near the
exchanged `parent` code, which the read `child code distance to exchanged parent` measures. `near` (both directions
of `step`) needs a union with a converse, so it is the harder read.

## Setup

- **Fixture.** The family fixture's seven structural relations (`parent`, `child`, `owns`, `made-in`, `step`,
  `flip`, `near`) on 86 entities, 8 contexts, one table of entity codes (d = 96) per context, relation codes shared by
  all contexts. Contexts 0–3 taught all seven relations, contexts 4–7 never taught `child` or `near`.
- **Training (all arms).** Singleton rows: every source in a relation's domain against all 86 candidates of its
  context, full batch over the taught (context, relation) rows, balanced loss per relation, Adam 10⁻² with cosine
  decay, 3,000 updates. This differs from the line's set queries and mapping loss; the `linear` arm is the line's
  model trained this way, so the comparison between arms is the reading, not the line's numbers.
- **Arms.**

| Arm | Relation code | Shared |
|---|---|---|
| `linear` | K = 4 mixing weights and a bias (the split code model) | bank B ∈ ℝ^{4×96×96} |
| `heads` | 16 head weights and a bias | 16 bilinear heads on the 96-dimensional codes |
| `roleheads` | 16 head weights, role vectors a, b ∈ ℝ⁸, bias | tokens t(e, u) = (A₀ + Σ_l u_l A_l) e of width 32, 16 heads S_h = B_h + B_hᵀ |

The `roleheads` width (16 heads, tokens 32) is below role-heads v1's (24, 48) to fit the night's CPU: 0.82 s per
update at 24/48 would not finish. Fresh seeds 484–487, 12 fits.

## Evaluation

Singleton queries per relation and context: F1 over source rows with an answer, empty-answer rejection, and the
share of rows with every answer scored above every non-answer (ranked first). Two thresholds: 0, and the threshold
rule of threshold rule v1 (per relation, the lowest grid value in −10 … 10, step 0.25, at which the mean F1 over
contexts 0–3 is at its maximum), fixed here before the run. Converse agreement: correlation of `child`'s scores with
`parent`'s transposed scores over pairs of people on contexts 4–7. For `roleheads`, two construction reads: the
exchanged `parent` code read as `child` on contexts 4–7, and the relative distance of `child`'s code from it.

## Readings (fixed before the run)

- `fits` (per arm): mean taught F1 at threshold 0 on contexts 0–3 ≥ 0.98 in 3 of 4 seeds.
- `answered` (per arm): withheld `child` F1 under the rule ≥ 0.90 in 3 of 4 seeds.
- `roleheads above linear`: withheld `child` F1 under the rule higher by ≥ 0.10 (seed means) and higher in 3 of 4
  seeds.
- `near answered` (per arm): withheld `near` F1 under the rule ≥ 0.90 in 3 of 4 seeds.

## Scaling

As role-heads v1, with tables of n·d per context as in the split code line. The heads cost O(C R H n² h) per full-batch
update; a minibatch over (context, relation) rows would hold it fixed as contexts grow.

## Computation

`reports/relation-roleheads-family-v1-runtime.json`. Before freezing: a 5-update timing of each arm (no reads used)
and the width cut above.
