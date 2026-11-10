# Does the code geometry carry applicability types? (post hoc)

2026-11-10. A read-only measurement on the 8 frozen checkpoints of the types studies: copies8 at d = 384 (standard
loss) and d = 256 (count targets), seeds 450–453. No training and no contract.

**Why.** The user objected (2026-11-10, with a pasted analysis) that the code geometry was supposed to provide the
pressure to reuse types. The [longer-budget types study](set-types-long-v1-results.md) gave it no route:
- gates read raw codes linearly;
- each relation chose its slots through independent selector logits;
- codes were frozen.

So the first question is whether the needed structure is present, and in which form. That is measured here by
held-out prediction:
- for entities, train on copies 0–3 and test on copies 4–7;
- for relations, leave one relation out.

True class labels are used only to score.

## Findings

Ranges are over 4 seeds and both conditions unless stated.

**1. Raw code geometry carries type only weakly, and carries copy identity.**

| Read | Result | Baseline |
|---|---|---|
| k-NN by cosine, k = 1 and 5 | 0.47–0.73 | majority class 0.37 |
| nearest class centroid | 0.26–0.56 | |
| linear probe | 0.35–0.71 per class | |
| linear probe telling copies 0–3 from 4–7, objects | 0.93–1.00 | |
| linear probe telling copies 0–3 from 4–7, people | 0.54–0.83 | |

- Codes are close to orthogonal. Same-role entities in different copies have mean cosine ≈ 0.00, the same as any pair.
- This is why gate mass could shrink a held-out relation's gate onto the copies it was trained on.

**2. The operator-response profile carries type, and almost nothing else.** The profile of entity e is 8 numbers, one
per relation operator: ‖M_r x_e‖ / ‖x_e‖.

| Read | Result |
|---|---|
| k-NN, copies 0–3 → 4–7 | 0.99–1.00 in every seed and condition |
| linear probe on the profile | 0.97–1.00 per class |
| telling copies 0–3 from 4–7, within a class | 0.38–0.75, mostly 0.45–0.56 (chance) |

So type is present in the geometry as a **quadratic** feature of the code, xᵀ M_rᵀ M_r x: how strongly each operator
responds to an entity. A gate that reads this profile could not express "copies 0–3 only". The geometry itself would
block shrinkage, and that is the reuse pressure the user intended.

The direction of the signal is often inverted. Per-relation AUCs of the response for in-type against off-type
entities are frequently below 0.5. For example, `flip` scores 0.004–0.04: in-type positions get *smaller* responses
than off-type entities. That is the alias behaviour seen earlier, operators responding strongly to inputs they were
never trained on. The direction does not matter to a learned reader, and the profile as a whole separates types.

**3. Relation geometry carries no type information measurable here.** Leave-one-relation-out 1-NN, predicting the
held-out relation's source or target type from its nearest other relation:

| Representation | d = 384 | d = 256 |
|---|---|---|
| relation codes α (K = 4) | 0–0.25 | 0.12–0.38 |
| operator input and output Grams (MᵀM, MMᵀ) | 0–0.12 | 0.25–0.62 |
| chance | 0.32 (source) / 0.18 (target) | 0.32 / 0.18 |

Mean α cosine is no higher for relations sharing a type than for others at d = 384. With only 8 relations this read
is coarse, but it gives no support for selectors read from relation codes on these checkpoints.

## What this means

- **Entities:** the structure is **present but unused**. It lies in how the operators act on codes, not in the codes'
  linear geometry. The types studies' gates could not read it.
- **Relations:** the structure is **absent or undetectable** in α and in the operators' subspaces.
- A gate pool reading the response profile would make type reuse follow from geometry, without a slot-economy
  penalty. Shrinkage would be blocked because copy identity is not in the features. Selectors read from α are not
  supported by these measurements.

## Computation

- Runner: `experiments/set_types_geometry_posthoc.py`.
- Outputs: `reports/set-types-geometry-posthoc.json`, with runtime in `-runtime.json`.
- Cost: 46 s wall on one thread, 0.45 GB peak RSS.
- The profile costs one d × d product per relation per entity, O(R n d²), computed once.
