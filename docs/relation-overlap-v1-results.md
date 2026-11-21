# Relation overlap v1 (results)

2026-11-22. Results of the [frozen contract](relation-overlap-v1.md) at `d8aa441`. Reports:
`reports/relation-overlap-v1.json`, `-summary.json`, `-runtime.json`; states in `runs/relation-overlap-v1/`. Seeds
472–475. Design choices were mine, delegated by the user overnight.

## Headline

| Arm | Fits (meta / plain) | Converse | Intersection | Union |
|---|---|---|---|---|
| `linear` (TuckER bank) | yes / yes | no | partial / partial | **discovered** / partial |
| `heads` (shared bilinear heads) | yes / yes | no | partial / partial | **discovered** / **discovered** |
| `mlp` (ER-MLP) | yes / no | no | partial / no | partial / no |
| `roles` (role-tagged, sum-pooled) | no / no | not read (0.85 against 0.35) | not read | not read |

Readings are `meta` / `plain`, at k = 12 rows, by the frozen rule. `learned from overlap`: union in `linear` only.

- **Intersection and union are reached by the two bilinear arms.** From 12 rows of a held-out intersection,
  `heads` answers the other 36 rows at F1 0.77, against 0.12 for a new relation of the same density fitted the same
  way. Union: 0.91 against 0.52. `linear` is about the same (0.75 and 0.91). Intersection misses the 0.80 bar, so it is
  `partial` by the rule, with gains of 0.53–0.70 in every seed.
- **Converse is reached only by the arm where it is one point of the code space.** `roles` answers held-out converses
  from 12 rows at 0.85 against 0.35 (gain 0.44–0.56 in every seed), and at 0.76 in `plain`. `roles` does not fit its
  training relations (0.92–0.96 `meta`, 0.83–0.84 `plain`, bar 0.98), so the rule does not read it. Every other
  arm's converse equals its control (gains −0.05 to 0.08).
- **No arm reaches intersection or union from a frozen MLP.** `mlp` fits `meta` (0.98–0.99) and reaches only
  0.28 and 0.63.
- **Training on overlapping relations helps a little.** `meta` above `plain`: intersection 0.77 against 0.65
  (`heads`) and 0.75 against 0.60 (`linear`); union 0.91 against 0.84 and 0.91 against 0.80. By the rule this is
  `learned from overlap` only for union in `linear` (`plain` is `partial` there).
- **Nothing is `representable` at the 0.95 bar** (code fitted on all rows). Best: union in `heads` 0.94, intersection
  in `linear` 0.92, converse in `roles` 0.91.
- **Post hoc (below): the bilinear arms hold intersection and union as one consistent operation on codes.** A rule
  fitted on the 8 trained pairs, code(a∘b) ≈ s·(code(a) + code(b)) + d, gives zero-shot intersection 0.87 and union
  0.94 in `heads` on new pairs. No arm has a consistent code map for converse.

## Reads

Seed means; target / matched control. `full` fits all 48 rows; k rows read on the other 48 − k.

| Arm, world | Converse full | k = 4 | k = 12 | Intersection full | k = 4 | k = 12 | Union full | k = 4 | k = 12 |
|---|---|---|---|---|---|---|---|---|---|
| `linear` meta | 0.51 / 0.50 | 0.36 / 0.32 | 0.43 / 0.43 | 0.92 / 0.22 | 0.51 / 0.12 | 0.75 / 0.16 | 0.93 / 0.63 | 0.84 / 0.49 | 0.91 / 0.56 |
| `linear` plain | 0.54 / 0.53 | 0.38 / 0.35 | 0.47 / 0.44 | 0.80 / 0.22 | 0.41 / 0.12 | 0.60 / 0.17 | 0.82 / 0.65 | 0.73 / 0.48 | 0.80 / 0.56 |
| `heads` meta | 0.45 / 0.45 | 0.32 / 0.33 | 0.37 / 0.38 | 0.84 / 0.17 | 0.56 / 0.08 | 0.77 / 0.12 | 0.94 / 0.58 | 0.88 / 0.48 | 0.91 / 0.52 |
| `heads` plain | 0.48 / 0.47 | 0.36 / 0.34 | 0.41 / 0.40 | 0.74 / 0.19 | 0.47 / 0.09 | 0.65 / 0.12 | 0.86 / 0.60 | 0.79 / 0.47 | 0.84 / 0.52 |
| `mlp` meta | 0.39 / 0.40 | 0.29 / 0.30 | 0.32 / 0.33 | 0.40 / 0.17 | 0.21 / 0.09 | 0.28 / 0.11 | 0.68 / 0.53 | 0.59 / 0.41 | 0.63 / 0.47 |
| `mlp` plain | 0.41 / 0.42 | 0.29 / 0.31 | 0.35 / 0.34 | 0.36 / 0.20 | 0.18 / 0.10 | 0.23 / 0.13 | 0.65 / 0.52 | 0.51 / 0.43 | 0.59 / 0.46 |
| `roles` meta | 0.91 / 0.41 | 0.44 / 0.28 | 0.85 / 0.35 | 0.36 / 0.19 | 0.17 / 0.09 | 0.26 / 0.11 | 0.68 / 0.53 | 0.55 / 0.43 | 0.62 / 0.48 |
| `roles` plain | 0.82 / 0.45 | 0.40 / 0.29 | 0.76 / 0.37 | 0.31 / 0.22 | 0.14 / 0.09 | 0.22 / 0.13 | 0.62 / 0.54 | 0.52 / 0.41 | 0.57 / 0.47 |

- **Training F1** (seeds): `linear` and `heads` 1.00 in both worlds; `mlp` 0.98–0.99 `meta`, 0.94–0.97 `plain`;
  `roles` 0.92–0.96 `meta`, 0.83–0.84 `plain`.
- **Controls are never reached.** A new relation of the family, with no overlap, gets 0.40–0.65 with all rows
  (0.17–0.22 for the sparse ones). A frozen code space trained on 40 relations reaches what overlaps those 40, not
  the family. This is what [relation breadth v1](relation-breadth-v1.md) asks next.
- **Average precision agrees.** At k = 12, intersection AP 0.84 against 0.08 (`heads` meta) and converse AP 0.91
  against 0.29 (`roles` meta).
- **The `copy` read** (the best starting code, not fitted) is 0.00–0.31 on intersections and converses for the
  bilinear arms, so the fit does the work. In `mlp` and `roles` the union copy is close to the fitted value (0.57–0.67),
  so there the fit adds little.
- **`roles` at k = 4** (0.44) is far below k = 12 (0.85): four rows do not lead the fit to the exchanged code.

## Interpretation

- **[evidence]** What a frozen relation space can reach depends on its form, as the contract's theory said for
  converse. Converse is reached where exchanging the arguments is a move inside the code (`roles`), and nowhere
  else. It is found even when no converse was trained (`plain` 0.76), so it comes from the form, not from training
  on converse pairs.
- **[evidence, against my prediction]** `linear` reaches intersection nearly as well as `heads` (full 0.92). The
  contract's derivation that intersection "is not a linear function of their codes" is right for the scores but not
  for the thresholded answers: with scores of similar size on true and false pairs, a sum of two relations' scores
  with a raised threshold is an intersection. The post hoc read shows the bilinear codes do exactly this
  (scaled sum plus offset).
- **[evidence]** Overlap is used internally in the bilinear arms. The trained codes of intersections and unions are
  the scaled sum of their parts' codes plus a fixed offset, consistently enough that the rule found from 8 pairs
  predicts new pairs' codes. That is a learned operation on relation codes. Nothing gave it, and it is reused.
- **[hypothesis]** The two halves can be put in one structure: role-dependent arguments for converse, shared heads
  for intersection and union. [Relation role-heads v1](relation-roleheads-v1.md) tests that.
- **[evidence]** `mlp` does not organise its codes this way (zero-shot rule 0.19 and 0.62), although it fits `meta`.

## Prediction check

| Contract expectation | Outcome |
|---|---|
| intersection and union discovered by `heads` in both worlds | union yes; intersection partial (0.77, 0.65) |
| union partial in `linear` | discovered in `meta`, partial in `plain` |
| no converse except possibly `roles`, there only in `meta` if at all | `roles` 0.85 `meta` and 0.76 `plain`, unread (does not fit) |
| `linear` cannot represent intersection **[derived for scores]** | wrong for answers: full 0.92 |

## Limits

- One synthetic family, 48 entities, 40 training relations, four seeds. Singleton queries; the split code line's
  sets, chains and contexts are not read.
- `mlp` and `roles` have fewer shared parameters (14,272 and 10,688 against 57,600; the contract's estimates
  understated all four) and do not fit as well, so their failures are partly capacity. `roles`' converse is not read
  by the rule.
- The code fit starts from trained codes. It is a generic search, but one that favours targets near a trained
  relation.
- Intersections of family relations are sparse (density 0.04, about 2 answers per row), so their F1 is noisier.

## Post hoc: code geometry (outside the contract)

`experiments/relation_overlap_codes_posthoc.py`, report `reports/relation-overlap-v1-codes-posthoc.json`, run after
the results above; no reading was fixed beforehand. No training: from the trained `meta` codes only, a rule is fitted
on the trained pairs, applied to a held-out target's parts, and the predicted code is read on the target (all rows,
threshold 0). Leave-one-out: the same over the trained pairs.

| Arm | Converse: offset | Converse: linear map | Converse: base code itself | Intersection: s·(sum) + d | Intersection: plain sum | Union: s·(sum) + d | Union: plain sum |
|---|---|---|---|---|---|---|---|
| `linear` | 0.25 (LOO 0.29) | 0.14 (0.17) | 0.24 (0.28) | **0.74** (0.96) | 0.45 | **0.91** (1.00) | 0.56 |
| `heads` | 0.25 (0.29) | 0.30 (0.34) | 0.24 (0.28) | **0.87** (0.99) | 0.38 | **0.94** (1.00) | 0.64 |
| `mlp` | 0.24 (0.27) | 0.22 (0.23) | 0.25 (0.28) | 0.19 (0.36) | 0.19 | 0.62 (0.83) | 0.51 |
| `roles` | 0.27 (0.29) | 0.37 (0.36) | 0.26 (0.29) | 0.22 (0.34) | 0.18 | 0.64 (0.77) | 0.45 |

- **Intersection and union are one learned code operation in the bilinear arms.** With a rule of one scale and one offset
  vector fitted on 8 pairs, `heads` gives new intersections at 0.87, above its own 12-row
  fit (0.77), and unions at 0.94. This uses being told which two relations are combined. It shows that the
  operation exists in the code space and is the same across pairs, which is what "overlap happening internally"
  asks for.
- **Converse has no consistent code map in any arm at 8 pairs.** In `roles` the true map exists (an exchange of
  coordinates) but is not identifiable from 8 pairs by a minimum-norm linear fit in 24 dimensions. More converse
  pairs would identify it; that is untested here.
- Cost: 3.4 s wall.

## Next step

Two studies were frozen and run the same night: [role-heads v1](relation-roleheads-v1.md) (one structure for all
three) and [breadth v1](relation-breadth-v1.md) (more training relations, support down to 1 row). The direction
after those is the user's.

## Computation

`reports/relation-overlap-v1-runtime.json`: 6,951 s wall on 8 workers (6-core Ryzen 5 3600, 12 threads,
oversubscribed by a second run for the last 40 minutes), 32 fits. Summed worker CPU: training 41,538 s, code fits
10,750 s. Mean per fit: `linear` 79 s training and 36 s code fits; `heads` 80 and 73; `mlp` 2,264 and 452; `roles`
2,769 and 783. 128,000 optimizer updates and 7,372,800 code-fit updates (per relation code, 4 restarts). Peak RSS
0.27 GB (bilinear) to 0.44 GB (`roles`) per worker. No fit was resumed.

Selection before freezing (seed 472, training F1 only, estimated from the logs): a first probe on a world of
independent random relations (4 arms, stopped after about 10 minutes); 6 probes at learning rates 10⁻² and
3 × 10⁻³ (3,000 updates; `mlp` and `roles` about 13 minutes each, the bilinear arms under 30 s); 4 probes on the
family world (3,000 updates; `mlp` and `roles` about 15 minutes each); one smoke run of the whole pipeline (550 s
wall, 8 fits). In all, about 1.7 CPU hours of selection.
