# Memory interface v6: parity-set diagnostic (plan)

2026-11-27. Follows [stage B](memory-interface-v6-mix-cos.md). There `mix2-cos` passed `general` on seed 520, but
its parity sets stayed at the `nl` view's own level (0.793). Responsibility weighting did not specialise `nl`,
because tied weights leave it training on every relation. The user approved this diagnostic ("Yes do option 2").
The arms and readings are mine. `experiments/memory_interface_v6_parity_sets.py`; heads only, v5's world, 819 told
rows (f = 0.8).

## Questions

1. Once training is stable, does training `nl` on parity alone lift parity sets? Stage A's parity-only reference
   reached 1.000 / 0.925, but at constant lr.
2. Are the set misses threshold misses or ranking misses? A threshold miss ranks every answer above every
   non-answer, but the fixed cut at logit 0 falls wrongly. A ranking miss puts some non-answer above some answer.

## Arms

Each fit is stage A's `nl` view alone, with cosine from update 0, on seeds 520 and 544 (4 fits).

| arm | loss on |
|---|---|
| `nl-cos` | all 20 relations. A rerun of stage A's `nl-cos`, now with diagnostics |
| `nl-cos-par` | parity relations only. **Reference only**: a rule-set restriction, not a design |

For each of the 3 parity-set relations, on told and untold rows:
- exact;
- `separable`: the fraction of rows whose answers are all ranked above all non-answers;
- threshold misses and ranking misses;
- rows with a false positive, rows with a false negative;
- mean answer-set size, overall and on misses;
- the median margin (lowest answer logit minus highest non-answer logit);
- the best single threshold for the relation, chosen on the same rows, and the exact it would give. This is an
  oracle, a diagnostic only.

The trained state is saved under `runs/` for later post hoc reads.

## Readings (fixed before the run)

- **`specialisation helps sets`:** `nl-cos-par` parity sets untold exact ≥ `nl-cos`'s + 0.05 on both seeds.
- **`nl-cos misses mostly threshold`:** `nl-cos` untold `separable` (mean over the 3 relations) ≥ its parity-set
  exact + 0.10 on both seeds.
- **`nl-cos fits told sets`:** `nl-cos` told parity sets exact ≥ 0.99 on both seeds.
- **Interpretation, fixed now:**
  - Specialisation helps and told sets fit: shared capacity is the limit. That points to more `nl` capacity, a
    gated or bilinear sense layer, or a real way to specialise views.
  - Misses mostly threshold: the representation ranks correctly and the read's cut is the limit. That points to the
    calibration lessons already in this series ([threshold calibration](set-operator-threshold-calibration-v1-draft.md),
    the 51-row diagnostic's mixed readout), not to a new sense.
  - Told sets not fitted: an optimisation or capacity problem even on trained rows.
  - Several can hold at once. They are reported together.
- **Check:** `nl-cos` reproduces stage A's end values (520: parity sets 0.793; 544: 0.979) up to GPU
  nondeterminism.

**Expected [hypothesis]:** `nl-cos-par` lifts seed 520's sets (0.79 → about 0.95), and most of `nl-cos`'s misses on
520 are ranking misses on larger answer sets. I have little basis for the second guess.

## Prior work

- Splitting misses into ranking and threshold errors is the standard split for multi-label prediction: ranking loss
  against subset accuracy, and per-label threshold calibration (e.g. Fan and Lin 2007, SCut) **[familiar]**.
- In this repo, the [threshold calibration](set-operator-threshold-calibration-v1-draft.md) study found that
  per-relation thresholds repair single steps. The 51-row diagnostic found a readout that ranked every untold map
  answer first and failed only on its threshold.
- Cheaper alternative: none. These are 4 fits.

## Scaling

One view, as stage A. The diagnostic reads cost O(rows · n) per relation, plus 401 thresholds for the oracle.

## Computation

- 4 fits on 4 workers, about 25–30 min wall. Stage A's one-view fits took 800–1,590 s.
- Runtime JSON: `reports/memory-interface-v6-parity-sets-runtime.json`.

## Results (ran 2026-11-27)

4 fits, 1,599 s wall with 4 workers (1,597 s per fit; 6,387 worker CPU s;
`reports/memory-interface-v6-parity-sets.json` and `-runtime.json`; trained state in
`runs/memory-interface-v6-parity-sets/`). Untold parity-set exact per relation (relations 13, 15, 18), with the
family value (their mean).

| arm, seed | rel 13 | rel 15 | rel 18 | family | told family | separable (mean) | oracle threshold (mean) |
|---|---|---|---|---|---|---|---|
| `nl-cos` 520 | **0.380** | 1.000 | 1.000 | 0.793 | 0.998 | 0.914 | 0.798 |
| `nl-cos` 544 | 0.937 | 1.000 | 1.000 | 0.979 | 1.000 | 0.993 | 0.987 |
| `nl-cos-par` 520 (ref) | 0.961 | 1.000 | 1.000 | 0.987 | 1.000 | 1.000 | 0.990 |
| `nl-cos-par` 544 (ref) | 0.980 | **0.829** | 1.000 | 0.937 | 1.000 | 0.993 | 0.961 |

**Readings:**
- **`specialisation helps sets`: no.** It gains 0.194 on seed 520 but loses 0.042 on 544.
- **`nl-cos misses mostly threshold`: no.** It holds on 520 (separable 0.914 against exact 0.793) but not on 544
  (0.993 against 0.979).
- **`nl-cos fits told sets`: yes** (0.998 and 1.000), so it is not an optimisation problem on trained rows.
- **Check:** `nl-cos` reproduces stage A exactly on both seeds (0.793 and 0.979).

**What it shows:**
- **The weak parity-set cell is one relation per fit, not the family.** Of 12 parity-set reads, 10 are ≥ 0.94 and
  8 are exact. Seed 520's 0.793 is relation 13 alone: told 0.993, untold 0.380. That is memorising the told rows,
  not failing to fit them.
- **Its misses are part ranking, part a row-dependent cut.**
  - 26% of relation 13's untold rows are ranking misses.
  - 36% rank every answer above every non-answer but still miss, mostly false positives (45% of rows).
  - The best single threshold barely helps (0.395). So these rows need different cuts, not a shifted global one.
  - Answer sets are size 2 throughout, so it is not about large sets.
- **Training on parity alone repairs one seed's weak relation and makes another seed's worse** (544 relation 15:
  0.829, mostly false positives, oracle 0.888). So sharing capacity with the other 17 relations is not a consistent
  cause. Which relation generalises poorly depends on the seed and the training set, and specialising only moves
  the problem.
- **Prediction check:** the guess that specialisation lifts 520 held, but it does not generalise to 544. The guess
  that misses are ranking misses on larger answer sets was wrong: answer sets are all size 2, and the misses are
  split.

**Implication.** Neither more specialisation nor a global threshold fixes parity sets. The remaining failure is
occasional memorisation of a single nonlinear set relation from 819 rows. Possible responses, none tested:
- a row-adaptive cut, which would recover the separable 36% (relation 13's ceiling 0.741);
- the gated or bilinear sense layer, if the memorisation is an inductive-bias limit;
- checking whether the failing relation changes with the init seed.

Parity sets were a diagnostic with no pass mark in the amended v6 run. `mix2-cos` passes the `general` bar without
them. Next step is the user's.
