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
