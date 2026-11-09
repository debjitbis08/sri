# Set operator norm-relative decoder v1: results

Run 2026-11-09 under the [frozen contract](set-operators-norm-decoder-v1.md) (SHA-256 prefix `e5cb2dd95aedd3f6`),
revision `b6d9a79`.

- The working tree was clean apart from another session's untracked files, which this runner does not import.
- No training: 12 checkpoints × their decoders ran in 55 s, within the 20-minute cap. Checkpoint hashes match.
- Evaluation duplicates dropped from calibration were up to 13.5%, above the 10% reporting line, as in threshold
  calibration v1. Calibration continued on the rest.

Reports: `reports/set-operators-norm-decoder-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**Outcome: repaired, with the interference flag raised.** On the count-target checkpoints, the norm-relative
decoder passes the gate on the seed mean and in **3 of 4 seeds**, and `child/child` reaches **1.00**. Large sets and
sibling pairs pay for it, and the control is unharmed.

- **Consistency check.** The `bias-cal` comparison reproduces count-target v1's calibrated result exactly: 2 of 4
  seeds, `child/child` 0.784, held-out 2-hop 0.973.
- **The main comparison** on the count checkpoints:

  | Read | `bias-cal` | `norm-cal` |
  |---|---|---|
  | Gate seeds passing (seed mean passes in both) | 2 of 4 | **3 of 4** |
  | `child/child` F1 | 0.78 | **1.00** |
  | Held-out 2-hop F1 | 0.973 | 0.998 |
  | Empty-rejection checks | ≥ 0.985 | ≥ 0.993 |

  The remaining `norm-cal` failure is seed 450, on length-3/4 trained-adjacent F1. The same seed fails the same
  checks under `bias-cal`.
- **Interference costs** (flagged, `norm-cal` against `bias-cal`):

  | Read | `bias-cal` | `norm-cal` |
  |---|---|---|
  | Set chains 9–16, length-3 novel | 0.87 | **0.77** |
  | Set chains 9–16, held-out 2-hop | 0.96 | 0.90 |
  | Set chains 9–16, length-3 trained-adjacent | 0.92 | 0.87 |
  | Single-hop 9–16, `made-in` | 0.99 | 0.92 |
  | Single-hop 9–16, `likes` | 0.98 | 0.91 |
  | Sibling pairs decoding to exactly the parent | 0.75 | 0.70 |

  The gated set-chain read (2–8 members) stays at 0.97. For reference, the length-3 novel 9–16 read was 0.96 under
  the original recipe and decoder, then 0.90 under count targets with the original decoder.
- **The thresholds sit at the grid top.** On the count checkpoints, `norm-cal` picks 0.80, the highest grid value,
  for `child`, `parent`, `owns`, `made-in` and `likes` in every seed, and `norm-global` picks 0.80 in every seed.
  The best threshold for those relations may lie above the frozen grid. The large-set and sibling false positives
  are what a higher threshold would trade against.
- **The norm decoder does not help without count targets.** On the original-target checkpoints at d = 256,
  `norm-cal` passes 0 of 4 seeds, and `child/child` stays at 0.01. The shrunken two-hop output (scale 0.65) sits
  below any threshold the calibration accepts.
- **Control unharmed.** copies8 at d = 384 under `norm-cal` passes 4 of 4. Its `made-in` 9–16 single-hop F1 is
  0.82, and its `child/child` is 0.59; the original decoder's per-type value was not extracted here.
- **`norm-global`** passes 2 of 4 seeds and fails the seed mean on length-4 trained-adjacent F1 (0.74).

Under the decision rule, scoring relative to candidate code strength turns the count-target recipe into a pass at
this point, in 3 of 4 seeds. The interference flag qualifies that: large input sets and sibling merges lose
precision, most clearly in 9–16 set chains on novel length-3 types.

## Gate at copies8, d = 256 (seed means; passing seeds)

| Check (threshold) | count, `bias-cal` | count, `norm-cal` | count, `norm-global` | orig, `bias-cal` | orig, `norm-cal` |
|---|---|---|---|---|---|
| Single-hop set F1 (0.95) | 0.987 | 0.982 | 0.975 | 0.986 | 0.972 |
| Edge F1 (0.95) | 0.988 | 0.990 | 0.988 | 0.982 | 0.977 |
| Held-out 2-hop F1 (0.90) | 0.973 | 0.998 | 0.994 | **0.875** | **0.848** |
| L4 trained-adjacent F1 (0.80) | 0.848 | 0.815 | **0.743** | 0.842 | **0.750** |
| Set chains 2–8 F1 (0.90) | 0.983 | 0.974 | 0.970 | 0.971 | 0.971 |
| `child/child` F1 | 0.78 | **1.00** | 1.00 | 0.27 | 0.01 |
| **Gate: seed mean; passing seeds** | pass; 2 | **pass; 3** | fail; 2 | fail; 1 | fail; 0 |

## Large sets (9–16 members; seed means)

| Read | count, `bias-cal` | count, `norm-cal` | d = 384 control, `norm-cal` |
|---|---|---|---|
| Single-hop `child` / `owns` / `made-in` / `likes` | 0.89 / 1.00 / 0.99 / 0.98 | 0.87 / 0.97 / 0.92 / 0.91 | 0.97 / 1.00 / 0.82 / 0.99 |
| Single-hop `parent` / `step` / `flip` / `near` | 1.00 / 0.98 / 0.99 / 1.00 | 1.00 / 0.98 / 0.99 / 0.99 | 1.00 / 1.00 / 1.00 / 1.00 |
| Set chains: held-out 2-hop / length-3 novel / length-3 trained-adjacent | 0.96 / 0.87 / 0.92 | 0.90 / 0.77 / 0.87 | 0.99 / 0.97 / 0.92 |

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| `norm-cal` `child` threshold near 0.5–0.7; `child/child` above 0.78 | `child` threshold at the grid top (0.80); `child/child` 1.00 |
| Interference costs precision on large sets or fan-out relations | Held: large sets and merges, flagged |
| The control keeps passing | Held: 4/4 |

## Computation

Measured; nondeterministic.

- **Wall time:** 55 s on 8 single-threaded workers.
- **Calibration:** 8.0 s in total. Each checkpoint was calibrated for each scoring rule it uses, with 11 grid values
  each.
- **Evaluation:** 363 s in total, for 24 full evaluations.
- **Peak memory:** largest peak RSS 554 MiB.
- **Cost of the decoder:** one division per candidate, by a stored squared norm.
- **Tuning:** only the contracted calibration.

## Limits

- One fixture and one d, with 4 seeds. 3 of 4 passing seeds meets the contract's repair bar, but that is a small
  sample.
- The norm-relative thresholds are censored at the grid top (0.80) for most relations. A wider grid might change
  both the gate and the interference costs; this run cannot say in which direction.
- The large-set regressions come from reads outside the gate (9–16 sets). The gated 2–8 set-chain read stays at
  0.97.
- The decoder works only with the count-target checkpoints. Why code norms fall under count training is still
  untested.

## Next step

The user's decision. The combination of count targets and a norm-relative, calibrated decoder is the first
configuration here to pass copies8 at d = 256 in 3 of 4 seeds. The open questions are:

- the threshold grid, given the censoring at 0.80;
- the large-set interference;
- whether the combination holds at other scales.
