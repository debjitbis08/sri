# Set operator norm-relative decoder, wider grid v1: results

Run 2026-11-09 under the [frozen contract](set-operators-norm-decoder-wide-v1.md) (SHA-256 prefix
`07b301e9ae812b29`), revision `cf4a9fa`.

- The working tree was clean apart from another session's untracked files, which this runner does not import.
- No training: 8 checkpoints × their decoders ran in 69 s, within the 20-minute cap. Hashes match.
- `norm-cal` reproduces norm-relative decoder v1's thresholds, gate values and passes exactly, so the calibration
  is the same.
- Evaluation duplicates dropped from calibration were up to 13.5%, reported as before.

Reports: `reports/set-operators-norm-decoder-wide-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**Outcome: repair with cost. With the grid widened to 1.50, no selected threshold sits on a boundary, the gate still
passes in 3 of 4 seeds, and part of the precision comes back. Large sets and sibling merges still fall below the
calibrated bias decoder, and the d = 384 control is flagged on large sets.**

- **Thresholds leave the boundary.** On the count checkpoints, `norm-wide` selects `child` 0.90 in every seed;
  `parent` 0.80–1.15; `owns` 1.00–1.10; `made-in` and `likes` 0.85–0.95; and the cycle relations 0.60–0.85. That
  is 0 of 32 at a boundary, against 23 of 32 at the old top (0.80).
- **Count-target checkpoints, d = 256** (seed means; passing seeds):

  | Read | `bias-cal` | `norm-cal` (≤ 0.80) | **`norm-wide`** |
  |---|---|---|---|
  | Gate: seed mean; seeds passing | pass; 2 | pass; 3 | **pass; 3** |
  | `child/child` F1 | 0.78 | 1.00 | 0.85 |
  | Held-out 2-hop F1 | 0.973 | 0.998 | 0.979 |
  | L4 trained-adjacent F1 | 0.848 | 0.815 | 0.843 |
  | Sibling pairs exact | 0.75 | 0.70 | **0.87** |
  | Set chains 9–16: held-out 2-hop / L3 novel / L3 trained-adjacent | 0.96 / 0.87 / 0.92 | 0.90 / 0.77 / 0.87 | 0.91 / **0.79** / 0.90 |
  | Single-hop 9–16: `made-in` / `likes` | 0.99 / 0.98 | 0.92 / 0.91 | 0.97 / 0.96 |
  | Empty-rejection checks | ≥ 0.985 | ≥ 0.993 | ≥ 0.99 |

  - **The trade-off.** Higher thresholds recover sibling pairs and most single-hop large-set precision, but lose
    some weaker correct answers: `child/child` goes 1.00 → 0.85.
  - **Remaining flags against `bias-cal`:**
    - 9–16 set chains on length-3 novel types, 0.87 → 0.79;
    - 9–16 set chains on held-out 2-hop types, 0.96 → 0.91;
    - sibling exactness, 0.87, below 0.95.
- **`norm-wide-global`** (one threshold, selected 0.80 in every seed) passes 2 of 4 and fails the seed mean on
  length-4 trained-adjacent F1 (0.74).
- **The control (copies8, d = 384) against its own original decoder:**

  | Read | `original` | `norm-cal` | `norm-wide` |
  |---|---|---|---|
  | Gate: seeds passing | 4 | 4 | 4 |
  | `child/child` F1 | **0.37** | 0.59 | 0.59 |
  | Held-out 2-hop F1 | 0.916 | 0.948 | 0.948 |
  | L4 trained-adjacent F1 | 0.996 | 0.913 | 0.913 |
  | Single-hop 9–16 `made-in` | 0.99 | **0.82** | **0.82** |
  | Set chains 9–16, L3 trained-adjacent | 0.98 | **0.92** | **0.92** |

  - **`child/child` improves, not falls.** At the control, the original decoder reaches only 0.37, so the passing
    point at d = 384 had a weak `child/child` all along, hidden by the pooled held-out 2-hop read.
  - The control is **flagged as harmed** by the interference rule: `made-in` 9–16 0.99 → 0.82, and length-3
    trained-adjacent 9–16 set chains 0.98 → 0.92. Its gate still passes in 4 of 4 seeds, and L4
    trained-adjacent falls from 0.996 to 0.913, still above the threshold.

Under the decision rule, the wider grid keeps the repair but does not remove the precision cost. Per the proposal,
this identifies a remaining limitation of this decoder: norm-relative scoring with per-relation thresholds trades
large-set and merge precision for upward composition, at d = 256 and at d = 384. It is not a reason for a scaling
sweep.

## Predictions against outcomes

The contract stated no new predictions. The proposal's caution, that higher thresholds may lose weaker correct
answers, held: `child/child` went 1.00 → 0.85.

## Computation

Measured; nondeterministic.

- **Wall time:** 69 s on 8 single-threaded workers.
- **Calibration and evaluation:** 28 full evaluations, with calibration on up to 3 grids per checkpoint. The
  per-phase split is in the runtime report.
- **Cost of widening the grid:** 14 more candidate values in calibration; no cost at inference.
- **Tuning:** only the contracted calibration.

## Limits

- One fixture, d = 256 and d = 384, 4 seeds.
- The interference reads (9–16 sets) are outside the gate.
- Per-relation thresholds cannot depend on set size or chain depth, which is where the cost sits.
- The control's weak `child/child` under its original decoder (0.37) was not visible in earlier reports, which read
  only the pooled held-out 2-hop.

## Next step

The user's decision. Read together:

- count targets plus norm-relative decoding repair upward composition at copies8 d = 256 (3 of 4 seeds);
- the decoder costs precision on large sets and merges at both d values;
- the original recipe's `child/child` was weak even at the passing d = 384 point.
