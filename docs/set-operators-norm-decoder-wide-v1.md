# Set operator norm-relative decoder, wider grid v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the
external [proposal](set-operators-norm-decoder-wide-v1-proposal.md) after the
[norm-relative decoder results](set-operators-norm-decoder-v1-results.md). Results will go in
`docs/set-operators-norm-decoder-wide-v1-results.md`.

## Background

On the count-target checkpoints (copies8, d = 256), the norm-relative decoder (score vᵀx_b / ‖x_b‖², per-relation
thresholds calibrated on the grid 0.30–0.80) passed the gate in 3 of 4 seeds, with `child/child` at 1.00. The
calibrated bias decoder passed 2 of 4.

Precision fell on large sets: 9–16 set chains on length-3 novel types went from 0.87 to 0.77, and sibling-pair
exactness from 0.75 to 0.70. For `child`, `parent`, `owns`, `made-in` and `likes`, the selected threshold was the
grid top (0.80) in every seed, so the precision–recall trade-off was cut off by the grid.

At the d = 384 control, `norm-cal` passed 4 of 4 seeds, but its `child/child` was 0.59, and the original decoder's
value was not extracted.

## Questions

1. With threshold candidates extended above 0.80, and the same calibration examples and selection rule, does the
   repair hold and does the large-set precision cost go away?
2. Do the chosen thresholds still sit at a grid boundary?
3. Is the d = 384 control harmed relative to its original decoder, read by read and not only on the aggregate gate?

## Decoders

All decoders apply only to gated reads (single-hop acquisition and final chain outputs), and a chain is decided by
its final relation's threshold. The learned vectors, operators and intermediate hops are unchanged.

| Decoder | Score | Threshold |
|---|---|---|
| `original` | vᵀx_b + β | 0 for every relation |
| `bias-cal` | vᵀx_b + β | per-relation, grid +1.0 … −4.0 step 0.5 (v1) |
| `norm-cal` | vᵀx_b / ‖x_b‖² | per-relation, grid 0.30 … 0.80 step 0.05 (v1, reproduced) |
| **`norm-wide`** (main) | vᵀx_b / ‖x_b‖² | per-relation, grid **0.30 … 1.50** step 0.05 (25 values) |
| `norm-wide-global` | vᵀx_b / ‖x_b‖² | one threshold, same wide grid |

- **Calibration** is unchanged from norm-relative decoder v1: the same random stream (`default_rng([2036, seed])`),
  the same 100 batches of 64 queries, evaluation duplicates dropped, the same selection by mean per-query F1, and
  ties going to the value closest to 0.5. Nothing from evaluation enters selection.
- **Why the grid stops at 1.50.** An exact member scores 1 and a member reached twice scores 2. The fan-out hops'
  learned scale is about 1.4, so 1.50 lets the selection pass all of them.
- **Boundary hit:** a selected threshold equal to 1.50 or 0.30.

## Conditions

No training. Checkpoint hashes are verified against their records.

| Checkpoints | Role | Decoders |
|---|---|---|
| copies8 d = 256, count target, seeds 450–453 | main | `bias-cal`, `norm-cal`, `norm-wide`, `norm-wide-global` |
| copies8 d = 384, original target, seeds 450–453 | control | `original`, `norm-cal`, `norm-wide` |

## Measures

For each decoder and condition:

- the full gate: seed mean, per-seed pass and failing checks, and values;
- `child/child` F1, and every held-out 2-hop type;
- sibling-pair exactness;
- every empty-rejection check;
- single-hop F1 per relation at 9–16 members;
- set-chain F1 at 9–16 members, for held-out 2-hop, length-3 novel and length-3 trained-adjacent types;
- the chosen thresholds and calibration curves, with boundary hits counted.

## Decision rule

**Validity.** A checkpoint whose hash differs from its record is not read. `norm-cal` must reproduce
norm-relative decoder v1's thresholds and gate on the count checkpoints; any difference is reported as a mechanics
failure, and nothing is read.

**Main reading:** `norm-wide` on the count checkpoints. The interference rule is norm-relative decoder v1's: a flag
is raised against `bias-cal` if any of these holds:

- any empty-rejection check falls below 0.95, or by more than 0.02;
- single-hop F1 at 9–16 members falls by more than 0.05 on any relation;
- any 9–16 set-chain read falls by more than 0.03;
- sibling-pair exactness falls below 0.95.

| Outcome | Condition | Stated as |
|---|---|---|
| **Repair without precision cost** | Gate passes on the seed mean and in ≥ 3 of 4 seeds, and no interference flag | The wider grid keeps the repair and removes the precision cost. Cross-scale confirmation is the natural next test |
| **Repair with cost** | Gate passes as above, but flagged | The repair holds; the precision cost is a limitation of this decoder |
| **Repair lost** | Gate does not pass as above | Higher thresholds trade away the repair |

The boundary-hit count is reported with every outcome. Any selected threshold at 1.50 means the trade-off is still
cut off by the grid.

**Control,** against its own `original` decoder (copies8, d = 384), for `norm-cal` and `norm-wide`. The control is
flagged as harmed if any of these holds:

- fewer than 3 of 4 seeds pass;
- `child/child` F1 falls by more than 0.05;
- the interference rule above fires.

**Scope.** Decoder only, at one fixture: d = 256 (main) and d = 384 (control). It is not a scaling result. Any
follow-up, including cross-scale confirmation, is the user's decision.

## Prior work

As [norm-relative decoder v1](set-operators-norm-decoder-v1.md#prior-work). No new search.

## Scaling

Unchanged from v1. The grid widening adds 14 candidate values to calibration. No cost at inference.

## Computation contract

**Expected time.**

- Calibration: 8 checkpoints × up to 3 grids (bias, norm, norm-wide).
- Evaluation: 4 × 4 + 4 × 3 = 28 full evaluations at 12–19 s each.
- About 1–2 minutes on 8 single-threaded workers.

**Hard cap: 20 minutes.** After the cap no new evaluation starts, and finished parts are kept.

The one-thread math-library limit is set before numpy is imported. Measured costs go to
`reports/set-operators-norm-decoder-wide-v1-runtime.json`. No training, and no tuning beyond the contracted
calibration.

## Runner and commands

`experiments/set_norm_decoder_wide.py` imports `experiments/set_norm_decoder.py`, and reuses its scoring hooks and
calibration.

```
.venv/bin/python -m experiments.set_norm_decoder_wide
EV_SMOKE=1 .venv/bin/python -m experiments.set_norm_decoder_wide   # seed 450 only, 10 calibration batches
```

Reports: `reports/set-operators-norm-decoder-wide-v1{.json.gz,-summary.json,-runtime.json}`.
