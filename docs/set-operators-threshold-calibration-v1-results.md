# Set operator threshold calibration v1: results

Run 2026-11-09 under the [frozen contract](set-operators-threshold-calibration-v1.md) (SHA-256 prefix
`cba9a89b4ae675eb`), revision `62b0bbd`.

- The working tree was clean apart from untracked files left by another session (`docs/set-operators-upward-posthoc.md`,
  `experiments/set_upward_posthoc.py`, and its reports). None of them is imported here; the runner and contract
  are committed.
- All 8 checkpoints × 3 decoders completed in 57 s, within the 20-minute cap, and checkpoint hashes match.
- No training.

Reports: `reports/set-operators-threshold-calibration-v1{.json.gz,-summary.json,-runtime.json}`. The held-out
2-hop per-type read below is descriptive and post hoc; its output is
`reports/set-operators-threshold-calibration-v1-held2-types.json`.

## What happened

**Outcome: per-relation thresholds give "single steps only", and the global threshold gives "not repaired". Both
leave the d = 384 control passing.**

- **Calibration** used about 5,550 queries per checkpoint. Evaluation duplicates dropped were 12.6–13.5%, above
  the 10% reporting line, mostly empty and one-member sets, which the evaluation enumerates. Calibration proceeded
  on the rest, as the contract specifies.
- **The thresholds chosen at d = 256:**
  - `child` (upward): −2.0 in three seeds and −1.5 in one;
  - `parent` and `made-in`: 0 (one seed −1.0 and −0.5 respectively);
  - the cycle relations: between 0 and −1.5;
  - global: −1.0 (−1.5 in one seed).

  At d = 384 every threshold is within ±1.0 of 0: `child` −0.5, global −0.5.
- **Per-relation thresholds repair the single steps.**
  - All four one-step checks pass on the seed mean: single-hop set F1 0.986, single-hop empty rejection 1.00, edge
    F1 0.982, edge empty rejection 1.00.
  - One-step upward F1 rises from 0.22 to 0.87.
  - The gate fails on one check, held-out 2-hop F1 (0.875 against 0.90). 1 of 4 seeds passes everything.
- **They don't transfer to all chains.** The held-out 2-hop shortfall is almost entirely one type: `child/child`
  (grandparent, two upward hops), which goes from 0.01 to 0.27. Every other held-out type is at 0.81 or above.
- **The global threshold falls short on single steps:** edge F1 0.946, against 0.95. Held-out 2-hop is 0.865, and
  0 of 4 seeds pass.
- **The control stays intact.** copies8 at d = 384 passes in 4 of 4 seeds under all three decoders, and both
  calibrated decoders raise held-out 2-hop slightly (0.916 → 0.95 global, 0.947 per-relation).

Under the decision rule, per-relation calibration "repairs single steps but does not transfer to chains", which
points to the mapping objective next. Per seed, the per-relation decoder's failures are concentrated in held-out
2-hop (3 seeds), plus length-3/4 trained-adjacent F1 in one.

## Gate at copies8, d = 256 (seed means; passing seeds)

| Check (threshold) | original | global | per-relation |
|---|---|---|---|
| Single-hop set F1 (0.95) | **0.923** | 0.959 | 0.986 |
| Single-hop empty rejection (0.95) | 1.00 | 1.00 | 1.00 |
| Edge F1 (0.95) | **0.883** | **0.946** | 0.982 |
| Edge empty rejection (0.95) | 1.00 | 1.00 | 1.00 |
| Held-out 2-hop F1 (0.90) | **0.823** | **0.865** | **0.875** |
| L4 trained-adjacent F1 (0.80) | 0.818 | 0.857 | 0.842 |
| Set chains 2–8 F1 (0.90) | 0.937 | 0.965 | 0.971 |
| Upward one-step F1 (descriptive) | 0.22 | 0.63 | 0.87 |
| **Outcome** | fail; 0 | not repaired; 0 | single steps only; 1 |

## Errors by relation and set size (copies8, d = 256, seed means)

Single-hop F1 at set sizes 1 / 2–8 / 9–16. Empty rejection at size 0 is 1.00 for every relation and decoder.

| Relation | original | global | per-relation |
|---|---|---|---|
| `child` (up) | **0.14** / 0.90 / 0.91 | 0.55 / 0.96 / 0.88 | 0.91 / 0.95 / 0.84 |
| `parent` (down) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `owns` | 1.00 / 1.00 / 0.99 | 1.00 / 0.99 / 0.99 | 1.00 / 1.00 / 0.99 |
| `made-in` | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.99 |
| `step` | 0.98 / 0.96 / 0.99 | 1.00 / 0.95 / 0.98 | 1.00 / 0.96 / 0.98 |
| `flip` | 1.00 / 0.98 / 0.99 | 1.00 / 0.98 / 0.99 | 1.00 / 0.99 / 1.00 |
| `near` | 0.97 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `likes` | 0.94 / 1.00 / 0.98 | 0.99 / 0.99 / 0.94 | 0.99 / 1.00 / 0.97 |

The upward hop's threshold trades singletons against large sets: at size 9–16, F1 falls from 0.91 to 0.84. Large
input sets produce stronger outputs, because the hop is linear and their merged targets add up. A lower threshold
admits more non-members there.

## Held-out 2-hop by type (copies8, d = 256; post hoc, descriptive)

| Type | original | per-relation |
|---|---|---|
| **`child/child`** | **0.01** | **0.27** |
| `near/near` | 0.79 | 0.81 |
| `child/likes` | 0.75 | 0.82 |
| `child/parent` | 0.90 | 0.95 |
| `near/flip`, `parent/likes`, `likes/made-in` | 0.96–0.99 | 0.97–0.99 |
| `flip/step`, `step/near`, `flip/flip`, `flip/near` | 0.96–1.00 | 1.00 |

In `child/child` the intermediate vector is never thresholded, so the second upward hop starts from an already
weakened parent code. By the one-step scale of about 0.81, the grandparent's output would be near 0.81² ≈ 0.66 of
its code. **[hypothesis]**: that compounding is consistent with the result but was not measured directly. A
threshold calibrated on single steps cannot cover it.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| `child` near −2 to −3; fan-out relations near 0 | Held: `child` −1.5 to −2.0; `parent` and `owns` 0 to −1.0 |
| Single steps repaired under per-relation | Held |
| `global` lands between −1 and −2 and does not pass | Held: −1.0 to −1.5, not repaired (edge F1 0.946) |
| The control keeps passing | Held: 4/4 under both |

## Computation

Measured; nondeterministic.

- **Wall time:** 57 s on 8 single-threaded workers.
- **Calibration:** 3.3 s in total across the 8 checkpoints (sampling and scoring at 11 grid values).
- **Evaluation:** 375 s in total, 12–19 s per decoder and checkpoint.
- **Peak memory:** largest peak RSS 553 MiB.
- **Held-out per-type read:** 4 checkpoints × 2 decoders, about 1 minute.
- **Tuning:** only the contracted calibration.

## Limits

- One fixture and two values of d. This is a decoder repair, not a scaling result.
- Calibration queries came from the training distribution. Their overlap with evaluation (12.6–13.5%, almost all
  empty and one-member sets) was dropped, not resampled.
- A per-relation threshold cannot follow chain depth or input size. That is where it fails: `child/child`, and
  the upward hop on 9–16 sets.
- The compounding explanation for `child/child` is not tested.

## Next step

The user's decision. The contract's reading of "single steps only" points to the mapping objective: specifically,
how the upward hop's shrinkage behaves under composition. The deferred options (learned thresholds, normalised
codes, merge-consistent targets) remain as the external review listed them.
