# Set operator norm-relative decoder v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-norm-decoder-v1-proposal.md)
after the [count-target results](set-operators-count-target-v1-results.md). Results will go in
`docs/set-operators-norm-decoder-v1-results.md`.

## Background

At copies8 (n = 688), d = 256, the count-preserving mapping target removed the upward shrinkage: one hop carries
0.97 of the target's code, and two hops carry 0.93. The decoder still decides membership by vᵀx_b + β > τ, with
one learned bias β (−β ≈ 8.4) for all candidates.

Under count training, 35% of parents' own codes, and 69% of grandparents' two-hop outputs, fall below that bias.
With calibrated per-relation thresholds, the count fits reach:

| Read | Value |
|---|---|
| `child/child` F1 | 0.78 |
| Held-out 2-hop F1 | 0.973 |
| Gate | seed mean passes, 2 of 4 seeds |

The candidate cause is unequal code strength against one shared bias.

## Question

On the existing count-target checkpoints, does scoring each candidate relative to its own code strength repair the
remaining shortfall, compared with the calibrated bias decoder? What does it cost through interference from
weak-coded candidates?

## Decoders

All decoders apply only to gated reads: single-hop acquisition, and the final output of singleton and set chains.
The learned vectors, operators and intermediate hops are unchanged. As before, a chain is decided by its final
relation's threshold.

| Decoder | Score for candidate b | Threshold |
|---|---|---|
| `bias-cal` (comparison) | vᵀx_b + β | per-relation τ_r on the grid +1.0 … −4.0, step 0.5 (threshold calibration v1) |
| `norm-cal` (main) | vᵀx_b / ‖x_b‖² | per-relation τ_r on the grid 0.30 … 0.80, step 0.05 |
| `norm-global` | vᵀx_b / ‖x_b‖² | one τ on the same grid |

**[derived]**

- For an exact code, the norm-relative score is 1 for each member, whatever its norm.
- With orthogonal codes it equals the count of b in v.
- With correlated codes, a non-member c scores x_cᵀv / ‖x_c‖², so interference grows as 1/‖x_c‖² for weak-coded
  candidates.
- β is not used.

**Calibration.** The procedure is threshold calibration v1's: 100 batches of 64 queries per checkpoint from the
training sampler, random stream `default_rng([2036, seed])`, evaluation duplicates dropped. Each threshold is
chosen by mean per-query F1, where an empty truth scores 1 only for an empty prediction. Ties go to the value
closest to 0.5. Thresholds are chosen per checkpoint.

**Not gated.** Canonical decoding of input codes and the entity-set readout keep the learned score vᵀx_b + β.

## Conditions

No training. Checkpoint hashes are verified against their records.

| Checkpoints | Role | Decoders |
|---|---|---|
| copies8 d = 256, count target (count-target v1), seeds 450–453 | **main** | `bias-cal`, `norm-cal`, `norm-global` |
| copies8 d = 256, original target (scaling v1), seeds 450–453 | secondary, descriptive | `bias-cal`, `norm-cal` |
| copies8 d = 384, original target (scaling v1), seeds 450–453 | control: passes under the original decoder | `norm-cal` |

## Measures

- **The full original gate,** for each decoder and condition: seed mean, per-seed pass and failing checks, and
  values.
- **`child/child` F1** and every held-out 2-hop type.
- **Empty answers:** every empty-rejection check.
- **Large sets:**
  - single-hop F1 per relation at 9–16 members;
  - set-chain F1 at 9–16 members for held-out 2-hop, length-3 novel and length-3 trained-adjacent types. The
    length-3 novel read is the one that fell from 0.96 to 0.90 under count targets, and stays visible.
- **Sibling pairs** decoding to exactly the parent.
- **The chosen thresholds** per relation and seed, and the calibration curves.
- **Costs,** for calibration and for evaluation separately.

## Predictions

**[hypothesis]**

- Under `norm-cal`, the `child` threshold sits near 0.5–0.7, and `child/child` rises above 0.78.
- Interference from weak-coded candidates lowers precision somewhere. The likeliest places are large sets and
  fan-out relations, whose outputs carry several members.
- The control keeps passing.

## Decision rule

**Validity.** A checkpoint whose hash differs from its record is not read. If more than 10% of calibration queries
are evaluation duplicates, that is reported, and calibration continues on the rest (as in v1, where it was about
13%).

**Main reading:** `norm-cal` against `bias-cal`, on the count checkpoints.

| Outcome | Condition | Stated as |
|---|---|---|
| **Repaired** | `norm-cal` passes the gate on the seed mean and in ≥ 3 of 4 seeds | Scoring relative to candidate code strength turns the count-target recipe into a reliable pass at this point |
| **Better, not reliable** | Not repaired, but `child/child` F1 ≥ 0.80 and seed passes ≥ `bias-cal`'s (2) | Candidate code strength explains part of the shortfall |
| **Not better** | Otherwise | Candidate-relative scoring does not explain the remaining shortfall |

**Interference cost,** flagged with any outcome. Each item is compared with `bias-cal` on the same checkpoints,
seed means:

- any empty-rejection check falls below 0.95, or falls by more than 0.02;
- single-hop F1 at 9–16 members falls by more than 0.05 on any relation;
- any 9–16 set-chain F1 read falls by more than 0.03;
- sibling-pair exactness falls below 0.95.

**Control.** `norm-cal` passing the d = 384 control in fewer than 3 of 4 seeds is flagged as harming a passing
point.

`norm-global` and the secondary original-target read are reported, not classified.

**Scope.** Decoder only, at one fixture and d. This is not a scaling result, and it does not test why code norms
fell. Any follow-up is the user's decision.

## Prior work

**[familiar]**

- Norm effects in dot-product scoring are known. Embedding norm acts as a per-item prior (popularity bias in
  dot-product retrieval and recommendation). Cosine or normalized classifiers (e.g. NormFace, cosine softmax)
  remove it.
- The score here normalizes by the candidate's squared norm only, not by ‖v‖. That makes it the projection
  coefficient, which counts multiplicity for orthogonal codes.
- **Known failure mode:** normalizing amplifies small-norm items, which the interference reads check.

## Scaling

- The decoder costs the same as the dot product plus one division per candidate: n stored norms.
- It adds no parameters beyond the thresholds.
- It removes dependence on the absolute code norm, but not on crosstalk. Crosstalk grows with n/d (frame-bound
  geometry), so the threshold may still need calibrating with scale.

## Computation contract

**Theoretical costs.**

- Calibration: 6,400 one-hop queries per checkpoint, scored at 11 grid values for each scoring rule.
- Evaluation: 3 + 2 + 1 = 6 decoders across the conditions, each run on 4 checkpoints (24 full scaling v1
  evaluations).

**Expected time:** 12–19 s per evaluation single-threaded. With 8 workers the run takes about 2–4 minutes.

**Hard cap: 20 minutes.** After the cap no new evaluation starts, and finished parts are kept.

The one-thread math-library limit is set before numpy is imported. Measured costs go to
`reports/set-operators-norm-decoder-v1-runtime.json`. No training, and no tuning beyond the contracted calibration.

## Runner and commands

`experiments/set_norm_decoder.py` imports `experiments/set_threshold_calibration.py` for its
threshold hooks, and generalizes the calibration to the norm-relative score.

```
.venv/bin/python -m experiments.set_norm_decoder
EV_SMOKE=1 .venv/bin/python -m experiments.set_norm_decoder   # seed 450 only, 10 calibration batches
```

Reports: `reports/set-operators-norm-decoder-v1{.json.gz,-summary.json,-runtime.json}`.
