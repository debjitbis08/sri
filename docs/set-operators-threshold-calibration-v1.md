# Set operator threshold calibration v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-threshold-calibration-v1-proposal.md)
after the [margin and threshold diagnostics](set-operators-margin-threshold-posthoc.md). Results will go in
`docs/set-operators-threshold-calibration-v1-results.md`.

## Background

At copies8 (n = 688), d = 256, the scaling v1 fits fail the gate in 0 of 4 seeds, and the post hoc reads located
the failure:

- The one-step upward hop (`child`) ranks the right parent first for every child. But 77.7% of those outputs score
  below the decision threshold (score > 0, i.e. x_bᵀ v + β > 0), so they return nothing.
- Lowering the threshold, as an oracle, recovered the upward hop (F1 0.22 → 0.88 at τ = −2) with empty answers
  intact. It also cost other reads at lower values.
- None of the five tested global thresholds (0 to −4) passes the seed-mean gate. The best, τ = −2, falls short by
  0.003 on held-out 2-hop F1.

Those thresholds were picked by looking at evaluation results. This contract chooses them from single-step training
data instead, and asks whether that transfers to untaught chains.

## Question

Can thresholds calibrated only on newly sampled single-step queries from the training distribution make copies8 at
d = 256 pass the original gate, including untaught chains? Do per-relation thresholds do better than one global
threshold? Is a passing point (d = 384) left intact?

## Decoders

The decision becomes score > τ, with β unchanged. Three decoders are compared, all on the same checkpoints and the
same calibration queries:

| Decoder | Threshold |
|---|---|
| `original` | τ = 0 for every relation |
| `global` | one τ_g, calibrated over all relations |
| `per-relation` | τ_r for each of the 8 relations, calibrated separately |

- **Grid,** fixed in advance: τ ∈ {+1.0, +0.5, 0, −0.5, −1.0, −1.5, −2.0, −2.5, −3.0, −3.5, −4.0}.
- **Composition rule:** a chain is decoded with the threshold of its final relation. Intermediate vectors are
  unchanged and are never thresholded.
- **Where the threshold applies:** to every gated read, which means the single-hop acquisition reads and the
  outputs of singleton chains and set chains. Order and identity use chain outputs, so they follow the same rule.
- **Untouched:** canonical decoding of an input code and the entity-set readout carry no relation. Neither is
  gated, so both keep τ = 0.

## Calibration data and rule

**Queries.** Per checkpoint, 100 batches of 64 are drawn with scaling v1's training sampler (`set_scaling.batch`:
windowed sets, sizes 0–8, relations uniform). The random stream is `default_rng([2036, seed])`, which is not used
by training, evaluation or probes. Labels are the exact one-step images.

- Any query identical to an evaluation query (same relation and set) is dropped, and the number dropped is
  reported.
- Nothing from chains, held-out types or evaluation scores enters calibration.

**Per-query score.** F1 between the predicted set and the true image, where an empty truth with an empty prediction
scores 1 and an empty truth with any prediction scores 0.

**Choosing τ.**

- `per-relation`: for each relation, the grid value with the highest mean per-query score on that relation's
  queries.
- `global`: the grid value with the highest mean over all queries.
- Ties go to the value closest to 0.
- Thresholds are calibrated per checkpoint, because each seed has its own β and codes.

## Conditions

| Fixture, d | Role | Seeds |
|---|---|---|
| copies8, 256 | main (fails at τ = 0) | 450–453, scaling v1 group A checkpoints |
| copies8, 384 | control (passes at τ = 0) | 450–453, scaling v1 group A checkpoints |

Checkpoint hashes are verified against their records. There is no training. The grown family is left out, to keep
its coverage gap from confounding the read.

## Measures

- **The original gate, unchanged** (scaling v1 definitions and thresholds), for each decoder: seed mean, per-seed
  pass and failing checks, and values.
- **Errors by relation and set size:** single-hop F1 and empty rejection per relation and stratum (0, 1, 2–8,
  9–16), from the acquisition reads.
- **Upward hop:** one-step `child` F1 over all people with a parent.
- **The calibrated thresholds** per relation and seed, and the calibration score curves over the grid.
- **Costs:** calibration (sampling plus scoring over the grid) and evaluation, reported separately.

## Predictions

**[hypothesis]**

- `per-relation` gives `child` a threshold near −2 to −3, and the fan-out relations (`parent`, `owns`) one near 0.
- On copies8 at d = 256, single steps are repaired under `per-relation` (acquisition precondition met). Whether the
  chain gate passes is the open question.
- `global` lands between τ = −1 and −2 and does not pass.
- The control keeps passing under both calibrated decoders.

## Decision rule

**Validity.** A checkpoint whose hash differs from its record is not read. If more than 10% of calibration queries
are dropped as evaluation duplicates, that is reported, and calibration proceeds on the rest.

Each calibrated decoder is classified on the main case:

| Outcome | Condition | Stated as |
|---|---|---|
| **Repaired** | Gate passes on the seed mean and in ≥ 3 of 4 seeds | Single-step calibration transfers to untaught chains here. A cheap practical repair for copies8 at d = 256, not a new scaling result |
| **Single steps only** | Acquisition precondition met (single-hop set F1, single-hop empty rejection, edge F1 and edge empty rejection all ≥ 0.95, seed mean), but the gate fails | Calibration repairs single steps but does not transfer to chains. This points to studying the mapping objective next |
| **Not repaired** | Acquisition precondition not met | Single-step calibration is not enough even for single steps |

**Control.** A calibrated decoder that leaves copies8 at d = 384 passing in fewer than 3 of 4 seeds is flagged as
harming a passing point, whatever its main-case outcome.

`global` and `per-relation` are compared on the same seeds. If both are repaired, the simpler `global` is noted as
sufficient.

**Scope.** One fixture and two values of d. This is a decoder repair, not a scaling result. Learned thresholds,
normalised codes and merge-consistent mapping targets are deferred. Any follow-up is the user's decision.

## Prior work

**[familiar]**

- Relation-specific decision thresholds tuned on held-out data are standard in knowledge-graph triple
  classification: the neural tensor network of Socher et al. 2013, and TransH (Wang et al. 2014), choose one
  threshold per relation on a validation set.
- In multi-label text categorization, per-category thresholds (Yang 2001, "A study of thresholding strategies for
  text categorization") are a known gain over one global threshold.

The design follows these, with validation queries drawn from the training distribution. The new question is whether
a threshold chosen on single steps transfers to composed chains. Known failure mode: thresholds tuned on the
evaluation set overstate the gain. That is excluded here by drawing calibration data from a separate random stream
and dropping evaluation duplicates.

## Scaling

- Calibration cost per checkpoint is O(Q · (d² + n·d) + Q · n · |grid|) for Q queries. It adds R thresholds, where
  R is the number of relations.
- A per-relation threshold cannot follow per-entity variation. The 21% of parents at copies8 d = 256 whose own
  codes score below τ = 0 are reached only to the extent that τ_child is low enough for all of them.
- If code norms keep falling with n at fixed d, per-relation thresholds would need to be recalibrated with scale.
  They do not remove the scale dependence; this contract tests them only as a repair at one point.

## Computation contract

**Theoretical costs.**

- Calibration: Q = 6,400 queries per checkpoint, one forward hop each, scored at 11 grid values.
- Evaluation: 3 decoders × 8 checkpoints, each the full scaling v1 evaluation (windowed).

**Expected time.** Single-threaded evaluation at copies8 took about 15–20 s per decoder and checkpoint in the
threshold sweep. With 6 workers the whole run should take about 3–5 minutes.

**Hard cap: 20 minutes.** After the cap no new evaluation starts, and finished parts are kept.

Measured costs, calibration and evaluation separately, go to
`reports/set-operators-threshold-calibration-v1-runtime.json`. No training and no tuning beyond the contracted
calibration.

## Runner and commands

`experiments/set_threshold_calibration.py`. It sets the one-thread math-library limit
before importing numpy.

```
.venv/bin/python -m experiments.set_threshold_calibration
EV_SMOKE=1 .venv/bin/python -m experiments.set_threshold_calibration   # seed 450 only, 10 calibration batches
```

Reports: `reports/set-operators-threshold-calibration-v1{.json.gz,-summary.json,-runtime.json}`.
