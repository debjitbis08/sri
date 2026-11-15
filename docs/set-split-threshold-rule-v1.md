# Split code threshold rule v1: the lowest taught-exact threshold on fresh seeds (contract)

2026-11-16. Frozen when committed with `experiments/set_split_threshold_rule.py`. A confirmation of one post hoc
finding of [split code pressure v1](set-split-pressure-v1-results.md#post-hoc-the-threshold-and-the-decoder), run
under the user's "go with your decisions". Small on purpose.

## Background

- **[read]** With no pressure, a `child` relation taught in four contexts is ranked first in four others in 0.88
  of queries and is answered at 0.20 under pressure v1's threshold rule.
- **[read, post hoc]** The taught contexts leave a range of thresholds equally good. With the lowest of them the
  withheld `child` was answered at 0.75 (0.70–0.86) in `dense`. That rule was found after seeing seeds 464–467.

## Question

Does the rule, fixed beforehand, answer the withheld `child` on fresh seeds, and what does it cost on the
relations that were told?

## Setup

- **Model and training:** pressure v1's `dense` arm unchanged (eight contexts at d = 96, `child` and `near` taught
  in contexts 0–3 only, 16,000 updates). Seeds 468–471, not used before. No pressure arm: this study is about the
  read.
- **Rule.** For each relation, the lowest threshold on the grid at which the mean singleton F1 over the taught
  contexts 0–3 equals its maximum. Grid for the trained score: −8 to 8 in steps of 0.25. Grid for cosine: 0.05 to
  0.95 in steps of 0.05. No answer from contexts 4–7 enters the rule for `child` or `near`. The same rule is
  applied to every relation.
- **Decoders.** The trained score is primary. Cosine between the hop's output and the candidate's code is
  secondary.

## Reads

Singleton queries, non-empty F1 and empty-answer rejection: `child` and `near` on contexts 4–7; the five told
relations on contexts 4–7; all seven relations on contexts 0–3. For reference: the ranking and pressure v1's
calibrated F1.

## Readings, fixed before the run

| Reading | Rule |
|---|---|
| `fits` | taught single-hop F1 at the trained threshold ≥ 0.95 in 3 of 4 seeds |
| `answered` | withheld `child` F1 ≥ 0.90 in 3 of 4 seeds, trained score |
| `replicates` | withheld `child` F1 seed mean ≥ 0.70 and ≥ 0.60 in 3 of 4 seeds, trained score |
| `no cost on told` | told relations on contexts 4–7: mean F1 ≥ 0.98 and mean empty rejection ≥ 0.95, trained score |
| `cosine answered` | as `answered`, with cosine |

**Expectations [hypothesis]:** `fits`; `replicates`; not `answered`; `near` at about 0.67 (the `step` neighbour
only); some cost in empty rejection on told relations, because the lowest threshold sits next to the false side.

## Prior work

No search was made for this confirmation. **[familiar]** Choosing a decision threshold on held-apart data and
its failure under a shift between calibration and test conditions are standard (threshold calibration, covariate
shift). The rule here is the choice of the end of an interval the calibration data cannot tell apart, in the
direction that favours recall. Nothing is added beyond an internal control. Shared notes:
[threshold calibration v1](set-operators-threshold-calibration-v1-results.md).

- **Predicted without a run [derived]:** the rule cannot lower taught F1, and it can only raise recall and lower
  rejection elsewhere.
- **Known failure mode:** a lowest threshold has no margin on the false side, so false positives and failed
  rejections are the expected cost. Both are read.
- **Cheaper alternative:** none needed; the read costs seconds after training.

## Limits

One arm, one dimension, exact copies, four seeds, singleton queries only. Sets and chains under the rule are not
read. A pass would not show the rule is right for large sets, where low thresholds cost precision in the flat
line.

## Computation

- 4 fits × 16,000 updates at about 14 ms per update: about 15 CPU minutes, 4–5 minutes wall on 4 workers. Reads:
  O(contexts × relations × thresholds × 86 × d) per fit, seconds.
- Persistent: one state per fit (0.56 MB). Runtime in `reports/set-split-threshold-rule-v1-runtime.json`.
- Mechanics check before freezing: on the saved `dense` state of seed 464 the rule gives the post hoc read's
  threshold and withheld F1 exactly.

## Reproduce

```bash
EV_WORKERS=4 .venv/bin/python -m experiments.set_split_threshold_rule
```
