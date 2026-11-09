# Proposal: set operator coverage repair v1

2026-11-09. External review of the [scaling v1 results](set-operators-scaling-v1-results.md), pasted by the user,
proposing this experiment. Recorded as received, lightly formatted.

A focused repair experiment should take roughly 20–30 minutes, with a hard 45-minute runtime cap. We can reuse the
existing results and test the clearest problem without repeating the scaling sweep.

I recommend starting with the 174-entity growing world at 128 dimensions. It is small, and its failure is strongly
associated with missing training coverage.

## One small change to training

Currently, some top-level people never appear as training inputs. When a training example contains just one
entity, sample it from the whole relevant class. Keep the existing sampling for larger sets.

This gives every entity a chance to appear as an input while preserving the existing distribution of set sizes.
Whether singleton coverage is enough to repair chained reasoning is exactly what we would test.

## Compare four conditions

| Training inputs | Original loss weighting | Corrected loss weighting |
|---|---|---|
| Original sampling | Reuse existing results | Reuse existing results |
| Sampling with full singleton coverage | New runs | New runs |

Use the same four seeds and 16,000 updates as before: eight new fits, all at one world size and one vector size.
No dimension sweep, learning-rate search, or longer-training arm.

The two loss settings let us distinguish whether coverage alone helps or whether it needs the loss-weighting
correction too.

## What would count as success?

Check the original evaluation unchanged, and separately inspect the previously uncovered people:

- Does the model correctly return "nothing" when there is no answer?
- Does it pass the original single-step and chained-operation checks?
- Does performance on previously covered entities remain good?
- Is the improvement consistent across seeds?

Also count actual training appearances by entity and relation. That verifies that the proposed coverage fix really
reached the missing inputs.

If empty-answer errors improve but other checks still fail, that is a useful partial result: coverage mattered,
but was not the whole problem. If neither changes, we should reconsider the diagnosis rather than launch a larger
run.

## Keep the scope narrow

This experiment can test a repair for the coverage problem and its interaction with loss weighting. It will not
settle the scaling law, the 32-dimensional long-chain collapse, or generalization to mixed sets. Trying to answer
all of those together would recreate the expensive study.

The runtime estimate comes from the previous run's small-dimension timings; a brief timing check should verify it
before the eight fits. The cap would include training and evaluation, preserve completed results, and leave any
unfinished comparison explicitly incomplete.

My recommendation is to do this repair test first. It directly tests the strongest diagnosis from the previous run
at a small fraction of its cost.
