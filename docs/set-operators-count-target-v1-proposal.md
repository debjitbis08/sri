# Proposal: count-preserving mapping target v1

2026-11-09. External review of the [threshold calibration results](set-operators-threshold-calibration-v1-results.md),
pasted by the user. Recorded as received, lightly formatted.

This narrows the problem to the vectors passed between hops. Changing the final threshold repairs the aggregate
one-step checks, but it cannot repair an intermediate vector before the next operation uses it.

The strongest clue is child/child: two upward hops improve from F1 0.01 to only 0.27, while the other held-out
two-hop types reach at least 0.81. Also, lowering the upward threshold hurts larger sets. Further threshold
adjustments look unlikely to provide a general repair.

I recommend testing the mapping objective next, with one small controlled experiment:

- Fixture: copies8, d = 256, four seeds, 16,000 updates. It has no coverage gap.
- Change: replace the mapping loss's deduplicated target with a count-preserving target. If two children reach the
  same parent, the mapping target contains twice that parent's vector.
- Keep membership targets boolean: the answer still contains the parent once.
- Comparison: reuse the original four runs. Evaluate the original decoder first; report the existing calibration
  procedure separately.
- Budget: four new fits, a timing check, and a hard 30-minute cap.

This removes the specific contradiction: a linear map can map each child to its parent and their sum to twice that
parent. It does not guarantee that training succeeds or that accumulated counts decode correctly.

The key measurements should be:

1. Upward output strength and direction after one and two hops, measured directly rather than assuming 0.81².
2. child/child accuracy and the full original gate.
3. Sibling merges, large sets, and empty answers, where count accumulation could introduce new errors.

If shrinkage decreases and two-hop accuracy improves, that supports the mapping-conflict explanation. If shrinkage
decreases without repairing chains, it exposes another limitation. If count accumulation damages other answers, we
learn that removing the mapping contradiction alone is insufficient.
