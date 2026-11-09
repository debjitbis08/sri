# Proposal: norm-relative decoder, wider grid v1

2026-11-09. External review of the [norm-relative decoder results](set-operators-norm-decoder-v1-results.md),
pasted by the user. Recorded as received, lightly formatted.

We now have a repair at this tested point, but with a meaningful trade-off: count targets plus norm-relative
decoding recover upward composition, while reducing precision on larger sets.

The evidence is useful in combination:

- Count targets remove the upward shrinkage.
- Norm-relative decoding then brings child/child to 1.00 and passes the gate in 3/4 seeds.
- Norm-relative decoding without count targets does not repair the chains.

But novel three-hop F1 on 9–16-member sets falls from 0.87 to 0.77 versus the calibrated count-target decoder. That
is substantial enough that I would not adopt this as the general default yet.

The next step should be a wider calibration grid, using these same checkpoints—not another training run. Most
selected thresholds hit the maximum allowed value, 0.80. We therefore have not finished testing the decoder's
precision–recall trade-off.

A small follow-up should:

- Preserve the calibration examples and selection rule; extend the threshold candidates above 0.80.
- Evaluate the full gate, child/child, sibling-pair exactness, and all reported large-set regressions.
- Keep evaluation results out of threshold selection.
- Report whether the chosen thresholds still hit a boundary.

A higher threshold may reject the extra wrong members, but it could also lose weaker correct answers. The
experiment should measure that trade-off rather than assume it resolves interference.

Also, "control unharmed" currently means its aggregate gate still passes. Its child/child F1 is only 0.59 under the
norm decoder, and the corresponding original-decoder value was not extracted. Include that comparison before
concluding the control suffered no harm.

If widening the grid preserves the repair and removes the precision cost, then cross-scale confirmation makes
sense. If it does not, we have identified a remaining limitation of this decoder rather than a reason to launch
another scaling sweep.
