# Proposal: norm-relative decoder v1

2026-11-09. External review of the [count-target results](set-operators-count-target-v1-results.md), pasted by the
user. Recorded as received, lightly formatted.

This is stronger progress than "another limitation" alone suggests. The count target removed the predicted
shrinkage, and count targets plus calibrated thresholds raised:

- child/child F1 from 0.27 to 0.78 compared with calibrated original checkpoints.
- Overall held-out two-hop F1 from 0.875 to 0.973.
- Full-gate passes from 1/4 to 2/4 seeds, with the seed mean now passing.

The contract's verdict still stands. But the combined intervention substantially improves the difficult chain; it
is not stuck at 0.32 once calibration is included.

The remaining evidence points toward unequal code strength interacting with the shared learned bias. Even an
almost-correct grandparent vector can fail when that grandparent's own embedding is too weak to decode. The mapping
intervention supports the shrinkage explanation; the reason code norms decreased remains untested.

My next choice would be a decoder-only test on these checkpoints, not another training run. Specifically, score
each candidate relative to its own squared code norm:

    score(b) = vᵀ x_b / ‖x_b‖²

Then calibrate a threshold using the same separate single-step calibration procedure. This makes an exact candidate
vector score 1 against itself, regardless of its norm. It leaves the learned vectors and intermediate hops
unchanged.

Compare it against count targets with the existing calibrated decoder. Check the full gate, child/child,
individual seeds, empty answers, and large sets. Normalising this way can also amplify interference from
small-norm candidates, so success is not guaranteed.

Two cautions matter:

- 2/4 passing seeds is not yet a reliable repair.
- "No cost flag" does not mean no regression: large-set novel three-hop F1 fell from 0.96 to 0.90. Keep that read
  visible in the next comparison.

This would cheaply test whether candidate-dependent code strength explains the remaining shortfall before changing
training again.
