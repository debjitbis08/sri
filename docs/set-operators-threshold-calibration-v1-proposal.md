# Proposal: threshold calibration v1

2026-11-09. External review of the [margin and threshold diagnostics](set-operators-margin-threshold-posthoc.md),
pasted by the user. Recorded as received, lightly formatted.

I'd test per-relation threshold calibration first. It directly addresses the measured problem, reuses existing
checkpoints, and should cost minutes rather than another training run.

The sweep shows that lowering the threshold recovers upward answers, but eventually introduces errors elsewhere.
Different relations may need different thresholds. That is worth testing before changing the representations or
mapping objective.

One qualification: the sweep establishes that none of the five tested global thresholds passes the seed-mean gate
at d = 256. It does not rule out every possible global threshold.

A small contract could specify:

- Main case: copies8, d = 256, all four existing seeds. This avoids the grown-family coverage problem.
- Control: copies8, d = 384, all four seeds.
- Calibration data: newly sampled, labelled single-step queries from the training distribution, including empty
  and multi-member sets. No chain supervision or selection using evaluation scores.
- Three decoders: original threshold; one calibrated global threshold; calibrated per-relation thresholds. Use the
  same calibration examples and a small, predefined candidate grid.
- Composition rule: decode a chain using the threshold for its final relation, leaving intermediate vectors
  unchanged.
- Evaluation: the original full gate, individual seed results, and errors by relation and set size. Report
  calibration and evaluation costs separately.

The decisive question is whether calibration learned from single steps transfers to untaught chains. Oracle
improvements alone do not answer that.

I would defer the other options:

| Option | Why defer it? |
|---|---|
| Jointly learned thresholds | Retraining changes both the decoder and representations, making the result harder to interpret. |
| Normalised codes | Changes the geometry and scale of every operation; the current evidence does not establish that this will help. |
| Merge-consistent mapping targets | A useful mechanism experiment, but changing from set targets to count targets also changes what intermediate vectors mean. Repeated hops can accumulate multiplicities. |

If calibration passes, we have a cheap practical repair for copies8 at this point—not a new scaling result. If it
repairs single steps but leaves chains failing, that gives a clear reason to study the mapping objective next.

Also, the write-up's statement that output scale "is set by" the mapping-loss compromise is stronger than the
evidence. The observed scale is consistent with that explanation; an intervention is still needed to establish
causality.
