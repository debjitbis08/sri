# Proposal: set operator coverage check at grown8 v1

2026-11-09. External review of the [coverage repair v1 results](set-operators-coverage-v1-results.md), pasted by
the user. Recorded as received, lightly formatted.

This gives a much clearer conclusion: at grown2, the failure was repairable by teaching the missing inputs—not by
increasing vector size or training longer. The improvement across all four seeds, with both losses, makes that a
strong local result.

"Fixed-share loss isn't needed" should remain scoped to this repair at this size. The earlier evidence that loss
weighting matters in the copies family still stands.

I recommend adopting the corrected sampling as the default for future experiments, while leaving historical
results unchanged. Adoption and further testing are compatible.

Before rerunning all grown-family brackets, do one cheap check:

- grown8, d = 256, 16,000 updates, standard loss, four seeds.
- Reuse the original runs as the comparison.
- Measure actual input coverage, the original gate, and errors by tree level.
- Use a brief timing check and a firm runtime cap.

Why this point? 256 was the failing side of the largest-world bracket. If the fix makes it pass, it changes the
scaling picture enough to justify finding the new boundary. If coverage-related errors disappear but the gate
still fails, another limitation remains. If coverage errors persist, the smaller number of training appearances
becomes a concrete concern.

The repair experiment solved the clearest problem in 4.5 minutes. A single larger-world check is the most
informative next step before spending time on another sweep.
