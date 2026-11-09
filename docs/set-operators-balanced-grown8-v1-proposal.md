# Proposal: balanced singleton exposure at grown8 v1

2026-11-09. External review of the [grown8 coverage check results](set-operators-coverage-grown8-v1-results.md),
pasted by the user. Recorded as received, lightly formatted.

The fix helps at grown8, but it does not solve the problem. The results
(docs/set-operators-coverage-grown8-v1-results.md) distinguish two issues:

- Previously unseen people remain poorly learned. Their empty-answer error improves from 6% to 3.5%, but their F1
  when an answer exists rises only from 0.08 to 0.14—versus 0.67 for everyone else.
- The model also has broader difficulties. Both samplers fail the same single-step and composition checks. All
  four seeds are still improving, so this does not establish that 256 dimensions are insufficient.

My earlier recommendation to adopt the fix needs that qualification: it removes zero input coverage, but it is not
a demonstrated scaling repair.

I would hold off on another bracket sweep. If we do one more small experiment, the clearest question is: does
giving the missing people enough practice repair their answers at the same total training budget?

Keep grown8, 256 dimensions and 16,000 updates, but deliberately balance singleton sampling so each previously
uncovered person receives roughly the 200-plus appearances per relation that worked at grown2. Reallocate existing
singleton examples rather than adding training steps. Compare against the completed runs, and check whether
performance elsewhere deteriorates.

That would distinguish two useful outcomes:

- The top-level gap closes: the current coverage fix becomes too dilute as the world grows; balanced sampling
  helps.
- The gap persists: matching grown2's exposure is insufficient, so we should investigate which individual hops
  fail before spending more compute.

Even if the gap closes, the overall gate may still fail. That would separate the coverage problem from the broader
training problem.

One reporting typo: "It fails in 0 of 4 seeds" contradicts the tables; it should say "It passes in 0 of 4 seeds."
