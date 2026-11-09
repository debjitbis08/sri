# Review: set operator scaling v1

2026-11-09. External review of the unfrozen [draft](set-operators-scaling-v1.md) (commit 6306c12), pasted by the
user. A document and design review against the prior contract and runner; no files changed, no experiments run.
Recorded as received, lightly formatted.

## Findings

1. **[P1] The copies fixture does not hold set statistics fixed.** The draft samples sets across the entire
   enlarged domain. For two uniformly sampled objects, the probability that `made-in` merges them is 3/(32s − 1):
   about 9.7% at s = 1 versus 1.2% at s = 8. This changes the conflict between linear count propagation and the
   Boolean set-code target, potentially making larger fixtures easier. Singleton-chain statistics remain fixed;
   arbitrary-set statistics do not. Add a matched within-copy sampling control, and report mixed-copy sets
   separately.
2. **[P1] The convergence check cannot validate the growth conclusion.** It monitors only single-hop F1, while d\*
   also depends on composition, order, identity and rejection. Acquisition can plateau while composition continues
   improving. The pooled "more than a quarter" rule can miss under-training concentrated at the largest scale, and
   group C never checks s = 8. Monitor the gate-limiting metrics and extend training near the passing boundary at
   each scale, or explicitly restrict the conclusion to dimension required at a fixed training budget.
3. **[P1] Increasing n changes the effective training objective.** BCE is averaged over n candidates while the
   mapping-loss weight stays fixed. With bounded output sizes, positive labels receive a shrinking share of BCE as
   n grows. Fixed updates also give each entity fewer appearances as an input. A rising d\* could reflect loss
   imbalance or reduced exposure. Include a controlled comparison that addresses these effects, or state that the
   experiment measures scaling of this particular training recipe rather than representation capacity.
4. **[P2] The different grids and seed counts do not support the proposed d\* comparisons cleanly.** Groups B–D
   use different dimension grids and sometimes only two seeds, but the d\* definition requires all larger
   dimensions to pass and requests a 3-of-4 version. Free operators passing at 64 and 128 can give d\* = 64 while
   a bank failure at 96 pushes its d\* higher, even if both behave identically at every shared dimension. Compare
   matched grids and seeds for the bank-control verdict; define restricted-grid estimates and censoring explicitly.
   A decrease from d\* = 64 to 48 would not establish that the d = 32 failure was under-training.
5. **[P2] The Welch-bound comparison does not establish optimal spreading.** The draft compares mean absolute
   cosine with a bound on the maximum and concludes that the vectors are spread nearly optimally. A low mean can
   coexist with highly correlated pairs. Compare maximum cosine with the coherence bound, or RMS cosine with its
   corresponding bound; remove the optimality claim.
6. **[P2] The decision table infers mechanisms the measurements cannot distinguish.** It treats sublinear growth
   as evidence of superposition and near-linear growth as evidence of a rotated entity basis. A growth exponent
   alone establishes neither, particularly with an endpoint resolution around ±0.17 and thresholds only 0.25
   apart. Report empirical dimension growth over the tested range, incorporate grid uncertainty into the verdict,
   and reserve claims about representation structure for supporting geometry or intervention results.

The separation of deterministic results and runtime data is sound.
