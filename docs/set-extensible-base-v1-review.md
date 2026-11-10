# Review of extensible-base v1 draft

2026-11-10. Review only; contract unchanged, no experiment run.

The partial-reset experiment is a useful test of whether this base-training
intervention improves a fixed introduction procedure. It is not an exhaustive
test of core consolidation capacity or of training for acquisition generally.

## Findings before freezing

1. **Outcome function is incomplete (contract lines 122–136).** B/P1/R passing
   with P2 failing has no outcome. P1 falling more than .05 below plain also has
   no outcome, and exactly +.05 overlaps the two P1-fail branches. Define
   exhaustive, disjoint cases and require joint seed masks, including B.
   Require P2 before naming placement-plus-composition success. R is intentionally
   oracle-only here, so call it R_oracle rather than v1 R unchanged.

2. **Oracle facts do not make the replay algorithm an upper bound (31–44,
   149–151).** Exact labels sampled uniformly at a fixed replay ratio do not
   dominate targeted replay, different schedules or memory-assisted prediction.
   A negative result limits these reset schedules plus this fold-in procedure.
   It cannot locate the cause in the loss rather than the base. A positive result
   supports oracle-type placement/composition/retention for a duplicate structure,
   not full typed consolidation. Treat the schema analogy as an analogy, not a
   theoretical easiest-case guarantee.

3. **Causal attribution omits the old code table (198–207).** Frozen old codes
   participate in candidate scoring, replay inputs and mapping targets. Resets
   change them as well as operators and beta. Thresholds affect evaluation, not
   the fitted loss. The recipe is the same functional form, not the same
   optimization problem. Ranking and own-threshold margins do not isolate a
   calibration effect, especially when plain parent/child rankings already saturate.
   Report full old/new true and false score distributions, beta and thresholds;
   keep the primary claim about the complete trained base. A cosine sign is a
   diagnostic, not a necessary or sufficient mechanism test.

4. **Recovery exposure is not matched by global update count (70–72).** Fold-in
   spends 8/9 of its queries on the new copy; base training samples windows across
   the full graph. A 2,250-update tail therefore does not give a reset copy the
   fold-in exposure budget. Record input/target participation per copy and class
   since its last reset, together with per-copy B. Fix zero-based reset indices,
   before/after-step ordering and random-reset stream explicitly. This does not
   require extending the run; it prevents interpreting recent undertraining as
   inability to support acquisition.

5. **Oracle-only evaluator needs an explicit adaptation (98–109).**
   `set_new_entities.evaluate` constructs learned executors, accesses resp typing
   and returns R as oracle AND resp. Specify an oracle-only path and compare its
   P1/P2/R_oracle to the saved plain reports. Preserve metric definitions, not the
   incompatible wrapper. Specify base-specific z standardization and exclude
   fitted copy 7 from its reference centroids. Include per-class accuracy.

6. **Retention diagnosis misses its main known site (113–114).** Old-chain
   interference dominated v1. Add first-divergence hop, new-entity intrusion and
   margins along old chains. Fixed old single-hop inputs have fixed old-candidate
   scores; after a new candidate is re-encoded, later hop inputs can change.

## Prior-work verification

**[read: primary §3, Algorithm 1, §4.1 and tables]** Opened
[Chen et al. active forgetting](https://arxiv.org/html/2307.01163v3) directly.
Search/open date 2026-11-10; searched within the paper for optimizer and 62.7.
The reported XNLI figures are supported. Algorithm 1 resets embedding optimizer
state and restarts an embedding learning-rate schedule. §4.1 also selects the
forgetting checkpoint by validation perplexity. The proposed fixed-rate,
partial-row, fixed-final-checkpoint recipe is an inspired variant. Add these
differences; a fetched summary alone should not be tagged full-text read.

**[abstract]** Reopened [GEN](https://arxiv.org/abs/2006.06648): it learns networks
for seen/unseen and unseen/unseen links. The paper does not establish that its
total deployment cost exceeds resets plus repeated thousands-step fold-ins.
Describe resets as the simpler implementation, not a demonstrated cheaper
end-to-end alternative. No novelty search performed.

## Scope recommendation

Keep the three proposed reset bases, original sampling, oracle-only scope and
existing fold-in arms for a first test. No additional full-normfix sweep or gate
fits are required for the narrow claim. Preserve the same training/query streams
apart from an independent reset RNG. Whole-copy versus random-reset differences
can also reflect damaged-edge topology and intact-neighbor support; neither arm
establishes acquisition beyond repeated structures.

## Computation reporting

Update counts add up. Explicitly inherit all runtime fields from
`computation-reporting.md`; include base calibration grid selection, new probes,
plain reproduction and smoke costs. Separate saved model bytes from optimizer,
fixture/replay and temporary workspace. State resume granularity: mid-fit resume
requires Adam/RNG state; otherwise it means completed-job reuse. Historical base
cost must be included or marked missing in an end-to-end comparison.

All local findings are **[read: contract/results/code]** or **[derived]**;
proposed diagnostics are **[proposal]**. No new scientific result is asserted.
