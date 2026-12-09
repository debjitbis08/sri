# Phase K.5 outcome-ranked curiosity

Frozen 2026-12-09 before implementation. Compare a new opt-in policy to
both completed curiosity policies using one preparation checkpoint, the
four seed-791 layouts, the 32-step allowance, and the frozen world,
evaluator and G-K5-1 criteria. Keep the existing policies and receipts.

## Decision rule

Use the previous plan policy's numeric question generator. Score at most
the inherited option cap (24) per decision, taking the previous winner
first, then the best row per question and target, then remaining rows in
the previous order. Compute two conditional continuations per emitted
question at its predicted prefix endpoint.

- Acquisition success establishes the existing possession relation for
  the target. Seek a real goal route or an executable next task option
  from that successor. A provisional guarded interaction with a feasible
  prefix is reported as a next prerequisite, with the goal unresolved.
- An intervention or motion may use an optimistic relational successor
  only when the existing model supplies the corresponding observable
  state or pose change. With no such successor, the informative branch
  has no estimated continuation.
- An inconclusive outcome leaves the endpoint unchanged. Remove the
  tested root action, search for the next task option, and otherwise
  estimate recovery as the shortest real return to the original node
  plus one decision to reconsider. A fresh alternative at the same node
  costs one step. Report unavailable recovery explicitly.

Count prefix and probe, downstream primitives, and recovery against
remaining episode time. The utility of a goal route is its unused
episode fraction. The utility of a next task option is that fraction
times its existing candidate relevance. Use held or proposed object's
appearance fit transformed from cosine to [0,1], with existing
relational rejection giving zero and no role candidate giving zero.
Use equal weights for the informative and inconclusive scenarios as
a declared decision surrogate. An inconclusive branch earns only the
utility of a viable task continuation and carries its recovery cost.
Score the mean branch utility minus half the recovery fraction. If
recovery is unavailable, use the time remaining after probing as its
cost bound. Break ties with lower recovery and the original order. When no
candidate has a modeled useful informative continuation, retain the
original order. Neither an unobserved binding nor a null observation
updates evidence. Retain prefix verification and actual outcome-based
replanning and release behavior from the completed policy.

## Verification

Test a generic paired choice where a cheap low-relevance interaction
competes with a probe that can unblock a plausible goal plan. Test
cost and recovery effects, and check the first decision after pickup.
Run full frozen G-K5-1 and both historical K.4 gates. Compare the two
baseline action/evidence traces to their completed receipts. Record the
first within-state ranking divergence per layout, both probes, full
prefixes, branch continuation and recovery estimates, and the first
executed action difference. Unit fixtures and seed 791 only. Use
`experiments.k5_cost_ledger` from the first execution and stop after
at most two targeted mechanical fixes.

## Compute and prior work

Let Q be the inherited 512-pose cap, A the operator count, N the active
entities, and M the emitted question count (at most 24). Per decision
the extension evaluates at most 2M continuation waves and M recovery
waves with O(QA) expanded successor rows each, plus the inherited
relational contact and guard work. Keep the waves sequential and
share identical endpoint continuations when practical. Additional
scoring storage is O(M), outside the inherited wave workspace and
numeric divergence receipt. No extra optimizer, examples, fitted
probability model or persistent checkpoint bytes. Keep measurements
separate from deterministic receipts.

This is a finite-horizon approximation to value of information based
on candidate consequences. Howard analyzes downstream choices under
explicit probabilities. Our two scenarios expose recovery costs
without estimating probabilities. The selected model can miss
successors or offer optimistic ones that fail in the world. Compare
against the cheaper previously frozen action and plan rankers.
[Shared review](prior-work.md#2026-12-09--k5-outcome-ranked-curiosity)
