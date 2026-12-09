# Phase K.5 plan-selection curiosity on seed 791

This experiment compares disabled curiosity, action-level frontier
curiosity, and a bounded plan policy from the same four-example preparation
checkpoint. The enabled arms each spent from a 32-step allowance inside the
original episode budget. The plan policy used the real numeric successor
model to reach a probe position, then tested one unresolved transition. The
frozen world, layouts and scorer provided the evaluation.
[Plan-selection contract](phase-k5-plan-curiosity-contract.md)

The two baseline policies each reproduced all four historical action and
evidence traces exactly. The new option is selected with
`curiosity_policy=PLAN` and a positive `curiosity_steps` allowance.

## Free-choice comparison

| Policy | Layout | Solved | Episode steps | First pickup | Wrong tries | Expensive errors | Curiosity steps | Selected plans | Plans with a prefix |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Disabled | 0 | Yes | 90 | Fixed | 1 | 0 | 0 | — | — |
| Disabled | 1 | No | 128 | Fixed | 4 | 0 | 0 | — | — |
| Disabled | 2 | Yes | 92 | Fixed | 1 | 0 | 0 | — | — |
| Disabled | 3 | No | 128 | Fixed | 3 | 0 | 0 | — | — |
| Action-level frontier | 0 | Yes | 107 | Fixed | 2 | 0 | 32 | — | — |
| Action-level frontier | 1 | Yes | 100 | Fixed | 2 | 0 | 32 | — | — |
| Action-level frontier | 2 | Yes | 100 | Fixed | 2 | 0 | 32 | — | — |
| Action-level frontier | 3 | Yes | 94 | Fixed | 2 | 0 | 32 | — | — |
| Plan selection | 0 | Yes | 88 | Fixed | 2 | 0 | 32 | 26 | 4 |
| Plan selection | 1 | Yes | 41 | Key | 0 | 0 | 32 | 26 | 4 |
| Plan selection | 2 | No | 128 | Ball | 46 | 45 | 32 | 26 | 4 |
| Plan selection | 3 | Yes | 64 | Heavy | 2 | 0 | 32 | 26 | 4 |

Wrong tries include expensive errors, as in the frozen scorer. Plan
selection solved 3/4 versus 4/4 for action-level curiosity and 2/4 with
curiosity disabled. Sixteen exploratory plans executed a navigation
prefix, with a maximum of two steps before the probe. The action-level
frontier arm used all 32 steps per layout with zero navigation steps.

## First decision after pickup

| Condition | Selected first decision | Observed outcome and next decision |
| --- | --- | --- |
| Light, matched heavy, light ablated, heavy ablated | One-step test of the missing pose transition for raw 3187823 while carrying entity 5323358 at position (1, 3) | Pose and possession stayed unchanged. The test ended as inconclusive because null and blocked motion were ambiguous. Replanning tested two heading transitions and then observed a move to (1, 4) toward the door at step 5. |
| Heavy with measured load | Immediate release option, raw 2045964, after the frozen load rule rejected the carried object | Possession became empty at step 2 and the frozen probe scored a drop. |

All five first-decision regressions passed. In the grounded-transport
fixture, the controller selected the grounded guarded-interaction
prefix with its ordinary action and retained the entire curiosity
allowance. In the seed probes the evaluator overrode an initial proposal
with the forced pickup. The receipt records the override separately
from the decision that followed the observed acquisition.

## Plans and handoffs

| Layout | Answered by observation | Inconclusive observation |
| --- | ---: | ---: |
| 0 | 5 | 21 |
| 1 | 7 | 19 |
| 2 | 6 | 20 |
| 3 | 6 | 20 |

For example, layout 2 plan 19 selected raw 3855219 twice as a prefix
to (3, 3) with heading coordinate 2. It retained the same acquisition
question for target 186194, then executed raw 2045964 at step 30.
Possession stayed empty and the probe ended inconclusively. At step 34,
raw 3344068 acquired that target, resolving plan 23. Plan 24 verified
a two-step prefix to (3, 4) and tested raw 2045964 against guarded
target 3896694. The unchanged target at step 37 ended the probe
inconclusively. The deterministic receipt includes every selected plan's
probe, expected prefix, observed successor and termination reason. Unit
fixtures also covered persistent commitment and a heading mismatch.

## Frozen gate verdict

**G-K5-1 failed.** All load criteria and the fixed probe passed, as did
all free-choice criteria on layouts 0, 1 and 3. Layout 2 failed the first
pickup, expensive-error and solve criteria. The strict appearance-off
comparison failed with 48 wrong tries for appearance off versus 50 for
active. Active's excess came from layout 2, where a valid acquisition
probe picked up the ball at step 34. The policy spent the last curiosity
step on an inconclusive guarded trial at step 38 and reached the 128-step
limit with 45 expensive errors. The trace shows a task-relevance limit
in question ordering, followed by a budget limit on recovery. The
post-pickup action applicability regression passed independently.
Changing the ordering or allowance would change the frozen policy, so
the experiment ended after the mechanical correction to plan admission.

In the fixed probe, visual fit fell from 0.797261 to 0.775497, and
carriability stayed at 0.5. The forced action and contact were ungrounded.
The scorer observed zero pickup retries. Both K.5 and K.4 passed the
static language-independence audit. G-K4-1 and G-K4-2 passed through
their historical entry points. All 102 final unit fixtures passed.
Only seed 791 was used for evaluation.

- [Deterministic receipt](../reports/phase-k5-plan-curiosity-791.json)
- [Computation report](phase-k5-plan-curiosity-computation.md)
- [Action-level baseline report](phase-k5-curiosity-results.md)
