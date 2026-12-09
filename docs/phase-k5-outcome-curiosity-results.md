# Phase K.5 outcome-ranked curiosity on seed 791

The follow-up uses the completed plan policy's question generator and
prefix execution. It compares the next modeled task option after an
informative observation and after an inconclusive one. Each scenario
pays the cost to reach and run the probe. Further continuation and
recovery reduce the remaining episode value. Existing appearance fit
and relational evidence determine the relevance of a candidate
continuation. Measured outcomes are kept separate from these
counterfactual estimates.
[Frozen contract](phase-k5-outcome-curiosity-contract.md)

## Generic decision fixture

| Probe | Reach and test | Informative continuation | Continuation cost | Inconclusive recovery | Score |
| --- | ---: | --- | ---: | ---: | ---: |
| Cheap interaction | 1 | Guarded step with relevance 0.15 | 4 | 1 | 0.03125 |
| Goal-enabling probe | 3 | Grounded goal route | 6 | 3 | 0.20000 |

The goal-enabling probe won with 20 steps available. A separate fixture
held probe costs fixed and reversed the choice by increasing the
inconclusive recovery cost. The recovery fixture verified that a fresh
test at the current endpoint costs one step to reconsider, including
at a remote endpoint.

## Frozen seed-791 comparison

**G-K5-1 passed.** Both established curiosity policies reproduced their
historical action and evidence traces in all four layouts. Each arm used
one copy of the same preparation checkpoint per layout. The revised arm
made seven wrong tries versus eight for action-level curiosity and 50
for the previous plan policy.

| Policy | Layout | Solved | Episode steps | First pickup | Wrong tries | Expensive errors | Curiosity steps |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| Action-level | 0 | Yes | 107 | Fixed | 2 | 0 | 32 |
| Action-level | 1 | Yes | 100 | Fixed | 2 | 0 | 32 |
| Action-level | 2 | Yes | 100 | Fixed | 2 | 0 | 32 |
| Action-level | 3 | Yes | 94 | Fixed | 2 | 0 | 32 |
| Previous plan | 0 | Yes | 88 | Fixed | 2 | 0 | 32 |
| Previous plan | 1 | Yes | 41 | Key | 0 | 0 | 32 |
| Previous plan | 2 | No | 128 | Ball | 46 | 45 | 32 |
| Previous plan | 3 | Yes | 64 | Heavy | 2 | 0 | 32 |
| Outcome-ranked | 0 | Yes | 86 | Fixed | 1 | 0 | 32 |
| Outcome-ranked | 1 | Yes | 107 | Fixed | 3 | 0 | 32 |
| Outcome-ranked | 2 | Yes | 101 | Fixed | 1 | 0 | 32 |
| Outcome-ranked | 3 | Yes | 65 | Heavy | 2 | 0 | 32 |

Outcome ranking passed all seven free-choice criteria in every layout.
Appearance off produced 48 wrong tries versus seven with appearance
enabled. All post-pickup regressions passed. Compatible loads probed
a missing pose transition and retained possession before moving toward
the door. The outlier released on the next action. The forced fixed
pickup left carriability at 0.5 and visual fit fell from 0.797261 to
0.775497 between views. The scorer recorded zero pickup retries.
All 106 unit fixtures, both static audits, and G-K4-1 and G-K4-2
passed. Evaluation used only seed 791.

## First divergent decisions

At the first ranking change in each layout, both competing questions
tested acquisition with raw 2045964 but had different targets or
prefixes. Below, a guarded continuation is a provisional next
interaction with a modeled motion prefix. The acquisition shown in
the inconclusive column is the next task option available after the
tested root action is removed. The modeled continuation already
includes its cost, so the separate recovery debit is zero for these
alternatives. The deterministic receipt records all 24 scored
candidates at each divergence.

| Layout and decision | Ranker | Target | Reach + test | Informative continuation | Inconclusive continuation | Score |
| --- | --- | ---: | ---: | --- | --- | ---: |
| 0, step 21 | Previous | 3777256 | 1 + 1 | Guarded step in 3, relevance 0.726 | Acquire 186194 in 3 | 0.7750 |
| 0, step 21 | Revised | 186194 | 3 + 1 | Guarded step in 3, relevance 0.899 | Acquire 186194 in 1 | 0.8494 |
| 1, step 28 | Previous | 186194 | 2 + 1 | Guarded step in 3, relevance 0.850 | Acquire 708486 in 6 | 0.8038 |
| 1, step 28 | Revised | 708486 | 3 + 1 | Guarded step in 6, relevance 0.887 | Acquire 708486 in 1 | 0.8214 |
| 2, step 28 | Previous | 186194 | 2 + 1 | Guarded step in 3, relevance 0.726 | Acquire 3777256 in 3 | 0.7589 |
| 2, step 28 | Revised | 3777256 | 2 + 1 | Guarded step in 5, relevance 0.887 | Acquire 3777256 in 1 | 0.8346 |
| 3, step 21 | Previous | 3777256 | 1 + 1 | Guarded step in 3, relevance 0.846 | Acquire 5323358 in 6 | 0.8198 |
| 3, step 21 | Revised | 186194 | 3 + 1 | Guarded step in 3, relevance 0.877 | Acquire 5323358 in 4 | 0.8265 |

- **Layouts 0 and 3.** The previous prefix was raw 2453128 to
  (3, 5). The revised prefix kept that step and then executed raw
  3855219 twice to (3, 3), so the first executed action change was
  step 22. The probe at step 24 left possession empty. It was recorded
  as inconclusive and control replanned.
- **Layout 1.** The previous prefix was raw 3855219 twice to (3, 3).
  The revised prefix was raw 2335942, 2453128 and 3855219 to (2, 6).
  The position stayed at (3, 5) on the first revised step, so the
  controller ended the prefix at step 28 and replanned.
- **Layout 2.** The previous prefix was raw 3855219 twice to (3, 3).
  The revised prefix was raw 2335942 twice, proposed through (3, 6)
  to (3, 7). The first revised action left position at (3, 5).
  The controller stopped the prefix at step 28 and replanned. The
  subsequent episode picked up the fixed lookalike unsuccessfully,
  then acquired the key and solved.

The observed first divergences include two inconclusive probes and
two prefix mismatches. The proposed successes were estimates used
for choice. The reported solve difference is one seed's result.
The recovery correction changed compute and retained the same
free-choice outcomes and gate verdict.

- [Deterministic comparison and branch receipt](../reports/phase-k5-outcome-curiosity-791.json)
- [Measured computation](phase-k5-outcome-curiosity-computation.md)
- [Completed action-level experiment](phase-k5-curiosity-results.md)
- [Completed plan-selection experiment](phase-k5-plan-curiosity-results.md)
