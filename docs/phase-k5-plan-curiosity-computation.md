# Phase K.5 plan-selection curiosity computation

The comparison shares one K.5 preparation across the disabled, action-level
and plan-selection policies. It uses feature width 32, four independent
familiar contrasts, 8/10 action coordinates and episode budgets 64/128.
Both enabled policies have a 32-step curiosity allowance. Plan selection
adds zero fit examples, parameters, optimizer updates or checkpoint bytes.
[Contract](phase-k5-plan-curiosity-contract.md)

## Cost model

Let `T` be the episode limit, `H ≤ 32` the curiosity horizon, `Q ≤ 512`
the wave cap, `A` the number of action coordinates, `N` the active entity
count, `D` the spatial coordinate width and `M` the number of emitted
questions before retry filtering. The real motion wave expands at most
`Q A` operator rows, each at inherited K.4 relational successor cost.
Wave deduplication uses numeric pose keys and each discovery stores one
predecessor index and action coordinate. Provisional contacts scan at most
`A` loci per action across `Q` poses and `N` candidates, with
`O(Q A² N)` contact checks and `O(Q A N)` temporary contact workspace.

The question table has at most `Q A + A N` rows. In addition to the
inherited local cleanliness and applicability checks, novelty filtering
costs `O(TM)` time and `O(M)` comparison workspace. Ranking takes
`O(M log M)` time. Recovering a selected prefix from its predecessors
takes `O(H)) time and stores `O(HD)` numeric words. Prefix checks
compare the observed pose, possession and scene and validate the next
action with the current model. The state is episode-local. Attempt
history takes `O(T)` words, one active prefix takes `O(HD)`, and
the bounded plan and prefix receipt takes `O(THD)`. Retained payload
sizes omit Python object and allocator overhead, which contribute to
process RSS. Durable statistics and checkpoints have the original size.

## Execution ledger

The K.5 cost ledger recorded the initial implementation, rejected
first-decision regression, targeted correction, final comparison and
historical regressions. Times include imports, construction, allocation,
and numeric execution. Commands used one BLAS thread each. The historical
regressions overlapped the initial K.5 command, so total command wall time
is an accounting sum. Linux child peak RSS is per command.

| Execution | Wall s | CPU s | Peak child RSS KiB |
| --- | ---: | ---: | ---: |
| Initial unit suite | 12.717 | 12.710 | 417,448 |
| G-K4-1 | 18.782 | 18.770 | 335,312 |
| G-K4-2 | 10.721 | 10.712 | 327,512 |
| Initial full comparison | 106.425 | 106.396 | 353,328 |
| Initial receipt analysis | 0.094 | 0.092 | 28,104 |
| Corrected unit suite | 12.980 | 12.970 | 416,004 |
| Focused pickup regression | 10.424 | 10.421 | 346,272 |
| Unit suite with grounded-transport fixture | 12.900 | 12.890 | 417,368 |
| Final full comparison | 108.035 | 108.003 | 353,204 |
| Final receipt analysis | 0.093 | See ledger | See ledger |
| Total through final receipt analysis | 293.171 | 293.1 | 417,448 |

| Final scope | Wall s | CPU s | Selections | Inference calls | Inherited wave visits | Inherited provisional edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared audit, basis and preparation | 7.726 | 7.724 | 400 | 353 | 0 | 0 |
| Disabled free-choice layouts | 23.156 | 23.143 | 438 | 511 | 164,273 | 804,590 |
| Action-level free-choice layouts | 15.083 | 15.081 | 401 | 488 | 59,016 | 294,880 |
| Plan-selection free-choice layouts | 14.485 | 14.483 | 321 | 335 | 103,015 | 511,220 |
| Other gate evaluation and replay | 45.594 | 45.584 | See receipt | See receipt | See receipt | See receipt |

Plan selection additionally ran 104 searches across the four free-choice
layouts, with 6,745 pose visits, 63,130 successor rows, 11,318 scored
questions and zero exploration-wave truncations. Its peak retained
episode payload was 205,760 bytes, including the bounded plan receipt.
The frozen checkpoint was 3,936,288 bytes. The shared preparation used
1,240 inherited optimizer steps. The free-choice episodes reported 1,760
inherited optimizer steps per baseline arm and 960 for the plan arm.
The different solved and timeout trajectories affect end-to-end cost.
These times measure full rollouts rather than isolated decision latency.

The two enabled policies and the disabled policy use the same
independent examples. Both full comparisons, the focused pickup
regression and the historical regressions count toward total experiment
cost. There was no parameter search. Historical unrecorded selection
costs remain unavailable. The deterministic receipt and the time
measurements are separate.

- Ledger `runs/phase_k5/cost-ledger.jsonl`, labels prefixed `plan-curiosity-`
- Runtime phases and review logs `runs/phase_k5/plan-curiosity-*`
