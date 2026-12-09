# Phase K.5 curiosity computation

The [follow-up contract](phase-k5-curiosity-contract.md) fixed one 32-step
allowance for the local and frontier arms. Batch size was one. The
preparation and evaluation used the frozen K.5 feature width of 32, four
independent familiar contrasts, the inherited 64/128-step episode budgets,
and 8/10 action coordinates. Curiosity added no learned parameters,
optimization, solver tolerance, training samples, or checkpoint bytes.
The numerical episode tables are released at reset. The unchanged
checkpoint contains 3,936,288 bytes, including 284 bytes of appearance and
load statistics.

## Additional operations and storage

Let `T` be the starting episode budget, `A` the action count, `V ≤ T+1`
the number of recorded contexts, `N` the entity count, and `B` the
snapshot width in integer words. The key includes `A` action-contact
coordinates. Constructing the exact key costs `O(B)`. Matching it scans
up to `V` rows, taking `O(VB)` time and temporary space for the
vectorized equality check. Updating an attempt count or observed
successor is `O(1)` after lookup. The eligibility pass adds effect
summaries and contact checks over the existing operator model, bounded by
`O(AN log(N+1))` for the sorted unique effects plus contact scans.
Selecting the least-tried primitive scans `A` counts.

The frontier BFS scans up to `A` outgoing action coordinates per visited
row. It costs `O(VA)` time and `O(V)` temporary queue and predecessor
space. Filling a shortest route of length `L` costs `O(L)` time.
Following that route costs one step and one observed-context lookup per
edge. Route execution spends the same fallback and episode budgets as a
local probe. If `K ≤ 32` fallback decisions each initiate a search,
the additional episode cost is bounded by
`O(T(VB+AN log(N+1))+KVA)`, excluding the inherited option search.

Retained key storage is `8(T+1)B` bytes at maximum observed width. The
attempt and successor coordinates take `16(T+1)A` bytes. Probe,
interaction and rejected-attempt flags add `3(T+1)A` bytes.
Widths, search arrays, route rows and event receipts add
`40(T+1)+152T+8A` bytes. The current stalled scene, key and evidence
metadata add `O(B)`. These are typed-buffer payload sizes, with process
RSS reported separately. The checkpoint adds zero bytes for either arm.

## Measured execution

Times include world construction where called, array allocation, native
numerical operations, and interpreter overhead in the command totals.
One process per command and one BLAS thread per process were used.
Two historical regressions ran concurrently with the K.5 gate command in
each round. Sum-of-command wall time is an accounting total rather than
calendar time. RSS is the Linux peak child RSS for a command. Those
values do not measure combined memory during overlapping commands.

| Ledger scope | Wall s | CPU s | Peak child RSS KiB |
| --- | ---: | ---: | ---: |
| Initial units, one fixture setup failure | 2.198 | 2.194 | 343,348 |
| Pass 1 units | 2.172 | 2.169 | 343,284 |
| Initial G-K4-1 | 18.842 | 18.832 | 335,316 |
| Initial G-K4-2 | 10.642 | 10.635 | 327,740 |
| Initial K.5 comparison and gate | 106.685 | 106.650 | 364,316 |
| Initial receipt review and load diagnosis | 0.116 | 0.116 | 25,436 |
| Final K.4/K.5 units | 12.547 | 12.543 | 415,932 |
| Final G-K4-1 | 18.868 | 18.857 | 334,952 |
| Final G-K4-2 | 10.732 | 10.724 | 325,944 |
| Final K.5 comparison and gate | 108.743 | 108.706 | 365,080 |
| Final receipt review | 0.097 | 0.097 | See ledger |
| Total to receipt review | 291.642 | 291.521 | 415,932 |

The wrapper captured every unit, audit, gate and scientific diagnostic.
The initial shell source-inventory call tried the unavailable `python`
command and exited before starting an interpreter. Subsequent executions
used the repository's Python 3.12 virtual environment. The ledger records
the exact interpreter and package versions, CPU, command, seed scope,
source and contract hashes, Git revision and worktree state. The runtime
JSON records NumPy's BLAS configuration and per-phase time. The initial
and final K.5 commands produced complete receipts and returned zero
process exit status. The scientific gate verdict was false in both.

| Final comparison scope | Wall s | CPU s | Selections | Inference calls | Wave visits | Provisional edge checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static audits and world basis | 0.945 | 0.945 | 0 | 0 | 0 | 0 |
| Shared preparation | 6.730 | 6.729 | 400 | 353 | 0 | 0 |
| Disabled, four layouts | 22.078 | 22.073 | 438 | 511 | 164,273 | 804,590 |
| Local, four layouts | 16.573 | 16.570 | 438 | 390 | 62,987 | 313,540 |
| Frontier, four layouts | 15.321 | 15.314 | 401 | 488 | 59,016 | 294,880 |
| Remaining evaluation and replay | 45.055 | 45.038 | See receipt | See receipt | See receipt | See receipt |

Preparation included 144 S1 selections and 1,240 inherited optimizer
steps. The three active free-choice arms ran 1,760 inherited optimizer
steps each during episode processing. Their episode table allocation
peaked at 1,799,134 bytes per enabled rollout. Frontier ran 128 BFS
searches and visited 140 recorded context rows in total across four
layouts. The local comparison ran zero BFS searches. Timing is for full
rollouts, including different action counts and option searches, so it
measures end-to-end cost at 2/4, 3/4 and 4/4 solves. Standalone inference
latency and scaling were outside this one-off comparison. Selection
cost includes both measured policy comparisons, the rejected
implementation, regressions and diagnostics. There was no parameter
search or confirmation run. Historical unrecorded authoring and tuning
costs remain unavailable.

- Raw ledger at `runs/phase_k5/cost-ledger.jsonl`, entries prefixed `curiosity-`
- Runtime and regression logs at `runs/phase_k5/curiosity/`
