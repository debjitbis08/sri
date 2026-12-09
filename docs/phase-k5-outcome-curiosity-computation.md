# Phase K.5 outcome-ranked curiosity computation

The three policies share the same 3,936,288-byte preparation checkpoint,
32-dimensional features, four independent familiar contrasts, and
64/128-step episode budgets. Each policy receives a 32-step curiosity
allowance. Counterfactual evaluation adds zero optimizer updates,
training examples and durable checkpoint bytes.
[Experiment contract](phase-k5-outcome-curiosity-contract.md)

## Additional work

Let `U` denote available question rows, `M ≤ 24` the emitted comparison
rows, `Q ≤ 512` the motion wave cap, `A` raw action coordinates and
`N` active entities. Shortlisting sorts `U` rows and retains group leaders
and the previous winner. Its time is `O(U log U)` and storage is `O(U)`.
Per selection, each emitted row has at most one informative continuation
and one inconclusive continuation. Each continuation uses the existing
option evaluator, with up to two waves of at most `Q A` expansion rows
each and the inherited relational applicability checks. The contact
generator may check up to `A` loci over `Q` poses and `N` entities for
each raw action, for `O(Q A² N)` contact work per call. Directed
recovery can use one additional real motion wave per candidate.

A linear review of earlier emitted rows shares identical hypothetical
acquisition states at the same endpoint, with `O(M²)` total comparisons.
Numeric branch scoring takes `O(M)) time and storage. Sequential
evaluation reuses wave workspace. The divergence receipt retains
`O(M)` outcome and endpoint rows plus the two prefixes, bounded by
the 32-step allowance. The policy keeps no hypothetical state across
selection calls. Query execution, observation updates and plan history
use the prior plan-curiosity costs. Payload bytes and process RSS are
reported separately.

## Run accounting

The ledger recorded one initial comparison and a second comparison after
correcting recovery pricing at a remote endpoint. The correction charges
one step to reconsider when another admissible question exists at the
probe pose. The first run still counts toward the experiment cost. Both
comparisons include preparation, historical baseline replay, static audit,
the frozen K.5 evaluation, and the pickup regression. Both historical K.4
gates ran through their existing entry points. Evaluations used seed 791.

| Command scope | Wall s | CPU s | Peak child RSS KiB |
| --- | ---: | ---: | ---: |
| Initial units | 12.953 | 12.948 | 416,088 |
| G-K4-1 | 18.889 | 18.870 | 336,116 |
| G-K4-2 | 10.735 | 10.725 | 327,520 |
| Recovery correction units | 12.776 | 12.764 | 421,368 |
| Initial full comparison | 410.682 | 410.588 | 353,052 |

One BLAS thread was used per command. The K.4 regressions and portions
of the two comparisons overlapped. Sum-of-command wall time is charged
work. Peak RSS uses Linux child-process accounting for each command and
does not measure combined memory during overlap. Software versions,
thread settings, source hashes, commands and seed policy are recorded
in the ledger and separate runtime JSON.

The corrected full command took **400.861 s wall**, **400.787 s CPU**
and **352,796 KiB** peak child RSS. The ledger also charged initial
receipt analysis (0.112 s), final receipt analysis (0.101 s), and a
progress check (0.003 s). Total charged time through receipt analysis
was approximately **867.11 s wall** and **866.90 s CPU**. Maximum
recorded peak child RSS across commands was **421,368 KiB**.
Historical unrecorded selection and authoring costs remain unavailable.

| Corrected comparison scope | Wall s | CPU s | Selections | Inference calls |
| --- | ---: | ---: | ---: | ---: |
| Shared audits, basis and preparation | 7.787 | 7.785 | 400 | 353 |
| Action-level free-choice layouts | 15.105 | 15.098 | 401 | 488 |
| Previous-plan free-choice layouts | 14.719 | 14.716 | 321 | 335 |
| Outcome-ranked free-choice layouts | 101.587 | 101.571 | 359 | 433 |
| Remaining gate evaluation and replay | 259.764 | 259.721 | See receipt | See receipt |

Outcome ranking scored 1,965 probes in 100 ranking calls across the
four free layouts. It evaluated 2,186 continuation branches, visited
1,013,784 continuation poses, and checked 5,015,240 motion edges.
Forty continuation evaluations reported truncation. The corrected
policy used local recovery whenever a separate recovery estimate
was needed in these layouts, so it ran zero recovery waves, versus
68 in the initial comparison. The peak retained episode table payload
was 213,384 bytes, including the divergence receipt. Scope timings
include the full rollout and its different action count. The revised
arm solved 4/4 at about seven times the prior plan arm's free-choice
computation, and also used about seven times the action-level arm's
free-choice computation at the same solve count.

- Ledger `runs/phase_k5/cost-ledger.jsonl`, labels prefixed `outcome-curiosity-`
- Separate runtime records `runs/phase_k5/outcome-curiosity-runtime.json` and
  `runs/phase_k5/outcome-curiosity-pass1-runtime.json`
