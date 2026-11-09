# Set operator scaling v1: results

Run 2026-11-09 under the [frozen contract](set-operators-scaling-v1.md) (SHA-256 prefix `327b1bb59c32d337`).
All 467 distinct fits completed: 315 in stage 1 and 160 in stage 2, 8 of them shared with group B. The fits ran at
revision `2b0122b`. That commit holds the runner efficiency fix: the operator bank is unbound once per update
rather than indexed per relation group, with parameters bitwise identical after 150 updates. The fix was applied
before any main-run fit started.

The final summary step failed on a JSON key-ordering error after every fit had finished. It was fixed in
`99a649b`, which changes `group_B` to string keys and touches no fit or result. The summary was then rebuilt from
the durable per-fit records.

Final checkpoints, no tuning. Means over seeds 450–453; ranges are descriptive. Reports:
`reports/set-operators-scaling-v1{.json.gz,-summary.json,-runtime.json}`. The coverage diagnostic below is post
hoc; its output is `reports/set-operators-scaling-v1-coverage.json`.

## What happened

**Over n = 86 to about 700, the dimension this recipe needs grew between about n^0.66 and n^1.0. That interval
straddles the contract's 0.75 line, so growth is undetermined at this resolution. At s = 8 the needed d is 384,
about 0.55 n. Every scale is budget-limited, and in the grown family a gap in the training sets, not d, stops s = 2
from passing.**

- **The checks hold.** The exact construction scores 1.00 on every read at all 7 fixtures. The s = 1 fixture,
  batches and evaluation sets equal set operators v1's.
- **Brackets at 16,000 updates (group A).** Each bracket is (d_lo, d_hi]: d_hi passes, d_lo does not.

  | n | 86 | copies 172 / grown 174 | 344 / 350 | 688 / 702 |
  |---|---|---|---|---|
  | copies | (48, 64] | (96, 128] | (192, 256] | (256, 384] |
  | grown | (48, 64] | **no pass up to 256** (censored) | (192, 256] | (256, 384] |

  The two families have identical brackets wherever both are defined.
- **Growth.** The endpoint growth intervals are:
  - copies [0.67, 1.00], least-squares slope 0.85;
  - grown [0.66, 0.99], slope 0.85 on 3 points.

  Both are undetermined, and d\*(s = 8)/n is 0.56 and 0.55 (> 1/4). This is the "interval straddles 0.75" row.
- **Every scale is budget-limited.** At each fixture, the group A d_lo fit was still improving in at least 2 of 4
  seeds. At base, copies2, copies4 and grown4, d_lo also passes with longer training (group C: 64,000 updates).
  At s = 8 it does not: d = 256 still fails after 128,000 updates in both families, and is still improving there
  (2 of 4 copies seeds, 4 of 4 grown seeds).
- **Growth at the extended budget (a bound).**
  - At s = 1, 64,000 updates gives (32, 48]; at s = 8, 128,000 gives (256, 384]. The intervals are copies
    [0.80, 1.19] and grown [0.80, 1.18], both entirely ≥ 0.75.
  - Points below d_lo are not run at T_ext, and s = 1 at d = 32 is still improving at 64,000 updates.
  - Per entity, s = 1 at 64,000 updates sees 4 times the exposure that s = 8 sees at 128,000. At matched
    exposure (s = 1 at 16,000 against s = 8 at 128,000) the interval is the stage-1 one, [0.67, 1.00].
- **The fixed-share loss lowers the threshold in the copies family.** At d_lo, where group A fails, the
  fixed-share loss passes at copies2 (2 of 4 seeds, mean passes) and copies4 (4 of 4). That is two scales, so the
  rule binds: the loss share contributes to the measured growth. In grown it passes at grown4 only, so the rule
  does not bind there. At s = 8 it does not pass d_lo in either family.
- **The K = 4 bank does not bind.** Free matrices never pass where the bank fails. At 16,000 updates they fail
  d_hi at copies4, copies8, grown4 and grown8, where the bank passes.
- **Training length at n = 86 (group B): not decided.** At d = 32, single-hop set F1 rises from 0.77 to 0.87 to
  0.92 at 4,000 / 16,000 / 64,000 updates. It is still below 0.95 and still improving in 2 of 4 seeds at 64,000.
  At the same time, long singleton chains degrade: length-4 novel F1 goes 0.89 → 0.82 → 0.38. d = 48 passes at
  64,000 (3 of 4 seeds), and d = 24 fails at every length.
- **Why grown2 fails (post hoc diagnostic).** Training sets are drawn from windows, which in the grown family are
  subtrees rooted at level L − 3. People above that level never appear in a training input set.
  - Empty-answer chain starts at those uncovered levels (and at the window roots, whose upward hops leave the
    window) mostly fail to output nothing. In grown2 at d = 128 the uncovered starts fail at 53% after 16,000
    updates and 90% after 64,000. The rest fail at about 1%.
  - Neither more dimension (d ≥ n also fails) nor more training (it gets worse) helps.
  - grown4 and grown8 show the same pattern at lower rates. At grown8 d = 256 it is what fails group C: uncovered
    starts fail at 6% after 16,000 updates and 12% after 128,000.
  - The copies family has no such gap and no such failures.
- **Mixed sets score below windowed sets at every bracket point** (set-chain F1 lower by 0.01–0.12), against the
  prediction. Mixed sets are never trained on.

The growth outcome is not read as evidence for superposition or an entity basis. The geometry below is description
only.

## Group A pass pattern (16,000 updates)

Seed-mean pass (P) or fail (–), with the number of passing seeds. The d ≥ n points are run for continuity only.

| Fixture (n) | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | 256 | 384 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base (86) | –0 | –0 | –0 | –0 | **P4** | P4 | P4 | | | | |
| copies2 (172) | –0 | –0 | –0 | –0 | –0 | –0 | **P4** | P4 | P4 | | |
| grown2 (174) | –0 | –0 | –0 | –0 | –0 | –0 | –1 | –1 | –0 | | |
| copies4 (344) | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –0 | **P4** | P4 | P4 |
| grown4 (350) | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –1 | **P4** | P4 | P4 |
| copies8 (688) | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –0 | **P4** | P4 |
| grown8 (702) | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –0 | –0 | **P4** | P4 |

d\* (seed mean) equals d\* (3 of 4 seeds) at every fixture in group A.

The checks that limit the fit at d_lo:

- base: held-out 2-hop F1 0.87.
- copies2: held-out 2-hop F1 0.87.
- copies4 and copies8: held-out 2-hop, edge F1 and length-3/4 chains.
- grown4 and grown8: held-out 2-hop F1 (grown4); edge F1 and length-4 F1 (grown8).
- grown2 at 96–256: empty rejection on novel length-3/4 chains and held-out 2-hop.

## Stage 2 at the brackets

Pass at d_lo / d_hi, with passing seeds in brackets. A is the group A result at 16,000 updates.

| Fixture | A | C: extended (T_ext) | D: free matrices | E: fixed share |
|---|---|---|---|---|
| base | – / P | **P (3)** / P (4) at 64k | – (1) / P (4) | not run (s = 1) |
| copies2 | – / P | **P (4)** / P (4) at 64k | – (0) / P (4) | **P (2)** / P (4) |
| copies4 | – / P | **P (4)** / P (4) at 64k | – (0) / – (0) | **P (4)** / P (4) |
| copies8 | – / P | – (1) / P (4) at 128k | – (0) / – (0) | – (1) / P (4) |
| grown2 | – / – | – (0) / – (0) at 64k | – (0) / – (1) | – (0) / – (0) |
| grown4 | – / P | **P (1)** / P (2) at 64k | – (0) / – (1) | **P (1)** / P (4) |
| grown8 | – / P | – (1) / P (3) at 128k | – (0) / – (0) | – (0) / P (4) |

Group C seeds still improving at the end of training:

| | base | copies2 | copies4 | copies8 | grown2 | grown4 | grown8 |
|---|---|---|---|---|---|---|---|
| d_lo | 2 | 2 | 2 | 2 | 0 | 0 | 4 |
| d_hi | 0 | 0 | 0 | 1 | 0 | 3 | 2 |

The seed-mean passes at grown4 under C and E rest on 1 or 2 passing seeds. The mean clears every threshold, but
the individual seeds mostly miss a single check.

Robustness rule at d_lo where A fails, counted over scales:

| | copies | grown |
|---|---|---|
| E (fixed share) | 2 scales: **binds** | 1 scale: does not bind |
| D (free) | 0: does not bind | 0: does not bind |

## Training length at n = 86 (group B)

Seed means over 4 seeds. Under "Gate", P or – is the seed-mean result and the number counts passing seeds.

| d | T | Single-hop F1 | Edge F1 | Held-out L2 | L3 novel | L4 novel | Sets 2–8 | Gate | Still improving |
|---|---|---|---|---|---|---|---|---|---|
| 24 | 4k / 16k / 64k | 0.64 / 0.77 / 0.82 | | 0.72 / 0.72 / 0.72 | | | | – / – / – | 4 / 3 / 2 |
| 32 | 4k | 0.77 | 0.71 | 0.78 | 0.83 | 0.89 | 0.87 | –0 | 4 |
| 32 | 16k | 0.87 | 0.82 | 0.79 | 0.83 | 0.82 | 0.91 | –0 | 4 |
| 32 | 64k | 0.92 | 0.89 | 0.82 | 0.71 | 0.38 | 0.92 | –0 | 2 |
| 48 | 4k | 0.91 | 0.87 | 0.84 | 0.93 | 0.96 | 0.94 | –0 | 4 |
| 48 | 16k | 0.98 | 0.97 | 0.87 | 0.96 | 0.97 | 0.98 | –0 | 4 |
| 48 | 64k | 1.00 | 1.00 | 0.93 | 0.96 | 0.97 | 1.00 | **P3** | 2 |
| 64 | 4k / 16k / 64k | 0.99 / 1.00 / 1.00 | | 0.93 / 0.96 / 1.00 | | | | P3 / P4 / P4 | 4 / 0 / 0 |

Under the decision rule the d = 32 verdict is **not decided**. Acquisition never reaches 0.95, and 2 of 4 seeds
are still improving at 64,000 updates. At d = 32, longer training trades long-chain accuracy for single-hop
accuracy: length-4 trained-adjacent F1 goes 0.90 → 0.87 → 0.44, and its empty rejection 0.98 → 0.76 → 0.70.
d = 48 does improve with training: it passes at 64,000. Optimization and capacity are not separated.

## Coverage gap in the grown family (post hoc diagnostic)

The contract's windowed sampling (review finding 1) matches set statistics to s = 1. In the grown family it does
so with two depth-3 subtrees rooted at level L − 3. Levels 0 to L − 4 of each tree therefore never appear in a
training input: the 2 roots at s = 2, 6 people at s = 4, 14 at s = 8. Singleton chains are evaluated from every
start, including those.

Empty-answer singleton chains over people (structured relations), pooled over 4 seeds. The fraction is of starts
that output any member.

| Fixture, d, T | Uncovered levels | Window-root level | All other levels |
|---|---|---|---|
| grown2, 128, 16k | 0.53 (170/320) | 0.28 | 0.012 |
| grown2, 128, 64k | 0.90 (287/320) | 0.53 | 0.032 |
| grown2, 256, 16k | 0.72 | 0.42 | 0.018 |
| grown4, 192, 16k | 0.16 | 0.16 | 0.005 |
| grown4, 256, 16k | 0.09 | 0.09 | 0.000 |
| grown8, 256, 16k | 0.06 | 0.03 | 0.001 |
| grown8, 384, 16k | 0.09 | 0.05 | 0.000 |
| grown8, 256, 128k | 0.12 | 0.11 | 0.021 |

copies2 at d = 128 has no failing empty-answer starts, because its window is a whole copy. So:

- grown2's censored bracket reflects this sampling gap rather than a dimension requirement;
- the grown family's s = 2 point does not enter the growth estimate, which falls back to the endpoints;
- at s = 8 the gap contributes to the d_lo failure under extended training.

Why the rate is highest at s = 2 is not measured.

## Set statistics, mixed sets and geometry (descriptive)

**Set statistics.** In the windowed evaluation sets, merge fraction and image size per structured relation stay
within sampling noise across s in both families. For example, made-in merges 0.58 / 0.57 / 0.57 / 0.58 in copies
at s = 1 / 2 / 4 / 8. `likes` (ungated) does not hold fixed: its merge fraction is 0.59 at s = 1 and 0.33 at
copies8, because liked objects spread over 32s objects. The prediction that statistics are identical across s
therefore holds for the structured relations only.

**Mixed against windowed sets**, at d_lo / d_hi, group A seed means:

| Fixture | Sets 2–8 held-out L2 F1, windowed | mixed | Single-hop 2–8 F1, windowed | mixed |
|---|---|---|---|---|
| copies2 | 0.97 / 0.99 | 0.91 / 0.97 | 0.99 / 1.00 | 0.97 / 1.00 |
| copies4 | 0.99 / 0.99 | 0.92 / 0.97 | 1.00 / 1.00 | 0.99 / 1.00 |
| copies8 | 0.94 / 0.99 | 0.82 / 0.94 | 0.98 / 1.00 | 0.91 / 1.00 |
| grown2 | 0.97 / 0.98 | 0.94 / 0.97 | 1.00 / 1.00 | 0.96 / 0.97 |
| grown4 | 0.98 / 0.99 | 0.95 / 0.97 | 1.00 / 1.00 | 0.98 / 0.99 |
| grown8 | 0.94 / 0.97 | 0.87 / 0.95 | 0.98 / 1.00 | 0.92 / 0.98 |

**Code geometry at d_hi** (group A, seed means):

| Fixture | d | RMS cos | Frame bound | Random RMS | Max cos | Random max | Twin / non-twin cos | Participation ratio |
|---|---|---|---|---|---|---|---|---|
| base | 64 | 0.077 | 0.064 | 0.127 | 0.71 | 0.48 | 0.39 / −0.010 | 46 |
| copies2 | 128 | 0.057 | 0.045 | 0.089 | 0.68 | 0.35 | 0.39 / −0.005 | 103 |
| grown2 | 128 | 0.057 | 0.046 | 0.089 | 0.69 | 0.35 | 0.37 / −0.005 | 104 |
| copies4 | 256 | 0.042 | 0.032 | 0.063 | 0.78 | 0.30 | 0.43 / −0.002 | 208 |
| grown4 | 256 | 0.042 | 0.032 | 0.063 | 0.90 | 0.30 | 0.40 / −0.002 | 212 |
| copies8 | 384 | 0.040 | 0.034 | 0.051 | 0.90 | 0.24 | 0.51 / −0.001 | 325 |
| grown8 | 384 | 0.041 | 0.034 | 0.051 | 0.96 | 0.24 | 0.48 / −0.001 | 329 |

RMS cosine sits between the frame bound and random codes at every scale, and moves toward random as n grows.
Maximum cosine is above random and rises with n. Behavioural twins stay correlated (0.37–0.51), and the
participation ratio is 0.72–0.85 of d.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| Exact construction 1.00 everywhere [derived] | Held |
| Copies windowed set statistics identical across s [derived] | Held for structured relations; `likes` merges fall with s |
| Group B: d = 32 passes acquisition at 64k; d = 24 does not | d = 24 held; d = 32 did not pass (0.92, still improving) |
| Copies grow more slowly than grown | Not supported: identical brackets where both are defined |
| C and E move d\* by at most one grid step; free matches the bank | C and E moved by one step or none; free fell short of the bank at 4 of 7 fixtures |
| Mixed ≥ windowed at s > 1 | Failed: mixed is lower everywhere |

## Computation

Measured per fit, nondeterministic; see the runtime report.

- **Total:** 467 fits used 46.4 CPU hours on 5 single-threaded workers (09:52 to 19:10, 9.3 h wall), plus 30 s
  for the summary rebuild.
  - group A: 15.2 h;
  - groups B and C: 24.0 h;
  - D: 3.8 h;
  - E: 3.3 h;
  - exact construction: under a minute.
- **Peak memory:** largest peak RSS 779 MiB per worker.
- **Time per update, median with 5 workers loaded,** including gate probes:

  | d | 16 | 64 | 128 | 256 | 384 | 512 |
  |---|---|---|---|---|---|---|
  | base | 2.6 ms | 2.7 ms | 3.3 ms | | | |
  | copies | 3.0 ms | 3.4 ms | 4.3 ms | 16.3 ms | 42 ms | 81 ms |
  | grown | 3.8 ms | 4.2 ms | 5.0 ms | 17.7 ms | 45 ms | 84 ms |

  At d ≥ 256 the time grows roughly as d², as the hop costs predict.
- **Note on the runtime file:** its top-level `wall_seconds` and `aggregate_worker_cpu_seconds` describe the
  summary rebuild, which loaded every fit from its record. The per-task entries are the original measurements.
- **Hop cost at d\*:** the set code costs d² multiply-adds per hop: 147,456 at d = 384, against n = 688–702
  entities. Cached edge scores for sets of size 2–8 cost about 5 n, and sparse traversal costs about 3 per hop at
  these degrees.

## Limits

- The bracket resolution is a half-octave. Within it, the 16,000-update growth interval cannot separate 0.67
  from 1.0.
- Every scale is budget-limited. The 16,000-update d\* is an upper bound for this recipe, and the extended-budget
  interval does not match exposure across scales.
- The fixed-share loss lowers d_lo in the copies family, so part of the measured growth there comes from the loss
  weighting.
- The grown family's windowed sampling leaves the top tree levels out of training inputs. This was found post hoc
  and makes grown2 unreadable. It also contributes at s = 8.
- Optimization and capacity are not separated. Learning rate 1e-3 was the only rate tried.

## Next step

The user's decision. Under the decision rule, the "undetermined" row proposes larger fixtures or a finer grid near
the brackets. The diagnostics add two candidates:

- a sampling fix that gives every entity input coverage in the grown family, such as windows rooted at every
  level;
- reading the fixed-share loss as the default for larger n.
