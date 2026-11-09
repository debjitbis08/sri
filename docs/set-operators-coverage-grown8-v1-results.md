# Set operator coverage check at grown8 v1: results

Run 2026-11-09 under the [frozen contract](set-operators-coverage-grown8-v1.md) (SHA-256 prefix
`bd71269539d1406e`), revision `85ec098`, clean tree. All 4 new fits and all reads completed within the 30-minute
cap (802 s); none was skipped. The original-sampling cell reuses scaling v1's grown8 d = 256 fits. Final
checkpoints, no tuning. Reports: `reports/set-operators-coverage-grown8-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**Outcome: coverage errors persist. With singleton coverage, grown8 at d = 256 still fails the gate in all 4
seeds, on the same checks as before.** The top-level people's errors shrink, but their F1 on chains with an answer
stays far below everyone else's.

- **The intervention happened as specified.**
  - Replay reproduces the recorded positive-target counts of all 4 original fits exactly.
  - Under the original sampling, the 14 people in levels 0–2 appear as inputs 0 times.
  - Under `cover`, every uncovered person gets at least 37 singleton appearances per people-domain relation (per-fit minimum 37–43). The floor is 25 and
    the expectation 56. The reused checkpoints' hashes match.
- **The gate does not move.**
  - It passes in 0 of 4 seeds for both samplings.
  - The failing checks are the same in every seed under both: single-hop set F1, edge F1, held-out 2-hop F1 and
    length-4 trained-adjacent F1 (plus length-3 trained-adjacent in seed 450).
  - The seed means change by at most 0.02: single-hop 0.93 → 0.93, edge 0.88 → 0.87, held-out 2-hop 0.84 → 0.82,
    length-4 trained-adjacent 0.71 → 0.72.
  - All 4 seeds are still improving under both samplings.
- **Coverage errors fall but are not repaired.**

  | Group | Empty-answer failure, orig → cover | F1 with an answer, orig → cover |
  |---|---|---|
  | Uncovered | 0.060 → 0.035 | 0.08 → 0.14 |
  | Window root | 0.034 → 0.013 | 0.50 → 0.53 |
  | Everyone else | | 0.69 → 0.67 |

  The contract's repair condition for the top groups was empty-answer failure ≤ 0.05 and F1 within 0.05 of
  everyone else's. Empty-answer failure meets it; F1 does not, missing by 0.53 (uncovered) and 0.14 (window root).
- **This differs from grown2.** There the uncovered errors were mostly false "something" answers, and coverage
  removed them. Here they are mostly wrong answers on chains that have one, and coverage with about 40–60
  singleton appearances per relation moves the uncovered F1 only from 0.08 to 0.14.

Under the decision rule this is "coverage errors persist". The contract states it as: coverage per person (about 56
singleton appearances) is a concrete concern at this size. The gate failure itself is shared by both samplings
and sits in the F1 checks, so it is not attributable to coverage either way.

## Gate (seed means; passing seeds)

| Check (threshold) | orig | cover |
|---|---|---|
| Single-hop set F1 (0.95) | **0.93** | **0.93** |
| Edge F1 (0.95) | **0.88** | **0.87** |
| Held-out 2-hop F1 (0.90) | **0.84** | **0.82** |
| L3 novel / trained-adjacent F1 (0.80) | 0.89 / 0.88 | 0.89 / 0.87 |
| L4 novel / trained-adjacent F1 (0.80) | 0.88 / **0.71** | 0.88 / **0.72** |
| Set chains 2–8 F1 (0.90) | 0.94 | 0.94 |
| Held-out 2-hop / L4 trained-adjacent empty rejection (0.95) | 1.00 / 0.99 | 1.00 / 0.99 |
| **Gate: seed mean; passing seeds** | fail; 0 | fail; 0 |
| Seeds still improving | 4 | 4 |

## Coverage reads (people-domain structured singleton chains)

Pooled over 4 seeds, with per-seed values in brackets.

| Group | Empty-answer failure, orig | cover | Non-empty F1, orig | cover |
|---|---|---|---|---|
| Uncovered (14 people) | 0.060 (0.025–0.094) | 0.035 (0.020–0.042) | 0.075 (0.04–0.10) | 0.139 (0.11–0.17) |
| Window root (16 people) | 0.034 (0.011–0.054) | 0.013 (0.008–0.027) | 0.50 (0.49–0.51) | 0.53 (0.51–0.54) |
| Other (224 people) | 0.001 | 0.000 | 0.69 (0.68–0.73) | 0.67 (0.65–0.70) |

The non-empty F1 counts are 324 uncovered starts, 464 window-root starts and 4,576 others per seed. The per-start
F1 here is lower than the pooled gate F1, because the gate pools other classes and strata.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| [derived] orig gives the 14 uncovered people 0 inputs; cover about 56 singleton appearances per relation | Held: 0, and a minimum of 37–43 per fit |
| cover lowers uncovered and window-root empty-answer failure toward "other" | Held: 0.060 → 0.035 and 0.034 → 0.013 |
| The gate still fails at d = 256 | Held: 0 of 4 seeds, the same failing checks |

## Computation

Measured; nondeterministic.

- **Wall time:** 802 s for the run on 4 single-threaded workers, against the 30-minute cap.
  - The 4 fits took 640–700 s each: training 427–509 s and evaluation 189–218 s, at 69–73 ms per update
    including gate probes.
  - Coverage reads on 8 checkpoints and 4 replays took 89 s.
- **Measurement conditions (corrected 2026-11-09):** an earlier version of this note blamed other load on the
  machine. The load was the run's own. The runner imports numpy before `set_scaling` sets its one-thread limit for
  the math library (OpenBLAS), so each worker ran 12 OpenBLAS threads on 12 cores. Torch training stayed
  single-threaded. Per-update times are therefore about three times scaling v1's (21–23 ms) and are not
  comparable. Results are unaffected: a single-threaded re-evaluation of the seed-450 `cover` checkpoint
  reproduces every recorded gate value exactly.
- **Peak memory:** largest peak RSS 473 MiB.
- **Tuning:** none.

## Limits

- One point: d = 256, 16,000 updates, standard loss. All fits were still improving, so neither sampling's
  failure separates under-training from a dimension limit.
- Coverage per uncovered person was about 40–60 singleton appearances per relation. Whether more coverage (more
  updates, or coverage at every set size) would close the F1 gap is not tested.
- The pooled gate is dominated by the 224 covered people. The top-level gap would not show in it even if repaired.

## Next step

The user's decision. The contract's reading points to coverage per person at this size. The gate failure shared by
both samplings sits in the F1 checks and is still improving.
