# New entities in a frozen set-operator space v1 (results)

2026-11-10. Results for the [contract](set-new-entities-v1.md); runner `experiments/set_new_entities.py` at 6530eee.
The run had 92 fits plus 8 fixed tasks, all completed.

Reports:
- `reports/set-new-entities-v1.json.gz`;
- `reports/set-new-entities-v1-summary.json.gz` (compressed after the run; sha256 of the uncompressed file
  `4cbe1656…7567`);
- `reports/set-new-entities-v1-runtime.json`.

## Headline

**The main arm, `fold-in`, gives "not placed" in every world, told set and base condition.** New-copy single-hop F1
under oracle types is 0.69–0.72 at d = 384 against 0.997–0.999 on trained copies. The extended read at 9,000 updates
is no better (0.69–0.72).

**Without the mapping loss, placement nearly succeeds.** At d = 384 with every fact told, `fold-in-bce` passes P1 and
P2 in all 4 seeds, in both worlds:
- single-hop F1 0.98–0.994;
- chain F1 0.98–0.995;
- J (attached) passes: changed old queries gain the new objects.

It then fails R narrowly and T clearly, so its outcome (descriptive; verdicts are named for `fold-in`) is
**"placed, with interference"**.

**Type transfer to new entities fails in every arm.** The response-profile gates call new in-type starts meaningless:
false meaningless 0.30–0.57 for `fold-in-bce` at d = 384. Geometry v1's gates typed trained copies they had never
seen, but they do not type folded-in codes.

| Read (d = 384, told all, 2,250 updates) | `fold-in` | `fold-in-bce` | `refit-copy7` | `random-code` |
|---|---|---|---|---|
| P1 single-hop F1, new copy (detached) | 0.69–0.72 | **0.98–0.994** | 0.86–0.87 | 0.00 |
| P1, attached | 0.66–0.68 | **0.98–0.985** | — | 0.00 |
| P2 chain F1 (detached / attached) | 0.59–0.65 / 0.62–0.65 | **0.985–0.995 / 0.98–0.984** | 0.78–0.81 | 0.00 |
| T false meaningless, new in-type starts | 0.47–0.61 | 0.32–0.57 | 0.28–0.33 | 0.96–1.00 |
| R changed fraction, unaffected old queries (oracle) | 0.016–0.019 | 0.015–0.022 | 0.050–0.053 | 0.000–0.001 |
| Outcome | not placed | placed, with interference | not placed | not placed |

Meaningful-empty correctness is 1.00 for P1 in every arm, and trained copies (`cold`) read 0.993–0.999 throughout.

## Outcomes

| Condition | World | Told | `fold-in` (verdict) | `fold-in-bce` | `refit-copy7` |
|---|---|---|---|---|---|
| d = 384 std | detached | all | **not placed** | placed, with interference | not placed |
| | attached | all | **not placed** | placed, with interference | — |
| | detached | partial | not placed | not placed | not placed |
| | attached | partial | not placed | not placed | — |
| d = 256 count | every world and told set | | not placed | not placed | not placed |

`random-code` is "not placed" everywhere, as the floor should be.

## Findings

**1. With the mapping loss, fold-in ranks correctly but scores below threshold, mainly on `parent` and `child`.**
For `fold-in`, d = 384, seed 450:
- per-relation F1: `parent` 0.23, `child` 0.21–0.25, `likes` 0.56–0.68; every other structural relation 0.87–1.00;
- the calibration-free ranking read is 1.00 on `parent` and `child` and 0.96–1.00 on the other structural relations:
  true answers outscore every false candidate. The exception is converse `likes`, at 0.69.

The codes are placed by rank, and the fixed thresholds then reject the answers. This is the same pattern as the
upward hop at d = 256 in the [checkpoint diagnostic](set-operators-upward-posthoc.md), here at d = 384. Neither run
establishes the cause.
- `refit-copy7` repeats it at constant n: `parent`/`child` 0.54–0.85, ranking 1.00. Since the operators were trained
  with those entities, the failure is not specific to new entities or to growing n.
- 9,000 updates do not help. The convergence read (last 20% of logged loss) is uninformative here: the log records
  single-batch losses, which vary by ±30–70% between points. The flat P1 from 2,250 to 9,000 is the better evidence
  that the shortfall is not exposure.

**2. Without the mapping loss, placement and composition match trained copies.**
- At d = 384, every structural relation reaches F1 0.96–1.00 in seed 450, chains 0.99. `likes` reaches 0.91–1.00 on
  its own changed distribution.
- **Implied facts are not given** *(exploratory)*. With `child` and `near` withheld (`told-partial`), the frozen
  operators do not supply them, in any arm at d = 384:

  | Arm | `child` F1 | `near` F1 | Same relations when told |
  |---|---|---|---|
  | `fold-in-bce` | 0.09–0.15 | 0.46–0.72 | 0.97–0.99 / 1.00 |
  | `fold-in` | 0.00–0.05 | 0.38–0.78 | |
  | `refit-copy7` | 0.26–0.30 | 0.43–0.86 | |

  - In `fold-in-bce`, the told relations stay at 0.96–1.00, including `parent`. So `told-partial` fails P1
    (0.79–0.82) through the withheld relations alone.
  - Codes fitted to `parent` facts do not make the frozen `child` operator answer `parent⁻¹`, although `child` is
    `parent⁻¹` on every trained copy. The shared bank ties the operators less than the hypothesis allowed.
- At d = 256 (count targets, norm decoder), `fold-in-bce` reaches only 0.66–0.78 and `refit-copy7` 0.77–0.83.
  Attribution stays unresolved as the contract states.

**3. Type transfer fails because new codes have different response profiles, mostly for people.**
- `fold-in-bce`, seed 450: the class-mean z of new entities differs from trained copies by up to 0.87 standard
  deviations for people, 0.64 for places, 0.38 for objects and 0.32 for positions.
- `step` (positions) has false meaningless 0.00; `likes` (people → objects) 0.28.
- The raw-code control fails as expected: false meaningless 0.97.
- **Matching answers did not give matching response norms**, as the contract allowed for. Hop answers depend on
  the direction of M_r x after thresholding, while z reads ‖M_r x‖ / ‖x‖ for every relation. Codes fitted to answer
  correctly were not pulled toward the profile trained codes have.

**4. Retention fails narrowly; interference is new entities entering old answers.**
- Under oracle types, 1.5–2.2% of unaffected old queries change prediction in every fitted arm. Random codes change
  none at d = 384.
- Changes concentrate in chains: in seed 450, new entities enter 2.3–3.0% of old chain answers, and 1.2–2.0% of
  `likes` single-hop answers. Other single hops are at most 1%.
- v1's A–C values on unaffected queries move by at most 0.01–0.02. The failure is the stricter "changed fraction
  ≤ 0.01".
- Replay of old queries (1/9) did not keep new rows out of old answers at this level.

**5. Outgoing attachment joins where placement works.** For `fold-in-bce`, J passes in all seeds at d = 384:
- changed single hops (converse `made-in` from copy 0's places) F1 0.98;
- changed chains 1.00.

New objects joined old places' converse answers through the frozen transpose with nothing else changed.

**6. Sequential introduction (exploratory; `fold-in`, d = 384).**
- The first copy's P1 is unchanged by the second introduction: 0.713 → 0.715, 0.714 → 0.713, 0.720 → 0.720,
  0.691 → 0.672 (A→B). Its false meaningless moves by at most 0.007.
- The two orders give similar values: second-copy P1 0.65–0.72 either way.
- These are at `fold-in`'s unplaced level, so they say little about retention of a working introduction.

**7. Incoming-attachment margin (descriptive, for v2).** For a new target to enter an old source's answer through its
new row alone:
- **bias decoder, d = 384:** for sources with empty answers (leaves' `parent`, non-owners' `owns`, non-likers), the
  new code would need 3.7–24 times the median code norm. For nonempty sources, 0.17–1.18 times suffices.
- **norm decoder, d = 256:** for empty sources, the new code could be at most 0.08–0.48 times the median norm. For
  nonempty sources it may be 0.75–5.1 times.

Ranges are over all source entities, relations and the 4 seeds.

So, at normal norms, adding a target to a source with an empty answer is out of reach for the new row alone under
either decoder, and adding one to a source with a nonempty answer is within reach. This quantifies the contract's
hypothesis; it does not test it.

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| Detached facts are reachable | Yes without the mapping loss (`fold-in-bce`); not with it |
| A shortfall would not be attributable from P1 alone | Partly separated: ranking is right, so it is a threshold/scale failure; `refit-copy7` fails the same way at constant n, so neither growing n nor entity-specific operators is needed for it |
| T is independent of P1 | Yes: `fold-in-bce` places codes and still fails T |
| Raw-code gates fail on new codes | Yes |
| `told-partial` gives implied facts partly | **No**: `child` 0.09–0.15, `near` 0.46–0.72 (`fold-in-bce`) |
| `refit-copy7` is easier than a new copy | Under the mapping loss, yes (0.86 against 0.70), still short |

## What this means

- **The frozen system has room for a ninth copy.** Gradient fitting on the decoding loss alone places it, composes it
  and joins it to old entities through outgoing facts. The base's own loss, with the mapping term, does not reach the
  thresholds within this budget.
- **Geometry gives types for trained entities, not for entities fitted afterwards.** The response profile is a
  property of how codes were learned, and fold-in from facts does not reproduce it. For integration, a new entity's
  type needs either a fitting objective that matches the profile, or gates that read something fold-in preserves.
- **Implied relations do not come for free.** Frozen operators do not turn `parent` facts into `child` answers for new
  codes. Each relation has to be told.
- **Retention needs more than 1/9 replay**: new rows enter about 2–3% of old chain answers.

## Limits

- Frozen operators, decoder and thresholds; one fitting procedure (Adam at the base's learning rate).
- The arms differ in loss only; no learning-rate or budget search, by design.
- The convergence read is uninformative as logged (single-batch losses).
- The per-relation T breakdown was not recorded beyond `likes` and `step`; class-level z differences stand in for it.
- `likes` follows a changed distribution and is reported apart.

## Computation

- **Run:** 1,710 s wall on 5 workers with 1 thread each; 8,273 worker CPU seconds; peak RSS 0.87 GB per worker.
- **Per update:** 10–23 ms. At d = 384, 19 ms with the mapping loss and 17 ms without; at d = 256, 15 ms.
- **Per fit** (d = 384, seed 450):
  - `fold-in` to 9,000 updates: 195 s, of which 171 s fitting, 16 s evaluation of two snapshots, 7 s suites and
    pre-introduction predictions;
  - `fold-in-bce`: 54 s.
- **Sequential job:** 82 s.
- **Trainable parameters:** 86 d (33,024 at d = 384), 78 d in `outgoing-attached`.
- **No calibration or selection** was done in this run; thresholds and gates are historical (scaling, types and
  geometry v1 runtime reports).

## Next step

The user's. Open directions from here:
1. **Why the mapping loss blocks threshold-level placement** while ranking is right: score-scale reads on
   `parent`/`child` outputs for folded-in codes, against `fold-in-bce`.
2. **Types for new entities:** a profile-matching term in fold-in, or gates on a feature that fold-in preserves.
3. **Retention:** more replay, or old-answer negatives targeted at chains.
4. **Incoming attachment (v2):** the margin read says the new row alone cannot reach sources with empty answers at
   normal norms.
