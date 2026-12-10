# Phase K.6 Stage 2 gate results

## Witnessed-consumption retry follow-up

**The full Stage 2 matrix passed on seed 821.** G-K6-1, G-K6-2, and G-K6-3 passed.

K.4 can record a failed `EF_SET` when possession empties and the recipient's state code stays fixed. The preceding follow-up passed that entry through to the witnessed option's copied contact context, which suppressed a valid repeat delivery. This change clears the copied interaction trial list for witnessed consumption. Exact-context action trials, observed role rejections, and hazard exclusions still govern option admission. Acquisition keeps the inherited failed-attempt filter. Clearing the copied list requires constant additional time and storage. Motion-wave and checkpoint structures are unchanged.

All 20 tests passed, including the three-consecutive-delivery fixture. The startup static audit returned zero violations.

| Startup command | Tests | Wall seconds | CPU seconds | Peak child RSS (KiB) |
|---|---:|---:|---:|---:|
| K.6 core | 11 | 59.358 | 59.330 | 349,908 |
| K.6 worlds | 9 | 2.723 | 2.720 | 307,916 |
| Full 821 matrix | — | 670.930 | 670.757 | 358,736 |

### Post-calibration delivery results

The frozen and plastic B2 arms each solved all 28 post-calibration episodes, including all four paired replenishment probes. Each passed all three matched hand-emptying probes. The frozen arm recorded zero expensive errors and zero decoy deliveries. Both eliminated `valid_pickup`, `any_hand_empty`, and `any_toggle_at_box` and selected `consumed_deposit`. Online calibration and post-calibration rates are scored separately.

The B2 online tuples below report solve/timeout/under/over rates on four episodes. The post-calibration columns report solves by stratum. All post-calibration failures were timeouts.

| B2 arm | Online rates | Grounding | Transfer | Extrapolation | Paired episodes | Pairs correct | Matched |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0/0/1/0 | 8/8 | 4/4 | 8/8 | 8/8 | 4/4 | 3/3 |
| Plastic | 0/0/1/0 | 8/8 | 4/4 | 8/8 | 8/8 | 4/4 | 3/3 |
| Reset | 0/0/.50/.50 | 0/8 | 0/4 | 0/8 | 0/8 | 0/4 | 0/3 |
| Appearance off | 0/0/1/0 | 0/8 | 0/4 | 0/8 | 0/8 | 0/4 | 0/3 |

Neither B2 control selected an event. The reset arm eliminated no hypotheses, and the appearance-off arm eliminated `valid_pickup` and `any_hand_empty`. The frozen arm made 48 wrong tries against 71 with appearance off.

World A solved every tested episode. The frozen and plastic B1 arms each solved every post-calibration episode, with 4/4 pairs correct. Their online solve rate was 3/4. The end-to-end reset arm solved no B1 grounding, transfer, extrapolation or paired episode, and solved 2/4 interleaved episodes.

### Same-history control and measured work

With identical calibration event histories and the reference event mapping, the frozen counter solved every B1 and B2 transfer, extrapolation, and paired episode. Each world had 4/4 correct pairs. The reset counter timed out on all those episodes in both worlds. The reset search evaluated 31 coordinate candidates for B1 and 124 for B2.

All 21 direct interface probes passed. The 3,936,901-byte K601 checkpoint round-tripped with identical SHA-256 and `max |Δθ| = 0.0`. The full run spent 13.593 wall seconds in frozen B2 calibration, 35.391 seconds in frozen B2 evaluation, and 161.300 seconds in the same-history diagnostic. Per-phase timing and platform metadata are in the runtime receipt and ledger. Only seed 821 and unit fixtures ran.

- [Deterministic 821 receipt](../runs/phase_k6/gate-821.json)
- [821 runtime](../runs/phase_k6/gate-821-runtime.json)
- [Cost ledger](../runs/phase_k6/cost-ledger.jsonl)

## Option-admission follow-up

The follow-up stopped after two targeted passes. The new three-delivery startup fixture still failed, so there is no new full 821 matrix receipt. Gate results in the scaffold-removal section below apply to that earlier revision.

The first pass moved witnessed contact admission ahead of the carried-item exhaustion check in K.6's root option selection. All admitted rows still pass through the common option arbitration, exact-context trial mask, and carried-item role evidence. Transfer episode 940 then showed why ordering alone was insufficient. The agent delivered at steps 14 and 25 and reacquired the replenished valid item at step 30. At step 31 the scoped interaction key was still marked tried even though the immediate action and pair vetoes were clear. The contact table emitted only release, and the inherited exhaustion rule marked the valid item `ROLE_REFUTED`.

The second pass separated successful exploration bookkeeping from failed and hazardous contact exclusions for witnessed effects. It also admitted acquisition options for actions with witnessed acquisition effects at the grounded contact locus, letting higher-fit reachable items compete with locally grounded candidates. After these changes, **19 of 20 startup tests passed**, including the static language-independence audit with zero violations and the online B2 hypothesis-elimination fixture. The three-delivery fixture still found a `ROLE_REFUTED` entry for the replenished valid item. The second pass did not establish that the recipient option remained admissible through a third reacquisition. The first-pass trace establishes the scoped retry exclusion, while the final fixture reports the remaining false refutation without isolating the specific exclusion in that pass.

The four earlier grounding errors occurred in episodes 902 and 906. Both acquired a light non-key decoy at step 17, entered a recipient-adjacent cell at step 18, and attempted a rejected contact at step 20. The heavy item had already been dropped at step 12 without an expensive error. In the second-pass grounding trace, both affected episodes selected the higher-fit valid item after the heavy-item drop, solved, and recorded zero expensive errors.

### Follow-up computation

Each admission pass uses the inherited pose-and-heading wave and fixed-width option rows. The second pass adds a wave for unheld acquisition only when there is a witnessed recipient and a witnessed acquisition action. If (R) is the number of inherited interaction attempts retained in the episode, constructing the projected retry masks uses (O(R \log R)) time and (O(R)) temporary storage. The projected masks are rebuilt from the numeric attempt arrays and carry no persistent cache. Whole-run wall time includes A training, familiar-room preparation, and B2 calibration where the fixture requires them.

| Ledger scope | Wall seconds | CPU seconds | Peak child RSS (KiB) | Status |
|---|---:|---:|---:|---:|
| Baseline grounding trace | 28.706 | 28.701 | 366,176 | 0 |
| First local-evidence trace | 23.883 | 23.852 | 348,416 | 1 |
| First startup suite | 62.276 | 62.251 | 350,296 | 1 |
| Local-evidence trace rerun | 24.953 | 24.944 | 348,264 | 0 |
| Transfer admission trace | 28.343 | 28.336 | 348,276 | 0 |
| Second-pass grounding trace | 30.159 | 30.141 | 365,920 | 0 |
| Second startup suite | 63.780 | 63.744 | 350,096 | 1 |

Only seed 821 and unit fixtures ran in this follow-up. No 791, development, smoke, or confirmation runs were started. [Follow-up ledger](../runs/phase_k6/cost-ledger.jsonl) · [Earlier scaffold-removal matrix](../runs/phase_k6/gate-821-scaffold-removal.json)

## Scaffold-removal revision

**The revised Stage 2 gate failed.** G-K6-1 and G-K6-2 passed. G-K6-3 and the revised strict K.5 appearance comparison failed. All five 821 arms and the full 791 comparison completed. The revision stopped after two targeted passes, before any development, smoke, or confirmation seeds.

The revision evaluates the same seeds and frozen gates. World A and B1 simulators now run in the evaluator, and their grounders receive numeric observations or terminal samples. B1 adds two integer counters per opaque action and a deterministic secondary rank within score ties. Both the ranking time and the added state are constant for the frozen three-action panel, and generalize to (O(A^2)) probe ranking and (O(A)) evidence storage for (A) observable commands.

For the embodied revision, event grounding starts unbound and adds four scalar shadow counter states and four consistency bits. A calibration terminal query can be selected from the hypotheses' predicted returns. The audit remains (O(KHT)) for (K=4) episodes, (H=4) hypotheses and horizon (T). The witnessed-contact planner uses one inherited motion wave and the contextual provisional option table to rank a learned consumption affordance in the same way as a grounded interaction. It adds no pose cache. It excludes observed local failures and retires a held item's affordance on an observed rejection. The numerical L-BFGS-B binding moved to the host runtime adapter with the same solver options.

### 791 single-factor ablations

The ablations ran both free-episode appearance arms across the same four layouts from the same preparation. Motion edge counts here cover outcome lookahead across those eight episodes. The full historical gate comparison includes additional arms, retention episodes and probes.

| Free-episode policy | Active solves by layout | Appearance-off solves by layout | Active / off wrong tries | Outcome edges |
|---|---|---|---:|---:|
| Baseline | ✓ ✓ ✓ ✓ | ✗ ✓ ✗ ✓ | 7 / 48 | 10,113,240 |
| Fix 1 only | ✓ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ | 7 / 6 | 10,113,240 |
| Fix 2 only, original priority | ✓ ✗ ✓ ✓ | ✗ ✓ ✗ ✓ | 8 / 46 | 3,337,120 |
| Fix 3 only | ✓ ✓ ✓ ✓ | ✗ ✓ ✗ ✓ | 7 / 48 | 778,560 |
| Combined, revised priority | ✓ ✓ ✓ ✓ | ✗ ✓ ✓ ✓ | 7 / 6 | 778,560 |

Only Fix 2 reproduced the active layout 1 failure on its own. The action traces first differ at step 14, and Fix 2 exhausted all 128 steps while the baseline solved in 107. The repaired condition lets the interaction probes compete again once translation and turning have both been witnessed at the current heading. The combined policy restored the missing solve and cut lookahead edge checks by 92.30% in the ablation workload. Fix 1 had a separate effect on the comparator. Appearance-off layout 2 recovered from carried-item failure and solved. Its wrong tries fell from 46 to 4, and the arm total fell below the active total. The frozen strict appearance comparison still fails in the combined free-episode replay. The run did not alter the scorer or deliberately preserve the off-arm loop.

### B1 active selection

Within tied consistency scores, the calibration policy prefers a probe action with witnessed motion, then an untested action, and then an action tested without motion. The tested-without-motion count excludes steps whose local attribute has changed from its at-start interior reference. The revised frozen binding selected opaque operators `[200000, 200003]`, and the dedicated 821 diagnostic passed G-K6-2. It covered fresh grounding, transfer, extrapolation, interleaved and paired episodes, plus the reset comparison on matching oracle event histories. [B1 receipt](../runs/phase_k6/b1-821-revised.json)

### B2 witnessed-contact arbitration

The frozen calibration eliminated `valid_pickup`, `any_hand_empty` and `any_toggle_at_box`. Four online terminal queries returned failure, three of them providing distinguishing feedback. Frozen post-calibration grounding solved 8/8, paired memory passed 4/4 and matched separation passed 3/3. All 12 ordinary transfer and extrapolation episodes timed out after exactly two valid deposits. The earlier 148-error repeated rejection loop ended. Grounding recorded 4 expensive errors, transfer 8 and extrapolation 16.

The trace for transfer episode 940 isolates the new integration failure. The controller deposited at steps 14 and 25 and reacquired the replenished valid item at step 30. At step 31 the inherited carried-item exhaustion check marked it `ROLE_REFUTED` and selected floor release. The witness-backed consumption options are added inside the exploration hook, after that check and after the rejected-carried-item decision. Once rejected, the valid item cannot use the witnessed delivery option. The run subsequently rejected a different carried item and persisted in empty-hand pickup attempts against the recipient. In this trace, 103 of the last 105 steps repeated that failed pickup at the same pose. This is an option-admission and fallback integration bug. The learned count tracked both delivered events, and the calibration audit had already selected the correct event.

### Revised gate receipts

All 19 unit tests passed after the second targeted pass. The static language-independence audit returned zero violations. The revised K601 checkpoint measured 3,936,901 bytes with an exact SHA-256 round-trip and `max |Δθ| = 0.0`. The ledger hashes agree for the frozen world generator, the K.4/K.5 sources, both frozen K.6 specifications, and `counter.py` across the initial and revised runs.

World A passed all 21 direct-interface probes and achieved `1/0/0/0` with 4/4 pairs in evaluation. Below, tuples are solve/timeout/under/over rates. Each online column covers four calibration episodes. Paired rates cover eight episodes, with pair-level accuracy separately.

| Arm | World | Online | Grounding | Transfer | Extrapolation | Interleaved | Paired | Pairs correct | Matched |
|---|---|---|---|---|---|---|---|---:|---:|
| Frozen | B1 | .75/0/0/.25 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 4/4 | — |
| Frozen | B2 | 0/0/1/0 | 1/0/0/0 | 0/1/0/0 | 0/1/0/0 | — | 1/0/0/0 | 4/4 | 3/3 |
| Plastic | B1 | .75/0/0/.25 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 4/4 | — |
| Plastic | B2 | 0/0/1/0 | 1/0/0/0 | 0/1/0/0 | 0/1/0/0 | — | 1/0/0/0 | 4/4 | 3/3 |
| Reset | B1 | 0/0/.50/.50 | 0/.75/.25/0 | 0/1/0/0 | 0/1/0/0 | .50/.25/.25/0 | 0/1/0/0 | 0/4 | — |
| Reset | B2 | .25/0/.50/.25 | 0/1/0/0 | 0/1/0/0 | 0/1/0/0 | — | 0/1/0/0 | 0/4 | 0/3 |
| Appearance off | B2 | 0/0/1/0 | 0/1/0/0 | 0/1/0/0 | 0/1/0/0 | — | 0/1/0/0 | 0/4 | 0/3 |

The frozen and plastic B2 arms retained only `consumed_deposit`. The reset arm eliminated all four hypotheses. The appearance-off arm eliminated `valid_pickup` and `any_hand_empty`. Both controls remained unbound. An unbound control received no credit on the matched probes.

In the full 791 replay, historical G-K4-1, G-K4-2 and G-K5-1 passed. The revised bounded controller passed all four active free-layout criteria, all retention checks, the fixed probe, and the load probes. Its only failed G-K5-1 criterion was the strict appearance-off comparison. On the full comparable workload, outcome motion edges fell from 15,059,440 to 1,148,480 (92.37%). Continuations fell from 6,587 to 1,295. Inherited provisional edges fell from 2,073,270 to 1,983,790.

In B2 the frozen arm had 1,334 wrong tries against 35 with appearance off. The appearance-off control nevertheless failed every post-calibration episode and never selected an event. Its low try count does not establish good embodied performance. The frozen arm still failed the zero-expensive-error criterion.

### Revised same-history diagnostic

The intact and reset counters received identical calibration event histories with the reference event mapping. Tuples give solve/timeout/under/over.

| World | Counter | Transfer | Extrapolation | Paired | Pairs correct |
|---|---|---|---|---|---:|
| B1 | Frozen | 1/0/0/0 | 1/0/0/0 | 1/0/0/0 | 4/4 |
| B1 | Reset | 0/1/0/0 | 0/1/0/0 | 0/1/0/0 | 0/4 |
| B2 | Frozen | 0/1/0/0 | 0/1/0/0 | 1/0/0/0 | 4/4 |
| B2 | Reset | 0/1/0/0 | 0/1/0/0 | 0/1/0/0 | 0/4 |

The B2 transfer and extrapolation failures persisted with the reference event map. The trace and matched probes support the diagnosis that option arbitration stopped repeated delivery even after correct event grounding.

### Revised computation

| Ledger scope | Wall seconds | CPU seconds | Peak child RSS (KiB) |
|---|---:|---:|---:|
| Unit run before mechanical fix | 22.266 | 22.256 | 351,800 |
| Unit run after checkpoint fix | 36.035 | 36.024 | 348,772 |
| Unit run after contact-contrast fix | 36.678 | 36.654 | 349,112 |
| 791 ablation baseline | 210.072 | 210.015 | 393,720 |
| 791 Fix 1 only | 212.275 | 212.237 | 395,936 |
| 791 Fix 2 only | 88.821 | 88.794 | 394,848 |
| 791 Fix 3 only | 52.548 | 52.533 | 395,936 |
| 791 revised combined replay | 54.849 | 54.799 | 394,748 |
| 791 full regression command | 425.738 | 425.662 | 369,924 |
| 821 focused B1 comparison | 3.279 | 3.272 | 308,556 |
| 821 B2 transfer trace | 28.470 | 28.450 | 347,872 |
| 821 full gate matrix | 860.838 | 860.618 | 359,236 |

Each ablation timed the same familiar-room preparation and eight free episodes, including readouts and trace collection. The full 791 run separately measured the frozen and remediated policies. Timing and resource use are separate from deterministic outcomes. Exact commands, revisions, dirty flags, file hashes, status codes and incidental reporting costs are in the ledger. Per-phase wall and CPU times and the NumPy configuration are in the runtime files. World A training took 1.103 wall seconds. Frozen online calibration took 0.033 seconds for B1 and 13.560 seconds for B2. B2 appearance-off evaluation took 264.388 seconds, and same-history evaluation took 202.582 seconds.

- [Revised 821 deterministic gate receipt](../runs/phase_k6/gate-821.json)
- [Revised 821 runtime](../runs/phase_k6/gate-821-runtime.json)
- [Revised 791 deterministic regression receipt](../runs/phase_k6/regressions-791.json)
- [Revised 791 runtime](../runs/phase_k6/regressions-791-runtime.json)
- [791 baseline](../runs/phase_k6/ablation-791-baseline.json) · [Fix 1](../runs/phase_k6/ablation-791-fix1.json) · [Fix 2](../runs/phase_k6/ablation-791-fix2.json) · [Fix 3](../runs/phase_k6/ablation-791-fix3.json) · [Revised combined](../runs/phase_k6/ablation-791-combined.json)
- [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)

## Initial Stage 2 evaluation

**The initial Stage 2 evaluation did not pass.** G-K6-1 passed. G-K6-2 and G-K6-3 failed. The remediated controller also failed the historical G-K5-1 scorer on 791. All five 821 arms completed, and execution stopped for human review before development.

The runner is restricted to gate seed 821 and historical regression seed 791. It uses the World A training and evaluation keys specified by the frozen contracts. For interleaved probes, the evaluator instantiates the documented action patterns with cancellation, null events, or a forced bump. Scientific receipts are separate from phase timing and the execution ledger.

## Computation declared before evaluation

World A uses a 33-coordinate ridge fit over 30 labeled 32D views with an intercept. Its sufficient statistics cost (O(ND^2)) time and (O(D^2)) storage, followed by a dense (O(D^3)) solve. The counter stores five float64 parameters in 40 bytes and one runtime accumulator in 8 bytes. The training loop retains up to 80 × 32 × 3 float64 event entries (61,440 bytes) temporarily. Each episode adds one terminal example and executes one L-BFGS-B fit with a 20-iteration limit, relative objective tolerance (10^{-10}), and projected gradient tolerance (10^{-7}). A BPTT objective evaluation takes (O(iT)) time for the accumulated (i) trajectories. Across training the cost is (O(qN_A^2T)) for up to (q) objective evaluations per fit, including line searches. The replay and optimizer workspace are discarded after World A training.

B1 scores six hypotheses over four calibration trajectories. B2 audits four event predicates over four calibration trajectories. Each costs (O(KHT)) time and (O(KT)) trajectory storage, with (K=4) and (H=6) or (4). The plastic arms add one normalized binary gradient step per terminal episode and, following failures, up to 31 binary consistency evaluations over the accumulated calibration histories. Those evaluations add (O(K^2 T)) time for the fixed coordinate budget. Frozen inference requires a constant-time counter update per step. B2’s inherited motion-wave dominates embodied replanning. Outcome ranking evaluates at most six leaders, using up to two continuation waves and one recovery wave per leader at horizon at most 24. The inherited root option and prefix searches retain their own budgets.

The ledger records wrapper-scoped wall time, child CPU time and peak RSS in Linux KiB. The runner records single-threaded NumPy/BLAS configuration and named phase costs separately from scientific receipts. The historical 791 regression comparison uses the same runner workload and records edge checks and solve impact independently. A single run per configuration does not estimate timing variation or amortized deployment latency.

## Startup checks and 791 regressions

The final K.6 unit run passed 19 tests, including the frozen world fixtures. The repository language-independence audit reported zero violations. The direct one-hot counter passed all 21 probes. The full K601 checkpoint measured 3,936,921 bytes (3.755 MiB), with identical SHA-256 after reload and `max |Δθ| = 0.0`.

Historical G-K4-1, G-K4-2, and G-K5-1 all passed on seed 791. Under the remediated controller, the G-K5-1 fixed and all load probes still passed, but active free solves fell from 4/4 to 3/4. The active controller failed to solve layout 1 and tied the appearance-off arm at 3/4, failing the original appearance comparison. The run evaluated the three remediations jointly. It cannot attribute this solve loss to a specific fix.

| Same 791 workload | Historical | Remediated |
|---|---:|---:|
| Outcome continuation evaluations | 6,587 | 1,427 |
| Outcome lookahead edge checks | 15,059,440 | 1,243,600 |
| Inherited provisional edge checks | 2,073,270 | 1,909,220 |
| Active free solves | 4/4 | 3/4 |
| Appearance-off free solves | 2/4 | 3/4 |

Outcome lookahead edge checks fell by 91.74% (12.11×). Including inherited provisional edge checks, measured checks fell from 17,132,710 to 3,152,820. The 791 rerun measured the comparable historical workload directly. The previously reported 52,194,120 historical checks spanned four development seeds and were excluded from this comparison. [Historical closure results](phase-k5-closure-validation-results.md)

## Failure diagnosis

- **B1 hypothesis identifiability under the specified probe policy.** The two leaders scored `[1, 1]`, `[2, 2]`, `[3, 3]`, and `[4, 4]` after the four calibration episodes. Both negative-target probes repeatedly executed opaque action `200002`, with zero observed movement. For both leaders that history consisted entirely of null events and correctly predicted failure. The deterministic tie-break repeated the same uninformative probe and selected a nonmoving decrement action. This is a limitation of the prescribed greedy probe selection on this seed.
- **B2 rejection handling after discovery.** The successful discriminator eliminated `valid_pickup`, `any_hand_empty`, and `any_toggle_at_box`. The frozen arm passed all paired and matched probes, but post-calibration layouts 1 and 3 each exhausted the episode budget. Every affected episode recorded 148 expensive errors with zero valid deposits. The discovered-delivery routing branch reissued the action on the same carried item after a rejected toggle. That branch bypassed the inherited exact-context retry exclusion. This is an embodied policy bug.
- **791 bounded-controller regression.** The fold-in changed free transfer decisions enough to lose one active solve and to add one solve with appearance off. The same frozen scorer passed the contrast and load probes. The measured regression is in end-to-end policy behavior, and the runs did not isolate which fold-in contributed.

The first targeted pass removed copied source literals caught by the strict source scan. The second fixed the B2 discriminator’s release discovery and completed the online calibration fixture. No further fix or parameter-tuning pass followed.

## Seed 821 results by stratum

Each rate tuple gives solve / timeout / under / over. Pair accuracy requires both histories in a pair to solve and the correct immediate `done` decision on each history. Omitted `done` counts as a timeout. World A achieved `1 / 0 / 0 / 0` on grounding (6 episodes), extrapolation (4), interleaved (8), and paired probes (8 episodes, 4/4 pairs).

### Online calibration

| Arm | World | Rates (4 episodes) | Eliminated B2 hypotheses |
|---|---|---|---|
| `k6_full_frozen_cnt` | B1 | .50 / 0 / 0 / .50 | — |
| `k6_full_frozen_cnt` | B2 | .50 / 0 / .50 / 0 | `valid_pickup`, `any_hand_empty`, `any_toggle_at_box` |
| `k6_full_plastic_cnt` | B1 | .50 / 0 / 0 / .50 | — |
| `k6_full_plastic_cnt` | B2 | .50 / 0 / .50 / 0 | `valid_pickup`, `any_hand_empty`, `any_toggle_at_box` |
| `k6_counter_reset` | B1 | 0 / 0 / .50 / .50 | — |
| `k6_counter_reset` | B2 | 0 / 0 / .50 / .50 | None |
| `k6_appearance_off_b2` | B2 | .50 / 0 / .50 / 0 | `any_hand_empty` |

### Post-calibration

B1 used 4 grounding, 2 transfer, 4 extrapolation, 4 interleaved and 8 paired episodes per arm. B2 used 8 grounding, 4 transfer, 8 extrapolation and 8 paired episodes per arm, plus 3 matched transitions.

| Arm | World | Grounding | Transfer | Extrapolation | Interleaved | Paired episodes | Pairs correct | Matched |
|---|---|---|---|---|---|---|---:|---:|
| Frozen | B1 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | 0 / .75 / .25 / 0 | .50 / 0 / .50 / 0 | 0/4 | — |
| Frozen | B2 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | — | 1 / 0 / 0 / 0 | 4/4 | 3/3 |
| Plastic | B1 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | 0 / .75 / .25 / 0 | .50 / 0 / .50 / 0 | 0/4 | — |
| Plastic | B2 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | — | 1 / 0 / 0 / 0 | 4/4 | 3/3 |
| Reset | B1 | 0 / .75 / .25 / 0 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | .50 / .25 / .25 / 0 | 0 / 1 / 0 / 0 | 0/4 | — |
| Reset | B2 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | — | 0 / 1 / 0 / 0 | 0/4 | 3/3 |
| Appearance off | B2 | .375 / .625 / 0 / 0 | .25 / .75 / 0 / 0 | .25 / .75 / 0 / 0 | — | .75 / .25 / 0 / 0 | 2/4 | 3/3 |

### Same-history diagnostic

Both counters received the identical four histories for their world from the frozen arm’s online calibration. The evaluator used the ground-truth event map for these diagnostic histories and for subsequent event interpretation.

| World | Counter | Transfer | Extrapolation | Paired episodes | Pairs correct |
|---|---|---|---|---|---:|
| B1 | Frozen | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 4/4 |
| B1 | Reset | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | 0/4 |
| B2 | Frozen | .50 / .50 / 0 / 0 | .50 / .50 / 0 / 0 | 1 / 0 / 0 / 0 | 4/4 |
| B2 | Reset | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 | 0/4 |

The ground-truth B1 event map restored all frozen diagnostic solves. It left the B2 delivery failures in place. The B2 frozen arm recorded 1,494 wrong tries against 2,346 with appearance off, and zero decoy deliveries. It still failed the zero-expensive-error criterion. Both frozen deployments preserved the counter parameters bit-for-bit.

## Measured computation

| Ledgered command | Wall seconds | CPU seconds | Child peak RSS (KiB) |
|---|---:|---:|---:|
| Final K.6 unit run | 34.916 | 34.898 | 348,800 |
| 791 regressions and bounded comparison | 420.430 | 420.319 | 369,832 |
| 821 gate and controls | 423.092 | 422.992 | 364,032 |

On 821, World A training took 1.110 wall seconds including agent construction, observation, visual fitting and counter updates. The 80 fits executed 117 optimizer iterations and 1,839 objective evaluations. The optimizer returned a non-success status on 59 fits, and the final artifact passed the direct interface tests. The shared familiar-room preparation and checkpoint round-trip took 6.971 seconds. Frozen B1 calibration and evaluation took 0.042 and 0.024 seconds. Frozen B2 calibration and evaluation took 12.408 and 44.361 seconds, including matched transitions in evaluation. The same-history diagnostic took 130.079 seconds. Each reset diagnostic scored 62 coordinate candidates. The full ledger includes the unsuccessful startup invocations and both targeted passes.

- [Seed 821 deterministic gate receipt](../runs/phase_k6/gate-821-initial.json)
- [Seed 791 deterministic regression receipt](../runs/phase_k6/regressions-791-initial.json)
- [Seed 821 runtime and NumPy configuration](../runs/phase_k6/gate-821-initial-runtime.json)
- [Seed 791 runtime and NumPy configuration](../runs/phase_k6/regressions-791-initial-runtime.json)
- [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)

