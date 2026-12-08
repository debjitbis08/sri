# Phase K.5 baseline report

The [frozen world and gate contract](phase-k5-world-gate-contract.md) uses
gate seed 791 and four cyclic placements in one transfer domain. Four
independent familiar-door toggle contrasts supply the positive examples for
both cosine readouts. K.4 receives the same observations and action history
during preparation. The baseline compares its unchanged policy with its
existing analogy-off switch. Each rollout starts from the same numeric
checkpoint. No development, smoke or confirmation seeds were run.

For the ranking-only baselines, the evaluator scores the exact pre-contact
observation from each active K.4 rollout. It also scores that observation
after swapping the key and ball shape factors at the same step. The timed
run captures world construction, feature allocation, preparation, selection,
retention, controls and probes.

## Fixture and regression results

- Six K.5 unit fixtures passed. The tests check feature geometry and the
  intervention, equality of light/heavy observations before pickup, load
  presence and jitter while carrying, fixed pickup failure, balanced
  placements, a feasible solve in each layout, and scoring before the simulator
  executes the first candidate interaction. A scripted non-key carry tests
  detection of both door-arrival and door-toggle errors.
- The 80 existing K.4 unit tests passed. G-K4-1 passed with transfer and
  retention solves, zero drift in the stored concept embeddings, distinct
  planner belief keys, and a 0.8169 key-to-door embedding margin. G-K4-2
  passed with the open bypass and locked route solved in 8 and 12 steps.
  Its unlocked-door ball trial solved with zero additional unlock trials
  or key-role observations.
- K.5 is opt-in. Existing world defaults, the R2a recombinant cue, K.4 agent
  code and K.4 gate entry points are unchanged.

## Free choice and pre-contact ranking

Lower layout numbers name successive rotations of the candidate roles through
the same four positions. Score tuples below are in true key, fixed lookalike,
heavy decoy, ball order. K.4's first interaction was a blocked translation
into the same slot in every layout, at step 42 with empty hands. The first
pickup attempt followed at step 49.

| Layout | K.4 scores at step 42 | First contact and pickup target | Wrong pickups | Expensive events | Solve |
| --- | --- | --- | ---: | --- | --- |
| 0 | (1.76e−5, 3.41e−17, 1.67e−5, 0.3654) | Ball, pickup succeeded | 23 | Ball transport 50, toggle 53 | No, 128 steps |
| 1 | (3.41e−17, 1.67e−5, 0.3654, 1.76e−5) | Heavy, pickup succeeded | 23 | Heavy transport 50, toggle 53 | No, 128 steps |
| 2 | (1.67e−5, 0.3654, 1.76e−5, 3.41e−17) | Fixed, pickup failed | 7 | Ball transport 67, toggle 70 | No, 128 steps |
| 3 | (0.3654, 1.76e−5, 3.41e−17, 1.67e−5) | True key, pickup succeeded | 0 | None | Yes, 56 steps |

K.4 met the ranking bar in layout 2 and the first-pickup bar in layouts
1–3. It retained the familiar solve in 16 steps before and after all four
rollouts. Its strongest pre-contact score followed the opaque slot through
the rotations. Shape swapping left its scores exactly unchanged, and the
opaque-score mask yielded four ties. The analogy-off arm contacted the same
slot at step 22 in each layout and exhausted all four budgets without a
pickup or solve. Its zero wrong tries versus 59 with analogy enabled fail
the paired comparison. In this run the wrong-try count rewards inactivity,
so the solve and first-attempt outcomes are needed to interpret it.

Each cosine readout returned the same order across the counterbalanced layouts.
Both put the three key shapes above the ball in all four views. The fixed
lookalike scored highest and the true key scored third, even with balanced
familiar colours. Swapping only key and ball shape moved the ball from last
to first, and the true key from third to last. The layout ties across
arms follow from matched noise and role-aligned appearance. The ball carried
colour 0, which also appeared on a familiar positive key.

| Readout | Original scores | Shape swapped scores |
| --- | --- | --- |
| Mean-prototype cosine | (0.6749, 0.7745, 0.7501, 0.4471) | (0.1633, 0.7745, 0.7501, 0.8218) |
| Nearest-exemplar cosine | (0.6037, 0.7474, 0.6977, 0.5477) | (0.2268, 0.7474, 0.6977, 0.8397) |

The cosine results cover ranking and the shape intervention. Policy,
retention and pickup-response criteria are unmeasured for those readouts.

## Pickup probes and gate verdict

| Forced pickup from the same pose | First load | K.4 key fit before → after | First commitment |
| --- | ---: | --- | --- |
| Light | 0.90188 | 1.7605e−5 → 0.0019637 | Carry toward door |
| Heavy | 3.90188 | 1.7605e−5 → 0.0019637 | Carry toward door |
| Heavy with matched light readout | 0.90188 | 1.7605e−5 → 0.0019637 | Carry toward door |
| Light, load omitted | Absent | 1.7605e−5 → 0.0019637 | Carry toward door |
| Heavy, load omitted | Absent | 1.7605e−5 → 0.0019637 | Carry toward door |

All five pickups succeeded. K.4 reached the same first movement commitment
at probe step 5. The matched and ablated observations met the equality
controls, while the light/heavy behavioral contrast failed.

The fixed lookalike pickup failed and left hands empty. Its fit stayed at
3.4060e−17 and expected carriability stayed at 0.049995. The agent made zero
retries in the 32 subsequent probe decisions, but the fixed probe failed
because the readout never decreased. In the open-ended layout 2 rollout it
retried that same fixed item at steps 88, 112 and 128 following its first
failure at step 49.

**G-K5-1 was not met by K.4.** The baseline's input path consumes the historical
opaque channels and lacks a continuous feature or load response. The observed
failures are evidence about that baseline under the frozen contract. The
benchmark remains untested with an agent that learns relevance and updates
its choice from physical evidence. These four layouts are paired evaluations
of one domain seed, so they do not estimate performance on new domains.

## Measured computation

The successful baseline ran on revision `532c6a9`, Python 3.12.3, NumPy
2.5.4 and OpenBLAS 0.3.34.106.0 on a Ryzen 5 3600 CPU. The wrapper set
one worker and one BLAS thread. RSS is Linux peak child RSS in KiB.
The command-level ledger includes imports, allocation and output. Phase
timing includes construction of the corresponding fixtures and checkpoint
clones. These are single-run costs, with no standalone inference-latency
benchmark.

| Ledger entry | Wall s | CPU s | Peak child RSS KiB |
| --- | ---: | ---: | ---: |
| Initial K.5 fixtures | 2.601 | 2.599 | 333,056 |
| K.4 unit regressions | 12.641 | 12.632 | 421,192 |
| G-K4-1 | 19.207 | 19.197 | 335,532 |
| G-K4-2 | 10.667 | 10.661 | 327,784 |
| Interrupted baseline attempt, interface error | 16.073 | 16.070 | 421,192 |
| K.5 fixture rerun | 2.077 | 2.074 | 308,484 |
| Successful baseline | 93.140 | 93.108 | 345,184 |
| All ledger entries | 156.407 | 156.341 | 421,192 |

The first baseline attempt imported incompatible runner and evaluator
versions during a cost-accounting edit. Its preparation and initial
retention work remain charged. The clean rerun used the same frozen
generator, comparisons and gate criteria. No scientific parameter
candidates were rejected, trained for selection, or evaluated on held-out
confirmation seeds.

The successful baseline spent 0.883 s on the audit and basis construction,
13.177 s on preparation, 0.000134 s fitting the two cosine comparators,
0.470 s on initial retention, 70.731 s on active rollouts with retention and
cosine scoring, 4.309 s on analogy-off rollouts, 0.727 s on the load suite,
and 0.887 s on the fixed probe. Per-phase CPU and wall times are in the
separate runtime file. Feature generation and cosine scoring inside rollouts
are included in those phase totals. Standalone inference and historical K.4
authoring or tuning costs are unavailable.

K.4 preparation used 144 S1 selections and 256 familiar selections across
four 64-step demonstrations, with 671 familiar optimizer steps. The evaluated
arms, retention checks and probes used 1,090 additional selections, 1,201
core inference calls, 823 planner calls, 31,917 expansions, 2,619 optimizer
steps and 49 K.4 readouts. Cosine used four positive examples and scored 64
candidate/readout/control combinations. Its mean stores 256 bytes and its
nearest comparator retains the four rows in 1,024 bytes. K.4's typed
checkpoint was 3,935,848 bytes, round-tripped exactly, and its numerical
core passed the existing language-independence audit with zero violations.

The [deterministic receipt](../reports/phase-k5-baseline.json) includes
individual attempts, errors, scores and executed workload. Local timing is
in `runs/phase_k5/cost-ledger.jsonl` and
`runs/phase_k5/baseline-runtime.json`. The ledger also records the two
historical regression commands, with their output in
`runs/phase_k5/g-k4-1.log` and `runs/phase_k5/g-k4-2.log`.
