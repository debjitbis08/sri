# Phase K.3 development results

**K.3 remains in development.** The user approved the six implementation decisions in the [contract draft](phase-k3-contract.md). Smoke seed 795 and confirmation seeds 796–800 are reserved.

## Inherited seed 791 baseline

The full-arm streaming diagnostic produced the following before the fixture and interaction changes. The development runner subsequently evaluates the same stream with all 16 arms, separate frozen R2b clones, R4 retention, and resume checks.

| Stage | Solved |
| --- | ---: |
| S1 | 8/10 |
| N1a | 7/10 |
| N2 | 8/8 |
| R1a | 10/12 |
| R1b | 12/18 |
| R1c | 8/10 |
| R2a | 6/12 |
| R2b | 12/12 |
| R3a | 3/12 |
| R3b | 11/12 |
| R3c | 15/16 |

All six baseline R2a failures were in the grid domains. The inherited diagnostic reported roughly 100 seconds wall time and stage P95 latencies of 9–20 ms. Its abbreviated stream omits the full runner's retention, comparators and checkpoint probes.

## Findings from the initial diagnostics

- The prompt tests passed for the relational-matrix and tabular backends. Both chose the correct referent when target and anchor were reversed on an identical scene. The shared-basis gate passed at a 3.13% parameter gap.
- The gauge fixture solved all held-out ladders. Reverse payout added three value overrides despite zero recorded ungrounded guard hits. The first cyclic-graph trial reported one incorrect transition among three checked. Opposite raw action orderings, the plane, the signed line, and the branching poset passed their respective checks.
- The original hindsight fixture supplied five positive and two negative toggle observations. It induced the expected guard and visited at most 64 rows. One trajectory produced fewer than 16 events, and both arms failed the follow-on episode. The revised fixture uses eight state-changing pickup/drop pairs before unlocking and rejects unreachable or truncated scripts explicitly.
- The exact world solver found no 8/12 pair under the original bypass layout search. A fixed layout with the goal at `(5, 3)`, the key at `(1, 3)`, and the open crossing at row 2 gives exact optima of eight and twelve. The gate checks the optima and the agent's realized routes.
- The beta-binomial arithmetic and state transitions matched the specification. The isolated timed-decoy stream initially classified the decoy as confounded, then pulled it on all eight transfer episodes. The first coupled fixture sealed the second door without recording a coupled row. The live grid trace exposed cases where a simultaneous local and remote change could leave the primary partner unknown.
- The grid fixes identify a primary partner when exactly one changed entity is at a learned local displacement, use the interaction bank when mapping effect columns, and use the same carry-table index convention for observed failures and predicted successors. Opaque-ID matching now uses vectorized lookup instead of scanning the complete scene for each prior entity.
- Profiling S1 identified successor expansion and node hashing in online search, plus repeated Role A evaluation. Episode-end training dominated the profiled stage CPU time. The profiler adds overhead, so its step percentiles serve only as diagnostics.

## Receipts

The cost ledger is at `runs/phase_k3_dev/dev_ledger.jsonl`. Each seed's run writes separate scientific and runtime receipts under `runs/phase_k3_dev/<seed>/`. The first ad hoc mechanical run's ledger label lists seed 790, while the functions used their default gate seed 791. The complete runner uses seed 791 for the gates.

## Findings before the measurement repair

- The full runner's zero-training check counts selected write operations. Its PI06 hashes also include execution state and the ephemeral scope, and the bar only displays those hashes. It needs a direct comparison of learned state at the checkpoint boundary. The grid first-role diagnostic currently calls the prototype registry during evaluation, which also needs to be removed or isolated before using B7 as evidence of first-contact prediction.
- The reverse traversal produces a relevance mask and links for the enabling-channel update. The V1 attempt update currently admits all recorded attempts of eligible contexts in unsuccessful episodes. Consequently the no-HER comparison exercises both a success-only admission policy and the slice-enabled path. The single-pass bound applies to the slice itself. Other episode-end work includes nested scans over acquisitions and drops and over successful attempts and candidate setters.
- The G5 case times the entire first `select` call, including perception and context setup. The specification places the 5 ms threshold on the planning call. The inherited runner also embeds the measured time in its scientific gate record. Resolve the timing boundary and move that measurement to the runtime receipt before freezing.
- The isolated R3c trace found a learned open transition with no required setter bit. An incomplete kinematics table still routed the first selection into exploration, which tried the confounded lever. The classification result alone does not establish that the execution policy abstains.

- B4 currently counts identified setters from the whole continual agent after the R3c source block. An earlier valid setter can therefore count as a false R3c setter. The bar needs to bind its count to the R3c decoy context. The no-analogy control also still reaches partner-role mapping on arity-two actions, so its R2a and R3b contrasts do not isolate all relational transfer.
- In the revised seed 791 results, the hindsight fixture induced the guard and only the full arm solved the next episode. The guard table retained one negative of two scripted failures, below the required two. The bypass heuristic reported 3.0 for both grids. The full arm took 12 steps in the open fixture and timed out at 33 in the closed fixture.
- On seed 791 both grid-domain recombinant keys scored above the V1 acceptance threshold (0.970 and 0.994), yet the full arm failed all six grid episodes. The core had not identified an action column for the locked-door effect at first contact. The two location-free domains solved all six episodes despite mapping none of their six audited partner roles to the expected source columns on first exposure. The first-role score and task solve therefore measure distinct behavior.
- The R3a trace recorded a coupled override, but later episodes still attempted the hazardous near-key route. Several ran repeated no-ops while facing the near key, then continued exploring or triggered the side effect. The tabular arm solved all six late R3a episodes. The no-override arm solved one late episode, so the specification's claim that every no-override episode must fail does not hold in this fixture.
- A diagnostic that excluded the confounded action only when its explicit partner matched the learned prototype changed isolated R3c transfer from 0/8 to 8/8 in the full arm and left the observational control at 0/8. On seeds 792–794 the full arm already solved isolated transfer 8/8, and the diagnostic preserved those outcomes. The candidate was tested in an isolated diagnostic. Continual-stream behavior remains unverified.
- A batched node-hash candidate preserved hash values across all supported coordinate widths and entity counts. At 24 rows and eight active entities, CPU time fell from 210 to 75 µs per call over 2,000 timed calls after 25 warm-ups. At one active entity it rose from 66 to 72 µs. Two repetitions of the S1 stream gave overlapping P95 ranges (14.57–15.48 ms current and 14.68–14.91 ms candidate), so the candidate does not resolve the latency bar.

## Repaired measurement checks

The repaired runner checks learned-state hashes at each zero-training stage and records the changed components. Its R3c score counts only the lever candidate for the target gate in the R3c scope, then counts actual lever pulls. The first-role scorer no longer writes the prototype registry. The no-analogy arm disables both kinematic alignment and partner-role transfer. G5's planning latency is recorded in the runtime receipt.

Seed 791's repaired zero-training arm solved 8/8 in N2, 6/12 in R2a, and 12/12 in R2b. Causal buffers changed during N2 and R2a. Kinematics changed during R2b. The selected write, optimizer and prompt counters reported zero on all three stages. The repaired hash audit exposes writes those counters missed. These results come from `runs/phase_k3_dev/repaired-791/`.

With the confounded partner excluded from exploration, the full core classified the isolated R3c lever as confounded and solved 8/8 transfer episodes with zero pulls on each of seeds 791–794. The observational arm pulled the lever on all eight transfer episodes for each seed. It classified the lever as identified on seeds 791 and 792 only.

The repaired mechanical run passed G1 and G3, prompt role reversal, and G5's beta-binomial and timed-decoy checks. G2, the full G4, and the coupled-override part of G5 still failed. The hindsight fixture now delivered five positive and two negative attempts, induced the expected guard and made 64 slice visits. Both arms timed out on the follow-on episode. The coupled fixture preserved the canonical bank exactly, while recording zero coupled rows and selecting key A. Its measured search call was about 1.22 ms. Eight core tests passed, including the frozen-state and R3c scope regressions.

## Full development runs before the measurement repair

All completed rows include 16 arms and the independent PI06 resume check. The archived receipts are under `runs/phase_k3_dev/before-measurement-repair/<seed>/`.

| Seed | Bars passed | S1 full P95 (ms) | Worker CPU (s) | Matrix wall (s) | Peak worker RSS (KiB) | Maximum PI06 (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 791 | 1/10 | 14.66 | 1269.67 | 237.13 | 413,812 | 3,918,712 |
| 792 | 1/10 | 15.67 | 1358.27 | 249.12 | 414,004 | 3,918,712 |
| 793 | 1/10 | 17.10 | 1341.69 | 246.34 | 414,856 | 3,918,712 |
| 794 | 1/10 | 14.07 | 1633.98 | 296.33 | 417,496 | 3,918,712 |

The core SHA-256 recorded in the receipts is `e162046ce0cd69283389aedf2732bb3c4de9dde633c9bad6ae597eb20c1da2f8`.

### Full-arm solved episodes

| Stage | 791 | 792 | 793 | 794 |
| --- | ---: | ---: | ---: | ---: |
| S1 | 8/10 | 7/10 | 5/10 | 5/10 |
| N1a | 7/10 | 7/10 | 7/10 | 8/10 |
| N2 | 8/8 | 8/8 | 8/8 | 8/8 |
| R1a | 10/12 | 6/12 | 4/12 | 7/12 |
| R1b | 12/18 | 11/18 | 0/18 | 10/18 |
| R1c | 8/10 | 0/10 | 9/10 | 10/10 |
| R2a | 6/12 | 2/12 | 1/12 | 0/12 |
| R2b | 12/12 | 5/12 | 3/12 | 12/12 |
| R3a | 2/12 | 0/12 | 7/12 | 0/12 |
| R3b | 11/12 | 10/12 | 0/12 | 0/12 |
| R3c | 7/16 | 15/16 | 16/16 | 16/16 |
| R4_S1 | 6/6 | 6/6 | 1/6 | 6/6 |
| R4_S2 | 4/6 | 3/6 | 0/6 | 0/6 |
| R4_N1a | 6/6 | 6/6 | 6/6 | 6/6 |
| R4_N2 | 8/8 | 8/8 | 8/8 | 7/8 |
| R4_R1a | 6/6 | 6/6 | 2/6 | 6/6 |
| R4_R1b | 6/6 | 6/6 | 2/6 | 6/6 |
| R4_R1c | 6/6 | 0/6 | 6/6 | 6/6 |

### Three-arm quality and cost

| Seed | Arm | Stream solved | R2b frozen | R2b live first | R2b live repeat | Role C mean | Max stage P95 (ms) | Job CPU (s) | PI06 (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 791 | Relational matrix | 91/132 | 12/12 (6/6 reversed) | 1.00 | 1.00 | 0.993 | 19.53 | 110.80 | 3,885,112 |
| 791 | Tabular | 110/132 | 12/12 (6/6 reversed) | 1.00 | 1.00 | 1.000 | 21.55 | 44.58 | 2,389,672 |
| 791 | MLP | 87/132 | 2/12 (0/6 reversed) | 0.25 | 0.38 | 0.466 | 19.42 | 91.89 | 3,918,712 |
| 792 | Relational matrix | 71/132 | 5/12 (4/6 reversed) | 0.25 | 0.50 | 0.991 | 19.31 | 123.07 | 3,885,112 |
| 792 | Tabular | 76/132 | 9/12 (3/6 reversed) | 0.75 | 0.75 | 1.000 | 18.82 | 57.02 | 2,389,672 |
| 792 | MLP | 74/132 | 6/12 (4/6 reversed) | 0.75 | 0.88 | 0.555 | 18.13 | 100.58 | 3,918,712 |
| 793 | Relational matrix | 60/132 | 5/12 (5/6 reversed) | 0.00 | 0.38 | Unavailable | 19.95 | 112.68 | 3,885,112 |
| 793 | Tabular | 64/132 | 9/12 (3/6 reversed) | 0.25 | 0.38 | Unavailable | 21.17 | 66.91 | 2,389,672 |
| 793 | MLP | 51/132 | 3/12 (2/6 reversed) | 0.00 | 0.12 | Unavailable | 23.04 | 95.03 | 3,918,712 |
| 794 | Relational matrix | 76/132 | 11/12 (5/6 reversed) | 1.00 | 1.00 | Unavailable | 32.97 | 135.30 | 3,885,112 |
| 794 | Tabular | 80/132 | 12/12 (6/6 reversed) | 1.00 | 1.00 | Unavailable | 21.99 | 67.96 | 2,389,672 |
| 794 | MLP | 80/132 | 8/12 (5/6 reversed) | 0.75 | 1.00 | Unavailable | 19.11 | 110.73 | 3,918,712 |

Stage-level solve, PAR-2, search counters, per-stage latencies and checkpoint byte breakdowns are in the receipts. K.2 did not record costs for the new K.3 tasks or the K.3 development ledger categories.

## Historical development cost subtotal

At the time of the earlier matrix, the ledger contained 49 completed commands, including 7 nonzero exits. Summed command wall time is 2,715.45 s and summed child CPU time is 7,614.60 s. Wall time can overlap across commands. The largest recorded individual child reached 422,176 KiB peak RSS. This includes inherited tuning, diagnostic runs, unsuccessful commands, gates, and completed matrix runs. The matrix wall column above excludes startup gates.
