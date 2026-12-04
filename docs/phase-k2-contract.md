# Phase K.2 contract

**Status** · Frozen for smoke on seed 785 with six single-threaded workers. Development used seeds 781–784. Confirmation seeds 786–790 require separate approval. The startup gates use seed 781. See the [execution specification](phase-k2-spec.md).

`FROZEN_PHASE_K2_CORE_SHA256 = "69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d"`

## Approved departures from the specification

The following four rulings were approved on 2026-12-04.

1. G5, test 04a injects a payout of −12 at tiers 7, 8, and 9 before testing whether the preferred target moves from tier 9 to tier 6. Safe-tier predictions must remain exactly invariant.
2. N3b uses the exact N1a payout formula at tiers 0–6, giving approximately 8.44 at tier 6. Tiers 7–9 pay −12.
3. All arms remove the K.1-v2 nearest-prototype fallback based on shared attributes. The symbolic arm uses exact contact lookup by `(ehash, beyond_empty)`.
4. S2 recombinant prototypes combine the S1 crate or wall kind code with a novel colour. The first-contact diagnostic uses the prediction from the episode's first select.

## Approved N3a scoring amendment

N3a uses opaque state IDs, empty `E`, and an unknown ladder length. Along the route used to solve the task, `inc(6) = 6` is consistent with an upper clamp and `dec(0) = 11` is consistent with an ordinary decrement in the shifted order `7 < … < 11 < 0 < … < 6`. The equivalence applies to those observations. The full transition table also has `inc(11) = 11` and `dec(7) = 6`, which differ from the shifted ladder. The shared rank filter only needs one hypothesis consistent with the observations, so the decisive route can be learned without an override entry. The 12 states also fit within the common 96-expansion A* budget with sweeping disabled, leaving no effective search-budget pressure on this comparison.

In **B4**, the full arm still needs N3a late solve of at least 0.85. Report the N3a no-override gap as a diagnostic. N3b retains its 0.85 floor and 0.55 override margin, and N3c retains its 0.80 floor. In **B5**, report N3a's full versus no-sweep solve and PAR-2 differences as diagnostics. Retain the early N3a/b comparison against LRTA*, the N3c trial-memory margin, and the value-estimation criteria. Keep both scoring versions in the runner.

K.1-v2 smoke already provided out-of-sample spatial evidence on larger search problems. Its spatial override comparison passed B4, and on S3b the full arm solved 0.92 versus 0.33 without sweeping. In K.2 dev, N3b directly isolates the new value override with 100% late solve in the full arm and 0% in the no-override arm across all four seeds. N3c clears the trial-memory margin across all four. These results support keeping the N3a benchmark as a diagnostic. [K.1-v2 smoke results](phase-k1-v2-smoke-results.md)

| Dev seed | Original bars passed | Amended bars passed | N3a late solve, full and no override | N3a overall solve, full and no sweep | N3a mean PAR-2 steps, full and no sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| 781 | 5/10 | 7/10 | 100% | 91.7% | 5.6667 |
| 782 | 7/10 | 8/10 | 100% | 91.7% | 6.3333 |
| 783 | 6/10 | 8/10 | 100% | 100% | 5.5833 |
| 784 | 6/10 | 8/10 | 100% | 100% | 5.0000 |

Both scores use the same saved round-six runs. Rescoring reproduced every original bar decision. B4 passes on all four seeds under the amendment. Amended B5 still fails on seed 782 because of the LSTD comparison (0.861111 versus 0.888889). B2 and B7 fail on 781, B6 fails on 783–784, and B8 fails on all four seeds. B9 and B10 pass in all four recorded runs. The largest round-trip checkpoint is 3,111,944 bytes.

## Development computation

Round-six results are under `runs/phase_k2_dev/r6_781` through `r6_784`. Each used six workers and one thread per worker. The round-six ledger totals 350.366 s of wall time and 1,618.359 s of process-tree CPU time across four seeds. Through verification of the scoring amendment, the ledger records 39 commands, including one failed command, and sums to 2,249.117 s of wall time and 8,903.060 s of process-tree CPU time. Some early debugging preceded the ledger and the corresponding cost is unavailable.

The measured P95 maxima across the three primary arms ranged from 10.951 to 13.632 ms by seed, above the 10 ms B8 threshold. The runner writes the 10-bar totals and B8 decision to runtime JSON. Scientific JSON contains the nine deterministic bar decisions and their corresponding counts for both scoring versions. [Computation reporting](computation-reporting.md)

## Pipeline complexity

The runner schedules 16 arms and one PI05 resume job. A full stream has 124 episodes, including 32 teaching deposits in N1b and 48 trials in N3c. The experiment uses ladders of up to 16 states, a three-feature cube, and up to eight raw actions per scored episode. Let $A$ and $M$ denote action and state dimensions of the relevant model, $d$ the coordinate dimension, $n$ the retained transition observations for a fit, $h$ the surviving hypotheses, $b$ the finite-horizon step budget, and $p$ the number of fitted features. The bounds below are per call unless stated otherwise. Running a stream sums these costs over actual calls and episodes.

| Phase | Time and storage |
| --- | --- |
| World and model construction | Ladder and cube transition tables take $O(MA)$ time and storage. A unit-cost distance oracle on an explicit spatial pose graph can traverse its $V$ states and $E$ edges in $O(V+E)$ time with $O(V)$ search workspace, plus successor generation. Observation normalization scales with the supplied entity, attribute, relation and action rows, including sorting for numeric lookup. Closed-scope order extraction checks at most $A$ operators and can materialize $O(M^2)$ reachability per canonical entry. |
| Spatial alignment and selection | Each soft fit uses eight alternating updates, 12 Sinkhorn passes per normalization, a $d$-dimensional Procrustes SVD, and dense matching for actions and states. An upper bound per alternation is $O(A^3 + d^3 + nAM(d+1) + 12(A^2+M^2))$ time and $O(A^2+M^2+nAM+AMd)$ workspace. The discrete spatial filter retains up to 128 hypotheses per scope. Model construction can propagate labels for $M$ passes at $O(hAM^2)$ plus frame transforms and row sorting. |
| Rank alignment and selection | Each of up to 64 retained rows stores action assignments, relative ranks and an $M$-by-$(M+1)$ offset/length mask. Extending an observation branches over candidate columns and feasible clipped displacements, tests $O(M^2)$ cells per candidate, and deduplicates rows by numeric signatures. If $q$ rows are generated, temporary storage is $O(q(M^2+A))$. Model construction scans the retained masks and active action/position/cell combinations in $O(hM^2+AM^3)$ time and uses $O(M^3+AM)$ workspace alongside the stored hypotheses. |
| Reward, chemistry and continuation | Dense ridge fitting with $n$ rows takes $O(np^2+p^3)$ time and $O(np+p^2)$ workspace. The implementation uses six feature slots, a ridge penalty of 0.01 and up to 64 commit observations per scope. LSTD accumulates a $p$-square eligibility-weighted system with $O(np^2)$ work and solves it in $O(p^3)$ time, using up to 512 recorded transitions per scope. Chemistry compares $2d_v$ signed axes per potion, uses $O(Ad_v)$ candidate storage and can enumerate up to $2^{d_v}$ corners. Dense finite-horizon planning takes $O(bMA)$ time and $O(bM+MA)$ workspace. |
| Online search and overrides | A* expands at most 96 nodes per call, in batches up to 24, generating up to $A$ successors each. With node cap $J=1{,}024$, open-set scans/sorts and array-based duplicate checks add work beyond the $96A$ successor bound. Node and successor workspace scales with $J$, the batch size, $A$, and the entity coordinates carried per node. The memo and sweep each cap at 4,096 nodes, and sweep settles at most 16 nodes per step. Sweep preprocessing builds $O(MA)$ discrete edges. Its implementation scans predecessor arrays per pop. A full reverse breadth-first search on an explicit unweighted graph is the $O(MA)$ direct reference. Override queries use capped 1,024-row numeric tables with scanned or indexed lookup depending on the path. |
| Neural training, replay and diagnostics | Each shared-basis row contracts eight $32$-by-$32$ matrices. For $r$ evaluated rows and embedding width $D$, the basis work per contraction or gradient is $O(rHD^2)$ with $H=8$, plus role-specific projections, a Role C score over up to $M$ embeddings per row, and $O(P)$ Adam/anchor work for $P$ trainable values. Role A trains on episode rows and bounded replay from up to 64 rows per replay scope. Role C uses 400 steps at canonical snapshots and the sparse-pair diagnostic uses 600 fit steps. Retention diagnostics evaluate 200 sequences for each of lengths 4, 5 and 6. The symbolic arm uses numeric lookup and table composition. |
| Serialization, validation and tuning | Each stage round-trip, PI05 resume check, and SHA audit processes the corresponding raw buffers in linear time and space in buffer bytes. Gates and diagnostic fits are charged separately from online latency. Selection and tuning include all ledgered dev rounds, diagnostics and failed commands above. Peak temporary workspace is tracked as process peak RSS, separately from persistent bytes. |

## Persistent storage

End-of-arm PI05 allocation in bytes from round-six seed 781. The full arm has the same allocation across all four dev seeds. Neural parameters and Adam/anchor state are float64. Remaining buffers use the numeric dtypes in the PI05 schema. Replay retains numeric rows. Disabling a mechanism in an ablation can leave its allocated buffers present.

| Component | Relmatrix full | Symbolic tabular | Adapted MLP | Tabular payout only |
| --- | ---: | ---: | ---: | ---: |
| Trainable parameters | 140,800 | 0 | 141,296 | 140,800 |
| Optimizer and anchor state | 704,000 | 0 | 706,480 | 704,000 |
| Replay | 286,848 | 0 | 286,848 | 286,848 |
| Persistent overrides | 98,320 | 98,320 | 98,320 | 98,320 |
| Reward-regression statistics and priors | 62,272 | 62,272 | 62,272 | 62,272 |
| Tabular contact memory | 0 | 12,296 | 0 | 0 |
| Kinematic tables and canonical bank | 1,526,912 | 1,526,912 | 1,526,912 | 1,526,912 |
| LSTD trajectory buffers | 640 | 640 | 640 | 640 |
| Other arrays and serialization overhead | 30,520 | 12,512 | 30,808 | 30,520 |
| **Total PI05** | **2,850,312** | **1,712,952** | **2,853,576** | **2,850,312** |

## Prior work

Bradtke and Barto's LS TD estimates fixed-policy continuation values using instrumental variables. Boyan adds eligibility traces and provides a Markov-chain reference with a known value function. Those results motivate G4 and the continuation baseline. Exploratory trajectories describe the behavior policy, whereas an immediate-payout model can be paired with a separate control objective. Tabular payoff means are a cheaper direct alternative when coverage is dense. Ridge can interpolate between observed payouts but a shared smooth fit can propagate a sharp local cliff into safe tiers. The protected prior and sparse override test address that failure mode. Rank and symbolic closure checks use standard functional-graph invariants and exact composition as direct references. [Prior work and primary-source notes](prior-work.md#phase-k2-reward-regression-vs-lstdλ-policy-evaluation-hamiltonian-chain-vs-poset-invariants-rtaa-and-par-2-2026-12-04)

## Pre-smoke expectations

These expectations are based on dev and do not alter the pass conditions. The original and amended columns use the same ten bars and differ only on the approved N3a clauses.

| Bar | Original dev passes | Amended dev passes | Smoke expectation |
| --- | ---: | ---: | --- |
| B1 Foundational competence | 4/4 | 4/4 | Likely pass |
| B2 Held-out ladder lengths | 3/4 | 3/4 | Likely pass, sensitive to first-episode transfer |
| B3 Zero-training analogy | 4/4 | 4/4 | Likely pass |
| B4 Override necessity | 0/4 | 4/4 | Original likely fails on the N3a gap. Amended likely passes. |
| B5 Mechanism isolation | 0/4 | 3/4 | Original likely fails on the sweep gap. Amended likely passes, with LSTD comparison risk. |
| B6 Frozen retention | 2/4 | 2/4 | Uncertain |
| B7 Baseline frontier | 3/4 | 3/4 | Likely pass, sensitive to contact and sparse-pair accuracy |
| B8 Latency and sweep bound | 0/4 | 0/4 | Likely fail on P95 latency |
| B9 PI05 and resume | 4/4 | 4/4 | Likely pass |
| B10 Gates and historical locks | 4/4 | 4/4 | Likely pass |
