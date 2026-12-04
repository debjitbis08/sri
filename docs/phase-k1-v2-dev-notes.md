# Phase K.1-v2 dev notes (unfrozen)

Dev-time record for [phase-k1-v2-spec.md](phase-k1-v2-spec.md). Seeds used: dev 771–774 only. Smoke seed 775
and confirmation seeds 776–780 have not been run. Nothing here is frozen. The contract must restate every
change listed below.

## Round 2 (2026-12-04): fixes for B2–B8

The starting point was commit 549270f. A root-cause list (pasted by the user) named one cause per failing bar.
Each claim was checked against traces before any code changed.

| Bar | Claimed cause | Checked finding | Change |
|---|---|---|---|
| B3 | Frozen agents wipe the ephemeral scope at every episode | Confirmed: zero-train re-probed 8–10 steps in every episode | The ephemeral scope and its episode contact table carry over between consecutive frozen episodes with the same raw action set. A different action set replaces them. Nothing persistent is written and there are no optimizer steps |
| B2, B5 | Probing all A₂ = 8 actions burns the step budget | Partly. The larger cause was in the planner: after a wall bump, the 96-expansion A* failed and the agent took random known actions (11 of 30 steps in one traced episode) | See the two planner bugs below. Goal-directed probing was tried and rejected (see below) |
| B4, B7 | S3b exploration misses the pad | Same planner bugs | — |
| B6 | Destructive overwrites never reach `B` | Half right. Overwrites did not reach the Role C targets. But almost every surprise changes only a displacement, and Role C encodes discrete state transitions only. On seed 773 (traced), no overwrite of the shared entry changed a state transition. After that entry was corrupted, the S3 scopes wrote canonical entries of their own | The overwrite now rewrites the Role C target and refits `B` unanchored. Composition is scored against the S1 canonical table captured by the runner. In practice this changes nothing (see Remaining) |
| B8 | Per-step allocation overhead plus worker contention | Partly. See Remaining | None |

### Planner bugs found

1. **Backward sweep popped one distance layer per step.** `Sweep.step` popped the open set present at call
   time, then stopped. Near the goal that set has fewer than 16 positions, so the sweep advanced one BFS
   layer per environment step: radius 1, 2, 3, … while A* used it as a heuristic. It now keeps popping,
   one exact distance layer at a time, until the B_sweep = 16 budget is spent (`max_sweeps_per_step` is still
   16).
2. **The sweep restarted on every model rebuild.** Identifying a no-op action, or seeing a new prototype,
   rebuilt the planner context and reset the sweep. In first episodes it never finished. It now restarts only
   when something it reads changes: goal, translation set, static map, passability, hazards, slides or portal
   exits.

### Navigation change

Once the aligned scope is navigable, the agent moves toward the goal along the best partial A* path instead
of going back to probing. Navigable means known translations span all d coordinates. This applies both when
choosing between probing and planning and inside the planner fallback order.

### Tried and rejected (dev seeds 771–774)

- **Goal-directed probe order.** Try unseen actions only until one translation and one state change are seen,
  then resolve those operators. S2 first-episode solve fell from 0.75 to 0.50 and S1 late solve fell from
  0.96 to 0.71: inverse turns and other actions went unidentified, so each left turn cost three right turns.
  Reverted. The spec's order (every untried action once) stays.
- **Novelty price P_NOVEL > 0** (treat never-seen entity types as costly to enter). S2 first-episode solve
  fell from 0.75 to 0.56 at price 1 and to 0.44 at price 3. Kept at 0.
- **Larger A* batch (48, 96).** Latency unchanged. Search cost scales with node expansions (about
  0.057 ms each, about 2,500 numpy calls per search), not with batch count.

### Dev results (all 11 arms, `--workers 11`; mechanical gates run on 771, G1–G5 pass)

| Seed | B2 first / late / step ratio vs cold | B3 zero-train | B4 S3a/b/c full late | B5 vs cold / LRTA* | B6 composition full / destructive / naive; S4 S1/S2 | B8 max P50 / P95 ms | Bars passed |
|---|---|---|---|---|---|---|---|
| 771 before | 0.00 / 0.88 / 0.92 | 0.33 | 0.83 / 0.67 / 0.83 | 0.87 / 0.78 | 1.00 / 0.92 / 0.89; 1.00 / 1.00 | 6.2 / 21.1 | 2 |
| 771 after | 0.75 / 1.00 / 0.89 | 0.83 | 1.00 / 0.83 / 1.00 | 0.83 / 0.74 | 1.00 / 0.74 / 0.51; 1.00 / 1.00 | 5.0 / 20.5 | 3 |
| 772 before | 0.50 / 0.62 / 0.95 | 0.33 | 1.00 / 0.67 / 1.00 | 0.91 / 0.82 | 1.00 / 0.34 / 0.29; 1.00 / 0.88 | 7.6 / 17.1 | 2 |
| 772 after | 1.00 / 1.00 / 0.84 | 1.00 | 1.00 / 1.00 / 1.00 | 0.90 / 0.78 | 1.00 / 0.71 / 0.45; 1.00 / 1.00 | 9.1 / 18.7 | 5 |
| 773 before | 0.00 / 0.88 / 0.96 | 0.00 | 1.00 / 0.67 / 1.00 | 0.90 / 0.84 | 1.00 / 0.94 / 1.00; 1.00 / 0.62 | 9.0 / 17.2 | 1 |
| 773 after | 0.50 / 1.00 / 0.95 | 0.83 | 1.00 / 1.00 / 1.00 | 0.89 / 0.75 | 1.00 / 0.92 / 0.99; 1.00 / 1.00 | 8.9 / 17.8 | 2 |
| 774 before | 0.50 / 0.75 / 0.98 | 0.42 | 1.00 / 1.00 / 0.83 | 0.91 / 0.86 | 0.98 / 0.47 / 0.37; 0.62 / 0.88 | 4.6 / 18.1 | 3 |
| 774 after | 0.75 / 0.88 / 0.93 | 0.92 | 1.00 / 1.00 / 1.00 | 0.83 / 0.71 | 1.00 / 0.48 / 0.69; 1.00 / 1.00 | 6.5 / 20.0 | 4 |

"Passed" for 772–774 excludes B10, because their gates were skipped. B1 and B9 did not change: B1 fails only
on 773 (S1 late 0.83); B9 passes everywhere.

### Remaining failures and their causes

- **B2 step ratio ≤ 0.70.** Measured 0.84–0.95. Cold start and no-analogy now also benefit from the planner
  fixes. On a 16-step optimal maze, a first episode costs about 9 probes plus 16 steps. Even with near-optimal
  later episodes, the domain mean is about 19 charged steps, against about 18 needed.
- **B3 ≥ 0.85.** Measured 0.83 on 771 and 773: one missed first episode per seed.
- **B5 ≤ 0.72× cold, ≤ 0.65× LRTA\*.** Measured 0.83–0.90 and 0.71–0.78. Cold start solves S3 in one or two
  episodes, so the analogy advantage over episodes 1–4 is small.
- **B6 destructive ≤ 0.35.** The ablation as specified cannot degrade composition much. Its surprises are
  displacement surprises, which Role C does not encode. What remains is drift from unanchored Role A training:
  0.48–0.92, varying by seed. Naive-EWC is below full on 3 of 4 seeds.
- **B7.** Full minus MLP composition is ≥ 0.15 only on 772 and 774. The MLP reaches 0.93–0.94 on 771 and 773.
- **B8.** A* is 4–5 ms per search single-process (96 expansions). It runs on 23% of steps, and 112 of 1,482
  steps run two searches. Single-process P95 is 9–11 ms. With `--workers 11` on 6 physical cores it is 17–20
  ms. Switching to `--workers 6` did not change wall time (29 s) and lowered P95 only somewhat. Meeting
  P95 ≤ 6 ms needs a faster search (fewer numpy calls per expansion, or a compiled kernel) or a bar measured
  without hyperthread contention. The one-off Role C training at the S1 canonical write (0.7–1.2 s inside one
  step) affects the maximum only.

### Cost of this round (dev ledger, `runs/phase_k1_v2_dev/dev_ledger.jsonl`)

44 ledgered runs, 764 s wall, 4,093 s user+sys CPU (1 failed run).

| Label | Runs | Wall (s) | CPU (s) |
|---|---|---|---|
| dev-run (full 11-arm seeds) | 12 | 339.9 | 2,588.2 |
| dev-run-workers6 | 1 | 31.4 | 149.1 |
| diag-s2-variants, diag-pnovel (selection) | 6 | 116.0 | 1,047.5 |
| diag-trace-s2, diag-destructive | 17 | 114.6 | 133.8 |
| latency-batch, latency-breakdown, profile | 7 | 106.4 | 118.1 |
| unit-tests | 1 | 56.1 | 56.1 |

The ledger total for all of K.1-v2 dev is 134 runs, 1,699 s wall, 6,569 s CPU.

## Round 3 (2026-12-04): pre-freeze changes requested from a second root-cause list

The user pasted a plan: fix three code issues, change the B2/B5/B6 formulas, verify on 771–774, freeze, then smoke
on 775. Each claim was checked first.

| Claim | Checked finding | Kept? |
|---|---|---|
| S2 first episodes fail because the alignment filter lets several raw actions take the same active operator (no injectivity), so probes look unsafe | Injectivity was indeed missing, though the module docstring says the assignments are injective. Each active action class is now capped at its S1 size; identity and null stay unlimited. But the traced failures on 771/773 are a different mechanism: the first contact with an unseen wall colour, then a detour while the restarted sweep catches up. With the goal search stuck, novelty exploration walks back to touch unseen entity types. Dropping novelty exploration in that case gives S3b late solve 0.0 (it is how the pad is found), so that was reverted | Injectivity kept (774 first-episode 0.75 → 1.00). It does not fix 771/773 |
| B7: the MLP has disjoint Role A / Role C weights, so it avoids interference | True of the code. But MLP composition *rises* from S1 to S3 (772: 0.51 → 0.73), so interference is not its problem. A shared MLP trunk was not built: it could only help B7 by weakening the baseline after seeing dev data | Not done |
| B7: uniform operator sampling is dominated by identity operators | Tested by sampling only state-changing operators. MLP composition rose to 1.00 on 773/774 and B7 then failed where it had passed. Identity hops are the MLP's weak point, not filler | Reverted to uniform sampling |
| B8: the expand memo re-sorts all arrays every batch | True; replaced with append-only buffers and a sorted key index. Gain: 0.057 → 0.051 ms per expansion | Kept |
| B8: 11 workers on 6 physical cores inflates latency | True. Runner default is now `--workers 6`. Wall time is unchanged (27–28 s per seed) | Kept |
| B2/B5 step ratios have a floor of about 0.85 under 1.85× censoring | Consistent with the dev ratios. B2/B5 now use PAR-2 steps (an unsolved episode costs 2 × budget); charged steps are still reported | Kept (formula change after dev, disclosed) |
| B6: tie the destructive check to S4 competence | Destructive ≤ 0.35 is now the mean of its S4_S1 and S4_S2 solve rates. Full ≥ 0.90 composition and full > naive-EWC are unchanged | Kept (formula change after dev, disclosed) |

### Dev results after round 3 (`--workers 6`; gates on 771, G1–G5 pass)

| Seed | B1 S1 late | B2 first / ratio cold, no-analogy | B3 | B4 S3a/b/c | B5 vs cold / LRTA* | B6 destructive S4 / naive comp | B7 full / MLP comp | B8 P50 / P95 ms | Bars (B10 counted for all) |
|---|---|---|---|---|---|---|---|---|---|
| 771 | 1.00 | 0.50 / 0.68, 0.67 | 0.83 | 1.00 / 0.83 / 1.00 | 0.64 / 0.52 | 0.31 / 0.71 | 1.00 / 0.93 | 3.1 / 12.2 | 5 |
| 772 | 1.00 | 1.00 / 0.62, 0.57 | 1.00 | 1.00 / 1.00 / 1.00 | 0.76 / 0.58 | 0.25 / 0.28 | 1.00 / 0.73 | 5.6 / 13.3 | 8 |
| 773 | 0.83 | 0.50 / 0.76, 0.83 | 0.83 | 1.00 / 1.00 / 1.00 | 0.77 / 0.54 | 0.06 / 0.99 | 1.00 / 0.94 | 5.6 / 11.9 | 4 |
| 774 | 1.00 | 1.00 / 0.53, 0.53 | 1.00 | 1.00 / 1.00 / 1.00 | 0.73 / 0.52 | 0.44 / 0.44 | 0.99 / 0.71 | 2.9 / 11.9 | 7 |

B8 fails on every seed. A* costs about 0.05 ms per expansion, so a 96-expansion search costs about 5 ms
single-process, and about 25% of steps run one. Under the spec's own rule ("do not freeze if a bar is structurally
broken on dev"), B8 blocks the freeze. The freeze and the seed-775 smoke were not run.

## Round 4 (2026-12-04): sweep finish and frontier step; performance work dropped

Two changes from a third pasted list were kept:

1. **Sweep radius when finished.** When the backward sweep runs out of open positions, every position it never
   settled is unreachable under the model. Its heuristic is now INF; before, it was the last popped distance.
2. **Frontier step while the sweep runs.** When no searched node lowers h, A* now returns the path to the open
   frontier node with the lowest g + h (RTAA*-style). While the sweep has not finished, the agent takes one step
   along that path instead of exploring novel prototypes. Once the sweep finishes, the unreachable goal gets
   INF and novelty exploration still finds the S3b pad.

A scalar-integer planner kernel was built and checked against the vectorised one: 4,768 node predictions,
0 mismatches. With a per-column successor dedupe and a vectorised `soft_align`, it brought single-process P50
from about 1.3 to 0.85 ms. P95 stayed at about 6.7 ms. Its one-node-at-a-time heap order changed search
results, and dev bars fell: 772 8 → 6, 773 4 → 3, 774 7 → 4. The user then said to stop performance work and
leave B8 as is, so all performance changes were reverted.

Dev results with only changes 1–2 (`--workers 6`; gates G1–G5 pass on 771):

| Seed | B1 | B2 first / late / PAR-2 ratio vs cold, no-analogy | B3 | B4 S3a/b/c | B5 vs cold / LRTA* | B6 full S4 S1/S2; destructive S4; naive comp | B7 MLP comp | B8 P50/P95 | Bars (B10 counted) |
|---|---|---|---|---|---|---|---|---|---|
| 771 | 1.00 | 0.50 / 0.88 / 0.75, 0.74 | 0.83 | 1.00 / 0.83 / 1.00 | 0.80 / 0.65 | 1.00/0.75; 0.00; 0.68 | 0.93 | 3.0 / 12.0 | 3 |
| 772 | 1.00 | 1.00 / 1.00 / 0.60, 0.60 | 1.00 | 1.00 / 1.00 / 1.00 | 0.84 / 0.64 | 1.00/1.00; 0.06; 0.45 | 0.73 | 4.5 / 11.7 | 8 |
| 773 | 0.83 | 1.00 / 1.00 / 0.61, 0.66 | 1.00 | 1.00 / 1.00 / 1.00 | 0.70 / 0.49 | 1.00/1.00; 0.00; 1.00 | 0.94 | 5.4 / 11.6 | 7 |
| 774 | 1.00 | 1.00 / 1.00 / 0.53, 0.53 | 1.00 | 1.00 / 1.00 / 1.00 | 0.67 / 0.48 | 1.00/1.00; 0.38; 0.41 | 0.71 | 4.5 / 12.0 | 8 |

Totals 26/40 (round 3: 24/40). Frozen at this state; see [phase-k1-v2-contract.md](phase-k1-v2-contract.md).
