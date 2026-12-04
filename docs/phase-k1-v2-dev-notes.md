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
