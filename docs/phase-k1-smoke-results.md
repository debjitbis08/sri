# Phase K.1 Smoke Results — seed 765 (hold, 6/10 bars)

> Contract [phase-k1-contract.md](phase-k1-contract.md), core `src/phase_k_core/` SHA `e7f2b610…` frozen at `f1b13b8`.
> Receipts: `reports/phase-k1-smoke.json.gz` (deterministic, mtime 0) and `reports/phase-k1-smoke-runtime.json`
> (`git_at_start` = `git_at_end` = `f1b13b8`, clean). Confirmation seeds 766–770 not run.

The outcome is the one pre-registered from dev seeds 761–764: the same six bars pass and the same four fail, for the
reasons given in contract §6.

## Bars

| Bar | Result | Seed 765 |
|---|---|---|
| B1 S1 competence | PASS | full late 1.00; untrained 0.00 |
| B2 S2 early transfer | FAIL | full early solve 1.00 in 19.0 mean steps; cold start and no-analogy 0.75 in 22.25 (delta 0.25 < 0.30; step ratio 0.85 > 0.60) |
| B3 S2 zero training | FAIL | zero-train late **1.00** (no gradient steps in S2); untrained late 0.17 (> 0.15) |
| B4 override vs rigid | FAIL | full late 1.00 / 1.00 / 1.00 on S3a/b/c; rigid 0.00 / 0.00 / **1.00** |
| B5 S3 synergy | FAIL | mean steps eps 1–6: full 22.9, cold 25.6 (0.90×), LRTA* 59.0 (0.39×); S3b full 1.00 solve vs no-sweep 0.08 |
| B6 S4 retention | PASS | full 1.00 / 1.00 frozen; destructive 0.00 / 0.00; naive EWC 1.00 / 1.00 |
| B7 MLP parity + composition | PASS | MLP − full late 0.00 on all five stages; operator probe 1.00 at k = 4/5/6 vs MLP 0.655 / 0.545 / 0.455 |
| B8 latency | PASS | max P50 1.73 ms (zero-train S2), max P95 3.38 ms; seed wall 10.9 s on 11 workers |
| B9 PI04 | PASS | max checkpoint 1,741,040 B, all round trips exact; mid-S3 resume max \|Δθ\| = 0.0, equal SHA and episodes |
| B10 audits | PASS | 0 language-independence violations; untrained inference calls 431–847 per stage |

## What the run shows

- **Alignment works and is cheap.** With a schema of fresh action IDs, ego codes, attributes and a hidden D_4 frame, the
  full agent finished alignment by step 14 of S2 episode 1 using 3 probes. Cold start took 36 steps and 16 probes.
  With weights frozen and the scope re-aligned in every episode, the zero-training arm solved every late S2 episode.
- **The transfer gain is modest, and that is why B2/B5 fail.** Cold start pays once per new schema: episode 1 of S2 took
  45 steps vs 32 for full; S3 episode 1 took 54/45/49 vs 42/35/38. After that both are optimal. Over the bars' windows
  this gives 0.85× (S2) and 0.90× (S3), not the required 0.60× / 0.75×.
- **Local overrides do what they claim where the violation is a trap.** Rigid priors never solve S3a (ice) or S3b
  (portal) late; the full agent solves both from episode 2 without touching the canonical bank. S3c (reversed turns)
  is not a trap: a replanning agent recovers from each wrong turn. B4 fails on that sub-world only.
- **Non-destructive adaptation matters for retention.** Overwriting the shared bank from S3 surprises drops S4 to
  0.00 on both layouts; the scoped tables keep 1.00.
- **The relational operators compose; the matched MLP does not.** This is the theory-predicted result for exact linear
  group representations. The end-of-stream probe equals the post-S1 values, because the probe now trains its own copy
  of the basis.
- **The EWC variant is not what carries retention here.** Naive and precision-weighted consolidation give the same S4
  solve rates. The S1 scorer class diagnostic covers only 3 prototypes (full 0.67 → 0.67, naive 0.67 → 0.33), too
  few to read as evidence either way.

## Costs

Smoke: 11.3 s wall, 78.9 s aggregate worker CPU, max worker RSS 263,508 KiB. Pre-freeze dev cost: contract §9
(237.0 s wall / 1,366.7 s CPU ledgered, plus about 20 unledgered diagnostic runs of unmeasured cost).

## Decisions for review

1. Whether the B2/B5 thresholds or the 3 × optimal budget should change for a K.1-v2. A tighter budget would make cold
   start fail episode 1, but would be chosen after seeing results.
2. Whether S3c should be redesigned so the violation really traps, for example a mirrored-motion zone, or kept as the
   observed negative of the program's premise.
3. Whether the untrained control should lose within-episode kinematic learning (B3), which would change what "live
   state" means.
4. The EWC attribution: keep the program's completed-square rule, or switch to Huszár / online EWC (prior-work K.1).
