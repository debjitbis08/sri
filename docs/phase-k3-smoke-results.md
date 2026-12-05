# Phase K.3 smoke results

**Seed 795 · 2/10 bars · Closed at smoke (2026-12-05).**

The six-worker smoke ran from clean commit `5adc5742b7bf6459fb5c595fb5107d54f364f4bc` with frozen core SHA-256 `3896dec7ccb739f720ad7f992640a691b3179978f7dff37dc642deed05f1d8dd`. All five startup gates passed on gate seed 791. Confirmation seeds 796–800 are unused. The user waived the latency freeze precondition and B8 before the run (see the [contract](phase-k3-contract.md)). [Scientific receipt](../reports/phase-k3-smoke.json.gz) · [Runtime receipt](../reports/phase-k3-smoke-runtime.json)

## Pass bars

| Bar | Result | Smoke values |
| --- | --- | --- |
| B1 Foundational competence | Fail | S1 late 1.00 (two-crate 1.00), N1a late 1.00, N2 episode 1 1.00 against 0.00 for both controls, N2 overall 1.00. R1a late 0.33, R1b 0.89, R1c 0.80 against the 0.85 floor. |
| B2 R2a analogy, R2b prompts | Fail | R2b passed: frozen zero-shot 12/12 (6/6 role-reversed), first exposure 1.00, overall 1.00, no-prompt arm 0.25. R2a failed: early 0.50 and late 0.50, margin 0.25 over both controls (bar 0.30), PAR-2 ratio 0.81 (bar 0.65). |
| B3 Zero-training transfer | Fail | N2 1.00, R2a 0.58, R2b 1.00. Learned-state hashes unchanged on all three stages with zero writes and optimizer steps. |
| B4 Overrides and abstention | Fail | R3a late 0.83 against 0.67 without overrides (bar 0.85, margin 0.55). R3b late 1.00 against 0.00. R3c passed its part: lever classified confounded, no false identified setter, transfer 1.00 with zero pulls against 0.00 for the observational arm (8 pulls, 8 failures). |
| B5 Mechanism isolation | Fail | HER: early R1a+R1c solve 0.50 in both the full and no-HER arms. R3a/b early PAR-2 ratio to LRTA* 0.668 (bar 0.65). R3a full against no sweep: solve 0.67 against 0.17, PAR-2 53.6 against 95.3. |
| B6 Frozen retention | Fail | R4 mean 0.857 (bar 0.92) against 0.738 destructive. R4_R1a 0.50 and R4_S2 0.50; other stages 1.00. Multi-hop k=4..6: S1 1.000, N1a interior 0.951, R1c 0.990 (MLP 0.782, 0.694, 0.723). |
| B7 Frontier | Fail | First-role prediction 0.75 full, 0.75 MLP, 0.00 symbolic. MLP minus full late solve is 0.25 on R2a (bar 0.10). R2b frozen zero-shot 1.00 full, 1.00 symbolic, 0.50 MLP. Role C retention mean 0.980 full against 0.733 MLP. |
| B8 Latency (waived) | Fail | Key-arm max P50 10.75 ms and P95 16.37 ms, both on the symbolic arm in R3a. All-arm P95 17.98 ms. Sweeps capped at 16. Seed wall 219.8 s (bar 180 s). |
| B9 PI06 and resume | Pass | Largest checkpoint 3,928,000 bytes. All round trips matched. Midstream reload gave identical episodes and state with max parameter difference 0. |
| B10 Gates and locks | Pass | G1–G5 passed, historical locks held, the untrained arm made inference calls on every stage. |

## Where the full arm does not solve

The user's stated goal for the next step is solve rate, with latency unimportant. The full arm's unsolved stages on seed 795 are below. Late solve is the stage's late window, overall solve covers every episode.

| Stage | Late solve | Overall solve | Best other arm (late) |
| --- | ---: | ---: | --- |
| R1a | 0.33 | 0.17 | 0.83 destructive update; 0.67 no HER; 0.50 symbolic |
| R2a | 0.50 | 0.50 | 0.75 MLP, zero-training, no replay, naive anchor |
| R1c | 0.80 | 0.90 | 0.80 in every trained arm |
| R1b | 0.89 | 0.78 | 1.00 naive anchor and no replay |
| R3a | 0.83 | 0.67 | 1.00 observational arm; 0.00 symbolic and MLP |
| R4_R1a | 0.50 (frozen) | — | 1.00 symbolic, naive anchor |
| R4_S2 | 0.50 (frozen) | — | 0.67 in every retaining arm |
| S1 | 1.00 | 0.60 | — |

R1a is the weakest stage in every arm, and R1c caps at 0.80 in every trained arm, which points to the fixtures or to a shared mechanism rather than to a single ablated factor. The zero-training arm solved R2a at 0.58 overall, more than the full arm's 0.50 with learning on.

## Quality and computation

| Arm | CPU s | Max P50 ms | Max P95 ms | PI06 bytes | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relmatrix full | 107.45 | 6.29 | 16.33 | 3,894,400 | 21,749 |
| Adapted MLP | 134.17 | 10.00 | 16.14 | 3,928,000 | 22,429 |
| Symbolic tabular planner | 49.29 | 10.75 | 16.37 | 2,398,960 | 0 |

Runner wall time was 283.09 s, including 62.95 s for the gates. Aggregate worker CPU was 1,242.94 s. The largest worker peak RSS was 418,460 KiB. The outer ledger measured 285.04 s wall and 1,312.46 s process-tree CPU. Development and tuning costs are in `runs/phase_k3_dev/dev_ledger.jsonl` (ignored by git). The development results doc reports a subtotal; commands after it, including a series of external diagnostic scripts, are recorded in the ledger but not summed here.

## Closure (2026-12-05)

Phase K.3 is closed at the smoke result (2/10). Confirmation seeds 796–800 remain unused, following the program rule used since Phase I.2. `src/phase_k3_core/` stays frozen at `3896dec7…`. No root-cause analysis was done at closure, at the user's request to close without spending time on fixes.
