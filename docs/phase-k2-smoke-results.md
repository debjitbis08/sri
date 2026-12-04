# Phase K.2 smoke results

**Seed 785 · 5/10 amended bars, 4/10 original · Hold for review.**

The six-worker smoke ran from clean commit `f1457d342c2fda5c36b5f4ca998e47cbedd64561` with frozen core SHA-256 `69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d`. All five startup gates passed on gate seed 781. The receipts agree on the frozen digest and contain only smoke seed 785. Confirmation seeds 786–790 are unused. [Frozen contract](phase-k2-contract.md) · [Scientific receipt](../reports/phase-k2-smoke.json.gz) · [Runtime receipt](../reports/phase-k2-smoke-runtime.json)

## Pass bars

| Bar | Original | Amended | Smoke result |
| --- | --- | --- | --- |
| B1 Foundational competence | Pass | Pass | S1 late solve 1.00, including two-crate episodes. N1a late solve 1.00. N1b payout $R^2=0.999888$. |
| B2 Held-out ladder lengths | Fail | Fail | First-episode solve 0.25 versus 0.50 for both cold start and no analogy. Later episodes solved at 1.00 and the PAR-2 ratio was 0.4639 against both controls. |
| B3 Zero-training analogy | Fail | Fail | N2 overall solve 0.75 versus the 0.85 floor, with zero optimizer steps. |
| B4 Override necessity | Fail | Pass | N3a late solve 1.00 in both arms. N3b late solve 1.00 versus 0.00 without overrides. N3c late solve 1.00. |
| B5 Mechanism isolation | Fail | Fail | Early N3a/b PAR-2 ratio versus LRTA* was 0.7285 against the 0.65 cap. Trial-memory solve margin was 1.00. Full versus LSTD overall solve was 0.6944 versus 0.2500 across the specified stages. Early N1b payout accuracy beat tabular 0.5938 to 0.3438. |
| B6 Frozen retention | Fail | Fail | N4_N2 solve was 0.875 against the 0.90 floor. The other three N4 stages solved at 1.00. Mean N4 solve was 0.96875 versus 0.43750 for destructive update. Post-N3c N1a $k=4..6$ rollout was 0.9660 interior, 0.7008 boundary, and 1.0000 exact table composition (versus 0.5332 interior for adapted MLP, 0.2244 naive anchor, 0.1543 no replay, and 0.1718 destructive; S1 $k=4..6$ rollout was 1.0000 full versus 0.5117 MLP). |
| B7 Baseline frontier | Pass | Pass | Full and MLP tied on the specified late solve rates. First-contact accuracy was 0.60 full, 0.00 symbolic and 1.00 MLP. Held-out completion was 0.40 full, 0.20 MLP, 0.00 raw lookup and 1.00 symbolic closure. |
| B8 Latency and sweep bound | Fail | Fail | Key-arm maxima were 2.3974 ms P50 and 11.2497 ms P95. All-arm max P95 was 12.4785 ms. Sweep capped at 16 and the seed job group finished in 68.89 s. |
| B9 PI05 and resume | Pass | Pass | Largest checkpoint 3,111,944 bytes. All round-trip hashes matched. Midstream reload reproduced the episode results and final SHA-256 with max parameter difference 0. |
| B10 Gates and historical locks | Pass | Pass | G1–G5 passed, all historical locks passed and the untrained arm recorded inference calls on every evaluated stage. |

N3a diagnostic gaps were zero. The full and no-sweep arms both solved 1.00 overall at 5.3333 mean PAR-2 steps. The frozen B7 sparse-pair probe scored ten pairs across five even interior states (2, 4, 6, 8, 10), while the specification described six even interior states.

## Quality and computation

Overall solve rates below use the same 92 episodes through N3c for all four arms. N4 retention is shown separately because the tabular payout arm ends after N3c. CPU seconds cover the whole arm job, including stage execution, checks and any arm-specific diagnostics. Latencies are the maxima of stage percentiles for online select plus observe.

| Arm | Solve through N3c | N4 solve, 32 episodes | CPU s | Max P50 ms | Max P95 ms | PI05 bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Relmatrix full | 69/92 | 31/32 | 36.1069 | 2.1612 | 10.4084 | 2,850,312 |
| Symbolic tabular planner | 68/92 | 31/32 | 11.7463 | 2.3162 | 11.2497 | 1,712,952 |
| Adapted MLP | 69/92 | 31/32 | 18.4631 | 2.3974 | 10.8213 | 2,853,576 |
| Tabular payout only | 49/92 | — | 31.9645 | 2.2240 | 10.7495 | 2,850,312 |

| Persistent bytes | Relmatrix full | Symbolic tabular planner | Adapted MLP | Tabular payout only |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 140,800 | 0 | 141,296 | 140,800 |
| Optimizer and anchor state | 704,000 | 0 | 706,480 | 704,000 |
| Replay | 286,848 | 0 | 286,848 | 286,848 |
| Overrides | 98,320 | 98,320 | 98,320 | 98,320 |
| Reward statistics and priors | 62,272 | 62,272 | 62,272 | 62,272 |
| Other arrays and serialization | 1,558,072 | 1,552,360 | 1,558,360 | 1,558,072 |

Runner wall time was 86.65 s, including 17.45 s for the gates. Aggregate worker CPU was 393.77 s. The largest individual worker peak RSS was 404,308 KiB. The outer smoke ledger measured 88.506 s wall and 416.571 s process-tree CPU. The symbolic arm solved one fewer common episode with about one-third of the full arm's job CPU and 60% of its checkpoint bytes. Both solved 31 N4 episodes. They differed on first-contact prediction and sparse-pair closure.

## Closure (2026-12-04)

Phase K.2 is closed at the smoke hold (`5/10` amended, `4/10` original). Confirmation seeds `786–790` remain unused, following the program rule used in Phases I.2, J, K.1, and K.1-v2. `src/phase_k2_core/` stays permanently frozen at `69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d`.

**Root cause of B2, B3, B5, and B6 (verified from frozen `src/phase_k2_core/` and saved receipts, without running unburned seeds).** Every non-latency failure on seed `785` stems from a single rank-orientation gauge asymmetry between `align.order_invariants` (`src/phase_k2_core/align.py:433-445`) and `align.rk_rep` (`src/phase_k2_core/align.py:574-580`) that was masked on all four dev seeds (`781–784`) by a $(1/2)^4 = 1/16$ draw:
1. On a reversible clamped ladder, both `inc` ($\min(r+1, M-1)$) and `dec` ($\max(r-1, 0)$) satisfy `acyc[a] and n_fix[a] == 1 and n_im[a] == nst - 1`. `order_invariants` iterates raw actions in sorted action-ID order and picks the first match. All four dev seeds drew `act_id[L_INC] < act_id[L_DEC]` in `N1a`, orienting canonical rank upward (`c_w` peaking at $\tilde{r} = M_s - 1$, `jump2` step $= +2$). Seed `785` drew `act_id[L_DEC] = 96,895 < act_id[L_INC] = 997,875`, orienting canonical rank downward (`c_w` peaking at $\tilde{r} = 0$, `jump2` step $= -2$).
2. `rk_rep(F0)` selects `(off, ms)` via `np.lexsort((off, -(ms - off)))`, maximizing unvisited slack *above* the anchor while choosing the minimum feasible `off` (zero unvisited slack below the lowest visited $\tilde{r}$ state). When high payout lay at $\tilde{r} = 0$ on seed `785`, once `kin.identified(s)` turned `True` (~8 probes), `rk_rep` falsely clamped $\tilde{r} = 0$ at the highest visited interior tier; `_value_action` (`src/phase_k2_core/api.py:755-771`) then harvested prematurely at interior tiers (`N2` Ep 1 `0.25`, `zero_train` `0.75`, `N3b` Eps 1–4 safe-tier harvests inflating the `LRTA*` PAR-2 ratio to `0.7285`, and `N4_N2` Ep 0 `2`-step harvest giving `0.875`), while `_learn_reward` (`src/phase_k2_core/api.py:1295-1314`) wrote spurious `R_VALUE` overrides from ungrounded `state_rank`.
3. **B8 latency (`11.25 ms` key-arm max P95 on `S1`, including `0`-parameter `symbolic_tabular_planner_baseline`).** Driven by per-batch `np.unique`/`np.isin` node-key scans in 96-expansion A* and Python-loop predecessor scans in `Sweep`, not neural evaluation.

**What K.2 established out of sample (`seed 785`):** `G1–G5` pass; the `K.1-v2` blocked-first 2-crate bug (`B1`) is fixed (`1.00` late solve); `GK_ATTR` ladder transfer across held-out lengths $M_2 \in \{7, 10, 13, 16\}$ solved `1.00`; protected `R_VALUE` cliff overrides (`1.00` vs. `0.00`), 4-trial bounded-cube belief (`1.00` vs. `0.00`), and policy-independent ridge+DP over `LSTD(λ)` (`0.6944` vs. `0.2500`) and tabular payouts (`69/92` vs. `49/92`) all succeeded; and post-`N3c` shared-basis `self.B` multi-hop retention held `1.000` on `S1` and `0.9660` on `N1a` interior (`vs. 0.5332` MLP, `0.2244` naive anchor, `0.1543` no replay). Both the rank-orientation gauge fix and open-addressed planner hashing carry forward into [Phase K.3 (`src/phase_k3_core/`)](phase-k3-spec.md).

