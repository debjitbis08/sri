# Phase K.6 closure

**K.6 closed after smoke seed 826 passed all three gates.** Seed 826 was evaluated once on clean commit `037617c2c44bed12fbcd41768689dcb800ba28e0`. Its eight K.6 core files matched `902a0f1eea35f27fcb482f8859310c5e26723b60` by SHA-256. All 21 startup unit tests passed and the static audit found zero violations. Confirmation seeds **827–831 remain unburned**. [Smoke results and hash lock](phase-k6-smoke-results.md)

## Verified results

| Seed | G-K6-1 | G-K6-2 | G-K6-3 | Frozen B2 post-calibration | B2 pairs | Matched |
|---|---|---|---|---:|---:|---:|
| 821 | Pass | Pass | Pass | 28/28 | 4/4 | 3/3 |
| 822 | Pass | Pass | Pass | 28/28 | 4/4 | 3/3 |
| 823 | Pass | Pass | Pass | 28/28 | 4/4 | 3/3 |
| 824 | Pass | Pass | Pass | 28/28 | 4/4 | 3/3 |
| 825 | Pass | Pass | Fail | 0/28 | 0/4 | 0/3 |
| 826 | Pass | Pass | Pass | 28/28 | 4/4 | 3/3 |
| Pooled | 6/6 seeds | 6/6 seeds | 5/6 seeds | 140/168 | 20/24 | 15/18 |

All six seeds passed the 21 direct one-hot probes and solved every World A and frozen World B1 post-calibration episode. The frozen B2 arms recorded zero expensive post-calibration errors and zero decoy deliveries. The 28 B2 misses were timeouts on 825. The frozen counters beat the reset controls on the same-history transfer, extrapolation, and paired comparisons in B1 and B2. [Gate and follow-up verification](phase-k6-gate-results.md) · [Development validation](phase-k6-development-validation-results.md) · [Smoke results](phase-k6-smoke-results.md)

On 826, the frozen and plastic B2 arms both selected `consumed_deposit` and solved all 28 post-calibration episodes. Appearance-off also solved all 28. It recorded 68 wrong tries and 32 expensive errors, against 24 wrong tries and zero expensive errors for the frozen arm. The reset B2 arm timed out on all 28. The checkpoint round-tripped exactly with `max |Δθ| = 0.0`, and both frozen transfer arms had zero parameter drift. The smoke matrix used 602.370 wall seconds, 602.185 child CPU seconds, and 359,272 KiB peak child RSS. [Smoke results](phase-k6-smoke-results.md)

## Deferred findings

- **825 B2 event disambiguation.** The bounded curiosity retry recovered delivery discovery and yielded four valid calibration deposits. Every observed recipient toggle coincided with consumption, leaving `consumed_deposit` and `any_toggle_at_box` tied. The deferred diagnosis concerns the empty-contact `contact_contrast` path. `witnessed_options(..., probe=True)` kept K.4's `ix_tried` entry, which excludes the distinguishing contact in the provisional option filter. The frozen arm remained unbound and timed out in all 28 post-calibration episodes. Reference event mapping restored every B2 transfer, extrapolation, and paired episode in the same-history diagnostic. The probe retry issue remains deferred at closure. [825 evidence](phase-k6-development-validation-results.md#seed-825-diagnosis-and-comparison)
- **791 K.5 wrong-try comparison.** The combined follow-up recovered all four active layouts and solved three of four with appearance off. Its active/off wrong-try totals were 7/6, failing the strict historical comparison. Fix 1 let the appearance-off arm recover on layout 2, reducing that layout's wrong tries from 46 to 4. The observed 42-try reduction accounts for the reversal while the fixed and load probes and all active layout criteria passed. The historical scorer and Fix 1 were retained. [791 single-factor ablations](phase-k6-gate-results.md#791-single-factor-ablations)

The ledger contains the startup checks, development runs, and the single authorized smoke attempt. Phase K.6 stops here for human review. [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)
