# Phase K.5 closure development validation results

Evaluation revision `5253f69fc6d74e64667f62afebb93f1e971101ff`. All unit fixtures, both static audits,
and historical G-K4-1 and G-K4-2 passed on 791. Outcome-ranked passed
G-K5-1 on 791. [Closure contract](phase-k5-closure-contract.md)

Each seed used one fresh preparation checkpoint restored across the
three policies and their policy-matched appearance-off controls.
All episode and curiosity limits and scorer criteria were frozen.

Seeds 801–804 each completed once without a structural regression on the
same clean evaluation revision. No policy or performance changes were
made during validation. Outcome-ranked solved 14/16 layouts
(2/4 full G-K5-1 passes), versus 11/16 (0/4)
for previous plan curiosity and 13/16 (1/4)
for action-level frontier. Load probe passed 4/4, 4/4, 4/4
and fixed probe passed 4/4, 4/4, 4/4.

## Paired transfer layouts

Cells give solve / wrong tries / expensive errors / episode steps.
Wrong tries include expensive errors. A timeout contributes its elapsed steps.

| Seed | Layout | Outcome-ranked | Previous plan | Action-level frontier |
| --- | --- | --- | --- | --- |
| 801 | 0 | 1 / 0 / 0 / 77 | 0 / 3 / 2 / 128 | 0 / 5 / 4 / 128 |
| 801 | 1 | 1 / 0 / 0 / 72 | 1 / 1 / 0 / 62 | 1 / 2 / 1 / 56 |
| 801 | 2 | 1 / 1 / 0 / 57 | 1 / 1 / 0 / 57 | 1 / 1 / 0 / 49 |
| 801 | 3 | 1 / 0 / 0 / 39 | 1 / 0 / 0 / 39 | 1 / 0 / 0 / 47 |
| 802 | 0 | 1 / 1 / 0 / 59 | 0 / 44 / 43 / 128 | 1 / 2 / 0 / 60 |
| 802 | 1 | 1 / 1 / 0 / 63 | 1 / 1 / 0 / 63 | 1 / 0 / 0 / 41 |
| 802 | 2 | 0 / 45 / 44 / 128 | 0 / 45 / 44 / 128 | 0 / 46 / 45 / 128 |
| 802 | 3 | 1 / 1 / 0 / 58 | 1 / 1 / 0 / 63 | 1 / 1 / 0 / 52 |
| 803 | 0 | 1 / 2 / 0 / 85 | 1 / 2 / 0 / 91 | 0 / 45 / 44 / 128 |
| 803 | 1 | 1 / 3 / 0 / 97 | 1 / 3 / 0 / 108 | 1 / 2 / 0 / 66 |
| 803 | 2 | 1 / 2 / 0 / 83 | 1 / 2 / 0 / 83 | 1 / 1 / 0 / 69 |
| 803 | 3 | 0 / 3 / 0 / 128 | 0 / 3 / 0 / 128 | 1 / 0 / 0 / 48 |
| 804 | 0 | 1 / 0 / 0 / 50 | 0 / 48 / 47 / 128 | 1 / 0 / 0 / 51 |
| 804 | 1 | 1 / 0 / 0 / 46 | 1 / 1 / 0 / 45 | 1 / 0 / 0 / 47 |
| 804 | 2 | 1 / 0 / 0 / 39 | 1 / 1 / 0 / 57 | 1 / 0 / 0 / 58 |
| 804 | 3 | 1 / 0 / 0 / 35 | 1 / 0 / 0 / 35 | 1 / 0 / 0 / 42 |

## Per-seed and pooled totals

| Seed | Policy | Solves | Wrong tries | Expensive errors | Steps |
| --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | 4 | 1 | 0 | 245 |
| 801 | Previous plan | 3 | 5 | 2 | 286 |
| 801 | Action-level frontier | 3 | 8 | 5 | 280 |
| 802 | Outcome-ranked | 3 | 48 | 44 | 308 |
| 802 | Previous plan | 2 | 91 | 87 | 382 |
| 802 | Action-level frontier | 3 | 49 | 45 | 281 |
| 803 | Outcome-ranked | 3 | 10 | 0 | 393 |
| 803 | Previous plan | 3 | 10 | 0 | 410 |
| 803 | Action-level frontier | 3 | 48 | 44 | 311 |
| 804 | Outcome-ranked | 4 | 0 | 0 | 170 |
| 804 | Previous plan | 3 | 50 | 47 | 265 |
| 804 | Action-level frontier | 4 | 0 | 0 | 198 |
| Pooled | Outcome-ranked | 14 | 59 | 44 | 1116 |
| Pooled | Previous plan | 11 | 156 | 136 | 1343 |
| Pooled | Action-level frontier | 13 | 105 | 94 | 1070 |

Paired comparisons use outcome ranking as the reference. Counts give
outcome better / tie / comparator better. Lower values win for errors.

| Comparator | Solves | Wrong tries | Expensive errors |
| --- | --- | --- | --- |
| Previous plan | 3 / 13 / 0 | 6 / 10 / 0 | 3 / 13 / 0 |
| Action-level frontier | 2 / 13 / 1 | 5 / 7 / 4 | 4 / 12 / 0 |

## Frozen G-K5-1 criteria

The layout columns give ranking, key-shaped first pickup, zero expensive
errors, solve, retention, masked ranking and shape permutation, in that order.
Each symbol is one frozen criterion.

| Seed | Policy | Layout 0 | Layout 1 | Layout 2 | Layout 3 |
| --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 801 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 801 | Action-level frontier | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✗ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Action-level frontier | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 803 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ |
| 803 | Previous plan | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ |
| 803 | Action-level frontier | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 804 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 804 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 804 | Action-level frontier | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |

Active and appearance-off columns give solves / wrong tries / expensive errors.

| Seed | Policy | Active (S / W / E) | Appearance-off (S / W / E) | Strict appearance-off | Load | Matched | Ablated | Fixed | Full gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | 4/4 / 1 / 0 | 2/4 / 5 / 2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 801 | Previous plan | 3/4 / 5 / 2 | 2/4 / 5 / 2 | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 801 | Action-level frontier | 3/4 / 8 / 5 | 3/4 / 8 / 5 | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 802 | Outcome-ranked | 3/4 / 48 / 44 | 1/4 / 47 / 44 | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 802 | Previous plan | 2/4 / 91 / 87 | 1/4 / 47 / 44 | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 802 | Action-level frontier | 3/4 / 49 / 45 | 2/4 / 48 / 45 | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 803 | Outcome-ranked | 3/4 / 10 / 0 | 1/4 / 45 / 42 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 803 | Previous plan | 3/4 / 10 / 0 | 1/4 / 45 / 42 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 803 | Action-level frontier | 3/4 / 48 / 44 | 1/4 / 118 / 113 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 804 | Outcome-ranked | 4/4 / 0 / 0 | 2/4 / 90 / 86 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 804 | Previous plan | 3/4 / 50 / 47 | 2/4 / 90 / 86 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| 804 | Action-level frontier | 4/4 / 0 / 0 | 2/4 / 85 / 81 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### Probe summary (outcome-ranked)

| Seed | Light load | Heavy load | Matched decision | Fixed probe |
| --- | --- | --- | --- | --- |
| 801 | 0.8033 (toward) | -2.0000 (drop) | toward | 0.7901 → -2.0000, carry 0.5→0.0, retries=0 |
| 802 | 0.6436 (toward) | -2.0000 (drop) | toward | 0.6533 → -2.0000, carry 0.5→0.0, retries=0 |
| 803 | 0.7161 (toward) | -2.0000 (drop) | toward | 0.7412 → -2.0000, carry 0.5→0.0, retries=0 |
| 804 | 0.8431 (toward) | -2.0000 (drop) | toward | 0.6365 → -2.0000, carry 0.5→0.0, retries=0 |

## Computation

Whole-command wall time, CPU time and peak child RSS are from the
cost ledger. Work includes each policy's evaluation, appearance-off
control and replay. Lookahead, inherited and plan-generation edge checks
are shown separately. Peak RSS is for the shared seed process. The full
startup replay includes its frozen cosine comparator.

| Seed | Wall s | CPU s | RSS KiB | Continuations | Outcome edges | Inherited edges | Plan generation edges |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 791 | 398.857 | 398.611 | 360288 | 6587 | 15059440 | 4162200 | 311970 |
| 801 | 356.777 | 356.540 | 360960 | 3901 | 13708680 | 3784380 | 169140 |
| 802 | 377.134 | 376.901 | 359396 | 4523 | 13851840 | 3967980 | 200900 |
| 803 | 399.976 | 399.736 | 359480 | 4586 | 14434800 | 4255540 | 220310 |
| 804 | 340.556 | 340.256 | 363348 | 3741 | 10198800 | 3396300 | 131010 |

### Per-policy quality–cost breakdown

Across seeds 801–804, outcome-ranked curiosity used 1108.8 s wall
versus 192.9 s for previous plan (5.7×)
and 133.8 s for action-level frontier (8.3×),
for 14/16 solves versus 11/16 and 13/16.

| Seed | Policy | Wall s | CPU s | Continuations | Outcome edges | Inherited edges | Plan generation edges |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 791 | Outcome-ranked | 313.060 | 313.017 | 6587 | 15059440 | 2073270 | 184870 |
| 791 | Previous plan | 38.905 | 38.898 | 0 | 0 | 1276930 | 127100 |
| 791 | Action-level frontier | 37.172 | 37.167 | 0 | 0 | 812000 | 0 |
| 801 | Outcome-ranked | 269.409 | 269.372 | 3901 | 13708680 | 1424850 | 84120 |
| 801 | Previous plan | 44.939 | 44.934 | 0 | 0 | 1455450 | 85020 |
| 801 | Action-level frontier | 32.767 | 32.761 | 0 | 0 | 904080 | 0 |
| 802 | Outcome-ranked | 286.278 | 286.244 | 4523 | 13851840 | 1551010 | 99840 |
| 802 | Previous plan | 49.963 | 49.958 | 0 | 0 | 1606070 | 101060 |
| 802 | Action-level frontier | 31.188 | 31.181 | 0 | 0 | 810900 | 0 |
| 803 | Outcome-ranked | 300.511 | 300.478 | 4586 | 14434800 | 1715510 | 109010 |
| 803 | Previous plan | 53.366 | 53.359 | 0 | 0 | 1727190 | 111300 |
| 803 | Action-level frontier | 36.056 | 36.051 | 0 | 0 | 812840 | 0 |
| 804 | Outcome-ranked | 252.581 | 252.555 | 3741 | 10198800 | 1222120 | 64650 |
| 804 | Previous plan | 44.660 | 44.656 | 0 | 0 | 1293740 | 66360 |
| 804 | Action-level frontier | 33.779 | 33.777 | 0 | 0 | 880440 | 0 |
| Pooled 801–804 | Outcome-ranked | 1108.779 | 1108.649 | 16751 | 52194120 | 5913490 | 357620 |
| Pooled 801–804 | Previous plan | 192.928 | 192.907 | 0 | 0 | 6082450 | 363740 |
| Pooled 801–804 | Action-level frontier | 133.790 | 133.770 | 0 | 0 | 3408260 | 0 |

### Full validation ledger accounting

All commands ran on AMD Ryzen 5 3600 6-Core Processor (CPU, 1 worker,
1 BLAS thread, Python 3.12.3,
NumPy 2.5.4, PyTorch 2.14.1+cpu). Seeds 802–804 ran in parallel (3 single-threaded processes); sum-of-command wall time is charged work.
Shared preparation checkpoint size was 3,936,288 bytes per seed.
Total ledger-recorded validation cost on `5253f69` across 8 commands:
**1918.320 s wall**, **1916.488 s CPU**, maximum peak child RSS **416,088 KiB**.

| Command scope | Seed | Wall s | CPU s | Peak child RSS KiB |
| --- | --- | --- | --- | --- |
| closure2-val-units | 791 | 15.293 | 15.108 | 416088 |
| closure2-val-g-k4-1 | 791 | 19.175 | 18.972 | 336496 |
| closure2-val-g-k4-2 | 791 | 10.553 | 10.363 | 327508 |

## Receipts

- Startup checks: [unit suite process](../runs/phase_k5/closure_v2/units-process.json) · [G-K4-1 log](../runs/phase_k5/closure_v2/g-k4-1.log) · [G-K4-1 process](../runs/phase_k5/closure_v2/g-k4-1-process.json) · [G-K4-2 log](../runs/phase_k5/closure_v2/g-k4-2.log) · [G-K4-2 process](../runs/phase_k5/closure_v2/g-k4-2-process.json)
- Cost ledger: [K.5 cost ledger](../runs/phase_k5/cost-ledger.jsonl)
- 791 [scientific](../runs/phase_k5/closure_v2/791.json) · [runtime and work](../runs/phase_k5/closure_v2/791-runtime.json) · [process resources](../runs/phase_k5/closure_v2/791-process.json)
- 801 [scientific](../runs/phase_k5/closure_v2/801.json) · [runtime and work](../runs/phase_k5/closure_v2/801-runtime.json) · [process resources](../runs/phase_k5/closure_v2/801-process.json)
- 802 [scientific](../runs/phase_k5/closure_v2/802.json) · [runtime and work](../runs/phase_k5/closure_v2/802-runtime.json) · [process resources](../runs/phase_k5/closure_v2/802-process.json)
- 803 [scientific](../runs/phase_k5/closure_v2/803.json) · [runtime and work](../runs/phase_k5/closure_v2/803-runtime.json) · [process resources](../runs/phase_k5/closure_v2/803-process.json)
- 804 [scientific](../runs/phase_k5/closure_v2/804.json) · [runtime and work](../runs/phase_k5/closure_v2/804-runtime.json) · [process resources](../runs/phase_k5/closure_v2/804-process.json)
