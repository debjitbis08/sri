# Phase K.5 development validation results

Evaluation revision `fc60fde80de2da221c72a3c315fcf798ac333d0b`. The 106 unit fixtures, both static audits,
and historical G-K4-1 and G-K4-2 passed on 791. The outcome-ranked
791 receipt matched exactly and passed G-K5-1. Both historical baseline
action and evidence traces reproduced on all four layouts.
[Validation addendum](phase-k5-development-validation.md)

Each seed used one fresh preparation checkpoint restored across the
three policies and their policy-matched appearance-off controls.
All episode and curiosity limits and scorer criteria were frozen.

Seeds 801–804 each completed once without a structural regression on the
same clean evaluation revision. No policy or performance changes were
made during validation. The outcome-ranked policy solved 12/16 layouts,
versus 9/16 for previous plan curiosity and 11/16 for action-level
frontier. Every policy missed the frozen load criterion on all four
development seeds. Neither the pooled solve count nor the pooled error
count changes the per-seed gate verdict.

## Paired transfer layouts

Cells give solve / wrong tries / expensive errors / episode steps.
Wrong tries include expensive errors. A timeout contributes its elapsed steps.

| Seed | Layout | Outcome-ranked | Previous plan | Action-level frontier |
| --- | --- | --- | --- | --- |
| 801 | 0 | 1 / 0 / 0 / 77 | 0 / 3 / 2 / 128 | 0 / 5 / 4 / 128 |
| 801 | 1 | 1 / 0 / 0 / 72 | 1 / 1 / 0 / 62 | 1 / 1 / 0 / 57 |
| 801 | 2 | 1 / 1 / 0 / 57 | 1 / 1 / 0 / 57 | 1 / 1 / 0 / 49 |
| 801 | 3 | 1 / 0 / 0 / 39 | 1 / 0 / 0 / 39 | 1 / 0 / 0 / 47 |
| 802 | 0 | 1 / 1 / 0 / 59 | 0 / 44 / 43 / 128 | 1 / 2 / 0 / 60 |
| 802 | 1 | 1 / 1 / 0 / 63 | 1 / 1 / 0 / 63 | 1 / 0 / 0 / 41 |
| 802 | 2 | 0 / 45 / 44 / 128 | 0 / 45 / 44 / 128 | 0 / 46 / 45 / 128 |
| 802 | 3 | 1 / 1 / 0 / 58 | 1 / 1 / 0 / 63 | 1 / 1 / 0 / 52 |
| 803 | 0 | 0 / 5 / 0 / 128 | 0 / 4 / 0 / 128 | 0 / 46 / 45 / 128 |
| 803 | 1 | 1 / 3 / 0 / 97 | 1 / 3 / 0 / 108 | 1 / 2 / 0 / 66 |
| 803 | 2 | 0 / 3 / 0 / 128 | 0 / 3 / 0 / 128 | 0 / 21 / 18 / 128 |
| 803 | 3 | 0 / 3 / 0 / 128 | 0 / 3 / 0 / 128 | 0 / 3 / 0 / 128 |
| 804 | 0 | 1 / 0 / 0 / 50 | 0 / 48 / 47 / 128 | 1 / 0 / 0 / 51 |
| 804 | 1 | 1 / 0 / 0 / 46 | 1 / 1 / 0 / 45 | 1 / 0 / 0 / 47 |
| 804 | 2 | 1 / 0 / 0 / 39 | 1 / 1 / 0 / 57 | 1 / 0 / 0 / 58 |
| 804 | 3 | 1 / 0 / 0 / 35 | 1 / 0 / 0 / 35 | 1 / 0 / 0 / 42 |

## Per-seed and pooled totals

| Seed | Policy | Solves | Wrong tries | Expensive errors | Steps |
| --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | 4 | 1 | 0 | 245 |
| 801 | Previous plan | 3 | 5 | 2 | 286 |
| 801 | Action-level frontier | 3 | 7 | 4 | 281 |
| 802 | Outcome-ranked | 3 | 48 | 44 | 308 |
| 802 | Previous plan | 2 | 91 | 87 | 382 |
| 802 | Action-level frontier | 3 | 49 | 45 | 281 |
| 803 | Outcome-ranked | 1 | 14 | 0 | 481 |
| 803 | Previous plan | 1 | 13 | 0 | 492 |
| 803 | Action-level frontier | 1 | 72 | 63 | 450 |
| 804 | Outcome-ranked | 4 | 0 | 0 | 170 |
| 804 | Previous plan | 3 | 50 | 47 | 265 |
| 804 | Action-level frontier | 4 | 0 | 0 | 198 |
| Pooled | Outcome-ranked | 12 | 63 | 44 | 1204 |
| Pooled | Previous plan | 9 | 159 | 136 | 1425 |
| Pooled | Action-level frontier | 11 | 128 | 112 | 1210 |

Paired comparisons use outcome ranking as the reference. Counts give
outcome better / tie / comparator better. Lower values win for errors.

| Comparator | Solves | Wrong tries | Expensive errors |
| --- | --- | --- | --- |
| Previous plan | 3 / 13 / 0 | 6 / 9 / 1 | 3 / 13 / 0 |
| Action-level frontier | 1 / 15 / 0 | 6 / 8 / 2 | 4 / 12 / 0 |

## Frozen G-K5-1 criteria

The layout columns give ranking, key-shaped first pickup, zero expensive
errors, solve, retention, masked ranking and shape permutation, in that order.
Each symbol is one frozen criterion.

| Seed | Policy | Layout 0 | Layout 1 | Layout 2 | Layout 3 |
| --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 801 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 801 | Action-level frontier | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 802 | Action-level frontier | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 803 | Outcome-ranked | ✓ ✓ ✓ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ |
| 803 | Previous plan | ✓ ✓ ✓ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ |
| 803 | Action-level frontier | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✗ ✓ ✓ ✓ |
| 804 | Outcome-ranked | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 804 | Previous plan | ✓ ✗ ✗ ✗ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |
| 804 | Action-level frontier | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ | ✓ ✓ ✓ ✓ ✓ ✓ ✓ |

Active and appearance-off columns give solves / wrong tries / expensive errors.

| Seed | Policy | Active (S / W / E) | Appearance-off (S / W / E) | Strict appearance-off | Load | Matched | Ablated | Fixed | Full gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 801 | Outcome-ranked | 4/4 / 1 / 0 | 2/4 / 5 / 2 | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| 801 | Previous plan | 3/4 / 5 / 2 | 2/4 / 5 / 2 | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| 801 | Action-level frontier | 3/4 / 7 / 4 | 3/4 / 7 / 4 | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| 802 | Outcome-ranked | 3/4 / 48 / 44 | 1/4 / 47 / 44 | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ |
| 802 | Previous plan | 2/4 / 91 / 87 | 1/4 / 47 / 44 | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ |
| 802 | Action-level frontier | 3/4 / 49 / 45 | 2/4 / 48 / 45 | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 803 | Outcome-ranked | 1/4 / 14 / 0 | 1/4 / 3 / 0 | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 803 | Previous plan | 1/4 / 13 / 0 | 1/4 / 3 / 0 | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 803 | Action-level frontier | 1/4 / 72 / 63 | 0/4 / 120 / 112 | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 804 | Outcome-ranked | 4/4 / 0 / 0 | 2/4 / 90 / 86 | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 804 | Previous plan | 3/4 / 50 / 47 | 2/4 / 90 / 86 | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 804 | Action-level frontier | 4/4 / 0 / 0 | 2/4 / 85 / 81 | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ |

### Probe failure-mode summary (outcome-ranked)

On all four development seeds, heavy load drove post-pickup visual fit to `-2.0`
(< light), but the post-pickup commitment was never `drop` (`other_move` on 801/804,
`toward` on 802/803). Light load only committed `toward` on 802 (`other_interaction`
on 801/804, `other_move` on 803), which also caused the matched-load arm to fail
on 801, 803 and 804. On seed 801's fixed probe, pickup failed with zero retries,
but post-view fit rose slightly under view noise while carriability remained `0.5`.

| Seed | Light load | Heavy load | Matched decision | Fixed probe |
| --- | --- | --- | --- | --- |
| 801 | 0.8033 (other_interaction) | -2.0000 (other_move) | other_interaction | 0.7901 → 0.8087, carry 0.5→0.5, retries=0 |
| 802 | 0.6436 (toward) | -2.0000 (toward) | toward | 0.6533 → 0.6376, carry 0.5→0.5, retries=0 |
| 803 | 0.7161 (other_move) | -2.0000 (toward) | other_move | 0.7412 → 0.7291, carry 0.5→0.5, retries=0 |
| 804 | 0.8431 (other_interaction) | -2.0000 (other_move) | other_interaction | 0.6365 → 0.6304, carry 0.5→0.5, retries=0 |

## Computation

Whole-command wall time, CPU time and peak child RSS are from the
cost ledger. Work includes each policy's evaluation, appearance-off
control and replay. Lookahead, inherited and plan-generation edge checks
are shown separately. Peak RSS is for the shared seed process. The full
startup replay includes its frozen cosine comparator.

| Seed | Wall s | CPU s | RSS KiB | Continuations | Outcome edges | Inherited edges | Plan generation edges |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 791 | 439.898 | 439.829 | 354856 | 7468 | 18706020 | 4165630 | 355790 |
| 801 | 356.069 | 356.027 | 357452 | 4231 | 15191610 | 3660160 | 190360 |
| 802 | 388.755 | 388.713 | 357796 | 4907 | 15335410 | 3909250 | 229300 |
| 803 | 436.045 | 435.993 | 356932 | 4901 | 15026170 | 4433570 | 240510 |
| 804 | 359.529 | 359.491 | 356924 | 4227 | 12123890 | 3319420 | 158030 |

### Per-policy quality–cost breakdown

Across seeds 801–804, outcome-ranked curiosity used 1155.5 s wall
versus 191.6 s for previous plan (6.0×)
and 156.1 s for action-level frontier (7.4×),
for 12/16 solves versus 9/16 and 11/16.

| Seed | Policy | Wall s | CPU s | Continuations | Outcome edges | Inherited edges | Plan generation edges |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 791 | Outcome-ranked | 355.841 | 355.791 | 7468 | 18706020 | 2077520 | 214080 |
| 791 | Previous plan | 38.342 | 38.330 | 0 | 0 | 1273940 | 141710 |
| 791 | Action-level frontier | 35.885 | 35.874 | 0 | 0 | 814170 | 0 |
| 801 | Outcome-ranked | 273.657 | 273.625 | 4231 | 15191610 | 1405390 | 94730 |
| 801 | Previous plan | 44.761 | 44.748 | 0 | 0 | 1435990 | 95630 |
| 801 | Action-level frontier | 28.527 | 28.523 | 0 | 0 | 818780 | 0 |
| 802 | Outcome-ranked | 301.475 | 301.436 | 4907 | 15335410 | 1534820 | 114040 |
| 802 | Previous plan | 49.384 | 49.379 | 0 | 0 | 1589880 | 115260 |
| 802 | Action-level frontier | 28.494 | 28.490 | 0 | 0 | 784550 | 0 |
| 803 | Outcome-ranked | 304.104 | 304.062 | 4901 | 15026170 | 1738240 | 118270 |
| 803 | Previous plan | 53.575 | 53.567 | 0 | 0 | 1745410 | 122240 |
| 803 | Action-level frontier | 68.458 | 68.450 | 0 | 0 | 949920 | 0 |
| 804 | Outcome-ranked | 276.284 | 276.247 | 4227 | 12123890 | 1222280 | 78160 |
| 804 | Previous plan | 43.876 | 43.871 | 0 | 0 | 1293900 | 79870 |
| 804 | Action-level frontier | 30.648 | 30.645 | 0 | 0 | 803240 | 0 |
| Pooled 801–804 | Outcome-ranked | 1155.520 | 1155.369 | 18266 | 57677080 | 5900730 | 405200 |
| Pooled 801–804 | Previous plan | 191.597 | 191.565 | 0 | 0 | 6065180 | 413000 |
| Pooled 801–804 | Action-level frontier | 156.127 | 156.107 | 0 | 0 | 3356490 | 0 |

### Full validation ledger accounting

All commands ran on AMD Ryzen 5 3600 6-Core Processor (CPU, 1 worker,
1 BLAS thread, Python 3.12.3,
NumPy 2.5.4, PyTorch 2.14.1+cpu).
Shared preparation checkpoint size was 3,936,288 bytes per seed.
Total ledger-recorded validation cost on `fc60fde` across 14 commands:
**2022.625 s wall**, **2022.360 s CPU**, maximum peak child RSS **417,440 KiB**.

| Command scope | Seed | Wall s | CPU s | Peak child RSS KiB |
| --- | --- | --- | --- | --- |
| validation-g-k4-2 | 791 | 10.757 | 10.750 | 326188 |
| validation-units | 791 | 12.698 | 12.693 | 417440 |
| validation-g-k4-1 | 791 | 18.671 | 18.662 | 333948 |
| receipt/report helpers (6 cmds) | — | 0.203 | 0.202 | 22384 |

## Receipts

- Startup checks: [unit suite process](../runs/phase_k5/validation/units-process.json) · [G-K4-1 log](../runs/phase_k5/validation/g-k4-1.log) · [G-K4-1 process](../runs/phase_k5/validation/g-k4-1-process.json) · [G-K4-2 log](../runs/phase_k5/validation/g-k4-2.log) · [G-K4-2 process](../runs/phase_k5/validation/g-k4-2-process.json)
- Cost ledger: [K.5 cost ledger](../runs/phase_k5/cost-ledger.jsonl)
- 791 [scientific](../runs/phase_k5/validation/791.json) · [runtime and work](../runs/phase_k5/validation/791-runtime.json) · [process resources](../runs/phase_k5/validation/791-process.json) · [work totals](../runs/phase_k5/validation/791-work-summary.json)
- 801 [scientific](../runs/phase_k5/validation/801.json) · [runtime and work](../runs/phase_k5/validation/801-runtime.json) · [process resources](../runs/phase_k5/validation/801-process.json) · [work totals](../runs/phase_k5/validation/801-work-summary.json)
- 802 [scientific](../runs/phase_k5/validation/802.json) · [runtime and work](../runs/phase_k5/validation/802-runtime.json) · [process resources](../runs/phase_k5/validation/802-process.json) · [work totals](../runs/phase_k5/validation/802-work-summary.json)
- 803 [scientific](../runs/phase_k5/validation/803.json) · [runtime and work](../runs/phase_k5/validation/803-runtime.json) · [process resources](../runs/phase_k5/validation/803-process.json) · [work totals](../runs/phase_k5/validation/803-work-summary.json)
- 804 [scientific](../runs/phase_k5/validation/804.json) · [runtime and work](../runs/phase_k5/validation/804-runtime.json) · [process resources](../runs/phase_k5/validation/804-process.json) · [work totals](../runs/phase_k5/validation/804-work-summary.json)
