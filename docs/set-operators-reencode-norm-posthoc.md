# Re-encoding with the norm-relative decoder (post hoc)

2026-11-09. A read-only follow-up to the [re-encoding note](set-operators-reencode-posthoc.md). Its external review
asked for this check before choosing the baseline a learned processor must beat. No contract and no training.

**Setup.**
- The same 20 checkpoints and readouts as the re-encoding note: `latent`, `reencode`, and `forced`, the
  true-intermediate reference.
- Each readout runs under two decoders, both calibrated per relation by the
  [norm-relative decoder](set-operators-norm-decoder-wide-v1-results.md)'s procedure (calibration v1 stream, single
  steps only, never the evaluated answers):

  | Decoder | Rule | Grid |
  |---|---|---|
  | `bias` | v·x_b + β > τ_r | −4 to 1 |
  | `normwide` | v·x_b / ‖x_b‖² > τ_r | 0.30 to 1.50 |

- `reencode` decodes every intermediate set with the same decoder.
- No calibrated threshold landed on a grid edge.

## Findings

Means over 4 seeds; each cell is latent / reencode / forced.

| Nonempty F1 | bias, copies8 256 std | norm, copies8 256 std | bias, copies8 256 count | norm, copies8 256 count | bias, copies8 384 | norm, copies8 384 |
|---|---|---|---|---|---|---|
| singleton L2 | 0.88 / 0.95 / 0.97 | 0.86 / **0.99** / 0.99 | 0.96 / 0.97 / 0.98 | 0.96 / **0.995** / 1.00 | 0.96 / 1.00 / 1.00 | 0.96 / 1.00 / 1.00 |
| singleton L4 | 0.85 / 0.97 / 0.99 | 0.84 / **0.98** / 0.99 | 0.94 / 0.97 / 0.99 | 0.91 / **0.99** / 1.00 | 0.96 / 1.00 / 1.00 | 0.98 / 0.99 / 0.99 |
| `child/child` | 0.27 / 0.71 / 0.74 | 0.01 / **0.94** / 0.97 | 0.78 / 0.82 / 0.82 | 0.85 / **0.99** / 0.99 | 0.61 / 0.99 / 0.99 | 0.59 / 1.00 / 1.00 |
| `child/child/child` | 0.02 / 0.45 / 0.52 | 0.00 / **0.88** / 0.93 | 0.38 / 0.53 / 0.54 | 0.55 / **0.97** / 0.98 | 0.11 / 0.98 / 0.98 | 0.05 / 1.00 / 1.00 |
| sets 9–16, single hop | 0.97 | 0.93 | 0.98 | 0.97 | 0.99 | 0.97 |
| sets 9–16, held-out 2-hop | 0.97 / 0.95 / 0.99 | 0.94 / 0.94 / 0.98 | 0.96 / 0.97 / 0.99 | 0.91 / 0.96 / 0.98 | 0.99 / 1.00 / 1.00 | 0.99 / 0.99 / 1.00 |
| sets 9–16, L3 | 0.93 / 0.93 / 0.98 | 0.88 / 0.91 / 0.96 | 0.88 / **0.96** / 0.98 | 0.81 / 0.93 / 0.97 | 0.98 / 0.99 / 0.99 | 0.96 / 0.97 / 0.98 |

**1. With the norm-relative decoder, re-encoding repairs upward chains almost completely at d = 256.**
- With count targets, `child/child/child` reaches 0.97 (bias decoder: 0.53).
- With the standard loss, it reaches 0.88 (bias: 0.45).
- Re-encoding with the norm decoder lands within 0.01–0.05 of the true-intermediate reference on chains from
  singletons.

The bias decoder's upward failures at d = 256 were mostly a property of the threshold rule, not of what the hops
carry.

**2. The norm decoder costs precision on large sets, with or without re-encoding.**
- Single hops from 9–16 sets drop by 0.01–0.04.
- 9–16 L3 set chains after re-encoding fall to 0.93 with count targets, against 0.96 under bias.
- grown8 (in the report) loses more under re-encoding: singleton chains 0.015–0.04 lower, and empty rejection on
  9–16 set chains 0.05–0.16 lower.

This repeats the cost found in the wide-grid norm-decoder study.

**3. Choosing the baseline decoder for the processor study.** The rule, fixed before the processor contract: take
the decoder with the higher mean re-encoded F1 over the seven chain families (singleton L2–L4, and held-out 2-hop and
L3 chains from 2–8 and 9–16 sets).

| Condition | Bias | Norm | Chosen |
|---|---|---|---|
| copies8 d256, count targets | 0.966 | 0.974 | norm |
| copies8 d256, standard loss | 0.957 | 0.962 | norm |
| copies8 d384, standard loss | 0.997 | 0.992 | bias |

Empty rejection averages at least 0.995 in each case. The d256 margins are small, and the trade-off between
singletons and large sets remains.

## Computation and artifacts

- Runner: `experiments/set_reencode_norm_posthoc.py`.
- Output: `reports/set-operators-reencode-norm-posthoc.json`, with timing in `-runtime.json`.
- Cost: 177.9 s wall time and 177.8 s CPU on one thread, peak RSS 0.46 GB.
  - Reads: 162.6 s.
  - Calibration, two decoders × 20 checkpoints: 13.4 s, about 5,560 queries per checkpoint and decoder.
- No fits.

Per-hop costs are as in the re-encoding note. The norm decoder adds n divisions per decode.
