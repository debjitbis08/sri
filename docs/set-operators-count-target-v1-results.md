# Set operator count-preserving mapping target v1: results

Run 2026-11-09 under the [frozen contract](set-operators-count-target-v1.md) (SHA-256 prefix `657248bbcd41be16`),
revision `c7cfe6e`.

- The working tree was clean apart from another session's untracked files, which this runner does not import.
- All 4 new fits and 8 reads completed in 384 s, within the 30-minute cap. The reused checkpoints' hashes match.
- Before the main run, a unit check confirmed the count loss: a sibling pair's mapping target is 2 × the parent's
  code, while the membership targets, and the loss on inputs with no merge, equal the original's.

Reports: `reports/set-operators-count-target-v1{.json.gz,-summary.json,-runtime.json}`. The norm read below is
post hoc and descriptive.

## What happened

**Outcome: another limitation. The count target removes the upward shrinkage, but `child/child` reaches only 0.32
against the 0.80 bar. No cost flag. The gate passes in 1 of 4 seeds on the original decoder, and in 2 of 4 (seed
mean passes) with calibrated per-relation thresholds.**

- **Shrinkage removed,** measured directly as the median scale (output projected on the target code, over the
  code's squared norm), with interquartile ranges:

  | Chain | `orig` | `count` |
  |---|---|---|
  | one upward hop (`child`) | 0.81 (0.79–0.83) | **0.97** (0.96–0.98) |
  | two upward hops (`child/child`) | 0.65 (0.63–0.68) | **0.93** (0.91–0.95) |

  - The `orig` two-hop value confirms the compounding (0.81² ≈ 0.66).
  - The direction improves too: cosine with the target code 0.96 → 0.98 after one hop, 0.93 → 0.96 after two.
  - The fan-out hops are unchanged: `parent` 1.36 → 1.39 and `parent/parent` 1.45 → 1.47.
- **Two-hop accuracy improves, but `child/child` does not reach the bar.**
  - `child/child` F1 is 0.01 → 0.32.
  - The other held-out 2-hop types are repaired: `child/likes` 0.76 → 0.97, `near/near` 0.79 → 1.00,
    `child/parent` 0.90 → 1.00.
  - Held-out 2-hop F1 is 0.823 → **0.906**, which passes.
- **Why `child/child` lags (post hoc, descriptive): the codes got weaker against the same bias.**

  | | `orig` | `count` |
  |---|---|---|
  | −β | 8.28 | 8.37 |
  | Parents: median squared code norm | 9.33 | 8.79 |
  | Parents: share of own codes below −β | 21% | 35% |
  | Grandparents: median squared code norm | 9.02 | 8.43 |
  | Grandparents: share with 0.93 × norm below −β | 47% | 69% |

  With the scale near 1, the decision depends on the target's own code strength against a fixed bias. For most
  grandparents that falls short. **[hypothesis]**: why the norms fall under count targets is not measured.
- **The gate on the original decoder** is fail on the seed mean with 1 of 4 seeds passing (seed 453). Single-hop
  set F1 is 0.949, against 0.95, and edge F1 is 0.927. Seed 452 fails only edge F1. One-step upward F1 at
  singletons rose 0.14 → 0.50, and everything else is at 0.95 or above. All seeds were still improving, as under
  `orig`.
- **With calibrated per-relation thresholds,** using threshold calibration v1's procedure (`child` −1.5 in three
  seeds, −0.5 in one; others 0 to −1.0), the gate passes on the seed mean, in 2 of 4 seeds. `child/child` reaches
  0.78. The calibrated `orig` decoder, from that experiment, passed 1 of 4 seeds with held-out 2-hop at 0.875.
- **No cost flag.** Every empty-rejection check stays at 0.985 or above, and sibling pairs decode exactly in 0.98
  (0.996 before). Single-hop F1 at 9–16 members falls by at most 0.03 on any relation. `parent`, `owns` and
  `made-in` stay at 1.00. Set chains of 9–16 members on length-3 novel types fall from 0.96 to 0.90; that read is
  not in the cost rule and is reported here.

Under the decision rule: removing the merge contradiction removes the shrinkage, and repairs most two-hop chains,
but a further limitation remains. That limitation is consistent with code strength against a fixed decision bias,
which now falls more often below it.

## Gate at copies8, d = 256 (original decoder; seed means)

| Check (threshold) | `orig` | `count` | `count`, calibrated |
|---|---|---|---|
| Single-hop set F1 (0.95) | **0.923** | **0.949** | 0.987 |
| Edge F1 (0.95) | **0.883** | **0.927** | 0.988 |
| Held-out 2-hop F1 (0.90) | **0.823** | 0.906 | 0.973 |
| L3 novel / trained-adjacent F1 (0.80) | 0.84 / 0.92 | 0.94 / 0.91 | |
| L4 novel / trained-adjacent F1 (0.80) | 0.81 / 0.82 | 0.94 / 0.83 | – / 0.85 |
| Set chains 2–8 F1 (0.90) | 0.937 | 0.973 | |
| Empty-rejection checks (0.95) | 1.00 | 0.985–1.00 | |
| **Gate: seed mean; passing seeds** | fail; 0 | fail; 1 | **pass; 2** |

Blank cells were not extracted for the calibrated decoder; its full values are in the summary report.

## Single-hop F1 by relation and set size (sizes 1 / 2–8 / 9–16)

| Relation | `orig` | `count` |
|---|---|---|
| `child` (up) | **0.14** / 0.90 / 0.91 | **0.50** / 0.96 / 0.94 |
| `parent` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `owns` | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |
| `made-in` | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 0.99 |
| `step` | 0.98 / 0.96 / 0.99 | 0.95 / 0.93 / 0.99 |
| `flip` | 1.00 / 0.98 / 0.99 | 1.00 / 0.95 / 0.98 |
| `near` | 0.97 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 |
| `likes` | 0.94 / 1.00 / 0.98 | 0.98 / 1.00 / 0.98 |

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| One-hop upward scale near 1; two-hop near 1 | Held: 0.97 and 0.93 |
| `child/child` F1 rises well above 0.27 | Not met: 0.32 |
| Gate open; crosstalk may cost large sets and merges | Gate passes 1/4 (original decoder) and 2/4 (calibrated); no cost flag; set chains 9–16 on L3 novel fall 0.96 → 0.90 |

## Computation

Measured; nondeterministic.

- **Wall time:** 384 s on single-threaded workers.
  - The 4 fits ran in parallel in 353 s: 310–353 s each, at 18.4–21.3 ms per update including gate probes, the same
    as scaling v1's 18–20 ms.
  - The 8 reads, including calibration of the 4 `count` checkpoints, took 30 s.
- **Peak memory:** largest peak RSS 574 MiB.
- **Cost of the change:** none per update. The count target replaces a boolean OR with an integer sum.
- **Tuning:** only the contracted calibration.

## Limits

- One fixture and one d, with all fits still improving at 16,000 updates.
- The norm explanation for `child/child` is post hoc. The causal role of the fixed bias is not tested.
- Counts are bounded here (path multiplicity ≤ 2 at length 2). Graphs with many converging paths would test
  accumulation harder.

## Next step

The user's decision. The reads point to the decision rule. A fixed bias against code norms that vary with scale and
recipe now limits upward chains that the count target otherwise repaired. Per-relation calibration on top of
`count` passes the seed mean, in 2 of 4 seeds.
