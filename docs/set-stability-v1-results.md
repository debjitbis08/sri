# Set stability v1: results

Ran 2026-11-24 under the [frozen contract](set-stability-v1.md) (contract and runner at ed06011; clean tree). Seeds
516–519, 8 fits. Reports: `reports/set-stability-v1.json`, `-summary.json`, `-runtime.json`.

**Outcome: neither repair stabilizes latent chains. Rollout training and the learned cleanup each extend correct
chains by about one to two hops, then fail by depth 8.** Every `stabilizes`, `matches decode` and `generalizes`
reading fails in both arms. Discrete projection (`nearest`, `decode`) holds. Rollout training makes it exact: `mlp`
rollout predictor with `decode` gives F1 1.00 at depth 8, on held-out pairs too.

My prediction for `cleanup` was wrong (expected `stabilizes` for `mlp`). The prediction for `rollout` held: depth 2
fixed, drift beyond 4.

## F1 by depth (seed means; `seen` chains; `unseen` within ±0.12 everywhere, the same pattern)

| Level 1 | Predictor | Stabilizer | d1 | d2 | d4 | d8 |
|---|---|---|---|---|---|---|
| `mlp` | `base` | `none` | 0.99 | 0.42 | 0.03 | 0.04 |
| | | `cleanup` | 0.99 | 0.77 | 0.04 | 0.04 |
| | | `nearest` | 0.99 | 0.99 | 0.99 | **0.99** |
| | | `decode` | 0.99 | 0.97 | 0.92 | 0.87 |
| | `rollout` | `none` | 1.00 | **1.00** | 0.66 | 0.03 |
| | | `cleanup` | 1.00 | 1.00 | 0.58 | 0.03 |
| | | `nearest` | 1.00 | 1.00 | 1.00 | **1.00** |
| | | `decode` | 1.00 | 1.00 | 1.00 | **1.00** |
| `lin` | `base` | `none` | 0.88 | 0.70 | 0.16 | 0.00 |
| | | `cleanup` | 0.88 | 0.77 | 0.34 | 0.01 |
| | | `nearest` | 0.88 | 0.84 | 0.75 | 0.59 |
| | | `decode` | 0.88 | 0.81 | 0.68 | 0.46 |
| | `rollout` | `none` | 0.91 | 0.68 | 0.13 | 0.00 |
| | | `nearest` | 0.91 | 0.89 | 0.83 | 0.71 |
| | | `decode` | 0.91 | 0.84 | 0.70 | 0.44 |

`rollout costs single hops`: no; it improves them (`mlp` hop-1 relative distance 0.15 → 0.08; `lin` maps F1
0.89 → 0.91).

## Error geometry

**Measured (seed means; `mlp`, seen chains).**

| | relative distance d1 / d2 / d4 / d8 | positive margin d2 / d4 / d8 | median amplification d2 / d4 / d8 |
|---|---|---|---|
| `base`, `none` | 0.15 / 1.00 / 5.4 / 369 | 0.45 / 0.02 / 0.02 | 6.5 / 2.1 / 2.9 |
| `base`, `cleanup` | 0.15 / 0.60 / 4.3 / 331 | 0.85 / 0.03 / 0.02 | 6.0 / 2.2 / 2.9 |
| `rollout`, `none` | 0.08 / 0.12 / 0.61 / 3.6 | 1.00 / 0.72 / 0.03 | 1.25 / 2.1 / 1.3 |
| `base`, `nearest` | 0.15 / 0.15 / 0.15 / 0.16 | 1.00 / 0.99 / 0.99 | (input error 0 on correct rows) |

**What the measures show.**

1. **The `mlp` predictor amplifies the errors it actually receives.** Amplification is 6.5 at hop 2, and above 1 at
   every later hop. Errors grow without bound (relative distance 369 at depth 8). The first prediction's error
   (0.15) is well inside the margin (0.59, positive in 100% of rows), so a single hop is safe. The second hop
   multiplies that error, so it is not.
2. **Rollout training lowers amplification where it was trained, and not beyond.** At hop 2 amplification is 1.25
   and every row has a positive margin. From hop 3 on, inputs carry errors of a kind training never produced, and
   amplification is about 2 again. It trades nothing at single hops.
3. **The learned cleanup is too weak to make the loop contract.** On its own training set it removes about a third of
   the error (`mlp` 0.39 → 0.25 mean distance; `lin` about half). With amplification near 6, a stage would have to
   remove more than 83% of the error. The cleanup helps hop 2 (0.42 → 0.77) and loses by hop 4. **[hypothesis]** A
   smooth map trained by squared error on a few hundred errors learns an averaged correction, not a snap to the
   nearest valid point. A snap is nearly discontinuous between basins.
4. **Projection works because the margin is large.** Hop errors (0.08–0.15) are a fraction of the margin (0.6), so
   `nearest` is exact at every depth for `mlp`. It removes error entirely whenever the margin is positive, so
   amplification never acts.
5. **`lin` contracts but leaks.** Its amplification is below 1 (0.88–0.97), yet each hop adds its own large error
   (relative distance 0.47 at hop 1, maps F1 about 0.9), so chains decay by accumulation, not amplification.
   `nearest` keeps 0.59–0.71 at depth 8, bounded by per-hop accuracy.

## Reading for the program

**[read]** Staying in latent space across many steps needs either an amplification below 1 at the errors that arise,
or a stage that returns to valid embeddings with a strong basin. Neither repair here delivers either beyond the
depth it was trained on. The discrete projections do: they are exact whenever the margin is positive, and rollout
training raises the margin, so the best combination here is rollout training plus a snap (1.00 at depth 8, held-out
pairs included).

**[hypothesis] Next candidates, in the user's terms.**
- A neural snap with basins: attention over the stored singleton embeddings (a modern Hopfield / cleanup-memory
  readout, softmax with a learned temperature). It is the differentiable form of `nearest` and stays in latent
  space. On set-valued answers it would need set-level attractors.
- A cleanup trained on its own iterates (errors after cleanup and a further hop), so its training errors match use
  at every depth. Or rollout training to depth 3 with a cleanup in the loop.
- The amplification measure gives a direct target. A cleanup or predictor is good enough when the measured product
  of amplification and residual error fraction is below 1 at the errors that occur.

**Limits.** Permutation fixture only (single answers, where `nearest` applies). λ for rollout untuned. One cleanup
architecture and training size. Two-step rollouts only.

## Computation

401 s wall with 6 workers; 2,247 worker CPU seconds. Per predictor: `base` level 1 with probe 192, cleanup 241, reads
10; `rollout` level 1 with probe 1,585 (rollout training costs about 8× the one-step update here: 108 pairs × 48
sources of two-step rollouts per update), cleanup 209, reads 10. Largest worker peak RSS 344 MiB. Per hop at use:
`cleanup` one MLP call; `nearest` O(n d); `decode` a probe call and re-embedding.
