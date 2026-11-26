# Memory interface v6 pilot 6: aligned scoring and tempered weights (plan)

2026-11-26. The user approved the two fixes proposed after [pilot 5](memory-interface-v6-pilot5.md) ("yes go ahead").
The fixes and constants are mine, chosen after seeing pilot 5 fail on this same seed, so a pass here needs fresh
seeds to count. Probe seed 520, heads only, v5's world; `experiments/memory_interface_v6_pilot6.py`. It reuses pilot
5's runner: `ETA` and `ROW_NLL` were made module settings there, with defaults that keep pilot 5's behaviour.

## Changes from pilot 5

1. **Scoring aligned with the read.** An arriving row is scored by an answer likelihood: for each answer j,
   −log[exp(l_j) / (exp(l_j) + Σ over non-answers of exp(l_c))], averaged over the row's answers. For a map this is
   the softmax probability of its one answer among the n candidates. It measures whether the answers rank above
   every non-answer, not calibration over all candidates; the thresholded read is not scored directly.
2. **Tempered weights.** w ← w · exp(−η · nll) with η = 0.1 (pilot 5: 1), then Fixed Share with α = 0.01 as before.
   A learning rate below 1 is the standard guard when the likelihood is misspecified (generalised or "safe" Bayes,
   Grünwald 2012) **[familiar]**. With per-row losses of a few nats, switching views now takes the evidence of many
   rows, not one.

Everything else is as pilot 5: three views (`lin`, `nl`, `quad`) with their own heads, told rows streamed over the
first half, and the mixture read with the weights at the end of the stream.

## Fits (2)

`mix` at f0.05 and f0.8. The references are pilot 5's per-view reads and noise repeats, and pilot 3's `closed-all`.

## Readings (fixed before the run)

Heads exact on untold rows.

- **`mix matches closed-all at 51`**: perm map exact ≥ 0.935, as in pilot 5.
- **`mix within noise of closed-all at 51`**: perm map exact ≥ 0.922, the lowest `closed-all` across three inits.
- **`no nl weight on perm at 51`**: `nl` is not the top-weighted view for any perm relation.
- **`mix handles parity at 819`**: parity map exact ≥ 0.90.
- **`mix general`**: the first and fourth readings together.

**Expected [hypothesis]**: the answer likelihood ranks `lin` best on perm arrivals at 51, since it predicts unseen
perm rows (0.950 alone in pilot 5) while `nl` does not (0.007). At 819, `quad` or `nl` wins parity as before.

## Computation

`reports/memory-interface-v6-pilot6-runtime.json`. 2 fits on 2 workers, about 50 minutes wall.

## Results (ran 2026-11-26)

Heads exact on untold rows, seed 520. 36 min wall for 2 fits.

| read | perm map | perm set | parity map | parity set | cond map | cond set |
|---|---|---|---|---|---|---|
| `mix` f0.05 | **0.959** | **0.810** | 0.017 | 0.000 | 0.106 | 0.002 |
| pilot 5 `mix` f0.05 | 0.324 | 0.459 | 0.011 | 0.002 | 0.043 | 0.002 |
| pilot 3 `closed-all` f0.05 (noise 0.922–0.955) | 0.955 | 0.802 | 0.002 | 0.000 | 0.044 | 0.002 |
| `mix` f0.8 | 1.000 | 1.000 | **1.000** | 0.732 | 0.998 | 0.904 |
| pilot 5 `mix` f0.8 | 1.000 | 1.000 | 1.000 | 0.519 | 1.000 | 0.893 |
| pilot 2 `routed` f0.8 (rule-set gates) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Readings: **all pass.** `mix matches closed-all at 51` (0.959 ≥ 0.935), `mix within noise of closed-all at 51`,
`no nl weight on perm at 51` (all 6 perm relations on `lin`), `mix handles parity at 819` (1.000), and therefore
**`mix general`**.

What it shows:

- **The views are the same as pilot 5's; only the weighting changed.** Each view's training does not depend on the
  weights, and the per-view reads are identical to pilot 5's. So the whole change at 51 rows (0.324 → 0.959) comes
  from scoring arrivals by the answer likelihood with tempered weights.
- **The choice is stable.** Relation 0's top view was `lin` at every check (pilot 5: four changes).
- **Weights follow what generalises:**
  - At 51 rows, perm and cond maps go to `lin`. Several parity and cond relations go to `quad`, which is harmless
    since nothing predicts them from 51 rows. No perm relation goes to `nl`.
  - At 819, parity goes to `quad` or `nl`, perm and cond maps to `lin`, and cond sets are mixed.
- **Remaining gap:** parity sets at 819 (0.732), against `routed`'s 1.000. Two parity sets keep substantial weight on
  `nl` (0.69 and 0.74), whose own parity sets are 0.644. The mixture is no better than its best view per relation,
  so a better nonlinear view would carry over.

This is the first design in the series that passes both halves of the bar on v5's world: learned routing with no
held-out rows, no hand-set price and no schedule. It is one seed, the selection seed, and both fixes were chosen
after pilot 5 failed here. Confirmation needs v6's fresh seeds under a contract that freezes this design. Next step
is the user's.

Cost: three views cost about three times one view's training (mix 2,134 s against `closed-all` about 1,450–1,900 s
at similar GPU sharing). The stream scoring adds one forward pass per arriving row.
