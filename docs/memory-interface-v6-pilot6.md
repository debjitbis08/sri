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
