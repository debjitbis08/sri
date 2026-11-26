# Memory interface v6 pilot 5: parallel views weighted by prequential loss (plan)

2026-11-26. After the second review of pilot 4 ([escalation analysis §4](escalation-analysis.md)), the user approved
this design ("yes go ahead"), including the pairwise-product view. The details and constants are mine. Probe seed
520, heads only, v5's world; `experiments/memory_interface_v6_pilot5.py`.

## Design

- **Three views,** each with its own sense and its own K = 4 soft-OR bilinear heads (own bases), all trained all the
  time on the rows revealed so far (balanced BCE):
  - `lin`: E = normalize(zW + w₀).
  - `nl`: pilot 2's open code, normalize(normalize(zW′ + w₀′) + normalize(v4 encoder(z))).
  - `quad`: E = normalize(φ(z)Q + q₀), with φ = [z, z_a z_b for a < b] (55 features at P = 10). This is a designed
    feature expansion, the reviewer's "compact inductive bias" alternative. It tests whether a structured view wins
    from little data; it is not a proposal for the final system.
- **Streamed told rows.** Each relation's told rows are revealed in a seeded order, evenly spaced over the first half
  of training. When a row arrives, every view first predicts it: its per-row NLL is that of independent Bernoullis
  over all n candidates. Then the row joins training. This first-exposure loss is the prequential code length;
  rows revisited later in training do not count.
- **Fixed Share weights per relation** (Herbster and Warmuth 1998): w ← w · exp(−nll_v), normalised, then
  w ← (1 − α) w + α/V with α = 0.01. The weights are Bayesian (η = 1, nats). With per-row losses tens of nats apart
  they are sharp, so they follow the view that best predicted the recent arrivals. The floor α/V means no view is
  ever shut out.
- **Read:** the mixture Σ_v w_rv σ(logit_v), with the weights at the end of the stream, at threshold 0.5. Each
  view's own reads are also reported.
- **Schedule** as pilots 2–4: constant learning rate to 90%, then cosine.

## Fits (4)

| arm | what | fractions |
|---|---|---|
| `mix` | the above | 0.05, 0.8 |
| `closed-rep1`, `closed-rep2` | pilot 3's `closed-all` with other init and batch seeds (offsets +100, +200) | 0.05 |

## Readings (fixed before the run)

Heads exact on untold rows.

- **`mix matches closed-all at 51`**: perm map exact ≥ pilot 3 `closed-all`'s − 0.02 (≥ 0.935).
- **`no nl weight on perm at 51`**: `nl` is not the top-weighted view for any perm relation at f0.05.
- **`mix handles parity at 819`**: parity map exact ≥ 0.90.
- **`mix general`**: both of the accuracy readings.
- **`quad predicts parity from 51`**: the `quad` view alone gets parity map exact ≥ 0.5 at f0.05.
- **Noise**: the spread of `closed-all` perm map exact at 51 across three inits (pilot 3 and the two repeats). It
  says how large a 51-row difference must be to mean something on one seed.

**Expected [hypothesis]**:
- At 51 rows, `nl` memorises but predicts new arrivals no better than `lin`, so `lin` (or `quad`) carries perm.
- At 819, `nl` or `quad` predicts parity arrivals once it has found the features, and takes the parity weight.
- `quad` may handle parity even at 51 rows, since each parity bit is one of its features up to sign.

Risks:
- Late arrivals at 51 rows are few, so the final weights rest on a handful of rows.
- The views do not share anything, so the cost is about three times a single view's.

## Computation

`reports/memory-interface-v6-pilot5-runtime.json`. 4 fits on 4 workers, about an hour wall.
