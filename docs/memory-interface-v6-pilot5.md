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

## Results (ran 2026-11-26)

Heads exact on untold rows, seed 520. 52 min wall for 4 fits.

| read | perm map | perm set | parity map | parity set | cond map | cond set |
|---|---|---|---|---|---|---|
| `mix` f0.8 | 1.000 | 1.000 | **1.000** | 0.519 | 1.000 | 0.893 |
| — `lin` view alone | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.672 |
| — `nl` view alone | 1.000 | 1.000 | 0.798 | 0.644 | 0.921 | 0.725 |
| — `quad` view alone | 1.000 | 0.939 | 1.000 | 0.302 | 0.939 | 0.424 |
| `mix` f0.05 | **0.324** | 0.459 | 0.011 | 0.002 | 0.043 | 0.002 |
| — `lin` view alone | **0.950** | **0.798** | 0.009 | 0.000 | 0.113 | 0.000 |
| — `nl` view alone | 0.007 | 0.000 | 0.001 | 0.000 | 0.002 | 0.000 |
| — `quad` view alone | 0.154 | 0.032 | 0.011 | 0.002 | 0.030 | 0.002 |

Readings:

- **`mix handles parity at 819`: pass.** Parity maps 1.000. The weights went to `quad` for most parity relations and
  to `nl` for one; perm and cond maps went to `lin`. Parity sets 0.519 are below pilot 2's `routed` (1.000).
- **`mix matches closed-all at 51`: fails badly.** 0.324, although the `lin` view alone gets 0.950. The mixture chose
  the wrong views.
- **`no nl weight on perm at 51`: fails.** Perm relation 1 ended with `nl` on top (0.68).
- **`quad predicts parity from 51`: fails** (0.011). With 55 features and 51 rows, `quad` overfits like `nl`, and
  it also fails perm (0.154).
- **`mix general`: fails.**
- **Noise:** `closed-all` perm maps at 51 across three inits are 0.922–0.955 (spread 0.033). Pilot 4's `force13`
  (0.917) and `learned-c` (0.890) are at or just below this range.

Why the mixture failed at 51 rows:

- **The score does not measure what we read.**
  - The views train on balanced BCE but are scored by the unbalanced likelihood over 1,024 candidates. That likelihood
    is dominated by calibration on the negatives, not by whether the answer is right.
  - The memorising `nl` view had the lowest prequential loss on every relation shown (relation 0: `nl` 2,135 nats,
    `quad` 2,582, `lin` 2,984), while predicting unseen rows worst (perm maps 0.007).
  - So "prequential" was satisfied, but the likelihood used rewarded vague, low-confidence predictions over the
    linear view's mostly right, confident ones.
- **The weights were too sharp to be stable.** Per-row losses differ by tens of nats, so one arrival can swing a
  relation's weight from one view to another. Relation 0's top view changed four times during the stream
  (`nl` → `quad` → `lin` → `quad`). The final weights rest on the last few arrivals.
- At 819 rows the parity signal was large enough to dominate both problems.

Implications:

- A prequential score must use a likelihood aligned with the read. For maps that is the softmax probability of the
  right answer among the n candidates: at most log n ≈ 7 nats per row, and comparable across views. Sets need an
  analogous answer-set likelihood. Alternatively, score views with the loss they are trained on.
- The weights need tempering (η < 1, or losses normalised per row) so that a few arrivals cannot flip a relation.
- A designed feature view (`quad`) does not by itself solve small data.

One seed, the selection seed; nothing confirmed. Next step is the user's.
