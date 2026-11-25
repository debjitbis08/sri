# Memory interface v3: results

Ran 2026-11-25 under the [frozen contract](memory-interface-v3.md) (contract and wrapper at 560cfa3). Seeds 533–536,
12 fits, GPU. Reports: `reports/memory-interface-v3.json`, `-summary.json`, `-runtime.json`; post hoc
`reports/memory-interface-v3-{walk,budget,arbiter}-posthoc.json`.

**Outcome: with unit-norm sense codes both components fit told rows and infer untold facts at every n. The
predictor's snap improves with n (untold map exact 0.24 / 0.65 / 0.81 at n = 64 / 256 / 1,024, 0.79–0.83 in every
seed at n = 1,024). The heads do not improve: 0.51 / 0.45 / 0.33, where the 0.33 mixes two seeds that do not fit told
rows (see [Scope and caveats](#scope-and-caveats)); the fitted seeds give 0.41–0.42. So the better inferrer on untold
rows is the heads at n = 64 and the snap at n ≥ 256, but "with n" here means with told rows per rule, entity count and
feature count together. The critic as a veto therefore adds correctness at n = 64 (`critic adds`, +0.10 to +0.16 at
map depth 8) and removes it at n ≥ 256 (−0.08 to −0.45). A post hoc rule that adds the two scores over the read's
top 8 gives untold map exact 0.89 at n = 1,024 with told rows exact. It is a consistent but small gain over the
either-oracle (0.87), and at n = 64 it falls below the heads, so it is not yet an arbiter.**

## Readings

| Reading | n = 64 | n = 256 | n = 1,024 |
|---|---|---|---|
| `heads fit`, `predictor fit` | yes | yes | yes (heads told map exact 0.92: 0.67 in seed 533) |
| `<arm> holds` (map d8 ≥ 0.80 and set d3 ≥ 0.80) | no arm | no arm | no arm (snap 0.73 / 0.86) |
| `snap matches full` | no (worse) | yes | yes |
| `snap-critic matches full` | yes | yes | yes |
| `shortlist-query matches full` | yes | yes | yes |
| `shortlist-source matches full` | no | no | no |
| `critic separates` (false accepts and rejects ≤ 0.05) | no (0.004 / 0.079) | no (0.004 / 0.091) | no (0.021 / 0.068) |
| `critic adds` (+0.05 and > 0 in 3/4 seeds) | **yes** (+0.12, +0.10, +0.10, +0.16) | no (−0.14, −0.17, −0.08, −0.15) | no (−0.45, −0.26, −0.21, −0.21) |

The hypothesis expected heads at least as good as the predictor on untold rows. That held at n = 64 only.

## Single hops (seed means)

| | told map exact (heads / snap) | untold map exact (heads / snap) | untold set F1 (heads / snap) |
|---|---|---|---|
| n = 64 | 1.00 / 1.00 | **0.51** / 0.24 | 0.44 / 0.31 |
| n = 256 | 1.00 / 1.00 | 0.45 / **0.65** | 0.36 / **0.72** |
| n = 1,024 | 0.92 / 1.00 | 0.33 / **0.81** | 0.48 / **0.76** |

**[read]** The rule has O(log n) parameters per relation, and told rows grow as 0.8 n. The predictor (an MLP on the
code with a dot-product read against every key) uses the extra rows: its untold accuracy rises with n. The heads'
untold accuracy does not rise. Per seed at n = 1,024 (heads told / untold map exact): 533 0.67 / 0.20, 534 0.99 / 0.30,
535 1.00 / 0.41, 536 1.00 / 0.42, against 0.43–0.48 untold in every seed at n = 256. The fall in the mean is mostly
the two seeds that do not fit; the fitted seeds are roughly flat. Seed 533's final training loss is 1.5e-3 (not
converged); seeds 535 and 536 reach about 4e-7, so they fit told rows without finding the rule.

A capacity limit is unlikely. By the [v2 contract](memory-interface-v2.md#why-a-second-fixture)'s derivation one
gated form per map suffices, which is 12 + 2 · 8 = 28 forms against H = 64 **[derived]**. The likelier causes are
optimisation in the unfitted seeds and, in the fitted ones, a bias towards memorising told rows over the rule (training
has no weight decay) **[hypothesis]**. Not tested.

## Chains (map exact at depth 8, set F1 at depth 3)

| Arm | n = 64 | n = 256 | n = 1,024 | head evaluations per state |
|---|---|---|---|---|
| `heads-all` | 0.43 / 0.75 | 0.41 / 0.72 | 0.29 / 0.63 | n |
| `shortlist-query` | 0.43 / 0.76 | 0.42 / 0.75 | 0.34 / 0.77 | 8 |
| `snap` | 0.28 / 0.72 | **0.58 / 0.86** | **0.73 / 0.86** | 0 |
| `snap-critic` | 0.40 / 0.75 | 0.45 / 0.76 | 0.45 / 0.81 | 2.9–3.0 |
| `shortlist-source` | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 8 |

Snap chains at n = 1,024 lose 0.04 per hop (0.96, 0.92, …, 0.73), as one untold hop in five at 0.81 predicts
(0.8 + 0.2 · 0.81 = 0.96 per hop) **[derived]**. By the same arithmetic a depth-64 chain through random rows keeps about 0.96^64 ≈ 0.07.
The remaining errors are valid but wrong (0.14 of untold rows), which the snap cannot detect. The memory read with no query again finds the answer at chance rate
(recall 0.01 at n = 1,024).

## Validity and correctness on untold rows

| Untold map rows | n = 64 | n = 256 | n = 1,024 |
|---|---|---|---|
| snapped members valid but wrong (v1: 0.98–0.99) | 0.22 | 0.12 | 0.14 |
| critic false accepts (of wrong candidates) | 0.023 | 0.023 | 0.059 |
| critic false rejects (of right candidates, all rows) | 0.079 | 0.091 | 0.068 |

When rules can be inferred, most snaps are right, and the snap's remaining wrong answers are ones the critic
mostly catches. The cost is that the critic also rejects right answers it cannot infer itself. A veto helps only
if the critic is more often right than the proposer on the rows where they disagree.

## Arbitration (post hoc, saved states, no training)

`experiments/memory_interface_arbiter_posthoc.py`. Single hops, seed means; no rule has a tuned weight.

| Untold map exact | n = 64 | n = 256 | n = 1,024 | head evaluations per row |
|---|---|---|---|---|
| `snap` | 0.24 | 0.65 | 0.81 | 0 |
| `heads` (all keys) | **0.51** | 0.45 | 0.33 | n |
| `veto` (snap ∧ heads) | 0.19 | 0.42 | 0.60 | ~1 |
| `fallback` (veto; if empty, heads on the read's top 8) | **0.51** | 0.53 | 0.63 | 4–7 |
| `sum` (read score + head logit > 0, read's top 8) | 0.30 | **0.71** | **0.89** | 8 |
| `either` (oracle: snap or heads exact) | 0.61 | 0.80 | 0.87 | — |

Joint table on untold map rows at n = 1,024: both right 0.27, snap only 0.54, heads only 0.06, neither 0.13. At n = 64:
both 0.14, snap only 0.10, heads only 0.36, neither 0.39.

- Told rows stay exact under every rule except `heads` at n = 1,024 (`sum` told map 1.00, told set 0.999).
- `sum` exceeds the oracle at n = 1,024 (0.89 against 0.87) and on untold set rows (exact 0.48 against 0.42 for
  `either`). Adding scores can pick a right answer neither component ranks first alone. That is the usual gain of
  score fusion in retrieve-and-rerank **[familiar]**.
- `sum` beats `either` in three of four seeds at n = 1,024 and ties in the fourth, so the gain is consistent but
  small. At n = 64 it gives 0.30 against the heads' 0.51: the read score and the head logit are not on a common scale.
- **No fixed rule is best at every n.** `fallback` is best at n = 64, where the heads are the better inferrer, and
  `sum` at n ≥ 256. **[hypothesis]** A learned arbiter (a weight per component, set from told rows held out) would
  choose between them. Not tested, and not worth building until the heads' plateau is understood (below).

## Depth and budget (post hoc)

- **Told-row walks to depth 64** (`memory_interface_walk_posthoc.py v3`): `snap` is exact at depth 8, 32 and 64 in every
  seed at every n. `heads-all` and `snap-critic` are too, except at n = 1,024 in the two seeds where the heads do not
  fit told rows exactly. In seed 533, `heads-all` scores 0.05 / 0.00 / 0.00 and `snap-critic` 0.58 / 0.20 / 0.06. In seed
  534 they score 0.92 / 0.81 / 0.69 and 0.99 / 0.98 / 0.96. A critic that does not fit known facts vetoes right
  snaps along the way.
- **Critic retry budget** (`memory_interface_budget_posthoc.py v3`): on untold map rows, retries help at n = 64 (exact
  0.19 at r = 0 → 0.50 at r = 8, approaching the heads' own 0.51). At n = 256 they peak at r = 1 (0.53), and at
  n = 1,024 they do not help (0.60 at r = 0 and 1, 0.39 at r = 8). Every budget stays below the snap alone at n ≥ 256.
  Wrong members accepted per untold row grow with r (n = 1,024: 0.009 at r = 0, 0.13 at r = 2, 0.65 with all keys),
  as in v1.

## Scope and caveats

Added after a review of these results on 2026-11-25. The numbers above are unchanged.

- **n is confounded.** Entities are the whole cube, n = 2^P, so entity count, feature count (6 / 8 / 10) and told
  rows per rule grow together. This was my design choice. A run with P fixed and n varied was not made, so no
  reading here separates "more entities" from "more examples per rule" or "more features".
- **The heads' decline is mostly a fit problem.** See the per-seed values under Single hops. Fitted seeds give 0.41–0.42
  at n = 1,024 against 0.43–0.48 at n = 256.
- **"Untold" means held-out rows of a taught rule.** Converse, union and withheld relations, which the heads were
  built for (see [relation overlap v1](relation-overlap-v1-results.md)), were not tested here.
  These results say nothing about whether the predictor would answer them.
- **The critic cannot repair the snap's errors in this setting.** The snap's remaining untold errors are valid
  members, and a critic trained on the same told rows that infers less well than the proposer cannot reliably reject
  them.

Two diagnostics come before any learned arbiter: (1) heads only at n = 1,024 on a probe seed, with longer training,
an H sweep and weight decay, to separate optimisation, capacity and memorisation; (2) n decoupled from P. They decide
whether an arbiter would combine two real inferrers or cover for an under-trained one. Diagnostic (1) ran: [heads-only diagnostic](memory-interface-v3-heads-diagnostic.md). On the probe seed, weight decay
0.1 with 4× updates gives the heads 0.94 of untold map rows (a selected value). Without it they generalise early and then overfit, and
training is unstable.

## Computation

3,154 s wall with 4 GPU workers; 12,515 worker CPU seconds (heads 7,106, predictor 4,119, reads 1,290); largest worker
peak RSS 1.3 GB. Post hoc reads: arbiter 5 s, walk 325 s, budget 13 s wall. Selection: the v2 fit
diagnostic (see [v2 results](memory-interface-v2-results.md#computation)) and one smoke run (seed 528, 200 updates).
