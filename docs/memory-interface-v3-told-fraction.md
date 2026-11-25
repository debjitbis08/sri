# Memory interface v3, told fraction: examples per rule at fixed n (contract)

2026-11-25. Frozen when committed with `experiments/memory_interface_v3_told_fraction.py` (a wrapper over v3). The
user chose this design ("go ahead with (a)") after a review of the [v3 results](memory-interface-v3-results.md);
the specific fractions and readings are mine.

## Why

In v3 the entities are the whole cube (n = 2^P), so entity count, feature count and told rows per rule grow
together. The predictor's untold accuracy rises with n (0.24 / 0.65 / 0.81), and the heads' stays flat (fitted seeds).
This study holds n = 1,024 (P = 10) fixed and varies only how many rows per relation are told.

Plain subsampling of the cube at a fixed P was rejected: a map is a bijection of the whole cube, so a random subset
keeps only a fraction of each map's answers inside it.

## Questions

1. Is the predictor's rise with n a rise with told rows per rule, or with entity and feature count?
2. Do the heads' untold accuracy and their fit failures depend on told rows per rule at fixed n?

## Prior work

- **Training-fraction sweeps in algorithmic generalization.** Power et al. 2022 (grokking) vary the fraction of a
  group's operation table used for training. Below a task-dependent fraction, networks memorize and do not
  generalize; above it, generalization improves and arrives sooner **[familiar]**. This study is that sweep for
  signed-permutation rules, with v3's two learners.
- **Theory.** Each map's rule (one signed permutation of P = 10 features) is fixed by a handful of rows, so even
  51 told rows determine it many times over **[derived]**. Any failure at small fractions is the learner's, not the
  data's. That was v2's argument, now tested directly.
- **Known failure modes.** At a small training fraction a fixed number of visits per row encourages memorization.
  The design accepts this and keeps visits per told row equal across fractions (below), so data and exposure are
  not confounded. Loss estimates are noisier at small fractions (about 3 told sources per relation in a batch of 64).
- **Cheaper alternative.** None cheaper answers the question. The 0.8 cell reuses v3's fits instead of rerunning them.
- **What this adds.** An internal control that separates two explanations of a v3 reading. Nothing new beyond that.

## Setup

v3 exactly (world, encoder with unit-norm codes, heads, predictor, update counts, learning rates, batch), at
n = 1,024 only, except for the told mask. Per relation, v3 draws a permutation of the sources and leaves its first
round(0.2 n) = 205 untold. Here the same permutation is used: the same 205 rows are untold (the evaluation set,
identical to v3), and the next round(f · n) rows are told. Rows after those are neither trained nor scored.

| f | told rows per relation | v3 cell with the same told rows |
|---|---|---|
| 0.05 | 51 | n = 64 (0.8 · 64 = 51) |
| 0.2 | 205 | n = 256 (0.8 · 256 = 205) |
| 0.4 | 410 | — |
| 0.8 | 819 | n = 1,024 (v3 itself, reused) |

**Exposure.** Updates are v3's at n = 1,024 (48,000 heads, 48,000 predictor), each a batch of 64 sources drawn from
all n, so every told row is visited T · 64 / n = 3,000 times at every f. That equals the visits per told row in v3 at
n = 64 and n = 256 (3,000 / 12,000 updates over 64 / 256 sources) **[derived]**. Within each matched pair, told rows
and visits per told row are equal. Entity count, feature count and the number of untold distractor keys differ.

Seeds 533–536, as v3, so the untold rows, world and initialisations match v3's n = 1,024 cells. The f = 0.8 cell is v3's
saved fit results (`reports/memory-interface-v3.json`). The wrapper asserts that its mask at f = 0.8 equals v3's.
Fits only: single-hop told and untold reads for the heads (threshold 0) and the predictor's snap. No chains.

## Readings (fixed before the run)

On untold map exact, seed means; heads also reported over seeds that fit told rows (told map exact ≥ 0.99).

- **`predictor follows examples`**: at f = 0.05 and 0.2, the snap's untold map exact is within 0.05 of v3's matched
  cells (0.24 at n = 64, 0.65 at n = 256).
- **`predictor follows size`**: at f = 0.05 and 0.2 it is within 0.05 of 0.81 (v3 n = 1,024).
- Neither: report the values and call it mixed.
- The same two readings for the heads against 0.51 / 0.45 (v3 n = 64 / 256) and 0.41 (v3 n = 1,024, fitted seeds).
  The heads' references lie within 0.10 of each other, so this reading separates little. A value within 0.05 of
  both is reported as `both within 0.05`.
- **`heads fit`** per f: told map exact ≥ 0.99 in at least 3 of 4 seeds.

**Expected [hypothesis].** The predictor follows examples (it learns the rule from told rows, and its parameter count
does not depend on n). The heads are roughly flat across f, if their plateau is memorization unrelated to the data
amount. Not predicted: whether f = 0.05 fits told rows at n = 1,024.

## Scaling

As v1: per source, a memory read costs O(n · d) after the predictor's query, and full head scoring O(H · d² + H · n · d). Varying f changes no
per-update cost (sources are drawn from all n; untold and unused rows are masked out of the loss).

## Computation

Runtime JSON `reports/memory-interface-v3-told-fraction-runtime.json`, phases as v1 (heads, predictor, reads) per fit.
12 new fits at n = 1,024 (3 fractions × 4 seeds). Selection: none; the fractions were chosen from the matched-count argument above, before any
run. The f = 0.8 cell's cost is v3's (`reports/memory-interface-v3-runtime.json`).
