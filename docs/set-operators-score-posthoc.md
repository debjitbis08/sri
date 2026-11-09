# Score distributions across query families (post hoc)

2026-11-09. Read-only diagnostic on the 16 standard-loss scaling v1 checkpoints used by the
[upward-hop diagnostic](set-operators-upward-posthoc.md): copies8 and grown8, d = 256 and 384, 16,000 updates,
seeds 450–453, hashes verified on load. This note does the "Next diagnostic" named there. It has no contract and no
training. **Every threshold below was picked on the evaluated answers, so it is an oracle read, not a calibration.**

The question about one global threshold for the upward hop was already answered in the
[margin and threshold note](set-operators-margin-threshold-posthoc.md) and in
[threshold calibration v1](set-operators-threshold-calibration-v1-results.md). This note adds four reads:

- all query families at once;
- whether ranking within each query is correct;
- how positive scores grow with path multiplicity;
- how far negatives reach.

## Families

Scores are over all n entities, with the trained decoder, and predicted means score > τ.

| Family | Queries |
|---|---|
| `singleton/Lk` | every start entity of the domain, for every chain type of length k = 1–4; includes roots and other empty answers |
| `singleton/L1/child` | the upward hop alone (a subset of `singleton/L1`) |
| `empty_input` | the zero set code; scores equal β |
| `sets{2-8,9-16}/L1` | single hops from the fixed windowed evaluation sets |
| `sets{2-8,9-16}/held2`, `/L3` | held-out 2-hop and all length-3 set chains |

Types containing `likes` (random) are reported separately and kept out of the pooled threshold.

Query score: F1 for a query with answers, and rejection (nothing predicted) for an empty one. The pooled oracle
threshold maximizes the equal-weight mean of family query scores, over a grid from −40 to 60 in steps of 0.02.

## Findings

**1. No scalar threshold separates positives from negatives in any checkpoint.** This holds pooled, and within
most families too. On large sets and long chains, the strongest negatives score far above the weakest positives.

| Highest negative score (mean of seeds) | copies8 256 | copies8 384 | grown8 256 | grown8 384 |
|---|---:|---:|---:|---:|
| `singleton/L1` | −1.0 | −1.7 | −1.1 | −1.7 |
| `singleton/L4` | 6.5 | 2.6 | 24.1 | 39.9 |
| `sets9-16/L3` | 21.5 | 17.2 | 19.1 | 11.8 |

**2. Within a query the ranking is mostly right; in copies8 the failure is one of scale.** "Separable within query"
means every member of the query outscores every non-member.

| Separable within query | copies8 256 | copies8 384 | grown8 256 | grown8 384 |
|---|---:|---:|---:|---:|
| `singleton/L1/child` | 1.00 | 1.00 | 0.95 | 0.95 |
| `singleton/L1` | 1.00 | 1.00 | 0.98 | 0.98 |
| `singleton/L4` | 0.93 | 1.00 | 0.95 | 0.96 |
| `sets2-8/L1` | 0.96 | 1.00 | 0.97 | 1.00 |
| `sets9-16/held2` | 0.95 | 0.99 | 0.78 | 0.85 |
| `sets9-16/L3` | 0.91 | 0.99 | 0.79 | 0.89 |

Queries that are not separable cannot be fixed by any threshold, including a per-query one. At copies8 d384 there
are almost none. In grown8 they reach 11–22% of set chains, consistent with the known coverage gap in grown
windows (scaling v1 results, post hoc).

**3. Positive scores grow with path multiplicity, as linear superposition predicts.** Median positive score by the
number of paths that reach the member; the 5th percentile is in parentheses.

| Family, condition | 1 path | 2 paths | 3–4 paths | 5–8 paths |
|---|---|---|---|---|
| `sets2-8/L1`, copies8 256 | 4.1 (0.8) | 14.8 (8.5) | 31.0 | |
| `sets9-16/L3`, copies8 256 | 7.1 (1.8) | 17.3 (10.9) | 31.3 (19.2) | 51.4 (31.4) |
| `sets9-16/L3`, copies8 384 | 7.0 (2.3) | 18.0 (12.3) | 32.7 (20.6) | 53.9 (34.1) |
| `singleton/L3`, copies8 256 | 1.3 (−2.6) | 5.7 (2.4) | 8.3 (3.4) | |

With β ≈ −8.3, score − β for single hops from 2–8 sets is about 12.4, 23.1 and 39.3 for 1, 2 and 3–4 paths:
roughly proportional to the count **[derived from the reads]**. Members reached by a single path after three hops
score lowest. So the score scale depends on the query (how many paths reach each member, and chain length), not
only on whether the entity is a member.

**4. Thresholds that fit one family do not fit another.** The best oracle threshold per family runs from below −5
(upward singletons) to about +1.8 (length-3 chains from 9–16 sets). The pooled optimum falls in between.

| Oracle threshold (mean of seeds) | copies8 256 | copies8 384 | grown8 256 | grown8 384 |
|---|---:|---:|---:|---:|
| `singleton/L1/child` | −4.52 | −5.60 | −3.79 | −5.26 |
| `singleton/L1` | −1.95 | −1.65 | −1.91 | −1.67 |
| `sets9-16/L1` | 0.13 | 0.22 | 0.43 | 0.66 |
| `sets9-16/L3` | 1.76 | 0.90 | 1.67 | 1.29 |
| **pooled** | **−1.55** | **−1.36** | **−1.23** | **−1.03** |

| F1 at τ = 0 → at the pooled oracle τ | copies8 256 | copies8 384 | grown8 256 | grown8 384 |
|---|---|---|---|---|
| `singleton/L1/child` | 0.22 → 0.79 | 0.95 → 1.00 | 0.30 → 0.75 | 0.90 → 0.95 |
| `singleton/L4` | 0.80 → 0.91 | 0.96 → 0.99 | 0.86 → 0.92 | 0.93 → 0.95 |
| `sets9-16/L1` | 0.98 → 0.96 | 1.00 → 0.99 | 0.98 → 0.97 | 1.00 → 0.99 |
| `sets9-16/L3` | 0.95 → 0.91 | 0.99 → 0.97 | 0.93 → 0.89 | 0.97 → 0.96 |

At the pooled τ, empty-answer rejection for grown8 `sets9-16/L3` falls from 1.00 to 0.83–0.84. Empty inputs score β
(about −8.3) and are rejected at every threshold read. One scalar threshold therefore trades singletons and long
chains against large sets and empty answers. This is the same trade-off the
[norm-relative decoder](set-operators-norm-decoder-wide-v1-results.md) showed on the count-target checkpoints.

## Interpretation

- **[read]** At copies8 the d = 256 failure is mostly one of score scale, not ranking. Positives and negatives are
  ordered correctly within almost every query, but where they sit varies with path multiplicity, set size and chain
  length. No scalar threshold covers every family.
- **[derived]** A linear map on an additive set code must carry multiplicity into the state: a member reached by k
  paths contributes k times. Any readout that compares scores with one fixed number inherits that variation. A
  readout relative to the query (for example, norm-relative) can only partly undo it, because multiplicity varies
  *within* a query: members reached by one path and by four paths sit side by side.
- **[hypothesis]** A state that stays bounded (each member present once, whatever its path count) would make one
  fixed readout sufficient. That requires a nonlinearity in the hop or between hops, which is the
  shared nonlinear processor direction under discussion (no proposal yet). These reads do not show that such a state can be
  learned at d < n. A check on the direct route — decode, threshold and re-encode between hops — is cheaper and
  gives a reference for a latent nonlinear block (see the [re-encoding note](set-operators-reencode-posthoc.md)).
- In grown8, 11–22% of set-chain queries mis-rank a member, which no readout fixes. That part belongs to the state,
  and it overlaps with the grown-window coverage gap.

Limits:
- These are standard-loss checkpoints. The count-target and norm-decoder checkpoints were not read here.
- The windowed evaluation sets have 30 sets per type and stratum.
- The multiplicity buckets pool all types in a family.

## Computation and artifacts

- Runner: `experiments/set_score_posthoc.py`.
- Deterministic output: `reports/set-operators-score-posthoc.json`, per seed and family. It holds grid histograms,
  exact minimum positive and maximum negative, within-query separability, reads at τ = 0, at the family oracle τ and
  at the pooled oracle τ, and positives by path multiplicity.
- Measurements: `reports/set-operators-score-posthoc-runtime.json`.

Cost of the recorded run:
- one worker, one Torch thread, one BLAS thread, float32 CPU;
- 146.5 s wall time and 146.5 s CPU, peak RSS 0.54 GB;
- 16 existing checkpoints, zero fits, zero optimizer updates.

Development runs before the final one:
- one at a narrower grid (−20 to 12);
- two at the final grid, one of them before the BLAS thread limit was set (155 s wall, 1,831 s CPU);
- about 7 minutes of analysis compute in total.

Pooled thresholds and all reads within the narrower grid were identical across these runs.

Scaling, per checkpoint:
- with Q evaluated queries (about 31,000), n ≈ 700 entities and G = 5,001 grid thresholds, time is O(Q n d) for the
  hops plus O(Q n + Q G) for the binned threshold sweep;
- per-batch workspace is O(q n + q G);
- stored output is O(F G) histograms for F families.

The O(Q G) term dominates at this grid size. A sorted-score sweep would remove the dependence on G, but was not
needed here.
