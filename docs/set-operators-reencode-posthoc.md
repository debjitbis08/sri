# Decode, threshold and re-encode between hops (post hoc)

2026-11-09. Read-only diagnostic following the [score-distribution read](set-operators-score-posthoc.md). No contract
and no training. It asks whether a **bounded state** repairs chains on existing checkpoints: each member present once,
whatever its path count.

**Checkpoints.** Hashes are verified on load.
- 16 standard-loss scaling v1 checkpoints: copies8 and grown8, d = 256 and 384, seeds 450–453.
- 4 count-target checkpoints: copies8, d = 256.

**Readouts.** Each chain is read three ways:

| Readout | What it does |
|---|---|
| `latent` | the trained chain, scored at the end (the published read) |
| `reencode` | after every hop, decode to a boolean set (score > τ_r), re-encode it as c(S) = S E, and continue |
| `forced` | true-intermediate reference: the last hop starts from the code of the true intermediate set. It measures the existing final hop and decoder on correct input. It is not an upper bound: an imperfect intermediate state can compensate for their errors, and a learned processor could do so systematically. (The runner's docstring still calls it an upper bound.) |

Every training input was a canonical code c(S) of a boolean set, so `reencode` keeps each hop's input in the training
format.

**Thresholds.** Two arms, and neither looks at the evaluated answers:
- `zero`: the trained decoder.
- `cal`: per-relation τ from [threshold calibration v1](set-operators-threshold-calibration-v1-results.md)'s
  procedure. It uses 100 batches of training-distribution queries, drops those that duplicate evaluation sets
  (12.9–13.1%), and searches a grid of −4 to 1 in steps of 0.5.

For `latent` and `forced`, the final relation's τ applies, as in calibration v1.

The comparisons were named in the runner before the run:
- `reencode` against `latent` on long singleton chains and on 9–16 set chains;
- `reencode` against `forced`, for the cost of decoding errors;
- how often each decoded intermediate set is exact.

Families and query scoring are as in the score-distribution note. F1 is over queries with answers; rejection is over
empty-answer queries.

Revised the same day after an external review: `forced` renamed as a reference rather than an upper bound;
canonicalization separated from a multiplicity attribution; claims about soft cleanup, cost and unrecoverable hop
errors narrowed. The numbers are unchanged.

## Findings

Means over 4 seeds; each cell is latent / reencode / forced. The `cal` arm is the deployable one.

| `cal`, nonempty F1 | copies8 256 | copies8 384 | grown8 256 | grown8 384 | copies8 256 count |
|---|---|---|---|---|---|
| singleton L1 | 0.97 (all) | 1.00 | 0.96 | 0.98 | 0.98 |
| singleton L2 | 0.88 / 0.95 / 0.97 | 0.96 / 1.00 / 1.00 | 0.90 / 0.94 / 0.96 | 0.94 / 0.96 / 0.97 | 0.95 / 0.97 / 0.98 |
| singleton L4 | 0.85 / **0.97** / 0.99 | 0.96 / **1.00** / 1.00 | 0.90 / 0.94 / 0.97 | 0.94 / 0.96 / 0.97 | 0.94 / 0.97 / 0.99 |
| `child/child` | 0.27 / **0.71** / 0.74 | 0.61 / **0.99** / 0.99 | 0.51 / 0.83 / 0.89 | 0.78 / 0.90 / 0.90 | 0.78 / 0.82 / 0.82 |
| `child/child/child` | 0.02 / 0.45 / 0.52 | 0.11 / **0.98** / 0.98 | 0.38 / 0.73 / 0.80 | 0.50 / 0.80 / 0.80 | 0.38 / 0.53 / 0.54 |
| `parent/parent` | 1.00 (all) | 1.00 | 0.77 / 0.77 / 0.90 | 0.77 / 0.77 / 0.90 | 1.00 |
| sets 2–8, L3 | 0.94 / 0.96 / 0.98 | 0.99 / 1.00 / 1.00 | 0.95 / 0.96 / 0.98 | 0.98 / 0.98 / 0.99 | 0.93 / 0.96 / 0.98 |
| sets 9–16, held-out 2-hop | 0.97 / 0.95 / 0.99 | 0.99 / 1.00 / 1.00 | 0.96 / 0.95 / 0.98 | 0.98 / 0.98 / 0.99 | 0.96 / 0.97 / 0.99 |
| sets 9–16, L3 | 0.93 / 0.93 / 0.98 | 0.98 / 0.99 / 0.99 | 0.90 / 0.92 / 0.96 | 0.97 / 0.97 / 0.98 | 0.88 / **0.96** / 0.98 |
| rejection, sets 9–16 L3 | 1.00 / 0.97 / 1.00 | 1.00 (all) | 0.88 / 0.92 / 0.99 | 0.88 / 0.98 / 1.00 | 0.99 / 0.99 / 1.00 |

| `cal`, re-encoded intermediate set exactly right, by hop | copies8 256 | copies8 384 | grown8 256 | grown8 384 | count |
|---|---|---|---|---|---|
| singleton L4 (hops 1–3) | 0.98, 0.97, 0.97 | 1.00 ×3 | 0.98, 0.96, 0.96 | 0.99, 0.98, 0.98 | 0.99, 0.97, 0.96 |
| sets 9–16, L3 (hops 1–2) | 0.72, 0.67 | 0.92, 0.91 | 0.73, 0.67 | 0.93, 0.84 | 0.76, 0.74 |

**1. Where single hops are accurate, re-encoding removes almost all chain degradation.**
- At copies8 d384, `child/child/child` rises from 0.11 to 0.98, and singleton L4 from 0.96 to 1.00, matching
  `forced`.
- At copies8 d256 with standard loss, singleton L4 rises from 0.85 to 0.97 (`forced` 0.99), and `child/child` from
  0.27 to 0.71 (`forced` 0.74).

On singleton chains `reencode` lands within 0.01–0.07 of `forced`. So most of the latent chain's extra loss there
can be removed by canonicalization. Re-encoding changes support, amplitude and multiplicity together, so this does
not attribute the loss to path multiplicity specifically; that needs a separate control.

**2. With hard decoding, single-hop errors pass straight through.** In these reads `reencode` never exceeds `forced`,
and `forced` is limited by the final hop and decoder. Examples:
- `child` at d256: 0.87–0.89 even with calibration.
- grown8 `parent/parent`: 0.77 latent, 0.90 forced; re-encoding does not move it, because the first decoded set is
  already wrong.
- grown8 overall: gains are smaller, consistent with the single-hop and coverage errors already found there.

**3. Large sets are limited by decoding the large intermediate sets.**
- The intermediate set of a 9–16 chain is decoded exactly only 67–76% of the time at d = 256, against 84–93% at
  d = 384.
- So with standard loss, `reencode` on 9–16 L3 gains little (0.93 → 0.93 at copies8, 0.90 → 0.92 at grown8), well
  below `forced` (0.96–0.98).
- Count-target checkpoints are the exception: 0.88 → 0.96. Their latent chains lose the most to multiplicity, and
  re-encoding takes it out.
- Empty-answer rejection on grown8 9–16 L3 improves, from 0.88 to 0.92 at d256 and to 0.98 at d384.

**4. Hard re-encoding needs calibrated thresholds.**
- At τ = 0, a member missed at one hop is removed from the state. Its descendants survive only if another member also
  reaches them. At d256, singleton L2 and L3 fall below `latent` (copies8 L2: 0.85 → 0.80).
- On random `likes` chains at τ = 0, `reencode` collapses: singleton L4 likes 0.71 → 0.34.

With per-relation calibration these losses largely disappear. One exception remains: the 9–16 held-out 2-hop chains
at d256 lose 0.01–0.02.

## Interpretation

- **[read]** Canonicalization is worth having. On deployable thresholds it recovers most of the gap between the latent
  chain and the true-intermediate reference on singleton chains. On count-target checkpoints it does the same for
  large-set chains. It is not a full repair: hard decoding passes on every decoding error, and at d = 256 large
  intermediate sets often decode imperfectly.
- **[derived]** Re-encoding is itself a fixed two-layer block with weights tied to the entity codes:
  v′ = Eᵀ · 1[E v + β > τ]. A soft version, Eᵀ σ(k(E v + β − τ)), is differentiable.
  - Its independent gates allow any number of members. Vector-symbolic cleanup memories usually return a single
    nearest item.
  - A softmax update (modern Hopfield networks, attention; Ramsauer et al. 2020) normalizes weights to sum to one,
    which changes how a set sum is represented. Guarantees for that update do not carry over to the sigmoid block.
  - The soft block is a hypothesis to test, not a demonstrated baseline. Calibrated hard re-encoding is the
    demonstrated one.
- **[derived]** Arithmetic per hop: cleanup costs about 2 n d multiply-adds, against d² for the hop.
  - At the scaling study's d* ≈ 0.55 n, cleanup is about 3.6 hops, and hop plus cleanup about 4.6, before the
    shared final decoder.
  - Whether that is affordable has to be measured; this diagnostic's 169 s is not an inference benchmark.
  - Cleanup reuses the existing codes. A dense block of matched arithmetic therefore has far more trainable
    parameters, so width matching and parameter matching are different controls.
  - A latent processor saves compute only in a regime where d grows much more slowly than n. Scaling v1 left the
    growth undetermined (d* ~ n^0.66–1.0).
- **[hypothesis]** For the shared nonlinear processor, calibrated hard re-encoding is the established baseline.
  Soft cleanup and an untied MLP trained through rollouts are the experimental arms, judged on the same chains.
- **[open]** A wrong hard decision does not show that the hop lost the information. At copies8 d256 the true parent
  outranks every other entity in every upward singleton query (score-distribution note), so those misses come from
  the threshold. A processor reading continuous scores could recover such members; it cannot recover information the
  hop genuinely lost. Which errors are which is for the processor experiment to measure.

Limits:
- The calibration grid is coarse (0.5).
- Calibration fits single hops only; no chain was used to choose any threshold.
- Count-target checkpoints exist only at copies8 d256.
- The norm-relative decoder was not combined with re-encoding.

## Computation and artifacts

- Runner: `experiments/set_reencode_posthoc.py`, which reuses `calibrate` from `experiments/set_threshold_calibration.py`.
- Deterministic output: `reports/set-operators-reencode-posthoc.json`, with family reads per readout, arm and seed,
  per-type reads for upward chains, exactness of intermediate sets, and calibrated thresholds.
- Measurements: `reports/set-operators-reencode-posthoc-runtime.json`.

Cost of the run:
- one run of 168.6 s wall time and 168.6 s CPU, peak RSS 0.46 GB; one worker, one Torch thread, one BLAS thread;
- of that, 160.7 s reads, 5.9 s calibration and 1.8 s fixtures;
- 20 checkpoints, zero fits and zero optimizer updates;
- 5,539–5,596 calibration queries per checkpoint.

Cost per hop and query:
- latent: O(d²), plus O(n d) at the end;
- reencode: O(d²) + 2 O(n d);
- forced: as reencode, using the true intermediate code instead of the decoded one.

Calibration is O(B n d) for B calibration queries over the 11 grid thresholds. The stored output is scalar summaries.
