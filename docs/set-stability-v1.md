# Set stability v1: short rollout training and a learned latent cleanup for long chains (contract)

2026-11-24. Frozen when committed with `experiments/set_stability.py`. Design set by the user on 2026-11-24: "target
latent stability before adding another level. Compare the existing predictor against short rollout training and a
latent cleanup map trained on actual prediction errors. Measure distance to the correct embedding, nearest-entity
margin and downstream error amplification alongside F1. On the permutation fixture, nearest-singleton projection
provides a simple diagnostic baseline without a membership decoder." Details below are mine.

## Background

**[read]** [Set hierarchy v1](set-hierarchy-v1-results.md): with an MLP predictor that fits every permutation hop
exactly, two latent hops give F1 0.44 and four give 0.04. Decoding and re-embedding after each hop keeps depth 8 at
0.91. A coarse level has the same defect. The first prediction is decodable but not a valid predictor input.

## Questions

1. Does training the predictor on two-step latent rollouts (`rollout`) keep chains of depth 8 right without any step
   between hops, and does it hold on step pairs it was not trained on?
2. Does a latent cleanup map trained on the predictor's actual one-step errors (`cleanup`) do the same, without
   decoding?
3. What do distance, nearest-entity margin and error amplification show about why chains fail or hold, and how do the
   repairs compare with nearest-singleton projection (`nearest`) and probe decoding (`decode`)?

## Prior work

Shared survey: [JEPA notes](jepa-prior-work.md).

- **Rollout training** is multi-step prediction loss through the model's own outputs, backpropagation through time
  (as in latent world models trained on multi-step objectives, e.g. the multi-step losses of DreamerV3's dynamics and
  of TD-MPC-style latent models **[familiar]**); for sequence models the exposure-bias problem and scheduled sampling
  (Bengio et al. 2015) **[familiar]**. In this line: Guu et al. 2015 path training of KB embeddings **[abstract,
  prior work]**; the number line's multi-step objective repaired short successor steps **[read: local]**.
- **A cleanup map** is a denoising map onto the data manifold: denoising autoencoders (Vincent et al. 2008) and
  vector-symbolic cleanup memory **[familiar]**. Trained on actual errors rather than added noise it is a learned
  error-correction stage. `nearest` is the cleanup memory with the singleton codebook. `decode` is the line's repair.
- **What theory predicts [derived].** A chain stays bounded if the composition of predictor and stabilizer
  contracts errors (amplification < 1 near the manifold) and each hop's own error is below the margin. Rollout
  training penalizes the second hop's error on first-hop outputs, so it pushes amplification down only along the
  error directions it sees. Pairs not trained may have other directions. A cleanup map trained on one-step errors
  sees exactly the errors the next hop receives if every hop's input is cleaned, so its training distribution
  matches use. `nearest` is exact whenever the margin is positive, so it bounds what any cleanup can do on this
  fixture.
- **Known failure modes.** Rollout training can trade single-hop accuracy for stability (read as `rollout costs
  single hops`). Errors at depth 3+ are outside the training distribution of both repairs. Nearest-singleton
  projection only applies when answers are single entities.
- **What the study adds.** Matched comparison of the two standard stabilizers on the failure set hierarchy v1 found,
  with error-geometry measures per hop. Nothing new as a method.

## Setup

**World, chains.** Set hierarchy v1's world (16 base family relations, 12 feature-structured permutation `map`
relations; 108 training and 36 held-out ordered map pairs). Per seed 16 chains of depth 8 (4 pairs each) from training
pairs (`seen`) and 16 from held-out pairs (`unseen`). Every hop t = 1..8 along each chain is read, so the depth-t
reading is the chain's prefix.

**Level 1.** Set-jepa v1's `struct` space (d = 32), `mlp` and `lin` predictors, K = 28, its loss and 4,000 updates.
- `base`: that objective (one step).
- `rollout`: the same plus 25 · (two-step latent rollout error) on all 108 training pairs × 48 sources: the
  prediction after P(ρ_b, P(ρ_a, f({i}))) against f(true composition), gradients through both steps and into the
  embeddings. Same initialization and update count as `base`. λ = 1 relative to the one-step invariance; not tuned.
- Membership probe per predictor as set-jepa v1.

**Cleanup map** (per predictor, predictor frozen): C(h) = h + MLP(h) (two hidden layers of 128, last layer zero
initialized). Training inputs: the predictor's one-step predictions for every training row (28 relations × 48
sources), the true answer embeddings and the singletons; target: the true embedding. MSE, Adam 3 · 10⁻³, 2,000
full-batch updates. No chain is used.

**Stabilizers between hops:** `none`; `cleanup` (C); `nearest` (replace by the nearest singleton embedding);
`decode` (probe > 0, re-embed).

**Measures** at every hop, on the raw prediction h_t before stabilizing (means over sources and chains):
- `dist_rel` = ‖h_t − f(Y_t)‖ / ‖f(Y_t)‖;
- `margin` = (distance to the nearest wrong singleton − distance to the correct singleton) / ‖E_correct‖, and the
  fraction of rows with positive margin (= nearest-singleton accuracy);
- `amplification`: for the hop's input s with error e = s − f(Y_{t−1}),
  ‖P(ρ, s) − P(ρ, f(Y_{t−1}))‖ / ‖e‖, median over rows (from hop 2; hop 1 has no input error);
- retrieval (chance 1/48), probe micro F1, exact rows.

Seeds 516–519 (fresh). Two arms × four seeds = 8 fits, each training both predictors and two cleanup maps.

## Readings (fixed before the run)

Per level-1 arm, F1 seed means at hop 8, `seen` chains unless stated. Every reading needs `fits` for the predictors it
uses (training retrieval ≥ 0.95 and F1 ≥ 0.90 in 3 of 4 seeds).

For each method — `rollout` (rollout predictor, `none`), `cleanup` (base predictor, `cleanup`), `rollout_cleanup`
(rollout predictor, `cleanup`):
- `<method> stabilizes`: F1 ≥ 0.80 and ≥ base `none` + 0.20, with gain > 0.10 in 3 of 4 seeds.
- `<method> matches decode`: F1 ≥ the same predictor's `decode` F1 − 0.05.
- `<method> generalizes`: `unseen` F1 ≥ 0.80.
- `<method> contracting`: mean over seeds and hops 2–8 of the median amplification < 1 (descriptive).

Also: `rollout costs single hops`: mean map training F1 of `rollout` below `base` by more than 0.02.

`nearest` has no reading; it is the diagnostic baseline.

**Expected [hypothesis].** For `mlp`: `cleanup stabilizes`, `matches decode` and `generalizes`. `rollout` raises depth
2 strongly but leaves drift beyond depth 4; not `stabilizes` at hop 8. `nearest` ≈ `decode`. For `lin` (per-hop map
accuracy about 0.90): every method is bounded by per-hop error, so none reaches 0.80 at hop 8.

## Selection record

Nothing tuned. One smoke run (seed 516, 300 updates per stage) checked the pipeline. Its base `mlp` `none`
reads at the untrained state were printed (amplification 0.9–1.3, margin turning negative at hop 2) and chose nothing.
Cost: `reports/set-stability-v1-smoke-runtime.json` (38 CPU s).

## Scaling

- **Rollout training**: each update adds one two-step rollout over the trained pairs, O(pairs × n) predictor calls;
  all pairs of R relations is R², so a scalable version samples pairs. Longer rollouts multiply by depth and
  backpropagate through it.
- **Cleanup map**: O(h d + h²) parameters, independent of entities and relations; one extra call per hop at use. Its
  training set is the one-step predictions (R × n rows), linear in facts.
- **`nearest`**: O(n d) per hop and only valid for single answers; `decode`: probe O(h(d + n)) plus re-embedding.
- **Not surviving scale-up**: full-batch training, all-pairs rollouts, one fixture of permutations.

## Computation

`reports/set-stability-v1-runtime.json`: per predictor, CPU and wall seconds for level 1 with probe, cleanup training
and reads; updates; peak RSS.
