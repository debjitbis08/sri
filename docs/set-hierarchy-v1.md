# Set hierarchy v1: a coarse level in its own latent space for long chains (contract)

2026-11-24. Frozen when committed with `experiments/set_hierarchy.py`. Asked by the user on 2026-11-24 ("Yes, write
the contract and run it") after the discussion recorded in
[JEPA notes, hierarchical JEPA and long horizons](jepa-prior-work.md#hierarchical-jepa-and-long-horizons-2026-11-24-discussion).
Design choices are mine.

## Question

Long chains are where the line fails (rule application v1, chain degradation in the set-operator line). Hierarchical
JEPA handles long horizons with a coarse level that predicts several fine steps at once in its own latent space.

1. Does a coarse level, trained only on the fine level's own two-hop answers (no told chains), keep chains of depth
   4–8 right where the fine level's latent rollout drifts?
2. Does its own latent space matter, against the same coarse predictor in the fine level's space (H-JEPA against
   HWM's shared space)?
3. Does it reach what discrete cleanup between hops gives, without decoding?
4. Does it work for pairs of steps it was never trained on?

## Prior work

Shared survey: [JEPA notes](jepa-prior-work.md), including the hierarchy section (search excerpts only).

- **Coarse level in its own space** is the H-JEPA design ([arXiv 2610.06805](https://arxiv.org/abs/2610.06805):
  each level predicts in its own latent space at a coarser stride) **[search excerpt]**. `macro-shared` is the HWM
  arrangement (levels share one latent space) **[search excerpt]**. Inspired by, not a test of, either: no planning,
  no actions, a fixed two-step stride.
- **Training the coarse level on the fine level's rollouts** is self-distillation of a multi-step model, related to
  temporal abstraction by options and to Dyna-style learning from model rollouts **[familiar]**; in this program it is
  replay-driven consolidation (user, 2026-10-30) with no stored experience other than the fine model itself.
- **[read: local]** [Set-space JEPA v1](set-jepa-v1-results.md): `struct-lin` composes two hops in latent space
  (F1 0.84) and cleanup adds 0.06; the same space with an MLP predictor fails on set-valued intermediates (0.35),
  because the predictor only ever saw singleton inputs. [Relation composition v1](relation-compose-v1-results.md): a
  composition is not reachable as one code in the same relation code space.
- **What theory predicts [derived].**
  - Here every chain relation is a permutation, so every intermediate is a singleton. The `mlp` predictor's input stays
    on its training distribution, and the set-jepa v1 failure mechanism is absent. Drift is then only the accumulation
    of per-hop error.
  - Per-hop error compounds in `flat` (L calls); `macro-*` makes L/2 calls, each trained to the fine level's cleaned
    two-hop answer, so its targets carry that answer's error. Hierarchy can at best match `flat-cleanup` up to the
    fine level's two-hop accuracy; it cannot exceed what level 1 knows.
  - With a linear level 1, an exact macro operator exists in the shared space (the product of two hop operators), but
    the macro predictor here is an MLP for both spaces, so this is not used.
- **Known failure modes.** Coarse predictions that are slightly wrong compound without correction (no MPC-style
  replanning here). A self-trained level inherits its teacher's errors (self-distillation). The coarse level's
  stride is fixed at two.
- **Cheaper alternatives.** `flat-cleanup` (decode and re-embed every hop) is the line's established repair and is
  read beside the hierarchy. For a linear level 1, multiplying operators is cheaper still; not run (see above).
- **What the study adds.** A direct read of whether a self-trained coarse level in its own space reduces drift on
  long chains compared with flat latent rollout and with the shared-space variant, at matched training data. Nothing
  new as a method.

## Setup

**World** (from the seed): n = 48 entities with hidden ±1 features (P = 8). 16 base family relations at density 0.2
(as set-jepa v1). 12 **map** relations: for W standard normal, the permutation that maximizes Σ_i z_iᵀ W z_π(i)
(linear assignment), so each source has exactly one answer and the map is structured by the hidden features. 28
training relations. Of the 144 ordered map pairs (a, b), 36 are held out at random; 108 train the coarse level.
Chains: for each depth L ∈ {2, 4, 6, 8}, 16 chains of L/2 pairs drawn from the training pairs (`seen`) and 16 from the
held-out pairs (`unseen`).

**Level 1** (fine): set-jepa v1's `struct` space (f(x) = x E, d = 32) with predictor `lin` (Σ_k ρ_k B_k) or `mlp`;
code size K = 28 (one per training relation, set-jepa v1's choice). Training, loss (25 / 25 / 1 VICReg weighting,
size-weighted rows), optimizer and 4,000 updates as set-jepa v1. Then frozen; membership probe as set-jepa v1.

**Self-generated targets.** For each training pair (a, b) and source i: level 1's cleaned two-hop answer
x₂ = probe(P(ρ_b, f(probe(P(ρ_a, f({i}))) > 0))) > 0. No told chain is used. Its exactness against the true
composition is recorded.

**Level 2** (coarse), trained with level 1 frozen, 4,000 full-batch updates, Adam 3 · 10⁻³, cosine decay:
- `macro-own`: encoder Φ (MLP d → 128 → d) into its own space; macro predictor Q([ρ_a; ρ_b; s]) (MLP, 2 hidden layers
  of 128) trained so that Q([ρ_a; ρ_b], Φ(f({i}))) ≈ Φ(f(x₂)); loss 25 · invariance + 25 · variance + 1 · covariance
  over Φ's outputs. A second membership probe is fitted on Φ(f(·)) of training sets, self targets and singletons.
- `macro-shared`: Φ = identity (level 1's space), the same Q architecture and invariance loss; read with level 1's
  probe.

**Reads** per chain (r₁ … r_L):
- `flat`: L level-1 predictions in latent space.
- `flat-cleanup`: as `flat`, decoding (probe > 0) and re-embedding after every hop but the last.
- `macro-shared`, `macro-own`: L/2 macro steps in the respective space.
Measures: retrieval (nearest among the 48 rows' true answers embedded in the read space; chance 1/48), probe micro
F1, and exact rows (probe output equals the true answer set). Seed means over 16 chains per depth and pool.

Seeds 512–515 (fresh). Two level-1 arms × 4 seeds = 8 fits, each with two coarse levels.

## Readings (fixed before the run)

Per level-1 arm, F1 seed means at depth 8:

- `fits`: level-1 training retrieval ≥ 0.95 and F1 ≥ 0.90 in 3 of 4 seeds. `macro fits`: `macro-own` retrieval on its
  training targets ≥ 0.95 in 3 of 4 seeds. The readings below need both.
- `flat holds`: `flat` ≥ 0.80 (if so, there is little drift for a hierarchy to fix).
- `hierarchy helps`: `macro-own` − `flat` ≥ 0.10, > 0.05 in 3 of 4 seeds, and `macro-own` ≥ `flat` at depth 4.
- `own space matters`: `macro-own` − `macro-shared` ≥ 0.10, > 0.05 in 3 of 4 seeds.
- `reaches cleanup`: `macro-own` ≥ `flat-cleanup` − 0.05.
- `macro generalizes`: `unseen` `macro-own` ≥ 0.80 and ≥ `seen` `macro-own` − 0.10.

**Expected [hypothesis].** `mlp` level 1 fits maps almost exactly, so `flat holds` for `mlp` and the hierarchy has
little to fix there. For `lin` (map training F1 about 0.91 on the probe seed) `flat` drifts; `macro-own` is above
`flat` but below `flat-cleanup`. No prediction for `own space matters` or `macro generalizes`.

## Selection record

Before freezing, seed 512: a level-1 probe (training reads only) at the settings above: `struct-lin` training F1 0.95,
maps 0.91; `struct-mlp` 1.00, maps 1.00; both meet `fits`. Nothing was changed. One smoke run (300 updates per level)
checked the pipeline. Its chain reads were printed only as readings at the untrained smoke state and chose nothing.
Costs: `reports/set-hierarchy-v1-probe-runtime.json` (45 CPU s), `-smoke-runtime.json` (55 CPU s).

## Scaling

- **Storage.** Level 1 as set-jepa v1 with K = R (does not scale; see there). Level 2: Φ O(h d), Q O(h(2K + d) + h²),
  independent of entities and relations except through the code size.
- **Compute per chain of depth L.** `flat` L predictor calls; `flat-cleanup` L calls plus L − 1 probe calls O(h(d + n))
  and re-embeddings O(n d); `macro-*` L/2 calls plus one encoder call. A coarse level halves calls per level, so
  m levels of stride 2 make L / 2ᵐ calls.
- **Training data for level 2** grows as (pairs) × n; all pairs of R relations is R², which does not scale; sampled
  pairs (as the held-out pool tests) would.
- **What would not survive scale-up.** Full-batch training, all-pairs self targets, retrieval over all n rows.

## Computation

`reports/set-hierarchy-v1-runtime.json`: wall and CPU seconds for level 1, level 2 (self targets, both coarse levels,
second probe) and reads; updates per level; peak RSS.
