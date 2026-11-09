# Set operator scaling v1

**Contract frozen 2026-11-09 before smoke or main training**, on the user's approval; drafted and revised the same day after [review](set-operators-scaling-v1-review.md). Follows
[set operators v1](set-operators-v1-results.md) on the user's choice (2026-11-09) of candidate 1: measure how the
code dimension d must grow with the entity count n, and train longer at d = 32 to tell under-training from the
limit of the recipe. Dense testbed only; one arm family; no truth routes, walker or rule discovery.

**Scope.** This measures the dimension **this training recipe** needs at stated training budgets, with controls for
the recipe's known n-dependent effects. It is not a measurement of representational capacity, and it makes no
claim about the mechanism (superposition or an entity basis) from growth rates alone.

## Revision after review

| Review finding | Change |
|---|---|
| 1. Copies do not hold set statistics fixed (merge rate under `made-in` 9.7% at s = 1, 1.2% at s = 8) | Training and gated evaluation sets are drawn from a **window** matched to the s = 1 fixture (one copy; matched subtrees and blocks in grown). Sets drawn over the whole class (**mixed**) are reported separately. Merge rate, image sizes and multiplicities of training sets measured per fixture. |
| 2. Convergence check monitors only single-hop F1, is pooled, and skips s = 8 | Learning curves track **every gate check** on a probe; "still improving" is defined on the gate-limiting check, **per scale**. **Boundary extension** at every scale: the two grid points bracketing d\* are rerun at T_ext = max(64,000, 16,000·s), all four seeds. |
| 3. n changes the objective (positive share of BCE, per-entity exposure) | **Fixed-share loss** control at the bracket points (negatives reweighted so positive and negative shares match s = 1). T_ext ≥ 16,000·s matches per-entity exposure. Scope restricted to the recipe. |
| 4. Mismatched grids and seeds; the training-length claim overreached | Every control runs at the same grid points and seeds as the arm it is compared with. Restricted-grid d\* and censoring defined. The d = 32 question is answered by d = 32's own result at matched seeds. |
| 5. Mean cosine compared with a bound on the maximum | Replaced by RMS cosine against the frame bound and maximum against the coherence bound, measured on v1's checkpoints. The optimal-spreading claim is withdrawn. |
| 6. Decision table inferred mechanisms; ignored grid uncertainty | The verdict is on **empirical growth over the tested range**, with intervals from the grid brackets. Mechanism claims removed; geometry reads are descriptive. |

## Background

Set operators v1, n = 86, every edge taught, no combination taught:

- `bank-set-map-linear` passes every gate at d = 128 (4 of 4 seeds) and d = 64 (3 of 4; the fourth misses held-out
  2-hop F1 by 0.004). It uses set code `c(S) = Σ x_b`, a linear hop through a K = 4 shared bank, and a membership
  loss plus a mapping loss to the target set code;
- at d = 32 it composes at 0.78–0.89 but fails acquisition (single-hop set F1 0.77); d = 16 fails;
- free matrices match the bank at d = 32. The MLP cleanup, `set-score` and `set-self` are weaker.

**Code geometry at v1's checkpoints** (measured 2026-11-09 for this revision; four seeds). For n unit vectors in
d < n dimensions, both the RMS and the maximum off-diagonal cosine are at least √((n−d)/(d(n−1))) **[derived:
frame-potential and Welch bounds]**.

| d | RMS cosine | Bound | Gaussian random RMS | Max cosine |
|---|---|---|---|---|
| 32 | 0.156–0.159 | 0.141 | 0.175 | 0.93–0.95 |
| 64 | 0.084–0.087 | 0.064 | 0.127 | 0.80–0.90 |
| 128 | 0.073–0.080 | 0 (d ≥ n) | 0.090 | 0.61–0.75 |

The codes are not evenly spread. The most correlated pairs (seed 450, d = 64) are sibling objects, which have the
same owner and place and so behave identically except for identity, and sibling leaf people. Only 0.9% of pairs
exceed 0.3. The codes carry structure. Whether passing needs d close to n cannot be read from one fixture size.

**Training length.** At d = 32 the training loss was still falling at 4,000 updates (seed 450: 0.25 at 1,600, 0.17
at 3,200, 0.13 at 4,000); d = 64 had flattened (0.105 → 0.089).

## Questions

1. **Training length.** At n = 86, does d = 32 pass when trained 4× or 16× longer, at matched seeds?
2. **Growth.** How does the smallest passing d (d\*) of this recipe grow with n when the fixture grows (a) by
   **copies** of the same structure and (b) by **growing** the structures themselves, with set statistics matched?
3. **Below n.** At the largest fixture (n ≈ 700), does any d ≤ n/4 pass every gate?
4. **Robustness of the growth reading.** Does d\* move under longer, exposure-matched training, under a loss whose
   positive share does not shrink with n, or with free matrices instead of the bank?

## Theory: what is possible [derived]

These sketches say what a linear set code *could* do, as context for the predictions. They do not say training
finds it, and the outcome will not be read as evidence for any of them.

- **Readout of superposed codes.** Score `x_bᵀ c(S) + β` for |S| = k with random unit codes: each non-member gets
  crosstalk with variance about k/d. A fixed threshold that separates members from all n − k non-members by a
  constant margin needs d on the order of k·log n.
- **Copies admit a code that grows sublinearly for the structured relations.** Give a copy-c entity with
  within-copy role w the code `x = e_c ⊗ u_w`, and set `M_r = I ⊗ R_r`. Then `M_r x = e_c ⊗ R_r u_w` holds for any
  copy keys e_c, superposed ones included; only the readout's crosstalk between copies remains. This is a
  tensor-product representation. It ignores the K = 4 bank limit and the count accumulation of set codes.
- **`likes`** is random across copies and has no such construction. It is reported separately and is outside every
  gate, as in v1.
- **Grown structures:** no sublinear construction is claimed.
- **Sign rank** (single-edge scoring) can be far below n for regular relations (Bouchard et al. 2015). The set hop
  with a mapping loss asks for more, so this is context.

## Fixtures

Scale s ∈ {1, 2, 4, 8}. At s = 1 both families equal the v1 fixture exactly (asserted in the runner). Relations,
domain and range classes, composition types, strata labels (`TRAIN2` adjacency labels kept for reporting only) and
the boolean oracle are as in v1. Classes are contiguous: people, then objects, places, positions.

| Family | People | Objects | Places | Positions | n at s = 1, 2, 4, 8 |
|---|---|---|---|---|---|
| **copies** | 2s binary trees of depth 3 | 2 per leaf | `made-in` 4 objects per place | s separate 16-cycles | 86, 172, 344, 688 |
| **grown** | 2 binary trees of depth L = 3 + log₂ s | 2 per leaf | 4 objects per place | one cycle of 16s | 86, 174, 350, 702 |

**`likes`** (both families): people × objects with probability 0.1/s, so the expected out-degree stays 3.2. It is
drawn from split seed 2031, so at s = 1 it is v1's matrix.

### Set sampling (review finding 1)

**Windowed sets**, used in training and in every gated evaluation: a set for a relation is drawn uniformly from a
**window** of the relation's domain class, the same size and shape as that class at s = 1, chosen uniformly at
random per set.

| Class | copies window | grown window |
|---|---|---|
| people (30) | the people of one copy (two depth-3 trees) | two distinct depth-3 subtrees rooted at level L − 3 (each identical to a v1 tree; their roots have parents when s > 1) |
| objects (32) | one copy's objects | 32 consecutive objects starting at a multiple of 4 (8 whole places) |
| places (8) | one copy's places | 8 consecutive places |
| positions (16) | one copy's cycle | 16 consecutive positions on the cycle (any offset) |

In copies, windowed sets reproduce s = 1 set statistics exactly **[derived]**. In grown they match them closely
but not exactly: subtree roots gain a parent outside the window, and `flip` images of a window leave it. At s = 1 a
window is the whole class in both families, so windowed sampling equals v1's.

**Mixed sets** are drawn uniformly from the whole class, as in the draft. They are evaluated (acquisition and set
chains, same counts) and **reported separately, never gated**. They are out of the training distribution when
s > 1.

**Set statistics read.** Per fixture, on 10,000 training-distribution sets per relation and on the evaluation sets,
windowed and mixed: the fraction of sets whose image has a merge (some answer reached from two members), mean
|r(S)|/|S| and the maximum path multiplicity.

**Evaluation sets** as in v1 (evaluation seed 2032; 30 per size stratum {0}, 1, 2–8, 9–16; per relation for
acquisition; per held-out length-2 and length-3 type for set chains), drawn per fixture for each sampling kind.
A 9–16 set in a windowed class smaller than the size uses the whole window. Overlap with training sets is recorded.
Singleton chains use every start in the first relation's domain, so their query count grows with n.

## Model and recipe

As v1's `bank-set-map-linear`:

- entity table X (n × d), β, and a K = 4 shared bank;
- hop `h_r(v) = M_r v`; membership `x_bᵀ v + β`, threshold 0;
- per query, loss = (1/n)·Σ over all n candidates of BCE + ‖h_r(c(S)) − sg(c(r(S)))‖²/d;
- input sizes uniform in 0–8; initialization, Adam at lr 1e-3 and batch 64 as v1.

Hops are computed grouped by relation (`v Mᵣᵀ` per relation group) rather than by gathering a d × d matrix per
query. The arithmetic is the same; only the rounding order differs.

**Fixed-share loss (control, group E).** The BCE term becomes (1/86)·[Σ_pos ℓ + ((86 − 1)/(n − 1))·Σ_neg ℓ]. When
r(S) is small this keeps the positive and negative shares of the BCE term, and the BCE-to-mapping balance, at their
s = 1 values. At s = 1 it equals the recipe.

Not carried over: `edge`, `set-score`, `set-self`, the MLP cleanup (weaker or drifting in v1).

## Arms and grids

**d grid**, half-octave steps: 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, up to 1.5 n at each scale
(s = 1: 16–128; s = 2: 16–256; s = 4 and 8: 16–512). Points with d ≥ n are run for continuity and marked; they
never count as passing below n. Seeds 450–453 in every group.

**Stage 1** (fixed in advance):

| Group | Fixtures | d | T (updates) | Fits |
|---|---|---|---|---|
| **A. grid** (main) | both families, s ∈ {1, 2, 4, 8}; s = 1 shared | full grid | 16,000 | 4 × (7 + 2 × 31) = 276 |
| **B. training length** | s = 1 | 24, 32, 48, 64 | 4,000 and 64,000 (16,000 from A) | 32 |
| **X. exact construction** (untrained check) | both families, all s | d = n | — | 7 |

**Stage 2** (points set by stage 1 results through a rule fixed now, run by the same command). For each family
and scale, the **bracket** is the pair (d_lo, d_hi): d_hi is group A's d\*, and d_lo is the grid point below it.
If d\* is the smallest grid point, the bracket is that point alone. If nothing passes, the bracket is the two
largest grid points below n.

| Group | Fixtures | d | T | Fits (at most) |
|---|---|---|---|---|
| **C. boundary extension** | each of the 7 fixtures | bracket | T_ext = max(64,000, 16,000·s): 64,000 for s ≤ 4, 128,000 at s = 8 | 56 |
| **D. free control** | each of the 7 fixtures | bracket | 16,000 | 56 |
| **E. fixed-share loss** | the 6 fixtures with s > 1 | bracket | 16,000 | 48 |

Runs already in another group (same fixture, d, T, seed and recipe, e.g. group C at s = 1 inside group B) are
computed once and reused. T_ext gives each entity at least as many input appearances as s = 1 gets at 16,000
updates (16,000·s), so group C covers exposure as well as convergence.

## Measures

As v1 for this arm, per fixture and sampling kind:

- acquisition: canonical decoding and single-hop sets by size stratum;
- singleton chains at lengths 1–4: latent free-running, teacher-forced and entity-set readouts;
- set chains at sizes 2–8 and 9–16;
- order, identity and empty rejection;
- best-threshold F1 (oracle-assisted);
- mapping residual at hops 1–3;
- β and margins;
- fixture reads: intermediate set sizes and path multiplicity per stratum.

Added:

- **Gate learning curves (review finding 2).** Every T/8 updates, every gate check (acquisition single-hop F1 and
  empty-input rejection; held-out 2-hop F1; lengths 3 and 4 F1 and empty rejection per stratum; order; identity;
  set-chain F1) is computed on a fixed probe (evaluation seed 2033): for singleton chains, up to 24 starts per type;
  10 windowed sets per held-out length-2 type at sizes 2–8; the acquisition sets of sizes 0–8.
  - The **limiting margin** is the smallest value − threshold over the checks.
  - A fit is **still improving** if its limiting margin rose by more than 0.01 over the last quarter, or any check
    changed pass status in the last quarter.
- **Code geometry (review finding 5).**
  - Off-diagonal cosine: RMS against the frame bound √((n−d)/(d(n−1))); maximum against the same coherence bound;
    mean.
  - Gaussian random codes (seed 0) of the same n and d, as a reference.
  - Fraction of pairs above 0.3.
  - Mean cosine of behavioural twin pairs (identical in- and out-neighbour sets under every structured relation)
    against all other pairs.
  - Participation ratio (Σλ)²/Σλ² of the code covariance, and code norms.

  All descriptive.
- **Cost reads per scale** (descriptive): multiply-adds per hop at d\* for the set code (d²), cached edge scores
  (|S|·n) and sparse traversal (Σ_{a∈S} deg a), at the evaluation set sizes.

### d\* and censoring (review finding 4)

For a condition (family, scale, T, recipe, operator kind) and a set G of grid points run with all four seeds:

- **d\*_G** is the smallest d ∈ G at which the seed mean passes the acquisition precondition, the composition gate
  and the set-chain gate (v1's definitions, windowed sets), provided every larger d in G also passes.
- Also reported: the first passing d when passing is not monotone, and the version that requires at least 3 of 4
  seeds to pass.
- **Censoring:** if nothing in G passes, d\* > max G; if everything passes, d\* ≤ min G.
- The true threshold is taken to lie in the **bracket** (next grid point below d\*_G, d\*_G].

Conditions are compared **only at shared grid points and seeds**, by pass or fail at each point; d\* values on
different G are never compared directly. Groups C, D and E are therefore read as pass or fail at d_lo and d_hi
against group A at the same points.

### Growth (review finding 6)

Per family, from group A's brackets:

- The **endpoint growth interval** [b_lo, b_hi] runs from log(d_lo(8)/d_hi(1)) / log(n(8)/n(1)) to
  log(d_hi(8)/d_lo(1)) / log(n(8)/n(1)), widened for censoring.
- Also the least-squares slope of log d\* on log n over the four scales (a point summary).
- And d\*(s = 8)/n.

## Predictions

**[hypothesis]** unless tagged.

- The exact construction scores 1.00 on every read at every scale **[derived]**; otherwise it is an
  implementation error.
- Copies, windowed sets at s = 1 statistics: the set statistics read is identical across s **[derived]**.
- Group B: d = 32 passes acquisition at 64,000 updates; d = 24 does not.
- Copies grow more slowly than grown (smaller b).
- Groups C and E move d\* by at most one grid step at most scales; the free control matches the bank.
- Mixed sets score at or above windowed sets at s > 1 (fewer merges).

## Decision rule

**Validity.** If the exact construction scores below 1.00 anywhere, nothing is read. A family and scale whose group
A bracket fits are **still improving** in two or more of four seeds at either point, or whose bracket moves in
group C (d_lo passes at T_ext), is marked **budget-limited**. Its 16,000-update d\* is then an upper bound on what
the recipe reaches with more training, and the growth interval is reported for both budgets: 16,000, and T_ext
where known, the latter as a bound since points below d_lo are not run.

**Training length (group B).** v1's d = 32 shortfall is attributed to training length if and only if d = 32 passes
the acquisition precondition at 16,000 or 64,000 updates (seed mean, seeds 450–453). Composition gates at d = 32
are reported alongside. If single-hop F1 at d = 32 stays below 0.95 at 64,000 and is not still improving, the limit
holds under this recipe at lr 1e-3. Optimization and capacity are not separated.

**Growth (group A, per family), on the endpoint interval:**

| Outcome | Stated as | Next step proposed to the user |
|---|---|---|
| b_hi < 0.75 and d\*(s = 8) ≤ n/4 | Over n = 86–700, this recipe's needed dimension grew clearly slower than n and ended well below it | Integration into the dual-route testbed, or rule discovery |
| b_hi < 0.75, d\*(s = 8) > n/4 | Slower than n over this range, but not yet far below it | Larger fixtures, or integration with the gap stated |
| b_lo ≥ 0.75 | Close to proportional to n or faster over this range | Keep entity-level hops for the logic line; or a separate study of code structure |
| Interval straddles 0.75 | Undetermined at this resolution | Larger fixtures or a finer grid near the brackets |
| Copies and grown in different rows | Growth depends on whether structure repeats | The user decides which case is realistic |

**Robustness (groups C, D, E).** At matched points and seeds:

- if group E passes at d_lo where group A fails, at two or more scales of a family, the loss share contributes to
  the growth and is reported with it;
- the same rule for group D means the K = 4 bank binds at scale, and the bank result is a lower bound on linear set
  codes;
- for group C, it means the budget-limited marking above.

No growth outcome is read as evidence for superposition or for an entity basis. Geometry and twin reads are
reported as description. A mechanism claim would need an intervention study, contracted separately.

Every next step is the user's decision and is contracted separately.

## Relation to the intuition + logic thread

- A set code is worth carrying between hops in the logic route only if its dimension grows clearly slower than
  the number of candidates; otherwise entity-level hops (exact in v1) or a beam remain the carrier.
- The mixed-set read shows whether sets spanning unrelated parts of the world (one copy's people with another's)
  work when training never showed them.
- Answer multiplicity remains separate from logic's unknown, as in set operators v1.

## Prior work

Searches 2026-11-09:

- "Bouchard Singh Trouillon approximate reasoning capabilities low-rank vector spaces";
- "Toy Models of Superposition Elhage 2022 arxiv";
- "knowledge graph embedding dimension sign rank lower bound expressiveness bilinear";
- "Plate holographic reduced representations capacity superposition dimension number of items".

Abstracts were fetched for arXiv 2506.22271 and 2402.06662, and the first page of Bouchard et al. was read. Earlier
sources are in [set operators v1](set-operators-v1.md).

- **[read: abstract and introduction]** [Bouchard, Singh, Trouillon 2015](https://cdn.aaai.org/ocs/10257/10257-45209-1-PB.pdf):
  - *Shown:* sign rank, not rank, measures what thresholded low-dimensional embeddings represent. It is low for
    transitive, permutation and sequential relations and high for random ones. Logistic loss tracks it, and
    embedding size can grow sublinearly in the number of entities.
  - *Setting:* single-edge link prediction.
  - *Hypothesis drawn:* structured relations should need less dimension than `likes`.
- **[abstract]** [Badreddine, van Krieken, Serafini 2025](https://arxiv.org/abs/2506.22271): a linear output layer
  over many entities is a rank bottleneck for embedding-based link prediction, and the necessary dimension bounds
  grow with graph size and connectivity. **[search excerpt; not read]** It also gives a sufficient
  sign-reconstruction dimension of 2c⁺ + 1, with c⁺ the maximum out-degree. Our final read `x_bᵀ v + β` is such a
  layer, so these bounds bear on the read, not on the hop.
- **[abstract]** [Lee, Zhang, Kondor 2024](https://arxiv.org/abs/2402.06662): sign-rank limits of inner-product
  graph decoders. Context for the same read.
- **[abstract]** [Elhage et al. 2022, Toy Models of Superposition](https://arxiv.org/abs/2209.10652): small ReLU
  networks store more sparse features than dimensions, and compute in superposition, depending on sparsity.
  Different setting: our hop is linear, and the "features" are entities in sets of at most 16.
- **[search excerpt; not read]** Plate's HRR capacity, from secondary descriptions: the width of a superposition
  grows with the number of items in it, while the vocabulary can grow exponentially in dimension. **[analogy]** for
  the k·log n sketch.
- **[familiar]** Tensor product representations (Smolensky 1990); compressed sensing and Bloom filters (sets of k
  of n items in O(k log(n/k)) measurements or bits). Our read is a single linear threshold, so these are context.
- **[derived]** Frame-potential and Welch bounds on RMS and maximum cosine of n unit vectors in d dimensions.
- **Known failure modes, and their handling here:**
  - under-training mistaken for a dimension limit: gate curves, groups B and C;
  - loss-share and exposure effects of n: groups C and E;
  - bank restriction: group D;
  - changed set statistics: windowed sampling and the statistics read;
  - the d ≥ n regime counted as success: marked and excluded;
  - mechanism inferred from growth rates: excluded by rule.
- **What this adds:** a measured growth curve of the dimension a learned linear set-code recipe needs to compose
  untaught chains, with repeated and non-repeated structure separated and set statistics matched. No benchmark
  claim.

## Scaling

This study is itself the scaling measurement.

- **Set code:** per hop and query, d², independent of n and of the set size; the final membership read costs n·d.
- **Entity-level alternatives:** |S|·n per hop with cached edge scores (n² storage per relation), or Σ deg with
  sparse traversal.
- **Comparison:** at fixed set sizes, the set code is cheaper per hop only when d² < |S|·n, so its advantage
  depends on how d\* grows. The cost reads report all three numbers at each scale and decide nothing alone.

## Computation contract

n ≤ 702, R = 8, K = 4, d ≤ 512, B = 64, T ≤ 128,000, hops ≤ 4 in tests, training sets ≤ 8, test sets ≤ 16,
float32, CPU, one thread per worker.

| Item | Storage | Time per update |
|---|---|---|
| entities, bank, coefficients, β | n·d + K·d² + R·K + 1 | forming M_r: R·K·d² |
| free operators (group D) | R·d² | |
| hop (grouped by relation) | | B·d² |
| scoring (BCE over n) | | B·n·d |
| mapping loss | | B·d plus Σ\|r(S)\|·d |
| set images | dense R·n² adjacency (float) | B·n² per update (dense product) |
| Adam | 2× parameters; gradients 1× | |
| gate curve probe | | 8 per fit; up to 24 starts per type × 180 types × ≤ 4 hops × d² |
| evaluation | edge table R·n² floats | Σ_types starts × hops × d², plus n·d per query; windowed and mixed |
| oracle per fixture | R·n² bits | path types × hops × n² products |

**Measured for this revision** (one thread; grouped hop, BCE, mapping loss, Adam; synthetic data): 1.6 ms per
update at n = 86 and d = 32; 2.1 ms at n = 86, d = 128; 6.3 ms at n = 344, d = 256; 10 ms at n = 700, d = 256; 34 ms
at n = 700, d = 512.

From those figures (estimates):

- group A: about 9 CPU-hours;
- group B: about 1;
- stage 2: 3–20, depending on where the brackets fall (128,000 updates at d = 512 and s = 8 is about 70 minutes per
  fit);
- evaluation and probes add perhaps a third.

In total about 15–40 CPU-hours: about 4–10 hours wall on 5 workers. Peak under 2 GiB per worker. The smoke run
times the largest fixture before the main run. The run is durable and resumable per fit.

Runtime JSON separate from the deterministic scientific JSON, with v1's fields:

- hashes of the contract, the runner and the v1 runners; revision and dirty status; command; seeds;
- hardware and library versions; BLAS and threads;
- wall and CPU by phase: fixture and oracle generation, training, gate probes, evaluation by readout and sampling
  kind, set chains, report, smoke;
- total worker CPU and peak RSS;
- updates, distinct supervised queries, generated set targets, candidate labels, exposures, candidates scored;
- parameter, optimizer and checkpoint bytes.

Unavailable values are null with a reason. No tuning or selection is run; stage 2 points come from the fixed
bracket rule.

## Runner and commands

Runner `experiments/set_scaling.py`, with parametrized fixtures and windowed sampling (asserting that s = 1 equals
v1's graph and that windowed sampling at s = 1 equals v1's sampling), and v1's evaluation code generalized to any n.
Stage 2 starts automatically when stage 1 is complete.

The smoke run checks mechanics and times the largest fixture. It writes separate files, and covers:

- seed 450, 200 updates;
- s ∈ {1, 8} in both families at d ∈ {32, 512};
- group B at d = 32;
- the exact construction at every scale;
- one stage 2 point per group at s = 8, with brackets forced.

    EV_SMOKE=1 EV_WORKERS=5 .venv/bin/python -m experiments.set_scaling
    EV_WORKERS=5 .venv/bin/python -m experiments.set_scaling

Results go in `docs/set-operators-scaling-v1-results.md` to keep this contract's hash.
