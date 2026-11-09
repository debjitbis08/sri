# Set operator scaling v1

**Draft 2026-11-09, not frozen.** Follows [set operators v1](set-operators-v1-results.md) on the user's choice
(2026-11-09) of candidate 1: measure how the code dimension d must grow with the entity count n, and train longer
at d = 32 to tell under-training from capacity. Dense testbed only; one arm family; no truth routes, walker or rule
discovery.

## Background

Set operators v1, n = 86, every edge taught, no combination taught:

- `bank-set-map-linear` (set code `c(S) = Σ x_b`, linear hop through a K = 4 shared bank, membership loss plus
  the mapping loss to the target set code) passes every gate at d = 128 (4 of 4 seeds) and d = 64 (3 of 4; the
  fourth misses held-out 2-hop F1 by 0.004);
- at d = 32 it composes at 0.78–0.89 but fails acquisition (single-hop set F1 0.77); d = 16 fails;
- free matrices match the bank at d = 32; the MLP cleanup, `set-score` and `set-self` are weaker.

Two things leave the result's meaning open:

1. **d = 64 may be near enumeration.** Mean absolute off-diagonal cosine of the codes at d = 64 is 0.058. The Welch
   bound on the *largest* absolute cosine of 86 unit vectors in 64 dimensions is √((n−d)/(d(n−1))) = 0.064
   **[derived]**, and Gaussian random codes give a mean near √(2/(πd)) = 0.10 **[derived]**. The learned codes are
   spread about as evenly as 86 vectors in 64 dimensions can be. One fixture size cannot say whether passing
   needs d close to n.
2. **d = 32 may be under-trained.** Its training loss was still falling at 4,000 updates (seed 450: 0.25 at 1,600,
   0.17 at 3,200, 0.13 at 4,000), while d = 64 had flattened (0.105 → 0.089).

## Questions

1. **Training length.** At n = 86, does the smallest passing d fall when training runs 4× or 16× longer?
2. **Growth.** How does the smallest passing d (d\*) grow with n when the fixture grows (a) by **copies** of the
   same structure and (b) by **growing** the structures themselves?
3. **Below n.** At the largest fixture (n ≈ 700), does any d ≤ n/4 pass every gate?

## Theory: what is possible [derived]

The sketches below say what a linear set code *could* do. They do not say training finds it.

- **Readout of superposed codes.** Score `x_bᵀ c(S) + β` for |S| = k with random unit codes: each non-member gets
  crosstalk with variance about k/d. A fixed threshold separating members from all n − k non-members by a
  constant margin needs d on the order of k·log n. That grows with log n, not n.
- **Copies admit a sublinear code for the structured relations.** Let a copy-c entity with within-copy role w
  have code `x = e_c ⊗ u_w`, and let `M_r = I ⊗ R_r`. Then `M_r x = e_c ⊗ R_r u_w` holds exactly for *any* copy
  keys e_c, which can be superposed (random in d_c ≪ s dimensions). Error comes only from readout crosstalk
  between copies, (e_cᵀe_c′)(u_wᵀu_w′), so d_c on the order of log s suffices for fixed set sizes, and
  d ≈ d_w·d_c. This is a tensor-product representation (Smolensky). It needs d_w for one copy, which v1 suggests
  is about 64 learned, so the gain shows only once s is large enough. The sketch also ignores the K = 4 bank
  limit and the merge counts of set codes.
- **`likes` admits no such construction.** It is random across copies and people, so a linear map must fit an
  arbitrary bipartite graph. It is reported separately and is not in any gate, as in v1.
- **Grown structures are less clear.** A longer cycle under `step`/`flip` is a dihedral group action, linear in a
  Fourier basis, but reading out 16s distinct positions needs either about 16s dimensions or crosstalk. Deeper
  trees are not regular in the same way. No sublinear construction is claimed for the grown family.
- **Sign rank.** For single-edge scoring, the sign rank of a relation's adjacency can be far below n for regular
  patterns (Bouchard et al. 2015, **[read: abstract and introduction]**), and a sufficient sign-reconstruction dimension depends on
  maximum out-degree rather than n (Badreddine et al. 2025, **[search excerpt; not read]**). The set code and the
  mapping loss ask for more than sign reconstruction of single edges, so these bounds are context, not
  predictions.

## Fixtures

Scale s ∈ {1, 2, 4, 8}. At s = 1 both families equal the v1 fixture exactly (asserted in the runner). Relations,
domain and range classes, composition types, strata labels (`TRAIN2` adjacency labels kept for reporting) and the
boolean oracle carry over from v1. Classes stay contiguous: all people, then objects, places, positions.

| Family | People | Objects | Places | Positions | n at s = 1, 2, 4, 8 |
|---|---|---|---|---|---|
| **copies** | 2s binary trees of depth 3 | 2 per leaf | `made-in` 4 objects per place | s separate 16-cycles | 86, 172, 344, 688 |
| **grown** | 2 binary trees of depth 3 + log₂ s | 2 per leaf | 4 objects per place | one cycle of 16s | 86, 174, 350, 702 |

- **copies**: s disjoint copies of v1's structured graph. Local structure, intermediate set sizes and path
  multiplicities are identical at every s; only n changes.
- **grown**: one family of larger structures. Path statistics change little (binary branching, 2 objects per
  leaf, 4 per place, cycle neighbours), but no structure repeats.
- **`likes`** (both families): people × objects with probability 0.1/s, so the expected out-degree stays 3.2.
  Drawn from split seed 2031; at s = 1 it is v1's matrix.

**Evaluation sets** as in v1 (evaluation seed 2032; 30 per size stratum {0}, 1, 2–8, 9–16; per relation for
acquisition, per held-out length-2 and length-3 type for set chains), drawn per fixture. Larger classes make
coincidence with training sets rarer; the overlap is recorded. Singleton chains use every start in the first
relation's domain, so their query count grows with n.

## Model and arms

Unchanged from v1's `bank-set-map-linear`: entity table X (n × d), β, K = 4 shared bank, `h_r(v) = M_r v`,
membership `x_bᵀ v + β`, threshold 0; loss = BCE over all n candidates / n + `‖h_r(c(S)) − sg(c(r(S)))‖²/d`.
Input sizes uniform in 0–8 from the relation's domain class. Initialization, Adam, lr 1e-3, batch 64 as v1. Hops are
computed grouped by relation (`v Mᵣᵀ` per relation group) instead of gathering a d × d matrix per query; the
arithmetic is the same, the float rounding order differs.

Not carried over: `edge`, `set-score`, `set-self` and the MLP cleanup (v1 showed them weaker or drifting). The
free-matrix control is kept on a sparse grid to check whether the K = 4 bank binds as n grows.

**d grid**, half-octave steps: 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, restricted to d ≤ 1.5 n
(s = 1: 16–128; s = 2: 16–256; s = 4 and 8: 16–512). Grid points with d ≥ n are run for continuity and marked;
they do not count as passing below n.

| Group | Fixtures | d | T (updates) | Seeds | Fits |
|---|---|---|---|---|---|
| **A. grid** (main) | both families, s ∈ {1, 2, 4, 8}; s = 1 shared | grid | 16,000 | 450–453 | 4 × (7 + 2 × (9 + 11 + 11)) = 276 |
| **B. training length** | s = 1 | 24, 32, 48, 64 | 4,000 and 64,000 (16,000 is in A) | 450–453 | 32 |
| **C. length at scale** (descriptive) | both families, s = 4 | 64, 128, 256 | 64,000 | 450, 451 | 12 |
| **D. free control** | both families, all s; s = 1 shared | 32, 64, 128, 256 (≤ 1.5 n) | 16,000 | 450, 451 | 2 × (3 + 2 × 12) = 54 |
| **E. exact construction** (untrained check) | both families, all s | d = n | — | — | 7 |

Group B's 4,000-update fits at d = 32 and 64 repeat v1's `bank-set-map-linear` recipe. Because of the grouped hop
they are not expected to match bit for bit; both are reported side by side.

## Measures

As v1 for this arm: acquisition (canonical decoding and single-hop sets by size stratum), singleton chains at
lengths 1–4 (latent free-running, teacher-forced, entity-set), set chains (sizes 2–8 and 9–16), order and identity,
empty rejection, best-threshold F1 (oracle-assisted), mapping residual at hops 1–3, β, margins, and the fixture
reads (intermediate set sizes and path multiplicity per stratum), all per fixture.

Added:

- **Learning curve.** Every T/16 updates: training loss and single-hop set F1 on a fixed probe (the 2–8 stratum of
  the acquisition sets, structured relations). **Still improving** = single-hop F1 rises by more than 0.01 over the
  last quarter of training. Reported per fit.
- **Code geometry.** Mean and maximum absolute off-diagonal cosine; the Welch bound √((n−d)/(d(n−1))) for d < n;
  the mean for Gaussian random codes of the same n and d (computed, seed 0); participation ratio
  (Σλ)²/Σλ² of the code covariance as an effective dimension; code norms.
- **Cost reads per scale** (descriptive): multiply-adds per hop for the set code at d\* (d²), for cached edge scores
  (|S|·n) and for sparse traversal (Σ_{a∈S} deg a), at the evaluation set sizes.

**d\*** (per family, scale, T and operator kind): the smallest grid d at which the seed-mean passes the
acquisition precondition, the composition gate and the set-chain gate (v1's definitions, unchanged), and every
larger grid d at that scale passes too. Also reported: the first passing d when passing is not monotone, and the
version requiring at least 3 of 4 seeds to pass. If no grid point passes, d\* is censored ("> largest grid d").

**Growth exponent b** (per family, group A): the least-squares slope of log d\* on log n over the four scales, and
the endpoint slope log(d\*(8)/d\*(1)) / log(n(8)/n(1)). With half-octave d steps over a 3-octave range in n, the
endpoint slope has a resolution of about ±0.17. Censored values give bounds.

## Predictions

**[hypothesis]** unless tagged.

- The exact construction scores 1.00 on every read at every scale **[derived]**; otherwise it is an
  implementation error.
- Group B: d = 32 passes acquisition at 64,000 updates, so v1's d = 32 shortfall was mostly training length; d = 24
  does not pass.
- Copies: d\* grows sublinearly (b ≤ 0.5), because a copy-factored code exists; whether training finds it is the
  question.
- Grown: b is higher than for copies, possibly near-proportional.
- The free control matches the bank at every scale where both run.
- Codes stay near the Welch bound wherever d\* is close to n, and approach the random-code mean where d ≪ n passes.

## Decision rule

**Validity.** If the exact construction scores below 1.00 anywhere, or more than a quarter of group-A fits at
d\* or the grid point below it are **still improving**, the growth reading is reported as provisional
(**training-limited**) and no row below is claimed. Group C bears on the same question at s = 4: if 64,000
updates turn a failing d into a passing one there, b is also called training-limited.

**Training length (group B).** If d\* at s = 1 falls from 4,000 to 64,000 updates, the v1 d = 32 result was
under-training at this recipe. If single-hop F1 at d = 32 stays below 0.95 at 64,000 with no improvement over the
last quarter, the limit holds under this recipe (capacity and optimization at lr 1e-3 are still not separated).

**Growth (group A, per family).**

| Outcome | What it supports | Next step proposed to the user |
|---|---|---|
| b ≤ 0.5 and d\*(s = 8) ≤ n/4 | The learned set code superposes: dimension grows clearly slower than entities on this family | Integration into the dual-route testbed or rule discovery |
| b ≤ 0.5 but d\*(s = 8) > n/4 | Sublinear growth, but not yet far below n at this size | Larger fixture or the integration test, with the gap stated |
| 0.5 < b < 0.75 | Intermediate; not decided at this resolution | Larger fixtures or finer grid |
| b ≥ 0.75 | Near-proportional: under this recipe the set code behaves like a rotated entity basis | Keep entity-level hops for the logic line, or study code structure (factorized or sparse codes) |
| Copies sublinear, grown near-proportional | Learning exploits repeated structure, not superposition in general | Decide whether repeated structure is the realistic case |

A free-control d\* clearly below the bank's (one grid step or more at two or more scales) means the K = 4 bank binds
at scale, and the bank result is reported as a lower bound on what linear set codes can do.

Every next step is the user's decision and is contracted separately.

## Relation to the intuition + logic thread

- If the code superposes, the logic route can carry a fixed-size set code between hops at a cost independent of the
  number of candidates, which is the only reason to prefer it over entity-level hops (exact in v1).
- If it scales like enumeration, entity-level hops (or a beam) remain the right carrier, and set codes return
  only if a structured code is designed.
- Answer multiplicity remains separate from logic's unknown, as in set operators v1.

## Prior work

Searches 2026-11-09: "Bouchard Singh Trouillon approximate reasoning capabilities low-rank vector spaces"; "Toy
Models of Superposition Elhage 2022 arxiv"; "knowledge graph embedding dimension sign rank lower bound
expressiveness bilinear"; "Plate holographic reduced representations capacity superposition dimension number of
items". Abstracts fetched for arXiv 2506.22271 and 2402.06662. Earlier sources in
[set operators v1](set-operators-v1.md).

- **[read: abstract and introduction]** [Bouchard, Singh, Trouillon 2015](https://cdn.aaai.org/ocs/10257/10257-45209-1-PB.pdf):
  sign rank, not rank, measures what low-dimensional embeddings with logistic loss can represent. It is low for
  transitive, permutation and sequential relations and high for random ones, so the dimension needed can grow
  sublinearly in the number of entities. *Setting:* single-edge link prediction. *Hypothesis drawn:* structured
  relations here should scale better than `likes`.
- **[abstract]** [Badreddine, van Krieken, Serafini 2025](https://arxiv.org/abs/2506.22271): with a linear output
  layer over many entities, embedding-based link prediction has a rank bottleneck; necessary dimension bounds grow
  with graph size and connectivity. **[search excerpt; not read]** A sufficient sign-reconstruction dimension of
  2c⁺ + 1, with c⁺ the maximum out-degree. *Setting:* single edges; our readout is the same linear layer
  `x_bᵀ v + β`, so the necessary bounds apply to our final score, not to the hop.
- **[abstract]** [Lee, Zhang, Kondor 2024](https://arxiv.org/abs/2402.06662): sign-rank limits on inner-product
  graph decoders. Context for the same readout.
- **[abstract]** [Toy Models of Superposition, Elhage et al. 2022](https://arxiv.org/abs/2209.10652): small ReLU
  networks store more sparse features than dimensions and can compute in superposition, with a phase diagram
  depending on sparsity. *Difference:* our hop is linear and our "features" are entities in sets of up to 16.
- **[search excerpt; not read]** Plate's HRR analysis (secondary descriptions): retrieval from a superposition of
  k items needs width growing with k, while the item vocabulary can grow exponentially in the dimension. Supports
  the k·log n sketch above as an analogy **[analogy]**.
- **[familiar]** Tensor product representations (Smolensky 1990): role ⊗ filler binding; the copy-factored
  construction above is one.
- **[familiar]** Compressed sensing and Bloom filters: sets of k items from n recoverable from O(k log(n/k))
  measurements or bits. Our readout is a single linear threshold, not a decoder, so this is context.
- **Known failure modes:** under-training mistaken for capacity (learning curves and groups B and C); bank
  restriction mistaken for capacity (group D); codes forced near-orthogonal at d close to n (geometry reads); larger
  n changing set statistics (copies hold them fixed; fixture reads); the d ≥ n regime counted as success (marked,
  excluded).
- **What this adds:** a measured growth curve of the dimension a learned linear set code needs to compose
  untaught chains, with repeated and non-repeated structure separated. No benchmark claim.

## Scaling

This study is the scaling measurement. Per hop and query the set code costs d², independent of n and of the set;
the final membership read costs n·d. Entity-level alternatives cost |S|·n per hop (cached edge scores, n² storage
per relation) or Σ deg (sparse traversal). The set code is cheaper per hop only when d² < |S|·n, so a d\* growing
like n gives no per-hop advantage at fixed set sizes, and a d\* growing like log n does. Constant factors and
workloads also matter; the cost reads report the three numbers at each scale and decide nothing alone.

## Computation contract

n ≤ 702, R = 8, K = 4, d ≤ 512, B = 64, T ∈ {4,000, 16,000, 64,000}, hops ≤ 4 in tests, training sets ≤ 8,
test sets ≤ 16, float32, CPU.

| Item | Storage | Time per update |
|---|---|---|
| entities, bank, coefficients, β | n·d + K·d² + R·K + 1 | forming M_r: R·K·d² |
| free operators (group D) | R·d² | |
| hop (grouped by relation) | | B·d² |
| scoring (BCE over n) | | B·n·d |
| mapping loss | | B·d plus Σ|r(S)|·d |
| set images (oracle, bitsets) | R·n² bits | B·|S|·n per update |
| Adam | 2× parameters; gradients 1× | |
| evaluation (singleton chains) | edge table R·n² floats (entity-set readout) | Σ_types starts × hops × d², plus n·d per query |
| oracle per fixture | sparse adjacency | path types × hops × sparse products |

Per fit about T·B·(3·(d² + n·d)) multiply-adds plus T·R·K·d²·3: at s = 8, d = 512, T = 16,000 about 2·10¹² (dominated
by forming operators and scoring); at s = 1, d = 32 about 10¹⁰ (estimates). Fits: 276 + 32 + 12 + 54 = 374, plus 7
exact checks. v1 measured 11–42 s CPU per 4,000-update fit at n = 86, mostly per-query Python overhead; scaled, the
whole run is estimated at 8–20 CPU-hours, 2–5 hours wall on 5 workers, peak under 2 GiB per worker. Estimates, not
speed claims; the smoke run measures per-update cost at the largest fixture before the main run.

Runtime JSON separate from the deterministic scientific JSON, with v1's fields (hashes of the contract, the runner
and the v1 runners; revision and dirty status; command; seeds; hardware and library versions; BLAS and threads;
wall and CPU by phase: fixture and oracle generation, training, evaluation by readout, set chains, report, smoke;
total worker CPU; peak RSS; updates, distinct supervised queries, generated set targets, candidate labels,
exposures, candidates scored; parameter, optimizer and checkpoint bytes). Unavailable values null with a reason. No
tuning or selection is run.

## Runner and commands

Runner `experiments/set_scaling.py`, with parametrized fixtures (asserting s = 1 equals v1's graph) and the v1
evaluation code generalized to any n. The smoke run (seed 450; s ∈ {1, 8} in both families; d ∈ {32, 512}; group B
at d = 32; 200 updates; the exact construction at every scale) checks mechanics and measures per-update cost. It
writes separate files.

    EV_SMOKE=1 EV_WORKERS=5 .venv/bin/python -m experiments.set_scaling
    EV_WORKERS=5 .venv/bin/python -m experiments.set_scaling

Results go in `docs/set-operators-scaling-v1-results.md` to keep this contract's hash.
