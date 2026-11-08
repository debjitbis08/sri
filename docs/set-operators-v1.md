# Set operators v1

**Contract frozen 2026-11-09 before smoke or main training**, on the user's approval; drafted and revised the same day after [review](set-operators-v1-review.md). Follows
[relation operator space v1](relation-operator-space-v1-results.md) on the user's direction (2026-11-09):
investigate a reusable intermediate representation first. Each operator is taught to act on **sets of possible
entities** and return the next set in the same format, from targets generated from known single facts. No
combination of relations is taught in the main arms. Dense testbed only; no truth routes, walker or rule discovery.

## Revision after review

| Review finding | Change |
|---|---|
| 1. The exact construction is not a control for a K = 4 shared bank | Exact construction stated on its own terms and run untrained as a **readout and oracle check**. Free-matrix set-trained control added. A learned high-d pass is a hypothesis. |
| 2. Set format and single-hop fit not measured | **Acquisition reads** added and made a prerequisite: canonical decoding of `c(S)` and single-hop transforms of fresh sets. Teacher-forced chains separate state drift from step error. |
| 3. Oracle-size top-k is not an F1 upper bound | Replaced by best F1 over all thresholds per query, labelled oracle-assisted; oracle-size kept as a labelled diagnostic; relative cutoff dropped. |
| 4. Empty and large intermediate sets not covered | Empty inputs trained and tested; cleanup has no biases so `h_r(0) = 0`; intermediate set sizes and path multiplicities reported. |
| 5. Decisions overstated | Decision table conditional on acquisition; wording narrowed; set-chain gate required for the broader claim. |
| 6. Stage 0 distances use a format v1 never promised | Labelled descriptive and coordinate-dependent; zero-norm conventions; free-running and teacher-forced residuals defined separately. |
| Smaller | Background corrected; cleanup parametrization and initialization defined; normalized Gram statistic; evaluation sets fixed and overlap disclosed; answer multiplicity kept apart from unknown truth; scaling baselines and generated-target counts added; TensorLog attribution narrowed. |

## Background

Relation operator space v1, all edges taught:

- operator arms fit single edges (F1 1.00), except whitening (a fit failure) and three path-trained arms that
  missed the fit precondition in some or all seeds;
- composing operators in the code space fails: held-out 2-hop F1 0.04–0.09 after edge training, 0.16–0.47 after
  path training, which fits only its trained combinations;
- the unit-norm arm ranks held-out answers well (average precision 0.90–0.97) but predicts far too many;
- hopping through scored entity sets composes exactly (1.00 at every length) in every arm that fits its edges,
  MLP reader included.

The working route succeeds because each hop's input is something the next hop was trained on (an entity). The
failing route feeds `M_r a`, which no operator was trained to accept. This study asks whether a **learned set
representation** keeps the working route's behaviour without enumerating entities at every hop, and whether it
generalizes to combinations excluded from training.

Two things are kept apart (user's framing):

- **following a new chain** ("Alice's children, then their birthplaces") needs each step to produce what the
  next accepts; tested here;
- **discovering a rule** ("parent;parent means grandparent") also needs evidence about the named relation; a later
  contract.

## Questions

1. **Stage 0 (no training).** On the v1 checkpoints, how much of the latent failure could a per-query cutoff
   recover, and does ranking survive across hops? Descriptive; it does not diagnose Stage 1.
2. **Acquisition.** Is the set format readable (`c(S)` decodes to S), and do the operators learn their own
   task (single-hop transforms of fresh sets)?
3. **Composition.** Given acquisition, do set-trained operators compose on held-out combination types and longer
   chains, **with no combinations taught**, from singletons and from sets?
4. **Dimension.** Does it hold below the entity count (d < n = 86)?

## The exact construction [derived]

Let entity codes be orthonormal (needs d ≥ n), the code of a set `c(S) = Σ_{b∈S} x_b`, and one free matrix per
relation `M_r = Σ_{(a,b)∈r} x_b x_aᵀ`. Then `M_r c(S) = Σ_b m_b x_b`, where `m_b` counts members of S related to
b, and membership read as `x_bᵀ v − ½ > 0` is exact at every hop, since path counts are ≥ 1 or 0. This is a
linear path-count construction, analogous to relation-matrix composition over one-hot entities in TensorLog; the
TensorLog abstract does not establish equivalence with its probabilistic semantics, so the construction is stated
here on its own.

What it does **not** establish (review finding 1):

- it uses a free matrix per relation. With orthonormal codes, `A ↦ XᵀAX` is injective, so eight linearly
  independent adjacency matrices need eight independent operator directions; the **K = 4 shared bank cannot
  express it**, whatever d;
- it carries counts, not sets. The `set-map` target is the set code, so a linear operator cannot meet it on
  merging relations: it cannot map each of two predecessors to `x_b` and their sum to `x_b` too;
- near-orthogonal learned codes do not imply suitable operators, bias, margins or optimization.

So the exact construction is run **untrained** as a check of the oracle, readout and evaluation code (it must
score 1.00 everywhere), and a learned high-d pass is a **hypothesis**. A pass that relies on d ≥ n is
entity enumeration in a rotated basis and is not counted as success. The question is d < n, where members are
superposed and crosstalk grows with set size, counts and hops.

**Supplying set targets supplies semantics.** Targets are images of sets under single relations, computed from
known facts. This builds the set meaning of a hop into training; it is not discovery from no assumptions. No
combination's answers are used outside `set-self`.

## Fixture and evaluation sets

Identical to [relation operator space v1](relation-operator-space-v1.md): 86 entities in four classes, eight
relations (branching, merging, symmetric, the non-commuting dihedral pair `step`/`flip`, arbitrary `likes`),
split seed 2031, every edge taught. Held-out combination types, the length-3/4 strata (trained / novel
adjacencies), order and identity eligibility, empty-query handling and the boolean oracle are unchanged.
`TRAIN2` (v1's seven path-training pairs) is used only by `set-self`.

**Evaluation sets** (fixed before training, evaluation seed 2032, identical for every arm). For each relation
(acquisition) and each held-out length-2 type and every length-3 type (set chains): 30 sets per **size stratum**,
strata {0}, 1, 2–8 and 9–16, drawn uniformly from the first relation's domain class, sizes uniform within the
stratum, without repeats within a stratum where the class allows; a class smaller than the size uses the whole
class, and fewer distinct sets than 30 means all of them. Exact counts reported. Training sets are drawn freshly
each update, so evaluation sets may coincide with training sets by identity; the overlap fraction is recorded and
disclosed, and these sets are called **fresh**, not held out. Combination types are the held-out factor.

## Stage 0: descriptive reads on v1 checkpoints

No training. All v1 bank and `rescal` checkpoints (16 arms × 4 seeds), latent readout, v1 test strata:

- **Cutoff headroom (oracle-assisted, not deployable).** Per nonempty query, the best F1 over every distinct score
  threshold, including predict-none, ties resolved by accepting all tied scores together. Empty queries are always
  rejectable by some threshold, so they are reported only at the v1 zero cutoff. *Oracle-size top-k* (cardinality
  supplied) is reported as a separate labelled diagnostic, not a bound.
- **Separability.** Per nonempty query, whether the lowest-scoring answer outscores the highest-scoring
  non-answer, lengths 1–4.
- **Distance to the summed answer code** after one and two hops: cosine and norm ratio of `M_r a` against
  `c(r(a))`. v1 never trained this format and score-preserving coordinate changes alter the distance, so it is
  descriptive only. Empty answer sets (zero code) and zero-norm states are excluded and counted.

## Stage 1: model and arms

Entity table `X` (n × d), readout bias `β`, operators `M_r` (shared bank, K = 4, as v1's primary, or free
matrices for the control), and a hop `h_r(v) = g(M_r v)`. Membership score of entity b in state v:
`x_bᵀ v + β`, threshold 0. Input code: `c(S) = Σ_{b∈S} x_b`, with `c(∅) = 0`.

**Cleanup g.** `linear`: identity. `mlp`: `g(u) = u + W₂ ReLU(W₁ u)`, W₁ ∈ ℝ^{2d×d}, W₂ ∈ ℝ^{d×2d}, **no biases**
(so `h_r(0) = 0` structurally), one network shared by every relation, 4d² parameters. W₁ entries N(0, σ² = 1/d),
W₂ = 0, so g starts as the identity exactly.

| Arm group | Format | Cleanup | Operators | d | Arms |
|---|---|---|---|---|---|
| main | `edge`, `set-score`, `set-map`, `set-self` | `linear`, `mlp` | bank K = 4 | 16, 32, 64, 128 | 32 |
| free control | `set-score`, `set-map` | `mlp` | free d×d per relation | 32, 128 | 4 |
| exact (untrained) | — | — | exact construction | 128, orthonormal codes, β = −½ | 1 |

Main and free arms: seeds 450–453, 144 fits. The exact construction is deterministic and run once.

**Formats.**

- `edge`: singleton inputs only, scoring loss (v1-like control).
- `set-score`: set inputs, scoring loss.
- `set-map`: set inputs, scoring loss plus `‖h_r(c(S)) − sg(c(r(S)))‖² / d`, weight 1, stop-gradient on the target
  code. Collapse of codes is resisted only by the scoring loss; normalized Gram statistics and norms are reported.
- `set-self`: half of each batch takes (s, r) ∈ `TRAIN2`, S in s's domain class, input `h_s(c(S))` with gradient
  through both hops, target r(s(S)); the other half are single hops on sets. Pair supervision on v1's seven
  pairs; held-out types stay unseen.

**Scoring loss.** Binary cross-entropy over all n candidates of `x_bᵀ h_r(c(S)) + β` against membership in r(S).
Empty r(S) gives all-zero targets.

**Readouts.**

- *Latent, free-running:* `h_{r_k}(… h_{r_1}(c(S)))`, scored at the end.
- *Latent, teacher-forced (diagnostic):* at each hop the input is the exact code `c` of the oracle intermediate set;
  only the last hop's step error remains. It separates accumulated state drift from single-step error.
- *Entity-set (diagnostic, as v1):* thresholded single-hop scores from singleton inputs after each hop.

**Not included.** Set embeddings trained on generated multi-hop query types (Query2Box, BetaE): they teach
combinations, which this study excludes. The v1 MLP reader has no set input.

## Training

Adam, lr 1e-3, no weight decay, batch 64 queries, 4,000 updates, final checkpoint only. The learning rate is
inherited from v1, whose selection did not discriminate; no selection is run here, so the recipe is untuned.
Input set sizes uniform in **0–8**, from the relation's domain class (whole class if smaller); size 0 gives empty
inputs, which need no composition supervision. Relation uniform; `set-self` pair uniform over `TRAIN2`.
Initialization as v1 (entity entries N(0, σ² = 1/d), basis entries N(0, 1/d), coefficients N(0, 1/K); free
matrices N(0, 1/d)); β starts at 0. Within a seed, entity tables come from one initialization stream shared across
arms; parameters are independent per arm.

## Measures

Aggregation, strata and conventions as v1 (macro over starts or sets, then types; nonempty and empty separate;
structured relations and `likes` separate; fixed zero threshold; average precision alongside). Seed mean and
range, worst seed shown.

**Acquisition (prerequisite reads), structured relations:**

- *Canonical decoding:* `x_bᵀ c(S) + β` against membership in S, no operator, by size stratum; F1 and empty
  rejection.
- *Single-hop sets:* `h_r(c(S))` on the fresh evaluation sets, by relation, size stratum and empty or nonempty
  output; F1, empty rejection, and rejection for empty inputs (`h_r(0)`, which scores β everywhere).

**Composition:** singleton chains (v1 test, lengths 1–4) and set chains (sizes 2–8, 9–16; held-out length-2 and
all length-3 types), free-running and teacher-forced latent readouts, entity-set readout; order and identity as v1.

**State reads:** mapping residual `‖state − c(oracle set)‖ / ‖c(oracle set)‖` at hops 1–3, both free-running
(state vs cumulative oracle set) and teacher-forced (one hop from the exact intermediate code); zero-norm targets
excluded and counted. Oracle intermediate set sizes and maximum path multiplicity per stratum, so distribution
shifts (sizes above 8, counts above 1) are separated from unseen combinations. Normalized Gram statistic: mean
absolute off-diagonal cosine of entity codes, plus code norms. β and score margins (lowest answer minus highest
non-answer). Best-threshold F1 (oracle-assisted) on Stage 1 checkpoints.

## Predictions

**[hypothesis]** unless tagged.

- The exact construction scores 1.00 on every read **[derived]**; anything less is an implementation error.
- Stage 0: best-threshold F1 recovers much of the unit-norm arm's held-out F1, little in the others.
- Canonical decoding is near exact at d = 128 and degrades with set size at d ≤ 32.
- `edge` fails composition as in v1. `set-score` improves held-out 2-hop F1 over `edge` and degrades with length.
- `set-map` with `mlp` is the strongest bank arm below n; whether it passes is the open question.
- `set-self` matches `set-map` on trained adjacencies, not on novel ones.
- Teacher-forced chains exceed free-running ones wherever state drift matters.
- The free control at d = 128 does at least as well as the bank at d = 128.

## Decision rule

**Acquisition precondition**, per arm: v1's singleton edge-fit precondition, plus mean structured single-hop set F1
≥ 0.95 and empty-input rejection ≥ 0.95 in the 0–8 strata. An arm that misses it is an **acquisition failure** and
gets no composition verdict. Canonical decoding is reported for interpretation and is not gated (it can fail in
`set-score` without harming that format's task).

**Composition gate** (singleton chains, latent free-running, structured): v1's gate unchanged (held-out length-2
F1 ≥ 0.90; lengths 3 and 4 ≥ 0.80 in each stratum; order ≥ 0.95; identity ≥ 0.90; empty rejection ≥ 0.95).
**Set-chain gate**, required for any claim of a reusable set operator: held-out length-2 set-chain F1 ≥ 0.90 at
sizes 2–8. Mean over seeds, worst seed reported.

| Outcome | What it supports | Next step proposed to the user |
|---|---|---|
| An arm at d ≤ 32 without combinations (`set-score`, `set-map`) passes both gates | Set operators compose below n on this fixture, from single facts | Integration into the dual-route testbed; rule-discovery contract |
| Composition gate passes, set-chain gate fails | Reuse on reachable singleton chains only; narrowed conclusion | Study set capacity before integration |
| Passes only at d ≥ 64 | Consistent with a capacity limit, but also with optimization or the K = 4 restriction; the free control bears on the last | Capacity and optimization study before integration |
| Passes only in `set-self` | Pair supervision helped this recipe; does not show combinations are necessary | Decide whether pair supervision is acceptable |
| Acquisition fails | The set format or single-hop learning is the obstacle, not composition | Revise the set format or training |
| Acquisition passes, composition fails | Teacher-forced reads locate it: step error versus state drift | Targeted study of the located failure; or keep entity-level hops and return to the logic line |

Every next step is the user's decision and is contracted separately. A pass at d = 128 alone is not success.

## Relation to the intuition + logic thread

- If set operators pass below n, chains in the logic route can carry a set code between hops instead of a beam of
  entities, and the walker's per-hop enumeration becomes a diagnostic.
- A set of several answers is not uncertainty: "Alice has two children" can be fully known. Answer multiplicity
  stays separate from logic's unknown; whether for/against support can be read from set codes is not tested.
- The parked local-step critic diagnostic waits for this result.

## Prior work

Searches 2026-11-09: "Complex Query Answering with Neural Link Predictors Arakelyan 2021 CQD"; "TensorLog Cohen
differentiable deductive database"; "Neural-Symbolic Models for Logical Queries GNN-QE fuzzy sets"; "BetaE beta
embeddings multi-hop logical reasoning". Abstracts of CQD and TensorLog re-checked in the
[review](set-operators-v1-review.md). Earlier sources in [relation operator space v1](relation-operator-space-v1.md).

- **[abstract]** [TensorLog](https://arxiv.org/abs/1605.06523): clauses compiled to differentiable message passing,
  composed recursively; inference linear in database size. The exact construction is a linear path-count analogue
  over one-hot entities, not shown equivalent.
- **[abstract]** [CQD](https://arxiv.org/abs/2011.03459): a link predictor trained only on single facts answers
  complex queries by beam search or continuous optimization, without large sets of generated complex queries.
  A relevant entity-level alternative, not the same algorithm or benchmark as v1's thresholded entity-set
  diagnostic; the departure from entity-level composition is what this study must justify.
- **[abstract]** [GNN-QE](https://arxiv.org/abs/2205.10128): intermediate variables as fuzzy sets over all entities
  (n-dimensional), projection by a GNN, product fuzzy logic. Our set code is d-dimensional with d < n as the
  question.
- **[abstract]** [Query2Box](https://arxiv.org/abs/2002.05969), [BetaE](https://arxiv.org/abs/2010.11465): set
  embeddings trained on generated query types; not run, since they teach combinations.
- **[read: primary source, abstract and §§1–2, via earlier review]** [Guu et al. 2015](https://aclanthology.org/D15-1038.pdf):
  traversal vectors as entity sets; cascading errors without compositional training.
- **[abstract]** [Neural LP](https://arxiv.org/abs/1702.08367): learned rule composition with entity-based
  inference; relevant to the later rule-discovery contract.
- **[familiar]** Superposition capacity of distributed codes (holographic reduced representations, linear
  associative memory): crosstalk grows with superposed items relative to d. Not re-read.
- **Known failure modes:** crosstalk at d < n; count growth over merges; code collapse under the mapping loss;
  empty-state drift; a d ≥ n pass that re-implements enumeration. Each is measured or controlled above.
- **What this adds:** whether set-trained operators compose on combinations never taught, below the entity count,
  on a fixture with branching, merging and order. No benchmark claim.

## Scaling

A set code has fixed size d whatever the set's size. Per hop and query: `d²` for the hop plus `4d²` cleanup,
independent of n and of the set; input encoding `|S|·d` once; membership read `n·d` once at the end of a chain.
Operators are formed in `R·K·d²` and can be cached (`R·d²`). Training adds a backward pass of a small constant
multiple of these.

**Computational baselines** (diagnostics, not components): cached edge scores (`R·n²` storage, `|S|·n` per hop)
and sparse adjacency traversal (`Σ_{a∈S} deg(a)` per hop over stored facts). At one n with fixed d < n, this
fixture cannot establish a scaling advantage; d growing in proportion to n would remove it, but constant factors
and workloads also matter, so neither result decides the trade-off.

## Computation contract

n = 86, R = 8, K = 4, d ∈ {16, 32, 64, 128}, B = 64, T = 4,000, hops h ≤ 4, set size ≤ 8 in training and ≤ 16 in
tests, float32, CPU.

| Item | Storage | Forward time |
|---|---|---|
| entities, bank, coefficients, β | n·d, K·d², R·K, 1 | forming M_r: R·K·d² per update |
| free operators (control) | R·d² | |
| cleanup (`mlp`) | 4d² | 4d² per hop per query |
| set code input | | |S|·d per query |
| hop | | d² (+ 4d²) per query |
| scoring | | n·d per query |
| mapping loss | | d plus |r(S)|·d for the target per query |
| `set-self` second hop | | doubles hop cost for half the batch |
| Adam | 2× parameters; gradients 1× | |
| Stage 0 | no training | per checkpoint: R·n·d² + test queries × h·(d² + n·d); best threshold O(n log n) per query |
| oracle, set images | n² bits per relation | bitset, about n²/64 word operations per query hop |
| teacher-forced reads | | one hop per hop from exact codes |

Per fit about T·B·(h·5d² + n·d) multiply-adds plus R·K·d² per update: about 10⁹ at d = 32 and 2·10¹⁰ at d = 128
(estimates). 144 fits, one exact construction, Stage 0 over 64 checkpoints. Estimated 20–50 minutes wall on 3
workers, peak under 1 GiB per worker. Estimates, not speed claims.

Runtime JSON separate from the deterministic scientific JSON, with v1's fields: hashes (contract, runner, v1
runner and the Stage 0 checkpoints), revision and dirty status, command, seeds, hardware and library versions,
BLAS and threads, wall and CPU by phase (Stage 0, exact construction, generation, training, evaluation per readout,
set chains, report, smoke), total worker CPU, peak RSS; updates, distinct supervised queries, generated set targets
and candidate labels, exposures, candidates scored; parameter, optimizer and checkpoint bytes. Unavailable values
null with a reason. No tuning cost: none run.

## Runner and commands

Runner `experiments/set_operators.py`, reusing v1's fixture code. The smoke run (seed 450, all arms, 200 updates,
the exact construction, Stage 0 on one v1 checkpoint) checks mechanics only and writes separate files.


    EV_SMOKE=1 EV_WORKERS=3 .venv/bin/python -m experiments.set_operators
    EV_WORKERS=3 .venv/bin/python -m experiments.set_operators

Results go in `docs/set-operators-v1-results.md` to keep this contract's hash.
