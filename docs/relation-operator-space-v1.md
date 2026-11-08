# Relation operator space v1

**Contract frozen 2026-11-09 before smoke or main training**, on the user's approval. Drafted and revised the
same day after [review](relation-operator-space-v1-review.md). The first check proposed by the
[relation-algebra code-space note](relation-algebra-code-space-notes.md) and its
[review](relation-algebra-code-space-review.md). It tests a representation, not a
reasoning architecture: the bilinear scorer and a shared operator bank alone, with no
flexible reader, no meta level, no walker and no truth routes. Dense testbed only.

## Revision after review

| Review finding | Change |
|---|---|
| 1. Held-out positives become training negatives; two targets conflict | **Every edge is taught.** No edges are withheld, so closed-world 1-N labels are correct and there is one oracle. Held out: path types and longer lengths only. |
| 2. Order and identity need eligibility | Eligibility rules defined; on the full graph every start is eligible, and coverage is reported. |
| 3. Edge completion gate not justified | Removed. Composition is gated on fitting the taught edges. Completion is left to a later contract that must state an identifiability argument or supply redundant evidence. |
| 4. Whitening scale | Normalization fixed so `YYᵀ ≈ I` (not nI); stated as a hypothesis, not Boolean composition. |
| 5. Coefficient cosine not identified | Dropped. Relation geometry in the unit arm uses operator inner products, which are invariant to the remaining orthogonal freedom; no relation-class claim. |
| 6. Sampling and metrics undefined | Starts, sampling weights, empty training queries, aggregation, empty-query rate, undefined-value conventions defined below. Evaluation is exhaustive. |
| Other | Predictions tagged as hypotheses; lr tie-break; type-only comparator and within-type similarity; independent tables with matched initialization; variances, temperature, zero norms and empty sets defined; arm-specific costs; Query2Box claim softened. |

## Question

With entities as vectors and relations as coefficients over a shared bank of K basis
operators (`M_r = Σₖ α_{r,k} Bₖ`, score `s(a, r, b) = bᵀ M_r a`), all edges taught:

1. **Latent composition.** Does applying operators hop by hop, `M_s(M_r a)`, score the
   correct answer set of a path on composition types never trained and on paths longer
   than trained? Is single-edge training enough, or is short-path training needed? Does
   whitening narrow the gap?
2. **Answer sets.** Do soft answer sets survive branching and merging over hops, and do
   empty paths stay empty?
3. **Similarity.** Do entities become behaviourally similar by class and by relation, in
   both directions, beyond what their types alone explain? In the unit-norm arm, does
   entity geometry agree with behaviour?

Filling in missing facts (completion) is not tested. The fixture is synthetic; nothing
here is evidence about everyday knowledge, natural language or general reasoning.

## Fixture

Generated deterministically from split seed 2031 (only `likes` is random); exact edge
lists and counts reported. Four entity classes, n = 86. Classes are known to the oracle
only, never to the learner.

| Class | Entities | Structure |
|---|---|---|
| people | 30 | two binary family trees, levels 0–3 (1 + 2 + 4 + 8 each) |
| objects | 32 | each leaf person owns 2 |
| places | 8 | each holds 4 objects |
| positions | 16 | the cycle ℤ₁₆ |

| Relation | Domain class → range class | Shape | Edges |
|---|---|---|---|
| `parent` (a is parent of b) | people → people | branching 1→2 | 28 |
| `child` (a is child of b) | people → people | merging 2→1; converse of `parent` | 28 |
| `owns` | people → objects | leaves own 2 each | 32 |
| `made-in` | objects → places | merging 4→1 | 32 |
| `step` | positions → positions | i → i+1 mod 16 | 16 |
| `flip` | positions → positions | i → −i mod 16 | 16 |
| `near` | positions → positions | i ↔ i±1 mod 16, symmetric | 32 |
| `likes` | people → objects | arbitrary, Bernoulli 0.1 | ≈ 96 |

R = 8. `step` and `flip` generate the dihedral group of order 32: `step;flip` sends i to
−i−1 and `flip;step` to −i+1, which differ for every i. `likes` has no structure and is
reported separately throughout; it measures capacity.

**Queries.** A query is (a, r₁ … r_k) with a any entity of r₁'s domain *class* (so
non-leaf people are valid starts for `owns`, with empty answers). A type sequence is
composable when each relation's range class is the next one's domain class. Answers come
from boolean composition on the full graph, the only oracle.

| Use | Length-2 types |
|---|---|
| path training | `parent;parent`, `parent;owns`, `owns;made-in`, `parent;child`, `step;step`, `step;flip`, `near;step` |
| held out | `child;child` (grandparent), `child;parent` (merge then branch: self plus sibling), `flip;step` (order), `flip;flip` (identity), `step;near` (commutes), `likes;made-in` (arbitrary), and every other composable length-2 type |

Test sets are **exhaustive**: every held-out length-2 type, and every composable type of
length 3 (47 types) and 4 (121 types) by the class table, each from every eligible start.
Lengths 3–4 are split into two strata: *trained adjacencies* (every adjacent pair is a
path-training type) and *novel adjacencies* (at least one adjacent pair is held out).
Exact type and query counts per stratum are reported.

**Eligibility.** *Order:* a start is eligible when the `step;flip` and `flip;step` oracle
sets are both nonempty and distinct; on this fixture all 16 starts qualify, and coverage
is reported. *Identity:* a start is eligible for `flip;flip` when its oracle set is {a};
all 16 qualify. Ineligible starts, if any appear in a later variant, are reported and
excluded from these two reads only.

## Arms

Every arm has its **own** independently trained parameters; within a seed, all arms draw
entity tables (and any matching shapes) from the same initialization stream. Primary
configuration: d = 32, K = 4 (below R, so the bank is shared), dense bank.

| # | Arm | Training | Notes |
|---|---|---|---|
| 1–2 | `bank-plain` | edge / path | unconstrained bilinear scores |
| 3–4 | `bank-unit` | edge / path | score `τ · cos(M_{r_k} … M_{r_1} â, b̂)`, `τ = exp(t)`, t initialized to ln 10; norms clamped below at 1e-8 |
| 5–6 | `bank-whiten` | edge / path | entity table whitened in the forward pass: `Y = n^{-1/2} (C + εI)^{-1/2} X`, `C = XXᵀ/n`, ε = 1e-4, so `YYᵀ ≈ I` |
| 7–8 | `bank-block` | edge / path | each Bₖ block-diagonal, 8 blocks of 4×4; plain scoring |
| 9–14 | `bank-plain` sweep | edge / path | (K, d) ∈ {(8, 32), (4, 16), (8, 16)} |
| 15–16 | `rescal` (control) | edge / path | one free d×d matrix per relation (no bank); d = 32 |
| 17 | `mlp` (control) | edge | the dual-route intuition reader shape `S([G([a, b, r]), r])`, hidden 64, entity d = 32, relation code 16; no latent path exists, so paths use the entity-set readout only |

**Whitening [derived; review finding 4].** With `YYᵀ ≈ I`, the product of score
matrices `A_s A_r = Yᵀ M_s (YYᵀ) M_r Y` approximately equals the latent path score
`Yᵀ M_s M_r Y`. This is arithmetic composition of signed scores, not Boolean
composition: positive and negative contributions can still cancel. Whether it improves
the composition reads is a hypothesis.

**Training regimes.** `edge`: each batch is 64 single-edge queries (a, r); r uniform over
the 8 relations, a uniform over r's domain class; 1-N binary cross-entropy over all n
candidates against the full-graph answer set (empty answer sets give all-zero targets).
`path`: 32 edge queries as above plus 32 length-2 queries, type uniform over the 7
path-training types, start uniform over the first relation's domain class, same loss.
Same updates, batch size and optimizer; the path regime sees fewer edge queries and
more distinct supervised queries, and both counts are reported.

**Readouts of a path.** Both reported for every arm where defined:

- *latent:* `bᵀ M_{r_k} … M_{r_1} a` (or the unit-arm form), applied hop by hop, never
  multiplied out;
- *entity-set (diagnostic):* after each hop keep candidates with score > 0 as a set, apply
  the next hop to each member, take the maximum score per candidate. An empty set yields
  score −∞ for every candidate (the query answers "nothing"). This isolates edge errors
  from latent composition. It is an evaluation readout over learned scores, not a
  proposed component.

**Commutative families not run.** ComplEx and RotatE products commute, so under operator
composition they cannot separate `step;flip` from `flip;step` **[derived; earlier review
finding 5]**; DistMult is symmetric.

## Training

Seeds 450–453. Adam, no weight decay, batch 64, 4,000 updates, final checkpoint only.
Initialization: entity entries N(0, σ² = 1/d); basis-matrix entries N(0, 1/d);
coefficients N(0, 1/K); `rescal` matrix entries N(0, 1/d); MLP default PyTorch init.

**Learning rate (declared common recipe).** One check on seed 449, `rescal` edge regime
only, lr ∈ {1e-3, 3e-3, 1e-2}, chosen by mean training-edge set F1 on structured relations
at the fixed threshold; ties within 0.005 go to the smaller lr. That lr is used for every
arm. This is a shared recipe, not a capacity-calibrated comparison: an arm that fails to
fit its training edges is reported as a **fit failure**, not as a representational limit.
Selection cost is reported. No other tuning; the smoke run checks mechanics only, and any
change after seeing quality needs an amendment and a fresh main run.

## Measures

Seed mean and range (descriptive, not confidence intervals), worst seed shown.
Structured relations and anything involving `likes` are always separate. Fixed threshold:
score > 0 (sigmoid 0.5); threshold-free measures alongside.

**Aggregation.** Per query, then macro over starts within a type, then macro over types
in a stratum. *Nonempty* and *empty* oracle queries are separate strata and never pooled.

**Edge fit (taught edges).** Per relation: set precision, recall, F1 on nonempty queries;
average precision per nonempty query; empty-query rejection (below). This is the fit
precondition, not a generalization measure.

**Paths**, per length, stratum and held-out type, latent and entity-set readouts:

- nonempty queries: set precision, recall, F1, exact-match rate, average precision,
  predicted size against oracle size;
- empty queries: **query-level rejection** = fraction of queries with no candidate above
  threshold; also mean number of false candidates per query;
- order, on eligible starts: fraction where the correct endpoint scores above the other
  order's endpoint, and both exact-match rates;
- identity, on eligible starts: exact match of `flip;flip a` to {a}.

**Similarity** (descriptive; no gate):

- *Entity substitutability, both directions, within type:* for pairs of entities of the
  same class and each relation whose domain (outgoing) or range (incoming) is that class,
  Pearson correlation of score rows `s(a, r, ·)` and columns `s(·, r, a)`; compared to the
  oracle Jaccard of answer sets by Spearman correlation over pairs. Two objects made in
  the same place are alike under `made-in` and may differ under `owns` incoming.
- *Class recovery:* leave-one-out nearest-neighbour class accuracy from the concatenated
  outgoing and incoming profiles. **Type-only comparator:** the same read on profiles
  that are 1 wherever the classes are compatible and 0 elsewhere; class recovery is
  interpreted only by its gap over this comparator, since out-of-type zeros alone separate
  classes.
- *Relations:* Pearson correlation of score matrices; behavioural converse agreement
  `corr(s(a, child, b), s(b, parent, a))`; operator converse error
  `‖M_child − M_parentᵀ‖_F / ‖M_parent‖_F`; symmetry error for `flip` and `near`,
  behavioural and operator. Reported as matrices; no relation classes are claimed.
- *Geometry, `bank-unit` only:* entity code cosine (invariant to the orthogonal freedom
  that preserves unit-arm scores) for class recovery and within-type agreement with
  behaviour; relation operator cosine `⟨M_r, M_s⟩_F / (‖M_r‖_F ‖M_s‖_F)`, invariant to the
  same freedom. Coefficient cosine is not reported: the change `α′ = Tα` with the inverse
  change to the bank preserves every operator and score (review finding 5). Cosine is not
  reported for unconstrained arms.

**Undefined values.** Jaccard of two empty sets, and correlations with a constant profile,
are undefined; such pairs are excluded and their counts reported. Ties in ranking use
average ranks; AP is undefined on empty queries and not computed there.

## Predictions

All are **[hypothesis]** unless tagged.

- Bilinear arms fit structured training edges at the declared recipe; K = 4 may cost some
  fit. `likes` fit depends on capacity (a bilinear d-dimensional model represents a
  boolean matrix only if its sign-rank is at most d **[familiar]**).
- Edge-only training: latent composition degrades with length, as Guu et al. (2015)
  report cascading errors under recursive application **[read: primary source, abstract
  and §§1–2]**.
- The entity-set readout tracks edge fit closely when edges are near exact; branching,
  merging and correlated errors mean no simple power law is claimed.
- Path training improves latent composition on trained types and the trained-adjacency
  stratum; held-out types and the novel-adjacency stratum are the open question.
- Whitening narrows the gap between latent and entity-set readouts under edge-only
  training.
- Dense and block-diagonal banks can *represent* the dihedral pair **[derived]**; whether
  they fit it alongside the other relations in a small bank is empirical.
- `mlp` fits edges; through the entity-set readout it composes as well as its edges.

## Decision rule

**Fit precondition:** mean structured training-edge F1 ≥ 0.95 and empty-query rejection
≥ 0.95. An arm that misses it is a fit failure under the recipe and gets no composition
verdict.

**Composition works** for an arm that meets the precondition if its *latent* readout,
on structured relations, reaches: nonempty F1 ≥ 0.90 on held-out length-2 types; ≥ 0.80
at lengths 3 and 4 in each stratum; order ≥ 0.95; identity exact match ≥ 0.90; empty-query
rejection ≥ 0.95 at every length. Worst seed reported; a failed seed is not hidden.
Similarity results are descriptive.

| Outcome | Next step proposed to the user |
|---|---|
| A bank arm passes with edge-only training | Meta level (converse introduction; objective is the user's decision), then operator readers in the dual-route testbed |
| Passes only with path training | Same, with path training as part of the recipe; note added supervision |
| Passes only the trained-adjacency stratum | Composition is reuse of trained pairs; a curriculum or step objective before integration |
| Only the entity-set readout composes | Operators give relation meaning at the edge level; chains stay entity-level hops, as the walker does now |
| Fit failures across bank arms | Revisit the recipe or parametrization before any integration |

Every next step is the user's decision and is contracted separately. Completion (unseen
facts) would be a later contract with an identifiability argument.

## Relation to the intuition + logic thread

This check does not touch the dual-route results; they remain valid. It decides what a
later dual-route experiment would replace.

- **Readers.** Both routes now read `[a, b, r]` through an MLP. If composition works, each
  route reads `bᵀ M_r a` with its own operators (dual-route truth v1 found shared codes
  damage intuition, so separate operators stay the default arm).
- **What it does not cover.** Intuition's strength on chains was confirming *untaught*
  facts. With every edge taught, this check says nothing about that; completion is a
  later contract.
- **Logic's two outputs.** A bilinear score is one number. Support for and against would
  need two operators per relation, or a learned "against" from exclusions, which must be
  learned from examples. Not tested here.
- **Rule critic.** [Rule critic binding v1](rule-critic-binding-v1-results.md) passed
  wrong interior relations (57% of nearest-code substitutions). With operators, a wrong
  interior relation gives a different answer set, so an internal check could be "does
  this hop's set contain the next entity". The relation score matrices and operator
  distances measured here show whether relations are distinct enough for that; the
  critic is not built.
- **Parked.** The local-transition critic diagnostic proposed after binding v1 waits for
  this result. If composition fails, that diagnostic remains the next step for the logic
  line.

## Prior work

Searches 2026-11-09: "Schlichtkrull Modeling Relational Data with Graph Convolutional
Networks basis decomposition"; "Query2Box ... box embeddings multi-hop answer sets";
"Nickel Tresp Kriegel 2011 three-way model RESCAL"; "Neural LP differentiable learning
of logical rules". Earlier sources in the [design review](relation-algebra-code-space-review.md);
source checks in the [draft review](relation-operator-space-v1-review.md).
Shared entry: [prior work](prior-work.md#relation-algebra-code-space-2026-11-08).

- **[read: primary source, via design review]** [TuckER](https://aclanthology.org/D19-1522.pdf):
  shared entity embeddings and a core tensor shared across relations. `bank-*` is a
  TuckER-style score with a relation coefficient vector over K shared d×d slices; not a
  test of TuckER's link-prediction results.
- **[abstract]** [R-GCN](https://arxiv.org/abs/1703.06103) basis decomposition writes each
  relation's weights as a combination of shared bases, to share statistics with rare
  relations, and proposes block-diagonal weights as an alternative. `bank-block` borrows
  the block form for the scoring operator, not for message passing.
- **[abstract]** [RESCAL](https://www.dbs.ifi.lmu.de/~tresp/papers/ICML2011-final.pdf): a
  full matrix per relation with shared entity factors. `rescal` is this control.
- **[read: primary source, abstract and §§1–2, via design review]**
  [Guu et al. 2015](https://aclanthology.org/D15-1038.pdf): hop-by-hop operator traversal,
  cascading errors, gains from compositional (path) training; intermediate vectors as
  entity sets. The `edge`/`path` comparison asks this question on a fixture with branching,
  merging and order; their results are context, not a prediction this study must match.
- **[abstract]** [Query2Box](https://arxiv.org/abs/2002.05969): multi-hop query answers as
  boxes rather than points, with a lower bound showing that, in their embedding setting,
  handling arbitrary disjunctions needs dimension on the order of the number of entities
  (handled by a DNF rewrite). Supports reading `M_r a` as an answer set; no union is
  claimed here. Boxes are a candidate if point-like soft sets fail.
- **[abstract]** [Neural LP](https://arxiv.org/abs/1702.08367) and TensorLog compose relation
  matrices over entity indices with learned rule weights. The entity-set readout resembles
  this at evaluation only; as a component it would be a symbolic engine over fixed
  addresses, so it stays diagnostic.
- **Known failure modes:** cascading errors over hops (Guu); commutative families cannot
  express order (derived); unconstrained dot products fix no geometry (design review);
  type structure alone separates classes (comparator added). Each is measured or avoided.
- **Cheaper alternative:** boolean matrix composition on the graph is exact and is the
  oracle. `rescal` is the unshared baseline; `mlp` is the current reader.
- **What this adds:** a small, controlled answer to whether a shared operator bank,
  trained as this project trains, composes and groups before it is built into the routes.
  Nothing new is claimed for knowledge-graph embedding.

## Scaling

The model scales with R, K and d, not with n: entity storage is linear in n, candidate
scoring is O(nd) per query, and bank storage is K·d² independent of R. A larger world
would cache `M_r` (R·d²) or keep the bank factored, and score candidates by maximum
inner-product search rather than over all n. Only the boolean oracle is n² per relation,
and it is evaluation only. The fixture's d ≤ 32 says nothing about speed at scale.

## Computation contract

n = 86 entities, R = 8, K ∈ {4, 8}, d ∈ {16, 32}, B = 64 queries per batch, T = 4,000
updates, hop count h ≤ 4, float32, CPU. Backward passes cost a small constant multiple of
the forward terms below; reported times include them.

| Item | Storage | Forward time |
|---|---|---|
| entities | n·d | |
| bank, coefficients | K·d², R·K | forming all M_r: R·K·d² per update |
| `rescal` | R·d² | |
| one hop | | B·d² |
| scoring all candidates | | B·n·d |
| `bank-unit` | | + B·n·d normalizations |
| `bank-whiten` | d² workspace | + n·d² (covariance) + d³ (eigendecomposition) + n·d² (transform) per update |
| `mlp` (80 → 64 → 32, 48 → 64 → 1) | ≈ 10⁴ parameters | B·n·(80·64 + 64·32 + 48·64 + 64) per update |
| Adam | 2× parameters; gradients 1× | |
| entity-set readout | set ≤ n | per hop |S|·(d² + n·d), worst n·(d² + n·d) |
| boolean oracle | n² bits per relation and per query type | n³/64 word operations per composition (64-bit bitsets) |
| similarity reads | R·n² scores | R·n·d² + R·n²·d per checkpoint |
| test enumeration | ≤ 30 starts × (types at lengths 2–4) | exhaustive |

Bilinear training per fit O(T·(R·K·d² + B·h·d² + B·n·d)), about 10⁹ multiply-adds at the
primary configuration (estimate). Fits: 17 arms × 4 seeds = 68, plus 3 selection fits and
the smoke run. Estimated under 1 CPU minute per fit and 10–30 minutes wall on 3 workers,
peak under 1 GiB per worker. Estimates, not speed claims.

Runtime JSON separate from the deterministic scientific JSON: source, contract and
dependency hashes, revision and dirty status, command, seeds; hardware, library versions,
BLAS and thread settings; wall and CPU seconds by phase (generation, selection, training,
evaluation per readout, similarity, report), total worker CPU, process peak RSS; updates,
distinct supervised queries and exposures per regime, candidates scored, readout calls;
parameter, optimizer, checkpoint and retained bytes. Unavailable values are null with a
reason. Selection and smoke costs are included. Quality is reported against measured cost
at equal updates; no latency or scaling claims.

## Runner and commands

Runner `experiments/relation_operator_space.py`; the smoke run (seed 450, all arms, 200
updates, learning-rate check skipped and lr 3e-3 used) checks mechanics only and writes
separate files.


    EV_SMOKE=1 EV_WORKERS=3 .venv/bin/python -m experiments.relation_operator_space
    EV_WORKERS=3 .venv/bin/python -m experiments.relation_operator_space

Results go in `docs/relation-operator-space-v1-results.md` to keep this contract's hash.
