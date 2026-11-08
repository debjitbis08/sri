# Relation operator space v1

**Draft 2026-11-09. Not frozen.** The first check proposed by the
[relation-algebra code-space note](relation-algebra-code-space-notes.md) and its
[review](relation-algebra-code-space-review.md). It tests a representation, not a
reasoning architecture: the bilinear scorer and a shared operator bank alone, with no
flexible reader, no meta level, no walker and no truth routes. Dense testbed only.

## Question

With entities as vectors and relations as coefficients over a shared bank of K basis
operators (`M_r = Σₖ α_{r,k} Bₖ`, score `s(a, r, b) = bᵀ M_r a`):

1. **Edges.** Does the model fit and generalize single facts on structured relations,
   including branching (one-to-many), merging (many-to-one), symmetric and
   order-sensitive relations?
2. **Latent composition.** Does applying operators hop by hop, `M_s(M_r a)`, score the
   correct answer set of a path, beyond trained lengths and on composition types never
   trained? Is single-edge training enough, or is short-path training needed? Do
   whitened entity codes narrow the gap?
3. **Answer sets.** Do soft answer sets survive branching and merging over hops,
   and do empty paths stay empty?
4. **Similarity.** Do relations and entities become behaviourally similar by class and
   by relation, in both directions? In the unit-norm arm, does cosine geometry agree
   with behaviour?

Composition and similarity are separate hypotheses from edge accuracy (review
findings 1 and 3). The fixture is synthetic; nothing here is evidence about everyday
knowledge, natural language or general reasoning.

## Fixture

Generated deterministically from split seed 2031; exact counts and IDs reported.
Four entity classes, n = 86. Classes are known to the oracle only, never to the
learner.

| Class | Entities | Structure |
|---|---|---|
| people | 30 | two binary family trees, levels 0–3 (1 + 2 + 4 + 8 each) |
| objects | 32 | each leaf person owns 2 |
| places | 8 | each holds 4 objects |
| positions | 16 | the cycle ℤ₁₆ |

| Relation | Domain → range | Shape | Edges |
|---|---|---|---|
| `parent` (a is parent of b) | people → people | branching 1→2 | 28 |
| `child` (a is child of b) | people → people | merging 2→1; converse of `parent` | 28 |
| `owns` | leaf people → objects | branching 1→2 | 32 |
| `made-in` | objects → places | merging 4→1 | 32 |
| `step` | i → i+1 mod 16 | function, invertible | 16 |
| `flip` | i → −i mod 16 | involution, symmetric | 16 |
| `near` | i ↔ i±1 mod 16 | symmetric, 1→2 | 32 |
| `likes` | people → objects | arbitrary, Bernoulli 0.1 | ≈ 96 |

R = 8. `step` and `flip` generate the dihedral group of order 32, so
`step;flip ≠ flip;step`: this is the order-sensitive fixture. `likes` has no structure
and is reported separately throughout; it measures capacity, not generalization.

**Edge split.** 20% of each relation's edges are held out, stratified by relation;
`parent`/`child` hold out converse pairs together so the converse is not a leak.
Training edges define the **taught graph**.

**Path queries.** A query is (a, r₁ … r_k); its answer set is computed by boolean
composition on the taught graph (primary: composition is tested without edge
generalization) and also on the full graph (secondary). Queries with empty answer sets
are included and reported separately. Composition types (relation sequences) are split:

| Use | Length-2 types |
|---|---|
| path training | `parent;parent`, `parent;owns`, `owns;made-in`, `parent;child`, `step;step`, `step;flip`, `near;step` |
| held out | `child;child`, `child;parent` (merge then branch: self plus sibling), `flip;step` (order), `flip;flip` (identity), `step;near` (commutes), `likes;made-in` (arbitrary) |

Test lengths: 2 (held-out types), 3 and 4 (all type sequences composable by domain
and range, sampled uniformly over types, then over start entities with a fixed quota
per type; shortfalls reported, no resampling by performance). Examples at length 3:
`parent;parent;owns`, `child;child;parent`, `step;flip;step`.

## Arms

All arms share entity tables, the 1-N scoring loss and the training budget. Primary
configuration: d = 32, K = 4 (below R, so the bank is shared), dense bank.

| # | Arm | Training | Notes |
|---|---|---|---|
| 1–2 | `bank-plain` | edge / path | unconstrained bilinear scores |
| 3–4 | `bank-unit` | edge / path | cosine between `M_r â` (hop by hop) and b̂, learned temperature; only arm where code geometry is read |
| 5–6 | `bank-whiten` | edge / path | ZCA-whitened entity table in the forward pass (`X ← (XXᵀ/n + εI)^{-1/2} X`, ε = 1e-4) |
| 7–8 | `bank-block` | edge / path | each Bₖ block-diagonal, 8 blocks of 4×4; plain scoring |
| 9–14 | `bank-plain` sweep | edge / path | (K, d) ∈ {(8, 32), (4, 16), (8, 16)} |
| 15–16 | `rescal` (control) | edge / path | one free d×d matrix per relation (no bank); d = 32 |
| 17 | `mlp` (control) | edge | the dual-route intuition reader shape, `S([G([a, b, r]), r])`, hidden 64, entity d = 32, relation code 16; no latent composition exists, so paths use the entity-set readout only |

**Training regimes.** `edge`: every batch is 64 single-edge queries (a, r) with 1-N
binary cross-entropy over all n candidates. `path`: half the batch is edge queries,
half length-2 queries from the path-training types, same loss on the oracle answer
set. Same updates, batch size and optimizer; the path regime sees fewer edge queries
and more distinct supervised queries, and both are reported.

**Readouts of a path.** Both reported for every arm where defined:

- *latent:* `bᵀ M_{r_k} … M_{r_1} a` (or the cosine form), applied hop by hop, never
  multiplied out;
- *entity-set (diagnostic):* after each hop, keep candidates with score > 0 as a set,
  apply the next hop to each member and take the maximum score per candidate. This
  isolates edge errors from latent composition. It is an evaluation readout on top of
  learned scores, not a proposed component.

**Commutative families not run.** ComplEx and RotatE products commute, so they cannot
separate `step;flip` from `flip;step` under operator composition **[derived; review
finding 5]**; DistMult is symmetric. Their failure on the order fixture follows from
theory and does not need a run.

## Training

Seeds 450–453. Adam, no weight decay, batch 64, 4,000 updates, final checkpoint only.
Initialization: entities N(0, 1/d), basis matrices N(0, 1/d) per entry, coefficients
N(0, 1/K); `rescal` matrices N(0, 1/d); unit-arm temperature starts at 10.

**Learning rate (declared selection).** One check on seed 449, `rescal` edge regime
only, lr ∈ {1e-3, 3e-3, 1e-2}, chosen by fit to *training* edges (structured relations,
average precision). That lr is used everywhere. Its full cost is reported as selection
cost. No other tuning; the smoke run checks mechanics only, and any change after seeing
quality needs an amendment and a fresh main run.

## Measures

Reported per arm, seed mean and range (descriptive, not confidence intervals); worst
seed shown. Structured relations and `likes` are always separate. Fixed decision
threshold: score > 0 (sigmoid 0.5); threshold-free measures alongside.

**Edges.** Training and held-out edges: average precision over candidates; set
precision, recall and F1 at the fixed threshold; per relation.

**Paths**, per length and per held-out type, latent and entity-set readouts, taught-graph
oracle (full-graph secondary):

- set precision, recall, F1 and exact-match rate;
- false-positive rate on empty-answer queries;
- order: on `flip;step` and `step;flip` queries from the same start, the rate at which
  the correct answer outscores the other order's answer;
- `flip;flip`: rate at which a itself is the top answer;
- answer-set size against oracle size.

**Similarity** (descriptive; no gate):

- *Entity substitutability, both directions:* for each entity pair and relation, the
  correlation of outgoing score rows `s(a, r, ·)` and of incoming columns `s(·, r, a)`;
  compared to the oracle Jaccard of answer sets by Spearman correlation over pairs, per
  relation. Per-relation agreement is the point: two objects made in the same place
  are alike under `made-in` and unlike under `owns`.
- *Class recovery from behaviour:* leave-one-out nearest-neighbour class accuracy using
  the concatenated outgoing and incoming profile over all relations.
- *Relations:* correlation of score matrices; behavioural converse agreement
  `corr(s(a, child, b), s(b, parent, a))`; operator converse error
  `‖M_child − M_parentᵀ‖ / ‖M_parent‖`; symmetry error for `flip` and `near`, both
  behavioural and operator.
- *Geometry, `bank-unit` only:* the same class recovery and agreement from entity code
  cosine and from coefficient cosine, and the agreement between geometry and behaviour.
  Cosine is not reported for unconstrained arms, where it is not gauge-invariant
  (review finding 3).

## Predictions

**[derived]** unless tagged.

- Every bilinear arm fits training edges on structured relations. `likes` training fit
  depends on capacity (sign-rank ≤ d **[familiar]**); its held-out edges stay near chance.
- `rescal` and `bank-plain` with K = 8 have similar edge accuracy; K = 4 trades a
  little edge fit for sharing.
- Edge-only training: latent composition falls with length (cascading errors, Guu et
  al. 2015 **[read: primary source, abstract and §§1–2]**). The entity-set readout
  stays near the edge accuracy raised to the path length.
- Path training improves latent composition on trained types; whether it reaches held-out
  types is the open question (no prediction).
- Whitening narrows the edge-only gap between latent and entity-set readouts, because
  it removes the `X Xᵀ` term (review finding 1). It does not give existential semantics:
  signed contributions can still cancel.
- The order fixture separates dense and block bank arms from commutative families;
  block 4×4 can represent the dihedral pair if each block carries a rotation and a
  reflection, so it is not expected to fail.
- `mlp` fits edges but has no latent path; through the entity-set readout it matches
  its own edge accuracy.

## Decision rule

**Composition works** for an arm if, with mean held-out structured-edge F1 ≥ 0.95, its
*latent* readout reaches mean set F1 ≥ 0.90 on held-out length-2 types, ≥ 0.80 at
lengths 3 and 4, order rate ≥ 0.95, and empty-query false-positive rate ≤ 0.05. Worst
seed reported; a failed seed is not hidden. Similarity results are descriptive.

| Outcome | Next step proposed to the user |
|---|---|
| A bank arm passes with edge-only training | Meta level (converse introduction; objective is the user's decision), then operator readers in the dual-route testbed |
| Passes only with path training | Same, with path training as part of the recipe; note added supervision |
| Only the entity-set readout composes | Operators give relation meaning at the edge level; chains stay entity-level hops, as the walker does now |
| Edges fail on the structured fixture | Stop; revisit the parametrization before any integration |

Every next step is the user's decision and is contracted separately.

## Relation to the intuition + logic thread

This check does not touch the dual-route results; they remain valid. It decides what
a later dual-route experiment would replace.

- **Readers.** Both routes now read `[a, b, r]` through an MLP. If composition works,
  each route reads `bᵀ M_r a` with its own operators (dual-route truth v1 found shared
  codes damage intuition, so separate operators stay the default arm).
- **Logic's two outputs.** A bilinear score is one number. Support for and against
  would need two operators per relation, or a learned "against" from exclusions, which
  must be learned from examples ([learn exclusions](learn-exclusions-dont-give-them.md)
  rule). This is not tested here.
- **Rule critic.** [Rule critic binding v1](rule-critic-binding-v1-results.md) passed
  wrong interior relations (57% of nearest-code substitutions). With operators, a wrong
  relation in the interior gives a different answer set, so an internal check could be
  "does this hop's set contain the next entity". This check measures whether relation
  operators are distinct enough for that; it does not build the critic.
- **Parked.** The local-transition critic diagnostic proposed after binding v1 waits for
  this result. If composition fails, that diagnostic remains the next step for the
  logic line.

## Prior work

Searches 2026-11-09: "Schlichtkrull Modeling Relational Data with Graph Convolutional
Networks basis decomposition"; "Query2Box ... box embeddings multi-hop answer sets";
"Nickel Tresp Kriegel 2011 three-way model RESCAL"; "Neural LP differentiable learning
of logical rules". Earlier sources in the [review](relation-algebra-code-space-review.md).
Shared entry: [prior work](prior-work.md#relation-algebra-code-space-2026-11-08).

- **[read: primary source, via review]** [TuckER](https://aclanthology.org/D19-1522.pdf):
  shared entity embeddings and a core tensor shared across relations. `bank-*` is a
  TuckER-style score with a relation coefficient vector over K shared d×d slices; not a
  test of TuckER's link-prediction results.
- **[abstract]** [R-GCN](https://arxiv.org/abs/1703.06103) basis decomposition writes
  each relation's weights as a combination of shared bases, to share statistics with rare
  relations, and proposes block-diagonal weights as an alternative. `bank-block` borrows
  the block form for the scoring operator, not for message passing.
- **[abstract]** [RESCAL](https://www.dbs.ifi.lmu.de/~tresp/papers/ICML2011-final.pdf):
  a full matrix per relation with shared entity factors. `rescal` is this control.
- **[read: primary source, abstract and §§1–2, via review]**
  [Guu et al. 2015](https://aclanthology.org/D15-1038.pdf): hop-by-hop operator
  traversal, cascading errors, and gains from compositional (path) training; intermediate
  vectors as entity sets. The `edge`/`path` comparison reproduces this question on a
  fixture with branching, merging and order; their results are context, not a prediction
  this study must match.
- **[abstract]** [Query2Box](https://arxiv.org/abs/2002.05969): multi-hop queries as
  answer sets (boxes), not points; disjunction needs dimension proportional to the number
  of entities. Supports the answer-set reading and the decision not to claim union.
  Box embeddings are not run here; they are a candidate if point-like soft sets fail.
- **[abstract]** [Neural LP](https://arxiv.org/abs/1702.08367) and TensorLog compose
  relation matrices over entity indices with learned rule weights. The entity-set readout
  resembles this at evaluation only; using it as a component would be a symbolic engine
  over fixed addresses ([purely neural](purely-neural-system.md) rule), so it stays
  diagnostic.
- **Known failure modes:** cascading errors over hops (Guu); commutative families cannot
  express order (derived); point queries cannot represent unions (Query2Box); unconstrained
  dot products fix no geometry (review). Each is measured or avoided above.
- **Cheaper alternative:** boolean matrix composition on the taught graph is exact and is
  the oracle. `rescal` is the cheaper-to-reason-about baseline; `mlp` is the current reader.
- **What this adds:** a small, controlled answer to whether a shared bank of operators,
  trained the way this project trains, composes and groups, before it is built into the
  routes. Nothing new is claimed for knowledge-graph embedding.

## Scaling

The model scales with R, K and d, not with n: entity storage is linear in n, candidate
scoring is O(nd) per query, and bank storage is K·d² independent of R. A larger world
would cache `M_r` (R·d²) or keep the bank factored, and score candidates by maximum
inner product search rather than over all n. Only the boolean oracle is n² per relation,
and it is evaluation only. The fixture's d ≤ 32 says nothing about speed at scale.

## Computation contract

n = 86 entities, R = 8, K ∈ {4, 8}, d ∈ {16, 32}, B = 64 queries per batch, T = 4,000
updates, hop count h ≤ 4, float32, CPU.

| Item | Storage | Time |
|---|---|---|
| entities | n·d | |
| bank, coefficients | K·d², R·K | forming all M_r: R·K·d² per update |
| `rescal` | R·d² | |
| `mlp` | 80 → 64 → 32 and 48 → 64 → 1 | per query n forward passes |
| one hop | | B·d² |
| scoring all candidates | | B·n·d per query batch |
| whitening | d² workspace | n·d² + d³ per update |
| Adam | 2× parameters, gradients 1× | |
| entity-set readout | set ≤ n | per hop |S|·(d² + n·d), worst n·(d² + n·d) |
| boolean oracle | n² bits per relation and per query type | n³ per composition (bitset) |
| similarity reads | R·n² scores | R·n²·d once per checkpoint |

Training per fit O(T·(R·K·d² + B·h·d² + B·n·d)), about 10⁹ multiply-adds at the primary
configuration (estimate). Fits: 17 arms × 4 seeds = 68, plus 3 selection fits and the
smoke run. Estimated under 1 CPU minute per fit and 10–30 minutes wall on 3 workers,
peak under 1 GiB per worker. These are estimates, not speed claims.

Runtime JSON separate from the deterministic scientific JSON: source, contract and
dependency hashes, revision and dirty status, command, seeds; hardware, library versions,
BLAS and thread settings; wall and CPU seconds by phase (generation, selection, training,
evaluation per readout, similarity, report), total worker CPU, process peak RSS;
updates, distinct supervised queries and exposures per regime, candidates scored, readout
calls; parameter, optimizer, checkpoint and retained bytes. Unavailable values are null
with a reason. Selection and smoke costs are included. Quality is reported against
measured cost at equal updates; no latency or scaling claims.

## Before freezing

- One external review of this draft, as for earlier contracts.
- User approval of the fixture, arms and decision rule.
- Runner `experiments/relation_operator_space.py`; smoke (seed 450, all arms, 200
  updates) checks mechanics only.

Commands (after freezing):

    EV_SMOKE=1 EV_WORKERS=3 .venv/bin/python -m experiments.relation_operator_space
    EV_WORKERS=3 .venv/bin/python -m experiments.relation_operator_space

Results go in `docs/relation-operator-space-v1-results.md` to keep this contract's hash.
