# A relation-algebra code space

2026-11-08, revised 2026-11-09 after the
[review](relation-algebra-code-space-review.md). Design note, not a contract.
No runs. Records the discussion of replacing the flat core code with a space
that can represent generic relations.

Evidence tags follow the project convention: **[familiar]** = recalled, primary
source not reopened for this note; **[derived]**; **[read: local code]**;
**[read: local results]**; **[untested]**.

## Revision 2026-11-09

The first version claimed the space *supplies* composition, converse,
clustering and meta-level meaning. The review showed each claim is too strong;
all five main findings and the further corrections are accepted. What
changed, and where:

| Review finding | Change in this note |
|---|---|
| 1. Correct facts do not imply correct composition | Operations are **expressible**, not guaranteed; composition is a separate hypothesis tested with edge-only versus short-path training. Whitened entity codes added as an arm. |
| 2. Applied operators must represent answer sets | `M_r a` is a soft set of answers; no cleanup to one entity; branching and merging fixtures. |
| 3. Clustering is not forced | Dot-product scores fix no geometry; similarity read through held-out behaviour first; unit-norm (cosine) scoring added as an arm; entity substitutability includes incoming relations. |
| 4. Meta-facts create coupling, not meaning | "By construction" removed; the meta-introduction objective is an open decision with shuffled-meta-fact controls. |
| 5. The learned bank is not closed | Permutation-P diagnostic dropped; operator converse error kept. ComplEx noted as commutative. |
| Further corrections | Basis freedom restated; readers can bypass through `M_r a`; semiring remark limited to the entity readout; sparse-reader compatibility made empirical; boolean operations and closure removed from the expressivity claim; costs completed. |

## User direction (2026-11-08)

- Replace the core code space, currently a plain array of numbers, with
  something that represents relation algebra. An array suits objects with a
  natural order, such as numbers, but not generic relations.
- Computationally efficient structures (tries, boolean matrices) were proposed
  as candidates.
- The goal is a **representation space**, not exact solving or search.
- The main question: will pressure make examples of the same relation cluster
  into nearby regions, and entities too?

## Why the current space fails

**[read: local code]** In the dual-route testbed, both routes read a
concatenation through an MLP (`experiments/dual_route_truth.py:73-81`):
intuition `S_I([G_I([a, b, r]), r])`, logic the same shape with sigmoid support
outputs. Entities are D = 32 dimensions and relations RD = 16, in separate tables
(`E_I`, `R_I`, and optionally `E_L`, `R_L`). A relation is just more input;
the reader has to learn what it does.

**[read: local results]** The structure of the space is what transfers.
[Generic relations v1](generic-relations-v1-results.md) removed the heads that
forced a geometry on the code (distance for *same*, affine step for
succession, an order direction). Taught judgments survived; untaught transfer
fell to chance (e.g. untaught taps → Chinese form 0.79 → 0.04). A generic
comparator satisfies taught judgments without arranging the code.

**[derived]** The array itself is not the limit: a vector can represent things
with no order. The limit is that **a relation is a point**, and a point has no
operations. Nothing in `r_parent` says what composing it with itself means,
what its converse is, or which things it applies to. One global metric gives
one global grouping of entities, which is how the number line's order got
baked in.

**[read: local results]** The recurring failures in
[relations as objects](relations-as-objects-notes.md) are each a basic
relation-algebra operation:

| Failure | Relation-algebra operation |
|---|---|
| grandparent, composition | R ; S |
| inverse, symmetry | Rᵀ, R = Rᵀ |
| equality not transitive | E ; E ⊆ E, identity |
| is-a not inherited | (is-a ; subkind-of) ⊆ is-a |
| applicability | domain R·1, range Rᵀ·1 |

## Options considered

| Space | Verdict |
|---|---|
| Tries | Rejected. A prefix index over symbol strings: no composition or converse, not differentiable. |
| Boolean matrices over entity indices | Exact relation-algebra semantics, fast with bitsets. Rejected as the substrate: fixed entity addresses (the user requires learned addresses), n² storage per relation, and running it would be a symbolic engine. Kept as the **evaluation oracle**. |
| Operator space (entity vectors, relation matrices) | **Proposed** as a parametrization hypothesis. |
| Tensor product representations | Same idea as the operator space seen from storage (below). |
| Binary hypervectors (binary spatter codes) | Efficient boolean second candidate: bind = XOR, bundle = majority. Fixed binding algebra; discrete codes are hard to learn. |
| Sparse block codes | Sparse version of hypervectors; parked until the dense version works. |
| Slots plus pair grid (Edge Transformer) | Explicit edges, n²d cost per context. A comparator, not the code space. |
| Regions (boxes, cones) | Good for is-a and types; poor for general relations. Possible arm for applicability only. |
| Hyperbolic space | Only if hierarchies grow large. |
| Graph message passing (NBFNet, ULTRA) | Strong prior-work comparators, not a code space. |

## Proposed design: two spaces and a shared bank

1. **Entity space E = ℝᵈ.** Entities are vectors, as now.
2. **Relation space A = ℝᴷ.** Each relation is a coefficient vector α_r. Its
   operator is derived through a shared bank of K basis operators:

       M_r = Σₖ α_{r,k} Bₖ,    Bₖ ∈ ℝ^{d×d}

   M_r is not a third space: it is how a point in A acts on E. This is the
   score parametrization of TuckER and R-GCN basis decomposition
   (**[read: primary source]** TuckER, via the review).

**What the space makes expressible [derived].** The space makes these
operations cheap to express. It does not guarantee that training puts them
there; each is a separate hypothesis to test.

- apply: `M_r a`, a **soft set** of answers (below);
- truth score: `s(a, r, b) = bᵀ M_r a`;
- composition: `M_s(M_r a)`, applied hop by hop, never multiplied out;
- converse score: `aᵀ M_r b`, which exactly reverses the bilinear score;
- identity: `I` scores entity inner products, not logical identity.

These fix the parametrization, not any relation's properties. Symmetry,
transitivity, converse pairs and exclusions remain learned from examples, as the
user's requirement that the relational component be universal demands.

### Composition is not implied by correct facts

**[derived, from the review]** With entity codes as the columns of X, the
score matrix of r is `A_r = Xᵀ M_r X`. Composing score matrices gives
`A_s A_r = Xᵀ M_s (X Xᵀ) M_r X`; scoring the operator product gives
`Xᵀ M_s M_r X`. They differ unless `X Xᵀ ∝ I`.

- **Whitened entity codes** (entity covariance proportional to I) make the
  two agree up to scale. Even then, the product composes signed scores
  arithmetically, so positive and negative paths can cancel; it is not
  "some intermediate entity exists".
- **Path training** is the established remedy: Guu et al. (2015) report
  cascading errors under recursive operator application and gains from
  compositional training (**[read: primary source, abstract and §§1–2]**, via
  the review).

So operator products are a learned path representation, tested separately
from single-edge accuracy.

### Applied operators are answer sets

**[derived, from the review]** If a has two children b and c, one vector
`M_parent a` cannot equal both codes; it can score both highly. `M_r a` is
therefore a query or soft set, read by scoring candidates, not a predicted
code of one answer. Cleanup to a single stored entity discards branches that
a later hop may need. Any cleanup keeps a thresholded or top-k set. Capacity
for superposed answers grows with d **[untested here]**.

### Examples of a relation live in the relation space

**[derived]** Define the pair code of (a, b):

    c(a, b)ₖ = bᵀ Bₖ a        (a K-vector)

Then

    s(a, r, b) = α_r · c(a, b)

Storage view: the Hebbian operator `M_r = Σ b aᵀ` over true pairs is a tensor
product representation of the relation's instances, so relation meaning,
stored facts and relations as objects share one matrix-valued form (linear
associative memory).

## Will same-relation examples and entities cluster?

**Not forced by the scoring loss [derived, from the review].**

- **Dot products fix no geometry.** For α = (1, 0), the pair codes (1, T) and
  (1, −T) score equally but become nearly opposite as T grows. A rising score
  can reflect norm growth rather than alignment.
- **Gauge freedom.** Any invertible T with `α′ = Tα`, `c′ = T⁻ᵀc` keeps every
  score and changes every cosine. Cosine clusters of an unconstrained model
  are therefore not meaningful.
- **K below the number of relations** restricts the span of operators and
  forces sharing, but not proximity of coefficients.
- **Relation negatives** (the same pair under the wrong relation) are still
  needed to separate relations at all;
  [rule critic binding v1](rule-critic-binding-v1-results.md) passed 40–57% of
  nearest-code relation substitutions.

**How similarity is measured instead.**

1. **Behaviour first.** Two relations are similar if they score held-out
   pairs alike; two entities are similar if they are substitutable under every
   relation, in **both directions**: outgoing `M_r a ≈ M_r a′` and incoming
   `M_rᵀ a ≈ M_rᵀ a′` ([equality as substitutability](equality-diagnostics-v2.md)).
   Common null directions of the operators can preserve arbitrary entity
   differences, so code distance alone is not evidence.
2. **Geometry only under a declared constraint.** A unit-norm arm (cosine
   scoring with a temperature) leaves only orthogonal freedom, to which cosine
   is invariant. Only in that arm are cosine clusters interpretable. It is a
   constraint, i.e. pressure, and is compared against the unconstrained model.

Per-relation similarity remains the motivation: robin and penguin are alike
under is-a and unlike under can-fly; one array with one metric cannot express
that. Whether training produces it is **[untested]**.

**Other caveats.**

- **Basis freedom (corrected).** For entity change `a′ = S a`, score
  invariance requires the congruence `M′ = S⁻ᵀ M S⁻¹`. Congruence does not in
  general preserve matrix products; composable state maps transform by
  similarity `S M S⁻¹`. This is another reason to define state and scoring
  semantics before reading geometry.
- **New entities** are placed only by the relations they appear in.
- **Capacity:** a d-dimensional bilinear operator represents a boolean
  relation only if its sign-rank is at most d **[familiar]**. Structured
  relations (equality, order, hierarchy) have low sign-rank; arbitrary facts
  are near random and need d of order n. Arbitrary facts belong in memory,
  structure in the operators.

## Meta-relations

**[derived]** The same parametrization one level up: relations are the
entities of the next level.

| Kind | Example | Form |
|---|---|---|
| Binary meta-relation | converse-of, implies (r ⊆ s), excludes | `s(r, μ, s) = α_sᵀ N_μ α_r`, N_μ ∈ ℝ^{K×K}, optionally `N_μ = Σ β_{μ,j} C_j` |
| Property of one relation | symmetric, transitive, functional | a direction or region in A |
| Composition | grandparent = parent ∘ parent | ternary: K×K×K tensor, or the composition as an object with role relations |

**Coupling, not meaning [derived, from the review].** Sharing α between levels
gives a gradient path from meta-facts to entity-level behaviour, which
[relations as objects v1](relations-as-objects-v1.md) lacked (relation facts
learned, not used). It does not fix what the path means: a high
`α_childᵀ N_conv α_parent` does not imply `α_child ≈ N_conv α_parent`, and
neither implies `M_child ≈ M_parentᵀ`.

**Open decision (the user's): the meta-introduction objective.**

- **Classification:** meta-facts scored bilinearly, as above. Gives coupling
  only.
- **Mapping:** a regression or decoder objective, `α_child ≈ N_conv α_parent`.
  Assumes the meta-relation is a function, which holds for converse-of but not
  for implies or excludes.

Either way, success is empirical: test a withheld relation against several
grounded converse pairs, with shuffled-meta-fact controls. Algebraic
consistency is measured, not imposed.

**No built-in closure [derived, from the review].** A learned bank need not
contain I, transposes or products in its span. Transpose closure of the span
would give a linear coefficient map, not necessarily a permutation of the
basis, and without closure no such map exists. The permutation diagnostic is
dropped. **Operator converse error** `‖M_child − M_parentᵀ‖` (relative to
‖M_parent‖) stays meaningful and is the measure of whether the meta level is
used.

**Higher levels.** Meta-relations as points in A acting through a second bank
(two spaces in total), or K = d with one space and one bank. The single space
is a comparison arm, not the default:
[dual-route truth v1](dual-route-truth-v1-results.md) found shared codes cut
intuition's grandparent 1.00 → 0.53.

**Caveats.** The meta level is data-starved while there are few relations. The
composition tensor is 4,096 parameters at K = 16 but 262k at K = 64 and would
then need a factored form.

## Readers

Readers read the **applied operator**, never the raw matrix.

| Reader | Now | Proposed |
|---|---|---|
| Intuition | `[a, b, r]` | `bᵀ M_r a` first; a reader on `[M_r a, b]` only as a comparison |
| Logic support | `[a, b, r]` | the same, through its own operators or reader |
| Logic gap fill (`code_out`) | MLP predicts b's code | candidates scored against `M_r a`; a set, not one code |
| Chains | walker steps through the MLP | `M_s(M_r a)`, scored at each hop |
| Connective `C` | `[p1, p2, r]` | `[p1, p2, α_r]` |

**Bypass [derived, from the review].** Removing raw `r` from an MLP does not
stop bypass: `M_r a` can encode relation identity for the MLP to decode. So
the **bilinear scorer comes first**; any flexible reader is compared against it
on held-out paths.

Applying an operator costs d² = 1,024 multiply-adds at d = 32. Shared or
separate operators per route are both arms, as in dual-route truth v1.
Expectation **[untested]**: logic needs operators; intuition may do as well
with its own operators or plain vectors.

## Sparse readers

The relational testbed uses dense MLP readers; sparse48 (sparse fan-in with
RigL) belongs to the standard-network and shared-output line. The question
matters at integration.

- **Read `M_r a`, not M_r.** A single entry of a matrix depends on the basis;
  a unit sampling 48 of 1,024 entries is unlikely to read anything stable.
  `M_r a` is an ordinary d-vector. Same lesson as the user's rule that sense
  readers read more than one coordinate.
- **Basis-preserving operators are a hypothesis, not a requirement
  (corrected).** Dense mixing does not make learned coordinates meaningless to
  a sparse reader; training can adapt to it. Whether sparse readers stay
  useful across hops of dense operators is empirical. Block-diagonal or sparse
  operators are a capacity and compute trade-off that may also help.
- Sparse operators fill in when composed (k-sparse ∘ k-sparse → up to k² per
  row), so apply hop by hop at k per coordinate per hop.

## Operator parametrizations

| Form | Storage / apply | Composition | Converse | Limitation |
|---|---|---|---|---|
| Full d×d (RESCAL) | d² / d² | product | transpose | most parameters |
| Diagonal (DistMult) | d / d | elementwise | itself | symmetric only; ruled out |
| Complex diagonal (ComplEx) | 2d / d | elementwise | conjugate | **products commute**: cannot tell r;s from s;r (aunt versus mother) |
| Rotations (RotatE) | d / d | add phases | negate | invertible: no many-to-one (parent-of); also commutative |
| Block-diagonal k×k, k ≥ 2 | dk / dk | blockwise | blockwise transpose | non-commutative; k sets expressiveness |
| Low rank + diagonal | d(2k+1) | structured | swap factors | |
| Butterfly / Monarch | d log d | factor product | transposed factors | see [edge algebra notes](edge-algebra-notes.md) |
| Sparse | nnz | sparse product | transpose | fill-in under composition |

All **[familiar]** except the commutativity notes **[derived]**. An
order-sensitive path fixture is needed before preferring any commutative form.

**Semirings (corrected).** Max-product or log-sum-exp over latent coordinates
maximizes over latent features, not entity witnesses, so it does not restore
"some intermediate entity exists" semantics. Semiring choice applies at the
**entity-level readout** (scoring candidate intermediates), where it costs
O(nd) per hop.

## Limits of the representation

Not a goal of this note (the goal is representation, not solving), but they
bound what the space can express:

- **Relation algebra versus this model.** Relation algebra expresses exactly
  the first-order statements needing at most three variables (Tarski and
  Givant) **[familiar]**. That bound concerns relation algebra; **this model
  supplies none of its boolean operations** (union, intersection, complement),
  so the claim does not transfer to it. Operator sums are not union.
- **Transitive closure is not first-order** and is not part of the
  three-variable fragment; ancestor from parent needs iteration, not a fixed
  operator.
- Relations of three or more arguments need the event as an entity with role
  relations; rules joining more than three variables and counting are out of
  scope.
- **Errors compound over hops** with soft operators (Guu et al.); set-preserving
  cleanup at the entity readout may help.
- **Monotonic:** defaults with exceptions and open-world negation need memory
  or another mechanism.

## Complexity and scaling

Every contract states how the mechanism scales. n entities, R relations, K
bank size, d entity dimension.

| Item | Storage | Time |
|---|---|---|
| Entities | n·d | |
| Bank | K·d² | |
| Relation | K coefficients; cached M_r adds d² each (R·d² total) | form M_r: K·d² per use if not cached |
| Apply / hop | | d² (dense) or nnz, applied to the vector |
| Score all candidates after a hop | | n·d |
| Pair code c(a, b) | K | K·d² |
| Meta-relation | K² (or J coefficients + J·K² bank) | K² per apply |
| Composition tensor | K³ | K³, factored if K is large |
| Boolean oracle readout per relation | n² bits | n·d² + n²·d dense, bitset ops after |
| Optimizer state | about 2× trainable parameters (Adam) | |

Scales with relations, K and d for the model; candidate retrieval is linear in
n; only the evaluation oracle is n². Future runs report training, selection
and evaluation costs under [computation reporting](computation-reporting.md),
separately from scientific results.

## Prior work

**Read for the review:** TuckER (score parametrization, expressiveness,
parameter sharing); Guu, Miller and Liang (2015) (compositional training,
cascading errors, intermediate vectors as entity sets). Details in the
[review](relation-algebra-code-space-review.md).

**Still [familiar]; to be read per [literature review](literature-review.md)
before a contract:**

- RESCAL (Nickel et al. 2011); R-GCN basis decomposition (Schlichtkrull et al. 2018).
- DistMult, ComplEx, RotatE: which relation patterns each family represents.
- TensorLog, Neural LP, DRUM: differentiable boolean matrices with learned
  rule weights; the nearest neighbour to watch for symbolic-engine creep.
- Smolensky (1990), tensor product representations; Plate, holographic
  reduced representations; Kanerva, binary spatter codes.
- Box and order embeddings (Vendrov et al. 2016; Query2Box; BoxE).
- Edge Transformer (Bergen et al. 2021); CLUTRR length generalization.
- NBFNet (Zhu et al. 2021); ULTRA (Galkin et al. 2024).
- Tarski and Givant (1987); sign-rank bounds on bilinear representability.

## Open questions

1. Does edge-only training give composition on held-out paths, or is
   short-path training needed? Do whitened entity codes narrow the gap?
2. Do answer sets survive branching and merging over several hops?
3. Do relations and entities become behaviourally similar by family and
   class? In the unit-norm arm, do cosine clusters agree with behaviour?
4. Does K below the number of relations produce behavioural sharing, or only
   underfitting?
5. Which meta-introduction objective (classification or mapping), and does a
   relation introduced only through `converse-of` get entity-level behaviour
   beyond shuffled-meta-fact controls?
6. Dense versus block-diagonal operators on order-sensitive paths.
7. Shared versus separate operators for intuition and logic; two spaces
   versus one (K = d).

## Proposed first check

Following the review: **the bilinear scorer and shared bank alone**, no
flexible reader and no meta level.

- **Fixture:** synthetic entities in known classes; relations including
  branching (one-to-many), merging (many-to-one) and order-sensitive pairs
  whose compositions differ (r;s ≠ s;r). Exact boolean answers are the
  evaluation oracle.
- **Training arms:** single-edge training versus short-path training (1–2
  hops); held out: longer paths and unseen relation compositions.
- **Representation arms:** unconstrained; unit-norm (cosine) scoring; whitened
  entity codes. Dense versus block-diagonal operators.
- **Controls:** an unshared bilinear model (one free M_r per relation) and the
  current concatenation MLP.
- **Sweep:** a small declared set of K and d only.
- **Measures, reported separately:** edge accuracy; complete answer-set
  quality per hop (precision, recall against the oracle); held-out behavioural
  similarity of relations and entities (both directions); cosine geometry only
  in the unit-norm arm; costs per computation reporting.

The meta-only relation (`converse-of` introduction, with operator converse
error and shuffled-meta-fact controls) comes after this check, once the
introduction objective is chosen.
