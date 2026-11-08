# A relation-algebra code space

2026-11-08. Design note, not a contract. No runs. Records the discussion of
replacing the flat core code with a space that can represent generic relations.

Evidence tags follow the project convention: **[familiar]** = recalled, primary
source not reopened for this note; **[derived]**; **[read: local code]**;
**[read: local results]**; **[untested]**.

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
| Boolean matrices over entity indices | Exact relation-algebra semantics, fast with bitsets. Rejected as the substrate: fixed entity addresses (the user requires learned addresses), n² storage per relation, and running it would be a symbolic engine. Kept as a **diagnostic readout**. |
| Operator space (entity vectors, relation matrices) | **Proposed.** The differentiable version of the boolean matrix. |
| Tensor product representations | Same idea as the operator space seen from storage (below). |
| Binary hypervectors (binary spatter codes) | Efficient boolean second candidate: bind = XOR, bundle = majority. Fixed binding algebra; discrete codes are hard to learn. |
| Sparse block codes | Sparse version of hypervectors; parked until the dense version works. |
| Slots plus pair grid (Edge Transformer) | Explicit edges, n²d cost per context. A comparator, not the code space. |
| Regions (boxes, cones) | Good for is-a and types; poor for general relations. Possible arm for applicability only. |
| Hyperbolic space | Only if hierarchies grow large. |
| Graph message passing (NBFNet, ULTRA) | Strong prior-work comparators, not a code space. |

## Proposed design: two spaces and two banks

1. **Entity space E = ℝᵈ.** Entities are vectors, as now.
2. **Relation space A = ℝᴷ.** Each relation is a coefficient vector α_r. Its
   operator is derived through a shared bank of K basis operators:

       M_r = Σₖ α_{r,k} Bₖ,    Bₖ ∈ ℝ^{d×d}

   M_r is not a third space: it is how a point in A acts on E. This is the
   Tucker / basis-decomposition form (TuckER, R-GCN) **[familiar]**.

**[derived]** Operations the space supplies, rather than a reader learning them:

- apply: `M_r a`, the predicted code of the answer;
- truth score: `s(a, r, b) = bᵀ M_r a`;
- composition: `M_s(M_r a)`, applied hop by hop, never multiplied out;
- converse: `M_rᵀ`;
- identity: `I`.

These fix the operations, not any relation's properties. Symmetry,
transitivity, converse pairs and exclusions remain learned from examples, as the
user's requirement that the relational component be universal demands.

### Examples of a relation live in the relation space

**[derived]** Define the pair code of (a, b):

    c(a, b)ₖ = bᵀ Bₖ a        (a K-vector)

Then

    s(a, r, b) = α_r · c(a, b)

A relation is a direction in A; its examples are pair codes scored by their
alignment with it. Storage view: the Hebbian operator `M_r = Σ b aᵀ` over true
pairs is a tensor product representation of the relation's instances, so
relation meaning, stored facts and relations as objects share one
matrix-valued form (linear associative memory).

## Will same-relation examples and entities cluster?

**Relations [derived, untested].** The loss raises α_r · c(a, b) for true pairs
and lowers it for false ones, pulling pair codes of r into a cone around α_r.
Because the score is linear in α, relations true of the same pairs are pushed
to the same α: relation similarity comes from behaviour. Clusters are cones, so
relation space is read by cosine.

Separating relations from each other needs **relation negatives**: the same
pair under the wrong relation. False pairs alone do not separate relations.
[Rule critic binding v1](rule-critic-binding-v1-results.md) is the local
warning: 40–57% of nearest-code relation substitutions passed.

**Entities [derived, untested].** Two entities are pushed together when every
operator sends them to the same places, `M_r a ≈ M_r a′` for all r. That is
[equality as substitutability](equality-diagnostics-v2.md). Similarity is also
per relation: robin and penguin are close under is-a and far under can-fly.
Each relation induces its own grouping, which one array with one metric cannot.

**What creates the pressure.** A bilinear model with enough capacity memorizes
every pair without clustering. Clusters form only when something forbids that:

- **K below the number of relations:** relations must share bases, so similar
  relations are forced together. The main pressure.
- **Small d, or structured operators** (low rank, block-diagonal, sparse):
  entities cannot each have a private direction.
- **Many relations per entity:** an entity is placed by its profile, not one fact.
- **Relation negatives**, above.

**Caveats.**

- **Basis freedom:** `M a = (M S)(S⁻¹ a)` for any invertible S. Entity
  geometry is defined only relative to the operators: read similarity after
  `M_r`, or normalize.
- **New entities** are placed only by the relations they appear in; one fact
  barely places them.
- **Capacity:** a d-dimensional bilinear operator represents a boolean
  relation only if its sign-rank is at most d **[familiar]**. Structured
  relations (equality, order, hierarchy) have low sign-rank; arbitrary facts
  are near random and need d of order n. Arbitrary facts belong in memory,
  structure in the operators.

## Meta-relations

**[derived]** The same construction one level up: relations are the entities
of the next level.

| Kind | Example | Form |
|---|---|---|
| Binary meta-relation | converse-of, implies (r ⊆ s), excludes | `s(r, μ, s) = α_sᵀ N_μ α_r`, N_μ ∈ ℝ^{K×K}, optionally `N_μ = Σ β_{μ,j} C_j` |
| Property of one relation | symmetric, transitive, functional | a direction or region in A |
| Composition | grandparent = parent ∘ parent | ternary: K×K×K tensor, or the composition as an object with role relations |

**Meta-facts would be used, by construction.**
[Relations as objects v1](relations-as-objects-v1.md) found relation facts
learned but not used: they sat in their own table. Here a meta-fact constrains
codes: training `converse-of(parent, child)` pushes `α_child ≈ N_conv α_parent`,
and since M is derived from α, it changes child's behaviour on entities. A
relation introduced only through meta-facts gets entity-level behaviour.

**Meta-relations the algebra already contains.** If the bank is closed under
transpose (each Bₖᵀ is another B_j), converse is a fixed permutation P on A.
If products of basis operators are combinations of basis operators, composition
is a fixed bilinear map on A. Whether learned N_conv approaches P, and whether a
learned composition tensor matches the algebra's own, separates understanding
from memorization. Agreement is a diagnostic; it must not be imposed.

**Higher levels.** Rather than one space per level: meta-relations are also
points in A acting through a second bank (two spaces in total), or K = d with
everything in one space and one bank. The single space is the most general;
[dual-route truth v1](dual-route-truth-v1-results.md) (shared codes cut
intuition's grandparent 1.00 → 0.53) makes it a comparison arm, not the default.

**Caveats.** The meta level is data-starved while there are few relations. The
composition tensor is 4,096 parameters at K = 16 but 262k at K = 64 and would
then need a factored form. Consistency is not guaranteed: `converse-of(parent,
child)` can be learned while `M_child` still differs from `M_parentᵀ`; that gap
measures whether the meta level is used.

## Readers

Readers read the **applied operator**, never the raw matrix and never raw `r`.

| Reader | Now | Proposed |
|---|---|---|
| Intuition | `[a, b, r]` | `[M_r a, b]`, or `bᵀ M_r a` plus a small reader |
| Logic support | `[a, b, r]` | the same features through its own reader |
| Logic gap fill (`code_out`) | MLP predicts b's code | `M_r a` is the prediction; the reader cleans up |
| Chains | walker steps through the MLP | `M_s(M_r a)`; the same reader at every step |
| Connective `C` | `[p1, p2, r]` | `[p1, p2, α_r]` |

**[derived]** No raw `r` into a reader that judges a relation: the reader would
bypass the operator, as the generic comparator did in generic relations v1.
Reader input shrinks from 80 to 64 dimensions; applying an operator costs d² =
1,024 multiply-adds.

Shared or separate operators per route are both arms, as in dual-route truth
v1. Expectation **[untested]**: logic needs operators (composition, converse);
intuition may do as well with its own operators or with plain vectors.

## Sparse readers

The relational testbed uses dense MLP readers; sparse48 (sparse fan-in with
RigL) belongs to the standard-network and shared-output line. The question
matters at integration, but the design must not rule it out.

**[derived]** Two conditions:

1. **Read `M_r a`, not M_r.** One entry of a matrix depends on the basis; a
   unit sampling 48 of 1,024 entries reads noise. `M_r a` is an ordinary
   d-vector. Same lesson as
   the user's rule that sense readers read more than one coordinate.
2. **Operators must keep coordinates meaningful.** A dense operator mixes
   every coordinate, so after one hop a sparse reader tuned to particular
   coordinates reads arbitrary mixtures. Basis-preserving operators avoid
   this: diagonal or complex-diagonal (ComplEx), small block-diagonal, sparse
   M_r (sparse fan-in moved into the space), elementwise XOR binding.

Sparse operators fill in when composed (k-sparse ∘ k-sparse → up to k² per
row), so apply hop by hop at k per coordinate per hop.

## Operator parametrizations

| Form | Storage / apply | Composition | Converse | Limitation |
|---|---|---|---|---|
| Full d×d (RESCAL) | d² / d² | product | transpose | most parameters; mixes the basis |
| Diagonal (DistMult) | d / d | elementwise | itself | symmetric only; ruled out |
| Complex diagonal (ComplEx) | 2d / d | elementwise | conjugate | |
| Rotations (RotatE) | d / d | add phases | negate | invertible: no many-to-one (parent-of) |
| Block-diagonal k×k | dk / dk | blockwise | blockwise transpose | k sets expressiveness |
| Low rank + diagonal | d(2k+1) | structured | swap factors | |
| Butterfly / Monarch | d log d | factor product | transposed factors | see [edge algebra notes](edge-algebra-notes.md) |
| Sparse | nnz | sparse product | transpose | fill-in under composition |

All **[familiar]**. Semiring choice for soft composition is independent of the
form: sum-product drifts over many hops; max-product or log-sum-exp keeps
"some path exists" semantics closer to boolean composition **[derived]**.

## Limits of the representation

Not a goal of this note (the goal is representation, not solving), but they
bound what the space can express:

- **Three variables.** Relation algebra expresses exactly the first-order
  statements needing at most three variables (Tarski and Givant)
  **[familiar]**. That covers chains, converse, closure, typing, hierarchies
  and boolean combinations of relations. It does not cover relations of three
  or more arguments (workaround: the event becomes an entity with role
  relations), rules joining more than three variables, or counting. Within the
  fragment the algebra is variable-free, so chain rules have no binding problem
  **[derived]**.
- **Errors compound over hops** with soft operators; cleanup to stored
  entities after each hop helps.
- **Monotonic:** defaults with exceptions and open-world negation need memory
  or another mechanism.

## Complexity and scaling

Every contract states how the mechanism scales:

| Item | Storage | Time |
|---|---|---|
| Entity | d | |
| Relation | K coefficients + shared K·d² bank | form M_r: K·d²; apply: d² (dense) or nnz |
| Pair code c(a, b) | K | K·d² (or one pass of the bank) |
| Hop of a chain | | d² per hop, applied to the vector |
| Meta-relation | K² (or J coefficients + J·K² bank) | K² per apply |
| Composition tensor | K³ | K³, factored if K is large |
| Boolean diagnostic readout | n² bits per relation | n²·d to form; bitset ops after |

Scales with the number of relations and d, not with entities squared. The
boolean readout is diagnostic only and is the one n² item.

## Prior work to review before a contract

All **[familiar]**; to be read per [literature review](literature-review.md):

- RESCAL (Nickel et al. 2011): bilinear relation operators.
- TuckER (Balažević et al. 2019); R-GCN basis decomposition (Schlichtkrull et al. 2018).
- Guu, Miller and Liang (2015), *Traversing knowledge graphs in vector space*:
  composition as matrix product, short-path training and long-path tests.
- DistMult, ComplEx, RotatE: which relation patterns each family represents.
- TensorLog, Neural LP, DRUM: differentiable boolean matrices with learned
  rule weights; the nearest neighbour to watch for symbolic-engine creep.
- Smolensky (1990), tensor product representations; Plate, holographic
  reduced representations; Kanerva, binary spatter codes.
- Box and order embeddings (Vendrov et al. 2016; Query2Box; BoxE).
- Edge Transformer (Bergen et al. 2021): triangular attention as neural
  relation composition; CLUTRR length generalization.
- NBFNet (Zhu et al. 2021); ULTRA (Galkin et al. 2024): relation
  representations from a graph of relations, transfer to unseen relations.
- Tarski and Givant (1987): relation algebra and three-variable logic.
- Sign-rank bounds on bilinear representability.

## Open questions

1. Do same-relation pair codes cluster around α_r with and without relation
   negatives, and do entities cluster by relational profile?
2. Does K below the number of relations produce relation clustering by
   behaviour, or only underfitting?
3. Does a relation taught only through `converse-of` get correct entity-level
   behaviour? Does learned N_conv approach the bank's permutation P?
4. Dense versus block-diagonal operators: does block-diagonal match dense on
   transfer? If so, it is the form that carries over to sparse readers.
5. Shared versus separate operators for intuition and logic.
6. Two spaces versus one (K = d).

## Proposed first check

A small synthetic check before any contract: entities in known classes,
relations in known families (including converse pairs and compositions), the
shared-basis model with and without relation negatives, and one relation
introduced only through `converse-of`. Measures: pair-code clustering around
α_r (cosine), entity clustering by class under each operator, entity-level
accuracy of the meta-introduced relation, and the gap between learned N_conv
and P. Time and storage reported per
[computation reporting](computation-reporting.md).
