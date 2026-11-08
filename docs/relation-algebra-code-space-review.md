# Review: relation-algebra code space

2026-11-09. Review of [the design note](relation-algebra-code-space-notes.md).
No experiment, contract, or implementation change.

Verdict: a credible shared-basis bilinear representation, but not yet a
relation-algebra representation with the claimed semantic guarantees.
Composition, clustering and meta-level transfer are separate hypotheses.

## Source check

Searches on 2026-11-09: “TuckER knowledge graph completion 2019 full
expressiveness parameter sharing”; “Traversing knowledge graphs in vector
space Guu Miller Liang 2015 compositional training”.

- **[read: primary source, introduction]** [TuckER](https://aclanthology.org/D19-1522.pdf)
  uses shared entity embeddings and a Tucker core, with parameter sharing
  across relations. It establishes expressiveness and evaluates link prediction.
  **[derived]** This supports the proposed score parametrization, not automatic
  geometric clustering, matrix-product semantics, or meta-only introduction.
- **[read: primary source, abstract and §§1–2]**
  [Guu et al.](https://aclanthology.org/D15-1038.pdf) recursively apply vector-space
  traversal operators, report cascading errors and improvements from compositional
  training, and interpret intermediate vectors as entity sets.
  **[derived]** Path supervision is an established comparator. Their results do
  not establish that this project's single-edge loss will acquire composition.

## Main findings

1. **[derived] Composition does not follow from triple scoring (lines 82–88).**
   With entity columns X, the score matrix is A_r = Xᵀ M_r X. Multiplying
   score matrices gives A_s A_r = Xᵀ M_s (X Xᵀ) M_r X, whereas the proposal
   scores a composed operator as Xᵀ M_s M_r X. These differ in general.
   Even equality here would give arithmetic composition of signed scores,
   not existential composition of thresholded truth values. Transpose does
   exactly reverse the bilinear score, but I scores entity inner products,
   not automatically logical identity. Treat operator products as a learned
   path representation and test them separately from single-edge accuracy.

2. **[derived] General relations require answer sets (lines 84, 197, 261).**
   If a has two different children b and c, one vector M_r a cannot equal
   both codes. It can score both highly as a query/set representation.
   Cleanup to a single stored entity discards branches and can destroy a
   valid later path. Define set/query semantics before using code regression
   or per-hop cleanup; include branching and merging in the first fixture.

3. **[derived] The loss does not force clustering (lines 112–143).**
   For α=(1,0), c₁=(1,T) and c₂=(1,-T) have equal positive scores but become
   nearly opposite as T grows. A larger positive dot product can reflect norm
   growth, not angular alignment. Low K restricts operator span, not distances
   between coefficients. An invertible change α'=Tα, c'=T⁻ᵀc preserves scores
   while changing cosine geometry. Read similarity through held-out behavior,
   or specify metric constraints and an explicit clustering objective.
   Entity substitutability also requires incoming as well as outgoing behavior;
   common null directions can preserve arbitrary entity differences.

4. **[derived] Meta-fact classification is not transformation learning
   (lines 159–168).** A high α_childᵀ N_conv α_parent does not imply
   α_child ≈ N_conv α_parent, much less M_child ≈ M_parentᵀ. Sharing codes
   creates a gradient path but does not identify its intended semantics.
   Specify whether introduction uses regression, a decoder, or optimization
   of a classification loss. Test a withheld relation against multiple
   grounded converse pairs, and include shuffled-meta-fact controls.
   If algebraic consistency may not be imposed, success must remain empirical.

5. **[derived] The coefficient space is not generally closed
   (lines 170–175).** Arbitrary learned bases need not contain I, transposes,
   or products in their span. Transpose closure of the span gives a linear
   coefficient map, not necessarily a permutation of the selected basis.
   Without closure, the proposed P diagnostic is undefined. Operator-space
   converse error is still meaningful. Complex-diagonal products commute,
   so this cheap arm cannot distinguish r;s from s;r under product composition.
   Include an order-sensitive path fixture before preferring it.

## Further corrections

- **[derived]** The entity basis-freedom formula preserves one application
  but not the complete tied bilinear model. For a'=Sa, score invariance
  requires M'=S⁻ᵀ M S⁻¹; these congruence transforms do not generally preserve
  matrix products. Composable state maps transform by similarity instead.
  The distinction is another reason to define state and scoring semantics.
- **[derived]** Removing raw r from an MLP does not prevent bypass: M_r a
  can encode relation identity for the MLP to decode. Use the bilinear scorer
  first, then compare any flexible reader on held-out paths.
- **[derived]** Max-product on latent coordinates sums/maximizes over latent
  features, not entity witnesses. Changing semirings does not by itself
  restore existential semantics, and changes the linear basis assumptions.
- **[derived]** Dense mixing does not make learned coordinates inherently
  meaningless to a sparse reader. Sparse-reader compatibility is an empirical
  question; block structure is a capacity/compute tradeoff.
- **[derived]** The model has not supplied Boolean union, intersection or
  complement, so claims about full relation-algebra expressivity do not apply
  to it. Unbounded transitive closure should not be identified with ordinary
  first-order expressibility.
- **[derived]** Dense readout construction costs O(nd²+n²d) after forming M,
  not just O(n²d). Enumerating answer candidates costs O(nd) after applying M.
  Cached matrices add O(Rd²) storage for R relations; otherwise construction
  costs O(Kd²) per relation use. Include entity storage O(nd), optimizer state
  and candidate retrieval in future computation reporting.

## Smallest useful next check

**[proposal]** Start with the bilinear scorer and shared bank alone. Compare
single-edge training with short-path training, and hold out longer paths,
relation compositions and one converse-introduced relation. Include branching,
merging and noncommuting relations. Report edge accuracy, complete answer-set
quality, held-out behavioral similarity, and operator converse error separately.
Use an unshared bilinear model and the current MLP as controls; exact Boolean
answers are an evaluation oracle. Sweep only a small declared set of K and d.
Any execution must report training, selection and evaluation costs under
[computation reporting](computation-reporting.md), separately from scientific
results. This review contains analytical arguments, not measured outcomes.
