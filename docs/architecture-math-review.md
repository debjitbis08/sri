# Mathematical review of architecture and next directions

2026-11-28. Review of [architecture and next directions](architecture-and-next-directions.md),
especially §§2–5. No training, checkpoint evaluation, numerical experiment, or benchmark was run.
The original note is left unchanged. Algebraic counterexamples below are **[derived]**;
source evidence is separately labelled. Empirical scores in §1 were not independently reproduced.

## Verdict

The note contains useful algebra, but P1–P6 are not six established results with the stated
research exclusions. P1's nullspace identity and P3's candidate-recall inequality survive;
P6's finite closure argument survives with qualifications. P2's counting argument, P4's
symmetry-to-collapse inference, and O3's proposed per-operator nuclear norm are incorrect.
Several other claims need narrower assumptions. Do not use these statements to permanently
exclude experimental directions as §5 currently proposes.

## Second pass on the revised note (2026-11-28)

The revised B1–B4 identities, containment denominator, permutation counterexample,
symmetry correction and narrowed antipodal argument address the main first-pass issues.
The following findings refer to the revised note; the sections below this addendum review
the original draft. No training or numerical experiments were run in either pass.

1. **The new metric correction is incorrect (§3.3, line 224). [derived]** Write
   G=EE^T. Under E'=AE, G'=AGA^T and M'=A^{-T}MA^{-1}. The proposed M_r G^{-1} M_s
   does not transform by congruence. Already for A=aI it scales as a^{-6}, rather than
   a^{-2}. The covariant contraction is M_s G M_r for an r-then-s path under the
   destination-row/source-column convention:

   \[
   (E^T M_s E)(E^T M_r E)=E^T M_s G M_r E.
   \]

   This contracts real scores, not Boolean relations: thresholding and Boolean
   composition do not commute with this operation. Also G^{-1} need not exist:
   the 64-dimensional linear view has rank at most 11. The simplest safe change is
   to keep the proposed containment invariants entirely on thresholded entity graphs.
   Even the correctly transforming contraction requires a specified invariant scalar
   comparison; ordinary Frobenius comparisons remain orthogonal-basis-only.

2. **The summary still asserts the retracted impossibilities (§1.1, lines 34–42).
   [derived]** “Compositions cannot be compressed” and “requires step-by-step hops”
   conflict with §4.2's counterexample. Replace these with failure in the tested bank
   and training setting. “Cannot represent parity/XOR” likewise needs the exact
   encoder, branch and target restrictions, rather than a blanket statement about
   linear codes. Failed training by itself is not a representation lower bound.

3. **Pairing does not mathematically require sparse storage (§4.2, lines 337–338).
   [derived]** N²>N forbids putting all pairs inside the same fixed N-element universe;
   it does not forbid adding a separate sort of N² pair nodes. Sparse/on-demand storage
   is a computational choice. If full quantification over pairs is claimed, on-demand
   creation must supply every required witness; storing only observed events does not
   inherit full pairing completeness. Say “we prefer sparse storage for cost reasons,”
   with the semantic limitation explicit.

4. **B4's application to fsnap still equates AdamW decay with an explicit nuclear-norm
   objective (lines 305–306). [implementation read; derived]** `FPred` uses full d×d
   U,V factors and `fit` uses AdamW (`experiments/memory_interface_general_probe.py`).
   Full-rank Q is representable in fsnap too. The variational identity concerns an
   infimum of explicit squared-Frobenius penalties, not the exact finite AdamW dynamics.
   Nuclear norm is a rank surrogate, not rank itself. Report the underfitting observation
   separately from the hypothesis that spectral shrinkage caused it; the cited experiment
   does not establish that these target relations require full-rank operators.
   **[abstract]** The distinction between adaptive weight decay and L2 objectives is
   explicit in [Loshchilov–Hutter](https://arxiv.org/abs/1711.05101).

Smaller precision issues remain:

- **[derived]** §2.1's FO³ equivalence needs complement relative to the full universe
  square, or an explicitly specified many-sorted signature with all needed type products.
  Arbitrary learned type masks do not automatically supply unrestricted negation.
- **[derived]** §3.1 still gives O(b^(L/2)) without the balanced-branching assumptions
  now acknowledged in §5. With forward depth t, the tree-style estimate is
  O(b_+^t+b_-^(L-t)), before per-expansion costs, with comparable frontier memory.
- **[derived]** B3 should say state-set truncation invalidates the theorem's premises,
  rather than suggesting it merely changes ground-truth accuracy. Fixed per-node
  truncated adjacency lists still define a graph; truncating the accumulated set is
  different and can lose inflationarity or monotonicity.
- **[derived]** B2's “wider single-branch matrix set” is relative to a *fixed* shared bank.
  If the bank itself is free, even one basis matrix can realize any one operator;
  the restriction is on representing the whole family jointly.

Additional search record: 2026-11-28, “site.arxiv.org Weisfeiler Leman k variable
counting logic k+1” and “site.arxiv.org Decoupled Weight Decay Regularization Adam
L2 regularization not equivalent”. **[abstract]**
[The Iteration Number of the Weisfeiler–Leman Algorithm](https://arxiv.org/abs/2301.13317)
supports the revised k-WL / C^(k+1) correspondence. These checks do not establish the
note's architecture-specific regularization or pairing claims.

## P1: correct nullspace, overstated statistical conclusions

**[derived]** With U = colspan(E), the exact dimension is

\[
\dim(U\cap\ker E_S^T)=\operatorname{rank}(E)-\operatorname{rank}(E_S).
\]

The stated lower bound and perturbation invariance are correct for unrestricted matrices
and fixed E. This is nonidentifiability of unrestricted scores, not an impossibility of
learning a restricted target family such as parity. Nor does m > rank(E) ensure that E_S
spans E: the selected sources must actually span it. Rank 64 for a particular learned
nonlinear table needs measurement, not merely its width.

For an objective consisting only of told-row loss plus lambda times the squared Frobenius
norm of each unrestricted Q, project Q on the right onto span(E_S). All told scores stay
unchanged and the penalty strictly decreases unless Q already vanishes on its orthogonal
complement. Thus every global minimizer annihilates that complement. Uniqueness does not
follow: a strictly convex penalty added to a nonconvex loss need not produce a strictly
convex objective. Multi-branch heads also have branch-permutation symmetries.

This projection need not remain inside a fixed shared operator bank. The actual Snap
optimizer uses AdamW, not explicit minimization of the claimed regularized objective
(`experiments/memory_interface_v6_snap_pilot.py`, `snap_opt`). Its finite training trajectory
is not this global-minimizer theorem. Other priors besides shared bases and explicit
sparsity can constrain otherwise unobserved directions. P1 does not justify the blanket
51-row parity prohibition or a causal explanation of the measured lin/nl gap.

## P2: cardinality does not establish a representation lower bound

**[derived]** A low-dimensional real logit space can contain very many threshold patterns.
Counting permutation matrices does not lower-bound the dimension of their representing
logits. Biases also add a possible constant direction to the stated logit-space bound.

An explicit counterexample covers the very signed-coordinate permutation family invoked
in P2. For z,y in {−1,+1}^P and any signed permutation matrix T, use normalized codes
E_z = z/sqrt(P) and the single-branch score

\[
s_T(z,y)=P E_y^T T E_z-(P-1)=y^TTz-(P-1).
\]

This is 1 when y=Tz and at most −1 otherwise. All 2^P P! permutation relations, and all
their compositions, are therefore represented by a shared P²-dimensional matrix bank
and one bias. Here P² grows only polynomially while n=2^P. This does not establish that
the project's particular fixed learned bank represents its parity compositions; it
disproves the proposed counting proof. A valid impossibility result needs a lower bound
for the particular sign patterns and encoder/bank constraints.

The spherical-cap argument also does not prove a branch lower bound on finite memory.
Logsumexp is not exactly max: two branch scores of −0.1 yield a positive aggregate although
neither cap accepts. Complement geometry for a hard union does not directly describe this
head. Finite stored points can behave differently from the whole sphere, and degeneracies
invalidate an unconditional claim that the complement cannot be a single cap.

Readout intersection via min and union via max are exact for predicates l>0. Complement
is l<=0, however, so −l>0 mishandles ties. Negate the Boolean decision or specify a no-ties
assumption. These operations cost O(1) per already-scored pair, not per complete answer set.

## P3: recall theorem valid; redundancy and speed conclusions unproved

**[derived; implementation read]** The inference equations match `View.logits` and
`LogMixture` in `experiments/memory_interface_v6_snap_pilot.py`. In evaluation mode,
a convex mixture of sigmoid probabilities above 1/2 implies one positive view logit;
logsumexp(x)<=max(x)+log K then gives exactly the stated threshold. Exhaustively returning
all keys satisfying any branch threshold has 100% recall relative to heads-all.

That guarantee is not a guarantee for approximate nearest-neighbor search, fixed top-k
retrieval, or a capped candidate list. It also does not bound candidate count: the
candidate set can be the entire memory. A direct scan costs O(VKnd) per source once queries
are formed; dense query formation costs O(VKd²) for materialized operators. Any faster
index needs its own cost and recall analysis. There is no derived 2.3× training speedup.

Snap uses unrestricted Q matrices, whereas View restricts jointly learned operators to
a shared bank and its transposes. They have the same bilinear scoring form, not necessarily
the same constrained hypothesis class. No theorem says unrestricted Snap can only perform
worse. A separately optimized proposer can also change retrieval selectivity. Retain the
head-query experiment as a useful baseline; measure recall, candidate count and total cost.

## P4: permutation invariance does not imply coordinate collapse

**[derived]** Assuming exchangeable reader states as well as sampling/regularization,
the expected objective is permutation invariant. Its gradients are equivariant:

\[
\nabla J(PE)=P\nabla J(E),
\]

not identical across coordinates at an arbitrary E. Symmetric objectives can have
asymmetric minima. Even the symmetric scalar objective
(a²−1)²+(b²−1)²+(a+b)² has minima (1,−1) and (−1,1), not identical coordinates.
Thus the symmetry argument alone does not prove the claimed collapse or rule out
spontaneous specialization. The observed collapse remains empirical evidence.

Whitening/decorrelation penalties are themselves permutation invariant, so the suggested
remedy is not generally an example of breaking S_d symmetry. It constrains covariance.
A theorem for the specific disrupted-reader dynamics would require additional assumptions
about losses, encoder capacity, initial conditions and optimization.

## P5 and §2: distinguish logic expressiveness from memory representation

**[abstract]** Brogni and Joosten's translation work concerns three-variable first-order
logic and relation algebra; it does not establish the note's extension with transitive
closure. **[derived]** Closure is an additional operator: calling the language FO³ “with
closure” does not permit using an ordinary FO³ pebble-game theorem without a new argument.
On each fixed finite domain, binary closure can be unrolled into a finite union of powers,
which can support a separate finite-structure argument; this is not a uniform FO definition
over all sizes. The WL, counting and closure claims need their exact language and proof.

Pairing requires projection functionality and enough pair witnesses, not just two named
role links. A finite universe U of size N>1 cannot contain a distinct pair object for every
element of U×U: N²>N. Typed pair nodes can cover a fixed base domain at quadratic cost;
nested tuples require additional construction and storage. Full logical encodability is
not an implementation theorem for a fixed finite event store.

Likewise, not every four-argument relation needs new tuple nodes: for example,
A(a,b,c,d) iff R(a,b) and R(c,d) can be evaluated by two binary tests. Arbitrary higher-arity
relations need an encoding or a richer interface; special decomposable relations need not.
First-order definability is also not identical to computability. Computational universality
requires a specified machine/configuration encoding, memory growth and execution semantics.

The claim that no finite primitive signature is universal is too broad (the note itself
mentions membership). The defensible claim is that combinators alone cannot supply arbitrary
unobserved contingent facts. Identity is a constant rather than an operation, and intersection
is redundant given union and complement; this is a useful toolkit, not a proved minimal one.

## P6 and §3.3: distinguish symmetry bounds, identification and stopping

**[derived]** Automorphism-invariant predictive probabilities are equal within an orbit.
The 1/orbit-size top-1 bound needs a symmetric distribution over the unknown correct
alignment or invariant random tie-breaking. Equal scores alone do not bound accuracy on
an arbitrarily selected labelled benchmark. Use <=, not a strict inequality; equality is
attainable. Use the relevant orbit or stabilizer, not just total group size. Fixed relation
names and freely permutable relation names define different groups.

Exactly isomorphic structures have an isomorphism set of cardinality |Aut| once one
isomorphism is chosen. Coarse invariant matching need not reduce candidates to that set.
The information bound log_n G for entity anchors is only necessary. It is not sufficient:
the natural S_n action needs n−1 fixed entities to kill its stabilizer. Pure relation
symmetries may not be removable by entity anchors at all. A log_2 G binary-query lower
bound is a worst-case information bound assuming identification is possible. O(log G)
sufficiency requires queries capable of suitably balanced splits, which was not assumed.

For exact image under a fixed relation, F(S)=S union R(S) is monotone and inflationary.
Iteration reaches the least fixed point *containing S0*, not the global least fixed point
(which is empty). There are at most n−|S0| strict expansions and at most one further hop
evaluation to certify equality. With exact graph images, expansion depth is the greatest
finite shortest distance from S0 to a reachable vertex. “Diameter” needs a convention for
disconnected/directed graphs. Top-k truncation or changing retrieval need not define the
same monotone operator; stopping proves closure of the implemented relation, not accuracy
against ground truth. A fixed erroneous graph also reaches a fixed point.

## §3.3 and O2: composition signatures do not certify the claimed laws

**[derived]** The overlap |(R;S) intersect T|/|T| equals one iff T is a subset of R;S
(for nonempty T), the reverse of the claimed inclusion. Test (R;S) subset T using
|(R;S) minus T|=0, or normalize overlap by |R;S| with an empty-set convention.
Equal coarse signatures are candidate evidence, not proof of preservation of all laws.

O2 changes the definition: ordinary A_r A_s counts witnesses, whereas Boolean composition
tests their existence. Its unnormalized Frobenius inner product is not the earlier ratio.
Specify one tensor before asking about completeness. A simple counterexample to completeness
of degrees plus the O2 tensor for a single undirected relation is C8 versus two disjoint
C4s: both have eight degree-two vertices and tr(A³)=0, but are not isomorphic. Longer traces
can distinguish this example; it does not refute completeness of every possible invariant.

Adjacency invariants survive node permutations. Frobenius inner products of learned
operator products survive orthogonal conjugation, not arbitrary basis changes. Moreover
bilinear score matrices transform by congruence under an encoder basis change, so their
ordinary products are not automatically coordinate-invariant representations of relation
composition. A metric or a precise operator interpretation is needed. tr(A^m) counts
closed walks, not simple cycles. Implication probabilities need a sampling convention and
can be dominated by vacuous cases; conditional violation rates are often more informative.

## O1 and O3: fix the proof targets

**[derived]** O1's antipodal contradiction holds for a common accepted target j at z and
−z with a single branch and b<=0: its two scores sum to 2b<=0. Evenness of just some output
bits does not by itself ensure the full target is shared. Define the precise parity relation,
ambient dimension, nonzero normalization denominators, target coding and margin. Branch
requirements need not depend only on the number of parity outputs.

For O3, stack vec(M_rk) as columns of X and vec(B_h) as columns of D, giving X=DC.
**[read: Rennie–Srebro, Lemma 1; derived application]** For unrestricted factors and
H>=rank(X),

\[
\inf_{DC=X}\frac\lambda2(\|D\|_F^2+\|C\|_F^2)=\lambda\|X\|_*.
\]

This is a nuclear norm on the matrix of vectorized operators, not the individual d×d
operators. For one operator it is lambda||M||_F. Taking M=I_d gives lambda sqrt(d),
not lambda d, directly disproving the proposed individual-operator nuclear norm.
Transpose tying changes the factorization constraints and needs separate treatment.
Neither this identity nor Frobenius shrinkage proves the claimed ordering of distractor
margins or suppression of off-manifold directions. Those need data/distribution assumptions.

## Computational qualifications and practical consequence

**[derived]** Bidirectional O(b^(L/2)) search presumes suitably balanced forward/reverse
branching, available reverse edges, and unit hop costs; include memory of the same order
and actual candidate-verification costs. It is not a bound for arbitrary program induction.
Exact automorphism enumeration can have factorial output size; group order/orbits may be
computed without listing all elements, but are not a cost-free prerequisite.

Retain exact converse, Boolean readout combinations, fixed-point graph traversal, and
P3's exhaustive threshold baseline as concrete proposals. Replace permanent “never”
exclusions with their actual model assumptions and empirical evidence. The proposed
5-second/30-second checks and training-speed ratios need measurements under
[computation reporting](computation-reporting.md).

## Source record

Searched 2026-11-28: “relation algebra three variable first order logic pairing quasi
projections Tarski Givant”; “Srebro matrix factorization Frobenius norm trace norm
variational characterization”.

- **[read: §2.2, Lemma 1]** Rennie and Srebro (2005),
  [Fast Maximum Margin Matrix Factorization for Collaborative Prediction](https://home.ttic.edu/~nati/Publications/RennieSrebroICML05.pdf).
  Establishes the variational nuclear norm for a matrix product. The application to stacked
  operators above is our algebraic derivation, not a result about this project's margins.
- **[abstract]** Brogni and Joosten,
  [Translating Three-Variable First-Order Predicate Logic to Relation Algebra](https://arxiv.org/abs/2308.02513).
  Reports an FO³-to-relation-algebra translation implementation. Does not verify the
  stronger closure, pairing-memory or computational-universality claims in the note.
- **[search abstract only; full page returned 403]**
  [Three-variable statements of set-pairing](https://www.sciencedirect.com/science/article/pii/S0304397504001793).
  Describes formal pairing and conjugated projections; the precise quasi-projective theorem
  was not independently re-proved in this review. Keep its application conditional on the
  projection and witness axioms rather than treating arbitrary event links as sufficient.
