# Review: set operators v1

2026-11-09. Review of the unfrozen [draft](set-operators-v1.md). No training,
checkpoint analysis or contract changes. Claims below are **[derived from the
draft]** unless separately tagged.

Verdict: a useful test of the intermediate-format hypothesis, but the high-d
control, failure diagnostics and decision wording need correction before freezing.

## Findings

1. **High: the exact construction is not a guaranteed control for these arms
   (lines 43–47, 90, 144–145).** The orthogonal-code argument supplies a separate
   exact matrix for each relation. The experiment instead requires every matrix
   to lie in a four-dimensional shared span. Orthogonality of entity codes does
   not remove that restriction. Under orthogonal codes, the map from an adjacency
   matrix A to XᵀAX is injective, so linearly independent adjacency matrices
   require equally many independent operator directions for that construction.
   Nor does near-orthogonality alone imply suitable learned operators, bias,
   margins or successful optimization. Finally, linear set-map is deliberately
   inconsistent on merges: it cannot both map the two singleton predecessors
   to x_b and their sum to x_b. A learned d=128 pass is not guaranteed.
   Add a no-training orthogonal-code, free-matrix count baseline with beta=-1/2
   to validate the oracle/readout. If high-d learned failure is to diagnose
   learning rather than the shared-bank restriction, include a small free-matrix
   set-trained control. Label high-d learned success as a hypothesis.

2. **High: measure canonical set decoding and single-hop set fit before
   interpreting chain failure (lines 102–105, 130–136, 153–163).** The inherited
   fit precondition tests singleton facts. It does not show that the set
   operators learned their own training task, or that the promised format is
   readable. Directly score c(S), with no operator, against membership in S.
   Separately evaluate h_r(c(S)) on fresh single-hop sets, split by set size,
   relation and empty/nonempty output. For a failed chain, feed the exact
   intermediate set code into the next hop as a diagnostic. This separates
   unreadable codes, inadequate single-hop learning and accumulated state error.
   Without these reads, a failure cannot establish that set composition itself
   is the obstacle. The canonical-code test is particularly important for
   set-map: a correctly matched target may still decode badly at d<n.

3. **Medium: oracle-size top-k is not an upper bound on cutoff F1
   (lines 82–86).** Suppose there are two true answers at ranks 1 and 3.
   Top-2 gives F1=0.5; top-3 gives F1=0.8. Keep oracle-size as a diagnostic
   with supplied cardinality, but do not call it the best threshold can do.
   If calibration headroom is the question, report best F1 over all distinct
   score thresholds per query, explicitly oracle-assisted and unusable for
   deployment. Include the predict-none option and ties. The proposed relative
   cutoff is also brittle: when max score is positive it always accepts at
   least one candidate; when negative it accepts none. It cannot rescue an
   empty query with a positive maximum. Stage 0 should not identify calibration
   as the sole cause from nonempty ranking alone.

4. **Medium: input coverage does not cover the intended intermediate states
   (lines 69–71, 122–123).** Training inputs have sizes 1–8, never zero.
   Yet empty sets occur between hops and must remain empty. Branching can also
   produce sets larger than eight even from trained-size inputs; linear arms
   produce multiplicities after merging, not canonical binary set sums.
   Declare empty-input handling and measure training/test intermediate set
   sizes and, for count arms, multiplicities. Including empty inputs requires
   no composition supervision. If g has no biases, h_r(0)=0 by construction,
   but correct rejection still depends on beta and approximate empty outputs
   may drift. Test that boundary explicitly rather than relying on terminal
   empty-answer scores. Distinguish these distribution shifts from unseen
   relation combinations.

5. **Medium: the decisions overstate what this fixed recipe can establish
   (lines 159–165).** A pass only at d=64 or 128 is consistent with a capacity
   limitation, but also with optimization or the K=4 restriction. A pass only
   in set-self shows that paired supervision helped this recipe; it does not
   prove that combinations are necessary. Stage 0 diagnoses old checkpoints,
   so it cannot by itself diagnose a failed Stage 1 model. Use Stage 1 reads
   for that decision. Further, a singleton-chain pass with failing set-chain
   tests supports only the tested reachable sets, not a generally reusable
   set operator. Make a small in-range set-chain gate a prerequisite for the
   broader claim, or explicitly narrow the integration conclusion.

6. **Medium: Stage 0 distances use a format v1 never promised
   (lines 77–79).** V1 did not train M_r a to equal the sum of answer codes.
   Distance from that sum is descriptive, not proof of why its scores fail.
   More generally, bilinear-score-preserving changes of entity coordinates
   can change this distance. State this limitation, and define zero-norm
   cases for empty answers and cancellation. At Stage 1 hops 2–3, specify
   whether residuals compare a free-running state with the cumulative oracle
   set or an operator fed an exact intermediate code; both are informative,
   but they answer different questions.

## Smaller corrections

- Background: v1 did not fit edges in every operator arm. Whitening failed,
  and several path-trained arms missed the fit precondition. Preserve that
  limitation rather than saying every arm reached 1.00.
- The MLP formula has no biases, but its parameter count includes 3d bias
  parameters. Choose explicitly. With biases, h_r(0)=0 is not structural;
  zero W2 alone also does not guarantee an identity start unless its output
  bias is zero. Specify W1 initialization and Gaussian variance conventions.
- Raw off-diagonal Gram mass depends on norms and can fall through shrinkage.
  Report a normalized Gram statistic plus diagonal norms. Specify zero-vector
  conventions. The readout beta and score margins are useful calibration reads.
- Fix evaluation seeds and set sampling before training; state whether the
  30 sets are per size stratum, how repeats are treated, and use the same
  evaluation sets across arms. Newly sampled sets are not necessarily unseen
  by identity; disclose overlap if calling them held out.
- A set of several true answers is not necessarily epistemic uncertainty.
  “Alice has two children” can be completely known. Keep answer multiplicity
  separate from unknown truth in the integration discussion.
- Scaling: count operator construction/cache cost, input encoding, backward
  work and smoke cost. Compare with cached edge scores and sparse adjacency
  traversal as computational baselines, not only repeated neural evaluation
  of every intermediate entity. Those baselines remain diagnostics. A fixed
  d<n at one n does not establish a scaling advantage; d proportional to n
  likewise does not decide every constant-factor or workload tradeoff.
- Training new arms on more single-hop set targets adds supervision and oracle
  generation work. Report generated facts/sets, candidate labels and exposures
  alongside equal update counts; the declared runtime separation is appropriate.

## Source check and interpretation

2026-11-09: directly reopened primary-source abstracts for
[CQD](https://arxiv.org/abs/2011.03459) and
[TensorLog](https://arxiv.org/abs/1605.06523); no additional search queries.
**[abstract]** CQD composes pretrained link predictions using gradient-based
or combinatorial search, without a large training set of complex queries.
**[derived]** It is a relevant alternative, not the identical algorithm or
benchmark setting as the local thresholded entity-set diagnostic.
**[abstract]** TensorLog compiles clauses into differentiable message passing
and recursively composes the resulting functions.
**[derived]** The draft's unnormalized path-count construction is a useful
special-case analogy; the abstract does not establish full equivalence to
TensorLog's probabilistic semantics. State the exact linear construction
independently of that attribution.

## Recommendation

Keep the main no-combination-supervision question. Before committing to all
128 fits, define the canonical decoder and fresh single-hop set diagnostics,
add the exact untrained control, correct cutoff interpretation and make
decisions conditional on successful acquisition. These changes make either a
pass or a failure substantially easier to interpret without teaching every
composition or redesigning the proposed mechanism.
