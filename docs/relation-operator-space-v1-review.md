# Review: relation operator space v1

2026-11-09. Review of the unfrozen [draft](relation-operator-space-v1.md).
No runner exists at review time; no experiment run. Findings below are
**[derived from the draft]** unless explicitly tagged otherwise.

Verdict: the reduced scope and separate readouts address the earlier review,
but the label policy and decision rule need revision before freezing.

## Findings requiring changes

1. **High: specify held-out-label masking and reconcile the two targets
   (lines 59–65, 93–97, 186–189).** Full 1-N BCE against taught-graph labels
   assigns zero to held-out positives unless explicitly masked. This trains
   against the held-out-edge gate. Path targets can also mark an answer
   reachable only through a held-out edge as false. Even with edge masking,
   a model recovering full-graph edges can be penalized against taught-graph
   path answers. Use separate composition and completion tracks: for the
   clean composition track teach all edges and hold out path types/lengths;
   for completion mask withheld facts and explicitly define path-label
   availability. Alternatively retain the taught graph as the complete target
   and remove full-graph recovery from its primary gate.

2. **High: order and identity diagnostics need eligibility masks
   (lines 139–141, 188).** On the full cycle, step;flip ends at -i-1 and
   flip;step at -i+1. These differ for every i modulo 16. However, after edge
   withholding one or both paths may be empty, so there is no unique answer
   to compare. Define order eligibility as both oracle sets nonempty and
   distinct, report coverage, and use exact set metrics elsewhere.
   On the taught graph, flip;flip is identity only where both required flip
   edges remain. Its unconditional self-top-1 metric conflicts with empty
   query rejection. Evaluate identity recovery only on eligible starts and
   report empty cases separately. The full-graph control avoids these holes.

3. **High: the edge-generalization gate is not justified by the fixture
   (lines 39–53, 166–169, 186–196).** A relation's structural shape does not
   determine missing entity assignments. Objects have learned IDs, not
   ownership or location features; the two-converse holdout removes the
   direct evidence for a family edge. Multiple completions can agree with
   supplied facts. There is no established basis for 0.95 held-out F1, or
   for diagnosing its failure as a parametrization failure. Gate composition
   on fitting its taught edges. Report completion separately; use deliberately
   redundant evidence or a documented identifiability argument if completion
   is to become a required capability.

4. **Medium: whitening changes scale and the tested target remains Boolean
   (lines 87, 175–177).** For C=XXᵀ/n and W=(C+εI)^(-1/2), the transformed
   table Y satisfies YYᵀ=n C(C+εI)^(-1), approximately nI, not I. Thus
   arithmetic score-matrix composition differs from latent composition by
   approximately n^(h-1), even in the well-conditioned limit. At zero
   threshold that positive factor does not affect signs, but it affects BCE
   magnitudes and calibration. State this explicitly, specify normalization,
   and label improvement as a hypothesis: whitening does not remove signed
   cancellation or turn score multiplication into Boolean composition.

5. **Medium: unit entity codes do not fix coefficient geometry
   (lines 86, 157–160).** The change α'=Tα with a corresponding inverse change
   to the basis bank preserves every M_r and therefore every unit-arm score,
   while changing coefficient cosines. Entity normalization leaves this
   freedom intact. Remove coefficient cosine as an identified semantic
   measurement, label it parametrization-dependent, or constrain the bank's
   metric. Also specify what relation classes/neighbors it is compared to;
   the four entity classes cannot label the eight relation coefficients.

6. **Medium: freeze sampling and metric definitions before implementation
   (lines 73–75, 93–97, 127–160).** The fixed quota is not given; edge and
   path query sampling weights, allowed starts, and handling of empty training
   queries are unspecified. Define macro versus micro aggregation, whether
   empty queries enter F1, whether empty false-positive rate is per query or
   per candidate, and tie/undefined-correlation conventions. Otherwise many
   empty or out-of-domain queries can dominate aggregate quality. Define
   held-out-edge AP/F1 candidate masks so known training positives are not
   counted as false positives. Report nonempty and empty strata separately.

## Other corrections and limitations

- **[derived]** Prediction labels should distinguish hypotheses from proofs.
  Successful optimization in every arm, little loss at K=4, and entity-set
  accuracy following edge accuracy to the power h are not derived results.
  Branching, merging, false positives and correlated errors invalidate that
  simple power law as a general answer-set prediction.
- **[derived]** Selecting one learning rate using RESCAL training AP is a
  declared common-recipe comparison, not a calibrated comparison of capacity.
  AP can tie while thresholded BCE/F1 differs. Specify a tie-break and report
  training fit before attributing arm failures to representational limits.
- **[derived]** Behavioral similarity needs a type-only comparator: most
  profiles share large blocks of zeros outside their domain/range. Report
  within-type similarity as well as class recovery. Jaccard on two empty sets
  and correlations of constant profiles need explicit conventions.
- **[derived]** “All arms share entity tables” should mean independent tables
  with matched initialization, not parameters shared between fitted arms.
  Define Gaussian variance versus standard deviation, positive temperature
  parametrization and zero-norm handling, and empty entity-set readout output.
- **[derived]** The generic training complexity excludes whitening, MLP and
  optimizer/backward constants. List arm-specific terms; similarity score
  construction also needs O(Rnd²) before O(Rn²d). A bitset oracle should state
  word size if claiming the word-parallel improvement over O(n³).
- **[derived]** Dihedral representability does not prove exact fit of the
  edge-deleted graph, its decision threshold, or all other relations within
  the same small bank. The fixture is still a useful empirical test.

## Source verification

2026-11-09: reopened [Query2Box's primary-source abstract](https://arxiv.org/abs/2002.05969)
and the [Guu et al. publication page](https://aclanthology.org/D15-1038/).
Earlier Guu section reading is recorded in the preceding review.
**[abstract]** Query2Box motivates representing query answer sets as boxes and
reports a dimensionality lower bound for disjunction, with a DNF workaround.
**[derived]** This does not support the blanket wording “point queries cannot
represent unions”: the scoring family, dimension and requested set family
matter. Cite the theorem's assumptions or soften that claim.

## Recommended minimal revision

Use the full synthetic graph for the first composition check, supervise edges
and selected length-2 paths, and hold out the other path types and longer
lengths. Keep the same model arms if desired. Gate on training-edge fit,
nonempty path F1 and query-level empty-set rejection; define order and identity
eligibility. Put missing-edge completion in a separate diagnostic or later
contract. This cleanly answers the draft's stated primary composition question.
