# Set-operator checkpoint

2026-11-14. Checkpoint for the relation-operator line, from the
[relation-algebra design note](relation-algebra-code-space-notes.md) (2026-11-08) to
[fold-in headroom v1](set-fold-in-headroom-v1-results.md) (2026-11-14). Written to close the fold-in series and
take stock before the split-code study. It summarizes; each claim's evidence and caveats are in the linked results.

Everything here is **evidence on four reused seeds** (450–453), on one synthetic world and its two enlarged
families. Contracts were frozen for most studies, but no claim has been confirmed on fresh seeds or a second
fixture.

## Setting

- **World.** Synthetic people, objects, places and positions: 86 entities and 284 facts in the base fixture, with
  branching (`child`), merging (`parent`), symmetric, order-sensitive (dihedral) and arbitrary (`likes`) relations.
  Every edge is told. Held-out items are combinations of relations, never facts.
- **Enlarged families.** `copies` (s disjoint copies of the base) and `grown` (larger trees and cycles), s = 1, 2, 4,
  8; n = 86 to about 700.
- **Model.** One code per entity (table n × d). A set is the sum of its members' codes. Each relation is a linear
  operator mixed from a shared bank of K = 4 matrices (4·d² parameters). A hop is `M_r c`. Membership is decoded by
  a score against every entity code and a threshold.
- **Training.** Single facts on sets of entities, with a membership loss and a mapping loss (the hop's output
  should equal the code of the answer set). No combination is taught.
- **Executor.** Since 2026-11-09: decode to a boolean set, threshold per relation, and re-encode between hops
  ("hard re-encoding"), with a built-in stop rule for closures.

## What the line set out to answer

From the user's directions (2026-11-07 and 2026-11-08) and the design note:

1. **A code space in which a relation has operations**, not a point: composition, converse, applicability. Equality,
   is-a and applicability had failed in the dual-route testbed for one reason, missing relation meaning.
2. **Will pressure make examples of the same relation, and entities, cluster?**
3. **A representation, not a solver.** No symbolic engine in the system.
4. **How the mechanism scales** (asked of every contract since 2026-10-31).
5. **New learning without losing old** (the fold-in series, from 2026-11-10).

## Established on this fixture family

1. **Operators trained on single facts compose when the mapping loss is used.** A linear shared bank passes every
   gate at d = 64 for n = 86 in 3 of 4 seeds (held-out 2-hop 0.93, 3-hop 0.97, 4-hop 0.99), with no combination
   taught. Without the mapping loss, single hops are learned (0.96–1.00) and chains leave the set format (held-out
   2-hop 0.01–0.13) ([set operators v1](set-operators-v1-results.md)).
2. **Re-encoding between hops repairs chains up to single-hop accuracy.** copies8, d = 384: `child/child/child`
   0.11 → 0.98 ([re-encoding post hoc](set-operators-reencode-posthoc.md)). No learned processor between hops
   outperforms it ([processor v1](set-processor-v1-results.md)).
3. **Converse is the transpose, within types.** Single-start converse queries are exact with no converse data.
   Every false positive lies outside the source type ([converse v1](set-converse-v1-results.md)).
4. **Types can be read from operator geometry.** Gates on the operator-response profile (‖M_r x‖ per relation) let
   held-out `likes` and `step` reuse taught types on unseen copies (agreement 1.000), and typed transpose matches
   the oracle (converse F1 0.98–0.996, chains 0.96–0.97 at d = 384). Gates on raw codes fail
   ([types from operator geometry v1](set-types-geometry-v1-results.md)).
5. **The raw code carries which copy an entity is in; the response profile carries its type.** Raw codes: copy
   identity 0.93–1.00 (objects), type 0.35–0.71. Response profile: type 0.97–1.00, copy identity near chance
   ([geometry post hoc](set-types-geometry-posthoc.md)).
6. **Single-hop accuracy is a function of d/n.** Over n = 86 to about 700 in both families, single-hop set F1 is
   about 0.50 / 0.77 / 0.87 / 0.98 / 1.00 at d/n = 0.19 / 0.28 / 0.37 / 0.56 / 0.74. The passing dimension is about
   0.55 n; the growth exponent is in [0.66, 1.00] and not determined
   ([scaling v1](set-operators-scaling-v1-results.md); [direction review](direction-review.md), finding 1).
7. **Score scale follows multiplicity.** Positive scores grow with the number of paths, so one threshold trades
   singletons against large sets ([score post hoc](set-operators-score-posthoc.md)). Count-valued mapping targets
   remove the upward-hop shrinkage (one hop 0.81 → 0.97)
   ([count target v1](set-operators-count-target-v1-results.md)).
8. **A copy reset after convergence is re-acquired within a few hundred updates while the operators train**
   ([extensible base v1](set-extensible-base-v1-results.md)).

## The fold-in series (closed)

Question: can a ninth copy be added to a trained copies8 system without changing old answers? Nine studies and
follow-ups, 2026-11-10 to 2026-11-14.

| Finding | Where |
|---|---|
| With frozen operators and the base loss, the copy is not placed (single-hop F1 0.69–0.72). The cause is the detached mapping term's update field, not initialization or exposure. | [new entities v1](set-new-entities-v1-results.md), [mapping post hoc](set-new-entities-mapping-posthoc.md) |
| Differentiating the mapping target satisfies it by shrinking the new codes. Gain × norm² against a fixed threshold is the binding quantity. | [undetached](set-new-entities-undetached.md), [multi-step fold-in v1](set-multistep-fold-in-v1-results.md) |
| Membership loss alone (BCE) places the copy with frozen operators (0.98–0.99). | new entities v1 |
| Letting the operators move places the copy (P1 0.98–0.995). Replay at 1/9 is catastrophic for old answers (18–25% changed). | [co-adaptive fold-in v1](set-coadaptive-fold-in-v1-results.md) |
| Resetting codes during base training does not make the base easier to extend. | extensible base v1 |
| Restarting training with no new copy changes about 1% of old answers, mostly ones already wrong. The series' retention bar (at most 1% changed) sat at that level. | [fold-in headroom v1](set-fold-in-headroom-v1-results.md) |
| Right answers lost to co-adaptive fold-in: 1.2–1.9% at d = 384 (d/n 0.50 after the copy), 0.14–0.32% at d = 512 (d/n 0.66). Frozen-operator BCE fold-in to 9,000 updates passes placement and oracle retention 4/4 at d = 512 and 0/4 at d = 384 (post hoc). | fold-in headroom v1 |
| Longer base training at d = 384 does not do what more dimensions do. | fold-in headroom v1 |

**Reading.** How much an introduction damages old answers follows the load d/n. With headroom, fold-in works in
the sense of right answers kept. The price is holding d/n, which keeps storage and work per hop at Θ(n²). The
direction review's reading (the cost of load in a dense linear store) holds in this weaker form; under the
contract's own rule it was not confirmed.

**Why the series stops here.** The remaining options (a smaller rate, a kept optimizer state, a second
introduction step) refine a store whose dimension grows with the number of entities. The next study changes where
particulars are stored.

**Left open, not run:**

- type transfer for the new copy at d = 512 (no gates were trained for the new bases; it failed in every earlier
  variant except class-assisted norm holding);
- a second introduction step;
- incoming attachment (deferred in new entities v1);
- a nine-copy fit from scratch at d = 384;
- a retention threshold on right answers lost (the post hoc numbers were not thresholded).

## Negative results worth keeping

- **Composing operators in the latent space fails when trained on pair scores.** Held-out 2-hop F1 0.04–0.09 with
  edge training; path training fits only its trained types
  ([relation operator space v1](relation-operator-space-v1-results.md)).
- **No scalar threshold separates positives from negatives** in any scaling checkpoint. Calibrated per-relation
  thresholds repair single steps, not latent chains
  ([threshold calibration v1](set-operators-threshold-calibration-v1-results.md)).
- **Learned controllers do not learn to stop.** Every learned arm stops after 1–2 hops on closures the built-in
  rule runs exactly, and the novelty input is unused ([controller v1](set-controller-v1-results.md)).
- **Learned converse maps do not carry to held-out relations** (`sandwich` −0.39, `net-1` −0.69 against
  transpose; converse v1).
- **Gates on raw codes do not reuse types** ([learned types v1](set-types-v1-results.md),
  [longer budget](set-types-long-v1-results.md)).
- **A withheld relation is not supplied.** With `child` withheld for the new copy it is answered at 0.09–0.15,
  although `child` is the transpose of `parent` in all eight trained copies (new entities v1).
- **Input coverage is necessary and not sufficient at scale.** Singleton coverage repairs grown2 at d = 128 and not
  grown8 at d = 256 ([coverage v1](set-operators-coverage-v1-results.md),
  [grown8](set-operators-coverage-grown8-v1-results.md)).

## Not established

- **Inference of an untold fact.** Every edge is told in every study of the line.
- **Rules** (relations among relations): not revisited in this space. The system has transpose and has not learned
  that `child` is the converse of `parent`.
- **Equality and is-a inheritance:** not addressed. **Composition, inverse and applicability** have not been
  re-tested in the everyday world, where they failed (direction review, finding 3).
- **Sub-linear growth of the dimension.** Not shown; the growth law is undetermined and every scale was
  budget-limited.
- **A learned executor.** Thresholded cleanup, scoring against every entity and the stop rule are built in.
- **Retention under repeated introduction.**
- **Clustering of same-relation examples** (question 2). Similarity reads did not beat a type-only comparator in
  relation operator space v1. Entities group by type in the response profile only.
- **Boolean set operations** (intersection, union, complement).

## Caveats on all of the above

1. **Seeds reused.** Seeds 450–453 throughout, and many designs were chosen after seeing them.
2. **One fixture family.** Exact copies of one structure. A mechanism that looks up positions would pass the
   copies tests.
3. **Cost.** At copies8, 378 stored parameters per fact, and 147,456 multiply-adds per hop against about 3 for
   sparse traversal. The eight boolean matrices would take 462 KiB; the parameters take 3,336 KiB.
4. **Budgets.** Most gate failures near a bracket were still improving at 16,000 updates.
5. **Readouts.** Per-relation thresholds are calibrated on training-distribution queries. Several reads in the
   line are oracle reads (types, thresholds) and are marked so in their results.
6. **No external benchmark and no comparison with message passing over the told facts.**
7. **The executor is close to traversal over compressed adjacency matrices** (TensorLog in a rotated basis).
   Whether it counts as purely neural when the cleanup is the memory network is the user's decision.

## Rules carried forward

- **Continuation pairing.** Any study that moves shared parameters pairs each arm with a continuation that has no
  new material, and reports right-to-wrong counts and net errors, not only the changed fraction.
- **Report parameters per fact and cost per hop** against sparse traversal.
- **Verify reused checkpoints by hash and reproduce a stored number exactly** before reading anything new from
  them.
- **Separate placement, type transfer and retention** in any introduction study.
- **Diagnose on existing checkpoints before training** (the upward-hop and score reads localized the d = 256
  failure with no fit).

## Open decisions

From the direction review, still the user's:

- whether thresholded cleanup counts as purely neural when it is the memory network;
- whether the trained operator bank becomes a comparison arm against facts as memory writes (A2);
- whether a rule may be a learned selection over the algebra's own operations (A3);
- which target tasks to adopt (B5);
- the scaling gate and confirmation rule (A5).

Decided 2026-11-14: fold-in is closed, and the split code (B1) goes ahead.

## Bearing on what comes next

- **Split code (B1).** Position and identity codes bound in memory, so that the operators act on a code whose
  dimension follows the structure and not the number of entities. Reading notes:
  [split code prior work](split-code-prior-work.md).
- **Kept from this line:** set codes as sums, the operator bank, the mapping loss, hard re-encoding, typed
  transpose and response-profile types.
- **Replaced:** the single entity table as the store of who is related to whom.
- **Independent of B1:** the two-factor sparse reader test (direction review, C1).
