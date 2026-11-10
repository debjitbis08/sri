# New entities in a frozen set-operator space v1 (contract)

2026-11-10. Frozen when committed with `experiments/set_new_entities.py`. Revised after the user's review the same day. Follows
[types from operator geometry v1](set-types-geometry-v1-results.md), whose open direction 1 was: type entities that are
not in base training from their response profile.

## Background

- The copies8 bank (n = 688; 8 copies of the same people trees, objects, places and position cycles) learns entity
  codes x_e, a K = 4 operator bank M_r and a membership decoder. Every entity was in base training.
- Geometry v1 found that gates reading the operator-response profile z(e) = standardize([‖M_r x_e‖ / ‖x_e‖]_r) type
  entities on copies the held-out relations never trained on. The profile needs only a code and the operators, so a
  new entity could be typed from geometry. That is untested.
- A new entity has no code. Something must give it one from what it is told, with the existing system in place.

## Question

Can new entities acquire usable codes and types within the frozen system when given complete facts? With operators,
decoder, thresholds, old codes and type gates frozen, the new entities' codes are fitted jointly from the facts told
about them (folding-in). Three things are read apart:
1. **Placement.** With types given by the oracle, do the fitted codes answer and compose like trained copies?
2. **Type transfer.** Do the frozen geometry-v1 gates type the new entities from z, including for `likes` and `step`,
   which were never taught applicability on any entity?
3. **Correctness in the expanded world.** Do old queries whose truth is unchanged keep their answers, and do old
   queries whose truth gains new entities (outgoing-attached only) gain them?

Implied facts (`told-partial`) and sequential introduction are exploratory reads.

## Setup

**Base.** The frozen copies8 checkpoints of the types studies, seeds 450–453: d = 384, standard loss (**main**) and
d = 256, count targets (secondary), with their calibrated decoders and per-relation thresholds τ_r, which are not
recalibrated. The frozen `resp-shared-parsimony` J = 8 gates of geometry v1 for the same seed and condition, with z
standardized by the base's all-entity statistics; `code-shared-parsimony` gates as the raw-code control (d = 384
only).

**New entities: a ninth copy.** Built like the other copies by the base generator's rules. Two conditions:
- `detached`: 86 new entities (30 people, 32 objects, 8 places, 16 positions); n' = 774. Its facts relate only its own
  entities.
- `outgoing-attached`: no new places; 78 new entities, n' = 766. New object j is `made-in` copy 0's place j // 4, the
  index pattern within a copy. Old entities' forward truth is unchanged. The converse truth of `made-in` from copy 0's
  places gains new objects, and so does chain truth that passes through them.

**`likes` is not structurally matched.** The base draws `likes` over all people × all objects with probability
0.1 / 8 = 0.0125 (`experiments/set_scaling.py:134`), so each person likes 3.2 objects and each object is liked by 3
people in expectation, spread across copies. A new person liking old objects would be outgoing attachment of a
different kind, and an old person liking new objects would be incoming attachment. So the new copy's `likes` is drawn
among its own people and objects only, with probability **0.1**. That matches both expected degrees (32 × 0.1 = 3.2;
30 × 0.1 = 3) but not the base's cross-copy overlap statistics. This is a disclosed distribution change. `likes` is
excluded from the placement pools and reported apart. Old `likes` facts are unchanged. Stream: `[2092, copy index]`.

**What is told.**
- `told-all` (main): every forward fact of the 8 relations with a new entity as source.
- `told-partial`: `child` and `near` are withheld. They are implied by told facts (`child` = `parent⁻¹`,
  `near` = `step` ∪ `step⁻¹`), but no fold-in query uses them. Exploratory.

Told facts are complete within the told relations. Few-shot telling is left out: with ordinary BCE, untold positives
would be trained as negatives unless the supervision is redesigned.

**Fold-in.** New codes X_new are the only trainable parameters. They enter the operator inputs, the mapping targets
and the decoder rows.
- **Loss:** the base training loss (BCE over all n' entities plus the mapping loss), with the base's loss form for each
  condition (standard at d = 384, count targets at d = 256). Targets are the expanded-graph truth.
- **New-copy queries:** a relation uniform over the told relations, and a set of size 0–8 (uniform, as in the base)
  from the relation's source class in the new copy.
- **Replay of old queries:** each query independently, with probability 1/9, is instead an old query: an old copy
  chosen uniformly, then relation and set drawn as above from that copy. It explicitly constrains new rows to stay
  out of old answers. Old codes receive no gradient.
- **Optimizer:** Adam, lr 10⁻³, default betas, no weight decay, batch 64, as in the base.
- **Initialization:** randn / √d, stream `[2090, seed, condition, told, arm]`. Query stream
  `[2091, seed, condition, told, arm]`. Codes: condition 0 `detached`, 1 `attached`; told 0 `all`, 1 `partial`; arm 0
  `fold-in`, 1 `fold-in-bce`, 2 `refit-copy7`, 3 `random-code`. Sequential fits use `[2090 or 2091, seed, 3, order,
  step]` (order 0 for A→B, 1 for B→A; step 0 first, 1 second).
- **Budget: 2,250 updates.** Expected new-copy queries are 2,250 × 64 × 8/9 = 128,000, the base's per-copy exposure
  (16,000 × 64 / 8). `told-partial` spreads them over 6 relations instead of 8, so its per-relation exposure is higher.
  The verdict uses 2,250 updates.
- **Extended read:** every `fold-in` fit continues on the same streams and optimizer state to 9,000 updates and is
  evaluated again. The read says whether results are still exposure-limited. The budget is not chosen afterwards.

**Arms.**

| Arm | What it is | Role |
|---|---|---|
| `fold-in` | gradient fold-in of new codes, everything else frozen | **main** |
| `fold-in-bce` | the same without the mapping loss | which loss term places new codes |
| `refit-copy7` | erase copy 7's codes and fold them in again by the same procedure, n = 688 (`detached` only); replay from copies 0–6; told facts include copy 7's cross-copy `likes` | reference: the operators were trained with these entities, so this is rebuilding at constant n |
| `random-code` | new codes at initialization, no fit | floor |
| matched baseline | the same reads on trained copies (below) | the level to match |

**Sequential introduction (exploratory).** Main base condition, `detached`, `told-all`. Two new copies, 8 and 9, with
`likes` streams 0 and 1. Order 8→9 reuses the main fit of copy 8 and then fits copy 9. Order 9→8 fits copy 9 first and
then copy 8. When fitting the second copy, the first is frozen and counts as old: replay draws uniformly over the 9 old
copies.

## Evaluation

**Suite.** The types study's suite (`experiments/set_types.py`, `eval_suite`) with its labels and pooling (`pool`),
built on the expanded fixture, with three start groups:
- `cnew`: starts in the new copy. The same strata as v1's copy groups: single starts (all members of the source class),
  sets of 2–8 and 9–16, off-type singles and sets, mixed sets, chain types of lengths 2 and 3 (single and 2–8 starts),
  ill-typed chains.
- `cold`: the **matched baseline**. The same strata drawn from copies 0–7, on a separate stream, in the same expanded
  world and the same fitted system. Sets come from one randomly chosen copy, as in v1's draws, with the same counts.
  Singles are all members of the group, so `cold` singles are 8 times as many as `cnew`'s.
- `c0` (`outgoing-attached` only): the same strata on copy 0, so that J has enough changed queries. It is not used for
  placement.
- `old`: v1's full suite on copies 0–7 (`set_types.eval_suite`, stream 2081), mapped into the world's indexing, for
  retention.
- **Streams.** Chain types are `set_converse.chain_types` (all one-converse length-2 types and 20 length-3 types),
  picked once with stream `[2093, 0]`. Group suites use `[2093, 1, group index, copies…]`.

**Executors.**
- **Oracle-type** (true type masks from the expanded layout) for placement. This separates placement from type
  transfer and from the known failure of `made-in`'s learned target gate.
- **Learned gates** (`resp-shared-parsimony`; `code-shared-parsimony` as control) for type transfer and integration.

Both use v1's strict semantics, typed transpose for converse, built-in meaningless propagation and the base's frozen
thresholds.

**Pooling.** Values are pooled over queries, as in v1's `pool`. The structural relations are the 7 relations other
than `likes`; `likes` is reported apart, both directions. A pooled value with no eligible queries is undefined. It is
reported as such and does not count against a criterion, as in v1.

## Criteria

All on the main base condition, `told-all`, per placement condition (`detached`, `outgoing-attached`), at 2,250
updates. Each criterion must hold in the **same** ≥ 3 of 4 seeds for a joint verdict.

**P1 placement, single hop (oracle-type).** `cnew` single, 2–8 and 9–16 starts, structural relations, forward and
converse, pooled: nonempty F1 ≥ 0.95 and meaningful-empty correctness ≥ 0.95. Neither may be more than 0.03 below the
same pool on `cold`.

**P2 placement, composition (oracle-type).** `cnew` chains of lengths 2 and 3 without `likes`, single and 2–8 starts.
Chain F1 is the mean over chain types of each type's pooled nonempty F1. It must be ≥ 0.90 and not more than 0.03
below `cold`.

**T type transfer (learned gates).** `cnew` starts, all relations both directions except `made-in`, which is reported
apart (its target gate failed on trained entities in geometry v1):
- meaningless recall ≥ 0.95 on off-type starts;
- false meaningless ≤ 0.05 and meaningful-empty correctness ≥ 0.95 on in-type starts;
- **and the same three values separately for `likes` and `step`.**

**C′ typed integration (learned gates).** v1's criterion C computed on `cnew`: converse F1 ≥ 0.95 on `step`, `owns`
and `likes` starts, chain F1 ≥ 0.90 on the converse chain families, meaningless recall and meaningful empties ≥ 0.95.

**R retention.** An old query is **unaffected** if its truth (answer and meaningless call) is the same in the base and
expanded graphs. For both executors, on unaffected `old` queries:
- the fraction of queries whose predicted answer set or meaningless call changes from the pre-introduction prediction
  is ≤ 0.01;
- v1's A, B and C values, recomputed on unaffected queries, change by ≤ 0.01.

The decoder-only argument covers only a fixed single-hop input. After hard re-encoding, a new entity wrongly decoded
into an intermediate set changes later hops, including predictions on old entities. R therefore uses whole-query
predictions, not per-hop ones.

**J joining (`outgoing-attached` only, oracle-type).** **Changed** old queries are those whose expanded truth differs
from base truth: converse `made-in` from copy 0's places, and chains through them. They are taken from `old` and `c0`
(the smoke run found 40 single-hop and 74 chain queries). Pooled nonempty F1 against expanded truth ≥ 0.95 for single
hops and ≥ 0.90 for chains.

**False positives.** New entities in predicted answers to old queries are counted against the expanded graph only.
They are reported by relation and executor; R carries the verdict.

**Outcomes** (per placement condition, in order of precedence):
1. **not placed:** P1 fails;
2. **placed, with interference:** P1 passes and R fails;
3. **placed singly:** P1 and R pass, P2 fails (or J fails in `outgoing-attached`);
4. **placed, not typed:** P1, P2, R (and J) pass; T or C′ fails;
5. **new entities join:** P1, P2, T, C′, R (and J) pass.

The reads under 2–5 are reported in full whichever outcome is named. Verdicts are named for `fold-in`. The same
outcome function is applied to the other arms, and to `told-partial`, as descriptions only. R for `refit-copy7`
compares against the base itself, including copy 7, and is descriptive.

**Convergence read:** relative loss change over the last 20% of each snapshot's training (logged every 112 updates),
with converged meaning a change under 5%, as in earlier studies.

**Additional reads, no verdict.**
- `told-partial`: oracle-type F1 of `child` and `near` on `cnew`, against `told-all`.
- `fold-in` against `refit-copy7`, and the raw-code control on new codes.
- Calibration-free ranking: the fraction of `cnew` single starts whose true answers all outscore every false
  candidate. This separates decoder thresholds from code placement.
- Aliasing: each new code's norm and cosine with its nearest old code; whether nearest old codes are the analogous
  entities of another copy.
- z of new entities against the same class on trained copies (per-feature difference in standardized units).
- 9,000-update read; d = 256; sequential retention and the difference between the two orders.
- **Incoming-attachment margin (descriptive):** for each old source a and relation r, the code norm a new target
  would need, (τ_r − β) / ‖M_r x_a‖ under the bias decoder, relative to the median old code norm. This bears on the v2
  hypothesis below; it is not a test of it.

## Expectations recorded before the run

- **[hypothesis] Detached facts are reachable.** The frozen operators answer correctly on 8 copies placed at
  different codes, so they are not tied to one placement of the structure. Whether a ninth placement exists in the
  remaining space and fold-in finds it without colliding with old codes is empirical.
- **[hypothesis] A shortfall would not be attributable from P1 alone.** Candidate causes: optimization (budget and
  loss curves; the 9,000-update read), operators fitted to the trained entities (`refit-copy7` at constant n),
  decoder calibration (the ranking read), the changed fixture (`likes`; n' > 688). Scaling v1's bracket concerns a
  training recipe that learned codes and operators together, with optimization and capacity not separated. It says
  nothing directly about free space inside these frozen operators. Attribution stays unresolved unless these reads
  separate the causes.
- **[hypothesis] T is independent of P1.** Matching thresholded answers does not guarantee matching response norms,
  which is what the gates read. Raw-code gates are expected to fail on new codes, as on copies 4–7.
- **[hypothesis] `told-partial` gives implied facts partly.** The bank shares four basis matrices, so `child` and
  `near` are not independent of the told relations, but nothing ties them exactly.
- **[hypothesis] `refit-copy7` is easier than a new copy:** the operators were fitted with those entities present.

## Not tested: incoming attachment

Incoming attachment (a new child of an existing leaf; a new object owned by an existing person) is left to v2, for
scope. The obstacle is a **hypothesis**, not a proof. Under the bias decoder, a new target b of an old source a needs
x_bᵀ M_r x_a + β ≥ τ_r. Only the new row moves, so with ‖x_b‖ ≤ B it is achievable only if B ‖M_r x_a‖ ≥ τ_r − β. Whether
that bound fails at normal code norms is unmeasured. Leaves' `parent` outputs may be near the empty code, but that has
not been quantified. Owners' `owns` outputs are nonempty, so for them the question is open, and so is the cost to other
answers of a large new row. The descriptive margin read above quantifies the bound for each old source.

## Prior work

Searches 2026-11-10, standard web search: "Hamaguchi 2017 knowledge transfer out-of-knowledge-base entities graph
neural network"; "inductive knowledge graph embedding unseen entities NodePiece GraIL few-shot entity"; "folding-in new
documents latent semantic indexing Berry Dumais O'Brien 1995". Shared notes in [prior work](prior-work.md).

- **Folding-in** (LSI; [Berry, Dumais and O'Brien 1995](https://doi.org/10.1137/1037127)) **[familiar; secondary
  sources only]** projects a new item into a fixed latent space without recomputing it. It is cheap and leaves old
  items untouched, and is known to represent new items less accurately than updating, and to miss structure the old
  space lacks. Gradient fold-in here is the same idea with this model's loss: the established cheapest method, not a
  new one.
- **Out-of-knowledge-base entities** ([Hamaguchi et al. 2017](https://www.ijcai.org/proceedings/2017/250))
  **[abstract]**: embeddings for test entities absent in training, built by a graph neural network from auxiliary
  triples at test time, without retraining. **Inductive KG embedding** (GraIL; NodePiece,
  [Galkin et al. 2021](https://arxiv.org/abs/2106.12144); MorsE, [Chen et al. 2021](https://arxiv.org/abs/2110.14170))
  **[abstract / secondary]** builds representations of unseen entities from structure or from entity-independent
  meta-knowledge.
  - Differs from here: those are amortized encoders trained for the purpose. Here each code is fitted by the model's
    own loss, and the question is whether the frozen geometry types and composes it.
  - An amortized encoder from told facts is the cheaper alternative at read time. It is left to a later version,
    because it adds a learned component and needs its own training episodes. The internal precedent is
    [amortized introduction v1](amortized-introduction-v1.md).
- **Partially inductive** completion (new entities, known relations) is the standard name for this setting
  **[secondary]**.
- **SDType** ([Paulheim and Bizer 2013](https://doi.org/10.1007/978-3-642-41335-3_32)) **[abstract]** types an entity
  from the properties it takes part in, which is what T asks of z for an entity fitted from its facts.

**What theory settles in advance.** Nothing about the outcome. **[derived]** For a fixed single-hop input, old answers
can change only through new decoder rows. Chains are not covered, because re-encoding passes errors on.

**Known failure modes:** aliasing of a new code onto an old one (aliasing read, R); fold-in fitting single hops while
composition drifts (P2); new rows entering old answers (replay, R, false positives).

**What this adds.** As far as these searches show, nothing new as a method. It is the integration test of geometry
v1: whether types from geometry hold for entities that were never in base training.

## Computation

**Theoretical cost per update** (batch 64, d = 384, n' = 774, multiply-adds, forward):

| Part | Cost | Value |
|---|---|---|
| encoding input sets, S X | 64 n' d | 19.0 M |
| hop, M_r v | 64 d² | 9.4 M |
| decoding over n' rows | 64 n' d | 19.0 M |
| encoding mapping targets | 64 n' d | 19.0 M |
| **total** | | **≈ 67 M**, about 3× that with the backward pass |

Dense set encoding dominates; sparse encoding would cut it to the set sizes, but the base code uses dense products and
is kept.

**Fits.**
- Per seed and base condition: `detached` 2 told sets × 3 arms (6), `outgoing-attached` 2 × 2 (4): 10.
- 10 × 4 seeds × 2 base conditions = **80 fits**.
- Sequential: 3 new fits per seed, 12 in all.
- **92 fits in all.**

**Updates.**
- The 32 `fold-in` fits run to 9,000 updates: 288,000.
- The 48 other ordinary fits run to 2,250: 108,000.
- The sequential fits run to 2,250: 27,000.
- About **423,000 updates** in all.

**Time.** Measured in the smoke run (d = 384, one thread): 16–17 ms per update with the mapping loss, 11–14 ms
without. Evaluation takes 7–8 s per snapshot, plus 5–6 s per fit for suites and pre-introduction predictions. The
estimate is about 4,900 s of fold-in fitting, 1,500 s of other fits, 400 s of sequential fits and 1,800 s of
evaluation: about 8,600 CPU seconds, about 30 minutes on 5 workers with 1 thread each. d = 256 is cheaper. Cap
2 hours.

**Calibration and selection.** No new calibration: thresholds, decoder and z standardization are the base's, and the
gates are geometry v1's. Their training, calibration and selection costs are historical. They are recorded in the
scaling, types and geometry v1 runtime reports and cited, not repeated. No arm, budget or threshold is selected after
the run.

**Storage.**
- Frozen state per worker at d = 384: codes 688 d (1.1 MB), bank 4 d² and the 8 materialized M_r (2.4 + 4.7 MB),
  gates (< 10 KB).
- Trainable: 86 d floats (132 KB), Adam moments twice that (264 KB).
- Workspace: batch tensors of 64 × n' scores and 64 × d codes, under 1 MB, plus suite predictions (queries × n' booleans,
  a few MB).
- Measured peak RSS per worker in the smoke run: 0.64–0.66 GB for ordinary fits and 0.78 GB for the sequential
  ones, mostly the runtime plus suite predictions.
- Saved: new codes at each snapshot, 132 KB per fit and snapshot.

**Runtime JSON:** kept separate from the deterministic results, as required.

## Scaling

- Per new entity, fold-in costs O(q (d² + n d)) for q queries, with the old system untouched: no retraining. Cost grows
  with the number of old entities only through encoding and decoding, and through replay.
- With frozen d, room for further entities is not established in either direction by this run, which takes one step,
  688 → 774. Growing d, or consolidation that frees space, would be needed if room runs out; neither is tested.
- Sequential introduction tests continual addition at two steps only.

## Limits

- Frozen operators, decoder, thresholds and gates; built-in response features as in geometry v1.
- New entities copy an existing structure; a structurally novel entity is not tested.
- Told facts are complete within the told relations.
- `likes` for new entities follows a changed distribution (within-copy).
- Incoming attachment is left to v2.

## Decisions (user, 2026-11-10)

1. **Scope:** `detached` and `outgoing-attached` now. Incoming links in v2, deferred for scope, not because frozen
   operators make them impossible.
2. **Mechanism:** gradient fitting of the new codes jointly, with the existing system frozen; a learned encoder later.
3. **Told facts:** complete within the told relations; `told-partial` kept for implied relations; no few-shot.
4. **Replay of old queries:** kept at 1/9, with exposure matched at 2,250 updates.

## Outputs (planned)

- Runner: `experiments/set_new_entities.py`.
- Reports: `reports/set-new-entities-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-new-entities-v1/done/`.
- Smoke run: `EV_SMOKE=1`, seed 450, main condition, snapshots at 100 and 200 updates, mechanics only. Run before the
  freeze; it measured the timing above. The base-world reads through this runner reproduce geometry v1's seed-450
  values exactly for `oracle-type`, `resp-shared-parsimony` and `code-shared-parsimony`. The fact generator reproduces
  every non-`likes` fact of base copy 7.
