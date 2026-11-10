# Relation converse v1 (draft contract, revision 2)

2026-11-10. Frozen when committed with `experiments/set_converse.py`.

Revision 2 follows an external review of revision 1 (2026-11-10), pasted by the user, which accepted transpose as a
candidate core operation. Changes:
- The question is narrowed to answering converse queries.
- The predicted-domain mask is no longer an explanation for singleton errors. It is measured against an oracle domain
  instead.
- An aggregation reference (`transpose-union`) is added.
- `net-2` and `net-4` are deferred.
- Empty-answer sampling is defined.
- Claims and the cost accounting are tightened.

## Background

This study follows the user's decision (2026-11-10) to keep relation algebra as the core, and their acceptance of
transpose as a candidate fixed operation of that core. A success would show that this primitive works with the
learned representation. It would not show that converse was learned.

What the executor established at copies8, d = 384 (bias decoder, calibrated hard re-encoding):

| Read | Result | Source |
|---|---|---|
| Chain F1, every structured stratum (lengths 2–6, all three start bands; chains with `likes` reach 0.975) | ≥ 0.979 | [processor results](set-processor-v1-results.md) |
| 9- and 17-hop closures under the built-in stop rule | exact | [controller results](set-controller-v1-results.md) |

Exceptions in the same studies:
- intermediate sets from 9–16 starts on novel chains decode exactly only 84–86% of the time;
- `owns` closure is exact at 0.73, because of an off-domain hop;
- at d = 256 the same chains reach 0.87–0.99.

## Question

Can the converse queries of a relation learned in one direction be answered from that relation alone? A converse
query asks for r⁻¹(T) = {a : ∃ b ∈ T, r(a, b)}. Answers must come without any facts of the converse, except in the
one reference labelled as using them. The candidate is the fixed transpose of the relation's operator; the rest of
the study diagnoses where it fails.

**How a converse is represented.** Transpose returns an operator,

M_r⁻¹ := M_rᵀ = Σ_k α_rk B_kᵀ,

which is generally outside the span of the original bank. Its representation is therefore the pair (α_r, converse
flag). The flag selects the transposed bank. This adds one bit to the relation code rather than a new point in the
original α space.

The operator is reusable: the executor applies it like any other hop, including inside chains. `sandwich` also
returns an operator. `net-1` returns only answer codes for a given input set, not a reusable relation, so it is a
few-pair transfer baseline for answering converse queries.

Representing converses inside the original code space, and learning the converse operation, are left to the
many-pairs stage (below).

## Setup

**Base checkpoints.** No new base training. copies8 (n = 688), seeds 450–453, hashes verified on load.

| Condition | Role | Checkpoints | Decoder |
|---|---|---|---|
| d = 384, standard loss | **main** | scaling v1, T = 16,000 | bias, calibrated per relation |
| d = 256, count targets | secondary | count-target v1 | norm-relative (normwide), calibrated |

Hops use the processor study's `hard` arm. A hop is v = M c(S), and candidate a is scored as s_a = x_aᵀ v + β (bias
decoder).

**Relations, types and actual domains.** "Type" is the class of the relation's source or target. "Actual" means the
entities with at least one edge.

| r | source type (size) | actual dom | target type (size) | actual range | converse in fixture | use |
|---|---|---|---|---|---|---|
| `parent` | people (240) | 112 | people (240) | 224 | `child` | training pair |
| `child` | people (240) | 224 | people (240) | 112 | `parent` | training pair |
| `flip` | positions (128) | 128 | positions (128) | 128 | itself | training pair |
| `near` | positions (128) | 128 | positions (128) | 128 | itself | training pair |
| `step` | positions (128) | 128 | positions (128) | 128 | none | **held out** |
| `owns` | people (240) | 128 | objects (256) | 256 | none | **held out** |
| `made-in` | objects (256) | 256 | places (64) | 64 | none | **held out** |
| `likes` | people (240) | 232 | objects (256) | 246 | none | held out, reported apart |

- **No natural empty queries.** For every held-out relation, actual range = target type. So converse queries from
  the target type never have empty answers, and empty answers are tested through explicit outside-type starts (see
  Evaluation).
- **Type is not domain for `owns`.** 112 people own nothing, so the source type and the actual domain differ.
- **Truth.** For each converse, the transposed adjacency.

## Arms

| Arm | Converse query r⁻¹(T) | Converse facts used | Trained | Role |
|---|---|---|---|---|
| `learned` | the trained operator of the fixture converse | (its own training) | — | reference, training pairs only |
| `transpose` | hop with M_rᵀ, read with τ_r | none | 0 | **candidate core operation** |
| `transpose-union` | for each b ∈ T, hop {b} with M_rᵀ and read with τ_r; union of the results | none | 0 | reference: isolates aggregation over sets from pair scores |
| `transpose-type` | `transpose`, with candidates limited to r's source type (oracle) | none (type of r) | 0 | diagnostic |
| `transpose-odom` | `transpose`, with candidates limited to r's actual domain (oracle) | none (r's own facts) | 0 | diagnostic |
| `transpose-pdom` | `transpose`, with candidates limited to the predicted domain: a such that the forward hop of r from {a} is nonempty | none | 0 | diagnostic; set queries only (see below) |
| `transpose-cal` | `transpose`, with τ calibrated on the converse's own single-step stream: 700 windowed sets of size 0–8 per relation, stream `[2072, seed]`, the decoder's grid, highest mean query F1 | **yes** | 0 | reference; excluded from every "no converse facts" claim |
| `sandwich` | hop with P M_rᵀ Q; P and Q start at I | none | 2 d² | few-pair learned correction of transpose; returns an operator |
| `net-1` | MLP g([c(T); α_r]) → answer code; 1 hidden layer of width n, ReLU; no transpose in its form | none | (d + 4) n + n d | few-pair transfer baseline; returns answers only |

**Deferred: `net-2`, `net-4`.** With four training codes, their failure would say nothing about depth or about
general learnability.

**The predicted domain cannot change singleton converse answers [derived].** Suppose a is accepted for start b:

x_aᵀ M_rᵀ x_b + β > τ_r.

That is the same inequality as the forward hop from {a} accepting b. So the forward hop from a is nonempty, and a
lies in the predicted domain. This holds even when a lies outside r's true domain: off-domain aliases enter the mask
itself.

`transpose-pdom` is therefore reported only for set queries. On singletons, its agreement with `transpose` is checked
as an identity, and the mask is read for precision and recall against the actual domain.

## Training (`sandwich` and `net-1` only)

- **Data.** The four training pairs only. The target for the converse of r applied to T is c(r⁻¹(T)). T is a windowed
  set over r's target type, of size 0–8, with relation drawn uniformly.
- **Loss.** Mapping loss ‖ĉ − c(r⁻¹(T))‖² / d, plus binary cross-entropy of the calibrated read with τ_r.
- **Schedule.** Adam, lr 10⁻³, 4,000 updates of 128 queries, stream `[2070, seed]`. No tuning.

**What a failure would and would not show.** It would show that these two architectures fail under this supervision
and recipe. It would not show that converse is unlearnable from this world.

**Measured before the run.** The four training codes (α of `parent`, `child`, `flip`, `near`) are nearly rank 3:

| Condition | Singular values | Smallest | Condition number |
|---|---|---|---|
| d = 384 | 0.96–1.02, 0.53–0.80, 0.29–0.61, then the smallest | 0.020–0.178 | 5.7–50 |
| d = 256 | | 0.003–0.043 | 32–488 |

Any map that relies on the code is poorly determined along one direction. Whether this matters for `net-1` is a
hypothesis, not a derived prediction.

## Evaluation

The suite uses stream 2071; every arm uses the same suite.

**Queries for the converse of r:**
1. **Target-type singletons:** every member of r's target type. For the held-out relations, every one has a nonempty
   answer.
2. **Outside-type singletons:** every entity not of r's target type. Every truth is empty: these are the explicit
   empty queries.
3. **Target-type sets:** windowed sets of sizes 2–8 and 9–16, 10 per band and relation. Where the class window is
   smaller than the band's lower bound, sets in that band are drawn from the whole class. This applies only to 9–16
   sets of places for `made-in`⁻¹, because the place window is 8.
4. **Outside-type sets:** windowed sets of sizes 2–8 drawn from one other type, 10 per relation and type. Every truth
   is empty.

**Deduplication.** Sets are deduplicated by exact membership, with up to 100 redraws per set. Unique counts are
reported per stratum.

**Chains with one converse,** hard re-encoding between hops:
- all composable length-2 types r⁻¹;s and s;r⁻¹;
- 20 sampled length-3 types;
- from the start type's singletons and from 10 deduplicated 2–8 sets per type;
- chains containing `likes` are reported apart and are excluded from the chain value.

**Reads per stratum:**
- nonempty F1, macro-averaged over queries;
- empty rejection, on strata that have empty truths; otherwise n/a, and the stratum is excluded from rejection
  guards;
- exact answers;
- **false positives split three ways:** in r's actual domain (wrong partner), in r's source type but outside its
  actual domain, or outside the type;
- **the forward relation's macro F1 on the same pairs,** beside the converse's. Pair-score identity does not
  guarantee equal query-averaged accuracy, because reversal regroups errors across queries.

**Domain mask reads:** precision and recall of the predicted domain against r's actual domain and against its source
type.

## Decision rule

Main condition, per arm, over 4 seeds.

- **Primary value:** mean nonempty F1 of single converse hops for the held-out relations `step`, `owns` and
  `made-in`, averaged over target-type singletons, 2–8 sets and 9–16 sets.
- **Chain value:** mean nonempty F1 over chains that contain a held-out converse.
- **Rejection value:** empty rejection over the outside-type singleton and set queries of the held-out relations.

| Verdict | Condition, in ≥ 3/4 seeds |
|---|---|
| **answers converse queries** | primary ≥ 0.95, chain value ≥ 0.90, rejection value ≥ 0.95 |
| **partial** | primary ≥ 0.80 |
| **fails** | otherwise |

**Flags, for `transpose`:**
- **aggregation-limited:** the set-query primary value (2–8 and 9–16 starts only) is ≥ 0.95 in ≥ 3/4 seeds for
  `transpose-union` and not for `transpose`.
- **domain-limited:** `transpose-odom` reaches "answers" and `transpose` does not. False-positive counts outside the
  domain are reported beside the flag. A flag from `transpose-type` alone indicates type leakage.

**Learned arms against `transpose`:** gain in the primary value per seed; the outcome terms (outperforms, matches,
worse) and thresholds (±0.02, positive in ≥ 3/4 seeds) are as in the processor study.

## Expectations recorded before the run

- **[derived] Pair scores are identical under the bias decoder.** For singleton queries, `transpose` makes exactly
  the forward relation's pair decisions. Query-averaged F1 may still differ from the forward value.
- **[derived] The predicted domain has no effect on singleton queries** (shown above).
- **[derived] Summing over a set is not an OR.** For T, `transpose` scores x_aᵀ M_rᵀ Σ_{b∈T} x_b + β. It adds β once
  and sums the signed pair contributions, so true members can be cancelled and false ones accumulated.
  `transpose-union` decides each pair on its own. Gaps between the two measure aggregation failure.
- **[derived] The norm decoder breaks pair-score identity** by the factor ‖x_b‖²/‖x_a‖². Expect weaker `transpose`
  in the secondary condition.
- **[hypothesis] Wrong answers outside the domain.** The [alias read](set-controller-v1-results.md) suggests off-domain
  false positives where the forward operator was never applied, especially for `owns`, whose type and actual domain
  differ.
- **[hypothesis] `sandwich` and `net-1` fit the training pairs.** Their transfer to held-out relations is not
  predicted.

## Prior work

Searches 2026-11-10, standard web search:
- "RotatE relation patterns inversion composition knowledge graph embedding";
- "RESCAL bilinear tensor factorization relation matrix inverse relation transpose";
- "Tarski Givant relation algebra three-variable first-order logic equivalence".

Evidence tags as in [prior work](prior-work.md).

**Components and their established counterparts.**
- **The scorer** x_aᵀ M x_b is the RESCAL bilinear form [abstract]
  ([Nickel et al. 2011](https://www.dbs.ifi.lmu.de/~tresp/papers/ICML2011-final.pdf)). A bilinear form can express
  the inverse relation as Wᵀ [derived]. In RESCAL, separately learned relations get separate matrices, so nothing ties
  a learned inverse to Wᵀ. The searches found no source on this.
- **RotatE** ([Sun et al. 2019](https://arxiv.org/abs/1902.10197)) [abstract] shows that its representation *can*
  express inversion, as complex conjugation. It also tabulates which embedding families can express inversion. That
  is representational capacity. It does not show that separately learned inverse relations become conjugates.
- **Here `transpose` enforces the tie by construction.** It is a parameter-tying primitive, not a learned regularity.
- **Relation algebra:** converse is a basic operation. By Tarski and Givant, relation algebra matches three-variable
  first-order logic in expressive power [familiar; [pointer](https://en.wikipedia.org/wiki/Relation_algebra)].

**What theory settles in advance.** Pair-score identity under the bias decoder, and the predicted domain's lack of
effect on singletons. Both are checked as identities, not tested.

**Known failure modes and how they are measured.**

| Failure mode | Where measured |
|---|---|
| Off-domain aliasing | false-positive split, `transpose-odom` |
| Aggregation over sets | `transpose-union` |
| Thresholds when multiplicity changes (for example `made-in`⁻¹ branches where `made-in` merges) | 9–16 sets, `transpose-cal` |
| Ill-conditioned training codes | measured above |

**Cheaper alternatives included.** `transpose` and `learned`.

**What this adds.** No new method. It is the internal test of whether the program's learned operators support the
algebra's converse by enforced transpose, and of where that fails.

**Survey entry.** One for `docs/prior-work.md` is to be added at freeze time; that file carries another session's
uncommitted edit.

## Computation

**Transposes.** B_kᵀ is a view of the stored bank, so it needs no extra storage. M_rᵀ is formed as Σ α_rk B_kᵀ: K d²
work once per relation and d² floats while in use.

**Per query, d² + n d for a hop and its read:**

| Arm | Time | Storage |
|---|---|---|
| `transpose`, oracle-masked variants | d² + n d | n bits per mask |
| `transpose-union` | \|T\| (d² + n d), up to 16× a single hop here | — |
| `transpose-pdom` mask | built once per relation: n singleton hops and reads, n (d² + n d) | n bits per relation |
| `sandwich` | Q, Mᵀ and P applied in sequence, 3 d², plus the read n d | 2 d² parameters |
| `net-1` | (d + 4) n + n d, plus the read n d | (d + 4) n + n d + n + d parameters |

**Training** (`sandwich`, `net-1`):
- Each query costs about three times its forward cost, for forward and backward. That includes the read and the
  binary cross-entropy, O(n d) per query.
- Gradients take 1× and Adam moments 2× parameter storage. Temporaries are batch × n scores.

**Calibration.** About 5,500 queries per checkpoint and decoder, at d² + n d each. For `transpose-cal`, add the same
amount on the converse stream.

**Run size.**
- 2 learned arms × 2 conditions × 4 seeds = 16 fits, plus 8 fixed-arm evaluations.
- Smoke run (200 updates, d = 384): about 30 s for the sandwich fit, 8 s for `net-1`, 9 s for the fixed arms. Full
  fits are expected to take up to about 10 minutes each.
- Under 30 minutes on 5 workers with 1 thread each; cap 1 hour.
- Timing as in the processor study (forward time per call, batch 256), with runtime JSON kept separate.

## Scaling

- **`transpose`:** O(K d²) once per bank, then the same per-hop cost as a forward hop. It covers every relation in
  the bank, including later ones. Each converse adds one flag bit to the relation code.
- **`transpose-union`:** grows with |T|. It is a diagnostic, not a candidate.
- **Domain masks:** O(n) bits per relation. Building the predicted mask costs O(n) hops.

## Many-pairs stage (planned, separate contract)

A meaningful target for learning converse, specified after this study:
- **Representation of a learned converse.** For example, a map on relation codes that returns a reusable operator,
  inside or beside the bank span.
- **Hypothesis class.** For example, linear on α with output in a stated span, versus nonlinear.
- **Relation codes.** Rank and conditioning measured.
- **Variation.** Relational *structure* varied (branching, merging, symmetric, cyclic, partial domains), not only
  relation names.

## Outputs (planned)

- Runner: `experiments/set_converse.py`.
- Reports: `reports/set-converse-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-converse-v1/done/`.
- Smoke run: `EV_SMOKE=1`, seed 450, main condition, 200 updates, with smoke-mode calibration (10 batches). It
  checks mechanics only. It was run before the freeze; its numbers are not results.
