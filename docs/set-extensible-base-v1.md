# Training the core for extension: partial code resets v1 (contract)

2026-11-10. Frozen when committed with `experiments/set_extensible_base.py`. Revised the same day after a
[review](set-extensible-base-v1-review.md); the user moved the last reset to update 8,000. It follows the new-entities line ([v1](set-new-entities-v1.md) and its follow-ups, last
[scale-long](set-new-entities-scale-long.md)) and the discussion in [fold-in ML lessons](fold-in-ml-lessons.md).

## Background

- In the frozen copies8 base (d = 384, std loss, bias decoder), gradient fold-in of a ninth copy from random codes
  is **not placed** (P1 0.69–0.72). `refit-copy7` fails the same way: the operators were trained with those entities,
  yet cannot take them back from a random start.
- A placed solution exists. BCE codes followed by `full-normfix` reach "placed, with interference". From a random
  start the same loss plateaus. The difference comes from the start, not from capacity or budget.
- At trained codes the BCE and mapping parts of the base-loss gradient agree (cosine +0.27 to +0.33). At fold-in
  codes they oppose each other (−0.85 to −0.5; [mapping post hoc](set-new-entities-mapping-posthoc.md)).
- In every arm tested so far, retention fails at 1–3.6%: new codes enter old answers, mostly through chains.

So far, acquisition has been a procedure applied after training to a base never trained to support it. This study
tries one way of training the base for it, partial code resets, and leaves the fold-in unchanged.

## Scope

**What is tested:** whether partial-reset base training improves one fixed introduction procedure, v1's gradient
fold-in, for one kind of new entity, a duplicate of the existing structure. Placement is read with oracle types.

**Oracle facts, not an upper bound.** The fold-in relies on two functions that a memory module would provide
([target architecture](long-term-memory-v1-contract.md), step 1). Here they are supplied as fixed procedures:
- **Told-fact replay:** the complete told facts are sampled about 128,000 times over 2,250 updates. In the real
  system they would arrive once and be held by memory.
- **Old-query rehearsal:** one query in nine is an old query, sampled uniformly from the stored base graph at a
  fixed ratio.

The labels are exact, but the procedure is not the best possible. Targeted rehearsal, other schedules or answering
with memory present could do better. Therefore:
- a **positive** result supports oracle-type placement, composition and retention of a duplicate structure on the
  reset base, under this procedure. It is not typed consolidation and not solved acquisition;
- a **negative** result is a limit of these reset schedules combined with this fold-in procedure. It does not show
  that the core cannot support consolidation, and it does not locate the cause in the loss rather than the base.

**[analogy]** Schema research suggests that schema-consistent items are integrated quickly, and a ninth copy is
schema-consistent. That is an analogy, not a guarantee that this is the easiest case.

Full acquisition needs the memory module, for immediate use, few or partial facts arriving once, imperfect
rehearsal and capacity beyond a fixed d. None of these is tested here. Memory-present acquisition is a later study.

## Question

Does a base trained with periodic re-initialization of part of its entity code table support v1's gradient fold-in
of a new copy from random starts, where the plain base does not, without losing its own answers?

## Bases

All bases use the plain copies8 recipe: the `bank` model (K = 4), d = 384, std loss, original window sampling,
16,000 updates, batch 64, constant Adam lr 10⁻³, seeds 450–453, followed by the base's own threshold calibration
(`set_norm_decoder.calibrate`, bias decoder). Only the reset schedule differs.

| Base | Reset | Role |
|---|---|---|
| `plain` | none: the existing checkpoints (`runs/set-operators-scaling-v1/done/copies8-bank-std-d384-T16000-seed{s}`) | reference; v1's saved fold-in codes are re-read |
| `forget-copy-1000` | every 1,000 updates, all codes of one copy, in rotation | **main** |
| `forget-copy-500` | the same every 500 updates | sensitivity to the reset rate |
| `forget-random-1000` | every 1,000 updates, a random 1/8 of each class (30 people, 32 objects, 8 places, 16 positions; 86 in all), across copies | does the gain depend on resetting the same unit the test introduces (a whole copy)? |

**Reset schedule, exactly.**
- Reset i (zero-based, i = 0, 1, …) happens after optimizer step (i + 1) K has completed, before step (i + 1) K + 1
  draws its batch. The last reset is the largest i with (i + 1) K ≤ **8,000** (moved from 13,750 by the user, so that
  every reset entity gets at least 8,000 updates of recovery).
  - K = 1,000: resets i = 0–7 after steps 1,000–8,000.
  - K = 500: i = 0–15 after steps 500–8,000.
- **Copy rotation:** reset i erases copy i mod 8.
  - K = 1,000: every copy is reset once; copy 7's reset is the last, after step 8,000.
  - K = 500: every copy twice; copy 7's second reset is the last, after step 8,000.
- **Random subsets:** drawn without replacement within each class, on stream `[2101, seed, i]`.
- **Values:** reset rows go to randn / √d, the base's initialization, on stream `[2100, seed, base index, i]`. Their
  Adam first and second moments are zeroed.
- **Streams stay separate:** the training query stream (`[seed, set-map]`, as in the plain base) is untouched by the
  reset streams, so every base sees the same queries.
- **Operators and β keep training throughout**, including on queries over reset codes.
- **Reproduction check:** before any forget base, the plain recipe is rerun for seed 450 through the new trainer.
  Its final parameters must equal the saved checkpoint (`torch.equal`); if they do not, the run stops.

**Recovery exposure is not matched.** Window sampling puts about 1/8 of base queries on any one copy. The last
reset copy gets about 8,000 × 64 / 8 = 64,000 source queries after its last reset, against 128,000 for a copy over
the plain base's whole run and in a fold-in. This is disclosed, not corrected. The runner records, for every copy and
class, the number of queries in which its entities took part as input and as target since their last reset, and B
is reported per copy beside these counts. In the report's discussion, a B shortfall confined to the least-exposed
copies reads as recent undertraining, not as base damage. The criterion is unchanged.

`forget-all` (resetting every code, the literal active-forgetting setting) is left out. Old entities must keep
working codes, and resetting all of them leaves every code with ≤ K updates of training.

## Fold-in on each base

v1's fit procedure, unchanged: `detached` world, `told-all`, 86 new entities, replay 1/9, Adam lr 10⁻³, batch 64,
2,250 updates (verdict), and the `fold-in` arm continued to 9,000 (extended read). Streams are v1's, so new codes
start from the same random draws on every base.

| Arm | Loss | Role |
|---|---|---|
| `fold-in` | base loss (BCE + detached mapping) | **main**: the arm that failed on `plain` |
| `fold-in-bce` | BCE only | does the base change retention? |
| `refit-copy7` | base loss, copy 7 erased and refitted | rebuilding at constant n |
| `random-code` | none | floor |

On `plain` the four arms are not refitted. v1's saved codes are hash-checked and read through the evaluator below.

`outgoing-attached`, `told-partial`, d = 256, the sequential reads and the class-assisted `full-normfix` arms are left
out. Type gates are not trained per base.

## Evaluator: oracle-only adaptation

`set_new_entities.evaluate` cannot be reused as is: it builds learned-gate executors, reads `resp` typing, and its R
requires both the oracle and the `resp` executor to pass. The runner uses an **oracle-only path**. It keeps the
metric definitions (`placement`, `stats`, `pool`, `retention`, `ranking`, `aliasing`) and builds only the
oracle-type executor over each base's own codes, operators, β and τ.

- **R_oracle** is v1's retention criterion computed for the oracle executor alone: on unaffected `old` queries,
  ≤ 1% of predicted answers or meaningless calls change from the pre-introduction prediction, and v1's A, B and C
  values change by ≤ 0.01.
- **Verification before the freeze:** on the plain bases, the oracle-only path's P1, P2 and R_oracle values must
  equal the oracle values stored in v1's reports for all four arms and seeds. If they do not, the runner is fixed
  before the freeze.

## Reads

**Placement and retention:** P1, P2 and R_oracle on `cnew` and `cold`, with each base's own calibrated τ. The
calibration-free ranking read as in v1.

**Base cost:** base-world reads of every base on copies 0–7 (v1's base suite, oracle executor): single-hop F1 and
chain F1, pooled and **per copy**, beside the per-copy exposure since the last reset. This is the analogue of active
forgetting's drop in English accuracy.

**Scores and calibration, per base:** β, every τ_r, and the distributions (quantiles) of true and false scores on
old and on new entities, for `cold` and `cnew` single hops.

**Type information, descriptive only** (no gates are trained per base, so T and C′ are not read):
- z is standardized with **each base's own** statistics over its old entities. On `refit-copy7` the refitted copy-7
  entities are excluded from those statistics and from the centroids;
- the z deviation of new codes from the same class on trained copies, in standardized units (v1's read);
- nearest-class-centroid accuracy in z space, overall and per class, with centroids from the trained copies and no
  training.

**Distinctness and margins** (from the [lessons note](fold-in-ml-lessons.md)):
- each new code's norm relative to its class median, and its cosine to the nearest other code, new or old;
- **single-hop false margin:** on unaffected `old` single hops, the highest score of any new entity minus τ_r,
  reported as a distribution;
- **old-chain interference:** for unaffected `old` chain queries whose prediction changes, the first hop at which
  the intermediate set differs from the pre-introduction run, and whether that set contains new entities. Along
  every unaffected old chain, the highest new-entity score minus τ_r at each hop. For a single hop with a fixed old
  input, old candidates' scores cannot change, so only new rows can intrude. After a new entity enters an
  intermediate set, later hops take different inputs, and old answers can change too.

**Supporting diagnostic:** the cosine between the BCE and mapping parts of the fold-in gradient, at the final new
codes and at the base's trained codes. This is evidence about the fit, not a test of mechanism.

**Loss curves:** the base loss with its spikes at resets, and the fold-in loss, logged as in v1.

## Criteria

Per forget base, `fold-in` arm at 2,250 updates, seeds 450–453.

- **B base kept:** on copies 0–7 (pooled), base-world single-hop F1 ≥ 0.95 and chain F1 ≥ 0.90, each not more than
  0.02 below the same seed's `plain` base.
- **P1, P2:** v1's criteria, unchanged.
- **R_oracle:** as defined above.

Let S(X) be the set of seeds in which every criterion in X passes. Let Δ be the mean over seeds of the `cnew` pooled
single-hop nonempty F1 of `fold-in` on the forget base minus the same value on `plain`, seed by seed.

**Outcomes:** the first case that applies, so each result has exactly one outcome.
1. **base degraded:** |S(B)| < 3.
2. **consolidation under this procedure:** |S(B, P1, P2, R_oracle)| ≥ 3.
3. **placed and composing, with interference:** |S(B, P1, P2)| ≥ 3.
4. **placed singly:** |S(B, P1)| ≥ 3. P2 fails jointly, whatever R_oracle does; R_oracle is reported.
5. **easier, not placed:** Δ ≥ +0.05.
6. **harder:** Δ ≤ −0.05.
7. **no gain:** otherwise, with −0.05 < Δ < +0.05.

Cases 2–4 need B in the same seeds. Cases 5–7 are reached only when P1 does not pass jointly with B. All reads are
reported whatever outcome is named. The same function describes `fold-in-bce` and `refit-copy7`, with Δ against
their own `plain` arms, but gives no verdict for them.

## Expectations recorded before the run

- **[familiar] Complementary learning systems.** McClelland, McNaughton and O'Reilly (1995): fast integration of new
  items into a distributed, structured network interferes with what it holds, so a fast store holds them and
  interleaves them slowly. Kumaran, Hassabis and McClelland (2016), after Tse et al. (2007): schema-consistent items
  can be integrated quickly. **[analogy]** Here fixed oracle replay stands in for the fast store.
- **[analogy] Active forgetting.** Periodic embedding resets in RoBERTa pretraining made later embedding-only
  adaptation converge faster and improved low-data transfer, at about 1% cost to English. The analogue here is
  that a base trained alongside reset codes admits codes fitted from random starts.
- **[derived] The body here is small.** The operators are 4 shared basis matrices with relation weights, and the
  model is bilinear. They have far less room than a transformer body to become general. "No gain" is a plausible
  outcome. It would say these resets do not help this fold-in. It would not say where the cause lies.
- **[hypothesis] R_oracle may stay failing even if P1 passes.** Nothing in the reset schedule pushes old answers
  away from new codes beyond what rehearsal already does.
- **[hypothesis] `forget-random` against `forget-copy`:** if a gain needs whole-copy resets, the base has been trained
  for this particular test, not for extension in general.
- **[hypothesis] Undertraining after recent resets** could lower B on the least-exposed copies. Per-copy reads
  separate this from damage.

## Prior work

Searches 2026-11-10, standard web search: "Improving Language Plasticity via Pretraining with Active Forgetting";
"meta-learning unseen entities knowledge graph simulate unseen entities during training"; "loss of plasticity
continual learning reinitialization Dohare"; "learning new word embeddings frozen model few-shot nonce2vec". The
review opened the active-forgetting paper directly and checked §3, Algorithm 1, §4.1 and the tables against this
section. The other sources are at abstract or secondary level. Shared notes are in [prior work](prior-work.md) and
in [fold-in ML lessons](fold-in-ml-lessons.md).

- **Active forgetting** ([Chen et al. 2023, NeurIPS](https://arxiv.org/html/2307.01163v3)) **[read: §3, Algorithm 1,
  §4.1 and tables, checked in the review]**. RoBERTa-base pretraining in which the token embedding layer is reset to
  N(0, 0.02) every K = 1,000 updates. Each reset also resets the embeddings' optimizer state and restarts their
  learning-rate schedule. The forgetting checkpoint is selected by validation perplexity. Adaptation trains only new
  embeddings with the body frozen. Low-data XNLI accuracy is 62.7 against 53.3 for standard pretraining, with faster
  convergence and the largest gains for distant languages; English accuracy drops about 1%. Both too-frequent and
  too-rare resets hurt (K = 100, 1,000 and 5,000 tried). The authors suggest a meta-learning reading but leave it
  untested.
  - **This design is a variant inspired by it**, not a test of it: fixed rate, a partial set of rows, the final
    checkpoint (no selection), a constant learning rate (no schedule to restart), and Adam's shared step count left
    as it is.
  - **Other differences:** a masked language model with a deep body against a bilinear operator bank; a new language
    (all tokens) against a few new entities among kept ones, which makes retention part of the test.
- **Continual backprop / loss of plasticity** ([Dohare et al. 2024, Nature](https://doi.org/10.1038/s41586-024-07711-7))
  **[abstract]**. Long training makes standard networks lose the ability to learn. Continually re-initializing a
  small fraction of little-used units maintains plasticity. **[analogy]** `forget-random` has this shape, though it
  resets entity rows rather than units chosen by low utility.
- **GEN** ([Baek et al. 2020, NeurIPS](https://arxiv.org/abs/2006.06648)) **[abstract]**. Meta-learning for few-shot
  out-of-graph link prediction. It learns networks for seen-to-unseen and unseen-to-unseen links, and simulates
  unseen entities during meta-training by holding out seen ones (the latter from search digests). This is the
  episodic, amortized form of the idea, and [MAML](https://proceedings.mlr.press/v70/finn17a.html) **[abstract]** is
  the gradient-based one. Resets are tried first because they are the **simpler implementation**: no new learned
  component and no differentiation through the fit. Whether they are cheaper end to end, given repeated
  thousand-step fold-ins, is not established. An encoder remains the later step the user set
  ([amortized introduction v1](amortized-introduction-v1.md) is the internal precedent).
- **Fitting a new word's embedding with the rest frozen** (Lampinen and McClelland 2017,
  [arXiv:1710.10280](https://arxiv.org/abs/1710.10280); Nonce2Vec, Herbelot and Baroni 2017,
  [arXiv:1707.06556](https://arxiv.org/abs/1707.06556)) **[secondary: search digests]**. This is the established form
  of v1's gradient fold-in. Nonce2Vec reports that initializing from an additive combination of context vectors
  matters, and on realistic data it does not beat that additive baseline. **[analogy]** A good initialization is the
  cheaper alternative on the plain base. BCE warm starts are our version of it, already measured in scale-long.

**What theory settles in advance.** Nothing about the outcome. **[derived]** The fold-in loss has the same form on
every base, but not the same optimization problem. The frozen old codes enter candidate scoring, replay inputs and
mapping targets, and resets change them along with the operators and β. Thresholds τ affect only evaluation, not
the fitted loss. So the claim is about the complete trained base. Which part of it matters is not isolated.

**Known failure modes.**
- Resets that are too frequent prevent learning; active forgetting found both extremes of K hurt. Two values of K
  are read.
- Base cost and recent undertraining: B is a criterion, read per copy beside exposure since the last reset.
- Training for the test's shape: `forget-random` is included.
- Calibration effects: each base calibrates its own τ, and β, τ and full score distributions are reported. Ranking
  and own-threshold margins do not isolate a calibration effect, particularly where `plain` ranking already
  saturates (`parent`/`child` 1.00), so no calibration claim is made from them.

**What this adds.** The method is not new. These searches found no test of active forgetting on a relational
embedding with a retention requirement or with partial resets of an entity table. That is a provisional statement,
not a novelty claim. Internally it is the first test of whether training the base changes fold-in.

## Computation

**Theoretical cost per update.** Base training is v1's base step, about 3 × (64 n d + 64 d² + 64 n d + 64 n d)
multiply-adds at n = 688, d = 384: about 200 M with the backward pass. A reset costs O(|reset| d) writes, which is
negligible. Fold-in costs are v1's.

**Fits.**
- Bases: 3 forget bases × 4 seeds = 12 fits of 16,000 updates, plus 1 plain reproduction fit: 208,000 updates.
- Fold-ins on forget bases: 12 × (9,000 + 2,250 + 2,250) = 162,000 updates.
- Total: about **370,000 updates**.
- Plain-base reads use v1's saved codes (16 fits' snapshots, hash-checked); no plain fold-in is refitted.

**Time (estimate).** Base updates run at 18–21 ms (scaling v1, count-target v1), about 4,300 s. Fold-in updates
run at 11–17 ms (v1 smoke), about 2,500 s. Calibration takes about 0.35–0.37 s per base (set-converse v1 runtime). Evaluation takes about 8 s per snapshot × 5 snapshots per base, plus base-world and chain-diagnostic reads, and
the same reads on `plain`'s saved codes (about 20 snapshots). In all,
about **7,500 CPU s, about 30 minutes on 5 workers** with one thread each. Cap 2 hours.

**Selection.** None after the run. Both values of K are reported, and no K is chosen by results.

**Storage.**
- Per base: codes 688 × 384 floats (1.1 MB), bank 4 d² (2.4 MB) and Adam state twice that. Saved bases are about
  3.5 MB each, 42 MB in all, in `runs/` (ignored by git), with hashes in the report.
- Fold-in codes are v1's sizes (132 KB per snapshot).

**Runtime JSON** is kept separate from deterministic results.

## Scaling

- Resets cost O(|reset| d) per event and add no persistent state. The base's training cost grows only through the
  extra updates spent re-acquiring reset codes, which are already counted inside the fixed 16,000.
- At test, fold-in cost is unchanged: O(q (d² + n d)) per new entity, with no retraining.
- Whether a base trained this way keeps admitting entities as n grows is not tested: there is one step
  (688 → 774). `forget-random` is the variant that does not rely on copy structure, which a larger or irregular
  world would not have.

## Limits

- **Oracle facts, fixed procedure.** Told facts are complete and replayed; old queries are rehearsed uniformly at a
  fixed ratio from the stored graph. This is not an upper bound on what rehearsal could do. Immediate use, few-shot
  or partial telling, one-time arrival of facts, imperfect rehearsal and capacity growth belong to the memory module
  and are not tested.
- No outcome here is a claim that acquisition is solved or that the core cannot support it. Memory-present
  acquisition (new entities answered from memory first, core fold-in as consolidation, judged with memory present)
  is a later study.
- One reset method (random re-initialization at fixed rates); other ways of training for extension (episodic
  withholding, MAML, an encoder) are not tested.

- One base recipe (d = 384, std, bias decoder). Count targets and d = 256 are not covered.
- Type transfer is read descriptively, without gates trained per base.
- Detached new copies only; incoming and outgoing attachment are not tested.
- The operators keep training on reset codes. A variant in which operators are frozen while reset codes recover
  (closer to the test) is not included.

## Decisions (review recommendation, 2026-11-10; to be confirmed by the user)

1. **Arms:** the three forget bases as proposed.
2. **Type transfer:** descriptive only; no gate fits per base.
3. **Sampling:** original window sampling, so `plain` matches.
4. **Fold-in arms:** v1's detached arms only; no `full-normfix` sweep.

## Outputs (planned)

- Runner: `experiments/set_extensible_base.py`, reusing `set_scaling` (model, batch, loss), `set_norm_decoder`
  (calibration) and `set_new_entities` (world, fold-in, metric functions), with the oracle-only evaluator above.
- Reports: `reports/set-extensible-base-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-extensible-base-v1/done/`; rerun the same command to resume.
- Smoke run (`EV_SMOKE=1`, seed 450, `forget-copy-1000` at 1,000 updates with a reset every 200 up to update 600,
  fold-in at 100 and 200 updates), before the freeze: mechanics, timing, the plain reproduction check, and the
  oracle-only evaluator's agreement with v1's stored plain values.
- **Smoke result (2026-11-10):** the plain seed-450 rerun equals the saved checkpoint in every tensor. The oracle-only
  evaluator's P1, P2 and R_oracle equal v1's stored oracle values for all four plain arms and every snapshot.
  Threshold calibration always uses the base recipe's 100 batches (`set_threshold_calibration.NBATCH`); the smoke
  flag would otherwise lower it to 10, a difference found and fixed in the smoke run. Measured: 13 ms per base update
  alone and about 25 ms with 5 workers sharing the CPU, 14–16 ms per fold-in update, 11–22 s of evaluation per fit,
  and peak RSS of 0.35 GB per base worker and 0.55–0.67 GB per fit worker. 244 s wall. The smoke base (1,000
  updates) is undertrained, and its outcomes mean nothing.
