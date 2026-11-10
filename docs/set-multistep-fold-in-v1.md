# Multi-step fold-in v1 (contract)

2026-11-10. Frozen when committed with `experiments/set_multistep_fold_in.py`. Follows [partial code resets v1](set-extensible-base-v1-results.md) and the
discussion of what carries over from the number line ([number-line checkpoint](number-line-checkpoint.md)).

## Background

- On the frozen copies8 base (d = 384, std loss, bias decoder), v1's fold-in of a ninth copy from random codes is
  **not placed** (P1 0.69–0.72). Its hop outputs on new people carry about half the target (projection gain
  0.47–0.57 against 1.00 on trained codes), so `parent` and `child` scores fall below τ
  ([mapping post hoc](set-new-entities-mapping-posthoc.md)). Resetting codes during base training does not change
  this.
- Fold-in trains single hops only: each query is one relation applied to one start set. Chains are composed only at
  test time.
- **Number line, internal precedent.** Trained one step at a time, the learned successor took short steps: one step
  covered about a fifth of a real step in two of three seeds. An explicit multi-step objective, under which the
  successor applied 1–3 times must land on the real endpoint, restored full steps (0.38 → 0.95) and composition
  ([multi-step](number-construction-v1-multistep-results.md)). A gain of 0.5 per hop is the same symptom: a
  single-hop objective tolerates it, and a multi-hop one would not (0.5² = 0.25 after two hops).
- **Retention fails in chains.** In every changed old chain, the first divergent intermediate set contains a new
  entity, usually after hop 1 or 2. A new entity passes τ at 0.1–0.3% of first hops, 1.9–2.2% of second and 7.5–8.6%
  of third ([extensible base results](set-extensible-base-v1-results.md)). Fold-in's 1/9 old replay is single hops
  from sets of size 0–8, not the sets that old chains actually pass through.

## Question

With everything but the new codes frozen, as in v1, does training the new codes on multi-hop chains place them
where single-hop training does not? Does rehearsing old chains the same way reduce the chain interference that
breaks retention?

## Setup

**Base, world, told facts and gates:** v1's main condition, unchanged. The frozen plain copies8 checkpoints
(seeds 450–453, d = 384, std loss, bias decoder, the base's calibrated τ), the `detached` ninth copy (86 new
entities), `told-all`, and the frozen geometry-v1 `resp-shared-parsimony` and `code-shared-parsimony` J = 8 gates.

**Latent chains.** A chain of k hops applies the frozen operators in sequence to the start code, with no
thresholding in between: v_k = M_rk … M_r1 (Sᵀ E). Its target is the chain's true image Y (the start set pushed
through each relation's fact matrix in turn, without type masks). The loss on a chain is the base loss applied at
the end: BCE(E v_k + β, Y) over all n′ entities plus ‖v_k − stopgrad(Yᵀ E)‖² / d. For k = 1 this is exactly v1's
query. This is compositional training in the sense of Guu et al. (2015), applied to set codes.

**Chain types.** Forward relations only: transposes were never trained in the base, so latent converse hops are
left out. A type of length 2 or 3 is a sequence of the 8 relations in which each relation's range class is the
next one's domain class.

**Filter, computed from the base before any fitting.** Latent chains only make sense where the base's own trained
codes compose latently. The re-encoding note found that they do not for `child/child` (latent F1 0.61) or
`child/child/child` (0.11), because scale is tied to multiplicity. For each seed, every candidate type is read on
the trained copies 0–7 with latent execution and the base's τ for the last relation (single starts and 10 sets of
size 2–8 per copy, stream `[2096, seed]`). Types with pooled nonempty F1 ≥ 0.95 are kept. The kept list is fixed per
seed before fitting and reported. Nothing about new entities enters it.

**Queries.** Each query draws k uniformly from {1, 2, 3}. For k = 1 the relation is uniform over the told relations,
as in v1. For k = 2 or 3 the type is uniform over that seed's kept types of that length. The start set has size 0–8
(uniform), drawn from the first relation's domain class in the chosen copy, as in v1.

**Arms.**

| Arm | New-copy queries | Old replay (probability 1/9 per query) | Role |
|---|---|---|---|
| `fold-in` | k = 1 | k = 1 | v1's records, reused (hash-checked), not refitted |
| `multistep` | k ∈ {1, 2, 3} | k = 1, as v1 | **main**: does the multi-step objective place new codes? |
| `multistep-oldchains` | k ∈ {1, 2, 3} | k ∈ {1, 2, 3} from old copies | **retention**: adds old-chain rehearsal |
| `refit-copy7-multistep` | copy 7 erased and refitted under `multistep-oldchains` | as that arm, from copies 0–6 | rebuilding at constant n |
| `fold-in-bce`, `random-code` | — | — | v1's records, reused, descriptive |

**Optimization:** v1's. Adam, lr 10⁻³, batch 64, randn / √d initialization on v1's init stream. 2,250 updates for
the verdict and a continuation to 9,000 for the extended read. Queries per update and replay probability equal
v1's, so query exposure matches v1. Hop exposure is higher (on average 2 hops per query instead of 1).
- New streams: queries `[2097, seed, arm]` (arm 0 `multistep`, 1 `multistep-oldchains`, 2 `refit-copy7-multistep`).
- Init streams are v1's `[2090, seed, 0, 0, 0]` for the new copy (the same draw as v1's `fold-in`) and
  `[2090, seed, 0, 0, 2]` for the refit (as v1's `refit-copy7`), so every arm starts from v1's codes.

## Evaluation

v1's `evaluate`, unchanged. It runs the deployed executor, which **re-encodes between hops**: training uses latent
chains, but evaluation uses the hard executor. Reads:
- P1, P2, T, C′ and R, with R requiring both the oracle and the `resp` executor, as in v1;
- ranking, aliasing and z;
- v1's outcome function, with the same seeds required jointly.

Added reads, no verdict:
- **Projection gain** per relation and direction for single starts in the new copy (the mapping post hoc's
  `margins`): median gain, cosine, the fraction of true answers above τ, and the margin over τ.
- **Old-chain interference** (from the extensible-base study): for changed unaffected old chains, the first
  divergent hop and whether that set contains a new entity; at each hop, the best in-type new entity's score
  minus τ.
- **Latent read:** the same filtered chain types run latently on new-copy starts, F1 against truth, to show what
  was trained, kept apart from what is deployed.
- **Gradient cosine** between the BCE and mapping parts at the final codes (single-hop sample, as before).
- The kept chain types per seed, and their F1 on the trained copies.

## Criteria and outcomes

Per arm, at 2,250 updates, with v1's criteria and outcome function: **not placed**, **placed, with interference**,
**placed singly**, **placed, not typed**, **new entities join**. The same ≥ 3 of 4 seeds must pass jointly.
Verdicts are named for `multistep` (the placement hypothesis) and for `multistep-oldchains` (the retention
hypothesis). `refit-copy7-multistep` and the reused v1 arms are described with the same function, without a
verdict.

Pre-registered comparisons:
- **Placement:** `multistep` against v1 `fold-in`, by mean P1 and by the median projection gain of `parent` and
  `child` on new people. The gain hypothesis predicts gain near 1 and P1 passing.
- **Retention:** `multistep-oldchains` against `multistep`, by R's changed fraction and by the second- and third-hop
  intrusion rates. The hypothesis predicts lower intrusion with no loss of P1.

## Expectations recorded before the run

- **[read: internal] Number line.** The multi-step objective corrected short steps in a learned successor. Here the
  operators are frozen, so only the codes can respond. A multi-step objective can restore gain only by moving new
  codes to where the frozen operators already compose them at full gain, which is where old codes sit.
- **[abstract] Guu et al. 2015.** Compositional training of bilinear and other KB embeddings on paths reduced
  cascading errors on path queries and also improved single-edge completion. There, entities and relations were
  trained together. Here only new codes move, so this is a narrower test.
- **[hypothesis] Placement.** If half gain is a single-hop optimum that the chain loss penalizes, `multistep` should
  raise `parent`/`child` gain and P1. If the detached mapping field keeps winning (the mapping post hoc found that it
  sets the fold-in point), gain stays near 0.5 and the chain BCE at the end only adds a cost.
- **[hypothesis] Retention.** Latent old chains on frozen old codes approximate the hard executor's intermediate
  sets, which have gain about 1 on trained copies, so their end-of-chain negatives fall where intrusions occur.
  Intermediate sets can exceed size 8, which single-hop replay never draws.
- **[derived] Train–test mismatch.** Training is latent and evaluation re-encodes. The new codes are never trained
  on the hard executor's own intermediate states. This is the exposure-bias problem (Bengio et al. 2015, scheduled
  sampling), accepted here because hard thresholding has no gradient.
- **[hypothesis] Converse is untouched.** No transposed hop is trained, so C′ and converse P1 can change only
  through codes shared with forward relations.

## Prior work

Searches 2026-11-10, standard web search: "Guu Miller Liang 2015 Traversing knowledge graphs in vector space
compositional training"; "Hamilton 2018 Embedding logical queries on knowledge graphs GQE". Shared notes are in
[prior work](prior-work.md).

- **Compositional training** ([Guu, Miller and Liang 2015](https://arxiv.org/abs/1506.01094)) **[abstract]**. Path
  queries answered by composing relation operators in vector space, the bilinear model included, suffer cascading
  errors. Training on paths of varying lengths reduced them, answered paths up to length 5, and also improved
  single-edge completion (errors down by up to 43%), acting as a structural regularizer.
  - **This design** is compositional training of set codes.
  - **Differences:** the operators are frozen and only new entities move; the model uses set codes with a
    mapping loss; evaluation is a hard re-encoding executor.
- **Query embeddings** ([Hamilton et al. 2018, GQE](https://arxiv.org/abs/1806.01445)) **[abstract]**. Logical
  operators as learned transformations in embedding space. Training on multi-hop conjunctive queries beat edge-only
  training (about 13% average AUC). Their conclusion: edge prediction alone does not yield embeddings suited to
  complex queries.
- **Number-line multi-step objective** ([internal](number-construction-v1-multistep-results.md)) **[read]**: the
  short-step finding and its repair, described above.
- **Scheduled sampling** (Bengio et al. 2015) **[familiar]** for the latent-train, re-encode-test mismatch. It is not
  applied; it is named as the known failure mode.

**What theory settles in advance.** **[derived]** Old codes and operators are frozen, so a solution to the
multi-step objective exists only if some placement of the ninth copy is composed at full gain by the frozen
operators. Copying an old copy's codes would satisfy the new-copy terms, but it would collide with that copy and
fail retention. `fold-in-bce` codes already place under single hops, which shows that well-placed single-hop
positions exist. Whether they also compose latently is not known.

**Known failure modes:**
- Cascading error (Guu): the target of this study.
- Exposure bias: accepted, and named above.
- Training targets that the base itself does not meet: removed by the filter.
- Latent multiplicity (`child` chains): those types are excluded by the filter, not repaired.

**What this adds.** Compositional training is established. As far as these searches show, it has not been applied
to entity introduction into a frozen relational space, with old-chain rehearsal as a retention mechanism. That is
provisional. Internally it tests whether the number line's short-step lesson transfers.

## Computation

**Theoretical cost per query** (d = 384, n′ = 774, forward multiply-adds):
- encode the start set: n′ d = 0.30 M;
- k hops: k d² = 0.15 M each;
- decode: n′ d = 0.30 M;
- mapping target: n′ d = 0.30 M.

That is 1.05 M at k = 1 and 1.34 M at k = 3. The per-update cost (batch 64) is about 1.1× v1's on average, and about
3× that with the backward pass. Chain truth comes from boolean fact-matrix products, at k n′² operations per query
on the CPU side.

**Filter:** for each seed, 66 candidate types (19 of length 2, 47 of length 3) × (8 copies × start count) latent reads: a few seconds.

**Fits:** 4 seeds × (`multistep` 9,000 + `multistep-oldchains` 9,000 + refit 2,250) = 81,000 updates. At 16–20 ms
per update (v1 measured 16–17 ms; latent hops add little) that is about 1,500 CPU s. Evaluation is v1's at about 8 s
per snapshot plus the added reads, for about 20 snapshots: about 300 s. In all, about **2,000 CPU s, roughly 10
minutes on 4 workers**. Cap 1 hour.

**Selection:** the chain-type filter is computed from the base before fitting, by a fixed rule. Nothing is selected
after the run.

**Storage:** new codes at 132 KB per snapshot. Frozen state as in v1, with a peak of about 0.7 GB per worker.

**Runtime JSON** is kept separate from deterministic results.

## Scaling

- Per query, the cost grows with chain length k only through k d² hop products. Encoding and decoding (n′ d)
  dominate for k ≤ 3.
- Chain truth by dense boolean products costs O(k n′²) per query. At much larger n it would need sparse adjacency.
- The number of chain types grows with relations and length. Sampling types rather than enumerating them keeps
  the cost per update fixed.
- The approach does not depend on copy structure. It needs only the told facts and the base's own latent
  composition, which the filter reads.

## Limits

- One base (d = 384, std). Detached, told-all only.
- Latent training against hard evaluation (exposure bias).
- Forward chain types only, and only those the base composes latently. `child` chains are excluded.
- Oracle replay of told facts and uniform old rehearsal, as in v1. Not an upper bound on what memory could do.

## Decisions (user, 2026-11-10: "go with your decisions")

1. **Arms:** `multistep` and `multistep-oldchains` with verdicts, plus `refit-copy7-multistep`. No `multistep-bce`.
2. **Chain length:** k uniform over {1, 2, 3}.
3. **Filter:** latent F1 ≥ 0.95 on trained copies. The prediction is restricted to the last relation's range class
   (the oracle target type), as the oracle executor does.
4. **Converse:** no latent transposed hops in training.

## Outputs (planned)

- Runner: `experiments/set_multistep_fold_in.py`, reusing `set_new_entities` (world, problem, `evaluate`), the mapping
  post hoc's `margins` and `field`, and the extensible-base study's interference read.
- Reports: `reports/set-multistep-fold-in-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-multistep-fold-in-v1/done/`; rerun the same command to resume.
- Smoke run (`EV_SMOKE=1`, seed 450, 100 and 200 updates) before the freeze: mechanics, timing, the filter's kept
  types, and v1's reused records verified by hash. Calibration is pinned to 100 batches.
- **Smoke result (2026-11-10):** all arms ran, and the v1 records hash-checked. The seed-450 filter keeps 17 of 19
  length-2 types and 40 of 47 length-3 types. It excludes `child.child` (latent F1 0.70), `child.child.child`
  (0.38), `child.child.likes` (0.83), `near.near.step` (0.94) and `near.near.near` (0.90), plus 4 types with no
  nonempty answer on the trained copies. Measured: about 30 ms per update alone and 37–45 ms with 4 workers sharing
  the CPU, which is about twice the estimate. Evaluation takes about 12 s per snapshot with the added reads. Peak
  RSS is 0.74 GB per worker. The revised total is about 81,000 × 0.04 s ≈ 3,300 CPU s of fitting plus about 400 s of
  evaluation, roughly 20 minutes on 4 workers. 43 s wall.
