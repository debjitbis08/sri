# Memory interface v1: how two-way heads and an entity memory meet in a hop, and whether the snap and the critic do separate jobs (contract)

2026-11-25. Frozen when committed with `experiments/memory_interface.py`. Asked by the user on 2026-11-24 before
sleeping: "The main gap is the interface between the two-way heads and memory... We need to specify whether memory
supplies candidates for the heads to score, or reads a query vector produced by an added predictor. Those have
different costs and failure modes. ... snapping establishes a valid stored state, not a correct relational answer. Your
proposed critic addresses that remaining gap in principle. Testing those two responsibilities separately is what makes
this sequence promising", and "run all possible studies and decide on new studies if required. Try to finish this
direction of exploration." Design choices are mine.

## Background

- **[read]** [Set stability v1](set-stability-v1-results.md): latent chains survive only with a return to valid
  states after each hop; nearest projection was exact while the margin was positive.
- **[read]** Two-way heads (relation two-way v1, family v1 and its confirmation) score candidate pairs (i, j) with
  shared bilinear features read in both argument orders. They give converse, union and partial intersection, and
  answered a withheld relation on the family fixture at threshold 0. They do not produce a next-state embedding.
- **[read]** Set operator scaling v1: the dimension needed to fit operators grew between n^0.66 and n^1.0.

## Questions

1. **Interface.** Does a hop work when memory supplies a shortlist of candidates for the heads to score
   (`shortlist-*`), or when an added predictor produces a query that memory reads and snaps (`snap`)? What does each
   cost in head evaluations, and how does each fail?
2. **Validity against correctness.** How often does the snap land on a valid stored entity that is the wrong answer,
   on facts that were told and on facts that were never told?
3. **Critic.** Do the heads, used as a critic on the snap's proposals plus two retries (`snap-critic`), reject the
   wrong ones and keep the right ones, and does that improve chains?
4. **Scale.** Do the answers to 1–3 hold as entities grow from 64 to 1,024, with chains of depth 8 (single answers)
   and 3 (sets)?

## Prior work

Shared survey: [JEPA notes](jepa-prior-work.md) and the relation overlap section of [prior work](prior-work.md).

- **Shortlist then rescore** is the standard retrieve-and-rerank pipeline: a cheap first stage (dual encoder or
  nearest neighbour) proposes candidates and an expensive cross scorer reranks them (e.g. dense retrieval with
  cross-encoder reranking, Nogueira and Cho 2019) **[familiar]**. Its failure mode is first-stage recall. The user's
  "cosine first" principle (2026-11-02) is the same idea. `shortlist-source` is a first stage with no relation
  information (keys nearest the source's own code); `shortlist-query` uses the predictor's query.
- **The predictor plus memory read** is a dual-encoder scorer: an MLP query q(r, i) against stored keys E_j by dot
  product, trained with a classification loss over all keys (as in retrieval training) **[familiar]**. A snap by
  "score > 0" is the threshold-and-re-embed step with the memory's keys as the decoder.
- **Propose and verify.** A generator whose outputs are checked by a separate verifier is the generate-then-verify
  pattern (e.g. verifiers for math reasoning, Cobbe et al. 2021) **[familiar]**. Its known failure is correlated
  errors: a verifier trained on the same data accepts the generator's plausible mistakes. Here both components are
  trained on the same told facts but have different forms (bilinear features against an MLP query), so how
  correlated their errors are is measured, not assumed.
- **What theory predicts [derived].**
  - On told facts both components can be exact, so validity and correctness only separate on untold facts.
  - `shortlist-source` recall should be near k/n for maps, since nothing places an entity's partners near it.
  - `snap-critic` can exceed `snap` only on rows where the right answer is among the snap plus two retries and the
    heads judge it correctly. It can be worse when the heads reject right snaps (false rejects).
  - Chain exactness at depth 8 is bounded by roughly (1 − u·ε_untold)⁸, where u = 0.2 is the untold fraction.
    Absolute "holds" levels may therefore fail for every arm; the comparisons are the informative readings.
- **Cheaper alternative.** Approximate nearest-neighbour search replaces the brute-force memory read at large n
  (O(log n) per query). It is not run: brute force reads the same answers. The cost model is reported.
- **What the study adds.** A direct measurement, at three entity counts, of the two interfaces the user named and of
  the split between snap validity and critic correctness. Nothing new as a method.

## Setup

**World** (seed and n): n ∈ {64, 256, 1024} entities with hidden ±1 features (P = 12).
- 12 **map** relations: for W standard normal, the permutation maximizing Σ z_iᵀ W z_π(i). One answer per source.
- 8 **set** relations: {(i, j) : z_iᵀ W z_j above the quantile giving 2.5 answers per source on average}.
- **Untold rows:** for each relation, 20% of sources chosen at random. Neither component ever trains on them.
- **Chains:** 12 map chains of depth 8 and 12 set chains of depth 3, relations drawn at random. Each is followed from
  96 start entities (all 64 at n = 64), every start separately. A hop maps every member of the current state and
  takes the union. States are capped at 64 members.

**Components** (d = 64), trained on single hops of told rows only:
- **Heads:** two-way heads with H = 64: score(i, j) = Σ_h w_h G_h(i, j) + v_h G_h(j, i) + b, with
  G_h(i, j) = σ(E_jᵀ B_h E_i + b_h). Balanced BCE over all candidates for 64 sampled sources per update, every relation
  at once. Adam 10⁻², cosine decay, 3,000 · n/64 updates (so each source is visited about equally often at every n).
- **Memory:** the heads' entity codes E, frozen, as keys and stored states.
- **Predictor:** MLP (two hidden layers of 512) from [relation code (32); E_i] to a query (q, b). Memory read:
  s_j = q · E_j + b for every key. Balanced BCE over all keys for 64 sampled sources per relation per update, E frozen.
  Adam 3 · 10⁻³, cosine decay, 3,000 · n/64 updates.

**Interfaces** (per member m of the state, relation r):

| Arm | Candidates | Who decides | Head evaluations |
|---|---|---|---|
| `heads-all` | all n entities | heads, logit > 0 | n |
| `shortlist-source` | 8 keys nearest E_m (no relation information) | heads, logit > 0 | 8 |
| `shortlist-query` | 8 keys with the highest read score s_j | heads, logit > 0 | 8 |
| `snap` | keys with s_j > 0 | the snap; no check | 0 |
| `snap-critic` | the snap's keys plus the next 2 by s_j | heads, logit > 0 | snap size + 2 |

Every arm except `heads-all` and `shortlist-source` makes one predictor call and one memory read (n · d multiplications
brute force) per member.

**Measures** per hop: exact states (the answer set equals the truth), micro F1; per member: exact on told and on untold
rows; candidate recall; snap members that are wrong (valid but wrong), overall and on untold rows; critic false accepts
(wrong candidates accepted) and false rejects (right candidates rejected), overall and on untold rows; read-score
margin of the right key over the best wrong key (single answers); head evaluations per state. Single-hop exact and F1
for heads and snap on told rows (fit) and untold rows (generalization), over all sources.

Seeds 524–527 (fresh). Three entity counts × four seeds = 12 fits. GPU (GTX 1650), `NFI_DEVICE=cuda`, venv
`/data/venvs/sri-cuda`.

## Readings (fixed before the run)

Per n (seed means unless stated):

- `heads fit`, `predictor fit`: told-row single-hop maps exact ≥ 0.95 and sets F1 ≥ 0.90, in 3 of 4 seeds. Readings
  below need both.
- `<arm> holds`: map chains exact at hop 8 ≥ 0.80 and set chains F1 at hop 3 ≥ 0.80.
- `<arm> matches full`: both values within 0.05 of `heads-all`.
- `critic separates`: critic false accepts ≤ 0.05 and false rejects ≤ 0.05 (map chains, all hops).
- `critic adds`: `snap-critic` − `snap` map chains exact at hop 8 ≥ 0.05, and > 0 in 3 of 4 seeds.
- Descriptive: snap valid-but-wrong fraction (all rows, untold rows); critic false accepts on untold rows; untold
  single-hop accuracy of heads and snap; head evaluations per state.

Across n: `<arm> scales`: `holds` at every n.

**Expected [hypothesis].** Both components fit at every n. On told rows the snap is almost never wrong; on untold
rows it is often valid but wrong. `shortlist-source` fails (recall near 8/n). `shortlist-query` matches `heads-all` at
8/n of its head evaluations. `snap-critic` adds over `snap` where the heads generalize better than the predictor, but
the critic does not separate on untold rows (correlated errors). No arm holds at depth 8, because untold hops recur.

## Selection record (before freezing; training fit only, seed 520)

1. CPU, d = 64, H = 32, predictor of width 256 trained by squared error onto E (the set-jepa form), 3,000 updates at
   every n: heads fit at 64 and 256, maps exact 0.81 at 1,024. Predictor snap maps exact 1.00 / 0.42 / 0.00.
2. GPU, updates scaled with n (3,000 · n/64), predictor width 512: heads maps exact 0.91 at 1,024; predictor still
   0.68 at 256 and 0.04 at 1,024 (training loss 0.45 at 1,024).
3. Predictor trained as a retrieval scorer (balanced BCE over all memory keys, read score > 0): told-row exact 1.00
   for maps and sets at every n.
4. H = 64 at n = 1,024: heads 1.00. Chosen: H = 64 everywhere.
5. Untold rows (20%) were added after step 4, because with every fact told both components were exact and the
   validity/correctness question could not arise. Nothing was tuned on untold rows.

Smoke run (seed 520, 200 updates per component): pipeline check only; its reads were printed at an untrained state
and chose nothing. Probe and smoke costs: `reports/memory-interface-v1-probe*-runtime.json`,
`reports/memory-interface-v1-smoke-runtime.json`.

## Scaling

- **Heads:** shared O(H d²), code 2H + 1 per relation. A full scoring pass is O(H n d) per member with the member's
  head vectors cached. Training as run is O(H · batch · n · d) per update.
- **Predictor:** O(h(d + 32) + h² + h d) parameters, independent of n. One call per member.
- **Memory read:** brute force O(n d) per member. With approximate nearest-neighbour search it is O(d log n) to
  retrieve the top candidates; the snap's "score > 0" rule then needs a candidate cap.
- **Interface cost per member:** `heads-all` n head evaluations; shortlists 8; `snap` 0; `snap-critic` snap size + 2.
- **Training cost** grows with n as run (updates ∝ n, each O(n) per sampled source). Learning untold facts is the
  part that does not scale by construction here: it depends on what the hidden features allow.
- **Not surviving scale-up:** brute-force reads, all-candidate training loss, one family of synthetic relations.

## Computation

`reports/memory-interface-v1-runtime.json`: per task, CPU and wall seconds for heads, predictor and reads; updates;
device; peak RSS.
