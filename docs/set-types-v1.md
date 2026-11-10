# Learned relation types v1 (draft contract, revision 2)

2026-11-10. Frozen when committed with `experiments/set_types.py`.

Revision 2 follows an external review of revision 1 (2026-11-10), pasted by the user. The changes:

**Supervision**
- Every answer-labelled query is a positive applicability example, empty answers included.
- Answer facts are forward only and come from the fixture's adjacency. Converse queries get no answer supervision.
- Held-out relations train on starts from copies 0–3 only, so that sharing can be told apart from shrinkage.

**Naming and claims**
- The gates are renamed source and target **types**; they are not the relation's algebraic domain.
- The capacity and projection claims are replaced by hypotheses, with a linear-probe diagnostic added.
- The claim that soft selection forms unions is removed.

**Arms and checks**
- A `private-parsimony` control is added.
- A predeclared check runs J = 4 and J = 16.

**Semantics and verdict**
- Strict semantics for applying a relation; the executable rules are specified.
- The verdict logic is repaired.

## Background

The [converse results](set-converse-v1-results.md) found that `transpose` is exact on starts of the right type.
- Every false positive was outside the relation's source type.
- None was inside the type but without edges.
- An oracle type mask alone gives "answers converse queries".
- The forward operators also respond to off-type inputs, as the alias read in the
  [controller study](set-controller-v1-results.md) showed.

Two of the user's earlier decisions apply:
- [Type meanings v1](type-meanings-v1.md): an off-type query is **meaningless**, not false and not empty.
  Applicability is a separate learned output, taught by example. There it reached 0.96 on trained relations but only
  0.35–0.41 on held-out relations.
- Relation meanings, types included, are **learned**, with no fixed starting vocabulary.

The user approved this direction on 2026-11-10. They accepted a gate-mass penalty as an explicit inductive bias, strict
semantics, and J = 8 as the main capacity.

**Types are not domains.** The relational domain of `owns` is the 128 people with at least one ownership edge. Its
applicability type is all 240 people: a person who owns nothing is a meaningful start with an empty answer.

These are deliberately different sets. The gates here learn **source and target types**: independently learned
constraints on applicability. A hard mask of this kind is a subidentity, a partial identity relation, so a typed
application has the shape

answer(S) = target_r ∧ hop_r(S), defined only when S lies within source_r.

Under converse the two types swap: source(r⁻¹) = target(r) and target(r⁻¹) = source(r). That swap is built in.
[Kleene algebra with domain](https://arxiv.org/abs/cs/0310054) gives context for domain operations; it does not make
them equivalent to these broader types.

## Question

Can source and target types be learned as gates read from frozen entity codes, with no type labels and with
applicability taught by example on some relations? Four questions follow:
1. Is meaningless kept apart from empty? In particular, are the 112 people who own nothing answered "empty"?
2. Does applicability transfer to relations never taught it, and to entities of their type never seen as their
   starts?
3. Is that transfer due to **sharing** gates across relations, or merely to **shrinking** gate mass?
4. With the swapped gates, does `transpose` answer converse queries with no oracle mask and no converse answer data?

## Setup

**Base.** Frozen copies8 checkpoints, seeds 450–453, with the converse study's conditions:
- main: d = 384, standard loss, bias decoder;
- secondary: d = 256, count targets, norm decoder.

E, the operator bank, α, β and the calibrated thresholds stay fixed; only the gates train. Forward hops use the trained
operators and converse hops use `transpose`.

**Gate pool.** J = 8 unlabeled units, g_j(e) = σ(w_jᵀ x_e + b_j). Each relation selects its source and target types by
soft selection over the pool:

source_r(e) = Σ_j softmax(δ_r)_j g_j(e),  target_r(e) = Σ_j softmax(ρ_r)_j g_j(e).

The converse uses the same selectors, swapped by construction. The slots are capacity, not a vocabulary: unnamed and
unlabeled. Choosing J = 8, twice this fixture's class count, still uses knowledge of the fixture, hence the J check
below.

Soft selection is a mixture, not a union. With disjoint slots A and B, a 40:60 mixture drops A's members under a 0.5
threshold. It suits this fixture, which has disjoint classes and one type per relation slot. It does **not** handle
overlapping or union types.

## Executable semantics

**Evaluation (hard).**
1. **Applicability.** For a hop (r or r⁻¹) on a nonempty set S: applicable iff min over members of source(e) ≥ 0.5.
   This is strict: any off-type member makes the whole query meaningless.
2. **Answer.** If applicable, the answer is {a : decoded hop(S) contains a, and target(a) ≥ 0.5}. Otherwise the outcome
   is **meaningless**.
3. **Empty input.** A hop on an empty set is applicable, and its answer is empty. This is a convention: an empty set
   carries no evidence about its type.
4. **Chains.** If any hop is meaningless, the chain is meaningless. That propagation rule is **built into the
   executor**, not learned. Detection at each hop is learned.
5. **Mixed sets** (members from more than one class) are specified as meaningless under strict semantics. They are
   reported apart, with no verdict.

**Training (soft).**
- Applicability probability of a training query (pure sets only): p_app(S) = mean over members of source(e).
- Answer probability for candidate a: p(a) = σ(k (s(a) − τ_r)) · target(a), with k = 4 for the bias decoder and 40
  for the norm decoder, as in the processor study.
- **Loss** = BCE(p_app, applicability label) + BCE(p, answer) on applicable queries + λ · gate mass (parsimony arms
  only). Applicability and answer terms have weight 1.
- **Gate mass** = mean over all n entities of source_r and target_r, averaged over relations; λ = 0.1. This is a
  penalty on average gate activation. It is not a guarantee of the smallest consistent semantic type.
- Every update recomputes the full gate vectors (J × n).

## Relations and supervision

| Group | Relations | Applicability labels | Answer facts (forward only) | Training starts |
|---|---|---|---|---|
| taught | `parent`, `child`, `owns`, `flip`, `near` | off-type starts labelled meaningless; in-type starts, including empty answers, labelled meaningful; for both directions | yes | all copies |
| held out, covered | `likes` (people → objects), `step` (positions → positions) | positive only: in-type starts with answer labels, including empties | yes | **copies 0–3 only** |
| held out, uncovered | `made-in` (objects → places; no taught relation touches places) | positive only | yes | copies 0–3 only |

- **Converse queries get no answer facts.** Converse answers come only from `transpose` gated by the swapped types.
- **Converse applicability labels** for the taught relations are type information about their arguments, not converse
  answers.
- **What the copies split separates.**
  - With positive labels on every member of a held-out relation's type, a private gate plus gate mass could shrink
    exactly onto that type, without sharing.
  - Training held-out relations only on copies 0–3 makes shrinkage predict "meaningless" for their type's members in
    copies 4–7.
  - Sharing (a slot learned from taught relations, which cover all copies) predicts "meaningful".
- **Starts:** singletons and windowed sets of sizes 1–8. For taught relations, classes are drawn in equal proportion.
  For held-out relations, only in-type starts are drawn.
- **Query kinds:** each training query's kind is drawn uniformly from 13 supervised kinds: 5 taught relations forward,
  5 taught relations converse (applicability only), and 3 held-out relations forward.
- **Decision gradient:** the answer term's gradient reaches only the target gate; the decoded scores are frozen.

## Arms

| Arm | Gates | Gate mass | Role |
|---|---|---|---|
| `untyped` | none (the converse study's `transpose`) | — | baseline |
| `shared-parsimony` | shared pool, J = 8 | λ = 0.1 | **main** |
| `shared` | shared pool, J = 8 | none | |
| `private-parsimony` | a source and a target gate per relation | λ = 0.1 | separates shrinkage from sharing |
| `private` | a source and a target gate per relation | none | the type meanings v1 design |
| `oracle-type` | true class masks | — | reference |

**J sensitivity** (predeclared): `shared-parsimony` at J = 4 and J = 16, main condition only. It is reported beside
J = 8, and J is not chosen afterwards.

**Linear-probe diagnostic.** Kept apart from the arms, and it uses true class labels:
- one logistic probe per class on the frozen codes, trained on all entities, to test separability;
- the same probe trained on copies 0–3 and tested on copies 4–7.

Probe training: Adam, lr 10⁻², 1,500 full-batch steps.

It separates representation limits from optimization or transfer failures.

Training: Adam, lr 10⁻³, 2,000 updates of 128 queries, stream `[2080, seed]`. No tuning.

## Evaluation

Stream 2081, the same suite for every arm. For every relation and both directions:

| Query family | Expected outcome |
|---|---|
| In-type singletons, by copy group (0–3 and 4–7) | answer, or meaningful empty (non-owners for `owns`; roots for `parent`⁻¹) |
| Off-type singletons | meaningless |
| In-type sets, 2–8 and 9–16 | answer |
| Off-type sets, 2–8 | meaningless |
| Mixed sets: 10 per relation and direction, each 2–7 in-type members plus 1–2 members of one other class | meaningless (reported apart) |

**Chains.**
- Well-typed chains with one converse, as in the converse study.
- **Ill-typed chains** (range of r ≠ source type of s, for example `made-in`;`parent`): 30 sampled length-2 types, from
  singletons, restricted to cases where the true intermediate set is nonempty. Empty-intermediate cases are reported apart: the empty-input convention makes them
  undetectable by design.

**Reads.**
- Outcome accuracy over the three outcomes.
- Meaningless recall on off-type queries.
- False meaningless on meaningful queries.
- **Meaningful-empty correctness**: the outcome is "empty", not "meaningless" and not a nonempty answer.
- Nonempty F1 on meaningful queries.
- **Sharing evidence.** Agreement over all entities between each held-out relation's gate and each taught relation's
  gate, with slot use reported beside it. Slot identity alone is weak evidence: slots can duplicate.

## Decision rule

Main condition, J = 8. Every criterion must hold in ≥ 3/4 seeds.

| Criterion | Condition |
|---|---|
| **A. taught** | on taught relations, both directions: meaningless recall ≥ 0.95, false meaningless ≤ 0.05, meaningful-empty correctness ≥ 0.95 |
| **B. transfers** | the same three thresholds on `likes` and `step`, both directions, **including copies 4–7** |
| **C. typed converse** | on converse queries of `step`, `owns` and `likes`: nonempty F1 ≥ 0.95 over in-type singleton, 2–8 and 9–16 starts; well-typed chain F1 ≥ 0.90; meaningless recall on off-type converse starts ≥ 0.95; meaningful-empty correctness ≥ 0.95 |

| A | B | C | Outcome |
|---|---|---|---|
| ✓ | ✓ | ✓ | **typed algebra works** |
| ✓ | ✓ | ✗ | **types transfer, converse fails** |
| ✓ | ✗ | ✓ | **taught only, converse works** |
| ✓ | ✗ | ✗ | **taught only** |
| ✗ | | | **fails** |

C is tested independently: approximate applicability accuracy does not imply chain accuracy.

**Sharing versus shrinkage.**
- **Sharing:** `shared-parsimony` passes B and `private-parsimony` fails B on copies 4–7.
- **Shrinkage:** both pass B.
- `made-in` is reported apart. "Meaningful" for places that were never seen is the expected limit.

## Expectations recorded before the run

**[hypothesis] Representation.** Classes are linearly separable on the frozen codes, at d = 384 and probably at
d = 256. The probe tests this; neither capacity nor projectability is claimed.

**[hypothesis] Taught relations.** Every typed arm passes A on taught relations if the probe separates.

**[hypothesis] Held-out relations, copies 0–3.** With positive-only labels on all of these starts:
- `private-parsimony` and `shared-parsimony` pass;
- `shared` and `private` may over-include, since nothing in their labels pulls the gate down. Answer BCE and negative
  gradients reaching a shared slot from taught relations are other downward pressures; whether they constrain
  held-out gates is empirical.

**[hypothesis] Held-out relations, copies 4–7.**
- `private-parsimony` marks them meaningless: it shrinks to the starts it saw.
- `shared-parsimony` passes only if its held-out gate selects a slot that taught relations made span all copies.

**[hypothesis] Converse.** C follows from correct gates on `step`, `owns` and `likes`. Set aggregation was the
converse study's other failure. It was off-type candidates summed over the set, which the target gate masks.

## Prior work

Searches 2026-11-10, standard web search:
- "Kleene algebra with domain Desharnais Möller Struth domain operator subidentity";
- "Krompaß type-constrained representation learning in knowledge graphs domain range constraints".

Evidence tags as in [prior work](prior-work.md).

- **Domain operations.** [Desharnais, Möller and Struth](https://arxiv.org/abs/cs/0310054) **[abstract]** extend
  Kleene algebra with domain and codomain operations. That is context: the applicability types here are
  independently learned constraints, broader than the relational domain.
- **Type constraints in knowledge-graph embedding.** [Krompaß, Baier and Tresp 2015](https://arxiv.org/abs/1508.02593)
  **[abstract]**:
  - Shown: RDF-Schema domain and range constraints, added to RESCAL, TransE and mwNN, improve link prediction. Where
    no schema is given, they infer domain and range from observed triples (a local closed-world assumption).
  - Differs from here: types are given or observed, not learned from applicability examples. Observed domains exclude
    meaningful empties by construction, so no observed-domain arm is included.
- **Type-violating negatives.** [Hubert et al. 2023](https://arxiv.org/abs/2303.00286) **[abstract]** treat negatives
  that violate domain or range constraints differently in link-prediction losses. That is close to the user's
  distinction between meaningless and false, with types given.
- **Three-valued logic** with a meaningless value: Bochvar **[familiar]**, as in type meanings v1.
- **Internal.** Type meanings v1 found poor transfer of per-relation applicability. This study adds shared gates, a
  gate-mass penalty, and a copies split that separates sharing from shrinkage.

**Cheaper alternatives included:** `oracle-type` (upper reference), `untyped`, and the probe.

**What this adds.** Nothing new as a method, as far as these searches show. It is an internal test of whether types
learned only from applicability examples:
- separate meaningless from empty;
- transfer to relations never taught them;
- do so through sharing rather than shrinkage.

## Computation

**Gates.**
- Pool: J (d + 1) parameters, plus 2 J selection logits per relation (`private` arms: 2 (d + 1) per relation).
- **Every training update:** full gate vectors for all n entities, O(J n d), about 2.1 × 10⁶ multiply-adds at J = 8,
  d = 384. Gate mass reuses them, O(n) per relation.
- **Per query:** gated hop and soft read, O(d² + n d), plus applicability O(|S|).
- **Training totals:** 2,000 × 128 queries. Adam keeps 2 extra floats per parameter.
- **Evaluation:** two cached masks per relation, source and target: 2 n floats each, 16 n in all. Applicability costs
  O(|S|) per query and target masking O(n).

**Fits.**
- 4 trained arms × 2 conditions × 4 seeds = 32;
- J sensitivity: 2 × 4 = 8;
- plus fixed-arm and probe evaluations.

- The smoke run (200 updates) took 4–6 s per fit, so about 40–60 s per full fit is expected.
- 5 workers, 1 thread each; cap 1 hour.
- Timing: a typed converse hop on a batch of 256 sets, with cached masks, median of 30 repeats after 5 warm-ups. The
  runtime JSON is kept separate.
- Smoke run: `EV_SMOKE=1`, seed 450, main condition, smoke-mode calibration. It checks mechanics only and was run
  before the freeze.

## Scaling

- Gates cost O(n) per relation per hop, the order of decoding.
- The pool grows with the number of types, not relations.
- Overlapping, nested or union types would need a different combination rule than a softmax mixture, such as a
  learned OR of slots. That is not tested here.

## Limits

- **Frozen codes.** Every entity was in base training, so the type of a **new** entity is not tested here. The copies
  split tests unseen *starts* of known entities only. Integration will need types of new entities.
- **Disjoint classes,** one type per relation slot.
- **Built-in propagation.** Meaningless propagation through chains is built into the executor.

## Outputs (planned)

- Runner: `experiments/set_types.py`.
- Reports: `reports/set-types-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-types-v1/done/`.
