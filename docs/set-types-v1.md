# Learned relation types v1 (draft contract)

2026-11-10. **Draft for review, not frozen.** No runner yet.

## Background

The [converse results](set-converse-v1-results.md) left one gap. `transpose` is exact on starts of the right type,
but every false positive it produced was an entity of the wrong type (off-type). None was an in-type entity without
edges. An oracle type mask alone gives "answers converse queries". The forward operators answer off-type inputs too,
as the alias read in the [controller study](set-controller-v1-results.md) showed.

Two of the user's earlier decisions shape the design:
- [Type meanings v1](type-meanings-v1.md): an off-type query is **meaningless**, not false and not empty. Applicability
  is a separate learned output, taught by example. That study's applicability reached 0.96 on trained relations but
  only 0.35–0.41 on held-out relations.
- Relation meanings, types included, are **learned**, with no fixed starting vocabulary.

The user approved this direction on 2026-11-10.

**Why types are part of the algebra.** In relation algebra, a relation's domain is a subidentity: a partial identity
that keeps exactly the entities R applies to. In this executor, sets are decoded and re-encoded after every hop, so a
subidentity is simply a per-entity gate. A well-typed relation then acts as

answer(S) = range_r ∧ hop_r(S ∧ dom_r),

and the converse swaps the two gates: dom(r⁻¹) = range(r) and range(r⁻¹) = dom(r).

**Why not projection operators.** Projections onto type subspaces are not usable here. At d = 384 and n = 688, the
four classes would need subspaces of dimension 240 + 256 + 64 + 128 = 688 > d, so they cannot be orthogonal. A
linear read of each entity's code can still express any partition: the capacity of a linear threshold unit is about
2d = 768 random points.

## Question

Can relation types be learned as gates read from entity codes, with no type labels? Applicability is taught by
example on some relations. Three questions follow:
1. Is meaningless separated from empty? In particular, are the 112 people who own nothing answered "empty" and not
   "meaningless"?
2. Does applicability transfer to relations never taught it, when their types are already learned from other
   relations?
3. Does typed `transpose` then answer converse queries with no oracle mask?

## Setup

**Base.** Frozen copies8 checkpoints, seeds 450–453, the same two conditions as the converse study:
- main: d = 384, standard loss, bias decoder;
- secondary: d = 256, count targets, norm decoder.

Entity codes E, the operator bank, α, β and the calibrated thresholds stay fixed. Only the type readers are trained.
Every hop is decoded and re-encoded. Converse hops use `transpose`.

**Type readers.** A pool of J = 8 unlabeled gate units, twice the number of classes in the fixture:

g_j(e) = σ(w_jᵀ x_e + b_j).

Each relation picks its domain and range by soft selection over the pool:

dom_r(e) = Σ_j softmax(δ_r)_j g_j(e),  range_r(e) = Σ_j softmax(ρ_r)_j g_j(e).

The slots are capacity, not a vocabulary: no slot is named or labelled, and nothing says how many are used.

**Query outcome.** A query (r or r⁻¹, S) on a pure set S (all members from one class) has one of three outcomes:
- **meaningless**, if the mean domain gate over S is < 0.5;
- **empty**;
- an **answer**: range_r ∧ hop_r(S ∧ dom_r), read by the calibrated decoder.

Mixed sets, with members from more than one class, are reported apart and carry no verdict.

## Relations and supervision

| Group | Relations | Applicability examples | Answer facts |
|---|---|---|---|
| taught | `parent`, `child`, `owns`, `flip`, `near` | yes: off-type starts labelled meaningless, for both directions | yes |
| held out, types covered | `likes` (people → objects, as `owns`), `step` (positions → positions, as `flip` and `near`) | **none** | yes, from in-type starts |
| held out, type uncovered | `made-in` (objects → places; no taught relation touches places) | **none** | yes |

**Answer facts** are the forward and converse single-step queries from in-type starts. For the held-out relations,
which have no trained converse operator, the converse targets come from the transpose. These starts include
meaningful empties, such as the people who own nothing for `owns`. The supervision never contains a type label;
types are only implied by which queries are meaningless.

## Arms

| Arm | Readers | Selection | Bias |
|---|---|---|---|
| `untyped` | none (the converse study's `transpose`) | — | — |
| `shared-parsimony` | shared pool | soft over the pool | parsimony: λ · mean over entities of dom_r and range_r, so that each relation takes the smallest gate consistent with its examples |
| `shared` | shared pool | soft over the pool | none |
| `private` | one domain and one range reader per relation, no pool | — | none; corresponds to type meanings v1's per-relation applicability |
| `oracle-type` | true class masks | — | reference |

There are no observed-domain arms, of the local closed-world kind that infers types from observed facts. Such a gate
would exclude meaningful empties by construction, as the converse study found for the predicted domain.

## Training

- **Loss:**
  - binary cross-entropy of applicability, from the taught relations' meaningless and meaningful starts;
  - binary cross-entropy of the gated answer read, on answer facts from every relation;
  - the parsimony term, in `shared-parsimony` only.
- **Schedule:** Adam, lr 10⁻³, 2,000 updates of 128 queries, stream `[2080, seed]`.
- **λ:** 0.1, fixed before the run. One value, no tuning; a different λ would be a new contract.
- **Starts:** singletons and windowed sets of sizes 1–8 from all four classes, in equal proportion.

## Evaluation

The suite uses stream 2081; every arm uses the same suite. For every relation, in both directions:

| Query family | Expected outcome |
|---|---|
| In-type singletons | answer, or empty (non-owners for `owns`; roots for `parent`⁻¹) |
| Off-type singletons | meaningless |
| In-type sets, 2–8 and 9–16 | answer |
| Off-type sets, 2–8 | meaningless |
| Mixed sets | reported apart, no verdict |

**Chains:**
- Well-typed chains with one converse, as in the converse study.
- **Ill-typed chains**, where the range of r is not the domain of s (for example `made-in`;`parent`). These should
  become meaningless at the second hop. Whether meaningless propagates through composition is measured, not taught.

**Reads:**
- Three-way outcome accuracy.
- Meaningless recall on off-type queries.
- **False meaningless** on meaningful queries, with meaningful empties reported apart.
- Nonempty F1 and empty-answer correctness on meaningful queries.
- The learned selection: which slots each relation uses; whether `likes` shares a slot with `owns` and `step` with
  `flip`.

## Decision rule

Main condition, per arm, over 4 seeds. Each criterion must hold in ≥ 3/4 seeds.

| Criterion | Condition |
|---|---|
| **A. applicability taught** | on taught relations, meaningless recall ≥ 0.95 and false meaningless ≤ 0.05 in both directions; false meaningless on meaningful empties ≤ 0.05 |
| **B. applicability transfers** | the same thresholds on `likes` and `step`, both directions |
| **C. typed converse** | the converse study's rule (primary ≥ 0.95, chain ≥ 0.90), with its rejection value replaced by meaningless recall on off-type converse starts (≥ 0.95) |

Verdicts:
- **typed algebra works:** A, B and C hold.
- **taught only:** A holds, but not B.
- **fails:** A does not hold.

`made-in` (type uncovered) is reported apart. A fall-back to "meaningful" there is the expected limit, not a failure.

## Expectations recorded before the run

- **[derived] Capacity.** A linear gate on frozen codes can express every class at d = 384, so A should be reachable
  by every typed arm.
- **[hypothesis] Transfer needs sharing and parsimony.** Without parsimony, a held-out relation's gate is pushed up by
  its starts and pushed down by nothing. It can settle on any slot that covers its starts, including one that covers
  everything. `private` should repeat type meanings v1's poor transfer. Only `shared-parsimony` is predicted to pass
  B.
- **[hypothesis] Meaningful empties stay meaningful,** because they appear as in-type starts with empty answers. The
  risk is a slot that tracks the actual domain instead of the type.
- **[derived] Typed converse.** With exact domain and range gates, the converse study's off-type errors are removed by
  construction. C then reduces to A and B in the converse direction.

## Prior work

Searches 2026-11-10, standard web search:
- "Kleene algebra with domain Desharnais Möller Struth domain operator subidentity";
- "Krompaß type-constrained representation learning in knowledge graphs domain range constraints".

Evidence tags as in [prior work](prior-work.md).

- **Domain and range as algebraic operations.** Kleene algebra with domain
  ([Desharnais, Möller and Struth](https://arxiv.org/abs/cs/0310054)) [abstract] adds equational axioms for domain
  and codomain operations. That domain is a subidentity (a test) is [familiar], not confirmed in these results. The
  gates here correspond to those operations.
- **Type constraints in knowledge-graph embedding.**
  [Krompaß, Baier and Tresp 2015](https://arxiv.org/abs/1508.02593) [abstract] add RDF-Schema domain and range
  constraints to RESCAL, TransE and mwNN, and report gains. Where the schema is missing, they infer domain and range
  from observed triples (a local closed-world assumption).
  - Differs from here: their types are given or observed, not learned from applicability examples.
  - That inference corresponds to the predicted or observed domain, which by construction excludes meaningful empties
    (non-owners).
- **Treating type-violating negatives differently.**
  [Hubert et al. 2023](https://arxiv.org/abs/2303.00286) [abstract] add domain and range constraints to the loss
  functions of link prediction, so that type-violating negatives are treated apart from other negatives. That is
  close to the user's meaningless-versus-false distinction, with types given there.
- **Three-valued logic with a meaningless value:** Bochvar [familiar], as in type meanings v1.
- **Internal.** [Type meanings v1](type-meanings-v1.md): applicability taught by example; poor transfer to held-out
  relations (0.35–0.41) with per-relation applicability. This study adds shared, parsimonious gates.

**Cheaper alternatives included.** `oracle-type`, an upper reference, and `untyped`.

**What this adds.** As far as these searches show, nothing new as a method. It is an internal test of whether types,
learned only from applicability examples as shared gates, separate meaningless from empty and transfer to relations
never taught applicability.

## Computation

**Gates.**
- Pool: J (d + 1) parameters, plus 2 J selection logits per relation.
- Each gate vector over all n entities costs O(J n d) to compute, and can be cached per relation as n floats.
- Per query: O(|S|) for applicability and O(n) to mask the candidates, the same order as the read.

**Training.** 2,000 × 128 queries, each a gated hop and read, O(d² + n d). Adam keeps 2 extra floats per parameter.

**Fits.** 3 typed arms × 2 conditions × 4 seeds = 24, expected at seconds to a few minutes each, plus fixed-arm
evaluations. 5 workers, 1 thread each; cap 1 hour. Timing and runtime JSON kept as in the converse study.

## Scaling

- Gates cost O(n) per relation per hop, the order of decoding.
- The pool grows with the number of types, not relations.
- Selection costs 2 J per relation.
- With overlapping or nested types (a pet is an animal and an owned thing), a relation may need a union of slots.
  Soft selection allows that, but this fixture has only disjoint classes.

## Limits

- **Frozen codes.** Every entity was in base training, so this study cannot test the type of a **new** entity.
  Integration will need that: types inferred from a new entity's code or relations. That is a later study.
- **Disjoint classes.** The fixture's classes are disjoint, so overlapping and nested types are not tested.

## Decisions for the user before freezing

1. **Parsimony bias.** Is a bias toward the smallest consistent type acceptable as part of learning, or is it too close
   to building in a form?
2. **Mixed sets.** Should a query on a mixed set be meaningless if any member is off-type? Or should it answer for the
   applicable members? The draft reports mixed sets apart with no verdict.
3. **J = 8 slots.** Acceptable, or should the pool size vary?

## Outputs (planned)

- Runner: `experiments/set_types.py`.
- Reports: `reports/set-types-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-types-v1/done/`.
