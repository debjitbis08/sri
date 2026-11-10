# Types from operator geometry v1 (draft contract)

2026-11-10. Frozen when committed with `experiments/set_types_geometry.py`.

## Background

This study follows the user's point (2026-11-10) that the code space's geometry was meant to supply the pressure to
reuse types. It is step 2 of the plan they pasted.

**What the earlier types studies found.**
- In the [longer-budget types study](set-types-long-v1-results.md), taught types were learned exactly.
- Relations never taught applicability did not reuse those types. With spare slots and gate mass, they fitted
  private gates to the copies they had been trained on.

**What the post hoc geometry read found** ([note](set-types-geometry-posthoc.md)), by held-out prediction from copies
0–3 to copies 4–7:
- Raw codes carry type weakly (linear probe 0.35–0.71) and carry copy identity (objects 0.93–1.00).
- The operator-response profile carries type (0.97–1.00) and no copy identity (about chance). The profile of entity e
  is the 8 numbers ‖M_r x_e‖ / ‖x_e‖, one per relation r.
- Relation codes α and the operator subspaces predict no types: at or below chance at d = 384.

Type is therefore present in how the operators act on codes, a quadratic feature, and absent from the relation codes.

## Question

With codes and operators frozen, two questions:
1. Do gates that read the operator-response profile let relations never taught applicability reuse taught types,
   including on entities they never started from, without a slot-economy penalty?
2. Do selectors read from relation codes (δ_r = f(α_r)) add anything?

Reshaping the codes is a separate later step: the plan's step 3, if this one fails.

## Setup

Everything is as in [types v1](set-types-v1.md) and its longer budget, except the gates' input and the selectors:
- the frozen copies8 checkpoints, at d = 384 (standard loss; **main**) and d = 256 (count targets);
- strict semantics, with the executable rules of v1, revision 2;
- supervision: applicability taught on `parent`, `child`, `owns`, `flip`, `near`; held-out `likes` and `step` (types
  covered) and `made-in` (target type uncovered) train on copies 0–3 only;
- the evaluation suite, the reads, and criteria A, B and C;
- budget: 20,000 updates, at which the parsimony arms converged in the longer run;
- streams `[2080, seed]` and 2081.

**Response features.**
- z(e) = standardize([‖M_r x_e‖ / ‖x_e‖]_r), r over the 8 relations. Standardization uses mean and standard deviation
  over all n entities: unsupervised statistics, no labels.
- This is a **fixed quadratic readout of the learned operators**, disclosed as built in, like the hard re-encoding. It
  includes the held-out relations' operators. Those operators were trained only on the held-out relations' forward
  facts, which the supervision allows.

**Gates.** g_j(e) = σ(w_jᵀ z(e) + b_j). Each relation's source and target types are a soft selection over the pool,
as in v1, unless the selectors are read from α (below).

## Arms

| Arm | Gate input | Selectors | Gate mass | Role |
|---|---|---|---|---|
| `resp-shared-parsimony` | z(e) | per relation, J = 8 | λ = 0.1 | **main** |
| `resp-shared` | z(e) | per relation, J = 8 | none | |
| `resp-shared-parsimony-J16` | z(e) | per relation, J = 16 | λ = 0.1 | capacity check |
| `resp-private-parsimony` | z(e) | one gate per relation and side, no pool | λ = 0.1 | does geometry alone, without sharing, give transfer? |
| `resp-alpha-parsimony` | z(e) | **δ_r = A_s α_r + c_s and ρ_r = A_t α_r + c_t**: linear maps from the 4-dimensional relation code, 5 J parameters per side; J = 8 | λ = 0.1 | relation geometry controls the choice |
| `code-shared-parsimony` | x_e | per relation, J = 8 | λ = 0.1 | control: the longer run's main arm, rerun in this runner |
| `oracle-type`, `untyped` | — | — | — | references |

**How the arms are compared.**
- **Response against code:** `resp-shared-parsimony` against `code-shared-parsimony`. Only the gate input differs.
- **Sharing:** `resp-private-parsimony` against `resp-shared-parsimony`. If both transfer, the geometry, not the
  sharing, carries the reuse.
- **Relation geometry:** `resp-alpha-parsimony` against `resp-shared-parsimony`. A selector shared through α cannot
  give a held-out relation an arbitrary private slot. It can only pick what its code implies. The post hoc read
  predicts that α implies nothing useful.

## Decision rule

Main condition. Criteria A, B and C are defined exactly as in v1 (revision 2), each to hold in ≥ 3/4 seeds. B
includes copies 4–7. Outcomes are named as in v1.

**Additional reads, no verdict:**
- **geometry gives reuse:** `resp-shared-parsimony` passes B and `code-shared-parsimony` does not;
- **geometry alone:** `resp-private-parsimony` passes B too;
- **α selectors:** the gain of `resp-alpha-parsimony` over `resp-shared-parsimony` on the B and C values, per seed;
- **J:** J = 16 is reported beside J = 8; J is not chosen afterwards;
- **sharing evidence:** each held-out gate's agreement with the taught gates over all entities; slot use beside it;
- **`made-in`:** reported apart, especially its target type, places. No taught relation touches places.

## Expectations recorded before the run

- **[hypothesis] A.** All response arms pass A at d = 384: types are linearly separable in z (probe 0.97–1.00).
- **[hypothesis] B, copies 4–7.** The response arms pass: z carries no copy identity, so a gate fitted to copies 0–3
  covers copies 4–7 too. `code-shared-parsimony` repeats the longer run's failure, with false meaningless 0.29–0.67 on
  copies 4–7.
- **[hypothesis] `resp-private-parsimony` transfers across copies too**, which would show that the geometry alone
  carries reuse. Without gate mass, `resp-shared` may still over-include off-type entities: the copy argument says
  nothing about off-type negatives for held-out relations.
- **[hypothesis] `made-in`'s target type, places,** may be recovered without any taught relation. A gate fitted to the
  places it saw in copies 0–3 extends to all places, if places form a separable region of z.
- **[hypothesis] α selectors** add nothing at d = 384.
- **[derived] C** follows from correct gates, as with the oracle: converse F1 0.99, chains 0.97.

## Prior work

Search 2026-11-10, standard web search: "SDType Paulheim Bizer type inference noisy RDF data statistical distribution
of properties". The other sources are from the [types v1](set-types-v1.md) contract.

- **Types inferred from the relations an entity takes part in.** SDType
  ([Paulheim and Bizer 2013](https://doi.org/10.1007/978-3-642-41335-3_32)) **[abstract]** infers an entity's types
  from the statistical distribution of the properties it uses, with conditional probabilities P(type | property) per
  incoming or outgoing link.
  - Differs from here: SDType reads observed links, which are discrete statistics with type labels for calibration.
    Here the gates read how the learned operators respond to a code. That response exists for entities with no
    observed link of that relation, and no type labels are used.
  - Hypothesis for us: the operator-response profile is a learned, continuous counterpart of "which relations an
    entity participates in".
- **Distributional characterization:** an item is known by the relations it enters into, in the sense of the
  distributional hypothesis **[familiar]**.
- **Type constraints in embeddings and type-violating negatives**
  ([Krompaß et al. 2015](https://arxiv.org/abs/1508.02593); [Hubert et al. 2023](https://arxiv.org/abs/2303.00286))
  **[abstract]**, as in v1.
- **Internal.** [Geometry post hoc](set-types-geometry-posthoc.md): the profile carries type and no copy identity.

**What theory settles in advance.** Nothing beyond linear separability, which the post hoc probe measured. Whether the
gates converge there, and whether held-out relations select the right slots, are empirical.

**Known failure modes.**
- **Over-inclusion without negatives:** measured by meaningless recall on held-out relations.
- **Inverted response directions:** off-type entities often respond more strongly, for example `flip`, AUC 0.004–0.04.
  A linear gate can use either sign.
- **Leakage of the held-out relation's own operator into z:** disclosed above; allowed by the supervision.

**Cheaper alternatives included:** `oracle-type` and `untyped`.

**What this adds.** As far as these searches show, nothing new as a method. It is an internal test of whether this
code space's geometry, as the operators expose it, gives reuse of types without an explicit economy pressure.

## Computation

- **Features:** z for all entities, computed once per checkpoint: R matrix-vector products of size d² per entity,
  O(R n d²), about 8 × 10⁸ multiply-adds at d = 384. Storage R n floats.
- **Gates:**
  - pool: J (R + 1) parameters, plus 2 J selection logits per relation;
  - α selectors: 2 (K + 1) J instead;
  - private gates: 2 R (R + 1).
- **Per update:** the gates over all entities cost O(J n R), cheaper than v1's O(J n d). The 128 gated hops and reads
  cost O(d² + n d) each and dominate.
- **Fits:**
  - 6 trained arms × 4 seeds at d = 384;
  - 4 trained arms × 4 seeds at d = 256, without J16 and `code-shared-parsimony`;
  - 40 fits in all, plus fixed tasks.
- **Time:** about 5 minutes per fit, judging from the longer run; about 45 minutes on 5 workers with 1 thread each;
  cap 3 hours.
- **Runtime JSON:** kept separate.

## Scaling

- The profile has one entry per relation: O(R) features per entity, costing O(R d²) to compute.
- With many relations, the profile grows with R, and its cost with R d² per entity. Sampling or low-rank operator
  readouts would bound it; neither is tested.
- For a **new** entity, the profile needs only its code and the existing operators. A new entity's type can then come
  from geometry, which raw-code gates could not give. This study still uses only trained entities.

## Limits

- Frozen codes and operators.
- Disjoint classes.
- A built-in feature map (operator-response norms).
- Built-in propagation of "meaningless" through chains.
- Only 8 relations, so relation-geometry reads are coarse.

## Decisions (user, 2026-11-10)

1. **The response features.** Fixed operator-response norms are accepted as a disclosed built-in readout.
2. **Held-out operators in z.** The held-out relations' own operators stay in z: all 8 relations.

## Outputs (planned)

- Runner: `experiments/set_types_geometry.py`.
- Reports: `reports/set-types-geometry-v1.json.gz`, `-summary.json` and `-runtime.json`.
- Durable records: `runs/set-types-geometry-v1/done/`.
- **Convergence read:** relative loss change over the last 20% of training, with converged meaning a change under 5%,
  as in the longer run.
- **Smoke run:** `EV_SMOKE=1`, seed 450, main condition, 200 updates, smoke-mode calibration. It checks mechanics only
  and was run before the freeze.
