# Learned relation types v1 (results)

2026-11-10. Results for the [contract](set-types-v1.md), runner `experiments/set_types.py` at ad600f3. Reports:
`reports/set-types-v1.json.gz`, `-summary.json` and `-runtime.json`.

The run covered:
- 2 conditions × 4 seeds × (fixed arms + 4 trained arms);
- the J check, J = 4 and 16, in the main condition.

All 48 tasks completed.

## Headline

**Every learned arm fails criterion A in both conditions, at the contract's budget of 2,000 updates. So no arm
reaches B or C.**
- The oracle type mask gives **typed algebra works** in both conditions. The executor and the verdict logic are
  sound.
- **Training had not converged.** Total loss was still falling steadily at the last logged step: 0.69 → 0.27 from step
  100 to step 1,700 in a typical fit. The verdict is therefore "fails at this budget". It is not evidence that the
  gates cannot be learned.
- **The frozen codes contain no type direction shared across copies.** Linear probes with true class labels separate
  every class when trained on all entities (1.00). Trained on copies 0–3, they score only 0.37–0.75 on copies 4–7.
  - So a type can only be memorized entity by entity, which matters for integration.
  - On these codes, any transfer of applicability to unseen entities must come from gates that other relations
    trained on those same entities.
- **Sharing, not shrinkage, carries what transfer there is**, though below threshold. At d = 384, for the held-out
  relations on copies 4–7, false meaningless was:

  | Arm | False meaningless, copies 4–7 |
  |---|---|
  | `shared-parsimony` | 0.06–0.12 |
  | `private-parsimony` | 0.30–0.35 |

  That is the direction the contract predicted for sharing.

## Criteria (main condition, d = 384, J = 8; per seed 450–453)

| Arm | A: meaningless recall / false meaningless / meaningful-empty | B (held-out): meaningless recall | B, copies 4–7: false meaningless | C: converse F1 / chain F1 |
|---|---|---|---|---|
| `untyped` | 0 / 0 / 1.00 | 0 | 0 | 0.91–0.94 / 0.87–0.92 |
| `oracle-type` | 1.00 / 0 / 1.00 | 1.00 | 0 | 0.99 / 0.97 |
| `shared-parsimony` | 0.97–1.00 / **0.04–0.22** / 0.85–0.99 | 0.57–0.99 | 0.06–0.12 | 0.53–0.76 / 0.48–0.78 |
| `shared` | 0.96–1.00 / 0.02–0.20 / 0.88–1.00 | 0.23–0.70 | 0.00–0.16 | 0.48–0.86 / 0.45–0.79 |
| `private-parsimony` | 1.00 / 0.05–0.18 / 0.77–0.94 | 0.64–0.67 | **0.30–0.35** | 0.46–0.60 / 0.47–0.60 |
| `private` | 1.00 / 0.03–0.14 / 0.83–0.96 | 0.31–0.35 | 0.04–0.13 | 0.71–0.85 / 0.64–0.83 |
| `shared-parsimony`, J = 16 | 0.98–1.00 / 0.02–0.12 / 0.92–1.00 | 0.70–0.92 | 0.06–0.12 | 0.69–0.83 / 0.62–0.82 |
| `shared-parsimony`, J = 4 | 0.83–1.00 / 0.05–0.23 / 0.86–0.99 | 0.64–0.99 | 0.15–0.41 | 0.38–0.74 / 0.33–0.78 |

The thresholds were: meaningless recall ≥ 0.95, false meaningless ≤ 0.05, meaningful-empty correctness ≥ 0.95, and
for C, F1 ≥ 0.95 and chain F1 ≥ 0.90.

In the secondary condition (d = 256, count targets), every learned arm is worse: false meaningless 0.16–0.50 on the
taught relations.

## Findings

**1. Taught types are recognized but underfit, and strict semantics amplifies the misses.**
- Off-type queries are caught: meaningless recall 0.96–1.00 on the taught relations.
- The person gates miss some people. In the fits inspected (seeds 450 and 451 of `shared-parsimony`, seed 450 of
  `private`), they included 209–239 of 240 people.
- Under strict semantics, one missed member makes the whole set meaningless, so false meaningless grows with set size.
  For `shared-parsimony` in seed 451:

  | Starts | False meaningless |
  |---|---|
  | singletons | 0.12 |
  | 2–8 sets | 0.20 |
  | 9–16 sets | 0.48 |

- The worst single case is `owns`⁻¹, whose source type is objects: 0.40–0.79 false meaningless in two seeds of
  `shared-parsimony`. The object gate shrank to 156 or 233 of 256.

**2. Without negatives, held-out gates are too wide; the gate-mass penalty narrows them only partly.** Source gates of
the held-out relations, `shared-parsimony`, seed 450:

| Relation | Gate size | True type size |
|---|---|---|
| `likes` | 532 | 240 |
| `made-in` | 530 | 256 |

Meaningless recall on the held-out relations:

| Arm | Meaningless recall |
|---|---|
| `shared` | 0.23–0.70 |
| `shared-parsimony` | 0.57–0.99 |
| `private` | 0.31–0.35 |
| `private-parsimony` | 0.64–0.67 |

Gate mass at λ = 0.1 is weaker than the answer and applicability terms over this budget. `step`, whose type is
positions, is mostly right in some seeds (gate 128 of 128).

**3. Sharing beats shrinkage on unseen copies.**
- `private-parsimony` shrinks the held-out gates onto the copies it saw. Its false meaningless on copies 4–7 is
  0.30–0.35, and its meaningful-empty correctness there is 0.455.
- `shared-parsimony` is at 0.06–0.12.
- Both fail B, so the contract's sharing-versus-shrinkage read is "neither transfers". The gap matches the
  hypothesis that shared gates carry type to entities a relation never started from.

**4. J.** J = 16 is somewhat better than J = 8 on every criterion, and J = 4 is worse. J was not chosen afterwards;
J = 8 remains the reported arm.

**5. Ill-typed chains and mixed sets.**
- Where the true intermediate set is nonempty, ill-typed chains are detected at 0.68–0.98 by the parsimony arms
  (d = 384, all J). The oracle detects 0.97–1.00. The misses follow from the over-wide held-out gates.
- Mixed sets are called meaningless at 0.91–1.00 by the parsimony arms.

**6. Converse.** C fails for every learned arm because the gates themselves are wrong: false meaningless removes
answers, and too-wide gates admit off-type candidates. With exact gates (`oracle-type`), typed `transpose` reaches
0.99 F1, 0.97 on chains and 1.00 meaningless recall, with no converse answer data.

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| Classes linearly separable on the frozen codes | Yes when trained on all entities (1.00); no direction transfers across copies (0.37–0.75) |
| Every typed arm passes A | No, at 2,000 updates: underfit, amplified by strict semantics |
| Parsimony arms pass held-out copies 0–3 | No: gates too wide (meaningless recall 0.57–0.99) |
| `private-parsimony` marks copies 4–7 meaningless; `shared-parsimony` does not | The direction held (0.30–0.35 against 0.06–0.12); neither met thresholds |
| C follows from correct gates | Confirmed by the oracle (0.99 / 0.97) |

## What this means

- **The typed algebra works when the types are right:** the oracle gives exact applicability and converse with no
  converse data.
- **The open problems are learning the types:**
  - **Convergence and a negative signal for untaught relations.** That is a budget and objective question for a
    follow-up.
  - **Representation.** These codes encode identity, not type: no direction transfers across copies. In this world,
    that leaves only memorized, shared gates. For integration, the type of a *new* entity would have to come from its
    code. That needs codes in which type is a shared component: learned from type pressure during code learning, or
    supplied by senses, such as "this is a sound".

## Limits

- One budget (2,000 updates), not converged.
- Frozen codes.
- Disjoint classes.
- Meaningless propagation through chains is built in.
- The probe uses true labels and is a diagnostic only.

## Computation

- **Run:** 270 s wall on 5 workers with 1 thread each; 1,295 s CPU; peak RSS 0.38 GB.
- **Per fit:** about 30 s of training at 15 ms per update (d = 384) and 12.5 ms per update (d = 256). Evaluation took
  about 2 s.

Trainable parameters:

| Arm | d = 384 | d = 256 |
|---|---|---|
| `shared-parsimony`, J = 8 | 3,208 | 2,184 |
| `shared-parsimony`, J = 16 | 6,416 | |
| `private` | 6,160 | |

**Fixed tasks:** 8–10 s per seed, including the probes (4–5 s).

**Typed converse hop** (batch 256, cached masks, median):

| Condition | Typed | Untyped |
|---|---|---|
| d = 384 | 4.56–4.73 ms | 4.62 ms |
| d = 256 | 2.96 ms | 2.75 ms |

The gates cost nothing measurable at evaluation.

## Next step

The user's. Two follow-ups are possible. Both would be new contracts:
1. **Convergence extension:** the same design with a longer predeclared budget, which costs minutes.
2. **Types that live in the codes:** type pressure while learning entity codes, so that type becomes a shared
   component. The integration case, new entities, needs this.
