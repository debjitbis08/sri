# Types from operator geometry v1 (results)

2026-11-10. Results for the [contract](set-types-geometry-v1.md); runner `experiments/set_types_geometry.py` at
9c61b46. The run had 48 tasks, all completed.

Reports:
- `reports/set-types-geometry-v1.json.gz`;
- `reports/set-types-geometry-v1-summary.json`, including the convergence read;
- `reports/set-types-geometry-v1-runtime.json`.

## Headline

**Gates that read the operator-response profile give typed algebra works in both conditions.** This holds for the
main arm, `resp-shared-parsimony`, at J = 8 and at J = 16, and needs no slot-economy penalty:
- taught types are exact;
- held-out `likes` and `step` reuse the taught types, including in copies 4–7, which they never trained on;
- typed `transpose` answers converse queries, with no converse answer data.

The raw-code control (`code-shared-parsimony`) fails transfer with the same supervision, budget and streams. It
reproduces the longer run's numbers exactly. So **the gate input, the code geometry as the operators expose it,
supplies the reuse pressure.** This is what the user expected the geometry to do.

| Read (main condition) | Result |
|---|---|
| geometry gives reuse | **yes** |
| geometry alone (`resp-private-parsimony` also passes B) | **yes** at d = 384; at d = 256, private gates miss B narrowly |
| α selectors | no help; worse at d = 384 |

## Outcomes

| Arm | d = 384 (main) | d = 256 (secondary) |
|---|---|---|
| `oracle-type` | typed algebra works | typed algebra works |
| **`resp-shared-parsimony`, J = 8** | **typed algebra works** | **typed algebra works** |
| `resp-shared-parsimony`, J = 16 | typed algebra works | — |
| `resp-private-parsimony` | typed algebra works | taught only |
| `resp-shared` (no gate mass) | taught only | taught only, converse works |
| `resp-alpha-parsimony` | taught only | types transfer, converse fails |
| `code-shared-parsimony` (control) | taught only | — |
| `untyped` | fails | fails |

### Main arm, per seed (450–453)

**d = 384**

| Criterion | Value |
|---|---|
| A | meaningless recall 1.00; false meaningless 0; meaningful empties 1.00 |
| B, held-out meaningless recall | 1.00 |
| B, false meaningless, copies 4–7 | 0, 0.007, 0, 0 |
| B, meaningful empties, copies 4–7 | 1.00 |
| C, converse F1 | 0.992, 0.979, 0.996, 0.994 |
| C, chain F1 | 0.973, 0.962, 0.973, 0.970 |
| C, meaningless recall | 0.999–1.00 |

These match the oracle (converse F1 0.990–0.996, chains 0.970–0.974).

**d = 256**

| Criterion | Value |
|---|---|
| A, B | as at d = 384: 1.00 and 0 throughout |
| C, converse F1 | 0.961–0.979 |
| C, chain F1 | 0.921–0.945 |

These equal the oracle to within 0.002.

### Control, d = 384 (`code-shared-parsimony`)

- B, false meaningless on copies 4–7: 0.29–0.67;
- B, meaningful empties on copies 4–7: 0.55–1.00;
- C, converse F1: 0.72–0.87.

## Findings

**1. Reuse is of the type's extension, not of a slot index.**
- At J = 8, each held-out gate agrees with the corresponding taught gate on all 688 entities, in every seed inspected.
  Agreement is 1.000 for `likes`/`owns` (source and target) and for `step`/`flip`.
- The held-out relation often selects a *different* slot. In seed 450, `likes`'s source uses slot 2 and `owns`'s uses
  slot 0, but both slots contain exactly the 240 people.
- In the response space, any gate fitted to the people of copies 0–3 that keeps off-type entities out is the people
  gate, because the features carry no copy identity. Spare slots can no longer encode a private type, so they
  duplicate the shared one.
- This is why `resp-private-parsimony` transfers too at d = 384: there the geometry alone carries the reuse.
- At d = 256, the private gates pass everything except meaningful empties on copies 4–7: 0.909 in three seeds against
  the 0.95 threshold. One or two non-likers of copies 4–7 fall outside the private `likes` gate. The shared pool
  passes there too.

**2. Gate mass is still needed, as a narrowness pressure.** Without it (`resp-shared`), held-out gates keep
off-type entities. At d = 384, held-out meaningless recall is 0.68–0.89 and converse meaningless recall 0.73–0.90.
- The geometry blocks shrinkage *within* a type.
- It does not supply off-type negatives for relations never taught them.
- Gate mass supplies those, and with this geometry it can no longer over-shrink.

**3. Selectors read from relation codes do not help, as the post hoc read predicted.**
- At d = 384, `resp-alpha-parsimony` fails B in one seed (false meaningless 0.18) and C in three. Its chain F1 is
  0.48–0.85 in three seeds.
- At d = 256 it passes B but fails C on chains (0.85 and 0.87 in two seeds).
- 6 of its 8 fits did not converge (loss change over the last 20%: −12% to −35%, or +15% to +20%).
- Constraining selection to what α implies removes the freedom to pick the right slot, and α carries no type
  information here.

**4. The uncovered type was not recovered.**
- `made-in`'s target type, places, is never touched by a taught relation.
- Its learned target gate covers 176–287 entities against 64 places, so `made-in` meaningless recall is 0.65–0.89.
- The contract's hypothesis that places would be recovered from geometry alone fails. Gate mass narrows the gate, but
  nothing marks other entities as off-type for `made-in`.
- `made-in`'s source type, objects, is covered by `owns`. It is right in 3 of 4 seeds (agreement 1.000 in seed 450;
  0.81 in seed 451).

**5. Chains and mixed sets.** For the main arm:
- ill-typed chains with a nonempty intermediate set are detected at 0.88–1.00;
- mixed sets are called meaningless at 0.96–1.00.

**6. Convergence.**

| Arms | Converged | Loss change over the last 20% |
|---|---|---|
| all parsimony arms except α | 24 of 24 | within ±5% |
| `code-shared-parsimony` | 4 of 4 | |
| `resp-shared` (no gate mass) | 0 of 8 | |
| `resp-alpha-parsimony` | 2 of 8 | |

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| Response arms pass A | Yes, every arm and seed, except one α seed |
| Response arms pass B on copies 4–7; code control repeats its failure | Yes; the control is identical to the longer run |
| `resp-private-parsimony` transfers too | Yes at d = 384; narrowly no at d = 256 |
| `resp-shared` may over-include | Yes |
| Places recovered from geometry | **No** |
| α selectors add nothing | They hurt |
| C follows from correct gates | Yes, at oracle level |

## What this means

- **The structure needed for reuse is in the learned representation, in how the operators act on codes.** Reading
  that structure is enough. Neither an economy penalty nor reshaping the codes was needed, and the user's step 3 was
  not reached.
- Under v1's raw-code reading, the same supervision gave private, copy-fitted types.
- **What geometry does not give.** It does not give off-type negatives for an untaught relation (gate mass supplies
  them). It does not give a type no taught relation covers: places.
- **Relation codes α carry no type information on these checkpoints**, so the relation-side mechanism had nothing to
  read.
- **For integration.** The response profile needs only an entity's code and the existing operators. The type of a
  *new* entity can then come from geometry, which raw-code gates could not provide. That remains untested here: every
  entity was in base training.

## Limits

- Frozen codes and operators.
- A built-in feature map, operator-response norms, accepted by the user.
- Disjoint classes.
- Built-in meaningless propagation.
- Only 8 relations.
- Held-out relations' own operators are part of z, as decided by the user.

## Computation

- **Run:** 2,286 s wall on 5 workers with 1 thread each; 11,313 s CPU; peak RSS 0.38 GB.
- **Per fit:** 261–307 s, at 13–15 ms per update.

| Arm | Trainable parameters |
|---|---|
| `resp-shared-parsimony`, J = 8 | 200 |
| `resp-private-parsimony` | 144 |
| `code-shared-parsimony` | 3,208 |

- **Response features:** 0.02 s per checkpoint. The R n d² work was trivial at this size.
- **Typed converse hop:** 4.7–4.8 ms at d = 384 and 3.0 ms at d = 256 (batch 256, median), the same as untyped.

## Next step

The user's. Open directions from here:
1. **New entities:** type entities that are not in base training from their response profile. This is the
   integration case.
2. **Uncovered types:** how a type with no taught relation gets its negatives (places).
3. **Integration of the typed algebra with the controller study:** closure and stopping under typed hops.
