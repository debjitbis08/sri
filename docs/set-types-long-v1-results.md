# Learned relation types, longer budget (results)

2026-11-10. Results for the [extension contract](set-types-long-v1.md); runner `experiments/set_types_long.py` at
400d6e7. It runs v1's design unchanged, at 20,000 updates instead of 2,000.

Reports:
- `reports/set-types-long-v1.json.gz`;
- `reports/set-types-long-v1-summary.json`, which includes the convergence read;
- `reports/set-types-long-v1-runtime.json`.

## Headline

**At 20,000 updates, every learned arm passes criterion A in the main condition, and every one fails B. The outcome
is "taught only" throughout.** v1's A failures were underfitting.

B fails in two different ways, depending on the gate-mass penalty:
- **Without gate mass** (`shared`, `private`): held-out gates stay too wide. Meaningless recall on held-out relations
  is 0.20–0.60.
- **With gate mass** (`shared-parsimony`, `private-parsimony`): held-out gates **shrink onto the copies they were
  trained on**, in the shared pool as well as the private gates. False meaningless on copies 4–7 is 0.29–0.76.

**Why shrinkage reaches the shared pool: spare slots.**
- With J = 8 or 16 and four classes, each held-out relation takes a slot of its own.
- Its in-type starts on copies 0–3, together with gate mass, shape that slot onto exactly those copies. For example,
  in seed 450 the `step` gate is slot 4, which covers the 64 positions of copies 0–3, out of 128.
- With J = 4 there is no spare slot. In seed 452, every covered held-out gate reuses a taught slot exactly:
  - agreement with the taught gates is 1.000 for `likes`/`owns`, source and target, and for `step`/`flip`;
  - B passes in that seed;
  - C misses only the chain threshold (0.895 against 0.90).

So **sharing appears only when the pool cannot grow private slots.** Pool size is acting as a vocabulary size, and
J = 4 equals this fixture's class count.

## Criteria (main condition, d = 384; per seed 450–453)

| Arm | A: meaningless recall / false meaningless / meaningful-empty | B: held-out meaningless recall | B: copies 4–7 false meaningless | C: converse F1 / chain F1 / meaningless recall | Outcome |
|---|---|---|---|---|---|
| `oracle-type` | 1.00 / 0 / 1.00 | 1.00 | 0 | 0.99 / 0.97 / 1.00 | typed algebra works |
| `shared-parsimony`, J = 8 | 1.00 / 0 / 1.00 | 0.90–1.00 | 0.29–0.67 | 0.72–0.87 / 0.55–0.76 / 0.98–1.00 | taught only |
| `shared`, J = 8 | 1.00 / 0 / 1.00 | 0.20–0.60 | 0.00–0.20 | 0.85–0.98 / 0.76–0.92 / 0.45–0.73 | taught only |
| `private-parsimony` | 1.00 / 0 / 1.00 | 1.00 | 0.76 (meaningful-empty 0.00) | 0.59 / 0.52 / 1.00 | taught only |
| `private` | 1.00 / 0 / 1.00 | 0.27–0.30 | 0.01–0.09 | 0.86–0.97 / 0.86–0.94 / 0.51–0.54 | taught only |
| `shared-parsimony`, J = 16 | 1.00 / 0 / 1.00 | 1.00 | 0.67–0.68 | 0.72 / 0.56 / 1.00 | taught only |
| `shared-parsimony`, J = 4 | 0.98–1.00 / 0–0.07 / 0.93–1.00 | 0.92–1.00 | **0.00**–0.37 | 0.85–1.00 / 0.69–0.90 / 0.85–1.00 | taught only |

**Secondary condition (d = 256, count targets).** Every learned arm fails A: false meaningless is 0.06–0.12 in seeds
451 and 452. The trade-off on B has the same shape.

## Findings

**1. Taught types are learned exactly given enough updates.** At d = 384, every learned arm has meaningless recall
1.00, no false meaningless, and correct meaningful empties on the five taught relations, in every seed. That includes
the 112 people who own nothing, who are answered "empty". At d = 256, two seeds still misplace some members.

**2. The penalty decides the failure mode for untaught relations.**
- **Without gate mass**, nothing pushes the gate of an untaught relation down. It keeps including off-type entities:
  `likes` source gate 558 of 688 in seed 450.
- **With gate mass**, the gate fits exactly the starts that relation was trained on. In seed 450 of
  `shared-parsimony`, J = 8:
  - `step` uses slot 4, of size 64, which is copies 0–3;
  - `likes` uses slot 1, of size 254, whose agreement with the `owns` source gate is 0.63.
- In `private-parsimony` this is total: 0.76 false meaningless on copies 4–7 and no correct meaningful empties there,
  against a held-out meaningless recall of 1.00.

**3. Sharing arises only without spare capacity.** J = 4, seeds 450–453, false meaningless on copies 4–7:

| Seed | False meaningless, copies 4–7 |
|---|---|
| 450 | 0.31 |
| 451 | 0.09 |
| 452 | 0.00 |
| 453 | 0.37 |

- In seed 452, `likes`, `step` and `made-in`'s source each select the taught relations' slot (agreement 1.000).
- `made-in`'s target, places, has no taught slot. It takes the objects slot (256 entities), which is the expected limit
  for an uncovered type.
- The gate-mass penalty favours narrowing whatever slot a relation uses. It gives no reason to **reuse** a slot that
  other relations already use. The contract's arms did not contain such a pressure.

**4. Convergence.** Fits counted as converged (loss change < 5% over the last 20% of training):

| Arms | Converged | Loss change, last 20% |
|---|---|---|
| `shared-parsimony`, J = 8 and 16, d = 384 | 8 of 8 | |
| `shared-parsimony`, d = 256 | 2 of 4 | |
| `shared-parsimony`, J = 4 | 1 of 4 | |
| `private-parsimony`, both conditions | 0 of 8 | −5% to −21% |
| arms without gate mass, both conditions | 0 of 16 | −15% to −71% in all but one fit; one rose by 29% |

The parsimony results at d = 384 are converged outcomes, not budget limits. In the other arms the loss is still
changing, so their numbers are not final.

**5. Ill-typed chains and the converse.**
- Ill-typed chains with a nonempty intermediate set are detected at 0.88–1.00 by the parsimony arms at d = 384.
- C fails for every learned arm. With gate mass, false meaningless on unseen copies removes converse answers. Without
  it, wide gates admit off-type converse starts: meaningless recall 0.45–0.73.

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| A reached where v1's misses were underfitting | Yes at d = 384; 2 of 4 seeds still fail at d = 256 |
| B improves less; gate mass may narrow held-out gates further | Narrowed too far: onto trained copies, by taking spare slots |
| C follows A and B | B failed, so C failed |

## What this means

v1's question was whether types could be learned as gates. With enough updates, taught types are learned exactly, and
the meaningless/empty distinction holds. The open problem is narrower now: **reuse**.
- A relation never taught applicability should adopt a type that other relations already established. The alternative
  is fitting a private type to the entities it happens to have seen.
- A narrowness pressure alone (gate mass) produces private types whenever capacity allows.
- What is missing is a pressure toward **few types overall**: a cost on the number of distinct slots in use across all
  relations, a description-length preference. With such a pressure, `likes` would reuse the people slot without J
  having to match the fixture.

Supplying J = 4, the class count, is fixture knowledge, so it is not a solution.

## Computation

- **Run:** 2,327 s wall on 5 workers with 1 thread each. Fits took 255–262 s at d = 256 and about 300 s at d = 384.
- **Fixed tasks:** identical to v1's, about 10 s each.
- **Per update:** cost unchanged from v1.
- **Runtime JSON:** kept separate. It records the extension runner's hash, and v1's runner hash under `extension_of`.

## Next step

The user's. Proposed: v2 with a **slot-economy** pressure, a penalty on the number of pool slots used across all
relations, for example group sparsity on the summed selection mass. It would run at J = 8 and 16, without J matching
the class count. It would be a new contract.
