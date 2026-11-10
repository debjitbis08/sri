# Relation converse v1 (results)

2026-11-10. Results for the [contract](set-converse-v1.md); runner `experiments/set_converse.py` at 3b31b1e.

Reports: `reports/set-converse-v1.json.gz`, `-summary.json`, `-runtime.json`.

Run: 2 conditions × 4 seeds × (fixed arms + `sandwich` + `net-1`) = 24 tasks, all completed.

## Headline

**`transpose` gives partial converse answers.** It is exact on single-start queries but fails the empty-answer test.

The verdict is the same in both conditions:

| Arm | Verdict |
|---|---|
| `transpose` | partial |
| `transpose-type`, `transpose-odom` (oracle masks) | answers converse queries |
| `transpose-union`, `transpose-pdom`, `transpose-cal` | partial |
| `sandwich`, `net-1` | fail |

All three flags are raised: aggregation-limited, domain-limited and type leakage.

**One cause explains nearly all the failures: answers outside the relation's source type.**
- Every false positive of `transpose` lies outside r's source type.
- None lies inside the type but outside the actual domain: that count is 0.0 in every stratum of both conditions.
- So the two oracle masks give identical results, and the type is the only missing information.

The forward operators were trained only on inputs from their own domain. Off-type, they respond: the predicted domain
is up to 4 times the true one. `transpose` inherits that.

## Decision values (main condition, d = 384; per seed 450–453)

| Arm | Primary | Chain | Rejection | Verdict |
|---|---|---|---|---|
| `transpose` | 0.962, 0.939, 0.954, 0.934 | 0.911, 0.904, 0.899, 0.875 | 0.791, 0.823, 0.573, 0.682 | partial |
| `transpose-union` | 1.000 (all seeds) | 0.995–0.999 | 0.852, 0.889, 0.634, 0.771 | partial |
| `transpose-type` = `transpose-odom` | 0.992, 0.989, 0.993, 0.995 | 0.949, 0.943, 0.940, 0.935 | 1.000 (all) | **answers** |
| `transpose-pdom` | 0.989, 0.989, 0.988, 0.983 | 0.948, 0.942, 0.931, 0.923 | 0.874, 0.889, 0.573, 0.776 | partial |
| `transpose-cal` (uses converse facts) | 0.968, 0.949, 0.962, 0.941 | 0.922, 0.931, 0.924, 0.907 | 0.807, 0.784, 0.590, 0.737 | partial |
| `sandwich` | 0.524–0.590 | 0.716–0.769 | 0.575–0.770 | fails |
| `net-1` | 0.254 (all seeds) | 0.440–0.447 | 0.493–0.539 | fails |

Secondary condition (d = 256, count targets, norm decoder):
- `transpose`: primary 0.876–0.922, chain 0.851–0.882, rejection 0.507–0.736.
- `transpose-type`: primary 0.960–0.989, chain 0.886–0.925, rejection 1.000.
- `transpose-union`: primary 0.996–1.000, rejection 0.596–0.880.
- Learned arms against `transpose`: `sandwich` −0.39 (main) and −0.42 (secondary); `net-1` −0.69 and −0.67. Both
  are worse in every seed.

## Findings

**1. Single-start converse queries are exact.** On singletons from the target type, `transpose` scores 1.000 for
`step`, `owns` and `made-in` at d = 384, and 0.997–1.000 at d = 256. Even `likes` reaches 0.999. That matches the
forward relations (0.997–1.000).
- The pair-score identity under the bias decoder holds: no converse facts and no new parameters are needed.
- The predicted-domain mask leaves these answers unchanged (identity check 1.000), as derived.
- Under the norm decoder the identity is not guaranteed. There the mask changed some `likes` singleton answers in
  seed 450 (agreement 0.82).

**2. Set queries fail through off-type candidates that accumulate.**

| Condition | `owns`⁻¹, 2–8 | `owns`⁻¹, 9–16 | Main cause |
|---|---|---|---|
| d = 384 | 0.884 | 0.664 | off-type false positives, 8.6 per query at 9–16 |
| d = 256 | 0.947 | 0.692 | the same |

- Per-member decoding (`transpose-union`) raises every set stratum to 0.996–1.000. Each off-type pair is below
  threshold; their sum over the set is not.
- The type mask also removes them, though it trails `transpose-union` on 9–16 sets: 0.947 for `owns`⁻¹. That residue
  is in-domain false positives (0.125 per query).

**3. Starts from outside the type are not rejected, and per-member decoding does not help.**
- With starts outside the target type, `transpose` returns answers. Rejection is 0.69–0.93 for singletons and
  0.36–0.75 for sets (d = 384).
- `transpose-union` leaves singleton rejection unchanged, so the cause is the pair scores themselves.
- These are pairs where the forward operator was never trained: a off-domain and b off-range.
- Only the type mask fixes it (1.000).
- Calibrating τ on converse facts barely helps (rejection 0.59–0.81). This is not a threshold problem.

**4. The predicted domain is badly over-inclusive.** At d = 384, seed 450, entities with a nonempty forward hop:

| Relation | Predicted | Actual domain |
|---|---|---|
| `parent` | 485 | 112 |
| `owns` | 419 | 128 |
| `flip` | 361 | 128 |

Precision against the source type is 0.23–0.35 for these three, while recall is 1.00 everywhere. This is the
[alias read](set-controller-v1-results.md) at full scale: forward operators fire on off-type inputs. As a set-query
mask it still helps (primary 0.983–0.989), but it cannot fix rejection.

**5. The learned arms fit the training pairs and fail to transfer.**
- Final BCE is about 0.0005 at d = 384, and training-pair converse chains reach 0.98–1.00.
- `sandwich` starts exactly at `transpose` but moves far from it: relative distance of P and Q from I is 0.64–0.86.
  It loses most of what transpose had: `made-in`⁻¹ singletons 1.000 → 0.000, `owns`⁻¹ → 0.68.
- `net-1` returns nothing on most held-out queries (`owns`⁻¹ and `made-in`⁻¹ 0.000; `step`⁻¹ 0.67). It is the same
  in every seed.

So training on four pairs actively damages the built-in operation. Few-pair learning here is not just weaker than
transpose but harmful.

**6. Code conditioning.** As measured before the run, the four training codes are nearly rank 3: condition number
5.7–50 at d = 384 and 32–488 at d = 256. No read separates this effect from the small number of pairs.

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| Pair-score identity under bias; singleton converse = forward decisions | Held (1.000) |
| Predicted domain does not change singleton answers | Held (identity 1.000 under bias) |
| Summing over sets is not an OR | Confirmed: union fixes set F1 |
| Norm decoder weaker | Held (primary 0.88–0.92 against 0.93–0.96) |
| Off-domain false positives (hypothesis) | Confirmed, but all of them are **off-type**. `owns`' type-but-not-domain people are never returned. |
| Learned arms fit pairs; transfer not predicted | Fit; transfer fails, and `sandwich` destroys its transpose start |

## What this means for the core

The transpose is a usable core operation within types: it reverses every in-type pair exactly, with no data. What is
missing is not converse knowledge. It is knowledge of **what type of thing each relation takes and returns**.

The forward operators lack it too. They answer for off-type inputs, as the controller study's aliases already showed.
`transpose` only exposes the gap in more places: off-type starts, and sums over sets.

There are two places to put that knowledge:
- **In the operators.** Train forward operators with off-type starts that map to the empty set (type negatives), so
  that M x ≈ 0 off-domain. The transpose of such an operator is then quiet off-type in both directions, with no mask.
  This is a property of the learned representation, not a built-in mask.
- **As learned type codes,** read as a mask. That is one more representation to learn, and the oracle-type result
  says what it would buy: verdict "answers".

The first is cheaper to test: it reuses this study's runner on retrained base operators. A base fit at copies8,
d = 384 took about 13 minutes in scaling v1. That would be a new contract.

## Computation

**Run.**
- 890 s wall on 5 workers with 1 thread each; 4,056 s CPU in all.
- Peak RSS 0.72 GB.

**Fixed arms**, all seven: 8–10 s per seed, of which:

| Phase | Time |
|---|---|
| calibration | 0.3–0.4 s (about 5,500 queries) |
| converse calibration for `transpose-cal` | 0.3 s (5,600 queries) |
| union tables (n × n bits per relation) and predicted domains, all 8 relations | 0.1 s |

**Fits.**

| Fit | d = 384 | d = 256 |
|---|---|---|
| `sandwich` | 525 s (126 ms per update) | 255 s (62 ms) |
| `net-1` | 120 s (29 ms per update) | 98 s (24 ms) |

Parameters: `sandwich` 294,912 and 131,072; `net-1` 532,208 and 355,952.

**Converse hop plus read** (batch 256, median, d = 384):

| Arm | Time | Note |
|---|---|---|
| `transpose` | 4.5 ms | |
| `transpose-union` | 2.3 ms | lookup in the prebuilt table |
| `net-1` | 8.0 ms | |
| `sandwich` | 161 ms | far above its 3 d² count |

The `sandwich` figure is an implementation cost: the runner gathers a d × d operator per query. Applying P, Mᵀ and Q
per relation would cost about three hops.

**Scaling.**
- `transpose`: no added per-relation cost, and it covers every relation in the bank.
- `transpose-union`: O(|T|) per query, or an n² table per relation. It is a reference, not a candidate.
- Type masks would cost O(n) bits per relation, or one code per type if learned.

## Next step

The user's. The cheapest informative follow-up is to retrain the forward operators with off-type empty starts, then
rerun this suite with no masks.
